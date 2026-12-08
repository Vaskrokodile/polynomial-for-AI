"""Native High-Speed Hybrid Inference Engine for Qwen4-35B-A3B (`qwen4exp.cpp`).

Implements the 100% exact `E:\\llama-src\\src\\models\\qwen4exp.cpp` forward pass on
NVIDIA RTX 3060 (12 GB VRAM) + CUDA-Pinned Host RAM + SSD-mmap Engram:
  - 4-Branch Hyper-Connections (`hc_rms_norm`, `hc_mix_pre`, `hc_combine_post`)
  - Layer-1 PLE N-gram Engram (`ple_ngram_hash_host` + async SSD gather during Layer 0 + `ple_engram_step`)
  - 30 Gated DeltaNet layers (`gdn_decode_step`, FP32 `[32, 128, 128]` recurrent state + K=4 conv)
  - 10 Qwen Sparse Attention (QSA) layers (`qsa_mqa_indexer_select` with `kpool=4, top_k=2048` +
    `qsa_decode_step` with Native INT8 KV cache up to 32K context in ~346 MB total VRAM!)
  - 40 Top-8 MoE FFN layers (256 experts/layer split across Hot VRAM + Cold Pinned RAM via
    `ptr_table`, fused `moe_router_topk`, `moe_batched_gemv_gguf`, `moe_swiglu_fuse`,
    `moe_weighted_reduce` + gated Shared Expert)

Wave 2 Optimizations (opt-in, default OFF so Wave 1 remains 100% bit-exact):
  - `use_c2f_lm_head`: Rank-64 Stride-256 Coarse-to-Fine LM Head (`3,415 us -> 276 us`, `12.4x` faster!)
  - `use_dma_staging`: Bulk `cudaMemcpyAsync` DMA Staging + 1-layer Lookahead Prefetch on `stream_dma`
    (`58.15x` faster than uncoalesced zero-copy PCIe reads: `13,369 us -> 230 us`!)
  - `use_lru_cache`: Online `DynamicLRUExpertCache` promoting repeatedly hit cold experts into VRAM
  - `tau_cold`: Optional cold-tail gating skipping low-weight un-staged cold experts + exact renorm
  - `apply_zipf_repack(expert_freqs)`: Zero-reload `< 5s` in-place Zipfian VRAM repacking!
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
import math
import os
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

os.environ.setdefault("HF_HOME", r"E:\hf_cache")

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from gguf_loader import (  # noqa: E402
    DEFAULT_MODEL_DIR,
    SHARD1_NAME,
    SHARD2_NAME,
    GGUFTensor,
    HybridExpertTensor,
    Qwen4HybridLoader,
)
from ggml_gemv_kernels import (  # noqa: E402
    DP4A_SUPPORTED_TYPES,
    GGML_TYPE_Q5_K,
    GGML_TYPE_Q6_K,
    gemv_gguf,
    gemv_gguf_q8_1,
    gemv_w4_g32_dp4a,
    moe_batched_gemv_gguf,
    moe_batched_gemv_gguf_q8_1,
    quantize_w4_g32,
    quantize_x_q8_1,
)
from qwen4_ops_kernels import (  # noqa: E402
    advance_d_pos,
    gdn_decode_step,
    hc_combine_post,
    hc_mix_pre,
    hc_rms_norm,
    moe_router_topk,
    moe_router_topk_adaptive,
    moe_swiglu_fuse,
    moe_weighted_reduce,
    ple_engram_step,
    ple_ngram_hash_host,
    qsa_decode_step,
    qsa_decode_step_int4_dpos,
    qsa_decode_step_int8_dpos,
    qsa_indexer_update_pool_dpos,
    qsa_mqa_indexer_select,
    qsa_mqa_indexer_select_dpos,
)
from c2f_lm_head import (  # noqa: E402
    DEFAULT_C2F_PATH,
    C2FLMHeadQwen4,
)
from expert_cache import (  # noqa: E402
    AsyncExpertPrefetcher,
    DynamicLRUExpertCache,
    ZipfianExpertPlacer,
    apply_cold_tail_gating,
    ensure_expert_location_meta,
    _StagedExpertEntry,
)
from qsa_fast_int4_kernels import (  # noqa: E402
    QSAFastInt4Scratch,
    qsa_decode_step_int4_fast_dpos,
)
from fused_moe_w4_kernels import (  # noqa: E402
    moe_fused_gate_up_swiglu_q8_1,
    w4_g32_dual_gate_up_swiglu_q8_1,
)
from fused_arch_kernels import (  # noqa: E402
    gdn_decode_step_bf16_fused,
    hc_combine_and_rmsnorm_q8_1,
    hc_w4_up_and_mix_pre,
    moe_router_topk_vram_aware,
)
from fused_native_wave10_kernels import (  # noqa: E402
    hc_q6k_up_and_mix_pre,
    hc_w4_down_silu_q8_1,
    moe_reduce_and_hc_combine_rmsnorm_q8_1,
    shexp_q5k_dual_gate_up_swiglu_q8_1,
)


# GGML IQ4_NL 16-entry non-linear LUT (matches ggml_gemv_kernels.py)
_IQ4_NL_LUT = [
    -127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0,
    1.0, 13.0, 25.0, 38.0, 53.0, 69.0, 89.0, 113.0,
]


@dataclass
class DeltaNetLayerState:
    conv_state: torch.Tensor   # FP32 [3, 8192]
    state_s: torch.Tensor      # FP32 [32, 128, 128]


@dataclass
class QSALayerState:
    k_int8: Optional[torch.Tensor]          # INT8 [max_ctx, 2, 256] (kv_mode="int8")
    v_int8: Optional[torch.Tensor]          # INT8 [max_ctx, 2, 256] (kv_mode="int8")
    k_scale: Optional[torch.Tensor]         # FP32 [max_ctx, 2] (kv_mode="int8")
    v_scale: Optional[torch.Tensor]         # FP32 [max_ctx, 2] (kv_mode="int8")
    k_pool: Optional[torch.Tensor]          # BF16 [max_ctx // kpool, 128] (legacy Wave 1-2D)
    idx_k_ring: torch.Tensor                # FP32 [kpool, 128]
    # Wave 5 Native Group-32 INT4 KV + 2-Level Hierarchical INT8 Indexer (up to 128K!)
    k_int4: Optional[torch.Tensor] = None         # UINT8 [max_ctx, 2, 128]
    v_int4: Optional[torch.Tensor] = None         # UINT8 [max_ctx, 2, 128]
    k_scale_f16: Optional[torch.Tensor] = None    # FP16  [max_ctx, 2, 8]
    v_scale_f16: Optional[torch.Tensor] = None    # FP16  [max_ctx, 2, 8]
    k_pool_int8: Optional[torch.Tensor] = None    # INT8  [max_ctx // 4, 128]
    k_pool_scale: Optional[torch.Tensor] = None   # FP32  [max_ctx // 4]
    k_super_int8: Optional[torch.Tensor] = None   # INT8  [max_ctx // 16, 128]
    k_super_scale: Optional[torch.Tensor] = None  # FP32  [max_ctx // 16]


_DP4A_DISPATCH_TYPES = frozenset({22, 18, 21, 12, 13, 14})  # IQ2_S, IQ3_XXS, IQ3_S, Q4_K, Q5_K, Q6_K


class Qwen4MoEEngine:
    """Exact native B=1 serving engine for Qwen4-35B-A3B-UD-IQ2_S (Wave 1 + Wave 2 + Wave 4/5)."""

    def __init__(
        self,
        loader: Optional[Qwen4HybridLoader] = None,
        shard1_path: str = os.path.join(DEFAULT_MODEL_DIR, SHARD1_NAME),
        shard2_path: Optional[str] = os.path.join(DEFAULT_MODEL_DIR, SHARD2_NAME),
        vram_expert_budget_gb: float = 7.0,
        max_ctx: int = 32768,
        load_mtp: bool = False,
        mtp_on_vram: bool = False,
        mtp_vram_experts: Optional[int] = None,
        drop_cold_mtp_experts: bool = False,
        output_weight_on_pinned: bool = False,
        device: str = "cuda:0",
        c2f_lm_head: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
        use_c2f_lm_head: bool = False,
        c2f_lm_head_path: str = DEFAULT_C2F_PATH,
        use_dma_staging: bool = False,
        use_lru_cache: bool = False,
        tau_cold: float = 0.0,
        use_dp4a: bool = False,
        compress_hc_w4: bool = False,
        compress_backbone_w4: bool = False,
        token_embd_on_cpu: bool = False,
        kv_mode: str = "int8",
        adaptive_topk_tau: float = 1.0,
        adaptive_topk_min_k: int = 4,
        use_wave8_ultra: bool = False,
        use_wave10_fusions: bool = True,
        vram_router_mode: str = "exact",
        cold_prune_tau: float = 0.0,
        keep_exact_top: int = 1,
        qsa_top_k: int = 2048,
        profile_expert_freqs: bool = False,
        verbose: bool = True,
    ) -> None:
        self.device = torch.device(device)
        self.max_ctx = int(max_ctx)
        self.c2f_lm_head = c2f_lm_head
        self.use_c2f_lm_head = bool(use_c2f_lm_head)
        self.c2f_lm_head_path = str(c2f_lm_head_path)
        self.use_dma_staging = bool(use_dma_staging)
        self.use_lru_cache = bool(use_lru_cache)
        self.tau_cold = float(tau_cold)
        self.use_dp4a = bool(use_dp4a)
        self.compress_hc_w4 = bool(compress_hc_w4)
        self.compress_backbone_w4 = bool(compress_backbone_w4)
        self.token_embd_on_cpu = bool(token_embd_on_cpu)
        self.output_weight_on_pinned = bool(output_weight_on_pinned)
        self.mtp_vram_experts = mtp_vram_experts
        self.drop_cold_mtp_experts = bool(drop_cold_mtp_experts)
        self.kv_mode = str(kv_mode).lower()
        assert self.kv_mode in ("int8", "int4"), f"Unsupported kv_mode={kv_mode!r}, expected 'int8' or 'int4'"
        self.adaptive_topk_tau = float(adaptive_topk_tau)
        self.adaptive_topk_min_k = int(adaptive_topk_min_k)
        self.use_wave8_ultra = bool(use_wave8_ultra)
        self.use_wave10_fusions = bool(use_wave10_fusions)
        self.vram_router_mode = str(vram_router_mode).lower()
        assert self.vram_router_mode in ("exact", "vram_tail", "vram_only"), f"Invalid vram_router_mode={vram_router_mode!r}"
        self.cold_prune_tau = float(cold_prune_tau)
        self.keep_exact_top = int(keep_exact_top)
        self.qsa_top_k = int(qsa_top_k)
        self.profile_expert_freqs = bool(profile_expert_freqs)
        self.verbose = verbose

        if loader is None:
            self.loader = Qwen4HybridLoader(
                shard1_path=shard1_path,
                shard2_path=shard2_path,
                vram_expert_budget_gb=vram_expert_budget_gb,
                load_mtp=load_mtp,
                mtp_on_vram=mtp_on_vram,
                mtp_vram_experts=self.mtp_vram_experts,
                drop_cold_mtp_experts=self.drop_cold_mtp_experts,
                token_embd_on_cpu=self.token_embd_on_cpu,
                output_weight_on_pinned=self.output_weight_on_pinned,
                device=device,
                verbose=verbose,
            )
            self._owns_loader = True
        else:
            self.loader = loader
            self._owns_loader = False

        cfg = self.loader.config
        self.n_layers = int(self.loader.num_trunk_layers)  # 40
        self.n_embd = int(cfg.get("qwen4exp.embedding_length", 2048))
        self.hc = int(cfg.get("qwen4exp.hyper_connection.count", 4))
        self.hc_dim = self.hc * self.n_embd                # 8192
        self.hc_lr = int(cfg.get("qwen4exp.hyper_connection.low_rank", 256))
        self.eps = float(cfg.get("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6))

        # Attention / QSA config
        self.n_head_q = int(cfg.get("qwen4exp.attention.head_count", 16))
        self.n_head_kv = int(cfg.get("qwen4exp.attention.head_count_kv", 2))
        self.head_dim = int(cfg.get("qwen4exp.attention.key_length", 256))
        self.rope_dim = int(cfg.get("qwen4exp.rope.dimension_count", 64))
        self.rope_freq_base = float(cfg.get("qwen4exp.rope.freq_base", 10000000.0))
        self.n_idx_head = int(cfg.get("qwen4exp.attention.indexer.head_count", 4))
        self.idx_dim = int(cfg.get("qwen4exp.attention.indexer.key_length", 128))
        self.idx_top_k = int(cfg.get("qwen4exp.attention.indexer.top_k", 2048))
        compress_ratios = cfg.get("qwen4exp.attention.compress_ratios", [0, 0, 0, 4] * 11)
        self.kpool = max(1, int(compress_ratios[3]) if len(compress_ratios) > 3 else 4)

        # DeltaNet config
        self.ssm_conv_kernel = int(cfg.get("qwen4exp.ssm.conv_kernel", 4))
        self.ssm_head_dim = int(cfg.get("qwen4exp.ssm.state_size", 128))
        self.ssm_num_k_heads = int(cfg.get("qwen4exp.ssm.group_count", 16))
        self.ssm_num_v_heads = int(cfg.get("qwen4exp.ssm.time_step_rank", 32))
        self.ssm_conv_dim = (2 * self.ssm_num_k_heads + self.ssm_num_v_heads) * self.ssm_head_dim  # 8192

        # MoE config
        self.n_experts = int(cfg.get("qwen4exp.expert_count", 256))
        self.top_k = int(cfg.get("qwen4exp.expert_used_count", 8))
        self.n_ff_exp = int(cfg.get("qwen4exp.expert_feed_forward_length", 512))
        self.n_ff_shexp = int(cfg.get("qwen4exp.expert_shared_feed_forward_length", 512))
        self.vocab_size = int(self.loader.tokenizer.vocab_size)

        # PLE Engram config (Layer 1)
        ple_layers_cfg = cfg.get("qwen4exp.ple.layers", [1])
        self.ple_layers = set(int(x) for x in ple_layers_cfg)
        self.ple_ngram = int(cfg.get("qwen4exp.ple.ngram_size", 3))
        self.ple_heads_per_ngram = int(cfg.get("qwen4exp.ple.heads_per_ngram", 8))
        self.ple_n_heads = (self.ple_ngram - 1) * self.ple_heads_per_ngram  # 16
        self.ple_head_dim = int(cfg.get("qwen4exp.embedding_length_per_layer_input", 128))
        self.ple_conv_kernel = int(cfg.get("qwen4exp.ple.conv_kernel", 4))
        self.ple_eos_token_id = int(cfg.get("qwen4exp.ple.eos_token_id", 248044))
        self.ple_multipliers = [int(x) for x in cfg.get("qwen4exp.ple.layer_multipliers", [23703573157769, 20109073645365, 8052911324071])]
        self.ple_head_offsets = [int(x) for x in cfg.get("qwen4exp.ple.head_offsets", [])]
        self.ple_head_vocab_sizes = [int(x) for x in cfg.get("qwen4exp.ple.head_vocab_sizes", [])]

        # Precompute RoPE cos/sin tables [max_ctx, rope_dim // 2] FP32
        inv_freq = 1.0 / (
            self.rope_freq_base ** (torch.arange(0, self.rope_dim, 2, device=self.device, dtype=torch.float32) / float(self.rope_dim))
        )
        pos_arange = torch.arange(self.max_ctx, device=self.device, dtype=torch.float32)
        freqs = torch.outer(pos_arange, inv_freq)  # [max_ctx, 32]
        self.rope_cos = torch.cos(freqs).contiguous()
        self.rope_sin = torch.sin(freqs).contiguous()

        # IQ4_NL LUT on GPU & CPU for fast 1-row token embedding lookup (supports token_embd_on_cpu=True!)
        self._iq4_lut = torch.tensor(_IQ4_NL_LUT, device=self.device, dtype=torch.float32)
        self._iq4_lut_cpu = torch.tensor(_IQ4_NL_LUT, dtype=torch.float32)
        self._tok_embd = self.loader.globals["token_embd.weight"]
        self._tok_row_bytes = self._tok_embd.n_bytes // self.vocab_size  # 1152 for IQ4_NL K=2048
        self._lm_head = self.loader.globals["output.weight"]

        # Pre-cast & pre-transpose small F32/F16 norm & conv tensors so decode has ZERO casts/copies
        self._prepare_fast_weights()

        # Allocate recurrent DeltaNet states, QSA INT8 KV + Indexer caches, and PLE conv state
        self._allocate_states()

        # Pre-allocate reusable B=1 decode scratch buffers (ZERO per-token mallocs!)
        self._allocate_scratch()

        # Async executor for overlapping SSD PLE Engram gather with Layer 0
        self._ple_executor = ThreadPoolExecutor(max_workers=1)

        # Wave 2 optional components (lazy-initialized when enabled)
        self._c2f_head: Optional[C2FLMHeadQwen4] = None
        self._prefetcher: Optional[AsyncExpertPrefetcher] = None
        self._lru_cache: Optional[DynamicLRUExpertCache] = None
        self._last_c2f_result: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = None
        self._init_wave2_components()

        # Runtime sequence tracking & expert hit-rate / Wave 2 telemetry counters
        self.cur_pos: int = 0
        self.prev_tokens: List[int] = []
        self.expert_freqs = torch.zeros((self.n_layers, self.n_experts), device="cpu", dtype=torch.int64)
        self.total_expert_calls: int = 0
        self.vram_expert_hits: int = 0
        self.vram_hits: int = 0
        self.dma_hits: int = 0
        self.pcie_misses: int = 0
        self.skipped_cold_tail: int = 0
        self._d_k_active = torch.full((1,), self.top_k, device=self.device, dtype=torch.int32)
        self._d_k_accum = torch.zeros((1,), device=self.device, dtype=torch.int32)

        if self.verbose:
            vram_gb = torch.cuda.memory_allocated(self.device) / (1024 ** 3)
            print(
                f"[Qwen4MoEEngine] Ready | max_ctx={self.max_ctx} | "
                f"Total VRAM={vram_gb:.3f} GB | PinnedRAM={self.loader.stats['total_pinned_ram_mb']/1024:.3f} GB | "
                f"SSD-Engram={'ON' if self.loader.engram.available else 'OFF(zeros)'} | "
                f"Wave2(c2f={self.use_c2f_lm_head}, dma={self.use_dma_staging}, lru={self.use_lru_cache}, tau={self.tau_cold})",
                flush=True,
            )

    def _init_wave2_components(self) -> None:
        """Initialize or attach enabled Wave 2 components lazily."""
        if self.use_c2f_lm_head and self._c2f_head is None:
            if not os.path.exists(self.c2f_lm_head_path):
                raise FileNotFoundError(
                    f"C2F-64 LM head artifact not found: {self.c2f_lm_head_path}. "
                    "Build it with `c2f_lm_head.py --build`."
                )
            s1_per_blk = 2 if self._lm_head.is_pinned else 4
            self._c2f_head = C2FLMHeadQwen4.from_file(
                self.c2f_lm_head_path,
                device=str(self.device),
                stage1_per_block=s1_per_blk,
            )
            if self._lm_head.is_pinned:
                self._c2f_head.attach_pinned_hot_cache(self._lm_head.data, self._lm_head.ggml_type_id)
            if self.verbose:
                print(
                    f"[Wave2] Loaded C2FLMHeadQwen4 ({self._c2f_head.vram_bytes / 1e6:.2f} MB VRAM, "
                    f"s1={s1_per_blk}, hot_cache={'VRAM' if self._lm_head.is_pinned else 'inline'}) "
                    f"from {self.c2f_lm_head_path}",
                    flush=True,
                )

        if self.use_dma_staging and self._prefetcher is None:
            self._prefetcher = AsyncExpertPrefetcher(device=self.device, n_slots=16, max_proj_bytes=640 * 1024)
            # Ensure location metadata exists on every layer's routed experts once
            for il in range(self.n_layers):
                for ht in self.loader.layers[il].routed_experts.values():
                    ensure_expert_location_meta(ht)
            if self.verbose:
                print(
                    f"[Wave2] Enabled AsyncExpertPrefetcher (Bulk DMA Ring={self._prefetcher.staging_bytes / (1024**2):.1f} MB)",
                    flush=True,
                )

        if self.use_lru_cache and self._lru_cache is None:
            self._lru_cache = DynamicLRUExpertCache(
                n_layers=self.n_layers,
                n_experts=self.n_experts,
                promote_every_n=16,
                min_cold_hits=3,
                max_promotes_per_layer=2,
            )
            for il in range(self.n_layers):
                for ht in self.loader.layers[il].routed_experts.values():
                    ensure_expert_location_meta(ht)

    def set_wave2_mode(
        self,
        use_c2f_lm_head: Optional[bool] = None,
        use_dma_staging: Optional[bool] = None,
        use_lru_cache: Optional[bool] = None,
        tau_cold: Optional[float] = None,
    ) -> None:
        """Toggle Wave 2 knobs dynamically on an already-loaded engine."""
        if use_c2f_lm_head is not None:
            self.use_c2f_lm_head = bool(use_c2f_lm_head)
        if use_dma_staging is not None:
            self.use_dma_staging = bool(use_dma_staging)
        if use_lru_cache is not None:
            self.use_lru_cache = bool(use_lru_cache)
        if tau_cold is not None:
            self.tau_cold = float(tau_cold)
        self._init_wave2_components()
        if self._prefetcher is not None:
            self._prefetcher.clear_staging()
            self._prefetcher.reset_stats()

    def apply_zipf_repack(
        self,
        expert_freqs: torch.Tensor,
        preserve_layer_capacities: bool = True,
    ) -> Dict[str, float]:
        """Hot-repack VRAM <-> Pinned-RAM experts in-place using `[40, 256]` Zipfian frequencies (< 5s!)."""
        res = ZipfianExpertPlacer.repack_loader_inplace(
            self.loader,
            expert_freqs,
            preserve_layer_capacities=preserve_layer_capacities,
            verbose=self.verbose,
        )
        if self._prefetcher is not None:
            self._prefetcher.clear_staging()
            self._prefetcher.reset_stats()
        self._refresh_vram_masks()
        return res

    def _refresh_vram_masks(self) -> None:
        """Build/refresh per-layer `[256] uint8` VRAM masks for `moe_router_topk_vram_aware`."""
        self._is_vram_u8: Dict[int, torch.Tensor] = {}
        for il in range(self.n_layers):
            ht = self.loader.layers[il].routed_experts["ffn_gate_exps.weight"]
            ensure_expert_location_meta(ht)
            self._is_vram_u8[il] = ht.is_vram_gpu.to(torch.uint8).contiguous()

    def reset_telemetry(self) -> None:
        self.total_expert_calls = 0
        self.vram_expert_hits = 0
        self.vram_hits = 0
        self.dma_hits = 0
        self.pcie_misses = 0
        self.skipped_cold_tail = 0
        if self._prefetcher is not None:
            self._prefetcher.reset_stats()

    def get_telemetry(self) -> Dict[str, Any]:
        total = max(1, self.vram_hits + self.dma_hits + self.pcie_misses + self.skipped_cold_tail)
        return {
            "vram_hits": self.vram_hits,
            "dma_hits": self.dma_hits,
            "pcie_misses": self.pcie_misses,
            "skipped_cold_tail": self.skipped_cold_tail,
            "vram_hit_rate": round(self.vram_hits / total, 4),
            "dma_hit_rate": round(self.dma_hits / total, 4),
            "skipped_rate": round(self.skipped_cold_tail / total, 4),
        }

    def _prepare_fast_weights(self) -> None:
        """Prepare BF16 HC/PLE norms and FP32 [K, C] conv weights once at init."""
        self.output_hc_norm_bf16 = (
            self.loader.globals["output_hc_norm.weight"].data.to(torch.bfloat16).reshape(self.hc, self.n_embd).contiguous()
        )
        self.output_hc_down = self.loader.globals["output_hc_down.weight"]
        self.output_hc_up = self.loader.globals["output_hc_up.weight"]

        self.hc_attn_norm_bf16: Dict[int, torch.Tensor] = {}
        self.hc_ffn_norm_bf16: Dict[int, torch.Tensor] = {}
        self.ssm_conv_w_f32: Dict[int, torch.Tensor] = {}
        self.ple_norm_key_bf16: Dict[int, torch.Tensor] = {}
        self.ple_norm_query_bf16: Dict[int, torch.Tensor] = {}
        self.ple_norm_conv_bf16: Dict[int, torch.Tensor] = {}
        self.ple_conv_w_f32: Dict[int, torch.Tensor] = {}
        self.router_w_bf16: Dict[int, torch.Tensor] = {}

        for il in range(self.n_layers):
            bb = self.loader.layers[il].backbone
            self.hc_attn_norm_bf16[il] = bb["hc_attn_norm.weight"].data.to(torch.bfloat16).reshape(self.hc, self.n_embd).contiguous()
            self.hc_ffn_norm_bf16[il] = bb["hc_ffn_norm.weight"].data.to(torch.bfloat16).reshape(self.hc, self.n_embd).contiguous()
            if self.use_wave8_ultra and "ffn_gate_inp.weight" in bb:
                self.router_w_bf16[il] = bb["ffn_gate_inp.weight"].data.to(torch.bfloat16).contiguous()
                del bb["ffn_gate_inp.weight"]

            if self.loader.layers[il].kind == "DeltaNet":
                w_conv = bb["ssm_conv1d.weight"].data
                if w_conv.shape == (self.ssm_conv_dim, self.ssm_conv_kernel):
                    w_conv = w_conv.t().contiguous()
                self.ssm_conv_w_f32[il] = w_conv.float().contiguous()

            if il in self.ple_layers and "ple_conv1d.weight" in bb:
                self.ple_norm_key_bf16[il] = bb["ple_norm_key.weight"].data.to(torch.bfloat16).reshape(self.hc, self.n_embd).contiguous()
                self.ple_norm_query_bf16[il] = bb["ple_norm_query.weight"].data.to(torch.bfloat16).reshape(self.hc, self.n_embd).contiguous()
                self.ple_norm_conv_bf16[il] = bb["ple_norm_conv.weight"].data.to(torch.bfloat16).reshape(self.hc, self.n_embd).contiguous()
                pc_t = bb["ple_conv1d.weight"]
                if pc_t.ggml_type == "F16":
                    pc_f32 = pc_t.data.view(torch.float16).reshape(self.hc_dim, self.ple_conv_kernel).t().float().contiguous()
                elif pc_t.ggml_type == "BF16":
                    pc_f32 = pc_t.data.view(torch.bfloat16).reshape(self.hc_dim, self.ple_conv_kernel).t().float().contiguous()
                else:
                    pc_f32 = pc_t.data.reshape(self.hc_dim, self.ple_conv_kernel).t().float().contiguous()
                self.ple_conv_w_f32[il] = pc_f32

        # Wave 4: Optional offline compression of Q8_0 (and Q6_K up when Wave 8) HC matrices -> W4_G32
        self.hc_w4: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]] = {}
        self.output_hc_down_w4: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
        self.output_hc_up_w4: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
        if self.compress_hc_w4 or self.use_wave8_ultra:
            self._compress_hc_q8_to_w4()

        # Phase 1C: Optional offline compression of large backbone matrices -> W4_G32 (322 GB/s + frees ~310 MB VRAM!)
        self._w4_backbone: Dict[Tuple[int, str], Tuple[torch.Tensor, torch.Tensor]] = {}
        self._w4_backbone_shapes: Dict[Tuple[int, str], Tuple[int, int]] = {}
        if self.compress_backbone_w4:
            self._compress_backbone_to_w4()

    @staticmethod
    def _dequant_q8_0_gpu(raw_u8: torch.Tensor, M: int, K: int) -> torch.Tensor:
        """Fast vectorized GPU dequant of GGML Q8_0 [M, K] (34 B per 32 elems) -> FP32 [M, K]."""
        blks = raw_u8.view(M, K // 32, 34)
        d = blks[..., :2].contiguous().view(torch.float16).float()  # [M, K//32, 1]
        qs = blks[..., 2:].view(torch.int8).float()                 # [M, K//32, 32]
        return (qs * d).reshape(M, K)

    def _compress_hc_q8_to_w4(self) -> None:
        """Compress Q8_0 Hyper-Connection matrices offline in-place to W4_G32 and free original Q8_0 buffers."""
        freed_bytes = 0
        for il in range(self.n_layers):
            bb = self.loader.layers[il].backbone
            for key in ("hc_attn_down_inject.weight", "hc_ffn_down_inject.weight"):
                t = bb.get(key)
                if t is not None and t.ggml_type == "Q8_0":
                    K, M = int(t.shape[0]), int(t.shape[1])
                    w_f32 = self._dequant_q8_0_gpu(t.data, M, K)
                    w_q4, w_sc = quantize_w4_g32(w_f32)
                    self.hc_w4[(il, key)] = (w_q4, w_sc)
                    freed_bytes += t.n_bytes - (w_q4.nbytes + w_sc.nbytes)
                    del w_f32
                    del bb[key]
        for attr_name, g_key in (("output_hc_down_w4", "output_hc_down.weight"), ("output_hc_up_w4", "output_hc_up.weight")):
            t = self.loader.globals.get(g_key)
            if t is not None and t.ggml_type == "Q8_0":
                K, M = int(t.shape[0]), int(t.shape[1])
                w_f32 = self._dequant_q8_0_gpu(t.data, M, K)
                w_q4, w_sc = quantize_w4_g32(w_f32)
                setattr(self, attr_name, (w_q4, w_sc))
                freed_bytes += t.n_bytes - (w_q4.nbytes + w_sc.nbytes)
                del w_f32
                del self.loader.globals[g_key]
        torch.cuda.empty_cache()
        if self.verbose:
            print(
                f"[Wave4 W4_G32] Compressed {len(self.hc_w4) + 2} Q8_0 HC matrices to W4_G32 "
                f"(net VRAM saved: {freed_bytes / (1024**2):.1f} MB)",
                flush=True,
            )

    def _compress_backbone_to_w4(self) -> None:
        """Compress large trunk backbone matrices chunk-by-chunk (peak extra VRAM < 16 MB) to W4_G32 (322 GB/s!).

        Compresses:
          - DeltaNet (30L): attn_qkv_gate.weight, ssm_out.weight
          - SparseAttn (10L): attn_q/k/v/output.weight, indexer.q_proj/k_proj.weight
          - Shared Experts (40L): ffn_gate_shexp/up_shexp/down_shexp.weight
        Keeps `output.weight` untouched so C2F-128 + Hot-1024 Stage-2 exact Q5_K works seamlessly!
        """
        import gguf
        import gguf.quants as gq

        deltanet_keys = ("attn_qkv_gate.weight", "ssm_out.weight")
        qsa_keys = (
            "attn_q.weight",
            "attn_k.weight",
            "attn_v.weight",
            "attn_output.weight",
            "indexer.q_proj.weight",
            "indexer.k_proj.weight",
        )
        shexp_keys = ("ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight")

        freed_bytes = 0
        compressed_count = 0
        chunk_rows = 512

        for il in range(self.n_layers):
            lw = self.loader.layers[il]
            bb = lw.backbone
            target_keys = (deltanet_keys if lw.kind == "DeltaNet" else qsa_keys) + shexp_keys
            for key in target_keys:
                t = bb.get(key)
                if t is None:
                    continue
                K, M = int(t.shape[0]), int(t.shape[1])
                if K % 32 != 0:
                    continue
                row_bytes = int(t.n_bytes) // M
                w_q4 = torch.empty((M, K // 2), device=self.device, dtype=torch.uint8)
                w_sc = torch.empty((M, K // 32), device=self.device, dtype=torch.float16)

                for r0 in range(0, M, chunk_rows):
                    r1 = min(r0 + chunk_rows, M)
                    nr = r1 - r0
                    raw_slice = t.data[r0 * row_bytes : r1 * row_bytes]
                    if t.ggml_type == "BF16":
                        w_chunk = raw_slice.view(torch.bfloat16).reshape(nr, K)
                    elif t.ggml_type == "F16":
                        w_chunk = raw_slice.view(torch.float16).reshape(nr, K).to(torch.bfloat16)
                    elif t.ggml_type == "Q8_0":
                        w_chunk = self._dequant_q8_0_gpu(raw_slice, nr, K)
                    else:
                        raw_cpu = raw_slice.cpu().numpy().reshape(nr, row_bytes)
                        w_np = gq.dequantize(raw_cpu, gguf.GGMLQuantizationType(t.ggml_type_id))
                        w_chunk = torch.from_numpy(np.ascontiguousarray(w_np, dtype=np.float32)).to(self.device)
                    q4_c, sc_c = quantize_w4_g32(w_chunk)
                    w_q4[r0:r1].copy_(q4_c)
                    w_sc[r0:r1].copy_(sc_c)
                    del w_chunk, q4_c, sc_c

                self._w4_backbone[(il, key)] = (w_q4, w_sc)
                self._w4_backbone_shapes[(il, key)] = (K, M)
                freed_bytes += int(t.n_bytes) - (w_q4.nbytes + w_sc.nbytes)
                compressed_count += 1
                del bb[key]

            # Wave 8 Ultra: also compress Q6_K hc_attn_up & hc_ffn_up -> W4_G32 for hc_w4_up_and_mix_pre (9.75 us!)
            if self.use_wave8_ultra:
                for up_key in ("hc_attn_up.weight", "hc_ffn_up.weight"):
                    t_up = bb.get(up_key)
                    if t_up is None or (il, up_key) in self.hc_w4:
                        continue
                    K, M = int(t_up.shape[0]), int(t_up.shape[1])
                    row_bytes = int(t_up.n_bytes) // M
                    raw_cpu = t_up.data.cpu().numpy().reshape(M, row_bytes)
                    w_np = gq.dequantize(raw_cpu, gguf.GGMLQuantizationType(t_up.ggml_type_id))
                    w_gpu = torch.from_numpy(np.ascontiguousarray(w_np, dtype=np.float32)).to(self.device)
                    w_q4, w_sc = quantize_w4_g32(w_gpu)
                    self.hc_w4[(il, up_key)] = (w_q4, w_sc)
                    freed_bytes += int(t_up.n_bytes) - (w_q4.nbytes + w_sc.nbytes)
                    compressed_count += 1
                    del w_gpu, bb[up_key]

        torch.cuda.empty_cache()
        if self.verbose:
            print(
                f"[Phase1C W4_G32 Backbone] Compressed {compressed_count} trunk backbone matrices to W4_G32 "
                f"(net VRAM saved: {freed_bytes / (1024**2):.1f} MB)",
                flush=True,
            )

    def _allocate_states(self) -> None:
        self.gdn_states: Dict[int, DeltaNetLayerState] = {}
        self.qsa_states: Dict[int, QSALayerState] = {}
        self.ple_conv_states: Dict[int, torch.Tensor] = {}

        max_pool_blocks = (self.max_ctx + self.kpool - 1) // self.kpool
        max_super_blocks = (max_pool_blocks + 3) // 4
        ple_hist = (self.ple_conv_kernel - 1) * self.ple_ngram  # (4-1)*3 = 9

        for il in range(self.n_layers):
            if self.loader.layers[il].kind == "DeltaNet":
                s_dtype = torch.bfloat16 if self.use_wave8_ultra else torch.float32
                self.gdn_states[il] = DeltaNetLayerState(
                    conv_state=torch.zeros((self.ssm_conv_kernel - 1, self.ssm_conv_dim), device=self.device, dtype=torch.float32),
                    state_s=torch.zeros((self.ssm_num_v_heads, self.ssm_head_dim, self.ssm_head_dim), device=self.device, dtype=s_dtype),
                )
            else:
                if self.kv_mode == "int4":
                    self.qsa_states[il] = QSALayerState(
                        k_int8=None,
                        v_int8=None,
                        k_scale=None,
                        v_scale=None,
                        k_pool=None,
                        idx_k_ring=torch.zeros((self.kpool, self.idx_dim), device=self.device, dtype=torch.float32),
                        k_int4=torch.zeros((self.max_ctx, self.n_head_kv, self.head_dim // 2), device=self.device, dtype=torch.uint8),
                        v_int4=torch.zeros((self.max_ctx, self.n_head_kv, self.head_dim // 2), device=self.device, dtype=torch.uint8),
                        k_scale_f16=torch.ones((self.max_ctx, self.n_head_kv, self.head_dim // 32), device=self.device, dtype=torch.float16),
                        v_scale_f16=torch.ones((self.max_ctx, self.n_head_kv, self.head_dim // 32), device=self.device, dtype=torch.float16),
                        k_pool_int8=torch.zeros((max_pool_blocks, self.idx_dim), device=self.device, dtype=torch.int8),
                        k_pool_scale=torch.ones((max_pool_blocks,), device=self.device, dtype=torch.float32),
                        k_super_int8=torch.zeros((max_super_blocks, self.idx_dim), device=self.device, dtype=torch.int8),
                        k_super_scale=torch.ones((max_super_blocks,), device=self.device, dtype=torch.float32),
                    )
                else:
                    self.qsa_states[il] = QSALayerState(
                        k_int8=torch.zeros((self.max_ctx, self.n_head_kv, self.head_dim), device=self.device, dtype=torch.int8),
                        v_int8=torch.zeros((self.max_ctx, self.n_head_kv, self.head_dim), device=self.device, dtype=torch.int8),
                        k_scale=torch.ones((self.max_ctx, self.n_head_kv), device=self.device, dtype=torch.float32),
                        v_scale=torch.ones((self.max_ctx, self.n_head_kv), device=self.device, dtype=torch.float32),
                        k_pool=torch.zeros((max_pool_blocks, self.idx_dim), device=self.device, dtype=torch.bfloat16),
                        idx_k_ring=torch.zeros((self.kpool, self.idx_dim), device=self.device, dtype=torch.float32),
                        k_pool_int8=torch.zeros((max_pool_blocks, self.idx_dim), device=self.device, dtype=torch.int8),
                        k_pool_scale=torch.ones((max_pool_blocks,), device=self.device, dtype=torch.float32),
                        k_super_int8=torch.zeros((max_super_blocks, self.idx_dim), device=self.device, dtype=torch.int8),
                        k_super_scale=torch.ones((max_super_blocks,), device=self.device, dtype=torch.float32),
                    )
            if il in self.ple_layers:
                self.ple_conv_states[il] = torch.zeros((ple_hist, self.hc_dim), device=self.device, dtype=torch.float32)

    def _allocate_scratch(self) -> None:
        dev = self.device
        # Hyper-connection scratch
        self._res_hc = torch.empty((self.hc, self.n_embd), device=dev, dtype=torch.bfloat16)
        self._hc_xn = torch.empty((self.hc, self.n_embd), device=dev, dtype=torch.bfloat16)
        self._hc_lo_inj = torch.empty((self.hc_lr + self.hc,), device=dev, dtype=torch.float32)
        self._hc_lo_only = torch.empty((self.hc_lr,), device=dev, dtype=torch.float32)
        self._hc_gate = torch.empty((self.hc_dim,), device=dev, dtype=torch.bfloat16)
        self._cur = torch.empty((self.n_embd,), device=dev, dtype=torch.bfloat16)
        self._block_out = torch.empty((self.n_embd,), device=dev, dtype=torch.bfloat16)

        # PLE scratch
        self._ple_key = torch.empty((self.hc_dim,), device=dev, dtype=torch.bfloat16)
        self._ple_val = torch.empty((self.n_embd,), device=dev, dtype=torch.bfloat16)
        self._ple_gated = torch.empty((self.hc, self.n_embd), device=dev, dtype=torch.float32)
        self._ple_normed = torch.empty((self.hc, self.n_embd), device=dev, dtype=torch.float32)

        # DeltaNet scratch
        self._gdn_qkvz = torch.empty((self.ssm_conv_dim + self.ssm_num_v_heads * self.ssm_head_dim,), device=dev, dtype=torch.bfloat16)
        self._gdn_ba = torch.empty((2 * self.ssm_num_v_heads,), device=dev, dtype=torch.float32)
        self._gdn_q = torch.empty((self.ssm_num_k_heads, self.ssm_head_dim), device=dev, dtype=torch.float32)
        self._gdn_k = torch.empty((self.ssm_num_k_heads, self.ssm_head_dim), device=dev, dtype=torch.float32)
        self._gdn_v = torch.empty((self.ssm_num_v_heads, self.ssm_head_dim), device=dev, dtype=torch.float32)
        self._gdn_out = torch.empty((self.ssm_num_v_heads * self.ssm_head_dim,), device=dev, dtype=torch.bfloat16)

        # QSA + Indexer scratch
        self._idx_k_raw = torch.empty((self.idx_dim,), device=dev, dtype=torch.float32)
        self._idx_q = torch.empty((self.n_idx_head * self.idx_dim,), device=dev, dtype=torch.float32)
        self._idx_scores = torch.empty(((self.max_ctx + self.kpool - 1) // self.kpool,), device=dev, dtype=torch.float32)
        self._qsa_qfull = torch.empty((self.n_head_q * 2 * self.head_dim,), device=dev, dtype=torch.bfloat16)
        self._qsa_k = torch.empty((self.n_head_kv * self.head_dim,), device=dev, dtype=torch.bfloat16)
        self._qsa_v = torch.empty((self.n_head_kv * self.head_dim,), device=dev, dtype=torch.bfloat16)
        self._qsa_qrot = torch.empty((self.n_head_q, self.head_dim), device=dev, dtype=torch.float32)
        self._qsa_pout = torch.empty((self.n_head_q, 4, self.head_dim), device=dev, dtype=torch.float32)
        self._qsa_pm = torch.empty((self.n_head_q, 4), device=dev, dtype=torch.float32)
        self._qsa_pl = torch.empty((self.n_head_q, 4), device=dev, dtype=torch.float32)
        self._qsa_out = torch.empty((self.n_head_q, self.head_dim), device=dev, dtype=torch.bfloat16)

        # MoE FFN scratch
        self._router_logits = torch.empty((self.n_experts,), device=dev, dtype=torch.float32)
        self._router_logits_bf16 = torch.empty((self.n_experts,), device=dev, dtype=torch.bfloat16)
        self._topk_ids = torch.empty((self.top_k,), device=dev, dtype=torch.int32)
        self._topk_weights = torch.empty((self.top_k,), device=dev, dtype=torch.float32)
        self._moe_gate = torch.empty((self.top_k, self.n_ff_exp), device=dev, dtype=torch.bfloat16)
        self._moe_up = torch.empty((self.top_k, self.n_ff_exp), device=dev, dtype=torch.bfloat16)
        self._moe_act = torch.empty((self.top_k, self.n_ff_exp), device=dev, dtype=torch.bfloat16)
        self._moe_down = torch.empty((self.top_k, self.n_embd), device=dev, dtype=torch.bfloat16)

        # Shared expert scratch
        self._sh_gate = torch.empty((self.n_ff_shexp,), device=dev, dtype=torch.bfloat16)
        self._sh_up = torch.empty((self.n_ff_shexp,), device=dev, dtype=torch.bfloat16)
        self._sh_act = torch.empty((self.n_ff_shexp,), device=dev, dtype=torch.bfloat16)
        self._sh_down = torch.empty((self.n_embd,), device=dev, dtype=torch.bfloat16)
        self._sh_gate_scalar = torch.empty((1,), device=dev, dtype=torch.float32)

        # LM head logits scratch
        self._logits = torch.empty((self.vocab_size,), device=dev, dtype=torch.float32)

        # Reusable pinned CPU -> GPU pointer staging buffers (eliminates 120 torch.tensor allocs/tok!)
        self._moe_ptrs_cpu = torch.empty((3, self.top_k), dtype=torch.int64, pin_memory=True)
        self._moe_ptrs_gpu = torch.empty((3, self.top_k), device=dev, dtype=torch.int64)

        # Static Wave 2D CUDAGraph scratch buffers (ZERO dynamic allocations during replay!)
        self._ple_emb_gpu = torch.empty((self.n_embd,), device=dev, dtype=torch.bfloat16)
        self._topk_ids_i64 = torch.empty((self.top_k,), device=dev, dtype=torch.int64)
        self._qsa_attn_inject = torch.empty((self.hc,), device=dev, dtype=torch.float32)
        self._qsa_q_in = torch.empty((self.n_head_q, self.head_dim), device=dev, dtype=torch.bfloat16)
        self._qsa_gate = torch.empty((self.n_head_q, self.head_dim), device=dev, dtype=torch.bfloat16)
        self._argmax_out = torch.empty((1,), device=dev, dtype=torch.int64)
        self._graphs_captured: bool = False
        self._graph_pool = None
        self._g_layer0: Optional[torch.cuda.CUDAGraph] = None
        self._g_ple_1_2_qsa3_pre: Optional[torch.cuda.CUDAGraph] = None
        self._g_triplet_pre: Dict[int, torch.cuda.CUDAGraph] = {}
        self._g_qsa_post_moe: Dict[int, torch.cuda.CUDAGraph] = {}
        self._g_tail_exact: Optional[torch.cuda.CUDAGraph] = None
        self._g_tail_c2f: Optional[torch.cuda.CUDAGraph] = None

        # Wave 4+5 Q8_1 __dp4a & Zero-Split 2-Graph CUDAGraph scratch buffers
        self._x_q8_256 = torch.empty(((256 // 32) * 36,), device=dev, dtype=torch.uint8)
        self._x_q8_512 = torch.empty(((512 // 32) * 36,), device=dev, dtype=torch.uint8)
        self._x_q8_2048 = torch.empty(((2048 // 32) * 36,), device=dev, dtype=torch.uint8)
        self._x_q8_4096 = torch.empty(((4096 // 32) * 36,), device=dev, dtype=torch.uint8)
        self._x_q8_8192 = torch.empty(((8192 // 32) * 36,), device=dev, dtype=torch.uint8)
        self._moe_act_q8 = torch.empty((self.top_k, (self.n_ff_exp // 32) * 36), device=dev, dtype=torch.uint8)
        self._d_pos = torch.zeros((1,), device=dev, dtype=torch.int32)
        self._sel_tokens_gpu = torch.empty((2064,), device=dev, dtype=torch.int32)
        self._d_n_sel = torch.empty((1,), device=dev, dtype=torch.int32)
        self._idx_q_i8 = torch.empty((self.n_idx_head, self.idx_dim), device=dev, dtype=torch.int8)
        self._idx_q_sc = torch.empty((self.n_idx_head,), device=dev, dtype=torch.float32)
        self._idx_top_super = torch.empty((1024,), device=dev, dtype=torch.int32)
        self._zs_captured: bool = False
        self._zs_pool = None
        self._g_zs_layer0: Optional[torch.cuda.CUDAGraph] = None
        self._g_zs_1_to_39: Optional[torch.cuda.CUDAGraph] = None
        self._g_zs_1_to_39_c2f: Optional[torch.cuda.CUDAGraph] = None
        self._qsa_fast_scratch = QSAFastInt4Scratch(dev, self.n_head_q, self.head_dim, n_splits=16)
        self._refresh_vram_masks()

    # -------------------------------------------------------------------------
    # State Management & Fast Multi-Context Seeding
    # -------------------------------------------------------------------------

    def reset_state(self) -> None:
        """Reset all DeltaNet states, QSA KV caches, PLE conv state, GPU d_pos, and token history."""
        for st in self.gdn_states.values():
            st.conv_state.zero_()
            st.state_s.zero_()
        for st in self.qsa_states.values():
            st.idx_k_ring.zero_()
        for pcs in self.ple_conv_states.values():
            pcs.zero_()
        self._d_pos.zero_()
        self.cur_pos = 0
        self.prev_tokens.clear()
        self.reset_telemetry()
        if self._prefetcher is not None:
            self._prefetcher.clear_staging()

    def seed_kv_context(self, target_ctx: int) -> None:
        """Populate realistic random INT8/INT4 KV + 2-level indexer keys up to `target_ctx` in < 0.2s."""
        assert 0 <= target_ctx < self.max_ctx, f"target_ctx={target_ctx} must be in [0, {self.max_ctx})"
        self.reset_state()
        if target_ctx == 0:
            return
        n_blocks = target_ctx // self.kpool
        n_super = n_blocks // 4
        gen = torch.Generator(device=self.device)
        gen.manual_seed(1234)
        for st in self.qsa_states.values():
            if st.k_int4 is not None and st.v_int4 is not None:
                st.k_int4[:target_ctx].random_(0, 256, generator=gen)
                st.v_int4[:target_ctx].random_(0, 256, generator=gen)
                st.k_scale_f16[:target_ctx].fill_(0.02)
                st.v_scale_f16[:target_ctx].fill_(0.02)
            elif st.k_int8 is not None and st.v_int8 is not None:
                st.k_int8[:target_ctx].random_(-127, 128, generator=gen)
                st.v_int8[:target_ctx].random_(-127, 128, generator=gen)
                st.k_scale[:target_ctx].fill_(0.02)
                st.v_scale[:target_ctx].fill_(0.02)
                if st.k_pool is not None and n_blocks > 0:
                    st.k_pool[:n_blocks].normal_(0.0, 0.25, generator=gen)
            if st.k_pool_int8 is not None and n_blocks > 0:
                st.k_pool_int8[:n_blocks].random_(-127, 128, generator=gen)
                st.k_pool_scale[:n_blocks].fill_(0.02)
            if st.k_super_int8 is not None and n_super > 0:
                st.k_super_int8[:n_super].random_(-127, 128, generator=gen)
                st.k_super_scale[:n_super].fill_(0.02)
        self._d_pos.fill_(target_ctx)
        self.cur_pos = target_ctx
        self.prev_tokens = [100, 200, 300]
        torch.cuda.synchronize(self.device)

    # -------------------------------------------------------------------------
    # Fast Primitives
    # -------------------------------------------------------------------------

    def _embed_token_bf16(self, token_id: int) -> torch.Tensor:
        """Dequantize 1 row of `token_embd.weight` (IQ4_NL, [2048, 248320]) -> [2048] BF16 on GPU.

        Supports both GPU-resident and CPU-resident (`token_embd_on_cpu=True`, 0 MB VRAM!) tables.
        """
        tid = int(token_id) % self.vocab_size
        off = tid * self._tok_row_bytes
        raw = self._tok_embd.data[off : off + self._tok_row_bytes]
        is_cpu = (raw.device.type == "cpu")
        lut = self._iq4_lut_cpu if is_cpu else self._iq4_lut

        if self._tok_embd.ggml_type == "IQ4_NL":
            blks = raw.view(-1, 18)  # [64, 18]
            d = blks[:, :2].contiguous().view(torch.float16).float()  # [64, 1]
            qs = blks[:, 2:]  # [64, 16]
            lo = lut[(qs & 0x0F).long()]
            hi = lut[(qs >> 4).long()]
            out = (torch.cat([lo, hi], dim=1) * d).reshape(self.n_embd).to(torch.bfloat16)
        elif self._tok_embd.ggml_type == "BF16":
            out = raw.view(torch.bfloat16).reshape(self.n_embd)
        elif self._tok_embd.ggml_type == "F16":
            out = raw.view(torch.float16).reshape(self.n_embd).to(torch.bfloat16)
        else:
            out = raw.view(torch.float32).reshape(self.n_embd).to(torch.bfloat16)

        return out.to(self.device, non_blocking=True) if is_cpu else out

    @staticmethod
    def _rms_norm_f32(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
        inv_rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
        return x * inv_rms * w

    def _apply_partial_rope_f32(self, x: torch.Tensor, pos: int) -> torch.Tensor:
        half_r = self.rope_dim // 2
        c = self.rope_cos[pos]
        s = self.rope_sin[pos]
        x1 = x[..., :half_r]
        x2 = x[..., half_r : self.rope_dim]
        rot1 = x1 * c - x2 * s
        rot2 = x1 * s + x2 * c
        if x.shape[-1] == self.rope_dim:
            return torch.cat([rot1, rot2], dim=-1)
        return torch.cat([rot1, rot2, x[..., self.rope_dim :]], dim=-1)

    def _hc_pre(
        self,
        w_norm_bf16: torch.Tensor,
        w_down_inject: GGUFTensor,
        w_up: GGUFTensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        hc_rms_norm(self._res_hc, w_norm_bf16, eps=self.eps, out=self._hc_xn)
        gemv_gguf(
            w_down_inject.data,
            self._hc_xn.view(-1),
            self._hc_lo_inj,
            w_down_inject.ggml_type_id,
            self.hc_lr + self.hc,
            self.hc_dim,
        )
        self._hc_lo_inj.mul_(1.0 / float(self.hc))
        lo_bf16 = F.silu(self._hc_lo_inj[: self.hc_lr]).to(torch.bfloat16)
        inject_f32 = self._hc_lo_inj[self.hc_lr :]
        gemv_gguf(
            w_up.data,
            lo_bf16,
            self._hc_gate,
            w_up.ggml_type_id,
            self.hc_dim,
            self.hc_lr,
        )
        hc_mix_pre(self._hc_xn, self._hc_gate.view(self.hc, self.n_embd), out=self._cur)
        return self._cur, inject_f32

    def _run_deltanet_layer(self, il: int, cur: torch.Tensor) -> torch.Tensor:
        bb = self.loader.layers[il].backbone
        st = self.gdn_states[il]

        wqkvz = bb["attn_qkv_gate.weight"]
        gemv_gguf(wqkvz.data, cur, self._gdn_qkvz, wqkvz.ggml_type_id, wqkvz.shape[1], self.n_embd)
        qkv_mixed = self._gdn_qkvz[: self.ssm_conv_dim]
        z_gate = self._gdn_qkvz[self.ssm_conv_dim :].view(self.ssm_num_v_heads, self.ssm_head_dim)

        wba = bb["ssm_beta_alpha.weight"]
        gemv_gguf(wba.data, cur, self._gdn_ba, wba.ggml_type_id, 2 * self.ssm_num_v_heads, self.n_embd)
        beta_raw = self._gdn_ba[: self.ssm_num_v_heads]
        alpha_raw = self._gdn_ba[self.ssm_num_v_heads :]

        gdn_decode_step(
            qkv_mixed=qkv_mixed,
            z_gate=z_gate,
            beta_raw=beta_raw,
            alpha_raw=alpha_raw,
            ssm_dt=bb["ssm_dt.bias"].data,
            ssm_a=bb["ssm_a"].data,
            conv_state=st.conv_state,
            conv_weight=self.ssm_conv_w_f32[il],
            state_s=st.state_s,
            ssm_norm=bb["ssm_norm.weight"].data,
            eps_norm=self.eps,
            num_k_heads=self.ssm_num_k_heads,
            num_v_heads=self.ssm_num_v_heads,
            head_dim=self.ssm_head_dim,
            q_buf=self._gdn_q,
            k_buf=self._gdn_k,
            v_buf=self._gdn_v,
            out=self._gdn_out,
        )

        wout = bb["ssm_out.weight"]
        gemv_gguf(wout.data, self._gdn_out, self._block_out, wout.ggml_type_id, self.n_embd, wout.shape[0])
        return self._block_out

    def _run_qsa_layer(self, il: int, cur: torch.Tensor, pos: int) -> torch.Tensor:
        bb = self.loader.layers[il].backbone
        st = self.qsa_states[il]

        # 1. MQA Indexer (kpool=4, top_k=2048)
        wk_idx = bb["indexer.k_proj.weight"]
        gemv_gguf(wk_idx.data, cur, self._idx_k_raw, wk_idx.ggml_type_id, self.idx_dim, self.n_embd)
        slot_in_block = pos % self.kpool
        st.idx_k_ring[slot_in_block].copy_(self._idx_k_raw)
        if slot_in_block == self.kpool - 1:
            block_idx = pos // self.kpool
            block_start_pos = pos - (self.kpool - 1)
            k_mean = st.idx_k_ring.mean(dim=0)
            k_normed = self._rms_norm_f32(k_mean, bb["indexer.k_norm.weight"].data, self.eps)
            k_rot = self._apply_partial_rope_f32(k_normed, block_start_pos)
            st.k_pool[block_idx].copy_(k_rot.to(torch.bfloat16))

        wq_idx = bb["indexer.q_proj.weight"]
        gemv_gguf(wq_idx.data, cur, self._idx_q, wq_idx.ggml_type_id, self.n_idx_head * self.idx_dim, self.n_embd)
        q_idx_4 = self._idx_q.view(self.n_idx_head, self.idx_dim)
        q_idx_4 = self._rms_norm_f32(q_idx_4, bb["indexer.q_norm.weight"].data, self.eps)
        q_idx_4 = self._apply_partial_rope_f32(q_idx_4, pos).contiguous()

        sel_tokens = qsa_mqa_indexer_select(
            q_idx=q_idx_4,
            k_pool=st.k_pool,
            seq_len=pos + 1,
            kpool=self.kpool,
            indexer_top_k=self.idx_top_k,
            scores_buf=self._idx_scores,
        )

        # 2. Q (interleaved [q|gate] per head), K, V projections
        wq = bb["attn_q.weight"]
        wk = bb["attn_k.weight"]
        wv = bb["attn_v.weight"]
        gemv_gguf(wq.data, cur, self._qsa_qfull, wq.ggml_type_id, self.n_head_q * 2 * self.head_dim, self.n_embd)
        gemv_gguf(wk.data, cur, self._qsa_k, wk.ggml_type_id, self.n_head_kv * self.head_dim, self.n_embd)
        gemv_gguf(wv.data, cur, self._qsa_v, wv.ggml_type_id, self.n_head_kv * self.head_dim, self.n_embd)

        q_paired = self._qsa_qfull.view(self.n_head_q, 2, self.head_dim)
        q_in = q_paired[:, 0, :].contiguous()
        gate = q_paired[:, 1, :].contiguous()
        k_in = self._qsa_k.view(self.n_head_kv, self.head_dim)
        v_in = self._qsa_v.view(self.n_head_kv, self.head_dim)

        # 3. Fused Q/K RMSNorm + partial RoPE + INT8 KV quantize + Sparse Flash-Decode + sigmoid(gate)
        qsa_decode_step(
            q_in=q_in,
            k_in=k_in,
            v_in=v_in,
            gate=gate,
            q_norm_w=bb["attn_q_norm.weight"].data,
            k_norm_w=bb["attn_k_norm.weight"].data,
            cos_pos=self.rope_cos[pos],
            sin_pos=self.rope_sin[pos],
            k_int8=st.k_int8,
            v_int8=st.v_int8,
            k_scale=st.k_scale,
            v_scale=st.v_scale,
            pos=pos,
            sel_tokens=sel_tokens,
            rope_dim=self.rope_dim,
            eps=self.eps,
            n_splits=4,
            q_rot_buf=self._qsa_qrot,
            partial_out=self._qsa_pout,
            partial_m=self._qsa_pm,
            partial_l=self._qsa_pl,
            out=self._qsa_out,
        )

        # 4. Output projection
        wo = bb["attn_output.weight"]
        gemv_gguf(wo.data, self._qsa_out.view(-1), self._block_out, wo.ggml_type_id, self.n_embd, self.n_head_q * self.head_dim)
        return self._block_out

    def _stage_cold_expert_dma(
        self,
        il: int,
        eid: int,
        ht_g: HybridExpertTensor,
        ht_u: HybridExpertTensor,
        ht_d: HybridExpertTensor,
    ) -> _StagedExpertEntry:
        """Stage a single un-prefetched cold expert via bulk cudaMemcpyAsync into the 24 MB GPU ring!
        58.15x faster than uncoalesced zero-copy PCIe reads!
        """
        pf = self._prefetcher
        assert pf is not None
        slot = pf._next_slot
        pf._next_slot = (pf._next_slot + 1) % pf.n_slots

        old_owner = pf._slot_owner[slot]
        if old_owner is not None:
            pf._staged.pop(old_owner, None)

        p_slot_g = int(ht_g.slot_idx_cpu[eid])
        p_slot_u = int(ht_u.slot_idx_cpu[eid])
        p_slot_d = int(ht_d.slot_idx_cpu[eid])

        with torch.cuda.stream(pf.stream_dma):
            pf.ring_buf[slot, 0, : ht_g.expert_stride_bytes].copy_(ht_g.pinned_buf[p_slot_g], non_blocking=True)
            pf.ring_buf[slot, 1, : ht_u.expert_stride_bytes].copy_(ht_u.pinned_buf[p_slot_u], non_blocking=True)
            pf.ring_buf[slot, 2, : ht_d.expert_stride_bytes].copy_(ht_d.pinned_buf[p_slot_d], non_blocking=True)
            ev = pf._slot_events[slot]
            ev.record(pf.stream_dma)

        slot_base = pf._ring_base_ptr + slot * pf._slot_stride_bytes
        key = (il, int(eid))
        entry = _StagedExpertEntry(
            layer_idx=il,
            expert_id=int(eid),
            slot=slot,
            gate_ptr=slot_base + 0 * pf.max_proj_bytes,
            up_ptr=slot_base + 1 * pf.max_proj_bytes,
            down_ptr=slot_base + 2 * pf.max_proj_bytes,
            event=ev,
        )
        pf._staged[key] = entry
        pf._slot_owner[slot] = key
        return entry

    def _run_moe_ffn(self, il: int, cur: torch.Tensor) -> torch.Tensor:
        lw = self.loader.layers[il]
        bb = lw.backbone
        exps = lw.routed_experts

        # 1. Router (F32 [256, 2048]) -> FP32 softmax + Top-8 + renorm
        w_router = bb["ffn_gate_inp.weight"].data  # FP32 [256, 2048]
        torch.mv(w_router, cur.float(), out=self._router_logits)
        moe_router_topk(
            self._router_logits,
            top_k=self.top_k,
            renorm=True,
            weights_scale=1.0,
            topk_ids=self._topk_ids,
            topk_weights=self._topk_weights,
        )

        ht_gate = exps["ffn_gate_exps.weight"]
        ht_up = exps["ffn_up_exps.weight"]
        ht_down = exps["ffn_down_exps.weight"]

        if self.use_dma_staging or self.tau_cold > 0.0 or self.use_lru_cache:
            # --- Wave 2 Fast Path: Bulk DMA Staging + Optional Cold-Tail Gating + LRU ---
            ensure_expert_location_meta(ht_gate)
            ensure_expert_location_meta(ht_up)
            ensure_expert_location_meta(ht_down)

            ids_list = self._topk_ids.cpu().tolist()
            if self.profile_expert_freqs:
                for eid in ids_list:
                    self.expert_freqs[il, eid] += 1
                    if ht_gate.is_vram_cpu[eid]:
                        self.vram_expert_hits += 1
                self.total_expert_calls += self.top_k

            # Optional cold-tail gating (skips low-weight un-staged cold experts & renorms to 1.0!)
            active_weights = self._topk_weights
            if self.tau_cold > 0.0:
                staged_flags = [
                    (self._prefetcher is not None and (il, int(eid)) in self._prefetcher._staged)
                    for eid in ids_list
                ]
                staged_mask = torch.tensor(staged_flags, device=self.device, dtype=torch.bool)
                _, gated_w, active_mask = apply_cold_tail_gating(
                    self._topk_ids,
                    self._topk_weights,
                    ht_gate.is_vram_gpu,
                    tau_cold=self.tau_cold,
                    is_staged_mask=staged_mask,
                )
                active_flags = active_mask.cpu().tolist()
                kept_indices = [i for i, keep in enumerate(active_flags) if keep]
                self.skipped_cold_tail += (self.top_k - len(kept_indices))
                active_ids_list = [ids_list[i] for i in kept_indices]
                active_weights = gated_w[kept_indices].contiguous()
            else:
                active_ids_list = ids_list

            k_active = len(active_ids_list)
            cur_stream = torch.cuda.current_stream(self.device)

            # Build GDDR6-only pointer tables (NEVER uncoalesced zero-copy PCIe when use_dma_staging=True!)
            gate_ptrs_list: List[int] = []
            up_ptrs_list: List[int] = []
            down_ptrs_list: List[int] = []

            for eid in active_ids_list:
                if ht_gate.is_vram_cpu[eid]:
                    v_slot_g = int(ht_gate.slot_idx_cpu[eid])
                    v_slot_u = int(ht_up.slot_idx_cpu[eid])
                    v_slot_d = int(ht_down.slot_idx_cpu[eid])
                    gate_ptrs_list.append(ht_gate._vram_base_ptr + v_slot_g * ht_gate.expert_stride_bytes)
                    up_ptrs_list.append(ht_up._vram_base_ptr + v_slot_u * ht_up.expert_stride_bytes)
                    down_ptrs_list.append(ht_down._vram_base_ptr + v_slot_d * ht_down.expert_stride_bytes)
                    self.vram_hits += 1
                elif self.use_dma_staging and self._prefetcher is not None:
                    entry = self._prefetcher._staged.get((il, int(eid)))
                    if entry is not None:
                        self.dma_hits += 1
                    else:
                        # Un-prefetched miss -> bulk DMA stage on stream_dma (58.15x faster than zero-copy!)
                        entry = self._stage_cold_expert_dma(il, int(eid), ht_gate, ht_up, ht_down)
                        self.pcie_misses += 1
                    cur_stream.wait_event(entry.event)
                    gate_ptrs_list.append(entry.gate_ptr)
                    up_ptrs_list.append(entry.up_ptr)
                    down_ptrs_list.append(entry.down_ptr)
                else:
                    # Fallback if only tau_cold/lru enabled without dma_staging
                    p_slot_g = int(ht_gate.slot_idx_cpu[eid])
                    p_slot_u = int(ht_up.slot_idx_cpu[eid])
                    p_slot_d = int(ht_down.slot_idx_cpu[eid])
                    gate_ptrs_list.append(ht_gate._pinned_dev_base_ptr + p_slot_g * ht_gate.expert_stride_bytes)
                    up_ptrs_list.append(ht_up._pinned_dev_base_ptr + p_slot_u * ht_up.expert_stride_bytes)
                    down_ptrs_list.append(ht_down._pinned_dev_base_ptr + p_slot_d * ht_down.expert_stride_bytes)
                    self.pcie_misses += 1

            # Copy into pre-allocated pinned CPU -> GPU pointer table (zero per-layer allocations!)
            ptrs_cpu = self._moe_ptrs_cpu
            for i in range(k_active):
                ptrs_cpu[0, i] = gate_ptrs_list[i]
                ptrs_cpu[1, i] = up_ptrs_list[i]
                ptrs_cpu[2, i] = down_ptrs_list[i]
            self._moe_ptrs_gpu[:, :k_active].copy_(ptrs_cpu[:, :k_active], non_blocking=True)
            gate_ptrs = self._moe_ptrs_gpu[0, :k_active]
            up_ptrs = self._moe_ptrs_gpu[1, :k_active]
            down_ptrs = self._moe_ptrs_gpu[2, :k_active]

            moe_gate_sub = self._moe_gate[:k_active]
            moe_up_sub = self._moe_up[:k_active]
            moe_act_sub = self._moe_act[:k_active]
            moe_down_sub = self._moe_down[:k_active]

            moe_batched_gemv_gguf(
                None, cur, None, moe_gate_sub, ht_gate.ggml_type_id, ht_gate.N_out, ht_gate.K, k_active, 0,
                ptr_table=gate_ptrs,
            )
            moe_batched_gemv_gguf(
                None, cur, None, moe_up_sub, ht_up.ggml_type_id, ht_up.N_out, ht_up.K, k_active, 0,
                ptr_table=up_ptrs,
            )
            moe_swiglu_fuse(moe_gate_sub, moe_up_sub, out=moe_act_sub)
            moe_batched_gemv_gguf(
                None, moe_act_sub, None, moe_down_sub, ht_down.ggml_type_id, ht_down.N_out, ht_down.K, k_active, 0,
                ptr_table=down_ptrs,
            )

            # Optional online LRU promotion
            if self.use_lru_cache and self._lru_cache is not None:
                self._lru_cache.record_access(il, active_ids_list, ht_gate.is_vram_cpu)
                self._lru_cache.maybe_promote(il, exps)

            out_experts_for_reduce = moe_down_sub
            weights_for_reduce = active_weights
        else:
            # --- Wave 1 Exact Path (100% unchanged!) ---
            if self.profile_expert_freqs:
                ids_cpu = self._topk_ids.cpu().tolist()
                for eid in ids_cpu:
                    self.expert_freqs[il, eid] += 1
                    if eid < ht_gate.n_vram:
                        self.vram_expert_hits += 1
                        self.vram_hits += 1
                    else:
                        self.pcie_misses += 1
                self.total_expert_calls += self.top_k

            ids_i64 = self._topk_ids.long()
            moe_batched_gemv_gguf(
                None, cur, None, self._moe_gate, ht_gate.ggml_type_id, ht_gate.N_out, ht_gate.K, self.top_k, 0,
                ptr_table=ht_gate.select_ptrs(ids_i64),
            )
            moe_batched_gemv_gguf(
                None, cur, None, self._moe_up, ht_up.ggml_type_id, ht_up.N_out, ht_up.K, self.top_k, 0,
                ptr_table=ht_up.select_ptrs(ids_i64),
            )
            moe_swiglu_fuse(self._moe_gate, self._moe_up, out=self._moe_act)
            moe_batched_gemv_gguf(
                None, self._moe_act, None, self._moe_down, ht_down.ggml_type_id, ht_down.N_out, ht_down.K, self.top_k, 0,
                ptr_table=ht_down.select_ptrs(ids_i64),
            )
            out_experts_for_reduce = self._moe_down
            weights_for_reduce = self._topk_weights

        # 3. Shared Expert + Sigmoid Gate
        w_sh_g = bb["ffn_gate_shexp.weight"]
        w_sh_u = bb["ffn_up_shexp.weight"]
        w_sh_d = bb["ffn_down_shexp.weight"]
        gemv_gguf(w_sh_g.data, cur, self._sh_gate, w_sh_g.ggml_type_id, self.n_ff_shexp, self.n_embd)
        gemv_gguf(w_sh_u.data, cur, self._sh_up, w_sh_u.ggml_type_id, self.n_ff_shexp, self.n_embd)
        moe_swiglu_fuse(self._sh_gate, self._sh_up, out=self._sh_act)
        gemv_gguf(w_sh_d.data, self._sh_act, self._sh_down, w_sh_d.ggml_type_id, self.n_embd, self.n_ff_shexp)

        w_sh_inp = bb["ffn_gate_inp_shexp.weight"].data  # FP32 [2048]
        self._sh_gate_scalar[0] = torch.dot(w_sh_inp, cur.float())

        # 4. Fused Weighted Top-K + Shared Expert Combine
        moe_weighted_reduce(
            out_experts_for_reduce,
            weights_for_reduce,
            shared_out=self._sh_down,
            shared_gate=self._sh_gate_scalar,
            out=self._block_out,
        )
        return self._block_out

    def _run_ple_engram(self, il: int, ple_future: Optional[Future], cur_token: int) -> None:
        bb = self.loader.layers[il].backbone
        if ple_future is not None:
            ple_rows_f32 = ple_future.result()  # [16, 128] FP32 on CPU
        elif self.loader.engram.available and self.ple_head_vocab_sizes:
            row_ids = ple_ngram_hash_host(
                cur_token,
                self.prev_tokens,
                self.ple_ngram,
                self.ple_heads_per_ngram,
                self.ple_eos_token_id,
                self.ple_multipliers,
                self.ple_head_vocab_sizes,
                self.ple_head_offsets,
            )
            ple_rows_f32 = self.loader.engram.gather_ple_rows(row_ids)
        else:
            ple_rows_f32 = torch.zeros((self.ple_n_heads, self.ple_head_dim), dtype=torch.float32)

        ple_emb_bf16 = ple_rows_f32.reshape(self.n_embd).to(device=self.device, dtype=torch.bfloat16)

        w_pk = bb["ple_key.weight"]
        w_pv = bb["ple_value.weight"]
        gemv_gguf(w_pk.data, ple_emb_bf16, self._ple_key, w_pk.ggml_type_id, self.hc_dim, self.n_embd)
        gemv_gguf(w_pv.data, ple_emb_bf16, self._ple_val, w_pv.ggml_type_id, self.n_embd, self.n_embd)

        ple_engram_step(
            hidden=self._res_hc,
            key=self._ple_key.view(self.hc, self.n_embd),
            value=self._ple_val,
            norm_key=self.ple_norm_key_bf16[il],
            norm_query=self.ple_norm_query_bf16[il],
            norm_conv=self.ple_norm_conv_bf16[il],
            conv_state=self.ple_conv_states[il],
            conv_weight=self.ple_conv_w_f32[il],
            dil=self.ple_ngram,
            eps=self.eps,
            gated_buf=self._ple_gated,
            normed_buf=self._ple_normed,
        )

    # -------------------------------------------------------------------------
    # Single-Token Forward Pass (`decode_step` & `decode_step_hidden`)
    # -------------------------------------------------------------------------

    @torch.inference_mode()
    def _decode_trunk_hidden(self, token_id: int, pos: int) -> torch.Tensor:
        """Run embedding + 40 trunk layers + Final HC Mixer -> `self._cur [2048]` BF16."""
        # 0. Prefetch Layer-1 SSD Engram rows asynchronously while Layer 0 runs!
        ple_future: Optional[Future] = None
        if self.ple_layers and self.loader.engram.available and self.ple_head_vocab_sizes:
            row_ids = ple_ngram_hash_host(
                token_id,
                self.prev_tokens,
                self.ple_ngram,
                self.ple_heads_per_ngram,
                self.ple_eos_token_id,
                self.ple_multipliers,
                self.ple_head_vocab_sizes,
                self.ple_head_offsets,
            )
            ple_future = self._ple_executor.submit(self.loader.engram.gather_ple_rows, row_ids)

        # 1. Token embedding -> broadcast across hc=4 streams
        emb = self._embed_token_bf16(token_id)
        self._res_hc.copy_(emb.unsqueeze(0).expand(self.hc, self.n_embd))

        # 2. All 40 trunk layers
        for il in range(self.n_layers):
            if il in self.ple_layers:
                self._run_ple_engram(il, ple_future, token_id)
                ple_future = None

            lw = self.loader.layers[il]
            bb = lw.backbone

            # Pre-Attention HC
            cur, attn_inject = self._hc_pre(
                self.hc_attn_norm_bf16[il],
                bb["hc_attn_down_inject.weight"],
                bb["hc_attn_up.weight"],
            )

            # Wave 2 Lookahead: fire async bulk DMA prefetch for Layer `il`'s MoE cold experts
            # on `stream_dma` so PCIe H2D overlaps completely with Layer `il`'s DeltaNet/QSA!
            if self.use_dma_staging and self._prefetcher is not None:
                self._prefetcher.prefetch_layer_lookahead(
                    il,
                    cur,
                    bb["ffn_gate_inp.weight"].data,
                    lw.routed_experts,
                    top_k=self.top_k,
                )

            # Token Mixer (DeltaNet or QSA)
            if lw.kind == "DeltaNet":
                attn_out = self._run_deltanet_layer(il, cur)
            else:
                attn_out = self._run_qsa_layer(il, cur, pos)

            # Post-Attention HC Combine
            hc_combine_post(self._res_hc, attn_out, attn_inject)

            # Pre-FFN HC
            cur, ffn_inject = self._hc_pre(
                self.hc_ffn_norm_bf16[il],
                bb["hc_ffn_down_inject.weight"],
                bb["hc_ffn_up.weight"],
            )

            # MoE FFN (Top-8 Routed + Gated Shared Expert)
            ffn_out = self._run_moe_ffn(il, cur)

            # Post-FFN HC Combine
            hc_combine_post(self._res_hc, ffn_out, ffn_inject)

        # 3. Final Output HC Mixer (no inject!)
        hc_rms_norm(self._res_hc, self.output_hc_norm_bf16, eps=self.eps, out=self._hc_xn)
        gemv_gguf(
            self.output_hc_down.data,
            self._hc_xn.view(-1),
            self._hc_lo_only,
            self.output_hc_down.ggml_type_id,
            self.hc_lr,
            self.hc_dim,
        )
        lo_bf16 = F.silu(self._hc_lo_only * (1.0 / float(self.hc))).to(torch.bfloat16)
        gemv_gguf(
            self.output_hc_up.data,
            lo_bf16,
            self._hc_gate,
            self.output_hc_up.ggml_type_id,
            self.hc_dim,
            self.hc_lr,
        )
        hc_mix_pre(self._hc_xn, self._hc_gate.view(self.hc, self.n_embd), out=self._cur)

        # Update sequence state
        self.prev_tokens.append(int(token_id))
        if len(self.prev_tokens) > self.ple_ngram:
            self.prev_tokens = self.prev_tokens[-self.ple_ngram :]
        self.cur_pos = pos + 1
        return self._cur

    @torch.inference_mode()
    def decode_step(self, token_id: int, pos: Optional[int] = None) -> torch.Tensor:
        """Execute 1 exact B=1 forward step -> logits [248320] FP32 (or C2F top-1k scattered)."""
        if pos is None:
            pos = self.cur_pos
        if pos >= self.max_ctx:
            raise ValueError(f"Position {pos} exceeds max_ctx={self.max_ctx}")

        cur = self._decode_trunk_hidden(token_id, pos)

        if self.c2f_lm_head is not None:
            return self.c2f_lm_head(cur)
        if self.use_c2f_lm_head and self._c2f_head is not None:
            top1_id, top1_val, (tok_ids, sub_logits) = self._c2f_head.forward(
                cur, self._lm_head.data, self._lm_head.ggml_type_id
            )
            self._last_c2f_result = (top1_id, top1_val, tok_ids, sub_logits)
            self._logits.fill_(-1e9)
            self._logits.scatter_(0, tok_ids.long(), sub_logits)
            return self._logits

        gemv_gguf(
            self._lm_head.data,
            cur,
            self._logits,
            self._lm_head.ggml_type_id,
            self.vocab_size,
            self.n_embd,
        )
        return self._logits

    @torch.inference_mode()
    def decode_step_greedy(self, token_id: int, pos: Optional[int] = None) -> int:
        """Fastest B=1 greedy step: uses direct C2F-64 argmax (276 us, ZERO 248K scatter!) when enabled."""
        if pos is None:
            pos = self.cur_pos
        if pos >= self.max_ctx:
            raise ValueError(f"Position {pos} exceeds max_ctx={self.max_ctx}")

        cur = self._decode_trunk_hidden(token_id, pos)

        if self.use_c2f_lm_head and self._c2f_head is not None:
            top1_id, top1_val, (tok_ids, sub_logits) = self._c2f_head.forward(
                cur, self._lm_head.data, self._lm_head.ggml_type_id
            )
            self._last_c2f_result = (top1_id, top1_val, tok_ids, sub_logits)
            return int(top1_id.item())

        if self.c2f_lm_head is not None:
            logits = self.c2f_lm_head(cur)
        else:
            gemv_gguf(
                self._lm_head.data,
                cur,
                self._logits,
                self._lm_head.ggml_type_id,
                self.vocab_size,
                self.n_embd,
            )
            logits = self._logits
        return int(torch.argmax(logits).item())

    # -------------------------------------------------------------------------
    # High-Level Generation API
    # -------------------------------------------------------------------------

    @torch.inference_mode()
    def generate(
        self,
        prompt_text: str,
        max_new_tokens: int = 64,
        greedy: bool = True,
        temperature: float = 0.7,
        top_k: int = 20,
        use_chat_template: bool = True,
    ) -> Dict[str, Any]:
        """Prefill `prompt_text` and decode up to `max_new_tokens`, returning text & telemetry."""
        self.reset_state()
        tok = self.loader.tokenizer
        if use_chat_template and "<|im_start|>" not in prompt_text:
            formatted = (
                "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
                f"<|im_start|>user\n{prompt_text}<|im_end|>\n"
                "<|im_start|>assistant\n<think></think>"
            )
        else:
            formatted = prompt_text

        prompt_ids = tok.encode(formatted)
        if not prompt_ids:
            prompt_ids = [tok.eos_token_id]

        # Prefill token-by-token (exact DeltaNet + PLE + QSA state!)
        t_prefill_0 = time.perf_counter()
        next_id = prompt_ids[-1]
        logits: Optional[torch.Tensor] = None
        for idx, tid in enumerate(prompt_ids):
            if idx < len(prompt_ids) - 1:
                self._decode_trunk_hidden(tid, pos=idx)
            elif greedy or temperature <= 0.0:
                next_id = self.decode_step_greedy(tid, pos=idx)
            else:
                logits = self.decode_step(tid, pos=idx)
        torch.cuda.synchronize(self.device)
        prefill_s = time.perf_counter() - t_prefill_0

        # Reset telemetry for pure decode measurement
        self.reset_telemetry()

        gen_ids: List[int] = []
        t_dec_0 = time.perf_counter()
        for step in range(max_new_tokens):
            if step == 0:
                if not (greedy or temperature <= 0.0):
                    assert logits is not None
                    next_id = self._sample_from_logits(logits, temperature, top_k)
            else:
                if greedy or temperature <= 0.0:
                    next_id = self.decode_step_greedy(gen_ids[-1], pos=self.cur_pos)
                else:
                    logits = self.decode_step(gen_ids[-1], pos=self.cur_pos)
                    next_id = self._sample_from_logits(logits, temperature, top_k)

            gen_ids.append(next_id)
            if next_id == tok.eos_token_id:
                break

        torch.cuda.synchronize(self.device)
        decode_s = time.perf_counter() - t_dec_0
        n_gen = len(gen_ids)
        tok_s = n_gen / max(decode_s, 1e-9)
        ms_tok = (decode_s * 1000.0) / max(n_gen, 1)

        out_text = tok.decode(gen_ids, skip_special_tokens=True)
        vram_gb = torch.cuda.memory_allocated(self.device) / (1024 ** 3)
        pinned_gb = self.loader.stats["total_pinned_ram_mb"] / 1024.0
        tele = self.get_telemetry()

        return {
            "prompt": prompt_text,
            "generated_text": out_text,
            "prompt_tokens": len(prompt_ids),
            "generated_tokens": n_gen,
            "prefill_s": round(prefill_s, 3),
            "decode_s": round(decode_s, 3),
            "tok_s": round(tok_s, 2),
            "ms_tok": round(ms_tok, 2),
            "vram_gb": round(vram_gb, 3),
            "pinned_ram_gb": round(pinned_gb, 3),
            "vram_expert_hit_rate": tele["vram_hit_rate"],
            "telemetry": tele,
        }

    @staticmethod
    def _sample_from_logits(logits: torch.Tensor, temperature: float, top_k: int) -> int:
        scaled = logits / float(temperature)
        if top_k > 0 and top_k < scaled.numel():
            vals, idxs = torch.topk(scaled, k=top_k)
            probs = torch.softmax(vals, dim=-1)
            pick = int(torch.multinomial(probs, num_samples=1).item())
            return int(idxs[pick].item())
        probs = torch.softmax(scaled, dim=-1)
        return int(torch.multinomial(probs, num_samples=1).item())

    # -------------------------------------------------------------------------
    # Wave 2D: Zero-Sync 22-Graph CUDAGraph Capture & Replay (`EXACT=True` + C2F)
    # -------------------------------------------------------------------------

    def _run_ple_engram_from_static_gpu(self, il: int) -> None:
        """CUDAGraph-safe Layer-1 PLE Engram reading from static `self._ple_emb_gpu`."""
        bb = self.loader.layers[il].backbone
        w_pk = bb["ple_key.weight"]
        w_pv = bb["ple_value.weight"]
        gemv_gguf(w_pk.data, self._ple_emb_gpu, self._ple_key, w_pk.ggml_type_id, self.hc_dim, self.n_embd)
        gemv_gguf(w_pv.data, self._ple_emb_gpu, self._ple_val, w_pv.ggml_type_id, self.n_embd, self.n_embd)
        ple_engram_step(
            hidden=self._res_hc,
            key=self._ple_key.view(self.hc, self.n_embd),
            value=self._ple_val,
            norm_key=self.ple_norm_key_bf16[il],
            norm_query=self.ple_norm_query_bf16[il],
            norm_conv=self.ple_norm_conv_bf16[il],
            conv_state=self.ple_conv_states[il],
            conv_weight=self.ple_conv_w_f32[il],
            dil=self.ple_ngram,
            eps=self.eps,
            gated_buf=self._ple_gated,
            normed_buf=self._ple_normed,
        )

    def _run_moe_ffn_graphed(self, il: int, cur: torch.Tensor) -> torch.Tensor:
        """100% GPU-side, zero-sync, CUDAGraph-safe MoE FFN using GPU `ptr_table` index_select."""
        lw = self.loader.layers[il]
        bb = lw.backbone
        exps = lw.routed_experts

        # 1. Router -> FP32 softmax + Top-8 + renorm
        w_router = bb["ffn_gate_inp.weight"].data
        torch.mv(w_router, cur.float(), out=self._router_logits)
        moe_router_topk(
            self._router_logits,
            top_k=self.top_k,
            renorm=True,
            weights_scale=1.0,
            topk_ids=self._topk_ids,
            topk_weights=self._topk_weights,
        )

        # 2. GPU-side pointer gather (99.5%+ VRAM hit rate after Zipfian repack, ZERO CPU sync!)
        self._topk_ids_i64.copy_(self._topk_ids)
        ht_gate = exps["ffn_gate_exps.weight"]
        ht_up = exps["ffn_up_exps.weight"]
        ht_down = exps["ffn_down_exps.weight"]

        ptrs_g = self._moe_ptrs_gpu[0]
        ptrs_u = self._moe_ptrs_gpu[1]
        ptrs_d = self._moe_ptrs_gpu[2]
        torch.index_select(ht_gate.ptr_table, 0, self._topk_ids_i64, out=ptrs_g)
        torch.index_select(ht_up.ptr_table, 0, self._topk_ids_i64, out=ptrs_u)
        torch.index_select(ht_down.ptr_table, 0, self._topk_ids_i64, out=ptrs_d)

        moe_batched_gemv_gguf(
            None, cur, None, self._moe_gate, ht_gate.ggml_type_id, ht_gate.N_out, ht_gate.K, self.top_k, 0,
            ptr_table=ptrs_g,
        )
        moe_batched_gemv_gguf(
            None, cur, None, self._moe_up, ht_up.ggml_type_id, ht_up.N_out, ht_up.K, self.top_k, 0,
            ptr_table=ptrs_u,
        )
        moe_swiglu_fuse(self._moe_gate, self._moe_up, out=self._moe_act)
        moe_batched_gemv_gguf(
            None, self._moe_act, None, self._moe_down, ht_down.ggml_type_id, ht_down.N_out, ht_down.K, self.top_k, 0,
            ptr_table=ptrs_d,
        )

        # 3. Shared Expert + Sigmoid Gate
        w_sh_g = bb["ffn_gate_shexp.weight"]
        w_sh_u = bb["ffn_up_shexp.weight"]
        w_sh_d = bb["ffn_down_shexp.weight"]
        gemv_gguf(w_sh_g.data, cur, self._sh_gate, w_sh_g.ggml_type_id, self.n_ff_shexp, self.n_embd)
        gemv_gguf(w_sh_u.data, cur, self._sh_up, w_sh_u.ggml_type_id, self.n_ff_shexp, self.n_embd)
        moe_swiglu_fuse(self._sh_gate, self._sh_up, out=self._sh_act)
        gemv_gguf(w_sh_d.data, self._sh_act, self._sh_down, w_sh_d.ggml_type_id, self.n_embd, self.n_ff_shexp)

        w_sh_inp = bb["ffn_gate_inp_shexp.weight"].data  # FP32 [2048]
        torch.mv(w_sh_inp.unsqueeze(0), cur.float(), out=self._sh_gate_scalar)

        # 4. Weighted Top-8 + Shared Expert Combine
        moe_weighted_reduce(
            self._moe_down,
            self._topk_weights,
            shared_out=self._sh_down,
            shared_gate=self._sh_gate_scalar,
            out=self._block_out,
        )
        return self._block_out

    def _run_deltanet_block_graphed(self, il: int) -> None:
        bb = self.loader.layers[il].backbone
        cur, attn_inject = self._hc_pre(
            self.hc_attn_norm_bf16[il],
            bb["hc_attn_down_inject.weight"],
            bb["hc_attn_up.weight"],
        )
        attn_out = self._run_deltanet_layer(il, cur)
        hc_combine_post(self._res_hc, attn_out, attn_inject)

        cur, ffn_inject = self._hc_pre(
            self.hc_ffn_norm_bf16[il],
            bb["hc_ffn_down_inject.weight"],
            bb["hc_ffn_up.weight"],
        )
        ffn_out = self._run_moe_ffn_graphed(il, cur)
        hc_combine_post(self._res_hc, ffn_out, ffn_inject)

    def _run_qsa_pre_graphed(self, il: int) -> None:
        """CUDAGraph-safe QSA pre-attention HC + linear projections (indexer k/q + attn q/k/v)."""
        bb = self.loader.layers[il].backbone
        cur, attn_inject = self._hc_pre(
            self.hc_attn_norm_bf16[il],
            bb["hc_attn_down_inject.weight"],
            bb["hc_attn_up.weight"],
        )
        self._qsa_attn_inject.copy_(attn_inject)

        wk_idx = bb["indexer.k_proj.weight"]
        wq_idx = bb["indexer.q_proj.weight"]
        gemv_gguf(wk_idx.data, cur, self._idx_k_raw, wk_idx.ggml_type_id, self.idx_dim, self.n_embd)
        gemv_gguf(wq_idx.data, cur, self._idx_q, wq_idx.ggml_type_id, self.n_idx_head * self.idx_dim, self.n_embd)

        wq = bb["attn_q.weight"]
        wk = bb["attn_k.weight"]
        wv = bb["attn_v.weight"]
        gemv_gguf(wq.data, cur, self._qsa_qfull, wq.ggml_type_id, self.n_head_q * 2 * self.head_dim, self.n_embd)
        gemv_gguf(wk.data, cur, self._qsa_k, wk.ggml_type_id, self.n_head_kv * self.head_dim, self.n_embd)
        gemv_gguf(wv.data, cur, self._qsa_v, wv.ggml_type_id, self.n_head_kv * self.head_dim, self.n_embd)

        q_paired = self._qsa_qfull.view(self.n_head_q, 2, self.head_dim)
        self._qsa_q_in.copy_(q_paired[:, 0, :])
        self._qsa_gate.copy_(q_paired[:, 1, :])

    def _run_qsa_core_eager(self, il: int, pos: int) -> None:
        """Tiny pos-dependent QSA core run eagerly (10 times/token): kpool + MQA indexer + INT8 Flash-Decode."""
        bb = self.loader.layers[il].backbone
        st = self.qsa_states[il]

        slot_in_block = pos % self.kpool
        st.idx_k_ring[slot_in_block].copy_(self._idx_k_raw)
        if slot_in_block == self.kpool - 1:
            block_idx = pos // self.kpool
            block_start_pos = pos - (self.kpool - 1)
            k_mean = st.idx_k_ring.mean(dim=0)
            k_normed = self._rms_norm_f32(k_mean, bb["indexer.k_norm.weight"].data, self.eps)
            k_rot = self._apply_partial_rope_f32(k_normed, block_start_pos)
            st.k_pool[block_idx].copy_(k_rot.to(torch.bfloat16))

        q_idx_4 = self._idx_q.view(self.n_idx_head, self.idx_dim)
        q_idx_4 = self._rms_norm_f32(q_idx_4, bb["indexer.q_norm.weight"].data, self.eps)
        q_idx_4 = self._apply_partial_rope_f32(q_idx_4, pos).contiguous()

        sel_tokens = qsa_mqa_indexer_select(
            q_idx=q_idx_4,
            k_pool=st.k_pool,
            seq_len=pos + 1,
            kpool=self.kpool,
            indexer_top_k=self.idx_top_k,
            scores_buf=self._idx_scores,
        )

        qsa_decode_step(
            q_in=self._qsa_q_in,
            k_in=self._qsa_k.view(self.n_head_kv, self.head_dim),
            v_in=self._qsa_v.view(self.n_head_kv, self.head_dim),
            gate=self._qsa_gate,
            q_norm_w=bb["attn_q_norm.weight"].data,
            k_norm_w=bb["attn_k_norm.weight"].data,
            cos_pos=self.rope_cos[pos],
            sin_pos=self.rope_sin[pos],
            k_int8=st.k_int8,
            v_int8=st.v_int8,
            k_scale=st.k_scale,
            v_scale=st.v_scale,
            pos=pos,
            sel_tokens=sel_tokens,
            rope_dim=self.rope_dim,
            eps=self.eps,
            n_splits=4,
            q_rot_buf=self._qsa_qrot,
            partial_out=self._qsa_pout,
            partial_m=self._qsa_pm,
            partial_l=self._qsa_pl,
            out=self._qsa_out,
        )

    def _run_qsa_post_moe_graphed(self, il: int) -> None:
        """CUDAGraph-safe QSA attn_output + HC_post + HC_ffn + MoE + HC_post."""
        bb = self.loader.layers[il].backbone
        wo = bb["attn_output.weight"]
        gemv_gguf(wo.data, self._qsa_out.view(-1), self._block_out, wo.ggml_type_id, self.n_embd, self.n_head_q * self.head_dim)
        hc_combine_post(self._res_hc, self._block_out, self._qsa_attn_inject)

        cur, ffn_inject = self._hc_pre(
            self.hc_ffn_norm_bf16[il],
            bb["hc_ffn_down_inject.weight"],
            bb["hc_ffn_up.weight"],
        )
        ffn_out = self._run_moe_ffn_graphed(il, cur)
        hc_combine_post(self._res_hc, ffn_out, ffn_inject)

    def _run_final_hc_and_head_graphed(self, use_c2f: bool) -> None:
        """CUDAGraph-safe Final Output HC + LM Head (Full Q5_K or C2F-64) -> `self._argmax_out[0]`."""
        hc_rms_norm(self._res_hc, self.output_hc_norm_bf16, eps=self.eps, out=self._hc_xn)
        gemv_gguf(
            self.output_hc_down.data,
            self._hc_xn.view(-1),
            self._hc_lo_only,
            self.output_hc_down.ggml_type_id,
            self.hc_lr,
            self.hc_dim,
        )
        lo_bf16 = F.silu(self._hc_lo_only * (1.0 / float(self.hc))).to(torch.bfloat16)
        gemv_gguf(
            self.output_hc_up.data,
            lo_bf16,
            self._hc_gate,
            self.output_hc_up.ggml_type_id,
            self.hc_dim,
            self.hc_lr,
        )
        hc_mix_pre(self._hc_xn, self._hc_gate.view(self.hc, self.n_embd), out=self._cur)

        if use_c2f:
            assert self._c2f_head is not None, "C2FLMHeadQwen4 must be loaded before capturing C2F tail graph!"
            top1_id, _, _ = self._c2f_head.forward(self._cur, self._lm_head.data, self._lm_head.ggml_type_id)
            self._argmax_out.copy_(top1_id)
        else:
            gemv_gguf(
                self._lm_head.data,
                self._cur,
                self._logits,
                self._lm_head.ggml_type_id,
                self.vocab_size,
                self.n_embd,
            )
            torch.argmax(self._logits, dim=0, keepdim=True, out=self._argmax_out)

    @torch.inference_mode()
    def capture_cuda_graphs(self, use_c2f: Optional[bool] = None) -> Dict[str, float]:
        """Capture 22-segment (23 with both Exact & C2F tails) CUDAGraphs sharing ONE pool.

        MUST be called AFTER `apply_zipf_repack(...)` so `ptr_table` pointers are finalized.
        Restores clean `self.reset_state()` after warmup & capture.
        """
        t0 = time.perf_counter()
        if use_c2f is True and self._c2f_head is None:
            self.use_c2f_lm_head = True
            self._init_wave2_components()

        vram_before = torch.cuda.memory_allocated(self.device)
        self.reset_state()
        self._ple_emb_gpu.zero_()
        emb = self._embed_token_bf16(100)
        self._res_hc.copy_(emb.unsqueeze(0).expand(self.hc, self.n_embd))

        def _seg_layer0() -> None:
            self._run_deltanet_block_graphed(0)

        def _seg_ple_1_2_qsa3_pre() -> None:
            if 1 in self.ple_layers:
                self._run_ple_engram_from_static_gpu(1)
            self._run_deltanet_block_graphed(1)
            self._run_deltanet_block_graphed(2)
            self._run_qsa_pre_graphed(3)

        def _make_triplet_pre(s_idx: int):
            base = 4 * s_idx
            def _fn() -> None:
                self._run_deltanet_block_graphed(base)
                self._run_deltanet_block_graphed(base + 1)
                self._run_deltanet_block_graphed(base + 2)
                self._run_qsa_pre_graphed(base + 3)
            return _fn

        def _make_qsa_post(s_idx: int):
            qsa_il = 4 * s_idx + 3
            def _fn() -> None:
                self._run_qsa_post_moe_graphed(qsa_il)
            return _fn

        def _seg_tail_exact() -> None:
            self._run_qsa_post_moe_graphed(39)
            self._run_final_hc_and_head_graphed(use_c2f=False)

        def _seg_tail_c2f() -> None:
            self._run_qsa_post_moe_graphed(39)
            self._run_final_hc_and_head_graphed(use_c2f=True)

        # 1. Warmup 2 full passes on a side stream (initializes cuBLAS + NVRTC + allocators)
        cap_stream = torch.cuda.Stream(device=self.device)
        cap_stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(cap_stream):
            for w_step in range(2):
                _seg_layer0()
                _seg_ple_1_2_qsa3_pre()
                self._run_qsa_core_eager(3, w_step)
                _make_qsa_post(0)()
                for s in range(1, 10):
                    _make_triplet_pre(s)()
                    self._run_qsa_core_eager(4 * s + 3, w_step)
                    if s < 9:
                        _make_qsa_post(s)()
                    else:
                        _seg_tail_exact()
                        if self._c2f_head is not None:
                            _seg_tail_c2f()
        torch.cuda.current_stream(self.device).wait_stream(cap_stream)
        torch.cuda.synchronize(self.device)

        # 2. Capture all segments sharing ONE graph pool (< 20 MB VRAM!)
        self._graph_pool = torch.cuda.graph_pool_handle()
        self._g_triplet_pre = {}
        self._g_qsa_post_moe = {}

        def _capture_one(fn) -> torch.cuda.CUDAGraph:
            g = torch.cuda.CUDAGraph()
            with torch.cuda.stream(cap_stream):
                with torch.cuda.graph(g, pool=self._graph_pool):
                    fn()
            return g

        self._g_layer0 = _capture_one(_seg_layer0)
        self._g_ple_1_2_qsa3_pre = _capture_one(_seg_ple_1_2_qsa3_pre)
        for s in range(1, 10):
            self._g_triplet_pre[s] = _capture_one(_make_triplet_pre(s))
        for s in range(0, 9):
            self._g_qsa_post_moe[s] = _capture_one(_make_qsa_post(s))
        self._g_tail_exact = _capture_one(_seg_tail_exact)
        self._g_tail_c2f = _capture_one(_seg_tail_c2f) if self._c2f_head is not None else None

        torch.cuda.synchronize(self.device)
        self._graphs_captured = True
        self.reset_state()

        vram_delta_mb = (torch.cuda.memory_allocated(self.device) - vram_before) / (1024 ** 2)
        elapsed_s = time.perf_counter() - t0
        n_graphs = 21 + (2 if self._g_tail_c2f is not None else 1)
        if self.verbose:
            print(
                f"[Wave2D CUDAGraph] Captured {n_graphs} graphs in {elapsed_s:.2f}s | "
                f"Pool VRAM delta={vram_delta_mb:.1f} MB | C2F tail={'READY' if self._g_tail_c2f is not None else 'OFF'}",
                flush=True,
            )
        return {"capture_time_s": round(elapsed_s, 2), "n_graphs": n_graphs, "vram_delta_mb": round(vram_delta_mb, 1)}

    @torch.inference_mode()
    def decode_step_graphed(
        self,
        token_id: int,
        pos: Optional[int] = None,
        use_c2f: Optional[bool] = None,
    ) -> int:
        """Ultra-fast Zero-Sync 22-Graph CUDAGraph decode step -> greedy next token_id."""
        assert self._graphs_captured, "Call capture_cuda_graphs() before decode_step_graphed()!"
        if pos is None:
            pos = self.cur_pos
        if pos >= self.max_ctx:
            raise ValueError(f"Position {pos} exceeds max_ctx={self.max_ctx}")

        want_c2f = self.use_c2f_lm_head if use_c2f is None else bool(use_c2f)
        if want_c2f and self._g_tail_c2f is None:
            raise RuntimeError("C2F tail graph was not captured; pass use_c2f=True to capture_cuda_graphs().")

        # 0. Prefetch Layer-1 SSD Engram rows asynchronously while graph_layer0 replays!
        ple_future: Optional[Future] = None
        if self.ple_layers and self.loader.engram.available and self.ple_head_vocab_sizes:
            row_ids = ple_ngram_hash_host(
                token_id,
                self.prev_tokens,
                self.ple_ngram,
                self.ple_heads_per_ngram,
                self.ple_eos_token_id,
                self.ple_multipliers,
                self.ple_head_vocab_sizes,
                self.ple_head_offsets,
            )
            ple_future = self._ple_executor.submit(self.loader.engram.gather_ple_rows, row_ids)

        # 1. Token embedding -> static `self._res_hc`
        emb = self._embed_token_bf16(token_id)
        self._res_hc.copy_(emb.unsqueeze(0).expand(self.hc, self.n_embd))

        # 2. Replay Layer 0
        assert self._g_layer0 is not None
        self._g_layer0.replay()

        # 3. Copy async-prefetched SSD Engram row into static GPU buffer
        if ple_future is not None:
            ple_rows_f32 = ple_future.result()
            self._ple_emb_gpu.copy_(ple_rows_f32.reshape(self.n_embd).to(dtype=torch.bfloat16), non_blocking=True)
        else:
            self._ple_emb_gpu.zero_()

        # 4. Replay Layer 1 PLE + Layers 1, 2 + Layer 3 QSA pre
        assert self._g_ple_1_2_qsa3_pre is not None
        self._g_ple_1_2_qsa3_pre.replay()
        self._run_qsa_core_eager(3, pos)
        self._g_qsa_post_moe[0].replay()

        # 5. Replay Triplets s=1..9
        for s in range(1, 10):
            self._g_triplet_pre[s].replay()
            self._run_qsa_core_eager(4 * s + 3, pos)
            if s < 9:
                self._g_qsa_post_moe[s].replay()
            else:
                if want_c2f:
                    assert self._g_tail_c2f is not None
                    self._g_tail_c2f.replay()
                else:
                    assert self._g_tail_exact is not None
                    self._g_tail_exact.replay()

        # 6. Update sequence state and read ONLY 1 single int64 scalar at the very end!
        self.prev_tokens.append(int(token_id))
        if len(self.prev_tokens) > self.ple_ngram:
            self.prev_tokens = self.prev_tokens[-self.ple_ngram :]
        self.cur_pos = pos + 1
        return int(self._argmax_out.item())

    @torch.inference_mode()
    def generate_graphed(
        self,
        prompt_text: str,
        max_new_tokens: int = 64,
        use_c2f: Optional[bool] = None,
        use_chat_template: bool = True,
    ) -> Dict[str, Any]:
        """Greedy prefill + decode using 22-Graph CUDAGraph replay."""
        assert self._graphs_captured, "Call capture_cuda_graphs() before generate_graphed()!"
        self.reset_state()
        tok = self.loader.tokenizer
        if use_chat_template and "<|im_start|>" not in prompt_text:
            formatted = (
                "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
                f"<|im_start|>user\n{prompt_text}<|im_end|>\n"
                "<|im_start|>assistant\n<think></think>"
            )
        else:
            formatted = prompt_text

        prompt_ids = tok.encode(formatted)
        if not prompt_ids:
            prompt_ids = [tok.eos_token_id]

        t_prefill_0 = time.perf_counter()
        next_id = prompt_ids[-1]
        for idx, tid in enumerate(prompt_ids):
            next_id = self.decode_step_graphed(tid, pos=idx, use_c2f=use_c2f)
        torch.cuda.synchronize(self.device)
        prefill_s = time.perf_counter() - t_prefill_0

        gen_ids: List[int] = [next_id]
        t_dec_0 = time.perf_counter()
        if next_id != tok.eos_token_id:
            for _ in range(1, max_new_tokens):
                next_id = self.decode_step_graphed(gen_ids[-1], pos=self.cur_pos, use_c2f=use_c2f)
                gen_ids.append(next_id)
                if next_id == tok.eos_token_id:
                    break
        torch.cuda.synchronize(self.device)
        decode_s = time.perf_counter() - t_dec_0

        # Decode timing covers (len(gen_ids) - 1) steps after first token produced by prefill
        n_dec_steps = max(1, len(gen_ids) - 1)
        tok_s = n_dec_steps / max(decode_s, 1e-9)
        ms_tok = (decode_s * 1000.0) / n_dec_steps

        out_text = tok.decode(gen_ids, skip_special_tokens=True)
        vram_gb = torch.cuda.memory_allocated(self.device) / (1024 ** 3)
        pinned_gb = self.loader.stats["total_pinned_ram_mb"] / 1024.0

        return {
            "prompt": prompt_text,
            "generated_text": out_text,
            "generated_ids": gen_ids,
            "prompt_tokens": len(prompt_ids),
            "generated_tokens": len(gen_ids),
            "prefill_s": round(prefill_s, 3),
            "decode_s": round(decode_s, 3),
            "tok_s": round(tok_s, 2),
            "ms_tok": round(ms_tok, 2),
            "vram_gb": round(vram_gb, 3),
            "pinned_ram_gb": round(pinned_gb, 3),
        }

    # -------------------------------------------------------------------------
    # Wave 4 + Wave 5: __dp4a Q8_1 + W4_G32 HC + 128K INT4 KV + 2-Graph Zero-Split CUDAGraph
    # -------------------------------------------------------------------------

    def _gemv_maybe_dp4a(
        self,
        t: GGUFTensor,
        x_bf16: torch.Tensor,
        x_q8: Optional[torch.Tensor],
        out: torch.Tensor,
        M: int,
        K: int,
    ) -> None:
        """Dispatch to __dp4a Q8_1 GEMV when `use_dp4a=True` and type is in _DP4A_DISPATCH_TYPES."""
        if self.use_dp4a and x_q8 is not None and t.ggml_type_id in _DP4A_DISPATCH_TYPES:
            gemv_gguf_q8_1(t.data, x_q8, out, t.ggml_type_id, M, K)
        else:
            gemv_gguf(t.data, x_bf16, out, t.ggml_type_id, M, K)

    def _hc_pre_w45(
        self,
        il: int,
        w_norm_bf16: torch.Tensor,
        down_key: str,
        up_key: str,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Wave 4+5 Pre-Block HC: W4_G32 __dp4a (322 GB/s) for down_inject + Q6_K __dp4a for up."""
        bb = self.loader.layers[il].backbone
        hc_rms_norm(self._res_hc, w_norm_bf16, eps=self.eps, out=self._hc_xn)
        xn_flat = self._hc_xn.view(-1)

        w4_entry = self.hc_w4.get((il, down_key))
        if w4_entry is not None:
            quantize_x_q8_1(xn_flat, self._x_q8_8192)
            gemv_w4_g32_dp4a(w4_entry[0], w4_entry[1], self._x_q8_8192, self._hc_lo_inj, self.hc_lr + self.hc, self.hc_dim)
        else:
            w_dn = bb[down_key]
            gemv_gguf(w_dn.data, xn_flat, self._hc_lo_inj, w_dn.ggml_type_id, self.hc_lr + self.hc, self.hc_dim)

        self._hc_lo_inj.mul_(1.0 / float(self.hc))
        lo_bf16 = F.silu(self._hc_lo_inj[: self.hc_lr]).to(torch.bfloat16)
        inject_f32 = self._hc_lo_inj[self.hc_lr :]

        w_up = bb[up_key]
        if self.use_dp4a and w_up.ggml_type_id in _DP4A_DISPATCH_TYPES:
            quantize_x_q8_1(lo_bf16, self._x_q8_256)
            gemv_gguf_q8_1(w_up.data, self._x_q8_256, self._hc_gate, w_up.ggml_type_id, self.hc_dim, self.hc_lr)
        else:
            gemv_gguf(w_up.data, lo_bf16, self._hc_gate, w_up.ggml_type_id, self.hc_dim, self.hc_lr)

        hc_mix_pre(self._hc_xn, self._hc_gate.view(self.hc, self.n_embd), out=self._cur)
        return self._cur, inject_f32

    def _gemv_backbone_w45(
        self,
        il: int,
        key: str,
        x_bf16: torch.Tensor,
        x_q8: Optional[torch.Tensor],
        out: torch.Tensor,
        M: int,
        K: int,
    ) -> None:
        """Dispatch backbone GEMV to `gemv_w4_g32_dp4a` (322 GB/s) when compressed, else `_gemv_maybe_dp4a`."""
        w4 = self._w4_backbone.get((il, key))
        if w4 is not None:
            assert x_q8 is not None, f"x_q8 must be quantized when compress_backbone_w4=True ({key})"
            gemv_w4_g32_dp4a(w4[0], w4[1], x_q8, out, M, K)
        else:
            t = self.loader.layers[il].backbone[key]
            self._gemv_maybe_dp4a(t, x_bf16, x_q8, out, M, K)

    def _run_deltanet_layer_w45(self, il: int, cur: torch.Tensor) -> torch.Tensor:
        bb = self.loader.layers[il].backbone
        st = self.gdn_states[il]

        need_q8 = self.use_dp4a or self.compress_backbone_w4
        x_q8 = quantize_x_q8_1(cur, self._x_q8_2048) if need_q8 else None
        qkvz_m = self.ssm_conv_dim + self.ssm_num_v_heads * self.ssm_head_dim
        self._gemv_backbone_w45(il, "attn_qkv_gate.weight", cur, x_q8, self._gdn_qkvz, qkvz_m, self.n_embd)
        qkv_mixed = self._gdn_qkvz[: self.ssm_conv_dim]
        z_gate = self._gdn_qkvz[self.ssm_conv_dim :].view(self.ssm_num_v_heads, self.ssm_head_dim)

        wba = bb["ssm_beta_alpha.weight"]
        gemv_gguf(wba.data, cur, self._gdn_ba, wba.ggml_type_id, 2 * self.ssm_num_v_heads, self.n_embd)
        beta_raw = self._gdn_ba[: self.ssm_num_v_heads]
        alpha_raw = self._gdn_ba[self.ssm_num_v_heads :]

        gdn_decode_step(
            qkv_mixed=qkv_mixed,
            z_gate=z_gate,
            beta_raw=beta_raw,
            alpha_raw=alpha_raw,
            ssm_dt=bb["ssm_dt.bias"].data,
            ssm_a=bb["ssm_a"].data,
            conv_state=st.conv_state,
            conv_weight=self.ssm_conv_w_f32[il],
            state_s=st.state_s,
            ssm_norm=bb["ssm_norm.weight"].data,
            eps_norm=self.eps,
            num_k_heads=self.ssm_num_k_heads,
            num_v_heads=self.ssm_num_v_heads,
            head_dim=self.ssm_head_dim,
            q_buf=self._gdn_q,
            k_buf=self._gdn_k,
            v_buf=self._gdn_v,
            out=self._gdn_out,
        )

        out_q8 = quantize_x_q8_1(self._gdn_out, self._x_q8_4096) if need_q8 else None
        self._gemv_backbone_w45(
            il, "ssm_out.weight", self._gdn_out, out_q8, self._block_out,
            self.n_embd, self.ssm_num_v_heads * self.ssm_head_dim,
        )
        return self._block_out

    def _run_qsa_layer_dpos_w45(self, il: int, cur: torch.Tensor) -> torch.Tensor:
        """100% CUDAGraph-safe QSA layer using GPU `d_pos`, 2-level __dp4a indexer, and INT4/INT8 KV!"""
        bb = self.loader.layers[il].backbone
        st = self.qsa_states[il]

        # 1. Indexer K/Q + Q/K/V projections (all 5 reuse ONE `x_q8` when W4_G32 compressed!)
        need_q8 = self.use_dp4a or self.compress_backbone_w4
        x_q8 = quantize_x_q8_1(cur, self._x_q8_2048) if need_q8 else None
        self._gemv_backbone_w45(il, "indexer.k_proj.weight", cur, x_q8, self._idx_k_raw, self.idx_dim, self.n_embd)
        self._gemv_backbone_w45(il, "indexer.q_proj.weight", cur, x_q8, self._idx_q, self.n_idx_head * self.idx_dim, self.n_embd)
        self._gemv_backbone_w45(il, "attn_q.weight", cur, x_q8, self._qsa_qfull, self.n_head_q * 2 * self.head_dim, self.n_embd)
        self._gemv_backbone_w45(il, "attn_k.weight", cur, x_q8, self._qsa_k, self.n_head_kv * self.head_dim, self.n_embd)
        self._gemv_backbone_w45(il, "attn_v.weight", cur, x_q8, self._qsa_v, self.n_head_kv * self.head_dim, self.n_embd)

        q_paired = self._qsa_qfull.view(self.n_head_q, 2, self.head_dim)
        self._qsa_q_in.copy_(q_paired[:, 0, :])
        self._qsa_gate.copy_(q_paired[:, 1, :])

        # 2. GPU-side 2-Level Hierarchical __dp4a Indexer (kpool=4 + super kpool=16, 87.8 us at 128K!)
        assert st.k_pool_int8 is not None and st.k_super_int8 is not None
        qsa_indexer_update_pool_dpos(
            k_raw=self._idx_k_raw,
            idx_k_ring=st.idx_k_ring,
            k_norm_w=bb["indexer.k_norm.weight"].data,
            rope_cos_table=self.rope_cos,
            rope_sin_table=self.rope_sin,
            k_pool_int8=st.k_pool_int8,
            k_pool_scale=st.k_pool_scale,
            k_super_int8=st.k_super_int8,
            k_super_scale=st.k_super_scale,
            d_pos=self._d_pos,
            rope_dim=self.rope_dim,
            eps=self.eps,
        )
        qsa_mqa_indexer_select_dpos(
            q_idx=self._idx_q.view(self.n_idx_head, self.idx_dim),
            k_pool_int8=st.k_pool_int8,
            k_pool_scale=st.k_pool_scale,
            k_super_int8=st.k_super_int8,
            k_super_scale=st.k_super_scale,
            d_pos=self._d_pos,
            sel_tokens_out=self._sel_tokens_gpu,
            d_n_sel_out=self._d_n_sel,
            q_norm_w=bb["indexer.q_norm.weight"].data,
            rope_cos_table=self.rope_cos,
            rope_sin_table=self.rope_sin,
            rope_dim=self.rope_dim,
            eps=self.eps,
            q_int8_buf=self._idx_q_i8,
            q_scale_buf=self._idx_q_sc,
            top_super_buf=self._idx_top_super,
        )

        # 3. GPU-side d_pos Sparse Flash-Decode (Native Group-32 INT4 or INT8 KV!)
        if self.kv_mode == "int4":
            assert st.k_int4 is not None and st.v_int4 is not None
            qsa_decode_step_int4_dpos(
                q_in=self._qsa_q_in,
                k_in=self._qsa_k.view(self.n_head_kv, self.head_dim),
                v_in=self._qsa_v.view(self.n_head_kv, self.head_dim),
                gate=self._qsa_gate,
                q_norm_w=bb["attn_q_norm.weight"].data,
                k_norm_w=bb["attn_k_norm.weight"].data,
                rope_cos_table=self.rope_cos,
                rope_sin_table=self.rope_sin,
                k_int4=st.k_int4,
                v_int4=st.v_int4,
                k_scale_f16=st.k_scale_f16,
                v_scale_f16=st.v_scale_f16,
                d_pos=self._d_pos,
                sel_tokens=self._sel_tokens_gpu,
                d_n_sel=self._d_n_sel,
                rope_dim=self.rope_dim,
                eps=self.eps,
                n_splits=4,
                q_rot_buf=self._qsa_qrot,
                partial_out=self._qsa_pout,
                partial_m=self._qsa_pm,
                partial_l=self._qsa_pl,
                out=self._qsa_out,
            )
        else:
            assert st.k_int8 is not None and st.v_int8 is not None
            qsa_decode_step_int8_dpos(
                q_in=self._qsa_q_in,
                k_in=self._qsa_k.view(self.n_head_kv, self.head_dim),
                v_in=self._qsa_v.view(self.n_head_kv, self.head_dim),
                gate=self._qsa_gate,
                q_norm_w=bb["attn_q_norm.weight"].data,
                k_norm_w=bb["attn_k_norm.weight"].data,
                rope_cos_table=self.rope_cos,
                rope_sin_table=self.rope_sin,
                k_int8=st.k_int8,
                v_int8=st.v_int8,
                k_scale=st.k_scale,
                v_scale=st.v_scale,
                d_pos=self._d_pos,
                sel_tokens=self._sel_tokens_gpu,
                d_n_sel=self._d_n_sel,
                rope_dim=self.rope_dim,
                eps=self.eps,
                n_splits=4,
                q_rot_buf=self._qsa_qrot,
                partial_out=self._qsa_pout,
                partial_m=self._qsa_pm,
                partial_l=self._qsa_pl,
                out=self._qsa_out,
            )

        # 4. Output projection (W4_G32 322 GB/s or Q6_K __dp4a!)
        qsa_flat = self._qsa_out.view(-1)
        out_q8 = quantize_x_q8_1(qsa_flat, self._x_q8_4096) if (self.use_dp4a or self.compress_backbone_w4) else None
        self._gemv_backbone_w45(il, "attn_output.weight", qsa_flat, out_q8, self._block_out, self.n_embd, self.n_head_q * self.head_dim)
        return self._block_out

    def _run_moe_ffn_w45(self, il: int, cur: torch.Tensor) -> torch.Tensor:
        """100% GPU-side, zero-sync, __dp4a Q8_1 MoE FFN (quantizes `cur` ONCE for all 4 up/gate GEMVs!)."""
        lw = self.loader.layers[il]
        bb = lw.backbone
        exps = lw.routed_experts

        # 1. Router -> FP32 softmax + Top-8 (or Entropy-Adaptive K_dyn in [min_k..8]!)
        w_router = bb["ffn_gate_inp.weight"].data
        torch.mv(w_router, cur.float(), out=self._router_logits)
        use_adaptive = self.adaptive_topk_tau < 1.0
        if use_adaptive:
            moe_router_topk_adaptive(
                self._router_logits,
                top_k=self.top_k,
                min_k=self.adaptive_topk_min_k,
                tau_cum=self.adaptive_topk_tau,
                weights_scale=1.0,
                topk_ids=self._topk_ids,
                topk_weights=self._topk_weights,
                d_k_active=self._d_k_active,
                d_k_accum=self._d_k_accum,
            )
            dk_arg: Optional[torch.Tensor] = self._d_k_active
        else:
            moe_router_topk(
                self._router_logits,
                top_k=self.top_k,
                renorm=True,
                weights_scale=1.0,
                topk_ids=self._topk_ids,
                topk_weights=self._topk_weights,
            )
            dk_arg = None

        # 2. GPU-side pointer gather (ZERO CPU sync!)
        self._topk_ids_i64.copy_(self._topk_ids)
        if self.profile_expert_freqs:
            ids_cpu = self._topk_ids.cpu().to(torch.int64)
            self.expert_freqs[il].index_add_(0, ids_cpu, torch.ones_like(ids_cpu))
        ht_gate = exps["ffn_gate_exps.weight"]
        ht_up = exps["ffn_up_exps.weight"]
        ht_down = exps["ffn_down_exps.weight"]

        ptrs_g = self._moe_ptrs_gpu[0]
        ptrs_u = self._moe_ptrs_gpu[1]
        ptrs_d = self._moe_ptrs_gpu[2]
        torch.index_select(ht_gate.ptr_table, 0, self._topk_ids_i64, out=ptrs_g)
        torch.index_select(ht_up.ptr_table, 0, self._topk_ids_i64, out=ptrs_u)
        torch.index_select(ht_down.ptr_table, 0, self._topk_ids_i64, out=ptrs_d)

        # Quantize `cur` ONCE -> reused across gate_exps, up_exps, gate_shexp, up_shexp!
        x_q8 = quantize_x_q8_1(cur, self._x_q8_2048) if self.use_dp4a else None

        if self.use_dp4a and x_q8 is not None and ht_gate.ggml_type_id in _DP4A_DISPATCH_TYPES:
            moe_batched_gemv_gguf_q8_1(
                None, x_q8, None, self._moe_gate, ht_gate.ggml_type_id, ht_gate.N_out, ht_gate.K, self.top_k, 0,
                ptr_table=ptrs_g,
                d_k_active=dk_arg,
            )
        else:
            moe_batched_gemv_gguf(
                None, cur, None, self._moe_gate, ht_gate.ggml_type_id, ht_gate.N_out, ht_gate.K, self.top_k, 0,
                ptr_table=ptrs_g,
            )

        if self.use_dp4a and x_q8 is not None and ht_up.ggml_type_id in _DP4A_DISPATCH_TYPES:
            moe_batched_gemv_gguf_q8_1(
                None, x_q8, None, self._moe_up, ht_up.ggml_type_id, ht_up.N_out, ht_up.K, self.top_k, 0,
                ptr_table=ptrs_u,
                d_k_active=dk_arg,
            )
        else:
            moe_batched_gemv_gguf(
                None, cur, None, self._moe_up, ht_up.ggml_type_id, ht_up.N_out, ht_up.K, self.top_k, 0,
                ptr_table=ptrs_u,
            )

        moe_swiglu_fuse(self._moe_gate, self._moe_up, out=self._moe_act)

        if self.use_dp4a and ht_down.ggml_type_id in _DP4A_DISPATCH_TYPES:
            quantize_x_q8_1(self._moe_act, self._moe_act_q8)
            moe_batched_gemv_gguf_q8_1(
                None, self._moe_act_q8, None, self._moe_down, ht_down.ggml_type_id, ht_down.N_out, ht_down.K, self.top_k, 0,
                ptr_table=ptrs_d,
                d_k_active=dk_arg,
            )
        else:
            moe_batched_gemv_gguf(
                None, self._moe_act, None, self._moe_down, ht_down.ggml_type_id, ht_down.N_out, ht_down.K, self.top_k, 0,
                ptr_table=ptrs_d,
            )

        # 3. Shared Expert (reusing `x_q8`!) + Sigmoid Gate
        need_q8 = self.use_dp4a or self.compress_backbone_w4
        if x_q8 is None and need_q8:
            x_q8 = quantize_x_q8_1(cur, self._x_q8_2048)
        self._gemv_backbone_w45(il, "ffn_gate_shexp.weight", cur, x_q8, self._sh_gate, self.n_ff_shexp, self.n_embd)
        self._gemv_backbone_w45(il, "ffn_up_shexp.weight", cur, x_q8, self._sh_up, self.n_ff_shexp, self.n_embd)
        moe_swiglu_fuse(self._sh_gate, self._sh_up, out=self._sh_act)
        sh_q8 = quantize_x_q8_1(self._sh_act, self._x_q8_512) if need_q8 else None
        self._gemv_backbone_w45(il, "ffn_down_shexp.weight", self._sh_act, sh_q8, self._sh_down, self.n_embd, self.n_ff_shexp)

        w_sh_inp = bb["ffn_gate_inp_shexp.weight"].data
        torch.mv(w_sh_inp.unsqueeze(0), cur.float(), out=self._sh_gate_scalar)

        # 4. Weighted Top-8 + Shared Expert Combine
        moe_weighted_reduce(
            self._moe_down,
            self._topk_weights,
            shared_out=self._sh_down,
            shared_gate=self._sh_gate_scalar,
            out=self._block_out,
        )
        return self._block_out

    def _run_layer_w45(self, il: int) -> None:
        """Execute 1 full trunk layer (DeltaNet OR zero-split QSA + MoE FFN) 100% CUDAGraph-safe!"""
        cur, attn_inject = self._hc_pre_w45(
            il,
            self.hc_attn_norm_bf16[il],
            "hc_attn_down_inject.weight",
            "hc_attn_up.weight",
        )
        if self.loader.layers[il].kind == "DeltaNet":
            attn_out = self._run_deltanet_layer_w45(il, cur)
        else:
            attn_out = self._run_qsa_layer_dpos_w45(il, cur)
        hc_combine_post(self._res_hc, attn_out, attn_inject)

        cur, ffn_inject = self._hc_pre_w45(
            il,
            self.hc_ffn_norm_bf16[il],
            "hc_ffn_down_inject.weight",
            "hc_ffn_up.weight",
        )
        ffn_out = self._run_moe_ffn_w45(il, cur)
        hc_combine_post(self._res_hc, ffn_out, ffn_inject)

    def _run_final_hc_and_head_w45(self, use_c2f: bool) -> None:
        """Wave 4+5 Final Output HC (W4_G32 __dp4a) + Full Q5_K __dp4a (or C2F-64) LM Head -> `_argmax_out`."""
        hc_rms_norm(self._res_hc, self.output_hc_norm_bf16, eps=self.eps, out=self._hc_xn)
        xn_flat = self._hc_xn.view(-1)
        if self.output_hc_down_w4 is not None:
            quantize_x_q8_1(xn_flat, self._x_q8_8192)
            gemv_w4_g32_dp4a(self.output_hc_down_w4[0], self.output_hc_down_w4[1], self._x_q8_8192, self._hc_lo_only, self.hc_lr, self.hc_dim)
        else:
            gemv_gguf(self.output_hc_down.data, xn_flat, self._hc_lo_only, self.output_hc_down.ggml_type_id, self.hc_lr, self.hc_dim)

        lo_bf16 = F.silu(self._hc_lo_only * (1.0 / float(self.hc))).to(torch.bfloat16)
        if self.output_hc_up_w4 is not None:
            quantize_x_q8_1(lo_bf16, self._x_q8_256)
            gemv_w4_g32_dp4a(self.output_hc_up_w4[0], self.output_hc_up_w4[1], self._x_q8_256, self._hc_gate, self.hc_dim, self.hc_lr)
        else:
            gemv_gguf(self.output_hc_up.data, lo_bf16, self._hc_gate, self.output_hc_up.ggml_type_id, self.hc_dim, self.hc_lr)

        hc_mix_pre(self._hc_xn, self._hc_gate.view(self.hc, self.n_embd), out=self._cur)

        if use_c2f:
            assert self._c2f_head is not None
            top1_id, _, _ = self._c2f_head.forward(self._cur, self._lm_head.data, self._lm_head.ggml_type_id)
            self._argmax_out.copy_(top1_id)
        else:
            x_q8 = quantize_x_q8_1(self._cur, self._x_q8_2048) if self.use_dp4a else None
            self._gemv_maybe_dp4a(self._lm_head, self._cur, x_q8, self._logits, self.vocab_size, self.n_embd)
            torch.argmax(self._logits, dim=0, keepdim=True, out=self._argmax_out)

    # -------------------------------------------------------------------------
    # Wave 8 Ultra: Zero-Launch Fused HC + BF16 GDN + 53us INT4 QSA + Fused MoE + C2F-128
    # -------------------------------------------------------------------------

    def _hc_pre_from_xn_q8_wave8(
        self,
        il: int,
        down_key: str,
        up_key: str,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Assumes `self._hc_xn` [4, 2048] BF16 and `self._x_q8_8192` are ALREADY computed!
        Wave 10A: 1-launch `hc_w4_down_silu_q8_1` + 1-launch exact `hc_q6k_up_and_mix_pre`!
        """
        w4_dn = self.hc_w4[(il, down_key)]
        if self.use_wave10_fusions:
            inject_f32 = self._hc_lo_inj[self.hc_lr :]
            hc_w4_down_silu_q8_1(
                w4_dn[0], w4_dn[1], self._x_q8_8192, self._x_q8_256,
                out_inject_f32=inject_f32, hc=self.hc, hc_lr=self.hc_lr, K=self.hc_dim,
            )
        else:
            gemv_w4_g32_dp4a(w4_dn[0], w4_dn[1], self._x_q8_8192, self._hc_lo_inj, self.hc_lr + self.hc, self.hc_dim)
            self._hc_lo_inj.mul_(1.0 / float(self.hc))
            lo_bf16 = F.silu(self._hc_lo_inj[: self.hc_lr]).to(torch.bfloat16)
            inject_f32 = self._hc_lo_inj[self.hc_lr :]
            quantize_x_q8_1(lo_bf16, self._x_q8_256)

        w4_up = self.hc_w4.get((il, up_key))
        if w4_up is not None:
            hc_w4_up_and_mix_pre(
                w4_up[0], w4_up[1], self._x_q8_256, self._hc_xn,
                out_cur=self._cur, out_cur_q8_1=self._x_q8_2048,
            )
        else:
            w_up = self.loader.layers[il].backbone[up_key]
            if self.use_wave10_fusions and w_up.ggml_type_id == GGML_TYPE_Q6_K:
                hc_q6k_up_and_mix_pre(
                    w_up.data, self._x_q8_256, self._hc_xn,
                    out_cur_bf16=self._cur, out_cur_q8_1=self._x_q8_2048,
                    hc=self.hc, n_embd=self.n_embd, K=self.hc_lr,
                )
            else:
                gemv_gguf_q8_1(w_up.data, self._x_q8_256, self._hc_gate, w_up.ggml_type_id, self.hc_dim, self.hc_lr)
                hc_mix_pre(self._hc_xn, self._hc_gate.view(self.hc, self.n_embd), out=self._cur)
                quantize_x_q8_1(self._cur, self._x_q8_2048)
        return self._cur, inject_f32

    def _run_deltanet_layer_wave8(self, il: int, cur: torch.Tensor) -> torch.Tensor:
        """Wave 8 Ultra DeltaNet: W4_G32 QKVZ (322 GB/s) + BF16 Fused GDN (8.54 us!) + W4_G32 ssm_out."""
        bb = self.loader.layers[il].backbone
        st = self.gdn_states[il]

        qkvz_m = self.ssm_conv_dim + self.ssm_num_v_heads * self.ssm_head_dim
        self._gemv_backbone_w45(il, "attn_qkv_gate.weight", cur, self._x_q8_2048, self._gdn_qkvz, qkvz_m, self.n_embd)
        qkv_mixed = self._gdn_qkvz[: self.ssm_conv_dim]
        z_gate = self._gdn_qkvz[self.ssm_conv_dim :].view(self.ssm_num_v_heads, self.ssm_head_dim)

        wba = bb["ssm_beta_alpha.weight"]
        gemv_gguf(wba.data, cur, self._gdn_ba, wba.ggml_type_id, 2 * self.ssm_num_v_heads, self.n_embd)
        beta_raw = self._gdn_ba[: self.ssm_num_v_heads]
        alpha_raw = self._gdn_ba[self.ssm_num_v_heads :]

        gdn_decode_step_bf16_fused(
            qkv_mixed=qkv_mixed,
            z_gate=z_gate,
            beta_raw=beta_raw,
            alpha_raw=alpha_raw,
            ssm_dt=bb["ssm_dt.bias"].data,
            ssm_a=bb["ssm_a"].data,
            conv_state=st.conv_state,
            conv_weight=self.ssm_conv_w_f32[il],
            state_s_bf16=st.state_s,
            ssm_norm=bb["ssm_norm.weight"].data,
            eps_norm=self.eps,
            num_k_heads=self.ssm_num_k_heads,
            num_v_heads=self.ssm_num_v_heads,
            out=self._gdn_out,
        )

        quantize_x_q8_1(self._gdn_out, self._x_q8_4096)
        self._gemv_backbone_w45(
            il, "ssm_out.weight", self._gdn_out, self._x_q8_4096, self._block_out,
            self.n_embd, self.ssm_num_v_heads * self.ssm_head_dim,
        )
        return self._block_out

    def _run_qsa_layer_wave8(self, il: int, cur: torch.Tensor) -> torch.Tensor:
        """Wave 8 Ultra QSA: W4_G32 projections + 2-level __dp4a indexer + 52.96 us Fast INT4 QSA!"""
        bb = self.loader.layers[il].backbone
        st = self.qsa_states[il]

        # All 5 input projections reuse `self._x_q8_2048` already produced by `hc_w4_up_and_mix_pre`!
        self._gemv_backbone_w45(il, "indexer.k_proj.weight", cur, self._x_q8_2048, self._idx_k_raw, self.idx_dim, self.n_embd)
        self._gemv_backbone_w45(il, "indexer.q_proj.weight", cur, self._x_q8_2048, self._idx_q, self.n_idx_head * self.idx_dim, self.n_embd)
        self._gemv_backbone_w45(il, "attn_q.weight", cur, self._x_q8_2048, self._qsa_qfull, self.n_head_q * 2 * self.head_dim, self.n_embd)
        self._gemv_backbone_w45(il, "attn_k.weight", cur, self._x_q8_2048, self._qsa_k, self.n_head_kv * self.head_dim, self.n_embd)
        self._gemv_backbone_w45(il, "attn_v.weight", cur, self._x_q8_2048, self._qsa_v, self.n_head_kv * self.head_dim, self.n_embd)

        q_paired = self._qsa_qfull.view(self.n_head_q, 2, self.head_dim)
        self._qsa_q_in.copy_(q_paired[:, 0, :])
        self._qsa_gate.copy_(q_paired[:, 1, :])

        assert st.k_pool_int8 is not None and st.k_super_int8 is not None
        qsa_indexer_update_pool_dpos(
            k_raw=self._idx_k_raw,
            idx_k_ring=st.idx_k_ring,
            k_norm_w=bb["indexer.k_norm.weight"].data,
            rope_cos_table=self.rope_cos,
            rope_sin_table=self.rope_sin,
            k_pool_int8=st.k_pool_int8,
            k_pool_scale=st.k_pool_scale,
            k_super_int8=st.k_super_int8,
            k_super_scale=st.k_super_scale,
            d_pos=self._d_pos,
            rope_dim=self.rope_dim,
            eps=self.eps,
        )
        qsa_mqa_indexer_select_dpos(
            q_idx=self._idx_q.view(self.n_idx_head, self.idx_dim),
            k_pool_int8=st.k_pool_int8,
            k_pool_scale=st.k_pool_scale,
            k_super_int8=st.k_super_int8,
            k_super_scale=st.k_super_scale,
            d_pos=self._d_pos,
            sel_tokens_out=self._sel_tokens_gpu,
            d_n_sel_out=self._d_n_sel,
            q_norm_w=bb["indexer.q_norm.weight"].data,
            rope_cos_table=self.rope_cos,
            rope_sin_table=self.rope_sin,
            rope_dim=self.rope_dim,
            eps=self.eps,
            q_int8_buf=self._idx_q_i8,
            q_scale_buf=self._idx_q_sc,
            top_super_buf=self._idx_top_super,
        )
        if self.qsa_top_k < 2048:
            self._d_n_sel.clamp_(max=self.qsa_top_k)

        assert st.k_int4 is not None and st.v_int4 is not None
        qsa_decode_step_int4_fast_dpos(
            q_in=self._qsa_q_in,
            k_in=self._qsa_k.view(self.n_head_kv, self.head_dim),
            v_in=self._qsa_v.view(self.n_head_kv, self.head_dim),
            gate=self._qsa_gate,
            q_norm_w=bb["attn_q_norm.weight"].data,
            k_norm_w=bb["attn_k_norm.weight"].data,
            rope_cos_table=self.rope_cos,
            rope_sin_table=self.rope_sin,
            k_int4=st.k_int4,
            v_int4=st.v_int4,
            k_scale_f16=st.k_scale_f16,
            v_scale_f16=st.v_scale_f16,
            d_pos=self._d_pos,
            sel_tokens=self._sel_tokens_gpu,
            d_n_sel=self._d_n_sel,
            rope_dim=self.rope_dim,
            eps=self.eps,
            n_splits=16,
            scratch=self._qsa_fast_scratch,
            out=self._qsa_out,
        )

        qsa_flat = self._qsa_out.view(-1)
        quantize_x_q8_1(qsa_flat, self._x_q8_4096)
        self._gemv_backbone_w45(il, "attn_output.weight", qsa_flat, self._x_q8_4096, self._block_out, self.n_embd, self.n_head_q * self.head_dim)
        return self._block_out

    def _run_moe_ffn_wave8(
        self,
        il: int,
        cur: torch.Tensor,
        ffn_inject: Optional[torch.Tensor] = None,
        next_w_norm: Optional[torch.Tensor] = None,
        fused_hc_combine: bool = False,
    ) -> torch.Tensor:
        """Wave 8/10/11 Ultra MoE: VRAM-aware / Precision Cold-Tail Prune router + Fused Gate+Up+SwiGLU+Q8_1
        + Native Q5_K Dual Shared Expert + optional 1-launch `moe_reduce_and_hc_combine_rmsnorm_q8_1`!"""
        lw = self.loader.layers[il]
        bb = lw.backbone
        exps = lw.routed_experts

        # 1. Router (exact / precision cold-tail prune / vram_tail / vram_only + adaptive K_dyn)
        k_max = self.top_k
        topk_ids = self._topk_ids[:k_max]
        topk_weights = self._topk_weights[:k_max]
        w_router_bf16 = self.router_w_bf16.get(il)
        if w_router_bf16 is not None:
            torch.mv(w_router_bf16, cur, out=self._router_logits_bf16)
            self._router_logits.copy_(self._router_logits_bf16)
        else:
            torch.mv(bb["ffn_gate_inp.weight"].data, cur.float(), out=self._router_logits)
        if self.vram_router_mode == "exact" and self.adaptive_topk_tau >= 1.0 and self.cold_prune_tau <= 0.0:
            moe_router_topk(
                self._router_logits,
                top_k=k_max,
                renorm=True,
                weights_scale=1.0,
                topk_ids=topk_ids,
                topk_weights=topk_weights,
            )
            dk_arg: Optional[torch.Tensor] = None
        else:
            vram_only_tail = (self.vram_router_mode in ("vram_tail", "vram_only"))
            keep_top1_exact = (self.vram_router_mode != "vram_only")
            moe_router_topk_vram_aware(
                self._router_logits,
                is_vram_mask=self._is_vram_u8[il],
                top_k=k_max,
                min_k=self.adaptive_topk_min_k,
                tau_cum=self.adaptive_topk_tau,
                vram_only_tail=vram_only_tail,
                keep_top1_exact=keep_top1_exact,
                vram_bonus=0.0,
                topk_ids=topk_ids,
                topk_weights=topk_weights,
                d_k_active=self._d_k_active,
                d_k_accum=self._d_k_accum,
                cold_prune_tau=self.cold_prune_tau,
                keep_exact_top=self.keep_exact_top,
            )
            dk_arg = self._d_k_active

        # 2. GPU-side pointer gather (ZERO CPU sync!)
        ids_i64 = self._topk_ids_i64[:k_max]
        ids_i64.copy_(topk_ids)
        ht_gate = exps["ffn_gate_exps.weight"]
        ht_up = exps["ffn_up_exps.weight"]
        ht_down = exps["ffn_down_exps.weight"]
        ptrs_g = self._moe_ptrs_gpu[0, :k_max]
        ptrs_u = self._moe_ptrs_gpu[1, :k_max]
        ptrs_d = self._moe_ptrs_gpu[2, :k_max]
        torch.index_select(ht_gate.ptr_table, 0, ids_i64, out=ptrs_g)
        torch.index_select(ht_up.ptr_table, 0, ids_i64, out=ptrs_u)
        torch.index_select(ht_down.ptr_table, 0, ids_i64, out=ptrs_d)

        # 3. Fused Gate+Up+SwiGLU+Q8_1 (1 kernel instead of 4!) + Down projection!
        moe_act_q8 = self._moe_act_q8[:k_max]
        moe_down = self._moe_down[:k_max]
        moe_fused_gate_up_swiglu_q8_1(
            ptrs_g, ptrs_u, self._x_q8_2048, moe_act_q8,
            ht_gate.ggml_type_id, N_out=ht_gate.N_out, K=ht_gate.K, top_k=k_max,
            d_k_active=dk_arg,
        )
        moe_batched_gemv_gguf_q8_1(
            None, moe_act_q8, None, moe_down,
            ht_down.ggml_type_id, ht_down.N_out, ht_down.K, k_max, 0,
            ptr_table=ptrs_d, d_k_active=dk_arg,
        )

        # 4. Shared Expert: Fused W4_G32 OR Wave 10A exact native Q5_K dual Gate+Up+SwiGLU+Q8_1!
        wg_sh = self._w4_backbone.get((il, "ffn_gate_shexp.weight"))
        wu_sh = self._w4_backbone.get((il, "ffn_up_shexp.weight"))
        if wg_sh is not None and wu_sh is not None:
            w4_g32_dual_gate_up_swiglu_q8_1(
                wg_sh[0], wg_sh[1], wu_sh[0], wu_sh[1],
                self._x_q8_2048, self._x_q8_512, N_out=self.n_ff_shexp, K=self.n_embd,
            )
        else:
            t_gsh = bb["ffn_gate_shexp.weight"]
            t_ush = bb["ffn_up_shexp.weight"]
            if self.use_wave10_fusions and t_gsh.ggml_type_id == GGML_TYPE_Q5_K and t_ush.ggml_type_id == GGML_TYPE_Q5_K:
                shexp_q5k_dual_gate_up_swiglu_q8_1(
                    t_gsh.data, t_ush.data, self._x_q8_2048, self._x_q8_512,
                    out_act_bf16=None, N_out=self.n_ff_shexp, K=self.n_embd,
                )
            else:
                self._gemv_backbone_w45(il, "ffn_gate_shexp.weight", cur, self._x_q8_2048, self._sh_gate, self.n_ff_shexp, self.n_embd)
                self._gemv_backbone_w45(il, "ffn_up_shexp.weight", cur, self._x_q8_2048, self._sh_up, self.n_ff_shexp, self.n_embd)
                moe_swiglu_fuse(self._sh_gate, self._sh_up, out=self._sh_act)
                quantize_x_q8_1(self._sh_act, self._x_q8_512)
        self._gemv_backbone_w45(il, "ffn_down_shexp.weight", self._sh_act, self._x_q8_512, self._sh_down, self.n_embd, self.n_ff_shexp)

        if fused_hc_combine and ffn_inject is not None and self.use_wave10_fusions:
            moe_reduce_and_hc_combine_rmsnorm_q8_1(
                moe_down=moe_down,
                topk_weights=topk_weights,
                sh_down=self._sh_down,
                sh_gate_w=bb["ffn_gate_inp_shexp.weight"].data,
                cur_bf16=cur,
                res_hc=self._res_hc,
                ffn_inject=ffn_inject,
                next_w_norm=next_w_norm,
                out_xn=(self._hc_xn if next_w_norm is not None else None),
                out_xn_q8_1=(self._x_q8_8192 if next_w_norm is not None else None),
                d_k_active=dk_arg,
                eps=self.eps,
            )
            return self._block_out

        torch.mv(bb["ffn_gate_inp_shexp.weight"].data.unsqueeze(0), cur.float(), out=self._sh_gate_scalar)
        moe_weighted_reduce(
            moe_down,
            topk_weights,
            shared_out=self._sh_down,
            shared_gate=self._sh_gate_scalar,
            out=self._block_out,
        )
        return self._block_out

    def _run_wave8_ultra_layer0(self) -> None:
        """Graph 0 in Wave 8/10/11 Ultra: Layer 0 with fused HC + BF16 GDN + Fused MoE."""
        hc_rms_norm(self._res_hc, self.hc_attn_norm_bf16[0], eps=self.eps, out=self._hc_xn)
        quantize_x_q8_1(self._hc_xn.view(-1), self._x_q8_8192)
        cur, attn_inj = self._hc_pre_from_xn_q8_wave8(0, "hc_attn_down_inject.weight", "hc_attn_up.weight")
        attn_out = self._run_deltanet_layer_wave8(0, cur)
        hc_combine_and_rmsnorm_q8_1(
            self._res_hc, attn_out, attn_inj, self.hc_ffn_norm_bf16[0],
            out_xn=self._hc_xn, out_xn_q8_1=self._x_q8_8192, eps=self.eps,
        )
        cur, ffn_inj = self._hc_pre_from_xn_q8_wave8(0, "hc_ffn_down_inject.weight", "hc_ffn_up.weight")
        if self.use_wave10_fusions:
            # Plain combine (Layer 1 PLE modifies _res_hc before Layer 1 Pre-Attn HC!)
            self._run_moe_ffn_wave8(0, cur, ffn_inject=ffn_inj, next_w_norm=None, fused_hc_combine=True)
        else:
            ffn_out = self._run_moe_ffn_wave8(0, cur)
            hc_combine_post(self._res_hc, ffn_out, ffn_inj)

    def _run_wave8_ultra_1_to_39(self, use_c2f: bool) -> None:
        """Graph 1 in Wave 8/10/11 Ultra: PLE + ALL Layers 1..39 + advance_d_pos + Final HC + C2F-128/Q5_K LM Head."""
        if 1 in self.ple_layers:
            self._run_ple_engram_from_static_gpu(1)

        hc_rms_norm(self._res_hc, self.hc_attn_norm_bf16[1], eps=self.eps, out=self._hc_xn)
        quantize_x_q8_1(self._hc_xn.view(-1), self._x_q8_8192)

        for il in range(1, self.n_layers):
            cur, attn_inj = self._hc_pre_from_xn_q8_wave8(il, "hc_attn_down_inject.weight", "hc_attn_up.weight")
            if self.loader.layers[il].kind == "DeltaNet":
                attn_out = self._run_deltanet_layer_wave8(il, cur)
            else:
                attn_out = self._run_qsa_layer_wave8(il, cur)

            hc_combine_and_rmsnorm_q8_1(
                self._res_hc, attn_out, attn_inj, self.hc_ffn_norm_bf16[il],
                out_xn=self._hc_xn, out_xn_q8_1=self._x_q8_8192, eps=self.eps,
            )
            cur, ffn_inj = self._hc_pre_from_xn_q8_wave8(il, "hc_ffn_down_inject.weight", "hc_ffn_up.weight")
            next_norm = self.hc_attn_norm_bf16[il + 1] if (il + 1 < self.n_layers) else self.output_hc_norm_bf16
            if self.use_wave10_fusions:
                self._run_moe_ffn_wave8(il, cur, ffn_inject=ffn_inj, next_w_norm=next_norm, fused_hc_combine=True)
            else:
                ffn_out = self._run_moe_ffn_wave8(il, cur)
                hc_combine_and_rmsnorm_q8_1(
                    self._res_hc, ffn_out, ffn_inj, next_norm,
                    out_xn=self._hc_xn, out_xn_q8_1=self._x_q8_8192, eps=self.eps,
                )

        advance_d_pos(self._d_pos)

        # Final Output HC (already has `_hc_xn` and `_x_q8_8192` from Layer 39 post-combine!)
        assert self.output_hc_down_w4 is not None and self.output_hc_up_w4 is not None
        if self.use_wave10_fusions:
            hc_w4_down_silu_q8_1(
                self.output_hc_down_w4[0], self.output_hc_down_w4[1],
                self._x_q8_8192, self._x_q8_256,
                out_inject_f32=None, hc=self.hc, hc_lr=self.hc_lr, K=self.hc_dim,
            )
        else:
            gemv_w4_g32_dp4a(self.output_hc_down_w4[0], self.output_hc_down_w4[1], self._x_q8_8192, self._hc_lo_only, self.hc_lr, self.hc_dim)
            lo_bf16 = F.silu(self._hc_lo_only * (1.0 / float(self.hc))).to(torch.bfloat16)
            quantize_x_q8_1(lo_bf16, self._x_q8_256)
        hc_w4_up_and_mix_pre(
            self.output_hc_up_w4[0], self.output_hc_up_w4[1], self._x_q8_256, self._hc_xn,
            out_cur=self._cur, out_cur_q8_1=self._x_q8_2048,
        )

        if use_c2f:
            assert self._c2f_head is not None
            lm_ptr = self._lm_head.dev_ptr if self._lm_head.is_pinned else 0
            top1_id, _, _ = self._c2f_head.forward(
                self._cur, self._lm_head.data, self._lm_head.ggml_type_id, lm_head_dev_ptr=lm_ptr
            )
            self._argmax_out.copy_(top1_id)
        else:
            self._gemv_maybe_dp4a(self._lm_head, self._cur, self._x_q8_2048, self._logits, self.vocab_size, self.n_embd)
            torch.argmax(self._logits, dim=0, keepdim=True, out=self._argmax_out)

    @torch.inference_mode()
    def profile_wave8_ultra_1step(self, token_id: int = 100) -> Dict[str, float]:
        """Measure per-component GPU time (ms) on 1 Wave 8 Ultra token at current `d_pos`."""
        def _ev() -> torch.cuda.Event:
            return torch.cuda.Event(enable_timing=True)

        totals = {"hc_80x": 0.0, "gdn_30L": 0.0, "qsa_10L": 0.0, "moe_40L": 0.0, "ple_1L": 0.0, "lm_head": 0.0}
        emb = self._embed_token_bf16(token_id)
        self._res_hc.copy_(emb.unsqueeze(0).expand(self.hc, self.n_embd))
        self._ple_emb_gpu.zero_()
        torch.cuda.synchronize(self.device)

        e0, e1 = _ev(), _ev()
        for il in range(self.n_layers):
            if il == 1 and 1 in self.ple_layers:
                e0.record()
                self._run_ple_engram_from_static_gpu(1)
                e1.record(); torch.cuda.synchronize(self.device)
                totals["ple_1L"] += e0.elapsed_time(e1)

            if il in (0, 1):
                e0.record()
                hc_rms_norm(self._res_hc, self.hc_attn_norm_bf16[il], eps=self.eps, out=self._hc_xn)
                quantize_x_q8_1(self._hc_xn.view(-1), self._x_q8_8192)
                cur, attn_inj = self._hc_pre_from_xn_q8_wave8(il, "hc_attn_down_inject.weight", "hc_attn_up.weight")
                e1.record(); torch.cuda.synchronize(self.device)
                totals["hc_80x"] += e0.elapsed_time(e1)
            else:
                e0.record()
                cur, attn_inj = self._hc_pre_from_xn_q8_wave8(il, "hc_attn_down_inject.weight", "hc_attn_up.weight")
                e1.record(); torch.cuda.synchronize(self.device)
                totals["hc_80x"] += e0.elapsed_time(e1)

            e0.record()
            if self.loader.layers[il].kind == "DeltaNet":
                attn_out = self._run_deltanet_layer_wave8(il, cur)
                e1.record(); torch.cuda.synchronize(self.device)
                totals["gdn_30L"] += e0.elapsed_time(e1)
            else:
                attn_out = self._run_qsa_layer_wave8(il, cur)
                e1.record(); torch.cuda.synchronize(self.device)
                totals["qsa_10L"] += e0.elapsed_time(e1)

            e0.record()
            hc_combine_and_rmsnorm_q8_1(
                self._res_hc, attn_out, attn_inj, self.hc_ffn_norm_bf16[il],
                out_xn=self._hc_xn, out_xn_q8_1=self._x_q8_8192, eps=self.eps,
            )
            cur, ffn_inj = self._hc_pre_from_xn_q8_wave8(il, "hc_ffn_down_inject.weight", "hc_ffn_up.weight")
            e1.record(); torch.cuda.synchronize(self.device)
            totals["hc_80x"] += e0.elapsed_time(e1)

            e0.record()
            ffn_out = self._run_moe_ffn_wave8(il, cur)
            e1.record(); torch.cuda.synchronize(self.device)
            totals["moe_40L"] += e0.elapsed_time(e1)

            e0.record()
            if il == 0:
                hc_combine_post(self._res_hc, ffn_out, ffn_inj)
            else:
                next_norm = self.hc_attn_norm_bf16[il + 1] if (il + 1 < self.n_layers) else self.output_hc_norm_bf16
                hc_combine_and_rmsnorm_q8_1(
                    self._res_hc, ffn_out, ffn_inj, next_norm,
                    out_xn=self._hc_xn, out_xn_q8_1=self._x_q8_8192, eps=self.eps,
                )
            e1.record(); torch.cuda.synchronize(self.device)
            totals["hc_80x"] += e0.elapsed_time(e1)

        e0.record()
        assert self.output_hc_down_w4 is not None and self.output_hc_up_w4 is not None
        if self.use_wave10_fusions:
            hc_w4_down_silu_q8_1(
                self.output_hc_down_w4[0], self.output_hc_down_w4[1],
                self._x_q8_8192, self._x_q8_256,
                out_inject_f32=None, hc=self.hc, hc_lr=self.hc_lr, K=self.hc_dim,
            )
        else:
            gemv_w4_g32_dp4a(self.output_hc_down_w4[0], self.output_hc_down_w4[1], self._x_q8_8192, self._hc_lo_only, self.hc_lr, self.hc_dim)
            lo_bf16 = F.silu(self._hc_lo_only * (1.0 / float(self.hc))).to(torch.bfloat16)
            quantize_x_q8_1(lo_bf16, self._x_q8_256)
        hc_w4_up_and_mix_pre(
            self.output_hc_up_w4[0], self.output_hc_up_w4[1], self._x_q8_256, self._hc_xn,
            out_cur=self._cur, out_cur_q8_1=self._x_q8_2048,
        )
        e1.record(); torch.cuda.synchronize(self.device)
        totals["hc_80x"] += e0.elapsed_time(e1)

        e0.record()
        if self.use_c2f_lm_head and self._c2f_head is not None:
            lm_ptr = self._lm_head.dev_ptr if self._lm_head.is_pinned else 0
            self._c2f_head.forward(self._cur, self._lm_head.data, self._lm_head.ggml_type_id, lm_head_dev_ptr=lm_ptr)
        else:
            self._gemv_maybe_dp4a(self._lm_head, self._cur, self._x_q8_2048, self._logits, self.vocab_size, self.n_embd)
        e1.record(); torch.cuda.synchronize(self.device)
        totals["lm_head"] += e0.elapsed_time(e1)
        totals["sum_ms"] = sum(totals.values())
        return {k: round(v, 3) for k, v in totals.items()}

    @torch.inference_mode()
    def capture_zero_split_cuda_graphs(self, use_c2f: bool = False) -> Dict[str, Any]:
        """Collapse ALL 40 layers + 10 QSA layers + 128K INT4 KV + LM Head into ONLY 2 CUDAGraphs!

        Graph 0:       Layer 0 (HC + DeltaNet + MoE + HC)
        (Host copy of async-prefetched 4 KB SSD Engram `ple_emb_bf16` -> `self._ple_emb_gpu`)
        Graph 1_to_39: Layer 1 PLE Engram + ALL Layers 1..39 (including ALL 10 QSA layers via GPU d_pos!)
                       + advance_d_pos(d_pos) + Final HC + LM Head + argmax!
        """
        t0 = time.perf_counter()
        if use_c2f and self._c2f_head is None:
            self.use_c2f_lm_head = True
            self._init_wave2_components()

        vram_before = torch.cuda.memory_allocated(self.device)
        self.reset_state()
        self._ple_emb_gpu.zero_()
        emb = self._embed_token_bf16(100)
        self._res_hc.copy_(emb.unsqueeze(0).expand(self.hc, self.n_embd))

        if self.use_wave8_ultra:
            def _seg_0() -> None:
                self._run_wave8_ultra_layer0()

            def _seg_1_to_39(c2f_flag: bool) -> None:
                self._run_wave8_ultra_1_to_39(use_c2f=c2f_flag)
        else:
            def _seg_0() -> None:
                self._run_layer_w45(0)

            def _seg_1_to_39(c2f_flag: bool) -> None:
                if 1 in self.ple_layers:
                    self._run_ple_engram_from_static_gpu(1)
                for il in range(1, self.n_layers):
                    self._run_layer_w45(il)
                advance_d_pos(self._d_pos)
                self._run_final_hc_and_head_w45(use_c2f=c2f_flag)

        # 1. Warmup 2 full passes on side stream
        capture_full = not (use_c2f and self._lm_head.is_pinned)
        cap_stream = torch.cuda.Stream(device=self.device)
        cap_stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(cap_stream):
            for _ in range(2):
                _seg_0()
                if capture_full:
                    _seg_1_to_39(False)
                if use_c2f and self._c2f_head is not None:
                    self._d_pos.zero_()
                    _seg_1_to_39(True)
        torch.cuda.current_stream(self.device).wait_stream(cap_stream)
        torch.cuda.synchronize(self.device)

        # 2. Release any previous graphs and capture ONLY 2 CUDAGraphs sharing ONE pool!
        self._g_zs_layer0 = None
        self._g_zs_1_to_39 = None
        self._g_zs_1_to_39_c2f = None
        self._zs_pool = None
        torch.cuda.empty_cache()
        self._zs_pool = torch.cuda.graph_pool_handle()

        g0 = torch.cuda.CUDAGraph()
        with torch.cuda.stream(cap_stream):
            with torch.cuda.graph(g0, pool=self._zs_pool):
                _seg_0()
        self._g_zs_layer0 = g0

        if capture_full:
            g1 = torch.cuda.CUDAGraph()
            with torch.cuda.stream(cap_stream):
                with torch.cuda.graph(g1, pool=self._zs_pool):
                    _seg_1_to_39(False)
            self._g_zs_1_to_39 = g1
        else:
            self._g_zs_1_to_39 = None

        if use_c2f and self._c2f_head is not None:
            g1_c2f = torch.cuda.CUDAGraph()
            with torch.cuda.stream(cap_stream):
                with torch.cuda.graph(g1_c2f, pool=self._zs_pool):
                    _seg_1_to_39(True)
            self._g_zs_1_to_39_c2f = g1_c2f
        else:
            self._g_zs_1_to_39_c2f = None

        torch.cuda.synchronize(self.device)
        self._zs_captured = True
        self.reset_state()

        vram_delta_mb = (torch.cuda.memory_allocated(self.device) - vram_before) / (1024 ** 2)
        elapsed_s = time.perf_counter() - t0
        n_graphs = 1 + (1 if self._g_zs_1_to_39 is not None else 0) + (1 if self._g_zs_1_to_39_c2f is not None else 0)
        if self.verbose:
            print(
                f"[Wave45 Zero-Split CUDAGraph] Captured {n_graphs} graphs in {elapsed_s:.2f}s | "
                f"Pool VRAM delta={vram_delta_mb:.1f} MB | dp4a={self.use_dp4a} | w4_hc={self.compress_hc_w4} | kv={self.kv_mode}",
                flush=True,
            )
        return {
            "capture_time_s": round(elapsed_s, 2),
            "n_graphs": n_graphs,
            "vram_delta_mb": round(vram_delta_mb, 1),
        }

    @torch.inference_mode()
    def decode_step_zero_split(self, token_id: int, use_c2f: bool = False) -> int:
        """Ultra-fast 2-Graph Zero-Split CUDAGraph decode step (ONLY 2 cuGraphLaunches/token!)."""
        assert self._zs_captured, "Call capture_zero_split_cuda_graphs() first!"
        if self.cur_pos >= self.max_ctx:
            raise ValueError(f"Position {self.cur_pos} exceeds max_ctx={self.max_ctx}")

        # 0. Prefetch Layer-1 SSD Engram rows asynchronously while Graph 0 replays!
        ple_future: Optional[Future] = None
        if self.ple_layers and self.loader.engram.available and self.ple_head_vocab_sizes:
            row_ids = ple_ngram_hash_host(
                token_id,
                self.prev_tokens,
                self.ple_ngram,
                self.ple_heads_per_ngram,
                self.ple_eos_token_id,
                self.ple_multipliers,
                self.ple_head_vocab_sizes,
                self.ple_head_offsets,
            )
            ple_future = self._ple_executor.submit(self.loader.engram.gather_ple_rows, row_ids)

        # 1. Embed 1 token -> static `self._res_hc`
        emb = self._embed_token_bf16(token_id)
        self._res_hc.copy_(emb.unsqueeze(0).expand(self.hc, self.n_embd))

        # 2. Launch Graph 0 (Layer 0)
        assert self._g_zs_layer0 is not None
        self._g_zs_layer0.replay()

        # 3. Copy async-prefetched 4 KB SSD Engram row into static GPU buffer
        if ple_future is not None:
            ple_rows_f32 = ple_future.result()
            self._ple_emb_gpu.copy_(ple_rows_f32.reshape(self.n_embd).to(dtype=torch.bfloat16), non_blocking=True)
        else:
            self._ple_emb_gpu.zero_()

        # 4. Launch Graph 1 (Layers 1..39 + ALL 10 QSA + advance_d_pos + Final HC + LM Head + argmax!)
        if use_c2f:
            assert self._g_zs_1_to_39_c2f is not None
            self._g_zs_1_to_39_c2f.replay()
        else:
            assert self._g_zs_1_to_39 is not None
            self._g_zs_1_to_39.replay()

        # 5. Update host-side token history & read 1 int64 scalar!
        self.prev_tokens.append(int(token_id))
        if len(self.prev_tokens) > self.ple_ngram:
            self.prev_tokens = self.prev_tokens[-self.ple_ngram :]
        self.cur_pos += 1
        return int(self._argmax_out.item())

    @torch.inference_mode()
    def generate_zero_split(
        self,
        prompt_text: str,
        max_new_tokens: int = 64,
        use_c2f: bool = False,
        use_chat_template: bool = True,
    ) -> Dict[str, Any]:
        """Greedy prefill + decode using 2-Graph Zero-Split CUDAGraph replay."""
        assert self._zs_captured, "Call capture_zero_split_cuda_graphs() first!"
        self.reset_state()
        tok = self.loader.tokenizer
        if use_chat_template and "<|im_start|>" not in prompt_text:
            formatted = (
                "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
                f"<|im_start|>user\n{prompt_text}<|im_end|>\n"
                "<|im_start|>assistant\n<think></think>"
            )
        else:
            formatted = prompt_text

        prompt_ids = tok.encode(formatted)
        if not prompt_ids:
            prompt_ids = [tok.eos_token_id]

        t_prefill_0 = time.perf_counter()
        next_id = prompt_ids[-1]
        for tid in prompt_ids:
            next_id = self.decode_step_zero_split(tid, use_c2f=use_c2f)
        torch.cuda.synchronize(self.device)
        prefill_s = time.perf_counter() - t_prefill_0

        gen_ids: List[int] = [next_id]
        t_dec_0 = time.perf_counter()
        if next_id != tok.eos_token_id:
            for _ in range(1, max_new_tokens):
                next_id = self.decode_step_zero_split(gen_ids[-1], use_c2f=use_c2f)
                gen_ids.append(next_id)
                if next_id == tok.eos_token_id:
                    break
        torch.cuda.synchronize(self.device)
        decode_s = time.perf_counter() - t_dec_0

        n_dec_steps = max(1, len(gen_ids) - 1)
        tok_s = n_dec_steps / max(decode_s, 1e-9)
        ms_tok = (decode_s * 1000.0) / n_dec_steps

        out_text = tok.decode(gen_ids, skip_special_tokens=True)
        vram_gb = torch.cuda.memory_allocated(self.device) / (1024 ** 3)
        pinned_gb = self.loader.stats["total_pinned_ram_mb"] / 1024.0

        return {
            "prompt": prompt_text,
            "generated_text": out_text,
            "generated_ids": gen_ids,
            "prompt_tokens": len(prompt_ids),
            "generated_tokens": len(gen_ids),
            "prefill_s": round(prefill_s, 3),
            "decode_s": round(decode_s, 3),
            "tok_s": round(tok_s, 2),
            "ms_tok": round(ms_tok, 2),
            "vram_gb": round(vram_gb, 3),
            "pinned_ram_gb": round(pinned_gb, 3),
        }

    @torch.inference_mode()
    def decode_step_w45_eager(self, token_id: int, use_dp4a_override: Optional[bool] = None) -> int:
        """Eager Wave 4+5 step (supports `use_dp4a_override=False` for exact cosine verification vs CUDAGraph)."""
        prev_dp4a = self.use_dp4a
        if use_dp4a_override is not None:
            self.use_dp4a = bool(use_dp4a_override)
        try:
            ple_future: Optional[Future] = None
            if self.ple_layers and self.loader.engram.available and self.ple_head_vocab_sizes:
                row_ids = ple_ngram_hash_host(
                    token_id, self.prev_tokens, self.ple_ngram, self.ple_heads_per_ngram,
                    self.ple_eos_token_id, self.ple_multipliers, self.ple_head_vocab_sizes, self.ple_head_offsets,
                )
                ple_future = self._ple_executor.submit(self.loader.engram.gather_ple_rows, row_ids)

            emb = self._embed_token_bf16(token_id)
            self._res_hc.copy_(emb.unsqueeze(0).expand(self.hc, self.n_embd))
            self._run_layer_w45(0)

            if ple_future is not None:
                ple_rows_f32 = ple_future.result()
                self._ple_emb_gpu.copy_(ple_rows_f32.reshape(self.n_embd).to(dtype=torch.bfloat16), non_blocking=True)
            else:
                self._ple_emb_gpu.zero_()

            if 1 in self.ple_layers:
                self._run_ple_engram_from_static_gpu(1)
            for il in range(1, self.n_layers):
                self._run_layer_w45(il)
            advance_d_pos(self._d_pos)
            self._run_final_hc_and_head_w45(use_c2f=False)

            self.prev_tokens.append(int(token_id))
            if len(self.prev_tokens) > self.ple_ngram:
                self.prev_tokens = self.prev_tokens[-self.ple_ngram :]
            self.cur_pos += 1
            return int(self._argmax_out.item())
        finally:
            self.use_dp4a = prev_dp4a

    def close(self) -> None:
        self._ple_executor.shutdown(wait=False)
        if self._owns_loader:
            self.loader.close()
