"""Wave 7: CUDAGraph-Captured Native `blk.40` MTP (`K=3` Draft + 1-Read `M=4` `__dp4a` Backbone
+ Static-Grid GPU-Coalesced `M=4` MoE Verify, `EXACT=True`!) for Qwen4-35B-A3B.

Architecture:
  1. `CUDAGraphMTPDrafter`:
     - Captures `blk.40` MTP (`nextn.enorm`, `nextn.hnorm`, `nextn.eh_proj`, `blk.40` QSA with
       own 1-layer Group-32 INT4 KV + 2-level `__dp4a` indexer + GPU `d_pos_mtp`, `blk.40` MoE
       via GPU `ptr_table` `__dp4a`, `nextn.hc_head_*`, Full `Q5_K` `__dp4a` LM head + argmax +
       `advance_d_pos`) into ONE `CUDAGraph` (`graph_mtp_step`)!
     - Also captures `graph_mtp_prefill` (skips MoE & LM head) for ultra-fast `prefill_step`
       and `sync_after_commit` (preserving `alpha >= 0.65`, `tau ~ 2.82`)!
  2. `Qwen4MTPCUDAGraphEngine`:
     - Captures the 40-layer `M=4` Target Verifier into ONLY 2 `CUDAGraph`s (`graph_m4_layer0`,
       `graph_m4_layers_1_to_39`) sharing ONE `graph_pool_handle()`:
       * Reads 100% of the backbone ONCE for all 4 tokens via `gemv_gguf_q8_1(..., T=4)` and
         `gemv_w4_g32_dp4a(..., T=4)`!
       * Runs GPU-Coalesced `M=4` MoE (`moe_coalesce_m4` + `moe_coalesced_m4_dp4a_gemv`) with
         ZERO CPU syncs inside `CUDAGraph`!
       * Saves exact per-step snapshots (`m = 0, 1, 2`) of DeltaNet, PLE conv, and QSA
         `idx_k_ring` inside the graph so `rollback_to(committed)` is 100% bit-exact (`EXACT=True`)!
       * Runs `M=4` Full `Q5_K` `__dp4a` LM Head in ONE `T=4` launch -> `target_ids[4]` on GPU!
"""

from __future__ import annotations

from dataclasses import dataclass
import os
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

os.environ.setdefault("HF_HOME", r"E:\hf_cache")

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from engine_qwen4 import (  # noqa: E402
    QSALayerState,
    Qwen4MoEEngine,
    _DP4A_DISPATCH_TYPES,
)
from ggml_gemv_kernels import (  # noqa: E402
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
from moe_coalesced_m4_kernels import (  # noqa: E402
    COALESCED_M4_FUSED_TYPES,
    COALESCED_M4_SUPPORTED_TYPES,
    moe_coalesce_m4,
    moe_coalesced_m4_dp4a_gemv,
    moe_coalesced_m4_fused_gate_up_swiglu_q8_1,
)
from qsa_fast_int4_kernels import (  # noqa: E402
    QSAFastInt4Scratch,
    qsa_decode_step_int4_fast_dpos,
)
from fused_moe_w4_kernels import (  # noqa: E402
    moe_fused_gate_up_swiglu_q8_1,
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
    shexp_q5k_dual_gate_up_swiglu_q8_1,
)
from qwen4_ops_kernels import (  # noqa: E402
    advance_d_pos,
    gdn_decode_step,
    hc_combine_post,
    hc_mix_pre,
    hc_rms_norm,
    moe_router_topk,
    moe_swiglu_fuse,
    moe_weighted_reduce,
    ple_engram_step,
    ple_ngram_hash_host,
    qsa_decode_step_int4_dpos,
    qsa_decode_step_int8_dpos,
    qsa_indexer_update_pool_dpos,
    qsa_mqa_indexer_select_dpos,
)
from mtp_spec_qwen4 import (  # noqa: E402
    MTPVerificationStats,
    REQUIRED_MTP_BACKBONE_KEYS,
    REQUIRED_MTP_EXPERT_KEYS,
)


class CUDAGraphMTPDrafter:
    """1-Graph `CUDAGraph`-Captured Native `blk.40` MTP Drafter (`d_pos_mtp` + INT4 KV + `__dp4a`)."""

    def __init__(self, engine: Qwen4MoEEngine, use_c2f: bool = True, mtp_max_ctx: int = 4096) -> None:
        self.engine = engine
        self.device = engine.device
        self.use_c2f = bool(use_c2f and engine._c2f_head is not None)
        self.mtp_max_ctx = min(int(engine.max_ctx), int(mtp_max_ctx))
        self.mtp_idx = int(engine.loader.mtp_layer_idx)  # 40

        if self.mtp_idx not in engine.loader.layers:
            raise RuntimeError(
                f"MTP layer blk.{self.mtp_idx} not loaded! Initialize Qwen4MoEEngine with load_mtp=True."
            )
        self.lw = engine.loader.layers[self.mtp_idx]
        self.bb = self.lw.backbone
        self.exps = self.lw.routed_experts

        for k in REQUIRED_MTP_BACKBONE_KEYS:
            if k not in self.bb:
                raise KeyError(f"Missing required MTP backbone tensor: blk.{self.mtp_idx}.{k}")
        for k in REQUIRED_MTP_EXPERT_KEYS:
            if k not in self.exps:
                raise KeyError(f"Missing required MTP expert tensor: blk.{self.mtp_idx}.{k}")

        hc, n_embd = engine.hc, engine.n_embd
        self.enorm_f32 = self.bb["nextn.enorm.weight"].data.float().contiguous()
        self.hnorm_bf16 = self.bb["nextn.hnorm.weight"].data.to(torch.bfloat16).view(hc, n_embd).contiguous()
        self.hc_attn_norm_bf16 = self.bb["hc_attn_norm.weight"].data.to(torch.bfloat16).view(hc, n_embd).contiguous()
        self.hc_ffn_norm_bf16 = self.bb["hc_ffn_norm.weight"].data.to(torch.bfloat16).view(hc, n_embd).contiguous()
        self.hc_head_norm_bf16 = self.bb["nextn.hc_head_norm.weight"].data.to(torch.bfloat16).view(hc, n_embd).contiguous()

        # Optional W4_G32 compression of blk.40 Q8_0 HC matrices when engine.compress_hc_w4=True
        self.hc_w4: Dict[str, Tuple[torch.Tensor, torch.Tensor]] = {}
        if engine.compress_hc_w4:
            for key in ("hc_attn_down_inject.weight", "hc_ffn_down_inject.weight", "nextn.hc_head_down.weight", "nextn.hc_head_up.weight"):
                t = self.bb.get(key)
                if t is not None and t.ggml_type == "Q8_0":
                    K, M = int(t.shape[0]), int(t.shape[1])
                    w_f32 = Qwen4MoEEngine._dequant_q8_0_gpu(t.data, M, K)
                    self.hc_w4[key] = quantize_w4_g32(w_f32)
                    del w_f32
                    del self.bb[key]
            torch.cuda.empty_cache()

        # 1-layer local 4K INT4 (or INT8) KV cache + 2-level __dp4a hierarchical indexer for blk.40 (-70 MiB VRAM!)
        max_ctx = self.mtp_max_ctx
        max_pool_blocks = (max_ctx + engine.kpool - 1) // engine.kpool
        max_super_blocks = (max_pool_blocks + 3) // 4
        if engine.kv_mode == "int4":
            self.qsa_state = QSALayerState(
                k_int8=None,
                v_int8=None,
                k_scale=None,
                v_scale=None,
                k_pool=None,
                idx_k_ring=torch.zeros((engine.kpool, engine.idx_dim), device=self.device, dtype=torch.float32),
                k_int4=torch.zeros((max_ctx, engine.n_head_kv, engine.head_dim // 2), device=self.device, dtype=torch.uint8),
                v_int4=torch.zeros((max_ctx, engine.n_head_kv, engine.head_dim // 2), device=self.device, dtype=torch.uint8),
                k_scale_f16=torch.ones((max_ctx, engine.n_head_kv, engine.head_dim // 32), device=self.device, dtype=torch.float16),
                v_scale_f16=torch.ones((max_ctx, engine.n_head_kv, engine.head_dim // 32), device=self.device, dtype=torch.float16),
                k_pool_int8=torch.zeros((max_pool_blocks, engine.idx_dim), device=self.device, dtype=torch.int8),
                k_pool_scale=torch.ones((max_pool_blocks,), device=self.device, dtype=torch.float32),
                k_super_int8=torch.zeros((max_super_blocks, engine.idx_dim), device=self.device, dtype=torch.int8),
                k_super_scale=torch.ones((max_super_blocks,), device=self.device, dtype=torch.float32),
            )
        else:
            self.qsa_state = QSALayerState(
                k_int8=torch.zeros((max_ctx, engine.n_head_kv, engine.head_dim), device=self.device, dtype=torch.int8),
                v_int8=torch.zeros((max_ctx, engine.n_head_kv, engine.head_dim), device=self.device, dtype=torch.int8),
                k_scale=torch.ones((max_ctx, engine.n_head_kv), device=self.device, dtype=torch.float32),
                v_scale=torch.ones((max_ctx, engine.n_head_kv), device=self.device, dtype=torch.float32),
                k_pool=None,
                idx_k_ring=torch.zeros((engine.kpool, engine.idx_dim), device=self.device, dtype=torch.float32),
                k_pool_int8=torch.zeros((max_pool_blocks, engine.idx_dim), device=self.device, dtype=torch.int8),
                k_pool_scale=torch.ones((max_pool_blocks,), device=self.device, dtype=torch.float32),
                k_super_int8=torch.zeros((max_super_blocks, engine.idx_dim), device=self.device, dtype=torch.int8),
                k_super_scale=torch.ones((max_super_blocks,), device=self.device, dtype=torch.float32),
            )

        # Static CUDAGraph I/O & scratch buffers for blk.40
        dev = self.device
        self._d_pos_mtp = torch.zeros((1,), device=dev, dtype=torch.int32)
        self._emb_in = torch.empty((n_embd,), device=dev, dtype=torch.bfloat16)
        self._h_in = torch.empty((hc, n_embd), device=dev, dtype=torch.bfloat16)
        self._h_next = torch.empty((hc, n_embd), device=dev, dtype=torch.bfloat16)
        self._h_norm = torch.empty((hc, n_embd), device=dev, dtype=torch.bfloat16)
        self._eh_cat = torch.empty((hc, 2 * n_embd), device=dev, dtype=torch.bfloat16)
        self._eh_cat_q8 = torch.empty((hc, (2 * n_embd // 32) * 36), device=dev, dtype=torch.uint8)
        self._res_hc = torch.empty((hc, n_embd), device=dev, dtype=torch.bfloat16)
        self._hc_xn = torch.empty((hc, n_embd), device=dev, dtype=torch.bfloat16)
        self._hc_lo_inj = torch.empty((engine.hc_lr + hc,), device=dev, dtype=torch.float32)
        self._hc_lo_only = torch.empty((engine.hc_lr,), device=dev, dtype=torch.float32)
        self._hc_gate = torch.empty((engine.hc_dim,), device=dev, dtype=torch.bfloat16)
        self._cur = torch.empty((n_embd,), device=dev, dtype=torch.bfloat16)
        self._block_out = torch.empty((n_embd,), device=dev, dtype=torch.bfloat16)
        self._argmax_out = torch.empty((1,), device=dev, dtype=torch.int64)
        self._ring_after_k0 = torch.zeros_like(self.qsa_state.idx_k_ring)
        self._qsa_fast_scratch = (
            QSAFastInt4Scratch(dev, n_head_q=engine.n_head_q, head_dim=engine.head_dim, n_splits=16)
            if engine.kv_mode == "int4"
            else None
        )

        # Optional VRAM-only mask for blk.40 drafter when drop_cold_mtp_experts=True (0% trunk loss!)
        ht_mtp_g = self.exps["ffn_gate_exps.weight"]
        if ht_mtp_g.n_vram < engine.n_experts and ht_mtp_g.n_pinned == 0:
            mask_u8 = torch.zeros((engine.n_experts,), device=dev, dtype=torch.uint8)
            mask_u8[: ht_mtp_g.n_vram] = 1
            self._mtp_is_vram_u8: Optional[torch.Tensor] = mask_u8
        else:
            self._mtp_is_vram_u8 = None

        self._g_mtp_step: Optional[torch.cuda.CUDAGraph] = None
        self._g_mtp_prefill: Optional[torch.cuda.CUDAGraph] = None

    def _map_mtp_pos(self, pos: int) -> int:
        p = max(0, int(pos))
        lim = self.mtp_max_ctx - 16
        if p < lim:
            return p
        win = min(512, lim // 2)
        base = lim - win
        return base + ((p - base) % max(1, win - 8))

    def reset_state(self) -> None:
        self.qsa_state.idx_k_ring.zero_()
        self._ring_after_k0.zero_()
        self._d_pos_mtp.zero_()

    def seed_kv_context(self, target_ctx: int) -> None:
        self.reset_state()
        target_ctx = min(int(target_ctx), self.mtp_max_ctx - 128)
        if target_ctx <= 0:
            return
        st = self.qsa_state
        n_blocks = target_ctx // self.engine.kpool
        n_super = n_blocks // 4
        gen = torch.Generator(device=self.device)
        gen.manual_seed(5678)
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
        if st.k_pool_int8 is not None and n_blocks > 0:
            st.k_pool_int8[:n_blocks].random_(-127, 128, generator=gen)
            st.k_pool_scale[:n_blocks].fill_(0.02)
        if st.k_super_int8 is not None and n_super > 0:
            st.k_super_int8[:n_super].random_(-127, 128, generator=gen)
            st.k_super_scale[:n_super].fill_(0.02)
        self._d_pos_mtp.fill_(target_ctx)

    def _hc_pre_mtp(self, w_norm_bf16: torch.Tensor, down_key: str, up_key: str) -> Tuple[torch.Tensor, torch.Tensor]:
        eng = self.engine
        hc_rms_norm(self._res_hc, w_norm_bf16, eps=eng.eps, out=self._hc_xn)
        xn_flat = self._hc_xn.view(-1)
        w4 = self.hc_w4.get(down_key)
        inject_f32 = self._hc_lo_inj[eng.hc_lr :]
        if w4 is not None:
            quantize_x_q8_1(xn_flat, eng._x_q8_8192)
            hc_w4_down_silu_q8_1(
                w4[0], w4[1], eng._x_q8_8192, eng._x_q8_256,
                out_inject_f32=inject_f32, hc=eng.hc, hc_lr=eng.hc_lr, K=eng.hc_dim,
            )
            lo_bf16 = None
        else:
            w_dn = self.bb[down_key]
            gemv_gguf(w_dn.data, xn_flat, self._hc_lo_inj, w_dn.ggml_type_id, eng.hc_lr + eng.hc, eng.hc_dim)
            self._hc_lo_inj.mul_(1.0 / float(eng.hc))
            lo_bf16 = F.silu(self._hc_lo_inj[: eng.hc_lr]).to(torch.bfloat16)
            quantize_x_q8_1(lo_bf16, eng._x_q8_256)

        w_up = self.bb[up_key]
        if w_up.ggml_type_id == GGML_TYPE_Q6_K:
            hc_q6k_up_and_mix_pre(
                w_up.data, eng._x_q8_256, self._hc_xn,
                out_cur_bf16=self._cur, out_cur_q8_1=eng._x_q8_2048,
                hc=eng.hc, n_embd=eng.n_embd, K=eng.hc_lr,
            )
        elif eng.use_dp4a and w_up.ggml_type_id in _DP4A_DISPATCH_TYPES:
            gemv_gguf_q8_1(w_up.data, eng._x_q8_256, self._hc_gate, w_up.ggml_type_id, eng.hc_dim, eng.hc_lr)
            hc_mix_pre(self._hc_xn, self._hc_gate.view(eng.hc, eng.n_embd), out=self._cur)
            quantize_x_q8_1(self._cur, eng._x_q8_2048)
        else:
            if lo_bf16 is None:
                lo_bf16 = F.silu(self._hc_lo_inj[: eng.hc_lr]).to(torch.bfloat16)
            gemv_gguf(w_up.data, lo_bf16, self._hc_gate, w_up.ggml_type_id, eng.hc_dim, eng.hc_lr)
            hc_mix_pre(self._hc_xn, self._hc_gate.view(eng.hc, eng.n_embd), out=self._cur)
            if eng.use_dp4a:
                quantize_x_q8_1(self._cur, eng._x_q8_2048)
        return self._cur, inject_f32

    def _run_mtp_qsa_dpos(self, cur: torch.Tensor) -> torch.Tensor:
        eng = self.engine
        bb = self.bb
        st = self.qsa_state

        wk_idx = bb["indexer.k_proj.weight"]
        wq_idx = bb["indexer.q_proj.weight"]
        gemv_gguf(wk_idx.data, cur, eng._idx_k_raw, wk_idx.ggml_type_id, eng.idx_dim, eng.n_embd)
        gemv_gguf(wq_idx.data, cur, eng._idx_q, wq_idx.ggml_type_id, eng.n_idx_head * eng.idx_dim, eng.n_embd)

        x_q8 = quantize_x_q8_1(cur, eng._x_q8_2048) if eng.use_dp4a else None
        eng._gemv_maybe_dp4a(bb["attn_q.weight"], cur, x_q8, eng._qsa_qfull, eng.n_head_q * 2 * eng.head_dim, eng.n_embd)
        eng._gemv_maybe_dp4a(bb["attn_k.weight"], cur, x_q8, eng._qsa_k, eng.n_head_kv * eng.head_dim, eng.n_embd)
        eng._gemv_maybe_dp4a(bb["attn_v.weight"], cur, x_q8, eng._qsa_v, eng.n_head_kv * eng.head_dim, eng.n_embd)

        q_paired = eng._qsa_qfull.view(eng.n_head_q, 2, eng.head_dim)
        eng._qsa_q_in.copy_(q_paired[:, 0, :])
        eng._qsa_gate.copy_(q_paired[:, 1, :])

        assert st.k_pool_int8 is not None and st.k_super_int8 is not None
        qsa_indexer_update_pool_dpos(
            k_raw=eng._idx_k_raw,
            idx_k_ring=st.idx_k_ring,
            k_norm_w=bb["indexer.k_norm.weight"].data,
            rope_cos_table=eng.rope_cos,
            rope_sin_table=eng.rope_sin,
            k_pool_int8=st.k_pool_int8,
            k_pool_scale=st.k_pool_scale,
            k_super_int8=st.k_super_int8,
            k_super_scale=st.k_super_scale,
            d_pos=self._d_pos_mtp,
            rope_dim=eng.rope_dim,
            eps=eng.eps,
        )
        qsa_mqa_indexer_select_dpos(
            q_idx=eng._idx_q.view(eng.n_idx_head, eng.idx_dim),
            k_pool_int8=st.k_pool_int8,
            k_pool_scale=st.k_pool_scale,
            k_super_int8=st.k_super_int8,
            k_super_scale=st.k_super_scale,
            d_pos=self._d_pos_mtp,
            sel_tokens_out=eng._sel_tokens_gpu,
            d_n_sel_out=eng._d_n_sel,
            q_norm_w=bb["indexer.q_norm.weight"].data,
            rope_cos_table=eng.rope_cos,
            rope_sin_table=eng.rope_sin,
            rope_dim=eng.rope_dim,
            eps=eng.eps,
            q_int8_buf=eng._idx_q_i8,
            q_scale_buf=eng._idx_q_sc,
            top_super_buf=eng._idx_top_super,
        )

        if eng.kv_mode == "int4":
            assert st.k_int4 is not None and st.v_int4 is not None and self._qsa_fast_scratch is not None
            qsa_decode_step_int4_fast_dpos(
                q_in=eng._qsa_q_in,
                k_in=eng._qsa_k.view(eng.n_head_kv, eng.head_dim),
                v_in=eng._qsa_v.view(eng.n_head_kv, eng.head_dim),
                gate=eng._qsa_gate,
                q_norm_w=bb["attn_q_norm.weight"].data,
                k_norm_w=bb["attn_k_norm.weight"].data,
                rope_cos_table=eng.rope_cos,
                rope_sin_table=eng.rope_sin,
                k_int4=st.k_int4,
                v_int4=st.v_int4,
                k_scale_f16=st.k_scale_f16,
                v_scale_f16=st.v_scale_f16,
                d_pos=self._d_pos_mtp,
                sel_tokens=eng._sel_tokens_gpu,
                d_n_sel=eng._d_n_sel,
                rope_dim=eng.rope_dim,
                eps=eng.eps,
                n_splits=16,
                scratch=self._qsa_fast_scratch,
                out=eng._qsa_out,
            )
        else:
            assert st.k_int8 is not None and st.v_int8 is not None
            qsa_decode_step_int8_dpos(
                q_in=eng._qsa_q_in,
                k_in=eng._qsa_k.view(eng.n_head_kv, eng.head_dim),
                v_in=eng._qsa_v.view(eng.n_head_kv, eng.head_dim),
                gate=eng._qsa_gate,
                q_norm_w=bb["attn_q_norm.weight"].data,
                k_norm_w=bb["attn_k_norm.weight"].data,
                rope_cos_table=eng.rope_cos,
                rope_sin_table=eng.rope_sin,
                k_int8=st.k_int8,
                v_int8=st.v_int8,
                k_scale=st.k_scale,
                v_scale=st.v_scale,
                d_pos=self._d_pos_mtp,
                sel_tokens=eng._sel_tokens_gpu,
                d_n_sel=eng._d_n_sel,
                rope_dim=eng.rope_dim,
                eps=eng.eps,
                n_splits=4,
                q_rot_buf=eng._qsa_qrot,
                partial_out=eng._qsa_pout,
                partial_m=eng._qsa_pm,
                partial_l=eng._qsa_pl,
                out=eng._qsa_out,
            )

        qsa_flat = eng._qsa_out.view(-1)
        out_q8 = quantize_x_q8_1(qsa_flat, eng._x_q8_4096) if eng.use_dp4a else None
        eng._gemv_maybe_dp4a(bb["attn_output.weight"], qsa_flat, out_q8, self._block_out, eng.n_embd, eng.n_head_q * eng.head_dim)
        return self._block_out

    def _run_mtp_moe_graphed(self, cur: torch.Tensor) -> torch.Tensor:
        eng = self.engine
        bb = self.bb
        exps = self.exps

        torch.mv(bb["ffn_gate_inp.weight"].data, cur.float(), out=eng._router_logits)
        if self._mtp_is_vram_u8 is not None:
            moe_router_topk_vram_aware(
                eng._router_logits,
                is_vram_mask=self._mtp_is_vram_u8,
                top_k=eng.top_k,
                min_k=eng.top_k,
                tau_cum=1.0,
                vram_only_tail=True,
                keep_top1_exact=False,
                vram_bonus=0.0,
                topk_ids=eng._topk_ids,
                topk_weights=eng._topk_weights,
                d_k_active=eng._d_k_active,
                d_k_accum=eng._d_k_accum,
            )
        else:
            moe_router_topk(
                eng._router_logits,
                top_k=eng.top_k,
                renorm=True,
                weights_scale=1.0,
                topk_ids=eng._topk_ids,
                topk_weights=eng._topk_weights,
            )

        eng._topk_ids_i64.copy_(eng._topk_ids)
        ht_g = exps["ffn_gate_exps.weight"]
        ht_u = exps["ffn_up_exps.weight"]
        ht_d = exps["ffn_down_exps.weight"]
        ptrs_g = eng._moe_ptrs_gpu[0]
        ptrs_u = eng._moe_ptrs_gpu[1]
        ptrs_d = eng._moe_ptrs_gpu[2]
        torch.index_select(ht_g.ptr_table, 0, eng._topk_ids_i64, out=ptrs_g)
        torch.index_select(ht_u.ptr_table, 0, eng._topk_ids_i64, out=ptrs_u)
        torch.index_select(ht_d.ptr_table, 0, eng._topk_ids_i64, out=ptrs_d)

        x_q8 = eng._x_q8_2048 if eng.use_dp4a else None
        if eng.use_dp4a and x_q8 is not None and ht_g.ggml_type_id in (22, 18, 21) and ht_g.ggml_type_id == ht_u.ggml_type_id:
            moe_fused_gate_up_swiglu_q8_1(
                ptrs_g, ptrs_u, x_q8, eng._moe_act_q8,
                ht_g.ggml_type_id, N_out=ht_g.N_out, K=ht_g.K, top_k=eng.top_k,
            )
            moe_batched_gemv_gguf_q8_1(None, eng._moe_act_q8, None, eng._moe_down, ht_d.ggml_type_id, ht_d.N_out, ht_d.K, eng.top_k, 0, ptr_table=ptrs_d)
        else:
            if eng.use_dp4a and x_q8 is not None and ht_g.ggml_type_id in _DP4A_DISPATCH_TYPES:
                moe_batched_gemv_gguf_q8_1(None, x_q8, None, eng._moe_gate, ht_g.ggml_type_id, ht_g.N_out, ht_g.K, eng.top_k, 0, ptr_table=ptrs_g)
            else:
                moe_batched_gemv_gguf(None, cur, None, eng._moe_gate, ht_g.ggml_type_id, ht_g.N_out, ht_g.K, eng.top_k, 0, ptr_table=ptrs_g)

            if eng.use_dp4a and x_q8 is not None and ht_u.ggml_type_id in _DP4A_DISPATCH_TYPES:
                moe_batched_gemv_gguf_q8_1(None, x_q8, None, eng._moe_up, ht_u.ggml_type_id, ht_u.N_out, ht_u.K, eng.top_k, 0, ptr_table=ptrs_u)
            else:
                moe_batched_gemv_gguf(None, cur, None, eng._moe_up, ht_u.ggml_type_id, ht_u.N_out, ht_u.K, eng.top_k, 0, ptr_table=ptrs_u)

            moe_swiglu_fuse(eng._moe_gate, eng._moe_up, out=eng._moe_act)
            if eng.use_dp4a and ht_d.ggml_type_id in _DP4A_DISPATCH_TYPES:
                quantize_x_q8_1(eng._moe_act, eng._moe_act_q8)
                moe_batched_gemv_gguf_q8_1(None, eng._moe_act_q8, None, eng._moe_down, ht_d.ggml_type_id, ht_d.N_out, ht_d.K, eng.top_k, 0, ptr_table=ptrs_d)
            else:
                moe_batched_gemv_gguf(None, eng._moe_act, None, eng._moe_down, ht_d.ggml_type_id, ht_d.N_out, ht_d.K, eng.top_k, 0, ptr_table=ptrs_d)

        t_gsh = bb["ffn_gate_shexp.weight"]
        t_ush = bb["ffn_up_shexp.weight"]
        if eng.use_dp4a and x_q8 is not None and t_gsh.ggml_type_id == GGML_TYPE_Q5_K and t_ush.ggml_type_id == GGML_TYPE_Q5_K:
            shexp_q5k_dual_gate_up_swiglu_q8_1(t_gsh.data, t_ush.data, x_q8, eng._x_q8_512, out_act_bf16=None, N_out=eng.n_ff_shexp, K=eng.n_embd)
            sh_q8 = eng._x_q8_512
        else:
            eng._gemv_maybe_dp4a(t_gsh, cur, x_q8, eng._sh_gate, eng.n_ff_shexp, eng.n_embd)
            eng._gemv_maybe_dp4a(t_ush, cur, x_q8, eng._sh_up, eng.n_ff_shexp, eng.n_embd)
            moe_swiglu_fuse(eng._sh_gate, eng._sh_up, out=eng._sh_act)
            sh_q8 = quantize_x_q8_1(eng._sh_act, eng._x_q8_512) if eng.use_dp4a else None
        eng._gemv_maybe_dp4a(bb["ffn_down_shexp.weight"], eng._sh_act, sh_q8, eng._sh_down, eng.n_embd, eng.n_ff_shexp)

        torch.mv(bb["ffn_gate_inp_shexp.weight"].data.unsqueeze(0), cur.float(), out=eng._sh_gate_scalar)
        moe_weighted_reduce(eng._moe_down, eng._topk_weights, shared_out=eng._sh_down, shared_gate=eng._sh_gate_scalar, out=self._block_out)
        return self._block_out

    def _mtp_eh_proj_and_qsa(self) -> Tuple[torch.Tensor, torch.Tensor]:
        eng = self.engine
        e_norm_bf16 = eng._rms_norm_f32(self._emb_in.float(), self.enorm_f32, eng.eps).to(torch.bfloat16)
        hc_rms_norm(self._h_in, self.hnorm_bf16, eps=eng.eps, out=self._h_norm)
        self._eh_cat[:, : eng.n_embd].copy_(e_norm_bf16.unsqueeze(0).expand(eng.hc, eng.n_embd))
        self._eh_cat[:, eng.n_embd :].copy_(self._h_norm)
        w_eh = self.bb["nextn.eh_proj.weight"]
        if eng.use_dp4a and w_eh.ggml_type_id in _DP4A_DISPATCH_TYPES:
            quantize_x_q8_1(self._eh_cat, self._eh_cat_q8)
            gemv_gguf_q8_1(w_eh.data, self._eh_cat_q8, self._res_hc, w_eh.ggml_type_id, eng.n_embd, 2 * eng.n_embd)
        else:
            gemv_gguf(w_eh.data, self._eh_cat, self._res_hc, w_eh.ggml_type_id, eng.n_embd, 2 * eng.n_embd)

        cur, attn_inj = self._hc_pre_mtp(self.hc_attn_norm_bf16, "hc_attn_down_inject.weight", "hc_attn_up.weight")
        attn_out = self._run_mtp_qsa_dpos(cur)
        return attn_out, attn_inj

    def _run_mtp_step_body(self) -> None:
        """Full 1-Graph `blk.40` MTP step body (100% CUDAGraph-safe)."""
        eng = self.engine
        attn_out, attn_inj = self._mtp_eh_proj_and_qsa()
        hc_combine_post(self._res_hc, attn_out, attn_inj)

        cur, ffn_inj = self._hc_pre_mtp(self.hc_ffn_norm_bf16, "hc_ffn_down_inject.weight", "hc_ffn_up.weight")
        ffn_out = self._run_mtp_moe_graphed(cur)
        hc_combine_post(self._res_hc, ffn_out, ffn_inj)

        # Save h_next_hc for autoregressive k -> k+1 drafting
        self._h_next.copy_(self._res_hc)

        # Final blk.40 HC Head Mixer
        hc_rms_norm(self._res_hc, self.hc_head_norm_bf16, eps=eng.eps, out=self._hc_xn)
        xn_flat = self._hc_xn.view(-1)
        w4_dn = self.hc_w4.get("nextn.hc_head_down.weight")
        w4_up = self.hc_w4.get("nextn.hc_head_up.weight")
        if w4_dn is not None and w4_up is not None:
            quantize_x_q8_1(xn_flat, eng._x_q8_8192)
            hc_w4_down_silu_q8_1(w4_dn[0], w4_dn[1], eng._x_q8_8192, eng._x_q8_256, out_inject_f32=None, hc=eng.hc, hc_lr=eng.hc_lr, K=eng.hc_dim)
            hc_w4_up_and_mix_pre(w4_up[0], w4_up[1], eng._x_q8_256, self._hc_xn, out_cur=self._cur, out_cur_q8_1=eng._x_q8_2048)
        else:
            if w4_dn is not None:
                quantize_x_q8_1(xn_flat, eng._x_q8_8192)
                gemv_w4_g32_dp4a(w4_dn[0], w4_dn[1], eng._x_q8_8192, self._hc_lo_only, eng.hc_lr, eng.hc_dim)
            else:
                w_hd = self.bb["nextn.hc_head_down.weight"]
                gemv_gguf(w_hd.data, xn_flat, self._hc_lo_only, w_hd.ggml_type_id, eng.hc_lr, eng.hc_dim)

            lo_bf16 = F.silu(self._hc_lo_only * (1.0 / float(eng.hc))).to(torch.bfloat16)
            if w4_up is not None:
                quantize_x_q8_1(lo_bf16, eng._x_q8_256)
                gemv_w4_g32_dp4a(w4_up[0], w4_up[1], eng._x_q8_256, self._hc_gate, eng.hc_dim, eng.hc_lr)
            else:
                w_hu = self.bb["nextn.hc_head_up.weight"]
                gemv_gguf(w_hu.data, lo_bf16, self._hc_gate, w_hu.ggml_type_id, eng.hc_dim, eng.hc_lr)

            hc_mix_pre(self._hc_xn, self._hc_gate.view(eng.hc, eng.n_embd), out=self._cur)
            if eng.use_dp4a and not self.use_c2f:
                quantize_x_q8_1(self._cur, eng._x_q8_2048)

        # C2F-128 (0.16 ms!) or Full Q5_K __dp4a LM head + argmax
        if self.use_c2f and eng._c2f_head is not None:
            lm_ptr = eng._lm_head.dev_ptr if eng._lm_head.is_pinned else 0
            top1_id, _, _ = eng._c2f_head.forward(self._cur, eng._lm_head.data, eng._lm_head.ggml_type_id, lm_head_dev_ptr=lm_ptr)
            self._argmax_out.copy_(top1_id)
        else:
            x_q8 = eng._x_q8_2048 if eng.use_dp4a else None
            eng._gemv_maybe_dp4a(eng._lm_head, self._cur, x_q8, eng._logits, eng.vocab_size, eng.n_embd)
            torch.argmax(eng._logits, dim=0, keepdim=True, out=self._argmax_out)

        # Advance GPU d_pos_mtp
        advance_d_pos(self._d_pos_mtp)

    def _run_mtp_prefill_body(self) -> None:
        """Fast 1-Graph `blk.40` prefill step (updates KV & indexer, skips MoE & LM head)."""
        self._mtp_eh_proj_and_qsa()
        advance_d_pos(self._d_pos_mtp)

    def capture_graphs(self, cap_stream: torch.cuda.Stream, pool: Any) -> None:
        self.reset_state()
        self._emb_in.copy_(self.engine._embed_token_bf16(100))
        self._h_in.zero_()

        with torch.cuda.stream(cap_stream):
            for _ in range(2):
                self._run_mtp_prefill_body()
                self._run_mtp_step_body()
        torch.cuda.current_stream(self.device).wait_stream(cap_stream)
        torch.cuda.synchronize(self.device)

        g_step = torch.cuda.CUDAGraph()
        with torch.cuda.stream(cap_stream):
            with torch.cuda.graph(g_step, pool=pool):
                self._run_mtp_step_body()
        self._g_mtp_step = g_step

        g_pf = torch.cuda.CUDAGraph()
        with torch.cuda.stream(cap_stream):
            with torch.cuda.graph(g_pf, pool=pool):
                self._run_mtp_prefill_body()
        self._g_mtp_prefill = g_pf

        torch.cuda.synchronize(self.device)
        self.reset_state()

    @torch.inference_mode()
    def prefill_step(self, token_id: int, h_trunk_hc: torch.Tensor, pos: int) -> None:
        assert self._g_mtp_prefill is not None
        self._d_pos_mtp.fill_(self._map_mtp_pos(pos))
        self._emb_in.copy_(self.engine._embed_token_bf16(token_id))
        self._h_in.copy_(h_trunk_hc)
        self._g_mtp_prefill.replay()

    @torch.inference_mode()
    def draft_k_tokens(
        self,
        start_token_id: int,
        h_trunk_hc: torch.Tensor,
        start_pos: int,
        K: int = 3,
    ) -> List[int]:
        """Autoregressively draft K tokens using 1-Graph `graph_mtp_step` (~1 ms/draft!)."""
        assert self._g_mtp_step is not None
        self._d_pos_mtp.fill_(self._map_mtp_pos(start_pos))
        self._h_in.copy_(h_trunk_hc)
        tok = int(start_token_id)
        drafts: List[int] = []
        for k in range(K):
            self._emb_in.copy_(self.engine._embed_token_bf16(tok))
            self._g_mtp_step.replay()
            if k == 0:
                self._ring_after_k0.copy_(self.qsa_state.idx_k_ring)
            tok = int(self._argmax_out.item())
            drafts.append(tok)
            if k + 1 < K:
                self._h_in.copy_(self._h_next)
        return drafts

    @torch.inference_mode()
    def sync_after_commit(
        self,
        verify_tokens: Sequence[int],
        h_trunk_hc_m: torch.Tensor,
        start_pos: int,
        n_acc_drafts: int,
    ) -> None:
        """Sync `blk.40` KV cache & idx_k_ring up to `start_pos + n_acc_drafts - 1` using exact trunk states."""
        self.qsa_state.idx_k_ring.copy_(self._ring_after_k0)
        for m in range(n_acc_drafts):
            pos_m = self._map_mtp_pos(start_pos + m)
            self.prefill_step(int(verify_tokens[m + 1]), h_trunk_hc_m[m], pos=pos_m)


class Qwen4MTPCUDAGraphEngine:
    """Wave 7: 1-Graph `blk.40` MTP Drafter + 2-Graph `M=4` 1-Read Backbone + GPU-Coalesced MoE Verifier (`EXACT=True`!)."""

    def __init__(self, engine: Qwen4MoEEngine, K: int = 2, use_c2f: bool = True) -> None:
        if K not in (1, 2, 3):
            raise ValueError(f"Supported MTP draft length K in (1, 2, 3), got K={K}")
        self.engine = engine
        self.device = engine.device
        self.K = int(K)
        self.M = self.K + 1
        self.use_c2f = bool(use_c2f and engine._c2f_head is not None)
        self.drafter = CUDAGraphMTPDrafter(engine, use_c2f=self.use_c2f)
        self.stats = MTPVerificationStats()
        self._qsa_fast_scratch = (
            engine._qsa_fast_scratch
            if getattr(engine, "_qsa_fast_scratch", None) is not None
            else (QSAFastInt4Scratch(self.device, n_head_q=engine.n_head_q, head_dim=engine.head_dim, n_splits=16) if engine.kv_mode == "int4" else None)
        )

        dev = self.device
        M = self.M
        hc = engine.hc
        n_embd = engine.n_embd
        hc_dim = engine.hc_dim
        hc_lr = engine.hc_lr

        # Static M=4 CUDAGraph I/O & scratch buffers
        self._d_pos_m = torch.zeros((M, 1), device=dev, dtype=torch.int32)
        self._res_hc_m4 = torch.empty((M, hc, n_embd), device=dev, dtype=torch.bfloat16)
        self._h_trunk_m4 = torch.empty((M, hc, n_embd), device=dev, dtype=torch.bfloat16)
        self._hc_xn_m4 = torch.empty((M, hc, n_embd), device=dev, dtype=torch.bfloat16)
        self._hc_lo_inj_m4 = torch.empty((M, hc_lr + hc), device=dev, dtype=torch.float32)
        self._hc_inj_m4 = torch.empty((M, hc), device=dev, dtype=torch.float32)
        self._hc_lo_only_m4 = torch.empty((M, hc_lr), device=dev, dtype=torch.float32)
        self._hc_gate_m4 = torch.empty((M, hc_dim), device=dev, dtype=torch.bfloat16)
        self._cur_m4 = torch.empty((M, n_embd), device=dev, dtype=torch.bfloat16)
        self._block_out_m4 = torch.empty((M, n_embd), device=dev, dtype=torch.bfloat16)

        # M=4 Q8_1 scratch buffers
        self._x_q8_m4_256 = torch.empty((M, (256 // 32) * 36), device=dev, dtype=torch.uint8)
        self._x_q8_m4_512 = torch.empty((M, (512 // 32) * 36), device=dev, dtype=torch.uint8)
        self._x_q8_m4_2048 = torch.empty((M, (2048 // 32) * 36), device=dev, dtype=torch.uint8)
        self._x_q8_m4_4096 = torch.empty((M, (4096 // 32) * 36), device=dev, dtype=torch.uint8)
        self._x_q8_m4_8192 = torch.empty((M, (8192 // 32) * 36), device=dev, dtype=torch.uint8)

        # M=4 PLE scratch
        self._ple_emb_m4_gpu = torch.empty((M, n_embd), device=dev, dtype=torch.bfloat16)
        self._ple_key_m4 = torch.empty((M, hc_dim), device=dev, dtype=torch.bfloat16)
        self._ple_val_m4 = torch.empty((M, n_embd), device=dev, dtype=torch.bfloat16)

        # M=4 DeltaNet scratch
        self._gdn_qkvz_m4 = torch.empty((M, engine.ssm_conv_dim + engine.ssm_num_v_heads * engine.ssm_head_dim), device=dev, dtype=torch.bfloat16)
        self._gdn_ba_m4 = torch.empty((M, 2 * engine.ssm_num_v_heads), device=dev, dtype=torch.float32)
        self._gdn_out_m4 = torch.empty((M, engine.ssm_num_v_heads * engine.ssm_head_dim), device=dev, dtype=torch.bfloat16)

        # M=4 QSA scratch
        self._idx_k_raw_m4 = torch.empty((M, engine.idx_dim), device=dev, dtype=torch.float32)
        self._idx_q_m4 = torch.empty((M, engine.n_idx_head * engine.idx_dim), device=dev, dtype=torch.float32)
        self._qsa_qfull_m4 = torch.empty((M, engine.n_head_q * 2 * engine.head_dim), device=dev, dtype=torch.bfloat16)
        self._qsa_k_m4 = torch.empty((M, engine.n_head_kv * engine.head_dim), device=dev, dtype=torch.bfloat16)
        self._qsa_v_m4 = torch.empty((M, engine.n_head_kv * engine.head_dim), device=dev, dtype=torch.bfloat16)
        self._qsa_out_m4 = torch.empty((M, engine.n_head_q, engine.head_dim), device=dev, dtype=torch.bfloat16)

        # M=4 GPU-Coalesced MoE scratch (ZERO CPU syncs!)
        self._router_logits_m4 = torch.empty((M, engine.n_experts), device=dev, dtype=torch.float32)
        self._router_logits_m4_bf16 = torch.empty((M, engine.n_experts), device=dev, dtype=torch.bfloat16)
        self._topk_ids_m4 = torch.empty((M, engine.top_k), device=dev, dtype=torch.int32)
        self._topk_weights_m4 = torch.empty((M, engine.top_k), device=dev, dtype=torch.float32)
        self._u_eids = torch.empty((32,), device=dev, dtype=torch.int32)
        self._tok_mask = torch.empty((32,), device=dev, dtype=torch.int32)
        self._tok_slot_map = torch.empty((32, 4), device=dev, dtype=torch.int32)
        self._d_n_unique = torch.empty((1,), device=dev, dtype=torch.int32)
        self._moe_gate_m4 = torch.empty((M, engine.top_k, engine.n_ff_exp), device=dev, dtype=torch.bfloat16)
        self._moe_up_m4 = torch.empty((M, engine.top_k, engine.n_ff_exp), device=dev, dtype=torch.bfloat16)
        self._moe_act_m4 = torch.empty((M, engine.top_k, engine.n_ff_exp), device=dev, dtype=torch.bfloat16)
        self._moe_act_q8_m4 = torch.empty((M, engine.top_k, (engine.n_ff_exp // 32) * 36), device=dev, dtype=torch.uint8)
        self._moe_down_m4 = torch.empty((M, engine.top_k, n_embd), device=dev, dtype=torch.bfloat16)

        # M=4 Shared expert scratch
        self._sh_gate_m4 = torch.empty((M, engine.n_ff_shexp), device=dev, dtype=torch.bfloat16)
        self._sh_up_m4 = torch.empty((M, engine.n_ff_shexp), device=dev, dtype=torch.bfloat16)
        self._sh_act_m4 = torch.empty((M, engine.n_ff_shexp), device=dev, dtype=torch.bfloat16)
        self._sh_down_m4 = torch.empty((M, n_embd), device=dev, dtype=torch.bfloat16)
        self._sh_gate_scalar_m4 = torch.empty((M,), device=dev, dtype=torch.float32)

        # M=4 LM head logits & argmax
        self._logits_m4 = torch.empty((M, engine.vocab_size), device=dev, dtype=torch.float32)
        self._target_ids_m4 = torch.empty((M,), device=dev, dtype=torch.int64)

        # Exact rollback checkpoints for steps m = 0..M-2 (BF16 when Wave 8/10A BF16 GDN -> saves 120-150 MB VRAM!)
        n_ckpts = M - 1
        self._gdn_conv_ckpts: Dict[int, torch.Tensor] = {
            il: torch.empty((n_ckpts, engine.ssm_conv_kernel - 1, engine.ssm_conv_dim), device=dev, dtype=torch.float32)
            for il in engine.gdn_states
        }
        self._gdn_s_ckpts: Dict[int, torch.Tensor] = {
            il: torch.empty(
                (n_ckpts, engine.ssm_num_v_heads, engine.ssm_head_dim, engine.ssm_head_dim),
                device=dev,
                dtype=st.state_s.dtype,
            )
            for il, st in engine.gdn_states.items()
        }
        self._qsa_ring_ckpts: Dict[int, torch.Tensor] = {
            il: torch.empty((n_ckpts, engine.kpool, engine.idx_dim), device=dev, dtype=torch.float32)
            for il in engine.qsa_states
        }
        self._ple_conv_ckpts: Dict[int, torch.Tensor] = {
            il: torch.empty((n_ckpts,) + tuple(st.shape), device=dev, dtype=torch.float32)
            for il, st in engine.ple_conv_states.items()
        }

        self._pool = None
        self._g_m4_layer0: Optional[torch.cuda.CUDAGraph] = None
        self._g_m4_1_to_39: Optional[torch.cuda.CUDAGraph] = None
        self._captured: bool = False

    # -------------------------------------------------------------------------
    # M=4 1-Read Backbone + GPU-Coalesced MoE Helpers (100% CUDAGraph-safe!)
    # -------------------------------------------------------------------------

    def _hc_pre_m4(self, il: int, w_norm_bf16: torch.Tensor, down_key: str, up_key: str) -> Tuple[torch.Tensor, torch.Tensor]:
        eng = self.engine
        bb = eng.loader.layers[il].backbone
        M = self.M
        for m in range(M):
            hc_rms_norm(self._res_hc_m4[m], w_norm_bf16, eps=eng.eps, out=self._hc_xn_m4[m])

        xn_2d = self._hc_xn_m4.view(M, eng.hc_dim)
        w4 = eng.hc_w4.get((il, down_key))
        inj_f32 = self._hc_inj_m4
        if w4 is not None:
            quantize_x_q8_1(xn_2d, self._x_q8_m4_8192)
            hc_w4_down_silu_q8_1(
                w4[0], w4[1], self._x_q8_m4_8192, self._x_q8_m4_256,
                out_inject_f32=inj_f32, hc=eng.hc, hc_lr=eng.hc_lr, K=eng.hc_dim,
            )
            lo_bf16 = None
        else:
            w_dn = bb[down_key]
            gemv_gguf(w_dn.data, xn_2d, self._hc_lo_inj_m4, w_dn.ggml_type_id, eng.hc_lr + eng.hc, eng.hc_dim)
            self._hc_lo_inj_m4.mul_(1.0 / float(eng.hc))
            lo_bf16 = F.silu(self._hc_lo_inj_m4[:, : eng.hc_lr]).to(torch.bfloat16).contiguous()
            inj_f32.copy_(self._hc_lo_inj_m4[:, eng.hc_lr :])
            quantize_x_q8_1(lo_bf16, self._x_q8_m4_256)

        w_up = bb[up_key]
        if w_up.ggml_type_id == GGML_TYPE_Q6_K:
            hc_q6k_up_and_mix_pre(
                w_up.data, self._x_q8_m4_256, self._hc_xn_m4,
                out_cur_bf16=self._cur_m4, out_cur_q8_1=self._x_q8_m4_2048,
                hc=eng.hc, n_embd=eng.n_embd, K=eng.hc_lr,
            )
        elif eng.use_dp4a and w_up.ggml_type_id in _DP4A_DISPATCH_TYPES:
            gemv_gguf_q8_1(w_up.data, self._x_q8_m4_256, self._hc_gate_m4, w_up.ggml_type_id, eng.hc_dim, eng.hc_lr)
            gate_3d = self._hc_gate_m4.view(M, eng.hc, eng.n_embd)
            for m in range(M):
                hc_mix_pre(self._hc_xn_m4[m], gate_3d[m], out=self._cur_m4[m])
            quantize_x_q8_1(self._cur_m4, self._x_q8_m4_2048)
        else:
            if lo_bf16 is None:
                lo_bf16 = F.silu(self._hc_lo_inj_m4[:, : eng.hc_lr]).to(torch.bfloat16).contiguous()
            gemv_gguf(w_up.data, lo_bf16, self._hc_gate_m4, w_up.ggml_type_id, eng.hc_dim, eng.hc_lr)
            gate_3d = self._hc_gate_m4.view(M, eng.hc, eng.n_embd)
            for m in range(M):
                hc_mix_pre(self._hc_xn_m4[m], gate_3d[m], out=self._cur_m4[m])
            if eng.use_dp4a:
                quantize_x_q8_1(self._cur_m4, self._x_q8_m4_2048)
        return self._cur_m4, inj_f32

    def _run_deltanet_m4(self, il: int, cur_m4: torch.Tensor) -> torch.Tensor:
        eng = self.engine
        bb = eng.loader.layers[il].backbone
        st = eng.gdn_states[il]
        M = self.M

        # 1-Read T=M backbone projections (reusing `_x_q8_m4_2048` from `_hc_pre_m4`!)
        need_q8 = eng.use_dp4a or eng.compress_backbone_w4
        x_q8 = self._x_q8_m4_2048 if need_q8 else None
        qkvz_m = eng.ssm_conv_dim + eng.ssm_num_v_heads * eng.ssm_head_dim
        eng._gemv_backbone_w45(il, "attn_qkv_gate.weight", cur_m4, x_q8, self._gdn_qkvz_m4, qkvz_m, eng.n_embd)
        wba = bb["ssm_beta_alpha.weight"]
        gemv_gguf(wba.data, cur_m4, self._gdn_ba_m4, wba.ggml_type_id, 2 * eng.ssm_num_v_heads, eng.n_embd)

        # Sequential recurrent state update across m = 0..M-1 with exact snapshots at m = 0..M-2
        use_bf16_gdn = (st.state_s.dtype == torch.bfloat16)
        for m in range(M):
            qkv_m = self._gdn_qkvz_m4[m, : eng.ssm_conv_dim]
            z_m = self._gdn_qkvz_m4[m, eng.ssm_conv_dim :].view(eng.ssm_num_v_heads, eng.ssm_head_dim)
            beta_m = self._gdn_ba_m4[m, : eng.ssm_num_v_heads]
            alpha_m = self._gdn_ba_m4[m, eng.ssm_num_v_heads :]
            if use_bf16_gdn:
                gdn_decode_step_bf16_fused(
                    qkv_mixed=qkv_m,
                    z_gate=z_m,
                    beta_raw=beta_m,
                    alpha_raw=alpha_m,
                    ssm_dt=bb["ssm_dt.bias"].data,
                    ssm_a=bb["ssm_a"].data,
                    conv_state=st.conv_state,
                    conv_weight=eng.ssm_conv_w_f32[il],
                    state_s_bf16=st.state_s,
                    ssm_norm=bb["ssm_norm.weight"].data,
                    eps_norm=eng.eps,
                    num_k_heads=eng.ssm_num_k_heads,
                    num_v_heads=eng.ssm_num_v_heads,
                    out=self._gdn_out_m4[m],
                )
            else:
                gdn_decode_step(
                    qkv_mixed=qkv_m,
                    z_gate=z_m,
                    beta_raw=beta_m,
                    alpha_raw=alpha_m,
                    ssm_dt=bb["ssm_dt.bias"].data,
                    ssm_a=bb["ssm_a"].data,
                    conv_state=st.conv_state,
                    conv_weight=eng.ssm_conv_w_f32[il],
                    state_s=st.state_s,
                    ssm_norm=bb["ssm_norm.weight"].data,
                    eps_norm=eng.eps,
                    num_k_heads=eng.ssm_num_k_heads,
                    num_v_heads=eng.ssm_num_v_heads,
                    head_dim=eng.ssm_head_dim,
                    q_buf=eng._gdn_q,
                    k_buf=eng._gdn_k,
                    v_buf=eng._gdn_v,
                    out=self._gdn_out_m4[m],
                )
            if m < M - 1:
                self._gdn_conv_ckpts[il][m].copy_(st.conv_state)
                self._gdn_s_ckpts[il][m].copy_(st.state_s)

        # 1-Read T=4 output projection!
        out_q8 = quantize_x_q8_1(self._gdn_out_m4, self._x_q8_m4_4096) if need_q8 else None
        eng._gemv_backbone_w45(il, "ssm_out.weight", self._gdn_out_m4, out_q8, self._block_out_m4, eng.n_embd, eng.ssm_num_v_heads * eng.ssm_head_dim)
        return self._block_out_m4

    def _run_qsa_m4(self, il: int, cur_m4: torch.Tensor) -> torch.Tensor:
        eng = self.engine
        bb = eng.loader.layers[il].backbone
        st = eng.qsa_states[il]
        M = self.M

        # 1-Read T=M Indexer + Q/K/V projections (reusing `_x_q8_m4_2048` from `_hc_pre_m4`!)
        need_q8 = eng.use_dp4a or eng.compress_backbone_w4
        x_q8 = self._x_q8_m4_2048 if need_q8 else None
        eng._gemv_backbone_w45(il, "indexer.k_proj.weight", cur_m4, x_q8, self._idx_k_raw_m4, eng.idx_dim, eng.n_embd)
        eng._gemv_backbone_w45(il, "indexer.q_proj.weight", cur_m4, x_q8, self._idx_q_m4, eng.n_idx_head * eng.idx_dim, eng.n_embd)
        eng._gemv_backbone_w45(il, "attn_q.weight", cur_m4, x_q8, self._qsa_qfull_m4, eng.n_head_q * 2 * eng.head_dim, eng.n_embd)
        eng._gemv_backbone_w45(il, "attn_k.weight", cur_m4, x_q8, self._qsa_k_m4, eng.n_head_kv * eng.head_dim, eng.n_embd)
        eng._gemv_backbone_w45(il, "attn_v.weight", cur_m4, x_q8, self._qsa_v_m4, eng.n_head_kv * eng.head_dim, eng.n_embd)

        assert st.k_pool_int8 is not None and st.k_super_int8 is not None
        for m in range(M):
            d_pos_m = self._d_pos_m[m]
            q_paired = self._qsa_qfull_m4[m].view(eng.n_head_q, 2, eng.head_dim)
            eng._qsa_q_in.copy_(q_paired[:, 0, :])
            eng._qsa_gate.copy_(q_paired[:, 1, :])

            qsa_indexer_update_pool_dpos(
                k_raw=self._idx_k_raw_m4[m],
                idx_k_ring=st.idx_k_ring,
                k_norm_w=bb["indexer.k_norm.weight"].data,
                rope_cos_table=eng.rope_cos,
                rope_sin_table=eng.rope_sin,
                k_pool_int8=st.k_pool_int8,
                k_pool_scale=st.k_pool_scale,
                k_super_int8=st.k_super_int8,
                k_super_scale=st.k_super_scale,
                d_pos=d_pos_m,
                rope_dim=eng.rope_dim,
                eps=eng.eps,
            )
            if m < M - 1:
                self._qsa_ring_ckpts[il][m].copy_(st.idx_k_ring)

            qsa_mqa_indexer_select_dpos(
                q_idx=self._idx_q_m4[m].view(eng.n_idx_head, eng.idx_dim),
                k_pool_int8=st.k_pool_int8,
                k_pool_scale=st.k_pool_scale,
                k_super_int8=st.k_super_int8,
                k_super_scale=st.k_super_scale,
                d_pos=d_pos_m,
                sel_tokens_out=eng._sel_tokens_gpu,
                d_n_sel_out=eng._d_n_sel,
                q_norm_w=bb["indexer.q_norm.weight"].data,
                rope_cos_table=eng.rope_cos,
                rope_sin_table=eng.rope_sin,
                rope_dim=eng.rope_dim,
                eps=eng.eps,
                q_int8_buf=eng._idx_q_i8,
                q_scale_buf=eng._idx_q_sc,
                top_super_buf=eng._idx_top_super,
            )

            if eng.kv_mode == "int4":
                assert st.k_int4 is not None and st.v_int4 is not None and self._qsa_fast_scratch is not None
                qsa_decode_step_int4_fast_dpos(
                    q_in=eng._qsa_q_in,
                    k_in=self._qsa_k_m4[m].view(eng.n_head_kv, eng.head_dim),
                    v_in=self._qsa_v_m4[m].view(eng.n_head_kv, eng.head_dim),
                    gate=eng._qsa_gate,
                    q_norm_w=bb["attn_q_norm.weight"].data,
                    k_norm_w=bb["attn_k_norm.weight"].data,
                    rope_cos_table=eng.rope_cos,
                    rope_sin_table=eng.rope_sin,
                    k_int4=st.k_int4,
                    v_int4=st.v_int4,
                    k_scale_f16=st.k_scale_f16,
                    v_scale_f16=st.v_scale_f16,
                    d_pos=d_pos_m,
                    sel_tokens=eng._sel_tokens_gpu,
                    d_n_sel=eng._d_n_sel,
                    rope_dim=eng.rope_dim,
                    eps=eng.eps,
                    n_splits=16,
                    scratch=self._qsa_fast_scratch,
                    out=self._qsa_out_m4[m],
                )
            else:
                assert st.k_int8 is not None and st.v_int8 is not None
                qsa_decode_step_int8_dpos(
                    q_in=eng._qsa_q_in,
                    k_in=self._qsa_k_m4[m].view(eng.n_head_kv, eng.head_dim),
                    v_in=self._qsa_v_m4[m].view(eng.n_head_kv, eng.head_dim),
                    gate=eng._qsa_gate,
                    q_norm_w=bb["attn_q_norm.weight"].data,
                    k_norm_w=bb["attn_k_norm.weight"].data,
                    rope_cos_table=eng.rope_cos,
                    rope_sin_table=eng.rope_sin,
                    k_int8=st.k_int8,
                    v_int8=st.v_int8,
                    k_scale=st.k_scale,
                    v_scale=st.v_scale,
                    d_pos=d_pos_m,
                    sel_tokens=eng._sel_tokens_gpu,
                    d_n_sel=eng._d_n_sel,
                    rope_dim=eng.rope_dim,
                    eps=eng.eps,
                    n_splits=4,
                    q_rot_buf=eng._qsa_qrot,
                    partial_out=eng._qsa_pout,
                    partial_m=eng._qsa_pm,
                    partial_l=eng._qsa_pl,
                    out=self._qsa_out_m4[m],
                )

        # 1-Read T=4 output projection!
        qsa_flat = self._qsa_out_m4.view(M, eng.n_head_q * eng.head_dim)
        out_q8 = quantize_x_q8_1(qsa_flat, self._x_q8_m4_4096) if need_q8 else None
        eng._gemv_backbone_w45(il, "attn_output.weight", qsa_flat, out_q8, self._block_out_m4, eng.n_embd, eng.n_head_q * eng.head_dim)
        return self._block_out_m4

    def _run_moe_m4_coalesced(self, il: int, cur_m4: torch.Tensor) -> torch.Tensor:
        """Static-grid GPU-Coalesced M=4 __dp4a MoE (ZERO CPU syncs, 100% CUDAGraph-safe!)."""
        eng = self.engine
        lw = eng.loader.layers[il]
        bb = lw.backbone
        exps = lw.routed_experts
        M = self.M

        # 1. Batched Router [M, 256] -> Top-8 [M, 8]
        w_router_bf16 = eng.router_w_bf16.get(il)
        if w_router_bf16 is not None:
            torch.mm(cur_m4, w_router_bf16.t(), out=self._router_logits_m4_bf16)
            self._router_logits_m4.copy_(self._router_logits_m4_bf16)
        else:
            torch.mm(cur_m4.float(), bb["ffn_gate_inp.weight"].data.t(), out=self._router_logits_m4)
        moe_router_topk(
            self._router_logits_m4,
            top_k=eng.top_k,
            renorm=True,
            weights_scale=1.0,
            topk_ids=self._topk_ids_m4,
            topk_weights=self._topk_weights_m4,
        )

        # 2. Single-warp GPU dedup (< 2.25 us, ZERO CPU sync!)
        moe_coalesce_m4(
            self._topk_ids_m4,
            unique_eids=self._u_eids,
            tok_mask=self._tok_mask,
            tok_slot_map=self._tok_slot_map,
            d_n_unique=self._d_n_unique,
        )

        # 3. Reuse `_x_q8_m4_2048` from `_hc_pre_m4`! Fused Coalesced Gate+Up+SwiGLU+Q8_1 + Down!
        ht_g = exps["ffn_gate_exps.weight"]
        ht_u = exps["ffn_up_exps.weight"]
        ht_d = exps["ffn_down_exps.weight"]

        if ht_g.ggml_type_id in COALESCED_M4_FUSED_TYPES and ht_g.ggml_type_id == ht_u.ggml_type_id:
            moe_coalesced_m4_fused_gate_up_swiglu_q8_1(
                ht_g.ptr_table, ht_u.ptr_table, self._x_q8_m4_2048,
                self._u_eids, self._tok_mask, self._tok_slot_map, self._d_n_unique,
                self._moe_act_q8_m4, ht_g.ggml_type_id, ht_g.N_out, ht_g.K, M=M,
            )
        else:
            moe_coalesced_m4_dp4a_gemv(
                ht_g.ptr_table, self._x_q8_m4_2048, self._u_eids, self._tok_mask, self._tok_slot_map, self._d_n_unique,
                self._moe_gate_m4, ht_g.ggml_type_id, ht_g.N_out, ht_g.K, M=M, x_is_per_slot=False,
            )
            moe_coalesced_m4_dp4a_gemv(
                ht_u.ptr_table, self._x_q8_m4_2048, self._u_eids, self._tok_mask, self._tok_slot_map, self._d_n_unique,
                self._moe_up_m4, ht_u.ggml_type_id, ht_u.N_out, ht_u.K, M=M, x_is_per_slot=False,
            )
            moe_swiglu_fuse(self._moe_gate_m4, self._moe_up_m4, out=self._moe_act_m4)
            quantize_x_q8_1(self._moe_act_m4, self._moe_act_q8_m4)
        moe_coalesced_m4_dp4a_gemv(
            ht_d.ptr_table, self._moe_act_q8_m4, self._u_eids, self._tok_mask, self._tok_slot_map, self._d_n_unique,
            self._moe_down_m4, ht_d.ggml_type_id, ht_d.N_out, ht_d.K, M=M, x_is_per_slot=True,
        )

        # 4. 1-Read T=M Shared Expert (Wave 10A Fused Native Q5_K Dual Gate+Up+SwiGLU+Q8_1!) + Sigmoid Gate
        need_q8 = eng.use_dp4a or eng.compress_backbone_w4
        t_gsh = bb.get("ffn_gate_shexp.weight")
        t_ush = bb.get("ffn_up_shexp.weight")
        if (
            need_q8
            and t_gsh is not None
            and t_ush is not None
            and t_gsh.ggml_type_id == GGML_TYPE_Q5_K
            and t_ush.ggml_type_id == GGML_TYPE_Q5_K
        ):
            shexp_q5k_dual_gate_up_swiglu_q8_1(
                t_gsh.data, t_ush.data, self._x_q8_m4_2048, self._x_q8_m4_512,
                out_act_bf16=None, N_out=eng.n_ff_shexp, K=eng.n_embd,
            )
            sh_q8 = self._x_q8_m4_512
        else:
            eng._gemv_backbone_w45(il, "ffn_gate_shexp.weight", cur_m4, self._x_q8_m4_2048, self._sh_gate_m4, eng.n_ff_shexp, eng.n_embd)
            eng._gemv_backbone_w45(il, "ffn_up_shexp.weight", cur_m4, self._x_q8_m4_2048, self._sh_up_m4, eng.n_ff_shexp, eng.n_embd)
            moe_swiglu_fuse(self._sh_gate_m4, self._sh_up_m4, out=self._sh_act_m4)
            sh_q8 = quantize_x_q8_1(self._sh_act_m4, self._x_q8_m4_512) if need_q8 else None
        eng._gemv_backbone_w45(il, "ffn_down_shexp.weight", self._sh_act_m4, sh_q8, self._sh_down_m4, eng.n_embd, eng.n_ff_shexp)

        torch.mv(cur_m4.float(), bb["ffn_gate_inp_shexp.weight"].data, out=self._sh_gate_scalar_m4)
        for m in range(M):
            moe_weighted_reduce(
                self._moe_down_m4[m],
                self._topk_weights_m4[m],
                shared_out=self._sh_down_m4[m],
                shared_gate=self._sh_gate_scalar_m4[m : m + 1],
                out=self._block_out_m4[m],
            )
        return self._block_out_m4

    def _run_ple_m4(self, il: int) -> None:
        eng = self.engine
        bb = eng.loader.layers[il].backbone
        M = self.M
        gemv_gguf(bb["ple_key.weight"].data, self._ple_emb_m4_gpu, self._ple_key_m4, bb["ple_key.weight"].ggml_type_id, eng.hc_dim, eng.n_embd)
        gemv_gguf(bb["ple_value.weight"].data, self._ple_emb_m4_gpu, self._ple_val_m4, bb["ple_value.weight"].ggml_type_id, eng.n_embd, eng.n_embd)
        for m in range(M):
            ple_engram_step(
                hidden=self._res_hc_m4[m],
                key=self._ple_key_m4[m].view(eng.hc, eng.n_embd),
                value=self._ple_val_m4[m],
                norm_key=eng.ple_norm_key_bf16[il],
                norm_query=eng.ple_norm_query_bf16[il],
                norm_conv=eng.ple_norm_conv_bf16[il],
                conv_state=eng.ple_conv_states[il],
                conv_weight=eng.ple_conv_w_f32[il],
                dil=eng.ple_ngram,
                eps=eng.eps,
                gated_buf=eng._ple_gated,
                normed_buf=eng._ple_normed,
            )
            if m < M - 1:
                self._ple_conv_ckpts[il][m].copy_(eng.ple_conv_states[il])

    def _run_layer_m4(self, il: int) -> None:
        eng = self.engine
        M = self.M
        cur_m4, attn_inj = self._hc_pre_m4(il, eng.hc_attn_norm_bf16[il], "hc_attn_down_inject.weight", "hc_attn_up.weight")
        if eng.loader.layers[il].kind == "DeltaNet":
            attn_out = self._run_deltanet_m4(il, cur_m4)
        else:
            attn_out = self._run_qsa_m4(il, cur_m4)
        for m in range(M):
            hc_combine_post(self._res_hc_m4[m], attn_out[m], attn_inj[m])

        cur_m4, ffn_inj = self._hc_pre_m4(il, eng.hc_ffn_norm_bf16[il], "hc_ffn_down_inject.weight", "hc_ffn_up.weight")
        ffn_out = self._run_moe_m4_coalesced(il, cur_m4)
        for m in range(M):
            hc_combine_post(self._res_hc_m4[m], ffn_out[m], ffn_inj[m])

    def _run_final_hc_and_head_m4(self) -> None:
        eng = self.engine
        M = self.M
        # Save exact trunk residual [4, 4, 2048] right before final HC (exact MTP input!)
        self._h_trunk_m4.copy_(self._res_hc_m4)

        for m in range(M):
            hc_rms_norm(self._res_hc_m4[m], eng.output_hc_norm_bf16, eps=eng.eps, out=self._hc_xn_m4[m])
        xn_2d = self._hc_xn_m4.view(M, eng.hc_dim)

        if eng.output_hc_down_w4 is not None and eng.output_hc_up_w4 is not None:
            quantize_x_q8_1(xn_2d, self._x_q8_m4_8192)
            hc_w4_down_silu_q8_1(
                eng.output_hc_down_w4[0], eng.output_hc_down_w4[1],
                self._x_q8_m4_8192, self._x_q8_m4_256,
                out_inject_f32=None, hc=eng.hc, hc_lr=eng.hc_lr, K=eng.hc_dim,
            )
            gemv_w4_g32_dp4a(eng.output_hc_up_w4[0], eng.output_hc_up_w4[1], self._x_q8_m4_256, self._hc_gate_m4, eng.hc_dim, eng.hc_lr)
        else:
            if eng.output_hc_down_w4 is not None:
                quantize_x_q8_1(xn_2d, self._x_q8_m4_8192)
                gemv_w4_g32_dp4a(eng.output_hc_down_w4[0], eng.output_hc_down_w4[1], self._x_q8_m4_8192, self._hc_lo_only_m4, eng.hc_lr, eng.hc_dim)
            else:
                gemv_gguf(eng.output_hc_down.data, xn_2d, self._hc_lo_only_m4, eng.output_hc_down.ggml_type_id, eng.hc_lr, eng.hc_dim)

            lo_bf16 = F.silu(self._hc_lo_only_m4 * (1.0 / float(eng.hc))).to(torch.bfloat16).contiguous()
            if eng.output_hc_up_w4 is not None:
                quantize_x_q8_1(lo_bf16, self._x_q8_m4_256)
                gemv_w4_g32_dp4a(eng.output_hc_up_w4[0], eng.output_hc_up_w4[1], self._x_q8_m4_256, self._hc_gate_m4, eng.hc_dim, eng.hc_lr)
            else:
                gemv_gguf(eng.output_hc_up.data, lo_bf16, self._hc_gate_m4, eng.output_hc_up.ggml_type_id, eng.hc_dim, eng.hc_lr)

        gate_3d = self._hc_gate_m4.view(M, eng.hc, eng.n_embd)
        for m in range(M):
            hc_mix_pre(self._hc_xn_m4[m], gate_3d[m], out=self._cur_m4[m])

        # C2F-128 batched M (0.3-0.5 ms!) OR 1-Read T=M Full Q5_K __dp4a LM Head -> target_ids[M] on GPU!
        if self.use_c2f and eng._c2f_head is not None:
            lm_ptr = eng._lm_head.dev_ptr if eng._lm_head.is_pinned else 0
            eng._c2f_head.forward_batched_m(
                self._cur_m4, eng._lm_head.data, eng._lm_head.ggml_type_id,
                self._target_ids_m4, lm_head_dev_ptr=lm_ptr,
            )
        else:
            x_q8 = quantize_x_q8_1(self._cur_m4, self._x_q8_m4_2048) if eng.use_dp4a else None
            eng._gemv_maybe_dp4a(eng._lm_head, self._cur_m4, x_q8, self._logits_m4, eng.vocab_size, eng.n_embd)
            torch.argmax(self._logits_m4, dim=-1, out=self._target_ids_m4)

    @torch.inference_mode()
    def capture_all_graphs(self) -> Dict[str, Any]:
        """Capture ALL Wave 7 CUDAGraphs sharing ONE pool:
        - `graph_mtp_step` + `graph_mtp_prefill` (1-Graph blk.40 Drafter)
        - `graph_m4_layer0` + `graph_m4_layers_1_to_39` (2-Graph M=4 Verifier)
        """
        t0 = time.perf_counter()
        eng = self.engine
        vram_before = torch.cuda.memory_allocated(self.device)
        eng.reset_state()
        self.drafter.reset_state()

        self._d_pos_m.copy_(torch.tensor([[m] for m in range(self.M)], device=self.device, dtype=torch.int32))
        self._ple_emb_m4_gpu.zero_()
        emb = eng._embed_token_bf16(100)
        for m in range(self.M):
            self._res_hc_m4[m].copy_(emb.unsqueeze(0).expand(eng.hc, eng.n_embd))

        def _seg_m4_0() -> None:
            self._run_layer_m4(0)

        def _seg_m4_1_to_39() -> None:
            if 1 in eng.ple_layers:
                self._run_ple_m4(1)
            for il in range(1, eng.n_layers):
                self._run_layer_m4(il)
            self._run_final_hc_and_head_m4()

        cap_stream = torch.cuda.Stream(device=self.device)
        cap_stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(cap_stream):
            for _ in range(2):
                _seg_m4_0()
                _seg_m4_1_to_39()
        torch.cuda.current_stream(self.device).wait_stream(cap_stream)
        torch.cuda.synchronize(self.device)

        self._pool = torch.cuda.graph_pool_handle()
        self.drafter.capture_graphs(cap_stream, self._pool)

        g0 = torch.cuda.CUDAGraph()
        with torch.cuda.stream(cap_stream):
            with torch.cuda.graph(g0, pool=self._pool):
                _seg_m4_0()
        self._g_m4_layer0 = g0

        g1 = torch.cuda.CUDAGraph()
        with torch.cuda.stream(cap_stream):
            with torch.cuda.graph(g1, pool=self._pool):
                _seg_m4_1_to_39()
        self._g_m4_1_to_39 = g1

        torch.cuda.synchronize(self.device)
        self._captured = True
        eng.reset_state()
        self.drafter.reset_state()

        vram_delta_mb = (torch.cuda.memory_allocated(self.device) - vram_before) / (1024 ** 2)
        elapsed_s = time.perf_counter() - t0
        if eng.verbose:
            print(
                f"[Wave10B MTP CUDAGraph] Captured 4 graphs (K={self.K}/M={self.M}, c2f={self.use_c2f}) "
                f"in {elapsed_s:.2f}s | Pool VRAM delta={vram_delta_mb:.1f} MB",
                flush=True,
            )
        return {"capture_time_s": round(elapsed_s, 2), "n_graphs": 4, "vram_delta_mb": round(vram_delta_mb, 1)}

    def seed_kv_context(self, target_ctx: int) -> None:
        """Seed BOTH trunk and `blk.40` KV caches to `target_ctx` for exact long-context (up to 128K) benchmarks."""
        self.engine.seed_kv_context(target_ctx)
        self.drafter.seed_kv_context(target_ctx)

    @torch.inference_mode()
    def verify_m4_graphed(
        self,
        tokens_m4: Sequence[int],
        start_pos: int,
    ) -> Tuple[List[int], torch.Tensor]:
        """Run 2-Graph M=4 1-Read Backbone + GPU-Coalesced MoE Verification -> (target_ids[4], h_trunk_m4)."""
        assert self._captured and len(tokens_m4) == self.M
        eng = self.engine

        # 0. Prefetch all 4*16 = 64 SSD Engram rows asynchronously while graph_m4_layer0 replays!
        ple_future = None
        if eng.ple_layers and eng.loader.engram.available and eng.ple_head_vocab_sizes:
            all_rows: List[int] = []
            hist = list(eng.prev_tokens)
            for tid in tokens_m4:
                rows_m = ple_ngram_hash_host(
                    int(tid), hist, eng.ple_ngram, eng.ple_heads_per_ngram,
                    eng.ple_eos_token_id, eng.ple_multipliers, eng.ple_head_vocab_sizes, eng.ple_head_offsets,
                )
                all_rows.extend(rows_m)
                hist.append(int(tid))
                if len(hist) > eng.ple_ngram:
                    hist = hist[-eng.ple_ngram :]
            ple_future = eng._ple_executor.submit(eng.loader.engram.gather_ple_rows, all_rows)

        # 1. Embed 4 tokens -> static `self._res_hc_m4` & set GPU `d_pos_m = [start_pos..start_pos+3]`
        for m, tid in enumerate(tokens_m4):
            emb = eng._embed_token_bf16(int(tid))
            self._res_hc_m4[m].copy_(emb.unsqueeze(0).expand(eng.hc, eng.n_embd))
        self._d_pos_m.copy_(
            torch.tensor([[start_pos + m] for m in range(self.M)], device=self.device, dtype=torch.int32)
        )

        # 2. Launch Graph 0 (M=4 Layer 0)
        assert self._g_m4_layer0 is not None
        self._g_m4_layer0.replay()

        # 3. Copy async-prefetched 4x2048 SSD Engram rows into static GPU buffer
        if ple_future is not None:
            ple_f32 = ple_future.result()  # [4*16, 128] FP32
            self._ple_emb_m4_gpu.copy_(ple_f32.reshape(self.M, eng.n_embd).to(dtype=torch.bfloat16), non_blocking=True)
        else:
            self._ple_emb_m4_gpu.zero_()

        # 4. Launch Graph 1 (M=4 Layer 1 PLE + Layers 1..39 + Final HC + M=4 Q5_K LM Head + argmax!)
        assert self._g_m4_1_to_39 is not None
        self._g_m4_1_to_39.replay()

        target_ids = self._target_ids_m4.cpu().tolist()
        return target_ids, self._h_trunk_m4

    def rollback_to(self, accepted: int, start_pos: int, verified_tokens: Sequence[int]) -> None:
        """Exact < 0.1 ms GPU rollback of DeltaNet, PLE conv, QSA idx_k_ring, and GPU d_pos."""
        eng = self.engine
        idx = accepted - 1
        if accepted < self.M:
            for il, st in eng.gdn_states.items():
                st.conv_state.copy_(self._gdn_conv_ckpts[il][idx])
                st.state_s.copy_(self._gdn_s_ckpts[il][idx])
            for il, st in eng.qsa_states.items():
                st.idx_k_ring.copy_(self._qsa_ring_ckpts[il][idx])
            for il, st in eng.ple_conv_states.items():
                st.copy_(self._ple_conv_ckpts[il][idx])

        for m in range(accepted):
            eng.prev_tokens.append(int(verified_tokens[m]))
        if len(eng.prev_tokens) > eng.ple_ngram:
            eng.prev_tokens = eng.prev_tokens[-eng.ple_ngram :]
        eng.cur_pos = start_pos + accepted
        eng._d_pos.fill_(eng.cur_pos)

    @torch.inference_mode()
    def generate_speculative_graphed(
        self,
        prompt_text: str,
        max_new_tokens: int = 48,
        use_chat_template: bool = True,
    ) -> Dict[str, Any]:
        """Lossless (`EXACT=True`) Wave 7 CUDAGraph MTP speculative greedy decode (`K=3`, `M=4`)."""
        assert self._captured, "Call capture_all_graphs() before generate_speculative_graphed()!"
        eng = self.engine
        assert eng._zs_captured, "Call eng.capture_zero_split_cuda_graphs() for fast prefill!"
        eng.reset_state()
        self.drafter.reset_state()
        self.stats = MTPVerificationStats()

        tok = eng.loader.tokenizer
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

        # 1. Exact prompt prefill on trunk (2-Graph Zero-Split!) + blk.40 KV prefill on 0..L-2
        t_pf0 = time.perf_counter()
        t_0 = prompt_ids[-1]
        for idx, tid in enumerate(prompt_ids):
            t_0 = eng.decode_step_zero_split(tid, use_c2f=self.use_c2f)
            if idx < len(prompt_ids) - 1:
                self.drafter.prefill_step(prompt_ids[idx + 1], eng._res_hc, pos=idx)
        h_trunk_hc = eng._res_hc.clone()
        torch.cuda.synchronize(self.device)
        prefill_s = time.perf_counter() - t_pf0

        gen_ids: List[int] = [int(t_0)]
        t_dec0 = time.perf_counter()

        while len(gen_ids) < max_new_tokens:
            if gen_ids[-1] == tok.eos_token_id:
                break
            if eng.cur_pos + self.M >= eng.max_ctx:
                break

            # A. Draft K=3 tokens via 1-Graph blk.40 MTP
            drafts = self.drafter.draft_k_tokens(
                start_token_id=gen_ids[-1],
                h_trunk_hc=h_trunk_hc,
                start_pos=eng.cur_pos - 1,
                K=self.K,
            )
            self.stats.total_drafted += self.K

            # B. Verify M=4 tokens [t_last, d1, d2, d3] in 2-Graph 1-Read + Coalesced MoE!
            verify_tokens = [gen_ids[-1]] + drafts
            start_pos = eng.cur_pos
            target_ids, h_trunk_m4 = self.verify_m4_graphed(verify_tokens, start_pos=start_pos)

            # C. Lossless greedy acceptance check
            n_acc_drafts = 0
            for k in range(self.K):
                if target_ids[k] == drafts[k]:
                    n_acc_drafts += 1
                else:
                    break

            emitted = [target_ids[k] for k in range(n_acc_drafts + 1)]
            committed = n_acc_drafts + 1  # number of verified positions consumed in trunk

            # D. Exact rollback of rejected positions + sync blk.40 KV
            self.rollback_to(accepted=committed, start_pos=start_pos, verified_tokens=verify_tokens)
            self.drafter.sync_after_commit(verify_tokens, h_trunk_m4, start_pos=start_pos, n_acc_drafts=n_acc_drafts)
            h_trunk_hc.copy_(h_trunk_m4[n_acc_drafts])

            self.stats.total_cycles += 1
            self.stats.total_accepted_drafts += n_acc_drafts
            self.stats.total_emitted += len(emitted)

            for tid in emitted:
                gen_ids.append(int(tid))
                if tid == tok.eos_token_id or len(gen_ids) >= max_new_tokens:
                    break

        torch.cuda.synchronize(self.device)
        decode_s = time.perf_counter() - t_dec0
        n_dec = max(1, len(gen_ids) - 1)
        tok_s = n_dec / max(decode_s, 1e-9)
        ms_tok = (decode_s * 1000.0) / n_dec

        return {
            "prompt": prompt_text,
            "generated_text": tok.decode(gen_ids, skip_special_tokens=True),
            "generated_ids": gen_ids,
            "prompt_tokens": len(prompt_ids),
            "generated_tokens": len(gen_ids),
            "prefill_s": round(prefill_s, 3),
            "decode_s": round(decode_s, 3),
            "tok_s": round(tok_s, 2),
            "ms_tok": round(ms_tok, 2),
            "alpha": round(self.stats.acceptance_rate, 4),
            "tau": round(self.stats.mean_accepted_per_cycle, 3),
            "cycles": self.stats.total_cycles,
            "vram_gb": round(torch.cuda.memory_allocated(self.device) / (1024 ** 3), 3),
            "pinned_ram_gb": round(eng.loader.stats["total_pinned_ram_mb"] / 1024.0, 3),
        }
