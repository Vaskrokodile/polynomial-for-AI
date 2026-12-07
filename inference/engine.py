"""PolyInferEngine: High-Concurrency vLLM-Style Hybrid Serving Engine for LiquidAI/LFM3-1.7B.

Optimized for NVIDIA RTX 3060 (sm_86, 12 GB VRAM) with:
- Exact 24-layer LFM3-1.7B hybrid architecture:
  * 13 gated short-conv (L=7) layers
  * 5 sliding_attention (window=256, rope_theta=10000, full head_dim=128 RoPE) layers
  * 6 full_attention (rope_theta=1e6, partial_rotary_factor=0.5 zero-tail RoPE) layers
  * Sandwich RMSNorm (pre+post operator and pre+post FFN), QK RMSNorm, per-head sigmoid output gate
  * Tied 128k embed_tokens / lm_head
- Load-time weight fusion directly from safetensors:
  * MLP: w1 + w3 -> w13 (15360, 2048)
  * Attention: q_proj + k_proj + v_proj + gate_proj -> qkvg (3088, 2048)
- HybridPagedCacheManager:
  * Paged KV cache (num_blocks, block_size=16, n_kv_heads=4, head_dim=128) BF16
  * Sliding-window block recycling (capped at 17 active blocks per sliding sequence)
  * Compact (max_batch, 2048, 7) BF16 conv state pool
  * Reserved scratch block 0 for safe zero-corruption CUDAGraph batch padding
  * Automatic Hybrid Prefix Caching (shared KV blocks + conv state snapshot)
- 3 Serving Modes:
  * "bf16_megakernel": Exact BF16 weights + fused NVRTC kernels + multi-batch CUDAGraph pool
  * "w4a16_megakernel": W4A16 group-128 packed weights (all 24 layers + lm_head) + INT4 GEMV (B<=8)
                        / fast dequant-GEMM (B>8) + polynomial SwiGLU + CUDAGraph pool
  * "w4a16_speculative": Wraps w4a16_megakernel (or bf16_megakernel) with lossless SpeculativeDecoder
- ContinuousBatchScheduler with dynamic admission, prefix cache reuse, slot compaction, and CUDAGraph decode.
"""

from __future__ import annotations

import gc
import inspect
import json
import math
import os
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("HF_HOME", r"E:\hf_cache")
os.environ.setdefault("HF_HUB_CACHE", r"E:\hf_cache\hub")

import torch
import torch.nn.functional as F
from safetensors import safe_open

# Ensure sibling modules in E:\polynomial-for-AI\inference are importable
_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

try:
    import cuda_runtime as _ext_cuda_rt  # type: ignore
except Exception:
    _ext_cuda_rt = None

try:
    import kernels as _ext_kernels  # type: ignore
except Exception:
    _ext_kernels = None

try:
    import quant_factor as _ext_quant  # type: ignore
except Exception:
    _ext_quant = None


# ---------------------------------------------------------------------------
# LFM3-1.7B Exact Architecture Constants
# ---------------------------------------------------------------------------

LFM3_DEFAULT_LAYER_TYPES: Tuple[str, ...] = (
    "conv",
    "conv",
    "full_attention",
    "conv",
    "sliding_attention",
    "conv",
    "full_attention",
    "conv",
    "sliding_attention",
    "conv",
    "full_attention",
    "conv",
    "sliding_attention",
    "conv",
    "full_attention",
    "conv",
    "sliding_attention",
    "conv",
    "full_attention",
    "conv",
    "sliding_attention",
    "conv",
    "full_attention",
    "conv",
)


@dataclass
class Lfm3ModelConfig:
    vocab_size: int = 128000
    hidden_size: int = 2048
    intermediate_size: int = 7680
    num_hidden_layers: int = 24
    num_attention_heads: int = 16
    num_key_value_heads: int = 4
    head_dim: int = 128
    conv_L_cache: int = 7
    sliding_window: int = 256
    norm_eps: float = 1e-5
    use_sandwich_norm: bool = True
    tie_word_embeddings: bool = True
    bos_token_id: int = 124894
    eos_token_id: int = 124900
    pad_token_id: int = 124893
    full_rope_theta: float = 1_000_000.0
    full_partial_rotary_factor: float = 0.5
    sliding_rope_theta: float = 10_000.0
    sliding_partial_rotary_factor: float = 1.0
    layer_types: Tuple[str, ...] = LFM3_DEFAULT_LAYER_TYPES

    @classmethod
    def from_json(cls, path: str | Path) -> "Lfm3ModelConfig":
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        rp = d.get("rope_parameters", {})
        full_rp = rp.get("full_attention", {})
        slid_rp = rp.get("sliding_attention", {})
        return cls(
            vocab_size=int(d.get("vocab_size", 128000)),
            hidden_size=int(d.get("hidden_size", 2048)),
            intermediate_size=int(d.get("intermediate_size", 7680)),
            num_hidden_layers=int(d.get("num_hidden_layers", 24)),
            num_attention_heads=int(d.get("num_attention_heads", 16)),
            num_key_value_heads=int(d.get("num_key_value_heads", 4)),
            head_dim=int(d.get("head_dim", 128)),
            conv_L_cache=int(d.get("conv_L_cache", 7)),
            sliding_window=int(d.get("sliding_window", 256)),
            norm_eps=float(d.get("norm_eps", 1e-5)),
            use_sandwich_norm=bool(d.get("use_sandwich_norm", True)),
            tie_word_embeddings=bool(d.get("tie_word_embeddings", True)),
            bos_token_id=int(d.get("bos_token_id", 124894)),
            eos_token_id=int(d.get("eos_token_id", 124900)),
            pad_token_id=int(d.get("pad_token_id", 124893)),
            full_rope_theta=float(full_rp.get("rope_theta", 1_000_000.0)),
            full_partial_rotary_factor=float(full_rp.get("partial_rotary_factor", 0.5)),
            sliding_rope_theta=float(slid_rp.get("rope_theta", 10_000.0)),
            sliding_partial_rotary_factor=float(slid_rp.get("partial_rotary_factor", 1.0)),
            layer_types=tuple(d.get("layer_types", LFM3_DEFAULT_LAYER_TYPES)),
        )


# ---------------------------------------------------------------------------
# Reference / Fallback PyTorch Ops & Kernel Dispatchers
# ---------------------------------------------------------------------------

def _pt_rmsnorm_bf16(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    orig_dtype = x.dtype
    xf = x.float()
    inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return weight * (xf * inv_rms).to(orig_dtype)


def _pt_sandwich_norm_residual_bf16(
    op_out: torch.Tensor,
    residual: torch.Tensor,
    post_norm_weight: torch.Tensor,
    eps: float = 1e-5,
) -> torch.Tensor:
    return residual + _pt_rmsnorm_bf16(op_out, post_norm_weight, eps)


def _pt_lfm3_shortconv_decode_bf16(
    bcx: torch.Tensor,
    conv_state: torch.Tensor,
    conv_weight: torch.Tensor,
) -> torch.Tensor:
    """Exact single-token LFM3 ShortConv decode matching modeling_lfm3.py.

    bcx: (B, 3*D) BF16  -> chunks into B_gate, C_gate, x_val
    conv_state: (B, D, 7) BF16 (updated in-place)
    conv_weight: (D, 7) BF16
    """
    b_gate, c_gate, x_val = bcx.chunk(3, dim=-1)
    bx = b_gate * x_val  # (B, D)
    # Shift state left by 1 and insert bx at index -1
    shifted = torch.cat([conv_state[:, :, 1:], bx.unsqueeze(-1)], dim=-1)
    conv_state.copy_(shifted)
    # Depthwise dot product in float32 for exact match with lfm3_conv.py
    conv_out = (shifted.float() * conv_weight.float().unsqueeze(0)).sum(dim=-1).to(bcx.dtype)
    return c_gate * conv_out


def _pt_fused_swiglu_bf16(gate_up: torch.Tensor, use_poly: bool = False) -> torch.Tensor:
    gate, up = gate_up.chunk(2, dim=-1)
    if use_poly:
        # Minimax degree-4 polynomial SiLU approximation on [-6, 6] with smooth linear/zero tails
        xf = gate.float()
        xc = xf.clamp(-6.0, 6.0)
        x2 = xc * xc
        # sigmoid(x) ~= 0.5 + 0.2497*x - 0.0196*x^3 + 0.00051*x^5 -> silu(x) = x * sig(x)
        sig = 0.5 + xc * (0.2465 + x2 * (-0.0172 + x2 * 0.00041))
        sig = sig.clamp(0.0, 1.0)
        silu_approx = torch.where(xf > 6.0, xf, torch.where(xf < -6.0, torch.zeros_like(xf), xf * sig))
        return (silu_approx * up.float()).to(gate_up.dtype)
    return (F.silu(gate.float()) * up.float()).to(gate_up.dtype)


def _pt_rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _pt_qk_norm_partial_rope_kv_write_bf16(
    qkvg: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    cos_table: torch.Tensor,
    sin_table: torch.Tensor,
    positions: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    eps: float = 1e-5,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused QK RMSNorm + partial/full RoPE + paged KV cache write (PyTorch reference).

    qkvg: (B, 3088) BF16 -> Q(2048), K(512), V(512), Gate(16)
    cos_table, sin_table: (max_pos, 128) float32 or bf16
    positions: (B,) int32
    k_cache, v_cache: (num_blocks, block_size, 4, 128) BF16
    slot_mapping: (B,) int32 -> flat slot = phys_block * block_size + block_offset
    """
    bsz = qkvg.shape[0]
    q = qkvg[:, :2048].view(bsz, 16, 128)
    k = qkvg[:, 2048:2560].view(bsz, 4, 128)
    v = qkvg[:, 2560:3072].view(bsz, 4, 128)
    gate = qkvg[:, 3072:3088]

    q = _pt_rmsnorm_bf16(q, q_norm_w, eps)
    k = _pt_rmsnorm_bf16(k, k_norm_w, eps)

    pos_idx = positions.long()
    cos = cos_table.index_select(0, pos_idx).unsqueeze(1).float()  # (B, 1, 128)
    sin = sin_table.index_select(0, pos_idx).unsqueeze(1).float()  # (B, 1, 128)

    q_rot = (q.float() * cos + _pt_rotate_half(q.float()) * sin).to(qkvg.dtype)
    k_rot = (k.float() * cos + _pt_rotate_half(k.float()) * sin).to(qkvg.dtype)

    # Scatter write into flat (num_blocks * block_size, 4, 128)
    k_flat = k_cache.view(-1, 4, 128)
    v_flat = v_cache.view(-1, 4, 128)
    slots = slot_mapping.long()
    k_flat.index_copy_(0, slots, k_rot)
    v_flat.index_copy_(0, slots, v)
    return q_rot, gate


def _pt_paged_gqa_decode_gated_bf16(
    q: torch.Tensor,
    gate: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    window_size: int = 0,
) -> torch.Tensor:
    """Exact paged GQA decode with optional sliding window and per-head sigmoid output gate.

    q: (B, 16, 128) BF16
    gate: (B, 16) BF16 (pre-sigmoid)
    k_cache, v_cache: (num_blocks, block_size, 4, 128) BF16
    block_tables: (B, max_blocks) int32
    seq_lens: (B,) int32
    Returns: (B, 2048) BF16
    """
    bsz, n_q, head_dim = q.shape
    block_size = k_cache.shape[1]
    n_kv = k_cache.shape[2]
    n_rep = n_q // n_kv
    scale = 1.0 / math.sqrt(head_dim)
    max_blocks = block_tables.shape[1]

    # Gather all blocks for batch: (B, max_blocks, block_size, n_kv, head_dim) -> (B, T_cap, n_kv, head_dim)
    safe_bt = block_tables.clamp(min=0).long()
    k_seq = k_cache[safe_bt].reshape(bsz, max_blocks * block_size, n_kv, head_dim)
    v_seq = v_cache[safe_bt].reshape(bsz, max_blocks * block_size, n_kv, head_dim)

    # Repeat KV heads for GQA: (B, 16, T_cap, 128)
    k_seq = k_seq.transpose(1, 2).unsqueeze(2).expand(bsz, n_kv, n_rep, -1, head_dim).reshape(bsz, n_q, -1, head_dim)
    v_seq = v_seq.transpose(1, 2).unsqueeze(2).expand(bsz, n_kv, n_rep, -1, head_dim).reshape(bsz, n_q, -1, head_dim)

    # Attention scores: (B, 16, 1, T_cap)
    scores = torch.matmul(q.float().unsqueeze(2), k_seq.float().transpose(-1, -2)) * scale
    t_cap = k_seq.shape[2]
    t_idx = torch.arange(t_cap, device=q.device, dtype=torch.int32).view(1, 1, 1, t_cap)
    sl = seq_lens.view(bsz, 1, 1, 1)
    valid = t_idx < sl
    if window_size > 0:
        valid = valid & (t_idx >= (sl - window_size))
    scores = scores.masked_fill(~valid, float("-inf"))
    attn = torch.softmax(scores, dim=-1).to(q.dtype)
    out = torch.matmul(attn, v_seq).squeeze(2)  # (B, 16, 128)

    # Per-head sigmoid output gate
    g = torch.sigmoid(gate.float()).to(q.dtype).unsqueeze(-1)  # (B, 16, 1)
    out = (out * g).reshape(bsz, n_q * head_dim)
    return out


def _pt_pack_int4_group128(weight: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Asymmetric group-128 INT4 weight packer fallback: returns (qweight int32 [N, K//8], scales bf16, zeros bf16)."""
    n_out, k_in = weight.shape
    assert k_in % 128 == 0, f"K={k_in} must be divisible by 128"
    w = weight.float().view(n_out, k_in // 128, 128)
    w_min = w.amin(dim=-1, keepdim=True)
    w_max = w.amax(dim=-1, keepdim=True)
    scales = ((w_max - w_min) / 15.0).clamp(min=1e-6)
    zeros = (-w_min / scales).clamp(0.0, 15.0)
    q = torch.round(w / scales + zeros).clamp(0, 15).to(torch.int32).view(n_out, k_in // 8, 8)
    packed = torch.zeros((n_out, k_in // 8), device=weight.device, dtype=torch.int32)
    for bit_i in range(8):
        packed |= (q[..., bit_i] & 0xF) << (4 * bit_i)
    return packed.contiguous(), scales.squeeze(-1).to(torch.bfloat16).contiguous(), zeros.squeeze(-1).to(torch.bfloat16).contiguous()


def _pt_dequant_int4_group128(qweight: torch.Tensor, scales: torch.Tensor, zeros: torch.Tensor) -> torch.Tensor:
    """Dequantize packed int32 [N, K//8] group-128 INT4 weights to BF16 [N, K]."""
    n_out, k8 = qweight.shape
    shifts = torch.arange(0, 32, 4, device=qweight.device, dtype=torch.int32)
    unpacked = ((qweight.unsqueeze(-1) >> shifts) & 0x0F).view(n_out, k8 * 8 // 128, 128).float()
    return ((unpacked - zeros.float().unsqueeze(-1)) * scales.float().unsqueeze(-1)).view(n_out, k8 * 8).to(torch.bfloat16)


def _pt_int4_gemv_bf16(
    x: torch.Tensor, qweight: torch.Tensor, scales: torch.Tensor, zeros: torch.Tensor
) -> torch.Tensor:
    w_bf16 = _pt_dequant_int4_group128(qweight, scales, zeros)
    return F.linear(x, w_bf16)


def _dequant_bitplane_w1(
    w1_hi_q2: torch.Tensor,
    w1_lo_q2: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Reconstruct exact BF16 W1 (R, K) from 4-lane __dp4a 2-bit MSB + LSB planes."""
    r, k16 = w1_hi_q2.shape
    k = k16 * 16
    dev = w1_hi_q2.device
    byte_shifts = torch.tensor([0, 8, 16, 24], device=dev, dtype=torch.int32).view(1, 1, 4, 1)
    lane_shifts = torch.tensor([0, 2, 4, 6], device=dev, dtype=torch.int32).view(1, 1, 1, 4)
    hi = ((w1_hi_q2.unsqueeze(-1).unsqueeze(-1) >> byte_shifts) >> lane_shifts) & 3
    lo = ((w1_lo_q2.unsqueeze(-1).unsqueeze(-1) >> byte_shifts) >> lane_shifts) & 3
    q4 = ((hi << 2) | lo).reshape(r, k // 128, 128).float()
    w = ((q4 - zeros.float().unsqueeze(-1)) * scales.float().unsqueeze(-1)).reshape(r, k).to(torch.bfloat16)
    if out is not None:
        out.copy_(w)
        return out
    return w


class _KernelBridge:
    """Clean dispatcher binding inference/kernels.py & inference/quant_factor.py with safe fallbacks."""

    def __init__(self, use_custom_kernels: bool = True) -> None:
        self.use_custom = use_custom_kernels and (_ext_kernels is not None)
        self.ext = _ext_kernels
        self.quant = _ext_quant

        self._has_rmsnorm = self.use_custom and hasattr(self.ext, "rmsnorm_bf16")
        self._has_sandwich = self.use_custom and hasattr(self.ext, "sandwich_norm_residual_bf16")
        self._has_shortconv = self.use_custom and hasattr(self.ext, "lfm3_shortconv_decode_bf16")
        self._has_swiglu = self.use_custom and hasattr(self.ext, "fused_swiglu_bf16")
        self._has_qk_rope_kv = self.use_custom and hasattr(self.ext, "fused_qk_norm_partial_rope_kv_write_bf16")
        self._has_paged_gqa = self.use_custom and hasattr(self.ext, "fused_paged_gqa_decode_gated_bf16")
        self._has_int4_gemv = self.use_custom and hasattr(self.ext, "int4_gemv_bf16")
        # Wave 2 megakernels
        self._has_dequant_cuda = self.use_custom and hasattr(self.ext, "dequant_int4_group128_cuda")
        self._has_lm_head_argmax = self.use_custom and hasattr(self.ext, "w4a16_lm_head_argmax_bf16")
        self._has_fused_norm_w13_swiglu = self.use_custom and hasattr(self.ext, "fused_norm_w1w3_swiglu_w4a16")
        # Wave 3 alien B=1 megakernels
        self._has_c2f_lm_head = self.use_custom and hasattr(self.ext, "coarse_to_fine_lm_head_argmax")
        self._has_fused_conv_l7 = self.use_custom and hasattr(self.ext, "fused_conv_inproj_shortconv_l7_w4a16")
        self._has_e8p_ffn = self.use_custom and hasattr(self.ext, "fused_norm_w1w3_swiglu_e8p")
        self._has_sparse_w2 = self.use_custom and hasattr(self.ext, "dynamic_sparse_w2_w4a16")
        self._has_pin_l2 = (
            (_ext_cuda_rt is not None and hasattr(_ext_cuda_rt, "pin_l2_window"))
            or (self.use_custom and hasattr(self.ext, "pin_l2_window"))
        )
        # Wave 4 Alien #2 cascaded Gate-First W1->W3 + K-transposed W2_T megakernels
        self._has_casc_w1 = self.use_custom and hasattr(self.ext, "cascaded_gate_w1_compact_w4a16")
        self._has_casc_w3 = self.use_custom and hasattr(self.ext, "conditional_w3_mul_w4a16")
        self._has_casc_w2t = self.use_custom and hasattr(self.ext, "ktransposed_sparse_w2_w4a16")
        # Wave 5A fused epilogue + self-reset + fused sandwich-res-prenorm
        self._has_casc_w2t_fused_epilogue = self.use_custom and hasattr(
            self.ext, "ktransposed_sparse_w2_sandwich_residual_w4a16"
        )
        self._has_fused_sandwich_prenorm = self.use_custom and hasattr(
            self.ext, "fused_sandwich_res_prenorm_bf16"
        )
        # Wave 6: W4A8 __dp4a + Bitplane W1 + Native INT8 KV Cache
        self._has_rmsnorm_q8 = self.use_custom and hasattr(self.ext, "rmsnorm_quant_int8_g128_bf16")
        self._has_quant_q8 = self.use_custom and hasattr(self.ext, "quant_int8_g128_pack_bf16")
        self._has_w4a8_gemv = self.use_custom and hasattr(self.ext, "w4a8_dp4a_gemv_bf16")
        self._has_bp_w1_msb = self.use_custom and hasattr(self.ext, "bitplane_w1_msb2_predict_dp4a")
        self._has_bp_w1_lsb_w3 = self.use_custom and hasattr(self.ext, "bitplane_w1_lsb2_refine_w3_dp4a")
        self._has_qk_rope_kv_int8 = self.use_custom and hasattr(
            self.ext, "fused_qk_norm_partial_rope_kv_write_int8"
        )
        self._has_paged_gqa_int8 = self.use_custom and hasattr(
            self.ext, "fused_paged_gqa_decode_gated_int8"
        )
        # Experiment 1: Zero-Python U=16 Autonomous GPU-Feedback CUDAGraph
        self._has_advance_b1_state = self.use_custom and hasattr(
            self.ext, "advance_b1_decode_state_gpu"
        )
        # Experiment 2 & 3: W3A16 3-bit Split-Plane Cascaded MLPs & GEMV
        self._has_w3_gemv = self.use_custom and hasattr(self.ext, "w3a16_splitplane_gemv_bf16")
        self._has_casc_w1_w3 = self.use_custom and hasattr(self.ext, "cascaded_gate_w1_compact_w3a16")
        self._has_casc_w3_w3 = self.use_custom and hasattr(self.ext, "conditional_w3_mul_w3a16")
        self._has_casc_w2t_w3 = self.use_custom and hasattr(
            self.ext, "ktransposed_sparse_w2_sandwich_residual_w3a16"
        )
        self._has_pack_w3 = (self.quant is not None) and hasattr(self.quant, "pack_w3_splitplane_g64")
        self._has_pack_w2t_w3 = (self.quant is not None) and hasattr(self.quant, "pack_w2_t_w3_splitplane_g64")
        self._has_dequant_w3 = (self.quant is not None) and hasattr(self.quant, "dequant_w3_splitplane_g64")
        self._has_permute_hot = (self.quant is not None) and hasattr(self.quant, "permute_mlp_hot_neurons")
        # Experiment 4: W4A16 BitPlane-LOP3 2-bit MSB Scout + LSB-2 Refine + W3
        self._has_bp_lop3_scout = self.use_custom and hasattr(self.ext, "cascaded_w1_hi_scout_2bit_lop3")
        self._has_bp_lop3_refine = self.use_custom and hasattr(self.ext, "fused_w1_lo_refine_w3_w4a16")
        self._has_pack_bp_lop3 = (self.quant is not None) and hasattr(self.quant, "pack_bitplane_w1_lop3")
        self._has_dequant_bp_lop3 = (self.quant is not None) and hasattr(self.quant, "dequant_bitplane_w1_lop3")
        # Experiment 5: Zero-loss non-MLP megakernels (fused embed+4x RoPE gather + fused 2048 GEMV+sandwich-res)
        self._has_fused_embed_rope = self.use_custom and hasattr(self.ext, "fused_embed_rope_gather_b1")
        self._has_fused_gemv2048_sand = self.use_custom and hasattr(
            self.ext, "fused_int4_gemv_2048_sandwich_residual_bf16"
        )
        # Experiment 6: LFM3-specialized Conv-Sparse (W4A16 & W3A16 interleaved bcx + sparse out_proj_t)
        self._has_conv_sparse_w4 = self.use_custom and hasattr(
            self.ext, "fused_conv_inproj_shortconv_l7_sparse_w4a16"
        )
        self._has_conv_sparse_w3 = self.use_custom and hasattr(
            self.ext, "fused_conv_inproj_shortconv_l7_sparse_w3a16"
        )
        self._has_interleave_bcx_w3 = (self.quant is not None) and hasattr(
            self.quant, "interleave_conv_inproj_bcx_w3"
        )
        # Experiment 7: 1-Bit Sign Scout + 3-Bit Exact Refine + Rethresh MLPs
        self._has_bp_1bit_scout = self.use_custom and hasattr(self.ext, "cascaded_w1_sign_scout_1bit")
        self._has_bp_r3_refine = self.use_custom and hasattr(self.ext, "fused_w1_r3_refine_rethresh_w3_w4a16")
        self._has_pack_bp_1b3b = (self.quant is not None) and hasattr(self.quant, "pack_bitplane_w1_1bit_3bit")
        self._has_dequant_bp_1b3b = (self.quant is not None) and hasattr(self.quant, "dequant_bitplane_w1_1bit_3bit")

        self._has_pack_int4 = (self.quant is not None) and hasattr(self.quant, "pack_int4_group128")
        self._has_dequant_int4 = (self.quant is not None) and hasattr(self.quant, "dequant_int4_group128")
        self._has_fwht = (self.quant is not None) and hasattr(self.quant, "fwht_block_128")
        # Wave 3/4/5/6 alien packers
        self._has_build_c2f = (self.quant is not None) and hasattr(self.quant, "build_coarse_to_fine_lm_head")
        self._has_interleave_bcx = (self.quant is not None) and hasattr(self.quant, "interleave_conv_inproj_bcx")
        self._has_quant_e8p = (self.quant is not None) and hasattr(self.quant, "quantize_e8p_2bit")
        self._has_dequant_e8p = (self.quant is not None) and hasattr(self.quant, "dequantize_e8p_2bit")
        self._has_pack_w2_t = (self.quant is not None) and hasattr(self.quant, "pack_w2_transposed_int4")
        self._has_select_draft_layers = (self.quant is not None) and hasattr(
            self.quant, "select_layer_skip_draft_layers"
        )
        self._has_pack_bp_w1 = (self.quant is not None) and hasattr(self.quant, "pack_bitplane_w1_int4")
        self._has_cal_gate_thresh = (self.quant is not None) and hasattr(
            self.quant, "calibrate_per_layer_gate_thresholds"
        )
        self._has_quant_kv_i8 = (self.quant is not None) and hasattr(self.quant, "quantize_kv_head_int8")

        # Inspect optional kwargs once (zero runtime overhead inside CUDAGraph)
        self._swiglu_takes_use_poly = False
        if self._has_swiglu:
            try:
                sig = inspect.signature(self.ext.fused_swiglu_bf16)
                self._swiglu_takes_use_poly = "use_poly" in sig.parameters
            except Exception:
                self._swiglu_takes_use_poly = True

        self._c2f_takes_perm_ids = False
        if self._has_c2f_lm_head:
            try:
                sig = inspect.signature(self.ext.coarse_to_fine_lm_head_argmax)
                self._c2f_takes_perm_ids = "perm_ids" in sig.parameters
            except Exception:
                self._c2f_takes_perm_ids = False

        self._casc_w1_takes_reset_count = False
        if self._has_casc_w1:
            try:
                sig = inspect.signature(self.ext.cascaded_gate_w1_compact_w4a16)
                self._casc_w1_takes_reset_count = "reset_count" in sig.parameters
            except Exception:
                self._casc_w1_takes_reset_count = False

    def summary(self) -> Dict[str, bool]:
        return {
            "rmsnorm_bf16": self._has_rmsnorm,
            "sandwich_norm_residual_bf16": self._has_sandwich,
            "lfm3_shortconv_decode_bf16": self._has_shortconv,
            "fused_swiglu_bf16": self._has_swiglu,
            "fused_qk_norm_partial_rope_kv_write_bf16": self._has_qk_rope_kv,
            "fused_paged_gqa_decode_gated_bf16": self._has_paged_gqa,
            "int4_gemv_bf16": self._has_int4_gemv,
            "dequant_int4_group128_cuda": self._has_dequant_cuda,
            "w4a16_lm_head_argmax_bf16": self._has_lm_head_argmax,
            "fused_norm_w1w3_swiglu_w4a16": self._has_fused_norm_w13_swiglu,
            "coarse_to_fine_lm_head_argmax": self._has_c2f_lm_head,
            "fused_conv_inproj_shortconv_l7_w4a16": self._has_fused_conv_l7,
            "fused_norm_w1w3_swiglu_e8p": self._has_e8p_ffn,
            "dynamic_sparse_w2_w4a16": self._has_sparse_w2,
            "pin_l2_window": self._has_pin_l2,
            "cascaded_gate_w1_compact_w4a16": self._has_casc_w1,
            "conditional_w3_mul_w4a16": self._has_casc_w3,
            "ktransposed_sparse_w2_w4a16": self._has_casc_w2t,
            "ktransposed_sparse_w2_sandwich_residual_w4a16": self._has_casc_w2t_fused_epilogue,
            "fused_sandwich_res_prenorm_bf16": self._has_fused_sandwich_prenorm,
            "rmsnorm_quant_int8_g128_bf16": self._has_rmsnorm_q8,
            "quant_int8_g128_pack_bf16": self._has_quant_q8,
            "w4a8_dp4a_gemv_bf16": self._has_w4a8_gemv,
            "bitplane_w1_msb2_predict_dp4a": self._has_bp_w1_msb,
            "bitplane_w1_lsb2_refine_w3_dp4a": self._has_bp_w1_lsb_w3,
            "fused_qk_norm_partial_rope_kv_write_int8": self._has_qk_rope_kv_int8,
            "fused_paged_gqa_decode_gated_int8": self._has_paged_gqa_int8,
            "advance_b1_decode_state_gpu": self._has_advance_b1_state,
            "w3a16_splitplane_gemv_bf16": self._has_w3_gemv,
            "cascaded_gate_w1_compact_w3a16": self._has_casc_w1_w3,
            "conditional_w3_mul_w3a16": self._has_casc_w3_w3,
            "ktransposed_sparse_w2_sandwich_residual_w3a16": self._has_casc_w2t_w3,
            "pack_w3_splitplane_g64": self._has_pack_w3,
            "pack_w2_t_w3_splitplane_g64": self._has_pack_w2t_w3,
            "permute_mlp_hot_neurons": self._has_permute_hot,
            "cascaded_w1_hi_scout_2bit_lop3": self._has_bp_lop3_scout,
            "fused_w1_lo_refine_w3_w4a16": self._has_bp_lop3_refine,
            "pack_bitplane_w1_lop3": self._has_pack_bp_lop3,
            "fused_embed_rope_gather_b1": self._has_fused_embed_rope,
            "fused_int4_gemv_2048_sandwich_residual_bf16": self._has_fused_gemv2048_sand,
            "fused_conv_inproj_shortconv_l7_sparse_w4a16": self._has_conv_sparse_w4,
            "fused_conv_inproj_shortconv_l7_sparse_w3a16": self._has_conv_sparse_w3,
            "interleave_conv_inproj_bcx_w3": self._has_interleave_bcx_w3,
            "cascaded_w1_sign_scout_1bit": self._has_bp_1bit_scout,
            "fused_w1_r3_refine_rethresh_w3_w4a16": self._has_bp_r3_refine,
            "pack_bitplane_w1_1bit_3bit": self._has_pack_bp_1b3b,
            "pack_bitplane_w1_int4": self._has_pack_bp_w1,
            "calibrate_per_layer_gate_thresholds": self._has_cal_gate_thresh,
            "pack_int4_group128": self._has_pack_int4,
            "fwht_block_128": self._has_fwht,
            "build_coarse_to_fine_lm_head": self._has_build_c2f,
            "interleave_conv_inproj_bcx": self._has_interleave_bcx,
            "quantize_e8p_2bit": self._has_quant_e8p,
            "pack_w2_transposed_int4": self._has_pack_w2_t,
            "select_layer_skip_draft_layers": self._has_select_draft_layers,
        }

    def rmsnorm(self, x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
        if self._has_rmsnorm:
            return self.ext.rmsnorm_bf16(x, weight, eps)
        return _pt_rmsnorm_bf16(x, weight, eps)

    def sandwich_norm_residual(
        self, op_out: torch.Tensor, residual: torch.Tensor, post_norm_w: torch.Tensor, eps: float = 1e-5
    ) -> torch.Tensor:
        if self._has_sandwich:
            # kernels.py signature: sandwich_norm_residual_bf16(x, weight, residual, eps=1e-5)
            return self.ext.sandwich_norm_residual_bf16(op_out, post_norm_w, residual, eps)
        return _pt_sandwich_norm_residual_bf16(op_out, residual, post_norm_w, eps)

    def shortconv_decode(
        self, bcx: torch.Tensor, conv_state: torch.Tensor, conv_weight: torch.Tensor
    ) -> torch.Tensor:
        if self._has_shortconv:
            return self.ext.lfm3_shortconv_decode_bf16(bcx, conv_state, conv_weight)
        return _pt_lfm3_shortconv_decode_bf16(bcx, conv_state, conv_weight)

    def swiglu(self, gate_up: torch.Tensor, use_poly: bool = False) -> torch.Tensor:
        if self._has_swiglu:
            if self._swiglu_takes_use_poly:
                return self.ext.fused_swiglu_bf16(gate_up, use_poly=use_poly)
            return self.ext.fused_swiglu_bf16(gate_up)
        return _pt_fused_swiglu_bf16(gate_up, use_poly=use_poly)

    def qk_norm_rope_kv_write(
        self,
        qkvg: torch.Tensor,
        q_norm_w: torch.Tensor,
        k_norm_w: torch.Tensor,
        cos_b: torch.Tensor,
        sin_b: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
        eps: float = 1e-5,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if self._has_qk_rope_kv:
            return self.ext.fused_qk_norm_partial_rope_kv_write_bf16(
                qkvg, q_norm_w, k_norm_w, cos_b, sin_b, k_cache, v_cache, slot_mapping, eps=eps
            )
        # Fallback using pre-indexed cos_b, sin_b (B, 128)
        bsz = qkvg.shape[0]
        q = _pt_rmsnorm_bf16(qkvg[:, :2048].view(bsz, 16, 128), q_norm_w, eps)
        k = _pt_rmsnorm_bf16(qkvg[:, 2048:2560].view(bsz, 4, 128), k_norm_w, eps)
        v = qkvg[:, 2560:3072].view(bsz, 4, 128)
        gate = qkvg[:, 3072:3088]
        cos_u = cos_b.unsqueeze(1).float()
        sin_u = sin_b.unsqueeze(1).float()
        q_rot = (q.float() * cos_u + _pt_rotate_half(q.float()) * sin_u).to(qkvg.dtype)
        k_rot = (k.float() * cos_u + _pt_rotate_half(k.float()) * sin_u).to(qkvg.dtype)
        slots = slot_mapping.long()
        k_cache.view(-1, 4, 128).index_copy_(0, slots, k_rot)
        v_cache.view(-1, 4, 128).index_copy_(0, slots, v)
        return q_rot, gate

    def paged_gqa_decode_gated(
        self,
        q: torch.Tensor,
        gate: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        block_tables: torch.Tensor,
        seq_lens: torch.Tensor,
        window_size: int = 0,
    ) -> torch.Tensor:
        if self._has_paged_gqa:
            return self.ext.fused_paged_gqa_decode_gated_bf16(
                q, k_cache, v_cache, block_tables, seq_lens, gate, sliding_window=window_size, block_size=16
            )
        return _pt_paged_gqa_decode_gated_bf16(
            q, gate, k_cache, v_cache, block_tables, seq_lens, window_size
        )

    def pack_int4(self, weight: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self._has_pack_int4:
            return self.quant.pack_int4_group128(weight)
        return _pt_pack_int4_group128(weight)

    def dequant_int4(
        self,
        qweight: torch.Tensor,
        scales: torch.Tensor,
        zeros: torch.Tensor,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self._has_dequant_cuda:
            return self.ext.dequant_int4_group128_cuda(qweight, scales, zeros, out=out)
        if self._has_dequant_int4:
            w = self.quant.dequant_int4_group128(qweight, scales, zeros)
            if out is not None:
                out.copy_(w)
                return out
            return w
        w = _pt_dequant_int4_group128(qweight, scales, zeros)
        if out is not None:
            out.copy_(w)
            return out
        return w

    def int4_gemv(
        self, x: torch.Tensor, qweight: torch.Tensor, scales: torch.Tensor, zeros: torch.Tensor
    ) -> torch.Tensor:
        if self._has_int4_gemv:
            return self.ext.int4_gemv_bf16(x, qweight, scales, zeros)
        return _pt_int4_gemv_bf16(x, qweight, scales, zeros)

    def w4a16_lm_head_argmax(
        self,
        x: torch.Tensor,
        qweight: torch.Tensor,
        scales: torch.Tensor,
        zeros: torch.Tensor,
        out_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self.ext.w4a16_lm_head_argmax_bf16(x, qweight, scales, zeros, out_ids=out_ids)

    def fused_norm_w1w3_swiglu_w4a16(
        self,
        x: torch.Tensor,
        norm_w: torch.Tensor,
        qweight_w13: torch.Tensor,
        scales_w13: torch.Tensor,
        zeros_w13: torch.Tensor,
        eps: float = 1e-5,
        use_poly: bool = True,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self.ext.fused_norm_w1w3_swiglu_w4a16(
            x, norm_w, qweight_w13, scales_w13, zeros_w13, eps=eps, use_poly=use_poly, out=out
        )

    def fwht_128(self, x: torch.Tensor) -> torch.Tensor:
        if self._has_fwht:
            return self.quant.fwht_block_128(x, 128)
        return x

    # Wave 3 Alien B=1 kernel & packer bridges
    def coarse_to_fine_lm_head_argmax(
        self,
        x: torch.Tensor,
        v_proj: torch.Tensor,
        u_qweight: torch.Tensor,
        u_scales: torch.Tensor,
        u_zeros: torch.Tensor,
        full_qweight: torch.Tensor,
        full_scales: torch.Tensor,
        full_zeros: torch.Tensor,
        perm_ids: Optional[torch.Tensor] = None,
        out_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self._c2f_takes_perm_ids:
            return self.ext.coarse_to_fine_lm_head_argmax(
                x,
                v_proj,
                u_qweight,
                u_scales,
                u_zeros,
                full_qweight,
                full_scales,
                full_zeros,
                perm_ids=perm_ids,
                out_ids=out_ids,
            )
        return self.ext.coarse_to_fine_lm_head_argmax(
            x, v_proj, u_qweight, u_scales, u_zeros, full_qweight, full_scales, full_zeros, out_ids=out_ids
        )

    def fused_conv_inproj_shortconv_l7_w4a16(
        self,
        x_norm: torch.Tensor,
        qweight_bcx: torch.Tensor,
        scales_bcx: torch.Tensor,
        zeros_bcx: torch.Tensor,
        conv_state: torch.Tensor,
        conv_weight: torch.Tensor,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self.ext.fused_conv_inproj_shortconv_l7_w4a16(
            x_norm, qweight_bcx, scales_bcx, zeros_bcx, conv_state, conv_weight, out=out
        )

    def fused_norm_w1w3_swiglu_e8p(
        self,
        x: torch.Tensor,
        norm_w: torch.Tensor,
        e8_codes_w13: torch.Tensor,
        e8_scales_w13: torch.Tensor,
        e8_lut_256: torch.Tensor,
        eps: float = 1e-5,
        use_poly: bool = True,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self.ext.fused_norm_w1w3_swiglu_e8p(
            x, norm_w, e8_codes_w13, e8_scales_w13, e8_lut_256, eps=eps, use_poly=use_poly, out=out
        )

    def dynamic_sparse_w2_w4a16(
        self,
        act: torch.Tensor,
        qweight: torch.Tensor,
        scales: torch.Tensor,
        zeros: torch.Tensor,
        thresh: float = 0.03,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self.ext.dynamic_sparse_w2_w4a16(act, qweight, scales, zeros, thresh=thresh, out=out)

    def pin_l2_window(self, tensor: torch.Tensor, hit_ratio: float = 1.0) -> bool:
        if not self._has_pin_l2:
            return False
        ptr = int(tensor.data_ptr())
        nbytes = int(tensor.numel() * tensor.element_size())
        if _ext_cuda_rt is not None and hasattr(_ext_cuda_rt, "pin_l2_window"):
            try:
                return bool(_ext_cuda_rt.pin_l2_window(ptr, nbytes, hit_ratio))
            except Exception:
                return False
        if self.ext is not None and hasattr(self.ext, "pin_l2_window"):
            try:
                return bool(self.ext.pin_l2_window(ptr, nbytes, hit_ratio))
            except Exception:
                return False
        return False

    # Wave 4/5 Alien #2: Gate-First Cascaded W1->W3 + K-Transposed W2_T (+ Wave 5A fused epilogue)
    def cascaded_gate_w1_compact_w4a16(
        self,
        x: torch.Tensor,
        norm_w: torch.Tensor,
        qweight_w1: torch.Tensor,
        scales_w1: torch.Tensor,
        zeros_w1: torch.Tensor,
        gate_thresh: float,
        active_ids: torch.Tensor,
        active_silu: torch.Tensor,
        active_count: torch.Tensor,
        eps: float = 1e-5,
        use_poly: bool = True,
        x_norm_out: Optional[torch.Tensor] = None,
        reset_count: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self._casc_w1_takes_reset_count:
            return self.ext.cascaded_gate_w1_compact_w4a16(
                x,
                norm_w,
                qweight_w1,
                scales_w1,
                zeros_w1,
                float(gate_thresh),
                active_ids,
                active_silu,
                active_count,
                eps=eps,
                use_poly=use_poly,
                x_norm_out=x_norm_out,
                reset_count=reset_count,
            )
        return self.ext.cascaded_gate_w1_compact_w4a16(
            x,
            norm_w,
            qweight_w1,
            scales_w1,
            zeros_w1,
            float(gate_thresh),
            active_ids,
            active_silu,
            active_count,
            eps=eps,
            use_poly=use_poly,
            x_norm_out=x_norm_out,
        )

    def conditional_w3_mul_w4a16(
        self,
        x_norm: torch.Tensor,
        active_ids: torch.Tensor,
        active_silu: torch.Tensor,
        active_count: torch.Tensor,
        qweight_w3: torch.Tensor,
        scales_w3: torch.Tensor,
        zeros_w3: torch.Tensor,
        active_act: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self.ext.conditional_w3_mul_w4a16(
            x_norm,
            active_ids,
            active_silu,
            active_count,
            qweight_w3,
            scales_w3,
            zeros_w3,
            active_act=active_act,
        )

    def ktransposed_sparse_w2_w4a16(
        self,
        active_ids: torch.Tensor,
        active_act: torch.Tensor,
        active_count: torch.Tensor,
        qweight_w2_t: torch.Tensor,
        scales_w2_t: torch.Tensor,
        zeros_w2_t: torch.Tensor,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self.ext.ktransposed_sparse_w2_w4a16(
            active_ids, active_act, active_count, qweight_w2_t, scales_w2_t, zeros_w2_t, out=out
        )

    def ktransposed_sparse_w2_sandwich_residual_w4a16(
        self,
        active_ids: torch.Tensor,
        active_act: torch.Tensor,
        active_count: torch.Tensor,
        qweight_w2_t: torch.Tensor,
        scales_w2_t: torch.Tensor,
        zeros_w2_t: torch.Tensor,
        residual: torch.Tensor,
        post_norm_w: torch.Tensor,
        eps: float = 1e-5,
        next_norm_w: Optional[torch.Tensor] = None,
        x_next_norm_out: Optional[torch.Tensor] = None,
        self_reset_count: bool = True,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self.ext.ktransposed_sparse_w2_sandwich_residual_w4a16(
            active_ids,
            active_act,
            active_count,
            qweight_w2_t,
            scales_w2_t,
            zeros_w2_t,
            residual,
            post_norm_w,
            eps=eps,
            next_norm_w=next_norm_w,
            x_next_norm_out=x_next_norm_out,
            self_reset_count=self_reset_count,
            out=out,
        )

    def fused_sandwich_res_prenorm_bf16(
        self,
        op_out: torch.Tensor,
        residual: torch.Tensor,
        post_norm_w: torch.Tensor,
        next_norm_w: torch.Tensor,
        eps: float = 1e-5,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.ext.fused_sandwich_res_prenorm_bf16(op_out, residual, post_norm_w, next_norm_w, eps=eps)

    def select_draft_layers(self, layer_types: Sequence[str], target_layers: int = 6) -> List[int]:
        if self._has_select_draft_layers:
            return list(self.quant.select_layer_skip_draft_layers(layer_types, target_layers=target_layers))
        n = len(layer_types)
        step = max(1, (n - 1) / max(1, target_layers - 1))
        return sorted(set([0, n - 1] + [int(round(i * step)) for i in range(target_layers)]))[:target_layers]

    # Wave 6: W4A8 __dp4a + Bitplane W1 + Native INT8 KV Cache bridges
    def rmsnorm_quant_int8_g128(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        eps: float = 1e-5,
        out_q8: Optional[torch.Tensor] = None,
        out_scales: Optional[torch.Tensor] = None,
        out_sums: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.ext.rmsnorm_quant_int8_g128_bf16(
            x, weight, eps=eps, out_q8=out_q8, out_scales=out_scales, out_sums=out_sums
        )

    def quant_int8_g128_pack(
        self,
        x: torch.Tensor,
        out_q8: Optional[torch.Tensor] = None,
        out_scales: Optional[torch.Tensor] = None,
        out_sums: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.ext.quant_int8_g128_pack_bf16(x, out_q8=out_q8, out_scales=out_scales, out_sums=out_sums)

    def w4a8_dp4a_gemv(
        self,
        x_q8: torch.Tensor,
        x_scales: torch.Tensor,
        x_sums: torch.Tensor,
        qweight: torch.Tensor,
        w_scales: torch.Tensor,
        w_zeros: torch.Tensor,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self.ext.w4a8_dp4a_gemv_bf16(x_q8, x_scales, x_sums, qweight, w_scales, w_zeros, out=out)

    def bitplane_w1_msb2_predict_dp4a(self, *args: Any, **kwargs: Any) -> Any:
        return self.ext.bitplane_w1_msb2_predict_dp4a(*args, **kwargs)

    def bitplane_w1_lsb2_refine_w3_dp4a(self, *args: Any, **kwargs: Any) -> Any:
        return self.ext.bitplane_w1_lsb2_refine_w3_dp4a(*args, **kwargs)

    def qk_norm_rope_kv_write_int8(
        self,
        qkvg: torch.Tensor,
        q_norm_w: torch.Tensor,
        k_norm_w: torch.Tensor,
        cos_b: torch.Tensor,
        sin_b: torch.Tensor,
        k_cache_i8: torch.Tensor,
        v_cache_i8: torch.Tensor,
        k_scales: torch.Tensor,
        v_scales: torch.Tensor,
        slot_mapping: torch.Tensor,
        eps: float = 1e-5,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.ext.fused_qk_norm_partial_rope_kv_write_int8(
            qkvg, q_norm_w, k_norm_w, cos_b, sin_b, k_cache_i8, v_cache_i8, k_scales, v_scales, slot_mapping, eps=eps
        )

    def paged_gqa_decode_gated_int8(
        self,
        q: torch.Tensor,
        gate: torch.Tensor,
        k_cache_i8: torch.Tensor,
        v_cache_i8: torch.Tensor,
        k_scales: torch.Tensor,
        v_scales: torch.Tensor,
        block_tables: torch.Tensor,
        seq_lens: torch.Tensor,
        window_size: int = 0,
    ) -> torch.Tensor:
        return self.ext.fused_paged_gqa_decode_gated_int8(
            q,
            gate,
            k_cache_i8,
            v_cache_i8,
            k_scales,
            v_scales,
            block_tables,
            seq_lens,
            sliding_window=window_size,
            block_size=16,
        )

    def quantize_kv_head_int8(self, kv: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Per-head symmetric INT8 quantization for prefill KV cache writes: (N, H, D) -> (int8, bf16 scale)."""
        if self._has_quant_kv_i8:
            return self.quant.quantize_kv_head_int8(kv)
        abs_max = kv.abs().amax(dim=-1, keepdim=True).clamp(min=1e-6)
        scale = (abs_max / 127.0).to(torch.bfloat16)
        q = torch.round(kv.float() / scale.float()).clamp(-127, 127).to(torch.int8)
        return q.contiguous(), scale.squeeze(-1).contiguous()

    def advance_b1_decode_state_gpu(
        self,
        next_tok: torch.Tensor,
        g_token_ids: torch.Tensor,
        g_out_tokens: torch.Tensor,
        positions: torch.Tensor,
        seq_lens: torch.Tensor,
        full_slot_mapping: torch.Tensor,
        sliding_slot_mapping: torch.Tensor,
        full_block_tables: torch.Tensor,
        sliding_block_tables: torch.Tensor,
        step_u: int,
        block_size: int = 16,
        sliding_window: int = 256,
    ) -> None:
        self.ext.advance_b1_decode_state_gpu(
            next_tok,
            g_token_ids,
            g_out_tokens,
            positions,
            seq_lens,
            full_slot_mapping,
            sliding_slot_mapping,
            full_block_tables,
            sliding_block_tables,
            step_u,
            block_size,
            sliding_window,
        )

    # Experiment 2 & 3: W3A16 3-bit Split-Plane kernels & packers
    def w3a16_splitplane_gemv(
        self,
        x: torch.Tensor,
        q_lo: torch.Tensor,
        q_hi: torch.Tensor,
        scales: torch.Tensor,
        zeros: torch.Tensor,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self.ext.w3a16_splitplane_gemv_bf16(x, q_lo, q_hi, scales, zeros, out=out)

    def dequant_w3(
        self,
        q_lo: torch.Tensor,
        q_hi: torch.Tensor,
        scales: torch.Tensor,
        zeros: torch.Tensor,
    ) -> torch.Tensor:
        return self.quant.dequant_w3_splitplane_g64(q_lo, q_hi, scales, zeros, group_size=64, out_dtype=torch.bfloat16)

    def cascaded_gate_w1_compact_w3a16(
        self,
        x: torch.Tensor,
        norm_w: torch.Tensor,
        q_lo: torch.Tensor,
        q_hi: torch.Tensor,
        scales: torch.Tensor,
        zeros: torch.Tensor,
        gate_thresh: float,
        active_ids: torch.Tensor,
        active_silu: torch.Tensor,
        active_count: torch.Tensor,
        eps: float = 1e-5,
        use_poly: bool = True,
        x_norm_out: Optional[torch.Tensor] = None,
        reset_count: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.ext.cascaded_gate_w1_compact_w3a16(
            x,
            norm_w,
            q_lo,
            q_hi,
            scales,
            zeros,
            float(gate_thresh),
            active_ids,
            active_silu,
            active_count,
            eps=eps,
            use_poly=use_poly,
            x_norm_out=x_norm_out,
            reset_count=reset_count,
        )

    def conditional_w3_mul_w3a16(
        self,
        x_norm: torch.Tensor,
        active_ids: torch.Tensor,
        active_silu: torch.Tensor,
        active_count: torch.Tensor,
        q_lo: torch.Tensor,
        q_hi: torch.Tensor,
        scales: torch.Tensor,
        zeros: torch.Tensor,
        active_act: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self.ext.conditional_w3_mul_w3a16(
            x_norm,
            active_ids,
            active_silu,
            active_count,
            q_lo,
            q_hi,
            scales,
            zeros,
            active_act=active_act,
        )

    def ktransposed_sparse_w2_sandwich_residual_w3a16(
        self,
        active_ids: torch.Tensor,
        active_act: torch.Tensor,
        active_count: torch.Tensor,
        q_lo: torch.Tensor,
        q_hi: torch.Tensor,
        scales: torch.Tensor,
        zeros: torch.Tensor,
        residual: torch.Tensor,
        post_norm_w: torch.Tensor,
        eps: float = 1e-5,
        next_norm_w: Optional[torch.Tensor] = None,
        x_next_norm_out: Optional[torch.Tensor] = None,
        self_reset_count: bool = True,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self.ext.ktransposed_sparse_w2_sandwich_residual_w3a16(
            active_ids,
            active_act,
            active_count,
            q_lo,
            q_hi,
            scales,
            zeros,
            residual,
            post_norm_w,
            eps=eps,
            next_norm_w=next_norm_w,
            x_next_norm_out=x_next_norm_out,
            out=out,
            self_reset_count=self_reset_count,
        )

    # Experiment 4: BitPlane-LOP3 2-bit MSB Scout + LSB-2 Refine + W3
    def cascaded_w1_hi_scout_2bit_lop3(
        self,
        x: torch.Tensor,
        norm_w: torch.Tensor,
        w1_hi: torch.Tensor,
        scales_w1: torch.Tensor,
        zeros_w1: torch.Tensor,
        gate_thresh: float,
        active_ids: torch.Tensor,
        active_y_msb2: torch.Tensor,
        active_count: torch.Tensor,
        eps: float = 1e-5,
        use_poly: bool = True,
        x_norm_out: Optional[torch.Tensor] = None,
        reset_count: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.ext.cascaded_w1_hi_scout_2bit_lop3(
            x,
            norm_w,
            w1_hi,
            scales_w1,
            zeros_w1,
            float(gate_thresh),
            active_ids,
            active_y_msb2,
            active_count,
            eps=eps,
            use_poly=use_poly,
            x_norm_out=x_norm_out,
            reset_count=reset_count,
        )

    def fused_w1_lo_refine_w3_w4a16(
        self,
        x_norm: torch.Tensor,
        active_ids: torch.Tensor,
        active_y_msb2: torch.Tensor,
        active_count: torch.Tensor,
        w1_lo: torch.Tensor,
        scales_w1: torch.Tensor,
        qweight_w3: torch.Tensor,
        scales_w3: torch.Tensor,
        zeros_w3: torch.Tensor,
        active_act: Optional[torch.Tensor] = None,
        use_poly: bool = True,
    ) -> torch.Tensor:
        return self.ext.fused_w1_lo_refine_w3_w4a16(
            x_norm,
            active_ids,
            active_y_msb2,
            active_count,
            w1_lo,
            scales_w1,
            qweight_w3,
            scales_w3,
            zeros_w3,
            active_act=active_act,
            use_poly=use_poly,
        )

    def dequant_bitplane_w1_lop3(
        self,
        w1_hi: torch.Tensor,
        w1_lo: torch.Tensor,
        scales: torch.Tensor,
        zeros: torch.Tensor,
    ) -> torch.Tensor:
        return self.quant.dequant_bitplane_w1_lop3(w1_hi, w1_lo, scales, zeros, out_dtype=torch.bfloat16)

    # Experiment 5: Zero-loss non-MLP megakernels
    def fused_embed_rope_gather_b1(
        self,
        token_ids: torch.Tensor,
        positions: torch.Tensor,
        embed_tokens: torch.Tensor,
        full_cos: torch.Tensor,
        full_sin: torch.Tensor,
        sliding_cos: torch.Tensor,
        sliding_sin: torch.Tensor,
        out_h: Optional[torch.Tensor] = None,
        out_fcos: Optional[torch.Tensor] = None,
        out_fsin: Optional[torch.Tensor] = None,
        out_scos: Optional[torch.Tensor] = None,
        out_ssin: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.ext.fused_embed_rope_gather_b1(
            token_ids,
            positions,
            embed_tokens,
            full_cos,
            full_sin,
            sliding_cos,
            sliding_sin,
            out_h=out_h,
            out_fcos=out_fcos,
            out_fsin=out_fsin,
            out_scos=out_scos,
            out_ssin=out_ssin,
        )

    def fused_int4_gemv_2048_sandwich_residual_bf16(
        self,
        x: torch.Tensor,
        qweight: torch.Tensor,
        scales: torch.Tensor,
        zeros: torch.Tensor,
        residual: torch.Tensor,
        post_norm_w: torch.Tensor,
        eps: float = 1e-5,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self.ext.fused_int4_gemv_2048_sandwich_residual_bf16(
            x, qweight, scales, zeros, residual, post_norm_w, eps=eps, out=out
        )

    # Experiment 6: LFM3-specialized Conv-Sparse kernels
    def fused_conv_inproj_shortconv_l7_sparse_w4a16(
        self,
        x_norm: torch.Tensor,
        qweight_bcx: torch.Tensor,
        scales_bcx: torch.Tensor,
        zeros_bcx: torch.Tensor,
        conv_state: torch.Tensor,
        conv_weight: torch.Tensor,
        conv_thresh: float,
        active_ids: torch.Tensor,
        active_act: torch.Tensor,
        active_count: torch.Tensor,
        reset_count: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.ext.fused_conv_inproj_shortconv_l7_sparse_w4a16(
            x_norm,
            qweight_bcx,
            scales_bcx,
            zeros_bcx,
            conv_state,
            conv_weight,
            float(conv_thresh),
            active_ids,
            active_act,
            active_count,
            reset_count=reset_count,
        )

    def fused_conv_inproj_shortconv_l7_sparse_w3a16(
        self,
        x_norm: torch.Tensor,
        qlo_bcx: torch.Tensor,
        qhi_bcx: torch.Tensor,
        scales_bcx: torch.Tensor,
        zeros_bcx: torch.Tensor,
        conv_state: torch.Tensor,
        conv_weight: torch.Tensor,
        conv_thresh: float,
        active_ids: torch.Tensor,
        active_act: torch.Tensor,
        active_count: torch.Tensor,
        reset_count: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.ext.fused_conv_inproj_shortconv_l7_sparse_w3a16(
            x_norm,
            qlo_bcx,
            qhi_bcx,
            scales_bcx,
            zeros_bcx,
            conv_state,
            conv_weight,
            float(conv_thresh),
            active_ids,
            active_act,
            active_count,
            reset_count=reset_count,
        )

    # Experiment 7: 1-Bit Sign Scout + 3-Bit Exact Refine + Rethresh MLPs
    def cascaded_w1_sign_scout_1bit(
        self,
        x: torch.Tensor,
        norm_w: torch.Tensor,
        w1_b1: torch.Tensor,
        scales_w1: torch.Tensor,
        zeros_w1: torch.Tensor,
        scout_thresh: float,
        active_ids: torch.Tensor,
        active_y_b1: torch.Tensor,
        active_count: torch.Tensor,
        eps: float = 1e-5,
        use_poly: bool = True,
        x_norm_out: Optional[torch.Tensor] = None,
        reset_count: bool = True,
    ) -> Any:
        return self.ext.cascaded_w1_sign_scout_1bit(
            x,
            norm_w,
            w1_b1,
            scales_w1,
            zeros_w1,
            float(scout_thresh),
            active_ids,
            active_y_b1,
            active_count,
            eps=eps,
            use_poly=use_poly,
            x_norm_out=x_norm_out,
            reset_count=reset_count,
        )

    def fused_w1_r3_refine_rethresh_w3_w4a16(
        self,
        x_norm: torch.Tensor,
        active_ids: torch.Tensor,
        active_y_b1: torch.Tensor,
        active_count: torch.Tensor,
        w1_r3_lo: torch.Tensor,
        w1_r3_hi: torch.Tensor,
        scales_w1: torch.Tensor,
        qweight_w3: torch.Tensor,
        scales_w3: torch.Tensor,
        zeros_w3: torch.Tensor,
        exact_thresh: float,
        out_ids: torch.Tensor,
        out_act: torch.Tensor,
        out_count: torch.Tensor,
        use_poly: bool = True,
        reset_out_count: bool = False,
    ) -> Any:
        return self.ext.fused_w1_r3_refine_rethresh_w3_w4a16(
            x_norm,
            active_ids,
            active_y_b1,
            active_count,
            w1_r3_lo,
            w1_r3_hi,
            scales_w1,
            qweight_w3,
            scales_w3,
            zeros_w3,
            float(exact_thresh),
            out_ids,
            out_act,
            out_count,
            use_poly=use_poly,
            reset_out_count=reset_out_count,
        )

    def dequant_bitplane_w1_1bit_3bit(
        self,
        w1_b1: torch.Tensor,
        w1_r3_lo: torch.Tensor,
        w1_r3_hi: torch.Tensor,
        scales: torch.Tensor,
        zeros: torch.Tensor,
    ) -> torch.Tensor:
        return self.quant.dequant_bitplane_w1_1bit_3bit(
            w1_b1, w1_r3_lo, w1_r3_hi, scales, zeros, group_size=128, out_dtype=torch.bfloat16
        )


# ---------------------------------------------------------------------------
# Linear Weight Wrapper (BF16 or W4A16 Group-128 + Optional Block-128 Hadamard)
# ---------------------------------------------------------------------------

class FusedLinearWeight:
    """Holds either a BF16 weight (N, K) or W4A16 group-128 packed (qweight, scales, zeros).

    Supports:
    - Zero-allocation dequantization into a shared BF16 scratch buffer for B > 8 / prefill.
    - Chunked dequant-GEMM for huge matrices like 128k lm_head (zero multi-GB temp alloc!).
    - Optional Block-128 Walsh-Hadamard rotation (`use_hadamard=True`) for >0.99 cosine fidelity.
    """

    def __init__(
        self,
        weight_bf16: Optional[torch.Tensor] = None,
        qweight: Optional[torch.Tensor] = None,
        scales: Optional[torch.Tensor] = None,
        zeros: Optional[torch.Tensor] = None,
        gemv_max_batch: int = 8,
        use_hadamard: bool = False,
        q_lo: Optional[torch.Tensor] = None,
        q_hi: Optional[torch.Tensor] = None,
    ) -> None:
        self.is_w3 = q_lo is not None and q_hi is not None
        self.is_int4 = qweight is not None
        self.weight_bf16 = weight_bf16
        self.qweight = qweight
        self.q_lo = q_lo
        self.q_hi = q_hi
        self.scales = scales
        self.zeros = zeros
        self.gemv_max_batch = gemv_max_batch
        self.use_hadamard = use_hadamard
        if self.is_w3:
            self.out_features = int(q_lo.shape[0])
            self.in_features = int(q_lo.shape[1]) * 16
        elif qweight is not None:
            self.out_features = int(qweight.shape[0])
            self.in_features = int(qweight.shape[1]) * 8
        elif weight_bf16 is not None:
            self.out_features = int(weight_bf16.shape[0])
            self.in_features = int(weight_bf16.shape[1])
        else:
            self.out_features = 0
            self.in_features = 0

    @classmethod
    def from_bf16_w3(cls, weight: torch.Tensor, kb: _KernelBridge) -> "FusedLinearWeight":
        q_lo, q_hi, sc, zr = kb.quant.pack_w3_splitplane_g64(weight, group_size=64)
        return cls(weight_bf16=None, q_lo=q_lo, q_hi=q_hi, scales=sc, zeros=zr, use_hadamard=False)

    @classmethod
    def from_bf16(
        cls,
        weight: torch.Tensor,
        quantize_int4: bool,
        kb: _KernelBridge,
        use_hadamard: bool = False,
    ) -> "FusedLinearWeight":
        if quantize_int4:
            w_to_pack = kb.fwht_128(weight) if (use_hadamard and kb._has_fwht) else weight
            qw, sc, zr = kb.pack_int4(w_to_pack)
            return cls(
                weight_bf16=None,
                qweight=qw,
                scales=sc,
                zeros=zr,
                use_hadamard=(use_hadamard and kb._has_fwht),
            )
        return cls(weight_bf16=weight.contiguous(), use_hadamard=False)

    def forward(
        self,
        x: torch.Tensor,
        kb: _KernelBridge,
        scratch: Optional[torch.Tensor] = None,
        chunk_rows: int = 16384,
    ) -> torch.Tensor:
        if self.is_w3:
            if x.ndim == 2 and x.shape[0] <= self.gemv_max_batch and kb._has_w3_gemv:
                return kb.w3a16_splitplane_gemv(x, self.q_lo, self.q_hi, self.scales, self.zeros)
            w_bf16 = kb.dequant_w3(self.q_lo, self.q_hi, self.scales, self.zeros)
            return F.linear(x, w_bf16)
        if not self.is_int4:
            return F.linear(x, self.weight_bf16)

        if self.use_hadamard:
            x = kb.fwht_128(x)

        # Memory-bound GEMV regime (B <= 8)
        if x.ndim == 2 and x.shape[0] <= self.gemv_max_batch:
            return kb.int4_gemv(x, self.qweight, self.scales, self.zeros)

        # Compute-bound GEMM regime (prefill or B > 8): zero-alloc scratch dequant -> cuBLAS Tensor Core GEMM
        n_out = self.out_features
        k_in = self.in_features
        if n_out <= chunk_rows:
            out_buf = scratch[: n_out * k_in].view(n_out, k_in) if (scratch is not None and scratch.numel() >= n_out * k_in) else None
            w_bf16 = kb.dequant_int4(self.qweight, self.scales, self.zeros, out=out_buf)
            return F.linear(x, w_bf16)

        # Large matrix (e.g., 128k lm_head): chunked dequant into shared scratch buffer -> ZERO multi-GB temp alloc!
        out_shape = (*x.shape[:-1], n_out)
        out = torch.empty(out_shape, device=x.device, dtype=x.dtype)
        for start in range(0, n_out, chunk_rows):
            end = min(start + chunk_rows, n_out)
            rows = end - start
            out_buf = scratch[: rows * k_in].view(rows, k_in) if (scratch is not None and scratch.numel() >= rows * k_in) else None
            w_chunk = kb.dequant_int4(
                self.qweight[start:end], self.scales[start:end], self.zeros[start:end], out=out_buf
            )
            out[..., start:end] = F.linear(x, w_chunk)
        return out

    def forward_argmax(
        self,
        x: torch.Tensor,
        kb: _KernelBridge,
        scratch: Optional[torch.Tensor] = None,
        chunk_rows: int = 16384,
    ) -> torch.Tensor:
        """Greedy argmax projection without materializing (B, 128000) logits for W4A16!"""
        if not self.is_int4:
            return F.linear(x, self.weight_bf16).argmax(dim=-1)

        if self.use_hadamard:
            x = kb.fwht_128(x)

        # Moonshot M1: fused Split-K INT4 lm_head + online warp-argmax (zero 128k logits!)
        if x.ndim == 2 and kb._has_lm_head_argmax and x.shape[0] <= self.gemv_max_batch:
            return kb.w4a16_lm_head_argmax(x, self.qweight, self.scales, self.zeros)

        # For B > 8 (or if M1 not present): chunked dequant-GEMM + running argmax (zero 128k logits + zero 1GB temp!)
        bsz = x.shape[0]
        n_out = self.out_features
        k_in = self.in_features
        best_val = torch.full((bsz,), float("-inf"), device=x.device, dtype=torch.float32)
        best_idx = torch.zeros((bsz,), device=x.device, dtype=torch.long)
        for start in range(0, n_out, chunk_rows):
            end = min(start + chunk_rows, n_out)
            rows = end - start
            out_buf = scratch[: rows * k_in].view(rows, k_in) if (scratch is not None and scratch.numel() >= rows * k_in) else None
            w_chunk = kb.dequant_int4(
                self.qweight[start:end], self.scales[start:end], self.zeros[start:end], out=out_buf
            )
            chunk_logits = F.linear(x, w_chunk)
            c_val, c_idx = chunk_logits.max(dim=-1)
            c_val_f = c_val.float()
            better = c_val_f > best_val
            best_val = torch.where(better, c_val_f, best_val)
            best_idx = torch.where(better, c_idx + start, best_idx)
        return best_idx


# ---------------------------------------------------------------------------
# HybridPagedCacheManager (Paged KV + Sliding Recycling + Conv Pool + Prefix Cache)
# ---------------------------------------------------------------------------

@dataclass
class _PrefixCacheEntry:
    prefix_tokens: Tuple[int, ...]
    full_block_ids: List[int]
    sliding_block_ids: List[int]
    conv_snapshot: torch.Tensor  # (num_conv_layers, hidden_size, conv_L) BF16 on GPU


class HybridPagedCacheManager:
    """Hybrid Paged Block Manager for LFM3-1.7B.

    - 6 full_attention layers share a paged KV block pool: (num_full_blocks, 16, 4, 128) BF16
    - 5 sliding_attention layers share a separate paged KV block pool with block recycling:
      at most 17 active blocks per sequence (17 * 16 = 272 >= sliding_window 256).
    - Physical block 0 in BOTH pools is permanently reserved as a scratch sink block for
      padded CUDAGraph lanes so padded lanes never corrupt active sequences.
    - 13 conv layers use a compact (max_batch, 2048, 7) BF16 state pool.
    - Pre-allocates static GPU metadata tensors (block_tables, slot_mapping, seq_lens, positions)
      for zero-allocation CUDAGraph execution.
    """

    def __init__(
        self,
        config: Lfm3ModelConfig,
        max_batch: int = 64,
        max_seq_len: int = 1024,
        block_size: int = 16,
        num_full_blocks: Optional[int] = None,
        num_sliding_blocks: Optional[int] = None,
        use_int8_kv: bool = False,
        device: torch.device = torch.device("cuda"),
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        self.config = config
        self.max_batch = max_batch
        self.max_seq_len = max_seq_len
        self.block_size = block_size
        self.use_int8_kv = bool(use_int8_kv)
        self.sliding_window = config.sliding_window
        self.max_active_sliding_blocks = (self.sliding_window // block_size) + 1  # 17 blocks
        self.max_blocks_per_seq = (max_seq_len + block_size - 1) // block_size
        self.device = device
        self.dtype = dtype

        self.full_layer_indices = [i for i, t in enumerate(config.layer_types) if t == "full_attention"]
        self.sliding_layer_indices = [i for i, t in enumerate(config.layer_types) if t == "sliding_attention"]
        self.conv_layer_indices = [i for i, t in enumerate(config.layer_types) if t == "conv"]
        self.attn_layer_indices = [i for i, t in enumerate(config.layer_types) if t != "conv"]

        self.layer_to_full_idx = {l: idx for idx, l in enumerate(self.full_layer_indices)}
        self.layer_to_sliding_idx = {l: idx for idx, l in enumerate(self.sliding_layer_indices)}
        self.layer_to_conv_idx = {l: idx for idx, l in enumerate(self.conv_layer_indices)}

        # Pool sizes (+1 for reserved scratch block 0, +extra for prefix cache)
        if num_full_blocks is None:
            num_full_blocks = min(max_batch * self.max_blocks_per_seq + 64, 4096)
        if num_sliding_blocks is None:
            num_sliding_blocks = min(max_batch * (self.max_active_sliding_blocks + 1) + 64, 2048)
        self.num_full_blocks = max(num_full_blocks, 32)
        self.num_sliding_blocks = max(num_sliding_blocks, 32)

        n_kv = config.num_key_value_heads
        hd = config.head_dim

        # Allocate paged KV cache tensors on GPU (BF16 or Native INT8 2x smaller!)
        self.full_k_cache: List[torch.Tensor] = []
        self.full_v_cache: List[torch.Tensor] = []
        self.sliding_k_cache: List[torch.Tensor] = []
        self.sliding_v_cache: List[torch.Tensor] = []
        self.full_k_cache_i8: List[torch.Tensor] = []
        self.full_v_cache_i8: List[torch.Tensor] = []
        self.full_k_scales: List[torch.Tensor] = []
        self.full_v_scales: List[torch.Tensor] = []
        self.sliding_k_cache_i8: List[torch.Tensor] = []
        self.sliding_v_cache_i8: List[torch.Tensor] = []
        self.sliding_k_scales: List[torch.Tensor] = []
        self.sliding_v_scales: List[torch.Tensor] = []

        if self.use_int8_kv:
            self.full_k_cache_i8 = [
                torch.zeros((self.num_full_blocks, block_size, n_kv, hd), device=device, dtype=torch.int8)
                for _ in self.full_layer_indices
            ]
            self.full_v_cache_i8 = [
                torch.zeros((self.num_full_blocks, block_size, n_kv, hd), device=device, dtype=torch.int8)
                for _ in self.full_layer_indices
            ]
            self.full_k_scales = [
                torch.ones((self.num_full_blocks, block_size, n_kv), device=device, dtype=torch.bfloat16)
                for _ in self.full_layer_indices
            ]
            self.full_v_scales = [
                torch.ones((self.num_full_blocks, block_size, n_kv), device=device, dtype=torch.bfloat16)
                for _ in self.full_layer_indices
            ]
            self.sliding_k_cache_i8 = [
                torch.zeros((self.num_sliding_blocks, block_size, n_kv, hd), device=device, dtype=torch.int8)
                for _ in self.sliding_layer_indices
            ]
            self.sliding_v_cache_i8 = [
                torch.zeros((self.num_sliding_blocks, block_size, n_kv, hd), device=device, dtype=torch.int8)
                for _ in self.sliding_layer_indices
            ]
            self.sliding_k_scales = [
                torch.ones((self.num_sliding_blocks, block_size, n_kv), device=device, dtype=torch.bfloat16)
                for _ in self.sliding_layer_indices
            ]
            self.sliding_v_scales = [
                torch.ones((self.num_sliding_blocks, block_size, n_kv), device=device, dtype=torch.bfloat16)
                for _ in self.sliding_layer_indices
            ]
        else:
            self.full_k_cache = [
                torch.zeros((self.num_full_blocks, block_size, n_kv, hd), device=device, dtype=dtype)
                for _ in self.full_layer_indices
            ]
            self.full_v_cache = [
                torch.zeros((self.num_full_blocks, block_size, n_kv, hd), device=device, dtype=dtype)
                for _ in self.full_layer_indices
            ]
            self.sliding_k_cache = [
                torch.zeros((self.num_sliding_blocks, block_size, n_kv, hd), device=device, dtype=dtype)
                for _ in self.sliding_layer_indices
            ]
            self.sliding_v_cache = [
                torch.zeros((self.num_sliding_blocks, block_size, n_kv, hd), device=device, dtype=dtype)
                for _ in self.sliding_layer_indices
            ]

        # Compact conv state pool: 13 layers x (max_batch, 2048, 7) BF16
        self.conv_states: List[torch.Tensor] = [
            torch.zeros((max_batch, config.hidden_size, config.conv_L_cache), device=device, dtype=dtype)
            for _ in self.conv_layer_indices
        ]

        # Static GPU metadata tensors (zero-allocation for CUDAGraph decode)
        self.full_block_tables = torch.zeros((max_batch, self.max_blocks_per_seq), device=device, dtype=torch.int32)
        self.sliding_block_tables = torch.zeros((max_batch, self.max_blocks_per_seq), device=device, dtype=torch.int32)
        self.full_slot_mapping = torch.zeros((max_batch,), device=device, dtype=torch.int32)
        self.sliding_slot_mapping = torch.zeros((max_batch,), device=device, dtype=torch.int32)
        self.seq_lens = torch.zeros((max_batch,), device=device, dtype=torch.int32)
        self.positions = torch.zeros((max_batch,), device=device, dtype=torch.int32)

        # CPU-side block allocator & refcounts (block 0 is reserved scratch sink)
        self.free_full_blocks: deque[int] = deque(range(1, self.num_full_blocks))
        self.free_sliding_blocks: deque[int] = deque(range(1, self.num_sliding_blocks))
        self.full_refcounts: List[int] = [1] + [0] * (self.num_full_blocks - 1)
        self.sliding_refcounts: List[int] = [1] + [0] * (self.num_sliding_blocks - 1)

        # Per-slot bookkeeping on CPU
        self.slot_full_blocks: List[List[int]] = [[] for _ in range(max_batch)]
        self.slot_sliding_blocks: List[Dict[int, int]] = [{} for _ in range(max_batch)]
        self.slot_seq_lens: List[int] = [0] * max_batch

        # Prefix cache: maps prefix tuple (length divisible by block_size) -> _PrefixCacheEntry
        self.prefix_cache: Dict[Tuple[int, ...], _PrefixCacheEntry] = {}
        self.prefix_hits: int = 0
        self.prefix_misses: int = 0

    def reset_all(self, clear_prefix_cache: bool = True) -> None:
        """Reset all active sequences and optionally clear prefix cache."""
        for slot in range(self.max_batch):
            self.free_slot(slot)
        if clear_prefix_cache:
            self.clear_prefix_cache()
        self.full_block_tables.zero_()
        self.sliding_block_tables.zero_()
        self.full_slot_mapping.zero_()
        self.sliding_slot_mapping.zero_()
        self.seq_lens.zero_()
        self.positions.zero_()
        for cs in self.conv_states:
            cs.zero_()

    def clear_prefix_cache(self) -> None:
        for entry in self.prefix_cache.values():
            for blk in entry.full_block_ids:
                self._dec_full_ref(blk)
            for blk in entry.sliding_block_ids:
                self._dec_sliding_ref(blk)
        self.prefix_cache.clear()

    def _alloc_full_block(self) -> int:
        if not self.free_full_blocks:
            raise RuntimeError("HybridPagedCacheManager: out of full-attention KV blocks!")
        blk = self.free_full_blocks.popleft()
        self.full_refcounts[blk] = 1
        return blk

    def _alloc_sliding_block(self) -> int:
        if not self.free_sliding_blocks:
            raise RuntimeError("HybridPagedCacheManager: out of sliding-attention KV blocks!")
        blk = self.free_sliding_blocks.popleft()
        self.sliding_refcounts[blk] = 1
        return blk

    def _dec_full_ref(self, blk: int) -> None:
        if blk <= 0:
            return
        self.full_refcounts[blk] -= 1
        if self.full_refcounts[blk] <= 0:
            self.full_refcounts[blk] = 0
            self.free_full_blocks.append(blk)

    def _dec_sliding_ref(self, blk: int) -> None:
        if blk <= 0:
            return
        self.sliding_refcounts[blk] -= 1
        if self.sliding_refcounts[blk] <= 0:
            self.sliding_refcounts[blk] = 0
            self.free_sliding_blocks.append(blk)

    def free_slot(self, slot: int) -> None:
        for blk in self.slot_full_blocks[slot]:
            self._dec_full_ref(blk)
        self.slot_full_blocks[slot].clear()
        for blk in self.slot_sliding_blocks[slot].values():
            self._dec_sliding_ref(blk)
        self.slot_sliding_blocks[slot].clear()
        self.slot_seq_lens[slot] = 0
        self.full_block_tables[slot].zero_()
        self.sliding_block_tables[slot].zero_()
        self.seq_lens[slot] = 0
        self.positions[slot] = 0
        for cs in self.conv_states:
            cs[slot].zero_()

    def swap_slots(self, dst_slot: int, src_slot: int) -> None:
        """Move active sequence from src_slot into empty dst_slot (for CUDAGraph batch compaction)."""
        if dst_slot == src_slot:
            return
        self.free_slot(dst_slot)
        self.slot_full_blocks[dst_slot] = self.slot_full_blocks[src_slot]
        self.slot_full_blocks[src_slot] = []
        self.slot_sliding_blocks[dst_slot] = self.slot_sliding_blocks[src_slot]
        self.slot_sliding_blocks[src_slot] = {}
        self.slot_seq_lens[dst_slot] = self.slot_seq_lens[src_slot]
        self.slot_seq_lens[src_slot] = 0

        self.full_block_tables[dst_slot].copy_(self.full_block_tables[src_slot])
        self.sliding_block_tables[dst_slot].copy_(self.sliding_block_tables[src_slot])
        self.full_block_tables[src_slot].zero_()
        self.sliding_block_tables[src_slot].zero_()
        self.seq_lens[dst_slot] = self.seq_lens[src_slot]
        self.positions[dst_slot] = self.positions[src_slot]
        self.seq_lens[src_slot] = 0
        self.positions[src_slot] = 0

        for cs in self.conv_states:
            cs[dst_slot].copy_(cs[src_slot])
            cs[src_slot].zero_()

    def match_prefix(self, token_ids: Sequence[int]) -> Tuple[int, Optional[_PrefixCacheEntry]]:
        """Find longest block-aligned cached prefix for token_ids."""
        n = len(token_ids)
        # Keep at least 1 token uncached so prefill produces the next-token logits cleanly
        max_aligned = ((n - 1) // self.block_size) * self.block_size
        for plen in range(max_aligned, 0, -self.block_size):
            key = tuple(token_ids[:plen])
            entry = self.prefix_cache.get(key)
            if entry is not None:
                self.prefix_hits += 1
                return plen, entry
        self.prefix_misses += 1
        return 0, None

    def attach_prefix(self, slot: int, entry: _PrefixCacheEntry) -> int:
        """Attach a cached prefix to `slot` with zero-copy KV block sharing + conv snapshot restore."""
        self.free_slot(slot)
        plen = len(entry.prefix_tokens)
        n_blocks = plen // self.block_size
        assert len(entry.full_block_ids) == n_blocks

        # Share full KV blocks
        for lb, phys in enumerate(entry.full_block_ids):
            self.full_refcounts[phys] += 1
            self.slot_full_blocks[slot].append(phys)
            self.full_block_tables[slot, lb] = phys

        # Share sliding KV blocks (only last active blocks needed)
        start_lb = max(0, n_blocks - self.max_active_sliding_blocks)
        for idx, lb in enumerate(range(start_lb, n_blocks)):
            phys = entry.sliding_block_ids[idx]
            self.sliding_refcounts[phys] += 1
            self.slot_sliding_blocks[slot][lb] = phys
            self.sliding_block_tables[slot, lb] = phys

        # Restore conv states
        for c_idx, cs in enumerate(self.conv_states):
            cs[slot].copy_(entry.conv_snapshot[c_idx])

        self.slot_seq_lens[slot] = plen
        self.seq_lens[slot] = plen
        self.positions[slot] = max(0, plen - 1)
        return plen

    def save_prefix(self, slot: int, token_ids: Sequence[int]) -> None:
        """Save the longest block-aligned prefix of `slot` into the prefix cache."""
        plen = ((len(token_ids) - 1) // self.block_size) * self.block_size
        if plen <= 0:
            return
        key = tuple(token_ids[:plen])
        if key in self.prefix_cache:
            return
        n_blocks = plen // self.block_size
        if len(self.slot_full_blocks[slot]) < n_blocks:
            return

        full_blks = list(self.slot_full_blocks[slot][:n_blocks])
        for b in full_blks:
            self.full_refcounts[b] += 1

        start_lb = max(0, n_blocks - self.max_active_sliding_blocks)
        slid_blks: List[int] = []
        for lb in range(start_lb, n_blocks):
            phys = self.slot_sliding_blocks[slot].get(lb, 0)
            if phys <= 0:
                # Roll back full refs if sliding block was already evicted
                for b in full_blks:
                    self._dec_full_ref(b)
                return
            slid_blks.append(phys)
        for b in slid_blks:
            self.sliding_refcounts[b] += 1

        conv_snap = torch.stack([cs[slot].clone() for cs in self.conv_states], dim=0)
        self.prefix_cache[key] = _PrefixCacheEntry(
            prefix_tokens=key,
            full_block_ids=full_blks,
            sliding_block_ids=slid_blks,
            conv_snapshot=conv_snap,
        )

    def allocate_prefill_tokens(self, slot: int, num_new_tokens: int) -> Tuple[List[int], List[int], int]:
        """Allocate KV blocks for `num_new_tokens` starting at `start_pos = slot_seq_lens[slot]`.

        Returns (full_slots, sliding_slots, start_pos).
        """
        start_pos = self.slot_seq_lens[slot]
        end_pos = start_pos + num_new_tokens
        if end_pos > self.max_seq_len:
            raise ValueError(f"Sequence length {end_pos} exceeds max_seq_len={self.max_seq_len}")

        full_slots: List[int] = []
        sliding_slots: List[int] = []

        for pos in range(start_pos, end_pos):
            lb = pos // self.block_size
            off = pos % self.block_size

            # Full attention block
            while len(self.slot_full_blocks[slot]) <= lb:
                phys = self._alloc_full_block()
                self.slot_full_blocks[slot].append(phys)
                self.full_block_tables[slot, len(self.slot_full_blocks[slot]) - 1] = phys
            full_phys = self.slot_full_blocks[slot][lb]
            full_slots.append(full_phys * self.block_size + off)

            # Sliding attention block with recycling (max 17 active blocks per seq)
            if lb not in self.slot_sliding_blocks[slot]:
                # Recycle evicted oldest block if beyond window
                evict_lb = lb - self.max_active_sliding_blocks
                if evict_lb in self.slot_sliding_blocks[slot]:
                    old_phys = self.slot_sliding_blocks[slot].pop(evict_lb)
                    self._dec_sliding_ref(old_phys)
                    self.sliding_block_tables[slot, evict_lb] = 0
                slid_phys = self._alloc_sliding_block()
                self.slot_sliding_blocks[slot][lb] = slid_phys
                self.sliding_block_tables[slot, lb] = slid_phys
            slid_phys = self.slot_sliding_blocks[slot][lb]
            sliding_slots.append(slid_phys * self.block_size + off)

        self.slot_seq_lens[slot] = end_pos
        self.seq_lens[slot] = end_pos
        self.positions[slot] = end_pos - 1
        return full_slots, sliding_slots, start_pos

    def prepare_decode_step(self, active_slots: Sequence[int], pad_to_batch: int) -> None:
        """Advance slot metadata by 1 decode token for each active slot & fill padded lanes with block 0."""
        f_slots = [0] * pad_to_batch
        s_slots = [0] * pad_to_batch
        pos_list = [0] * pad_to_batch
        len_list = [1] * pad_to_batch

        for b_idx, slot in enumerate(active_slots):
            pos = self.slot_seq_lens[slot]
            if pos >= self.max_seq_len:
                raise ValueError(f"Decode position {pos} exceeds max_seq_len={self.max_seq_len}")
            lb = pos // self.block_size
            off = pos % self.block_size

            # Full attention block allocation
            if len(self.slot_full_blocks[slot]) <= lb:
                phys = self._alloc_full_block()
                self.slot_full_blocks[slot].append(phys)
                self.full_block_tables[slot, lb] = phys
            full_phys = self.slot_full_blocks[slot][lb]
            f_slots[b_idx] = full_phys * self.block_size + off

            # Sliding attention block allocation + recycling (capped at 17 active blocks!)
            if lb not in self.slot_sliding_blocks[slot]:
                evict_lb = lb - self.max_active_sliding_blocks
                if evict_lb in self.slot_sliding_blocks[slot]:
                    old_phys = self.slot_sliding_blocks[slot].pop(evict_lb)
                    self._dec_sliding_ref(old_phys)
                    self.sliding_block_tables[slot, evict_lb] = 0
                slid_phys = self._alloc_sliding_block()
                self.slot_sliding_blocks[slot][lb] = slid_phys
                self.sliding_block_tables[slot, lb] = slid_phys
            slid_phys = self.slot_sliding_blocks[slot][lb]
            s_slots[b_idx] = slid_phys * self.block_size + off

            self.slot_seq_lens[slot] = pos + 1
            pos_list[b_idx] = pos
            len_list[b_idx] = pos + 1

        # Single fast host->device copy into static buffers
        self.full_slot_mapping[:pad_to_batch].copy_(
            torch.tensor(f_slots, dtype=torch.int32, device=self.device), non_blocking=True
        )
        self.sliding_slot_mapping[:pad_to_batch].copy_(
            torch.tensor(s_slots, dtype=torch.int32, device=self.device), non_blocking=True
        )
        self.positions[:pad_to_batch].copy_(
            torch.tensor(pos_list, dtype=torch.int32, device=self.device), non_blocking=True
        )
        self.seq_lens[:pad_to_batch].copy_(
            torch.tensor(len_list, dtype=torch.int32, device=self.device), non_blocking=True
        )

    def preallocate_decode_blocks(self, slot: int, num_new_tokens: int) -> None:
        """Pre-allocate all full & sliding KV blocks for `num_new_tokens` future decode steps on `slot`.

        Also initializes GPU metadata (`positions`, `seq_lens`, `full_slot_mapping`, `sliding_slot_mapping`)
        for the FIRST decode step (`pos = slot_seq_lens[slot]`) so an unrolled GPU-feedback CUDAGraph
        can execute `num_new_tokens` steps with ZERO Python overhead!
        """
        start_pos = self.slot_seq_lens[slot]
        end_pos = start_pos + num_new_tokens + 1  # +1 safety margin for post-final-step lookahead
        if end_pos > self.max_seq_len:
            end_pos = self.max_seq_len

        start_lb = start_pos // self.block_size
        end_lb = (end_pos - 1) // self.block_size

        for lb in range(start_lb, end_lb + 1):
            while len(self.slot_full_blocks[slot]) <= lb:
                phys = self._alloc_full_block()
                self.slot_full_blocks[slot].append(phys)
                self.full_block_tables[slot, len(self.slot_full_blocks[slot]) - 1] = phys
            if lb not in self.slot_sliding_blocks[slot]:
                slid_phys = self._alloc_sliding_block()
                self.slot_sliding_blocks[slot][lb] = slid_phys
                self.sliding_block_tables[slot, lb] = slid_phys

        # Seed GPU metadata for the first decode step (pos = start_pos)
        off = start_pos % self.block_size
        full_slot_0 = self.slot_full_blocks[slot][start_lb] * self.block_size + off
        slid_slot_0 = self.slot_sliding_blocks[slot][start_lb] * self.block_size + off
        self.positions[slot] = start_pos
        self.seq_lens[slot] = start_pos + 1
        self.full_slot_mapping[slot] = full_slot_0
        self.sliding_slot_mapping[slot] = slid_slot_0

    def rollback_slot(self, slot: int, new_seq_len: int) -> None:
        """Roll back a sequence length (used by speculative decoding rejection)."""
        old_len = self.slot_seq_lens[slot]
        if new_seq_len >= old_len:
            return
        keep_blocks = (new_seq_len + self.block_size - 1) // self.block_size
        while len(self.slot_full_blocks[slot]) > keep_blocks:
            phys = self.slot_full_blocks[slot].pop()
            self._dec_full_ref(phys)
            self.full_block_tables[slot, len(self.slot_full_blocks[slot])] = 0
        for lb in list(self.slot_sliding_blocks[slot].keys()):
            if lb >= keep_blocks:
                phys = self.slot_sliding_blocks[slot].pop(lb)
                self._dec_sliding_ref(phys)
                self.sliding_block_tables[slot, lb] = 0
        self.slot_seq_lens[slot] = new_seq_len
        self.seq_lens[slot] = new_seq_len
        self.positions[slot] = max(0, new_seq_len - 1)


# ---------------------------------------------------------------------------
# Layer Containers
# ---------------------------------------------------------------------------

@dataclass
class _E8PWeights:
    codes: torch.Tensor              # (N, K // 8) uint8 or int32 E8 lattice codes
    scales: torch.Tensor             # (N, K // 128) or (N, K // 8) BF16
    lut_256: torch.Tensor            # (256, 8) BF16/float32 E8 codebook


@dataclass
class _CoarseToFineLMHead:
    v_proj: torch.Tensor             # (2048, rank) BF16
    u_qweight: torch.Tensor          # packed INT4 (vocab, rank//8)
    u_scales: torch.Tensor
    u_zeros: torch.Tensor
    full_qweight: torch.Tensor       # packed INT4 (vocab, 2048//8)
    full_scales: torch.Tensor
    full_zeros: torch.Tensor
    perm_ids: Optional[torch.Tensor] = None  # optional stride-256 permutation map (vocab,) int32


@dataclass
class _CascadedMLPWeights:
    """Wave 4 Alien #2: Separate W1, W3 (W4A16) + K-Transposed W2_T (7680 x 2048 coalesced INT4)."""
    w1_qw: torch.Tensor
    w1_sc: torch.Tensor
    w1_zr: torch.Tensor
    w3_qw: torch.Tensor
    w3_sc: torch.Tensor
    w3_zr: torch.Tensor
    w2_t_qw: torch.Tensor
    w2_t_sc: torch.Tensor
    w2_t_zr: torch.Tensor


@dataclass
class _BitplaneMLPWeights:
    """Wave 6 Alien #4: Bitplane-Split W1 (MSB-2 + LSB-2) + W3 (INT4) + K-Transposed W2_T (INT4)."""
    w1_hi_q2: torch.Tensor
    w1_lo_q2: torch.Tensor
    w1_sc: torch.Tensor
    w1_zr: torch.Tensor
    w3_qw: torch.Tensor
    w3_sc: torch.Tensor
    w3_zr: torch.Tensor
    w2_t_qw: torch.Tensor
    w2_t_sc: torch.Tensor
    w2_t_zr: torch.Tensor


@dataclass
class _W3CascadedMLPWeights:
    """Experiment 2 & 3: W3A16 3-bit Split-Plane group-64 W1, W3, and K-Transposed W2_T."""
    w1_qlo: torch.Tensor
    w1_qhi: torch.Tensor
    w1_sc: torch.Tensor
    w1_zr: torch.Tensor
    w3_qlo: torch.Tensor
    w3_qhi: torch.Tensor
    w3_sc: torch.Tensor
    w3_zr: torch.Tensor
    w2t_qlo: torch.Tensor
    w2t_qhi: torch.Tensor
    w2t_sc: torch.Tensor
    w2t_zr: torch.Tensor


@dataclass
class _BitplaneLop3MLPWeights:
    """Experiment 4: LOP3 BitPlane-Split W1 (2-bit hi + 2-bit lo) + W3 (INT4) + K-Transposed W2_T (INT4)."""
    w1_hi: torch.Tensor
    w1_lo: torch.Tensor
    w1_sc: torch.Tensor
    w1_zr: torch.Tensor
    w3_qw: torch.Tensor
    w3_sc: torch.Tensor
    w3_zr: torch.Tensor
    w2_t_qw: torch.Tensor
    w2_t_sc: torch.Tensor
    w2_t_zr: torch.Tensor


@dataclass
class _Bitplane1b3bMLPWeights:
    """Experiment 7: 1-Bit Sign Scout + 3-Bit Exact Refine W1 + W3 (INT4) + K-Transposed W2_T (INT4)."""
    w1_b1: torch.Tensor
    w1_r3_lo: torch.Tensor
    w1_r3_hi: torch.Tensor
    w1_sc: torch.Tensor
    w1_zr: torch.Tensor
    w3_qw: torch.Tensor
    w3_sc: torch.Tensor
    w3_zr: torch.Tensor
    w2_t_qw: torch.Tensor
    w2_t_sc: torch.Tensor
    w2_t_zr: torch.Tensor


@dataclass
class _ConvLayerWeights:
    operator_norm: torch.Tensor
    post_operator_norm: torch.Tensor
    ffn_norm: torch.Tensor
    post_ffn_norm: torch.Tensor
    in_proj: FusedLinearWeight       # (6144, 2048) standard or interleaved bcx (W4A16 or W3A16)
    conv_weight: torch.Tensor        # (2048, 7) BF16
    out_proj: Optional[FusedLinearWeight]  # (2048, 2048) — None on v9 sparse-conv layers
    w13: Optional[FusedLinearWeight] # (15360, 2048) — None on cascaded/bitplane/w3 layers
    w2: Optional[FusedLinearWeight]  # (2048, 7680)  — None on cascaded/bitplane/w3 layers
    in_proj_interleaved: bool = False
    w13_e8p: Optional[_E8PWeights] = None
    use_sparse_w2: bool = False
    cascaded_mlp: Optional[_CascadedMLPWeights] = None
    bitplane_mlp: Optional[_BitplaneMLPWeights] = None
    w3_cascaded_mlp: Optional[_W3CascadedMLPWeights] = None
    bitplane_lop3_mlp: Optional[_BitplaneLop3MLPWeights] = None
    bitplane_1b3b_mlp: Optional[_Bitplane1b3bMLPWeights] = None
    out_proj_t_qw: Optional[torch.Tensor] = None
    out_proj_t_sc: Optional[torch.Tensor] = None
    out_proj_t_zr: Optional[torch.Tensor] = None


@dataclass
class _AttnLayerWeights:
    layer_type: str                  # "full_attention" or "sliding_attention"
    operator_norm: torch.Tensor
    post_operator_norm: torch.Tensor
    ffn_norm: torch.Tensor
    post_ffn_norm: torch.Tensor
    qkvg: FusedLinearWeight          # (3088, 2048)
    o_proj: FusedLinearWeight        # (2048, 2048)
    q_norm: torch.Tensor             # (128,)
    k_norm: torch.Tensor             # (128,)
    w13: Optional[FusedLinearWeight] # (15360, 2048) — None on cascaded/bitplane/w3 layers
    w2: Optional[FusedLinearWeight]  # (2048, 7680)  — None on cascaded/bitplane/w3 layers
    w13_e8p: Optional[_E8PWeights] = None
    use_sparse_w2: bool = False
    cascaded_mlp: Optional[_CascadedMLPWeights] = None
    bitplane_mlp: Optional[_BitplaneMLPWeights] = None
    w3_cascaded_mlp: Optional[_W3CascadedMLPWeights] = None
    bitplane_lop3_mlp: Optional[_BitplaneLop3MLPWeights] = None
    bitplane_1b3b_mlp: Optional[_Bitplane1b3bMLPWeights] = None


@dataclass
class _CUDAGraphBucket:
    batch_size: int
    graph: torch.cuda.CUDAGraph
    token_ids: torch.Tensor          # (B,) int64
    next_tokens: torch.Tensor        # (B,) int64
    logits: Optional[torch.Tensor] = None  # None when fused lm_head_argmax skips 128k logits!


@dataclass
class _UnrolledB1GraphBucket:
    """Zero-Python U-step Autonomous GPU-Feedback B=1 CUDAGraph."""
    unroll: int
    graph: torch.cuda.CUDAGraph
    token_ids: torch.Tensor          # (1,) int64 — seeded before replay, updated in-place on GPU
    out_tokens: torch.Tensor         # (unroll,) int64 — collects all U generated tokens on GPU


@dataclass
class _VerifyGraphBucket:
    """CUDAGraph for M-token parallel speculative verify on slot 0 (zero replay on rejection!)."""
    num_tokens: int                  # M = 1 + draft_k (4 or 5)
    graph: torch.cuda.CUDAGraph
    token_ids: torch.Tensor          # (M,) int64
    positions: torch.Tensor          # (M,) int32
    seq_lens: torch.Tensor           # (M,) int32
    full_slots: torch.Tensor         # (M,) int32
    slid_slots: torch.Tensor         # (M,) int32
    full_bt: torch.Tensor            # (M, max_blocks) int32
    slid_bt: torch.Tensor            # (M, max_blocks) int32
    conv_history: List[torch.Tensor] # 13 x (M, 2048, 7) BF16 snapshots for O(1) rollback
    next_tokens: torch.Tensor        # (M,) int64


@dataclass
class _DraftGraphBucket:
    """Wave 5B: Zero-Extra-Weight Layer-Skip B=1 Self-Drafter CUDAGraph (6 layers + C2F-128)."""
    draft_layers: List[int]
    draft_conv_map: Dict[int, int]   # main_conv_idx -> local draft_conv_states index
    draft_conv_states: List[torch.Tensor]  # len(draft_conv_map) x (1, 2048, 7) BF16
    graph: torch.cuda.CUDAGraph
    token_id: torch.Tensor           # (1,) int64
    position: torch.Tensor           # (1,) int32
    seq_len: torch.Tensor            # (1,) int32
    full_slot: torch.Tensor          # (1,) int32
    slid_slot: torch.Tensor          # (1,) int32
    next_token: torch.Tensor         # (1,) int64


# ---------------------------------------------------------------------------
# Continuous Batching Scheduler
# ---------------------------------------------------------------------------

@dataclass
class RequestState:
    req_id: int
    prompt_ids: List[int]
    max_new_tokens: int
    eos_token_id: Optional[int] = None
    ignore_eos: bool = False
    generated_ids: List[int] = field(default_factory=list)
    slot_idx: int = -1
    finished: bool = False
    submit_time: float = field(default_factory=time.perf_counter)
    first_token_time: Optional[float] = None
    finish_time: Optional[float] = None


class ContinuousBatchScheduler:
    """vLLM-style Continuous Batching Scheduler with Automatic Prefix Caching and Slot Compaction."""

    def __init__(
        self,
        engine: "PolyInferEngine",
        max_batch: int = 64,
        enable_prefix_caching: bool = True,
    ) -> None:
        self.engine = engine
        self.max_batch = min(max_batch, engine.max_batch)
        self.enable_prefix_caching = enable_prefix_caching
        self.waiting: deque[RequestState] = deque()
        self.running: List[RequestState] = []
        self.completed: Dict[int, RequestState] = {}
        self._next_req_id = 0

    def add_request(
        self,
        prompt_ids: Sequence[int],
        max_new_tokens: int = 64,
        eos_token_id: Optional[int] = None,
        ignore_eos: bool = False,
    ) -> int:
        req_id = self._next_req_id
        self._next_req_id += 1
        req = RequestState(
            req_id=req_id,
            prompt_ids=list(prompt_ids),
            max_new_tokens=max_new_tokens,
            eos_token_id=eos_token_id if eos_token_id is not None else self.engine.config.eos_token_id,
            ignore_eos=ignore_eos,
        )
        self.waiting.append(req)
        return req_id

    def has_pending(self) -> bool:
        return bool(self.waiting or self.running)

    @torch.inference_mode()
    def step(self) -> List[RequestState]:
        """Run one scheduler iteration: admit waiting requests (with prefix cache), then 1 CUDAGraph decode step."""
        newly_finished: List[RequestState] = []

        # 1. Admission: fill free contiguous slots up to max_batch
        while self.waiting and len(self.running) < self.max_batch:
            req = self.waiting.popleft()
            slot = len(self.running)
            req.slot_idx = slot
            first_tok = self.engine.prefill_single(
                req.prompt_ids,
                slot=slot,
                use_prefix_cache=self.enable_prefix_caching,
            )
            req.first_token_time = time.perf_counter()
            req.generated_ids.append(first_tok)
            if len(req.generated_ids) >= req.max_new_tokens or (
                not req.ignore_eos and req.eos_token_id is not None and first_tok == req.eos_token_id
            ):
                req.finished = True
                req.finish_time = req.first_token_time
                self.engine.cache.free_slot(slot)
                self.completed[req.req_id] = req
                newly_finished.append(req)
            else:
                self.running.append(req)

        if not self.running:
            return newly_finished

        # 2. Decode step for all running requests using smallest CUDAGraph bucket >= B_act
        b_act = len(self.running)
        last_tokens = [r.generated_ids[-1] for r in self.running]
        active_slots = [r.slot_idx for r in self.running]
        next_tokens = self.engine.decode_step_slots(last_tokens, active_slots)

        now = time.perf_counter()
        still_running: List[RequestState] = []
        finished_slots: List[int] = []
        for idx, req in enumerate(self.running):
            tok = int(next_tokens[idx])
            req.generated_ids.append(tok)
            if len(req.generated_ids) >= req.max_new_tokens or (
                not req.ignore_eos and req.eos_token_id is not None and tok == req.eos_token_id
            ):
                req.finished = True
                req.finish_time = now
                self.completed[req.req_id] = req
                newly_finished.append(req)
                finished_slots.append(req.slot_idx)
            else:
                still_running.append(req)

        # 3. Free finished slots & compact running slots to 0..len(still_running)-1
        if finished_slots:
            for s in finished_slots:
                self.engine.cache.free_slot(s)
            # Re-pack remaining running requests into contiguous slots 0..K-1
            for new_slot, req in enumerate(still_running):
                if req.slot_idx != new_slot:
                    self.engine.cache.swap_slots(new_slot, req.slot_idx)
                    req.slot_idx = new_slot
            self.running = still_running

        return newly_finished

    def run_all(self) -> List[RequestState]:
        while self.has_pending():
            self.step()
        return [self.completed[i] for i in sorted(self.completed.keys())]


# ---------------------------------------------------------------------------
# PolyInferEngine
# ---------------------------------------------------------------------------

def _resolve_model_dir(model_path: str) -> Path:
    """Resolve local snapshot directory for LiquidAI/LFM3-1.7B in E:\\hf_cache."""
    p = Path(model_path)
    if p.exists() and (p / "config.json").exists():
        return p
    # Check standard HF hub cache layout under HF_HOME
    hf_cache = Path(os.environ.get("HF_HUB_CACHE", r"E:\hf_cache\hub"))
    repo_folder = "models--" + model_path.replace("/", "--")
    snaps_dir = hf_cache / repo_folder / "snapshots"
    if snaps_dir.exists():
        snaps = sorted([d for d in snaps_dir.iterdir() if d.is_dir()], key=lambda d: d.stat().st_mtime, reverse=True)
        for s in snaps:
            if (s / "config.json").exists():
                return s
    from huggingface_hub import snapshot_download
    local_dir = snapshot_download(model_path, cache_dir=str(hf_cache))
    return Path(local_dir)


def _build_rope_tables(
    head_dim: int,
    max_seq_len: int,
    rope_theta: float,
    partial_rotary_factor: float,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Exact LFM3 zero-tail partial RoPE cos/sin tables (max_seq_len, head_dim) float32."""
    rope_angles = int(partial_rotary_factor * head_dim) // 2
    inv_freq = 1.0 / (rope_theta ** (torch.arange(0, 2 * rope_angles, 2, dtype=torch.float32) / head_dim))
    if rope_angles < head_dim // 2:
        inv_freq = torch.cat([inv_freq, torch.zeros(head_dim // 2 - rope_angles, dtype=torch.float32)])
    positions = torch.arange(max_seq_len, dtype=torch.float32)
    freqs = torch.outer(positions, inv_freq)  # (max_seq_len, head_dim // 2)
    emb = torch.cat([freqs, freqs], dim=-1)   # (max_seq_len, head_dim)
    return emb.cos().to(device=device, dtype=torch.float32).contiguous(), emb.sin().to(device=device, dtype=torch.float32).contiguous()


class PolyInferEngine:
    """High-Concurrency Hybrid Inference Engine for LiquidAI/LFM3-1.7B.

    Supported modes:
    - "bf16_megakernel": Exact BF16 weights + fused NVRTC kernels + fused W13/QKVGate + CUDAGraph pool.
    - "w4a16_megakernel": W4A16 group-128 packed weights (24 layers + lm_head) + INT4 GEMV / dequant GEMM
                          + polynomial SwiGLU + CUDAGraph pool.
    - "w4a16_speculative": Wraps w4a16_megakernel with lossless SpeculativeDecoder for B=1 latency.
    - "alien_w4a16": Wave 3 B=1 alien stack (LOP3 28-SM kernels + fused conv in_proj+shortconv L=7
                     + fused RMSNorm+W13+PolySwiGLU + coarse-to-fine 45us lm_head + L2 pinning + CUDAGraph).
    - "alien_e8p_sparse": Wave 3 B=1 beyond-W4A16 stack (2-bit E8P lattice W13 + dynamic sparse W2
                          on inner layers 1..22 + alien_w4a16 on layers 0 & 23 + CUDAGraph).
    - "alien_speculative": Wave 3 lossless B=1 speculative decoding with CUDAGraph M=5 parallel verify
                           using batched INT4 GEMV + zero-replay conv_history rollback!
    """

    VALID_MODES = (
        "bf16_megakernel",
        "w4a16_megakernel",
        "w4a16_speculative",
        "alien_w4a16",
        "alien_e8p_sparse",
        "alien_speculative",
        "alien_v4_cascaded",
        "alien_v4_cascaded_spec",
        "alien_v5_self_spec",
        "alien_v6_bitplane_w4a8",
        "alien_v6_hybrid_cascaded",
        "alien_v6_w4a8_spec",
        "alien_v7_w3_cascaded",
        "alien_v7_w3_full_cached",
        "alien_v8_bitplane_lop3",
        "alien_v9_lfm3_conv_sparse",
        "alien_v9_lfm3_ultra",
    )

    def __init__(
        self,
        model_path: str = "LiquidAI/LFM3-1.7B",
        mode: str = "bf16_megakernel",
        max_batch: int = 64,
        max_seq_len: int = 1024,
        graph_batch_sizes: Sequence[int] = (1, 4, 16, 32, 64),
        use_custom_kernels: bool = True,
        use_poly_swiglu: Optional[bool] = None,
        use_hadamard_w4a16: Optional[bool] = None,
        sparse_w2_thresh: float = 0.03,
        cascaded_gate_thresh: float = 0.15,
        outer_gate_thresh: float = 0.06,
        scout_1bit_thresh: float = 0.10,
        conv_keep_frac: Optional[float] = None,
        target_keep_frac: float = 0.42,
        coarse_lm_rank: int = 128,
        draft_target_layers: int = 6,
        use_int8_kv: Optional[bool] = None,
        device: str = "cuda",
    ) -> None:
        if mode not in self.VALID_MODES:
            raise ValueError(f"Unsupported mode: {mode}. Valid: {self.VALID_MODES}")

        self.mode = mode
        self.is_v9_ultra = mode == "alien_v9_lfm3_ultra"
        self.is_v9_conv_sparse = mode in ("alien_v9_lfm3_conv_sparse", "alien_v9_lfm3_ultra")
        self.is_v8_bp_lop3 = mode in ("alien_v8_bitplane_lop3", "alien_v9_lfm3_conv_sparse", "alien_v9_lfm3_ultra")
        self.is_v7_w3 = mode in ("alien_v7_w3_cascaded", "alien_v7_w3_full_cached")
        self.is_v7_w3_full = mode == "alien_v7_w3_full_cached"
        self.is_v6 = mode in ("alien_v6_bitplane_w4a8", "alien_v6_hybrid_cascaded", "alien_v6_w4a8_spec")
        self.is_bitplane = mode == "alien_v6_bitplane_w4a8"
        self.is_hybrid_cascaded = mode == "alien_v6_hybrid_cascaded"
        # Full W4A8 (K=2048 + K=7680) only for bitplane mode; hybrid_cascaded & w4a8_spec use LOP3 on K=2048 and __dp4a ONLY on W2 (K=7680)!
        self.is_w4a8 = mode == "alien_v6_bitplane_w4a8"
        self.is_w4a8_w2_only = mode in ("alien_v6_hybrid_cascaded", "alien_v6_w4a8_spec")
        self.is_alien = mode in (
            "alien_w4a16",
            "alien_e8p_sparse",
            "alien_speculative",
            "alien_v4_cascaded",
            "alien_v4_cascaded_spec",
            "alien_v5_self_spec",
            "alien_v6_bitplane_w4a8",
            "alien_v6_hybrid_cascaded",
            "alien_v6_w4a8_spec",
            "alien_v7_w3_cascaded",
            "alien_v7_w3_full_cached",
            "alien_v8_bitplane_lop3",
            "alien_v9_lfm3_conv_sparse",
            "alien_v9_lfm3_ultra",
        )
        self.is_e8p_sparse = mode == "alien_e8p_sparse"
        self.is_cascaded = mode in (
            "alien_v4_cascaded",
            "alien_v4_cascaded_spec",
            "alien_v5_self_spec",
            "alien_v6_hybrid_cascaded",
        )
        self.is_w4a16 = mode != "bf16_megakernel"
        self.use_int8_kv = (self.is_v6 or self.is_v7_w3 or self.is_v8_bp_lop3) if use_int8_kv is None else bool(use_int8_kv)
        self.outer_gate_thresh = float(outer_gate_thresh)
        self.scout_1bit_thresh = float(scout_1bit_thresh)
        # Default conv_keep_frac: 0.50 for ultra (crystal-clear English), 0.35 for conv_sparse
        if conv_keep_frac is None:
            self.conv_keep_frac = 0.50 if self.is_v9_ultra else 0.35
        else:
            self.conv_keep_frac = float(conv_keep_frac)
        self.target_keep_frac = float(target_keep_frac)
        self.draft_target_layers = int(draft_target_layers)
        self.use_poly_swiglu = self.is_w4a16 if use_poly_swiglu is None else use_poly_swiglu
        # Default Hadamard OFF in alien_* modes (saves 48 PyTorch matmul launches -> ~0.60 ms/tok!)
        if use_hadamard_w4a16 is None:
            self.use_hadamard_w4a16 = self.is_w4a16 and (not self.is_alien)
        else:
            self.use_hadamard_w4a16 = self.is_w4a16 and use_hadamard_w4a16
        self.sparse_w2_thresh = float(sparse_w2_thresh)
        self.cascaded_gate_thresh = float(cascaded_gate_thresh)
        self.coarse_lm_rank = int(coarse_lm_rank)
        self.max_batch = max_batch
        self.max_seq_len = max_seq_len
        self.device = torch.device(device)
        self.dtype = torch.bfloat16

        torch.backends.cuda.matmul.allow_tf32 = True
        self.kb = _KernelBridge(use_custom_kernels=use_custom_kernels)

        # Warm up cached H_128 matrix on GPU before weight packing / CUDAGraph capture
        if self.use_hadamard_w4a16 and self.kb._has_fwht:
            _ = self.kb.fwht_128(torch.zeros((1, 128), device=self.device, dtype=self.dtype))

        # Shared reusable BF16 dequant scratch buffer for W4A16 (B > 8 / prefill / chunked lm_head)
        self._dequant_scratch: Optional[torch.Tensor] = (
            torch.empty((16384 * 2048,), device=self.device, dtype=self.dtype) if self.is_w4a16 else None
        )

        # Wave 4/5/6: pre-allocated CUDAGraph-safe cascaded/bitplane & W4A8 INT8 activation buffers (< 200 KB!)
        self._casc_active_count: Optional[torch.Tensor] = None
        self._casc_active_ids: Optional[torch.Tensor] = None
        self._casc_active_silu: Optional[torch.Tensor] = None
        self._casc_active_act: Optional[torch.Tensor] = None
        self._casc_x_norm: Optional[torch.Tensor] = None
        self._next_op_norm_buf: Optional[torch.Tensor] = None
        self._bp_msb_partial: Optional[torch.Tensor] = None
        self._bp1_out_ids: Optional[torch.Tensor] = None
        self._bp1_out_count: Optional[torch.Tensor] = None
        if self.is_cascaded or self.is_bitplane or self.is_v7_w3 or self.is_v8_bp_lop3:
            self._casc_active_count = torch.zeros((1,), device=self.device, dtype=torch.int32)
            self._casc_active_ids = torch.zeros((7680,), device=self.device, dtype=torch.int32)
            self._casc_active_silu = torch.zeros((7680,), device=self.device, dtype=self.dtype)
            self._casc_active_act = torch.zeros((7680,), device=self.device, dtype=self.dtype)
            self._casc_x_norm = torch.zeros((1, 2048), device=self.device, dtype=self.dtype)
            self._next_op_norm_buf = torch.zeros((1, 2048), device=self.device, dtype=self.dtype)
            if self.is_bitplane or self.is_v8_bp_lop3:
                self._bp_msb_partial = torch.zeros((7680,), device=self.device, dtype=torch.float32)
            if self.is_v9_ultra:
                self._bp1_out_ids = torch.zeros((7680,), device=self.device, dtype=torch.int32)
                self._bp1_out_count = torch.zeros((1,), device=self.device, dtype=torch.int32)

        # Wave 6 W4A8 __dp4a packed INT8 activation buffers (supports B <= 8!)
        self._q8_2048: Optional[torch.Tensor] = None
        self._q8_sc_2048: Optional[torch.Tensor] = None
        self._q8_sum_2048: Optional[torch.Tensor] = None
        self._q8_7680: Optional[torch.Tensor] = None
        self._q8_sc_7680: Optional[torch.Tensor] = None
        self._q8_sum_7680: Optional[torch.Tensor] = None
        if self.is_w4a8 or self.is_w4a8_w2_only:
            self._q8_2048 = torch.zeros((8, 2048 // 4), device=self.device, dtype=torch.int32)
            self._q8_sc_2048 = torch.zeros((8, 2048 // 128), device=self.device, dtype=torch.float32)
            self._q8_sum_2048 = torch.zeros((8, 2048 // 128), device=self.device, dtype=torch.int32)
            self._q8_7680 = torch.zeros((8, 7680 // 4), device=self.device, dtype=torch.int32)
            self._q8_sc_7680 = torch.zeros((8, 7680 // 128), device=self.device, dtype=torch.float32)
            self._q8_sum_7680 = torch.zeros((8, 7680 // 128), device=self.device, dtype=torch.int32)

        self.layer_gate_thresh: List[float] = [self.cascaded_gate_thresh] * 24
        self._bitplane_calibrated: bool = False
        self.layer_conv_thresh: List[float] = [0.05] * 24
        self._conv_calibrated: bool = False

        self.model_dir = _resolve_model_dir(model_path)
        self.config = Lfm3ModelConfig.from_json(self.model_dir / "config.json")

        # Precompute exact RoPE tables for full_attention (partial=0.5, theta=1e6) & sliding_attention (full, theta=1e4)
        self.full_cos, self.full_sin = _build_rope_tables(
            self.config.head_dim,
            max_seq_len,
            self.config.full_rope_theta,
            self.config.full_partial_rotary_factor,
            self.device,
        )
        self.sliding_cos, self.sliding_sin = _build_rope_tables(
            self.config.head_dim,
            max_seq_len,
            self.config.sliding_rope_theta,
            self.config.sliding_partial_rotary_factor,
            self.device,
        )

        # Experiment 5: Static B=1 scratch tensors for fused_embed_rope_gather_b1 (-42 us/tok, 0-loss!)
        self._b1_embed_h = torch.zeros((1, self.config.hidden_size), device=self.device, dtype=self.dtype)
        self._b1_fcos = torch.zeros((1, self.full_cos.shape[1]), device=self.device, dtype=self.full_cos.dtype)
        self._b1_fsin = torch.zeros((1, self.full_sin.shape[1]), device=self.device, dtype=self.full_sin.dtype)
        self._b1_scos = torch.zeros((1, self.sliding_cos.shape[1]), device=self.device, dtype=self.sliding_cos.dtype)
        self._b1_ssin = torch.zeros((1, self.sliding_sin.shape[1]), device=self.device, dtype=self.sliding_sin.dtype)

        # Load & fuse weights directly from safetensors
        self.embed_tokens: torch.Tensor
        self.embedding_norm: torch.Tensor
        self.lm_head: FusedLinearWeight
        self.c2f_lm_head: Optional[_CoarseToFineLMHead] = None
        self.layers: List[_ConvLayerWeights | _AttnLayerWeights] = []
        self._load_and_fuse_weights()

        # Allocate Hybrid Paged KV + Conv state cache manager (Native INT8 KV for Wave 6!)
        self.cache = HybridPagedCacheManager(
            config=self.config,
            max_batch=max_batch,
            max_seq_len=max_seq_len,
            use_int8_kv=self.use_int8_kv and self.kb._has_qk_rope_kv_int8 and self.kb._has_paged_gqa_int8,
            device=self.device,
            dtype=self.dtype,
        )

        # Wave 3: Pin conv states in RTX 3060 L2 cache when running alien B=1 modes
        if self.is_alien and self.kb._has_pin_l2:
            for cs in self.cache.conv_states:
                self.kb.pin_l2_window(cs[:1])

        # CUDAGraph pools (decode buckets + U=16 autonomous B=1 graphs + M=4/5 verify + Wave 5B self-drafter)
        self.graph_batch_sizes = tuple(sorted(b for b in graph_batch_sizes if b <= max_batch))
        self.graphs: Dict[int, _CUDAGraphBucket] = {}
        self.unrolled_graphs: Dict[int, _UnrolledB1GraphBucket] = {}
        self.verify_graphs: Dict[int, _VerifyGraphBucket] = {}
        self.draft_graph: Optional[_DraftGraphBucket] = None

        # Optional speculative decoder for w4a16_speculative
        self.spec_decoder = None
        if self.mode == "w4a16_speculative" and _ext_quant is not None and hasattr(_ext_quant, "SpeculativeDecoder"):
            try:
                self.spec_decoder = _ext_quant.SpeculativeDecoder(self)
            except Exception:
                self.spec_decoder = None

    def _find_safetensors_files(self) -> List[Path]:
        st_files = sorted(self.model_dir.glob("*.safetensors"))
        if not st_files:
            raise FileNotFoundError(f"No .safetensors files found in {self.model_dir}")
        return st_files

    def _load_and_fuse_weights(self) -> None:
        st_files = self._find_safetensors_files()
        raw_tensors: Dict[str, Tuple[Path, str]] = {}
        for st_path in st_files:
            with safe_open(str(st_path), framework="pt", device="cpu") as f:
                for k in f.keys():
                    raw_tensors[k] = (st_path, k)

        # Open handles lazily grouped by file
        handles = {p: safe_open(str(p), framework="pt", device="cpu") for p in st_files}

        def get_t(name: str) -> torch.Tensor:
            st_path, key = raw_tensors[name]
            return handles[st_path].get_tensor(key).to(device=self.device, dtype=self.dtype).contiguous()

        try:
            self.embed_tokens = get_t("model.embed_tokens.weight")
            self.embedding_norm = get_t("model.embedding_norm.weight")

            # Tied LM head: keep embed_tokens BF16 for O(1) embedding lookup
            if self.is_w4a16:
                # In alien modes with coarse-to-fine lm_head, keep lm_head un-Hadamarded so V_proj & full_qweight match h directly!
                use_lm_c2f = self.is_alien and self.kb._has_c2f_lm_head and self.kb._has_build_c2f
                lm_had = self.use_hadamard_w4a16 and (not use_lm_c2f)
                self.lm_head = FusedLinearWeight.from_bf16(
                    self.embed_tokens, quantize_int4=True, kb=self.kb, use_hadamard=lm_had
                )
                if use_lm_c2f:
                    c2f_res = self.kb.quant.build_coarse_to_fine_lm_head(
                        self.embed_tokens, coarse_rank=self.coarse_lm_rank
                    )
                    if isinstance(c2f_res, dict):
                        self.c2f_lm_head = _CoarseToFineLMHead(
                            v_proj=c2f_res["V_proj"],
                            u_qweight=c2f_res["U_qweight"],
                            u_scales=c2f_res["U_scales"],
                            u_zeros=c2f_res["U_zeros"],
                            full_qweight=c2f_res.get("full_qweight", self.lm_head.qweight),
                            full_scales=c2f_res.get("full_scales", self.lm_head.scales),
                            full_zeros=c2f_res.get("full_zeros", self.lm_head.zeros),
                            perm_ids=c2f_res.get("perm_ids"),
                        )
                    elif isinstance(c2f_res, (tuple, list)) and len(c2f_res) >= 7:
                        self.c2f_lm_head = _CoarseToFineLMHead(*c2f_res[:7])
                    elif isinstance(c2f_res, (tuple, list)) and len(c2f_res) == 4:
                        self.c2f_lm_head = _CoarseToFineLMHead(
                            c2f_res[0],
                            c2f_res[1],
                            c2f_res[2],
                            c2f_res[3],
                            self.lm_head.qweight,
                            self.lm_head.scales,
                            self.lm_head.zeros,
                        )
            else:
                self.lm_head = FusedLinearWeight(weight_bf16=self.embed_tokens)

            use_fused_conv = self.is_alien and self.kb._has_fused_conv_l7 and self.kb._has_interleave_bcx

            for i in range(self.config.num_hidden_layers):
                p = f"model.layers.{i}"
                ltype = self.config.layer_types[i]
                is_inner = 1 <= i <= (self.config.num_hidden_layers - 2)
                use_e8p_layer = self.is_e8p_sparse and is_inner and self.kb._has_e8p_ffn and self.kb._has_quant_e8p
                use_sparse_w2_layer = self.is_e8p_sparse and is_inner and self.kb._has_sparse_w2
                use_cascaded_layer = (
                    self.is_cascaded
                    and is_inner
                    and self.kb._has_casc_w1
                    and self.kb._has_casc_w3
                    and self.kb._has_casc_w2t
                    and self.kb._has_pack_w2_t
                )
                use_bitplane_layer = (
                    self.is_bitplane
                    and is_inner
                    and self.kb._has_pack_bp_w1
                    and self.kb._has_pack_w2_t
                    and self.kb._has_bp_w1_msb
                    and self.kb._has_bp_w1_lsb_w3
                )
                use_w3_cascaded_layer = (
                    self.is_v7_w3
                    and is_inner
                    and self.kb._has_pack_w3
                    and self.kb._has_pack_w2t_w3
                    and self.kb._has_casc_w1_w3
                    and self.kb._has_casc_w3_w3
                    and self.kb._has_casc_w2t_w3
                )
                is_mid_1bit = 5 <= i <= 21
                use_bp_1b3b_layer = (
                    self.is_v9_ultra
                    and is_mid_1bit
                    and self.kb._has_pack_bp_1b3b
                    and self.kb._has_pack_w2_t
                    and self.kb._has_bp_1bit_scout
                    and self.kb._has_bp_r3_refine
                )
                use_bp_lop3_layer = (
                    self.is_v8_bp_lop3
                    and (not use_bp_1b3b_layer)
                    and self.kb._has_pack_bp_lop3
                    and self.kb._has_pack_w2_t
                    and self.kb._has_bp_lop3_scout
                    and self.kb._has_bp_lop3_refine
                )
                use_w3_proj = self.is_v7_w3_full and self.kb._has_pack_w3 and self.kb._has_w3_gemv

                op_norm = get_t(f"{p}.operator_norm.weight")
                post_op_norm = get_t(f"{p}.post_operator_norm.weight")
                ffn_norm = get_t(f"{p}.ffn_norm.weight")
                post_ffn_norm = get_t(f"{p}.post_ffn_norm.weight")

                # Load MLP weights; on cascaded/bitplane/w3/v8/v9 layers, drop dense w13 & w2 to save ~540 MB VRAM!
                w1 = get_t(f"{p}.feed_forward.w1.weight")
                w3 = get_t(f"{p}.feed_forward.w3.weight")
                w2_bf16 = get_t(f"{p}.feed_forward.w2.weight")

                cascaded_mlp: Optional[_CascadedMLPWeights] = None
                bitplane_mlp: Optional[_BitplaneMLPWeights] = None
                w3_cascaded_mlp: Optional[_W3CascadedMLPWeights] = None
                bitplane_lop3_mlp: Optional[_BitplaneLop3MLPWeights] = None
                bitplane_1b3b_mlp: Optional[_Bitplane1b3bMLPWeights] = None
                w13_e8p: Optional[_E8PWeights] = None
                w13: Optional[FusedLinearWeight] = None
                w2: Optional[FusedLinearWeight] = None

                if use_bp_1b3b_layer:
                    w1_b1, w1_r3_lo, w1_r3_hi, w1_sc, w1_zr = self.kb.quant.pack_bitplane_w1_1bit_3bit(w1)
                    w3_qw, w3_sc, w3_zr = self.kb.pack_int4(w3)
                    w2t_qw, w2t_sc, w2t_zr = self.kb.quant.pack_w2_transposed_int4(w2_bf16)
                    bitplane_1b3b_mlp = _Bitplane1b3bMLPWeights(
                        w1_b1=w1_b1,
                        w1_r3_lo=w1_r3_lo,
                        w1_r3_hi=w1_r3_hi,
                        w1_sc=w1_sc,
                        w1_zr=w1_zr,
                        w3_qw=w3_qw,
                        w3_sc=w3_sc,
                        w3_zr=w3_zr,
                        w2_t_qw=w2t_qw,
                        w2_t_sc=w2t_sc,
                        w2_t_zr=w2t_zr,
                    )
                    del w1, w3, w2_bf16
                elif use_bp_lop3_layer:
                    w1_hi, w1_lo, w1_sc, w1_zr = self.kb.quant.pack_bitplane_w1_lop3(w1)
                    w3_qw, w3_sc, w3_zr = self.kb.pack_int4(w3)
                    w2t_qw, w2t_sc, w2t_zr = self.kb.quant.pack_w2_transposed_int4(w2_bf16)
                    bitplane_lop3_mlp = _BitplaneLop3MLPWeights(
                        w1_hi=w1_hi,
                        w1_lo=w1_lo,
                        w1_sc=w1_sc,
                        w1_zr=w1_zr,
                        w3_qw=w3_qw,
                        w3_sc=w3_sc,
                        w3_zr=w3_zr,
                        w2_t_qw=w2t_qw,
                        w2_t_sc=w2t_sc,
                        w2_t_zr=w2t_zr,
                    )
                    del w1, w3, w2_bf16
                elif use_w3_cascaded_layer:
                    if self.is_v7_w3_full and self.kb._has_permute_hot:
                        # Instant zero-pass hotness prior (W1 row L2 norm * W2 col L2 norm) packs hot neurons at rows 0..1023!
                        hot_prior = w1.float().norm(dim=1) * w2_bf16.float().norm(dim=0)
                        w1, w3, w2_bf16, _ = self.kb.quant.permute_mlp_hot_neurons(w1, w3, w2_bf16, hot_prior)
                    w1_qlo, w1_qhi, w1_sc, w1_zr = self.kb.quant.pack_w3_splitplane_g64(w1, group_size=64)
                    w3_qlo, w3_qhi, w3_sc, w3_zr = self.kb.quant.pack_w3_splitplane_g64(w3, group_size=64)
                    w2t_qlo, w2t_qhi, w2t_sc, w2t_zr = self.kb.quant.pack_w2_t_w3_splitplane_g64(w2_bf16, group_size=64)
                    w3_cascaded_mlp = _W3CascadedMLPWeights(
                        w1_qlo=w1_qlo,
                        w1_qhi=w1_qhi,
                        w1_sc=w1_sc,
                        w1_zr=w1_zr,
                        w3_qlo=w3_qlo,
                        w3_qhi=w3_qhi,
                        w3_sc=w3_sc,
                        w3_zr=w3_zr,
                        w2t_qlo=w2t_qlo,
                        w2t_qhi=w2t_qhi,
                        w2t_sc=w2t_sc,
                        w2t_zr=w2t_zr,
                    )
                    del w1, w3, w2_bf16
                elif use_bitplane_layer:
                    w1_hi, w1_lo, w1_sc, w1_zr = self.kb.quant.pack_bitplane_w1_int4(w1)
                    w3_qw, w3_sc, w3_zr = self.kb.pack_int4(w3)
                    w2t_qw, w2t_sc, w2t_zr = self.kb.quant.pack_w2_transposed_int4(w2_bf16)
                    bitplane_mlp = _BitplaneMLPWeights(
                        w1_hi_q2=w1_hi,
                        w1_lo_q2=w1_lo,
                        w1_sc=w1_sc,
                        w1_zr=w1_zr,
                        w3_qw=w3_qw,
                        w3_sc=w3_sc,
                        w3_zr=w3_zr,
                        w2_t_qw=w2t_qw,
                        w2_t_sc=w2t_sc,
                        w2_t_zr=w2t_zr,
                    )
                    del w1, w3, w2_bf16
                elif use_cascaded_layer:
                    w1_qw, w1_sc, w1_zr = self.kb.pack_int4(w1)
                    w3_qw, w3_sc, w3_zr = self.kb.pack_int4(w3)
                    w2t_res = self.kb.quant.pack_w2_transposed_int4(w2_bf16)
                    if isinstance(w2t_res, dict):
                        w2t_qw, w2t_sc, w2t_zr = w2t_res["qweight"], w2t_res["scales"], w2t_res["zeros"]
                    else:
                        w2t_qw, w2t_sc, w2t_zr = w2t_res[0], w2t_res[1], w2t_res[2]
                    cascaded_mlp = _CascadedMLPWeights(
                        w1_qw=w1_qw,
                        w1_sc=w1_sc,
                        w1_zr=w1_zr,
                        w3_qw=w3_qw,
                        w3_sc=w3_sc,
                        w3_zr=w3_zr,
                        w2_t_qw=w2t_qw,
                        w2_t_sc=w2t_sc,
                        w2_t_zr=w2t_zr,
                    )
                    del w1, w3, w2_bf16
                else:
                    w13_bf16 = torch.cat([w1, w3], dim=0).contiguous()
                    del w1, w3
                    if use_e8p_layer:
                        e8_res = self.kb.quant.quantize_e8p_2bit(w13_bf16)
                        if isinstance(e8_res, dict):
                            w13_e8p = _E8PWeights(e8_res["codes"], e8_res["scales"], e8_res["lut"])
                        else:
                            w13_e8p = _E8PWeights(e8_res[0], e8_res[1], e8_res[2])
                    w13 = FusedLinearWeight.from_bf16(w13_bf16, self.is_w4a16, self.kb, use_hadamard=False)
                    w2_had = self.use_hadamard_w4a16 and (not use_sparse_w2_layer)
                    w2 = FusedLinearWeight.from_bf16(w2_bf16, self.is_w4a16, self.kb, use_hadamard=w2_had)
                    del w13_bf16, w2_bf16

                if ltype == "conv":
                    in_proj_bf16 = get_t(f"{p}.conv.in_proj.weight")
                    conv_w = get_t(f"{p}.conv.conv.weight").squeeze(1).contiguous()  # (2048, 7)
                    out_proj_bf16 = get_t(f"{p}.conv.out_proj.weight")

                    use_v9_conv_layer = (
                        self.is_v9_conv_sparse
                        and self.kb._has_pack_w2_t
                        and self.kb._has_conv_sparse_w4
                        and self.kb._has_casc_w2t_fused_epilogue
                    )
                    use_v9_inproj_w3 = (
                        use_v9_conv_layer
                        and is_inner
                        and self.kb._has_interleave_bcx_w3
                        and self.kb._has_conv_sparse_w3
                    )

                    if use_v9_inproj_w3:
                        qlo_bcx, qhi_bcx, sc_bcx, zr_bcx = self.kb.quant.interleave_conv_inproj_bcx_w3(
                            in_proj_bf16, group_size=64
                        )
                        in_proj_w = FusedLinearWeight(
                            weight_bf16=None, q_lo=qlo_bcx, q_hi=qhi_bcx, scales=sc_bcx, zeros=zr_bcx, use_hadamard=False
                        )
                    elif use_fused_conv:
                        qw_bcx, sc_bcx, zr_bcx = self.kb.quant.interleave_conv_inproj_bcx(in_proj_bf16)
                        in_proj_w = FusedLinearWeight(
                            weight_bf16=None, qweight=qw_bcx, scales=sc_bcx, zeros=zr_bcx, use_hadamard=False
                        )
                    else:
                        in_proj_w = FusedLinearWeight.from_bf16(
                            in_proj_bf16, self.is_w4a16, self.kb, use_hadamard=False
                        )

                    out_proj_t_qw = out_proj_t_sc = out_proj_t_zr = None
                    if use_v9_conv_layer:
                        out_proj_t_qw, out_proj_t_sc, out_proj_t_zr = self.kb.quant.pack_w2_transposed_int4(
                            out_proj_bf16
                        )
                        out_proj_w = None
                    else:
                        out_proj_w = (
                            FusedLinearWeight.from_bf16_w3(out_proj_bf16, self.kb)
                            if use_w3_proj
                            else FusedLinearWeight.from_bf16(
                                out_proj_bf16, self.is_w4a16, self.kb, use_hadamard=self.use_hadamard_w4a16
                            )
                        )
                    layer = _ConvLayerWeights(
                        operator_norm=op_norm,
                        post_operator_norm=post_op_norm,
                        ffn_norm=ffn_norm,
                        post_ffn_norm=post_ffn_norm,
                        in_proj=in_proj_w,
                        conv_weight=conv_w,
                        out_proj=out_proj_w,
                        w13=w13,
                        w2=w2,
                        in_proj_interleaved=(use_fused_conv or use_v9_inproj_w3),
                        w13_e8p=w13_e8p,
                        use_sparse_w2=use_sparse_w2_layer,
                        cascaded_mlp=cascaded_mlp,
                        bitplane_mlp=bitplane_mlp,
                        w3_cascaded_mlp=w3_cascaded_mlp,
                        bitplane_lop3_mlp=bitplane_lop3_mlp,
                        bitplane_1b3b_mlp=bitplane_1b3b_mlp,
                        out_proj_t_qw=out_proj_t_qw,
                        out_proj_t_sc=out_proj_t_sc,
                        out_proj_t_zr=out_proj_t_zr,
                    )
                    del in_proj_bf16, out_proj_bf16
                else:
                    # Fuse Q, K, V, Gate -> qkvg (3088, 2048)
                    q_w = get_t(f"{p}.self_attn.q_proj.weight")
                    k_w = get_t(f"{p}.self_attn.k_proj.weight")
                    v_w = get_t(f"{p}.self_attn.v_proj.weight")
                    g_w = get_t(f"{p}.self_attn.gate_proj.weight")
                    qkvg_bf16 = torch.cat([q_w, k_w, v_w, g_w], dim=0).contiguous()
                    del q_w, k_w, v_w, g_w
                    o_proj_bf16 = get_t(f"{p}.self_attn.o_proj.weight")
                    q_norm = get_t(f"{p}.self_attn.q_norm.weight")
                    k_norm = get_t(f"{p}.self_attn.k_norm.weight")

                    qkvg_w = (
                        FusedLinearWeight.from_bf16_w3(qkvg_bf16, self.kb)
                        if use_w3_proj
                        else FusedLinearWeight.from_bf16(qkvg_bf16, self.is_w4a16, self.kb, use_hadamard=False)
                    )
                    o_proj_w = (
                        FusedLinearWeight.from_bf16_w3(o_proj_bf16, self.kb)
                        if use_w3_proj
                        else FusedLinearWeight.from_bf16(
                            o_proj_bf16, self.is_w4a16, self.kb, use_hadamard=self.use_hadamard_w4a16
                        )
                    )
                    layer = _AttnLayerWeights(
                        layer_type=ltype,
                        operator_norm=op_norm,
                        post_operator_norm=post_op_norm,
                        ffn_norm=ffn_norm,
                        post_ffn_norm=post_ffn_norm,
                        qkvg=qkvg_w,
                        o_proj=o_proj_w,
                        q_norm=q_norm,
                        k_norm=k_norm,
                        w13=w13,
                        w2=w2,
                        w13_e8p=w13_e8p,
                        use_sparse_w2=use_sparse_w2_layer,
                        cascaded_mlp=cascaded_mlp,
                        bitplane_mlp=bitplane_mlp,
                        w3_cascaded_mlp=w3_cascaded_mlp,
                        bitplane_lop3_mlp=bitplane_lop3_mlp,
                        bitplane_1b3b_mlp=bitplane_1b3b_mlp,
                    )
                    del qkvg_bf16, o_proj_bf16

                self.layers.append(layer)
        finally:
            handles.clear()
            gc.collect()
            torch.cuda.empty_cache()

    # -----------------------------------------------------------------------
    # Exact Multi-Token Prefill (populates conv_states & paged KV cache)
    # -----------------------------------------------------------------------

    @torch.inference_mode()
    def prefill_batch(
        self,
        input_ids: torch.Tensor,
        slots: Optional[Sequence[int]] = None,
        return_all_logits: bool = False,
    ) -> torch.Tensor:
        """Exact batched prefill for uniform-length prompts (B, T) starting from empty slots.

        Populates both conv_states (13 layers) and paged KV cache (11 layers).
        Returns last-token logits (B, vocab_size) BF16 (or all logits (B, T, vocab_size) if return_all_logits=True).
        """
        assert input_ids.ndim == 2
        bsz, seq_len = input_ids.shape
        if slots is None:
            slots = list(range(bsz))
        assert len(slots) == bsz

        # Allocate KV blocks & build flat slot mappings (B, T)
        full_slots_all: List[List[int]] = []
        slid_slots_all: List[List[int]] = []
        start_pos = 0
        for slot in slots:
            self.cache.free_slot(slot)
            fs, ss, sp = self.cache.allocate_prefill_tokens(slot, seq_len)
            full_slots_all.append(fs)
            slid_slots_all.append(ss)
            start_pos = sp

        full_slot_t = torch.tensor(full_slots_all, device=self.device, dtype=torch.long).reshape(-1)
        slid_slot_t = torch.tensor(slid_slots_all, device=self.device, dtype=torch.long).reshape(-1)
        slot_idx_t = torch.tensor(list(slots), device=self.device, dtype=torch.long)

        return self._prefill_forward(
            input_ids=input_ids.to(self.device, dtype=torch.long),
            start_pos=start_pos,
            slots=slots,
            slot_idx_t=slot_idx_t,
            full_slot_t=full_slot_t,
            slid_slot_t=slid_slot_t,
            has_prefix=False,
            return_all_logits=return_all_logits,
        )

    @torch.inference_mode()
    def prefill_single(
        self,
        prompt_ids: Sequence[int],
        slot: int = 0,
        use_prefix_cache: bool = True,
        return_logits: bool = False,
    ) -> int | torch.Tensor:
        """Prefill a single prompt into `slot`, reusing cached prefix blocks + conv snapshot if available."""
        prefix_len = 0
        if use_prefix_cache:
            prefix_len, entry = self.cache.match_prefix(prompt_ids)
            if entry is not None:
                self.cache.attach_prefix(slot, entry)
            else:
                self.cache.free_slot(slot)
        else:
            self.cache.free_slot(slot)

        suffix_ids = prompt_ids[prefix_len:]
        fs, ss, start_pos = self.cache.allocate_prefill_tokens(slot, len(suffix_ids))
        full_slot_t = torch.tensor(fs, device=self.device, dtype=torch.long)
        slid_slot_t = torch.tensor(ss, device=self.device, dtype=torch.long)
        slot_idx_t = torch.tensor([slot], device=self.device, dtype=torch.long)
        inp = torch.tensor([suffix_ids], device=self.device, dtype=torch.long)

        logits = self._prefill_forward(
            input_ids=inp,
            start_pos=start_pos,
            slots=[slot],
            slot_idx_t=slot_idx_t,
            full_slot_t=full_slot_t,
            slid_slot_t=slid_slot_t,
            has_prefix=(prefix_len > 0),
            return_all_logits=False,
        )
        if use_prefix_cache and prefix_len == 0:
            self.cache.save_prefix(slot, prompt_ids)
        if return_logits:
            return logits[0]
        return int(logits[0].argmax(dim=-1).item())

    def _prefill_forward(
        self,
        input_ids: torch.Tensor,
        start_pos: int,
        slots: Sequence[int],
        slot_idx_t: torch.Tensor,
        full_slot_t: torch.Tensor,
        slid_slot_t: torch.Tensor,
        has_prefix: bool,
        return_all_logits: bool,
        collect_gate_samples: Optional[Dict[int, torch.Tensor]] = None,
        collect_conv_samples: Optional[Dict[int, torch.Tensor]] = None,
    ) -> torch.Tensor:
        bsz, seq_len = input_ids.shape
        h = F.embedding(input_ids, self.embed_tokens)  # (B, T, 2048) BF16
        eps = self.config.norm_eps
        k_width = self.config.conv_L_cache  # 7
        total_len = start_pos + seq_len

        pos_ids = torch.arange(start_pos, total_len, device=self.device, dtype=torch.long)
        full_cos = self.full_cos.index_select(0, pos_ids).view(1, 1, seq_len, self.config.head_dim)
        full_sin = self.full_sin.index_select(0, pos_ids).view(1, 1, seq_len, self.config.head_dim)
        slid_cos = self.sliding_cos.index_select(0, pos_ids).view(1, 1, seq_len, self.config.head_dim)
        slid_sin = self.sliding_sin.index_select(0, pos_ids).view(1, 1, seq_len, self.config.head_dim)

        # Build causal masks once if needed (only for sliding window or prefix continuation)
        q_pos = torch.arange(start_pos, total_len, device=self.device).view(seq_len, 1)
        k_pos = torch.arange(0, total_len, device=self.device).view(1, total_len)
        full_mask = (k_pos <= q_pos)  # (T, total_len)
        slid_mask = full_mask & (k_pos > q_pos - self.config.sliding_window)

        scratch = self._dequant_scratch

        for layer_idx, layer in enumerate(self.layers):
            residual = h
            h_norm = self.kb.rmsnorm(h, layer.operator_norm, eps)

            if isinstance(layer, _ConvLayerWeights):
                c_idx = self.cache.layer_to_conv_idx[layer_idx]
                conv_state_pool = self.cache.conv_states[c_idx]

                bcx = layer.in_proj.forward(h_norm, self.kb, scratch=scratch)  # (B, T, 6144)
                if layer.in_proj_interleaved:
                    bcx_3 = bcx.view(bsz, seq_len, self.config.hidden_size, 3)
                    b_g, c_g, x_v = bcx_3[..., 0], bcx_3[..., 1], bcx_3[..., 2]
                else:
                    b_g, c_g, x_v = bcx.chunk(3, dim=-1)
                bx = (b_g * x_v).transpose(1, 2).contiguous()  # (B, 2048, T)

                if has_prefix:
                    # Prepend previous conv state (last 6 tokens) so continuation matches exact causal conv
                    prev_state = conv_state_pool.index_select(0, slot_idx_t)[:, :, -(k_width - 1) :]
                    bx_cat = torch.cat([prev_state, bx], dim=-1)  # (B, 2048, 6 + T)
                    conv_out = F.conv1d(
                        bx_cat.float(),
                        layer.conv_weight.float().unsqueeze(1),
                        bias=None,
                        padding=0,
                        groups=self.config.hidden_size,
                    ).to(self.dtype)
                    # Update conv state with last 7 tokens of bx_cat
                    new_state = bx_cat[:, :, -k_width:]
                    if new_state.shape[-1] < k_width:
                        new_state = F.pad(new_state, (k_width - new_state.shape[-1], 0))
                else:
                    # Standard causal conv1d with left padding = 6
                    conv_out = F.conv1d(
                        bx.float(),
                        layer.conv_weight.float().unsqueeze(1),
                        bias=None,
                        padding=k_width - 1,
                        groups=self.config.hidden_size,
                    )[:, :, :seq_len].to(self.dtype)
                    if seq_len >= k_width:
                        new_state = bx[:, :, -k_width:]
                    else:
                        new_state = F.pad(bx, (k_width - seq_len, 0))

                conv_state_pool.index_copy_(0, slot_idx_t, new_state.contiguous())
                y = c_g * conv_out.transpose(1, 2)
                if collect_conv_samples is not None:
                    collect_conv_samples[layer_idx] = y.detach()
                if layer.out_proj is None and layer.out_proj_t_qw is not None:
                    hid = self.config.hidden_size
                    s_buf = scratch[: hid * hid].view(hid, hid) if (scratch is not None and scratch.numel() >= hid * hid) else None
                    out_t_bf16 = self.kb.dequant_int4(layer.out_proj_t_qw, layer.out_proj_t_sc, layer.out_proj_t_zr, out=s_buf)
                    op_out = torch.matmul(y, out_t_bf16)
                else:
                    op_out = layer.out_proj.forward(y, self.kb, scratch=scratch)
            else:
                qkvg = layer.qkvg.forward(h_norm, self.kb, scratch=scratch)  # (B, T, 3088)
                q = qkvg[:, :, :2048].view(bsz, seq_len, 16, 128)
                k = qkvg[:, :, 2048:2560].view(bsz, seq_len, 4, 128)
                v = qkvg[:, :, 2560:3072].view(bsz, seq_len, 4, 128)
                gate = qkvg[:, :, 3072:3088]  # (B, T, 16)

                q = self.kb.rmsnorm(q, layer.q_norm, eps).transpose(1, 2)  # (B, 16, T, 128)
                k = self.kb.rmsnorm(k, layer.k_norm, eps).transpose(1, 2)  # (B, 4, T, 128)
                v_t = v.transpose(1, 2)                                   # (B, 4, T, 128)

                is_sliding = layer.layer_type == "sliding_attention"
                cos, sin = (slid_cos, slid_sin) if is_sliding else (full_cos, full_sin)
                q = (q.float() * cos + _pt_rotate_half(q.float()) * sin).to(self.dtype)
                k = (k.float() * cos + _pt_rotate_half(k.float()) * sin).to(self.dtype)

                # Write K, V into paged cache (Native INT8 or BF16!)
                if self.cache.use_int8_kv:
                    if is_sliding:
                        s_idx = self.cache.layer_to_sliding_idx[layer_idx]
                        k_cache_i8 = self.cache.sliding_k_cache_i8[s_idx]
                        v_cache_i8 = self.cache.sliding_v_cache_i8[s_idx]
                        k_scales = self.cache.sliding_k_scales[s_idx]
                        v_scales = self.cache.sliding_v_scales[s_idx]
                        flat_slots = slid_slot_t
                        bt = self.cache.sliding_block_tables
                    else:
                        f_idx = self.cache.layer_to_full_idx[layer_idx]
                        k_cache_i8 = self.cache.full_k_cache_i8[f_idx]
                        v_cache_i8 = self.cache.full_v_cache_i8[f_idx]
                        k_scales = self.cache.full_k_scales[f_idx]
                        v_scales = self.cache.full_v_scales[f_idx]
                        flat_slots = full_slot_t
                        bt = self.cache.full_block_tables

                    k_q8, k_sc = self.kb.quantize_kv_head_int8(k.transpose(1, 2).reshape(-1, 4, 128))
                    v_q8, v_sc = self.kb.quantize_kv_head_int8(v.reshape(-1, 4, 128))
                    k_cache_i8.view(-1, 4, 128).index_copy_(0, flat_slots, k_q8)
                    v_cache_i8.view(-1, 4, 128).index_copy_(0, flat_slots, v_q8)
                    k_scales.view(-1, 4).index_copy_(0, flat_slots, k_sc)
                    v_scales.view(-1, 4).index_copy_(0, flat_slots, v_sc)

                    if has_prefix:
                        n_blks = (total_len + self.cache.block_size - 1) // self.cache.block_size
                        bt_slice = bt.index_select(0, slot_idx_t)[:, :n_blks].clamp(min=0).long()
                        k_i8_all = k_cache_i8[bt_slice].reshape(bsz, n_blks * self.cache.block_size, 4, 128)[:, :total_len]
                        k_sc_all = k_scales[bt_slice].reshape(bsz, n_blks * self.cache.block_size, 4, 1)[:, :total_len]
                        v_i8_all = v_cache_i8[bt_slice].reshape(bsz, n_blks * self.cache.block_size, 4, 128)[:, :total_len]
                        v_sc_all = v_scales[bt_slice].reshape(bsz, n_blks * self.cache.block_size, 4, 1)[:, :total_len]
                        k_all = (k_i8_all.to(self.dtype) * k_sc_all).transpose(1, 2)
                        v_all = (v_i8_all.to(self.dtype) * v_sc_all).transpose(1, 2)
                    else:
                        k_all, v_all = k, v_t
                else:
                    if is_sliding:
                        s_idx = self.cache.layer_to_sliding_idx[layer_idx]
                        k_cache = self.cache.sliding_k_cache[s_idx]
                        v_cache = self.cache.sliding_v_cache[s_idx]
                        flat_slots = slid_slot_t
                        bt = self.cache.sliding_block_tables
                    else:
                        f_idx = self.cache.layer_to_full_idx[layer_idx]
                        k_cache = self.cache.full_k_cache[f_idx]
                        v_cache = self.cache.full_v_cache[f_idx]
                        flat_slots = full_slot_t
                        bt = self.cache.full_block_tables

                    k_cache.view(-1, 4, 128).index_copy_(0, flat_slots, k.transpose(1, 2).reshape(-1, 4, 128))
                    v_cache.view(-1, 4, 128).index_copy_(0, flat_slots, v.reshape(-1, 4, 128))

                    # If prefix-cached, gather full K/V up to total_len from paged cache; otherwise use current K/V directly
                    if has_prefix:
                        n_blks = (total_len + self.cache.block_size - 1) // self.cache.block_size
                        bt_slice = bt.index_select(0, slot_idx_t)[:, :n_blks].clamp(min=0).long()
                        k_all = k_cache[bt_slice].reshape(bsz, n_blks * self.cache.block_size, 4, 128)[:, :total_len].transpose(1, 2)
                        v_all = v_cache[bt_slice].reshape(bsz, n_blks * self.cache.block_size, 4, 128)[:, :total_len].transpose(1, 2)
                    else:
                        k_all, v_all = k, v_t

                # GQA repeat 4 -> 16
                k_rep = k_all.unsqueeze(2).expand(bsz, 4, 4, total_len, 128).reshape(bsz, 16, total_len, 128)
                v_rep = v_all.unsqueeze(2).expand(bsz, 4, 4, total_len, 128).reshape(bsz, 16, total_len, 128)

                if (not has_prefix) and (not is_sliding or total_len <= self.config.sliding_window):
                    attn_out = F.scaled_dot_product_attention(q, k_rep, v_rep, is_causal=True)
                else:
                    mask = slid_mask if is_sliding else full_mask
                    attn_out = F.scaled_dot_product_attention(q, k_rep, v_rep, attn_mask=mask)

                # Per-head sigmoid output gate
                g_sig = torch.sigmoid(gate.float()).to(self.dtype).unsqueeze(-1)  # (B, T, 16, 1)
                attn_out = (attn_out.transpose(1, 2) * g_sig).reshape(bsz, seq_len, 2048)
                op_out = layer.o_proj.forward(attn_out, self.kb, scratch=scratch)

            # Sandwich post-operator norm + residual
            h = self.kb.sandwich_norm_residual(op_out, residual, layer.post_operator_norm, eps)

            # FFN: pre-norm -> fused w13 -> fused SwiGLU -> w2 -> post-norm + residual
            ffn_in = self.kb.rmsnorm(h, layer.ffn_norm, eps)
            if layer.w13 is None and layer.bitplane_1b3b_mlp is not None:
                # Zero-redundant-VRAM prefill using 1-bit/3-bit BitPlane W1, W3, and W2_T
                bp1 = layer.bitplane_1b3b_mlp
                inter = bp1.w3_qw.shape[0]
                hid = bp1.w3_qw.shape[1] * 8
                s_buf = scratch[: inter * hid].view(inter, hid) if (scratch is not None and scratch.numel() >= inter * hid) else None
                w1_bf16 = self.kb.dequant_bitplane_w1_1bit_3bit(bp1.w1_b1, bp1.w1_r3_lo, bp1.w1_r3_hi, bp1.w1_sc, bp1.w1_zr)
                gate = F.linear(ffn_in, w1_bf16)
                if collect_gate_samples is not None:
                    collect_gate_samples[layer_idx] = F.silu(gate.float()).detach()
                del w1_bf16
                w3_bf16 = self.kb.dequant_int4(bp1.w3_qw, bp1.w3_sc, bp1.w3_zr, out=s_buf)
                up = F.linear(ffn_in, w3_bf16)
                swiglu_out = self.kb.swiglu(torch.cat([gate, up], dim=-1), use_poly=self.use_poly_swiglu)
                w2t_bf16 = self.kb.dequant_int4(bp1.w2_t_qw, bp1.w2_t_sc, bp1.w2_t_zr, out=s_buf)
                ffn_out = torch.matmul(swiglu_out, w2t_bf16)
            elif layer.w13 is None and layer.bitplane_lop3_mlp is not None:
                # Zero-redundant-VRAM prefill using BitPlane-LOP3 W1, W3, and W2_T
                bp = layer.bitplane_lop3_mlp
                inter = bp.w3_qw.shape[0]
                hid = bp.w3_qw.shape[1] * 8
                s_buf = scratch[: inter * hid].view(inter, hid) if (scratch is not None and scratch.numel() >= inter * hid) else None
                w1_bf16 = self.kb.dequant_bitplane_w1_lop3(bp.w1_hi, bp.w1_lo, bp.w1_sc, bp.w1_zr)
                gate = F.linear(ffn_in, w1_bf16)
                if collect_gate_samples is not None:
                    collect_gate_samples[layer_idx] = F.silu(gate.float()).detach()
                del w1_bf16
                w3_bf16 = self.kb.dequant_int4(bp.w3_qw, bp.w3_sc, bp.w3_zr, out=s_buf)
                up = F.linear(ffn_in, w3_bf16)
                swiglu_out = self.kb.swiglu(torch.cat([gate, up], dim=-1), use_poly=self.use_poly_swiglu)
                w2t_bf16 = self.kb.dequant_int4(bp.w2_t_qw, bp.w2_t_sc, bp.w2_t_zr, out=s_buf)
                ffn_out = torch.matmul(swiglu_out, w2t_bf16)
            elif layer.w13 is None and layer.w3_cascaded_mlp is not None:
                # Zero-redundant-VRAM prefill using W3A16 split-plane W1, W3, and W2_T
                wm = layer.w3_cascaded_mlp
                w1_bf16 = self.kb.dequant_w3(wm.w1_qlo, wm.w1_qhi, wm.w1_sc, wm.w1_zr)
                gate = F.linear(ffn_in, w1_bf16)
                if collect_gate_samples is not None:
                    collect_gate_samples[layer_idx] = F.silu(gate.float()).detach()
                del w1_bf16
                w3_bf16 = self.kb.dequant_w3(wm.w3_qlo, wm.w3_qhi, wm.w3_sc, wm.w3_zr)
                up = F.linear(ffn_in, w3_bf16)
                del w3_bf16
                swiglu_out = self.kb.swiglu(torch.cat([gate, up], dim=-1), use_poly=self.use_poly_swiglu)
                w2t_bf16 = self.kb.dequant_w3(wm.w2t_qlo, wm.w2t_qhi, wm.w2t_sc, wm.w2t_zr)
                ffn_out = torch.matmul(swiglu_out, w2t_bf16)
                del w2t_bf16
            elif layer.w13 is None and layer.bitplane_mlp is not None:
                # Zero-redundant-VRAM prefill using bitplane W1 (reconstructed from hi+lo), W3, and W2_T via shared scratch
                bm = layer.bitplane_mlp
                inter = bm.w3_qw.shape[0]
                hid = bm.w3_qw.shape[1] * 8
                s_buf = scratch[: inter * hid].view(inter, hid) if (scratch is not None and scratch.numel() >= inter * hid) else None
                # Reconstruct 4-bit W1 from hi_q2 + lo_q2 (16 weights per int32 word)
                w1_bf16 = _dequant_bitplane_w1(bm.w1_hi_q2, bm.w1_lo_q2, bm.w1_sc, bm.w1_zr, out=s_buf)
                gate = F.linear(ffn_in, w1_bf16)
                if collect_gate_samples is not None:
                    collect_gate_samples[layer_idx] = F.silu(gate.float()).detach()
                w3_bf16 = self.kb.dequant_int4(bm.w3_qw, bm.w3_sc, bm.w3_zr, out=s_buf)
                up = F.linear(ffn_in, w3_bf16)
                swiglu_out = self.kb.swiglu(torch.cat([gate, up], dim=-1), use_poly=self.use_poly_swiglu)
                w2t_bf16 = self.kb.dequant_int4(bm.w2_t_qw, bm.w2_t_sc, bm.w2_t_zr, out=s_buf)
                ffn_out = torch.matmul(swiglu_out, w2t_bf16)
            elif layer.w13 is None and layer.cascaded_mlp is not None:
                # Zero-redundant-VRAM prefill using cascaded W1, W3, and W2_T (7680 x 2048) via shared scratch
                cm = layer.cascaded_mlp
                inter = cm.w1_qw.shape[0]
                hid = cm.w1_qw.shape[1] * 8
                s_buf = scratch[: inter * hid].view(inter, hid) if (scratch is not None and scratch.numel() >= inter * hid) else None
                w1_bf16 = self.kb.dequant_int4(cm.w1_qw, cm.w1_sc, cm.w1_zr, out=s_buf)
                gate = F.linear(ffn_in, w1_bf16)
                if collect_gate_samples is not None:
                    collect_gate_samples[layer_idx] = F.silu(gate.float()).detach()
                w3_bf16 = self.kb.dequant_int4(cm.w3_qw, cm.w3_sc, cm.w3_zr, out=s_buf)
                up = F.linear(ffn_in, w3_bf16)
                swiglu_out = self.kb.swiglu(torch.cat([gate, up], dim=-1), use_poly=self.use_poly_swiglu)
                w2t_bf16 = self.kb.dequant_int4(cm.w2_t_qw, cm.w2_t_sc, cm.w2_t_zr, out=s_buf)
                ffn_out = torch.matmul(swiglu_out, w2t_bf16)
            else:
                gate_up = layer.w13.forward(ffn_in, self.kb, scratch=scratch)
                swiglu_out = self.kb.swiglu(gate_up, use_poly=self.use_poly_swiglu)
                ffn_out = layer.w2.forward(swiglu_out, self.kb, scratch=scratch)
            h = self.kb.sandwich_norm_residual(ffn_out, h, layer.post_ffn_norm, eps)

        h = self.kb.rmsnorm(h, self.embedding_norm, eps)
        if return_all_logits:
            return self.lm_head.forward(h, self.kb, scratch=scratch)
        last_h = h[:, -1, :].contiguous()  # (B, 2048)
        return self.lm_head.forward(last_h, self.kb, scratch=scratch)

    @torch.inference_mode()
    def calibrate_bitplane_thresholds(
        self,
        sample_ids: torch.Tensor,
        target_keep_frac: Optional[float] = None,
    ) -> List[float]:
        """Calibrate per-layer MSB-2bit gate thresholds on real prompt activations (< 0.3s)."""
        keep_frac = self.target_keep_frac if target_keep_frac is None else float(target_keep_frac)
        if sample_ids.ndim == 1:
            sample_ids = sample_ids.unsqueeze(0)
        inp = sample_ids.to(self.device, dtype=torch.long)
        bsz, seq_len = inp.shape

        self.cache.reset_all(clear_prefix_cache=True)
        full_slots_all: List[List[int]] = []
        slid_slots_all: List[List[int]] = []
        for s_idx in range(bsz):
            fs, ss, _ = self.cache.allocate_prefill_tokens(s_idx, seq_len)
            full_slots_all.append(fs)
            slid_slots_all.append(ss)

        gate_samples: Dict[int, torch.Tensor] = {}
        _ = self._prefill_forward(
            input_ids=inp,
            start_pos=0,
            slots=list(range(bsz)),
            slot_idx_t=torch.arange(bsz, device=self.device, dtype=torch.long),
            full_slot_t=torch.tensor(full_slots_all, device=self.device, dtype=torch.long).reshape(-1),
            slid_slot_t=torch.tensor(slid_slots_all, device=self.device, dtype=torch.long).reshape(-1),
            has_prefix=False,
            return_all_logits=False,
            collect_gate_samples=gate_samples,
        )
        self.cache.reset_all(clear_prefix_cache=True)

        if gate_samples and self.kb._has_cal_gate_thresh:
            cal_map = self.kb.quant.calibrate_per_layer_gate_thresholds(
                gate_samples,
                target_keep_frac=keep_frac,
                dense_layers=(0, self.config.num_hidden_layers - 1),
            )
            for l_idx, tau in cal_map.items():
                self.layer_gate_thresh[l_idx] = float(tau)
        elif gate_samples:
            for l_idx, samp in gate_samples.items():
                if l_idx in (0, self.config.num_hidden_layers - 1):
                    self.layer_gate_thresh[l_idx] = 0.0
                else:
                    flat = samp.abs().float().flatten()
                    k = max(1, min(flat.numel(), int(round((1.0 - keep_frac) * flat.numel()))))
                    self.layer_gate_thresh[l_idx] = float(flat.kthvalue(k).values.item())

        self._bitplane_calibrated = True
        # Invalidate any previously captured graphs so new thresholds are baked into CUDAGraph
        self.graphs.clear()
        self.unrolled_graphs.clear()
        self.verify_graphs.clear()
        return list(self.layer_gate_thresh)

    @torch.inference_mode()
    def calibrate_conv_thresholds(
        self,
        sample_ids: torch.Tensor,
        conv_keep_frac: Optional[float] = None,
    ) -> List[float]:
        """Calibrate per-layer Conv output thresholds (C * shortconv) on real prompt activations (< 0.2s)."""
        keep_frac = self.conv_keep_frac if conv_keep_frac is None else float(conv_keep_frac)
        if sample_ids.ndim == 1:
            sample_ids = sample_ids.unsqueeze(0)
        inp = sample_ids.to(self.device, dtype=torch.long)
        bsz, seq_len = inp.shape

        self.cache.reset_all(clear_prefix_cache=True)
        full_slots_all: List[List[int]] = []
        slid_slots_all: List[List[int]] = []
        for s_idx in range(bsz):
            fs, ss, _ = self.cache.allocate_prefill_tokens(s_idx, seq_len)
            full_slots_all.append(fs)
            slid_slots_all.append(ss)

        conv_samples: Dict[int, torch.Tensor] = {}
        _ = self._prefill_forward(
            input_ids=inp,
            start_pos=0,
            slots=list(range(bsz)),
            slot_idx_t=torch.arange(bsz, device=self.device, dtype=torch.long),
            full_slot_t=torch.tensor(full_slots_all, device=self.device, dtype=torch.long).reshape(-1),
            slid_slot_t=torch.tensor(slid_slots_all, device=self.device, dtype=torch.long).reshape(-1),
            has_prefix=False,
            return_all_logits=False,
            collect_conv_samples=conv_samples,
        )
        self.cache.reset_all(clear_prefix_cache=True)

        for l_idx, samp in conv_samples.items():
            if keep_frac >= 1.0:
                self.layer_conv_thresh[l_idx] = 0.0
            else:
                flat = samp.abs().float().flatten()
                k = max(1, min(flat.numel(), int(round((1.0 - keep_frac) * flat.numel()))))
                self.layer_conv_thresh[l_idx] = float(flat.kthvalue(k).values.item())

        self._conv_calibrated = True
        self.graphs.clear()
        self.unrolled_graphs.clear()
        self.verify_graphs.clear()
        return list(self.layer_conv_thresh)

    def _w4a8_or_w4a16_linear(
        self,
        x: torch.Tensor,
        weight: FusedLinearWeight,
        q8_buf: Optional[torch.Tensor],
        sc_buf: Optional[torch.Tensor],
        sum_buf: Optional[torch.Tensor],
        is_w2: bool = False,
    ) -> torch.Tensor:
        """Run W4A8 __dp4a GEMV for B <= 8 when enabled (full W4A8 or W2-only hybrid), else LOP3 W4A16."""
        bsz = x.shape[0]
        use_dp4a = self.is_w4a8 or (self.is_w4a8_w2_only and is_w2)
        if (
            use_dp4a
            and weight.is_int4
            and not weight.use_hadamard
            and x.ndim == 2
            and bsz <= 8
            and self.kb._has_quant_q8
            and self.kb._has_w4a8_gemv
            and q8_buf is not None
        ):
            xq, xs, xsum = self.kb.quant_int8_g128_pack(
                x, out_q8=q8_buf[:bsz], out_scales=sc_buf[:bsz], out_sums=sum_buf[:bsz]
            )
            return self.kb.w4a8_dp4a_gemv(xq, xs, xsum, weight.qweight, weight.scales, weight.zeros)
        return weight.forward(x, self.kb, scratch=self._dequant_scratch)

    # -----------------------------------------------------------------------
    # Single-Step Decode Forward (CUDAGraph-Capturable, Zero Allocation!)
    # -----------------------------------------------------------------------

    def _decode_forward_hidden(
        self,
        token_ids: torch.Tensor,  # (B,) int64
    ) -> torch.Tensor:
        """Pure GPU single-step decode up through final embedding_norm -> (B, 2048) BF16.

        100% CUDAGraph-capturable: zero CPU-GPU syncs, zero dynamic tensor shapes,
        and zero multi-GB temp allocations (uses shared self._dequant_scratch + Moonshot M2!).
        """
        bsz = token_ids.shape[0]
        eps = self.config.norm_eps
        scratch = self._dequant_scratch

        positions = self.cache.positions[:bsz]
        seq_lens = self.cache.seq_lens[:bsz]
        full_slots = self.cache.full_slot_mapping[:bsz]
        slid_slots = self.cache.sliding_slot_mapping[:bsz]
        full_bt = self.cache.full_block_tables[:bsz]
        slid_bt = self.cache.sliding_block_tables[:bsz]

        # Experiment 5: Fused embed + 4x RoPE gather in 1 kernel for B=1 (-42 us/tok, 0-loss!)
        if bsz == 1 and self.kb._has_fused_embed_rope:
            h, full_cos_b, full_sin_b, slid_cos_b, slid_sin_b = self.kb.fused_embed_rope_gather_b1(
                token_ids,
                positions,
                self.embed_tokens,
                self.full_cos,
                self.full_sin,
                self.sliding_cos,
                self.sliding_sin,
                out_h=self._b1_embed_h,
                out_fcos=self._b1_fcos,
                out_fsin=self._b1_fsin,
                out_scos=self._b1_scos,
                out_ssin=self._b1_ssin,
            )
        else:
            h = F.embedding(token_ids, self.embed_tokens)  # (B, 2048) BF16
            pos_long = positions.long()
            full_cos_b = self.full_cos.index_select(0, pos_long)
            full_sin_b = self.full_sin.index_select(0, pos_long)
            slid_cos_b = self.sliding_cos.index_select(0, pos_long)
            slid_sin_b = self.sliding_sin.index_select(0, pos_long)

        use_m2_ffn = self.is_w4a16 and bsz <= 8 and self.kb._has_fused_norm_w13_swiglu
        use_w4a8 = self.is_w4a8 and bsz <= 8 and self.kb._has_rmsnorm_q8 and self.kb._has_w4a8_gemv
        use_exp5_op_sand = (
            bsz == 1 and self.is_w4a16 and (not use_w4a8) and self.kb._has_fused_gemv2048_sand
        )
        use_w5a_epilogue = (
            bsz == 1
            and (self.is_cascaded or self.is_bitplane or self.is_v7_w3 or self.is_v8_bp_lop3)
            and (self.kb._has_casc_w2t_fused_epilogue or self.kb._has_casc_w2t_w3)
            and self.kb._casc_w1_takes_reset_count
        )
        if use_w5a_epilogue and self._casc_active_count is not None:
            self._casc_active_count.zero_()
        if self._bp1_out_count is not None:
            self._bp1_out_count.zero_()

        precomputed_op_norm: Optional[torch.Tensor] = None
        prev_used_bp1 = False
        num_layers = len(self.layers)

        for layer_idx, layer in enumerate(self.layers):
            residual = h
            if precomputed_op_norm is not None:
                h_norm = precomputed_op_norm
                precomputed_op_norm = None
            else:
                h_norm = self.kb.rmsnorm(h, layer.operator_norm, eps)

            op_sand_done = False
            if isinstance(layer, _ConvLayerWeights):
                c_idx = self.cache.layer_to_conv_idx[layer_idx]
                conv_state = self.cache.conv_states[c_idx][:bsz]
                if bsz == 1 and layer.out_proj_t_qw is not None:
                    # Experiment 6: LFM3-specialized Conv-Sparse (W3A16 inner / W4A16 outer) + K-Transposed out_proj_t!
                    c_tau = self.layer_conv_thresh[layer_idx]
                    if layer.in_proj.is_w3 and self.kb._has_conv_sparse_w3:
                        self.kb.fused_conv_inproj_shortconv_l7_sparse_w3a16(
                            h_norm,
                            layer.in_proj.q_lo,
                            layer.in_proj.q_hi,
                            layer.in_proj.scales,
                            layer.in_proj.zeros,
                            conv_state,
                            layer.conv_weight,
                            c_tau,
                            self._casc_active_ids,
                            self._casc_active_act,
                            self._casc_active_count,
                            reset_count=prev_used_bp1,
                        )
                    else:
                        self.kb.fused_conv_inproj_shortconv_l7_sparse_w4a16(
                            h_norm,
                            layer.in_proj.qweight,
                            layer.in_proj.scales,
                            layer.in_proj.zeros,
                            conv_state,
                            layer.conv_weight,
                            c_tau,
                            self._casc_active_ids,
                            self._casc_active_act,
                            self._casc_active_count,
                            reset_count=prev_used_bp1,
                        )
                    prev_used_bp1 = False
                    h = self.kb.ktransposed_sparse_w2_sandwich_residual_w4a16(
                        self._casc_active_ids,
                        self._casc_active_act,
                        self._casc_active_count,
                        layer.out_proj_t_qw,
                        layer.out_proj_t_sc,
                        layer.out_proj_t_zr,
                        residual=residual,
                        post_norm_w=layer.post_operator_norm,
                        eps=eps,
                        self_reset_count=True,
                    )
                    op_sand_done = True
                else:
                    if layer.in_proj_interleaved and bsz == 1 and self.kb._has_fused_conv_l7 and not use_w4a8:
                        y = self.kb.fused_conv_inproj_shortconv_l7_w4a16(
                            h_norm,
                            layer.in_proj.qweight,
                            layer.in_proj.scales,
                            layer.in_proj.zeros,
                            conv_state,
                            layer.conv_weight,
                        )
                    else:
                        bcx = self._w4a8_or_w4a16_linear(
                            h_norm, layer.in_proj, self._q8_2048, self._q8_sc_2048, self._q8_sum_2048
                        )
                        if layer.in_proj_interleaved:
                            bcx_3 = bcx.view(bsz, self.config.hidden_size, 3)
                            bcx = torch.cat([bcx_3[..., 0], bcx_3[..., 1], bcx_3[..., 2]], dim=-1).contiguous()
                        y = self.kb.shortconv_decode(bcx, conv_state, layer.conv_weight)
                    if (
                        use_exp5_op_sand
                        and layer.out_proj is not None
                        and layer.out_proj.is_int4
                        and (not layer.out_proj.use_hadamard)
                        and (not layer.out_proj.is_w3)
                    ):
                        h = self.kb.fused_int4_gemv_2048_sandwich_residual_bf16(
                            y,
                            layer.out_proj.qweight,
                            layer.out_proj.scales,
                            layer.out_proj.zeros,
                            residual,
                            layer.post_operator_norm,
                            eps=eps,
                        )
                        op_sand_done = True
                    else:
                        op_out = self._w4a8_or_w4a16_linear(
                            y, layer.out_proj, self._q8_2048, self._q8_sc_2048, self._q8_sum_2048
                        )
            else:
                qkvg = self._w4a8_or_w4a16_linear(
                    h_norm, layer.qkvg, self._q8_2048, self._q8_sc_2048, self._q8_sum_2048
                )
                if layer.layer_type == "sliding_attention":
                    s_idx = self.cache.layer_to_sliding_idx[layer_idx]
                    if self.cache.use_int8_kv:
                        k_ci8 = self.cache.sliding_k_cache_i8[s_idx]
                        v_ci8 = self.cache.sliding_v_cache_i8[s_idx]
                        k_sc = self.cache.sliding_k_scales[s_idx]
                        v_sc = self.cache.sliding_v_scales[s_idx]
                        q_rot, gate = self.kb.qk_norm_rope_kv_write_int8(
                            qkvg, layer.q_norm, layer.k_norm, slid_cos_b, slid_sin_b,
                            k_ci8, v_ci8, k_sc, v_sc, slid_slots, eps,
                        )
                        attn_out = self.kb.paged_gqa_decode_gated_int8(
                            q_rot, gate, k_ci8, v_ci8, k_sc, v_sc, slid_bt, seq_lens, self.config.sliding_window
                        )
                    else:
                        k_cache = self.cache.sliding_k_cache[s_idx]
                        v_cache = self.cache.sliding_v_cache[s_idx]
                        q_rot, gate = self.kb.qk_norm_rope_kv_write(
                            qkvg, layer.q_norm, layer.k_norm, slid_cos_b, slid_sin_b, k_cache, v_cache, slid_slots, eps
                        )
                        attn_out = self.kb.paged_gqa_decode_gated(
                            q_rot, gate, k_cache, v_cache, slid_bt, seq_lens, self.config.sliding_window
                        )
                else:
                    f_idx = self.cache.layer_to_full_idx[layer_idx]
                    if self.cache.use_int8_kv:
                        k_ci8 = self.cache.full_k_cache_i8[f_idx]
                        v_ci8 = self.cache.full_v_cache_i8[f_idx]
                        k_sc = self.cache.full_k_scales[f_idx]
                        v_sc = self.cache.full_v_scales[f_idx]
                        q_rot, gate = self.kb.qk_norm_rope_kv_write_int8(
                            qkvg, layer.q_norm, layer.k_norm, full_cos_b, full_sin_b,
                            k_ci8, v_ci8, k_sc, v_sc, full_slots, eps,
                        )
                        attn_out = self.kb.paged_gqa_decode_gated_int8(
                            q_rot, gate, k_ci8, v_ci8, k_sc, v_sc, full_bt, seq_lens, 0
                        )
                    else:
                        k_cache = self.cache.full_k_cache[f_idx]
                        v_cache = self.cache.full_v_cache[f_idx]
                        q_rot, gate = self.kb.qk_norm_rope_kv_write(
                            qkvg, layer.q_norm, layer.k_norm, full_cos_b, full_sin_b, k_cache, v_cache, full_slots, eps
                        )
                        attn_out = self.kb.paged_gqa_decode_gated(
                            q_rot, gate, k_cache, v_cache, full_bt, seq_lens, 0
                        )
                if (
                    use_exp5_op_sand
                    and layer.o_proj.is_int4
                    and (not layer.o_proj.use_hadamard)
                    and (not layer.o_proj.is_w3)
                ):
                    h = self.kb.fused_int4_gemv_2048_sandwich_residual_bf16(
                        attn_out,
                        layer.o_proj.qweight,
                        layer.o_proj.scales,
                        layer.o_proj.zeros,
                        residual,
                        layer.post_operator_norm,
                        eps=eps,
                    )
                    op_sand_done = True
                else:
                    op_out = self._w4a8_or_w4a16_linear(
                        attn_out, layer.o_proj, self._q8_2048, self._q8_sc_2048, self._q8_sum_2048
                    )

            # Sandwich post-operator norm + residual (+ optional fused pre-FFN norm on non-M2/non-cascaded path)
            ffn_in_pre: Optional[torch.Tensor] = None
            if not op_sand_done:
                ffn_needs_separate_norm = (
                    not (bsz == 1 and layer.bitplane_1b3b_mlp is not None)
                    and not (bsz == 1 and layer.bitplane_lop3_mlp is not None)
                    and not (bsz == 1 and layer.w3_cascaded_mlp is not None)
                    and not (bsz == 1 and layer.bitplane_mlp is not None)
                    and not (bsz == 1 and layer.cascaded_mlp is not None)
                    and not (bsz == 1 and layer.w13_e8p is not None and self.kb._has_e8p_ffn)
                    and not (use_m2_ffn and layer.w13 is not None and not layer.w13.use_hadamard)
                )
                if ffn_needs_separate_norm and self.kb._has_fused_sandwich_prenorm:
                    h, ffn_in_pre = self.kb.fused_sandwich_res_prenorm_bf16(
                        op_out, residual, layer.post_operator_norm, layer.ffn_norm, eps=eps
                    )
                else:
                    h = self.kb.sandwich_norm_residual(op_out, residual, layer.post_operator_norm, eps)

            # FFN: Exp 7 1-Bit/3-Bit -> Exp 4 2-Bit LOP3 -> Wave 7 W3A16 -> Wave 6 BitPlane W4A8 -> Cascaded -> M2
            if bsz == 1 and layer.bitplane_1b3b_mlp is not None:
                bp1 = layer.bitplane_1b3b_mlp
                self.kb.cascaded_w1_sign_scout_1bit(
                    h,
                    layer.ffn_norm,
                    bp1.w1_b1,
                    bp1.w1_sc,
                    bp1.w1_zr,
                    self.scout_1bit_thresh,
                    self._casc_active_ids,
                    self._bp_msb_partial,
                    self._casc_active_count,
                    eps=eps,
                    use_poly=self.use_poly_swiglu,
                    x_norm_out=self._casc_x_norm,
                    reset_count=True,
                )
                self.kb.fused_w1_r3_refine_rethresh_w3_w4a16(
                    self._casc_x_norm,
                    self._casc_active_ids,
                    self._bp_msb_partial,
                    self._casc_active_count,
                    bp1.w1_r3_lo,
                    bp1.w1_r3_hi,
                    bp1.w1_sc,
                    bp1.w3_qw,
                    bp1.w3_sc,
                    bp1.w3_zr,
                    self.cascaded_gate_thresh,
                    self._bp1_out_ids,
                    self._casc_active_act,
                    self._bp1_out_count,
                    use_poly=self.use_poly_swiglu,
                    reset_out_count=False,
                )
                next_op_norm = (
                    self.layers[layer_idx + 1].operator_norm if (layer_idx + 1 < num_layers) else None
                )
                h = self.kb.ktransposed_sparse_w2_sandwich_residual_w4a16(
                    self._bp1_out_ids,
                    self._casc_active_act,
                    self._bp1_out_count,
                    bp1.w2_t_qw,
                    bp1.w2_t_sc,
                    bp1.w2_t_zr,
                    residual=h,
                    post_norm_w=layer.post_ffn_norm,
                    eps=eps,
                    next_norm_w=next_op_norm,
                    x_next_norm_out=self._next_op_norm_buf if next_op_norm is not None else None,
                    self_reset_count=True,
                )
                prev_used_bp1 = True
                if next_op_norm is not None:
                    precomputed_op_norm = self._next_op_norm_buf
                continue
            elif bsz == 1 and layer.bitplane_lop3_mlp is not None:
                bp = layer.bitplane_lop3_mlp
                is_outer = (layer_idx == 0) or (layer_idx == num_layers - 1)
                layer_thresh = self.outer_gate_thresh if is_outer else self.cascaded_gate_thresh
                self.kb.cascaded_w1_hi_scout_2bit_lop3(
                    h,
                    layer.ffn_norm,
                    bp.w1_hi,
                    bp.w1_sc,
                    bp.w1_zr,
                    layer_thresh,
                    self._casc_active_ids,
                    self._bp_msb_partial,
                    self._casc_active_count,
                    eps=eps,
                    use_poly=self.use_poly_swiglu,
                    x_norm_out=self._casc_x_norm,
                    reset_count=prev_used_bp1,
                )
                prev_used_bp1 = False
                self.kb.fused_w1_lo_refine_w3_w4a16(
                    self._casc_x_norm,
                    self._casc_active_ids,
                    self._bp_msb_partial,
                    self._casc_active_count,
                    bp.w1_lo,
                    bp.w1_sc,
                    bp.w3_qw,
                    bp.w3_sc,
                    bp.w3_zr,
                    active_act=self._casc_active_act,
                    use_poly=self.use_poly_swiglu,
                )
                next_op_norm = (
                    self.layers[layer_idx + 1].operator_norm if (layer_idx + 1 < num_layers) else None
                )
                h = self.kb.ktransposed_sparse_w2_sandwich_residual_w4a16(
                    self._casc_active_ids,
                    self._casc_active_act,
                    self._casc_active_count,
                    bp.w2_t_qw,
                    bp.w2_t_sc,
                    bp.w2_t_zr,
                    residual=h,
                    post_norm_w=layer.post_ffn_norm,
                    eps=eps,
                    next_norm_w=next_op_norm,
                    x_next_norm_out=self._next_op_norm_buf if next_op_norm is not None else None,
                    self_reset_count=True,
                )
                if next_op_norm is not None:
                    precomputed_op_norm = self._next_op_norm_buf
                continue
            elif bsz == 1 and layer.w3_cascaded_mlp is not None:
                wm = layer.w3_cascaded_mlp
                gate_tau = self.layer_gate_thresh[layer_idx] if self._bitplane_calibrated else self.cascaded_gate_thresh
                self.kb.cascaded_gate_w1_compact_w3a16(
                    h,
                    layer.ffn_norm,
                    wm.w1_qlo,
                    wm.w1_qhi,
                    wm.w1_sc,
                    wm.w1_zr,
                    gate_tau,
                    self._casc_active_ids,
                    self._casc_active_silu,
                    self._casc_active_count,
                    eps=eps,
                    use_poly=self.use_poly_swiglu,
                    x_norm_out=self._casc_x_norm,
                    reset_count=False,
                )
                self.kb.conditional_w3_mul_w3a16(
                    self._casc_x_norm,
                    self._casc_active_ids,
                    self._casc_active_silu,
                    self._casc_active_count,
                    wm.w3_qlo,
                    wm.w3_qhi,
                    wm.w3_sc,
                    wm.w3_zr,
                    active_act=self._casc_active_act,
                )
                next_op_norm = (
                    self.layers[layer_idx + 1].operator_norm if (layer_idx + 1 < num_layers) else None
                )
                h = self.kb.ktransposed_sparse_w2_sandwich_residual_w3a16(
                    self._casc_active_ids,
                    self._casc_active_act,
                    self._casc_active_count,
                    wm.w2t_qlo,
                    wm.w2t_qhi,
                    wm.w2t_sc,
                    wm.w2t_zr,
                    residual=h,
                    post_norm_w=layer.post_ffn_norm,
                    eps=eps,
                    next_norm_w=next_op_norm,
                    x_next_norm_out=self._next_op_norm_buf if next_op_norm is not None else None,
                    self_reset_count=True,
                )
                if next_op_norm is not None:
                    precomputed_op_norm = self._next_op_norm_buf
                continue
            elif bsz == 1 and layer.bitplane_mlp is not None:
                bm = layer.bitplane_mlp
                xq, xs, xsum = self.kb.rmsnorm_quant_int8_g128(
                    h,
                    layer.ffn_norm,
                    eps=eps,
                    out_q8=self._q8_2048[:1],
                    out_scales=self._q8_sc_2048[:1],
                    out_sums=self._q8_sum_2048[:1],
                )
                self.kb.bitplane_w1_msb2_predict_dp4a(
                    xq,
                    xs,
                    xsum,
                    bm.w1_hi_q2,
                    bm.w1_sc,
                    bm.w1_zr,
                    self.layer_gate_thresh[layer_idx],
                    self._casc_active_ids,
                    self._bp_msb_partial,
                    self._casc_active_count,
                    reset_count=(not use_w5a_epilogue),
                )
                self.kb.bitplane_w1_lsb2_refine_w3_dp4a(
                    xq,
                    xs,
                    xsum,
                    self._casc_active_ids,
                    self._bp_msb_partial,
                    self._casc_active_count,
                    bm.w1_lo_q2,
                    bm.w1_sc,
                    bm.w3_qw,
                    bm.w3_sc,
                    bm.w3_zr,
                    active_act=self._casc_active_act,
                    use_poly=self.use_poly_swiglu,
                )
                if use_w5a_epilogue:
                    next_op_norm = (
                        self.layers[layer_idx + 1].operator_norm if (layer_idx + 1 < num_layers) else None
                    )
                    h = self.kb.ktransposed_sparse_w2_sandwich_residual_w4a16(
                        self._casc_active_ids,
                        self._casc_active_act,
                        self._casc_active_count,
                        bm.w2_t_qw,
                        bm.w2_t_sc,
                        bm.w2_t_zr,
                        residual=h,
                        post_norm_w=layer.post_ffn_norm,
                        eps=eps,
                        next_norm_w=next_op_norm,
                        x_next_norm_out=self._next_op_norm_buf if next_op_norm is not None else None,
                        self_reset_count=True,
                    )
                    if next_op_norm is not None:
                        precomputed_op_norm = self._next_op_norm_buf
                    continue
                ffn_out = self.kb.ktransposed_sparse_w2_w4a16(
                    self._casc_active_ids,
                    self._casc_active_act,
                    self._casc_active_count,
                    bm.w2_t_qw,
                    bm.w2_t_sc,
                    bm.w2_t_zr,
                )
            elif bsz == 1 and layer.cascaded_mlp is not None:
                cm = layer.cascaded_mlp
                gate_tau = (
                    self.layer_gate_thresh[layer_idx] if self.is_hybrid_cascaded else self.cascaded_gate_thresh
                )
                self.kb.cascaded_gate_w1_compact_w4a16(
                    h,
                    layer.ffn_norm,
                    cm.w1_qw,
                    cm.w1_sc,
                    cm.w1_zr,
                    gate_tau,
                    self._casc_active_ids,
                    self._casc_active_silu,
                    self._casc_active_count,
                    eps=eps,
                    use_poly=self.use_poly_swiglu,
                    x_norm_out=self._casc_x_norm,
                    reset_count=(not use_w5a_epilogue),
                )
                self.kb.conditional_w3_mul_w4a16(
                    self._casc_x_norm,
                    self._casc_active_ids,
                    self._casc_active_silu,
                    self._casc_active_count,
                    cm.w3_qw,
                    cm.w3_sc,
                    cm.w3_zr,
                    active_act=self._casc_active_act,
                )
                if use_w5a_epilogue:
                    next_op_norm = (
                        self.layers[layer_idx + 1].operator_norm if (layer_idx + 1 < num_layers) else None
                    )
                    h = self.kb.ktransposed_sparse_w2_sandwich_residual_w4a16(
                        self._casc_active_ids,
                        self._casc_active_act,
                        self._casc_active_count,
                        cm.w2_t_qw,
                        cm.w2_t_sc,
                        cm.w2_t_zr,
                        residual=h,
                        post_norm_w=layer.post_ffn_norm,
                        eps=eps,
                        next_norm_w=next_op_norm,
                        x_next_norm_out=self._next_op_norm_buf if next_op_norm is not None else None,
                        self_reset_count=True,
                    )
                    if next_op_norm is not None:
                        precomputed_op_norm = self._next_op_norm_buf
                    continue
                ffn_out = self.kb.ktransposed_sparse_w2_w4a16(
                    self._casc_active_ids,
                    self._casc_active_act,
                    self._casc_active_count,
                    cm.w2_t_qw,
                    cm.w2_t_sc,
                    cm.w2_t_zr,
                )
            else:
                if bsz == 1 and layer.w13_e8p is not None and self.kb._has_e8p_ffn:
                    swiglu_out = self.kb.fused_norm_w1w3_swiglu_e8p(
                        h,
                        layer.ffn_norm,
                        layer.w13_e8p.codes,
                        layer.w13_e8p.scales,
                        layer.w13_e8p.lut_256,
                        eps=eps,
                        use_poly=self.use_poly_swiglu,
                    )
                elif use_m2_ffn and layer.w13 is not None and not layer.w13.use_hadamard:
                    swiglu_out = self.kb.fused_norm_w1w3_swiglu_w4a16(
                        h,
                        layer.ffn_norm,
                        layer.w13.qweight,
                        layer.w13.scales,
                        layer.w13.zeros,
                        eps=eps,
                        use_poly=self.use_poly_swiglu,
                    )
                else:
                    ffn_in = ffn_in_pre if ffn_in_pre is not None else self.kb.rmsnorm(h, layer.ffn_norm, eps)
                    gate_up = layer.w13.forward(ffn_in, self.kb, scratch=scratch)
                    swiglu_out = self.kb.swiglu(gate_up, use_poly=self.use_poly_swiglu)

                if bsz == 1 and layer.use_sparse_w2 and self.kb._has_sparse_w2:
                    ffn_out = self.kb.dynamic_sparse_w2_w4a16(
                        swiglu_out,
                        layer.w2.qweight,
                        layer.w2.scales,
                        layer.w2.zeros,
                        thresh=self.sparse_w2_thresh,
                    )
                else:
                    ffn_out = self._w4a8_or_w4a16_linear(
                        swiglu_out, layer.w2, self._q8_7680, self._q8_sc_7680, self._q8_sum_7680, is_w2=True
                    )
            # Fuse post-FFN sandwich norm + residual + next layer's operator_norm when available!
            if self.kb._has_fused_sandwich_prenorm and (layer_idx + 1 < num_layers):
                h, precomputed_op_norm = self.kb.fused_sandwich_res_prenorm_bf16(
                    ffn_out, h, layer.post_ffn_norm, self.layers[layer_idx + 1].operator_norm, eps=eps
                )
            else:
                h = self.kb.sandwich_norm_residual(ffn_out, h, layer.post_ffn_norm, eps)

        return self.kb.rmsnorm(h, self.embedding_norm, eps)

    def _decode_forward_static(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Single-step decode returning full logits (B, 128000) BF16."""
        h = self._decode_forward_hidden(token_ids)
        return self.lm_head.forward(h, self.kb, scratch=self._dequant_scratch)

    def _decode_forward_static_greedy(self, token_ids: torch.Tensor) -> torch.Tensor:
        """Single-step greedy decode returning next_token_ids (B,) int64 directly.

        Uses Wave 3 Coarse-to-Fine 45us lm_head when enabled, else Moonshot M1 w4a16_lm_head_argmax!
        """
        h = self._decode_forward_hidden(token_ids)
        if self.c2f_lm_head is not None and token_ids.shape[0] <= 8 and self.kb._has_c2f_lm_head:
            c2f = self.c2f_lm_head
            return self.kb.coarse_to_fine_lm_head_argmax(
                h,
                c2f.v_proj,
                c2f.u_qweight,
                c2f.u_scales,
                c2f.u_zeros,
                c2f.full_qweight,
                c2f.full_scales,
                c2f.full_zeros,
                perm_ids=c2f.perm_ids,
            )
        return self.lm_head.forward_argmax(h, self.kb, scratch=self._dequant_scratch)

    # -----------------------------------------------------------------------
    # CUDAGraph Pool Capture & Replay
    # -----------------------------------------------------------------------

    @torch.inference_mode()
    def capture_graph(self, batch_size: int) -> _CUDAGraphBucket:
        """Capture a CUDAGraph for decode batch size `batch_size` (safe scratch state)."""
        if batch_size in self.graphs:
            return self.graphs[batch_size]
        if batch_size > self.max_batch:
            raise ValueError(f"batch_size={batch_size} exceeds max_batch={self.max_batch}")

        # Point static metadata safely at scratch block 0 during warmup + capture
        saved_fbt = self.cache.full_block_tables[:batch_size].clone()
        saved_sbt = self.cache.sliding_block_tables[:batch_size].clone()
        saved_fsm = self.cache.full_slot_mapping[:batch_size].clone()
        saved_ssm = self.cache.sliding_slot_mapping[:batch_size].clone()
        saved_pos = self.cache.positions[:batch_size].clone()
        saved_len = self.cache.seq_lens[:batch_size].clone()
        saved_conv = [cs[:batch_size].clone() for cs in self.cache.conv_states]

        self.cache.full_block_tables[:batch_size].zero_()
        self.cache.sliding_block_tables[:batch_size].zero_()
        self.cache.full_slot_mapping[:batch_size].zero_()
        self.cache.sliding_slot_mapping[:batch_size].zero_()
        self.cache.positions[:batch_size].fill_(0)
        self.cache.seq_lens[:batch_size].fill_(1)

        g_token_ids = torch.zeros((batch_size,), device=self.device, dtype=torch.long)

        # Warmup on side stream before capture
        s = torch.cuda.Stream(device=self.device)
        s.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(s):
            for _ in range(3):
                _ = self._decode_forward_static_greedy(g_token_ids)
        torch.cuda.current_stream(self.device).wait_stream(s)
        torch.cuda.synchronize(self.device)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            g_next_tokens = self._decode_forward_static_greedy(g_token_ids)

        torch.cuda.synchronize(self.device)

        # Restore original active cache metadata & conv states
        self.cache.full_block_tables[:batch_size].copy_(saved_fbt)
        self.cache.sliding_block_tables[:batch_size].copy_(saved_sbt)
        self.cache.full_slot_mapping[:batch_size].copy_(saved_fsm)
        self.cache.sliding_slot_mapping[:batch_size].copy_(saved_ssm)
        self.cache.positions[:batch_size].copy_(saved_pos)
        self.cache.seq_lens[:batch_size].copy_(saved_len)
        for cs, sc in zip(self.cache.conv_states, saved_conv):
            cs[:batch_size].copy_(sc)

        bucket = _CUDAGraphBucket(
            batch_size=batch_size,
            graph=graph,
            token_ids=g_token_ids,
            next_tokens=g_next_tokens,
            logits=None,
        )
        self.graphs[batch_size] = bucket
        return bucket

    def capture_all_graphs(self) -> None:
        for b in self.graph_batch_sizes:
            self.capture_graph(b)

    @torch.inference_mode()
    def capture_unrolled_b1_graph(self, unroll: int = 16) -> _UnrolledB1GraphBucket:
        """Capture ONE Zero-Python CUDAGraph executing `unroll` consecutive B=1 decode steps on GPU."""
        if unroll in self.unrolled_graphs:
            return self.unrolled_graphs[unroll]

        # Save active cache metadata & conv states; point safely to scratch block 0 during warmup + capture
        saved_fbt = self.cache.full_block_tables[:1].clone()
        saved_sbt = self.cache.sliding_block_tables[:1].clone()
        saved_fsm = self.cache.full_slot_mapping[:1].clone()
        saved_ssm = self.cache.sliding_slot_mapping[:1].clone()
        saved_pos = self.cache.positions[:1].clone()
        saved_len = self.cache.seq_lens[:1].clone()
        saved_conv = [cs[:1].clone() for cs in self.cache.conv_states]

        self.cache.full_block_tables[:1].zero_()
        self.cache.sliding_block_tables[:1].zero_()
        self.cache.full_slot_mapping[:1].zero_()
        self.cache.sliding_slot_mapping[:1].zero_()
        self.cache.positions[:1].fill_(0)
        self.cache.seq_lens[:1].fill_(1)

        g_token_ids = torch.zeros((1,), device=self.device, dtype=torch.long)
        g_out_tokens = torch.zeros((unroll,), device=self.device, dtype=torch.long)

        # Warmup on side stream before capture
        s = torch.cuda.Stream(device=self.device)
        s.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(s):
            for _ in range(2):
                self.cache.positions[:1].fill_(0)
                self.cache.seq_lens[:1].fill_(1)
                self.cache.full_slot_mapping[:1].zero_()
                self.cache.sliding_slot_mapping[:1].zero_()
                next_tok = self._decode_forward_static_greedy(g_token_ids)
                self.kb.advance_b1_decode_state_gpu(
                    next_tok,
                    g_token_ids,
                    g_out_tokens,
                    self.cache.positions,
                    self.cache.seq_lens,
                    self.cache.full_slot_mapping,
                    self.cache.sliding_slot_mapping,
                    self.cache.full_block_tables,
                    self.cache.sliding_block_tables,
                    0,
                    self.cache.block_size,
                    self.config.sliding_window,
                )
        torch.cuda.current_stream(self.device).wait_stream(s)
        torch.cuda.synchronize(self.device)

        # Reset scratch state to pos=0 before capturing all `unroll` steps
        self.cache.positions[:1].fill_(0)
        self.cache.seq_lens[:1].fill_(1)
        self.cache.full_slot_mapping[:1].zero_()
        self.cache.sliding_slot_mapping[:1].zero_()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            for u in range(unroll):
                next_tok = self._decode_forward_static_greedy(g_token_ids)
                self.kb.advance_b1_decode_state_gpu(
                    next_tok,
                    g_token_ids,
                    g_out_tokens,
                    self.cache.positions,
                    self.cache.seq_lens,
                    self.cache.full_slot_mapping,
                    self.cache.sliding_slot_mapping,
                    self.cache.full_block_tables,
                    self.cache.sliding_block_tables,
                    u,
                    self.cache.block_size,
                    self.config.sliding_window,
                )

        torch.cuda.synchronize(self.device)

        # Restore original active cache metadata & conv states
        self.cache.full_block_tables[:1].copy_(saved_fbt)
        self.cache.sliding_block_tables[:1].copy_(saved_sbt)
        self.cache.full_slot_mapping[:1].copy_(saved_fsm)
        self.cache.sliding_slot_mapping[:1].copy_(saved_ssm)
        self.cache.positions[:1].copy_(saved_pos)
        self.cache.seq_lens[:1].copy_(saved_len)
        for cs, sc in zip(self.cache.conv_states, saved_conv):
            cs[:1].copy_(sc)

        bucket = _UnrolledB1GraphBucket(
            unroll=unroll,
            graph=graph,
            token_ids=g_token_ids,
            out_tokens=g_out_tokens,
        )
        self.unrolled_graphs[unroll] = bucket
        return bucket

    def _select_graph_bucket(self, b_act: int) -> int:
        for b in self.graph_batch_sizes:
            if b >= b_act:
                return b
        return b_act

    @torch.inference_mode()
    def decode_step_slots(
        self,
        tokens: Sequence[int] | torch.Tensor,
        active_slots: Sequence[int],
        use_cuda_graph: bool = True,
        return_logits: bool = False,
    ) -> torch.Tensor:
        """Execute 1 decode step for active contiguous slots 0..B_act-1."""
        b_act = len(active_slots)
        b_cap = self._select_graph_bucket(b_act) if use_cuda_graph else b_act

        self.cache.prepare_decode_step(active_slots, pad_to_batch=b_cap)

        if isinstance(tokens, torch.Tensor):
            tok_t = tokens.to(device=self.device, dtype=torch.long)
        else:
            tok_t = torch.tensor(list(tokens), device=self.device, dtype=torch.long)

        if use_cuda_graph and (not return_logits) and b_cap <= self.max_batch:
            bucket = self.capture_graph(b_cap)
            bucket.token_ids[:b_act].copy_(tok_t, non_blocking=True)
            if b_cap > b_act:
                bucket.token_ids[b_act:b_cap].zero_()
            bucket.graph.replay()
            return bucket.next_tokens[:b_act]

        if b_cap > b_act:
            padded = torch.zeros((b_cap,), device=self.device, dtype=torch.long)
            padded[:b_act] = tok_t
            tok_t = padded
        logits = self._decode_forward_static(tok_t)
        if return_logits:
            return logits[:b_act]
        return logits[:b_act].argmax(dim=-1)

    # -----------------------------------------------------------------------
    # High-Level Generation APIs (Static Batch, Speculative B=1, Continuous)
    # -----------------------------------------------------------------------

    @torch.inference_mode()
    def generate_batch(
        self,
        prompts: Sequence[Sequence[int]] | torch.Tensor,
        max_new_tokens: int = 64,
        use_cuda_graph: bool = True,
        ignore_eos: bool = True,
        unroll_b1: int = 16,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Generate `max_new_tokens` for a batch of uniform-length token-ID prompts.

        Returns (generated_sequences [B, T_prompt + max_new_tokens], timing_stats).
        """
        if isinstance(prompts, torch.Tensor):
            inp = prompts.to(device=self.device, dtype=torch.long)
        else:
            inp = torch.tensor(list(prompts), device=self.device, dtype=torch.long)
        if inp.ndim == 1:
            inp = inp.unsqueeze(0)
        bsz, prompt_len = inp.shape

        # Auto-calibrate per-layer gate / conv thresholds on first prompt if not yet calibrated
        if (self.is_bitplane or self.is_hybrid_cascaded) and not self._bitplane_calibrated:
            self.calibrate_bitplane_thresholds(inp[:1], target_keep_frac=self.target_keep_frac)
        if self.is_v9_conv_sparse and not self._conv_calibrated:
            self.calibrate_conv_thresholds(inp[:1], conv_keep_frac=self.conv_keep_frac)

        # Speculative fast path for B=1 in speculative modes
        if self.mode == "alien_v5_self_spec" and bsz == 1:
            return self._generate_b1_self_spec(inp, max_new_tokens=max_new_tokens, ignore_eos=ignore_eos)
        if self.mode in ("alien_speculative", "alien_v4_cascaded_spec", "alien_v6_w4a8_spec") and bsz == 1:
            return self._generate_b1_alien_speculative(inp, max_new_tokens=max_new_tokens, ignore_eos=ignore_eos)
        if self.mode == "w4a16_speculative" and bsz == 1:
            return self._generate_b1_speculative(inp, max_new_tokens=max_new_tokens, ignore_eos=ignore_eos)

        use_unrolled_b1 = (
            bsz == 1
            and use_cuda_graph
            and unroll_b1 > 1
            and (max_new_tokens - 1) >= unroll_b1
            and self.kb._has_advance_b1_state
        )

        if use_cuda_graph:
            self.capture_graph(self._select_graph_bucket(bsz))
            if use_unrolled_b1:
                u_bkt = self.capture_unrolled_b1_graph(unroll_b1)

        self.cache.reset_all(clear_prefix_cache=True)
        slots = list(range(bsz))

        # Prefill (TTFT)
        torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()
        logits = self.prefill_batch(inp, slots=slots)
        next_tok = logits.argmax(dim=-1)  # (B,)
        torch.cuda.synchronize(self.device)
        ttft_s = time.perf_counter() - t0

        out_tokens = torch.empty((bsz, prompt_len + max_new_tokens), device=self.device, dtype=torch.long)
        out_tokens[:, :prompt_len] = inp
        out_tokens[:, prompt_len] = next_tok

        # Decode remaining max_new_tokens - 1 tokens with CUDAGraph
        t_dec0 = time.perf_counter()
        if use_unrolled_b1:
            rem_steps = max_new_tokens - 1
            n_chunks = rem_steps // unroll_b1
            self.cache.preallocate_decode_blocks(0, rem_steps)
            u_bkt.token_ids.copy_(next_tok, non_blocking=True)
            cursor = prompt_len + 1
            for _ in range(n_chunks):
                u_bkt.graph.replay()
                out_tokens[0, cursor : cursor + unroll_b1].copy_(u_bkt.out_tokens, non_blocking=True)
                cursor += unroll_b1
            self.cache.slot_seq_lens[0] += n_chunks * unroll_b1
            next_tok = u_bkt.token_ids
            for step in range(1 + n_chunks * unroll_b1, max_new_tokens):
                next_tok = self.decode_step_slots(next_tok, slots, use_cuda_graph=True)
                out_tokens[:, prompt_len + step] = next_tok
        else:
            for step in range(1, max_new_tokens):
                next_tok = self.decode_step_slots(next_tok, slots, use_cuda_graph=use_cuda_graph)
                out_tokens[:, prompt_len + step] = next_tok
        torch.cuda.synchronize(self.device)
        decode_s = max(1e-6, time.perf_counter() - t_dec0)

        decode_steps = max(1, max_new_tokens - 1)
        stats = {
            "batch_size": bsz,
            "prompt_len": prompt_len,
            "decode_tokens": max_new_tokens,
            "ttft_ms": round(ttft_s * 1000.0, 2),
            "tpot_ms": round((decode_s / decode_steps) * 1000.0, 3),
            "decode_tok_s": round((bsz * decode_steps) / decode_s, 1),
            "e2e_tok_s": round((bsz * max_new_tokens) / (ttft_s + decode_s), 1),
        }
        return out_tokens, stats

    @torch.inference_mode()
    def _generate_b1_speculative(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 64,
        ignore_eos: bool = True,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Lossless B=1 speculative decoding (Prompt/N-gram Lookup + Multi-Token Parallel Verify)."""
        # If external SpeculativeDecoder from quant_factor.py is attached, delegate to it
        if self.spec_decoder is not None and hasattr(self.spec_decoder, "generate"):
            try:
                return self.spec_decoder.generate(input_ids, max_new_tokens=max_new_tokens)
            except Exception:
                pass

        # Built-in lossless Prompt-Lookup N-gram Draft + Multi-Token Exact Verify (zero extra draft model VRAM!)
        self.capture_graph(1)
        self.cache.reset_all(clear_prefix_cache=True)
        prompt_list = input_ids[0].tolist()
        prompt_len = len(prompt_list)

        torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()
        logits = self.prefill_batch(input_ids, slots=[0])
        first_tok = int(logits[0].argmax(dim=-1).item())
        torch.cuda.synchronize(self.device)
        ttft_s = time.perf_counter() - t0

        seq = list(prompt_list) + [first_tok]
        draft_k = 5
        accepted_drafts = 0
        proposed_drafts = 0
        verify_calls = 0

        # Build O(1) suffix-lookup index for n = 2, 3, 4 (maps n-gram -> latest end index in seq)
        ngram_index: Dict[Tuple[int, ...], int] = {}

        def _index_pos(end_idx: int) -> None:
            for n in (2, 3, 4):
                if end_idx >= n:
                    ngram_index[tuple(seq[end_idx - n : end_idx])] = end_idx

        for idx in range(2, len(seq)):
            _index_pos(idx)

        t_dec0 = time.perf_counter()
        while len(seq) < prompt_len + max_new_tokens:
            remaining = prompt_len + max_new_tokens - len(seq)
            # O(1) longest-suffix lookup (n=4, 3, 2)
            draft: List[int] = []
            cur_len = len(seq)
            for n in (4, 3, 2):
                if cur_len >= n:
                    key = tuple(seq[cur_len - n : cur_len])
                    hit_end = ngram_index.get(key)
                    if hit_end is not None and hit_end < cur_len:
                        cand = seq[hit_end : min(cur_len, hit_end + min(draft_k, remaining))]
                        if len(cand) >= 2:
                            draft = cand
                            break

            if not draft:
                # Standard CUDAGraph single-token decode step
                nt = self.decode_step_slots([seq[-1]], [0], use_cuda_graph=True)
                _index_pos(len(seq))
                seq.append(int(nt[0].item()))
                continue

            # Save conv state snapshot before speculative verification
            base_len = self.cache.slot_seq_lens[0]
            conv_backup = [cs[0].clone() for cs in self.cache.conv_states]

            # Verify [last_tok] + draft in a single multi-token forward pass
            verify_in = [seq[-1]] + draft
            proposed_drafts += len(draft)
            verify_calls += 1
            fs, ss, start_pos = self.cache.allocate_prefill_tokens(0, len(verify_in))
            v_logits = self._prefill_forward(
                input_ids=torch.tensor([verify_in], device=self.device, dtype=torch.long),
                start_pos=start_pos,
                slots=[0],
                slot_idx_t=torch.tensor([0], device=self.device, dtype=torch.long),
                full_slot_t=torch.tensor(fs, device=self.device, dtype=torch.long),
                slid_slot_t=torch.tensor(ss, device=self.device, dtype=torch.long),
                has_prefix=True,
                return_all_logits=True,
            )[0]  # (1 + K, vocab)
            preds = v_logits.argmax(dim=-1).tolist()

            # Accept longest matching prefix + 1 bonus token
            n_accept = 0
            for j, d_tok in enumerate(draft):
                if preds[j] == d_tok:
                    n_accept += 1
                else:
                    break
            accepted_drafts += n_accept
            bonus_tok = preds[n_accept]
            accepted_tokens = draft[:n_accept] + [bonus_tok]

            if n_accept < len(draft):
                # Roll back KV cache and conv state, then advance exact accepted prefix
                self.cache.rollback_slot(0, base_len)
                for c_idx, cs in enumerate(self.cache.conv_states):
                    cs[0].copy_(conv_backup[c_idx])
                if n_accept == 0:
                    _ = self.decode_step_slots([verify_in[0]], [0], use_cuda_graph=True)
                else:
                    replay_in = verify_in[: n_accept + 1]
                    fs_r, ss_r, sp_r = self.cache.allocate_prefill_tokens(0, len(replay_in))
                    _ = self._prefill_forward(
                        input_ids=torch.tensor([replay_in], device=self.device, dtype=torch.long),
                        start_pos=sp_r,
                        slots=[0],
                        slot_idx_t=torch.tensor([0], device=self.device, dtype=torch.long),
                        full_slot_t=torch.tensor(fs_r, device=self.device, dtype=torch.long),
                        slid_slot_t=torch.tensor(ss_r, device=self.device, dtype=torch.long),
                        has_prefix=True,
                        return_all_logits=False,
                    )

            for tok in accepted_tokens:
                if len(seq) < prompt_len + max_new_tokens:
                    _index_pos(len(seq))
                    seq.append(tok)

        torch.cuda.synchronize(self.device)
        decode_s = max(1e-6, time.perf_counter() - t_dec0)
        decode_steps = max(1, max_new_tokens - 1)
        out_t = torch.tensor([seq[: prompt_len + max_new_tokens]], device=self.device, dtype=torch.long)
        stats = {
            "batch_size": 1,
            "prompt_len": prompt_len,
            "decode_tokens": max_new_tokens,
            "ttft_ms": round(ttft_s * 1000.0, 2),
            "tpot_ms": round((decode_s / decode_steps) * 1000.0, 3),
            "decode_tok_s": round(decode_steps / decode_s, 1),
            "e2e_tok_s": round(max_new_tokens / (ttft_s + decode_s), 1),
            "spec_proposed": proposed_drafts,
            "spec_accepted": accepted_drafts,
            "spec_verify_calls": verify_calls,
            "spec_accept_rate": round(accepted_drafts / max(1, proposed_drafts), 3),
        }
        return out_t, stats

    # -----------------------------------------------------------------------
    # Wave 3: CUDAGraph M=5 Parallel Speculative Verify (Zero-Replay Rollback!)
    # -----------------------------------------------------------------------

    def _verify_forward_static_m(
        self,
        v_token_ids: torch.Tensor,      # (M,) int64
        v_positions: torch.Tensor,      # (M,) int32
        v_seq_lens: torch.Tensor,       # (M,) int32
        v_full_slots: torch.Tensor,     # (M,) int32
        v_slid_slots: torch.Tensor,     # (M,) int32
        v_full_bt: torch.Tensor,        # (M, max_blocks) int32
        v_slid_bt: torch.Tensor,        # (M, max_blocks) int32
        conv_history: List[torch.Tensor],  # 13 x (M, 2048, 7) BF16
    ) -> torch.Tensor:
        """100% CUDAGraph-capturable M-token parallel verify for slot 0.

        Uses batched int4_gemv_bf16 (ZERO dequant!) + fused_norm_w1w3_swiglu_w4a16
        + paged_gqa_decode_gated (causal via v_seq_lens = [p+1..p+M]) + fused lm_head argmax!
        Records conv_history[c_idx][t] after each token t so partial-accept rollback is O(1) with ZERO replay!
        """
        m_tok = int(v_token_ids.shape[0])
        eps = self.config.norm_eps
        scratch = self._dequant_scratch
        h = F.embedding(v_token_ids, self.embed_tokens)  # (M, 2048) BF16

        pos_long = v_positions.long()
        full_cos_m = self.full_cos.index_select(0, pos_long)
        full_sin_m = self.full_sin.index_select(0, pos_long)
        slid_cos_m = self.sliding_cos.index_select(0, pos_long)
        slid_sin_m = self.sliding_sin.index_select(0, pos_long)

        use_m2_ffn = self.is_w4a16 and m_tok <= 8 and self.kb._has_fused_norm_w13_swiglu

        for layer_idx, layer in enumerate(self.layers):
            residual = h
            h_norm = self.kb.rmsnorm(h, layer.operator_norm, eps)

            if isinstance(layer, _ConvLayerWeights):
                c_idx = self.cache.layer_to_conv_idx[layer_idx]
                conv_state_0 = self.cache.conv_states[c_idx][:1]
                # Wave 5B/6: 1-weight-read batched W4A8 __dp4a or W4A16 GEMV (M <= 8, 0-ULP bit-exact!) + M shortconv updates
                bcx = self._w4a8_or_w4a16_linear(
                    h_norm, layer.in_proj, self._q8_2048, self._q8_sc_2048, self._q8_sum_2048
                )
                if layer.in_proj_interleaved:
                    bcx_3 = bcx.view(m_tok, self.config.hidden_size, 3)
                    bcx = torch.cat([bcx_3[..., 0], bcx_3[..., 1], bcx_3[..., 2]], dim=-1).contiguous()
                y_steps = []
                for t in range(m_tok):
                    y_t = self.kb.shortconv_decode(bcx[t : t + 1], conv_state_0, layer.conv_weight)
                    conv_history[c_idx][t].copy_(conv_state_0[0])
                    y_steps.append(y_t)
                y = torch.cat(y_steps, dim=0)
                op_out = self._w4a8_or_w4a16_linear(
                    y, layer.out_proj, self._q8_2048, self._q8_sc_2048, self._q8_sum_2048
                )
            else:
                qkvg = self._w4a8_or_w4a16_linear(
                    h_norm, layer.qkvg, self._q8_2048, self._q8_sc_2048, self._q8_sum_2048
                )
                if layer.layer_type == "sliding_attention":
                    s_idx = self.cache.layer_to_sliding_idx[layer_idx]
                    if self.cache.use_int8_kv:
                        k_ci8 = self.cache.sliding_k_cache_i8[s_idx]
                        v_ci8 = self.cache.sliding_v_cache_i8[s_idx]
                        k_sc = self.cache.sliding_k_scales[s_idx]
                        v_sc = self.cache.sliding_v_scales[s_idx]
                        q_rot, gate = self.kb.qk_norm_rope_kv_write_int8(
                            qkvg, layer.q_norm, layer.k_norm, slid_cos_m, slid_sin_m,
                            k_ci8, v_ci8, k_sc, v_sc, v_slid_slots, eps,
                        )
                        attn_out = self.kb.paged_gqa_decode_gated_int8(
                            q_rot, gate, k_ci8, v_ci8, k_sc, v_sc, v_slid_bt, v_seq_lens, self.config.sliding_window
                        )
                    else:
                        k_cache = self.cache.sliding_k_cache[s_idx]
                        v_cache = self.cache.sliding_v_cache[s_idx]
                        q_rot, gate = self.kb.qk_norm_rope_kv_write(
                            qkvg, layer.q_norm, layer.k_norm, slid_cos_m, slid_sin_m, k_cache, v_cache, v_slid_slots, eps
                        )
                        attn_out = self.kb.paged_gqa_decode_gated(
                            q_rot, gate, k_cache, v_cache, v_slid_bt, v_seq_lens, self.config.sliding_window
                        )
                else:
                    f_idx = self.cache.layer_to_full_idx[layer_idx]
                    if self.cache.use_int8_kv:
                        k_ci8 = self.cache.full_k_cache_i8[f_idx]
                        v_ci8 = self.cache.full_v_cache_i8[f_idx]
                        k_sc = self.cache.full_k_scales[f_idx]
                        v_sc = self.cache.full_v_scales[f_idx]
                        q_rot, gate = self.kb.qk_norm_rope_kv_write_int8(
                            qkvg, layer.q_norm, layer.k_norm, full_cos_m, full_sin_m,
                            k_ci8, v_ci8, k_sc, v_sc, v_full_slots, eps,
                        )
                        attn_out = self.kb.paged_gqa_decode_gated_int8(
                            q_rot, gate, k_ci8, v_ci8, k_sc, v_sc, v_full_bt, v_seq_lens, 0
                        )
                    else:
                        k_cache = self.cache.full_k_cache[f_idx]
                        v_cache = self.cache.full_v_cache[f_idx]
                        q_rot, gate = self.kb.qk_norm_rope_kv_write(
                            qkvg, layer.q_norm, layer.k_norm, full_cos_m, full_sin_m, k_cache, v_cache, v_full_slots, eps
                        )
                        attn_out = self.kb.paged_gqa_decode_gated(
                            q_rot, gate, k_cache, v_cache, v_full_bt, v_seq_lens, 0
                        )
                op_out = self._w4a8_or_w4a16_linear(
                    attn_out, layer.o_proj, self._q8_2048, self._q8_sc_2048, self._q8_sum_2048
                )

            h = self.kb.sandwich_norm_residual(op_out, residual, layer.post_operator_norm, eps)

            if layer.cascaded_mlp is not None:
                cm = layer.cascaded_mlp
                ffn_steps = []
                for t in range(m_tok):
                    ht = h[t : t + 1]
                    self.kb.cascaded_gate_w1_compact_w4a16(
                        ht,
                        layer.ffn_norm,
                        cm.w1_qw,
                        cm.w1_sc,
                        cm.w1_zr,
                        self.cascaded_gate_thresh,
                        self._casc_active_ids,
                        self._casc_active_silu,
                        self._casc_active_count,
                        eps=eps,
                        use_poly=self.use_poly_swiglu,
                        x_norm_out=self._casc_x_norm,
                    )
                    self.kb.conditional_w3_mul_w4a16(
                        self._casc_x_norm,
                        self._casc_active_ids,
                        self._casc_active_silu,
                        self._casc_active_count,
                        cm.w3_qw,
                        cm.w3_sc,
                        cm.w3_zr,
                        active_act=self._casc_active_act,
                    )
                    ffn_steps.append(
                        self.kb.ktransposed_sparse_w2_w4a16(
                            self._casc_active_ids,
                            self._casc_active_act,
                            self._casc_active_count,
                            cm.w2_t_qw,
                            cm.w2_t_sc,
                            cm.w2_t_zr,
                        )
                    )
                ffn_out = torch.cat(ffn_steps, dim=0)
            elif use_m2_ffn and layer.w13 is not None and not layer.w13.use_hadamard:
                swiglu_out = self.kb.fused_norm_w1w3_swiglu_w4a16(
                    h,
                    layer.ffn_norm,
                    layer.w13.qweight,
                    layer.w13.scales,
                    layer.w13.zeros,
                    eps=eps,
                    use_poly=self.use_poly_swiglu,
                )
                ffn_out = self._w4a8_or_w4a16_linear(
                    swiglu_out, layer.w2, self._q8_7680, self._q8_sc_7680, self._q8_sum_7680, is_w2=True
                )
            else:
                ffn_in = self.kb.rmsnorm(h, layer.ffn_norm, eps)
                gate_up = layer.w13.forward(ffn_in, self.kb, scratch=scratch)
                swiglu_out = self.kb.swiglu(gate_up, use_poly=self.use_poly_swiglu)
                ffn_out = self._w4a8_or_w4a16_linear(
                    swiglu_out, layer.w2, self._q8_7680, self._q8_sc_7680, self._q8_sum_7680, is_w2=True
                )

            h = self.kb.sandwich_norm_residual(ffn_out, h, layer.post_ffn_norm, eps)

        h = self.kb.rmsnorm(h, self.embedding_norm, eps)
        if self.c2f_lm_head is not None and self.kb._has_c2f_lm_head:
            c2f = self.c2f_lm_head
            return self.kb.coarse_to_fine_lm_head_argmax(
                h,
                c2f.v_proj,
                c2f.u_qweight,
                c2f.u_scales,
                c2f.u_zeros,
                c2f.full_qweight,
                c2f.full_scales,
                c2f.full_zeros,
                perm_ids=c2f.perm_ids,
            )
        return self.lm_head.forward_argmax(h, self.kb, scratch=scratch)

    @torch.inference_mode()
    def capture_verify_graph(self, num_tokens: int = 5) -> _VerifyGraphBucket:
        if num_tokens in self.verify_graphs:
            return self.verify_graphs[num_tokens]

        max_blks = self.cache.max_blocks_per_seq
        saved_conv = [cs[:1].clone() for cs in self.cache.conv_states]

        v_token_ids = torch.zeros((num_tokens,), device=self.device, dtype=torch.long)
        v_positions = torch.arange(num_tokens, device=self.device, dtype=torch.int32)
        v_seq_lens = torch.arange(1, num_tokens + 1, device=self.device, dtype=torch.int32)
        v_full_slots = torch.zeros((num_tokens,), device=self.device, dtype=torch.int32)
        v_slid_slots = torch.zeros((num_tokens,), device=self.device, dtype=torch.int32)
        v_full_bt = torch.zeros((num_tokens, max_blks), device=self.device, dtype=torch.int32)
        v_slid_bt = torch.zeros((num_tokens, max_blks), device=self.device, dtype=torch.int32)
        conv_history = [
            torch.zeros((num_tokens, self.config.hidden_size, self.config.conv_L_cache), device=self.device, dtype=self.dtype)
            for _ in self.cache.conv_states
        ]

        s = torch.cuda.Stream(device=self.device)
        s.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(s):
            for _ in range(3):
                _ = self._verify_forward_static_m(
                    v_token_ids, v_positions, v_seq_lens, v_full_slots, v_slid_slots, v_full_bt, v_slid_bt, conv_history
                )
        torch.cuda.current_stream(self.device).wait_stream(s)
        torch.cuda.synchronize(self.device)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            v_next_tokens = self._verify_forward_static_m(
                v_token_ids, v_positions, v_seq_lens, v_full_slots, v_slid_slots, v_full_bt, v_slid_bt, conv_history
            )
        torch.cuda.synchronize(self.device)

        for cs, sc in zip(self.cache.conv_states, saved_conv):
            cs[:1].copy_(sc)

        bucket = _VerifyGraphBucket(
            num_tokens=num_tokens,
            graph=graph,
            token_ids=v_token_ids,
            positions=v_positions,
            seq_lens=v_seq_lens,
            full_slots=v_full_slots,
            slid_slots=v_slid_slots,
            full_bt=v_full_bt,
            slid_bt=v_slid_bt,
            conv_history=conv_history,
            next_tokens=v_next_tokens,
        )
        self.verify_graphs[num_tokens] = bucket
        return bucket

    @torch.inference_mode()
    def _generate_b1_alien_speculative(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 64,
        ignore_eos: bool = True,
        draft_k: int = 4,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Wave 3 Lossless B=1 Speculative Decode with CUDAGraph M=5 Parallel Verify & Zero-Replay Rollback."""
        m_verify = 1 + draft_k  # 5 tokens verified in ONE CUDAGraph!
        self.capture_graph(1)
        v_bucket = self.capture_verify_graph(m_verify)
        self.cache.reset_all(clear_prefix_cache=True)

        prompt_list = input_ids[0].tolist()
        prompt_len = len(prompt_list)

        torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()
        logits = self.prefill_batch(input_ids, slots=[0])
        first_tok = int(logits[0].argmax(dim=-1).item())
        torch.cuda.synchronize(self.device)
        ttft_s = time.perf_counter() - t0

        seq = list(prompt_list) + [first_tok]
        accepted_drafts = 0
        proposed_drafts = 0
        verify_calls = 0

        ngram_index: Dict[Tuple[int, ...], int] = {}

        def _index_pos(end_idx: int) -> None:
            for n in (2, 3, 4):
                if end_idx >= n:
                    ngram_index[tuple(seq[end_idx - n : end_idx])] = end_idx

        for idx in range(2, len(seq)):
            _index_pos(idx)

        t_dec0 = time.perf_counter()
        while len(seq) < prompt_len + max_new_tokens:
            remaining = prompt_len + max_new_tokens - len(seq)
            draft: List[int] = []
            cur_len = len(seq)
            if remaining >= draft_k + 1:
                for n in (4, 3, 2):
                    if cur_len >= n:
                        hit_end = ngram_index.get(tuple(seq[cur_len - n : cur_len]))
                        if hit_end is not None and hit_end < cur_len:
                            cand = seq[hit_end : min(cur_len, hit_end + draft_k)]
                            if len(cand) == draft_k:
                                draft = cand
                                break

            if not draft:
                nt = self.decode_step_slots([seq[-1]], [0], use_cuda_graph=True)
                _index_pos(len(seq))
                seq.append(int(nt[0].item()))
                continue

            # Prepare M=5 parallel verify metadata for slot 0
            base_len = self.cache.slot_seq_lens[0]
            fs, ss, start_pos = self.cache.allocate_prefill_tokens(0, m_verify)
            verify_in = [seq[-1]] + draft
            proposed_drafts += draft_k
            verify_calls += 1

            v_bucket.token_ids.copy_(torch.tensor(verify_in, device=self.device, dtype=torch.long), non_blocking=True)
            v_bucket.positions.copy_(
                torch.arange(start_pos, start_pos + m_verify, device=self.device, dtype=torch.int32), non_blocking=True
            )
            v_bucket.seq_lens.copy_(
                torch.arange(start_pos + 1, start_pos + m_verify + 1, device=self.device, dtype=torch.int32),
                non_blocking=True,
            )
            v_bucket.full_slots.copy_(torch.tensor(fs, device=self.device, dtype=torch.int32), non_blocking=True)
            v_bucket.slid_slots.copy_(torch.tensor(ss, device=self.device, dtype=torch.int32), non_blocking=True)
            v_bucket.full_bt.copy_(self.cache.full_block_tables[0:1].expand(m_verify, -1), non_blocking=True)
            v_bucket.slid_bt.copy_(self.cache.sliding_block_tables[0:1].expand(m_verify, -1), non_blocking=True)

            # Single CUDAGraph replay verifies all 5 tokens!
            v_bucket.graph.replay()
            preds = v_bucket.next_tokens.tolist()

            n_accept = 0
            for j, d_tok in enumerate(draft):
                if preds[j] == d_tok:
                    n_accept += 1
                else:
                    break
            accepted_drafts += n_accept
            bonus_tok = preds[n_accept]
            accepted_tokens = draft[:n_accept] + [bonus_tok]

            if n_accept < draft_k:
                # O(1) ZERO-REPLAY rollback! KV cache already has exact entries for 0..n_accept,
                # and conv_history[c_idx][n_accept] already has the exact conv state after token n_accept!
                self.cache.rollback_slot(0, base_len + n_accept + 1)
                for c_idx, cs in enumerate(self.cache.conv_states):
                    cs[0].copy_(v_bucket.conv_history[c_idx][n_accept])

            for tok in accepted_tokens:
                if len(seq) < prompt_len + max_new_tokens:
                    _index_pos(len(seq))
                    seq.append(tok)

        torch.cuda.synchronize(self.device)
        decode_s = max(1e-6, time.perf_counter() - t_dec0)
        decode_steps = max(1, max_new_tokens - 1)
        out_t = torch.tensor([seq[: prompt_len + max_new_tokens]], device=self.device, dtype=torch.long)
        stats = {
            "batch_size": 1,
            "prompt_len": prompt_len,
            "decode_tokens": max_new_tokens,
            "ttft_ms": round(ttft_s * 1000.0, 2),
            "tpot_ms": round((decode_s / decode_steps) * 1000.0, 3),
            "decode_tok_s": round(decode_steps / decode_s, 1),
            "e2e_tok_s": round(max_new_tokens / (ttft_s + decode_s), 1),
            "spec_proposed": proposed_drafts,
            "spec_accepted": accepted_drafts,
            "spec_verify_calls": verify_calls,
            "spec_accept_rate": round(accepted_drafts / max(1, proposed_drafts), 3),
        }
        return out_t, stats

    # -----------------------------------------------------------------------
    # Wave 5B: Zero-Extra-Weight Layer-Skip Self-Drafter + Universal Hybrid Speculative
    # -----------------------------------------------------------------------

    def _draft_forward_static(
        self,
        d_token_id: torch.Tensor,          # (1,) int64
        d_position: torch.Tensor,          # (1,) int32
        d_seq_len: torch.Tensor,           # (1,) int32
        d_full_slot: torch.Tensor,         # (1,) int32
        d_slid_slot: torch.Tensor,         # (1,) int32
        draft_layers: List[int],
        draft_conv_map: Dict[int, int],
        draft_conv_states: List[torch.Tensor],
    ) -> torch.Tensor:
        """CUDAGraph-capturable 6-layer Layer-Skip B=1 Self-Drafter (zero extra weights!)."""
        eps = self.config.norm_eps
        scratch = self._dequant_scratch
        h = F.embedding(d_token_id, self.embed_tokens)  # (1, 2048) BF16

        pos_long = d_position.long()
        full_cos_b = self.full_cos.index_select(0, pos_long)
        full_sin_b = self.full_sin.index_select(0, pos_long)
        slid_cos_b = self.sliding_cos.index_select(0, pos_long)
        slid_sin_b = self.sliding_sin.index_select(0, pos_long)
        full_bt = self.cache.full_block_tables[:1]
        slid_bt = self.cache.sliding_block_tables[:1]

        use_m2_ffn = self.is_w4a16 and self.kb._has_fused_norm_w13_swiglu

        for layer_idx in draft_layers:
            layer = self.layers[layer_idx]
            residual = h
            h_norm = self.kb.rmsnorm(h, layer.operator_norm, eps)

            if isinstance(layer, _ConvLayerWeights):
                c_idx = self.cache.layer_to_conv_idx[layer_idx]
                conv_state = draft_conv_states[draft_conv_map[c_idx]]
                if layer.in_proj_interleaved and self.kb._has_fused_conv_l7:
                    y = self.kb.fused_conv_inproj_shortconv_l7_w4a16(
                        h_norm,
                        layer.in_proj.qweight,
                        layer.in_proj.scales,
                        layer.in_proj.zeros,
                        conv_state,
                        layer.conv_weight,
                    )
                else:
                    bcx = layer.in_proj.forward(h_norm, self.kb, scratch=scratch)
                    if layer.in_proj_interleaved:
                        bcx_3 = bcx.view(1, self.config.hidden_size, 3)
                        bcx = torch.cat([bcx_3[..., 0], bcx_3[..., 1], bcx_3[..., 2]], dim=-1).contiguous()
                    y = self.kb.shortconv_decode(bcx, conv_state, layer.conv_weight)
                op_out = layer.out_proj.forward(y, self.kb, scratch=scratch)
            else:
                qkvg = layer.qkvg.forward(h_norm, self.kb, scratch=scratch)
                if layer.layer_type == "sliding_attention":
                    s_idx = self.cache.layer_to_sliding_idx[layer_idx]
                    k_cache = self.cache.sliding_k_cache[s_idx]
                    v_cache = self.cache.sliding_v_cache[s_idx]
                    q_rot, gate = self.kb.qk_norm_rope_kv_write(
                        qkvg, layer.q_norm, layer.k_norm, slid_cos_b, slid_sin_b, k_cache, v_cache, d_slid_slot, eps
                    )
                    attn_out = self.kb.paged_gqa_decode_gated(
                        q_rot, gate, k_cache, v_cache, slid_bt, d_seq_len, self.config.sliding_window
                    )
                else:
                    f_idx = self.cache.layer_to_full_idx[layer_idx]
                    k_cache = self.cache.full_k_cache[f_idx]
                    v_cache = self.cache.full_v_cache[f_idx]
                    q_rot, gate = self.kb.qk_norm_rope_kv_write(
                        qkvg, layer.q_norm, layer.k_norm, full_cos_b, full_sin_b, k_cache, v_cache, d_full_slot, eps
                    )
                    attn_out = self.kb.paged_gqa_decode_gated(
                        q_rot, gate, k_cache, v_cache, full_bt, d_seq_len, 0
                    )
                op_out = layer.o_proj.forward(attn_out, self.kb, scratch=scratch)

            h = self.kb.sandwich_norm_residual(op_out, residual, layer.post_operator_norm, eps)

            if layer.cascaded_mlp is not None:
                cm = layer.cascaded_mlp
                self.kb.cascaded_gate_w1_compact_w4a16(
                    h,
                    layer.ffn_norm,
                    cm.w1_qw,
                    cm.w1_sc,
                    cm.w1_zr,
                    self.cascaded_gate_thresh,
                    self._casc_active_ids,
                    self._casc_active_silu,
                    self._casc_active_count,
                    eps=eps,
                    use_poly=self.use_poly_swiglu,
                    x_norm_out=self._casc_x_norm,
                )
                self.kb.conditional_w3_mul_w4a16(
                    self._casc_x_norm,
                    self._casc_active_ids,
                    self._casc_active_silu,
                    self._casc_active_count,
                    cm.w3_qw,
                    cm.w3_sc,
                    cm.w3_zr,
                    active_act=self._casc_active_act,
                )
                ffn_out = self.kb.ktransposed_sparse_w2_w4a16(
                    self._casc_active_ids,
                    self._casc_active_act,
                    self._casc_active_count,
                    cm.w2_t_qw,
                    cm.w2_t_sc,
                    cm.w2_t_zr,
                )
            elif use_m2_ffn and layer.w13 is not None and not layer.w13.use_hadamard:
                swiglu_out = self.kb.fused_norm_w1w3_swiglu_w4a16(
                    h,
                    layer.ffn_norm,
                    layer.w13.qweight,
                    layer.w13.scales,
                    layer.w13.zeros,
                    eps=eps,
                    use_poly=self.use_poly_swiglu,
                )
                ffn_out = layer.w2.forward(swiglu_out, self.kb, scratch=scratch)
            else:
                ffn_in = self.kb.rmsnorm(h, layer.ffn_norm, eps)
                gate_up = layer.w13.forward(ffn_in, self.kb, scratch=scratch)
                swiglu_out = self.kb.swiglu(gate_up, use_poly=self.use_poly_swiglu)
                ffn_out = layer.w2.forward(swiglu_out, self.kb, scratch=scratch)

            h = self.kb.sandwich_norm_residual(ffn_out, h, layer.post_ffn_norm, eps)

        h = self.kb.rmsnorm(h, self.embedding_norm, eps)
        if self.c2f_lm_head is not None and self.kb._has_c2f_lm_head:
            c2f = self.c2f_lm_head
            return self.kb.coarse_to_fine_lm_head_argmax(
                h,
                c2f.v_proj,
                c2f.u_qweight,
                c2f.u_scales,
                c2f.u_zeros,
                c2f.full_qweight,
                c2f.full_scales,
                c2f.full_zeros,
                perm_ids=c2f.perm_ids,
            )
        return self.lm_head.forward_argmax(h, self.kb, scratch=scratch)

    @torch.inference_mode()
    def capture_draft_graph(self, target_layers: Optional[int] = None) -> _DraftGraphBucket:
        if self.draft_graph is not None:
            return self.draft_graph

        n_draft = target_layers or self.draft_target_layers
        draft_layers = self.kb.select_draft_layers(self.config.layer_types, target_layers=n_draft)
        draft_conv_map: Dict[int, int] = {}
        draft_conv_states: List[torch.Tensor] = []
        for l_idx in draft_layers:
            if self.config.layer_types[l_idx] == "conv":
                c_idx = self.cache.layer_to_conv_idx[l_idx]
                draft_conv_map[c_idx] = len(draft_conv_states)
                draft_conv_states.append(
                    torch.zeros((1, self.config.hidden_size, self.config.conv_L_cache), device=self.device, dtype=self.dtype)
                )

        d_token_id = torch.zeros((1,), device=self.device, dtype=torch.long)
        d_position = torch.zeros((1,), device=self.device, dtype=torch.int32)
        d_seq_len = torch.ones((1,), device=self.device, dtype=torch.int32)
        d_full_slot = torch.zeros((1,), device=self.device, dtype=torch.int32)
        d_slid_slot = torch.zeros((1,), device=self.device, dtype=torch.int32)

        saved_fbt = self.cache.full_block_tables[:1].clone()
        saved_sbt = self.cache.sliding_block_tables[:1].clone()
        self.cache.full_block_tables[:1].zero_()
        self.cache.sliding_block_tables[:1].zero_()

        s = torch.cuda.Stream(device=self.device)
        s.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(s):
            for _ in range(3):
                _ = self._draft_forward_static(
                    d_token_id, d_position, d_seq_len, d_full_slot, d_slid_slot,
                    draft_layers, draft_conv_map, draft_conv_states,
                )
        torch.cuda.current_stream(self.device).wait_stream(s)
        torch.cuda.synchronize(self.device)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            d_next_token = self._draft_forward_static(
                d_token_id, d_position, d_seq_len, d_full_slot, d_slid_slot,
                draft_layers, draft_conv_map, draft_conv_states,
            )
        torch.cuda.synchronize(self.device)

        self.cache.full_block_tables[:1].copy_(saved_fbt)
        self.cache.sliding_block_tables[:1].copy_(saved_sbt)

        self.draft_graph = _DraftGraphBucket(
            draft_layers=draft_layers,
            draft_conv_map=draft_conv_map,
            draft_conv_states=draft_conv_states,
            graph=graph,
            token_id=d_token_id,
            position=d_position,
            seq_len=d_seq_len,
            full_slot=d_full_slot,
            slid_slot=d_slid_slot,
            next_token=d_next_token,
        )
        return self.draft_graph

    @torch.inference_mode()
    def _generate_b1_self_spec(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 64,
        ignore_eos: bool = True,
        draft_k_ngram: int = 4,
        draft_k_self: int = 3,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Wave 5B Universal Hybrid Speculative Decode (Prompt-Ngram K=4 + Layer-Skip Self-Draft K=3).

        100% lossless (EXACT=True) via CUDAGraph M=4 / M=5 parallel verify + zero-replay conv_history rollback!
        """
        self.capture_graph(1)
        v_bucket_5 = self.capture_verify_graph(1 + draft_k_ngram)
        v_bucket_4 = self.capture_verify_graph(1 + draft_k_self)
        d_bucket = self.capture_draft_graph(self.draft_target_layers)
        self.cache.reset_all(clear_prefix_cache=True)

        prompt_list = input_ids[0].tolist()
        prompt_len = len(prompt_list)

        torch.cuda.synchronize(self.device)
        t0 = time.perf_counter()
        logits = self.prefill_batch(input_ids, slots=[0])
        first_tok = int(logits[0].argmax(dim=-1).item())
        torch.cuda.synchronize(self.device)
        ttft_s = time.perf_counter() - t0

        seq = list(prompt_list) + [first_tok]
        accepted_drafts = 0
        proposed_drafts = 0
        ngram_hits = 0
        self_draft_calls = 0

        ngram_index: Dict[Tuple[int, ...], int] = {}

        def _index_pos(end_idx: int) -> None:
            for n in (2, 3, 4):
                if end_idx >= n:
                    ngram_index[tuple(seq[end_idx - n : end_idx])] = end_idx

        for idx in range(2, len(seq)):
            _index_pos(idx)

        t_dec0 = time.perf_counter()
        while len(seq) < prompt_len + max_new_tokens:
            remaining = prompt_len + max_new_tokens - len(seq)
            if remaining < draft_k_self + 1:
                nt = self.decode_step_slots([seq[-1]], [0], use_cuda_graph=True)
                _index_pos(len(seq))
                seq.append(int(nt[0].item()))
                continue

            # 1. Fast O(1) Prompt-Ngram lookup (K=4, ~0.01 ms)
            draft: List[int] = []
            cur_len = len(seq)
            if remaining >= draft_k_ngram + 1:
                for n in (4, 3, 2):
                    if cur_len >= n:
                        hit_end = ngram_index.get(tuple(seq[cur_len - n : cur_len]))
                        if hit_end is not None and hit_end < cur_len:
                            cand = seq[hit_end : min(cur_len, hit_end + draft_k_ngram)]
                            if len(cand) == draft_k_ngram:
                                draft = cand
                                ngram_hits += 1
                                break

            if draft:
                v_bucket = v_bucket_5
                k_draft = draft_k_ngram
            else:
                # 2. Zero-extra-weight Layer-Skip 6-layer Self-Drafter (K=3)
                self_draft_calls += 1
                base_len = self.cache.slot_seq_lens[0]
                # Copy main conv states for draft conv layers only (~110 KB, <5 us)
                for c_idx, d_c_idx in d_bucket.draft_conv_map.items():
                    d_bucket.draft_conv_states[d_c_idx][0].copy_(self.cache.conv_states[c_idx][0], non_blocking=True)

                # Allocate draft KV slots at base_len..base_len+2 (safe: rolled back before verify!)
                fs_d, ss_d, sp_d = self.cache.allocate_prefill_tokens(0, draft_k_self)
                cur_tok = seq[-1]
                draft = []
                for step_d in range(draft_k_self):
                    d_bucket.token_id.fill_(cur_tok)
                    d_bucket.position.fill_(sp_d + step_d)
                    d_bucket.seq_len.fill_(sp_d + step_d + 1)
                    d_bucket.full_slot.fill_(fs_d[step_d])
                    d_bucket.slid_slot.fill_(ss_d[step_d])
                    d_bucket.graph.replay()
                    cur_tok = int(d_bucket.next_token[0].item())
                    draft.append(cur_tok)

                # Roll back slot_seq_lens[0] to base_len so verify writes exact K/V cleanly
                self.cache.rollback_slot(0, base_len)
                v_bucket = v_bucket_4
                k_draft = draft_k_self

            # 3. Single CUDAGraph M=(1+k_draft) parallel verify
            m_verify = 1 + k_draft
            base_len = self.cache.slot_seq_lens[0]
            fs, ss, start_pos = self.cache.allocate_prefill_tokens(0, m_verify)
            verify_in = [seq[-1]] + draft
            proposed_drafts += k_draft

            v_bucket.token_ids.copy_(torch.tensor(verify_in, device=self.device, dtype=torch.long), non_blocking=True)
            v_bucket.positions.copy_(
                torch.arange(start_pos, start_pos + m_verify, device=self.device, dtype=torch.int32), non_blocking=True
            )
            v_bucket.seq_lens.copy_(
                torch.arange(start_pos + 1, start_pos + m_verify + 1, device=self.device, dtype=torch.int32),
                non_blocking=True,
            )
            v_bucket.full_slots.copy_(torch.tensor(fs, device=self.device, dtype=torch.int32), non_blocking=True)
            v_bucket.slid_slots.copy_(torch.tensor(ss, device=self.device, dtype=torch.int32), non_blocking=True)
            v_bucket.full_bt.copy_(self.cache.full_block_tables[0:1].expand(m_verify, -1), non_blocking=True)
            v_bucket.slid_bt.copy_(self.cache.sliding_block_tables[0:1].expand(m_verify, -1), non_blocking=True)

            v_bucket.graph.replay()
            preds = v_bucket.next_tokens.tolist()

            n_accept = 0
            for j, d_tok in enumerate(draft):
                if preds[j] == d_tok:
                    n_accept += 1
                else:
                    break
            accepted_drafts += n_accept
            bonus_tok = preds[n_accept]
            accepted_tokens = draft[:n_accept] + [bonus_tok]

            if n_accept < k_draft:
                self.cache.rollback_slot(0, base_len + n_accept + 1)
                for c_idx, cs in enumerate(self.cache.conv_states):
                    cs[0].copy_(v_bucket.conv_history[c_idx][n_accept])

            for tok in accepted_tokens:
                if len(seq) < prompt_len + max_new_tokens:
                    _index_pos(len(seq))
                    seq.append(tok)

        torch.cuda.synchronize(self.device)
        decode_s = max(1e-6, time.perf_counter() - t_dec0)
        decode_steps = max(1, max_new_tokens - 1)
        out_t = torch.tensor([seq[: prompt_len + max_new_tokens]], device=self.device, dtype=torch.long)
        stats = {
            "batch_size": 1,
            "prompt_len": prompt_len,
            "decode_tokens": max_new_tokens,
            "ttft_ms": round(ttft_s * 1000.0, 2),
            "tpot_ms": round((decode_s / decode_steps) * 1000.0, 3),
            "decode_tok_s": round(decode_steps / decode_s, 1),
            "e2e_tok_s": round(max_new_tokens / (ttft_s + decode_s), 1),
            "spec_proposed": proposed_drafts,
            "spec_accepted": accepted_drafts,
            "spec_ngram_hits": ngram_hits,
            "spec_self_draft_calls": self_draft_calls,
            "spec_draft_layers": d_bucket.draft_layers,
            "spec_accept_rate": round(accepted_drafts / max(1, proposed_drafts), 3),
        }
        return out_t, stats

    def create_scheduler(self, max_batch: Optional[int] = None, enable_prefix_caching: bool = True) -> ContinuousBatchScheduler:
        return ContinuousBatchScheduler(
            engine=self,
            max_batch=max_batch or self.max_batch,
            enable_prefix_caching=enable_prefix_caching,
        )
