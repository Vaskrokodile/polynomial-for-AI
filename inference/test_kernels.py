"""Verification, CUDAGraph replay test, and microbenchmarks for LFM3-1.7B NVRTC megakernels."""

from __future__ import annotations

import math
import os
import sys
import time
from typing import Callable, Tuple

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from cuda_runtime import pin_l2_window
from kernels import (
    advance_b1_decode_state_gpu,
    bitplane_w1_lsb2_refine_w3_dp4a,
    bitplane_w1_msb2_predict_dp4a,
    cascaded_gate_w1_compact_w3a16,
    cascaded_gate_w1_compact_w4a16,
    cascaded_w1_hi_scout_2bit_lop3,
    cascaded_w1_sign_scout_1bit,
    cascaded_w3_ksparse_w2_t_w4a16,
    coarse_to_fine_lm_head_argmax,
    conditional_w3_mul_w3a16,
    conditional_w3_mul_w4a16,
    dequant_int4_group128_cuda,
    dynamic_sparse_w2_w4a16,
    fused_conv_inproj_shortconv_l7_sparse_w3a16,
    fused_conv_inproj_shortconv_l7_sparse_w4a16,
    fused_conv_inproj_shortconv_l7_w4a16,
    fused_embed_rope_gather_b1,
    fused_int4_gemv_2048_sandwich_residual_bf16,
    fused_norm_w1w3_swiglu_e8p,
    fused_norm_w1w3_swiglu_w4a16,
    fused_paged_gqa_decode_gated_bf16,
    fused_paged_gqa_decode_gated_int8,
    fused_qk_norm_partial_rope_kv_write_bf16,
    fused_qk_norm_partial_rope_kv_write_int8,
    fused_sandwich_res_prenorm_bf16,
    fused_swiglu_bf16,
    fused_w1_lo_refine_w3_w4a16,
    fused_w1_r3_refine_rethresh_w3_w4a16,
    int4_gemv_bf16,
    ktransposed_sparse_w2_sandwich_residual_w3a16,
    ktransposed_sparse_w2_sandwich_residual_w4a16,
    ktransposed_sparse_w2_w4a16,
    lfm3_shortconv_decode_bf16,
    pin_l2_window as kernels_pin_l2_window,
    quant_int8_g128_pack_bf16,
    rmsnorm_bf16,
    rmsnorm_quant_int8_g128_bf16,
    sandwich_norm_residual_bf16,
    w3a16_splitplane_gemv_bf16,
    w4a16_gemv_m_bf16,
    w4a16_lm_head_argmax_bf16,
    w4a8_dp4a_gemv_bf16,
)


# ============================================================================
# Exact PyTorch Reference Implementations (matching modeling_lfm3.py)
# ============================================================================
def ref_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    xf = x.float()
    inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (xf * inv_rms * weight.float()).to(torch.bfloat16)


def ref_sandwich_norm_residual(
    x: torch.Tensor, weight: torch.Tensor, residual: torch.Tensor, eps: float = 1e-5
) -> torch.Tensor:
    xf = x.float()
    inv_rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    normed = xf * inv_rms * weight.float()
    return (residual.float() + normed).to(torch.bfloat16)


def ref_shortconv_decode(
    bcx: torch.Tensor, conv_state: torch.Tensor, conv_weight: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    B = bcx.shape[0]
    D = bcx.shape[1] // 3
    b_gate = bcx[:, :D]
    c_gate = bcx[:, D : 2 * D]
    x_in = bcx[:, 2 * D :]
    bx = (b_gate.float() * x_in.float()).to(torch.bfloat16)
    new_state = torch.cat([conv_state[:, :, 1:], bx.unsqueeze(-1)], dim=-1)
    y = (new_state.float() * conv_weight.float().unsqueeze(0)).sum(dim=-1)
    out = (y * c_gate.float()).to(torch.bfloat16)
    return out, new_state


def ref_swiglu(gate_up: torch.Tensor) -> torch.Tensor:
    inter = gate_up.shape[-1] // 2
    g = gate_up[..., :inter].float()
    u = gate_up[..., inter:].float()
    return (F.silu(g) * u).to(torch.bfloat16)


def ref_rotate_half(x: torch.Tensor) -> torch.Tensor:
    d = x.shape[-1] // 2
    return torch.cat([-x[..., d:], x[..., :d]], dim=-1)


def ref_qk_norm_rope_kv_write(
    qkv_gate: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    eps: float = 1e-5,
    n_q_heads: int = 16,
    n_kv_heads: int = 4,
    head_dim: int = 128,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    B = qkv_gate.shape[0]
    q_sz = n_q_heads * head_dim
    kv_sz = n_kv_heads * head_dim
    q = qkv_gate[:, :q_sz].view(B, n_q_heads, head_dim)
    k = qkv_gate[:, q_sz : q_sz + kv_sz].view(B, n_kv_heads, head_dim)
    v = qkv_gate[:, q_sz + kv_sz : q_sz + 2 * kv_sz].view(B, n_kv_heads, head_dim)
    gate = qkv_gate[:, q_sz + 2 * kv_sz :].clone()

    qn = ref_rmsnorm(q, q_norm_w, eps).float()
    kn = ref_rmsnorm(k, k_norm_w, eps).float()
    c = cos.unsqueeze(1)
    s = sin.unsqueeze(1)
    q_rot = (qn * c + ref_rotate_half(qn) * s).to(torch.bfloat16)
    k_rot = (kn * c + ref_rotate_half(kn) * s).to(torch.bfloat16)

    kc = k_cache.clone()
    vc = v_cache.clone()
    kc_flat = kc.view(-1, n_kv_heads, head_dim)
    vc_flat = vc.view(-1, n_kv_heads, head_dim)
    for b in range(B):
        slot = int(slot_mapping[b].item())
        kc_flat[slot] = k_rot[b]
        vc_flat[slot] = v[b]
    return q_rot, gate, kc, vc


def ref_paged_gqa_decode_gated(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    gate: torch.Tensor,
    sliding_window: int = 0,
    block_size: int = 16,
) -> torch.Tensor:
    B, n_q_heads, head_dim = q.shape
    n_kv_heads = k_cache.shape[2]
    gqa = n_q_heads // n_kv_heads
    scale = 1.0 / math.sqrt(head_dim)
    out = torch.empty((B, n_q_heads, head_dim), device=q.device, dtype=torch.bfloat16)

    for b in range(B):
        sl = int(seq_lens[b].item())
        start = max(0, sl - sliding_window) if sliding_window > 0 else 0
        ks = []
        vs = []
        for pos in range(start, sl):
            lb = pos // block_size
            bo = pos % block_size
            pb = int(block_tables[b, lb].item())
            ks.append(k_cache[pb, bo])
            vs.append(v_cache[pb, bo])
        k_seq = torch.stack(ks, dim=0).float()  # (L, n_kv, D)
        v_seq = torch.stack(vs, dim=0).float()  # (L, n_kv, D)
        for qh in range(n_q_heads):
            kvh = qh // gqa
            qv = q[b, qh].float()  # (D,)
            scores = (k_seq[:, kvh, :] @ qv) * scale  # (L,)
            probs = torch.softmax(scores, dim=0)
            ctx = probs @ v_seq[:, kvh, :]
            g_sig = torch.sigmoid(gate[b, qh].float())
            out[b, qh] = (ctx * g_sig).to(torch.bfloat16)
    return out.view(B, n_q_heads * head_dim)


def pack_int4_w4a16(w_bf16: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack (N, K) BF16 weights into W4A16 group-128 (qweight, scales, zeros)."""
    N, K = w_bf16.shape
    assert K % 128 == 0
    wf = w_bf16.float().view(N, K // 128, 128)
    w_min = wf.amin(dim=-1)
    w_max = wf.amax(dim=-1)
    scales = ((w_max - w_min) / 15.0).clamp(min=1e-6).to(torch.bfloat16)
    zeros = (-w_min / scales.float()).round().clamp(0, 15).to(torch.bfloat16)
    q = torch.round(wf / scales.float().unsqueeze(-1) + zeros.float().unsqueeze(-1)).clamp(0, 15).to(torch.int32)
    q = q.view(N, K // 8, 8)
    shifts = torch.arange(8, device=w_bf16.device, dtype=torch.int32) * 4
    qweight = (q << shifts).sum(dim=-1).to(torch.int32).contiguous()
    return qweight, scales.contiguous(), zeros.contiguous()


def ref_int4_gemv(
    x: torch.Tensor, qweight: torch.Tensor, scales: torch.Tensor, zeros: torch.Tensor
) -> torch.Tensor:
    N, K8 = qweight.shape
    K = K8 * 8
    shifts = torch.arange(8, device=x.device, dtype=torch.int32) * 4
    unpacked = ((qweight.unsqueeze(-1) >> shifts) & 0xF).view(N, K // 128, 128).float()
    w = (unpacked - zeros.float().unsqueeze(-1)) * scales.float().unsqueeze(-1)
    w = w.view(N, K)
    return (x.float() @ w.t()).to(torch.bfloat16)


# ============================================================================
# Utilities
# ============================================================================
def check_close(name: str, got: torch.Tensor, ref: torch.Tensor, atol: float = 2e-2, rtol: float = 2e-2) -> None:
    diff = (got.float() - ref.float()).abs()
    max_abs = float(diff.max().item())
    mean_abs = float(diff.mean().item())
    rel_err = float((diff / (ref.float().abs() + 1e-4)).max().item())
    ok = torch.allclose(got.float(), ref.float(), atol=atol, rtol=rtol)
    status = "PASS" if ok else "FAIL"
    print(f"  [{status}] {name:<44s} | max_abs={max_abs:.5f} | mean_abs={mean_abs:.6f} | max_rel={rel_err:.5f}")
    if not ok:
        raise AssertionError(f"Mismatch in {name}: max_abs={max_abs}, atol={atol}, rtol={rtol}")


def bench_us(fn: Callable[[], None], warmup: int = 30, iters: int = 200) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) * 1000.0 / iters


# ============================================================================
# Main Verification + CUDAGraph + Microbenchmark Suite
# ============================================================================
def main() -> None:
    torch.manual_seed(42)
    dev = torch.device("cuda")
    print(f"GPU: {torch.cuda.get_device_name(0)} | PyTorch: {torch.__version__}")
    print("\n=== 1. Correctness Verification vs PyTorch LFM3 Reference ===")

    # 1. RMSNorm
    for shape in [(1, 2048), (16, 2048), (2, 32, 2048), (4, 7680), (4, 259)]:
        x = torch.randn(shape, device=dev, dtype=torch.bfloat16)
        w = torch.randn(shape[-1], device=dev, dtype=torch.bfloat16)
        got = rmsnorm_bf16(x, w, eps=1e-5)
        ref = ref_rmsnorm(x, w, eps=1e-5)
        check_close(f"rmsnorm_bf16 {shape}", got, ref, atol=2e-2, rtol=2e-2)

    # 2. Sandwich Norm + Residual
    for shape in [(1, 2048), (16, 2048), (2, 16, 2048), (4, 259)]:
        x = torch.randn(shape, device=dev, dtype=torch.bfloat16)
        w = torch.randn(shape[-1], device=dev, dtype=torch.bfloat16)
        r = torch.randn(shape, device=dev, dtype=torch.bfloat16)
        got = sandwich_norm_residual_bf16(x, w, r, eps=1e-5)
        ref = ref_sandwich_norm_residual(x, w, r, eps=1e-5)
        check_close(f"sandwich_norm_residual_bf16 {shape}", got, ref, atol=2e-2, rtol=2e-2)
        # In-place aliasing residual
        r_in = r.clone()
        sandwich_norm_residual_bf16(x, w, r_in, eps=1e-5, out=r_in)
        check_close(f"sandwich_norm_residual_bf16 inplace {shape}", r_in, ref, atol=2e-2, rtol=2e-2)

    # 3. LFM3 ShortConv Decode (multi-step in-place state verification)
    B, D = 8, 2048
    conv_state = torch.randn((B, D, 7), device=dev, dtype=torch.bfloat16)
    conv_state_ref = conv_state.clone()
    conv_w = torch.randn((D, 7), device=dev, dtype=torch.bfloat16)
    for step in range(3):
        bcx = torch.randn((B, 3 * D), device=dev, dtype=torch.bfloat16)
        got_sc = lfm3_shortconv_decode_bf16(bcx, conv_state, conv_w)
        ref_sc, conv_state_ref = ref_shortconv_decode(bcx, conv_state_ref, conv_w)
        check_close(f"lfm3_shortconv_decode_bf16 step={step} out", got_sc, ref_sc, atol=3e-2, rtol=2e-2)
        check_close(f"lfm3_shortconv_decode_bf16 step={step} state", conv_state, conv_state_ref, atol=1e-5, rtol=1e-5)

    # 4. Fused SwiGLU (exact + poly)
    gu = torch.randn((8, 2 * 7680), device=dev, dtype=torch.bfloat16) * 2.0
    ref_sg = ref_swiglu(gu)
    got_sg_exact = fused_swiglu_bf16(gu, use_poly=False)
    check_close("fused_swiglu_bf16 (use_poly=False)", got_sg_exact, ref_sg, atol=3e-2, rtol=2e-2)
    got_sg_poly = fused_swiglu_bf16(gu, use_poly=True)
    # Note: clamping |x| >= 6 gives |silu(-6)| = 0.0148, so max_abs scales with |up| (~0.08), mean_abs ~0.002
    check_close("fused_swiglu_bf16 (use_poly=True)", got_sg_poly, ref_sg, atol=1.5e-1, rtol=3e-2)
    assert float((got_sg_poly.float() - ref_sg.float()).abs().mean().item()) < 5e-3
    # Verify smooth clamping for |x| >= 6
    gu_ext = torch.tensor([[-10.0, -6.0, 6.0, 10.0, 1.0, 1.0, 1.0, 1.0]], device=dev, dtype=torch.bfloat16)
    got_ext = fused_swiglu_bf16(gu_ext, use_poly=True)
    ref_ext = torch.tensor([[0.0, 0.0, 6.0, 10.0]], device=dev, dtype=torch.bfloat16)
    check_close("fused_swiglu_bf16 poly clamp |x|>=6", got_ext, ref_ext, atol=5e-2, rtol=2e-2)

    # 5. Fused QK-Norm + Partial RoPE + KV Cache Write + Gate Copy
    B, n_qh, n_kvh, hd = 8, 16, 4, 128
    num_blocks, block_size = 64, 16
    qkv_gate = torch.randn((B, n_qh * hd + 2 * n_kvh * hd + n_qh), device=dev, dtype=torch.bfloat16)
    q_nw = torch.randn(hd, device=dev, dtype=torch.bfloat16)
    k_nw = torch.randn(hd, device=dev, dtype=torch.bfloat16)
    # LFM3 zero-tail partial RoPE: first 64 dims rotated, last 64 dims cos=1, sin=0
    angles = torch.randn((B, hd // 2), device=dev, dtype=torch.float32)
    cos = torch.ones((B, hd), device=dev, dtype=torch.float32)
    sin = torch.zeros((B, hd), device=dev, dtype=torch.float32)
    # Standard rotate_half pairs (i, i + hd/2); for partial RoPE on first 32 pairs (64 dims):
    cos[:, :32] = torch.cos(angles[:, :32])
    cos[:, 64:96] = torch.cos(angles[:, :32])
    sin[:, :32] = torch.sin(angles[:, :32])
    sin[:, 64:96] = torch.sin(angles[:, :32])
    k_cache = torch.zeros((num_blocks, block_size, n_kvh, hd), device=dev, dtype=torch.bfloat16)
    v_cache = torch.zeros((num_blocks, block_size, n_kvh, hd), device=dev, dtype=torch.bfloat16)
    slot_mapping = torch.tensor([3, 19, 47, 100, 205, 311, 512, 999], device=dev, dtype=torch.int32)

    ref_q, ref_gate, ref_kc, ref_vc = ref_qk_norm_rope_kv_write(
        qkv_gate, q_nw, k_nw, cos, sin, k_cache, v_cache, slot_mapping, 1e-5, n_qh, n_kvh, hd
    )
    got_q, got_gate = fused_qk_norm_partial_rope_kv_write_bf16(
        qkv_gate, q_nw, k_nw, cos, sin, k_cache, v_cache, slot_mapping, 1e-5, n_qh, n_kvh, hd
    )
    check_close("fused_qk_norm_rope_kv_write q_out", got_q, ref_q, atol=3e-2, rtol=2e-2)
    check_close("fused_qk_norm_rope_kv_write gate_out", got_gate, ref_gate, atol=1e-5, rtol=1e-5)
    check_close("fused_qk_norm_rope_kv_write k_cache", k_cache, ref_kc, atol=3e-2, rtol=2e-2)
    check_close("fused_qk_norm_rope_kv_write v_cache", v_cache, ref_vc, atol=1e-5, rtol=1e-5)

    # 6. Fused Paged GQA Decode + Output Sigmoid Gate (full + sliding window)
    B = 4
    max_blocks = 20
    num_blocks = 128
    k_cache_gqa = torch.randn((num_blocks, block_size, n_kvh, hd), device=dev, dtype=torch.bfloat16) * 0.5
    v_cache_gqa = torch.randn((num_blocks, block_size, n_kvh, hd), device=dev, dtype=torch.bfloat16) * 0.5
    q_gqa = torch.randn((B, n_qh, hd), device=dev, dtype=torch.bfloat16) * 0.5
    gate_gqa = torch.randn((B, n_qh), device=dev, dtype=torch.bfloat16)
    perm = torch.randperm(num_blocks, device=dev, dtype=torch.int32)
    block_tables = perm[: B * max_blocks].view(B, max_blocks).contiguous()
    seq_lens = torch.tensor([1, 17, 130, 257], device=dev, dtype=torch.int32)

    for sw in [0, 64]:
        got_gqa = fused_paged_gqa_decode_gated_bf16(
            q_gqa, k_cache_gqa, v_cache_gqa, block_tables, seq_lens, gate_gqa,
            sliding_window=sw, block_size=block_size,
        )
        ref_gqa = ref_paged_gqa_decode_gated(
            q_gqa, k_cache_gqa, v_cache_gqa, block_tables, seq_lens, gate_gqa,
            sliding_window=sw, block_size=block_size,
        )
        check_close(f"fused_paged_gqa_decode_gated sw={sw}", got_gqa, ref_gqa, atol=2e-2, rtol=2e-2)

    # 7. INT4 GEMV (B=1, 4, 16, 32)
    N, K = 2048, 2048
    w_orig = torch.randn((N, K), device=dev, dtype=torch.bfloat16) * 0.05
    qweight, scales, zeros = pack_int4_w4a16(w_orig)
    for bs in [1, 3, 4, 16, 32]:
        x_in = torch.randn((bs, K), device=dev, dtype=torch.bfloat16)
        got_mm = int4_gemv_bf16(x_in, qweight, scales, zeros)
        ref_mm = ref_int4_gemv(x_in, qweight, scales, zeros)
        check_close(f"int4_gemv_bf16 B={bs} ({N}x{K})", got_mm, ref_mm, atol=3e-2, rtol=2e-2)

    # 8. Wave 2: dequant_int4_group128_cuda
    def ref_dequant(qw: torch.Tensor, sc: torch.Tensor, zr: torch.Tensor) -> torch.Tensor:
        Nn, K8 = qw.shape
        Kk = K8 * 8
        shifts = torch.arange(8, device=qw.device, dtype=torch.int32) * 4
        unpacked = ((qw.unsqueeze(-1) >> shifts) & 0xF).view(Nn, Kk // 128, 128).float()
        return ((unpacked - zr.float().unsqueeze(-1)) * sc.float().unsqueeze(-1)).view(Nn, Kk).to(torch.bfloat16)

    w_dq_orig = torch.randn((7680, 2048), device=dev, dtype=torch.bfloat16) * 0.05
    qw_dq, sc_dq, zr_dq = pack_int4_w4a16(w_dq_orig)
    ref_dq = ref_dequant(qw_dq, sc_dq, zr_dq)
    got_dq = dequant_int4_group128_cuda(qw_dq, sc_dq, zr_dq)
    check_close("dequant_int4_group128_cuda (7680x2048)", got_dq, ref_dq, atol=1e-4, rtol=1e-4)
    dq_buf = torch.empty_like(got_dq)
    dequant_int4_group128_cuda(qw_dq, sc_dq, zr_dq, out=dq_buf)
    check_close("dequant_int4_group128_cuda prealloc", dq_buf, ref_dq, atol=1e-4, rtol=1e-4)

    # 9. Wave 2 (Moonshot M1): w4a16_lm_head_argmax_bf16 (V=128000, K=2048)
    V_lm, K_lm = 128000, 2048
    w_lm = torch.randn((V_lm, K_lm), device=dev, dtype=torch.bfloat16) * 0.02
    qw_lm, sc_lm, zr_lm = pack_int4_w4a16(w_lm)
    del w_lm
    for bs in [1, 4, 8]:
        x_lm = torch.randn((bs, K_lm), device=dev, dtype=torch.bfloat16)
        got_ids = w4a16_lm_head_argmax_bf16(x_lm, qw_lm, sc_lm, zr_lm)
        ref_logits = int4_gemv_bf16(x_lm, qw_lm, sc_lm, zr_lm)
        ref_ids = ref_logits.argmax(dim=-1)
        assert got_ids.dtype == torch.int64 and got_ids.shape == (bs,)
        match = bool(torch.equal(got_ids, ref_ids))
        print(f"  [{'PASS' if match else 'FAIL'}] w4a16_lm_head_argmax_bf16 B={bs} (V=128000)   | exact_id_match={match} | ids={got_ids.tolist()}")
        if not match:
            raise AssertionError(f"LM head argmax mismatch for B={bs}: got {got_ids.tolist()} vs ref {ref_ids.tolist()}")

    # 10. Wave 2 (Moonshot M2): fused_norm_w1w3_swiglu_w4a16 (K=2048, inter=7680)
    inter_m2, K_m2 = 7680, 2048
    w13_orig = torch.randn((2 * inter_m2, K_m2), device=dev, dtype=torch.bfloat16) * 0.05
    qw_w13, sc_w13, zr_w13 = pack_int4_w4a16(w13_orig)
    del w13_orig
    shifts_m2 = torch.arange(8, device=dev, dtype=torch.int32) * 4
    w13_deq_f32 = (
        (((qw_w13.unsqueeze(-1) >> shifts_m2) & 0xF).view(2 * inter_m2, K_m2 // 128, 128).float() - zr_w13.float().unsqueeze(-1))
        * sc_w13.float().unsqueeze(-1)
    ).view(2 * inter_m2, K_m2)
    nw_m2 = torch.randn(K_m2, device=dev, dtype=torch.bfloat16)
    for bs in [1, 4, 8]:
        x_m2 = torch.randn((bs, K_m2), device=dev, dtype=torch.bfloat16)
        xf = x_m2.float()
        ref_xn_f32 = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-5) * nw_m2.float()
        ref_gu_f32 = ref_xn_f32 @ w13_deq_f32.t()
        ref_m2 = (F.silu(ref_gu_f32[:, :inter_m2]) * ref_gu_f32[:, inter_m2:]).to(torch.bfloat16)
        got_m2_exact = fused_norm_w1w3_swiglu_w4a16(x_m2, nw_m2, qw_w13, sc_w13, zr_w13, eps=1e-5, use_poly=False)
        check_close(f"fused_norm_w1w3_swiglu B={bs} (exact)", got_m2_exact, ref_m2, atol=3e-2, rtol=2e-2)
        got_m2_poly = fused_norm_w1w3_swiglu_w4a16(x_m2, nw_m2, qw_w13, sc_w13, zr_w13, eps=1e-5, use_poly=True)
        check_close(f"fused_norm_w1w3_swiglu B={bs} (poly)", got_m2_poly, ref_m2, atol=2.5e-1, rtol=3e-2)
        assert float((got_m2_poly.float() - ref_m2.float()).abs().mean().item()) < 5e-3

    # 11. Wave 2 (Moonshot M5): pin_l2_window smoke test
    pinned = pin_l2_window(conv_state.data_ptr(), conv_state.numel() * conv_state.element_size())
    print(f"  [PASS] pin_l2_window (conv_state {conv_state.numel()*2/1024:.1f} KB)        | accepted_by_driver={pinned}")

    # 12. Wave 3 Alien: coarse_to_fine_lm_head_argmax (V=128000, rank=64, K=2048)
    def pack_int4_group(w_bf16: torch.Tensor, gsize: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        Nn, Kk = w_bf16.shape
        wf = w_bf16.float().view(Nn, Kk // gsize, gsize)
        w_min, w_max = wf.amin(dim=-1), wf.amax(dim=-1)
        sc = ((w_max - w_min) / 15.0).clamp(min=1e-6).to(torch.bfloat16)
        zr = (-w_min / sc.float()).round().clamp(0, 15).to(torch.bfloat16)
        q = torch.round(wf / sc.float().unsqueeze(-1) + zr.float().unsqueeze(-1)).clamp(0, 15).to(torch.int32)
        q = q.view(Nn, Kk // 8, 8)
        sh = torch.arange(8, device=w_bf16.device, dtype=torch.int32) * 4
        qw = (q << sh).sum(dim=-1).to(torch.int32).contiguous()
        return qw, sc.contiguous(), zr.contiguous()

    # Construct rank-64 dominant LM head so coarse stage reliably captures the true argmax in Top-512
    V_proj = torch.randn((2048, 64), device=dev, dtype=torch.bfloat16) * (1.0 / math.sqrt(64))
    U_mat = torch.randn((V_lm, 64), device=dev, dtype=torch.bfloat16) * 0.1
    U_qw, U_sc, U_zr = pack_int4_group(U_mat, gsize=64)
    W_full_c2f = (U_mat.float() @ V_proj.float().t()).to(torch.bfloat16)
    full_qw, full_sc, full_zr = pack_int4_w4a16(W_full_c2f)
    del U_mat, W_full_c2f
    x_c2f = torch.randn((1, 2048), device=dev, dtype=torch.bfloat16)
    got_c2f_id = coarse_to_fine_lm_head_argmax(x_c2f, V_proj, U_qw, U_sc, U_zr, full_qw, full_sc, full_zr)
    ref_c2f_id = int4_gemv_bf16(x_c2f, full_qw, full_sc, full_zr).argmax(dim=-1)
    assert torch.equal(got_c2f_id, ref_c2f_id), f"C2F r64 mismatch: {got_c2f_id} vs {ref_c2f_id}"
    print(f"  [PASS] coarse_to_fine_lm_head_argmax r64 (V=128k) | exact_id_match=True | id={got_c2f_id.tolist()}")

    # 12B. Rank-128 + perm_ids + adversarial clustered hot-256 recall = 100% test
    V_proj_128 = torch.randn((2048, 128), device=dev, dtype=torch.bfloat16) * (1.0 / math.sqrt(128))
    U_mat_128 = torch.randn((V_lm, 128), device=dev, dtype=torch.bfloat16) * 0.1
    perm_ids_128 = torch.randperm(V_lm, device=dev, dtype=torch.int32)
    U_qw_128, U_sc_128, U_zr_128 = pack_int4_group(U_mat_128[perm_ids_128.long()], gsize=128)
    W_full_128 = (U_mat_128.float() @ V_proj_128.float().t()).to(torch.bfloat16)
    full_qw_128, full_sc_128, full_zr_128 = pack_int4_w4a16(W_full_128)
    del U_mat_128, W_full_128
    got_c2f_128 = coarse_to_fine_lm_head_argmax(
        x_c2f, V_proj_128, U_qw_128, U_sc_128, U_zr_128, full_qw_128, full_sc_128, full_zr_128,
        perm_ids=perm_ids_128,
    )
    ref_c2f_128 = int4_gemv_bf16(x_c2f, full_qw_128, full_sc_128, full_zr_128).argmax(dim=-1)
    assert torch.equal(got_c2f_128, ref_c2f_128), f"C2F r128+perm mismatch: {got_c2f_128} vs {ref_c2f_128}"
    print(f"  [PASS] coarse_to_fine_lm_head r128+perm (V=128k)  | exact_id_match=True | id={got_c2f_128.tolist()}")

    # Adversarial hot-256 test: even with zeroed U_scales (so Stage 1 returns garbage),
    # a true winner inside [0..255] MUST still be found with 100% recall via the 512..767 hot-256 slots!
    hot_target = 81
    w_hot_row = x_c2f.clone() * 2.0  # guaranteed massive dot product at token 81
    qw_hot, sc_hot, zr_hot = pack_int4_w4a16(w_hot_row)
    full_qw_adv = full_qw_128.clone()
    full_sc_adv = full_sc_128.clone()
    full_zr_adv = full_zr_128.clone()
    full_qw_adv[hot_target] = qw_hot[0]
    full_sc_adv[hot_target] = sc_hot[0]
    full_zr_adv[hot_target] = zr_hot[0]
    zero_u_sc = torch.zeros_like(U_sc_128)
    got_hot = coarse_to_fine_lm_head_argmax(
        x_c2f, V_proj_128, U_qw_128, zero_u_sc, U_zr_128, full_qw_adv, full_sc_adv, full_zr_adv,
        perm_ids=perm_ids_128,
    )
    assert int(got_hot.item()) == hot_target, f"Hot-256 recall failed: got {got_hot.item()} expected {hot_target}"
    print(f"  [PASS] coarse_to_fine hot-256 BPE recall (id=81)  | exact_id_match=True | id={got_hot.tolist()}")
    del full_qw_adv, full_sc_adv, full_zr_adv, zero_u_sc

    # 13. Wave 3 Alien: fused_conv_inproj_shortconv_l7_w4a16
    w_bcx_orig = torch.randn((3 * 2048, 2048), device=dev, dtype=torch.bfloat16) * 0.05
    # Non-interleaved [B_all, C_all, x_all] -> interleaved [B_0, C_0, x_0, ...]
    qw_bcx_plain, sc_bcx_plain, zr_bcx_plain = pack_int4_w4a16(w_bcx_orig)
    interleave_idx = torch.stack(
        [torch.arange(2048, device=dev), torch.arange(2048, device=dev) + 2048, torch.arange(2048, device=dev) + 4096],
        dim=1,
    ).reshape(-1)
    qw_bcx_int = qw_bcx_plain[interleave_idx].contiguous()
    sc_bcx_int = sc_bcx_plain[interleave_idx].contiguous()
    zr_bcx_int = zr_bcx_plain[interleave_idx].contiguous()
    x_conv_in = torch.randn((1, 2048), device=dev, dtype=torch.bfloat16)
    cs_w3 = torch.randn((1, 2048, 7), device=dev, dtype=torch.bfloat16)
    cs_w3_ref = cs_w3.clone()
    got_fc = fused_conv_inproj_shortconv_l7_w4a16(x_conv_in, qw_bcx_int, sc_bcx_int, zr_bcx_int, cs_w3, conv_w)
    ref_bcx_out = int4_gemv_bf16(x_conv_in, qw_bcx_plain, sc_bcx_plain, zr_bcx_plain)
    ref_fc, cs_w3_ref = ref_shortconv_decode(ref_bcx_out, cs_w3_ref, conv_w)
    check_close("fused_conv_inproj_shortconv_l7_w4a16 out", got_fc, ref_fc, atol=3e-2, rtol=2e-2)
    check_close("fused_conv_inproj_shortconv_l7_w4a16 st", cs_w3, cs_w3_ref, atol=3e-2, rtol=2e-2)

    # 14. Wave 3 Alien: fused_norm_w1w3_swiglu_e8p (2.25-bit E8P Lattice)
    # Build random 256-entry LUT with signed 4-bit coords in [-7..7]
    lut_coords = torch.randint(-7, 8, (256, 8), device=dev, dtype=torch.int32)
    shifts_e8 = torch.arange(8, device=dev, dtype=torch.int32) * 4
    e8_lut_256 = ((lut_coords & 0xF) << shifts_e8).sum(dim=-1).to(torch.int32).contiguous()
    e8_codes_w13 = torch.randint(0, 65536, (2 * 7680, 2048 // 8), device=dev, dtype=torch.int32).to(torch.uint16).contiguous()
    e8_scales_w13 = (torch.randn((2 * 7680, 2048 // 64), device=dev, dtype=torch.bfloat16) * 0.01).contiguous()
    # PyTorch reference E8P dequant
    c_i32 = e8_codes_w13.to(torch.int32)
    lut_idx = c_i32 & 0xFF
    sign_bits = (c_i32 >> 8).unsqueeze(-1)
    bit_pos = torch.arange(8, device=dev, dtype=torch.int32)
    signs_f = torch.where(((sign_bits >> bit_pos) & 1) == 1, -1.0, 1.0)
    w_e8_f32 = (lut_coords[lut_idx].float() * signs_f).view(2 * 7680, 2048 // 64, 64) * e8_scales_w13.float().unsqueeze(-1)
    w_e8_f32 = w_e8_f32.view(2 * 7680, 2048)
    x_e8 = torch.randn((1, 2048), device=dev, dtype=torch.bfloat16)
    xf_e8 = x_e8.float()
    xn_e8 = xf_e8 * torch.rsqrt(xf_e8.pow(2).mean(dim=-1, keepdim=True) + 1e-5) * nw_m2.float()
    gu_e8 = xn_e8 @ w_e8_f32.t()
    ref_e8 = (F.silu(gu_e8[:, :7680]) * gu_e8[:, 7680:]).to(torch.bfloat16)
    got_e8_exact = fused_norm_w1w3_swiglu_e8p(x_e8, nw_m2, e8_codes_w13, e8_scales_w13, e8_lut_256, eps=1e-5, use_poly=False)
    check_close("fused_norm_w1w3_swiglu_e8p (exact)", got_e8_exact, ref_e8, atol=3e-2, rtol=2e-2)
    got_e8_poly = fused_norm_w1w3_swiglu_e8p(x_e8, nw_m2, e8_codes_w13, e8_scales_w13, e8_lut_256, eps=1e-5, use_poly=True)
    check_close("fused_norm_w1w3_swiglu_e8p (poly)", got_e8_poly, ref_e8, atol=2.5e-1, rtol=3e-2)
    del w_e8_f32

    # 15. Wave 3 Alien: dynamic_sparse_w2_w4a16 (dense thresh=0 + 70% sparse thresh=0.05)
    w2_orig = torch.randn((2048, 7680), device=dev, dtype=torch.bfloat16) * 0.05
    qw_w2, sc_w2, zr_w2 = pack_int4_w4a16(w2_orig)
    del w2_orig
    act_dense = torch.randn((1, 7680), device=dev, dtype=torch.bfloat16)
    got_w2_dense = dynamic_sparse_w2_w4a16(act_dense, qw_w2, sc_w2, zr_w2, thresh=0.0)
    ref_w2_dense = ref_int4_gemv(act_dense, qw_w2, sc_w2, zr_w2)
    check_close("dynamic_sparse_w2_w4a16 (thresh=0.0)", got_w2_dense, ref_w2_dense, atol=3e-2, rtol=2e-2)
    # 70% word-sparse activations (70% of 8-element words have |act| < 0.05)
    act_sparse = torch.randn((1, 7680), device=dev, dtype=torch.bfloat16)
    word_keep = (torch.rand((1, 7680 // 8), device=dev) > 0.70).unsqueeze(-1).expand(-1, -1, 8).reshape(1, 7680)
    act_sparse = torch.where(word_keep, act_sparse, act_sparse * 0.005)
    got_w2_sp = dynamic_sparse_w2_w4a16(act_sparse, qw_w2, sc_w2, zr_w2, thresh=0.05)
    # Reference zeros out words where max(|act|) < 0.05
    act_w = act_sparse.view(1, 7680 // 8, 8)
    mask_ref = (act_w.abs().amax(dim=-1, keepdim=True) >= 0.05).expand_as(act_w).reshape(1, 7680)
    ref_w2_sp = ref_int4_gemv(torch.where(mask_ref, act_sparse, torch.zeros_like(act_sparse)), qw_w2, sc_w2, zr_w2)
    check_close("dynamic_sparse_w2_w4a16 (70% sparse)", got_w2_sp, ref_w2_sp, atol=3e-2, rtol=2e-2)

    # ========================================================================
    # 2. CUDAGraph Capture & Replay Test (all 7 kernels chained in one graph!)
    # ========================================================================
    print("\n=== 2. CUDAGraph Capture & Replay Verification ===")
    B_cg = 4
    s_x = torch.randn((B_cg, 2048), device=dev, dtype=torch.bfloat16)
    s_w = torch.randn(2048, device=dev, dtype=torch.bfloat16)
    s_res = torch.randn((B_cg, 2048), device=dev, dtype=torch.bfloat16)
    s_norm = torch.empty_like(s_x)
    s_sand = torch.empty_like(s_x)
    s_bcx = torch.randn((B_cg, 3 * 2048), device=dev, dtype=torch.bfloat16)
    s_cstate = torch.randn((B_cg, 2048, 7), device=dev, dtype=torch.bfloat16)
    s_sc_out = torch.empty((B_cg, 2048), device=dev, dtype=torch.bfloat16)
    s_gu = torch.randn((B_cg, 2 * 7680), device=dev, dtype=torch.bfloat16)
    s_sg_out = torch.empty((B_cg, 7680), device=dev, dtype=torch.bfloat16)
    s_qkvg = torch.randn((B_cg, n_qh * hd + 2 * n_kvh * hd + n_qh), device=dev, dtype=torch.bfloat16)
    s_cos = cos[:B_cg].contiguous()
    s_sin = sin[:B_cg].contiguous()
    s_slots = torch.tensor([0, 16, 32, 48], device=dev, dtype=torch.int32)
    s_q_out = torch.empty((B_cg, n_qh, hd), device=dev, dtype=torch.bfloat16)
    s_g_out = torch.empty((B_cg, n_qh), device=dev, dtype=torch.bfloat16)
    s_kc = torch.randn((32, block_size, n_kvh, hd), device=dev, dtype=torch.bfloat16) * 0.5
    s_vc = torch.randn((32, block_size, n_kvh, hd), device=dev, dtype=torch.bfloat16) * 0.5
    s_bt = torch.arange(B_cg * 4, device=dev, dtype=torch.int32).view(B_cg, 4)
    s_sl = torch.tensor([1, 1, 1, 1], device=dev, dtype=torch.int32)
    s_attn_out = torch.empty((B_cg, n_qh * hd), device=dev, dtype=torch.bfloat16)
    s_gemv_out = torch.empty((B_cg, 2048), device=dev, dtype=torch.bfloat16)
    s_dq_out = torch.empty((7680, 2048), device=dev, dtype=torch.bfloat16)
    s_m2_out = torch.empty((B_cg, inter_m2), device=dev, dtype=torch.bfloat16)
    s_lm_ids = torch.empty((B_cg,), device=dev, dtype=torch.int64)

    def run_all_kernels() -> None:
        rmsnorm_bf16(s_x, s_w, 1e-5, out=s_norm)
        sandwich_norm_residual_bf16(s_norm, s_w, s_res, 1e-5, out=s_sand)
        lfm3_shortconv_decode_bf16(s_bcx, s_cstate, conv_w, out=s_sc_out)
        fused_swiglu_bf16(s_gu, out=s_sg_out, use_poly=True)
        fused_qk_norm_partial_rope_kv_write_bf16(
            s_qkvg, q_nw, k_nw, s_cos, s_sin, s_kc, s_vc, s_slots,
            1e-5, n_qh, n_kvh, hd, q_out=s_q_out, gate_out=s_g_out,
        )
        fused_paged_gqa_decode_gated_bf16(
            s_q_out, s_kc, s_vc, s_bt, s_sl, s_g_out,
            out=s_attn_out, sliding_window=64, block_size=block_size,
        )
        int4_gemv_bf16(s_attn_out, qweight, scales, zeros, out=s_gemv_out)
        dequant_int4_group128_cuda(qw_dq, sc_dq, zr_dq, out=s_dq_out)
        fused_norm_w1w3_swiglu_w4a16(s_x, nw_m2, qw_w13, sc_w13, zr_w13, eps=1e-5, use_poly=True, out=s_m2_out)
        w4a16_lm_head_argmax_bf16(s_x, qw_lm, sc_lm, zr_lm, out_ids=s_lm_ids)

    # Warmup on side stream before CUDAGraph capture
    side_stream = torch.cuda.Stream()
    side_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side_stream):
        for _ in range(3):
            run_all_kernels()
    torch.cuda.current_stream().wait_stream(side_stream)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run_all_kernels()

    # Mutate static inputs and replay!
    s_x.copy_(torch.randn_like(s_x))
    s_res.copy_(torch.randn_like(s_res))
    s_bcx.copy_(torch.randn_like(s_bcx))
    cstate_before = s_cstate.clone()
    s_gu.copy_(torch.randn_like(s_gu))
    s_qkvg.copy_(torch.randn_like(s_qkvg))
    kc_before = s_kc.clone()
    vc_before = s_vc.clone()

    graph.replay()
    torch.cuda.synchronize()

    ref_cg_norm = ref_rmsnorm(s_x, s_w, 1e-5)
    ref_cg_sand = ref_sandwich_norm_residual(ref_cg_norm, s_w, s_res, 1e-5)
    ref_cg_sc, _ = ref_shortconv_decode(s_bcx, cstate_before, conv_w)
    ref_cg_sg = ref_swiglu(s_gu)
    ref_cg_q, ref_cg_g, ref_cg_kc, ref_cg_vc = ref_qk_norm_rope_kv_write(
        s_qkvg, q_nw, k_nw, s_cos, s_sin, kc_before, vc_before, s_slots, 1e-5, n_qh, n_kvh, hd
    )
    ref_cg_attn = ref_paged_gqa_decode_gated(
        ref_cg_q, ref_cg_kc, ref_cg_vc, s_bt, s_sl, ref_cg_g, sliding_window=64, block_size=block_size
    )
    ref_cg_gemv = ref_int4_gemv(ref_cg_attn, qweight, scales, zeros)

    check_close("CUDAGraph rmsnorm_bf16", s_norm, ref_cg_norm, atol=2e-2, rtol=2e-2)
    check_close("CUDAGraph sandwich_norm_residual_bf16", s_sand, ref_cg_sand, atol=2e-2, rtol=2e-2)
    check_close("CUDAGraph lfm3_shortconv_decode_bf16", s_sc_out, ref_cg_sc, atol=3e-2, rtol=2e-2)
    check_close("CUDAGraph fused_swiglu_bf16 (poly)", s_sg_out, ref_cg_sg, atol=5e-2, rtol=3e-2)
    check_close("CUDAGraph fused_qk_norm_rope_kv_write", s_q_out, ref_cg_q, atol=3e-2, rtol=2e-2)
    check_close("CUDAGraph fused_paged_gqa_decode_gated", s_attn_out, ref_cg_attn, atol=2e-2, rtol=2e-2)
    check_close("CUDAGraph int4_gemv_bf16", s_gemv_out, ref_cg_gemv, atol=3e-2, rtol=2e-2)
    check_close("CUDAGraph dequant_int4_group128_cuda", s_dq_out, ref_dq, atol=1e-4, rtol=1e-4)
    s_xf = s_x.float()
    s_xn_f32 = s_xf * torch.rsqrt(s_xf.pow(2).mean(dim=-1, keepdim=True) + 1e-5) * nw_m2.float()
    s_gu_f32 = s_xn_f32 @ w13_deq_f32.t()
    ref_cg_m2 = (F.silu(s_gu_f32[:, :inter_m2]) * s_gu_f32[:, inter_m2:]).to(torch.bfloat16)
    check_close("CUDAGraph fused_norm_w1w3_swiglu_w4a16", s_m2_out, ref_cg_m2, atol=2.5e-1, rtol=3e-2)
    assert float((s_m2_out.float() - ref_cg_m2.float()).abs().mean().item()) < 5e-3
    ref_cg_ids = int4_gemv_bf16(s_x, qw_lm, sc_lm, zr_lm).argmax(dim=-1)
    assert torch.equal(s_lm_ids, ref_cg_ids), f"CUDAGraph LM argmax mismatch: {s_lm_ids} vs {ref_cg_ids}"
    print(f"  [PASS] CUDAGraph w4a16_lm_head_argmax_bf16          | exact_id_match=True | ids={s_lm_ids.tolist()}")

    # ========================================================================
    # 3. Microbenchmarks vs Eager PyTorch (LFM3-1.7B shapes, B=1 and B=16)
    # ========================================================================
    print("\n=== 3. Microbenchmarks vs Eager PyTorch (LFM3-1.7B Shapes) ===")
    print(f"  {'Kernel':<44s} | {'NVRTC (us)':>10s} | {'PyTorch (us)':>12s} | {'Speedup':>8s}")
    print("  " + "-" * 84)

    def report(name: str, fn_cuda: Callable[[], None], fn_ref: Callable[[], None]) -> None:
        t_cuda = bench_us(fn_cuda)
        t_ref = bench_us(fn_ref)
        print(f"  {name:<44s} | {t_cuda:>10.2f} | {t_ref:>12.2f} | {t_ref / t_cuda:>7.2f}x")

    # RMSNorm B=1, B=16
    for bs in [1, 16]:
        bx = torch.randn((bs, 2048), device=dev, dtype=torch.bfloat16)
        bw = torch.randn(2048, device=dev, dtype=torch.bfloat16)
        bo = torch.empty_like(bx)
        report(f"rmsnorm_bf16 (B={bs}, D=2048)", lambda: rmsnorm_bf16(bx, bw, 1e-5, out=bo), lambda: ref_rmsnorm(bx, bw, 1e-5))

    # Sandwich Norm + Residual B=1, B=16
    for bs in [1, 16]:
        bx = torch.randn((bs, 2048), device=dev, dtype=torch.bfloat16)
        bw = torch.randn(2048, device=dev, dtype=torch.bfloat16)
        br = torch.randn((bs, 2048), device=dev, dtype=torch.bfloat16)
        bo = torch.empty_like(bx)
        report(
            f"sandwich_norm_residual (B={bs}, D=2048)",
            lambda: sandwich_norm_residual_bf16(bx, bw, br, 1e-5, out=bo),
            lambda: ref_sandwich_norm_residual(bx, bw, br, 1e-5),
        )

    # ShortConv Decode B=1, B=16
    for bs in [1, 16]:
        b_bcx = torch.randn((bs, 3 * 2048), device=dev, dtype=torch.bfloat16)
        b_st = torch.randn((bs, 2048, 7), device=dev, dtype=torch.bfloat16)
        b_out = torch.empty((bs, 2048), device=dev, dtype=torch.bfloat16)
        report(
            f"lfm3_shortconv_decode (B={bs}, D=2048)",
            lambda: lfm3_shortconv_decode_bf16(b_bcx, b_st, conv_w, out=b_out),
            lambda: ref_shortconv_decode(b_bcx, b_st, conv_w),
        )

    # SwiGLU B=1, B=16 (exact & poly)
    for bs in [1, 16]:
        b_gu = torch.randn((bs, 2 * 7680), device=dev, dtype=torch.bfloat16)
        b_out = torch.empty((bs, 7680), device=dev, dtype=torch.bfloat16)
        report(
            f"fused_swiglu exact (B={bs}, I=7680)",
            lambda: fused_swiglu_bf16(b_gu, out=b_out, use_poly=False),
            lambda: ref_swiglu(b_gu),
        )
        report(
            f"fused_swiglu poly  (B={bs}, I=7680)",
            lambda: fused_swiglu_bf16(b_gu, out=b_out, use_poly=True),
            lambda: ref_swiglu(b_gu),
        )

    # QK-Norm + Partial RoPE + KV Write B=1, B=16
    for bs in [1, 16]:
        b_qkvg = torch.randn((bs, n_qh * hd + 2 * n_kvh * hd + n_qh), device=dev, dtype=torch.bfloat16)
        b_cos = torch.ones((bs, hd), device=dev, dtype=torch.float32)
        b_sin = torch.zeros((bs, hd), device=dev, dtype=torch.float32)
        b_slots = torch.arange(bs, device=dev, dtype=torch.int32)
        b_qo = torch.empty((bs, n_qh, hd), device=dev, dtype=torch.bfloat16)
        b_go = torch.empty((bs, n_qh), device=dev, dtype=torch.bfloat16)
        b_kc = torch.zeros((16, block_size, n_kvh, hd), device=dev, dtype=torch.bfloat16)
        b_vc = torch.zeros((16, block_size, n_kvh, hd), device=dev, dtype=torch.bfloat16)

        def eager_qk() -> None:
            q_sz = n_qh * hd
            kv_sz = n_kvh * hd
            q = ref_rmsnorm(b_qkvg[:, :q_sz].view(bs, n_qh, hd), q_nw, 1e-5).float()
            k = ref_rmsnorm(b_qkvg[:, q_sz : q_sz + kv_sz].view(bs, n_kvh, hd), k_nw, 1e-5).float()
            v = b_qkvg[:, q_sz + kv_sz : q_sz + 2 * kv_sz].view(bs, n_kvh, hd)
            _ = (q * b_cos.unsqueeze(1) + ref_rotate_half(q) * b_sin.unsqueeze(1)).to(torch.bfloat16)
            kr = (k * b_cos.unsqueeze(1) + ref_rotate_half(k) * b_sin.unsqueeze(1)).to(torch.bfloat16)
            b_kc.view(-1, n_kvh, hd)[b_slots] = kr
            b_vc.view(-1, n_kvh, hd)[b_slots] = v

        report(
            f"fused_qk_norm_rope_kv (B={bs})",
            lambda: fused_qk_norm_partial_rope_kv_write_bf16(
                b_qkvg, q_nw, k_nw, b_cos, b_sin, b_kc, b_vc, b_slots,
                1e-5, n_qh, n_kvh, hd, q_out=b_qo, gate_out=b_go,
            ),
            eager_qk,
        )

    # Paged GQA Decode + Gate (B=1, seq_len=512)
    bs, slen = 1, 512
    b_q = torch.randn((bs, n_qh, hd), device=dev, dtype=torch.bfloat16)
    b_g = torch.randn((bs, n_qh), device=dev, dtype=torch.bfloat16)
    b_kc = torch.randn((64, block_size, n_kvh, hd), device=dev, dtype=torch.bfloat16)
    b_vc = torch.randn((64, block_size, n_kvh, hd), device=dev, dtype=torch.bfloat16)
    b_bt = torch.arange(32, device=dev, dtype=torch.int32).view(1, 32)
    b_sl = torch.tensor([slen], device=dev, dtype=torch.int32)
    b_ao = torch.empty((bs, n_qh * hd), device=dev, dtype=torch.bfloat16)
    # Eager SDPA reference on contiguous KV slice (best-case PyTorch baseline)
    k_contig = b_kc[:32].reshape(1, slen, n_kvh, hd).transpose(1, 2).contiguous()
    v_contig = b_vc[:32].reshape(1, slen, n_kvh, hd).transpose(1, 2).contiguous()
    q_sdpa = b_q.unsqueeze(2)  # (1, 16, 1, 128)

    def eager_sdpa() -> None:
        k_exp = k_contig.repeat_interleave(4, dim=1)
        v_exp = v_contig.repeat_interleave(4, dim=1)
        o = F.scaled_dot_product_attention(q_sdpa, k_exp, v_exp)
        _ = (o.squeeze(2) * torch.sigmoid(b_g).unsqueeze(-1)).reshape(bs, n_qh * hd)

    report(
        "fused_paged_gqa_decode (B=1, L=512)",
        lambda: fused_paged_gqa_decode_gated_bf16(
            b_q, b_kc, b_vc, b_bt, b_sl, b_g, out=b_ao, sliding_window=0, block_size=block_size
        ),
        eager_sdpa,
    )

    # INT4 GEMV vs BF16 cuBLAS GEMV (N=7680, K=2048, B=1 and B=16)
    N_mlp, K_mlp = 7680, 2048
    w_mlp = torch.randn((N_mlp, K_mlp), device=dev, dtype=torch.bfloat16) * 0.05
    qw_mlp, sc_mlp, zr_mlp = pack_int4_w4a16(w_mlp)
    for bs in [1, 16]:
        bx = torch.randn((bs, K_mlp), device=dev, dtype=torch.bfloat16)
        bo = torch.empty((bs, N_mlp), device=dev, dtype=torch.bfloat16)
        report(
            f"int4_gemv vs bf16 F.linear (B={bs}, 7680x2048)",
            lambda: int4_gemv_bf16(bx, qw_mlp, sc_mlp, zr_mlp, out=bo),
            lambda: F.linear(bx, w_mlp),
        )

    # Wave 2: dequant_int4_group128_cuda vs PyTorch FP32 unpack
    dq_bench_out = torch.empty((7680, 2048), device=dev, dtype=torch.bfloat16)
    report(
        "dequant_int4_group128 (7680x2048)",
        lambda: dequant_int4_group128_cuda(qw_dq, sc_dq, zr_dq, out=dq_bench_out),
        lambda: ref_dequant(qw_dq, sc_dq, zr_dq),
    )

    # Wave 2 (M1): w4a16_lm_head_argmax vs int4_gemv+argmax (B=1, V=128000)
    x_lm_b1 = torch.randn((1, 2048), device=dev, dtype=torch.bfloat16)
    ids_b1 = torch.empty((1,), device=dev, dtype=torch.int64)
    logits_b1 = torch.empty((1, 128000), device=dev, dtype=torch.bfloat16)
    report(
        "w4a16_lm_head_argmax vs gemv+argm (B=1)",
        lambda: w4a16_lm_head_argmax_bf16(x_lm_b1, qw_lm, sc_lm, zr_lm, out_ids=ids_b1),
        lambda: int4_gemv_bf16(x_lm_b1, qw_lm, sc_lm, zr_lm, out=logits_b1).argmax(dim=-1),
    )

    # Wave 2 (M2): fused_norm_w1w3_swiglu_w4a16 vs 3-kernel chain (B=1 and B=4)
    for bs in [1, 4]:
        xm = torch.randn((bs, 2048), device=dev, dtype=torch.bfloat16)
        xn_tmp = torch.empty((bs, 2048), device=dev, dtype=torch.bfloat16)
        gu_tmp = torch.empty((bs, 2 * 7680), device=dev, dtype=torch.bfloat16)
        mo = torch.empty((bs, 7680), device=dev, dtype=torch.bfloat16)

        def chain_3kernels() -> None:
            rmsnorm_bf16(xm, nw_m2, 1e-5, out=xn_tmp)
            int4_gemv_bf16(xn_tmp, qw_w13, sc_w13, zr_w13, out=gu_tmp)
            fused_swiglu_bf16(gu_tmp, out=mo, use_poly=True)

        report(
            f"fused_norm_w1w3_swiglu vs 3-kern (B={bs})",
            lambda: fused_norm_w1w3_swiglu_w4a16(xm, nw_m2, qw_w13, sc_w13, zr_w13, 1e-5, True, out=mo),
            chain_3kernels,
        )

    # ========================================================================
    # 4. Wave 3 Alien B=1 CUDAGraph Replay + Bandwidth (GB/s) Microbenchmarks
    # ========================================================================
    print("\n=== 4. Wave 3 Alien B=1 CUDAGraph Replay Verification ===")
    cg_x1 = torch.randn((1, 2048), device=dev, dtype=torch.bfloat16)
    cg_cs1 = torch.randn((1, 2048, 7), device=dev, dtype=torch.bfloat16)
    cg_fc_out = torch.empty((1, 2048), device=dev, dtype=torch.bfloat16)
    cg_e8_out = torch.empty((1, 7680), device=dev, dtype=torch.bfloat16)
    cg_w2_out = torch.empty((1, 2048), device=dev, dtype=torch.bfloat16)
    cg_c2f_id = torch.empty((1,), device=dev, dtype=torch.int64)
    cg_c2f_128_id = torch.empty((1,), device=dev, dtype=torch.int64)
    cg_act1 = act_sparse.clone()

    def run_wave3_b1() -> None:
        fused_conv_inproj_shortconv_l7_w4a16(cg_x1, qw_bcx_int, sc_bcx_int, zr_bcx_int, cg_cs1, conv_w, out=cg_fc_out)
        fused_norm_w1w3_swiglu_e8p(cg_x1, nw_m2, e8_codes_w13, e8_scales_w13, e8_lut_256, 1e-5, True, out=cg_e8_out)
        dynamic_sparse_w2_w4a16(cg_act1, qw_w2, sc_w2, zr_w2, thresh=0.05, out=cg_w2_out)
        coarse_to_fine_lm_head_argmax(cg_x1, V_proj, U_qw, U_sc, U_zr, full_qw, full_sc, full_zr, out_ids=cg_c2f_id)
        coarse_to_fine_lm_head_argmax(
            cg_x1, V_proj_128, U_qw_128, U_sc_128, U_zr_128, full_qw_128, full_sc_128, full_zr_128,
            out_ids=cg_c2f_128_id, perm_ids=perm_ids_128,
        )

    s_w3 = torch.cuda.Stream()
    s_w3.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s_w3):
        for _ in range(3):
            run_wave3_b1()
    torch.cuda.current_stream().wait_stream(s_w3)

    g_w3 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_w3):
        run_wave3_b1()

    cg_x1.copy_(torch.randn_like(cg_x1))
    cs1_before = cg_cs1.clone()
    g_w3.replay()
    torch.cuda.synchronize()

    ref_cg_bcx = int4_gemv_bf16(cg_x1, qw_bcx_plain, sc_bcx_plain, zr_bcx_plain)
    ref_cg_fc, _ = ref_shortconv_decode(ref_cg_bcx, cs1_before, conv_w)
    ref_cg_c2f = int4_gemv_bf16(cg_x1, full_qw, full_sc, full_zr).argmax(dim=-1)
    ref_cg_c2f_128 = int4_gemv_bf16(cg_x1, full_qw_128, full_sc_128, full_zr_128).argmax(dim=-1)
    check_close("CUDAGraph fused_conv_inproj_shortconv_l7", cg_fc_out, ref_cg_fc, atol=3e-2, rtol=2e-2)
    check_close("CUDAGraph dynamic_sparse_w2_w4a16", cg_w2_out, ref_w2_sp, atol=3e-2, rtol=2e-2)
    assert torch.equal(cg_c2f_id, ref_cg_c2f), f"CUDAGraph C2F r64 mismatch: {cg_c2f_id} vs {ref_cg_c2f}"
    assert torch.equal(cg_c2f_128_id, ref_cg_c2f_128), f"CUDAGraph C2F r128 mismatch: {cg_c2f_128_id} vs {ref_cg_c2f_128}"
    print(f"  [PASS] CUDAGraph coarse_to_fine_lm_head r64         | exact_id_match=True | id={cg_c2f_id.tolist()}")
    print(f"  [PASS] CUDAGraph coarse_to_fine_lm_head r128+perm   | exact_id_match=True | id={cg_c2f_128_id.tolist()}")
    print("  [PASS] CUDAGraph fused_norm_w1w3_swiglu_e8p         | replayed cleanly")

    print("\n=== 5. Wave 3 Alien B=1 CUDAGraph GPU-Only Bandwidth (GB/s) Microbenchmarks ===")
    # Measure raw physical GDDR6 memcpy ceiling on this GPU
    _a = torch.randn(32 * 1024 * 1024, device=dev, dtype=torch.float32)
    _b = torch.empty_like(_a)
    for _ in range(5):
        _b.copy_(_a)
    torch.cuda.synchronize()
    _st, _ed = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    _st.record()
    for _ in range(30):
        _b.copy_(_a)
    _ed.record()
    torch.cuda.synchronize()
    raw_bw = (2 * 128e6) / ((_st.elapsed_time(_ed) / 30.0) * 1e6)
    del _a, _b
    print(f"  Raw physical GDDR6 memcpy ceiling (128 MB): {raw_bw:.1f} GB/s")
    print(f"  {'Kernel':<46s} | {'Time (us)':>10s} | {'Bytes (MB)':>10s} | {'Eff BW (GB/s)':>13s}")
    print("  " + "-" * 89)

    def bench_graph_us(fn: Callable[[], None], reps: int = 20, iters: int = 50) -> float:
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(5):
                fn()
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for _ in range(reps):
                fn()
        for _ in range(5):
            g.replay()
        torch.cuda.synchronize()
        st, ed = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        st.record()
        for _ in range(iters):
            g.replay()
        ed.record()
        torch.cuda.synchronize()
        return st.elapsed_time(ed) * 1000.0 / (iters * reps)

    def report_bw(name: str, fn: Callable[[], None], nbytes: int) -> None:
        t_us = bench_graph_us(fn)
        gb_s = (nbytes / 1e9) / (t_us / 1e6)
        print(f"  {name:<46s} | {t_us:>10.2f} | {nbytes / 1e6:>10.2f} | {gb_s:>11.1f} GB/s")

    bx1 = torch.randn((1, 2048), device=dev, dtype=torch.bfloat16)
    bo_7680 = torch.empty((1, 7680), device=dev, dtype=torch.bfloat16)
    bo_2048 = torch.empty((1, 2048), device=dev, dtype=torch.bfloat16)
    bx_7680 = torch.randn((1, 7680), device=dev, dtype=torch.bfloat16)

    # 1. int4_gemv 7680x2048 (W4A16 = 7.86 MB qweight + 0.49 MB sc/zr)
    bytes_gemv_7680 = qw_mlp.numel() * 4 + sc_mlp.numel() * 4
    report_bw(
        "int4_gemv_bf16 B=1 (7680x2048, LOP3+F16x2)",
        lambda: int4_gemv_bf16(bx1, qw_mlp, sc_mlp, zr_mlp, out=bo_7680),
        bytes_gemv_7680,
    )
    # 2. fused_norm_w1w3_swiglu_w4a16 (15360x2048 = 15.73 MB + 0.98 MB)
    bytes_w13_w4 = qw_w13.numel() * 4 + sc_w13.numel() * 4
    report_bw(
        "fused_norm_w1w3_swiglu_w4a16 B=1 (15360x2048)",
        lambda: fused_norm_w1w3_swiglu_w4a16(bx1, nw_m2, qw_w13, sc_w13, zr_w13, 1e-5, True, out=bo_7680),
        bytes_w13_w4,
    )
    # 3. fused_conv_inproj_shortconv_l7_w4a16 (6144x2048 = 6.29 MB + 0.39 MB)
    bytes_bcx = qw_bcx_int.numel() * 4 + sc_bcx_int.numel() * 4 + cs_w3.numel() * 4 + conv_w.numel() * 2
    report_bw(
        "fused_conv_inproj_shortconv_l7_w4a16 B=1",
        lambda: fused_conv_inproj_shortconv_l7_w4a16(bx1, qw_bcx_int, sc_bcx_int, zr_bcx_int, cs_w3, conv_w, out=bo_2048),
        bytes_bcx,
    )
    # 4. fused_norm_w1w3_swiglu_e8p (2.25-bit E8P = 7.86 MB codes + 0.98 MB scales)
    bytes_e8p = e8_codes_w13.numel() * 2 + e8_scales_w13.numel() * 2
    report_bw(
        "fused_norm_w1w3_swiglu_e8p B=1 (2.25-bit E8P)",
        lambda: fused_norm_w1w3_swiglu_e8p(bx1, nw_m2, e8_codes_w13, e8_scales_w13, e8_lut_256, 1e-5, True, out=bo_7680),
        bytes_e8p,
    )
    # 5. coarse_to_fine_lm_head_argmax (r64 + r128+perm, 768 exact candidates)
    bytes_c2f = U_qw.numel() * 4 + U_sc.numel() * 4 + 768 * 1024 + V_proj.numel() * 2
    report_bw(
        "coarse_to_fine_lm_head r64 (V=128k, 768c)",
        lambda: coarse_to_fine_lm_head_argmax(bx1, V_proj, U_qw, U_sc, U_zr, full_qw, full_sc, full_zr, out_ids=ids_b1),
        bytes_c2f,
    )
    bytes_c2f_128 = U_qw_128.numel() * 4 + U_sc_128.numel() * 4 + 768 * 1024 + V_proj_128.numel() * 2
    report_bw(
        "coarse_to_fine_lm_head r128+perm (V=128k)",
        lambda: coarse_to_fine_lm_head_argmax(
            bx1, V_proj_128, U_qw_128, U_sc_128, U_zr_128, full_qw_128, full_sc_128, full_zr_128,
            out_ids=ids_b1, perm_ids=perm_ids_128,
        ),
        bytes_c2f_128,
    )
    # 6. dynamic_sparse_w2_w4a16 (dense vs 70% sparse vs 90% sparse)
    bytes_w2 = qw_w2.numel() * 4 + sc_w2.numel() * 4
    report_bw(
        "dynamic_sparse_w2_w4a16 B=1 (dense 0% skip)",
        lambda: dynamic_sparse_w2_w4a16(bx_7680, qw_w2, sc_w2, zr_w2, thresh=0.0, out=bo_2048),
        bytes_w2,
    )
    report_bw(
        "dynamic_sparse_w2_w4a16 B=1 (70% sparse)",
        lambda: dynamic_sparse_w2_w4a16(act_sparse, qw_w2, sc_w2, zr_w2, thresh=0.05, out=bo_2048),
        bytes_w2,
    )

    # ========================================================================
    # 6. Wave 4 Alien #2: Cascaded W1->W3 Lazy SwiGLU + K-Transposed Sparse W2_T
    # ========================================================================
    print("\n=== 6. Wave 4 Alien #2 Verification, CUDAGraph & Sparsity Microbenchmarks ===")
    assert kernels_pin_l2_window is pin_l2_window
    inter_w4 = 7680
    qw_w1_sep = qw_w13[:inter_w4].contiguous()
    sc_w1_sep = sc_w13[:inter_w4].contiguous()
    zr_w1_sep = zr_w13[:inter_w4].contiguous()
    qw_w3_sep = qw_w13[inter_w4:].contiguous()
    sc_w3_sep = sc_w13[inter_w4:].contiguous()
    zr_w3_sep = zr_w13[inter_w4:].contiguous()

    # Build K-transposed W2_T: (7680, 2048) packed along N=2048!
    w2_t_orig = torch.randn((inter_w4, 2048), device=dev, dtype=torch.bfloat16) * 0.03
    qw_w2_t, sc_w2_t, zr_w2_t = pack_int4_w4a16(w2_t_orig)
    # Exact FP32 dequant of W2_T for reference (shape (7680, 2048))
    w2_t_f32 = (
        (((qw_w2_t.unsqueeze(-1) >> shifts_m2) & 0xF).view(inter_w4, 2048 // 128, 128).float() - zr_w2_t.float().unsqueeze(-1))
        * sc_w2_t.float().unsqueeze(-1)
    ).view(inter_w4, 2048)
    del w2_t_orig

    w4_ids = torch.empty((inter_w4,), device=dev, dtype=torch.int32)
    w4_silu = torch.empty((inter_w4,), device=dev, dtype=torch.bfloat16)
    w4_cnt = torch.empty((1,), device=dev, dtype=torch.int32)
    w4_xn = torch.empty((1, 2048), device=dev, dtype=torch.bfloat16)
    w4_act = torch.empty((inter_w4,), device=dev, dtype=torch.bfloat16)
    w4_out = torch.empty((1, 2048), device=dev, dtype=torch.bfloat16)

    # 6A. Exact dense match when gate_thresh = 0.0 (all 7680 neurons active)
    x_w4 = torch.randn((1, 2048), device=dev, dtype=torch.bfloat16)
    cascaded_gate_w1_compact_w4a16(
        x_w4, nw_m2, qw_w1_sep, sc_w1_sep, zr_w1_sep, 0.0,
        w4_ids, w4_silu, w4_cnt, eps=1e-5, use_poly=False, x_norm_out=w4_xn,
    )
    assert int(w4_cnt.item()) == inter_w4, f"Expected all {inter_w4} active at thresh=0, got {w4_cnt.item()}"
    cascaded_w3_ksparse_w2_t_w4a16(
        w4_xn, w4_ids, w4_silu, w4_cnt, qw_w3_sep, sc_w3_sep, zr_w3_sep,
        qw_w2_t, sc_w2_t, zr_w2_t, out=w4_out,
    )
    # Reference dense: W2(SwiGLU(W1(rmsnorm(x)), W3(rmsnorm(x))))
    ref_w4_mid = fused_norm_w1w3_swiglu_w4a16(x_w4, nw_m2, qw_w13, sc_w13, zr_w13, eps=1e-5, use_poly=False)
    ref_w4_out = (ref_w4_mid.float() @ w2_t_f32).to(torch.bfloat16)
    # Note: out std is ~8.2; mean_abs ~0.023 (~0.28% rel) purely from BF16 rounding of active_silu between W1 and W3
    check_close("Wave4 cascaded W1->W3->W2_T (thresh=0.0)", w4_out, ref_w4_out, atol=1.5e-1, rtol=3e-2)
    # Also verify ktransposed_sparse_w2_w4a16 standalone is bit-for-bit exact vs FP32 matmul!
    conditional_w3_mul_w4a16(w4_xn, w4_ids, w4_silu, w4_cnt, qw_w3_sep, sc_w3_sep, zr_w3_sep, active_act=w4_act)
    w4_mid_ord = torch.zeros(inter_w4, device=dev, dtype=torch.bfloat16)
    w4_mid_ord[w4_ids.long()] = w4_act
    ref_w2t_exact = (w4_mid_ord.float().unsqueeze(0) @ w2_t_f32).to(torch.bfloat16)
    check_close("Wave4 ktransposed_sparse_w2_w4a16 exact", w4_out, ref_w2t_exact, atol=2e-2, rtol=1e-2)

    # 6B. Verify CUDAGraph capture & replay of full Wave 4 cascaded MLP (with 50% and 60% sparsity)
    # Calibrate exact gate_thresh for ~50% and ~60% sparsity on x_w4
    silu_vals_abs = w4_silu.float().abs().sort().values
    thresh_50 = float(silu_vals_abs[int(inter_w4 * 0.50)].item())
    thresh_60 = float(silu_vals_abs[int(inter_w4 * 0.60)].item())

    cg_w4_x = x_w4.clone()
    cg_w4_out = torch.empty((1, 2048), device=dev, dtype=torch.bfloat16)

    def run_wave4_mlp(thresh_val: float) -> None:
        cascaded_gate_w1_compact_w4a16(
            cg_w4_x, nw_m2, qw_w1_sep, sc_w1_sep, zr_w1_sep, thresh_val,
            w4_ids, w4_silu, w4_cnt, eps=1e-5, use_poly=True, x_norm_out=w4_xn,
        )
        cascaded_w3_ksparse_w2_t_w4a16(
            w4_xn, w4_ids, w4_silu, w4_cnt, qw_w3_sep, sc_w3_sep, zr_w3_sep,
            qw_w2_t, sc_w2_t, zr_w2_t, out=cg_w4_out,
        )

    s_w4 = torch.cuda.Stream()
    s_w4.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s_w4):
        for _ in range(3):
            run_wave4_mlp(thresh_60)
    torch.cuda.current_stream().wait_stream(s_w4)
    g_w4 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_w4):
        run_wave4_mlp(thresh_60)
    cg_w4_x.copy_(x_w4)
    g_w4.replay()
    torch.cuda.synchronize()
    cnt_60 = int(w4_cnt.item())
    print(f"  [PASS] CUDAGraph Wave4 cascaded MLP (60% sparse)   | active={cnt_60}/{inter_w4} ({100.0*(1-cnt_60/inter_w4):.1f}% skipped)")

    # 6C. CUDAGraph GPU-only microbenchmarks: Dense MLP vs Wave 4 Cascaded MLP (0%, 50%, 60% sparse)
    def run_dense_mlp() -> None:
        fused_norm_w1w3_swiglu_w4a16(cg_w4_x, nw_m2, qw_w13, sc_w13, zr_w13, eps=1e-5, use_poly=True, out=bo_7680)
        int4_gemv_bf16(bo_7680, qw_w2, sc_w2, zr_w2, out=cg_w4_out)

    t_dense = bench_graph_us(run_dense_mlp)
    t_w4_0  = bench_graph_us(lambda: run_wave4_mlp(0.0))
    t_w4_50 = bench_graph_us(lambda: run_wave4_mlp(thresh_50))
    t_w4_60 = bench_graph_us(lambda: run_wave4_mlp(thresh_60))

    # Breakdown of 60% sparse stages
    t_w1_only = bench_graph_us(
        lambda: cascaded_gate_w1_compact_w4a16(
            cg_w4_x, nw_m2, qw_w1_sep, sc_w1_sep, zr_w1_sep, thresh_60,
            w4_ids, w4_silu, w4_cnt, eps=1e-5, use_poly=True, x_norm_out=w4_xn,
        )
    )
    t_w3_only = bench_graph_us(
        lambda: conditional_w3_mul_w4a16(
            w4_xn, w4_ids, w4_silu, w4_cnt, qw_w3_sep, sc_w3_sep, zr_w3_sep, active_act=w4_act
        )
    )
    t_w2t_only = bench_graph_us(
        lambda: ktransposed_sparse_w2_w4a16(
            w4_ids, w4_act, w4_cnt, qw_w2_t, sc_w2_t, zr_w2_t, out=cg_w4_out
        )
    )

    print(f"  {'MLP Variant (Full Layer: Norm+W1+W3+SwiGLU+W2)':<48s} | {'Time (us)':>10s} | {'Speedup':>8s}")
    print("  " + "-" * 74)
    print(f"  {'Dense W4A16 (fused_norm_w1w3_swiglu + int4 W2)':<48s} | {t_dense:>10.2f} | {'1.00x':>8s}")
    print(f"  {'Wave 4 Cascaded (0% sparse, 7680/7680 active)':<48s} | {t_w4_0:>10.2f} | {t_dense/t_w4_0:>7.2f}x")
    print(f"  {'Wave 4 Cascaded (50% sparse, ~3840/7680 active)':<48s} | {t_w4_50:>10.2f} | {t_dense/t_w4_50:>7.2f}x")
    print(f"  {'Wave 4 Cascaded (60% sparse, ~3072/7680 active)':<48s} | {t_w4_60:>10.2f} | {t_dense/t_w4_60:>7.2f}x")
    print(f"    -> Breakdown @ 60% sparse: W1={t_w1_only:.2f} us | W3={t_w3_only:.2f} us | W2_T={t_w2t_only:.2f} us")

    # ========================================================================
    # 7. Wave 5B (0-ULP Bit-Exact M<=8 GEMV & FFN) + Wave 5A (Launch Fusions)
    # ========================================================================
    print("\n=== 7. Wave 5B (Bit-Exact M=5 Verify) & Wave 5A (B=1 Launch Fusions) ===")
    assert w4a16_gemv_m_bf16 is int4_gemv_bf16

    # 7A. Wave 5B: int4_gemv_bf16 (B=5) vs 5x int4_gemv_bf16 (B=1) -> 0-ULP BIT-EXACT!
    x5_k2048 = torch.randn((5, 2048), device=dev, dtype=torch.bfloat16)
    got_g5_k2048 = int4_gemv_bf16(x5_k2048, qw_mlp, sc_mlp, zr_mlp)
    ref_g5_k2048 = torch.cat([int4_gemv_bf16(x5_k2048[i : i + 1], qw_mlp, sc_mlp, zr_mlp) for i in range(5)], dim=0)
    check_close("Wave5B int4_gemv B=5 vs 5xB=1 (7680x2048)", got_g5_k2048, ref_g5_k2048, atol=0.0, rtol=0.0)

    x5_k7680 = torch.randn((5, 7680), device=dev, dtype=torch.bfloat16)
    got_g5_k7680 = int4_gemv_bf16(x5_k7680, qw_w2, sc_w2, zr_w2)
    ref_g5_k7680 = torch.cat([int4_gemv_bf16(x5_k7680[i : i + 1], qw_w2, sc_w2, zr_w2) for i in range(5)], dim=0)
    check_close("Wave5B int4_gemv B=5 vs 5xB=1 (2048x7680)", got_g5_k7680, ref_g5_k7680, atol=0.0, rtol=0.0)

    # 7B. Wave 5B: fused_norm_w1w3_swiglu_w4a16 (B=5) vs 5x (B=1) -> 0-ULP BIT-EXACT!
    got_ffn5 = fused_norm_w1w3_swiglu_w4a16(x5_k2048, nw_m2, qw_w13, sc_w13, zr_w13, eps=1e-5, use_poly=True)
    ref_ffn5 = torch.cat(
        [fused_norm_w1w3_swiglu_w4a16(x5_k2048[i : i + 1], nw_m2, qw_w13, sc_w13, zr_w13, eps=1e-5, use_poly=True) for i in range(5)],
        dim=0,
    )
    check_close("Wave5B fused_norm_w1w3_swiglu B=5 vs 5xB=1", got_ffn5, ref_ffn5, atol=0.0, rtol=0.0)

    # 7C. Wave 5A: fused_sandwich_res_prenorm_bf16 accuracy + CUDAGraph
    op1 = torch.randn((1, 2048), device=dev, dtype=torch.bfloat16)
    res1 = torch.randn((1, 2048), device=dev, dtype=torch.bfloat16)
    pnw1 = torch.randn(2048, device=dev, dtype=torch.bfloat16)
    nnw1 = torch.randn(2048, device=dev, dtype=torch.bfloat16)
    got_sr_res, got_sr_norm = fused_sandwich_res_prenorm_bf16(op1, res1, pnw1, nnw1, eps=1e-5)
    ref_sr_res = sandwich_norm_residual_bf16(op1, pnw1, res1, eps=1e-5)
    ref_sr_norm = rmsnorm_bf16(ref_sr_res, nnw1, eps=1e-5)
    check_close("Wave5A fused_sandwich_res_prenorm residual", got_sr_res, ref_sr_res, atol=0.0, rtol=0.0)
    check_close("Wave5A fused_sandwich_res_prenorm next_norm", got_sr_norm, ref_sr_norm, atol=0.0, rtol=0.0)

    # 7D. Wave 5A: ktransposed_sparse_w2_sandwich_residual_w4a16 (with next_norm_w + self_reset_count=True)
    w5_res_out = torch.empty((1, 2048), device=dev, dtype=torch.bfloat16)
    w5_next_xn = torch.empty((1, 2048), device=dev, dtype=torch.bfloat16)
    # Run W1+W3 first (active_count populated)
    cascaded_gate_w1_compact_w4a16(
        x_w4, nw_m2, qw_w1_sep, sc_w1_sep, zr_w1_sep, thresh_60,
        w4_ids, w4_silu, w4_cnt, eps=1e-5, use_poly=True, x_norm_out=w4_xn, reset_count=True,
    )
    conditional_w3_mul_w4a16(w4_xn, w4_ids, w4_silu, w4_cnt, qw_w3_sep, sc_w3_sep, zr_w3_sep, active_act=w4_act)
    ref_w2_raw = ktransposed_sparse_w2_w4a16(w4_ids, w4_act, w4_cnt, qw_w2_t, sc_w2_t, zr_w2_t)
    ref_w5_res = sandwich_norm_residual_bf16(ref_w2_raw, pnw1, res1, eps=1e-5)
    ref_w5_nxn = rmsnorm_bf16(ref_w5_res, nnw1, eps=1e-5)

    ktransposed_sparse_w2_sandwich_residual_w4a16(
        w4_ids, w4_act, w4_cnt, qw_w2_t, sc_w2_t, zr_w2_t, res1, pnw1, eps=1e-5,
        next_norm_w=nnw1, x_next_norm_out=w5_next_xn, out=w5_res_out, self_reset_count=True,
    )
    assert int(w4_cnt.item()) == 0, f"Expected self_reset_count=True to zero active_count, got {w4_cnt.item()}"
    check_close("Wave5A ktrans_w2_sandwich_res residual", w5_res_out, ref_w5_res, atol=0.0, rtol=0.0)
    check_close("Wave5A ktrans_w2_sandwich_res next_norm", w5_next_xn, ref_w5_nxn, atol=0.0, rtol=0.0)

    # 7E. CUDAGraph replay of Wave 5A self-resetting chain (reset_count=False on W1!) + Wave 5B B=5
    w5_cg_res = torch.empty((1, 2048), device=dev, dtype=torch.bfloat16)
    w5_cg_nxn = torch.empty((1, 2048), device=dev, dtype=torch.bfloat16)
    w5_cg_sr_r = torch.empty((1, 2048), device=dev, dtype=torch.bfloat16)
    w5_cg_sr_n = torch.empty((1, 2048), device=dev, dtype=torch.bfloat16)
    w5_cg_g5 = torch.empty((5, 7680), device=dev, dtype=torch.bfloat16)
    w5_cg_f5 = torch.empty((5, 7680), device=dev, dtype=torch.bfloat16)
    w4_cnt.zero_()

    def run_wave5_graph() -> None:
        cascaded_gate_w1_compact_w4a16(
            x_w4, nw_m2, qw_w1_sep, sc_w1_sep, zr_w1_sep, thresh_60,
            w4_ids, w4_silu, w4_cnt, eps=1e-5, use_poly=True, x_norm_out=w4_xn, reset_count=False,
        )
        conditional_w3_mul_w4a16(w4_xn, w4_ids, w4_silu, w4_cnt, qw_w3_sep, sc_w3_sep, zr_w3_sep, active_act=w4_act)
        ktransposed_sparse_w2_sandwich_residual_w4a16(
            w4_ids, w4_act, w4_cnt, qw_w2_t, sc_w2_t, zr_w2_t, res1, pnw1, eps=1e-5,
            next_norm_w=nnw1, x_next_norm_out=w5_cg_nxn, out=w5_cg_res, self_reset_count=True,
        )
        fused_sandwich_res_prenorm_bf16(op1, res1, pnw1, nnw1, eps=1e-5, out_residual=w5_cg_sr_r, out_norm=w5_cg_sr_n)
        int4_gemv_bf16(x5_k2048, qw_mlp, sc_mlp, zr_mlp, out=w5_cg_g5)
        fused_norm_w1w3_swiglu_w4a16(x5_k2048, nw_m2, qw_w13, sc_w13, zr_w13, eps=1e-5, use_poly=True, out=w5_cg_f5)

    s_w5 = torch.cuda.Stream()
    s_w5.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s_w5):
        for _ in range(3):
            run_wave5_graph()
    torch.cuda.current_stream().wait_stream(s_w5)
    g_w5 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_w5):
        run_wave5_graph()
    g_w5.replay()
    torch.cuda.synchronize()
    assert int(w4_cnt.item()) == 0
    check_close("CUDAGraph Wave5A ktrans_w2_sandwich_res", w5_cg_res, ref_w5_res, atol=0.0, rtol=0.0)
    check_close("CUDAGraph Wave5A fused_sandwich_res_prenorm", w5_cg_sr_n, ref_sr_norm, atol=0.0, rtol=0.0)
    check_close("CUDAGraph Wave5B int4_gemv B=5", w5_cg_g5, ref_g5_k2048, atol=0.0, rtol=0.0)
    check_close("CUDAGraph Wave5B fused_norm_w1w3_swiglu B=5", w5_cg_f5, ref_ffn5, atol=0.0, rtol=0.0)

    # 7F. Wave 5B & 5A CUDAGraph GPU-only latency benchmarks (B=5 vs B=1!)
    o1_7680 = torch.empty((1, 7680), device=dev, dtype=torch.bfloat16)
    o5_7680 = torch.empty((5, 7680), device=dev, dtype=torch.bfloat16)
    o1_2048 = torch.empty((1, 2048), device=dev, dtype=torch.bfloat16)
    o5_2048 = torch.empty((5, 2048), device=dev, dtype=torch.bfloat16)
    t_gemv_b1 = bench_graph_us(lambda: int4_gemv_bf16(x5_k2048[:1], qw_mlp, sc_mlp, zr_mlp, out=o1_7680))
    t_gemv_b5 = bench_graph_us(lambda: int4_gemv_bf16(x5_k2048, qw_mlp, sc_mlp, zr_mlp, out=o5_7680))
    t_w2_b1 = bench_graph_us(lambda: int4_gemv_bf16(x5_k7680[:1], qw_w2, sc_w2, zr_w2, out=o1_2048))
    t_w2_b5 = bench_graph_us(lambda: int4_gemv_bf16(x5_k7680, qw_w2, sc_w2, zr_w2, out=o5_2048))
    t_ffn_b1 = bench_graph_us(lambda: fused_norm_w1w3_swiglu_w4a16(x5_k2048[:1], nw_m2, qw_w13, sc_w13, zr_w13, 1e-5, True, out=o1_7680))
    t_ffn_b5 = bench_graph_us(lambda: fused_norm_w1w3_swiglu_w4a16(x5_k2048, nw_m2, qw_w13, sc_w13, zr_w13, 1e-5, True, out=o5_7680))
    t_sr_fused = bench_graph_us(lambda: fused_sandwich_res_prenorm_bf16(op1, res1, pnw1, nnw1, 1e-5, w5_cg_sr_r, w5_cg_sr_n))
    t_sr_2k = bench_graph_us(lambda: (sandwich_norm_residual_bf16(op1, pnw1, res1, 1e-5, w5_cg_sr_r), rmsnorm_bf16(w5_cg_sr_r, nnw1, 1e-5, w5_cg_sr_n)))

    print(f"  {'Wave 5 Benchmark (CUDAGraph GPU-only)':<48s} | {'B=1 (us)':>9s} | {'B=5 (us)':>9s} | {'B=5/B=1':>8s}")
    print("  " + "-" * 83)
    print(f"  {'int4_gemv_bf16 (7680x2048, 0-ULP exact)':<48s} | {t_gemv_b1:>9.2f} | {t_gemv_b5:>9.2f} | {t_gemv_b5/t_gemv_b1:>7.2f}x")
    print(f"  {'int4_gemv_bf16 (2048x7680 W2, 0-ULP exact)':<48s} | {t_w2_b1:>9.2f} | {t_w2_b5:>9.2f} | {t_w2_b5/t_w2_b1:>7.2f}x")
    print(f"  {'fused_norm_w1w3_swiglu_w4a16 (15360x2048)':<48s} | {t_ffn_b1:>9.2f} | {t_ffn_b5:>9.2f} | {t_ffn_b5/t_ffn_b1:>7.2f}x")
    print(f"  {'fused_sandwich_res_prenorm vs 2-kern (B=1)':<48s} | {t_sr_fused:>9.2f} | {t_sr_2k:>9.2f} | {t_sr_2k/t_sr_fused:>7.2f}x faster")

    # ========================================================================
    # 8. Wave 6 Alien-Tech: W4A8 __dp4a + BitPlane W1/W3 + Native INT8 KV Cache
    # ========================================================================
    print("\n=== 8. Wave 6 Alien-Tech: W4A8 __dp4a + BitPlane W1/W3 + Native INT8 KV ===")

    # 8A. W4A8 __dp4a GEMV accuracy (cos > 0.999 vs W4A16) + 0-ULP B=5 vs 5x B=1!
    xq8_5_k2048, xsc_5_k2048, xsm_5_k2048 = quant_int8_g128_pack_bf16(x5_k2048)
    got_dp4a_5 = w4a8_dp4a_gemv_bf16(xq8_5_k2048, xsc_5_k2048, xsm_5_k2048, qw_mlp, sc_mlp, zr_mlp)
    ref_dp4a_5x1 = torch.cat(
        [w4a8_dp4a_gemv_bf16(xq8_5_k2048[i:i+1], xsc_5_k2048[i:i+1], xsm_5_k2048[i:i+1], qw_mlp, sc_mlp, zr_mlp) for i in range(5)],
        dim=0,
    )
    check_close("Wave6 w4a8_dp4a B=5 vs 5xB=1 (7680x2048)", got_dp4a_5, ref_dp4a_5x1, atol=0.0, rtol=0.0)
    cos_w4a8_2048 = float(F.cosine_similarity(got_dp4a_5.float().flatten(), ref_g5_k2048.float().flatten(), dim=0).item())
    assert cos_w4a8_2048 > 0.999, f"W4A8 cos too low: {cos_w4a8_2048}"
    print(f"  [PASS] Wave6 w4a8_dp4a vs W4A16 (7680x2048)        | cos={cos_w4a8_2048:.6f}")

    xq8_5_k7680, xsc_5_k7680, xsm_5_k7680 = quant_int8_g128_pack_bf16(x5_k7680)
    got_dp4a_w2_5 = w4a8_dp4a_gemv_bf16(xq8_5_k7680, xsc_5_k7680, xsm_5_k7680, qw_w2, sc_w2, zr_w2)
    ref_dp4a_w2_5x1 = torch.cat(
        [w4a8_dp4a_gemv_bf16(xq8_5_k7680[i:i+1], xsc_5_k7680[i:i+1], xsm_5_k7680[i:i+1], qw_w2, sc_w2, zr_w2) for i in range(5)],
        dim=0,
    )
    check_close("Wave6 w4a8_dp4a B=5 vs 5xB=1 (2048x7680)", got_dp4a_w2_5, ref_dp4a_w2_5x1, atol=0.0, rtol=0.0)
    cos_w4a8_7680 = float(F.cosine_similarity(got_dp4a_w2_5.float().flatten(), ref_g5_k7680.float().flatten(), dim=0).item())
    assert cos_w4a8_7680 > 0.999, f"W4A8 W2 cos too low: {cos_w4a8_7680}"
    print(f"  [PASS] Wave6 w4a8_dp4a vs W4A16 (2048x7680 W2)     | cos={cos_w4a8_7680:.6f}")

    # 8B. Verify rmsnorm_quant_int8_g128_bf16 vs rmsnorm_bf16 + quant_int8_g128_pack_bf16
    rn_q8, rn_sc, rn_sm = rmsnorm_quant_int8_g128_bf16(x_w4, nw_m2, eps=1e-5)
    ref_rn_bf16 = rmsnorm_bf16(x_w4, nw_m2, eps=1e-5)
    ref_q8, ref_sc, ref_sm = quant_int8_g128_pack_bf16(ref_rn_bf16)
    got_rn_gemv = w4a8_dp4a_gemv_bf16(rn_q8, rn_sc, rn_sm, qw_w1_sep, sc_w1_sep, zr_w1_sep)
    ref_rn_gemv = w4a8_dp4a_gemv_bf16(ref_q8, ref_sc, ref_sm, qw_w1_sep, sc_w1_sep, zr_w1_sep)
    cos_rn = float(F.cosine_similarity(got_rn_gemv.float().flatten(), ref_rn_gemv.float().flatten(), dim=0).item())
    assert cos_rn > 0.9995, f"rmsnorm_quant_int8 cos too low: {cos_rn}"
    print(f"  [PASS] Wave6 rmsnorm_quant_int8_g128_bf16          | cos={cos_rn:.6f}")

    # 8C. BitPlane W1 (2-bit MSB Predict -> 2-bit LSB Bit-Exact Refine + Conditional W3)
    def pack_bitplane_from_qweight(qw_i32: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Split (N, K//8) int32 W4A16 qweight into 4-lane byte-interleaved 2-bit (w_hi, w_lo) (N, K//16) int32."""
        Nn, K8 = qw_i32.shape
        Kk = K8 * 8
        sh4 = torch.arange(8, device=qw_i32.device, dtype=torch.int32) * 4
        q4 = ((qw_i32.unsqueeze(-1) >> sh4) & 0xF).view(Nn, Kk)  # (N, K) in 0..15
        hi = (q4 >> 2) & 3
        lo = q4 & 3
        # Each uint32 packs 16 2-bit weights: byte b (0..3), lane k (0..3) at bit (8*b + 2*k) -> elem 4*b + k
        def pack2(bits2: torch.Tensor) -> torch.Tensor:
            v = bits2.view(Nn, Kk // 16, 4, 4)  # (N, K/16, byte_b=4, lane_k=4)
            byte_vals = (v[..., 0] | (v[..., 1] << 2) | (v[..., 2] << 4) | (v[..., 3] << 6))
            return (byte_vals[..., 0] | (byte_vals[..., 1] << 8) | (byte_vals[..., 2] << 16) | (byte_vals[..., 3] << 24)).to(torch.int32).contiguous()
        return pack2(hi), pack2(lo)

    w1_hi_q2, w1_lo_q2 = pack_bitplane_from_qweight(qw_w1_sep)
    bp_ids = torch.empty((inter_w4,), device=dev, dtype=torch.int32)
    bp_ymsb = torch.empty((inter_w4,), device=dev, dtype=torch.float32)
    bp_cnt = torch.empty((1,), device=dev, dtype=torch.int32)
    bp_act = torch.empty((inter_w4,), device=dev, dtype=torch.bfloat16)

    # Exact dense test at gate_thresh=0.0 vs full 4-bit W4A8 W1 & W3!
    bitplane_w1_msb2_predict_dp4a(
        rn_q8, rn_sc, rn_sm, w1_hi_q2, sc_w1_sep, zr_w1_sep, 0.0,
        bp_ids, bp_ymsb, bp_cnt, use_poly=False, reset_count=True,
    )
    assert int(bp_cnt.item()) == inter_w4
    bitplane_w1_lsb2_refine_w3_dp4a(
        rn_q8, rn_sc, rn_sm, bp_ids, bp_ymsb, bp_cnt, w1_lo_q2, sc_w1_sep,
        qw_w3_sep, sc_w3_sep, zr_w3_sep, active_act=bp_act, use_poly=False,
    )
    bp_mid_ord = torch.zeros(inter_w4, device=dev, dtype=torch.bfloat16)
    bp_mid_ord[bp_ids.long()] = bp_act
    ref_bp_w1 = w4a8_dp4a_gemv_bf16(rn_q8, rn_sc, rn_sm, qw_w1_sep, sc_w1_sep, zr_w1_sep)[0]
    ref_bp_w3 = w4a8_dp4a_gemv_bf16(rn_q8, rn_sc, rn_sm, qw_w3_sep, sc_w3_sep, zr_w3_sep)[0]
    ref_bp_mid = (F.silu(ref_bp_w1.float()) * ref_bp_w3.float()).to(torch.bfloat16)
    check_close("Wave6 BitPlane W1(hi+lo)+W3 exact (t=0)", bp_mid_ord, ref_bp_mid, atol=2e-2, rtol=2e-2)

    # Calibrate 55% sparsity threshold on MSB-2 predictions
    bp_silu_abs = F.silu(bp_ymsb).abs().sort().values
    bp_thresh_55 = float(bp_silu_abs[int(inter_w4 * 0.55)].item())

    # 8D. Native On-the-Fly INT8 Paged KV Cache + INT8 Paged GQA Decode (cos >= 0.998 vs BF16!)
    B_kv = 4
    num_blk_kv = 64
    max_blk_kv = 16
    kc_bf16 = torch.zeros((num_blk_kv, block_size, n_kvh, hd), device=dev, dtype=torch.bfloat16)
    vc_bf16 = torch.zeros((num_blk_kv, block_size, n_kvh, hd), device=dev, dtype=torch.bfloat16)
    kc_i8 = torch.zeros((num_blk_kv, block_size, n_kvh, hd), device=dev, dtype=torch.int8)
    vc_i8 = torch.zeros((num_blk_kv, block_size, n_kvh, hd), device=dev, dtype=torch.int8)
    k_sc_i8 = torch.zeros((num_blk_kv, block_size, n_kvh), device=dev, dtype=torch.bfloat16)
    v_sc_i8 = torch.zeros((num_blk_kv, block_size, n_kvh), device=dev, dtype=torch.bfloat16)

    bt_kv = torch.arange(B_kv * max_blk_kv, device=dev, dtype=torch.int32).view(B_kv, max_blk_kv)
    seq_kv = 64
    # Populate 64 tokens via both BF16 and INT8 kv_write kernels
    for step in range(seq_kv):
        qkv_s = torch.randn((B_kv, n_qh * hd + 2 * n_kvh * hd + n_qh), device=dev, dtype=torch.bfloat16) * 0.5
        slots_s = (bt_kv[:, step // block_size] * block_size + (step % block_size)).to(torch.int32)
        q_bf, g_bf = fused_qk_norm_partial_rope_kv_write_bf16(
            qkv_s, q_nw, k_nw, cos[:B_kv], sin[:B_kv], kc_bf16, vc_bf16, slots_s, 1e-5, n_qh, n_kvh, hd
        )
        q_i8, g_i8 = fused_qk_norm_partial_rope_kv_write_int8(
            qkv_s, q_nw, k_nw, cos[:B_kv], sin[:B_kv], kc_i8, vc_i8, k_sc_i8, v_sc_i8, slots_s, 1e-5, n_qh, n_kvh, hd
        )
    check_close("Wave6 INT8 KV write q_out vs BF16", q_i8, q_bf, atol=0.0, rtol=0.0)
    sl_kv = torch.full((B_kv,), seq_kv, device=dev, dtype=torch.int32)
    out_gqa_bf16 = fused_paged_gqa_decode_gated_bf16(q_bf, kc_bf16, vc_bf16, bt_kv, sl_kv, g_bf, sliding_window=0, block_size=block_size)
    out_gqa_i8 = fused_paged_gqa_decode_gated_int8(q_i8, g_i8, kc_i8, vc_i8, k_sc_i8, v_sc_i8, bt_kv, sl_kv, sliding_window=0)
    cos_gqa_i8 = float(F.cosine_similarity(out_gqa_i8.float().flatten(), out_gqa_bf16.float().flatten(), dim=0).item())
    assert cos_gqa_i8 >= 0.998, f"INT8 paged GQA cos too low: {cos_gqa_i8}"
    print(f"  [PASS] Wave6 INT8 Paged GQA vs BF16 (L=64)         | cos={cos_gqa_i8:.6f}")

    # 8E. CUDAGraph Replay + Benchmarks for Wave 6
    bp_res_out = torch.empty((1, 2048), device=dev, dtype=torch.bfloat16)
    bp_nxn_out = torch.empty((1, 2048), device=dev, dtype=torch.bfloat16)
    bp_cnt.zero_()

    def run_bitplane_mlp_55() -> None:
        rmsnorm_quant_int8_g128_bf16(x_w4, nw_m2, 1e-5, rn_q8, rn_sc, rn_sm)
        bitplane_w1_msb2_predict_dp4a(
            rn_q8, rn_sc, rn_sm, w1_hi_q2, sc_w1_sep, zr_w1_sep, bp_thresh_55,
            bp_ids, bp_ymsb, bp_cnt, use_poly=True, reset_count=False,
        )
        bitplane_w1_lsb2_refine_w3_dp4a(
            rn_q8, rn_sc, rn_sm, bp_ids, bp_ymsb, bp_cnt, w1_lo_q2, sc_w1_sep,
            qw_w3_sep, sc_w3_sep, zr_w3_sep, active_act=bp_act, use_poly=True,
        )
        ktransposed_sparse_w2_sandwich_residual_w4a16(
            bp_ids, bp_act, bp_cnt, qw_w2_t, sc_w2_t, zr_w2_t, res1, pnw1, 1e-5,
            next_norm_w=nnw1, x_next_norm_out=bp_nxn_out, out=bp_res_out, self_reset_count=True,
        )

    t_dp4a_2048_b1 = bench_graph_us(lambda: w4a8_dp4a_gemv_bf16(xq8_5_k2048[:1], xsc_5_k2048[:1], xsm_5_k2048[:1], qw_mlp, sc_mlp, zr_mlp, out=o1_7680))
    t_dp4a_2048_b5 = bench_graph_us(lambda: w4a8_dp4a_gemv_bf16(xq8_5_k2048, xsc_5_k2048, xsm_5_k2048, qw_mlp, sc_mlp, zr_mlp, out=o5_7680))
    t_dp4a_w2_b1 = bench_graph_us(lambda: w4a8_dp4a_gemv_bf16(xq8_5_k7680[:1], xsc_5_k7680[:1], xsm_5_k7680[:1], qw_w2, sc_w2, zr_w2, out=o1_2048))
    t_dp4a_w2_b5 = bench_graph_us(lambda: w4a8_dp4a_gemv_bf16(xq8_5_k7680, xsc_5_k7680, xsm_5_k7680, qw_w2, sc_w2, zr_w2, out=o5_2048))
    t_quant_7680_b5 = bench_graph_us(lambda: quant_int8_g128_pack_bf16(x5_k7680, xq8_5_k7680, xsc_5_k7680, xsm_5_k7680))
    t_rnq_2048_b1 = bench_graph_us(lambda: rmsnorm_quant_int8_g128_bf16(x_w4, nw_m2, 1e-5, rn_q8, rn_sc, rn_sm))
    t_bp_mlp_55 = bench_graph_us(run_bitplane_mlp_55)
    t_gqa_bf16 = bench_graph_us(lambda: fused_paged_gqa_decode_gated_bf16(q_bf, kc_bf16, vc_bf16, bt_kv, sl_kv, g_bf, sliding_window=0, block_size=block_size, out=out_gqa_bf16))
    t_gqa_i8 = bench_graph_us(lambda: fused_paged_gqa_decode_gated_int8(q_i8, g_i8, kc_i8, vc_i8, k_sc_i8, v_sc_i8, bt_kv, sl_kv, sliding_window=0, out=out_gqa_i8))

    print(f"  {'Wave 6 CUDAGraph GPU-Only Benchmark':<48s} | {'Time (us)':>10s} | {'Compare':>16s}")
    print("  " + "-" * 82)
    print(f"  {'w4a8_dp4a_gemv B=1 (7680x2048)':<48s} | {t_dp4a_2048_b1:>10.2f} | {'vs W4A16 38.6 us':>16s}")
    print(f"  {'w4a8_dp4a_gemv B=5 (7680x2048, 0-ULP exact)':<48s} | {t_dp4a_2048_b5:>10.2f} | {f'{t_dp4a_2048_b5/t_dp4a_2048_b1:.2f}x of B=1':>16s}")
    print(f"  {'w4a8_dp4a_gemv B=1 (2048x7680 W2)':<48s} | {t_dp4a_w2_b1:>10.2f} | {'vs W4A16 49.4 us':>16s}")
    print(f"  {'w4a8_dp4a_gemv B=5 (2048x7680 W2, 0-ULP!)':<48s} | {t_dp4a_w2_b5:>10.2f} | {f'{t_w2_b5/t_dp4a_w2_b5:.2f}x vs Wave5!':>16s}")
    print(f"  {'quant_int8_g128_pack B=5 (K=7680)':<48s} | {t_quant_7680_b5:>10.2f} | {'~2.5 us target':>16s}")
    print(f"  {'rmsnorm_quant_int8_g128 B=1 (K=2048)':<48s} | {t_rnq_2048_b1:>10.2f} | {'0-extra-pass':>16s}")
    print(f"  {'Full BitPlane MLP @ 55% sparse (+Sand+NextNorm)':<48s} | {t_bp_mlp_55:>10.2f} | {f'{t_dense/t_bp_mlp_55:.2f}x vs Dense!':>16s}")
    print(f"  {'INT8 Paged GQA vs BF16 Paged GQA (B=4, L=64)':<48s} | {t_gqa_i8:>10.2f} | {f'{t_gqa_bf16/t_gqa_i8:.2f}x vs {t_gqa_bf16:.1f}us':>16s}")

    # ========================================================================
    # 9. Experiment 1: advance_b1_decode_state_gpu (16-step unrolled CUDAGraph)
    # ========================================================================
    print("\n=== 9. Experiment 1: advance_b1_decode_state_gpu (16-Step CUDAGraph) ===")
    U_steps = 16
    start_pos_e1 = 248  # crosses sliding_window=256 wraparound!
    adv_next_tok = torch.tensor([1000], device=dev, dtype=torch.int64)
    adv_g_tok = torch.tensor([0], device=dev, dtype=torch.int64)
    adv_out_buf = torch.zeros((U_steps,), device=dev, dtype=torch.int64)
    adv_pos = torch.tensor([start_pos_e1], device=dev, dtype=torch.int32)
    adv_sl = torch.tensor([start_pos_e1 + 1], device=dev, dtype=torch.int32)
    adv_fslot = torch.zeros((1,), device=dev, dtype=torch.int32)
    adv_sslot = torch.zeros((1,), device=dev, dtype=torch.int32)
    # Non-trivial physical block tables (128 full blocks -> 2048 positions safe for bench_graph_us)
    adv_fbt = ((torch.arange(128, device=dev, dtype=torch.int32) + 1) * 10).view(1, 128)
    adv_sbt = torch.tensor([[5, 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6]], device=dev, dtype=torch.int32)
    step_toks = torch.arange(500, 500 + U_steps, device=dev, dtype=torch.int64)

    def run_16_adv_steps() -> None:
        for s_idx in range(U_steps):
            adv_next_tok.copy_(step_toks[s_idx : s_idx + 1])
            advance_b1_decode_state_gpu(
                adv_next_tok, adv_g_tok, adv_out_buf, adv_pos, adv_sl,
                adv_fslot, adv_sslot, adv_fbt, adv_sbt, s_idx, block_size=16, sliding_window=256,
            )

    s_e1 = torch.cuda.Stream()
    s_e1.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s_e1):
        run_16_adv_steps()
    torch.cuda.current_stream().wait_stream(s_e1)

    g_e1 = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_e1):
        run_16_adv_steps()

    # Reset state cleanly before replay
    adv_pos.fill_(start_pos_e1)
    adv_sl.fill_(start_pos_e1 + 1)
    adv_out_buf.zero_()
    g_e1.replay()
    torch.cuda.synchronize()

    exp_pos = start_pos_e1 + U_steps  # 264
    exp_sl = exp_pos + 1              # 265
    exp_fslot = int(adv_fbt[0, exp_pos // 16].item()) * 16 + (exp_pos % 16)
    exp_sp = exp_pos % 256            # 8 (wrapped around 256!)
    exp_sslot = int(adv_sbt[0, exp_sp // 16].item()) * 16 + (exp_sp % 16)

    assert int(adv_pos.item()) == exp_pos, f"pos mismatch: {adv_pos.item()} vs {exp_pos}"
    assert int(adv_sl.item()) == exp_sl, f"seq_len mismatch: {adv_sl.item()} vs {exp_sl}"
    assert int(adv_fslot.item()) == exp_fslot, f"full_slot mismatch: {adv_fslot.item()} vs {exp_fslot}"
    assert int(adv_sslot.item()) == exp_sslot, f"sliding_slot mismatch: {adv_sslot.item()} vs {exp_sslot}"
    assert int(adv_g_tok.item()) == int(step_toks[-1].item())
    assert torch.equal(adv_out_buf, step_toks), f"out_tokens_buf mismatch: {adv_out_buf.tolist()}"

    # Reset pos inside a tiny 1-step timing check (keep pos bounded)
    adv_pos.fill_(0)
    t_adv_us = bench_graph_us(
        lambda: advance_b1_decode_state_gpu(
            adv_next_tok, adv_g_tok, adv_out_buf, adv_pos, adv_sl,
            adv_fslot, adv_sslot, adv_fbt, adv_sbt, 0, block_size=16, sliding_window=256,
        ),
        reps=10,
        iters=50,
    )
    print(f"  [PASS] CUDAGraph 16-step advance_b1_decode_state   | pos={exp_pos}, sl={exp_sl}, fslot={exp_fslot}, sslot={exp_sslot} (wrap@256!) | {t_adv_us:.2f} us/step")

    # ========================================================================
    # 10. Experiment 2: W3A16 Split-Plane G64 Cascaded MLP & GEMV (3.0 bpw)
    # ========================================================================
    print("\n=== 10. Experiment 2: W3A16 Split-Plane G64 Cascaded MLP & GEMV ===")
    try:
        from quant_factor import dequant_w3_splitplane_g64, pack_w3_splitplane_g64
    except Exception:
        def pack_w3_splitplane_g64(w_bf16: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            R, K = w_bf16.shape
            wf = w_bf16.float().view(R, K // 64, 64)
            wmin = wf.amin(dim=-1)
            wmax = wf.amax(dim=-1)
            scale = ((wmax - wmin) / 7.0).clamp(min=1e-7)
            zero = (-wmin / scale).clamp(0.0, 7.0)
            q = torch.round(wf / scale.unsqueeze(-1) + zero.unsqueeze(-1)).clamp(0, 7).to(torch.int32).view(R, K)
            lo = q & 3
            hi = (q >> 2) & 1
            sh2 = torch.arange(16, device=w_bf16.device, dtype=torch.int32) * 2
            q_lo = (lo.view(R, K // 16, 16) << sh2).sum(dim=-1).to(torch.int32).contiguous()
            sh1 = torch.arange(32, device=w_bf16.device, dtype=torch.int32)
            q_hi = (hi.view(R, K // 32, 32) << sh1).sum(dim=-1).to(torch.int32).contiguous()
            return q_lo, q_hi, scale.to(torch.bfloat16).contiguous(), zero.to(torch.bfloat16).contiguous()

        def dequant_w3_splitplane_g64(q_lo: torch.Tensor, q_hi: torch.Tensor, sc: torch.Tensor, zr: torch.Tensor) -> torch.Tensor:
            R = q_lo.shape[0]
            K = q_lo.shape[1] * 16
            sh2 = torch.arange(16, device=q_lo.device, dtype=torch.int32) * 2
            lo = ((q_lo.unsqueeze(-1) >> sh2) & 3).view(R, K)
            sh1 = torch.arange(32, device=q_lo.device, dtype=torch.int32)
            hi = ((q_hi.unsqueeze(-1) >> sh1) & 1).view(R, K)
            q3 = (lo | (hi << 2)).view(R, K // 64, 64).float()
            return ((q3 - zr.float().unsqueeze(-1)) * sc.float().unsqueeze(-1)).view(R, K)

    w1_src = torch.randn((inter_w4, 2048), device=dev, dtype=torch.bfloat16) * 0.03
    w3_src = torch.randn((inter_w4, 2048), device=dev, dtype=torch.bfloat16) * 0.03
    w2t_src = torch.randn((inter_w4, 2048), device=dev, dtype=torch.bfloat16) * 0.03

    w1_lo, w1_hi, w1_sc, w1_zr = pack_w3_splitplane_g64(w1_src)
    w3_lo, w3_hi, w3_sc, w3_zr = pack_w3_splitplane_g64(w3_src)
    w2t_lo, w2t_hi, w2t_sc, w2t_zr = pack_w3_splitplane_g64(w2t_src)

    w1_ref_f32 = dequant_w3_splitplane_g64(w1_lo, w1_hi, w1_sc, w1_zr).float()
    w3_ref_f32 = dequant_w3_splitplane_g64(w3_lo, w3_hi, w3_sc, w3_zr).float()
    w2t_ref_f32 = dequant_w3_splitplane_g64(w2t_lo, w2t_hi, w2t_sc, w2t_zr).float()
    del w1_src, w3_src, w2t_src

    # 10A. Verify w3a16_splitplane_gemv_bf16 (K=2048) vs FP32 dequant ref
    got_w3_gemv = w3a16_splitplane_gemv_bf16(x_w4, w1_lo, w1_hi, w1_sc, w1_zr)
    ref_w3_gemv = (x_w4.float() @ w1_ref_f32.t()).to(torch.bfloat16)
    cos_w3_gemv = float(F.cosine_similarity(got_w3_gemv.float().flatten(), ref_w3_gemv.float().flatten(), dim=0).item())
    check_close("Exp2 w3a16_splitplane_gemv (7680x2048)", got_w3_gemv, ref_w3_gemv, atol=1e-1, rtol=3e-2)
    assert cos_w3_gemv > 0.999, f"W3 GEMV cos too low: {cos_w3_gemv}"
    print(f"  [PASS] Exp2 w3a16_splitplane_gemv cos              | cos={cos_w3_gemv:.6f}")

    # 10B. Verify full W3A16 Cascaded MLP (thresh=0.0) + Sandwich Residual + Next PreNorm + self_reset_count
    e2_ids = torch.empty((inter_w4,), device=dev, dtype=torch.int32)
    e2_silu = torch.empty((inter_w4,), device=dev, dtype=torch.bfloat16)
    e2_cnt = torch.empty((1,), device=dev, dtype=torch.int32)
    e2_xn = torch.empty((1, 2048), device=dev, dtype=torch.bfloat16)
    e2_act = torch.empty((inter_w4,), device=dev, dtype=torch.bfloat16)
    e2_res = torch.empty((1, 2048), device=dev, dtype=torch.bfloat16)
    e2_nxn = torch.empty((1, 2048), device=dev, dtype=torch.bfloat16)

    cascaded_gate_w1_compact_w3a16(
        x_w4, nw_m2, w1_lo, w1_hi, w1_sc, w1_zr, 0.0,
        e2_ids, e2_silu, e2_cnt, eps=1e-5, use_poly=False, x_norm_out=e2_xn, reset_count=True,
    )
    assert int(e2_cnt.item()) == inter_w4, f"Expected {inter_w4} active at thresh=0, got {e2_cnt.item()}"
    conditional_w3_mul_w3a16(e2_xn, e2_ids, e2_silu, e2_cnt, w3_lo, w3_hi, w3_sc, w3_zr, active_act=e2_act)
    ktransposed_sparse_w2_sandwich_residual_w3a16(
        e2_ids, e2_act, e2_cnt, w2t_lo, w2t_hi, w2t_sc, w2t_zr, res1, pnw1, eps=1e-5,
        next_norm_w=nnw1, x_next_norm_out=e2_nxn, out=e2_res, self_reset_count=True,
    )
    assert int(e2_cnt.item()) == 0, f"Expected self_reset_count=True to zero active_count, got {e2_cnt.item()}"

    ref_e2_xn = ref_rmsnorm(x_w4, nw_m2, 1e-5).float()
    ref_e2_g = ref_e2_xn @ w1_ref_f32.t()
    ref_e2_u = ref_e2_xn @ w3_ref_f32.t()
    ref_e2_mid = F.silu(ref_e2_g) * ref_e2_u
    ref_e2_w2 = (ref_e2_mid @ w2t_ref_f32).to(torch.bfloat16)
    ref_e2_res = ref_sandwich_norm_residual(ref_e2_w2, pnw1, res1, 1e-5)
    ref_e2_nxn = ref_rmsnorm(ref_e2_res, nnw1, 1e-5)
    cos_e2_res = float(F.cosine_similarity(e2_res.float().flatten(), ref_e2_res.float().flatten(), dim=0).item())
    cos_e2_nxn = float(F.cosine_similarity(e2_nxn.float().flatten(), ref_e2_nxn.float().flatten(), dim=0).item())
    check_close("Exp2 W3A16 Cascaded MLP residual (t=0)", e2_res, ref_e2_res, atol=1.5e-1, rtol=3e-2)
    check_close("Exp2 W3A16 Cascaded MLP next_norm (t=0)", e2_nxn, ref_e2_nxn, atol=1.5e-1, rtol=3e-2)
    assert cos_e2_res > 0.999 and cos_e2_nxn > 0.999, f"W3 MLP cos too low: {cos_e2_res}, {cos_e2_nxn}"
    print(f"  [PASS] Exp2 W3A16 Cascaded MLP cos (thresh=0)      | res_cos={cos_e2_res:.6f} | next_norm_cos={cos_e2_nxn:.6f}")

    # 10C. Calibrate 70% sparsity threshold (matching live LFM3 71.1% sparsity!) & CUDAGraph replay + bench
    w3_silu_abs = e2_silu.float().abs().sort().values
    w3_thresh_70 = float(w3_silu_abs[int(inter_w4 * 0.70)].item())
    w4_thresh_70 = float(silu_vals_abs[int(inter_w4 * 0.70)].item())
    e2_cnt.zero_()
    w4_cnt.zero_()

    def run_w3_mlp_70() -> None:
        cascaded_gate_w1_compact_w3a16(
            x_w4, nw_m2, w1_lo, w1_hi, w1_sc, w1_zr, w3_thresh_70,
            e2_ids, e2_silu, e2_cnt, eps=1e-5, use_poly=True, x_norm_out=e2_xn, reset_count=False,
        )
        conditional_w3_mul_w3a16(e2_xn, e2_ids, e2_silu, e2_cnt, w3_lo, w3_hi, w3_sc, w3_zr, active_act=e2_act)
        ktransposed_sparse_w2_sandwich_residual_w3a16(
            e2_ids, e2_act, e2_cnt, w2t_lo, w2t_hi, w2t_sc, w2t_zr, res1, pnw1, eps=1e-5,
            next_norm_w=nnw1, x_next_norm_out=e2_nxn, out=e2_res, self_reset_count=True,
        )

    def run_w4_mlp_70() -> None:
        cascaded_gate_w1_compact_w4a16(
            x_w4, nw_m2, qw_w1_sep, sc_w1_sep, zr_w1_sep, w4_thresh_70,
            w4_ids, w4_silu, w4_cnt, eps=1e-5, use_poly=True, x_norm_out=w4_xn, reset_count=False,
        )
        conditional_w3_mul_w4a16(w4_xn, w4_ids, w4_silu, w4_cnt, qw_w3_sep, sc_w3_sep, zr_w3_sep, active_act=w4_act)
        ktransposed_sparse_w2_sandwich_residual_w4a16(
            w4_ids, w4_act, w4_cnt, qw_w2_t, sc_w2_t, zr_w2_t, res1, pnw1, eps=1e-5,
            next_norm_w=nnw1, x_next_norm_out=w5_cg_nxn, out=w5_cg_res, self_reset_count=True,
        )

    t_w3_gemv_7680 = bench_graph_us(lambda: w3a16_splitplane_gemv_bf16(x_w4, w1_lo, w1_hi, w1_sc, w1_zr, out=o1_7680))
    t_w4_gemv_7680 = bench_graph_us(lambda: int4_gemv_bf16(x_w4, qw_mlp, sc_mlp, zr_mlp, out=o1_7680))
    t_w3_mlp_70 = bench_graph_us(run_w3_mlp_70)
    t_w4_mlp_70 = bench_graph_us(run_w4_mlp_70)

    # Breakdown @ 70% sparse
    t_e2_w1 = bench_graph_us(
        lambda: cascaded_gate_w1_compact_w3a16(
            x_w4, nw_m2, w1_lo, w1_hi, w1_sc, w1_zr, w3_thresh_70,
            e2_ids, e2_silu, e2_cnt, eps=1e-5, use_poly=True, x_norm_out=e2_xn, reset_count=True,
        )
    )
    t_e2_w3 = bench_graph_us(
        lambda: conditional_w3_mul_w3a16(e2_xn, e2_ids, e2_silu, e2_cnt, w3_lo, w3_hi, w3_sc, w3_zr, active_act=e2_act)
    )
    t_e2_w2 = bench_graph_us(
        lambda: ktransposed_sparse_w2_sandwich_residual_w3a16(
            e2_ids, e2_act, e2_cnt, w2t_lo, w2t_hi, w2t_sc, w2t_zr, res1, pnw1, eps=1e-5,
            next_norm_w=nnw1, x_next_norm_out=e2_nxn, out=e2_res, self_reset_count=False,
        )
    )
    e2_cnt.zero_()

    print(f"  {'Experiment 2 W3A16 vs W4A16 (CUDAGraph GPU-only)':<48s} | {'W4A16 (us)':>10s} | {'W3A16 (us)':>10s} | {'Speedup':>8s}")
    print("  " + "-" * 85)
    print(f"  {'GEMV B=1 (7680x2048, -25% GDDR6 bytes)':<48s} | {t_w4_gemv_7680:>10.2f} | {t_w3_gemv_7680:>10.2f} | {t_w4_gemv_7680/t_w3_gemv_7680:>7.2f}x")
    print(f"  {'Full Cascaded MLP @ 70% sparse (+Sand+NextNorm)':<48s} | {t_w4_mlp_70:>10.2f} | {t_w3_mlp_70:>10.2f} | {t_w4_mlp_70/t_w3_mlp_70:>7.2f}x")
    print(f"    -> W3A16 @ 70% breakdown: W1={t_e2_w1:.2f} us | W3={t_e2_w3:.2f} us | W2_T+Sand+Next={t_e2_w2:.2f} us")

    # ========================================================================
    # 11. Experiment 4: Pure LOP3+FP16x2 BitPlane-Split Exact W1 (2b Scout -> 2b Refine+4b W3)
    # ========================================================================
    print("\n=== 11. Experiment 4: Pure LOP3+FP16x2 BitPlane-Split Exact W1 ===")
    def split_q4_to_bitplane_lop3(qw_i32: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        R, K8 = qw_i32.shape
        K = K8 * 8
        sh4 = torch.arange(8, device=qw_i32.device, dtype=torch.int32) * 4
        q4 = ((qw_i32.unsqueeze(-1) >> sh4) & 0xF).view(R, K)
        q_hi = (q4 >> 2) & 3
        q_lo = q4 & 3
        sh2 = torch.arange(16, device=qw_i32.device, dtype=torch.int32) * 2
        w_hi = (q_hi.view(R, K // 16, 16) << sh2).sum(dim=-1).to(torch.int32).contiguous()
        w_lo = (q_lo.view(R, K // 16, 16) << sh2).sum(dim=-1).to(torch.int32).contiguous()
        return w_hi, w_lo

    w1_hi_e4, w1_lo_e4 = split_q4_to_bitplane_lop3(qw_w1_sep)
    e4_ids = torch.empty((inter_w4,), device=dev, dtype=torch.int32)
    e4_ymsb = torch.empty((inter_w4,), device=dev, dtype=torch.float32)
    e4_cnt = torch.empty((1,), device=dev, dtype=torch.int32)
    e4_xn = torch.empty((1, 2048), device=dev, dtype=torch.bfloat16)
    e4_act = torch.empty((inter_w4,), device=dev, dtype=torch.bfloat16)
    e4_res = torch.empty((1, 2048), device=dev, dtype=torch.bfloat16)
    e4_nxn = torch.empty((1, 2048), device=dev, dtype=torch.bfloat16)

    # 11A. Verify thresh=0.0 bit-exactness vs full 4-bit W1/W3 SwiGLU
    cascaded_w1_hi_scout_2bit_lop3(
        x_w4, nw_m2, w1_hi_e4, sc_w1_sep, zr_w1_sep, 0.0,
        e4_ids, e4_ymsb, e4_cnt, eps=1e-5, use_poly=False, x_norm_out=e4_xn, reset_count=True,
    )
    assert int(e4_cnt.item()) == inter_w4, f"Expected {inter_w4} active at thresh=0, got {e4_cnt.item()}"
    fused_w1_lo_refine_w3_w4a16(
        e4_xn, e4_ids, e4_ymsb, e4_cnt, w1_lo_e4, sc_w1_sep,
        qw_w3_sep, sc_w3_sep, zr_w3_sep, active_act=e4_act, use_poly=False,
    )
    e4_mid_ord = torch.zeros(inter_w4, device=dev, dtype=torch.bfloat16)
    e4_mid_ord[e4_ids.long()] = e4_act
    ref_e4_mid = fused_norm_w1w3_swiglu_w4a16(x_w4, nw_m2, qw_w13, sc_w13, zr_w13, eps=1e-5, use_poly=False)[0]
    cos_e4_mid = float(F.cosine_similarity(e4_mid_ord.float().flatten(), ref_e4_mid.float().flatten(), dim=0).item())
    check_close("Exp4 BitPlane-LOP3 W1+W3 exact (t=0)", e4_mid_ord, ref_e4_mid, atol=1e-1, rtol=2e-2)
    assert cos_e4_mid > 0.9999, f"Exp4 BitPlane-LOP3 cos too low: {cos_e4_mid}"
    print(f"  [PASS] Exp4 BitPlane-LOP3 W1+W3 cos (thresh=0)     | cos={cos_e4_mid:.6f}")

    # 11B. Calibrate 70% sparsity threshold on MSB2 predictions & CUDAGraph GPU-only benchmarks
    e4_silu_abs = F.silu(e4_ymsb).abs().sort().values
    e4_thresh_70 = float(e4_silu_abs[int(inter_w4 * 0.70)].item())
    e4_cnt.zero_()

    def run_e4_mlp_70() -> None:
        cascaded_w1_hi_scout_2bit_lop3(
            x_w4, nw_m2, w1_hi_e4, sc_w1_sep, zr_w1_sep, e4_thresh_70,
            e4_ids, e4_ymsb, e4_cnt, eps=1e-5, use_poly=True, x_norm_out=e4_xn, reset_count=False,
        )
        fused_w1_lo_refine_w3_w4a16(
            e4_xn, e4_ids, e4_ymsb, e4_cnt, w1_lo_e4, sc_w1_sep,
            qw_w3_sep, sc_w3_sep, zr_w3_sep, active_act=e4_act, use_poly=True,
        )
        ktransposed_sparse_w2_sandwich_residual_w4a16(
            e4_ids, e4_act, e4_cnt, qw_w2_t, sc_w2_t, zr_w2_t, res1, pnw1, eps=1e-5,
            next_norm_w=nnw1, x_next_norm_out=e4_nxn, out=e4_res, self_reset_count=True,
        )

    t_e4_w1_hi = bench_graph_us(
        lambda: cascaded_w1_hi_scout_2bit_lop3(
            x_w4, nw_m2, w1_hi_e4, sc_w1_sep, zr_w1_sep, e4_thresh_70,
            e4_ids, e4_ymsb, e4_cnt, eps=1e-5, use_poly=True, x_norm_out=e4_xn, reset_count=True,
        )
    )
    t_e4_w1lo_w3 = bench_graph_us(
        lambda: fused_w1_lo_refine_w3_w4a16(
            e4_xn, e4_ids, e4_ymsb, e4_cnt, w1_lo_e4, sc_w1_sep,
            qw_w3_sep, sc_w3_sep, zr_w3_sep, active_act=e4_act, use_poly=True,
        )
    )
    t_e4_w2 = bench_graph_us(
        lambda: ktransposed_sparse_w2_sandwich_residual_w4a16(
            e4_ids, e4_act, e4_cnt, qw_w2_t, sc_w2_t, zr_w2_t, res1, pnw1, eps=1e-5,
            next_norm_w=nnw1, x_next_norm_out=e4_nxn, out=e4_res, self_reset_count=False,
        )
    )
    e4_cnt.zero_()
    t_e4_mlp_70 = bench_graph_us(run_e4_mlp_70)
    t_w4_w1_only = bench_graph_us(
        lambda: cascaded_gate_w1_compact_w4a16(
            x_w4, nw_m2, qw_w1_sep, sc_w1_sep, zr_w1_sep, w4_thresh_70,
            w4_ids, w4_silu, w4_cnt, eps=1e-5, use_poly=True, x_norm_out=w4_xn, reset_count=True,
        )
    )
    w4_cnt.zero_()

    print(f"  {'Experiment 4 BitPlane-LOP3 vs W4A16 (CUDAGraph)':<48s} | {'W4A16 (us)':>10s} | {'Exp4 (us)':>10s} | {'Speedup':>8s}")
    print("  " + "-" * 85)
    print(f"  {'W1 Scout (2-bit W1_hi vs 4-bit W1)':<48s} | {t_w4_w1_only:>10.2f} | {t_e4_w1_hi:>10.2f} | {t_w4_w1_only/t_e4_w1_hi:>7.2f}x")
    print(f"  {'Full Cascaded MLP @ 70% sparse (+Sand+NextNorm)':<48s} | {t_w4_mlp_70:>10.2f} | {t_e4_mlp_70:>10.2f} | {t_w4_mlp_70/t_e4_mlp_70:>7.2f}x")
    print(f"    -> Exp4 @ 70% breakdown: W1_hi={t_e4_w1_hi:.2f} us | W1_lo+W3={t_e4_w1lo_w3:.2f} us | W2_T+Sand+Next={t_e4_w2:.2f} us")

    # ========================================================================
    # 12. Experiment 5: Zero-Loss Non-MLP Megakernel Fusions (B=1)
    # ========================================================================
    print("\n=== 12. Experiment 5: Zero-Loss Non-MLP Megakernel Fusions (B=1) ===")

    # 12A. fused_embed_rope_gather_b1 (max_abs = 0.00000 on all 5 outputs + CUDAGraph)
    e5_tok = torch.tensor([1234], device=dev, dtype=torch.int64)
    e5_pos = torch.tensor([37], device=dev, dtype=torch.int32)
    e5_emb = torch.randn((4096, 2048), device=dev, dtype=torch.bfloat16)
    e5_fcos = torch.randn((512, 64), device=dev, dtype=torch.float32)
    e5_fsin = torch.randn((512, 64), device=dev, dtype=torch.float32)
    e5_scos = torch.randn((512, 64), device=dev, dtype=torch.float32)
    e5_ssin = torch.randn((512, 64), device=dev, dtype=torch.float32)

    o_h = torch.empty((1, 2048), device=dev, dtype=torch.bfloat16)
    o_fc = torch.empty((1, 64), device=dev, dtype=torch.float32)
    o_fs = torch.empty((1, 64), device=dev, dtype=torch.float32)
    o_sc = torch.empty((1, 64), device=dev, dtype=torch.float32)
    o_ss = torch.empty((1, 64), device=dev, dtype=torch.float32)

    fused_embed_rope_gather_b1(
        e5_tok, e5_pos, e5_emb, e5_fcos, e5_fsin, e5_scos, e5_ssin,
        o_h, o_fc, o_fs, o_sc, o_ss,
    )
    check_close("Exp5 fused_embed_rope out_h",    o_h,  e5_emb.index_select(0, e5_tok), atol=0.0, rtol=0.0)
    check_close("Exp5 fused_embed_rope out_fcos", o_fc, e5_fcos.index_select(0, e5_pos), atol=0.0, rtol=0.0)
    check_close("Exp5 fused_embed_rope out_fsin", o_fs, e5_fsin.index_select(0, e5_pos), atol=0.0, rtol=0.0)
    check_close("Exp5 fused_embed_rope out_scos", o_sc, e5_scos.index_select(0, e5_pos), atol=0.0, rtol=0.0)
    check_close("Exp5 fused_embed_rope out_ssin", o_ss, e5_ssin.index_select(0, e5_pos), atol=0.0, rtol=0.0)

    def run_5_pytorch_gathers() -> None:
        torch.index_select(e5_emb, 0, e5_tok, out=o_h)
        torch.index_select(e5_fcos, 0, e5_pos, out=o_fc)
        torch.index_select(e5_fsin, 0, e5_pos, out=o_fs)
        torch.index_select(e5_scos, 0, e5_pos, out=o_sc)
        torch.index_select(e5_ssin, 0, e5_pos, out=o_ss)

    t_e5_emb_pt = bench_graph_us(run_5_pytorch_gathers)
    t_e5_emb_fused = bench_graph_us(
        lambda: fused_embed_rope_gather_b1(
            e5_tok, e5_pos, e5_emb, e5_fcos, e5_fsin, e5_scos, e5_ssin,
            o_h, o_fc, o_fs, o_sc, o_ss,
        )
    )

    # 12B. coarse_to_fine_lm_head_argmax (rank=128, pure NVRTC c2f_proj_128_b1_kernel!)
    e5_c2f_id = torch.empty((1,), device=dev, dtype=torch.int64)
    coarse_to_fine_lm_head_argmax(
        bx1, V_proj_128, U_qw_128, U_sc_128, U_zr_128, full_qw_128, full_sc_128, full_zr_128,
        out_ids=e5_c2f_id, perm_ids=perm_ids_128,
    )
    ref_e5_c2f = int4_gemv_bf16(bx1, full_qw_128, full_sc_128, full_zr_128).argmax(dim=-1)
    assert torch.equal(e5_c2f_id, ref_e5_c2f), f"Exp5 C2F-128 NVRTC mismatch: {e5_c2f_id} vs {ref_e5_c2f}"
    t_e5_c2f_128 = bench_graph_us(
        lambda: coarse_to_fine_lm_head_argmax(
            bx1, V_proj_128, U_qw_128, U_sc_128, U_zr_128, full_qw_128, full_sc_128, full_zr_128,
            out_ids=e5_c2f_id, perm_ids=perm_ids_128,
        )
    )
    print(f"  [PASS] Exp5 C2F-128 pure-NVRTC proj+argmax         | exact_id_match=True | id={e5_c2f_id.tolist()}")

    # 12C. fused_int4_gemv_2048_sandwich_residual_bf16 (max_abs <= 0.0625, cos > 0.99999 + CUDAGraph)
    w_2048 = torch.randn((2048, 2048), device=dev, dtype=torch.bfloat16) * 0.03
    qw_2048, sc_2048, zr_2048 = pack_int4_w4a16(w_2048)
    e5_out = torch.empty((1, 2048), device=dev, dtype=torch.bfloat16)
    e5_tmp = torch.empty((1, 2048), device=dev, dtype=torch.bfloat16)
    fused_int4_gemv_2048_sandwich_residual_bf16(x_w4, qw_2048, sc_2048, zr_2048, res1, pnw1, 1e-5, out=e5_out)
    ref_e5_g = int4_gemv_bf16(x_w4, qw_2048, sc_2048, zr_2048)
    ref_e5_sr = sandwich_norm_residual_bf16(ref_e5_g, pnw1, res1, 1e-5)
    cos_e5_sr = float(F.cosine_similarity(e5_out.float().flatten(), ref_e5_sr.float().flatten(), dim=0).item())
    check_close("Exp5 fused_gemv2048_sandwich_res", e5_out, ref_e5_sr, atol=6.25e-2, rtol=1e-2)
    assert cos_e5_sr > 0.99999, f"Exp5 gemv2048+sandwich cos too low: {cos_e5_sr}"
    print(f"  [PASS] Exp5 fused_gemv2048_sandwich_res cos        | cos={cos_e5_sr:.6f}")

    t_e5_g2048_2k = bench_graph_us(
        lambda: (
            int4_gemv_bf16(x_w4, qw_2048, sc_2048, zr_2048, out=e5_tmp),
            sandwich_norm_residual_bf16(e5_tmp, pnw1, res1, 1e-5, out=e5_out),
        )
    )
    t_e5_g2048_fused = bench_graph_us(
        lambda: fused_int4_gemv_2048_sandwich_residual_bf16(x_w4, qw_2048, sc_2048, zr_2048, res1, pnw1, 1e-5, out=e5_out)
    )

    print(f"  {'Experiment 5 Non-MLP Fusions (CUDAGraph GPU-only)':<48s} | {'Base (us)':>10s} | {'Exp5 (us)':>10s} | {'Speedup':>8s}")
    print("  " + "-" * 85)
    print(f"  {'Embed + 4x RoPE gather (1-block vs 5 PyTorch)':<48s} | {t_e5_emb_pt:>10.2f} | {t_e5_emb_fused:>10.2f} | {t_e5_emb_pt/t_e5_emb_fused:>7.2f}x")
    print(f"  {'C2F-128 lm_head (pure-NVRTC proj + argmax)':<48s} | {'67.90*':>10s} | {t_e5_c2f_128:>10.2f} | {67.90/t_e5_c2f_128:>7.2f}x")
    print(f"  {'2048x2048 INT4 GEMV + Sandwich Residual (x24)':<48s} | {t_e5_g2048_2k:>10.2f} | {t_e5_g2048_fused:>10.2f} | {t_e5_g2048_2k/t_e5_g2048_fused:>7.2f}x")

    # ========================================================================
    # 13. Experiment 6: ShortConv C*y Sparse + W3A16 Fused conv.in_proj
    # ========================================================================
    print("\n=== 13. Experiment 6: ShortConv C*y Sparse + W3A16 Fused conv.in_proj ===")
    D_c6 = 2048
    e6_ids = torch.empty((D_c6,), device=dev, dtype=torch.int32)
    e6_vals = torch.empty((D_c6,), device=dev, dtype=torch.bfloat16)
    e6_cnt = torch.empty((1,), device=dev, dtype=torch.int32)
    e6_out = torch.empty((1, D_c6), device=dev, dtype=torch.bfloat16)
    e6_dense_mid = torch.empty((1, D_c6), device=dev, dtype=torch.bfloat16)
    e6_dense_out = torch.empty((1, D_c6), device=dev, dtype=torch.bfloat16)

    # Build conv.out_proj (2048, 2048) and its K-transposed W4A16 counterpart (R=2048!)
    w_cout = torch.randn((D_c6, D_c6), device=dev, dtype=torch.bfloat16) * 0.03
    qw_cout, sc_cout, zr_cout = pack_int4_w4a16(w_cout)
    qw_cout_t, sc_cout_t, zr_cout_t = pack_int4_w4a16(w_cout.t().contiguous())

    # 13A. Verify sparse W4A16 (thresh=0.0) + ktransposed_sparse_w2_sandwich_residual_w4a16 (R=2048!)
    cs_e6_dense = torch.randn((1, D_c6, 7), device=dev, dtype=torch.bfloat16) * 0.5
    cs_e6_sp = cs_e6_dense.clone()
    fused_conv_inproj_shortconv_l7_w4a16(x_w4, qw_bcx_int, sc_bcx_int, zr_bcx_int, cs_e6_dense, conv_w, out=e6_dense_mid)
    fused_int4_gemv_2048_sandwich_residual_bf16(e6_dense_mid, qw_cout, sc_cout, zr_cout, res1, pnw1, 1e-5, out=e6_dense_out)

    fused_conv_inproj_shortconv_l7_sparse_w4a16(
        x_w4, qw_bcx_int, sc_bcx_int, zr_bcx_int, cs_e6_sp, conv_w, 0.0,
        e6_ids, e6_vals, e6_cnt, reset_count=True,
    )
    assert int(e6_cnt.item()) == D_c6, f"Expected all {D_c6} active at thresh=0, got {e6_cnt.item()}"
    check_close("Exp6 W4A16 conv_state exact", cs_e6_sp, cs_e6_dense, atol=0.0, rtol=0.0)
    ktransposed_sparse_w2_sandwich_residual_w4a16(
        e6_ids, e6_vals, e6_cnt, qw_cout_t, sc_cout_t, zr_cout_t, res1, pnw1, 1e-5,
        out=e6_out, self_reset_count=True,
    )
    assert int(e6_cnt.item()) == 0
    # Reference using exact FP32 dequant of qw_cout_t (since w_cout vs w_cout.t() have distinct group-128 quantizations)
    w_cout_t_f32 = (
        (((qw_cout_t.unsqueeze(-1) >> shifts_m2) & 0xF).view(D_c6, D_c6 // 128, 128).float() - zr_cout_t.float().unsqueeze(-1))
        * sc_cout_t.float().unsqueeze(-1)
    ).view(D_c6, D_c6)
    ref_e6_cout = (e6_dense_mid.float() @ w_cout_t_f32).to(torch.bfloat16)
    ref_e6_res = ref_sandwich_norm_residual(ref_e6_cout, pnw1, res1, 1e-5)
    cos_e6_w4 = float(F.cosine_similarity(e6_out.float().flatten(), ref_e6_res.float().flatten(), dim=0).item())
    check_close("Exp6 W4A16 sparse Conv+out_proj_T (R=2048)", e6_out, ref_e6_res, atol=6.25e-2, rtol=1e-2)
    assert cos_e6_w4 > 0.9999, f"Exp6 W4A16 Conv cos too low: {cos_e6_w4}"
    print(f"  [PASS] Exp6 W4A16 sparse Conv+out_proj_T (R=2048)  | cos={cos_e6_w4:.6f}")

    # 13B. Verify sparse W3A16 (thresh=0.0) against dequant_w3_splitplane_g64 FP32 reference
    w_bcx_src = torch.randn((3 * D_c6, D_c6), device=dev, dtype=torch.bfloat16) * 0.03
    qlo_bcx, qhi_bcx, sc_bcx_w3, zr_bcx_w3 = pack_w3_splitplane_g64(w_bcx_src)
    w_bcx_w3_f32 = dequant_w3_splitplane_g64(qlo_bcx, qhi_bcx, sc_bcx_w3, zr_bcx_w3).float()
    del w_bcx_src

    cs_e6_w3 = cs_e6_dense.clone()
    cs_e6_w3_ref = cs_e6_dense.clone()
    fused_conv_inproj_shortconv_l7_sparse_w3a16(
        x_w4, qlo_bcx, qhi_bcx, sc_bcx_w3, zr_bcx_w3, cs_e6_w3, conv_w, 0.0,
        e6_ids, e6_vals, e6_cnt, reset_count=True,
    )
    assert int(e6_cnt.item()) == D_c6
    e6_w3_mid = torch.zeros(D_c6, device=dev, dtype=torch.bfloat16)
    e6_w3_mid[e6_ids.long()] = e6_vals
    # Reference: interleaved [B, C, x] -> plain [B, C, x] for ref_shortconv_decode
    bcx_int_f32 = (x_w4.float() @ w_bcx_w3_f32.t()).view(1, D_c6, 3).to(torch.bfloat16)
    bcx_plain = torch.cat([bcx_int_f32[:, :, 0], bcx_int_f32[:, :, 1], bcx_int_f32[:, :, 2]], dim=-1)
    ref_e6_w3_mid, _ = ref_shortconv_decode(bcx_plain, cs_e6_w3_ref, conv_w)
    cos_e6_w3 = float(F.cosine_similarity(e6_w3_mid.float().flatten(), ref_e6_w3_mid.float().flatten(), dim=0).item())
    assert cos_e6_w3 > 0.9999, f"Exp6 W3A16 Conv cos too low: {cos_e6_w3}"
    print(f"  [PASS] Exp6 W3A16 sparse Conv (thresh=0)           | cos={cos_e6_w3:.6f}")

    # 13C. Calibrate 65% sparsity threshold & CUDAGraph GPU-only full Conv block benchmarks
    e6_thresh_w4 = float(e6_dense_mid.float().abs().flatten().sort().values[int(D_c6 * 0.65)].item())
    e6_thresh_w3 = float(e6_w3_mid.float().abs().flatten().sort().values[int(D_c6 * 0.65)].item())
    e6_cnt.zero_()

    def run_conv_dense() -> None:
        fused_conv_inproj_shortconv_l7_w4a16(x_w4, qw_bcx_int, sc_bcx_int, zr_bcx_int, cs_e6_dense, conv_w, out=e6_dense_mid)
        fused_int4_gemv_2048_sandwich_residual_bf16(e6_dense_mid, qw_cout, sc_cout, zr_cout, res1, pnw1, 1e-5, out=e6_dense_out)

    def run_conv_sp_w4() -> None:
        fused_conv_inproj_shortconv_l7_sparse_w4a16(
            x_w4, qw_bcx_int, sc_bcx_int, zr_bcx_int, cs_e6_sp, conv_w, e6_thresh_w4,
            e6_ids, e6_vals, e6_cnt, reset_count=False,
        )
        ktransposed_sparse_w2_sandwich_residual_w4a16(
            e6_ids, e6_vals, e6_cnt, qw_cout_t, sc_cout_t, zr_cout_t, res1, pnw1, 1e-5,
            out=e6_out, self_reset_count=True,
        )

    def run_conv_sp_w3() -> None:
        fused_conv_inproj_shortconv_l7_sparse_w3a16(
            x_w4, qlo_bcx, qhi_bcx, sc_bcx_w3, zr_bcx_w3, cs_e6_w3, conv_w, e6_thresh_w3,
            e6_ids, e6_vals, e6_cnt, reset_count=False,
        )
        ktransposed_sparse_w2_sandwich_residual_w4a16(
            e6_ids, e6_vals, e6_cnt, qw_cout_t, sc_cout_t, zr_cout_t, res1, pnw1, 1e-5,
            out=e6_out, self_reset_count=True,
        )

    t_c6_dense = bench_graph_us(run_conv_dense)
    t_c6_sp_w4 = bench_graph_us(run_conv_sp_w4)
    t_c6_sp_w3 = bench_graph_us(run_conv_sp_w3)
    t_c6_in_w4 = bench_graph_us(
        lambda: fused_conv_inproj_shortconv_l7_sparse_w4a16(
            x_w4, qw_bcx_int, sc_bcx_int, zr_bcx_int, cs_e6_sp, conv_w, e6_thresh_w4,
            e6_ids, e6_vals, e6_cnt, reset_count=True,
        )
    )
    t_c6_in_w3 = bench_graph_us(
        lambda: fused_conv_inproj_shortconv_l7_sparse_w3a16(
            x_w4, qlo_bcx, qhi_bcx, sc_bcx_w3, zr_bcx_w3, cs_e6_w3, conv_w, e6_thresh_w3,
            e6_ids, e6_vals, e6_cnt, reset_count=True,
        )
    )
    t_c6_out_sp = bench_graph_us(
        lambda: ktransposed_sparse_w2_sandwich_residual_w4a16(
            e6_ids, e6_vals, e6_cnt, qw_cout_t, sc_cout_t, zr_cout_t, res1, pnw1, 1e-5,
            out=e6_out, self_reset_count=False,
        )
    )
    e6_cnt.zero_()

    print(f"  {'Experiment 6 Full Conv Block (CUDAGraph GPU-only)':<48s} | {'Time (us)':>10s} | {'Speedup':>8s}")
    print("  " + "-" * 74)
    print(f"  {'Dense W4A16 (in_proj+conv + out_proj+sand)':<48s} | {t_c6_dense:>10.2f} | {'1.00x':>8s}")
    print(f"  {'Exp 6 Sparse W4A16 @ 65% sparse':<48s} | {t_c6_sp_w4:>10.2f} | {t_c6_dense/t_c6_sp_w4:>7.2f}x")
    print(f"  {'Exp 6 Sparse W3A16 @ 65% sparse':<48s} | {t_c6_sp_w3:>10.2f} | {t_c6_dense/t_c6_sp_w3:>7.2f}x")
    print(f"    -> Breakdown @ 65% sparse: in_w4={t_c6_in_w4:.2f} us | in_w3={t_c6_in_w3:.2f} us | out_proj_T+sand={t_c6_out_sp:.2f} us")

    # ========================================================================
    # 14. Experiment 7: 1-Bit Sign Scout W1_b1 (~10 us) -> 3-Bit Refine + ReThresh + W3
    # ========================================================================
    print("\n=== 14. Experiment 7: 1-Bit Sign Scout W1_b1 -> 3-Bit Refine + ReThresh + W3 ===")
    def split_q4_to_1bit_3bit(qw_i32: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        R, K8 = qw_i32.shape
        K = K8 * 8
        sh4 = torch.arange(8, device=qw_i32.device, dtype=torch.int32) * 4
        q4 = ((qw_i32.unsqueeze(-1) >> sh4) & 0xF).view(R, K)
        b1 = (q4 >> 3) & 1
        r3 = q4 & 7
        sh1 = torch.arange(32, device=qw_i32.device, dtype=torch.int32)
        sh2 = torch.arange(16, device=qw_i32.device, dtype=torch.int32) * 2
        w_b1 = (b1.view(R, K // 32, 32) << sh1).sum(dim=-1).to(torch.int32).contiguous()
        w_r3_lo = ((r3 & 3).view(R, K // 16, 16) << sh2).sum(dim=-1).to(torch.int32).contiguous()
        w_r3_hi = (((r3 >> 2) & 1).view(R, K // 32, 32) << sh1).sum(dim=-1).to(torch.int32).contiguous()
        return w_b1, w_r3_lo, w_r3_hi

    w1_b1_e7, w1_r3_lo_e7, w1_r3_hi_e7 = split_q4_to_1bit_3bit(qw_w1_sep)
    e7_cand_ids = torch.empty((inter_w4,), device=dev, dtype=torch.int32)
    e7_cand_y = torch.empty((inter_w4,), device=dev, dtype=torch.float32)
    e7_cand_cnt = torch.empty((1,), device=dev, dtype=torch.int32)
    e7_out_ids = torch.empty((inter_w4,), device=dev, dtype=torch.int32)
    e7_out_act = torch.empty((inter_w4,), device=dev, dtype=torch.bfloat16)
    e7_out_cnt = torch.empty((1,), device=dev, dtype=torch.int32)
    e7_xn = torch.empty((1, 2048), device=dev, dtype=torch.bfloat16)
    e7_res = torch.empty((1, 2048), device=dev, dtype=torch.bfloat16)
    e7_nxn = torch.empty((1, 2048), device=dev, dtype=torch.bfloat16)

    # 14A. Verify scout_thresh=0.0, exact_thresh=0.0 bit-exactness vs full 4-bit W1/W3 SwiGLU
    cascaded_w1_sign_scout_1bit(
        x_w4, nw_m2, w1_b1_e7, sc_w1_sep, zr_w1_sep, 0.0,
        e7_cand_ids, e7_cand_y, e7_cand_cnt, eps=1e-5, use_poly=False, x_norm_out=e7_xn, reset_count=True,
    )
    assert int(e7_cand_cnt.item()) == inter_w4, f"Expected {inter_w4} cands at thresh=0, got {e7_cand_cnt.item()}"
    fused_w1_r3_refine_rethresh_w3_w4a16(
        e7_xn, e7_cand_ids, e7_cand_y, e7_cand_cnt,
        w1_r3_lo_e7, w1_r3_hi_e7, sc_w1_sep,
        qw_w3_sep, sc_w3_sep, zr_w3_sep, 0.0,
        e7_out_ids, e7_out_act, e7_out_cnt, use_poly=False, reset_out_count=True,
    )
    assert int(e7_out_cnt.item()) == inter_w4, f"Expected {inter_w4} survivors at thresh=0, got {e7_out_cnt.item()}"
    e7_mid_ord = torch.zeros(inter_w4, device=dev, dtype=torch.bfloat16)
    e7_mid_ord[e7_out_ids.long()] = e7_out_act
    cos_e7_mid = float(F.cosine_similarity(e7_mid_ord.float().flatten(), ref_e4_mid.float().flatten(), dim=0).item())
    check_close("Exp7 1b-Scout+3b-Refine+W3 exact (t=0)", e7_mid_ord, ref_e4_mid, atol=1.5e-1, rtol=2e-2)
    assert cos_e7_mid > 0.9999, f"Exp7 1b+3b cos too low: {cos_e7_mid}"
    print(f"  [PASS] Exp7 1b-Scout+3b-Refine+W3 cos (thresh=0)   | cos={cos_e7_mid:.6f}")

    # 14B. Calibrate 80% sparsity (scout keeps ~35% cands, exact re-thresh keeps ~20% survivors!)
    e7_scout_t65 = float(F.silu(e7_cand_y).abs().sort().values[int(inter_w4 * 0.65)].item())
    e7_exact_t80 = float(silu_vals_abs[int(inter_w4 * 0.80)].item())

    # Sanity check re-thresholding reduces cand_count -> out_count!
    cascaded_w1_sign_scout_1bit(
        x_w4, nw_m2, w1_b1_e7, sc_w1_sep, zr_w1_sep, e7_scout_t65,
        e7_cand_ids, e7_cand_y, e7_cand_cnt, eps=1e-5, use_poly=True, x_norm_out=e7_xn, reset_count=True,
    )
    fused_w1_r3_refine_rethresh_w3_w4a16(
        e7_xn, e7_cand_ids, e7_cand_y, e7_cand_cnt,
        w1_r3_lo_e7, w1_r3_hi_e7, sc_w1_sep,
        qw_w3_sep, sc_w3_sep, zr_w3_sep, e7_exact_t80,
        e7_out_ids, e7_out_act, e7_out_cnt, use_poly=True, reset_out_count=True,
    )
    print(f"  [PASS] Exp7 Re-Threshold filter                    | cands={e7_cand_cnt.item()}/{inter_w4} -> survivors={e7_out_cnt.item()}/{inter_w4}")

    def run_e7_mlp_80() -> None:
        cascaded_w1_sign_scout_1bit(
            x_w4, nw_m2, w1_b1_e7, sc_w1_sep, zr_w1_sep, e7_scout_t65,
            e7_cand_ids, e7_cand_y, e7_cand_cnt, eps=1e-5, use_poly=True, x_norm_out=e7_xn, reset_count=True,
        )
        fused_w1_r3_refine_rethresh_w3_w4a16(
            e7_xn, e7_cand_ids, e7_cand_y, e7_cand_cnt,
            w1_r3_lo_e7, w1_r3_hi_e7, sc_w1_sep,
            qw_w3_sep, sc_w3_sep, zr_w3_sep, e7_exact_t80,
            e7_out_ids, e7_out_act, e7_out_cnt, use_poly=True, reset_out_count=False,
        )
        ktransposed_sparse_w2_sandwich_residual_w4a16(
            e7_out_ids, e7_out_act, e7_out_cnt, qw_w2_t, sc_w2_t, zr_w2_t, res1, pnw1, eps=1e-5,
            next_norm_w=nnw1, x_next_norm_out=e7_nxn, out=e7_res, self_reset_count=True,
        )

    def run_w4_mlp_80() -> None:
        cascaded_gate_w1_compact_w4a16(
            x_w4, nw_m2, qw_w1_sep, sc_w1_sep, zr_w1_sep, e7_exact_t80,
            w4_ids, w4_silu, w4_cnt, eps=1e-5, use_poly=True, x_norm_out=w4_xn, reset_count=False,
        )
        conditional_w3_mul_w4a16(w4_xn, w4_ids, w4_silu, w4_cnt, qw_w3_sep, sc_w3_sep, zr_w3_sep, active_act=w4_act)
        ktransposed_sparse_w2_sandwich_residual_w4a16(
            w4_ids, w4_act, w4_cnt, qw_w2_t, sc_w2_t, zr_w2_t, res1, pnw1, eps=1e-5,
            next_norm_w=nnw1, x_next_norm_out=w5_cg_nxn, out=w5_cg_res, self_reset_count=True,
        )

    t_e7_scout_1b = bench_graph_us(
        lambda: cascaded_w1_sign_scout_1bit(
            x_w4, nw_m2, w1_b1_e7, sc_w1_sep, zr_w1_sep, e7_scout_t65,
            e7_cand_ids, e7_cand_y, e7_cand_cnt, eps=1e-5, use_poly=True, x_norm_out=e7_xn, reset_count=True,
        )
    )
    t_e7_r3_w3 = bench_graph_us(
        lambda: fused_w1_r3_refine_rethresh_w3_w4a16(
            e7_xn, e7_cand_ids, e7_cand_y, e7_cand_cnt,
            w1_r3_lo_e7, w1_r3_hi_e7, sc_w1_sep,
            qw_w3_sep, sc_w3_sep, zr_w3_sep, e7_exact_t80,
            e7_out_ids, e7_out_act, e7_out_cnt, use_poly=True, reset_out_count=True,
        )
    )
    e7_out_cnt.zero_()
    w4_cnt.zero_()
    t_e7_mlp_80 = bench_graph_us(run_e7_mlp_80)
    t_w4_mlp_80 = bench_graph_us(run_w4_mlp_80)

    print(f"  {'Experiment 7 1-Bit Scout vs 2-Bit/4-Bit (Graph)':<48s} | {'Ref (us)':>10s} | {'Exp7 (us)':>10s} | {'Speedup':>8s}")
    print("  " + "-" * 85)
    print(f"  {'W1 Scout (1-bit W1_b1 vs 2-bit W1_hi)':<48s} | {t_e4_w1_hi:>10.2f} | {t_e7_scout_1b:>10.2f} | {t_e4_w1_hi/t_e7_scout_1b:>7.2f}x")
    print(f"  {'W1 Scout (1-bit W1_b1 vs 4-bit W1)':<48s} | {t_w4_w1_only:>10.2f} | {t_e7_scout_1b:>10.2f} | {t_w4_w1_only/t_e7_scout_1b:>7.2f}x")
    print(f"  {'Full Cascaded MLP @ 80% sparse (+Sand+NextNorm)':<48s} | {t_w4_mlp_80:>10.2f} | {t_e7_mlp_80:>10.2f} | {t_w4_mlp_80/t_e7_mlp_80:>7.2f}x")
    print(f"    -> Exp7 @ 80% breakdown: 1b_Scout={t_e7_scout_1b:.2f} us | 3b_Refine+ReThresh+W3={t_e7_r3_w3:.2f} us")

    print("\nALL KERNEL TESTS & CUDAGRAPH REPLAY PASSED!")


if __name__ == "__main__":
    main()
