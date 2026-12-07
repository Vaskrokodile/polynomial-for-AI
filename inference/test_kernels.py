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
    dequant_int4_group128_cuda,
    fused_norm_w1w3_swiglu_w4a16,
    fused_paged_gqa_decode_gated_bf16,
    fused_qk_norm_partial_rope_kv_write_bf16,
    fused_swiglu_bf16,
    int4_gemv_bf16,
    lfm3_shortconv_decode_bf16,
    rmsnorm_bf16,
    sandwich_norm_residual_bf16,
    w4a16_lm_head_argmax_bf16,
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
        if bs > 1:
            ref_xn_f32 = ref_xn_f32.to(torch.bfloat16).float()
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
    s_xn_f32 = (s_xf * torch.rsqrt(s_xf.pow(2).mean(dim=-1, keepdim=True) + 1e-5) * nw_m2.float()).to(torch.bfloat16).float()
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

    print("\nALL KERNEL TESTS & CUDAGRAPH REPLAY PASSED!")


if __name__ == "__main__":
    main()
