"""Verification, Top-8 MoE (VRAM + Pinned-RAM ptr_table), CUDAGraph, and GB/s benchmarks
for E:\\polynomial-for-AI\\qwen4_moe\\ggml_gemv_kernels.py against gguf.quants.dequantize.
"""

from __future__ import annotations

import os
import sys
from typing import Callable, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from gguf import GGMLQuantizationType as QType
import gguf.quants as gq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ggml_gemv_kernels import (
    GGML_BLOCK_INFO,
    gemv_gguf,
    gemv_gguf_q8_1,
    gemv_w4_g32_dp4a,
    moe_batched_gemv_gguf,
    moe_batched_gemv_gguf_q8_1,
    quantize_w4_g32,
    quantize_x_q8_1,
    row_bytes_for_type,
)

ALL_TYPES: List[QType] = [
    QType.IQ2_S,
    QType.IQ2_XS,
    QType.IQ3_XXS,
    QType.IQ3_S,
    QType.IQ4_XS,
    QType.IQ4_NL,
    QType.Q2_K,
    QType.Q3_K,
    QType.Q4_K,
    QType.Q5_K,
    QType.Q6_K,
    QType.Q8_0,
    QType.F32,
    QType.F16,
    QType.BF16,
]


def make_valid_gguf_blocks(qtype: QType, rows: int, K: int, rng: np.random.Generator) -> np.ndarray:
    """Create random valid uint8 GGUF weight bytes with well-behaved finite FP16/BF16 scales."""
    if qtype == QType.F32:
        arr = (rng.standard_normal((rows, K)) * 0.05).astype(np.float32)
        return arr.view(np.uint8).reshape(rows, K * 4).copy()
    if qtype == QType.F16:
        arr = (rng.standard_normal((rows, K)) * 0.05).astype(np.float16)
        return arr.view(np.uint8).reshape(rows, K * 2).copy()
    if qtype == QType.BF16:
        t = (torch.from_numpy(rng.standard_normal((rows, K)).astype(np.float32)) * 0.05).to(torch.bfloat16)
        return t.view(torch.uint8).numpy().reshape(rows, K * 2).copy()

    blk_elems, blk_bytes = GGML_BLOCK_INFO[qtype.value]
    assert K % blk_elems == 0
    n_blks = rows * (K // blk_elems)
    raw = rng.integers(0, 256, size=(n_blks, blk_bytes), dtype=np.uint8)

    # Set finite, realistic FP16 scales at the exact struct offsets for each quant type
    def set_f16(off: int, lo: float = 0.001, hi: float = 0.02) -> None:
        vals = rng.uniform(lo, hi, size=(n_blks, 1)).astype(np.float16)
        raw[:, off : off + 2] = vals.view(np.uint8)

    if qtype in (QType.IQ2_S, QType.IQ2_XS, QType.IQ3_XXS, QType.IQ3_S, QType.IQ4_XS, QType.IQ4_NL, QType.Q8_0):
        set_f16(0, 0.0005, 0.005)
    elif qtype == QType.Q2_K:
        set_f16(80, 0.001, 0.01)
        set_f16(82, 0.001, 0.01)
    elif qtype == QType.Q3_K:
        set_f16(108, 0.0005, 0.005)
    elif qtype in (QType.Q4_K, QType.Q5_K):
        set_f16(0, 0.0005, 0.005)
        set_f16(2, 0.0005, 0.005)
    elif qtype == QType.Q6_K:
        set_f16(208, 0.0002, 0.002)

    return raw.reshape(rows, (K // blk_elems) * blk_bytes)


def ref_dequant_f32(raw_u8: np.ndarray, qtype: QType) -> np.ndarray:
    """Reference dequantization via gguf.quants.dequantize -> FP32."""
    return gq.dequantize(raw_u8, qtype).astype(np.float32)


def check_accuracy(name: str, got: torch.Tensor, ref: torch.Tensor, max_abs_tol: float = 1e-2, min_cos: float = 0.99999) -> Tuple[float, float]:
    gf = got.detach().float().flatten()
    rf = ref.detach().float().flatten()
    max_abs = float((gf - rf).abs().max().item())
    cos = float(F.cosine_similarity(gf, rf, dim=0).item())
    assert cos >= min_cos and max_abs <= max_abs_tol, (
        f"[FAIL] {name}: max_abs={max_abs:.6f} (tol={max_abs_tol}), cos={cos:.7f} (min={min_cos})"
    )
    return max_abs, cos


def bench_graph_us(fn: Callable[[], None], reps: int = 15, iters: int = 40) -> float:
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(reps):
            fn()
    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()
    st, ed = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    st.record()
    for _ in range(iters):
        g.replay()
    ed.record()
    torch.cuda.synchronize()
    return st.elapsed_time(ed) * 1000.0 / (iters * reps)


def main() -> None:
    assert torch.cuda.is_available(), "CUDA required"
    dev = torch.device("cuda:0")
    print(f"GPU: {torch.cuda.get_device_name(0)} | PyTorch: {torch.__version__}")
    rng = np.random.default_rng(42)

    # ========================================================================
    # 1. All 13 Quant Types: [2048, 2048] (B=1 FP32, B=1 BF16, T=4 FP32) + [512, 2048] + GB/s
    # ========================================================================
    print("\n=== 1. Correctness & Bandwidth across ALL 15 GGUF Quant Types ===")
    print(f"  {'Type':<8s} | {'max_abs (2k)':>12s} | {'cos (2k)':>10s} | {'T=4 max_abs':>11s} | {'Time (us)':>9s} | {'Bytes (MB)':>10s} | {'Eff BW':>10s}")
    print("  " + "-" * 88)

    x1_f32 = torch.randn((2048,), device=dev, dtype=torch.float32)
    x1_bf16 = x1_f32.to(torch.bfloat16)
    x4_f32 = torch.randn((4, 2048), device=dev, dtype=torch.float32)

    for qt in ALL_TYPES:
        # [2048, 2048]
        raw_2k = make_valid_gguf_blocks(qt, 2048, 2048, rng)
        w_ref_2k = torch.from_numpy(ref_dequant_f32(raw_2k, qt)).to(dev)
        w_gpu_2k = torch.from_numpy(raw_2k).to(dev).contiguous()

        out1 = torch.empty((2048,), device=dev, dtype=torch.float32)
        gemv_gguf(w_gpu_2k, x1_f32, out1, qt, 2048, 2048)
        ref1 = w_ref_2k @ x1_f32
        max_abs_1, cos_1 = check_accuracy(f"{qt.name} [2048,2048] B=1 FP32", out1, ref1)

        # B=1 BF16 input & output (1 BF16 ULP at |y|~20 is 0.125; cos > 0.9999)
        out1_bf = torch.empty((2048,), device=dev, dtype=torch.bfloat16)
        gemv_gguf(w_gpu_2k, x1_bf16, out1_bf, qt, 2048, 2048)
        ref1_bf = (w_ref_2k @ x1_bf16.float()).to(torch.bfloat16)
        check_accuracy(f"{qt.name} [2048,2048] B=1 BF16", out1_bf, ref1_bf, max_abs_tol=2e-1, min_cos=0.9999)

        # T=4 multi-token reuse
        out4 = torch.empty((4, 2048), device=dev, dtype=torch.float32)
        gemv_gguf(w_gpu_2k, x4_f32, out4, qt, 2048, 2048)
        ref4 = x4_f32 @ w_ref_2k.t()
        max_abs_4, _ = check_accuracy(f"{qt.name} [2048,2048] T=4 FP32", out4, ref4)

        # [512, 2048]
        raw_512 = raw_2k[:512].copy()
        w_gpu_512 = torch.from_numpy(raw_512).to(dev).contiguous()
        out_512 = torch.empty((512,), device=dev, dtype=torch.float32)
        gemv_gguf(w_gpu_512, x1_f32, out_512, qt, 512, 2048)
        check_accuracy(f"{qt.name} [512,2048] B=1 FP32", out_512, ref1[:512])

        # CUDAGraph GPU-only latency & effective GB/s on [2048, 2048] B=1
        t_us = bench_graph_us(lambda: gemv_gguf(w_gpu_2k, x1_f32, out1, qt, 2048, 2048))
        nbytes = w_gpu_2k.numel() + x1_f32.numel() * 4 + out1.numel() * 4
        gb_s = (nbytes / 1e9) / (t_us / 1e6)
        print(f"  {qt.name:<8s} | {max_abs_1:>12.6f} | {cos_1:>10.7f} | {max_abs_4:>11.6f} | {t_us:>9.2f} | {nbytes/1e6:>10.2f} | {gb_s:>7.1f} GB/s")
        del w_ref_2k, w_gpu_2k, w_gpu_512

    # ========================================================================
    # 2. Top-8 Batched MoE Expert GEMV: 3D VRAM Tensor + Mixed VRAM/Pinned-RAM ptr_table + T=4 + CUDAGraph
    # ========================================================================
    print("\n=== 2. Top-8 Batched MoE GEMV (3D VRAM + Mixed VRAM/Pinned-RAM ptr_table + T=4 + CUDAGraph) ===")
    n_experts = 16
    top_k = 8
    N_out = 512
    K_moe = 2048
    expert_ids_cpu = np.array([14, 3, 9, 0, 11, 7, 2, 15], dtype=np.int32)
    expert_ids_gpu = torch.from_numpy(expert_ids_cpu).to(dev)

    for qt in [QType.IQ2_S, QType.IQ2_XS, QType.IQ3_XXS, QType.IQ3_S, QType.IQ4_XS, QType.Q4_K, QType.Q6_K, QType.Q8_0]:
        rb = row_bytes_for_type(qt, K_moe)
        stride = N_out * rb
        raw_exps = make_valid_gguf_blocks(qt, n_experts * N_out, K_moe, rng).reshape(n_experts, N_out, rb)
        w_exps_gpu = torch.from_numpy(raw_exps).to(dev).contiguous()

        # Reference dequant for the 8 selected experts
        ref_w8 = torch.stack(
            [torch.from_numpy(ref_dequant_f32(raw_exps[e], qt)).to(dev) for e in expert_ids_cpu],
            dim=0,
        )  # (8, 512, 2048)

        # 2A. 3D VRAM tensor, broadcast x (K,) -> (8, 512)
        out_moe_vram = torch.empty((top_k, N_out), device=dev, dtype=torch.float32)
        moe_batched_gemv_gguf(w_exps_gpu, x1_f32, expert_ids_gpu, out_moe_vram, qt, N_out, K_moe, top_k, stride)
        ref_moe_b1 = torch.einsum("enk,k->en", ref_w8, x1_f32)
        ma_v, cos_v = check_accuracy(f"MoE-3D {qt.name} T=1 broadcast", out_moe_vram, ref_moe_b1)

        # 2B. 3D VRAM tensor, per-expert x (8, K) -> (8, 512) (down_proj pattern!)
        x_per_exp = torch.randn((top_k, K_moe), device=dev, dtype=torch.float32)
        out_moe_per = torch.empty((top_k, N_out), device=dev, dtype=torch.float32)
        moe_batched_gemv_gguf(w_exps_gpu, x_per_exp, expert_ids_gpu, out_moe_per, qt, N_out, K_moe, top_k, stride)
        ref_moe_per = torch.einsum("enk,ek->en", ref_w8, x_per_exp)
        check_accuracy(f"MoE-3D {qt.name} T=1 per-expert", out_moe_per, ref_moe_per)

        # 2C. 3D VRAM tensor, multi-token T=4 per-expert x (4, 8, K) -> (4, 8, 512)
        x_t4_per = torch.randn((4, top_k, K_moe), device=dev, dtype=torch.float32)
        out_moe_t4 = torch.empty((4, top_k, N_out), device=dev, dtype=torch.float32)
        moe_batched_gemv_gguf(w_exps_gpu, x_t4_per, expert_ids_gpu, out_moe_t4, qt, N_out, K_moe, top_k, stride)
        ref_moe_t4 = torch.einsum("enk,tek->ten", ref_w8, x_t4_per)
        check_accuracy(f"MoE-3D {qt.name} T=4 per-expert", out_moe_t4, ref_moe_t4)

        # 2D. Mixed VRAM + Pinned-RAM Zero-Copy ptr_table (slots 0..3 in VRAM, slots 4..7 in Pinned Host RAM!)
        pinned_slots = []
        ptrs = []
        for s_idx, e_id in enumerate(expert_ids_cpu):
            if s_idx < 4:
                ptrs.append(w_exps_gpu[int(e_id)].data_ptr())
            else:
                p_buf = torch.from_numpy(raw_exps[int(e_id)].copy()).pin_memory()
                pinned_slots.append(p_buf)
                ptrs.append(p_buf.data_ptr())
        ptr_table_gpu = torch.tensor(ptrs, device=dev, dtype=torch.int64)
        out_moe_ptr = torch.empty((top_k, N_out), device=dev, dtype=torch.float32)
        moe_batched_gemv_gguf(None, x1_f32, None, out_moe_ptr, qt, N_out, K_moe, top_k, 0, ptr_table=ptr_table_gpu)
        ma_p, cos_p = check_accuracy(f"MoE-ptr_table {qt.name} (4 VRAM + 4 PinnedRAM)", out_moe_ptr, ref_moe_b1)

        # 2E. CUDAGraph capture & replay of Top-8 VRAM MoE GEMV + GB/s
        t_moe_us = bench_graph_us(
            lambda: moe_batched_gemv_gguf(w_exps_gpu, x1_f32, expert_ids_gpu, out_moe_vram, qt, N_out, K_moe, top_k, stride)
        )
        moe_bytes = top_k * stride + K_moe * 4 + top_k * N_out * 4
        moe_gbs = (moe_bytes / 1e9) / (t_moe_us / 1e6)
        print(
            f"  [PASS] Top-8 MoE {qt.name:<6s} | VRAM cos={cos_v:.7f} | MixedPtr(4V+4Pin) cos={cos_p:.7f} "
            f"| {t_moe_us:>6.2f} us ({moe_gbs:>5.1f} GB/s)"
        )
        del w_exps_gpu, ref_w8, pinned_slots

    # ========================================================================
    # 3. WAVE 4: 1-Cycle Hardware __dp4a Q8_1 vs OLD FP32 Scalar ([2048, 2048] T=1 & T=4 + W4_G32)
    # ========================================================================
    print("\n=== 3. WAVE 4: Hardware __dp4a Q8_1 vs OLD Scalar ([2048, 2048] B=1 & T=4 + W4_G32) ===")
    x1_q8 = quantize_x_q8_1(x1_f32)
    x4_q8 = quantize_x_q8_1(x4_f32)
    t_q8_us = bench_graph_us(lambda: quantize_x_q8_1(x1_bf16, x1_q8))
    print(f"  [BENCH] quantize_x_q8_1 (K=2048 BF16 -> Q8_1): {t_q8_us:.2f} us")
    print(
        f"  {'Type':<8s} | {'cos (T=1)':>9s} | {'cos (T=4)':>9s} | {'OLD us':>8s} | {'NEW us':>8s} | "
        f"{'Speedup':>8s} | {'OLD GB/s':>9s} | {'NEW GB/s':>9s}"
    )
    print("  " + "-" * 88)

    dp4a_types = [
        QType.IQ2_S,
        QType.IQ3_XXS,
        QType.IQ3_S,
        QType.Q4_K,
        QType.Q5_K,
        QType.Q6_K,
        QType.Q8_0,
    ]
    for qt in dp4a_types:
        raw_2k = make_valid_gguf_blocks(qt, 2048, 2048, rng)
        w_ref_2k = torch.from_numpy(ref_dequant_f32(raw_2k, qt)).to(dev)
        w_gpu_2k = torch.from_numpy(raw_2k).to(dev).contiguous()

        out_old = torch.empty((2048,), device=dev, dtype=torch.float32)
        out_new = torch.empty((2048,), device=dev, dtype=torch.float32)
        out_new_bf = torch.empty((2048,), device=dev, dtype=torch.bfloat16)
        out4_new = torch.empty((4, 2048), device=dev, dtype=torch.float32)

        # Verify pre-quantized gemv_gguf_q8_1 (T=1 FP32, T=1 BF16, T=4 FP32) + use_dp4a=True wrapper
        gemv_gguf_q8_1(w_gpu_2k, x1_q8, out_new, qt, 2048, 2048)
        ref1 = w_ref_2k @ x1_f32
        _, cos_t1 = check_accuracy(f"dp4a {qt.name} [2048,2048] T=1", out_new, ref1, max_abs_tol=1e9, min_cos=0.9995)

        gemv_gguf(w_gpu_2k, x1_bf16, out_new_bf, qt, 2048, 2048, use_dp4a=True)
        check_accuracy(f"dp4a {qt.name} [2048,2048] T=1 BF16", out_new_bf, ref1, max_abs_tol=1e9, min_cos=0.9995)

        gemv_gguf_q8_1(w_gpu_2k, x4_q8, out4_new, qt, 2048, 2048)
        ref4 = x4_f32 @ w_ref_2k.t()
        _, cos_t4 = check_accuracy(f"dp4a {qt.name} [2048,2048] T=4", out4_new, ref4, max_abs_tol=1e9, min_cos=0.9995)

        t_old_us = bench_graph_us(lambda: gemv_gguf(w_gpu_2k, x1_f32, out_old, qt, 2048, 2048, use_dp4a=False))
        t_new_us = bench_graph_us(lambda: gemv_gguf_q8_1(w_gpu_2k, x1_q8, out_new, qt, 2048, 2048))
        nbytes_old = w_gpu_2k.numel() + x1_f32.numel() * 4 + out_old.numel() * 4
        nbytes_new = w_gpu_2k.numel() + x1_q8.numel() + out_new.numel() * 4
        gb_old = (nbytes_old / 1e9) / (t_old_us / 1e6)
        gb_new = (nbytes_new / 1e9) / (t_new_us / 1e6)
        spd = t_old_us / t_new_us
        print(
            f"  {qt.name:<8s} | {cos_t1:>9.6f} | {cos_t4:>9.6f} | {t_old_us:>8.2f} | {t_new_us:>8.2f} | "
            f"{spd:>7.2f}x | {gb_old:>9.1f} | {gb_new:>9.1f}"
        )
        del w_ref_2k, w_gpu_2k

    # BONUS: W4_G32 Symmetric INT4 Group-32 __dp4a
    w_hc_f32 = torch.randn((2048, 2048), device=dev, dtype=torch.float32) * 0.05
    w4_q4, w4_sc = quantize_w4_g32(w_hc_f32)
    # Exact dequantized W4_G32 reference
    lo = (w4_q4 & 0x0F).to(torch.float32) - 8.0
    hi = ((w4_q4 >> 4) & 0x0F).to(torch.float32) - 8.0
    w4_deq = (torch.cat([lo.view(2048, 64, 16), hi.view(2048, 64, 16)], dim=-1) * w4_sc.float().unsqueeze(-1)).reshape(2048, 2048)

    out_w4_1 = torch.empty((2048,), device=dev, dtype=torch.float32)
    out_w4_4 = torch.empty((4, 2048), device=dev, dtype=torch.float32)
    gemv_w4_g32_dp4a(w4_q4, w4_sc, x1_q8, out_w4_1, 2048, 2048)
    gemv_w4_g32_dp4a(w4_q4, w4_sc, x4_q8, out_w4_4, 2048, 2048)
    _, cos_w4_1 = check_accuracy("W4_G32 dp4a [2048,2048] T=1", out_w4_1, w4_deq @ x1_f32, max_abs_tol=1e9, min_cos=0.9995)
    _, cos_w4_4 = check_accuracy("W4_G32 dp4a [2048,2048] T=4", out_w4_4, x4_f32 @ w4_deq.t(), max_abs_tol=1e9, min_cos=0.9995)
    t_w4_us = bench_graph_us(lambda: gemv_w4_g32_dp4a(w4_q4, w4_sc, x1_q8, out_w4_1, 2048, 2048))
    w4_bytes = w4_q4.numel() + w4_sc.numel() * 2 + x1_q8.numel() + out_w4_1.numel() * 4
    w4_gbs = (w4_bytes / 1e9) / (t_w4_us / 1e6)
    print(
        f"  {'W4_G32':<8s} | {cos_w4_1:>9.6f} | {cos_w4_4:>9.6f} | {'--':>8s} | {t_w4_us:>8.2f} | "
        f"{'--':>8s} | {'--':>9s} | {w4_gbs:>9.1f}"
    )
    del w_hc_f32, w4_q4, w4_sc, w4_deq

    # ========================================================================
    # 4. WAVE 4: Top-8 Batched MoE __dp4a Q8_1 (3D VRAM + Mixed ptr_table + T=4 + CUDAGraph)
    # ========================================================================
    print("\n=== 4. WAVE 4: Top-8 Batched MoE __dp4a Q8_1 (N_out=512, K=2048, VRAM + Mixed ptr_table) ===")
    print(
        f"  {'Type':<8s} | {'VRAM cos':>9s} | {'MixPtr cos':>10s} | {'T=4 cos':>9s} | "
        f"{'OLD us':>8s} | {'NEW us':>8s} | {'Speedup':>8s} | {'NEW GB/s':>9s}"
    )
    print("  " + "-" * 90)
    x_per_exp = torch.randn((top_k, K_moe), device=dev, dtype=torch.float32)
    x_per_q8 = quantize_x_q8_1(x_per_exp)
    x_t4_per = torch.randn((4, top_k, K_moe), device=dev, dtype=torch.float32)
    x_t4_per_q8 = quantize_x_q8_1(x_t4_per)

    for qt in dp4a_types:
        rb = row_bytes_for_type(qt, K_moe)
        stride = N_out * rb
        raw_exps = make_valid_gguf_blocks(qt, n_experts * N_out, K_moe, rng).reshape(n_experts, N_out, rb)
        w_exps_gpu = torch.from_numpy(raw_exps).to(dev).contiguous()
        ref_w8 = torch.stack(
            [torch.from_numpy(ref_dequant_f32(raw_exps[e], qt)).to(dev) for e in expert_ids_cpu],
            dim=0,
        )

        # 4A. Broadcast T=1
        out_v = torch.empty((top_k, N_out), device=dev, dtype=torch.float32)
        moe_batched_gemv_gguf_q8_1(w_exps_gpu, x1_q8, expert_ids_gpu, out_v, qt, N_out, K_moe, top_k, stride)
        ref_b1 = torch.einsum("enk,k->en", ref_w8, x1_f32)
        _, cos_v = check_accuracy(f"MoE dp4a {qt.name} VRAM", out_v, ref_b1, max_abs_tol=1e9, min_cos=0.9995)

        # 4B. Per-expert T=1 (down_proj pattern!)
        out_p1 = torch.empty((top_k, N_out), device=dev, dtype=torch.float32)
        moe_batched_gemv_gguf_q8_1(w_exps_gpu, x_per_q8, expert_ids_gpu, out_p1, qt, N_out, K_moe, top_k, stride)
        check_accuracy(f"MoE dp4a {qt.name} per-exp", out_p1, torch.einsum("enk,ek->en", ref_w8, x_per_exp), max_abs_tol=1e9, min_cos=0.9995)

        # 4C. Per-expert T=4 (MTP!)
        out_t4 = torch.empty((4, top_k, N_out), device=dev, dtype=torch.float32)
        moe_batched_gemv_gguf_q8_1(w_exps_gpu, x_t4_per_q8, expert_ids_gpu, out_t4, qt, N_out, K_moe, top_k, stride)
        _, cos_t4 = check_accuracy(f"MoE dp4a {qt.name} T=4", out_t4, torch.einsum("enk,tek->ten", ref_w8, x_t4_per), max_abs_tol=1e9, min_cos=0.9995)

        # 4D. Mixed 4 VRAM + 4 PinnedRAM ptr_table
        pinned_slots = []
        ptrs = []
        for s_idx, e_id in enumerate(expert_ids_cpu):
            if s_idx < 4:
                ptrs.append(w_exps_gpu[int(e_id)].data_ptr())
            else:
                p_buf = torch.from_numpy(raw_exps[int(e_id)].copy()).pin_memory()
                pinned_slots.append(p_buf)
                ptrs.append(p_buf.data_ptr())
        ptr_table_gpu = torch.tensor(ptrs, device=dev, dtype=torch.int64)
        out_mix = torch.empty((top_k, N_out), device=dev, dtype=torch.float32)
        moe_batched_gemv_gguf(None, x1_f32, None, out_mix, qt, N_out, K_moe, top_k, 0, ptr_table=ptr_table_gpu, use_dp4a=True)
        _, cos_m = check_accuracy(f"MoE dp4a {qt.name} MixPtr", out_mix, ref_b1, max_abs_tol=1e9, min_cos=0.9995)

        # 4E. CUDAGraph OLD vs NEW benchmark
        t_old_m = bench_graph_us(
            lambda: moe_batched_gemv_gguf(w_exps_gpu, x1_f32, expert_ids_gpu, out_v, qt, N_out, K_moe, top_k, stride, use_dp4a=False)
        )
        t_new_m = bench_graph_us(
            lambda: moe_batched_gemv_gguf_q8_1(w_exps_gpu, x1_q8, expert_ids_gpu, out_v, qt, N_out, K_moe, top_k, stride)
        )
        moe_bytes = top_k * stride + x1_q8.numel() + top_k * N_out * 4
        moe_gbs = (moe_bytes / 1e9) / (t_new_m / 1e6)
        print(
            f"  {qt.name:<8s} | {cos_v:>9.6f} | {cos_m:>10.6f} | {cos_t4:>9.6f} | "
            f"{t_old_m:>8.2f} | {t_new_m:>8.2f} | {t_old_m/t_new_m:>7.2f}x | {moe_gbs:>9.1f}"
        )
        del w_exps_gpu, ref_w8, pinned_slots

    print("\nALL 15 GGUF QUANT TYPES + WAVE 4 __DP4A Q8_1 + W4_G32 + TOP-8 MOE + CUDAGRAPH TESTS PASSED!")


if __name__ == "__main__":
    main()
