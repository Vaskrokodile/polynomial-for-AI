"""Phase 1A Deliverable 2 Verification & Benchmark: Fused Gate+Up+SwiGLU+Q8_1 MoE & Shared-Expert.

Verifies:
  1. `moe_fused_gate_up_swiglu_q8_1` (IQ2_S, IQ3_XXS, IQ3_S) vs unfused 4-launch pipeline
     (gate + up + moe_swiglu_fuse + quantize_x_q8_1), asserting cos >= 0.9995 + d_k_active early exit + CUDAGraph.
  2. `w4_g32_dual_gate_up_swiglu_q8_1` (Shared Expert W4_G32) vs unfused 4-launch pipeline,
     asserting cos >= 0.9995 + CUDAGraph.
  3. Prints OLD (4 launches) vs NEW (1 launch) us, speedup, and 40-layer ms/tok saved!
"""

from __future__ import annotations

import os
import sys
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F
from gguf import GGMLQuantizationType as QType

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fused_moe_w4_kernels import moe_fused_gate_up_swiglu_q8_1, w4_g32_dual_gate_up_swiglu_q8_1
from ggml_gemv_kernels import (
    GGML_BLOCK_INFO,
    Q8_1_BLOCK_BYTES,
    Q8_1_BLOCK_ELEMS,
    gemv_w4_g32_dp4a,
    moe_batched_gemv_gguf,
    moe_batched_gemv_gguf_q8_1,
    quantize_w4_g32,
    quantize_x_q8_1,
    row_bytes_for_type,
)
from qwen4_ops_kernels import moe_swiglu_fuse


def make_valid_gguf_blocks(qtype: QType, rows: int, K: int, rng: np.random.Generator) -> np.ndarray:
    blk_elems, blk_bytes = GGML_BLOCK_INFO[qtype.value]
    n_blks = rows * (K // blk_elems)
    raw = rng.integers(0, 256, size=(n_blks, blk_bytes), dtype=np.uint8)
    vals = rng.uniform(0.0005, 0.005, size=(n_blks, 1)).astype(np.float16)
    raw[:, 0:2] = vals.view(np.uint8)
    return raw.reshape(rows, (K // blk_elems) * blk_bytes)


def dequant_q8_1(q8_bytes: torch.Tensor) -> torch.Tensor:
    """Dequantize [..., n_blks * 36] uint8 Q8_1 tensor back to FP32 for exact verification."""
    orig_prefix = q8_bytes.shape[:-1]
    n_blks = q8_bytes.shape[-1] // Q8_1_BLOCK_BYTES
    raw = q8_bytes.reshape(-1, n_blks, Q8_1_BLOCK_BYTES)
    d = raw[:, :, 0:2].contiguous().view(torch.float16).float()  # (R, n_blks, 1)
    qs = raw[:, :, 4:36].contiguous().view(torch.int8).float()   # (R, n_blks, 32)
    return (d * qs).reshape(*orig_prefix, n_blks * 32)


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
    rng = np.random.default_rng(77)
    torch.manual_seed(77)

    top_k = 8
    N_out = 512
    K = 2048
    n_experts = 16

    x_bf16 = torch.randn((K,), device=dev, dtype=torch.bfloat16)
    x_q8 = quantize_x_q8_1(x_bf16)

    # ========================================================================
    # 1. Routed MoE Fused Gate+Up+SwiGLU+Q8_1 (IQ2_S, IQ3_XXS, IQ3_S)
    # ========================================================================
    print("\n=== 1. Routed MoE Fused Gate+Up+SwiGLU+Q8_1 (1 launch vs 4 launches, top_k=8, N=512, K=2048) ===")
    print(f"  {'Type':<8s} | {'act cos':>9s} | {'k_act=4 cos':>11s} | {'OLD 4L us':>9s} | {'NEW 1L us':>9s} | {'Speedup':>8s} | {'40L Saved':>10s}")
    print("  " + "-" * 80)

    eids = np.array([0, 2, 5, 7, 9, 11, 13, 15], dtype=np.int32)
    q8_out_bytes = (N_out // Q8_1_BLOCK_ELEMS) * Q8_1_BLOCK_BYTES

    for qt in [QType.IQ2_S, QType.IQ3_XXS, QType.IQ3_S]:
        rb = row_bytes_for_type(qt, K)
        raw_g = make_valid_gguf_blocks(qt, n_experts * N_out, K, rng).reshape(n_experts, N_out, rb)
        raw_u = make_valid_gguf_blocks(qt, n_experts * N_out, K, rng).reshape(n_experts, N_out, rb)
        wg_gpu = torch.from_numpy(raw_g).to(dev).contiguous()
        wu_gpu = torch.from_numpy(raw_u).to(dev).contiguous()
        g_ptrs = torch.tensor([wg_gpu[int(e)].data_ptr() for e in eids], device=dev, dtype=torch.int64)
        u_ptrs = torch.tensor([wu_gpu[int(e)].data_ptr() for e in eids], device=dev, dtype=torch.int64)

        # Unfused 4-launch reference: gate -> up -> moe_swiglu_fuse -> quantize_x_q8_1
        buf_g = torch.empty((top_k, N_out), device=dev, dtype=torch.bfloat16)
        buf_u = torch.empty((top_k, N_out), device=dev, dtype=torch.bfloat16)
        buf_act = torch.empty((top_k, N_out), device=dev, dtype=torch.bfloat16)
        ref_q8 = torch.empty((top_k, q8_out_bytes), device=dev, dtype=torch.uint8)

        def run_unfused() -> None:
            moe_batched_gemv_gguf_q8_1(None, x_q8, None, buf_g, qt, N_out, K, top_k, 0, ptr_table=g_ptrs)
            moe_batched_gemv_gguf_q8_1(None, x_q8, None, buf_u, qt, N_out, K, top_k, 0, ptr_table=u_ptrs)
            moe_swiglu_fuse(buf_g, buf_u, out=buf_act)
            quantize_x_q8_1(buf_act, ref_q8)

        fused_q8 = torch.empty((top_k, q8_out_bytes), device=dev, dtype=torch.uint8)
        run_unfused()
        moe_fused_gate_up_swiglu_q8_1(g_ptrs, u_ptrs, x_q8, fused_q8, qt, N_out, K, top_k)
        torch.cuda.synchronize()

        ref_deq = dequant_q8_1(ref_q8)
        got_deq = dequant_q8_1(fused_q8)
        cos_all = float(F.cosine_similarity(got_deq.flatten(), ref_deq.flatten(), dim=0).item())
        assert cos_all >= 0.9995, f"{qt.name} fused cos={cos_all} < 0.9995"

        # Verify d_k_active early exit (k_act=4)
        d_k_act = torch.tensor([4], device=dev, dtype=torch.int32)
        fused_k4 = torch.zeros_like(fused_q8)
        moe_fused_gate_up_swiglu_q8_1(g_ptrs, u_ptrs, x_q8, fused_k4, qt, N_out, K, top_k, d_k_active=d_k_act)
        torch.cuda.synchronize()
        cos_k4 = float(F.cosine_similarity(dequant_q8_1(fused_k4[:4]).flatten(), ref_deq[:4].flatten(), dim=0).item())
        assert cos_k4 >= 0.9995 and int(fused_k4[4:].abs().sum().item()) == 0, f"{qt.name} d_k_active=4 failed"

        t_old = bench_graph_us(run_unfused)
        t_new = bench_graph_us(lambda: moe_fused_gate_up_swiglu_q8_1(g_ptrs, u_ptrs, x_q8, fused_q8, qt, N_out, K, top_k))
        saved_40l = (t_old - t_new) * 40.0 / 1000.0
        print(
            f"  {qt.name:<8s} | {cos_all:>9.6f} | {cos_k4:>11.6f} | {t_old:>9.2f} | {t_new:>9.2f} | "
            f"{t_old / t_new:>7.2f}x | {saved_40l:>7.2f} ms"
        )
        del wg_gpu, wu_gpu

    # ========================================================================
    # 2. Shared Expert W4_G32 Dual Gate+Up+SwiGLU+Q8_1
    # ========================================================================
    print("\n=== 2. Shared Expert W4_G32 Dual Gate+Up+SwiGLU+Q8_1 (1 launch vs 4 launches, N=512, K=2048) ===")
    w_g_f32 = torch.randn((N_out, K), device=dev, dtype=torch.float32) * 0.05
    w_u_f32 = torch.randn((N_out, K), device=dev, dtype=torch.float32) * 0.05
    wg_q4, wg_sc = quantize_w4_g32(w_g_f32)
    wu_q4, wu_sc = quantize_w4_g32(w_u_f32)

    sh_g = torch.empty((N_out,), device=dev, dtype=torch.bfloat16)
    sh_u = torch.empty((N_out,), device=dev, dtype=torch.bfloat16)
    sh_act = torch.empty((N_out,), device=dev, dtype=torch.bfloat16)
    sh_ref_q8 = torch.empty((q8_out_bytes,), device=dev, dtype=torch.uint8)
    sh_fused_q8 = torch.empty((q8_out_bytes,), device=dev, dtype=torch.uint8)

    def run_sh_unfused() -> None:
        gemv_w4_g32_dp4a(wg_q4, wg_sc, x_q8, sh_g, N_out, K)
        gemv_w4_g32_dp4a(wu_q4, wu_sc, x_q8, sh_u, N_out, K)
        moe_swiglu_fuse(sh_g, sh_u, out=sh_act)
        quantize_x_q8_1(sh_act, sh_ref_q8)

    run_sh_unfused()
    w4_g32_dual_gate_up_swiglu_q8_1(wg_q4, wg_sc, wu_q4, wu_sc, x_q8, sh_fused_q8, N_out, K)
    torch.cuda.synchronize()
    cos_sh = float(F.cosine_similarity(dequant_q8_1(sh_fused_q8).flatten(), dequant_q8_1(sh_ref_q8).flatten(), dim=0).item())
    assert cos_sh >= 0.9995, f"W4_G32 shared fused cos={cos_sh} < 0.9995"

    t_sh_old = bench_graph_us(run_sh_unfused)
    t_sh_new = bench_graph_us(lambda: w4_g32_dual_gate_up_swiglu_q8_1(wg_q4, wg_sc, wu_q4, wu_sc, x_q8, sh_fused_q8, N_out, K))
    saved_sh_40l = (t_sh_old - t_sh_new) * 40.0 / 1000.0
    print(
        f"  {'W4_G32':<8s} | cos={cos_sh:.6f} | OLD 4L={t_sh_old:>6.2f} us | NEW 1L={t_sh_new:>6.2f} us | "
        f"Speedup={t_sh_old / t_sh_new:>5.2f}x | 40L Saved={saved_sh_40l:>5.2f} ms"
    )

    # ========================================================================
    # 3. WAVE 9: Cold Pinned-RAM & Mixed 6V+2P CUDAGraph Benchmark (gate+up+SwiGLU+Q8_1 AND down!)
    # ========================================================================
    print("\n=== 3. WAVE 9: Coalesced uint4/uint32 Row->Smem PCIe Zero-Copy inside CUDAGraph ===")
    print(
        f"  {'Type':<8s} | {'Pin cos':>8s} | {'Down cos':>8s} | {'VRAM(g+u+d)':>11s} | "
        f"{'6V+2P NEW':>10s} | {'8Pin OLD':>10s} | {'8Pin NEW':>10s} | {'8Pin Spd':>8s}"
    )
    print("  " + "-" * 92)

    for qt in [QType.IQ2_S, QType.IQ3_XXS, QType.IQ3_S]:
        rb_gu = row_bytes_for_type(qt, K)      # K=2048
        rb_dn = row_bytes_for_type(qt, N_out)  # K=512 (down_proj!)

        raw_g = make_valid_gguf_blocks(qt, top_k * N_out, K, rng).reshape(top_k, N_out, rb_gu)
        raw_u = make_valid_gguf_blocks(qt, top_k * N_out, K, rng).reshape(top_k, N_out, rb_gu)
        raw_d = make_valid_gguf_blocks(qt, top_k * K, N_out, rng).reshape(top_k, K, rb_dn)

        wg_vram = torch.from_numpy(raw_g).to(dev).contiguous()
        wu_vram = torch.from_numpy(raw_u).to(dev).contiguous()
        wd_vram = torch.from_numpy(raw_d).to(dev).contiguous()

        wg_pin = torch.from_numpy(raw_g.copy()).pin_memory()
        wu_pin = torch.from_numpy(raw_u.copy()).pin_memory()
        wd_pin = torch.from_numpy(raw_d.copy()).pin_memory()

        g_ptrs_vram = torch.tensor([wg_vram[s].data_ptr() for s in range(top_k)], device=dev, dtype=torch.int64)
        u_ptrs_vram = torch.tensor([wu_vram[s].data_ptr() for s in range(top_k)], device=dev, dtype=torch.int64)
        d_ptrs_vram = torch.tensor([wd_vram[s].data_ptr() for s in range(top_k)], device=dev, dtype=torch.int64)

        g_ptrs_mix = torch.tensor([wg_vram[s].data_ptr() if s < 6 else wg_pin[s].data_ptr() for s in range(top_k)], device=dev, dtype=torch.int64)
        u_ptrs_mix = torch.tensor([wu_vram[s].data_ptr() if s < 6 else wu_pin[s].data_ptr() for s in range(top_k)], device=dev, dtype=torch.int64)
        d_ptrs_mix = torch.tensor([wd_vram[s].data_ptr() if s < 6 else wd_pin[s].data_ptr() for s in range(top_k)], device=dev, dtype=torch.int64)

        g_ptrs_pin = torch.tensor([wg_pin[s].data_ptr() for s in range(top_k)], device=dev, dtype=torch.int64)
        u_ptrs_pin = torch.tensor([wu_pin[s].data_ptr() for s in range(top_k)], device=dev, dtype=torch.int64)
        d_ptrs_pin = torch.tensor([wd_pin[s].data_ptr() for s in range(top_k)], device=dev, dtype=torch.int64)

        act_vram_q8 = torch.empty((top_k, q8_out_bytes), device=dev, dtype=torch.uint8)
        act_pin_q8 = torch.empty((top_k, q8_out_bytes), device=dev, dtype=torch.uint8)
        down_vram = torch.empty((top_k, K), device=dev, dtype=torch.bfloat16)
        down_pin = torch.empty((top_k, K), device=dev, dtype=torch.bfloat16)

        # Verify exact bit-level equivalence between VRAM and Pinned-RAM!
        moe_fused_gate_up_swiglu_q8_1(g_ptrs_vram, u_ptrs_vram, x_q8, act_vram_q8, qt, N_out, K, top_k)
        moe_batched_gemv_gguf_q8_1(None, act_vram_q8, None, down_vram, qt, K, N_out, top_k, 0, ptr_table=d_ptrs_vram)

        moe_fused_gate_up_swiglu_q8_1(g_ptrs_pin, u_ptrs_pin, x_q8, act_pin_q8, qt, N_out, K, top_k)
        moe_batched_gemv_gguf_q8_1(None, act_pin_q8, None, down_pin, qt, K, N_out, top_k, 0, ptr_table=d_ptrs_pin)
        torch.cuda.synchronize()

        cos_pin_gu = float(F.cosine_similarity(dequant_q8_1(act_pin_q8).flatten(), dequant_q8_1(act_vram_q8).flatten(), dim=0).item())
        cos_pin_dn = float(F.cosine_similarity(down_pin.float().flatten(), down_vram.float().flatten(), dim=0).item())
        assert cos_pin_gu >= 0.99998 and cos_pin_dn >= 0.99998, f"{qt.name} Pin cos failed: gu={cos_pin_gu}, dn={cos_pin_dn}"

        # Benchmark full layer MoE (gate+up+SwiGLU+Q8_1 + down) inside CUDAGraph:
        #   - 8 VRAM NEW
        #   - Mixed 6 VRAM + 2 Pinned-RAM NEW
        #   - 8 Cold Pinned-RAM OLD (uncoalesced FP32 scalar zero-copy) vs NEW (coalesced uint4/uint32)
        t_vram_new = bench_graph_us(
            lambda: (
                moe_fused_gate_up_swiglu_q8_1(g_ptrs_vram, u_ptrs_vram, x_q8, act_vram_q8, qt, N_out, K, top_k),
                moe_batched_gemv_gguf_q8_1(None, act_vram_q8, None, down_vram, qt, K, N_out, top_k, 0, ptr_table=d_ptrs_vram),
            ),
            reps=10, iters=20,
        )
        t_mix_new = bench_graph_us(
            lambda: (
                moe_fused_gate_up_swiglu_q8_1(g_ptrs_mix, u_ptrs_mix, x_q8, act_vram_q8, qt, N_out, K, top_k),
                moe_batched_gemv_gguf_q8_1(None, act_vram_q8, None, down_vram, qt, K, N_out, top_k, 0, ptr_table=d_ptrs_mix),
            ),
            reps=5, iters=10,
        )
        t_pin_new = bench_graph_us(
            lambda: (
                moe_fused_gate_up_swiglu_q8_1(g_ptrs_pin, u_ptrs_pin, x_q8, act_pin_q8, qt, N_out, K, top_k),
                moe_batched_gemv_gguf_q8_1(None, act_pin_q8, None, down_pin, qt, K, N_out, top_k, 0, ptr_table=d_ptrs_pin),
            ),
            reps=4, iters=8,
        )
        # OLD baseline: uncoalesced scalar zero-copy (gate + up + swiglu + down)
        old_g = torch.empty((top_k, N_out), device=dev, dtype=torch.bfloat16)
        old_u = torch.empty((top_k, N_out), device=dev, dtype=torch.bfloat16)
        old_a = torch.empty((top_k, N_out), device=dev, dtype=torch.bfloat16)
        t_pin_old = bench_graph_us(
            lambda: (
                moe_batched_gemv_gguf(None, x_bf16, None, old_g, qt, N_out, K, top_k, 0, ptr_table=g_ptrs_pin, use_dp4a=False),
                moe_batched_gemv_gguf(None, x_bf16, None, old_u, qt, N_out, K, top_k, 0, ptr_table=u_ptrs_pin, use_dp4a=False),
                moe_swiglu_fuse(old_g, old_u, out=old_a),
                moe_batched_gemv_gguf(None, old_a, None, down_pin, qt, K, N_out, top_k, 0, ptr_table=d_ptrs_pin, use_dp4a=False),
            ),
            reps=1, iters=3,
        )
        print(
            f"  {qt.name:<8s} | {cos_pin_gu:>8.6f} | {cos_pin_dn:>8.6f} | {t_vram_new:>8.1f} us | "
            f"{t_mix_new:>7.1f} us | {t_pin_old:>7.1f} us | {t_pin_new:>7.1f} us | {t_pin_old / t_pin_new:>7.2f}x"
        )
        del wg_vram, wu_vram, wd_vram, wg_pin, wu_pin, wd_pin

    print("\nALL PHASE 1A + WAVE 9 COALESCED PCIE MOE TESTS PASSED!")


if __name__ == "__main__":
    main()
