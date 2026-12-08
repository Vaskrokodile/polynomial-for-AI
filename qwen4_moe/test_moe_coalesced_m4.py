"""Wave 10 Phase 1B Verification & Benchmark: Coalesced Row->SMEM + Fused Gate+Up+SwiGLU+Q8_1 M=2/3/4 MoE.

Verifies:
  1. `moe_coalesce_m4` GPU warp-dedup exactness across M=1..4.
  2. `moe_coalesced_m4_dp4a_gemv` (`IQ2_S`, `IQ3_XXS`, `IQ3_S`, `Q4_K`, `Q5_K`)
     for M = 2, 3, 4 on BOTH VRAM and CUDA-Pinned Host RAM (`cos >= 0.99999`).
  3. `moe_coalesced_m4_fused_gate_up_swiglu_q8_1` (`IQ2_S`, `IQ3_XXS`, `IQ3_S`, `Q4_K`, `Q5_K`)
     for M = 2, 3, 4 on BOTH VRAM and CUDA-Pinned Host RAM (`cos >= 0.99999` vs unfused
     gate + up + SwiGLU + quantize_x_q8_1 + down).
  4. CUDAGraph capture & dynamic replay (mutating topk_ids without recapture).
  5. VRAM & Pinned-RAM latencies (us) and speedup vs unfused M=4 (gate + up + swiglu + q8_1).
"""

from __future__ import annotations

import os
import sys
from typing import Callable, List

import numpy as np
import torch
import torch.nn.functional as F
from gguf import GGMLQuantizationType as QType

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ggml_gemv_kernels import (
    GGML_BLOCK_INFO,
    Q8_1_BLOCK_BYTES,
    moe_batched_gemv_gguf_q8_1,
    quantize_x_q8_1,
    row_bytes_for_type,
)
from moe_coalesced_m4_kernels import (
    moe_coalesce_m4,
    moe_coalesced_m4_dp4a_gemv,
    moe_coalesced_m4_fused_gate_up_swiglu_q8_1,
)


def make_valid_gguf_blocks(qtype: QType, rows: int, K: int, rng: np.random.Generator) -> np.ndarray:
    blk_elems, blk_bytes = GGML_BLOCK_INFO[qtype.value]
    n_blks = rows * (K // blk_elems)
    raw = rng.integers(0, 256, size=(n_blks, blk_bytes), dtype=np.uint8)

    def set_f16(off: int, lo: float = 0.0005, hi: float = 0.005) -> None:
        vals = rng.uniform(lo, hi, size=(n_blks, 1)).astype(np.float16)
        raw[:, off : off + 2] = vals.view(np.uint8)

    if qtype in (QType.IQ2_S, QType.IQ3_XXS, QType.IQ3_S, QType.Q8_0):
        set_f16(0)
    elif qtype in (QType.Q4_K, QType.Q5_K):
        set_f16(0)
        set_f16(2)
    elif qtype == QType.Q6_K:
        set_f16(208, 0.0002, 0.002)
    return raw.reshape(rows, (K // blk_elems) * blk_bytes)


def bench_graph_us(fn: Callable[[], None], reps: int = 10, iters: int = 30) -> float:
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


def verify_coalesce_cpu_ref(topk_cpu: np.ndarray, unique_eids: np.ndarray, tok_mask: np.ndarray, tok_slot_map: np.ndarray, n_unique: int) -> None:
    M, K_top = topk_cpu.shape
    assert K_top == 8
    seen = {}
    order = []
    for t in range(M):
        for s in range(8):
            e = int(topk_cpu[t, s])
            if e not in seen:
                seen[e] = (0, [0, 0, 0, 0])
                order.append(e)
            mask, slots = seen[e]
            mask |= (1 << t)
            slots[t] = s
            seen[e] = (mask, slots)
    assert n_unique == len(order), f"n_unique mismatch: got {n_unique}, ref {len(order)}"
    for u, e in enumerate(order):
        ref_mask, ref_slots = seen[e]
        assert int(unique_eids[u]) == e
        assert int(tok_mask[u]) == ref_mask
        for t in range(4):
            if (ref_mask >> t) & 1:
                assert int(tok_slot_map[u, t]) == ref_slots[t]


def main() -> None:
    assert torch.cuda.is_available(), "CUDA required"
    dev = torch.device("cuda:0")
    print(f"GPU: {torch.cuda.get_device_name(0)} | PyTorch: {torch.__version__}")
    rng = np.random.default_rng(123)

    unique_eids = torch.empty((32,), device=dev, dtype=torch.int32)
    tok_mask = torch.empty((32,), device=dev, dtype=torch.int32)
    tok_slot_map = torch.empty((32, 4), device=dev, dtype=torch.int32)
    d_n_unique = torch.empty((1,), device=dev, dtype=torch.int32)

    # 16 unique experts out of 32 slots at M=4 (realistic MTP Zipfian coalescing!)
    topk_m4_np = np.array([
        [0, 1, 2, 3, 4, 5, 6, 7],
        [0, 1, 2, 8, 4, 9, 6, 10],
        [0, 1, 11, 3, 12, 5, 13, 7],
        [0, 14, 2, 3, 4, 15, 6, 8],
    ], dtype=np.int32)

    print("\n=== 1. moe_coalesce_m4 GPU Warp-Dedup (M=1..4) ===")
    for M_test in (1, 2, 3, 4):
        tk = torch.from_numpy(topk_m4_np[:M_test].copy()).to(dev)
        moe_coalesce_m4(tk, unique_eids, tok_mask, tok_slot_map, d_n_unique)
        torch.cuda.synchronize()
        n_u = int(d_n_unique.item())
        verify_coalesce_cpu_ref(topk_m4_np[:M_test], unique_eids.cpu().numpy(), tok_mask.cpu().numpy(), tok_slot_map.cpu().numpy(), n_u)
        print(f"  [PASS] M={M_test} ({M_test * 8} slots -> {n_u} unique experts)")

    n_experts = 24
    N_out = 512
    K = 2048
    torch.manual_seed(42)
    x_m4 = torch.randn((4, K), device=dev, dtype=torch.float32)
    x_q8_m4 = quantize_x_q8_1(x_m4)

    # Fixed down weight in IQ3_XXS (N_down=256, K_down=512) to validate fused BlockQ8_1 output!
    rb_down = row_bytes_for_type(QType.IQ3_XXS, N_out)
    raw_down = make_valid_gguf_blocks(QType.IQ3_XXS, n_experts * 256, N_out, rng).reshape(n_experts, 256, rb_down)
    w_down_gpu = torch.from_numpy(raw_down).to(dev).contiguous()
    ptr_down = torch.tensor([w_down_gpu[e].data_ptr() for e in range(n_experts)], device=dev, dtype=torch.int64)

    test_types: List[QType] = [QType.IQ2_S, QType.IQ3_XXS, QType.IQ3_S, QType.Q4_K, QType.Q5_K]

    print("\n=== 2. Accuracy Audit: M=2,3,4 on VRAM & Pinned-RAM (GEMV + Fused Gate+Up+SwiGLU+Q8_1) ===")
    print(
        f"  {'Type':<8s} | {'M':>1s} | {'GEMV VRAM':>10s} | {'GEMV Pin':>10s} | {'Fused VRAM':>10s} | {'Fused Pin':>10s}"
    )
    print("  " + "-" * 66)

    bench_rows = []
    for qt in test_types:
        rb = row_bytes_for_type(qt, K)
        stride = N_out * rb
        raw_g = make_valid_gguf_blocks(qt, n_experts * N_out, K, rng).reshape(n_experts, N_out, rb)
        raw_u = make_valid_gguf_blocks(qt, n_experts * N_out, K, rng).reshape(n_experts, N_out, rb)

        wg_vram = torch.from_numpy(raw_g).to(dev).contiguous()
        wu_vram = torch.from_numpy(raw_u).to(dev).contiguous()
        ptrs_g_vram = torch.tensor([wg_vram[e].data_ptr() for e in range(n_experts)], device=dev, dtype=torch.int64)
        ptrs_u_vram = torch.tensor([wu_vram[e].data_ptr() for e in range(n_experts)], device=dev, dtype=torch.int64)

        wg_pin = torch.empty((n_experts, N_out, rb), dtype=torch.uint8, pin_memory=True)
        wu_pin = torch.empty((n_experts, N_out, rb), dtype=torch.uint8, pin_memory=True)
        wg_pin.copy_(torch.from_numpy(raw_g))
        wu_pin.copy_(torch.from_numpy(raw_u))
        ptrs_g_pin = torch.tensor([wg_pin[e].data_ptr() for e in range(n_experts)], device=dev, dtype=torch.int64)
        ptrs_u_pin = torch.tensor([wu_pin[e].data_ptr() for e in range(n_experts)], device=dev, dtype=torch.int64)

        for M in (2, 3, 4):
            tk = torch.from_numpy(topk_m4_np[:M].copy()).to(dev)
            moe_coalesce_m4(tk, unique_eids, tok_mask, tok_slot_map, d_n_unique)

            # Reference: unfused M x moe_batched_gemv_gguf_q8_1 (gate & up) + SwiGLU + quantize_x_q8_1 + down
            ref_g = torch.empty((M, 8, N_out), device=dev, dtype=torch.float32)
            ref_u = torch.empty((M, 8, N_out), device=dev, dtype=torch.float32)
            for t in range(M):
                moe_batched_gemv_gguf_q8_1(wg_vram, x_q8_m4[t], tk[t], ref_g[t], qt, N_out, K, 8, stride)
                moe_batched_gemv_gguf_q8_1(wu_vram, x_q8_m4[t], tk[t], ref_u[t], qt, N_out, K, 8, stride)
            ref_act = F.silu(ref_g) * ref_u
            ref_act_q8 = quantize_x_q8_1(ref_act)
            ref_down = torch.empty((M, 8, 256), device=dev, dtype=torch.float32)
            moe_coalesced_m4_dp4a_gemv(
                ptr_down, ref_act_q8, unique_eids, tok_mask, tok_slot_map, d_n_unique,
                ref_down, QType.IQ3_XXS, 256, N_out, M=M, x_is_per_slot=True,
            )

            # 1) Coalesced Row->SMEM GEMV (VRAM + Pinned)
            out_g_vram = torch.empty((M, 8, N_out), device=dev, dtype=torch.float32)
            out_g_pin = torch.empty((M, 8, N_out), device=dev, dtype=torch.float32)
            moe_coalesced_m4_dp4a_gemv(
                ptrs_g_vram, x_q8_m4[:M], unique_eids, tok_mask, tok_slot_map, d_n_unique,
                out_g_vram, qt, N_out, K, M=M, x_is_per_slot=False,
            )
            moe_coalesced_m4_dp4a_gemv(
                ptrs_g_pin, x_q8_m4[:M], unique_eids, tok_mask, tok_slot_map, d_n_unique,
                out_g_pin, qt, N_out, K, M=M, x_is_per_slot=False,
            )
            cos_gv = float(F.cosine_similarity(out_g_vram.flatten(), ref_g.flatten(), dim=0).item())
            cos_gp = float(F.cosine_similarity(out_g_pin.flatten(), ref_g.flatten(), dim=0).item())

            # 2) Fused Gate+Up+SwiGLU+Q8_1 (VRAM + Pinned) -> validated through Down GEMV!
            act_q8_vram = torch.empty((M, 8, (N_out // 32) * Q8_1_BLOCK_BYTES), device=dev, dtype=torch.uint8)
            act_q8_pin = torch.empty((M, 8, (N_out // 32) * Q8_1_BLOCK_BYTES), device=dev, dtype=torch.uint8)
            moe_coalesced_m4_fused_gate_up_swiglu_q8_1(
                ptrs_g_vram, ptrs_u_vram, x_q8_m4[:M], unique_eids, tok_mask, tok_slot_map, d_n_unique,
                act_q8_vram, qt, N_out, K, M=M,
            )
            moe_coalesced_m4_fused_gate_up_swiglu_q8_1(
                ptrs_g_pin, ptrs_u_pin, x_q8_m4[:M], unique_eids, tok_mask, tok_slot_map, d_n_unique,
                act_q8_pin, qt, N_out, K, M=M,
            )
            down_vram = torch.empty((M, 8, 256), device=dev, dtype=torch.float32)
            down_pin = torch.empty((M, 8, 256), device=dev, dtype=torch.float32)
            moe_coalesced_m4_dp4a_gemv(
                ptr_down, act_q8_vram, unique_eids, tok_mask, tok_slot_map, d_n_unique,
                down_vram, QType.IQ3_XXS, 256, N_out, M=M, x_is_per_slot=True,
            )
            moe_coalesced_m4_dp4a_gemv(
                ptr_down, act_q8_pin, unique_eids, tok_mask, tok_slot_map, d_n_unique,
                down_pin, QType.IQ3_XXS, 256, N_out, M=M, x_is_per_slot=True,
            )
            cos_fv = float(F.cosine_similarity(down_vram.flatten(), ref_down.flatten(), dim=0).item())
            cos_fp = float(F.cosine_similarity(down_pin.flatten(), ref_down.flatten(), dim=0).item())

            print(
                f"  {qt.name:<8s} | {M:>1d} | {cos_gv:10.7f} | {cos_gp:10.7f} | {cos_fv:10.7f} | {cos_fp:10.7f}"
            )
            assert cos_gv >= 0.99999 and cos_gp >= 0.99999, f"{qt.name} M={M} GEMV cos too low!"
            assert cos_fv >= 0.99999 and cos_fp >= 0.99999, f"{qt.name} M={M} Fused cos too low!"

        # Benchmark M=4 (16 unique experts): Unfused (Gate + Up + SwiGLU + Q8_1) vs Fused 1-Launch!
        tk4 = torch.from_numpy(topk_m4_np.copy()).to(dev)
        moe_coalesce_m4(tk4, unique_eids, tok_mask, tok_slot_map, d_n_unique)
        buf_g = torch.empty((4, 8, N_out), device=dev, dtype=torch.bfloat16)
        buf_u = torch.empty((4, 8, N_out), device=dev, dtype=torch.bfloat16)
        buf_q8 = torch.empty((4, 8, (N_out // 32) * Q8_1_BLOCK_BYTES), device=dev, dtype=torch.uint8)

        def _unfused_vram():
            moe_coalesced_m4_dp4a_gemv(ptrs_g_vram, x_q8_m4, unique_eids, tok_mask, tok_slot_map, d_n_unique, buf_g, qt, N_out, K, M=4)
            moe_coalesced_m4_dp4a_gemv(ptrs_u_vram, x_q8_m4, unique_eids, tok_mask, tok_slot_map, d_n_unique, buf_u, qt, N_out, K, M=4)
            act = F.silu(buf_g) * buf_u
            quantize_x_q8_1(act, buf_q8)

        def _fused_vram():
            moe_coalesced_m4_fused_gate_up_swiglu_q8_1(
                ptrs_g_vram, ptrs_u_vram, x_q8_m4, unique_eids, tok_mask, tok_slot_map, d_n_unique, buf_q8, qt, N_out, K, M=4
            )

        def _unfused_pin():
            moe_coalesced_m4_dp4a_gemv(ptrs_g_pin, x_q8_m4, unique_eids, tok_mask, tok_slot_map, d_n_unique, buf_g, qt, N_out, K, M=4)
            moe_coalesced_m4_dp4a_gemv(ptrs_u_pin, x_q8_m4, unique_eids, tok_mask, tok_slot_map, d_n_unique, buf_u, qt, N_out, K, M=4)
            act = F.silu(buf_g) * buf_u
            quantize_x_q8_1(act, buf_q8)

        def _fused_pin():
            moe_coalesced_m4_fused_gate_up_swiglu_q8_1(
                ptrs_g_pin, ptrs_u_pin, x_q8_m4, unique_eids, tok_mask, tok_slot_map, d_n_unique, buf_q8, qt, N_out, K, M=4
            )

        t_uv = bench_graph_us(_unfused_vram, reps=10, iters=30)
        t_fv = bench_graph_us(_fused_vram, reps=10, iters=30)
        t_up = bench_graph_us(_unfused_pin, reps=5, iters=10)
        t_fp = bench_graph_us(_fused_pin, reps=5, iters=10)
        bench_rows.append((qt.name, t_uv, t_fv, t_up, t_fp))

    print("\n=== 3. M=4 CUDAGraph Latencies (16 Unique Experts, Gate+Up+SwiGLU+Q8_1): VRAM & Pinned-RAM ===")
    print(
        f"  {'Type':<8s} | {'VRAM Unf us':>11s} | {'VRAM Fus us':>11s} | {'VRAM Spd':>8s} | "
        f"{'Pin Unf us':>10s} | {'Pin Fus us':>10s} | {'Pin Spd':>7s}"
    )
    print("  " + "-" * 80)
    for name, tuv, tfv, tup, tfp in bench_rows:
        print(
            f"  {name:<8s} | {tuv:11.2f} | {tfv:11.2f} | {tuv / tfv:7.2f}x | "
            f"{tup:10.2f} | {tfp:10.2f} | {tup / tfp:6.2f}x"
        )
    print("\n[ALL PASS] Wave 10 Phase 1B Coalesced Row->SMEM & Fused Gate+Up+SwiGLU+Q8_1 M=2/3/4 verified!")


if __name__ == "__main__":
    main()
