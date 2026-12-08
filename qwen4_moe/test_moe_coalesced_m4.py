"""Wave 7 Verification & Benchmark: Static-Grid GPU-Coalesced M=4 MoE Megakernel.

Verifies:
  1. `moe_coalesce_m4` GPU warp-dedup exactness (`unique_eids`, `tok_mask`, `tok_slot_map`, `d_n_unique`)
     across M=1..4 and varying overlap counts.
  2. `moe_coalesced_m4_dp4a_gemv` (`IQ2_S`, `IQ3_XXS`, `IQ3_S`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`)
     for BOTH `x_is_per_slot=False` (gate/up) and `x_is_per_slot=True` (down), asserting
     `cos >= 0.9999` vs 4 independent `moe_batched_gemv_gguf_q8_1` calls.
  3. 100% CUDAGraph capture & replay with dynamically changing `topk_ids` (different `d_n_unique`)
     without recapturing!
  4. Latency & Speedup: Coalesced M=4 (1 weight load reused across 1..4 tokens) vs 4x independent M=1.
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
    moe_batched_gemv_gguf_q8_1,
    quantize_x_q8_1,
    row_bytes_for_type,
)
from moe_coalesced_m4_kernels import moe_coalesce_m4, moe_coalesced_m4_dp4a_gemv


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
        assert int(unique_eids[u]) == e, f"u={u}: eid got {unique_eids[u]}, ref {e}"
        assert int(tok_mask[u]) == ref_mask, f"u={u}: mask got {tok_mask[u]}, ref {ref_mask}"
        for t in range(4):
            if (ref_mask >> t) & 1:
                assert int(tok_slot_map[u, t]) == ref_slots[t], f"u={u}, t={t}: slot got {tok_slot_map[u, t]}, ref {ref_slots[t]}"


def main() -> None:
    assert torch.cuda.is_available(), "CUDA required"
    dev = torch.device("cuda:0")
    print(f"GPU: {torch.cuda.get_device_name(0)} | PyTorch: {torch.__version__}")
    rng = np.random.default_rng(123)

    # ========================================================================
    # 1. Verify moe_coalesce_m4 GPU dedup across M=1..4
    # ========================================================================
    print("\n=== 1. moe_coalesce_m4 GPU Warp-Dedup Verification (M=1..4) ===")
    unique_eids = torch.empty((32,), device=dev, dtype=torch.int32)
    tok_mask = torch.empty((32,), device=dev, dtype=torch.int32)
    tok_slot_map = torch.empty((32, 4), device=dev, dtype=torch.int32)
    d_n_unique = torch.empty((1,), device=dev, dtype=torch.int32)

    # Zipfian-like overlapping routing across 4 MTP tokens (14-18 unique experts out of 32 slots!)
    topk_m4_np = np.array([
        [0, 1, 2, 3, 4, 5, 6, 7],
        [0, 1, 2, 8, 4, 9, 6, 10],
        [0, 1, 11, 3, 12, 5, 13, 7],
        [0, 14, 2, 3, 4, 15, 6, 8],
    ], dtype=np.int32)  # 16 unique experts out of 32 slots (2.0x weight reuse!)

    for M_test in [1, 2, 3, 4]:
        tk_gpu = torch.from_numpy(topk_m4_np[:M_test].copy()).to(dev)
        moe_coalesce_m4(tk_gpu, unique_eids, tok_mask, tok_slot_map, d_n_unique)
        torch.cuda.synchronize()
        n_u = int(d_n_unique.item())
        verify_coalesce_cpu_ref(
            topk_m4_np[:M_test],
            unique_eids.cpu().numpy(),
            tok_mask.cpu().numpy(),
            tok_slot_map.cpu().numpy(),
            n_u,
        )
        print(f"  [PASS] M={M_test} ({M_test * 8} slots -> {n_u} unique experts)")

    tk4_gpu = torch.from_numpy(topk_m4_np.copy()).to(dev)
    t_coal_us = bench_graph_us(lambda: moe_coalesce_m4(tk4_gpu, unique_eids, tok_mask, tok_slot_map, d_n_unique))
    print(f"  [BENCH] moe_coalesce_m4 (M=4, 32 slots): {t_coal_us:.2f} us")

    # ========================================================================
    # 2. Verify moe_coalesced_m4_dp4a_gemv vs 4x moe_batched_gemv_gguf_q8_1 + CUDAGraph + Speedup
    # ========================================================================
    print("\n=== 2. Coalesced M=4 __dp4a MoE GEMV (gate/up & down + Dynamic CUDAGraph + 4x M=1 Speedup) ===")
    print(
        f"  {'Type':<8s} | {'gate cos':>9s} | {'down cos':>9s} | {'Graph cos':>9s} | "
        f"{'4x M=1 us':>9s} | {'Coal M=4 us':>11s} | {'Speedup':>8s}"
    )
    print("  " + "-" * 80)

    n_experts = 32
    N_out = 512
    K_gate = 2048
    M = 4

    x_gate_m4 = torch.randn((M, K_gate), device=dev, dtype=torch.float32)
    x_gate_q8 = quantize_x_q8_1(x_gate_m4)

    x_down_m4 = torch.randn((M, 8, K_gate), device=dev, dtype=torch.float32)
    x_down_q8 = quantize_x_q8_1(x_down_m4)

    # Alternate routing table for dynamic CUDAGraph replay test (different n_unique = 22!)
    topk_alt_np = np.array([
        [1, 3, 5, 7, 9, 11, 13, 15],
        [2, 4, 6, 8, 10, 12, 14, 16],
        [1, 2, 17, 18, 19, 20, 21, 22],
        [3, 4, 5, 6, 17, 18, 23, 24],
    ], dtype=np.int32)

    test_types: List[QType] = [
        QType.IQ2_S,
        QType.IQ3_XXS,
        QType.IQ3_S,
        QType.Q4_K,
        QType.Q5_K,
        QType.Q6_K,
        QType.Q8_0,
    ]

    for qt in test_types:
        rb = row_bytes_for_type(qt, K_gate)
        stride = N_out * rb
        raw_exps = make_valid_gguf_blocks(qt, n_experts * N_out, K_gate, rng).reshape(n_experts, N_out, rb)
        w_exps_gpu = torch.from_numpy(raw_exps).to(dev).contiguous()
        ptr_table_all = torch.tensor(
            [w_exps_gpu[e].data_ptr() for e in range(n_experts)],
            device=dev,
            dtype=torch.int64,
        )

        # Reference: 4 independent M=1 moe_batched_gemv_gguf_q8_1 calls
        ref_gate = torch.empty((M, 8, N_out), device=dev, dtype=torch.float32)
        ref_down = torch.empty((M, 8, N_out), device=dev, dtype=torch.float32)
        for t in range(M):
            moe_batched_gemv_gguf_q8_1(w_exps_gpu, x_gate_q8[t], tk4_gpu[t], ref_gate[t], qt, N_out, K_gate, 8, stride)
            moe_batched_gemv_gguf_q8_1(w_exps_gpu, x_down_q8[t], tk4_gpu[t], ref_down[t], qt, N_out, K_gate, 8, stride)

        # Coalesced M=4 (gate/up: x_is_per_slot=False)
        out_gate = torch.empty((M, 8, N_out), device=dev, dtype=torch.float32)
        moe_coalesce_m4(tk4_gpu, unique_eids, tok_mask, tok_slot_map, d_n_unique)
        moe_coalesced_m4_dp4a_gemv(
            ptr_table_all, x_gate_q8, unique_eids, tok_mask, tok_slot_map, d_n_unique,
            out_gate, qt, N_out, K_gate, M=M, x_is_per_slot=False,
        )
        cos_gate = float(F.cosine_similarity(out_gate.flatten(), ref_gate.flatten(), dim=0).item())
        assert cos_gate >= 0.9999, f"{qt.name} gate cos={cos_gate}"

        # Coalesced M=4 (down: x_is_per_slot=True)
        out_down = torch.empty((M, 8, N_out), device=dev, dtype=torch.float32)
        moe_coalesced_m4_dp4a_gemv(
            ptr_table_all, x_down_q8, unique_eids, tok_mask, tok_slot_map, d_n_unique,
            out_down, qt, N_out, K_gate, M=M, x_is_per_slot=True,
        )
        cos_down = float(F.cosine_similarity(out_down.flatten(), ref_down.flatten(), dim=0).item())
        assert cos_down >= 0.9999, f"{qt.name} down cos={cos_down}"

        # Dynamic CUDAGraph capture & replay with DIFFERENT topk_ids (no recapture!)
        g_topk = tk4_gpu.clone()
        g_out = torch.empty((M, 8, N_out), device=dev, dtype=torch.bfloat16)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            moe_coalesce_m4(g_topk, unique_eids, tok_mask, tok_slot_map, d_n_unique)
            moe_coalesced_m4_dp4a_gemv(
                ptr_table_all, x_gate_q8, unique_eids, tok_mask, tok_slot_map, d_n_unique,
                g_out, qt, N_out, K_gate, M=M, x_is_per_slot=False,
            )
        torch.cuda.current_stream().wait_stream(s)
        cg = torch.cuda.CUDAGraph()
        with torch.cuda.graph(cg):
            moe_coalesce_m4(g_topk, unique_eids, tok_mask, tok_slot_map, d_n_unique)
            moe_coalesced_m4_dp4a_gemv(
                ptr_table_all, x_gate_q8, unique_eids, tok_mask, tok_slot_map, d_n_unique,
                g_out, qt, N_out, K_gate, M=M, x_is_per_slot=False,
            )
        # Mutate g_topk in-place to topk_alt_np (n_unique changes from 16 -> 24!) and replay!
        g_topk.copy_(torch.from_numpy(topk_alt_np).to(dev))
        cg.replay()
        ref_alt = torch.empty((M, 8, N_out), device=dev, dtype=torch.float32)
        for t in range(M):
            moe_batched_gemv_gguf_q8_1(w_exps_gpu, x_gate_q8[t], g_topk[t], ref_alt[t], qt, N_out, K_gate, 8, stride)
        cos_cg = float(F.cosine_similarity(g_out.float().flatten(), ref_alt.flatten(), dim=0).item())
        assert cos_cg >= 0.9999, f"{qt.name} CUDAGraph dynamic replay cos={cos_cg}"

        # Benchmark: 4x independent M=1 vs 1x Coalesced M=4 (16 unique experts)
        t_4x_m1 = bench_graph_us(
            lambda: [
                moe_batched_gemv_gguf_q8_1(w_exps_gpu, x_gate_q8[t], tk4_gpu[t], ref_gate[t], qt, N_out, K_gate, 8, stride)
                for t in range(M)
            ]
        )
        t_coal_m4 = bench_graph_us(
            lambda: (
                moe_coalesce_m4(tk4_gpu, unique_eids, tok_mask, tok_slot_map, d_n_unique),
                moe_coalesced_m4_dp4a_gemv(
                    ptr_table_all, x_gate_q8, unique_eids, tok_mask, tok_slot_map, d_n_unique,
                    out_gate, qt, N_out, K_gate, M=M, x_is_per_slot=False,
                ),
            )
        )
        print(
            f"  {qt.name:<8s} | {cos_gate:>9.6f} | {cos_down:>9.6f} | {cos_cg:>9.6f} | "
            f"{t_4x_m1:>9.2f} | {t_coal_m4:>11.2f} | {t_4x_m1 / t_coal_m4:>7.2f}x"
        )
        del w_exps_gpu, ptr_table_all

    print("\nALL WAVE 7 COALESCED M=4 MOE MEGAKERNEL TESTS PASSED!")


if __name__ == "__main__":
    main()
