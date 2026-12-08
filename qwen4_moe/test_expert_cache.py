"""Unit tests & PCIe vs DMA-staged microbenchmarks for E:\\polynomial-for-AI\\qwen4_moe\\expert_cache.py."""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from gguf import GGMLQuantizationType as QType

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from expert_cache import (
    EXPERT_PROJS,
    AsyncExpertPrefetcher,
    DynamicLRUExpertCache,
    ZipfianExpertPlacer,
    apply_cold_tail_gating,
    ensure_expert_location_meta,
)
from ggml_gemv_kernels import (
    GGML_BLOCK_INFO,
    moe_batched_gemv_gguf,
    row_bytes_for_type,
)
from gguf_loader import (
    HybridExpertTensor,
    Qwen4LayerWeights,
    get_pinned_host_device_pointer,
)


def make_iq2_s_bytes(n_experts: int, N_out: int, K: int, rng: np.random.Generator) -> np.ndarray:
    blk_elems, blk_bytes = GGML_BLOCK_INFO[QType.IQ2_S.value]
    n_blks = n_experts * N_out * (K // blk_elems)
    raw = rng.integers(0, 256, size=(n_blks, blk_bytes), dtype=np.uint8)
    scales = rng.uniform(0.0005, 0.005, size=(n_blks, 1)).astype(np.float16)
    raw[:, 0:2] = scales.view(np.uint8)
    stride = N_out * (K // blk_elems) * blk_bytes
    return raw.reshape(n_experts, stride)


def build_hybrid_expert_tensor(
    name: str,
    raw_exps: np.ndarray,
    n_vram: int,
    N_out: int,
    K: int,
    qtype: QType,
    device: torch.device,
) -> HybridExpertTensor:
    n_experts, stride = raw_exps.shape
    n_pinned = n_experts - n_vram

    vram_buf = torch.from_numpy(raw_exps[:n_vram].copy()).to(device).contiguous() if n_vram > 0 else None
    pinned_buf = torch.from_numpy(raw_exps[n_vram:].copy()).pin_memory() if n_pinned > 0 else None

    ptrs = np.empty(n_experts, dtype=np.int64)
    if vram_buf is not None:
        vbase = int(vram_buf.data_ptr())
        for i in range(n_vram):
            ptrs[i] = vbase + i * stride
    if pinned_buf is not None:
        pbase = get_pinned_host_device_pointer(pinned_buf)
        for i in range(n_pinned):
            ptrs[n_vram + i] = pbase + i * stride

    return HybridExpertTensor(
        name=name,
        ggml_type=qtype.name,
        ggml_type_id=int(qtype.value),
        K=K,
        N_out=N_out,
        n_experts=n_experts,
        expert_stride_bytes=stride,
        n_vram=n_vram,
        n_pinned=n_pinned,
        vram_buf=vram_buf,
        pinned_buf=pinned_buf,
        ptr_table=torch.from_numpy(ptrs).to(device),
    )


@dataclass
class _MockLoader:
    layers: List[Qwen4LayerWeights]


def test_zipfian_placer(dev: torch.device, rng: np.random.Generator) -> None:
    print("\n=== 1. ZipfianExpertPlacer (Global 40x256 Knapsack + Zero-Reload In-Place Repack) ===")
    n_layers, n_experts = 40, 256
    # Realistic UD-IQ2_S expert byte sizes across 40 layers (~10.67 GB total)
    # IQ2_S: 0.96 MB/exp, IQ3_XXS: 1.15 MB/exp, IQ3_S: 1.29 MB/exp
    iq2s_b = 3 * 512 * row_bytes_for_type(QType.IQ2_S, 2048)
    iq3xxs_b = 3 * 512 * row_bytes_for_type(QType.IQ3_XXS, 2048)
    iq3s_b = 3 * 512 * row_bytes_for_type(QType.IQ3_S, 2048)
    layer_bytes = [iq3xxs_b if (l < 24 or l >= 32) else iq2s_b for l in range(n_layers)]
    layer_bytes[0] = iq3s_b
    layer_bytes[1] = iq3s_b
    total_exp_gb = sum(layer_bytes) * n_experts / (1024 ** 3)
    budget_bytes = int(7.5 * (1024 ** 3))

    # Synthetic Zipfian (alpha=0.85) routing frequencies with random per-layer hot expert IDs
    ranks = np.arange(1, n_experts + 1, dtype=np.float64)
    zipf_probs = (1.0 / (ranks ** 0.85))
    zipf_probs /= zipf_probs.sum()
    freqs = np.zeros((n_layers, n_experts), dtype=np.int64)
    for l in range(n_layers):
        perm = rng.permutation(n_experts)
        counts = rng.multinomial(10000, zipf_probs)
        freqs[l, perm] = counts

    uniform_ids = {l: list(range(179)) for l in range(n_layers)}
    uniform_hit = ZipfianExpertPlacer.estimate_hit_rate(freqs, uniform_ids)
    hot_knapsack = ZipfianExpertPlacer.solve_global_knapsack(freqs, layer_bytes, budget_bytes)
    knapsack_hit = ZipfianExpertPlacer.estimate_hit_rate(freqs, hot_knapsack)

    used_gb = sum(len(hot_knapsack[l]) * layer_bytes[l] for l in range(n_layers)) / (1024 ** 3)
    assert used_gb <= 7.5 + 1e-6, f"Budget exceeded: {used_gb:.3f} GB"
    assert knapsack_hit > 0.88, f"Expected Zipfian hit rate > 88%, got {knapsack_hit*100:.2f}%"
    assert knapsack_hit > uniform_hit + 0.15
    print(
        f"  [PASS] 40x256 Global Knapsack ({used_gb:.2f}/{total_exp_gb:.2f} GB) | "
        f"Uniform(0..178)={uniform_hit*100:.2f}% -> Zipfian={knapsack_hit*100:.2f}%"
    )

    # In-place zero-reload repack verification (bit-exact GEMV output before vs after swap!)
    n_test_layers, n_test_exp, n_vram_init, N_out, K = 2, 16, 8, 512, 2048
    mock_layers: List[Qwen4LayerWeights] = []
    for l in range(n_test_layers):
        lw = Qwen4LayerWeights(layer_idx=l, kind="DeltaNet")
        for proj, (r_out, r_k) in [
            ("ffn_gate_exps.weight", (N_out, K)),
            ("ffn_up_exps.weight", (N_out, K)),
            ("ffn_down_exps.weight", (K, N_out)),
        ]:
            raw = make_iq2_s_bytes(n_test_exp, r_out, r_k, rng)
            lw.routed_experts[proj] = build_hybrid_expert_tensor(proj, raw, n_vram_init, r_out, r_k, QType.IQ2_S, dev)
        mock_layers.append(lw)
    loader = _MockLoader(layers=mock_layers)

    x_bf = torch.randn((K,), device=dev, dtype=torch.bfloat16)
    test_ids = torch.tensor([15, 14, 13, 12, 3, 2, 1, 0], device=dev, dtype=torch.int64)
    ht0 = loader.layers[0].routed_experts["ffn_gate_exps.weight"]
    out_before = torch.empty((8, N_out), device=dev, dtype=torch.float32)
    moe_batched_gemv_gguf(None, x_bf, None, out_before, QType.IQ2_S, N_out, K, 8, 0, ptr_table=ht0.select_ptrs(test_ids))

    # Make experts 8..15 the hot ones (forces 100% swap of all 8 VRAM slots!)
    mini_freqs = np.zeros((n_test_layers, n_test_exp), dtype=np.int64)
    mini_freqs[:, 8:] = 1000
    mini_freqs[:, :8] = 10

    # Mode A: preserve_layer_capacities=True
    ZipfianExpertPlacer.repack_loader_inplace(loader, mini_freqs, preserve_layer_capacities=True, verbose=False)
    assert all(ht0.is_vram_cpu[8:]) and not any(ht0.is_vram_cpu[:8])
    out_after_a = torch.empty((8, N_out), device=dev, dtype=torch.float32)
    moe_batched_gemv_gguf(None, x_bf, None, out_after_a, QType.IQ2_S, N_out, K, 8, 0, ptr_table=ht0.select_ptrs(test_ids))
    diff_a = float((out_after_a - out_before).abs().max().item())
    assert diff_a == 0.0, f"In-place swap Mode A mismatch: {diff_a}"
    print(f"  [PASS] In-place VRAM<->PinnedRAM swap (Mode A fixed-cap) | max_abs={diff_a:.6f} (BIT-EXACT)")

    # Mode B: preserve_layer_capacities=False (variable per-layer global knapsack)
    mini_freqs[0, 12:] = 5000
    mini_freqs[1, :] = 1
    b_per_exp = sum(loader.layers[0].routed_experts[p].expert_stride_bytes for p in EXPERT_PROJS)
    ZipfianExpertPlacer.repack_loader_inplace(
        loader, mini_freqs, vram_budget_bytes=12 * b_per_exp, preserve_layer_capacities=False, verbose=False
    )
    out_after_b = torch.empty((8, N_out), device=dev, dtype=torch.float32)
    moe_batched_gemv_gguf(None, x_bf, None, out_after_b, QType.IQ2_S, N_out, K, 8, 0, ptr_table=ht0.select_ptrs(test_ids))
    diff_b = float((out_after_b - out_before).abs().max().item())
    assert diff_b == 0.0, f"In-place repack Mode B mismatch: {diff_b}"
    print(f"  [PASS] Global-knapsack variable-cap repack (Mode B)      | max_abs={diff_b:.6f} (BIT-EXACT)")


def test_async_prefetcher_and_benchmark(dev: torch.device, rng: np.random.Generator) -> None:
    print("\n=== 2. AsyncExpertPrefetcher (stream_dma + 24 MB Ring Staging vs Pinned-RAM Zero-Copy) ===")
    n_experts, n_vram, N_out, K, top_k = 32, 16, 512, 2048, 8
    exps: Dict[str, HybridExpertTensor] = {}
    for proj, (r_out, r_k) in [
        ("ffn_gate_exps.weight", (N_out, K)),
        ("ffn_up_exps.weight", (N_out, K)),
        ("ffn_down_exps.weight", (K, N_out)),
    ]:
        raw = make_iq2_s_bytes(n_experts, r_out, r_k, rng)
        exps[proj] = build_hybrid_expert_tensor(proj, raw, n_vram, r_out, r_k, QType.IQ2_S, dev)

    prefetcher = AsyncExpertPrefetcher(device=dev, n_slots=16, max_proj_bytes=512 * 1024)
    assert prefetcher.staging_bytes == 16 * 3 * 512 * 1024  # 24.0 MB exact!

    # Craft hidden state & router so top-8 predicted experts are ALL cold (16..23) -> worst-case PCIe test!
    x_bf = torch.randn((K,), device=dev, dtype=torch.bfloat16)
    x_act = torch.randn((top_k, N_out), device=dev, dtype=torch.bfloat16)
    router_w = torch.zeros((n_experts, K), device=dev, dtype=torch.float32)
    x_norm = x_bf.float() / x_bf.float().norm().clamp_min(1e-6)
    for idx, e in enumerate(range(16, 24)):
        router_w[e] = x_norm * (10.0 - idx * 0.1)

    enqueued = prefetcher.prefetch_layer_lookahead(1, x_bf, router_w, exps, top_k=top_k)
    assert len(enqueued) == 8 and set(enqueued) == set(range(16, 24))

    actual_ids = torch.arange(16, 24, device=dev, dtype=torch.int32)
    g_ptrs, u_ptrs, d_ptrs, stats = prefetcher.resolve_ptrs_with_staging(1, actual_ids, exps)
    assert stats["dma_prefetch_hits"] == 8 and stats["pcie_misses"] == 0

    # Compare DMA-staged output vs direct Pinned-RAM zero-copy output (must be BIT-EXACT!)
    out_g_dma = torch.empty((top_k, N_out), device=dev, dtype=torch.float32)
    out_u_dma = torch.empty((top_k, N_out), device=dev, dtype=torch.float32)
    out_d_dma = torch.empty((top_k, K), device=dev, dtype=torch.float32)
    moe_batched_gemv_gguf(None, x_bf, None, out_g_dma, QType.IQ2_S, N_out, K, top_k, 0, ptr_table=g_ptrs)
    moe_batched_gemv_gguf(None, x_bf, None, out_u_dma, QType.IQ2_S, N_out, K, top_k, 0, ptr_table=u_ptrs)
    moe_batched_gemv_gguf(None, x_act, None, out_d_dma, QType.IQ2_S, K, N_out, top_k, 0, ptr_table=d_ptrs)

    ids_i64 = actual_ids.long()
    p_g = exps["ffn_gate_exps.weight"].select_ptrs(ids_i64)
    p_u = exps["ffn_up_exps.weight"].select_ptrs(ids_i64)
    p_d = exps["ffn_down_exps.weight"].select_ptrs(ids_i64)
    out_g_pin = torch.empty((top_k, N_out), device=dev, dtype=torch.float32)
    out_u_pin = torch.empty((top_k, N_out), device=dev, dtype=torch.float32)
    out_d_pin = torch.empty((top_k, K), device=dev, dtype=torch.float32)
    moe_batched_gemv_gguf(None, x_bf, None, out_g_pin, QType.IQ2_S, N_out, K, top_k, 0, ptr_table=p_g)
    moe_batched_gemv_gguf(None, x_bf, None, out_u_pin, QType.IQ2_S, N_out, K, top_k, 0, ptr_table=p_u)
    moe_batched_gemv_gguf(None, x_act, None, out_d_pin, QType.IQ2_S, K, N_out, top_k, 0, ptr_table=p_d)
    torch.cuda.synchronize()

    for name, a, b in [("gate", out_g_dma, out_g_pin), ("up", out_u_dma, out_u_pin), ("down", out_d_dma, out_d_pin)]:
        diff = float((a - b).abs().max().item())
        cos = float(F.cosine_similarity(a.flatten(), b.flatten(), dim=0).item())
        assert diff == 0.0 and cos >= 0.999999, f"DMA vs Pinned {name} mismatch: diff={diff}, cos={cos}"
    print(f"  [PASS] stream_dma Ring Staging vs Pinned-RAM Zero-Copy   | gate/up/down max_abs=0.000000, cos=1.000000")

    # Benchmark: 8 cold experts (gate + up + down) direct Pinned-RAM zero-copy vs GPU DMA-staged!
    def time_us(fn, iters: int = 30) -> float:
        for _ in range(5):
            fn()
        torch.cuda.synchronize()
        st, ed = torch.cuda.Event(True), torch.cuda.Event(True)
        st.record()
        for _ in range(iters):
            fn()
        ed.record()
        torch.cuda.synchronize()
        return st.elapsed_time(ed) * 1000.0 / iters

    t_pin_us = time_us(lambda: (
        moe_batched_gemv_gguf(None, x_bf, None, out_g_pin, QType.IQ2_S, N_out, K, top_k, 0, ptr_table=p_g),
        moe_batched_gemv_gguf(None, x_bf, None, out_u_pin, QType.IQ2_S, N_out, K, top_k, 0, ptr_table=p_u),
        moe_batched_gemv_gguf(None, x_act, None, out_d_pin, QType.IQ2_S, K, N_out, top_k, 0, ptr_table=p_d),
    ))
    t_dma_us = time_us(lambda: (
        moe_batched_gemv_gguf(None, x_bf, None, out_g_dma, QType.IQ2_S, N_out, K, top_k, 0, ptr_table=g_ptrs),
        moe_batched_gemv_gguf(None, x_bf, None, out_u_dma, QType.IQ2_S, N_out, K, top_k, 0, ptr_table=u_ptrs),
        moe_batched_gemv_gguf(None, x_act, None, out_d_dma, QType.IQ2_S, K, N_out, top_k, 0, ptr_table=d_ptrs),
    ))
    print(
        f"  [BENCH] 8 Cold IQ2_S Experts (gate+up+down, 7.7 MB): "
        f"Pinned-RAM Zero-Copy={t_pin_us:.1f} us vs DMA-Staged VRAM={t_dma_us:.1f} us "
        f"({t_pin_us/t_dma_us:.2f}x faster!)"
    )


def test_dynamic_lru_cache(dev: torch.device, rng: np.random.Generator) -> None:
    print("\n=== 3. DynamicLRUExpertCache (Online Cold->VRAM Promotion) ===")
    n_experts, n_vram, N_out, K = 16, 8, 512, 2048
    exps: Dict[str, HybridExpertTensor] = {}
    for proj, (r_out, r_k) in [
        ("ffn_gate_exps.weight", (N_out, K)),
        ("ffn_up_exps.weight", (N_out, K)),
        ("ffn_down_exps.weight", (K, N_out)),
    ]:
        raw = make_iq2_s_bytes(n_experts, r_out, r_k, rng)
        exps[proj] = build_hybrid_expert_tensor(proj, raw, n_vram, r_out, r_k, QType.IQ2_S, dev)

    ht_g = exps["ffn_gate_exps.weight"]
    ensure_expert_location_meta(ht_g)
    x_bf = torch.randn((K,), device=dev, dtype=torch.bfloat16)
    probe_ids = torch.tensor([12, 13, 0, 1, 2, 3, 4, 5], device=dev, dtype=torch.int64)
    out_before = torch.empty((8, N_out), device=dev, dtype=torch.float32)
    moe_batched_gemv_gguf(None, x_bf, None, out_before, QType.IQ2_S, N_out, K, 8, 0, ptr_table=ht_g.select_ptrs(probe_ids))

    lru = DynamicLRUExpertCache(n_layers=1, n_experts=n_experts, promote_every_n=4, min_cold_hits=3, max_promotes_per_layer=2)
    # Access experts 2..7 (keep them recently used) and cold experts 12, 13 repeatedly -> 0, 1 are LRU in VRAM!
    for _ in range(4):
        lru.record_access(0, [2, 3, 4, 5, 6, 7, 12, 13], is_vram_cpu=ht_g.is_vram_cpu)
    promoted = lru.maybe_promote(0, exps)
    assert promoted == 2
    assert ht_g.is_vram_cpu[12] and ht_g.is_vram_cpu[13]
    assert (not ht_g.is_vram_cpu[0]) and (not ht_g.is_vram_cpu[1])

    out_after = torch.empty((8, N_out), device=dev, dtype=torch.float32)
    moe_batched_gemv_gguf(None, x_bf, None, out_after, QType.IQ2_S, N_out, K, 8, 0, ptr_table=ht_g.select_ptrs(probe_ids))
    diff = float((out_after - out_before).abs().max().item())
    assert diff == 0.0, f"LRU promotion mismatch: {diff}"
    print(f"  [PASS] DynamicLRUExpertCache promoted [12, 13] -> VRAM (evicted LRU [0, 1]) | max_abs={diff:.6f}")


def test_cold_tail_gating(dev: torch.device) -> None:
    print("\n=== 4. apply_cold_tail_gating (Exact Lossless tau=0 & Renormalized tau=0.04) ===")
    is_vram = torch.zeros(256, device=dev, dtype=torch.bool)
    is_vram[:180] = True
    eids = torch.tensor([10, 20, 30, 185, 190, 200, 210, 220], device=dev, dtype=torch.int32)
    # Weights sum to 1.0:
    # - 10, 20, 30 (VRAM): 0.30, 0.25, 0.02 (VRAM low weight must NOT be dropped!)
    # - 185 (cold, heavy): 0.20 (must NOT be dropped!)
    # - 190 (cold, staged in DMA, low weight): 0.02 (staged -> must NOT be dropped!)
    # - 200, 210, 220 (cold, unstaged, < 0.04): 0.03, 0.03, 0.15? Wait: make 200=0.15, 210=0.03, 220=0.03
    wts = torch.tensor([0.30, 0.25, 0.02, 0.20, 0.02, 0.15, 0.03, 0.03], device=dev, dtype=torch.float32)
    staged = torch.tensor([False, False, False, False, True, False, False, False], device=dev, dtype=torch.bool)

    # 4A. tau_cold == 0.0 -> 100% lossless EXACT
    _, w0, m0 = apply_cold_tail_gating(eids, wts, is_vram, tau_cold=0.0, is_staged_mask=staged)
    assert torch.equal(w0, wts) and m0.all()

    # 4B. tau_cold == 0.04 -> drops ONLY indices 6 & 7 (210, 220) and renormalizes sum to 1.0!
    _, w4, m4 = apply_cold_tail_gating(eids, wts, is_vram, tau_cold=0.04, is_staged_mask=staged)
    expected_mask = torch.tensor([True, True, True, True, True, True, False, False], device=dev)
    assert torch.equal(m4, expected_mask), f"Mask mismatch: {m4.tolist()}"
    assert abs(float(w4.sum().item()) - 1.0) < 1e-6, f"Sum not 1.0: {w4.sum().item()}"
    assert float(w4[6].item()) == 0.0 and float(w4[7].item()) == 0.0
    assert float(w4[2].item()) > 0.0 and float(w4[4].item()) > 0.0  # VRAM & staged preserved!

    # 4C. Safety guard: all cold and all < tau_cold -> keeps argmax with weight 1.0!
    all_cold_ids = torch.tensor([200, 201, 202], device=dev, dtype=torch.int32)
    tiny_w = torch.tensor([0.01, 0.02, 0.015], device=dev, dtype=torch.float32)
    _, ws, ms = apply_cold_tail_gating(all_cold_ids, tiny_w, is_vram, tau_cold=0.5)
    assert ms.tolist() == [False, True, False] and abs(float(ws[1].item()) - 1.0) < 1e-6
    print(f"  [PASS] apply_cold_tail_gating | tau=0 EXACT, tau=0.04 dropped 2/8 cold-tail, renorm_sum={w4.sum().item():.6f}")


def main() -> None:
    assert torch.cuda.is_available(), "CUDA required"
    dev = torch.device("cuda:0")
    print(f"GPU: {torch.cuda.get_device_name(0)} | PyTorch: {torch.__version__}")
    rng = np.random.default_rng(123)

    test_zipfian_placer(dev, rng)
    test_async_prefetcher_and_benchmark(dev, rng)
    test_dynamic_lru_cache(dev, rng)
    test_cold_tail_gating(dev)
    print("\nALL EXPERT_CACHE TESTS PASSED!")


if __name__ == "__main__":
    main()
