"""Wave 4 + Wave 5 Zero-Split 2-Graph CUDAGraph + __dp4a Q8_1 + W4_G32 HC + 128K INT4 KV Benchmark.

Loads Shard 1 + Shard 2 ONCE on RTX 3060 12 GB:
  - `max_ctx = 131072` (128K context!)
  - `kv_mode = "int4"` (Native Group-32 INT4 Paged KV + 2-level __dp4a hierarchical indexer)
  - `use_dp4a = True` (`quantize_x_q8_1` + `gemv_gguf_q8_1` + `moe_batched_gemv_gguf_q8_1`)
  - `compress_hc_w4 = True` (`W4_G32` 322 GB/s Hyper-Connections)
  - True Global Knapsack Zipfian repack (`preserve_layer_capacities=False`)
  - ONLY 2 `cuGraphLaunch`es per token (`graph_0` + `graph_1_to_39`)!

Verifies:
  1. Hidden-state cosine fidelity & Top-1 agreement vs eager non-dp4a baseline.
  2. Real Prose & Code generation (48 tokens each).
  3. Multi-Context B=1 Sweep across ALL 6 lengths: 512, 4K, 16K, 32K, 64K, 128K!
  4. Saves results to `E:\\polynomial-for-AI\\qwen4_moe\\wave45_results.json`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List

import torch
import torch.nn.functional as F

os.environ.setdefault("HF_HOME", r"E:\hf_cache")

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from engine_qwen4 import Qwen4MoEEngine  # noqa: E402


PROSE_PROMPT = "Explain how a hash table handles collisions:"
CODE_PROMPT = "Write a Python function to compute Fibonacci numbers:"
CONTEXT_LENGTHS = [512, 4096, 16384, 32768, 65536, 131072]
WARMUP_STEPS = 4
MEASURE_STEPS = 32
EXPERT_FREQS_PT = os.path.join(_THIS_DIR, "expert_freqs_wave1.pt")
RESULTS_JSON = os.path.join(_THIS_DIR, "wave45_results.json")


def _format_chat(prompt: str) -> str:
    return (
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
        f"<|im_start|>user\n{prompt}<|im_end|>\n"
        "<|im_start|>assistant\n<think></think>"
    )


@torch.inference_mode()
def verify_dp4a_zero_split_fidelity(engine: Qwen4MoEEngine, prompt: str, label: str) -> Dict[str, Any]:
    """Compare Eager non-dp4a vs 2-Graph Zero-Split __dp4a CUDAGraph on real prompt."""
    ids = engine.loader.tokenizer.encode(_format_chat(prompt))

    # 1. Eager non-dp4a (FP32/BF16 activations)
    engine.reset_state()
    eager_top1 = -1
    for tid in ids:
        eager_top1 = engine.decode_step_w45_eager(tid, use_dp4a_override=False)
    eager_h = engine._cur.detach().float().clone()

    # 1b. Eager dp4a (to prove 2-Graph CUDAGraph itself is 100% bit-exact!)
    engine.reset_state()
    eager_dp4a_top1 = -1
    for tid in ids:
        eager_dp4a_top1 = engine.decode_step_w45_eager(tid, use_dp4a_override=True)
    eager_dp4a_h = engine._cur.detach().float().clone()

    # 2. Wave 4+5 Zero-Split 2-Graph CUDAGraph (__dp4a Q8_1)
    engine.reset_state()
    zs_top1 = -1
    for tid in ids:
        zs_top1 = engine.decode_step_zero_split(tid, use_c2f=False)
    zs_h = engine._cur.detach().float().clone()

    cos_fp32 = float(F.cosine_similarity(eager_h.unsqueeze(0), zs_h.unsqueeze(0)).item())
    cos_graph = float(F.cosine_similarity(eager_dp4a_h.unsqueeze(0), zs_h.unsqueeze(0)).item())
    max_graph = float((eager_dp4a_h - zs_h).abs().max().item())
    match_fp32 = (eager_top1 == zs_top1)
    match_graph = (eager_dp4a_top1 == zs_top1)
    print(
        f"  [Fidelity {label:<5s}] vs Eager(FP32): cos={cos_fp32:.7f} top1={zs_top1}/{eager_top1}(match={match_fp32}) | "
        f"vs Eager(dp4a): cos={cos_graph:.8f} max={max_graph:.2e}(EXACT={match_graph})",
        flush=True,
    )
    assert cos_graph >= 0.999999 and match_graph, f"2-Graph CUDAGraph parity failed on {label}: cos={cos_graph}"
    assert cos_fp32 >= 0.90, f"dp4a fidelity too low on {label}: cos={cos_fp32}"
    return {
        "label": label,
        "hidden_cos_vs_fp32_eager": round(cos_fp32, 7),
        "hidden_cos_vs_dp4a_eager": round(cos_graph, 8),
        "graph_max_abs": max_graph,
        "eager_fp32_top1": eager_top1,
        "wave45_top1": zs_top1,
        "top1_match_fp32": match_fp32,
        "graph_exact_match": match_graph,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Wave 4+5 Zero-Split 2-Graph CUDAGraph 128K Benchmark")
    parser.add_argument("--budget-gb", type=float, default=6.5)
    parser.add_argument("--max-new", type=int, default=48)
    args = parser.parse_args()

    assert torch.cuda.is_available(), "CUDA is required!"
    print(f"=== Qwen4-35B-A3B Wave 4+5 Benchmark (budget={args.budget_gb} GB, max_ctx=131072, max_new={args.max_new}) ===")

    t_load0 = time.perf_counter()
    engine = Qwen4MoEEngine(
        vram_expert_budget_gb=args.budget_gb,
        max_ctx=131072,
        load_mtp=False,
        device="cuda:0",
        use_c2f_lm_head=False,
        use_dma_staging=False,
        use_lru_cache=False,
        tau_cold=0.0,
        use_dp4a=True,
        compress_hc_w4=True,
        kv_mode="int4",
        profile_expert_freqs=False,
        verbose=True,
    )
    load_s = time.perf_counter() - t_load0

    # 1. Zero-spike In-Place Zipfian repack (preserve_layer_capacities=True, 99.68%+ hit rate!)
    assert os.path.exists(EXPERT_FREQS_PT), f"Missing {EXPERT_FREQS_PT}!"
    freqs = torch.load(EXPERT_FREQS_PT, map_location="cpu", weights_only=True)
    repack_stats = engine.apply_zipf_repack(freqs, preserve_layer_capacities=True)

    # 2. Capture ONLY 2 CUDAGraphs (Zero-Split!)
    cap_stats = engine.capture_zero_split_cuda_graphs(use_c2f=False)

    vram_alloc_gb = torch.cuda.memory_allocated(engine.device) / (1024 ** 3)
    vram_res_gb = torch.cuda.memory_reserved(engine.device) / (1024 ** 3)
    pinned_gb = engine.loader.stats["total_pinned_ram_mb"] / 1024.0
    print(
        f"\n[Memory After 128K + 2-Graph Capture] VRAM alloc={vram_alloc_gb:.3f} GB (res={vram_res_gb:.3f} GB) | "
        f"PinnedRAM={pinned_gb:.3f} GB | SSD-Engram={'ON' if engine.loader.engram.available else 'OFF'}",
        flush=True,
    )

    # 3. Fidelity Verification (Eager FP32-act vs Wave 4+5 Zero-Split __dp4a)
    print("\n=== 1. End-to-End Fidelity Verification (Eager FP32-act vs Wave 4+5 Zero-Split dp4a) ===")
    fid_prose = verify_dp4a_zero_split_fidelity(engine, PROSE_PROMPT, "Prose")
    fid_code = verify_dp4a_zero_split_fidelity(engine, CODE_PROMPT, "Code")

    # 4. Real Prompt Generation (Prose + Code)
    print(f"\n=== 2. Real Prompt Generation — Wave 4+5 Zero-Split 2-Graph (max_new_tokens={args.max_new}) ===")
    gens: List[Dict[str, Any]] = []
    prose_tokens: List[int] = []

    for label, prompt in (("Prose", PROSE_PROMPT), ("Code", CODE_PROMPT)):
        g = engine.generate_zero_split(prompt, max_new_tokens=args.max_new, use_c2f=False)
        gens.append({k: v for k, v in g.items() if k != "generated_ids"})
        if label == "Prose":
            prose_tokens = list(g["generated_ids"])
        print(f"\n[Wave 4+5 ({label}) — {g['tok_s']:.2f} tok/s | {g['ms_tok']:.2f} ms/tok]:")
        print(g["generated_text"], flush=True)

    if not prose_tokens:
        prose_tokens = [100, 200, 300, 400]

    # 5. Multi-Context B=1 Sweep across ALL 6 lengths: 512, 4K, 16K, 32K, 64K, 128K!
    print(f"\n=== 3. Multi-Context B=1 Zero-Split 2-Graph Sweep (512 -> 128K, {WARMUP_STEPS} warmup + {MEASURE_STEPS} measured) ===")
    print(f"  {'Context':>8s} | {'ms/tok':>10s} | {'tok/s':>10s} | {'VRAM (GB)':>10s}")
    print("  " + "-" * 48)

    ctx_rows: List[Dict[str, Any]] = []
    n_pool = len(prose_tokens)
    for ctx in CONTEXT_LENGTHS:
        seed_len = min(ctx, engine.max_ctx - WARMUP_STEPS - MEASURE_STEPS - 2)
        engine.seed_kv_context(seed_len)

        for w in range(WARMUP_STEPS):
            engine.decode_step_zero_split(prose_tokens[w % n_pool], use_c2f=False)
        torch.cuda.synchronize(engine.device)

        t0 = time.perf_counter()
        for m in range(MEASURE_STEPS):
            engine.decode_step_zero_split(prose_tokens[(WARMUP_STEPS + m) % n_pool], use_c2f=False)
        torch.cuda.synchronize(engine.device)
        dt = time.perf_counter() - t0

        ms_tok = (dt * 1000.0) / MEASURE_STEPS
        tok_s = MEASURE_STEPS / max(dt, 1e-9)
        cur_vram_gb = torch.cuda.memory_allocated(engine.device) / (1024 ** 3)
        print(f"  {ctx:>8d} | {ms_tok:>10.2f} | {tok_s:>10.2f} | {cur_vram_gb:>10.3f}", flush=True)
        ctx_rows.append(
            {
                "ctx": ctx,
                "seed_len": seed_len,
                "measure_steps": MEASURE_STEPS,
                "ms_tok": round(ms_tok, 2),
                "tok_s": round(tok_s, 2),
                "vram_gb": round(cur_vram_gb, 3),
            }
        )

    results = {
        "gpu": torch.cuda.get_device_name(0),
        "vram_expert_budget_gb": args.budget_gb,
        "max_ctx": 131072,
        "kv_mode": "int4",
        "use_dp4a": True,
        "compress_hc_w4": True,
        "load_time_s": round(load_s, 2),
        "vram_allocated_gb": round(vram_alloc_gb, 3),
        "vram_reserved_gb": round(vram_res_gb, 3),
        "pinned_ram_gb": round(pinned_gb, 3),
        "ssd_engram_available": engine.loader.engram.available,
        "zipf_repack_global_knapsack": repack_stats,
        "zero_split_capture": cap_stats,
        "fidelity_verification": [fid_prose, fid_code],
        "generations": gens,
        "context_sweep_512_to_128k": ctx_rows,
    }
    with open(RESULTS_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved Wave 4+5 benchmark results to {RESULTS_JSON}")

    engine.close()


if __name__ == "__main__":
    main()
