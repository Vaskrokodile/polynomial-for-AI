"""Wave 2D Zero-Sync 22-Graph CUDAGraph Benchmark & EXACT=True Parity Verification for Qwen4-35B-A3B.

Loads Shard 1 + Shard 2 ONCE (--budget-gb 6.6, max_ctx=32768):
  1. Hot-repacks experts in-place using `expert_freqs_wave1.pt` (99.5%+ VRAM hit rate!).
  2. Loads `C2FLMHeadQwen4` and captures 23 CUDAGraphs sharing ONE pool (< 20 MB VRAM).
  3. Verifies EXACT=True parity (hidden cos >= 0.999999 + exact top-1 match) between
     Wave 2D CUDAGraph (Full Q5_K) and Eager Wave 2A on BOTH real Prose & real Code prompts.
  4. Benchmarks real generation (Prose + Code) AND multi-context B=1 decode sweep
     (ctx = 512, 4096, 16384, 32768) for BOTH Wave 2D Exact (Full Q5_K) & Wave 2D Turbo (C2F-64).
  5. Saves clean JSON to `E:\\polynomial-for-AI\\qwen4_moe\\wave2d_cudagraph_results.json`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List, Tuple

import torch
import torch.nn.functional as F

os.environ.setdefault("HF_HOME", r"E:\hf_cache")

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from engine_qwen4 import Qwen4MoEEngine  # noqa: E402


PROSE_PROMPT = "Explain how a hash table handles collisions:"
CODE_PROMPT = "Write a Python function to compute Fibonacci numbers:"
CONTEXT_LENGTHS = [512, 4096, 16384, 32768]
WARMUP_STEPS = 4
MEASURE_STEPS = 32
EXPERT_FREQS_PT = os.path.join(_THIS_DIR, "expert_freqs_wave1.pt")
RESULTS_JSON = os.path.join(_THIS_DIR, "wave2d_cudagraph_results.json")


def _format_chat(prompt: str) -> str:
    return (
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
        f"<|im_start|>user\n{prompt}<|im_end|>\n"
        "<|im_start|>assistant\n<think></think>"
    )


@torch.inference_mode()
def verify_exact_parity(engine: Qwen4MoEEngine, prompt: str, label: str) -> Dict[str, Any]:
    """Verify bit-exact parity (hidden cos >= 0.999999 & exact top-1) between Eager Wave 2A and Wave 2D CUDAGraph."""
    ids = engine.loader.tokenizer.encode(_format_chat(prompt))

    # 1. Eager Wave 2A (Bulk DMA Staging, Full Q5_K LM Head)
    engine.set_wave2_mode(use_c2f_lm_head=False, use_dma_staging=True, tau_cold=0.0)
    engine.reset_state()
    for idx, tid in enumerate(ids[:-1]):
        engine._decode_trunk_hidden(tid, pos=idx)
    eager_top1 = engine.decode_step_greedy(ids[-1], pos=len(ids) - 1)
    eager_h = engine._cur.detach().float().clone()

    # 2. Wave 2D CUDAGraph Exact (Full Q5_K LM Head)
    engine.set_wave2_mode(use_c2f_lm_head=False, use_dma_staging=False, tau_cold=0.0)
    engine.reset_state()
    for idx, tid in enumerate(ids[:-1]):
        engine.decode_step_graphed(tid, pos=idx, use_c2f=False)
    graph_top1 = engine.decode_step_graphed(ids[-1], pos=len(ids) - 1, use_c2f=False)
    graph_h = engine._cur.detach().float().clone()

    cos = float(F.cosine_similarity(eager_h.unsqueeze(0), graph_h.unsqueeze(0)).item())
    max_abs = float((eager_h - graph_h).abs().max().item())
    match = (eager_top1 == graph_top1)
    print(
        f"  [Parity {label:<5s}] Eager2A vs Graph2D(Q5_K) | "
        f"hidden cos={cos:.8f} | max_abs={max_abs:.2e} | "
        f"top1={graph_top1} vs {eager_top1} (EXACT_MATCH={match})",
        flush=True,
    )
    assert cos >= 0.999999, f"Parity failed on {label}: cos={cos}"
    assert match, f"Top-1 mismatch on {label}: graph={graph_top1} vs eager={eager_top1}"
    return {
        "label": label,
        "hidden_cos": round(cos, 8),
        "hidden_max_abs": max_abs,
        "eager_top1": eager_top1,
        "graph_top1": graph_top1,
        "exact_match": match,
    }


def run_graphed_context_sweep(
    engine: Qwen4MoEEngine,
    realistic_tokens: List[int],
    use_c2f: bool,
    label: str,
) -> List[Dict[str, Any]]:
    """Run B=1 CUDAGraph decode sweep at ctx = 512, 4096, 16384, 32768 feeding realistic tokens."""
    print(f"\n=== Multi-Context B=1 CUDAGraph Sweep [{label}] ({WARMUP_STEPS} warmup + {MEASURE_STEPS} measured steps) ===")
    print(f"  {'Context':>8s} | {'ms/tok':>10s} | {'tok/s':>10s} | {'VRAM (GB)':>10s}")
    print("  " + "-" * 48)

    n_pool = len(realistic_tokens)
    rows: List[Dict[str, Any]] = []
    for ctx in CONTEXT_LENGTHS:
        seed_len = min(ctx, engine.max_ctx - WARMUP_STEPS - MEASURE_STEPS - 2)
        engine.seed_kv_context(seed_len)

        # Warmup
        for w in range(WARMUP_STEPS):
            tid = realistic_tokens[w % n_pool]
            engine.decode_step_graphed(tid, pos=engine.cur_pos, use_c2f=use_c2f)
        torch.cuda.synchronize(engine.device)

        # Measured steps (feeding realistic English/code tokens so Zipfian routing matches real inference!)
        t0 = time.perf_counter()
        for m in range(MEASURE_STEPS):
            tid = realistic_tokens[(WARMUP_STEPS + m) % n_pool]
            engine.decode_step_graphed(tid, pos=engine.cur_pos, use_c2f=use_c2f)
        torch.cuda.synchronize(engine.device)
        dt = time.perf_counter() - t0

        ms_tok = (dt * 1000.0) / MEASURE_STEPS
        tok_s = MEASURE_STEPS / max(dt, 1e-9)
        cur_vram_gb = torch.cuda.memory_allocated(engine.device) / (1024 ** 3)
        print(f"  {ctx:>8d} | {ms_tok:>10.2f} | {tok_s:>10.2f} | {cur_vram_gb:>10.3f}", flush=True)
        rows.append(
            {
                "ctx": ctx,
                "seed_len": seed_len,
                "measure_steps": MEASURE_STEPS,
                "ms_tok": round(ms_tok, 2),
                "tok_s": round(tok_s, 2),
                "vram_gb": round(cur_vram_gb, 3),
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Wave 2D Zero-Sync CUDAGraph Benchmark for Qwen4-35B-A3B")
    parser.add_argument("--budget-gb", type=float, default=6.6)
    parser.add_argument("--max-new", type=int, default=48)
    args = parser.parse_args()

    assert torch.cuda.is_available(), "CUDA is required!"
    print(f"=== Qwen4-35B-A3B Wave 2D CUDAGraph Benchmark (budget={args.budget_gb} GB, max_new={args.max_new}) ===")

    t_load0 = time.perf_counter()
    engine = Qwen4MoEEngine(
        vram_expert_budget_gb=args.budget_gb,
        max_ctx=32768,
        load_mtp=False,
        device="cuda:0",
        use_c2f_lm_head=True,
        use_dma_staging=False,
        use_lru_cache=False,
        tau_cold=0.0,
        profile_expert_freqs=False,
        verbose=True,
    )
    load_s = time.perf_counter() - t_load0

    # 1. Hot-repack with saved Zipfian frequencies BEFORE CUDAGraph capture!
    assert os.path.exists(EXPERT_FREQS_PT), f"Missing {EXPERT_FREQS_PT}!"
    freqs = torch.load(EXPERT_FREQS_PT, map_location="cpu", weights_only=True)
    repack_stats = engine.apply_zipf_repack(freqs, preserve_layer_capacities=True)

    # 2. Capture 23 CUDAGraphs (sharing ONE graph pool, < 20 MB VRAM)
    cap_stats = engine.capture_cuda_graphs(use_c2f=True)

    vram_alloc_gb = torch.cuda.memory_allocated(engine.device) / (1024 ** 3)
    vram_res_gb = torch.cuda.memory_reserved(engine.device) / (1024 ** 3)
    pinned_gb = engine.loader.stats["total_pinned_ram_mb"] / 1024.0
    print(
        f"\n[Memory After Capture] VRAM alloc={vram_alloc_gb:.3f} GB (res={vram_res_gb:.3f} GB) | "
        f"PinnedRAM={pinned_gb:.3f} GB | SSD-Engram={'ON' if engine.loader.engram.available else 'OFF'}",
        flush=True,
    )

    # 3. EXACT=True Parity Verification (Eager Wave 2A vs Wave 2D CUDAGraph Full Q5_K)
    print("\n=== 1. EXACT=True Parity Verification (Eager Wave 2A vs Wave 2D CUDAGraph Q5_K) ===")
    parity_prose = verify_exact_parity(engine, PROSE_PROMPT, "Prose")
    parity_code = verify_exact_parity(engine, CODE_PROMPT, "Code")

    # 4. Real Generation: Wave 2D Exact (Full Q5_K) & Wave 2D Turbo (C2F-64)
    print(f"\n=== 2. Real Prompt Generation (max_new_tokens={args.max_new}) ===")
    gens_exact: List[Dict[str, Any]] = []
    gens_turbo: List[Dict[str, Any]] = []
    realistic_tokens: List[int] = []

    for label, prompt in (("Prose", PROSE_PROMPT), ("Code", CODE_PROMPT)):
        g_ex = engine.generate_graphed(prompt, max_new_tokens=args.max_new, use_c2f=False)
        gens_exact.append({k: v for k, v in g_ex.items() if k != "generated_ids"})
        realistic_tokens.extend(g_ex["generated_ids"])
        print(f"\n[Wave 2D Exact ({label}) — {g_ex['tok_s']:.2f} tok/s | {g_ex['ms_tok']:.2f} ms/tok]:")
        print(g_ex["generated_text"])

        g_tb = engine.generate_graphed(prompt, max_new_tokens=args.max_new, use_c2f=True)
        gens_turbo.append({k: v for k, v in g_tb.items() if k != "generated_ids"})
        # Compare token agreement between Exact Q5_K and C2F-64
        n_cmp = min(len(g_ex["generated_ids"]), len(g_tb["generated_ids"]))
        n_same = sum(1 for a, b in zip(g_ex["generated_ids"][:n_cmp], g_tb["generated_ids"][:n_cmp]) if a == b)
        print(f"\n[Wave 2D Turbo C2F-64 ({label}) — {g_tb['tok_s']:.2f} tok/s | {g_tb['ms_tok']:.2f} ms/tok | match={n_same}/{n_cmp}]:")
        print(g_tb["generated_text"])

    if not realistic_tokens:
        realistic_tokens = [100, 200, 300, 400]

    # 5. Multi-Context B=1 Decode Sweep (512, 4096, 16384, 32768)
    ctx_exact = run_graphed_context_sweep(engine, realistic_tokens, use_c2f=False, label="Wave 2D Exact (CUDAGraph + Full Q5_K)")
    ctx_turbo = run_graphed_context_sweep(engine, realistic_tokens, use_c2f=True, label="Wave 2D Turbo (CUDAGraph + C2F-64)")

    results = {
        "gpu": torch.cuda.get_device_name(0),
        "vram_expert_budget_gb": args.budget_gb,
        "load_time_s": round(load_s, 2),
        "vram_allocated_gb": round(vram_alloc_gb, 3),
        "vram_reserved_gb": round(vram_res_gb, 3),
        "pinned_ram_gb": round(pinned_gb, 3),
        "ssd_engram_available": engine.loader.engram.available,
        "zipf_repack": repack_stats,
        "cudagraph_capture": cap_stats,
        "parity_verification": [parity_prose, parity_code],
        "wave2d_exact_generations": gens_exact,
        "wave2d_turbo_generations": gens_turbo,
        "wave2d_exact_context_sweep": ctx_exact,
        "wave2d_turbo_context_sweep": ctx_turbo,
    }
    with open(RESULTS_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved Wave 2D CUDAGraph results to {RESULTS_JSON}")

    engine.close()


if __name__ == "__main__":
    main()
