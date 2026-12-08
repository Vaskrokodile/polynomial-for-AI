"""Wave 6 Low-TOPs Algorithmic & Factorization Moonshot Benchmark (`Qwen4-35B-A3B`, 128K INT4 KV).

Loads Shard 1 + Shard 2 ONCE (`vram_expert_budget_gb=6.75`, `max_ctx=131072`, `kv_mode="int4"`,
`use_dp4a=True`, `compress_hc_w4=True`, Zipfian repack from `expert_freqs_wave1.pt`), then benchmarks:
  - Wave 4+5 Baseline: Full Q5_K LM Head + K=8 Experts (Zero-Split 2-Graph CUDAGraph)
  - Wave 6A: C2F-128 + Hot-1024 LM Head + K=8 Full Experts (Zero-Split 2-Graph CUDAGraph)
  - Wave 6B: C2F-128 + Hot-1024 LM Head + Dynamic Entropy-Adaptive Top-K (K_dyn in [4..8], tau_cum=0.88)

Saves clean JSON results to `E:\\polynomial-for-AI\\qwen4_moe\\wave6_results.json`.
"""

from __future__ import annotations

import argparse
import gc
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
from gguf_loader import DEFAULT_MODEL_DIR, SHARD1_NAME, SHARD2_NAME  # noqa: E402

DEFAULT_C2F_R128_PATH = r"E:\models\Qwen4-35B-A3B-UD-IQ2_S\c2f_lm_head_r128.pt"
DEFAULT_ZIPF_FREQS = r"E:\polynomial-for-AI\qwen4_moe\expert_freqs_wave1.pt"
DEFAULT_OUT_JSON = r"E:\polynomial-for-AI\qwen4_moe\wave6_results.json"

PROMPTS = {
    "prose": "Explain how a hash table handles collisions:",
    "code": "Write a Python function to compute Fibonacci numbers:",
}

CONTEXTS = (512, 4096, 16384, 32768, 65536, 131072)


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return F.cosine_similarity(a.float().reshape(1, -1), b.float().reshape(1, -1)).item()


@torch.inference_mode()
def _seed_int4_kv_to_ctx(engine: Qwen4MoEEngine, target_ctx: int, seed_token_id: int) -> None:
    """Seed INT4 KV + 2-level INT8 indexer caches so decode starts cleanly at `pos = target_ctx - 1`."""
    engine.reset_state()
    n_fill = max(0, target_ctx - 1)
    if n_fill > 0:
        for st in engine.qsa_states.values():
            if st.k_int4 is not None:
                st.k_int4[:n_fill].fill_(0x97)  # non-zero valid signed nibbles
                st.v_int4[:n_fill].fill_(0x79)
                st.k_scale_f16[:n_fill].fill_(0.08)
                st.v_scale_f16[:n_fill].fill_(0.08)
            if st.k_pool_int8 is not None:
                nb = n_fill // 4
                if nb > 0:
                    st.k_pool_int8[:nb].random_(-64, 64)
                    st.k_pool_scale[:nb].fill_(0.015)
            if st.k_super_int8 is not None:
                ns = n_fill // 16
                if ns > 0:
                    st.k_super_int8[:ns].random_(-64, 64)
                    st.k_super_scale[:ns].fill_(0.015)
        engine.cur_pos = n_fill
        engine._d_pos.fill_(n_fill)
        engine.prev_tokens = [seed_token_id] * engine.ple_ngram


@torch.inference_mode()
def _bench_ctx_sweep(
    engine: Qwen4MoEEngine,
    use_c2f: bool,
    decode_tokens: int = 48,
    label: str = "Wave6",
) -> Dict[str, Any]:
    tok = engine.loader.tokenizer
    seed_tok = tok.encode("The")[-1] if tok.encode("The") else 100
    sweep: Dict[str, Any] = {}

    for ctx_len in CONTEXTS:
        run_ctx = min(ctx_len, engine.max_ctx - decode_tokens - 4)
        _seed_int4_kv_to_ctx(engine, run_ctx, seed_tok)

        # Warmup 4 steps
        cur_tok = seed_tok
        for _ in range(4):
            cur_tok = engine.decode_step_zero_split(cur_tok, use_c2f=use_c2f)
        torch.cuda.synchronize(engine.device)

        engine._d_k_accum.zero_()
        t0 = time.perf_counter()
        for _ in range(decode_tokens):
            cur_tok = engine.decode_step_zero_split(cur_tok, use_c2f=use_c2f)
        torch.cuda.synchronize(engine.device)
        dt = time.perf_counter() - t0

        tok_s = decode_tokens / max(dt, 1e-9)
        ms_tok = (dt * 1000.0) / decode_tokens
        if engine.adaptive_topk_tau < 1.0:
            avg_k = float(engine._d_k_accum.item()) / float(engine.n_layers * decode_tokens)
            saved_pct = (1.0 - avg_k / float(engine.top_k)) * 100.0
        else:
            avg_k = float(engine.top_k)
            saved_pct = 0.0

        vram_gb = torch.cuda.memory_allocated(engine.device) / (1024 ** 3)
        sweep[f"ctx_{ctx_len}"] = {
            "ctx": ctx_len,
            "tok_s": round(tok_s, 2),
            "ms_tok": round(ms_tok, 2),
            "avg_k_active": round(avg_k, 3),
            "expert_tops_saved_pct": round(saved_pct, 2),
            "vram_gb": round(vram_gb, 3),
        }
        print(
            f"  [{label}] ctx={ctx_len:6d}: {tok_s:6.2f} tok/s ({ms_tok:5.2f} ms/tok) | "
            f"avg_k={avg_k:.2f}/8 ({saved_pct:4.1f}% saved) | VRAM={vram_gb:.3f} GB",
            flush=True,
        )
    return sweep


@torch.inference_mode()
def _eval_prompt_with_hidden(
    engine: Qwen4MoEEngine,
    prompt_text: str,
    max_new_tokens: int,
    use_c2f: bool,
) -> Dict[str, Any]:
    engine._d_k_accum.zero_()
    res = engine.generate_zero_split(prompt_text, max_new_tokens=max_new_tokens, use_c2f=use_c2f)
    # Also capture first-token hidden state on exact prompt prefill for cosine comparison
    engine.reset_state()
    tok = engine.loader.tokenizer
    formatted = (
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
        f"<|im_start|>user\n{prompt_text}<|im_end|>\n"
        "<|im_start|>assistant\n<think></think>"
    )
    prompt_ids = tok.encode(formatted) or [tok.eos_token_id]
    first_tok = prompt_ids[-1]
    for tid in prompt_ids:
        first_tok = engine.decode_step_zero_split(tid, use_c2f=use_c2f)
    h_first = engine._cur.clone()
    total_steps = len(prompt_ids) + max(0, res["generated_tokens"] - 1)
    if engine.adaptive_topk_tau < 1.0:
        avg_k = float(engine._d_k_accum.item()) / float(engine.n_layers * (total_steps + len(prompt_ids)))
    else:
        avg_k = float(engine.top_k)
    res["first_token_id"] = int(first_tok)
    res["h_first"] = h_first
    res["avg_k_active"] = round(avg_k, 3)
    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Wave 6 Low-TOPs Moonshot Benchmark")
    parser.add_argument("--budget-gb", type=float, default=6.75)
    parser.add_argument("--max-new", type=int, default=48)
    parser.add_argument("--max-ctx", type=int, default=131072)
    parser.add_argument("--tau-cum", type=float, default=0.88)
    parser.add_argument("--min-k", type=int, default=4)
    parser.add_argument("--c2f-path", default=DEFAULT_C2F_R128_PATH)
    parser.add_argument("--zipf-freqs", default=DEFAULT_ZIPF_FREQS)
    parser.add_argument("--out-json", default=DEFAULT_OUT_JSON)
    args = parser.parse_args()

    print(
        f"=== Wave 6 Benchmark | budget={args.budget_gb} GB | max_ctx={args.max_ctx} (128K INT4 KV) | "
        f"C2F={os.path.basename(args.c2f_path)} | tau_cum={args.tau_cum} (min_k={args.min_k}) ===",
        flush=True,
    )

    engine = Qwen4MoEEngine(
        shard1_path=os.path.join(DEFAULT_MODEL_DIR, SHARD1_NAME),
        shard2_path=os.path.join(DEFAULT_MODEL_DIR, SHARD2_NAME),
        vram_expert_budget_gb=args.budget_gb,
        max_ctx=args.max_ctx,
        load_mtp=False,
        use_c2f_lm_head=True,
        c2f_lm_head_path=args.c2f_path,
        use_dma_staging=False,
        use_dp4a=True,
        compress_hc_w4=True,
        kv_mode="int4",
        adaptive_topk_tau=1.0,
        adaptive_topk_min_k=args.min_k,
        verbose=True,
    )

    if os.path.exists(args.zipf_freqs) and hasattr(engine, "apply_zipf_repack"):
        freqs = torch.load(args.zipf_freqs, map_location="cpu", weights_only=True)
        engine.apply_zipf_repack(freqs)

    # Capture Wave 4+5 + Wave 6A (Full Q5_K + C2F-128, K=8 Full Experts)
    cap_6a = engine.capture_zero_split_cuda_graphs(use_c2f=True)

    results: Dict[str, Any] = {
        "gpu": torch.cuda.get_device_name(0),
        "budget_gb": args.budget_gb,
        "max_ctx": args.max_ctx,
        "c2f_path": args.c2f_path,
        "tau_cum": args.tau_cum,
        "min_k": args.min_k,
        "wave45_ref": {"prompts": {}},
        "wave6a_c2f128_k8": {"capture": cap_6a, "prompts": {}, "context_sweep": {}},
        "wave6b_c2f128_adaptive_k": {"capture": {}, "prompts": {}, "context_sweep": {}},
    }

    # 1. Wave 4+5 Reference (Full Q5_K, K=8) on Prose & Code
    ref_runs: Dict[str, Dict[str, Any]] = {}
    print("\n--- Wave 4+5 Reference (Full Q5_K, K=8) ---", flush=True)
    for name, prompt in PROMPTS.items():
        r = _eval_prompt_with_hidden(engine, prompt, args.max_new, use_c2f=False)
        ref_runs[name] = r
        results["wave45_ref"]["prompts"][name] = {
            "tok_s": r["tok_s"],
            "ms_tok": r["ms_tok"],
            "generated_tokens": r["generated_tokens"],
            "generated_text": r["generated_text"],
        }
        print(f"  [Ref {name:5s}] {r['tok_s']:6.2f} tok/s | text={r['generated_text'][:120]!r}", flush=True)

    # 2. Wave 6A: C2F-128 + Hot-1024, K=8 Full Experts
    print("\n--- Wave 6A: C2F-128 + Hot-1024 (K=8 Full Experts) ---", flush=True)
    for name, prompt in PROMPTS.items():
        r = _eval_prompt_with_hidden(engine, prompt, args.max_new, use_c2f=True)
        h_cos = _cos(r["h_first"], ref_runs[name]["h_first"])
        n_cmp = min(len(r["generated_ids"]), len(ref_runs[name]["generated_ids"]))
        tok_match = sum(
            1 for a, b in zip(r["generated_ids"][:n_cmp], ref_runs[name]["generated_ids"][:n_cmp]) if a == b
        )
        top1_first_match = r["first_token_id"] == ref_runs[name]["first_token_id"]
        results["wave6a_c2f128_k8"]["prompts"][name] = {
            "tok_s": r["tok_s"],
            "ms_tok": r["ms_tok"],
            "hidden_cos_vs_ref": round(h_cos, 6),
            "first_token_match": top1_first_match,
            "seq_token_match": f"{tok_match}/{n_cmp}",
            "generated_text": r["generated_text"],
        }
        print(
            f"  [W6A {name:5s}] {r['tok_s']:6.2f} tok/s | h_cos={h_cos:.6f} | "
            f"first_tok_match={top1_first_match} | seq_match={tok_match}/{n_cmp} | "
            f"text={r['generated_text'][:120]!r}",
            flush=True,
        )
    results["wave6a_c2f128_k8"]["context_sweep"] = _bench_ctx_sweep(
        engine, use_c2f=True, decode_tokens=args.max_new, label="W6A-C2F128"
    )

    # 3. Re-capture for Wave 6B: C2F-128 + Dynamic Adaptive Top-K (K_dyn in [4..8], tau_cum=0.88)
    print(f"\n--- Wave 6B: C2F-128 + Dynamic Adaptive Top-K (K in [{args.min_k}..8], tau_cum={args.tau_cum}) ---", flush=True)
    engine._g_zs_layer0 = None
    engine._g_zs_1_to_39 = None
    engine._g_zs_1_to_39_c2f = None
    gc.collect()
    torch.cuda.empty_cache()

    engine.adaptive_topk_tau = float(args.tau_cum)
    engine.adaptive_topk_min_k = int(args.min_k)
    cap_6b = engine.capture_zero_split_cuda_graphs(use_c2f=True)
    results["wave6b_c2f128_adaptive_k"]["capture"] = cap_6b

    for name, prompt in PROMPTS.items():
        r = _eval_prompt_with_hidden(engine, prompt, args.max_new, use_c2f=True)
        h_cos = _cos(r["h_first"], ref_runs[name]["h_first"])
        top1_first_match = r["first_token_id"] == ref_runs[name]["first_token_id"]
        saved_pct = (1.0 - r["avg_k_active"] / float(engine.top_k)) * 100.0
        results["wave6b_c2f128_adaptive_k"]["prompts"][name] = {
            "tok_s": r["tok_s"],
            "ms_tok": r["ms_tok"],
            "hidden_cos_vs_ref": round(h_cos, 6),
            "first_token_match": top1_first_match,
            "avg_k_active": r["avg_k_active"],
            "expert_tops_saved_pct": round(saved_pct, 2),
            "generated_text": r["generated_text"],
        }
        print(
            f"  [W6B {name:5s}] {r['tok_s']:6.2f} tok/s | h_cos={h_cos:.6f} | "
            f"avg_k={r['avg_k_active']:.2f}/8 ({saved_pct:.1f}% saved) | "
            f"first_tok_match={top1_first_match} | text={r['generated_text'][:120]!r}",
            flush=True,
        )

    results["wave6b_c2f128_adaptive_k"]["context_sweep"] = _bench_ctx_sweep(
        engine, use_c2f=True, decode_tokens=args.max_new, label="W6B-AdaptK"
    )

    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved Wave 6 results to {args.out_json}", flush=True)
    engine.close()


if __name__ == "__main__":
    main()
