"""Wave 3 Standalone Benchmark Harness: Native `blk.40` MTP Lossless Speculative Engine (`Qwen4-35B-A3B`).

Verifies 100% `EXACT=True` token-for-token match against non-speculative greedy decode on
Prose + Code prompts, and benchmarks speculative throughput across `ctx = 512, 4096, 16384, 32768`.
Saves results to `E:\\polynomial-for-AI\\qwen4_moe\\wave3_mtp_results.json`.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List, Tuple

import torch

os.environ.setdefault("HF_HOME", r"E:\hf_cache")

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from c2f_lm_head import DEFAULT_C2F_PATH  # noqa: E402
from engine_qwen4 import Qwen4MoEEngine  # noqa: E402
from gguf_loader import DEFAULT_MODEL_DIR, SHARD1_NAME, SHARD2_NAME  # noqa: E402
from mtp_spec_qwen4 import Qwen4MTPSpeculativeEngine  # noqa: E402

DEFAULT_ZIPF_FREQS = r"E:\polynomial-for-AI\qwen4_moe\expert_freqs_wave1.pt"
DEFAULT_OUT_JSON = r"E:\polynomial-for-AI\qwen4_moe\wave3_mtp_results.json"

PROMPTS = {
    "prose": "Explain how a hash table handles collisions:",
    "code": "Write a Python function to compute Fibonacci numbers:",
}


@torch.inference_mode()
def _run_greedy_baseline(
    engine: Qwen4MoEEngine,
    prompt_text: str,
    max_new_tokens: int = 32,
) -> Dict[str, Any]:
    """Run exact non-speculative greedy decode and capture exact token IDs."""
    engine.reset_state()
    tok = engine.loader.tokenizer
    formatted = (
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
        f"<|im_start|>user\n{prompt_text}<|im_end|>\n"
        "<|im_start|>assistant\n<think></think>"
    )
    prompt_ids = tok.encode(formatted) or [tok.eos_token_id]
    t0 = prompt_ids[-1]
    for idx, tid in enumerate(prompt_ids):
        if idx < len(prompt_ids) - 1:
            engine._decode_trunk_hidden(tid, pos=idx)
        else:
            t0 = engine.decode_step_greedy(tid, pos=idx)
    torch.cuda.synchronize(engine.device)

    gen_ids: List[int] = [int(t0)]
    t_dec0 = time.perf_counter()
    for _ in range(max_new_tokens - 1):
        if gen_ids[-1] == tok.eos_token_id:
            break
        nxt = engine.decode_step_greedy(gen_ids[-1], pos=engine.cur_pos)
        gen_ids.append(int(nxt))
    torch.cuda.synchronize(engine.device)
    decode_s = time.perf_counter() - t_dec0
    return {
        "generated_ids": gen_ids,
        "generated_text": tok.decode(gen_ids, skip_special_tokens=True),
        "tok_s": round(len(gen_ids) / max(decode_s, 1e-9), 2),
        "ms_tok": round((decode_s * 1000.0) / max(len(gen_ids), 1), 2),
    }


@torch.inference_mode()
def _seed_kv_to_ctx(
    spec_engine: Qwen4MTPSpeculativeEngine,
    target_ctx: int,
    seed_token_id: int,
) -> Tuple[int, torch.Tensor]:
    """Seed QSA KV/indexer cache to `target_ctx - 1` so decode starts at `pos = target_ctx - 1`."""
    eng = spec_engine.engine
    eng.reset_state()
    spec_engine.drafter.reset_state()
    if target_ctx > 1:
        # Populate synthetic valid INT8 KV + pooled indexer keys for [0 .. target_ctx - 2]
        n_fill = target_ctx - 1
        for st in eng.qsa_states.values():
            st.k_int8[:n_fill].random_(-64, 64)
            st.v_int8[:n_fill].random_(-64, 64)
            st.k_scale[:n_fill].fill_(0.015)
            st.v_scale[:n_fill].fill_(0.015)
            n_blk = n_fill // eng.kpool
            if n_blk > 0:
                st.k_pool[:n_blk].normal_(0.0, 0.2)
        eng.cur_pos = n_fill
        eng.prev_tokens = [seed_token_id] * eng.ple_ngram
    first_tok = eng.decode_step_greedy(seed_token_id, pos=eng.cur_pos)
    h_trunk_hc = eng._res_hc.clone()
    return first_tok, h_trunk_hc


@torch.inference_mode()
def bench_at_context(
    spec_engine: Qwen4MTPSpeculativeEngine,
    ctx_len: int,
    decode_tokens: int = 32,
    K: int = 3,
) -> Dict[str, Any]:
    eng = spec_engine.engine
    tok = eng.loader.tokenizer
    seed_tok = tok.encode("The")[-1] if tok.encode("The") else 100

    first_tok, h_trunk_hc = _seed_kv_to_ctx(spec_engine, ctx_len, seed_tok)
    spec_engine.stats = type(spec_engine.stats)()
    eng.reset_telemetry()

    gen_ids: List[int] = [int(first_tok)]
    torch.cuda.synchronize(eng.device)
    t0 = time.perf_counter()

    while len(gen_ids) < decode_tokens:
        if eng.cur_pos + K + 1 >= eng.max_ctx:
            break
        rem = decode_tokens - len(gen_ids)
        k_cur = min(K, spec_engine.max_draft_k, max(1, rem - 1))
        drafts = spec_engine.drafter.draft_k_tokens(
            start_token_id=gen_ids[-1],
            h_trunk_hc=h_trunk_hc,
            start_pos=eng.cur_pos - 1,
            K=k_cur,
        )
        spec_engine.stats.total_drafted += k_cur
        verify_tokens = [gen_ids[-1]] + drafts
        start_pos = eng.cur_pos
        target_ids, h_trunk_hc_m = spec_engine.verify_batch_exact(verify_tokens, start_pos=start_pos)
        spec_engine.stats.total_cycles += 1

        n_acc = 0
        emitted: List[int] = []
        for m in range(k_cur):
            tp = int(target_ids[m])
            if tp == drafts[m]:
                emitted.append(tp)
                n_acc += 1
            else:
                emitted.append(tp)
                break
        else:
            emitted.append(int(target_ids[k_cur]))

        spec_engine.stats.total_accepted_drafts += n_acc
        committed = n_acc + 1
        spec_engine.rollback_to(committed, start_pos=start_pos, verified_tokens=verify_tokens)
        h_trunk_hc = h_trunk_hc_m[committed - 1].clone()
        for tid in emitted:
            if len(gen_ids) >= decode_tokens:
                break
            gen_ids.append(tid)
            spec_engine.stats.total_emitted += 1

    torch.cuda.synchronize(eng.device)
    dt = time.perf_counter() - t0
    n_gen = len(gen_ids)
    return {
        "ctx": ctx_len,
        "decoded_tokens": n_gen,
        "tok_s": round(n_gen / max(dt, 1e-9), 2),
        "ms_tok": round((dt * 1000.0) / max(n_gen, 1), 2),
        "acceptance_rate": round(spec_engine.stats.acceptance_rate, 4),
        "mean_accepted_per_cycle": round(spec_engine.stats.mean_accepted_per_cycle, 3),
        "unique_experts_per_layer": round(spec_engine.stats.unique_experts_per_layer, 2),
        "vram_gb": round(torch.cuda.memory_allocated(eng.device) / (1024 ** 3), 3),
        "pinned_ram_gb": round(eng.loader.stats["total_pinned_ram_mb"] / 1024.0, 3),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Wave 3 Native blk.40 MTP Speculative Benchmark")
    parser.add_argument("--vram-budget-gb", type=float, default=6.3)
    parser.add_argument("--max-ctx", type=int, default=32768)
    parser.add_argument("--K", type=int, default=3)
    parser.add_argument("--verify-tokens", type=int, default=32)
    parser.add_argument("--out-json", default=DEFAULT_OUT_JSON)
    parser.add_argument("--zipf-freqs", default=DEFAULT_ZIPF_FREQS)
    args = parser.parse_args()

    engine = Qwen4MoEEngine(
        shard1_path=os.path.join(DEFAULT_MODEL_DIR, SHARD1_NAME),
        shard2_path=os.path.join(DEFAULT_MODEL_DIR, SHARD2_NAME),
        vram_expert_budget_gb=args.vram_budget_gb,
        max_ctx=args.max_ctx,
        load_mtp=True,
        use_c2f_lm_head=os.path.exists(DEFAULT_C2F_PATH),
        c2f_lm_head_path=DEFAULT_C2F_PATH,
        use_dma_staging=True,
        verbose=True,
    )

    if os.path.exists(args.zipf_freqs) and hasattr(engine, "apply_zipf_repack"):
        freqs = torch.load(args.zipf_freqs, map_location="cpu", weights_only=True)
        engine.apply_zipf_repack(freqs)

    spec = Qwen4MTPSpeculativeEngine(engine, max_draft_k=args.K, exact_per_token_indexer=True)

    results: Dict[str, Any] = {
        "gpu": torch.cuda.get_device_name(0),
        "K": args.K,
        "vram_budget_gb": args.vram_budget_gb,
        "exact_checks": {},
        "context_sweep": {},
    }

    # 1. Exact lossless verification on Prose & Code
    for name, prompt in PROMPTS.items():
        base = _run_greedy_baseline(engine, prompt, max_new_tokens=args.verify_tokens)
        sp = spec.generate_speculative(prompt, max_new_tokens=args.verify_tokens, K=args.K)
        exact_match = base["generated_ids"] == sp["generated_ids"]
        results["exact_checks"][name] = {
            "EXACT": exact_match,
            "baseline_tok_s": base["tok_s"],
            "spec_tok_s": sp["tok_s"],
            "spec_ms_tok": sp["ms_tok"],
            "speedup": round(sp["tok_s"] / max(base["tok_s"], 1e-9), 2),
            "acceptance_rate": sp["acceptance_rate"],
            "mean_accepted_per_cycle": sp["mean_accepted_per_cycle"],
            "unique_experts_per_layer": sp["unique_experts_per_layer"],
            "vram_gb": sp["vram_gb"],
            "pinned_ram_gb": sp["pinned_ram_gb"],
            "generated_text_preview": sp["generated_text"][:200],
        }
        print(
            f"[Exact Check: {name:5s}] EXACT={exact_match} | base={base['tok_s']:.2f} tok/s -> "
            f"spec={sp['tok_s']:.2f} tok/s ({results['exact_checks'][name]['speedup']:.2f}x) | "
            f"alpha={sp['acceptance_rate']:.3f} | tau={sp['mean_accepted_per_cycle']:.2f} | "
            f"uniq_exp={sp['unique_experts_per_layer']:.1f}/32"
        )
        assert exact_match, f"EXACT mismatch on {name}!\nbase={base['generated_ids']}\nspec={sp['generated_ids']}"

    # 2. Context sweep across 512, 4096, 16384, 32768
    for ctx_len in (512, 4096, 16384, 32768):
        if ctx_len >= args.max_ctx:
            ctx_run = args.max_ctx - args.K - 36
        else:
            ctx_run = ctx_len
        r = bench_at_context(spec, ctx_len=ctx_run, decode_tokens=args.verify_tokens, K=args.K)
        results["context_sweep"][f"ctx_{ctx_len}"] = r
        print(
            f"[Context {ctx_len:5d}] {r['tok_s']:6.2f} tok/s ({r['ms_tok']:6.2f} ms/tok) | "
            f"alpha={r['acceptance_rate']:.3f} | tau={r['mean_accepted_per_cycle']:.2f} | "
            f"uniq_exp={r['unique_experts_per_layer']:.1f} | VRAM={r['vram_gb']:.3f} GB"
        )

    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved Wave 3 MTP results to {args.out_json}")
    engine.close()


if __name__ == "__main__":
    main()
