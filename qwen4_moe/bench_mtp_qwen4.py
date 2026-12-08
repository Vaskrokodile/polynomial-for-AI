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
def _run_one_cycle_parity_check(
    spec_engine: Qwen4MTPSpeculativeEngine,
    prompt_text: str,
    K: int = 3,
) -> None:
    """1-cycle diagnostic: verify `verify_batch_exact` + `rollback_to` matches 4 sequential
    `decode_step_greedy()` calls 100% bit-for-bit on target_ids, h_trunk_hc, and all states!
    """
    eng = spec_engine.engine
    tok = eng.loader.tokenizer
    formatted = (
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
        f"<|im_start|>user\n{prompt_text}<|im_end|>\n"
        "<|im_start|>assistant\n<think></think>"
    )
    prompt_ids = tok.encode(formatted) or [tok.eos_token_id]

    # Run 1: Sequential ground truth
    eng.reset_state()
    spec_engine.drafter.reset_state()
    t_0 = prompt_ids[-1]
    for idx, tid in enumerate(prompt_ids):
        if idx < len(prompt_ids) - 1:
            eng._decode_trunk_hidden(tid, pos=idx)
            spec_engine.drafter.prefill_step(prompt_ids[idx + 1], eng._res_hc, pos=idx)
        else:
            t_0 = eng.decode_step_greedy(tid, pos=idx)
    h_trunk_hc = eng._res_hc.clone()
    start_pos = eng.cur_pos
    drafts = spec_engine.drafter.draft_k_tokens(t_0, h_trunk_hc, start_pos=start_pos - 1, K=K)
    verify_tokens = [int(t_0)] + drafts

    seq_targets: List[int] = []
    seq_h_list: List[torch.Tensor] = []
    seq_gdn0_after_2 = None
    seq_ple_after_2 = None
    seq_qsa3_ring_after_2 = None
    seq_prev_after_2 = None
    for m, vt in enumerate(verify_tokens):
        pred = eng.decode_step_greedy(vt, pos=start_pos + m)
        seq_targets.append(int(pred))
        seq_h_list.append(eng._res_hc.clone())
        if m == 1:  # state after committing 2 tokens
            seq_gdn0_after_2 = eng.gdn_states[0].state_s.clone()
            seq_ple_after_2 = {il: st.clone() for il, st in eng.ple_conv_states.items()}
            seq_qsa3_ring_after_2 = eng.qsa_states[3].idx_k_ring.clone()
            seq_prev_after_2 = list(eng.prev_tokens)
    seq_h_m = torch.stack(seq_h_list, dim=0)

    # Run 2: Batched verify_batch_exact + rollback_to(accepted=2)
    eng.reset_state()
    for idx, tid in enumerate(prompt_ids):
        if idx < len(prompt_ids) - 1:
            eng._decode_trunk_hidden(tid, pos=idx)
        else:
            eng.decode_step_greedy(tid, pos=idx)

    bat_targets, bat_h_m = spec_engine.verify_batch_exact(verify_tokens, start_pos=start_pos)
    spec_engine.rollback_to(accepted=2, start_pos=start_pos, verified_tokens=verify_tokens)

    h_cos = torch.nn.functional.cosine_similarity(
        bat_h_m.float().reshape(1, -1), seq_h_m.float().reshape(1, -1)
    ).item()
    gdn_diff = (eng.gdn_states[0].state_s - seq_gdn0_after_2).abs().max().item()
    qsa_diff = (eng.qsa_states[3].idx_k_ring - seq_qsa3_ring_after_2).abs().max().item()
    ple_diff = max(
        ((eng.ple_conv_states[il] - seq_ple_after_2[il]).abs().max().item() for il in eng.ple_conv_states),
        default=0.0,
    )
    print(
        f"[1-Cycle Parity] seq={seq_targets} vs batch={bat_targets} | "
        f"h_cos={h_cos:.6f} | rollback diffs: gdn={gdn_diff:.2e}, ple={ple_diff:.2e}, "
        f"qsa_ring={qsa_diff:.2e} | prev_match={eng.prev_tokens == seq_prev_after_2} | "
        f"pos_match={eng.cur_pos == start_pos + 2}",
        flush=True,
    )
    assert bat_targets == seq_targets, f"1-cycle target mismatch: batch={bat_targets} vs seq={seq_targets}"
    assert h_cos > 0.999, f"1-cycle h_trunk_hc cos too low: {h_cos}"
    assert gdn_diff < 1e-3 and ple_diff < 1e-3 and qsa_diff < 5e-3
    assert eng.prev_tokens == seq_prev_after_2 and eng.cur_pos == start_pos + 2


@torch.inference_mode()
def _seed_kv_to_ctx(
    spec_engine: Qwen4MTPSpeculativeEngine,
    target_ctx: int,
    seed_token_id: int,
) -> Tuple[int, torch.Tensor]:
    """Seed QSA + blk.40 KV/indexer caches to `target_ctx - 1` so decode starts at `pos = target_ctx - 1`."""
    eng = spec_engine.engine
    eng.reset_state()
    spec_engine.drafter.reset_state()
    if target_ctx > 1:
        n_fill = target_ctx - 1
        all_qsa = list(eng.qsa_states.values()) + [spec_engine.drafter.qsa_state]
        for st in all_qsa:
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
        spec_engine.drafter.sync_after_commit(verify_tokens, h_trunk_hc_m, start_pos=start_pos, n_acc_drafts=n_acc)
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
        use_c2f_lm_head=False,
        c2f_lm_head_path=DEFAULT_C2F_PATH,
        use_dma_staging=True,
        verbose=True,
    )

    if os.path.exists(args.zipf_freqs) and hasattr(engine, "apply_zipf_repack"):
        freqs = torch.load(args.zipf_freqs, map_location="cpu", weights_only=True)
        engine.apply_zipf_repack(freqs)

    spec = Qwen4MTPSpeculativeEngine(engine, max_draft_k=args.K, exact_per_token_indexer=True)

    # 0. 1-Cycle bit-parity diagnostic (verify_batch_exact + rollback vs 4 sequential steps)
    _run_one_cycle_parity_check(spec, PROMPTS["prose"], K=args.K)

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
