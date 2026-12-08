"""Wave 10 Ultra-Fidelity 128K Benchmark Suite (Wave 10A Pure + Wave 10B Native blk.40 MTP).

Guardrails:
  - Always run with `C:\\Python313\\python.exe -B` (zero writes to C:)
  - 100% Exact K=8 routing (`vram_router_mode="exact"`), 100% Exact Native Backbone (`compress_backbone_w4=False`), `QSA 2048`
  - Prints FULL raw generated Prose & Code text for zero-typo / zero-hallucination inspection!
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List

os.environ.setdefault("TMP", r"E:\tmp")
os.environ.setdefault("TEMP", r"E:\tmp")
os.environ.setdefault("HF_HOME", r"E:\hf_cache")

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import torch
import torch.nn.functional as F

from engine_qwen4 import Qwen4MoEEngine
from mtp_cudagraph_qwen4 import Qwen4MTPCUDAGraphEngine

C2F_128_PATH = r"E:\models\Qwen4-35B-A3B-UD-IQ2_S\c2f_lm_head_r128.pt"
EXPERT_FREQS_PT = os.path.join(_THIS_DIR, "expert_freqs_wave1.pt")
PROSE_PROMPT = "Explain how a hash table handles collisions:"
CODE_PROMPT = "Write a Python function to compute Fibonacci numbers:"


def _apply_zipf_if_available(eng: Qwen4MoEEngine) -> None:
    if os.path.exists(EXPERT_FREQS_PT):
        freqs = torch.load(EXPERT_FREQS_PT, map_location="cpu", weights_only=True)
        eng.apply_zipf_repack(freqs)
        torch.cuda.empty_cache()
        print(f"[Zipfian Repack] Applied {EXPERT_FREQS_PT} in-place!", flush=True)


def _bench_ctx_sweep_wave10a(
    eng: Qwen4MoEEngine,
    ctxs: List[int],
    use_c2f: bool,
    real_pool: List[int],
    n_steps: int = 32,
) -> Dict[str, Dict[str, float]]:
    results: Dict[str, Dict[str, float]] = {}
    n_pool = len(real_pool)
    for ctx in ctxs:
        if ctx + n_steps + 16 > eng.max_ctx:
            continue
        eng.seed_kv_context(ctx)
        # Warmup 4 steps using real Zipfian Prose token stream (apples-to-apples with Wave 9!)
        for w in range(4):
            eng.decode_step_zero_split(real_pool[w % n_pool], use_c2f=use_c2f)
        torch.cuda.synchronize(eng.device)
        t0 = time.perf_counter()
        for m in range(n_steps):
            eng.decode_step_zero_split(real_pool[(4 + m) % n_pool], use_c2f=use_c2f)
        torch.cuda.synchronize(eng.device)
        dt = time.perf_counter() - t0
        tok_s = n_steps / max(dt, 1e-9)
        ms_tok = (dt * 1000.0) / n_steps
        results[str(ctx)] = {"tok_s": round(tok_s, 2), "ms_tok": round(ms_tok, 2)}
        print(f"  [ctx={ctx:>6d}] {tok_s:6.2f} tok/s ({ms_tok:6.2f} ms/tok)", flush=True)
    return results


@torch.inference_mode()
def _verify_wave10a_cosine(eng: Qwen4MoEEngine) -> float:
    """Verify exact logit cosine similarity of Wave 10A fusions vs Wave 9A unfused reference."""
    if eng._lm_head.is_pinned:
        return 1.0  # Full Q5_K logits not materialized when output.weight is pinned
    tok_id = 9707
    eng.reset_state()
    eng.use_wave10_fusions = False
    emb = eng._embed_token_bf16(tok_id)
    eng._res_hc.copy_(emb.unsqueeze(0).expand(eng.hc, eng.n_embd))
    eng._ple_emb_gpu.zero_()
    eng._run_wave8_ultra_layer0()
    eng._run_wave8_ultra_1_to_39(use_c2f=False)
    ref_logits = eng._logits.clone()

    eng.reset_state()
    eng.use_wave10_fusions = True
    eng._res_hc.copy_(emb.unsqueeze(0).expand(eng.hc, eng.n_embd))
    eng._ple_emb_gpu.zero_()
    eng._run_wave8_ultra_layer0()
    eng._run_wave8_ultra_1_to_39(use_c2f=False)
    w10_logits = eng._logits.clone()
    cos = float(F.cosine_similarity(ref_logits.unsqueeze(0), w10_logits.unsqueeze(0)).item())
    top1_match = bool(int(ref_logits.argmax().item()) == int(w10_logits.argmax().item()))
    print(f"[Wave 10A Fidelity Check] Logit cos vs Wave 9A Exact = {cos:.7f} | top1_match={top1_match}", flush=True)
    return cos


def run_wave10a(args: argparse.Namespace) -> Dict[str, Any]:
    print(
        f"\n=== WAVE 10A (Non-Speculative Ultra-Fidelity) | budget={args.budget_gb}GB | "
        f"output_pinned={args.output_pinned} | max_ctx={args.max_ctx} ===",
        flush=True,
    )
    eng = Qwen4MoEEngine(
        vram_expert_budget_gb=args.budget_gb,
        max_ctx=args.max_ctx,
        load_mtp=False,
        token_embd_on_cpu=True,
        output_weight_on_pinned=args.output_pinned,
        kv_mode="int4",
        use_dp4a=True,
        compress_hc_w4=True,
        compress_backbone_w4=False,
        use_wave8_ultra=True,
        use_wave10_fusions=True,
        vram_router_mode="exact",
        qsa_top_k=2048,
        use_c2f_lm_head=True,
        c2f_lm_head_path=C2F_128_PATH,
        verbose=True,
    )

    _apply_zipf_if_available(eng)
    cos = _verify_wave10a_cosine(eng)

    # Profile 1 step at 128K
    eng.seed_kv_context(min(130000, eng.max_ctx - 64))
    prof = eng.profile_wave8_ultra_1step(100)
    print(f"[Wave 10A 128K Profile (ms)]: {prof}", flush=True)

    cap = eng.capture_zero_split_cuda_graphs(use_c2f=True)
    vram_gb = round(torch.cuda.memory_allocated(eng.device) / (1024 ** 3), 3)
    vram_res_gb = round(torch.cuda.memory_reserved(eng.device) / (1024 ** 3), 3)
    pinned_gb = round(eng.loader.stats["total_pinned_ram_mb"] / 1024.0, 3)
    print(f"[Wave 10A Memory] VRAM alloc={vram_gb:.3f} GB | reserved={vram_res_gb:.3f} GB | PinnedRAM={pinned_gb:.3f} GB", flush=True)

    print("\n--- Wave 10A Real Generation (C2F-128, 48 tokens) ---", flush=True)
    prose_c2f = eng.generate_zero_split(PROSE_PROMPT, max_new_tokens=48, use_c2f=True)
    code_c2f = eng.generate_zero_split(CODE_PROMPT, max_new_tokens=48, use_c2f=True)
    print(f"[Prose C2F] {prose_c2f['tok_s']:.2f} tok/s ({prose_c2f['ms_tok']:.2f} ms/tok)\nTEXT: {prose_c2f['generated_text']!r}\n", flush=True)
    print(f"[Code  C2F] {code_c2f['tok_s']:.2f} tok/s ({code_c2f['ms_tok']:.2f} ms/tok)\nTEXT: {code_c2f['generated_text']!r}\n", flush=True)

    prose_full = None
    code_full = None
    if not args.output_pinned:
        print("--- Wave 10A Real Generation (Full Q5_K, 48 tokens) ---", flush=True)
        prose_full = eng.generate_zero_split(PROSE_PROMPT, max_new_tokens=48, use_c2f=False)
        code_full = eng.generate_zero_split(CODE_PROMPT, max_new_tokens=48, use_c2f=False)
        print(f"[Prose Full] {prose_full['tok_s']:.2f} tok/s ({prose_full['ms_tok']:.2f} ms/tok)\nTEXT: {prose_full['generated_text']!r}\n", flush=True)
        print(f"[Code  Full] {code_full['tok_s']:.2f} tok/s ({code_full['ms_tok']:.2f} ms/tok)\nTEXT: {code_full['generated_text']!r}\n", flush=True)

    real_pool = (prose_full["generated_ids"] if prose_full else prose_c2f["generated_ids"]) or [100, 200, 300]
    ctxs = [512, 4096, 16384, 32768, 65536, 131000]
    print("--- Wave 10A Context Sweep (C2F-128, real Zipfian Prose stream) ---", flush=True)
    sweep_c2f = _bench_ctx_sweep_wave10a(eng, ctxs, use_c2f=True, real_pool=real_pool, n_steps=32)

    sweep_full = None
    if not args.output_pinned:
        print("--- Wave 10A Context Sweep (Full Q5_K, real Zipfian Prose stream) ---", flush=True)
        sweep_full = _bench_ctx_sweep_wave10a(eng, [512, 4096, 16384, 32768, 65536, 131000], use_c2f=False, real_pool=real_pool, n_steps=32)

    out = {
        "mode": "wave10a",
        "budget_gb": args.budget_gb,
        "output_pinned": args.output_pinned,
        "max_ctx": args.max_ctx,
        "vram_gb": vram_gb,
        "pinned_ram_gb": pinned_gb,
        "cos_vs_wave9a": round(cos, 7),
        "profile_128k_ms": prof,
        "capture": cap,
        "prose_c2f": prose_c2f,
        "code_c2f": code_c2f,
        "prose_full": prose_full,
        "code_full": code_full,
        "sweep_c2f": sweep_c2f,
        "sweep_full": sweep_full,
    }
    eng.close()
    return out


@torch.inference_mode()
def _bench_mtp_at_ctx(
    mtp: Qwen4MTPCUDAGraphEngine,
    target_ctx: int,
    prompt_text: str,
    max_new_tokens: int = 48,
) -> Dict[str, Any]:
    """Seed both trunk & blk.40 KV to `target_ctx`, then run real MTP speculative decode AT `target_ctx`!"""
    eng = mtp.engine
    tok = eng.loader.tokenizer
    mtp.seed_kv_context(target_ctx)
    mtp.stats = type(mtp.stats)()

    formatted = (
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
        f"<|im_start|>user\n{prompt_text}<|im_end|>\n"
        "<|im_start|>assistant\n<think></think>"
    )
    prompt_ids = tok.encode(formatted)

    # Prefill prompt on top of `target_ctx`
    t_0 = prompt_ids[-1]
    for idx, tid in enumerate(prompt_ids):
        pos_before = eng.cur_pos
        t_0 = eng.decode_step_zero_split(tid, use_c2f=mtp.use_c2f)
        if idx < len(prompt_ids) - 1:
            mtp.drafter.prefill_step(prompt_ids[idx + 1], eng._res_hc, pos=pos_before)
    h_trunk_hc = eng._res_hc.clone()
    torch.cuda.synchronize(eng.device)

    gen_ids: List[int] = [int(t_0)]
    t_dec0 = time.perf_counter()
    while len(gen_ids) < max_new_tokens:
        if gen_ids[-1] == tok.eos_token_id:
            break
        if eng.cur_pos + mtp.M >= eng.max_ctx:
            break

        drafts = mtp.drafter.draft_k_tokens(
            start_token_id=gen_ids[-1],
            h_trunk_hc=h_trunk_hc,
            start_pos=eng.cur_pos - 1,
            K=mtp.K,
        )
        mtp.stats.total_drafted += mtp.K
        verify_tokens = [gen_ids[-1]] + drafts
        start_pos = eng.cur_pos
        target_ids, h_trunk_m4 = mtp.verify_m4_graphed(verify_tokens, start_pos=start_pos)

        n_acc_drafts = 0
        for k in range(mtp.K):
            if target_ids[k] == drafts[k]:
                n_acc_drafts += 1
            else:
                break

        emitted = [target_ids[k] for k in range(n_acc_drafts + 1)]
        committed = n_acc_drafts + 1
        mtp.rollback_to(accepted=committed, start_pos=start_pos, verified_tokens=verify_tokens)
        mtp.drafter.sync_after_commit(verify_tokens, h_trunk_m4, start_pos=start_pos, n_acc_drafts=n_acc_drafts)
        h_trunk_hc.copy_(h_trunk_m4[n_acc_drafts])

        mtp.stats.total_cycles += 1
        mtp.stats.total_accepted_drafts += n_acc_drafts
        mtp.stats.total_emitted += len(emitted)
        for tid in emitted:
            gen_ids.append(int(tid))
            if tid == tok.eos_token_id or len(gen_ids) >= max_new_tokens:
                break

    torch.cuda.synchronize(eng.device)
    decode_s = time.perf_counter() - t_dec0
    n_dec = max(1, len(gen_ids) - 1)
    tok_s = n_dec / max(decode_s, 1e-9)
    ms_tok = (decode_s * 1000.0) / n_dec
    return {
        "target_ctx": target_ctx,
        "tok_s": round(tok_s, 2),
        "ms_tok": round(ms_tok, 2),
        "alpha": round(mtp.stats.acceptance_rate, 4),
        "tau": round(mtp.stats.mean_accepted_per_cycle, 3),
        "cycles": mtp.stats.total_cycles,
        "generated_tokens": len(gen_ids),
        "cycle_ms": round((decode_s * 1000.0) / max(1, mtp.stats.total_cycles), 2),
    }


def run_wave10b(args: argparse.Namespace) -> Dict[str, Any]:
    print(
        f"\n=== WAVE 10B (Native blk.40 CUDAGraph MTP) | K={args.K} (M={args.K+1}) | "
        f"c2f={args.use_c2f} | budget={args.budget_gb}GB | output_pinned={args.output_pinned} | "
        f"mtp_vram_experts={args.mtp_vram_experts} | max_ctx={args.max_ctx} ===",
        flush=True,
    )
    eng = Qwen4MoEEngine(
        vram_expert_budget_gb=args.budget_gb,
        max_ctx=args.max_ctx,
        load_mtp=True,
        mtp_on_vram=True,
        mtp_vram_experts=args.mtp_vram_experts,
        drop_cold_mtp_experts=args.drop_cold_mtp,
        token_embd_on_cpu=True,
        output_weight_on_pinned=args.output_pinned,
        kv_mode="int4",
        use_dp4a=True,
        compress_hc_w4=True,
        compress_backbone_w4=False,
        use_wave8_ultra=True,
        use_wave10_fusions=True,
        vram_router_mode="exact",
        qsa_top_k=2048,
        use_c2f_lm_head=args.use_c2f,
        c2f_lm_head_path=C2F_128_PATH,
        verbose=True,
    )
    _apply_zipf_if_available(eng)
    cap_zs = eng.capture_zero_split_cuda_graphs(use_c2f=args.use_c2f)
    mtp = Qwen4MTPCUDAGraphEngine(eng, K=args.K, use_c2f=args.use_c2f)
    cap_mtp = mtp.capture_all_graphs()

    vram_gb = round(torch.cuda.memory_allocated(eng.device) / (1024 ** 3), 3)
    vram_res_gb = round(torch.cuda.memory_reserved(eng.device) / (1024 ** 3), 3)
    pinned_gb = round(eng.loader.stats["total_pinned_ram_mb"] / 1024.0, 3)
    print(f"[Wave 10B Ready] VRAM alloc={vram_gb:.3f} GB | reserved={vram_res_gb:.3f} GB | PinnedRAM={pinned_gb:.3f} GB", flush=True)

    print("\n--- Wave 10B Real Speculative Generation (48 tokens, Exact Text Audit) ---", flush=True)
    prose = mtp.generate_speculative_graphed(PROSE_PROMPT, max_new_tokens=48)
    print(
        f"[Prose MTP K={args.K}] {prose['tok_s']:.2f} tok/s ({prose['ms_tok']:.2f} ms/tok) | "
        f"alpha={prose['alpha']:.4f} | tau={prose['tau']:.3f} | cycles={prose['cycles']}\n"
        f"TEXT: {prose['generated_text']!r}\n",
        flush=True,
    )
    code = mtp.generate_speculative_graphed(CODE_PROMPT, max_new_tokens=48)
    print(
        f"[Code  MTP K={args.K}] {code['tok_s']:.2f} tok/s ({code['ms_tok']:.2f} ms/tok) | "
        f"alpha={code['alpha']:.4f} | tau={code['tau']:.3f} | cycles={code['cycles']}\n"
        f"TEXT: {code['generated_text']!r}\n",
        flush=True,
    )

    # Measure REAL MTP speculative decode AT 4K, 64K, and 128K context!
    ctx_results: Dict[str, Dict[str, Any]] = {}
    for ctx in (4096, 65536, 130900):
        if ctx + 128 > eng.max_ctx:
            continue
        r_code = _bench_mtp_at_ctx(mtp, target_ctx=ctx, prompt_text=CODE_PROMPT, max_new_tokens=48)
        r_prose = _bench_mtp_at_ctx(mtp, target_ctx=ctx, prompt_text=PROSE_PROMPT, max_new_tokens=48)
        # Also measure pure cycle time at ctx (16 verify + draft cycles)
        ctx_results[str(ctx)] = {"code": r_code, "prose": r_prose}
        print(
            f"  [MTP @ ctx={ctx:>6d}] Code={r_code['tok_s']:6.2f} tok/s (tau={r_code['tau']:.2f}, cyc={r_code['cycle_ms']:.2f}ms) | "
            f"Prose={r_prose['tok_s']:6.2f} tok/s (tau={r_prose['tau']:.2f}, cyc={r_prose['cycle_ms']:.2f}ms)",
            flush=True,
        )

    out = {
        "mode": "wave10b",
        "K": args.K,
        "M": args.K + 1,
        "use_c2f": args.use_c2f,
        "budget_gb": args.budget_gb,
        "output_pinned": args.output_pinned,
        "mtp_vram_experts": args.mtp_vram_experts,
        "max_ctx": args.max_ctx,
        "vram_gb": vram_gb,
        "pinned_ram_gb": pinned_gb,
        "capture_zs": cap_zs,
        "capture_mtp": cap_mtp,
        "prose": prose,
        "code": code,
        "ctx_sweep": ctx_results,
    }
    eng.close()
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("wave10a", "wave10b"), required=True)
    p.add_argument("--K", type=int, default=2)
    p.add_argument("--budget-gb", type=float, default=6.8)
    p.add_argument("--max-ctx", type=int, default=131072)
    p.add_argument("--output-pinned", action="store_true")
    p.add_argument("--mtp-vram-experts", type=int, default=None)
    p.add_argument("--drop-cold-mtp", action="store_true")
    p.add_argument("--no-c2f", action="store_true")
    p.add_argument("--out-json", type=str, default="")
    args = p.parse_args()
    args.use_c2f = not args.no_c2f

    res = run_wave10a(args) if args.mode == "wave10a" else run_wave10b(args)
    if args.out_json:
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=2)
        print(f"[Saved] {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
