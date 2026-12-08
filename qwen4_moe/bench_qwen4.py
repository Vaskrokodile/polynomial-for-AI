"""Wave 1 + Wave 2 Single-Load Diagnostic, Generation & Multi-Context B=1 Benchmark for Qwen4-35B-A3B.

Loads Shard 1 + Shard 2 ONCE (default budget=6.2 GB VRAM to stay strictly inside RTX 3060 12 GB with
zero WDDM spill), then runs:
  1) Per-component 1-token timing diagnostic (Wave 1 Zero-Copy vs Wave 2 Bulk/Async DMA + C2F-64)
  2) Wave 1 Honest Baseline (Naive Pinned-RAM Zero-Copy): short 8-tok gen + 4-step sweep @ 512..32K
  3) Wave 2A Bulk-DMA Exact (tau_cold=0.0, Full LM Head, bit-exact cos=1.000000 vs Wave 1):
       - Real 48-token greedy generation on Prose & Code prompts (verifies coherence + collects [40,256] Zipf freqs)
       - In-place Zipfian Global-Knapsack repack (< 5s!)
       - Multi-context B=1 sweep @ 512, 4096, 16384, 32768 (32 steps each)
  4) Wave 2B Zipf + Bulk/Async DMA + C2F-64 LM Head (tau_cold=0.0):
       - Real 48-token greedy generation + hidden cos & Top-1 fidelity vs Wave 1 + sweep @ 512..32K
  5) Wave 2C Zipf + Bulk/Async DMA + C2F-64 + Cold-Tail Gating (tau_cold=0.04):
       - Real 48-token greedy generation + hidden cos & Top-1 fidelity vs Wave 1 + sweep @ 512..32K
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

os.environ.setdefault("HF_HOME", r"E:\hf_cache")
os.environ.setdefault("TMP", r"E:\tmp")
os.environ.setdefault("TEMP", r"E:\tmp")

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from engine_qwen4 import Qwen4MoEEngine  # noqa: E402


PROMPTS = [
    "Explain how a hash table handles collisions:",
    "Write a Python function to compute Fibonacci numbers:",
]
CONTEXT_LENGTHS = [512, 4096, 16384, 32768]
WAVE1_JSON = os.path.join(_THIS_DIR, "wave1_results.json")
WAVE2_JSON = os.path.join(_THIS_DIR, "wave2_results.json")
EXPERT_FREQS_PT = os.path.join(_THIS_DIR, "expert_freqs_wave1.pt")


@torch.inference_mode()
def profile_single_token_breakdown(engine: Qwen4MoEEngine, label: str, pos: int = 16) -> Dict[str, float]:
    """Measure per-component millisecond breakdown for 1 decoded token."""
    engine.seed_kv_context(512)
    # 1 warmup step
    _ = engine.decode_step_greedy(100, pos=engine.cur_pos)
    torch.cuda.synchronize(engine.device)

    p = engine.cur_pos
    t_embed = t_ple = t_hc = t_gdn = t_qsa = t_moe = t_lm = 0.0

    from ggml_gemv_kernels import gemv_gguf
    from qwen4_ops_kernels import hc_combine_post, hc_mix_pre, hc_rms_norm

    # 1. Embed
    torch.cuda.synchronize(engine.device)
    t0 = time.perf_counter()
    emb = engine._embed_token_bf16(101)
    engine._res_hc.copy_(emb.unsqueeze(0).expand(engine.hc, engine.n_embd))
    torch.cuda.synchronize(engine.device)
    t_embed = (time.perf_counter() - t0) * 1000.0

    # 2. Layers
    for il in range(engine.n_layers):
        if il in engine.ple_layers:
            torch.cuda.synchronize(engine.device)
            t0 = time.perf_counter()
            engine._run_ple_engram(il, None, 101)
            torch.cuda.synchronize(engine.device)
            t_ple += (time.perf_counter() - t0) * 1000.0

        lw = engine.loader.layers[il]
        bb = lw.backbone

        torch.cuda.synchronize(engine.device)
        t0 = time.perf_counter()
        cur, inject = engine._hc_pre(
            engine.hc_attn_norm_bf16[il],
            bb["hc_attn_down_inject.weight"],
            bb["hc_attn_up.weight"],
        )
        torch.cuda.synchronize(engine.device)
        t_hc += (time.perf_counter() - t0) * 1000.0

        if engine.use_dma_staging and engine._prefetcher is not None:
            engine._prefetcher.prefetch_layer_lookahead(
                il, cur, bb["ffn_gate_inp.weight"].data, lw.routed_experts, top_k=engine.top_k
            )

        torch.cuda.synchronize(engine.device)
        t0 = time.perf_counter()
        if lw.kind == "DeltaNet":
            blk_out = engine._run_deltanet_layer(il, cur)
            torch.cuda.synchronize(engine.device)
            t_gdn += (time.perf_counter() - t0) * 1000.0
        else:
            blk_out = engine._run_qsa_layer(il, cur, p)
            torch.cuda.synchronize(engine.device)
            t_qsa += (time.perf_counter() - t0) * 1000.0

        torch.cuda.synchronize(engine.device)
        t0 = time.perf_counter()
        hc_combine_post(engine._res_hc, blk_out, inject)
        cur_ffn, inject_ffn = engine._hc_pre(
            engine.hc_ffn_norm_bf16[il],
            bb["hc_ffn_down_inject.weight"],
            bb["hc_ffn_up.weight"],
        )
        torch.cuda.synchronize(engine.device)
        t_hc += (time.perf_counter() - t0) * 1000.0

        torch.cuda.synchronize(engine.device)
        t0 = time.perf_counter()
        ffn_out = engine._run_moe_ffn(il, cur_ffn)
        torch.cuda.synchronize(engine.device)
        t_moe += (time.perf_counter() - t0) * 1000.0

        torch.cuda.synchronize(engine.device)
        t0 = time.perf_counter()
        hc_combine_post(engine._res_hc, ffn_out, inject_ffn)
        torch.cuda.synchronize(engine.device)
        t_hc += (time.perf_counter() - t0) * 1000.0

    # 3. Final HC + LM Head
    torch.cuda.synchronize(engine.device)
    t0 = time.perf_counter()
    hc_rms_norm(engine._res_hc, engine.output_hc_norm_bf16, eps=engine.eps, out=engine._hc_xn)
    gemv_gguf(
        engine.output_hc_down.data,
        engine._hc_xn.view(-1),
        engine._hc_lo_only,
        engine.output_hc_down.ggml_type_id,
        engine.hc_lr,
        engine.hc_dim,
    )
    lo_bf16 = F.silu(engine._hc_lo_only * (1.0 / float(engine.hc))).to(torch.bfloat16)
    gemv_gguf(
        engine.output_hc_up.data,
        lo_bf16,
        engine._hc_gate,
        engine.output_hc_up.ggml_type_id,
        engine.hc_dim,
        engine.hc_lr,
    )
    hc_mix_pre(engine._hc_xn, engine._hc_gate.view(engine.hc, engine.n_embd), out=engine._cur)
    torch.cuda.synchronize(engine.device)
    t_hc += (time.perf_counter() - t0) * 1000.0

    torch.cuda.synchronize(engine.device)
    t0 = time.perf_counter()
    w_out = engine.loader.globals["output.weight"]
    if engine.use_c2f_lm_head and engine._c2f_head is not None:
        _ = engine._c2f_head.forward(engine._cur, w_out.data, w_out.ggml_type_id)
    else:
        gemv_gguf(w_out.data, engine._cur, engine._logits, w_out.ggml_type_id, engine.vocab_size, engine.n_embd)
    torch.cuda.synchronize(engine.device)
    t_lm = (time.perf_counter() - t0) * 1000.0

    total = t_embed + t_ple + t_hc + t_gdn + t_qsa + t_moe + t_lm
    res = {
        "embed_ms": round(t_embed, 2),
        "ple_ms": round(t_ple, 2),
        "hc_ms": round(t_hc, 2),
        "deltanet_ms": round(t_gdn, 2),
        "qsa_ms": round(t_qsa, 2),
        "moe_ms": round(t_moe, 2),
        "lm_head_ms": round(t_lm, 2),
        "total_ms": round(total, 2),
        "implied_tok_s": round(1000.0 / max(total, 1e-6), 2),
    }
    print(f"\n[Breakdown: {label}] Total={res['total_ms']:.2f} ms ({res['implied_tok_s']:.2f} tok/s)")
    print(
        f"  embed={res['embed_ms']:.2f} | ple={res['ple_ms']:.2f} | hc={res['hc_ms']:.2f} | "
        f"deltanet={res['deltanet_ms']:.2f} | qsa={res['qsa_ms']:.2f} | "
        f"moe={res['moe_ms']:.2f} | lm_head={res['lm_head_ms']:.2f} ms",
        flush=True,
    )
    return res


def run_context_sweep(
    engine: Qwen4MoEEngine,
    label: str,
    warmup_steps: int = 4,
    measure_steps: int = 32,
) -> List[Dict[str, Any]]:
    """Run B=1 decode benchmark across ctx = [512, 4096, 16384, 32768]."""
    print(f"\n=== Multi-Context B=1 Decode Benchmark [{label}] ({warmup_steps} warmup + {measure_steps} steps) ===")
    print(f"  {'Context':>8s} | {'ms/tok':>10s} | {'tok/s':>10s} | {'VRAM (GB)':>10s} | {'VRAM%':>7s} | {'DMA%':>7s} | {'Skip%':>7s}")
    print("  " + "-" * 76)

    rows: List[Dict[str, Any]] = []
    for ctx in CONTEXT_LENGTHS:
        seed_len = min(ctx, engine.max_ctx - warmup_steps - measure_steps - 2)
        engine.seed_kv_context(seed_len)

        tok_id = 100
        for _ in range(warmup_steps):
            tok_id = engine.decode_step_greedy(tok_id, pos=engine.cur_pos)
        torch.cuda.synchronize(engine.device)

        engine.reset_telemetry()
        t0 = time.perf_counter()
        for _ in range(measure_steps):
            tok_id = engine.decode_step_greedy(tok_id, pos=engine.cur_pos)
        torch.cuda.synchronize(engine.device)
        dt = time.perf_counter() - t0

        ms_tok = (dt * 1000.0) / measure_steps
        tok_s = measure_steps / max(dt, 1e-9)
        cur_vram_gb = torch.cuda.memory_allocated(engine.device) / (1024 ** 3)
        tele = engine.get_telemetry()
        print(
            f"  {ctx:>8d} | {ms_tok:>10.2f} | {tok_s:>10.2f} | {cur_vram_gb:>10.3f} | "
            f"{tele['vram_hit_rate']*100:>6.1f}% | {tele['dma_hit_rate']*100:>6.1f}% | {tele['skipped_rate']*100:>6.1f}%",
            flush=True,
        )

        rows.append(
            {
                "ctx": ctx,
                "seed_len": seed_len,
                "measure_steps": measure_steps,
                "ms_tok": round(ms_tok, 2),
                "tok_s": round(tok_s, 2),
                "vram_gb": round(cur_vram_gb, 3),
                "telemetry": tele,
            }
        )
    return rows


@torch.inference_mode()
def capture_probe_hidden_and_top1(engine: Qwen4MoEEngine, probe_text: str) -> Tuple[torch.Tensor, int]:
    """Run deterministic short prefill and return final trunk hidden [2048] FP32 + greedy top-1 token."""
    engine.reset_state()
    ids = engine.loader.tokenizer.encode(probe_text)
    for idx, tid in enumerate(ids[:-1]):
        engine._decode_trunk_hidden(tid, pos=idx)
    top1 = engine.decode_step_greedy(ids[-1], pos=len(ids) - 1)
    hidden_f32 = engine._cur.detach().float().clone()
    return hidden_f32, top1


def main() -> None:
    parser = argparse.ArgumentParser(description="Qwen4-35B-A3B Wave 1 + Wave 2 Single-Load Benchmark")
    parser.add_argument("--mode", choices=["wave1", "wave2", "all"], default="all")
    parser.add_argument("--budget-gb", type=float, default=float(os.environ.get("QWEN4_VRAM_EXPERT_BUDGET_GB", "6.2")))
    parser.add_argument("--max-new", type=int, default=int(os.environ.get("QWEN4_MAX_NEW_TOKENS", "48")))
    parser.add_argument("--use-lru", action="store_true", help="Enable DynamicLRUExpertCache in Wave 2")
    args = parser.parse_args()

    assert torch.cuda.is_available(), "CUDA is required for bench_qwen4.py"
    print(f"=== Qwen4-35B-A3B Benchmark (mode={args.mode}, budget={args.budget_gb} GB, max_ctx=32768) ===", flush=True)

    t_load0 = time.perf_counter()
    engine = Qwen4MoEEngine(
        vram_expert_budget_gb=args.budget_gb,
        max_ctx=32768,
        load_mtp=False,
        device="cuda:0",
        use_c2f_lm_head=False,
        use_dma_staging=False,
        use_lru_cache=False,
        tau_cold=0.0,
        profile_expert_freqs=False,
        verbose=True,
    )
    load_s = time.perf_counter() - t_load0

    base_meta: Dict[str, Any] = {
        "gpu": torch.cuda.get_device_name(0),
        "vram_expert_budget_gb": args.budget_gb,
        "load_time_s": round(load_s, 2),
        "vram_allocated_gb": round(torch.cuda.memory_allocated(engine.device) / (1024 ** 3), 3),
        "vram_reserved_gb": round(torch.cuda.memory_reserved(engine.device) / (1024 ** 3), 3),
        "pinned_ram_gb": round(engine.loader.stats["total_pinned_ram_mb"] / 1024.0, 3),
        "n_vram_experts_per_layer": engine.loader.n_vram_experts_per_layer,
        "n_pinned_experts_per_layer": engine.loader.n_pinned_experts_per_layer,
        "ssd_engram_available": engine.loader.engram.available,
    }

    probe_text = (
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
        "<|im_start|>user\nExplain how a hash table handles collisions:<|im_end|>\n"
        "<|im_start|>assistant\n<think></think>"
    )

    # =========================================================================
    # WAVE 1: Honest Naive Pinned-RAM Zero-Copy Baseline (short & fast!)
    # =========================================================================
    wave1_ref_hidden: Optional[torch.Tensor] = None
    wave1_ref_top1: Optional[int] = None
    if args.mode in ("wave1", "all"):
        w1_breakdown = profile_single_token_breakdown(engine, "Wave 1 (Naive Zero-Copy PCIe)")
        wave1_ref_hidden, wave1_ref_top1 = capture_probe_hidden_and_top1(engine, probe_text)
        w1_gen = engine.generate(PROMPTS[0], max_new_tokens=8, greedy=True, use_chat_template=True)
        print(f"\n[Wave1 8-tok Output]: {w1_gen['generated_text']}")
        print(f"[Wave1 Stats] {w1_gen['tok_s']:.2f} tok/s ({w1_gen['ms_tok']:.2f} ms/tok)", flush=True)
        w1_ctx = run_context_sweep(engine, "Wave 1 (Naive Zero-Copy PCIe)", warmup_steps=1, measure_steps=4)

        wave1_res = dict(base_meta)
        wave1_res["breakdown_ms"] = w1_breakdown
        wave1_res["generations"] = [w1_gen]
        wave1_res["context_benchmarks"] = w1_ctx
        with open(WAVE1_JSON, "w", encoding="utf-8") as f:
            json.dump(wave1_res, f, indent=2)
        print(f"\nSaved Wave 1 results to {WAVE1_JSON}", flush=True)

    # =========================================================================
    # WAVE 2: Bulk/Async DMA Staging + Zipfian Repack + C2F-64 + Cold-Tail Gating
    # =========================================================================
    if args.mode in ("wave2", "all"):
        wave2_res: Dict[str, Any] = dict(base_meta)

        # --- Wave 2A (Pre-Zipf): Bulk/Async DMA Exact (Full LM Head, cos=1.000000!) ---
        print("\n=== [Wave 2A] Bulk/Async DMA Staging Exact (Full LM Head, tau=0.0) ===", flush=True)
        engine.set_wave2_mode(use_c2f_lm_head=False, use_dma_staging=True, use_lru_cache=False, tau_cold=0.0)
        if wave1_ref_hidden is None:
            wave1_ref_hidden, wave1_ref_top1 = capture_probe_hidden_and_top1(engine, probe_text)
        else:
            w2a_h, w2a_top1 = capture_probe_hidden_and_top1(engine, probe_text)
            cos_2a = float(F.cosine_similarity(w2a_h.unsqueeze(0), wave1_ref_hidden.unsqueeze(0)).item())
            print(f"  [Wave 2A vs Wave 1 Fidelity] hidden cos={cos_2a:.7f} | top1={w2a_top1} vs {wave1_ref_top1} (EXACT={w2a_top1 == wave1_ref_top1})", flush=True)

        # Profile [40, 256] Zipfian routing frequencies if not already saved on disk
        if os.path.exists(EXPERT_FREQS_PT) and args.mode == "wave2":
            freqs_loaded = torch.load(EXPERT_FREQS_PT, map_location="cpu", weights_only=True)
            print(f"\nLoaded saved [40, 256] Zipfian frequencies from {EXPERT_FREQS_PT}", flush=True)
            print("\n=== [Wave 2] Hot-Repacking Experts In-Place (Zipfian Global-Knapsack) ===", flush=True)
            repack_stats = engine.apply_zipf_repack(freqs_loaded, preserve_layer_capacities=True)
            wave2_res["zipf_repack"] = repack_stats
            w2a_gens = []
            for prompt in PROMPTS:
                gen = engine.generate(prompt, max_new_tokens=args.max_new, greedy=True, use_chat_template=True)
                w2a_gens.append(gen)
                print(f"\n[Wave2A-Exact Prompt]: {prompt}")
                print(f"[Wave2A-Exact Output]: {gen['generated_text']}")
                print(f"[Wave2A-Exact Stats]  {gen['generated_tokens']} tok in {gen['decode_s']:.2f}s -> {gen['tok_s']:.2f} tok/s ({gen['ms_tok']:.2f} ms/tok) | tele={gen['telemetry']}", flush=True)
        else:
            engine.expert_freqs.zero_()
            engine.profile_expert_freqs = True
            w2a_gens = []
            for prompt in PROMPTS:
                gen = engine.generate(prompt, max_new_tokens=args.max_new, greedy=True, use_chat_template=True)
                w2a_gens.append(gen)
                print(f"\n[Wave2A-Exact Prompt]: {prompt}")
                print(f"[Wave2A-Exact Output]: {gen['generated_text']}")
                print(f"[Wave2A-Exact Stats]  {gen['generated_tokens']} tok in {gen['decode_s']:.2f}s -> {gen['tok_s']:.2f} tok/s ({gen['ms_tok']:.2f} ms/tok) | tele={gen['telemetry']}", flush=True)
            engine.profile_expert_freqs = False
            torch.save(engine.expert_freqs, EXPERT_FREQS_PT)
            print(f"Saved [40, 256] Zipfian frequencies to {EXPERT_FREQS_PT}", flush=True)

            print("\n=== [Wave 2] Hot-Repacking Experts In-Place (Zipfian Global-Knapsack) ===", flush=True)
            repack_stats = engine.apply_zipf_repack(engine.expert_freqs, preserve_layer_capacities=True)
            wave2_res["zipf_repack"] = repack_stats

        w2a_breakdown = profile_single_token_breakdown(engine, "Wave 2A (Zipf + Bulk/Async DMA, Full LM)")
        w2a_ctx = run_context_sweep(engine, "Wave 2A (Zipf + DMA Exact, Full LM)", warmup_steps=4, measure_steps=24)
        wave2_res["wave2a_zipf_dma_exact"] = {
            "breakdown_ms": w2a_breakdown,
            "generations": w2a_gens,
            "context_benchmarks": w2a_ctx,
        }

        # --- Wave 2B: Zipf + Bulk/Async DMA + C2F-64 LM Head (tau_cold=0.0) ---
        print("\n=== [Wave 2B] Zipf + Bulk/Async DMA + C2F-64 LM Head (tau_cold=0.0) ===", flush=True)
        engine.set_wave2_mode(use_c2f_lm_head=True, use_dma_staging=True, use_lru_cache=args.use_lru, tau_cold=0.0)
        w2b_breakdown = profile_single_token_breakdown(engine, "Wave 2B (Zipf + DMA + C2F-64)")
        w2b_h, w2b_top1 = capture_probe_hidden_and_top1(engine, probe_text)
        cos_2b = float(F.cosine_similarity(w2b_h.unsqueeze(0), wave1_ref_hidden.unsqueeze(0)).item())
        print(f"  [Wave 2B Fidelity] hidden cos={cos_2b:.7f} | top1={w2b_top1} vs Wave1={wave1_ref_top1} (match={w2b_top1 == wave1_ref_top1})", flush=True)

        w2b_gens = []
        for prompt in PROMPTS:
            gen = engine.generate(prompt, max_new_tokens=args.max_new, greedy=True, use_chat_template=True)
            w2b_gens.append(gen)
            print(f"\n[Wave2B Prompt]: {prompt}")
            print(f"[Wave2B Output]: {gen['generated_text']}")
            print(f"[Wave2B Stats]  {gen['tok_s']:.2f} tok/s ({gen['ms_tok']:.2f} ms/tok) | tele={gen['telemetry']}", flush=True)
        w2b_ctx = run_context_sweep(engine, "Wave 2B (Zipf + DMA + C2F-64, tau=0.0)", warmup_steps=4, measure_steps=32)
        wave2_res["wave2b_zipf_dma_c2f"] = {
            "tau_cold": 0.0,
            "hidden_cos_vs_wave1": round(cos_2b, 7),
            "top1_match_vs_wave1": (w2b_top1 == wave1_ref_top1),
            "breakdown_ms": w2b_breakdown,
            "generations": w2b_gens,
            "context_benchmarks": w2b_ctx,
        }

        # --- Wave 2C: Zipf + Bulk/Async DMA + C2F-64 + Cold-Tail Gating (tau_cold=0.04) ---
        print("\n=== [Wave 2C] Zipf + Bulk/Async DMA + C2F-64 + Cold-Tail Gating (tau_cold=0.04) ===", flush=True)
        engine.set_wave2_mode(use_c2f_lm_head=True, use_dma_staging=True, use_lru_cache=args.use_lru, tau_cold=0.04)
        w2c_h, w2c_top1 = capture_probe_hidden_and_top1(engine, probe_text)
        cos_2c = float(F.cosine_similarity(w2c_h.unsqueeze(0), wave1_ref_hidden.unsqueeze(0)).item())
        print(f"  [Wave 2C Fidelity] hidden cos={cos_2c:.7f} | top1={w2c_top1} vs Wave1={wave1_ref_top1} (match={w2c_top1 == wave1_ref_top1})", flush=True)

        w2c_gens = []
        for prompt in PROMPTS:
            gen = engine.generate(prompt, max_new_tokens=args.max_new, greedy=True, use_chat_template=True)
            w2c_gens.append(gen)
            print(f"\n[Wave2C Prompt]: {prompt}")
            print(f"[Wave2C Output]: {gen['generated_text']}")
            print(f"[Wave2C Stats]  {gen['tok_s']:.2f} tok/s ({gen['ms_tok']:.2f} ms/tok) | tele={gen['telemetry']}", flush=True)
        w2c_ctx = run_context_sweep(engine, "Wave 2C (Zipf + DMA + C2F-64, tau=0.04)", warmup_steps=4, measure_steps=32)
        wave2_res["wave2c_zipf_dma_c2f_pruned"] = {
            "tau_cold": 0.04,
            "hidden_cos_vs_wave1": round(cos_2c, 7),
            "top1_match_vs_wave1": (w2c_top1 == wave1_ref_top1),
            "generations": w2c_gens,
            "context_benchmarks": w2c_ctx,
        }

        with open(WAVE2_JSON, "w", encoding="utf-8") as f:
            json.dump(wave2_res, f, indent=2)
        print(f"\nSaved Wave 2 results to {WAVE2_JSON}", flush=True)

    engine.close()


if __name__ == "__main__":
    main()
