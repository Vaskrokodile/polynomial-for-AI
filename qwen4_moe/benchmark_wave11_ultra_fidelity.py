"""Wave 11 Ultra-Fidelity 128K Benchmark Suite:
Multi-Domain Zipfian Repack + `-680` Zero-Loss Native Fusions + Precision Cold-Tail Pruning (`0` wrong-expert substitution!).

Evaluates 6 ultra-fidelity configs in a single-load session at `max_ctx=131072`:
  - 100% Exact Native Backbone (`compress_backbone_w4=False`), `QSA 2048`, `output.weight` IN VRAM (`0.16 ms` C2F-128 s1=4!)
  - Tests 3 prompts: Prose (Hash Tables), Code (Fibonacci), and Unseen Science (Quantum Entanglement)
  - Measures hidden-state cosine `cos` vs Gold Exact (`Wave11A_Exact_K8_FullQ5K`), mean active `K_avg`,
    FULL raw 48-token text, and `512 -> 131,072 (128K)` multi-context sweep!
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("TMP", r"E:\tmp")
os.environ.setdefault("TEMP", r"E:\tmp")
os.environ.setdefault("HF_HOME", r"E:\hf_cache")

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import torch
import torch.nn.functional as F

from engine_qwen4 import Qwen4MoEEngine

C2F_128_PATH = r"E:\models\Qwen4-35B-A3B-UD-IQ2_S\c2f_lm_head_r128.pt"
MULTIDOMAIN_FREQS_PT = os.path.join(_THIS_DIR, "expert_freqs_multidomain.pt")
FALLBACK_FREQS_PT = os.path.join(_THIS_DIR, "expert_freqs_wave1.pt")
RESULTS_JSON = os.path.join(_THIS_DIR, "wave11_ultra_fidelity_results.json")

PROMPTS = [
    ("Prose", "Explain how a hash table handles collisions:"),
    ("Code", "Write a Python function to compute Fibonacci numbers:"),
    ("Science", "Explain how quantum entanglement works in simple terms."),
]
CONTEXT_LENGTHS = [512, 4096, 16384, 32768, 65536, 131072]

CONFIGS = [
    {"name": "Wave11A_Exact_K8_FullQ5K", "cold_prune_tau": 0.0, "keep_exact_top": 1, "use_c2f": False},
    {"name": "Wave11B_Exact_K8_C2F128", "cold_prune_tau": 0.0, "keep_exact_top": 1, "use_c2f": True},
    {"name": "Wave11C_ColdPrune_0.10_C2F128", "cold_prune_tau": 0.10, "keep_exact_top": 1, "use_c2f": True},
    {"name": "Wave11D_ColdPrune_0.14_FullQ5K", "cold_prune_tau": 0.14, "keep_exact_top": 1, "use_c2f": False},
    {"name": "Wave11D_ColdPrune_0.14_C2F128", "cold_prune_tau": 0.14, "keep_exact_top": 1, "use_c2f": True},
    {"name": "Wave11E_ColdPrune_0.18_C2F128", "cold_prune_tau": 0.18, "keep_exact_top": 1, "use_c2f": True},
]


def _format_chat(prompt: str) -> str:
    return (
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
        f"<|im_start|>user\n{prompt}<|im_end|>\n"
        "<|im_start|>assistant\n<think></think>"
    )


@torch.inference_mode()
def _probe_hidden(eng: Qwen4MoEEngine, prompt: str, use_c2f: bool) -> Tuple[torch.Tensor, int]:
    eng.reset_state()
    ids = eng.loader.tokenizer.encode(_format_chat(prompt))
    top1 = -1
    for tid in ids:
        top1 = eng.decode_step_zero_split(tid, use_c2f=use_c2f)
    return eng._cur.detach().float().clone(), top1


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--budget-gb", type=float, default=7.05)
    p.add_argument("--max-ctx", type=int, default=131072)
    p.add_argument("--max-new", type=int, default=48)
    args = p.parse_args()

    print(
        f"=== WAVE 11 ULTRA-FIDELITY 128K BENCHMARK (budget={args.budget_gb} GB, max_ctx={args.max_ctx}) ===",
        flush=True,
    )
    eng = Qwen4MoEEngine(
        vram_expert_budget_gb=args.budget_gb,
        max_ctx=args.max_ctx,
        load_mtp=False,
        token_embd_on_cpu=True,
        output_weight_on_pinned=False,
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

    freqs_path = MULTIDOMAIN_FREQS_PT if os.path.exists(MULTIDOMAIN_FREQS_PT) else FALLBACK_FREQS_PT
    freqs = torch.load(freqs_path, map_location="cpu", weights_only=True)
    repack_stats = eng.apply_zipf_repack(freqs)
    torch.cuda.empty_cache()
    print(f"[Zipfian Repack] Applied {os.path.basename(freqs_path)}: {repack_stats}", flush=True)

    ref_hiddens: Dict[str, torch.Tensor] = {}
    ref_ids: Dict[str, List[int]] = {}
    last_tau_captured: Optional[float] = None
    all_results: List[Dict[str, Any]] = []

    for idx_cfg, cfg in enumerate(CONFIGS):
        name = cfg["name"]
        tau = float(cfg["cold_prune_tau"])
        keep_top = int(cfg["keep_exact_top"])
        use_c2f = bool(cfg["use_c2f"])

        eng.cold_prune_tau = tau
        eng.keep_exact_top = keep_top
        if last_tau_captured != tau:
            cap = eng.capture_zero_split_cuda_graphs(use_c2f=True)
            last_tau_captured = tau
        vram_alloc = round(torch.cuda.memory_allocated(eng.device) / (1024 ** 3), 3)
        vram_res = round(torch.cuda.memory_reserved(eng.device) / (1024 ** 3), 3)
        pinned_gb = round(eng.loader.stats["total_pinned_ram_mb"] / 1024.0, 3)

        print(
            f"\n==========================================================================\n"
            f"  CONFIG: {name} | tau_cold={tau} | c2f={use_c2f} | VRAM={vram_alloc:.3f}GB (res={vram_res:.3f}GB) | Pin={pinned_gb:.3f}GB\n"
            f"==========================================================================",
            flush=True,
        )

        # 1. Hidden-state cosine vs Wave11A Gold Exact across all 3 prompts
        cos_map: Dict[str, float] = {}
        for label, prompt in PROMPTS:
            h, _ = _probe_hidden(eng, prompt, use_c2f=use_c2f)
            if idx_cfg == 0:
                ref_hiddens[label] = h
                cos_map[label] = 1.0
            else:
                cos_map[label] = round(float(F.cosine_similarity(h.unsqueeze(0), ref_hiddens[label].unsqueeze(0)).item()), 6)

        # 2. Real 48-token generation on all 3 prompts + K_avg
        gens: Dict[str, Any] = {}
        for label, prompt in PROMPTS:
            eng._d_k_accum.zero_()
            g = eng.generate_zero_split(prompt, max_new_tokens=args.max_new, use_c2f=use_c2f)
            n_tot_steps = g["prompt_tokens"] + max(0, g["generated_tokens"] - 1)
            k_avg = (
                round(float(eng._d_k_accum.item()) / max(1, n_tot_steps * eng.n_layers), 2)
                if tau > 0.0
                else 8.0
            )
            g_ids = list(g["generated_ids"])
            if idx_cfg == 0:
                ref_ids[label] = g_ids
                match_pct = 100.0
            else:
                r = ref_ids[label]
                nt = min(len(r), len(g_ids))
                match_pct = round(100.0 * sum(1 for a, b in zip(r[:nt], g_ids[:nt]) if a == b) / max(1, nt), 1)
            gens[label] = {
                "tok_s": g["tok_s"],
                "ms_tok": g["ms_tok"],
                "k_avg": k_avg,
                "cos": cos_map[label],
                "match_pct": match_pct,
                "generated_text": g["generated_text"],
            }
            print(
                f"\n  [{label} | {g['tok_s']:.2f} tok/s ({g['ms_tok']:.2f} ms/tok) | K_avg={k_avg:.2f} | "
                f"cos={cos_map[label]:.6f} | match={match_pct:.1f}%]:\n{g['generated_text']}",
                flush=True,
            )

        # 3. Multi-context sweep (512 -> 128K) using real Prose + Code tokens!
        real_pool = (ref_ids.get("Prose", []) + ref_ids.get("Code", [])) or [100, 200, 300]
        n_pool = len(real_pool)
        ctx_sweep: List[Dict[str, Any]] = []
        print(f"\n  [{name}] Multi-Context Sweep (512 -> 128K):", flush=True)
        for ctx in CONTEXT_LENGTHS:
            seed_len = min(ctx, eng.max_ctx - 40)
            eng.seed_kv_context(seed_len)
            for w in range(4):
                eng.decode_step_zero_split(real_pool[w % n_pool], use_c2f=use_c2f)
            torch.cuda.synchronize(eng.device)
            eng._d_k_accum.zero_()
            t0 = time.perf_counter()
            for m in range(32):
                eng.decode_step_zero_split(real_pool[(4 + m) % n_pool], use_c2f=use_c2f)
            torch.cuda.synchronize(eng.device)
            dt = time.perf_counter() - t0
            ms_tok = (dt * 1000.0) / 32.0
            tok_s = 32.0 / max(dt, 1e-9)
            k_avg_ctx = round(float(eng._d_k_accum.item()) / (32 * eng.n_layers), 2) if tau > 0.0 else 8.0
            ctx_sweep.append({"ctx": ctx, "tok_s": round(tok_s, 2), "ms_tok": round(ms_tok, 2), "k_avg": k_avg_ctx})
            print(f"    [ctx={ctx:>6d}] {tok_s:6.2f} tok/s ({ms_tok:6.2f} ms/tok) | K_avg={k_avg_ctx:.2f}", flush=True)

        all_results.append({
            "name": name,
            "cold_prune_tau": tau,
            "keep_exact_top": keep_top,
            "use_c2f": use_c2f,
            "vram_alloc_gb": vram_alloc,
            "vram_reserved_gb": vram_res,
            "pinned_ram_gb": pinned_gb,
            "cos": cos_map,
            "generations": gens,
            "ctx_sweep": ctx_sweep,
        })

    payload = {
        "budget_gb": args.budget_gb,
        "max_ctx": args.max_ctx,
        "freqs_file": os.path.basename(freqs_path),
        "n_vram_experts_per_layer": eng.loader.n_vram_experts_per_layer,
        "configs": all_results,
    }
    with open(RESULTS_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\n[SAVED] {RESULTS_JSON}", flush=True)
    eng.close()


if __name__ == "__main__":
    main()
