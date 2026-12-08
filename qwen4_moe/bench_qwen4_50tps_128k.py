"""Wave 8 Ultra Benchmark: >= 50.0 tok/s at 131,072 (128K) Context on RTX 3060 12 GB!

Single-load session (--budget-gb 7.3, max_ctx=131072, token_embd_on_cpu=True, compress_hc_w4=True,
compress_backbone_w4=True, kv_mode="int4", use_dp4a=True, use_wave8_ultra=True, C2F-128 + Hot-1024):
  - Wave 8A: Full K=8, vram_router_mode="exact", qsa_top_k=2048, C2F-128
  - Wave 8B: Adaptive K_dyn in [4..8], tau_cum=0.88, vram_router_mode="vram_tail", qsa_top_k=2048, C2F-128
  - Wave 8C: Ultra K_dyn in [4..6], tau_cum=0.82, vram_router_mode="vram_only", qsa_top_k=1024, C2F-128

For each config:
  1. Real 48-token Prose & Code generation + hidden-state cosine vs Wave 8A.
  2. Multi-context B=1 sweep across 512, 4096, 16384, 32768, 65536 (64K), 131072 (128K).
  3. Per-component GPU breakdown on 1 token at 128K (hc_80x, gdn_30L, qsa_10L, moe_40L, ple_1L, lm_head).
  4. Saves results to `E:\\polynomial-for-AI\\qwen4_moe\\wave8_50tps_128k_results.json`.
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
C2F128_PATH = r"E:\models\Qwen4-35B-A3B-UD-IQ2_S\c2f_lm_head_r128.pt"
RESULTS_JSON = os.path.join(_THIS_DIR, "wave8_50tps_128k_results.json")


CONFIGS = [
    {
        "name": "Wave8A_Exact_K8_QSA2048",
        "top_k": 8,
        "min_k": 8,
        "tau_cum": 1.0,
        "vram_router_mode": "exact",
        "qsa_top_k": 2048,
    },
    {
        "name": "Wave8B_Adaptive_VRAMTail_K4to8_QSA2048",
        "top_k": 8,
        "min_k": 4,
        "tau_cum": 0.88,
        "vram_router_mode": "vram_tail",
        "qsa_top_k": 2048,
    },
    {
        "name": "Wave8C_Ultra_VRAMOnly_K4to6_QSA1024",
        "top_k": 6,
        "min_k": 4,
        "tau_cum": 0.82,
        "vram_router_mode": "vram_only",
        "qsa_top_k": 1024,
    },
]


def _format_chat(prompt: str) -> str:
    return (
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
        f"<|im_start|>user\n{prompt}<|im_end|>\n"
        "<|im_start|>assistant\n<think></think>"
    )


@torch.inference_mode()
def capture_probe_hidden(engine: Qwen4MoEEngine, prompt: str) -> Tuple[torch.Tensor, int]:
    engine.reset_state()
    ids = engine.loader.tokenizer.encode(_format_chat(prompt))
    top1 = -1
    for tid in ids:
        top1 = engine.decode_step_zero_split(tid, use_c2f=True)
    return engine._cur.detach().float().clone(), top1


def main() -> None:
    parser = argparse.ArgumentParser(description="Wave 8 Ultra >= 50 tok/s @ 128K Benchmark")
    parser.add_argument("--budget-gb", type=float, default=7.3)
    parser.add_argument("--max-new", type=int, default=48)
    args = parser.parse_args()

    assert torch.cuda.is_available(), "CUDA is required!"
    print(f"=== Qwen4-35B-A3B Wave 8 Ultra Benchmark (budget={args.budget_gb} GB, max_ctx=131072, max_new={args.max_new}) ===")

    t_load0 = time.perf_counter()
    engine = Qwen4MoEEngine(
        vram_expert_budget_gb=args.budget_gb,
        max_ctx=131072,
        load_mtp=False,
        device="cuda:0",
        use_c2f_lm_head=True,
        c2f_lm_head_path=C2F128_PATH,
        use_dma_staging=False,
        use_lru_cache=False,
        tau_cold=0.0,
        use_dp4a=True,
        compress_hc_w4=True,
        compress_backbone_w4=True,
        token_embd_on_cpu=True,
        kv_mode="int4",
        adaptive_topk_tau=1.0,
        adaptive_topk_min_k=8,
        use_wave8_ultra=True,
        vram_router_mode="exact",
        qsa_top_k=2048,
        profile_expert_freqs=False,
        verbose=True,
    )
    load_s = time.perf_counter() - t_load0

    # Zero-spike in-place Zipfian repack (~175/256 experts/layer in VRAM -> 99.85%+ hit rate!)
    assert os.path.exists(EXPERT_FREQS_PT), f"Missing {EXPERT_FREQS_PT}!"
    freqs = torch.load(EXPERT_FREQS_PT, map_location="cpu", weights_only=True)
    repack_stats = engine.apply_zipf_repack(freqs, preserve_layer_capacities=True)

    vram_alloc_gb = torch.cuda.memory_allocated(engine.device) / (1024 ** 3)
    vram_res_gb = torch.cuda.memory_reserved(engine.device) / (1024 ** 3)
    pinned_gb = engine.loader.stats["total_pinned_ram_mb"] / 1024.0
    print(
        f"\n[Memory After Load + W4 + Repack] VRAM alloc={vram_alloc_gb:.3f} GB (res={vram_res_gb:.3f} GB) | "
        f"PinnedRAM={pinned_gb:.3f} GB | Experts={engine.loader.n_vram_experts_per_layer}/256 VRAM | "
        f"SSD-Engram={'ON' if engine.loader.engram.available else 'OFF'}",
        flush=True,
    )

    ref_h_prose: Optional[torch.Tensor] = None
    ref_h_code: Optional[torch.Tensor] = None
    ref_top1_prose: Optional[int] = None
    ref_top1_code: Optional[int] = None
    real_tokens_pool: List[int] = []

    all_config_results: List[Dict[str, Any]] = []

    for cfg in CONFIGS:
        name = cfg["name"]
        print(f"\n==========================================================================")
        print(f"  CONFIG: {name}")
        print(f"==========================================================================")

        engine.top_k = int(cfg["top_k"])
        engine.adaptive_topk_min_k = int(cfg["min_k"])
        engine.adaptive_topk_tau = float(cfg["tau_cum"])
        engine.vram_router_mode = str(cfg["vram_router_mode"])
        engine.qsa_top_k = int(cfg["qsa_top_k"])

        # Re-capture ONLY the 2 graphs (~1.5s) for this config
        cap_stats = engine.capture_zero_split_cuda_graphs(use_c2f=True)

        # 1. Hidden-state cosine vs Wave 8A
        h_prose, t1_prose = capture_probe_hidden(engine, PROSE_PROMPT)
        h_code, t1_code = capture_probe_hidden(engine, CODE_PROMPT)
        if ref_h_prose is None:
            ref_h_prose, ref_top1_prose = h_prose, t1_prose
            ref_h_code, ref_top1_code = h_code, t1_code
            cos_prose, cos_code = 1.0, 1.0
        else:
            cos_prose = float(F.cosine_similarity(h_prose.unsqueeze(0), ref_h_prose.unsqueeze(0)).item())
            cos_code = float(F.cosine_similarity(h_code.unsqueeze(0), ref_h_code.unsqueeze(0)).item())
        print(
            f"  [Fidelity vs 8A] Prose cos={cos_prose:.6f} (top1={t1_prose}/{ref_top1_prose}) | "
            f"Code cos={cos_code:.6f} (top1={t1_code}/{ref_top1_code})",
            flush=True,
        )

        # 2. Real 48-token Prose & Code Generation
        gens: List[Dict[str, Any]] = []
        for label, prompt in (("Prose", PROSE_PROMPT), ("Code", CODE_PROMPT)):
            g = engine.generate_zero_split(prompt, max_new_tokens=args.max_new, use_c2f=True)
            gens.append({k: v for k, v in g.items() if k != "generated_ids"})
            if not real_tokens_pool and label == "Prose":
                real_tokens_pool = list(g["generated_ids"])
            print(f"\n[{name} — {label} | {g['tok_s']:.2f} tok/s | {g['ms_tok']:.2f} ms/tok]:")
            print(g["generated_text"], flush=True)

        if not real_tokens_pool:
            real_tokens_pool = [100, 200, 300, 400]

        # 3. Multi-Context B=1 Sweep (512 -> 128K!)
        print(f"\n  [{name}] Multi-Context B=1 Sweep (512 -> 128K, {WARMUP_STEPS} warmup + {MEASURE_STEPS} measured):")
        print(f"    {'Context':>8s} | {'ms/tok':>10s} | {'tok/s':>10s} | {'VRAM (GB)':>10s}")
        print("    " + "-" * 48)

        ctx_rows: List[Dict[str, Any]] = []
        n_pool = len(real_tokens_pool)
        for ctx in CONTEXT_LENGTHS:
            seed_len = min(ctx, engine.max_ctx - WARMUP_STEPS - MEASURE_STEPS - 2)
            engine.seed_kv_context(seed_len)

            for w in range(WARMUP_STEPS):
                engine.decode_step_zero_split(real_tokens_pool[w % n_pool], use_c2f=True)
            torch.cuda.synchronize(engine.device)

            t0 = time.perf_counter()
            for m in range(MEASURE_STEPS):
                engine.decode_step_zero_split(real_tokens_pool[(WARMUP_STEPS + m) % n_pool], use_c2f=True)
            torch.cuda.synchronize(engine.device)
            dt = time.perf_counter() - t0

            ms_tok = (dt * 1000.0) / MEASURE_STEPS
            tok_s = MEASURE_STEPS / max(dt, 1e-9)
            cur_vram_gb = torch.cuda.memory_allocated(engine.device) / (1024 ** 3)
            print(f"    {ctx:>8d} | {ms_tok:>10.2f} | {tok_s:>10.2f} | {cur_vram_gb:>10.3f}", flush=True)
            ctx_rows.append(
                {
                    "ctx": ctx,
                    "seed_len": seed_len,
                    "ms_tok": round(ms_tok, 2),
                    "tok_s": round(tok_s, 2),
                    "vram_gb": round(cur_vram_gb, 3),
                }
            )

        # 4. Per-component GPU breakdown on 1 token at 128K!
        breakdown_128k = engine.profile_wave8_ultra_1step(token_id=real_tokens_pool[0])
        print(f"  [{name} 128K Breakdown (ms)]: {breakdown_128k}", flush=True)

        all_config_results.append(
            {
                "config": cfg,
                "capture": cap_stats,
                "fidelity_vs_8a": {
                    "prose_cos": round(cos_prose, 6),
                    "code_cos": round(cos_code, 6),
                    "prose_top1_match": (t1_prose == ref_top1_prose),
                    "code_top1_match": (t1_code == ref_top1_code),
                },
                "generations": gens,
                "context_sweep_512_to_128k": ctx_rows,
                "breakdown_128k_ms": breakdown_128k,
            }
        )

    results = {
        "gpu": torch.cuda.get_device_name(0),
        "vram_expert_budget_gb": args.budget_gb,
        "max_ctx": 131072,
        "load_time_s": round(load_s, 2),
        "vram_allocated_gb": round(torch.cuda.memory_allocated(engine.device) / (1024 ** 3), 3),
        "vram_reserved_gb": round(torch.cuda.memory_reserved(engine.device) / (1024 ** 3), 3),
        "pinned_ram_gb": round(pinned_gb, 3),
        "n_vram_experts_per_layer": engine.loader.n_vram_experts_per_layer,
        "ssd_engram_available": engine.loader.engram.available,
        "zipf_repack": repack_stats,
        "configs": all_config_results,
    }
    with open(RESULTS_JSON, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved Wave 8 Ultra 50+ tok/s @ 128K results to {RESULTS_JSON}")

    engine.close()


if __name__ == "__main__":
    main()
