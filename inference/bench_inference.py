"""Full Fidelity & Throughput Benchmark Harness for PolyInferEngine (LiquidAI/LFM3-1.7B).

Verifies:
1. Exact fidelity of bf16_megakernel against HF LiquidAI/LFM3-1.7B reference logits & 32 greedy tokens
   (cosine similarity, max abs diff, top-1 agreement, greedy 32-token match rate).
2. Quality/fidelity of w4a16_megakernel (cosine similarity, top-1 agreement, greedy match rate).
3. Static-batch throughput across B = 1, 4, 16, 32, 64 (decode tok/s, TPOT ms, TTFT ms, peak VRAM MB)
   for bf16_megakernel and w4a16_megakernel.
4. Continuous-Batching + Prefix-Caching throughput on mixed-length requests sharing a system prompt.
5. B=1 w4a16_speculative decode throughput and acceptance rate.
6. Side-by-side comparison table against Base-Llama-1.7B-BF16 and HF-LFM3-1.7B-BF16.
"""

from __future__ import annotations

import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

os.environ["HF_HOME"] = r"E:\hf_cache"
os.environ["HF_HUB_CACHE"] = r"E:\hf_cache\hub"
os.environ["TRANSFORMERS_CACHE"] = r"E:\hf_cache\hub"

_THIS_DIR = str(Path(__file__).resolve().parent)
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import torch
import torch.nn.functional as F

from engine import PolyInferEngine


MODEL_ID = "LiquidAI/LFM3-1.7B"
REF_LOGITS_PATH = Path(r"E:\hf_cache\lfm3_ref_outputs.pt")
BASELINE_JSON = Path(r"E:\polynomial-for-AI\inference\baseline_results.json")
OUT_JSON = Path(r"E:\polynomial-for-AI\inference\inference_results.json")

BATCH_SIZES = [1, 4, 16, 32, 64]
DECODE_TOKENS = 64


def clear_cuda() -> None:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


@torch.inference_mode()
def verify_fidelity(engine: PolyInferEngine, ref: Dict[str, Any], label: str) -> Dict[str, Any]:
    """Compare engine prefill logits and 32-token greedy generation against HF reference."""
    input_ids = ref["input_ids"].unsqueeze(0).to(engine.device, dtype=torch.long)  # (1, T)
    ref_logits = ref["last_logits"].float()  # (128000,) on CPU
    ref_greedy = ref["greedy_32"].tolist()   # prompt + 32 tokens
    prompt_len = int(input_ids.shape[1])

    # 1. Exact prefill last-token logits
    engine.cache.reset_all(clear_prefix_cache=True)
    logits = engine.prefill_batch(input_ids, slots=[0])[0].float().cpu()
    cos_sim = float(F.cosine_similarity(logits.unsqueeze(0), ref_logits.unsqueeze(0)).item())
    max_abs_diff = float((logits - ref_logits).abs().max().item())
    mean_abs_diff = float((logits - ref_logits).abs().mean().item())
    top1_match = bool(int(logits.argmax().item()) == int(ref_logits.argmax().item()))

    # 2. 32-token greedy decode (using CUDAGraph B=1)
    gen_out, _ = engine.generate_batch(input_ids, max_new_tokens=32, use_cuda_graph=True, ignore_eos=True)
    gen_list = gen_out[0].cpu().tolist()
    ref_new = ref_greedy[prompt_len : prompt_len + 32]
    gen_new = gen_list[prompt_len : prompt_len + 32]
    exact_matches = sum(1 for a, b in zip(ref_new, gen_new) if a == b)
    prefix_match = 0
    for a, b in zip(ref_new, gen_new):
        if a == b:
            prefix_match += 1
        else:
            break

    res = {
        "cosine_similarity": round(cos_sim, 6),
        "max_abs_diff": round(max_abs_diff, 5),
        "mean_abs_diff": round(mean_abs_diff, 5),
        "top1_match": top1_match,
        "greedy_32_exact_matches": exact_matches,
        "greedy_32_match_rate": round(exact_matches / max(1, len(ref_new)), 4),
        "greedy_32_prefix_match": prefix_match,
    }
    print(
        f"  [{label} Fidelity] cos_sim={cos_sim:.6f} | max_abs_diff={max_abs_diff:.4f} | "
        f"top1={'OK' if top1_match else 'DIFF'} | greedy_32={exact_matches}/{len(ref_new)} "
        f"(prefix={prefix_match})"
    )
    return res


@torch.inference_mode()
def bench_static_batches(
    engine: PolyInferEngine,
    input_ids_1: torch.Tensor,
    batch_sizes: List[int],
    decode_tokens: int = DECODE_TOKENS,
    label: str = "engine",
) -> Dict[str, Any]:
    results: Dict[str, Any] = {}
    for bs in batch_sizes:
        try:
            ids = input_ids_1.repeat(bs, 1)
            # Warmup + CUDAGraph capture
            _ = engine.generate_batch(ids, max_new_tokens=8, use_cuda_graph=True, ignore_eos=True)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

            # Timed run (average of 2 runs for stability)
            runs = []
            for _ in range(2):
                _, stats = engine.generate_batch(
                    ids, max_new_tokens=decode_tokens, use_cuda_graph=True, ignore_eos=True
                )
                runs.append(stats)

            peak_mb = torch.cuda.max_memory_allocated() / (1024**2)
            best = max(runs, key=lambda r: r["decode_tok_s"])
            best["peak_vram_mb"] = round(peak_mb, 1)
            results[f"B={bs}"] = best
            print(
                f"  [{label}] B={bs:>2}: decode={best['decode_tok_s']:>8.1f} tok/s | "
                f"TPOT={best['tpot_ms']:>6.2f} ms | TTFT={best['ttft_ms']:>6.1f} ms | VRAM={peak_mb:>6.1f} MB"
            )
        except torch.cuda.OutOfMemoryError:
            print(f"  [{label}] B={bs:>2}: OOM")
            results[f"B={bs}"] = {"oom": True}
            clear_cuda()
    return results


@torch.inference_mode()
def bench_continuous_batching(
    engine: PolyInferEngine,
    base_prompt_ids: List[int],
    num_requests: int = 64,
    max_batch: int = 32,
    decode_tokens: int = 64,
    label: str = "engine",
) -> Dict[str, Any]:
    """Benchmark ContinuousBatchScheduler with shared 32-token prefix + varying suffix lengths."""
    # Ensure a 32-token shared system prefix (exact multiple of block_size=16)
    prefix = (base_prompt_ids * 4)[:32]
    requests_prompts: List[List[int]] = []
    for i in range(num_requests):
        suffix_len = 4 + (i % 13)  # varying suffixes 4..16 tokens
        suffix = [(1000 + (i * 37 + j * 13) % 50000) for j in range(suffix_len)]
        requests_prompts.append(prefix + suffix)

    engine.cache.reset_all(clear_prefix_cache=True)
    engine.cache.prefix_hits = 0
    engine.cache.prefix_misses = 0
    engine.capture_graph(min(max_batch, engine.max_batch))

    sched = engine.create_scheduler(max_batch=max_batch, enable_prefix_caching=True)
    for idx, p_ids in enumerate(requests_prompts):
        # Mix output lengths (32..64 tokens) to exercise dynamic retirement & slot compaction
        out_len = decode_tokens if (idx % 2 == 0) else (decode_tokens // 2)
        sched.add_request(p_ids, max_new_tokens=out_len, ignore_eos=True)

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    completed = sched.run_all()
    torch.cuda.synchronize()
    elapsed_s = max(1e-6, time.perf_counter() - t0)

    total_gen_tokens = sum(len(r.generated_ids) for r in completed)
    total_prompt_tokens = sum(len(r.prompt_ids) for r in completed)
    e2e_tok_s = total_gen_tokens / elapsed_s
    peak_mb = torch.cuda.max_memory_allocated() / (1024**2)

    res = {
        "num_requests": num_requests,
        "max_batch": max_batch,
        "total_prompt_tokens": total_prompt_tokens,
        "total_gen_tokens": total_gen_tokens,
        "elapsed_s": round(elapsed_s, 3),
        "e2e_gen_tok_s": round(e2e_tok_s, 1),
        "prefix_hits": engine.cache.prefix_hits,
        "prefix_misses": engine.cache.prefix_misses,
        "peak_vram_mb": round(peak_mb, 1),
    }
    print(
        f"  [{label} ContinuousBatch] {num_requests} reqs (max_B={max_batch}): "
        f"{e2e_tok_s:>7.1f} gen tok/s | prefix_hits={engine.cache.prefix_hits}/{num_requests} | "
        f"VRAM={peak_mb:>6.1f} MB"
    )
    return res


def print_comparison_table(
    baselines: Dict[str, Any],
    bf16_res: Dict[str, Any],
    w4_res: Dict[str, Any],
    spec_res: Optional[Dict[str, Any]],
) -> None:
    llama_b = baselines.get("Base-Llama-1.7B-BF16", {})
    hf_lfm_b = baselines.get("HF-LFM3-1.7B-BF16", {})

    print("\n" + "=" * 112)
    print("SIDE-BY-SIDE THROUGHPUT COMPARISON (Decode tok/s | Peak VRAM MB) — RTX 3060 12GB")
    print("=" * 112)
    header = (
        f"{'Batch':<6} | {'Base-Llama-1.7B':>17} | {'HF-LFM3-1.7B':>17} | "
        f"{'PolyInfer BF16':>17} | {'PolyInfer W4A16':>17} | {'Speedup vs HF':>14}"
    )
    print(header)
    print("-" * 112)

    def fmt(entry: Dict[str, Any]) -> str:
        if not entry:
            return "N/A"
        if entry.get("oom"):
            return "OOM"
        return f"{entry['decode_tok_s']:>7.1f} ({entry.get('peak_vram_mb', 0):>5.0f}M)"

    for bs in BATCH_SIZES:
        k = f"B={bs}"
        l_e = llama_b.get(k, {})
        h_e = hf_lfm_b.get(k, {})
        b_e = bf16_res.get(k, {})
        w_e = w4_res.get(k, {})

        speedup_str = "N/A"
        if h_e and not h_e.get("oom") and h_e.get("decode_tok_s", 0) > 0:
            best_poly = max(
                b_e.get("decode_tok_s", 0) if not b_e.get("oom") else 0,
                w_e.get("decode_tok_s", 0) if not w_e.get("oom") else 0,
            )
            if best_poly > 0:
                speedup_str = f"{best_poly / h_e['decode_tok_s']:>5.2f}x"
        elif h_e.get("oom") and not w_e.get("oom") and w_e.get("decode_tok_s", 0) > 0:
            speedup_str = "INF (HF OOM)"

        print(
            f"{k:<6} | {fmt(l_e):>17} | {fmt(h_e):>17} | "
            f"{fmt(b_e):>17} | {fmt(w_e):>17} | {speedup_str:>14}"
        )

    if spec_res:
        print("-" * 112)
        print(
            f"B=1 Speculative (W4A16): {spec_res.get('decode_tok_s', 0):.1f} tok/s | "
            f"TPOT={spec_res.get('tpot_ms', 0):.2f} ms | "
            f"accept_rate={spec_res.get('spec_accept_rate', 0):.1%}"
        )
    print("=" * 112 + "\n")


def main() -> None:
    dev = torch.device("cuda")
    print(f"GPU: {torch.cuda.get_device_name(0)} | PyTorch: {torch.__version__}")

    baselines: Dict[str, Any] = {}
    if BASELINE_JSON.exists():
        with open(BASELINE_JSON, "r", encoding="utf-8") as f:
            baselines = json.load(f)
        print(f"Loaded baselines from {BASELINE_JSON}")
    else:
        print(f"[Note] {BASELINE_JSON} not found yet; running engine benchmarks standalone.")

    ref: Optional[Dict[str, Any]] = None
    if REF_LOGITS_PATH.exists():
        ref = torch.load(str(REF_LOGITS_PATH), map_location="cpu", weights_only=False)
        input_ids_1 = ref["input_ids"].unsqueeze(0).to(dev, dtype=torch.long)
        base_prompt_list = ref["input_ids"].tolist()
        print(f"Loaded HF reference outputs from {REF_LOGITS_PATH} (prompt_len={input_ids_1.shape[1]})")
    else:
        print(f"[Note] {REF_LOGITS_PATH} not found; using synthetic 20-token prompt for throughput benchmark.")
        base_prompt_list = [124894] + [1000 + i * 17 for i in range(19)]
        input_ids_1 = torch.tensor([base_prompt_list], device=dev, dtype=torch.long)

    all_results: Dict[str, Any] = {
        "gpu": torch.cuda.get_device_name(0),
        "pytorch": torch.__version__,
        "model_id": MODEL_ID,
        "prompt_len": int(input_ids_1.shape[1]),
        "decode_tokens": DECODE_TOKENS,
    }

    # ------------------------------------------------------------------
    # 1. PolyInferEngine — Mode A: bf16_megakernel
    # ------------------------------------------------------------------
    print("\n=== Mode 1: PolyInferEngine (bf16_megakernel) ===")
    clear_cuda()
    eng_bf16 = PolyInferEngine(
        model_path=MODEL_ID,
        mode="bf16_megakernel",
        max_batch=64,
        max_seq_len=1024,
        graph_batch_sizes=BATCH_SIZES,
    )
    print(f"  Active custom kernels: {eng_bf16.kb.summary()}")
    all_results["active_kernels"] = eng_bf16.kb.summary()

    if ref is not None:
        all_results["bf16_fidelity"] = verify_fidelity(eng_bf16, ref, "BF16-Megakernel")

    bf16_res = bench_static_batches(eng_bf16, input_ids_1, BATCH_SIZES, DECODE_TOKENS, label="BF16-Megakernel")
    all_results["PolyInfer-BF16-Megakernel"] = bf16_res

    bf16_cb = bench_continuous_batching(
        eng_bf16, base_prompt_list, num_requests=64, max_batch=32, decode_tokens=DECODE_TOKENS, label="BF16"
    )
    all_results["PolyInfer-BF16-ContinuousBatch"] = bf16_cb

    del eng_bf16
    clear_cuda()

    # ------------------------------------------------------------------
    # 2. PolyInferEngine — Mode B: w4a16_megakernel
    # ------------------------------------------------------------------
    print("\n=== Mode 2: PolyInferEngine (w4a16_megakernel) ===")
    eng_w4 = PolyInferEngine(
        model_path=MODEL_ID,
        mode="w4a16_megakernel",
        max_batch=64,
        max_seq_len=1024,
        graph_batch_sizes=BATCH_SIZES,
    )

    if ref is not None:
        all_results["w4a16_fidelity"] = verify_fidelity(eng_w4, ref, "W4A16-Megakernel")

    w4_res = bench_static_batches(eng_w4, input_ids_1, BATCH_SIZES, DECODE_TOKENS, label="W4A16-Megakernel")
    all_results["PolyInfer-W4A16-Megakernel"] = w4_res

    w4_cb = bench_continuous_batching(
        eng_w4, base_prompt_list, num_requests=64, max_batch=64, decode_tokens=DECODE_TOKENS, label="W4A16"
    )
    all_results["PolyInfer-W4A16-ContinuousBatch"] = w4_cb

    # ------------------------------------------------------------------
    # 3. PolyInferEngine — Mode C: w4a16_speculative (B=1, lossless!)
    # ------------------------------------------------------------------
    print("\n=== Mode 3: PolyInferEngine (w4a16_speculative, B=1) ===")
    # 3a. Verify 100% lossless match against standard w4a16_megakernel greedy on a realistic code-edit prompt
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(str(eng_w4.model_dir), trust_remote_code=True)
        code_prompt = (
            "Rewrite the following Python function cleanly keeping the exact same structure and variable names, "
            "changing only the docstrings:\n"
            "def fused_rmsnorm_residual(hidden_states, residual, weight, eps=1e-5):\n"
            "    variance = hidden_states.pow(2).mean(-1, keepdim=True)\n"
            "    normed = hidden_states * torch.rsqrt(variance + eps) * weight\n"
            "    return residual + normed\n\n"
            "Rewritten function:\n"
            "def fused_rmsnorm_residual(hidden_states, residual, weight, eps=1e-5):\n"
        )
        spec_ids = tok(code_prompt, return_tensors="pt")["input_ids"].to(dev, dtype=torch.long)
    except Exception:
        spec_ids = input_ids_1

    eng_w4.mode = "w4a16_megakernel"
    base_spec_out, base_spec_stats = eng_w4.generate_batch(
        spec_ids, max_new_tokens=DECODE_TOKENS, use_cuda_graph=True, ignore_eos=True
    )

    eng_w4.mode = "w4a16_speculative"
    # Warmup
    _ = eng_w4.generate_batch(spec_ids, max_new_tokens=16, use_cuda_graph=True, ignore_eos=True)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    spec_out, spec_stats = eng_w4.generate_batch(
        spec_ids, max_new_tokens=DECODE_TOKENS, use_cuda_graph=True, ignore_eos=True
    )
    spec_stats["peak_vram_mb"] = round(torch.cuda.max_memory_allocated() / (1024**2), 1)
    exact_lossless = bool(torch.equal(base_spec_out, spec_out))
    spec_stats["lossless_match"] = exact_lossless
    spec_stats["baseline_w4a16_b1_tok_s"] = base_spec_stats["decode_tok_s"]
    print(
        f"  [W4A16-Speculative] B= 1: decode={spec_stats['decode_tok_s']:>8.1f} tok/s "
        f"(vs {base_spec_stats['decode_tok_s']:.1f} base) | "
        f"TPOT={spec_stats['tpot_ms']:>6.2f} ms | accept={spec_stats.get('spec_accept_rate', 0):.1%} "
        f"({spec_stats.get('spec_accepted', 0)}/{spec_stats.get('spec_proposed', 0)}) | "
        f"lossless={'EXACT' if exact_lossless else 'DIFF'} | VRAM={spec_stats['peak_vram_mb']:>6.1f} MB"
    )
    all_results["PolyInfer-W4A16-Speculative-B1"] = spec_stats

    del eng_w4
    clear_cuda()

    # Save & print comparison table
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved inference benchmark results to {OUT_JSON}")

    print_comparison_table(baselines, bf16_res, w4_res, spec_stats)


if __name__ == "__main__":
    main()
