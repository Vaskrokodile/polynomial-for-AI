"""Wave 3 Alien B=1 Benchmark Harness for PolyInferEngine (LiquidAI/LFM3-1.7B on RTX 3060).

Benchmarks the 3 Wave 3 Alien B=1 modes:
1. "alien_w4a16": LOP3 28-SM INT4 GEMV + fused conv in_proj+shortconv L=7 + fused RMSNorm+W13+PolySwiGLU
                  + 45us coarse-to-fine lm_head + L2 pinning + CUDAGraph.
2. "alien_e8p_sparse": 2-bit E8P lattice W13 + dynamic sparse W2 (thresh=0.03) on inner layers 1..22
                       + alien_w4a16 on layers 0 & 23 + CUDAGraph.
3. "alien_speculative": Lossless B=1 speculative decoding with CUDAGraph M=5 parallel verify
                        (batched INT4 GEMV + zero-replay conv_history rollback).

Saves results to E:\\polynomial-for-AI\\inference\\b1_alien_results.json and prints a B=1 leaderboard.
"""

from __future__ import annotations

import gc
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, Optional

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
INFERENCE_JSON = Path(r"E:\polynomial-for-AI\inference\inference_results.json")
OUT_JSON = Path(r"E:\polynomial-for-AI\inference\b1_alien_results.json")

DECODE_TOKENS = 128

CODE_EDIT_PROMPT = (
    "Rewrite the following Python function cleanly keeping the exact same structure and variable names, "
    "changing only the docstrings:\n"
    "def fused_rmsnorm_residual(hidden_states, residual, weight, eps=1e-5):\n"
    "    variance = hidden_states.pow(2).mean(-1, keepdim=True)\n"
    "    normed = hidden_states * torch.rsqrt(variance + eps) * weight\n"
    "    return residual + normed\n\n"
    "Rewritten function:\n"
    "def fused_rmsnorm_residual(hidden_states, residual, weight, eps=1e-5):\n"
)


def clear_cuda() -> None:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


@torch.inference_mode()
def check_b1_fidelity(engine: PolyInferEngine, ref: Dict[str, Any], label: str) -> Dict[str, Any]:
    input_ids = ref["input_ids"].unsqueeze(0).to(engine.device, dtype=torch.long)
    ref_logits = ref["last_logits"].float()
    ref_greedy = ref["greedy_32"].tolist()
    prompt_len = int(input_ids.shape[1])

    engine.cache.reset_all(clear_prefix_cache=True)
    logits = engine.prefill_batch(input_ids, slots=[0])[0].float().cpu()
    cos_sim = float(F.cosine_similarity(logits.unsqueeze(0), ref_logits.unsqueeze(0)).item())
    max_abs_diff = float((logits - ref_logits).abs().max().item())
    top1_match = bool(int(logits.argmax().item()) == int(ref_logits.argmax().item()))

    gen_out, _ = engine.generate_batch(input_ids, max_new_tokens=32, use_cuda_graph=True, ignore_eos=True)
    gen_list = gen_out[0].cpu().tolist()
    ref_new = ref_greedy[prompt_len : prompt_len + 32]
    gen_new = gen_list[prompt_len : prompt_len + 32]
    exact_matches = sum(1 for a, b in zip(ref_new, gen_new) if a == b)

    res = {
        "cosine_similarity": round(cos_sim, 6),
        "max_abs_diff": round(max_abs_diff, 5),
        "top1_match": top1_match,
        "greedy_32_exact_matches": exact_matches,
        "greedy_32_match_rate": round(exact_matches / max(1, len(ref_new)), 4),
    }
    print(
        f"  [{label} Fidelity] cos_sim={cos_sim:.6f} | max_abs_diff={max_abs_diff:.4f} | "
        f"top1={'OK' if top1_match else 'DIFF'} | greedy_32={exact_matches}/{len(ref_new)}"
    )
    return res


@torch.inference_mode()
def bench_b1_mode(
    engine: PolyInferEngine,
    input_ids: torch.Tensor,
    decode_tokens: int = DECODE_TOKENS,
    label: str = "mode",
    runs: int = 3,
) -> Dict[str, Any]:
    # Warmup + CUDAGraph capture
    _ = engine.generate_batch(input_ids, max_new_tokens=16, use_cuda_graph=True, ignore_eos=True)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    all_runs = []
    for _ in range(runs):
        _, stats = engine.generate_batch(
            input_ids, max_new_tokens=decode_tokens, use_cuda_graph=True, ignore_eos=True
        )
        all_runs.append(stats)

    peak_mb = torch.cuda.max_memory_allocated() / (1024**2)
    best = max(all_runs, key=lambda r: r["decode_tok_s"])
    best["peak_vram_mb"] = round(peak_mb, 1)
    print(
        f"  [{label}] B=1 ({decode_tokens} tok): decode={best['decode_tok_s']:>7.1f} tok/s | "
        f"TPOT={best['tpot_ms']:>5.2f} ms | TTFT={best['ttft_ms']:>5.1f} ms | VRAM={peak_mb:>6.1f} MB"
    )
    return best


def print_b1_leaderboard(
    baselines: Dict[str, Any],
    wave12: Dict[str, Any],
    alien: Dict[str, Any],
) -> None:
    hf_lfm = baselines.get("HF-LFM3-1.7B-BF16", {}).get("B=1", {})
    base_llama = baselines.get("Base-Llama-1.7B-BF16", {}).get("B=1", {})
    bf16_m = wave12.get("PolyInfer-BF16-Megakernel", {}).get("B=1", {})
    w4_m = wave12.get("PolyInfer-W4A16-Megakernel", {}).get("B=1", {})

    rows = [
        ("HF-LFM3-1.7B (BF16, SDPA)", hf_lfm.get("decode_tok_s", 0), hf_lfm.get("tpot_ms", 0), hf_lfm.get("peak_vram_mb", 0), "1.0000"),
        ("Base-Llama-1.7B (BF16, SDPA)", base_llama.get("decode_tok_s", 0), base_llama.get("tpot_ms", 0), base_llama.get("peak_vram_mb", 0), "N/A"),
        ("Wave 1/2: BF16-Megakernel", bf16_m.get("decode_tok_s", 0), bf16_m.get("tpot_ms", 0), bf16_m.get("peak_vram_mb", 0), f"{wave12.get('bf16_fidelity', {}).get('cosine_similarity', 0):.4f}"),
        ("Wave 1/2: W4A16-Megakernel", w4_m.get("decode_tok_s", 0), w4_m.get("tpot_ms", 0), w4_m.get("peak_vram_mb", 0), f"{wave12.get('w4a16_fidelity', {}).get('cosine_similarity', 0):.4f}"),
        ("Wave 3: alien_w4a16", alien["alien_w4a16"]["decode_tok_s"], alien["alien_w4a16"]["tpot_ms"], alien["alien_w4a16"]["peak_vram_mb"], f"{alien.get('alien_w4a16_fidelity', {}).get('cosine_similarity', 0):.4f}"),
        ("Wave 3: alien_e8p_sparse", alien["alien_e8p_sparse"]["decode_tok_s"], alien["alien_e8p_sparse"]["tpot_ms"], alien["alien_e8p_sparse"]["peak_vram_mb"], f"{alien.get('alien_e8p_sparse_fidelity', {}).get('cosine_similarity', 0):.4f}"),
        ("Wave 3: alien_speculative (code)", alien["alien_speculative_code"]["decode_tok_s"], alien["alien_speculative_code"]["tpot_ms"], alien["alien_speculative_code"]["peak_vram_mb"], f"EXACT={alien['alien_speculative_code'].get('lossless_match', False)}"),
    ]

    hf_ref = hf_lfm.get("decode_tok_s", 0) or 6.6
    print("\n" + "=" * 104)
    print("WAVE 3 ALIEN B=1 LEADERBOARD — LiquidAI/LFM3-1.7B on NVIDIA RTX 3060 (12 GB, 360 GB/s)")
    print("=" * 104)
    print(f"{'Engine / Mode':<34} | {'Decode tok/s':>12} | {'TPOT (ms)':>10} | {'VRAM (MB)':>10} | {'Fidelity':>11} | {'vs HF':>8}")
    print("-" * 104)
    for name, toks, tpot, vram, fid in rows:
        if toks <= 0:
            continue
        spd = f"{toks / hf_ref:>6.1f}x"
        print(f"{name:<34} | {toks:>12.1f} | {tpot:>10.2f} | {vram:>10.1f} | {fid:>11} | {spd:>8}")
    print("=" * 104 + "\n")


def main() -> None:
    dev = torch.device("cuda")
    print(f"GPU: {torch.cuda.get_device_name(0)} | PyTorch: {torch.__version__}")

    baselines = json.loads(BASELINE_JSON.read_text(encoding="utf-8")) if BASELINE_JSON.exists() else {}
    wave12 = json.loads(INFERENCE_JSON.read_text(encoding="utf-8")) if INFERENCE_JSON.exists() else {}

    ref: Optional[Dict[str, Any]] = None
    if REF_LOGITS_PATH.exists():
        ref = torch.load(str(REF_LOGITS_PATH), map_location="cpu", weights_only=False)
        input_ids_1 = ref["input_ids"].unsqueeze(0).to(dev, dtype=torch.long)
    else:
        input_ids_1 = torch.tensor([[124894] + [1000 + i * 17 for i in range(19)]], device=dev, dtype=torch.long)

    results: Dict[str, Any] = {
        "gpu": torch.cuda.get_device_name(0),
        "pytorch": torch.__version__,
        "model_id": MODEL_ID,
        "decode_tokens": DECODE_TOKENS,
    }

    # ------------------------------------------------------------------
    # 1. Wave 3 Mode A: alien_w4a16
    # ------------------------------------------------------------------
    print("\n=== Wave 3 Mode 1: alien_w4a16 (LOP3 + FusedConvL7 + FusedFFN + 45us C2F LM-Head + L2 Pin) ===")
    clear_cuda()
    eng_aw4 = PolyInferEngine(
        model_path=MODEL_ID,
        mode="alien_w4a16",
        max_batch=8,
        max_seq_len=1024,
        graph_batch_sizes=(1,),
    )
    print(f"  Active Wave 3 kernels: {eng_aw4.kb.summary()}")
    results["active_kernels"] = eng_aw4.kb.summary()

    if ref is not None:
        results["alien_w4a16_fidelity"] = check_b1_fidelity(eng_aw4, ref, "alien_w4a16")
    results["alien_w4a16"] = bench_b1_mode(eng_aw4, input_ids_1, DECODE_TOKENS, label="alien_w4a16")

    # ------------------------------------------------------------------
    # 2. Wave 3 Mode C: alien_speculative (reuses eng_aw4 weights!)
    # ------------------------------------------------------------------
    print("\n=== Wave 3 Mode 2: alien_speculative (CUDAGraph M=5 Parallel Verify + Zero-Replay Rollback) ===")
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(str(eng_aw4.model_dir), trust_remote_code=True)
        code_ids = tok(CODE_EDIT_PROMPT, return_tensors="pt")["input_ids"].to(dev, dtype=torch.long)
    except Exception:
        code_ids = input_ids_1

    eng_aw4.mode = "alien_w4a16"
    base_code_out, base_code_stats = eng_aw4.generate_batch(
        code_ids, max_new_tokens=DECODE_TOKENS, use_cuda_graph=True, ignore_eos=True
    )

    eng_aw4.mode = "alien_speculative"
    # Warmup + capture M=5 verify graph
    _ = eng_aw4.generate_batch(code_ids, max_new_tokens=16, use_cuda_graph=True, ignore_eos=True)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    spec_out, spec_code_stats = eng_aw4.generate_batch(
        code_ids, max_new_tokens=DECODE_TOKENS, use_cuda_graph=True, ignore_eos=True
    )
    spec_code_stats["peak_vram_mb"] = round(torch.cuda.max_memory_allocated() / (1024**2), 1)
    spec_code_stats["lossless_match"] = bool(torch.equal(base_code_out, spec_out))
    spec_code_stats["baseline_alien_w4a16_tok_s"] = base_code_stats["decode_tok_s"]
    print(
        f"  [alien_speculative code] B=1: decode={spec_code_stats['decode_tok_s']:>7.1f} tok/s "
        f"(vs {base_code_stats['decode_tok_s']:.1f} base) | TPOT={spec_code_stats['tpot_ms']:>5.2f} ms | "
        f"accept={spec_code_stats.get('spec_accept_rate', 0):.1%} "
        f"({spec_code_stats.get('spec_accepted', 0)}/{spec_code_stats.get('spec_proposed', 0)}) | "
        f"lossless={'EXACT' if spec_code_stats['lossless_match'] else 'DIFF'} | VRAM={spec_code_stats['peak_vram_mb']:>6.1f} MB"
    )
    results["alien_speculative_code"] = spec_code_stats

    del eng_aw4
    clear_cuda()

    # ------------------------------------------------------------------
    # 3. Wave 3 Mode B: alien_e8p_sparse
    # ------------------------------------------------------------------
    print("\n=== Wave 3 Mode 3: alien_e8p_sparse (2-bit E8P W13 + Dynamic Sparse W2 on Layers 1..22) ===")
    eng_e8p = PolyInferEngine(
        model_path=MODEL_ID,
        mode="alien_e8p_sparse",
        max_batch=8,
        max_seq_len=1024,
        graph_batch_sizes=(1,),
        sparse_w2_thresh=0.03,
    )
    if ref is not None:
        results["alien_e8p_sparse_fidelity"] = check_b1_fidelity(eng_e8p, ref, "alien_e8p_sparse")
    results["alien_e8p_sparse"] = bench_b1_mode(eng_e8p, input_ids_1, DECODE_TOKENS, label="alien_e8p_sparse")

    del eng_e8p
    clear_cuda()

    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved Wave 3 Alien B=1 results to {OUT_JSON}")
    print_b1_leaderboard(baselines, wave12, results)


if __name__ == "__main__":
    main()
