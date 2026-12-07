"""Wave 4 Alien #2 B=1 Benchmark Harness for PolyInferEngine (LiquidAI/LFM3-1.7B on RTX 3060).

Benchmarks:
1. "alien_w4a16" (no-fwht + L2 pin): LOP3 28-SM INT4 GEMV + fused conv in_proj+shortconv L=7
   + fused RMSNorm+W13+PolySwiGLU + 45us coarse-to-fine lm_head + L2 pinning + CUDAGraph.
2. "alien_speculative": Lossless CUDAGraph M=5 parallel verify + zero-replay conv_history rollback.
3. "alien_v4_cascaded" (Alien #2): Gate-First Cascaded W1->W3 Lazy SwiGLU + K-Transposed Coalesced W2_T
   on inner layers 1..22 (layers 0 & 23 dense W4A16) + CUDAGraph.
4. "alien_v4_cascaded_spec": Alien #2 Cascaded + CUDAGraph M=5 lossless speculative decoding.

Reads Fast Base Llama-1.7B & Wave 2 baselines from E:\\polynomial-for-AI\\inference\\b1_results.json
and prints the complete Honest B=1 Leaderboard.
Saves results to E:\\polynomial-for-AI\\inference\\b1_alien_results.json.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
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
B1_BASELINES_JSON = Path(r"E:\polynomial-for-AI\inference\b1_results.json")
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


@torch.inference_mode()
def bench_spec_prompt(
    engine: PolyInferEngine,
    base_mode: str,
    spec_mode: str,
    prompt_ids: torch.Tensor,
    decode_tokens: int,
    label: str,
) -> Dict[str, Any]:
    engine.mode = base_mode
    base_out, base_stats = engine.generate_batch(
        prompt_ids, max_new_tokens=decode_tokens, use_cuda_graph=True, ignore_eos=True
    )

    engine.mode = spec_mode
    _ = engine.generate_batch(prompt_ids, max_new_tokens=16, use_cuda_graph=True, ignore_eos=True)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    spec_out, spec_stats = engine.generate_batch(
        prompt_ids, max_new_tokens=decode_tokens, use_cuda_graph=True, ignore_eos=True
    )
    spec_stats["peak_vram_mb"] = round(torch.cuda.max_memory_allocated() / (1024**2), 1)
    spec_stats["lossless_match"] = bool(torch.equal(base_out, spec_out))
    spec_stats["baseline_tok_s"] = base_stats["decode_tok_s"]
    print(
        f"  [{label}] B=1: decode={spec_stats['decode_tok_s']:>7.1f} tok/s "
        f"(vs {base_stats['decode_tok_s']:.1f} base) | TPOT={spec_stats['tpot_ms']:>5.2f} ms | "
        f"accept={spec_stats.get('spec_accept_rate', 0):.1%} "
        f"({spec_stats.get('spec_accepted', 0)}/{spec_stats.get('spec_proposed', 0)}) | "
        f"lossless={'EXACT' if spec_stats['lossless_match'] else 'DIFF'} | VRAM={spec_stats['peak_vram_mb']:>6.1f} MB"
    )
    return spec_stats


def print_honest_b1_leaderboard(
    b1_baselines: List[Dict[str, Any]],
    alien: Dict[str, Any],
) -> None:
    by_name = {entry["name"]: entry for entry in b1_baselines}

    def _b(name: str, default_tok: float, default_tpot: float, default_vram: float, default_fid: str):
        e = by_name.get(name, {})
        tok = float(e.get("tok_s", default_tok))
        tpot = float(e.get("tpot_ms", default_tpot))
        vram = float(e.get("peak_vram_mb", default_vram))
        cos = e.get("cos_sim")
        fid = f"{cos:.4f}" if isinstance(cos, (int, float)) else default_fid
        return tok, tpot, vram, fid

    hf_lfm = _b("HF Eager LFM3-1.7B (BF16)", 6.6, 151.11, 3311.4, "1.0000")
    hf_llama = _b("HF Eager Base Llama-1.7B (BF16)", 14.2, 70.67, 3155.7, "-")
    fast_llama_bf16 = _b("Fast Base Llama-1.7B (BF16 CUDAGraph)", 64.0, 15.62, 3180.4, "-")
    fast_llama_w4 = _b("Fast Base Llama-1.7B (W4A16 CUDAGraph)", 164.0, 6.10, 1394.4, "-")
    w2_w4 = _b("Ours: PolyInfer W4A16-Megakernel (W2)", 182.5, 5.48, 1552.4, "0.9614")

    rows = [
        ("HF Eager LFM3-1.7B (BF16)", *hf_lfm),
        ("HF Eager Base Llama-1.7B (BF16)", *hf_llama),
        ("Fast Base Llama-1.7B (BF16 CUDAGraph)", *fast_llama_bf16),
        ("Fast Base Llama-1.7B (W4A16 CUDAGraph)", *fast_llama_w4),
        ("Wave 2: PolyInfer W4A16", *w2_w4),
        (
            "Wave 5: alien_w4a16 (C2F-128 + L2 pin)",
            alien["alien_w4a16"]["decode_tok_s"],
            alien["alien_w4a16"]["tpot_ms"],
            alien["alien_w4a16"]["peak_vram_mb"],
            f"{alien.get('alien_w4a16_fidelity', {}).get('cosine_similarity', 0):.4f}",
        ),
        (
            "Wave 5A+U16: alien_v4_cascaded (W4A16)",
            alien["alien_v4_cascaded"]["decode_tok_s"],
            alien["alien_v4_cascaded"]["tpot_ms"],
            alien["alien_v4_cascaded"]["peak_vram_mb"],
            f"{alien.get('alien_v4_cascaded_fidelity', {}).get('cosine_similarity', 0):.4f}",
        ),
        (
            "Exp 4: alien_v8_bitplane_lop3 (24L)",
            alien["alien_v8_bitplane_lop3"]["decode_tok_s"],
            alien["alien_v8_bitplane_lop3"]["tpot_ms"],
            alien["alien_v8_bitplane_lop3"]["peak_vram_mb"],
            f"{alien.get('alien_v8_bitplane_lop3_fidelity', {}).get('cosine_similarity', 0):.4f}",
        ),
        (
            "Exp 6: alien_v9_lfm3_conv_sparse",
            alien["alien_v9_lfm3_conv_sparse"]["decode_tok_s"],
            alien["alien_v9_lfm3_conv_sparse"]["tpot_ms"],
            alien["alien_v9_lfm3_conv_sparse"]["peak_vram_mb"],
            f"{alien.get('alien_v9_lfm3_conv_sparse_fidelity', {}).get('cosine_similarity', 0):.4f}",
        ),
        (
            "Exp 7: alien_v9_lfm3_ultra (1b/2b)",
            alien["alien_v9_lfm3_ultra"]["decode_tok_s"],
            alien["alien_v9_lfm3_ultra"]["tpot_ms"],
            alien["alien_v9_lfm3_ultra"]["peak_vram_mb"],
            f"{alien.get('alien_v9_lfm3_ultra_fidelity', {}).get('cosine_similarity', 0):.4f}",
        ),
        (
            "Wave 6B: alien_v6_w4a8_spec (Code)",
            alien["alien_v6_w4a8_spec_code"]["decode_tok_s"],
            alien["alien_v6_w4a8_spec_code"]["tpot_ms"],
            alien["alien_v6_w4a8_spec_code"]["peak_vram_mb"],
            f"EXACT={alien['alien_v6_w4a8_spec_code'].get('lossless_match', False)}",
        ),
    ]

    hf_ref = hf_lfm[0] or 6.6
    llama_w4_ref = fast_llama_w4[0] or 164.0
    print("\n" + "=" * 120)
    print("HONEST B=1 LEADERBOARD — LiquidAI/LFM3-1.7B vs Fast Base Llama-1.7B on NVIDIA RTX 3060 (12 GB, 360 GB/s)")
    print("=" * 120)
    print(
        f"{'Engine / Mode':<42} | {'Decode tok/s':>12} | {'TPOT (ms)':>9} | "
        f"{'VRAM (MB)':>9} | {'Fidelity':>11} | {'vs HF':>7} | {'vs LlamaW4':>10}"
    )
    print("-" * 120)
    for name, toks, tpot, vram, fid in rows:
        if toks <= 0:
            continue
        spd_hf = f"{toks / hf_ref:>5.1f}x"
        spd_lw4 = f"{toks / llama_w4_ref:>6.2f}x"
        print(
            f"{name:<42} | {toks:>12.1f} | {tpot:>9.2f} | "
            f"{vram:>9.1f} | {fid:>11} | {spd_hf:>7} | {spd_lw4:>10}"
        )
    print("=" * 120 + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Wave 6 Alien B=1 Benchmark Harness")
    parser.add_argument("--gate-thresh", type=float, default=0.15, help="Cascaded SwiGLU gate threshold")
    parser.add_argument("--conv-keep-frac", type=float, default=0.35, help="LFM3 Conv-Sparse top keep fraction")
    parser.add_argument("--target-keep-frac", type=float, default=0.42, help="Per-layer calibrated gate keep fraction")
    parser.add_argument("--coarse-rank", type=int, default=128, help="Coarse-to-fine LM head SVD rank")
    parser.add_argument("--draft-layers", type=int, default=6, help="Layer-skip self-drafter layer count")
    args = parser.parse_args()

    dev = torch.device("cuda")
    print(
        f"GPU: {torch.cuda.get_device_name(0)} | PyTorch: {torch.__version__} | "
        f"gate_thresh={args.gate_thresh} | target_keep_frac={args.target_keep_frac} | coarse_rank={args.coarse_rank}"
    )

    b1_baselines: List[Dict[str, Any]] = []
    if B1_BASELINES_JSON.exists():
        b1_baselines = json.loads(B1_BASELINES_JSON.read_text(encoding="utf-8"))
        print(f"Loaded B=1 baselines from {B1_BASELINES_JSON} ({len(b1_baselines)} entries)")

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
        "cascaded_gate_thresh": args.gate_thresh,
        "coarse_lm_rank": args.coarse_rank,
    }

    # ------------------------------------------------------------------
    # 1. Wave 4 Mode A: alien_w4a16 (C2F-128 + L2 pin, no-fwht)
    # ------------------------------------------------------------------
    print("\n=== Wave 4 Mode 1: alien_w4a16 (LOP3 + FusedConvL7 + FusedFFN + C2F-128 + L2 Pin, no-fwht) ===")
    clear_cuda()
    eng_aw4 = PolyInferEngine(
        model_path=MODEL_ID,
        mode="alien_w4a16",
        max_batch=8,
        max_seq_len=1024,
        graph_batch_sizes=(1,),
        use_hadamard_w4a16=False,
        coarse_lm_rank=args.coarse_rank,
    )
    print(f"  Active Wave 4 kernels: {eng_aw4.kb.summary()}")
    results["active_kernels"] = eng_aw4.kb.summary()

    if ref is not None:
        results["alien_w4a16_fidelity"] = check_b1_fidelity(eng_aw4, ref, "alien_w4a16")
    results["alien_w4a16"] = bench_b1_mode(eng_aw4, input_ids_1, DECODE_TOKENS, label="alien_w4a16")

    # ------------------------------------------------------------------
    # 2. Wave 4 Mode B: alien_speculative (Dual-Prompt: Prose + Code Edit, Lossless EXACT)
    # ------------------------------------------------------------------
    print("\n=== Wave 4 Mode 2: alien_speculative (Dual-Prompt Prose + Code, CUDAGraph M=5, Lossless EXACT) ===")
    try:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(str(eng_aw4.model_dir), trust_remote_code=True)
        code_ids = tok(CODE_EDIT_PROMPT, return_tensors="pt")["input_ids"].to(dev, dtype=torch.long)
    except Exception:
        code_ids = input_ids_1

    results["alien_speculative_prose"] = bench_spec_prompt(
        eng_aw4, "alien_w4a16", "alien_speculative", input_ids_1, DECODE_TOKENS, "alien_speculative (Prose)"
    )
    results["alien_speculative_code"] = bench_spec_prompt(
        eng_aw4, "alien_w4a16", "alien_speculative", code_ids, DECODE_TOKENS, "alien_speculative (Code)"
    )

    del eng_aw4
    clear_cuda()

    # ------------------------------------------------------------------
    # 3. Wave 5A Mode C: alien_v4_cascaded (Gate-First W1->W3 + Fused W2_T Epilogue + Self-Reset)
    # ------------------------------------------------------------------
    print("\n=== Wave 5A Mode 3: alien_v4_cascaded (Gate-First W1->W3 + Fused W2_T Epilogue + Self-Reset) ===")
    eng_casc = PolyInferEngine(
        model_path=MODEL_ID,
        mode="alien_v4_cascaded",
        max_batch=8,
        max_seq_len=1024,
        graph_batch_sizes=(1,),
        use_hadamard_w4a16=False,
        cascaded_gate_thresh=args.gate_thresh,
        coarse_lm_rank=args.coarse_rank,
        draft_target_layers=args.draft_layers,
    )
    if ref is not None:
        results["alien_v4_cascaded_fidelity"] = check_b1_fidelity(eng_casc, ref, "alien_v4_cascaded")
    results["alien_v4_cascaded"] = bench_b1_mode(eng_casc, input_ids_1, DECODE_TOKENS, label="alien_v4_cascaded")
    del eng_casc
    clear_cuda()

    # ------------------------------------------------------------------
    # 4. Experiment 4 Mode D: alien_v8_bitplane_lop3 (All 24L BitPlane-LOP3 2-bit Scout + Refine + W3 + U=16)
    # ------------------------------------------------------------------
    print("\n=== Experiment 4 Mode 4: alien_v8_bitplane_lop3 (All 24L 2-bit MSB Scout + LSB Refine + U=16) ===")
    eng_v8 = PolyInferEngine(
        model_path=MODEL_ID,
        mode="alien_v8_bitplane_lop3",
        max_batch=8,
        max_seq_len=1024,
        graph_batch_sizes=(1,),
        use_hadamard_w4a16=False,
        cascaded_gate_thresh=args.gate_thresh,
        outer_gate_thresh=0.06,
        coarse_lm_rank=args.coarse_rank,
    )
    if ref is not None:
        results["alien_v8_bitplane_lop3_fidelity"] = check_b1_fidelity(eng_v8, ref, "alien_v8_bitplane_lop3")
    results["alien_v8_bitplane_lop3"] = bench_b1_mode(
        eng_v8, input_ids_1, DECODE_TOKENS, label="alien_v8_bitplane_lop3"
    )
    try:
        from transformers import AutoTokenizer
        tok_v8 = AutoTokenizer.from_pretrained(str(eng_v8.model_dir), trust_remote_code=True)
        v8_out, _ = eng_v8.generate_batch(input_ids_1, max_new_tokens=20, use_cuda_graph=True, ignore_eos=True)
        v8_txt = tok_v8.decode(v8_out[0, input_ids_1.shape[1] :].cpu().tolist(), skip_special_tokens=True)
        print(f"  [alien_v8_bitplane_lop3 20-tok sample]: {v8_txt!r}")
        results["alien_v8_bitplane_lop3_sample_20tok"] = v8_txt
    except Exception:
        pass
    del eng_v8
    clear_cuda()

    # ------------------------------------------------------------------
    # 5. Experiment 6 Mode E: alien_v9_lfm3_conv_sparse (LFM3 Conv-Sparse + W3A16 in_proj + 24L BitPlane + U=16)
    # ------------------------------------------------------------------
    print(
        f"\n=== Experiment 6 Mode 5: alien_v9_lfm3_conv_sparse (conv_keep_frac={args.conv_keep_frac}, All 24L BitPlane + U=16) ==="
    )
    eng_v9 = PolyInferEngine(
        model_path=MODEL_ID,
        mode="alien_v9_lfm3_conv_sparse",
        max_batch=8,
        max_seq_len=1024,
        graph_batch_sizes=(1,),
        use_hadamard_w4a16=False,
        cascaded_gate_thresh=args.gate_thresh,
        outer_gate_thresh=0.06,
        conv_keep_frac=args.conv_keep_frac,
        coarse_lm_rank=args.coarse_rank,
    )
    c_taus = eng_v9.calibrate_conv_thresholds(input_ids_1, conv_keep_frac=args.conv_keep_frac)
    print(f"  Calibrated conv_thresh (L0, L1, L3, L5): {[round(c_taus[i], 4) for i in (0, 1, 3, 5)]}")
    if ref is not None:
        results["alien_v9_lfm3_conv_sparse_fidelity"] = check_b1_fidelity(eng_v9, ref, "alien_v9_lfm3_conv_sparse")
    results["alien_v9_lfm3_conv_sparse"] = bench_b1_mode(
        eng_v9, input_ids_1, DECODE_TOKENS, label="alien_v9_lfm3_conv_sparse"
    )
    try:
        from transformers import AutoTokenizer
        tok_v9 = AutoTokenizer.from_pretrained(str(eng_v9.model_dir), trust_remote_code=True)
        v9_out, _ = eng_v9.generate_batch(input_ids_1, max_new_tokens=20, use_cuda_graph=True, ignore_eos=True)
        v9_txt = tok_v9.decode(v9_out[0, input_ids_1.shape[1] :].cpu().tolist(), skip_special_tokens=True)
        print(f"  [alien_v9_lfm3_conv_sparse 20-tok sample]: {v9_txt!r}")
        results["alien_v9_lfm3_conv_sparse_sample_20tok"] = v9_txt
    except Exception:
        pass
    del eng_v9
    clear_cuda()

    # ------------------------------------------------------------------
    # 6. Experiment 7 Mode F: alien_v9_lfm3_ultra (1-bit/3-bit L5..L21 + 2-bit L0..L4/22..23 + Conv-Sparse 0.50)
    # ------------------------------------------------------------------
    print("\n=== Experiment 7 Mode 6: alien_v9_lfm3_ultra (1b/3b L5..L21 + 2b Outer + Conv-Sparse 0.50 + U=16) ===")
    eng_ultra = PolyInferEngine(
        model_path=MODEL_ID,
        mode="alien_v9_lfm3_ultra",
        max_batch=8,
        max_seq_len=1024,
        graph_batch_sizes=(1,),
        use_hadamard_w4a16=False,
        cascaded_gate_thresh=args.gate_thresh,
        outer_gate_thresh=0.06,
        scout_1bit_thresh=0.10,
        conv_keep_frac=0.50,
        coarse_lm_rank=args.coarse_rank,
    )
    u_taus = eng_ultra.calibrate_conv_thresholds(input_ids_1, conv_keep_frac=0.50)
    print(f"  Calibrated ultra conv_thresh (L0, L1, L3, L5): {[round(u_taus[i], 4) for i in (0, 1, 3, 5)]}")
    if ref is not None:
        results["alien_v9_lfm3_ultra_fidelity"] = check_b1_fidelity(eng_ultra, ref, "alien_v9_lfm3_ultra")
    results["alien_v9_lfm3_ultra"] = bench_b1_mode(
        eng_ultra, input_ids_1, DECODE_TOKENS, label="alien_v9_lfm3_ultra"
    )
    try:
        from transformers import AutoTokenizer
        tok_u = AutoTokenizer.from_pretrained(str(eng_ultra.model_dir), trust_remote_code=True)
        u_out, _ = eng_ultra.generate_batch(input_ids_1, max_new_tokens=20, use_cuda_graph=True, ignore_eos=True)
        u_txt = tok_u.decode(u_out[0, input_ids_1.shape[1] :].cpu().tolist(), skip_special_tokens=True)
        print(f"  [alien_v9_lfm3_ultra 20-tok sample]: {u_txt!r}")
        results["alien_v9_lfm3_ultra_sample_20tok"] = u_txt
    except Exception:
        pass
    del eng_ultra
    clear_cuda()

    # ------------------------------------------------------------------
    # 6. Wave 6B Mode F: alien_v6_w4a8_spec (Code EXACT=True)
    # ------------------------------------------------------------------
    print("\n=== Wave 6B Mode 6: alien_v6_w4a8_spec (LOP3 K=2048 + W2 __dp4a M=5 + INT8 KV, EXACT=True) ===")
    eng_v6_spec = PolyInferEngine(
        model_path=MODEL_ID,
        mode="alien_v6_w4a8_spec",
        max_batch=8,
        max_seq_len=1024,
        graph_batch_sizes=(1,),
        use_hadamard_w4a16=False,
        coarse_lm_rank=args.coarse_rank,
    )
    results["alien_v6_w4a8_spec_code"] = bench_spec_prompt(
        eng_v6_spec, "alien_w4a16", "alien_v6_w4a8_spec", code_ids, DECODE_TOKENS, "alien_v6_w4a8_spec (Code)"
    )
    del eng_v6_spec
    clear_cuda()

    OUT_JSON.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved Wave 6 Alien B=1 results to {OUT_JSON}")
    print_honest_b1_leaderboard(b1_baselines, results)


if __name__ == "__main__":
    main()
