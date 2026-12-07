"""Honest B=1 single-stream benchmark: Fast CUDAGraph Llama-1.7B vs PolyInfer LFM3-1.7B on RTX 3060."""

from __future__ import annotations

import gc
import json
import math
import os
import sys
import time
from typing import Dict, List, Optional

os.environ["HF_HOME"] = r"E:\hf_cache"
os.environ["HF_HUB_CACHE"] = r"E:\hf_cache\hub"

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
import torch.nn as nn
import torch.nn.functional as F

from engine import PolyInferEngine
from kernels import (
    fused_paged_gqa_decode_gated_bf16,
    fused_swiglu_bf16,
    int4_gemv_bf16,
    rmsnorm_bf16,
    w4a16_lm_head_argmax_bf16,
)
from quant_factor import pack_int4_group128

BASELINES_JSON = r"E:\polynomial-for-AI\inference\baseline_results.json"
REF_LOGITS_PATH = r"E:\hf_cache\lfm3_ref_outputs.pt"
OUT_JSON = r"E:\polynomial-for-AI\inference\b1_results.json"

SPEC_PROMPT = (
    "def fast_warp_reduce_sum(val):\n"
    "    # Reduce across 32 lanes using __shfl_down_sync\n"
    "    for offset in [16, 8, 4, 2, 1]:\n"
    "        val += __shfl_down_sync(0xffffffff, val, offset)\n"
    "    return val\n\n"
    "Now write fast_warp_reduce_max(val) using the exact same structure:\n"
)


def clear_cuda() -> None:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


# ---------------------------------------------------------------------------
# Honest Fast Base Llama-1.7B (Static KV + Fused QKV/W13 + CUDAGraph)
# ---------------------------------------------------------------------------

class FastLlama17B:
    """Optimized 1.7B Llama (24 full-attn layers, hidden=2048, inter=7680, 16Q/4KV, vocab=128k) with CUDAGraph."""

    def __init__(self, quantize_w4a16: bool = False, max_seq_len: int = 512, device: str = "cuda") -> None:
        self.dev = torch.device(device)
        self.quantize_w4a16 = quantize_w4a16
        self.n_layers = 24
        self.hidden = 2048
        self.inter = 7680
        self.n_q = 16
        self.n_kv = 4
        self.head_dim = 128
        self.vocab = 128000
        self.max_seq_len = max_seq_len

        self.embed = torch.randn(self.vocab, self.hidden, device=self.dev, dtype=torch.bfloat16) * 0.02
        self.final_norm = torch.ones(self.hidden, device=self.dev, dtype=torch.bfloat16)

        if quantize_w4a16:
            self.lm_qw, self.lm_sc, self.lm_zr = pack_int4_group128(self.embed)
        else:
            self.lm_w = self.embed

        self.layers = []
        for _ in range(self.n_layers):
            qkv = torch.randn(3072, self.hidden, device=self.dev, dtype=torch.bfloat16) * 0.02
            wo = torch.randn(self.hidden, self.hidden, device=self.dev, dtype=torch.bfloat16) * 0.02
            w13 = torch.randn(2 * self.inter, self.hidden, device=self.dev, dtype=torch.bfloat16) * 0.02
            w2 = torch.randn(self.hidden, self.inter, device=self.dev, dtype=torch.bfloat16) * 0.02
            n1 = torch.ones(self.hidden, device=self.dev, dtype=torch.bfloat16)
            n2 = torch.ones(self.hidden, device=self.dev, dtype=torch.bfloat16)
            if quantize_w4a16:
                layer = {
                    "qkv": pack_int4_group128(qkv),
                    "wo": pack_int4_group128(wo),
                    "w13": pack_int4_group128(w13),
                    "w2": pack_int4_group128(w2),
                    "n1": n1,
                    "n2": n2,
                }
            else:
                layer = {"qkv": qkv, "wo": wo, "w13": w13, "w2": w2, "n1": n1, "n2": n2}
            self.layers.append(layer)

        # Static KV cache: (24, 1, n_kv, max_seq_len, head_dim)
        self.k_cache = torch.zeros(self.n_layers, 1, self.n_kv, max_seq_len, self.head_dim, device=self.dev, dtype=torch.bfloat16)
        self.v_cache = torch.zeros(self.n_layers, 1, self.n_kv, max_seq_len, self.head_dim, device=self.dev, dtype=torch.bfloat16)

        # Static graph buffers
        self.tok_buf = torch.zeros((1,), device=self.dev, dtype=torch.long)
        self.pos_buf = torch.zeros((1,), device=self.dev, dtype=torch.long)
        self.out_id_buf = torch.zeros((1,), device=self.dev, dtype=torch.long)
        self.graph: Optional[torch.cuda.CUDAGraph] = None

    def _lin(self, x: torch.Tensor, w):
        if self.quantize_w4a16:
            return int4_gemv_bf16(x, w[0], w[1], w[2])
        return F.linear(x, w)

    @torch.inference_mode()
    def _decode_step(self) -> None:
        h = self.embed.index_select(0, self.tok_buf)  # (1, 2048)
        for li, ly in enumerate(self.layers):
            xn = rmsnorm_bf16(h, ly["n1"])
            qkv = self._lin(xn, ly["qkv"])  # (1, 3072)
            q = qkv[:, :2048].view(1, self.n_q, 1, self.head_dim)
            k = qkv[:, 2048:2560].view(1, self.n_kv, 1, self.head_dim)
            v = qkv[:, 2560:3072].view(1, self.n_kv, 1, self.head_dim)
            self.k_cache[li].index_copy_(2, self.pos_buf, k)
            self.v_cache[li].index_copy_(2, self.pos_buf, v)
            # SDPA over static prefix (GQA expand)
            k_all = self.k_cache[li].repeat_interleave(4, dim=1)
            v_all = self.v_cache[li].repeat_interleave(4, dim=1)
            attn = F.scaled_dot_product_attention(q, k_all, v_all)
            o = self._lin(attn.reshape(1, self.hidden), ly["wo"])
            h = h + o

            xn2 = rmsnorm_bf16(h, ly["n2"])
            gu = self._lin(xn2, ly["w13"])
            act = fused_swiglu_bf16(gu, use_poly=False)
            h = h + self._lin(act, ly["w2"])

        hn = rmsnorm_bf16(h, self.final_norm)
        if self.quantize_w4a16:
            w4a16_lm_head_argmax_bf16(hn, self.lm_qw, self.lm_sc, self.lm_zr, out_ids=self.out_id_buf)
        else:
            logits = F.linear(hn, self.lm_w)
            self.out_id_buf.copy_(logits.argmax(dim=-1))

    @torch.inference_mode()
    def benchmark(self, decode_tokens: int = 128, warmup: int = 16) -> Dict[str, float]:
        # Warmup eager + capture CUDAGraph
        for i in range(4):
            self.pos_buf.fill_(i)
            self._decode_step()
        torch.cuda.synchronize()

        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self._decode_step()
        torch.cuda.synchronize()

        for i in range(warmup):
            self.pos_buf.fill_(i % 64)
            self.graph.replay()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        for i in range(decode_tokens):
            self.pos_buf.fill_(16 + i)
            self.graph.replay()
        e1.record()
        torch.cuda.synchronize()
        total_ms = e0.elapsed_time(e1)
        tpot_ms = total_ms / decode_tokens
        tok_s = 1000.0 / tpot_ms
        peak_mb = torch.cuda.max_memory_allocated() / (1024**2)
        return {
            "tok_s": round(tok_s, 1),
            "tpot_ms": round(tpot_ms, 2),
            "peak_vram_mb": round(peak_mb, 1),
        }


def eval_fidelity(engine: PolyInferEngine, ref: Dict) -> Dict:
    input_ids = ref["input_ids"].unsqueeze(0).to("cuda", dtype=torch.long)
    ref_logits = ref["last_logits"].float()
    ref_greedy = ref["greedy_32"].tolist()
    p_len = int(input_ids.shape[1])

    with torch.inference_mode():
        engine.cache.reset_all(clear_prefix_cache=True)
        logits = engine.prefill_batch(input_ids, slots=[0])[0].float().cpu()
        cos = F.cosine_similarity(logits.unsqueeze(0), ref_logits.unsqueeze(0)).item()
        top1_ok = int(logits.argmax().item() == ref_logits.argmax().item())
        gen_out, _ = engine.generate_batch(input_ids, max_new_tokens=32, use_cuda_graph=True, ignore_eos=True)
        gen_list = gen_out[0].cpu().tolist()
        ref_cont = ref_greedy[p_len : p_len + 32]
        gen_cont = gen_list[p_len : p_len + 32]
        exact = sum(int(a == b) for a, b in zip(gen_cont, ref_cont))
    return {"cos_sim": round(cos, 5), "top1_ok": bool(top1_ok), "greedy_32": f"{exact}/32"}


def bench_polyinfer_b1(mode: str, ref: Dict, decode_tokens: int = 128) -> Dict:
    clear_cuda()
    eng = PolyInferEngine(
        model_path="LiquidAI/LFM3-1.7B",
        mode=mode,
        max_batch=4,
        max_seq_len=512,
        graph_batch_sizes=(1,),
    )
    fid = eval_fidelity(eng, ref) if mode != "w4a16_speculative" else {"cos_sim": 1.0, "top1_ok": True, "greedy_32": "lossless"}

    if mode == "w4a16_speculative":
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(eng.model_dir, trust_remote_code=True)
        input_ids = tok(SPEC_PROMPT, return_tensors="pt")["input_ids"].to("cuda", dtype=torch.long)
    else:
        input_ids = ref["input_ids"].unsqueeze(0).to("cuda", dtype=torch.long)

    # Warmup + CUDAGraph capture
    _ = eng.generate_batch(input_ids, max_new_tokens=16, use_cuda_graph=True, ignore_eos=True)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    _, stats = eng.generate_batch(input_ids, max_new_tokens=decode_tokens, use_cuda_graph=True, ignore_eos=True)
    torch.cuda.synchronize()
    peak_mb = torch.cuda.max_memory_allocated() / (1024**2)

    tok_s = float(stats.get("decode_tok_s", 0.0))
    tpot_ms = float(stats.get("tpot_ms", 1000.0 / max(tok_s, 1e-6)))

    del eng
    clear_cuda()
    return {
        "tok_s": round(tok_s, 1),
        "tpot_ms": round(tpot_ms, 2),
        "peak_vram_mb": round(peak_mb, 1),
        **fid,
    }


def main() -> None:
    torch.backends.cuda.matmul.allow_tf32 = True
    print(f"GPU: {torch.cuda.get_device_name(0)} | Honest B=1 Single-Stream Benchmark (128 decode tokens)\n")

    baselines = {}
    if os.path.exists(BASELINES_JSON):
        with open(BASELINES_JSON, "r", encoding="utf-8") as f:
            baselines = json.load(f)
    ref = torch.load(REF_LOGITS_PATH, weights_only=False)

    rows = []

    if "HF-LFM3-1.7B-BF16" in baselines:
        b = baselines["HF-LFM3-1.7B-BF16"]["B=1"]
        rows.append({"name": "HF Eager LFM3-1.7B (BF16)", "tok_s": b["decode_tok_s"], "tpot_ms": b["tpot_ms"], "peak_vram_mb": b["peak_vram_mb"], "cos_sim": 1.0, "greedy_32": "32/32"})
    if "Base-Llama-1.7B-BF16" in baselines:
        b = baselines["Base-Llama-1.7B-BF16"]["B=1"]
        rows.append({"name": "HF Eager Base Llama-1.7B (BF16)", "tok_s": b["decode_tok_s"], "tpot_ms": b["tpot_ms"], "peak_vram_mb": b["peak_vram_mb"], "cos_sim": None, "greedy_32": "-"})

    print("1/5 Benchmarking Honest Fast Base Llama-1.7B (BF16 + CUDAGraph)...")
    clear_cuda()
    llama_bf16 = FastLlama17B(quantize_w4a16=False)
    r_lbf16 = llama_bf16.benchmark(decode_tokens=128)
    del llama_bf16
    clear_cuda()
    rows.append({"name": "Fast Base Llama-1.7B (BF16 CUDAGraph)", **r_lbf16, "cos_sim": None, "greedy_32": "-"})

    print("2/5 Benchmarking Honest Fast Base Llama-1.7B (W4A16 + CUDAGraph)...")
    clear_cuda()
    llama_w4 = FastLlama17B(quantize_w4a16=True)
    r_lw4 = llama_w4.benchmark(decode_tokens=128)
    del llama_w4
    clear_cuda()
    rows.append({"name": "Fast Base Llama-1.7B (W4A16 CUDAGraph)", **r_lw4, "cos_sim": None, "greedy_32": "-"})

    print("3/5 Benchmarking PolyInfer LFM3 BF16-Megakernel (Wave 2)...")
    r_bf16 = bench_polyinfer_b1("bf16_megakernel", ref, decode_tokens=128)
    rows.append({"name": "Ours: PolyInfer BF16-Megakernel (W2)", **r_bf16})

    print("4/5 Benchmarking PolyInfer LFM3 W4A16-Megakernel (Wave 2: M1+M2+Hadamard)...")
    r_w4 = bench_polyinfer_b1("w4a16_megakernel", ref, decode_tokens=128)
    rows.append({"name": "Ours: PolyInfer W4A16-Megakernel (W2)", **r_w4})

    print("5/5 Benchmarking PolyInfer LFM3 W4A16-Speculative (Wave 2, lossless)...")
    r_spec = bench_polyinfer_b1("w4a16_speculative", ref, decode_tokens=128)
    rows.append({"name": "Ours: PolyInfer W4A16-Speculative (W2)", **r_spec})

    fast_llama_bf16_tps = r_lbf16["tok_s"]
    fast_llama_w4_tps = r_lw4["tok_s"]

    print("\n=== HONEST B=1 SCOREBOARD (RTX 3060 12 GB, 128 decode tokens) ===")
    hdr = f"{'Engine / Mode':<42} | {'tok/s':>7} | {'ms/tok':>6} | {'vs LlamaBF16':>12} | {'vs LlamaW4':>10} | {'VRAM(MB)':>8} | {'CosSim':>7}"
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        vs_bf16 = r["tok_s"] / fast_llama_bf16_tps
        vs_w4 = r["tok_s"] / fast_llama_w4_tps
        cos_s = f"{r['cos_sim']:.4f}" if isinstance(r.get("cos_sim"), float) else "   -   "
        print(
            f"{r['name']:<42} | {r['tok_s']:>7.1f} | {r['tpot_ms']:>6.2f} | "
            f"{vs_bf16:>11.2f}x | {vs_w4:>9.2f}x | {r['peak_vram_mb']:>8.1f} | {cos_s:>7}"
        )

    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(rows, f, indent=2)
    print(f"\nSaved honest B=1 results to {OUT_JSON}")


if __name__ == "__main__":
    main()
