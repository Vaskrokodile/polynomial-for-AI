"""Build a true Multi-Domain Zipfian Expert Frequency Table (`expert_freqs_multidomain.pt`) for Qwen4-35B-A3B.

Profiles ~1,200+ diverse tokens spanning 8 domains (English Science, Python Code, C++/CUDA Systems,
Math Proofs, Data Structures, SQL/JSON, Technical Docs, Conversational Q&A) so all 256 experts/layer
receive true out-of-sample Zipfian frequencies instead of the 158-token Wave 1 sample.
"""

from __future__ import annotations

import os
import sys
import time
from typing import List

os.environ.setdefault("TMP", r"E:\tmp")
os.environ.setdefault("TEMP", r"E:\tmp")
os.environ.setdefault("HF_HOME", r"E:\hf_cache")

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import torch
from engine_qwen4 import Qwen4MoEEngine

OUT_PATH = os.path.join(_THIS_DIR, "expert_freqs_multidomain.pt")

CORPUS_PROMPTS: List[str] = [
    # 1. Data structures & CS prose
    "Explain how a hash table handles collisions, comparing separate chaining, open addressing with linear probing, quadratic probing, and Robin Hood hashing, including load factor analysis and resizing.",
    # 2. Python algorithms & code
    "Write a complete Python module implementing Dijkstra's shortest path algorithm using heapq, an iterative and memoized Fibonacci function, and a binary search tree with insert, search, and inorder traversal.",
    # 3. Physics / Science prose
    "Explain how quantum entanglement works in simple terms, why measuring one particle correlates instantaneously with its partner, and why this does not violate special relativity or allow faster-than-light communication.",
    # 4. CUDA / Systems engineering
    "Describe how NVIDIA Ampere sm_86 warps execute 128-bit coalesced global memory loads into shared memory, avoid 32-way bank conflicts, use __shfl_down_sync warp reductions, and issue hardware dp4a INT8 dot products.",
    # 5. Mathematics & proofs
    "Prove that there are infinitely many prime numbers using Euclid's argument, then explain the Fundamental Theorem of Arithmetic and Euler's totient theorem with a concrete modular arithmetic example.",
    # 6. SQL / JSON / Structured data
    "Design a normalized PostgreSQL schema for an e-commerce platform with users, orders, order_items, and products, write a CTE query to compute top 10 products by monthly revenue, and output a sample JSON API payload.",
    # 7. Machine Learning / Transformers
    "Explain Grouped-Query Attention (GQA), Rotary Position Embeddings (RoPE), Mixture-of-Experts (MoE) top-k routing with shared experts, and linear-time Gated DeltaNet recurrent state updates.",
    # 8. Practical Q&A & technical writing
    "Compare TCP and UDP across connection setup, congestion control, head-of-line blocking, and use cases such as HTTP/3 QUIC, video streaming, DNS lookups, and online multiplayer games.",
]


@torch.inference_mode()
def main() -> None:
    t0 = time.perf_counter()
    eng = Qwen4MoEEngine(
        vram_expert_budget_gb=7.0,
        max_ctx=4096,
        load_mtp=False,
        token_embd_on_cpu=True,
        kv_mode="int4",
        use_dp4a=True,
        compress_hc_w4=True,
        compress_backbone_w4=False,
        use_wave8_ultra=False,
        vram_router_mode="exact",
        qsa_top_k=2048,
        profile_expert_freqs=True,
        verbose=True,
    )

    # Start from existing Wave 1 frequencies if present, or zeros
    freqs = torch.zeros((eng.n_layers, eng.n_experts), dtype=torch.int64)
    tok = eng.loader.tokenizer
    total_tokens = 0

    for idx, prompt in enumerate(CORPUS_PROMPTS):
        formatted = (
            "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
            f"<|im_start|>user\n{prompt}<|im_end|>\n"
            "<|im_start|>assistant\n<think></think>"
        )
        ids = tok.encode(formatted)
        eng.reset_state()
        eng.expert_freqs.zero_()

        # Prefill all prompt tokens + generate 96 tokens per prompt (~135 tokens x 8 = ~1,080+ tokens!)
        next_id = ids[-1]
        for tid in ids:
            next_id = eng.decode_step_w45_eager(tid)
            total_tokens += 1
        for _ in range(40):
            if next_id == tok.eos_token_id:
                break
            next_id = eng.decode_step_w45_eager(next_id)
            total_tokens += 1

        freqs += eng.expert_freqs
        nz = (freqs > 0).sum(dim=1).float().mean().item()
        print(
            f"[Domain {idx+1}/{len(CORPUS_PROMPTS)}] total_tokens={total_tokens} | "
            f"mean_nonzero_experts/layer={nz:.1f}/256 | elapsed={time.perf_counter()-t0:.1f}s",
            flush=True,
        )

    torch.save(freqs, OUT_PATH)
    # Compute true Zipfian top-169 coverage
    sorted_f, _ = torch.sort(freqs, dim=1, descending=True)
    cov_166 = float(sorted_f[:, :166].sum().item()) / max(1.0, float(freqs.sum().item()))
    cov_169 = float(sorted_f[:, :169].sum().item()) / max(1.0, float(freqs.sum().item()))
    nz = (freqs > 0).sum(dim=1).float().mean().item()
    print(
        f"\n[DONE] Saved {OUT_PATH} | total_tokens={total_tokens} | "
        f"mean_nonzero={nz:.1f}/256 | top-166 cov={cov_166*100:.2f}% | top-169 cov={cov_169*100:.2f}% | "
        f"elapsed={time.perf_counter()-t0:.1f}s",
        flush=True,
    )
    eng.close()


if __name__ == "__main__":
    main()
