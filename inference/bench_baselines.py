"""Download LiquidAI/LFM3-1.7B to E:\\hf_cache and benchmark HF LFM3-1.7B & Base Llama-1.7B baselines."""

from __future__ import annotations

import gc
import json
import os
import time
from typing import Dict, List

os.environ["HF_HOME"] = r"E:\hf_cache"
os.environ["HF_HUB_CACHE"] = r"E:\hf_cache\hub"
os.environ["TRANSFORMERS_CACHE"] = r"E:\hf_cache\hub"

import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer, LlamaConfig, LlamaForCausalLM


MODEL_ID = "LiquidAI/LFM3-1.7B"
CACHE_DIR = r"E:\hf_cache\hub"
OUT_JSON = r"E:\polynomial-for-AI\inference\baseline_results.json"
REF_LOGITS_PATH = r"E:\hf_cache\lfm3_ref_outputs.pt"

PROMPTS = [
    "Explain how polynomial factorization accelerates neural network inference in three concise points:",
    "Write a fast CUDA kernel explanation for warp-level reductions using __shfl_down_sync:",
    "What is 84 * 3 / 2? Show each step clearly.",
    "Summarize the difference between sliding window attention and short causal convolution:",
]


def clear_cuda() -> None:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


@torch.inference_mode()
def bench_hf_model(
    model: nn.Module,
    input_ids_1: torch.Tensor,
    batch_sizes: List[int],
    decode_tokens: int = 64,
    label: str = "model",
) -> Dict[str, Dict[str, float]]:
    results: Dict[str, Dict[str, float]] = {}
    dev = input_ids_1.device
    for bs in batch_sizes:
        clear_cuda()
        ids = input_ids_1.repeat(bs, 1)
        attn_mask = torch.ones_like(ids)
        try:
            # Warmup
            _ = model.generate(
                ids,
                attention_mask=attn_mask,
                max_new_tokens=8,
                min_new_tokens=8,
                do_sample=False,
                use_cache=True,
                pad_token_id=0,
            )
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()

            # Measure Prefill (TTFT)
            t0 = time.perf_counter()
            out_prefill = model(ids, attention_mask=attn_mask, use_cache=True)
            torch.cuda.synchronize()
            ttft_ms = (time.perf_counter() - t0) * 1000.0
            del out_prefill

            # Measure End-to-End Generate (Prefill + decode_tokens)
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            gen = model.generate(
                ids,
                attention_mask=attn_mask,
                max_new_tokens=decode_tokens,
                min_new_tokens=decode_tokens,
                do_sample=False,
                use_cache=True,
                pad_token_id=0,
            )
            torch.cuda.synchronize()
            total_s = time.perf_counter() - t1
            decode_s = max(1e-6, total_s - ttft_ms / 1000.0)
            total_gen_tokens = bs * decode_tokens
            tok_s = total_gen_tokens / decode_s
            tpot_ms = (decode_s / decode_tokens) * 1000.0
            peak_mb = torch.cuda.max_memory_allocated() / (1024**2)

            results[f"B={bs}"] = {
                "batch_size": bs,
                "prompt_len": int(ids.shape[1]),
                "decode_tokens": decode_tokens,
                "ttft_ms": round(ttft_ms, 2),
                "tpot_ms": round(tpot_ms, 3),
                "decode_tok_s": round(tok_s, 1),
                "e2e_tok_s": round(total_gen_tokens / total_s, 1),
                "peak_vram_mb": round(peak_mb, 1),
            }
            print(
                f"  [{label}] B={bs:>2}: decode={tok_s:>7.1f} tok/s | "
                f"TPOT={tpot_ms:>6.2f} ms | TTFT={ttft_ms:>6.1f} ms | VRAM={peak_mb:>6.1f} MB"
            )
            del gen
        except torch.cuda.OutOfMemoryError:
            print(f"  [{label}] B={bs:>2}: OOM")
            results[f"B={bs}"] = {"oom": True}
            clear_cuda()
    return results


def main() -> None:
    torch.backends.cuda.matmul.allow_tf32 = True
    dev = torch.device("cuda")
    print(f"GPU: {torch.cuda.get_device_name(0)} | PyTorch: {torch.__version__}")
    print(f"Downloading {MODEL_ID} into {CACHE_DIR}...")
    local_dir = snapshot_download(MODEL_ID, cache_dir=CACHE_DIR)
    print(f"Model cached at: {local_dir}")

    tokenizer = AutoTokenizer.from_pretrained(local_dir, trust_remote_code=True)
    enc = tokenizer(PROMPTS[0], return_tensors="pt")
    input_ids_1 = enc["input_ids"].to(dev)
    print(f"Prompt length: {input_ids_1.shape[1]} tokens")

    # 1. Official HF LiquidAI/LFM3-1.7B BF16 Baseline
    print("\n=== Baseline A: HF Transformers LiquidAI/LFM3-1.7B (BF16, SDPA) ===")
    lfm3 = AutoModelForCausalLM.from_pretrained(
        local_dir,
        dtype=torch.bfloat16,
        trust_remote_code=True,
        attn_implementation="sdpa",
    ).to(dev).eval()

    # Save exact reference logits + 32 greedy generated tokens to E:\hf_cache for fidelity tests
    with torch.inference_mode():
        ref_out = lfm3(input_ids_1, use_cache=True)
        ref_last_logits = ref_out.logits[0, -1].float().cpu()
        ref_gen = lfm3.generate(
            input_ids_1,
            max_new_tokens=32,
            min_new_tokens=32,
            do_sample=False,
            use_cache=True,
            pad_token_id=tokenizer.pad_token_id or 0,
        )[0].cpu()
        torch.save(
            {
                "prompt": PROMPTS[0],
                "input_ids": input_ids_1[0].cpu(),
                "last_logits": ref_last_logits,
                "greedy_32": ref_gen,
                "decoded_text": tokenizer.decode(ref_gen, skip_special_tokens=False),
            },
            REF_LOGITS_PATH,
        )
        print(f"Saved reference logits & 32 greedy tokens to {REF_LOGITS_PATH}")
        del ref_out

    lfm3_res = bench_hf_model(lfm3, input_ids_1, [1, 4, 16, 32], decode_tokens=64, label="HF-LFM3-1.7B")
    del lfm3
    clear_cuda()

    # 2. Equivalent Base Llama-1.7B (24 full-attention layers, same hidden=2048, inter=7680, 16Q/4KV, vocab=128000)
    print("\n=== Baseline B: Equivalent Base Llama-1.7B (24 Full-Attn Layers, BF16, SDPA) ===")
    llama_cfg = LlamaConfig(
        vocab_size=128000,
        hidden_size=2048,
        intermediate_size=7680,
        num_hidden_layers=24,
        num_attention_heads=16,
        num_key_value_heads=4,
        head_dim=128,
        max_position_embeddings=8192,
        tie_word_embeddings=True,
        rms_norm_eps=1e-5,
    )
    llama = LlamaForCausalLM(llama_cfg).to(device=dev, dtype=torch.bfloat16).eval()
    llama_res = bench_hf_model(llama, input_ids_1, [1, 4, 16, 32], decode_tokens=64, label="Base-Llama-1.7B")
    del llama
    clear_cuda()

    payload = {
        "gpu": torch.cuda.get_device_name(0),
        "model_id": MODEL_ID,
        "local_dir": local_dir,
        "prompt_len": int(input_ids_1.shape[1]),
        "decode_tokens": 64,
        "HF-LFM3-1.7B-BF16": lfm3_res,
        "Base-Llama-1.7B-BF16": llama_res,
    }
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"\nSaved baseline results to {OUT_JSON}")


if __name__ == "__main__":
    main()
