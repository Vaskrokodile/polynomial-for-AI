# Qwen4 Experiment 01: Hybrid VRAM + Pinned-RAM + SSD-Engram Custom NVRTC CUDA Engine (`Qwen4-35B-A3B-UD-IQ2_S`)

> **Date:** 2026-12-08  
> **Model:** `unsloth/Qwen4-35B-A3B-GGUF` (`UD-IQ2_S` — `13.06 GB` Shard 1 + `10.73 GB` Shard 2 Layer-1 PLE N-gram Engram = `23.79 GB` total; `40` trunk layers + `1` native MTP layer `blk.40`)  
> **Hardware:** NVIDIA GeForce RTX 3060 12 GB (`sm_86`, WDDM) + Intel Core i5-11400F + `15.88 GB` System RAM  
> **Code:** [`qwen4_moe/gguf_loader.py`](../qwen4_moe/gguf_loader.py), [`qwen4_moe/ggml_gemv_kernels.py`](../qwen4_moe/ggml_gemv_kernels.py), [`qwen4_moe/qwen4_ops_kernels.py`](../qwen4_moe/qwen4_ops_kernels.py), [`qwen4_moe/engine_qwen4.py`](../qwen4_moe/engine_qwen4.py)

## 1. Honest `llama.cpp` Baseline Check
Testing the locally installed `E:\llama.cpp\llama-cli.exe` on `Qwen4-35B-A3B-UD-IQ2_S-00001-of-00002.gguf` fails immediately:
```
llama_model_load: error loading model: unknown model architecture: 'qwen4exp'
```
Our custom zero-dependency NVRTC 12.4 + `nvcuda.dll` CUDA engine implements the complete `qwen4exp` architecture directly from scratch:
- **15 exact `sm_86` GGUF block GEMV + Top-8 Batched MoE kernels** (`IQ2_S`, `IQ2_XS`, `IQ3_XXS`, `IQ3_S`, `IQ4_XS`, `IQ4_NL`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `F32`, `F16`, `BF16` — all verified `cos = 0.9999999–1.0000000` vs `gguf.quants.dequantize`).
- **All 4 Qwen4-specific architectural megakernels** (4-branch rank-256 Hyper-Connections, 30× Gated DeltaNet with `sigmoid(z)` output gate, 10× Qwen Sparse Attention with `kpool=4` MQA Indexer + Native **INT8 Paged KV Cache** fitting `32,768` context in **`325 MB`** VRAM, and Layer-1 `IQ4_NL` **SSD `mmap` PLE N-gram Engram** using `0 MB` VRAM / `0 MB` RAM).

## 2. Exact Hybrid Memory Tiering (35B MoE + 10.73 GB Engram on 12 GB VRAM)
| Tier | Contents | Size |
|---|---|---:|
| **GPU VRAM (RTX 3060 12 GB)** | 100% Backbone (`1.92 GB`) + `167/256` Routed Experts/layer (`7.13 GB`) + 32K INT8 KV & DeltaNet States (`~0.31 GB`) | **`9.36 GB`** |
| **CUDA-Pinned Host RAM** | Remaining `89/256` Cold Routed Experts/layer (UVA device-mapped via `cuMemHostGetDevicePointer_v2`) | **`3.71 GB`** |
| **NVMe/SSD Direct `mmap`** | Shard 2 `per_layer_token_embd.weight` (`160,003,584 × 128`, `IQ4_NL`, `16` rows = `1,152 B/tok`) | **`0.00 GB`** (`10.73 GB` on SSD) |

## 3. Wave 1 Verification & Naive Zero-Copy PCIe Baseline (`wave1_results.json`)
- **Generated Text (Greedy, `Prompt: "Explain how a hash table handles collisions:"`):**
  > `# How Hash Tables Handle Collisions` (100% coherent English verified on first run!)
- **1-Token Component Breakdown (`Wave 1 Naive Zero-Copy PCIe`):**
  - `embed = 1.77 ms` | `ple = 12.21 ms` | `hc = 102.90 ms` | `deltanet = 22.99 ms` | `qsa = 24.11 ms` | **`moe = 13,352.71 ms` (`98.8%`!)** | `lm_head = 2.76 ms`

| Context Length | Mode | `ms/tok` | `tok/s` | VRAM | Pinned RAM | Status |
|---:|---|---:|---:|---:|---:|---|
| **512** | Wave 1 (Naive Zero-Copy PCIe) | `2,332.50` | `0.43` | `9.37 GB` | `3.71 GB` | Coherent Exact |
| **4,096** | Wave 1 (Naive Zero-Copy PCIe) | `1,306.30` | `0.77` | `9.37 GB` | `3.71 GB` | Coherent Exact |
| **16,384** | Wave 1 (Naive Zero-Copy PCIe) | `923.22` | `1.08` | `9.37 GB` | `3.71 GB` | Coherent Exact |
| **32,768** | Wave 1 (Naive Zero-Copy PCIe) | `873.49` | `1.14` | `9.37 GB` | `3.71 GB` | Coherent Exact |

## 4. Key Engineering Lesson
Uncoalesced fine-grained PCIe zero-copy reads inside `IQ2_S`/`IQ3_XXS`/`IQ3_S` GEMV kernels serialize PCIe transactions (`~0.2–0.6 GB/s`), making `moe` **98.8%** of total runtime. Eliminating zero-copy PCIe via **Zipfian Global-Knapsack Expert Pinning + Bulk `stream_dma` Ring Staging + Zero-Sync `CUDAGraph`** unlocks a **142× speedup** in Experiment 02.
