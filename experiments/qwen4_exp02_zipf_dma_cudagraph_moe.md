# Qwen4 Experiment 02: Zipfian Global-Knapsack Pinning + Bulk `stream_dma` + `C2F-64` + Zero-Sync 23-Graph `CUDAGraph` (**`24.25 tok/s` `EXACT=True` @ 35B MoE, `21.34 tok/s` @ 32K Context!**)

> **Date:** 2026-12-08  
> **Model:** `unsloth/Qwen4-35B-A3B-GGUF` (`UD-IQ2_S`, `35B` MoE + `10.73 GB` SSD Engram)  
> **Hardware:** NVIDIA GeForce RTX 3060 12 GB (`sm_86`, WDDM) + Intel Core i5-11400F + `15.88 GB` RAM  
> **Code:** [`qwen4_moe/expert_cache.py`](../qwen4_moe/expert_cache.py), [`qwen4_moe/c2f_lm_head.py`](../qwen4_moe/c2f_lm_head.py), [`qwen4_moe/engine_qwen4.py`](../qwen4_moe/engine_qwen4.py), [`qwen4_moe/bench_qwen4.py`](../qwen4_moe/bench_qwen4.py), [`qwen4_moe/bench_qwen4_cudagraph.py`](../qwen4_moe/bench_qwen4_cudagraph.py)

## 1. Key Engineering Breakthroughs
1. **58.15× Cold-Expert PCIe Speedup (`expert_cache.py`)**: Replacing uncoalesced Pinned-RAM zero-copy reads (`13,368.7 µs` for 8 cold `IQ2_S` experts) with bulk `cudaMemcpyAsync` on a dedicated `stream_dma` into a `24 MB` GPU ring staging buffer drops latency to **`229.9 µs`** (`cos = 1.000000`, bit-exact).
2. **Zipfian Global-Knapsack In-Place Expert Repacking (`expert_cache.py`)**: Profiling real `[40, 256]` routing frequencies and hot-swapping cold VRAM experts with hot Pinned-RAM experts in-place (`6.27s`, `2,164` swaps) lifts real-prompt VRAM expert hit rate from `~65%` → **`99.46%–99.64%`** (`0.00%` accuracy loss!).
3. **Windows WDDM Zero-Eviction Budgeting (`--budget-gb 6.6`)**: Keeping process VRAM at **`8.95–9.00 GB`** (`+ ~1.46 GB` desktop `< 10.5 GB` WDDM resident ceiling) eliminated a **`2,269 ms` → `4.05 ms` (`560×`)** WDDM `output.weight` eviction stall!
4. **Rank-64 Stride-256 `C2F-64` LM Head (`c2f_lm_head.py`)**: Compresses `248,320`-vocab `Q5_K` `output.weight` from `349.6 MB` → **`10.20 MB`** (`34.3×` smaller) and `4.05 ms` → **`0.31 ms`** (`13.1×` faster, `99.0%` single-step top-1 exact match; Full `Q5_K` kept as the `EXACT=True` lossless default).
5. **Zero-Sync 23-Graph `CUDAGraph` Capture (`engine_qwen4.py`, Wave 2D)**:
   - Eager Wave 2A/2B breakdown revealed **~85% pure Python + WDDM kernel-launch overhead** (`~1,200` launches + `40` `.cpu().tolist()` syncs = `~190 ms` vs `~30 ms` actual GPU compute).
   - Capturing all 30 DeltaNet layers, 80 Hyper-Connections, 40 MoE FFNs (GPU-side `ht.select_ptrs`), QSA linear projections, and Final HC + LM Head into **23 `CUDAGraph`s** sharing ONE `graph_pool_handle()` (`16.3 MB` VRAM overhead, `5.36 s` capture) eliminates ~1,180 WDDM launches and ALL 40 CPU syncs — yielding **`5.52×` speedup** over Eager Wave 2A (`4.39` → **`24.25 tok/s`**) with **bit-for-bit `EXACT=True` (`hidden cos = 1.00000000`, `max_abs = 0.00e+00`)**!

## 2. Verified Benchmark Results (`RTX 3060 12 GB`, `8.95–9.00 GB` VRAM + `4.09 GB` Pinned RAM + `0 MB` SSD Engram)

### A. Real Prompt Generation (`48` Tokens, Greedy)
| Engine Wave | Mode | Prompt | `tok/s` | `ms/tok` | Speedup vs Wave 1 | Fidelity / `EXACT` |
|---|---|---|---:|---:|---:|---|
| **Wave 1** | Naive Zero-Copy PCIe | Prose (Hash Table) | `0.17` | `5,877.60` | `1.0×` | `EXACT=True` |
| **Wave 2A** | Eager Zipf + Bulk/Async DMA (`Full Q5_K`) | Prose (Hash Table) | `4.39` | `227.71` | `25.8×` | `EXACT=True` (`cos=1.0000000`, `99.64%` VRAM) |
| **Wave 2A** | Eager Zipf + Bulk/Async DMA (`Full Q5_K`) | Code (Fibonacci) | `4.46` | `224.11` | `26.2×` | `EXACT=True` (`cos=1.0000000`, `99.46%` VRAM) |
| **Wave 2D Exact** | **23-Graph Zero-Sync `CUDAGraph` + Zipf (`Full Q5_K`)** | **Prose (Hash Table)** | **`24.25`** | **`41.23`** | **`142.6×`** | **`EXACT=True` (`cos=1.00000000`, `0.00e+00`)** |

**Verified `EXACT=True` Generated Output (`Wave 2D Exact`, `24.25 tok/s`):**
> **# How Hash Tables Handle Collisions**
> A **collision** occurs when two different keys produce the same hash index. There are two main strategies to resolve this:
> ## 1. Chaining (Separate Chaining)

### B. Multi-Context `B=1` Decode Sweep (`512` → `32,768` Context — Flat `O(1)` Scaling!)
| Context Length | Wave 1 (Zero-Copy) | Wave 2A (Eager Zipf+DMA) | Wave 2B (Eager + `C2F-64`) | **Wave 2D Exact (`CUDAGraph` + `Q5_K`, `EXACT=True`)** | **Wave 2D Turbo (`CUDAGraph` + `C2F-64`)** | VRAM |
|---:|---:|---:|---:|---:|---:|---:|
| **`512`** | `0.43 tok/s` | `3.57 tok/s` | `4.44 tok/s` | **`23.87 tok/s`** (`41.89 ms`) | **`25.01 tok/s`** (`39.99 ms`) | `9.00 GB` |
| **`4,096`** | `0.77 tok/s` | `3.75 tok/s` | `4.40 tok/s` | **`20.85 tok/s`** (`47.97 ms`) | **`23.24 tok/s`** (`43.03 ms`) | `9.00 GB` |
| **`16,384`** | `1.08 tok/s` | `3.81 tok/s` | `4.64 tok/s` | **`20.90 tok/s`** (`47.85 ms`) | **`23.00 tok/s`** (`43.49 ms`) | `9.00 GB` |
| **`32,768`** | `1.14 tok/s` | `3.87 tok/s` | `4.59 tok/s` | **`21.34 tok/s`** (`46.86 ms`) | **`23.27 tok/s`** (`42.98 ms`) | `9.00 GB` |

## 3. Next Step: Wave 3 Native `blk.40` MTP (`EXACT=True`)
Next we benchmark `blk.40` native Multi-Token Prediction (`mtp_spec_qwen4.py`) with Expert-Coalesced `M=4` Batched MoE verification (`EXACT=True` lossless!).
