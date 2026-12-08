# Qwen4 Experiment 05: Low-TOPs Algorithmic & Factorization Moonshots — `C2F-128 + Hot-1024` LM Head & Dynamic Entropy-Adaptive Top-K MoE (`K_dyn ∈ [4..8]`, **`30.12 tok/s` Prose & Code!**)

> **Date:** 2026-12-08  
> **Model:** `unsloth/Qwen4-35B-A3B-GGUF` (`UD-IQ2_S`, `35B` MoE + `10.73 GB` SSD Engram, `128K` `INT4` KV)  
> **Hardware:** NVIDIA GeForce RTX 3060 12 GB (`sm_86`, WDDM) + Intel Core i5-11400F + `15.88 GB` RAM  
> **Code:** [`qwen4_moe/c2f_lm_head.py`](../qwen4_moe/c2f_lm_head.py), [`qwen4_moe/qwen4_ops_kernels.py`](../qwen4_moe/qwen4_ops_kernels.py), [`qwen4_moe/ggml_gemv_kernels.py`](../qwen4_moe/ggml_gemv_kernels.py), [`qwen4_moe/bench_qwen4_wave6.py`](../qwen4_moe/bench_qwen4_wave6.py), [`qwen4_moe/wave6_results.json`](../qwen4_moe/wave6_results.json)

## 1. Key Algorithmic Breakthroughs
1. **Rank-128 Stride-256 `C2F-128 + Hot-1024 BPE` LM Head (`c2f_lm_head.py`)**:
   - Upgraded `C2F-64` (`99.0%` top-1) to **Rank-128 Stride-256 + Always-Exact Hot-1024 BPE** (`18.41 MB` VRAM vs `349.63 MB` full `Q5_K` = **`19.0×` smaller**).
   - Standalone verification on real `Qwen4-35B-A3B` `output.weight` (`248,320` vocab): **`200/200 (100.00%)` Top-1 Exact Match** in **`211.20 µs`** vs `2,688.37 µs` full `Q5_K` (**`12.73×` speedup**)!
2. **Dynamic Entropy-Adaptive Top-K MoE Routing (`K_dyn ∈ [4..8]`, `tau_cum = 0.88`, `100% CUDAGraph`-safe)**:
   - `moe_router_topk_adaptive` finds the minimum `k_active ∈ [4..8]` experts whose cumulative normalized softmax mass reaches `tau_cum = 0.88`, renormalizes active weights to `1.0`, and writes `d_k_active[0]` on GPU.
   - `moe_batched_gemv_gguf_q8_1(..., d_k_active=...)` executes a 1-cycle early exit (`if (blockIdx.y >= __ldg(d_k_active)) return;`) inside our 2-Graph Zero-Split `CUDAGraph` — saving **`13–14.3%` active expert TOPs & bandwidth** (`avg_k = 6.86/8`) with zero CPU sync!

## 2. Verified Benchmark Results (`RTX 3060 12 GB`, `128K` `INT4` KV, `9.53–9.54 GB` VRAM + `3.96 GB` Pinned RAM)

### A. Real Prose & Code Generation (`48` Tokens, Zipfian `99.75%` VRAM Hit Rate)
| Mode | Prose (`tok/s`) | Code (`tok/s`) | Avg Active Experts (`k / 8`) | Expert TOPs Saved | Fidelity (`h_cos` / 1st-tok) |
|---|---:|---:|---:|---:|---|
| **Wave 4+5 Ref** (`Full Q5_K`, `K=8`) | `26.39` | **`31.83`** | `8.00 / 8` | `0.0%` | Ref (`EXACT=True` vs eager `dp4a`) |
| **Wave 6A** (`C2F-128 + Hot-1024`, `K=8`) | `24.66` | `29.06` | `8.00 / 8` | `0.0%` | `h_cos = 1.000000`, `1st=True`, coherent |
| **Wave 6B** (`C2F-128` + **Adaptive `K_dyn ∈ [4..8]`**) | **`30.08`** (**`+14.0%`**) | **`30.12`** | **`6.86 / 8`** | **`14.3%`** | `h_cos = 0.907–0.951`, `1st=True`, coherent |

### B. Cold-Expert Stress Sweep (`512` → `128K` Context)
| Context | Wave 6A (`K=8`) | **Wave 6B (Adaptive `K_dyn`)** | `avg_k` (`%` Saved) | Speedup vs W6A |
|---:|---:|---:|---:|---:|
| **`512`** | `6.77 tok/s` | **`8.92 tok/s`** | `6.92 / 8` (`13.5%`) | **`+31.8%`** |
| **`4,096`** | `6.14 tok/s` | **`8.63 tok/s`** | `6.94 / 8` (`13.2%`) | **`+40.6%`** |
| **`16,384`** | `7.68 tok/s` | **`8.61 tok/s`** | `6.94 / 8` (`13.2%`) | **`+12.1%`** |
| **`32,768`** | `7.47 tok/s` | **`8.66 tok/s`** | `6.94 / 8` (`13.2%`) | **`+15.9%`** |
| **`131,072` (`128K`)** | `7.69 tok/s` | **`8.66 tok/s`** | `6.97 / 8` (`12.9%`) | **`+12.6%`** |
