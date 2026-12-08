# Qwen4 Experiment 04: Hardware `__dp4a` `Q8_1` Kernels + `W4_G32` Hyper-Connections + 2-Graph Zero-Split `d_pos` `CUDAGraph` + **`128K` Native `INT4` KV Cache** (**`33.86 tok/s` Real Code, `28.55 tok/s` @ `131,072` Context!**)

> **Date:** 2026-12-08  
> **Model:** `unsloth/Qwen4-35B-A3B-GGUF` (`UD-IQ2_S`, `35B` MoE + `10.73 GB` SSD Engram)  
> **Hardware:** NVIDIA GeForce RTX 3060 12 GB (`sm_86`, WDDM) + Intel Core i5-11400F + `15.88 GB` RAM  
> **Code:** [`qwen4_moe/ggml_gemv_kernels.py`](../qwen4_moe/ggml_gemv_kernels.py), [`qwen4_moe/qwen4_ops_kernels.py`](../qwen4_moe/qwen4_ops_kernels.py), [`qwen4_moe/engine_qwen4.py`](../qwen4_moe/engine_qwen4.py), [`qwen4_moe/bench_qwen4_wave45.py`](../qwen4_moe/bench_qwen4_wave45.py), [`qwen4_moe/wave45_results.json`](../qwen4_moe/wave45_results.json)

## 1. Key Engineering Breakthroughs
1. **4.6×–5.3× Faster MoE + 2.5× Faster Backbone via Hardware `__dp4a` `Q8_1` + `__ldg()` Grids (`ggml_gemv_kernels.py`)**:
   - Eliminated 16–32-way `__shared__` LUT bank conflicts by moving `IQ2_S`/`IQ3_XXS`/`IQ3_S` integer grids to read-only `__ldg()` L1 texture cache + branchless SWAR sign negation + 1-cycle hardware `dp4a.s32.s32` against `Q8_1` activations (`quantize_x_q8_1`, `3.81 µs`).
   - **Top-8 Batched MoE (`N=512, K=2048`)**: `IQ2_S` `93.18 → 20.17 µs` (**`4.62×`**, `134.1 GB/s`), `IQ3_XXS` `97.67 → 20.10 µs` (**`4.86×`**, `160.7 GB/s`), `IQ3_S` `102.56 → 19.51 µs` (**`5.26×`**, `185.7 GB/s`).
   - **Dense Backbone (`[2048, 2048]`)**: `Q4_K` **`184.6 GB/s`**, `Q5_K` **`193.2 GB/s`** (`2.41×`), `Q6_K` **`240.1 GB/s`** (`2.75×`) — all `cos = 0.99998–0.99999` vs `gguf.quants.dequantize`.
2. **`W4_G32` Hyper-Connection Compression (`322.2 GB/s`, `-83.2 MB` VRAM)**:
   - Compressed all 82 `Q8_0` Hyper-Connection matrices offline in-place to Group-32 symmetric INT4 (`gemv_w4_g32_dp4a`: `7.36 µs` / `322.2 GB/s`), freeing `83.2 MB` VRAM toward `128K` context.
3. **Native Group-32 `INT4` Paged KV Cache + 2-Level Hierarchical `kpool=16→4` `__dp4a` MQA Indexer (`128K` Context in `720 MiB` VRAM!)**:
   - Compresses 10-layer QSA KV from `INT8` to on-the-fly Group-32 `K4V4` (`144 B/head/tok`, **`cos = 0.999999`** vs FP32): `64K` = **`360 MiB`**, **`128K` = `720 MiB`** VRAM!
   - 2-Level Hierarchical `__dp4a` Indexer scans `kpool=16` super-blocks then `kpool=4` blocks in **`87.77 µs` at `128K` context** (`3.8×` faster than our old `32K` indexer!).
4. **2-Graph Zero-Split `d_pos` `CUDAGraph` (`engine_qwen4.py`)**:
   - Replaced Python `int pos` with GPU device pointer `const int32_t* d_pos` + `advance_d_pos(d_pos)`, collapsing **23 graphs + 10 eager QSA breaks → ONLY 2 `CUDAGraph`s/token** (`graph_0` → 4 KB SSD Engram copy → `graph_1_to_39`, capture `1.58 s`, `16.3 MB` pool overhead, **`cos = 1.00000000`, `0.00e+00` diff** vs eager `dp4a`!).

## 2. Verified Benchmark Results (`RTX 3060 12 GB`, `9.522 GB` VRAM + `3.960 GB` Pinned RAM + `0 MB` SSD Engram)

### A. Real Prompt Generation (`48` Tokens, Greedy, Full `Q5_K` `__dp4a` LM Head)
| Prompt | Wave 2D (23-Graph) | **Wave 4+5 (2-Graph `__dp4a` + `W4` HC + `INT4` KV)** | Latency (`ms/tok`) | Fidelity |
|---|---:|---:|---:|---|
| **Code** (`Fibonacci in Python`) | `3.58 tok/s` | **`33.86 tok/s`** (**`9.46×` faster!**) | **`29.53 ms`** | `cos=0.9789` vs FP32 / **`1.00000000` vs eager `dp4a`**, coherent Python |
| **Prose** (`Hash Table Collisions`) | `24.25 tok/s` | **`20.89 tok/s`** | `47.87 ms` | `cos=0.9675` vs FP32 / **`1.00000000` vs eager `dp4a`**, coherent English |

### B. Multi-Context `B=1` Sweep (`512` → `131,072` `128K` Context — Flat `O(1)`!)
| Context Length | Wave 1 (Zero-Copy) | Wave 2D Exact (23-Graph, `INT8` KV) | **Wave 4+5 (2-Graph `__dp4a` + `W4` HC + `INT4` KV)** | Latency (`ms/tok`) | Total VRAM |
|---:|---:|---:|---:|---:|---:|
| **`512`** | `0.43 tok/s` | `23.87 tok/s` | **`26.49 tok/s`** | `37.75 ms` | `9.52 GB` |
| **`4,096`** | `0.77 tok/s` | `20.85 tok/s` | **`23.11 tok/s`** | `43.26 ms` | `9.52 GB` |
| **`16,384`** | `1.08 tok/s` | `20.90 tok/s` | **`24.82 tok/s`** | `40.28 ms` | `9.52 GB` |
| **`32,768`** | `1.14 tok/s` | `21.34 tok/s` | **`23.04 tok/s`** | `43.40 ms` | `9.52 GB` |
| **`65,536` (`64K`)** | *(OOM)* | *(OOM `INT8` KV)* | **`22.32 tok/s`** | `44.80 ms` | `9.52 GB` |
| **`131,072` (`128K`)** | *(OOM)* | *(OOM `INT8` KV)* | **`28.55 tok/s`** | **`35.03 ms`** | **`9.52 GB`** |
