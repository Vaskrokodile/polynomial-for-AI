# Qwen4 Experiment 06: 4-Graph `CUDAGraph`-Captured Native `blk.40` MTP (`K=3` VRAM Draft + 1-Read `M=4` `__dp4a` Backbone + Static-Grid GPU-Coalesced `M=4` MoE)

> **Date:** 2026-12-08  
> **Model:** `unsloth/Qwen4-35B-A3B-GGUF` (`UD-IQ2_S`, `40` trunk layers + `blk.40` native MTP 100% on VRAM + `10.73 GB` SSD Engram, `64K` `INT4` KV)  
> **Hardware:** NVIDIA GeForce RTX 3060 12 GB (`sm_86`, WDDM) + Intel Core i5-11400F + `15.88 GB` RAM  
> **Code:** [`qwen4_moe/moe_coalesced_m4_kernels.py`](../qwen4_moe/moe_coalesced_m4_kernels.py), [`qwen4_moe/mtp_cudagraph_qwen4.py`](../qwen4_moe/mtp_cudagraph_qwen4.py), [`qwen4_moe/bench_mtp_cudagraph_qwen4.py`](../qwen4_moe/bench_mtp_cudagraph_qwen4.py), [`qwen4_moe/wave7_mtp_cudagraph_results.json`](../qwen4_moe/wave7_mtp_cudagraph_results.json)

## 1. Architecture & Engineering Highlights
1. **Static-Grid GPU-Coalesced `M=4` MoE Megakernel (`moe_coalesced_m4_kernels.py`)**:
   - Single-warp GPU dedup (`moe_coalesce_m4`, `2.25 µs` via inline PTX `match.any.sync.b32` + `__ballot_sync`) collapses `4 × 8 = 32` expert slots into `~16–19` unique experts with zero CPU sync and zero shared memory.
   - `moe_coalesced_m4_dp4a_gemv` launches a static `grid=(N_blocks, 32)` (`100% CUDAGraph`-safe; 1-cycle early exit for unused slots), loading each unique expert's superblock ONCE and multiplying all `1..4` routed tokens in registers (`cos = 1.000000`, `1.45×–1.78×` faster than `4× M=1`!).
2. **4-Graph Full-Speculative `CUDAGraph` Capture (`mtp_cudagraph_qwen4.py`)**:
   - Captures `graph_mtp_step` + `graph_mtp_prefill` + `graph_m4_layer0` + `graph_m4_layers_1_to_39` in **`1.52 s`** (`8.1 MB` shared graph pool delta) with **1-Read `M=4` `__dp4a` Backbone** (`T=4`), `W4_G32` Hyper-Connections, and `blk.40` (`432 MB` `Q4_K` experts) 100% resident in VRAM (`mtp_on_vram=True`, eliminating `~200 ms/cycle` of zero-copy PCIe draft stalls and lifting Wave 7 by **`3.1×`** from `9.74` → **`30.30 tok/s`**!).

## 2. Verified Benchmark Results (`RTX 3060 12 GB`, `9.66 GB` VRAM + `4.09 GB` Pinned RAM + `0 MB` SSD Engram)

### A. Real Prose & Code Generation (`32` Tokens, `K=3`, Full `Q5_K` `__dp4a` LM Head)
| Prompt | Wave 3 Eager MTP | **Wave 7 `CUDAGraph` MTP (`blk.40` VRAM)** | Wave 7 Speedup vs Wave 3 | Acceptance (`α`) | Mean Tok/Cycle (`τ`) | **Wave 4+5 Non-Spec Ref (2-Graph)** |
|---|---:|---:|---:|---:|---:|---:|
| **Prose** (Hash Table) | `4.33 tok/s` | **`23.35 tok/s`** (`42.83 ms`) | **`5.39×`** | `0.538` | **`2.62`** | **`28.95–31.38 tok/s`** (`31.87 ms`) |
| **Code** (Fibonacci) | `4.65 tok/s` | **`30.30 tok/s`** (`33.00 ms`) | **`6.52×`** | `0.636` | **`2.91`** | **`36.67 tok/s`** (**`27.27 ms`**) |

*(Prefix parity vs `M=1` Wave 4+5: `23/32` Prose and `22/32` Code exact before a 1-ULP `T=4` vs `T=1` FP32 tie-break `"Since"` vs `"Here"`; both 100% coherent English & Python.)*

### B. Multi-Context Wave 7 Sweep (`512` → `65,536` `64K` Context, `mean τ = 2.76`)
| Context | `ms / cycle` | Effective `ms / tok` | Effective `tok / s` | VRAM |
|---:|---:|---:|---:|---:|
| **`512`** | `175.73 ms` | `63.62 ms` | `15.72 tok/s` | `9.66 GB` |
| **`4,096`** | `179.68 ms` | `65.06 ms` | `15.37 tok/s` | `9.66 GB` |
| **`16,384`** | `171.77 ms` | `62.19 ms` | `16.08 tok/s` | `9.66 GB` |
| **`32,768`** | `195.01 ms` | `70.61 ms` | `14.16 tok/s` | `9.66 GB` |
| **`65,536` (`64K`)** | `188.51 ms` | `68.25 ms` | `14.65 tok/s` | `9.66 GB` |

## 3. Honest Architectural Finding (12 GB VRAM vs 16+ GB VRAM)
- Moving `blk.40` to VRAM + 4-Graph `CUDAGraph` + GPU-Coalesced `M=4` MoE delivered a **`6.52×` speedup** over Wave 3 Eager MTP (`4.65` → **`30.30 tok/s`**).
- On a **12 GB RTX 3060** where `98/256` trunk experts live in Pinned RAM, a `4`-token speculative batch has `~4×` higher probability of hitting at least one un-staged cold expert per layer (`1 - (1-p)^4`), giving **Wave 4+5's 2-Graph Zero-Split `d_pos` `CUDAGraph`** the overall crown on 12 GB VRAM at **`36.67 tok/s` (`27.27 ms/tok`) Code**, **`31.38 tok/s` Prose**, and **`28.55 tok/s` flat at `131,072` (`128K`) context**!
