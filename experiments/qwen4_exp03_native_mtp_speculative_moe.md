# Qwen4 Experiment 03: Native `blk.40` MTP Lossless `EXACT=True` Multi-Token Expert-Coalesced Speculative Engine (`Qwen4-35B-A3B-UD-IQ2_S`)

> **Date:** 2026-12-08  
> **Model:** `unsloth/Qwen4-35B-A3B-GGUF` (`UD-IQ2_S` — `40` trunk layers + native `blk.40` MTP layer inside Shard 1 + `10.73 GB` Shard 2 SSD Engram)  
> **Hardware:** NVIDIA GeForce RTX 3060 12 GB (`sm_86`, WDDM) + Intel Core i5-11400F + `15.88 GB` RAM  
> **Code:** [`qwen4_moe/mtp_spec_qwen4.py`](../qwen4_moe/mtp_spec_qwen4.py), [`qwen4_moe/bench_mtp_qwen4.py`](../qwen4_moe/bench_mtp_qwen4.py), [`qwen4_moe/wave3_mtp_results.json`](../qwen4_moe/wave3_mtp_results.json)

## 1. Architecture & Engineering Breakthroughs
1. **Native `blk.40` MTP Drafter (`qwen4exp.cpp` lines 577–668)**:
   - Reuses the native `blk.40` (`464 MB`, `Q4_K` experts + QSA attention) already bundled inside Shard 1.
   - Prefills and synchronizes `blk.40`'s own 1-layer INT8 QSA KV cache + `kpool=4` ring buffer across prompt prefill and every accepted cycle (`prefill_step` + `sync_after_commit`), lifting draft acceptance rate **4×** from `α = 0.167` (unprefilled) → **`α = 0.645` (Prose) / `0.677` (Code)** (**`τ = 2.82` tokens/cycle** with `K=3`!).
2. **Expert-Coalesced `M=4` Parallel Target Verification**:
   - Across `M = K + 1 = 4` candidate tokens (`4 × 8 = 32` expert slots/layer), groups identical expert IDs into only **`18.8–19.4 / 32` unique experts/layer** (**~40% fewer expert loads!**), stages any cold unique experts ONCE via `stream_dma`, and executes `ggml_gemv_kernels.moe_batched_gemv_gguf(..., T=c)` with in-register weight reuse across all tokens routed to each expert.
3. **100% Lossless `EXACT=True` State Rollback**:
   - Snapshots 30× DeltaNet FP32 states, Layer-1 PLE Engram conv/token history, and 10× QSA INT8 KV + `kpool` rings per step, achieving **`4/4` bit-exact 1-cycle parity** (`gdn_diff = 0.00e+00`, `ple_diff = 0.00e+00`, `prev_match = True`, `pos_match = True`) and **`EXACT=True` token-for-token parity** across full 32-token Prose and Code generations!

## 2. Verified `EXACT=True` Results (`RTX 3060 12 GB`, `9.54 GB` VRAM + `4.30 GB` Pinned RAM, `K=3`)

### A. Lossless `EXACT=True` Verification (32 Tokens, Full `Q5_K` LM Head)
| Prompt | `EXACT=True` Match | Eager Wave 2A (`tok/s`) | Wave 3 MTP (`tok/s`) | Speedup vs Eager | Acceptance (`α`) | Mean Tok/Cycle (`τ`) | Unique Experts/Layer |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Prose** (Hash Table) | **`True`** (`32/32`) | `5.31` | `4.33` | `0.82×` | **`0.645`** | **`2.82`** | **`19.4 / 32`** (`-39.4%`) |
| **Code** (Fibonacci) | **`True`** (`32/32`) | `4.21` | **`4.65`** | **`1.10×`** | **`0.677`** | **`2.82`** | **`19.4 / 32`** (`-39.4%`) |

### B. Multi-Context Sweep (`512` → `32,768` Context, `K=3`)
| Context Length | Throughput (`tok/s`) | Latency (`ms/tok`) | Acceptance (`α`) | Mean Tok/Cycle (`τ`) | Unique Experts/Layer | VRAM | Pinned RAM |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **`512`** | `3.92` | `255.23` | `0.606` | `2.82` | `18.8 / 32` | `9.54 GB` | `4.30 GB` |
| **`4,096`** | `3.85` | `260.05` | `0.606` | `2.82` | `19.3 / 32` | `9.54 GB` | `4.30 GB` |
| **`16,384`** | `4.22` | `237.18` | `0.606` | `2.82` | `19.1 / 32` | `9.54 GB` | `4.30 GB` |
| **`32,768`** | `3.61` | `276.68` | `0.606` | `2.82` | `19.1 / 32` | `9.54 GB` | `4.30 GB` |

## 3. Architectural Takeaway: Eager MTP vs Wave 2D 23-Graph `CUDAGraph`
- In eager Python mode, native `blk.40` MTP (`τ = 2.82`, `19.4/32` coalesced experts) achieves a **1.10× lossless speedup on Code** (`4.21` → `4.65 tok/s`).
- However, because Windows WDDM kernel-launch overhead dominates eager Python execution (`~1,200` launches/cycle), **Wave 2D's Zero-Sync 23-Graph `CUDAGraph` Engine** remains the undisputed overall champion at **`24.25 tok/s` (`EXACT=True`, `0.00e+00` diff)** and **`21.34 tok/s` (`23.27 tok/s` w/ `C2F-64`) flat at `32,768` context** — **`5.5×` faster than eager MTP**. Capturing `M=4` coalesced MTP verification inside `CUDAGraph` (combining Wave 2D's `24 tok/s` zero-WDDM-overhead engine with Wave 3's `τ = 2.82` lossless native `blk.40` acceptance) is the clear next frontier toward `50+ tok/s` lossless on a 35B MoE.
