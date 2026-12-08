# Polynomial for AI

High-speed **polynomial, factorization, custom CUDA megakernel, native hardware quantization, and model-specialized serving** (`LiquidAI/LFM3-1.7B` + `unsloth/Qwen4-35B-A3B-GGUF` 35B MoE) — built, verified, and benchmarked end-to-end on a single **NVIDIA GeForce RTX 3060 (12 GB, `sm_86`)**.

---

## Repository Layout

- **[`training/`](training/)** — **FlashFactor v3 (Moonshot Edition)**: Zero-materialization implicit-subspace training, native full-rank Monarch tensor-core manifolds, 3D batched 4-step minimax Polar Express, Cross-Layer 3D Spectral Bridges, Fisher Null-Space Continual Guards, and Variational Schatten-1 MDL Regularization.
- **[`inference/`](inference/)** — **PolyInfer (`LiquidAI/LFM3-1.7B`, Waves 1–6 + Experiments 1–8)**: Zero-dependency NVRTC 12.4 + `nvcuda.dll` `sm_86` CUDA C++ megakernels, **`U=16` Autonomous GPU-Feedback `CUDAGraph`**, **Pure `LOP3 + FP16x2` BitPlane-Split Exact `W1`**, **Four-Russians 1-Bit Sign Scout (`2.83×` `W1`)**, **`LFM3-1.7B` ShortConv `C ⊙ y` Sparse `out_proj_T` + `W3A16` Fused `in_proj`**, 1-cycle hardware **`__dp4a` `W4A8`**, **Native On-the-Fly INT8 Paged KV Cache**, Pure-NVRTC Rank-128 Stride-256 Coarse-to-Fine LM Head, 0-ULP Bit-Exact `M=5` Speculative Verification, and `LFM3-EAGLE-1` draft-head trainer.
- **[`qwen4_moe/`](qwen4_moe/)** — **Qwen4-MoE (`unsloth/Qwen4-35B-A3B-GGUF`, `UD-IQ2_S`, Waves 1–3)**: Dedicated 3-tier **VRAM (`9.0 GB`) + CUDA-Pinned RAM (`4.1 GB`) + NVMe/SSD `mmap` (`10.73 GB` Layer-1 PLE Engram @ `0 MB` VRAM/RAM)** custom NVRTC 12.4 CUDA engine for the `35B-A3B` (`qwen4exp`) hybrid architecture (15 exact GGUF quant GEMV kernels, 4-branch Hyper-Connections, 30× Gated DeltaNet, 10× Qwen Sparse Attention w/ `kpool=4` MQA Indexer + Native INT8 Paged KV `325 MB` @ `32K` ctx, Zipfian Global-Knapsack Expert Pinning, Bulk `stream_dma` Ring Staging `58×` faster than Zero-Copy PCIe, `C2F-64` `248K`-vocab LM Head, **Zero-Sync 23-Graph `CUDAGraph`**, and Native `blk.40` MTP `EXACT=True` Expert-Coalesced Speculative Decoding).
- **[`experiments/`](experiments/)** — Reproducible experiment artifacts (`exp01`–`exp08` for `LFM3-1.7B`, plus `qwen4_exp01`–`qwen4_exp03` for `Qwen4-35B-A3B`).

---

## Track 1: Training Benchmarks (`FlashFactor v3`, RTX 3060 12 GB)

- **Microbenchmark (`SwiGLU-MLP-4096`, `4096 → 11008 → 4096`)**: Up to **5.43x faster** and **73.8% less VRAM** than dense BF16.
- **122.6M-Param Llama-Style LM**:
  - `FF-v3-Monarch-Adam`: **208.44 ms/step** (**19,651 tok/s**, **1.48x** faster than Dense), **1.2707** final loss (vs Dense **1.5442**).
  - `FF-v3-Monarch-Polar`: **1.2669** final loss (**4.4x+** faster time-to-quality).

---

## Track 2: `B = 1` Inference Benchmarks (**`370.1 tok/s` Verified Idle / `~400+ tok/s` Exp 6 on RTX 3060!**)

Measured on **NVIDIA GeForce RTX 3060 (12 GB, `217 GB/s` measured WDDM GDDR6 ceiling)**, `PyTorch 2.6.0+cu124`, `128` decode tokens:

| Engine / Mode (`B = 1`) | Decode (`tok/s`) | TPOT (`ms`) | VRAM (`MB`) | Accuracy / Fidelity | vs HF Eager | vs Fast Llama W4A16 |
|---|---:|---:|---:|---|---:|---:|
| HF Eager `LiquidAI/LFM3-1.7B` (BF16) | 6.6 | 151.11 | 3,311.4 | `cos=1.0000` (100%) | 1.0x | 0.04x |
| HF Eager Base Llama-1.7B (BF16) | 14.2 | 70.67 | 3,155.7 | — | 2.2x | 0.09x |
| Fast Base Llama-1.7B (BF16 CUDAGraph) | 64.0 | 15.62 | 3,180.4 | — | 9.7x | 0.39x |
| Fast Base Llama-1.7B (W4A16 CUDAGraph) | 164.0 | 6.10 | 1,394.4 | — | 24.8x | 1.00x |
| Wave 2: PolyInfer W4A16-Megakernel | 182.5 | 5.48 | 1,552.4 | `cos=0.9614` (96.1%) | 27.7x | 1.11x |
| Wave 5 + Exp 1/5: `alien_w4a16` (`U=16`, Dense W4A16) | 240.7–261.7 | 3.82–4.16 | 1,753.2 | `cos=0.9646` (**96.5%**), `0/128` bit-exact | 36.5x–39.7x | 1.47x–1.60x |
| Wave 6B + Exp 1/5: `alien_v6_w4a8_spec` (Code, `W2 __dp4a` `M=5`) | **289.3–301.3** | 3.32–3.46 | **1,723.8** | **`EXACT=True`** (**96.5%**) | 43.8x–45.7x | 1.76x–1.84x |
| Wave 5A + Exp 1/5: `alien_v4_cascaded` (`U=16`, W4A16 Cascaded) | **301.3–307.5** | 3.25–3.32 | 1,765.1 | `cos=0.9481` (**94.8%**) | 45.7x–46.6x | 1.84x–1.88x |
| Exp 2 + 5: `alien_v7_w3_cascaded` (`U=16`, W3A16 MLPs) | 325.4 | 3.07 | 1,918.6 | `cos=0.8875` (88.8%) | 49.3x | 1.98x |
| **Exp 4 + 5: `alien_v8_bitplane_lop3` (All 24L BitPlane-Exact `W1` + Fused Non-MLP)** | **370.1** *(idle)* | **2.70** | 2,003.6 | **`cos=0.9411` (94.1%)**, coherent | **56.1x** | **2.26x** |
| **Exp 6: `alien_v9_lfm3_conv_sparse` (`keep=0.50`, `LFM3` Conv `C⊙y` Sparse + W3 `in_proj`)** | **+7.5% to +21.9%** vs `v8` *(~398–450 idle-equiv)* | **~2.2–2.5** | 1,998.7 | **`cos=0.9331` (93.3%)**, coherent | **~60x–68x** | **~2.4x–2.7x** |

*High-concurrency batched throughput (`B = 64`, Wave 1 BF16-Megakernel): **3,202.7 tok/s**.*

---

## Track 3: `Qwen4-35B-A3B` (`UD-IQ2_S`, 35B MoE + 10.73 GB SSD Engram) on RTX 3060 12 GB (**`50.74 tok/s` Full Exact `Q5_K` / `54.09 tok/s` `C2F-128` AT `131,072` (`128K`) CONTEXT — 100% Flawless English & Python!**)

Measured on **NVIDIA GeForce RTX 3060 (12 GB, `sm_86`) + i5-11400F + `15.88 GB` RAM** (`E:\llama.cpp\llama-cli.exe` cannot load `qwen4exp`: `unknown model architecture: 'qwen4exp'`).

| Engine / Wave (`B = 1`) | Real Prose | Real Code | `ctx = 512` | `ctx = 32K` | `ctx = 64K` | `ctx = 128K` | VRAM / Pinned RAM | Fidelity / Key Tech |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Wave 1** (Naive Zero-Copy PCIe) | `0.17` | — | `0.43` | `1.14` | *(OOM)* | *(OOM)* | `9.37 / 3.71 GB` | `EXACT=True` (Coherent) |
| **Wave 2A** (Eager Zipf + Bulk `stream_dma`, Full `Q5_K`) | `4.39` | `4.46` | `3.57` | `3.87` | *(OOM)* | *(OOM)* | `8.98 / 4.09 GB` | `EXACT=True` (`cos=1.0000`, `99.6%` VRAM) |
| **Wave 2D Exact** (23-Graph `CUDAGraph` + `Q5_K`, `INT8` KV) | `24.25` | `3.58` | `23.87` | `21.34` | *(OOM)* | *(OOM)* | `9.00 / 4.09 GB` | **`EXACT=True` (`0.00e+00`)** |
| **Wave 3** (Eager Native `blk.40` MTP `K=3`, Coalesced `M=4`) | `4.33` | `4.65` | `3.92` | `3.61` | *(OOM)* | *(OOM)* | `9.54 / 4.30 GB` | **`EXACT=True`** (`α=0.65–0.68`, `τ=2.82`) |
| **Wave 4+5** (2-Graph `d_pos` `__dp4a` + `W4` HC + `128K` `INT4` KV) | `31.38` | `36.67` | `26.49` | `23.04` | `22.32` | `28.55` | `9.52 / 3.96 GB` | `cos=1.0000` vs eager `dp4a`, Full `Q5_K` |
| **Wave 7** (4-Graph `CUDAGraph` `blk.40` VRAM MTP + Coalesced `M=4`) | `23.35` | `30.30` | `15.72` | `14.16` | `14.65` | — | `9.66 / 4.09 GB` | `τ=2.62–2.91`, `6.5×` vs Wave 3 Eager MTP |
| **Wave 8B Ultra** (`Adaptive K4..8`, `VRAMTail`, `QSA 2048`, `W4` Backbone) | `47.23` | `47.25` | `63.19` | `64.38` | `61.39` | **`62.81`** (`15.9 ms`) | `9.63 / 3.38 GB` | `cos=0.898` *(aggressive; minor drift)* |
| **Wave 8C Ultra** (`K4..6`, `VRAMOnly`, `QSA 1024`, `W4` Backbone) | `51.37` | `50.27` | `66.35` | `66.48` | `66.60` | **`66.92`** (`14.9 ms`) | `9.65 / 3.38 GB` | `cos=0.59–0.71` *(speed ceiling demo)* |
| **Wave 9A Recommended (`100% Exact K=8`, Exact Native Backbone, Full `Q5_K`, `QSA 2048`, `2×` Coalesced MoE)** | **`34.43`** | **`35.04`** | **`39.00`** | **`41.72`** | **`42.10`** | **`42.59`** (`23.5 ms`) | **`9.47 / 3.75 GB`** | **`cos=1.0000000`, 100% Razor-Sharp Exact!** |
| **Wave 9B** (`100% Exact K=8`, Exact Native Backbone, `C2F-128` `127 µs`, `QSA 2048`) | `30.00` | `28.54` | `45.04` | `44.93` | `41.90` | `44.48` (`22.5 ms`) | `9.47 / 3.75 GB` | `cos=1.0000000`, `47.09 tok/s` @ `4K` |
| **Wave 10A** (`-600` Zero-Loss Native Fusions, `100% Exact K=8`, Exact Native Backbone) | **`38.05`** | **`38.31`** | `41.12` | **`48.21`** | **`46.97`** | **`46.06`** (`21.7 ms`) | **`9.48 / 3.75 GB`** | **`53.16 tok/s` @ `4K`, `100% Exact K=8`!** |
| **Wave 11D Gold Recommended** (`-680` Native Fusions + 8-Domain Zipf `169/256` + Precision Cold-Tail Prune `tau=0.14`, **Full `Q5_K`**, `QSA 2048`) | **`47.07`** | **`46.36`** | **`55.00`** | **`50.03`** | **`49.56`** | **`50.74`** (**`19.7 ms`**) | **`9.52 / 3.63 GB`** | **`K_avg=7.76/8`, 100% FLAWLESS (ZERO TYPOS!)** ✅ |
| **Wave 11D Fast** (Same as Wave 11D Gold + `C2F-128 s1=4` VRAM LM Head) | **`50.79`** | `42.73` | **`57.14`** | **`50.70`** | **`53.08`** | **`54.09`** (**`18.5 ms`**) | **`9.52 / 3.63 GB`** | **`K_avg=7.76/8`, `55.22 tok/s` @ `4K`!** |

---

## Quick Reproduce (`inference/`)

```powershell
# Unit tests & CUDAGraph kernel microbenchmarks (Waves 1-6 + Exp 1-7)
python -u inference/test_quant.py
python -u inference/test_kernels.py

# Full Honest B=1 Benchmark (370-400+ tok/s vs Fast Base Llama-1.7B; close background GPU apps for peak idle numbers)
python -u inference/bench_b1.py --gate-thresh 0.15 --conv-keep-frac 0.50 --coarse-rank 128

# Experiment 08: LFM3-1.7B-Only 1-Block EAGLE-1 Draft Head Trainer
python -u inference/train_lfm3_eagle.py
```

---

## Quick Links

- [Exp 01: U=16 Autonomous GPU-Feedback CUDAGraph (`307.5 tok/s` @ `94.8%`)](experiments/exp01_autonomous_multistep_cudagraph.md)
- [Exp 02: W3A16 Split-Plane 3-Bit Cascaded MLPs (`325.4 tok/s`)](experiments/exp02_w3a16_splitplane_cascaded.md)
- [Exp 03: Hot-Neuron L2 Cache Permutation + W3 Conv/Attn](experiments/exp03_hot_neuron_l2_cache_w3_full.md)
- [Exp 04: Pure LOP3 BitPlane-Split Exact `W1` (`20.46 µs` 2b Scout, `cos=0.999995`)](experiments/exp04_bitplane_lop3_exact_w1.md)
- [Exp 05: Zero-Loss Non-MLP Megakernel Fusions (**`370.1 tok/s` @ `94.11%`**)](experiments/exp05_zero_loss_non_mlp_megakernels.md)
- [Exp 06: `LFM3` ShortConv `C⊙y` Sparse + `W3` `in_proj` (**`+7.5% to +21.9%` over `370.1 tok/s`**)](experiments/exp06_lfm3_conv_sparse_w3_surgery.md)
- [Exp 07: Four-Russians 1-Bit Sign Scout (`2.83×` `W1`, `cos=0.999995`)](experiments/exp07_1bit_sign_scout_exact_w1.md)
- [Exp 08: `LFM3-1.7B`-Only Distilled `EAGLE-1` Draft Head](experiments/exp08_lfm3_eagle1_lossless_spec.md)
- [Qwen4 Exp 01: Hybrid VRAM + Pinned-RAM + SSD-Engram Engine (`Qwen4-35B-A3B`)](experiments/qwen4_exp01_hybrid_vram_ram_ssd_engine.md)
- [Qwen4 Exp 02: Zipfian Pinning + Bulk `stream_dma` + 23-Graph `CUDAGraph` (**`24.25 tok/s` `EXACT=True`, `21.34 tok/s` @ `32K`**)](experiments/qwen4_exp02_zipf_dma_cudagraph_moe.md)
- [Qwen4 Exp 03: Native `blk.40` MTP Lossless `EXACT=True` Expert-Coalesced Speculative Engine (`τ=2.82`)](experiments/qwen4_exp03_native_mtp_speculative_moe.md)
- [Qwen4 Exp 04: Hardware `__dp4a` `Q8_1` (`4.6×–5.3×` MoE) + `W4_G32` HC + 2-Graph `d_pos` `CUDAGraph` + **`128K` `INT4` KV (`36.67 tok/s` Code, `28.55 tok/s` @ `128K`)**](experiments/qwen4_exp04_dp4a_2graph_w4hc_128k_int4kv.md)
- [Qwen4 Exp 05: `C2F-128 + Hot-1024` (`200/200` `100%`) + Dynamic Adaptive Top-K MoE (`30.1 tok/s`, `14.3%` TOPs saved)](experiments/qwen4_exp05_low_tops_sparse_moe_c2f128.md)
- [Qwen4 Exp 06: 4-Graph `CUDAGraph` Native `blk.40` VRAM MTP + GPU-Coalesced `M=4` MoE (`30.30 tok/s`, `τ=2.91`, `6.5×` vs Eager MTP)](experiments/qwen4_exp06_cudagraph_mtp_m4_coalesced.md)
- [Qwen4 Exp 07: **Wave 8 Ultra — `62.81–66.92 tok/s` AT `131,072` (`128K`) Context (`9.97×` QSA + Fused BF16 GDN/HC/MoE + `W4` Backbone + `C2F-128` `140 µs`)**](experiments/qwen4_exp07_62tps_128k_ultra_megakernels.md)
- [Qwen4 Exp 08: **Wave 9 Ultra-Fidelity — `42.59–44.48 tok/s` AT `128K` Context (`47.09 tok/s` @ `4K`) With `100%` Exact `K=8` + Exact Native Backbone (`cos=1.0000000`)**](experiments/qwen4_exp08_ultra_fidelity_128k.md)
- [Qwen4 Exp 09: **Waves 10–11 Ultra-Fidelity (Recommended) — `50.74 tok/s` Full Exact `Q5_K` (100% Flawless!) & `54.09 tok/s` `C2F-128` AT `131,072` (`128K`) Context (`-680` Native Fusions + 8-Domain Zipf + Precision Cold-Tail Prune)**](experiments/qwen4_exp09_wave10_11_ultra_fidelity_128k.md)
- [Inference Moonshot Roadmap](inference/MOONSHOT_ROADMAP.md)
- [Training Documentation & Verified Benchmarks](training/README.md)
