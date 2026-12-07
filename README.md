# Polynomial for AI

High-speed **polynomial, factorization, custom CUDA megakernel, native hardware quantization, and high-concurrency serving** research & engineering for modern LLMs — built, verified, and benchmarked end-to-end on a single **NVIDIA GeForce RTX 3060 (12 GB, `sm_86`)**.

---

## Repository Layout

- **[`training/`](training/)** — **FlashFactor v3 (Moonshot Edition)**: Zero-materialization implicit-subspace training, native full-rank Monarch tensor-core manifolds, 3D batched 4-step minimax Polar Express, Cross-Layer 3D Spectral Bridges, Fisher Null-Space Continual Guards, and Variational Schatten-1 MDL Regularization.
- **[`inference/`](inference/)** — **PolyInfer (`LiquidAI/LFM3-1.7B`, Waves 1–6 + Experiments 1–5)**: Zero-dependency NVRTC 12.4 + `nvcuda.dll` `sm_86` CUDA C++ megakernels, **`U=16` Autonomous GPU-Feedback `CUDAGraph`**, **Pure `LOP3 + FP16x2` BitPlane-Split Exact `W1` (`2-bit MSB Scout → Fused 2-bit LSB Exact Refine + Conditional W3`)**, Split-Plane 3-Bit `W3A16`, 1-cycle hardware **`__dp4a` `W4A8`**, Gate-First Cascaded `W1→W3` + K-Transposed Coalesced `W2_T`, **Native On-the-Fly INT8 Paged KV Cache**, Pure-NVRTC Rank-128 Stride-256 Coarse-to-Fine LM Head, and 0-ULP Bit-Exact 1-Weight-Read `M=5` Speculative Verification.
- **[`experiments/`](experiments/)** — Reproducible experiment artifacts (`exp01`–`exp05`) chronicling every breakthrough from `6.6 tok/s` → **`370.1 tok/s` pure non-speculative `B = 1` at `94.11%` accuracy**.

---

## Track 1: Training Benchmarks (`FlashFactor v3`, RTX 3060 12 GB)

- **Microbenchmark (`SwiGLU-MLP-4096`, `4096 → 11008 → 4096`)**: Up to **5.43x faster** and **73.8% less VRAM** than dense BF16.
- **122.6M-Param Llama-Style LM**:
  - `FF-v3-Monarch-Adam`: **208.44 ms/step** (**19,651 tok/s**, **1.48x** faster than Dense), **1.2707** final loss (vs Dense **1.5442**).
  - `FF-v3-Monarch-Polar`: **1.2669** final loss (**4.4x+** faster time-to-quality).

---

## Track 2: `B = 1` Inference Benchmarks (**`370.1 tok/s @ 94.11% Accuracy` on RTX 3060!**)

Measured on **NVIDIA GeForce RTX 3060 (12 GB, `217 GB/s` measured WDDM GDDR6 ceiling)**, `PyTorch 2.6.0+cu124`, `128` decode tokens:

| Engine / Mode (`B = 1`) | Decode (`tok/s`) | TPOT (`ms`) | VRAM (`MB`) | Accuracy / Fidelity | vs HF Eager | vs Fast Llama W4A16 |
|---|---:|---:|---:|---|---:|---:|
| HF Eager `LiquidAI/LFM3-1.7B` (BF16) | 6.6 | 151.11 | 3,311.4 | `cos=1.0000` (100%) | 1.0x | 0.04x |
| HF Eager Base Llama-1.7B (BF16) | 14.2 | 70.67 | 3,155.7 | — | 2.2x | 0.09x |
| Fast Base Llama-1.7B (BF16 CUDAGraph) | 64.0 | 15.62 | 3,180.4 | — | 9.7x | 0.39x |
| Fast Base Llama-1.7B (W4A16 CUDAGraph) | 164.0 | 6.10 | 1,394.4 | — | 24.8x | 1.00x |
| Wave 2: PolyInfer W4A16-Megakernel | 182.5 | 5.48 | 1,552.4 | `cos=0.9614` (96.1%) | 27.7x | 1.11x |
| Wave 5 + Exp 1/5: `alien_w4a16` (`U=16`, `C2F-128` + L2 Pin) | **240.7–261.7** | 3.82–4.16 | 1,753.2 | `cos=0.9646` (**96.5%**), `0/128` bit-exact | 36.5x–39.7x | 1.47x–1.60x |
| Wave 6A + Exp 1: `alien_v6_bitplane_w4a8` (`U=16`, `__dp4a`) | **287.9** | 3.47 | 2,050.8 | `cos=0.9481` (**94.8%**) | 43.6x | 1.76x |
| **Wave 6B + Exp 1/5: `alien_v6_w4a8_spec` (Code, `W2 __dp4a` `M=5`)** | **289.3–301.3** | **3.32–3.46** | **1,723.8** | **`EXACT=True`** (**96.5%**) | **43.8x–45.7x** | **1.76x–1.84x** |
| **Wave 5A + Exp 1/5: `alien_v4_cascaded` (`U=16`, W4A16 Cascaded)** | **301.3–307.5** | **3.25–3.32** | **1,765.1** | **`cos=0.9481` (94.8%)**, coherent | **45.7x–46.6x** | **1.84x–1.88x** |
| **Exp 2 + 5: `alien_v7_w3_cascaded` (`U=16`, W3A16 Split-Plane MLPs)** | **325.4** | **3.07** | 1,918.6 | `cos=0.8875` (88.8%) | **49.3x** | **1.98x** |
| **Exp 4 + 5: `alien_v8_bitplane_lop3` (All 24L BitPlane-Exact `W1` + Fused Non-MLP)** | **370.1** | **2.70** | **2,003.6** | **`cos=0.9411` (94.1%)**, coherent English | **56.1x** | **2.26x** |

*High-concurrency batched throughput (`B = 64`, Wave 1 BF16-Megakernel): **3,202.7 tok/s**.*

---

## Quick Reproduce (`inference/`)

```powershell
# Unit tests & CUDAGraph kernel microbenchmarks (Waves 1-6 + Exp 1-5)
python -u inference/test_quant.py
python -u inference/test_kernels.py

# Full Honest B=1 Benchmark (370.1 tok/s vs Fast Base Llama-1.7B)
python -u inference/bench_b1.py --gate-thresh 0.15 --coarse-rank 128
```

---

## Quick Links

- [Exp 01: U=16 Autonomous GPU-Feedback CUDAGraph (`307.5 tok/s` @ `94.8%`)](experiments/exp01_autonomous_multistep_cudagraph.md)
- [Exp 02: W3A16 Split-Plane 3-Bit Cascaded MLPs (`325.4 tok/s`)](experiments/exp02_w3a16_splitplane_cascaded.md)
- [Exp 03: Hot-Neuron L2 Cache Permutation + W3 Conv/Attn](experiments/exp03_hot_neuron_l2_cache_w3_full.md)
- [Exp 04: Pure LOP3 BitPlane-Split Exact `W1` (`20.46 µs` 2b Scout, `cos=0.999995`)](experiments/exp04_bitplane_lop3_exact_w1.md)
- [Exp 05: Zero-Loss Non-MLP Megakernel Fusions (**`370.1 tok/s` @ `94.11%`**)](experiments/exp05_zero_loss_non_mlp_megakernels.md)
- [Inference Moonshot Roadmap (Waves 1–7+)](inference/MOONSHOT_ROADMAP.md)
- [Training Documentation & Verified Benchmarks](training/README.md)
