# Polynomial for AI

High-speed **polynomial, factorization, custom CUDA megakernel, and high-concurrency serving** research & engineering for modern LLMs — built, verified, and benchmarked end-to-end on a single **NVIDIA GeForce RTX 3060 (12 GB, `sm_86`)**.

---

## Repository Layout

- **[`training/`](training/)** — **FlashFactor v3 (Moonshot Edition)**: Zero-materialization implicit-subspace training, native full-rank Monarch tensor-core manifolds, 3D batched 4-step minimax Polar Express, Cross-Layer 3D Spectral Bridges, Fisher Null-Space Continual Guards, and Variational Schatten-1 MDL Regularization.
- **[`inference/`](inference/)** — **PolyInfer (`LiquidAI/LFM3-1.7B`)**: Zero-dependency NVRTC 12.4 + `nvcuda.dll` `sm_86` CUDA C++ megakernels, `LOP3 + FP16x2` W4A16 GEMV, Gate-First Cascaded `W1→W3` Lazy SwiGLU + K-Transposed Coalesced `W2_T`, `55.7 µs` Rank-128 Stride-256 Coarse-to-Fine LM Head, 0-ULP Bit-Exact 1-Weight-Read `M=5` Speculative Verification, and a native vLLM-style hybrid paged-KV + sliding-window + conv-state engine with `CUDAGraph`s.

---

## Track 1: Training Benchmarks (`FlashFactor v3`, RTX 3060 12 GB)

- **Microbenchmark (`SwiGLU-MLP-4096`, `4096 → 11008 → 4096`)**: Up to **5.43x faster** and **73.8% less VRAM** than dense BF16.
- **122.6M-Param Llama-Style LM**:
  - `FF-v3-Monarch-Adam`: **208.44 ms/step** (**19,651 tok/s**, **1.48x** faster than Dense), **1.2707** final loss (vs Dense **1.5442**).
  - `FF-v3-Monarch-Polar`: **1.2669** final loss (**4.4x+** faster time-to-quality).
- See [`training/README.md`](training/README.md) and [`training/FACTORIZATION_ALGORITHMS_AND_MOONSHOTS.md`](training/FACTORIZATION_ALGORITHMS_AND_MOONSHOTS.md).

---

## Track 2: `B = 1` Inference Benchmarks (`LiquidAI/LFM3-1.7B` vs Honest Fast Base Llama-1.7B)

Measured on **NVIDIA GeForce RTX 3060 (12 GB, `217 GB/s` measured WDDM GDDR6 ceiling)**, `PyTorch 2.6.0+cu124`, `128` decode tokens:

| Engine / Mode (`B = 1`) | Decode (`tok/s`) | TPOT (`ms`) | VRAM (`MB`) | Fidelity | vs HF Eager | vs Fast Llama W4A16 |
|---|---:|---:|---:|---|---:|---:|
| HF Eager `LiquidAI/LFM3-1.7B` (BF16) | 6.6 | 151.11 | 3,311.4 | `cos=1.0000` | 1.0x | 0.04x |
| HF Eager Base Llama-1.7B (BF16) | 14.2 | 70.67 | 3,155.7 | — | 2.2x | 0.09x |
| Fast Base Llama-1.7B (BF16 CUDAGraph) | 64.0 | 15.62 | 3,180.4 | — | 9.7x | 0.39x |
| Fast Base Llama-1.7B (W4A16 CUDAGraph) | 164.0 | 6.10 | 1,394.4 | — | 24.8x | 1.00x |
| Wave 2: PolyInfer W4A16-Megakernel | 182.5 | 5.48 | 1,552.4 | `cos=0.9614` | 27.7x | 1.11x |
| Wave 4/5: `alien_w4a16` (`C2F-128+perm+hot256` + L2 Pin) | 187.2–207.3 | 4.82–5.34 | 1,769.4 | `cos=0.9646` | 28.4x–31.4x | 1.14x–1.26x |
| **Wave 4/5A: `alien_v4_cascaded` (Gate-First `W1→W3` + Fused `W2_T`)** | **251.5–256.6** | **3.90–3.98** | **1,781.3** | `cos=0.9481` | **38.1x–38.9x** | **1.53x–1.56x** |
| **Wave 5B: `alien_speculative` (Prose, 1-Read `M=5` Verify)** | **189.9** | **5.27** | **1,779.5** | **`EXACT=True`** | **28.8x** | **1.16x** |
| **Wave 5B: `alien_speculative` (Code, 1-Read `M=5` Verify)** | **264.3–270.6** | **3.69–3.78** | **1,795.4** | **`EXACT=True`** | **40.0x–41.0x** | **1.61x–1.65x** |

*High-concurrency batched throughput (`B = 64`, Wave 1 BF16-Megakernel): **3,202.7 tok/s**.*

---

## Quick Reproduce (`inference/`)

```powershell
# Unit tests & CUDAGraph kernel microbenchmarks
python -u inference/test_quant.py
python -u inference/test_kernels.py

# Full Honest B=1 Benchmark (PolyInfer Waves 4/5 vs Fast Base Llama-1.7B)
python -u inference/bench_b1.py --gate-thresh 0.15 --coarse-rank 128
```

---

## Quick Links

- [Inference Moonshot Roadmap (Waves 1–5 + Wave 6A–6E)](inference/MOONSHOT_ROADMAP.md)
- [Training Documentation & Verified Benchmarks](training/README.md)
- [Factorization Algorithms & Moonshots Reference](training/FACTORIZATION_ALGORITHMS_AND_MOONSHOTS.md)
