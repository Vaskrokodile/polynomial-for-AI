# Polynomial for AI

High-speed **polynomial, factorization, custom CUDA megakernel, native hardware quantization, and high-concurrency serving** research & engineering for modern LLMs — built, verified, and benchmarked end-to-end on a single **NVIDIA GeForce RTX 3060 (12 GB, `sm_86`)**.

---

## Repository Layout

- **[`training/`](training/)** — **FlashFactor v3 (Moonshot Edition)**: Zero-materialization implicit-subspace training, native full-rank Monarch tensor-core manifolds, 3D batched 4-step minimax Polar Express, Cross-Layer 3D Spectral Bridges, Fisher Null-Space Continual Guards, and Variational Schatten-1 MDL Regularization.
- **[`inference/`](inference/)** — **PolyInfer (`LiquidAI/LFM3-1.7B`, Waves 1–6)**: Zero-dependency NVRTC 12.4 + `nvcuda.dll` `sm_86` CUDA C++ megakernels, `LOP3 + FP16x2` W4A16 GEMV, 1-cycle hardware **`__dp4a` `W4A8`** with instant in-register INT8 activation quantization, **BitPlane-Sliced 2-bit MSB-First Predictive `W1` + 2-bit LSB Bit-Exact Refine**, Gate-First Cascaded `W1→W3` + K-Transposed Coalesced `W2_T`, **Native On-the-Fly INT8 Paged KV Cache**, `55.7 µs` Rank-128 Stride-256 Coarse-to-Fine LM Head, and 0-ULP Bit-Exact 1-Weight-Read `M=5` Speculative Verification.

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
| Wave 4/5: `alien_w4a16` (`C2F-128+perm+hot256` + L2 Pin) | 197.3–207.3 | 4.82–5.07 | 1,769.4 | `cos=0.9646`, `9/32` ref | 29.9x–31.4x | 1.20x–1.26x |
| **Wave 4/5A: `alien_v4_cascaded` (Gate-First `W1→W3` + Fused `W2_T`)** | **243.7–256.6** | **3.90–4.10** | **1,781.3** | `cos=0.9481` | **36.9x–38.9x** | **1.49x–1.56x** |
| **Wave 6A: `alien_v6_bitplane_w4a8` (BitPlane 2b-MSB `W1` + `__dp4a` + INT8 KV)** | **224.0** | **4.46** | **2,026.4** | `cos=0.9481`, `4/32` ref | **33.9x** | **1.37x** |
| **Wave 6A+: `alien_v6_hybrid_cascaded` (`LOP3` Cascaded + `τ[24]` + `W2 __dp4a` + INT8 KV)** | **227.4** | **4.40** | **1,730.8** | `cos=0.9481` | **34.5x** | **1.39x** |
| **Wave 6B: `alien_v6_w4a8_spec` (Prose, `W2 __dp4a` `M=5` + INT8 KV)** | **186.5** | **5.36** | **1,748.7** | **`EXACT=True`** | **28.3x** | **1.14x** |
| **Wave 6B: `alien_v6_w4a8_spec` (Code, `W2 __dp4a` `M=5` + INT8 KV)** | **265.5** | **3.77** | **1,764.5** | **`EXACT=True`** | **40.2x** | **1.62x** |

*High-concurrency batched throughput (`B = 64`, Wave 1 BF16-Megakernel): **3,202.7 tok/s**.*

---

## Quick Reproduce (`inference/`)

```powershell
# Unit tests & CUDAGraph kernel microbenchmarks (Waves 1-6)
python -u inference/test_quant.py
python -u inference/test_kernels.py

# Full Honest B=1 Benchmark (PolyInfer Waves 4-6 vs Fast Base Llama-1.7B)
python -u inference/bench_b1.py --gate-thresh 0.15 --target-keep-frac 0.42 --coarse-rank 128
```

---

## Quick Links

- [Inference Moonshot Roadmap (Waves 1–6 + Wave 7A–7F)](inference/MOONSHOT_ROADMAP.md)
- [Training Documentation & Verified Benchmarks](training/README.md)
- [Factorization Algorithms & Moonshots Reference](training/FACTORIZATION_ALGORITHMS_AND_MOONSHOTS.md)
