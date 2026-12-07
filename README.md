# Polynomial for AI

High-speed **polynomial, factorization, custom CUDA megakernel, and high-concurrency serving** research & engineering for modern LLMs, built and benchmarked on a single **NVIDIA GeForce RTX 3060 (12 GB, `sm_86`)**.

---

## Repository Layout

- **[`training/`](training/)** — **FlashFactor v3 (Moonshot Edition)**: Zero-materialization implicit-subspace training, native full-rank Monarch tensor-core manifolds, 3D batched 4-step minimax Polar Express, Cross-Layer 3D Spectral Bridges, Fisher Null-Space Continual Guards, and Variational Schatten-1 MDL Regularization.
  - Up to **5.43x faster** and **73.8% less VRAM** on 7B-sized SwiGLU MLP blocks (`4096 -> 11008 -> 4096`).
  - Up to **1.48x faster** (`19,651 tok/s`), **4.4x+ faster time-to-quality**, and **1.2669 vs 1.5442** final loss on a 122.6M-param Llama-style LM.
- **[`inference/`](inference/)** — **PolyInfer (`LiquidAI/LFM3-1.7B`)**: Custom zero-dependency NVRTC 12.4 `sm_86` CUDA C++ megakernels, polynomial/Hadamard/W4A16/SVDQuant factorization, lossless speculative decoding, and a native vLLM-style hybrid paged-KV + sliding-window + conv-state continuous-batching engine with CUDA Graphs. *(In active multi-agent moonshot development!)*

---

## Quick Links

- [Training Documentation & Verified Benchmarks](training/README.md)
- [Factorization Algorithms & Moonshots Reference](training/FACTORIZATION_ALGORITHMS_AND_MOONSHOTS.md)
