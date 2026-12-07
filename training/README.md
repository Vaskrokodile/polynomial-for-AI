# FlashFactor v3 (Moonshot Edition): Zero-Materialization Subspace, Full-Rank Monarch Manifold & Polar-Express

**FlashFactor** is a GPU-native PyTorch library (`flashfactor/`) combining zero-materialization subspace factorization, native full-rank Monarch tensor-core manifolds, cross-layer spectral coupling, Fisher null-space continual protection, and 3D batched Polar-Express orthogonalization.

Tested on an **NVIDIA GeForce RTX 3060 (12 GB)** (`PyTorch 2.6.0+cu124`, BF16 Tensor Cores + TF32), FlashFactor v3 achieves:
- **Up to 5.43x wall-clock speedup** and **73.8% peak VRAM reduction** over Dense AMP + Fused AdamW on LLM SwiGLU MLP blocks (`4096 -> 11008 -> 4096`)—and **21.49x faster** than Standard GaLore / **35.83x faster** than Full Muon.
- **End-to-end 122.6M-param Transformer LM breakthroughs:**
  - **`FF-v3-Monarch-Polar` & `FF-v3-Monarch-Adam`**: Hit **1.2669** and **1.2707** final loss (far below Dense `1.5442`, Standard GaLore `1.5280`, and LoRA `1.5982`), run up to **19,651 tok/s** (**1.48x faster** than Dense, **2.54x faster** than GaLore, faster than LoRA), cut peak VRAM by **25.2%**, and beat Dense's 72.5s final loss in just **15–16 seconds** (**>4.4x faster time-to-quality**).
  - **`FlashFactor-v2-Adam` (drop-in dense weights)**: **1.3446 final loss**, **37.5% less peak VRAM** (`2184.7 MB` vs `3494.6 MB`, smaller than LoRA `2225.3 MB`), and **1.20x faster** than Dense (**15,903 tok/s**).
  - **`FF-v3-DirectBF16` (drop-in dense weights)**: Lowest peak VRAM of all 8 methods (**2170.0 MB**, **37.9% saved**), **1.16x faster** than Dense (`15,466 tok/s`), and **1.5392** loss.

---

## Architecture & Moonshots Implemented

### Drop-In Dense Subspace Engine (`flashfactor/linear.py`, `optimizer.py`, `primitives.py`)
1. **Zero-Materialization Associative Backward (`weight.requires_grad = False`)**: Computes $R = (dY\,P)^\top X$ or $dY^\top(X Q)$ directly so full $d_{\text{out}} \times d_{\text{in}}$ gradients never touch HBM.
2. **Zero-SVD Warm-Started Block Krylov + Shifted Cholesky-QR2/3**: Implicit power iteration against $(X, dY)$ with Rayleigh–Ritz $r \times r$ `eigh` spectral sorting (`spectral_sort=True`).
3. **Length-Squared Importance Sampling (Moonshot #7)**: On refresh steps (`refresh_sample_ratio < 1.0`), selects top-energy tokens by exact rank-1 Frobenius norm $\|dy_i\|_2 \|x_i\|_2$.
4. **Lazy-Merge Dual-Precision Subspace (`lazy_merge=True`)**: Stores base weights in BF16 and accumulates updates in an FP32 subspace delta $\Delta$, merging once per refresh while reusing $U = dY\,P$ and $H = X\,Q$ across forward/backward.
5. **DirectBF16 + Error-Feedback Carry + Token-Gated Backward (Moonshot #10, `direct_bf16=True`)**: Updates native BF16 weights directly via `addmm_` with an FP32 quantization-residual carry buffer, zero-sync 0D-scalar GPU clipping, and vectorized 3D cautious masking.

### Moonshot Manifold & Continual/MDL Modules (`flashfactor/monarch.py`, `moonshots.py`)
6. **Native Full-Rank Monarch Manifold (Moonshot #2, `MonarchFactorLinear`)**: Dense $W \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ never exists; weights live natively as two batched 3D Tensor-Core blocks $w_1(b_1, n_1, b_2 c)$ and $w_2(b_2, b_1 c, n_2)$ with $b_1 b_2 c \ge \min(d_{\text{in}}, d_{\text{out}})$ (100% full rank). Includes closed-form Frobenius-optimal SVD projection `from_linear`.
7. **3D Batched Polar-Express + PolarAdam (`MonarchOptimizer(..., mode="polar_adam")`)**: Combines adaptive Adam second-moment scaling with **4-step minimax Polar Express** (`POLAR_EXPRESS_4_COEFFS`) executed in parallel across all Monarch blocks via 3D `torch.bmm`/`torch.baddbmm` (concentrating BF16 singular values onto $[0.9933, 1.0079]$).
8. **Cross-Layer 3D Global Spectral Bridge (Moonshot #3, `CrossLayerSpectralBridge`)**: Couples layers of identical shape through a shared global dictionary $(U, V)$ mixed via per-layer $(r_g, r_g)$ cores.
9. **Fisher Null-Space Continual Guard (Moonshot #4, `FisherNullSpaceGuard`)**: Calibrates per-layer top-$k$ activation cores via Cholesky-QR2 and projects Task B gradients into $(I - U U^\top)$—verified in Test 18 to cut Task A forgetting by **4.74x** while reducing Task B loss **33.7x**.
10. **Variational Schatten-1 MDL Regularizer (Moonshot #8, `SpectralMDLRegularizer`)**: Penalizes $\frac{\lambda}{2}(\|W_1\|_F^2 + \|W_2\|_F^2)$ in $O(\mathrm{nnz})$ time with zero SVD.

---

## Verified RTX 3060 (12 GB) Benchmarks

### 1. Layer & SwiGLU MLP Microbenchmark (`bench_micro.py`, `r=128`, `update_proj_gap=100`)

#### `Square-2048` (`2048 -> 2048`, `N=2048`)
| Method | Steady (ms) | Refresh (ms) | Amortized (ms) | vs Dense | Peak VRAM (MB) | VRAM Saved |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dense AMP+AdamW | 4.622 | 4.622 | 4.622 | 1.00x | 120.3 | 0.0% |
| Standard GaLore | 3.319 | 1155.509 | 14.841 | 0.31x | 163.8 | -36.2% |
| Full Muon (NS-5) | 17.860 | 17.860 | 17.860 | 0.26x | 136.2 | -13.3% |
| FlashFactor-v2-Adam | 2.761 | 11.968 | 2.853 | 1.62x | **78.9** | **34.4%** |
| FF-v3-DirectBF16 | 4.079 | 13.915 | 4.178 | 1.11x | 92.8 | 22.9% |
| **FF-v3-Monarch-Adam** | **2.554** | **2.554** | **2.554** | **1.81x** | 88.3 | 26.6% |
| FF-v3-Monarch-Polar | 3.522 | 3.522 | 3.522 | 1.31x | 84.3 | 29.9% |

#### `Square-4096` (`4096 -> 4096`, `N=2048`)
| Method | Steady (ms) | Refresh (ms) | Amortized (ms) | vs Dense | Peak VRAM (MB) | VRAM Saved |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dense AMP+AdamW | 15.950 | 15.950 | 15.950 | 1.00x | 368.3 | 0.0% |
| Standard GaLore | 12.793 | 10911.755 | 121.783 | 0.13x | 536.3 | -45.6% |
| Full Muon (NS-5) | 120.409 | 120.409 | 120.409 | 0.13x | 432.2 | -17.4% |
| FlashFactor-v2-Adam | 8.770 | 21.010 | 8.892 | 1.79x | 157.3 | 57.3% |
| FF-v3-DirectBF16 | 9.458 | 19.773 | 9.562 | 1.67x | 185.2 | 49.7% |
| **FF-v3-Monarch-Adam** | **3.900** | **3.900** | **3.900** | **4.09x** | 160.3 | 56.5% |
| **FF-v3-Monarch-Polar** | **4.975** | **4.975** | **4.975** | **3.21x** | **152.3** | **58.7%** |

#### `SwiGLU-MLP-2048` (`2048 -> 5504 -> 2048`, `N=2048`)
| Method | Steady (ms) | Refresh (ms) | Amortized (ms) | vs Dense | Peak VRAM (MB) | VRAM Saved |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dense AMP+AdamW | 33.336 | 33.336 | 33.336 | 1.00x | 664.3 | 0.0% |
| Standard GaLore | 27.882 | 3384.601 | 61.449 | 0.54x | 560.5 | 15.6% |
| Full Muon (NS-5) | 122.492 | 122.492 | 122.492 | 0.27x | 532.2 | 19.9% |
| FlashFactor-v2-Adam | 20.709 | 57.865 | 21.080 | 1.58x | 295.3 | 55.5% |
| FF-v3-DirectBF16 | 21.989 | 52.263 | 22.292 | 1.50x | 298.6 | 55.0% |
| **FF-v3-Monarch-Adam** | **11.576** | **11.576** | **11.576** | **2.88x** | **270.3** | **59.3%** |
| **FF-v3-Monarch-Polar** | **14.940** | **14.940** | **14.940** | **2.23x** | **270.3** | **59.3%** |

#### `SwiGLU-MLP-4096` (`4096 -> 11008 -> 4096`, `N=1024`)
| Method | Steady (ms) | Refresh (ms) | Amortized (ms) | vs Dense | Peak VRAM (MB) | VRAM Saved |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dense AMP+AdamW | 86.026 | 86.026 | 86.026 | 1.00x | 2198.3 | 0.0% |
| Standard GaLore | 61.603 | 27966.154 | 340.648 | 0.25x | 2012.4 | 8.5% |
| Full Muon (NS-5) | 748.226 | 748.226 | 748.226 | 0.11x | 1940.2 | 11.7% |
| FlashFactor-v2-Adam | 36.046 | 81.386 | 36.500 | 2.36x | 909.4 | 58.6% |
| FF-v3-DirectBF16 | 40.903 | 74.700 | 41.241 | 2.09x | 885.2 | 59.7% |
| **FF-v3-Monarch-Adam** | **15.854** | **15.854** | **15.854** | **5.43x** | **576.5** | **73.8%** |
| **FF-v3-Monarch-Polar** | **20.880** | **20.880** | **20.880** | **4.12x** | **576.5** | **73.8%** |

---

### 2. End-to-End 122.6M-Param Transformer LM Benchmark (`bench_transformer.py`)
Pre-LN RoPE + RMSNorm + SwiGLU (`6 layers, d_model=1280, n_heads=16, d_ff=3584, seq_len=256, batch_size=16, r=64, T=50, 240 steps`) on structured associative-recall + modular-arithmetic + compositional-rule sequences:

| Method | ms/step | Speedup vs Dense | Throughput (tok/s) | Peak VRAM (MB) | VRAM Saved | Final Loss |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dense AMP+AdamW | 308.39 | 1.00x | 13,282 | 3494.6 | 0.0% | 1.5442 |
| LoRA (`r=64`) | 267.07 | 1.15x | 15,337 | 2225.3 | 36.3% | 1.5982 |
| Standard GaLore | 529.13 | 0.58x | 7,741 | 2653.8 | 24.1% | 1.5280 |
| **FlashFactor-v2-Adam** | **257.57** | **1.20x** | **15,903** | **2184.7** | **37.5%** | **1.3446** |
| **FF-v3-DirectBF16** | **264.85** | **1.16x** | **15,466** | **2170.0** | **37.9%** | 1.5392 |
| **FF-v3-Monarch-Adam** | **208.44** | **1.48x** | **19,651** | 2613.4 | 25.2% | **1.2707** |
| **FF-v3-Monarch-Polar** | **218.59** | **1.41x** | **18,739** | 2613.4 | 25.2% | **1.2669** |
| **FF-v3-CrossLayerMon** | **248.09** | **1.24x** | **16,510** | 2685.3 | 23.2% | **1.2802** |

---

## Quick Start

### Option A: Native Full-Rank Monarch + PolarAdam (Max Speed + Lowest Loss)
```python
import torch
from flashfactor import MonarchOptimizer, replace_linear_with_monarch

replace_linear_with_monarch(model, min_dim=512, compute_dtype=torch.bfloat16)
optimizer = MonarchOptimizer(model, lr=1.5e-3, mode="polar_adam")  # or mode="cautious_adam"

optimizer.zero_grad()
loss = model(x, y)
loss.backward()
optimizer.step()
```

### Option B: Drop-In Dense Weights (`FlashFactor-v2-Adam` / `FF-v3-DirectBF16` — Lowest VRAM)
```python
import torch
from flashfactor import FlashFactorOptimizer, replace_linear_with_flashfactor

replace_linear_with_flashfactor(
    model, rank=64, compute_dtype=torch.bfloat16, lazy_merge=True,
    n_power_iters=2, spectral_sort=True, refresh_sample_ratio=0.5,
)
optimizer = FlashFactorOptimizer(model, lr=1.5e-3, mode="adam", cautious=True, update_proj_gap=50)
```

### Run Full Verification & Benchmarks
```powershell
python -u tests/test_flashfactor.py   # 20/20 math & numerical checks
python -u bench_micro.py              # Layer & SwiGLU MLP microbenchmark
python -u bench_transformer.py        # 122.6M Transformer LM benchmark
```
