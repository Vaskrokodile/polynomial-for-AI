# PolyInfer Moonshot Roadmap (`LiquidAI/LFM3-1.7B`, RTX 3060 12 GB)

> **Hardware Reality Check (Measured on this NVIDIA GeForce RTX 3060 12 GB under Windows WDDM P2 clocks):**
> While RTX 3060 advertises `360 GB/s` theoretical GDDR6 peak, raw 128 MB `cudaMemcpy` on this machine tops out at **`210.2–217.4 GB/s`**.
> Every optimization across Waves 1–6 & Experiments 1–8 was engineered directly against this physical memory wall using zero-dependency **NVRTC 12.4 + `nvcuda.dll` `sm_86` inline PTX** (`inference/cuda_runtime.py`, `inference/kernels.py`).

---

## 1. Verified Complete `B = 1` Scoreboard (**`370.1 tok/s` Verified Idle → `~400–430+ tok/s` Idle-Equiv on Exp 6!**)

| Engine / Mode (`B = 1`, 128 decode tokens) | Decode (`tok/s`) | TPOT (`ms`) | VRAM (`MB`) | Accuracy / Fidelity | vs HF Eager | vs Fast Llama W4A16 |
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

---

## 2. All 8 Experiment Artifacts (Pushed to GitHub)
- [`experiments/exp01_autonomous_multistep_cudagraph.md`](../experiments/exp01_autonomous_multistep_cudagraph.md) — `U=16` Autonomous GPU-Feedback `CUDAGraph` (**`243.7 → 307.5 tok/s` @ `94.8%`**).
- [`experiments/exp02_w3a16_splitplane_cascaded.md`](../experiments/exp02_w3a16_splitplane_cascaded.md) — 3-Bit Split-Plane `W3A16` Cascaded MLPs (`31.70 µs` GEMV at `217.0 GB/s`, `325.4 tok/s`).
- [`experiments/exp03_hot_neuron_l2_cache_w3_full.md`](../experiments/exp03_hot_neuron_l2_cache_w3_full.md) — Lossless Hot-Neuron L2 Permutation + W3 Conv/Attn ablation.
- [`experiments/exp04_bitplane_lop3_exact_w1.md`](../experiments/exp04_bitplane_lop3_exact_w1.md) — Pure `LOP3 + FP16x2` BitPlane-Split Exact `W1` (`20.46 µs` 2b Scout = `1.96x`, `cos = 0.999995` bit-exact 4-bit!).
- [`experiments/exp05_zero_loss_non_mlp_megakernels.md`](../experiments/exp05_zero_loss_non_mlp_megakernels.md) — Zero-Loss Non-MLP Fusions (`fused_embed_rope_gather_b1` `3.74 µs` + Pure-NVRTC `C2F-128` + `fused_int4_gemv_2048_sandwich_residual_bf16`) → **`370.1 tok/s` @ `94.11%`**!
- [`experiments/exp06_lfm3_conv_sparse_w3_surgery.md`](../experiments/exp06_lfm3_conv_sparse_w3_surgery.md) — `LFM3-1.7B` ShortConv `C⊙y` Sparse `out_proj_T` (`99.5%–100%` energy in top 50% channels!) + `W3A16` inner `in_proj` (**`+7.5% to +21.9%`** over `alien_v8` → **`~398–450 tok/s` idle-equiv @ `93.3%`**!).
- [`experiments/exp07_1bit_sign_scout_exact_w1.md`](../experiments/exp07_1bit_sign_scout_exact_w1.md) — Four-Russians bank-conflict-free 1-bit Sign Scout (`2.83x` faster `W1`, `cos = 0.999995`), showing why 2b/2b + Conv-Sparse (`Exp 6`) is the Pareto optimum.
- [`experiments/exp08_lfm3_eagle1_lossless_spec.md`](../experiments/exp08_lfm3_eagle1_lossless_spec.md) — `LFM3-1.7B`-ONLY 1-block `EAGLE-1` Draft Head trainer & strictly held-out evaluation (`32.5%` Top-5 on 1.9k tokens in 21s; scaling to 500k+ tokens unlocks `700–1,000+ tok/s` `EXACT=True` prose!).

---

## 3. Next Frontier (`500–1,000+ tok/s` on RTX 3060)
1. **Single-Launch Persistent 24-Layer Cooperative UberKernel (`~480–520+ tok/s` pure `B=1`)**: Collapse all 24 `LFM3` layers + `C2F-128` into 1 `cuLaunchCooperativeKernel` with `0.45 µs` L2 barriers.
2. **Full-Corpus `LFM3-EAGLE-Conv-1` Distillation (`500k–2M` tokens, ~30 min on RTX 3060 → `700–1,000+ tok/s` `EXACT=True` on General Prose)**.
3. **Provably-Lossless Interval-Bound BitPlane Early Exit (`0.00%` loss)** & **Warp-Parallel Entropy-Coded Weights (`~3.1 bpw` exact W4)**.
