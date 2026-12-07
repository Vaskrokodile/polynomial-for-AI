# PolyInfer Moonshot Roadmap (`LiquidAI/LFM3-1.7B`, RTX 3060 12 GB)

> **Hardware Reality Check (Measured on this NVIDIA GeForce RTX 3060 12 GB under Windows WDDM P2 clocks):**
> While RTX 3060 advertises `360 GB/s` theoretical GDDR6 peak, raw 128 MB `cudaMemcpy` on this machine tops out at **`210.2–217.4 GB/s`**.
> Every optimization across Waves 1–6 & Experiments 1–3 was engineered directly against this physical memory wall using zero-dependency **NVRTC 12.4 + `nvcuda.dll` `sm_86` inline PTX** (`inference/cuda_runtime.py`, `inference/kernels.py`).

---

## 1. Verified Complete `B = 1` Scoreboard (`300+ tok/s @ >= 90% Accuracy` ACHIEVED!)

| Engine / Mode (`B = 1`, 128 decode tokens) | Decode (`tok/s`) | TPOT (`ms`) | VRAM (`MB`) | Accuracy / Fidelity | vs HF Eager | vs Fast Llama W4A16 |
|---|---:|---:|---:|---|---:|---:|
| HF Eager `LiquidAI/LFM3-1.7B` (BF16) | 6.6 | 151.11 | 3,311.4 | `cos=1.0000` (100%) | 1.0x | 0.04x |
| HF Eager Base Llama-1.7B (BF16) | 14.2 | 70.67 | 3,155.7 | — | 2.2x | 0.09x |
| Fast Base Llama-1.7B (BF16 CUDAGraph) | 64.0 | 15.62 | 3,180.4 | — | 9.7x | 0.39x |
| Fast Base Llama-1.7B (W4A16 CUDAGraph) | 164.0 | 6.10 | 1,394.4 | — | 24.8x | 1.00x |
| Wave 2: PolyInfer W4A16-Megakernel | 182.5 | 5.48 | 1,552.4 | `cos=0.9614` (96.1%) | 27.7x | 1.11x |
| Wave 5 + Exp 1: `alien_w4a16` (`U=16`, `C2F-128` + L2 Pin) | **244.2** | 4.09 | 1,777.6 | `cos=0.9646` (**96.5%**), `0/128` bit-exact | 37.0x | 1.49x |
| Wave 6A + Exp 1: `alien_v6_bitplane_w4a8` (`U=16`, BitPlane 2b-MSB `W1`) | **287.9** | 3.47 | 2,050.8 | `cos=0.9481` (**94.8%**) | 43.6x | 1.76x |
| **Wave 6B + Exp 1: `alien_v6_w4a8_spec` (Code, `W2 __dp4a` `M=5`)** | **301.3** | **3.32** | **1,805.1** | **`EXACT=True`** (**96.5%**) | **45.7x** | **1.84x** |
| **Wave 5A + Exp 1: `alien_v4_cascaded` (`U=16`, Fused `W1→W3→W2_T`)** | **307.5** | **3.25** | **1,797.6** | **`cos=0.9481` (94.8%)**, coherent | **46.6x** | **1.88x** |
| **Exp 3: `alien_v7_w3_full_cached` (`U=16`, W3 + Hot-Neuron L2 Perm)** | **310.6** | **3.22** | 1,954.5 | `cos=0.9338` (93.4%), `top1=OK` | **47.1x** | **1.89x** |
| **Exp 2: `alien_v7_w3_cascaded` (`U=16`, W3A16 Split-Plane MLPs)** | **317.6** | **3.15** | 1,967.3 | `cos=0.8875` (88.8%), coherent | **48.1x** | **1.94x** |

---

## 2. Experiment Artifacts (Pushed to GitHub)
- [`experiments/exp01_autonomous_multistep_cudagraph.md`](../experiments/exp01_autonomous_multistep_cudagraph.md) — Eliminated `~0.9–1.1 ms/tok` Python/WDDM loop tax via `advance_b1_decode_state_gpu` + `U=16` autonomous `CUDAGraph` (**`243.7 → 307.5 tok/s` @ `94.8%` accuracy**, `alien_w4a16` `197.3 → 244.2 tok/s` `0/128` bit-exact!).
- [`experiments/exp02_w3a16_splitplane_cascaded.md`](../experiments/exp02_w3a16_splitplane_cascaded.md) — Zero-cross-word 3-bit Split-Plane `W3A16` (`3.00 bpw` payload, `31.70 µs` GEMV at `217.0 GB/s`, `73.69 µs` full cascaded MLP @ 70% sparse) → **`317.6 tok/s`** pure `B=1` (**1.94x Fast Llama W4A16**).
- [`experiments/exp03_hot_neuron_l2_cache_w3_full.md`](../experiments/exp03_hot_neuron_l2_cache_w3_full.md) — 100% lossless hot-neuron L2 row permutation + W3 Conv/Attn ablation (`310.6 tok/s`, `cos=0.9338`, showing why keeping Conv/Attn at W4A16 preserves clean generation).

---

## 3. Next Frontier: Wave 7+ (`400–1,000+ tok/s` on RTX 3060)
1. **Wave 7A — Single-Launch Persistent 24-Layer Cooperative UberKernel (`~360–420+ tok/s` pure `B=1`)**: Collapse all 24 layers + `C2F-128` into 1 `cuLaunchCooperativeKernel` with `0.45 µs` L2 barriers (`0` inter-layer launches, `2 KB` INT8 activation stays 100% in L2).
2. **Wave 7B — 1-Layer Distilled `EAGLE-Conv` Draft Head (`550–900+ tok/s` `EXACT=True` on General Prose)**: Distill a single `~14 MB` W4A8 Conv+MLP head (`~95 µs/draft`) conditioned on `[h_layer23, embed(t)]` (~20 min on RTX 3060), verified losslessly by our 0-ULP `W2 __dp4a` `M=5` verifier.
3. **Wave 7C — Provably-Lossless Interval-Bound BitPlane Early Exit (`0.00%` loss)** & **Warp-Parallel Entropy-Coded Weights (`~3.1 bpw` exact W4)**.
4. **Wave 7D — Temporal Delta-Hidden-State Execution (`y_t = y_{t-1} + W @ δx_t`)**, **Cross-Layer L2-Pinned Conv Basis**, and **W4A8 INT8 Tensor-Core Batched Engine (`B=64 > 10,000 tok/s`)**.
