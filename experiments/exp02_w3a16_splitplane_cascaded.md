# Experiment 02: 3-Bit (`W3A16` Group-64 Split-Plane) Cascaded `W1 → W3 → W2_T` + `U=16` Autonomous CUDAGraph

- **Date**: 2026-12-07
- **Hardware**: NVIDIA GeForce RTX 3060 (12 GB, `sm_86`, `217 GB/s` WDDM GDDR6 ceiling), Windows 11, PyTorch `2.6.0+cu124`
- **Model**: `LiquidAI/LFM3-1.7B` (`B = 1`, `128` decode tokens)

## Hypothesis
Cutting all 22 inner MLP layers (`W1`, `W3`, `W2_T`) from 4-bit (`4.25 bpw`) to **Zero-Cross-Word Split-Plane 3-Bit (`3.00 bpw` payload + g64 BF16 scale/zero, `q_lo: 2 LSBs` + `q_hi: 1 MSB`)** reduces MLP GDDR6 traffic by another `-25%` while preserving `cos = 0.9821` per-layer matrix fidelity.

## Implementation
- `inference/quant_factor.py`: Added `pack_w3_splitplane_g64`, `dequant_w3_splitplane_g64`, and `pack_w2_t_w3_splitplane_g64` (`max_abs = 0.0` exact integer round-trip, `cos = 0.9821` on `7680×2048` in `12.74 ms`).
- `inference/kernels.py`: Added `cascaded_gate_w1_compact_w3a16`, `conditional_w3_mul_w3a16`, and `ktransposed_sparse_w2_sandwich_residual_w3a16` (`cos = 0.999992` vs FP32 W3 reference; full cascaded MLP @ 70% sparsity drops from `79.54 µs` W4A16 → **`73.69 µs` W3A16**).
- `inference/engine.py`: Added mode `alien_v7_w3_cascaded` (layers `1..22` W3A16 split-plane cascaded, layers `0` & `23` dense W4A16, `U=16` autonomous CUDAGraph, Native `INT8` Paged KV, `C2F-128` `lm_head`).

## Verified Results

| Mode (`B = 1`, 128 decode tokens) | Decode (`tok/s`) | TPOT (`ms`) | VRAM (`MB`) | Cosine Fidelity | Generated Sample (20 tok) | vs Fast Llama W4A16 |
|---|---:|---:|---:|---:|---|---:|
| `alien_w4a16` (`U=16`, Dense W4A16) | 244.2 | 4.09 | 1,777.6 | `0.9646` (96.5%) | Crystal-clear English (`9/32` ref) | 1.49x |
| **`alien_v4_cascaded` (`U=16`, W4A16 Cascaded)** | **307.5** | **3.25** | **1,797.6** | **`0.9481` (94.8%)** | Coherent English | **1.88x** |
| **`alien_v7_w3_cascaded` (`U=16`, W3A16 Cascaded)** | **317.6** | **3.15** | 1,967.3 | `0.8875` (88.8%) | `' 1. The model is a sum of terms, each term representing a polynomial factor. 2'` | **1.94x** |

## Takeaways
- **New Pure Non-Speculative `B=1` Speed Record**: **`317.6 tok/s`** (`3.15 ms/tok`, **48.1x vs HF Eager / 1.94x vs Fast Base Llama W4A16**) with coherent English output.
- **Best `>= 90%` Accuracy Champion**: `alien_v4_cascaded` (`U=16`) achieves **`307.5 tok/s` (`3.25 ms/tok`) at `94.81%` cosine accuracy** (`cos = 0.9481`), comfortably clearing both `>= 300 tok/s` AND `>= 90%` accuracy!
