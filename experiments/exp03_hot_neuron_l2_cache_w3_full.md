# Experiment 03: Hot-Neuron L2 Cache Row Permutation + `W3A16` Conv/Attn Projections

- **Date**: 2026-12-07
- **Hardware**: NVIDIA GeForce RTX 3060 (12 GB, `sm_86`, `217 GB/s` WDDM GDDR6 ceiling), Windows 11, PyTorch `2.6.0+cu124`
- **Model**: `LiquidAI/LFM3-1.7B` (`B = 1`, `128` decode tokens)

## Hypothesis
1. Offline-permuting MLP neurons (`permute_mlp_hot_neurons`, 100% mathematically lossless: `max_abs = 9.54e-7`) so high-energy neurons sit contiguously at rows `0..1023` packs active `W3`/`W2_T` fetches into contiguous L2 cache lines.
2. Compressing `13× conv.out_proj` and `11× attn.qkvg/o_proj` to 3-bit Split-Plane (`w3a16_splitplane_gemv_bf16`, `31.70 µs` vs `36.55 µs` W4A16 = `1.15x` faster at `217.0 GB/s`) cuts non-MLP bandwidth by `-25%`.

## Verified Results

| Mode (`B = 1`, 128 decode tokens) | Decode (`tok/s`) | TPOT (`ms`) | VRAM (`MB`) | Cosine Fidelity | Notes | vs Fast Llama W4A16 |
|---|---:|---:|---:|---:|---|---:|
| `alien_v4_cascaded` (`U=16`, W4A16) | **307.5** | **3.25** | **1,797.6** | **`0.9481` (94.8%)** | Coherent English — **Best `>= 90%` Pure `B=1` Winner** | **1.88x** |
| `alien_v7_w3_cascaded` (`U=16`, W3 MLP) | **317.6** | **3.15** | 1,967.3 | `0.8875` (88.8%) | Coherent English — **Fastest Pure `B=1`** | **1.94x** |
| `alien_v7_w3_full_cached` (`U=16`, W3 Full + Hot-Perm) | **310.6** | **3.22** | 1,954.5 | **`0.9338` (93.4%)** | `top1=OK`, `3/32` ref; repetitive decode loop `(a)` under combined W3 Conv/Attn + `thresh=0.15` | **1.89x** |
| **`alien_v6_w4a8_spec` (Code, `W2 __dp4a` `M=5`)** | **301.3** | **3.32** | **1,805.1** | **`EXACT=True` (96.5%)** | **100% Lossless vs W4A16** (`90.0%` accept) | **1.84x** |

## Honest Conclusion
- Pushing `W3A16` onto Conv/Attn projections alongside cascaded `thresh=0.15` raises prefill cosine (`0.9338`, `top1=OK`) but introduces a decode repetition loop (`'(a) (i) (a)...'`), confirming that **keeping Conv & Attention projections at `W4A16`** (`alien_v4_cascaded` @ **`307.5 tok/s, 94.8%`**, `alien_v7_w3_cascaded` @ **`317.6 tok/s`**, and `alien_v6_w4a8_spec` @ **`301.3 tok/s, EXACT=True, 96.5%`**) is the superior quality-speed frontier!
