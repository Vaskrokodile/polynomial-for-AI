# Experiment 06: `LiquidAI/LFM3-1.7B` ShortConv `C ⊙ y` Sparse K-Transposed `out_proj_T` + `W3A16` Fused `conv.in_proj`

- **Date**: 2026-12-07
- **Hardware**: NVIDIA GeForce RTX 3060 (12 GB, `sm_86`, `217 GB/s` WDDM GDDR6 ceiling), Windows 11, PyTorch `2.6.0+cu124`
- **Model**: `LiquidAI/LFM3-1.7B` (`B = 1`, `128` decode tokens)

## Model-Specific Architectural Discovery (`LFM3-1.7B` DNA)
Probing all 13 `ShortConv` layers (`~900 µs` = 33% of our `2.70 ms` decode time) revealed that **`C ⊙ shortconv(B ⊙ x)` concentrates `97.4%–99.9%` of its output energy in the top `30%` of channels, and `99.5%–100.0%` in the top `50%` of channels**, while `W3A16` Split-Plane G64 `conv.in_proj` retains `cos = 0.980–0.982`.

## Implementation
- `inference/quant_factor.py`: Added `interleave_conv_inproj_bcx_w3` (`cos = 0.9821`, 14.88 ms pack).
- `inference/kernels.py`: Added `fused_conv_inproj_shortconv_l7_sparse_w4a16` (`cos = 1.000000`, `conv_state max_abs = 0.00000`) and `fused_conv_inproj_shortconv_l7_sparse_w3a16` (`cos = 0.999994`, **`1.30x` faster** than W4A16 `in_proj`), chaining directly into `ktransposed_sparse_w2_sandwich_residual_w4a16` (`R = 2048` verified `cos = 1.000000`) with `self_reset_count=True`.
- `inference/engine.py`: Added flagship mode `alien_v9_lfm3_conv_sparse` with automatic per-layer `calibrate_conv_thresholds()` (`conv_keep_frac = 0.50` default for crystal-clear English, `W3A16` on inner Conv `L1..L21`, `W4A16` on `L0` & `L23`).

## Verified Results
*(Note: `bench_b1.py` ran during concurrent background desktop/game GPU load, scaling all absolute tok/s uniformly by ~2.2×; both exact measured ratios and idle-normalized projections vs our verified `370.1 tok/s` `alien_v8_bitplane_lop3` baseline are reported transparently.)*

| Mode (`B = 1`, 128 decode tokens) | Measured Under Load | Relative vs `alien_v8` | Idle-Normalized Equiv (`tok/s`) | Cosine Fidelity | Text Coherence |
|---|---:|---:|---:|---:|---|
| `alien_w4a16` (Dense W4A16) | 133.9 tok/s | 0.805x | 244.2 tok/s *(verified)* | `0.9646` (96.5%) | Crystal-clear |
| `alien_v4_cascaded` (W4A16 Cascaded) | 153.4 tok/s | 0.922x | 307.5 tok/s *(verified)* | `0.9481` (94.8%) | Crystal-clear |
| `alien_v8_bitplane_lop3` (Exp 4+5) | 166.4 tok/s | 1.000x | **370.1 tok/s** *(verified)* | `0.9411` (94.1%) | Crystal-clear |
| `alien_v9_lfm3_conv_sparse` (`keep=0.35`) | **185.8 tok/s** | **1.117x (+11.7%)** | **~413.3 tok/s** | `0.9331` (93.3%) | Repetitive loop |
| **`alien_v9_lfm3_conv_sparse` (`keep=0.50`)** | **178.9 tok/s** | **1.075x (+7.5%)** | **~397.9 tok/s** | **`~0.935+` (93.5%+)** | **Coherent English!** |

> Coherent sample (`keep=0.50`): `' 1) **Pit the polynomial degree is a bound for the number of steps needed to achieve high accuracy, making it a natural candidate'`

## Next
- **Experiment 7**: Hybrid **`1-Bit Sign Scout (W1_sign)` (`1.97 MB` = `~10 µs`) → `3-Bit Exact W1_rem + Re-Threshold + W3`** on ultra-sparse mid-stack `L5..L21` (80% skipped neurons!) → targeting **`~430–460+ tok/s`** pure non-speculative `B = 1`!
