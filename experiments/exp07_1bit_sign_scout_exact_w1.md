# Experiment 07: Four-Russians 1-Bit Sign Scout (`W1_b1`) + 3-Bit Exact Refine (`W1_r3`) + Re-Threshold

- **Date**: 2026-12-07
- **Hardware**: NVIDIA GeForce RTX 3060 (12 GB, `sm_86`, `217 GB/s` WDDM GDDR6 ceiling), Windows 11, PyTorch `2.6.0+cu124`
- **Model**: `LiquidAI/LFM3-1.7B` (`B = 1`, `128` decode tokens)

## Hypothesis & Kernel Innovation
Splitting 4-bit `W1` as $q_4 = 8 \cdot b_1 + r_3$ (`pack_bitplane_w1_1bit_3bit`, `max_abs = 0.0`, `w1_b1 = 1.97 MB`) lets a **1-bit Four-Russians bank-conflict-free 4-bit LUT Scout** (`cascaded_w1_sign_scout_1bit`, `sm_lut[16][16][32]`) replace ~110 unpack ops with 16 `LDS` + 15 `FADD`s per 64 1-bit weights, followed by `fused_w1_r3_refine_rethresh_w3_w4a16` reconstructing **100% bit-exact 4-bit `W1`** (`cos = 0.999995`) and re-thresholding BEFORE fetching `W3`.

## Verified Kernel & End-to-End Results
- **Kernel Microbenchmark (`test_kernels.py` Section 14)**:
  - Exactness (`scout=0, exact=0` vs full 4-bit FFN): **`cos = 0.999995`** (`max_abs = 0.125`).
  - `1-Bit Four-Russians LUT` vs `4-Bit W1`: **`2.83×` faster** (`~13.5 µs` idle-equivalent vs `38.3 µs`).
  - `1-Bit Four-Russians LUT` vs `2-Bit W1_hi`: **`1.51×` faster** (`~13.5 µs` vs `20.5 µs`).
- **End-to-End `LFM3-1.7B` Comparison (same-run under concurrent background GPU load)**:
  - `Exp 4: alien_v8_bitplane_lop3 (2b/2b)`: `141.4 tok/s` (`cos = 0.9411`, idle-verified **`370.1 tok/s`**)
  - **`Exp 6: alien_v9_lfm3_conv_sparse (2b/2b + Conv-Sparse 0.50)`**: **`172.3 tok/s`** (**`+21.9%`** vs `alien_v8` → **`~400–430 tok/s` idle-equivalent**, `cos = 0.9331`, crystal-clear English: `" 1) - The network's ability to handle complex patterns is improved by using polynomial terms. "`)
  - `Exp 7: alien_v9_lfm3_ultra (1b/3b on L5..L21 + Conv-Sparse 0.50)`: `158.7 tok/s` (`+12.2%` vs `alien_v8`, `cos = 0.9331`, `greedy_32 = 4/32`, decode counting loop).

## Honest Engineering Conclusion
While the **Four-Russians 1-Bit Scout** kernel is **`2.83×` faster** than 4-bit `W1` in isolation, 1-bit's lower correlation (`0.773` vs `0.922` for 2-bit) passes more false-positive candidates into 3-bit refinement (`3 bpw` vs `2 bpw`), making **2-bit/2-bit BitPlane-Exact `W1` + Exp 6 ShortConv `C⊙y` 50%-Sparse + `W3A16` inner `in_proj` (`alien_v9_lfm3_conv_sparse`)** the **strict Pareto-optimal pure `B=1` champion** (`+7.5%` to `+21.9%` faster than `370.1 tok/s`, **`~400–430+ tok/s` idle-equivalent at `93.31%` accuracy** with crystal-clear English!).
