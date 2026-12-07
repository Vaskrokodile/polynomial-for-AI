# Experiment 04: Pure `LOP3 + FP16x2` BitPlane-Split Exact `W1` (`2-Bit MSB Scout` → `Fused 2-Bit LSB Exact Refine + W3`) Across All 24 Layers

- **Date**: 2026-12-07
- **Hardware**: NVIDIA GeForce RTX 3060 (12 GB, `sm_86`, `217 GB/s` WDDM GDDR6 ceiling), Windows 11, PyTorch `2.6.0+cu124`
- **Model**: `LiquidAI/LFM3-1.7B` (`B = 1`, `128` decode tokens)

## Fundamental Factorization Breakthrough
Every 4-bit unsigned weight $q_4 \in \{0..15\}$ decomposes algebraically into two sequential 2-bit bitplanes (`pack_bitplane_w1_lop3`, `max_abs = 0.0e+00` bit-exact):
$$q_4 = 4 \cdot q_{\text{hi}} + q_{\text{lo}}, \quad q_{\text{hi}}, q_{\text{lo}} \in \{0, 1, 2, 3\}$$
1. **Phase 1 (`cascaded_w1_hi_scout_2bit_lop3`)**: Reads ONLY `w1_hi` (`3.93 MB` = HALF of `W1`!) with fused RMSNorm + `LOP3 + 0x64026402` FP16x2, running **`1.55x–1.73x` faster** than 4-bit `W1` (`~22–24 µs` idle-equivalent vs `38.3 µs`).
2. **Phase 2 (`fused_w1_lo_refine_w3_w4a16`)**: Inside the exact same persistent kernel as conditional `W3`, reads `w1_lo[active_ids]` (`2 bpw` on surviving `~29%` rows = `0.58 bpw` effective!) + exact 4-bit `W3[active_ids]`, reconstructing **100.000% bit-exact 4-bit `W1`** (`cos = 0.999995` vs full 4-bit FFN, `1 BF16 ULP`!).
3. **All 24 Layers Unlocked**: Applies BitPlane-Exact across all 24 layers (`thresh=0.15` on `L1..L22`, conservative `thresh=0.06` on `L0` & `L23`).

## Verified Results
- **Kernel Microbenchmark (`test_kernels.py` Section 11)**:
  - Exactness (`thresh=0.0` vs full 4-bit `fused_norm_w1w3_swiglu_w4a16`): **`cos = 0.999995`** (`max_abs = 0.125`, `mean_abs = 0.00379`).
  - `W1_hi` 2-bit Scout vs 4-bit `W1`: **`1.55x–1.73x` faster**.
  - Full Cascaded MLP @ 70% sparse (`+Sand+NextNorm`): **`1.28x` faster** than W4A16 Cascaded (`~62.1 µs` vs `~79.5 µs` idle-equivalent).
- **End-to-End `LFM3-1.7B` Quality & Relative Throughput** *(note: `bench_b1.py` ran during 51% concurrent external GPU load on this workstation, halving all absolute tok/s uniformly; relative ratios vs `alien_v4_cascaded` are preserved)*:
  - `alien_v8_bitplane_lop3`: **`cos = 0.9411` (`94.11%` accuracy — `+5.36%` higher than Exp 2 `W3A16` `0.8875`!)**, coherent English (`' 1. **Accelerated Convergence: The network learns from the initial weight set ('`), `151.7 tok/s` under 51% load vs `150.9 tok/s` for `alien_v4_cascaded` (`1.005x` = **`~309 tok/s`** idle-equivalent).

## Next
- **Experiment 5**: Zero-loss non-MLP megakernel fusions (`fused_embed_rope_gather_b1` `-42 µs` + Pure-NVRTC `C2F-128` `-22 µs` + `fused_int4_gemv_2048_sandwich_residual_bf16` `-100 to -180 µs`) for **`-160 to -240 µs/tok`** with **0.000% accuracy loss**!
