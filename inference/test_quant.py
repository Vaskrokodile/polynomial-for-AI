"""Verification & benchmark suite for E:\\polynomial-for-AI\\inference\\quant_factor.py."""

from __future__ import annotations

import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import LlamaConfig, LlamaForCausalLM

import quant_factor
from quant_factor import (
    BaseDrafter,
    EarlyExitDrafter,
    HadamardW4A16Linear,
    NgramDraftHybrid,
    POLY_SIGMOID_COEFFS,
    POLY_SILU_COEFFS,
    SpeculativeDecoder,
    build_coarse_to_fine_lm_head,
    calibrate_per_layer_gate_thresholds,
    dequant_bitplane_w1_1bit_3bit,
    dequant_bitplane_w1_lop3,
    dequant_e8p_2bit,
    dequant_int4_group128,
    dequant_w3_splitplane_g64,
    estimate_gate_threshold,
    fwht_block_128,
    get_e8p_codebook_256,
    get_hadamard_matrix,
    interleave_conv_inproj_bcx,
    interleave_conv_inproj_bcx_w3,
    pack_bitplane_w1_1bit_3bit,
    pack_bitplane_w1_int4,
    pack_bitplane_w1_lop3,
    pack_fused_qkv_int4,
    pack_int4_group128,
    pack_w2_t_w3_splitplane_g64,
    pack_w2_transposed_int4,
    pack_w3_splitplane_g64,
    permute_mlp_hot_neurons,
    poly_sigmoid,
    poly_silu,
    quantize_e8p_2bit,
    select_layer_skip_draft_layers,
)


def test_w4a16_packing_and_speed(device: torch.device) -> None:
    print("\n=== 1. W4A16 Group-128 Bit-Layout, Round-Trip & Speed ===")
    torch.manual_seed(0)

    # 1a. Exact bit-layout test (including q_7 >= 8 setting sign bit 31 in int32)
    N, K = 256, 256
    q_exact = torch.randint(0, 16, (N, K // 128, 128), device=device, dtype=torch.int32)
    # Ensure each group spans full [0, 15] so asymmetric min/max recovers exact grid
    q_exact[..., 0] = 0
    q_exact[..., 1] = 15
    q_exact = q_exact.reshape(N, K)
    scales = torch.full((N, K // 128), 0.125, device=device, dtype=torch.bfloat16)
    zeros = torch.full((N, K // 128), 7.5, device=device, dtype=torch.bfloat16)
    w_exact = (q_exact.float().reshape(N, K // 128, 128) - zeros.float().unsqueeze(-1)) * scales.float().unsqueeze(-1)
    w_exact = w_exact.reshape(N, K)

    qw, sc, zr = pack_int4_group128(w_exact)
    assert qw.dtype == torch.int32 and qw.shape == (N, K // 8)
    assert sc.dtype == torch.bfloat16 and sc.shape == (N, K // 128)
    assert zr.dtype == torch.bfloat16 and zr.shape == (N, K // 128)

    # Verify manual bit-unpack matches kernel-smith layout: packed |= (q_j << (4 * j))
    w_deq = dequant_int4_group128(qw, sc, zr, out_dtype=torch.float32)
    max_exact_err = (w_deq - w_exact).abs().max().item()
    print(f"  Exact-grid round-trip max err: {max_exact_err:.3e}")
    assert max_exact_err == 0.0, f"Exact grid round-trip error nonzero: {max_exact_err}"

    # Verify raw bit packing/unpacking identity for every nibble 0..7 including bit 31
    q8 = q_exact.reshape(N, K // 8, 8)
    packed_ref = torch.zeros((N, K // 8), dtype=torch.int32, device=device)
    for j in range(8):
        packed_ref |= q8[..., j] << (4 * j)
    w_from_ref = dequant_int4_group128(packed_ref, scales, zeros, out_dtype=torch.float32)
    bit_err = (w_from_ref - w_exact).abs().max().item()
    print(f"  Bit-exact nibble unpack err (all 8 nibbles incl. bit 31): {bit_err:.3e}")
    assert bit_err == 0.0, f"Bit layout mismatch: {bit_err}"

    # 1b. Round-trip error & speed on LFM3 MLP matrix (7680 x 2048)
    W_mlp = (torch.randn(7680, 2048, device=device, dtype=torch.bfloat16) * 0.02).contiguous()

    # Warmup
    _ = pack_int4_group128(W_mlp)
    torch.cuda.synchronize()

    iters = 10
    t0 = time.perf_counter()
    for _ in range(iters):
        qw, sc, zr = pack_int4_group128(W_mlp)
    torch.cuda.synchronize()
    pack_s = (time.perf_counter() - t0) / iters

    W_rec = dequant_int4_group128(qw, sc, zr, out_dtype=torch.float32)
    rel_err = (W_rec - W_mlp.float()).norm().item() / W_mlp.float().norm().item()
    mse = F.mse_loss(W_rec, W_mlp.float()).item()
    print(
        f"  7680x2048 MLP pack time: {pack_s * 1000:.2f} ms (< 100 ms target) | "
        f"MSE={mse:.3e} | RelFrob={rel_err:.4f}"
    )
    assert pack_s < 0.1, f"Packing too slow: {pack_s:.4f}s >= 0.1s"

    # Estimate full 1.7B LFM3 quantization time (~1.44B linear params = ~91.5x of 7680x2048)
    est_1_7b_s = pack_s * (1.44e9 / (7680 * 2048))
    print(f"  Estimated full LFM3-1.7B W4A16 pack time: {est_1_7b_s:.3f} s (< 3.0 s target)")
    assert est_1_7b_s < 3.0, f"Full model quantization estimate too slow: {est_1_7b_s:.3f}s"
    print("  [PASS] W4A16 Group-128 packing & speed verified.")


def test_hadamard_and_svdquant(device: torch.device) -> None:
    print("\n=== 2. Fast Block-128 Hadamard & SVDQuant Outlier Compression ===")
    torch.manual_seed(123)

    # 2a. Exact orthogonality & linear invariance
    H = get_hadamard_matrix(128, device=device, dtype=torch.float32)
    ortho_err = (H @ H.T - torch.eye(128, device=device)).abs().max().item()
    assert ortho_err < 1e-6, f"H_128 not orthogonal: {ortho_err}"

    x = torch.randn(16, 2048, device=device, dtype=torch.float32)
    W = torch.randn(512, 2048, device=device, dtype=torch.float32)
    y_ref = x @ W.T
    y_had = fwht_block_128(x) @ fwht_block_128(W).T
    inv_err = (y_had - y_ref).abs().max().item()
    print(f"  H_128 ortho_err={ortho_err:.2e} | linear invariance max_err={inv_err:.2e}")
    assert inv_err < 1e-3, f"Hadamard invariance error too large: {inv_err}"

    # 2b. Heavy-tailed outlier matrix (realistic LLM o_proj / w2: sparse spikes + low-rank outlier channels)
    N, K = 2048, 2048
    W_base = torch.randn(N, K, device=device, dtype=torch.float32) * 0.02
    # Inject heavy-tailed structured + sparse channel outliers
    u_out = torch.randn(N, 8, device=device) * 0.35
    v_out = torch.randn(8, K, device=device) * 0.35
    W_heavy = W_base + u_out @ v_out
    # Also inject sparse extreme weight spikes (like real LLM outlier channels)
    spike_cols = torch.tensor([3, 19, 131, 517, 1029, 1543], device=device)
    W_heavy[:, spike_cols] += torch.randn(N, len(spike_cols), device=device) * 0.8

    lin = nn.Linear(K, N, bias=False, device=device, dtype=torch.bfloat16)
    lin.weight.data.copy_(W_heavy.to(torch.bfloat16))
    W_gt = lin.weight.data.float()

    # Baseline: Plain W4A16 (no Hadamard, no SVD)
    mod_plain = HadamardW4A16Linear.from_linear(lin, use_hadamard=False, svd_rank=0)
    mse_plain = F.mse_loss(mod_plain.reconstruct_weight(), W_gt).item()

    # Hadamard-only W4A16
    mod_had = HadamardW4A16Linear.from_linear(lin, use_hadamard=True, svd_rank=0)
    mse_had = F.mse_loss(mod_had.reconstruct_weight(), W_gt).item()

    # Hadamard + SVDQuant (r=16)
    t0 = time.perf_counter()
    mod_svd16 = HadamardW4A16Linear.from_linear(lin, use_hadamard=True, svd_rank=16, n_refine=2)
    torch.cuda.synchronize()
    svd16_ms = (time.perf_counter() - t0) * 1000.0
    mse_svd16 = F.mse_loss(mod_svd16.reconstruct_weight(), W_gt).item()

    # Hadamard + SVDQuant (r=32)
    mod_svd32 = HadamardW4A16Linear.from_linear(lin, use_hadamard=True, svd_rank=32, n_refine=2)
    mse_svd32 = F.mse_loss(mod_svd32.reconstruct_weight(), W_gt).item()

    red_had = (1.0 - mse_had / mse_plain) * 100.0
    red_svd16 = (1.0 - mse_svd16 / mse_plain) * 100.0
    red_svd32 = (1.0 - mse_svd32 / mse_plain) * 100.0

    # Also check forward-pass activation MSE
    x_bf16 = torch.randn(32, K, device=device, dtype=torch.bfloat16)
    with torch.inference_mode():
        y_true = lin(x_bf16).float()
        y_plain = mod_plain(x_bf16).float()
        y_svd16 = mod_svd16(x_bf16).float()
    out_mse_plain = F.mse_loss(y_plain, y_true).item()
    out_mse_svd16 = F.mse_loss(y_svd16, y_true).item()
    out_red = (1.0 - out_mse_svd16 / out_mse_plain) * 100.0

    print(f"  Plain W4A16 MSE:            {mse_plain:.4e}")
    print(f"  Hadamard W4A16 MSE:         {mse_had:.4e} ({red_had:+.1f}% MSE reduction)")
    print(f"  Hadamard+SVD16 W4A16 MSE:   {mse_svd16:.4e} ({red_svd16:+.1f}% MSE reduction, quant time={svd16_ms:.1f} ms)")
    print(f"  Hadamard+SVD32 W4A16 MSE:   {mse_svd32:.4e} ({red_svd32:+.1f}% MSE reduction)")
    print(f"  Forward Output MSE:         plain={out_mse_plain:.4e} -> Had+SVD16={out_mse_svd16:.4e} ({out_red:+.1f}%)")

    assert red_svd16 > 30.0, f"Expected >30% MSE reduction with Hadamard+SVD16, got {red_svd16:.1f}%"
    assert out_red > 30.0, f"Expected >30% output MSE reduction, got {out_red:.1f}%"

    # Verify custom fused matmul_fn hook compatibility
    def dummy_fused_matmul(x_in, qw, sc, zr):
        w = dequant_int4_group128(qw, sc, zr, out_dtype=x_in.dtype)
        return F.linear(x_in, w)

    mod_hook = HadamardW4A16Linear.from_linear(lin, use_hadamard=True, svd_rank=16, matmul_fn=dummy_fused_matmul)
    with torch.inference_mode():
        diff_hook = (mod_hook(x_bf16) - mod_svd16(x_bf16)).abs().max().item()
    assert diff_hook == 0.0, f"Custom matmul_fn hook mismatch: {diff_hook}"
    print("  [PASS] Hadamard + SVDQuant verified.")


def test_minimax_poly_activations(device: torch.device) -> None:
    print("\n=== 3. Minimax Polynomial Sigmoid & SiLU Accuracy ===")
    assert "inner_odd_deg5" in POLY_SIGMOID_COEFFS and "inner_odd_deg5" in POLY_SILU_COEFFS

    xs_6 = torch.linspace(-6.0, 6.0, 120001, device=device, dtype=torch.float32)
    xs_wide = torch.linspace(-25.0, 25.0, 200001, device=device, dtype=torch.float32)

    err_sig_6 = (poly_sigmoid(xs_6) - torch.sigmoid(xs_6)).abs().max().item()
    err_silu_6 = (poly_silu(xs_6) - F.silu(xs_6)).abs().max().item()
    err_sig_wide = (poly_sigmoid(xs_wide) - torch.sigmoid(xs_wide)).abs().max().item()
    err_silu_wide = (poly_silu(xs_wide) - F.silu(xs_wide)).abs().max().item()

    # Exact symmetry at 0
    zero_val = poly_sigmoid(torch.zeros(1, device=device)).item()
    assert abs(zero_val - 0.5) < 1e-7, f"poly_sigmoid(0) != 0.5: {zero_val}"

    # BF16 check (at x=6.0, 1 BF16 ULP = 4 * 2^-7 = 0.03125)
    xs_bf16 = xs_6.to(torch.bfloat16)
    err_silu_bf16 = (poly_silu(xs_bf16).float() - F.silu(xs_bf16).float()).abs().max().item()

    print(f"  [-6, 6]   max_err_sigmoid = {err_sig_6:.4e} | max_err_silu = {err_silu_6:.4e}")
    print(f"  [-25, 25] max_err_sigmoid = {err_sig_wide:.4e} | max_err_silu = {err_silu_wide:.4e}")
    print(f"  BF16      max_err_silu    = {err_silu_bf16:.4e} (<= 1 BF16 ULP = 3.1250e-02)")

    assert err_sig_6 < 2e-3 and err_sig_wide < 2e-3, f"Sigmoid error too high: {err_sig_wide}"
    assert err_silu_6 < 2e-3 and err_silu_wide < 2e-3, f"SiLU error too high: {err_silu_wide}"
    assert err_silu_bf16 <= 0.03125 + 1e-6, f"BF16 SiLU error exceeds 1 ULP: {err_silu_bf16}"
    print("  [PASS] Minimax polynomial Sigmoid & SiLU verified (< 2e-3 FP32, <= 1 ULP BF16).")


class _AdversarialRandomDrafter(BaseDrafter):
    """Worst-case drafter proposing random tokens to stress-test KV rollback."""

    def __init__(self, vocab_size: int) -> None:
        self.vocab_size = vocab_size

    def draft(self, prefix_ids: torch.Tensor, num_tokens: int, temperature: float = 0.0):
        ids = torch.randint(0, self.vocab_size, (1, num_tokens), device=prefix_ids.device)
        return ids, None


def test_speculative_decoder(device: torch.device) -> None:
    print("\n=== 4. Lossless Self-Speculative Draft-Verify Engine ===")
    torch.manual_seed(7)

    # Small LlamaForCausalLM on GPU with HF DynamicCache
    cfg = LlamaConfig(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        max_position_embeddings=256,
        tie_word_embeddings=True,
    )
    model = LlamaForCausalLM(cfg).to(device=device, dtype=torch.float32).eval()

    prompt = torch.tensor([[5, 12, 33, 44, 12, 33, 44, 7, 9, 12, 33]], device=device, dtype=torch.long)
    max_new = 24

    # Ground-truth standard autoregressive greedy decode
    with torch.inference_mode():
        ref = prompt.clone()
        out = model(ref, use_cache=True)
        pkv = out.past_key_values
        next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        ref = torch.cat([ref, next_tok], dim=1)
        for _ in range(max_new - 1):
            out = model(next_tok, past_key_values=pkv, use_cache=True)
            pkv = out.past_key_values
            next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            ref = torch.cat([ref, next_tok], dim=1)

    # (a) EarlyExitDrafter (first 2 layers out of 6, K=4)
    ee_drafter = EarlyExitDrafter(model, num_draft_layers=2)
    dec_ee = SpeculativeDecoder(model, ee_drafter, num_speculative_tokens=4, use_cache=True)
    out_ee, stats_ee = dec_ee.generate(prompt, max_new_tokens=max_new, temperature=0.0, return_stats=True)
    assert torch.equal(out_ee, ref), f"EarlyExit greedy mismatch!\nref={ref}\ngot={out_ee}"
    print(
        f"  EarlyExitDrafter (2/6 layers, K=4): 100% BIT-IDENTICAL | "
        f"accept={stats_ee.acceptance_rate*100:.1f}% | tok/step={stats_ee.tokens_per_verify_step:.2f}"
    )

    # (b) NgramDraftHybrid (N-gram + EarlyExit fallback, K=4)
    ng_drafter = NgramDraftHybrid(max_ngram=4, min_ngram=1, fallback_drafter=ee_drafter, vocab_size=256)
    dec_ng = SpeculativeDecoder(model, ng_drafter, num_speculative_tokens=4, use_cache=True)
    out_ng, stats_ng = dec_ng.generate(prompt, max_new_tokens=max_new, temperature=0.0, return_stats=True)
    assert torch.equal(out_ng, ref), f"NgramHybrid greedy mismatch!\nref={ref}\ngot={out_ng}"
    print(
        f"  NgramDraftHybrid (N-gram+EE, K=4):  100% BIT-IDENTICAL | "
        f"accept={stats_ng.acceptance_rate*100:.1f}% | tok/step={stats_ng.tokens_per_verify_step:.2f}"
    )

    # (c) Adversarial random drafter (stress-tests KV cache rollback on near-100% rejections)
    adv_drafter = _AdversarialRandomDrafter(vocab_size=256)
    dec_adv = SpeculativeDecoder(model, adv_drafter, num_speculative_tokens=4, use_cache=True)
    out_adv, stats_adv = dec_adv.generate(prompt, max_new_tokens=max_new, temperature=0.0, return_stats=True)
    assert torch.equal(out_adv, ref), f"Adversarial drafter greedy mismatch!\nref={ref}\ngot={out_adv}"
    print(
        f"  Adversarial Random Drafter (K=4):   100% BIT-IDENTICAL | "
        f"accept={stats_adv.acceptance_rate*100:.1f}% | tok/step={stats_adv.tokens_per_verify_step:.2f}"
    )

    # (d) Verify Leviathan/Chen rejection sampling preserves exact target distribution
    class _FixedDistModel(nn.Module):
        def __init__(self, target_logits: torch.Tensor) -> None:
            super().__init__()
            self.register_buffer("logits", target_logits)

        def forward(self, input_ids: torch.Tensor, **kwargs):
            B, T = input_ids.shape
            return self.logits.view(1, 1, -1).expand(B, T, -1)

    class _BiasedDrafter(BaseDrafter):
        def __init__(self, draft_logits: torch.Tensor) -> None:
            self.probs = F.softmax(draft_logits, dim=-1)

        def draft(self, prefix_ids: torch.Tensor, num_tokens: int, temperature: float = 1.0):
            toks = torch.multinomial(self.probs, num_samples=num_tokens, replacement=True).unsqueeze(0)
            probs = self.probs.unsqueeze(0).expand(num_tokens, -1)
            return toks, probs

    torch.manual_seed(99)
    p_logits = torch.tensor([2.0, 1.0, 0.5, 0.0, -0.5, -1.0, -1.5, -2.0], device=device)
    q_logits = torch.tensor([0.2, 0.2, 1.8, 1.5, 0.0, 0.0, -1.0, -1.0], device=device)
    p_true = F.softmax(p_logits, dim=-1)
    synth_target = _FixedDistModel(p_logits)
    synth_drafter = _BiasedDrafter(q_logits)
    dec_samp = SpeculativeDecoder(synth_target, synth_drafter, num_speculative_tokens=4, use_cache=False)

    seed_prompt = torch.tensor([[0]], device=device, dtype=torch.long)
    samples = dec_samp.generate(seed_prompt, max_new_tokens=4000, temperature=1.0)[0, 1:]
    counts = torch.bincount(samples, minlength=8).float()
    emp_p = counts / counts.sum()
    tv_dist = 0.5 * (emp_p - p_true).abs().sum().item()
    print(f"  Rejection sampling (N=4000, T=1.0): Total Variation dist vs exact p = {tv_dist:.4f} (< 0.03)")
    assert tv_dist < 0.03, f"Rejection sampling distribution drift too large: {tv_dist}"
    print("  [PASS] Lossless SpeculativeDecoder verified (greedy + rejection sampling).")


def test_coarse_to_fine_lm_head(device: torch.device) -> None:
    print("\n=== 5. Wave 3/4: Coarse-to-Fine LM Head (128000 x 2048, rank-128 + stride-256 perm) ===")
    torch.manual_seed(2026)

    V, K, R = 128000, 2048, 128
    # Build realistic LLM unembedding matrix: strong semantic subspace + isotropic tail
    U_sem = torch.randn(V, R, device=device, dtype=torch.bfloat16) * 0.08
    V_sem = torch.randn(K, R, device=device, dtype=torch.bfloat16) * 0.08
    s_decay = torch.linspace(2.5, 0.6, R, device=device, dtype=torch.bfloat16)
    W_lm = (U_sem * s_decay) @ V_sem.T + torch.randn(V, K, device=device, dtype=torch.bfloat16) * 0.015

    # Default coarse_rank=128
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    c2f = build_coarse_to_fine_lm_head(W_lm)
    torch.cuda.synchronize()
    build_ms = (time.perf_counter() - t0) * 1000.0

    # Verify exact contract shapes & dtypes
    assert c2f["V_proj"].shape == (K, R) and c2f["V_proj"].dtype == torch.bfloat16
    assert c2f["U_qweight"].shape == (V, R // 8) and c2f["U_qweight"].dtype == torch.int32
    assert c2f["U_scales"].shape == (V, 1) and c2f["U_scales"].dtype == torch.bfloat16
    assert c2f["U_zeros"].shape == (V, 1) and c2f["U_zeros"].dtype == torch.bfloat16
    assert c2f["perm_ids"].shape == (V,) and c2f["perm_ids"].dtype == torch.int32
    assert c2f["full_qweight"].shape == (V, K // 8) and c2f["full_qweight"].dtype == torch.int32
    assert c2f["full_scales"].shape == (V, K // 128) and c2f["full_scales"].dtype == torch.bfloat16
    assert c2f["full_zeros"].shape == (V, K // 128) and c2f["full_zeros"].dtype == torch.bfloat16

    # Verify stride-256 permutation: block b (0..255) holds all tokens v % 256 == b
    perm_ids = c2f["perm_ids"]
    assert torch.unique(perm_ids).numel() == V, "perm_ids must be a bijection!"
    perm_blocks = perm_ids.reshape(256, V // 256)
    expected_mod = torch.arange(256, device=device, dtype=torch.int32).unsqueeze(1)
    assert ((perm_blocks % 256) == expected_mod).all(), "Stride-256 block invariant violated!"

    # Also verify explicit coarse_rank=64 remains supported
    c2f_64 = build_coarse_to_fine_lm_head(W_lm[:4096], coarse_rank=64)
    assert c2f_64["V_proj"].shape == (K, 64) and c2f_64["U_qweight"].shape == (4096, 8)
    assert c2f_64["perm_ids"].shape == (4096,)

    U_deq_perm = dequant_int4_group128(
        c2f["U_qweight"], c2f["U_scales"], c2f["U_zeros"], group_size=R, out_dtype=torch.bfloat16
    )

    def _stage1_block256_top2_recall(h_batch: torch.Tensor) -> tuple[float, float]:
        full_logits = h_batch @ W_lm.T  # (Q, V)
        exact_top1 = full_logits.argmax(dim=-1)  # (Q,)
        h_coarse = h_batch @ c2f["V_proj"]  # (Q, 128)
        coarse_perm_logits = h_coarse @ U_deq_perm.T  # (Q, V) in stride-256 permuted order
        # Exact CUDA Stage-1 kernel logic: 256 blocks of 500 -> Top-2 per block = 512 candidates
        blk_logits = coarse_perm_logits.reshape(h_batch.shape[0], 256, V // 256)
        local_top2 = blk_logits.topk(2, dim=-1).indices  # (Q, 256, 2)
        blk_offsets = (torch.arange(256, device=device) * (V // 256)).view(1, 256, 1)
        perm_cand_idx = (local_top2 + blk_offsets).reshape(h_batch.shape[0], 512)
        orig_cand_idx = perm_ids[perm_cand_idx].long()  # (Q, 512) original token IDs
        top1_recall = (orig_cand_idx == exact_top1.unsqueeze(-1)).any(dim=-1).float().mean().item() * 100.0
        # Check Top-5 recall too
        exact_top5 = full_logits.topk(5, dim=-1).indices  # (Q, 5)
        top5_in_512 = (
            (orig_cand_idx.unsqueeze(1) == exact_top5.unsqueeze(2)).any(dim=-1).float().mean().item() * 100.0
        )
        return top1_recall, top5_in_512

    # 5a. General semantic queries (256 queries)
    n_queries = 256
    z = torch.randn(n_queries, R, device=device, dtype=torch.bfloat16)
    h_gen = z @ V_sem.T + torch.randn(n_queries, K, device=device, dtype=torch.bfloat16) * 0.05
    rec1_gen, rec5_gen = _stage1_block256_top2_recall(h_gen)

    # 5b. Adversarial hot-BPE clustering test: ALL Top-5 true tokens clustered inside [0..255]!
    # Construct 256 queries each targeting 5 random distinct hot BPE tokens in [0..255]
    h_hot_list = []
    for q_i in range(n_queries):
        hot5 = torch.randperm(256, device=device)[:5]
        weights = torch.tensor([1.0, 0.92, 0.85, 0.78, 0.72], device=device, dtype=torch.bfloat16)
        h_q = (weights.unsqueeze(1) * W_lm[hot5]).sum(dim=0)
        h_hot_list.append(h_q)
    h_hot = torch.stack(h_hot_list, dim=0)  # (256, K)
    # Verify true top-5 really are clustered in [0..255]
    hot_top5 = (h_hot @ W_lm.T).topk(5, dim=-1).indices
    pct_in_256 = (hot_top5 < 256).float().mean().item() * 100.0
    rec1_hot, rec5_hot = _stage1_block256_top2_recall(h_hot)

    print(
        f"  128000x2048 rank-128 build time: {build_ms:.1f} ms\n"
        f"  General queries  (256-blk Top-2 = 512): Top-1 recall={rec1_gen:.2f}% | Top-5 recall={rec5_gen:.2f}%\n"
        f"  Clustered [0..255] BPE ({pct_in_256:.1f}% in [0..255]): Top-1 recall={rec1_hot:.2f}% | Top-5 recall={rec5_hot:.2f}%"
    )
    assert rec1_gen >= 99.5, f"General Stage-1 Top-1 recall too low: {rec1_gen:.2f}%"
    assert rec1_hot >= 99.5, f"Clustered [0..255] Stage-1 Top-1 recall too low: {rec1_hot:.2f}%"
    print("  [PASS] Coarse-to-Fine LM Head (rank-128 + stride-256 perm) verified (>= 99.5% recall).")


def test_interleave_conv_inproj_bcx(device: torch.device) -> None:
    print("\n=== 6. Wave 3: Interleaved Conv in_proj [B; C; x] -> (B_d, C_d, x_d) ===")
    torch.manual_seed(17)
    D, K = 2048, 2048
    W_B = torch.randn(D, K, device=device, dtype=torch.bfloat16) * 0.02
    W_C = torch.randn(D, K, device=device, dtype=torch.bfloat16) * 0.02
    W_x = torch.randn(D, K, device=device, dtype=torch.bfloat16) * 0.02
    W_in_proj = torch.cat([W_B, W_C, W_x], dim=0).contiguous()  # (6144, 2048)

    qw, sc, zr = interleave_conv_inproj_bcx(W_in_proj)
    assert qw.shape == (3 * D, K // 8) and qw.dtype == torch.int32
    assert sc.shape == (3 * D, K // 128) and sc.dtype == torch.bfloat16
    assert zr.shape == (3 * D, K // 128) and zr.dtype == torch.bfloat16

    W_rec = dequant_int4_group128(qw, sc, zr, out_dtype=torch.float32)
    # Compare against independently packed B, C, x rows -> must be 0.0 bit-identical!
    qw_b, sc_b, zr_b = pack_int4_group128(W_B)
    qw_c, sc_c, zr_c = pack_int4_group128(W_C)
    qw_x, sc_x, zr_x = pack_int4_group128(W_x)
    assert torch.equal(qw[0::3], qw_b), "Interleaved B rows mismatch!"
    assert torch.equal(qw[1::3], qw_c), "Interleaved C rows mismatch!"
    assert torch.equal(qw[2::3], qw_x), "Interleaved x rows mismatch!"
    assert torch.equal(sc[0::3], sc_b) and torch.equal(zr[0::3], zr_b)
    assert torch.equal(sc[1::3], sc_c) and torch.equal(zr[1::3], zr_c)
    assert torch.equal(sc[2::3], sc_x) and torch.equal(zr[2::3], zr_x)

    mse = F.mse_loss(W_rec[0::3], W_B.float()).item()
    print(f"  6144x2048 BCX interleave: 100% BIT-IDENTICAL row permutation | B-row MSE={mse:.3e}")
    print("  [PASS] Interleaved Conv in_proj BCX verified.")


def test_e8p_2bit_quantization(device: torch.device) -> None:
    print("\n=== 7. Wave 3: E8P 2-Bit Lattice Vector Quantization (256-entry LUT) ===")
    torch.manual_seed(42)

    lut = get_e8p_codebook_256(device)
    assert lut.shape == (256,) and lut.dtype == torch.int32
    assert torch.unique(lut).numel() == 256, "E8P LUT must have 256 distinct entries!"

    # Verify exact CUDA unpack contract: float(int((lut_word >> (4*j)) & 0xF) - 8)
    shifts = torch.arange(0, 32, 4, device=device, dtype=torch.int32)
    nibbles = (lut.unsqueeze(-1) >> shifts) & 0xF  # (256, 8)
    assert int(nibbles.min().item()) >= 1 and int(nibbles.max().item()) <= 15
    coords = nibbles - 8  # in [-7..7] (specifically [0..5])
    assert int(coords.min().item()) >= -7 and int(coords.max().item()) <= 7
    # Every vector in 2*E8 has even coordinate sum
    assert ((coords.sum(dim=-1) % 2) == 0).all(), "E8P codebook vectors must have even sum!"

    # Quantize full LFM3 MLP matrix (7680 x 2048) and compare vs scalar 2-bit group-64
    N, K = 7680, 2048
    W = (torch.randn(N, K, device=device, dtype=torch.bfloat16) * 0.02).contiguous()

    # Warmup
    _ = quantize_e8p_2bit(W[:256])
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    codes, scales, lut_out = quantize_e8p_2bit(W)
    torch.cuda.synchronize()
    q_ms = (time.perf_counter() - t0) * 1000.0

    assert codes.shape == (N, K // 8) and codes.dtype == torch.uint16
    assert scales.shape == (N, K // 64) and scales.dtype == torch.bfloat16
    assert torch.equal(lut_out, lut)

    W_e8p = dequant_e8p_2bit(codes, scales, lut_out, out_dtype=torch.float32)
    mse_e8p = F.mse_loss(W_e8p, W.float()).item()

    # Baseline: scalar 2-bit asymmetric group-64 quantization
    Wg = W.float().reshape(N, K // 64, 64)
    wmin, wmax = Wg.amin(dim=-1, keepdim=True), Wg.amax(dim=-1, keepdim=True)
    sc2 = ((wmax - wmin) / 3.0).clamp_min(1e-8)
    q2 = torch.round((Wg - wmin) / sc2).clamp(0.0, 3.0)
    W_sc2 = (q2 * sc2 + wmin).reshape(N, K)
    mse_sc2 = F.mse_loss(W_sc2, W.float()).item()

    red_pct = (1.0 - mse_e8p / mse_sc2) * 100.0
    print(
        f"  7680x2048 E8P quant time: {q_ms:.1f} ms | "
        f"E8P MSE={mse_e8p:.4e} vs Scalar-2bit MSE={mse_sc2:.4e} ({red_pct:+.1f}% MSE reduction)"
    )
    assert red_pct > 30.0, f"Expected E8P to beat scalar 2-bit by >30%, got {red_pct:.1f}%"
    print("  [PASS] E8P 2-bit codebook & quantization verified.")


def test_w2_transposed_and_gate_threshold(device: torch.device) -> None:
    print("\n=== 8. Wave 4: Transposed W2 Int4 Packer & Gate Threshold ===")
    torch.manual_seed(99)

    N, K_inter = 2048, 7680
    W2 = (torch.randn(N, K_inter, device=device, dtype=torch.bfloat16) * 0.02).contiguous()

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    qw_t, sc_t, zr_t = pack_w2_transposed_int4(W2)
    torch.cuda.synchronize()
    pack_ms = (time.perf_counter() - t0) * 1000.0

    assert qw_t.shape == (K_inter, N // 8) and qw_t.dtype == torch.int32
    assert sc_t.shape == (K_inter, N // 128) and sc_t.dtype == torch.bfloat16
    assert zr_t.shape == (K_inter, N // 128) and zr_t.dtype == torch.bfloat16

    W2_t_deq = dequant_int4_group128(qw_t, sc_t, zr_t, out_dtype=torch.float32)
    W2_t_ref = W2.transpose(0, 1).float()
    mse = F.mse_loss(W2_t_deq, W2_t_ref).item()
    rel_frob = (W2_t_deq - W2_t_ref).norm().item() / W2_t_ref.norm().item()

    # Verify vector-matrix equivalence: act (1, 7680) @ W2_T (7680, 2048) ~= F.linear(act, W2)
    act = F.silu(torch.randn(1, K_inter, device=device, dtype=torch.bfloat16)) * torch.randn(
        1, K_inter, device=device, dtype=torch.bfloat16
    )
    y_ref = F.linear(act.float(), W2.float())
    y_t = act.float() @ W2_t_deq
    out_rel = (y_t - y_ref).norm().item() / y_ref.norm().item()

    # Verify estimate_gate_threshold
    silu_sample = F.silu(torch.randn(32, K_inter, device=device, dtype=torch.bfloat16)) * torch.randn(
        32, K_inter, device=device, dtype=torch.bfloat16
    )
    tau = estimate_gate_threshold(silu_sample, keep_ratio=0.45)
    actual_keep = (silu_sample.abs().float() >= tau).float().mean().item()
    assert abs(actual_keep - 0.45) < 0.005, f"Expected keep_ratio ~0.45, got {actual_keep:.4f}"
    assert estimate_gate_threshold(silu_sample, keep_ratio=0.0) == float("inf")
    assert estimate_gate_threshold(silu_sample, keep_ratio=1.0) == 0.0

    print(
        f"  2048x7680 W2_T pack time: {pack_ms:.2f} ms | "
        f"W2_T MSE={mse:.3e} | RelFrob={rel_frob:.4f} | Matvec RelErr={out_rel:.4f}"
    )
    print(f"  estimate_gate_threshold(keep_ratio=0.45): tau={tau:.5f} -> actual_keep={actual_keep:.4f}")
    assert rel_frob < 0.12 and out_rel < 0.12
    print("  [PASS] Transposed W2 Int4 packer & gate threshold verified.")


def test_wave5_fused_qkv_and_layer_skip(device: torch.device) -> None:
    print("\n=== 9. Wave 5: Fused QKV Int4 Packer & Zero-KV Layer-Skip Schedule ===")
    assert "pack_fused_qkv_int4" in quant_factor.__all__
    assert "select_layer_skip_draft_layers" in quant_factor.__all__

    # 9a. Fused QKV Int4 packing (LFM3 GQA: Q=2048, K=512, V=512, in=2048)
    torch.manual_seed(55)
    K_in = 2048
    w_q = (torch.randn(2048, K_in, device=device, dtype=torch.bfloat16) * 0.02).contiguous()
    w_k = (torch.randn(512, K_in, device=device, dtype=torch.bfloat16) * 0.02).contiguous()
    w_v = (torch.randn(512, K_in, device=device, dtype=torch.bfloat16) * 0.02).contiguous()

    qw, sc, zr, q_dim, k_dim, v_dim = pack_fused_qkv_int4(w_q, w_k, w_v)
    assert (q_dim, k_dim, v_dim) == (2048, 512, 512)
    assert qw.shape == (3072, K_in // 8) and qw.dtype == torch.int32
    assert sc.shape == (3072, K_in // 128) and sc.dtype == torch.bfloat16
    assert zr.shape == (3072, K_in // 128) and zr.dtype == torch.bfloat16

    qw_q, sc_q, zr_q = pack_int4_group128(w_q)
    qw_k, sc_k, zr_k = pack_int4_group128(w_k)
    qw_v, sc_v, zr_v = pack_int4_group128(w_v)
    assert torch.equal(qw[:q_dim], qw_q)
    assert torch.equal(qw[q_dim : q_dim + k_dim], qw_k)
    assert torch.equal(qw[q_dim + k_dim :], qw_v)
    assert torch.equal(sc[:q_dim], sc_q) and torch.equal(zr[:q_dim], zr_q)
    assert torch.equal(sc[q_dim : q_dim + k_dim], sc_k) and torch.equal(zr[q_dim : q_dim + k_dim], zr_k)
    assert torch.equal(sc[q_dim + k_dim :], sc_v) and torch.equal(zr[q_dim + k_dim :], zr_v)

    # Verify single fused matmul equals 3 separate matmuls
    x = torch.randn(1, K_in, device=device, dtype=torch.bfloat16)
    w_qkv_deq = dequant_int4_group128(qw, sc, zr, out_dtype=torch.bfloat16)
    y_qkv = F.linear(x, w_qkv_deq)
    y_q_sep = F.linear(x, dequant_int4_group128(qw_q, sc_q, zr_q, out_dtype=torch.bfloat16))
    y_k_sep = F.linear(x, dequant_int4_group128(qw_k, sc_k, zr_k, out_dtype=torch.bfloat16))
    y_v_sep = F.linear(x, dequant_int4_group128(qw_v, sc_v, zr_v, out_dtype=torch.bfloat16))
    assert (y_qkv[:, :q_dim] - y_q_sep).abs().max().item() < 1e-2
    assert (y_qkv[:, q_dim : q_dim + k_dim] - y_k_sep).abs().max().item() < 1e-2
    assert (y_qkv[:, q_dim + k_dim :] - y_v_sep).abs().max().item() < 1e-2
    print("  Fused QKV (3072x2048): 100% BIT-IDENTICAL to separate Q/K/V packs.")

    # 9b. Zero-KV layer-skip draft schedule on 24-layer LFM3 hybrid layout (13 conv, 11 full_attention)
    lfm3_layer_types = [
        "conv", "conv", "full_attention", "conv", "full_attention", "conv",
        "full_attention", "conv", "full_attention", "conv", "full_attention", "conv",
        "full_attention", "conv", "full_attention", "conv", "full_attention", "conv",
        "full_attention", "conv", "full_attention", "conv", "full_attention", "conv",
    ]
    sched_8 = select_layer_skip_draft_layers(lfm3_layer_types, target_layers=8)
    sched_6 = select_layer_skip_draft_layers(lfm3_layer_types, target_layers=6)
    assert sched_8 == select_layer_skip_draft_layers(lfm3_layer_types, target_layers=8)
    assert len(sched_8) == 8 and sched_8[0] == 0 and sched_8[-1] == 23
    assert len(sched_6) == 6 and sched_6[0] == 0 and sched_6[-1] == 23
    assert sched_8 == sorted(set(sched_8)) and sched_6 == sorted(set(sched_6))
    assert all(lfm3_layer_types[i] != "full_attention" for i in sched_8)
    assert all(lfm3_layer_types[i] != "full_attention" for i in sched_6)
    print(f"  Zero-KV draft schedules: target=8 -> {sched_8} | target=6 -> {sched_6}")
    print("  [PASS] Wave 5 fused QKV packer & zero-KV layer-skip schedule verified.")


def test_wave6_bitplane_w1_and_gate_calibration(device: torch.device) -> None:
    print("\n=== 10. Wave 6: BitPlane-Sliced W1 (__dp4a) & Per-Layer Gate Calibration ===")
    assert "pack_bitplane_w1_int4" in quant_factor.__all__
    assert "calibrate_per_layer_gate_thresholds" in quant_factor.__all__

    torch.manual_seed(66)
    R, K = 7680, 2048
    W1 = (torch.randn(R, K, device=device, dtype=torch.bfloat16) * 0.02).contiguous()

    # Warmup
    _ = pack_bitplane_w1_int4(W1[:256])
    torch.cuda.synchronize()

    iters = 10
    t0 = time.perf_counter()
    for _ in range(iters):
        w1_hi, w1_lo, sc, zr = pack_bitplane_w1_int4(W1)
    torch.cuda.synchronize()
    pack_ms = ((time.perf_counter() - t0) / iters) * 1000.0

    assert w1_hi.shape == (R, K // 16) and w1_hi.dtype == torch.int32
    assert w1_lo.shape == (R, K // 16) and w1_lo.dtype == torch.int32
    assert sc.shape == (R, K // 128) and sc.dtype == torch.bfloat16
    assert zr.shape == (R, K // 128) and zr.dtype == torch.bfloat16

    # Unpack via exact 4-lane __dp4a formula: ((word >> (2*k)) & 0x03030303)
    def _unpack_dp4a_2bit(packed: torch.Tensor) -> torch.Tensor:
        out = torch.empty((R, K // 16, 4, 4), device=device, dtype=torch.int32)
        for k in range(4):
            lane_word = (packed >> (2 * k)) & 0x03030303
            for b in range(4):
                out[..., b, k] = (lane_word >> (8 * b)) & 0x3
        return out.reshape(R, K)

    q_hi = _unpack_dp4a_2bit(w1_hi)
    q_lo = _unpack_dp4a_2bit(w1_lo)
    q4_rebuilt = 4 * q_hi + q_lo

    # Compare bit-exact against pack_int4_group128(W1)
    qw4_ref, sc_ref, zr_ref = pack_int4_group128(W1)
    assert torch.equal(sc, sc_ref) and torch.equal(zr, zr_ref)
    shifts = torch.arange(0, 32, 4, device=device, dtype=torch.int32)
    q4_ref = ((qw4_ref.unsqueeze(-1) >> shifts) & 0xF).reshape(R, K)

    bit_max_abs = (q4_rebuilt - q4_ref).abs().max().item()
    assert bit_max_abs == 0, f"4*q_hi + q_lo != q4! max_abs={bit_max_abs}"

    # Verify reconstructed float32 weights match dequant_int4_group128 with 0.0 error
    w_bp = (
        q4_rebuilt.reshape(R, K // 128, 128).float() - zr.float().unsqueeze(-1)
    ) * sc.float().unsqueeze(-1)
    w_ref = dequant_int4_group128(qw4_ref, sc_ref, zr_ref, out_dtype=torch.float32)
    fp_max_abs = (w_bp.reshape(R, K) - w_ref).abs().max().item()
    assert fp_max_abs == 0.0, f"BitPlane float dequant mismatch: {fp_max_abs}"

    # Test calibrate_per_layer_gate_thresholds across 24 layers
    gate_samples = {
        idx: F.silu(torch.randn(16, 7680, device=device, dtype=torch.bfloat16)) * (0.5 + 0.05 * idx)
        for idx in range(24)
    }
    thresholds = calibrate_per_layer_gate_thresholds(
        gate_samples, target_keep_frac=0.45, dense_layers=(0, 23)
    )
    assert len(thresholds) == 24
    assert thresholds[0] == 0.0 and thresholds[23] == 0.0
    max_keep_err = 0.0
    for idx in range(1, 23):
        tau = thresholds[idx]
        assert tau > 0.0
        abs_s = gate_samples[idx].abs().float()
        keep_ge = (abs_s >= tau).float().mean().item()
        keep_gt = (abs_s > tau).float().mean().item()
        # Exact quantile bracket (accounts for discrete BF16 tie bins)
        assert keep_gt <= 0.45 + 1e-4 and keep_ge >= 0.45 - 1e-4
        max_keep_err = max(max_keep_err, abs(keep_ge - 0.45))
    assert max_keep_err < 0.015, f"Gate calibration drift too large: {max_keep_err:.4f}"

    print(
        f"  7680x2048 BitPlane W1 pack time: {pack_ms:.2f} ms | "
        f"4*q_hi+q_lo vs q4 max_abs={bit_max_abs:.1f} | dequant max_abs={fp_max_abs:.1e}"
    )
    print(
        f"  Per-layer gate calibration (24 layers, dense=(0,23)): "
        f"tau[0]={thresholds[0]:.1f}, tau[12]={thresholds[12]:.4f}, tau[23]={thresholds[23]:.1f} | "
        f"max keep_frac err={max_keep_err:.5f}"
    )
    print("  [PASS] Wave 6 BitPlane W1 (__dp4a) & per-layer gate calibration verified.")


def test_exp2_w3_splitplane_and_hot_neuron_permute(device: torch.device) -> None:
    print("\n=== 11. Exp 2/3: Zero-Cross-Word W3 Split-Plane (g64) & Hot-Neuron Permutation ===")
    for sym in (
        "pack_w3_splitplane_g64",
        "dequant_w3_splitplane_g64",
        "pack_w2_t_w3_splitplane_g64",
        "permute_mlp_hot_neurons",
    ):
        assert sym in quant_factor.__all__, f"{sym} missing from __all__"

    torch.manual_seed(2027)

    # 11a. Bit-exact integer round-trip on q3 in {0..7} (including bit 31 of q_lo & q_hi)
    R0, K0 = 128, 256
    q3_exact = torch.randint(0, 8, (R0, K0 // 64, 64), device=device, dtype=torch.int32)
    q3_exact[..., 0] = 0
    q3_exact[..., 1] = 7
    # Force bit 31 in both q_lo (elem 15 -> value 7 has lo=3) and q_hi (elem 31 -> value 7 has hi=1)
    q3_exact[..., 15] = 7
    q3_exact[..., 31] = 7
    q3_exact = q3_exact.reshape(R0, K0)
    sc0 = torch.full((R0, K0 // 64), 0.25, device=device, dtype=torch.bfloat16)
    zr0 = torch.full((R0, K0 // 64), 3.5, device=device, dtype=torch.bfloat16)
    w0 = (
        (q3_exact.reshape(R0, K0 // 64, 64).float() - zr0.float().unsqueeze(-1))
        * sc0.float().unsqueeze(-1)
    ).reshape(R0, K0)

    q_lo0, q_hi0, sc0_out, zr0_out = pack_w3_splitplane_g64(w0, group_size=64)
    assert q_lo0.shape == (R0, K0 // 16) and q_lo0.dtype == torch.int32
    assert q_hi0.shape == (R0, K0 // 32) and q_hi0.dtype == torch.int32
    assert sc0_out.shape == (R0, K0 // 64) and sc0_out.dtype == torch.bfloat16
    assert zr0_out.shape == (R0, K0 // 64) and zr0_out.dtype == torch.bfloat16

    # Manual bit-unpack check: q3 = lo2 + (hi1 << 2)
    shifts_lo = torch.arange(0, 32, 2, device=device, dtype=torch.int32)
    shifts_hi = torch.arange(0, 32, 1, device=device, dtype=torch.int32)
    lo2 = ((q_lo0.unsqueeze(-1) >> shifts_lo) & 0x3).reshape(R0, K0)
    hi1 = ((q_hi0.unsqueeze(-1) >> shifts_hi) & 0x1).reshape(R0, K0)
    q3_rec = lo2 + (hi1 << 2)
    int_max_abs = (q3_rec - q3_exact).abs().max().item()
    assert int_max_abs == 0, f"W3 split-plane integer unpack mismatch: {int_max_abs}"

    w0_rec = dequant_w3_splitplane_g64(q_lo0, q_hi0, sc0_out, zr0_out, group_size=64, out_dtype=torch.float32)
    grid_max_abs = (w0_rec - w0).abs().max().item()
    assert grid_max_abs == 0.0, f"W3 split-plane exact-grid dequant mismatch: {grid_max_abs}"

    # 11b. Full (7680, 2048) MLP weight cosine & speed
    R, K = 7680, 2048
    W = (torch.randn(R, K, device=device, dtype=torch.bfloat16) * 0.02).contiguous()
    _ = pack_w3_splitplane_g64(W[:256], group_size=64)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    q_lo, q_hi, sc, zr = pack_w3_splitplane_g64(W, group_size=64)
    torch.cuda.synchronize()
    pack_ms = (time.perf_counter() - t0) * 1000.0

    W_rec = dequant_w3_splitplane_g64(q_lo, q_hi, sc, zr, group_size=64, out_dtype=torch.float32)
    cos_w3 = F.cosine_similarity(W_rec.reshape(1, -1), W.float().reshape(1, -1)).item()
    bpw_payload = (q_lo.numel() * 4 + q_hi.numel() * 4) * 8.0 / (R * K)
    assert abs(bpw_payload - 3.0) < 1e-6
    assert cos_w3 >= 0.980, f"W3 g64 cosine too low: {cos_w3:.6f}"

    # 11c. pack_w2_t_w3_splitplane_g64 on (2048, 7680)
    W2 = (torch.randn(2048, 7680, device=device, dtype=torch.bfloat16) * 0.02).contiguous()
    q_lo_w2, q_hi_w2, sc_w2, zr_w2 = pack_w2_t_w3_splitplane_g64(W2, group_size=64)
    assert q_lo_w2.shape == (7680, 2048 // 16) and q_hi_w2.shape == (7680, 2048 // 32)
    assert sc_w2.shape == (7680, 2048 // 64) and zr_w2.shape == (7680, 2048 // 64)
    W2_t_rec = dequant_w3_splitplane_g64(q_lo_w2, q_hi_w2, sc_w2, zr_w2, group_size=64, out_dtype=torch.float32)
    cos_w2_t = F.cosine_similarity(W2_t_rec.reshape(1, -1), W2.T.float().reshape(1, -1)).item()
    assert cos_w2_t >= 0.980, f"W2_T W3 g64 cosine too low: {cos_w2_t:.6f}"

    # 11d. permute_mlp_hot_neurons exact SwiGLU invariance
    w1_f = torch.randn(7680, 2048, device=device, dtype=torch.float32) * 0.02
    w3_f = torch.randn(7680, 2048, device=device, dtype=torch.float32) * 0.02
    w2_f = torch.randn(2048, 7680, device=device, dtype=torch.float32) * 0.02
    freq = torch.randint(0, 10000, (7680,), device=device, dtype=torch.int64)

    w1_p, w3_p, w2_p, perm = permute_mlp_hot_neurons(w1_f, w3_f, w2_f, freq)
    freq_sorted = freq[perm]
    assert (freq_sorted[:-1] >= freq_sorted[1:]).all(), "Hot neurons not sorted descending!"

    x = torch.randn(4, 2048, device=device, dtype=torch.float32)
    y_orig = F.linear(F.silu(F.linear(x, w1_f)) * F.linear(x, w3_f), w2_f)
    y_perm = F.linear(F.silu(F.linear(x, w1_p)) * F.linear(x, w3_p), w2_p)
    perm_max_abs = (y_perm - y_orig).abs().max().item()
    assert perm_max_abs < 1e-4, f"Hot-neuron permutation broke MLP invariance: {perm_max_abs}"

    print(
        f"  W3 g64 integer round-trip max_abs={int_max_abs:.1f} | grid max_abs={grid_max_abs:.1e} | payload={bpw_payload:.2f} bpw\n"
        f"  7680x2048 W3 g64 pack={pack_ms:.2f} ms | cos={cos_w3:.6f} (>= 0.980) | W2_T cos={cos_w2_t:.6f}\n"
        f"  permute_mlp_hot_neurons exact SwiGLU invariance max_abs={perm_max_abs:.2e} (< 1e-4)"
    )
    print("  [PASS] Exp 2/3 W3 split-plane (g64) & hot-neuron permutation verified.")


def test_exp4_bitplane_w1_lop3(device: torch.device) -> None:
    print("\n=== 12. Exp 4: Sequential BitPlane-Sliced W1 for LOP3 + FP16x2 ===")
    assert "pack_bitplane_w1_lop3" in quant_factor.__all__
    assert "dequant_bitplane_w1_lop3" in quant_factor.__all__

    torch.manual_seed(404)
    R, K = 7680, 2048
    W1 = (torch.randn(R, K, device=device, dtype=torch.bfloat16) * 0.02).contiguous()

    # Warmup
    _ = pack_bitplane_w1_lop3(W1[:256])
    torch.cuda.synchronize()

    iters = 10
    t0 = time.perf_counter()
    for _ in range(iters):
        w1_hi, w1_lo, sc, zr = pack_bitplane_w1_lop3(W1)
    torch.cuda.synchronize()
    pack_ms = ((time.perf_counter() - t0) / iters) * 1000.0

    assert w1_hi.shape == (R, K // 16) and w1_hi.dtype == torch.int32
    assert w1_lo.shape == (R, K // 16) and w1_lo.dtype == torch.int32
    assert sc.shape == (R, K // 128) and sc.dtype == torch.bfloat16
    assert zr.shape == (R, K // 128) and zr.dtype == torch.bfloat16
    plane_mb = w1_hi.numel() * 4 / (1000 * 1000)

    # Sequential 2-bit unpack check: elem k at bits 2*k .. 2*k+1
    shifts_2 = torch.arange(0, 32, 2, device=device, dtype=torch.int32)
    q_hi = ((w1_hi.unsqueeze(-1) >> shifts_2) & 0x3).reshape(R, K)
    q_lo = ((w1_lo.unsqueeze(-1) >> shifts_2) & 0x3).reshape(R, K)
    q4_rebuilt = 4 * q_hi + q_lo

    # Exact bit-identity vs pack_int4_group128
    qw4_ref, sc_ref, zr_ref = pack_int4_group128(W1)
    assert torch.equal(sc, sc_ref) and torch.equal(zr, zr_ref)
    shifts_4 = torch.arange(0, 32, 4, device=device, dtype=torch.int32)
    q4_ref = ((qw4_ref.unsqueeze(-1) >> shifts_4) & 0xF).reshape(R, K)

    q_max_abs = (q4_rebuilt - q4_ref).abs().max().item()
    assert q_max_abs == 0, f"4*q_hi + q_lo != q4! max_abs={q_max_abs}"

    # Exact dequant equivalence vs dequant_int4_group128 (FP32 and BF16)
    w_lop3_f32 = dequant_bitplane_w1_lop3(w1_hi, w1_lo, sc, zr, out_dtype=torch.float32)
    w_ref_f32 = dequant_int4_group128(qw4_ref, sc_ref, zr_ref, out_dtype=torch.float32)
    f32_max_abs = (w_lop3_f32 - w_ref_f32).abs().max().item()
    assert f32_max_abs == 0.0, f"FP32 dequant mismatch: {f32_max_abs}"

    w_lop3_bf16 = dequant_bitplane_w1_lop3(w1_hi, w1_lo, sc, zr, out_dtype=torch.bfloat16)
    w_ref_bf16 = dequant_int4_group128(qw4_ref, sc_ref, zr_ref, out_dtype=torch.bfloat16)
    bf16_max_abs = (w_lop3_bf16.float() - w_ref_bf16.float()).abs().max().item()
    assert bf16_max_abs == 0.0, f"BF16 dequant mismatch: {bf16_max_abs}"

    print(
        f"  7680x2048 LOP3 BitPlane W1 pack time: {pack_ms:.2f} ms | plane size={plane_mb:.2f} MB each\n"
        f"  4*q_hi+q_lo vs q4 max_abs={q_max_abs:.1f} | "
        f"dequant vs dequant_int4_group128: FP32={f32_max_abs:.1e}, BF16={bf16_max_abs:.1e}"
    )
    print("  [PASS] Exp 4 sequential BitPlane W1 (LOP3 + FP16x2) verified.")


def test_exp6_interleave_conv_inproj_bcx_w3(device: torch.device) -> None:
    print("\n=== 13. Exp 6: W3 Interleaved Conv in_proj [B; C; x] -> (B_d, C_d, x_d) ===")
    assert "interleave_conv_inproj_bcx_w3" in quant_factor.__all__

    torch.manual_seed(606)
    D, K = 2048, 2048
    W_B = (torch.randn(D, K, device=device, dtype=torch.bfloat16) * 0.02).contiguous()
    W_C = (torch.randn(D, K, device=device, dtype=torch.bfloat16) * 0.02).contiguous()
    W_x = (torch.randn(D, K, device=device, dtype=torch.bfloat16) * 0.02).contiguous()
    W_in_proj = torch.cat([W_B, W_C, W_x], dim=0).contiguous()

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    q_lo, q_hi, sc, zr = interleave_conv_inproj_bcx_w3(W_in_proj, group_size=64)
    torch.cuda.synchronize()
    pack_ms = (time.perf_counter() - t0) * 1000.0

    assert q_lo.shape == (3 * D, K // 16) and q_lo.dtype == torch.int32
    assert q_hi.shape == (3 * D, K // 32) and q_hi.dtype == torch.int32
    assert sc.shape == (3 * D, K // 64) and sc.dtype == torch.bfloat16
    assert zr.shape == (3 * D, K // 64) and zr.dtype == torch.bfloat16

    lo_b, hi_b, sc_b, zr_b = pack_w3_splitplane_g64(W_B, group_size=64)
    lo_c, hi_c, sc_c, zr_c = pack_w3_splitplane_g64(W_C, group_size=64)
    lo_x, hi_x, sc_x, zr_x = pack_w3_splitplane_g64(W_x, group_size=64)
    assert torch.equal(q_lo[0::3], lo_b) and torch.equal(q_hi[0::3], hi_b)
    assert torch.equal(q_lo[1::3], lo_c) and torch.equal(q_hi[1::3], hi_c)
    assert torch.equal(q_lo[2::3], lo_x) and torch.equal(q_hi[2::3], hi_x)
    assert torch.equal(sc[0::3], sc_b) and torch.equal(zr[0::3], zr_b)
    assert torch.equal(sc[1::3], sc_c) and torch.equal(zr[1::3], zr_c)
    assert torch.equal(sc[2::3], sc_x) and torch.equal(zr[2::3], zr_x)

    W_rec = dequant_w3_splitplane_g64(q_lo, q_hi, sc, zr, group_size=64, out_dtype=torch.float32)
    cos_b = F.cosine_similarity(W_rec[0::3].reshape(1, -1), W_B.float().reshape(1, -1)).item()
    assert cos_b >= 0.980, f"W3 BCX cosine too low: {cos_b:.6f}"
    print(
        f"  6144x2048 W3 BCX pack={pack_ms:.2f} ms | 100% BIT-IDENTICAL row interleave | B-cos={cos_b:.6f}"
    )
    print("  [PASS] Exp 6 W3 interleaved conv in_proj BCX verified.")


def test_exp7_bitplane_w1_1bit_3bit(device: torch.device) -> None:
    print("\n=== 14. Exp 7: BitPlane-Sliced W1 (1-bit MSB Sign + 3-bit Remainder) ===")
    assert "pack_bitplane_w1_1bit_3bit" in quant_factor.__all__
    assert "dequant_bitplane_w1_1bit_3bit" in quant_factor.__all__

    torch.manual_seed(707)
    R, K = 7680, 2048
    W1 = (torch.randn(R, K, device=device, dtype=torch.bfloat16) * 0.02).contiguous()

    # Warmup
    _ = pack_bitplane_w1_1bit_3bit(W1[:256])
    torch.cuda.synchronize()

    iters = 10
    t0 = time.perf_counter()
    for _ in range(iters):
        w1_b1, w1_r3_lo, w1_r3_hi, sc, zr = pack_bitplane_w1_1bit_3bit(W1)
    torch.cuda.synchronize()
    pack_ms = ((time.perf_counter() - t0) / iters) * 1000.0

    assert w1_b1.shape == (R, K // 32) and w1_b1.dtype == torch.int32
    assert w1_r3_lo.shape == (R, K // 16) and w1_r3_lo.dtype == torch.int32
    assert w1_r3_hi.shape == (R, K // 32) and w1_r3_hi.dtype == torch.int32
    assert sc.shape == (R, K // 128) and sc.dtype == torch.bfloat16
    assert zr.shape == (R, K // 128) and zr.dtype == torch.bfloat16
    b1_mb = w1_b1.numel() * 4 / (1000 * 1000)

    # Exact bit identity: 8 * b1 + (r3_lo2 | (r3_hi1 << 2)) == q4
    shifts_1 = torch.arange(0, 32, 1, device=device, dtype=torch.int32)
    shifts_2 = torch.arange(0, 32, 2, device=device, dtype=torch.int32)
    b1 = ((w1_b1.unsqueeze(-1) >> shifts_1) & 0x1).reshape(R, K)
    r3_lo2 = ((w1_r3_lo.unsqueeze(-1) >> shifts_2) & 0x3).reshape(R, K)
    r3_hi1 = ((w1_r3_hi.unsqueeze(-1) >> shifts_1) & 0x1).reshape(R, K)
    q4_rebuilt = 8 * b1 + (r3_lo2 | (r3_hi1 << 2))

    qw4_ref, sc_ref, zr_ref = pack_int4_group128(W1)
    assert torch.equal(sc, sc_ref) and torch.equal(zr, zr_ref)
    shifts_4 = torch.arange(0, 32, 4, device=device, dtype=torch.int32)
    q4_ref = ((qw4_ref.unsqueeze(-1) >> shifts_4) & 0xF).reshape(R, K)

    q_max_abs = (q4_rebuilt - q4_ref).abs().max().item()
    assert q_max_abs == 0, f"8*b1 + r3 != q4! max_abs={q_max_abs}"

    w_13_f32 = dequant_bitplane_w1_1bit_3bit(w1_b1, w1_r3_lo, w1_r3_hi, sc, zr, out_dtype=torch.float32)
    w_ref_f32 = dequant_int4_group128(qw4_ref, sc_ref, zr_ref, out_dtype=torch.float32)
    f32_max_abs = (w_13_f32 - w_ref_f32).abs().max().item()
    assert f32_max_abs == 0.0, f"FP32 dequant mismatch: {f32_max_abs}"

    w_13_bf16 = dequant_bitplane_w1_1bit_3bit(w1_b1, w1_r3_lo, w1_r3_hi, sc, zr, out_dtype=torch.bfloat16)
    w_ref_bf16 = dequant_int4_group128(qw4_ref, sc_ref, zr_ref, out_dtype=torch.bfloat16)
    bf16_max_abs = (w_13_bf16.float() - w_ref_bf16.float()).abs().max().item()
    assert bf16_max_abs == 0.0, f"BF16 dequant mismatch: {bf16_max_abs}"

    print(
        f"  7680x2048 1b+3b W1 pack={pack_ms:.2f} ms | w1_b1 size={b1_mb:.2f} MB\n"
        f"  8*b1 + (r3_lo2 | (r3_hi1 << 2)) vs q4 max_abs={q_max_abs:.1f} | "
        f"dequant vs dequant_int4_group128: FP32={f32_max_abs:.1e}, BF16={bf16_max_abs:.1e}"
    )
    print("  [PASS] Exp 7 1-bit/3-bit BitPlane W1 verified.")


def main() -> None:
    assert torch.cuda.is_available(), "CUDA GPU required for RTX 3060 tests"
    device = torch.device("cuda")
    print(f"Running quant_factor.py tests on {torch.cuda.get_device_name(0)} (PyTorch {torch.__version__})")
    test_w4a16_packing_and_speed(device)
    test_hadamard_and_svdquant(device)
    test_minimax_poly_activations(device)
    test_speculative_decoder(device)
    test_coarse_to_fine_lm_head(device)
    test_interleave_conv_inproj_bcx(device)
    test_e8p_2bit_quantization(device)
    test_w2_transposed_and_gate_threshold(device)
    test_wave5_fused_qkv_and_layer_skip(device)
    test_wave6_bitplane_w1_and_gate_calibration(device)
    test_exp2_w3_splitplane_and_hot_neuron_permute(device)
    test_exp4_bitplane_w1_lop3(device)
    test_exp6_interleave_conv_inproj_bcx_w3(device)
    test_exp7_bitplane_w1_1bit_3bit(device)
    print("\nALL TESTS PASSED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
