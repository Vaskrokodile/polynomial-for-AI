"""Mathematical and numerical verification suite for FlashFactor."""

from __future__ import annotations

import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from flashfactor import (
    CrossLayerSpectralBridge,
    FisherNullSpaceGuard,
    FlashFactorLinear,
    FlashFactorOptimizer,
    MonarchFactorLinear,
    MonarchOptimizer,
    SpectralMDLRegularizer,
    batched_polar_express,
    cholesky_qr2,
    implicit_subspace_step,
    newton_schulz_polar,
    replace_linear_with_flashfactor,
    replace_linear_with_monarch,
)


def _device() -> torch.device:
    assert torch.cuda.is_available(), "CUDA GPU required for FlashFactor verification"
    return torch.device("cuda")


def test_1_forward_matches_linear():
    dev = _device()
    torch.manual_seed(0)
    for dtype, tol in [(torch.float32, 1e-5), (torch.bfloat16, 2e-2)]:
        lin = nn.Linear(128, 96, bias=True, device=dev)
        ff = FlashFactorLinear.from_linear(lin, rank=32, compute_dtype=dtype).to(dev)
        x = torch.randn(4, 16, 128, device=dev, dtype=dtype)
        with torch.no_grad():
            y_ref = lin(x.float()).to(dtype)
            y_ff = ff(x)
        err = (y_ref.float() - y_ff.float()).abs().max().item()
        assert err < tol, f"Forward mismatch ({dtype}): max err {err}"
    print("[PASS] Test 1: Forward matches nn.Linear (FP32 & BF16)")


def test_2_backward_dx_dbias_match():
    dev = _device()
    torch.manual_seed(1)
    lin = nn.Linear(128, 96, bias=True, device=dev)
    ff = FlashFactorLinear.from_linear(lin, rank=32, compute_dtype=torch.float32).to(dev)

    x1 = torch.randn(8, 12, 128, device=dev, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)
    dy = torch.randn(8, 12, 96, device=dev)

    (lin(x1) * dy).sum().backward()
    (ff(x2) * dy).sum().backward()

    dx_err = (x1.grad - x2.grad).abs().max().item()
    db_err = (lin.bias.grad - ff.bias.grad).abs().max().item()
    assert dx_err < 1e-4, f"dX mismatch: {dx_err}"
    assert db_err < 1e-4, f"dbias mismatch: {db_err}"
    print("[PASS] Test 2: Backward dX and dbias match nn.Linear")


def test_3_zero_mat_projected_grad_matches_explicit():
    dev = _device()
    torch.manual_seed(2)
    for in_f, out_f, side in [(192, 96, "left"), (96, 192, "right")]:
        for dtype, tol in [(torch.float32, 1e-4), (torch.bfloat16, 5e-2)]:
            lin = nn.Linear(in_f, out_f, bias=False, device=dev)
            ff = FlashFactorLinear.from_linear(lin, rank=32, compute_dtype=dtype).to(dev)
            assert ff.side == side

            x = torch.randn(64, in_f, device=dev, dtype=dtype, requires_grad=True)
            dy = torch.randn(64, out_f, device=dev, dtype=dtype)

            # Reference explicit dW = dY^T @ X
            y_ref = lin(x.float()).to(dtype)
            (y_ref.float() * dy.float()).sum().backward()
            G_explicit = lin.weight.grad.float()

            ff._should_refresh = False
            (ff(x).float() * dy.float()).sum().backward()
            R_ff = ff._proj_grad.float()

            if side == "left":
                R_exp = ff.basis.T @ G_explicit
            else:
                R_exp = G_explicit @ ff.basis

            rel_err = (R_ff - R_exp).norm().item() / (R_exp.norm().item() + 1e-8)
            assert rel_err < tol, f"Projected grad mismatch ({side}, {dtype}): rel_err={rel_err}"
    print("[PASS] Test 3: Zero-materialization projected grad matches explicit P^T(dY^T X) & (dY^T X)Q")


def test_4_implicit_power_iteration_matches_explicit():
    dev = _device()
    torch.manual_seed(3)
    for in_f, out_f, side in [(160, 96, "left"), (96, 160, "right")]:
        r = 24
        x_2d = torch.randn(128, in_f, device=dev, dtype=torch.float32)
        dy_2d = torch.randn(128, out_f, device=dev, dtype=torch.float32)
        basis_dim = out_f if side == "left" else in_f
        basis = cholesky_qr2(torch.randn(basis_dim, r, device=dev))

        Q_imp = implicit_subspace_step(
            x_2d, dy_2d, basis, side=side, explore_k=0, n_power_iters=1, spectral_sort=False
        )

        G = dy_2d.T @ x_2d
        if side == "left":
            Y_exp = (G @ G.T) @ basis
        else:
            Y_exp = (G.T @ G) @ basis
        Q_exp = cholesky_qr2(Y_exp)

        # Subspace equality up to sign/orthogonal gauge: ||Q_imp Q_imp^T - Q_exp Q_exp^T||_F
        proj_diff = (Q_imp @ Q_imp.T - Q_exp @ Q_exp.T).norm().item()
        assert proj_diff < 1e-4, f"Implicit power iter mismatch ({side}): {proj_diff}"
    print("[PASS] Test 4: Implicit power iteration matches explicit (G G^T) P_cand")


def test_5_cholesky_qr2_orthogonality_and_fallback():
    dev = _device()
    torch.manual_seed(4)
    # Normal matrix
    Y_norm = torch.randn(256, 32, device=dev)
    Q1 = cholesky_qr2(Y_norm)
    err1 = (Q1.T @ Q1 - torch.eye(32, device=dev)).norm().item()
    assert err1 < 1e-5, f"Normal Cholesky-QR2 error: {err1}"

    # Ill-conditioned matrix (kappa ~ 1e6)
    U, _ = torch.linalg.qr(torch.randn(256, 32, device=dev))
    V, _ = torch.linalg.qr(torch.randn(32, 32, device=dev))
    s = torch.logspace(0, -6, 32, device=dev)
    Y_ill = U @ torch.diag(s) @ V.T
    Q2 = cholesky_qr2(Y_ill)
    err2 = (Q2.T @ Q2 - torch.eye(32, device=dev)).norm().item()
    assert err2 < 1e-4, f"Ill-conditioned Cholesky-QR2 error: {err2}"

    # Exact rank-deficient matrix (duplicate columns) -> must not crash and must return orthonormal Q
    Y_rank_def = torch.randn(128, 16, device=dev)
    Y_rank_def[:, -4:] = Y_rank_def[:, :4]
    Q3 = cholesky_qr2(Y_rank_def)
    assert Q3 is not None and torch.isfinite(Q3).all()
    err3 = (Q3.T @ Q3 - torch.eye(16, device=dev)).norm().item()
    assert err3 < 1e-4, f"Rank-deficient fallback error: {err3}"

    # Zero matrix -> safely returns None
    assert cholesky_qr2(torch.zeros(64, 8, device=dev)) is None
    print("[PASS] Test 5: Cholesky-QR2 orthogonality & rank-deficient fallback verified")


def test_6_polar_subspace_equivariance_theorem():
    dev = _device()
    torch.manual_seed(5)
    m, n, r = 256, 192, 32
    P = cholesky_qr2(torch.randn(m, r, device=dev))
    M = torch.randn(r, n, device=dev)

    # Compact SVD polar check (nonzero rank-r subspace): compact_polar(P M) == P @ compact_polar(M)
    U_m, _, Vt_m = torch.linalg.svd(M, full_matrices=False)
    polar_M_exact = U_m[:, :r] @ Vt_m[:r, :]
    U_pm, _, Vt_pm = torch.linalg.svd(P @ M, full_matrices=False)
    polar_PM_exact = U_pm[:, :r] @ Vt_pm[:r, :]
    exact_err = (P @ polar_M_exact - polar_PM_exact).norm().item() / (polar_PM_exact.norm().item())
    assert exact_err < 5e-5, f"Exact compact polar equivariance violated: {exact_err}"

    # FP32 Newton-Schulz polar equivariance check (odd polynomial preserves zero singular values)
    ns_M_fp32 = newton_schulz_polar(M, steps=5, dtype=torch.float32)
    ns_PM_fp32 = newton_schulz_polar(P @ M, steps=5, dtype=torch.float32)
    ns_err_fp32 = (P @ ns_M_fp32 - ns_PM_fp32).norm().item() / (ns_PM_fp32.norm().item() + 1e-8)
    assert ns_err_fp32 < 1e-3, f"FP32 Newton-Schulz polar equivariance gap too large: {ns_err_fp32}"

    # BF16 check: P @ NS_bf16(M) stays strictly inside span(P) and matches FP32 NS(P M) tightly
    ns_M_bf16 = newton_schulz_polar(M, steps=5, dtype=torch.bfloat16).float()
    bf16_subspace_err = (P @ ns_M_bf16 - ns_PM_fp32).norm().item() / (ns_PM_fp32.norm().item() + 1e-8)
    assert bf16_subspace_err < 0.05, f"BF16 lifted NS error too large: {bf16_subspace_err}"
    print(
        f"[PASS] Test 6: Polar Subspace Equivariance verified "
        f"(exact={exact_err:.2e}, FP32 NS={ns_err_fp32:.2e}, BF16 lifted={bf16_subspace_err:.4f})"
    )


def test_7_zero_materialization_weight_grad_is_none():
    dev = _device()
    torch.manual_seed(6)
    model = nn.Sequential(
        nn.Linear(128, 128),
        nn.GELU(),
        nn.Linear(128, 64),
    ).to(dev)
    replace_linear_with_flashfactor(model, rank=32, min_dim=64)
    opt = FlashFactorOptimizer(model, lr=1e-3, mode="muon")

    # Even with x.requires_grad=False on layer 0!
    x = torch.randn(16, 128, device=dev, requires_grad=False)
    loss = model(x).pow(2).mean()
    loss.backward()

    ff_layers = [m for m in model.modules() if isinstance(m, FlashFactorLinear)]
    assert len(ff_layers) == 2
    for m in ff_layers:
        assert m.weight.grad is None, "weight.grad must remain None!"
        assert m._proj_grad is not None, "_proj_grad must be populated!"

    opt.step()
    for m in ff_layers:
        assert m.weight.grad is None
        assert m._proj_grad is None
    print("[PASS] Test 7: weight.grad stays None (zero materialization)")


def test_8_gradient_accumulation_equivalence():
    dev = _device()
    torch.manual_seed(7)
    ff1 = FlashFactorLinear(128, 96, rank=32, compute_dtype=torch.float32).to(dev)
    ff2 = FlashFactorLinear(128, 96, rank=32, compute_dtype=torch.float32).to(dev)
    with torch.no_grad():
        ff2.weight.copy_(ff1.weight)
        ff2.bias.copy_(ff1.bias)
        ff2.basis.copy_(ff1.basis)

    x = torch.randn(32, 128, device=dev)
    dy = torch.randn(32, 96, device=dev)

    # Full batch
    ff1._should_refresh = False
    (ff1(x) * dy).sum().backward()

    # Two microbatches of 16
    ff2._should_refresh = False
    (ff2(x[:16]) * dy[:16]).sum().backward()
    (ff2(x[16:]) * dy[16:]).sum().backward()

    err = (ff1._proj_grad - ff2._proj_grad).abs().max().item()
    assert err < 1e-4, f"Grad accumulation mismatch: {err}"
    print("[PASS] Test 8: Gradient accumulation across micro-batches matches full batch")


def test_9_convergence_adam_and_muon():
    dev = _device()
    for mode, lr, other_lr in [("adam", 5e-3, 5e-3), ("muon", 1.5e-2, 3e-3)]:
        torch.manual_seed(42)
        x = torch.randn(64, 128, device=dev)
        true_w = torch.randn(64, 128, device=dev) * 0.1
        y_target = x @ true_w.T

        model = nn.Sequential(
            nn.Linear(128, 128),
            nn.GELU(),
            nn.Linear(128, 64),
        ).to(dev)
        replace_linear_with_flashfactor(model, rank=32, min_dim=64)
        opt = FlashFactorOptimizer(
            model,
            lr=lr,
            other_lr=other_lr,
            mode=mode,
            update_proj_gap=10,
            weight_decay=0.0,
        )

        losses = []
        n_steps = 100
        for step in range(n_steps):
            if mode == "muon":
                decay = max(0.05, 1.0 - step / n_steps)
                opt.lr = lr * decay
                opt.other_lr = other_lr * decay
            opt.zero_grad()
            loss = (model(x) - y_target).pow(2).mean()
            loss.backward()
            opt.step()
            assert torch.isfinite(loss), f"Non-finite loss in mode={mode}"
            losses.append(loss.item())

        ratio = losses[0] / max(losses[-1], 1e-12)
        assert ratio > 10.0, f"Mode {mode} did not converge enough: {losses[0]:.4f} -> {losses[-1]:.4f}"
        print(f"[PASS] Test 9 ({mode}): loss converged {losses[0]:.4f} -> {losses[-1]:.4f} ({ratio:.1f}x reduction)")


def test_10_lazy_merge_forward_backward_exact():
    dev = _device()
    torch.manual_seed(10)
    for in_f, out_f, side in [(160, 96, "left"), (96, 160, "right")]:
        for dtype, tol in [(torch.float32, 1e-4), (torch.bfloat16, 3e-2)]:
            ff = FlashFactorLinear(
                in_f, out_f, rank=24, bias=True, compute_dtype=dtype, lazy_merge=True
            ).to(dev)
            assert ff.side == side

            # Populate non-trivial delta and base_scale
            with torch.no_grad():
                ff.delta.normal_(0, 0.05)
                ff.delta_comp.copy_(ff.delta.to(dtype))
                ff._delta_nonzero = True
                ff._base_scale = 0.97

                if side == "left":
                    w_eff = ff.weight.float() * ff._base_scale + ff.basis.float() @ ff.delta.float()
                else:
                    w_eff = ff.weight.float() * ff._base_scale + ff.delta.float() @ ff.basis.float().T

                ref = nn.Linear(in_f, out_f, bias=True, device=dev)
                ref.weight.copy_(w_eff)
                ref.bias.copy_(ff.bias.float())

            x1 = torch.randn(32, in_f, device=dev, dtype=dtype, requires_grad=True)
            x2 = x1.detach().clone().requires_grad_(True)
            dy = torch.randn(32, out_f, device=dev, dtype=dtype)

            # Steady step check
            ff._should_refresh = False
            y_ff = ff(x1)
            y_ref = ref(x2.float()).to(dtype)
            fwd_err = (y_ff.float() - y_ref.float()).abs().max().item()
            assert fwd_err < tol, f"Lazy-merge fwd mismatch ({side}, {dtype}): {fwd_err}"

            (y_ff.float() * dy.float()).sum().backward()
            (y_ref.float() * dy.float()).sum().backward()
            dx_err = (x1.grad.float() - x2.grad.float()).abs().max().item()
            assert dx_err < tol, f"Lazy-merge dX mismatch ({side}, {dtype}): {dx_err}"

            G_exp = ref.weight.grad.float()
            R_exp = (ff.basis.T @ G_exp) if side == "left" else (G_exp @ ff.basis)
            r_rel = (ff._proj_grad.float() - R_exp).norm().item() / (R_exp.norm().item() + 1e-8)
            assert r_rel < tol, f"Lazy-merge R mismatch ({side}, {dtype}): {r_rel}"

            # Also verify dX stays exact on a refresh step (uses basis_old/delta_old)
            x1.grad = None
            ff._proj_grad = None
            ff._should_refresh = True
            (ff(x1).float() * dy.float()).sum().backward()
            dx_refresh_err = (x1.grad.float() - x2.grad.float()).abs().max().item()
            assert dx_refresh_err < tol, f"Lazy-merge refresh dX mismatch ({side}, {dtype}): {dx_refresh_err}"
            assert ff._pending_basis is not None
    print("[PASS] Test 10: Lazy-Merge forward, steady backward, and refresh-step dX match exact W_eff")


def test_11_merge_delta_into_base_equivalence():
    dev = _device()
    torch.manual_seed(11)
    for in_f, out_f in [(128, 64), (64, 128)]:
        ff = FlashFactorLinear(
            in_f, out_f, rank=16, bias=False, compute_dtype=torch.float32, lazy_merge=True
        ).to(dev)
        with torch.no_grad():
            ff.delta.normal_(0, 0.1)
            ff.delta_comp.copy_(ff.delta)
            ff._delta_nonzero = True
            ff._base_scale = 0.95
            if ff.side == "left":
                expected = ff.weight * 0.95 + ff.basis @ ff.delta
            else:
                expected = ff.weight * 0.95 + ff.delta @ ff.basis.T
            ff.merge_delta_into_base()
            err = (ff.weight - expected).abs().max().item()
            assert err < 1e-5, f"merge_delta_into_base mismatch ({ff.side}): {err}"
            assert not ff._delta_nonzero and ff._base_scale == 1.0
    print("[PASS] Test 11: merge_delta_into_base preserves exact weight equivalence")


def test_12_batched_polar_express():
    dev = _device()
    torch.manual_seed(12)
    M_batch = torch.randn(6, 64, 256, device=dev)
    P_batch = batched_polar_express(M_batch, steps=4, dtype=torch.bfloat16, polar_express=True)
    assert P_batch.shape == M_batch.shape

    for k in range(6):
        p_single = newton_schulz_polar(M_batch[k], steps=4, dtype=torch.bfloat16, polar_express=True)
        diff = (P_batch[k].float() - p_single.float()).abs().max().item()
        assert diff < 5e-3, f"Batched PE mismatch at index {k}: {diff}"

        sv_pe4 = torch.linalg.svdvals(P_batch[k].float())
        sv_muon5 = torch.linalg.svdvals(newton_schulz_polar(M_batch[k], steps=5, dtype=torch.bfloat16, polar_express=False).float())
        err_pe4 = (sv_pe4 - 1.0).abs().max().item()
        err_muon5 = (sv_muon5 - 1.0).abs().max().item()
        assert err_pe4 < err_muon5 * 0.2, f"PE-4 did not tighten spectrum vs Muon-5: {err_pe4} vs {err_muon5}"
    print("[PASS] Test 12: Batched 3D Polar Express matches single and tightens singular values vs Muon-5")


def test_13_rayleigh_ritz_and_importance_sampling():
    dev = _device()
    torch.manual_seed(13)
    # Create structured rank-16 heavy-tailed activation/gradient pairs
    N, d_in, d_out, r = 512, 128, 96, 16
    U_true, _ = torch.linalg.qr(torch.randn(d_out, r, device=dev))
    V_true, _ = torch.linalg.qr(torch.randn(d_in, r, device=dev))
    s_true = torch.linspace(10.0, 1.0, r, device=dev)
    # Make first 128 tokens carry most of the signal energy
    weights = torch.cat([torch.ones(128, device=dev) * 4.0, torch.ones(N - 128, device=dev) * 0.1])
    x_2d = (torch.randn(N, r, device=dev) * weights[:, None]) @ V_true.T
    dy_2d = (torch.randn(N, r, device=dev) * weights[:, None]) @ U_true.T * s_true.mean()

    basis_init = cholesky_qr2(torch.randn(d_out, r, device=dev))
    Q_sorted, R_sorted = implicit_subspace_step(
        x_2d, dy_2d, basis_init, side="left", explore_k=0, n_power_iters=2,
        spectral_sort=True, sample_ratio=1.0, return_proj_grad=True
    )
    row_norms = R_sorted.norm(dim=1)
    assert torch.all(row_norms[:-1] >= row_norms[1:] - 1e-4), f"Singular values not descending: {row_norms}"

    Q_sub, R_sub = implicit_subspace_step(
        x_2d, dy_2d, basis_init, side="left", explore_k=0, n_power_iters=2,
        spectral_sort=True, sample_ratio=0.5, return_proj_grad=True
    )
    # Verify captured Frobenius energy fraction vs full Q_sorted
    energy_sub = R_sub.norm().item() ** 2
    energy_full = R_sorted.norm().item() ** 2
    capture_ratio = energy_sub / (energy_full + 1e-8)
    assert capture_ratio > 0.92, f"Length-squared sampling capture ratio too low: {capture_ratio:.3f}"
    print(f"[PASS] Test 13: Rayleigh-Ritz sorted descending & L2-sampling captured {capture_ratio*100:.1f}% energy")


def test_14_v2_lazy_merge_convergence():
    dev = _device()
    for mode, lr, other_lr in [("adam", 5e-3, 5e-3), ("muon", 1.5e-2, 3e-3)]:
        torch.manual_seed(42)
        x = torch.randn(64, 128, device=dev)
        true_w = torch.randn(64, 128, device=dev) * 0.1
        y_target = x @ true_w.T

        model = nn.Sequential(
            nn.Linear(128, 128),
            nn.GELU(),
            nn.Linear(128, 64),
        ).to(dev)
        replace_linear_with_flashfactor(
            model, rank=32, min_dim=64, lazy_merge=True, n_power_iters=2, spectral_sort=True
        )
        opt = FlashFactorOptimizer(
            model,
            lr=lr,
            other_lr=other_lr,
            mode=mode,
            polar_express=True,
            cautious=True,
            update_proj_gap=10,
            weight_decay=0.0,
        )

        losses = []
        n_steps = 100
        for step in range(n_steps):
            if mode == "muon":
                decay = max(0.05, 1.0 - step / n_steps)
                opt.set_lr(lr * decay, other_lr * decay)
            opt.zero_grad()
            loss = (model(x) - y_target).pow(2).mean()
            loss.backward()
            opt.step()
            assert torch.isfinite(loss), f"Non-finite loss in v2 mode={mode}"
            losses.append(loss.item())

        ratio = losses[0] / max(losses[-1], 1e-12)
        assert ratio > 10.0, f"v2 {mode} did not converge enough: {losses[0]:.4f} -> {losses[-1]:.4f}"
        print(f"[PASS] Test 14 (v2 {mode}): loss converged {losses[0]:.4f} -> {losses[-1]:.4f} ({ratio:.1f}x reduction)")


def test_15_monarch_reconstruction_fullrank_and_variance():
    dev = _device()
    torch.manual_seed(15)
    # Test exact dense-to-Monarch reconstruction when c == min(n1, n2)
    lin = nn.Linear(64, 64, bias=True, device=dev)
    # Full block rank c == min(n1, n2) gives exact reconstruction
    mon_exact = MonarchFactorLinear.from_linear(lin, block_rank=64, compute_dtype=torch.float32)
    W_rec = mon_exact.to_dense()
    rec_err = (lin.weight - W_rec).abs().max().item()
    assert rec_err < 1e-4, f"Exact Monarch reconstruction error too high: {rec_err}"

    # Verify Forward matches nn.Linear
    x = torch.randn(16, 64, device=dev)
    y_ref = lin(x)
    y_mon = mon_exact(x)
    assert (y_ref - y_mon).abs().max().item() < 1e-4

    # Test auto-chosen full-rank Monarch on LLM shape (1280 -> 3584)
    mon_llm = MonarchFactorLinear(1280, 3584, bias=False, compute_dtype=torch.float32).to(dev)
    W_llm = mon_llm.to_dense()
    rank = int(torch.linalg.matrix_rank(W_llm).item())
    assert rank == 1280, f"Expected full rank 1280, got {rank}"

    # Variance preservation check
    x_big = torch.randn(128, 1280, device=dev)
    y_big = mon_llm(x_big)
    std_ratio = y_big.std().item() / x_big.std().item()
    assert 0.5 < std_ratio < 2.0, f"Variance scaling drifted: {std_ratio}"
    print(f"[PASS] Test 15: Monarch exact reconstruction ({rec_err:.2e}), full rank ({rank}), std ratio={std_ratio:.2f}")


def test_16_cross_layer_spectral_bridge():
    dev = _device()
    torch.manual_seed(16)
    model = nn.Sequential(
        nn.Linear(256, 256, bias=False),
        nn.GELU(),
        nn.Linear(256, 256, bias=False),
    ).to(dev)
    count = replace_linear_with_monarch(model, min_dim=128, shared_bridge_rank=16, compute_dtype=torch.float32)
    assert count == 2
    m0, m2 = model[0], model[2]
    assert m0.bridge is m2.bridge, "Expected shared CrossLayerSpectralBridge across identical shapes"

    # Non-zero bridge_core triggers gradient on shared bridge.U and bridge.V
    with torch.no_grad():
        m0.bridge_core.normal_(0, 0.1)
        m2.bridge_core.normal_(0, 0.1)
    x = torch.randn(32, 256, device=dev)
    loss = model(x).pow(2).mean()
    loss.backward()
    assert m0.bridge.U.grad is not None and m0.bridge.U.grad.norm().item() > 0
    assert m0.bridge.V.grad is not None and m0.bridge.V.grad.norm().item() > 0
    print("[PASS] Test 16: CrossLayerSpectralBridge shares global spectral dictionary across layers")


def test_17_v3_direct_bf16_carry_and_token_gate():
    dev = _device()
    torch.manual_seed(17)
    x = torch.randn(512, 128, device=dev, dtype=torch.bfloat16)
    true_w = torch.randn(64, 128, device=dev, dtype=torch.bfloat16) * 0.1
    y_target = (x.float() @ true_w.float().T)

    model = nn.Sequential(
        nn.Linear(128, 128),
        nn.GELU(),
        nn.Linear(128, 64),
    ).to(dev)
    replace_linear_with_flashfactor(
        model,
        rank=32,
        min_dim=64,
        compute_dtype=torch.bfloat16,
        direct_bf16=True,
        n_power_iters=2,
        spectral_sort=True,
        refresh_sample_ratio=0.5,
        grad_sample_ratio=0.5,
    )
    ff_layers = [m for m in model.modules() if isinstance(m, FlashFactorLinear)]
    assert all(m.weight.dtype == torch.bfloat16 for m in ff_layers)

    opt = FlashFactorOptimizer(model, lr=5e-3, mode="adam", cautious=True, update_proj_gap=10, weight_decay=0.0)
    losses = []
    for _ in range(100):
        opt.zero_grad()
        loss = (model(x).float() - y_target).pow(2).mean()
        loss.backward()
        opt.step()
        assert torch.isfinite(loss)
        losses.append(loss.item())

    ratio = losses[0] / max(losses[-1], 1e-12)
    assert ratio > 10.0, f"v3 DirectBF16 convergence too weak: {losses[0]:.4f} -> {losses[-1]:.4f}"
    print(f"[PASS] Test 17 (v3 DirectBF16 + carry + token-gate): {losses[0]:.4f} -> {losses[-1]:.4f} ({ratio:.1f}x)")


def test_18_fisher_nullspace_continual_guard():
    dev = _device()
    torch.manual_seed(18)
    d = 128
    Q_full, _ = torch.linalg.qr(torch.randn(d, d, device=dev))
    V_A = Q_full[:, :16]   # Task A lives in 16D subspace
    V_B = Q_full[:, 16:32] # Task B lives in orthogonal 16D subspace

    x_A = torch.randn(128, 16, device=dev) @ V_A.T
    y_A = torch.sin(x_A @ torch.randn(d, 32, device=dev) * 0.5)
    x_B = (torch.randn(128, 16, device=dev) @ V_B.T) + 0.2 * (torch.randn(128, 16, device=dev) @ V_A.T)
    y_B = torch.sin(x_B @ torch.randn(d, 32, device=dev) * 0.5)

    def make_net():
        return nn.Sequential(nn.Linear(d, 128, bias=False), nn.Tanh(), nn.Linear(128, 32, bias=False)).to(dev)

    base = make_net()
    opt_a = torch.optim.AdamW(base.parameters(), lr=1e-2)
    for _ in range(120):
        opt_a.zero_grad()
        (base(x_A) - y_A).pow(2).mean().backward()
        opt_a.step()

    with torch.no_grad():
        loss_a_init = (base(x_A) - y_A).pow(2).mean().item()

    # Clone into guarded vs unguarded
    import copy
    net_free = copy.deepcopy(base)
    net_guard = copy.deepcopy(base)

    guard = FisherNullSpaceGuard(rank=16)
    guard.calibrate(net_guard, [x_A])

    opt_free = torch.optim.SGD(net_free.parameters(), lr=0.5, momentum=0.9)
    opt_guard = torch.optim.SGD(net_guard.parameters(), lr=0.5, momentum=0.9)

    for _ in range(250):
        opt_free.zero_grad()
        (net_free(x_B) - y_B).pow(2).mean().backward()
        opt_free.step()

        opt_guard.zero_grad()
        (net_guard(x_B) - y_B).pow(2).mean().backward()
        guard.apply_to_model_(net_guard)
        opt_guard.step()

    with torch.no_grad():
        forget_free = (net_free(x_A) - y_A).pow(2).mean().item() - loss_a_init
        forget_guard = (net_guard(x_A) - y_A).pow(2).mean().item() - loss_a_init
        loss_b_init = (base(x_B) - y_B).pow(2).mean().item()
        loss_b_guard = (net_guard(x_B) - y_B).pow(2).mean().item()

    assert loss_b_init / max(loss_b_guard, 1e-8) > 5.0, f"Task B did not learn enough: {loss_b_init:.4f} -> {loss_b_guard:.4f}"
    assert forget_free > 0.01, f"Expected non-trivial unconstrained forgetting, got {forget_free:.5f}"
    assert forget_free / max(abs(forget_guard), 1e-6) > 3.0, (
        f"Fisher guard did not protect Task A: free={forget_free:.5f}, guard={forget_guard:.5f}"
    )
    print(f"[PASS] Test 18 (Fisher Null-Space Guard): Task B {loss_b_init:.4f}->{loss_b_guard:.4f}, Task A forget {forget_free:.5f} vs {forget_guard:.5f}")


def test_19_spectral_mdl_regularizer():
    dev = _device()
    torch.manual_seed(19)
    model = nn.Sequential(nn.Linear(128, 128), nn.GELU(), nn.Linear(128, 64)).to(dev)
    replace_linear_with_monarch(model, min_dim=64, compute_dtype=torch.float32)
    mdl = SpectralMDLRegularizer(weight=1e-2)
    opt = MonarchOptimizer(model, lr=1e-2, mode="cautious_adam")
    x = torch.randn(32, 128, device=dev)

    p0 = mdl(model).item()
    for _ in range(30):
        opt.zero_grad()
        loss = model(x).pow(2).mean() * 0.01 + mdl(model)
        loss.backward()
        opt.step()
    p1 = mdl(model).item()
    assert torch.isfinite(torch.tensor(p1)) and p1 < p0 * 0.5, f"MDL penalty did not shrink: {p0:.4f} -> {p1:.4f}"
    print(f"[PASS] Test 19 (SpectralMDLRegularizer): variational Schatten-1 shrunk {p0:.4f} -> {p1:.4f}")


def test_20_monarch_cautious_and_polar_convergence():
    dev = _device()
    for mode, lr in [("cautious_adam", 5e-3), ("polar_adam", 3e-3)]:
        torch.manual_seed(42)
        x = torch.randn(64, 128, device=dev)
        true_w = torch.randn(64, 128, device=dev) * 0.1
        y_target = x @ true_w.T

        model = nn.Sequential(nn.Linear(128, 128), nn.GELU(), nn.Linear(128, 64)).to(dev)
        replace_linear_with_monarch(model, min_dim=64, compute_dtype=torch.bfloat16)
        opt = MonarchOptimizer(model, lr=lr, mode=mode, weight_decay=0.0)

        losses = []
        for _ in range(100):
            opt.zero_grad()
            loss = (model(x).float() - y_target).pow(2).mean()
            loss.backward()
            opt.step()
            assert torch.isfinite(loss)
            losses.append(loss.item())

        ratio = losses[0] / max(losses[-1], 1e-12)
        assert ratio > 50.0, f"Monarch ({mode}) did not converge enough: {losses[0]:.4f} -> {losses[-1]:.4f}"
        print(f"[PASS] Test 20 (Monarch {mode}): loss converged {losses[0]:.4f} -> {losses[-1]:.4f} ({ratio:.1f}x)")


if __name__ == "__main__":
    test_1_forward_matches_linear()
    test_2_backward_dx_dbias_match()
    test_3_zero_mat_projected_grad_matches_explicit()
    test_4_implicit_power_iteration_matches_explicit()
    test_5_cholesky_qr2_orthogonality_and_fallback()
    test_6_polar_subspace_equivariance_theorem()
    test_7_zero_materialization_weight_grad_is_none()
    test_8_gradient_accumulation_equivalence()
    test_9_convergence_adam_and_muon()
    test_10_lazy_merge_forward_backward_exact()
    test_11_merge_delta_into_base_equivalence()
    test_12_batched_polar_express()
    test_13_rayleigh_ritz_and_importance_sampling()
    test_14_v2_lazy_merge_convergence()
    test_15_monarch_reconstruction_fullrank_and_variance()
    test_16_cross_layer_spectral_bridge()
    test_17_v3_direct_bf16_carry_and_token_gate()
    test_18_fisher_nullspace_continual_guard()
    test_19_spectral_mdl_regularizer()
    test_20_monarch_cautious_and_polar_convergence()
    print("\nALL 20 MATHEMATICAL & NUMERICAL TESTS PASSED!")
