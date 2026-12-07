"""GPU-native, SVD-free numerical linear algebra primitives for FlashFactor v2."""

from __future__ import annotations

from typing import Optional, Tuple, Union

import torch

# 4-step minimax Polar Express quintic coefficients verified over sigma in [0.02, 1.0]:
# achieves |sigma - 1| <= 0.0079 in BF16 (vs 0.3201 for 5-step fixed Muon).
POLAR_EXPRESS_4_COEFFS: Tuple[Tuple[float, float, float], ...] = (
    (3.5401, -4.8863, 1.9492),
    (3.2518, -4.8943, 1.9669),
    (2.6008, -4.4910, 2.5005),
    (2.8248, -4.1372, 2.6222),
)

_FIXED_MUON_COEFFS: Tuple[float, float, float] = (3.4445, -4.7750, 2.0315)


def cholesky_qr2(Y: torch.Tensor, eps: float = 1e-6) -> Optional[torch.Tensor]:
    """Orthonormalize columns of a tall-skinny matrix Y (m x r, m >= r) via Shifted Cholesky-QR2/3.

    Runs in FP32 using two passes of Cholesky factorization + triangular solve (plus a
    conditional 3rd pass for severely ill-conditioned spectra), falling back to reduced
    QR only if the Gram matrix is numerically singular.
    """
    if Y.ndim != 2:
        raise ValueError(f"cholesky_qr2 expects a 2D tensor, got shape {tuple(Y.shape)}")

    m, r = Y.shape
    if m < r:
        raise ValueError(f"cholesky_qr2 requires m >= r, got shape {(m, r)}")

    Y_fp32 = Y.float()
    norm = torch.linalg.vector_norm(Y_fp32)
    if not torch.isfinite(norm) or norm.item() < 1e-12:
        return None

    Y_scaled = Y_fp32 / norm

    G1 = Y_scaled.T @ Y_scaled
    trace_avg = torch.trace(G1).clamp(min=1e-12) / max(r, 1)
    G1.diagonal().add_(eps * trace_avg)

    L1, info1 = torch.linalg.cholesky_ex(G1)
    if int(info1.item()) != 0:
        Q, _ = torch.linalg.qr(Y_scaled, mode="reduced")
        return Q if torch.isfinite(Q).all() else None

    Q1 = torch.linalg.solve_triangular(L1.T, Y_scaled, upper=True, left=False)

    G2 = Q1.T @ Q1
    L2, info2 = torch.linalg.cholesky_ex(G2)
    if int(info2.item()) != 0:
        Q, _ = torch.linalg.qr(Q1, mode="reduced")
        return Q if torch.isfinite(Q).all() else None

    Q2 = torch.linalg.solve_triangular(L2.T, Q1, upper=True, left=False)
    if not torch.isfinite(Q2).all():
        Q, _ = torch.linalg.qr(Y_scaled, mode="reduced")
        return Q if torch.isfinite(Q).all() else None

    diag1 = L1.diagonal()
    if diag1.min() < 1e-2 * diag1.max():
        G3 = Q2.T @ Q2
        L3, info3 = torch.linalg.cholesky_ex(G3)
        if int(info3.item()) == 0:
            Q3 = torch.linalg.solve_triangular(L3.T, Q2, upper=True, left=False)
            if torch.isfinite(Q3).all():
                return Q3
        Q, _ = torch.linalg.qr(Q2, mode="reduced")
        return Q if torch.isfinite(Q).all() else None

    return Q2


def newton_schulz_polar(
    M: torch.Tensor,
    steps: int = 5,
    dtype: torch.dtype = torch.bfloat16,
    polar_express: bool = False,
) -> torch.Tensor:
    """Compute approximate polar factor U V^T of a 2D matrix M with zero CPU-GPU sync."""
    if M.ndim != 2:
        raise ValueError(f"newton_schulz_polar expects 2D tensor, got shape {tuple(M.shape)}")

    X = M.to(dtype=dtype)
    transposed = X.shape[0] > X.shape[1]
    if transposed:
        X = X.T

    X = X / X.norm().clamp(min=1e-7)
    if polar_express:
        sched = POLAR_EXPRESS_4_COEFFS[:steps] if steps <= 4 else POLAR_EXPRESS_4_COEFFS + (_FIXED_MUON_COEFFS,) * (steps - 4)
    else:
        sched = (_FIXED_MUON_COEFFS,) * steps

    for a, b, c in sched:
        A = X @ X.T
        B = torch.addmm(A, A, A, beta=b, alpha=c)
        X = torch.addmm(X, B, X, beta=a, alpha=1.0)

    return X.T if transposed else X


def batched_polar_express(
    M_batch: torch.Tensor,
    steps: int = 4,
    dtype: torch.dtype = torch.bfloat16,
    polar_express: bool = True,
) -> torch.Tensor:
    """Compute approximate polar factors for a batch of K matrices (K, m, n) via 3D bmm/baddbmm.

    Runs all K orthogonalizations in parallel across GPU SMs with zero CPU-GPU sync.
    """
    if M_batch.ndim != 3:
        raise ValueError(f"batched_polar_express expects 3D tensor (K, m, n), got {tuple(M_batch.shape)}")

    X = M_batch.to(dtype=dtype)
    transposed = X.shape[1] > X.shape[2]
    if transposed:
        X = X.transpose(1, 2)

    norms = X.flatten(1).norm(dim=1).clamp(min=1e-7).view(-1, 1, 1)
    X = X / norms

    if polar_express:
        sched = POLAR_EXPRESS_4_COEFFS[:steps] if steps <= 4 else POLAR_EXPRESS_4_COEFFS + (_FIXED_MUON_COEFFS,) * (steps - 4)
    else:
        sched = (_FIXED_MUON_COEFFS,) * steps

    for a, b, c in sched:
        A = torch.bmm(X, X.transpose(1, 2))
        B = torch.baddbmm(A, A, A, beta=b, alpha=c)
        X = torch.baddbmm(X, B, X, beta=a, alpha=1.0)

    return X.transpose(1, 2) if transposed else X


@torch.no_grad()
def _project_grad(
    x_2d: torch.Tensor,
    dy_2d: torch.Tensor,
    Q_comp: torch.Tensor,
    side: str,
) -> torch.Tensor:
    if side == "left":
        return ((dy_2d @ Q_comp).T @ x_2d).float()
    return (dy_2d.T @ (x_2d @ Q_comp)).float()


@torch.no_grad()
def _rayleigh_ritz_sort(
    Q: torch.Tensor,
    R_fp32: torch.Tensor,
    side: str,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sort columns of Q descending by singular value via tiny (r x r) Rayleigh-Ritz eigh."""
    if side == "left":
        # R_fp32: (r, d_in) -> Gram S = R R^T (r x r)
        S = R_fp32 @ R_fp32.T
        _, eigvecs = torch.linalg.eigh(S)
        V_desc = eigvecs.flip(dims=(1,))
        Q_sorted = Q @ V_desc
        R_sorted = V_desc.T @ R_fp32
    else:
        # R_fp32: (d_out, r) -> Gram S = R^T R (r x r)
        S = R_fp32.T @ R_fp32
        _, eigvecs = torch.linalg.eigh(S)
        V_desc = eigvecs.flip(dims=(1,))
        Q_sorted = Q @ V_desc
        R_sorted = R_fp32 @ V_desc
    return Q_sorted, R_sorted


@torch.no_grad()
def implicit_subspace_step(
    x_2d: torch.Tensor,
    dy_2d: torch.Tensor,
    basis: torch.Tensor,
    side: str,
    explore_k: int = 0,
    n_power_iters: int = 1,
    spectral_sort: bool = True,
    sample_ratio: float = 1.0,
    return_proj_grad: bool = False,
) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
    """Warm-started implicit Block-Krylov subspace tracking without materializing G = dY^T @ X.

    Features:
      - Length-Squared Importance Sampling (Moonshot #7) when sample_ratio < 1.0:
        selects top rows by exact rank-1 gradient Frobenius norm ||dy_i||_2 * ||x_i||_2.
      - Rayleigh-Ritz spectral sorting descending by singular value so explore_k drops
        only the weakest tail directions on the next refresh.
      - Optional return_proj_grad=True reuses R computed during sorting when sample_ratio == 1.0,
        or computes unbiased full-batch R in the sorted basis when subsampled.
    """
    r = basis.shape[1]
    if explore_k > 0 and explore_k < r:
        keep = r - explore_k
        probes = torch.randn(
            basis.shape[0],
            explore_k,
            device=basis.device,
            dtype=basis.dtype,
        )
        probes = probes / probes.norm(dim=0, keepdim=True).clamp(min=1e-8)
        cand = torch.cat([basis[:, :keep], probes], dim=1)
    else:
        cand = basis

    N = x_2d.shape[0]
    subsampled = False
    if sample_ratio < 1.0 and N >= 256:
        k_tok = max(min(N, max(128, 2 * r)), int(N * sample_ratio))
        if k_tok < N:
            scores = dy_2d.float().norm(dim=1) * x_2d.float().norm(dim=1)
            idx = torch.topk(scores, k_tok, sorted=False).indices
            x_sub = x_2d[idx]
            dy_sub = dy_2d[idx]
            subsampled = True
        else:
            x_sub, dy_sub = x_2d, dy_2d
    else:
        x_sub, dy_sub = x_2d, dy_2d

    comp_dtype = x_2d.dtype
    B = cand.to(dtype=comp_dtype)

    Q_final = None
    for it in range(max(1, n_power_iters)):
        if side == "left":
            Z = x_sub.T @ (dy_sub @ B)
            Y_new = dy_sub.T @ (x_sub @ Z)
        elif side == "right":
            Z = dy_sub.T @ (x_sub @ B)
            Y_new = x_sub.T @ (dy_sub @ Z)
        else:
            raise ValueError(f"Unknown projection side: {side!r}")

        Q_cur = cholesky_qr2(Y_new)
        if Q_cur is None:
            Q_final = basis
            break
        Q_final = Q_cur
        if it < n_power_iters - 1:
            B = Q_cur.to(dtype=comp_dtype)

    if Q_final is None:
        Q_final = basis

    if not spectral_sort and not return_proj_grad:
        return Q_final

    Q_comp = Q_final.to(dtype=comp_dtype)
    if spectral_sort:
        R_for_sort = _project_grad(x_sub, dy_sub, Q_comp, side)
        Q_final, R_sorted = _rayleigh_ritz_sort(Q_final, R_for_sort, side)
        if return_proj_grad:
            if subsampled:
                R_full = _project_grad(x_2d, dy_2d, Q_final.to(dtype=comp_dtype), side)
                return Q_final, R_full
            return Q_final, R_sorted
        return Q_final

    # spectral_sort=False, return_proj_grad=True
    R_full = _project_grad(x_2d, dy_2d, Q_comp, side)
    return Q_final, R_full
