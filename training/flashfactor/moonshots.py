"""Moonshot #4 (Fisher Null-Space Continual Guard) & Moonshot #8 (Variational Schatten-1 MDL)."""

from __future__ import annotations

from typing import Dict, List, Optional

import torch
import torch.nn as nn

from .monarch import MonarchFactorLinear
from .primitives import cholesky_qr2


class FisherNullSpaceGuard:
    """Continual / Post-Training subspace protector (Moonshot #4).

    Tracks the top-k input activation eigenspace U_core (d_in x k) of each linear/Monarch
    layer using GPU-native Cholesky-QR2 (zero SVD), then projects downstream Task B gradients
    into the Fisher-orthogonal complement (I - U_core U_core^T) to prevent forgetting Task A.
    """

    def __init__(self, rank: int = 16) -> None:
        self.rank = rank
        self.cores: Dict[nn.Module, torch.Tensor] = {}

    @torch.no_grad()
    def calibrate(
        self,
        model: nn.Module,
        calib_batches: List[torch.Tensor],
        target_modules: Optional[List[nn.Module]] = None,
    ) -> int:
        if target_modules is None:
            target_modules = [
                m for m in model.modules() if isinstance(m, (nn.Linear, MonarchFactorLinear))
            ]

        activations: Dict[nn.Module, List[torch.Tensor]] = {m: [] for m in target_modules}
        hooks = []

        def _make_hook(mod: nn.Module):
            def _hook(_mod, inp, _out):
                x = inp[0].detach().reshape(-1, inp[0].shape[-1]).float()
                activations[mod].append(x)
            return _hook

        for m in target_modules:
            hooks.append(m.register_forward_hook(_make_hook(m)))

        was_training = model.training
        model.eval()
        try:
            for batch in calib_batches:
                model(batch)
        finally:
            for h in hooks:
                h.remove()
            if was_training:
                model.train()

        installed = 0
        for m, xs in activations.items():
            if not xs:
                continue
            X = torch.cat(xs, dim=0)  # (N, d_in)
            if isinstance(m, MonarchFactorLinear):
                # Calibrate exact orthonormal basis per input block (b1, n1, k_blk)
                X_blk = X.view(X.shape[0], m.b1, m.n1).transpose(0, 1)  # (b1, N, n1)
                k_blk = min(max(1, self.rank // m.b1), m.n1, X.shape[0])
                U_blocks = []
                for b in range(m.b1):
                    Xb = X_blk[b]
                    Qb = cholesky_qr2(torch.randn(m.n1, k_blk, device=X.device, dtype=torch.float32))
                    if Qb is None:
                        Qb = torch.eye(m.n1, k_blk, device=X.device, dtype=torch.float32)
                    for _ in range(2):
                        Qn = cholesky_qr2(Xb.T @ (Xb @ Qb))
                        if Qn is None:
                            break
                        Qb = Qn
                    U_blocks.append(Qb)
                self.cores[m] = torch.stack(U_blocks, dim=0)  # (b1, n1, k_blk)
                installed += 1
                continue

            d_in = X.shape[1]
            k = min(self.rank, d_in, X.shape[0])
            if k <= 0:
                continue
            # 2-step randomized subspace iteration via Cholesky-QR2 (zero SVD)
            Q = cholesky_qr2(torch.randn(d_in, k, device=X.device, dtype=torch.float32))
            if Q is None:
                continue
            for _ in range(2):
                Y = X.T @ (X @ Q)
                Q_next = cholesky_qr2(Y)
                if Q_next is None:
                    break
                Q = Q_next
            self.cores[m] = Q
            installed += 1
        return installed

    @torch.no_grad()
    def project_grad_(self, module: nn.Module, grad: torch.Tensor) -> torch.Tensor:
        """Project weight gradient (out x in) into (I - U_core U_core^T) along input dimension."""
        U = self.cores.get(module)
        if U is None:
            return grad
        U_d = U.to(dtype=grad.dtype)
        # g_proj = g - (g @ U) @ U^T
        proj = grad @ U_d
        grad.addmm_(proj, U_d.T, beta=1.0, alpha=-1.0)
        return grad

    @torch.no_grad()
    def apply_to_model_(self, model: nn.Module) -> int:
        """Project gradients of all calibrated modules in-place after backward()."""
        projected = 0
        for m, U in self.cores.items():
            if isinstance(m, nn.Linear) and m.weight.grad is not None:
                self.project_grad_(m, m.weight.grad)
                projected += 1
            elif isinstance(m, MonarchFactorLinear) and m.w1.grad is not None:
                U_blk = U.to(dtype=m.w1.grad.dtype)  # (b1, n1, k_blk)
                coeff = torch.bmm(U_blk.transpose(1, 2), m.w1.grad)  # (b1, k_blk, b2*c)
                m.w1.grad.sub_(torch.bmm(U_blk, coeff))
                projected += 1
        return projected


class SpectralMDLRegularizer(nn.Module):
    """Variational Schatten-1 (nuclear norm) MDL penalty for Monarch factors (Moonshot #8).

    Uses the exact variational identity:
        ||W||_* = min_{W = A B} 0.5 * (||A||_F^2 + ||B||_F^2)
    which runs in O(nnz) time with zero SVD and drives redundant block singular modes to zero.
    """

    def __init__(self, weight: float = 1e-4) -> None:
        super().__init__()
        self.weight = weight

    def forward(self, model: nn.Module) -> torch.Tensor:
        penalties = []
        for m in model.modules():
            if isinstance(m, MonarchFactorLinear):
                penalties.append(0.5 * (m.w1.pow(2).sum() + m.w2.pow(2).sum()))
        if not penalties:
            p0 = next(model.parameters(), None)
            dev = p0.device if p0 is not None else torch.device("cpu")
            return torch.zeros((), device=dev)
        return self.weight * torch.stack(penalties).sum()
