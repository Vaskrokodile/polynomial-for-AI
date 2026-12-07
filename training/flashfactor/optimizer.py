"""Unified FlashFactor v1/v2/v3 Optimizer: Zero-Sync Clipping, DirectBF16 Carry, 3D Polar Express."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Dict, Iterable, List, Literal, Optional, Tuple

import torch
import torch.nn as nn

from .linear import FlashFactorLinear
from .primitives import batched_polar_express


def _cautious_scale(updates: List[torch.Tensor], grads: List[torch.Tensor]) -> List[torch.Tensor]:
    """Vectorized 3D cautious masking across an entire bucket in 3 GPU ops."""
    U_stack = torch.stack(updates, dim=0)
    G_stack = torch.stack(grads, dim=0)
    mask = (U_stack * G_stack > 0).float()
    denom = mask.mean(dim=(1, 2), keepdim=True).clamp(min=1e-3)
    U_stack.mul_(mask / denom)
    return list(U_stack.unbind(0))


class FlashFactorOptimizer:
    """Optimizer driving FlashFactorLinear modules (v1, v2 Lazy-Merge, v3 DirectBF16 + Carry).

    v3 upgrades:
      - Zero-sync pure-GPU 0D-scalar gradient clipping (no `.item()` stream stalls).
      - Vectorized 3D bucketed cautious masking.
      - DirectBF16 error-feedback residual carry eliminating BF16 underflow on native BF16 weights.
    """

    def __init__(
        self,
        model_or_modules: nn.Module | Iterable[FlashFactorLinear],
        other_params: Optional[Iterable[nn.Parameter]] = None,
        lr: float = 1e-3,
        other_lr: Optional[float] = None,
        mode: Literal["adam", "muon"] = "muon",
        weight_decay: float = 0.01,
        betas: Tuple[float, float] = (0.9, 0.999),
        muon_momentum: float = 0.95,
        muon_nesterov: bool = True,
        ns_steps: Optional[int] = None,
        polar_express: bool = True,
        muon_lr_scale: float = 0.2,
        update_proj_gap: int = 100,
        grad_clip: Optional[float] = 1.0,
        eps: float = 1e-8,
        rotate_moments: bool = True,
        cautious: bool = False,
    ) -> None:
        if mode not in ("adam", "muon"):
            raise ValueError(f"mode must be 'adam' or 'muon', got {mode!r}")

        if isinstance(model_or_modules, nn.Module):
            self.ff_modules: List[FlashFactorLinear] = [
                m for m in model_or_modules.modules() if isinstance(m, FlashFactorLinear)
            ]
            if other_params is None:
                other_params_list = [p for p in model_or_modules.parameters() if p.requires_grad]
            else:
                other_params_list = [p for p in other_params if p.requires_grad]
        else:
            self.ff_modules = list(model_or_modules)
            other_params_list = [p for p in (other_params or []) if p.requires_grad]

        self.other_params: List[nn.Parameter] = other_params_list
        self.lr = lr
        self.other_lr = lr if other_lr is None else other_lr
        self.mode = mode
        self.weight_decay = weight_decay
        self.betas = betas
        self.muon_momentum = muon_momentum
        self.muon_nesterov = muon_nesterov
        self.polar_express = polar_express
        self.ns_steps = (4 if polar_express else 5) if ns_steps is None else ns_steps
        self.muon_lr_scale = muon_lr_scale
        self.update_proj_gap = max(1, update_proj_gap)
        self.grad_clip = grad_clip
        self.eps = eps
        self.rotate_moments = rotate_moments
        self.cautious = cautious

        self.step_count = 0
        self.state: Dict[FlashFactorLinear, Dict[str, torch.Tensor]] = {}

        buckets: Dict[Tuple[str, int, int, int, bool, bool], List[FlashFactorLinear]] = defaultdict(list)
        for m in self.ff_modules:
            key = (m.side, m.out_features, m.in_features, m.rank, m.lazy_merge, m.direct_bf16)
            buckets[key].append(m)
        self._buckets: Dict[Tuple[str, int, int, int, bool, bool], List[FlashFactorLinear]] = dict(buckets)

        if self.other_params:
            use_fused = all(p.is_cuda for p in self.other_params)
            self.other_optimizer = torch.optim.AdamW(
                self.other_params,
                lr=self.other_lr,
                betas=betas,
                eps=eps,
                weight_decay=weight_decay,
                fused=use_fused,
            )
        else:
            self.other_optimizer = None

        self._schedule_refresh(force=True)

    def _schedule_refresh(self, force: bool = False) -> None:
        should = force or ((self.step_count + 1) % self.update_proj_gap == 0)
        for m in self.ff_modules:
            m._should_refresh = should

    def set_lr(self, lr: float, other_lr: Optional[float] = None) -> None:
        self.lr = lr
        if other_lr is not None:
            self.other_lr = other_lr
        if self.other_optimizer is not None:
            for pg in self.other_optimizer.param_groups:
                pg["lr"] = self.other_lr

    def zero_grad(self, set_to_none: bool = True) -> None:
        for m in self.ff_modules:
            m._proj_grad = None
        if self.other_optimizer is not None:
            self.other_optimizer.zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def _clip_gradients(self) -> None:
        """Zero-sync pure-GPU global gradient clipping using 0D GPU scalar tensor."""
        if self.grad_clip is None or self.grad_clip <= 0:
            return

        sq_norms = []
        ff_grads = [m._proj_grad for m in self.ff_modules if m._proj_grad is not None]
        if ff_grads:
            norms = torch._foreach_norm(ff_grads)
            sq_norms.extend(n * n for n in norms)

        other_grads = [p.grad for p in self.other_params if p.grad is not None]
        if other_grads:
            norms = torch._foreach_norm(other_grads)
            sq_norms.extend(n * n for n in norms)

        if not sq_norms:
            return

        total_norm = torch.sqrt(sum(sq_norms))
        clip_scale = torch.clamp(self.grad_clip / (total_norm + 1e-6), max=1.0)
        if ff_grads:
            torch._foreach_mul_(ff_grads, clip_scale)
        if other_grads:
            torch._foreach_mul_(other_grads, clip_scale)

    @torch.no_grad()
    def _rotate_and_merge_if_needed(self, m: FlashFactorLinear, st: Dict[str, torch.Tensor]) -> None:
        if m._pending_basis is None:
            return

        if m.lazy_merge:
            m.merge_delta_into_base()

        new_basis = m._pending_basis
        if self.rotate_moments and st:
            M = new_basis.T @ m.basis
            if self.mode == "adam":
                if "exp_avg" in st:
                    if m.side == "left":
                        st["exp_avg"] = M @ st["exp_avg"]
                        st["exp_avg_sq"] = (M * M) @ st["exp_avg_sq"]
                    else:
                        st["exp_avg"] = st["exp_avg"] @ M.T
                        st["exp_avg_sq"] = st["exp_avg_sq"] @ (M * M).T
            else:
                if "momentum_buf" in st:
                    if m.side == "left":
                        st["momentum_buf"] = M @ st["momentum_buf"]
                    else:
                        st["momentum_buf"] = st["momentum_buf"] @ M.T

            if "carry" in st:
                if m.side == "left":
                    st["carry"] = M @ st["carry"]
                else:
                    st["carry"] = st["carry"] @ M.T

        m.basis.copy_(new_basis)
        if m.basis_comp is not None:
            m.basis_comp.copy_(m.basis.to(dtype=m.basis_comp.dtype))
        m._pending_basis = None

    @torch.no_grad()
    def step(self) -> None:
        self.step_count += 1
        self._clip_gradients()

        if self.other_optimizer is not None:
            for pg in self.other_optimizer.param_groups:
                pg["lr"] = self.other_lr
            self.other_optimizer.step()

        beta1, beta2 = self.betas
        bc1 = 1.0 - beta1**self.step_count
        bc2 = 1.0 - beta2**self.step_count

        for (side, out_f, in_f, _rank, lazy_merge, direct_bf16), modules in self._buckets.items():
            active = [m for m in modules if m._proj_grad is not None]
            if not active:
                continue

            for m in active:
                st = self.state.setdefault(m, {})
                self._rotate_and_merge_if_needed(m, st)

            grads = [m._proj_grad for m in active]

            # Decoupled weight decay
            if self.weight_decay > 0.0:
                decay = 1.0 - self.lr * self.weight_decay
                if lazy_merge:
                    nz_deltas = []
                    for m in active:
                        m._base_scale *= decay
                        if m._delta_nonzero:
                            nz_deltas.append(m.delta)
                    if nz_deltas:
                        torch._foreach_mul_(nz_deltas, decay)
                else:
                    torch._foreach_mul_([m.weight for m in active], decay)

            if self.mode == "adam":
                ms: List[torch.Tensor] = []
                vs: List[torch.Tensor] = []
                for m, g in zip(active, grads):
                    st = self.state[m]
                    if "exp_avg" not in st:
                        st["exp_avg"] = torch.zeros_like(g)
                        st["exp_avg_sq"] = torch.zeros_like(g)
                    ms.append(st["exp_avg"])
                    vs.append(st["exp_avg_sq"])

                torch._foreach_mul_(ms, beta1)
                torch._foreach_add_(ms, grads, alpha=1.0 - beta1)
                torch._foreach_mul_(vs, beta2)
                torch._foreach_addcmul_(vs, grads, grads, value=1.0 - beta2)

                denoms = torch._foreach_div(vs, bc2)
                torch._foreach_sqrt_(denoms)
                torch._foreach_add_(denoms, self.eps)
                updates = torch._foreach_div(ms, denoms)
                torch._foreach_div_(updates, bc1)
                if self.cautious:
                    updates = _cautious_scale(updates, grads)
                step_alpha = -self.lr
            else:
                bufs: List[torch.Tensor] = []
                for m, g in zip(active, grads):
                    st = self.state[m]
                    if "momentum_buf" not in st:
                        st["momentum_buf"] = torch.zeros_like(g)
                    bufs.append(st["momentum_buf"])

                torch._foreach_mul_(bufs, self.muon_momentum)
                torch._foreach_add_(bufs, grads)
                g_effs = (
                    torch._foreach_add(grads, bufs, alpha=self.muon_momentum)
                    if self.muon_nesterov
                    else bufs
                )

                if side == "right":
                    M_stack = torch.stack([g.T for g in g_effs], dim=0)
                    P_stack = batched_polar_express(
                        M_stack, steps=self.ns_steps, polar_express=self.polar_express
                    ).float()
                    updates = [p.T for p in P_stack.unbind(0)]
                else:
                    M_stack = torch.stack(g_effs, dim=0)
                    P_stack = batched_polar_express(
                        M_stack, steps=self.ns_steps, polar_express=self.polar_express
                    ).float()
                    updates = list(P_stack.unbind(0))

                if self.cautious:
                    updates = _cautious_scale(updates, grads)

                scale = self.muon_lr_scale * math.sqrt(max(out_f, in_f))
                step_alpha = -self.lr * scale

            if lazy_merge:
                deltas = [m.delta for m in active]
                delta_comps = [m.delta_comp for m in active]
                torch._foreach_add_(deltas, updates, alpha=step_alpha)
                for m, d, dc in zip(active, deltas, delta_comps):
                    dc.copy_(d.to(dtype=dc.dtype))
                    m._delta_nonzero = True
            elif direct_bf16:
                # Subspace Error-Feedback Carry + BF16 Tensor-Core addmm_
                carries: List[torch.Tensor] = []
                for m, g in zip(active, grads):
                    st = self.state[m]
                    if "carry" not in st:
                        st["carry"] = torch.zeros_like(g)
                    carries.append(st["carry"])
                torch._foreach_add_(carries, updates, alpha=step_alpha)
                w_dtype = active[0].weight.dtype
                steps_comp = [c.to(dtype=w_dtype) for c in carries]
                torch._foreach_sub_(carries, [s.float() for s in steps_comp])
                for m, step_comp in zip(active, steps_comp):
                    if side == "left":
                        m.weight.addmm_(m.basis_comp, step_comp)
                    else:
                        m.weight.addmm_(step_comp, m.basis_comp.T)
            else:
                for m, delta_R in zip(active, updates):
                    if side == "left":
                        m.weight.addmm_(m.basis, delta_R, beta=1.0, alpha=step_alpha)
                    else:
                        m.weight.addmm_(delta_R, m.basis.T, beta=1.0, alpha=step_alpha)

            for m in active:
                m._proj_grad = None

        self._schedule_refresh(force=False)
