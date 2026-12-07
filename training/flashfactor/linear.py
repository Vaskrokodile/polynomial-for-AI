"""Zero-materialization FlashFactorLinear layer (v1 + v2 Lazy-Merge + v3 DirectBF16)."""

from __future__ import annotations

from typing import Iterable, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .primitives import cholesky_qr2, implicit_subspace_step


def _resolve_compute_dtype(x: torch.Tensor, requested: Optional[torch.dtype]) -> torch.dtype:
    if requested is not None:
        return requested
    if x.is_cuda and torch.is_autocast_enabled("cuda"):
        return torch.get_autocast_dtype("cuda")
    if x.is_cuda and x.dtype == torch.float32:
        return torch.bfloat16
    return x.dtype


class FlashFactorLinearFn(torch.autograd.Function):
    """Custom autograd function computing projected weight gradients without forming dY^T @ X."""

    @staticmethod
    def forward(
        ctx,
        x: torch.Tensor,
        _anchor: Optional[torch.Tensor],
        bias: Optional[torch.Tensor],
        module: "FlashFactorLinear",
    ) -> torch.Tensor:
        comp_dtype = _resolve_compute_dtype(x, module.compute_dtype)
        x_2d = x.reshape(-1, module.in_features).to(dtype=comp_dtype)
        w_comp = module.weight if module.weight.dtype == comp_dtype else module.weight.to(dtype=comp_dtype)
        b_comp = (
            bias if (bias is not None and bias.dtype == comp_dtype)
            else (bias.to(dtype=comp_dtype) if bias is not None else None)
        )

        ctx.module = module
        ctx.x_shape = x.shape
        ctx.x_dtype = x.dtype
        ctx.has_bias = bias is not None
        ctx.bias_dtype = bias.dtype if bias is not None else None
        ctx.need_dx = ctx.needs_input_grad[0]
        ctx.need_db = bias is not None and ctx.needs_input_grad[2]

        if not module.lazy_merge:
            y_2d = F.linear(x_2d, w_comp, b_comp)
            ctx.save_for_backward(x_2d, w_comp)
            return y_2d.view(*x.shape[:-1], module.out_features)

        # Lazy-Merge Dual-Precision forward: W_eff = base_scale * W_base + P @ Delta (or Delta @ Q^T)
        scale = module._base_scale
        delta_nz = module._delta_nonzero
        basis_comp = (
            module.basis_comp if module.basis_comp.dtype == comp_dtype
            else module.basis_comp.to(dtype=comp_dtype)
        )
        delta_comp = (
            module.delta_comp if module.delta_comp.dtype == comp_dtype
            else module.delta_comp.to(dtype=comp_dtype)
        )

        y_2d = F.linear(x_2d, w_comp)
        if scale != 1.0:
            y_2d.mul_(scale)

        if module.side == "left":
            if delta_nz:
                y_2d.addmm_(x_2d @ delta_comp.T, basis_comp.T)
            if b_comp is not None:
                y_2d.add_(b_comp)
            ctx.save_for_backward(x_2d, w_comp, basis_comp, delta_comp)
        else:
            H = x_2d @ basis_comp
            if delta_nz:
                y_2d.addmm_(H, delta_comp.T)
            if b_comp is not None:
                y_2d.add_(b_comp)
            ctx.save_for_backward(x_2d, w_comp, basis_comp, delta_comp, H)

        ctx.base_scale = scale
        ctx.delta_nonzero = delta_nz
        return y_2d.view(*x.shape[:-1], module.out_features)

    @staticmethod
    def backward(ctx, dy: torch.Tensor):
        module: FlashFactorLinear = ctx.module
        saved = ctx.saved_tensors
        x_2d = saved[0]
        w_comp = saved[1]
        comp_dtype = w_comp.dtype
        dy_2d = dy.reshape(-1, module.out_features).to(dtype=comp_dtype)

        db = dy_2d.sum(dim=0).to(dtype=ctx.bias_dtype) if ctx.need_db else None

        if not module.lazy_merge:
            dx = (dy_2d @ w_comp).to(dtype=ctx.x_dtype).view(ctx.x_shape) if ctx.need_dx else None
            with torch.no_grad():
                if module._should_refresh:
                    new_basis, R_fp32 = implicit_subspace_step(
                        x_2d=x_2d,
                        dy_2d=dy_2d,
                        basis=module.basis,
                        side=module.side,
                        explore_k=module.explore_k,
                        n_power_iters=module.n_power_iters,
                        spectral_sort=module.spectral_sort,
                        sample_ratio=module.refresh_sample_ratio,
                        return_proj_grad=True,
                    )
                    module._pending_basis = new_basis
                    module._should_refresh = False
                else:
                    if module._pending_basis is not None:
                        B_comp = module._pending_basis.to(dtype=comp_dtype)
                    elif module.basis_comp is not None and module.basis_comp.dtype == comp_dtype:
                        B_comp = module.basis_comp
                    else:
                        B_comp = module.basis.to(dtype=comp_dtype)

                    # Token-gated backward (Moonshot #10): select top-energy tokens for R when ratio < 1.0
                    N = x_2d.shape[0]
                    if module.grad_sample_ratio < 1.0 and N >= 256:
                        k_tok = max(min(N, max(128, 2 * module.rank)), int(N * module.grad_sample_ratio))
                        if k_tok < N:
                            scores = dy_2d.float().pow(2).sum(dim=1)
                            idx = torch.topk(scores, k_tok, sorted=False).indices
                            x_g = x_2d[idx]
                            dy_g = dy_2d[idx]
                        else:
                            x_g, dy_g = x_2d, dy_2d
                    else:
                        x_g, dy_g = x_2d, dy_2d

                    if module.side == "left":
                        R_fp32 = ((dy_g @ B_comp).T @ x_g).float()
                    else:
                        R_fp32 = (dy_g.T @ (x_g @ B_comp)).float()

                if module._proj_grad is None:
                    module._proj_grad = R_fp32
                else:
                    module._proj_grad.add_(R_fp32)
            return dx, None, db, None

        # Lazy-Merge Dual-Precision backward with GEMM reuse
        basis_fwd = saved[2]
        delta_fwd = saved[3]
        H_fwd = saved[4] if module.side == "right" else None
        scale = ctx.base_scale
        delta_nz = ctx.delta_nonzero

        dx = None
        with torch.no_grad():
            if module._should_refresh:
                if ctx.need_dx:
                    dx_2d = dy_2d @ w_comp
                    if scale != 1.0:
                        dx_2d.mul_(scale)
                    if delta_nz:
                        if module.side == "left":
                            dx_2d.addmm_(dy_2d @ basis_fwd, delta_fwd)
                        else:
                            dx_2d.addmm_(dy_2d @ delta_fwd, basis_fwd.T)
                    dx = dx_2d.to(dtype=ctx.x_dtype).view(ctx.x_shape)

                new_basis, R_fp32 = implicit_subspace_step(
                    x_2d=x_2d,
                    dy_2d=dy_2d,
                    basis=module.basis,
                    side=module.side,
                    explore_k=module.explore_k,
                    n_power_iters=module.n_power_iters,
                    spectral_sort=module.spectral_sort,
                    sample_ratio=module.refresh_sample_ratio,
                    return_proj_grad=True,
                )
                module._pending_basis = new_basis
                module._should_refresh = False
            else:
                if module.side == "left":
                    U = dy_2d @ basis_fwd if module._pending_basis is None else (dy_2d @ module._pending_basis.to(dtype=comp_dtype))
                    if ctx.need_dx:
                        dx_2d = dy_2d @ w_comp
                        if scale != 1.0:
                            dx_2d.mul_(scale)
                        if delta_nz:
                            U_dx = U if module._pending_basis is None else (dy_2d @ basis_fwd)
                            dx_2d.addmm_(U_dx, delta_fwd)
                        dx = dx_2d.to(dtype=ctx.x_dtype).view(ctx.x_shape)
                    R_fp32 = (U.T @ x_2d).float()
                else:
                    if ctx.need_dx:
                        dx_2d = dy_2d @ w_comp
                        if scale != 1.0:
                            dx_2d.mul_(scale)
                        if delta_nz:
                            dx_2d.addmm_(dy_2d @ delta_fwd, basis_fwd.T)
                        dx = dx_2d.to(dtype=ctx.x_dtype).view(ctx.x_shape)
                    if module._pending_basis is None:
                        R_fp32 = (dy_2d.T @ H_fwd).float()
                    else:
                        R_fp32 = (dy_2d.T @ (x_2d @ module._pending_basis.to(dtype=comp_dtype))).float()

            if module._proj_grad is None:
                module._proj_grad = R_fp32
            else:
                module._proj_grad.add_(R_fp32)

        return dx, None, db, None


class FlashFactorLinear(nn.Module):
    """Drop-in replacement for nn.Linear supporting v1, v2 Lazy-Merge, and v3 DirectBF16."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int = 128,
        bias: bool = True,
        explore_k: Optional[int] = None,
        n_power_iters: int = 1,
        compute_dtype: Optional[torch.dtype] = None,
        lazy_merge: bool = False,
        direct_bf16: bool = False,
        spectral_sort: bool = True,
        refresh_sample_ratio: float = 1.0,
        grad_sample_ratio: float = 1.0,
        device=None,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__()
        if lazy_merge and direct_bf16:
            raise ValueError("lazy_merge and direct_bf16 are mutually exclusive")

        min_dim = min(in_features, out_features)
        if rank <= 0 or rank > min_dim:
            raise ValueError(f"rank must satisfy 1 <= rank <= min(in, out)={min_dim}, got {rank}")

        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.side = "left" if out_features <= in_features else "right"
        self.basis_dim = out_features if self.side == "left" else in_features
        self.explore_k = max(4, rank // 8) if explore_k is None else min(explore_k, rank - 1)
        if rank <= 4:
            self.explore_k = 0 if explore_k is None else min(explore_k, max(0, rank - 1))
        self.n_power_iters = n_power_iters
        self.compute_dtype = compute_dtype
        self.lazy_merge = lazy_merge
        self.direct_bf16 = direct_bf16
        self.spectral_sort = spectral_sort
        self.refresh_sample_ratio = refresh_sample_ratio
        self.grad_sample_ratio = grad_sample_ratio

        if lazy_merge or direct_bf16:
            is_cuda = device is not None and torch.device(device).type == "cuda"
            base_dtype = compute_dtype if compute_dtype is not None else (torch.bfloat16 if is_cuda else torch.float32)
        else:
            base_dtype = torch.float32

        self.weight = nn.Parameter(
            torch.empty((out_features, in_features), device=device, dtype=base_dtype),
            requires_grad=False,
        )
        if bias:
            self.bias = nn.Parameter(
                torch.zeros(out_features, device=device, dtype=torch.float32),
                requires_grad=True,
            )
        else:
            self.register_parameter("bias", None)

        init_raw = torch.randn(self.basis_dim, rank, device=device, dtype=torch.float32)
        init_basis = cholesky_qr2(init_raw)
        if init_basis is None:
            init_basis = torch.linalg.qr(init_raw, mode="reduced")[0]
        self.register_buffer("basis", init_basis)

        if lazy_merge or direct_bf16:
            self.register_buffer("basis_comp", init_basis.to(dtype=base_dtype))
        else:
            self.register_buffer("basis_comp", None)

        if lazy_merge:
            self.register_buffer("delta", torch.zeros(self.proj_grad_shape, device=device, dtype=torch.float32))
            self.register_buffer("delta_comp", torch.zeros(self.proj_grad_shape, device=device, dtype=base_dtype))
        else:
            self.register_buffer("delta", None)
            self.register_buffer("delta_comp", None)

        self._proj_grad: Optional[torch.Tensor] = None
        self._pending_basis: Optional[torch.Tensor] = None
        self._should_refresh: bool = False
        self._delta_nonzero: bool = False
        self._base_scale: float = 1.0

        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight, a=5**0.5)
        if self.bias is not None:
            fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
            bound = 1 / (fan_in**0.5) if fan_in > 0 else 0.0
            nn.init.uniform_(self.bias, -bound, bound)

    @property
    def proj_grad_shape(self) -> Tuple[int, int]:
        if self.side == "left":
            return (self.rank, self.in_features)
        return (self.out_features, self.rank)

    @torch.no_grad()
    def merge_delta_into_base(self) -> None:
        if not self.lazy_merge:
            return
        if self._base_scale != 1.0:
            self.weight.mul_(self._base_scale)
            self._base_scale = 1.0
        if self._delta_nonzero:
            d_comp = self.delta.to(dtype=self.weight.dtype)
            b_comp = self.basis.to(dtype=self.weight.dtype)
            if self.side == "left":
                self.weight.addmm_(b_comp, d_comp)
            else:
                self.weight.addmm_(d_comp, b_comp.T)
            self.delta.zero_()
            self.delta_comp.zero_()
            self._delta_nonzero = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        need_anchor = (
            torch.is_grad_enabled()
            and not x.requires_grad
            and (self.bias is None or not self.bias.requires_grad)
        )
        anchor = (
            torch.empty(0, device=x.device, dtype=torch.float32, requires_grad=True)
            if need_anchor
            else None
        )
        return FlashFactorLinearFn.apply(x, anchor, self.bias, self)

    @classmethod
    def from_linear(
        cls,
        linear: nn.Linear,
        rank: int = 128,
        explore_k: Optional[int] = None,
        n_power_iters: int = 1,
        compute_dtype: Optional[torch.dtype] = None,
        lazy_merge: bool = False,
        direct_bf16: bool = False,
        spectral_sort: bool = True,
        refresh_sample_ratio: float = 1.0,
        grad_sample_ratio: float = 1.0,
    ) -> "FlashFactorLinear":
        eff_rank = min(rank, min(linear.in_features, linear.out_features))
        mod = cls(
            in_features=linear.in_features,
            out_features=linear.out_features,
            rank=eff_rank,
            bias=linear.bias is not None,
            explore_k=explore_k,
            n_power_iters=n_power_iters,
            compute_dtype=compute_dtype,
            lazy_merge=lazy_merge,
            direct_bf16=direct_bf16,
            spectral_sort=spectral_sort,
            refresh_sample_ratio=refresh_sample_ratio,
            grad_sample_ratio=grad_sample_ratio,
            device=linear.weight.device,
        )
        with torch.no_grad():
            mod.weight.copy_(linear.weight.detach().to(dtype=mod.weight.dtype))
            if linear.bias is not None and mod.bias is not None:
                mod.bias.copy_(linear.bias.detach().float())
        return mod

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"rank={self.rank}, side={self.side!r}, lazy_merge={self.lazy_merge}, "
            f"direct_bf16={self.direct_bf16}, bias={self.bias is not None}"
        )


def replace_linear_with_flashfactor(
    model: nn.Module,
    rank: int = 128,
    min_dim: Optional[int] = None,
    exclude_names: Iterable[str] = ("lm_head", "head", "embed"),
    explore_k: Optional[int] = None,
    n_power_iters: int = 1,
    compute_dtype: Optional[torch.dtype] = None,
    lazy_merge: bool = False,
    direct_bf16: bool = False,
    spectral_sort: bool = True,
    refresh_sample_ratio: float = 1.0,
    grad_sample_ratio: float = 1.0,
    prefix: str = "",
) -> int:
    """Recursively replace eligible nn.Linear layers with FlashFactorLinear."""
    threshold = min_dim if min_dim is not None else 2 * rank
    exclude_tuple = tuple(exclude_names)
    replaced = 0

    for name, child in list(model.named_children()):
        full_name = f"{prefix}.{name}" if prefix else name
        if isinstance(child, nn.Linear):
            if any(ex in full_name for ex in exclude_tuple):
                continue
            if min(child.in_features, child.out_features) < threshold:
                continue
            ff = FlashFactorLinear.from_linear(
                child,
                rank=rank,
                explore_k=explore_k,
                n_power_iters=n_power_iters,
                compute_dtype=compute_dtype,
                lazy_merge=lazy_merge,
                direct_bf16=direct_bf16,
                spectral_sort=spectral_sort,
                refresh_sample_ratio=refresh_sample_ratio,
                grad_sample_ratio=grad_sample_ratio,
            )
            setattr(model, name, ff)
            replaced += 1
        else:
            replaced += replace_linear_with_flashfactor(
                child,
                rank=rank,
                min_dim=min_dim,
                exclude_names=exclude_tuple,
                explore_k=explore_k,
                n_power_iters=n_power_iters,
                compute_dtype=compute_dtype,
                lazy_merge=lazy_merge,
                direct_bf16=direct_bf16,
                spectral_sort=spectral_sort,
                refresh_sample_ratio=refresh_sample_ratio,
                grad_sample_ratio=grad_sample_ratio,
                prefix=full_name,
            )
    return replaced
