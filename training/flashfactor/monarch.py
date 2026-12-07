"""Native Implicit Full-Rank Monarch Manifold & Cross-Layer Spectral Bridge (Moonshots #2 & #3)."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Dict, Iterable, List, Literal, Optional, Tuple

import torch
import torch.nn as nn

from .primitives import batched_polar_express


def _pick_b_n(dim: int) -> Tuple[int, int]:
    """Pick Tensor-Core-aligned (b, n) such that b * n == dim and n is a multiple of 8/4."""
    target_b = max(2.0, math.sqrt(dim / 16.0))
    for align in (16, 8, 4, 1):
        candidates: List[Tuple[float, int, int]] = []
        for b in range(2, min(64, dim) + 1):
            if dim % b == 0:
                n = dim // b
                if n % align == 0 and n >= 8:
                    candidates.append((abs(b - target_b), b, n))
        if candidates:
            candidates.sort()
            _, best_b, best_n = candidates[0]
            return best_b, best_n
    return 1, dim


def choose_monarch_factors(
    in_features: int,
    out_features: int,
    min_block_rank: int = 8,
) -> Tuple[int, int, int, int, int]:
    """Return (b1, n1, b2, n2, c) giving full-rank Monarch parameterization b1*b2*c >= min(in, out)."""
    b1, n1 = _pick_b_n(in_features)
    b2, n2 = _pick_b_n(out_features)
    needed_c = math.ceil(min(in_features, out_features) / max(1, b1 * b2))
    raw_c = max(min_block_rank, needed_c)
    max_c = min(n1, n2)
    if raw_c >= max_c:
        c = max_c
    else:
        # Round up to multiple of 4 (or 8 if >= 16) for Tensor Core alignment
        step = 8 if raw_c >= 16 else 4
        c = min(max_c, ((raw_c + step - 1) // step) * step)
    return b1, n1, b2, n2, c


class CrossLayerSpectralBridge(nn.Module):
    """Shared global spectral dictionary (U, V) coupled across layers of identical shape (Moonshot #3)."""

    def __init__(self, in_features: int, out_features: int, rank: int, device=None) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.V = nn.Parameter(
            torch.randn(in_features, rank, device=device, dtype=torch.float32) / math.sqrt(in_features)
        )
        self.U = nn.Parameter(
            torch.randn(out_features, rank, device=device, dtype=torch.float32) / math.sqrt(rank)
        )


class MonarchFactorLinear(nn.Module):
    """Implicit full-rank Monarch factorized linear layer: dense W never exists in memory.

    Parameterizes W in R^{out x in} as W = P_R B_2 P_L B_1 where:
      - w1 has shape (b1, n1, b2 * c)
      - w2 has shape (b2, b1 * c, n2)
    Executed strictly via two batched Tensor Core `torch.bmm` calls.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        min_block_rank: int = 8,
        block_rank: Optional[int] = None,
        compute_dtype: Optional[torch.dtype] = None,
        bridge: Optional[CrossLayerSpectralBridge] = None,
        device=None,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        b1, n1, b2, n2, auto_c = choose_monarch_factors(in_features, out_features, min_block_rank)
        c = min(min(n1, n2), block_rank) if block_rank is not None else auto_c

        self.b1 = b1
        self.n1 = n1
        self.b2 = b2
        self.n2 = n2
        self.c = c
        self.compute_dtype = compute_dtype

        self.w1 = nn.Parameter(torch.empty((b1, n1, b2 * c), device=device, dtype=torch.float32))
        self.w2 = nn.Parameter(torch.empty((b2, b1 * c, n2), device=device, dtype=torch.float32))

        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features, device=device, dtype=torch.float32))
        else:
            self.register_parameter("bias", None)

        self.bridge = bridge
        if bridge is not None:
            self.bridge_core = nn.Parameter(torch.zeros((bridge.rank, bridge.rank), device=device, dtype=torch.float32))
        else:
            self.register_parameter("bridge_core", None)

        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.w1, mean=0.0, std=1.0 / math.sqrt(self.n1))
        nn.init.normal_(self.w2, mean=0.0, std=1.0 / math.sqrt(self.b1 * self.c))
        if self.bias is not None:
            bound = 1.0 / math.sqrt(self.in_features)
            nn.init.uniform_(self.bias, -bound, bound)
        if self.bridge_core is not None:
            nn.init.zeros_(self.bridge_core)

    def _get_dtype(self, x: torch.Tensor) -> torch.dtype:
        if self.compute_dtype is not None:
            return self.compute_dtype
        if x.is_cuda and torch.is_autocast_enabled("cuda"):
            return torch.get_autocast_dtype("cuda")
        if x.is_cuda and x.dtype == torch.float32:
            return torch.bfloat16
        return x.dtype

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        comp_dtype = self._get_dtype(x)
        orig_shape = x.shape
        x_2d = x.reshape(-1, self.in_features).to(dtype=comp_dtype)
        N = x_2d.shape[0]

        w1_c = self.w1.to(dtype=comp_dtype)
        w2_c = self.w2.to(dtype=comp_dtype)

        # Stage 1: (b1, N, n1) @ (b1, n1, b2*c) -> (b1, N, b2*c)
        xb = x_2d.view(N, self.b1, self.n1).transpose(0, 1)
        h = torch.bmm(xb, w1_c)
        # Transpose block-channel dims: (b1, N, b2, c) -> (b2, N, b1*c)
        h = h.view(self.b1, N, self.b2, self.c).permute(2, 1, 0, 3).reshape(self.b2, N, self.b1 * self.c)
        # Stage 2: (b2, N, b1*c) @ (b2, b1*c, n2) -> (b2, N, n2) -> (N, out_features)
        y_2d = torch.bmm(h, w2_c).transpose(0, 1).reshape(N, self.out_features)

        if self.bridge is not None and self.bridge_core is not None:
            v_c = self.bridge.V.to(dtype=comp_dtype)
            u_c = self.bridge.U.to(dtype=comp_dtype)
            core_c = self.bridge_core.to(dtype=comp_dtype)
            y_2d = y_2d + ((x_2d @ v_c) @ core_c) @ u_c.T

        if self.bias is not None:
            y_2d = y_2d + self.bias.to(dtype=comp_dtype)

        return y_2d.view(*orig_shape[:-1], self.out_features)

    @torch.no_grad()
    def to_dense(self) -> torch.Tensor:
        """Materialize equivalent dense matrix W (out x in) for verification/debugging only."""
        w1_blk = self.w1.float().view(self.b1, self.n1, self.b2, self.c).permute(0, 2, 3, 1)
        w2_blk = self.w2.float().view(self.b2, self.b1, self.c, self.n2).permute(1, 0, 3, 2)
        # (b1, b2, n2, c) @ (b1, b2, c, n1) -> (b1, b2, n2, n1)
        W_blk = torch.matmul(w2_blk, w1_blk)
        W = W_blk.permute(1, 2, 0, 3).reshape(self.out_features, self.in_features)
        if self.bridge is not None and self.bridge_core is not None:
            W = W + (self.bridge.U.float() @ self.bridge_core.float()) @ self.bridge.V.float().T
        return W

    @classmethod
    @torch.no_grad()
    def from_linear(
        cls,
        linear: nn.Linear,
        min_block_rank: int = 8,
        block_rank: Optional[int] = None,
        compute_dtype: Optional[torch.dtype] = None,
        bridge: Optional[CrossLayerSpectralBridge] = None,
    ) -> "MonarchFactorLinear":
        """Exact closed-form Frobenius-optimal projection of a dense nn.Linear onto the Monarch manifold."""
        out_f, in_f = linear.out_features, linear.in_features
        mod = cls(
            in_features=in_f,
            out_features=out_f,
            bias=linear.bias is not None,
            min_block_rank=min_block_rank,
            block_rank=block_rank,
            compute_dtype=compute_dtype,
            bridge=bridge,
            device=linear.weight.device,
        )
        W = linear.weight.detach().float()
        W_blk = W.view(mod.b2, mod.n2, mod.b1, mod.n1).permute(2, 0, 1, 3).reshape(
            mod.b1 * mod.b2, mod.n2, mod.n1
        )
        U, S, Vh = torch.linalg.svd(W_blk, full_matrices=False)
        U_c = U[:, :, : mod.c]
        rt_s = S[:, : mod.c].sqrt()
        Vh_c = Vh[:, : mod.c, :]

        w2_blk = (U_c * rt_s.unsqueeze(1)).view(mod.b1, mod.b2, mod.n2, mod.c)
        w1_blk = (rt_s.unsqueeze(2) * Vh_c).view(mod.b1, mod.b2, mod.c, mod.n1)

        mod.w2.copy_(w2_blk.permute(1, 0, 3, 2).reshape(mod.b2, mod.b1 * mod.c, mod.n2))
        mod.w1.copy_(w1_blk.permute(0, 3, 1, 2).reshape(mod.b1, mod.n1, mod.b2 * mod.c))

        if linear.bias is not None and mod.bias is not None:
            mod.bias.copy_(linear.bias.detach().float())
        return mod

    def extra_repr(self) -> str:
        return (
            f"in={self.in_features} ({self.b1}x{self.n1}), out={self.out_features} ({self.b2}x{self.n2}), "
            f"c={self.c}, eff_rank={self.b1*self.b2*self.c}, bridge={self.bridge is not None}"
        )


def replace_linear_with_monarch(
    model: nn.Module,
    min_dim: int = 512,
    min_block_rank: int = 8,
    exclude_names: Iterable[str] = ("lm_head", "head", "embed"),
    compute_dtype: Optional[torch.dtype] = None,
    shared_bridge_rank: int = 0,
    preserve_weights: bool = False,
) -> int:
    """Recursively replace eligible nn.Linear layers with MonarchFactorLinear.

    When shared_bridge_rank > 0, attaches one shared CrossLayerSpectralBridge per unique
    (in_features, out_features) layer shape to couple weights across depth (Moonshot #3).
    """
    exclude_tuple = tuple(exclude_names)
    bridges: Dict[Tuple[int, int, str], CrossLayerSpectralBridge] = {}
    replaced = 0

    def _walk(parent: nn.Module, prefix: str = "") -> None:
        nonlocal replaced
        for name, child in list(parent.named_children()):
            full_name = f"{prefix}.{name}" if prefix else name
            if isinstance(child, nn.Linear):
                if any(ex in full_name for ex in exclude_tuple):
                    continue
                if min(child.in_features, child.out_features) < min_dim:
                    continue
                bridge = None
                if shared_bridge_rank > 0:
                    key = (child.in_features, child.out_features, str(child.weight.device))
                    if key not in bridges:
                        bridges[key] = CrossLayerSpectralBridge(
                            child.in_features,
                            child.out_features,
                            shared_bridge_rank,
                            device=child.weight.device,
                        )
                    bridge = bridges[key]

                if preserve_weights:
                    mon = MonarchFactorLinear.from_linear(
                        child,
                        min_block_rank=min_block_rank,
                        compute_dtype=compute_dtype,
                        bridge=bridge,
                    )
                else:
                    mon = MonarchFactorLinear(
                        child.in_features,
                        child.out_features,
                        bias=child.bias is not None,
                        min_block_rank=min_block_rank,
                        compute_dtype=compute_dtype,
                        bridge=bridge,
                        device=child.weight.device,
                    )
                setattr(parent, name, mon)
                replaced += 1
            else:
                _walk(child, full_name)

    _walk(model)
    return replaced


class MonarchOptimizer:
    """Fused shape-bucketed optimizer for MonarchFactorLinear (Cautious-Adam or 3D Polar-Adam)."""

    def __init__(
        self,
        model: nn.Module,
        lr: float = 1e-3,
        other_lr: Optional[float] = None,
        mode: Literal["cautious_adam", "polar_adam"] = "cautious_adam",
        weight_decay: float = 0.01,
        betas: Tuple[float, float] = (0.9, 0.999),
        ns_steps: int = 4,
        grad_clip: Optional[float] = 1.0,
        eps: float = 1e-8,
        cautious: bool = True,
    ) -> None:
        if mode not in ("cautious_adam", "polar_adam"):
            raise ValueError(f"mode must be 'cautious_adam' or 'polar_adam', got {mode!r}")

        self.monarch_modules: List[MonarchFactorLinear] = [
            m for m in model.modules() if isinstance(m, MonarchFactorLinear)
        ]
        mon_param_ids = set()
        for m in self.monarch_modules:
            mon_param_ids.add(id(m.w1))
            mon_param_ids.add(id(m.w2))

        self.other_params: List[nn.Parameter] = [
            p for p in model.parameters() if p.requires_grad and id(p) not in mon_param_ids
        ]

        self.lr = lr
        self.other_lr = lr if other_lr is None else other_lr
        self.mode = mode
        self.weight_decay = weight_decay
        self.betas = betas
        self.ns_steps = ns_steps
        self.grad_clip = grad_clip
        self.eps = eps
        self.cautious = cautious
        self.step_count = 0

        # Bucket Monarch params (w1 and w2) by exact 3D shape for fused _foreach_ + batched 3D Polar Express
        buckets: Dict[Tuple[int, int, int], List[nn.Parameter]] = defaultdict(list)
        for m in self.monarch_modules:
            buckets[tuple(m.w1.shape)].append(m.w1)
            buckets[tuple(m.w2.shape)].append(m.w2)
        self._param_buckets: Dict[Tuple[int, int, int], List[nn.Parameter]] = dict(buckets)

        self.state: Dict[nn.Parameter, Dict[str, torch.Tensor]] = {}
        for plist in self._param_buckets.values():
            for p in plist:
                self.state[p] = {
                    "exp_avg": torch.zeros_like(p),
                    "exp_avg_sq": torch.zeros_like(p),
                }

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

    def set_lr(self, lr: float, other_lr: Optional[float] = None) -> None:
        self.lr = lr
        if other_lr is not None:
            self.other_lr = other_lr
        if self.other_optimizer is not None:
            for pg in self.other_optimizer.param_groups:
                pg["lr"] = self.other_lr

    def zero_grad(self, set_to_none: bool = True) -> None:
        for plist in self._param_buckets.values():
            for p in plist:
                if set_to_none:
                    p.grad = None
                elif p.grad is not None:
                    p.grad.zero_()
        if self.other_optimizer is not None:
            self.other_optimizer.zero_grad(set_to_none=set_to_none)

    @torch.no_grad()
    def _clip_gradients(self) -> None:
        if self.grad_clip is None or self.grad_clip <= 0:
            return
        grads: List[torch.Tensor] = []
        for plist in self._param_buckets.values():
            for p in plist:
                if p.grad is not None:
                    grads.append(p.grad)
        for p in self.other_params:
            if p.grad is not None:
                grads.append(p.grad)
        if not grads:
            return
        norms = torch._foreach_norm(grads)
        total_norm = torch.sqrt(sum(n * n for n in norms))
        clip_scale = torch.clamp(self.grad_clip / (total_norm + 1e-6), max=1.0)
        torch._foreach_mul_(grads, clip_scale)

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

        for shape, plist in self._param_buckets.items():
            active = [p for p in plist if p.grad is not None]
            if not active:
                continue

            grads = [p.grad for p in active]
            ms = [self.state[p]["exp_avg"] for p in active]
            vs = [self.state[p]["exp_avg_sq"] for p in active]

            if self.weight_decay > 0.0:
                torch._foreach_mul_(active, 1.0 - self.lr * self.weight_decay)

            torch._foreach_mul_(ms, beta1)
            torch._foreach_add_(ms, grads, alpha=1.0 - beta1)
            torch._foreach_mul_(vs, beta2)
            torch._foreach_addcmul_(vs, grads, grads, value=1.0 - beta2)

            denoms = torch._foreach_div(vs, bc2)
            torch._foreach_sqrt_(denoms)
            torch._foreach_add_(denoms, self.eps)
            updates = torch._foreach_div(ms, denoms)
            torch._foreach_div_(updates, bc1)

            if self.mode == "polar_adam":
                # Zero-copy 3D Polar Express directly on all Monarch blocks in this bucket!
                K = len(active)
                b, d1, d2 = shape
                U_stack = torch.stack(updates, dim=0).view(K * b, d1, d2)
                P_stack = batched_polar_express(
                    U_stack, steps=self.ns_steps, polar_express=True
                ).float()
                # Preserve per-block adaptive Adam Frobenius magnitude with zero CPU sync
                u_norms = U_stack.flatten(1).norm(dim=1, keepdim=True)
                p_norms = P_stack.flatten(1).norm(dim=1, keepdim=True).clamp(min=1e-7)
                P_scaled = (P_stack * (u_norms / p_norms).unsqueeze(-1)).view(K, b, d1, d2)
                updates = list(P_scaled.unbind(0))
            elif self.cautious:
                # Vectorized 4D cautious masking in 3 GPU ops
                U_stack = torch.stack(updates, dim=0)
                G_stack = torch.stack(grads, dim=0)
                mask = (U_stack * G_stack > 0).float()
                denom = mask.mean(dim=(1, 2, 3), keepdim=True).clamp(min=1e-3)
                U_stack.mul_(mask / denom)
                updates = list(U_stack.unbind(0))

            torch._foreach_add_(active, updates, alpha=-self.lr)
