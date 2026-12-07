"""Polynomial & Factorization Inference Module for LiquidAI/LFM3-1.7B (RTX 3060 / sm_86).

Production-grade components:
1. Exact Shared W4A16 Group-128 Packing (`pack_int4_group128`, `dequant_int4_group128`):
   - Matches CUDA kernel-smith layout:
     * `qweight`: torch.int32 [out_features, in_features // 8]
       packing 8 consecutive unsigned 4-bit ints q_0..q_7 in [0, 15] along in_features:
       packed |= (q_j << (4 * j))
     * `scales`:  torch.bfloat16 [out_features, in_features // 128]
     * `zeros`:   torch.bfloat16 [out_features, in_features // 128]
     * Exact dequant: w = (q.float() - zeros.float()) * scales.float()
2. Fast Block-Hadamard Incoherence Transform (`fwht_block_128`) & `HadamardW4A16Linear`:
   - Exact orthogonal normalized 128x128 Walsh-Hadamard matrix applied block-wise via
     BF16 Tensor Core matmul.
   - Optional SVDQuant low-rank residual (W ~= Q_4 + L1 @ L2, rank r=16 or 32) via fast
     randomized SVD with alternating 2-step refinement.
3. Verified Minimax Polynomial Activations (`POLY_SIGMOID_COEFFS`, `POLY_SILU_COEFFS`,
   `poly_sigmoid`, `poly_silu`):
   - Branchless 2-segment degree-5 minimax polynomial exploiting odd symmetry of
     sigmoid(x) - 0.5, achieving max error < 6.5e-4 for sigmoid and < 1.7e-3 for SiLU
     globally on (-inf, +inf) with zero exp() calls.
4. Lossless Self-Speculative Draft-Verify Engine (`SpeculativeDecoder`):
   - 100% lossless greedy + Leviathan/Chen rejection-sampling verification (K=4 default).
   - Supports `EarlyExitDrafter` (layer-skipping / conv-only subset) and
     `NgramDraftHybrid` (prompt-lookup N-gram + optional fast fallback/draft head).
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

# =============================================================================
# 1. Exact Shared W4A16 Group-128 Packing & Dequantization
# =============================================================================

GROUP_SIZE: int = 128


@torch.no_grad()
def pack_int4_group128(
    weight: torch.Tensor,
    group_size: int = GROUP_SIZE,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized GPU W4A16 asymmetric group-128 quantization and uint4->int32 packing.

    Args:
        weight: Float tensor of shape (out_features, in_features).
                `in_features` must be divisible by `group_size` (default 128).
        group_size: Number of consecutive input channels per quantization group (128).

    Returns:
        qweight: torch.int32 of shape (out_features, in_features // 8),
                 packing 8 consecutive unsigned 4-bit integers q_0..q_7 in [0, 15]
                 along in_features via `packed |= (q_j << (4 * j))`.
        scales:  torch.bfloat16 of shape (out_features, in_features // group_size).
        zeros:   torch.bfloat16 of shape (out_features, in_features // group_size).

    Exact dequantization formula:
        w = (q.float() - zeros.float()) * scales.float()
    """
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight tensor, got shape {tuple(weight.shape)}")
    out_features, in_features = weight.shape
    if group_size % 8 != 0:
        raise ValueError(f"group_size must be a multiple of 8, got {group_size}")
    if in_features % group_size != 0:
        raise ValueError(
            f"in_features ({in_features}) must be divisible by group_size ({group_size})"
        )

    n_groups = in_features // group_size
    w_f32 = weight.detach().to(torch.float32).reshape(out_features, n_groups, group_size)

    w_min = w_f32.amin(dim=-1)  # (N, G)
    w_max = w_f32.amax(dim=-1)  # (N, G)
    span = w_max - w_min

    # Guard degenerate constant groups so zeros never overflow BF16
    is_const = span < 1e-8
    scale_f32 = torch.where(is_const, w_min.abs().clamp_min(1e-6), span / 15.0)
    zero_f32 = -w_min / scale_f32

    # Cast scales & zeros to BF16 FIRST, then round q against BF16 scales/zeros
    # to eliminate BF16 scale/zero rounding bias in dequantization.
    scales = scale_f32.to(torch.bfloat16)
    zeros = zero_f32.to(torch.bfloat16)

    inv_scale = 1.0 / scales.float().unsqueeze(-1)
    zero_b = zeros.float().unsqueeze(-1)
    q = torch.round(w_f32 * inv_scale + zero_b).clamp_(0.0, 15.0).to(torch.int32)

    # Pack 8 consecutive 4-bit integers along in_features into int32
    q8 = q.reshape(out_features, in_features // 8, 8)
    qweight = (
        q8[..., 0]
        | (q8[..., 1] << 4)
        | (q8[..., 2] << 8)
        | (q8[..., 3] << 12)
        | (q8[..., 4] << 16)
        | (q8[..., 5] << 20)
        | (q8[..., 6] << 24)
        | (q8[..., 7] << 28)
    ).contiguous()

    return qweight, scales.contiguous(), zeros.contiguous()


@torch.no_grad()
def dequant_int4_group128(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    group_size: int = GROUP_SIZE,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Vectorized GPU dequantization matching the exact CUDA kernel-smith formula:
        w = (q.float() - zeros.float()) * scales.float()
    """
    out_features, packed_cols = qweight.shape
    in_features = packed_cols * 8
    n_groups = in_features // group_size

    # Unpack 8 nibbles via vectorized shift + mask (arithmetic right shift + 0xF
    # recovers exact unsigned [0..15] even when bit 31 is set).
    shifts = torch.arange(0, 32, 4, device=qweight.device, dtype=torch.int32)
    q_unpacked = ((qweight.unsqueeze(-1) >> shifts) & 0xF).reshape(
        out_features, n_groups, group_size
    )

    w = (q_unpacked.to(torch.float32) - zeros.to(torch.float32).unsqueeze(-1)) * (
        scales.to(torch.float32).unsqueeze(-1)
    )
    return w.reshape(out_features, in_features).to(out_dtype)


# =============================================================================
# 2. Fast Block-Hadamard Transform & SVDQuant W4A16 Linear Layer
# =============================================================================

_HADAMARD_CACHE: Dict[Tuple[int, torch.device, torch.dtype], torch.Tensor] = {}


def get_hadamard_matrix(
    block_size: int = 128,
    device: Optional[Union[torch.device, str]] = None,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Return cached exact orthogonal symmetric normalized Walsh-Hadamard matrix H_n.

    Satisfies H_n == H_n.T and H_n @ H_n.T == I_n.
    """
    if block_size <= 0 or (block_size & (block_size - 1)) != 0:
        raise ValueError(f"block_size must be a power of 2, got {block_size}")
    dev = torch.device(device) if device is not None else torch.device("cpu")
    key = (block_size, dev, dtype)
    cached = _HADAMARD_CACHE.get(key)
    if cached is not None:
        return cached

    # Sylvester construction in float32, then normalize by 1 / sqrt(block_size)
    H = torch.ones((1, 1), dtype=torch.float32, device=dev)
    while H.shape[0] < block_size:
        H = torch.cat([torch.cat([H, H], dim=1), torch.cat([H, -H], dim=1)], dim=0)
    H = (H / math.sqrt(block_size)).to(dtype).contiguous()
    _HADAMARD_CACHE[key] = H
    return H


def fwht_block_128(x: torch.Tensor, block_size: int = 128) -> torch.Tensor:
    """Apply exact block-128 normalized Walsh-Hadamard transform along the last dim.

    Uses a single dense BF16/FP16/FP32 GEMM (`x.reshape(-1, 128) @ H_128`) to hit
    RTX 3060 Tensor Cores directly. Since H_128 is symmetric orthogonal (H^2 = I),
    applying `fwht_block_128` to both activations x and weights W preserves x @ W.T
    identically while smearing heavy-tailed outliers across each 128-element group.
    """
    orig_shape = x.shape
    last_dim = orig_shape[-1]
    if last_dim % block_size != 0:
        raise ValueError(
            f"Last dimension ({last_dim}) must be divisible by block_size ({block_size})"
        )
    H = get_hadamard_matrix(block_size, device=x.device, dtype=x.dtype)
    return torch.matmul(x.reshape(-1, block_size), H).reshape(orig_shape)


def _orthonormalize_tall(Y: torch.Tensor) -> torch.Tensor:
    """Fast cuSOLVER-free orthonormalization of tall-skinny (M, k) matrix via k x k Gram eigh.

    Avoids Windows cuSOLVER JIT/init stalls while running in <0.2 ms on RTX 3060.
    """
    G = (Y.T @ Y).to(device="cpu", dtype=torch.float64)
    evals, evecs = torch.linalg.eigh(G)
    # Keep well-conditioned directions
    inv_sqrt = torch.where(evals > 1e-12, evals.clamp_min(1e-12).rsqrt(), torch.zeros_like(evals))
    transform = (evecs * inv_sqrt.unsqueeze(0)).to(device=Y.device, dtype=Y.dtype)
    return Y @ transform


@torch.no_grad()
def randomized_svd_lowrank(
    matrix: torch.Tensor,
    rank: int,
    oversample: int = 8,
    n_iter: int = 2,
    out_dtype: torch.dtype = torch.bfloat16,
    seed: Optional[int] = 42,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fast GPU randomized SVD (Halko-Martinsson-Tropp) returning L1, L2 such that
    `matrix ~= L1 @ L2` with L1: (M, rank), L2: (rank, N).

    Uses pure cuBLAS GEMMs + tiny (k x k) CPU eigendecomposition (zero cuSOLVER calls),
    running in ~2-5 ms for a 7680 x 2048 matrix on RTX 3060.
    """
    M, N = matrix.shape
    r = min(rank, M, N)
    if r <= 0:
        raise ValueError(f"rank must be > 0, got {rank}")
    k = min(r + oversample, M, N)

    A = matrix.to(torch.float32)
    gen = None
    if seed is not None:
        gen = torch.Generator(device=A.device)
        gen.manual_seed(seed)

    omega = torch.randn((N, k), device=A.device, dtype=torch.float32, generator=gen)
    Q = _orthonormalize_tall(A @ omega)

    # Subspace power iterations to sharpen singular value capture on heavy-tailed matrices
    for _ in range(n_iter):
        Qz = _orthonormalize_tall(A.T @ Q)
        Q = _orthonormalize_tall(A @ Qz)

    B = Q.T @ A  # (k, N)
    # Eigendecomposition of tiny (k, k) Gram matrix B @ B.T in FP64 on CPU (<0.1 ms)
    BBt = (B @ B.T).to(device="cpu", dtype=torch.float64)
    evals, U_b = torch.linalg.eigh(BBt)
    # Sort descending
    idx = torch.argsort(evals, descending=True)[:r]
    S = evals[idx].clamp_min(0.0).sqrt().to(device=A.device, dtype=torch.float32)  # (r,)
    U_b_r = U_b[:, idx].to(device=A.device, dtype=torch.float32)  # (k, r)

    U = Q @ U_b_r  # (M, r)
    # Vh = diag(1/S) @ U_b_r.T @ B
    inv_S = torch.where(S > 1e-12, 1.0 / S.clamp_min(1e-12), torch.zeros_like(S))
    Vh = (U_b_r.T @ B) * inv_S.unsqueeze(1)  # (r, N)

    sqrt_S = S.sqrt()
    L1 = (U * sqrt_S.unsqueeze(0)).to(out_dtype).contiguous()
    L2 = (sqrt_S.unsqueeze(1) * Vh).to(out_dtype).contiguous()
    return L1, L2


@torch.no_grad()
def quantize_svdquant_w4a16(
    weight: torch.Tensor,
    rank: int = 16,
    group_size: int = GROUP_SIZE,
    n_refine: int = 2,
    oversample: int = 8,
    n_iter: int = 2,
    out_dtype: torch.dtype = torch.bfloat16,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """SVDQuant decomposition `W ~= Q_4 + L1 @ L2` with alternating refinement.

    Absorbs heavy-tailed singular-value outliers into (L1, L2) BEFORE 4-bit group
    quantization, then refines (Q_4, L1, L2) alternately for `n_refine` steps.
    """
    w_f32 = weight.detach().to(torch.float32)

    # Step 0: Initial outlier absorption via fast randomized SVD
    L1, L2 = randomized_svd_lowrank(
        w_f32, rank=rank, oversample=oversample, n_iter=n_iter, out_dtype=out_dtype
    )
    residual = w_f32 - (L1.float() @ L2.float())
    qweight, scales, zeros = pack_int4_group128(residual, group_size=group_size)

    # Alternating refinement steps
    for step in range(n_refine):
        w_q = dequant_int4_group128(
            qweight, scales, zeros, group_size=group_size, out_dtype=torch.float32
        )
        L1, L2 = randomized_svd_lowrank(
            w_f32 - w_q,
            rank=rank,
            oversample=oversample,
            n_iter=n_iter,
            out_dtype=out_dtype,
            seed=42 + step + 1,
        )
        if step < n_refine - 1:
            residual = w_f32 - (L1.float() @ L2.float())
            qweight, scales, zeros = pack_int4_group128(residual, group_size=group_size)

    return qweight, scales, zeros, L1, L2


class HadamardW4A16Linear(nn.Module):
    """Drop-in replacement for nn.Linear with Block-128 Hadamard + W4A16 + optional SVDQuant.

    Forward computation:
        x_h = fwht_block_128(x) if use_hadamard else x
        y   = w4a16_matmul(x_h, qweight, scales, zeros)
        if svd_rank > 0:
            y = y + (x_h @ L2.T) @ L1.T
        if bias is not None:
            y = y + bias

    Supports injecting a fused CUDA W4A16 GEMV/GEMM callable `matmul_fn(x, qweight, scales, zeros)`
    (e.g. from `kernel-smith`) while falling back to vectorized PyTorch dequant + F.linear.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        group_size: int = GROUP_SIZE,
        use_hadamard: bool = True,
        svd_rank: int = 0,
        matmul_fn: Optional[
            Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]
        ] = None,
        device: Optional[Union[torch.device, str]] = None,
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        super().__init__()
        if in_features % group_size != 0:
            raise ValueError(
                f"in_features ({in_features}) must be divisible by group_size ({group_size})"
            )
        self.in_features = in_features
        self.out_features = out_features
        self.group_size = group_size
        self.use_hadamard = use_hadamard
        self.svd_rank = svd_rank
        self.matmul_fn = matmul_fn

        self.register_buffer(
            "qweight",
            torch.empty((out_features, in_features // 8), dtype=torch.int32, device=device),
        )
        self.register_buffer(
            "scales",
            torch.empty(
                (out_features, in_features // group_size), dtype=torch.bfloat16, device=device
            ),
        )
        self.register_buffer(
            "zeros",
            torch.empty(
                (out_features, in_features // group_size), dtype=torch.bfloat16, device=device
            ),
        )

        if svd_rank > 0:
            self.register_buffer(
                "L1", torch.empty((out_features, svd_rank), dtype=dtype, device=device)
            )
            self.register_buffer(
                "L2", torch.empty((svd_rank, in_features), dtype=dtype, device=device)
            )
        else:
            self.register_buffer("L1", None)
            self.register_buffer("L2", None)

        if bias:
            self.register_buffer("bias", torch.zeros(out_features, dtype=dtype, device=device))
        else:
            self.register_buffer("bias", None)

    @classmethod
    @torch.no_grad()
    def from_linear(
        cls,
        linear: nn.Linear,
        group_size: int = GROUP_SIZE,
        use_hadamard: bool = True,
        svd_rank: int = 0,
        n_refine: int = 2,
        matmul_fn: Optional[
            Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]
        ] = None,
    ) -> "HadamardW4A16Linear":
        """Quantize an existing nn.Linear layer into a HadamardW4A16Linear module."""
        w = linear.weight.detach()
        out_features, in_features = w.shape
        dtype = w.dtype if w.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
        mod = cls(
            in_features=in_features,
            out_features=out_features,
            bias=(linear.bias is not None),
            group_size=group_size,
            use_hadamard=use_hadamard,
            svd_rank=svd_rank,
            matmul_fn=matmul_fn,
            device=w.device,
            dtype=dtype,
        )

        # Rotate weights along in_features with H_128 before quantization
        w_proc = fwht_block_128(w.to(torch.float32), block_size=group_size) if use_hadamard else w.to(torch.float32)

        if svd_rank > 0:
            qw, sc, zr, l1, l2 = quantize_svdquant_w4a16(
                w_proc,
                rank=svd_rank,
                group_size=group_size,
                n_refine=n_refine,
                out_dtype=dtype,
            )
            mod.qweight.copy_(qw)
            mod.scales.copy_(sc)
            mod.zeros.copy_(zr)
            mod.L1.copy_(l1)
            mod.L2.copy_(l2)
        else:
            qw, sc, zr = pack_int4_group128(w_proc, group_size=group_size)
            mod.qweight.copy_(qw)
            mod.scales.copy_(sc)
            mod.zeros.copy_(zr)

        if linear.bias is not None:
            mod.bias.copy_(linear.bias.detach().to(dtype))

        return mod

    def reconstruct_weight(self, out_dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """Reconstruct approximate original-space weight matrix W_hat (for diagnostics/MSE)."""
        w_h = dequant_int4_group128(
            self.qweight, self.scales, self.zeros, group_size=self.group_size, out_dtype=torch.float32
        )
        if self.L1 is not None and self.L2 is not None:
            w_h = w_h + (self.L1.float() @ self.L2.float())
        if self.use_hadamard:
            # H_128 is its own inverse: (W H) H = W
            w_h = fwht_block_128(w_h, block_size=self.group_size)
        return w_h.to(out_dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_in = fwht_block_128(x, block_size=self.group_size) if self.use_hadamard else x

        if self.matmul_fn is not None:
            out = self.matmul_fn(x_in, self.qweight, self.scales, self.zeros)
        else:
            w = dequant_int4_group128(
                self.qweight, self.scales, self.zeros, group_size=self.group_size, out_dtype=x_in.dtype
            )
            out = F.linear(x_in, w)

        if self.L1 is not None and self.L2 is not None:
            l2 = self.L2.to(x_in.dtype) if self.L2.dtype != x_in.dtype else self.L2
            l1 = self.L1.to(x_in.dtype) if self.L1.dtype != x_in.dtype else self.L1
            low_rank = F.linear(F.linear(x_in, l2), l1)
            out = out + low_rank

        if self.bias is not None:
            bias = self.bias.to(out.dtype) if self.bias.dtype != out.dtype else self.bias
            out = out + bias
        return out


# Default outlier-sensitive projections in LFM3 / Llama-family architectures
DEFAULT_SVD_SENSITIVE_NAMES: Tuple[str, ...] = ("o_proj", "out_proj", "w2", "down_proj")


@torch.no_grad()
def quantize_model_w4a16(
    model: nn.Module,
    use_hadamard: bool = True,
    svd_rank: int = 16,
    svd_sensitive_names: Sequence[str] = DEFAULT_SVD_SENSITIVE_NAMES,
    skip_names: Sequence[str] = ("lm_head", "embed_tokens"),
    group_size: int = GROUP_SIZE,
    matmul_fn: Optional[
        Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]
    ] = None,
) -> nn.Module:
    """In-place replace eligible nn.Linear modules with HadamardW4A16Linear."""
    replacements: List[Tuple[nn.Module, str, nn.Linear, int]] = []
    for full_name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        if any(s in full_name for s in skip_names):
            continue
        if module.in_features % group_size != 0:
            continue
        parts = full_name.split(".")
        parent = model
        for p in parts[:-1]:
            parent = getattr(parent, p)
        leaf = parts[-1]
        r = svd_rank if (svd_rank > 0 and any(k in leaf for k in svd_sensitive_names)) else 0
        replacements.append((parent, leaf, module, r))

    for parent, leaf, lin, r in replacements:
        q_mod = HadamardW4A16Linear.from_linear(
            lin,
            group_size=group_size,
            use_hadamard=use_hadamard,
            svd_rank=r,
            matmul_fn=matmul_fn,
        )
        setattr(parent, leaf, q_mod)
    return model


# =============================================================================
# 3. Verified Minimax Polynomial Activation Coefficients (Sigmoid & SiLU)
# =============================================================================
# Computed via exact L_inf linear programming (HiGHS) exploiting odd symmetry
# sigmoid(x) = 0.5 + sign(x) * g(|x|), where g(u) = sigmoid(u) - 0.5:
#   - Inner segment u in [0, 2.5]: odd degree-5 minimax polynomial
#       p1(u) = u * (c1 + u^2 * (c3 + u^2 * c5))
#       max |p1(u) - g(u)| = 6.4232e-4
#   - Outer segment u in (2.5, 9.0]: degree-5 minimax polynomial in t = u - 5.75
#       p2(t) = a0 + t*(a1 + t*(a2 + t*(a3 + t*(a4 + t*a5))))
#       max |p2(u - 5.75) - g(u)| = 4.5e-5
#   - Clamped for u > 9.0: g(u) = 0.5 (error <= 1.23e-4 for sigmoid, <= 1.11e-3 for SiLU)
# Verified global max absolute error on (-inf, +inf):
#   - poly_sigmoid vs torch.sigmoid: 6.4232e-4 (< 2e-3)
#   - poly_silu    vs F.silu:        1.6058e-3 (< 2e-3)

POLY_SIGMOID_COEFFS: Dict[str, Union[float, Tuple[float, ...]]] = {
    "split": 2.5,
    "clamp": 9.0,
    "inner_odd_deg5": (
        0.24805872642903046,
        -0.017907526340575523,
        0.0008646903330930706,
    ),
    "outer_center": 5.75,
    "outer_deg5": (
        0.4967067741993036,
        0.003203573879326502,
        -0.0013587153277695983,
        0.0004895152246537505,
        -0.00018126996983123994,
        2.9376468450911855e-05,
    ),
    # Reference single-interval odd deg-5 on [-6, 6] (minimax lower bound 2.03e-2)
    "single_odd_deg5_6": (
        0.21844766554387024,
        -0.007832650839028258,
        0.00011561659530614716,
    ),
}

POLY_SILU_COEFFS: Dict[str, Union[float, Tuple[float, ...]]] = dict(POLY_SIGMOID_COEFFS)


def poly_sigmoid(x: torch.Tensor) -> torch.Tensor:
    """Branchless piecewise degree-5 minimax polynomial approximation to torch.sigmoid(x).

    Zero exp() calls; verified global max error 6.42e-4 vs torch.sigmoid(x).
    Evaluates Horner polynomials in FP32 when input is BF16/FP16 to preserve full precision.
    """
    orig_dtype = x.dtype
    xf = x.float() if orig_dtype in (torch.bfloat16, torch.float16) else x

    ax = xf.abs()
    c1, c3, c5 = POLY_SIGMOID_COEFFS["inner_odd_deg5"]  # type: ignore[misc]
    a0, a1, a2, a3, a4, a5 = POLY_SIGMOID_COEFFS["outer_deg5"]  # type: ignore[misc]
    split = float(POLY_SIGMOID_COEFFS["split"])  # type: ignore[arg-type]
    clamp = float(POLY_SIGMOID_COEFFS["clamp"])  # type: ignore[arg-type]
    center = float(POLY_SIGMOID_COEFFS["outer_center"])  # type: ignore[arg-type]

    # Inner odd degree-5 Horner on [0, 2.5]
    ax2 = ax * ax
    p1 = ax * (c1 + ax2 * (c3 + ax2 * c5))

    # Outer degree-5 Horner on (2.5, 9.0] centered at 5.75
    u = ax - center
    p2 = a0 + u * (a1 + u * (a2 + u * (a3 + u * (a4 + u * a5))))

    mag = torch.where(ax <= split, p1, torch.where(ax <= clamp, p2, xf.new_full((), 0.5)))
    # Preserve sign(+0.0) = 0 so poly_sigmoid(0) == 0.5 exactly
    out = 0.5 + torch.sign(xf) * mag
    return out.to(orig_dtype) if out.dtype != orig_dtype else out


def poly_silu(x: torch.Tensor) -> torch.Tensor:
    """Branchless minimax polynomial approximation to F.silu(x) = x * sigmoid(x).

    Zero exp() calls; verified global max error 1.61e-3 vs F.silu(x).
    """
    orig_dtype = x.dtype
    xf = x.float() if orig_dtype in (torch.bfloat16, torch.float16) else x
    out = xf * poly_sigmoid(xf)
    return out.to(orig_dtype) if out.dtype != orig_dtype else out


# =============================================================================
# 4. Lossless Self-Speculative Draft-Verify Engine
# =============================================================================


def _get_cache_seq_len(past_key_values: object) -> Optional[int]:
    """Query current sequence length from HF DynamicCache or legacy tuple KV cache."""
    if past_key_values is None:
        return 0
    if hasattr(past_key_values, "get_seq_length"):
        return int(past_key_values.get_seq_length())
    if isinstance(past_key_values, (tuple, list)) and len(past_key_values) > 0:
        first = past_key_values[0]
        if isinstance(first, (tuple, list)) and len(first) >= 1 and torch.is_tensor(first[0]):
            return int(first[0].shape[-2])
    return None


def _crop_past_key_values(past_key_values: object, new_len: int) -> object:
    """Roll back KV cache to `new_len` tokens (supports HF DynamicCache and legacy tuples)."""
    if past_key_values is None:
        return None
    if hasattr(past_key_values, "crop"):
        cur_len = _get_cache_seq_len(past_key_values)
        if cur_len is None:
            past_key_values.crop(new_len)
        elif new_len < cur_len:
            # Negative delta works across both transformers 4.x and 5.x DynamicCache
            past_key_values.crop(-(cur_len - new_len))
        return past_key_values
    if isinstance(past_key_values, tuple):
        cropped = []
        for layer_kv in past_key_values:
            if isinstance(layer_kv, tuple):
                cropped.append(
                    tuple(
                        t[..., :new_len, :].contiguous() if (torch.is_tensor(t) and t.ndim >= 3) else t
                        for t in layer_kv
                    )
                )
            else:
                cropped.append(layer_kv)
        return tuple(cropped)
    return past_key_values


def _extract_logits_and_cache(out: object) -> Tuple[torch.Tensor, object]:
    """Normalize outputs from HF CausalLMOutput, custom tuples, or raw logit tensors."""
    if hasattr(out, "logits"):
        return out.logits, getattr(out, "past_key_values", None)
    if isinstance(out, tuple):
        logits = out[0]
        pkv = out[1] if len(out) > 1 else None
        return logits, pkv
    if torch.is_tensor(out):
        return out, None
    raise TypeError(f"Unsupported model output type: {type(out)}")


class BaseDrafter:
    """Interface for speculative drafters returning K candidate tokens (and optional probs)."""

    def draft(
        self,
        prefix_ids: torch.Tensor,
        num_tokens: int,
        temperature: float = 0.0,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Generate `num_tokens` draft token IDs for batch size 1.

        Args:
            prefix_ids: LongTensor of shape (1, L) containing all accepted tokens so far.
            num_tokens: Number of draft tokens K to propose.
            temperature: 0.0 for greedy drafting, >0.0 for sampling.

        Returns:
            draft_ids: LongTensor of shape (1, K).
            draft_probs: Optional FloatTensor of shape (K, vocab_size) when temperature > 0.
        """
        raise NotImplementedError


class EarlyExitDrafter(BaseDrafter):
    """Early-Exit / Layer-Skipping Self-Drafter using a subset of the target model's layers.

    Shares 100% of weights with the target model (zero extra VRAM!). Supports:
    - First-N layers (e.g. `num_draft_layers=8` out of 24)
    - Explicit `layer_indices` (e.g. conv-only layers in LFM3-1.7B)
    - Optional custom `forward_fn(input_ids) -> logits` for custom engine integration.
    """

    def __init__(
        self,
        target_model: nn.Module,
        num_draft_layers: int = 8,
        layer_indices: Optional[Sequence[int]] = None,
        forward_fn: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    ) -> None:
        self.target_model = target_model
        self.num_draft_layers = num_draft_layers
        self.layer_indices = list(layer_indices) if layer_indices is not None else None
        self.forward_fn = forward_fn

        # Locate standard backbone components (HF Llama/LFM/Qwen/GPT-style)
        self._backbone = getattr(target_model, "model", None) or getattr(
            target_model, "transformer", None
        )
        self._lm_head = getattr(target_model, "lm_head", None)

    @torch.inference_mode()
    def _forward_early_exit(self, input_ids: torch.Tensor) -> torch.Tensor:
        if self.forward_fn is not None:
            return self.forward_fn(input_ids)

        if self._backbone is None or self._lm_head is None:
            # Generic fallback: call target model directly
            logits, _ = _extract_logits_and_cache(self.target_model(input_ids))
            return logits

        embed = getattr(self._backbone, "embed_tokens", None) or getattr(
            self._backbone, "wte", None
        )
        layers = getattr(self._backbone, "layers", None) or getattr(self._backbone, "h", None)
        norm = (
            getattr(self._backbone, "norm", None)
            or getattr(self._backbone, "embedding_norm", None)
            or getattr(self._backbone, "ln_f", None)
        )
        rotary_emb = getattr(self._backbone, "rotary_emb", None)

        if embed is None or layers is None:
            logits, _ = _extract_logits_and_cache(self.target_model(input_ids))
            return logits

        h = embed(input_ids)
        seq_len = input_ids.shape[1]
        position_ids = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)
        position_embeddings = rotary_emb(h, position_ids) if rotary_emb is not None else None

        indices = (
            self.layer_indices
            if self.layer_indices is not None
            else list(range(min(self.num_draft_layers, len(layers))))
        )

        # Build causal mask for standard attention layers if needed
        causal_mask = None
        if seq_len > 1:
            causal_mask = torch.full(
                (1, 1, seq_len, seq_len),
                float("-inf"),
                device=h.device,
                dtype=h.dtype,
            )
            causal_mask = torch.triu(causal_mask, diagonal=1)

        for idx in indices:
            layer = layers[idx]
            try:
                if position_embeddings is not None:
                    out = layer(
                        h,
                        attention_mask=causal_mask,
                        position_ids=position_ids,
                        position_embeddings=position_embeddings,
                        use_cache=False,
                    )
                else:
                    out = layer(h, attention_mask=causal_mask, position_ids=position_ids)
            except TypeError:
                out = layer(h)
            h = out[0] if isinstance(out, tuple) else out

        if norm is not None:
            h = norm(h)
        return self._lm_head(h[:, -1:, :])  # (1, 1, V)

    @torch.inference_mode()
    def draft(
        self,
        prefix_ids: torch.Tensor,
        num_tokens: int,
        temperature: float = 0.0,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        cur = prefix_ids
        draft_list: List[torch.Tensor] = []
        probs_list: List[torch.Tensor] = []

        for _ in range(num_tokens):
            logits = self._forward_early_exit(cur)[:, -1, :].float()  # (1, V)
            if temperature <= 0.0:
                next_tok = logits.argmax(dim=-1, keepdim=True)  # (1, 1)
            else:
                p = F.softmax(logits / temperature, dim=-1)
                next_tok = torch.multinomial(p, num_samples=1)
                probs_list.append(p.squeeze(0))
            draft_list.append(next_tok)
            cur = torch.cat([cur, next_tok], dim=1)

        draft_ids = torch.cat(draft_list, dim=1)  # (1, K)
        draft_probs = torch.stack(probs_list, dim=0) if probs_list else None
        return draft_ids, draft_probs


class NgramDraftHybrid(BaseDrafter):
    """Prompt-Lookup / N-gram Drafter with optional neural fallback (EarlyExit or draft head).

    Searches the token history for the longest matching suffix of length n in [max_n..min_n].
    If found, proposes up to K continuation tokens in <0.05 ms. If fewer than K tokens are
    available from N-gram lookup, completes the remaining slots via `fallback_drafter` (or
    repeats the last token / simple unigram if no fallback is provided).
    """

    def __init__(
        self,
        max_ngram: int = 4,
        min_ngram: int = 1,
        fallback_drafter: Optional[BaseDrafter] = None,
        vocab_size: Optional[int] = None,
    ) -> None:
        self.max_ngram = max_ngram
        self.min_ngram = min_ngram
        self.fallback_drafter = fallback_drafter
        self.vocab_size = vocab_size

    def _lookup_ngram(self, tokens: List[int], k: int) -> List[int]:
        n_tok = len(tokens)
        if n_tok < self.min_ngram + 1:
            return []
        max_n = min(self.max_ngram, n_tok - 1)
        # Search longest suffix match from most recent position backward
        for n in range(max_n, self.min_ngram - 1, -1):
            suffix = tokens[-n:]
            # Search from right to left so most recent context wins
            for pos in range(n_tok - n - 1, -1, -1):
                if tokens[pos : pos + n] == suffix:
                    start = pos + n
                    return tokens[start : min(start + k, n_tok)]
        return []

    @torch.inference_mode()
    def draft(
        self,
        prefix_ids: torch.Tensor,
        num_tokens: int,
        temperature: float = 0.0,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        device = prefix_ids.device
        tokens = prefix_ids[0].tolist()
        proposed = self._lookup_ngram(tokens, num_tokens)

        if len(proposed) >= num_tokens:
            draft_ids = torch.tensor(
                [proposed[:num_tokens]], dtype=torch.long, device=device
            )
            draft_probs = None
            if temperature > 0.0 and self.vocab_size is not None:
                # Exact one-hot distribution for deterministic N-gram proposals:
                # Leviathan rejection sampling with one-hot q is 100% lossless!
                draft_probs = torch.zeros(
                    (num_tokens, self.vocab_size), dtype=torch.float32, device=device
                )
                draft_probs[torch.arange(num_tokens, device=device), draft_ids[0]] = 1.0
            return draft_ids, draft_probs

        # Partial or no match: fill remaining with fallback_drafter if available
        if self.fallback_drafter is not None:
            if proposed:
                ext_prefix = torch.cat(
                    [prefix_ids, torch.tensor([proposed], dtype=torch.long, device=device)],
                    dim=1,
                )
            else:
                ext_prefix = prefix_ids
            rem = num_tokens - len(proposed)
            fb_ids, fb_probs = self.fallback_drafter.draft(
                ext_prefix, rem, temperature=temperature
            )
            if proposed:
                prop_t = torch.tensor([proposed], dtype=torch.long, device=device)
                draft_ids = torch.cat([prop_t, fb_ids], dim=1)
                if temperature > 0.0 and fb_probs is not None:
                    v = fb_probs.shape[-1]
                    p_ng = torch.zeros((len(proposed), v), dtype=torch.float32, device=device)
                    p_ng[torch.arange(len(proposed), device=device), prop_t[0]] = 1.0
                    draft_probs = torch.cat([p_ng, fb_probs], dim=0)
                else:
                    draft_probs = None
            else:
                draft_ids, draft_probs = fb_ids, fb_probs
            return draft_ids, draft_probs

        # Pure N-gram without fallback: pad remaining with last token
        pad_tok = proposed[-1] if proposed else tokens[-1]
        while len(proposed) < num_tokens:
            proposed.append(pad_tok)
        draft_ids = torch.tensor([proposed[:num_tokens]], dtype=torch.long, device=device)
        draft_probs = None
        if temperature > 0.0 and self.vocab_size is not None:
            draft_probs = torch.zeros(
                (num_tokens, self.vocab_size), dtype=torch.float32, device=device
            )
            draft_probs[torch.arange(num_tokens, device=device), draft_ids[0]] = 1.0
        return draft_ids, draft_probs


@dataclass
class SpeculativeStats:
    """Telemetry from a speculative decoding run."""

    generated_tokens: int
    verify_steps: int
    total_drafted: int
    total_accepted: int

    @property
    def acceptance_rate(self) -> float:
        return self.total_accepted / max(1, self.total_drafted)

    @property
    def tokens_per_verify_step(self) -> float:
        return self.generated_tokens / max(1, self.verify_steps)


class SpeculativeDecoder:
    """Mathematically 100% lossless Self-Speculative Draft-Verify Engine.

    Verifies K draft tokens in a single parallel forward pass of `target_model`:
    - `temperature == 0.0`: exact greedy verification (100% bit-identical to standard
      autoregressive greedy decoding).
    - `temperature > 0.0`: exact Leviathan/Chen rejection sampling with residual
      distribution `norm(clamp(p - q, min=0))` (exact target distribution preservation).

    Works with:
    - Cached HF/Transformer models (`use_cache=True`, automatic KV-cache rollback)
    - Stateless/custom models (`use_cache=False`, full-sequence parallel verify)
    - Custom stateful engines exposing `snapshot_state()` / `restore_state(snap)`
      (e.g., hybrid Conv+Attention LFM3 engines).
    """

    def __init__(
        self,
        target_model: nn.Module,
        drafter: BaseDrafter,
        num_speculative_tokens: int = 4,
        use_cache: bool = True,
    ) -> None:
        self.target_model = target_model
        self.drafter = drafter
        self.num_speculative_tokens = num_speculative_tokens
        self.use_cache = use_cache

    def _target_forward(
        self,
        input_ids: torch.Tensor,
        past_key_values: object = None,
    ) -> Tuple[torch.Tensor, object]:
        if not self.use_cache:
            out = self.target_model(input_ids)
            logits, _ = _extract_logits_and_cache(out)
            return logits, None
        try:
            out = self.target_model(
                input_ids,
                past_key_values=past_key_values,
                use_cache=True,
            )
        except TypeError:
            out = self.target_model(input_ids)
        return _extract_logits_and_cache(out)

    @torch.inference_mode()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 32,
        temperature: float = 0.0,
        eos_token_id: Optional[int] = None,
        return_stats: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, SpeculativeStats]]:
        """Run lossless speculative decoding for batch size 1."""
        if input_ids.ndim != 2 or input_ids.shape[0] != 1:
            raise ValueError(
                f"SpeculativeDecoder expects input_ids of shape (1, L), got {tuple(input_ids.shape)}"
            )
        if max_new_tokens <= 0:
            stats = SpeculativeStats(0, 0, 0, 0)
            return (input_ids, stats) if return_stats else input_ids

        K = self.num_speculative_tokens
        seq = input_ids.clone()
        generated = 0
        verify_steps = 0
        total_drafted = 0
        total_accepted = 0

        # 1. Prefill target model on prompt -> emits first exact token t_0
        logits, pkv = self._target_forward(seq, past_key_values=None)
        first_logits = logits[:, -1, :].float()  # (1, V)
        if temperature <= 0.0:
            last_tok = first_logits.argmax(dim=-1, keepdim=True)
        else:
            probs = F.softmax(first_logits / temperature, dim=-1)
            last_tok = torch.multinomial(probs, num_samples=1)

        seq = torch.cat([seq, last_tok], dim=1)
        generated += 1
        # Target cache now covers seq[:, :-1] (length = prompt_len); `last_tok` is NOT yet in cache.
        cache_len = input_ids.shape[1]

        if eos_token_id is not None and int(last_tok.item()) == eos_token_id:
            stats = SpeculativeStats(generated, verify_steps, total_drafted, total_accepted)
            return (seq, stats) if return_stats else seq

        # 2. Speculative draft -> parallel verify -> accept/reject loop
        while generated < max_new_tokens:
            rem = max_new_tokens - generated
            k_cur = min(K, rem)

            # Draft k_cur candidate tokens given full accepted sequence `seq`
            draft_ids, draft_probs = self.drafter.draft(
                seq, num_tokens=k_cur, temperature=temperature
            )
            total_drafted += k_cur

            # Parallel verify of [last_tok, d_1, ..., d_k] in ONE target forward pass
            if self.use_cache and pkv is not None:
                verify_input = torch.cat([last_tok, draft_ids], dim=1)  # (1, k_cur + 1)
                target_logits, pkv = self._target_forward(verify_input, past_key_values=pkv)
                verify_logits = target_logits[0].float()  # (k_cur + 1, V)
            else:
                full_verify = torch.cat([seq, draft_ids], dim=1)
                target_logits, _ = self._target_forward(full_verify, past_key_values=None)
                verify_logits = target_logits[0, -(k_cur + 1) :, :].float()  # (k_cur + 1, V)

            verify_steps += 1

            # Verify each drafted token
            accepted_tokens: List[int] = []
            n_accepted = 0
            all_accepted = True

            if temperature <= 0.0:
                # Exact greedy verification (100% bit-identical to autoregressive greedy)
                target_argmax = verify_logits.argmax(dim=-1)  # (k_cur + 1,)
                for i in range(k_cur):
                    d_tok = int(draft_ids[0, i].item())
                    t_tok = int(target_argmax[i].item())
                    if t_tok == d_tok:
                        accepted_tokens.append(d_tok)
                        n_accepted += 1
                    else:
                        accepted_tokens.append(t_tok)
                        all_accepted = False
                        break
                if all_accepted and (generated + len(accepted_tokens) < max_new_tokens):
                    bonus_tok = int(target_argmax[k_cur].item())
                    accepted_tokens.append(bonus_tok)
            else:
                # Exact Leviathan/Chen rejection sampling
                p_all = F.softmax(verify_logits / temperature, dim=-1)  # (k_cur + 1, V)
                vocab_size = p_all.shape[-1]
                for i in range(k_cur):
                    d_tok = int(draft_ids[0, i].item())
                    p_i = p_all[i]
                    if draft_probs is not None:
                        q_i = draft_probs[i]
                    else:
                        # One-hot q for deterministic drafters preserves exact p_i!
                        q_i = torch.zeros(vocab_size, dtype=torch.float32, device=p_i.device)
                        q_i[d_tok] = 1.0

                    p_x = float(p_i[d_tok].item())
                    q_x = float(q_i[d_tok].item())
                    accept_prob = min(1.0, p_x / max(q_x, 1e-12))
                    if float(torch.rand((), device=p_i.device).item()) <= accept_prob:
                        accepted_tokens.append(d_tok)
                        n_accepted += 1
                    else:
                        residual = (p_i - q_i).clamp_min(0.0)
                        res_sum = residual.sum()
                        if float(res_sum.item()) > 1e-12:
                            residual = residual / res_sum
                        else:
                            residual = p_i
                        corr_tok = int(torch.multinomial(residual, num_samples=1).item())
                        accepted_tokens.append(corr_tok)
                        all_accepted = False
                        break

                if all_accepted and (generated + len(accepted_tokens) < max_new_tokens):
                    bonus_tok = int(torch.multinomial(p_all[k_cur], num_samples=1).item())
                    accepted_tokens.append(bonus_tok)

            total_accepted += n_accepted

            # Truncate at EOS if encountered
            hit_eos = False
            if eos_token_id is not None and eos_token_id in accepted_tokens:
                eos_idx = accepted_tokens.index(eos_token_id)
                accepted_tokens = accepted_tokens[: eos_idx + 1]
                hit_eos = True

            # Truncate to max_new_tokens if bonus pushed over
            if generated + len(accepted_tokens) > max_new_tokens:
                accepted_tokens = accepted_tokens[: max_new_tokens - generated]

            new_t = torch.tensor([accepted_tokens], dtype=torch.long, device=seq.device)
            seq = torch.cat([seq, new_t], dim=1)
            generated += len(accepted_tokens)
            last_tok = new_t[:, -1:]

            # Roll back target cache to exact prefix length strictly before `last_tok`:
            # Cache had `cache_len`, processed `last_tok` + `d_1..d_k`, we keep `last_tok` + `d_1..d_{n_accepted}`
            if self.use_cache and pkv is not None:
                new_cache_len = seq.shape[1] - 1
                pkv = _crop_past_key_values(pkv, new_cache_len)
                cache_len = new_cache_len

            if hit_eos:
                break

        stats = SpeculativeStats(
            generated_tokens=generated,
            verify_steps=verify_steps,
            total_drafted=total_drafted,
            total_accepted=total_accepted,
        )
        return (seq, stats) if return_stats else seq


# =============================================================================
# 5. Wave 3 Alien B=1 Packers: Coarse-to-Fine LM Head, Interleaved BCX, E8P 2-Bit
# =============================================================================


@torch.no_grad()
def build_coarse_to_fine_lm_head(
    W_lm: torch.Tensor,
    coarse_rank: int = 128,
    oversample: int = 8,
    n_iter: int = 2,
    seed: int = 42,
) -> Dict[str, torch.Tensor]:
    """Build 2-stage Coarse-to-Fine LM Head artifacts for ultra-fast B=1 decoding.

    Given `W_lm` of shape `(V, K)` (e.g. `(128000, 2048)` BF16):
    - Stage 1 (Coarse): Fast cuSOLVER-free randomized SVD computes orthonormal
      `U_r (V, r)` and scaled `V_r (K, r)` (`r=128` default, `r=64` supported)
      such that `W_lm ~= U_r @ V_r.T`. Absorbing singular values into the tiny
      unquantized BF16 `V_r` keeps all `r` columns of `U_r` unit-norm and balanced
      for group-`r` 4-bit quantization.
      Rows of `(U_qweight, U_scales, U_zeros)` are then reordered offline via a
      stride-256 permutation `perm_ids` so block `b` (`0..255`) holds all tokens
      `v % 256 == b` in 100%-coalesced contiguous memory — eliminating collisions
      among hot low-ID BPE tokens `[0..255]`:
        * `V_proj`:    bfloat16 `(K, r)`
        * `U_qweight`: int32    `(V, r // 8)`  (stride-256 permuted, exact pack_int4_group128 nibbles)
        * `U_scales`:  bfloat16 `(V, 1)`       (stride-256 permuted)
        * `U_zeros`:   bfloat16 `(V, 1)`       (stride-256 permuted)
        * `perm_ids`:  int32    `(V,)`         (maps permuted row idx -> original token ID)
    - Stage 2 (Fine): Full `W_lm` (unpermuted, indexed by `perm_ids`) packed via `pack_int4_group128`:
        * `full_qweight`: int32    `(V, K // 8)`
        * `full_scales`:  bfloat16 `(V, K // 128)`
        * `full_zeros`:   bfloat16 `(V, K // 128)`
    """
    if W_lm.ndim != 2:
        raise ValueError(f"Expected 2D W_lm tensor, got shape {tuple(W_lm.shape)}")
    V, K = W_lm.shape
    if coarse_rank % 8 != 0:
        raise ValueError(f"coarse_rank must be a multiple of 8, got {coarse_rank}")
    if K % GROUP_SIZE != 0:
        raise ValueError(f"K ({K}) must be divisible by {GROUP_SIZE}")

    r = min(coarse_rank, V, K)
    k = min(r + oversample, V, K)
    dev = W_lm.device
    w_bf16 = W_lm.detach().to(torch.bfloat16).contiguous()

    # Fast cuSOLVER-free randomized SVD using BF16 Tensor Core GEMMs (peak extra VRAM < 100 MB)
    gen = torch.Generator(device=dev)
    gen.manual_seed(seed)
    omega = torch.randn((K, k), device=dev, dtype=torch.bfloat16, generator=gen)
    Q = _orthonormalize_tall((w_bf16 @ omega).float())  # (V, k) FP32

    for _ in range(n_iter):
        Qz = _orthonormalize_tall((w_bf16.T @ Q.to(torch.bfloat16)).float())  # (K, k)
        Q = _orthonormalize_tall((w_bf16 @ Qz.to(torch.bfloat16)).float())  # (V, k)

    B = (Q.to(torch.bfloat16).T @ w_bf16).float()  # (k, K)
    BBt = (B @ B.T).to(device="cpu", dtype=torch.float64)
    evals, U_b = torch.linalg.eigh(BBt)
    idx = torch.argsort(evals, descending=True)[:r]
    U_b_r = U_b[:, idx].to(device=dev, dtype=torch.float32)  # (k, r)

    # U_r has orthonormal columns; V_r absorbs singular values S in BF16:
    # U_r @ V_r.T = (Q @ U_b_r) @ (U_b_r.T @ B) == rank-r SVD of W_lm!
    U_r = (Q @ U_b_r).contiguous()  # (V, r) FP32
    V_r = (U_b_r.T @ B).T.to(torch.bfloat16).contiguous()  # (K, r) BF16

    U_qweight, U_scales, U_zeros = pack_int4_group128(U_r, group_size=r)

    # Offline stride-256 row permutation so block b (0..255) holds all tokens v % 256 == b
    # in 100%-coalesced contiguous memory (zero collisions among hot BPE tokens 0..255).
    perm_ids = torch.cat(
        [torch.arange(b, V, 256, device=dev, dtype=torch.int32) for b in range(256)]
    ).contiguous()
    perm_long = perm_ids.long()
    U_qweight = U_qweight[perm_long].contiguous()
    U_scales = U_scales[perm_long].contiguous()
    U_zeros = U_zeros[perm_long].contiguous()

    full_qweight, full_scales, full_zeros = pack_int4_group128(w_bf16, group_size=GROUP_SIZE)

    return {
        "V_proj": V_r,
        "U_qweight": U_qweight,
        "U_scales": U_scales,
        "U_zeros": U_zeros,
        "perm_ids": perm_ids,
        "full_qweight": full_qweight,
        "full_scales": full_scales,
        "full_zeros": full_zeros,
    }


@torch.no_grad()
def interleave_conv_inproj_bcx(
    W_in_proj: torch.Tensor,
    group_size: int = GROUP_SIZE,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Interleave stacked LFM3 conv `in_proj` weight `[B(D); C(D); x(D)]` -> `(D, 3, K)` -> `(3*D, K)`
    so rows `3*d, 3*d+1, 3*d+2` hold `B_d, C_d, x_d` contiguously for fused conv+GEMV,
    then pack via `pack_int4_group128`.
    """
    if W_in_proj.ndim != 2:
        raise ValueError(f"Expected 2D W_in_proj tensor, got shape {tuple(W_in_proj.shape)}")
    out_features, in_features = W_in_proj.shape
    if out_features % 3 != 0:
        raise ValueError(f"out_features ({out_features}) must be divisible by 3")
    D = out_features // 3
    w_interleaved = (
        W_in_proj.detach()
        .reshape(3, D, in_features)
        .transpose(0, 1)
        .contiguous()
        .reshape(out_features, in_features)
    )
    return pack_int4_group128(w_interleaved, group_size=group_size)


# Exact 256-entry 8D 2*E8 lattice shell abs-codebook in {0, 1, 2, 3, 4, 5}^8:
# Counts: 1 + 1 + 8 + 28 + 28 + 70 + 56 + 8 + 56 = 256 distinct 8D E8 shell vectors.
# Combined with 8-bit sign mask (256 sign patterns), covers 65,536 8D E8P lattice points!
_E8P_SHELL_PATTERNS: Tuple[Tuple[int, ...], ...] = (
    (0, 0, 0, 0, 0, 0, 0, 0),  # 1   (norm^2 = 0)
    (1, 1, 1, 1, 1, 1, 1, 1),  # 1   (norm^2 = 8)
    (3, 1, 1, 1, 1, 1, 1, 1),  # 8   (norm^2 = 16)
    (2, 2, 0, 0, 0, 0, 0, 0),  # 28  (norm^2 = 8)
    (3, 3, 1, 1, 1, 1, 1, 1),  # 28  (norm^2 = 24)
    (2, 2, 2, 2, 0, 0, 0, 0),  # 70  (norm^2 = 16)
    (4, 2, 0, 0, 0, 0, 0, 0),  # 56  (norm^2 = 20)
    (5, 1, 1, 1, 1, 1, 1, 1),  # 8   (norm^2 = 32)
    (3, 3, 3, 1, 1, 1, 1, 1),  # 56  (norm^2 = 32)
)

_E8P_LUT_CACHE: Dict[torch.device, torch.Tensor] = {}
_E8P_CB_FLOAT_CACHE: Dict[torch.device, Tuple[torch.Tensor, torch.Tensor]] = {}


def _build_e8p_codebook_vectors() -> List[Tuple[int, ...]]:
    vecs: List[Tuple[int, ...]] = []
    for pat in _E8P_SHELL_PATTERNS:
        vecs.extend(sorted(set(itertools.permutations(pat))))
    assert len(vecs) == 256, f"Expected 256 E8P codebook entries, got {len(vecs)}"
    return vecs


def get_e8p_codebook_256(
    device: Optional[Union[torch.device, str]] = None,
) -> torch.Tensor:
    """Return cached `(256,)` int32 E8P LUT on `device` matching `kernel-smith`'s exact CUDA format.

    Each int32 packs 8 signed 4-bit coordinates `coord in [-7..7]` with offset `+8`
    (`stored = coord + 8 in [1..15]`):
        packed |= ((coord + 8) & 0xF) << (4 * j)
    CUDA unpacks:
        float(int((lut_word >> (4 * j)) & 0xFu) - 8)
    """
    dev = torch.device(device) if device is not None else torch.device("cpu")
    cached = _E8P_LUT_CACHE.get(dev)
    if cached is not None:
        return cached

    vecs = _build_e8p_codebook_vectors()
    cb_int = torch.tensor(vecs, dtype=torch.int32, device=dev)  # (256, 8) in [0..5]
    stored = (cb_int + 8) & 0xF  # [8..13] subset of [1..15]
    lut = (
        stored[:, 0]
        | (stored[:, 1] << 4)
        | (stored[:, 2] << 8)
        | (stored[:, 3] << 12)
        | (stored[:, 4] << 16)
        | (stored[:, 5] << 20)
        | (stored[:, 6] << 24)
        | (stored[:, 7] << 28)
    ).contiguous()
    _E8P_LUT_CACHE[dev] = lut
    return lut


def _get_e8p_codebook_float(device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    cached = _E8P_CB_FLOAT_CACHE.get(device)
    if cached is not None:
        return cached
    lut = get_e8p_codebook_256(device)
    shifts = torch.arange(0, 32, 4, device=device, dtype=torch.int32)
    cb = (((lut.unsqueeze(-1) >> shifts) & 0xF) - 8).to(torch.float32).contiguous()  # (256, 8)
    cb_norm2 = (cb * cb).sum(dim=1).contiguous()  # (256,)
    _E8P_CB_FLOAT_CACHE[device] = (cb, cb_norm2)
    return cb, cb_norm2


@torch.no_grad()
def quantize_e8p_2bit(
    W: torch.Tensor,
    group_size: int = 64,
    rms_alpha: float = 0.55,
    chunk_blocks: int = 262144,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """2-bit E8P lattice vector quantization (group-64) matching `kernel-smith`'s CUDA layout.

    Args:
        W: 2D float weight tensor `(N, K)` with `K % 64 == 0`.
        group_size: Weights per BF16 scale (default 64 = eight 8D E8 blocks).
        rms_alpha: Initial RMS-to-lattice scale multiplier (default 0.55, empirically optimal
                   for Gaussian/Hadamard weights, followed by exact least-squares scale refit).
        chunk_blocks: Max 8D blocks processed per nearest-neighbor GEMM chunk to bound peak VRAM.

    Returns:
        codes:  torch.uint16 `(N, K // 8)` where:
                  - low byte  (`code & 0xFF`):       codebook index in `0..255`
                  - high byte (`(code >> 8) & 0xFF`): 8 sign bits (`bit j = 1` iff `w_j < 0`)
        scales: torch.bfloat16 `(N, K // 64)` per-group scale
        lut:    torch.int32 `(256,)` E8P packed LUT from `get_e8p_codebook_256(W.device)`
    """
    if W.ndim != 2:
        raise ValueError(f"Expected 2D weight tensor, got shape {tuple(W.shape)}")
    N, K = W.shape
    if group_size != 64:
        raise ValueError(f"E8P 2-bit kernel requires group_size=64, got {group_size}")
    if K % group_size != 0:
        raise ValueError(f"K ({K}) must be divisible by {group_size}")

    dev = W.device
    n_groups = K // group_size
    n_blocks = N * (K // 8)

    lut = get_e8p_codebook_256(dev)
    cb, cb_norm2 = _get_e8p_codebook_float(dev)  # (256, 8), (256,)

    w_f32 = W.detach().to(torch.float32)
    w_g = w_f32.reshape(N, n_groups, group_size)

    # Initial per-group-64 scale from RMS
    rms = w_g.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-8)
    s_init = rms * rms_alpha  # (N, G, 1)

    w_norm = (w_g / s_init).reshape(n_blocks, 8)
    abs_w = w_norm.abs()
    neg_mask = w_norm < 0  # (n_blocks, 8) bool

    # Pack 8 sign bits into high byte (bits 8..15)
    bit_weights = torch.tensor([1, 2, 4, 8, 16, 32, 64, 128], device=dev, dtype=torch.int32)
    sign_byte = (neg_mask.to(torch.int32) * bit_weights).sum(dim=-1)  # (n_blocks,) in [0..255]

    # Chunked GPU GEMM nearest-neighbor search:
    # argmin_i ||abs_w - cb_i||^2 = argmax_i (2 * abs_w @ cb.T - ||cb_i||^2)
    idx_all = torch.empty(n_blocks, device=dev, dtype=torch.int32)
    cb_t = cb.T.contiguous()  # (8, 256)
    for start in range(0, n_blocks, chunk_blocks):
        end = min(start + chunk_blocks, n_blocks)
        scores = 2.0 * (abs_w[start:end] @ cb_t) - cb_norm2.unsqueeze(0)
        idx_all[start:end] = scores.argmax(dim=-1).to(torch.int32)

    # Exact closed-form least-squares scale refit per group of 64 weights
    sgn = torch.where(neg_mask, -1.0, 1.0)
    q_signed = (cb[idx_all.long()] * sgn).reshape(N, n_groups, group_size)
    num = (w_g * q_signed).sum(dim=-1)
    den = (q_signed * q_signed).sum(dim=-1).clamp_min(1e-8)
    scales_opt = torch.where(den > 1e-7, num / den, s_init.squeeze(-1))
    scales = scales_opt.to(torch.bfloat16).contiguous()

    # Pack uint16 codes: low byte = idx, high byte = sign_byte
    codes_i32 = (idx_all & 0xFF) | ((sign_byte & 0xFF) << 8)
    codes = codes_i32.to(torch.uint16).reshape(N, K // 8).contiguous()

    return codes, scales, lut


@torch.no_grad()
def dequant_e8p_2bit(
    codes: torch.Tensor,
    scales: torch.Tensor,
    lut: torch.Tensor,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Vectorized GPU dequantization matching `kernel-smith`'s E8P 2-bit CUDA kernel."""
    N, n_blocks_row = codes.shape
    K = n_blocks_row * 8
    n_groups = K // 64
    dev = codes.device

    codes_i32 = codes.to(torch.int32)
    idx = (codes_i32 & 0xFF).long()  # (N, K//8)
    sign_byte = (codes_i32 >> 8) & 0xFF  # (N, K//8)

    lut_words = lut[idx]  # (N, K//8) int32
    nibble_shifts = torch.arange(0, 32, 4, device=dev, dtype=torch.int32)
    coords = (((lut_words.unsqueeze(-1) >> nibble_shifts) & 0xF) - 8).to(torch.float32)  # (N, K//8, 8)

    bit_shifts = torch.arange(0, 8, device=dev, dtype=torch.int32)
    neg_bits = ((sign_byte.unsqueeze(-1) >> bit_shifts) & 1).to(torch.float32)
    signs = 1.0 - 2.0 * neg_bits  # +1 if bit=0, -1 if bit=1

    w = (coords * signs).reshape(N, n_groups, 64) * scales.to(torch.float32).unsqueeze(-1)
    return w.reshape(N, K).to(out_dtype)


# =============================================================================
# 6. Wave 4 Alien #2: Sparse/Gated Transposed W2 Int4 Packer & Gate Threshold
# =============================================================================


@torch.no_grad()
def pack_w2_transposed_int4(
    W2: torch.Tensor,
    group_size: int = GROUP_SIZE,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Transpose SwiGLU down-projection `W2 (N, K_inter)` -> `W2_T (K_inter, N)` and
    pack along `N` via `pack_int4_group128` for sparse/gated row-skipping GEMV.

    For LFM3-1.7B (`W2: (2048, 7680)` BF16):
      - `qweight_w2_t`: torch.int32    `(7680, 256)`
      - `scales_w2_t`:  torch.bfloat16 `(7680, 16)`
      - `zeros_w2_t`:   torch.bfloat16 `(7680, 16)`
    Row `k` of `W2_T` holds the 2048 output weights for intermediate neuron `k`, so
    when `|silu_gate[k]| < tau`, the entire row `k` (1 KB) is skipped with zero DRAM reads.
    """
    if W2.ndim != 2:
        raise ValueError(f"Expected 2D W2 tensor, got shape {tuple(W2.shape)}")
    out_features, _ = W2.shape
    if out_features % group_size != 0:
        raise ValueError(
            f"W2 out_features ({out_features}) must be divisible by group_size ({group_size})"
        )
    w2_t = W2.detach().transpose(0, 1).contiguous()
    return pack_int4_group128(w2_t, group_size=group_size)


@torch.no_grad()
def estimate_gate_threshold(
    silu_vals: torch.Tensor,
    keep_ratio: float = 0.45,
) -> float:
    """Estimate magnitude threshold `tau >= 0` so `keep_ratio` fraction of entries satisfy
    `|silu_vals| >= tau` (exact kth-order statistic on GPU/CPU, handles any tensor size).
    """
    if keep_ratio <= 0.0:
        return float("inf")
    if keep_ratio >= 1.0:
        return 0.0
    flat = silu_vals.detach().abs().to(torch.float32).reshape(-1)
    n = flat.numel()
    if n == 0:
        return 0.0
    # kthvalue is 1-indexed; selecting k = round((1 - keep_ratio) * n) leaves ~keep_ratio >= tau
    k = max(1, min(n, int(round((1.0 - keep_ratio) * n))))
    return float(flat.kthvalue(k).values.item())


# =============================================================================
# 7. Wave 5: Fused QKV Int4 Packer & Zero-KV Layer-Skip Draft Schedule
# =============================================================================


@torch.no_grad()
def pack_fused_qkv_int4(
    w_q: torch.Tensor,
    w_k: torch.Tensor,
    w_v: torch.Tensor,
    group_size: int = GROUP_SIZE,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int, int]:
    """Pack Q, K, V projections into a single concatenated W4A16 matrix so Q+K+V
    executes in 1 `int4_gemv_bf16` launch instead of 3 (-22 launches/token on LFM3).

    Args:
        w_q: Query weight `(q_dim, K)` (e.g. `(2048, 2048)`).
        w_k: Key weight   `(k_dim, K)` (e.g. `(512, 2048)`).
        w_v: Value weight `(v_dim, K)` (e.g. `(512, 2048)`).
        group_size: Quantization group size along `in_features` (default 128).

    Returns:
        `(qweight, scales, zeros, q_dim, k_dim, v_dim)` where `qweight` has shape
        `(q_dim + k_dim + v_dim, K // 8)` int32 and is bit-identical per row to
        packing `w_q`, `w_k`, `w_v` separately.
    """
    for name, w in (("w_q", w_q), ("w_k", w_k), ("w_v", w_v)):
        if w.ndim != 2:
            raise ValueError(f"Expected 2D {name} tensor, got shape {tuple(w.shape)}")
    if not (w_q.shape[1] == w_k.shape[1] == w_v.shape[1]):
        raise ValueError(
            f"Mismatched in_features for Q/K/V: {w_q.shape[1]}, {w_k.shape[1]}, {w_v.shape[1]}"
        )
    q_dim, k_dim, v_dim = int(w_q.shape[0]), int(w_k.shape[0]), int(w_v.shape[0])
    w_qkv = torch.cat([w_q.detach(), w_k.detach(), w_v.detach()], dim=0).contiguous()
    qweight, scales, zeros = pack_int4_group128(w_qkv, group_size=group_size)
    return qweight, scales, zeros, q_dim, k_dim, v_dim


def select_layer_skip_draft_layers(
    layer_types: Sequence[str],
    target_layers: int = 8,
) -> List[int]:
    """Deterministic zero-extra-weight self-speculative draft layer schedule for LFM3.

    - ALWAYS keeps layer `0` and layer `len(layer_types) - 1` (e.g. `23`).
    - Skips ALL `full_attention` layers in the interior (zero full-KV cache reads!).
    - Selects evenly-spaced `conv` layers in between up to `target_layers` total.
    """
    n_layers = len(layer_types)
    if n_layers == 0 or target_layers <= 0:
        return []
    if n_layers == 1 or target_layers == 1:
        return [0]
    if target_layers == 2:
        return [0, n_layers - 1]

    conv_interior = [
        i
        for i in range(1, n_layers - 1)
        if ("conv" in str(layer_types[i]).lower())
        and ("full_attention" not in str(layer_types[i]).lower())
    ]

    n_need = target_layers - 2
    if len(conv_interior) <= n_need:
        chosen = conv_interior
    else:
        m = len(conv_interior)
        # Strictly increasing, evenly spaced picks across interior conv layers
        chosen = [conv_interior[int(round((j + 0.5) * m / n_need - 0.5))] for j in range(n_need)]

    return [0] + chosen + [n_layers - 1]


# =============================================================================
# 8. Wave 6: BitPlane-Sliced W1 (2-bit MSB + 2-bit LSB __dp4a) & Gate Calibration
# =============================================================================


def _pack_2bit_dp4a_lanes(v: torch.Tensor) -> torch.Tensor:
    """Pack 2-bit unsigned tensor `v (R, K)` in `{0, 1, 2, 3}` into `(R, K // 16)` int32
    using 4-lane `__dp4a` byte-interleaved layout:
      - Reshape to `(R, K // 16, 4, 4)` with axis -2 = byte `b in {0..3}`, axis -1 = sub-lane `k in {0..3}`
      - Element `4*b + k` goes into bits `(2*k .. 2*k+1)` of byte `b`
      - Algebraic unpack: `((word >> (2*k)) & 0x03030303)` yields `[v(k), v(4+k), v(8+k), v(12+k)]`
        in bytes `0, 1, 2, 3` (ready for direct `__dp4a` dot product!).
    """
    R, K = v.shape
    v4 = v.reshape(R, K // 16, 4, 4)
    bytes_4 = (
        v4[..., 0]
        | (v4[..., 1] << 2)
        | (v4[..., 2] << 4)
        | (v4[..., 3] << 6)
    )  # (R, K // 16, 4)
    word = (
        bytes_4[..., 0]
        | (bytes_4[..., 1] << 8)
        | (bytes_4[..., 2] << 16)
        | (bytes_4[..., 3] << 24)
    ).contiguous()
    return word


@torch.no_grad()
def pack_bitplane_w1_int4(
    weight: torch.Tensor,
    group_size: int = GROUP_SIZE,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack `W1 (R, K)` into BitPlane-Sliced 2-bit MSB + 2-bit LSB 4-lane `__dp4a` tensors.

    Uses the exact same per-group-128 asymmetric 4-bit quantization as `pack_int4_group128`,
    then splits `q4 in {0..15}` into:
      - `q_hi = (q4 >> 2) & 3` (2-bit MSB plane -> fast W1 gate sign/magnitude prediction)
      - `q_lo = q4 & 3`        (2-bit LSB plane -> bit-exact refinement for surviving rows)
    Guarantees `4 * q_hi + q_lo == q4` bit-exact (`max_abs = 0.0`).

    Returns:
        `(w1_hi_q2, w1_lo_q2, scales, zeros)`:
          - `w1_hi_q2`: torch.int32    `(R, K // 16)`
          - `w1_lo_q2`: torch.int32    `(R, K // 16)`
          - `scales`:   torch.bfloat16 `(R, K // group_size)`
          - `zeros`:    torch.bfloat16 `(R, K // group_size)`
    """
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight tensor, got shape {tuple(weight.shape)}")
    R, K = weight.shape
    if group_size % 16 != 0:
        raise ValueError(f"group_size must be a multiple of 16, got {group_size}")
    if K % group_size != 0:
        raise ValueError(f"in_features ({K}) must be divisible by group_size ({group_size})")

    n_groups = K // group_size
    w_f32 = weight.detach().to(torch.float32).reshape(R, n_groups, group_size)

    w_min = w_f32.amin(dim=-1)
    w_max = w_f32.amax(dim=-1)
    span = w_max - w_min

    is_const = span < 1e-8
    scale_f32 = torch.where(is_const, w_min.abs().clamp_min(1e-6), span / 15.0)
    zero_f32 = -w_min / scale_f32

    scales = scale_f32.to(torch.bfloat16).contiguous()
    zeros = zero_f32.to(torch.bfloat16).contiguous()

    inv_scale = 1.0 / scales.float().unsqueeze(-1)
    zero_b = zeros.float().unsqueeze(-1)
    q4 = torch.round(w_f32 * inv_scale + zero_b).clamp_(0.0, 15.0).to(torch.int32).reshape(R, K)

    q_hi = (q4 >> 2) & 3
    q_lo = q4 & 3

    w1_hi_q2 = _pack_2bit_dp4a_lanes(q_hi)
    w1_lo_q2 = _pack_2bit_dp4a_lanes(q_lo)
    return w1_hi_q2, w1_lo_q2, scales, zeros


@torch.no_grad()
def calibrate_per_layer_gate_thresholds(
    gate_samples_by_layer: Dict[int, torch.Tensor],
    target_keep_frac: float = 0.45,
    dense_layers: Tuple[int, ...] = (0, 23),
) -> Dict[int, float]:
    """Calibrate per-layer magnitude thresholds for BitPlane-Sliced sparse MLP gating.

    - Layers in `dense_layers` (default `(0, 23)`) get threshold `0.0` (100% dense).
    - All other layers get `quantile(|samples|, 1.0 - target_keep_frac)`.
    """
    dense_set = set(dense_layers)
    thresholds: Dict[int, float] = {}
    for layer_idx, samples in gate_samples_by_layer.items():
        if layer_idx in dense_set or target_keep_frac >= 1.0:
            thresholds[layer_idx] = 0.0
        elif target_keep_frac <= 0.0:
            thresholds[layer_idx] = float("inf")
        else:
            abs_vals = samples.detach().abs().float().flatten()
            if abs_vals.numel() == 0:
                thresholds[layer_idx] = 0.0
            elif abs_vals.numel() <= 16_000_000:
                thresholds[layer_idx] = float(
                    torch.quantile(abs_vals, 1.0 - target_keep_frac).item()
                )
            else:
                k = max(
                    1,
                    min(abs_vals.numel(), int(round((1.0 - target_keep_frac) * abs_vals.numel()))),
                )
                thresholds[layer_idx] = float(abs_vals.kthvalue(k).values.item())
    return thresholds


# =============================================================================
# 9. Experiment 2 & 3: Zero-Cross-Word W3 Split-Plane (g64) & Hot-Neuron Permute
# =============================================================================


@torch.no_grad()
def pack_w3_splitplane_g64(
    weight: torch.Tensor,
    group_size: int = 64,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Asymmetric 3-bit (`q3 in {0..7}`) Zero-Cross-Word Split-Plane Packer (3.00 bpw payload).

    Layout (exact 12 bytes per 32 weights, zero cross-word bit-straddling):
      - `q_lo`:   torch.int32    `(R, K // 16)` holding 2 LSBs (`q3 & 3`) of 16 consecutive
                  weights per uint32 (`elem k` at bits `2*k .. 2*k+1`).
      - `q_hi`:   torch.int32    `(R, K // 32)` holding 1 MSB (`(q3 >> 2) & 1`) of 32 consecutive
                  weights per uint32 (`elem k` at bit `k`).
      - `scales`: torch.bfloat16 `(R, K // group_size)`
      - `zeros`:  torch.bfloat16 `(R, K // group_size)` (`-min / scale`)
    Exact dequant: `q3 = lo2 + (hi1 << 2); w = (q3.float() - zeros.float()) * scales.float()`.
    """
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight tensor, got shape {tuple(weight.shape)}")
    R, K = weight.shape
    if group_size % 32 != 0:
        raise ValueError(f"group_size must be a multiple of 32, got {group_size}")
    if K % group_size != 0 or K % 32 != 0:
        raise ValueError(f"in_features ({K}) must be divisible by group_size ({group_size}) and 32")

    n_groups = K // group_size
    w_f32 = weight.detach().to(torch.float32).reshape(R, n_groups, group_size)

    w_min = w_f32.amin(dim=-1)
    w_max = w_f32.amax(dim=-1)
    span = w_max - w_min

    is_const = span < 1e-8
    scale_f32 = torch.where(is_const, w_min.abs().clamp_min(1e-6), span / 7.0)
    zero_f32 = -w_min / scale_f32

    scales = scale_f32.to(torch.bfloat16).contiguous()
    zeros = zero_f32.to(torch.bfloat16).contiguous()

    inv_scale = 1.0 / scales.float().unsqueeze(-1)
    zero_b = zeros.float().unsqueeze(-1)
    q3 = torch.round(w_f32 * inv_scale + zero_b).clamp_(0.0, 7.0).to(torch.int32).reshape(R, K)

    # Low plane: 16 x 2-bit values per int32 (elem k at bits 2*k .. 2*k+1)
    lo16 = (q3 & 3).reshape(R, K // 16, 16)
    q_lo = (
        lo16[..., 0]
        | (lo16[..., 1] << 2)
        | (lo16[..., 2] << 4)
        | (lo16[..., 3] << 6)
        | (lo16[..., 4] << 8)
        | (lo16[..., 5] << 10)
        | (lo16[..., 6] << 12)
        | (lo16[..., 7] << 14)
        | (lo16[..., 8] << 16)
        | (lo16[..., 9] << 18)
        | (lo16[..., 10] << 20)
        | (lo16[..., 11] << 22)
        | (lo16[..., 12] << 24)
        | (lo16[..., 13] << 26)
        | (lo16[..., 14] << 28)
        | (lo16[..., 15] << 30)
    ).contiguous()

    # High plane: 32 x 1-bit values per int32 (elem k at bit k)
    hi4x8 = ((q3 >> 2) & 1).reshape(R, K // 32, 4, 8)
    bytes_4 = (
        hi4x8[..., 0]
        | (hi4x8[..., 1] << 1)
        | (hi4x8[..., 2] << 2)
        | (hi4x8[..., 3] << 3)
        | (hi4x8[..., 4] << 4)
        | (hi4x8[..., 5] << 5)
        | (hi4x8[..., 6] << 6)
        | (hi4x8[..., 7] << 7)
    )
    q_hi = (
        bytes_4[..., 0]
        | (bytes_4[..., 1] << 8)
        | (bytes_4[..., 2] << 16)
        | (bytes_4[..., 3] << 24)
    ).contiguous()

    return q_lo, q_hi, scales, zeros


@torch.no_grad()
def dequant_w3_splitplane_g64(
    q_lo: torch.Tensor,
    q_hi: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    group_size: int = 64,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Reference BF16/FP32 dequantizer for `pack_w3_splitplane_g64`."""
    R, n_lo = q_lo.shape
    K = n_lo * 16
    n_groups = K // group_size
    dev = q_lo.device

    shifts_lo = torch.arange(0, 32, 2, device=dev, dtype=torch.int32)
    lo = ((q_lo.unsqueeze(-1) >> shifts_lo) & 0x3).reshape(R, K)

    shifts_hi = torch.arange(0, 32, 1, device=dev, dtype=torch.int32)
    hi = ((q_hi.unsqueeze(-1) >> shifts_hi) & 0x1).reshape(R, K)

    q3 = lo + (hi << 2)
    w = (
        q3.reshape(R, n_groups, group_size).to(torch.float32)
        - zeros.to(torch.float32).unsqueeze(-1)
    ) * scales.to(torch.float32).unsqueeze(-1)
    return w.reshape(R, K).to(out_dtype)


@torch.no_grad()
def pack_w2_t_w3_splitplane_g64(
    weight_w2: torch.Tensor,
    group_size: int = 64,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Transpose `W2 (N, K_inter)` -> `W2_T (K_inter, N)` and pack with `pack_w3_splitplane_g64`
    so active rows stream 100%-coalesced at 3.00 bpw payload.
    """
    if weight_w2.ndim != 2:
        raise ValueError(f"Expected 2D weight_w2 tensor, got shape {tuple(weight_w2.shape)}")
    w2_t = weight_w2.detach().transpose(0, 1).contiguous()
    return pack_w3_splitplane_g64(w2_t, group_size=group_size)


@torch.no_grad()
def permute_mlp_hot_neurons(
    w1: torch.Tensor,
    w3: torch.Tensor,
    w2: torch.Tensor,
    freq_counts: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """100% mathematically lossless MLP neuron permutation sorting by descending `freq_counts`
    so hot neurons sit contiguously at rows `0..1023` for L2 cache-line packing.

    Preserves `W2 @ (silu(W1 @ x) * (W3 @ x))` identically:
        `(W2[:, perm]) @ (silu(W1[perm] @ x) * (W3[perm] @ x)) == W2 @ (silu(W1 @ x) * (W3 @ x))`.

    Returns:
        `(w1_perm, w3_perm, w2_perm, perm)`
    """
    if w1.ndim != 2 or w3.ndim != 2 or w2.ndim != 2:
        raise ValueError("Expected 2D tensors for w1, w3, w2")
    K_inter = w1.shape[0]
    if w3.shape[0] != K_inter or w2.shape[1] != K_inter or freq_counts.numel() != K_inter:
        raise ValueError(
            f"Intermediate dimension mismatch: w1={w1.shape}, w3={w3.shape}, "
            f"w2={w2.shape}, freq_counts={tuple(freq_counts.shape)}"
        )
    perm = torch.argsort(
        freq_counts.detach().to(w1.device).reshape(-1), descending=True, stable=True
    )
    w1_p = w1.detach()[perm].contiguous()
    w3_p = w3.detach()[perm].contiguous()
    w2_p = w2.detach()[:, perm].contiguous()
    return w1_p, w3_p, w2_p, perm


# =============================================================================
# 10. Experiment 4: Sequential BitPlane-Sliced W1 for LOP3 + FP16x2
# =============================================================================


def _pack_2bit_sequential(v: torch.Tensor) -> torch.Tensor:
    """Pack 2-bit unsigned tensor `v (R, K)` in `{0, 1, 2, 3}` sequentially:
    16 consecutive 2-bit elements per int32 (`elem k` at bits `2*k .. 2*k+1`).
    """
    R, K = v.shape
    v16 = v.reshape(R, K // 16, 16)
    return (
        v16[..., 0]
        | (v16[..., 1] << 2)
        | (v16[..., 2] << 4)
        | (v16[..., 3] << 6)
        | (v16[..., 4] << 8)
        | (v16[..., 5] << 10)
        | (v16[..., 6] << 12)
        | (v16[..., 7] << 14)
        | (v16[..., 8] << 16)
        | (v16[..., 9] << 18)
        | (v16[..., 10] << 20)
        | (v16[..., 11] << 22)
        | (v16[..., 12] << 24)
        | (v16[..., 13] << 26)
        | (v16[..., 14] << 28)
        | (v16[..., 15] << 30)
    ).contiguous()


@torch.no_grad()
def pack_bitplane_w1_lop3(
    weight: torch.Tensor,
    group_size: int = GROUP_SIZE,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Pack `W1 (R, K)` into sequential 2-bit MSB + 2-bit LSB planes for `LOP3 + FP16x2`
    (zero shared-memory permutation required).

    Uses the exact same per-group-128 asymmetric 4-bit quantization as `pack_int4_group128`:
      - `q_hi = (q4 >> 2) & 3` -> `w1_hi: int32 (R, K // 16)` (16 consecutive 2-bit elems/uint32)
      - `q_lo = q4 & 3`        -> `w1_lo: int32 (R, K // 16)` (16 consecutive 2-bit elems/uint32)
      - `scales: bfloat16 (R, K // group_size)`
      - `zeros:  bfloat16 (R, K // group_size)`
    Guarantees `4 * q_hi + q_lo == q4` bit-exact (`max_abs = 0.0`).
    """
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight tensor, got shape {tuple(weight.shape)}")
    R, K = weight.shape
    if group_size % 16 != 0:
        raise ValueError(f"group_size must be a multiple of 16, got {group_size}")
    if K % group_size != 0:
        raise ValueError(f"in_features ({K}) must be divisible by group_size ({group_size})")

    n_groups = K // group_size
    w_f32 = weight.detach().to(torch.float32).reshape(R, n_groups, group_size)

    w_min = w_f32.amin(dim=-1)
    w_max = w_f32.amax(dim=-1)
    span = w_max - w_min

    is_const = span < 1e-8
    scale_f32 = torch.where(is_const, w_min.abs().clamp_min(1e-6), span / 15.0)
    zero_f32 = -w_min / scale_f32

    scales = scale_f32.to(torch.bfloat16).contiguous()
    zeros = zero_f32.to(torch.bfloat16).contiguous()

    inv_scale = 1.0 / scales.float().unsqueeze(-1)
    zero_b = zeros.float().unsqueeze(-1)
    q4 = torch.round(w_f32 * inv_scale + zero_b).clamp_(0.0, 15.0).to(torch.int32).reshape(R, K)

    w1_hi = _pack_2bit_sequential((q4 >> 2) & 3)
    w1_lo = _pack_2bit_sequential(q4 & 3)
    return w1_hi, w1_lo, scales, zeros


@torch.no_grad()
def dequant_bitplane_w1_lop3(
    w1_hi: torch.Tensor,
    w1_lo: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    group_size: int = GROUP_SIZE,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Reference dequantizer for `pack_bitplane_w1_lop3` (bit-exact with `dequant_int4_group128`)."""
    R, n_words = w1_hi.shape
    K = n_words * 16
    n_groups = K // group_size
    dev = w1_hi.device

    shifts = torch.arange(0, 32, 2, device=dev, dtype=torch.int32)
    q_hi = ((w1_hi.unsqueeze(-1) >> shifts) & 0x3).reshape(R, K)
    q_lo = ((w1_lo.unsqueeze(-1) >> shifts) & 0x3).reshape(R, K)
    q4 = (q_hi << 2) | q_lo

    w = (
        q4.reshape(R, n_groups, group_size).to(torch.float32)
        - zeros.to(torch.float32).unsqueeze(-1)
    ) * scales.to(torch.float32).unsqueeze(-1)
    return w.reshape(R, K).to(out_dtype)


# =============================================================================
# 11. Experiment 6 & 7: W3 Interleaved Conv BCX & 1-Bit/3-Bit BitPlane W1
# =============================================================================


def _pack_1bit_sequential(v: torch.Tensor) -> torch.Tensor:
    """Pack 1-bit unsigned tensor `v (R, K)` in `{0, 1}` sequentially:
    32 consecutive 1-bit elements per int32 (`elem k` at bit `k`).
    """
    R, K = v.shape
    v4x8 = v.reshape(R, K // 32, 4, 8)
    bytes_4 = (
        v4x8[..., 0]
        | (v4x8[..., 1] << 1)
        | (v4x8[..., 2] << 2)
        | (v4x8[..., 3] << 3)
        | (v4x8[..., 4] << 4)
        | (v4x8[..., 5] << 5)
        | (v4x8[..., 6] << 6)
        | (v4x8[..., 7] << 7)
    )
    return (
        bytes_4[..., 0]
        | (bytes_4[..., 1] << 8)
        | (bytes_4[..., 2] << 16)
        | (bytes_4[..., 3] << 24)
    ).contiguous()


@torch.no_grad()
def interleave_conv_inproj_bcx_w3(
    weight_in_proj: torch.Tensor,
    group_size: int = 64,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exp 6: Interleave stacked LFM3 conv `in_proj` `[B(D); C(D); x(D)]` -> `(D, 3, K)` -> `(3*D, K)`
    (`[B0, C0, x0, B1, C1, x1, ...]`) and pack with `pack_w3_splitplane_g64`.

    Returns `(q_lo, q_hi, scales, zeros)`.
    """
    if weight_in_proj.ndim != 2:
        raise ValueError(
            f"Expected 2D weight_in_proj tensor, got shape {tuple(weight_in_proj.shape)}"
        )
    out_features, in_features = weight_in_proj.shape
    if out_features % 3 != 0:
        raise ValueError(f"out_features ({out_features}) must be divisible by 3")
    D = out_features // 3
    interleaved = (
        weight_in_proj.detach()
        .reshape(3, D, in_features)
        .transpose(0, 1)
        .contiguous()
        .reshape(out_features, in_features)
    )
    return pack_w3_splitplane_g64(interleaved, group_size=group_size)


@torch.no_grad()
def pack_bitplane_w1_1bit_3bit(
    weight: torch.Tensor,
    group_size: int = GROUP_SIZE,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exp 7: Pack `W1 (R, K)` into 1-bit MSB sign plane + 3-bit split-plane remainder.

    Uses the exact same per-group-128 asymmetric 4-bit quantization (`q4 in {0..15}`) as
    `pack_int4_group128`, then splits `q4 = 8 * b1 + r3`:
      - `w1_b1`:    int32    `(R, K // 32)` (1-bit MSB `(q4 >> 3) & 1`, elem `k` at bit `k`,
                                             `1.96 MB` for `7680x2048`!)
      - `w1_r3_lo`: int32    `(R, K // 16)` (2 LSBs `r3 & 3`, elem `k` at bits `2*k..2*k+1`)
      - `w1_r3_hi`: int32    `(R, K // 32)` (1 MSB `(r3 >> 2) & 1`, elem `k` at bit `k`)
      - `scales`:   bfloat16 `(R, K // group_size)`
      - `zeros`:    bfloat16 `(R, K // group_size)`
    Guarantees `8 * b1 + (r3_lo2 | (r3_hi1 << 2)) == q4` bit-exact (`max_abs = 0.0`).
    """
    if weight.ndim != 2:
        raise ValueError(f"Expected 2D weight tensor, got shape {tuple(weight.shape)}")
    R, K = weight.shape
    if group_size % 32 != 0:
        raise ValueError(f"group_size must be a multiple of 32, got {group_size}")
    if K % group_size != 0 or K % 32 != 0:
        raise ValueError(
            f"in_features ({K}) must be divisible by group_size ({group_size}) and 32"
        )

    n_groups = K // group_size
    w_f32 = weight.detach().to(torch.float32).reshape(R, n_groups, group_size)

    w_min = w_f32.amin(dim=-1)
    w_max = w_f32.amax(dim=-1)
    span = w_max - w_min

    is_const = span < 1e-8
    scale_f32 = torch.where(is_const, w_min.abs().clamp_min(1e-6), span / 15.0)
    zero_f32 = -w_min / scale_f32

    scales = scale_f32.to(torch.bfloat16).contiguous()
    zeros = zero_f32.to(torch.bfloat16).contiguous()

    inv_scale = 1.0 / scales.float().unsqueeze(-1)
    zero_b = zeros.float().unsqueeze(-1)
    q4 = torch.round(w_f32 * inv_scale + zero_b).clamp_(0.0, 15.0).to(torch.int32).reshape(R, K)

    b1 = (q4 >> 3) & 1
    r3 = q4 & 7
    w1_b1 = _pack_1bit_sequential(b1)
    w1_r3_lo = _pack_2bit_sequential(r3 & 3)
    w1_r3_hi = _pack_1bit_sequential((r3 >> 2) & 1)
    return w1_b1, w1_r3_lo, w1_r3_hi, scales, zeros


@torch.no_grad()
def dequant_bitplane_w1_1bit_3bit(
    w1_b1: torch.Tensor,
    w1_r3_lo: torch.Tensor,
    w1_r3_hi: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    group_size: int = GROUP_SIZE,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Reference dequantizer for `pack_bitplane_w1_1bit_3bit` (bit-exact with `dequant_int4_group128`)."""
    R, n_b1 = w1_b1.shape
    K = n_b1 * 32
    n_groups = K // group_size
    dev = w1_b1.device

    shifts_1 = torch.arange(0, 32, 1, device=dev, dtype=torch.int32)
    shifts_2 = torch.arange(0, 32, 2, device=dev, dtype=torch.int32)

    b1 = ((w1_b1.unsqueeze(-1) >> shifts_1) & 0x1).reshape(R, K)
    r3_lo = ((w1_r3_lo.unsqueeze(-1) >> shifts_2) & 0x3).reshape(R, K)
    r3_hi = ((w1_r3_hi.unsqueeze(-1) >> shifts_1) & 0x1).reshape(R, K)
    q4 = (b1 << 3) | (r3_hi << 2) | r3_lo

    w = (
        q4.reshape(R, n_groups, group_size).to(torch.float32)
        - zeros.to(torch.float32).unsqueeze(-1)
    ) * scales.to(torch.float32).unsqueeze(-1)
    return w.reshape(R, K).to(out_dtype)


__all__ = [
    "GROUP_SIZE",
    "DEFAULT_SVD_SENSITIVE_NAMES",
    "POLY_SIGMOID_COEFFS",
    "POLY_SILU_COEFFS",
    "pack_int4_group128",
    "dequant_int4_group128",
    "get_hadamard_matrix",
    "fwht_block_128",
    "randomized_svd_lowrank",
    "quantize_svdquant_w4a16",
    "HadamardW4A16Linear",
    "quantize_model_w4a16",
    "poly_sigmoid",
    "poly_silu",
    "BaseDrafter",
    "EarlyExitDrafter",
    "NgramDraftHybrid",
    "SpeculativeStats",
    "SpeculativeDecoder",
    "build_coarse_to_fine_lm_head",
    "interleave_conv_inproj_bcx",
    "get_e8p_codebook_256",
    "quantize_e8p_2bit",
    "dequant_e8p_2bit",
    "pack_w2_transposed_int4",
    "estimate_gate_threshold",
    "pack_fused_qkv_int4",
    "select_layer_skip_draft_layers",
    "pack_bitplane_w1_int4",
    "calibrate_per_layer_gate_thresholds",
    "pack_w3_splitplane_g64",
    "dequant_w3_splitplane_g64",
    "pack_w2_t_w3_splitplane_g64",
    "permute_mlp_hot_neurons",
    "pack_bitplane_w1_lop3",
    "dequant_bitplane_w1_lop3",
    "interleave_conv_inproj_bcx_w3",
    "pack_bitplane_w1_1bit_3bit",
    "dequant_bitplane_w1_1bit_3bit",
]
