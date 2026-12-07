"""Microbenchmark comparing FlashFactor against Dense AMP+AdamW, Standard GaLore, and Full Muon on CUDA."""

from __future__ import annotations

import gc
import math
import os
import sys
import time
from typing import Callable, Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from flashfactor import (
    FlashFactorLinear,
    FlashFactorOptimizer,
    MonarchOptimizer,
    newton_schulz_polar,
    replace_linear_with_flashfactor,
    replace_linear_with_monarch,
)


class SwiGLUBlock(nn.Module):
    def __init__(self, d_model: int, d_ff: int, device: torch.device) -> None:
        super().__init__()
        self.gate = nn.Linear(d_model, d_ff, bias=False, device=device)
        self.up = nn.Linear(d_model, d_ff, bias=False, device=device)
        self.down = nn.Linear(d_ff, d_model, bias=False, device=device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


def build_block(kind: str, d_in: int, d_ff: int, device: torch.device) -> nn.Module:
    if kind == "square":
        return nn.Sequential(nn.Linear(d_in, d_in, bias=False, device=device))
    if kind == "swiglu":
        return SwiGLUBlock(d_in, d_ff, device=device)
    raise ValueError(kind)


def time_cuda_fn(fn: Callable[[], None], warmup: int = 12, repeats: int = 40) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(repeats):
        fn()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / repeats


def clear_cuda() -> None:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


def bench_dense_adamw(kind: str, N: int, d_in: int, d_ff: int, dev: torch.device) -> Dict[str, float]:
    clear_cuda()
    mod = build_block(kind, d_in, d_ff, dev)
    opt = torch.optim.AdamW(mod.parameters(), lr=1e-3, fused=True)
    x = torch.randn(N, d_in, device=dev, dtype=torch.bfloat16, requires_grad=True)
    dy = torch.randn(N, d_in, device=dev, dtype=torch.bfloat16)

    def step():
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y = mod(x)
        y.backward(dy)
        opt.step()

    ms = time_cuda_fn(step)
    peak_mb = torch.cuda.max_memory_allocated() / (1024**2)
    del mod, opt, x, dy
    clear_cuda()
    return {"steady_ms": ms, "refresh_ms": ms, "amortized_ms": ms, "peak_mb": peak_mb}


def bench_standard_galore(
    kind: str, N: int, d_in: int, d_ff: int, rank: int, gap: int, dev: torch.device
) -> Dict[str, float]:
    clear_cuda()
    mod = build_block(kind, d_in, d_ff, dev)
    linears = [m for m in mod.modules() if isinstance(m, nn.Linear)]
    state: Dict[nn.Linear, Dict[str, torch.Tensor]] = {}
    for m in linears:
        out_f, in_f = m.weight.shape
        side = "left" if out_f <= in_f else "right"
        p_shape = (out_f, rank) if side == "left" else (in_f, rank)
        r_shape = (rank, in_f) if side == "left" else (out_f, rank)
        state[m] = {
            "side": side,
            "P": torch.linalg.qr(torch.randn(*p_shape, device=dev))[0],
            "m": torch.zeros(*r_shape, device=dev),
            "v": torch.zeros(*r_shape, device=dev),
        }

    x = torch.randn(N, d_in, device=dev, dtype=torch.bfloat16, requires_grad=True)
    dy = torch.randn(N, d_in, device=dev, dtype=torch.bfloat16)

    def run_step(do_svd: bool):
        for m in linears:
            m.weight.grad = None
        if x.grad is not None:
            x.grad = None
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y = mod(x)
        y.backward(dy)

        with torch.no_grad():
            for m in linears:
                g = m.weight.grad.float()
                st = state[m]
                if do_svd:
                    U, _, Vt = torch.linalg.svd(g, full_matrices=False)
                    st["P"] = U[:, :rank].contiguous() if st["side"] == "left" else Vt[:rank, :].T.contiguous()
                P = st["P"]
                R = (P.T @ g) if st["side"] == "left" else (g @ P)
                st["m"].mul_(0.9).add_(R, alpha=0.1)
                st["v"].mul_(0.999).addcmul_(R, R, value=0.001)
                delta = st["m"] / (st["v"].sqrt() + 1e-8)
                if st["side"] == "left":
                    m.weight.addmm_(P, delta, beta=1.0, alpha=-1e-3)
                else:
                    m.weight.addmm_(delta, P.T, beta=1.0, alpha=-1e-3)

    steady_ms = time_cuda_fn(lambda: run_step(False), warmup=8, repeats=25)
    refresh_ms = time_cuda_fn(lambda: run_step(True), warmup=1, repeats=2)
    amortized_ms = ((gap - 1) * steady_ms + refresh_ms) / gap
    peak_mb = torch.cuda.max_memory_allocated() / (1024**2)
    del mod, state, x, dy
    clear_cuda()
    return {
        "steady_ms": steady_ms,
        "refresh_ms": refresh_ms,
        "amortized_ms": amortized_ms,
        "peak_mb": peak_mb,
    }


def bench_full_muon(kind: str, N: int, d_in: int, d_ff: int, dev: torch.device) -> Dict[str, float]:
    clear_cuda()
    mod = build_block(kind, d_in, d_ff, dev)
    linears = [m for m in mod.modules() if isinstance(m, nn.Linear)]
    bufs = {m: torch.zeros_like(m.weight, dtype=torch.bfloat16) for m in linears}
    x = torch.randn(N, d_in, device=dev, dtype=torch.bfloat16, requires_grad=True)
    dy = torch.randn(N, d_in, device=dev, dtype=torch.bfloat16)

    def step():
        for m in linears:
            m.weight.grad = None
        if x.grad is not None:
            x.grad = None
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y = mod(x)
        y.backward(dy)
        with torch.no_grad():
            for m in linears:
                g = m.weight.grad.bfloat16()
                buf = bufs[m]
                buf.mul_(0.95).add_(g)
                g_eff = g.add(buf, alpha=0.95)
                polar = newton_schulz_polar(g_eff, steps=5).float()
                scale = 0.2 * math.sqrt(max(m.weight.shape))
                m.weight.add_(polar, alpha=-1e-3 * scale)

    ms = time_cuda_fn(step, warmup=10, repeats=30)
    peak_mb = torch.cuda.max_memory_allocated() / (1024**2)
    del mod, bufs, x, dy
    clear_cuda()
    return {"steady_ms": ms, "refresh_ms": ms, "amortized_ms": ms, "peak_mb": peak_mb}


def bench_flashfactor(
    kind: str,
    N: int,
    d_in: int,
    d_ff: int,
    rank: int,
    gap: int,
    mode: str,
    dev: torch.device,
    lazy_merge: bool = False,
    direct_bf16: bool = False,
    polar_express: bool = False,
    n_power_iters: int = 1,
    sample_ratio: float = 1.0,
    grad_sample_ratio: float = 1.0,
    cautious: bool = False,
) -> Dict[str, float]:
    clear_cuda()
    mod = build_block(kind, d_in, d_ff, dev)
    replace_linear_with_flashfactor(
        mod,
        rank=rank,
        min_dim=64,
        compute_dtype=torch.bfloat16,
        lazy_merge=lazy_merge,
        direct_bf16=direct_bf16,
        n_power_iters=n_power_iters,
        spectral_sort=True,
        refresh_sample_ratio=sample_ratio,
        grad_sample_ratio=grad_sample_ratio,
    )
    opt = FlashFactorOptimizer(
        mod,
        lr=1e-3,
        mode=mode,
        polar_express=polar_express,
        cautious=cautious,
        update_proj_gap=gap,
        grad_clip=None,
    )
    ff_mods = [m for m in mod.modules() if isinstance(m, FlashFactorLinear)]

    x = torch.randn(N, d_in, device=dev, dtype=torch.bfloat16, requires_grad=True)
    dy = torch.randn(N, d_in, device=dev, dtype=torch.bfloat16)

    opt.zero_grad()
    mod(x).backward(dy)
    opt.step()

    def run_step(force_refresh: bool):
        for m in ff_mods:
            m._should_refresh = force_refresh
        if x.grad is not None:
            x.grad = None
        opt.zero_grad()
        y = mod(x)
        y.backward(dy)
        opt.step()

    steady_ms = time_cuda_fn(lambda: run_step(False), warmup=12, repeats=40)
    refresh_ms = time_cuda_fn(lambda: run_step(True), warmup=6, repeats=20)
    amortized_ms = ((gap - 1) * steady_ms + refresh_ms) / gap
    peak_mb = torch.cuda.max_memory_allocated() / (1024**2)
    del mod, opt, x, dy
    clear_cuda()
    return {
        "steady_ms": steady_ms,
        "refresh_ms": refresh_ms,
        "amortized_ms": amortized_ms,
        "peak_mb": peak_mb,
    }


def bench_monarch(
    kind: str,
    N: int,
    d_in: int,
    d_ff: int,
    mode: str,
    dev: torch.device,
) -> Dict[str, float]:
    clear_cuda()
    mod = build_block(kind, d_in, d_ff, dev)
    replace_linear_with_monarch(mod, min_dim=512, compute_dtype=torch.bfloat16)
    opt = MonarchOptimizer(mod, lr=1e-3, mode=mode, grad_clip=None)

    x = torch.randn(N, d_in, device=dev, dtype=torch.bfloat16, requires_grad=True)
    dy = torch.randn(N, d_in, device=dev, dtype=torch.bfloat16)

    def step():
        if x.grad is not None:
            x.grad = None
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y = mod(x)
        y.backward(dy)
        opt.step()

    ms = time_cuda_fn(step, warmup=12, repeats=40)
    peak_mb = torch.cuda.max_memory_allocated() / (1024**2)
    del mod, opt, x, dy
    clear_cuda()
    return {"steady_ms": ms, "refresh_ms": ms, "amortized_ms": ms, "peak_mb": peak_mb}


def main() -> None:
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    dev = torch.device("cuda")
    print(f"GPU: {torch.cuda.get_device_name(0)} | PyTorch: {torch.__version__}")
    print("Config: rank=128, update_proj_gap=100, BF16 Tensor Cores + FP32 Master Weights\n")

    configs: List[Tuple[str, str, int, int, int]] = [
        ("Square-2048", "square", 2048, 2048, 2048),
        ("Square-4096", "square", 2048, 4096, 4096),
        ("SwiGLU-MLP-2048", "swiglu", 2048, 2048, 5504),
        ("SwiGLU-MLP-4096", "swiglu", 1024, 4096, 11008),
    ]

    rank = 128
    gap = 100

    for label, kind, N, d_in, d_ff in configs:
        print(f"=== {label} (N={N}, d_in={d_in}, d_ff={d_ff}, rank={rank}) ===")
        results = {
            "Dense AMP+AdamW": bench_dense_adamw(kind, N, d_in, d_ff, dev),
            "Standard GaLore": bench_standard_galore(kind, N, d_in, d_ff, rank, gap, dev),
            "Full Muon (NS-5)": bench_full_muon(kind, N, d_in, d_ff, dev),
            "FlashFactor-v2-Adam": bench_flashfactor(
                kind, N, d_in, d_ff, rank, gap, "adam", dev,
                lazy_merge=True, n_power_iters=2, sample_ratio=0.5, cautious=True,
            ),
            "FF-v3-DirectBF16": bench_flashfactor(
                kind, N, d_in, d_ff, rank, gap, "adam", dev,
                direct_bf16=True, n_power_iters=2, sample_ratio=0.5, grad_sample_ratio=0.5, cautious=True,
            ),
            "FF-v3-Monarch-Adam": bench_monarch(kind, N, d_in, d_ff, "cautious_adam", dev),
            "FF-v3-Monarch-Polar": bench_monarch(kind, N, d_in, d_ff, "polar_adam", dev),
        }

        base_ms = results["Dense AMP+AdamW"]["amortized_ms"]
        base_mb = results["Dense AMP+AdamW"]["peak_mb"]

        header = (
            f"{'Method':<20} | {'Steady(ms)':>10} | {'Refresh(ms)':>11} | "
            f"{'Amort(ms)':>9} | {'vs Dense':>8} | {'Peak(MB)':>8} | {'VRAM Saved':>10}"
        )
        print(header)
        print("-" * len(header))
        for name, r in results.items():
            speedup = base_ms / r["amortized_ms"]
            vram_saved = (1.0 - r["peak_mb"] / base_mb) * 100.0
            print(
                f"{name:<20} | {r['steady_ms']:>10.3f} | {r['refresh_ms']:>11.3f} | "
                f"{r['amortized_ms']:>9.3f} | {speedup:>7.2f}x | {r['peak_mb']:>8.1f} | {vram_saved:>9.1f}%"
            )
        print()


if __name__ == "__main__":
    main()
