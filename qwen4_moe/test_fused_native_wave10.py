"""Wave 10 Phase 1A Verification & Micro-Benchmarks:
  1. `hc_w4_down_silu_q8_1` (T=1, 2, 3, 4, with & without out_inject_f32)
  2. `hc_q6k_up_and_mix_pre` (T=1, 2, 3, 4, with & without out_cur_q8_1)
  3. `shexp_q5k_dual_gate_up_swiglu_q8_1` (T=1, 2, 3, 4, with & without out_act_bf16)

Verifies cos >= 0.99999 vs exact unfused Wave 9 references, CUDAGraph capture & replay,
and prints OLD (unfused) vs NEW (fused 1-launch) latency in us for T=1, 2, 3.
"""

from __future__ import annotations

import os
import sys
from typing import Callable, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from gguf import GGMLQuantizationType as QType

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fused_native_wave10_kernels import (
    hc_q6k_up_and_mix_pre,
    hc_w4_down_silu_q8_1,
    moe_reduce_and_hc_combine_rmsnorm_q8_1,
    shexp_q5k_dual_gate_up_swiglu_q8_1,
)
from fused_arch_kernels import hc_combine_and_rmsnorm_q8_1
from ggml_gemv_kernels import (
    GGML_BLOCK_INFO,
    Q8_1_BLOCK_BYTES,
    gemv_gguf_q8_1,
    gemv_w4_g32_dp4a,
    quantize_w4_g32,
    quantize_x_q8_1,
)
from qwen4_ops_kernels import hc_combine_post, hc_mix_pre, moe_swiglu_fuse, moe_weighted_reduce


def make_valid_gguf_blocks(qtype: QType, rows: int, K: int, rng: np.random.Generator) -> np.ndarray:
    blk_elems, blk_bytes = GGML_BLOCK_INFO[qtype.value]
    n_blks = rows * (K // blk_elems)
    raw = rng.integers(0, 256, size=(n_blks, blk_bytes), dtype=np.uint8)

    def set_f16(off: int, lo: float = 0.0005, hi: float = 0.005) -> None:
        vals = rng.uniform(lo, hi, size=(n_blks, 1)).astype(np.float16)
        raw[:, off : off + 2] = vals.view(np.uint8)

    if qtype == QType.Q5_K:
        set_f16(0)
        set_f16(2)
    elif qtype == QType.Q6_K:
        set_f16(208, 0.0002, 0.002)
    return raw.reshape(rows, (K // blk_elems) * blk_bytes)


def dequant_q8_1(q8_bytes: torch.Tensor) -> torch.Tensor:
    orig_prefix = q8_bytes.shape[:-1]
    n_blks = q8_bytes.shape[-1] // Q8_1_BLOCK_BYTES
    raw = q8_bytes.reshape(-1, n_blks, Q8_1_BLOCK_BYTES)
    d = raw[:, :, 0:2].contiguous().view(torch.float16).float()
    qs = raw[:, :, 4:36].contiguous().view(torch.int8).float()
    return (d * qs).reshape(*orig_prefix, n_blks * 32)


def check_cos(name: str, got: torch.Tensor, ref: torch.Tensor, min_cos: float = 0.99999) -> Tuple[float, float]:
    gf = got.detach().float().flatten()
    rf = ref.detach().float().flatten()
    max_abs = float((gf - rf).abs().max().item())
    cos = float(F.cosine_similarity(gf, rf, dim=0).item())
    assert cos >= min_cos, f"[FAIL] {name}: cos={cos:.7f} < {min_cos}, max_abs={max_abs:.6f}"
    return cos, max_abs


def bench_graph_us(fn: Callable[[], None], reps: int = 15, iters: int = 40) -> float:
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(reps):
            fn()
    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()
    st, ed = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    st.record()
    for _ in range(iters):
        g.replay()
    ed.record()
    torch.cuda.synchronize()
    return st.elapsed_time(ed) * 1000.0 / (iters * reps)


def main() -> None:
    assert torch.cuda.is_available(), "CUDA required"
    dev = torch.device("cuda:0")
    print(f"GPU: {torch.cuda.get_device_name(0)} | PyTorch: {torch.__version__}")
    rng = np.random.default_rng(1010)
    torch.manual_seed(1010)

    hc = 4
    hc_lr = 256
    n_embd = 2048
    K_hc = hc * n_embd  # 8192

    # ========================================================================
    # 1. hc_w4_down_silu_q8_1 (T = 1, 2, 3, 4; with & without inject)
    # ========================================================================
    print("\n=== 1. hc_w4_down_silu_q8_1 (5 launches -> 1 launch, 80x/tok = -320 launches) ===")
    w_hc_f32 = torch.randn((hc_lr + hc, K_hc), device=dev, dtype=torch.float32) * 0.03
    w_hc_q4, w_hc_sc = quantize_w4_g32(w_hc_f32)

    for T in [1, 2, 3, 4]:
        x_in = torch.randn((K_hc,) if T == 1 else (T, K_hc), device=dev, dtype=torch.bfloat16)
        x_q8 = quantize_x_q8_1(x_in)

        # Unfused Wave 9 reference
        raw_ref = torch.empty((hc_lr + hc,) if T == 1 else (T, hc_lr + hc), device=dev, dtype=torch.float32)
        gemv_w4_g32_dp4a(w_hc_q4, w_hc_sc, x_q8, raw_ref, hc_lr + hc, K_hc)
        scaled = raw_ref * (1.0 / hc)
        lo_ref_f32 = F.silu(scaled[..., :hc_lr])
        lo_ref_q8 = quantize_x_q8_1(lo_ref_f32)
        inj_ref = scaled[..., hc_lr:].contiguous()

        # Fused Wave 10
        out_lo_q8 = torch.empty_like(lo_ref_q8)
        out_inj = torch.empty_like(inj_ref)
        hc_w4_down_silu_q8_1(w_hc_q4, w_hc_sc, x_q8, out_lo_q8, out_inj, hc=hc, hc_lr=hc_lr, K=K_hc)
        torch.cuda.synchronize()

        cos_lo, ma_lo = check_cos(f"hc_w4_down lo T={T}", dequant_q8_1(out_lo_q8), dequant_q8_1(lo_ref_q8))
        cos_inj, ma_inj = check_cos(f"hc_w4_down inj T={T}", out_inj, inj_ref)

        # Also check out_inject_f32=None mode
        out_lo_noinj = torch.empty_like(lo_ref_q8)
        hc_w4_down_silu_q8_1(w_hc_q4[:hc_lr].contiguous(), w_hc_sc[:hc_lr].contiguous(), x_q8, out_lo_noinj, None, hc=hc, hc_lr=hc_lr, K=K_hc)
        check_cos(f"hc_w4_down no_inj T={T}", dequant_q8_1(out_lo_noinj), dequant_q8_1(lo_ref_q8))

        if T in (1, 2, 3):
            def run_old_1() -> None:
                gemv_w4_g32_dp4a(w_hc_q4, w_hc_sc, x_q8, raw_ref, hc_lr + hc, K_hc)
                raw_ref.mul_(1.0 / hc)
                lo_tmp = F.silu(raw_ref[..., :hc_lr])
                quantize_x_q8_1(lo_tmp, lo_ref_q8)
            t_old = bench_graph_us(run_old_1)
            t_new = bench_graph_us(lambda: hc_w4_down_silu_q8_1(w_hc_q4, w_hc_sc, x_q8, out_lo_q8, out_inj, hc=hc, hc_lr=hc_lr, K=K_hc))
            print(
                f"  [PASS] T={T} | lo cos={cos_lo:.7f} (max_abs={ma_lo:.2e}) | inj cos={cos_inj:.7f} (max_abs={ma_inj:.2e}) "
                f"| OLD={t_old:>6.2f} us -> NEW={t_new:>6.2f} us ({t_old/t_new:.2f}x)"
            )
        else:
            print(f"  [PASS] T={T} | lo cos={cos_lo:.7f} (max_abs={ma_lo:.2e}) | inj cos={cos_inj:.7f} (max_abs={ma_inj:.2e})")

    # ========================================================================
    # 2. hc_q6k_up_and_mix_pre (T = 1, 2, 3, 4; EXACT native Q6_K)
    # ========================================================================
    print("\n=== 2. hc_q6k_up_and_mix_pre (3 launches -> 1 launch, 80x/tok = -160 launches, EXACT Q6_K) ===")
    raw_q6k = make_valid_gguf_blocks(QType.Q6_K, hc * n_embd, hc_lr, rng)
    w_q6k_gpu = torch.from_numpy(raw_q6k).to(dev).contiguous()

    for T in [1, 2, 3, 4]:
        x_lo = torch.randn((hc_lr,) if T == 1 else (T, hc_lr), device=dev, dtype=torch.float32)
        x_lo_q8 = quantize_x_q8_1(x_lo)
        xn = torch.randn((hc, n_embd) if T == 1 else (T, hc, n_embd), device=dev, dtype=torch.bfloat16)

        # Unfused Wave 9 reference: gemv_gguf_q8_1(Q6_K) -> hc_mix_pre -> quantize_x_q8_1
        gate_ref = torch.empty((hc * n_embd,) if T == 1 else (T, hc * n_embd), device=dev, dtype=torch.bfloat16)
        gemv_gguf_q8_1(w_q6k_gpu, x_lo_q8, gate_ref, QType.Q6_K, hc * n_embd, hc_lr)
        cur_ref = torch.empty((n_embd,) if T == 1 else (T, n_embd), device=dev, dtype=torch.bfloat16)
        if T == 1:
            hc_mix_pre(xn, gate_ref.view(hc, n_embd), out=cur_ref)
        else:
            for ti in range(T):
                hc_mix_pre(xn[ti], gate_ref[ti].view(hc, n_embd), out=cur_ref[ti])
        cur_ref_q8 = quantize_x_q8_1(cur_ref)

        # Fused Wave 10
        out_cur = torch.empty_like(cur_ref)
        out_cur_q8 = torch.empty_like(cur_ref_q8)
        hc_q6k_up_and_mix_pre(w_q6k_gpu, x_lo_q8, xn, out_cur, out_cur_q8, hc=hc, n_embd=n_embd, K=hc_lr)
        torch.cuda.synchronize()

        cos_bf, ma_bf = check_cos(f"hc_q6k_up bf16 T={T}", out_cur, cur_ref)
        cos_q8, ma_q8 = check_cos(f"hc_q6k_up q8_1 T={T}", dequant_q8_1(out_cur_q8), dequant_q8_1(cur_ref_q8))

        if T in (1, 2, 3):
            def run_old_2() -> None:
                gemv_gguf_q8_1(w_q6k_gpu, x_lo_q8, gate_ref, QType.Q6_K, hc * n_embd, hc_lr)
                if T == 1:
                    hc_mix_pre(xn, gate_ref.view(hc, n_embd), out=cur_ref)
                else:
                    for ti in range(T):
                        hc_mix_pre(xn[ti], gate_ref[ti].view(hc, n_embd), out=cur_ref[ti])
                quantize_x_q8_1(cur_ref, cur_ref_q8)
            t_old = bench_graph_us(run_old_2)
            t_new = bench_graph_us(lambda: hc_q6k_up_and_mix_pre(w_q6k_gpu, x_lo_q8, xn, out_cur, out_cur_q8, hc=hc, n_embd=n_embd, K=hc_lr))
            print(
                f"  [PASS] T={T} | bf16 cos={cos_bf:.7f} (max_abs={ma_bf:.2e}) | q8 cos={cos_q8:.7f} (max_abs={ma_q8:.2e}) "
                f"| OLD={t_old:>6.2f} us -> NEW={t_new:>6.2f} us ({t_old/t_new:.2f}x)"
            )
        else:
            print(f"  [PASS] T={T} | bf16 cos={cos_bf:.7f} (max_abs={ma_bf:.2e}) | q8 cos={cos_q8:.7f} (max_abs={ma_q8:.2e})")

    # ========================================================================
    # 3. shexp_q5k_dual_gate_up_swiglu_q8_1 (T = 1, 2, 3, 4; EXACT native Q5_K)
    # ========================================================================
    print("\n=== 3. shexp_q5k_dual_gate_up_swiglu_q8_1 (4 launches -> 1 launch, 40x/tok = -120 launches, EXACT Q5_K) ===")
    N_sh = 512
    K_sh = 2048
    w_g_q5k = torch.from_numpy(make_valid_gguf_blocks(QType.Q5_K, N_sh, K_sh, rng)).to(dev).contiguous()
    w_u_q5k = torch.from_numpy(make_valid_gguf_blocks(QType.Q5_K, N_sh, K_sh, rng)).to(dev).contiguous()

    for T in [1, 2, 3, 4]:
        x_sh = torch.randn((K_sh,) if T == 1 else (T, K_sh), device=dev, dtype=torch.bfloat16)
        x_sh_q8 = quantize_x_q8_1(x_sh)

        # Exact FP32 unfused reference (zero intermediate BF16 truncation noise)
        g_ref_f32 = torch.empty((N_sh,) if T == 1 else (T, N_sh), device=dev, dtype=torch.float32)
        u_ref_f32 = torch.empty((N_sh,) if T == 1 else (T, N_sh), device=dev, dtype=torch.float32)
        gemv_gguf_q8_1(w_g_q5k, x_sh_q8, g_ref_f32, QType.Q5_K, N_sh, K_sh)
        gemv_gguf_q8_1(w_u_q5k, x_sh_q8, u_ref_f32, QType.Q5_K, N_sh, K_sh)
        act_ref_f32 = F.silu(g_ref_f32) * u_ref_f32
        act_ref_bf = act_ref_f32.to(torch.bfloat16)
        act_ref_q8 = quantize_x_q8_1(act_ref_f32)

        # Unfused Wave 9 BF16 buffers for timing OLD 4-launch path
        g_ref = torch.empty((N_sh,) if T == 1 else (T, N_sh), device=dev, dtype=torch.bfloat16)
        u_ref = torch.empty((N_sh,) if T == 1 else (T, N_sh), device=dev, dtype=torch.bfloat16)
        act_ref = torch.empty((N_sh,) if T == 1 else (T, N_sh), device=dev, dtype=torch.bfloat16)
        act_ref_q8_old = torch.empty_like(act_ref_q8)

        # Fused Wave 10
        out_q8 = torch.empty_like(act_ref_q8)
        out_bf = torch.empty_like(act_ref_bf)
        shexp_q5k_dual_gate_up_swiglu_q8_1(w_g_q5k, w_u_q5k, x_sh_q8, out_q8, out_bf, N_out=N_sh, K=K_sh)
        torch.cuda.synchronize()

        cos_bf, ma_bf = check_cos(f"shexp_q5k bf16 T={T}", out_bf, act_ref_bf)
        cos_q8, ma_q8 = check_cos(f"shexp_q5k q8_1 T={T}", dequant_q8_1(out_q8), dequant_q8_1(act_ref_q8))

        if T in (1, 2, 3):
            def run_old_3() -> None:
                gemv_gguf_q8_1(w_g_q5k, x_sh_q8, g_ref, QType.Q5_K, N_sh, K_sh)
                gemv_gguf_q8_1(w_u_q5k, x_sh_q8, u_ref, QType.Q5_K, N_sh, K_sh)
                moe_swiglu_fuse(g_ref, u_ref, out=act_ref)
                quantize_x_q8_1(act_ref, act_ref_q8_old)
            t_old = bench_graph_us(run_old_3)
            t_new = bench_graph_us(lambda: shexp_q5k_dual_gate_up_swiglu_q8_1(w_g_q5k, w_u_q5k, x_sh_q8, out_q8, None, N_out=N_sh, K=K_sh))
            print(
                f"  [PASS] T={T} | bf16 cos={cos_bf:.7f} (max_abs={ma_bf:.2e}) | q8 cos={cos_q8:.7f} (max_abs={ma_q8:.2e}) "
                f"| OLD={t_old:>6.2f} us -> NEW={t_new:>6.2f} us ({t_old/t_new:.2f}x)"
            )
        else:
            print(f"  [PASS] T={T} | bf16 cos={cos_bf:.7f} (max_abs={ma_bf:.2e}) | q8 cos={cos_q8:.7f} (max_abs={ma_q8:.2e})")

    # ========================================================================
    # 4. WAVE 11: moe_reduce_and_hc_combine_rmsnorm_q8_1 (3 launches -> 1 launch)
    # ========================================================================
    print("\n=== 4. WAVE 11: moe_reduce_and_hc_combine_rmsnorm_q8_1 (3 launches -> 1 launch, -80 launches/tok) ===")
    top_k = 8
    moe_down = torch.randn((top_k, n_embd), device=dev, dtype=torch.bfloat16)
    topk_w = F.softmax(torch.randn((top_k,), device=dev, dtype=torch.float32), dim=0)
    sh_down = torch.randn((n_embd,), device=dev, dtype=torch.bfloat16)
    sh_gate_w = torch.randn((n_embd,), device=dev, dtype=torch.float32) * 0.05
    cur_bf16 = torch.randn((n_embd,), device=dev, dtype=torch.bfloat16)
    res_hc_init = torch.randn((hc, n_embd), device=dev, dtype=torch.bfloat16)
    ffn_inject = torch.randn((hc,), device=dev, dtype=torch.float32)
    next_w_norm = torch.randn((hc, n_embd), device=dev, dtype=torch.bfloat16) * 0.5 + 1.0
    q8_bytes_4 = hc * (n_embd // 32) * Q8_1_BLOCK_BYTES

    # (a) d_k_active=None (k=8, next_w_norm present)
    res_ref = res_hc_init.clone()
    xn_ref = torch.empty((hc, n_embd), device=dev, dtype=torch.bfloat16)
    xn_q8_ref = torch.empty((q8_bytes_4,), device=dev, dtype=torch.uint8)
    sh_gate_buf = torch.empty((1,), device=dev, dtype=torch.float32)
    moe_out_buf = torch.empty((n_embd,), device=dev, dtype=torch.bfloat16)

    def run_old_4() -> None:
        torch.dot(sh_gate_w, cur_bf16.float(), out=sh_gate_buf[0])
        moe_weighted_reduce(moe_down, topk_w, shared_out=sh_down, shared_gate=sh_gate_buf, out=moe_out_buf)
        hc_combine_and_rmsnorm_q8_1(res_ref, moe_out_buf, ffn_inject, next_w_norm, out_xn=xn_ref, out_xn_q8_1=xn_q8_ref)

    run_old_4()

    res_new = res_hc_init.clone()
    xn_new = torch.empty((hc, n_embd), device=dev, dtype=torch.bfloat16)
    xn_q8_new = torch.empty((q8_bytes_4,), device=dev, dtype=torch.uint8)
    moe_reduce_and_hc_combine_rmsnorm_q8_1(
        moe_down, topk_w, sh_down, sh_gate_w, cur_bf16, res_new, ffn_inject,
        next_w_norm, xn_new, xn_q8_new, d_k_active=None,
    )
    torch.cuda.synchronize()

    c_r, ma_r = check_cos("w11 (a) res_hc", res_new, res_ref, min_cos=0.999999)
    c_x, ma_x = check_cos("w11 (a) out_xn", xn_new, xn_ref, min_cos=0.999999)
    c_q, ma_q = check_cos("w11 (a) out_q8", dequant_q8_1(xn_q8_new), dequant_q8_1(xn_q8_ref), min_cos=0.99999)
    print(f"  [PASS] (a) k=8 + norm   | res cos={c_r:.7f} | xn cos={c_x:.7f} | q8 cos={c_q:.7f} (max_abs={ma_x:.2e})")

    # (b) d_k_active=5 with NaNs in moe_down[5..7] -> prove skipped cold slots are NEVER read!
    moe_down_nan = moe_down.clone()
    moe_down_nan[5:].fill_(float("nan"))
    topk_w_5 = topk_w.clone()
    topk_w_5[5:] = 0.0
    d_k5 = torch.tensor([5], device=dev, dtype=torch.int32)

    res_ref_5 = res_hc_init.clone()
    xn_ref_5 = torch.empty((hc, n_embd), device=dev, dtype=torch.bfloat16)
    xn_q8_ref_5 = torch.empty((q8_bytes_4,), device=dev, dtype=torch.uint8)
    torch.dot(sh_gate_w, cur_bf16.float(), out=sh_gate_buf[0])
    moe_weighted_reduce(moe_down[:5].contiguous(), topk_w[:5].contiguous(), shared_out=sh_down, shared_gate=sh_gate_buf, out=moe_out_buf)
    hc_combine_and_rmsnorm_q8_1(res_ref_5, moe_out_buf, ffn_inject, next_w_norm, out_xn=xn_ref_5, out_xn_q8_1=xn_q8_ref_5)

    res_new_5 = res_hc_init.clone()
    xn_new_5 = torch.empty((hc, n_embd), device=dev, dtype=torch.bfloat16)
    xn_q8_new_5 = torch.empty((q8_bytes_4,), device=dev, dtype=torch.uint8)
    moe_reduce_and_hc_combine_rmsnorm_q8_1(
        moe_down_nan, topk_w_5, sh_down, sh_gate_w, cur_bf16, res_new_5, ffn_inject,
        next_w_norm, xn_new_5, xn_q8_new_5, d_k_active=d_k5,
    )
    torch.cuda.synchronize()
    assert not torch.isnan(res_new_5).any() and not torch.isnan(xn_new_5).any(), "NaN leaked from skipped slots!"
    c_r5, _ = check_cos("w11 (b) k_act=5 res", res_new_5, res_ref_5, min_cos=0.999999)
    c_x5, _ = check_cos("w11 (b) k_act=5 xn", xn_new_5, xn_ref_5, min_cos=0.999999)
    print(f"  [PASS] (b) k_act=5 NaN  | res cos={c_r5:.7f} | xn cos={c_x5:.7f} | ZERO NaN leaks!")

    # (c) next_w_norm=None (Layer 0 plain combine!)
    res_ref_0 = res_hc_init.clone()
    torch.dot(sh_gate_w, cur_bf16.float(), out=sh_gate_buf[0])
    moe_weighted_reduce(moe_down, topk_w, shared_out=sh_down, shared_gate=sh_gate_buf, out=moe_out_buf)
    hc_combine_post(res_ref_0, moe_out_buf, ffn_inject)

    res_new_0 = res_hc_init.clone()
    moe_reduce_and_hc_combine_rmsnorm_q8_1(
        moe_down, topk_w, sh_down, sh_gate_w, cur_bf16, res_new_0, ffn_inject,
        None, None, None, d_k_active=None,
    )
    torch.cuda.synchronize()
    c_r0, ma_r0 = check_cos("w11 (c) plain combine", res_new_0, res_ref_0, min_cos=0.999999)
    print(f"  [PASS] (c) norm=None    | res cos={c_r0:.7f} (max_abs={ma_r0:.2e})")

    # CUDAGraph micro-benchmark: OLD (3 launches) vs NEW (1 launch)
    t_old_4 = bench_graph_us(run_old_4)
    t_new_4 = bench_graph_us(
        lambda: moe_reduce_and_hc_combine_rmsnorm_q8_1(
            moe_down, topk_w, sh_down, sh_gate_w, cur_bf16, res_new, ffn_inject,
            next_w_norm, xn_new, xn_q8_new, d_k_active=None,
        )
    )
    print(f"  [BENCH] CUDAGraph       | OLD 3L={t_old_4:>6.2f} us -> NEW 1L={t_new_4:>6.2f} us ({t_old_4 / t_new_4:.2f}x, 40L saved={(t_old_4 - t_new_4)*40/1000:.2f} ms)")

    print("\nALL WAVE 10 + WAVE 11 NATIVE MEGAKERNEL FUSION + CUDAGRAPH TESTS PASSED!")


if __name__ == "__main__":
    main()
