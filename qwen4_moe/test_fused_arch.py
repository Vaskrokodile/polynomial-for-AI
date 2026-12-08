r"""
Verification & Latency Benchmark Suite for Phase 1B Fused Architectural Megakernels
(`E:\polynomial-for-AI\qwen4_moe\fused_arch_kernels.py`).

Tests:
  1. gdn_decode_step_bf16_fused vs FP32 gdn_decode_step (4 decode steps, cos >= 0.999)
  2. hc_combine_and_rmsnorm_q8_1 vs unfused (hc_combine_post + hc_rms_norm + quantize_x_q8_1)
  3. hc_w4_up_and_mix_pre vs unfused (gemv_w4_g32_dp4a + hc_mix_pre + quantize_x_q8_1)
  4. moe_router_topk_vram_aware (100% VRAM mode, Top-1 exact + VRAM-tail mode, soft bonus)
  5. torch.cuda.CUDAGraph capture & replay verification for all 4 kernels
  6. Prints OLD vs NEW latency (µs) and total estimated ms/tok saved (30 GDN + 80 HC).
"""

from __future__ import annotations

import os
import sys
import torch
import torch.nn.functional as F

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from fused_arch_kernels import (
    gdn_decode_step_bf16_fused,
    hc_combine_and_rmsnorm_q8_1,
    hc_w4_up_and_mix_pre,
    moe_router_topk_vram_aware,
)
from qwen4_ops_kernels import (
    gdn_decode_step,
    hc_combine_post,
    hc_mix_pre,
    hc_rms_norm,
    moe_router_topk_adaptive,
)
from ggml_gemv_kernels import (
    Q8_1_BLOCK_BYTES,
    gemv_w4_g32_dp4a,
    quantize_w4_g32,
    quantize_x_q8_1,
)


def cosine_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().float().reshape(-1)
    bf = b.detach().float().reshape(-1)
    return float(F.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item())


def bench_us(fn, warmup: int = 20, iters: int = 200) -> float:
    """Measure pure GPU kernel latency inside a CUDAGraph (zero WDDM launch jitter)."""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(warmup):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(iters):
            fn()
    torch.cuda.synchronize()

    # Warmup replay
    g.replay()
    torch.cuda.synchronize()

    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ev0.record()
    for _ in range(5):
        g.replay()
    ev1.record()
    torch.cuda.synchronize()
    return ev0.elapsed_time(ev1) * 1000.0 / (5 * iters)


def test_gdn_bf16_fused() -> tuple[float, float, float]:
    print("\n[1/5] Testing gdn_decode_step_bf16_fused (4 steps + benchmark)...")
    dev = torch.device("cuda")
    torch.manual_seed(42)
    num_k, num_v, hd = 16, 32, 128
    conv_dim = (2 * num_k + num_v) * hd  # 8192

    conv_weight = torch.randn((4, conv_dim), device=dev, dtype=torch.float32) * 0.25
    ssm_dt = torch.randn((num_v,), device=dev, dtype=torch.float32) * 0.5
    ssm_a = -torch.exp(torch.randn((num_v,), device=dev, dtype=torch.float32) * 0.3 - 1.0)
    ssm_norm = torch.ones((hd,), device=dev, dtype=torch.float32) + torch.randn((hd,), device=dev) * 0.1

    conv_state_ref = torch.randn((3, conv_dim), device=dev, dtype=torch.float32) * 0.5
    conv_state_new = conv_state_ref.clone()

    state_s_fp32 = torch.randn((num_v, hd, hd), device=dev, dtype=torch.float32) * 0.1
    state_s_bf16 = state_s_fp32.to(torch.bfloat16).contiguous()

    q_buf = torch.empty((num_k, hd), device=dev, dtype=torch.float32)
    k_buf = torch.empty((num_k, hd), device=dev, dtype=torch.float32)
    v_buf = torch.empty((num_v, hd), device=dev, dtype=torch.float32)
    out_ref = torch.empty((num_v, hd), device=dev, dtype=torch.bfloat16)
    out_new = torch.empty((num_v, hd), device=dev, dtype=torch.bfloat16)

    min_cos = 1.0
    for step in range(4):
        qkv = torch.randn((conv_dim,), device=dev, dtype=torch.bfloat16) * 0.5
        beta_raw = torch.randn((num_v,), device=dev, dtype=torch.float32)
        alpha_raw = torch.randn((num_v,), device=dev, dtype=torch.float32)
        z_gate = torch.randn((num_v, hd), device=dev, dtype=torch.bfloat16)

        gdn_decode_step(
            qkv, z_gate, beta_raw, alpha_raw,
            ssm_dt, ssm_a, conv_state_ref, conv_weight, state_s_fp32, ssm_norm,
            eps_norm=1e-6, num_k_heads=num_k, num_v_heads=num_v,
            q_buf=q_buf, k_buf=k_buf, v_buf=v_buf, out=out_ref,
        )
        gdn_decode_step_bf16_fused(
            qkv, z_gate, beta_raw, alpha_raw,
            ssm_dt, ssm_a, conv_state_new, conv_weight, state_s_bf16, ssm_norm,
            eps_norm=1e-6, num_k_heads=num_k, num_v_heads=num_v, out=out_new,
        )
        c = cosine_sim(out_ref, out_new)
        min_cos = min(min_cos, c)

    conv_max_diff = float((conv_state_ref - conv_state_new).abs().max().item())
    state_cos = cosine_sim(state_s_fp32, state_s_bf16)

    # Benchmark OLD vs NEW
    qkv = torch.randn((conv_dim,), device=dev, dtype=torch.bfloat16) * 0.5
    beta_raw = torch.randn((num_v,), device=dev, dtype=torch.float32)
    alpha_raw = torch.randn((num_v,), device=dev, dtype=torch.float32)
    z_gate = torch.randn((num_v, hd), device=dev, dtype=torch.bfloat16)

    old_us = bench_us(lambda: gdn_decode_step(
        qkv, z_gate, beta_raw, alpha_raw,
        ssm_dt, ssm_a, conv_state_ref, conv_weight, state_s_fp32, ssm_norm,
        eps_norm=1e-6, num_k_heads=num_k, num_v_heads=num_v,
        q_buf=q_buf, k_buf=k_buf, v_buf=v_buf, out=out_ref,
    ))
    new_us = bench_us(lambda: gdn_decode_step_bf16_fused(
        qkv, z_gate, beta_raw, alpha_raw,
        ssm_dt, ssm_a, conv_state_new, conv_weight, state_s_bf16, ssm_norm,
        eps_norm=1e-6, num_k_heads=num_k, num_v_heads=num_v, out=out_new,
    ))

    print(
        f"  GDN 4-step min_cos={min_cos:.6f}, state_cos={state_cos:.6f}, "
        f"conv_state_max_diff={conv_max_diff:.2e}"
    )
    print(f"  GDN latency: OLD={old_us:.2f} us -> NEW={new_us:.2f} us ({old_us / new_us:.2f}x speedup)")
    assert min_cos >= 0.999, f"GDN output cosine too low: {min_cos}"
    assert conv_max_diff == 0.0, f"conv_state mismatch: {conv_max_diff}"
    return old_us, new_us, min_cos


def test_hc_combine_rmsnorm_q8_1() -> tuple[float, float, float]:
    print("\n[2/5] Testing hc_combine_and_rmsnorm_q8_1...")
    dev = torch.device("cuda")
    torch.manual_seed(123)
    hc, n_embd = 4, 2048
    n_blocks = (hc * n_embd) // 32

    res_ref = torch.randn((hc, n_embd), device=dev, dtype=torch.bfloat16)
    res_new = res_ref.clone()
    block_out = torch.randn((n_embd,), device=dev, dtype=torch.bfloat16)
    inject = torch.randn((hc,), device=dev, dtype=torch.float32)
    next_w_norm = torch.ones((hc, n_embd), device=dev, dtype=torch.bfloat16) + torch.randn((hc, n_embd), device=dev, dtype=torch.bfloat16) * 0.1

    xn_ref = torch.empty((hc, n_embd), device=dev, dtype=torch.bfloat16)
    xn_new = torch.empty((hc, n_embd), device=dev, dtype=torch.bfloat16)
    q8_ref = torch.empty((n_blocks * Q8_1_BLOCK_BYTES,), device=dev, dtype=torch.uint8)
    q8_new = torch.empty((n_blocks * Q8_1_BLOCK_BYTES,), device=dev, dtype=torch.uint8)

    # Unfused reference
    hc_combine_post(res_ref, block_out, inject)
    hc_rms_norm(res_ref, next_w_norm, out=xn_ref)
    quantize_x_q8_1(xn_ref.reshape(-1), out_q8_1=q8_ref)

    # Fused kernel
    hc_combine_and_rmsnorm_q8_1(res_new, block_out, inject, next_w_norm, out_xn=xn_new, out_xn_q8_1=q8_new)

    res_cos = cosine_sim(res_ref, res_new)
    xn_cos = cosine_sim(xn_ref, xn_new)

    # Verify BlockQ8_1 output by running a real W4_G32 GEMV against both q8_ref and q8_new!
    W_test = torch.randn((256, hc * n_embd), device=dev, dtype=torch.float32) * 0.05
    W_q4, W_sc = quantize_w4_g32(W_test)
    y_ref = gemv_w4_g32_dp4a(W_q4, W_sc, q8_ref, None, 256, hc * n_embd)
    y_new = gemv_w4_g32_dp4a(W_q4, W_sc, q8_new, None, 256, hc * n_embd)
    q8_cos = cosine_sim(y_ref, y_new)

    old_us = bench_us(lambda: (
        hc_combine_post(res_ref, block_out, inject),
        hc_rms_norm(res_ref, next_w_norm, out=xn_ref),
        quantize_x_q8_1(xn_ref.reshape(-1), out_q8_1=q8_ref),
    ))
    new_us = bench_us(lambda: hc_combine_and_rmsnorm_q8_1(
        res_new, block_out, inject, next_w_norm, out_xn=xn_new, out_xn_q8_1=q8_new
    ))

    print(f"  HC combine+RMSNorm+Q8_1: res_cos={res_cos:.7f}, xn_cos={xn_cos:.7f}, q8_gemv_cos={q8_cos:.7f}")
    print(f"  HC combine+RMSNorm+Q8_1 latency: OLD={old_us:.2f} us -> NEW={new_us:.2f} us ({old_us / new_us:.2f}x speedup)")
    assert res_cos > 0.9999 and xn_cos > 0.9999 and q8_cos > 0.9999
    return old_us, new_us, min(res_cos, xn_cos, q8_cos)


def test_hc_w4_up_and_mix_pre() -> tuple[float, float, float]:
    print("\n[3/5] Testing hc_w4_up_and_mix_pre...")
    dev = torch.device("cuda")
    torch.manual_seed(456)
    hc, n_embd, k_lo = 4, 2048, 256
    M = hc * n_embd  # 8192

    W_up = torch.randn((M, k_lo), device=dev, dtype=torch.float32) * 0.1
    W_up_q4, W_up_sc = quantize_w4_g32(W_up)
    lo_bf16 = torch.randn((k_lo,), device=dev, dtype=torch.bfloat16)
    lo_q8 = quantize_x_q8_1(lo_bf16)
    xn_bf16 = torch.randn((hc, n_embd), device=dev, dtype=torch.bfloat16)

    gate_buf = torch.empty((M,), device=dev, dtype=torch.bfloat16)
    cur_ref = torch.empty((n_embd,), device=dev, dtype=torch.bfloat16)
    cur_new = torch.empty((n_embd,), device=dev, dtype=torch.bfloat16)
    cur_q8_ref = torch.empty(((n_embd // 32) * Q8_1_BLOCK_BYTES,), device=dev, dtype=torch.uint8)
    cur_q8_new = torch.empty(((n_embd // 32) * Q8_1_BLOCK_BYTES,), device=dev, dtype=torch.uint8)

    # Unfused reference
    gemv_w4_g32_dp4a(W_up_q4, W_up_sc, lo_q8, gate_buf, M, k_lo)
    hc_mix_pre(xn_bf16, gate_buf.view(hc, n_embd), out=cur_ref)
    quantize_x_q8_1(cur_ref, out_q8_1=cur_q8_ref)

    # Fused kernel
    hc_w4_up_and_mix_pre(W_up_q4, W_up_sc, lo_q8, xn_bf16, out_cur=cur_new, out_cur_q8_1=cur_q8_new)

    cur_cos = cosine_sim(cur_ref, cur_new)
    W_chk = torch.randn((128, n_embd), device=dev, dtype=torch.float32) * 0.05
    W_chk_q4, W_chk_sc = quantize_w4_g32(W_chk)
    y_ref = gemv_w4_g32_dp4a(W_chk_q4, W_chk_sc, cur_q8_ref, None, 128, n_embd)
    y_new = gemv_w4_g32_dp4a(W_chk_q4, W_chk_sc, cur_q8_new, None, 128, n_embd)
    q8_cos = cosine_sim(y_ref, y_new)

    old_us = bench_us(lambda: (
        gemv_w4_g32_dp4a(W_up_q4, W_up_sc, lo_q8, gate_buf, M, k_lo),
        hc_mix_pre(xn_bf16, gate_buf.view(hc, n_embd), out=cur_ref),
        quantize_x_q8_1(cur_ref, out_q8_1=cur_q8_ref),
    ))
    new_us = bench_us(lambda: hc_w4_up_and_mix_pre(
        W_up_q4, W_up_sc, lo_q8, xn_bf16, out_cur=cur_new, out_cur_q8_1=cur_q8_new
    ))

    print(f"  HC W4_up+mix_pre+Q8_1: cur_cos={cur_cos:.7f}, q8_gemv_cos={q8_cos:.7f}")
    print(f"  HC W4_up+mix_pre+Q8_1 latency: OLD={old_us:.2f} us -> NEW={new_us:.2f} us ({old_us / new_us:.2f}x speedup)")
    assert cur_cos > 0.9999 and q8_cos > 0.9999
    return old_us, new_us, min(cur_cos, q8_cos)


def test_vram_aware_router() -> tuple[float, float]:
    print("\n[4/5] Testing moe_router_topk_vram_aware...")
    dev = torch.device("cuda")
    torch.manual_seed(789)

    logits = torch.randn((256,), device=dev, dtype=torch.float32) * 2.0
    # Simulate 60% of experts resident in VRAM; force global top-1 (expert 7) to be in RAM
    is_vram = (torch.rand((256,), device=dev) < 0.6).to(torch.uint8)
    logits[7] = 12.0
    is_vram[7] = 0

    ids = torch.empty((8,), device=dev, dtype=torch.int32)
    wts = torch.empty((8,), device=dev, dtype=torch.float32)
    d_k = torch.empty((1,), device=dev, dtype=torch.int32)
    d_acc = torch.zeros((1,), device=dev, dtype=torch.int32)

    # Mode A: 100% VRAM (vram_only_tail=True, keep_top1_exact=False)
    moe_router_topk_vram_aware(
        logits, is_vram, top_k=8, min_k=4, tau_cum=0.85,
        vram_only_tail=True, keep_top1_exact=False,
        topk_ids=ids, topk_weights=wts, d_k_active=d_k, d_k_accum=d_acc,
    )
    k_a = int(d_k.item())
    vram_hits_a = int(is_vram[ids[:k_a].long()].sum().item())
    w_sum_a = float(wts[:k_a].sum().item())
    w_tail_a = float(wts[k_a:].abs().sum().item())
    print(f"  Mode A (100% VRAM): k_active={k_a}, vram_hits={vram_hits_a}/{k_a}, w_sum={w_sum_a:.6f}, tail={w_tail_a:.1e}")
    assert vram_hits_a == k_a, "Mode A must select 100% VRAM experts!"
    assert abs(w_sum_a - 1.0) < 1e-5 and w_tail_a == 0.0

    # Mode B: Exact Top-1 + VRAM tail (vram_only_tail=True, keep_top1_exact=True)
    moe_router_topk_vram_aware(
        logits, is_vram, top_k=8, min_k=4, tau_cum=0.85,
        vram_only_tail=True, keep_top1_exact=True,
        topk_ids=ids, topk_weights=wts, d_k_active=d_k,
    )
    k_b = int(d_k.item())
    top1_id = int(ids[0].item())
    tail_vram_hits = int(is_vram[ids[1:k_b].long()].sum().item())
    w_sum_b = float(wts[:k_b].sum().item())
    print(f"  Mode B (Exact Top-1 + VRAM tail): top1={top1_id} (expected 7), tail_vram={tail_vram_hits}/{k_b-1}, k={k_b}, w_sum={w_sum_b:.6f}")
    assert top1_id == 7 and tail_vram_hits == k_b - 1 and abs(w_sum_b - 1.0) < 1e-5

    # Mode C: Exact match against moe_router_topk_adaptive when vram_only_tail=False, vram_bonus=0.0
    ids_ref, wts_ref, dk_ref = moe_router_topk_adaptive(logits, top_k=8, min_k=4, tau_cum=0.85)
    moe_router_topk_vram_aware(
        logits, is_vram, top_k=8, min_k=4, tau_cum=0.85,
        vram_only_tail=False, vram_bonus=0.0,
        topk_ids=ids, topk_weights=wts, d_k_active=d_k,
    )
    assert torch.equal(ids, ids_ref) and torch.equal(d_k, dk_ref)
    w_cos = cosine_sim(wts, wts_ref)
    print(f"  Mode C (exact parity vs adaptive router): ids_exact=True, w_cos={w_cos:.7f}")
    assert w_cos > 0.999999

    old_us = bench_us(lambda: moe_router_topk_adaptive(
        logits, top_k=8, min_k=4, tau_cum=0.85,
        topk_ids=ids_ref, topk_weights=wts_ref, d_k_active=dk_ref,
    ))
    new_us = bench_us(lambda: moe_router_topk_vram_aware(
        logits, is_vram, top_k=8, min_k=4, tau_cum=0.85,
        vram_only_tail=True, keep_top1_exact=False,
        topk_ids=ids, topk_weights=wts, d_k_active=d_k,
    ))
    print(f"  Router latency: OLD={old_us:.2f} us -> NEW={new_us:.2f} us")
    return old_us, new_us


def test_cudagraph_safety() -> None:
    print("\n[5/5] Testing torch.cuda.CUDAGraph capture & replay for all 4 kernels...")
    dev = torch.device("cuda")
    torch.manual_seed(999)

    # Allocate all static buffers
    qkv = torch.randn((8192,), device=dev, dtype=torch.bfloat16) * 0.5
    conv_state = torch.randn((3, 8192), device=dev, dtype=torch.float32) * 0.5
    conv_weight = torch.randn((4, 8192), device=dev, dtype=torch.float32) * 0.25
    beta_raw = torch.randn((32,), device=dev, dtype=torch.float32)
    alpha_raw = torch.randn((32,), device=dev, dtype=torch.float32)
    ssm_dt = torch.randn((32,), device=dev, dtype=torch.float32) * 0.5
    ssm_a = -torch.exp(torch.randn((32,), device=dev, dtype=torch.float32) * 0.3 - 1.0)
    z_gate = torch.randn((32, 128), device=dev, dtype=torch.bfloat16)
    ssm_norm = torch.ones((128,), device=dev, dtype=torch.float32)
    state_s_bf16 = torch.randn((32, 128, 128), device=dev, dtype=torch.bfloat16) * 0.1
    gdn_out = torch.empty((32, 128), device=dev, dtype=torch.bfloat16)

    res_hc = torch.randn((4, 2048), device=dev, dtype=torch.bfloat16)
    block_out = torch.randn((2048,), device=dev, dtype=torch.bfloat16)
    inject = torch.randn((4,), device=dev, dtype=torch.float32)
    next_w_norm = torch.ones((4, 2048), device=dev, dtype=torch.bfloat16)
    out_xn = torch.empty((4, 2048), device=dev, dtype=torch.bfloat16)
    out_xn_q8 = torch.empty((256 * Q8_1_BLOCK_BYTES,), device=dev, dtype=torch.uint8)

    W_up_q4, W_up_sc = quantize_w4_g32(torch.randn((8192, 256), device=dev, dtype=torch.float32) * 0.1)
    lo_q8 = quantize_x_q8_1(torch.randn((256,), device=dev, dtype=torch.bfloat16))
    out_cur = torch.empty((2048,), device=dev, dtype=torch.bfloat16)
    out_cur_q8 = torch.empty((64 * Q8_1_BLOCK_BYTES,), device=dev, dtype=torch.uint8)

    logits = torch.randn((256,), device=dev, dtype=torch.float32)
    is_vram = (torch.rand((256,), device=dev) < 0.7).to(torch.uint8)
    ids = torch.empty((8,), device=dev, dtype=torch.int32)
    wts = torch.empty((8,), device=dev, dtype=torch.float32)
    d_k = torch.empty((1,), device=dev, dtype=torch.int32)

    def step_all():
        gdn_decode_step_bf16_fused(
            qkv, z_gate, beta_raw, alpha_raw,
            ssm_dt, ssm_a, conv_state, conv_weight, state_s_bf16, ssm_norm, out=gdn_out,
        )
        hc_combine_and_rmsnorm_q8_1(
            res_hc, block_out, inject, next_w_norm, out_xn=out_xn, out_xn_q8_1=out_xn_q8,
        )
        hc_w4_up_and_mix_pre(
            W_up_q4, W_up_sc, lo_q8, out_xn, out_cur=out_cur, out_cur_q8_1=out_cur_q8,
        )
        moe_router_topk_vram_aware(
            logits, is_vram, top_k=8, min_k=4, tau_cum=0.85,
            vram_only_tail=True, keep_top1_exact=False,
            topk_ids=ids, topk_weights=wts, d_k_active=d_k,
        )

    # Warmup
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            step_all()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()

    # Save state before capture
    cs_snap = conv_state.clone()
    ss_snap = state_s_bf16.clone()
    rh_snap = res_hc.clone()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        step_all()
    torch.cuda.synchronize()

    # Run eager from identical snapshot
    conv_state.copy_(cs_snap)
    state_s_bf16.copy_(ss_snap)
    res_hc.copy_(rh_snap)
    step_all()
    torch.cuda.synchronize()
    gdn_eager = gdn_out.clone()
    cur_eager = out_cur.clone()
    ids_eager = ids.clone()

    # Replay graph from identical snapshot
    conv_state.copy_(cs_snap)
    state_s_bf16.copy_(ss_snap)
    res_hc.copy_(rh_snap)
    g.replay()
    torch.cuda.synchronize()

    assert torch.equal(gdn_out, gdn_eager), "CUDAGraph GDN mismatch!"
    assert torch.equal(out_cur, cur_eager), "CUDAGraph HC mismatch!"
    assert torch.equal(ids, ids_eager), "CUDAGraph Router mismatch!"
    print("  CUDAGraph capture + bit-exact replay: PASS (all 4 kernels)")


def main() -> None:
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    gdn_old, gdn_new, gdn_cos = test_gdn_bf16_fused()
    hc1_old, hc1_new, hc1_cos = test_hc_combine_rmsnorm_q8_1()
    hc2_old, hc2_new, hc2_cos = test_hc_w4_up_and_mix_pre()
    rt_old, rt_new = test_vram_aware_router()
    test_cudagraph_safety()

    # Per-token savings across Qwen4-35B-A3B (30 GDN layers, 80 HC combine+up steps, 40 MoE layers)
    gdn_save_ms = 30.0 * (gdn_old - gdn_new) / 1000.0
    hc1_save_ms = 80.0 * (hc1_old - hc1_new) / 1000.0
    hc2_save_ms = 80.0 * (hc2_old - hc2_new) / 1000.0
    total_save_ms = gdn_save_ms + hc1_save_ms + hc2_save_ms

    print("\n================ PHASE 1B FUSED ARCH SUMMARY ================")
    print(f"  GDN BF16 Fused (30x):      {gdn_old:6.2f} us -> {gdn_new:6.2f} us  | saves {gdn_save_ms:+.3f} ms/tok (cos={gdn_cos:.6f})")
    print(f"  HC Combine+Norm+Q8 (80x):  {hc1_old:6.2f} us -> {hc1_new:6.2f} us  | saves {hc1_save_ms:+.3f} ms/tok (cos={hc1_cos:.6f})")
    print(f"  HC W4_Up+MixPre+Q8 (80x):  {hc2_old:6.2f} us -> {hc2_new:6.2f} us  | saves {hc2_save_ms:+.3f} ms/tok (cos={hc2_cos:.6f})")
    print(f"  VRAM-Aware Router (40x):   {rt_old:6.2f} us -> {rt_new:6.2f} us")
    print(f"  TOTAL KERNEL TIME SAVED:   {total_save_ms:+.3f} ms/tok (plus 30 MB VRAM saved & zero PCIe tail stalls!)")
    print("=============================================================")


if __name__ == "__main__":
    main()
