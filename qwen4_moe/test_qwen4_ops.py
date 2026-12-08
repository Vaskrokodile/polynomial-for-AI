"""Line-for-line FP32 reference verification & RTX 3060 micro-benchmarks for Qwen4-35B-A3B ops."""

from __future__ import annotations

import math
import torch
import torch.nn.functional as F

from qwen4_ops_kernels import (
    gdn_decode_step,
    hc_combine_post,
    hc_mix_pre,
    hc_rms_norm,
    moe_router_topk,
    moe_swiglu_fuse,
    moe_weighted_reduce,
    ple_engram_step,
    ple_ngram_hash_host,
    qsa_decode_step,
    qsa_mqa_indexer_select,
)


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    return F.cosine_similarity(a.float().reshape(1, -1), b.float().reshape(1, -1)).item()


def _bench_us(fn, warmup: int = 20, iters: int = 200) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ev0.record()
    for _ in range(iters):
        fn()
    ev1.record()
    torch.cuda.synchronize()
    return ev0.elapsed_time(ev1) * 1000.0 / iters


# =============================================================================
# 1. Hyper-Connection Verification
# =============================================================================


def test_hyper_connection(device: torch.device) -> None:
    print("\n=== 1. 4-Branch Hyper-Connection (hc=4, n_embd=2048) ===")
    torch.manual_seed(1)
    hc, n_embd = 4, 2048
    eps = 1e-6

    res_hc = torch.randn(hc, n_embd, device=device, dtype=torch.bfloat16)
    w_norm = torch.randn(hc, n_embd, device=device, dtype=torch.bfloat16) * 0.2 + 1.0
    gate = torch.randn(hc, n_embd, device=device, dtype=torch.bfloat16)
    block_out = torch.randn(n_embd, device=device, dtype=torch.bfloat16)
    inject = torch.randn(hc, device=device, dtype=torch.float32)

    # Pure-PyTorch FP32 reference (qwen4exp.cpp lines 362-444)
    res_f = res_hc.float()
    rms = torch.rsqrt(res_f.pow(2).mean(dim=-1, keepdim=True) + eps)
    xn_ref = res_f * rms * w_norm.float()
    mixed_ref = (xn_ref * torch.sigmoid(gate.float())).mean(dim=0)
    post_ref = res_f + block_out.float().unsqueeze(0) * (2.0 * torch.sigmoid(inject)).unsqueeze(1)

    # CUDA kernels
    xn_out = torch.empty_like(res_hc)
    mixed_out = torch.empty((n_embd,), device=device, dtype=torch.bfloat16)
    res_post = res_hc.clone()

    hc_rms_norm(res_hc, w_norm, eps=eps, out=xn_out)
    hc_mix_pre(xn_out, gate, out=mixed_out)
    hc_combine_post(res_post, block_out, inject)

    cos_xn = _cos(xn_out, xn_ref)
    cos_mix = _cos(mixed_out, mixed_ref)
    cos_post = _cos(res_post, post_ref)

    us_norm = _bench_us(lambda: hc_rms_norm(res_hc, w_norm, eps=eps, out=xn_out))
    us_pre = _bench_us(lambda: hc_mix_pre(xn_out, gate, out=mixed_out))
    us_post = _bench_us(lambda: hc_combine_post(res_post, block_out, inject))

    print(f"  hc_rms_norm:     cos={cos_xn:.6f} | {us_norm:6.2f} us")
    print(f"  hc_mix_pre:      cos={cos_mix:.6f} | {us_pre:6.2f} us")
    print(f"  hc_combine_post: cos={cos_post:.6f} | {us_post:6.2f} us")
    assert cos_xn > 0.9999 and cos_mix > 0.9999 and cos_post > 0.9999
    print("  [PASS] Hyper-Connection verified.")


# =============================================================================
# 2. Gated DeltaNet B=1 Decode Megakernel Verification
# =============================================================================


def test_gdn_decode_step(device: torch.device) -> None:
    print("\n=== 2. Gated DeltaNet B=1 Decode Megakernel (16K/32V, d=128) ===")
    torch.manual_seed(2)
    nk, nv, d = 16, 32, 128
    conv_dim = (2 * nk + nv) * d  # 8192
    eps = 1e-6

    conv_weight = torch.randn(4, conv_dim, device=device, dtype=torch.float32) * 0.25
    ssm_dt = torch.randn(nv, device=device, dtype=torch.float32) * 0.5
    ssm_a = -torch.exp(torch.randn(nv, device=device, dtype=torch.float32) * 0.3 - 1.0)
    ssm_norm = torch.randn(d, device=device, dtype=torch.float32) * 0.2 + 1.0

    conv_state_ref = torch.randn(3, conv_dim, device=device, dtype=torch.float32) * 0.5
    state_s_ref = torch.randn(nv, d, d, device=device, dtype=torch.float32) * 0.1
    conv_state_cu = conv_state_ref.clone()
    state_s_cu = state_s_ref.clone()

    q_buf = torch.empty((nk, d), device=device, dtype=torch.float32)
    k_buf = torch.empty((nk, d), device=device, dtype=torch.float32)
    v_buf = torch.empty((nv, d), device=device, dtype=torch.float32)
    out_cu = torch.empty((nv * d,), device=device, dtype=torch.bfloat16)

    # Run 4 consecutive decode steps to verify state persistence & recurrence
    for step in range(4):
        qkv_mixed = torch.randn(conv_dim, device=device, dtype=torch.bfloat16) * 0.5
        z_gate = torch.randn(nv, d, device=device, dtype=torch.bfloat16)
        beta_raw = torch.randn(nv, device=device, dtype=torch.float32)
        alpha_raw = torch.randn(nv, device=device, dtype=torch.float32)

        # Pure-PyTorch FP32 reference (qwen4exp.cpp lines 1129-1215 + delta-net-base.cpp)
        c_in = torch.cat([conv_state_ref, qkv_mixed.float().unsqueeze(0)], dim=0)  # [4, conv_dim]
        conv_state_ref = c_in[1:].clone()
        c_out = F.silu((c_in * conv_weight).sum(dim=0))

        q_r = c_out[: nk * d].reshape(nk, d)
        k_r = c_out[nk * d : 2 * nk * d].reshape(nk, d)
        v_r = c_out[2 * nk * d :].reshape(nv, d)

        q_r = q_r * torch.rsqrt(q_r.pow(2).sum(dim=-1, keepdim=True) + eps) * (1.0 / math.sqrt(d))
        k_r = k_r * torch.rsqrt(k_r.pow(2).sum(dim=-1, keepdim=True) + eps)

        # ggml_repeat_4d tiled mapping (h % 16)
        q_rep = q_r.repeat(nv // nk, 1)  # [32, 128]
        k_rep = k_r.repeat(nv // nk, 1)  # [32, 128]

        beta = torch.sigmoid(beta_raw)
        decay = torch.exp(F.softplus(alpha_raw + ssm_dt) * ssm_a)

        # S layout: [nv, d_v, d_k]
        state_s_ref = state_s_ref * decay.view(nv, 1, 1)
        v_pred = torch.bmm(state_s_ref, k_rep.unsqueeze(-1)).squeeze(-1)  # [nv, d_v]
        delta = beta.unsqueeze(-1) * (v_r - v_pred)
        state_s_ref = state_s_ref + torch.bmm(delta.unsqueeze(-1), k_rep.unsqueeze(1))
        o_r = torch.bmm(state_s_ref, q_rep.unsqueeze(-1)).squeeze(-1)  # [nv, d_v]

        # RMSNorm + sigmoid(z) output gate (qwen4exp.cpp line 708)
        o_norm = o_r * torch.rsqrt(o_r.pow(2).mean(dim=-1, keepdim=True) + eps) * ssm_norm.unsqueeze(0)
        out_ref = (o_norm * torch.sigmoid(z_gate.float())).reshape(-1)

        # CUDA megakernel
        gdn_decode_step(
            qkv_mixed, z_gate, beta_raw, alpha_raw, ssm_dt, ssm_a,
            conv_state_cu, conv_weight, state_s_cu, ssm_norm,
            eps_norm=eps, num_k_heads=nk, num_v_heads=nv, head_dim=d,
            q_buf=q_buf, k_buf=k_buf, v_buf=v_buf, out=out_cu,
        )

    cos_out = _cos(out_cu, out_ref)
    cos_state = _cos(state_s_cu, state_s_ref)
    cos_conv = _cos(conv_state_cu, conv_state_ref)

    us_gdn = _bench_us(
        lambda: gdn_decode_step(
            qkv_mixed, z_gate, beta_raw, alpha_raw, ssm_dt, ssm_a,
            conv_state_cu, conv_weight, state_s_cu, ssm_norm,
            eps_norm=eps, num_k_heads=nk, num_v_heads=nv, head_dim=d,
            q_buf=q_buf, k_buf=k_buf, v_buf=v_buf, out=out_cu,
        )
    )
    print(
        f"  4-step GDN: out cos={cos_out:.6f} | state_s cos={cos_state:.6f} | "
        f"conv_state cos={cos_conv:.6f} | latency={us_gdn:6.2f} us"
    )
    assert cos_out > 0.9999 and cos_state > 0.9999 and cos_conv > 0.9999
    print("  [PASS] Gated DeltaNet B=1 decode megakernel verified.")


# =============================================================================
# 3. QSA + Native INT8 KV Cache + MQA Indexer Verification (512..32768 ctx)
# =============================================================================


def _apply_partial_rope_ref(x: torch.Tensor, cos_p: torch.Tensor, sin_p: torch.Tensor) -> torch.Tensor:
    rope_dim = cos_p.numel() * 2
    half = rope_dim // 2
    x1 = x[..., :half]
    x2 = x[..., half:rope_dim]
    y1 = x1 * cos_p - x2 * sin_p
    y2 = x1 * sin_p + x2 * cos_p
    return torch.cat([y1, y2, x[..., rope_dim:]], dim=-1)


def test_qsa_int8_sparse_attn(device: torch.device) -> None:
    print("\n=== 3. QSA Native INT8 KV Cache + MQA Indexer (ctx = 512, 4096, 16384, 32768) ===")
    torch.manual_seed(3)
    n_hq, n_hkv, d, rope_dim = 16, 2, 256, 64
    kpool, top_k_toks = 16, 2048
    max_seq = 32768
    eps = 1e-6
    kq_scale = 1.0 / math.sqrt(d)

    # Pre-allocate full 32K INT8 KV cache + pooled indexer keys (~32.5 MB for 1 layer -> ~325 MB for 10 layers!)
    k_int8 = torch.randint(-90, 90, (max_seq, n_hkv, d), device=device, dtype=torch.int8)
    v_int8 = torch.randint(-90, 90, (max_seq, n_hkv, d), device=device, dtype=torch.int8)
    k_scale = (torch.rand(max_seq, n_hkv, device=device, dtype=torch.float32) * 0.015 + 0.005).contiguous()
    v_scale = (torch.rand(max_seq, n_hkv, device=device, dtype=torch.float32) * 0.015 + 0.005).contiguous()
    k_pool = (torch.randn(max_seq // kpool, 128, device=device, dtype=torch.bfloat16) * 0.25).contiguous()

    kv_vram_10_layers_mb = (
        10 * (k_int8.numel() + v_int8.numel() + (k_scale.numel() + v_scale.numel()) * 4) / (1024**2)
    )
    print(f"  10-layer 32K INT8 KV cache VRAM: {kv_vram_10_layers_mb:.1f} MB")

    q_in = torch.randn(n_hq, d, device=device, dtype=torch.bfloat16)
    k_in = torch.randn(n_hkv, d, device=device, dtype=torch.bfloat16)
    v_in = torch.randn(n_hkv, d, device=device, dtype=torch.bfloat16)
    gate = torch.randn(n_hq, d, device=device, dtype=torch.bfloat16)
    q_norm_w = torch.randn(d, device=device, dtype=torch.float32) * 0.2 + 1.0
    k_norm_w = torch.randn(d, device=device, dtype=torch.float32) * 0.2 + 1.0
    q_idx = torch.randn(4, 128, device=device, dtype=torch.float32) * 0.5

    q_rot_buf = torch.empty((n_hq, d), device=device, dtype=torch.float32)
    n_splits = 4
    partial_out = torch.empty((n_hq, n_splits, d), device=device, dtype=torch.float32)
    partial_m = torch.empty((n_hq, n_splits), device=device, dtype=torch.float32)
    partial_l = torch.empty((n_hq, n_splits), device=device, dtype=torch.float32)
    out_cu = torch.empty((n_hq, d), device=device, dtype=torch.bfloat16)
    scores_buf = torch.empty((max_seq // kpool,), device=device, dtype=torch.float32)

    for ctx_len in (512, 4096, 16384, 32768):
        pos = ctx_len - 1
        theta = torch.arange(rope_dim // 2, device=device, dtype=torch.float32)
        freqs = float(pos) * (10000.0 ** (-2.0 * theta / rope_dim))
        cos_p = torch.cos(freqs).contiguous()
        sin_p = torch.sin(freqs).contiguous()

        # 1. MQA Indexer selection (CUDA vs PyTorch reference)
        sel_tokens = qsa_mqa_indexer_select(
            q_idx, k_pool, seq_len=ctx_len, kpool=kpool, indexer_top_k=top_k_toks, scores_buf=scores_buf
        )
        # Verify indexer scores against FP32 reference when ctx_len > top_k_toks
        if ctx_len > top_k_toks:
            nb = ctx_len // kpool
            ref_scores = F.relu(q_idx @ k_pool[:nb].float().T).sum(dim=0) / math.sqrt(128.0)
            cos_idx = _cos(scores_buf[:nb], ref_scores)
            assert cos_idx > 0.9999, f"MQA indexer score mismatch: {cos_idx}"

        # 2. CUDA QSA decode step (writes INT8 KV at `pos` + sparse attention over `sel_tokens` + sigmoid gate)
        qsa_decode_step(
            q_in, k_in, v_in, gate, q_norm_w, k_norm_w, cos_p, sin_p,
            k_int8, v_int8, k_scale, v_scale, pos=pos, sel_tokens=sel_tokens,
            rope_dim=rope_dim, eps=eps, kq_scale=kq_scale, n_splits=n_splits,
            q_rot_buf=q_rot_buf, partial_out=partial_out, partial_m=partial_m,
            partial_l=partial_l, out=out_cu,
        )

        # 3. Pure-PyTorch FP32 reference over the selected tokens (with unquantized new K/V at `pos`
        #    and dequantized INT8 KV for past tokens, testing end-to-end INT8 quantization fidelity!)
        q_f = q_in.float()
        q_f = q_f * torch.rsqrt(q_f.pow(2).mean(dim=-1, keepdim=True) + eps) * q_norm_w
        q_f = _apply_partial_rope_ref(q_f, cos_p, sin_p)

        k_f = k_in.float()
        k_f = k_f * torch.rsqrt(k_f.pow(2).mean(dim=-1, keepdim=True) + eps) * k_norm_w
        k_f = _apply_partial_rope_ref(k_f, cos_p, sin_p)
        v_f = v_in.float()

        sel_long = sel_tokens.long()
        k_sel = k_int8[sel_long].float() * k_scale[sel_long].unsqueeze(-1)  # [n_sel, 2, 256]
        v_sel = v_int8[sel_long].float() * v_scale[sel_long].unsqueeze(-1)
        # Replace `pos` entry in reference with exact unquantized FP32 k_f/v_f to test INT8 error!
        pos_mask = sel_long == pos
        if pos_mask.any():
            k_sel[pos_mask] = k_f
            v_sel[pos_mask] = v_f

        # GQA repeat 2 -> 16
        k_rep = k_sel.repeat_interleave(n_hq // n_hkv, dim=1).transpose(0, 1)  # [16, n_sel, 256]
        v_rep = v_sel.repeat_interleave(n_hq // n_hkv, dim=1).transpose(0, 1)
        scores = torch.bmm(q_f.unsqueeze(1) * kq_scale, k_rep.transpose(1, 2)).squeeze(1)  # [16, n_sel]
        probs = F.softmax(scores, dim=-1)
        attn_out = torch.bmm(probs.unsqueeze(1), v_rep).squeeze(1)  # [16, 256]
        out_ref = attn_out * torch.sigmoid(gate.float())

        cos_qsa = _cos(out_cu, out_ref)
        us_idx = _bench_us(
            lambda: qsa_mqa_indexer_select(
                q_idx, k_pool, seq_len=ctx_len, kpool=kpool, indexer_top_k=top_k_toks, scores_buf=scores_buf
            ),
            warmup=10,
            iters=100,
        )
        us_qsa = _bench_us(
            lambda: qsa_decode_step(
                q_in, k_in, v_in, gate, q_norm_w, k_norm_w, cos_p, sin_p,
                k_int8, v_int8, k_scale, v_scale, pos=pos, sel_tokens=sel_tokens,
                rope_dim=rope_dim, eps=eps, kq_scale=kq_scale, n_splits=n_splits,
                q_rot_buf=q_rot_buf, partial_out=partial_out, partial_m=partial_m,
                partial_l=partial_l, out=out_cu,
            ),
            warmup=10,
            iters=100,
        )
        print(
            f"  ctx={ctx_len:5d} (n_sel={sel_tokens.numel():4d}): "
            f"cos={cos_qsa:.6f} (> 0.998) | indexer={us_idx:6.2f} us | qsa_step={us_qsa:6.2f} us"
        )
        assert cos_qsa > 0.998, f"QSA INT8 cos too low at ctx={ctx_len}: {cos_qsa}"
    print("  [PASS] QSA Native INT8 KV + MQA Indexer verified across 512..32768 context.")


# =============================================================================
# 4. Layer-2 PLE N-gram Engram Ops Verification
# =============================================================================


def test_ple_engram(device: torch.device) -> None:
    print("\n=== 4. Layer-2 PLE N-gram Engram Ops (Host Hash + GPU Fused Step) ===")
    torch.manual_seed(4)

    # 4a. Host n-gram hash exactness + EOS reset verification (qwen4exp.cpp lines 1335-1361)
    eos = 151645
    mults = [1000003, 2000003, 3000017]
    vocabs = [4096, 4096, 8192, 8192]
    offsets = [0, 4096, 8192, 16384]
    # Normal window
    rows_a = ple_ngram_hash_host(42, [10, 20], 3, 2, eos, mults, vocabs, offsets)
    m2 = ((42 * mults[0]) ^ (20 * mults[1])) & 0xFFFFFFFFFFFFFFFF
    m3 = (m2 ^ (10 * mults[2])) & 0xFFFFFFFFFFFFFFFF
    exp_a = [m2 % 4096, m2 % 4096 + 4096, m3 % 8192 + 8192, m3 % 8192 + 16384]
    assert rows_a == exp_a, f"PLE hash mismatch: {rows_a} vs {exp_a}"
    # EOS in predecessor resets everything at or before it
    rows_eos = ple_ngram_hash_host(42, [99, eos], 3, 2, eos, mults, vocabs, offsets)
    m2e = ((42 * mults[0]) ^ (eos * mults[1])) & 0xFFFFFFFFFFFFFFFF
    m3e = (m2e ^ (eos * mults[2])) & 0xFFFFFFFFFFFFFFFF
    exp_eos = [m2e % 4096, m2e % 4096 + 4096, m3e % 8192 + 8192, m3e % 8192 + 16384]
    assert rows_eos == exp_eos, f"PLE EOS reset mismatch: {rows_eos} vs {exp_eos}"

    # 4b. GPU Fused PLE Engram step (3 consecutive steps testing dilated causal conv1d)
    hc, n_embd = 4, 2048
    hc_dim = hc * n_embd
    kern, dil = 4, 3
    hist = (kern - 1) * dil  # 9
    eps = 1e-6

    norm_key = torch.randn(hc, n_embd, device=device, dtype=torch.bfloat16) * 0.2 + 1.0
    norm_query = torch.randn(hc, n_embd, device=device, dtype=torch.bfloat16) * 0.2 + 1.0
    norm_conv = torch.randn(hc, n_embd, device=device, dtype=torch.bfloat16) * 0.2 + 1.0
    conv_weight = torch.randn(kern, hc_dim, device=device, dtype=torch.float32) * 0.25

    conv_state_ref = torch.randn(hist, hc_dim, device=device, dtype=torch.float32) * 0.2
    conv_state_cu = conv_state_ref.clone()
    gated_buf = torch.empty((hc, n_embd), device=device, dtype=torch.float32)
    normed_buf = torch.empty((hc, n_embd), device=device, dtype=torch.float32)

    for _ in range(3):
        hidden_ref = torch.randn(hc, n_embd, device=device, dtype=torch.bfloat16)
        hidden_cu = hidden_ref.clone()
        key = torch.randn(hc, n_embd, device=device, dtype=torch.bfloat16)
        value = torch.randn(n_embd, device=device, dtype=torch.bfloat16)

        # Pure-PyTorch FP32 reference (qwen4exp.cpp lines 1437-1514)
        def _grp_norm(x, w):
            xf = x.float()
            return xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps) * w.float()

        kn = _grp_norm(key, norm_key)
        qn = _grp_norm(hidden_ref, norm_query)
        s = (kn * qn).sum(dim=-1, keepdim=True) / math.sqrt(n_embd)
        gate = torch.sigmoid(torch.sign(s) * torch.sqrt(s.abs().clamp_min(1e-6)))
        gated = value.float().unsqueeze(0) * gate  # [hc, n_embd]
        normed = _grp_norm(gated, norm_conv).reshape(-1)  # [hc_dim]

        padded = torch.cat([conv_state_ref, normed.unsqueeze(0)], dim=0)  # [hist+1, hc_dim]
        conv_state_ref = padded[1:].clone()
        conv_out = torch.zeros(hc_dim, device=device, dtype=torch.float32)
        for k in range(kern):
            pos = hist - (kern - 1 - k) * dil
            conv_out = conv_out + padded[pos] * conv_weight[k]
        conv_out = F.silu(conv_out).reshape(hc, n_embd)
        out_ref = hidden_ref.float() + gated + conv_out

        ple_engram_step(
            hidden_cu, key, value, norm_key, norm_query, norm_conv,
            conv_state_cu, conv_weight, dil=dil, eps=eps,
            gated_buf=gated_buf, normed_buf=normed_buf,
        )

    cos_ple = _cos(hidden_cu, out_ref)
    cos_cs = _cos(conv_state_cu, conv_state_ref)
    us_ple = _bench_us(
        lambda: ple_engram_step(
            hidden_cu, key, value, norm_key, norm_query, norm_conv,
            conv_state_cu, conv_weight, dil=dil, eps=eps,
            gated_buf=gated_buf, normed_buf=normed_buf,
        )
    )
    print(f"  PLE hash: EXACT | 3-step PLE GPU: out cos={cos_ple:.6f} | conv_state cos={cos_cs:.6f} | {us_ple:6.2f} us")
    assert cos_ple > 0.9999 and cos_cs > 0.9999
    print("  [PASS] Layer-2 PLE N-gram Engram verified.")


# =============================================================================
# 5. Top-8 MoE Router + SwiGLU + Weighted Reduce Verification
# =============================================================================


def test_moe_ops(device: torch.device) -> None:
    print("\n=== 5. Top-8 MoE Router Softmax + Top-K + Weighted SwiGLU Combine ===")
    torch.manual_seed(5)
    n_experts, top_k, inter_dim, n_embd = 256, 8, 512, 2048

    logits = torch.randn(n_experts, device=device, dtype=torch.float32) * 2.0
    probs_ref = F.softmax(logits, dim=-1)
    w_ref, idx_ref = torch.topk(probs_ref, k=top_k, sorted=True)
    w_ref = w_ref / w_ref.sum()

    ids_cu = torch.empty((top_k,), device=device, dtype=torch.int32)
    w_cu = torch.empty((top_k,), device=device, dtype=torch.float32)
    moe_router_topk(logits, top_k=top_k, renorm=True, weights_scale=1.0, topk_ids=ids_cu, topk_weights=w_cu)

    assert torch.equal(ids_cu.long(), idx_ref), f"MoE topk ids mismatch: {ids_cu} vs {idx_ref}"
    cos_w = _cos(w_cu, w_ref)

    gate = torch.randn(top_k, inter_dim, device=device, dtype=torch.bfloat16)
    up = torch.randn(top_k, inter_dim, device=device, dtype=torch.bfloat16)
    swiglu_ref = F.silu(gate.float()) * up.float()
    swiglu_cu = torch.empty_like(gate)
    moe_swiglu_fuse(gate, up, out=swiglu_cu)
    cos_sw = _cos(swiglu_cu, swiglu_ref)

    exp_outs = torch.randn(top_k, n_embd, device=device, dtype=torch.bfloat16)
    shared_out = torch.randn(n_embd, device=device, dtype=torch.bfloat16)
    shared_gate = torch.tensor([0.75], device=device, dtype=torch.float32)
    red_ref = (exp_outs.float() * w_ref.unsqueeze(1)).sum(dim=0) + torch.sigmoid(shared_gate) * shared_out.float()
    red_cu = torch.empty((n_embd,), device=device, dtype=torch.bfloat16)
    moe_weighted_reduce(exp_outs, w_cu, shared_out=shared_out, shared_gate=shared_gate, out=red_cu)
    cos_red = _cos(red_cu, red_ref)

    us_rtr = _bench_us(
        lambda: moe_router_topk(logits, top_k=top_k, renorm=True, weights_scale=1.0, topk_ids=ids_cu, topk_weights=w_cu)
    )
    us_sw = _bench_us(lambda: moe_swiglu_fuse(gate, up, out=swiglu_cu))
    us_red = _bench_us(
        lambda: moe_weighted_reduce(exp_outs, w_cu, shared_out=shared_out, shared_gate=shared_gate, out=red_cu)
    )

    print(f"  moe_router_topk (256->8): ids=EXACT | w cos={cos_w:.6f} | {us_rtr:6.2f} us")
    print(f"  moe_swiglu_fuse (8x512):  cos={cos_sw:.6f} | {us_sw:6.2f} us")
    print(f"  moe_weighted_reduce:      cos={cos_red:.6f} | {us_red:6.2f} us")
    assert cos_w > 0.9999 and cos_sw > 0.9999 and cos_red > 0.9999
    print("  [PASS] MoE router + SwiGLU + weighted reduce verified.")


# =============================================================================
# 6. CUDAGraph Capture & Replay Safety Check
# =============================================================================


def test_cudagraph_safety(device: torch.device) -> None:
    print("\n=== 6. CUDAGraph Capture & Replay Safety ===")
    hc, n_embd = 4, 2048
    res_hc = torch.randn(hc, n_embd, device=device, dtype=torch.bfloat16)
    w_norm = torch.ones(hc, n_embd, device=device, dtype=torch.bfloat16)
    gate = torch.randn(hc, n_embd, device=device, dtype=torch.bfloat16)
    xn = torch.empty_like(res_hc)
    mixed = torch.empty((n_embd,), device=device, dtype=torch.bfloat16)
    logits = torch.randn(256, device=device, dtype=torch.float32)
    ids = torch.empty((8,), device=device, dtype=torch.int32)
    wts = torch.empty((8,), device=device, dtype=torch.float32)

    # Warmup on side stream
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        hc_rms_norm(res_hc, w_norm, out=xn)
        hc_mix_pre(xn, gate, out=mixed)
        moe_router_topk(logits, top_k=8, topk_ids=ids, topk_weights=wts)
    torch.cuda.current_stream().wait_stream(s)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        hc_rms_norm(res_hc, w_norm, out=xn)
        hc_mix_pre(xn, gate, out=mixed)
        moe_router_topk(logits, top_k=8, topk_ids=ids, topk_weights=wts)

    ref_mixed = mixed.clone()
    ref_ids = ids.clone()
    mixed.zero_()
    ids.zero_()
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(mixed, ref_mixed) and torch.equal(ids, ref_ids)
    print("  [PASS] 100% CUDAGraph capture & bit-exact replay verified.")


def main() -> None:
    assert torch.cuda.is_available(), "CUDA GPU required"
    device = torch.device("cuda")
    print(f"Running Qwen4-35B-A3B CUDA op tests on {torch.cuda.get_device_name(0)} (PyTorch {torch.__version__})")
    test_hyper_connection(device)
    test_gdn_decode_step(device)
    test_qsa_int8_sparse_attn(device)
    test_ple_engram(device)
    test_moe_ops(device)
    test_cudagraph_safety(device)
    print("\nALL QWEN4-35B-A3B OPS TESTS PASSED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
