"""Custom sm_86 (RTX 3060) NVRTC 12.4 CUDA Megakernels for Qwen4-35B-A3B (`qwen4exp.cpp`).

Zero external headers, 100% `torch.cuda.CUDAGraph`-safe, reuses
`E:\\polynomial-for-AI\\inference\\cuda_runtime.py` with PTX cache on `E:`.

Implemented fused ops (matching `E:\\llama-src\\src\\models\\qwen4exp.cpp` line-for-line):
1. 4-Branch Hyper-Connection: `hc_rms_norm`, `hc_mix_pre`, `hc_combine_post`
2. Gated DeltaNet B=1 Decode Megakernel: `gdn_decode_step`
   (depthwise conv1d + SiLU + L2 norm + 1/sqrt(d) + 16->32 head tile + FP32 state update +
   fused RMSNorm + sigmoid(z) output gate)
3. Qwen Sparse Attention (QSA) with Native INT8 Paged KV Cache + MQA Indexer:
   `qsa_indexer_update_pool`, `qsa_mqa_indexer_topk`, `qsa_decode_step`
4. Layer-2 PLE N-gram Engram Ops: `ple_ngram_hash_host`, `ple_engram_step`
5. Top-8 MoE Router Softmax + Top-K + Weighted SwiGLU Combine:
   `moe_router_topk`, `moe_swiglu_fuse`, `moe_weighted_reduce`
"""

from __future__ import annotations

import math
import os
import sys
from typing import List, Optional, Sequence, Tuple

import torch

_INFERENCE_DIR = r"E:\polynomial-for-AI\inference"
if _INFERENCE_DIR not in sys.path:
    sys.path.insert(0, _INFERENCE_DIR)

from cuda_runtime import CudaModule, compile_and_load  # noqa: E402

QWEN4_PTX_CACHE_DIR = r"E:\polynomial-for-AI\qwen4_moe\.ptx_cache"

_QWEN4_OPS_CUDA_SRC = r"""
// ============================================================================
// Helpers
// ============================================================================
__device__ __forceinline__ float fast_silu(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float fast_softplus(float x) {
    // Numerically stable softplus(x) = log(1 + exp(x))
    return (x > 20.0f) ? x : log1pf(expf(x));
}

__device__ __forceinline__ float block_reduce_sum_256(float val, float* smem) {
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    val = warp_reduce_sum(val);
    if (lane == 0) smem[warp] = val;
    __syncthreads();
    float total = (tid < 8) ? smem[tid] : 0.0f;
    if (warp == 0) total = warp_reduce_sum(total);
    if (tid == 0) smem[0] = total;
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ float block_reduce_max_256(float val, float* smem) {
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    val = warp_reduce_max(val);
    if (lane == 0) smem[warp] = val;
    __syncthreads();
    float m = (tid < 8) ? smem[tid] : -1e38f;
    if (warp == 0) m = warp_reduce_max(m);
    if (tid == 0) smem[0] = m;
    __syncthreads();
    return smem[0];
}

// ============================================================================
// 1. 4-Branch Hyper-Connection Kernels (qwen4exp.cpp lines 347-445)
// ============================================================================

extern "C" __global__ void hc_rms_norm_kernel(
    const unsigned short* __restrict__ res_hc,   // [hc, n_embd] BF16
    const unsigned short* __restrict__ w_norm,   // [hc, n_embd] BF16
    unsigned short* __restrict__ out_xn,         // [hc, n_embd] BF16
    int n_embd,
    float eps
) {
    int c = blockIdx.x;
    int tid = threadIdx.x;
    const unsigned short* x_row = res_hc + (long long)c * n_embd;
    const unsigned short* w_row = w_norm + (long long)c * n_embd;
    unsigned short* o_row = out_xn + (long long)c * n_embd;

    float sum_sq = 0.0f;
    for (int d = tid; d < n_embd; d += blockDim.x) {
        float v = bf16_to_f32(x_row[d]);
        sum_sq += v * v;
    }
    __shared__ float smem[8];
    float total_sq = block_reduce_sum_256(sum_sq, smem);
    float inv_rms = rsqrtf(total_sq / (float)n_embd + eps);

    for (int d = tid; d < n_embd; d += blockDim.x) {
        float v = bf16_to_f32(x_row[d]) * inv_rms * bf16_to_f32(w_row[d]);
        o_row[d] = f32_to_bf16(v);
    }
}

extern "C" __global__ void hc_pre_gated_kernel(
    const unsigned short* __restrict__ xn,       // [hc, n_embd] BF16
    const unsigned short* __restrict__ gate,     // [hc, n_embd] BF16
    unsigned short* __restrict__ mixed,          // [n_embd] BF16
    int hc,
    int n_embd
) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= n_embd) return;
    float acc = 0.0f;
    for (int c = 0; c < hc; ++c) {
        long long idx = (long long)c * n_embd + d;
        float x = bf16_to_f32(xn[idx]);
        float g = fast_sigmoid(bf16_to_f32(gate[idx]));
        acc += x * g;
    }
    mixed[d] = f32_to_bf16(acc * (1.0f / (float)hc));
}

extern "C" __global__ void hc_post_combine_kernel(
    unsigned short* __restrict__ res_hc,         // [hc, n_embd] BF16 (in-place update)
    const unsigned short* __restrict__ block_out,// [n_embd] BF16
    const float* __restrict__ inject,            // [hc] FP32
    int hc,
    int n_embd
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int total = hc * n_embd;
    if (tid >= total) return;
    int c = tid / n_embd;
    int d = tid - c * n_embd;
    float w = 2.0f * fast_sigmoid(inject[c]);
    float r = bf16_to_f32(res_hc[tid]);
    float b = bf16_to_f32(block_out[d]);
    res_hc[tid] = f32_to_bf16(r + b * w);
}

// ============================================================================
// 2. Gated DeltaNet B=1 Decode Megakernel (qwen4exp.cpp lines 1085-1222, 708)
// ============================================================================
// Stage A: Causal depthwise conv1d (K=4) + SiLU + L2 norm on Q/K (+ 1/sqrt(d) on Q)
extern "C" __global__ void gdn_conv_silu_l2norm_kernel(
    const unsigned short* __restrict__ qkv_mixed, // [conv_dim] BF16
    float* __restrict__ conv_state,               // [3, conv_dim] FP32 (updated in-place)
    const float* __restrict__ conv_weight,        // [4, conv_dim] FP32
    float* __restrict__ q_out,                    // [num_k_heads, head_dim] FP32
    float* __restrict__ k_out,                    // [num_k_heads, head_dim] FP32
    float* __restrict__ v_out,                    // [num_v_heads, head_dim] FP32
    int num_k_heads,
    int num_v_heads,
    int head_dim,
    float eps_norm
) {
    int h_blk = blockIdx.x; // 0 .. (2*num_k_heads + num_v_heads - 1)
    int d = threadIdx.x;    // 0 .. head_dim - 1 (128)
    int conv_dim = (2 * num_k_heads + num_v_heads) * head_dim;
    int ch = h_blk * head_dim + d;

    float s0 = conv_state[0 * conv_dim + ch];
    float s1 = conv_state[1 * conv_dim + ch];
    float s2 = conv_state[2 * conv_dim + ch];
    float cur = bf16_to_f32(qkv_mixed[ch]);

    // Shift rolling conv state in-place
    conv_state[0 * conv_dim + ch] = s1;
    conv_state[1 * conv_dim + ch] = s2;
    conv_state[2 * conv_dim + ch] = cur;

    float c_val = s0 * conv_weight[0 * conv_dim + ch]
                + s1 * conv_weight[1 * conv_dim + ch]
                + s2 * conv_weight[2 * conv_dim + ch]
                + cur * conv_weight[3 * conv_dim + ch];
    float val = fast_silu(c_val);

    int q_end = num_k_heads;
    int k_end = 2 * num_k_heads;

    if (h_blk < k_end) {
        // L2 norm over head_dim = 128 (4 warps)
        int lane = d & 31;
        int warp = d >> 5;
        float sq = warp_reduce_sum(val * val);
        __shared__ float smem[4];
        if (lane == 0) smem[warp] = sq;
        __syncthreads();
        float total_sq = (d < 4) ? smem[d] : 0.0f;
        if (warp == 0) {
            total_sq += __shfl_down_sync(0xffffffffu, total_sq, 2);
            total_sq += __shfl_down_sync(0xffffffffu, total_sq, 1);
            if (d == 0) smem[0] = rsqrtf(total_sq + eps_norm);
        }
        __syncthreads();
        float inv_norm = smem[0];
        if (h_blk < q_end) {
            float scale = rsqrtf((float)head_dim);
            q_out[h_blk * head_dim + d] = val * inv_norm * scale;
        } else {
            k_out[(h_blk - q_end) * head_dim + d] = val * inv_norm;
        }
    } else {
        v_out[(h_blk - k_end) * head_dim + d] = val;
    }
}

// Stage B: Recurrent FP32 State Update + Fused RMSNorm + sigmoid(z) output gate
// Grid: (num_v_heads=32,), Block: (128,) -> 4 warps, each warp processes 32 rows of j in [0..127]
// State S layout: [num_v_heads, head_v_dim, head_k_dim] FP32 (k_dim innermost -> coalesced float4!)
extern "C" __global__ void gdn_recurrent_norm_gate_kernel(
    const float* __restrict__ q_in,              // [num_k_heads, 128] FP32
    const float* __restrict__ k_in,              // [num_k_heads, 128] FP32
    const float* __restrict__ v_in,              // [num_v_heads, 128] FP32
    const float* __restrict__ beta_raw,          // [num_v_heads] FP32
    const float* __restrict__ alpha_raw,         // [num_v_heads] FP32
    const float* __restrict__ ssm_dt,            // [num_v_heads] FP32
    const float* __restrict__ ssm_a,             // [num_v_heads] FP32 (-exp(A_log))
    const unsigned short* __restrict__ z_gate,   // [num_v_heads, 128] BF16
    const float* __restrict__ ssm_norm,          // [128] FP32
    float* __restrict__ state_s,                 // [num_v_heads, 128, 128] FP32 (in-place)
    unsigned short* __restrict__ out_bf16,       // [num_v_heads, 128] BF16
    int num_k_heads,
    float eps_norm
) {
    int h = blockIdx.x;          // V-head 0..31
    int kh = h % num_k_heads;    // ggml_repeat_4d tiled mapping (h % 16)
    int tid = threadIdx.x;       // 0..127
    int lane = tid & 31;         // 0..31 -> handles 4 k-elements via float4
    int warp = tid >> 5;         // 0..3  -> handles 32 v-rows

    __shared__ float smem_q[128];
    __shared__ float smem_k[128];
    __shared__ float smem_v[128];
    __shared__ float smem_out[128];
    __shared__ float smem_red[4];

    smem_q[tid] = q_in[kh * 128 + tid];
    smem_k[tid] = k_in[kh * 128 + tid];
    smem_v[tid] = v_in[h * 128 + tid];
    __syncthreads();

    float beta_h = fast_sigmoid(beta_raw[h]);
    float g_val = fast_softplus(alpha_raw[h] + ssm_dt[h]) * ssm_a[h];
    float decay_h = expf(g_val);

    float4 q4 = reinterpret_cast<const float4*>(smem_q)[lane];
    float4 k4 = reinterpret_cast<const float4*>(smem_k)[lane];

    float* S_head = state_s + (long long)h * (128 * 128);

    int j_start = warp * 32;
    int j_end = j_start + 32;
    for (int j = j_start; j < j_end; ++j) {
        float4* s_row = reinterpret_cast<float4*>(S_head + j * 128);
        float4 s4 = s_row[lane];
        s4.x *= decay_h;
        s4.y *= decay_h;
        s4.z *= decay_h;
        s4.w *= decay_h;

        float vp = s4.x * k4.x + s4.y * k4.y + s4.z * k4.z + s4.w * k4.w;
        vp = warp_reduce_sum_all(vp);

        float delta = beta_h * (smem_v[j] - vp);
        s4.x += k4.x * delta;
        s4.y += k4.y * delta;
        s4.z += k4.z * delta;
        s4.w += k4.w * delta;
        s_row[lane] = s4;

        float o = s4.x * q4.x + s4.y * q4.y + s4.z * q4.z + s4.w * q4.w;
        o = warp_reduce_sum_all(o);
        if (lane == 0) {
            smem_out[j] = o;
        }
    }
    __syncthreads();

    // Fused RMSNorm + sigmoid(z) output gate (qwen4exp.cpp line 708)
    float o_val = smem_out[tid];
    float sq = warp_reduce_sum(o_val * o_val);
    if (lane == 0) smem_red[warp] = sq;
    __syncthreads();
    float tot_sq = (tid < 4) ? smem_red[tid] : 0.0f;
    if (warp == 0) {
        tot_sq += __shfl_down_sync(0xffffffffu, tot_sq, 2);
        tot_sq += __shfl_down_sync(0xffffffffu, tot_sq, 1);
        if (tid == 0) smem_red[0] = rsqrtf(tot_sq / 128.0f + eps_norm);
    }
    __syncthreads();
    float inv_rms = smem_red[0];
    float gated = o_val * inv_rms * ssm_norm[tid] * fast_sigmoid(bf16_to_f32(z_gate[h * 128 + tid]));
    out_bf16[h * 128 + tid] = f32_to_bf16(gated);
}

// ============================================================================
// 3. Qwen Sparse Attention (QSA) + Native INT8 KV Cache + MQA Indexer
// ============================================================================

// 3a. Q/K RMSNorm + Partial RoPE (rope_dim=64) + INT8 KV Cache Quantize & Store
// Grid: (n_head_q + n_head_kv,), Block: (256,)
extern "C" __global__ void qsa_prep_kv_int8_kernel(
    const unsigned short* __restrict__ q_in,     // [n_head_q, 256] BF16
    const unsigned short* __restrict__ k_in,     // [n_head_kv, 256] BF16
    const unsigned short* __restrict__ v_in,     // [n_head_kv, 256] BF16
    const float* __restrict__ q_norm_w,          // [256] FP32
    const float* __restrict__ k_norm_w,          // [256] FP32
    const float* __restrict__ cos_pos,           // [rope_dim/2] FP32 (32)
    const float* __restrict__ sin_pos,           // [rope_dim/2] FP32 (32)
    float* __restrict__ q_out,                   // [n_head_q, 256] FP32
    signed char* __restrict__ k_int8,            // [max_seq, n_head_kv, 256] INT8
    signed char* __restrict__ v_int8,            // [max_seq, n_head_kv, 256] INT8
    float* __restrict__ k_scale,                 // [max_seq, n_head_kv] FP32
    float* __restrict__ v_scale,                 // [max_seq, n_head_kv] FP32
    int n_head_q,
    int n_head_kv,
    int rope_dim,
    int pos,
    float eps
) {
    int blk = blockIdx.x;
    int d = threadIdx.x; // 0..255
    __shared__ float smem[8];
    __shared__ float smem_vec[256];

    if (blk < n_head_q) {
        float x = bf16_to_f32(q_in[blk * 256 + d]);
        float tot_sq = block_reduce_sum_256(x * x, smem);
        float inv_rms = rsqrtf(tot_sq / 256.0f + eps);
        smem_vec[d] = x * inv_rms * q_norm_w[d];
        __syncthreads();

        float out_v = smem_vec[d];
        int half_r = rope_dim >> 1;
        if (d < rope_dim) {
            if (d < half_r) {
                float c = cos_pos[d];
                float s = sin_pos[d];
                out_v = smem_vec[d] * c - smem_vec[d + half_r] * s;
            } else {
                int j = d - half_r;
                float c = cos_pos[j];
                float s = sin_pos[j];
                out_v = smem_vec[j] * s + smem_vec[d] * c;
            }
        }
        q_out[blk * 256 + d] = out_v;
    } else {
        int kh = blk - n_head_q;
        // K: RMSNorm -> Partial RoPE -> Symmetric INT8 Quantize & Store
        float xk = bf16_to_f32(k_in[kh * 256 + d]);
        float tot_sq = block_reduce_sum_256(xk * xk, smem);
        float inv_rms = rsqrtf(tot_sq / 256.0f + eps);
        smem_vec[d] = xk * inv_rms * k_norm_w[d];
        __syncthreads();

        float k_rot = smem_vec[d];
        int half_r = rope_dim >> 1;
        if (d < rope_dim) {
            if (d < half_r) {
                float c = cos_pos[d];
                float s = sin_pos[d];
                k_rot = smem_vec[d] * c - smem_vec[d + half_r] * s;
            } else {
                int j = d - half_r;
                float c = cos_pos[j];
                float s = sin_pos[j];
                k_rot = smem_vec[j] * s + smem_vec[d] * c;
            }
        }
        float k_amax = block_reduce_max_256(fabsf(k_rot), smem);
        float ks = fmaxf(k_amax / 127.0f, 1e-8f);
        long long kv_base = ((long long)pos * n_head_kv + kh) * 256;
        int kq = __float2int_rn(k_rot / ks);
        kq = max(-127, min(127, kq));
        k_int8[kv_base + d] = (signed char)kq;
        if (d == 0) k_scale[(long long)pos * n_head_kv + kh] = ks;

        // V: Symmetric INT8 Quantize & Store
        float xv = bf16_to_f32(v_in[kh * 256 + d]);
        float v_amax = block_reduce_max_256(fabsf(xv), smem);
        float vs = fmaxf(v_amax / 127.0f, 1e-8f);
        int vq = __float2int_rn(xv / vs);
        vq = max(-127, min(127, vq));
        v_int8[kv_base + d] = (signed char)vq;
        if (d == 0) v_scale[(long long)pos * n_head_kv + kh] = vs;
    }
}

// 3b. MQA Indexer Block Scoring (qwen4exp.cpp lines 868-871)
// score[b] = sum_{h=0..3} ReLU(dot(q_idx[h], k_pool[b])) * (1 / sqrt(128))
// Grid: ((n_blocks + 3) / 4,), Block: (128,) -> 4 warps, 1 warp per pool block!
extern "C" __global__ void qsa_mqa_indexer_score_kernel(
    const float* __restrict__ q_idx,             // [4, 128] FP32 (already RMSNorm + RoPE)
    const unsigned short* __restrict__ k_pool,   // [n_blocks, 128] BF16 (already pooled+RMSNorm+RoPE)
    float* __restrict__ scores_out,              // [n_blocks] FP32
    int n_blocks
) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int b = blockIdx.x * 4 + warp;
    if (b >= n_blocks) return;

    const unsigned short* kb = k_pool + (long long)b * 128;
    // Load 4 elements of k_pool[b] per lane
    int d0 = lane * 4;
    float k0 = bf16_to_f32(kb[d0 + 0]);
    float k1 = bf16_to_f32(kb[d0 + 1]);
    float k2 = bf16_to_f32(kb[d0 + 2]);
    float k3 = bf16_to_f32(kb[d0 + 3]);

    float total = 0.0f;
    const float inv_sqrt_d = 0.08838834764831845f; // 1 / sqrt(128)
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        const float* qh = q_idx + h * 128 + d0;
        float dot = qh[0] * k0 + qh[1] * k1 + qh[2] * k2 + qh[3] * k3;
        dot = warp_reduce_sum(dot);
        if (lane == 0) {
            total += fmaxf(dot, 0.0f);
        }
    }
    if (lane == 0) {
        scores_out[b] = total * inv_sqrt_d;
    }
}

// 3c. Split-KV Sparse INT8 GQA Flash-Decoding (Phase 1: per-split online softmax)
// Grid: (n_head_q=16, n_splits), Block: (256,) -> 1 thread per head_dim=256!
extern "C" __global__ void qsa_sparse_attn_split_kernel(
    const float* __restrict__ q_in,              // [n_head_q, 256] FP32
    const signed char* __restrict__ k_int8,      // [max_seq, n_head_kv, 256] INT8
    const signed char* __restrict__ v_int8,      // [max_seq, n_head_kv, 256] INT8
    const float* __restrict__ k_scale,           // [max_seq, n_head_kv] FP32
    const float* __restrict__ v_scale,           // [max_seq, n_head_kv] FP32
    const int* __restrict__ sel_tokens,          // [n_sel] INT32 (selected token indices)
    float* __restrict__ partial_out,             // [n_head_q, n_splits, 256] FP32
    float* __restrict__ partial_m,               // [n_head_q, n_splits] FP32
    float* __restrict__ partial_l,               // [n_head_q, n_splits] FP32
    int n_head_q,
    int n_head_kv,
    int n_sel,
    int n_splits,
    float kq_scale
) {
    int h = blockIdx.x;
    int sp = blockIdx.y;
    int d = threadIdx.x; // 0..255
    int kv_h = h / (n_head_q / n_head_kv);

    int chunk = (n_sel + n_splits - 1) / n_splits;
    int t_start = sp * chunk;
    int t_end = min(t_start + chunk, n_sel);

    float qd = q_in[h * 256 + d] * kq_scale;
    float m_i = -1e30f;
    float l_i = 0.0f;
    float acc = 0.0f;

    __shared__ float smem[8];

    for (int idx = t_start; idx < t_end; ++idx) {
        int tok = sel_tokens[idx];
        long long kv_slot = (long long)tok * n_head_kv + kv_h;
        long long kv_off = kv_slot * 256 + d;

        float kd = (float)k_int8[kv_off] * k_scale[kv_slot];
        float score = block_reduce_sum_256(qd * kd, smem);

        float m_new = fmaxf(m_i, score);
        float alpha = (l_i > 0.0f) ? expf(m_i - m_new) : 0.0f;
        float p = expf(score - m_new);
        float vd = (float)v_int8[kv_off] * v_scale[kv_slot];

        acc = acc * alpha + p * vd;
        l_i = l_i * alpha + p;
        m_i = m_new;
    }

    long long p_base = ((long long)h * n_splits + sp);
    partial_out[p_base * 256 + d] = acc;
    if (d == 0) {
        partial_m[p_base] = m_i;
        partial_l[p_base] = l_i;
    }
}

// 3d. Split-KV Combine + Fused Output sigmoid(gate) (qwen4exp.cpp lines 1073-1076)
// Grid: (n_head_q=16,), Block: (256,)
extern "C" __global__ void qsa_sparse_attn_combine_gate_kernel(
    const float* __restrict__ partial_out,       // [n_head_q, n_splits, 256] FP32
    const float* __restrict__ partial_m,         // [n_head_q, n_splits] FP32
    const float* __restrict__ partial_l,         // [n_head_q, n_splits] FP32
    const unsigned short* __restrict__ gate,     // [n_head_q, 256] BF16
    unsigned short* __restrict__ out_bf16,       // [n_head_q, 256] BF16
    int n_splits
) {
    int h = blockIdx.x;
    int d = threadIdx.x;

    float m_max = -1e30f;
    for (int sp = 0; sp < n_splits; ++sp) {
        float l = partial_l[h * n_splits + sp];
        if (l > 0.0f) {
            m_max = fmaxf(m_max, partial_m[h * n_splits + sp]);
        }
    }

    float l_sum = 0.0f;
    float acc = 0.0f;
    for (int sp = 0; sp < n_splits; ++sp) {
        long long idx = (long long)h * n_splits + sp;
        float l = partial_l[idx];
        if (l > 0.0f) {
            float w = expf(partial_m[idx] - m_max);
            l_sum += l * w;
            acc += partial_out[idx * 256 + d] * w;
        }
    }

    float val = (l_sum > 0.0f) ? (acc / l_sum) : 0.0f;
    float g = fast_sigmoid(bf16_to_f32(gate[h * 256 + d]));
    out_bf16[h * 256 + d] = f32_to_bf16(val * g);
}

// ============================================================================
// 4. Layer-2 PLE N-gram Engram Ops (qwen4exp.cpp lines 1426-1514)
// ============================================================================

// Stage 1: Per-stream grouped RMSNorm(key), RMSNorm(hidden), signed-sqrt sigmoid gate,
// gated = value * gate, and grouped RMSNorm(gated) -> normalized
// Grid: (hc,), Block: (256,)
extern "C" __global__ void ple_gate_norm_kernel(
    const unsigned short* __restrict__ hidden,     // [hc, n_embd] BF16
    const unsigned short* __restrict__ key,        // [hc, n_embd] BF16
    const unsigned short* __restrict__ value,      // [n_embd] BF16
    const unsigned short* __restrict__ norm_key,   // [hc, n_embd] BF16
    const unsigned short* __restrict__ norm_query, // [hc, n_embd] BF16
    const unsigned short* __restrict__ norm_conv,  // [hc, n_embd] BF16
    float* __restrict__ gated_out,                 // [hc, n_embd] FP32
    float* __restrict__ normed_out,                // [hc, n_embd] FP32
    int n_embd,
    float eps
) {
    int c = blockIdx.x;
    int tid = threadIdx.x;
    long long base = (long long)c * n_embd;
    __shared__ float smem[8];

    // 1. RMS of key[c] and hidden[c]
    float sq_k = 0.0f;
    float sq_q = 0.0f;
    for (int d = tid; d < n_embd; d += blockDim.x) {
        float vk = bf16_to_f32(key[base + d]);
        float vq = bf16_to_f32(hidden[base + d]);
        sq_k += vk * vk;
        sq_q += vq * vq;
    }
    float inv_rms_k = rsqrtf(block_reduce_sum_256(sq_k, smem) / (float)n_embd + eps);
    float inv_rms_q = rsqrtf(block_reduce_sum_256(sq_q, smem) / (float)n_embd + eps);

    // 2. Per-stream dot product s = sum_d (key_norm * query_norm) / sqrt(n_embd)
    float dot = 0.0f;
    for (int d = tid; d < n_embd; d += blockDim.x) {
        float kn = bf16_to_f32(key[base + d]) * inv_rms_k * bf16_to_f32(norm_key[base + d]);
        float qn = bf16_to_f32(hidden[base + d]) * inv_rms_q * bf16_to_f32(norm_query[base + d]);
        dot += kn * qn;
    }
    float s = block_reduce_sum_256(dot, smem) * rsqrtf((float)n_embd);

    // 3. Signed square root before sigmoid (qwen4exp.cpp lines 1450-1451)
    float sgn = (s > 0.0f) ? 1.0f : ((s < 0.0f) ? -1.0f : 0.0f);
    float mag = sqrtf(fmaxf(fabsf(s), 1e-6f));
    float gate = fast_sigmoid(sgn * mag);

    // 4. gated[c, d] = value[d] * gate, and accumulate sq for grouped_norm(gated, norm_conv)
    float sq_g = 0.0f;
    for (int d = tid; d < n_embd; d += blockDim.x) {
        float gv = bf16_to_f32(value[d]) * gate;
        gated_out[base + d] = gv;
        sq_g += gv * gv;
    }
    float inv_rms_g = rsqrtf(block_reduce_sum_256(sq_g, smem) / (float)n_embd + eps);

    for (int d = tid; d < n_embd; d += blockDim.x) {
        normed_out[base + d] = gated_out[base + d] * inv_rms_g * bf16_to_f32(norm_conv[base + d]);
    }
}

// Stage 2: Dilated causal depthwise conv1d update + SiLU + residual add to hidden
// conv_state: [hist, hc_dim] FP32 where hist = (kern - 1) * dil
// conv_weight: [kern, hc_dim] FP32
// out = hidden + gated + silu(conv_out)  (qwen4exp.cpp line 1513)
extern "C" __global__ void ple_dilated_conv_silu_add_kernel(
    unsigned short* __restrict__ hidden,         // [hc_dim] BF16 (updated in-place)
    const float* __restrict__ gated,             // [hc_dim] FP32
    const float* __restrict__ normed,            // [hc_dim] FP32
    float* __restrict__ conv_state,              // [hist, hc_dim] FP32 (updated in-place)
    const float* __restrict__ conv_weight,       // [kern, hc_dim] FP32
    int hc_dim,
    int kern,
    int dil
) {
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= hc_dim) return;
    int hist = (kern - 1) * dil;
    float cur = normed[ch];

    // Tap k reads (kern - 1 - k) * dil steps back:
    // padded[0..hist-1] = conv_state[0..hist-1], padded[hist] = cur
    float acc = 0.0f;
    for (int k = 0; k < kern; ++k) {
        int pos = hist - (kern - 1 - k) * dil;
        float x_tap = (pos == hist) ? cur : conv_state[(long long)pos * hc_dim + ch];
        acc += x_tap * conv_weight[(long long)k * hc_dim + ch];
    }

    // Shift rolling conv_state[0..hist-1] left by 1 and write cur at hist-1
    if (hist > 0) {
        for (int p = 0; p < hist - 1; ++p) {
            conv_state[(long long)p * hc_dim + ch] = conv_state[(long long)(p + 1) * hc_dim + ch];
        }
        conv_state[(long long)(hist - 1) * hc_dim + ch] = cur;
    }

    float out_v = bf16_to_f32(hidden[ch]) + gated[ch] + fast_silu(acc);
    hidden[ch] = f32_to_bf16(out_v);
}

// ============================================================================
// 5. Top-8 MoE Router Softmax + Top-K + Weighted SwiGLU Combine
// ============================================================================

// Grid: (B,), Block: (256,)  (supports n_experts up to 1024)
extern "C" __global__ void moe_router_topk_kernel(
    const float* __restrict__ logits,            // [B, n_experts] FP32
    int* __restrict__ topk_ids,                  // [B, top_k] INT32
    float* __restrict__ topk_weights,            // [B, top_k] FP32
    int n_experts,
    int top_k,
    int renorm,
    float weights_scale
) {
    int b = blockIdx.x;
    int tid = threadIdx.x;
    const float* row = logits + (long long)b * n_experts;

    __shared__ float smem_red[8];
    __shared__ float smem_probs[1024];

    // 1. Numerically stable softmax
    float local_max = -1e38f;
    for (int e = tid; e < n_experts; e += blockDim.x) {
        local_max = fmaxf(local_max, row[e]);
    }
    float max_v = block_reduce_max_256(local_max, smem_red);

    float local_sum = 0.0f;
    for (int e = tid; e < n_experts; e += blockDim.x) {
        float p = expf(row[e] - max_v);
        smem_probs[e] = p;
        local_sum += p;
    }
    float inv_sum = 1.0f / block_reduce_sum_256(local_sum, smem_red);
    for (int e = tid; e < n_experts; e += blockDim.x) {
        smem_probs[e] *= inv_sum;
    }
    __syncthreads();

    // 2. Exact sequential Top-K selection via block-wide max reduction (K=8 -> 8 iters)
    __shared__ int smem_best_idx[8];
    __shared__ float smem_best_val[8];
    float w_sum = 0.0f;

    for (int k = 0; k < top_k; ++k) {
        float b_val = -1.0f;
        int b_idx = -1;
        for (int e = tid; e < n_experts; e += blockDim.x) {
            float v = smem_probs[e];
            if (v > b_val) {
                b_val = v;
                b_idx = e;
            }
        }
        // Warp-level argmax
        int lane = tid & 31;
        int warp = tid >> 5;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, b_val, offset);
            int oi = __shfl_down_sync(0xffffffffu, b_idx, offset);
            if (ov > b_val || (ov == b_val && oi < b_idx)) {
                b_val = ov;
                b_idx = oi;
            }
        }
        if (lane == 0) {
            smem_best_val[warp] = b_val;
            smem_best_idx[warp] = b_idx;
        }
        __syncthreads();
        if (tid == 0) {
            float g_val = smem_best_val[0];
            int g_idx = smem_best_idx[0];
            for (int w = 1; w < 8; ++w) {
                if (smem_best_val[w] > g_val || (smem_best_val[w] == g_val && smem_best_idx[w] < g_idx)) {
                    g_val = smem_best_val[w];
                    g_idx = smem_best_idx[w];
                }
            }
            topk_ids[(long long)b * top_k + k] = g_idx;
            topk_weights[(long long)b * top_k + k] = g_val;
            w_sum += g_val;
            smem_probs[g_idx] = -2.0f; // mask out selected expert
        }
        __syncthreads();
    }

    // 3. Optional renorm + weights_scale
    if (tid == 0) {
        float scale = weights_scale * ((renorm && w_sum > 0.0f) ? (1.0f / w_sum) : 1.0f);
        for (int k = 0; k < top_k; ++k) {
            topk_weights[(long long)b * top_k + k] *= scale;
        }
    }
}

extern "C" __global__ void moe_swiglu_fuse_kernel(
    const unsigned short* __restrict__ gate,     // [total] BF16
    const unsigned short* __restrict__ up,       // [total] BF16
    unsigned short* __restrict__ out,            // [total] BF16
    int total
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    float g = bf16_to_f32(gate[idx]);
    float u = bf16_to_f32(up[idx]);
    out[idx] = f32_to_bf16(fast_silu(g) * u);
}

extern "C" __global__ void moe_weighted_reduce_kernel(
    const unsigned short* __restrict__ expert_outs, // [top_k, n_embd] BF16
    const float* __restrict__ topk_weights,         // [top_k] FP32
    const unsigned short* __restrict__ shared_out,  // [n_embd] BF16 (optional, nullptr if unused)
    const float* __restrict__ shared_gate,          // [1] FP32 (optional, raw logit before sigmoid)
    unsigned short* __restrict__ out,               // [n_embd] BF16
    int top_k,
    int n_embd,
    int has_shared
) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= n_embd) return;
    float acc = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        acc += topk_weights[k] * bf16_to_f32(expert_outs[(long long)k * n_embd + d]);
    }
    if (has_shared) {
        float sg = fast_sigmoid(shared_gate[0]);
        acc += sg * bf16_to_f32(shared_out[d]);
    }
    out[d] = f32_to_bf16(acc);
}
"""

_MOD_CACHE: Optional[CudaModule] = None


def _get_module() -> CudaModule:
    global _MOD_CACHE
    if _MOD_CACHE is None:
        _MOD_CACHE = compile_and_load(
            _QWEN4_OPS_CUDA_SRC,
            name="qwen4_ops_kernels",
            cache_dir=QWEN4_PTX_CACHE_DIR,
        )
    return _MOD_CACHE


# =============================================================================
# 1. Hyper-Connection Python Wrappers
# =============================================================================


def hc_rms_norm(
    res_hc: torch.Tensor,
    w_norm: torch.Tensor,
    eps: float = 1e-6,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Per-stream RMSNorm over `[hc, n_embd]` BF16 with `[hc, n_embd]` gamma."""
    hc, n_embd = res_hc.shape
    if out is None:
        out = torch.empty_like(res_hc)
    k = _get_module().get_kernel("hc_rms_norm_kernel")
    k.launch((hc,), (256,), (res_hc, w_norm, out, n_embd, float(eps)))
    return out


def hc_mix_pre(
    xn: torch.Tensor,
    gate: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fused `mixed[d] = (1/hc) * sum_c xn[c, d] * sigmoid(gate[c, d])`."""
    hc, n_embd = xn.shape
    if out is None:
        out = torch.empty((n_embd,), device=xn.device, dtype=xn.dtype)
    k = _get_module().get_kernel("hc_pre_gated_kernel")
    grid = ((n_embd + 255) // 256,)
    k.launch(grid, (256,), (xn, gate, out, hc, n_embd))
    return out


def hc_combine_post(
    res_hc: torch.Tensor,
    block_out: torch.Tensor,
    inject: torch.Tensor,
) -> torch.Tensor:
    """In-place fused `res_hc[c, d] += block_out[d] * (2.0 * sigmoid(inject[c]))`."""
    hc, n_embd = res_hc.shape
    inject_f32 = inject if inject.dtype == torch.float32 else inject.float()
    k = _get_module().get_kernel("hc_post_combine_kernel")
    total = hc * n_embd
    grid = ((total + 255) // 256,)
    k.launch(grid, (256,), (res_hc, block_out, inject_f32, hc, n_embd))
    return res_hc


# =============================================================================
# 2. Gated DeltaNet B=1 Decode Megakernel Wrapper
# =============================================================================


def gdn_decode_step(
    qkv_mixed: torch.Tensor,
    z_gate: torch.Tensor,
    beta_raw: torch.Tensor,
    alpha_raw: torch.Tensor,
    ssm_dt: torch.Tensor,
    ssm_a: torch.Tensor,
    conv_state: torch.Tensor,
    conv_weight: torch.Tensor,
    state_s: torch.Tensor,
    ssm_norm: torch.Tensor,
    eps_norm: float = 1e-6,
    num_k_heads: int = 16,
    num_v_heads: int = 32,
    head_dim: int = 128,
    q_buf: Optional[torch.Tensor] = None,
    k_buf: Optional[torch.Tensor] = None,
    v_buf: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fused Gated DeltaNet B=1 decode step (in-place updates `conv_state` & `state_s`).

    Shapes:
      - `qkv_mixed`:   BF16 `(2*num_k_heads*head_dim + num_v_heads*head_dim,)` (8192)
      - `z_gate`:      BF16 `(num_v_heads, head_dim)` (32, 128)
      - `beta_raw`, `alpha_raw`, `ssm_dt`, `ssm_a`: FP32 `(num_v_heads,)`
      - `conv_state`:  FP32 `(3, conv_dim)` (updated in-place)
      - `conv_weight`: FP32 `(4, conv_dim)`
      - `state_s`:     FP32 `(num_v_heads, head_dim, head_dim)` (updated in-place)
      - `ssm_norm`:    FP32 `(head_dim,)`
    Returns:
      - `out`: BF16 `(num_v_heads * head_dim,)` (4096)
    """
    dev = qkv_mixed.device
    if q_buf is None:
        q_buf = torch.empty((num_k_heads, head_dim), device=dev, dtype=torch.float32)
    if k_buf is None:
        k_buf = torch.empty((num_k_heads, head_dim), device=dev, dtype=torch.float32)
    if v_buf is None:
        v_buf = torch.empty((num_v_heads, head_dim), device=dev, dtype=torch.float32)
    if out is None:
        out = torch.empty((num_v_heads * head_dim,), device=dev, dtype=torch.bfloat16)

    mod = _get_module()
    k1 = mod.get_kernel("gdn_conv_silu_l2norm_kernel")
    k1.launch(
        (2 * num_k_heads + num_v_heads,),
        (head_dim,),
        (
            qkv_mixed,
            conv_state,
            conv_weight,
            q_buf,
            k_buf,
            v_buf,
            num_k_heads,
            num_v_heads,
            head_dim,
            float(eps_norm),
        ),
    )

    k2 = mod.get_kernel("gdn_recurrent_norm_gate_kernel")
    k2.launch(
        (num_v_heads,),
        (128,),
        (
            q_buf,
            k_buf,
            v_buf,
            beta_raw,
            alpha_raw,
            ssm_dt,
            ssm_a,
            z_gate,
            ssm_norm,
            state_s,
            out,
            num_k_heads,
            float(eps_norm),
        ),
    )
    return out


# =============================================================================
# 3. Qwen Sparse Attention (QSA) + Native INT8 KV Cache + MQA Indexer Wrappers
# =============================================================================


def qsa_mqa_indexer_select(
    q_idx: torch.Tensor,
    k_pool: torch.Tensor,
    seq_len: int,
    kpool: int = 16,
    indexer_top_k: int = 2048,
    scores_buf: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Run MQA Indexer over pooled blocks and return selected token indices `sel_tokens` (INT32).

    Matches `qwen4exp.cpp` lines 868-900:
      - Scores all `n_blocks = seq_len // kpool` full blocks using
        `score[b] = sum_{h=0..3} ReLU(dot(q_idx[h], k_pool[b])) / sqrt(128)`.
      - Picks top `min(n_blocks, indexer_top_k // kpool)` blocks, expands each block `b`
        to its `kpool` token indices `[b*kpool .. (b+1)*kpool - 1]`, and appends the
        incomplete tail tokens `[n_blocks*kpool .. seq_len - 1]`.
    """
    dev = q_idx.device
    n_blocks = seq_len // kpool
    tail_start = n_blocks * kpool
    n_top_blocks = min(n_blocks, indexer_top_k // kpool)

    if n_blocks == 0 or seq_len <= indexer_top_k:
        return torch.arange(seq_len, device=dev, dtype=torch.int32)

    if scores_buf is None or scores_buf.numel() < n_blocks:
        scores_buf = torch.empty((n_blocks,), device=dev, dtype=torch.float32)

    k_score = _get_module().get_kernel("qsa_mqa_indexer_score_kernel")
    k_score.launch(((n_blocks + 3) // 4,), (128,), (q_idx, k_pool, scores_buf, n_blocks))

    top_blocks = torch.topk(scores_buf[:n_blocks], k=n_top_blocks, sorted=False).indices.to(
        torch.int32
    )
    offsets = torch.arange(kpool, device=dev, dtype=torch.int32)
    sel_blocks = (top_blocks.unsqueeze(1) * kpool + offsets.unsqueeze(0)).reshape(-1)
    if tail_start < seq_len:
        tail = torch.arange(tail_start, seq_len, device=dev, dtype=torch.int32)
        return torch.cat([sel_blocks, tail], dim=0).contiguous()
    return sel_blocks.contiguous()


def qsa_decode_step(
    q_in: torch.Tensor,
    k_in: torch.Tensor,
    v_in: torch.Tensor,
    gate: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    cos_pos: torch.Tensor,
    sin_pos: torch.Tensor,
    k_int8: torch.Tensor,
    v_int8: torch.Tensor,
    k_scale: torch.Tensor,
    v_scale: torch.Tensor,
    pos: int,
    sel_tokens: torch.Tensor,
    rope_dim: int = 64,
    eps: float = 1e-6,
    kq_scale: Optional[float] = None,
    n_splits: int = 4,
    q_rot_buf: Optional[torch.Tensor] = None,
    partial_out: Optional[torch.Tensor] = None,
    partial_m: Optional[torch.Tensor] = None,
    partial_l: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fused QSA B=1 decode step:
    1. Q/K RMSNorm + partial RoPE (64 dims) + symmetric INT8 KV quantize & store at `pos`.
    2. Split-KV Sparse INT8 GQA Flash-Decoding over `sel_tokens` (O(1) at 16K-32K ctx!).
    3. Split-KV combine + fused `sigmoid(gate)` output gating.
    """
    dev = q_in.device
    n_head_q, head_dim = q_in.shape
    n_head_kv = k_in.shape[0]
    n_sel = int(sel_tokens.numel())
    if kq_scale is None:
        kq_scale = 1.0 / math.sqrt(float(head_dim))

    if q_rot_buf is None:
        q_rot_buf = torch.empty((n_head_q, head_dim), device=dev, dtype=torch.float32)
    if partial_out is None:
        partial_out = torch.empty((n_head_q, n_splits, head_dim), device=dev, dtype=torch.float32)
    if partial_m is None:
        partial_m = torch.empty((n_head_q, n_splits), device=dev, dtype=torch.float32)
    if partial_l is None:
        partial_l = torch.empty((n_head_q, n_splits), device=dev, dtype=torch.float32)
    if out is None:
        out = torch.empty((n_head_q, head_dim), device=dev, dtype=torch.bfloat16)

    mod = _get_module()
    k_prep = mod.get_kernel("qsa_prep_kv_int8_kernel")
    k_prep.launch(
        (n_head_q + n_head_kv,),
        (256,),
        (
            q_in,
            k_in,
            v_in,
            q_norm_w,
            k_norm_w,
            cos_pos,
            sin_pos,
            q_rot_buf,
            k_int8,
            v_int8,
            k_scale,
            v_scale,
            n_head_q,
            n_head_kv,
            rope_dim,
            pos,
            float(eps),
        ),
    )

    k_attn = mod.get_kernel("qsa_sparse_attn_split_kernel")
    k_attn.launch(
        (n_head_q, n_splits),
        (256,),
        (
            q_rot_buf,
            k_int8,
            v_int8,
            k_scale,
            v_scale,
            sel_tokens,
            partial_out,
            partial_m,
            partial_l,
            n_head_q,
            n_head_kv,
            n_sel,
            n_splits,
            float(kq_scale),
        ),
    )

    k_comb = mod.get_kernel("qsa_sparse_attn_combine_gate_kernel")
    k_comb.launch(
        (n_head_q,),
        (256,),
        (partial_out, partial_m, partial_l, gate, out, n_splits),
    )
    return out


# =============================================================================
# 4. Layer-2 PLE N-gram Engram Ops (Host Hash + GPU Fused Step)
# =============================================================================


def ple_ngram_hash_host(
    cur_token: int,
    prev_tokens: Sequence[int],
    n_gram: int,
    heads_per_ngram: int,
    eos_token_id: int,
    multipliers: Sequence[int],
    head_vocab_sizes: Sequence[int],
    head_offsets: Sequence[int],
) -> List[int]:
    """Exact host-side PLE n-gram hash matching `qwen4exp.cpp` lines 1335-1361.

    `prev_tokens` is oldest-first of length `>= n_gram - 1` (or shorter at seq start;
    missing entries are treated as EOS). An EOS in predecessors resets all earlier
    positions in the window, while `cur_token == eos` does NOT cut its own context.
    """
    mask64 = 0xFFFFFFFFFFFFFFFF
    ctx = [0] * n_gram
    ctx[0] = int(cur_token)
    cut = False
    n_prev = len(prev_tokens)
    for s in range(1, n_gram):
        if cut or s > n_prev:
            cut = True
            ctx[s] = int(eos_token_id)
        else:
            t = int(prev_tokens[n_prev - s])
            if t < 0 or t == eos_token_id:
                cut = True
                ctx[s] = int(eos_token_id)
            else:
                ctx[s] = t

    n_heads = (n_gram - 1) * heads_per_ngram
    out_rows = [0] * n_heads
    for n in range(2, n_gram + 1):
        mixed = ((ctx[0] & mask64) * (int(multipliers[0]) & mask64)) & mask64
        for j in range(1, n):
            term = ((ctx[j] & mask64) * (int(multipliers[j]) & mask64)) & mask64
            mixed ^= term
        base = (n - 2) * heads_per_ngram
        for g in range(heads_per_ngram):
            h_i = base + g
            out_rows[h_i] = int((mixed % int(head_vocab_sizes[h_i])) + int(head_offsets[h_i]))
    return out_rows


def ple_engram_step(
    hidden: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    norm_key: torch.Tensor,
    norm_query: torch.Tensor,
    norm_conv: torch.Tensor,
    conv_state: torch.Tensor,
    conv_weight: torch.Tensor,
    dil: int,
    eps: float = 1e-6,
    gated_buf: Optional[torch.Tensor] = None,
    normed_buf: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fused GPU Layer-2 PLE Engram step (in-place updates `hidden` and `conv_state`).

    Matches `qwen4exp.cpp` lines 1437-1514:
      - Grouped RMSNorm on `key` & `hidden` -> dot / sqrt(n_embd) -> signed-sqrt sigmoid gate
      - `gated = value * gate` -> grouped RMSNorm -> dilated causal depthwise conv1d + SiLU
      - `hidden += gated + silu(conv_out)`.
    """
    hc, n_embd = hidden.shape
    hc_dim = hc * n_embd
    kern = conv_weight.shape[0]
    dev = hidden.device

    if gated_buf is None:
        gated_buf = torch.empty((hc, n_embd), device=dev, dtype=torch.float32)
    if normed_buf is None:
        normed_buf = torch.empty((hc, n_embd), device=dev, dtype=torch.float32)

    mod = _get_module()
    k1 = mod.get_kernel("ple_gate_norm_kernel")
    k1.launch(
        (hc,),
        (256,),
        (
            hidden,
            key,
            value,
            norm_key,
            norm_query,
            norm_conv,
            gated_buf,
            normed_buf,
            n_embd,
            float(eps),
        ),
    )

    k2 = mod.get_kernel("ple_dilated_conv_silu_add_kernel")
    k2.launch(
        ((hc_dim + 255) // 256,),
        (256,),
        (hidden, gated_buf, normed_buf, conv_state, conv_weight, hc_dim, kern, dil),
    )
    return hidden


# =============================================================================
# 5. Top-8 MoE Router Softmax + Top-K + Weighted SwiGLU Combine Wrappers
# =============================================================================


def moe_router_topk(
    logits: torch.Tensor,
    top_k: int = 8,
    renorm: bool = True,
    weights_scale: float = 1.0,
    topk_ids: Optional[torch.Tensor] = None,
    topk_weights: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused MoE Router FP32 Softmax + Top-K + optional Renorm + Scale."""
    logits_f32 = logits if logits.dtype == torch.float32 else logits.float()
    if logits_f32.ndim == 1:
        logits_2d = logits_f32.unsqueeze(0)
        squeeze_out = True
    else:
        logits_2d = logits_f32
        squeeze_out = False

    B, n_experts = logits_2d.shape
    dev = logits_2d.device
    if topk_ids is None:
        topk_ids = torch.empty((B, top_k), device=dev, dtype=torch.int32)
    if topk_weights is None:
        topk_weights = torch.empty((B, top_k), device=dev, dtype=torch.float32)

    k = _get_module().get_kernel("moe_router_topk_kernel")
    k.launch(
        (B,),
        (256,),
        (
            logits_2d.contiguous(),
            topk_ids,
            topk_weights,
            n_experts,
            top_k,
            1 if renorm else 0,
            float(weights_scale),
        ),
    )
    if squeeze_out:
        return topk_ids.squeeze(0), topk_weights.squeeze(0)
    return topk_ids, topk_weights


def moe_swiglu_fuse(
    gate: torch.Tensor,
    up: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fused `silu(gate) * up` across active experts in BF16."""
    if out is None:
        out = torch.empty_like(gate)
    total = gate.numel()
    k = _get_module().get_kernel("moe_swiglu_fuse_kernel")
    k.launch(((total + 255) // 256,), (256,), (gate, up, out, total))
    return out


def moe_weighted_reduce(
    expert_outs: torch.Tensor,
    topk_weights: torch.Tensor,
    shared_out: Optional[torch.Tensor] = None,
    shared_gate: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fused `sum_k w[k] * expert_outs[k] (+ sigmoid(shared_gate) * shared_out)`."""
    top_k, n_embd = expert_outs.shape
    dev = expert_outs.device
    if out is None:
        out = torch.empty((n_embd,), device=dev, dtype=expert_outs.dtype)

    has_shared = 1 if (shared_out is not None and shared_gate is not None) else 0
    s_out = shared_out if has_shared else expert_outs
    s_gate = (
        (shared_gate if shared_gate.dtype == torch.float32 else shared_gate.float())
        if has_shared
        else topk_weights
    )
    k = _get_module().get_kernel("moe_weighted_reduce_kernel")
    k.launch(
        ((n_embd + 255) // 256,),
        (256,),
        (expert_outs, topk_weights, s_out, s_gate, out, top_k, n_embd, has_shared),
    )
    return out


__all__ = [
    "hc_rms_norm",
    "hc_mix_pre",
    "hc_combine_post",
    "gdn_decode_step",
    "qsa_mqa_indexer_select",
    "qsa_decode_step",
    "ple_ngram_hash_host",
    "ple_engram_step",
    "moe_router_topk",
    "moe_swiglu_fuse",
    "moe_weighted_reduce",
]
