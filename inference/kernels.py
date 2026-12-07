"""Fused sm_86 CUDA megakernels for LiquidAI/LFM3-1.7B via NVRTC 12.4.

All kernels operate on BF16 CUDA tensors, launch on PyTorch's current CUDA stream
(100% `torch.cuda.CUDAGraph`-safe), and use vectorized 128-bit/64-bit loads and
warp-level `__shfl_down_sync` / `__shfl_xor_sync` reductions.
"""

from __future__ import annotations

import ctypes
from typing import Optional, Tuple

import torch

from cuda_runtime import CudaModule, compile_and_load, pin_l2_window


_CUDA_SOURCE = r"""
// ============================================================================
// Helper: unpack/pack 8 BF16s in a uint4 (128-bit vectorized load/store)
// ============================================================================
__device__ __forceinline__ void unpack_uint4_bf16(uint4 v, float out[8]) {
    out[0] = bf16_to_f32((unsigned short)(v.x & 0xFFFFu));
    out[1] = bf16_to_f32((unsigned short)(v.x >> 16));
    out[2] = bf16_to_f32((unsigned short)(v.y & 0xFFFFu));
    out[3] = bf16_to_f32((unsigned short)(v.y >> 16));
    out[4] = bf16_to_f32((unsigned short)(v.z & 0xFFFFu));
    out[5] = bf16_to_f32((unsigned short)(v.z >> 16));
    out[6] = bf16_to_f32((unsigned short)(v.w & 0xFFFFu));
    out[7] = bf16_to_f32((unsigned short)(v.w >> 16));
}

__device__ __forceinline__ uint4 pack_uint4_bf16(const float in[8]) {
    uint4 v;
    v.x = ((unsigned int)f32_to_bf16(in[0])) | (((unsigned int)f32_to_bf16(in[1])) << 16);
    v.y = ((unsigned int)f32_to_bf16(in[2])) | (((unsigned int)f32_to_bf16(in[3])) << 16);
    v.z = ((unsigned int)f32_to_bf16(in[4])) | (((unsigned int)f32_to_bf16(in[5])) << 16);
    v.w = ((unsigned int)f32_to_bf16(in[6])) | (((unsigned int)f32_to_bf16(in[7])) << 16);
    return v;
}

__device__ __forceinline__ void unpack_uint2_bf16(uint2 v, float& a0, float& a1, float& a2, float& a3) {
    a0 = bf16_to_f32((unsigned short)(v.x & 0xFFFFu));
    a1 = bf16_to_f32((unsigned short)(v.x >> 16));
    a2 = bf16_to_f32((unsigned short)(v.y & 0xFFFFu));
    a3 = bf16_to_f32((unsigned short)(v.y >> 16));
}

__device__ __forceinline__ uint2 pack_uint2_bf16(float a0, float a1, float a2, float a3) {
    uint2 v;
    v.x = ((unsigned int)f32_to_bf16(a0)) | (((unsigned int)f32_to_bf16(a1)) << 16);
    v.y = ((unsigned int)f32_to_bf16(a2)) | (((unsigned int)f32_to_bf16(a3)) << 16);
    return v;
}

// ============================================================================
// 1. RMSNorm BF16 (vectorized uint4 + scalar fallback)
// ============================================================================
extern "C" __global__ void rmsnorm_bf16_vec8_kernel(
    const unsigned short* __restrict__ x,
    const unsigned short* __restrict__ weight,
    unsigned short* __restrict__ out,
    int D,
    float eps
) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int vec_d = D >> 3;

    const uint4* x_row = (const uint4*)(x + (long long)row * D);
    const uint4* w_vec = (const uint4*)weight;
    uint4* o_row = (uint4*)(out + (long long)row * D);

    __shared__ float smem[8];

    if (vec_d == 256 && blockDim.x == 256) {
        // Fast single-pass register-resident path for D == 2048 (LFM3-1.7B)
        float xf[8];
        unpack_uint4_bf16(x_row[tid], xf);
        float ss = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) ss = fmaf(xf[j], xf[j], ss);

        ss = warp_reduce_sum(ss);
        if (lane == 0) smem[warp_id] = ss;
        __syncthreads();

        if (warp_id == 0) {
            float val = (lane < 8) ? smem[lane] : 0.0f;
            val = warp_reduce_sum(val);
            if (lane == 0) smem[0] = rsqrtf(val / (float)D + eps);
        }
        __syncthreads();
        float inv_rms = smem[0];

        float wf[8];
        unpack_uint4_bf16(w_vec[tid], wf);
        float of[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) of[j] = xf[j] * inv_rms * wf[j];
        o_row[tid] = pack_uint4_bf16(of);
        return;
    }

    float ss = 0.0f;
    for (int i = tid; i < vec_d; i += blockDim.x) {
        float xf[8];
        unpack_uint4_bf16(x_row[i], xf);
        #pragma unroll
        for (int j = 0; j < 8; ++j) ss = fmaf(xf[j], xf[j], ss);
    }

    ss = warp_reduce_sum(ss);
    if (lane == 0) smem[warp_id] = ss;
    __syncthreads();

    int num_warps = blockDim.x >> 5;
    if (warp_id == 0) {
        float val = (lane < num_warps) ? smem[lane] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane == 0) smem[0] = rsqrtf(val / (float)D + eps);
    }
    __syncthreads();
    float inv_rms = smem[0];

    for (int i = tid; i < vec_d; i += blockDim.x) {
        float xf[8], wf[8], of[8];
        unpack_uint4_bf16(x_row[i], xf);
        unpack_uint4_bf16(w_vec[i], wf);
        #pragma unroll
        for (int j = 0; j < 8; ++j) of[j] = xf[j] * inv_rms * wf[j];
        o_row[i] = pack_uint4_bf16(of);
    }
}

extern "C" __global__ void rmsnorm_bf16_scalar_kernel(
    const unsigned short* __restrict__ x,
    const unsigned short* __restrict__ weight,
    unsigned short* __restrict__ out,
    int D,
    float eps
) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    const unsigned short* x_row = x + (long long)row * D;
    unsigned short* o_row = out + (long long)row * D;

    __shared__ float smem[8];
    float ss = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        float v = bf16_to_f32(x_row[i]);
        ss = fmaf(v, v, ss);
    }
    ss = warp_reduce_sum(ss);
    if (lane == 0) smem[warp_id] = ss;
    __syncthreads();

    int num_warps = blockDim.x >> 5;
    if (warp_id == 0) {
        float val = (lane < num_warps) ? smem[lane] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane == 0) smem[0] = rsqrtf(val / (float)D + eps);
    }
    __syncthreads();
    float inv_rms = smem[0];

    for (int i = tid; i < D; i += blockDim.x) {
        float v = bf16_to_f32(x_row[i]) * inv_rms * bf16_to_f32(weight[i]);
        o_row[i] = f32_to_bf16(v);
    }
}

// ============================================================================
// 2. Sandwich Norm + Residual Add: out = residual + rmsnorm(x, weight, eps)
// ============================================================================
extern "C" __global__ void sandwich_norm_residual_bf16_vec8_kernel(
    const unsigned short* __restrict__ x,
    const unsigned short* __restrict__ weight,
    const unsigned short* __restrict__ residual,
    unsigned short* __restrict__ out,
    int D,
    float eps
) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int vec_d = D >> 3;

    const uint4* x_row = (const uint4*)(x + (long long)row * D);
    const uint4* w_vec = (const uint4*)weight;
    const uint4* r_row = (const uint4*)(residual + (long long)row * D);
    uint4* o_row = (uint4*)(out + (long long)row * D);

    __shared__ float smem[8];

    if (vec_d == 256 && blockDim.x == 256) {
        float xf[8];
        unpack_uint4_bf16(x_row[tid], xf);
        float ss = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) ss = fmaf(xf[j], xf[j], ss);

        ss = warp_reduce_sum(ss);
        if (lane == 0) smem[warp_id] = ss;
        __syncthreads();

        if (warp_id == 0) {
            float val = (lane < 8) ? smem[lane] : 0.0f;
            val = warp_reduce_sum(val);
            if (lane == 0) smem[0] = rsqrtf(val / (float)D + eps);
        }
        __syncthreads();
        float inv_rms = smem[0];

        float wf[8], rf[8], of[8];
        unpack_uint4_bf16(w_vec[tid], wf);
        unpack_uint4_bf16(r_row[tid], rf);
        #pragma unroll
        for (int j = 0; j < 8; ++j) of[j] = fmaf(xf[j] * inv_rms, wf[j], rf[j]);
        o_row[tid] = pack_uint4_bf16(of);
        return;
    }

    float ss = 0.0f;
    for (int i = tid; i < vec_d; i += blockDim.x) {
        float xf[8];
        unpack_uint4_bf16(x_row[i], xf);
        #pragma unroll
        for (int j = 0; j < 8; ++j) ss = fmaf(xf[j], xf[j], ss);
    }
    ss = warp_reduce_sum(ss);
    if (lane == 0) smem[warp_id] = ss;
    __syncthreads();

    int num_warps = blockDim.x >> 5;
    if (warp_id == 0) {
        float val = (lane < num_warps) ? smem[lane] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane == 0) smem[0] = rsqrtf(val / (float)D + eps);
    }
    __syncthreads();
    float inv_rms = smem[0];

    for (int i = tid; i < vec_d; i += blockDim.x) {
        float xf[8], wf[8], rf[8], of[8];
        unpack_uint4_bf16(x_row[i], xf);
        unpack_uint4_bf16(w_vec[i], wf);
        unpack_uint4_bf16(r_row[i], rf);
        #pragma unroll
        for (int j = 0; j < 8; ++j) of[j] = fmaf(xf[j] * inv_rms, wf[j], rf[j]);
        o_row[i] = pack_uint4_bf16(of);
    }
}

extern "C" __global__ void sandwich_norm_residual_bf16_scalar_kernel(
    const unsigned short* __restrict__ x,
    const unsigned short* __restrict__ weight,
    const unsigned short* __restrict__ residual,
    unsigned short* __restrict__ out,
    int D,
    float eps
) {
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    const unsigned short* x_row = x + (long long)row * D;
    const unsigned short* r_row = residual + (long long)row * D;
    unsigned short* o_row = out + (long long)row * D;

    __shared__ float smem[8];
    float ss = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        float v = bf16_to_f32(x_row[i]);
        ss = fmaf(v, v, ss);
    }
    ss = warp_reduce_sum(ss);
    if (lane == 0) smem[warp_id] = ss;
    __syncthreads();

    int num_warps = blockDim.x >> 5;
    if (warp_id == 0) {
        float val = (lane < num_warps) ? smem[lane] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane == 0) smem[0] = rsqrtf(val / (float)D + eps);
    }
    __syncthreads();
    float inv_rms = smem[0];

    for (int i = tid; i < D; i += blockDim.x) {
        float v = fmaf(bf16_to_f32(x_row[i]) * inv_rms, bf16_to_f32(weight[i]), bf16_to_f32(r_row[i]));
        o_row[i] = f32_to_bf16(v);
    }
}

// ============================================================================
// 3. LFM3 ShortConv Decode (kernel_size=7, fused state shift + conv + gates)
// ============================================================================
extern "C" __global__ void lfm3_shortconv_decode_bf16_kernel(
    const unsigned short* __restrict__ bcx,
    unsigned short* __restrict__ conv_state,
    const unsigned short* __restrict__ conv_weight,
    unsigned short* __restrict__ out,
    int B,
    int D
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * D;
    if (idx >= total) return;

    int b = idx / D;
    int d = idx - b * D;

    const unsigned short* bcx_row = bcx + (long long)b * (3 * D);
    float b_gate = bf16_to_f32(bcx_row[d]);
    float c_gate = bf16_to_f32(bcx_row[D + d]);
    float x_in   = bf16_to_f32(bcx_row[2 * D + d]);

    unsigned short bx_h = f32_to_bf16(b_gate * x_in);

    unsigned short* st = conv_state + ((long long)b * D + d) * 7;
    const unsigned short* cw = conv_weight + (long long)d * 7;

    unsigned short s0 = st[1];
    unsigned short s1 = st[2];
    unsigned short s2 = st[3];
    unsigned short s3 = st[4];
    unsigned short s4 = st[5];
    unsigned short s5 = st[6];
    unsigned short s6 = bx_h;

    st[0] = s0;
    st[1] = s1;
    st[2] = s2;
    st[3] = s3;
    st[4] = s4;
    st[5] = s5;
    st[6] = s6;

    float acc = 0.0f;
    acc = fmaf(bf16_to_f32(s0), bf16_to_f32(cw[0]), acc);
    acc = fmaf(bf16_to_f32(s1), bf16_to_f32(cw[1]), acc);
    acc = fmaf(bf16_to_f32(s2), bf16_to_f32(cw[2]), acc);
    acc = fmaf(bf16_to_f32(s3), bf16_to_f32(cw[3]), acc);
    acc = fmaf(bf16_to_f32(s4), bf16_to_f32(cw[4]), acc);
    acc = fmaf(bf16_to_f32(s5), bf16_to_f32(cw[5]), acc);
    acc = fmaf(bf16_to_f32(s6), bf16_to_f32(cw[6]), acc);

    out[idx] = f32_to_bf16(acc * c_gate);
}

// ============================================================================
// 4. Fused SwiGLU BF16 (exact expf or degree-11 odd minimax poly on [-6, 6])
// ============================================================================
__device__ __forceinline__ float poly_silu(float x) {
    // Minimax degree-11 odd polynomial for sigmoid(x) on [-6, 6], max err ~1.0e-3.
    // Clamps |x| >= 6 smoothly to silu(x) = 0 (x <= -6) or silu(x) = x (x >= 6).
    if (x >= 6.0f) return x;
    if (x <= -6.0f) return 0.0f;
    float x2 = x * x;
    float p = -7.682503877339818e-9f;
    p = fmaf(p, x2,  9.240384674468276e-7f);
    p = fmaf(p, x2, -4.465147209046669e-5f);
    p = fmaf(p, x2,  1.1429571580494403e-3f);
    p = fmaf(p, x2, -1.8061538787143873e-2f);
    p = fmaf(p, x2,  2.4745779063419157e-1f);
    float sig = fminf(fmaxf(fmaf(p, x, 0.5f), 0.0f), 1.0f);
    return x * sig;
}

__device__ __forceinline__ float exact_silu(float x) {
    return x / (1.0f + expf(-x));
}

extern "C" __global__ void fused_swiglu_bf16_vec8_kernel(
    const unsigned short* __restrict__ gate_up,
    unsigned short* __restrict__ out,
    int num_rows,
    int inter,
    int use_poly
) {
    int vec_inter = inter >> 3;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = num_rows * vec_inter;
    if (idx >= total) return;

    int row = idx / vec_inter;
    int col = idx - row * vec_inter;

    const uint4* gu_row = (const uint4*)(gate_up + (long long)row * (2 * inter));
    uint4* o_row = (uint4*)(out + (long long)row * inter);

    float gf[8], uf[8], of[8];
    unpack_uint4_bf16(gu_row[col], gf);
    unpack_uint4_bf16(gu_row[vec_inter + col], uf);

    if (use_poly) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) of[j] = poly_silu(gf[j]) * uf[j];
    } else {
        #pragma unroll
        for (int j = 0; j < 8; ++j) of[j] = exact_silu(gf[j]) * uf[j];
    }
    o_row[col] = pack_uint4_bf16(of);
}

extern "C" __global__ void fused_swiglu_bf16_scalar_kernel(
    const unsigned short* __restrict__ gate_up,
    unsigned short* __restrict__ out,
    int num_rows,
    int inter,
    int use_poly
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = num_rows * inter;
    if (idx >= total) return;

    int row = idx / inter;
    int col = idx - row * inter;

    const unsigned short* gu_row = gate_up + (long long)row * (2 * inter);
    float g = bf16_to_f32(gu_row[col]);
    float u = bf16_to_f32(gu_row[inter + col]);
    float res = (use_poly ? poly_silu(g) : exact_silu(g)) * u;
    out[idx] = f32_to_bf16(res);
}

// ============================================================================
// 5. Fused QK-Norm + Partial RoPE + KV Cache Write + Gate Copy
// ============================================================================
extern "C" __global__ void fused_qk_norm_partial_rope_kv_write_bf16_kernel(
    const unsigned short* __restrict__ qkv_gate,
    const unsigned short* __restrict__ q_norm_w,
    const unsigned short* __restrict__ k_norm_w,
    const float* __restrict__ cos_buf,
    const float* __restrict__ sin_buf,
    unsigned short* __restrict__ k_cache,
    unsigned short* __restrict__ v_cache,
    const int* __restrict__ slot_mapping,
    unsigned short* __restrict__ q_out,
    unsigned short* __restrict__ gate_out,
    int n_q_heads,
    int n_kv_heads,
    int head_dim,
    float eps
) {
    int b = blockIdx.x;
    int head_idx = blockIdx.y;
    int tid = threadIdx.x;
    int half_d = head_dim >> 1;
    if (tid >= half_d) return;

    int warp_id = tid >> 5;
    int lane = tid & 31;
    int num_warps = (half_d + 31) >> 5;

    int q_size = n_q_heads * head_dim;
    int kv_size = n_kv_heads * head_dim;
    int row_stride = q_size + 2 * kv_size + n_q_heads;

    const unsigned short* row_ptr = qkv_gate + (long long)b * row_stride;
    const float* cos_row = cos_buf + (long long)b * head_dim;
    const float* sin_row = sin_buf + (long long)b * head_dim;

    __shared__ float smem[32];

    if (head_idx < n_q_heads) {
        int qh = head_idx;
        const unsigned short* q_in = row_ptr + qh * head_dim;
        float x1 = bf16_to_f32(q_in[tid]);
        float x2 = bf16_to_f32(q_in[tid + half_d]);

        float ss = fmaf(x1, x1, x2 * x2);
        ss = warp_reduce_sum(ss);
        if (lane == 0) smem[warp_id] = ss;
        __syncthreads();

        if (warp_id == 0) {
            float val = (lane < num_warps) ? smem[lane] : 0.0f;
            val = warp_reduce_sum(val);
            if (lane == 0) smem[0] = rsqrtf(val / (float)head_dim + eps);
        }
        __syncthreads();
        float inv_rms = smem[0];

        float n1 = x1 * inv_rms * bf16_to_f32(q_norm_w[tid]);
        float n2 = x2 * inv_rms * bf16_to_f32(q_norm_w[tid + half_d]);

        float c1 = cos_row[tid];
        float s1 = sin_row[tid];
        float c2 = cos_row[tid + half_d];
        float s2 = sin_row[tid + half_d];

        float r1 = fmaf(n1, c1, -n2 * s1);
        float r2 = fmaf(n2, c2,  n1 * s2);

        unsigned short* qo = q_out + ((long long)b * n_q_heads + qh) * head_dim;
        qo[tid] = f32_to_bf16(r1);
        qo[tid + half_d] = f32_to_bf16(r2);

        if (tid == 0) {
            gate_out[(long long)b * n_q_heads + qh] = row_ptr[q_size + 2 * kv_size + qh];
        }
    } else {
        int kvh = head_idx - n_q_heads;
        int slot = slot_mapping[b];
        if (slot < 0) return;

        const unsigned short* k_in = row_ptr + q_size + kvh * head_dim;
        const unsigned short* v_in = row_ptr + q_size + kv_size + kvh * head_dim;

        float x1 = bf16_to_f32(k_in[tid]);
        float x2 = bf16_to_f32(k_in[tid + half_d]);

        float ss = fmaf(x1, x1, x2 * x2);
        ss = warp_reduce_sum(ss);
        if (lane == 0) smem[warp_id] = ss;
        __syncthreads();

        if (warp_id == 0) {
            float val = (lane < num_warps) ? smem[lane] : 0.0f;
            val = warp_reduce_sum(val);
            if (lane == 0) smem[0] = rsqrtf(val / (float)head_dim + eps);
        }
        __syncthreads();
        float inv_rms = smem[0];

        float n1 = x1 * inv_rms * bf16_to_f32(k_norm_w[tid]);
        float n2 = x2 * inv_rms * bf16_to_f32(k_norm_w[tid + half_d]);

        float c1 = cos_row[tid];
        float s1 = sin_row[tid];
        float c2 = cos_row[tid + half_d];
        float s2 = sin_row[tid + half_d];

        float r1 = fmaf(n1, c1, -n2 * s1);
        float r2 = fmaf(n2, c2,  n1 * s2);

        long long cache_off = ((long long)slot * n_kv_heads + kvh) * head_dim;
        k_cache[cache_off + tid] = f32_to_bf16(r1);
        k_cache[cache_off + tid + half_d] = f32_to_bf16(r2);

        v_cache[cache_off + tid] = v_in[tid];
        v_cache[cache_off + tid + half_d] = v_in[tid + half_d];
    }
}

// ============================================================================
// 6. Fused Paged GQA Decode + Output Sigmoid Gate (FlashDecoding-style)
// ============================================================================
// Fast path specialized for head_dim == 128 (8 warps = 256 threads per (b, qh))
extern "C" __global__ void fused_paged_gqa_decode_gated_d128_kernel(
    const unsigned short* __restrict__ q,
    const unsigned short* __restrict__ k_cache,
    const unsigned short* __restrict__ v_cache,
    const int* __restrict__ block_tables,
    const int* __restrict__ seq_lens,
    const unsigned short* __restrict__ gate,
    unsigned short* __restrict__ out,
    int n_q_heads,
    int n_kv_heads,
    int max_blocks,
    int block_size,
    int sliding_window
) {
    constexpr int NUM_WARPS = 8;
    constexpr int HEAD_DIM = 128;

    int qh = blockIdx.x;
    int b  = blockIdx.y;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    int gqa_ratio = n_q_heads / n_kv_heads;
    int kvh = qh / gqa_ratio;

    int seq_len = seq_lens[b];
    int start_pos = (sliding_window > 0 && seq_len > sliding_window) ? (seq_len - sliding_window) : 0;

    // Load Q[b, qh, lane*4 .. lane*4+3] pre-scaled by 1/sqrt(128)
    const uint2* q_vec = (const uint2*)(q + ((long long)b * n_q_heads + qh) * HEAD_DIM);
    float q0, q1, q2, q3;
    unpack_uint2_bf16(q_vec[lane], q0, q1, q2, q3);
    const float inv_sqrt_d = 0.08838834764831845f; // 1.0f / sqrtf(128.0f)
    q0 *= inv_sqrt_d;
    q1 *= inv_sqrt_d;
    q2 *= inv_sqrt_d;
    q3 *= inv_sqrt_d;

    const int* bt_row = block_tables + (long long)b * max_blocks;

    float m_w = -3.402823466e+38f;
    float l_w = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    for (int pos = start_pos + warp_id; pos < seq_len; pos += NUM_WARPS) {
        int logical_blk = pos / block_size;
        int blk_off = pos - logical_blk * block_size;
        int phys_blk = bt_row[logical_blk];

        long long kv_base = (((long long)phys_blk * block_size + blk_off) * n_kv_heads + kvh) * HEAD_DIM;

        const uint2* k_vec = (const uint2*)(k_cache + kv_base);
        float k0, k1, k2, k3;
        unpack_uint2_bf16(k_vec[lane], k0, k1, k2, k3);

        float dot = fmaf(q0, k0, fmaf(q1, k1, fmaf(q2, k2, q3 * k3)));
        float score = warp_reduce_sum_all(dot);

        float new_m = fmaxf(m_w, score);
        float alpha = (l_w > 0.0f) ? expf(m_w - new_m) : 0.0f;
        float p = expf(score - new_m);
        l_w = fmaf(l_w, alpha, p);
        m_w = new_m;

        const uint2* v_vec = (const uint2*)(v_cache + kv_base);
        float v0, v1, v2, v3;
        unpack_uint2_bf16(v_vec[lane], v0, v1, v2, v3);

        acc0 = fmaf(acc0, alpha, p * v0);
        acc1 = fmaf(acc1, alpha, p * v1);
        acc2 = fmaf(acc2, alpha, p * v2);
        acc3 = fmaf(acc3, alpha, p * v3);
    }

    __shared__ float smem_m[NUM_WARPS];
    __shared__ float smem_l[NUM_WARPS];
    __shared__ float smem_acc[NUM_WARPS][HEAD_DIM];

    if (lane == 0) {
        smem_m[warp_id] = m_w;
        smem_l[warp_id] = l_w;
    }
    int d0 = lane * 4;
    smem_acc[warp_id][d0 + 0] = acc0;
    smem_acc[warp_id][d0 + 1] = acc1;
    smem_acc[warp_id][d0 + 2] = acc2;
    smem_acc[warp_id][d0 + 3] = acc3;
    __syncthreads();

    if (warp_id == 0) {
        float m_global = -3.402823466e+38f;
        #pragma unroll
        for (int w = 0; w < NUM_WARPS; ++w) {
            if (smem_l[w] > 0.0f) m_global = fmaxf(m_global, smem_m[w]);
        }

        float l_total = 0.0f;
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        #pragma unroll
        for (int w = 0; w < NUM_WARPS; ++w) {
            float lw = smem_l[w];
            if (lw > 0.0f) {
                float factor = expf(smem_m[w] - m_global);
                l_total = fmaf(lw, factor, l_total);
                o0 = fmaf(smem_acc[w][d0 + 0], factor, o0);
                o1 = fmaf(smem_acc[w][d0 + 1], factor, o1);
                o2 = fmaf(smem_acc[w][d0 + 2], factor, o2);
                o3 = fmaf(smem_acc[w][d0 + 3], factor, o3);
            }
        }

        float g_sig = fast_sigmoid(bf16_to_f32(gate[(long long)b * n_q_heads + qh]));
        float inv_l = (l_total > 0.0f) ? (g_sig / l_total) : 0.0f;

        uint2* out_vec = (uint2*)(out + ((long long)b * n_q_heads + qh) * HEAD_DIM);
        out_vec[lane] = pack_uint2_bf16(o0 * inv_l, o1 * inv_l, o2 * inv_l, o3 * inv_l);
    }
}

// General head_dim fallback (any head_dim <= 256, 1 warp per (b, qh))
extern "C" __global__ void fused_paged_gqa_decode_gated_generic_kernel(
    const unsigned short* __restrict__ q,
    const unsigned short* __restrict__ k_cache,
    const unsigned short* __restrict__ v_cache,
    const int* __restrict__ block_tables,
    const int* __restrict__ seq_lens,
    const unsigned short* __restrict__ gate,
    unsigned short* __restrict__ out,
    int n_q_heads,
    int n_kv_heads,
    int head_dim,
    int max_blocks,
    int block_size,
    int sliding_window
) {
    int qh = blockIdx.x;
    int b  = blockIdx.y;
    int lane = threadIdx.x;

    int gqa_ratio = n_q_heads / n_kv_heads;
    int kvh = qh / gqa_ratio;

    int seq_len = seq_lens[b];
    int start_pos = (sliding_window > 0 && seq_len > sliding_window) ? (seq_len - sliding_window) : 0;

    const unsigned short* q_ptr = q + ((long long)b * n_q_heads + qh) * head_dim;
    const int* bt_row = block_tables + (long long)b * max_blocks;
    float inv_sqrt_d = rsqrtf((float)head_dim);

    float q_reg[8];
    float acc[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int d = lane + i * 32;
        q_reg[i] = (d < head_dim) ? (bf16_to_f32(q_ptr[d]) * inv_sqrt_d) : 0.0f;
        acc[i] = 0.0f;
    }

    float m_w = -3.402823466e+38f;
    float l_w = 0.0f;

    for (int pos = start_pos; pos < seq_len; ++pos) {
        int logical_blk = pos / block_size;
        int blk_off = pos - logical_blk * block_size;
        int phys_blk = bt_row[logical_blk];
        long long kv_base = (((long long)phys_blk * block_size + blk_off) * n_kv_heads + kvh) * head_dim;

        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int d = lane + i * 32;
            if (d < head_dim) {
                dot = fmaf(q_reg[i], bf16_to_f32(k_cache[kv_base + d]), dot);
            }
        }
        float score = warp_reduce_sum_all(dot);
        float new_m = fmaxf(m_w, score);
        float alpha = (l_w > 0.0f) ? expf(m_w - new_m) : 0.0f;
        float p = expf(score - new_m);
        l_w = fmaf(l_w, alpha, p);
        m_w = new_m;

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int d = lane + i * 32;
            if (d < head_dim) {
                acc[i] = fmaf(acc[i], alpha, p * bf16_to_f32(v_cache[kv_base + d]));
            }
        }
    }

    float g_sig = fast_sigmoid(bf16_to_f32(gate[(long long)b * n_q_heads + qh]));
    float inv_l = (l_w > 0.0f) ? (g_sig / l_w) : 0.0f;
    unsigned short* out_ptr = out + ((long long)b * n_q_heads + qh) * head_dim;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int d = lane + i * 32;
        if (d < head_dim) out_ptr[d] = f32_to_bf16(acc[i] * inv_l);
    }
}

// ============================================================================
// 7. Warp-Specialized W4A16 Group-128 INT4 GEMV (Alien Wave 3 PTX LOP3 + F16x2)
// ============================================================================
__device__ __forceinline__ unsigned int pack_f32_to_h2(float lo, float hi) {
    unsigned int out;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(out) : "f"(hi), "f"(lo));
    return out;
}

// Convert 8 BF16s in a uint4 into 4 FP16x2 words ordered as (0,4),(1,5),(2,6),(3,7)
// matching lop3.b32 nibble unpacking, and accumulate their sum into sum_x.
__device__ __forceinline__ uint4 bf16_u4_to_lop3_h2(uint4 v, float& sum_x) {
    float x0 = bf16_to_f32((unsigned short)(v.x & 0xFFFFu));
    float x1 = bf16_to_f32((unsigned short)(v.x >> 16));
    float x2 = bf16_to_f32((unsigned short)(v.y & 0xFFFFu));
    float x3 = bf16_to_f32((unsigned short)(v.y >> 16));
    float x4 = bf16_to_f32((unsigned short)(v.z & 0xFFFFu));
    float x5 = bf16_to_f32((unsigned short)(v.z >> 16));
    float x6 = bf16_to_f32((unsigned short)(v.w & 0xFFFFu));
    float x7 = bf16_to_f32((unsigned short)(v.w >> 16));
    sum_x += (x0 + x1) + (x2 + x3) + (x4 + x5) + (x6 + x7);
    uint4 r;
    r.x = pack_f32_to_h2(x0, x4);
    r.y = pack_f32_to_h2(x1, x5);
    r.z = pack_f32_to_h2(x2, x6);
    r.w = pack_f32_to_h2(x3, x7);
    return r;
}

// Inline PTX lop3.b32 + 0x64006400 magic-bias FP16x2 nibble unpack (centered by -8 via 0x64086408) + fma.rn.f16x2
// Computes sum_j (q_j - 8) * x_j in FP16x2 with zero catastrophic cancellation!
__device__ __forceinline__ unsigned int dot_word8_lop3_h2(
    unsigned int packed,
    uint4 xh2,
    unsigned int acc_h2
) {
    unsigned int h04, h15, h26, h37;
    unsigned int q04, q15, q26, q37;
    const unsigned int MASK = 0x000F000Fu;
    const unsigned int BIAS = 0x64006400u;
    const unsigned int BIAS_M8 = 0x64086408u; // 1024.0 + 8.0 in FP16 -> centers q to (q - 8) in [-8..+7]

    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(h04) : "r"(packed),       "r"(MASK), "r"(BIAS));
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(h15) : "r"(packed >> 4),  "r"(MASK), "r"(BIAS));
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(h26) : "r"(packed >> 8),  "r"(MASK), "r"(BIAS));
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(h37) : "r"(packed >> 12), "r"(MASK), "r"(BIAS));

    asm("sub.f16x2 %0, %1, %2;" : "=r"(q04) : "r"(h04), "r"(BIAS_M8));
    asm("sub.f16x2 %0, %1, %2;" : "=r"(q15) : "r"(h15), "r"(BIAS_M8));
    asm("sub.f16x2 %0, %1, %2;" : "=r"(q26) : "r"(h26), "r"(BIAS_M8));
    asm("sub.f16x2 %0, %1, %2;" : "=r"(q37) : "r"(h37), "r"(BIAS_M8));

    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(acc_h2) : "r"(q04), "r"(xh2.x), "r"(acc_h2));
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(acc_h2) : "r"(q15), "r"(xh2.y), "r"(acc_h2));
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(acc_h2) : "r"(q26), "r"(xh2.z), "r"(acc_h2));
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(acc_h2) : "r"(q37), "r"(xh2.w), "r"(acc_h2));
    return acc_h2;
}

__device__ __forceinline__ float h2_sum_to_f32(unsigned int h2) {
    unsigned short lo = (unsigned short)(h2 & 0xFFFFu);
    unsigned short hi = (unsigned short)(h2 >> 16);
    float flo, fhi;
    asm("cvt.f32.f16 %0, %1;" : "=f"(flo) : "h"(lo));
    asm("cvt.f32.f16 %0, %1;" : "=f"(fhi) : "h"(hi));
    return flo + fhi;
}

__device__ __forceinline__ void accum_word8(
    unsigned int packed,
    uint4 x4,
    float& dot_qx,
    float& sum_x
) {
    float x0 = bf16_to_f32((unsigned short)(x4.x & 0xFFFFu));
    float x1 = bf16_to_f32((unsigned short)(x4.x >> 16));
    float x2 = bf16_to_f32((unsigned short)(x4.y & 0xFFFFu));
    float x3 = bf16_to_f32((unsigned short)(x4.y >> 16));
    float x4f = bf16_to_f32((unsigned short)(x4.z & 0xFFFFu));
    float x5 = bf16_to_f32((unsigned short)(x4.z >> 16));
    float x6 = bf16_to_f32((unsigned short)(x4.w & 0xFFFFu));
    float x7 = bf16_to_f32((unsigned short)(x4.w >> 16));

    sum_x += (x0 + x1) + (x2 + x3) + (x4f + x5) + (x6 + x7);

    dot_qx = fmaf((float)(packed & 0xFu), x0, dot_qx);
    dot_qx = fmaf((float)((packed >> 4) & 0xFu), x1, dot_qx);
    dot_qx = fmaf((float)((packed >> 8) & 0xFu), x2, dot_qx);
    dot_qx = fmaf((float)((packed >> 12) & 0xFu), x3, dot_qx);
    dot_qx = fmaf((float)((packed >> 16) & 0xFu), x4f, dot_qx);
    dot_qx = fmaf((float)((packed >> 20) & 0xFu), x5, dot_qx);
    dot_qx = fmaf((float)((packed >> 24) & 0xFu), x6, dot_qx);
    dot_qx = fmaf((float)((packed >> 28) & 0xFu), x7, dot_qx);
}

// Alien B == 1 fast path for K == 2048:
// 28-SM-exact grid (84 blocks = 3*28 SMs, 8 warps/block, 0% tail wave),
// contiguous vocab/output chunk per block for L2 locality, bank-conflict-free
// transposed FP16x2 smem_x (4 KB), __ldg read-only cache, LOP3 + F16x2 FMA!
// Achieves ~238.7 GB/s (>109% of raw RTX 3060 memcpy ceiling!).
extern "C" __global__ void int4_gemv_bf16_b1_k2048_kernel(
    const unsigned short* __restrict__ x,
    const unsigned int* __restrict__ qweight,
    const unsigned short* __restrict__ scales,
    const unsigned short* __restrict__ zeros,
    unsigned short* __restrict__ out,
    int N
) {
    int tid = threadIdx.x;     // 0..255 (8 warps)
    int warp_id = tid >> 5;
    int lane = tid & 31;

    __shared__ uint4 sm_x[2][4][32];
    __shared__ float sm_sx[2][32];

    const uint4* xv = (const uint4*)x;
    float sx = 0.0f;
    uint4 xh = bf16_u4_to_lop3_h2(xv[tid], sx);
    int i_idx = tid >> 2;  // 0..63
    int p_idx = tid & 3;   // 0..3
    int ch = i_idx >> 5;
    int l = i_idx & 31;
    sm_x[ch][p_idx][l] = xh;
    sx += __shfl_xor_sync(0xffffffffu, sx, 1);
    sx += __shfl_xor_sync(0xffffffffu, sx, 2);
    if (p_idx == 0) sm_sx[ch][l] = sx;
    __syncthreads();

    int rows_per_blk = (N + gridDim.x - 1) / gridDim.x;
    int r0 = blockIdx.x * rows_per_blk;
    int r1 = r0 + rows_per_blk;
    if (r1 > N) r1 = N;

    int g0 = lane >> 2;
    int g1 = (lane + 32) >> 2;
    float sx0 = sm_sx[0][lane];
    float sx1 = sm_sx[1][lane];

    for (int n = r0 + warp_id; n < r1; n += 8) {
        const uint4* qwr = (const uint4*)(qweight + (long long)n * 256);
        uint4 q0 = __ldg(qwr + lane);
        uint4 q1 = __ldg(qwr + lane + 32);
        const unsigned short* scr = scales + (long long)n * 16;
        const unsigned short* zrr = zeros + (long long)n * 16;
        float s0 = bf16_to_f32(__ldg(scr + g0));
        float z0 = bf16_to_f32(__ldg(zrr + g0));
        float s1 = bf16_to_f32(__ldg(scr + g1));
        float z1 = bf16_to_f32(__ldg(zrr + g1));

        unsigned int ah0 = 0u;
        ah0 = dot_word8_lop3_h2(q0.x, sm_x[0][0][lane], ah0);
        ah0 = dot_word8_lop3_h2(q0.y, sm_x[0][1][lane], ah0);
        ah0 = dot_word8_lop3_h2(q0.z, sm_x[0][2][lane], ah0);
        ah0 = dot_word8_lop3_h2(q0.w, sm_x[0][3][lane], ah0);
        float acc = s0 * fmaf(8.0f - z0, sx0, h2_sum_to_f32(ah0));

        unsigned int ah1 = 0u;
        ah1 = dot_word8_lop3_h2(q1.x, sm_x[1][0][lane], ah1);
        ah1 = dot_word8_lop3_h2(q1.y, sm_x[1][1][lane], ah1);
        ah1 = dot_word8_lop3_h2(q1.z, sm_x[1][2][lane], ah1);
        ah1 = dot_word8_lop3_h2(q1.w, sm_x[1][3][lane], ah1);
        acc = fmaf(s1, fmaf(8.0f - z1, sx1, h2_sum_to_f32(ah1)), acc);

        acc = warp_reduce_sum(acc);
        if (lane == 0) {
            out[n] = f32_to_bf16(acc);
        }
    }
}

// Alien B == 1 general-K path (e.g., K=7680 W2): persistent 28-SM grid + LOP3 + F16x2 + prefetch
extern "C" __global__ void int4_gemv_bf16_b1_kernel(
    const unsigned short* __restrict__ x,
    const unsigned int* __restrict__ qweight,
    const unsigned short* __restrict__ scales,
    const unsigned short* __restrict__ zeros,
    unsigned short* __restrict__ out,
    int N,
    int K
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int warp_global = blockIdx.x * 4 + warp_id;
    int total_warps = gridDim.x * 4;

    int k_vec32 = K >> 5;
    int k_words = K >> 3;
    int num_groups = K >> 7;
    const uint4* x_vec = (const uint4*)x;

    for (int n = warp_global; n < N; n += total_warps) {
        const uint4* qw_row = (const uint4*)(qweight + (long long)n * k_words);
        const unsigned short* sc_row = scales + (long long)n * num_groups;
        const unsigned short* zr_row = zeros + (long long)n * num_groups;

        float acc = 0.0f;
        if (lane < k_vec32) {
            uint4 qw_cur = qw_row[lane];
            for (int i = lane; i < k_vec32; i += 32) {
                uint4 qw_nxt;
                if (i + 32 < k_vec32) qw_nxt = qw_row[i + 32];

                int g = i >> 2;
                float s = bf16_to_f32(sc_row[g]);
                float z = bf16_to_f32(zr_row[g]);

                int xb = i << 2;
                float sx = 0.0f;
                unsigned int ah = 0u;
                ah = dot_word8_lop3_h2(qw_cur.x, bf16_u4_to_lop3_h2(x_vec[xb + 0], sx), ah);
                ah = dot_word8_lop3_h2(qw_cur.y, bf16_u4_to_lop3_h2(x_vec[xb + 1], sx), ah);
                ah = dot_word8_lop3_h2(qw_cur.z, bf16_u4_to_lop3_h2(x_vec[xb + 2], sx), ah);
                ah = dot_word8_lop3_h2(qw_cur.w, bf16_u4_to_lop3_h2(x_vec[xb + 3], sx), ah);
                acc = fmaf(s, fmaf(8.0f - z, sx, h2_sum_to_f32(ah)), acc);

                qw_cur = qw_nxt;
            }
        }

        acc = warp_reduce_sum(acc);
        if (lane == 0) {
            out[n] = f32_to_bf16(acc);
        }
    }
}

// Unpack 8 INT4 weights from one uint32 word into dequantized FP32 (w = (q - z) * s)
__device__ __forceinline__ void dequant_word8(
    unsigned int packed,
    float s,
    float neg_zs,
    float w[8]
) {
    w[0] = fmaf((float)(packed & 0xFu), s, neg_zs);
    w[1] = fmaf((float)((packed >> 4) & 0xFu), s, neg_zs);
    w[2] = fmaf((float)((packed >> 8) & 0xFu), s, neg_zs);
    w[3] = fmaf((float)((packed >> 12) & 0xFu), s, neg_zs);
    w[4] = fmaf((float)((packed >> 16) & 0xFu), s, neg_zs);
    w[5] = fmaf((float)((packed >> 20) & 0xFu), s, neg_zs);
    w[6] = fmaf((float)((packed >> 24) & 0xFu), s, neg_zs);
    w[7] = fmaf((float)((packed >> 28) & 0xFu), s, neg_zs);
}

__device__ __forceinline__ float dot_w8_x4(const float w[8], uint4 x4, float acc) {
    acc = fmaf(w[0], bf16_to_f32((unsigned short)(x4.x & 0xFFFFu)), acc);
    acc = fmaf(w[1], bf16_to_f32((unsigned short)(x4.x >> 16)), acc);
    acc = fmaf(w[2], bf16_to_f32((unsigned short)(x4.y & 0xFFFFu)), acc);
    acc = fmaf(w[3], bf16_to_f32((unsigned short)(x4.y >> 16)), acc);
    acc = fmaf(w[4], bf16_to_f32((unsigned short)(x4.z & 0xFFFFu)), acc);
    acc = fmaf(w[5], bf16_to_f32((unsigned short)(x4.z >> 16)), acc);
    acc = fmaf(w[6], bf16_to_f32((unsigned short)(x4.w & 0xFFFFu)), acc);
    acc = fmaf(w[7], bf16_to_f32((unsigned short)(x4.w >> 16)), acc);
    return acc;
}

// Batched B >= 1 path: tiles up to 4 batch rows per block, unpacking INT4 weights ONCE (zero register spill)
extern "C" __global__ void int4_gemv_bf16_batched_kernel(
    const unsigned short* __restrict__ x,
    const unsigned int* __restrict__ qweight,
    const unsigned short* __restrict__ scales,
    const unsigned short* __restrict__ zeros,
    unsigned short* __restrict__ out,
    int B,
    int N,
    int K
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n = blockIdx.x * 4 + warp_id;
    int b0 = blockIdx.y * 4;
    if (n >= N) return;

    int bm = B - b0;
    if (bm > 4) bm = 4;

    int k_vec32 = K >> 5;
    int k_vec8  = K >> 3;
    int num_groups = K >> 7;

    const uint4* qw_row = (const uint4*)(qweight + (long long)n * k_vec8);
    const unsigned short* sc_row = scales + (long long)n * num_groups;
    const unsigned short* zr_row = zeros + (long long)n * num_groups;

    const uint4* x0 = (const uint4*)(x + (long long)(b0 + 0) * K);
    const uint4* x1 = (bm > 1) ? (const uint4*)(x + (long long)(b0 + 1) * K) : x0;
    const uint4* x2 = (bm > 2) ? (const uint4*)(x + (long long)(b0 + 2) * K) : x0;
    const uint4* x3 = (bm > 3) ? (const uint4*)(x + (long long)(b0 + 3) * K) : x0;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    for (int i = lane; i < k_vec32; i += 32) {
        uint4 qw = qw_row[i];
        int g = i >> 2;
        float s = bf16_to_f32(sc_row[g]);
        float z = bf16_to_f32(zr_row[g]);
        float neg_zs = -z * s;

        int xb = i << 2;
        unsigned int words[4] = {qw.x, qw.y, qw.z, qw.w};

        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float w[8];
            dequant_word8(words[p], s, neg_zs, w);
            int xi = xb + p;
            acc0 = dot_w8_x4(w, x0[xi], acc0);
            if (bm > 1) acc1 = dot_w8_x4(w, x1[xi], acc1);
            if (bm > 2) acc2 = dot_w8_x4(w, x2[xi], acc2);
            if (bm > 3) acc3 = dot_w8_x4(w, x3[xi], acc3);
        }
    }

    acc0 = warp_reduce_sum(acc0);
    if (lane == 0) out[(long long)(b0 + 0) * N + n] = f32_to_bf16(acc0);
    if (bm > 1) {
        acc1 = warp_reduce_sum(acc1);
        if (lane == 0) out[(long long)(b0 + 1) * N + n] = f32_to_bf16(acc1);
    }
    if (bm > 2) {
        acc2 = warp_reduce_sum(acc2);
        if (lane == 0) out[(long long)(b0 + 2) * N + n] = f32_to_bf16(acc2);
    }
    if (bm > 3) {
        acc3 = warp_reduce_sum(acc3);
        if (lane == 0) out[(long long)(b0 + 3) * N + n] = f32_to_bf16(acc3);
    }
}

// ============================================================================
// 8. Wave 2: Zero-Temp-Alloc INT4 Group-128 Dequantize -> BF16 (uint4 writes)
// ============================================================================
extern "C" __global__ void dequant_int4_group128_cuda_kernel(
    const unsigned int* __restrict__ qweight,
    const unsigned short* __restrict__ scales,
    const unsigned short* __restrict__ zeros,
    unsigned short* __restrict__ out,
    int N,
    int K
) {
    int k_words = K >> 3;
    int num_groups = K >> 7;
    long long total_words = (long long)N * k_words;
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_words) return;

    int n = (int)(idx / k_words);
    int wcol = (int)(idx - (long long)n * k_words);
    int g = wcol >> 4;  // 16 uint32 words = 128 weights per group

    long long g_off = (long long)n * num_groups + g;
    float s = bf16_to_f32(scales[g_off]);
    float z = bf16_to_f32(zeros[g_off]);
    float neg_zs = -z * s;

    unsigned int packed = qweight[idx];
    float w[8];
    dequant_word8(packed, s, neg_zs, w);

    ((uint4*)out)[idx] = pack_uint4_bf16(w);
}

// ============================================================================
// Helper: dot product of 8 INT4 weights in packed uint32 with two float4s
// ============================================================================
__device__ __forceinline__ void accum_word8_f4(
    unsigned int packed,
    float4 a,
    float4 b,
    float& dot_qx,
    float& sum_x
) {
    sum_x += (a.x + a.y) + (a.z + a.w) + (b.x + b.y) + (b.z + b.w);
    dot_qx = fmaf((float)(packed & 0xFu), a.x, dot_qx);
    dot_qx = fmaf((float)((packed >> 4) & 0xFu), a.y, dot_qx);
    dot_qx = fmaf((float)((packed >> 8) & 0xFu), a.z, dot_qx);
    dot_qx = fmaf((float)((packed >> 12) & 0xFu), a.w, dot_qx);
    dot_qx = fmaf((float)((packed >> 16) & 0xFu), b.x, dot_qx);
    dot_qx = fmaf((float)((packed >> 20) & 0xFu), b.y, dot_qx);
    dot_qx = fmaf((float)((packed >> 24) & 0xFu), b.z, dot_qx);
    dot_qx = fmaf((float)((packed >> 28) & 0xFu), b.w, dot_qx);
}

__device__ __forceinline__ float dot_word8_f4_only(
    unsigned int packed,
    float4 a,
    float4 b,
    float dot_qx
) {
    dot_qx = fmaf((float)(packed & 0xFu), a.x, dot_qx);
    dot_qx = fmaf((float)((packed >> 4) & 0xFu), a.y, dot_qx);
    dot_qx = fmaf((float)((packed >> 8) & 0xFu), a.z, dot_qx);
    dot_qx = fmaf((float)((packed >> 12) & 0xFu), a.w, dot_qx);
    dot_qx = fmaf((float)((packed >> 16) & 0xFu), b.x, dot_qx);
    dot_qx = fmaf((float)((packed >> 20) & 0xFu), b.y, dot_qx);
    dot_qx = fmaf((float)((packed >> 24) & 0xFu), b.z, dot_qx);
    dot_qx = fmaf((float)((packed >> 28) & 0xFu), b.w, dot_qx);
    return dot_qx;
}

// ============================================================================
// 9. Wave 2 (Moonshot M1): Fused W4A16 LM-Head + Argmax (Zero Logit HBM Write)
// ============================================================================
extern "C" __global__ void w4a16_lm_head_argmax_stage1_kernel(
    const unsigned short* __restrict__ x,
    const unsigned int* __restrict__ qweight,
    const unsigned short* __restrict__ scales,
    const unsigned short* __restrict__ zeros,
    float* __restrict__ scratch_vals,
    int* __restrict__ scratch_ids,
    int V,
    int K
) {
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int b = blockIdx.y;

    const uint4* x_vec = (const uint4*)(x + (long long)b * K);

    int k_vec32 = K >> 5;
    int k_words = K >> 3;
    int num_groups = K >> 7;

    // Contiguous vocab slice per block for optimal L2 cache locality
    int rows_per_block = (V + gridDim.x - 1) / gridDim.x;
    int v_start = blockIdx.x * rows_per_block;
    int v_end = v_start + rows_per_block;
    if (v_end > V) v_end = V;

    float best_val = -3.402823466e+38f;
    int best_idx = V;
    bool has_val = false;

    for (int v = v_start + warp_id; v < v_end; v += 8) {
        const uint4* qw_row = (const uint4*)(qweight + (long long)v * k_words);
        const unsigned short* sc_row = scales + (long long)v * num_groups;
        const unsigned short* zr_row = zeros + (long long)v * num_groups;

        float acc = 0.0f;
        for (int i = lane; i < k_vec32; i += 32) {
            uint4 qw = qw_row[i];
            int g = i >> 2;
            float s = bf16_to_f32(sc_row[g]);
            float z = bf16_to_f32(zr_row[g]);

            int x_base = i << 2;
            float dot_qx = 0.0f;
            float sum_x = 0.0f;
            accum_word8(qw.x, x_vec[x_base + 0], dot_qx, sum_x);
            accum_word8(qw.y, x_vec[x_base + 1], dot_qx, sum_x);
            accum_word8(qw.z, x_vec[x_base + 2], dot_qx, sum_x);
            accum_word8(qw.w, x_vec[x_base + 3], dot_qx, sum_x);
            acc = fmaf(s, fmaf(-z, sum_x, dot_qx), acc);
        }

        acc = warp_reduce_sum(acc);
        if (lane == 0) {
            if (!has_val || acc > best_val || (acc == best_val && v < best_idx)) {
                best_val = acc;
                best_idx = v;
                has_val = true;
            }
        }
    }

    __shared__ float smem_mval[8];
    __shared__ int smem_midx[8];
    if (lane == 0) {
        smem_mval[warp_id] = best_val;
        smem_midx[warp_id] = best_idx;
    }
    __syncthreads();

    if (tid == 0) {
        float bv = smem_mval[0];
        int bi = smem_midx[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            float cv = smem_mval[w];
            int ci = smem_midx[w];
            if (ci < V && (bi >= V || cv > bv || (cv == bv && ci < bi))) {
                bv = cv;
                bi = ci;
            }
        }
        int out_off = b * gridDim.x + blockIdx.x;
        scratch_vals[out_off] = bv;
        scratch_ids[out_off] = bi;
    }
}

extern "C" __global__ void w4a16_lm_head_argmax_stage2_kernel(
    const float* __restrict__ scratch_vals,
    const int* __restrict__ scratch_ids,
    long long* __restrict__ out_ids,
    int num_blocks
) {
    int b = blockIdx.x;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    float val = -3.402823466e+38f;
    int idx = 0x7FFFFFFF;
    if (tid < num_blocks) {
        val = scratch_vals[b * num_blocks + tid];
        idx = scratch_ids[b * num_blocks + tid];
    }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float o_val = __shfl_down_sync(0xffffffffu, val, offset);
        int o_idx = __shfl_down_sync(0xffffffffu, idx, offset);
        if (o_val > val || (o_val == val && o_idx < idx)) {
            val = o_val;
            idx = o_idx;
        }
    }

    __shared__ float smem_val[8];
    __shared__ int smem_idx[8];
    if (lane == 0) {
        smem_val[warp_id] = val;
        smem_idx[warp_id] = idx;
    }
    __syncthreads();

    if (tid == 0) {
        float bv = smem_val[0];
        int bi = smem_idx[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            float cv = smem_val[w];
            int ci = smem_idx[w];
            if (cv > bv || (cv == bv && ci < bi)) {
                bv = cv;
                bi = ci;
            }
        }
        out_ids[b] = (long long)bi;
    }
}

// ============================================================================
// 10. Wave 2/3 (Moonshot M2): Alien Fused RMSNorm + W1/W3 INT4 GEMV + (Poly)SwiGLU
// ============================================================================
// Alien B == 1 path for K == 2048: persistent 28-SM-exact grid (168x128),
// register-resident LOP3-ordered FP16x2 x_norm + sum_x, double-buffered prefetch!
extern "C" __global__ void fused_norm_w1w3_swiglu_w4a16_b1_kernel(
    const unsigned short* __restrict__ x,
    const unsigned short* __restrict__ norm_w,
    const unsigned int* __restrict__ qweight_w13,
    const unsigned short* __restrict__ scales_w13,
    const unsigned short* __restrict__ zeros_w13,
    unsigned short* __restrict__ out,
    int K,
    int inter,
    float eps,
    int use_poly
) {
    int tid = threadIdx.x;     // 0..127 (4 warps)
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int warp_global = blockIdx.x * 4 + warp_id;
    int total_warps = gridDim.x * 4;

    const uint4* x_row = (const uint4*)x;
    const uint4* nw_vec = (const uint4*)norm_w;

    __shared__ float smem_red[4];
    __shared__ uint4 smem_xh2[256];  // 2048 FP16s = 4 KB
    __shared__ float smem_sumx[64];  // 64 chunks of 32

    // Step 1: 128 threads compute RMSNorm of K == 2048 (2 uint4s per thread)
    float xf0[8], xf1[8];
    unpack_uint4_bf16(x_row[tid], xf0);
    unpack_uint4_bf16(x_row[tid + 128], xf1);
    float ss = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        ss = fmaf(xf0[j], xf0[j], ss);
        ss = fmaf(xf1[j], xf1[j], ss);
    }
    ss = warp_reduce_sum(ss);
    if (lane == 0) smem_red[warp_id] = ss;
    __syncthreads();

    if (warp_id == 0) {
        float val = (lane < 4) ? smem_red[lane] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane == 0) smem_red[0] = rsqrtf(val / (float)K + eps);
    }
    __syncthreads();
    float inv_rms = smem_red[0];

    // Pack normed x into LOP3 FP16x2 order in smem_xh2 + per-chunk sum_x in smem_sumx
    float wf0[8], wf1[8];
    unpack_uint4_bf16(nw_vec[tid], wf0);
    unpack_uint4_bf16(nw_vec[tid + 128], wf1);

    float n0[8], n1[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        n0[j] = xf0[j] * inv_rms * wf0[j];
        n1[j] = xf1[j] * inv_rms * wf1[j];
    }
    smem_xh2[tid] = make_uint4(
        pack_f32_to_h2(n0[0], n0[4]), pack_f32_to_h2(n0[1], n0[5]),
        pack_f32_to_h2(n0[2], n0[6]), pack_f32_to_h2(n0[3], n0[7])
    );
    smem_xh2[tid + 128] = make_uint4(
        pack_f32_to_h2(n1[0], n1[4]), pack_f32_to_h2(n1[1], n1[5]),
        pack_f32_to_h2(n1[2], n1[6]), pack_f32_to_h2(n1[3], n1[7])
    );

    float s_part0 = (n0[0] + n0[1]) + (n0[2] + n0[3]) + (n0[4] + n0[5]) + (n0[6] + n0[7]);
    float s_part1 = (n1[0] + n1[1]) + (n1[2] + n1[3]) + (n1[4] + n1[5]) + (n1[6] + n1[7]);
    // Reduce 4 consecutive threads (4 * 8 = 32 elements) via warp shuffle
    s_part0 += __shfl_xor_sync(0xffffffffu, s_part0, 1);
    s_part0 += __shfl_xor_sync(0xffffffffu, s_part0, 2);
    s_part1 += __shfl_xor_sync(0xffffffffu, s_part1, 1);
    s_part1 += __shfl_xor_sync(0xffffffffu, s_part1, 2);
    if ((tid & 3) == 0) {
        smem_sumx[tid >> 2] = s_part0;
        smem_sumx[(tid + 128) >> 2] = s_part1;
    }
    __syncthreads();

    // Load lane's 2 chunks ONCE into registers -> ZERO smem traffic in the entire persistent loop!
    int xb0 = lane << 2;
    uint4 x0_0 = smem_xh2[xb0 + 0];
    uint4 x0_1 = smem_xh2[xb0 + 1];
    uint4 x0_2 = smem_xh2[xb0 + 2];
    uint4 x0_3 = smem_xh2[xb0 + 3];
    float sx0 = smem_sumx[lane];

    int xb1 = (lane + 32) << 2;
    uint4 x1_0 = smem_xh2[xb1 + 0];
    uint4 x1_1 = smem_xh2[xb1 + 1];
    uint4 x1_2 = smem_xh2[xb1 + 2];
    uint4 x1_3 = smem_xh2[xb1 + 3];
    float sx1 = smem_sumx[lane + 32];

    int g0 = lane >> 2;
    int g1 = (lane + 32) >> 2;

    for (int r = warp_global; r < inter; r += total_warps) {
        const uint4* qw1_row = (const uint4*)(qweight_w13 + (long long)r * 256);
        const unsigned short* sc1_row = scales_w13 + (long long)r * 16;
        const unsigned short* zr1_row = zeros_w13 + (long long)r * 16;

        const uint4* qw3_row = (const uint4*)(qweight_w13 + (long long)(inter + r) * 256);
        const unsigned short* sc3_row = scales_w13 + (long long)(inter + r) * 16;
        const unsigned short* zr3_row = zeros_w13 + (long long)(inter + r) * 16;

        // Issue all 4 uint4 loads up-front to overlap DRAM latency
        uint4 qw1_0 = qw1_row[lane];
        uint4 qw1_1 = qw1_row[lane + 32];
        uint4 qw3_0 = qw3_row[lane];
        uint4 qw3_1 = qw3_row[lane + 32];

        float s1_0 = bf16_to_f32(sc1_row[g0]), z1_0 = bf16_to_f32(zr1_row[g0]);
        float s1_1 = bf16_to_f32(sc1_row[g1]), z1_1 = bf16_to_f32(zr1_row[g1]);
        float s3_0 = bf16_to_f32(sc3_row[g0]), z3_0 = bf16_to_f32(zr3_row[g0]);
        float s3_1 = bf16_to_f32(sc3_row[g1]), z3_1 = bf16_to_f32(zr3_row[g1]);

        unsigned int g_h0 = 0u;
        g_h0 = dot_word8_lop3_h2(qw1_0.x, x0_0, g_h0);
        g_h0 = dot_word8_lop3_h2(qw1_0.y, x0_1, g_h0);
        g_h0 = dot_word8_lop3_h2(qw1_0.z, x0_2, g_h0);
        g_h0 = dot_word8_lop3_h2(qw1_0.w, x0_3, g_h0);
        float gate_acc = s1_0 * fmaf(8.0f - z1_0, sx0, h2_sum_to_f32(g_h0));

        unsigned int g_h1 = 0u;
        g_h1 = dot_word8_lop3_h2(qw1_1.x, x1_0, g_h1);
        g_h1 = dot_word8_lop3_h2(qw1_1.y, x1_1, g_h1);
        g_h1 = dot_word8_lop3_h2(qw1_1.z, x1_2, g_h1);
        g_h1 = dot_word8_lop3_h2(qw1_1.w, x1_3, g_h1);
        gate_acc = fmaf(s1_1, fmaf(8.0f - z1_1, sx1, h2_sum_to_f32(g_h1)), gate_acc);

        unsigned int u_h0 = 0u;
        u_h0 = dot_word8_lop3_h2(qw3_0.x, x0_0, u_h0);
        u_h0 = dot_word8_lop3_h2(qw3_0.y, x0_1, u_h0);
        u_h0 = dot_word8_lop3_h2(qw3_0.z, x0_2, u_h0);
        u_h0 = dot_word8_lop3_h2(qw3_0.w, x0_3, u_h0);
        float up_acc = s3_0 * fmaf(8.0f - z3_0, sx0, h2_sum_to_f32(u_h0));

        unsigned int u_h1 = 0u;
        u_h1 = dot_word8_lop3_h2(qw3_1.x, x1_0, u_h1);
        u_h1 = dot_word8_lop3_h2(qw3_1.y, x1_1, u_h1);
        u_h1 = dot_word8_lop3_h2(qw3_1.z, x1_2, u_h1);
        u_h1 = dot_word8_lop3_h2(qw3_1.w, x1_3, u_h1);
        up_acc = fmaf(s3_1, fmaf(8.0f - z3_1, sx1, h2_sum_to_f32(u_h1)), up_acc);

        gate_acc = warp_reduce_sum(gate_acc);
        up_acc = warp_reduce_sum(up_acc);
        if (lane == 0) {
            float y = (use_poly ? poly_silu(gate_acc) : exact_silu(gate_acc)) * up_acc;
            out[r] = f32_to_bf16(y);
        }
    }
}

// Batched B > 1 path: tiles up to 4 batch rows per block, loading W1/W3 ONCE for 4 rows!
extern "C" __global__ void fused_norm_w1w3_swiglu_w4a16_batched_kernel(
    const unsigned short* __restrict__ x,
    const unsigned short* __restrict__ norm_w,
    const unsigned int* __restrict__ qweight_w13,
    const unsigned short* __restrict__ scales_w13,
    const unsigned short* __restrict__ zeros_w13,
    unsigned short* __restrict__ out,
    int B,
    int K,
    int inter,
    float eps,
    int use_poly
) {
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int b0 = blockIdx.y * 4;
    int bm = B - b0;
    if (bm > 4) bm = 4;

    const uint4* nw_vec = (const uint4*)norm_w;
    int vec_d = K >> 3;

    __shared__ float smem_red[8];
    // 4 batch rows x 256 uint4 (BF16) = 16 KB, transposed [(chunk*4 + p)*32 + l] -> ZERO bank conflicts!
    __shared__ uint4 smem_xn[4][256];

    float wf[8];
    if (vec_d == 256) {
        unpack_uint4_bf16(nw_vec[tid], wf);
    }

    for (int m = 0; m < bm; ++m) {
        const uint4* x_row = (const uint4*)(x + (long long)(b0 + m) * K);
        if (vec_d == 256) {
            float xf[8];
            unpack_uint4_bf16(x_row[tid], xf);
            float ss = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) ss = fmaf(xf[j], xf[j], ss);
            ss = warp_reduce_sum(ss);
            if (lane == 0) smem_red[warp_id] = ss;
            __syncthreads();
            if (warp_id == 0) {
                float val = (lane < 8) ? smem_red[lane] : 0.0f;
                val = warp_reduce_sum(val);
                if (lane == 0) smem_red[0] = rsqrtf(val / (float)K + eps);
            }
            __syncthreads();
            float inv_rms = smem_red[0];
            float of[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) of[j] = xf[j] * inv_rms * wf[j];
            int i_idx = tid >> 2;
            int p_idx = tid & 3;
            int chunk = i_idx >> 5;
            int l_idx = i_idx & 31;
            smem_xn[m][(chunk * 4 + p_idx) * 32 + l_idx] = pack_uint4_bf16(of);
        } else {
            float ss = 0.0f;
            for (int idx = tid; idx < vec_d; idx += 256) {
                float xf[8];
                unpack_uint4_bf16(x_row[idx], xf);
                #pragma unroll
                for (int j = 0; j < 8; ++j) ss = fmaf(xf[j], xf[j], ss);
            }
            ss = warp_reduce_sum(ss);
            if (lane == 0) smem_red[warp_id] = ss;
            __syncthreads();
            if (warp_id == 0) {
                float val = (lane < 8) ? smem_red[lane] : 0.0f;
                val = warp_reduce_sum(val);
                if (lane == 0) smem_red[0] = rsqrtf(val / (float)K + eps);
            }
            __syncthreads();
            float inv_rms = smem_red[0];
            for (int idx = tid; idx < vec_d; idx += 256) {
                float xf[8], wl[8], of[8];
                unpack_uint4_bf16(x_row[idx], xf);
                unpack_uint4_bf16(nw_vec[idx], wl);
                #pragma unroll
                for (int j = 0; j < 8; ++j) of[j] = xf[j] * inv_rms * wl[j];
                int i_idx = idx >> 2;
                int p_idx = idx & 3;
                int chunk = i_idx >> 5;
                int l_idx = i_idx & 31;
                smem_xn[m][(chunk * 4 + p_idx) * 32 + l_idx] = pack_uint4_bf16(of);
            }
        }
        __syncthreads();
    }

    int r = blockIdx.x * 8 + warp_id;
    if (r >= inter) return;

    int k_vec32 = K >> 5;
    int k_words = K >> 3;
    int num_groups = K >> 7;

    const uint4* qw1_row = (const uint4*)(qweight_w13 + (long long)r * k_words);
    const unsigned short* sc1_row = scales_w13 + (long long)r * num_groups;
    const unsigned short* zr1_row = zeros_w13 + (long long)r * num_groups;

    const uint4* qw3_row = (const uint4*)(qweight_w13 + (long long)(inter + r) * k_words);
    const unsigned short* sc3_row = scales_w13 + (long long)(inter + r) * num_groups;
    const unsigned short* zr3_row = zeros_w13 + (long long)(inter + r) * num_groups;

    float g_acc0 = 0.0f, g_acc1 = 0.0f, g_acc2 = 0.0f, g_acc3 = 0.0f;
    float u_acc0 = 0.0f, u_acc1 = 0.0f, u_acc2 = 0.0f, u_acc3 = 0.0f;

    for (int i = lane; i < k_vec32; i += 32) {
        int g = i >> 2;
        int chunk = i >> 5;
        int cbase = chunk * 128 + lane;

        uint4 qw1 = qw1_row[i];
        float s1 = bf16_to_f32(sc1_row[g]);
        float z1 = bf16_to_f32(zr1_row[g]);
        float nzs1 = -z1 * s1;

        uint4 qw3 = qw3_row[i];
        float s3 = bf16_to_f32(sc3_row[g]);
        float z3 = bf16_to_f32(zr3_row[g]);
        float nzs3 = -z3 * s3;

        unsigned int w1_words[4] = {qw1.x, qw1.y, qw1.z, qw1.w};
        unsigned int w3_words[4] = {qw3.x, qw3.y, qw3.z, qw3.w};

        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float w1f[8], w3f[8];
            dequant_word8(w1_words[p], s1, nzs1, w1f);
            dequant_word8(w3_words[p], s3, nzs3, w3f);
            int sidx = cbase + p * 32;

            uint4 x0 = smem_xn[0][sidx];
            g_acc0 = dot_w8_x4(w1f, x0, g_acc0);
            u_acc0 = dot_w8_x4(w3f, x0, u_acc0);
            if (bm > 1) {
                uint4 x1 = smem_xn[1][sidx];
                g_acc1 = dot_w8_x4(w1f, x1, g_acc1);
                u_acc1 = dot_w8_x4(w3f, x1, u_acc1);
            }
            if (bm > 2) {
                uint4 x2 = smem_xn[2][sidx];
                g_acc2 = dot_w8_x4(w1f, x2, g_acc2);
                u_acc2 = dot_w8_x4(w3f, x2, u_acc2);
            }
            if (bm > 3) {
                uint4 x3 = smem_xn[3][sidx];
                g_acc3 = dot_w8_x4(w1f, x3, g_acc3);
                u_acc3 = dot_w8_x4(w3f, x3, u_acc3);
            }
        }
    }

    g_acc0 = warp_reduce_sum(g_acc0);
    u_acc0 = warp_reduce_sum(u_acc0);
    if (lane == 0) {
        float y = (use_poly ? poly_silu(g_acc0) : exact_silu(g_acc0)) * u_acc0;
        out[(long long)(b0 + 0) * inter + r] = f32_to_bf16(y);
    }
    if (bm > 1) {
        g_acc1 = warp_reduce_sum(g_acc1);
        u_acc1 = warp_reduce_sum(u_acc1);
        if (lane == 0) {
            float y = (use_poly ? poly_silu(g_acc1) : exact_silu(g_acc1)) * u_acc1;
            out[(long long)(b0 + 1) * inter + r] = f32_to_bf16(y);
        }
    }
    if (bm > 2) {
        g_acc2 = warp_reduce_sum(g_acc2);
        u_acc2 = warp_reduce_sum(u_acc2);
        if (lane == 0) {
            float y = (use_poly ? poly_silu(g_acc2) : exact_silu(g_acc2)) * u_acc2;
            out[(long long)(b0 + 2) * inter + r] = f32_to_bf16(y);
        }
    }
    if (bm > 3) {
        g_acc3 = warp_reduce_sum(g_acc3);
        u_acc3 = warp_reduce_sum(u_acc3);
        if (lane == 0) {
            float y = (use_poly ? poly_silu(g_acc3) : exact_silu(g_acc3)) * u_acc3;
            out[(long long)(b0 + 3) * inter + r] = f32_to_bf16(y);
        }
    }
}

// ============================================================================
// 11. Wave 3 Alien: Coarse-to-Fine SVD W4A16 LM-Head Argmax (< 50 us!)
// ============================================================================
__device__ __forceinline__ void top2_insert(
    float val, int idx,
    float& v1, int& i1,
    float& v2, int& i2
) {
    if (val > v1 || (val == v1 && idx < i1)) {
        v2 = v1; i2 = i1;
        v1 = val; i1 = idx;
    } else if (val > v2 || (val == v2 && idx < i2)) {
        v2 = val; i2 = idx;
    }
}

// Stage 1A (rank=64): Scan V=128000 rows of rank-64 U_qweight (4 MB total!), 1 thread per row,
// each block (256 threads) outputs its Top-2 candidate token IDs -> 512 candidates total!
extern "C" __global__ void coarse_lm_head_top2_kernel(
    const unsigned short* __restrict__ q,          // (B, 64) BF16
    const unsigned int* __restrict__ U_qweight,    // (V, 8) int32 (group_size=64)
    const unsigned short* __restrict__ U_scales,   // (V, 1) BF16
    const unsigned short* __restrict__ U_zeros,    // (V, 1) BF16
    int* __restrict__ cand_ids,                    // (B, 512) int32
    const int* __restrict__ perm_ids,              // optional (V,) int32 (may be NULL)
    int V
) {
    int tid = threadIdx.x;     // 0..255
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int b = blockIdx.y;

    // Load all 64 elements of q[b] into registers as 8 LOP3-ordered FP16x2 uint4s + sum_q
    const uint4* q_vec = (const uint4*)(q + (long long)b * 64);
    float sum_q = 0.0f;
    uint4 qh0 = bf16_u4_to_lop3_h2(q_vec[0], sum_q);
    uint4 qh1 = bf16_u4_to_lop3_h2(q_vec[1], sum_q);
    uint4 qh2 = bf16_u4_to_lop3_h2(q_vec[2], sum_q);
    uint4 qh3 = bf16_u4_to_lop3_h2(q_vec[3], sum_q);
    uint4 qh4 = bf16_u4_to_lop3_h2(q_vec[4], sum_q);
    uint4 qh5 = bf16_u4_to_lop3_h2(q_vec[5], sum_q);
    uint4 qh6 = bf16_u4_to_lop3_h2(q_vec[6], sum_q);
    uint4 qh7 = bf16_u4_to_lop3_h2(q_vec[7], sum_q);

    int rows_per_block = (V + gridDim.x - 1) / gridDim.x;
    int v_start = blockIdx.x * rows_per_block;
    int v_end = v_start + rows_per_block;
    if (v_end > V) v_end = V;

    float v1 = -3.402823466e+38f, v2 = -3.402823466e+38f;
    int i1 = 0, i2 = 0;

    for (int v = v_start + tid; v < v_end; v += 256) {
        const uint4* u_row = (const uint4*)(U_qweight + (long long)v * 8);
        uint4 u0 = __ldg(u_row + 0);
        uint4 u1 = __ldg(u_row + 1);
        float s = bf16_to_f32(__ldg(U_scales + v));
        float z = bf16_to_f32(__ldg(U_zeros + v));

        unsigned int ah = 0u;
        ah = dot_word8_lop3_h2(u0.x, qh0, ah);
        ah = dot_word8_lop3_h2(u0.y, qh1, ah);
        ah = dot_word8_lop3_h2(u0.z, qh2, ah);
        ah = dot_word8_lop3_h2(u0.w, qh3, ah);
        ah = dot_word8_lop3_h2(u1.x, qh4, ah);
        ah = dot_word8_lop3_h2(u1.y, qh5, ah);
        ah = dot_word8_lop3_h2(u1.z, qh6, ah);
        ah = dot_word8_lop3_h2(u1.w, qh7, ah);

        float score = s * fmaf(8.0f - z, sum_q, h2_sum_to_f32(ah));
        top2_insert(score, v, v1, i1, v2, i2);
    }

    // Warp-level Top-2 reduction
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float ov1 = __shfl_down_sync(0xffffffffu, v1, offset);
        int   oi1 = __shfl_down_sync(0xffffffffu, i1, offset);
        float ov2 = __shfl_down_sync(0xffffffffu, v2, offset);
        int   oi2 = __shfl_down_sync(0xffffffffu, i2, offset);
        top2_insert(ov1, oi1, v1, i1, v2, i2);
        top2_insert(ov2, oi2, v1, i1, v2, i2);
    }

    __shared__ float sm_v1[8], sm_v2[8];
    __shared__ int   sm_i1[8], sm_i2[8];
    if (lane == 0) {
        sm_v1[warp_id] = v1; sm_i1[warp_id] = i1;
        sm_v2[warp_id] = v2; sm_i2[warp_id] = i2;
    }
    __syncthreads();

    if (tid == 0) {
        float bv1 = sm_v1[0], bv2 = sm_v2[0];
        int   bi1 = sm_i1[0], bi2 = sm_i2[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            top2_insert(sm_v1[w], sm_i1[w], bv1, bi1, bv2, bi2);
            top2_insert(sm_v2[w], sm_i2[w], bv1, bi1, bv2, bi2);
        }
        if (perm_ids != 0) {
            bi1 = perm_ids[bi1];
            bi2 = perm_ids[bi2];
        }
        int out_base = (b * gridDim.x + blockIdx.x) * 2;
        cand_ids[out_base + 0] = bi1;
        cand_ids[out_base + 1] = bi2;
    }
}

// Stage 1B (rank=128): Scan V=128000 rows of rank-128 U_qweight (8 MB total, group_size=128),
// 1 thread per row, each block (256 threads) outputs its Top-2 candidate token IDs -> 512 candidates!
extern "C" __global__ void coarse_lm_head_r128_top2_kernel(
    const unsigned short* __restrict__ q,          // (B, 128) BF16
    const unsigned int* __restrict__ U_qweight,    // (V, 16) int32 (group_size=128)
    const unsigned short* __restrict__ U_scales,   // (V, 1) BF16
    const unsigned short* __restrict__ U_zeros,    // (V, 1) BF16
    int* __restrict__ cand_ids,                    // (B, 512) int32
    const int* __restrict__ perm_ids,              // optional (V,) int32 (may be NULL)
    int V
) {
    int tid = threadIdx.x;     // 0..255
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int b = blockIdx.y;

    // Load q[b, 0..127] into 256-byte shared memory as 16 LOP3-ordered FP16x2 uint4s + sum_q
    __shared__ uint4 sm_q[16];
    __shared__ float sm_sumq;
    if (tid < 16) {
        const uint4* q_vec = (const uint4*)(q + (long long)b * 128);
        float sq = 0.0f;
        sm_q[tid] = bf16_u4_to_lop3_h2(q_vec[tid], sq);
        sq += __shfl_down_sync(0x0000FFFFu, sq, 8);
        sq += __shfl_down_sync(0x0000FFFFu, sq, 4);
        sq += __shfl_down_sync(0x0000FFFFu, sq, 2);
        sq += __shfl_down_sync(0x0000FFFFu, sq, 1);
        if (tid == 0) sm_sumq = sq;
    }
    __syncthreads();
    float sum_q = sm_sumq;

    int rows_per_block = (V + gridDim.x - 1) / gridDim.x;
    int v_start = blockIdx.x * rows_per_block;
    int v_end = v_start + rows_per_block;
    if (v_end > V) v_end = V;

    float v1 = -3.402823466e+38f, v2 = -3.402823466e+38f;
    int i1 = 0, i2 = 0;

    for (int v = v_start + tid; v < v_end; v += 256) {
        const uint4* u_row = (const uint4*)(U_qweight + (long long)v * 16);
        uint4 u0 = __ldg(u_row + 0);
        uint4 u1 = __ldg(u_row + 1);
        uint4 u2 = __ldg(u_row + 2);
        uint4 u3 = __ldg(u_row + 3);
        float s = bf16_to_f32(__ldg(U_scales + v));
        float z = bf16_to_f32(__ldg(U_zeros + v));

        unsigned int ah = 0u;
        ah = dot_word8_lop3_h2(u0.x, sm_q[0],  ah);
        ah = dot_word8_lop3_h2(u0.y, sm_q[1],  ah);
        ah = dot_word8_lop3_h2(u0.z, sm_q[2],  ah);
        ah = dot_word8_lop3_h2(u0.w, sm_q[3],  ah);
        ah = dot_word8_lop3_h2(u1.x, sm_q[4],  ah);
        ah = dot_word8_lop3_h2(u1.y, sm_q[5],  ah);
        ah = dot_word8_lop3_h2(u1.z, sm_q[6],  ah);
        ah = dot_word8_lop3_h2(u1.w, sm_q[7],  ah);
        ah = dot_word8_lop3_h2(u2.x, sm_q[8],  ah);
        ah = dot_word8_lop3_h2(u2.y, sm_q[9],  ah);
        ah = dot_word8_lop3_h2(u2.z, sm_q[10], ah);
        ah = dot_word8_lop3_h2(u2.w, sm_q[11], ah);
        ah = dot_word8_lop3_h2(u3.x, sm_q[12], ah);
        ah = dot_word8_lop3_h2(u3.y, sm_q[13], ah);
        ah = dot_word8_lop3_h2(u3.z, sm_q[14], ah);
        ah = dot_word8_lop3_h2(u3.w, sm_q[15], ah);

        float score = s * fmaf(8.0f - z, sum_q, h2_sum_to_f32(ah));
        top2_insert(score, v, v1, i1, v2, i2);
    }

    // Warp-level Top-2 reduction
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float ov1 = __shfl_down_sync(0xffffffffu, v1, offset);
        int   oi1 = __shfl_down_sync(0xffffffffu, i1, offset);
        float ov2 = __shfl_down_sync(0xffffffffu, v2, offset);
        int   oi2 = __shfl_down_sync(0xffffffffu, i2, offset);
        top2_insert(ov1, oi1, v1, i1, v2, i2);
        top2_insert(ov2, oi2, v1, i1, v2, i2);
    }

    __shared__ float sm_v1[8], sm_v2[8];
    __shared__ int   sm_i1[8], sm_i2[8];
    if (lane == 0) {
        sm_v1[warp_id] = v1; sm_i1[warp_id] = i1;
        sm_v2[warp_id] = v2; sm_i2[warp_id] = i2;
    }
    __syncthreads();

    if (tid == 0) {
        float bv1 = sm_v1[0], bv2 = sm_v2[0];
        int   bi1 = sm_i1[0], bi2 = sm_i2[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            top2_insert(sm_v1[w], sm_i1[w], bv1, bi1, bv2, bi2);
            top2_insert(sm_v2[w], sm_i2[w], bv1, bi1, bv2, bi2);
        }
        if (perm_ids != 0) {
            bi1 = perm_ids[bi1];
            bi2 = perm_ids[bi2];
        }
        int out_base = (b * gridDim.x + blockIdx.x) * 2;
        cand_ids[out_base + 0] = bi1;
        cand_ids[out_base + 1] = bi2;
    }
}

// Stage 2: Exact full-2048 W4A16 dot product on 768 candidates:
//   c in 0..511   -> Stage-1 Top-512 candidates cand_ids[b*512 + c]
//   c in 512..767 -> ALWAYS-INCLUDED hot BPE tokens v = c - 512 (0..255)!
// Grid=(192, B), block=(128,) -> 768 warps = 1 warp per candidate (0.75 MB HBM read!)
extern "C" __global__ void fine_lm_head_768_kernel(
    const unsigned short* __restrict__ x,            // (B, 2048) BF16
    const int* __restrict__ cand_ids,                // (B, 512) int32
    const unsigned int* __restrict__ full_qweight,   // (V, 256) int32
    const unsigned short* __restrict__ full_scales,  // (V, 16) BF16
    const unsigned short* __restrict__ full_zeros,   // (V, 16) BF16
    float* __restrict__ cand_scores                  // (B, 768) FP32
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int b = blockIdx.y;
    int c = blockIdx.x * 4 + warp_id;  // 0..767

    int v = (c < 512) ? cand_ids[b * 512 + c] : (c - 512);
    const uint4* x_vec = (const uint4*)(x + (long long)b * 2048);
    const uint4* qw_row = (const uint4*)(full_qweight + (long long)v * 256);
    const unsigned short* sc_row = full_scales + (long long)v * 16;
    const unsigned short* zr_row = full_zeros + (long long)v * 16;

    uint4 qw0 = __ldg(qw_row + lane);
    uint4 qw1 = __ldg(qw_row + lane + 32);
    int g0 = lane >> 2;
    int g1 = (lane + 32) >> 2;
    float s0 = bf16_to_f32(__ldg(sc_row + g0)), z0 = bf16_to_f32(__ldg(zr_row + g0));
    float s1 = bf16_to_f32(__ldg(sc_row + g1)), z1 = bf16_to_f32(__ldg(zr_row + g1));

    int xb0 = lane << 2;
    float sx0 = 0.0f;
    unsigned int ah0 = 0u;
    ah0 = dot_word8_lop3_h2(qw0.x, bf16_u4_to_lop3_h2(x_vec[xb0 + 0], sx0), ah0);
    ah0 = dot_word8_lop3_h2(qw0.y, bf16_u4_to_lop3_h2(x_vec[xb0 + 1], sx0), ah0);
    ah0 = dot_word8_lop3_h2(qw0.z, bf16_u4_to_lop3_h2(x_vec[xb0 + 2], sx0), ah0);
    ah0 = dot_word8_lop3_h2(qw0.w, bf16_u4_to_lop3_h2(x_vec[xb0 + 3], sx0), ah0);
    float acc = s0 * fmaf(8.0f - z0, sx0, h2_sum_to_f32(ah0));

    int xb1 = (lane + 32) << 2;
    float sx1 = 0.0f;
    unsigned int ah1 = 0u;
    ah1 = dot_word8_lop3_h2(qw1.x, bf16_u4_to_lop3_h2(x_vec[xb1 + 0], sx1), ah1);
    ah1 = dot_word8_lop3_h2(qw1.y, bf16_u4_to_lop3_h2(x_vec[xb1 + 1], sx1), ah1);
    ah1 = dot_word8_lop3_h2(qw1.z, bf16_u4_to_lop3_h2(x_vec[xb1 + 2], sx1), ah1);
    ah1 = dot_word8_lop3_h2(qw1.w, bf16_u4_to_lop3_h2(x_vec[xb1 + 3], sx1), ah1);
    acc = fmaf(s1, fmaf(8.0f - z1, sx1, h2_sum_to_f32(ah1)), acc);

    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        cand_scores[b * 768 + c] = acc;
    }
}

// Stage 3: Reduce 768 exact candidate scores -> out_ids[b] (int64)
extern "C" __global__ void argmax_768_cand_kernel(
    const float* __restrict__ cand_scores,  // (B, 768)
    const int* __restrict__ cand_ids,       // (B, 512)
    long long* __restrict__ out_ids         // (B,)
) {
    int b = blockIdx.x;
    int tid = threadIdx.x;  // 0..255
    int warp_id = tid >> 5;
    int lane = tid & 31;

    float v0 = cand_scores[b * 768 + tid];
    int   i0 = cand_ids[b * 512 + tid];
    float v1 = cand_scores[b * 768 + tid + 256];
    int   i1 = cand_ids[b * 512 + tid + 256];
    float v2 = cand_scores[b * 768 + tid + 512];
    int   i2 = tid;  // hot BPE token 0..255

    float val = v0;
    int   idx = i0;
    if (v1 > val || (v1 == val && i1 < idx)) { val = v1; idx = i1; }
    if (v2 > val || (v2 == val && i2 < idx)) { val = v2; idx = i2; }

    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, val, offset);
        int   oi = __shfl_down_sync(0xffffffffu, idx, offset);
        if (ov > val || (ov == val && oi < idx)) {
            val = ov; idx = oi;
        }
    }

    __shared__ float sm_v[8];
    __shared__ int   sm_i[8];
    if (lane == 0) { sm_v[warp_id] = val; sm_i[warp_id] = idx; }
    __syncthreads();

    if (tid == 0) {
        float bv = sm_v[0]; int bi = sm_i[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            if (sm_v[w] > bv || (sm_v[w] == bv && sm_i[w] < bi)) {
                bv = sm_v[w]; bi = sm_i[w];
            }
        }
        out_ids[b] = (long long)bi;
    }
}

// ============================================================================
// 12. Wave 3 Alien: Fused Conv in_proj (W4A16) + ShortConv (L=7) Megakernel
// ============================================================================
// qweight_bcx is (3*D, 256) interleaved as [B_0, C_0, x_0, B_1, C_1, x_1, ...]
// Grid=112 (4 blocks/SM on 28 SMs), block=128 (4 warps/block -> 448 persistent warps)
extern "C" __global__ void fused_conv_inproj_shortconv_l7_w4a16_kernel(
    const unsigned short* __restrict__ x_norm,       // (1, 2048) BF16
    const unsigned int* __restrict__ qweight_bcx,    // (6144, 256) int32 interleaved
    const unsigned short* __restrict__ scales_bcx,   // (6144, 16) BF16
    const unsigned short* __restrict__ zeros_bcx,    // (6144, 16) BF16
    unsigned short* __restrict__ conv_state,         // (1, 2048, 7) BF16 in-place
    const unsigned short* __restrict__ conv_weight,  // (2048, 7) BF16
    unsigned short* __restrict__ out,                // (1, 2048) BF16
    int D
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int warp_global = blockIdx.x * 4 + warp_id;
    int total_warps = gridDim.x * 4;

    const uint4* x_vec = (const uint4*)x_norm;
    float sx0 = 0.0f;
    int xb0 = lane << 2;
    uint4 x0_0 = bf16_u4_to_lop3_h2(x_vec[xb0 + 0], sx0);
    uint4 x0_1 = bf16_u4_to_lop3_h2(x_vec[xb0 + 1], sx0);
    uint4 x0_2 = bf16_u4_to_lop3_h2(x_vec[xb0 + 2], sx0);
    uint4 x0_3 = bf16_u4_to_lop3_h2(x_vec[xb0 + 3], sx0);

    float sx1 = 0.0f;
    int xb1 = (lane + 32) << 2;
    uint4 x1_0 = bf16_u4_to_lop3_h2(x_vec[xb1 + 0], sx1);
    uint4 x1_1 = bf16_u4_to_lop3_h2(x_vec[xb1 + 1], sx1);
    uint4 x1_2 = bf16_u4_to_lop3_h2(x_vec[xb1 + 2], sx1);
    uint4 x1_3 = bf16_u4_to_lop3_h2(x_vec[xb1 + 3], sx1);

    int g0 = lane >> 2;
    int g1 = (lane + 32) >> 2;

    for (int d = warp_global; d < D; d += total_warps) {
        int r0 = 3 * d;
        float vals[3];
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            int row = r0 + k;
            const uint4* qw_row = (const uint4*)(qweight_bcx + (long long)row * 256);
            const unsigned short* sc_row = scales_bcx + (long long)row * 16;
            const unsigned short* zr_row = zeros_bcx + (long long)row * 16;

            uint4 qw0 = qw_row[lane];
            uint4 qw1 = qw_row[lane + 32];
            float s0 = bf16_to_f32(sc_row[g0]), z0 = bf16_to_f32(zr_row[g0]);
            float s1 = bf16_to_f32(sc_row[g1]), z1 = bf16_to_f32(zr_row[g1]);

            unsigned int ah0 = 0u;
            ah0 = dot_word8_lop3_h2(qw0.x, x0_0, ah0);
            ah0 = dot_word8_lop3_h2(qw0.y, x0_1, ah0);
            ah0 = dot_word8_lop3_h2(qw0.z, x0_2, ah0);
            ah0 = dot_word8_lop3_h2(qw0.w, x0_3, ah0);
            float acc = s0 * fmaf(8.0f - z0, sx0, h2_sum_to_f32(ah0));

            unsigned int ah1 = 0u;
            ah1 = dot_word8_lop3_h2(qw1.x, x1_0, ah1);
            ah1 = dot_word8_lop3_h2(qw1.y, x1_1, ah1);
            ah1 = dot_word8_lop3_h2(qw1.z, x1_2, ah1);
            ah1 = dot_word8_lop3_h2(qw1.w, x1_3, ah1);
            acc = fmaf(s1, fmaf(8.0f - z1, sx1, h2_sum_to_f32(ah1)), acc);

            vals[k] = warp_reduce_sum(acc);
        }

        if (lane == 0) {
            float b_gate = bf16_to_f32(f32_to_bf16(vals[0]));
            float c_gate = bf16_to_f32(f32_to_bf16(vals[1]));
            float x_in   = bf16_to_f32(f32_to_bf16(vals[2]));
            unsigned short bx_h = f32_to_bf16(b_gate * x_in);

            unsigned short* st = conv_state + (long long)d * 7;
            const unsigned short* cw = conv_weight + (long long)d * 7;

            unsigned short s0 = st[1], s1 = st[2], s2 = st[3];
            unsigned short s3 = st[4], s4 = st[5], s5 = st[6], s6 = bx_h;
            st[0] = s0; st[1] = s1; st[2] = s2;
            st[3] = s3; st[4] = s4; st[5] = s5; st[6] = s6;

            float y = 0.0f;
            y = fmaf(bf16_to_f32(s0), bf16_to_f32(cw[0]), y);
            y = fmaf(bf16_to_f32(s1), bf16_to_f32(cw[1]), y);
            y = fmaf(bf16_to_f32(s2), bf16_to_f32(cw[2]), y);
            y = fmaf(bf16_to_f32(s3), bf16_to_f32(cw[3]), y);
            y = fmaf(bf16_to_f32(s4), bf16_to_f32(cw[4]), y);
            y = fmaf(bf16_to_f32(s5), bf16_to_f32(cw[5]), y);
            y = fmaf(bf16_to_f32(s6), bf16_to_f32(cw[6]), y);
            out[d] = f32_to_bf16(y * c_gate);
        }
    }
}

// ============================================================================
// 13. Wave 3 Alien: 2.25-bit E8P Lattice Fused RMSNorm + W1/W3 + (Poly)SwiGLU
// ============================================================================
__device__ __forceinline__ float decode_e8_word_dot(
    unsigned int codeword16,
    const unsigned int* __restrict__ s_lut,
    const float* __restrict__ xn_col,  // stride-32 column in smem_xn[j * 32 + lane]
    int j_start
) {
    unsigned int lut_idx = codeword16 & 0xFFu;
    unsigned int signs = codeword16 >> 8;
    unsigned int packed = s_lut[lut_idx];

    float acc = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        int c;
        asm("bfe.s32 %0, %1, %2, 4;" : "=r"(c) : "r"(packed), "r"(k * 4));
        if ((signs >> k) & 1u) c = -c;
        acc = fmaf((float)c, xn_col[(j_start + k) * 32], acc);
    }
    return acc;
}

extern "C" __global__ void fused_norm_w1w3_swiglu_e8p_kernel(
    const unsigned short* __restrict__ x,            // (B, 2048) BF16
    const unsigned short* __restrict__ norm_w,       // (2048,) BF16
    const unsigned short* __restrict__ e8_codes_w13, // (2*inter, 256) uint16
    const unsigned short* __restrict__ e8_scales_w13,// (2*inter, 32) BF16 (group=64)
    const unsigned int* __restrict__ e8_lut_256,     // (256,) int32
    unsigned short* __restrict__ out,                // (B, inter) BF16
    int K,
    int inter,
    float eps,
    int use_poly
) {
    int tid = threadIdx.x;     // 0..127 (4 warps)
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int b = blockIdx.y;
    int warp_global = blockIdx.x * 4 + warp_id;
    int total_warps = gridDim.x * 4;

    __shared__ unsigned int s_lut[256];
    __shared__ float smem_red[4];
    // Transposed [j * 32 + lane] where lane = k / 64 (0..31), j = k % 64 (0..63) -> ZERO bank conflicts!
    __shared__ float smem_xn[2048];

    // Load 1 KB E8P LUT into shared memory (2 entries per thread)
    s_lut[tid] = e8_lut_256[tid];
    s_lut[tid + 128] = e8_lut_256[tid + 128];

    // Compute RMSNorm of x[b, 0..2047]
    const uint4* x_row = (const uint4*)(x + (long long)b * K);
    const uint4* nw_vec = (const uint4*)norm_w;
    float xf0[8], xf1[8];
    unpack_uint4_bf16(x_row[tid], xf0);
    unpack_uint4_bf16(x_row[tid + 128], xf1);
    float ss = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        ss = fmaf(xf0[j], xf0[j], ss);
        ss = fmaf(xf1[j], xf1[j], ss);
    }
    ss = warp_reduce_sum(ss);
    if (lane == 0) smem_red[warp_id] = ss;
    __syncthreads();

    if (warp_id == 0) {
        float val = (lane < 4) ? smem_red[lane] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane == 0) smem_red[0] = rsqrtf(val / (float)K + eps);
    }
    __syncthreads();
    float inv_rms = smem_red[0];

    float wf0[8], wf1[8];
    unpack_uint4_bf16(nw_vec[tid], wf0);
    unpack_uint4_bf16(nw_vec[tid + 128], wf1);

    // Store normed x into transposed smem_xn[(k % 64) * 32 + (k / 64)]
    int k0_base = tid * 8;
    int g0_idx = k0_base >> 6;       // 0..15
    int j0_off = k0_base & 63;
    int k1_base = (tid + 128) * 8;
    int g1_idx = k1_base >> 6;       // 16..31
    int j1_off = k1_base & 63;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        smem_xn[(j0_off + j) * 32 + g0_idx] = xf0[j] * inv_rms * wf0[j];
        smem_xn[(j1_off + j) * 32 + g1_idx] = xf1[j] * inv_rms * wf1[j];
    }
    __syncthreads();

    const float* xn_col = smem_xn + lane;  // lane == group index 0..31!

    for (int r = warp_global; r < inter; r += total_warps) {
        // 1 uint4 = 128 bits = 8 uint16 codewords = 64 weights = 1 exact group!
        const uint4* c1_row = (const uint4*)(e8_codes_w13 + (long long)r * 256);
        const uint4* c3_row = (const uint4*)(e8_codes_w13 + (long long)(inter + r) * 256);

        uint4 c1 = c1_row[lane];
        uint4 c3 = c3_row[lane];
        float s1 = bf16_to_f32(e8_scales_w13[(long long)r * 32 + lane]);
        float s3 = bf16_to_f32(e8_scales_w13[(long long)(inter + r) * 32 + lane]);

        float g_part = 0.0f;
        g_part += decode_e8_word_dot(c1.x & 0xFFFFu, s_lut, xn_col, 0);
        g_part += decode_e8_word_dot(c1.x >> 16,     s_lut, xn_col, 8);
        g_part += decode_e8_word_dot(c1.y & 0xFFFFu, s_lut, xn_col, 16);
        g_part += decode_e8_word_dot(c1.y >> 16,     s_lut, xn_col, 24);
        g_part += decode_e8_word_dot(c1.z & 0xFFFFu, s_lut, xn_col, 32);
        g_part += decode_e8_word_dot(c1.z >> 16,     s_lut, xn_col, 40);
        g_part += decode_e8_word_dot(c1.w & 0xFFFFu, s_lut, xn_col, 48);
        g_part += decode_e8_word_dot(c1.w >> 16,     s_lut, xn_col, 56);
        float gate_acc = warp_reduce_sum(g_part * s1);

        float u_part = 0.0f;
        u_part += decode_e8_word_dot(c3.x & 0xFFFFu, s_lut, xn_col, 0);
        u_part += decode_e8_word_dot(c3.x >> 16,     s_lut, xn_col, 8);
        u_part += decode_e8_word_dot(c3.y & 0xFFFFu, s_lut, xn_col, 16);
        u_part += decode_e8_word_dot(c3.y >> 16,     s_lut, xn_col, 24);
        u_part += decode_e8_word_dot(c3.z & 0xFFFFu, s_lut, xn_col, 32);
        u_part += decode_e8_word_dot(c3.z >> 16,     s_lut, xn_col, 40);
        u_part += decode_e8_word_dot(c3.w & 0xFFFFu, s_lut, xn_col, 48);
        u_part += decode_e8_word_dot(c3.w >> 16,     s_lut, xn_col, 56);
        float up_acc = warp_reduce_sum(u_part * s3);

        if (lane == 0) {
            float y = (use_poly ? poly_silu(gate_acc) : exact_silu(gate_acc)) * up_acc;
            out[(long long)b * inter + r] = f32_to_bf16(y);
        }
    }
}

// ============================================================================
// 14. Wave 3 Alien: Dynamic Sparse W2 W4A16 GEMV (skips dead act words!)
// ============================================================================
// act: (1, K) BF16 (K <= 8192, e.g. 7680), loads act into smem as LOP3 FP16x2
// + word-level active mask; skips any 8-weight word where all |act| < thresh!
extern "C" __global__ void dynamic_sparse_w2_w4a16_kernel(
    const unsigned short* __restrict__ act,        // (1, K) BF16
    const unsigned int* __restrict__ qweight,      // (N, K//8) int32
    const unsigned short* __restrict__ scales,     // (N, K//128) BF16
    const unsigned short* __restrict__ zeros,      // (N, K//128) BF16
    unsigned short* __restrict__ out,              // (1, N) BF16
    int N,
    int K,
    float thresh
) {
    int tid = threadIdx.x;     // 0..127 (4 warps)
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int warp_global = blockIdx.x * 4 + warp_id;
    int total_warps = gridDim.x * 4;

    int k_words = K >> 3;      // 960 for K=7680
    int k_vec32 = K >> 5;      // 240 for K=7680
    int num_groups = K >> 7;   // 60 for K=7680

    // 1024 uint4s = 16 KB (supports K <= 8192)
    __shared__ uint4 smem_act_h2[1024];
    __shared__ float smem_word_sum[1024];
    __shared__ unsigned char smem_word_active[1024];

    const uint4* act_vec = (const uint4*)act;
    for (int w = tid; w < k_words; w += 128) {
        float af[8];
        unpack_uint4_bf16(act_vec[w], af);
        float max_a = 0.0f;
        float sw = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float ab = fabsf(af[j]);
            if (ab > max_a) max_a = ab;
            sw += af[j];
        }
        unsigned char is_act = (max_a >= thresh) ? 1 : 0;
        smem_word_active[w] = is_act;
        smem_word_sum[w] = sw;
        if (is_act) {
            smem_act_h2[w] = make_uint4(
                pack_f32_to_h2(af[0], af[4]), pack_f32_to_h2(af[1], af[5]),
                pack_f32_to_h2(af[2], af[6]), pack_f32_to_h2(af[3], af[7])
            );
        }
    }
    __syncthreads();

    for (int n = warp_global; n < N; n += total_warps) {
        const unsigned int* qw_row = qweight + (long long)n * k_words;
        const unsigned short* sc_row = scales + (long long)n * num_groups;
        const unsigned short* zr_row = zeros + (long long)n * num_groups;

        float acc = 0.0f;
        for (int i = lane; i < k_vec32; i += 32) {
            int w0 = i << 2;
            unsigned char a0 = smem_word_active[w0 + 0];
            unsigned char a1 = smem_word_active[w0 + 1];
            unsigned char a2 = smem_word_active[w0 + 2];
            unsigned char a3 = smem_word_active[w0 + 3];
            if ((a0 | a1 | a2 | a3) == 0) continue;  // SKIP dead 32-weight HBM load completely!

            int g = i >> 2;
            float s = bf16_to_f32(sc_row[g]);
            float z = bf16_to_f32(zr_row[g]);

            unsigned int ah = 0u;
            float sx = 0.0f;
            if (a0 & a1 & a2 & a3) {
                // All 4 words active: single 128-bit uint4 load!
                uint4 qw = ((const uint4*)qw_row)[i];
                ah = dot_word8_lop3_h2(qw.x, smem_act_h2[w0 + 0], ah);
                ah = dot_word8_lop3_h2(qw.y, smem_act_h2[w0 + 1], ah);
                ah = dot_word8_lop3_h2(qw.z, smem_act_h2[w0 + 2], ah);
                ah = dot_word8_lop3_h2(qw.w, smem_act_h2[w0 + 3], ah);
                sx = (smem_word_sum[w0 + 0] + smem_word_sum[w0 + 1]) +
                     (smem_word_sum[w0 + 2] + smem_word_sum[w0 + 3]);
            } else {
                // Partially active: load ONLY active 32-bit words!
                if (a0) { ah = dot_word8_lop3_h2(qw_row[w0 + 0], smem_act_h2[w0 + 0], ah); sx += smem_word_sum[w0 + 0]; }
                if (a1) { ah = dot_word8_lop3_h2(qw_row[w0 + 1], smem_act_h2[w0 + 1], ah); sx += smem_word_sum[w0 + 1]; }
                if (a2) { ah = dot_word8_lop3_h2(qw_row[w0 + 2], smem_act_h2[w0 + 2], ah); sx += smem_word_sum[w0 + 2]; }
                if (a3) { ah = dot_word8_lop3_h2(qw_row[w0 + 3], smem_act_h2[w0 + 3], ah); sx += smem_word_sum[w0 + 3]; }
            }
            acc = fmaf(s, fmaf(8.0f - z, sx, h2_sum_to_f32(ah)), acc);
        }

        acc = warp_reduce_sum(acc);
        if (lane == 0) {
            out[n] = f32_to_bf16(acc);
        }
    }
}

// ============================================================================
// 15. Wave 4 Alien #2: Gate-First Cascaded W1 -> W3 + K-Transposed Sparse W2_T
// ============================================================================
extern "C" __global__ void zero_int32_kernel(int* __restrict__ ptr) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        ptr[0] = 0;
    }
}

// Kernel 1: RMSNorm(x) -> W1 GEMV (LOP3+F16x2, grid=84, block=256) -> (Poly)SiLU
// -> compact active neurons (|s_i| >= gate_thresh) into (active_ids, active_silu, active_count)
// Optionally writes x_norm_out (1, 2048) BF16 from block 0 so W3 skips RMSNorm!
extern "C" __global__ void cascaded_gate_w1_compact_w4a16_kernel(
    const unsigned short* __restrict__ x,            // (1, 2048) BF16
    const unsigned short* __restrict__ norm_w,       // (2048,) BF16
    const unsigned int* __restrict__ qweight_w1,     // (inter, 256) int32
    const unsigned short* __restrict__ scales_w1,    // (inter, 16) BF16
    const unsigned short* __restrict__ zeros_w1,     // (inter, 16) BF16
    int* __restrict__ active_ids,                    // (inter,) int32
    unsigned short* __restrict__ active_silu,        // (inter,) BF16
    int* __restrict__ active_count,                  // (1,) int32
    unsigned short* __restrict__ x_norm_out,         // optional (1, 2048) BF16 (may be NULL)
    int inter,
    float eps,
    float gate_thresh,
    int use_poly
) {
    int tid = threadIdx.x;     // 0..255 (8 warps)
    int warp_id = tid >> 5;
    int lane = tid & 31;

    __shared__ float smem_red[8];
    __shared__ uint4 sm_x[2][4][32];
    __shared__ float sm_sx[2][32];

    // Step 1: 256 threads compute RMSNorm of K == 2048 (1 uint4 per thread)
    const uint4* xv = (const uint4*)x;
    const uint4* nw = (const uint4*)norm_w;
    float xf[8];
    unpack_uint4_bf16(xv[tid], xf);
    float ss = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) ss = fmaf(xf[j], xf[j], ss);
    ss = warp_reduce_sum(ss);
    if (lane == 0) smem_red[warp_id] = ss;
    __syncthreads();

    if (warp_id == 0) {
        float val = (lane < 8) ? smem_red[lane] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane == 0) smem_red[0] = rsqrtf(val / 2048.0f + eps);
    }
    __syncthreads();
    float inv_rms = smem_red[0];

    float wf[8], nf[8];
    unpack_uint4_bf16(nw[tid], wf);
    #pragma unroll
    for (int j = 0; j < 8; ++j) nf[j] = xf[j] * inv_rms * wf[j];

    if (blockIdx.x == 0 && x_norm_out != 0) {
        ((uint4*)x_norm_out)[tid] = pack_uint4_bf16(nf);
    }

    // Pack normed x into bank-conflict-free transposed LOP3 FP16x2 smem
    int i_idx = tid >> 2;  // 0..63
    int p_idx = tid & 3;   // 0..3
    int ch = i_idx >> 5;
    int l = i_idx & 31;
    sm_x[ch][p_idx][l] = make_uint4(
        pack_f32_to_h2(nf[0], nf[4]), pack_f32_to_h2(nf[1], nf[5]),
        pack_f32_to_h2(nf[2], nf[6]), pack_f32_to_h2(nf[3], nf[7])
    );
    float sx = (nf[0] + nf[1]) + (nf[2] + nf[3]) + (nf[4] + nf[5]) + (nf[6] + nf[7]);
    sx += __shfl_xor_sync(0xffffffffu, sx, 1);
    sx += __shfl_xor_sync(0xffffffffu, sx, 2);
    if (p_idx == 0) sm_sx[ch][l] = sx;
    __syncthreads();

    int rows_per_blk = (inter + gridDim.x - 1) / gridDim.x;
    int r0 = blockIdx.x * rows_per_blk;
    int r1 = r0 + rows_per_blk;
    if (r1 > inter) r1 = inter;

    int g0 = lane >> 2;
    int g1 = (lane + 32) >> 2;
    float sx0 = sm_sx[0][lane];
    float sx1 = sm_sx[1][lane];

    for (int n = r0 + warp_id; n < r1; n += 8) {
        const uint4* qwr = (const uint4*)(qweight_w1 + (long long)n * 256);
        uint4 q0 = __ldg(qwr + lane);
        uint4 q1 = __ldg(qwr + lane + 32);
        const unsigned short* scr = scales_w1 + (long long)n * 16;
        const unsigned short* zrr = zeros_w1 + (long long)n * 16;
        float s0 = bf16_to_f32(__ldg(scr + g0));
        float z0 = bf16_to_f32(__ldg(zrr + g0));
        float s1 = bf16_to_f32(__ldg(scr + g1));
        float z1 = bf16_to_f32(__ldg(zrr + g1));

        unsigned int ah0 = 0u;
        ah0 = dot_word8_lop3_h2(q0.x, sm_x[0][0][lane], ah0);
        ah0 = dot_word8_lop3_h2(q0.y, sm_x[0][1][lane], ah0);
        ah0 = dot_word8_lop3_h2(q0.z, sm_x[0][2][lane], ah0);
        ah0 = dot_word8_lop3_h2(q0.w, sm_x[0][3][lane], ah0);
        float g_val = s0 * fmaf(8.0f - z0, sx0, h2_sum_to_f32(ah0));

        unsigned int ah1 = 0u;
        ah1 = dot_word8_lop3_h2(q1.x, sm_x[1][0][lane], ah1);
        ah1 = dot_word8_lop3_h2(q1.y, sm_x[1][1][lane], ah1);
        ah1 = dot_word8_lop3_h2(q1.z, sm_x[1][2][lane], ah1);
        ah1 = dot_word8_lop3_h2(q1.w, sm_x[1][3][lane], ah1);
        g_val = fmaf(s1, fmaf(8.0f - z1, sx1, h2_sum_to_f32(ah1)), g_val);

        g_val = warp_reduce_sum(g_val);
        if (lane == 0) {
            float s_val = use_poly ? poly_silu(g_val) : exact_silu(g_val);
            if (fabsf(s_val) >= gate_thresh) {
                int idx = atomicAdd(active_count, 1);
                active_ids[idx] = n;
                active_silu[idx] = f32_to_bf16(s_val);
            }
        }
    }
}

// Kernel 2A: Conditional W3 GEMV ONLY on active_ids[0 .. *active_count - 1]!
// Grid=84, block=256 (672 persistent warps, 100% coalesced uint4 loads per active row)
extern "C" __global__ void conditional_w3_mul_w4a16_kernel(
    const unsigned short* __restrict__ x_norm,       // (1, 2048) BF16
    const int* __restrict__ active_ids,              // (inter,) int32
    const unsigned short* __restrict__ active_silu,  // (inter,) BF16
    const int* __restrict__ active_count,            // (1,) int32
    const unsigned int* __restrict__ qweight_w3,     // (inter, 256) int32
    const unsigned short* __restrict__ scales_w3,    // (inter, 16) BF16
    const unsigned short* __restrict__ zeros_w3,     // (inter, 16) BF16
    unsigned short* __restrict__ active_act          // (inter,) BF16
) {
    int tid = threadIdx.x;     // 0..255 (8 warps)
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int warp_global = blockIdx.x * 8 + warp_id;
    int total_warps = gridDim.x * 8;

    int count = active_count[0];
    if (count <= 0) return;

    __shared__ uint4 sm_x[2][4][32];
    __shared__ float sm_sx[2][32];

    const uint4* xv = (const uint4*)x_norm;
    float sx = 0.0f;
    uint4 xh = bf16_u4_to_lop3_h2(xv[tid], sx);
    int i_idx = tid >> 2;
    int p_idx = tid & 3;
    int ch = i_idx >> 5;
    int l = i_idx & 31;
    sm_x[ch][p_idx][l] = xh;
    sx += __shfl_xor_sync(0xffffffffu, sx, 1);
    sx += __shfl_xor_sync(0xffffffffu, sx, 2);
    if (p_idx == 0) sm_sx[ch][l] = sx;
    __syncthreads();

    int g0 = lane >> 2;
    int g1 = (lane + 32) >> 2;
    float sx0 = sm_sx[0][lane];
    float sx1 = sm_sx[1][lane];

    for (int j = warp_global; j < count; j += total_warps) {
        int row = active_ids[j];
        const uint4* qwr = (const uint4*)(qweight_w3 + (long long)row * 256);
        uint4 q0 = __ldg(qwr + lane);
        uint4 q1 = __ldg(qwr + lane + 32);
        const unsigned short* scr = scales_w3 + (long long)row * 16;
        const unsigned short* zrr = zeros_w3 + (long long)row * 16;
        float s0 = bf16_to_f32(__ldg(scr + g0));
        float z0 = bf16_to_f32(__ldg(zrr + g0));
        float s1 = bf16_to_f32(__ldg(scr + g1));
        float z1 = bf16_to_f32(__ldg(zrr + g1));

        unsigned int ah0 = 0u;
        ah0 = dot_word8_lop3_h2(q0.x, sm_x[0][0][lane], ah0);
        ah0 = dot_word8_lop3_h2(q0.y, sm_x[0][1][lane], ah0);
        ah0 = dot_word8_lop3_h2(q0.z, sm_x[0][2][lane], ah0);
        ah0 = dot_word8_lop3_h2(q0.w, sm_x[0][3][lane], ah0);
        float u_val = s0 * fmaf(8.0f - z0, sx0, h2_sum_to_f32(ah0));

        unsigned int ah1 = 0u;
        ah1 = dot_word8_lop3_h2(q1.x, sm_x[1][0][lane], ah1);
        ah1 = dot_word8_lop3_h2(q1.y, sm_x[1][1][lane], ah1);
        ah1 = dot_word8_lop3_h2(q1.z, sm_x[1][2][lane], ah1);
        ah1 = dot_word8_lop3_h2(q1.w, sm_x[1][3][lane], ah1);
        u_val = fmaf(s1, fmaf(8.0f - z1, sx1, h2_sum_to_f32(ah1)), u_val);

        u_val = warp_reduce_sum(u_val);
        if (lane == 0) {
            active_act[j] = f32_to_bf16(bf16_to_f32(active_silu[j]) * u_val);
        }
    }
}

// Kernel 2B Stage 1: K-Transposed Coalesced Sparse W2_T GEMV!
// W2_T is (7680, 2048) packed along N=2048 -> qweight_w2_t (7680, 256) int32, scales/zeros (7680, 16) BF16.
// Grid=(8, 14) = 112 blocks (4 blocks/SM on 28 SMs, 0% tail wave!), block=(256,) = 8 warps/block (32 warps/SM!).
// Each blockIdx.x owns 256 output channels (32 uint32 words = 128-byte coalesced cache line per warp!).
// blockIdx.y (0..13) x 8 warps = 112-way Split-K over active_ids[0..count-1], writing (14, 2048) FP32 partials.
extern "C" __global__ void ktransposed_sparse_w2_stage1_kernel(
    const int* __restrict__ active_ids,              // (inter,) int32
    const unsigned short* __restrict__ active_act,   // (inter,) BF16
    const int* __restrict__ active_count,            // (1,) int32
    const unsigned int* __restrict__ qweight_w2_t,   // (inter, 256) int32
    const unsigned short* __restrict__ scales_w2_t,  // (inter, 16) BF16
    const unsigned short* __restrict__ zeros_w2_t,   // (inter, 16) BF16
    float* __restrict__ partial_out                  // (14, 2048) FP32
) {
    int tid = threadIdx.x;     // 0..255 (8 warps)
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int bx = blockIdx.x;       // 0..7 -> owns words [bx*32 .. bx*32+31] -> outputs [bx*256 .. bx*256+255]
    int by = blockIdx.y;       // 0..13 -> Split-K partition

    int count = active_count[0];
    int word_col = bx * 32 + lane;  // 0..255
    int grp_col = word_col >> 4;    // 0..15

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;
    float bias_sum = 0.0f;

    const unsigned int MASK = 0x000F000Fu;
    const unsigned int BIAS = 0x64006400u;
    const unsigned int BIAS_M8 = 0x64086408u;

    int j_start = by * 8 + warp_id;
    int j_stride = gridDim.y * 8;

    if (j_start < count) {
        int k_cur = active_ids[j_start];
        float a_cur = bf16_to_f32(active_act[j_start]);
        unsigned int pk_cur = __ldg(qweight_w2_t + (long long)k_cur * 256 + word_col);
        float s_cur = bf16_to_f32(__ldg(scales_w2_t + (long long)k_cur * 16 + grp_col));
        float z_cur = bf16_to_f32(__ldg(zeros_w2_t + (long long)k_cur * 16 + grp_col));

        for (int j = j_start; j < count; j += j_stride) {
            int j_nxt = j + j_stride;
            unsigned int pk_nxt = 0u;
            float a_nxt = 0.0f, s_nxt = 0.0f, z_nxt = 0.0f;
            if (j_nxt < count) {
                int k_nxt = active_ids[j_nxt];
                a_nxt = bf16_to_f32(active_act[j_nxt]);
                pk_nxt = __ldg(qweight_w2_t + (long long)k_nxt * 256 + word_col);
                s_nxt = bf16_to_f32(__ldg(scales_w2_t + (long long)k_nxt * 16 + grp_col));
                z_nxt = bf16_to_f32(__ldg(zeros_w2_t + (long long)k_nxt * 16 + grp_col));
            }

            float a_s = a_cur * s_cur;
            bias_sum = fmaf(a_s, 8.0f - z_cur, bias_sum);

            unsigned int h04, h15, h26, h37;
            unsigned int q04, q15, q26, q37;
            asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(h04) : "r"(pk_cur),       "r"(MASK), "r"(BIAS));
            asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(h15) : "r"(pk_cur >> 4),  "r"(MASK), "r"(BIAS));
            asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(h26) : "r"(pk_cur >> 8),  "r"(MASK), "r"(BIAS));
            asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(h37) : "r"(pk_cur >> 12), "r"(MASK), "r"(BIAS));

            asm("sub.f16x2 %0, %1, %2;" : "=r"(q04) : "r"(h04), "r"(BIAS_M8));
            asm("sub.f16x2 %0, %1, %2;" : "=r"(q15) : "r"(h15), "r"(BIAS_M8));
            asm("sub.f16x2 %0, %1, %2;" : "=r"(q26) : "r"(h26), "r"(BIAS_M8));
            asm("sub.f16x2 %0, %1, %2;" : "=r"(q37) : "r"(h37), "r"(BIAS_M8));

            float f0, f4, f1, f5, f2, f6, f3, f7;
            asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"((unsigned short)(q04 & 0xFFFFu)));
            asm("cvt.f32.f16 %0, %1;" : "=f"(f4) : "h"((unsigned short)(q04 >> 16)));
            asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"((unsigned short)(q15 & 0xFFFFu)));
            asm("cvt.f32.f16 %0, %1;" : "=f"(f5) : "h"((unsigned short)(q15 >> 16)));
            asm("cvt.f32.f16 %0, %1;" : "=f"(f2) : "h"((unsigned short)(q26 & 0xFFFFu)));
            asm("cvt.f32.f16 %0, %1;" : "=f"(f6) : "h"((unsigned short)(q26 >> 16)));
            asm("cvt.f32.f16 %0, %1;" : "=f"(f3) : "h"((unsigned short)(q37 & 0xFFFFu)));
            asm("cvt.f32.f16 %0, %1;" : "=f"(f7) : "h"((unsigned short)(q37 >> 16)));

            acc0 = fmaf(a_s, f0, acc0); acc4 = fmaf(a_s, f4, acc4);
            acc1 = fmaf(a_s, f1, acc1); acc5 = fmaf(a_s, f5, acc5);
            acc2 = fmaf(a_s, f2, acc2); acc6 = fmaf(a_s, f6, acc6);
            acc3 = fmaf(a_s, f3, acc3); acc7 = fmaf(a_s, f7, acc7);

            pk_cur = pk_nxt; a_cur = a_nxt; s_cur = s_nxt; z_cur = z_nxt;
        }
    }

    acc0 += bias_sum; acc1 += bias_sum; acc2 += bias_sum; acc3 += bias_sum;
    acc4 += bias_sum; acc5 += bias_sum; acc6 += bias_sum; acc7 += bias_sum;

    // Reduce across 8 warps in this block via 8 KB shared memory
    __shared__ float sm_out[8][256];
    int d0 = lane * 8;
    sm_out[warp_id][d0 + 0] = acc0; sm_out[warp_id][d0 + 1] = acc1;
    sm_out[warp_id][d0 + 2] = acc2; sm_out[warp_id][d0 + 3] = acc3;
    sm_out[warp_id][d0 + 4] = acc4; sm_out[warp_id][d0 + 5] = acc5;
    sm_out[warp_id][d0 + 6] = acc6; sm_out[warp_id][d0 + 7] = acc7;
    __syncthreads();

    // 256 threads write 256 FP32 outputs (1 per thread) to partial_out[by, bx*256 ..]
    float sum = ((sm_out[0][tid] + sm_out[1][tid]) + (sm_out[2][tid] + sm_out[3][tid])) +
                ((sm_out[4][tid] + sm_out[5][tid]) + (sm_out[6][tid] + sm_out[7][tid]));
    partial_out[(long long)by * 2048 + bx * 256 + tid] = sum;
}

// Kernel 2B Stage 2: Reduce 14 Split-K partial rows (14, 2048) -> out (1, 2048) BF16
extern "C" __global__ void ktransposed_sparse_w2_stage2_kernel(
    const float* __restrict__ partial_out,           // (14, 2048) FP32
    unsigned short* __restrict__ out,                // (1, 2048) BF16
    int split_k
) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= 2048) return;
    float sum = 0.0f;
    #pragma unroll
    for (int s = 0; s < 14; ++s) {
        if (s < split_k) sum += partial_out[s * 2048 + col];
    }
    out[col] = f32_to_bf16(sum);
}

// ============================================================================
// 16. Wave 5B: 1-Weight-Read Bit-Exact Multi-Token (2 <= B <= 8) INT4 GEMV & FFN
// ============================================================================
// Unpack 8 INT4 weights ONCE via LOP3 + 0x64086408 -> 4 FP16x2 regs (q04, q15, q26, q37)
__device__ __forceinline__ void unpack_word8_lop3_h2(
    unsigned int packed,
    unsigned int& q04,
    unsigned int& q15,
    unsigned int& q26,
    unsigned int& q37
) {
    unsigned int h04, h15, h26, h37;
    const unsigned int MASK = 0x000F000Fu;
    const unsigned int BIAS = 0x64006400u;
    const unsigned int BIAS_M8 = 0x64086408u;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(h04) : "r"(packed),       "r"(MASK), "r"(BIAS));
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(h15) : "r"(packed >> 4),  "r"(MASK), "r"(BIAS));
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(h26) : "r"(packed >> 8),  "r"(MASK), "r"(BIAS));
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(h37) : "r"(packed >> 12), "r"(MASK), "r"(BIAS));
    asm("sub.f16x2 %0, %1, %2;" : "=r"(q04) : "r"(h04), "r"(BIAS_M8));
    asm("sub.f16x2 %0, %1, %2;" : "=r"(q15) : "r"(h15), "r"(BIAS_M8));
    asm("sub.f16x2 %0, %1, %2;" : "=r"(q26) : "r"(h26), "r"(BIAS_M8));
    asm("sub.f16x2 %0, %1, %2;" : "=r"(q37) : "r"(h37), "r"(BIAS_M8));
}

__device__ __forceinline__ unsigned int fma_q4_xh2(
    unsigned int q04, unsigned int q15, unsigned int q26, unsigned int q37,
    uint4 xh2, unsigned int acc_h2
) {
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(acc_h2) : "r"(q04), "r"(xh2.x), "r"(acc_h2));
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(acc_h2) : "r"(q15), "r"(xh2.y), "r"(acc_h2));
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(acc_h2) : "r"(q26), "r"(xh2.z), "r"(acc_h2));
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(acc_h2) : "r"(q37), "r"(xh2.w), "r"(acc_h2));
    return acc_h2;
}

// Templated zero-spill 1-weight-read, 1-unpack bit-exact multi-token K=2048 GEMV!
template <int BM>
__device__ __forceinline__ void int4_gemv_m_lop3_k2048_impl(
    const unsigned short* __restrict__ x,
    const unsigned int* __restrict__ qweight,
    const unsigned short* __restrict__ scales,
    const unsigned short* __restrict__ zeros,
    unsigned short* __restrict__ out,
    int N
) {
    int tid = threadIdx.x;     // 0..255 (8 warps)
    int warp_id = tid >> 5;
    int lane = tid & 31;

    extern __shared__ unsigned char smem_raw[];
    uint4* sm_x = (uint4*)smem_raw;                              // [BM][256]
    float* sm_sx = (float*)(smem_raw + (size_t)BM * 256 * 16);   // [BM][64]

    int i_idx = tid >> 2;
    int p_idx = tid & 3;
    int ch = i_idx >> 5;
    int l = i_idx & 31;
    int x_off = (ch * 4 + p_idx) * 32 + l;
    int sx_off = ch * 32 + l;

    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        const uint4* xv = (const uint4*)(x + (long long)m * 2048);
        float sx = 0.0f;
        uint4 xh = bf16_u4_to_lop3_h2(xv[tid], sx);
        sm_x[m * 256 + x_off] = xh;
        sx += __shfl_xor_sync(0xffffffffu, sx, 1);
        sx += __shfl_xor_sync(0xffffffffu, sx, 2);
        if (p_idx == 0) sm_sx[m * 64 + sx_off] = sx;
    }
    __syncthreads();

    int rows_per_blk = (N + gridDim.x - 1) / gridDim.x;
    int r0 = blockIdx.x * rows_per_blk;
    int r1 = r0 + rows_per_blk;
    if (r1 > N) r1 = N;

    int g0 = lane >> 2;
    int g1 = (lane + 32) >> 2;

    for (int n = r0 + warp_id; n < r1; n += 8) {
        const uint4* qwr = (const uint4*)(qweight + (long long)n * 256);
        uint4 q0 = __ldg(qwr + lane);
        uint4 q1 = __ldg(qwr + lane + 32);
        const unsigned short* scr = scales + (long long)n * 16;
        const unsigned short* zrr = zeros + (long long)n * 16;
        float s0 = bf16_to_f32(__ldg(scr + g0));
        float z0 = bf16_to_f32(__ldg(zrr + g0));
        float s1 = bf16_to_f32(__ldg(scr + g1));
        float z1 = bf16_to_f32(__ldg(zrr + g1));

        unsigned int ah0[BM];
        unsigned int ah1[BM];
        #pragma unroll
        for (int m = 0; m < BM; ++m) { ah0[m] = 0u; ah1[m] = 0u; }

        unsigned int w0[4] = {q0.x, q0.y, q0.z, q0.w};
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            unsigned int q04, q15, q26, q37;
            unpack_word8_lop3_h2(w0[p], q04, q15, q26, q37);
            int sidx = p * 32 + lane;
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
                ah0[m] = fma_q4_xh2(q04, q15, q26, q37, sm_x[m * 256 + sidx], ah0[m]);
            }
        }

        unsigned int w1[4] = {q1.x, q1.y, q1.z, q1.w};
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            unsigned int q04, q15, q26, q37;
            unpack_word8_lop3_h2(w1[p], q04, q15, q26, q37);
            int sidx = (4 + p) * 32 + lane;
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
                ah1[m] = fma_q4_xh2(q04, q15, q26, q37, sm_x[m * 256 + sidx], ah1[m]);
            }
        }

        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            const float* sxm = sm_sx + m * 64;
            float acc = s0 * fmaf(8.0f - z0, sxm[lane], h2_sum_to_f32(ah0[m]));
            acc = fmaf(s1, fmaf(8.0f - z1, sxm[32 + lane], h2_sum_to_f32(ah1[m])), acc);
            acc = warp_reduce_sum(acc);
            if (lane == 0) {
                out[(long long)m * N + n] = f32_to_bf16(acc);
            }
        }
    }
}

extern "C" __global__ void int4_gemv_m5_lop3_k2048_kernel(
    const unsigned short* __restrict__ x, const unsigned int* __restrict__ qw,
    const unsigned short* __restrict__ sc, const unsigned short* __restrict__ zr,
    unsigned short* __restrict__ out, int N
) { int4_gemv_m_lop3_k2048_impl<5>(x, qw, sc, zr, out, N); }

extern "C" __global__ void int4_gemv_m4_lop3_k2048_kernel(
    const unsigned short* __restrict__ x, const unsigned int* __restrict__ qw,
    const unsigned short* __restrict__ sc, const unsigned short* __restrict__ zr,
    unsigned short* __restrict__ out, int N
) { int4_gemv_m_lop3_k2048_impl<4>(x, qw, sc, zr, out, N); }

// General B in 2..8 zero-spill fallback (no local-memory array!)
extern "C" __global__ void int4_gemv_m_lop3_k2048_kernel(
    const unsigned short* __restrict__ x,
    const unsigned int* __restrict__ qweight,
    const unsigned short* __restrict__ scales,
    const unsigned short* __restrict__ zeros,
    unsigned short* __restrict__ out,
    int B,
    int N
) {
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    extern __shared__ unsigned char smem_raw[];
    uint4* sm_x = (uint4*)smem_raw;
    float* sm_sx = (float*)(smem_raw + (size_t)B * 256 * 16);

    int i_idx = tid >> 2;
    int p_idx = tid & 3;
    int ch = i_idx >> 5;
    int l = i_idx & 31;
    int x_off = (ch * 4 + p_idx) * 32 + l;
    int sx_off = ch * 32 + l;

    for (int m = 0; m < B; ++m) {
        const uint4* xv = (const uint4*)(x + (long long)m * 2048);
        float sx = 0.0f;
        uint4 xh = bf16_u4_to_lop3_h2(xv[tid], sx);
        sm_x[m * 256 + x_off] = xh;
        sx += __shfl_xor_sync(0xffffffffu, sx, 1);
        sx += __shfl_xor_sync(0xffffffffu, sx, 2);
        if (p_idx == 0) sm_sx[m * 64 + sx_off] = sx;
    }
    __syncthreads();

    int rows_per_blk = (N + gridDim.x - 1) / gridDim.x;
    int r0 = blockIdx.x * rows_per_blk;
    int r1 = r0 + rows_per_blk;
    if (r1 > N) r1 = N;

    int g0 = lane >> 2;
    int g1 = (lane + 32) >> 2;

    for (int n = r0 + warp_id; n < r1; n += 8) {
        const uint4* qwr = (const uint4*)(qweight + (long long)n * 256);
        uint4 q0 = __ldg(qwr + lane);
        uint4 q1 = __ldg(qwr + lane + 32);
        const unsigned short* scr = scales + (long long)n * 16;
        const unsigned short* zrr = zeros + (long long)n * 16;
        float s0 = bf16_to_f32(__ldg(scr + g0));
        float z0 = bf16_to_f32(__ldg(zrr + g0));
        float s1 = bf16_to_f32(__ldg(scr + g1));
        float z1 = bf16_to_f32(__ldg(zrr + g1));

        for (int m = 0; m < B; ++m) {
            const uint4* xm = sm_x + m * 256;
            const float* sxm = sm_sx + m * 64;
            unsigned int ah0 = 0u;
            ah0 = dot_word8_lop3_h2(q0.x, xm[0 * 32 + lane], ah0);
            ah0 = dot_word8_lop3_h2(q0.y, xm[1 * 32 + lane], ah0);
            ah0 = dot_word8_lop3_h2(q0.z, xm[2 * 32 + lane], ah0);
            ah0 = dot_word8_lop3_h2(q0.w, xm[3 * 32 + lane], ah0);
            float acc = s0 * fmaf(8.0f - z0, sxm[lane], h2_sum_to_f32(ah0));

            unsigned int ah1 = 0u;
            ah1 = dot_word8_lop3_h2(q1.x, xm[4 * 32 + lane], ah1);
            ah1 = dot_word8_lop3_h2(q1.y, xm[5 * 32 + lane], ah1);
            ah1 = dot_word8_lop3_h2(q1.z, xm[6 * 32 + lane], ah1);
            ah1 = dot_word8_lop3_h2(q1.w, xm[7 * 32 + lane], ah1);
            acc = fmaf(s1, fmaf(8.0f - z1, sxm[32 + lane], h2_sum_to_f32(ah1)), acc);

            acc = warp_reduce_sum(acc);
            if (lane == 0) out[(long long)m * N + n] = f32_to_bf16(acc);
        }
    }
}

// Pre-pack (B, K) BF16 x into L2-resident LOP3 FP16x2 + chunk sum_x ONCE (for K != 2048, e.g. W2 K=7680)
extern "C" __global__ void prepack_x_lop3_h2_kernel(
    const unsigned short* __restrict__ x,          // (B, K) BF16
    uint4* __restrict__ x_h2_out,                  // (B, K//8) uint4
    float* __restrict__ sx_out,                    // (B, K//32) FP32
    int B,
    int K
) {
    int k_vec32 = K >> 5;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * k_vec32;
    if (idx >= total) return;

    int m = idx / k_vec32;
    int i = idx - m * k_vec32;
    int xb = i << 2;
    const uint4* xv = (const uint4*)(x + (long long)m * K);
    uint4* xho = x_h2_out + (long long)m * (K >> 3);

    float sx = 0.0f;
    xho[xb + 0] = bf16_u4_to_lop3_h2(xv[xb + 0], sx);
    xho[xb + 1] = bf16_u4_to_lop3_h2(xv[xb + 1], sx);
    xho[xb + 2] = bf16_u4_to_lop3_h2(xv[xb + 2], sx);
    xho[xb + 3] = bf16_u4_to_lop3_h2(xv[xb + 3], sx);
    sx_out[idx] = sx;
}

// Templated zero-spill 1-weight-read, 1-unpack bit-exact general-K (e.g. W2 K=7680) GEMV!
template <int BM>
__device__ __forceinline__ void int4_gemv_m_lop3_genk_impl(
    const uint4* __restrict__ x_h2,
    const float* __restrict__ sx_buf,
    const unsigned int* __restrict__ qweight,
    const unsigned short* __restrict__ scales,
    const unsigned short* __restrict__ zeros,
    unsigned short* __restrict__ out,
    int N,
    int K
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int warp_global = blockIdx.x * 4 + warp_id;
    int total_warps = gridDim.x * 4;

    int k_vec32 = K >> 5;
    int k_words = K >> 3;
    int num_groups = K >> 7;

    for (int n = warp_global; n < N; n += total_warps) {
        const uint4* qw_row = (const uint4*)(qweight + (long long)n * k_words);
        const unsigned short* sc_row = scales + (long long)n * num_groups;
        const unsigned short* zr_row = zeros + (long long)n * num_groups;

        float acc[BM];
        #pragma unroll
        for (int m = 0; m < BM; ++m) acc[m] = 0.0f;

        if (lane < k_vec32) {
            uint4 qw_cur = __ldg(qw_row + lane);
            for (int i = lane; i < k_vec32; i += 32) {
                uint4 qw_nxt;
                if (i + 32 < k_vec32) qw_nxt = __ldg(qw_row + i + 32);

                int g = i >> 2;
                float s = bf16_to_f32(__ldg(sc_row + g));
                float z = bf16_to_f32(__ldg(zr_row + g));
                int xb = i << 2;

                unsigned int ah[BM];
                #pragma unroll
                for (int m = 0; m < BM; ++m) ah[m] = 0u;

                unsigned int ws[4] = {qw_cur.x, qw_cur.y, qw_cur.z, qw_cur.w};
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    unsigned int q04, q15, q26, q37;
                    unpack_word8_lop3_h2(ws[p], q04, q15, q26, q37);
                    #pragma unroll
                    for (int m = 0; m < BM; ++m) {
                        uint4 xh = __ldg(x_h2 + (long long)m * k_words + xb + p);
                        ah[m] = fma_q4_xh2(q04, q15, q26, q37, xh, ah[m]);
                    }
                }
                #pragma unroll
                for (int m = 0; m < BM; ++m) {
                    float sx = __ldg(sx_buf + (long long)m * k_vec32 + i);
                    acc[m] = fmaf(s, fmaf(8.0f - z, sx, h2_sum_to_f32(ah[m])), acc[m]);
                }

                qw_cur = qw_nxt;
            }
        }

        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            float v = warp_reduce_sum(acc[m]);
            if (lane == 0) out[(long long)m * N + n] = f32_to_bf16(v);
        }
    }
}

extern "C" __global__ void int4_gemv_m5_lop3_genk_kernel(
    const uint4* __restrict__ x_h2, const float* __restrict__ sx_buf,
    const unsigned int* __restrict__ qw, const unsigned short* __restrict__ sc,
    const unsigned short* __restrict__ zr, unsigned short* __restrict__ out, int N, int K
) { int4_gemv_m_lop3_genk_impl<5>(x_h2, sx_buf, qw, sc, zr, out, N, K); }

extern "C" __global__ void int4_gemv_m4_lop3_genk_kernel(
    const uint4* __restrict__ x_h2, const float* __restrict__ sx_buf,
    const unsigned int* __restrict__ qw, const unsigned short* __restrict__ sc,
    const unsigned short* __restrict__ zr, unsigned short* __restrict__ out, int N, int K
) { int4_gemv_m_lop3_genk_impl<4>(x_h2, sx_buf, qw, sc, zr, out, N, K); }

extern "C" __global__ void int4_gemv_m_lop3_genk_kernel(
    const unsigned short* __restrict__ x,
    const unsigned int* __restrict__ qweight,
    const unsigned short* __restrict__ scales,
    const unsigned short* __restrict__ zeros,
    unsigned short* __restrict__ out,
    int B,
    int N,
    int K
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int warp_global = blockIdx.x * 4 + warp_id;
    int total_warps = gridDim.x * 4;

    int k_vec32 = K >> 5;
    int k_words = K >> 3;
    int num_groups = K >> 7;

    for (int n = warp_global; n < N; n += total_warps) {
        const uint4* qw_row = (const uint4*)(qweight + (long long)n * k_words);
        const unsigned short* sc_row = scales + (long long)n * num_groups;
        const unsigned short* zr_row = zeros + (long long)n * num_groups;

        for (int m = 0; m < B; ++m) {
            const uint4* xm = (const uint4*)(x + (long long)m * K);
            float acc = 0.0f;
            if (lane < k_vec32) {
                uint4 qw_cur = __ldg(qw_row + lane);
                for (int i = lane; i < k_vec32; i += 32) {
                    uint4 qw_nxt;
                    if (i + 32 < k_vec32) qw_nxt = __ldg(qw_row + i + 32);
                    int g = i >> 2;
                    float s = bf16_to_f32(__ldg(sc_row + g));
                    float z = bf16_to_f32(__ldg(zr_row + g));
                    int xb = i << 2;
                    float sx = 0.0f;
                    unsigned int ah = 0u;
                    ah = dot_word8_lop3_h2(qw_cur.x, bf16_u4_to_lop3_h2(__ldg(xm + xb + 0), sx), ah);
                    ah = dot_word8_lop3_h2(qw_cur.y, bf16_u4_to_lop3_h2(__ldg(xm + xb + 1), sx), ah);
                    ah = dot_word8_lop3_h2(qw_cur.z, bf16_u4_to_lop3_h2(__ldg(xm + xb + 2), sx), ah);
                    ah = dot_word8_lop3_h2(qw_cur.w, bf16_u4_to_lop3_h2(__ldg(xm + xb + 3), sx), ah);
                    acc = fmaf(s, fmaf(8.0f - z, sx, h2_sum_to_f32(ah)), acc);
                    qw_cur = qw_nxt;
                }
            }
            acc = warp_reduce_sum(acc);
            if (lane == 0) out[(long long)m * N + n] = f32_to_bf16(acc);
        }
    }
}

// Templated zero-spill 1-weight-read, 1-unpack Fused RMSNorm + W1/W3 + (Poly)SwiGLU!
template <int BM>
__device__ __forceinline__ void fused_norm_w1w3_swiglu_w4a16_impl(
    const unsigned short* __restrict__ x,
    const unsigned short* __restrict__ norm_w,
    const unsigned int* __restrict__ qweight_w13,
    const unsigned short* __restrict__ scales_w13,
    const unsigned short* __restrict__ zeros_w13,
    unsigned short* __restrict__ out,
    int inter,
    float eps,
    int use_poly
) {
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    __shared__ float smem_red[8];
    extern __shared__ unsigned char smem_raw[];
    uint4* sm_x = (uint4*)smem_raw;
    float* sm_sx = (float*)(smem_raw + (size_t)BM * 256 * 16);

    const uint4* nw = (const uint4*)norm_w;
    float wf[8];
    unpack_uint4_bf16(nw[tid], wf);

    int i_idx = tid >> 2;
    int p_idx = tid & 3;
    int ch = i_idx >> 5;
    int l = i_idx & 31;
    int x_off = (ch * 4 + p_idx) * 32 + l;
    int sx_off = ch * 32 + l;

    #pragma unroll
    for (int m = 0; m < BM; ++m) {
        const uint4* xv = (const uint4*)(x + (long long)m * 2048);
        float xf[8];
        unpack_uint4_bf16(xv[tid], xf);
        float ss = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) ss = fmaf(xf[j], xf[j], ss);
        ss = warp_reduce_sum(ss);
        if (lane == 0) smem_red[warp_id] = ss;
        __syncthreads();

        if (warp_id == 0) {
            float val = (lane < 8) ? smem_red[lane] : 0.0f;
            val = warp_reduce_sum(val);
            if (lane == 0) smem_red[0] = rsqrtf(val / 2048.0f + eps);
        }
        __syncthreads();
        float inv_rms = smem_red[0];

        float nf[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) nf[j] = xf[j] * inv_rms * wf[j];

        sm_x[m * 256 + x_off] = make_uint4(
            pack_f32_to_h2(nf[0], nf[4]), pack_f32_to_h2(nf[1], nf[5]),
            pack_f32_to_h2(nf[2], nf[6]), pack_f32_to_h2(nf[3], nf[7])
        );
        float sx = (nf[0] + nf[1]) + (nf[2] + nf[3]) + (nf[4] + nf[5]) + (nf[6] + nf[7]);
        sx += __shfl_xor_sync(0xffffffffu, sx, 1);
        sx += __shfl_xor_sync(0xffffffffu, sx, 2);
        if (p_idx == 0) sm_sx[m * 64 + sx_off] = sx;
        __syncthreads();
    }

    int rows_per_blk = (inter + gridDim.x - 1) / gridDim.x;
    int r0 = blockIdx.x * rows_per_blk;
    int r1 = r0 + rows_per_blk;
    if (r1 > inter) r1 = inter;

    int g0 = lane >> 2;
    int g1 = (lane + 32) >> 2;

    for (int r = r0 + warp_id; r < r1; r += 8) {
        const uint4* qw1_r = (const uint4*)(qweight_w13 + (long long)r * 256);
        const unsigned short* sc1_r = scales_w13 + (long long)r * 16;
        const unsigned short* zr1_r = zeros_w13 + (long long)r * 16;

        const uint4* qw3_r = (const uint4*)(qweight_w13 + (long long)(inter + r) * 256);
        const unsigned short* sc3_r = scales_w13 + (long long)(inter + r) * 16;
        const unsigned short* zr3_r = zeros_w13 + (long long)(inter + r) * 16;

        uint4 q1_0 = __ldg(qw1_r + lane), q1_1 = __ldg(qw1_r + lane + 32);
        uint4 q3_0 = __ldg(qw3_r + lane), q3_1 = __ldg(qw3_r + lane + 32);
        float s1_0 = bf16_to_f32(__ldg(sc1_r + g0)), z1_0 = bf16_to_f32(__ldg(zr1_r + g0));
        float s1_1 = bf16_to_f32(__ldg(sc1_r + g1)), z1_1 = bf16_to_f32(__ldg(zr1_r + g1));
        float s3_0 = bf16_to_f32(__ldg(sc3_r + g0)), z3_0 = bf16_to_f32(__ldg(zr3_r + g0));
        float s3_1 = bf16_to_f32(__ldg(sc3_r + g1)), z3_1 = bf16_to_f32(__ldg(zr3_r + g1));

        unsigned int gh0[BM], uh0[BM], gh1[BM], uh1[BM];
        #pragma unroll
        for (int m = 0; m < BM; ++m) { gh0[m] = 0u; uh0[m] = 0u; gh1[m] = 0u; uh1[m] = 0u; }

        unsigned int w10[4] = {q1_0.x, q1_0.y, q1_0.z, q1_0.w};
        unsigned int w30[4] = {q3_0.x, q3_0.y, q3_0.z, q3_0.w};
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            unsigned int g04, g15, g26, g37, u04, u15, u26, u37;
            unpack_word8_lop3_h2(w10[p], g04, g15, g26, g37);
            unpack_word8_lop3_h2(w30[p], u04, u15, u26, u37);
            int sidx = p * 32 + lane;
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
                uint4 xm = sm_x[m * 256 + sidx];
                gh0[m] = fma_q4_xh2(g04, g15, g26, g37, xm, gh0[m]);
                uh0[m] = fma_q4_xh2(u04, u15, u26, u37, xm, uh0[m]);
            }
        }

        unsigned int w11[4] = {q1_1.x, q1_1.y, q1_1.z, q1_1.w};
        unsigned int w31[4] = {q3_1.x, q3_1.y, q3_1.z, q3_1.w};
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            unsigned int g04, g15, g26, g37, u04, u15, u26, u37;
            unpack_word8_lop3_h2(w11[p], g04, g15, g26, g37);
            unpack_word8_lop3_h2(w31[p], u04, u15, u26, u37);
            int sidx = (4 + p) * 32 + lane;
            #pragma unroll
            for (int m = 0; m < BM; ++m) {
                uint4 xm = sm_x[m * 256 + sidx];
                gh1[m] = fma_q4_xh2(g04, g15, g26, g37, xm, gh1[m]);
                uh1[m] = fma_q4_xh2(u04, u15, u26, u37, xm, uh1[m]);
            }
        }

        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            const float* sxm = sm_sx + m * 64;
            float sx0 = sxm[lane], sx1 = sxm[32 + lane];
            float g_acc = s1_0 * fmaf(8.0f - z1_0, sx0, h2_sum_to_f32(gh0[m]));
            g_acc = fmaf(s1_1, fmaf(8.0f - z1_1, sx1, h2_sum_to_f32(gh1[m])), g_acc);
            float u_acc = s3_0 * fmaf(8.0f - z3_0, sx0, h2_sum_to_f32(uh0[m]));
            u_acc = fmaf(s3_1, fmaf(8.0f - z3_1, sx1, h2_sum_to_f32(uh1[m])), u_acc);

            g_acc = warp_reduce_sum(g_acc);
            u_acc = warp_reduce_sum(u_acc);
            if (lane == 0) {
                float y = (use_poly ? poly_silu(g_acc) : exact_silu(g_acc)) * u_acc;
                out[(long long)m * inter + r] = f32_to_bf16(y);
            }
        }
    }
}

extern "C" __global__ void fused_norm_w1w3_swiglu_w4a16_m1_kernel(
    const unsigned short* __restrict__ x, const unsigned short* __restrict__ nw,
    const unsigned int* __restrict__ qw, const unsigned short* __restrict__ sc,
    const unsigned short* __restrict__ zr, unsigned short* __restrict__ out,
    int inter, float eps, int use_poly
) { fused_norm_w1w3_swiglu_w4a16_impl<1>(x, nw, qw, sc, zr, out, inter, eps, use_poly); }

extern "C" __global__ void fused_norm_w1w3_swiglu_w4a16_m4_kernel(
    const unsigned short* __restrict__ x, const unsigned short* __restrict__ nw,
    const unsigned int* __restrict__ qw, const unsigned short* __restrict__ sc,
    const unsigned short* __restrict__ zr, unsigned short* __restrict__ out,
    int inter, float eps, int use_poly
) { fused_norm_w1w3_swiglu_w4a16_impl<4>(x, nw, qw, sc, zr, out, inter, eps, use_poly); }

extern "C" __global__ void fused_norm_w1w3_swiglu_w4a16_m5_kernel(
    const unsigned short* __restrict__ x, const unsigned short* __restrict__ nw,
    const unsigned int* __restrict__ qw, const unsigned short* __restrict__ sc,
    const unsigned short* __restrict__ zr, unsigned short* __restrict__ out,
    int inter, float eps, int use_poly
) { fused_norm_w1w3_swiglu_w4a16_impl<5>(x, nw, qw, sc, zr, out, inter, eps, use_poly); }

// General B in 2..8 zero-spill fallback (no local-memory array!)
extern "C" __global__ void fused_norm_w1w3_swiglu_w4a16_m_kernel(
    const unsigned short* __restrict__ x,
    const unsigned short* __restrict__ norm_w,
    const unsigned int* __restrict__ qweight_w13,
    const unsigned short* __restrict__ scales_w13,
    const unsigned short* __restrict__ zeros_w13,
    unsigned short* __restrict__ out,
    int B,
    int inter,
    float eps,
    int use_poly
) {
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    __shared__ float smem_red[8];
    extern __shared__ unsigned char smem_raw[];
    uint4* sm_x = (uint4*)smem_raw;
    float* sm_sx = (float*)(smem_raw + (size_t)B * 256 * 16);

    const uint4* nw = (const uint4*)norm_w;
    float wf[8];
    unpack_uint4_bf16(nw[tid], wf);

    int i_idx = tid >> 2;
    int p_idx = tid & 3;
    int ch = i_idx >> 5;
    int l = i_idx & 31;
    int x_off = (ch * 4 + p_idx) * 32 + l;
    int sx_off = ch * 32 + l;

    for (int m = 0; m < B; ++m) {
        const uint4* xv = (const uint4*)(x + (long long)m * 2048);
        float xf[8];
        unpack_uint4_bf16(xv[tid], xf);
        float ss = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) ss = fmaf(xf[j], xf[j], ss);
        ss = warp_reduce_sum(ss);
        if (lane == 0) smem_red[warp_id] = ss;
        __syncthreads();

        if (warp_id == 0) {
            float val = (lane < 8) ? smem_red[lane] : 0.0f;
            val = warp_reduce_sum(val);
            if (lane == 0) smem_red[0] = rsqrtf(val / 2048.0f + eps);
        }
        __syncthreads();
        float inv_rms = smem_red[0];

        float nf[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) nf[j] = xf[j] * inv_rms * wf[j];

        sm_x[m * 256 + x_off] = make_uint4(
            pack_f32_to_h2(nf[0], nf[4]), pack_f32_to_h2(nf[1], nf[5]),
            pack_f32_to_h2(nf[2], nf[6]), pack_f32_to_h2(nf[3], nf[7])
        );
        float sx = (nf[0] + nf[1]) + (nf[2] + nf[3]) + (nf[4] + nf[5]) + (nf[6] + nf[7]);
        sx += __shfl_xor_sync(0xffffffffu, sx, 1);
        sx += __shfl_xor_sync(0xffffffffu, sx, 2);
        if (p_idx == 0) sm_sx[m * 64 + sx_off] = sx;
        __syncthreads();
    }

    int rows_per_blk = (inter + gridDim.x - 1) / gridDim.x;
    int r0 = blockIdx.x * rows_per_blk;
    int r1 = r0 + rows_per_blk;
    if (r1 > inter) r1 = inter;

    int g0 = lane >> 2;
    int g1 = (lane + 32) >> 2;

    for (int r = r0 + warp_id; r < r1; r += 8) {
        const uint4* qw1_r = (const uint4*)(qweight_w13 + (long long)r * 256);
        const unsigned short* sc1_r = scales_w13 + (long long)r * 16;
        const unsigned short* zr1_r = zeros_w13 + (long long)r * 16;

        const uint4* qw3_r = (const uint4*)(qweight_w13 + (long long)(inter + r) * 256);
        const unsigned short* sc3_r = scales_w13 + (long long)(inter + r) * 16;
        const unsigned short* zr3_r = zeros_w13 + (long long)(inter + r) * 16;

        uint4 q1_0 = __ldg(qw1_r + lane), q1_1 = __ldg(qw1_r + lane + 32);
        uint4 q3_0 = __ldg(qw3_r + lane), q3_1 = __ldg(qw3_r + lane + 32);
        float s1_0 = bf16_to_f32(__ldg(sc1_r + g0)), z1_0 = bf16_to_f32(__ldg(zr1_r + g0));
        float s1_1 = bf16_to_f32(__ldg(sc1_r + g1)), z1_1 = bf16_to_f32(__ldg(zr1_r + g1));
        float s3_0 = bf16_to_f32(__ldg(sc3_r + g0)), z3_0 = bf16_to_f32(__ldg(zr3_r + g0));
        float s3_1 = bf16_to_f32(__ldg(sc3_r + g1)), z3_1 = bf16_to_f32(__ldg(zr3_r + g1));

        for (int m = 0; m < B; ++m) {
            const uint4* xm = sm_x + m * 256;
            const float* sxm = sm_sx + m * 64;
            uint4 x00 = xm[0 * 32 + lane], x01 = xm[1 * 32 + lane];
            uint4 x02 = xm[2 * 32 + lane], x03 = xm[3 * 32 + lane];
            uint4 x10 = xm[4 * 32 + lane], x11 = xm[5 * 32 + lane];
            uint4 x12 = xm[6 * 32 + lane], x13 = xm[7 * 32 + lane];
            float sx0 = sxm[lane], sx1 = sxm[32 + lane];

            unsigned int gh0 = 0u;
            gh0 = dot_word8_lop3_h2(q1_0.x, x00, gh0);
            gh0 = dot_word8_lop3_h2(q1_0.y, x01, gh0);
            gh0 = dot_word8_lop3_h2(q1_0.z, x02, gh0);
            gh0 = dot_word8_lop3_h2(q1_0.w, x03, gh0);
            float g_acc = s1_0 * fmaf(8.0f - z1_0, sx0, h2_sum_to_f32(gh0));

            unsigned int gh1 = 0u;
            gh1 = dot_word8_lop3_h2(q1_1.x, x10, gh1);
            gh1 = dot_word8_lop3_h2(q1_1.y, x11, gh1);
            gh1 = dot_word8_lop3_h2(q1_1.z, x12, gh1);
            gh1 = dot_word8_lop3_h2(q1_1.w, x13, gh1);
            g_acc = fmaf(s1_1, fmaf(8.0f - z1_1, sx1, h2_sum_to_f32(gh1)), g_acc);

            unsigned int uh0 = 0u;
            uh0 = dot_word8_lop3_h2(q3_0.x, x00, uh0);
            uh0 = dot_word8_lop3_h2(q3_0.y, x01, uh0);
            uh0 = dot_word8_lop3_h2(q3_0.z, x02, uh0);
            uh0 = dot_word8_lop3_h2(q3_0.w, x03, uh0);
            float u_acc = s3_0 * fmaf(8.0f - z3_0, sx0, h2_sum_to_f32(uh0));

            unsigned int uh1 = 0u;
            uh1 = dot_word8_lop3_h2(q3_1.x, x10, uh1);
            uh1 = dot_word8_lop3_h2(q3_1.y, x11, uh1);
            uh1 = dot_word8_lop3_h2(q3_1.z, x12, uh1);
            uh1 = dot_word8_lop3_h2(q3_1.w, x13, uh1);
            u_acc = fmaf(s3_1, fmaf(8.0f - z3_1, sx1, h2_sum_to_f32(uh1)), u_acc);

            g_acc = warp_reduce_sum(g_acc);
            u_acc = warp_reduce_sum(u_acc);
            if (lane == 0) {
                float y = (use_poly ? poly_silu(g_acc) : exact_silu(g_acc)) * u_acc;
                out[(long long)m * inter + r] = f32_to_bf16(y);
            }
        }
    }
}

// ============================================================================
// 17. Wave 5A: Pure B=1 Launch-Elimination Fusions (1-block D=2048 epilogues)
// ============================================================================
// Single 1-block (256 threads, 8 elements/thread) epilogue for ktransposed_sparse_w2:
//   1. Reduces partial_out[0..split_k-1, 0..2047] in registers
//   2. Computes post-FFN Sandwich RMSNorm(y, post_norm_w, eps) + residual -> stores out
//   3. Optionally computes next-layer RMSNorm(out, next_norm_w, eps) -> stores x_next_norm_out
//   4. Optionally self-resets active_count[0] = 0!
extern "C" __global__ void ktransposed_sparse_w2_sandwich_epilogue_kernel(
    const float* __restrict__ partial_out,           // (14, 2048) FP32
    const unsigned short* __restrict__ residual,     // (1, 2048) BF16
    const unsigned short* __restrict__ post_norm_w,  // (2048,) BF16
    const unsigned short* __restrict__ next_norm_w,  // optional (2048,) BF16 (may be NULL)
    unsigned short* __restrict__ out,                // (1, 2048) BF16 (updated residual)
    unsigned short* __restrict__ x_next_norm_out,    // optional (1, 2048) BF16 (may be NULL)
    int* __restrict__ active_count,                  // (1,) int32
    int split_k,
    float eps,
    int self_reset_count
) {
    int tid = threadIdx.x;     // 0..255
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int col_base = tid << 3;   // 8 consecutive cols

    __shared__ float smem[8];

    // 1. Reduce Split-K partial sums into 8 FP32 registers
    float yf[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (int s = 0; s < split_k; ++s) {
        const float* pr = partial_out + (long long)s * 2048 + col_base;
        #pragma unroll
        for (int j = 0; j < 8; ++j) yf[j] += pr[j];
    }

    // Round W2 output to BF16 before Sandwich RMSNorm? Keep exact FP32 (or BF16-matched)
    // Wait: using bf16_to_f32(f32_to_bf16(yf[j])) matches unfused W2->BF16->sandwich_norm bit-for-bit!
    float ss = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        yf[j] = bf16_to_f32(f32_to_bf16(yf[j]));
        ss = fmaf(yf[j], yf[j], ss);
    }
    ss = warp_reduce_sum(ss);
    if (lane == 0) smem[warp_id] = ss;
    __syncthreads();

    if (warp_id == 0) {
        float val = (lane < 8) ? smem[lane] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane == 0) smem[0] = rsqrtf(val / 2048.0f + eps);
    }
    __syncthreads();
    float inv_rms = smem[0];

    // 2. Sandwich norm + residual add -> store out
    float pw[8], rf[8], res_new[8];
    unpack_uint4_bf16(((const uint4*)post_norm_w)[tid], pw);
    unpack_uint4_bf16(((const uint4*)residual)[tid], rf);
    #pragma unroll
    for (int j = 0; j < 8; ++j) res_new[j] = fmaf(yf[j] * inv_rms, pw[j], rf[j]);
    uint4 out_u4 = pack_uint4_bf16(res_new);
    ((uint4*)out)[tid] = out_u4;

    // 3. Optional fused next-layer pre-op RMSNorm
    if (next_norm_w != 0 && x_next_norm_out != 0) {
        float r_bf16[8];
        unpack_uint4_bf16(out_u4, r_bf16);
        float ss2 = 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) ss2 = fmaf(r_bf16[j], r_bf16[j], ss2);
        ss2 = warp_reduce_sum(ss2);
        if (lane == 0) smem[warp_id] = ss2;
        __syncthreads();

        if (warp_id == 0) {
            float val = (lane < 8) ? smem[lane] : 0.0f;
            val = warp_reduce_sum(val);
            if (lane == 0) smem[0] = rsqrtf(val / 2048.0f + eps);
        }
        __syncthreads();
        float inv_rms2 = smem[0];

        float nw[8], xn[8];
        unpack_uint4_bf16(((const uint4*)next_norm_w)[tid], nw);
        #pragma unroll
        for (int j = 0; j < 8; ++j) xn[j] = r_bf16[j] * inv_rms2 * nw[j];
        ((uint4*)x_next_norm_out)[tid] = pack_uint4_bf16(xn);
    }

    // 4. Optional self-reset of active_count[0] = 0
    if (self_reset_count && tid == 0 && active_count != 0) {
        active_count[0] = 0;
    }
}

// Single 1-block (256 threads) fusion of sandwich_norm_residual_bf16 + next rmsnorm_bf16 for B=1, D=2048!
extern "C" __global__ void fused_sandwich_res_prenorm_bf16_kernel(
    const unsigned short* __restrict__ op_out,       // (1, 2048) BF16
    const unsigned short* __restrict__ residual,     // (1, 2048) BF16
    const unsigned short* __restrict__ post_norm_w,  // (2048,) BF16
    const unsigned short* __restrict__ next_norm_w,  // (2048,) BF16
    unsigned short* __restrict__ out_residual,       // (1, 2048) BF16
    unsigned short* __restrict__ out_norm,           // (1, 2048) BF16
    float eps
) {
    int tid = threadIdx.x;     // 0..255
    int warp_id = tid >> 5;
    int lane = tid & 31;

    __shared__ float smem[8];

    float xf[8];
    unpack_uint4_bf16(((const uint4*)op_out)[tid], xf);
    float ss = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) ss = fmaf(xf[j], xf[j], ss);
    ss = warp_reduce_sum(ss);
    if (lane == 0) smem[warp_id] = ss;
    __syncthreads();

    if (warp_id == 0) {
        float val = (lane < 8) ? smem[lane] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane == 0) smem[0] = rsqrtf(val / 2048.0f + eps);
    }
    __syncthreads();
    float inv_rms = smem[0];

    float pw[8], rf[8], res_new[8];
    unpack_uint4_bf16(((const uint4*)post_norm_w)[tid], pw);
    unpack_uint4_bf16(((const uint4*)residual)[tid], rf);
    #pragma unroll
    for (int j = 0; j < 8; ++j) res_new[j] = fmaf(xf[j] * inv_rms, pw[j], rf[j]);
    uint4 out_u4 = pack_uint4_bf16(res_new);
    ((uint4*)out_residual)[tid] = out_u4;

    float r_bf16[8];
    unpack_uint4_bf16(out_u4, r_bf16);
    float ss2 = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) ss2 = fmaf(r_bf16[j], r_bf16[j], ss2);
    ss2 = warp_reduce_sum(ss2);
    if (lane == 0) smem[warp_id] = ss2;
    __syncthreads();

    if (warp_id == 0) {
        float val = (lane < 8) ? smem[lane] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane == 0) smem[0] = rsqrtf(val / 2048.0f + eps);
    }
    __syncthreads();
    float inv_rms2 = smem[0];

    float nw[8], xn[8];
    unpack_uint4_bf16(((const uint4*)next_norm_w)[tid], nw);
    #pragma unroll
    for (int j = 0; j < 8; ++j) xn[j] = r_bf16[j] * inv_rms2 * nw[j];
    ((uint4*)out_norm)[tid] = pack_uint4_bf16(xn);
}

// ============================================================================
// 18. Wave 6 Alien-Tech: Native In-Register INT8 Group-128 Quantization (W4A8)
// ============================================================================
__device__ __forceinline__ int dp4a_s32(int a, int b, int c) {
    int d;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

__device__ __forceinline__ int quant_i8_clamp(float v, float inv_scale) {
    int q = __float2int_rn(v * inv_scale);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    return q;
}

__device__ __forceinline__ unsigned int pack_4_i8(int a, int b, int c, int d) {
    return ((unsigned int)(a & 0xFF))
         | (((unsigned int)(b & 0xFF)) << 8)
         | (((unsigned int)(c & 0xFF)) << 16)
         | (((unsigned int)(d & 0xFF)) << 24);
}

// Fused RMSNorm + INT8 Group-128 Quantization for K == 2048 (grid=(B,), block=(256,))
// 8 elems/thread -> 16 threads = 1 half-warp = 1 exact group-128! ZERO extra pass!
extern "C" __global__ void rmsnorm_quant_int8_g128_k2048_kernel(
    const unsigned short* __restrict__ x,          // (B, 2048) BF16
    const unsigned short* __restrict__ norm_w,     // (2048,) BF16
    int* __restrict__ out_q8,                      // (B, 512) int32 (even/odd pairs)
    float* __restrict__ out_scales,                // (B, 16) FP32
    int* __restrict__ out_sums,                    // (B, 16) int32
    float eps
) {
    int b = blockIdx.x;
    int tid = threadIdx.x;     // 0..255
    int warp_id = tid >> 5;
    int lane = tid & 31;

    __shared__ float smem[8];

    const uint4* xv = (const uint4*)(x + (long long)b * 2048);
    const uint4* nw = (const uint4*)norm_w;

    float xf[8];
    unpack_uint4_bf16(xv[tid], xf);
    float ss = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) ss = fmaf(xf[j], xf[j], ss);
    ss = warp_reduce_sum(ss);
    if (lane == 0) smem[warp_id] = ss;
    __syncthreads();

    if (warp_id == 0) {
        float val = (lane < 8) ? smem[lane] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane == 0) smem[0] = rsqrtf(val / 2048.0f + eps);
    }
    __syncthreads();
    float inv_rms = smem[0];

    float wf[8], nf[8];
    unpack_uint4_bf16(nw[tid], wf);
    float amax = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        nf[j] = xf[j] * inv_rms * wf[j];
        amax = fmaxf(amax, fabsf(nf[j]));
    }

    // Half-warp (16 lanes) amax reduction -> group-128 amax in 4 shuffles!
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));

    float scale = (amax > 1e-8f) ? (amax / 127.0f) : 0.0f;
    float inv_scale = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;

    int q[8];
    int lsum = 0;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        q[j] = quant_i8_clamp(nf[j], inv_scale);
        lsum += q[j];
    }

    // Half-warp (16 lanes) sum_qx reduction in 4 shuffles!
    lsum += __shfl_xor_sync(0xffffffffu, lsum, 1);
    lsum += __shfl_xor_sync(0xffffffffu, lsum, 2);
    lsum += __shfl_xor_sync(0xffffffffu, lsum, 4);
    lsum += __shfl_xor_sync(0xffffffffu, lsum, 8);

    unsigned int w0 = pack_4_i8(q[0], q[2], q[4], q[6]);
    unsigned int w1 = pack_4_i8(q[1], q[3], q[5], q[7]);
    ((uint2*)out_q8)[(long long)b * 256 + tid] = make_uint2(w0, w1);

    if ((tid & 15) == 0) {
        int g = tid >> 4;  // 0..15
        out_scales[(long long)b * 16 + g] = scale;
        out_sums[(long long)b * 16 + g] = lsum;
    }
}

// Standalone INT8 Group-128 Quantization & Even/Odd Packing for arbitrary K % 128 == 0
// Grid=(B * (K // 128),), block=(128,) -> 1 thread per element, 1 group-128 per block (~2.5 us!)
extern "C" __global__ void quant_int8_g128_pack_bf16_kernel(
    const unsigned short* __restrict__ x,          // (B, K) BF16
    int* __restrict__ out_q8,                      // (B, K//4) int32
    float* __restrict__ out_scales,                // (B, K//128) FP32
    int* __restrict__ out_sums                     // (B, K//128) int32
) {
    int blk = blockIdx.x;      // global group-128 index
    int tid = threadIdx.x;     // 0..127
    int warp_id = tid >> 5;
    int lane = tid & 31;

    float v = bf16_to_f32(x[(long long)blk * 128 + tid]);
    float amax = warp_reduce_max(fabsf(v));

    __shared__ float sm_max[4];
    __shared__ int sm_sum[4];
    __shared__ signed char sm_q[128];

    if (lane == 0) sm_max[warp_id] = amax;
    __syncthreads();

    if (warp_id == 0) {
        float m = (lane < 4) ? sm_max[lane] : 0.0f;
        m = fmaxf(m, __shfl_down_sync(0xffffffffu, m, 2));
        m = fmaxf(m, __shfl_down_sync(0xffffffffu, m, 1));
        if (lane == 0) sm_max[0] = m;
    }
    __syncthreads();

    float g_amax = sm_max[0];
    float scale = (g_amax > 1e-8f) ? (g_amax / 127.0f) : 0.0f;
    float inv_scale = (g_amax > 1e-8f) ? (127.0f / g_amax) : 0.0f;

    int q = quant_i8_clamp(v, inv_scale);
    sm_q[tid] = (signed char)q;

    int wsum = q;
    wsum += __shfl_down_sync(0xffffffffu, wsum, 16);
    wsum += __shfl_down_sync(0xffffffffu, wsum, 8);
    wsum += __shfl_down_sync(0xffffffffu, wsum, 4);
    wsum += __shfl_down_sync(0xffffffffu, wsum, 2);
    wsum += __shfl_down_sync(0xffffffffu, wsum, 1);
    if (lane == 0) sm_sum[warp_id] = wsum;
    __syncthreads();

    if (tid == 0) {
        out_scales[blk] = scale;
        out_sums[blk] = (sm_sum[0] + sm_sum[1]) + (sm_sum[2] + sm_sum[3]);
    }
    if (tid < 16) {
        int base = tid * 8;
        unsigned int w0 = pack_4_i8(sm_q[base + 0], sm_q[base + 2], sm_q[base + 4], sm_q[base + 6]);
        unsigned int w1 = pack_4_i8(sm_q[base + 1], sm_q[base + 3], sm_q[base + 5], sm_q[base + 7]);
        ((uint2*)out_q8)[(long long)blk * 16 + tid] = make_uint2(w0, w1);
    }
}

// ============================================================================
// 19. Wave 6 Alien-Tech: 1-Cycle Hardware __dp4a W4A8 GEMV (B=1 & 2<=B<=8)
// ============================================================================
// Stages ALL BM rows of INT8 x_q8 + x_scales + x_sums in dynamic smem!
// For W2 B=5 (K=7680): 5 * 8160 B = 40.8 KB (< 48 KB!) -> 100% smem-resident!
// Reads & unpacks qweight ONCE for all BM tokens, 0-ULP bit-exact B=5 vs 5x B=1!
template <int BM>
__device__ __forceinline__ void w4a8_dp4a_gemv_impl(
    const int* __restrict__ x_q8,                  // (BM, K//4) int32
    const float* __restrict__ x_scales,            // (BM, K//128) FP32
    const int* __restrict__ x_sums,                // (BM, K//128) int32
    const unsigned int* __restrict__ qweight,      // (N, K//8) int32
    const unsigned short* __restrict__ scales,     // (N, K//128) BF16
    const unsigned short* __restrict__ zeros,      // (N, K//128) BF16
    unsigned short* __restrict__ out,              // (BM, N) BF16
    int N,
    int K
) {
    int tid = threadIdx.x;     // 0..255 (8 warps)
    int warp_id = tid >> 5;
    int lane = tid & 31;

    int k_vec32 = K >> 5;      // 64 for K=2048, 240 for K=7680
    int k_words = K >> 3;      // 256 for K=2048, 960 for K=7680
    int k_u4_x  = K >> 4;      // number of uint4s per x_q8 row (128 for 2048, 480 for 7680)
    int num_groups = K >> 7;   // 16 for K=2048, 60 for K=7680

    extern __shared__ unsigned char smem_raw[];
    uint4* sm_xq8 = (uint4*)smem_raw;
    size_t xq8_bytes = (size_t)BM * k_u4_x * 16;
    float* sm_xsc = (float*)(smem_raw + xq8_bytes);
    size_t xsc_bytes = (size_t)BM * num_groups * 4;
    int* sm_xsum = (int*)(smem_raw + xq8_bytes + xsc_bytes);

    // Cooperatively load all BM rows of x_q8, x_scales, x_sums into smem
    int total_xu4 = BM * k_u4_x;
    const uint4* xq8_u4 = (const uint4*)x_q8;
    for (int idx = tid; idx < total_xu4; idx += 256) {
        sm_xq8[idx] = xq8_u4[idx];
    }
    int total_g = BM * num_groups;
    for (int idx = tid; idx < total_g; idx += 256) {
        sm_xsc[idx] = x_scales[idx];
        sm_xsum[idx] = x_sums[idx];
    }
    __syncthreads();

    int rows_per_blk = (N + gridDim.x - 1) / gridDim.x;
    int r0 = blockIdx.x * rows_per_blk;
    int r1 = r0 + rows_per_blk;
    if (r1 > N) r1 = N;

    for (int n = r0 + warp_id; n < r1; n += 8) {
        const uint4* qwr = (const uint4*)(qweight + (long long)n * k_words);
        const unsigned short* scr = scales + (long long)n * num_groups;
        const unsigned short* zrr = zeros + (long long)n * num_groups;

        float facc[BM];
        #pragma unroll
        for (int m = 0; m < BM; ++m) facc[m] = 0.0f;

        for (int i_base = 0; i_base < k_vec32; i_base += 32) {
            int i = i_base + lane;
            bool valid = (i < k_vec32);
            int w0e = 0, w0o = 0, w1e = 0, w1o = 0, w2e = 0, w2o = 0, w3e = 0, w3o = 0;
            int g = i >> 2;
            float sw = 0.0f, zw = 0.0f;
            if (valid) {
                uint4 qw = __ldg(qwr + i);
                w0e = (int)(qw.x & 0x0F0F0F0Fu); w0o = (int)((qw.x >> 4) & 0x0F0F0F0Fu);
                w1e = (int)(qw.y & 0x0F0F0F0Fu); w1o = (int)((qw.y >> 4) & 0x0F0F0F0Fu);
                w2e = (int)(qw.z & 0x0F0F0F0Fu); w2o = (int)((qw.z >> 4) & 0x0F0F0F0Fu);
                w3e = (int)(qw.w & 0x0F0F0F0Fu); w3o = (int)((qw.w >> 4) & 0x0F0F0F0Fu);
                if ((lane & 3) == 0) {
                    sw = bf16_to_f32(__ldg(scr + g));
                    zw = bf16_to_f32(__ldg(zrr + g));
                }
            }

            #pragma unroll
            for (int m = 0; m < BM; ++m) {
                int acc_i32 = 0;
                if (valid) {
                    uint4 x0 = sm_xq8[m * k_u4_x + (i << 1) + 0];
                    uint4 x1 = sm_xq8[m * k_u4_x + (i << 1) + 1];
                    acc_i32 = dp4a_s32(w0e, (int)x0.x, acc_i32);
                    acc_i32 = dp4a_s32(w0o, (int)x0.y, acc_i32);
                    acc_i32 = dp4a_s32(w1e, (int)x0.z, acc_i32);
                    acc_i32 = dp4a_s32(w1o, (int)x0.w, acc_i32);
                    acc_i32 = dp4a_s32(w2e, (int)x1.x, acc_i32);
                    acc_i32 = dp4a_s32(w2o, (int)x1.y, acc_i32);
                    acc_i32 = dp4a_s32(w3e, (int)x1.z, acc_i32);
                    acc_i32 = dp4a_s32(w3o, (int)x1.w, acc_i32);
                }

                // Exact integer group-128 reduction across 4 lanes (ALL 32 lanes active!)
                acc_i32 += __shfl_down_sync(0xffffffffu, acc_i32, 2);
                acc_i32 += __shfl_down_sync(0xffffffffu, acc_i32, 1);
                if (valid && (lane & 3) == 0) {
                    float sx = sm_xsc[m * num_groups + g];
                    int sum_qx = sm_xsum[m * num_groups + g];
                    facc[m] = fmaf(sw * sx, (float)acc_i32 - zw * (float)sum_qx, facc[m]);
                }
            }
        }

        #pragma unroll
        for (int m = 0; m < BM; ++m) {
            float v = warp_reduce_sum(facc[m]);
            if (lane == 0) {
                out[(long long)m * N + n] = f32_to_bf16(v);
            }
        }
    }
}

extern "C" __global__ void w4a8_dp4a_gemv_m1_kernel(
    const int* __restrict__ xq, const float* __restrict__ xsc, const int* __restrict__ xsm,
    const unsigned int* __restrict__ qw, const unsigned short* __restrict__ sc,
    const unsigned short* __restrict__ zr, unsigned short* __restrict__ out, int N, int K
) { w4a8_dp4a_gemv_impl<1>(xq, xsc, xsm, qw, sc, zr, out, N, K); }

extern "C" __global__ void w4a8_dp4a_gemv_m2_kernel(
    const int* __restrict__ xq, const float* __restrict__ xsc, const int* __restrict__ xsm,
    const unsigned int* __restrict__ qw, const unsigned short* __restrict__ sc,
    const unsigned short* __restrict__ zr, unsigned short* __restrict__ out, int N, int K
) { w4a8_dp4a_gemv_impl<2>(xq, xsc, xsm, qw, sc, zr, out, N, K); }

extern "C" __global__ void w4a8_dp4a_gemv_m3_kernel(
    const int* __restrict__ xq, const float* __restrict__ xsc, const int* __restrict__ xsm,
    const unsigned int* __restrict__ qw, const unsigned short* __restrict__ sc,
    const unsigned short* __restrict__ zr, unsigned short* __restrict__ out, int N, int K
) { w4a8_dp4a_gemv_impl<3>(xq, xsc, xsm, qw, sc, zr, out, N, K); }

extern "C" __global__ void w4a8_dp4a_gemv_m4_kernel(
    const int* __restrict__ xq, const float* __restrict__ xsc, const int* __restrict__ xsm,
    const unsigned int* __restrict__ qw, const unsigned short* __restrict__ sc,
    const unsigned short* __restrict__ zr, unsigned short* __restrict__ out, int N, int K
) { w4a8_dp4a_gemv_impl<4>(xq, xsc, xsm, qw, sc, zr, out, N, K); }

extern "C" __global__ void w4a8_dp4a_gemv_m5_kernel(
    const int* __restrict__ xq, const float* __restrict__ xsc, const int* __restrict__ xsm,
    const unsigned int* __restrict__ qw, const unsigned short* __restrict__ sc,
    const unsigned short* __restrict__ zr, unsigned short* __restrict__ out, int N, int K
) { w4a8_dp4a_gemv_impl<5>(xq, xsc, xsm, qw, sc, zr, out, N, K); }

extern "C" __global__ void w4a8_dp4a_gemv_m6_kernel(
    const int* __restrict__ xq, const float* __restrict__ xsc, const int* __restrict__ xsm,
    const unsigned int* __restrict__ qw, const unsigned short* __restrict__ sc,
    const unsigned short* __restrict__ zr, unsigned short* __restrict__ out, int N, int K
) { w4a8_dp4a_gemv_impl<6>(xq, xsc, xsm, qw, sc, zr, out, N, K); }

extern "C" __global__ void w4a8_dp4a_gemv_m7_kernel(
    const int* __restrict__ xq, const float* __restrict__ xsc, const int* __restrict__ xsm,
    const unsigned int* __restrict__ qw, const unsigned short* __restrict__ sc,
    const unsigned short* __restrict__ zr, unsigned short* __restrict__ out, int N, int K
) { w4a8_dp4a_gemv_impl<7>(xq, xsc, xsm, qw, sc, zr, out, N, K); }

extern "C" __global__ void w4a8_dp4a_gemv_m8_kernel(
    const int* __restrict__ xq, const float* __restrict__ xsc, const int* __restrict__ xsm,
    const unsigned int* __restrict__ qw, const unsigned short* __restrict__ sc,
    const unsigned short* __restrict__ zr, unsigned short* __restrict__ out, int N, int K
) { w4a8_dp4a_gemv_impl<8>(xq, xsc, xsm, qw, sc, zr, out, N, K); }

// ============================================================================
// 20. Wave 6 Alien-Tech: BitPlane 2-bit MSB Predict -> 2-bit LSB Refine + W3
// ============================================================================
// Permute 16-element chunk from even/odd x_q8 (4 int32s) -> 4-lane x_bp (4 int32s)
// x_bp[0] = [e0, e4, e8, e12], x_bp[1] = [e1, e5, e9, e13],
// x_bp[2] = [e2, e6, e10, e14], x_bp[3] = [e3, e7, e11, e15]
__device__ __forceinline__ void permute_xq8_to_bp4(
    uint4 q4,  // (e0, o0, e1, o1)
    int& bp0, int& bp1, int& bp2, int& bp3
) {
    unsigned int e0 = q4.x, o0 = q4.y, e1 = q4.z, o1 = q4.w;
    bp0 = (int)__byte_perm(e0, e1, 0x6420u);
    bp1 = (int)__byte_perm(o0, o1, 0x6420u);
    bp2 = (int)__byte_perm(e0, e1, 0x7531u);
    bp3 = (int)__byte_perm(o0, o1, 0x7531u);
}

__device__ __forceinline__ int dp4a_bp2_word(
    unsigned int w2,
    int bp0, int bp1, int bp2, int bp3,
    int acc
) {
    acc = dp4a_s32((int)(w2 & 0x03030303u),        bp0, acc);
    acc = dp4a_s32((int)((w2 >> 2) & 0x03030303u), bp1, acc);
    acc = dp4a_s32((int)((w2 >> 4) & 0x03030303u), bp2, acc);
    acc = dp4a_s32((int)((w2 >> 6) & 0x03030303u), bp3, acc);
    return acc;
}

// Stage 1: 2-bit MSB Predictive W1 (reads ONLY 3.93 MB = HALF of W1!)
extern "C" __global__ void bitplane_w1_msb2_predict_dp4a_kernel(
    const int* __restrict__ x_q8,                  // (1, 512) int32
    const float* __restrict__ x_scales,            // (1, 16) FP32
    const int* __restrict__ x_sums,                // (1, 16) int32
    const unsigned int* __restrict__ w1_hi_q2,     // (inter, 128) int32
    const unsigned short* __restrict__ scales_w1,  // (inter, 16) BF16
    const unsigned short* __restrict__ zeros_w1,   // (inter, 16) BF16
    int* __restrict__ active_ids,                  // (inter,) int32
    float* __restrict__ active_y_msb2,             // (inter,) FP32
    int* __restrict__ active_count,                // (1,) int32
    int inter,
    float gate_thresh,
    int use_poly
) {
    int tid = threadIdx.x;     // 0..255 (8 warps)
    int warp_id = tid >> 5;
    int lane = tid & 31;

    __shared__ int sm_bp[512];     // 2 KB
    __shared__ float sm_xsc[16];
    __shared__ int sm_xsum[16];

    if (tid < 128) {
        uint4 q4 = ((const uint4*)x_q8)[tid];
        int b0, b1, b2, b3;
        permute_xq8_to_bp4(q4, b0, b1, b2, b3);
        int base = tid << 2;
        sm_bp[base + 0] = b0;
        sm_bp[base + 1] = b1;
        sm_bp[base + 2] = b2;
        sm_bp[base + 3] = b3;
    }
    if (tid < 16) {
        sm_xsc[tid] = x_scales[tid];
        sm_xsum[tid] = x_sums[tid];
    }
    __syncthreads();

    // Each lane owns 1 uint4 of w1_hi_q2 = 4 uint32s = 64 weights = half a group-128!
    // Load lane's 16 int32s of sm_bp into registers ONCE before the row loop!
    int bp_base = lane << 4;
    int bp0  = sm_bp[bp_base + 0],  bp1  = sm_bp[bp_base + 1],  bp2  = sm_bp[bp_base + 2],  bp3  = sm_bp[bp_base + 3];
    int bp4  = sm_bp[bp_base + 4],  bp5  = sm_bp[bp_base + 5],  bp6  = sm_bp[bp_base + 6],  bp7  = sm_bp[bp_base + 7];
    int bp8  = sm_bp[bp_base + 8],  bp9  = sm_bp[bp_base + 9],  bp10 = sm_bp[bp_base + 10], bp11 = sm_bp[bp_base + 11];
    int bp12 = sm_bp[bp_base + 12], bp13 = sm_bp[bp_base + 13], bp14 = sm_bp[bp_base + 14], bp15 = sm_bp[bp_base + 15];

    int g = lane >> 1;  // 0..15 (2 consecutive lanes = 1 group-128)
    float sx = sm_xsc[g];
    int sum_qx = sm_xsum[g];

    int rows_per_blk = (inter + gridDim.x - 1) / gridDim.x;
    int r0 = blockIdx.x * rows_per_blk;
    int r1 = r0 + rows_per_blk;
    if (r1 > inter) r1 = inter;

    for (int r = r0 + warp_id; r < r1; r += 8) {
        const uint4* w_row = (const uint4*)(w1_hi_q2 + (long long)r * 128);
        uint4 wq = __ldg(w_row + lane);

        int acc_hi = 0;
        acc_hi = dp4a_bp2_word(wq.x, bp0,  bp1,  bp2,  bp3,  acc_hi);
        acc_hi = dp4a_bp2_word(wq.y, bp4,  bp5,  bp6,  bp7,  acc_hi);
        acc_hi = dp4a_bp2_word(wq.z, bp8,  bp9,  bp10, bp11, acc_hi);
        acc_hi = dp4a_bp2_word(wq.w, bp12, bp13, bp14, bp15, acc_hi);

        // Combine 2 lanes -> exact group-128 acc_hi on even lanes
        acc_hi += __shfl_down_sync(0xffffffffu, acc_hi, 1);

        float g_val = 0.0f;
        if ((lane & 1) == 0) {
            float sw = bf16_to_f32(__ldg(scales_w1 + (long long)r * 16 + g));
            float zw = bf16_to_f32(__ldg(zeros_w1 + (long long)r * 16 + g));
            g_val = sw * sx * fmaf(4.0f, (float)acc_hi, (1.5f - zw) * (float)sum_qx);
        }
        g_val = warp_reduce_sum(g_val);

        if (lane == 0) {
            float s_val = use_poly ? poly_silu(g_val) : exact_silu(g_val);
            if (fabsf(s_val) >= gate_thresh) {
                int idx = atomicAdd(active_count, 1);
                active_ids[idx] = r;
                active_y_msb2[idx] = g_val;
            }
        }
    }
}

// Stage 2: Single Fused Kernel — 2-bit LSB Bit-Exact W1 Refine + Conditional 4-bit W3 via __dp4a!
extern "C" __global__ void bitplane_w1_lsb2_refine_w3_dp4a_kernel(
    const int* __restrict__ x_q8,                  // (1, 512) int32
    const float* __restrict__ x_scales,            // (1, 16) FP32
    const int* __restrict__ x_sums,                // (1, 16) int32
    const int* __restrict__ active_ids,            // (inter,) int32
    const float* __restrict__ active_y_msb2,       // (inter,) FP32
    const int* __restrict__ active_count,          // (1,) int32
    const unsigned int* __restrict__ w1_lo_q2,     // (inter, 128) int32
    const unsigned short* __restrict__ scales_w1,  // (inter, 16) BF16
    const unsigned int* __restrict__ qweight_w3,   // (inter, 256) int32
    const unsigned short* __restrict__ scales_w3,  // (inter, 16) BF16
    const unsigned short* __restrict__ zeros_w3,   // (inter, 16) BF16
    unsigned short* __restrict__ active_act,       // (inter,) BF16
    int use_poly
) {
    int tid = threadIdx.x;     // 0..255 (8 warps)
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int warp_global = blockIdx.x * 8 + warp_id;
    int total_warps = gridDim.x * 8;

    int count = active_count[0];
    if (count <= 0) return;

    __shared__ uint4 sm_xq8[128];  // 2 KB
    __shared__ int sm_bp[512];     // 2 KB
    __shared__ float sm_xsc[16];
    __shared__ int sm_xsum[16];

    if (tid < 128) {
        uint4 q4 = ((const uint4*)x_q8)[tid];
        sm_xq8[tid] = q4;
        int b0, b1, b2, b3;
        permute_xq8_to_bp4(q4, b0, b1, b2, b3);
        int base = tid << 2;
        sm_bp[base + 0] = b0;
        sm_bp[base + 1] = b1;
        sm_bp[base + 2] = b2;
        sm_bp[base + 3] = b3;
    }
    if (tid < 16) {
        sm_xsc[tid] = x_scales[tid];
        sm_xsum[tid] = x_sums[tid];
    }
    __syncthreads();

    int g_bp = lane >> 1;   // 0..15 for W1 LSB-2 (2 lanes per group-128)
    int g_w3_0 = lane >> 2;
    int g_w3_1 = (lane + 32) >> 2;

    for (int j = warp_global; j < count; j += total_warps) {
        int row = active_ids[j];

        // 1) 2-bit LSB exact W1 refinement
        const uint4* wlo_r = (const uint4*)(w1_lo_q2 + (long long)row * 128);
        uint4 wlo = __ldg(wlo_r + lane);
        int bp_base = lane << 4;
        int acc_lo = 0;
        acc_lo = dp4a_bp2_word(wlo.x, sm_bp[bp_base + 0],  sm_bp[bp_base + 1],  sm_bp[bp_base + 2],  sm_bp[bp_base + 3],  acc_lo);
        acc_lo = dp4a_bp2_word(wlo.y, sm_bp[bp_base + 4],  sm_bp[bp_base + 5],  sm_bp[bp_base + 6],  sm_bp[bp_base + 7],  acc_lo);
        acc_lo = dp4a_bp2_word(wlo.z, sm_bp[bp_base + 8],  sm_bp[bp_base + 9],  sm_bp[bp_base + 10], sm_bp[bp_base + 11], acc_lo);
        acc_lo = dp4a_bp2_word(wlo.w, sm_bp[bp_base + 12], sm_bp[bp_base + 13], sm_bp[bp_base + 14], sm_bp[bp_base + 15], acc_lo);
        acc_lo += __shfl_down_sync(0xffffffffu, acc_lo, 1);

        float delta_w1 = 0.0f;
        if ((lane & 1) == 0) {
            float sw1 = bf16_to_f32(__ldg(scales_w1 + (long long)row * 16 + g_bp));
            delta_w1 = sw1 * sm_xsc[g_bp] * ((float)acc_lo - 1.5f * (float)sm_xsum[g_bp]);
        }
        delta_w1 = warp_reduce_sum(delta_w1);

        // 2) Conditional 4-bit W3 via __dp4a (2 uint4s per lane)
        const uint4* qw3_r = (const uint4*)(qweight_w3 + (long long)row * 256);
        uint4 q3_0 = __ldg(qw3_r + lane);
        uint4 q3_1 = __ldg(qw3_r + lane + 32);

        uint4 x00 = sm_xq8[(lane << 1) + 0], x01 = sm_xq8[(lane << 1) + 1];
        int a3_0 = 0;
        a3_0 = dp4a_s32((int)(q3_0.x & 0x0F0F0F0Fu),        (int)x00.x, a3_0);
        a3_0 = dp4a_s32((int)((q3_0.x >> 4) & 0x0F0F0F0Fu), (int)x00.y, a3_0);
        a3_0 = dp4a_s32((int)(q3_0.y & 0x0F0F0F0Fu),        (int)x00.z, a3_0);
        a3_0 = dp4a_s32((int)((q3_0.y >> 4) & 0x0F0F0F0Fu), (int)x00.w, a3_0);
        a3_0 = dp4a_s32((int)(q3_0.z & 0x0F0F0F0Fu),        (int)x01.x, a3_0);
        a3_0 = dp4a_s32((int)((q3_0.z >> 4) & 0x0F0F0F0Fu), (int)x01.y, a3_0);
        a3_0 = dp4a_s32((int)(q3_0.w & 0x0F0F0F0Fu),        (int)x01.z, a3_0);
        a3_0 = dp4a_s32((int)((q3_0.w >> 4) & 0x0F0F0F0Fu), (int)x01.w, a3_0);
        a3_0 += __shfl_down_sync(0xffffffffu, a3_0, 2);
        a3_0 += __shfl_down_sync(0xffffffffu, a3_0, 1);

        uint4 x10 = sm_xq8[((lane + 32) << 1) + 0], x11 = sm_xq8[((lane + 32) << 1) + 1];
        int a3_1 = 0;
        a3_1 = dp4a_s32((int)(q3_1.x & 0x0F0F0F0Fu),        (int)x10.x, a3_1);
        a3_1 = dp4a_s32((int)((q3_1.x >> 4) & 0x0F0F0F0Fu), (int)x10.y, a3_1);
        a3_1 = dp4a_s32((int)(q3_1.y & 0x0F0F0F0Fu),        (int)x10.z, a3_1);
        a3_1 = dp4a_s32((int)((q3_1.y >> 4) & 0x0F0F0F0Fu), (int)x10.w, a3_1);
        a3_1 = dp4a_s32((int)(q3_1.z & 0x0F0F0F0Fu),        (int)x11.x, a3_1);
        a3_1 = dp4a_s32((int)((q3_1.z >> 4) & 0x0F0F0F0Fu), (int)x11.y, a3_1);
        a3_1 = dp4a_s32((int)(q3_1.w & 0x0F0F0F0Fu),        (int)x11.z, a3_1);
        a3_1 = dp4a_s32((int)((q3_1.w >> 4) & 0x0F0F0F0Fu), (int)x11.w, a3_1);
        a3_1 += __shfl_down_sync(0xffffffffu, a3_1, 2);
        a3_1 += __shfl_down_sync(0xffffffffu, a3_1, 1);

        float u_part = 0.0f;
        if ((lane & 3) == 0) {
            float sw3_0 = bf16_to_f32(__ldg(scales_w3 + (long long)row * 16 + g_w3_0));
            float zw3_0 = bf16_to_f32(__ldg(zeros_w3 + (long long)row * 16 + g_w3_0));
            u_part = sw3_0 * sm_xsc[g_w3_0] * ((float)a3_0 - zw3_0 * (float)sm_xsum[g_w3_0]);

            float sw3_1 = bf16_to_f32(__ldg(scales_w3 + (long long)row * 16 + g_w3_1));
            float zw3_1 = bf16_to_f32(__ldg(zeros_w3 + (long long)row * 16 + g_w3_1));
            u_part = fmaf(sw3_1 * sm_xsc[g_w3_1], (float)a3_1 - zw3_1 * (float)sm_xsum[g_w3_1], u_part);
        }
        float y_w3 = warp_reduce_sum(u_part);

        if (lane == 0) {
            float y_exact = active_y_msb2[j] + delta_w1;
            float s_exact = use_poly ? poly_silu(y_exact) : exact_silu(y_exact);
            active_act[j] = f32_to_bf16(s_exact * y_w3);
        }
    }
}

// ============================================================================
// 21. Wave 6 Alien-Tech: Native On-the-Fly INT8 Paged KV Cache Kernels
// ============================================================================
extern "C" __global__ void fused_qk_norm_partial_rope_kv_write_int8_kernel(
    const unsigned short* __restrict__ qkv_gate,
    const unsigned short* __restrict__ q_norm_w,
    const unsigned short* __restrict__ k_norm_w,
    const float* __restrict__ cos_buf,
    const float* __restrict__ sin_buf,
    signed char* __restrict__ k_cache_i8,
    signed char* __restrict__ v_cache_i8,
    unsigned short* __restrict__ k_scales,
    unsigned short* __restrict__ v_scales,
    const int* __restrict__ slot_mapping,
    unsigned short* __restrict__ q_out,
    unsigned short* __restrict__ gate_out,
    int n_q_heads,
    int n_kv_heads,
    int head_dim,
    float eps
) {
    int b = blockIdx.x;
    int head_idx = blockIdx.y;
    int tid = threadIdx.x;
    int half_d = head_dim >> 1;
    if (tid >= half_d) return;

    int warp_id = tid >> 5;
    int lane = tid & 31;
    int num_warps = (half_d + 31) >> 5;

    int q_size = n_q_heads * head_dim;
    int kv_size = n_kv_heads * head_dim;
    int row_stride = q_size + 2 * kv_size + n_q_heads;

    const unsigned short* row_ptr = qkv_gate + (long long)b * row_stride;
    const float* cos_row = cos_buf + (long long)b * head_dim;
    const float* sin_row = sin_buf + (long long)b * head_dim;

    __shared__ float smem[32];

    if (head_idx < n_q_heads) {
        int qh = head_idx;
        const unsigned short* q_in = row_ptr + qh * head_dim;
        float x1 = bf16_to_f32(q_in[tid]);
        float x2 = bf16_to_f32(q_in[tid + half_d]);

        float ss = fmaf(x1, x1, x2 * x2);
        ss = warp_reduce_sum(ss);
        if (lane == 0) smem[warp_id] = ss;
        __syncthreads();

        if (warp_id == 0) {
            float val = (lane < num_warps) ? smem[lane] : 0.0f;
            val = warp_reduce_sum(val);
            if (lane == 0) smem[0] = rsqrtf(val / (float)head_dim + eps);
        }
        __syncthreads();
        float inv_rms = smem[0];

        float n1 = x1 * inv_rms * bf16_to_f32(q_norm_w[tid]);
        float n2 = x2 * inv_rms * bf16_to_f32(q_norm_w[tid + half_d]);
        float r1 = fmaf(n1, cos_row[tid],          -n2 * sin_row[tid]);
        float r2 = fmaf(n2, cos_row[tid + half_d],  n1 * sin_row[tid + half_d]);

        unsigned short* qo = q_out + ((long long)b * n_q_heads + qh) * head_dim;
        qo[tid] = f32_to_bf16(r1);
        qo[tid + half_d] = f32_to_bf16(r2);

        if (tid == 0) {
            gate_out[(long long)b * n_q_heads + qh] = row_ptr[q_size + 2 * kv_size + qh];
        }
    } else {
        int kvh = head_idx - n_q_heads;
        int slot = slot_mapping[b];
        if (slot < 0) return;

        const unsigned short* k_in = row_ptr + q_size + kvh * head_dim;
        const unsigned short* v_in = row_ptr + q_size + kv_size + kvh * head_dim;

        float x1 = bf16_to_f32(k_in[tid]);
        float x2 = bf16_to_f32(k_in[tid + half_d]);
        float ss = fmaf(x1, x1, x2 * x2);
        ss = warp_reduce_sum(ss);
        if (lane == 0) smem[warp_id] = ss;
        __syncthreads();

        if (warp_id == 0) {
            float val = (lane < num_warps) ? smem[lane] : 0.0f;
            val = warp_reduce_sum(val);
            if (lane == 0) smem[0] = rsqrtf(val / (float)head_dim + eps);
        }
        __syncthreads();
        float inv_rms = smem[0];

        float n1 = x1 * inv_rms * bf16_to_f32(k_norm_w[tid]);
        float n2 = x2 * inv_rms * bf16_to_f32(k_norm_w[tid + half_d]);
        float r1 = fmaf(n1, cos_row[tid],          -n2 * sin_row[tid]);
        float r2 = fmaf(n2, cos_row[tid + half_d],  n1 * sin_row[tid + half_d]);

        // Native in-register INT8 quantization of K head (128 dims)
        float k_amax = warp_reduce_max(fmaxf(fabsf(r1), fabsf(r2)));
        if (lane == 0) smem[warp_id] = k_amax;
        __syncthreads();
        if (warp_id == 0) {
            float val = (lane < num_warps) ? smem[lane] : 0.0f;
            val = warp_reduce_max(val);
            if (lane == 0) smem[0] = val;
        }
        __syncthreads();
        float gk_amax = smem[0];
        float k_sc = (gk_amax > 1e-8f) ? (gk_amax / 127.0f) : 0.0f;
        float k_inv = (gk_amax > 1e-8f) ? (127.0f / gk_amax) : 0.0f;

        long long scale_off = (long long)slot * n_kv_heads + kvh;
        long long cache_off = scale_off * head_dim;
        k_cache_i8[cache_off + tid]          = (signed char)quant_i8_clamp(r1, k_inv);
        k_cache_i8[cache_off + tid + half_d] = (signed char)quant_i8_clamp(r2, k_inv);
        if (tid == 0) k_scales[scale_off] = f32_to_bf16(k_sc);

        // Native in-register INT8 quantization of V head (128 dims)
        float v1 = bf16_to_f32(v_in[tid]);
        float v2 = bf16_to_f32(v_in[tid + half_d]);
        float v_amax = warp_reduce_max(fmaxf(fabsf(v1), fabsf(v2)));
        if (lane == 0) smem[warp_id] = v_amax;
        __syncthreads();
        if (warp_id == 0) {
            float val = (lane < num_warps) ? smem[lane] : 0.0f;
            val = warp_reduce_max(val);
            if (lane == 0) smem[0] = val;
        }
        __syncthreads();
        float gv_amax = smem[0];
        float v_sc = (gv_amax > 1e-8f) ? (gv_amax / 127.0f) : 0.0f;
        float v_inv = (gv_amax > 1e-8f) ? (127.0f / gv_amax) : 0.0f;

        v_cache_i8[cache_off + tid]          = (signed char)quant_i8_clamp(v1, v_inv);
        v_cache_i8[cache_off + tid + half_d] = (signed char)quant_i8_clamp(v2, v_inv);
        if (tid == 0) v_scales[scale_off] = f32_to_bf16(v_sc);
    }
}

// FlashDecoding-style Paged GQA Decode + Output Gate reading INT8 KV Cache (2x less KV bandwidth!)
extern "C" __global__ void fused_paged_gqa_decode_gated_int8_d128_kernel(
    const unsigned short* __restrict__ q,
    const signed char* __restrict__ k_cache_i8,
    const signed char* __restrict__ v_cache_i8,
    const unsigned short* __restrict__ k_scales,
    const unsigned short* __restrict__ v_scales,
    const int* __restrict__ block_tables,
    const int* __restrict__ seq_lens,
    const unsigned short* __restrict__ gate,
    unsigned short* __restrict__ out,
    int n_q_heads,
    int n_kv_heads,
    int max_blocks,
    int block_size,
    int sliding_window
) {
    constexpr int NUM_WARPS = 8;
    constexpr int HEAD_DIM = 128;

    int qh = blockIdx.x;
    int b  = blockIdx.y;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    int gqa_ratio = n_q_heads / n_kv_heads;
    int kvh = qh / gqa_ratio;

    int seq_len = seq_lens[b];
    int start_pos = (sliding_window > 0 && seq_len > sliding_window) ? (seq_len - sliding_window) : 0;

    const uint2* q_vec = (const uint2*)(q + ((long long)b * n_q_heads + qh) * HEAD_DIM);
    float q0, q1, q2, q3;
    unpack_uint2_bf16(q_vec[lane], q0, q1, q2, q3);
    const float inv_sqrt_d = 0.08838834764831845f;
    q0 *= inv_sqrt_d; q1 *= inv_sqrt_d; q2 *= inv_sqrt_d; q3 *= inv_sqrt_d;

    const int* bt_row = block_tables + (long long)b * max_blocks;

    float m_w = -3.402823466e+38f;
    float l_w = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    for (int pos = start_pos + warp_id; pos < seq_len; pos += NUM_WARPS) {
        int logical_blk = pos / block_size;
        int blk_off = pos - logical_blk * block_size;
        int phys_blk = bt_row[logical_blk];

        long long sc_off = ((long long)phys_blk * block_size + blk_off) * n_kv_heads + kvh;
        long long kv_base = sc_off * HEAD_DIM;

        // Single 32-bit load per lane = 128 bytes per warp = 1 cache line for entire K head!
        unsigned int kp = ((const unsigned int*)(k_cache_i8 + kv_base))[lane];
        int k0, k1, k2, k3;
        asm("bfe.s32 %0, %1, 0, 8;"  : "=r"(k0) : "r"(kp));
        asm("bfe.s32 %0, %1, 8, 8;"  : "=r"(k1) : "r"(kp));
        asm("bfe.s32 %0, %1, 16, 8;" : "=r"(k2) : "r"(kp));
        asm("bfe.s32 %0, %1, 24, 8;" : "=r"(k3) : "r"(kp));

        float dot = fmaf(q0, (float)k0, fmaf(q1, (float)k1, fmaf(q2, (float)k2, q3 * (float)k3)));
        float k_sc = bf16_to_f32(__ldg(k_scales + sc_off));
        float score = warp_reduce_sum_all(dot) * k_sc;

        float new_m = fmaxf(m_w, score);
        float alpha = (l_w > 0.0f) ? expf(m_w - new_m) : 0.0f;
        float p = expf(score - new_m);
        l_w = fmaf(l_w, alpha, p);
        m_w = new_m;

        unsigned int vp = ((const unsigned int*)(v_cache_i8 + kv_base))[lane];
        int v0, v1, v2, v3;
        asm("bfe.s32 %0, %1, 0, 8;"  : "=r"(v0) : "r"(vp));
        asm("bfe.s32 %0, %1, 8, 8;"  : "=r"(v1) : "r"(vp));
        asm("bfe.s32 %0, %1, 16, 8;" : "=r"(v2) : "r"(vp));
        asm("bfe.s32 %0, %1, 24, 8;" : "=r"(v3) : "r"(vp));

        float pv = p * bf16_to_f32(__ldg(v_scales + sc_off));
        acc0 = fmaf(acc0, alpha, pv * (float)v0);
        acc1 = fmaf(acc1, alpha, pv * (float)v1);
        acc2 = fmaf(acc2, alpha, pv * (float)v2);
        acc3 = fmaf(acc3, alpha, pv * (float)v3);
    }

    __shared__ float smem_m[NUM_WARPS];
    __shared__ float smem_l[NUM_WARPS];
    __shared__ float smem_acc[NUM_WARPS][HEAD_DIM];

    if (lane == 0) { smem_m[warp_id] = m_w; smem_l[warp_id] = l_w; }
    int d0 = lane * 4;
    smem_acc[warp_id][d0 + 0] = acc0; smem_acc[warp_id][d0 + 1] = acc1;
    smem_acc[warp_id][d0 + 2] = acc2; smem_acc[warp_id][d0 + 3] = acc3;
    __syncthreads();

    if (warp_id == 0) {
        float m_global = -3.402823466e+38f;
        #pragma unroll
        for (int w = 0; w < NUM_WARPS; ++w) {
            if (smem_l[w] > 0.0f) m_global = fmaxf(m_global, smem_m[w]);
        }

        float l_total = 0.0f;
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
        #pragma unroll
        for (int w = 0; w < NUM_WARPS; ++w) {
            float lw = smem_l[w];
            if (lw > 0.0f) {
                float factor = expf(smem_m[w] - m_global);
                l_total = fmaf(lw, factor, l_total);
                o0 = fmaf(smem_acc[w][d0 + 0], factor, o0);
                o1 = fmaf(smem_acc[w][d0 + 1], factor, o1);
                o2 = fmaf(smem_acc[w][d0 + 2], factor, o2);
                o3 = fmaf(smem_acc[w][d0 + 3], factor, o3);
            }
        }

        float g_sig = fast_sigmoid(bf16_to_f32(gate[(long long)b * n_q_heads + qh]));
        float inv_l = (l_total > 0.0f) ? (g_sig / l_total) : 0.0f;

        uint2* out_vec = (uint2*)(out + ((long long)b * n_q_heads + qh) * HEAD_DIM);
        out_vec[lane] = pack_uint2_bf16(o0 * inv_l, o1 * inv_l, o2 * inv_l, o3 * inv_l);
    }
}

// ============================================================================
// 22. Experiment 1 (300+ tok/s): Unrolled CUDAGraph B=1 Decode State Advance
// ============================================================================
extern "C" __global__ void advance_b1_decode_state_gpu_kernel(
    const long long* __restrict__ next_tok,
    long long* __restrict__ g_token_ids,
    long long* __restrict__ out_tokens_buf,
    int* __restrict__ positions,
    int* __restrict__ seq_lens,
    int* __restrict__ full_slot_mapping,
    int* __restrict__ sliding_slot_mapping,
    const int* __restrict__ full_block_table,
    const int* __restrict__ sliding_block_table,
    int step_offset,
    int block_size,
    int sliding_window
) {
    long long tok = next_tok[0];
    g_token_ids[0] = tok;
    out_tokens_buf[step_offset] = tok;

    int next_pos = positions[0] + 1;
    positions[0] = next_pos;
    seq_lens[0] = next_pos + 1;

    int fb = next_pos / block_size;
    int fo = next_pos - fb * block_size;
    full_slot_mapping[0] = full_block_table[fb] * block_size + fo;

    int sp = next_pos % sliding_window;
    int sb = sp / block_size;
    int so = sp - sb * block_size;
    sliding_slot_mapping[0] = sliding_block_table[sb] * block_size + so;
}

// ============================================================================
// 21. Experiment 2: 3-Bit Split-Plane (W3A16, group_size=64) Megakernels
//     q_lo: (R, K//16) int32 (16x 2-bit LSBs per uint32)
//     q_hi: (R, K//32) int32 (32x 1-bit MSBs per uint32)
//     scales, zeros: (R, K//64) BF16
//     w = scale * ((lo2 | (hi1 << 2)) - zero) = scale * ((q3 - 4) + (4 - zero))
// ============================================================================
__device__ __forceinline__ unsigned int dot_word16_w3_h2(
    unsigned int lo_w,
    unsigned int hi_16,
    uint4 xh0,
    uint4 xh1,
    unsigned int acc_h2
) {
    const unsigned int MASK_LO = 0x00030003u;
    const unsigned int MASK_HI = 0x00040004u;
    const unsigned int BIAS    = 0x64006400u;
    const unsigned int BIAS_M4 = 0x64046404u;
    unsigned int hi_p = ((hi_16 & 0x00FFu) << 2) | ((hi_16 & 0xFF00u) << 10);

    unsigned int t, h, q;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(t) : "r"(lo_w),       "r"(MASK_LO), "r"(BIAS));
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(h) : "r"(hi_p),       "r"(MASK_HI), "r"(t));
    asm("sub.f16x2 %0, %1, %2;" : "=r"(q) : "r"(h), "r"(BIAS_M4));
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(acc_h2) : "r"(q), "r"(xh0.x), "r"(acc_h2));

    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(t) : "r"(lo_w >> 2),  "r"(MASK_LO), "r"(BIAS));
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(h) : "r"(hi_p >> 1),  "r"(MASK_HI), "r"(t));
    asm("sub.f16x2 %0, %1, %2;" : "=r"(q) : "r"(h), "r"(BIAS_M4));
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(acc_h2) : "r"(q), "r"(xh0.y), "r"(acc_h2));

    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(t) : "r"(lo_w >> 4),  "r"(MASK_LO), "r"(BIAS));
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(h) : "r"(hi_p >> 2),  "r"(MASK_HI), "r"(t));
    asm("sub.f16x2 %0, %1, %2;" : "=r"(q) : "r"(h), "r"(BIAS_M4));
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(acc_h2) : "r"(q), "r"(xh0.z), "r"(acc_h2));

    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(t) : "r"(lo_w >> 6),  "r"(MASK_LO), "r"(BIAS));
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(h) : "r"(hi_p >> 3),  "r"(MASK_HI), "r"(t));
    asm("sub.f16x2 %0, %1, %2;" : "=r"(q) : "r"(h), "r"(BIAS_M4));
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(acc_h2) : "r"(q), "r"(xh0.w), "r"(acc_h2));

    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(t) : "r"(lo_w >> 8),  "r"(MASK_LO), "r"(BIAS));
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(h) : "r"(hi_p >> 4),  "r"(MASK_HI), "r"(t));
    asm("sub.f16x2 %0, %1, %2;" : "=r"(q) : "r"(h), "r"(BIAS_M4));
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(acc_h2) : "r"(q), "r"(xh1.x), "r"(acc_h2));

    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(t) : "r"(lo_w >> 10), "r"(MASK_LO), "r"(BIAS));
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(h) : "r"(hi_p >> 5),  "r"(MASK_HI), "r"(t));
    asm("sub.f16x2 %0, %1, %2;" : "=r"(q) : "r"(h), "r"(BIAS_M4));
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(acc_h2) : "r"(q), "r"(xh1.y), "r"(acc_h2));

    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(t) : "r"(lo_w >> 12), "r"(MASK_LO), "r"(BIAS));
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(h) : "r"(hi_p >> 6),  "r"(MASK_HI), "r"(t));
    asm("sub.f16x2 %0, %1, %2;" : "=r"(q) : "r"(h), "r"(BIAS_M4));
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(acc_h2) : "r"(q), "r"(xh1.z), "r"(acc_h2));

    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(t) : "r"(lo_w >> 14), "r"(MASK_LO), "r"(BIAS));
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(h) : "r"(hi_p >> 7),  "r"(MASK_HI), "r"(t));
    asm("sub.f16x2 %0, %1, %2;" : "=r"(q) : "r"(h), "r"(BIAS_M4));
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(acc_h2) : "r"(q), "r"(xh1.w), "r"(acc_h2));
    return acc_h2;
}

__device__ __forceinline__ void stage_x_w3_k2048_smem(
    const float nf[8],
    int tid,
    uint4 sm_x[8][32],
    float sm_sx[32]
) {
    int chunk16 = tid >> 1;
    int g = chunk16 >> 2;
    int c = chunk16 & 3;
    int half = tid & 1;

    float s0 = half ? nf[0] : nf[4];
    float s1 = half ? nf[1] : nf[5];
    float s2 = half ? nf[2] : nf[6];
    float s3 = half ? nf[3] : nf[7];

    float r0 = __shfl_xor_sync(0xffffffffu, s0, 1);
    float r1 = __shfl_xor_sync(0xffffffffu, s1, 1);
    float r2 = __shfl_xor_sync(0xffffffffu, s2, 1);
    float r3 = __shfl_xor_sync(0xffffffffu, s3, 1);

    if (half == 0) {
        sm_x[c * 2 + 0][g] = make_uint4(
            pack_f32_to_h2(nf[0], r0), pack_f32_to_h2(nf[1], r1),
            pack_f32_to_h2(nf[2], r2), pack_f32_to_h2(nf[3], r3)
        );
    } else {
        sm_x[c * 2 + 1][g] = make_uint4(
            pack_f32_to_h2(r0, nf[4]), pack_f32_to_h2(r1, nf[5]),
            pack_f32_to_h2(r2, nf[6]), pack_f32_to_h2(r3, nf[7])
        );
    }

    float sx = ((nf[0] + nf[1]) + (nf[2] + nf[3])) + ((nf[4] + nf[5]) + (nf[6] + nf[7]));
    sx += __shfl_xor_sync(0xffffffffu, sx, 1);
    sx += __shfl_xor_sync(0xffffffffu, sx, 2);
    sx += __shfl_xor_sync(0xffffffffu, sx, 4);
    if ((tid & 7) == 0) sm_sx[tid >> 3] = sx;
}

// Kernel 1 (W3A16): RMSNorm(x) -> 3-bit W1 GEMV -> (Poly)SiLU -> atomic compact active neurons
extern "C" __global__ void cascaded_gate_w1_compact_w3a16_kernel(
    const unsigned short* __restrict__ x,            // (1, 2048) BF16
    const unsigned short* __restrict__ norm_w,       // (2048,) BF16
    const unsigned int* __restrict__ w1_lo,          // (inter, 128) int32
    const unsigned int* __restrict__ w1_hi,          // (inter, 64) int32
    const unsigned short* __restrict__ scales_w1,    // (inter, 32) BF16
    const unsigned short* __restrict__ zeros_w1,     // (inter, 32) BF16
    int* __restrict__ active_ids,                    // (inter,) int32
    unsigned short* __restrict__ active_silu,        // (inter,) BF16
    int* __restrict__ active_count,                  // (1,) int32
    unsigned short* __restrict__ x_norm_out,         // optional (1, 2048) BF16 (may be NULL)
    int inter,
    float eps,
    float gate_thresh,
    int use_poly
) {
    int tid = threadIdx.x;     // 0..255 (8 warps)
    int warp_id = tid >> 5;
    int lane = tid & 31;

    __shared__ float smem_red[8];
    __shared__ uint4 sm_x[8][32];
    __shared__ float sm_sx[32];

    const uint4* xv = (const uint4*)x;
    const uint4* nw = (const uint4*)norm_w;
    float xf[8];
    unpack_uint4_bf16(xv[tid], xf);
    float ss = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) ss = fmaf(xf[j], xf[j], ss);
    ss = warp_reduce_sum(ss);
    if (lane == 0) smem_red[warp_id] = ss;
    __syncthreads();

    if (warp_id == 0) {
        float val = (lane < 8) ? smem_red[lane] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane == 0) smem_red[0] = rsqrtf(val / 2048.0f + eps);
    }
    __syncthreads();
    float inv_rms = smem_red[0];

    float wf[8], nf[8];
    unpack_uint4_bf16(nw[tid], wf);
    #pragma unroll
    for (int j = 0; j < 8; ++j) nf[j] = xf[j] * inv_rms * wf[j];

    if (blockIdx.x == 0 && x_norm_out != 0) {
        ((uint4*)x_norm_out)[tid] = pack_uint4_bf16(nf);
    }

    stage_x_w3_k2048_smem(nf, tid, sm_x, sm_sx);
    __syncthreads();

    int rows_per_blk = (inter + gridDim.x - 1) / gridDim.x;
    int r0 = blockIdx.x * rows_per_blk;
    int r1 = r0 + rows_per_blk;
    if (r1 > inter) r1 = inter;

    float sx_l = sm_sx[lane];

    int n = r0 + warp_id;
    if (n < r1) {
        const uint4* lo_row = (const uint4*)(w1_lo + (long long)n * 128);
        const uint2* hi_row = (const uint2*)(w1_hi + (long long)n * 64);
        uint4 lo_cur = __ldg(lo_row + lane);
        uint2 hi_cur = __ldg(hi_row + lane);
        float s_cur = bf16_to_f32(__ldg(scales_w1 + (long long)n * 32 + lane));
        float z_cur = bf16_to_f32(__ldg(zeros_w1  + (long long)n * 32 + lane));

        for (; n < r1; n += 8) {
            int n_nxt = n + 8;
            uint4 lo_nxt; uint2 hi_nxt;
            float s_nxt = 0.0f, z_nxt = 0.0f;
            if (n_nxt < r1) {
                lo_nxt = __ldg((const uint4*)(w1_lo + (long long)n_nxt * 128) + lane);
                hi_nxt = __ldg((const uint2*)(w1_hi + (long long)n_nxt * 64)  + lane);
                s_nxt = bf16_to_f32(__ldg(scales_w1 + (long long)n_nxt * 32 + lane));
                z_nxt = bf16_to_f32(__ldg(zeros_w1  + (long long)n_nxt * 32 + lane));
            }

            unsigned int ah0 = 0u, ah1 = 0u;
            ah0 = dot_word16_w3_h2(lo_cur.x, hi_cur.x & 0xFFFFu, sm_x[0][lane], sm_x[1][lane], ah0);
            ah0 = dot_word16_w3_h2(lo_cur.y, hi_cur.x >> 16,     sm_x[2][lane], sm_x[3][lane], ah0);
            ah1 = dot_word16_w3_h2(lo_cur.z, hi_cur.y & 0xFFFFu, sm_x[4][lane], sm_x[5][lane], ah1);
            ah1 = dot_word16_w3_h2(lo_cur.w, hi_cur.y >> 16,     sm_x[6][lane], sm_x[7][lane], ah1);

            float g_val = s_cur * fmaf(4.0f - z_cur, sx_l, h2_sum_to_f32(ah0) + h2_sum_to_f32(ah1));
            g_val = warp_reduce_sum(g_val);
            if (lane == 0) {
                float s_val = use_poly ? poly_silu(g_val) : exact_silu(g_val);
                if (fabsf(s_val) >= gate_thresh) {
                    int idx = atomicAdd(active_count, 1);
                    active_ids[idx] = n;
                    active_silu[idx] = f32_to_bf16(s_val);
                }
            }
            lo_cur = lo_nxt; hi_cur = hi_nxt; s_cur = s_nxt; z_cur = z_nxt;
        }
    }
}

// Kernel 2 (W3A16): Conditional 3-bit W3 GEMV ONLY on active_ids[0 .. *active_count - 1]!
extern "C" __global__ void conditional_w3_mul_w3a16_kernel(
    const unsigned short* __restrict__ x_norm,       // (1, 2048) BF16
    const int* __restrict__ active_ids,              // (inter,) int32
    const unsigned short* __restrict__ active_silu,  // (inter,) BF16
    const int* __restrict__ active_count,            // (1,) int32
    const unsigned int* __restrict__ w3_lo,          // (inter, 128) int32
    const unsigned int* __restrict__ w3_hi,          // (inter, 64) int32
    const unsigned short* __restrict__ scales_w3,    // (inter, 32) BF16
    const unsigned short* __restrict__ zeros_w3,     // (inter, 32) BF16
    unsigned short* __restrict__ active_act          // (inter,) BF16
) {
    int count = active_count[0];
    if (count <= 0) return;

    int tid = threadIdx.x;     // 0..255 (8 warps)
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int warp_global = blockIdx.x * 8 + warp_id;
    int total_warps = gridDim.x * 8;

    __shared__ uint4 sm_x[8][32];
    __shared__ float sm_sx[32];

    float xf[8];
    unpack_uint4_bf16(((const uint4*)x_norm)[tid], xf);
    stage_x_w3_k2048_smem(xf, tid, sm_x, sm_sx);
    __syncthreads();

    if (warp_global >= count) return;

    float sx_l = sm_sx[lane];

    int j = warp_global;
    int n_cur = active_ids[j];
    uint4 lo_cur = __ldg((const uint4*)(w3_lo + (long long)n_cur * 128) + lane);
    uint2 hi_cur = __ldg((const uint2*)(w3_hi + (long long)n_cur * 64)  + lane);
    float s_cur = bf16_to_f32(__ldg(scales_w3 + (long long)n_cur * 32 + lane));
    float z_cur = bf16_to_f32(__ldg(zeros_w3  + (long long)n_cur * 32 + lane));

    for (; j < count; j += total_warps) {
        int j_nxt = j + total_warps;
        uint4 lo_nxt; uint2 hi_nxt;
        float s_nxt = 0.0f, z_nxt = 0.0f;
        if (j_nxt < count) {
            int n_nxt = active_ids[j_nxt];
            lo_nxt = __ldg((const uint4*)(w3_lo + (long long)n_nxt * 128) + lane);
            hi_nxt = __ldg((const uint2*)(w3_hi + (long long)n_nxt * 64)  + lane);
            s_nxt = bf16_to_f32(__ldg(scales_w3 + (long long)n_nxt * 32 + lane));
            z_nxt = bf16_to_f32(__ldg(zeros_w3  + (long long)n_nxt * 32 + lane));
        }

        unsigned int ah0 = 0u, ah1 = 0u;
        ah0 = dot_word16_w3_h2(lo_cur.x, hi_cur.x & 0xFFFFu, sm_x[0][lane], sm_x[1][lane], ah0);
        ah0 = dot_word16_w3_h2(lo_cur.y, hi_cur.x >> 16,     sm_x[2][lane], sm_x[3][lane], ah0);
        ah1 = dot_word16_w3_h2(lo_cur.z, hi_cur.y & 0xFFFFu, sm_x[4][lane], sm_x[5][lane], ah1);
        ah1 = dot_word16_w3_h2(lo_cur.w, hi_cur.y >> 16,     sm_x[6][lane], sm_x[7][lane], ah1);

        float u_val = s_cur * fmaf(4.0f - z_cur, sx_l, h2_sum_to_f32(ah0) + h2_sum_to_f32(ah1));
        u_val = warp_reduce_sum(u_val);
        if (lane == 0) {
            active_act[j] = f32_to_bf16(bf16_to_f32(active_silu[j]) * u_val);
        }
        lo_cur = lo_nxt; hi_cur = hi_nxt; s_cur = s_nxt; z_cur = z_nxt;
    }
}

// Kernel 3 Stage 1 (W3A16): K-Transposed 100%-Coalesced Sparse 3-Bit W2_T GEMV!
// Grid=(4, 14) = 56 blocks (2 blocks/SM on 28 SMs), block=(256,) = 8 warps/block.
// Each blockIdx.x (0..3) owns 512 output channels = 32 lo uint32s (128B full L1 cache line/warp!),
// 16 hi uint32s (64B), 8 scales/zeros (16B). Each lane owns 16 channels = 1 full lo_word (ZERO lo_p repack!).
extern "C" __global__ void ktransposed_sparse_w2_stage1_w3a16_kernel(
    const int* __restrict__ active_ids,              // (inter,) int32
    const unsigned short* __restrict__ active_act,   // (inter,) BF16
    const int* __restrict__ active_count,            // (1,) int32
    const unsigned int* __restrict__ w2_t_lo,        // (inter, 128) int32
    const unsigned int* __restrict__ w2_t_hi,        // (inter, 64) int32
    const unsigned short* __restrict__ scales_w2_t,  // (inter, 32) BF16
    const unsigned short* __restrict__ zeros_w2_t,   // (inter, 32) BF16
    float* __restrict__ partial_out                  // (14, 2048) FP32
) {
    int tid = threadIdx.x;     // 0..255 (8 warps)
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int bx = blockIdx.x;       // 0..3 -> owns outputs [bx*512 .. bx*512+511]
    int by = blockIdx.y;       // 0..13 -> Split-K partition

    int count = active_count[0];
    int lo_col = bx * 32 + lane;          // 0..127 (32 consecutive uint32s = 128B!)
    int hi_col = lo_col >> 1;             // 0..63
    int grp_col = lo_col >> 2;            // 0..31
    int hi_shift = (lo_col & 1) ? 16 : 0;

    float acc[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] = 0.0f;
    float bias_sum = 0.0f;

    const unsigned int MASK_LO = 0x00030003u;
    const unsigned int MASK_HI = 0x00040004u;
    const unsigned int BIAS    = 0x64006400u;
    const unsigned int BIAS_M4 = 0x64046404u;

    int j_start = by * 8 + warp_id;
    int j_stride = gridDim.y * 8;

    if (j_start < count) {
        int k_cur = active_ids[j_start];
        float a_cur = bf16_to_f32(active_act[j_start]);
        unsigned int lo_cur = __ldg(w2_t_lo + (long long)k_cur * 128 + lo_col);
        unsigned int hi_cur = __ldg(w2_t_hi + (long long)k_cur * 64  + hi_col);
        float s_cur = bf16_to_f32(__ldg(scales_w2_t + (long long)k_cur * 32 + grp_col));
        float z_cur = bf16_to_f32(__ldg(zeros_w2_t  + (long long)k_cur * 32 + grp_col));

        for (int j = j_start; j < count; j += j_stride) {
            int j_nxt = j + j_stride;
            unsigned int lo_nxt = 0u, hi_nxt = 0u;
            float a_nxt = 0.0f, s_nxt = 0.0f, z_nxt = 0.0f;
            if (j_nxt < count) {
                int k_nxt = active_ids[j_nxt];
                a_nxt = bf16_to_f32(active_act[j_nxt]);
                lo_nxt = __ldg(w2_t_lo + (long long)k_nxt * 128 + lo_col);
                hi_nxt = __ldg(w2_t_hi + (long long)k_nxt * 64  + hi_col);
                s_nxt = bf16_to_f32(__ldg(scales_w2_t + (long long)k_nxt * 32 + grp_col));
                z_nxt = bf16_to_f32(__ldg(zeros_w2_t  + (long long)k_nxt * 32 + grp_col));
            }

            float a_s = a_cur * s_cur;
            bias_sum = fmaf(a_s, 4.0f - z_cur, bias_sum);

            unsigned int hi16 = (hi_cur >> hi_shift) & 0xFFFFu;
            unsigned int hi_p = ((hi16 & 0x00FFu) << 2) | ((hi16 & 0xFF00u) << 10);

            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                unsigned int t, h, q;
                asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(t) : "r"(lo_cur >> (k * 2)), "r"(MASK_LO), "r"(BIAS));
                asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(h) : "r"(hi_p >> k),         "r"(MASK_HI), "r"(t));
                asm("sub.f16x2 %0, %1, %2;" : "=r"(q) : "r"(h), "r"(BIAS_M4));
                float f_lo, f_hi;
                asm("cvt.f32.f16 %0, %1;" : "=f"(f_lo) : "h"((unsigned short)(q & 0xFFFFu)));
                asm("cvt.f32.f16 %0, %1;" : "=f"(f_hi) : "h"((unsigned short)(q >> 16)));
                acc[k]     = fmaf(a_s, f_lo, acc[k]);
                acc[k + 8] = fmaf(a_s, f_hi, acc[k + 8]);
            }

            lo_cur = lo_nxt; hi_cur = hi_nxt; a_cur = a_nxt; s_cur = s_nxt; z_cur = z_nxt;
        }
    }

    #pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] += bias_sum;

    __shared__ float sm_out[8][512];
    int d0 = lane * 16;
    #pragma unroll
    for (int i = 0; i < 16; ++i) sm_out[warp_id][d0 + i] = acc[i];
    __syncthreads();

    float sum0 = ((sm_out[0][tid] + sm_out[1][tid]) + (sm_out[2][tid] + sm_out[3][tid])) +
                 ((sm_out[4][tid] + sm_out[5][tid]) + (sm_out[6][tid] + sm_out[7][tid]));
    float sum1 = ((sm_out[0][tid + 256] + sm_out[1][tid + 256]) + (sm_out[2][tid + 256] + sm_out[3][tid + 256])) +
                 ((sm_out[4][tid + 256] + sm_out[5][tid + 256]) + (sm_out[6][tid + 256] + sm_out[7][tid + 256]));
    partial_out[(long long)by * 2048 + bx * 512 + tid]       = sum0;
    partial_out[(long long)by * 2048 + bx * 512 + tid + 256] = sum1;
}

// Kernel 4 (W3A16): Fast 28-SM persistent 3-bit split-plane GEMV for (N, 2048) (any B >= 1)
extern "C" __global__ void w3a16_splitplane_gemv_k2048_kernel(
    const unsigned short* __restrict__ x,          // (B, 2048) BF16
    const unsigned int* __restrict__ q_lo,         // (N, 128) int32
    const unsigned int* __restrict__ q_hi,         // (N, 64) int32
    const unsigned short* __restrict__ scales,     // (N, 32) BF16
    const unsigned short* __restrict__ zeros,      // (N, 32) BF16
    unsigned short* __restrict__ out,              // (B, N) BF16
    int N
) {
    int tid = threadIdx.x;     // 0..255 (8 warps)
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int b = blockIdx.y;

    __shared__ uint4 sm_x[8][32];
    __shared__ float sm_sx[32];

    float xf[8];
    unpack_uint4_bf16(((const uint4*)(x + (long long)b * 2048))[tid], xf);
    stage_x_w3_k2048_smem(xf, tid, sm_x, sm_sx);
    __syncthreads();

    int rows_per_blk = (N + gridDim.x - 1) / gridDim.x;
    int r0 = blockIdx.x * rows_per_blk;
    int r1 = r0 + rows_per_blk;
    if (r1 > N) r1 = N;

    float sx_l = sm_sx[lane];

    int n = r0 + warp_id;
    if (n < r1) {
        uint4 lo_cur = __ldg((const uint4*)(q_lo + (long long)n * 128) + lane);
        uint2 hi_cur = __ldg((const uint2*)(q_hi + (long long)n * 64)  + lane);
        float s_cur = bf16_to_f32(__ldg(scales + (long long)n * 32 + lane));
        float z_cur = bf16_to_f32(__ldg(zeros  + (long long)n * 32 + lane));

        for (; n < r1; n += 8) {
            int n_nxt = n + 8;
            uint4 lo_nxt; uint2 hi_nxt;
            float s_nxt = 0.0f, z_nxt = 0.0f;
            if (n_nxt < r1) {
                lo_nxt = __ldg((const uint4*)(q_lo + (long long)n_nxt * 128) + lane);
                hi_nxt = __ldg((const uint2*)(q_hi + (long long)n_nxt * 64)  + lane);
                s_nxt = bf16_to_f32(__ldg(scales + (long long)n_nxt * 32 + lane));
                z_nxt = bf16_to_f32(__ldg(zeros  + (long long)n_nxt * 32 + lane));
            }

            unsigned int ah0 = 0u, ah1 = 0u;
            ah0 = dot_word16_w3_h2(lo_cur.x, hi_cur.x & 0xFFFFu, sm_x[0][lane], sm_x[1][lane], ah0);
            ah0 = dot_word16_w3_h2(lo_cur.y, hi_cur.x >> 16,     sm_x[2][lane], sm_x[3][lane], ah0);
            ah1 = dot_word16_w3_h2(lo_cur.z, hi_cur.y & 0xFFFFu, sm_x[4][lane], sm_x[5][lane], ah1);
            ah1 = dot_word16_w3_h2(lo_cur.w, hi_cur.y >> 16,     sm_x[6][lane], sm_x[7][lane], ah1);

            float acc = s_cur * fmaf(4.0f - z_cur, sx_l, h2_sum_to_f32(ah0) + h2_sum_to_f32(ah1));
            acc = warp_reduce_sum(acc);
            if (lane == 0) {
                out[(long long)b * N + n] = f32_to_bf16(acc);
            }
            lo_cur = lo_nxt; hi_cur = hi_nxt; s_cur = s_nxt; z_cur = z_nxt;
        }
    }
}

// Generic K % 64 == 0 3-bit split-plane GEMV fallback
extern "C" __global__ void w3a16_splitplane_gemv_generic_kernel(
    const unsigned short* __restrict__ x,          // (B, K) BF16
    const unsigned int* __restrict__ q_lo,         // (N, K//16) int32
    const unsigned int* __restrict__ q_hi,         // (N, K//32) int32
    const unsigned short* __restrict__ scales,     // (N, K//64) BF16
    const unsigned short* __restrict__ zeros,      // (N, K//64) BF16
    unsigned short* __restrict__ out,              // (B, N) BF16
    int N,
    int K
) {
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int b = blockIdx.y;
    int num_g = K >> 6;

    int rows_per_blk = (N + gridDim.x - 1) / gridDim.x;
    int r0 = blockIdx.x * rows_per_blk;
    int r1 = r0 + rows_per_blk;
    if (r1 > N) r1 = N;

    const uint4* xv = (const uint4*)(x + (long long)b * K);

    for (int n = r0 + warp_id; n < r1; n += 8) {
        const uint4* lo_row = (const uint4*)(q_lo + (long long)n * (K >> 4));
        const uint2* hi_row = (const uint2*)(q_hi + (long long)n * (K >> 5));
        const unsigned short* sc_row = scales + (long long)n * num_g;
        const unsigned short* zr_row = zeros  + (long long)n * num_g;

        float acc = 0.0f;
        for (int g = lane; g < num_g; g += 32) {
            uint4 lo = __ldg(lo_row + g);
            uint2 hi = __ldg(hi_row + g);
            float s = bf16_to_f32(__ldg(sc_row + g));
            float z = bf16_to_f32(__ldg(zr_row + g));

            unsigned int lo_arr[4] = {lo.x, lo.y, lo.z, lo.w};
            unsigned int hi_arr[4] = {hi.x & 0xFFFFu, hi.x >> 16, hi.y & 0xFFFFu, hi.y >> 16};
            unsigned int ah0 = 0u, ah1 = 0u;
            float sx = 0.0f;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                float a0[8], a1[8];
                unpack_uint4_bf16(xv[g * 8 + c * 2 + 0], a0);
                unpack_uint4_bf16(xv[g * 8 + c * 2 + 1], a1);
                #pragma unroll
                for (int j = 0; j < 8; ++j) sx += a0[j] + a1[j];
                uint4 xh0 = make_uint4(
                    pack_f32_to_h2(a0[0], a1[0]), pack_f32_to_h2(a0[1], a1[1]),
                    pack_f32_to_h2(a0[2], a1[2]), pack_f32_to_h2(a0[3], a1[3])
                );
                uint4 xh1 = make_uint4(
                    pack_f32_to_h2(a0[4], a1[4]), pack_f32_to_h2(a0[5], a1[5]),
                    pack_f32_to_h2(a0[6], a1[6]), pack_f32_to_h2(a0[7], a1[7])
                );
                if (c < 2) ah0 = dot_word16_w3_h2(lo_arr[c], hi_arr[c], xh0, xh1, ah0);
                else       ah1 = dot_word16_w3_h2(lo_arr[c], hi_arr[c], xh0, xh1, ah1);
            }
            acc = fmaf(s, fmaf(4.0f - z, sx, h2_sum_to_f32(ah0) + h2_sum_to_f32(ah1)), acc);
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0) {
            out[(long long)b * N + n] = f32_to_bf16(acc);
        }
    }
}

// ============================================================================
// 22. Experiment 4: Pure LOP3+FP16x2 BitPlane-Split Exact W1 (2-bit Scout -> 2-bit Refine + 4-bit W3)
//     w1_hi, w1_lo: (inter, 128) int32 (16 consecutive 2-bit values/uint32, elem k at bits 2k..2k+1)
//     scales_w1, zeros_w1: (inter, 16) BF16 (group_size=128)
//     Exact identity: 4*q_hi + q_lo == q4 in {0..15}
//       Phase 1: y_msb2  = sum_g s_g * (4*dot(q_hi - 2, x_g) + (9.5 - z_g)*sum(x_g))
//       Phase 2: y_exact = y_msb2 + sum_g s_g * (dot(q_lo - 2, x_g) + 0.5*sum(x_g))
// ============================================================================
__device__ __forceinline__ unsigned int dot_word16_q2_h2(
    unsigned int w2,
    uint4 xh0,
    uint4 xh1,
    unsigned int acc_h2
) {
    const unsigned int MASK_LO = 0x00030003u;
    const unsigned int BIAS    = 0x64006400u;
    const unsigned int BIAS_M2 = 0x64026402u;
    unsigned int h, q;

    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(h) : "r"(w2),       "r"(MASK_LO), "r"(BIAS));
    asm("sub.f16x2 %0, %1, %2;" : "=r"(q) : "r"(h), "r"(BIAS_M2));
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(acc_h2) : "r"(q), "r"(xh0.x), "r"(acc_h2));

    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(h) : "r"(w2 >> 2),  "r"(MASK_LO), "r"(BIAS));
    asm("sub.f16x2 %0, %1, %2;" : "=r"(q) : "r"(h), "r"(BIAS_M2));
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(acc_h2) : "r"(q), "r"(xh0.y), "r"(acc_h2));

    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(h) : "r"(w2 >> 4),  "r"(MASK_LO), "r"(BIAS));
    asm("sub.f16x2 %0, %1, %2;" : "=r"(q) : "r"(h), "r"(BIAS_M2));
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(acc_h2) : "r"(q), "r"(xh0.z), "r"(acc_h2));

    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(h) : "r"(w2 >> 6),  "r"(MASK_LO), "r"(BIAS));
    asm("sub.f16x2 %0, %1, %2;" : "=r"(q) : "r"(h), "r"(BIAS_M2));
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(acc_h2) : "r"(q), "r"(xh0.w), "r"(acc_h2));

    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(h) : "r"(w2 >> 8),  "r"(MASK_LO), "r"(BIAS));
    asm("sub.f16x2 %0, %1, %2;" : "=r"(q) : "r"(h), "r"(BIAS_M2));
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(acc_h2) : "r"(q), "r"(xh1.x), "r"(acc_h2));

    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(h) : "r"(w2 >> 10), "r"(MASK_LO), "r"(BIAS));
    asm("sub.f16x2 %0, %1, %2;" : "=r"(q) : "r"(h), "r"(BIAS_M2));
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(acc_h2) : "r"(q), "r"(xh1.y), "r"(acc_h2));

    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(h) : "r"(w2 >> 12), "r"(MASK_LO), "r"(BIAS));
    asm("sub.f16x2 %0, %1, %2;" : "=r"(q) : "r"(h), "r"(BIAS_M2));
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(acc_h2) : "r"(q), "r"(xh1.z), "r"(acc_h2));

    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(h) : "r"(w2 >> 14), "r"(MASK_LO), "r"(BIAS));
    asm("sub.f16x2 %0, %1, %2;" : "=r"(q) : "r"(h), "r"(BIAS_M2));
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(acc_h2) : "r"(q), "r"(xh1.w), "r"(acc_h2));
    return acc_h2;
}

// Kernel 1 (Exp 4): RMSNorm(x) -> 2-bit MSB Scout W1_hi (3.93 MB = HALF of W1!) -> atomic compact
extern "C" __global__ void cascaded_w1_hi_scout_2bit_lop3_kernel(
    const unsigned short* __restrict__ x,            // (1, 2048) BF16
    const unsigned short* __restrict__ norm_w,       // (2048,) BF16
    const unsigned int* __restrict__ w1_hi,          // (inter, 128) int32
    const unsigned short* __restrict__ scales_w1,    // (inter, 16) BF16
    const unsigned short* __restrict__ zeros_w1,     // (inter, 16) BF16
    int* __restrict__ active_ids,                    // (inter,) int32
    float* __restrict__ active_y_msb2,               // (inter,) FP32
    int* __restrict__ active_count,                  // (1,) int32
    unsigned short* __restrict__ x_norm_out,         // optional (1, 2048) BF16 (may be NULL)
    int inter,
    float eps,
    float gate_thresh,
    int use_poly
) {
    int tid = threadIdx.x;     // 0..255 (8 warps)
    int warp_id = tid >> 5;
    int lane = tid & 31;

    __shared__ float smem_red[8];
    __shared__ uint4 sm_x[8][32];
    __shared__ float sm_sx[32];

    const uint4* xv = (const uint4*)x;
    const uint4* nw = (const uint4*)norm_w;
    float xf[8];
    unpack_uint4_bf16(xv[tid], xf);
    float ss = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) ss = fmaf(xf[j], xf[j], ss);
    ss = warp_reduce_sum(ss);
    if (lane == 0) smem_red[warp_id] = ss;
    __syncthreads();

    if (warp_id == 0) {
        float val = (lane < 8) ? smem_red[lane] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane == 0) smem_red[0] = rsqrtf(val / 2048.0f + eps);
    }
    __syncthreads();
    float inv_rms = smem_red[0];

    float wf[8], nf[8];
    unpack_uint4_bf16(nw[tid], wf);
    #pragma unroll
    for (int j = 0; j < 8; ++j) nf[j] = xf[j] * inv_rms * wf[j];

    if (blockIdx.x == 0 && x_norm_out != 0) {
        ((uint4*)x_norm_out)[tid] = pack_uint4_bf16(nf);
    }

    stage_x_w3_k2048_smem(nf, tid, sm_x, sm_sx);
    __syncthreads();

    int rows_per_blk = (inter + gridDim.x - 1) / gridDim.x;
    int r0 = blockIdx.x * rows_per_blk;
    int r1 = r0 + rows_per_blk;
    if (r1 > inter) r1 = inter;

    int g = lane >> 1;   // group_size=128 -> 2 lanes per group (64 elems/lane)
    float sx_l = sm_sx[lane];

    int n = r0 + warp_id;
    if (n < r1) {
        uint4 hi_cur = __ldg((const uint4*)(w1_hi + (long long)n * 128) + lane);
        float s_cur = bf16_to_f32(__ldg(scales_w1 + (long long)n * 16 + g));
        float z_cur = bf16_to_f32(__ldg(zeros_w1  + (long long)n * 16 + g));

        for (; n < r1; n += 8) {
            int n_nxt = n + 8;
            uint4 hi_nxt;
            float s_nxt = 0.0f, z_nxt = 0.0f;
            if (n_nxt < r1) {
                hi_nxt = __ldg((const uint4*)(w1_hi + (long long)n_nxt * 128) + lane);
                s_nxt = bf16_to_f32(__ldg(scales_w1 + (long long)n_nxt * 16 + g));
                z_nxt = bf16_to_f32(__ldg(zeros_w1  + (long long)n_nxt * 16 + g));
            }

            unsigned int ah0 = 0u, ah1 = 0u;
            ah0 = dot_word16_q2_h2(hi_cur.x, sm_x[0][lane], sm_x[1][lane], ah0);
            ah0 = dot_word16_q2_h2(hi_cur.y, sm_x[2][lane], sm_x[3][lane], ah0);
            ah1 = dot_word16_q2_h2(hi_cur.z, sm_x[4][lane], sm_x[5][lane], ah1);
            ah1 = dot_word16_q2_h2(hi_cur.w, sm_x[6][lane], sm_x[7][lane], ah1);

            float y_part = s_cur * fmaf(9.5f - z_cur, sx_l, 4.0f * (h2_sum_to_f32(ah0) + h2_sum_to_f32(ah1)));
            float y_msb2 = warp_reduce_sum(y_part);
            if (lane == 0) {
                float s_val = use_poly ? poly_silu(y_msb2) : exact_silu(y_msb2);
                if (fabsf(s_val) >= gate_thresh) {
                    int idx = atomicAdd(active_count, 1);
                    active_ids[idx] = n;
                    active_y_msb2[idx] = y_msb2;
                }
            }
            hi_cur = hi_nxt; s_cur = s_nxt; z_cur = z_nxt;
        }
    }
}

// Kernel 2 (Exp 4): Fused 2-bit W1_lo Exact Refine + Exact 4-bit W3 + (Poly)SwiGLU on active rows!
extern "C" __global__ void fused_w1_lo_refine_w3_w4a16_kernel(
    const unsigned short* __restrict__ x_norm,       // (1, 2048) BF16
    const int* __restrict__ active_ids,              // (inter,) int32
    const float* __restrict__ active_y_msb2,         // (inter,) FP32
    const int* __restrict__ active_count,            // (1,) int32
    const unsigned int* __restrict__ w1_lo,          // (inter, 128) int32
    const unsigned short* __restrict__ scales_w1,    // (inter, 16) BF16
    const unsigned int* __restrict__ qweight_w3,     // (inter, 256) int32
    const unsigned short* __restrict__ scales_w3,    // (inter, 16) BF16
    const unsigned short* __restrict__ zeros_w3,     // (inter, 16) BF16
    unsigned short* __restrict__ active_act,         // (inter,) BF16
    int use_poly
) {
    int count = active_count[0];
    if (count <= 0) return;

    int tid = threadIdx.x;     // 0..255 (8 warps)
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int warp_global = blockIdx.x * 8 + warp_id;
    int total_warps = gridDim.x * 8;

    __shared__ uint4 sm_x_q2[8][32];
    __shared__ float sm_sx_q2[32];
    __shared__ uint4 sm_x_q4[2][4][32];
    __shared__ float sm_sx_q4[2][32];

    // Stage x_norm once into both Q2 ((k,k+8), 4KB) and Q4 ((k,k+4), 4KB) layouts
    float xf[8];
    unpack_uint4_bf16(((const uint4*)x_norm)[tid], xf);
    stage_x_w3_k2048_smem(xf, tid, sm_x_q2, sm_sx_q2);

    int i_idx = tid >> 2;
    int p_idx = tid & 3;
    int ch = i_idx >> 5;
    int l = i_idx & 31;
    sm_x_q4[ch][p_idx][l] = make_uint4(
        pack_f32_to_h2(xf[0], xf[4]), pack_f32_to_h2(xf[1], xf[5]),
        pack_f32_to_h2(xf[2], xf[6]), pack_f32_to_h2(xf[3], xf[7])
    );
    float sx4 = ((xf[0] + xf[1]) + (xf[2] + xf[3])) + ((xf[4] + xf[5]) + (xf[6] + xf[7]));
    sx4 += __shfl_xor_sync(0xffffffffu, sx4, 1);
    sx4 += __shfl_xor_sync(0xffffffffu, sx4, 2);
    if (p_idx == 0) sm_sx_q4[ch][l] = sx4;
    __syncthreads();

    if (warp_global >= count) return;

    int g_q2 = lane >> 1;
    int g0 = lane >> 2;
    int g1 = (lane + 32) >> 2;
    float sx_q2 = sm_sx_q2[lane];
    float sx4_0 = sm_sx_q4[0][lane];
    float sx4_1 = sm_sx_q4[1][lane];

    for (int j = warp_global; j < count; j += total_warps) {
        int n_cur = active_ids[j];
        // Issue all 3 independent 128-bit weight loads back-to-back (zero double-buffer reg bloat -> 32 warps/SM!)
        uint4 lo_cur = __ldg((const uint4*)(w1_lo + (long long)n_cur * 128) + lane);
        const uint4* qw3_r = (const uint4*)(qweight_w3 + (long long)n_cur * 256);
        uint4 q3_0_cur = __ldg(qw3_r + lane);
        uint4 q3_1_cur = __ldg(qw3_r + lane + 32);
        float s1_cur = bf16_to_f32(__ldg(scales_w1 + (long long)n_cur * 16 + g_q2));
        float s3_0_cur = bf16_to_f32(__ldg(scales_w3 + (long long)n_cur * 16 + g0));
        float z3_0_cur = bf16_to_f32(__ldg(zeros_w3  + (long long)n_cur * 16 + g0));
        float s3_1_cur = bf16_to_f32(__ldg(scales_w3 + (long long)n_cur * 16 + g1));
        float z3_1_cur = bf16_to_f32(__ldg(zeros_w3  + (long long)n_cur * 16 + g1));

        // 1. Exact 2-bit LSB refine for W1 (overlaps with q3_0/q3_1 arrival!)
        unsigned int ah0 = 0u, ah1 = 0u;
        ah0 = dot_word16_q2_h2(lo_cur.x, sm_x_q2[0][lane], sm_x_q2[1][lane], ah0);
        ah0 = dot_word16_q2_h2(lo_cur.y, sm_x_q2[2][lane], sm_x_q2[3][lane], ah0);
        ah1 = dot_word16_q2_h2(lo_cur.z, sm_x_q2[4][lane], sm_x_q2[5][lane], ah1);
        ah1 = dot_word16_q2_h2(lo_cur.w, sm_x_q2[6][lane], sm_x_q2[7][lane], ah1);
        float delta_lo = warp_reduce_sum(s1_cur * fmaf(0.5f, sx_q2, h2_sum_to_f32(ah0) + h2_sum_to_f32(ah1)));

        // 2. Exact 4-bit W3 dot product
        unsigned int wh0 = 0u, wh1 = 0u;
        wh0 = dot_word8_lop3_h2(q3_0_cur.x, sm_x_q4[0][0][lane], wh0);
        wh0 = dot_word8_lop3_h2(q3_0_cur.y, sm_x_q4[0][1][lane], wh0);
        wh0 = dot_word8_lop3_h2(q3_0_cur.z, sm_x_q4[0][2][lane], wh0);
        wh0 = dot_word8_lop3_h2(q3_0_cur.w, sm_x_q4[0][3][lane], wh0);
        float u_val = s3_0_cur * fmaf(8.0f - z3_0_cur, sx4_0, h2_sum_to_f32(wh0));

        wh1 = dot_word8_lop3_h2(q3_1_cur.x, sm_x_q4[1][0][lane], wh1);
        wh1 = dot_word8_lop3_h2(q3_1_cur.y, sm_x_q4[1][1][lane], wh1);
        wh1 = dot_word8_lop3_h2(q3_1_cur.z, sm_x_q4[1][2][lane], wh1);
        wh1 = dot_word8_lop3_h2(q3_1_cur.w, sm_x_q4[1][3][lane], wh1);
        u_val = fmaf(s3_1_cur, fmaf(8.0f - z3_1_cur, sx4_1, h2_sum_to_f32(wh1)), u_val);
        u_val = warp_reduce_sum(u_val);

        if (lane == 0) {
            float y_exact = active_y_msb2[j] + delta_lo;
            float s_val = use_poly ? poly_silu(y_exact) : exact_silu(y_exact);
            active_act[j] = f32_to_bf16(s_val * u_val);
        }
    }
}

// ============================================================================
// 23. Experiment 5: Zero-Loss Non-MLP Megakernel Fusions (B=1)
//     1) fused_embed_rope_gather_b1_kernel (1-block Embed + 4x RoPE gather)
//     2) c2f_proj_128_b1_kernel (1-launch 16-block Split-K BF16 GEMV x @ V_proj)
//     3) sandwich_norm_residual_b1_2048_kernel (1-block L2-resident epilogue)
// ============================================================================
extern "C" __global__ void fused_embed_rope_gather_b1_kernel(
    const long long* __restrict__ token_id,         // (1,) int64
    const int* __restrict__ positions,              // (1,) int32
    const unsigned short* __restrict__ embed_tokens,// (V, 2048) BF16
    const float* __restrict__ full_cos,             // (max_seq, rope_dim) FP32
    const float* __restrict__ full_sin,             // (max_seq, rope_dim) FP32
    const float* __restrict__ slid_cos,             // (max_seq, rope_dim) FP32
    const float* __restrict__ slid_sin,             // (max_seq, rope_dim) FP32
    unsigned short* __restrict__ out_h,             // (1, 2048) BF16
    float* __restrict__ out_fcos,                   // (1, rope_dim) FP32
    float* __restrict__ out_fsin,                   // (1, rope_dim) FP32
    float* __restrict__ out_scos,                   // (1, rope_dim) FP32
    float* __restrict__ out_ssin,                   // (1, rope_dim) FP32
    int rope_dim
) {
    int tid = threadIdx.x;  // 0..255
    long long tok = token_id[0];
    ((uint4*)out_h)[tid] = ((const uint4*)(embed_tokens + tok * 2048))[tid];

    if (tid < rope_dim) {
        int pos = positions[0];
        long long off = (long long)pos * rope_dim + tid;
        out_fcos[tid] = full_cos[off];
        out_fsin[tid] = full_sin[off];
        out_scos[tid] = slid_cos[off];
        out_ssin[tid] = slid_sin[off];
    }
}

// Pure-NVRTC 1-launch Split-K (16 blocks x 128 threads) BF16 GEMV: q = x (1, 2048) @ V_proj (2048, 128)
// Deterministic last-block reduction via __threadfence() + self-resetting done_cnt (100% CUDAGraph-safe!)
extern "C" __global__ void c2f_proj_128_b1_kernel(
    const unsigned short* __restrict__ x,           // (1, 2048) BF16
    const unsigned short* __restrict__ V_proj,      // (2048, 128) BF16 row-major
    unsigned short* __restrict__ q_out,             // (1, 128) BF16
    float* __restrict__ q_partial,                  // (16, 128) FP32 scratch
    int* __restrict__ done_cnt                      // (1,) int32 initialized to 0, self-resetting
) {
    int tid = threadIdx.x;     // 0..127 -> output column r
    int bx = blockIdx.x;       // 0..15  -> K slice [bx*128 .. bx*128+127]
    int k0 = bx * 128;

    __shared__ float sm_x[128];
    sm_x[tid] = bf16_to_f32(x[k0 + tid]);
    __syncthreads();

    const unsigned short* v_col = V_proj + (long long)k0 * 128 + tid;
    float acc = 0.0f;
    #pragma unroll 4
    for (int k = 0; k < 128; ++k) {
        acc = fmaf(sm_x[k], bf16_to_f32(__ldg(v_col + k * 128)), acc);
    }

    q_partial[bx * 128 + tid] = acc;
    __threadfence();
    __syncthreads();

    __shared__ int is_last;
    if (tid == 0) {
        int prev = atomicAdd(done_cnt, 1);
        is_last = (prev == 15) ? 1 : 0;
    }
    __syncthreads();

    if (is_last) {
        volatile const float* qp_v = (volatile const float*)q_partial;
        float total = 0.0f;
        #pragma unroll
        for (int b = 0; b < 16; ++b) {
            total += qp_v[b * 128 + tid];
        }
        q_out[tid] = f32_to_bf16(total);
        __syncthreads();
        if (tid == 0) done_cnt[0] = 0;
    }
}

// 1-block (256 threads x 8 elems = 2048) L2-resident Sandwich Norm + Residual epilogue
extern "C" __global__ void sandwich_norm_residual_b1_2048_kernel(
    const unsigned short* __restrict__ op_out,      // (1, 2048) BF16
    const unsigned short* __restrict__ post_norm_w, // (2048,) BF16
    const unsigned short* __restrict__ residual,    // (1, 2048) BF16
    unsigned short* __restrict__ out,               // (1, 2048) BF16
    float eps
) {
    int tid = threadIdx.x;     // 0..255
    int warp_id = tid >> 5;
    int lane = tid & 31;

    __shared__ float smem[8];

    float yf[8];
    unpack_uint4_bf16(((const uint4*)op_out)[tid], yf);
    float ss = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) ss = fmaf(yf[j], yf[j], ss);
    ss = warp_reduce_sum(ss);
    if (lane == 0) smem[warp_id] = ss;
    __syncthreads();

    if (warp_id == 0) {
        float val = (lane < 8) ? smem[lane] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane == 0) smem[0] = rsqrtf(val / 2048.0f + eps);
    }
    __syncthreads();
    float inv_rms = smem[0];

    float pw[8], rf[8], res_new[8];
    unpack_uint4_bf16(((const uint4*)post_norm_w)[tid], pw);
    unpack_uint4_bf16(((const uint4*)residual)[tid], rf);
    #pragma unroll
    for (int j = 0; j < 8; ++j) res_new[j] = fmaf(yf[j] * inv_rms, pw[j], rf[j]);
    ((uint4*)out)[tid] = pack_uint4_bf16(res_new);
}

// ============================================================================
// 24. Experiment 6: Fused Conv in_proj (W4A16 & W3A16) + ShortConv L=7 + C*y Sparse Compact
// ============================================================================
extern "C" __global__ void fused_conv_inproj_shortconv_l7_sparse_w4a16_kernel(
    const unsigned short* __restrict__ x_norm,       // (1, 2048) BF16
    const unsigned int* __restrict__ qweight_bcx,    // (6144, 256) int32 interleaved [B, C, x]
    const unsigned short* __restrict__ scales_bcx,   // (6144, 16) BF16
    const unsigned short* __restrict__ zeros_bcx,    // (6144, 16) BF16
    unsigned short* __restrict__ conv_state,         // (1, 2048, 7) BF16 in-place
    const unsigned short* __restrict__ conv_weight,  // (2048, 7) BF16
    int* __restrict__ active_ids,                    // (2048,) int32
    unsigned short* __restrict__ active_vals,        // (2048,) BF16
    int* __restrict__ active_count,                  // (1,) int32
    int D,
    float conv_thresh
) {
    int tid = threadIdx.x;     // 0..255 (8 warps)
    int warp_id = tid >> 5;
    int lane = tid & 31;

    __shared__ uint4 sm_x[2][4][32];
    __shared__ float sm_sx[2][32];

    float xf[8];
    unpack_uint4_bf16(((const uint4*)x_norm)[tid], xf);
    int i_idx = tid >> 2;
    int p_idx = tid & 3;
    int ch = i_idx >> 5;
    int l = i_idx & 31;
    sm_x[ch][p_idx][l] = make_uint4(
        pack_f32_to_h2(xf[0], xf[4]), pack_f32_to_h2(xf[1], xf[5]),
        pack_f32_to_h2(xf[2], xf[6]), pack_f32_to_h2(xf[3], xf[7])
    );
    float sx = ((xf[0] + xf[1]) + (xf[2] + xf[3])) + ((xf[4] + xf[5]) + (xf[6] + xf[7]));
    sx += __shfl_xor_sync(0xffffffffu, sx, 1);
    sx += __shfl_xor_sync(0xffffffffu, sx, 2);
    if (p_idx == 0) sm_sx[ch][l] = sx;
    __syncthreads();

    int rows_per_blk = (D + gridDim.x - 1) / gridDim.x;
    int r0 = blockIdx.x * rows_per_blk;
    int r1 = r0 + rows_per_blk;
    if (r1 > D) r1 = D;

    int g0 = lane >> 2;
    int g1 = (lane + 32) >> 2;
    float sx0 = sm_sx[0][lane];
    float sx1 = sm_sx[1][lane];

    for (int d = r0 + warp_id; d < r1; d += 8) {
        int base_r = 3 * d;
        float vals[3];
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            int row = base_r + k;
            const uint4* qwr = (const uint4*)(qweight_bcx + (long long)row * 256);
            uint4 q0 = __ldg(qwr + lane);
            uint4 q1 = __ldg(qwr + lane + 32);
            const unsigned short* scr = scales_bcx + (long long)row * 16;
            const unsigned short* zrr = zeros_bcx  + (long long)row * 16;
            float s0 = bf16_to_f32(__ldg(scr + g0)), z0 = bf16_to_f32(__ldg(zrr + g0));
            float s1 = bf16_to_f32(__ldg(scr + g1)), z1 = bf16_to_f32(__ldg(zrr + g1));

            unsigned int ah0 = 0u;
            ah0 = dot_word8_lop3_h2(q0.x, sm_x[0][0][lane], ah0);
            ah0 = dot_word8_lop3_h2(q0.y, sm_x[0][1][lane], ah0);
            ah0 = dot_word8_lop3_h2(q0.z, sm_x[0][2][lane], ah0);
            ah0 = dot_word8_lop3_h2(q0.w, sm_x[0][3][lane], ah0);
            float acc = s0 * fmaf(8.0f - z0, sx0, h2_sum_to_f32(ah0));

            unsigned int ah1 = 0u;
            ah1 = dot_word8_lop3_h2(q1.x, sm_x[1][0][lane], ah1);
            ah1 = dot_word8_lop3_h2(q1.y, sm_x[1][1][lane], ah1);
            ah1 = dot_word8_lop3_h2(q1.z, sm_x[1][2][lane], ah1);
            ah1 = dot_word8_lop3_h2(q1.w, sm_x[1][3][lane], ah1);
            acc = fmaf(s1, fmaf(8.0f - z1, sx1, h2_sum_to_f32(ah1)), acc);

            vals[k] = warp_reduce_sum(acc);
        }

        if (lane == 0) {
            float b_gate = bf16_to_f32(f32_to_bf16(vals[0]));
            float c_gate = bf16_to_f32(f32_to_bf16(vals[1]));
            float x_in   = bf16_to_f32(f32_to_bf16(vals[2]));
            unsigned short bx_h = f32_to_bf16(b_gate * x_in);

            unsigned short* st = conv_state + (long long)d * 7;
            const unsigned short* cw = conv_weight + (long long)d * 7;

            unsigned short s0 = st[1], s1 = st[2], s2 = st[3];
            unsigned short s3 = st[4], s4 = st[5], s5 = st[6], s6 = bx_h;
            st[0] = s0; st[1] = s1; st[2] = s2;
            st[3] = s3; st[4] = s4; st[5] = s5; st[6] = s6;

            float y = 0.0f;
            y = fmaf(bf16_to_f32(s0), bf16_to_f32(cw[0]), y);
            y = fmaf(bf16_to_f32(s1), bf16_to_f32(cw[1]), y);
            y = fmaf(bf16_to_f32(s2), bf16_to_f32(cw[2]), y);
            y = fmaf(bf16_to_f32(s3), bf16_to_f32(cw[3]), y);
            y = fmaf(bf16_to_f32(s4), bf16_to_f32(cw[4]), y);
            y = fmaf(bf16_to_f32(s5), bf16_to_f32(cw[5]), y);
            y = fmaf(bf16_to_f32(s6), bf16_to_f32(cw[6]), y);

            float y_val = y * c_gate;
            if (fabsf(y_val) >= conv_thresh) {
                int idx = atomicAdd(active_count, 1);
                active_ids[idx] = d;
                active_vals[idx] = f32_to_bf16(y_val);
            }
        }
    }
}

extern "C" __global__ void fused_conv_inproj_shortconv_l7_sparse_w3a16_kernel(
    const unsigned short* __restrict__ x_norm,       // (1, 2048) BF16
    const unsigned int* __restrict__ q_lo_bcx,       // (6144, 128) int32 interleaved [B, C, x]
    const unsigned int* __restrict__ q_hi_bcx,       // (6144, 64) int32
    const unsigned short* __restrict__ scales_bcx,   // (6144, 32) BF16 (group_size=64)
    const unsigned short* __restrict__ zeros_bcx,    // (6144, 32) BF16
    unsigned short* __restrict__ conv_state,         // (1, 2048, 7) BF16 in-place
    const unsigned short* __restrict__ conv_weight,  // (2048, 7) BF16
    int* __restrict__ active_ids,                    // (2048,) int32
    unsigned short* __restrict__ active_vals,        // (2048,) BF16
    int* __restrict__ active_count,                  // (1,) int32
    int D,
    float conv_thresh
) {
    int tid = threadIdx.x;     // 0..255 (8 warps)
    int warp_id = tid >> 5;
    int lane = tid & 31;

    __shared__ uint4 sm_x[8][32];
    __shared__ float sm_sx[32];

    float xf[8];
    unpack_uint4_bf16(((const uint4*)x_norm)[tid], xf);
    stage_x_w3_k2048_smem(xf, tid, sm_x, sm_sx);
    __syncthreads();

    int rows_per_blk = (D + gridDim.x - 1) / gridDim.x;
    int r0 = blockIdx.x * rows_per_blk;
    int r1 = r0 + rows_per_blk;
    if (r1 > D) r1 = D;

    float sx_l = sm_sx[lane];

    for (int d = r0 + warp_id; d < r1; d += 8) {
        int base_r = 3 * d;
        float vals[3];
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            int row = base_r + k;
            uint4 lo = __ldg((const uint4*)(q_lo_bcx + (long long)row * 128) + lane);
            uint2 hi = __ldg((const uint2*)(q_hi_bcx + (long long)row * 64)  + lane);
            float s = bf16_to_f32(__ldg(scales_bcx + (long long)row * 32 + lane));
            float z = bf16_to_f32(__ldg(zeros_bcx  + (long long)row * 32 + lane));

            unsigned int ah0 = 0u, ah1 = 0u;
            ah0 = dot_word16_w3_h2(lo.x, hi.x & 0xFFFFu, sm_x[0][lane], sm_x[1][lane], ah0);
            ah0 = dot_word16_w3_h2(lo.y, hi.x >> 16,     sm_x[2][lane], sm_x[3][lane], ah0);
            ah1 = dot_word16_w3_h2(lo.z, hi.y & 0xFFFFu, sm_x[4][lane], sm_x[5][lane], ah1);
            ah1 = dot_word16_w3_h2(lo.w, hi.y >> 16,     sm_x[6][lane], sm_x[7][lane], ah1);

            float acc = s * fmaf(4.0f - z, sx_l, h2_sum_to_f32(ah0) + h2_sum_to_f32(ah1));
            vals[k] = warp_reduce_sum(acc);
        }

        if (lane == 0) {
            float b_gate = bf16_to_f32(f32_to_bf16(vals[0]));
            float c_gate = bf16_to_f32(f32_to_bf16(vals[1]));
            float x_in   = bf16_to_f32(f32_to_bf16(vals[2]));
            unsigned short bx_h = f32_to_bf16(b_gate * x_in);

            unsigned short* st = conv_state + (long long)d * 7;
            const unsigned short* cw = conv_weight + (long long)d * 7;

            unsigned short s0 = st[1], s1 = st[2], s2 = st[3];
            unsigned short s3 = st[4], s4 = st[5], s5 = st[6], s6 = bx_h;
            st[0] = s0; st[1] = s1; st[2] = s2;
            st[3] = s3; st[4] = s4; st[5] = s5; st[6] = s6;

            float y = 0.0f;
            y = fmaf(bf16_to_f32(s0), bf16_to_f32(cw[0]), y);
            y = fmaf(bf16_to_f32(s1), bf16_to_f32(cw[1]), y);
            y = fmaf(bf16_to_f32(s2), bf16_to_f32(cw[2]), y);
            y = fmaf(bf16_to_f32(s3), bf16_to_f32(cw[3]), y);
            y = fmaf(bf16_to_f32(s4), bf16_to_f32(cw[4]), y);
            y = fmaf(bf16_to_f32(s5), bf16_to_f32(cw[5]), y);
            y = fmaf(bf16_to_f32(s6), bf16_to_f32(cw[6]), y);

            float y_val = y * c_gate;
            if (fabsf(y_val) >= conv_thresh) {
                int idx = atomicAdd(active_count, 1);
                active_ids[idx] = d;
                active_vals[idx] = f32_to_bf16(y_val);
            }
        }
    }
}

// ============================================================================
// 25. Experiment 7: 1-Bit Sign Scout W1_b1 (~10 us) -> 3-Bit Exact Refine + ReThresh + 4-Bit W3
//     q4 = 8 * b1 + r3  (b1 in {0,1}, r3 in {0..7}, group_size=128)
//     Phase 1: y_1bit  = sum_g s_g * (8*dot(b1, x_g) + (3.5 - z_g)*sum(x_g))
//     Phase 2: y_exact = y_1bit + sum_g s_g * (dot(r3 - 4, x_g) + 0.5*sum(x_g))
//                      == sum_g s_g * (8*b1 + r3 - z_g) . x_g  (100% BIT-EXACT 4-BIT W1!)
// ============================================================================
__device__ __forceinline__ unsigned int dot_word16_b1_h2(
    unsigned int b1_16,
    uint4 xh0,
    uint4 xh1,
    unsigned int acc_h2
) {
    const unsigned int MASK_B1 = 0x00010001u;
    const unsigned int BIAS    = 0x64006400u;
    // Bit k (0..7) -> bit k; bit k+8 (8..15) -> bit k+16
    unsigned int bp = (b1_16 & 0x00FFu) | ((b1_16 & 0xFF00u) << 8);
    unsigned int h, q;

    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(h) : "r"(bp),      "r"(MASK_B1), "r"(BIAS));
    asm("sub.f16x2 %0, %1, %2;" : "=r"(q) : "r"(h), "r"(BIAS));
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(acc_h2) : "r"(q), "r"(xh0.x), "r"(acc_h2));

    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(h) : "r"(bp >> 1), "r"(MASK_B1), "r"(BIAS));
    asm("sub.f16x2 %0, %1, %2;" : "=r"(q) : "r"(h), "r"(BIAS));
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(acc_h2) : "r"(q), "r"(xh0.y), "r"(acc_h2));

    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(h) : "r"(bp >> 2), "r"(MASK_B1), "r"(BIAS));
    asm("sub.f16x2 %0, %1, %2;" : "=r"(q) : "r"(h), "r"(BIAS));
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(acc_h2) : "r"(q), "r"(xh0.z), "r"(acc_h2));

    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(h) : "r"(bp >> 3), "r"(MASK_B1), "r"(BIAS));
    asm("sub.f16x2 %0, %1, %2;" : "=r"(q) : "r"(h), "r"(BIAS));
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(acc_h2) : "r"(q), "r"(xh0.w), "r"(acc_h2));

    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(h) : "r"(bp >> 4), "r"(MASK_B1), "r"(BIAS));
    asm("sub.f16x2 %0, %1, %2;" : "=r"(q) : "r"(h), "r"(BIAS));
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(acc_h2) : "r"(q), "r"(xh1.x), "r"(acc_h2));

    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(h) : "r"(bp >> 5), "r"(MASK_B1), "r"(BIAS));
    asm("sub.f16x2 %0, %1, %2;" : "=r"(q) : "r"(h), "r"(BIAS));
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(acc_h2) : "r"(q), "r"(xh1.y), "r"(acc_h2));

    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(h) : "r"(bp >> 6), "r"(MASK_B1), "r"(BIAS));
    asm("sub.f16x2 %0, %1, %2;" : "=r"(q) : "r"(h), "r"(BIAS));
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(acc_h2) : "r"(q), "r"(xh1.z), "r"(acc_h2));

    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(h) : "r"(bp >> 7), "r"(MASK_B1), "r"(BIAS));
    asm("sub.f16x2 %0, %1, %2;" : "=r"(q) : "r"(h), "r"(BIAS));
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(acc_h2) : "r"(q), "r"(xh1.w), "r"(acc_h2));
    return acc_h2;
}

// Kernel 1 (Exp 7): RMSNorm(x) -> Four-Russians 4-bit Bank-Conflict-Free LUT 1-bit Sign Scout W1_b1 (1.97 MB!) -> atomic compact
extern "C" __global__ void cascaded_w1_sign_scout_1bit_kernel(
    const unsigned short* __restrict__ x,            // (1, 2048) BF16
    const unsigned short* __restrict__ norm_w,       // (2048,) BF16
    const unsigned int* __restrict__ w1_b1,          // (inter, 64) int32 (1.97 MB!)
    const unsigned short* __restrict__ scales_w1,    // (inter, 16) BF16
    const unsigned short* __restrict__ zeros_w1,     // (inter, 16) BF16
    int* __restrict__ active_ids,                    // (inter,) int32
    float* __restrict__ active_y_1bit,               // (inter,) FP32
    int* __restrict__ active_count,                  // (1,) int32
    unsigned short* __restrict__ x_norm_out,         // optional (1, 2048) BF16 (may be NULL)
    int inter,
    float eps,
    float scout_thresh,
    int use_poly
) {
    int tid = threadIdx.x;     // 0..255 (8 warps)
    int warp_id = tid >> 5;
    int lane = tid & 31;

    __shared__ float smem_red[8];
    // Bank-conflict-free Four-Russians 4-bit LUT: sm_lut[chunk 0..15][nibble 0..15][lane 0..31] (32 KB)
    // Every lane l always hits bank l regardless of data-dependent nibble -> 0% bank conflicts!
    __shared__ float sm_lut[16][16][32];
    __shared__ float sm_sx[32];

    const uint4* xv = (const uint4*)x;
    const uint4* nw = (const uint4*)norm_w;
    float xf[8];
    unpack_uint4_bf16(xv[tid], xf);
    float ss = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) ss = fmaf(xf[j], xf[j], ss);
    ss = warp_reduce_sum(ss);
    if (lane == 0) smem_red[warp_id] = ss;
    __syncthreads();

    if (warp_id == 0) {
        float val = (lane < 8) ? smem_red[lane] : 0.0f;
        val = warp_reduce_sum(val);
        if (lane == 0) smem_red[0] = rsqrtf(val / 2048.0f + eps);
    }
    __syncthreads();
    float inv_rms = smem_red[0];

    float wf[8], nf[8];
    unpack_uint4_bf16(nw[tid], wf);
    #pragma unroll
    for (int j = 0; j < 8; ++j) nf[j] = xf[j] * inv_rms * wf[j];

    if (blockIdx.x == 0 && x_norm_out != 0) {
        ((uint4*)x_norm_out)[tid] = pack_uint4_bf16(nf);
    }

    // Build 2 Four-Russians 4-element LUTs per thread (512 chunks total across 256 threads)
    int lane_g = tid >> 3;         // 0..31
    int c0 = (tid & 7) * 2;        // 0, 2, ..., 14
    int c1 = c0 + 1;               // 1, 3, ..., 15

    float a0 = nf[0], a1 = nf[1], a2 = nf[2], a3 = nf[3];
    float s01 = a0 + a1, s23 = a2 + a3;
    sm_lut[c0][0][lane_g]  = 0.0f;      sm_lut[c0][1][lane_g]  = a0;
    sm_lut[c0][2][lane_g]  = a1;        sm_lut[c0][3][lane_g]  = s01;
    sm_lut[c0][4][lane_g]  = a2;        sm_lut[c0][5][lane_g]  = a0 + a2;
    sm_lut[c0][6][lane_g]  = a1 + a2;   sm_lut[c0][7][lane_g]  = s01 + a2;
    sm_lut[c0][8][lane_g]  = a3;        sm_lut[c0][9][lane_g]  = a0 + a3;
    sm_lut[c0][10][lane_g] = a1 + a3;   sm_lut[c0][11][lane_g] = s01 + a3;
    sm_lut[c0][12][lane_g] = s23;       sm_lut[c0][13][lane_g] = a0 + s23;
    sm_lut[c0][14][lane_g] = a1 + s23;  sm_lut[c0][15][lane_g] = s01 + s23;

    float b0 = nf[4], b1 = nf[5], b2 = nf[6], b3 = nf[7];
    float t01 = b0 + b1, t23 = b2 + b3;
    sm_lut[c1][0][lane_g]  = 0.0f;      sm_lut[c1][1][lane_g]  = b0;
    sm_lut[c1][2][lane_g]  = b1;        sm_lut[c1][3][lane_g]  = t01;
    sm_lut[c1][4][lane_g]  = b2;        sm_lut[c1][5][lane_g]  = b0 + b2;
    sm_lut[c1][6][lane_g]  = b1 + b2;   sm_lut[c1][7][lane_g]  = t01 + b2;
    sm_lut[c1][8][lane_g]  = b3;        sm_lut[c1][9][lane_g]  = b0 + b3;
    sm_lut[c1][10][lane_g] = b1 + b3;   sm_lut[c1][11][lane_g] = t01 + b3;
    sm_lut[c1][12][lane_g] = t23;       sm_lut[c1][13][lane_g] = b0 + t23;
    sm_lut[c1][14][lane_g] = b1 + t23;  sm_lut[c1][15][lane_g] = t01 + t23;

    float sx = (s01 + s23) + (t01 + t23);
    sx += __shfl_xor_sync(0xffffffffu, sx, 1);
    sx += __shfl_xor_sync(0xffffffffu, sx, 2);
    sx += __shfl_xor_sync(0xffffffffu, sx, 4);
    if ((tid & 7) == 0) sm_sx[lane_g] = sx;
    __syncthreads();

    int rows_per_blk = (inter + gridDim.x - 1) / gridDim.x;
    int r0 = blockIdx.x * rows_per_blk;
    int r1 = r0 + rows_per_blk;
    if (r1 > inter) r1 = inter;

    int g = lane >> 1;
    float sx_l = sm_sx[lane];

    int n = r0 + warp_id;
    if (n < r1) {
        uint2 b_cur = __ldg((const uint2*)(w1_b1 + (long long)n * 64) + lane);
        float s_cur = bf16_to_f32(__ldg(scales_w1 + (long long)n * 16 + g));
        float z_cur = bf16_to_f32(__ldg(zeros_w1  + (long long)n * 16 + g));

        for (; n < r1; n += 8) {
            int n_nxt = n + 8;
            uint2 b_nxt;
            float s_nxt = 0.0f, z_nxt = 0.0f;
            if (n_nxt < r1) {
                b_nxt = __ldg((const uint2*)(w1_b1 + (long long)n_nxt * 64) + lane);
                s_nxt = bf16_to_f32(__ldg(scales_w1 + (long long)n_nxt * 16 + g));
                z_nxt = bf16_to_f32(__ldg(zeros_w1  + (long long)n_nxt * 16 + g));
            }

            // ONLY 16 bank-conflict-free LDS + 15 FADD for 64 1-bit weights!
            float dot_b1 =
                ((sm_lut[0][(b_cur.x)       & 15u][lane] + sm_lut[1][(b_cur.x >> 4)  & 15u][lane]) +
                 (sm_lut[2][(b_cur.x >> 8)  & 15u][lane] + sm_lut[3][(b_cur.x >> 12) & 15u][lane])) +
                ((sm_lut[4][(b_cur.x >> 16) & 15u][lane] + sm_lut[5][(b_cur.x >> 20) & 15u][lane]) +
                 (sm_lut[6][(b_cur.x >> 24) & 15u][lane] + sm_lut[7][(b_cur.x >> 28) & 15u][lane])) +
                ((sm_lut[8][(b_cur.y)       & 15u][lane] + sm_lut[9][(b_cur.y >> 4)  & 15u][lane]) +
                 (sm_lut[10][(b_cur.y >> 8) & 15u][lane] + sm_lut[11][(b_cur.y >> 12)& 15u][lane])) +
                ((sm_lut[12][(b_cur.y >> 16)& 15u][lane] + sm_lut[13][(b_cur.y >> 20)& 15u][lane]) +
                 (sm_lut[14][(b_cur.y >> 24)& 15u][lane] + sm_lut[15][(b_cur.y >> 28)& 15u][lane]));

            float y_part = s_cur * fmaf(3.5f - z_cur, sx_l, 8.0f * dot_b1);
            float y_1bit = warp_reduce_sum(y_part);
            if (lane == 0) {
                float s_val = use_poly ? poly_silu(y_1bit) : exact_silu(y_1bit);
                if (fabsf(s_val) >= scout_thresh) {
                    int idx = atomicAdd(active_count, 1);
                    active_ids[idx] = n;
                    active_y_1bit[idx] = y_1bit;
                }
            }
            b_cur = b_nxt; s_cur = s_nxt; z_cur = z_nxt;
        }
    }
}

// Kernel 2 (Exp 7): Fused 3-bit W1_r3 Exact Refine -> Re-Threshold -> Conditional 4-bit W3 + SwiGLU!
extern "C" __global__ void fused_w1_r3_refine_rethresh_w3_w4a16_kernel(
    const unsigned short* __restrict__ x_norm,       // (1, 2048) BF16
    const int* __restrict__ cand_ids,                // (inter,) int32
    const float* __restrict__ cand_y_1bit,           // (inter,) FP32
    const int* __restrict__ cand_count,              // (1,) int32
    const unsigned int* __restrict__ w1_r3_lo,       // (inter, 128) int32
    const unsigned int* __restrict__ w1_r3_hi,       // (inter, 64) int32
    const unsigned short* __restrict__ scales_w1,    // (inter, 16) BF16
    const unsigned int* __restrict__ qweight_w3,     // (inter, 256) int32
    const unsigned short* __restrict__ scales_w3,    // (inter, 16) BF16
    const unsigned short* __restrict__ zeros_w3,     // (inter, 16) BF16
    int* __restrict__ out_ids,                       // (inter,) int32
    unsigned short* __restrict__ out_act,            // (inter,) BF16
    int* __restrict__ out_count,                     // (1,) int32
    float exact_thresh,
    int use_poly
) {
    int count = cand_count[0];
    if (count <= 0) return;

    int tid = threadIdx.x;     // 0..255 (8 warps)
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int warp_global = blockIdx.x * 8 + warp_id;
    int total_warps = gridDim.x * 8;

    __shared__ uint4 sm_x_q2[8][32];
    __shared__ float sm_sx_q2[32];
    __shared__ uint4 sm_x_q4[2][4][32];
    __shared__ float sm_sx_q4[2][32];

    float xf[8];
    unpack_uint4_bf16(((const uint4*)x_norm)[tid], xf);
    stage_x_w3_k2048_smem(xf, tid, sm_x_q2, sm_sx_q2);

    int i_idx = tid >> 2;
    int p_idx = tid & 3;
    int ch = i_idx >> 5;
    int l = i_idx & 31;
    sm_x_q4[ch][p_idx][l] = make_uint4(
        pack_f32_to_h2(xf[0], xf[4]), pack_f32_to_h2(xf[1], xf[5]),
        pack_f32_to_h2(xf[2], xf[6]), pack_f32_to_h2(xf[3], xf[7])
    );
    float sx4 = ((xf[0] + xf[1]) + (xf[2] + xf[3])) + ((xf[4] + xf[5]) + (xf[6] + xf[7]));
    sx4 += __shfl_xor_sync(0xffffffffu, sx4, 1);
    sx4 += __shfl_xor_sync(0xffffffffu, sx4, 2);
    if (p_idx == 0) sm_sx_q4[ch][l] = sx4;
    __syncthreads();

    if (warp_global >= count) return;

    int g_q2 = lane >> 1;
    int g0 = lane >> 2;
    int g1 = (lane + 32) >> 2;
    float sx_q2 = sm_sx_q2[lane];
    float sx4_0 = sm_sx_q4[0][lane];
    float sx4_1 = sm_sx_q4[1][lane];

    for (int j = warp_global; j < count; j += total_warps) {
        int row = cand_ids[j];
        // 1. Exact 3-bit remainder refine for W1
        uint4 lo = __ldg((const uint4*)(w1_r3_lo + (long long)row * 128) + lane);
        uint2 hi = __ldg((const uint2*)(w1_r3_hi + (long long)row * 64)  + lane);
        float s1 = bf16_to_f32(__ldg(scales_w1 + (long long)row * 16 + g_q2));

        unsigned int ah0 = 0u, ah1 = 0u;
        ah0 = dot_word16_w3_h2(lo.x, hi.x & 0xFFFFu, sm_x_q2[0][lane], sm_x_q2[1][lane], ah0);
        ah0 = dot_word16_w3_h2(lo.y, hi.x >> 16,     sm_x_q2[2][lane], sm_x_q2[3][lane], ah0);
        ah1 = dot_word16_w3_h2(lo.z, hi.y & 0xFFFFu, sm_x_q2[4][lane], sm_x_q2[5][lane], ah1);
        ah1 = dot_word16_w3_h2(lo.w, hi.y >> 16,     sm_x_q2[6][lane], sm_x_q2[7][lane], ah1);
        float delta_r3 = warp_reduce_sum(s1 * fmaf(0.5f, sx_q2, h2_sum_to_f32(ah0) + h2_sum_to_f32(ah1)));

        // 2. Re-threshold at exact 4-bit W1 BEFORE reading W3!
        float s_val = 0.0f;
        int pass = 0;
        if (lane == 0) {
            float y_exact = cand_y_1bit[j] + delta_r3;
            s_val = use_poly ? poly_silu(y_exact) : exact_silu(y_exact);
            pass = (fabsf(s_val) >= exact_thresh) ? 1 : 0;
        }
        pass = __shfl_sync(0xffffffffu, pass, 0);
        if (!pass) continue;

        // 3. Exact 4-bit W3 dot product ONLY for exact survivors!
        const uint4* qw3_r = (const uint4*)(qweight_w3 + (long long)row * 256);
        uint4 q3_0 = __ldg(qw3_r + lane);
        uint4 q3_1 = __ldg(qw3_r + lane + 32);
        float s3_0 = bf16_to_f32(__ldg(scales_w3 + (long long)row * 16 + g0));
        float z3_0 = bf16_to_f32(__ldg(zeros_w3  + (long long)row * 16 + g0));
        float s3_1 = bf16_to_f32(__ldg(scales_w3 + (long long)row * 16 + g1));
        float z3_1 = bf16_to_f32(__ldg(zeros_w3  + (long long)row * 16 + g1));

        unsigned int wh0 = 0u, wh1 = 0u;
        wh0 = dot_word8_lop3_h2(q3_0.x, sm_x_q4[0][0][lane], wh0);
        wh0 = dot_word8_lop3_h2(q3_0.y, sm_x_q4[0][1][lane], wh0);
        wh0 = dot_word8_lop3_h2(q3_0.z, sm_x_q4[0][2][lane], wh0);
        wh0 = dot_word8_lop3_h2(q3_0.w, sm_x_q4[0][3][lane], wh0);
        float u_val = s3_0 * fmaf(8.0f - z3_0, sx4_0, h2_sum_to_f32(wh0));

        wh1 = dot_word8_lop3_h2(q3_1.x, sm_x_q4[1][0][lane], wh1);
        wh1 = dot_word8_lop3_h2(q3_1.y, sm_x_q4[1][1][lane], wh1);
        wh1 = dot_word8_lop3_h2(q3_1.z, sm_x_q4[1][2][lane], wh1);
        wh1 = dot_word8_lop3_h2(q3_1.w, sm_x_q4[1][3][lane], wh1);
        u_val = fmaf(s3_1, fmaf(8.0f - z3_1, sx4_1, h2_sum_to_f32(wh1)), u_val);
        u_val = warp_reduce_sum(u_val);

        if (lane == 0) {
            int out_idx = atomicAdd(out_count, 1);
            out_ids[out_idx] = row;
            out_act[out_idx] = f32_to_bf16(s_val * u_val);
        }
    }
}
"""


_MOD: Optional[CudaModule] = None


def _get_module() -> CudaModule:
    global _MOD
    if _MOD is None:
        _MOD = compile_and_load(_CUDA_SOURCE, name="lfm3_megakernels")
    return _MOD


def _is_aligned16(*tensors: torch.Tensor) -> bool:
    for t in tensors:
        if (t.data_ptr() & 15) != 0:
            return False
    return True


def rmsnorm_bf16(
    x: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-5,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fused BF16 RMSNorm supporting 2D (B, D) or 3D (B, T, D) tensors."""
    if not x.is_contiguous():
        x = x.contiguous()
    if not weight.is_contiguous():
        weight = weight.contiguous()
    D = x.shape[-1]
    num_rows = x.numel() // D
    if out is None:
        out = torch.empty_like(x)

    mod = _get_module()
    if (D & 7) == 0 and _is_aligned16(x, weight, out):
        k = mod.get_kernel("rmsnorm_bf16_vec8_kernel")
        k.launch((num_rows,), (256,), (x, weight, out, D, float(eps)))
    else:
        k = mod.get_kernel("rmsnorm_bf16_scalar_kernel")
        k.launch((num_rows,), (256,), (x, weight, out, D, float(eps)))
    return out


def sandwich_norm_residual_bf16(
    x: torch.Tensor,
    weight: torch.Tensor,
    residual: torch.Tensor,
    eps: float = 1e-5,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fused `out = residual + rmsnorm(x, weight, eps)` in ONE kernel."""
    if not x.is_contiguous():
        x = x.contiguous()
    if not weight.is_contiguous():
        weight = weight.contiguous()
    if not residual.is_contiguous():
        residual = residual.contiguous()
    D = x.shape[-1]
    num_rows = x.numel() // D
    if out is None:
        out = torch.empty_like(x)

    mod = _get_module()
    if (D & 7) == 0 and _is_aligned16(x, weight, residual, out):
        k = mod.get_kernel("sandwich_norm_residual_bf16_vec8_kernel")
        k.launch((num_rows,), (256,), (x, weight, residual, out, D, float(eps)))
    else:
        k = mod.get_kernel("sandwich_norm_residual_bf16_scalar_kernel")
        k.launch((num_rows,), (256,), (x, weight, residual, out, D, float(eps)))
    return out


def lfm3_shortconv_decode_bf16(
    bcx: torch.Tensor,
    conv_state: torch.Tensor,
    conv_weight: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fused LFM3 ShortConv decode (kernel_size=7) with in-place conv_state update."""
    if not bcx.is_contiguous():
        bcx = bcx.contiguous()
    if not conv_weight.is_contiguous():
        conv_weight = conv_weight.contiguous()
    B = bcx.shape[0]
    D = bcx.shape[1] // 3
    if out is None:
        out = torch.empty((B, D), device=bcx.device, dtype=bcx.dtype)

    total = B * D
    threads = 256
    blocks = (total + threads - 1) // threads
    k = _get_module().get_kernel("lfm3_shortconv_decode_bf16_kernel")
    k.launch((blocks,), (threads,), (bcx, conv_state, conv_weight, out, B, D))
    return out


def fused_swiglu_bf16(
    gate_up: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    use_poly: bool = False,
) -> torch.Tensor:
    """Fused SwiGLU `silu(gate) * up` on `(..., 2*inter)` BF16 tensor."""
    if not gate_up.is_contiguous():
        gate_up = gate_up.contiguous()
    inter = gate_up.shape[-1] // 2
    num_rows = gate_up.numel() // (2 * inter)
    if out is None:
        out = torch.empty((*gate_up.shape[:-1], inter), device=gate_up.device, dtype=gate_up.dtype)

    mod = _get_module()
    threads = 256
    if (inter & 7) == 0 and _is_aligned16(gate_up, out):
        total = num_rows * (inter >> 3)
        blocks = (total + threads - 1) // threads
        k = mod.get_kernel("fused_swiglu_bf16_vec8_kernel")
        k.launch((blocks,), (threads,), (gate_up, out, num_rows, inter, int(bool(use_poly))))
    else:
        total = num_rows * inter
        blocks = (total + threads - 1) // threads
        k = mod.get_kernel("fused_swiglu_bf16_scalar_kernel")
        k.launch((blocks,), (threads,), (gate_up, out, num_rows, inter, int(bool(use_poly))))
    return out


def fused_qk_norm_partial_rope_kv_write_bf16(
    qkv_gate: torch.Tensor,
    q_norm_w: torch.Tensor,
    k_norm_w: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    eps: float = 1e-5,
    n_q_heads: int = 16,
    n_kv_heads: int = 4,
    head_dim: int = 128,
    q_out: Optional[torch.Tensor] = None,
    gate_out: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused Q/K RMSNorm + partial RoPE + paged KV cache write + gate copy."""
    if not qkv_gate.is_contiguous():
        qkv_gate = qkv_gate.contiguous()
    B = qkv_gate.shape[0]
    if q_out is None:
        q_out = torch.empty((B, n_q_heads, head_dim), device=qkv_gate.device, dtype=qkv_gate.dtype)
    if gate_out is None:
        gate_out = torch.empty((B, n_q_heads), device=qkv_gate.device, dtype=qkv_gate.dtype)

    k = _get_module().get_kernel("fused_qk_norm_partial_rope_kv_write_bf16_kernel")
    k.launch(
        (B, n_q_heads + n_kv_heads),
        (head_dim // 2,),
        (
            qkv_gate,
            q_norm_w,
            k_norm_w,
            cos,
            sin,
            k_cache,
            v_cache,
            slot_mapping,
            q_out,
            gate_out,
            n_q_heads,
            n_kv_heads,
            head_dim,
            float(eps),
        ),
    )
    return q_out, gate_out


def fused_paged_gqa_decode_gated_bf16(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    gate: torch.Tensor,
    out: Optional[torch.Tensor] = None,
    sliding_window: int = 0,
    block_size: int = 16,
) -> torch.Tensor:
    """FlashDecoding-style paged GQA decode + fused sigmoid(gate) output scaling."""
    if not q.is_contiguous():
        q = q.contiguous()
    if not gate.is_contiguous():
        gate = gate.contiguous()
    B, n_q_heads, head_dim = q.shape
    n_kv_heads = k_cache.shape[2]
    max_blocks = block_tables.shape[1]
    if out is None:
        out = torch.empty((B, n_q_heads * head_dim), device=q.device, dtype=q.dtype)

    mod = _get_module()
    if head_dim == 128 and _is_aligned16(q, k_cache, v_cache, out):
        k = mod.get_kernel("fused_paged_gqa_decode_gated_d128_kernel")
        k.launch(
            (n_q_heads, B),
            (256,),
            (
                q,
                k_cache,
                v_cache,
                block_tables,
                seq_lens,
                gate,
                out,
                n_q_heads,
                n_kv_heads,
                max_blocks,
                block_size,
                int(sliding_window),
            ),
        )
    else:
        k = mod.get_kernel("fused_paged_gqa_decode_gated_generic_kernel")
        k.launch(
            (n_q_heads, B),
            (32,),
            (
                q,
                k_cache,
                v_cache,
                block_tables,
                seq_lens,
                gate,
                out,
                n_q_heads,
                n_kv_heads,
                head_dim,
                max_blocks,
                block_size,
                int(sliding_window),
            ),
        )
    return out


_PREPACK_SCRATCH: dict = {}


def _get_prepack_scratch(device: torch.device, min_elems: int) -> Tuple[torch.Tensor, torch.Tensor]:
    cap = max(8 * 8192, min_elems)
    entry = _PREPACK_SCRATCH.get(device)
    if entry is None or entry[0].numel() < min_elems:
        # Store uint4s as int32 (4 int32 = 1 uint4 = 8 BF16s) -> cap // 2 int32s
        x_h2 = torch.empty((cap // 2,), device=device, dtype=torch.int32)
        sx = torch.empty((cap // 32,), device=device, dtype=torch.float32)
        entry = (x_h2, sx)
        _PREPACK_SCRATCH[device] = entry
    return entry


def int4_gemv_bf16(
    x: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Warp-specialized W4A16 group-128 INT4 GEMV supporting arbitrary B >= 1."""
    if not x.is_contiguous():
        x = x.contiguous()
    orig_shape = x.shape[:-1]
    K = x.shape[-1]
    B = x.numel() // K
    N = qweight.shape[0]
    if out is None:
        out = torch.empty((*orig_shape, N), device=x.device, dtype=x.dtype)

    mod = _get_module()
    if B == 1:
        if K == 2048:
            # 28-SM-exact grid: 84 blocks = 3 * 28 SMs, 8 warps/block -> ~239 GB/s!
            grid_x = min(84, (N + 7) // 8)
            k = mod.get_kernel("int4_gemv_bf16_b1_k2048_kernel")
            k.launch((grid_x,), (256,), (x, qweight, scales, zeros, out, N))
        else:
            grid_x = min(168, (N + 3) // 4)
            k = mod.get_kernel("int4_gemv_bf16_b1_kernel")
            k.launch((grid_x,), (128,), (x, qweight, scales, zeros, out, N, K))
    elif 2 <= B <= 8 and (K & 127) == 0:
        # Wave 5B: 1-weight-read, 1-unpack bit-exact multi-token LOP3+F16x2 GEMV (0-ULP vs B=1!)
        if K == 2048:
            grid_x = min(84, (N + 7) // 8)
            if B == 5:
                k = mod.get_kernel("int4_gemv_m5_lop3_k2048_kernel")
                k.launch((grid_x,), (256,), (x, qweight, scales, zeros, out, N), smem=5 * 4352)
            elif B == 4:
                k = mod.get_kernel("int4_gemv_m4_lop3_k2048_kernel")
                k.launch((grid_x,), (256,), (x, qweight, scales, zeros, out, N), smem=4 * 4352)
            else:
                k = mod.get_kernel("int4_gemv_m_lop3_k2048_kernel")
                k.launch((grid_x,), (256,), (x, qweight, scales, zeros, out, B, N), smem=B * 4352)
        else:
            grid_x = min(168, (N + 3) // 4)
            if B in (4, 5):
                x_h2, sx_buf = _get_prepack_scratch(x.device, B * K)
                total_c = B * (K >> 5)
                kp = mod.get_kernel("prepack_x_lop3_h2_kernel")
                kp.launch(((total_c + 255) // 256,), (256,), (x, x_h2, sx_buf, B, K))
                k = mod.get_kernel("int4_gemv_m5_lop3_genk_kernel" if B == 5 else "int4_gemv_m4_lop3_genk_kernel")
                k.launch((grid_x,), (128,), (x_h2, sx_buf, qweight, scales, zeros, out, N, K))
            else:
                k = mod.get_kernel("int4_gemv_m_lop3_genk_kernel")
                k.launch((grid_x,), (128,), (x, qweight, scales, zeros, out, B, N, K))
    else:
        grid_x = (N + 3) // 4
        grid_y = (B + 3) // 4
        k = mod.get_kernel("int4_gemv_bf16_batched_kernel")
        k.launch((grid_x, grid_y), (128,), (x, qweight, scales, zeros, out, B, N, K))
    return out


w4a16_gemv_m_bf16 = int4_gemv_bf16


_ARGMAX_SCRATCH: dict = {}


def _get_argmax_scratch(device: torch.device, min_batch: int, num_blocks: int = 256) -> Tuple[torch.Tensor, torch.Tensor]:
    key = (device, num_blocks)
    pair = _ARGMAX_SCRATCH.get(key)
    cap = max(128, min_batch)
    if pair is None or pair[0].shape[0] < min_batch:
        vals = torch.empty((cap, num_blocks), device=device, dtype=torch.float32)
        ids = torch.empty((cap, num_blocks), device=device, dtype=torch.int32)
        pair = (vals, ids)
        _ARGMAX_SCRATCH[key] = pair
    return pair


def dequant_int4_group128_cuda(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Zero-temp-allocation NVRTC CUDA kernel unpacking W4A16 group-128 directly to BF16."""
    N, k_words = qweight.shape
    K = k_words * 8
    if out is None:
        out = torch.empty((N, K), device=qweight.device, dtype=torch.bfloat16)

    total_words = N * k_words
    threads = 256
    blocks = (total_words + threads - 1) // threads
    k = _get_module().get_kernel("dequant_int4_group128_cuda_kernel")
    k.launch((blocks,), (threads,), (qweight, scales, zeros, out, N, K))
    return out


def w4a16_lm_head_argmax_bf16(
    x: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    out_ids: Optional[torch.Tensor] = None,
    scratch_vals: Optional[torch.Tensor] = None,
    scratch_ids: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fused W4A16 LM-head + argmax without materializing (B, V) logits (CUDAGraph-safe)."""
    if not x.is_contiguous():
        x = x.contiguous()
    B, K = x.shape
    V = qweight.shape[0]
    num_blocks = 256

    if out_ids is None:
        out_ids = torch.empty((B,), device=x.device, dtype=torch.int64)
    if scratch_vals is None or scratch_ids is None:
        scratch_vals, scratch_ids = _get_argmax_scratch(x.device, B, num_blocks)

    mod = _get_module()
    k1 = mod.get_kernel("w4a16_lm_head_argmax_stage1_kernel")
    k1.launch((num_blocks, B), (256,), (x, qweight, scales, zeros, scratch_vals, scratch_ids, V, K))

    k2 = mod.get_kernel("w4a16_lm_head_argmax_stage2_kernel")
    k2.launch((B,), (256,), (scratch_vals, scratch_ids, out_ids, num_blocks))
    return out_ids


def fused_norm_w1w3_swiglu_w4a16(
    x: torch.Tensor,
    norm_w: torch.Tensor,
    qweight_w13: torch.Tensor,
    scales_w13: torch.Tensor,
    zeros_w13: torch.Tensor,
    eps: float = 1e-5,
    use_poly: bool = True,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fused RMSNorm + W1/W3 W4A16 GEMV + (Poly)SwiGLU in ONE single megakernel."""
    if not x.is_contiguous():
        x = x.contiguous()
    B, K = x.shape
    inter = qweight_w13.shape[0] // 2
    if out is None:
        out = torch.empty((B, inter), device=x.device, dtype=torch.bfloat16)

    mod = _get_module()
    if 1 <= B <= 8 and K == 2048:
        # Wave 5B: 1-weight-read, 1-unpack bit-exact Fused RMSNorm + W1/W3 + (Poly)SwiGLU (0-ULP B=1 vs B=2..8!)
        grid_x = min(84, (inter + 7) // 8)
        if B == 1:
            k = mod.get_kernel("fused_norm_w1w3_swiglu_w4a16_m1_kernel")
            k.launch((grid_x,), (256,), (x, norm_w, qweight_w13, scales_w13, zeros_w13, out, inter, float(eps), int(bool(use_poly))), smem=4352)
        elif B == 4:
            k = mod.get_kernel("fused_norm_w1w3_swiglu_w4a16_m4_kernel")
            k.launch((grid_x,), (256,), (x, norm_w, qweight_w13, scales_w13, zeros_w13, out, inter, float(eps), int(bool(use_poly))), smem=4 * 4352)
        elif B == 5:
            k = mod.get_kernel("fused_norm_w1w3_swiglu_w4a16_m5_kernel")
            k.launch((grid_x,), (256,), (x, norm_w, qweight_w13, scales_w13, zeros_w13, out, inter, float(eps), int(bool(use_poly))), smem=5 * 4352)
        else:
            k = mod.get_kernel("fused_norm_w1w3_swiglu_w4a16_m_kernel")
            k.launch(
                (grid_x,),
                (256,),
                (x, norm_w, qweight_w13, scales_w13, zeros_w13, out, B, inter, float(eps), int(bool(use_poly))),
                smem=B * 4352,
            )
    else:
        grid_x = (inter + 7) // 8
        grid_y = (B + 3) // 4
        k = mod.get_kernel("fused_norm_w1w3_swiglu_w4a16_batched_kernel")
        k.launch(
            (grid_x, grid_y),
            (256,),
            (x, norm_w, qweight_w13, scales_w13, zeros_w13, out, B, K, inter, float(eps), int(bool(use_poly))),
        )
    return out


_C2F_SCRATCH: dict = {}
_C2F_PROJ_SCRATCH: dict = {}
_GEMV_2048_SCRATCH: dict = {}


def _get_c2f_proj_scratch(device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    entry = _C2F_PROJ_SCRATCH.get(device)
    if entry is None:
        q_partial = torch.empty((16, 128), device=device, dtype=torch.float32)
        done_cnt = torch.zeros((1,), device=device, dtype=torch.int32)
        entry = (q_partial, done_cnt)
        _C2F_PROJ_SCRATCH[device] = entry
    return entry


def _get_gemv_2048_scratch(device: torch.device) -> torch.Tensor:
    buf = _GEMV_2048_SCRATCH.get(device)
    if buf is None:
        buf = torch.empty((1, 2048), device=device, dtype=torch.bfloat16)
        _GEMV_2048_SCRATCH[device] = buf
    return buf


def _get_c2f_scratch(
    device: torch.device, min_batch: int, coarse_rank: int = 64
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    cap = max(32, min_batch)
    key = (device, int(coarse_rank))
    entry = _C2F_SCRATCH.get(key)
    if entry is None or entry[0].shape[0] < min_batch:
        q_buf = torch.empty((cap, coarse_rank), device=device, dtype=torch.bfloat16)
        cand_ids = torch.empty((cap, 512), device=device, dtype=torch.int32)
        cand_scores = torch.empty((cap, 768), device=device, dtype=torch.float32)
        entry = (q_buf, cand_ids, cand_scores)
        _C2F_SCRATCH[key] = entry
    return entry


def coarse_to_fine_lm_head_argmax(
    x: torch.Tensor,
    V_proj: torch.Tensor,
    U_qweight: torch.Tensor,
    U_scales: torch.Tensor,
    U_zeros: torch.Tensor,
    full_qweight: torch.Tensor,
    full_scales: torch.Tensor,
    full_zeros: torch.Tensor,
    out_ids: Optional[torch.Tensor] = None,
    perm_ids: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Alien Coarse-to-Fine SVD W4A16 LM-Head Argmax (rank 64 or 128, optional perm_ids, always-included hot-256 BPE tokens)."""
    if not x.is_contiguous():
        x = x.contiguous()
    B = x.shape[0]
    K = x.shape[1]
    V = full_qweight.shape[0]
    coarse_rank = int(V_proj.shape[1])
    if out_ids is None:
        out_ids = torch.empty((B,), device=x.device, dtype=torch.int64)

    q_buf, cand_ids, cand_scores = _get_c2f_scratch(x.device, B, coarse_rank)
    q = q_buf[:B]
    mod = _get_module()
    if B == 1 and K == 2048 and coarse_rank == 128 and V_proj.is_contiguous():
        q_partial, done_cnt = _get_c2f_proj_scratch(x.device)
        k0 = mod.get_kernel("c2f_proj_128_b1_kernel")
        k0.launch((16,), (128,), (x, V_proj, q, q_partial, done_cnt))
    else:
        torch.matmul(x, V_proj, out=q)

    perm_arg = perm_ids if perm_ids is not None else ctypes.c_uint64(0)

    # Stage 1: Scan V=128000 rank-64 or rank-128 rows, 256 blocks x Top-2 = 512 candidates
    if coarse_rank == 128:
        k1 = mod.get_kernel("coarse_lm_head_r128_top2_kernel")
    elif coarse_rank == 64:
        k1 = mod.get_kernel("coarse_lm_head_top2_kernel")
    else:
        raise ValueError(f"Unsupported coarse_rank={coarse_rank}; expected 64 or 128")
    k1.launch((256, B), (256,), (q, U_qweight, U_scales, U_zeros, cand_ids, perm_arg, V))

    # Stage 2: Exact full-2048 W4A16 dot product on 768 candidates (512 Stage-1 + hot BPE 0..255!)
    k2 = mod.get_kernel("fine_lm_head_768_kernel")
    k2.launch((192, B), (128,), (x, cand_ids, full_qweight, full_scales, full_zeros, cand_scores))

    # Stage 3: 1-block-per-batch argmax over 768 exact scores -> out_ids (int64)
    k3 = mod.get_kernel("argmax_768_cand_kernel")
    k3.launch((B,), (256,), (cand_scores, cand_ids, out_ids))
    return out_ids


def fused_conv_inproj_shortconv_l7_w4a16(
    x_norm: torch.Tensor,
    qweight_bcx: torch.Tensor,
    scales_bcx: torch.Tensor,
    zeros_bcx: torch.Tensor,
    conv_state: torch.Tensor,
    conv_weight: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Fused Conv in_proj (interleaved W4A16) + ShortConv (L=7) single megakernel for B=1."""
    if not x_norm.is_contiguous():
        x_norm = x_norm.contiguous()
    B, D = x_norm.shape
    assert B == 1, "fused_conv_inproj_shortconv_l7_w4a16 is specialized for B=1 decode"
    if out is None:
        out = torch.empty((1, D), device=x_norm.device, dtype=x_norm.dtype)

    # 28-SM-exact grid: 112 blocks = 4 blocks/SM on RTX 3060
    k = _get_module().get_kernel("fused_conv_inproj_shortconv_l7_w4a16_kernel")
    k.launch((112,), (128,), (x_norm, qweight_bcx, scales_bcx, zeros_bcx, conv_state, conv_weight, out, D))
    return out


def fused_norm_w1w3_swiglu_e8p(
    x: torch.Tensor,
    norm_w: torch.Tensor,
    e8_codes_w13: torch.Tensor,
    e8_scales_w13: torch.Tensor,
    e8_lut_256: torch.Tensor,
    eps: float = 1e-5,
    use_poly: bool = True,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """2.25-bit E8P Lattice Fused RMSNorm + W1/W3 + (Poly)SwiGLU megakernel."""
    if not x.is_contiguous():
        x = x.contiguous()
    B, K = x.shape
    inter = e8_codes_w13.shape[0] // 2
    if out is None:
        out = torch.empty((B, inter), device=x.device, dtype=x.dtype)

    grid_x = min(168, (inter + 3) // 4)
    k = _get_module().get_kernel("fused_norm_w1w3_swiglu_e8p_kernel")
    k.launch(
        (grid_x, B),
        (128,),
        (x, norm_w, e8_codes_w13, e8_scales_w13, e8_lut_256, out, K, inter, float(eps), int(bool(use_poly))),
    )
    return out


def dynamic_sparse_w2_w4a16(
    act: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    thresh: float = 0.05,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Dynamic activation-sparse W2 W4A16 GEMV for B=1 (skips dead 8-weight words)."""
    if not act.is_contiguous():
        act = act.contiguous()
    B, K = act.shape
    assert B == 1, "dynamic_sparse_w2_w4a16 is specialized for B=1 decode"
    N = qweight.shape[0]
    if out is None:
        out = torch.empty((1, N), device=act.device, dtype=act.dtype)

    grid_x = min(112, (N + 3) // 4)
    k = _get_module().get_kernel("dynamic_sparse_w2_w4a16_kernel")
    k.launch((grid_x,), (128,), (act, qweight, scales, zeros, out, N, K, float(thresh)))
    return out


_W4_SCRATCH: dict = {}


def _get_w4_scratch(device: torch.device, inter: int = 7680) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    entry = _W4_SCRATCH.get(device)
    if entry is None or entry[0].shape[0] < inter:
        active_act = torch.empty((max(inter, 7680),), device=device, dtype=torch.bfloat16)
        partial_out = torch.empty((14, 2048), device=device, dtype=torch.float32)
        w2_tmp = torch.empty((1, 2048), device=device, dtype=torch.bfloat16)
        entry = (active_act, partial_out, w2_tmp)
        _W4_SCRATCH[device] = entry
    return entry


def cascaded_gate_w1_compact_w4a16(
    x: torch.Tensor,
    norm_w: torch.Tensor,
    qweight_w1: torch.Tensor,
    scales_w1: torch.Tensor,
    zeros_w1: torch.Tensor,
    gate_thresh: float,
    active_ids: torch.Tensor,
    active_silu: torch.Tensor,
    active_count: torch.Tensor,
    eps: float = 1e-5,
    use_poly: bool = True,
    x_norm_out: Optional[torch.Tensor] = None,
    reset_count: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Wave 4 Alien #2 Kernel 1: RMSNorm + W1 GEMV + (Poly)SiLU + atomic compaction (CUDAGraph-safe)."""
    if not x.is_contiguous():
        x = x.contiguous()
    inter = qweight_w1.shape[0]
    mod = _get_module()

    # Zero active_count[0] cleanly inside the CUDA stream (skipped if reset_count=False!)
    if reset_count:
        kz = mod.get_kernel("zero_int32_kernel")
        kz.launch((1,), (1,), (active_count,))

    xn_ptr = x_norm_out if x_norm_out is not None else ctypes.c_uint64(0)
    grid_x = min(84, (inter + 7) // 8)
    k = mod.get_kernel("cascaded_gate_w1_compact_w4a16_kernel")
    k.launch(
        (grid_x,),
        (256,),
        (
            x,
            norm_w,
            qweight_w1,
            scales_w1,
            zeros_w1,
            active_ids,
            active_silu,
            active_count,
            xn_ptr,
            inter,
            float(eps),
            float(gate_thresh),
            int(bool(use_poly)),
        ),
    )
    return active_ids, active_silu, active_count


def conditional_w3_mul_w4a16(
    x_norm: torch.Tensor,
    active_ids: torch.Tensor,
    active_silu: torch.Tensor,
    active_count: torch.Tensor,
    qweight_w3: torch.Tensor,
    scales_w3: torch.Tensor,
    zeros_w3: torch.Tensor,
    active_act: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Wave 4 Alien #2 Kernel 2A: Conditional W3 GEMV ONLY on active_ids[0..*active_count-1]."""
    if not x_norm.is_contiguous():
        x_norm = x_norm.contiguous()
    inter = qweight_w3.shape[0]
    if active_act is None:
        active_act = _get_w4_scratch(x_norm.device, inter)[0]

    k = _get_module().get_kernel("conditional_w3_mul_w4a16_kernel")
    k.launch(
        (84,),
        (256,),
        (x_norm, active_ids, active_silu, active_count, qweight_w3, scales_w3, zeros_w3, active_act),
    )
    return active_act


def ktransposed_sparse_w2_w4a16(
    active_ids: torch.Tensor,
    active_act: torch.Tensor,
    active_count: torch.Tensor,
    qweight_w2_t: torch.Tensor,
    scales_w2_t: torch.Tensor,
    zeros_w2_t: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Wave 4 Alien #2 Kernel 2B: K-Transposed 100%-coalesced Sparse W2_T GEMV."""
    inter = qweight_w2_t.shape[0]
    if out is None:
        out = torch.empty((1, 2048), device=active_act.device, dtype=torch.bfloat16)
    partial_out = _get_w4_scratch(active_act.device, inter)[1]

    mod = _get_module()
    # Grid=(8, 14) = 112 blocks (4 blocks/SM on 28 SMs, 32 warps/SM), 100% coalesced 128B loads
    k1 = mod.get_kernel("ktransposed_sparse_w2_stage1_kernel")
    k1.launch(
        (8, 14),
        (256,),
        (active_ids, active_act, active_count, qweight_w2_t, scales_w2_t, zeros_w2_t, partial_out),
    )
    k2 = mod.get_kernel("ktransposed_sparse_w2_stage2_kernel")
    k2.launch((8,), (256,), (partial_out, out, 14))
    return out


def cascaded_w3_ksparse_w2_t_w4a16(
    x_norm: torch.Tensor,
    active_ids: torch.Tensor,
    active_silu: torch.Tensor,
    active_count: torch.Tensor,
    qweight_w3: torch.Tensor,
    scales_w3: torch.Tensor,
    zeros_w3: torch.Tensor,
    qweight_w2_t: torch.Tensor,
    scales_w2_t: torch.Tensor,
    zeros_w2_t: torch.Tensor,
    residual: Optional[torch.Tensor] = None,
    post_norm_w: Optional[torch.Tensor] = None,
    eps: float = 1e-5,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Wave 4 Alien #2 Combined W3 + K-Transposed W2_T (+ optional sandwich norm residual)."""
    inter = qweight_w3.shape[0]
    active_act, _, w2_tmp = _get_w4_scratch(x_norm.device, inter)
    conditional_w3_mul_w4a16(
        x_norm, active_ids, active_silu, active_count, qweight_w3, scales_w3, zeros_w3, active_act=active_act
    )
    if residual is not None and post_norm_w is not None:
        ktransposed_sparse_w2_w4a16(
            active_ids, active_act, active_count, qweight_w2_t, scales_w2_t, zeros_w2_t, out=w2_tmp
        )
        return sandwich_norm_residual_bf16(w2_tmp, post_norm_w, residual, eps=eps, out=out)
    return ktransposed_sparse_w2_w4a16(
        active_ids, active_act, active_count, qweight_w2_t, scales_w2_t, zeros_w2_t, out=out
    )


def ktransposed_sparse_w2_sandwich_residual_w4a16(
    active_ids: torch.Tensor,
    active_act: torch.Tensor,
    active_count: torch.Tensor,
    qweight_w2_t: torch.Tensor,
    scales_w2_t: torch.Tensor,
    zeros_w2_t: torch.Tensor,
    residual: torch.Tensor,
    post_norm_w: torch.Tensor,
    eps: float = 1e-5,
    next_norm_w: Optional[torch.Tensor] = None,
    x_next_norm_out: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    self_reset_count: bool = True,
) -> torch.Tensor:
    """Wave 5A: K-Transposed Sparse W2_T + 1-block fused Sandwich Residual + optional next-layer PreNorm + self-reset."""
    inter = qweight_w2_t.shape[0]
    if out is None:
        out = torch.empty((1, 2048), device=active_act.device, dtype=torch.bfloat16)
    partial_out = _get_w4_scratch(active_act.device, inter)[1]

    mod = _get_module()
    k1 = mod.get_kernel("ktransposed_sparse_w2_stage1_kernel")
    k1.launch(
        (8, 14),
        (256,),
        (active_ids, active_act, active_count, qweight_w2_t, scales_w2_t, zeros_w2_t, partial_out),
    )

    nw_arg = next_norm_w if (next_norm_w is not None and x_next_norm_out is not None) else ctypes.c_uint64(0)
    xn_arg = x_next_norm_out if (next_norm_w is not None and x_next_norm_out is not None) else ctypes.c_uint64(0)
    k2 = mod.get_kernel("ktransposed_sparse_w2_sandwich_epilogue_kernel")
    k2.launch(
        (1,),
        (256,),
        (
            partial_out,
            residual,
            post_norm_w,
            nw_arg,
            out,
            xn_arg,
            active_count,
            14,
            float(eps),
            int(bool(self_reset_count)),
        ),
    )
    return out


def fused_sandwich_res_prenorm_bf16(
    op_out: torch.Tensor,
    residual: torch.Tensor,
    post_norm_w: torch.Tensor,
    next_norm_w: torch.Tensor,
    eps: float = 1e-5,
    out_residual: Optional[torch.Tensor] = None,
    out_norm: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Wave 5A: Single 1-block (B=1, D=2048) kernel fusing sandwich_norm_residual + next rmsnorm."""
    if not op_out.is_contiguous():
        op_out = op_out.contiguous()
    if not residual.is_contiguous():
        residual = residual.contiguous()
    if out_residual is None:
        out_residual = torch.empty_like(op_out)
    if out_norm is None:
        out_norm = torch.empty_like(op_out)

    k = _get_module().get_kernel("fused_sandwich_res_prenorm_bf16_kernel")
    k.launch((1,), (256,), (op_out, residual, post_norm_w, next_norm_w, out_residual, out_norm, float(eps)))
    return out_residual, out_norm


def rmsnorm_quant_int8_g128_bf16(
    x: torch.Tensor,
    norm_w: torch.Tensor,
    eps: float = 1e-5,
    out_q8: Optional[torch.Tensor] = None,
    out_scales: Optional[torch.Tensor] = None,
    out_sums: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Wave 6: Fused RMSNorm + Native In-Register INT8 Group-128 Quantization (K=2048 fast path)."""
    if not x.is_contiguous():
        x = x.contiguous()
    B, K = x.shape
    if out_q8 is None:
        out_q8 = torch.empty((B, K // 4), device=x.device, dtype=torch.int32)
    if out_scales is None:
        out_scales = torch.empty((B, K // 128), device=x.device, dtype=torch.float32)
    if out_sums is None:
        out_sums = torch.empty((B, K // 128), device=x.device, dtype=torch.int32)

    if K == 2048:
        k = _get_module().get_kernel("rmsnorm_quant_int8_g128_k2048_kernel")
        k.launch((B,), (256,), (x, norm_w, out_q8, out_scales, out_sums, float(eps)))
    else:
        xn = rmsnorm_bf16(x, norm_w, eps=eps)
        quant_int8_g128_pack_bf16(xn, out_q8=out_q8, out_scales=out_scales, out_sums=out_sums)
    return out_q8, out_scales, out_sums


def quant_int8_g128_pack_bf16(
    x: torch.Tensor,
    out_q8: Optional[torch.Tensor] = None,
    out_scales: Optional[torch.Tensor] = None,
    out_sums: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Wave 6: Standalone INT8 Group-128 Quantization & Even/Odd Packing (arbitrary K % 128 == 0)."""
    if not x.is_contiguous():
        x = x.contiguous()
    B, K = x.shape
    num_groups = K // 128
    if out_q8 is None:
        out_q8 = torch.empty((B, K // 4), device=x.device, dtype=torch.int32)
    if out_scales is None:
        out_scales = torch.empty((B, num_groups), device=x.device, dtype=torch.float32)
    if out_sums is None:
        out_sums = torch.empty((B, num_groups), device=x.device, dtype=torch.int32)

    k = _get_module().get_kernel("quant_int8_g128_pack_bf16_kernel")
    k.launch((B * num_groups,), (128,), (x, out_q8, out_scales, out_sums))
    return out_q8, out_scales, out_sums


def w4a8_dp4a_gemv_bf16(
    x_q8: torch.Tensor,
    x_scales: torch.Tensor,
    x_sums: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Wave 6: 1-Cycle Hardware __dp4a W4A8 GEMV for 1 <= B <= 8 (0-ULP bit-exact B=5 vs 5x B=1!)."""
    B = x_q8.shape[0]
    K = x_q8.shape[1] * 4
    N = qweight.shape[0]
    assert 1 <= B <= 8, f"w4a8_dp4a_gemv_bf16 supports 1 <= B <= 8, got B={B}"
    if out is None:
        out = torch.empty((B, N), device=x_q8.device, dtype=torch.bfloat16)

    num_groups = K // 128
    smem_bytes = B * (K + num_groups * 8)
    grid_x = min(84, (N + 7) // 8)
    k = _get_module().get_kernel(f"w4a8_dp4a_gemv_m{B}_kernel")
    k.launch((grid_x,), (256,), (x_q8, x_scales, x_sums, qweight, scales, zeros, out, N, K), smem=smem_bytes)
    return out


def bitplane_w1_msb2_predict_dp4a(
    x_q8: torch.Tensor,
    x_scales: torch.Tensor,
    x_sums: torch.Tensor,
    w1_hi_q2: torch.Tensor,
    scales_w1: torch.Tensor,
    zeros_w1: torch.Tensor,
    gate_thresh: float,
    active_ids: torch.Tensor,
    active_y_msb2: torch.Tensor,
    active_count: torch.Tensor,
    use_poly: bool = True,
    reset_count: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Wave 6: BitPlane 2-bit MSB Predictive W1 via __dp4a (reads only 3.93 MB = HALF of W1!)."""
    inter = w1_hi_q2.shape[0]
    mod = _get_module()
    if reset_count:
        kz = mod.get_kernel("zero_int32_kernel")
        kz.launch((1,), (1,), (active_count,))

    grid_x = min(84, (inter + 7) // 8)
    k = mod.get_kernel("bitplane_w1_msb2_predict_dp4a_kernel")
    k.launch(
        (grid_x,),
        (256,),
        (
            x_q8,
            x_scales,
            x_sums,
            w1_hi_q2,
            scales_w1,
            zeros_w1,
            active_ids,
            active_y_msb2,
            active_count,
            inter,
            float(gate_thresh),
            int(bool(use_poly)),
        ),
    )
    return active_ids, active_y_msb2, active_count


def bitplane_w1_lsb2_refine_w3_dp4a(
    x_q8: torch.Tensor,
    x_scales: torch.Tensor,
    x_sums: torch.Tensor,
    active_ids: torch.Tensor,
    active_y_msb2: torch.Tensor,
    active_count: torch.Tensor,
    w1_lo_q2: torch.Tensor,
    scales_w1: torch.Tensor,
    qweight_w3: torch.Tensor,
    scales_w3: torch.Tensor,
    zeros_w3: torch.Tensor,
    active_act: Optional[torch.Tensor] = None,
    use_poly: bool = True,
) -> torch.Tensor:
    """Wave 6: Fused 2-bit LSB Bit-Exact W1 Refine + Conditional 4-bit W3 via __dp4a."""
    inter = qweight_w3.shape[0]
    if active_act is None:
        active_act = _get_w4_scratch(x_q8.device, inter)[0]

    k = _get_module().get_kernel("bitplane_w1_lsb2_refine_w3_dp4a_kernel")
    k.launch(
        (84,),
        (256,),
        (
            x_q8,
            x_scales,
            x_sums,
            active_ids,
            active_y_msb2,
            active_count,
            w1_lo_q2,
            scales_w1,
            qweight_w3,
            scales_w3,
            zeros_w3,
            active_act,
            int(bool(use_poly)),
        ),
    )
    return active_act


def fused_qk_norm_partial_rope_kv_write_int8(
    qkvg: torch.Tensor,
    q_norm: torch.Tensor,
    k_norm: torch.Tensor,
    cos_t: torch.Tensor,
    sin_t: torch.Tensor,
    k_cache_i8: torch.Tensor,
    v_cache_i8: torch.Tensor,
    k_scales: torch.Tensor,
    v_scales: torch.Tensor,
    slot_mapping: torch.Tensor,
    eps: float = 1e-5,
    n_q_heads: int = 16,
    n_kv_heads: int = 4,
    head_dim: int = 128,
    q_out: Optional[torch.Tensor] = None,
    gate_out: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Wave 6: Fused QK-Norm + Partial-RoPE + Native In-Register INT8 KV Cache Write."""
    if not qkvg.is_contiguous():
        qkvg = qkvg.contiguous()
    B = qkvg.shape[0]
    if q_out is None:
        q_out = torch.empty((B, n_q_heads, head_dim), device=qkvg.device, dtype=qkvg.dtype)
    if gate_out is None:
        gate_out = torch.empty((B, n_q_heads), device=qkvg.device, dtype=qkvg.dtype)

    k = _get_module().get_kernel("fused_qk_norm_partial_rope_kv_write_int8_kernel")
    k.launch(
        (B, n_q_heads + n_kv_heads),
        (head_dim // 2,),
        (
            qkvg,
            q_norm,
            k_norm,
            cos_t,
            sin_t,
            k_cache_i8,
            v_cache_i8,
            k_scales,
            v_scales,
            slot_mapping,
            q_out,
            gate_out,
            n_q_heads,
            n_kv_heads,
            head_dim,
            float(eps),
        ),
    )
    return q_out, gate_out


def fused_paged_gqa_decode_gated_int8(
    q_rot: torch.Tensor,
    gate: torch.Tensor,
    k_cache_i8: torch.Tensor,
    v_cache_i8: torch.Tensor,
    k_scales: torch.Tensor,
    v_scales: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    sliding_window: int = 0,
    out: Optional[torch.Tensor] = None,
    block_size: Optional[int] = None,
) -> torch.Tensor:
    """Wave 6: FlashDecoding-style Paged GQA Decode + Output Gate reading INT8 KV Cache (2x less KV BW!)."""
    if not q_rot.is_contiguous():
        q_rot = q_rot.contiguous()
    if not gate.is_contiguous():
        gate = gate.contiguous()
    B, n_q_heads, head_dim = q_rot.shape
    if block_size is None:
        block_size = int(k_cache_i8.shape[1])
    n_kv_heads = int(k_cache_i8.shape[2])
    max_blocks = int(block_tables.shape[1])
    if out is None:
        out = torch.empty((B, n_q_heads * head_dim), device=q_rot.device, dtype=q_rot.dtype)

    k = _get_module().get_kernel("fused_paged_gqa_decode_gated_int8_d128_kernel")
    k.launch(
        (n_q_heads, B),
        (256,),
        (
            q_rot,
            k_cache_i8,
            v_cache_i8,
            k_scales,
            v_scales,
            block_tables,
            seq_lens,
            gate,
            out,
            n_q_heads,
            n_kv_heads,
            max_blocks,
            block_size,
            int(sliding_window),
        ),
    )
    return out


def advance_b1_decode_state_gpu(
    next_tok: torch.Tensor,
    g_token_ids: torch.Tensor,
    out_tokens_buf: torch.Tensor,
    positions: torch.Tensor,
    seq_lens: torch.Tensor,
    full_slot_mapping: torch.Tensor,
    sliding_slot_mapping: torch.Tensor,
    full_block_table: torch.Tensor,
    sliding_block_table: torch.Tensor,
    step_offset: int,
    block_size: int = 16,
    sliding_window: int = 256,
) -> None:
    """Single-thread GPU state advance (<1.5 us, 100% CUDAGraph-safe) for multi-step unrolled B=1 decode."""
    k = _get_module().get_kernel("advance_b1_decode_state_gpu_kernel")
    k.launch(
        (1,),
        (1,),
        (
            next_tok,
            g_token_ids,
            out_tokens_buf,
            positions,
            seq_lens,
            full_slot_mapping,
            sliding_slot_mapping,
            full_block_table,
            sliding_block_table,
            int(step_offset),
            int(block_size),
            int(sliding_window),
        ),
    )


def cascaded_gate_w1_compact_w3a16(
    x: torch.Tensor,
    norm_w: torch.Tensor,
    w1_lo: torch.Tensor,
    w1_hi: torch.Tensor,
    scales_w1: torch.Tensor,
    zeros_w1: torch.Tensor,
    gate_thresh: float,
    active_ids: torch.Tensor,
    active_silu: torch.Tensor,
    active_count: torch.Tensor,
    eps: float = 1e-5,
    use_poly: bool = True,
    x_norm_out: Optional[torch.Tensor] = None,
    reset_count: bool = True,
) -> None:
    """Experiment 2 (W3A16): RMSNorm -> 3-bit Split-Plane W1 GEMV -> (Poly)SiLU -> atomic compact."""
    if not x.is_contiguous():
        x = x.contiguous()
    inter = w1_lo.shape[0]
    mod = _get_module()
    if reset_count:
        mod.get_kernel("zero_int32_kernel").launch((1,), (1,), (active_count,))

    xn_arg = x_norm_out if x_norm_out is not None else ctypes.c_uint64(0)
    k = mod.get_kernel("cascaded_gate_w1_compact_w3a16_kernel")
    k.launch(
        (84,),
        (256,),
        (
            x,
            norm_w,
            w1_lo,
            w1_hi,
            scales_w1,
            zeros_w1,
            active_ids,
            active_silu,
            active_count,
            xn_arg,
            inter,
            float(eps),
            float(gate_thresh),
            int(bool(use_poly)),
        ),
    )


def conditional_w3_mul_w3a16(
    x_norm: torch.Tensor,
    active_ids: torch.Tensor,
    active_silu: torch.Tensor,
    active_count: torch.Tensor,
    w3_lo: torch.Tensor,
    w3_hi: torch.Tensor,
    scales_w3: torch.Tensor,
    zeros_w3: torch.Tensor,
    active_act: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Experiment 2 (W3A16): Conditional 3-bit Split-Plane W3 GEMV ONLY on active_ids[0..count-1]."""
    if not x_norm.is_contiguous():
        x_norm = x_norm.contiguous()
    inter = w3_lo.shape[0]
    if active_act is None:
        active_act = _get_w4_scratch(x_norm.device, inter)[0]
    k = _get_module().get_kernel("conditional_w3_mul_w3a16_kernel")
    k.launch(
        (84,),
        (256,),
        (
            x_norm,
            active_ids,
            active_silu,
            active_count,
            w3_lo,
            w3_hi,
            scales_w3,
            zeros_w3,
            active_act,
        ),
    )
    return active_act


def ktransposed_sparse_w2_sandwich_residual_w3a16(
    active_ids: torch.Tensor,
    active_act: torch.Tensor,
    active_count: torch.Tensor,
    w2_t_lo: torch.Tensor,
    w2_t_hi: torch.Tensor,
    scales_w2_t: torch.Tensor,
    zeros_w2_t: torch.Tensor,
    residual: torch.Tensor,
    post_norm_w: torch.Tensor,
    eps: float = 1e-5,
    next_norm_w: Optional[torch.Tensor] = None,
    x_next_norm_out: Optional[torch.Tensor] = None,
    out: Optional[torch.Tensor] = None,
    self_reset_count: bool = True,
) -> torch.Tensor:
    """Experiment 2 (W3A16): K-Transposed Sparse 3-bit W2_T + 1-block fused Sandwich Residual + Next PreNorm + self-reset."""
    inter = w2_t_lo.shape[0]
    if out is None:
        out = torch.empty((1, 2048), device=active_act.device, dtype=torch.bfloat16)
    partial_out = _get_w4_scratch(active_act.device, inter)[1]

    mod = _get_module()
    k1 = mod.get_kernel("ktransposed_sparse_w2_stage1_w3a16_kernel")
    k1.launch(
        (4, 14),
        (256,),
        (
            active_ids,
            active_act,
            active_count,
            w2_t_lo,
            w2_t_hi,
            scales_w2_t,
            zeros_w2_t,
            partial_out,
        ),
    )

    nw_arg = next_norm_w if (next_norm_w is not None and x_next_norm_out is not None) else ctypes.c_uint64(0)
    xn_arg = x_next_norm_out if (next_norm_w is not None and x_next_norm_out is not None) else ctypes.c_uint64(0)
    k2 = mod.get_kernel("ktransposed_sparse_w2_sandwich_epilogue_kernel")
    k2.launch(
        (1,),
        (256,),
        (
            partial_out,
            residual,
            post_norm_w,
            nw_arg,
            out,
            xn_arg,
            active_count,
            14,
            float(eps),
            int(bool(self_reset_count)),
        ),
    )
    return out


def w3a16_splitplane_gemv_bf16(
    x: torch.Tensor,
    q_lo: torch.Tensor,
    q_hi: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Experiment 2 (W3A16): Fast 28-SM persistent 3-bit split-plane GEMV for (N, K) (optimized for K=2048)."""
    if not x.is_contiguous():
        x = x.contiguous()
    orig_shape = x.shape[:-1]
    K = x.shape[-1]
    B = x.numel() // K
    N = q_lo.shape[0]
    if out is None:
        out = torch.empty((*orig_shape, N), device=x.device, dtype=torch.bfloat16)

    mod = _get_module()
    grid_x = min(112, (N + 7) // 8)
    if K == 2048:
        k = mod.get_kernel("w3a16_splitplane_gemv_k2048_kernel")
        k.launch((grid_x, B), (256,), (x, q_lo, q_hi, scales, zeros, out, N))
    else:
        k = mod.get_kernel("w3a16_splitplane_gemv_generic_kernel")
        k.launch((grid_x, B), (256,), (x, q_lo, q_hi, scales, zeros, out, N, K))
    return out


def cascaded_w1_hi_scout_2bit_lop3(
    x: torch.Tensor,
    norm_w: torch.Tensor,
    w1_hi: torch.Tensor,
    scales_w1: torch.Tensor,
    zeros_w1: torch.Tensor,
    gate_thresh: float,
    active_ids: torch.Tensor,
    active_y_msb2: torch.Tensor,
    active_count: torch.Tensor,
    eps: float = 1e-5,
    use_poly: bool = True,
    x_norm_out: Optional[torch.Tensor] = None,
    reset_count: bool = True,
) -> None:
    """Experiment 4: RMSNorm -> 2-bit MSB Scout W1_hi (LOP3+FP16x2, 3.93 MB) -> atomic compact."""
    if not x.is_contiguous():
        x = x.contiguous()
    inter = w1_hi.shape[0]
    mod = _get_module()
    if reset_count:
        mod.get_kernel("zero_int32_kernel").launch((1,), (1,), (active_count,))

    xn_arg = x_norm_out if x_norm_out is not None else ctypes.c_uint64(0)
    k = mod.get_kernel("cascaded_w1_hi_scout_2bit_lop3_kernel")
    k.launch(
        (84,),
        (256,),
        (
            x,
            norm_w,
            w1_hi,
            scales_w1,
            zeros_w1,
            active_ids,
            active_y_msb2,
            active_count,
            xn_arg,
            inter,
            float(eps),
            float(gate_thresh),
            int(bool(use_poly)),
        ),
    )


def fused_w1_lo_refine_w3_w4a16(
    x_norm: torch.Tensor,
    active_ids: torch.Tensor,
    active_y_msb2: torch.Tensor,
    active_count: torch.Tensor,
    w1_lo: torch.Tensor,
    scales_w1: torch.Tensor,
    qweight_w3: torch.Tensor,
    scales_w3: torch.Tensor,
    zeros_w3: torch.Tensor,
    active_act: Optional[torch.Tensor] = None,
    use_poly: bool = True,
) -> torch.Tensor:
    """Experiment 4: Fused 2-bit W1_lo Exact Refine + Exact 4-bit W3 + (Poly)SwiGLU on active rows."""
    if not x_norm.is_contiguous():
        x_norm = x_norm.contiguous()
    inter = w1_lo.shape[0]
    if active_act is None:
        active_act = _get_w4_scratch(x_norm.device, inter)[0]
    k = _get_module().get_kernel("fused_w1_lo_refine_w3_w4a16_kernel")
    k.launch(
        (84,),
        (256,),
        (
            x_norm,
            active_ids,
            active_y_msb2,
            active_count,
            w1_lo,
            scales_w1,
            qweight_w3,
            scales_w3,
            zeros_w3,
            active_act,
            int(bool(use_poly)),
        ),
    )
    return active_act


def fused_embed_rope_gather_b1(
    token_id: torch.Tensor,
    positions: torch.Tensor,
    embed_tokens: torch.Tensor,
    full_cos: torch.Tensor,
    full_sin: torch.Tensor,
    slid_cos: torch.Tensor,
    slid_sin: torch.Tensor,
    out_h: Optional[torch.Tensor] = None,
    out_fcos: Optional[torch.Tensor] = None,
    out_fsin: Optional[torch.Tensor] = None,
    out_scos: Optional[torch.Tensor] = None,
    out_ssin: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Experiment 5: 1-block fused Embed(2048) + 4x RoPE index_select gather (replaces 5 PyTorch launches)."""
    rope_dim = int(full_cos.shape[-1])
    dev = embed_tokens.device
    if out_h is None:
        out_h = torch.empty((1, 2048), device=dev, dtype=torch.bfloat16)
    if out_fcos is None:
        out_fcos = torch.empty((1, rope_dim), device=dev, dtype=torch.float32)
    if out_fsin is None:
        out_fsin = torch.empty((1, rope_dim), device=dev, dtype=torch.float32)
    if out_scos is None:
        out_scos = torch.empty((1, rope_dim), device=dev, dtype=torch.float32)
    if out_ssin is None:
        out_ssin = torch.empty((1, rope_dim), device=dev, dtype=torch.float32)

    k = _get_module().get_kernel("fused_embed_rope_gather_b1_kernel")
    k.launch(
        (1,),
        (256,),
        (
            token_id,
            positions,
            embed_tokens,
            full_cos,
            full_sin,
            slid_cos,
            slid_sin,
            out_h,
            out_fcos,
            out_fsin,
            out_scos,
            out_ssin,
            rope_dim,
        ),
    )
    return out_h, out_fcos, out_fsin, out_scos, out_ssin


def fused_int4_gemv_2048_sandwich_residual_bf16(
    x: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    zeros: torch.Tensor,
    residual: torch.Tensor,
    post_norm_w: torch.Tensor,
    eps: float = 1e-5,
    out: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Experiment 5: L2-resident 2-stage (2048x2048 INT4 GEMV + 1-block Sandwich Norm Residual) for B=1."""
    if not x.is_contiguous():
        x = x.contiguous()
    if not residual.is_contiguous():
        residual = residual.contiguous()
    if out is None:
        out = torch.empty((1, 2048), device=x.device, dtype=torch.bfloat16)

    tmp = _get_gemv_2048_scratch(x.device)
    mod = _get_module()
    # Stage 1: exact 3-blocks/SM (84 blocks on 28 SMs, 0% SM tail wave) -> writes 4 KB into L2
    k1 = mod.get_kernel("int4_gemv_bf16_b1_k2048_kernel")
    k1.launch((84,), (256,), (x, qweight, scales, zeros, tmp, 2048))
    # Stage 2: 1-block L2-resident Sandwich Norm + Residual epilogue (~2.5 us)
    k2 = mod.get_kernel("sandwich_norm_residual_b1_2048_kernel")
    k2.launch((1,), (256,), (tmp, post_norm_w, residual, out, float(eps)))
    return out


def fused_conv_inproj_shortconv_l7_sparse_w4a16(
    x_norm: torch.Tensor,
    qweight_bcx: torch.Tensor,
    scales_bcx: torch.Tensor,
    zeros_bcx: torch.Tensor,
    conv_state: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_thresh: float,
    active_ids: torch.Tensor,
    active_vals: torch.Tensor,
    active_count: torch.Tensor,
    reset_count: bool = True,
) -> None:
    """Experiment 6: Fused W4A16 conv.in_proj + ShortConv L=7 + C*y sparse compaction."""
    if not x_norm.is_contiguous():
        x_norm = x_norm.contiguous()
    D = x_norm.shape[-1]
    mod = _get_module()
    if reset_count:
        mod.get_kernel("zero_int32_kernel").launch((1,), (1,), (active_count,))
    k = mod.get_kernel("fused_conv_inproj_shortconv_l7_sparse_w4a16_kernel")
    k.launch(
        (84,),
        (256,),
        (
            x_norm,
            qweight_bcx,
            scales_bcx,
            zeros_bcx,
            conv_state,
            conv_weight,
            active_ids,
            active_vals,
            active_count,
            D,
            float(conv_thresh),
        ),
    )


def fused_conv_inproj_shortconv_l7_sparse_w3a16(
    x_norm: torch.Tensor,
    q_lo_bcx: torch.Tensor,
    q_hi_bcx: torch.Tensor,
    scales_bcx: torch.Tensor,
    zeros_bcx: torch.Tensor,
    conv_state: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_thresh: float,
    active_ids: torch.Tensor,
    active_vals: torch.Tensor,
    active_count: torch.Tensor,
    reset_count: bool = True,
) -> None:
    """Experiment 6: Fused W3A16 Split-Plane G64 conv.in_proj + ShortConv L=7 + C*y sparse compaction."""
    if not x_norm.is_contiguous():
        x_norm = x_norm.contiguous()
    D = x_norm.shape[-1]
    mod = _get_module()
    if reset_count:
        mod.get_kernel("zero_int32_kernel").launch((1,), (1,), (active_count,))
    k = mod.get_kernel("fused_conv_inproj_shortconv_l7_sparse_w3a16_kernel")
    k.launch(
        (84,),
        (256,),
        (
            x_norm,
            q_lo_bcx,
            q_hi_bcx,
            scales_bcx,
            zeros_bcx,
            conv_state,
            conv_weight,
            active_ids,
            active_vals,
            active_count,
            D,
            float(conv_thresh),
        ),
    )


def cascaded_w1_sign_scout_1bit(
    x: torch.Tensor,
    norm_w: torch.Tensor,
    w1_b1: torch.Tensor,
    scales_w1: torch.Tensor,
    zeros_w1: torch.Tensor,
    scout_thresh: float,
    active_ids: torch.Tensor,
    active_y_1bit: torch.Tensor,
    active_count: torch.Tensor,
    eps: float = 1e-5,
    use_poly: bool = True,
    x_norm_out: Optional[torch.Tensor] = None,
    reset_count: bool = True,
) -> None:
    """Experiment 7: RMSNorm -> 1-bit Sign Scout W1_b1 (1.97 MB = 1/4 of W1!) -> atomic compact."""
    if not x.is_contiguous():
        x = x.contiguous()
    inter = w1_b1.shape[0]
    mod = _get_module()
    if reset_count:
        mod.get_kernel("zero_int32_kernel").launch((1,), (1,), (active_count,))
    xn_arg = x_norm_out if x_norm_out is not None else ctypes.c_uint64(0)
    k = mod.get_kernel("cascaded_w1_sign_scout_1bit_kernel")
    k.launch(
        (84,),
        (256,),
        (
            x,
            norm_w,
            w1_b1,
            scales_w1,
            zeros_w1,
            active_ids,
            active_y_1bit,
            active_count,
            xn_arg,
            inter,
            float(eps),
            float(scout_thresh),
            int(bool(use_poly)),
        ),
    )


def fused_w1_r3_refine_rethresh_w3_w4a16(
    x_norm: torch.Tensor,
    cand_ids: torch.Tensor,
    cand_y_1bit: torch.Tensor,
    cand_count: torch.Tensor,
    w1_r3_lo: torch.Tensor,
    w1_r3_hi: torch.Tensor,
    scales_w1: torch.Tensor,
    qweight_w3: torch.Tensor,
    scales_w3: torch.Tensor,
    zeros_w3: torch.Tensor,
    exact_thresh: float,
    out_ids: torch.Tensor,
    out_act: torch.Tensor,
    out_count: torch.Tensor,
    use_poly: bool = True,
    reset_out_count: bool = True,
) -> None:
    """Experiment 7: Fused 3-bit W1_r3 exact refine -> re-threshold -> conditional 4-bit W3 + SwiGLU."""
    if not x_norm.is_contiguous():
        x_norm = x_norm.contiguous()
    mod = _get_module()
    if reset_out_count:
        mod.get_kernel("zero_int32_kernel").launch((1,), (1,), (out_count,))
    k = mod.get_kernel("fused_w1_r3_refine_rethresh_w3_w4a16_kernel")
    k.launch(
        (84,),
        (256,),
        (
            x_norm,
            cand_ids,
            cand_y_1bit,
            cand_count,
            w1_r3_lo,
            w1_r3_hi,
            scales_w1,
            qweight_w3,
            scales_w3,
            zeros_w3,
            out_ids,
            out_act,
            out_count,
            float(exact_thresh),
            int(bool(use_poly)),
        ),
    )


__all__ = [
    "rmsnorm_bf16",
    "sandwich_norm_residual_bf16",
    "lfm3_shortconv_decode_bf16",
    "fused_swiglu_bf16",
    "fused_qk_norm_partial_rope_kv_write_bf16",
    "fused_paged_gqa_decode_gated_bf16",
    "int4_gemv_bf16",
    "w4a16_gemv_m_bf16",
    "dequant_int4_group128_cuda",
    "w4a16_lm_head_argmax_bf16",
    "fused_norm_w1w3_swiglu_w4a16",
    "coarse_to_fine_lm_head_argmax",
    "fused_conv_inproj_shortconv_l7_w4a16",
    "fused_norm_w1w3_swiglu_e8p",
    "dynamic_sparse_w2_w4a16",
    "cascaded_gate_w1_compact_w4a16",
    "conditional_w3_mul_w4a16",
    "ktransposed_sparse_w2_w4a16",
    "cascaded_w3_ksparse_w2_t_w4a16",
    "ktransposed_sparse_w2_sandwich_residual_w4a16",
    "fused_sandwich_res_prenorm_bf16",
    "rmsnorm_quant_int8_g128_bf16",
    "quant_int8_g128_pack_bf16",
    "w4a8_dp4a_gemv_bf16",
    "bitplane_w1_msb2_predict_dp4a",
    "bitplane_w1_lsb2_refine_w3_dp4a",
    "fused_qk_norm_partial_rope_kv_write_int8",
    "fused_paged_gqa_decode_gated_int8",
    "advance_b1_decode_state_gpu",
    "cascaded_gate_w1_compact_w3a16",
    "conditional_w3_mul_w3a16",
    "ktransposed_sparse_w2_sandwich_residual_w3a16",
    "w3a16_splitplane_gemv_bf16",
    "cascaded_w1_hi_scout_2bit_lop3",
    "fused_w1_lo_refine_w3_w4a16",
    "fused_embed_rope_gather_b1",
    "fused_int4_gemv_2048_sandwich_residual_bf16",
    "fused_conv_inproj_shortconv_l7_sparse_w4a16",
    "fused_conv_inproj_shortconv_l7_sparse_w3a16",
    "cascaded_w1_sign_scout_1bit",
    "fused_w1_r3_refine_rethresh_w3_w4a16",
    "pin_l2_window",
]
