"""Fused sm_86 CUDA megakernels for LiquidAI/LFM3-1.7B via NVRTC 12.4.

All kernels operate on BF16 CUDA tensors, launch on PyTorch's current CUDA stream
(100% `torch.cuda.CUDAGraph`-safe), and use vectorized 128-bit/64-bit loads and
warp-level `__shfl_down_sync` / `__shfl_xor_sync` reductions.
"""

from __future__ import annotations

import ctypes
from typing import Optional, Tuple

import torch

from cuda_runtime import CudaModule, compile_and_load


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
// 7. Warp-Specialized W4A16 Group-128 INT4 GEMV (uint4 128-bit loads)
// ============================================================================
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

// Fast B == 1 path: 4 warps/block (1 warp per output row), 128-bit uint4 loads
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
    int n = blockIdx.x * 4 + warp_id;
    if (n >= N) return;

    int k_vec32 = K >> 5;          // number of uint4s per qweight row (each = 32 int4 weights)
    int num_groups = K >> 7;       // K / 128

    const uint4* qw_row = (const uint4*)(qweight + (long long)n * (K >> 3));
    const unsigned short* sc_row = scales + (long long)n * num_groups;
    const unsigned short* zr_row = zeros + (long long)n * num_groups;
    const uint4* x_vec = (const uint4*)x;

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
        out[n] = f32_to_bf16(acc);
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
// 10. Wave 2 (Moonshot M2): Fused RMSNorm + W1/W3 INT4 GEMV + (Poly)SwiGLU
// ============================================================================
// B == 1 fast path: bank-conflict-free transposed float4 smem_xn (ZERO bank conflicts!)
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
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;

    const uint4* x_row = (const uint4*)x;
    const uint4* nw_vec = (const uint4*)norm_w;
    int vec_d = K >> 3;

    __shared__ float smem_red[8];
    // Transposed float4 layout: [(chunk * 8 + vec) * 32 + lane] -> ZERO bank conflicts!
    __shared__ float4 smem_xn[512];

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

        float wf[8];
        unpack_uint4_bf16(nw_vec[tid], wf);
        int i_idx = tid >> 2;      // 0..63
        int p_idx = tid & 3;       // 0..3
        int chunk = i_idx >> 5;    // 0..1
        int l_idx = i_idx & 31;    // 0..31
        smem_xn[(chunk * 8 + p_idx * 2 + 0) * 32 + l_idx] = make_float4(
            xf[0] * inv_rms * wf[0], xf[1] * inv_rms * wf[1],
            xf[2] * inv_rms * wf[2], xf[3] * inv_rms * wf[3]
        );
        smem_xn[(chunk * 8 + p_idx * 2 + 1) * 32 + l_idx] = make_float4(
            xf[4] * inv_rms * wf[4], xf[5] * inv_rms * wf[5],
            xf[6] * inv_rms * wf[6], xf[7] * inv_rms * wf[7]
        );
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
            float xf[8], wf[8];
            unpack_uint4_bf16(x_row[idx], xf);
            unpack_uint4_bf16(nw_vec[idx], wf);
            int i_idx = idx >> 2;
            int p_idx = idx & 3;
            int chunk = i_idx >> 5;
            int l_idx = i_idx & 31;
            smem_xn[(chunk * 8 + p_idx * 2 + 0) * 32 + l_idx] = make_float4(
                xf[0] * inv_rms * wf[0], xf[1] * inv_rms * wf[1],
                xf[2] * inv_rms * wf[2], xf[3] * inv_rms * wf[3]
            );
            smem_xn[(chunk * 8 + p_idx * 2 + 1) * 32 + l_idx] = make_float4(
                xf[4] * inv_rms * wf[4], xf[5] * inv_rms * wf[5],
                xf[6] * inv_rms * wf[6], xf[7] * inv_rms * wf[7]
            );
        }
    }
    __syncthreads();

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

    float gate_acc = 0.0f;
    float up_acc = 0.0f;

    for (int i = lane; i < k_vec32; i += 32) {
        int g = i >> 2;
        int chunk = i >> 5;
        int cbase = chunk * 256 + lane;
        float4 a0 = smem_xn[cbase + 0];
        float4 a1 = smem_xn[cbase + 32];
        float4 a2 = smem_xn[cbase + 64];
        float4 a3 = smem_xn[cbase + 96];
        float4 a4 = smem_xn[cbase + 128];
        float4 a5 = smem_xn[cbase + 160];
        float4 a6 = smem_xn[cbase + 192];
        float4 a7 = smem_xn[cbase + 224];

        uint4 qw1 = qw1_row[i];
        float s1 = bf16_to_f32(sc1_row[g]);
        float z1 = bf16_to_f32(zr1_row[g]);
        float dot1 = 0.0f;
        float sum_x = 0.0f;
        accum_word8_f4(qw1.x, a0, a1, dot1, sum_x);
        accum_word8_f4(qw1.y, a2, a3, dot1, sum_x);
        accum_word8_f4(qw1.z, a4, a5, dot1, sum_x);
        accum_word8_f4(qw1.w, a6, a7, dot1, sum_x);
        gate_acc = fmaf(s1, fmaf(-z1, sum_x, dot1), gate_acc);

        uint4 qw3 = qw3_row[i];
        float s3 = bf16_to_f32(sc3_row[g]);
        float z3 = bf16_to_f32(zr3_row[g]);
        float dot3 = 0.0f;
        dot3 = dot_word8_f4_only(qw3.x, a0, a1, dot3);
        dot3 = dot_word8_f4_only(qw3.y, a2, a3, dot3);
        dot3 = dot_word8_f4_only(qw3.z, a4, a5, dot3);
        dot3 = dot_word8_f4_only(qw3.w, a6, a7, dot3);
        up_acc = fmaf(s3, fmaf(-z3, sum_x, dot3), up_acc);
    }

    gate_acc = warp_reduce_sum(gate_acc);
    up_acc = warp_reduce_sum(up_acc);

    if (lane == 0) {
        float y = (use_poly ? poly_silu(gate_acc) : exact_silu(gate_acc)) * up_acc;
        out[r] = f32_to_bf16(y);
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
    grid_x = (N + 3) // 4
    if B == 1:
        k = mod.get_kernel("int4_gemv_bf16_b1_kernel")
        k.launch((grid_x,), (128,), (x, qweight, scales, zeros, out, N, K))
    else:
        grid_y = (B + 3) // 4
        k = mod.get_kernel("int4_gemv_bf16_batched_kernel")
        k.launch((grid_x, grid_y), (128,), (x, qweight, scales, zeros, out, B, N, K))
    return out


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

    grid_x = (inter + 7) // 8
    mod = _get_module()
    if B == 1:
        k = mod.get_kernel("fused_norm_w1w3_swiglu_w4a16_b1_kernel")
        k.launch(
            (grid_x,),
            (256,),
            (x, norm_w, qweight_w13, scales_w13, zeros_w13, out, K, inter, float(eps), int(bool(use_poly))),
        )
    else:
        grid_y = (B + 3) // 4
        k = mod.get_kernel("fused_norm_w1w3_swiglu_w4a16_batched_kernel")
        k.launch(
            (grid_x, grid_y),
            (256,),
            (x, norm_w, qweight_w13, scales_w13, zeros_w13, out, B, K, inter, float(eps), int(bool(use_poly))),
        )
    return out


__all__ = [
    "rmsnorm_bf16",
    "sandwich_norm_residual_bf16",
    "lfm3_shortconv_decode_bf16",
    "fused_swiglu_bf16",
    "fused_qk_norm_partial_rope_kv_write_bf16",
    "fused_paged_gqa_decode_gated_bf16",
    "int4_gemv_bf16",
    "dequant_int4_group128_cuda",
    "w4a16_lm_head_argmax_bf16",
    "fused_norm_w1w3_swiglu_w4a16",
]
