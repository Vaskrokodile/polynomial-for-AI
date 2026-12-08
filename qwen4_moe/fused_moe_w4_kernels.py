"""Phase 1A Deliverable 2: Fused Gate+Up+SwiGLU+Q8_1 MoE & Shared-Expert Megakernels.

Eliminates 240 kernel launches + intermediate [8, 512] BF16 round-trips across 40 layers:
  1. `moe_fused_gate_up_swiglu_q8_1`:
     - Supports IQ2_S, IQ3_XXS, IQ3_S (all 40 trunk MoE layers!).
     - In ONE launch: reads `x_q8_1` ONCE, computes `gate` AND `up` via `__ldg()` + `__dp4a`,
       applies `silu(gate) * up`, and quantizes directly into `out_act_q8_1` (`[top_k, N_out/32*36]`)
       ready for `down_exps`! Supports `d_k_active` 1-cycle early exit + 100% CUDAGraph-safe.
  2. `w4_g32_dual_gate_up_swiglu_q8_1`:
     - Same 1-launch fusion for the 40 `W4_G32` Shared Experts (128-bit `uint4` loads).
"""

from __future__ import annotations

import ctypes
import os
import sys
from typing import Dict, Optional, Union

import torch

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

_INFERENCE_DIR = r"E:\polynomial-for-AI\inference"
if _INFERENCE_DIR not in sys.path:
    sys.path.insert(0, _INFERENCE_DIR)

from cuda_runtime import CudaModule, compile_and_load
from ggml_gemv_kernels import (
    GGML_TYPE_IQ2_S,
    GGML_TYPE_IQ3_S,
    GGML_TYPE_IQ3_XXS,
    PTX_CACHE_DIR_QWEN4,
    Q8_1_BLOCK_BYTES,
    Q8_1_BLOCK_ELEMS,
    _get_iq_dp4a_luts,
    resolve_ggml_type,
)

FUSED_MOE_SUPPORTED_TYPES = (
    GGML_TYPE_IQ2_S,
    GGML_TYPE_IQ3_XXS,
    GGML_TYPE_IQ3_S,
)

_TYPE_TO_FUSED_KERNEL: Dict[int, str] = {
    GGML_TYPE_IQ2_S: "moe_fused_gate_up_swiglu_q8_1_iq2_s_kernel",
    GGML_TYPE_IQ3_XXS: "moe_fused_gate_up_swiglu_q8_1_iq3_xxs_kernel",
    GGML_TYPE_IQ3_S: "moe_fused_gate_up_swiglu_q8_1_iq3_s_kernel",
}

_FUSED_MOE_W4_CUDA_SRC = r"""
struct __align__(4) BlockQ8_1 {
    unsigned short d_f16;
    unsigned short s_f16;
    int qs[8];
};

__device__ __forceinline__ int dp4a(int a, int b, int c) {
    int out;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(out) : "r"(a), "r"(b), "r"(c));
    return out;
}

__device__ __forceinline__ float f16_to_f32(unsigned short h) {
    float out;
    asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(h));
    return out;
}

__device__ __forceinline__ unsigned short f32_to_f16(float f) {
    unsigned short out;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(out) : "f"(f));
    return out;
}

__device__ __forceinline__ float ld_f16_b2(const unsigned char* p) {
    return f16_to_f32(__ldg((const unsigned short*)p));
}

__device__ __forceinline__ unsigned int ld_u32_b2(const unsigned char* p) {
    const unsigned short* p16 = (const unsigned short*)p;
    return (unsigned int)__ldg(p16) | ((unsigned int)__ldg(p16 + 1) << 16);
}

__device__ __forceinline__ int apply_signs_i8x4(unsigned int g, unsigned int s4) {
    unsigned int u = ((s4 & 0xFu) * 0x00204081u) & 0x01010101u;
    unsigned int mask = (0x80808080u - u) ^ 0x80808080u;
    unsigned int neg_g = (0x80808080u - g) ^ 0x80808080u;
    return (int)((g & ~mask) | (neg_g & mask));
}

__device__ __forceinline__ float moe_silu(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float warp_sum_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ void quantize_smem32_to_q8_1(
    const float* sm_act,
    BlockQ8_1* dst_bq,
    int lane
) {
    float val = sm_act[lane];
    float amax = fabsf(val);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    }
    float d = amax * (1.0f / 127.0f);
    float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(val * id);
    if (q > 127) q = 127;
    if (q < -127) q = -127;

    int sum_q = q;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        sum_q += __shfl_xor_sync(0xffffffffu, sum_q, off);
    }
    ((signed char*)dst_bq->qs)[lane] = (signed char)q;
    if (lane == 0) {
        dst_bq->d_f16 = f32_to_f16(d);
        dst_bq->s_f16 = f32_to_f16(d * (float)sum_q);
    }
}

// ============================================================================
// 1A. IQ2_S Fused Gate + Up + SwiGLU + Q8_1 (Grid=(N_out/32, top_k), Block=(256,))
// ============================================================================
extern "C" __global__ void moe_fused_gate_up_swiglu_q8_1_iq2_s_kernel(
    const long long* __restrict__ gate_ptrs,
    const long long* __restrict__ up_ptrs,
    const BlockQ8_1* __restrict__ x_q8,
    BlockQ8_1* __restrict__ out_act_q8,
    const int* __restrict__ d_k_active,
    const uint2* __restrict__ iq2s_grid,
    int N_out,
    int K
) {
    int slot = blockIdx.y;
    if (d_k_active != 0 && slot >= __ldg(d_k_active)) return;

    int grp_out = blockIdx.x;
    int row_base = grp_out * 32;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int sb = lane >> 3;
    int ib = lane & 7;

    const unsigned char* W_g = (const unsigned char*)__ldg(gate_ptrs + slot);
    const unsigned char* W_u = (const unsigned char*)__ldg(up_ptrs + slot);
    int n_blocks = K >> 8;
    long long row_bytes = (long long)n_blocks * 82;

    __shared__ float sm_act[32];

    #pragma unroll 1
    for (int r = 0; r < 4; ++r) {
        int local_row = warp_id * 4 + r;
        int row = row_base + local_row;
        const unsigned char* rg = W_g + (long long)row * row_bytes;
        const unsigned char* ru = W_u + (long long)row * row_bytes;
        float acc_g = 0.0f;
        float acc_u = 0.0f;

        for (int b = sb; b < n_blocks; b += 4) {
            // Load x_q8 ONCE for BOTH gate & up!
            const BlockQ8_1* bq = x_q8 + (b << 3) + ib;
            float d8 = f16_to_f32(__ldg(&bq->d_f16));
            int u0 = __ldg(&bq->qs[0]); int u1 = __ldg(&bq->qs[1]);
            int u2 = __ldg(&bq->qs[2]); int u3 = __ldg(&bq->qs[3]);
            int u4 = __ldg(&bq->qs[4]); int u5 = __ldg(&bq->qs[5]);
            int u6 = __ldg(&bq->qs[6]); int u7 = __ldg(&bq->qs[7]);

            // Gate superblock
            {
                const unsigned char* blk = rg + (long long)b * 82;
                float d_all = ld_f16_b2(blk);
                unsigned int qs32  = ld_u32_b2(blk + 2 + 4 * ib);
                unsigned int sgn32 = ld_u32_b2(blk + 34 + 4 * ib);
                unsigned int qh_b  = __ldg(blk + 66 + ib);
                unsigned int sc_b  = __ldg(blk + 74 + ib);
                float s0 = d_all * (0.25f * (0.5f + (float)(sc_b & 0xFu)));
                float s1 = d_all * (0.25f * (0.5f + (float)(sc_b >> 4)));

                int sumi0 = 0, sumi1 = 0;
                uint2 g0 = __ldg(iq2s_grid + ((qs32 & 0xFFu) | ((qh_b & 3u) << 8)));
                sumi0 = dp4a(apply_signs_i8x4(g0.x, sgn32 & 0xFu), u0, sumi0);
                sumi0 = dp4a(apply_signs_i8x4(g0.y, (sgn32 >> 4) & 0xFu), u1, sumi0);

                uint2 g1 = __ldg(iq2s_grid + (((qs32 >> 8) & 0xFFu) | (((qh_b >> 2) & 3u) << 8)));
                sumi0 = dp4a(apply_signs_i8x4(g1.x, (sgn32 >> 8) & 0xFu), u2, sumi0);
                sumi0 = dp4a(apply_signs_i8x4(g1.y, (sgn32 >> 12) & 0xFu), u3, sumi0);

                uint2 g2 = __ldg(iq2s_grid + (((qs32 >> 16) & 0xFFu) | (((qh_b >> 4) & 3u) << 8)));
                sumi1 = dp4a(apply_signs_i8x4(g2.x, (sgn32 >> 16) & 0xFu), u4, sumi1);
                sumi1 = dp4a(apply_signs_i8x4(g2.y, (sgn32 >> 20) & 0xFu), u5, sumi1);

                uint2 g3 = __ldg(iq2s_grid + (((qs32 >> 24) & 0xFFu) | (((qh_b >> 6) & 3u) << 8)));
                sumi1 = dp4a(apply_signs_i8x4(g3.x, (sgn32 >> 24) & 0xFu), u6, sumi1);
                sumi1 = dp4a(apply_signs_i8x4(g3.y, (sgn32 >> 28) & 0xFu), u7, sumi1);

                acc_g = fmaf(d8, fmaf(s0, (float)sumi0, s1 * (float)sumi1), acc_g);
            }

            // Up superblock
            {
                const unsigned char* blk = ru + (long long)b * 82;
                float d_all = ld_f16_b2(blk);
                unsigned int qs32  = ld_u32_b2(blk + 2 + 4 * ib);
                unsigned int sgn32 = ld_u32_b2(blk + 34 + 4 * ib);
                unsigned int qh_b  = __ldg(blk + 66 + ib);
                unsigned int sc_b  = __ldg(blk + 74 + ib);
                float s0 = d_all * (0.25f * (0.5f + (float)(sc_b & 0xFu)));
                float s1 = d_all * (0.25f * (0.5f + (float)(sc_b >> 4)));

                int sumi0 = 0, sumi1 = 0;
                uint2 g0 = __ldg(iq2s_grid + ((qs32 & 0xFFu) | ((qh_b & 3u) << 8)));
                sumi0 = dp4a(apply_signs_i8x4(g0.x, sgn32 & 0xFu), u0, sumi0);
                sumi0 = dp4a(apply_signs_i8x4(g0.y, (sgn32 >> 4) & 0xFu), u1, sumi0);

                uint2 g1 = __ldg(iq2s_grid + (((qs32 >> 8) & 0xFFu) | (((qh_b >> 2) & 3u) << 8)));
                sumi0 = dp4a(apply_signs_i8x4(g1.x, (sgn32 >> 8) & 0xFu), u2, sumi0);
                sumi0 = dp4a(apply_signs_i8x4(g1.y, (sgn32 >> 12) & 0xFu), u3, sumi0);

                uint2 g2 = __ldg(iq2s_grid + (((qs32 >> 16) & 0xFFu) | (((qh_b >> 4) & 3u) << 8)));
                sumi1 = dp4a(apply_signs_i8x4(g2.x, (sgn32 >> 16) & 0xFu), u4, sumi1);
                sumi1 = dp4a(apply_signs_i8x4(g2.y, (sgn32 >> 20) & 0xFu), u5, sumi1);

                uint2 g3 = __ldg(iq2s_grid + (((qs32 >> 24) & 0xFFu) | (((qh_b >> 6) & 3u) << 8)));
                sumi1 = dp4a(apply_signs_i8x4(g3.x, (sgn32 >> 24) & 0xFu), u6, sumi1);
                sumi1 = dp4a(apply_signs_i8x4(g3.y, (sgn32 >> 28) & 0xFu), u7, sumi1);

                acc_u = fmaf(d8, fmaf(s0, (float)sumi0, s1 * (float)sumi1), acc_u);
            }
        }
        acc_g = warp_sum_f32(acc_g);
        acc_u = warp_sum_f32(acc_u);
        if (lane == 0) {
            sm_act[local_row] = moe_silu(acc_g) * acc_u;
        }
    }
    __syncthreads();
    if (warp_id == 0) {
        quantize_smem32_to_q8_1(sm_act, out_act_q8 + (long long)slot * (N_out >> 5) + grp_out, lane);
    }
}

// ============================================================================
// 1B. IQ3_XXS Fused Gate + Up + SwiGLU + Q8_1
// ============================================================================
extern "C" __global__ void moe_fused_gate_up_swiglu_q8_1_iq3_xxs_kernel(
    const long long* __restrict__ gate_ptrs,
    const long long* __restrict__ up_ptrs,
    const BlockQ8_1* __restrict__ x_q8,
    BlockQ8_1* __restrict__ out_act_q8,
    const int* __restrict__ d_k_active,
    const unsigned int* __restrict__ iq3xxs_grid,
    int N_out,
    int K
) {
    int slot = blockIdx.y;
    if (d_k_active != 0 && slot >= __ldg(d_k_active)) return;

    int grp_out = blockIdx.x;
    int row_base = grp_out * 32;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int sb = lane >> 3;
    int ib = lane & 7;

    const unsigned char* W_g = (const unsigned char*)__ldg(gate_ptrs + slot);
    const unsigned char* W_u = (const unsigned char*)__ldg(up_ptrs + slot);
    int n_blocks = K >> 8;
    long long row_bytes = (long long)n_blocks * 98;

    __shared__ float sm_act[32];

    #pragma unroll 1
    for (int r = 0; r < 4; ++r) {
        int local_row = warp_id * 4 + r;
        int row = row_base + local_row;
        const unsigned char* rg = W_g + (long long)row * row_bytes;
        const unsigned char* ru = W_u + (long long)row * row_bytes;
        float acc_g = 0.0f;
        float acc_u = 0.0f;

        for (int b = sb; b < n_blocks; b += 4) {
            const BlockQ8_1* bq = x_q8 + (b << 3) + ib;
            float d8 = f16_to_f32(__ldg(&bq->d_f16));
            int u[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) u[j] = __ldg(&bq->qs[j]);

            // Gate
            {
                const unsigned char* blk = rg + (long long)b * 98;
                float d_all = ld_f16_b2(blk);
                unsigned int qs0   = ld_u32_b2(blk + 2 + 8 * ib);
                unsigned int qs1   = ld_u32_b2(blk + 6 + 8 * ib);
                unsigned int aux32 = ld_u32_b2(blk + 66 + 4 * ib);
                float scale = d_all * (0.5f * (0.5f + (float)(aux32 >> 28)));
                int sumi = 0;
                #pragma unroll
                for (int l = 0; l < 4; ++l) {
                    unsigned int qw = (l < 2) ? qs0 : qs1;
                    int sh = (l & 1) * 16;
                    unsigned int g0 = __ldg(iq3xxs_grid + ((qw >> sh) & 0xFFu));
                    unsigned int g1 = __ldg(iq3xxs_grid + ((qw >> (sh + 8)) & 0xFFu));
                    unsigned int s7 = (aux32 >> (7 * l)) & 0x7Fu;
                    unsigned int s8 = s7 | ((__popc(s7) & 1u) << 7);
                    sumi = dp4a(apply_signs_i8x4(g0, s8 & 0xFu), u[2 * l + 0], sumi);
                    sumi = dp4a(apply_signs_i8x4(g1, s8 >> 4),   u[2 * l + 1], sumi);
                }
                acc_g = fmaf(scale * d8, (float)sumi, acc_g);
            }

            // Up
            {
                const unsigned char* blk = ru + (long long)b * 98;
                float d_all = ld_f16_b2(blk);
                unsigned int qs0   = ld_u32_b2(blk + 2 + 8 * ib);
                unsigned int qs1   = ld_u32_b2(blk + 6 + 8 * ib);
                unsigned int aux32 = ld_u32_b2(blk + 66 + 4 * ib);
                float scale = d_all * (0.5f * (0.5f + (float)(aux32 >> 28)));
                int sumi = 0;
                #pragma unroll
                for (int l = 0; l < 4; ++l) {
                    unsigned int qw = (l < 2) ? qs0 : qs1;
                    int sh = (l & 1) * 16;
                    unsigned int g0 = __ldg(iq3xxs_grid + ((qw >> sh) & 0xFFu));
                    unsigned int g1 = __ldg(iq3xxs_grid + ((qw >> (sh + 8)) & 0xFFu));
                    unsigned int s7 = (aux32 >> (7 * l)) & 0x7Fu;
                    unsigned int s8 = s7 | ((__popc(s7) & 1u) << 7);
                    sumi = dp4a(apply_signs_i8x4(g0, s8 & 0xFu), u[2 * l + 0], sumi);
                    sumi = dp4a(apply_signs_i8x4(g1, s8 >> 4),   u[2 * l + 1], sumi);
                }
                acc_u = fmaf(scale * d8, (float)sumi, acc_u);
            }
        }
        acc_g = warp_sum_f32(acc_g);
        acc_u = warp_sum_f32(acc_u);
        if (lane == 0) {
            sm_act[local_row] = moe_silu(acc_g) * acc_u;
        }
    }
    __syncthreads();
    if (warp_id == 0) {
        quantize_smem32_to_q8_1(sm_act, out_act_q8 + (long long)slot * (N_out >> 5) + grp_out, lane);
    }
}

// ============================================================================
// 1C. IQ3_S Fused Gate + Up + SwiGLU + Q8_1
// ============================================================================
extern "C" __global__ void moe_fused_gate_up_swiglu_q8_1_iq3_s_kernel(
    const long long* __restrict__ gate_ptrs,
    const long long* __restrict__ up_ptrs,
    const BlockQ8_1* __restrict__ x_q8,
    BlockQ8_1* __restrict__ out_act_q8,
    const int* __restrict__ d_k_active,
    const unsigned int* __restrict__ iq3s_grid,
    int N_out,
    int K
) {
    int slot = blockIdx.y;
    if (d_k_active != 0 && slot >= __ldg(d_k_active)) return;

    int grp_out = blockIdx.x;
    int row_base = grp_out * 32;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int sb = lane >> 3;
    int ib = lane & 7;
    int sc_idx = ib >> 1;
    int sc_shift = 4 * (ib & 1);

    const unsigned char* W_g = (const unsigned char*)__ldg(gate_ptrs + slot);
    const unsigned char* W_u = (const unsigned char*)__ldg(up_ptrs + slot);
    int n_blocks = K >> 8;
    long long row_bytes = (long long)n_blocks * 110;

    __shared__ float sm_act[32];

    #pragma unroll 1
    for (int r = 0; r < 4; ++r) {
        int local_row = warp_id * 4 + r;
        int row = row_base + local_row;
        const unsigned char* rg = W_g + (long long)row * row_bytes;
        const unsigned char* ru = W_u + (long long)row * row_bytes;
        float acc_g = 0.0f;
        float acc_u = 0.0f;

        for (int b = sb; b < n_blocks; b += 4) {
            const BlockQ8_1* bq = x_q8 + (b << 3) + ib;
            float d8 = f16_to_f32(__ldg(&bq->d_f16));
            int u[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) u[j] = __ldg(&bq->qs[j]);

            // Gate
            {
                const unsigned char* blk = rg + (long long)b * 110;
                float d_all = ld_f16_b2(blk);
                unsigned int qs0   = ld_u32_b2(blk + 2 + 8 * ib);
                unsigned int qs1   = ld_u32_b2(blk + 6 + 8 * ib);
                unsigned int qh_b  = __ldg(blk + 66 + ib);
                unsigned int sgn32 = ld_u32_b2(blk + 74 + 4 * ib);
                unsigned int sc_b  = __ldg(blk + 106 + sc_idx);
                float scale = d_all * (float)(1 + 2 * (int)((sc_b >> sc_shift) & 0xFu));
                int sumi = 0;
                #pragma unroll
                for (int l = 0; l < 4; ++l) {
                    unsigned int qw = (l < 2) ? qs0 : qs1;
                    int sh = (l & 1) * 16;
                    unsigned int idx0 = ((qw >> sh) & 0xFFu) | (((qh_b >> (2 * l)) & 1u) << 8);
                    unsigned int idx1 = ((qw >> (sh + 8)) & 0xFFu) | (((qh_b >> (2 * l + 1)) & 1u) << 8);
                    unsigned int g0 = __ldg(iq3s_grid + idx0);
                    unsigned int g1 = __ldg(iq3s_grid + idx1);
                    unsigned int sb_l = (sgn32 >> (8 * l)) & 0xFFu;
                    sumi = dp4a(apply_signs_i8x4(g0, sb_l & 0xFu), u[2 * l + 0], sumi);
                    sumi = dp4a(apply_signs_i8x4(g1, sb_l >> 4),   u[2 * l + 1], sumi);
                }
                acc_g = fmaf(scale * d8, (float)sumi, acc_g);
            }

            // Up
            {
                const unsigned char* blk = ru + (long long)b * 110;
                float d_all = ld_f16_b2(blk);
                unsigned int qs0   = ld_u32_b2(blk + 2 + 8 * ib);
                unsigned int qs1   = ld_u32_b2(blk + 6 + 8 * ib);
                unsigned int qh_b  = __ldg(blk + 66 + ib);
                unsigned int sgn32 = ld_u32_b2(blk + 74 + 4 * ib);
                unsigned int sc_b  = __ldg(blk + 106 + sc_idx);
                float scale = d_all * (float)(1 + 2 * (int)((sc_b >> sc_shift) & 0xFu));
                int sumi = 0;
                #pragma unroll
                for (int l = 0; l < 4; ++l) {
                    unsigned int qw = (l < 2) ? qs0 : qs1;
                    int sh = (l & 1) * 16;
                    unsigned int idx0 = ((qw >> sh) & 0xFFu) | (((qh_b >> (2 * l)) & 1u) << 8);
                    unsigned int idx1 = ((qw >> (sh + 8)) & 0xFFu) | (((qh_b >> (2 * l + 1)) & 1u) << 8);
                    unsigned int g0 = __ldg(iq3s_grid + idx0);
                    unsigned int g1 = __ldg(iq3s_grid + idx1);
                    unsigned int sb_l = (sgn32 >> (8 * l)) & 0xFFu;
                    sumi = dp4a(apply_signs_i8x4(g0, sb_l & 0xFu), u[2 * l + 0], sumi);
                    sumi = dp4a(apply_signs_i8x4(g1, sb_l >> 4),   u[2 * l + 1], sumi);
                }
                acc_u = fmaf(scale * d8, (float)sumi, acc_u);
            }
        }
        acc_g = warp_sum_f32(acc_g);
        acc_u = warp_sum_f32(acc_u);
        if (lane == 0) {
            sm_act[local_row] = moe_silu(acc_g) * acc_u;
        }
    }
    __syncthreads();
    if (warp_id == 0) {
        quantize_smem32_to_q8_1(sm_act, out_act_q8 + (long long)slot * (N_out >> 5) + grp_out, lane);
    }
}

// ============================================================================
// 2. W4_G32 Dual Gate + Up + SwiGLU + Q8_1 (Shared Experts, 128-bit uint4!)
//    Grid: (N_out / 32,), Block: (256,)
// ============================================================================
extern "C" __global__ void w4_g32_dual_gate_up_swiglu_q8_1_kernel(
    const unsigned char* __restrict__ W_g_q4,
    const unsigned short* __restrict__ W_g_sc,
    const unsigned char* __restrict__ W_u_q4,
    const unsigned short* __restrict__ W_u_sc,
    const BlockQ8_1* __restrict__ x_q8,
    BlockQ8_1* __restrict__ out_act_q8,
    int N_out,
    int K
) {
    int grp_out = blockIdx.x;
    int row_base = grp_out * 32;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n_groups = K >> 5;

    __shared__ float sm_act[32];

    #pragma unroll 1
    for (int r = 0; r < 4; ++r) {
        int local_row = warp_id * 4 + r;
        int row = row_base + local_row;
        const uint4* rg_q4 = (const uint4*)(W_g_q4 + (long long)row * (long long)n_groups * 16);
        const unsigned short* rg_sc = W_g_sc + (long long)row * n_groups;
        const uint4* ru_q4 = (const uint4*)(W_u_q4 + (long long)row * (long long)n_groups * 16);
        const unsigned short* ru_sc = W_u_sc + (long long)row * n_groups;

        float acc_g = 0.0f;
        float acc_u = 0.0f;

        for (int g = lane; g < n_groups; g += 32) {
            const BlockQ8_1* bq = x_q8 + g;
            float d8 = f16_to_f32(__ldg(&bq->d_f16));
            float s8_8 = 8.0f * f16_to_f32(__ldg(&bq->s_f16));
            int u0 = __ldg(&bq->qs[0]); int u1 = __ldg(&bq->qs[1]);
            int u2 = __ldg(&bq->qs[2]); int u3 = __ldg(&bq->qs[3]);
            int u4 = __ldg(&bq->qs[4]); int u5 = __ldg(&bq->qs[5]);
            int u6 = __ldg(&bq->qs[6]); int u7 = __ldg(&bq->qs[7]);

            uint4 vg = __ldg(rg_q4 + g);
            float swg = f16_to_f32(__ldg(rg_sc + g));
            int dot_g = 0;
            dot_g = dp4a((int)(vg.x & 0x0F0F0F0Fu), u0, dot_g);
            dot_g = dp4a((int)(vg.y & 0x0F0F0F0Fu), u1, dot_g);
            dot_g = dp4a((int)(vg.z & 0x0F0F0F0Fu), u2, dot_g);
            dot_g = dp4a((int)(vg.w & 0x0F0F0F0Fu), u3, dot_g);
            dot_g = dp4a((int)((vg.x >> 4) & 0x0F0F0F0Fu), u4, dot_g);
            dot_g = dp4a((int)((vg.y >> 4) & 0x0F0F0F0Fu), u5, dot_g);
            dot_g = dp4a((int)((vg.z >> 4) & 0x0F0F0F0Fu), u6, dot_g);
            dot_g = dp4a((int)((vg.w >> 4) & 0x0F0F0F0Fu), u7, dot_g);
            acc_g += swg * (d8 * (float)dot_g - s8_8);

            uint4 vu = __ldg(ru_q4 + g);
            float swu = f16_to_f32(__ldg(ru_sc + g));
            int dot_u = 0;
            dot_u = dp4a((int)(vu.x & 0x0F0F0F0Fu), u0, dot_u);
            dot_u = dp4a((int)(vu.y & 0x0F0F0F0Fu), u1, dot_u);
            dot_u = dp4a((int)(vu.z & 0x0F0F0F0Fu), u2, dot_u);
            dot_u = dp4a((int)(vu.w & 0x0F0F0F0Fu), u3, dot_u);
            dot_u = dp4a((int)((vu.x >> 4) & 0x0F0F0F0Fu), u4, dot_u);
            dot_u = dp4a((int)((vu.y >> 4) & 0x0F0F0F0Fu), u5, dot_u);
            dot_u = dp4a((int)((vu.z >> 4) & 0x0F0F0F0Fu), u6, dot_u);
            dot_u = dp4a((int)((vu.w >> 4) & 0x0F0F0F0Fu), u7, dot_u);
            acc_u += swu * (d8 * (float)dot_u - s8_8);
        }
        acc_g = warp_sum_f32(acc_g);
        acc_u = warp_sum_f32(acc_u);
        if (lane == 0) {
            sm_act[local_row] = moe_silu(acc_g) * acc_u;
        }
    }
    __syncthreads();
    if (warp_id == 0) {
        quantize_smem32_to_q8_1(sm_act, out_act_q8 + grp_out, lane);
    }
}
"""

_FUSED_MOE_MOD: Optional[CudaModule] = None


def _get_fused_moe_module() -> CudaModule:
    global _FUSED_MOE_MOD
    if _FUSED_MOE_MOD is None:
        os.makedirs(PTX_CACHE_DIR_QWEN4, exist_ok=True)
        _FUSED_MOE_MOD = compile_and_load(
            _FUSED_MOE_W4_CUDA_SRC,
            name="qwen4_fused_moe_w4_v2",
            cache_dir=PTX_CACHE_DIR_QWEN4,
        )
    return _FUSED_MOE_MOD


def moe_fused_gate_up_swiglu_q8_1(
    gate_ptrs: torch.Tensor,
    up_ptrs: torch.Tensor,
    x_q8_1: torch.Tensor,
    out_act_q8_1: Optional[torch.Tensor],
    ggml_type: Union[int, str, object],
    N_out: int = 512,
    K: int = 2048,
    top_k: int = 8,
    d_k_active: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """1-launch Fused Gate+Up+SwiGLU+Q8_1 MoE kernel (IQ2_S, IQ3_XXS, IQ3_S; CUDAGraph-safe)."""
    tid = resolve_ggml_type(ggml_type)
    if tid not in FUSED_MOE_SUPPORTED_TYPES:
        raise ValueError(f"ggml_type={tid} not supported by moe_fused_gate_up_swiglu_q8_1")
    if N_out % Q8_1_BLOCK_ELEMS != 0:
        raise ValueError(f"N_out={N_out} must be divisible by 32")
    if K % 256 != 0:
        raise ValueError(f"K={K} must be divisible by 256")

    if out_act_q8_1 is None:
        out_act_q8_1 = torch.empty(
            (top_k, (N_out // Q8_1_BLOCK_ELEMS) * Q8_1_BLOCK_BYTES),
            device=x_q8_1.device,
            dtype=torch.uint8,
        )

    iq2s_lut, iq3xxs_lut, iq3s_lut = _get_iq_dp4a_luts(x_q8_1.device)
    lut = iq2s_lut if tid == GGML_TYPE_IQ2_S else (iq3xxs_lut if tid == GGML_TYPE_IQ3_XXS else iq3s_lut)
    dk_arg = d_k_active if d_k_active is not None else ctypes.c_uint64(0)

    mod = _get_fused_moe_module()
    k = mod.get_kernel(_TYPE_TO_FUSED_KERNEL[tid])
    k.launch(
        (N_out // 32, top_k),
        (256,),
        (gate_ptrs, up_ptrs, x_q8_1, out_act_q8_1, dk_arg, lut, int(N_out), int(K)),
    )
    return out_act_q8_1


def w4_g32_dual_gate_up_swiglu_q8_1(
    W_g_q4: torch.Tensor,
    W_g_sc: torch.Tensor,
    W_u_q4: torch.Tensor,
    W_u_sc: torch.Tensor,
    x_q8_1: torch.Tensor,
    out_act_q8_1: Optional[torch.Tensor] = None,
    N_out: int = 512,
    K: int = 2048,
) -> torch.Tensor:
    """1-launch Fused Dual Gate+Up+SwiGLU+Q8_1 kernel for W4_G32 Shared Experts (CUDAGraph-safe)."""
    if N_out % Q8_1_BLOCK_ELEMS != 0:
        raise ValueError(f"N_out={N_out} must be divisible by 32")
    if K % 32 != 0:
        raise ValueError(f"K={K} must be divisible by 32")
    if out_act_q8_1 is None:
        out_act_q8_1 = torch.empty(
            ((N_out // Q8_1_BLOCK_ELEMS) * Q8_1_BLOCK_BYTES,),
            device=x_q8_1.device,
            dtype=torch.uint8,
        )

    mod = _get_fused_moe_module()
    k = mod.get_kernel("w4_g32_dual_gate_up_swiglu_q8_1_kernel")
    k.launch((N_out // 32,), (256,), (W_g_q4, W_g_sc, W_u_q4, W_u_sc, x_q8_1, out_act_q8_1, int(N_out), int(K)))
    return out_act_q8_1


__all__ = [
    "FUSED_MOE_SUPPORTED_TYPES",
    "moe_fused_gate_up_swiglu_q8_1",
    "w4_g32_dual_gate_up_swiglu_q8_1",
]
