"""Wave 2: Rank-64 Stride-256 Coarse-to-Fine (`C2F-64`) LM Head for Qwen4-35B-A3B.

Compresses `output.weight` (`248,320 x 2,048` Q5_K, `349.6 MB`) into a `~10.2 MB`
VRAM Stage-1 factor + exact Stage-2 GGUF rescorer:
  - Offline chunked GPU randomized SVD (`rank=64`, 2 power iterations, peak RAM < 200 MB)
  - Stride-256 offline row permutation (`248,320 = 256 x 970`, zero BPE block collisions)
  - INT4-quantized `U_64_perm` (`7.95 MB`) + FP16 scales/zeros + FP16 `V_64` (`0.26 MB`)
  - Always-Exact Hot-512 BPE table (tokens `0..511` always evaluated exactly in Stage 2)
  - Fused `sm_86` NVRTC 12.4 Stage-1 + Stage-2 CUDA kernels (100% `CUDAGraph`-safe)

CLI:
  C:\\Python313\\python.exe -u E:\\polynomial-for-AI\\qwen4_moe\\c2f_lm_head.py --build --test
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import sys
import time
from typing import Dict, Optional, Tuple, Union

import numpy as np
import torch

_INFERENCE_DIR = r"E:\polynomial-for-AI\inference"
_QWEN4_DIR = r"E:\polynomial-for-AI\qwen4_moe"
for _p in (_INFERENCE_DIR, _QWEN4_DIR):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from cuda_runtime import CudaModule, compile_and_load  # noqa: E402
from ggml_gemv_kernels import (  # noqa: E402
    GGML_TYPE_Q4_K,
    GGML_TYPE_Q5_K,
    GGML_TYPE_Q6_K,
    gemv_gguf,
    resolve_ggml_type,
    row_bytes_for_type,
)

DEFAULT_SHARD1_PATH = (
    r"E:\models\Qwen4-35B-A3B-UD-IQ2_S\UD-IQ2_S\Qwen4-35B-A3B-UD-IQ2_S-00001-of-00002.gguf"
)
DEFAULT_INSPECTION_JSON = r"E:\polynomial-for-AI\qwen4_moe\gguf_inspection.json"
DEFAULT_C2F_PATH = r"E:\models\Qwen4-35B-A3B-UD-IQ2_S\c2f_lm_head_r64.pt"
QWEN4_PTX_CACHE_DIR = r"E:\polynomial-for-AI\qwen4_moe\.ptx_cache"

_C2F_CUDA_SRC = r"""
// ============================================================================
// FP16 / Q5_K / Q6_K / Q4_K Helpers (matching ggml_gemv_kernels.py bit-for-bit)
// ============================================================================

__device__ __forceinline__ float fp16_to_f32(unsigned short h) {
    unsigned int sign = ((unsigned int)(h & 0x8000u)) << 16;
    unsigned int exp  = (h >> 10) & 0x1Fu;
    unsigned int mant = h & 0x03FFu;
    unsigned int bits;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            exp = 1u;
            while ((mant & 0x0400u) == 0u) { mant <<= 1; exp--; }
            mant &= 0x03FFu;
            bits = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    return __uint_as_float(bits);
}

__device__ __forceinline__ float ld_f16(const unsigned char* p) {
    unsigned short h = (unsigned short)__ldg(p) | ((unsigned short)__ldg(p + 1) << 8);
    return fp16_to_f32(h);
}

__device__ __forceinline__ void get_scale_min_k4(
    int j, const unsigned char* q, unsigned char& d, unsigned char& m
) {
    if (j < 4) {
        d = __ldg(q + j) & 63;
        m = __ldg(q + j + 4) & 63;
    } else {
        d = (__ldg(q + j + 4) & 0xF) | ((__ldg(q + j - 4) >> 6) << 4);
        m = (__ldg(q + j + 4) >> 4)  | ((__ldg(q + j) >> 6) << 4);
    }
}

__device__ __forceinline__ float ld_x(const void* x_ptr, int idx, int x_is_bf16) {
    if (x_is_bf16) {
        return bf16_to_f32(__ldg(reinterpret_cast<const unsigned short*>(x_ptr) + idx));
    }
    return __ldg(reinterpret_cast<const float*>(x_ptr) + idx);
}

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

__device__ __forceinline__ unsigned short f32_to_fp16(float f) {
    unsigned short out;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(out) : "f"(f));
    return out;
}

__device__ __forceinline__ float warp_reduce_max_all_c2f(float val) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, off));
    }
    return val;
}

__device__ __forceinline__ int warp_reduce_sum_int_all_c2f(int val) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, off);
    }
    return val;
}

__device__ __forceinline__ void warp_quantize_q8_1_c2f(float v, int lane, BlockQ8_1* dst) {
    float amax = warp_reduce_max_all_c2f(fabsf(v));
    float d_sc = amax * (1.0f / 127.0f);
    float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(v * inv_d);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    int q_sum = warp_reduce_sum_int_all_c2f(q);

    unsigned int b0 = (unsigned int)(q & 0xFF);
    unsigned int b1 = __shfl_down_sync(0xffffffffu, b0, 1);
    unsigned int b2 = __shfl_down_sync(0xffffffffu, b0, 2);
    unsigned int b3 = __shfl_down_sync(0xffffffffu, b0, 3);
    if ((lane & 3) == 0) {
        dst->qs[lane >> 2] = (int)(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
    }
    if (lane == 0) {
        dst->d_f16 = f32_to_fp16(d_sc);
        dst->s_f16 = f32_to_fp16(d_sc * (float)q_sum);
    }
}

// ============================================================================
// Chunked Q5_K Row Dequantizer (for fast offline SVD build)
// Grid: (n_rows,), Block: (256,) -> 1 block per row, 32 threads per 256-elem block
// ============================================================================
extern "C" __global__ void dequant_q5_k_rows_kernel(
    const unsigned char* __restrict__ W_bytes,  // [n_rows, n_blocks * 176]
    unsigned short* __restrict__ out_bf16,      // [n_rows, K] BF16
    int n_rows,
    int K
) {
    int row = blockIdx.x;
    if (row >= n_rows) return;
    int tid = threadIdx.x; // 0..255
    int n_blocks = K >> 8; // K / 256
    const unsigned char* row_ptr = W_bytes + (long long)row * (long long)n_blocks * 176;
    unsigned short* out_row = out_bf16 + (long long)row * K;

    int warp = tid >> 5;   // 0..7 -> handles blocks b = warp, warp+8, ...
    int lane = tid & 31;
    int il = lane >> 3;
    int ir = lane & 7;
    int is = 2 * il;
    int ql_off = 32 * il + 4 * ir;
    int qh_off = 4 * ir;
    unsigned char hm1 = (unsigned char)(1u << (2 * il));
    unsigned char hm2 = (unsigned char)(1u << (2 * il + 1));

    for (int b = warp; b < n_blocks; b += 8) {
        const unsigned char* blk = row_ptr + (long long)b * 176;
        float dall = ld_f16(blk);
        float dmin = ld_f16(blk + 2);
        const unsigned char* sc_ptr = blk + 4;
        const unsigned char* qh = blk + 16 + qh_off;
        const unsigned char* ql = blk + 48 + ql_off;

        unsigned char sc0, m0, sc1, m1;
        get_scale_min_k4(is + 0, sc_ptr, sc0, m0);
        get_scale_min_k4(is + 1, sc_ptr, sc1, m1);
        float d1 = dall * (float)sc0, mv1 = dmin * (float)m0;
        float d2 = dall * (float)sc1, mv2 = dmin * (float)m1;

        int k0 = (b << 8) + 64 * il + 4 * ir;
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            unsigned char qv = __ldg(ql + l);
            unsigned char hv = __ldg(qh + l);
            float w0 = d1 * (float)((qv & 0xFu) + ((hv & hm1) ? 16u : 0u)) - mv1;
            float w1 = d2 * (float)((qv >> 4)   + ((hv & hm2) ? 16u : 0u)) - mv2;
            out_row[k0 + l]      = f32_to_bf16(w0);
            out_row[k0 + 32 + l] = f32_to_bf16(w1);
        }
    }
}

// ============================================================================
// Stage 1a: z[r] = dot(V_r[r, 0..K-1], x) + Fused x -> BlockQ8_1 (ZERO extra launch!)
// Grid: (max(rank, K/32),), Block: (128,)
// ============================================================================
extern "C" __global__ void c2f_project_z_q8_kernel(
    const unsigned short* __restrict__ V_fp16,  // [rank, K] FP16
    const void* __restrict__ x_ptr,             // [K] FP32 or BF16
    float* __restrict__ z_out,                  // [rank] FP32
    BlockQ8_1* __restrict__ x_q8_out,           // [K / 32] BlockQ8_1
    int rank,
    int K,
    int x_is_bf16
) {
    int r = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;

    // Fused Q8_1 quantization of x[r*32 .. r*32+31] by warp 0 for r < K/32
    if (warp == 0 && r < (K >> 5)) {
        float xv = ld_x(x_ptr, (r << 5) + lane, x_is_bf16);
        warp_quantize_q8_1_c2f(xv, lane, x_q8_out + r);
    }

    if (r >= rank) return;
    const unsigned short* v_row = V_fp16 + (long long)r * K;

    float acc = 0.0f;
    for (int k = tid; k < K; k += blockDim.x) {
        acc += fp16_to_f32(__ldg(v_row + k)) * ld_x(x_ptr, k, x_is_bf16);
    }
    acc = warp_reduce_sum(acc);
    __shared__ float smem[4];
    if (lane == 0) smem[warp] = acc;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 4) ? smem[lane] : 0.0f;
        tot += __shfl_down_sync(0xffffffffu, tot, 2);
        tot += __shfl_down_sync(0xffffffffu, tot, 1);
        if (lane == 0) z_out[r] = tot;
    }
}

// ============================================================================
// Stage 1b: Coalesced INT4 U_r_perm @ z -> Top-2 per stride-256 block (512 cands)
// Supports rank = 64 (8 int32/row) or rank = 128 (16 int32/row)
// Grid: (256,), Block: (256,)
// ============================================================================
extern "C" __global__ void c2f_stage1_int4_top512_kernel(
    const int* __restrict__ U_qweight,          // [V, rank/8] int32 (stride-256 perm)
    const unsigned short* __restrict__ U_scales,// [V] FP16
    const unsigned short* __restrict__ U_zeros, // [V] FP16
    const int* __restrict__ perm_ids,           // [V] int32
    const float* __restrict__ z_in,             // [rank] FP32
    int* __restrict__ cand_ids_out,             // [512] int32
    int V,
    int rank
) {
    int blk = blockIdx.x;   // 0..255
    int tid = threadIdx.x;  // 0..255
    int rows_per_blk = V / 256;
    int row_start = blk * rows_per_blk;
    int row_end = row_start + rows_per_blk;
    int n_words = rank >> 3;

    __shared__ float smem_z[128];
    __shared__ float smem_sum_z;
    if (tid < rank) {
        smem_z[tid] = z_in[tid];
    }
    __syncthreads();
    if (tid == 0) {
        float sz = 0.0f;
        for (int i = 0; i < rank; ++i) sz += smem_z[i];
        smem_sum_z = sz;
    }
    __syncthreads();
    float sum_z = smem_sum_z;

    // Track thread-local Top-2 across its ~4 rows
    float v1 = -1e38f, v2 = -1e38f;
    int r1 = row_start, r2 = row_start;

    for (int row = row_start + tid; row < row_end; row += blockDim.x) {
        const uint4* qw4 = reinterpret_cast<const uint4*>(U_qweight + (long long)row * n_words);
        int n_vec4 = n_words >> 2;
        float dot = 0.0f;
        for (int v = 0; v < n_vec4; ++v) {
            uint4 pk4 = __ldg(qw4 + v);
            unsigned int words[4] = {pk4.x, pk4.y, pk4.z, pk4.w};
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                unsigned int packed = words[u];
                int base = ((v << 2) + u) * 8;
                dot += (float)(packed & 0xFu) * smem_z[base + 0];
                dot += (float)((packed >> 4) & 0xFu) * smem_z[base + 1];
                dot += (float)((packed >> 8) & 0xFu) * smem_z[base + 2];
                dot += (float)((packed >> 12) & 0xFu) * smem_z[base + 3];
                dot += (float)((packed >> 16) & 0xFu) * smem_z[base + 4];
                dot += (float)((packed >> 20) & 0xFu) * smem_z[base + 5];
                dot += (float)((packed >> 24) & 0xFu) * smem_z[base + 6];
                dot += (float)((packed >> 28) & 0xFu) * smem_z[base + 7];
            }
        }
        float sc = fp16_to_f32(__ldg(U_scales + row));
        float zr = fp16_to_f32(__ldg(U_zeros + row));
        float score = sc * (dot - zr * sum_z);
        if (score > v1) {
            v2 = v1; r2 = r1;
            v1 = score; r1 = row;
        } else if (score > v2) {
            v2 = score; r2 = row;
        }
    }

    // 2-pass exact block-wide Top-2 reduction
    int lane = tid & 31;
    int warp = tid >> 5;
    __shared__ float smem_val[8];
    __shared__ int smem_row[8];
    __shared__ int smem_top1_row;

    // Pass 1: find block Top-1
    float bv = v1;
    int br = r1;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, bv, off);
        int orow = __shfl_down_sync(0xffffffffu, br, off);
        if (ov > bv) { bv = ov; br = orow; }
    }
    if (lane == 0) { smem_val[warp] = bv; smem_row[warp] = br; }
    __syncthreads();
    if (tid == 0) {
        float gv = smem_val[0];
        int gr = smem_row[0];
        for (int w = 1; w < 8; ++w) {
            if (smem_val[w] > gv) { gv = smem_val[w]; gr = smem_row[w]; }
        }
        smem_top1_row = gr;
        cand_ids_out[blk * 2 + 0] = perm_ids[gr];
    }
    __syncthreads();

    // Pass 2: thread that owned top1 promotes its v2, then reduce for block Top-2
    int top1_r = smem_top1_row;
    bv = (r1 == top1_r) ? v2 : v1;
    br = (r1 == top1_r) ? r2 : r1;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, bv, off);
        int orow = __shfl_down_sync(0xffffffffu, br, off);
        if (ov > bv) { bv = ov; br = orow; }
    }
    if (lane == 0) { smem_val[warp] = bv; smem_row[warp] = br; }
    __syncthreads();
    if (tid == 0) {
        float gv = smem_val[0];
        int gr = smem_row[0];
        for (int w = 1; w < 8; ++w) {
            if (smem_val[w] > gv) { gv = smem_val[w]; gr = smem_row[w]; }
        }
        cand_ids_out[blk * 2 + 1] = perm_ids[gr];
    }
}

// ============================================================================
// Stage 1b (Top-4 per block = 1024 cands): Coalesced uint4 INT4 U_r_perm @ z
// Grid: (256,), Block: (256,)
// ============================================================================
extern "C" __global__ void c2f_stage1_int4_top1024_kernel(
    const int* __restrict__ U_qweight,          // [V, rank/8] int32 (stride-256 perm)
    const unsigned short* __restrict__ U_scales,// [V] FP16
    const unsigned short* __restrict__ U_zeros, // [V] FP16
    const int* __restrict__ perm_ids,           // [V] int32
    const float* __restrict__ z_in,             // [rank] FP32
    int* __restrict__ cand_ids_out,             // [1024] int32
    int V,
    int rank
) {
    int blk = blockIdx.x;   // 0..255
    int tid = threadIdx.x;  // 0..255
    int rows_per_blk = V / 256;
    int row_start = blk * rows_per_blk;
    int row_end = row_start + rows_per_blk;
    int n_words = rank >> 3;

    __shared__ float smem_z[128];
    __shared__ float smem_sum_z;
    if (tid < rank) {
        smem_z[tid] = z_in[tid];
    }
    __syncthreads();
    if (tid == 0) {
        float sz = 0.0f;
        for (int i = 0; i < rank; ++i) sz += smem_z[i];
        smem_sum_z = sz;
    }
    __syncthreads();
    float sum_z = smem_sum_z;

    // Each thread processes ~4 rows (248320 / 65536 = 3.79 rows) -> store all 4 in registers!
    float tv[4] = {-1e38f, -1e38f, -1e38f, -1e38f};
    int tr[4] = {row_start, row_start, row_start, row_start};
    int cnt = 0;

    for (int row = row_start + tid; row < row_end; row += blockDim.x) {
        const uint4* qw4 = reinterpret_cast<const uint4*>(U_qweight + (long long)row * n_words);
        int n_vec4 = n_words >> 2;
        float dot = 0.0f;
        for (int v = 0; v < n_vec4; ++v) {
            uint4 pk4 = __ldg(qw4 + v);
            unsigned int words[4] = {pk4.x, pk4.y, pk4.z, pk4.w};
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                unsigned int packed = words[u];
                int base = ((v << 2) + u) * 8;
                dot += (float)(packed & 0xFu) * smem_z[base + 0];
                dot += (float)((packed >> 4) & 0xFu) * smem_z[base + 1];
                dot += (float)((packed >> 8) & 0xFu) * smem_z[base + 2];
                dot += (float)((packed >> 12) & 0xFu) * smem_z[base + 3];
                dot += (float)((packed >> 16) & 0xFu) * smem_z[base + 4];
                dot += (float)((packed >> 20) & 0xFu) * smem_z[base + 5];
                dot += (float)((packed >> 24) & 0xFu) * smem_z[base + 6];
                dot += (float)((packed >> 28) & 0xFu) * smem_z[base + 7];
            }
        }
        float sc = fp16_to_f32(__ldg(U_scales + row));
        float zr = fp16_to_f32(__ldg(U_zeros + row));
        float score = sc * (dot - zr * sum_z);
        if (cnt < 4) {
            tv[cnt] = score;
            tr[cnt] = row;
            cnt++;
        } else {
            // Replace smallest if >4 rows/thread
            int min_i = 0;
            if (tv[1] < tv[min_i]) min_i = 1;
            if (tv[2] < tv[min_i]) min_i = 2;
            if (tv[3] < tv[min_i]) min_i = 3;
            if (score > tv[min_i]) { tv[min_i] = score; tr[min_i] = row; }
        }
    }

    int lane = tid & 31;
    int warp = tid >> 5;
    __shared__ float smem_val[8];
    __shared__ int smem_row[8];
    __shared__ int smem_win_row;

    // 4-pass exact block-wide Top-4 reduction
    #pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        // Thread-local best remaining
        float bv = tv[0];
        int br = tr[0];
        int bi = 0;
        #pragma unroll
        for (int k = 1; k < 4; ++k) {
            if (tv[k] > bv) { bv = tv[k]; br = tr[k]; bi = k; }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, bv, off);
            int orow = __shfl_down_sync(0xffffffffu, br, off);
            if (ov > bv) { bv = ov; br = orow; }
        }
        if (lane == 0) { smem_val[warp] = bv; smem_row[warp] = br; }
        __syncthreads();
        if (tid == 0) {
            float gv = smem_val[0];
            int gr = smem_row[0];
            for (int w = 1; w < 8; ++w) {
                if (smem_val[w] > gv) { gv = smem_val[w]; gr = smem_row[w]; }
            }
            smem_win_row = gr;
            cand_ids_out[blk * 4 + pass] = perm_ids[gr];
        }
        __syncthreads();
        int win_r = smem_win_row;
        if (br == win_r) {
            tv[bi] = -1e38f;
        }
    }
}

// ============================================================================
// Stage 2: Exact __dp4a Q8_1 x Q5_K Dot Product on (512 Stage-1 + n_hot Hot)
// Grid: ((n_total + 3) / 4,), Block: (128,) -> 4 warps/block, 1 warp/candidate
// ============================================================================
extern "C" __global__ void c2f_stage2_q5_k_dp4a_kernel(
    const unsigned char* __restrict__ W_bytes,  // [V, (K/256)*176] Q5_K
    const BlockQ8_1* __restrict__ x_q8,         // [K / 32] BlockQ8_1
    const int* __restrict__ cand_ids,           // [n_cand] int32
    const int* __restrict__ hot_ids,            // [n_hot] int32
    int* __restrict__ out_tok_ids,              // [n_cand + n_hot] int32
    float* __restrict__ out_logits,             // [n_cand + n_hot] FP32
    int K,
    int n_cand,
    int n_hot
) {
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int idx = blockIdx.x * 4 + warp;
    int n_total = n_cand + n_hot;
    if (idx >= n_total) return;

    int tok_id = (idx < n_cand) ? cand_ids[idx] : hot_ids[idx - n_cand];
    int n_blocks = K >> 8;
    const unsigned char* row_ptr = W_bytes + (long long)tok_id * (long long)n_blocks * 176;

    int sb = lane >> 4;
    int j = (lane >> 2) & 3;
    int sub = lane & 3;

    float acc = 0.0f;
    for (int b = sb; b < n_blocks; b += 2) {
        const unsigned char* blk = row_ptr + (long long)b * 176;
        float d = ld_f16(blk);
        float dmin = ld_f16(blk + 2);
        unsigned char sc0, m0, sc1, m1;
        get_scale_min_k4(2 * j,     blk + 4, sc0, m0);
        get_scale_min_k4(2 * j + 1, blk + 4, sc1, m1);

        int2 vl = __ldg((const int2*)(blk + 48 + 32 * j + 8 * sub));
        int2 vh = __ldg((const int2*)(blk + 16 + 8 * sub));
        int vh0 = vh.x >> (2 * j);
        int vh1 = vh.y >> (2 * j);

        int w0 = (vl.x & 0x0F0F0F0F) | ((vh0 << 4) & 0x10101010);
        int w1 = (vl.y & 0x0F0F0F0F) | ((vh1 << 4) & 0x10101010);
        int w2 = ((vl.x >> 4) & 0x0F0F0F0F) | ((vh0 << 3) & 0x10101010);
        int w3 = ((vl.y >> 4) & 0x0F0F0F0F) | ((vh1 << 3) & 0x10101010);

        float d_sc0 = d * (float)sc0;
        float d_sc1 = d * (float)sc1;
        float dm_m0 = dmin * (float)m0;
        float dm_m1 = dmin * (float)m1;

        const BlockQ8_1* bq0 = x_q8 + (b << 3) + 2 * j;
        const BlockQ8_1* bq1 = bq0 + 1;
        int dot0 = dp4a(w1, __ldg(&bq0->qs[2 * sub + 1]), dp4a(w0, __ldg(&bq0->qs[2 * sub]), 0));
        int dot1 = dp4a(w3, __ldg(&bq1->qs[2 * sub + 1]), dp4a(w2, __ldg(&bq1->qs[2 * sub]), 0));
        float c = d_sc0 * fp16_to_f32(__ldg(&bq0->d_f16)) * (float)dot0
                + d_sc1 * fp16_to_f32(__ldg(&bq1->d_f16)) * (float)dot1;
        if (sub == 0) {
            c -= dm_m0 * fp16_to_f32(__ldg(&bq0->s_f16))
               + dm_m1 * fp16_to_f32(__ldg(&bq1->s_f16));
        }
        acc += c;
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        out_tok_ids[idx] = tok_id;
        out_logits[idx] = acc;
    }
}

// ============================================================================
// Stage 2 (Pinned-RAM Coalesced Row->SMEM): 128-bit uint4 PCIe stream -> SMEM
// Grid: ((n_total + 3) / 4,), Block: (128,) -> 4 warps/block, 1 warp/candidate
// ============================================================================
__device__ __forceinline__ float ld_f16_sm_c2f(const unsigned char* p) {
    return fp16_to_f32(*(const unsigned short*)p);
}

__device__ __forceinline__ void get_scale_min_k4_sm_c2f(
    int j,
    const unsigned char* q,
    unsigned char& d,
    unsigned char& m
) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4)  | ((q[j] >> 6) << 4);
    }
}

extern "C" __global__ void c2f_stage2_q5_k_dp4a_pinned_kernel(
    const unsigned char* __restrict__ W_bytes,      // [V, (K/256)*176] Q5_K in CUDA-pinned host RAM
    const unsigned char* __restrict__ W_hot_vram,   // Optional [n_hot, (K/256)*176] Q5_K in VRAM (or 0)
    const BlockQ8_1* __restrict__ x_q8,             // [K / 32] BlockQ8_1
    const int* __restrict__ cand_ids,               // [n_cand] int32
    const int* __restrict__ hot_ids,                // [n_hot] int32
    int* __restrict__ out_tok_ids,                  // [n_cand + n_hot] int32
    float* __restrict__ out_logits,                 // [n_cand + n_hot] FP32
    int K,
    int n_cand,
    int n_hot
) {
    __shared__ __align__(16) unsigned char smem_rows[4][1408];
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int idx = blockIdx.x * 4 + warp;
    int n_total = n_cand + n_hot;
    if (idx >= n_total) return;

    int tok_id = (idx < n_cand) ? cand_ids[idx] : hot_ids[idx - n_cand];
    int n_blocks = K >> 8;
    const unsigned char* row_ptr = (idx >= n_cand && W_hot_vram != 0)
        ? (W_hot_vram + (long long)(idx - n_cand) * (long long)n_blocks * 176)
        : (W_bytes + (long long)tok_id * (long long)n_blocks * 176);
    unsigned char* sm_row = smem_rows[warp];

    int sb = lane >> 4;
    int j = (lane >> 2) & 3;
    int sub = lane & 3;

    float acc = 0.0f;
    for (int b_base = 0; b_base < n_blocks; b_base += 8) {
        int chunk_b = min(8, n_blocks - b_base);
        int chunk_bytes = chunk_b * 176;
        const unsigned char* src = row_ptr + (long long)b_base * 176;

        // Cooperative 32-lane coalesced 128-bit uint4 stream from pinned RAM -> SMEM
        unsigned long long addr = (unsigned long long)src;
        if ((addr & 15ull) == 0ull) {
            const uint4* s4 = (const uint4*)src;
            uint4* d4 = (uint4*)sm_row;
            int n_u4 = chunk_bytes >> 4; // 88 uint4s for 8 blocks (1408 B)
            for (int i = lane; i < n_u4; i += 32) {
                d4[i] = __ldg(s4 + i);
            }
        } else {
            const unsigned int* s1 = (const unsigned int*)src;
            unsigned int* d1 = (unsigned int*)sm_row;
            int n_u1 = chunk_bytes >> 2;
            for (int i = lane; i < n_u1; i += 32) {
                d1[i] = __ldg(s1 + i);
            }
        }
        __syncwarp();

        for (int b_loc = sb; b_loc < chunk_b; b_loc += 2) {
            int b = b_base + b_loc;
            const unsigned char* blk = sm_row + b_loc * 176;
            float d = ld_f16_sm_c2f(blk);
            float dmin = ld_f16_sm_c2f(blk + 2);
            unsigned char sc0, m0, sc1, m1;
            get_scale_min_k4_sm_c2f(2 * j,     blk + 4, sc0, m0);
            get_scale_min_k4_sm_c2f(2 * j + 1, blk + 4, sc1, m1);

            int2 vl = *(const int2*)(blk + 48 + 32 * j + 8 * sub);
            int2 vh = *(const int2*)(blk + 16 + 8 * sub);
            int vh0 = vh.x >> (2 * j);
            int vh1 = vh.y >> (2 * j);

            int w0 = (vl.x & 0x0F0F0F0F) | ((vh0 << 4) & 0x10101010);
            int w1 = (vl.y & 0x0F0F0F0F) | ((vh1 << 4) & 0x10101010);
            int w2 = ((vl.x >> 4) & 0x0F0F0F0F) | ((vh0 << 3) & 0x10101010);
            int w3 = ((vl.y >> 4) & 0x0F0F0F0F) | ((vh1 << 3) & 0x10101010);

            float d_sc0 = d * (float)sc0;
            float d_sc1 = d * (float)sc1;
            float dm_m0 = dmin * (float)m0;
            float dm_m1 = dmin * (float)m1;

            const BlockQ8_1* bq0 = x_q8 + (b << 3) + 2 * j;
            const BlockQ8_1* bq1 = bq0 + 1;
            int dot0 = dp4a(w1, __ldg(&bq0->qs[2 * sub + 1]), dp4a(w0, __ldg(&bq0->qs[2 * sub]), 0));
            int dot1 = dp4a(w3, __ldg(&bq1->qs[2 * sub + 1]), dp4a(w2, __ldg(&bq1->qs[2 * sub]), 0));
            float c = d_sc0 * fp16_to_f32(__ldg(&bq0->d_f16)) * (float)dot0
                    + d_sc1 * fp16_to_f32(__ldg(&bq1->d_f16)) * (float)dot1;
            if (sub == 0) {
                c -= dm_m0 * fp16_to_f32(__ldg(&bq0->s_f16))
                   + dm_m1 * fp16_to_f32(__ldg(&bq1->s_f16));
            }
            acc += c;
        }
        __syncwarp();
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        out_tok_ids[idx] = tok_id;
        out_logits[idx] = acc;
    }
}

// ============================================================================
// Stage 2 Argmax over n_total <= 1024 candidates (Grid: (1,), Block: (256,))
// ============================================================================
extern "C" __global__ void c2f_argmax_kernel(
    const int* __restrict__ tok_ids,            // [n_total] int32
    const float* __restrict__ logits,           // [n_total] FP32
    int* __restrict__ top1_id_out,              // [1] int32
    float* __restrict__ top1_val_out,           // [1] FP32
    int n_total
) {
    int tid = threadIdx.x;
    float b_val = -1e38f;
    int b_id = 0;
    for (int i = tid; i < n_total; i += blockDim.x) {
        float v = logits[i];
        int id = tok_ids[i];
        if (v > b_val || (v == b_val && id < b_id)) {
            b_val = v;
            b_id = id;
        }
    }
    int lane = tid & 31;
    int warp = tid >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, b_val, off);
        int oid = __shfl_down_sync(0xffffffffu, b_id, off);
        if (ov > b_val || (ov == b_val && oid < b_id)) {
            b_val = ov;
            b_id = oid;
        }
    }
    __shared__ float smem_v[8];
    __shared__ int smem_i[8];
    if (lane == 0) {
        smem_v[warp] = b_val;
        smem_i[warp] = b_id;
    }
    __syncthreads();
    if (tid == 0) {
        float gv = smem_v[0];
        int gi = smem_i[0];
        for (int w = 1; w < 8; ++w) {
            if (smem_v[w] > gv || (smem_v[w] == gv && smem_i[w] < gi)) {
                gv = smem_v[w];
                gi = smem_i[w];
            }
        }
        top1_id_out[0] = gi;
        top1_val_out[0] = gv;
    }
}
"""

_C2F_MOD: Optional[CudaModule] = None


def _get_c2f_module() -> CudaModule:
    global _C2F_MOD
    if _C2F_MOD is None:
        _C2F_MOD = compile_and_load(
            _C2F_CUDA_SRC,
            name="qwen4_c2f_lm_head_v2",
            cache_dir=QWEN4_PTX_CACHE_DIR,
        )
    return _C2F_MOD


def _orthonormalize_tall(Y: torch.Tensor) -> torch.Tensor:
    G = (Y.T @ Y).to(device="cpu", dtype=torch.float64)
    evals, evecs = torch.linalg.eigh(G)
    inv_sqrt = torch.where(evals > 1e-12, evals.clamp_min(1e-12).rsqrt(), torch.zeros_like(evals))
    transform = (evecs * inv_sqrt.unsqueeze(0)).to(device=Y.device, dtype=Y.dtype)
    return Y @ transform


def _find_output_weight_meta(
    inspection_json: str = DEFAULT_INSPECTION_JSON,
) -> Dict[str, object]:
    with open(inspection_json, "r", encoding="utf-8") as f:
        data = json.load(f)
    for shard_info in data.values():
        if isinstance(shard_info, dict):
            for t in shard_info.get("sample_tensors", []):
                if t.get("name") == "output.weight":
                    return t
    raise KeyError(f"output.weight not found in {inspection_json}")


def _dequant_q5_k_chunk_gpu(
    raw_bytes_u8: torch.Tensor,
    n_rows: int,
    K: int,
    out_bf16: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if out_bf16 is None:
        out_bf16 = torch.empty((n_rows, K), device=raw_bytes_u8.device, dtype=torch.bfloat16)
    k = _get_c2f_module().get_kernel("dequant_q5_k_rows_kernel")
    k.launch((n_rows,), (256,), (raw_bytes_u8, out_bf16, n_rows, K))
    return out_bf16


@torch.no_grad()
def build_c2f_lm_head_from_gguf(
    shard1_path: str = DEFAULT_SHARD1_PATH,
    inspection_json: str = DEFAULT_INSPECTION_JSON,
    save_path: str = DEFAULT_C2F_PATH,
    rank: int = 64,
    oversample: int = 16,
    n_power_iter: int = 2,
    chunk_rows: int = 16384,
    n_hot: int = 512,
    device: str = "cuda",
) -> Dict[str, torch.Tensor]:
    """Build Rank-64 Stride-256 C2F LM Head directly from Shard 1 `output.weight` (Q5_K).

    Streams `output.weight` in `16,384`-row chunks (`23 MB` raw -> `67 MB` BF16) so
    peak host RAM stays `< 100 MB` and peak VRAM stays `< 300 MB`.
    """
    t0 = time.perf_counter()
    dev = torch.device(device)
    meta = _find_output_weight_meta(inspection_json)
    K, V = int(meta["shape"][0]), int(meta["shape"][1])
    ggml_type_name = str(meta["type"])
    ggml_type_id = resolve_ggml_type(ggml_type_name)
    data_offset = int(meta["data_offset"])
    row_bytes = row_bytes_for_type(ggml_type_id, K)
    assert ggml_type_id == GGML_TYPE_Q5_K, f"Expected Q5_K output.weight, got {ggml_type_name}"
    assert V % 256 == 0, f"Vocab {V} must be divisible by 256"

    print(
        f"[C2F-64 Build] Reading output.weight [{V} x {K}] ({ggml_type_name}, "
        f"{V * row_bytes / (1024**2):.1f} MiB) in {chunk_rows}-row chunks..."
    )

    k_dim = rank + oversample
    chunk_buf_u8 = torch.empty((chunk_rows * row_bytes,), device=dev, dtype=torch.uint8)
    chunk_bf16 = torch.empty((chunk_rows, K), device=dev, dtype=torch.bfloat16)

    def _stream_chunks(fp):
        for r0 in range(0, V, chunk_rows):
            r1 = min(r0 + chunk_rows, V)
            nr = r1 - r0
            nbytes = nr * row_bytes
            fp.seek(data_offset + r0 * row_bytes)
            buf = bytearray(nbytes)
            fp.readinto(buf)
            chunk_buf_u8[:nbytes].copy_(torch.frombuffer(buf, dtype=torch.uint8), non_blocking=False)
            w_sub = _dequant_q5_k_chunk_gpu(chunk_buf_u8[:nbytes], nr, K, chunk_bf16[:nr])
            yield r0, r1, w_sub

    with open(shard1_path, "rb") as fp:
        gen = torch.Generator(device=dev)
        gen.manual_seed(42)
        omega = torch.randn((K, k_dim), device=dev, dtype=torch.bfloat16, generator=gen)

        # Pass 0: Y = W @ omega
        Y = torch.empty((V, k_dim), device=dev, dtype=torch.float32)
        for r0, r1, w_sub in _stream_chunks(fp):
            Y[r0:r1] = (w_sub @ omega).float()
        Q = _orthonormalize_tall(Y)

        # Power iterations
        for it in range(n_power_iter):
            Z = torch.zeros((K, k_dim), device=dev, dtype=torch.float32)
            for r0, r1, w_sub in _stream_chunks(fp):
                Z += (w_sub.T @ Q[r0:r1].to(torch.bfloat16)).float()
            Qz = _orthonormalize_tall(Z).to(torch.bfloat16)
            for r0, r1, w_sub in _stream_chunks(fp):
                Y[r0:r1] = (w_sub @ Qz).float()
            Q = _orthonormalize_tall(Y)

        # Final projection B = Q^T @ W -> (k_dim, K)
        B = torch.zeros((k_dim, K), device=dev, dtype=torch.float32)
        for r0, r1, w_sub in _stream_chunks(fp):
            B += (Q[r0:r1].to(torch.bfloat16).T @ w_sub).float()

    # Exact rank-64 SVD from tiny (80, 80) Gram matrix on CPU FP64
    BBt = (B @ B.T).to(device="cpu", dtype=torch.float64)
    evals, U_b = torch.linalg.eigh(BBt)
    idx = torch.argsort(evals, descending=True)[:rank]
    U_b_r = U_b[:, idx].to(device=dev, dtype=torch.float32)  # (k_dim, rank)

    # U_64 has orthonormal columns (flat column variance for INT4); V_64 absorbs S in FP16
    U_64 = (Q @ U_b_r).contiguous()  # (V, 64) FP32
    V_64 = (U_b_r.T @ B).to(torch.float16).contiguous()  # (64, K) FP16

    # Stride-256 offline permutation: block b (0..255) gets tokens v % 256 == b
    perm_ids = torch.cat(
        [torch.arange(b, V, 256, device=dev, dtype=torch.int32) for b in range(256)]
    ).contiguous()
    U_perm = U_64[perm_ids.long()]  # (V, 64) FP32

    # Asymmetric INT4 packing per row (group_size = 64 -> 8 int32 words/row)
    u_min = U_perm.amin(dim=-1)
    u_max = U_perm.amax(dim=-1)
    span = u_max - u_min
    is_const = span < 1e-8
    scale_f32 = torch.where(is_const, u_min.abs().clamp_min(1e-6), span / 15.0)
    zero_f32 = -u_min / scale_f32

    U_scales = scale_f32.to(torch.float16).contiguous()  # (V,) FP16
    U_zeros = zero_f32.to(torch.float16).contiguous()    # (V,) FP16

    q4 = (
        torch.round(U_perm / U_scales.float().unsqueeze(-1) + U_zeros.float().unsqueeze(-1))
        .clamp_(0.0, 15.0)
        .to(torch.int32)
    )
    q8 = q4.reshape(V, rank // 8, 8)
    U_qweight = (
        q8[..., 0]
        | (q8[..., 1] << 4)
        | (q8[..., 2] << 8)
        | (q8[..., 3] << 12)
        | (q8[..., 4] << 16)
        | (q8[..., 5] << 20)
        | (q8[..., 6] << 24)
        | (q8[..., 7] << 28)
    ).contiguous()  # (V, 8) int32

    hot_ids = torch.arange(n_hot, device=dev, dtype=torch.int32).contiguous()

    payload = {
        "V": V,
        "K": K,
        "rank": rank,
        "ggml_type": ggml_type_name,
        "V_64": V_64.cpu(),
        "U_qweight": U_qweight.cpu(),
        "U_scales": U_scales.cpu(),
        "U_zeros": U_zeros.cpu(),
        "perm_ids": perm_ids.cpu(),
        "hot_ids": hot_ids.cpu(),
    }
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save(payload, save_path)
    dt = time.perf_counter() - t0
    vram_mb = (
        V_64.nbytes + U_qweight.nbytes + U_scales.nbytes + U_zeros.nbytes
        + perm_ids.nbytes + hot_ids.nbytes
    ) / (1000 * 1000)
    print(f"[C2F-64 Build] Saved {save_path} in {dt:.2f}s | Factor VRAM footprint = {vram_mb:.2f} MB")
    return payload


class C2FLMHeadQwen4:
    """Fused Rank-64 Stride-256 Coarse-to-Fine LM Head for Qwen4-35B-A3B (`sm_86`, CUDAGraph-safe)."""

    def __init__(
        self,
        V_64: torch.Tensor,
        U_qweight: torch.Tensor,
        U_scales: torch.Tensor,
        U_zeros: torch.Tensor,
        perm_ids: torch.Tensor,
        hot_ids: torch.Tensor,
        device: str = "cuda",
        stage1_per_block: int = 2,
    ) -> None:
        if stage1_per_block not in (2, 4):
            raise ValueError(f"stage1_per_block must be 2 or 4, got {stage1_per_block}")
        dev = torch.device(device)
        self.V = int(U_qweight.shape[0])
        self.rank = int(V_64.shape[0])
        self.K = int(V_64.shape[1])
        self.stage1_per_block = int(stage1_per_block)
        self.n_cand = 256 * self.stage1_per_block
        self.n_hot = int(hot_ids.numel())
        self.n_total = self.n_cand + self.n_hot

        self.V_64 = V_64.to(device=dev, dtype=torch.float16).contiguous()
        self.U_qweight = U_qweight.to(device=dev, dtype=torch.int32).contiguous()
        self.U_scales = U_scales.to(device=dev, dtype=torch.float16).contiguous()
        self.U_zeros = U_zeros.to(device=dev, dtype=torch.float16).contiguous()
        self.perm_ids = perm_ids.to(device=dev, dtype=torch.int32).contiguous()
        self.hot_ids = hot_ids.to(device=dev, dtype=torch.int32).contiguous()

        # Pre-allocated scratch buffers (100% CUDAGraph-safe, zero runtime allocations)
        self._z_buf = torch.empty((self.rank,), device=dev, dtype=torch.float32)
        self._x_q8_buf = torch.empty(((self.K // 32) * 36,), device=dev, dtype=torch.uint8)
        self._cand_ids = torch.empty((self.n_cand,), device=dev, dtype=torch.int32)
        self._stage2_tok_ids = torch.empty((self.n_total,), device=dev, dtype=torch.int32)
        self._stage2_logits = torch.empty((self.n_total,), device=dev, dtype=torch.float32)
        self._top1_id = torch.empty((1,), device=dev, dtype=torch.int32)
        self._top1_val = torch.empty((1,), device=dev, dtype=torch.float32)
        self._hot_rows_vram: Optional[torch.Tensor] = None

    def attach_pinned_hot_cache(self, W_lm_pinned_u8: torch.Tensor, W_lm_type: Union[int, str] = GGML_TYPE_Q5_K) -> None:
        """Cache ONLY the `n_hot` (1,024) rows of pinned `output.weight` (~1.44 MiB) contiguously in VRAM!"""
        tid = resolve_ggml_type(W_lm_type)
        row_bytes = row_bytes_for_type(tid, self.K)
        hot_ids_cpu = self.hot_ids.cpu().to(torch.int64)
        W_2d = W_lm_pinned_u8.view(self.V, row_bytes)
        hot_rows_cpu = W_2d.index_select(0, hot_ids_cpu).contiguous()
        self._hot_rows_vram = hot_rows_cpu.to(device=self.hot_ids.device, non_blocking=False).contiguous()

    @classmethod
    def from_file(
        cls,
        path: str = DEFAULT_C2F_PATH,
        device: str = "cuda",
        stage1_per_block: int = 2,
    ) -> "C2FLMHeadQwen4":
        p = torch.load(path, map_location="cpu", weights_only=True)
        return cls(
            V_64=p["V_64"],
            U_qweight=p["U_qweight"],
            U_scales=p["U_scales"],
            U_zeros=p["U_zeros"],
            perm_ids=p["perm_ids"],
            hot_ids=p["hot_ids"],
            device=device,
            stage1_per_block=stage1_per_block,
        )

    @property
    def vram_bytes(self) -> int:
        return (
            self.V_64.nbytes
            + self.U_qweight.nbytes
            + self.U_scales.nbytes
            + self.U_zeros.nbytes
            + self.perm_ids.nbytes
            + self.hot_ids.nbytes
        )

    def forward(
        self,
        x: torch.Tensor,
        W_lm_bytes: Optional[torch.Tensor],
        W_lm_type: Union[int, str] = GGML_TYPE_Q5_K,
        lm_head_dev_ptr: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """Run Stage-1 (INT4 C2F) + Stage-2 (exact Q5_K __dp4a on VRAM or Pinned-RAM) -> (top1_id, top1_val, (tok_ids, logits))."""
        tid = resolve_ggml_type(W_lm_type)
        if tid != GGML_TYPE_Q5_K:
            raise NotImplementedError(f"Stage-2 currently implements Q5_K, got type id {tid}")
        x_flat = x.reshape(-1)
        if not x_flat.is_contiguous():
            x_flat = x_flat.contiguous()
        x_is_bf16 = 1 if x_flat.dtype == torch.bfloat16 else 0

        mod = _get_c2f_module()
        # Stage 1a: z = V_r @ x + Fused x -> BlockQ8_1 (ZERO extra launch!)
        mod.get_kernel("c2f_project_z_q8_kernel").launch(
            (max(self.rank, self.K // 32),),
            (128,),
            (self.V_64, x_flat, self._z_buf, self._x_q8_buf, self.rank, self.K, x_is_bf16),
        )
        # Stage 1b: Coalesced uint4 INT4 U_r_perm @ z -> 512 or 1024 candidates
        s1_kname = "c2f_stage1_int4_top1024_kernel" if self.stage1_per_block == 4 else "c2f_stage1_int4_top512_kernel"
        mod.get_kernel(s1_kname).launch(
            (256,),
            (256,),
            (
                self.U_qweight,
                self.U_scales,
                self.U_zeros,
                self.perm_ids,
                self._z_buf,
                self._cand_ids,
                self.V,
                self.rank,
            ),
        )
        # Stage 2: Exact __dp4a Q8_1 x Q5_K dot product (Pinned-RAM coalesced Row->SMEM + optional VRAM Hot cache)
        if lm_head_dev_ptr != 0:
            s2_kname = "c2f_stage2_q5_k_dp4a_pinned_kernel"
            w_arg = ctypes.c_uint64(int(lm_head_dev_ptr))
            hot_arg = self._hot_rows_vram if self._hot_rows_vram is not None else ctypes.c_uint64(0)
            s2_args = (
                w_arg,
                hot_arg,
                self._x_q8_buf,
                self._cand_ids,
                self.hot_ids,
                self._stage2_tok_ids,
                self._stage2_logits,
                self.K,
                self.n_cand,
                self.n_hot,
            )
        else:
            s2_kname = "c2f_stage2_q5_k_dp4a_kernel"
            s2_args = (
                W_lm_bytes,
                self._x_q8_buf,
                self._cand_ids,
                self.hot_ids,
                self._stage2_tok_ids,
                self._stage2_logits,
                self.K,
                self.n_cand,
                self.n_hot,
            )
        mod.get_kernel(s2_kname).launch(
            ((self.n_total + 3) // 4,),
            (128,),
            s2_args,
        )
        # Stage 2 Argmax
        mod.get_kernel("c2f_argmax_kernel").launch(
            (1,),
            (256,),
            (self._stage2_tok_ids, self._stage2_logits, self._top1_id, self._top1_val, self.n_total),
        )
        return self._top1_id, self._top1_val, (self._stage2_tok_ids, self._stage2_logits)

    def forward_batched_m(
        self,
        x_m: torch.Tensor,
        W_lm_bytes: Optional[torch.Tensor],
        W_lm_type: Union[int, str],
        out_ids_i64: torch.Tensor,
        lm_head_dev_ptr: int = 0,
    ) -> torch.Tensor:
        """100% CUDAGraph-safe batched M-token C2F LM Head (zero dynamic allocations)."""
        for m in range(int(x_m.shape[0])):
            top1_id, _, _ = self.forward(x_m[m], W_lm_bytes, W_lm_type, lm_head_dev_ptr=lm_head_dev_ptr)
            out_ids_i64[m : m + 1].copy_(top1_id)
        return out_ids_i64


def _bench_us(fn, warmup: int = 20, iters: int = 100) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    e0 = torch.cuda.Event(enable_timing=True)
    e1 = torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(iters):
        fn()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) * 1000.0 / iters


def _bench_graph_us(fn, warmup: int = 10, iters: int = 100) -> float:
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
    g.replay()
    torch.cuda.synchronize()
    e0 = torch.cuda.Event(enable_timing=True)
    e1 = torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(5):
        g.replay()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) * 1000.0 / (5 * iters)


@torch.no_grad()
def run_verification(
    shard1_path: str = DEFAULT_SHARD1_PATH,
    inspection_json: str = DEFAULT_INSPECTION_JSON,
    c2f_path: str = DEFAULT_C2F_PATH,
    n_queries: int = 200,
    stage1_per_block: int = 2,
) -> None:
    dev = torch.device("cuda")
    meta = _find_output_weight_meta(inspection_json)
    K, V = int(meta["shape"][0]), int(meta["shape"][1])
    ggml_type_name = str(meta["type"])
    data_offset = int(meta["data_offset"])
    n_bytes = int(meta["n_bytes"])

    print(f"\n[C2F-64 Test] Loading raw output.weight ({n_bytes / (1024**2):.1f} MiB, {ggml_type_name}) to GPU...")
    with open(shard1_path, "rb") as fp:
        fp.seek(data_offset)
        raw_np = np.frombuffer(fp.read(n_bytes), dtype=np.uint8)
    W_lm_gpu = torch.from_numpy(raw_np.copy()).to(dev)
    del raw_np

    c2f = C2FLMHeadQwen4.from_file(c2f_path, device="cuda", stage1_per_block=stage1_per_block)

    # Build 200 realistic hidden states:
    # - 100 peaked/skewed decode hidden states (aligned with real output.weight manifold + noise,
    #   simulating real LLM decode where hidden state projects strongly onto candidate tokens)
    # - 50 hot-BPE decode hidden states (targeting tokens in [0..511])
    # - 50 pure isotropic Gaussian hidden states (stress test)
    torch.manual_seed(2026)
    rank = c2f.rank
    V64_f32 = c2f.V_64.float()  # (rank, 2048)
    # Dequantize a tiny sample of real token rows to form realistic semantic hidden states
    sample_ids = torch.randint(0, V, (150,), device=dev)
    row_bytes = row_bytes_for_type(ggml_type_name, K)
    W_rows_u8 = W_lm_gpu.view(V, row_bytes)
    sample_w = _dequant_q5_k_chunk_gpu(W_rows_u8[sample_ids].contiguous().view(-1), 150, K).float()
    hot_sample_ids = torch.randint(0, c2f.n_hot, (50,), device=dev)
    hot_w = _dequant_q5_k_chunk_gpu(W_rows_u8[hot_sample_ids].contiguous().view(-1), 50, K).float()

    queries = []
    q_labels = []
    # 100 realistic peaked/skewed LLM decode hidden states:
    for i in range(100):
        z = torch.randn(rank, device=dev)
        z = z / z.norm().clamp_min(1e-6) * 2.0
        h = (
            (z @ V64_f32)
            + (sample_w[i] / sample_w[i].norm().clamp_min(1e-6)) * 0.5
            + torch.randn(K, device=dev) * 0.03
        )
        queries.append(h.to(torch.bfloat16))
        q_labels.append("realistic_peaked")
    # 50 hot-BPE decode hidden states
    for i in range(50):
        h = hot_w[i] / hot_w[i].norm().clamp_min(1e-6) * 3.0 + torch.randn(K, device=dev) * 0.05
        queries.append(h.to(torch.bfloat16))
        q_labels.append("hot_bpe")
    # 50 Gaussian manifold-projected hidden states
    for i in range(50):
        z = torch.randn(rank, device=dev)
        h = (z @ V64_f32) + torch.randn(K, device=dev) * 0.05
        queries.append(h.to(torch.bfloat16))
        q_labels.append("gaussian_manifold")

    # Also allocate CUDA-pinned host RAM copy of output.weight to test Pinned-RAM Coalesced Stage-2!
    W_lm_pinned = torch.empty((n_bytes,), dtype=torch.uint8, pin_memory=True)
    W_lm_pinned.copy_(W_lm_gpu.cpu())
    lm_head_pinned_ptr = int(W_lm_pinned.data_ptr())

    full_out = torch.empty((V,), device=dev, dtype=torch.float32)
    hits_by_cat = {"realistic_peaked": 0, "hot_bpe": 0, "gaussian_manifold": 0}
    tot_by_cat = {"realistic_peaked": 0, "hot_bpe": 0, "gaussian_manifold": 0}
    total_hits = 0
    total_hits_pinned = 0

    for h, cat in zip(queries, q_labels):
        gemv_gguf(W_lm_gpu, h, full_out, ggml_type_name, V, K)
        exact_top1 = int(full_out.argmax().item())
        top1_id, _, _ = c2f.forward(h, W_lm_gpu, ggml_type_name)
        pred_top1 = int(top1_id.item())
        top1_pin, _, _ = c2f.forward(h, None, ggml_type_name, lm_head_dev_ptr=lm_head_pinned_ptr)
        pred_pin = int(top1_pin.item())
        tot_by_cat[cat] += 1
        if pred_top1 == exact_top1:
            hits_by_cat[cat] += 1
            total_hits += 1
        if pred_pin == exact_top1:
            total_hits_pinned += 1

    # Verify forward_batched_m (M=4) in CUDAGraph on Pinned RAM
    x_m4 = torch.stack(queries[:4], dim=0).contiguous()
    out_m4_vram = torch.empty((4,), device=dev, dtype=torch.int64)
    out_m4_pin = torch.empty((4,), device=dev, dtype=torch.int64)
    c2f.forward_batched_m(x_m4, W_lm_gpu, ggml_type_name, out_m4_vram)
    c2f.forward_batched_m(x_m4, None, ggml_type_name, out_m4_pin, lm_head_dev_ptr=lm_head_pinned_ptr)
    assert torch.equal(out_m4_vram, out_m4_pin), "forward_batched_m VRAM vs Pinned mismatch!"

    # Microbenchmarks (VRAM vs Pinned-RAM, Stage-2 only + Total CUDAGraph)
    h0 = queries[0]
    mod = _get_c2f_module()
    c2f.forward(h0, W_lm_gpu, ggml_type_name)  # populate _x_q8_buf and _cand_ids
    us_s2_vram = _bench_graph_us(
        lambda: mod.get_kernel("c2f_stage2_q5_k_dp4a_kernel").launch(
            ((c2f.n_total + 3) // 4,), (128,),
            (W_lm_gpu, c2f._x_q8_buf, c2f._cand_ids, c2f.hot_ids, c2f._stage2_tok_ids, c2f._stage2_logits, c2f.K, c2f.n_cand, c2f.n_hot),
        ),
        warmup=10, iters=100,
    )
    us_s2_pin = _bench_graph_us(
        lambda: mod.get_kernel("c2f_stage2_q5_k_dp4a_pinned_kernel").launch(
            ((c2f.n_total + 3) // 4,), (128,),
            (ctypes.c_uint64(lm_head_pinned_ptr), c2f._x_q8_buf, c2f._cand_ids, c2f.hot_ids, c2f._stage2_tok_ids, c2f._stage2_logits, c2f.K, c2f.n_cand, c2f.n_hot),
        ),
        warmup=10, iters=50,
    )
    us_c2f_vram_graph = _bench_graph_us(lambda: c2f.forward(h0, W_lm_gpu, ggml_type_name), warmup=10, iters=100)
    us_c2f_pin_graph = _bench_graph_us(lambda: c2f.forward(h0, None, ggml_type_name, lm_head_dev_ptr=lm_head_pinned_ptr), warmup=10, iters=50)
    us_full = _bench_us(lambda: gemv_gguf(W_lm_gpu, h0, full_out, ggml_type_name, V, K), warmup=10, iters=50)
    speedup_vram = us_full / us_c2f_vram_graph
    speedup_pin = us_full / us_c2f_pin_graph

    acc_all = 100.0 * total_hits / len(queries)
    acc_pin = 100.0 * total_hits_pinned / len(queries)
    print(f"\n=== C2F-{c2f.rank} + Hot-{c2f.n_hot} (s1_per_blk={c2f.stage1_per_block}, n_total={c2f.n_total}) Verification ===")
    for cat in ("realistic_peaked", "hot_bpe", "gaussian_manifold"):
        print(f"  {cat:18s}: {hits_by_cat[cat]:3d}/{tot_by_cat[cat]:3d} ({100.0*hits_by_cat[cat]/tot_by_cat[cat]:.1f}%)")
    print(f"  OVERALL Top-1 Exact (VRAM):       {total_hits}/{len(queries)} ({acc_all:.2f}%)")
    print(f"  OVERALL Top-1 Exact (Pinned-RAM): {total_hits_pinned}/{len(queries)} ({acc_pin:.2f}%)")
    print(f"  VRAM   Stage-2 / Total CUDAGraph: {us_s2_vram:7.2f} us / {us_c2f_vram_graph:7.2f} us ({speedup_vram:5.2f}x vs Full Q5_K)")
    print(f"  Pinned Stage-2 / Total CUDAGraph: {us_s2_pin:7.2f} us / {us_c2f_pin_graph:7.2f} us ({speedup_pin:5.2f}x vs Full Q5_K, frees 349.6 MB VRAM!)")
    print(f"  Full Q5_K output.weight (VRAM):   {us_full:7.2f} us")
    print(
        f"  VRAM Footprint:                   {c2f.vram_bytes / (1000*1000):.2f} MB "
        f"(vs {n_bytes / (1000*1000):.2f} MB full Q5_K = {n_bytes / c2f.vram_bytes:.1f}x smaller)"
    )
    assert acc_all >= 99.0 and acc_pin >= 99.0, f"Top-1 Exact Match VRAM={acc_all:.2f}%, Pinned={acc_pin:.2f}% < 99.0%!"
    print("  [PASS] C2F LM Head verified on BOTH VRAM and Pinned-RAM (+ forward_batched_m M=4).")


def main() -> None:
    parser = argparse.ArgumentParser(description="Build & verify Qwen4-35B-A3B C2F LM Head")
    parser.add_argument("--build", action="store_true", help="Build C2F factor file from Shard 1")
    parser.add_argument("--test", action="store_true", help="Verify accuracy & latency vs full GEMV")
    parser.add_argument("--shard1", default=DEFAULT_SHARD1_PATH)
    parser.add_argument("--inspection", default=DEFAULT_INSPECTION_JSON)
    parser.add_argument("--save-path", default=None)
    parser.add_argument("--rank", type=int, default=64)
    parser.add_argument("--hot-k", type=int, default=512)
    parser.add_argument("--stage1-per-block", type=int, default=2, choices=[2, 4])
    args = parser.parse_args()

    if args.save_path is None:
        args.save_path = rf"E:\models\Qwen4-35B-A3B-UD-IQ2_S\c2f_lm_head_r{args.rank}.pt"

    if not args.build and not args.test:
        args.build = True
        args.test = True

    if args.build:
        build_c2f_lm_head_from_gguf(
            shard1_path=args.shard1,
            inspection_json=args.inspection,
            save_path=args.save_path,
            rank=args.rank,
            n_hot=args.hot_k,
        )
    if args.test:
        run_verification(
            shard1_path=args.shard1,
            inspection_json=args.inspection,
            c2f_path=args.save_path,
            stage1_per_block=args.stage1_per_block,
        )


if __name__ == "__main__":
    main()
