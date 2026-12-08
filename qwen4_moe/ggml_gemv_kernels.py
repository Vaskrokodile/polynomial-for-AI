"""Zero-dependency NVRTC 12.4 GGUF Block GEMV & Batched Top-K MoE Megakernels for sm_86 (RTX 3060).

Supports all key GGUF quantization types used in Unsloth Qwen4-35B-A3B UD-IQ2_S and MTP-Q4_K:
  IQ2_S, IQ2_XS, IQ3_S, IQ4_XS, IQ4_NL, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_0, F16, BF16.

Features:
  - 100% header-free NVRTC 12.4 + nvcuda.dll (reuses inference/cuda_runtime.py, CUDAGraph-safe).
  - Compile-time T=1 scalar-accumulator specialization (ZERO local-memory spills!) + T=2..8
    in-register weight reuse (for MTP speculative verification).
  - Shared-memory LUTs for kvalues_iq4nl[16] & ksigns_iq2xs[128] (ZERO constant-cache warp
    serialization!) + L1-cached __ldg grids for IQ2_S/IQ2_XS/IQ3_S.
  - Fused Top-K MoE Expert GEMV supporting BOTH contiguous 3D VRAM tensors AND int64[top_k]
    device/pinned-host pointer tables (mixed VRAM + zero-copy Pinned-RAM experts in ONE launch!).
"""

from __future__ import annotations

import ctypes
import os
import sys
from typing import Dict, Optional, Tuple, Union

import numpy as np
import torch

_INFERENCE_DIR = r"E:\polynomial-for-AI\inference"
if _INFERENCE_DIR not in sys.path:
    sys.path.insert(0, _INFERENCE_DIR)

from cuda_runtime import CudaModule, compile_and_load

PTX_CACHE_DIR_QWEN4 = r"E:\polynomial-for-AI\qwen4_moe\.ptx_cache"

# GGML quantization type IDs (matching gguf.GGMLQuantizationType)
GGML_TYPE_F32 = 0
GGML_TYPE_F16 = 1
GGML_TYPE_Q8_0 = 8
GGML_TYPE_Q2_K = 10
GGML_TYPE_Q3_K = 11
GGML_TYPE_Q4_K = 12
GGML_TYPE_Q5_K = 13
GGML_TYPE_Q6_K = 14
GGML_TYPE_IQ2_XS = 17
GGML_TYPE_IQ3_XXS = 18
GGML_TYPE_IQ4_NL = 20
GGML_TYPE_IQ3_S = 21
GGML_TYPE_IQ2_S = 22
GGML_TYPE_IQ4_XS = 23
GGML_TYPE_BF16 = 30

GGML_NAME_TO_ID: Dict[str, int] = {
    "F32": GGML_TYPE_F32,
    "F16": GGML_TYPE_F16,
    "Q8_0": GGML_TYPE_Q8_0,
    "Q2_K": GGML_TYPE_Q2_K,
    "Q3_K": GGML_TYPE_Q3_K,
    "Q4_K": GGML_TYPE_Q4_K,
    "Q5_K": GGML_TYPE_Q5_K,
    "Q6_K": GGML_TYPE_Q6_K,
    "IQ2_XS": GGML_TYPE_IQ2_XS,
    "IQ3_XXS": GGML_TYPE_IQ3_XXS,
    "IQ4_NL": GGML_TYPE_IQ4_NL,
    "IQ3_S": GGML_TYPE_IQ3_S,
    "IQ2_S": GGML_TYPE_IQ2_S,
    "IQ4_XS": GGML_TYPE_IQ4_XS,
    "BF16": GGML_TYPE_BF16,
}

# (block_elements, block_bytes)
GGML_BLOCK_INFO: Dict[int, Tuple[int, int]] = {
    GGML_TYPE_F32: (1, 4),
    GGML_TYPE_F16: (1, 2),
    GGML_TYPE_BF16: (1, 2),
    GGML_TYPE_Q8_0: (32, 34),
    GGML_TYPE_IQ4_NL: (32, 18),
    GGML_TYPE_Q2_K: (256, 84),
    GGML_TYPE_Q3_K: (256, 110),
    GGML_TYPE_Q4_K: (256, 144),
    GGML_TYPE_Q5_K: (256, 176),
    GGML_TYPE_Q6_K: (256, 210),
    GGML_TYPE_IQ2_XS: (256, 74),
    GGML_TYPE_IQ3_XXS: (256, 98),
    GGML_TYPE_IQ2_S: (256, 82),
    GGML_TYPE_IQ3_S: (256, 110),
    GGML_TYPE_IQ4_XS: (256, 136),
}

SUPPORTED_GGML_TYPES = tuple(GGML_BLOCK_INFO.keys())


def resolve_ggml_type(ggml_type: Union[int, str, object]) -> int:
    if isinstance(ggml_type, int):
        tid = int(ggml_type)
    elif isinstance(ggml_type, str):
        tid = GGML_NAME_TO_ID[ggml_type.upper()]
    elif hasattr(ggml_type, "value"):
        tid = int(ggml_type.value)
    else:
        raise ValueError(f"Unsupported ggml_type: {ggml_type!r}")
    if tid not in GGML_BLOCK_INFO:
        raise ValueError(f"GGML type id {tid} is not supported by ggml_gemv_kernels")
    return tid


def row_bytes_for_type(ggml_type: Union[int, str, object], K: int) -> int:
    tid = resolve_ggml_type(ggml_type)
    blk_elems, blk_bytes = GGML_BLOCK_INFO[tid]
    if K % blk_elems != 0:
        raise ValueError(f"K={K} must be divisible by block_elems={blk_elems} for ggml_type={tid}")
    return (K // blk_elems) * blk_bytes


# ============================================================================
# Static Device LUTs for IQ2_S / IQ2_XS / IQ3_S / IQ3_XXS (L1/smem-cached!)
# ============================================================================
_IQ_LUTS: Dict[torch.device, Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
_IQ_DP4A_LUTS: Dict[torch.device, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _get_iq_luts(device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    entry = _IQ_LUTS.get(device)
    if entry is not None:
        return entry
    import gguf.quants as gq

    if gq.IQ2_S.grid is None:
        gq.IQ2_S.dequantize(np.zeros((1, 82), dtype=np.uint8))
    if gq.IQ2_XS.grid is None:
        gq.IQ2_XS.dequantize(np.zeros((1, 74), dtype=np.uint8))
    if gq.IQ3_S.grid is None:
        gq.IQ3_S.dequantize(np.zeros((1, 110), dtype=np.uint8))
    if gq.IQ3_XXS.grid is None:
        gq.IQ3_XXS.dequantize(np.zeros((1, 98), dtype=np.uint8))

    iq2s_u8 = np.ascontiguousarray(gq.IQ2_S.grid, dtype=np.uint8)
    iq2s_i64 = torch.from_numpy(iq2s_u8.view(np.int64).reshape(1024).copy()).to(device)

    iq2xs_u8 = np.ascontiguousarray(gq.IQ2_XS.grid, dtype=np.uint8)
    iq2xs_i64 = torch.from_numpy(iq2xs_u8.view(np.int64).reshape(512).copy()).to(device)

    # Pre-convert IQ3_S (512, 4) and IQ3_XXS (256, 4) to float32 -> float4 in __shared__ (ZERO I2F!)
    iq3s_f32 = torch.from_numpy(np.ascontiguousarray(gq.IQ3_S.grid, dtype=np.float32)).to(device)
    iq3xxs_f32 = torch.from_numpy(np.ascontiguousarray(gq.IQ3_XXS.grid, dtype=np.float32)).to(device)

    entry = (iq2s_i64, iq2xs_i64, iq3s_f32, iq3xxs_f32)
    _IQ_LUTS[device] = entry
    return entry


def _get_iq_dp4a_luts(device: torch.device) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return packed integer L1 __ldg() grids for __dp4a: (iq2s_i64[1024], iq3xxs_i32[256], iq3s_i32[512])."""
    entry = _IQ_DP4A_LUTS.get(device)
    if entry is not None:
        return entry
    iq2s_i64, _, _, _ = _get_iq_luts(device)
    import gguf.quants as gq

    iq3xxs_u8 = np.ascontiguousarray(gq.IQ3_XXS.grid, dtype=np.uint8)
    iq3xxs_i32 = torch.from_numpy(iq3xxs_u8.view(np.int32).reshape(256).copy()).to(device)

    iq3s_u8 = np.ascontiguousarray(gq.IQ3_S.grid, dtype=np.uint8)
    iq3s_i32 = torch.from_numpy(iq3s_u8.view(np.int32).reshape(512).copy()).to(device)

    entry = (iq2s_i64, iq3xxs_i32, iq3s_i32)
    _IQ_DP4A_LUTS[device] = entry
    return entry


# ============================================================================
# Header-Free NVRTC 12.4 CUDA C++ Source for All 13 GGUF Quant Types
# (compile_and_load auto-prepends BF16_PREAMBLE)
# ============================================================================
_GGML_CUDA_SOURCE = r"""
__device__ __forceinline__ float f16_to_f32(unsigned short h) {
    float out;
    asm("cvt.f32.f16 %0, %1;" : "=f"(out) : "h"(h));
    return out;
}

__device__ __forceinline__ unsigned short ld_u16(const unsigned char* p) {
    return (unsigned short)__ldg(p) | ((unsigned short)__ldg(p + 1) << 8);
}

__device__ __forceinline__ float ld_f16(const unsigned char* p) {
    return f16_to_f32(ld_u16(p));
}

__device__ __forceinline__ float ld_x(const void* x_ptr, long long idx, int x_is_bf16) {
    if (x_is_bf16) {
        return bf16_to_f32(__ldg(((const unsigned short*)x_ptr) + idx));
    }
    return __ldg(((const float*)x_ptr) + idx);
}

__device__ __forceinline__ void st_out(void* out_ptr, long long idx, float val, int out_is_bf16) {
    if (out_is_bf16) {
        ((unsigned short*)out_ptr)[idx] = f32_to_bf16(val);
    } else {
        ((float*)out_ptr)[idx] = val;
    }
}

__device__ __forceinline__ const unsigned char* resolve_expert_ptr(
    const unsigned char* W_base,
    const long long* ptr_table,
    const int* expert_ids,
    long long expert_stride_bytes,
    int slot
) {
    if (ptr_table != 0) {
        return (const unsigned char*)ptr_table[slot];
    }
    if (expert_ids != 0) {
        return W_base + (long long)expert_ids[slot] * expert_stride_bytes;
    }
    return W_base;
}

// Read-only global arrays (staged into __shared__ once per block to avoid constant-cache serialization!)
__device__ const signed char g_kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

__device__ const unsigned char g_ksigns_iq2xs[128] = {
    0, 129, 130, 3, 132, 5, 6, 135, 136, 9, 10, 139, 12, 141, 142, 15,
    144, 17, 18, 147, 20, 149, 150, 23, 24, 153, 154, 27, 156, 29, 30, 159,
    160, 33, 34, 163, 36, 165, 166, 39, 40, 169, 170, 43, 172, 45, 46, 175,
    48, 177, 178, 51, 180, 53, 54, 183, 184, 57, 58, 187, 60, 189, 190, 63,
    192, 65, 66, 195, 68, 197, 198, 71, 72, 201, 202, 75, 204, 77, 78, 207,
    80, 209, 210, 83, 212, 85, 86, 215, 216, 89, 90, 219, 92, 221, 222, 95,
    96, 225, 226, 99, 228, 101, 102, 231, 232, 105, 106, 235, 108, 237, 238, 111,
    240, 113, 114, 243, 116, 245, 246, 119, 120, 249, 250, 123, 252, 125, 126, 255
};

__device__ __forceinline__ void get_scale_min_k4(
    int j,
    const unsigned char* __restrict__ sc,
    unsigned char& d_out,
    unsigned char& m_out
) {
    if (j < 4) {
        d_out = __ldg(sc + j) & 63;
        m_out = __ldg(sc + j + 4) & 63;
    } else {
        d_out = (__ldg(sc + j + 4) & 0xF) | ((__ldg(sc + j - 4) >> 6) << 4);
        m_out = (__ldg(sc + j + 4) >>  4) | ((__ldg(sc + j)     >> 6) << 4);
    }
}

__device__ __forceinline__ int get_q3_scale(const unsigned char* __restrict__ sc, int is) {
    unsigned char us;
    if (is < 4) {
        us = (__ldg(sc + is) & 0xF) | (((__ldg(sc + is + 8) >> 0) & 3) << 4);
    } else if (is < 8) {
        us = (__ldg(sc + is) & 0xF) | (((__ldg(sc + is + 4) >> 2) & 3) << 4);
    } else if (is < 12) {
        us = (__ldg(sc + is - 8) >> 4) | (((__ldg(sc + is) >> 4) & 3) << 4);
    } else {
        us = (__ldg(sc + is - 8) >> 4) | (((__ldg(sc + is - 4) >> 6) & 3) << 4);
    }
    return (int)us - 32;
}

__device__ __forceinline__ void ld_x8(const void* x_ptr, long long idx, int x_is_bf16, float out[8]) {
    if (x_is_bf16) {
        uint4 v = __ldg((const uint4*)(((const unsigned short*)x_ptr) + idx));
        out[0] = bf16_to_f32((unsigned short)(v.x & 0xFFFFu));
        out[1] = bf16_to_f32((unsigned short)(v.x >> 16));
        out[2] = bf16_to_f32((unsigned short)(v.y & 0xFFFFu));
        out[3] = bf16_to_f32((unsigned short)(v.y >> 16));
        out[4] = bf16_to_f32((unsigned short)(v.z & 0xFFFFu));
        out[5] = bf16_to_f32((unsigned short)(v.z >> 16));
        out[6] = bf16_to_f32((unsigned short)(v.w & 0xFFFFu));
        out[7] = bf16_to_f32((unsigned short)(v.w >> 16));
    } else {
        const float4* p = (const float4*)(((const float*)x_ptr) + idx);
        float4 a = __ldg(p);
        float4 b = __ldg(p + 1);
        out[0] = a.x; out[1] = a.y; out[2] = a.z; out[3] = a.w;
        out[4] = b.x; out[5] = b.y; out[6] = b.z; out[7] = b.w;
    }
}

__device__ __forceinline__ void ld_x4(const void* x_ptr, long long idx, int x_is_bf16, float out[4]) {
    if (x_is_bf16) {
        uint2 v = __ldg((const uint2*)(((const unsigned short*)x_ptr) + idx));
        out[0] = bf16_to_f32((unsigned short)(v.x & 0xFFFFu));
        out[1] = bf16_to_f32((unsigned short)(v.x >> 16));
        out[2] = bf16_to_f32((unsigned short)(v.y & 0xFFFFu));
        out[3] = bf16_to_f32((unsigned short)(v.y >> 16));
    } else {
        float4 a = __ldg((const float4*)(((const float*)x_ptr) + idx));
        out[0] = a.x; out[1] = a.y; out[2] = a.z; out[3] = a.w;
    }
}

// ============================================================================
// Zero-spill templated accumulator helpers (BT == 1 uses 1 scalar reg!)
// ============================================================================
template <int BT>
struct TokAcc {
    float v[BT == 1 ? 1 : 8];
    __device__ __forceinline__ void zero() {
        #pragma unroll
        for (int i = 0; i < (BT == 1 ? 1 : 8); ++i) v[i] = 0.0f;
    }
    __device__ __forceinline__ void acc_contig8(
        const float w[8], const void* x_ptr, int k_base,
        long long x_slot_off, long long x_tok_stride, int T, int x_is_bf16
    ) {
        if (BT == 1) {
            float xv[8];
            ld_x8(x_ptr, x_slot_off + k_base, x_is_bf16, xv);
            float s = v[0];
            #pragma unroll
            for (int j = 0; j < 8; ++j) s = fmaf(w[j], xv[j], s);
            v[0] = s;
        } else {
            for (int t = 0; t < T; ++t) {
                float xv[8];
                ld_x8(x_ptr, (long long)t * x_tok_stride + x_slot_off + k_base, x_is_bf16, xv);
                float s = v[t];
                #pragma unroll
                for (int j = 0; j < 8; ++j) s = fmaf(w[j], xv[j], s);
                v[t] = s;
            }
        }
    }
    __device__ __forceinline__ void acc_contig8_scaled(
        float scale, const float qv[8], const void* x_ptr, int k_base,
        long long x_slot_off, long long x_tok_stride, int T, int x_is_bf16
    ) {
        if (BT == 1) {
            float xv[8];
            ld_x8(x_ptr, x_slot_off + k_base, x_is_bf16, xv);
            float d = 0.0f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) d = fmaf(qv[j], xv[j], d);
            v[0] = fmaf(scale, d, v[0]);
        } else {
            for (int t = 0; t < T; ++t) {
                float xv[8];
                ld_x8(x_ptr, (long long)t * x_tok_stride + x_slot_off + k_base, x_is_bf16, xv);
                float d = 0.0f;
                #pragma unroll
                for (int j = 0; j < 8; ++j) d = fmaf(qv[j], xv[j], d);
                v[t] = fmaf(scale, d, v[t]);
            }
        }
    }
    __device__ __forceinline__ void acc_split44(
        const float w[8], const void* x_ptr, int k0, int k1,
        long long x_slot_off, long long x_tok_stride, int T, int x_is_bf16
    ) {
        if (BT == 1) {
            float x0[4], x1[4];
            ld_x4(x_ptr, x_slot_off + k0, x_is_bf16, x0);
            ld_x4(x_ptr, x_slot_off + k1, x_is_bf16, x1);
            float s = v[0];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                s = fmaf(w[j],     x0[j], s);
                s = fmaf(w[j + 4], x1[j], s);
            }
            v[0] = s;
        } else {
            for (int t = 0; t < T; ++t) {
                long long tb = (long long)t * x_tok_stride + x_slot_off;
                float x0[4], x1[4];
                ld_x4(x_ptr, tb + k0, x_is_bf16, x0);
                ld_x4(x_ptr, tb + k1, x_is_bf16, x1);
                float s = v[t];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    s = fmaf(w[j],     x0[j], s);
                    s = fmaf(w[j + 4], x1[j], s);
                }
                v[t] = s;
            }
        }
    }
    __device__ __forceinline__ void acc_stride32(
        float w0, float w1, float w2, float w3, const void* x_ptr, int kb,
        long long x_slot_off, long long x_tok_stride, int T, int x_is_bf16
    ) {
        if (BT == 1) {
            long long xk = x_slot_off + kb;
            float s = v[0];
            s = fmaf(w0, ld_x(x_ptr, xk +  0, x_is_bf16), s);
            s = fmaf(w1, ld_x(x_ptr, xk + 32, x_is_bf16), s);
            s = fmaf(w2, ld_x(x_ptr, xk + 64, x_is_bf16), s);
            s = fmaf(w3, ld_x(x_ptr, xk + 96, x_is_bf16), s);
            v[0] = s;
        } else {
            for (int t = 0; t < T; ++t) {
                long long xk = (long long)t * x_tok_stride + x_slot_off + kb;
                float s = v[t];
                s = fmaf(w0, ld_x(x_ptr, xk +  0, x_is_bf16), s);
                s = fmaf(w1, ld_x(x_ptr, xk + 32, x_is_bf16), s);
                s = fmaf(w2, ld_x(x_ptr, xk + 64, x_is_bf16), s);
                s = fmaf(w3, ld_x(x_ptr, xk + 96, x_is_bf16), s);
                v[t] = s;
            }
        }
    }
    __device__ __forceinline__ void store(
        void* out_ptr, int lane, int slot, int row, int M, int top_k, int T, int out_is_bf16
    ) {
        if (BT == 1) {
            float res = warp_reduce_sum(v[0]);
            if (lane == 0) st_out(out_ptr, (long long)slot * M + row, res, out_is_bf16);
        } else {
            for (int t = 0; t < T; ++t) {
                float res = warp_reduce_sum(v[t]);
                if (lane == 0) {
                    long long oi = ((long long)t * top_k + slot) * M + row;
                    st_out(out_ptr, oi, res, out_is_bf16);
                }
            }
        }
    }
};

// Fast ZERO-I2F uint8->float unpack of 4 bytes using PRMT + FP32 magic bias 0x4B000000 (8388608.0f)
// Avoids sm_86's 16-wide XU/I2F bottleneck by staying 100% on the 64-wide PRMT + 128-wide FP32 FADD pipes!
__device__ __forceinline__ void unpack_u8x4_signed_f32(
    unsigned int packed,
    unsigned int sgn_nibble,
    float& f0, float& f1, float& f2, float& f3
) {
    const unsigned int BIAS_U = 0x4B000000u;
    const float BIAS_F = 8388608.0f;
    float v0 = __uint_as_float(__byte_perm(packed, BIAS_U, 0x7650u)) - BIAS_F;
    float v1 = __uint_as_float(__byte_perm(packed, BIAS_U, 0x7651u)) - BIAS_F;
    float v2 = __uint_as_float(__byte_perm(packed, BIAS_U, 0x7652u)) - BIAS_F;
    float v3 = __uint_as_float(__byte_perm(packed, BIAS_U, 0x7653u)) - BIAS_F;
    f0 = (sgn_nibble & 1u) ? -v0 : v0;
    f1 = (sgn_nibble & 2u) ? -v1 : v1;
    f2 = (sgn_nibble & 4u) ? -v2 : v2;
    f3 = (sgn_nibble & 8u) ? -v3 : v3;
}

// ============================================================================
// 1. IQ2_S GEMV (256 elems, 82 bytes/block; 8 warps/block, 8 KB smem grid, ZERO-I2F PRMT!)
// ============================================================================
template <int BT>
__device__ __forceinline__ void gemv_iq2_s_impl(
    const unsigned char* __restrict__ W_base,
    const long long* __restrict__ ptr_table,
    const int* __restrict__ expert_ids,
    const void* __restrict__ x_ptr,
    void* __restrict__ out_ptr,
    const unsigned long long* __restrict__ iq2s_grid,
    int M, int K, int T, int top_k,
    long long expert_stride_bytes, long long x_slot_stride, long long x_tok_stride,
    int x_is_bf16, int out_is_bf16
) {
    __shared__ uint2 sm_grid[1024];  // 8 KB, loaded by 256 threads (4 uint2/thread!)
    const uint2* g_src = (const uint2*)iq2s_grid;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        sm_grid[threadIdx.x + i * 256] = __ldg(g_src + threadIdx.x + i * 256);
    }
    __syncthreads();

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int slot = blockIdx.y;
    int row_stride = gridDim.x * 8;

    const unsigned char* W_exp = resolve_expert_ptr(W_base, ptr_table, expert_ids, expert_stride_bytes, slot);
    int n_blocks = K >> 8;
    long long row_bytes = (long long)n_blocks * 82;
    long long x_slot_off = (long long)slot * x_slot_stride;

    int il = lane >> 3;
    int ib = lane & 7;
    int q_off = 4 * ib + il;
    int sc_shift = 4 * (il >> 1);
    int qh_shift = 2 * il;

    for (int row = blockIdx.x * 8 + warp_id; row < M; row += row_stride) {
        const unsigned char* row_ptr = W_exp + (long long)row * row_bytes;
        TokAcc<BT> acc;
        acc.zero();

        for (int b = 0; b < n_blocks; ++b) {
            const unsigned char* blk = row_ptr + (long long)b * 82;
            float d_all = (lane == 0) ? ld_f16(blk) : 0.0f;
            d_all = __shfl_sync(0xffffffffu, d_all, 0);

            unsigned int qs_b = __ldg(blk + 2 + q_off);
            unsigned int sgn  = __ldg(blk + 34 + q_off);
            unsigned int qh_b = __ldg(blk + 66 + ib);
            unsigned int sc_b = __ldg(blk + 74 + ib);

            unsigned int idx = qs_b | (((qh_b >> qh_shift) & 3u) << 8);
            uint2 g = sm_grid[idx];
            float scale = d_all * (0.5f + (float)((sc_b >> sc_shift) & 0xFu)) * 0.25f;

            float qv[8];
            unpack_u8x4_signed_f32(g.x, sgn,      qv[0], qv[1], qv[2], qv[3]);
            unpack_u8x4_signed_f32(g.y, sgn >> 4, qv[4], qv[5], qv[6], qv[7]);
            acc.acc_contig8_scaled(scale, qv, x_ptr, (b << 8) + 32 * ib + 8 * il, x_slot_off, x_tok_stride, T, x_is_bf16);
        }
        acc.store(out_ptr, lane, slot, row, M, top_k, T, out_is_bf16);
    }
}

// ============================================================================
// 2. IQ2_XS GEMV (256 elems, 74 bytes/block; 8 warps/block, 4 KB smem grid, ZERO-I2F PRMT!)
// ============================================================================
template <int BT>
__device__ __forceinline__ void gemv_iq2_xs_impl(
    const unsigned char* __restrict__ W_base,
    const long long* __restrict__ ptr_table,
    const int* __restrict__ expert_ids,
    const void* __restrict__ x_ptr,
    void* __restrict__ out_ptr,
    const unsigned long long* __restrict__ iq2xs_grid,
    int M, int K, int T, int top_k,
    long long expert_stride_bytes, long long x_slot_stride, long long x_tok_stride,
    int x_is_bf16, int out_is_bf16
) {
    __shared__ uint2 sm_grid[512];  // 4 KB
    __shared__ unsigned char sm_ksigns[128];
    const uint2* g_src = (const uint2*)iq2xs_grid;
    sm_grid[threadIdx.x]       = __ldg(g_src + threadIdx.x);
    sm_grid[threadIdx.x + 256] = __ldg(g_src + threadIdx.x + 256);
    if (threadIdx.x < 128) sm_ksigns[threadIdx.x] = g_ksigns_iq2xs[threadIdx.x];
    __syncthreads();

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int slot = blockIdx.y;
    int row_stride = gridDim.x * 8;

    const unsigned char* W_exp = resolve_expert_ptr(W_base, ptr_table, expert_ids, expert_stride_bytes, slot);
    int n_blocks = K >> 8;
    long long row_bytes = (long long)n_blocks * 74;
    long long x_slot_off = (long long)slot * x_slot_stride;

    int il = lane >> 3;
    int ib = lane & 7;
    int q_off = 2 * (4 * ib + il);
    int sc_shift = 4 * (il >> 1);

    for (int row = blockIdx.x * 8 + warp_id; row < M; row += row_stride) {
        const unsigned char* row_ptr = W_exp + (long long)row * row_bytes;
        TokAcc<BT> acc;
        acc.zero();

        for (int b = 0; b < n_blocks; ++b) {
            const unsigned char* blk = row_ptr + (long long)b * 74;
            float d_all = (lane == 0) ? ld_f16(blk) : 0.0f;
            d_all = __shfl_sync(0xffffffffu, d_all, 0);

            unsigned int q16 = ld_u16(blk + 2 + q_off);
            unsigned int sc_b = __ldg(blk + 66 + ib);

            uint2 g = sm_grid[q16 & 511u];
            unsigned int sgn = sm_ksigns[q16 >> 9];
            float scale = d_all * (0.5f + (float)((sc_b >> sc_shift) & 0xFu)) * 0.25f;

            float qv[8];
            unpack_u8x4_signed_f32(g.x, sgn,      qv[0], qv[1], qv[2], qv[3]);
            unpack_u8x4_signed_f32(g.y, sgn >> 4, qv[4], qv[5], qv[6], qv[7]);
            acc.acc_contig8_scaled(scale, qv, x_ptr, (b << 8) + 32 * ib + 8 * il, x_slot_off, x_tok_stride, T, x_is_bf16);
        }
        acc.store(out_ptr, lane, slot, row, M, top_k, T, out_is_bf16);
    }
}

// ============================================================================
// 3. IQ3_S GEMV (256 elems, 110 bytes/block; 8 warps/block, 8 KB float4 smem grid -> ZERO I2F/PRMT!)
// ============================================================================
template <int BT>
__device__ __forceinline__ void gemv_iq3_s_impl(
    const unsigned char* __restrict__ W_base,
    const long long* __restrict__ ptr_table,
    const int* __restrict__ expert_ids,
    const void* __restrict__ x_ptr,
    void* __restrict__ out_ptr,
    const float4* __restrict__ iq3s_grid,
    int M, int K, int T, int top_k,
    long long expert_stride_bytes, long long x_slot_stride, long long x_tok_stride,
    int x_is_bf16, int out_is_bf16
) {
    __shared__ float4 sm_grid[512];  // 8 KB ready-to-use float4!
    sm_grid[threadIdx.x]       = __ldg(iq3s_grid + threadIdx.x);
    sm_grid[threadIdx.x + 256] = __ldg(iq3s_grid + threadIdx.x + 256);
    __syncthreads();

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int slot = blockIdx.y;
    int row_stride = gridDim.x * 8;

    const unsigned char* W_exp = resolve_expert_ptr(W_base, ptr_table, expert_ids, expert_stride_bytes, slot);
    int n_blocks = K >> 8;
    long long row_bytes = (long long)n_blocks * 110;
    long long x_slot_off = (long long)slot * x_slot_stride;

    int il = lane >> 3;
    int ib = lane & 7;
    int qs_off = 8 * ib + 2 * il;
    int sgn_off = 4 * ib + il;
    int sc_idx = ib >> 1;
    int sc_shift = 4 * (ib & 1);
    int qh_shift = 2 * il;

    for (int row = blockIdx.x * 8 + warp_id; row < M; row += row_stride) {
        const unsigned char* row_ptr = W_exp + (long long)row * row_bytes;
        TokAcc<BT> acc;
        acc.zero();

        for (int b = 0; b < n_blocks; ++b) {
            const unsigned char* blk = row_ptr + (long long)b * 110;
            float d_all = (lane == 0) ? ld_f16(blk) : 0.0f;
            d_all = __shfl_sync(0xffffffffu, d_all, 0);

            unsigned int q0 = __ldg(blk + 2 + qs_off);
            unsigned int q1 = __ldg(blk + 3 + qs_off);
            unsigned int qh_b = __ldg(blk + 66 + ib);
            unsigned int sgn  = __ldg(blk + 74 + sgn_off);
            unsigned int sc_b = __ldg(blk + 106 + sc_idx);

            unsigned int idx0 = q0 | (((qh_b >> qh_shift) & 1u) << 8);
            unsigned int idx1 = q1 | (((qh_b >> (qh_shift + 1)) & 1u) << 8);
            float4 g0 = sm_grid[idx0];
            float4 g1 = sm_grid[idx1];
            float scale = d_all * (float)(1 + 2 * (int)((sc_b >> sc_shift) & 0xFu));

            float qv[8];
            qv[0] = (sgn & 1u)   ? -g0.x : g0.x;
            qv[1] = (sgn & 2u)   ? -g0.y : g0.y;
            qv[2] = (sgn & 4u)   ? -g0.z : g0.z;
            qv[3] = (sgn & 8u)   ? -g0.w : g0.w;
            qv[4] = (sgn & 16u)  ? -g1.x : g1.x;
            qv[5] = (sgn & 32u)  ? -g1.y : g1.y;
            qv[6] = (sgn & 64u)  ? -g1.z : g1.z;
            qv[7] = (sgn & 128u) ? -g1.w : g1.w;
            acc.acc_contig8_scaled(scale, qv, x_ptr, (b << 8) + 32 * ib + 8 * il, x_slot_off, x_tok_stride, T, x_is_bf16);
        }
        acc.store(out_ptr, lane, slot, row, M, top_k, T, out_is_bf16);
    }
}

// ============================================================================
// 3B. IQ3_XXS GEMV (256 elems, 98 bytes/block; 8 warps/block, 4 KB float4 smem grid -> ZERO I2F/PRMT!)
// ============================================================================
template <int BT>
__device__ __forceinline__ void gemv_iq3_xxs_impl(
    const unsigned char* __restrict__ W_base,
    const long long* __restrict__ ptr_table,
    const int* __restrict__ expert_ids,
    const void* __restrict__ x_ptr,
    void* __restrict__ out_ptr,
    const float4* __restrict__ iq3xxs_grid,
    int M, int K, int T, int top_k,
    long long expert_stride_bytes, long long x_slot_stride, long long x_tok_stride,
    int x_is_bf16, int out_is_bf16
) {
    __shared__ float4 sm_grid[256];         // 4 KB ready-to-use float4!
    __shared__ unsigned char sm_ksigns[128];
    sm_grid[threadIdx.x] = __ldg(iq3xxs_grid + threadIdx.x);
    if (threadIdx.x < 128) sm_ksigns[threadIdx.x] = g_ksigns_iq2xs[threadIdx.x];
    __syncthreads();

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int slot = blockIdx.y;
    int row_stride = gridDim.x * 8;

    const unsigned char* W_exp = resolve_expert_ptr(W_base, ptr_table, expert_ids, expert_stride_bytes, slot);
    int n_blocks = K >> 8;
    long long row_bytes = (long long)n_blocks * 98;
    long long x_slot_off = (long long)slot * x_slot_stride;

    int il = lane >> 3;
    int ib = lane & 7;
    int qs_off = 8 * ib + 2 * il;
    int gas_off = 66 + 4 * ib;
    int sgn_shift = 7 * il;

    for (int row = blockIdx.x * 8 + warp_id; row < M; row += row_stride) {
        const unsigned char* row_ptr = W_exp + (long long)row * row_bytes;
        TokAcc<BT> acc;
        acc.zero();

        for (int b = 0; b < n_blocks; ++b) {
            const unsigned char* blk = row_ptr + (long long)b * 98;
            float d_all = (lane == 0) ? ld_f16(blk) : 0.0f;
            d_all = __shfl_sync(0xffffffffu, d_all, 0);

            unsigned int q0 = __ldg(blk + 2 + qs_off);
            unsigned int q1 = __ldg(blk + 3 + qs_off);
            unsigned int aux32 = (unsigned int)ld_u16(blk + gas_off) | ((unsigned int)ld_u16(blk + gas_off + 2) << 16);

            float4 g0 = sm_grid[q0];
            float4 g1 = sm_grid[q1];
            unsigned int sgn = sm_ksigns[(aux32 >> sgn_shift) & 127u];
            float scale = d_all * (0.5f + (float)(aux32 >> 28)) * 0.5f;

            float qv[8];
            qv[0] = (sgn & 1u)   ? -g0.x : g0.x;
            qv[1] = (sgn & 2u)   ? -g0.y : g0.y;
            qv[2] = (sgn & 4u)   ? -g0.z : g0.z;
            qv[3] = (sgn & 8u)   ? -g0.w : g0.w;
            qv[4] = (sgn & 16u)  ? -g1.x : g1.x;
            qv[5] = (sgn & 32u)  ? -g1.y : g1.y;
            qv[6] = (sgn & 64u)  ? -g1.z : g1.z;
            qv[7] = (sgn & 128u) ? -g1.w : g1.w;
            acc.acc_contig8_scaled(scale, qv, x_ptr, (b << 8) + 32 * ib + 8 * il, x_slot_off, x_tok_stride, T, x_is_bf16);
        }
        acc.store(out_ptr, lane, slot, row, M, top_k, T, out_is_bf16);
    }
}

// ============================================================================
// 4. IQ4_XS GEMV (256 elems, 136 bytes/block; kvalues in __shared__ -> 0% const serialization!)
// ============================================================================
template <int BT>
__device__ __forceinline__ void gemv_iq4_xs_impl(
    const unsigned char* __restrict__ W_base,
    const long long* __restrict__ ptr_table,
    const int* __restrict__ expert_ids,
    const void* __restrict__ x_ptr,
    void* __restrict__ out_ptr,
    int M, int K, int T, int top_k,
    long long expert_stride_bytes, long long x_slot_stride, long long x_tok_stride,
    int x_is_bf16, int out_is_bf16
) {
    __shared__ float sm_kval[16];
    if (threadIdx.x < 16) sm_kval[threadIdx.x] = (float)g_kvalues_iq4nl[threadIdx.x];
    __syncthreads();

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int slot = blockIdx.y;
    int row = blockIdx.x * 4 + warp_id;
    if (row >= M) return;

    const unsigned char* W_exp = resolve_expert_ptr(W_base, ptr_table, expert_ids, expert_stride_bytes, slot);
    int n_blocks = K >> 8;
    const unsigned char* row_ptr = W_exp + (long long)row * (long long)n_blocks * 136;
    long long x_slot_off = (long long)slot * x_slot_stride;

    int il = lane >> 3;
    int ib = lane & 7;
    int qs_off = 16 * ib + 4 * il;
    int sc_idx = ib >> 1;
    int sc_shift = 4 * (ib & 1);
    int sh_shift = 2 * ib;

    TokAcc<BT> acc;
    acc.zero();

    for (int b = 0; b < n_blocks; ++b) {
        const unsigned char* blk = row_ptr + (long long)b * 136;
        float d_all = ld_f16(blk);
        unsigned int sh = ld_u16(blk + 2);
        unsigned int sl = __ldg(blk + 4 + sc_idx);
        int ls = (int)(((sl >> sc_shift) & 0xFu) | (((sh >> sh_shift) & 3u) << 4)) - 32;
        float dl = d_all * (float)ls;

        float w[8];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            unsigned char q = __ldg(blk + 8 + qs_off + j);
            w[j]     = dl * sm_kval[q & 0xFu];
            w[j + 4] = dl * sm_kval[q >> 4];
        }
        int k0 = (b << 8) + 32 * ib + 4 * il;
        acc.acc_split44(w, x_ptr, k0, k0 + 16, x_slot_off, x_tok_stride, T, x_is_bf16);
    }
    acc.store(out_ptr, lane, slot, row, M, top_k, T, out_is_bf16);
}

// ============================================================================
// 5. IQ4_NL GEMV (32 elems, 18 bytes/block; kvalues in __shared__)
// ============================================================================
template <int BT>
__device__ __forceinline__ void gemv_iq4_nl_impl(
    const unsigned char* __restrict__ W_base,
    const long long* __restrict__ ptr_table,
    const int* __restrict__ expert_ids,
    const void* __restrict__ x_ptr,
    void* __restrict__ out_ptr,
    int M, int K, int T, int top_k,
    long long expert_stride_bytes, long long x_slot_stride, long long x_tok_stride,
    int x_is_bf16, int out_is_bf16
) {
    __shared__ float sm_kval[16];
    if (threadIdx.x < 16) sm_kval[threadIdx.x] = (float)g_kvalues_iq4nl[threadIdx.x];
    __syncthreads();

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int slot = blockIdx.y;
    int row = blockIdx.x * 4 + warp_id;
    if (row >= M) return;

    const unsigned char* W_exp = resolve_expert_ptr(W_base, ptr_table, expert_ids, expert_stride_bytes, slot);
    int n_blocks = K >> 5;
    const unsigned char* row_ptr = W_exp + (long long)row * (long long)n_blocks * 18;
    long long x_slot_off = (long long)slot * x_slot_stride;

    int sub_blk = lane >> 2;
    int il = lane & 3;

    TokAcc<BT> acc;
    acc.zero();

    for (int b0 = 0; b0 < n_blocks; b0 += 8) {
        int b = b0 + sub_blk;
        if (b < n_blocks) {
            const unsigned char* blk = row_ptr + (long long)b * 18;
            float d = ld_f16(blk);
            float w[8];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                unsigned char q = __ldg(blk + 2 + 4 * il + j);
                w[j]     = d * sm_kval[q & 0xFu];
                w[j + 4] = d * sm_kval[q >> 4];
            }
            int k0 = (b << 5) + 4 * il;
            acc.acc_split44(w, x_ptr, k0, k0 + 16, x_slot_off, x_tok_stride, T, x_is_bf16);
        }
    }
    acc.store(out_ptr, lane, slot, row, M, top_k, T, out_is_bf16);
}

// ============================================================================
// 6. Q2_K GEMV (256 elems, 84 bytes/block)
// ============================================================================
template <int BT>
__device__ __forceinline__ void gemv_q2_k_impl(
    const unsigned char* __restrict__ W_base,
    const long long* __restrict__ ptr_table,
    const int* __restrict__ expert_ids,
    const void* __restrict__ x_ptr,
    void* __restrict__ out_ptr,
    int M, int K, int T, int top_k,
    long long expert_stride_bytes, long long x_slot_stride, long long x_tok_stride,
    int x_is_bf16, int out_is_bf16
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int slot = blockIdx.y;
    int row = blockIdx.x * 4 + warp_id;
    if (row >= M) return;

    const unsigned char* W_exp = resolve_expert_ptr(W_base, ptr_table, expert_ids, expert_stride_bytes, slot);
    int n_blocks = K >> 8;
    const unsigned char* row_ptr = W_exp + (long long)row * (long long)n_blocks * 84;
    long long x_slot_off = (long long)slot * x_slot_stride;
    int is_half = lane >> 4;

    TokAcc<BT> acc;
    acc.zero();

    for (int b = 0; b < n_blocks; ++b) {
        const unsigned char* blk = row_ptr + (long long)b * 84;
        const unsigned char* sc = blk;
        const unsigned char* qs = blk + 16;
        float dall = ld_f16(blk + 80);
        float dmin = ld_f16(blk + 82);

        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            int is = 8 * n + is_half;
            unsigned char q = __ldg(qs + 32 * n + lane);
            unsigned char sc0 = __ldg(sc + is + 0);
            unsigned char sc2 = __ldg(sc + is + 2);
            unsigned char sc4 = __ldg(sc + is + 4);
            unsigned char sc6 = __ldg(sc + is + 6);

            float w0 = dall * (float)(sc0 & 0xFu) * (float)((q >> 0) & 3u) - dmin * (float)(sc0 >> 4);
            float w1 = dall * (float)(sc2 & 0xFu) * (float)((q >> 2) & 3u) - dmin * (float)(sc2 >> 4);
            float w2 = dall * (float)(sc4 & 0xFu) * (float)((q >> 4) & 3u) - dmin * (float)(sc4 >> 4);
            float w3 = dall * (float)(sc6 & 0xFu) * (float)((q >> 6) & 3u) - dmin * (float)(sc6 >> 4);
            acc.acc_stride32(w0, w1, w2, w3, x_ptr, (b << 8) + 128 * n + lane, x_slot_off, x_tok_stride, T, x_is_bf16);
        }
    }
    acc.store(out_ptr, lane, slot, row, M, top_k, T, out_is_bf16);
}

// ============================================================================
// 7. Q3_K GEMV (256 elems, 110 bytes/block)
// ============================================================================
template <int BT>
__device__ __forceinline__ void gemv_q3_k_impl(
    const unsigned char* __restrict__ W_base,
    const long long* __restrict__ ptr_table,
    const int* __restrict__ expert_ids,
    const void* __restrict__ x_ptr,
    void* __restrict__ out_ptr,
    int M, int K, int T, int top_k,
    long long expert_stride_bytes, long long x_slot_stride, long long x_tok_stride,
    int x_is_bf16, int out_is_bf16
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int slot = blockIdx.y;
    int row = blockIdx.x * 4 + warp_id;
    if (row >= M) return;

    const unsigned char* W_exp = resolve_expert_ptr(W_base, ptr_table, expert_ids, expert_stride_bytes, slot);
    int n_blocks = K >> 8;
    const unsigned char* row_ptr = W_exp + (long long)row * (long long)n_blocks * 110;
    long long x_slot_off = (long long)slot * x_slot_stride;
    int is_half = lane >> 4;

    TokAcc<BT> acc;
    acc.zero();

    for (int b = 0; b < n_blocks; ++b) {
        const unsigned char* blk = row_ptr + (long long)b * 110;
        unsigned char hm = __ldg(blk + lane);
        const unsigned char* qs = blk + 32;
        const unsigned char* sc = blk + 96;
        float d_all = ld_f16(blk + 108);

        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            unsigned char q = __ldg(qs + 32 * n + lane);
            float w[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                unsigned char m = (unsigned char)(1u << (4 * n + j));
                int is = 8 * n + 2 * j + is_half;
                float dl = d_all * (float)get_q3_scale(sc, is);
                int qv = (int)((q >> (2 * j)) & 3u) - ((hm & m) ? 0 : 4);
                w[j] = dl * (float)qv;
            }
            acc.acc_stride32(w[0], w[1], w[2], w[3], x_ptr, (b << 8) + 128 * n + lane, x_slot_off, x_tok_stride, T, x_is_bf16);
        }
    }
    acc.store(out_ptr, lane, slot, row, M, top_k, T, out_is_bf16);
}

// ============================================================================
// 8. Q4_K GEMV (256 elems, 144 bytes/block)
// ============================================================================
template <int BT>
__device__ __forceinline__ void gemv_q4_k_impl(
    const unsigned char* __restrict__ W_base,
    const long long* __restrict__ ptr_table,
    const int* __restrict__ expert_ids,
    const void* __restrict__ x_ptr,
    void* __restrict__ out_ptr,
    int M, int K, int T, int top_k,
    long long expert_stride_bytes, long long x_slot_stride, long long x_tok_stride,
    int x_is_bf16, int out_is_bf16
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int slot = blockIdx.y;
    int row = blockIdx.x * 4 + warp_id;
    if (row >= M) return;

    const unsigned char* W_exp = resolve_expert_ptr(W_base, ptr_table, expert_ids, expert_stride_bytes, slot);
    int n_blocks = K >> 8;
    const unsigned char* row_ptr = W_exp + (long long)row * (long long)n_blocks * 144;
    long long x_slot_off = (long long)slot * x_slot_stride;

    int il = lane >> 3;
    int ir = lane & 7;
    int is = 2 * il;
    int q_off = 32 * il + 4 * ir;

    TokAcc<BT> acc;
    acc.zero();

    for (int b = 0; b < n_blocks; ++b) {
        const unsigned char* blk = row_ptr + (long long)b * 144;
        float dall = ld_f16(blk);
        float dmin = ld_f16(blk + 2);
        const unsigned char* sc_ptr = blk + 4;
        const unsigned char* q = blk + 16 + q_off;

        unsigned char sc0, m0, sc1, m1;
        get_scale_min_k4(is + 0, sc_ptr, sc0, m0);
        get_scale_min_k4(is + 1, sc_ptr, sc1, m1);
        float d1 = dall * (float)sc0, mv1 = dmin * (float)m0;
        float d2 = dall * (float)sc1, mv2 = dmin * (float)m1;

        float w[8];
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            unsigned char qv = __ldg(q + l);
            w[l]     = d1 * (float)(qv & 0xFu) - mv1;
            w[l + 4] = d2 * (float)(qv >> 4)   - mv2;
        }
        int k0 = (b << 8) + 64 * il + 4 * ir;
        acc.acc_split44(w, x_ptr, k0, k0 + 32, x_slot_off, x_tok_stride, T, x_is_bf16);
    }
    acc.store(out_ptr, lane, slot, row, M, top_k, T, out_is_bf16);
}

// ============================================================================
// 9. Q5_K GEMV (256 elems, 176 bytes/block)
// ============================================================================
template <int BT>
__device__ __forceinline__ void gemv_q5_k_impl(
    const unsigned char* __restrict__ W_base,
    const long long* __restrict__ ptr_table,
    const int* __restrict__ expert_ids,
    const void* __restrict__ x_ptr,
    void* __restrict__ out_ptr,
    int M, int K, int T, int top_k,
    long long expert_stride_bytes, long long x_slot_stride, long long x_tok_stride,
    int x_is_bf16, int out_is_bf16
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int slot = blockIdx.y;
    int row = blockIdx.x * 4 + warp_id;
    if (row >= M) return;

    const unsigned char* W_exp = resolve_expert_ptr(W_base, ptr_table, expert_ids, expert_stride_bytes, slot);
    int n_blocks = K >> 8;
    const unsigned char* row_ptr = W_exp + (long long)row * (long long)n_blocks * 176;
    long long x_slot_off = (long long)slot * x_slot_stride;

    int il = lane >> 3;
    int ir = lane & 7;
    int is = 2 * il;
    int ql_off = 32 * il + 4 * ir;
    int qh_off = 4 * ir;
    unsigned char hm1 = (unsigned char)(1u << (2 * il));
    unsigned char hm2 = (unsigned char)(1u << (2 * il + 1));

    TokAcc<BT> acc;
    acc.zero();

    for (int b = 0; b < n_blocks; ++b) {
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

        float w[8];
        #pragma unroll
        for (int l = 0; l < 4; ++l) {
            unsigned char qv = __ldg(ql + l);
            unsigned char hv = __ldg(qh + l);
            w[l]     = d1 * (float)((qv & 0xFu) + ((hv & hm1) ? 16u : 0u)) - mv1;
            w[l + 4] = d2 * (float)((qv >> 4)   + ((hv & hm2) ? 16u : 0u)) - mv2;
        }
        int k0 = (b << 8) + 64 * il + 4 * ir;
        acc.acc_split44(w, x_ptr, k0, k0 + 32, x_slot_off, x_tok_stride, T, x_is_bf16);
    }
    acc.store(out_ptr, lane, slot, row, M, top_k, T, out_is_bf16);
}

// ============================================================================
// 10. Q6_K GEMV (256 elems, 210 bytes/block)
// ============================================================================
template <int BT>
__device__ __forceinline__ void gemv_q6_k_impl(
    const unsigned char* __restrict__ W_base,
    const long long* __restrict__ ptr_table,
    const int* __restrict__ expert_ids,
    const void* __restrict__ x_ptr,
    void* __restrict__ out_ptr,
    int M, int K, int T, int top_k,
    long long expert_stride_bytes, long long x_slot_stride, long long x_tok_stride,
    int x_is_bf16, int out_is_bf16
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int slot = blockIdx.y;
    int row = blockIdx.x * 4 + warp_id;
    if (row >= M) return;

    const unsigned char* W_exp = resolve_expert_ptr(W_base, ptr_table, expert_ids, expert_stride_bytes, slot);
    int n_blocks = K >> 8;
    const unsigned char* row_ptr = W_exp + (long long)row * (long long)n_blocks * 210;
    long long x_slot_off = (long long)slot * x_slot_stride;
    int is_half = lane >> 4;

    TokAcc<BT> acc;
    acc.zero();

    for (int b = 0; b < n_blocks; ++b) {
        const unsigned char* blk = row_ptr + (long long)b * 210;
        const unsigned char* ql_base = blk;
        const unsigned char* qh_base = blk + 128;
        const signed char* sc_base = (const signed char*)(blk + 192);
        float d = ld_f16(blk + 208);

        #pragma unroll
        for (int ip = 0; ip < 2; ++ip) {
            int is = 8 * ip + is_half;
            const unsigned char* ql = ql_base + 64 * ip + lane;
            unsigned char ql0 = __ldg(ql);
            unsigned char ql32 = __ldg(ql + 32);
            unsigned char qh = __ldg(qh_base + 32 * ip + lane);

            int q0 = (int)((ql0  & 0xFu) | (((qh >> 0) & 3u) << 4)) - 32;
            int q1 = (int)((ql32 & 0xFu) | (((qh >> 2) & 3u) << 4)) - 32;
            int q2 = (int)((ql0  >> 4)   | (((qh >> 4) & 3u) << 4)) - 32;
            int q3 = (int)((ql32 >> 4)   | (((qh >> 6) & 3u) << 4)) - 32;

            float w0 = d * (float)__ldg(sc_base + is + 0) * (float)q0;
            float w1 = d * (float)__ldg(sc_base + is + 2) * (float)q1;
            float w2 = d * (float)__ldg(sc_base + is + 4) * (float)q2;
            float w3 = d * (float)__ldg(sc_base + is + 6) * (float)q3;
            acc.acc_stride32(w0, w1, w2, w3, x_ptr, (b << 8) + 128 * ip + lane, x_slot_off, x_tok_stride, T, x_is_bf16);
        }
    }
    acc.store(out_ptr, lane, slot, row, M, top_k, T, out_is_bf16);
}

// ============================================================================
// 11. Q8_0 GEMV (32 elems, 34 bytes/block)
// ============================================================================
template <int BT>
__device__ __forceinline__ void gemv_q8_0_impl(
    const unsigned char* __restrict__ W_base,
    const long long* __restrict__ ptr_table,
    const int* __restrict__ expert_ids,
    const void* __restrict__ x_ptr,
    void* __restrict__ out_ptr,
    int M, int K, int T, int top_k,
    long long expert_stride_bytes, long long x_slot_stride, long long x_tok_stride,
    int x_is_bf16, int out_is_bf16
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int slot = blockIdx.y;
    int row = blockIdx.x * 4 + warp_id;
    if (row >= M) return;

    const unsigned char* W_exp = resolve_expert_ptr(W_base, ptr_table, expert_ids, expert_stride_bytes, slot);
    int n_blocks = K >> 5;
    const unsigned char* row_ptr = W_exp + (long long)row * (long long)n_blocks * 34;
    long long x_slot_off = (long long)slot * x_slot_stride;

    int sub_blk = lane >> 2;
    int il = lane & 3;

    TokAcc<BT> acc;
    acc.zero();

    for (int b0 = 0; b0 < n_blocks; b0 += 8) {
        int b = b0 + sub_blk;
        if (b < n_blocks) {
            const unsigned char* blk = row_ptr + (long long)b * 34;
            float d = ld_f16(blk);
            const signed char* qs = (const signed char*)(blk + 2 + 8 * il);
            float w[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) w[j] = d * (float)__ldg(qs + j);
            acc.acc_contig8(w, x_ptr, (b << 5) + 8 * il, x_slot_off, x_tok_stride, T, x_is_bf16);
        }
    }
    acc.store(out_ptr, lane, slot, row, M, top_k, T, out_is_bf16);
}

// ============================================================================
// 12. F16 & 13. BF16 GEMV (2 bytes/elem; vectorized uint4 8-elem loads)
// ============================================================================
template <int BT, int IS_BF16_W>
__device__ __forceinline__ void gemv_fp16_bf16_impl(
    const unsigned char* __restrict__ W_base,
    const long long* __restrict__ ptr_table,
    const int* __restrict__ expert_ids,
    const void* __restrict__ x_ptr,
    void* __restrict__ out_ptr,
    int M, int K, int T, int top_k,
    long long expert_stride_bytes, long long x_slot_stride, long long x_tok_stride,
    int x_is_bf16, int out_is_bf16
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int slot = blockIdx.y;
    int row = blockIdx.x * 4 + warp_id;
    if (row >= M) return;

    const unsigned char* W_exp = resolve_expert_ptr(W_base, ptr_table, expert_ids, expert_stride_bytes, slot);
    const unsigned short* row_ptr = (const unsigned short*)(W_exp + (long long)row * (long long)K * 2);
    long long x_slot_off = (long long)slot * x_slot_stride;

    TokAcc<BT> acc;
    acc.zero();

    int k_vec = K >> 3;
    const uint4* row_v = (const uint4*)row_ptr;
    for (int i = lane; i < k_vec; i += 32) {
        uint4 v = __ldg(row_v + i);
        float w[8];
        if (IS_BF16_W) {
            w[0] = bf16_to_f32((unsigned short)(v.x & 0xFFFFu)); w[1] = bf16_to_f32((unsigned short)(v.x >> 16));
            w[2] = bf16_to_f32((unsigned short)(v.y & 0xFFFFu)); w[3] = bf16_to_f32((unsigned short)(v.y >> 16));
            w[4] = bf16_to_f32((unsigned short)(v.z & 0xFFFFu)); w[5] = bf16_to_f32((unsigned short)(v.z >> 16));
            w[6] = bf16_to_f32((unsigned short)(v.w & 0xFFFFu)); w[7] = bf16_to_f32((unsigned short)(v.w >> 16));
        } else {
            w[0] = f16_to_f32((unsigned short)(v.x & 0xFFFFu)); w[1] = f16_to_f32((unsigned short)(v.x >> 16));
            w[2] = f16_to_f32((unsigned short)(v.y & 0xFFFFu)); w[3] = f16_to_f32((unsigned short)(v.y >> 16));
            w[4] = f16_to_f32((unsigned short)(v.z & 0xFFFFu)); w[5] = f16_to_f32((unsigned short)(v.z >> 16));
            w[6] = f16_to_f32((unsigned short)(v.w & 0xFFFFu)); w[7] = f16_to_f32((unsigned short)(v.w >> 16));
        }
        acc.acc_contig8(w, x_ptr, i << 3, x_slot_off, x_tok_stride, T, x_is_bf16);
    }
    int k_tail = (k_vec << 3) + lane;
    if (k_tail < K) {
        float wv = IS_BF16_W ? bf16_to_f32(__ldg(row_ptr + k_tail)) : f16_to_f32(__ldg(row_ptr + k_tail));
        if (BT == 1) {
            acc.v[0] = fmaf(wv, ld_x(x_ptr, x_slot_off + k_tail, x_is_bf16), acc.v[0]);
        } else {
            for (int t = 0; t < T; ++t) {
                acc.v[t] = fmaf(wv, ld_x(x_ptr, (long long)t * x_tok_stride + x_slot_off + k_tail, x_is_bf16), acc.v[t]);
            }
        }
    }
    acc.store(out_ptr, lane, slot, row, M, top_k, T, out_is_bf16);
}

// ============================================================================
// 14. F32 GEMV (4 bytes/elem; vectorized 2x float4 = 8 floats/lane -> ~215+ GB/s!)
// ============================================================================
template <int BT>
__device__ __forceinline__ void gemv_f32_impl(
    const unsigned char* __restrict__ W_base,
    const long long* __restrict__ ptr_table,
    const int* __restrict__ expert_ids,
    const void* __restrict__ x_ptr,
    void* __restrict__ out_ptr,
    int M, int K, int T, int top_k,
    long long expert_stride_bytes, long long x_slot_stride, long long x_tok_stride,
    int x_is_bf16, int out_is_bf16
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int slot = blockIdx.y;
    int row = blockIdx.x * 4 + warp_id;
    if (row >= M) return;

    const unsigned char* W_exp = resolve_expert_ptr(W_base, ptr_table, expert_ids, expert_stride_bytes, slot);
    const float* row_ptr = (const float*)(W_exp + (long long)row * (long long)K * 4);
    long long x_slot_off = (long long)slot * x_slot_stride;

    TokAcc<BT> acc;
    acc.zero();

    int k_vec = K >> 3;
    const float4* row_v = (const float4*)row_ptr;
    for (int i = lane; i < k_vec; i += 32) {
        float4 a = __ldg(row_v + 2 * i);
        float4 b = __ldg(row_v + 2 * i + 1);
        float w[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
        acc.acc_contig8(w, x_ptr, i << 3, x_slot_off, x_tok_stride, T, x_is_bf16);
    }
    int k_tail = (k_vec << 3) + lane;
    if (k_tail < K) {
        float wv = __ldg(row_ptr + k_tail);
        if (BT == 1) {
            acc.v[0] = fmaf(wv, ld_x(x_ptr, x_slot_off + k_tail, x_is_bf16), acc.v[0]);
        } else {
            for (int t = 0; t < T; ++t) {
                acc.v[t] = fmaf(wv, ld_x(x_ptr, (long long)t * x_tok_stride + x_slot_off + k_tail, x_is_bf16), acc.v[t]);
            }
        }
    }
    acc.store(out_ptr, lane, slot, row, M, top_k, T, out_is_bf16);
}

// ============================================================================
// Exported extern "C" Entry Points (t1 = zero-spill T=1, tm = multi-token T=2..8)
// ============================================================================
#define DEF_IQ_KERNELS(NAME, IMPL, LUT_T) \
extern "C" __global__ void gemv_##NAME##_t1_kernel( \
    const unsigned char* __restrict__ W_base, const long long* __restrict__ ptr_table, \
    const int* __restrict__ expert_ids, const void* __restrict__ x_ptr, void* __restrict__ out_ptr, \
    const LUT_T* __restrict__ lut, int M, int K, int T, int top_k, \
    long long expert_stride_bytes, long long x_slot_stride, long long x_tok_stride, int x_is_bf16, int out_is_bf16 \
) { IMPL<1>(W_base, ptr_table, expert_ids, x_ptr, out_ptr, lut, M, K, 1, top_k, expert_stride_bytes, x_slot_stride, x_tok_stride, x_is_bf16, out_is_bf16); } \
extern "C" __global__ void gemv_##NAME##_tm_kernel( \
    const unsigned char* __restrict__ W_base, const long long* __restrict__ ptr_table, \
    const int* __restrict__ expert_ids, const void* __restrict__ x_ptr, void* __restrict__ out_ptr, \
    const LUT_T* __restrict__ lut, int M, int K, int T, int top_k, \
    long long expert_stride_bytes, long long x_slot_stride, long long x_tok_stride, int x_is_bf16, int out_is_bf16 \
) { IMPL<0>(W_base, ptr_table, expert_ids, x_ptr, out_ptr, lut, M, K, T, top_k, expert_stride_bytes, x_slot_stride, x_tok_stride, x_is_bf16, out_is_bf16); }

#define DEF_STD_KERNELS(NAME, IMPL) \
extern "C" __global__ void gemv_##NAME##_t1_kernel( \
    const unsigned char* __restrict__ W_base, const long long* __restrict__ ptr_table, \
    const int* __restrict__ expert_ids, const void* __restrict__ x_ptr, void* __restrict__ out_ptr, \
    int M, int K, int T, int top_k, \
    long long expert_stride_bytes, long long x_slot_stride, long long x_tok_stride, int x_is_bf16, int out_is_bf16 \
) { IMPL<1>(W_base, ptr_table, expert_ids, x_ptr, out_ptr, M, K, 1, top_k, expert_stride_bytes, x_slot_stride, x_tok_stride, x_is_bf16, out_is_bf16); } \
extern "C" __global__ void gemv_##NAME##_tm_kernel( \
    const unsigned char* __restrict__ W_base, const long long* __restrict__ ptr_table, \
    const int* __restrict__ expert_ids, const void* __restrict__ x_ptr, void* __restrict__ out_ptr, \
    int M, int K, int T, int top_k, \
    long long expert_stride_bytes, long long x_slot_stride, long long x_tok_stride, int x_is_bf16, int out_is_bf16 \
) { IMPL<0>(W_base, ptr_table, expert_ids, x_ptr, out_ptr, M, K, T, top_k, expert_stride_bytes, x_slot_stride, x_tok_stride, x_is_bf16, out_is_bf16); }

DEF_IQ_KERNELS(iq2_s,   gemv_iq2_s_impl,   unsigned long long)
DEF_IQ_KERNELS(iq2_xs,  gemv_iq2_xs_impl,  unsigned long long)
DEF_IQ_KERNELS(iq3_s,   gemv_iq3_s_impl,   float4)
DEF_IQ_KERNELS(iq3_xxs, gemv_iq3_xxs_impl, float4)

DEF_STD_KERNELS(iq4_xs, gemv_iq4_xs_impl)
DEF_STD_KERNELS(iq4_nl, gemv_iq4_nl_impl)
DEF_STD_KERNELS(q2_k,   gemv_q2_k_impl)
DEF_STD_KERNELS(q3_k,   gemv_q3_k_impl)
DEF_STD_KERNELS(q4_k,   gemv_q4_k_impl)
DEF_STD_KERNELS(q5_k,   gemv_q5_k_impl)
DEF_STD_KERNELS(q6_k,   gemv_q6_k_impl)
DEF_STD_KERNELS(q8_0,   gemv_q8_0_impl)
DEF_STD_KERNELS(f32,    gemv_f32_impl)

extern "C" __global__ void gemv_f16_t1_kernel(
    const unsigned char* __restrict__ W_base, const long long* __restrict__ ptr_table,
    const int* __restrict__ expert_ids, const void* __restrict__ x_ptr, void* __restrict__ out_ptr,
    int M, int K, int T, int top_k,
    long long expert_stride_bytes, long long x_slot_stride, long long x_tok_stride, int x_is_bf16, int out_is_bf16
) { gemv_fp16_bf16_impl<1, 0>(W_base, ptr_table, expert_ids, x_ptr, out_ptr, M, K, 1, top_k, expert_stride_bytes, x_slot_stride, x_tok_stride, x_is_bf16, out_is_bf16); }

extern "C" __global__ void gemv_f16_tm_kernel(
    const unsigned char* __restrict__ W_base, const long long* __restrict__ ptr_table,
    const int* __restrict__ expert_ids, const void* __restrict__ x_ptr, void* __restrict__ out_ptr,
    int M, int K, int T, int top_k,
    long long expert_stride_bytes, long long x_slot_stride, long long x_tok_stride, int x_is_bf16, int out_is_bf16
) { gemv_fp16_bf16_impl<0, 0>(W_base, ptr_table, expert_ids, x_ptr, out_ptr, M, K, T, top_k, expert_stride_bytes, x_slot_stride, x_tok_stride, x_is_bf16, out_is_bf16); }

extern "C" __global__ void gemv_bf16_t1_kernel(
    const unsigned char* __restrict__ W_base, const long long* __restrict__ ptr_table,
    const int* __restrict__ expert_ids, const void* __restrict__ x_ptr, void* __restrict__ out_ptr,
    int M, int K, int T, int top_k,
    long long expert_stride_bytes, long long x_slot_stride, long long x_tok_stride, int x_is_bf16, int out_is_bf16
) { gemv_fp16_bf16_impl<1, 1>(W_base, ptr_table, expert_ids, x_ptr, out_ptr, M, K, 1, top_k, expert_stride_bytes, x_slot_stride, x_tok_stride, x_is_bf16, out_is_bf16); }

extern "C" __global__ void gemv_bf16_tm_kernel(
    const unsigned char* __restrict__ W_base, const long long* __restrict__ ptr_table,
    const int* __restrict__ expert_ids, const void* __restrict__ x_ptr, void* __restrict__ out_ptr,
    int M, int K, int T, int top_k,
    long long expert_stride_bytes, long long x_slot_stride, long long x_tok_stride, int x_is_bf16, int out_is_bf16
) { gemv_fp16_bf16_impl<0, 1>(W_base, ptr_table, expert_ids, x_ptr, out_ptr, M, K, T, top_k, expert_stride_bytes, x_slot_stride, x_tok_stride, x_is_bf16, out_is_bf16); }
"""


_GGML_MOD: Optional[CudaModule] = None


def _get_ggml_module() -> CudaModule:
    global _GGML_MOD
    if _GGML_MOD is None:
        os.makedirs(PTX_CACHE_DIR_QWEN4, exist_ok=True)
        _GGML_MOD = compile_and_load(
            _GGML_CUDA_SOURCE,
            name="qwen4_ggml_gemv_kernels_v2",
            cache_dir=PTX_CACHE_DIR_QWEN4,
        )
    return _GGML_MOD


_TYPE_TO_PREFIX: Dict[int, str] = {
    GGML_TYPE_F32: "gemv_f32",
    GGML_TYPE_IQ2_S: "gemv_iq2_s",
    GGML_TYPE_IQ2_XS: "gemv_iq2_xs",
    GGML_TYPE_IQ3_S: "gemv_iq3_s",
    GGML_TYPE_IQ3_XXS: "gemv_iq3_xxs",
    GGML_TYPE_IQ4_XS: "gemv_iq4_xs",
    GGML_TYPE_IQ4_NL: "gemv_iq4_nl",
    GGML_TYPE_Q2_K: "gemv_q2_k",
    GGML_TYPE_Q3_K: "gemv_q3_k",
    GGML_TYPE_Q4_K: "gemv_q4_k",
    GGML_TYPE_Q5_K: "gemv_q5_k",
    GGML_TYPE_Q6_K: "gemv_q6_k",
    GGML_TYPE_Q8_0: "gemv_q8_0",
    GGML_TYPE_F16: "gemv_f16",
    GGML_TYPE_BF16: "gemv_bf16",
}


def _launch_ggml_gemv(
    W_base: Optional[torch.Tensor],
    ptr_table: Optional[torch.Tensor],
    expert_ids: Optional[torch.Tensor],
    x: torch.Tensor,
    out: torch.Tensor,
    tid: int,
    M: int,
    K: int,
    T: int,
    top_k: int,
    expert_stride_bytes: int,
    x_slot_stride: int,
    x_tok_stride: int,
) -> None:
    if T < 1 or T > 8:
        raise ValueError(f"Supported batch_tokens T is 1..8, got {T}")
    if x.dtype not in (torch.float32, torch.bfloat16):
        raise TypeError(f"x must be float32 or bfloat16, got {x.dtype}")
    if out.dtype not in (torch.float32, torch.bfloat16):
        raise TypeError(f"out must be float32 or bfloat16, got {out.dtype}")

    x_is_bf16 = 1 if x.dtype == torch.bfloat16 else 0
    out_is_bf16 = 1 if out.dtype == torch.bfloat16 else 0

    w_arg = W_base if W_base is not None else ctypes.c_uint64(0)
    pt_arg = ptr_table if ptr_table is not None else ctypes.c_uint64(0)
    eid_arg = expert_ids if expert_ids is not None else ctypes.c_uint64(0)

    mod = _get_ggml_module()
    suffix = "_t1_kernel" if T == 1 else "_tm_kernel"
    k = mod.get_kernel(_TYPE_TO_PREFIX[tid] + suffix)
    if tid in (GGML_TYPE_IQ2_S, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ3_S, GGML_TYPE_IQ3_XXS):
        # 8 warps/block (256 threads), 4 blocks/SM (32 warps/SM) persistent 28-SM-exact grid!
        max_bx = 112 if top_k == 1 else max(28, 224 // top_k)
        grid = (min(max_bx, (M + 7) // 8), top_k)
        block = (256,)
    else:
        grid = ((M + 3) // 4, top_k)
        block = (128,)

    if tid in (GGML_TYPE_IQ2_S, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ3_S, GGML_TYPE_IQ3_XXS):
        iq2s_lut, iq2xs_lut, iq3s_lut, iq3xxs_lut = _get_iq_luts(x.device)
        lut = (
            iq2s_lut if tid == GGML_TYPE_IQ2_S else
            iq2xs_lut if tid == GGML_TYPE_IQ2_XS else
            iq3s_lut if tid == GGML_TYPE_IQ3_S else
            iq3xxs_lut
        )
        args = (
            w_arg,
            pt_arg,
            eid_arg,
            x,
            out,
            lut,
            int(M),
            int(K),
            int(T),
            int(top_k),
            int(expert_stride_bytes),
            int(x_slot_stride),
            int(x_tok_stride),
            int(x_is_bf16),
            int(out_is_bf16),
        )
    else:
        args = (
            w_arg,
            pt_arg,
            eid_arg,
            x,
            out,
            int(M),
            int(K),
            int(T),
            int(top_k),
            int(expert_stride_bytes),
            int(x_slot_stride),
            int(x_tok_stride),
            int(x_is_bf16),
            int(out_is_bf16),
        )

    k.launch(grid, block, args)


def gemv_gguf(
    W_bytes: torch.Tensor,
    x: torch.Tensor,
    out: Optional[torch.Tensor],
    ggml_type: Union[int, str, object],
    M: int,
    K: int,
    use_dp4a: bool = False,
) -> torch.Tensor:
    """Fast B=1..8 GGUF block GEMV: y = x @ W^T (CUDAGraph-safe; optional __dp4a Q8_1 fast path)."""
    tid = resolve_ggml_type(ggml_type)
    if use_dp4a and tid in DP4A_SUPPORTED_TYPES and (K % 32 == 0):
        x_q8 = quantize_x_q8_1(x)
        if out is None:
            out_shape = (M,) if x.ndim == 1 else (int(x.shape[0]), M)
            out = torch.empty(out_shape, device=x.device, dtype=x.dtype)
        return gemv_gguf_q8_1(W_bytes, x_q8, out, tid, M, K)

    if not x.is_contiguous():
        x = x.contiguous()
    if x.ndim == 1:
        T = 1
        if out is None:
            out = torch.empty((M,), device=x.device, dtype=x.dtype)
    elif x.ndim == 2:
        T = int(x.shape[0])
        if out is None:
            out = torch.empty((T, M), device=x.device, dtype=x.dtype)
    else:
        raise ValueError(f"Expected 1D or 2D x, got shape {tuple(x.shape)}")

    _launch_ggml_gemv(
        W_base=W_bytes,
        ptr_table=None,
        expert_ids=None,
        x=x,
        out=out,
        tid=tid,
        M=M,
        K=K,
        T=T,
        top_k=1,
        expert_stride_bytes=0,
        x_slot_stride=0,
        x_tok_stride=K,
    )
    return out


def moe_batched_gemv_gguf(
    W_exps_bytes: Optional[torch.Tensor],
    x: torch.Tensor,
    expert_ids: Optional[torch.Tensor],
    out: Optional[torch.Tensor],
    ggml_type: Union[int, str, object],
    N_out: int,
    K: int,
    top_k: int,
    expert_stride_bytes: int = 0,
    ptr_table: Optional[torch.Tensor] = None,
    use_dp4a: bool = False,
) -> torch.Tensor:
    """Fused Top-K MoE Expert GEMV (3D VRAM OR ptr_table, T=1..8, optional __dp4a Q8_1 fast path)."""
    tid = resolve_ggml_type(ggml_type)
    if use_dp4a and tid in DP4A_SUPPORTED_TYPES and (K % 32 == 0):
        x_q8 = quantize_x_q8_1(x)
        if out is None:
            if x.ndim == 1 or (x.ndim == 2 and x.shape[0] == top_k and top_k > 1):
                out_shape = (top_k, N_out)
            else:
                T_tmp = int(x.shape[0])
                out_shape = (top_k, N_out) if T_tmp == 1 else (T_tmp, top_k, N_out)
            out = torch.empty(out_shape, device=x.device, dtype=x.dtype)
        return moe_batched_gemv_gguf_q8_1(
            W_exps_bytes=W_exps_bytes,
            x_q8_1=x_q8,
            expert_ids=expert_ids,
            out=out,
            ggml_type=tid,
            N_out=N_out,
            K=K,
            top_k=top_k,
            expert_stride_bytes=expert_stride_bytes,
            ptr_table=ptr_table,
        )

    if not x.is_contiguous():
        x = x.contiguous()
    if ptr_table is None:
        if W_exps_bytes is None or expert_ids is None:
            raise ValueError("Provide either (W_exps_bytes, expert_ids) or ptr_table")
        if expert_stride_bytes == 0:
            expert_stride_bytes = N_out * row_bytes_for_type(tid, K)

    if x.ndim == 1:
        T = 1
        x_slot_stride = 0
        x_tok_stride = K
    elif x.ndim == 2:
        if x.shape[0] == top_k and top_k > 1 and (out is None or out.ndim == 2):
            T = 1
            x_slot_stride = K
            x_tok_stride = top_k * K
        else:
            T = int(x.shape[0])
            x_slot_stride = 0
            x_tok_stride = K
    elif x.ndim == 3:
        T = int(x.shape[0])
        if x.shape[1] == 1:
            x_slot_stride = 0
            x_tok_stride = K
        elif x.shape[1] == top_k:
            x_slot_stride = K
            x_tok_stride = top_k * K
        else:
            raise ValueError(f"Expected x.shape[1] in (1, {top_k}), got {x.shape[1]}")
    else:
        raise ValueError(f"Unsupported x.ndim={x.ndim}")

    if out is None:
        out_shape = (top_k, N_out) if T == 1 else (T, top_k, N_out)
        out = torch.empty(out_shape, device=x.device, dtype=x.dtype)

    _launch_ggml_gemv(
        W_base=W_exps_bytes,
        ptr_table=ptr_table,
        expert_ids=expert_ids,
        x=x,
        out=out,
        tid=tid,
        M=N_out,
        K=K,
        T=T,
        top_k=top_k,
        expert_stride_bytes=expert_stride_bytes,
        x_slot_stride=x_slot_stride,
        x_tok_stride=x_tok_stride,
    )
    return out


# ============================================================================
# WAVE 4: 1-Cycle Hardware __dp4a Q8_1 + Zero-Bank-Conflict __ldg() Kernels
# ============================================================================
Q8_1_BLOCK_ELEMS = 32
Q8_1_BLOCK_BYTES = 36

DP4A_SUPPORTED_TYPES = (
    GGML_TYPE_IQ2_S,
    GGML_TYPE_IQ3_XXS,
    GGML_TYPE_IQ3_S,
    GGML_TYPE_Q4_K,
    GGML_TYPE_Q5_K,
    GGML_TYPE_Q6_K,
    GGML_TYPE_Q8_0,
)

_DP4A_TYPE_TO_PREFIX: Dict[int, str] = {
    GGML_TYPE_IQ2_S: "dp4a_iq2_s",
    GGML_TYPE_IQ3_XXS: "dp4a_iq3_xxs",
    GGML_TYPE_IQ3_S: "dp4a_iq3_s",
    GGML_TYPE_Q4_K: "dp4a_q4_k",
    GGML_TYPE_Q5_K: "dp4a_q5_k",
    GGML_TYPE_Q6_K: "dp4a_q6_k",
    GGML_TYPE_Q8_0: "dp4a_q8_0",
}

_DP4A_CUDA_SOURCE = r"""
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

__device__ __forceinline__ unsigned short ld_u16_b2(const unsigned char* p) {
    return __ldg((const unsigned short*)p);
}

__device__ __forceinline__ float ld_f16_b2(const unsigned char* p) {
    return f16_to_f32(__ldg((const unsigned short*)p));
}

__device__ __forceinline__ unsigned int ld_u32_b2(const unsigned char* p) {
    const unsigned short* p16 = (const unsigned short*)p;
    return (unsigned int)__ldg(p16) | ((unsigned int)__ldg(p16 + 1) << 16);
}

__device__ __forceinline__ float ld_f16_sm(const unsigned char* p) {
    return f16_to_f32(*(const unsigned short*)p);
}

__device__ __forceinline__ unsigned int ld_u32_sm(const unsigned char* p) {
    const unsigned short* p16 = (const unsigned short*)p;
    return (unsigned int)p16[0] | ((unsigned int)p16[1] << 16);
}

__device__ __forceinline__ void stream_chunk_to_smem(
    const unsigned char* __restrict__ src,
    unsigned char* __restrict__ dst,
    int n_bytes,
    int lane
) {
    unsigned long long addr = (unsigned long long)src;
    if (((addr & 15ull) == 0ull) && ((n_bytes & 15) == 0)) {
        const uint4* s4 = (const uint4*)src;
        uint4* d4 = (uint4*)dst;
        int n4 = n_bytes >> 4;
        for (int i = lane; i < n4; i += 32) {
            d4[i] = __ldg(s4 + i);
        }
    } else if (((addr & 3ull) == 0ull) && ((n_bytes & 3) == 0)) {
        const unsigned int* s1 = (const unsigned int*)src;
        unsigned int* d1 = (unsigned int*)dst;
        int n1 = n_bytes >> 2;
        for (int i = lane; i < n1; i += 32) {
            d1[i] = __ldg(s1 + i);
        }
    } else {
        const unsigned short* s2 = (const unsigned short*)src;
        unsigned short* d2 = (unsigned short*)dst;
        int n2 = n_bytes >> 1;
        for (int i = lane; i < n2; i += 32) {
            d2[i] = __ldg(s2 + i);
        }
    }
    __syncwarp();
}

__device__ __forceinline__ void st_out_dp4a(void* out_ptr, long long idx, float val, int out_is_bf16) {
    if (out_is_bf16) {
        ((unsigned short*)out_ptr)[idx] = f32_to_bf16(val);
    } else {
        ((float*)out_ptr)[idx] = val;
    }
}

__device__ __forceinline__ const unsigned char* resolve_expert_ptr_dp4a(
    const unsigned char* W_base,
    const long long* ptr_table,
    const int* expert_ids,
    long long expert_stride_bytes,
    int slot
) {
    if (ptr_table != 0) {
        return (const unsigned char*)ptr_table[slot];
    }
    if (expert_ids != 0) {
        return W_base + (long long)expert_ids[slot] * expert_stride_bytes;
    }
    return W_base;
}

// Branchless, zero-carry SWAR negation of 4 positive int8 lanes (0..127) using 4 sign bits s4
__device__ __forceinline__ int apply_signs_i8x4(unsigned int g, unsigned int s4) {
    unsigned int u = ((s4 & 0xFu) * 0x00204081u) & 0x01010101u;
    unsigned int mask = (0x80808080u - u) ^ 0x80808080u;
    unsigned int neg_g = (0x80808080u - g) ^ 0x80808080u;
    return (int)((g & ~mask) | (neg_g & mask));
}

__device__ __forceinline__ void get_scale_min_k4_dp4a(
    int j,
    const unsigned char* __restrict__ sc,
    unsigned char& d_out,
    unsigned char& m_out
) {
    if (j < 4) {
        d_out = __ldg(sc + j) & 63;
        m_out = __ldg(sc + j + 4) & 63;
    } else {
        d_out = (__ldg(sc + j + 4) & 0xF) | ((__ldg(sc + j - 4) >> 6) << 4);
        m_out = (__ldg(sc + j + 4) >>  4) | ((__ldg(sc + j)     >> 6) << 4);
    }
}

template <int BT>
__device__ __forceinline__ void warp_store_acc(
    float acc[BT == 1 ? 1 : 8],
    void* out_ptr,
    int lane,
    int slot,
    int row,
    int M,
    int top_k,
    int T,
    int out_is_bf16
) {
    if (BT == 1) {
        float v = acc[0];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (lane == 0) {
            st_out_dp4a(out_ptr, (long long)slot * M + row, v, out_is_bf16);
        }
    } else {
        for (int t = 0; t < T; ++t) {
            float v = acc[t];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
            if (lane == 0) {
                long long idx = ((long long)t * top_k + slot) * M + row;
                st_out_dp4a(out_ptr, idx, v, out_is_bf16);
            }
        }
    }
}

// ============================================================================
// 0. quantize_x_q8_1_kernel (< 2 us, 4 warps/CTA = 4 Q8_1 blocks/CTA)
// ============================================================================
extern "C" __global__ void quantize_x_q8_1_kernel(
    const void* __restrict__ x_ptr,
    BlockQ8_1* __restrict__ out_q8,
    int n_blocks_total,
    int x_is_bf16
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int blk_idx = blockIdx.x * 4 + warp_id;
    if (blk_idx >= n_blocks_total) return;

    long long elem_idx = (long long)blk_idx * 32 + lane;
    float val = x_is_bf16
        ? bf16_to_f32(__ldg(((const unsigned short*)x_ptr) + elem_idx))
        : __ldg(((const float*)x_ptr) + elem_idx);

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

    BlockQ8_1* bq = out_q8 + blk_idx;
    ((signed char*)bq->qs)[lane] = (signed char)q;
    if (lane == 0) {
        bq->d_f16 = f32_to_f16(d);
        bq->s_f16 = f32_to_f16(d * (float)sum_q);
    }
}

// ============================================================================
// 1. IQ2_S __dp4a Q8_1 (Coalesced uint4/uint32 row->smem stream + L1 __ldg grid!)
// ============================================================================
template <int BT>
__device__ __forceinline__ void dp4a_iq2_s_impl(
    const unsigned char* __restrict__ W_base,
    const long long* __restrict__ ptr_table,
    const int* __restrict__ expert_ids,
    const BlockQ8_1* __restrict__ x_q8,
    void* __restrict__ out_ptr,
    const uint2* __restrict__ iq2s_grid,
    int M, int K, int T, int top_k,
    long long expert_stride_bytes, long long x_slot_q8_stride, long long x_tok_q8_stride,
    int out_is_bf16
) {
    __shared__ __align__(16) unsigned char sm_rows[4][896];
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int slot = blockIdx.y;
    int row = blockIdx.x * 4 + warp_id;
    if (row >= M) return;

    unsigned char* sm_row = sm_rows[warp_id];
    const unsigned char* W_exp = resolve_expert_ptr_dp4a(W_base, ptr_table, expert_ids, expert_stride_bytes, slot);
    int n_blocks = K >> 8;
    const unsigned char* row_ptr = W_exp + (long long)row * (long long)n_blocks * 82;
    long long x_slot_off = (long long)slot * x_slot_q8_stride;

    int sb = lane >> 3;
    int ib = lane & 7;

    float acc[BT == 1 ? 1 : 8];
    #pragma unroll
    for (int i = 0; i < (BT == 1 ? 1 : 8); ++i) acc[i] = 0.0f;

    for (int b_base = 0; b_base < n_blocks; b_base += 8) {
        int chunk_b = min(8, n_blocks - b_base);
        stream_chunk_to_smem(row_ptr + (long long)b_base * 82, sm_row, chunk_b * 82, lane);

        for (int b_loc = sb; b_loc < chunk_b; b_loc += 4) {
            int b = b_base + b_loc;
            const unsigned char* blk = sm_row + b_loc * 82;
            float d_all = ld_f16_sm(blk);
            unsigned int qs32  = ld_u32_sm(blk + 2 + 4 * ib);
            unsigned int sgn32 = ld_u32_sm(blk + 34 + 4 * ib);
            unsigned int qh_b  = blk[66 + ib];
            unsigned int sc_b  = blk[74 + ib];

            float s0 = d_all * (0.25f * (0.5f + (float)(sc_b & 0xFu)));
            float s1 = d_all * (0.25f * (0.5f + (float)(sc_b >> 4)));

            int w[8];
            #pragma unroll
            for (int l = 0; l < 4; ++l) {
                unsigned int idx = ((qs32 >> (8 * l)) & 0xFFu) | (((qh_b >> (2 * l)) & 3u) << 8);
                uint2 g = __ldg(iq2s_grid + idx);
                unsigned int sb_l = (sgn32 >> (8 * l)) & 0xFFu;
                w[2 * l + 0] = apply_signs_i8x4(g.x, sb_l & 0xFu);
                w[2 * l + 1] = apply_signs_i8x4(g.y, sb_l >> 4);
            }

            if (BT == 1) {
                const BlockQ8_1* bq = x_q8 + x_slot_off + (b << 3) + ib;
                float d8 = f16_to_f32(__ldg(&bq->d_f16));
                int sumi0 = 0, sumi1 = 0;
                sumi0 = dp4a(w[0], __ldg(&bq->qs[0]), sumi0);
                sumi0 = dp4a(w[1], __ldg(&bq->qs[1]), sumi0);
                sumi0 = dp4a(w[2], __ldg(&bq->qs[2]), sumi0);
                sumi0 = dp4a(w[3], __ldg(&bq->qs[3]), sumi0);
                sumi1 = dp4a(w[4], __ldg(&bq->qs[4]), sumi1);
                sumi1 = dp4a(w[5], __ldg(&bq->qs[5]), sumi1);
                sumi1 = dp4a(w[6], __ldg(&bq->qs[6]), sumi1);
                sumi1 = dp4a(w[7], __ldg(&bq->qs[7]), sumi1);
                acc[0] = fmaf(d8, fmaf(s0, (float)sumi0, s1 * (float)sumi1), acc[0]);
            } else {
                for (int t = 0; t < T; ++t) {
                    const BlockQ8_1* bq = x_q8 + (long long)t * x_tok_q8_stride + x_slot_off + (b << 3) + ib;
                    float d8 = f16_to_f32(__ldg(&bq->d_f16));
                    int sumi0 = 0, sumi1 = 0;
                    sumi0 = dp4a(w[0], __ldg(&bq->qs[0]), sumi0);
                    sumi0 = dp4a(w[1], __ldg(&bq->qs[1]), sumi0);
                    sumi0 = dp4a(w[2], __ldg(&bq->qs[2]), sumi0);
                    sumi0 = dp4a(w[3], __ldg(&bq->qs[3]), sumi0);
                    sumi1 = dp4a(w[4], __ldg(&bq->qs[4]), sumi1);
                    sumi1 = dp4a(w[5], __ldg(&bq->qs[5]), sumi1);
                    sumi1 = dp4a(w[6], __ldg(&bq->qs[6]), sumi1);
                    sumi1 = dp4a(w[7], __ldg(&bq->qs[7]), sumi1);
                    acc[t] = fmaf(d8, fmaf(s0, (float)sumi0, s1 * (float)sumi1), acc[t]);
                }
            }
        }
        __syncwarp();
    }
    warp_store_acc<BT>(acc, out_ptr, lane, slot, row, M, top_k, T, out_is_bf16);
}

// ============================================================================
// 2. IQ3_XXS __dp4a Q8_1 (Coalesced uint4/uint32 row->smem stream + L1 __ldg grid!)
// ============================================================================
template <int BT>
__device__ __forceinline__ void dp4a_iq3_xxs_impl(
    const unsigned char* __restrict__ W_base,
    const long long* __restrict__ ptr_table,
    const int* __restrict__ expert_ids,
    const BlockQ8_1* __restrict__ x_q8,
    void* __restrict__ out_ptr,
    const unsigned int* __restrict__ iq3xxs_grid,
    int M, int K, int T, int top_k,
    long long expert_stride_bytes, long long x_slot_q8_stride, long long x_tok_q8_stride,
    int out_is_bf16
) {
    __shared__ __align__(16) unsigned char sm_rows[4][896];
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int slot = blockIdx.y;
    int row = blockIdx.x * 4 + warp_id;
    if (row >= M) return;

    unsigned char* sm_row = sm_rows[warp_id];
    const unsigned char* W_exp = resolve_expert_ptr_dp4a(W_base, ptr_table, expert_ids, expert_stride_bytes, slot);
    int n_blocks = K >> 8;
    const unsigned char* row_ptr = W_exp + (long long)row * (long long)n_blocks * 98;
    long long x_slot_off = (long long)slot * x_slot_q8_stride;

    int sb = lane >> 3;
    int ib = lane & 7;

    float acc[BT == 1 ? 1 : 8];
    #pragma unroll
    for (int i = 0; i < (BT == 1 ? 1 : 8); ++i) acc[i] = 0.0f;

    for (int b_base = 0; b_base < n_blocks; b_base += 8) {
        int chunk_b = min(8, n_blocks - b_base);
        stream_chunk_to_smem(row_ptr + (long long)b_base * 98, sm_row, chunk_b * 98, lane);

        for (int b_loc = sb; b_loc < chunk_b; b_loc += 4) {
            int b = b_base + b_loc;
            const unsigned char* blk = sm_row + b_loc * 98;
            float d_all = ld_f16_sm(blk);
            unsigned int qs0   = ld_u32_sm(blk + 2 + 8 * ib);
            unsigned int qs1   = ld_u32_sm(blk + 6 + 8 * ib);
            unsigned int aux32 = ld_u32_sm(blk + 66 + 4 * ib);

            float scale = d_all * (0.5f * (0.5f + (float)(aux32 >> 28)));

            int w[8];
            #pragma unroll
            for (int l = 0; l < 4; ++l) {
                unsigned int q_word = (l < 2) ? qs0 : qs1;
                int sh = (l & 1) * 16;
                unsigned int g0 = __ldg(iq3xxs_grid + ((q_word >> sh) & 0xFFu));
                unsigned int g1 = __ldg(iq3xxs_grid + ((q_word >> (sh + 8)) & 0xFFu));
                unsigned int s7 = (aux32 >> (7 * l)) & 0x7Fu;
                unsigned int s8 = s7 | ((__popc(s7) & 1u) << 7);
                w[2 * l + 0] = apply_signs_i8x4(g0, s8 & 0xFu);
                w[2 * l + 1] = apply_signs_i8x4(g1, s8 >> 4);
            }

            if (BT == 1) {
                const BlockQ8_1* bq = x_q8 + x_slot_off + (b << 3) + ib;
                float d8 = f16_to_f32(__ldg(&bq->d_f16));
                int sumi = 0;
                #pragma unroll
                for (int j = 0; j < 8; ++j) sumi = dp4a(w[j], __ldg(&bq->qs[j]), sumi);
                acc[0] = fmaf(scale * d8, (float)sumi, acc[0]);
            } else {
                for (int t = 0; t < T; ++t) {
                    const BlockQ8_1* bq = x_q8 + (long long)t * x_tok_q8_stride + x_slot_off + (b << 3) + ib;
                    float d8 = f16_to_f32(__ldg(&bq->d_f16));
                    int sumi = 0;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) sumi = dp4a(w[j], __ldg(&bq->qs[j]), sumi);
                    acc[t] = fmaf(scale * d8, (float)sumi, acc[t]);
                }
            }
        }
        __syncwarp();
    }
    warp_store_acc<BT>(acc, out_ptr, lane, slot, row, M, top_k, T, out_is_bf16);
}

// ============================================================================
// 3. IQ3_S __dp4a Q8_1 (Coalesced uint4/uint32 row->smem stream + L1 __ldg grid!)
// ============================================================================
template <int BT>
__device__ __forceinline__ void dp4a_iq3_s_impl(
    const unsigned char* __restrict__ W_base,
    const long long* __restrict__ ptr_table,
    const int* __restrict__ expert_ids,
    const BlockQ8_1* __restrict__ x_q8,
    void* __restrict__ out_ptr,
    const unsigned int* __restrict__ iq3s_grid,
    int M, int K, int T, int top_k,
    long long expert_stride_bytes, long long x_slot_q8_stride, long long x_tok_q8_stride,
    int out_is_bf16
) {
    __shared__ __align__(16) unsigned char sm_rows[4][896];
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int slot = blockIdx.y;
    int row = blockIdx.x * 4 + warp_id;
    if (row >= M) return;

    unsigned char* sm_row = sm_rows[warp_id];
    const unsigned char* W_exp = resolve_expert_ptr_dp4a(W_base, ptr_table, expert_ids, expert_stride_bytes, slot);
    int n_blocks = K >> 8;
    const unsigned char* row_ptr = W_exp + (long long)row * (long long)n_blocks * 110;
    long long x_slot_off = (long long)slot * x_slot_q8_stride;

    int sb = lane >> 3;
    int ib = lane & 7;
    int sc_idx = ib >> 1;
    int sc_shift = 4 * (ib & 1);

    float acc[BT == 1 ? 1 : 8];
    #pragma unroll
    for (int i = 0; i < (BT == 1 ? 1 : 8); ++i) acc[i] = 0.0f;

    for (int b_base = 0; b_base < n_blocks; b_base += 8) {
        int chunk_b = min(8, n_blocks - b_base);
        stream_chunk_to_smem(row_ptr + (long long)b_base * 110, sm_row, chunk_b * 110, lane);

        for (int b_loc = sb; b_loc < chunk_b; b_loc += 4) {
            int b = b_base + b_loc;
            const unsigned char* blk = sm_row + b_loc * 110;
            float d_all = ld_f16_sm(blk);
            unsigned int qs0   = ld_u32_sm(blk + 2 + 8 * ib);
            unsigned int qs1   = ld_u32_sm(blk + 6 + 8 * ib);
            unsigned int qh_b  = blk[66 + ib];
            unsigned int sgn32 = ld_u32_sm(blk + 74 + 4 * ib);
            unsigned int sc_b  = blk[106 + sc_idx];

            float scale = d_all * (float)(1 + 2 * (int)((sc_b >> sc_shift) & 0xFu));

            int w[8];
            #pragma unroll
            for (int l = 0; l < 4; ++l) {
                unsigned int q_word = (l < 2) ? qs0 : qs1;
                int sh = (l & 1) * 16;
                unsigned int idx0 = ((q_word >> sh) & 0xFFu) | (((qh_b >> (2 * l)) & 1u) << 8);
                unsigned int idx1 = ((q_word >> (sh + 8)) & 0xFFu) | (((qh_b >> (2 * l + 1)) & 1u) << 8);
                unsigned int g0 = __ldg(iq3s_grid + idx0);
                unsigned int g1 = __ldg(iq3s_grid + idx1);
                unsigned int sb_l = (sgn32 >> (8 * l)) & 0xFFu;
                w[2 * l + 0] = apply_signs_i8x4(g0, sb_l & 0xFu);
                w[2 * l + 1] = apply_signs_i8x4(g1, sb_l >> 4);
            }

            if (BT == 1) {
                const BlockQ8_1* bq = x_q8 + x_slot_off + (b << 3) + ib;
                float d8 = f16_to_f32(__ldg(&bq->d_f16));
                int sumi = 0;
                #pragma unroll
                for (int j = 0; j < 8; ++j) sumi = dp4a(w[j], __ldg(&bq->qs[j]), sumi);
                acc[0] = fmaf(scale * d8, (float)sumi, acc[0]);
            } else {
                for (int t = 0; t < T; ++t) {
                    const BlockQ8_1* bq = x_q8 + (long long)t * x_tok_q8_stride + x_slot_off + (b << 3) + ib;
                    float d8 = f16_to_f32(__ldg(&bq->d_f16));
                    int sumi = 0;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) sumi = dp4a(w[j], __ldg(&bq->qs[j]), sumi);
                    acc[t] = fmaf(scale * d8, (float)sumi, acc[t]);
                }
            }
        }
        __syncwarp();
    }
    warp_store_acc<BT>(acc, out_ptr, lane, slot, row, M, top_k, T, out_is_bf16);
}

// ============================================================================
// 4. Q4_K __dp4a Q8_1 (144 B/block, 16 threads/superblock, 64-bit coalesced!)
// ============================================================================
template <int BT>
__device__ __forceinline__ void dp4a_q4_k_impl(
    const unsigned char* __restrict__ W_base,
    const long long* __restrict__ ptr_table,
    const int* __restrict__ expert_ids,
    const BlockQ8_1* __restrict__ x_q8,
    void* __restrict__ out_ptr,
    int M, int K, int T, int top_k,
    long long expert_stride_bytes, long long x_slot_q8_stride, long long x_tok_q8_stride,
    int out_is_bf16
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int slot = blockIdx.y;
    int row = blockIdx.x * 4 + warp_id;
    if (row >= M) return;

    const unsigned char* W_exp = resolve_expert_ptr_dp4a(W_base, ptr_table, expert_ids, expert_stride_bytes, slot);
    int n_blocks = K >> 8;
    const unsigned char* row_ptr = W_exp + (long long)row * (long long)n_blocks * 144;
    long long x_slot_off = (long long)slot * x_slot_q8_stride;

    int sb = lane >> 4;
    int j = (lane >> 2) & 3;
    int sub = lane & 3;

    float acc[BT == 1 ? 1 : 8];
    #pragma unroll
    for (int i = 0; i < (BT == 1 ? 1 : 8); ++i) acc[i] = 0.0f;

    for (int b = sb; b < n_blocks; b += 2) {
        const unsigned char* blk = row_ptr + (long long)b * 144;
        float d = ld_f16_b2(blk);
        float dmin = ld_f16_b2(blk + 2);
        unsigned char sc0, m0, sc1, m1;
        get_scale_min_k4_dp4a(2 * j,     blk + 4, sc0, m0);
        get_scale_min_k4_dp4a(2 * j + 1, blk + 4, sc1, m1);

        int2 v = __ldg((const int2*)(blk + 16 + 32 * j + 8 * sub));
        int w0 = v.x & 0x0F0F0F0F;
        int w1 = v.y & 0x0F0F0F0F;
        int w2 = (v.x >> 4) & 0x0F0F0F0F;
        int w3 = (v.y >> 4) & 0x0F0F0F0F;

        float d_sc0 = d * (float)sc0;
        float d_sc1 = d * (float)sc1;
        float dm_m0 = dmin * (float)m0;
        float dm_m1 = dmin * (float)m1;

        if (BT == 1) {
            const BlockQ8_1* bq0 = x_q8 + x_slot_off + (b << 3) + 2 * j;
            const BlockQ8_1* bq1 = bq0 + 1;
            int dot0 = dp4a(w1, __ldg(&bq0->qs[2 * sub + 1]), dp4a(w0, __ldg(&bq0->qs[2 * sub]), 0));
            int dot1 = dp4a(w3, __ldg(&bq1->qs[2 * sub + 1]), dp4a(w2, __ldg(&bq1->qs[2 * sub]), 0));
            float c = d_sc0 * f16_to_f32(__ldg(&bq0->d_f16)) * (float)dot0
                    + d_sc1 * f16_to_f32(__ldg(&bq1->d_f16)) * (float)dot1;
            if (sub == 0) {
                c -= dm_m0 * f16_to_f32(__ldg(&bq0->s_f16))
                   + dm_m1 * f16_to_f32(__ldg(&bq1->s_f16));
            }
            acc[0] += c;
        } else {
            for (int t = 0; t < T; ++t) {
                const BlockQ8_1* bq0 = x_q8 + (long long)t * x_tok_q8_stride + x_slot_off + (b << 3) + 2 * j;
                const BlockQ8_1* bq1 = bq0 + 1;
                int dot0 = dp4a(w1, __ldg(&bq0->qs[2 * sub + 1]), dp4a(w0, __ldg(&bq0->qs[2 * sub]), 0));
                int dot1 = dp4a(w3, __ldg(&bq1->qs[2 * sub + 1]), dp4a(w2, __ldg(&bq1->qs[2 * sub]), 0));
                float c = d_sc0 * f16_to_f32(__ldg(&bq0->d_f16)) * (float)dot0
                        + d_sc1 * f16_to_f32(__ldg(&bq1->d_f16)) * (float)dot1;
                if (sub == 0) {
                    c -= dm_m0 * f16_to_f32(__ldg(&bq0->s_f16))
                       + dm_m1 * f16_to_f32(__ldg(&bq1->s_f16));
                }
                acc[t] += c;
            }
        }
    }
    warp_store_acc<BT>(acc, out_ptr, lane, slot, row, M, top_k, T, out_is_bf16);
}

// ============================================================================
// 5. Q5_K __dp4a Q8_1 (176 B/block, 16 threads/superblock, 64-bit coalesced!)
// ============================================================================
template <int BT>
__device__ __forceinline__ void dp4a_q5_k_impl(
    const unsigned char* __restrict__ W_base,
    const long long* __restrict__ ptr_table,
    const int* __restrict__ expert_ids,
    const BlockQ8_1* __restrict__ x_q8,
    void* __restrict__ out_ptr,
    int M, int K, int T, int top_k,
    long long expert_stride_bytes, long long x_slot_q8_stride, long long x_tok_q8_stride,
    int out_is_bf16
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int slot = blockIdx.y;
    int row = blockIdx.x * 4 + warp_id;
    if (row >= M) return;

    const unsigned char* W_exp = resolve_expert_ptr_dp4a(W_base, ptr_table, expert_ids, expert_stride_bytes, slot);
    int n_blocks = K >> 8;
    const unsigned char* row_ptr = W_exp + (long long)row * (long long)n_blocks * 176;
    long long x_slot_off = (long long)slot * x_slot_q8_stride;

    int sb = lane >> 4;
    int j = (lane >> 2) & 3;
    int sub = lane & 3;

    float acc[BT == 1 ? 1 : 8];
    #pragma unroll
    for (int i = 0; i < (BT == 1 ? 1 : 8); ++i) acc[i] = 0.0f;

    for (int b = sb; b < n_blocks; b += 2) {
        const unsigned char* blk = row_ptr + (long long)b * 176;
        float d = ld_f16_b2(blk);
        float dmin = ld_f16_b2(blk + 2);
        unsigned char sc0, m0, sc1, m1;
        get_scale_min_k4_dp4a(2 * j,     blk + 4, sc0, m0);
        get_scale_min_k4_dp4a(2 * j + 1, blk + 4, sc1, m1);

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

        if (BT == 1) {
            const BlockQ8_1* bq0 = x_q8 + x_slot_off + (b << 3) + 2 * j;
            const BlockQ8_1* bq1 = bq0 + 1;
            int dot0 = dp4a(w1, __ldg(&bq0->qs[2 * sub + 1]), dp4a(w0, __ldg(&bq0->qs[2 * sub]), 0));
            int dot1 = dp4a(w3, __ldg(&bq1->qs[2 * sub + 1]), dp4a(w2, __ldg(&bq1->qs[2 * sub]), 0));
            float c = d_sc0 * f16_to_f32(__ldg(&bq0->d_f16)) * (float)dot0
                    + d_sc1 * f16_to_f32(__ldg(&bq1->d_f16)) * (float)dot1;
            if (sub == 0) {
                c -= dm_m0 * f16_to_f32(__ldg(&bq0->s_f16))
                   + dm_m1 * f16_to_f32(__ldg(&bq1->s_f16));
            }
            acc[0] += c;
        } else {
            for (int t = 0; t < T; ++t) {
                const BlockQ8_1* bq0 = x_q8 + (long long)t * x_tok_q8_stride + x_slot_off + (b << 3) + 2 * j;
                const BlockQ8_1* bq1 = bq0 + 1;
                int dot0 = dp4a(w1, __ldg(&bq0->qs[2 * sub + 1]), dp4a(w0, __ldg(&bq0->qs[2 * sub]), 0));
                int dot1 = dp4a(w3, __ldg(&bq1->qs[2 * sub + 1]), dp4a(w2, __ldg(&bq1->qs[2 * sub]), 0));
                float c = d_sc0 * f16_to_f32(__ldg(&bq0->d_f16)) * (float)dot0
                        + d_sc1 * f16_to_f32(__ldg(&bq1->d_f16)) * (float)dot1;
                if (sub == 0) {
                    c -= dm_m0 * f16_to_f32(__ldg(&bq0->s_f16))
                       + dm_m1 * f16_to_f32(__ldg(&bq1->s_f16));
                }
                acc[t] += c;
            }
        }
    }
    warp_store_acc<BT>(acc, out_ptr, lane, slot, row, M, top_k, T, out_is_bf16);
}

// ============================================================================
// 6. Q6_K __dp4a Q8_1 (210 B/block, 16 threads/superblock, -32 via 0xE0E0E0E0)
// ============================================================================
template <int BT>
__device__ __forceinline__ void dp4a_q6_k_impl(
    const unsigned char* __restrict__ W_base,
    const long long* __restrict__ ptr_table,
    const int* __restrict__ expert_ids,
    const BlockQ8_1* __restrict__ x_q8,
    void* __restrict__ out_ptr,
    int M, int K, int T, int top_k,
    long long expert_stride_bytes, long long x_slot_q8_stride, long long x_tok_q8_stride,
    int out_is_bf16
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int slot = blockIdx.y;
    int row = blockIdx.x * 4 + warp_id;
    if (row >= M) return;

    const unsigned char* W_exp = resolve_expert_ptr_dp4a(W_base, ptr_table, expert_ids, expert_stride_bytes, slot);
    int n_blocks = K >> 8;
    const unsigned char* row_ptr = W_exp + (long long)row * (long long)n_blocks * 210;
    long long x_slot_off = (long long)slot * x_slot_q8_stride;

    int sb = lane >> 4;
    int lane16 = lane & 15;
    int h = lane16 >> 3;
    int q = (lane16 >> 2) & 1;
    int sub = lane16 & 3;
    int sc_base = 8 * h + 2 * q + (sub >> 1);

    float acc[BT == 1 ? 1 : 8];
    #pragma unroll
    for (int i = 0; i < (BT == 1 ? 1 : 8); ++i) acc[i] = 0.0f;

    for (int b = sb; b < n_blocks; b += 2) {
        const unsigned char* blk = row_ptr + (long long)b * 210;
        float d = ld_f16_b2(blk + 208);

        int ql0 = (int)ld_u32_b2(blk + 64 * h + 32 * q + 8 * sub);
        int ql1 = (int)ld_u32_b2(blk + 64 * h + 32 * q + 8 * sub + 4);
        int qh0 = (int)ld_u32_b2(blk + 128 + 32 * h + 8 * sub) >> (2 * q);
        int qh1 = (int)ld_u32_b2(blk + 128 + 32 * h + 8 * sub + 4) >> (2 * q);

        int w0 = (ql0 & 0x0F0F0F0F) | ((qh0 << 4) & 0x30303030);
        int w1 = (ql1 & 0x0F0F0F0F) | ((qh1 << 4) & 0x30303030);
        int w2 = ((ql0 >> 4) & 0x0F0F0F0F) | (qh0 & 0x30303030);
        int w3 = ((ql1 >> 4) & 0x0F0F0F0F) | (qh1 & 0x30303030);

        float d_sc0 = d * (float)(int)(signed char)__ldg(blk + 192 + sc_base);
        float d_sc1 = d * (float)(int)(signed char)__ldg(blk + 192 + sc_base + 4);

        if (BT == 1) {
            const BlockQ8_1* bq0 = x_q8 + x_slot_off + (b << 3) + 4 * h + q;
            const BlockQ8_1* bq1 = bq0 + 2;
            int u0 = __ldg(&bq0->qs[2 * sub]);
            int u1 = __ldg(&bq0->qs[2 * sub + 1]);
            int u2 = __ldg(&bq1->qs[2 * sub]);
            int u3 = __ldg(&bq1->qs[2 * sub + 1]);
            int dot0 = dp4a(w0, u0, dp4a(w1, u1, dp4a((int)0xE0E0E0E0u, u0, dp4a((int)0xE0E0E0E0u, u1, 0))));
            int dot1 = dp4a(w2, u2, dp4a(w3, u3, dp4a((int)0xE0E0E0E0u, u2, dp4a((int)0xE0E0E0E0u, u3, 0))));
            acc[0] += d_sc0 * f16_to_f32(__ldg(&bq0->d_f16)) * (float)dot0
                    + d_sc1 * f16_to_f32(__ldg(&bq1->d_f16)) * (float)dot1;
        } else {
            for (int t = 0; t < T; ++t) {
                const BlockQ8_1* bq0 = x_q8 + (long long)t * x_tok_q8_stride + x_slot_off + (b << 3) + 4 * h + q;
                const BlockQ8_1* bq1 = bq0 + 2;
                int u0 = __ldg(&bq0->qs[2 * sub]);
                int u1 = __ldg(&bq0->qs[2 * sub + 1]);
                int u2 = __ldg(&bq1->qs[2 * sub]);
                int u3 = __ldg(&bq1->qs[2 * sub + 1]);
                int dot0 = dp4a(w0, u0, dp4a(w1, u1, dp4a((int)0xE0E0E0E0u, u0, dp4a((int)0xE0E0E0E0u, u1, 0))));
                int dot1 = dp4a(w2, u2, dp4a(w3, u3, dp4a((int)0xE0E0E0E0u, u2, dp4a((int)0xE0E0E0E0u, u3, 0))));
                acc[t] += d_sc0 * f16_to_f32(__ldg(&bq0->d_f16)) * (float)dot0
                        + d_sc1 * f16_to_f32(__ldg(&bq1->d_f16)) * (float)dot1;
            }
        }
    }
    warp_store_acc<BT>(acc, out_ptr, lane, slot, row, M, top_k, T, out_is_bf16);
}

// ============================================================================
// 7. Q8_0 __dp4a Q8_1 (34 B/block, 4 threads/block = 8 blocks/warp)
// ============================================================================
template <int BT>
__device__ __forceinline__ void dp4a_q8_0_impl(
    const unsigned char* __restrict__ W_base,
    const long long* __restrict__ ptr_table,
    const int* __restrict__ expert_ids,
    const BlockQ8_1* __restrict__ x_q8,
    void* __restrict__ out_ptr,
    int M, int K, int T, int top_k,
    long long expert_stride_bytes, long long x_slot_q8_stride, long long x_tok_q8_stride,
    int out_is_bf16
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int slot = blockIdx.y;
    int row = blockIdx.x * 4 + warp_id;
    if (row >= M) return;

    const unsigned char* W_exp = resolve_expert_ptr_dp4a(W_base, ptr_table, expert_ids, expert_stride_bytes, slot);
    int n_blocks = K >> 5;
    const unsigned char* row_ptr = W_exp + (long long)row * (long long)n_blocks * 34;
    long long x_slot_off = (long long)slot * x_slot_q8_stride;

    int blk_in_w = lane >> 2;
    int sub = lane & 3;

    float acc[BT == 1 ? 1 : 8];
    #pragma unroll
    for (int i = 0; i < (BT == 1 ? 1 : 8); ++i) acc[i] = 0.0f;

    for (int b = blk_in_w; b < n_blocks; b += 8) {
        const unsigned char* blk = row_ptr + (long long)b * 34;
        float d = ld_f16_b2(blk);
        int w0 = (int)ld_u32_b2(blk + 2 + 8 * sub);
        int w1 = (int)ld_u32_b2(blk + 6 + 8 * sub);

        if (BT == 1) {
            const BlockQ8_1* bq = x_q8 + x_slot_off + b;
            int dot = dp4a(w1, __ldg(&bq->qs[2 * sub + 1]), dp4a(w0, __ldg(&bq->qs[2 * sub]), 0));
            acc[0] = fmaf(d * f16_to_f32(__ldg(&bq->d_f16)), (float)dot, acc[0]);
        } else {
            for (int t = 0; t < T; ++t) {
                const BlockQ8_1* bq = x_q8 + (long long)t * x_tok_q8_stride + x_slot_off + b;
                int dot = dp4a(w1, __ldg(&bq->qs[2 * sub + 1]), dp4a(w0, __ldg(&bq->qs[2 * sub]), 0));
                acc[t] = fmaf(d * f16_to_f32(__ldg(&bq->d_f16)), (float)dot, acc[t]);
            }
        }
    }
    warp_store_acc<BT>(acc, out_ptr, lane, slot, row, M, top_k, T, out_is_bf16);
}

// ============================================================================
// 8. BONUS: W4_G32 Symmetric INT4 Group-32 __dp4a (128-bit uint4 coalesced!)
//    Layout: W_q4_bytes (M, K/2) uint8 (16 B/group: lo=0..15, hi=16..31, u=q+8)
//            W_scales_f16 (M, K/32) uint16 (FP16 scale)
// ============================================================================
template <int BT>
__device__ __forceinline__ void dp4a_w4_g32_impl(
    const unsigned char* __restrict__ W_q4,
    const unsigned short* __restrict__ W_sc,
    const BlockQ8_1* __restrict__ x_q8,
    void* __restrict__ out_ptr,
    int M, int K, int T, int out_is_bf16
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp_id;
    if (row >= M) return;

    int n_groups = K >> 5;
    const uint4* row_q4 = (const uint4*)(W_q4 + (long long)row * (long long)n_groups * 16);
    const unsigned short* row_sc = W_sc + (long long)row * n_groups;

    float acc[BT == 1 ? 1 : 8];
    #pragma unroll
    for (int i = 0; i < (BT == 1 ? 1 : 8); ++i) acc[i] = 0.0f;

    for (int g = lane; g < n_groups; g += 32) {
        uint4 v = __ldg(row_q4 + g);
        float sw = f16_to_f32(__ldg(row_sc + g));

        int l0 = (int)(v.x & 0x0F0F0F0Fu);
        int l1 = (int)(v.y & 0x0F0F0F0Fu);
        int l2 = (int)(v.z & 0x0F0F0F0Fu);
        int l3 = (int)(v.w & 0x0F0F0F0Fu);
        int h0 = (int)((v.x >> 4) & 0x0F0F0F0Fu);
        int h1 = (int)((v.y >> 4) & 0x0F0F0F0Fu);
        int h2 = (int)((v.z >> 4) & 0x0F0F0F0Fu);
        int h3 = (int)((v.w >> 4) & 0x0F0F0F0Fu);

        if (BT == 1) {
            const BlockQ8_1* bq = x_q8 + g;
            int dot = 0;
            dot = dp4a(l0, __ldg(&bq->qs[0]), dot);
            dot = dp4a(l1, __ldg(&bq->qs[1]), dot);
            dot = dp4a(l2, __ldg(&bq->qs[2]), dot);
            dot = dp4a(l3, __ldg(&bq->qs[3]), dot);
            dot = dp4a(h0, __ldg(&bq->qs[4]), dot);
            dot = dp4a(h1, __ldg(&bq->qs[5]), dot);
            dot = dp4a(h2, __ldg(&bq->qs[6]), dot);
            dot = dp4a(h3, __ldg(&bq->qs[7]), dot);
            acc[0] += sw * (f16_to_f32(__ldg(&bq->d_f16)) * (float)dot - 8.0f * f16_to_f32(__ldg(&bq->s_f16)));
        } else {
            for (int t = 0; t < T; ++t) {
                const BlockQ8_1* bq = x_q8 + (long long)t * n_groups + g;
                int dot = 0;
                dot = dp4a(l0, __ldg(&bq->qs[0]), dot);
                dot = dp4a(l1, __ldg(&bq->qs[1]), dot);
                dot = dp4a(l2, __ldg(&bq->qs[2]), dot);
                dot = dp4a(l3, __ldg(&bq->qs[3]), dot);
                dot = dp4a(h0, __ldg(&bq->qs[4]), dot);
                dot = dp4a(h1, __ldg(&bq->qs[5]), dot);
                dot = dp4a(h2, __ldg(&bq->qs[6]), dot);
                dot = dp4a(h3, __ldg(&bq->qs[7]), dot);
                acc[t] += sw * (f16_to_f32(__ldg(&bq->d_f16)) * (float)dot - 8.0f * f16_to_f32(__ldg(&bq->s_f16)));
            }
        }
    }
    warp_store_acc<BT>(acc, out_ptr, lane, 0, row, M, 1, T, out_is_bf16);
}

#define DEF_DP4A_LUT_KERNELS(NAME, IMPL, LUT_T) \
extern "C" __global__ void dp4a_##NAME##_t1_kernel( \
    const unsigned char* __restrict__ W_base, const long long* __restrict__ ptr_table, \
    const int* __restrict__ expert_ids, const BlockQ8_1* __restrict__ x_q8, void* __restrict__ out_ptr, \
    const LUT_T* __restrict__ lut, int M, int K, int T, int top_k, \
    long long expert_stride_bytes, long long x_slot_q8_stride, long long x_tok_q8_stride, int out_is_bf16, \
    const int* __restrict__ d_k_active \
) { if (d_k_active != nullptr && (int)blockIdx.y >= __ldg(d_k_active)) return; \
    IMPL<1>(W_base, ptr_table, expert_ids, x_q8, out_ptr, lut, M, K, 1, top_k, expert_stride_bytes, x_slot_q8_stride, x_tok_q8_stride, out_is_bf16); } \
extern "C" __global__ void dp4a_##NAME##_tm_kernel( \
    const unsigned char* __restrict__ W_base, const long long* __restrict__ ptr_table, \
    const int* __restrict__ expert_ids, const BlockQ8_1* __restrict__ x_q8, void* __restrict__ out_ptr, \
    const LUT_T* __restrict__ lut, int M, int K, int T, int top_k, \
    long long expert_stride_bytes, long long x_slot_q8_stride, long long x_tok_q8_stride, int out_is_bf16, \
    const int* __restrict__ d_k_active \
) { if (d_k_active != nullptr && (int)blockIdx.y >= __ldg(d_k_active)) return; \
    IMPL<0>(W_base, ptr_table, expert_ids, x_q8, out_ptr, lut, M, K, T, top_k, expert_stride_bytes, x_slot_q8_stride, x_tok_q8_stride, out_is_bf16); }

#define DEF_DP4A_STD_KERNELS(NAME, IMPL) \
extern "C" __global__ void dp4a_##NAME##_t1_kernel( \
    const unsigned char* __restrict__ W_base, const long long* __restrict__ ptr_table, \
    const int* __restrict__ expert_ids, const BlockQ8_1* __restrict__ x_q8, void* __restrict__ out_ptr, \
    int M, int K, int T, int top_k, \
    long long expert_stride_bytes, long long x_slot_q8_stride, long long x_tok_q8_stride, int out_is_bf16, \
    const int* __restrict__ d_k_active \
) { if (d_k_active != nullptr && (int)blockIdx.y >= __ldg(d_k_active)) return; \
    IMPL<1>(W_base, ptr_table, expert_ids, x_q8, out_ptr, M, K, 1, top_k, expert_stride_bytes, x_slot_q8_stride, x_tok_q8_stride, out_is_bf16); } \
extern "C" __global__ void dp4a_##NAME##_tm_kernel( \
    const unsigned char* __restrict__ W_base, const long long* __restrict__ ptr_table, \
    const int* __restrict__ expert_ids, const BlockQ8_1* __restrict__ x_q8, void* __restrict__ out_ptr, \
    int M, int K, int T, int top_k, \
    long long expert_stride_bytes, long long x_slot_q8_stride, long long x_tok_q8_stride, int out_is_bf16, \
    const int* __restrict__ d_k_active \
) { if (d_k_active != nullptr && (int)blockIdx.y >= __ldg(d_k_active)) return; \
    IMPL<0>(W_base, ptr_table, expert_ids, x_q8, out_ptr, M, K, T, top_k, expert_stride_bytes, x_slot_q8_stride, x_tok_q8_stride, out_is_bf16); }

DEF_DP4A_LUT_KERNELS(iq2_s,   dp4a_iq2_s_impl,   uint2)
DEF_DP4A_LUT_KERNELS(iq3_xxs, dp4a_iq3_xxs_impl, unsigned int)
DEF_DP4A_LUT_KERNELS(iq3_s,   dp4a_iq3_s_impl,   unsigned int)
DEF_DP4A_STD_KERNELS(q4_k,    dp4a_q4_k_impl)
DEF_DP4A_STD_KERNELS(q5_k,    dp4a_q5_k_impl)
DEF_DP4A_STD_KERNELS(q6_k,    dp4a_q6_k_impl)
DEF_DP4A_STD_KERNELS(q8_0,    dp4a_q8_0_impl)

extern "C" __global__ void dp4a_w4_g32_t1_kernel(
    const unsigned char* __restrict__ W_q4, const unsigned short* __restrict__ W_sc,
    const BlockQ8_1* __restrict__ x_q8, void* __restrict__ out_ptr,
    int M, int K, int T, int out_is_bf16
) { dp4a_w4_g32_impl<1>(W_q4, W_sc, x_q8, out_ptr, M, K, 1, out_is_bf16); }

extern "C" __global__ void dp4a_w4_g32_tm_kernel(
    const unsigned char* __restrict__ W_q4, const unsigned short* __restrict__ W_sc,
    const BlockQ8_1* __restrict__ x_q8, void* __restrict__ out_ptr,
    int M, int K, int T, int out_is_bf16
) { dp4a_w4_g32_impl<0>(W_q4, W_sc, x_q8, out_ptr, M, K, T, out_is_bf16); }
"""

_DP4A_MOD: Optional[CudaModule] = None


def _get_dp4a_module() -> CudaModule:
    global _DP4A_MOD
    if _DP4A_MOD is None:
        os.makedirs(PTX_CACHE_DIR_QWEN4, exist_ok=True)
        _DP4A_MOD = compile_and_load(
            _DP4A_CUDA_SOURCE,
            name="qwen4_ggml_dp4a_kernels_v2",
            cache_dir=PTX_CACHE_DIR_QWEN4,
        )
    return _DP4A_MOD


def quantize_x_q8_1(
    x_bf16_or_f32: torch.Tensor,
    out_q8_1: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Quantize [..., K] BF16/FP32 activations into Q8_1 blocks (36 B per 32 elems, < 2 us, CUDAGraph-safe)."""
    if not x_bf16_or_f32.is_contiguous():
        x_bf16_or_f32 = x_bf16_or_f32.contiguous()
    if x_bf16_or_f32.dtype not in (torch.float32, torch.bfloat16):
        raise TypeError(f"x must be float32 or bfloat16, got {x_bf16_or_f32.dtype}")
    K = int(x_bf16_or_f32.shape[-1])
    if K % Q8_1_BLOCK_ELEMS != 0:
        raise ValueError(f"K={K} must be divisible by 32 for Q8_1 quantization")

    row_q8_bytes = (K // Q8_1_BLOCK_ELEMS) * Q8_1_BLOCK_BYTES
    out_shape = (*x_bf16_or_f32.shape[:-1], row_q8_bytes)
    if out_q8_1 is None:
        out_q8_1 = torch.empty(out_shape, device=x_bf16_or_f32.device, dtype=torch.uint8)

    n_blocks_total = x_bf16_or_f32.numel() // Q8_1_BLOCK_ELEMS
    x_is_bf16 = 1 if x_bf16_or_f32.dtype == torch.bfloat16 else 0
    mod = _get_dp4a_module()
    k = mod.get_kernel("quantize_x_q8_1_kernel")
    grid = ((n_blocks_total + 3) // 4,)
    block = (128,)
    k.launch(grid, block, (x_bf16_or_f32, out_q8_1, int(n_blocks_total), int(x_is_bf16)))
    return out_q8_1


def _launch_dp4a_gemv(
    W_base: Optional[torch.Tensor],
    ptr_table: Optional[torch.Tensor],
    expert_ids: Optional[torch.Tensor],
    x_q8_1: torch.Tensor,
    out: torch.Tensor,
    tid: int,
    M: int,
    K: int,
    T: int,
    top_k: int,
    expert_stride_bytes: int,
    x_slot_q8_stride: int,
    x_tok_q8_stride: int,
    d_k_active: Optional[torch.Tensor] = None,
) -> None:
    if tid not in DP4A_SUPPORTED_TYPES:
        raise ValueError(f"ggml_type={tid} is not supported by __dp4a Q8_1 path")
    if T < 1 or T > 8:
        raise ValueError(f"Supported batch_tokens T is 1..8, got {T}")
    if out.dtype not in (torch.float32, torch.bfloat16):
        raise TypeError(f"out must be float32 or bfloat16, got {out.dtype}")

    out_is_bf16 = 1 if out.dtype == torch.bfloat16 else 0
    w_arg = W_base if W_base is not None else ctypes.c_uint64(0)
    pt_arg = ptr_table if ptr_table is not None else ctypes.c_uint64(0)
    eid_arg = expert_ids if expert_ids is not None else ctypes.c_uint64(0)
    dk_arg = d_k_active if d_k_active is not None else ctypes.c_uint64(0)

    mod = _get_dp4a_module()
    suffix = "_t1_kernel" if T == 1 else "_tm_kernel"
    k = mod.get_kernel(_DP4A_TYPE_TO_PREFIX[tid] + suffix)
    grid = ((M + 3) // 4, top_k)
    block = (128,)

    if tid in (GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S):
        iq2s_lut, iq3xxs_lut, iq3s_lut = _get_iq_dp4a_luts(x_q8_1.device)
        lut = iq2s_lut if tid == GGML_TYPE_IQ2_S else (iq3xxs_lut if tid == GGML_TYPE_IQ3_XXS else iq3s_lut)
        args = (
            w_arg, pt_arg, eid_arg, x_q8_1, out, lut,
            int(M), int(K), int(T), int(top_k),
            int(expert_stride_bytes), int(x_slot_q8_stride), int(x_tok_q8_stride), int(out_is_bf16),
            dk_arg,
        )
    else:
        args = (
            w_arg, pt_arg, eid_arg, x_q8_1, out,
            int(M), int(K), int(T), int(top_k),
            int(expert_stride_bytes), int(x_slot_q8_stride), int(x_tok_q8_stride), int(out_is_bf16),
            dk_arg,
        )
    k.launch(grid, block, args)


def gemv_gguf_q8_1(
    W_bytes: torch.Tensor,
    x_q8_1: torch.Tensor,
    out: Optional[torch.Tensor],
    ggml_type: Union[int, str, object],
    M: int,
    K: int,
) -> torch.Tensor:
    """1-cycle __dp4a GGUF GEMV accepting pre-quantized Q8_1 activations (CUDAGraph-safe)."""
    tid = resolve_ggml_type(ggml_type)
    if not x_q8_1.is_contiguous():
        x_q8_1 = x_q8_1.contiguous()
    if x_q8_1.ndim == 1:
        T = 1
        if out is None:
            out = torch.empty((M,), device=x_q8_1.device, dtype=torch.float32)
    elif x_q8_1.ndim == 2:
        T = int(x_q8_1.shape[0])
        if out is None:
            out = torch.empty((T, M), device=x_q8_1.device, dtype=torch.float32)
    else:
        raise ValueError(f"Expected 1D or 2D x_q8_1, got shape {tuple(x_q8_1.shape)}")

    n_q8 = K // Q8_1_BLOCK_ELEMS
    _launch_dp4a_gemv(
        W_base=W_bytes,
        ptr_table=None,
        expert_ids=None,
        x_q8_1=x_q8_1,
        out=out,
        tid=tid,
        M=M,
        K=K,
        T=T,
        top_k=1,
        expert_stride_bytes=0,
        x_slot_q8_stride=0,
        x_tok_q8_stride=n_q8,
    )
    return out


def moe_batched_gemv_gguf_q8_1(
    W_exps_bytes: Optional[torch.Tensor],
    x_q8_1: torch.Tensor,
    expert_ids: Optional[torch.Tensor],
    out: Optional[torch.Tensor],
    ggml_type: Union[int, str, object],
    N_out: int,
    K: int,
    top_k: int,
    expert_stride_bytes: int = 0,
    ptr_table: Optional[torch.Tensor] = None,
    d_k_active: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """1-cycle __dp4a Top-K MoE Expert GEMV accepting pre-quantized Q8_1 activations (VRAM or ptr_table)."""
    tid = resolve_ggml_type(ggml_type)
    if not x_q8_1.is_contiguous():
        x_q8_1 = x_q8_1.contiguous()
    if ptr_table is None:
        if W_exps_bytes is None or expert_ids is None:
            raise ValueError("Provide either (W_exps_bytes, expert_ids) or ptr_table")
        if expert_stride_bytes == 0:
            expert_stride_bytes = N_out * row_bytes_for_type(tid, K)

    n_q8 = K // Q8_1_BLOCK_ELEMS
    if x_q8_1.ndim == 1:
        T = 1
        x_slot_q8_stride = 0
        x_tok_q8_stride = n_q8
    elif x_q8_1.ndim == 2:
        if x_q8_1.shape[0] == top_k and top_k > 1 and (out is None or out.ndim == 2):
            T = 1
            x_slot_q8_stride = n_q8
            x_tok_q8_stride = top_k * n_q8
        else:
            T = int(x_q8_1.shape[0])
            x_slot_q8_stride = 0
            x_tok_q8_stride = n_q8
    elif x_q8_1.ndim == 3:
        T = int(x_q8_1.shape[0])
        if x_q8_1.shape[1] == 1:
            x_slot_q8_stride = 0
            x_tok_q8_stride = n_q8
        elif x_q8_1.shape[1] == top_k:
            x_slot_q8_stride = n_q8
            x_tok_q8_stride = top_k * n_q8
        else:
            raise ValueError(f"Expected x_q8_1.shape[1] in (1, {top_k}), got {x_q8_1.shape[1]}")
    else:
        raise ValueError(f"Unsupported x_q8_1.ndim={x_q8_1.ndim}")

    if out is None:
        out_shape = (top_k, N_out) if T == 1 else (T, top_k, N_out)
        out = torch.empty(out_shape, device=x_q8_1.device, dtype=torch.float32)

    _launch_dp4a_gemv(
        W_base=W_exps_bytes,
        ptr_table=ptr_table,
        expert_ids=expert_ids,
        x_q8_1=x_q8_1,
        out=out,
        tid=tid,
        M=N_out,
        K=K,
        T=T,
        top_k=top_k,
        expert_stride_bytes=expert_stride_bytes,
        x_slot_q8_stride=x_slot_q8_stride,
        x_tok_q8_stride=x_tok_q8_stride,
        d_k_active=d_k_active,
    )
    return out


def quantize_w4_g32(W_f32_or_bf16: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Quantize (M, K) FP32/BF16 weight matrix to Group-32 symmetric INT4 (2 weights/byte + FP16 scales)."""
    if W_f32_or_bf16.ndim != 2:
        raise ValueError(f"Expected 2D weight matrix, got {tuple(W_f32_or_bf16.shape)}")
    M, K = int(W_f32_or_bf16.shape[0]), int(W_f32_or_bf16.shape[1])
    if K % 32 != 0:
        raise ValueError(f"K={K} must be divisible by 32")

    w = W_f32_or_bf16.detach().float().view(M, K // 32, 32)
    amax = w.abs().amax(dim=-1)  # (M, K // 32)
    scales = (amax / 7.0).clamp(min=0.0).to(torch.float16)
    scales_f32 = scales.float().unsqueeze(-1)
    inv_s = torch.where(scales_f32 > 0, 1.0 / scales_f32, torch.zeros_like(scales_f32))
    q = torch.round(w * inv_s).clamp(-7, 7).to(torch.int16) + 8  # unsigned 1..15 in [0..15]
    q_lo = q[:, :, 0:16].to(torch.uint8)
    q_hi = q[:, :, 16:32].to(torch.uint8)
    packed = (q_lo | (q_hi << 4)).reshape(M, K // 2).contiguous()
    return packed, scales.contiguous()


def gemv_w4_g32_dp4a(
    W_q4_bytes: torch.Tensor,
    W_scales_f16: torch.Tensor,
    x_q8_1: torch.Tensor,
    out: Optional[torch.Tensor],
    M: int,
    K: int,
) -> torch.Tensor:
    """1-cycle __dp4a Group-32 INT4 GEMV (128-bit coalesced uint4 loads, T=1..8, CUDAGraph-safe)."""
    if not x_q8_1.is_contiguous():
        x_q8_1 = x_q8_1.contiguous()
    if x_q8_1.ndim == 1:
        T = 1
        if out is None:
            out = torch.empty((M,), device=x_q8_1.device, dtype=torch.float32)
    elif x_q8_1.ndim == 2:
        T = int(x_q8_1.shape[0])
        if out is None:
            out = torch.empty((T, M), device=x_q8_1.device, dtype=torch.float32)
    else:
        raise ValueError(f"Expected 1D or 2D x_q8_1, got shape {tuple(x_q8_1.shape)}")
    if T < 1 or T > 8:
        raise ValueError(f"Supported batch_tokens T is 1..8, got {T}")
    if out.dtype not in (torch.float32, torch.bfloat16):
        raise TypeError(f"out must be float32 or bfloat16, got {out.dtype}")

    out_is_bf16 = 1 if out.dtype == torch.bfloat16 else 0
    mod = _get_dp4a_module()
    k = mod.get_kernel("dp4a_w4_g32_t1_kernel" if T == 1 else "dp4a_w4_g32_tm_kernel")
    grid = ((M + 3) // 4,)
    block = (128,)
    k.launch(grid, block, (W_q4_bytes, W_scales_f16, x_q8_1, out, int(M), int(K), int(T), int(out_is_bf16)))
    return out


__all__ = [
    "GGML_TYPE_F32",
    "GGML_TYPE_F16",
    "GGML_TYPE_BF16",
    "GGML_TYPE_Q8_0",
    "GGML_TYPE_Q2_K",
    "GGML_TYPE_Q3_K",
    "GGML_TYPE_Q4_K",
    "GGML_TYPE_Q5_K",
    "GGML_TYPE_Q6_K",
    "GGML_TYPE_IQ2_XS",
    "GGML_TYPE_IQ3_XXS",
    "GGML_TYPE_IQ2_S",
    "GGML_TYPE_IQ3_S",
    "GGML_TYPE_IQ4_NL",
    "GGML_TYPE_IQ4_XS",
    "GGML_BLOCK_INFO",
    "SUPPORTED_GGML_TYPES",
    "DP4A_SUPPORTED_TYPES",
    "Q8_1_BLOCK_ELEMS",
    "Q8_1_BLOCK_BYTES",
    "resolve_ggml_type",
    "row_bytes_for_type",
    "gemv_gguf",
    "moe_batched_gemv_gguf",
    "quantize_x_q8_1",
    "gemv_gguf_q8_1",
    "moe_batched_gemv_gguf_q8_1",
    "quantize_w4_g32",
    "gemv_w4_g32_dp4a",
]
