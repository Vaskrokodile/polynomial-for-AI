"""Wave 10 Phase 1B: Coalesced Row->SMEM + Fused Gate+Up+SwiGLU+Q8_1 M=1..4 MoE Megakernels.

100% CUDAGraph-safe, ZERO CPU syncs, zero external CUDA headers, PTX cached on E:.

Upgrades over Wave 7:
  1. Wave 9 Coalesced `uint4`/`uint32` Row->SMEM Streaming for ALL 5 primary MoE types
     (`IQ2_S`, `IQ3_XXS`, `IQ3_S`, `Q4_K`, `Q5_K`) in `moe_coalesced_m4_dp4a_gemv`:
     eliminates uncoalesced PCIe byte/short transactions on Pinned-RAM experts!
  2. `moe_coalesced_m4_fused_gate_up_swiglu_q8_1`:
     1-launch fused Gate + Up + SwiGLU + `BlockQ8_1` across `M in {1, 2, 3, 4}` tokens
     for `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `Q4_K`, `Q5_K` with coalesced Row->SMEM streaming
     and parallel 4-warp `BlockQ8_1` epilogue directly into `[M, 8, (N_out/32)*36]`!
"""

from __future__ import annotations

import os
import sys
from typing import Dict, Optional, Tuple, Union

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
    GGML_TYPE_Q4_K,
    GGML_TYPE_Q5_K,
    GGML_TYPE_Q6_K,
    GGML_TYPE_Q8_0,
    PTX_CACHE_DIR_QWEN4,
    Q8_1_BLOCK_BYTES,
    Q8_1_BLOCK_ELEMS,
    _get_iq_dp4a_luts,
    resolve_ggml_type,
)

COALESCED_M4_SUPPORTED_TYPES = (
    GGML_TYPE_IQ2_S,
    GGML_TYPE_IQ3_XXS,
    GGML_TYPE_IQ3_S,
    GGML_TYPE_Q4_K,
    GGML_TYPE_Q5_K,
    GGML_TYPE_Q6_K,
    GGML_TYPE_Q8_0,
)

COALESCED_M4_FUSED_TYPES = (
    GGML_TYPE_IQ2_S,
    GGML_TYPE_IQ3_XXS,
    GGML_TYPE_IQ3_S,
    GGML_TYPE_Q4_K,
    GGML_TYPE_Q5_K,
)

_TYPE_TO_M4_KERNEL: Dict[int, str] = {
    GGML_TYPE_IQ2_S: "moe_coalesced_m4_iq2_s_kernel",
    GGML_TYPE_IQ3_XXS: "moe_coalesced_m4_iq3_xxs_kernel",
    GGML_TYPE_IQ3_S: "moe_coalesced_m4_iq3_s_kernel",
    GGML_TYPE_Q4_K: "moe_coalesced_m4_q4_k_kernel",
    GGML_TYPE_Q5_K: "moe_coalesced_m4_q5_k_kernel",
    GGML_TYPE_Q6_K: "moe_coalesced_m4_q6_k_kernel",
    GGML_TYPE_Q8_0: "moe_coalesced_m4_q8_0_kernel",
}

_TYPE_TO_M4_FUSED_KERNEL: Dict[int, str] = {
    GGML_TYPE_IQ2_S: "moe_coalesced_m4_fused_gate_up_swiglu_q8_1_iq2_s_kernel",
    GGML_TYPE_IQ3_XXS: "moe_coalesced_m4_fused_gate_up_swiglu_q8_1_iq3_xxs_kernel",
    GGML_TYPE_IQ3_S: "moe_coalesced_m4_fused_gate_up_swiglu_q8_1_iq3_s_kernel",
    GGML_TYPE_Q4_K: "moe_coalesced_m4_fused_gate_up_swiglu_q8_1_q4_k_kernel",
    GGML_TYPE_Q5_K: "moe_coalesced_m4_fused_gate_up_swiglu_q8_1_q5_k_kernel",
}

_MOE_COALESCED_M4_CUDA_SOURCE = r"""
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

__device__ __forceinline__ float ld_f16_sm(const unsigned char* p) {
    return f16_to_f32(*(const unsigned short*)p);
}

__device__ __forceinline__ unsigned int ld_u32_sm(const unsigned char* p) {
    const unsigned short* p16 = (const unsigned short*)p;
    return (unsigned int)p16[0] | ((unsigned int)p16[1] << 16);
}

// Coalesced 128-bit uint4 / 32-bit uint32 / 16-bit uint16 Row->SMEM streamer
__device__ __forceinline__ void stream_chunk_to_smem_m4(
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

__device__ __forceinline__ int apply_signs_i8x4(unsigned int g, unsigned int s4) {
    unsigned int u = ((s4 & 0xFu) * 0x00204081u) & 0x01010101u;
    unsigned int mask = (0x80808080u - u) ^ 0x80808080u;
    unsigned int neg_g = (0x80808080u - g) ^ 0x80808080u;
    return (int)((g & ~mask) | (neg_g & mask));
}

__device__ __forceinline__ void get_scale_min_k4_sm(
    int j,
    const unsigned char* sc,
    unsigned char& d_out,
    unsigned char& m_out
) {
    if (j < 4) {
        d_out = sc[j] & 63;
        m_out = sc[j + 4] & 63;
    } else {
        d_out = (sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4);
        m_out = (sc[j + 4] >>  4) | ((sc[j]     >> 6) << 4);
    }
}

__device__ __forceinline__ float moe_silu_m4(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float warp_sum_m4(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ void quantize_smem32_to_q8_1_m4(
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

__device__ __forceinline__ void st_out_m4(void* out_ptr, long long idx, float val, int out_is_bf16) {
    if (out_is_bf16) {
        ((unsigned short*)out_ptr)[idx] = f32_to_bf16(val);
    } else {
        ((float*)out_ptr)[idx] = val;
    }
}

__device__ __forceinline__ void setup_x_ptrs_m4(
    const BlockQ8_1* x_q8,
    int n_q8,
    int x_is_per_slot,
    const int slot_t[4],
    const BlockQ8_1* x_t[4]
) {
    if (x_is_per_slot) {
        x_t[0] = x_q8 + (long long)(0 * 8 + slot_t[0]) * n_q8;
        x_t[1] = x_q8 + (long long)(1 * 8 + slot_t[1]) * n_q8;
        x_t[2] = x_q8 + (long long)(2 * 8 + slot_t[2]) * n_q8;
        x_t[3] = x_q8 + (long long)(3 * 8 + slot_t[3]) * n_q8;
    } else {
        x_t[0] = x_q8 + (long long)0 * n_q8;
        x_t[1] = x_q8 + (long long)1 * n_q8;
        x_t[2] = x_q8 + (long long)2 * n_q8;
        x_t[3] = x_q8 + (long long)3 * n_q8;
    }
}

__device__ __forceinline__ void warp_store_m4(
    const float acc[4],
    int mask,
    const int slot_t[4],
    void* out_ptr,
    int lane,
    int row,
    int N_out,
    int out_is_bf16
) {
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        if ((mask >> t) & 1) {
            float v = warp_sum_m4(acc[t]);
            if (lane == 0) {
                long long idx = ((long long)t * 8 + slot_t[t]) * N_out + row;
                st_out_m4(out_ptr, idx, v, out_is_bf16);
            }
        }
    }
}

// ============================================================================
// 1. moe_coalesce_m4_kernel: grid=(1,), block=(32,), < 0.5 us, ZERO CPU sync!
// ============================================================================
extern "C" __global__ void moe_coalesce_m4_kernel(
    const int* __restrict__ topk_ids,
    int* __restrict__ unique_eids,
    int* __restrict__ tok_mask,
    int* __restrict__ tok_slot_map,
    int* __restrict__ d_n_unique,
    int M
) {
    int tid = threadIdx.x;
    int n_total = M * 8;
    unsigned int valid_mask = (n_total >= 32) ? 0xffffffffu : ((1u << n_total) - 1u);
    int my_eid = (tid < n_total) ? topk_ids[tid] : (-1 - tid);

    unsigned int eq_mask;
    asm("match.any.sync.b32 %0, %1, %2;" : "=r"(eq_mask) : "r"(my_eid), "r"(0xffffffffu));
    eq_mask &= valid_mask;

    int leader = __ffs((int)eq_mask) - 1;
    int is_leader = (tid < n_total) && (tid == leader);
    unsigned int leader_ballot = __ballot_sync(0xffffffffu, is_leader);

    if (is_leader) {
        unsigned int lower_mask = (tid == 0) ? 0u : ((1u << tid) - 1u);
        int u = __popc(leader_ballot & lower_mask);
        unique_eids[u] = my_eid;

        int t_mask = 0;
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            unsigned int byte_t = (eq_mask >> (8 * t)) & 0xFFu;
            if (byte_t != 0u) {
                t_mask |= (1 << t);
                tok_slot_map[u * 4 + t] = __ffs((int)byte_t) - 1;
            } else {
                tok_slot_map[u * 4 + t] = 0;
            }
        }
        tok_mask[u] = t_mask;
    }

    if (tid == 0) {
        d_n_unique[0] = __popc(leader_ballot);
    }
}

// ============================================================================
// 2A. IQ2_S Coalesced M=4 __dp4a GEMV (Wave 10 Coalesced Row->SMEM!)
// ============================================================================
extern "C" __global__ void moe_coalesced_m4_iq2_s_kernel(
    const long long* __restrict__ ptr_table_256,
    const BlockQ8_1* __restrict__ x_q8,
    const int* __restrict__ unique_eids,
    const int* __restrict__ tok_mask,
    const int* __restrict__ tok_slot_map,
    const int* __restrict__ d_n_unique,
    void* __restrict__ out_ptr,
    const uint2* __restrict__ iq2s_grid,
    int N_out, int K, int x_is_per_slot, int out_is_bf16
) {
    int u = blockIdx.y;
    if (u >= __ldg(d_n_unique)) return;

    __shared__ __align__(16) unsigned char sm_rows[4][896];
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp_id;
    if (row >= N_out) return;

    int eid = __ldg(unique_eids + u);
    const unsigned char* W_exp = (const unsigned char*)__ldg(ptr_table_256 + eid);
    int mask = __ldg(tok_mask + u);
    int slot_t[4];
    slot_t[0] = __ldg(tok_slot_map + u * 4 + 0);
    slot_t[1] = __ldg(tok_slot_map + u * 4 + 1);
    slot_t[2] = __ldg(tok_slot_map + u * 4 + 2);
    slot_t[3] = __ldg(tok_slot_map + u * 4 + 3);

    int n_blocks = K >> 8;
    int n_q8 = K >> 5;
    const unsigned char* row_ptr = W_exp + (long long)row * (long long)n_blocks * 82;
    unsigned char* sm_row = sm_rows[warp_id];
    const BlockQ8_1* x_t[4];
    setup_x_ptrs_m4(x_q8, n_q8, x_is_per_slot, slot_t, x_t);

    int sb = lane >> 3;
    int ib = lane & 7;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int b_base = 0; b_base < n_blocks; b_base += 8) {
        int chunk_b = min(8, n_blocks - b_base);
        stream_chunk_to_smem_m4(row_ptr + (long long)b_base * 82, sm_row, chunk_b * 82, lane);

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

            int q8_off = (b << 3) + ib;
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                if ((mask >> t) & 1) {
                    const BlockQ8_1* bq = x_t[t] + q8_off;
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
    warp_store_m4(acc, mask, slot_t, out_ptr, lane, row, N_out, out_is_bf16);
}

// ============================================================================
// 2B. IQ3_XXS Coalesced M=4 __dp4a GEMV (Wave 10 Coalesced Row->SMEM!)
// ============================================================================
extern "C" __global__ void moe_coalesced_m4_iq3_xxs_kernel(
    const long long* __restrict__ ptr_table_256,
    const BlockQ8_1* __restrict__ x_q8,
    const int* __restrict__ unique_eids,
    const int* __restrict__ tok_mask,
    const int* __restrict__ tok_slot_map,
    const int* __restrict__ d_n_unique,
    void* __restrict__ out_ptr,
    const unsigned int* __restrict__ iq3xxs_grid,
    int N_out, int K, int x_is_per_slot, int out_is_bf16
) {
    int u = blockIdx.y;
    if (u >= __ldg(d_n_unique)) return;

    __shared__ __align__(16) unsigned char sm_rows[4][896];
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp_id;
    if (row >= N_out) return;

    int eid = __ldg(unique_eids + u);
    const unsigned char* W_exp = (const unsigned char*)__ldg(ptr_table_256 + eid);
    int mask = __ldg(tok_mask + u);
    int slot_t[4];
    slot_t[0] = __ldg(tok_slot_map + u * 4 + 0);
    slot_t[1] = __ldg(tok_slot_map + u * 4 + 1);
    slot_t[2] = __ldg(tok_slot_map + u * 4 + 2);
    slot_t[3] = __ldg(tok_slot_map + u * 4 + 3);

    int n_blocks = K >> 8;
    int n_q8 = K >> 5;
    const unsigned char* row_ptr = W_exp + (long long)row * (long long)n_blocks * 98;
    unsigned char* sm_row = sm_rows[warp_id];
    const BlockQ8_1* x_t[4];
    setup_x_ptrs_m4(x_q8, n_q8, x_is_per_slot, slot_t, x_t);

    int sb = lane >> 3;
    int ib = lane & 7;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int b_base = 0; b_base < n_blocks; b_base += 8) {
        int chunk_b = min(8, n_blocks - b_base);
        stream_chunk_to_smem_m4(row_ptr + (long long)b_base * 98, sm_row, chunk_b * 98, lane);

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

            int q8_off = (b << 3) + ib;
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                if ((mask >> t) & 1) {
                    const BlockQ8_1* bq = x_t[t] + q8_off;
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
    warp_store_m4(acc, mask, slot_t, out_ptr, lane, row, N_out, out_is_bf16);
}

// ============================================================================
// 2C. IQ3_S Coalesced M=4 __dp4a GEMV (Wave 10 Coalesced Row->SMEM!)
// ============================================================================
extern "C" __global__ void moe_coalesced_m4_iq3_s_kernel(
    const long long* __restrict__ ptr_table_256,
    const BlockQ8_1* __restrict__ x_q8,
    const int* __restrict__ unique_eids,
    const int* __restrict__ tok_mask,
    const int* __restrict__ tok_slot_map,
    const int* __restrict__ d_n_unique,
    void* __restrict__ out_ptr,
    const unsigned int* __restrict__ iq3s_grid,
    int N_out, int K, int x_is_per_slot, int out_is_bf16
) {
    int u = blockIdx.y;
    if (u >= __ldg(d_n_unique)) return;

    __shared__ __align__(16) unsigned char sm_rows[4][896];
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp_id;
    if (row >= N_out) return;

    int eid = __ldg(unique_eids + u);
    const unsigned char* W_exp = (const unsigned char*)__ldg(ptr_table_256 + eid);
    int mask = __ldg(tok_mask + u);
    int slot_t[4];
    slot_t[0] = __ldg(tok_slot_map + u * 4 + 0);
    slot_t[1] = __ldg(tok_slot_map + u * 4 + 1);
    slot_t[2] = __ldg(tok_slot_map + u * 4 + 2);
    slot_t[3] = __ldg(tok_slot_map + u * 4 + 3);

    int n_blocks = K >> 8;
    int n_q8 = K >> 5;
    const unsigned char* row_ptr = W_exp + (long long)row * (long long)n_blocks * 110;
    unsigned char* sm_row = sm_rows[warp_id];
    const BlockQ8_1* x_t[4];
    setup_x_ptrs_m4(x_q8, n_q8, x_is_per_slot, slot_t, x_t);

    int sb = lane >> 3;
    int ib = lane & 7;
    int sc_idx = ib >> 1;
    int sc_shift = 4 * (ib & 1);
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int b_base = 0; b_base < n_blocks; b_base += 8) {
        int chunk_b = min(8, n_blocks - b_base);
        stream_chunk_to_smem_m4(row_ptr + (long long)b_base * 110, sm_row, chunk_b * 110, lane);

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

            int q8_off = (b << 3) + ib;
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                if ((mask >> t) & 1) {
                    const BlockQ8_1* bq = x_t[t] + q8_off;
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
    warp_store_m4(acc, mask, slot_t, out_ptr, lane, row, N_out, out_is_bf16);
}

// ============================================================================
// 2D. Q4_K Coalesced M=4 __dp4a GEMV (Wave 10 Coalesced Row->SMEM!)
// ============================================================================
extern "C" __global__ void moe_coalesced_m4_q4_k_kernel(
    const long long* __restrict__ ptr_table_256,
    const BlockQ8_1* __restrict__ x_q8,
    const int* __restrict__ unique_eids,
    const int* __restrict__ tok_mask,
    const int* __restrict__ tok_slot_map,
    const int* __restrict__ d_n_unique,
    void* __restrict__ out_ptr,
    int N_out, int K, int x_is_per_slot, int out_is_bf16
) {
    int u = blockIdx.y;
    if (u >= __ldg(d_n_unique)) return;

    __shared__ __align__(16) unsigned char sm_rows[4][1152];
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp_id;
    if (row >= N_out) return;

    int eid = __ldg(unique_eids + u);
    const unsigned char* W_exp = (const unsigned char*)__ldg(ptr_table_256 + eid);
    int mask = __ldg(tok_mask + u);
    int slot_t[4];
    slot_t[0] = __ldg(tok_slot_map + u * 4 + 0);
    slot_t[1] = __ldg(tok_slot_map + u * 4 + 1);
    slot_t[2] = __ldg(tok_slot_map + u * 4 + 2);
    slot_t[3] = __ldg(tok_slot_map + u * 4 + 3);

    int n_blocks = K >> 8;
    int n_q8 = K >> 5;
    const unsigned char* row_ptr = W_exp + (long long)row * (long long)n_blocks * 144;
    unsigned char* sm_row = sm_rows[warp_id];
    const BlockQ8_1* x_t[4];
    setup_x_ptrs_m4(x_q8, n_q8, x_is_per_slot, slot_t, x_t);

    int sb = lane >> 4;
    int j = (lane >> 2) & 3;
    int sub = lane & 3;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int b_base = 0; b_base < n_blocks; b_base += 8) {
        int chunk_b = min(8, n_blocks - b_base);
        stream_chunk_to_smem_m4(row_ptr + (long long)b_base * 144, sm_row, chunk_b * 144, lane);

        for (int b_loc = sb; b_loc < chunk_b; b_loc += 2) {
            int b = b_base + b_loc;
            const unsigned char* blk = sm_row + b_loc * 144;
            float d = ld_f16_sm(blk);
            float dmin = ld_f16_sm(blk + 2);
            unsigned char sc0, m0, sc1, m1;
            get_scale_min_k4_sm(2 * j,     blk + 4, sc0, m0);
            get_scale_min_k4_sm(2 * j + 1, blk + 4, sc1, m1);

            int2 v = *(const int2*)(blk + 16 + 32 * j + 8 * sub);
            int w0 = v.x & 0x0F0F0F0F;
            int w1 = v.y & 0x0F0F0F0F;
            int w2 = (v.x >> 4) & 0x0F0F0F0F;
            int w3 = (v.y >> 4) & 0x0F0F0F0F;

            float d_sc0 = d * (float)sc0;
            float d_sc1 = d * (float)sc1;
            float dm_m0 = dmin * (float)m0;
            float dm_m1 = dmin * (float)m1;

            int q8_off = (b << 3) + 2 * j;
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                if ((mask >> t) & 1) {
                    const BlockQ8_1* bq0 = x_t[t] + q8_off;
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
        __syncwarp();
    }
    warp_store_m4(acc, mask, slot_t, out_ptr, lane, row, N_out, out_is_bf16);
}

// ============================================================================
// 2E. Q5_K Coalesced M=4 __dp4a GEMV (Wave 10 Coalesced Row->SMEM!)
// ============================================================================
extern "C" __global__ void moe_coalesced_m4_q5_k_kernel(
    const long long* __restrict__ ptr_table_256,
    const BlockQ8_1* __restrict__ x_q8,
    const int* __restrict__ unique_eids,
    const int* __restrict__ tok_mask,
    const int* __restrict__ tok_slot_map,
    const int* __restrict__ d_n_unique,
    void* __restrict__ out_ptr,
    int N_out, int K, int x_is_per_slot, int out_is_bf16
) {
    int u = blockIdx.y;
    if (u >= __ldg(d_n_unique)) return;

    __shared__ __align__(16) unsigned char sm_rows[4][1408];
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp_id;
    if (row >= N_out) return;

    int eid = __ldg(unique_eids + u);
    const unsigned char* W_exp = (const unsigned char*)__ldg(ptr_table_256 + eid);
    int mask = __ldg(tok_mask + u);
    int slot_t[4];
    slot_t[0] = __ldg(tok_slot_map + u * 4 + 0);
    slot_t[1] = __ldg(tok_slot_map + u * 4 + 1);
    slot_t[2] = __ldg(tok_slot_map + u * 4 + 2);
    slot_t[3] = __ldg(tok_slot_map + u * 4 + 3);

    int n_blocks = K >> 8;
    int n_q8 = K >> 5;
    const unsigned char* row_ptr = W_exp + (long long)row * (long long)n_blocks * 176;
    unsigned char* sm_row = sm_rows[warp_id];
    const BlockQ8_1* x_t[4];
    setup_x_ptrs_m4(x_q8, n_q8, x_is_per_slot, slot_t, x_t);

    int sb = lane >> 4;
    int j = (lane >> 2) & 3;
    int sub = lane & 3;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int b_base = 0; b_base < n_blocks; b_base += 8) {
        int chunk_b = min(8, n_blocks - b_base);
        stream_chunk_to_smem_m4(row_ptr + (long long)b_base * 176, sm_row, chunk_b * 176, lane);

        for (int b_loc = sb; b_loc < chunk_b; b_loc += 2) {
            int b = b_base + b_loc;
            const unsigned char* blk = sm_row + b_loc * 176;
            float d = ld_f16_sm(blk);
            float dmin = ld_f16_sm(blk + 2);
            unsigned char sc0, m0, sc1, m1;
            get_scale_min_k4_sm(2 * j,     blk + 4, sc0, m0);
            get_scale_min_k4_sm(2 * j + 1, blk + 4, sc1, m1);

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

            int q8_off = (b << 3) + 2 * j;
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                if ((mask >> t) & 1) {
                    const BlockQ8_1* bq0 = x_t[t] + q8_off;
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
        __syncwarp();
    }
    warp_store_m4(acc, mask, slot_t, out_ptr, lane, row, N_out, out_is_bf16);
}

// ============================================================================
// 2F. Q6_K Coalesced M=4 __dp4a GEMV
// ============================================================================
extern "C" __global__ void moe_coalesced_m4_q6_k_kernel(
    const long long* __restrict__ ptr_table_256,
    const BlockQ8_1* __restrict__ x_q8,
    const int* __restrict__ unique_eids,
    const int* __restrict__ tok_mask,
    const int* __restrict__ tok_slot_map,
    const int* __restrict__ d_n_unique,
    void* __restrict__ out_ptr,
    int N_out, int K, int x_is_per_slot, int out_is_bf16
) {
    int u = blockIdx.y;
    if (u >= __ldg(d_n_unique)) return;

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp_id;
    if (row >= N_out) return;

    int eid = __ldg(unique_eids + u);
    const unsigned char* W_exp = (const unsigned char*)__ldg(ptr_table_256 + eid);
    int mask = __ldg(tok_mask + u);
    int slot_t[4];
    slot_t[0] = __ldg(tok_slot_map + u * 4 + 0);
    slot_t[1] = __ldg(tok_slot_map + u * 4 + 1);
    slot_t[2] = __ldg(tok_slot_map + u * 4 + 2);
    slot_t[3] = __ldg(tok_slot_map + u * 4 + 3);

    int n_blocks = K >> 8;
    int n_q8 = K >> 5;
    const unsigned char* row_ptr = W_exp + (long long)row * (long long)n_blocks * 210;
    const BlockQ8_1* x_t[4];
    setup_x_ptrs_m4(x_q8, n_q8, x_is_per_slot, slot_t, x_t);

    int sb = lane >> 4;
    int lane16 = lane & 15;
    int h = lane16 >> 3;
    int q = (lane16 >> 2) & 1;
    int sub = lane16 & 3;
    int sc_base = 8 * h + 2 * q + (sub >> 1);
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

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

        int q8_off = (b << 3) + 4 * h + q;
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            if ((mask >> t) & 1) {
                const BlockQ8_1* bq0 = x_t[t] + q8_off;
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
    warp_store_m4(acc, mask, slot_t, out_ptr, lane, row, N_out, out_is_bf16);
}

// ============================================================================
// 2G. Q8_0 Coalesced M=4 __dp4a GEMV
// ============================================================================
extern "C" __global__ void moe_coalesced_m4_q8_0_kernel(
    const long long* __restrict__ ptr_table_256,
    const BlockQ8_1* __restrict__ x_q8,
    const int* __restrict__ unique_eids,
    const int* __restrict__ tok_mask,
    const int* __restrict__ tok_slot_map,
    const int* __restrict__ d_n_unique,
    void* __restrict__ out_ptr,
    int N_out, int K, int x_is_per_slot, int out_is_bf16
) {
    int u = blockIdx.y;
    if (u >= __ldg(d_n_unique)) return;

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp_id;
    if (row >= N_out) return;

    int eid = __ldg(unique_eids + u);
    const unsigned char* W_exp = (const unsigned char*)__ldg(ptr_table_256 + eid);
    int mask = __ldg(tok_mask + u);
    int slot_t[4];
    slot_t[0] = __ldg(tok_slot_map + u * 4 + 0);
    slot_t[1] = __ldg(tok_slot_map + u * 4 + 1);
    slot_t[2] = __ldg(tok_slot_map + u * 4 + 2);
    slot_t[3] = __ldg(tok_slot_map + u * 4 + 3);

    int n_blocks = K >> 5;
    const unsigned char* row_ptr = W_exp + (long long)row * (long long)n_blocks * 34;
    const BlockQ8_1* x_t[4];
    setup_x_ptrs_m4(x_q8, n_blocks, x_is_per_slot, slot_t, x_t);

    int blk_in_w = lane >> 2;
    int sub = lane & 3;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int b = blk_in_w; b < n_blocks; b += 8) {
        const unsigned char* blk = row_ptr + (long long)b * 34;
        float d = ld_f16_b2(blk);
        int w0 = (int)ld_u32_b2(blk + 2 + 8 * sub);
        int w1 = (int)ld_u32_b2(blk + 6 + 8 * sub);

        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            if ((mask >> t) & 1) {
                const BlockQ8_1* bq = x_t[t] + b;
                int dot = dp4a(w1, __ldg(&bq->qs[2 * sub + 1]), dp4a(w0, __ldg(&bq->qs[2 * sub]), 0));
                acc[t] = fmaf(d * f16_to_f32(__ldg(&bq->d_f16)), (float)dot, acc[t]);
            }
        }
    }
    warp_store_m4(acc, mask, slot_t, out_ptr, lane, row, N_out, out_is_bf16);
}

// ============================================================================
// 3. Fused Gate + Up + SwiGLU + BlockQ8_1 for M=1..4 (2-Pass Sequential PCIe!)
//    Grid: (N_out / 32, 32), Block: (256,) -> 8 warps = 4 rows/warp = 32 rows
//    Pass 1 streams all 4 Gate rows sequentially -> sm_gate[4][32]
//    Pass 2 streams all 4 Up rows sequentially   -> sm_act[4][32] = silu(g)*u
//    Eliminates Gate/Up PCIe row-buffer thrashing & doubles warps/CTA!
// ============================================================================

__device__ __forceinline__ void fused_row_iq2_s_m4(
    const unsigned char* __restrict__ row_ptr,
    unsigned char* sm_row,
    const BlockQ8_1* __restrict__ x_q8_m4,
    const uint2* __restrict__ iq2s_grid,
    int mask, int n_blocks, int n_q8, int lane,
    float out_v[4]
) {
    int sb = lane >> 3;
    int ib = lane & 7;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int b_base = 0; b_base < n_blocks; b_base += 8) {
        int chunk_b = min(8, n_blocks - b_base);
        stream_chunk_to_smem_m4(row_ptr + (long long)b_base * 82, sm_row, chunk_b * 82, lane);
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
            int q8_off = (b << 3) + ib;
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                if ((mask >> t) & 1) {
                    const BlockQ8_1* bq = x_q8_m4 + (long long)t * n_q8 + q8_off;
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
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        out_v[t] = ((mask >> t) & 1) ? warp_sum_m4(acc[t]) : 0.0f;
    }
}

__device__ __forceinline__ void fused_row_iq3_xxs_m4(
    const unsigned char* __restrict__ row_ptr,
    unsigned char* sm_row,
    const BlockQ8_1* __restrict__ x_q8_m4,
    const unsigned int* __restrict__ iq3xxs_grid,
    int mask, int n_blocks, int n_q8, int lane,
    float out_v[4]
) {
    int sb = lane >> 3;
    int ib = lane & 7;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int b_base = 0; b_base < n_blocks; b_base += 8) {
        int chunk_b = min(8, n_blocks - b_base);
        stream_chunk_to_smem_m4(row_ptr + (long long)b_base * 98, sm_row, chunk_b * 98, lane);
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
                unsigned int qw = (l < 2) ? qs0 : qs1;
                int sh = (l & 1) * 16;
                unsigned int g0 = __ldg(iq3xxs_grid + ((qw >> sh) & 0xFFu));
                unsigned int g1 = __ldg(iq3xxs_grid + ((qw >> (sh + 8)) & 0xFFu));
                unsigned int s7 = (aux32 >> (7 * l)) & 0x7Fu;
                unsigned int s8 = s7 | ((__popc(s7) & 1u) << 7);
                w[2 * l + 0] = apply_signs_i8x4(g0, s8 & 0xFu);
                w[2 * l + 1] = apply_signs_i8x4(g1, s8 >> 4);
            }
            int q8_off = (b << 3) + ib;
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                if ((mask >> t) & 1) {
                    const BlockQ8_1* bq = x_q8_m4 + (long long)t * n_q8 + q8_off;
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
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        out_v[t] = ((mask >> t) & 1) ? warp_sum_m4(acc[t]) : 0.0f;
    }
}

__device__ __forceinline__ void fused_row_iq3_s_m4(
    const unsigned char* __restrict__ row_ptr,
    unsigned char* sm_row,
    const BlockQ8_1* __restrict__ x_q8_m4,
    const unsigned int* __restrict__ iq3s_grid,
    int mask, int n_blocks, int n_q8, int lane,
    float out_v[4]
) {
    int sb = lane >> 3;
    int ib = lane & 7;
    int sc_idx = ib >> 1;
    int sc_shift = 4 * (ib & 1);
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int b_base = 0; b_base < n_blocks; b_base += 8) {
        int chunk_b = min(8, n_blocks - b_base);
        stream_chunk_to_smem_m4(row_ptr + (long long)b_base * 110, sm_row, chunk_b * 110, lane);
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
                unsigned int qw = (l < 2) ? qs0 : qs1;
                int sh = (l & 1) * 16;
                unsigned int idx0 = ((qw >> sh) & 0xFFu) | (((qh_b >> (2 * l)) & 1u) << 8);
                unsigned int idx1 = ((qw >> (sh + 8)) & 0xFFu) | (((qh_b >> (2 * l + 1)) & 1u) << 8);
                unsigned int g0 = __ldg(iq3s_grid + idx0);
                unsigned int g1 = __ldg(iq3s_grid + idx1);
                unsigned int sb_l = (sgn32 >> (8 * l)) & 0xFFu;
                w[2 * l + 0] = apply_signs_i8x4(g0, sb_l & 0xFu);
                w[2 * l + 1] = apply_signs_i8x4(g1, sb_l >> 4);
            }
            int q8_off = (b << 3) + ib;
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                if ((mask >> t) & 1) {
                    const BlockQ8_1* bq = x_q8_m4 + (long long)t * n_q8 + q8_off;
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
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        out_v[t] = ((mask >> t) & 1) ? warp_sum_m4(acc[t]) : 0.0f;
    }
}

__device__ __forceinline__ void fused_row_q4_k_m4(
    const unsigned char* __restrict__ row_ptr,
    unsigned char* sm_row,
    const BlockQ8_1* __restrict__ x_q8_m4,
    int mask, int n_blocks, int n_q8, int lane,
    float out_v[4]
) {
    int sb = lane >> 4;
    int j = (lane >> 2) & 3;
    int sub = lane & 3;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int b_base = 0; b_base < n_blocks; b_base += 4) {
        int chunk_b = min(4, n_blocks - b_base);
        stream_chunk_to_smem_m4(row_ptr + (long long)b_base * 144, sm_row, chunk_b * 144, lane);
        for (int b_loc = sb; b_loc < chunk_b; b_loc += 2) {
            int b = b_base + b_loc;
            const unsigned char* blk = sm_row + b_loc * 144;
            float d = ld_f16_sm(blk);
            float dmin = ld_f16_sm(blk + 2);
            unsigned char sc0, m0, sc1, m1;
            get_scale_min_k4_sm(2 * j,     blk + 4, sc0, m0);
            get_scale_min_k4_sm(2 * j + 1, blk + 4, sc1, m1);
            int2 v = *(const int2*)(blk + 16 + 32 * j + 8 * sub);
            int w0 = v.x & 0x0F0F0F0F, w1 = v.y & 0x0F0F0F0F;
            int w2 = (v.x >> 4) & 0x0F0F0F0F, w3 = (v.y >> 4) & 0x0F0F0F0F;
            float d_sc0 = d * (float)sc0, d_sc1 = d * (float)sc1;
            float dm_m0 = dmin * (float)m0, dm_m1 = dmin * (float)m1;
            int q8_off = (b << 3) + 2 * j;
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                if ((mask >> t) & 1) {
                    const BlockQ8_1* bq0 = x_q8_m4 + (long long)t * n_q8 + q8_off;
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
        __syncwarp();
    }
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        out_v[t] = ((mask >> t) & 1) ? warp_sum_m4(acc[t]) : 0.0f;
    }
}

__device__ __forceinline__ void fused_row_q5_k_m4(
    const unsigned char* __restrict__ row_ptr,
    unsigned char* sm_row,
    const BlockQ8_1* __restrict__ x_q8_m4,
    int mask, int n_blocks, int n_q8, int lane,
    float out_v[4]
) {
    int sb = lane >> 4;
    int j = (lane >> 2) & 3;
    int sub = lane & 3;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int b_base = 0; b_base < n_blocks; b_base += 4) {
        int chunk_b = min(4, n_blocks - b_base);
        stream_chunk_to_smem_m4(row_ptr + (long long)b_base * 176, sm_row, chunk_b * 176, lane);
        for (int b_loc = sb; b_loc < chunk_b; b_loc += 2) {
            int b = b_base + b_loc;
            const unsigned char* blk = sm_row + b_loc * 176;
            float d = ld_f16_sm(blk);
            float dmin = ld_f16_sm(blk + 2);
            unsigned char sc0, m0, sc1, m1;
            get_scale_min_k4_sm(2 * j,     blk + 4, sc0, m0);
            get_scale_min_k4_sm(2 * j + 1, blk + 4, sc1, m1);
            int2 vl = *(const int2*)(blk + 48 + 32 * j + 8 * sub);
            int2 vh = *(const int2*)(blk + 16 + 8 * sub);
            int vh0 = vh.x >> (2 * j), vh1 = vh.y >> (2 * j);
            int w0 = (vl.x & 0x0F0F0F0F) | ((vh0 << 4) & 0x10101010);
            int w1 = (vl.y & 0x0F0F0F0F) | ((vh1 << 4) & 0x10101010);
            int w2 = ((vl.x >> 4) & 0x0F0F0F0F) | ((vh0 << 3) & 0x10101010);
            int w3 = ((vl.y >> 4) & 0x0F0F0F0F) | ((vh1 << 3) & 0x10101010);
            float d_sc0 = d * (float)sc0, d_sc1 = d * (float)sc1;
            float dm_m0 = dmin * (float)m0, dm_m1 = dmin * (float)m1;
            int q8_off = (b << 3) + 2 * j;
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                if ((mask >> t) & 1) {
                    const BlockQ8_1* bq0 = x_q8_m4 + (long long)t * n_q8 + q8_off;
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
        __syncwarp();
    }
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        out_v[t] = ((mask >> t) & 1) ? warp_sum_m4(acc[t]) : 0.0f;
    }
}

#define DEFINE_FUSED_M4_IQ_KERNEL(KNAME, GRID_TYPE, BLK_BYTES, ROW_FN) \
extern "C" __global__ void KNAME( \
    const long long* __restrict__ ptr_table_gate, \
    const long long* __restrict__ ptr_table_up, \
    const BlockQ8_1* __restrict__ x_q8_m4, \
    const int* __restrict__ unique_eids, \
    const int* __restrict__ tok_mask, \
    const int* __restrict__ tok_slot_map, \
    const int* __restrict__ d_n_unique, \
    BlockQ8_1* __restrict__ out_act_q8_m4, \
    const GRID_TYPE* __restrict__ grid_lut, \
    int N_out, \
    int K \
) { \
    int u = blockIdx.y; \
    if (u >= __ldg(d_n_unique)) return; \
    __shared__ __align__(16) unsigned char sm_rows[8][896]; \
    __shared__ float sm_gate[4][32]; \
    __shared__ float sm_act[4][32]; \
    int grp_out = blockIdx.x; \
    int row_base = grp_out * 32; \
    int warp_id = threadIdx.x >> 5; \
    int lane = threadIdx.x & 31; \
    int eid = __ldg(unique_eids + u); \
    const unsigned char* W_g = (const unsigned char*)__ldg(ptr_table_gate + eid); \
    const unsigned char* W_u = (const unsigned char*)__ldg(ptr_table_up + eid); \
    int mask = __ldg(tok_mask + u); \
    int slot_t[4]; \
    slot_t[0] = __ldg(tok_slot_map + u * 4 + 0); \
    slot_t[1] = __ldg(tok_slot_map + u * 4 + 1); \
    slot_t[2] = __ldg(tok_slot_map + u * 4 + 2); \
    slot_t[3] = __ldg(tok_slot_map + u * 4 + 3); \
    int n_blocks = K >> 8; \
    int n_q8 = K >> 5; \
    long long row_bytes = (long long)n_blocks * (BLK_BYTES); \
    unsigned char* sm_row = sm_rows[warp_id]; \
    /* Pass 1: ALL 4 Gate rows sequentially (keeps PCIe DRAM row-buffer open!) */ \
    _Pragma("unroll 1") \
    for (int r = 0; r < 4; ++r) { \
        int local_row = warp_id * 4 + r; \
        float vg[4]; \
        ROW_FN(W_g + (long long)(row_base + local_row) * row_bytes, sm_row, x_q8_m4, grid_lut, mask, n_blocks, n_q8, lane, vg); \
        if (lane == 0) { \
            _Pragma("unroll") \
            for (int t = 0; t < 4; ++t) if ((mask >> t) & 1) sm_gate[t][local_row] = vg[t]; \
        } \
    } \
    /* Pass 2: ALL 4 Up rows sequentially -> SwiGLU into sm_act */ \
    _Pragma("unroll 1") \
    for (int r = 0; r < 4; ++r) { \
        int local_row = warp_id * 4 + r; \
        float vu[4]; \
        ROW_FN(W_u + (long long)(row_base + local_row) * row_bytes, sm_row, x_q8_m4, grid_lut, mask, n_blocks, n_q8, lane, vu); \
        if (lane == 0) { \
            _Pragma("unroll") \
            for (int t = 0; t < 4; ++t) if ((mask >> t) & 1) sm_act[t][local_row] = moe_silu_m4(sm_gate[t][local_row]) * vu[t]; \
        } \
    } \
    __syncthreads(); \
    if (warp_id < 4 && ((mask >> warp_id) & 1)) { \
        BlockQ8_1* dst = out_act_q8_m4 + (long long)(warp_id * 8 + slot_t[warp_id]) * (N_out >> 5) + grp_out; \
        quantize_smem32_to_q8_1_m4(sm_act[warp_id], dst, lane); \
    } \
}

#define DEFINE_FUSED_M4_QK_KERNEL(KNAME, BLK_BYTES, SM_STRIDE, ROW_FN) \
extern "C" __global__ void KNAME( \
    const long long* __restrict__ ptr_table_gate, \
    const long long* __restrict__ ptr_table_up, \
    const BlockQ8_1* __restrict__ x_q8_m4, \
    const int* __restrict__ unique_eids, \
    const int* __restrict__ tok_mask, \
    const int* __restrict__ tok_slot_map, \
    const int* __restrict__ d_n_unique, \
    BlockQ8_1* __restrict__ out_act_q8_m4, \
    int N_out, \
    int K \
) { \
    int u = blockIdx.y; \
    if (u >= __ldg(d_n_unique)) return; \
    __shared__ __align__(16) unsigned char sm_rows[8][SM_STRIDE]; \
    __shared__ float sm_gate[4][32]; \
    __shared__ float sm_act[4][32]; \
    int grp_out = blockIdx.x; \
    int row_base = grp_out * 32; \
    int warp_id = threadIdx.x >> 5; \
    int lane = threadIdx.x & 31; \
    int eid = __ldg(unique_eids + u); \
    const unsigned char* W_g = (const unsigned char*)__ldg(ptr_table_gate + eid); \
    const unsigned char* W_u = (const unsigned char*)__ldg(ptr_table_up + eid); \
    int mask = __ldg(tok_mask + u); \
    int slot_t[4]; \
    slot_t[0] = __ldg(tok_slot_map + u * 4 + 0); \
    slot_t[1] = __ldg(tok_slot_map + u * 4 + 1); \
    slot_t[2] = __ldg(tok_slot_map + u * 4 + 2); \
    slot_t[3] = __ldg(tok_slot_map + u * 4 + 3); \
    int n_blocks = K >> 8; \
    int n_q8 = K >> 5; \
    long long row_bytes = (long long)n_blocks * (BLK_BYTES); \
    unsigned char* sm_row = sm_rows[warp_id]; \
    _Pragma("unroll 1") \
    for (int r = 0; r < 4; ++r) { \
        int local_row = warp_id * 4 + r; \
        float vg[4]; \
        ROW_FN(W_g + (long long)(row_base + local_row) * row_bytes, sm_row, x_q8_m4, mask, n_blocks, n_q8, lane, vg); \
        if (lane == 0) { \
            _Pragma("unroll") \
            for (int t = 0; t < 4; ++t) if ((mask >> t) & 1) sm_gate[t][local_row] = vg[t]; \
        } \
    } \
    _Pragma("unroll 1") \
    for (int r = 0; r < 4; ++r) { \
        int local_row = warp_id * 4 + r; \
        float vu[4]; \
        ROW_FN(W_u + (long long)(row_base + local_row) * row_bytes, sm_row, x_q8_m4, mask, n_blocks, n_q8, lane, vu); \
        if (lane == 0) { \
            _Pragma("unroll") \
            for (int t = 0; t < 4; ++t) if ((mask >> t) & 1) sm_act[t][local_row] = moe_silu_m4(sm_gate[t][local_row]) * vu[t]; \
        } \
    } \
    __syncthreads(); \
    if (warp_id < 4 && ((mask >> warp_id) & 1)) { \
        BlockQ8_1* dst = out_act_q8_m4 + (long long)(warp_id * 8 + slot_t[warp_id]) * (N_out >> 5) + grp_out; \
        quantize_smem32_to_q8_1_m4(sm_act[warp_id], dst, lane); \
    } \
}

DEFINE_FUSED_M4_IQ_KERNEL(moe_coalesced_m4_fused_gate_up_swiglu_q8_1_iq2_s_kernel,   uint2,        82,  fused_row_iq2_s_m4)
DEFINE_FUSED_M4_IQ_KERNEL(moe_coalesced_m4_fused_gate_up_swiglu_q8_1_iq3_xxs_kernel, unsigned int, 98,  fused_row_iq3_xxs_m4)
DEFINE_FUSED_M4_IQ_KERNEL(moe_coalesced_m4_fused_gate_up_swiglu_q8_1_iq3_s_kernel,   unsigned int, 110, fused_row_iq3_s_m4)
DEFINE_FUSED_M4_QK_KERNEL(moe_coalesced_m4_fused_gate_up_swiglu_q8_1_q4_k_kernel,    144, 576, fused_row_q4_k_m4)
DEFINE_FUSED_M4_QK_KERNEL(moe_coalesced_m4_fused_gate_up_swiglu_q8_1_q5_k_kernel,    176, 704, fused_row_q5_k_m4)
"""

_M4_MOD: Optional[CudaModule] = None


def _get_m4_module() -> CudaModule:
    global _M4_MOD
    if _M4_MOD is None:
        os.makedirs(PTX_CACHE_DIR_QWEN4, exist_ok=True)
        _M4_MOD = compile_and_load(
            _MOE_COALESCED_M4_CUDA_SOURCE,
            name="qwen4_moe_coalesced_m4_v3_seq",
            cache_dir=PTX_CACHE_DIR_QWEN4,
        )
    return _M4_MOD


def moe_coalesce_m4(
    topk_ids: torch.Tensor,
    unique_eids: Optional[torch.Tensor] = None,
    tok_mask: Optional[torch.Tensor] = None,
    tok_slot_map: Optional[torch.Tensor] = None,
    d_n_unique: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """GPU-only warp-dedup of topk_ids [M, 8] (M <= 4, < 0.5 us, 100% CUDAGraph-safe, ZERO CPU sync)."""
    if topk_ids.ndim != 2 or topk_ids.shape[1] != 8:
        raise ValueError(f"Expected topk_ids shape (M, 8), got {tuple(topk_ids.shape)}")
    M = int(topk_ids.shape[0])
    if M < 1 or M > 4:
        raise ValueError(f"Expected 1 <= M <= 4, got M={M}")
    if topk_ids.dtype != torch.int32:
        topk_ids = topk_ids.to(torch.int32)
    if not topk_ids.is_contiguous():
        topk_ids = topk_ids.contiguous()

    dev = topk_ids.device
    if unique_eids is None:
        unique_eids = torch.empty((32,), device=dev, dtype=torch.int32)
    if tok_mask is None:
        tok_mask = torch.empty((32,), device=dev, dtype=torch.int32)
    if tok_slot_map is None:
        tok_slot_map = torch.empty((32, 4), device=dev, dtype=torch.int32)
    if d_n_unique is None:
        d_n_unique = torch.empty((1,), device=dev, dtype=torch.int32)

    mod = _get_m4_module()
    k = mod.get_kernel("moe_coalesce_m4_kernel")
    k.launch((1,), (32,), (topk_ids, unique_eids, tok_mask, tok_slot_map, d_n_unique, int(M)))
    return unique_eids, tok_mask, tok_slot_map, d_n_unique


def moe_coalesced_m4_dp4a_gemv(
    ptr_table_256: torch.Tensor,
    x_q8_1_m4: torch.Tensor,
    unique_eids: torch.Tensor,
    tok_mask: torch.Tensor,
    tok_slot_map: torch.Tensor,
    d_n_unique: torch.Tensor,
    out_m4: Optional[torch.Tensor],
    ggml_type: Union[int, str, object],
    N_out: int,
    K: int,
    M: int = 4,
    x_is_per_slot: bool = False,
) -> torch.Tensor:
    """Static-grid `(ceil(N_out/4), 32)` coalesced M<=4 __dp4a MoE GEMV with Row->SMEM streaming."""
    tid = resolve_ggml_type(ggml_type)
    if tid not in COALESCED_M4_SUPPORTED_TYPES:
        raise ValueError(f"ggml_type={tid} is not supported by moe_coalesced_m4_dp4a_gemv")
    if M < 1 or M > 4:
        raise ValueError(f"Expected 1 <= M <= 4, got M={M}")
    if K % Q8_1_BLOCK_ELEMS != 0:
        raise ValueError(f"K={K} must be divisible by 32")

    if not x_q8_1_m4.is_contiguous():
        x_q8_1_m4 = x_q8_1_m4.contiguous()
    if out_m4 is None:
        out_m4 = torch.empty((M, 8, N_out), device=x_q8_1_m4.device, dtype=torch.float32)
    if out_m4.dtype not in (torch.float32, torch.bfloat16):
        raise TypeError(f"out_m4 must be float32 or bfloat16, got {out_m4.dtype}")

    out_is_bf16 = 1 if out_m4.dtype == torch.bfloat16 else 0
    x_per_slot_i = 1 if x_is_per_slot else 0

    mod = _get_m4_module()
    k = mod.get_kernel(_TYPE_TO_M4_KERNEL[tid])
    grid = ((N_out + 3) // 4, 32)
    block = (128,)

    if tid in (GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S):
        iq2s_lut, iq3xxs_lut, iq3s_lut = _get_iq_dp4a_luts(x_q8_1_m4.device)
        lut = iq2s_lut if tid == GGML_TYPE_IQ2_S else (iq3xxs_lut if tid == GGML_TYPE_IQ3_XXS else iq3s_lut)
        args = (
            ptr_table_256,
            x_q8_1_m4,
            unique_eids,
            tok_mask,
            tok_slot_map,
            d_n_unique,
            out_m4,
            lut,
            int(N_out),
            int(K),
            int(x_per_slot_i),
            int(out_is_bf16),
        )
    else:
        args = (
            ptr_table_256,
            x_q8_1_m4,
            unique_eids,
            tok_mask,
            tok_slot_map,
            d_n_unique,
            out_m4,
            int(N_out),
            int(K),
            int(x_per_slot_i),
            int(out_is_bf16),
        )

    k.launch(grid, block, args)
    return out_m4


def moe_coalesced_m4_fused_gate_up_swiglu_q8_1(
    ptr_table_gate: torch.Tensor,
    ptr_table_up: torch.Tensor,
    x_q8_m4: torch.Tensor,
    unique_eids: torch.Tensor,
    tok_mask: torch.Tensor,
    tok_slot_map: torch.Tensor,
    d_n_unique: torch.Tensor,
    out_act_q8_m4: Optional[torch.Tensor],
    ggml_type: Union[int, str, object],
    N_out: int,
    K: int,
    M: int = 4,
) -> torch.Tensor:
    """1-launch Fused Gate+Up+SwiGLU+BlockQ8_1 for M=1..4 with Coalesced Row->SMEM (100% CUDAGraph-safe)."""
    tid = resolve_ggml_type(ggml_type)
    if tid not in COALESCED_M4_FUSED_TYPES:
        raise ValueError(f"ggml_type={tid} is not supported by moe_coalesced_m4_fused_gate_up_swiglu_q8_1")
    if M < 1 or M > 4:
        raise ValueError(f"Expected 1 <= M <= 4, got M={M}")
    if N_out % Q8_1_BLOCK_ELEMS != 0:
        raise ValueError(f"N_out={N_out} must be divisible by 32")
    if K % 256 != 0:
        raise ValueError(f"K={K} must be divisible by 256")

    if not x_q8_m4.is_contiguous():
        x_q8_m4 = x_q8_m4.contiguous()
    if out_act_q8_m4 is None:
        out_act_q8_m4 = torch.empty(
            (M, 8, (N_out // Q8_1_BLOCK_ELEMS) * Q8_1_BLOCK_BYTES),
            device=x_q8_m4.device,
            dtype=torch.uint8,
        )

    mod = _get_m4_module()
    k = mod.get_kernel(_TYPE_TO_M4_FUSED_KERNEL[tid])
    grid = (N_out // 32, 32)
    block = (256,)

    if tid in (GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S):
        iq2s_lut, iq3xxs_lut, iq3s_lut = _get_iq_dp4a_luts(x_q8_m4.device)
        lut = iq2s_lut if tid == GGML_TYPE_IQ2_S else (iq3xxs_lut if tid == GGML_TYPE_IQ3_XXS else iq3s_lut)
        args = (
            ptr_table_gate,
            ptr_table_up,
            x_q8_m4,
            unique_eids,
            tok_mask,
            tok_slot_map,
            d_n_unique,
            out_act_q8_m4,
            lut,
            int(N_out),
            int(K),
        )
    else:
        args = (
            ptr_table_gate,
            ptr_table_up,
            x_q8_m4,
            unique_eids,
            tok_mask,
            tok_slot_map,
            d_n_unique,
            out_act_q8_m4,
            int(N_out),
            int(K),
        )

    k.launch(grid, block, args)
    return out_act_q8_m4


__all__ = [
    "COALESCED_M4_SUPPORTED_TYPES",
    "COALESCED_M4_FUSED_TYPES",
    "moe_coalesce_m4",
    "moe_coalesced_m4_dp4a_gemv",
    "moe_coalesced_m4_fused_gate_up_swiglu_q8_1",
]
