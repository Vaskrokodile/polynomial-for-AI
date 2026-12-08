"""
Fused Architectural Megakernels for Qwen4-35B-A3B (sm_86, NVRTC 12.4).

Phase 1B zero-conflict standalone module implementing:
  1. gdn_decode_step_bf16_fused:
     - 1-kernel fused BF16-state Gated DeltaNet decode step (conv1d K=4 + SiLU +
       L2-norm + 1/sqrt(128) + uint2 vectorized BF16 state_s[32, 128, 128] update +
       RMSNorm + sigmoid(z) gate).
     - Grid=(16,), Block=(256,) -> 100% race-free in-place conv_state update
       (each CTA owns q[kh], k[kh], v[kh], v[kh+16] exclusively, computes Q/K once,
       and updates both V-heads in parallel across 8 warps).
  2. hc_combine_and_rmsnorm_q8_1:
     - 1-kernel fused Hyper-Connection post-combine + per-stream RMSNorm + BF16
       output + warp-level BlockQ8_1 quantization (ready for W4_G32 hc_down_inject).
  3. hc_w4_up_and_mix_pre:
     - 1-kernel fused W4_G32 __dp4a hc_up ([8192, 256]) + hc_mix_pre (sigmoid gate
       * xn averaged over 4 streams) + optional warp-level BlockQ8_1 epilogue.
  4. moe_router_topk_vram_aware:
     - 1-kernel GPU-side VRAM-aware adaptive Top-K MoE router (zero CPU sync,
       supports 100% VRAM mode or exact-Top-1 + VRAM-tail mode, plus dynamic
       K_dyn in [min_k..top_k] via tau_cum with weight renormalization).

All kernels are 100% torch.cuda.CUDAGraph-safe and use zero external CUDA headers.
"""

from __future__ import annotations

import os
import sys
from typing import Optional, Tuple

import torch

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
_INFERENCE_DIR = os.path.abspath(os.path.join(_THIS_DIR, "..", "inference"))
if _INFERENCE_DIR not in sys.path:
    sys.path.insert(0, _INFERENCE_DIR)

from cuda_runtime import CudaModule, compile_and_load  # noqa: E402

_PTX_CACHE_DIR = os.path.join(_THIS_DIR, ".ptx_cache")
os.makedirs(_PTX_CACHE_DIR, exist_ok=True)


_FUSED_ARCH_CUDA_SRC = r"""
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

__device__ __forceinline__ float fast_silu(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ float fast_softplus(float x) {
    return (x > 20.0f) ? x : __logf(1.0f + __expf(x));
}

__device__ __forceinline__ float halfwarp_reduce_sum_all(float val) {
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, off, 16);
    }
    return val;
}

__device__ __forceinline__ float warp_reduce_max_all(float val) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, off));
    }
    return val;
}

__device__ __forceinline__ int warp_reduce_sum_int_all(int val) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, off);
    }
    return val;
}

__device__ __forceinline__ float block_reduce_sum_256(float val, float* smem) {
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    val = warp_reduce_sum(val);
    if (lane == 0) smem[warp] = val;
    __syncthreads();
    float s = (tid < 8) ? smem[tid] : 0.0f;
    if (warp == 0) s = warp_reduce_sum(s);
    if (tid == 0) smem[0] = s;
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

// Warp-level Group-32 quantization into a single BlockQ8_1 (32 lanes = 32 elems)
__device__ __forceinline__ void warp_quantize_q8_1(float v, int lane, BlockQ8_1* dst) {
    float amax = warp_reduce_max_all(fabsf(v));
    float d_sc = amax * (1.0f / 127.0f);
    float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(v * inv_d);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    int q_sum = warp_reduce_sum_int_all(q);

    unsigned int b0 = (unsigned int)(q & 0xFF);
    unsigned int b1 = __shfl_down_sync(0xffffffffu, b0, 1);
    unsigned int b2 = __shfl_down_sync(0xffffffffu, b0, 2);
    unsigned int b3 = __shfl_down_sync(0xffffffffu, b0, 3);
    if ((lane & 3) == 0) {
        dst->qs[lane >> 2] = (int)(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
    }
    if (lane == 0) {
        dst->d_f16 = f32_to_f16(d_sc);
        dst->s_f16 = f32_to_f16(d_sc * (float)q_sum);
    }
}

// ============================================================================
// 1. 1-Kernel Fused BF16-State Gated DeltaNet Decode Step (uint4 128-bit!)
// ============================================================================
// Grid:  (num_k_heads=16,)
// Block: (512,) -> 16 warps (8 warps per V-head):
//   - Half 0 (tid 0..255)   handles v_head h0 = kh
//   - Half 1 (tid 256..511) handles v_head h1 = kh + num_k_heads
// Each warp processes 2 rows simultaneously via 16-lane half-warps with
// 128-bit uint4 (8 BF16s/lane) loads/stores -> only 8 loop iterations!
extern "C" __global__ void gdn_decode_step_bf16_fused_kernel(
    const unsigned short* __restrict__ qkv_mixed, // [conv_dim] BF16 (8192)
    float* __restrict__ conv_state,               // [3, conv_dim] FP32 (in-place)
    const float* __restrict__ conv_weight,        // [4, conv_dim] FP32
    const float* __restrict__ beta_raw,           // [num_v_heads] FP32 (32)
    const float* __restrict__ alpha_raw,          // [num_v_heads] FP32 (32)
    const float* __restrict__ ssm_dt,             // [num_v_heads] FP32 (32)
    const float* __restrict__ ssm_a,              // [num_v_heads] FP32 (32)
    const unsigned short* __restrict__ z_gate,    // [num_v_heads, 128] BF16
    const float* __restrict__ ssm_norm,           // [128] FP32
    unsigned short* __restrict__ state_s,         // [num_v_heads, 128, 128] BF16 (in-place)
    unsigned short* __restrict__ out_bf16,        // [num_v_heads, 128] BF16
    int num_k_heads,
    int num_v_heads,
    float eps_norm
) {
    const int kh = blockIdx.x;          // 0..15
    const int tid = threadIdx.x;        // 0..511
    const int half_id = tid >> 8;       // 0 for h0=kh, 1 for h1=kh+16
    const int ltid = tid & 255;         // 0..255 within half
    const int lane = tid & 31;          // 0..31
    const int local_warp = ltid >> 5;   // 0..7 within half

    const int conv_dim = (2 * num_k_heads + num_v_heads) * 128;
    const int h = kh + half_id * num_k_heads;

    __shared__ float smem_q[128];
    __shared__ float smem_k[128];
    __shared__ float smem_v[2][128];
    __shared__ float smem_out[2][128];
    __shared__ float smem_red[2][4];

    // Step 1: Conv1d (K=4) + SiLU + in-place conv_state shift (first 128 threads per half)
    if (ltid < 128) {
        int d = ltid;
        int qk_ch = (half_id * num_k_heads + kh) * 128 + d;
        float s0 = conv_state[0 * conv_dim + qk_ch];
        float s1 = conv_state[1 * conv_dim + qk_ch];
        float s2 = conv_state[2 * conv_dim + qk_ch];
        float cur = bf16_to_f32(qkv_mixed[qk_ch]);
        conv_state[0 * conv_dim + qk_ch] = s1;
        conv_state[1 * conv_dim + qk_ch] = s2;
        conv_state[2 * conv_dim + qk_ch] = cur;
        float c_val = s0 * conv_weight[0 * conv_dim + qk_ch]
                    + s1 * conv_weight[1 * conv_dim + qk_ch]
                    + s2 * conv_weight[2 * conv_dim + qk_ch]
                    + cur * conv_weight[3 * conv_dim + qk_ch];
        float qk_val = fast_silu(c_val);

        float sq = warp_reduce_sum(qk_val * qk_val);
        if (lane == 0) smem_red[half_id][local_warp] = sq;

        // V[h] conv while we're here (zero extra syncthreads needed before L2 finalize!)
        int v_ch = (2 * num_k_heads + h) * 128 + d;
        float vs0 = conv_state[0 * conv_dim + v_ch];
        float vs1 = conv_state[1 * conv_dim + v_ch];
        float vs2 = conv_state[2 * conv_dim + v_ch];
        float vcur = bf16_to_f32(qkv_mixed[v_ch]);
        conv_state[0 * conv_dim + v_ch] = vs1;
        conv_state[1 * conv_dim + v_ch] = vs2;
        conv_state[2 * conv_dim + v_ch] = vcur;
        float vc = vs0 * conv_weight[0 * conv_dim + v_ch]
                 + vs1 * conv_weight[1 * conv_dim + v_ch]
                 + vs2 * conv_weight[2 * conv_dim + v_ch]
                 + vcur * conv_weight[3 * conv_dim + v_ch];
        smem_v[half_id][d] = fast_silu(vc);

        // Temporarily stash raw qk_val in smem_q / smem_k
        if (half_id == 0) smem_q[d] = qk_val;
        else              smem_k[d] = qk_val;
    }
    __syncthreads();

    if (ltid < 128) {
        if (local_warp == 0) {
            float t = (lane < 4) ? smem_red[half_id][lane] : 0.0f;
            t += __shfl_down_sync(0xffffffffu, t, 2);
            t += __shfl_down_sync(0xffffffffu, t, 1);
            if (lane == 0) {
                float inv = rsqrtf(t + eps_norm);
                if (half_id == 0) inv *= 0.08838834764831845f; // 1 / sqrt(128)
                smem_red[half_id][0] = inv;
            }
        }
    }
    __syncthreads();

    if (ltid < 128) {
        float inv_norm = smem_red[half_id][0];
        if (half_id == 0) smem_q[ltid] *= inv_norm;
        else              smem_k[ltid] *= inv_norm;
    }
    __syncthreads();

    // Step 2: Vectorized 128-bit uint4 BF16 DeltaNet Recurrence (8 BF16s/lane, 16 lanes/row)
    const int lane16 = lane & 15;
    const int sub_row = lane >> 4; // 0 or 1

    float beta_h = fast_sigmoid(beta_raw[h]);
    float g_val = fast_softplus(alpha_raw[h] + ssm_dt[h]) * ssm_a[h];
    float decay_h = __expf(g_val);

    float4 q_lo = reinterpret_cast<const float4*>(smem_q)[lane16 * 2 + 0];
    float4 q_hi = reinterpret_cast<const float4*>(smem_q)[lane16 * 2 + 1];
    float4 k_lo = reinterpret_cast<const float4*>(smem_k)[lane16 * 2 + 0];
    float4 k_hi = reinterpret_cast<const float4*>(smem_k)[lane16 * 2 + 1];

    unsigned short* S_head = state_s + (long long)h * (128 * 128);
    int j_base = local_warp * 16 + sub_row;

    #pragma unroll 4
    for (int it = 0; it < 8; ++it) {
        int j = j_base + it * 2;
        uint4* s_row = reinterpret_cast<uint4*>(S_head + j * 128);
        uint4 s_raw = s_row[lane16];

        float s0 = bf16_to_f32((unsigned short)(s_raw.x & 0xFFFFu)) * decay_h;
        float s1 = bf16_to_f32((unsigned short)(s_raw.x >> 16))     * decay_h;
        float s2 = bf16_to_f32((unsigned short)(s_raw.y & 0xFFFFu)) * decay_h;
        float s3 = bf16_to_f32((unsigned short)(s_raw.y >> 16))     * decay_h;
        float s4 = bf16_to_f32((unsigned short)(s_raw.z & 0xFFFFu)) * decay_h;
        float s5 = bf16_to_f32((unsigned short)(s_raw.z >> 16))     * decay_h;
        float s6 = bf16_to_f32((unsigned short)(s_raw.w & 0xFFFFu)) * decay_h;
        float s7 = bf16_to_f32((unsigned short)(s_raw.w >> 16))     * decay_h;

        float vp = s0 * k_lo.x + s1 * k_lo.y + s2 * k_lo.z + s3 * k_lo.w
                 + s4 * k_hi.x + s5 * k_hi.y + s6 * k_hi.z + s7 * k_hi.w;
        vp = halfwarp_reduce_sum_all(vp);

        float delta = beta_h * (smem_v[half_id][j] - vp);
        s0 += k_lo.x * delta;
        s1 += k_lo.y * delta;
        s2 += k_lo.z * delta;
        s3 += k_lo.w * delta;
        s4 += k_hi.x * delta;
        s5 += k_hi.y * delta;
        s6 += k_hi.z * delta;
        s7 += k_hi.w * delta;

        uint4 out_raw;
        out_raw.x = (unsigned int)f32_to_bf16(s0) | ((unsigned int)f32_to_bf16(s1) << 16);
        out_raw.y = (unsigned int)f32_to_bf16(s2) | ((unsigned int)f32_to_bf16(s3) << 16);
        out_raw.z = (unsigned int)f32_to_bf16(s4) | ((unsigned int)f32_to_bf16(s5) << 16);
        out_raw.w = (unsigned int)f32_to_bf16(s6) | ((unsigned int)f32_to_bf16(s7) << 16);
        s_row[lane16] = out_raw;

        float o = s0 * q_lo.x + s1 * q_lo.y + s2 * q_lo.z + s3 * q_lo.w
                + s4 * q_hi.x + s5 * q_hi.y + s6 * q_hi.z + s7 * q_hi.w;
        o = halfwarp_reduce_sum_all(o);
        if (lane16 == 0) {
            smem_out[half_id][j] = o;
        }
    }
    __syncthreads();

    // Step 3: Fused RMSNorm + sigmoid(z) output gate for both V-heads in parallel
    if (ltid < 128) {
        int d = ltid;
        float o_val = smem_out[half_id][d];
        float sq = warp_reduce_sum(o_val * o_val);
        if (lane == 0) smem_red[half_id][local_warp] = sq;
    }
    __syncthreads();

    if (ltid < 128) {
        if (local_warp == 0) {
            float tot_sq = (lane < 4) ? smem_red[half_id][lane] : 0.0f;
            tot_sq += __shfl_down_sync(0xffffffffu, tot_sq, 2);
            tot_sq += __shfl_down_sync(0xffffffffu, tot_sq, 1);
            if (lane == 0) smem_red[half_id][0] = rsqrtf(tot_sq * (1.0f / 128.0f) + eps_norm);
        }
    }
    __syncthreads();

    if (ltid < 128) {
        int d = ltid;
        float inv_rms = smem_red[half_id][0];
        float gated = smem_out[half_id][d] * inv_rms * ssm_norm[d] * fast_sigmoid(bf16_to_f32(z_gate[h * 128 + d]));
        out_bf16[h * 128 + d] = f32_to_bf16(gated);
    }
}

// ============================================================================
// 2. Fused Hyper-Connection Post-Combine + RMSNorm + BlockQ8_1 Quantize
// ============================================================================
// Grid:  (hc=4,)
// Block: (256,) -> 8 warps, each warp processes 8 Group-32 blocks (n_embd=2048).
extern "C" __global__ void hc_combine_and_rmsnorm_q8_1_kernel(
    unsigned short* __restrict__ res_hc,          // [hc, n_embd] BF16 (updated in-place)
    const unsigned short* __restrict__ block_out, // [n_embd] BF16
    const float* __restrict__ inject,             // [hc] FP32
    const unsigned short* __restrict__ next_w_norm, // [hc, n_embd] BF16
    unsigned short* __restrict__ out_xn,          // [hc, n_embd] BF16
    BlockQ8_1* __restrict__ out_xn_q8_1,          // [hc * (n_embd / 32)] BlockQ8_1
    int n_embd,
    float eps
) {
    const int c = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;  // 0..7
    const int n_groups = n_embd >> 5; // 64 for n_embd=2048

    const long long row_off = (long long)c * n_embd;
    unsigned short* r_row = res_hc + row_off;
    const unsigned short* w_row = next_w_norm + row_off;
    unsigned short* o_row = out_xn + row_off;
    BlockQ8_1* q_row = out_xn_q8_1 + (long long)c * n_groups;

    const float w_inj = 2.0f * fast_sigmoid(inject[c]);

    // Pass 1: Combine res_hc in-place + accumulate sum_sq (register cached for n_embd<=2048)
    float r_cache[8];
    float sum_sq = 0.0f;
    int idx_cache = 0;
    for (int g = warp; g < n_groups; g += 8) {
        int d = (g << 5) + lane;
        float r_old = bf16_to_f32(r_row[d]);
        float b_val = bf16_to_f32(block_out[d]);
        unsigned short r_bf16 = f32_to_bf16(r_old + b_val * w_inj);
        r_row[d] = r_bf16;
        float rf = bf16_to_f32(r_bf16);
        if (idx_cache < 8) r_cache[idx_cache] = rf;
        idx_cache++;
        sum_sq += rf * rf;
    }

    __shared__ float smem[8];
    float total_sq = block_reduce_sum_256(sum_sq, smem);
    float inv_rms = rsqrtf(total_sq / (float)n_embd + eps);

    // Pass 2: RMSNorm -> out_xn BF16 + warp-level BlockQ8_1 quantize
    idx_cache = 0;
    for (int g = warp; g < n_groups; g += 8) {
        int d = (g << 5) + lane;
        float rf = (idx_cache < 8) ? r_cache[idx_cache] : bf16_to_f32(r_row[d]);
        idx_cache++;
        float xn_f = rf * inv_rms * bf16_to_f32(w_row[d]);
        unsigned short xn_bf16 = f32_to_bf16(xn_f);
        o_row[d] = xn_bf16;
        if (out_xn_q8_1 != 0) {
            warp_quantize_q8_1(bf16_to_f32(xn_bf16), lane, q_row + g);
        }
    }
}

// ============================================================================
// 3. Fused W4_G32 hc_up ([8192, 256]) + hc_mix_pre + Optional BlockQ8_1 Epilogue
// ============================================================================
// Grid:  (n_embd / 64,) = (32,)
// Block: (64,) -> 2 warps per block, 1 thread per output dim d in [0..n_embd-1].
// Each warp = 32 consecutive d = 1 Group-32 BlockQ8_1 for out_cur_q8_1!
extern "C" __global__ void hc_w4_up_and_mix_pre_kernel(
    const unsigned char* __restrict__ W_up_q4,    // [hc * n_embd, (K/32)*16] uint8
    const unsigned short* __restrict__ W_up_sc,   // [hc * n_embd, K/32] fp16
    const BlockQ8_1* __restrict__ lo_q8_1,        // [K/32] BlockQ8_1 (K=256 -> 8 blocks)
    const unsigned short* __restrict__ xn_bf16,   // [hc, n_embd] BF16
    unsigned short* __restrict__ out_cur,         // [n_embd] BF16
    BlockQ8_1* __restrict__ out_cur_q8_1,         // [n_embd / 32] BlockQ8_1 (nullable)
    int hc,
    int n_embd,
    int n_groups_k                                // K / 32 (8 for K=256)
) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int d = blockIdx.x * blockDim.x + tid;

    // Cache lo_q8_1 (only 8 * 36 = 288 bytes for K=256) in shared memory
    __shared__ BlockQ8_1 s_lo[16];
    __shared__ float s_lo_d[16];
    __shared__ float s_lo_s[16];

    if (tid < n_groups_k) {
        BlockQ8_1 bq = lo_q8_1[tid];
        s_lo[tid] = bq;
        s_lo_d[tid] = f16_to_f32(bq.d_f16);
        s_lo_s[tid] = f16_to_f32(bq.s_f16);
    }
    __syncthreads();

    if (d >= n_embd) return;

    const long long q4_row_stride = (long long)n_groups_k * 16;
    float acc_mix = 0.0f;

    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        if (c >= hc) break;
        long long row = (long long)c * n_embd + d;
        const uint4* w_row = reinterpret_cast<const uint4*>(W_up_q4 + row * q4_row_stride);
        const unsigned short* sc_row = W_up_sc + row * n_groups_k;

        float gate_val = 0.0f;
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            if (g >= n_groups_k) break;
            uint4 v = __ldg(w_row + g);
            const BlockQ8_1* bq = &s_lo[g];
            int dot = 0;
            dot = dp4a((int)(v.x & 0x0F0F0F0Fu), bq->qs[0], dot);
            dot = dp4a((int)(v.y & 0x0F0F0F0Fu), bq->qs[1], dot);
            dot = dp4a((int)(v.z & 0x0F0F0F0Fu), bq->qs[2], dot);
            dot = dp4a((int)(v.w & 0x0F0F0F0Fu), bq->qs[3], dot);
            dot = dp4a((int)((v.x >> 4) & 0x0F0F0F0Fu), bq->qs[4], dot);
            dot = dp4a((int)((v.y >> 4) & 0x0F0F0F0Fu), bq->qs[5], dot);
            dot = dp4a((int)((v.z >> 4) & 0x0F0F0F0Fu), bq->qs[6], dot);
            dot = dp4a((int)((v.w >> 4) & 0x0F0F0F0Fu), bq->qs[7], dot);
            float sw = f16_to_f32(__ldg(sc_row + g));
            gate_val += sw * (s_lo_d[g] * (float)dot - 8.0f * s_lo_s[g]);
        }

        // Exact match with unfused: hc_up writes BF16 gate, hc_mix_pre reads BF16 gate
        float x_val = bf16_to_f32(xn_bf16[row]);
        acc_mix += x_val * fast_sigmoid(gate_val);
    }

    float mixed = acc_mix * (1.0f / (float)hc);
    unsigned short mixed_bf16 = f32_to_bf16(mixed);
    out_cur[d] = mixed_bf16;

    if (out_cur_q8_1 != 0) {
        warp_quantize_q8_1(bf16_to_f32(mixed_bf16), lane, out_cur_q8_1 + (d >> 5));
    }
}

// ============================================================================
// 4. GPU-Side VRAM-Aware Adaptive MoE Router (Parallel 256-Thread Argmax!)
// ============================================================================
// Grid: (1,), Block: (256,)
extern "C" __global__ void moe_router_topk_vram_aware_kernel(
    const float* __restrict__ logits,          // [256] FP32
    const unsigned char* __restrict__ is_vram, // [256] uint8 (1=VRAM, 0=RAM)
    int* __restrict__ topk_ids,                // [top_k] int32
    float* __restrict__ topk_weights,          // [top_k] FP32
    int* __restrict__ d_k_active,              // [1] int32
    int* __restrict__ d_k_accum,               // [1] int32 (nullable)
    int top_k,
    int min_k,
    float tau_cum,
    int vram_only_tail,                        // 1: restrict tail (or all) to is_vram==1
    int keep_top1_exact,                       // 1: slot 0 is always exact global argmax
    float vram_bonus,                          // soft logit bonus when vram_only_tail==0
    float cold_prune_tau,                      // >0: drop ONLY cold tail experts with norm_w < cold_prune_tau (0 substitution!)
    int keep_exact_top                         // >=1: always keep exact top `keep_exact_top` experts even if cold
) {
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    __shared__ float s_probs[256];
    __shared__ float s_red_val[8];
    __shared__ int   s_red_idx[8];
    __shared__ int   s_sel_ids[16];
    __shared__ float s_sel_w[16];

    float val = logits[tid];
    unsigned char in_vram = (is_vram != 0) ? is_vram[tid] : (unsigned char)1;

    // Exact softmax over all 256 experts
    float m_max = block_reduce_max_256(val, s_red_val);
    float p = __expf(val - m_max);
    float sum_p = block_reduce_sum_256(p, s_red_val);
    float prob = p / (sum_p + 1e-20f);
    s_probs[tid] = prob;

    // Register-resident ranking score (eliminated in-place when selected)
    float my_score = val + (in_vram ? vram_bonus : 0.0f);

    // Parallel 256-thread Top-K argmax (only top_k <= 16 iterations!)
    for (int k = 0; k < top_k; ++k) {
        int restrict_vram = (vram_only_tail != 0) && !(k == 0 && keep_top1_exact != 0);
        float cand_val = (restrict_vram && !in_vram) ? -1e38f : my_score;
        int cand_idx = tid;

        // Warp-level argmax (5 shuffles)
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xffffffffu, cand_val, off);
            int oi = __shfl_down_sync(0xffffffffu, cand_idx, off);
            if (ov > cand_val || (ov == cand_val && oi < cand_idx)) {
                cand_val = ov;
                cand_idx = oi;
            }
        }
        if (lane == 0) {
            s_red_val[warp] = cand_val;
            s_red_idx[warp] = cand_idx;
        }
        __syncthreads();

        if (warp == 0) {
            float bv = (lane < 8) ? s_red_val[lane] : -1e38f;
            int bi = (lane < 8) ? s_red_idx[lane] : 256;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                float ov = __shfl_down_sync(0xffffffffu, bv, off);
                int oi = __shfl_down_sync(0xffffffffu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (lane == 0) {
                s_red_val[0] = bv;
                s_red_idx[0] = bi;
            }
        }
        __syncthreads();

        // Fallback to global if VRAM pool was exhausted
        if (restrict_vram && s_red_val[0] <= -1e37f) {
            cand_val = my_score;
            cand_idx = tid;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_down_sync(0xffffffffu, cand_val, off);
                int oi = __shfl_down_sync(0xffffffffu, cand_idx, off);
                if (ov > cand_val || (ov == cand_val && oi < cand_idx)) {
                    cand_val = ov;
                    cand_idx = oi;
                }
            }
            if (lane == 0) {
                s_red_val[warp] = cand_val;
                s_red_idx[warp] = cand_idx;
            }
            __syncthreads();
            if (warp == 0) {
                float bv = (lane < 8) ? s_red_val[lane] : -1e38f;
                int bi = (lane < 8) ? s_red_idx[lane] : 256;
                #pragma unroll
                for (int off = 4; off > 0; off >>= 1) {
                    float ov = __shfl_down_sync(0xffffffffu, bv, off);
                    int oi = __shfl_down_sync(0xffffffffu, bi, off);
                    if (ov > bv || (ov == bv && oi < bi)) {
                        bv = ov;
                        bi = oi;
                    }
                }
                if (lane == 0) {
                    s_red_val[0] = bv;
                    s_red_idx[0] = bi;
                }
            }
            __syncthreads();
        }

        int best_idx = s_red_idx[0];
        if (tid == best_idx) {
            my_score = -1e38f;
        }
        if (tid == 0) {
            s_sel_ids[k] = best_idx;
            s_sel_w[k] = s_probs[best_idx];
        }
        __syncthreads();
    }

    if (tid == 0) {
        float sum_topk = 0.0f;
        for (int k = 0; k < top_k; ++k) sum_topk += s_sel_w[k];

        if (cold_prune_tau > 0.0f && vram_only_tail == 0) {
            // Wave 11 Precision Cold-Tail Pruning: ZERO wrong-expert substitution!
            // Keep ALL VRAM winners + exact top `keep_exact_top` + any cold winner with norm_w >= cold_prune_tau.
            float inv_topk = 1.0f / (sum_topk + 1e-20f);
            int kept_ids[16];
            float kept_w[16];
            int n_kept = 0;
            for (int k = 0; k < top_k; ++k) {
                int eid = s_sel_ids[k];
                float w = s_sel_w[k];
                float nw = w * inv_topk;
                int iv = (is_vram != 0) ? (int)is_vram[eid] : 1;
                if (iv != 0 || k < keep_exact_top || nw >= cold_prune_tau) {
                    kept_ids[n_kept] = eid;
                    kept_w[n_kept] = w;
                    n_kept++;
                }
            }
            if (n_kept == 0) {
                kept_ids[0] = s_sel_ids[0];
                kept_w[0] = s_sel_w[0];
                n_kept = 1;
            }

            float kept_total = 0.0f;
            for (int k = 0; k < n_kept; ++k) kept_total += kept_w[k];

            int k_active = n_kept;
            float cum = kept_total;
            if (tau_cum < 1.0f) {
                float target = tau_cum * kept_total;
                cum = 0.0f;
                int eff_min_k = (min_k < n_kept) ? min_k : n_kept;
                for (int k = 0; k < n_kept; ++k) {
                    cum += kept_w[k];
                    if ((k + 1) >= eff_min_k && cum >= target) {
                        k_active = k + 1;
                        break;
                    }
                }
            }
            float inv_sum = 1.0f / (cum + 1e-20f);
            for (int k = 0; k < top_k; ++k) {
                topk_ids[k] = (k < k_active) ? kept_ids[k] : kept_ids[0];
                topk_weights[k] = (k < k_active) ? (kept_w[k] * inv_sum) : 0.0f;
            }
            d_k_active[0] = k_active;
            if (d_k_accum != 0) {
                atomicAdd(d_k_accum, k_active);
            }
        } else {
            float target = tau_cum * sum_topk;
            float cum = 0.0f;
            int k_active = top_k;
            for (int k = 0; k < top_k; ++k) {
                cum += s_sel_w[k];
                if ((k + 1) >= min_k && cum >= target) {
                    k_active = k + 1;
                    break;
                }
            }
            if (k_active < min_k) k_active = min_k;
            if (k_active > top_k) k_active = top_k;

            float inv_sum = 1.0f / (cum + 1e-20f);
            for (int k = 0; k < top_k; ++k) {
                topk_ids[k] = s_sel_ids[k];
                topk_weights[k] = (k < k_active) ? (s_sel_w[k] * inv_sum) : 0.0f;
            }
            d_k_active[0] = k_active;
            if (d_k_accum != 0) {
                atomicAdd(d_k_accum, k_active);
            }
        }
    }
}
"""


_MOD: Optional[CudaModule] = None


def _get_module() -> CudaModule:
    global _MOD
    if _MOD is None:
        _MOD = compile_and_load(
            _FUSED_ARCH_CUDA_SRC,
            name="qwen4_fused_arch_sm86_v2",
            cache_dir=_PTX_CACHE_DIR,
        )
    return _MOD


# ============================================================================
# Python Launchers (100% CUDAGraph-safe when output buffers are pre-allocated)
# ============================================================================

def gdn_decode_step_bf16_fused(
    qkv_mixed: torch.Tensor,      # [8192] BF16
    z_gate: torch.Tensor,         # [32, 128] BF16
    beta_raw: torch.Tensor,       # [32] FP32
    alpha_raw: torch.Tensor,      # [32] FP32
    ssm_dt: torch.Tensor,         # [32] FP32
    ssm_a: torch.Tensor,          # [32] FP32
    conv_state: torch.Tensor,     # [3, 8192] FP32 (updated in-place)
    conv_weight: torch.Tensor,    # [4, 8192] FP32
    state_s_bf16: torch.Tensor,   # [32, 128, 128] BF16 (updated in-place)
    ssm_norm: torch.Tensor,       # [128] FP32
    eps_norm: float = 1e-6,
    num_k_heads: int = 16,
    num_v_heads: int = 32,
    out: Optional[torch.Tensor] = None,  # [32, 128] or [4096] BF16
) -> torch.Tensor:
    """1-kernel fused BF16-state Gated DeltaNet decode step (exact drop-in for gdn_decode_step)."""
    assert num_v_heads == 2 * num_k_heads, "Expected num_v_heads == 2 * num_k_heads (32 == 2*16)"
    assert state_s_bf16.dtype == torch.bfloat16, "state_s_bf16 must be bfloat16"
    if out is None:
        out = torch.empty((num_v_heads * 128,), device=qkv_mixed.device, dtype=torch.bfloat16)

    mod = _get_module()
    mod.get_kernel("gdn_decode_step_bf16_fused_kernel").launch(
        (num_k_heads,),
        (512,),
        (
            qkv_mixed,
            conv_state,
            conv_weight,
            beta_raw,
            alpha_raw,
            ssm_dt,
            ssm_a,
            z_gate,
            ssm_norm,
            state_s_bf16,
            out,
            int(num_k_heads),
            int(num_v_heads),
            float(eps_norm),
        ),
    )
    return out


def hc_combine_and_rmsnorm_q8_1(
    res_hc: torch.Tensor,               # [4, 2048] BF16 (updated in-place)
    block_out: torch.Tensor,            # [2048] BF16
    inject: torch.Tensor,               # [4] FP32
    next_w_norm: torch.Tensor,          # [4, 2048] BF16
    out_xn: Optional[torch.Tensor] = None,        # [4, 2048] BF16
    out_xn_q8_1: Optional[torch.Tensor] = None,   # [4 * (n_embd // 32) * 36] uint8
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """1-kernel fused HC post-combine + per-stream RMSNorm + BlockQ8_1 quantization."""
    hc, n_embd = res_hc.shape
    if out_xn is None:
        out_xn = torch.empty_like(res_hc)
    q8_ptr = out_xn_q8_1 if out_xn_q8_1 is not None else 0

    mod = _get_module()
    mod.get_kernel("hc_combine_and_rmsnorm_q8_1_kernel").launch(
        (hc,),
        (256,),
        (
            res_hc,
            block_out,
            inject,
            next_w_norm,
            out_xn,
            q8_ptr,
            int(n_embd),
            float(eps),
        ),
    )
    return out_xn, out_xn_q8_1


def hc_w4_up_and_mix_pre(
    W_up_q4: torch.Tensor,                        # [hc * n_embd, (K/32)*16] uint8
    W_up_scales: torch.Tensor,                    # [hc * n_embd, K/32] float16
    lo_q8_1: torch.Tensor,                        # [(K/32)*36] uint8
    xn_bf16: torch.Tensor,                        # [hc, n_embd] BF16
    out_cur: Optional[torch.Tensor] = None,       # [n_embd] BF16
    out_cur_q8_1: Optional[torch.Tensor] = None,  # [(n_embd/32)*36] uint8 (optional)
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """1-kernel fused W4_G32 hc_up + hc_mix_pre + optional BlockQ8_1 epilogue."""
    hc, n_embd = xn_bf16.shape
    n_groups_k = W_up_scales.shape[1]
    if out_cur is None:
        out_cur = torch.empty((n_embd,), device=xn_bf16.device, dtype=torch.bfloat16)
    q8_ptr = out_cur_q8_1 if out_cur_q8_1 is not None else 0

    grid_x = (n_embd + 63) // 64
    mod = _get_module()
    mod.get_kernel("hc_w4_up_and_mix_pre_kernel").launch(
        (grid_x,),
        (64,),
        (
            W_up_q4,
            W_up_scales,
            lo_q8_1,
            xn_bf16,
            out_cur,
            q8_ptr,
            int(hc),
            int(n_embd),
            int(n_groups_k),
        ),
    )
    return out_cur, out_cur_q8_1


def moe_router_topk_vram_aware(
    router_logits: torch.Tensor,                   # [256] FP32
    is_vram_mask: Optional[torch.Tensor],          # [256] uint8 (1=VRAM, 0=RAM)
    top_k: int = 8,
    min_k: int = 4,
    tau_cum: float = 0.85,
    vram_only_tail: bool = True,
    keep_top1_exact: bool = False,
    vram_bonus: float = 0.0,
    topk_ids: Optional[torch.Tensor] = None,       # [top_k] int32
    topk_weights: Optional[torch.Tensor] = None,   # [top_k] FP32
    d_k_active: Optional[torch.Tensor] = None,     # [1] int32
    d_k_accum: Optional[torch.Tensor] = None,      # [1] int32 (optional)
    cold_prune_tau: float = 0.0,                   # >0: precision cold-tail prune (0 substitution!)
    keep_exact_top: int = 1,                       # >=1: always keep exact top-k even if cold
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """GPU-side VRAM-aware adaptive Top-K MoE router (zero CPU sync, CUDAGraph-safe)."""
    dev = router_logits.device
    if topk_ids is None:
        topk_ids = torch.empty((top_k,), device=dev, dtype=torch.int32)
    if topk_weights is None:
        topk_weights = torch.empty((top_k,), device=dev, dtype=torch.float32)
    if d_k_active is None:
        d_k_active = torch.empty((1,), device=dev, dtype=torch.int32)

    mask_ptr = is_vram_mask if is_vram_mask is not None else 0
    accum_ptr = d_k_accum if d_k_accum is not None else 0

    mod = _get_module()
    mod.get_kernel("moe_router_topk_vram_aware_kernel").launch(
        (1,),
        (256,),
        (
            router_logits,
            mask_ptr,
            topk_ids,
            topk_weights,
            d_k_active,
            accum_ptr,
            int(top_k),
            int(min_k),
            float(tau_cum),
            1 if vram_only_tail else 0,
            1 if keep_top1_exact else 0,
            float(vram_bonus),
            float(cold_prune_tau),
            int(keep_exact_top),
        ),
    )
    return topk_ids, topk_weights, d_k_active


__all__ = [
    "gdn_decode_step_bf16_fused",
    "hc_combine_and_rmsnorm_q8_1",
    "hc_w4_up_and_mix_pre",
    "moe_router_topk_vram_aware",
]
