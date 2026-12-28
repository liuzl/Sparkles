/*
 * Hyper-Connections (HC), Prefill Quantizers/Epilogues, Token Embeddings, MTP, and Utilities.
 */
#include "qwen4_common.cuh"
#include "kernels_nvfp4_prefill_2term.h"
#include "kernels_fp8_prefill_tc.h"
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <mutex>

namespace qwen4 {

static __global__ void f32_to_bf16_kernel(__nv_bfloat16* __restrict__ dst, const float* __restrict__ src, uint64_t n) {
    const uint64_t i4 = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t n4 = n >> 2;
    if (i4 < n4) {
        const float4 v = ((const float4*)src)[i4];
        const __nv_bfloat162 b0 = __float22bfloat162_rn(make_float2(v.x, v.y));
        const __nv_bfloat162 b1 = __float22bfloat162_rn(make_float2(v.z, v.w));
        ((uint2*)dst)[i4] = make_uint2(*(const uint32_t*)&b0, *(const uint32_t*)&b1);
    } else if (i4 == n4) {
        for (uint64_t j = n4 << 2; j < n; ++j) dst[j] = __float2bfloat16_rn(src[j]);
    }
}

static __global__ void bf16_to_f32_kernel(float* __restrict__ dst, const __nv_bfloat16* __restrict__ src, uint64_t n) {
    const uint64_t i4 = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t n4 = n >> 2;
    if (i4 < n4) {
        const uint2 b = ((const uint2*)src)[i4];
        ((float4*)dst)[i4] = make_float4(bf16x2_lo_f32(b.x), bf16x2_hi_f32(b.x), bf16x2_lo_f32(b.y), bf16x2_hi_f32(b.y));
    } else if (i4 == n4) {
        for (uint64_t j = n4 << 2; j < n; ++j) dst[j] = __bfloat162float(src[j]);
    }
}

static __global__ void f32_to_f16_clamped_kernel(__half* __restrict__ dst, const float* __restrict__ src, uint64_t n) {
    const uint64_t i4 = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t n4 = n >> 2;
    if (i4 < n4) {
        const float4 v = ((const float4*)src)[i4];
        const __half2 h0 = __float22half2_rn(make_float2(fminf(fmaxf(v.x, -65500.0f), 65500.0f),
                                                         fminf(fmaxf(v.y, -65500.0f), 65500.0f)));
        const __half2 h1 = __float22half2_rn(make_float2(fminf(fmaxf(v.z, -65500.0f), 65500.0f),
                                                         fminf(fmaxf(v.w, -65500.0f), 65500.0f)));
        ((uint2*)dst)[i4] = make_uint2(*(const uint32_t*)&h0, *(const uint32_t*)&h1);
    }
}

/* Fast 1-pass FP32-input x BF16-weight skinny GEMM for prefill N <= 8 (hc.inject [4,8192], shared_exp_gate [1,2048]).
 * Eliminates 64 MB f32_to_bf16 conversion + cuBLAS call! Grid = (N, T), Block = 256 (8 warps). */
static __global__ void __launch_bounds__(256) gemm_skinny_bf16_prefill_kernel(
    float* __restrict__ out,
    const __nv_bfloat16* __restrict__ w_data,
    const float* __restrict__ x,
    uint32_t T, uint32_t N, uint32_t K)
{
    const uint32_t r = blockIdx.x;
    const uint32_t t = blockIdx.y;
    if (r >= N || t >= T) return;
    const uint32_t tid = threadIdx.x;
    const __nv_bfloat16* wrow = w_data + (uint64_t)r * K;
    const float* xrow = x + (uint64_t)t * K;
    float acc = 0.0f;
    for (uint32_t k = tid * 8u; k < K; k += 256u * 8u) {
        const uint4 wv = ld_cs_u4(wrow + k);
        acc += bf16_oct_dot(wv, *(const float4*)(xrow + k), *(const float4*)(xrow + k + 4u));
    }
    __shared__ float smem[8];
    const float v = warp_sum(acc);
    if ((tid & 31u) == 0u) smem[tid >> 5] = v;
    __syncthreads();
    if (tid == 0u) {
        float s = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) s += smem[w];
        out[(uint64_t)t * N + r] = s;
    }
}

static __global__ void dequant_fp8_to_bf16_kernel(
    __nv_bfloat16* __restrict__ dst,
    const uint8_t* __restrict__ src,
    const float* __restrict__ row_scales,
    uint32_t row0, uint32_t n_rows, uint32_t K)
{
    const uint64_t idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t total = (uint64_t)n_rows * K;
    if (idx >= total) return;
    const uint32_t lr = (uint32_t)(idx / K);
    const uint32_t k  = (uint32_t)(idx % K);
    const uint32_t r  = row0 + lr;
    const float val = e4m3_to_f32(src[(uint64_t)r * K + k]) * row_scales[r];
    dst[idx] = __float2bfloat16_rn(val);
}

static __global__ void dequant_nvfp4_to_bf16_kernel(
    __nv_bfloat16* __restrict__ dst,
    const uint8_t* __restrict__ q_data,
    const uint8_t* __restrict__ bscales,
    const float* __restrict__ gscale_ptr,
    uint32_t row0, uint32_t n_rows, uint32_t K, uint32_t Kp)
{
    const uint64_t pair_idx = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t half_K = K >> 1;
    const uint64_t total_pairs = (uint64_t)n_rows * half_K;
    if (pair_idx >= total_pairs) return;
    const uint32_t lr = (uint32_t)(pair_idx / half_K);
    const uint32_t k2 = (uint32_t)(pair_idx % half_K);
    const uint32_t r  = row0 + lr;
    const uint32_t k  = k2 << 1;
    const uint64_t J  = Kp >> 4;
    const float g = gscale_ptr[0];
    const float s = e4m3_to_f32(bscales[q4gb10_nvfp4_scale_offset(r, k >> 4, J)]) * g;
    const float2 w = fp4x2_to_f32x2(q_data[(uint64_t)r * (Kp >> 1) + k2]);
    const uint64_t out_off = (uint64_t)lr * K + k;
    dst[out_off + 0u] = __float2bfloat16_rn(w.x * s);
    dst[out_off + 1u] = __float2bfloat16_rn(w.y * s);
}

/* Stage 1: Per-CTA absmax over FP32 tensor X[n] (grid = <=256 CTAs, block = 256) */
static __global__ void tensor_amax_stage1_kernel(
    float* __restrict__ partials,
    const float* __restrict__ x,
    uint64_t n)
{
    float mx = 0.0f;
    const uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    const uint64_t n4 = n >> 2;
    const float4* x4 = (const float4*)x;
    for (uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += stride) {
        const float4 v = x4[i];
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    if (blockIdx.x == 0u && threadIdx.x < (n & 3ull)) {
        mx = fmaxf(mx, fabsf(x[(n4 << 2) + threadIdx.x]));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
    __shared__ float smem[8];
    if ((threadIdx.x & 31u) == 0u) smem[threadIdx.x >> 5] = mx;
    __syncthreads();
    if (threadIdx.x == 0u) {
        float bmx = smem[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) bmx = fmaxf(bmx, smem[w]);
        partials[blockIdx.x] = bmx;
    }
}

/* Stage 2: Finalize global tensor scale = max(amax / denom, 1e-30f) on GPU (1 CTA, 256 threads) */
static __global__ void tensor_amax_finalize_kernel(
    float* __restrict__ scale_out,
    const float* __restrict__ partials,
    uint32_t n_blocks,
    float denom)
{
    float mx = 0.0f;
    for (uint32_t i = threadIdx.x; i < n_blocks; i += 256u) {
        mx = fmaxf(mx, partials[i]);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
    __shared__ float smem[8];
    if ((threadIdx.x & 31u) == 0u) smem[threadIdx.x >> 5] = mx;
    __syncthreads();
    if (threadIdx.x == 0u) {
        float bmx = smem[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) bmx = fmaxf(bmx, smem[w]);
        const float sc = bmx / denom;
        scale_out[0] = (sc > 1e-30f) ? sc : 1.0f;
    }
}

/* Fused 1-pass per-token FP32 -> FP8 E4M3 quantization (1 block per token t, Grid = Tp, Block = 256):
 * Eliminates separate amax kernel + cross-token outlier crushing (token-0 sinks cannot crush other tokens)! */
static __global__ void __launch_bounds__(256) quant_f32_to_fp8_pertoken_kernel(
    uint8_t* __restrict__ dst,
    float* __restrict__ d_scales,
    const float* __restrict__ src,
    uint32_t T, uint32_t Tp, uint32_t K)
{
    const uint32_t t = blockIdx.x;
    if (t >= Tp) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t K4 = K >> 2;
    uint32_t* dst4 = (uint32_t*)(dst + (uint64_t)t * K);
    if (t >= T) {
        for (uint32_t k4 = tid; k4 < K4; k4 += 256u) dst4[k4] = 0u;
        if (tid == 0u) d_scales[t] = 1.0f;
        return;
    }

    const float4* src4 = (const float4*)(src + (uint64_t)t * K);
    __shared__ float smem[8];

    /* Fast register-cached 1-pass path for K = 2048 (2 float4/thr) and K = 4096 (4 float4/thr) -> HALF DRAM reads! */
    if (K == 2048u) {
        const float4 v0 = src4[tid];
        const float4 v1 = src4[tid + 256u];
        float mx = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
        if ((tid & 31u) == 0u) smem[tid >> 5] = mx;
        __syncthreads();
        if (tid == 0u) {
            float bmx = smem[0];
            #pragma unroll
            for (int w = 1; w < 8; ++w) bmx = fmaxf(bmx, smem[w]);
            const float sc = bmx * (1.0f / 448.0f);
            smem[0] = (sc > 1e-30f) ? sc : 1.0f;
            d_scales[t] = smem[0];
        }
        __syncthreads();
        const float inv_s = 1.0f / smem[0];
        dst4[tid]        = (uint32_t)dev_float_to_e4m3_rn(v0.x * inv_s) |
                          ((uint32_t)dev_float_to_e4m3_rn(v0.y * inv_s) << 8) |
                          ((uint32_t)dev_float_to_e4m3_rn(v0.z * inv_s) << 16) |
                          ((uint32_t)dev_float_to_e4m3_rn(v0.w * inv_s) << 24);
        dst4[tid + 256u] = (uint32_t)dev_float_to_e4m3_rn(v1.x * inv_s) |
                          ((uint32_t)dev_float_to_e4m3_rn(v1.y * inv_s) << 8) |
                          ((uint32_t)dev_float_to_e4m3_rn(v1.z * inv_s) << 16) |
                          ((uint32_t)dev_float_to_e4m3_rn(v1.w * inv_s) << 24);
        return;
    }
    if (K == 4096u) {
        const float4 v0 = src4[tid];
        const float4 v1 = src4[tid + 256u];
        const float4 v2 = src4[tid + 512u];
        const float4 v3 = src4[tid + 768u];
        float mx = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v2.x), fabsf(v2.y)), fmaxf(fabsf(v2.z), fabsf(v2.w))));
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v3.x), fabsf(v3.y)), fmaxf(fabsf(v3.z), fabsf(v3.w))));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
        if ((tid & 31u) == 0u) smem[tid >> 5] = mx;
        __syncthreads();
        if (tid == 0u) {
            float bmx = smem[0];
            #pragma unroll
            for (int w = 1; w < 8; ++w) bmx = fmaxf(bmx, smem[w]);
            const float sc = bmx * (1.0f / 448.0f);
            smem[0] = (sc > 1e-30f) ? sc : 1.0f;
            d_scales[t] = smem[0];
        }
        __syncthreads();
        const float inv_s = 1.0f / smem[0];
        dst4[tid]        = (uint32_t)dev_float_to_e4m3_rn(v0.x * inv_s) | ((uint32_t)dev_float_to_e4m3_rn(v0.y * inv_s) << 8) |
                          ((uint32_t)dev_float_to_e4m3_rn(v0.z * inv_s) << 16) | ((uint32_t)dev_float_to_e4m3_rn(v0.w * inv_s) << 24);
        dst4[tid + 256u] = (uint32_t)dev_float_to_e4m3_rn(v1.x * inv_s) | ((uint32_t)dev_float_to_e4m3_rn(v1.y * inv_s) << 8) |
                          ((uint32_t)dev_float_to_e4m3_rn(v1.z * inv_s) << 16) | ((uint32_t)dev_float_to_e4m3_rn(v1.w * inv_s) << 24);
        dst4[tid + 512u] = (uint32_t)dev_float_to_e4m3_rn(v2.x * inv_s) | ((uint32_t)dev_float_to_e4m3_rn(v2.y * inv_s) << 8) |
                          ((uint32_t)dev_float_to_e4m3_rn(v2.z * inv_s) << 16) | ((uint32_t)dev_float_to_e4m3_rn(v2.w * inv_s) << 24);
        dst4[tid + 768u] = (uint32_t)dev_float_to_e4m3_rn(v3.x * inv_s) | ((uint32_t)dev_float_to_e4m3_rn(v3.y * inv_s) << 8) |
                          ((uint32_t)dev_float_to_e4m3_rn(v3.z * inv_s) << 16) | ((uint32_t)dev_float_to_e4m3_rn(v3.w * inv_s) << 24);
        return;
    }

    float mx = 0.0f;
    for (uint32_t k4 = tid; k4 < K4; k4 += 256u) {
        const float4 v = src4[k4];
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
    if ((tid & 31u) == 0u) smem[tid >> 5] = mx;
    __syncthreads();
    if (tid == 0u) {
        float bmx = smem[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) bmx = fmaxf(bmx, smem[w]);
        const float sc = bmx * (1.0f / 448.0f);
        smem[0] = (sc > 1e-30f) ? sc : 1.0f;
        d_scales[t] = smem[0];
    }
    __syncthreads();

    const float inv_s = 1.0f / smem[0];
    for (uint32_t k4 = tid; k4 < K4; k4 += 256u) {
        const float4 v = src4[k4];
        const uint32_t b0 = dev_float_to_e4m3_rn(v.x * inv_s);
        const uint32_t b1 = dev_float_to_e4m3_rn(v.y * inv_s);
        const uint32_t b2 = dev_float_to_e4m3_rn(v.z * inv_s);
        const uint32_t b3 = dev_float_to_e4m3_rn(v.w * inv_s);
        dst4[k4] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }
}

/* Fused 1-pass per-token FP16 -> FP8 E4M3 quantization (2x less DRAM read than FP32! K=4096 fast path) */
static __global__ void __launch_bounds__(256) quant_f16_to_fp8_pertoken_kernel(
    uint8_t* __restrict__ dst,
    float* __restrict__ d_scales,
    const __half* __restrict__ src,
    uint32_t T, uint32_t Tp, uint32_t K)
{
    const uint32_t t = blockIdx.x;
    if (t >= Tp) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t K4 = K >> 2;
    uint32_t* dst4 = (uint32_t*)(dst + (uint64_t)t * K);
    if (t >= T) {
        for (uint32_t k4 = tid; k4 < K4; k4 += 256u) dst4[k4] = 0u;
        if (tid == 0u) d_scales[t] = 1.0f;
        return;
    }

    const uint2* src4 = (const uint2*)(src + (uint64_t)t * K);
    __shared__ float smem[8];

    auto load4 = [&](uint32_t idx) -> float4 {
        const uint2 b = src4[idx];
        const float2 a = __half22float2(*(const __half2*)&b.x);
        const float2 c = __half22float2(*(const __half2*)&b.y);
        return make_float4(a.x, a.y, c.x, c.y);
    };

    if (K == 4096u) {
        const float4 v0 = load4(tid);
        const float4 v1 = load4(tid + 256u);
        const float4 v2 = load4(tid + 512u);
        const float4 v3 = load4(tid + 768u);
        float mx = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v2.x), fabsf(v2.y)), fmaxf(fabsf(v2.z), fabsf(v2.w))));
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v3.x), fabsf(v3.y)), fmaxf(fabsf(v3.z), fabsf(v3.w))));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
        if ((tid & 31u) == 0u) smem[tid >> 5] = mx;
        __syncthreads();
        if (tid == 0u) {
            float bmx = smem[0];
            #pragma unroll
            for (int w = 1; w < 8; ++w) bmx = fmaxf(bmx, smem[w]);
            const float sc = bmx * (1.0f / 448.0f);
            smem[0] = (sc > 1e-30f) ? sc : 1.0f;
            d_scales[t] = smem[0];
        }
        __syncthreads();
        const float inv_s = 1.0f / smem[0];
        dst4[tid]        = (uint32_t)dev_float_to_e4m3_rn(v0.x * inv_s) | ((uint32_t)dev_float_to_e4m3_rn(v0.y * inv_s) << 8) |
                          ((uint32_t)dev_float_to_e4m3_rn(v0.z * inv_s) << 16) | ((uint32_t)dev_float_to_e4m3_rn(v0.w * inv_s) << 24);
        dst4[tid + 256u] = (uint32_t)dev_float_to_e4m3_rn(v1.x * inv_s) | ((uint32_t)dev_float_to_e4m3_rn(v1.y * inv_s) << 8) |
                          ((uint32_t)dev_float_to_e4m3_rn(v1.z * inv_s) << 16) | ((uint32_t)dev_float_to_e4m3_rn(v1.w * inv_s) << 24);
        dst4[tid + 512u] = (uint32_t)dev_float_to_e4m3_rn(v2.x * inv_s) | ((uint32_t)dev_float_to_e4m3_rn(v2.y * inv_s) << 8) |
                          ((uint32_t)dev_float_to_e4m3_rn(v2.z * inv_s) << 16) | ((uint32_t)dev_float_to_e4m3_rn(v2.w * inv_s) << 24);
        dst4[tid + 768u] = (uint32_t)dev_float_to_e4m3_rn(v3.x * inv_s) | ((uint32_t)dev_float_to_e4m3_rn(v3.y * inv_s) << 8) |
                          ((uint32_t)dev_float_to_e4m3_rn(v3.z * inv_s) << 16) | ((uint32_t)dev_float_to_e4m3_rn(v3.w * inv_s) << 24);
        return;
    }

    float mx = 0.0f;
    for (uint32_t k4 = tid; k4 < K4; k4 += 256u) {
        const float4 v = load4(k4);
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
    if ((tid & 31u) == 0u) smem[tid >> 5] = mx;
    __syncthreads();
    if (tid == 0u) {
        float bmx = smem[0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) bmx = fmaxf(bmx, smem[w]);
        const float sc = bmx * (1.0f / 448.0f);
        smem[0] = (sc > 1e-30f) ? sc : 1.0f;
        d_scales[t] = smem[0];
    }
    __syncthreads();
    const float inv_s = 1.0f / smem[0];
    for (uint32_t k4 = tid; k4 < K4; k4 += 256u) {
        const float4 v = load4(k4);
        dst4[k4] = (uint32_t)dev_float_to_e4m3_rn(v.x * inv_s) | ((uint32_t)dev_float_to_e4m3_rn(v.y * inv_s) << 8) |
                  ((uint32_t)dev_float_to_e4m3_rn(v.z * inv_s) << 16) | ((uint32_t)dev_float_to_e4m3_rn(v.w * inv_s) << 24);
    }
}

/* Quantize FP32 X[T, K] -> NVFP4 E2M1 Xq[Tp, Kp/2] + 128x4 swizzled UE4M3 Xsf[Tp * (Kp/16)]
 * 1 thread per 16-element block (t, j). Grid = ((Tp * J + 255) / 256), Block = 256. */
static __global__ void quant_f32_to_nvfp4_pad_kernel(
    uint8_t* __restrict__ dst_q,
    uint8_t* __restrict__ dst_sf,
    const float* __restrict__ src,
    const float* __restrict__ d_gscale,
    uint32_t T, uint32_t Tp, uint32_t K, uint32_t Kp)
{
    const uint64_t blk = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t J = Kp >> 4;
    const uint64_t total_blks = (uint64_t)Tp * J;
    if (blk >= total_blks) return;
    const uint32_t t = (uint32_t)(blk / J);
    const uint32_t j = (uint32_t)(blk % J);
    const uint64_t soff = q4gb10_nvfp4_scale_offset(t, j, J);
    uint8_t* q_out = dst_q + (uint64_t)t * (Kp >> 1) + (uint64_t)j * 8u;

    if (t >= T || (j << 4) >= K) {
        dst_sf[soff] = 0u;
        *(uint2*)q_out = make_uint2(0u, 0u);
        return;
    }

    const float* xp = src + (uint64_t)t * K + ((uint64_t)j << 4);
    const float4 x0 = *(const float4*)(xp + 0u);
    const float4 x1 = *(const float4*)(xp + 4u);
    const float4 x2 = *(const float4*)(xp + 8u);
    const float4 x3 = *(const float4*)(xp + 12u);

    float bmax = fmaxf(fmaxf(fabsf(x0.x), fabsf(x0.y)), fmaxf(fabsf(x0.z), fabsf(x0.w)));
    bmax = fmaxf(bmax, fmaxf(fmaxf(fabsf(x1.x), fabsf(x1.y)), fmaxf(fabsf(x1.z), fabsf(x1.w))));
    bmax = fmaxf(bmax, fmaxf(fmaxf(fabsf(x2.x), fabsf(x2.y)), fmaxf(fabsf(x2.z), fabsf(x2.w))));
    bmax = fmaxf(bmax, fmaxf(fmaxf(fabsf(x3.x), fabsf(x3.y)), fmaxf(fabsf(x3.z), fabsf(x3.w))));

    if (bmax <= 0.0f) {
        dst_sf[soff] = 0u;
        *(uint2*)q_out = make_uint2(0u, 0u);
        return;
    }

    const float g_x = d_gscale[0];
    uint8_t sc = dev_float_to_ue4m3_rn((bmax / 6.0f) / g_x);
    if (sc == 0u) sc = 1u;
    dst_sf[soff] = sc;

    const float inv_gs = 1.0f / (g_x * e4m3_to_f32(sc));
    const uint32_t b0 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(x0.x * inv_gs, x0.y * inv_gs), __NV_E2M1, cudaRoundNearest);
    const uint32_t b1 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(x0.z * inv_gs, x0.w * inv_gs), __NV_E2M1, cudaRoundNearest);
    const uint32_t b2 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(x1.x * inv_gs, x1.y * inv_gs), __NV_E2M1, cudaRoundNearest);
    const uint32_t b3 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(x1.z * inv_gs, x1.w * inv_gs), __NV_E2M1, cudaRoundNearest);
    const uint32_t b4 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(x2.x * inv_gs, x2.y * inv_gs), __NV_E2M1, cudaRoundNearest);
    const uint32_t b5 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(x2.z * inv_gs, x2.w * inv_gs), __NV_E2M1, cudaRoundNearest);
    const uint32_t b6 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(x3.x * inv_gs, x3.y * inv_gs), __NV_E2M1, cudaRoundNearest);
    const uint32_t b7 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(x3.z * inv_gs, x3.w * inv_gs), __NV_E2M1, cudaRoundNearest);
    *(uint2*)q_out = make_uint2(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24),
                                b4 | (b5 << 8) | (b6 << 16) | (b7 << 24));
}

/* Per-row full-dynamic-range NVFP4 -> FP8 E4M3 dequant (4 warps/CTA, 1 warp/row):
 * Computes exact per-row max block scale so EVERY row uses the full [0..448] FP8 range (zero underflow!).
 * Grid = ((n_rows + 3) / 4), Block = 128. */
static __global__ void __launch_bounds__(128) dequant_nvfp4_to_fp8_perrow_kernel(
    uint8_t* __restrict__ dst,
    float* __restrict__ w_row_scales,
    const uint8_t* __restrict__ q_data,
    const uint8_t* __restrict__ bscales,
    const float* __restrict__ w_gscale,
    uint32_t row0, uint32_t n_rows, uint32_t K, uint32_t Kp)
{
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t lr   = blockIdx.x * 4u + warp;
    if (lr >= n_rows) return;
    const uint32_t r     = row0 + lr;
    const uint32_t J_log = K >> 4;
    const uint64_t J     = Kp >> 4;

    float max_bs = 0.0f;
    for (uint32_t j = lane; j < J_log; j += 32u) {
        max_bs = fmaxf(max_bs, e4m3_to_f32(bscales[q4gb10_nvfp4_scale_offset(r, j, J)]));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) max_bs = fmaxf(max_bs, __shfl_xor_sync(0xffffffffu, max_bs, off));

    const float row_sc = (max_bs > 0.0f) ? (max_bs * (6.0f / 448.0f)) : 1.0f;
    const float inv_rs = (max_bs > 0.0f) ? (448.0f / (max_bs * 6.0f)) : 0.0f;
    if (lane == 0u) w_row_scales[lr] = row_sc * w_gscale[0];

    const uint8_t* q_row = q_data + (uint64_t)r * (Kp >> 1);
    uint8_t* dst_row = dst + (uint64_t)lr * K;
    for (uint32_t j = lane; j < J_log; j += 32u) {
        const float sc = e4m3_to_f32(bscales[q4gb10_nvfp4_scale_offset(r, j, J)]) * inv_rs;
        const uint2 q8 = *(const uint2*)(q_row + (uint64_t)j * 8u);
        uint32_t out4[4];
        const uint32_t qw[2] = {q8.x, q8.y};
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            const float2 w0 = fp4x2_to_f32x2((uint8_t)(qw[p]));
            const float2 w1 = fp4x2_to_f32x2((uint8_t)(qw[p] >> 8));
            const float2 w2 = fp4x2_to_f32x2((uint8_t)(qw[p] >> 16));
            const float2 w3 = fp4x2_to_f32x2((uint8_t)(qw[p] >> 24));
            out4[2 * p + 0] = dev_float4_to_e4m3x4_rn(make_float4(w0.x * sc, w0.y * sc, w1.x * sc, w1.y * sc));
            out4[2 * p + 1] = dev_float4_to_e4m3x4_rn(make_float4(w2.x * sc, w2.y * sc, w3.x * sc, w3.y * sc));
        }
        *(uint4*)(dst_row + ((uint64_t)j << 4)) = make_uint4(out4[0], out4[1], out4[2], out4[3]);
    }
}

/* Vectorized float4 post-cuBLASLt scale & unpad epilogue (4x faster than scalar!):
 *   - PER_TOKEN_X == true:  xs = d_x_scale[t] (per-token FP8 activation scale!)
 *   - PER_TOKEN_X == false: xs = d_x_scale[0] (per-tensor NVFP4 activation scale)
 *   - ROW_SCALE == true:    ws = w_scales[r]  (per-row FP8 or W4A8 weight scale!)
 *   - ROW_SCALE == false:   ws = w_scales[0] * extra_mul */
template <bool OUT_IS_BF16, bool ROW_SCALE, bool PER_TOKEN_X = true>
static __global__ void cublaslt_scale_epilogue_kernel(
    float* __restrict__ Y_out,
    const void* __restrict__ raw_in,
    const float* __restrict__ w_scales,
    const float* __restrict__ d_x_scale,
    float extra_mul,
    uint32_t T, uint32_t N, uint32_t N_raw, uint32_t row0, uint32_t N_out_stride)
{
    const uint32_t N4 = N >> 2;
    const uint64_t idx4 = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t total4 = (uint64_t)T * N4;
    if (idx4 >= total4) return;
    const uint32_t t  = (uint32_t)(idx4 / N4);
    const uint32_t r4 = (uint32_t)(idx4 % N4);
    const uint32_t r  = r4 << 2;
    const uint64_t raw_off = (uint64_t)t * N_raw + r;
    float4 v;
    if constexpr (OUT_IS_BF16) {
        const uint2 b = *(const uint2*)(((const __nv_bfloat16*)raw_in) + raw_off);
        v = make_float4(bf16x2_lo_f32(b.x), bf16x2_hi_f32(b.x), bf16x2_lo_f32(b.y), bf16x2_hi_f32(b.y));
    } else {
        v = *(const float4*)(((const float*)raw_in) + raw_off);
    }
    const float xs = PER_TOKEN_X ? d_x_scale[t] : d_x_scale[0];
    float4 res;
    if constexpr (ROW_SCALE) {
        const float4 ws = *(const float4*)(w_scales + r);
        res = make_float4(v.x * ws.x * xs, v.y * ws.y * xs, v.z * ws.z * xs, v.w * ws.w * xs);
    } else {
        const float mul = w_scales[0] * xs * extra_mul;
        res = make_float4(v.x * mul, v.y * mul, v.z * mul, v.w * mul);
    }
    *(float4*)(Y_out + (uint64_t)t * N_out_stride + row0 + r) = res;
}

static __global__ void embed_gather_hc_decode_kernel(
    float* __restrict__ R,
    const __nv_bfloat16* __restrict__ embed,
    const DecodeControl* __restrict__ ctrl,
    uint32_t E, uint32_t hc, uint32_t vocab_size)
{
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= E) return;
    int32_t tok = ctrl->token_id;
    if (tok < 0 || (uint32_t)tok >= vocab_size) tok = 0;
    const float v = __bfloat162float(embed[(uint64_t)(uint32_t)tok * E + d]);
    for (uint32_t s = 0; s < hc; ++s) {
        R[(uint64_t)s * E + d] = v;
    }
}

static __global__ void embed_gather_hc_batch_kernel(
    float* __restrict__ R,
    const __nv_bfloat16* __restrict__ embed,
    const int32_t* __restrict__ tokens,
    uint32_t T, uint32_t E, uint32_t hc, uint32_t vocab_size)
{
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t t = blockIdx.y;
    if (d >= E || t >= T) return;
    int32_t tok = tokens[t];
    if (tok < 0 || (uint32_t)tok >= vocab_size) tok = 0;
    const float v = __bfloat162float(embed[(uint64_t)(uint32_t)tok * E + d]);
    for (uint32_t s = 0; s < hc; ++s) {
        R[((uint64_t)t * hc + s) * E + d] = v;
    }
}

/* Multi-session embed gather reading from device-side BatchDecodeControl (CUDA Graph safe!) */
static __global__ void embed_gather_hc_batch_ctrl_kernel(
    float* __restrict__ R,
    const __nv_bfloat16* __restrict__ embed,
    const BatchDecodeControl* __restrict__ bctrl,
    uint32_t B, uint32_t E, uint32_t hc, uint32_t vocab_size)
{
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t b = blockIdx.y;
    if (d >= E || b >= B) return;
    int32_t tok = bctrl->token_ids[b];
    if (tok < 0 || (uint32_t)tok >= vocab_size) tok = 0;
    const float v = __bfloat162float(embed[(uint64_t)(uint32_t)tok * E + d]);
    for (uint32_t s = 0; s < hc; ++s) {
        R[((uint64_t)b * hc + s) * E + d] = v;
    }
}

static __global__ void scatter_vision_embed_hc_kernel(
    float* __restrict__ R,
    const __nv_bfloat16* __restrict__ vis_emb,
    const uint32_t* __restrict__ dst_rows,
    uint32_t n_rows, uint32_t dst_row_offset, uint32_t src_row_offset,
    uint32_t E, uint32_t hc)
{
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t i = blockIdx.y;
    if (d >= E || i >= n_rows) return;
    const uint32_t row = dst_rows ? dst_rows[i] : (dst_row_offset + i);
    const float v = __bfloat162float(vis_emb[(uint64_t)(src_row_offset + i) * E + d]);
    for (uint32_t s = 0; s < hc; ++s) {
        R[((uint64_t)row * hc + s) * E + d] = v;
    }
}

/* ============================================================================
 * 5. Hyper-Connections (HC) Kernels (128-bit float4 Vectorized + Fused Pack)
 * ============================================================================ */

static __global__ void hc_norm_kernel(
    float* __restrict__ xn,
    const float* __restrict__ R,
    const float* __restrict__ gamma,
    uint32_t E, uint32_t hc, float eps)
{
    const uint32_t s = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint64_t base = ((uint64_t)t * hc + s) * E;
    __shared__ float red[32];

    if (E == 2048u && blockDim.x == 256u) {
        const float4* R4 = (const float4*)(R + base);
        const float4* g4 = (const float4*)(gamma + (uint64_t)s * E);
        float4* x4 = (float4*)(xn + base);
        const float4 v0 = R4[tid];
        const float4 v1 = R4[tid + 256u];
        float ss = fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v0.z, v0.z, v0.w * v0.w)));
        ss = fmaf(v1.x, v1.x, fmaf(v1.y, v1.y, fmaf(v1.z, v1.z, fmaf(v1.w, v1.w, ss))));
        const float inv = rsqrtf(block_sum(ss, red) * (1.0f / 2048.0f) + eps);
        const float4 g0 = g4[tid];
        const float4 g1 = g4[tid + 256u];
        pdl_launch_dependents();
        x4[tid]        = make_float4(v0.x * inv * g0.x, v0.y * inv * g0.y, v0.z * inv * g0.z, v0.w * inv * g0.w);
        x4[tid + 256u] = make_float4(v1.x * inv * g1.x, v1.y * inv * g1.y, v1.z * inv * g1.z, v1.w * inv * g1.w);
    } else if ((E & 3u) == 0u) {
        const uint32_t E4 = E >> 2;
        const float4* R4 = (const float4*)(R + base);
        const float4* g4 = (const float4*)(gamma + (uint64_t)s * E);
        float4* x4 = (float4*)(xn + base);
        float ss = 0.0f;
        for (uint32_t i = tid; i < E4; i += blockDim.x) {
            const float4 v = R4[i];
            ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
        }
        const float inv = rsqrtf(block_sum(ss, red) / (float)E + eps);
        for (uint32_t i = tid; i < E4; i += blockDim.x) {
            const float4 v = R4[i];
            const float4 g = g4[i];
            x4[i] = make_float4(v.x * inv * g.x, v.y * inv * g.y, v.z * inv * g.z, v.w * inv * g.w);
        }
    } else {
        float ss = 0.0f;
        for (uint32_t i = tid; i < E; i += blockDim.x) {
            const float v = R[base + i];
            ss += v * v;
        }
        const float inv = rsqrtf(block_sum(ss, red) / (float)E + eps);
        for (uint32_t i = tid; i < E; i += blockDim.x) {
            xn[base + i] = R[base + i] * inv * gamma[s * E + i];
        }
    }
}

/* Fused HC residual combine + next sub-block grouped RMSNorm (128-bit float4 vectorized!) */
static __global__ void hc_combine_and_norm_kernel(
    float* __restrict__ R,
    float* __restrict__ xn,
    const float* __restrict__ blk,
    const float* __restrict__ inj_logits,
    const float* __restrict__ gamma,
    uint32_t E, uint32_t hc, float eps)
{
    const uint32_t s = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint64_t base = ((uint64_t)t * hc + s) * E;
    const float w_inj = 2.0f * dev_sigmoid(inj_logits[(uint64_t)t * hc + s] / (float)hc);
    __shared__ float red[32];

    if (E == 2048u && blockDim.x == 256u) {
        float4* R4 = (float4*)(R + base);
        const float4* b4 = (const float4*)(blk + (uint64_t)t * E);
        const float4* g4 = (const float4*)(gamma + (uint64_t)s * E);
        float4* x4 = (float4*)(xn + base);
        const float4 rv0 = R4[tid],        bv0 = b4[tid];
        const float4 rv1 = R4[tid + 256u], bv1 = b4[tid + 256u];
        const float4 nv0 = make_float4(fmaf(w_inj, bv0.x, rv0.x), fmaf(w_inj, bv0.y, rv0.y),
                                       fmaf(w_inj, bv0.z, rv0.z), fmaf(w_inj, bv0.w, rv0.w));
        const float4 nv1 = make_float4(fmaf(w_inj, bv1.x, rv1.x), fmaf(w_inj, bv1.y, rv1.y),
                                       fmaf(w_inj, bv1.z, rv1.z), fmaf(w_inj, bv1.w, rv1.w));
        R4[tid]        = nv0;
        R4[tid + 256u] = nv1;
        float ss = fmaf(nv0.x, nv0.x, fmaf(nv0.y, nv0.y, fmaf(nv0.z, nv0.z, nv0.w * nv0.w)));
        ss = fmaf(nv1.x, nv1.x, fmaf(nv1.y, nv1.y, fmaf(nv1.z, nv1.z, fmaf(nv1.w, nv1.w, ss))));
        const float inv = rsqrtf(block_sum(ss, red) * (1.0f / 2048.0f) + eps);
        const float4 g0 = g4[tid];
        const float4 g1 = g4[tid + 256u];
        pdl_launch_dependents();
        x4[tid]        = make_float4(nv0.x * inv * g0.x, nv0.y * inv * g0.y, nv0.z * inv * g0.z, nv0.w * inv * g0.w);
        x4[tid + 256u] = make_float4(nv1.x * inv * g1.x, nv1.y * inv * g1.y, nv1.z * inv * g1.z, nv1.w * inv * g1.w);
    } else if ((E & 3u) == 0u) {
        const uint32_t E4 = E >> 2;
        float4* R4 = (float4*)(R + base);
        const float4* b4 = (const float4*)(blk + (uint64_t)t * E);
        const float4* g4 = (const float4*)(gamma + (uint64_t)s * E);
        float4* x4 = (float4*)(xn + base);
        float ss = 0.0f;
        for (uint32_t i = tid; i < E4; i += blockDim.x) {
            const float4 rv = R4[i];
            const float4 bv = b4[i];
            const float4 nv = make_float4(fmaf(w_inj, bv.x, rv.x), fmaf(w_inj, bv.y, rv.y),
                                          fmaf(w_inj, bv.z, rv.z), fmaf(w_inj, bv.w, rv.w));
            R4[i] = nv;
            ss = fmaf(nv.x, nv.x, fmaf(nv.y, nv.y, fmaf(nv.z, nv.z, fmaf(nv.w, nv.w, ss))));
        }
        const float inv = rsqrtf(block_sum(ss, red) / (float)E + eps);
        for (uint32_t i = tid; i < E4; i += blockDim.x) {
            const float4 nv = R4[i];
            const float4 g = g4[i];
            x4[i] = make_float4(nv.x * inv * g.x, nv.y * inv * g.y, nv.z * inv * g.z, nv.w * inv * g.w);
        }
    } else {
        float ss = 0.0f;
        for (uint32_t i = tid; i < E; i += blockDim.x) {
            const float v = R[base + i] + w_inj * blk[(uint64_t)t * E + i];
            R[base + i] = v;
            ss += v * v;
        }
        const float inv = rsqrtf(block_sum(ss, red) / (float)E + eps);
        for (uint32_t i = tid; i < E; i += blockDim.x) {
            xn[base + i] = R[base + i] * inv * gamma[s * E + i];
        }
    }
}

static __device__ __forceinline__ bool steer_resolve_active(
    const SteerLaunchCtx& sc, uint32_t t, uint32_t E,
    const __nv_bfloat16*& d_base_out, uint32_t& rank_out,
    float& proj_out, float& add_out)
{
    if (!sc.bank || !sc.slot_cfg) return false;
    uint32_t slot = sc.fixed_slot;
    if (sc.slot_ids != nullptr) {
        const uint32_t idx = (sc.slot_mod > 0u) ? (t % sc.slot_mod) : t;
        slot = sc.slot_ids[idx];
    } else if (sc.slot_mod > 0u) {
        slot = t % sc.slot_mod;
    }
    const SlotSteerCfg cfg = sc.slot_cfg[slot];
    if ((cfg.flags & 1u) == 0u || cfg.vector_id < 0) return false;
    const uint32_t vid = (uint32_t)cfg.vector_id;
    if (vid >= sc.bank->num_vecs) return false;
    if (cfg.proj_scale == 0.0f && cfg.add_scale == 0.0f) return false;

    const DeviceSteerVecDesc& vd = sc.bank->vecs[vid];
    if (vd.rank == 0u || vd.rank > STEER_MAX_RANK || vd.hidden_size != E) return false;
    const uint64_t lmask = sc.is_attn ? vd.attn_layer_mask : vd.ffn_layer_mask;
    const uint64_t lbit  = 1ull << sc.layer;
    if ((lmask & lbit) == 0ull) return false;
    const __nv_bfloat16* payload = sc.is_attn ? vd.attn_data : vd.ffn_data;
    if (!payload) return false;

    const uint32_t lidx = (uint32_t)__popcll(lmask & (lbit - 1ull));
    d_base_out = payload + (uint64_t)lidx * vd.rank * vd.hidden_size;
    rank_out   = vd.rank;
    proj_out   = cfg.proj_scale;
    add_out    = cfg.add_scale;
    return true;
}

static __device__ __forceinline__ void steer_fma_bf16x8(
    float4& y0, float4& y1, uint4 d_u4, float coeff)
{
    y0.x = fmaf(coeff, bf16x2_lo_f32(d_u4.x), y0.x);
    y0.y = fmaf(coeff, bf16x2_hi_f32(d_u4.x), y0.y);
    y0.z = fmaf(coeff, bf16x2_lo_f32(d_u4.y), y0.z);
    y0.w = fmaf(coeff, bf16x2_hi_f32(d_u4.y), y0.w);
    y1.x = fmaf(coeff, bf16x2_lo_f32(d_u4.z), y1.x);
    y1.y = fmaf(coeff, bf16x2_hi_f32(d_u4.z), y1.y);
    y1.z = fmaf(coeff, bf16x2_lo_f32(d_u4.w), y1.z);
    y1.w = fmaf(coeff, bf16x2_hi_f32(d_u4.w), y1.w);
}

static __device__ __forceinline__ void steer_apply_2048_inreg(
    float4& y0, float4& y1,
    const __nv_bfloat16* d_base, uint32_t rank,
    float proj_scale, float add_scale,
    uint32_t tid, float s_dot[4][8])
{
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t col8 = tid * 8u;

    if (rank == 1u) {
        const uint4 d_u4 = __ldg((const uint4*)(d_base + col8));
        const float p = warp_sum(bf16_oct_dot(d_u4, y0, y1));
        if (lane == 0u) s_dot[0][warp] = p;
        __syncthreads();
        const float dot = s_dot[0][0] + s_dot[0][1] + s_dot[0][2] + s_dot[0][3]
                        + s_dot[0][4] + s_dot[0][5] + s_dot[0][6] + s_dot[0][7];
        const float coeff = add_scale - proj_scale * dot;
        steer_fma_bf16x8(y0, y1, d_u4, coeff);
    } else {
        #pragma unroll 1
        for (uint32_t r = 0u; r < rank; ++r) {
            const uint4 d_u4 = __ldg((const uint4*)(d_base + (uint64_t)r * 2048ull + col8));
            const float p = warp_sum(bf16_oct_dot(d_u4, y0, y1));
            if (lane == 0u) s_dot[r][warp] = p;
        }
        __syncthreads();
        #pragma unroll 1
        for (uint32_t r = 0u; r < rank; ++r) {
            const float dot = s_dot[r][0] + s_dot[r][1] + s_dot[r][2] + s_dot[r][3]
                            + s_dot[r][4] + s_dot[r][5] + s_dot[r][6] + s_dot[r][7];
            const float coeff = add_scale - proj_scale * dot;
            const uint4 d_u4 = __ldg((const uint4*)(d_base + (uint64_t)r * 2048ull + col8));
            steer_fma_bf16x8(y0, y1, d_u4, coeff);
        }
    }
}

/* Fused Post-FFN Activation Steering + Grouped HC RMSNorm (zero extra launches on L1..L38).
 * Inactive slots execute the exact bit-identical reduction path as hc_norm_kernel! */
static __global__ void __launch_bounds__(256) hc_norm_steer_kernel(
    float* __restrict__ xn,
    float* __restrict__ R,
    const float* __restrict__ gamma,
    uint32_t E, uint32_t hc, float eps,
    SteerLaunchCtx sc)
{
    const uint32_t s   = blockIdx.x;
    const uint32_t t   = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint64_t base = ((uint64_t)t * hc + s) * E;
    __shared__ float red[32];
    __shared__ float s_dot[4][8];
    __shared__ float s_coeff[STEER_MAX_RANK];

    const __nv_bfloat16* d_base = nullptr;
    uint32_t rank = 0u;
    float proj_scale = 0.0f, add_scale = 0.0f;
    const bool active = steer_resolve_active(sc, t, E, d_base, rank, proj_scale, add_scale);

    if (E == 2048u && blockDim.x == 256u) {
        float4* R4 = (float4*)(R + base);
        const float4* g4 = (const float4*)(gamma + (uint64_t)s * E);
        float4* x4 = (float4*)(xn + base);
        if (!active) {
            const float4 v0 = R4[tid];
            const float4 v1 = R4[tid + 256u];
            float ss = fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v0.z, v0.z, v0.w * v0.w)));
            ss = fmaf(v1.x, v1.x, fmaf(v1.y, v1.y, fmaf(v1.z, v1.z, fmaf(v1.w, v1.w, ss))));
            const float inv = rsqrtf(block_sum(ss, red) * (1.0f / 2048.0f) + eps);
            const float4 g0 = g4[tid];
            const float4 g1 = g4[tid + 256u];
            pdl_launch_dependents();
            x4[tid]        = make_float4(v0.x * inv * g0.x, v0.y * inv * g0.y, v0.z * inv * g0.z, v0.w * inv * g0.w);
            x4[tid + 256u] = make_float4(v1.x * inv * g1.x, v1.y * inv * g1.y, v1.z * inv * g1.z, v1.w * inv * g1.w);
        } else {
            const uint32_t i0 = tid * 2u;
            const uint32_t i1 = i0 + 1u;
            float4 v0 = R4[i0];
            float4 v1 = R4[i1];
            steer_apply_2048_inreg(v0, v1, d_base, rank, proj_scale, add_scale, tid, s_dot);
            R4[i0] = v0;
            R4[i1] = v1;
            float ss = fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v0.z, v0.z, v0.w * v0.w)));
            ss = fmaf(v1.x, v1.x, fmaf(v1.y, v1.y, fmaf(v1.z, v1.z, fmaf(v1.w, v1.w, ss))));
            const float inv = rsqrtf(block_sum(ss, red) * (1.0f / 2048.0f) + eps);
            const float4 g0 = g4[i0];
            const float4 g1 = g4[i1];
            pdl_launch_dependents();
            x4[i0] = make_float4(v0.x * inv * g0.x, v0.y * inv * g0.y, v0.z * inv * g0.z, v0.w * inv * g0.w);
            x4[i1] = make_float4(v1.x * inv * g1.x, v1.y * inv * g1.y, v1.z * inv * g1.z, v1.w * inv * g1.w);
        }
    } else if ((E & 7u) == 0u) {
        const uint32_t E4 = E >> 2;
        const uint32_t E8 = E >> 3;
        float4* R4 = (float4*)(R + base);
        const float4* g4 = (const float4*)(gamma + (uint64_t)s * E);
        float4* x4 = (float4*)(xn + base);
        if (active) {
            const uint32_t warp = tid >> 5;
            const uint32_t lane = tid & 31u;
            #pragma unroll 1
            for (uint32_t r = 0u; r < rank; ++r) {
                float p = 0.0f;
                const __nv_bfloat16* drow = d_base + (uint64_t)r * E;
                for (uint32_t c8 = tid; c8 < E8; c8 += blockDim.x) {
                    const uint4 d_u4 = __ldg((const uint4*)(drow + (uint64_t)c8 * 8u));
                    p += bf16_oct_dot(d_u4, R4[c8 * 2u], R4[c8 * 2u + 1u]);
                }
                p = warp_sum(p);
                if (lane == 0u) s_dot[r][warp] = p;
            }
            __syncthreads();
            const uint32_t nwarps = blockDim.x >> 5;
            if (tid < rank) {
                float dot = 0.0f;
                for (uint32_t w = 0u; w < nwarps; ++w) dot += s_dot[tid][w];
                s_coeff[tid] = add_scale - proj_scale * dot;
            }
            __syncthreads();
            for (uint32_t c8 = tid; c8 < E8; c8 += blockDim.x) {
                float4 y0 = R4[c8 * 2u];
                float4 y1 = R4[c8 * 2u + 1u];
                #pragma unroll 1
                for (uint32_t r = 0u; r < rank; ++r) {
                    const uint4 d_u4 = __ldg((const uint4*)(d_base + (uint64_t)r * E + (uint64_t)c8 * 8u));
                    steer_fma_bf16x8(y0, y1, d_u4, s_coeff[r]);
                }
                R4[c8 * 2u]      = y0;
                R4[c8 * 2u + 1u] = y1;
            }
            __syncthreads();
        }
        float ss = 0.0f;
        for (uint32_t i = tid; i < E4; i += blockDim.x) {
            const float4 v = R4[i];
            ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
        }
        const float inv = rsqrtf(block_sum(ss, red) / (float)E + eps);
        for (uint32_t i = tid; i < E4; i += blockDim.x) {
            const float4 v = R4[i];
            const float4 g = g4[i];
            x4[i] = make_float4(v.x * inv * g.x, v.y * inv * g.y, v.z * inv * g.z, v.w * inv * g.w);
        }
    }
}

/* Fused Post-Attn Activation Steering + HC Residual Combine + Grouped RMSNorm.
 * Inactive slots execute the exact bit-identical path as hc_combine_and_norm_kernel! */
static __global__ void __launch_bounds__(256) hc_combine_and_norm_steer_kernel(
    float* __restrict__ R,
    float* __restrict__ xn,
    const float* __restrict__ blk,
    const float* __restrict__ inj_logits,
    const float* __restrict__ gamma,
    uint32_t E, uint32_t hc, float eps,
    SteerLaunchCtx sc)
{
    const uint32_t s   = blockIdx.x;
    const uint32_t t   = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint64_t base = ((uint64_t)t * hc + s) * E;
    const float w_inj = 2.0f * dev_sigmoid(inj_logits[(uint64_t)t * hc + s] / (float)hc);
    __shared__ float red[32];
    __shared__ float s_dot[4][8];
    __shared__ float s_coeff[STEER_MAX_RANK];

    const __nv_bfloat16* d_base = nullptr;
    uint32_t rank = 0u;
    float proj_scale = 0.0f, add_scale = 0.0f;
    const bool active = steer_resolve_active(sc, t, E, d_base, rank, proj_scale, add_scale);

    if (E == 2048u && blockDim.x == 256u) {
        float4* R4 = (float4*)(R + base);
        const float4* b4 = (const float4*)(blk + (uint64_t)t * E);
        const float4* g4 = (const float4*)(gamma + (uint64_t)s * E);
        float4* x4 = (float4*)(xn + base);
        if (!active) {
            const float4 rv0 = R4[tid],        bv0 = b4[tid];
            const float4 rv1 = R4[tid + 256u], bv1 = b4[tid + 256u];
            const float4 nv0 = make_float4(fmaf(w_inj, bv0.x, rv0.x), fmaf(w_inj, bv0.y, rv0.y),
                                           fmaf(w_inj, bv0.z, rv0.z), fmaf(w_inj, bv0.w, rv0.w));
            const float4 nv1 = make_float4(fmaf(w_inj, bv1.x, rv1.x), fmaf(w_inj, bv1.y, rv1.y),
                                           fmaf(w_inj, bv1.z, rv1.z), fmaf(w_inj, bv1.w, rv1.w));
            R4[tid]        = nv0;
            R4[tid + 256u] = nv1;
            float ss = fmaf(nv0.x, nv0.x, fmaf(nv0.y, nv0.y, fmaf(nv0.z, nv0.z, nv0.w * nv0.w)));
            ss = fmaf(nv1.x, nv1.x, fmaf(nv1.y, nv1.y, fmaf(nv1.z, nv1.z, fmaf(nv1.w, nv1.w, ss))));
            const float inv = rsqrtf(block_sum(ss, red) * (1.0f / 2048.0f) + eps);
            const float4 g0 = g4[tid];
            const float4 g1 = g4[tid + 256u];
            pdl_launch_dependents();
            x4[tid]        = make_float4(nv0.x * inv * g0.x, nv0.y * inv * g0.y, nv0.z * inv * g0.z, nv0.w * inv * g0.w);
            x4[tid + 256u] = make_float4(nv1.x * inv * g1.x, nv1.y * inv * g1.y, nv1.z * inv * g1.z, nv1.w * inv * g1.w);
        } else {
            const uint32_t i0 = tid * 2u;
            const uint32_t i1 = i0 + 1u;
            float4 bv0 = b4[i0];
            float4 bv1 = b4[i1];
            steer_apply_2048_inreg(bv0, bv1, d_base, rank, proj_scale, add_scale, tid, s_dot);
            const float4 rv0 = R4[i0];
            const float4 rv1 = R4[i1];
            const float4 nv0 = make_float4(fmaf(w_inj, bv0.x, rv0.x), fmaf(w_inj, bv0.y, rv0.y),
                                           fmaf(w_inj, bv0.z, rv0.z), fmaf(w_inj, bv0.w, rv0.w));
            const float4 nv1 = make_float4(fmaf(w_inj, bv1.x, rv1.x), fmaf(w_inj, bv1.y, rv1.y),
                                           fmaf(w_inj, bv1.z, rv1.z), fmaf(w_inj, bv1.w, rv1.w));
            R4[i0] = nv0;
            R4[i1] = nv1;
            float ss = fmaf(nv0.x, nv0.x, fmaf(nv0.y, nv0.y, fmaf(nv0.z, nv0.z, nv0.w * nv0.w)));
            ss = fmaf(nv1.x, nv1.x, fmaf(nv1.y, nv1.y, fmaf(nv1.z, nv1.z, fmaf(nv1.w, nv1.w, ss))));
            const float inv = rsqrtf(block_sum(ss, red) * (1.0f / 2048.0f) + eps);
            const float4 g0 = g4[i0];
            const float4 g1 = g4[i1];
            pdl_launch_dependents();
            x4[i0] = make_float4(nv0.x * inv * g0.x, nv0.y * inv * g0.y, nv0.z * inv * g0.z, nv0.w * inv * g0.w);
            x4[i1] = make_float4(nv1.x * inv * g1.x, nv1.y * inv * g1.y, nv1.z * inv * g1.z, nv1.w * inv * g1.w);
        }
    } else if ((E & 7u) == 0u) {
        const uint32_t E4 = E >> 2;
        const uint32_t E8 = E >> 3;
        float4* R4 = (float4*)(R + base);
        const float4* b4 = (const float4*)(blk + (uint64_t)t * E);
        const float4* g4 = (const float4*)(gamma + (uint64_t)s * E);
        float4* x4 = (float4*)(xn + base);
        if (active) {
            const uint32_t warp = tid >> 5;
            const uint32_t lane = tid & 31u;
            #pragma unroll 1
            for (uint32_t r = 0u; r < rank; ++r) {
                float p = 0.0f;
                const __nv_bfloat16* drow = d_base + (uint64_t)r * E;
                for (uint32_t c8 = tid; c8 < E8; c8 += blockDim.x) {
                    const uint4 d_u4 = __ldg((const uint4*)(drow + (uint64_t)c8 * 8u));
                    p += bf16_oct_dot(d_u4, b4[c8 * 2u], b4[c8 * 2u + 1u]);
                }
                p = warp_sum(p);
                if (lane == 0u) s_dot[r][warp] = p;
            }
            __syncthreads();
            const uint32_t nwarps = blockDim.x >> 5;
            if (tid < rank) {
                float dot = 0.0f;
                for (uint32_t w = 0u; w < nwarps; ++w) dot += s_dot[tid][w];
                s_coeff[tid] = add_scale - proj_scale * dot;
            }
            __syncthreads();
        }
        float ss = 0.0f;
        if (!active) {
            for (uint32_t i = tid; i < E4; i += blockDim.x) {
                const float4 rv = R4[i];
                const float4 bv = b4[i];
                const float4 nv = make_float4(fmaf(w_inj, bv.x, rv.x), fmaf(w_inj, bv.y, rv.y),
                                              fmaf(w_inj, bv.z, rv.z), fmaf(w_inj, bv.w, rv.w));
                R4[i] = nv;
                ss = fmaf(nv.x, nv.x, fmaf(nv.y, nv.y, fmaf(nv.z, nv.z, fmaf(nv.w, nv.w, ss))));
            }
        } else {
            for (uint32_t c8 = tid; c8 < E8; c8 += blockDim.x) {
                float4 bv0 = b4[c8 * 2u];
                float4 bv1 = b4[c8 * 2u + 1u];
                #pragma unroll 1
                for (uint32_t r = 0u; r < rank; ++r) {
                    const uint4 d_u4 = __ldg((const uint4*)(d_base + (uint64_t)r * E + (uint64_t)c8 * 8u));
                    steer_fma_bf16x8(bv0, bv1, d_u4, s_coeff[r]);
                }
                const float4 rv0 = R4[c8 * 2u];
                const float4 rv1 = R4[c8 * 2u + 1u];
                const float4 nv0 = make_float4(fmaf(w_inj, bv0.x, rv0.x), fmaf(w_inj, bv0.y, rv0.y),
                                               fmaf(w_inj, bv0.z, rv0.z), fmaf(w_inj, bv0.w, rv0.w));
                const float4 nv1 = make_float4(fmaf(w_inj, bv1.x, rv1.x), fmaf(w_inj, bv1.y, rv1.y),
                                               fmaf(w_inj, bv1.z, rv1.z), fmaf(w_inj, bv1.w, rv1.w));
                R4[c8 * 2u]      = nv0;
                R4[c8 * 2u + 1u] = nv1;
                ss = fmaf(nv0.x, nv0.x, fmaf(nv0.y, nv0.y, fmaf(nv0.z, nv0.z, fmaf(nv0.w, nv0.w, ss))));
                ss = fmaf(nv1.x, nv1.x, fmaf(nv1.y, nv1.y, fmaf(nv1.z, nv1.z, fmaf(nv1.w, nv1.w, ss))));
            }
        }
        const float inv = rsqrtf(block_sum(ss, red) / (float)E + eps);
        for (uint32_t i = tid; i < E4; i += blockDim.x) {
            const float4 nv = R4[i];
            const float4 g  = g4[i];
            x4[i] = make_float4(nv.x * inv * g.x, nv.y * inv * g.y, nv.z * inv * g.z, nv.w * inv * g.w);
        }
    }
}

/* Standalone in-place Activation Steering on HC residual streams R[T, hc, E] (FP32 or BF16).
 * Used for boundary layers (L0 before PLE, L39 before taps/final_hc), steered prefill (decode_only=false),
 * and direct unit parity tests. Inactive slots return immediately with 0 memory writes! */
template <bool R_BF16>
static __global__ void __launch_bounds__(256) steer_apply_hc_kernel(
    void* __restrict__ R_ptr,
    uint32_t E, uint32_t hc,
    SteerLaunchCtx sc)
{
    const uint32_t s   = blockIdx.x;
    const uint32_t t   = blockIdx.y;
    const uint32_t tid = threadIdx.x;

    const __nv_bfloat16* d_base = nullptr;
    uint32_t rank = 0u;
    float proj_scale = 0.0f, add_scale = 0.0f;
    if (!steer_resolve_active(sc, t, E, d_base, rank, proj_scale, add_scale)) {
        return;
    }

    const uint64_t base = ((uint64_t)t * hc + s) * E;
    __shared__ float s_dot[4][8];
    __shared__ float s_coeff[STEER_MAX_RANK];

    auto pack_bf16x8 = [](float4 a, float4 b) -> uint4 {
        const __nv_bfloat162_raw a0 = __float22bfloat162_rn(make_float2(a.x, a.y));
        const __nv_bfloat162_raw a1 = __float22bfloat162_rn(make_float2(a.z, a.w));
        const __nv_bfloat162_raw b0 = __float22bfloat162_rn(make_float2(b.x, b.y));
        const __nv_bfloat162_raw b1 = __float22bfloat162_rn(make_float2(b.z, b.w));
        return make_uint4((uint32_t)a0.x | ((uint32_t)a0.y << 16),
                          (uint32_t)a1.x | ((uint32_t)a1.y << 16),
                          (uint32_t)b0.x | ((uint32_t)b0.y << 16),
                          (uint32_t)b1.x | ((uint32_t)b1.y << 16));
    };

    if (E == 2048u && blockDim.x == 256u) {
        float4 y0, y1;
        if constexpr (R_BF16) {
            const uint4 u = ((const uint4*)((const __nv_bfloat16*)R_ptr + base))[tid];
            y0 = make_float4(bf16x2_lo_f32(u.x), bf16x2_hi_f32(u.x), bf16x2_lo_f32(u.y), bf16x2_hi_f32(u.y));
            y1 = make_float4(bf16x2_lo_f32(u.z), bf16x2_hi_f32(u.z), bf16x2_lo_f32(u.w), bf16x2_hi_f32(u.w));
        } else {
            const float4* R4 = (const float4*)((const float*)R_ptr + base);
            y0 = R4[tid * 2u];
            y1 = R4[tid * 2u + 1u];
        }
        steer_apply_2048_inreg(y0, y1, d_base, rank, proj_scale, add_scale, tid, s_dot);
        if constexpr (R_BF16) {
            ((uint4*)((__nv_bfloat16*)R_ptr + base))[tid] = pack_bf16x8(y0, y1);
        } else {
            float4* R4 = (float4*)((float*)R_ptr + base);
            R4[tid * 2u]      = y0;
            R4[tid * 2u + 1u] = y1;
        }
    } else if ((E & 7u) == 0u) {
        const uint32_t E8   = E >> 3;
        const uint32_t warp = tid >> 5;
        const uint32_t lane = tid & 31u;
        #pragma unroll 1
        for (uint32_t r = 0u; r < rank; ++r) {
            float p = 0.0f;
            const __nv_bfloat16* drow = d_base + (uint64_t)r * E;
            for (uint32_t c8 = tid; c8 < E8; c8 += blockDim.x) {
                float4 y0, y1;
                if constexpr (R_BF16) {
                    const uint4 u = ((const uint4*)((const __nv_bfloat16*)R_ptr + base))[c8];
                    y0 = make_float4(bf16x2_lo_f32(u.x), bf16x2_hi_f32(u.x), bf16x2_lo_f32(u.y), bf16x2_hi_f32(u.y));
                    y1 = make_float4(bf16x2_lo_f32(u.z), bf16x2_hi_f32(u.z), bf16x2_lo_f32(u.w), bf16x2_hi_f32(u.w));
                } else {
                    const float4* R4 = (const float4*)((const float*)R_ptr + base);
                    y0 = R4[c8 * 2u];
                    y1 = R4[c8 * 2u + 1u];
                }
                const uint4 d_u4 = __ldg((const uint4*)(drow + (uint64_t)c8 * 8u));
                p += bf16_oct_dot(d_u4, y0, y1);
            }
            p = warp_sum(p);
            if (lane == 0u) s_dot[r][warp] = p;
        }
        __syncthreads();
        const uint32_t nwarps = blockDim.x >> 5;
        if (tid < rank) {
            float dot = 0.0f;
            for (uint32_t w = 0u; w < nwarps; ++w) dot += s_dot[tid][w];
            s_coeff[tid] = add_scale - proj_scale * dot;
        }
        __syncthreads();
        for (uint32_t c8 = tid; c8 < E8; c8 += blockDim.x) {
            float4 y0, y1;
            if constexpr (R_BF16) {
                const uint4 u = ((const uint4*)((const __nv_bfloat16*)R_ptr + base))[c8];
                y0 = make_float4(bf16x2_lo_f32(u.x), bf16x2_hi_f32(u.x), bf16x2_lo_f32(u.y), bf16x2_hi_f32(u.y));
                y1 = make_float4(bf16x2_lo_f32(u.z), bf16x2_hi_f32(u.z), bf16x2_lo_f32(u.w), bf16x2_hi_f32(u.w));
            } else {
                const float4* R4 = (const float4*)((const float*)R_ptr + base);
                y0 = R4[c8 * 2u];
                y1 = R4[c8 * 2u + 1u];
            }
            #pragma unroll 1
            for (uint32_t r = 0u; r < rank; ++r) {
                const uint4 d_u4 = __ldg((const uint4*)(d_base + (uint64_t)r * E + (uint64_t)c8 * 8u));
                steer_fma_bf16x8(y0, y1, d_u4, s_coeff[r]);
            }
            if constexpr (R_BF16) {
                ((uint4*)((__nv_bfloat16*)R_ptr + base))[c8] = pack_bf16x8(y0, y1);
            } else {
                float4* R4 = (float4*)((float*)R_ptr + base);
                R4[c8 * 2u]      = y0;
                R4[c8 * 2u + 1u] = y1;
            }
        }
    }
}

static __global__ void hc_lo_act_kernel(float* __restrict__ lo, uint64_t n, uint32_t hc) {
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        lo[i] = dev_silu(lo[i] / (float)hc);
    }
}

/* Fused HC Down raw cuBLASLt scale + silu(v/hc) + per-token FP8 quant (rank <= 256, multiple of 16):
 * Replaces cublaslt_scale_epilogue + hc_lo_act + quant_f32_to_fp8_pertoken in ONE launch!
 * Grid = Tp, Block = 128 (exact 1 elem/thread for rank=128). */
#if !SPARKLES_HAS_L2_CACHE_HINT
static __device__ __forceinline__ void hc_st_cs_u4(void* ptr, uint4 v) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};" :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
#endif

static __device__ __forceinline__ void hc_st_cs_f4(void* ptr, float4 v) {
    asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}

/* Fast hardware MUFU.TANH sigmoid: 0.5 + 0.5 * tanh.approx(0.5 * x) (max abs err 3.8e-6 vs exact FP32). */
static __device__ __forceinline__ float hc_fast_sigmoid_tanh(float x) {
    float t;
    asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(x * 0.5f));
    return fmaf(0.5f, t, 0.5f);
}

static __device__ __forceinline__ uint64_t hc_l2_evict_last_policy() {
    unsigned long long pol = 0;
#if SPARKLES_HAS_L2_CACHE_HINT
    asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
#endif
    return (uint64_t)pol;
}

static __device__ __forceinline__ void hc_st_evict_first_256b_u8(void* ptr, uint64_t pol, uint4 lo, uint4 hi) {
#if SPARKLES_HAS_L2_CACHE_HINT
    asm volatile("st.global.L1::no_allocate.L2::cache_hint.v8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8}, %9;"
                 :: "l"(ptr), "r"(lo.x), "r"(lo.y), "r"(lo.z), "r"(lo.w),
                    "r"(hi.x), "r"(hi.y), "r"(hi.z), "r"(hi.w), "l"(pol) : "memory");
#else
    (void)pol;
    hc_st_cs_u4(ptr, lo);
    hc_st_cs_u4((uint4*)ptr + 1, hi);
#endif
}

static __device__ __forceinline__ void hc_st_evict_last_u4(void* ptr, uint64_t pol, uint4 v) {
#if SPARKLES_HAS_L2_CACHE_HINT
    asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(pol) : "memory");
#else
    (void)pol;
    *(uint4*)ptr = v;
#endif
}

static __device__ __forceinline__ uint4 hc_pack_bf16x8(float4 a, float4 b) {
    const __nv_bfloat162_raw a0 = __float22bfloat162_rn(make_float2(a.x, a.y));
    const __nv_bfloat162_raw a1 = __float22bfloat162_rn(make_float2(a.z, a.w));
    const __nv_bfloat162_raw b0 = __float22bfloat162_rn(make_float2(b.x, b.y));
    const __nv_bfloat162_raw b1 = __float22bfloat162_rn(make_float2(b.z, b.w));
    return make_uint4((uint32_t)a0.x | ((uint32_t)a0.y << 16),
                      (uint32_t)a1.x | ((uint32_t)a1.y << 16),
                      (uint32_t)b0.x | ((uint32_t)b0.y << 16),
                      (uint32_t)b1.x | ((uint32_t)b1.y << 16));
}

template <bool OUT_IS_BF16>
static __global__ void __launch_bounds__(128) hc_down_scale_act_quant_kernel(
    uint8_t* __restrict__ dst_fp8,
    float* __restrict__ dst_scales,
    const void* __restrict__ raw_in,
    const float* __restrict__ w_scales,
    const float* __restrict__ x_scales,
    uint32_t T, uint32_t Tp, uint32_t rank, uint32_t hc)
{
    const uint32_t t = blockIdx.x;
    if (t >= Tp) return;
    const uint32_t tid = threadIdx.x;
    uint8_t* out_row = dst_fp8 + (uint64_t)t * rank;
    if (t >= T) {
        for (uint32_t r = tid; r < rank; r += 128u) out_row[r] = 0u;
        if (tid == 0u) dst_scales[t] = 1.0f;
        return;
    }

    const float xs = x_scales[t] / (float)hc;
    __shared__ float smem[4];

    if (rank == 128u) {
        float raw;
        if constexpr (OUT_IS_BF16) {
            raw = __bfloat162float(((const __nv_bfloat16*)raw_in)[(uint64_t)t * 128ull + tid]);
        } else {
            raw = ((const float*)raw_in)[(uint64_t)t * 128ull + tid];
        }
        const float val = dev_silu(raw * w_scales[tid] * xs);
        float mx = fabsf(val);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
        if ((tid & 31u) == 0u) smem[tid >> 5] = mx;
        __syncthreads();
        if constexpr (OUT_IS_BF16) {
            if (tid < 2u) l2_discard_128b((const uint8_t*)raw_in + (uint64_t)t * 256ull + (uint64_t)tid * 128ull);
        } else {
            if (tid < 4u) l2_discard_128b((const uint8_t*)raw_in + (uint64_t)t * 512ull + (uint64_t)tid * 128ull);
        }
        if (tid == 0u) {
            const float bmx = fmaxf(fmaxf(smem[0], smem[1]), fmaxf(smem[2], smem[3]));
            const float sc = bmx * (1.0f / 448.0f);
            smem[0] = (sc > 1e-30f) ? sc : 1.0f;
            dst_scales[t] = smem[0];
        }
        __syncthreads();
        out_row[tid] = dev_float_to_e4m3_rn(val * (1.0f / smem[0]));
        return;
    }

    if (rank == 256u) {
        float raw0, raw1;
        if constexpr (OUT_IS_BF16) {
            const uint32_t b2 = ((const uint32_t*)raw_in)[(uint64_t)t * 128ull + tid];
            raw0 = bf16x2_lo_f32(b2);
            raw1 = bf16x2_hi_f32(b2);
        } else {
            const float2 f2 = ((const float2*)raw_in)[(uint64_t)t * 128ull + tid];
            raw0 = f2.x;
            raw1 = f2.y;
        }
        const float2 ws = ((const float2*)w_scales)[tid];
        const float v0 = dev_silu(raw0 * ws.x * xs);
        const float v1 = dev_silu(raw1 * ws.y * xs);
        float mx = fmaxf(fabsf(v0), fabsf(v1));
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
        if ((tid & 31u) == 0u) smem[tid >> 5] = mx;
        __syncthreads();
        if constexpr (OUT_IS_BF16) {
            if (tid < 4u) l2_discard_128b((const uint8_t*)raw_in + (uint64_t)t * 512ull + (uint64_t)tid * 128ull);
        } else {
            if (tid < 8u) l2_discard_128b((const uint8_t*)raw_in + (uint64_t)t * 1024ull + (uint64_t)tid * 128ull);
        }
        if (tid == 0u) {
            const float bmx = fmaxf(fmaxf(smem[0], smem[1]), fmaxf(smem[2], smem[3]));
            const float sc = bmx * (1.0f / 448.0f);
            smem[0] = (sc > 1e-30f) ? sc : 1.0f;
            dst_scales[t] = smem[0];
        }
        __syncthreads();
        const float inv_s = 1.0f / smem[0];
        const uint16_t q2 = (uint16_t)dev_float_to_e4m3_rn(v0 * inv_s) | ((uint16_t)dev_float_to_e4m3_rn(v1 * inv_s) << 8);
        ((uint16_t*)out_row)[tid] = q2;
        return;
    }

    float mx = 0.0f;
    for (uint32_t r = tid; r < rank; r += 128u) {
        float raw;
        if constexpr (OUT_IS_BF16) {
            raw = __bfloat162float(((const __nv_bfloat16*)raw_in)[(uint64_t)t * rank + r]);
        } else {
            raw = ((const float*)raw_in)[(uint64_t)t * rank + r];
        }
        mx = fmaxf(mx, fabsf(dev_silu(raw * w_scales[r] * xs)));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
    if ((tid & 31u) == 0u) smem[tid >> 5] = mx;
    __syncthreads();
    if (tid == 0u) {
        const float bmx = fmaxf(fmaxf(smem[0], smem[1]), fmaxf(smem[2], smem[3]));
        const float sc = bmx * (1.0f / 448.0f);
        smem[0] = (sc > 1e-30f) ? sc : 1.0f;
        dst_scales[t] = smem[0];
    }
    __syncthreads();
    const float inv_s = 1.0f / smem[0];
    for (uint32_t r = tid; r < rank; r += 128u) {
        float raw;
        if constexpr (OUT_IS_BF16) {
            raw = __bfloat162float(((const __nv_bfloat16*)raw_in)[(uint64_t)t * rank + r]);
        } else {
            raw = ((const float*)raw_in)[(uint64_t)t * rank + r];
        }
        out_row[r] = dev_float_to_e4m3_rn(dev_silu(raw * w_scales[r] * xs) * inv_s);
    }
}

/* Fused HC down (FP8_ROW) + inline silu(v/hc) + optional hc_inject (BF16) in ONE kernel launch!
 * Eliminates 81 hc_lo_act + 80 hc_inject launches/tok AND hides inject behind hc_down!
 * Grid = rank + (has_inject ? hc : 0), Block = 256 (8 warps/CTA). */
template <int ROWS>
__global__ void __launch_bounds__(256) hc_down_act_inject_kernel(
    float* __restrict__ lo_out,
    float* __restrict__ inj_out,
    const uint8_t* __restrict__ down_data,
    const float* __restrict__ down_scales,
    const __nv_bfloat16* __restrict__ inj_data,
    const float* __restrict__ xn,
    uint32_t T, uint32_t rank, uint32_t hc, uint32_t K,
    uint32_t zero_opaque = 0u)
{
    const uint32_t bid = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    float acc[ROWS];
    #pragma unroll
    for (int t = 0; t < ROWS; ++t) acc[t] = 0.0f;

    const bool is_inj = (bid >= rank);
    if (!is_inj) {
        const uint32_t r = bid;
        const uint8_t* row = down_data + (uint64_t)r * K;
        const float rscale = down_scales[r];
        if constexpr (ROWS == 1) {
            const uint64_t pol = l2_evict_first_policy();
            const uint32_t k0 = tid * 16u;
            const uint4 qw0 = (k0 + 16u <= K) ? ld_evict_first_u4(row + k0, pol) : make_uint4(0u, 0u, 0u, 0u);
            pdl_wait_fenced(zero_opaque);
            pdl_launch_dependents();
            if (k0 + 16u <= K) {
                const float* xt = xn + k0;
                acc[0] += fp8_quad_dot(qw0.x, pdl_load_dep_f4(xt + 0u));
                acc[0] += fp8_quad_dot(qw0.y, pdl_load_dep_f4(xt + 4u));
                acc[0] += fp8_quad_dot(qw0.z, pdl_load_dep_f4(xt + 8u));
                acc[0] += fp8_quad_dot(qw0.w, pdl_load_dep_f4(xt + 12u));
            } else if (k0 < K) {
                for (uint32_t k = k0; k < K; k += 4u) {
                    const uint32_t qw = ld_evict_first_u32(row + k, pol);
                    acc[0] += fp8_quad_dot(qw, pdl_load_dep_f4(xn + k));
                }
            }
            for (uint32_t k = k0 + 256u * 16u; k + 16u <= K; k += 256u * 16u) {
                const uint4 qw = ld_evict_first_u4(row + k, pol);
                const float* xt = xn + k;
                acc[0] += fp8_quad_dot(qw.x, pdl_load_dep_f4(xt + 0u));
                acc[0] += fp8_quad_dot(qw.y, pdl_load_dep_f4(xt + 4u));
                acc[0] += fp8_quad_dot(qw.z, pdl_load_dep_f4(xt + 8u));
                acc[0] += fp8_quad_dot(qw.w, pdl_load_dep_f4(xt + 12u));
            }
        } else {
            for (uint32_t k = tid * 4u; k < K; k += 256u * 4u) {
                const uint32_t qw = ld_cs_u32(row + k);
                const float4 w = e4m3x4_to_f32x4(qw);
                #pragma unroll
                for (int t = 0; t < ROWS; ++t) {
                    if (t < (int)T) {
                        const float4 xv = *(const float4*)(xn + (uint64_t)t * K + k);
                        acc[t] = fmaf(w.x, xv.x, fmaf(w.y, xv.y, fmaf(w.z, xv.z, fmaf(w.w, xv.w, acc[t]))));
                    }
                }
            }
        }
        __shared__ float smem[ROWS][8];
        #pragma unroll
        for (int t = 0; t < ROWS; ++t) {
            if (t < (int)T) {
                float v = warp_sum(acc[t]);
                if (lane == 0u) smem[t][warp] = v;
            }
        }
        __syncthreads();
        if (tid == 0u) {
            const float inv_hc = 1.0f / (float)hc;
            #pragma unroll
            for (int t = 0; t < ROWS; ++t) {
                if (t < (int)T) {
                    float s = 0.0f;
                    #pragma unroll
                    for (int w = 0; w < 8; ++w) s += smem[t][w];
                    lo_out[(uint64_t)t * rank + r] = dev_silu(s * rscale * inv_hc);
                }
            }
        }
    } else if (inj_data != nullptr && inj_out != nullptr) {
        const uint32_t r = bid - rank;
        if (r >= hc) return;
        const __nv_bfloat16* row = inj_data + (uint64_t)r * K;
        if constexpr (ROWS == 1) {
            const uint32_t k0 = tid * 8u;
            const uint4 wv0 = (k0 < K) ? ld_cs_u4(row + k0) : make_uint4(0u, 0u, 0u, 0u);
            pdl_wait_fenced(zero_opaque);
            if (k0 < K) {
                acc[0] += bf16_oct_dot(wv0, pdl_load_dep_f4(xn + k0), pdl_load_dep_f4(xn + k0 + 4u));
            }
            for (uint32_t k = k0 + 256u * 8u; k < K; k += 256u * 8u) {
                const uint4 wv = ld_cs_u4(row + k);
                acc[0] += bf16_oct_dot(wv, pdl_load_dep_f4(xn + k), pdl_load_dep_f4(xn + k + 4u));
            }
        } else {
            for (uint32_t k = tid * 8u; k < K; k += 256u * 8u) {
                const uint4 wv = ld_cs_u4(row + k);
                if constexpr (ROWS >= 8) {
                    const float w0 = bf16x2_lo_f32(wv.x), w1 = bf16x2_hi_f32(wv.x);
                    const float w2 = bf16x2_lo_f32(wv.y), w3 = bf16x2_hi_f32(wv.y);
                    #pragma unroll
                    for (int t = 0; t < ROWS; ++t) {
                        if (t < (int)T) {
                            const float4 x0 = *(const float4*)(xn + (uint64_t)t * K + k);
                            acc[t] = fmaf(w0, x0.x, fmaf(w1, x0.y, fmaf(w2, x0.z, fmaf(w3, x0.w, acc[t]))));
                        }
                    }
                    const float w4 = bf16x2_lo_f32(wv.z), w5 = bf16x2_hi_f32(wv.z);
                    const float w6 = bf16x2_lo_f32(wv.w), w7 = bf16x2_hi_f32(wv.w);
                    #pragma unroll
                    for (int t = 0; t < ROWS; ++t) {
                        if (t < (int)T) {
                            const float4 x1 = *(const float4*)(xn + (uint64_t)t * K + k + 4u);
                            acc[t] = fmaf(w4, x1.x, fmaf(w5, x1.y, fmaf(w6, x1.z, fmaf(w7, x1.w, acc[t]))));
                        }
                    }
                } else {
                    #pragma unroll
                    for (int t = 0; t < ROWS; ++t) {
                        if (t < (int)T) {
                            const float* xt = xn + (uint64_t)t * K + k;
                            acc[t] += bf16_oct_dot(wv, *(const float4*)(xt + 0u), *(const float4*)(xt + 4u));
                        }
                    }
                }
            }
        }
        __shared__ float smem[ROWS][8];
        #pragma unroll
        for (int t = 0; t < ROWS; ++t) {
            if (t < (int)T) {
                float v = warp_sum(acc[t]);
                if (lane == 0u) smem[t][warp] = v;
            }
        }
        __syncthreads();
        if constexpr (ROWS == 1) pdl_launch_dependents();
        if (tid == 0u) {
            #pragma unroll
            for (int t = 0; t < ROWS; ++t) {
                if (t < (int)T) {
                    float s = 0.0f;
                    #pragma unroll
                    for (int w = 0; w < 8; ++w) s += smem[t][w];
                    inj_out[(uint64_t)t * hc + r] = s;
                }
            }
        }
    }
}

/* Fused Prefill HC (Optional Residual Combine) + Grouped RMSNorm + Per-Token FP8 Quant + Optional HC Inject!
 * Specialized for Qwen4 E=2048, hc=4 (hc_dim=8192): Grid = Tp, Block = 512 (4 sub-groups of 128 threads).
 * When XN_BF16=true, stores d_xn in BF16 (33.5 MB vs 67.1 MB = 2x less DRAM write+read!).
 * Eliminates 3x 67 MB DRAM passes over d_xn per HC block (norm + quant + inject in ONE kernel, ZERO spills)! */
/* BLK_MODE: 0=no combine, 1=FP32 blk, 2=raw BF16 blk * w_sc * x_sc, 3=raw FP32 blk * w_sc * x_sc */
template <int BLK_MODE, bool XN_BF16 = false, bool R_BF16 = false>
static __global__ void __launch_bounds__(512, 2) hc_norm_quant_inject_prefill_kernel(
    void* __restrict__ R,
    void* __restrict__ xn,
    uint8_t* __restrict__ x_fp8,
    float* __restrict__ x_scales,
    float* __restrict__ inj_buf,
    const void* __restrict__ blk,
    const float* __restrict__ gamma,
    const __nv_bfloat16* __restrict__ inj_w,
    uint32_t T, uint32_t Tp, float eps,
    const float* __restrict__ blk_w_scales = nullptr,
    const float* __restrict__ blk_x_scales = nullptr)
{
    const uint32_t t = blockIdx.x;
    if (t >= Tp) return;
    const uint32_t tid = threadIdx.x;
    uint32_t* xfp8_4 = (uint32_t*)(x_fp8 + (uint64_t)t * 8192ull);

    if (t >= T) {
        for (uint32_t i = tid; i < 2048u; i += 512u) xfp8_4[i] = 0u;
        if (tid == 0u) x_scales[t] = 1.0f;
        return;
    }

    const uint32_t s    = tid >> 7;      /* stream 0..3 */
    const uint32_t ltid = tid & 127u;    /* 0..127 within stream */
    const uint32_t sw   = ltid >> 5;     /* warp 0..3 within stream */
    const uint32_t warp = tid >> 5;      /* warp 0..15 within CTA */
    const uint32_t lane = tid & 31u;

    const float w_inj = (BLK_MODE > 0) ? (2.0f * hc_fast_sigmoid_tanh(inj_buf[(uint64_t)t * 4u + s] * 0.25f)) : 0.0f;
    const float blk_xsc = (BLK_MODE >= 2) ? (blk_x_scales ? blk_x_scales[t] : x_scales[t]) : 1.0f;

    const uint64_t r_base = ((uint64_t)t * 4u + s) * 2048ull;
    const uint32_t col16  = ltid * 16u;
    const float4* g4 = (const float4*)(gamma + (uint64_t)s * 2048ull + col16);

    const uint64_t ef_pol = l2_evict_first_policy();
    const uint64_t el_pol = hc_l2_evict_last_policy();
    __shared__ float4 s_blk_hot[4][129];
    __shared__ float  s_ss[4][4];
    __shared__ float  s_mx[16];
    __shared__ float  s_inj[4][16];

    float4 v0, v1, v2, v3;
    if constexpr (BLK_MODE == 2 && XN_BF16 && R_BF16) {
        /* Hot prefill path: overlap 256-bit R_bf16 load with single-pass coalesced blk load into bank-conflict-free SMEM! */
        uint4 p0, p1;
        ld_evict_first_256b_u8((const __nv_bfloat16*)R + r_base + col16, ef_pol, p0, p1);
        {
            const uint2 sb = ld_evict_first_u2((const uint2*)blk + (uint64_t)t * 512ull + tid, ef_pol);
            if (blk_w_scales != nullptr) {
                const float4 ws = __ldg((const float4*)blk_w_scales + tid);
                s_blk_hot[tid & 3u][tid >> 2] = make_float4(
                    bf16x2_lo_f32(sb.x) * ws.x * blk_xsc, bf16x2_hi_f32(sb.x) * ws.y * blk_xsc,
                    bf16x2_lo_f32(sb.y) * ws.z * blk_xsc, bf16x2_hi_f32(sb.y) * ws.w * blk_xsc);
            } else {
                s_blk_hot[tid & 3u][tid >> 2] = make_float4(
                    bf16x2_lo_f32(sb.x), bf16x2_hi_f32(sb.x),
                    bf16x2_lo_f32(sb.y), bf16x2_hi_f32(sb.y));
            }
        }
        __syncthreads();
        if (tid < 32u) l2_discard_128b((const uint8_t*)blk + (uint64_t)t * 4096ull + (uint64_t)tid * 128ull);
        const float4 b0 = s_blk_hot[0][ltid];
        const float4 b1 = s_blk_hot[1][ltid];
        const float4 b2 = s_blk_hot[2][ltid];
        const float4 b3 = s_blk_hot[3][ltid];
        v0 = make_float4(fmaf(w_inj, b0.x, bf16x2_lo_f32(p0.x)), fmaf(w_inj, b0.y, bf16x2_hi_f32(p0.x)),
                         fmaf(w_inj, b0.z, bf16x2_lo_f32(p0.y)), fmaf(w_inj, b0.w, bf16x2_hi_f32(p0.y)));
        v1 = make_float4(fmaf(w_inj, b1.x, bf16x2_lo_f32(p0.z)), fmaf(w_inj, b1.y, bf16x2_hi_f32(p0.z)),
                         fmaf(w_inj, b1.z, bf16x2_lo_f32(p0.w)), fmaf(w_inj, b1.w, bf16x2_hi_f32(p0.w)));
        v2 = make_float4(fmaf(w_inj, b2.x, bf16x2_lo_f32(p1.x)), fmaf(w_inj, b2.y, bf16x2_hi_f32(p1.x)),
                         fmaf(w_inj, b2.z, bf16x2_lo_f32(p1.y)), fmaf(w_inj, b2.w, bf16x2_hi_f32(p1.y)));
        v3 = make_float4(fmaf(w_inj, b3.x, bf16x2_lo_f32(p1.z)), fmaf(w_inj, b3.y, bf16x2_hi_f32(p1.z)),
                         fmaf(w_inj, b3.z, bf16x2_lo_f32(p1.w)), fmaf(w_inj, b3.w, bf16x2_hi_f32(p1.w)));
        hc_st_evict_first_256b_u8((__nv_bfloat16*)R + r_base + col16, ef_pol,
                                  hc_pack_bf16x8(v0, v1), hc_pack_bf16x8(v2, v3));
    } else {
        if constexpr (R_BF16) {
            uint4 p0, p1;
            ld_evict_first_256b_u8((const __nv_bfloat16*)R + r_base + col16, ef_pol, p0, p1);
            v0 = make_float4(bf16x2_lo_f32(p0.x), bf16x2_hi_f32(p0.x), bf16x2_lo_f32(p0.y), bf16x2_hi_f32(p0.y));
            v1 = make_float4(bf16x2_lo_f32(p0.z), bf16x2_hi_f32(p0.z), bf16x2_lo_f32(p0.w), bf16x2_hi_f32(p0.w));
            v2 = make_float4(bf16x2_lo_f32(p1.x), bf16x2_hi_f32(p1.x), bf16x2_lo_f32(p1.y), bf16x2_hi_f32(p1.y));
            v3 = make_float4(bf16x2_lo_f32(p1.z), bf16x2_hi_f32(p1.z), bf16x2_lo_f32(p1.w), bf16x2_hi_f32(p1.w));
        } else {
            const float* Rf = (const float*)R + r_base + col16;
            uint4 u0, u1, u2, u3;
            ld_evict_first_256b_u8(Rf + 0u, ef_pol, u0, u1);
            ld_evict_first_256b_u8(Rf + 8u, ef_pol, u2, u3);
            v0 = make_float4(__uint_as_float(u0.x), __uint_as_float(u0.y), __uint_as_float(u0.z), __uint_as_float(u0.w));
            v1 = make_float4(__uint_as_float(u1.x), __uint_as_float(u1.y), __uint_as_float(u1.z), __uint_as_float(u1.w));
            v2 = make_float4(__uint_as_float(u2.x), __uint_as_float(u2.y), __uint_as_float(u2.z), __uint_as_float(u2.w));
            v3 = make_float4(__uint_as_float(u3.x), __uint_as_float(u3.y), __uint_as_float(u3.z), __uint_as_float(u3.w));
        }

        if constexpr (BLK_MODE == 1) {
            const float* bf = (const float*)blk + (uint64_t)t * 2048ull + col16;
            uint4 u0, u1, u2, u3;
            ld_evict_first_256b_u8(bf + 0u, ef_pol, u0, u1);
            ld_evict_first_256b_u8(bf + 8u, ef_pol, u2, u3);
            const float4 b0 = make_float4(__uint_as_float(u0.x), __uint_as_float(u0.y), __uint_as_float(u0.z), __uint_as_float(u0.w));
            const float4 b1 = make_float4(__uint_as_float(u1.x), __uint_as_float(u1.y), __uint_as_float(u1.z), __uint_as_float(u1.w));
            const float4 b2 = make_float4(__uint_as_float(u2.x), __uint_as_float(u2.y), __uint_as_float(u2.z), __uint_as_float(u2.w));
            const float4 b3 = make_float4(__uint_as_float(u3.x), __uint_as_float(u3.y), __uint_as_float(u3.z), __uint_as_float(u3.w));
            v0 = make_float4(fmaf(w_inj, b0.x, v0.x), fmaf(w_inj, b0.y, v0.y), fmaf(w_inj, b0.z, v0.z), fmaf(w_inj, b0.w, v0.w));
            v1 = make_float4(fmaf(w_inj, b1.x, v1.x), fmaf(w_inj, b1.y, v1.y), fmaf(w_inj, b1.z, v1.z), fmaf(w_inj, b1.w, v1.w));
            v2 = make_float4(fmaf(w_inj, b2.x, v2.x), fmaf(w_inj, b2.y, v2.y), fmaf(w_inj, b2.z, v2.z), fmaf(w_inj, b2.w, v2.w));
            v3 = make_float4(fmaf(w_inj, b3.x, v3.x), fmaf(w_inj, b3.y, v3.y), fmaf(w_inj, b3.z, v3.z), fmaf(w_inj, b3.w, v3.w));
            if constexpr (R_BF16) {
                hc_st_evict_first_256b_u8((__nv_bfloat16*)R + r_base + col16, ef_pol,
                                          hc_pack_bf16x8(v0, v1), hc_pack_bf16x8(v2, v3));
            } else {
                float4* R4 = (float4*)((float*)R + r_base + col16);
                hc_st_cs_f4(R4 + 0u, v0);
                hc_st_cs_f4(R4 + 1u, v1);
                hc_st_cs_f4(R4 + 2u, v2);
                hc_st_cs_f4(R4 + 3u, v3);
            }
        } else if constexpr (BLK_MODE >= 2) {
            float4 b0, b1, b2, b3;
            if constexpr (BLK_MODE == 2) {
                uint4 r0, r1;
                ld_evict_first_256b_u8((const __nv_bfloat16*)blk + (uint64_t)t * 2048ull + col16, ef_pol, r0, r1);
                b0 = make_float4(bf16x2_lo_f32(r0.x), bf16x2_hi_f32(r0.x), bf16x2_lo_f32(r0.y), bf16x2_hi_f32(r0.y));
                b1 = make_float4(bf16x2_lo_f32(r0.z), bf16x2_hi_f32(r0.z), bf16x2_lo_f32(r0.w), bf16x2_hi_f32(r0.w));
                b2 = make_float4(bf16x2_lo_f32(r1.x), bf16x2_hi_f32(r1.x), bf16x2_lo_f32(r1.y), bf16x2_hi_f32(r1.y));
                b3 = make_float4(bf16x2_lo_f32(r1.z), bf16x2_hi_f32(r1.z), bf16x2_lo_f32(r1.w), bf16x2_hi_f32(r1.w));
            } else {
                const float* bf = (const float*)blk + (uint64_t)t * 2048ull + col16;
                uint4 u0, u1, u2, u3;
                ld_evict_first_256b_u8(bf + 0u, ef_pol, u0, u1);
                ld_evict_first_256b_u8(bf + 8u, ef_pol, u2, u3);
                b0 = make_float4(__uint_as_float(u0.x), __uint_as_float(u0.y), __uint_as_float(u0.z), __uint_as_float(u0.w));
                b1 = make_float4(__uint_as_float(u1.x), __uint_as_float(u1.y), __uint_as_float(u1.z), __uint_as_float(u1.w));
                b2 = make_float4(__uint_as_float(u2.x), __uint_as_float(u2.y), __uint_as_float(u2.z), __uint_as_float(u2.w));
                b3 = make_float4(__uint_as_float(u3.x), __uint_as_float(u3.y), __uint_as_float(u3.z), __uint_as_float(u3.w));
            }
            if (blk_w_scales != nullptr) {
                const float4* ws4 = (const float4*)(blk_w_scales + col16);
                const float w_comb = w_inj * blk_xsc;
                const float4 w0 = __ldg(ws4 + 0u), w1 = __ldg(ws4 + 1u), w2 = __ldg(ws4 + 2u), w3 = __ldg(ws4 + 3u);
                v0 = make_float4(fmaf(w_comb * w0.x, b0.x, v0.x), fmaf(w_comb * w0.y, b0.y, v0.y), fmaf(w_comb * w0.z, b0.z, v0.z), fmaf(w_comb * w0.w, b0.w, v0.w));
                v1 = make_float4(fmaf(w_comb * w1.x, b1.x, v1.x), fmaf(w_comb * w1.y, b1.y, v1.y), fmaf(w_comb * w1.z, b1.z, v1.z), fmaf(w_comb * w1.w, b1.w, v1.w));
                v2 = make_float4(fmaf(w_comb * w2.x, b2.x, v2.x), fmaf(w_comb * w2.y, b2.y, v2.y), fmaf(w_comb * w2.z, b2.z, v2.z), fmaf(w_comb * w2.w, b2.w, v2.w));
                v3 = make_float4(fmaf(w_comb * w3.x, b3.x, v3.x), fmaf(w_comb * w3.y, b3.y, v3.y), fmaf(w_comb * w3.z, b3.z, v3.z), fmaf(w_comb * w3.w, b3.w, v3.w));
            } else {
                v0 = make_float4(fmaf(w_inj, b0.x, v0.x), fmaf(w_inj, b0.y, v0.y), fmaf(w_inj, b0.z, v0.z), fmaf(w_inj, b0.w, v0.w));
                v1 = make_float4(fmaf(w_inj, b1.x, v1.x), fmaf(w_inj, b1.y, v1.y), fmaf(w_inj, b1.z, v1.z), fmaf(w_inj, b1.w, v1.w));
                v2 = make_float4(fmaf(w_inj, b2.x, v2.x), fmaf(w_inj, b2.y, v2.y), fmaf(w_inj, b2.z, v2.z), fmaf(w_inj, b2.w, v2.w));
                v3 = make_float4(fmaf(w_inj, b3.x, v3.x), fmaf(w_inj, b3.y, v3.y), fmaf(w_inj, b3.z, v3.z), fmaf(w_inj, b3.w, v3.w));
            }
            if constexpr (R_BF16) {
                hc_st_evict_first_256b_u8((__nv_bfloat16*)R + r_base + col16, ef_pol,
                                          hc_pack_bf16x8(v0, v1), hc_pack_bf16x8(v2, v3));
            } else {
                float4* R4 = (float4*)((float*)R + r_base + col16);
                hc_st_cs_f4(R4 + 0u, v0);
                hc_st_cs_f4(R4 + 1u, v1);
                hc_st_cs_f4(R4 + 2u, v2);
                hc_st_cs_f4(R4 + 3u, v3);
            }
        }
    }

    float ss = fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v0.z, v0.z, v0.w * v0.w)));
    ss = fmaf(v1.x, v1.x, fmaf(v1.y, v1.y, fmaf(v1.z, v1.z, fmaf(v1.w, v1.w, ss))));
    ss = fmaf(v2.x, v2.x, fmaf(v2.y, v2.y, fmaf(v2.z, v2.z, fmaf(v2.w, v2.w, ss))));
    ss = fmaf(v3.x, v3.x, fmaf(v3.y, v3.y, fmaf(v3.z, v3.z, fmaf(v3.w, v3.w, ss))));
    ss = warp_sum(ss);

    if (lane == 0u) s_ss[s][sw] = ss;
    __syncthreads();

    /* All 4 streams of CTA t have finished reading blk[t, 0..2047]; discard dead scratch L2 lines. */
    if constexpr (!(BLK_MODE == 2 && XN_BF16 && R_BF16)) {
        if constexpr (BLK_MODE == 2) {
            if (tid < 32u) l2_discard_128b((const uint8_t*)blk + (uint64_t)t * 4096ull + (uint64_t)tid * 128ull);
        } else if constexpr (BLK_MODE > 0) {
            if (tid < 64u) l2_discard_128b((const uint8_t*)blk + (uint64_t)t * 8192ull + (uint64_t)tid * 128ull);
        }
    }

    const float tot_ss = s_ss[s][0] + s_ss[s][1] + s_ss[s][2] + s_ss[s][3];
    const float inv = rsqrtf(tot_ss * (1.0f / 2048.0f) + eps);

    const float4 g0 = __ldg(g4 + 0u);
    const float4 g1 = __ldg(g4 + 1u);
    const float4 g2 = __ldg(g4 + 2u);
    const float4 g3 = __ldg(g4 + 3u);
    v0 = make_float4(v0.x * inv * g0.x, v0.y * inv * g0.y, v0.z * inv * g0.z, v0.w * inv * g0.w);
    v1 = make_float4(v1.x * inv * g1.x, v1.y * inv * g1.y, v1.z * inv * g1.z, v1.w * inv * g1.w);
    v2 = make_float4(v2.x * inv * g2.x, v2.y * inv * g2.y, v2.z * inv * g2.z, v2.w * inv * g2.w);
    v3 = make_float4(v3.x * inv * g3.x, v3.y * inv * g3.y, v3.z * inv * g3.z, v3.w * inv * g3.w);

    if constexpr (!XN_BF16) {
        float4* x4 = (float4*)((float*)xn + ((uint64_t)t * 4u + s) * 2048ull + col16);
        x4[0] = v0;
        x4[1] = v1;
        x4[2] = v2;
        x4[3] = v3;
    }

    float mx = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
    mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
    mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v2.x), fabsf(v2.y)), fmaxf(fabsf(v2.z), fabsf(v2.w))));
    mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v3.x), fabsf(v3.y)), fmaxf(fabsf(v3.z), fabsf(v3.w))));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
    if (lane == 0u) s_mx[warp] = mx;

    if (inj_w && inj_buf) {
        const uint32_t k16_base = s * 2048u + col16;
        #pragma unroll
        for (uint32_t r = 0; r < 4u; ++r) {
            const uint4* wp = (const uint4*)(inj_w + (uint64_t)r * 8192ull + k16_base);
            const uint4 w0 = __ldg(wp + 0u);
            const uint4 w1 = __ldg(wp + 1u);
            float d = bf16_oct_dot(w0, v0, v1) + bf16_oct_dot(w1, v2, v3);
            d = warp_sum(d);
            if (lane == 0u) s_inj[r][warp] = d;
        }
    }
    __syncthreads();

    if (inj_w && inj_buf && tid < 4u) {
        float sum = 0.0f;
        #pragma unroll
        for (uint32_t w = 0; w < 16u; ++w) sum += s_inj[tid][w];
        inj_buf[(uint64_t)t * 4u + tid] = sum;
    }

    float bmx = s_mx[lane & 15u];
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) bmx = fmaxf(bmx, __shfl_xor_sync(0xffffffffu, bmx, off));
    const float sc = bmx * (1.0f / 448.0f);
    const float safe_sc = (sc > 1e-30f) ? sc : 1.0f;
    if (tid == 0u) x_scales[t] = safe_sc;

    const float inv_s = fast_rcp_f32(safe_sc);
    const uint32_t q0 = dev_float4_to_e4m3x4_rn(make_float4(v0.x * inv_s, v0.y * inv_s, v0.z * inv_s, v0.w * inv_s));
    const uint32_t q1 = dev_float4_to_e4m3x4_rn(make_float4(v1.x * inv_s, v1.y * inv_s, v1.z * inv_s, v1.w * inv_s));
    const uint32_t q2 = dev_float4_to_e4m3x4_rn(make_float4(v2.x * inv_s, v2.y * inv_s, v2.z * inv_s, v2.w * inv_s));
    const uint32_t q3 = dev_float4_to_e4m3x4_rn(make_float4(v3.x * inv_s, v3.y * inv_s, v3.z * inv_s, v3.w * inv_s));
    hc_st_evict_last_u4(((uint4*)(x_fp8 + (uint64_t)t * 8192ull)) + (s * 128u + ltid), el_pol, make_uint4(q0, q1, q2, q3));
}

/* Fused HC Up cuBLASLt Scale Epilogue + hc_mix_rows (NEVER writes or reads 67 MB d_up or d_xn!)
 * When XN_IS_FP8=true, reads d_x_fp8 + xn_scales (33.6 MB vs 67.1 MB BF16 d_xn -> 2x less read & 0 d_xn write!). */
template <bool OUT_IS_BF16, bool XN_IS_FP8 = false>
static __global__ void hc_up_scale_mix_kernel(
    float* __restrict__ mixed,
    const void* __restrict__ up_raw,
    const float* __restrict__ w_scales,
    const float* __restrict__ x_scales,
    const void* __restrict__ xn,
    const float* __restrict__ xn_scales,
    uint32_t E, uint32_t hc)
{
    const uint32_t d4 = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t t  = blockIdx.y;
    const uint32_t E4 = E >> 2;
    if (d4 >= E4) return;
    const float xs = x_scales[t];
    const float out_sc = (1.0f / (float)hc) * (XN_IS_FP8 ? xn_scales[t] : 1.0f);
    const uint32_t hc_dim4 = hc * E4;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint32_t s = 0; s < hc; ++s) {
        const uint32_t col4 = s * E4 + d4;
        const uint64_t off4 = (uint64_t)t * hc_dim4 + col4;
        float4 raw;
        if constexpr (OUT_IS_BF16) {
            const uint2 b = ((const uint2*)up_raw)[off4];
            raw = make_float4(bf16x2_lo_f32(b.x), bf16x2_hi_f32(b.x), bf16x2_lo_f32(b.y), bf16x2_hi_f32(b.y));
        } else {
            raw = ((const float4*)up_raw)[off4];
        }
        const float4 ws = ((const float4*)w_scales)[col4];
        float4 x;
        if constexpr (XN_IS_FP8) {
            x = e4m3x4_to_f32x4(((const uint32_t*)xn)[off4]);
        } else {
            x = ((const float4*)xn)[off4];
        }
        a0 = fmaf(dev_sigmoid(raw.x * ws.x * xs), x.x, a0);
        a1 = fmaf(dev_sigmoid(raw.y * ws.y * xs), x.y, a1);
        a2 = fmaf(dev_sigmoid(raw.z * ws.z * xs), x.z, a2);
        a3 = fmaf(dev_sigmoid(raw.w * ws.w * xs), x.w, a3);
    }
    ((float4*)mixed)[(uint64_t)t * E4 + d4] = make_float4(a0 * out_sc, a1 * out_sc, a2 * out_sc, a3 * out_sc);
}

/* Fused HC Up Scale + Mix + Multi-Format Direct Output (E=2048, hc=4, XN_IS_FP8=true):
 * Grid = Tp, Block = 128 -> each thread owns 16 contiguous elements (1 exact NVFP4 block-16!).
 * Eliminates writing 33.5 MB FP32 d_mixed AND eliminates downstream quant_f32_to_fp8, f32_to_bf16,
 * quant_f32_to_nvfp4_pertoken, and gemm_skinny_bf16_prefill (shared_exp_gate)! ZERO spills! */
template <bool OUT_IS_BF16, bool WANT_NVFP4, bool WANT_SH_GATE>
static __global__ void __launch_bounds__(128, 4) hc_up_scale_mix_fused_kernel(
    const void* __restrict__ up_raw,
    const float* __restrict__ up_scales,
    const float* __restrict__ lo_sc,
    const uint8_t* __restrict__ xn_fp8,
    const float* __restrict__ xn_scales,
    uint8_t* __restrict__ dst_fp8,
    float* __restrict__ dst_fp8_sc,
    __nv_bfloat16* __restrict__ dst_bf16,
    uint8_t* __restrict__ dst_nvfp4_q,
    uint8_t* __restrict__ dst_nvfp4_sf,
    float* __restrict__ dst_nvfp4_gsc,
    const __nv_bfloat16* __restrict__ sh_gate_w,
    float* __restrict__ dst_sh_gate_logit,
    float* __restrict__ dst_mixed_f32,
    uint32_t T, uint32_t Tp)
{
    const uint32_t t = blockIdx.x;
    if (t >= Tp) return;
    const uint32_t tid = threadIdx.x; /* 0..127 -> 16 elements [tid*16 .. tid*16+15] */

    if (t >= T) {
        if (dst_fp8) {
            ((uint4*)(dst_fp8 + (uint64_t)t * 2048ull))[tid] = make_uint4(0u, 0u, 0u, 0u);
            if (tid == 0u) dst_fp8_sc[t] = 1.0f;
        }
        return;
    }

    const float xs = lo_sc[t];
    const float out_sc = 0.25f * xn_scales[t];

    float4 m0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 m1 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 m2 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 m3 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

    const uint64_t ef_pol = l2_evict_first_policy();
    #pragma unroll 1
    for (uint32_t s = 0u; s < 4u; ++s) {
        const uint32_t col16 = s * 128u + tid;
        const uint64_t off16 = (uint64_t)t * 512ull + col16;
        const uint4 xq = ld_evict_first_u4(((const uint4*)xn_fp8) + off16, ef_pol);
        const float4 x0 = e4m3x4_to_f32x4(xq.x);
        const float4 x1 = e4m3x4_to_f32x4(xq.y);
        const float4 x2 = e4m3x4_to_f32x4(xq.z);
        const float4 x3 = e4m3x4_to_f32x4(xq.w);

        const float4* wsp = (const float4*)(up_scales + (uint64_t)col16 * 16ull);
        const float4 w0 = __ldg(wsp + 0), w1 = __ldg(wsp + 1), w2 = __ldg(wsp + 2), w3 = __ldg(wsp + 3);

        float4 r0, r1, r2, r3;
        if constexpr (OUT_IS_BF16) {
            uint4 u0, u1;
            ld_evict_first_256b_u8((const __nv_bfloat16*)up_raw + off16 * 16ull, ef_pol, u0, u1);
            r0 = make_float4(bf16x2_lo_f32(u0.x), bf16x2_hi_f32(u0.x), bf16x2_lo_f32(u0.y), bf16x2_hi_f32(u0.y));
            r1 = make_float4(bf16x2_lo_f32(u0.z), bf16x2_hi_f32(u0.z), bf16x2_lo_f32(u0.w), bf16x2_hi_f32(u0.w));
            r2 = make_float4(bf16x2_lo_f32(u1.x), bf16x2_hi_f32(u1.x), bf16x2_lo_f32(u1.y), bf16x2_hi_f32(u1.y));
            r3 = make_float4(bf16x2_lo_f32(u1.z), bf16x2_hi_f32(u1.z), bf16x2_lo_f32(u1.w), bf16x2_hi_f32(u1.w));
        } else {
            const float* upf = (const float*)up_raw + off16 * 16ull;
            uint4 a0, a1, a2, a3;
            ld_evict_first_256b_u8(upf + 0u, ef_pol, a0, a1);
            ld_evict_first_256b_u8(upf + 8u, ef_pol, a2, a3);
            r0 = make_float4(__uint_as_float(a0.x), __uint_as_float(a0.y), __uint_as_float(a0.z), __uint_as_float(a0.w));
            r1 = make_float4(__uint_as_float(a1.x), __uint_as_float(a1.y), __uint_as_float(a1.z), __uint_as_float(a1.w));
            r2 = make_float4(__uint_as_float(a2.x), __uint_as_float(a2.y), __uint_as_float(a2.z), __uint_as_float(a2.w));
            r3 = make_float4(__uint_as_float(a3.x), __uint_as_float(a3.y), __uint_as_float(a3.z), __uint_as_float(a3.w));
        }

        m0.x = fmaf(fast_sigmoid_f32(r0.x * w0.x * xs), x0.x, m0.x);
        m0.y = fmaf(fast_sigmoid_f32(r0.y * w0.y * xs), x0.y, m0.y);
        m0.z = fmaf(fast_sigmoid_f32(r0.z * w0.z * xs), x0.z, m0.z);
        m0.w = fmaf(fast_sigmoid_f32(r0.w * w0.w * xs), x0.w, m0.w);

        m1.x = fmaf(fast_sigmoid_f32(r1.x * w1.x * xs), x1.x, m1.x);
        m1.y = fmaf(fast_sigmoid_f32(r1.y * w1.y * xs), x1.y, m1.y);
        m1.z = fmaf(fast_sigmoid_f32(r1.z * w1.z * xs), x1.z, m1.z);
        m1.w = fmaf(fast_sigmoid_f32(r1.w * w1.w * xs), x1.w, m1.w);

        m2.x = fmaf(fast_sigmoid_f32(r2.x * w2.x * xs), x2.x, m2.x);
        m2.y = fmaf(fast_sigmoid_f32(r2.y * w2.y * xs), x2.y, m2.y);
        m2.z = fmaf(fast_sigmoid_f32(r2.z * w2.z * xs), x2.z, m2.z);
        m2.w = fmaf(fast_sigmoid_f32(r2.w * w2.w * xs), x2.w, m2.w);

        m3.x = fmaf(fast_sigmoid_f32(r3.x * w3.x * xs), x3.x, m3.x);
        m3.y = fmaf(fast_sigmoid_f32(r3.y * w3.y * xs), x3.y, m3.y);
        m3.z = fmaf(fast_sigmoid_f32(r3.z * w3.z * xs), x3.z, m3.z);
        m3.w = fmaf(fast_sigmoid_f32(r3.w * w3.w * xs), x3.w, m3.w);
    }

    m0 = make_float4(m0.x * out_sc, m0.y * out_sc, m0.z * out_sc, m0.w * out_sc);
    m1 = make_float4(m1.x * out_sc, m1.y * out_sc, m1.z * out_sc, m1.w * out_sc);
    m2 = make_float4(m2.x * out_sc, m2.y * out_sc, m2.z * out_sc, m2.w * out_sc);
    m3 = make_float4(m3.x * out_sc, m3.y * out_sc, m3.z * out_sc, m3.w * out_sc);

    if (dst_mixed_f32) {
        float4* mf4 = (float4*)(dst_mixed_f32 + (uint64_t)t * 2048ull + (uint64_t)tid * 16ull);
        mf4[0] = m0; mf4[1] = m1; mf4[2] = m2; mf4[3] = m3;
    }

    if (dst_bf16) {
        auto cvt2 = [](float a, float b) -> uint32_t {
            const __nv_bfloat162_raw r = __float22bfloat162_rn(make_float2(a, b));
            return (uint32_t)r.x | ((uint32_t)r.y << 16);
        };
        uint4* bd = (uint4*)(dst_bf16 + (uint64_t)t * 2048ull + (uint64_t)tid * 16ull);
        bd[0] = make_uint4(cvt2(m0.x, m0.y), cvt2(m0.z, m0.w), cvt2(m1.x, m1.y), cvt2(m1.z, m1.w));
        bd[1] = make_uint4(cvt2(m2.x, m2.y), cvt2(m2.z, m2.w), cvt2(m3.x, m3.y), cvt2(m3.z, m3.w));
    }

    float bmax = fmaxf(fmaxf(fabsf(m0.x), fabsf(m0.y)), fmaxf(fabsf(m0.z), fabsf(m0.w)));
    bmax = fmaxf(bmax, fmaxf(fmaxf(fabsf(m1.x), fabsf(m1.y)), fmaxf(fabsf(m1.z), fabsf(m1.w))));
    bmax = fmaxf(bmax, fmaxf(fmaxf(fabsf(m2.x), fabsf(m2.y)), fmaxf(fabsf(m2.z), fabsf(m2.w))));
    bmax = fmaxf(bmax, fmaxf(fmaxf(fabsf(m3.x), fabsf(m3.y)), fmaxf(fabsf(m3.z), fabsf(m3.w))));

    float rmax = bmax;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, off));

    __shared__ float s_max[4];
    __shared__ float s_dot[4];
    if ((tid & 31u) == 0u) s_max[tid >> 5] = rmax;

    if constexpr (WANT_SH_GATE) {
        const uint4 gw0 = __ldg((const uint4*)(sh_gate_w + tid * 16u));
        const uint4 gw1 = __ldg((const uint4*)(sh_gate_w + tid * 16u + 8u));
        float d = bf16_oct_dot(gw0, m0, m1) + bf16_oct_dot(gw1, m2, m3);
        d = warp_sum(d);
        if ((tid & 31u) == 0u) s_dot[tid >> 5] = d;
    }
    __syncthreads();

    /* All 128 threads of CTA t have finished reading up_raw[t, 0..8191] and xn_fp8[t, 0..8191]. */
    if constexpr (OUT_IS_BF16) {
        l2_discard_128b((const uint8_t*)up_raw + (uint64_t)t * 16384ull + (uint64_t)tid * 128ull);
    } else {
        l2_discard_128b((const uint8_t*)up_raw + (uint64_t)t * 32768ull + (uint64_t)tid * 128ull);
        l2_discard_128b((const uint8_t*)up_raw + (uint64_t)t * 32768ull + (uint64_t)(tid + 128u) * 128ull);
    }
    if (tid < 64u) l2_discard_128b(xn_fp8 + (uint64_t)t * 8192ull + (uint64_t)tid * 128ull);

    if constexpr (WANT_SH_GATE) {
        if (tid == 0u) dst_sh_gate_logit[t] = s_dot[0] + s_dot[1] + s_dot[2] + s_dot[3];
    }
    const float mx = fmaxf(fmaxf(s_max[0], s_max[1]), fmaxf(s_max[2], s_max[3]));

    if (dst_fp8) {
        const float sc_fp8 = mx * (1.0f / 448.0f);
        const float fp8_sc = (sc_fp8 > 1e-30f) ? sc_fp8 : 1.0f;
        if (tid == 0u) dst_fp8_sc[t] = fp8_sc;
        const float inv_s = fast_rcp_f32(fp8_sc);
        const uint32_t q0 = dev_float4_to_e4m3x4_rn(make_float4(m0.x * inv_s, m0.y * inv_s, m0.z * inv_s, m0.w * inv_s));
        const uint32_t q1 = dev_float4_to_e4m3x4_rn(make_float4(m1.x * inv_s, m1.y * inv_s, m1.z * inv_s, m1.w * inv_s));
        const uint32_t q2 = dev_float4_to_e4m3x4_rn(make_float4(m2.x * inv_s, m2.y * inv_s, m2.z * inv_s, m2.w * inv_s));
        const uint32_t q3 = dev_float4_to_e4m3x4_rn(make_float4(m3.x * inv_s, m3.y * inv_s, m3.z * inv_s, m3.w * inv_s));
        ((uint4*)(dst_fp8 + (uint64_t)t * 2048ull))[tid] = make_uint4(q0, q1, q2, q3);
    }

    if constexpr (WANT_NVFP4) {
        const float g_raw = mx * (1.0f / (6.0f * 448.0f));
        const float g_x = (g_raw > 1e-30f) ? g_raw : 1.0f;
        if (tid == 0u) dst_nvfp4_gsc[t] = g_x;
        uint8_t* sfrow = dst_nvfp4_sf + (uint64_t)t * 128ull;
        uint2*   qrow  = (uint2*)(dst_nvfp4_q + (uint64_t)t * 1024ull);
        if (bmax <= 0.0f) {
            sfrow[tid] = 0u;
            qrow[tid] = make_uint2(0u, 0u);
        } else {
            uint8_t sc = dev_float_to_ue4m3_rn(bmax * fast_rcp_f32(6.0f * g_x));
            if (sc == 0u) sc = 1u;
            sfrow[tid] = sc;
            const float inv_gs = fast_rcp_f32(g_x * e4m3_to_f32(sc));
            const uint32_t b0 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(m0.x * inv_gs, m0.y * inv_gs), __NV_E2M1, cudaRoundNearest);
            const uint32_t b1 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(m0.z * inv_gs, m0.w * inv_gs), __NV_E2M1, cudaRoundNearest);
            const uint32_t b2 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(m1.x * inv_gs, m1.y * inv_gs), __NV_E2M1, cudaRoundNearest);
            const uint32_t b3 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(m1.z * inv_gs, m1.w * inv_gs), __NV_E2M1, cudaRoundNearest);
            const uint32_t b4 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(m2.x * inv_gs, m2.y * inv_gs), __NV_E2M1, cudaRoundNearest);
            const uint32_t b5 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(m2.z * inv_gs, m2.w * inv_gs), __NV_E2M1, cudaRoundNearest);
            const uint32_t b6 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(m3.x * inv_gs, m3.y * inv_gs), __NV_E2M1, cudaRoundNearest);
            const uint32_t b7 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(m3.z * inv_gs, m3.w * inv_gs), __NV_E2M1, cudaRoundNearest);
            qrow[tid] = make_uint2(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24),
                                   b4 | (b5 << 8) | (b6 << 16) | (b7 << 24));
        }
    }
}

/* ============================================================================
 * Fused SM121 QMMA.16832 FP8 TC HC Up + Sigmoid + 4-Stream Mix Prefill v2 (Lever E)
 * Eliminates 100% of strip_raw [st_Tp, 8192] DRAM/L2 traffic (10.7 GB @ 4K / 21.5 GB @ 8K)!
 * - T_TILE=128, E_TILE=64, K=256 (rank), hc=4, E=2048, Block=256 (2 T-halves x 4 E-warps), 2 CTAs/SM!
 * - Zero-pad XOR-swizzled 48 KiB SMEM: lo[128][256] (32 KiB) + double-buffered w[2][64][64] (8 KiB)
 *   + xn[128][64] (8 KiB) = 49,152 B exact (0 bank conflicts, 2 CTAs/SM = 96 KiB < 99 KiB)!
 * - 100% coalesced cp.async.ca for lo & w + ldmatrix.x4 for BOTH A and B (ZERO shfl_xor_sync,
 *   ZERO uncoalesced ld_cs_u4 stalls!); overlaps w[next] and xn[s] behind 32 QMMA.16832 ops!
 * ============================================================================ */

static __device__ __forceinline__ void hc_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t smem_addr)
{
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(smem_addr));
}

static __global__ void __launch_bounds__(256, 2) hc_up_mix_prefill_fp8_tc_kernel(
    __nv_bfloat16* __restrict__ dst_bf16,
    float* __restrict__ dst_mixed_f32,
    const uint8_t* __restrict__ lo_fp8,
    const float* __restrict__ lo_sc,
    const uint8_t* __restrict__ up_w_data,
    const float* __restrict__ up_w_scales,
    const uint8_t* __restrict__ xn_fp8,
    const float* __restrict__ xn_scales,
    uint32_t T)
{
    const uint32_t e_block = blockIdx.x * 64u;
    const uint32_t t_block = blockIdx.y * 128u;
    if (t_block >= T) return;
    const uint32_t t_cnt = min(128u, T - t_block);

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gid  = lane >> 2;
    const uint32_t tid4 = lane & 3u;

    const uint32_t tw     = warp >> 2;        /* 0: tokens 0..63, 1: tokens 64..127 */
    const uint32_t ew     = warp & 3u;        /* 0..3: 16 hidden cols each = 64 cols */
    const uint32_t t_warp = tw * 64u;
    const uint32_t lr0    = ew * 16u + gid;
    const uint32_t lr1    = lr0 + 8u;
    const uint32_t e0     = e_block + lr0;
    const uint32_t e1     = e_block + lr1;

    __shared__ union {
        struct {
            alignas(16) uint32_t lo[128][64];  /* 32,768 B: 128 tok x 256 FP8, XOR c16^(r&7) */
            alignas(16) uint32_t w[2][64][16]; /*  8,192 B: 2 stages x 64 rows x 64 FP8, XOR c16^((r>>1)&3) */
            alignas(16) uint8_t  xn[128][64];  /*  8,192 B: 128 tok x 64 FP8, XOR c16^((r>>1)&3) */
        } comp;
        alignas(16) float ep[128][68];         /* 34,816 B: 128 tok x 64 FP32 coalesced transpose */
    } smem;

    const uint32_t lo_t_base = tid >> 4;       /* 0..15 */
    const uint32_t lo_c16    = tid & 15u;      /* 0..15 (x 16B = 256B/row) */
    const uint32_t w_r       = tid >> 2;       /* 0..63 (64 E-rows) */
    const uint32_t w_c16     = tid & 3u;       /* 0..3 (x 16B = 64B/row) */
    const uint32_t w_c16_s   = w_c16 ^ ((w_r >> 1) & 3u);
    const uint32_t xn_t0     = w_r;            /* 0..63 */
    const uint32_t xn_t1     = w_r + 64u;      /* 64..127 */
    const uint32_t xn_c16_s0 = w_c16_s;
    const uint32_t xn_c16_s1 = w_c16 ^ ((xn_t1 >> 1) & 3u);
    const uint64_t ef_pol    = l2_evict_first_policy();
    const uint32_t t_last    = t_cnt - 1u;

    /* Prologue: load ALL 128 x 256 lo_fp8 + w[0](s=0,k=0) + xn(s=0) in parallel! */
    #pragma unroll
    for (uint32_t g = 0u; g < 8u; ++g) {
        const uint32_t tl = lo_t_base + g * 16u;
        const uint32_t tg = t_block + min(tl, t_last);
        cp_async_ca_16(&smem.comp.lo[tl][(lo_c16 ^ (tl & 7u)) * 4u],
                       lo_fp8 + (uint64_t)tg * 256ull + (uint64_t)lo_c16 * 16ull,
                       (tl < t_cnt) ? 16 : 0);
    }
    cp_async_ca_16(&smem.comp.w[0][w_r][w_c16_s * 4u],
                   up_w_data + (uint64_t)(e_block + w_r) * 256ull + (uint64_t)w_c16 * 16ull, 16);
    cp_async_cg_16_hint(&smem.comp.xn[xn_t0][xn_c16_s0 * 16u],
                        xn_fp8 + ((uint64_t)(t_block + min(xn_t0, t_last)) * 4ull) * 2048ull + e_block + w_c16 * 16u,
                        (xn_t0 < t_cnt) ? 16 : 0, ef_pol);
    cp_async_cg_16_hint(&smem.comp.xn[xn_t1][xn_c16_s1 * 16u],
                        xn_fp8 + ((uint64_t)(t_block + min(xn_t1, t_last)) * 4ull) * 2048ull + e_block + w_c16 * 16u,
                        (xn_t1 < t_cnt) ? 16 : 0, ef_pol);
    cp_async_commit();
    cp_async_wait_all();
    __syncthreads();

    float mix0[8], mix1[8], mix2[8], mix3[8];
    #pragma unroll
    for (int ns = 0; ns < 8; ++ns) { mix0[ns] = 0.0f; mix1[ns] = 0.0f; mix2[ns] = 0.0f; mix3[ns] = 0.0f; }

    const uint32_t a_r         = ew * 16u + ((lane >> 3) & 1u) * 8u + (lane & 7u);
    const uint32_t a_swiz      = (a_r >> 1) & 3u;
    const uint32_t a_c16_0     = (lane >> 4) ^ a_swiz;
    const uint32_t a_c16_1     = (2u + (lane >> 4)) ^ a_swiz;
    const uint32_t ldm_tok_off = ((lane >> 4) * 8u) + (lane & 7u);
    const uint32_t ldm_c16_off = (lane >> 3) & 1u;
    const bool warp_active     = (t_warp < t_cnt);
    const uint32_t w_cnt       = warp_active ? min(64u, t_cnt - t_warp) : 0u;
    const uint32_t w_ns2       = (w_cnt + 15u) >> 4;

    #pragma unroll 1
    for (uint32_t s = 0u; s < 4u; ++s) {
        float d0[8], d1[8], d2[8], d3[8];
        #pragma unroll
        for (int ns = 0; ns < 8; ++ns) { d0[ns] = 0.0f; d1[ns] = 0.0f; d2[ns] = 0.0f; d3[ns] = 0.0f; }

        const uint64_t w_s_base = ((uint64_t)s * 2048ull + e_block + w_r) * 256ull + (uint64_t)w_c16 * 16ull;

        #pragma unroll
        for (uint32_t step = 0u; step < 4u; ++step) {
            const uint32_t stage = step & 1u;
            const uint32_t next  = stage ^ 1u;
            const uint32_t k0_16 = step * 4u;

            if (step < 3u) {
                cp_async_ca_16(&smem.comp.w[next][w_r][w_c16_s * 4u],
                               up_w_data + w_s_base + (uint64_t)(step + 1u) * 64ull, 16);
                if (step == 0u && s > 0u) {
                    cp_async_cg_16_hint(&smem.comp.xn[xn_t0][xn_c16_s0 * 16u],
                                        xn_fp8 + ((uint64_t)(t_block + min(xn_t0, t_last)) * 4ull + s) * 2048ull + e_block + w_c16 * 16u,
                                        (xn_t0 < t_cnt) ? 16 : 0, ef_pol);
                    cp_async_cg_16_hint(&smem.comp.xn[xn_t1][xn_c16_s1 * 16u],
                                        xn_fp8 + ((uint64_t)(t_block + min(xn_t1, t_last)) * 4ull + s) * 2048ull + e_block + w_c16 * 16u,
                                        (xn_t1 < t_cnt) ? 16 : 0, ef_pol);
                }
                cp_async_commit();
            } else if (s + 1u < 4u) {
                cp_async_ca_16(&smem.comp.w[0][w_r][w_c16_s * 4u],
                               up_w_data + ((uint64_t)(s + 1u) * 2048ull + e_block + w_r) * 256ull + (uint64_t)w_c16 * 16ull, 16);
                cp_async_commit();
            }

            if (warp_active) {
                uint32_t a0, a1, a2, a3;
                /* ks = 0 */
                hc_ldmatrix_x4(a0, a1, a2, a3,
                    (uint32_t)__cvta_generic_to_shared(&smem.comp.w[stage][a_r][a_c16_0 * 4u]));
                #pragma unroll
                for (uint32_t ns2 = 0u; ns2 < 4u; ++ns2) {
                    if (ns2 < w_ns2) {
                        const uint32_t ns0 = ns2 * 2u;
                        const uint32_t b_row = t_warp + ns0 * 8u + ldm_tok_off;
                        const uint32_t b_c16 = (k0_16 + ldm_c16_off) ^ (b_row & 7u);
                        uint32_t b0_a, b1_a, b0_b, b1_b;
                        hc_ldmatrix_x4(b0_a, b1_a, b0_b, b1_b,
                            (uint32_t)__cvta_generic_to_shared(&smem.comp.lo[b_row][b_c16 * 4u]));
                        mma_m16n8k32_e4m3_f32(d0[ns0+0u], d1[ns0+0u], d2[ns0+0u], d3[ns0+0u], a0, a1, a2, a3, b0_a, b1_a);
                        mma_m16n8k32_e4m3_f32(d0[ns0+1u], d1[ns0+1u], d2[ns0+1u], d3[ns0+1u], a0, a1, a2, a3, b0_b, b1_b);
                    }
                }
                /* ks = 1 */
                hc_ldmatrix_x4(a0, a1, a2, a3,
                    (uint32_t)__cvta_generic_to_shared(&smem.comp.w[stage][a_r][a_c16_1 * 4u]));
                #pragma unroll
                for (uint32_t ns2 = 0u; ns2 < 4u; ++ns2) {
                    if (ns2 < w_ns2) {
                        const uint32_t ns0 = ns2 * 2u;
                        const uint32_t b_row = t_warp + ns0 * 8u + ldm_tok_off;
                        const uint32_t b_c16 = (k0_16 + 2u + ldm_c16_off) ^ (b_row & 7u);
                        uint32_t b0_a, b1_a, b0_b, b1_b;
                        hc_ldmatrix_x4(b0_a, b1_a, b0_b, b1_b,
                            (uint32_t)__cvta_generic_to_shared(&smem.comp.lo[b_row][b_c16 * 4u]));
                        mma_m16n8k32_e4m3_f32(d0[ns0+0u], d1[ns0+0u], d2[ns0+0u], d3[ns0+0u], a0, a1, a2, a3, b0_a, b1_a);
                        mma_m16n8k32_e4m3_f32(d0[ns0+1u], d1[ns0+1u], d2[ns0+1u], d3[ns0+1u], a0, a1, a2, a3, b0_b, b1_b);
                    }
                }
            }

            if (step < 3u) {
                cp_async_wait_all();
                __syncthreads();
            }
        }

        if (warp_active) {
            const float ws0 = __ldg(up_w_scales + s * 2048u + e0);
            const float ws1 = __ldg(up_w_scales + s * 2048u + e1);
            #pragma unroll
            for (int ns = 0; ns < 8; ++ns) {
                const uint32_t la = t_warp + (uint32_t)ns * 8u + tid4 * 2u;
                if (la < t_cnt) {
                    const float lsa = __ldg(lo_sc + t_block + la);
                    const uint32_t xsw = (la & 6u) << 3;
                    const float u0 = __bfloat162float(__float2bfloat16_rn(d0[ns]));
                    const float u2 = __bfloat162float(__float2bfloat16_rn(d2[ns]));
                    mix0[ns] = fmaf(fast_sigmoid_f32(u0 * ws0 * lsa), e4m3_to_f32(smem.comp.xn[la][lr0 ^ xsw]), mix0[ns]);
                    mix2[ns] = fmaf(fast_sigmoid_f32(u2 * ws1 * lsa), e4m3_to_f32(smem.comp.xn[la][lr1 ^ xsw]), mix2[ns]);
                }
                if (la + 1u < t_cnt) {
                    const float lsb = __ldg(lo_sc + t_block + la + 1u);
                    const uint32_t xsw = ((la + 1u) & 6u) << 3;
                    const float u1 = __bfloat162float(__float2bfloat16_rn(d1[ns]));
                    const float u3 = __bfloat162float(__float2bfloat16_rn(d3[ns]));
                    mix1[ns] = fmaf(fast_sigmoid_f32(u1 * ws0 * lsb), e4m3_to_f32(smem.comp.xn[la + 1u][lr0 ^ xsw]), mix1[ns]);
                    mix3[ns] = fmaf(fast_sigmoid_f32(u3 * ws1 * lsb), e4m3_to_f32(smem.comp.xn[la + 1u][lr1 ^ xsw]), mix3[ns]);
                }
            }
        }
        if (s + 1u < 4u) {
            cp_async_wait_all();
        }
        __syncthreads();
    }

    /* Transpose mix -> smem.ep[128][68] (reusing dead smem.comp!) -> coalesced 128-bit stores! */
    if (warp_active) {
        #pragma unroll
        for (int ns = 0; ns < 8; ++ns) {
            const uint32_t la = t_warp + (uint32_t)ns * 8u + tid4 * 2u;
            if (la < t_cnt) {
                const float osca = 0.25f * __ldg(xn_scales + t_block + la);
                smem.ep[la][lr0] = mix0[ns] * osca;
                smem.ep[la][lr1] = mix2[ns] * osca;
            }
            if (la + 1u < t_cnt) {
                const float oscb = 0.25f * __ldg(xn_scales + t_block + la + 1u);
                smem.ep[la + 1u][lr0] = mix1[ns] * oscb;
                smem.ep[la + 1u][lr1] = mix3[ns] * oscb;
            }
        }
    }
    __syncthreads();

    if (dst_bf16) {
        const uint32_t c8 = (tid & 7u) * 8u;
        #pragma unroll
        for (uint32_t step = 0u; step < 4u; ++step) {
            const uint32_t r_loc = step * 32u + (tid >> 3);
            if (r_loc < t_cnt) {
                const float4 f0 = *(const float4*)&smem.ep[r_loc][c8 + 0u];
                const float4 f1 = *(const float4*)&smem.ep[r_loc][c8 + 4u];
                const uint2 b0 = pack_bf16x4(f0);
                const uint2 b1 = pack_bf16x4(f1);
                *(uint4*)(dst_bf16 + (uint64_t)(t_block + r_loc) * 2048ull + e_block + c8) = make_uint4(b0.x, b0.y, b1.x, b1.y);
            }
        }
    }
    if (dst_mixed_f32) {
        const uint32_t c4 = (tid & 15u) * 4u;
        #pragma unroll
        for (uint32_t step = 0u; step < 8u; ++step) {
            const uint32_t r_loc = step * 16u + (tid >> 4);
            if (r_loc < t_cnt) {
                *(float4*)(dst_mixed_f32 + (uint64_t)(t_block + r_loc) * 2048ull + e_block + c4) = *(const float4*)&smem.ep[r_loc][c4];
            }
        }
    }
}

static __device__ __forceinline__ void hc_cp_async_wait_1() {
    asm volatile("cp.async.wait_group 1;\n" ::: "memory");
}

/* ============================================================================
 * Fast SM121 QMMA.16832 FP8 TC HC Up + Sigmoid + 4-Stream Mix Prefill v3 (Sprint 26A-2)
 * - Flips MMA to M=T (T_TILE=64), N=E (E_TILE=128), K=256 (rank), Block=256 (2 T x 4 E warps, 32x32/warp):
 *   * 2 CTAs/SM GUARANTEED: 40,960 B SMEM (+1 KiB = 41,984 B, 2*41,984 < 100 KiB MaxShared) vs 1 CTA/SM before!
 *   * 2x fewer global lo_fp8 loads (16 E-blocks vs 32) & 20% fewer LDSM per QMMA (32 vs 40 for 64 QMMAs)!
 *   * 16x fewer lo_sc loads (4 regs cached across all 4 streams), 2x fewer xn LDS + FP8 converts (LDS.U16 + fp8x2_to_f32x2),
 *     2x fewer BF16 round ops (__float22bfloat162_rn -> bit-exact to v2/cuBLASLt BF16!).
 *   * Zero xn stall: cp.async.wait_group 1 overlaps xn(s) behind 32 QMMAs (steps 2+3) and w[0](s+1) behind step 3 + epilogue!
 * ============================================================================ */
static __global__ void __launch_bounds__(256, 2) hc_up_mix_prefill_fp8_tc_fast_kernel(
    __nv_bfloat16* __restrict__ dst_bf16,
    float* __restrict__ dst_mixed_f32,
    const uint8_t* __restrict__ lo_fp8,
    const float* __restrict__ lo_sc,
    const uint8_t* __restrict__ up_w_data,
    const float* __restrict__ up_w_scales,
    const uint8_t* __restrict__ xn_fp8,
    const float* __restrict__ xn_scales,
    uint32_t T)
{
    const uint32_t e_block = blockIdx.x * 128u;
    const uint32_t t_block = blockIdx.y * 64u;
    if (t_block >= T) return;
    const uint32_t t_cnt  = min(64u, T - t_block);
    const uint32_t t_last = t_cnt - 1u;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gid  = lane >> 2;
    const uint32_t tid4 = lane & 3u;

    const uint32_t tw     = warp >> 2;        /* 0: tokens 0..31, 1: tokens 32..63 */
    const uint32_t ew     = warp & 3u;        /* 0..3: 32 hidden cols each = 128 cols */
    const uint32_t t_warp = tw * 32u;
    const uint32_t e_warp = ew * 32u;

    __shared__ union {
        struct {
            alignas(16) uint32_t lo[64][64];    /* 16,384 B: 64 tok x 256 FP8, XOR c16^(r&7) */
            alignas(16) uint32_t w[2][128][16]; /* 16,384 B: 2 stages x 128 E-rows x 64 FP8, XOR c16^((r>>1)&3) */
            alignas(16) uint8_t  xn[64][128];   /*  8,192 B: 64 tok x 128 FP8, XOR c16^(r&7) */
        } comp;                                 /* 40,960 B total */
        alignas(16) float ep[64][132];          /* 33,792 B: 64 tok x 128 FP32 coalesced staging */
    } smem;

    const uint32_t lo_t_base = tid >> 4;        /* 0..15 */
    const uint32_t lo_c16    = tid & 15u;       /* 0..15 (x 16B = 256B/row) */
    const uint32_t w_r0      = tid >> 2;        /* 0..63 */
    const uint32_t w_r1      = w_r0 + 64u;      /* 64..127 */
    const uint32_t w_c16     = tid & 3u;        /* 0..3 (x 16B = 64B/row) */
    const uint32_t w_c16_s   = w_c16 ^ ((w_r0 >> 1) & 3u);
    const uint32_t xn_t0     = tid >> 3;        /* 0..31 */
    const uint32_t xn_t1     = xn_t0 + 32u;     /* 32..63 */
    const uint32_t xn_c16    = tid & 7u;        /* 0..7 (x 16B = 128B/row) */
    const uint32_t xn_c16_s  = xn_c16 ^ (xn_t0 & 7u);
    const uint64_t ef_pol    = l2_evict_first_policy();

    /* Prologue: load ALL 64 x 256 lo_fp8 + w[0](s=0, k=0) in parallel! */
    #pragma unroll
    for (uint32_t g = 0u; g < 4u; ++g) {
        const uint32_t tl = lo_t_base + g * 16u;
        const uint32_t tg = t_block + min(tl, t_last);
        cp_async_ca_16(&smem.comp.lo[tl][(lo_c16 ^ (tl & 7u)) * 4u],
                       lo_fp8 + (uint64_t)tg * 256ull + (uint64_t)lo_c16 * 16ull,
                       (tl < t_cnt) ? 16 : 0);
    }
    cp_async_ca_16(&smem.comp.w[0][w_r0][w_c16_s * 4u],
                   up_w_data + (uint64_t)(e_block + w_r0) * 256ull + (uint64_t)w_c16 * 16ull, 16);
    cp_async_ca_16(&smem.comp.w[0][w_r1][w_c16_s * 4u],
                   up_w_data + (uint64_t)(e_block + w_r1) * 256ull + (uint64_t)w_c16 * 16ull, 16);
    cp_async_commit();

    /* Preload this thread's 4 token rows' lo_sc ONCE (cached across all 4 streams!) */
    const uint32_t tr0_0 = t_warp + gid;
    const uint32_t tr1_0 = tr0_0 + 8u;
    const uint32_t tr0_1 = tr0_0 + 16u;
    const uint32_t tr1_1 = tr0_1 + 8u;
    const float ls0_0 = (tr0_0 < t_cnt) ? __ldg(lo_sc + t_block + tr0_0) : 0.0f;
    const float ls1_0 = (tr1_0 < t_cnt) ? __ldg(lo_sc + t_block + tr1_0) : 0.0f;
    const float ls0_1 = (tr0_1 < t_cnt) ? __ldg(lo_sc + t_block + tr0_1) : 0.0f;
    const float ls1_1 = (tr1_1 < t_cnt) ? __ldg(lo_sc + t_block + tr1_1) : 0.0f;

    float mix0[2][4], mix1[2][4], mix2[2][4], mix3[2][4];
    #pragma unroll
    for (int m = 0; m < 2; ++m) {
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            mix0[m][n] = 0.0f; mix1[m][n] = 0.0f; mix2[m][n] = 0.0f; mix3[m][n] = 0.0f;
        }
    }

    const uint32_t ldm_a_t_off = ((lane >> 3) & 1u) * 8u + (lane & 7u);
    const uint32_t ldm_a_c16   = lane >> 4;
    const uint32_t ldm_b_e_off = ((lane >> 4) * 8u) + (lane & 7u);
    const uint32_t ldm_b_c16   = (lane >> 3) & 1u;
    const bool warp_active     = (t_warp < t_cnt);
    const bool m1_active       = (t_warp + 16u < t_cnt);

    const uint32_t a_row0 = t_warp + ldm_a_t_off;
    const uint32_t a_row1 = t_warp + 16u + ldm_a_t_off;
    const uint32_t a_sw0  = a_row0 & 7u;
    const uint32_t a_sw1  = a_row1 & 7u;
    const uint32_t b_row0 = e_warp + ldm_b_e_off;
    const uint32_t b_row1 = e_warp + 16u + ldm_b_e_off;
    const uint32_t b_sw0  = (b_row0 >> 1) & 3u;
    const uint32_t b_sw1  = (b_row1 >> 1) & 3u;

    cp_async_wait_all();
    __syncthreads();

    #pragma unroll 1
    for (uint32_t s = 0u; s < 4u; ++s) {
        float d0[2][4], d1[2][4], d2[2][4], d3[2][4];
        #pragma unroll
        for (int m = 0; m < 2; ++m) {
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                d0[m][n] = 0.0f; d1[m][n] = 0.0f; d2[m][n] = 0.0f; d3[m][n] = 0.0f;
            }
        }

        const uint64_t w_s_base0 = ((uint64_t)s * 2048ull + e_block + w_r0) * 256ull + (uint64_t)w_c16 * 16ull;
        const uint64_t w_s_base1 = ((uint64_t)s * 2048ull + e_block + w_r1) * 256ull + (uint64_t)w_c16 * 16ull;

        #pragma unroll
        for (uint32_t step = 0u; step < 4u; ++step) {
            const uint32_t stage = step & 1u;
            const uint32_t next  = stage ^ 1u;
            const uint32_t k0_16 = step * 4u;

            if (step < 3u) {
                const uint64_t soff = (uint64_t)(step + 1u) * 64ull;
                cp_async_ca_16(&smem.comp.w[next][w_r0][w_c16_s * 4u], up_w_data + w_s_base0 + soff, 16);
                cp_async_ca_16(&smem.comp.w[next][w_r1][w_c16_s * 4u], up_w_data + w_s_base1 + soff, 16);
                cp_async_commit();
                if (step == 2u) {
                    /* Issue xn(s) in its own group AFTER w[3]: overlaps behind BOTH step=2 and step=3! */
                    cp_async_cg_16_hint(&smem.comp.xn[xn_t0][xn_c16_s * 16u],
                                        xn_fp8 + ((uint64_t)(t_block + min(xn_t0, t_last)) * 4ull + s) * 2048ull + e_block + xn_c16 * 16u,
                                        (xn_t0 < t_cnt) ? 16 : 0, ef_pol);
                    cp_async_cg_16_hint(&smem.comp.xn[xn_t1][xn_c16_s * 16u],
                                        xn_fp8 + ((uint64_t)(t_block + min(xn_t1, t_last)) * 4ull + s) * 2048ull + e_block + xn_c16 * 16u,
                                        (xn_t1 < t_cnt) ? 16 : 0, ef_pol);
                    cp_async_commit();
                }
            } else if (s + 1u < 4u) {
                /* Issue w[0](s+1) in its own group AFTER xn(s): overlaps behind step=3 + sigmoid/mix! */
                const uint64_t wn_base0 = ((uint64_t)(s + 1u) * 2048ull + e_block + w_r0) * 256ull + (uint64_t)w_c16 * 16ull;
                const uint64_t wn_base1 = ((uint64_t)(s + 1u) * 2048ull + e_block + w_r1) * 256ull + (uint64_t)w_c16 * 16ull;
                cp_async_ca_16(&smem.comp.w[0][w_r0][w_c16_s * 4u], up_w_data + wn_base0, 16);
                cp_async_ca_16(&smem.comp.w[0][w_r1][w_c16_s * 4u], up_w_data + wn_base1, 16);
                cp_async_commit();
            }

            if (warp_active) {
                #pragma unroll
                for (uint32_t ks = 0u; ks < 2u; ++ks) {
                    uint32_t a0_0, a1_0, a2_0, a3_0;
                    uint32_t a0_1, a1_1, a2_1, a3_1;
                    const uint32_t ac0 = (k0_16 + ks * 2u + ldm_a_c16) ^ a_sw0;
                    hc_ldmatrix_x4(a0_0, a1_0, a2_0, a3_0,
                        (uint32_t)__cvta_generic_to_shared(&smem.comp.lo[a_row0][ac0 * 4u]));
                    if (m1_active) {
                        const uint32_t ac1 = (k0_16 + ks * 2u + ldm_a_c16) ^ a_sw1;
                        hc_ldmatrix_x4(a0_1, a1_1, a2_1, a3_1,
                            (uint32_t)__cvta_generic_to_shared(&smem.comp.lo[a_row1][ac1 * 4u]));
                    }

                    uint32_t b0_a, b1_a, b0_b, b1_b;
                    /* N-cols 0..15 (n = 0, 1) */
                    const uint32_t bc0 = (ks * 2u + ldm_b_c16) ^ b_sw0;
                    hc_ldmatrix_x4(b0_a, b1_a, b0_b, b1_b,
                        (uint32_t)__cvta_generic_to_shared(&smem.comp.w[stage][b_row0][bc0 * 4u]));
                    mma_m16n8k32_e4m3_f32(d0[0][0], d1[0][0], d2[0][0], d3[0][0], a0_0, a1_0, a2_0, a3_0, b0_a, b1_a);
                    mma_m16n8k32_e4m3_f32(d0[0][1], d1[0][1], d2[0][1], d3[0][1], a0_0, a1_0, a2_0, a3_0, b0_b, b1_b);
                    if (m1_active) {
                        mma_m16n8k32_e4m3_f32(d0[1][0], d1[1][0], d2[1][0], d3[1][0], a0_1, a1_1, a2_1, a3_1, b0_a, b1_a);
                        mma_m16n8k32_e4m3_f32(d0[1][1], d1[1][1], d2[1][1], d3[1][1], a0_1, a1_1, a2_1, a3_1, b0_b, b1_b);
                    }

                    /* N-cols 16..31 (n = 2, 3) */
                    const uint32_t bc1 = (ks * 2u + ldm_b_c16) ^ b_sw1;
                    hc_ldmatrix_x4(b0_a, b1_a, b0_b, b1_b,
                        (uint32_t)__cvta_generic_to_shared(&smem.comp.w[stage][b_row1][bc1 * 4u]));
                    mma_m16n8k32_e4m3_f32(d0[0][2], d1[0][2], d2[0][2], d3[0][2], a0_0, a1_0, a2_0, a3_0, b0_a, b1_a);
                    mma_m16n8k32_e4m3_f32(d0[0][3], d1[0][3], d2[0][3], d3[0][3], a0_0, a1_0, a2_0, a3_0, b0_b, b1_b);
                    if (m1_active) {
                        mma_m16n8k32_e4m3_f32(d0[1][2], d1[1][2], d2[1][2], d3[1][2], a0_1, a1_1, a2_1, a3_1, b0_a, b1_a);
                        mma_m16n8k32_e4m3_f32(d0[1][3], d1[1][3], d2[1][3], d3[1][3], a0_1, a1_1, a2_1, a3_1, b0_b, b1_b);
                    }
                }
            }

            if (step < 2u) {
                cp_async_wait_all();
                __syncthreads();
            } else if (step == 2u) {
                hc_cp_async_wait_1(); /* w[3] ready; xn(s) stays in flight! */
                __syncthreads();
            } else {
                if (s + 1u < 4u) hc_cp_async_wait_1(); /* xn(s) ready; w[0](s+1) stays in flight! */
                else             cp_async_wait_all();  /* xn(3) ready! */
                __syncthreads();
            }
        }

        if (warp_active) {
            const uint32_t xsw0_0 = (tr0_0 & 7u) << 4;
            const uint32_t xsw1_0 = (tr1_0 & 7u) << 4;
            const uint32_t xsw0_1 = (tr0_1 & 7u) << 4;
            const uint32_t xsw1_1 = (tr1_1 & 7u) << 4;
            const float* ws_s = up_w_scales + (uint64_t)s * 2048ull + e_block;

            #pragma unroll
            for (uint32_t n = 0u; n < 4u; ++n) {
                const uint32_t ec = e_warp + n * 8u + tid4 * 2u;
                const float2 ws   = __ldg((const float2*)(ws_s + ec));

                if (tr0_0 < t_cnt) {
                    const __nv_bfloat162_raw br = __float22bfloat162_rn(make_float2(d0[0][n], d1[0][n]));
                    const uint32_t bu = (uint32_t)br.x | ((uint32_t)br.y << 16);
                    const float2 xf   = fp8x2_to_f32x2(*(const uint16_t*)&smem.comp.xn[tr0_0][ec ^ xsw0_0]);
                    mix0[0][n] = fmaf(fast_sigmoid_f32(bf16x2_lo_f32(bu) * ws.x * ls0_0), xf.x, mix0[0][n]);
                    mix1[0][n] = fmaf(fast_sigmoid_f32(bf16x2_hi_f32(bu) * ws.y * ls0_0), xf.y, mix1[0][n]);
                }
                if (tr1_0 < t_cnt) {
                    const __nv_bfloat162_raw br = __float22bfloat162_rn(make_float2(d2[0][n], d3[0][n]));
                    const uint32_t bu = (uint32_t)br.x | ((uint32_t)br.y << 16);
                    const float2 xf   = fp8x2_to_f32x2(*(const uint16_t*)&smem.comp.xn[tr1_0][ec ^ xsw1_0]);
                    mix2[0][n] = fmaf(fast_sigmoid_f32(bf16x2_lo_f32(bu) * ws.x * ls1_0), xf.x, mix2[0][n]);
                    mix3[0][n] = fmaf(fast_sigmoid_f32(bf16x2_hi_f32(bu) * ws.y * ls1_0), xf.y, mix3[0][n]);
                }
                if (tr0_1 < t_cnt) {
                    const __nv_bfloat162_raw br = __float22bfloat162_rn(make_float2(d0[1][n], d1[1][n]));
                    const uint32_t bu = (uint32_t)br.x | ((uint32_t)br.y << 16);
                    const float2 xf   = fp8x2_to_f32x2(*(const uint16_t*)&smem.comp.xn[tr0_1][ec ^ xsw0_1]);
                    mix0[1][n] = fmaf(fast_sigmoid_f32(bf16x2_lo_f32(bu) * ws.x * ls0_1), xf.x, mix0[1][n]);
                    mix1[1][n] = fmaf(fast_sigmoid_f32(bf16x2_hi_f32(bu) * ws.y * ls0_1), xf.y, mix1[1][n]);
                }
                if (tr1_1 < t_cnt) {
                    const __nv_bfloat162_raw br = __float22bfloat162_rn(make_float2(d2[1][n], d3[1][n]));
                    const uint32_t bu = (uint32_t)br.x | ((uint32_t)br.y << 16);
                    const float2 xf   = fp8x2_to_f32x2(*(const uint16_t*)&smem.comp.xn[tr1_1][ec ^ xsw1_1]);
                    mix2[1][n] = fmaf(fast_sigmoid_f32(bf16x2_lo_f32(bu) * ws.x * ls1_1), xf.x, mix2[1][n]);
                    mix3[1][n] = fmaf(fast_sigmoid_f32(bf16x2_hi_f32(bu) * ws.y * ls1_1), xf.y, mix3[1][n]);
                }
            }
        }
        if (s + 1u < 4u) {
            cp_async_wait_all();
        }
        __syncthreads();
    }

    /* Stage final scaled mix into smem.ep[64][132] (reusing dead smem.comp!) -> coalesced 128-bit stores! */
    if (warp_active) {
        const float osc0_0 = (tr0_0 < t_cnt) ? (0.25f * __ldg(xn_scales + t_block + tr0_0)) : 0.0f;
        const float osc1_0 = (tr1_0 < t_cnt) ? (0.25f * __ldg(xn_scales + t_block + tr1_0)) : 0.0f;
        const float osc0_1 = (tr0_1 < t_cnt) ? (0.25f * __ldg(xn_scales + t_block + tr0_1)) : 0.0f;
        const float osc1_1 = (tr1_1 < t_cnt) ? (0.25f * __ldg(xn_scales + t_block + tr1_1)) : 0.0f;
        #pragma unroll
        for (uint32_t n = 0u; n < 4u; ++n) {
            const uint32_t ec = e_warp + n * 8u + tid4 * 2u;
            if (tr0_0 < t_cnt) *(float2*)&smem.ep[tr0_0][ec] = make_float2(mix0[0][n] * osc0_0, mix1[0][n] * osc0_0);
            if (tr1_0 < t_cnt) *(float2*)&smem.ep[tr1_0][ec] = make_float2(mix2[0][n] * osc1_0, mix3[0][n] * osc1_0);
            if (tr0_1 < t_cnt) *(float2*)&smem.ep[tr0_1][ec] = make_float2(mix0[1][n] * osc0_1, mix1[1][n] * osc0_1);
            if (tr1_1 < t_cnt) *(float2*)&smem.ep[tr1_1][ec] = make_float2(mix2[1][n] * osc1_1, mix3[1][n] * osc1_1);
        }
    }
    __syncthreads();

    if (dst_bf16) {
        const uint32_t c8     = (tid & 15u) * 8u;
        const uint32_t r_base = tid >> 4;
        #pragma unroll
        for (uint32_t step = 0u; step < 4u; ++step) {
            const uint32_t r_loc = step * 16u + r_base;
            if (r_loc < t_cnt) {
                const float4 f0 = *(const float4*)&smem.ep[r_loc][c8 + 0u];
                const float4 f1 = *(const float4*)&smem.ep[r_loc][c8 + 4u];
                const uint2 b0  = pack_bf16x4(f0);
                const uint2 b1  = pack_bf16x4(f1);
                *(uint4*)(dst_bf16 + (uint64_t)(t_block + r_loc) * 2048ull + e_block + c8) = make_uint4(b0.x, b0.y, b1.x, b1.y);
            }
        }
    }
    if (dst_mixed_f32) {
        const uint32_t c4     = (tid & 31u) * 4u;
        const uint32_t r_base = tid >> 5;
        #pragma unroll
        for (uint32_t step = 0u; step < 8u; ++step) {
            const uint32_t r_loc = step * 8u + r_base;
            if (r_loc < t_cnt) {
                *(float4*)(dst_mixed_f32 + (uint64_t)(t_block + r_loc) * 2048ull + e_block + c4) = *(const float4*)&smem.ep[r_loc][c4];
            }
        }
    }
}

static bool hc_up_fast_enabled() {
    static int cached = -1;
    if (cached < 0) {
        const char* e = std::getenv("SPARKLES_HC_UP_FAST");
        cached = (e && e[0] == '0' && e[1] == '\0') ? 0 : 1;
    }
    return cached != 0;
}

static void ensure_hc_up_fast_carveout() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return;
    static std::mutex s_mu;
    static int s_dev = -1;
    std::lock_guard<std::mutex> lk(s_mu);
    if (s_dev != dev) {
        cudaFuncSetAttribute(hc_up_mix_prefill_fp8_tc_fast_kernel,
                             cudaFuncAttributePreferredSharedMemoryCarveout,
                             cudaSharedmemCarveoutMaxShared);
        s_dev = dev;
    }
}

/* Tiny L2-hot post-mix epilogue (E=2048, Grid=Tp, Block=128):
 * Reads L2-resident dst_bf16 (4.19 MiB @ strip=1024 — ZERO out_f32 buffer!) or dst_mixed_f32 ->
 * produces per-token dst_fp8 + dst_fp8_sc, exact FP32 sh_gate_logit (from 32-col partials or direct),
 * and optional dst_nvfp4_* in 1 single L2-hot pass! */
template <bool SRC_IS_BF16, bool WANT_NVFP4, bool WANT_SH_GATE, bool USE_PDL = false>
static __global__ void __launch_bounds__(128, 4) hc_post_mix_quant_shgate_kernel(
    const void* __restrict__ src_mixed,
    uint8_t* __restrict__ dst_fp8,
    float* __restrict__ dst_fp8_sc,
    __nv_bfloat16* __restrict__ dst_bf16,
    uint8_t* __restrict__ dst_nvfp4_q,
    uint8_t* __restrict__ dst_nvfp4_sf,
    float* __restrict__ dst_nvfp4_gsc,
    const __nv_bfloat16* __restrict__ sh_gate_w,
    float* __restrict__ dst_sh_gate_logit,
    uint32_t T, uint32_t Tp,
    bool discard_src = false,
    const uint8_t* __restrict__ discard_xn_fp8 = nullptr,
    uint32_t pdl_zero = 0u)
{
    const uint32_t t = blockIdx.x;
    if (t >= Tp) return;
    const uint32_t tid = threadIdx.x; /* 0..127 -> 16 contiguous elements */

    if (t >= T) {
        if (dst_fp8) {
            ((uint4*)(dst_fp8 + (uint64_t)t * 2048ull))[tid] = make_uint4(0u, 0u, 0u, 0u);
            if (tid == 0u) dst_fp8_sc[t] = 1.0f;
        }
        return;
    }

    uint4 gw0{}, gw1{};
    if constexpr (WANT_SH_GATE) {
        gw0 = __ldg((const uint4*)(sh_gate_w + tid * 16u));
        gw1 = __ldg((const uint4*)(sh_gate_w + tid * 16u + 8u));
    }
    if constexpr (USE_PDL) {
        pdl_wait_fenced(pdl_zero);
    }

    const uint64_t ef_pol = l2_evict_first_policy();
    float4 m0, m1, m2, m3;
    if constexpr (SRC_IS_BF16) {
        uint4 u0, u1;
        ld_evict_first_256b_u8((const __nv_bfloat16*)src_mixed + (uint64_t)t * 2048ull + (uint64_t)tid * 16ull, ef_pol, u0, u1);
        m0 = make_float4(bf16x2_lo_f32(u0.x), bf16x2_hi_f32(u0.x), bf16x2_lo_f32(u0.y), bf16x2_hi_f32(u0.y));
        m1 = make_float4(bf16x2_lo_f32(u0.z), bf16x2_hi_f32(u0.z), bf16x2_lo_f32(u0.w), bf16x2_hi_f32(u0.w));
        m2 = make_float4(bf16x2_lo_f32(u1.x), bf16x2_hi_f32(u1.x), bf16x2_lo_f32(u1.y), bf16x2_hi_f32(u1.y));
        m3 = make_float4(bf16x2_lo_f32(u1.z), bf16x2_hi_f32(u1.z), bf16x2_lo_f32(u1.w), bf16x2_hi_f32(u1.w));
    } else {
        const float* sp = (const float*)src_mixed + (uint64_t)t * 2048ull + (uint64_t)tid * 16ull;
        uint4 a0, a1, a2, a3;
        ld_evict_first_256b_u8(sp + 0u, ef_pol, a0, a1);
        ld_evict_first_256b_u8(sp + 8u, ef_pol, a2, a3);
        m0 = make_float4(__uint_as_float(a0.x), __uint_as_float(a0.y), __uint_as_float(a0.z), __uint_as_float(a0.w));
        m1 = make_float4(__uint_as_float(a1.x), __uint_as_float(a1.y), __uint_as_float(a1.z), __uint_as_float(a1.w));
        m2 = make_float4(__uint_as_float(a2.x), __uint_as_float(a2.y), __uint_as_float(a2.z), __uint_as_float(a2.w));
        m3 = make_float4(__uint_as_float(a3.x), __uint_as_float(a3.y), __uint_as_float(a3.z), __uint_as_float(a3.w));
        if (dst_bf16) {
            const uint2 b0 = pack_bf16x4(m0), b1 = pack_bf16x4(m1);
            const uint2 b2 = pack_bf16x4(m2), b3 = pack_bf16x4(m3);
            uint4* bd = (uint4*)(dst_bf16 + (uint64_t)t * 2048ull + (uint64_t)tid * 16ull);
            bd[0] = make_uint4(b0.x, b0.y, b1.x, b1.y);
            bd[1] = make_uint4(b2.x, b2.y, b3.x, b3.y);
        }
    }

    float bmax = fmaxf(fmaxf(fabsf(m0.x), fabsf(m0.y)), fmaxf(fabsf(m0.z), fabsf(m0.w)));
    bmax = fmaxf(bmax, fmaxf(fmaxf(fabsf(m1.x), fabsf(m1.y)), fmaxf(fabsf(m1.z), fabsf(m1.w))));
    bmax = fmaxf(bmax, fmaxf(fmaxf(fabsf(m2.x), fabsf(m2.y)), fmaxf(fabsf(m2.z), fabsf(m2.w))));
    bmax = fmaxf(bmax, fmaxf(fmaxf(fabsf(m3.x), fabsf(m3.y)), fmaxf(fabsf(m3.z), fabsf(m3.w))));

    float rmax = bmax;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xffffffffu, rmax, off));

    __shared__ float s_max[4];
    __shared__ float s_dot[4];
    if ((tid & 31u) == 0u) s_max[tid >> 5] = rmax;

    if constexpr (WANT_SH_GATE) {
        float d = bf16_oct_dot(gw0, m0, m1) + bf16_oct_dot(gw1, m2, m3);
        d = warp_sum(d);
        if ((tid & 31u) == 0u) s_dot[tid >> 5] = d;
    }
    __syncthreads();

    /* Only discard src_mixed when caller proved it is strictly dead temporary scratch (tmp_bf16),
     * and discard dead xn_fp8 (8 KiB = 64 CTA-private 128B lines) after hc_up_mix has completed. */
    if (discard_src) {
        if constexpr (SRC_IS_BF16) {
            if (tid < 32u) l2_discard_128b((const uint8_t*)src_mixed + (uint64_t)t * 4096ull + (uint64_t)tid * 128ull);
        } else {
            if (tid < 64u) l2_discard_128b((const uint8_t*)src_mixed + (uint64_t)t * 8192ull + (uint64_t)tid * 128ull);
        }
    }
    if (discard_xn_fp8 != nullptr && tid < 64u) {
        l2_discard_128b(discard_xn_fp8 + (uint64_t)t * 8192ull + (uint64_t)tid * 128ull);
    }

    if constexpr (WANT_SH_GATE) {
        if (tid == 0u) dst_sh_gate_logit[t] = s_dot[0] + s_dot[1] + s_dot[2] + s_dot[3];
    }
    const float mx = fmaxf(fmaxf(s_max[0], s_max[1]), fmaxf(s_max[2], s_max[3]));

    if (dst_fp8) {
        const float sc_fp8 = mx * (1.0f / 448.0f);
        const float fp8_sc = (sc_fp8 > 1e-30f) ? sc_fp8 : 1.0f;
        if (tid == 0u) dst_fp8_sc[t] = fp8_sc;
        const float inv_s = fast_rcp_f32(fp8_sc);
        const uint32_t q0 = dev_float4_to_e4m3x4_rn(make_float4(m0.x * inv_s, m0.y * inv_s, m0.z * inv_s, m0.w * inv_s));
        const uint32_t q1 = dev_float4_to_e4m3x4_rn(make_float4(m1.x * inv_s, m1.y * inv_s, m1.z * inv_s, m1.w * inv_s));
        const uint32_t q2 = dev_float4_to_e4m3x4_rn(make_float4(m2.x * inv_s, m2.y * inv_s, m2.z * inv_s, m2.w * inv_s));
        const uint32_t q3 = dev_float4_to_e4m3x4_rn(make_float4(m3.x * inv_s, m3.y * inv_s, m3.z * inv_s, m3.w * inv_s));
        ((uint4*)(dst_fp8 + (uint64_t)t * 2048ull))[tid] = make_uint4(q0, q1, q2, q3);
    }

    if constexpr (WANT_NVFP4) {
        const float g_raw = mx * (1.0f / (6.0f * 448.0f));
        const float g_x = (g_raw > 1e-30f) ? g_raw : 1.0f;
        if (tid == 0u) dst_nvfp4_gsc[t] = g_x;
        uint8_t* sfrow = dst_nvfp4_sf + (uint64_t)t * 128ull;
        uint2*   qrow  = (uint2*)(dst_nvfp4_q + (uint64_t)t * 1024ull);
        if (bmax <= 0.0f) {
            sfrow[tid] = 0u;
            qrow[tid] = make_uint2(0u, 0u);
        } else {
            uint8_t sc = dev_float_to_ue4m3_rn(bmax * fast_rcp_f32(6.0f * g_x));
            if (sc == 0u) sc = 1u;
            sfrow[tid] = sc;
            const float inv_gs = fast_rcp_f32(g_x * e4m3_to_f32(sc));
            const uint32_t b0 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(m0.x * inv_gs, m0.y * inv_gs), __NV_E2M1, cudaRoundNearest);
            const uint32_t b1 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(m0.z * inv_gs, m0.w * inv_gs), __NV_E2M1, cudaRoundNearest);
            const uint32_t b2 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(m1.x * inv_gs, m1.y * inv_gs), __NV_E2M1, cudaRoundNearest);
            const uint32_t b3 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(m1.z * inv_gs, m1.w * inv_gs), __NV_E2M1, cudaRoundNearest);
            const uint32_t b4 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(m2.x * inv_gs, m2.y * inv_gs), __NV_E2M1, cudaRoundNearest);
            const uint32_t b5 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(m2.z * inv_gs, m2.w * inv_gs), __NV_E2M1, cudaRoundNearest);
            const uint32_t b6 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(m3.x * inv_gs, m3.y * inv_gs), __NV_E2M1, cudaRoundNearest);
            const uint32_t b7 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(m3.z * inv_gs, m3.w * inv_gs), __NV_E2M1, cudaRoundNearest);
            qrow[tid] = make_uint2(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24),
                                   b4 | (b5 << 8) | (b6 << 16) | (b7 << 24));
        }
    }
}

/* Fused HC Up (FP8_ROW, K=rank=128*m) + Sigmoid + 4-Stream Mix for Decode (T<=8, hc=4):
 * - 8 lanes/row x 4 streams/warp = 100% lane utilization (vs 50% idle in gemv_shortk_fp8 on K=128!)
 * - Exact 128-byte coalesced streaming load per stream row (uint4 x 8 lanes).
 * - Zero intermediate d_up DRAM write/read + eliminates 81 hc_mix_rows launches/tok!
 * Grid = (E + 7) / 8, Block = 256 (8 warps = 8 dims/CTA). ZERO spills! */
template <int ROWS>
static __global__ void __launch_bounds__(256) hc_up_mix_fp8_kernel(
    float* __restrict__ mixed,
    const uint8_t* __restrict__ w_data,
    const float* __restrict__ w_scales,
    const float* __restrict__ lo,
    const float* __restrict__ xn,
    uint32_t T, uint32_t E, uint32_t rank,
    uint32_t zero_opaque = 0u)
{
    __shared__ float s_lo[ROWS][256];
    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t s     = lane >> 3;  /* 0..3 = HC stream */
    const uint32_t lane8 = lane & 7u;  /* 0..7 = 8 lanes per 128B row */
    const uint32_t d     = blockIdx.x * 8u + warp;

    if constexpr (ROWS == 1) {
        const bool valid_d = (d < E);
        const uint32_t r = valid_d ? (s * E + d) : 0u;
        const uint64_t pol = l2_evict_first_policy();
        /* Prefetch 100% of K=128 FP8 weights & row scale BEFORE pdl_wait_fenced! */
        const uint4 wv0 = valid_d ? ld_evict_first_u4(w_data + (uint64_t)r * rank + lane8 * 16u, pol) : make_uint4(0u, 0u, 0u, 0u);
        const float rscale = valid_d ? w_scales[r] : 0.0f;

        pdl_wait_fenced(zero_opaque);
        for (uint32_t k = tid; k < rank; k += 256u) {
            s_lo[0][k] = pdl_load_dep_f32(lo + k);
        }
        __syncthreads();
        pdl_launch_dependents();
        if (!valid_d) return;

        const float* xt0 = s_lo[0] + lane8 * 16u;
        float v = fp8_quad_dot(wv0.x, *(const float4*)(xt0 + 0u));
        v += fp8_quad_dot(wv0.y, *(const float4*)(xt0 + 4u));
        v += fp8_quad_dot(wv0.z, *(const float4*)(xt0 + 8u));
        v += fp8_quad_dot(wv0.w, *(const float4*)(xt0 + 12u));
        if (rank > 128u) {
            const uint8_t* row = w_data + (uint64_t)r * rank;
            const uint64_t pol2 = l2_evict_first_policy();
            for (uint32_t k = lane8 * 16u + 128u; k < rank; k += 128u) {
                const uint4 wv = ld_evict_first_u4(row + k, pol2);
                const float* xt = s_lo[0] + k;
                v += fp8_quad_dot(wv.x, *(const float4*)(xt + 0u));
                v += fp8_quad_dot(wv.y, *(const float4*)(xt + 4u));
                v += fp8_quad_dot(wv.z, *(const float4*)(xt + 8u));
                v += fp8_quad_dot(wv.w, *(const float4*)(xt + 12u));
            }
        }
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            v += __shfl_xor_sync(0xffffffffu, v, off);
        }
        float contrib = (lane8 == 0u) ? (dev_sigmoid(v * rscale) * xn[(uint64_t)s * E + d]) : 0.0f;
        contrib += __shfl_xor_sync(0xffffffffu, contrib, 8);
        contrib += __shfl_xor_sync(0xffffffffu, contrib, 16);
        if (lane == 0u) {
            mixed[d] = contrib * 0.25f;
        }
    } else {
        for (int t = 0; t < ROWS; ++t) {
            if (t < (int)T) {
                for (uint32_t k = tid; k < rank; k += 256u) {
                    s_lo[t][k] = lo[(uint64_t)t * rank + k];
                }
            }
        }
        __syncthreads();
        if (d >= E) return;

        const uint32_t r = s * E + d;
        const uint8_t* row = w_data + (uint64_t)r * rank;
        const float rscale = w_scales[r];

        float acc[ROWS];
        #pragma unroll
        for (int t = 0; t < ROWS; ++t) acc[t] = 0.0f;

        const uint64_t pol = l2_evict_first_policy();
        for (uint32_t k = lane8 * 16u; k < rank; k += 128u) {
            const uint4 wv = ld_evict_first_u4(row + k, pol);
            #pragma unroll
            for (int t = 0; t < ROWS; ++t) {
                if (t < (int)T) {
                    const float* xt = s_lo[t] + k;
                    acc[t] += fp8_quad_dot(wv.x, *(const float4*)(xt + 0u));
                    acc[t] += fp8_quad_dot(wv.y, *(const float4*)(xt + 4u));
                    acc[t] += fp8_quad_dot(wv.z, *(const float4*)(xt + 8u));
                    acc[t] += fp8_quad_dot(wv.w, *(const float4*)(xt + 12u));
                }
            }
        }

        #pragma unroll
        for (int t = 0; t < ROWS; ++t) {
            if (t < (int)T) {
                float v = acc[t];
                #pragma unroll
                for (int off = 4; off > 0; off >>= 1) {
                    v += __shfl_xor_sync(0xffffffffu, v, off);
                }
                float contrib = (lane8 == 0u) ? (dev_sigmoid(v * rscale) * xn[((uint64_t)t * 4u + s) * E + d]) : 0.0f;
                contrib += __shfl_xor_sync(0xffffffffu, contrib, 8);
                contrib += __shfl_xor_sync(0xffffffffu, contrib, 16);
                if (lane == 0u) {
                    mixed[(uint64_t)t * E + d] = contrib * 0.25f;
                }
            }
        }
    }
}

static __global__ void hc_mix_rows_kernel(
    float* __restrict__ mixed,
    const float* __restrict__ up_logits,
    const float* __restrict__ xn,
    uint32_t E, uint32_t hc)
{
    const uint32_t t = blockIdx.y;
    const float inv_hc = 1.0f / (float)hc;
    if ((E & 3u) == 0u) {
        const uint32_t d4 = blockIdx.x * blockDim.x + threadIdx.x;
        const uint32_t E4 = E >> 2;
        if (d4 >= E4) return;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint32_t s = 0; s < hc; ++s) {
            const uint64_t off4 = ((uint64_t)t * hc + s) * E4 + d4;
            const float4 u = ((const float4*)up_logits)[off4];
            const float4 x = ((const float4*)xn)[off4];
            a0 = fmaf(dev_sigmoid(u.x), x.x, a0);
            a1 = fmaf(dev_sigmoid(u.y), x.y, a1);
            a2 = fmaf(dev_sigmoid(u.z), x.z, a2);
            a3 = fmaf(dev_sigmoid(u.w), x.w, a3);
        }
        ((float4*)mixed)[(uint64_t)t * E4 + d4] = make_float4(a0 * inv_hc, a1 * inv_hc, a2 * inv_hc, a3 * inv_hc);
    } else {
        const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
        if (d >= E) return;
        float acc = 0.0f;
        for (uint32_t s = 0; s < hc; ++s) {
            const uint64_t idx = ((uint64_t)t * hc + s) * E + d;
            acc += dev_sigmoid(up_logits[idx]) * xn[idx];
        }
        mixed[(uint64_t)t * E + d] = acc * inv_hc;
    }
}

static __global__ void hc_combine_kernel(
    float* __restrict__ R,
    const float* __restrict__ blk,
    const float* __restrict__ inj_logits,
    uint32_t E, uint32_t hc)
{
    const uint32_t d = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t t = blockIdx.y;
    if (d >= E) return;
    const float b = blk[(uint64_t)t * E + d];
    for (uint32_t s = 0; s < hc; ++s) {
        const float w_inj = 2.0f * dev_sigmoid(inj_logits[(uint64_t)t * hc + s] / (float)hc);
        R[((uint64_t)t * hc + s) * E + d] += w_inj * b;
    }
}

/* ============================================================================
 * 9. MTP (Multi-Token Prediction) Kernels
 * ============================================================================ */

/*
 * Normalize embed(next_tokens[t]) with pre_fc_norm_embedding (len E),
 * and normalize R_pre[t, 0..hc*E-1] with pre_fc_norm_hidden (SINGLE RMS over ALL hc*E elements!).
 * Grid: (2, T), Block: 256. blockIdx.x == 0 => embedding, blockIdx.x == 1 => hidden.
 */
static __global__ void mtp_prep_norms_kernel(
    float* __restrict__ en_out,
    float* __restrict__ hn_out,
    const __nv_bfloat16* __restrict__ embed,
    const int32_t* __restrict__ next_tokens,
    const float* __restrict__ R_pre,
    const float* __restrict__ ge,
    const float* __restrict__ gh,
    uint32_t E, uint32_t hc, uint32_t vocab_size, float eps,
    const __nv_bfloat16* __restrict__ vis_emb = nullptr,
    const int32_t* __restrict__ vis_row_map = nullptr)
{
    const uint32_t is_hid = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    __shared__ float red[32];

    if (!is_hid) {
        const __nv_bfloat16* erow = nullptr;
        const int32_t vr = (vis_emb && vis_row_map) ? vis_row_map[t] : -1;
        if (vr >= 0) {
            erow = vis_emb + (uint64_t)(uint32_t)vr * E;
        } else {
            int32_t tok = next_tokens[t];
            if (tok < 0 || (uint32_t)tok >= vocab_size) tok = 0;
            erow = embed + (uint64_t)(uint32_t)tok * E;
        }
        float ss = 0.0f;
        for (uint32_t i = tid; i < E; i += blockDim.x) {
            const float v = __bfloat162float(erow[i]);
            ss += v * v;
        }
        const float inv = rsqrtf(block_sum(ss, red) / (float)E + eps);
        for (uint32_t i = tid; i < E; i += blockDim.x) {
            en_out[(uint64_t)t * E + i] = __bfloat162float(erow[i]) * inv * ge[i];
        }
    } else {
        const uint32_t hc_dim = hc * E;
        const float* rrow = R_pre + (uint64_t)t * hc_dim;
        float ss = 0.0f;
        for (uint32_t i = tid; i < hc_dim; i += blockDim.x) {
            const float v = rrow[i];
            ss += v * v;
        }
        const float inv = rsqrtf(block_sum(ss, red) / (float)hc_dim + eps);
        for (uint32_t i = tid; i < hc_dim; i += blockDim.x) {
            hn_out[(uint64_t)t * hc_dim + i] = rrow[i] * inv * gh[i];
        }
    }
}

static __global__ void mtp_combine_streams_kernel(
    float* __restrict__ mtp_R,
    const float* __restrict__ ep,
    const float* __restrict__ hp,
    uint32_t T, uint32_t E, uint32_t hc)
{
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t total = (uint64_t)T * hc * E;
    if (i >= total) return;
    const uint32_t d = (uint32_t)(i % E);
    const uint32_t t = (uint32_t)(i / ((uint64_t)hc * E));
    mtp_R[i] = ep[(uint64_t)t * E + d] + hp[i];
}

/* Full-cycle MTP CUDA Graph control helpers (1-thread device state transitions, zero host sync!) */
static __global__ void mtp_init_cycle_kernel(
    MtpCycleState* __restrict__ st,
    const MtpCycleInput* __restrict__ in)
{
    st->vtoks[0]      = in->cur_tok;
    st->pos0          = in->pos0;
    st->n_acc         = 0u;
    st->rope_delta    = in->rope_delta;
    st->ignore_eos    = in->ignore_eos;
    st->spec_stop_tok = in->spec_stop_tok;
}

static __global__ void mtp_set_draft_ctrl_kernel(
    DecodeControl* __restrict__ ctrl,
    const MtpCycleState* __restrict__ st,
    uint32_t d)
{
    ctrl->token_id   = st->vtoks[d];
    ctrl->pos        = st->pos0 - 1u + d;
    ctrl->rope_delta = st->rope_delta;
}

static __global__ void mtp_set_verify_ctrl_kernel(
    DecodeControl* __restrict__ ctrl,
    const MtpCycleState* __restrict__ st)
{
    ctrl->token_id   = st->vtoks[0];
    ctrl->pos        = st->pos0;
    ctrl->rope_delta = st->rope_delta;
}

static __global__ void mtp_eval_accept_kernel(
    MtpCycleState* __restrict__ st,
    uint32_t* __restrict__ d_n_acc,
    uint32_t kd,
    int32_t eos0,
    int32_t eos1)
{
    const bool ignore_eos = (st->ignore_eos != 0u);
    const int32_t spec_stop = st->spec_stop_tok;
    uint32_t na = 0u;
    while (na < kd && st->ver_argmax[na] == st->vtoks[na + 1u]) {
        const int32_t t = st->ver_argmax[na];
        if (!ignore_eos && ((eos0 >= 0 && t == eos0) || (eos1 >= 0 && t == eos1))) break;
        if (spec_stop >= 0 && t == spec_stop) break;
        ++na;
    }
    st->n_acc  = na;
    d_n_acc[0] = na;
}

static __global__ void mul_diag_scale_kernel(
    float* __restrict__ out,
    const float* __restrict__ x,
    const float* __restrict__ dscale,
    uint32_t T, uint32_t K)
{
    const uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t n = (uint64_t)T * K;
    if (i < n) out[i] = x[i] * dscale[i % K];
}

template <bool SRC_IS_BF16>
static __global__ void gather_rows_to_f32_kernel(
    float* __restrict__ dst_f32,
    const void* __restrict__ src,
    const uint32_t* __restrict__ row_indices,
    uint32_t row_elems)
{
    const uint32_t r = blockIdx.y;
    const uint32_t src_row = row_indices[r];
    const uint32_t c4 = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t n4 = row_elems >> 2;
    if (c4 < n4) {
        const uint64_t src_off4 = (uint64_t)src_row * n4 + c4;
        const uint64_t dst_off4 = (uint64_t)r * n4 + c4;
        if constexpr (SRC_IS_BF16) {
            const uint2 b = ((const uint2*)src)[src_off4];
            ((float4*)dst_f32)[dst_off4] = make_float4(
                bf16x2_lo_f32(b.x), bf16x2_hi_f32(b.x),
                bf16x2_lo_f32(b.y), bf16x2_hi_f32(b.y));
        } else {
            ((float4*)dst_f32)[dst_off4] = ((const float4*)src)[src_off4];
        }
    }
    const uint32_t tail_base = n4 << 2;
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tail_base + tid < row_elems) {
        const uint32_t c = tail_base + tid;
        const uint64_t src_off = (uint64_t)src_row * row_elems + c;
        const uint64_t dst_off = (uint64_t)r * row_elems + c;
        if constexpr (SRC_IS_BF16) {
            dst_f32[dst_off] = __bfloat162float(((const __nv_bfloat16*)src)[src_off]);
        } else {
            dst_f32[dst_off] = ((const float*)src)[src_off];
        }
    }
}

/* ============================================================================
 * Host Launchers (kernels_prefill_hc.cu)
 * ============================================================================ */

void launch_mul_diag_scale(
    float* out, const float* x, const float* dscale, uint32_t T, uint32_t K, cudaStream_t stream)
{
    const uint64_t n = (uint64_t)T * K;
    mul_diag_scale_kernel<<<(n + 255u) / 256u, 256, 0, stream>>>(out, x, dscale, T, K);
}

void launch_f32_to_bf16(
    __nv_bfloat16* dst, const float* src, uint64_t n, cudaStream_t stream)
{
    f32_to_bf16_kernel<<<((n >> 2) + 256ull) / 256ull, 256, 0, stream>>>(dst, src, n);
}

void launch_bf16_to_f32(
    float* dst, const __nv_bfloat16* src, uint64_t n, cudaStream_t stream)
{
    bf16_to_f32_kernel<<<((n >> 2) + 256ull) / 256ull, 256, 0, stream>>>(dst, src, n);
}

void launch_gather_rows_to_f32(
    bool src_is_bf16, float* dst_f32, const void* src,
    const uint32_t* d_row_indices, uint32_t n_rows, uint32_t row_elems, cudaStream_t stream)
{
    if (n_rows == 0u || row_elems == 0u) return;
    const uint32_t n4 = std::max(1u, (row_elems + 3u) >> 2);
    const dim3 grid((n4 + 255u) / 256u, n_rows);
    if (src_is_bf16) {
        gather_rows_to_f32_kernel<true><<<grid, 256, 0, stream>>>(dst_f32, src, d_row_indices, row_elems);
    } else {
        gather_rows_to_f32_kernel<false><<<grid, 256, 0, stream>>>(dst_f32, src, d_row_indices, row_elems);
    }
}

void launch_f32_to_f16_clamped(
    __half* dst, const float* src, uint64_t n, cudaStream_t stream)
{
    f32_to_f16_clamped_kernel<<<((n >> 2) + 256ull) / 256ull, 256, 0, stream>>>(dst, src, n);
}

void launch_gemm_skinny_bf16_prefill(
    float* out, const __nv_bfloat16* w, const float* x,
    uint32_t T, uint32_t N, uint32_t K, cudaStream_t stream)
{
    gemm_skinny_bf16_prefill_kernel<<<dim3(N, T), 256, 0, stream>>>(out, w, x, T, N, K);
}

void launch_dequant_fp8_to_bf16(
    __nv_bfloat16* dst, const uint8_t* w, const float* scales,
    uint32_t row0, uint32_t nr, uint32_t K, cudaStream_t stream)
{
    const uint64_t total = (uint64_t)nr * K;
    dequant_fp8_to_bf16_kernel<<<(total + 255u) / 256u, 256, 0, stream>>>(dst, w, scales, row0, nr, K);
}

void launch_dequant_nvfp4_to_bf16(
    __nv_bfloat16* dst, const uint8_t* w, const uint8_t* bs, const float* gsc,
    uint32_t row0, uint32_t nr, uint32_t K, uint32_t Kp, cudaStream_t stream)
{
    const uint64_t pairs = (uint64_t)nr * (K >> 1);
    dequant_nvfp4_to_bf16_kernel<<<(pairs + 255u) / 256u, 256, 0, stream>>>(dst, w, bs, gsc, row0, nr, K, Kp);
}

void launch_quant_f32_to_fp8_pertoken(
    uint8_t* dst, float* dst_scale, const float* src,
    uint32_t T, uint32_t Tp, uint32_t K, cudaStream_t stream)
{
    quant_f32_to_fp8_pertoken_kernel<<<Tp, 256, 0, stream>>>(dst, dst_scale, src, T, Tp, K);
}

/* 1-pass FP8 (L2-hot d_mixed_fp8) -> 128x4 swizzled NVFP4 for native cuBLASLt 13.10 VEC16_UE4M3! */
static __global__ void __launch_bounds__(256) quant_fp8_to_nvfp4_swizzled_kernel(
    uint8_t* __restrict__ dst_q,
    uint8_t* __restrict__ dst_sf,
    const uint8_t* __restrict__ src_fp8,
    const float* __restrict__ src_x_scales,
    uint32_t T, uint32_t Tp128, uint32_t K, float g_x)
{
    const uint32_t t = blockIdx.x;
    if (t >= Tp128) return;
    const uint32_t J = K >> 4;
    uint2* qrow = (uint2*)(dst_q + (uint64_t)t * (K >> 1));
    if (t >= T) {
        for (uint32_t j = threadIdx.x; j < J; j += blockDim.x) {
            dst_sf[q4gb10_nvfp4_scale_offset(t, j, J)] = 0u;
            qrow[j] = make_uint2(0u, 0u);
        }
        return;
    }
    const float xs = src_x_scales[t];
    const float inv_6g = 1.0f / (6.0f * g_x);
    const uint4* srow = (const uint4*)(src_fp8 + (uint64_t)t * K);
    for (uint32_t j = threadIdx.x; j < J; j += blockDim.x) {
        const uint4 fv = srow[j];
        const float2 a0 = fp8x2_to_f32x2((uint16_t)(fv.x & 0xffffu));
        const float2 a1 = fp8x2_to_f32x2((uint16_t)(fv.x >> 16));
        const float2 a2 = fp8x2_to_f32x2((uint16_t)(fv.y & 0xffffu));
        const float2 a3 = fp8x2_to_f32x2((uint16_t)(fv.y >> 16));
        const float2 a4 = fp8x2_to_f32x2((uint16_t)(fv.z & 0xffffu));
        const float2 a5 = fp8x2_to_f32x2((uint16_t)(fv.z >> 16));
        const float2 a6 = fp8x2_to_f32x2((uint16_t)(fv.w & 0xffffu));
        const float2 a7 = fp8x2_to_f32x2((uint16_t)(fv.w >> 16));
        float bmax = fmaxf(fmaxf(fabsf(a0.x), fabsf(a0.y)), fmaxf(fabsf(a1.x), fabsf(a1.y)));
        bmax = fmaxf(bmax, fmaxf(fmaxf(fabsf(a2.x), fabsf(a2.y)), fmaxf(fabsf(a3.x), fabsf(a3.y))));
        bmax = fmaxf(bmax, fmaxf(fmaxf(fabsf(a4.x), fabsf(a4.y)), fmaxf(fabsf(a5.x), fabsf(a5.y))));
        bmax = fmaxf(bmax, fmaxf(fmaxf(fabsf(a6.x), fabsf(a6.y)), fmaxf(fabsf(a7.x), fabsf(a7.y))));
        const float bmax_s = bmax * xs;
        const uint64_t soff = q4gb10_nvfp4_scale_offset(t, j, J);
        if (bmax_s <= 0.0f) {
            dst_sf[soff] = 0u;
            qrow[j] = make_uint2(0u, 0u);
            continue;
        }
        uint8_t sc = dev_float_to_ue4m3_rn(bmax_s * inv_6g);
        if (sc == 0u) sc = 1u;
        dst_sf[soff] = sc;
        const float inv_gs = xs / (g_x * e4m3_to_f32(sc));
        const uint32_t b0 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(a0.x * inv_gs, a0.y * inv_gs), __NV_E2M1, cudaRoundNearest);
        const uint32_t b1 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(a1.x * inv_gs, a1.y * inv_gs), __NV_E2M1, cudaRoundNearest);
        const uint32_t b2 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(a2.x * inv_gs, a2.y * inv_gs), __NV_E2M1, cudaRoundNearest);
        const uint32_t b3 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(a3.x * inv_gs, a3.y * inv_gs), __NV_E2M1, cudaRoundNearest);
        const uint32_t b4 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(a4.x * inv_gs, a4.y * inv_gs), __NV_E2M1, cudaRoundNearest);
        const uint32_t b5 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(a5.x * inv_gs, a5.y * inv_gs), __NV_E2M1, cudaRoundNearest);
        const uint32_t b6 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(a6.x * inv_gs, a6.y * inv_gs), __NV_E2M1, cudaRoundNearest);
        const uint32_t b7 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(a7.x * inv_gs, a7.y * inv_gs), __NV_E2M1, cudaRoundNearest);
        qrow[j] = make_uint2(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24),
                             b4 | (b5 << 8) | (b6 << 16) | (b7 << 24));
    }
}

/* 1-pass FP16 (d_attn_o) -> 128x4 swizzled NVFP4 for native cuBLASLt 13.10 VEC16_UE4M3! */
static __global__ void __launch_bounds__(256) quant_f16_to_nvfp4_swizzled_kernel(
    uint8_t* __restrict__ dst_q,
    uint8_t* __restrict__ dst_sf,
    const __half* __restrict__ src_f16,
    uint32_t T, uint32_t Tp128, uint32_t K, float g_x)
{
    const uint32_t t = blockIdx.x;
    if (t >= Tp128) return;
    const uint32_t J = K >> 4;
    uint2* qrow = (uint2*)(dst_q + (uint64_t)t * (K >> 1));
    if (t >= T) {
        for (uint32_t j = threadIdx.x; j < J; j += blockDim.x) {
            dst_sf[q4gb10_nvfp4_scale_offset(t, j, J)] = 0u;
            qrow[j] = make_uint2(0u, 0u);
        }
        return;
    }
    const float inv_6g = 1.0f / (6.0f * g_x);
    const __half* srow = src_f16 + (uint64_t)t * K;
    for (uint32_t j = threadIdx.x; j < J; j += blockDim.x) {
        const uint4* hp = (const uint4*)(srow + (uint64_t)j * 16u);
        const uint4 h0 = hp[0], h1 = hp[1];
        const float2 a0 = __half22float2(*(const __half2*)&h0.x);
        const float2 a1 = __half22float2(*(const __half2*)&h0.y);
        const float2 a2 = __half22float2(*(const __half2*)&h0.z);
        const float2 a3 = __half22float2(*(const __half2*)&h0.w);
        const float2 a4 = __half22float2(*(const __half2*)&h1.x);
        const float2 a5 = __half22float2(*(const __half2*)&h1.y);
        const float2 a6 = __half22float2(*(const __half2*)&h1.z);
        const float2 a7 = __half22float2(*(const __half2*)&h1.w);
        float bmax = fmaxf(fmaxf(fabsf(a0.x), fabsf(a0.y)), fmaxf(fabsf(a1.x), fabsf(a1.y)));
        bmax = fmaxf(bmax, fmaxf(fmaxf(fabsf(a2.x), fabsf(a2.y)), fmaxf(fabsf(a3.x), fabsf(a3.y))));
        bmax = fmaxf(bmax, fmaxf(fmaxf(fabsf(a4.x), fabsf(a4.y)), fmaxf(fabsf(a5.x), fabsf(a5.y))));
        bmax = fmaxf(bmax, fmaxf(fmaxf(fabsf(a6.x), fabsf(a6.y)), fmaxf(fabsf(a7.x), fabsf(a7.y))));
        const uint64_t soff = q4gb10_nvfp4_scale_offset(t, j, J);
        if (bmax <= 0.0f) {
            dst_sf[soff] = 0u;
            qrow[j] = make_uint2(0u, 0u);
            continue;
        }
        uint8_t sc = dev_float_to_ue4m3_rn(bmax * inv_6g);
        if (sc == 0u) sc = 1u;
        dst_sf[soff] = sc;
        const float inv_gs = 1.0f / (g_x * e4m3_to_f32(sc));
        const uint32_t b0 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(a0.x * inv_gs, a0.y * inv_gs), __NV_E2M1, cudaRoundNearest);
        const uint32_t b1 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(a1.x * inv_gs, a1.y * inv_gs), __NV_E2M1, cudaRoundNearest);
        const uint32_t b2 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(a2.x * inv_gs, a2.y * inv_gs), __NV_E2M1, cudaRoundNearest);
        const uint32_t b3 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(a3.x * inv_gs, a3.y * inv_gs), __NV_E2M1, cudaRoundNearest);
        const uint32_t b4 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(a4.x * inv_gs, a4.y * inv_gs), __NV_E2M1, cudaRoundNearest);
        const uint32_t b5 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(a5.x * inv_gs, a5.y * inv_gs), __NV_E2M1, cudaRoundNearest);
        const uint32_t b6 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(a6.x * inv_gs, a6.y * inv_gs), __NV_E2M1, cudaRoundNearest);
        const uint32_t b7 = (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(a7.x * inv_gs, a7.y * inv_gs), __NV_E2M1, cudaRoundNearest);
        qrow[j] = make_uint2(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24),
                             b4 | (b5 << 8) | (b6 << 16) | (b7 << 24));
    }
}

void launch_quant_f16_to_fp8_pertoken(
    uint8_t* dst, float* dst_scale, const __half* src,
    uint32_t T, uint32_t Tp, uint32_t K, cudaStream_t stream)
{
    quant_f16_to_fp8_pertoken_kernel<<<Tp, 256, 0, stream>>>(dst, dst_scale, src, T, Tp, K);
}

void launch_quant_fp8_to_nvfp4_swizzled(
    uint8_t* dst_q, uint8_t* dst_sf, const uint8_t* src_fp8, const float* src_x_scales,
    uint32_t T, uint32_t Tp128, uint32_t K, float g_x, cudaStream_t stream)
{
    const uint32_t blk = (K <= 2048u) ? 128u : 256u;
    quant_fp8_to_nvfp4_swizzled_kernel<<<Tp128, blk, 0, stream>>>(dst_q, dst_sf, src_fp8, src_x_scales, T, Tp128, K, g_x);
}

void launch_quant_f16_to_nvfp4_swizzled(
    uint8_t* dst_q, uint8_t* dst_sf, const __half* src_f16,
    uint32_t T, uint32_t Tp128, uint32_t K, float g_x, cudaStream_t stream)
{
    const uint32_t blk = (K <= 2048u) ? 128u : 256u;
    quant_f16_to_nvfp4_swizzled_kernel<<<Tp128, blk, 0, stream>>>(dst_q, dst_sf, src_f16, T, Tp128, K, g_x);
}

void launch_dequant_nvfp4_to_fp8_perrow(
    uint8_t* dst, float* dst_row_scale, const uint8_t* w, const uint8_t* bs, const float* gsc,
    uint32_t row0, uint32_t nr, uint32_t K, uint32_t Kp, cudaStream_t stream)
{
    dequant_nvfp4_to_fp8_perrow_kernel<<<(nr + 3u) / 4u, 128, 0, stream>>>(
        dst, dst_row_scale, w, bs, gsc, row0, nr, K, Kp);
}

void launch_quant_f32_to_nvfp4_pad(
    uint8_t* dst_q, uint8_t* dst_sf, float* d_amax_tmp, float* d_x_scale,
    const float* x_f32, uint32_t T, uint32_t Tp, uint32_t K, uint32_t Kp, cudaStream_t stream)
{
    const uint64_t n = (uint64_t)T * K;
    const uint32_t n_blk = (uint32_t)std::min<uint64_t>(256ull, std::max<uint64_t>(1ull, (n + 1023ull) / 1024ull));
    tensor_amax_stage1_kernel<<<n_blk, 256, 0, stream>>>(d_amax_tmp, x_f32, n);
    tensor_amax_finalize_kernel<<<1, 256, 0, stream>>>(d_x_scale, d_amax_tmp, n_blk, 6.0f * 448.0f);
    const uint64_t total_blks = (uint64_t)Tp * (Kp >> 4);
    quant_f32_to_nvfp4_pad_kernel<<<(total_blks + 255ull) / 256ull, 256, 0, stream>>>(
        dst_q, dst_sf, x_f32, d_x_scale, T, Tp, K, Kp);
}

void launch_cublaslt_scale_epilogue(
    bool raw_is_bf16, bool w_per_row, bool x_per_tok,
    float* out, const void* raw, const float* w_scales, const float* x_scales,
    float extra_scale, uint32_t T, uint32_t nr, uint32_t ld_raw, uint32_t row0, uint32_t N,
    cudaStream_t stream)
{
    const uint64_t total4 = (uint64_t)T * (nr >> 2);
    const uint64_t blocks = (total4 + 255ull) / 256ull;
    if (w_per_row) {
        if (raw_is_bf16) {
            cublaslt_scale_epilogue_kernel<true, true, true><<<blocks, 256, 0, stream>>>(
                out, raw, w_scales, x_scales, extra_scale, T, nr, ld_raw, row0, N);
        } else {
            cublaslt_scale_epilogue_kernel<false, true, true><<<blocks, 256, 0, stream>>>(
                out, raw, w_scales, x_scales, extra_scale, T, nr, ld_raw, row0, N);
        }
    } else {
        (void)x_per_tok;
        if (raw_is_bf16) {
            cublaslt_scale_epilogue_kernel<true, false, false><<<blocks, 256, 0, stream>>>(
                out, raw, w_scales, x_scales, extra_scale, T, nr, ld_raw, row0, N);
        } else {
            cublaslt_scale_epilogue_kernel<false, false, false><<<blocks, 256, 0, stream>>>(
                out, raw, w_scales, x_scales, extra_scale, T, nr, ld_raw, row0, N);
        }
    }
}

void launch_embed_gather_hc(
    float* d_R, const __nv_bfloat16* embed_w, const int32_t* d_tokens, const DecodeControl* ctrl,
    uint32_t T, uint32_t E, uint32_t hc, uint32_t vocab_size, cudaStream_t stream)
{
    if (ctrl && T == 1u) {
        embed_gather_hc_decode_kernel<<<(E + 255u) / 256u, 256, 0, stream>>>(d_R, embed_w, ctrl, E, hc, vocab_size);
    } else {
        embed_gather_hc_batch_kernel<<<dim3((E + 255u) / 256u, T), 256, 0, stream>>>(d_R, embed_w, d_tokens, T, E, hc, vocab_size);
    }
}

void launch_embed_gather_hc_batch_ctrl(
    float* d_R, const __nv_bfloat16* embed_w, const BatchDecodeControl* bctrl,
    uint32_t B, uint32_t E, uint32_t hc, uint32_t vocab_size, cudaStream_t stream)
{
    embed_gather_hc_batch_ctrl_kernel<<<dim3((E + 255u) / 256u, B), 256, 0, stream>>>(
        d_R, embed_w, bctrl, B, E, hc, vocab_size);
}

void launch_scatter_vision_embed_hc(
    float* d_R, const __nv_bfloat16* d_vis_emb, const uint32_t* d_dst_rows,
    uint32_t n_rows, uint32_t dst_row_offset, uint32_t src_row_offset,
    uint32_t E, uint32_t hc, cudaStream_t stream)
{
    if (n_rows == 0u || !d_vis_emb) return;
    scatter_vision_embed_hc_kernel<<<dim3((E + 255u) / 256u, n_rows), 256, 0, stream>>>(
        d_R, d_vis_emb, d_dst_rows, n_rows, dst_row_offset, src_row_offset, E, hc);
}

void launch_hc_norm(
    float* d_xn, const float* R_in, const float* hc_norm,
    uint32_t E, uint32_t hc, uint32_t T, float eps, cudaStream_t stream,
    const SteerLaunchCtx* steer_ctx, float* R_mut)
{
    if (steer_ctx != nullptr && steer_ctx->bank != nullptr && R_mut != nullptr) {
        hc_norm_steer_kernel<<<dim3(hc, T), 256, 0, stream>>>(
            d_xn, R_mut, hc_norm, E, hc, eps, *steer_ctx);
        return;
    }
    hc_norm_kernel<<<dim3(hc, T), 256, 0, stream>>>(d_xn, R_in, hc_norm, E, hc, eps);
}

void launch_hc_combine_and_norm(
    float* d_R, float* d_xn, const float* d_blk, const float* d_inj, const float* hc_norm,
    uint32_t E, uint32_t hc, uint32_t T, float eps, cudaStream_t stream,
    const SteerLaunchCtx* steer_ctx)
{
    if (steer_ctx != nullptr && steer_ctx->bank != nullptr) {
        hc_combine_and_norm_steer_kernel<<<dim3(hc, T), 256, 0, stream>>>(
            d_R, d_xn, d_blk, d_inj, hc_norm, E, hc, eps, *steer_ctx);
        return;
    }
    hc_combine_and_norm_kernel<<<dim3(hc, T), 256, 0, stream>>>(d_R, d_xn, d_blk, d_inj, hc_norm, E, hc, eps);
}

void launch_steer_apply_hc(
    bool r_is_bf16, void* d_R,
    uint32_t E, uint32_t hc, uint32_t T,
    const SteerLaunchCtx& steer_ctx, cudaStream_t stream)
{
    if (!steer_ctx.bank || T == 0u || hc == 0u) return;
    if (r_is_bf16) {
        steer_apply_hc_kernel<true><<<dim3(hc, T), 256, 0, stream>>>(d_R, E, hc, steer_ctx);
    } else {
        steer_apply_hc_kernel<false><<<dim3(hc, T), 256, 0, stream>>>(d_R, E, hc, steer_ctx);
    }
}

void launch_hc_norm_quant_inject_prefill(
    int blk_mode, bool store_bf16,
    void* d_R, float* d_xn, uint8_t* d_x_fp8, float* d_lt_x_scale, float* d_inj,
    const void* blk_ptr, const float* hc_norm, const __nv_bfloat16* inj_w,
    uint32_t T, uint32_t Tp, float eps, const float* blk_w_scales, cudaStream_t stream,
    bool r_is_bf16, const float* blk_x_scales)
{
#define LAUNCH_HC_NQI(BM, XB, RB) \
    hc_norm_quant_inject_prefill_kernel<BM, XB, RB><<<Tp, 512, 0, stream>>>( \
        d_R, d_xn, d_x_fp8, d_lt_x_scale, d_inj, blk_ptr, hc_norm, inj_w, T, Tp, eps, blk_w_scales, blk_x_scales)
    if (r_is_bf16) {
        if (store_bf16) {
            if (blk_mode == 0)      LAUNCH_HC_NQI(0, true, true);
            else if (blk_mode == 2) LAUNCH_HC_NQI(2, true, true);
            else if (blk_mode == 3) LAUNCH_HC_NQI(3, true, true);
            else                    LAUNCH_HC_NQI(1, true, true);
        } else {
            if (blk_mode == 0)      LAUNCH_HC_NQI(0, false, true);
            else if (blk_mode == 2) LAUNCH_HC_NQI(2, false, true);
            else if (blk_mode == 3) LAUNCH_HC_NQI(3, false, true);
            else                    LAUNCH_HC_NQI(1, false, true);
        }
    } else if (store_bf16) {
        if (blk_mode == 0)      LAUNCH_HC_NQI(0, true, false);
        else if (blk_mode == 2) LAUNCH_HC_NQI(2, true, false);
        else if (blk_mode == 3) LAUNCH_HC_NQI(3, true, false);
        else                    LAUNCH_HC_NQI(1, true, false);
    } else {
        if (blk_mode == 0)      LAUNCH_HC_NQI(0, false, false);
        else if (blk_mode == 2) LAUNCH_HC_NQI(2, false, false);
        else if (blk_mode == 3) LAUNCH_HC_NQI(3, false, false);
        else                    LAUNCH_HC_NQI(1, false, false);
    }
#undef LAUNCH_HC_NQI
}

void launch_hc_down_act_inject(
    float* d_lo, float* d_inj, const uint8_t* down_data, const float* down_scales,
    const __nv_bfloat16* inj_w, const float* d_xn,
    uint32_t T, uint32_t rank, uint32_t hc, uint32_t hc_dim, bool want_inject, cudaStream_t stream)
{
    const uint32_t grid_x = rank + (want_inject ? hc : 0u);
    if (T == 1u) {
        pdl_launch(hc_down_act_inject_kernel<1>, dim3(grid_x), dim3(256), 0, stream, true,
                   d_lo, d_inj, down_data, down_scales, inj_w, d_xn, 1u, rank, hc, hc_dim, 0u);
    } else if (T == 2u) {
        hc_down_act_inject_kernel<2><<<grid_x, 256, 0, stream>>>(d_lo, d_inj, down_data, down_scales, inj_w, d_xn, 2u, rank, hc, hc_dim);
    } else if (T <= 4u) {
        hc_down_act_inject_kernel<4><<<grid_x, 256, 0, stream>>>(d_lo, d_inj, down_data, down_scales, inj_w, d_xn, T, rank, hc, hc_dim);
    } else if (T <= 8u) {
        hc_down_act_inject_kernel<8><<<grid_x, 256, 0, stream>>>(d_lo, d_inj, down_data, down_scales, inj_w, d_xn, T, rank, hc, hc_dim);
    } else {
        hc_down_act_inject_kernel<8><<<grid_x, 256, 0, stream>>>(d_lo, d_inj, down_data, down_scales, inj_w, d_xn, 8u, rank, hc, hc_dim);
        hc_down_act_inject_kernel<8><<<grid_x, 256, 0, stream>>>(
            d_lo + 8ull * rank, d_inj ? (d_inj + 8ull * hc) : nullptr,
            down_data, down_scales, inj_w, d_xn + 8ull * hc_dim, T - 8u, rank, hc, hc_dim);
    }
}

void launch_hc_lo_act(
    float* d_lo, uint64_t lo_n, uint32_t hc, cudaStream_t stream)
{
    hc_lo_act_kernel<<<(lo_n + 255u) / 256u, 256, 0, stream>>>(d_lo, lo_n, hc);
}

void launch_hc_down_scale_act_quant(
    bool out_bf16, uint8_t* dst_fp8, float* dst_scales,
    const void* raw_in, const float* w_scales, const float* x_scales,
    uint32_t T, uint32_t Tp, uint32_t rank, uint32_t hc, cudaStream_t stream)
{
    if (out_bf16) {
        hc_down_scale_act_quant_kernel<true><<<Tp, 128, 0, stream>>>(
            dst_fp8, dst_scales, raw_in, w_scales, x_scales, T, Tp, rank, hc);
    } else {
        hc_down_scale_act_quant_kernel<false><<<Tp, 128, 0, stream>>>(
            dst_fp8, dst_scales, raw_in, w_scales, x_scales, T, Tp, rank, hc);
    }
}

void launch_hc_up_scale_mix_fused(
    bool out_bf16,
    const void* up_raw, const float* up_scales, const float* lo_sc,
    const uint8_t* xn_fp8, const float* xn_scales,
    uint8_t* dst_fp8, float* dst_fp8_sc,
    __nv_bfloat16* dst_bf16,
    uint8_t* dst_nvfp4_q, uint8_t* dst_nvfp4_sf, float* dst_nvfp4_gsc,
    const __nv_bfloat16* sh_gate_w, float* dst_sh_gate_logit,
    float* dst_mixed_f32,
    uint32_t T, uint32_t Tp, cudaStream_t stream)
{
    const bool want_nvfp4 = (dst_nvfp4_q != nullptr && dst_nvfp4_sf != nullptr && dst_nvfp4_gsc != nullptr);
    const bool want_sh    = (sh_gate_w != nullptr && dst_sh_gate_logit != nullptr);
#define LAUNCH_HC_UP_FUSED(BF, NV, SH) \
    hc_up_scale_mix_fused_kernel<BF, NV, SH><<<Tp, 128, 0, stream>>>( \
        up_raw, up_scales, lo_sc, xn_fp8, xn_scales, \
        dst_fp8, dst_fp8_sc, dst_bf16, dst_nvfp4_q, dst_nvfp4_sf, dst_nvfp4_gsc, \
        sh_gate_w, dst_sh_gate_logit, dst_mixed_f32, T, Tp)
    if (out_bf16) {
        if (want_nvfp4 && want_sh)       LAUNCH_HC_UP_FUSED(true, true, true);
        else if (want_nvfp4 && !want_sh) LAUNCH_HC_UP_FUSED(true, true, false);
        else if (!want_nvfp4 && want_sh) LAUNCH_HC_UP_FUSED(true, false, true);
        else                             LAUNCH_HC_UP_FUSED(true, false, false);
    } else {
        if (want_nvfp4 && want_sh)       LAUNCH_HC_UP_FUSED(false, true, true);
        else if (want_nvfp4 && !want_sh) LAUNCH_HC_UP_FUSED(false, true, false);
        else if (!want_nvfp4 && want_sh) LAUNCH_HC_UP_FUSED(false, false, true);
        else                             LAUNCH_HC_UP_FUSED(false, false, false);
    }
#undef LAUNCH_HC_UP_FUSED
}

bool launch_hc_up_mix_prefill_fp8_tc(
    const uint8_t* lo_fp8, const float* lo_sc,
    const uint8_t* up_w_data, const float* up_w_scales,
    const uint8_t* xn_fp8, const float* xn_scales,
    uint8_t* dst_fp8, float* dst_fp8_sc,
    __nv_bfloat16* dst_bf16,
    uint8_t* dst_nvfp4_q, uint8_t* dst_nvfp4_sf, float* dst_nvfp4_gsc,
    const __nv_bfloat16* sh_gate_w, float* dst_sh_gate_logit,
    float* dst_mixed_f32,
    __nv_bfloat16* tmp_bf16,
    uint32_t T, uint32_t Tp, uint32_t E, uint32_t rank, uint32_t hc, cudaStream_t stream)
{
    if (E != 2048u || rank != 256u || hc != 4u || T == 0u) return false;
    if ((((uintptr_t)lo_fp8 & 15u) != 0u) || (((uintptr_t)up_w_data & 15u) != 0u) || (((uintptr_t)xn_fp8 & 15u) != 0u)) {
        return false;
    }
    const bool want_nvfp4 = (dst_nvfp4_q != nullptr && dst_nvfp4_sf != nullptr && dst_nvfp4_gsc != nullptr);
    const bool want_sh    = (sh_gate_w != nullptr && dst_sh_gate_logit != nullptr);
    const bool need_post  = (dst_fp8 != nullptr) || want_nvfp4 || want_sh;

    /* Bit-exact FP32 L2-hot handoff (6.29 MiB @ strip=768 < 24 MiB L2; zero duplicate dst_bf16 write!):
     * When need_post && out_f32 != nullptr, hc_up_mix writes ONLY out_f32 and hc_post_mix writes
     * dst_bf16 + dst_fp8 + sh_gate_logit (+ optional nvfp4) from exact FP32 in 1 L2-hot pass! */
    float* out_f32 = dst_mixed_f32 ? dst_mixed_f32 : ((need_post && tmp_bf16) ? (float*)tmp_bf16 : nullptr);
    __nv_bfloat16* up_bf16   = (need_post && out_f32 != nullptr) ? nullptr : (dst_bf16 ? dst_bf16 : (need_post ? tmp_bf16 : nullptr));
    __nv_bfloat16* post_bf16 = (need_post && out_f32 != nullptr) ? dst_bf16 : nullptr;
    if (need_post && !up_bf16 && !out_f32) return false;

    if (hc_up_fast_enabled()) {
        ensure_hc_up_fast_carveout();
        const dim3 grid(E / 128u, (T + 63u) / 64u);
        hc_up_mix_prefill_fp8_tc_fast_kernel<<<grid, 256, 0, stream>>>(
            up_bf16, out_f32, lo_fp8, lo_sc, up_w_data, up_w_scales, xn_fp8, xn_scales, T);
    } else {
        const dim3 grid(E / 64u, (T + 127u) / 128u);
        hc_up_mix_prefill_fp8_tc_kernel<<<grid, 256, 0, stream>>>(
            up_bf16, out_f32, lo_fp8, lo_sc, up_w_data, up_w_scales, xn_fp8, xn_scales, T);
    }
    if (cudaGetLastError() != cudaSuccess) return false;

    if (need_post) {
        const bool src_is_bf16 = (out_f32 == nullptr);
        const void* src_ptr    = src_is_bf16 ? (const void*)up_bf16 : (const void*)out_f32;
        const bool discard_src = (tmp_bf16 != nullptr) &&
                                 (src_ptr == (const void*)tmp_bf16) &&
                                 (src_ptr != (const void*)dst_bf16) &&
                                 (src_ptr != (const void*)dst_mixed_f32) &&
                                 (((uintptr_t)src_ptr & 127u) == 0u);
        const uint8_t* disc_xn = (xn_fp8 != nullptr && ((uintptr_t)xn_fp8 & 127u) == 0u &&
                                  xn_fp8 != dst_fp8) ? xn_fp8 : nullptr;
#define LAUNCH_HC_POST(BF, NV, SH) \
        hc_post_mix_quant_shgate_kernel<BF, NV, SH><<<Tp, 128, 0, stream>>>( \
            src_ptr, dst_fp8, dst_fp8_sc, post_bf16, dst_nvfp4_q, dst_nvfp4_sf, dst_nvfp4_gsc, \
            sh_gate_w, dst_sh_gate_logit, T, Tp, discard_src, disc_xn)
        if (src_is_bf16) {
            if (want_nvfp4 && want_sh)       LAUNCH_HC_POST(true, true, true);
            else if (want_nvfp4 && !want_sh) LAUNCH_HC_POST(true, true, false);
            else if (!want_nvfp4 && want_sh) LAUNCH_HC_POST(true, false, true);
            else                             LAUNCH_HC_POST(true, false, false);
        } else {
            if (want_nvfp4 && want_sh)       LAUNCH_HC_POST(false, true, true);
            else if (want_nvfp4 && !want_sh) LAUNCH_HC_POST(false, true, false);
            else if (!want_nvfp4 && want_sh) LAUNCH_HC_POST(false, false, true);
            else                             LAUNCH_HC_POST(false, false, false);
        }
#undef LAUNCH_HC_POST
    }
    return cudaGetLastError() == cudaSuccess;
}

void launch_hc_up_scale_mix(
    bool out_bf16, bool xn_is_fp8,
    float* d_mixed, const void* d_lt_raw, const float* up_scales, const float* lo_sc,
    const void* xn_or_fp8, const float* xn_scales,
    uint32_t E, uint32_t hc, uint32_t T, cudaStream_t stream)
{
    const uint32_t E4 = E >> 2;
    if (out_bf16) {
        if (xn_is_fp8) {
            hc_up_scale_mix_kernel<true, true><<<dim3((E4 + 255u) / 256u, T), 256, 0, stream>>>(
                d_mixed, d_lt_raw, up_scales, lo_sc, xn_or_fp8, xn_scales, E, hc);
        } else {
            hc_up_scale_mix_kernel<true, false><<<dim3((E4 + 255u) / 256u, T), 256, 0, stream>>>(
                d_mixed, d_lt_raw, up_scales, lo_sc, xn_or_fp8, nullptr, E, hc);
        }
    } else {
        if (xn_is_fp8) {
            hc_up_scale_mix_kernel<false, true><<<dim3((E4 + 255u) / 256u, T), 256, 0, stream>>>(
                d_mixed, d_lt_raw, up_scales, lo_sc, xn_or_fp8, xn_scales, E, hc);
        } else {
            hc_up_scale_mix_kernel<false, false><<<dim3((E4 + 255u) / 256u, T), 256, 0, stream>>>(
                d_mixed, d_lt_raw, up_scales, lo_sc, xn_or_fp8, nullptr, E, hc);
        }
    }
}

void launch_hc_mix_rows(
    float* d_mixed, const float* d_up, const float* d_xn,
    uint32_t E, uint32_t hc, uint32_t T, cudaStream_t stream)
{
    const uint32_t mix_n = ((E & 3u) == 0u) ? (E >> 2) : E;
    hc_mix_rows_kernel<<<dim3((mix_n + 255u) / 256u, T), 256, 0, stream>>>(d_mixed, d_up, d_xn, E, hc);
}

void launch_hc_up_mix_fp8(
    float* d_mixed, const uint8_t* up_data, const float* up_scales,
    const float* d_lo, const float* d_xn,
    uint32_t T, uint32_t E, uint32_t rank, uint32_t hc, cudaStream_t stream)
{
    (void)hc;
    const uint32_t grid = (E + 7u) / 8u;
    if (T == 1u) {
        pdl_launch(hc_up_mix_fp8_kernel<1>, dim3(grid), dim3(256), 0, stream, true,
                   d_mixed, up_data, up_scales, d_lo, d_xn, 1u, E, rank, 0u);
    } else if (T <= 2u) {
        hc_up_mix_fp8_kernel<2><<<grid, 256, 0, stream>>>(d_mixed, up_data, up_scales, d_lo, d_xn, T, E, rank);
    } else if (T <= 4u) {
        hc_up_mix_fp8_kernel<4><<<grid, 256, 0, stream>>>(d_mixed, up_data, up_scales, d_lo, d_xn, T, E, rank);
    } else {
        hc_up_mix_fp8_kernel<8><<<grid, 256, 0, stream>>>(d_mixed, up_data, up_scales, d_lo, d_xn, T, E, rank);
    }
}

void launch_hc_combine(
    float* R, const float* blk, const float* inj,
    uint32_t E, uint32_t hc, uint32_t T, cudaStream_t stream)
{
    hc_combine_kernel<<<dim3((E + 255u) / 256u, T), 256, 0, stream>>>(R, blk, inj, E, hc);
}

void launch_mtp_prep_norms(
    float* d_en, float* d_hn, const __nv_bfloat16* embed_w, const int32_t* d_tokens,
    const float* d_R_pre, const float* norm_emb, const float* norm_hid,
    uint32_t T, uint32_t E, uint32_t hc, uint32_t vocab_size, float eps, cudaStream_t stream,
    const __nv_bfloat16* d_vis_emb, const int32_t* d_vis_row_map)
{
    mtp_prep_norms_kernel<<<dim3(2, T), 256, 0, stream>>>(
        d_en, d_hn, embed_w, d_tokens, d_R_pre, norm_emb, norm_hid, E, hc, vocab_size, eps,
        d_vis_emb, d_vis_row_map);
}

void launch_mtp_combine_streams(
    float* d_mtp_R, const float* d_ep, const float* d_hp,
    uint32_t T, uint32_t E, uint32_t hc, cudaStream_t stream)
{
    const uint64_t total_r = (uint64_t)T * hc * E;
    mtp_combine_streams_kernel<<<(total_r + 255u) / 256u, 256, 0, stream>>>(d_mtp_R, d_ep, d_hp, T, E, hc);
}

void launch_mtp_init_cycle(MtpCycleState* st, const MtpCycleInput* in, cudaStream_t stream) {
    mtp_init_cycle_kernel<<<1, 1, 0, stream>>>(st, in);
}

void launch_mtp_set_draft_ctrl(DecodeControl* ctrl, const MtpCycleState* st, uint32_t d, cudaStream_t stream) {
    mtp_set_draft_ctrl_kernel<<<1, 1, 0, stream>>>(ctrl, st, d);
}

void launch_mtp_set_verify_ctrl(DecodeControl* ctrl, const MtpCycleState* st, cudaStream_t stream) {
    mtp_set_verify_ctrl_kernel<<<1, 1, 0, stream>>>(ctrl, st);
}

void launch_mtp_eval_accept(
    MtpCycleState* st, uint32_t* d_n_acc, uint32_t kd, cudaStream_t stream, int32_t eos0, int32_t eos1) {
    mtp_eval_accept_kernel<<<1, 1, 0, stream>>>(st, d_n_acc, kd, eos0, eos1);
}

/* ============================================================================
 * Sprint 29B Opt-In Fast HC Up+Mix+Direct-BF16 Prefill Kernel (v2)
 * - Removes 128 redundant FP32->BF16->FP32 round-trips/thread inside stream loop
 *   (strictly more accurate FP32 sigmoid*xn accumulation + fewer instructions!).
 * - Writes L2-hot dst_bf16 directly (4 MiB @ T=1024 vs 8 MiB FP32 bounce ->
 *   eliminates 16 MiB/strip of tmp_f32 write+read + post_bf16 re-write!).
 * - Inline CTA-private L2 discard of consumed xn_fp8 slices right after s=0..3!
 * Grid = (E/128, (T+63)/64), Block = 256, SMEM = 40 KiB (2 CTAs/SM). ZERO spills!
 * ============================================================================ */
template <bool FUSE_SH_GATE = false, bool FULL_TILE = false>
static __global__ void __launch_bounds__(256, 2) hc_up_mix_prefill_fp8_tc_v2_kernel(
    __nv_bfloat16* __restrict__ dst_bf16,
    float* __restrict__ dst_mixed_f32,
    const __nv_bfloat16* __restrict__ sh_gate_w,
    float* __restrict__ dst_sh_gate_logit,
    const uint8_t* __restrict__ lo_fp8,
    const float* __restrict__ lo_sc,
    const uint8_t* __restrict__ up_w_data,
    const float* __restrict__ up_w_scales,
    const uint8_t* __restrict__ xn_fp8,
    const float* __restrict__ xn_scales,
    uint32_t T,
    bool discard_xn_l2)
{
    const uint32_t e_block = blockIdx.x * 128u;
    const uint32_t t_block = blockIdx.y * 64u;
    if (!FULL_TILE && t_block >= T) return;
    const uint32_t t_cnt  = FULL_TILE ? 64u : min(64u, T - t_block);
    const uint32_t t_last = t_cnt - 1u;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gid  = lane >> 2;
    const uint32_t tid4 = lane & 3u;

    const uint32_t tw     = warp >> 2;
    const uint32_t ew     = warp & 3u;
    const uint32_t t_warp = tw * 32u;
    const uint32_t e_warp = ew * 32u;

    __shared__ union {
        struct {
            alignas(16) uint32_t lo[64][64];    /* 16,384 B */
            alignas(16) uint32_t w[2][128][16]; /* 16,384 B */
            alignas(16) uint8_t  xn[64][128];   /*  8,192 B */
        } comp;                                 /* 40,960 B */
        alignas(16) float    ep[64][132];       /* 33,792 B */
        alignas(16) uint32_t ep_b2[64][68];     /* 17,408 B */
    } smem;

    const uint32_t lo_t_base = tid >> 4;
    const uint32_t lo_c16    = tid & 15u;
    const uint32_t w_r0      = tid >> 2;
    const uint32_t w_r1      = w_r0 + 64u;
    const uint32_t w_c16     = tid & 3u;
    const uint32_t w_c16_s   = w_c16 ^ ((w_r0 >> 1) & 3u);
    const uint32_t xn_t0     = tid >> 3;
    const uint32_t xn_t1     = xn_t0 + 32u;
    const uint32_t xn_c16    = tid & 7u;
    const uint32_t xn_c16_s  = xn_c16 ^ (xn_t0 & 7u);
    const uint64_t ef_pol    = l2_evict_first_policy();

    #pragma unroll
    for (uint32_t g = 0u; g < 4u; ++g) {
        const uint32_t tl = lo_t_base + g * 16u;
        const uint32_t tg = t_block + (FULL_TILE ? tl : min(tl, t_last));
        cp_async_ca_16(&smem.comp.lo[tl][(lo_c16 ^ (tl & 7u)) * 4u],
                       lo_fp8 + (uint64_t)tg * 256ull + (uint64_t)lo_c16 * 16ull,
                       (FULL_TILE || tl < t_cnt) ? 16 : 0);
    }
    cp_async_cg_16(&smem.comp.w[0][w_r0][w_c16_s * 4u],
                   up_w_data + (uint64_t)(e_block + w_r0) * 256ull + (uint64_t)w_c16 * 16ull, 16);
    cp_async_cg_16(&smem.comp.w[0][w_r1][w_c16_s * 4u],
                   up_w_data + (uint64_t)(e_block + w_r1) * 256ull + (uint64_t)w_c16 * 16ull, 16);
    cp_async_commit();

    const uint32_t tr0_0 = t_warp + gid;
    const uint32_t tr1_0 = tr0_0 + 8u;
    const uint32_t tr0_1 = tr0_0 + 16u;
    const uint32_t tr1_1 = tr0_1 + 8u;
    const float ls0_0 = (FULL_TILE || tr0_0 < t_cnt) ? __ldg(lo_sc + t_block + tr0_0) : 0.0f;
    const float ls1_0 = (FULL_TILE || tr1_0 < t_cnt) ? __ldg(lo_sc + t_block + tr1_0) : 0.0f;
    const float ls0_1 = (FULL_TILE || tr0_1 < t_cnt) ? __ldg(lo_sc + t_block + tr0_1) : 0.0f;
    const float ls1_1 = (FULL_TILE || tr1_1 < t_cnt) ? __ldg(lo_sc + t_block + tr1_1) : 0.0f;

    float mix0[2][4], mix1[2][4], mix2[2][4], mix3[2][4];
    #pragma unroll
    for (int m = 0; m < 2; ++m) {
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            mix0[m][n] = 0.0f; mix1[m][n] = 0.0f; mix2[m][n] = 0.0f; mix3[m][n] = 0.0f;
        }
    }

    const uint32_t ldm_a_t_off = ((lane >> 3) & 1u) * 8u + (lane & 7u);
    const uint32_t ldm_a_c16   = lane >> 4;
    const uint32_t ldm_b_e_off = ((lane >> 4) * 8u) + (lane & 7u);
    const uint32_t ldm_b_c16   = (lane >> 3) & 1u;
    const bool warp_active     = FULL_TILE || (t_warp < t_cnt);
    const bool m1_active       = FULL_TILE || (t_warp + 16u < t_cnt);

    const uint32_t a_row0 = t_warp + ldm_a_t_off;
    const uint32_t a_row1 = t_warp + 16u + ldm_a_t_off;
    const uint32_t a_sw0  = a_row0 & 7u;
    const uint32_t a_sw1  = a_row1 & 7u;
    const uint32_t b_row0 = e_warp + ldm_b_e_off;
    const uint32_t b_row1 = e_warp + 16u + ldm_b_e_off;
    const uint32_t b_sw0  = (b_row0 >> 1) & 3u;
    const uint32_t b_sw1  = (b_row1 >> 1) & 3u;

    cp_async_wait_all();
    __syncthreads();

    #pragma unroll 1
    for (uint32_t s = 0u; s < 4u; ++s) {
        float d0[2][4], d1[2][4], d2[2][4], d3[2][4];
        #pragma unroll
        for (int m = 0; m < 2; ++m) {
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                d0[m][n] = 0.0f; d1[m][n] = 0.0f; d2[m][n] = 0.0f; d3[m][n] = 0.0f;
            }
        }

        const uint64_t w_s_base0 = ((uint64_t)s * 2048ull + e_block + w_r0) * 256ull + (uint64_t)w_c16 * 16ull;
        const uint64_t w_s_base1 = ((uint64_t)s * 2048ull + e_block + w_r1) * 256ull + (uint64_t)w_c16 * 16ull;

        #pragma unroll
        for (uint32_t step = 0u; step < 4u; ++step) {
            const uint32_t stage = step & 1u;
            const uint32_t next  = stage ^ 1u;
            const uint32_t k0_16 = step * 4u;

            if (step < 3u) {
                const uint64_t soff = (uint64_t)(step + 1u) * 64ull;
                cp_async_cg_16(&smem.comp.w[next][w_r0][w_c16_s * 4u], up_w_data + w_s_base0 + soff, 16);
                cp_async_cg_16(&smem.comp.w[next][w_r1][w_c16_s * 4u], up_w_data + w_s_base1 + soff, 16);
                cp_async_commit();
                if (step == 2u) {
                    cp_async_cg_16_hint(&smem.comp.xn[xn_t0][xn_c16_s * 16u],
                                        xn_fp8 + ((uint64_t)(t_block + (FULL_TILE ? xn_t0 : min(xn_t0, t_last))) * 4ull + s) * 2048ull + e_block + xn_c16 * 16u,
                                        (FULL_TILE || xn_t0 < t_cnt) ? 16 : 0, ef_pol);
                    cp_async_cg_16_hint(&smem.comp.xn[xn_t1][xn_c16_s * 16u],
                                        xn_fp8 + ((uint64_t)(t_block + (FULL_TILE ? xn_t1 : min(xn_t1, t_last))) * 4ull + s) * 2048ull + e_block + xn_c16 * 16u,
                                        (FULL_TILE || xn_t1 < t_cnt) ? 16 : 0, ef_pol);
                    cp_async_commit();
                }
            } else if (s + 1u < 4u) {
                const uint64_t wn_base0 = ((uint64_t)(s + 1u) * 2048ull + e_block + w_r0) * 256ull + (uint64_t)w_c16 * 16ull;
                const uint64_t wn_base1 = ((uint64_t)(s + 1u) * 2048ull + e_block + w_r1) * 256ull + (uint64_t)w_c16 * 16ull;
                cp_async_cg_16(&smem.comp.w[0][w_r0][w_c16_s * 4u], up_w_data + wn_base0, 16);
                cp_async_cg_16(&smem.comp.w[0][w_r1][w_c16_s * 4u], up_w_data + wn_base1, 16);
                cp_async_commit();
            }

            if (warp_active) {
                #pragma unroll
                for (uint32_t ks = 0u; ks < 2u; ++ks) {
                    uint32_t a0_0, a1_0, a2_0, a3_0;
                    uint32_t a0_1, a1_1, a2_1, a3_1;
                    uint32_t b0_a, b1_a, b0_b, b1_b;
                    uint32_t b2_a, b3_a, b2_b, b3_b;
                    const uint32_t ac0 = (k0_16 + ks * 2u + ldm_a_c16) ^ a_sw0;
                    hc_ldmatrix_x4(a0_0, a1_0, a2_0, a3_0,
                        (uint32_t)__cvta_generic_to_shared(&smem.comp.lo[a_row0][ac0 * 4u]));
                    if (m1_active) {
                        const uint32_t ac1 = (k0_16 + ks * 2u + ldm_a_c16) ^ a_sw1;
                        hc_ldmatrix_x4(a0_1, a1_1, a2_1, a3_1,
                            (uint32_t)__cvta_generic_to_shared(&smem.comp.lo[a_row1][ac1 * 4u]));
                    }
                    const uint32_t bc0 = (ks * 2u + ldm_b_c16) ^ b_sw0;
                    const uint32_t bc1 = (ks * 2u + ldm_b_c16) ^ b_sw1;
                    hc_ldmatrix_x4(b0_a, b1_a, b0_b, b1_b,
                        (uint32_t)__cvta_generic_to_shared(&smem.comp.w[stage][b_row0][bc0 * 4u]));
                    hc_ldmatrix_x4(b2_a, b3_a, b2_b, b3_b,
                        (uint32_t)__cvta_generic_to_shared(&smem.comp.w[stage][b_row1][bc1 * 4u]));

                    mma_m16n8k32_e4m3_f32(d0[0][0], d1[0][0], d2[0][0], d3[0][0], a0_0, a1_0, a2_0, a3_0, b0_a, b1_a);
                    mma_m16n8k32_e4m3_f32(d0[0][1], d1[0][1], d2[0][1], d3[0][1], a0_0, a1_0, a2_0, a3_0, b0_b, b1_b);
                    if (m1_active) {
                        mma_m16n8k32_e4m3_f32(d0[1][0], d1[1][0], d2[1][0], d3[1][0], a0_1, a1_1, a2_1, a3_1, b0_a, b1_a);
                        mma_m16n8k32_e4m3_f32(d0[1][1], d1[1][1], d2[1][1], d3[1][1], a0_1, a1_1, a2_1, a3_1, b0_b, b1_b);
                    }
                    mma_m16n8k32_e4m3_f32(d0[0][2], d1[0][2], d2[0][2], d3[0][2], a0_0, a1_0, a2_0, a3_0, b2_a, b3_a);
                    mma_m16n8k32_e4m3_f32(d0[0][3], d1[0][3], d2[0][3], d3[0][3], a0_0, a1_0, a2_0, a3_0, b2_b, b3_b);
                    if (m1_active) {
                        mma_m16n8k32_e4m3_f32(d0[1][2], d1[1][2], d2[1][2], d3[1][2], a0_1, a1_1, a2_1, a3_1, b2_a, b3_a);
                        mma_m16n8k32_e4m3_f32(d0[1][3], d1[1][3], d2[1][3], d3[1][3], a0_1, a1_1, a2_1, a3_1, b2_b, b3_b);
                    }
                }
            }

            if (step < 2u) {
                cp_async_wait_all();
                __syncthreads();
            } else if (step == 2u) {
                hc_cp_async_wait_1();
                __syncthreads();
            } else {
                if (s + 1u < 4u) hc_cp_async_wait_1();
                else             cp_async_wait_all();
                __syncthreads();
            }
        }

        if (warp_active) {
            const uint32_t xsw0_0 = (tr0_0 & 7u) << 4;
            const uint32_t xsw1_0 = (tr1_0 & 7u) << 4;
            const uint32_t xsw0_1 = (tr0_1 & 7u) << 4;
            const uint32_t xsw1_1 = (tr1_1 & 7u) << 4;
            const float* ws_s = up_w_scales + (uint64_t)s * 2048ull + e_block;

            #pragma unroll
            for (uint32_t n = 0u; n < 4u; ++n) {
                const uint32_t ec = e_warp + n * 8u + tid4 * 2u;
                const float2 ws   = __ldg((const float2*)(ws_s + ec));

                if (FULL_TILE || tr0_0 < t_cnt) {
                    const float2 xf = fp8x2_to_f32x2(*(const uint16_t*)&smem.comp.xn[tr0_0][ec ^ xsw0_0]);
                    mix0[0][n] = fmaf(hc_fast_sigmoid_tanh(d0[0][n] * (ws.x * ls0_0)), xf.x, mix0[0][n]);
                    mix1[0][n] = fmaf(hc_fast_sigmoid_tanh(d1[0][n] * (ws.y * ls0_0)), xf.y, mix1[0][n]);
                }
                if (FULL_TILE || tr1_0 < t_cnt) {
                    const float2 xf = fp8x2_to_f32x2(*(const uint16_t*)&smem.comp.xn[tr1_0][ec ^ xsw1_0]);
                    mix2[0][n] = fmaf(hc_fast_sigmoid_tanh(d2[0][n] * (ws.x * ls1_0)), xf.x, mix2[0][n]);
                    mix3[0][n] = fmaf(hc_fast_sigmoid_tanh(d3[0][n] * (ws.y * ls1_0)), xf.y, mix3[0][n]);
                }
                if (FULL_TILE || tr0_1 < t_cnt) {
                    const float2 xf = fp8x2_to_f32x2(*(const uint16_t*)&smem.comp.xn[tr0_1][ec ^ xsw0_1]);
                    mix0[1][n] = fmaf(hc_fast_sigmoid_tanh(d0[1][n] * (ws.x * ls0_1)), xf.x, mix0[1][n]);
                    mix1[1][n] = fmaf(hc_fast_sigmoid_tanh(d1[1][n] * (ws.y * ls0_1)), xf.y, mix1[1][n]);
                }
                if (FULL_TILE || tr1_1 < t_cnt) {
                    const float2 xf = fp8x2_to_f32x2(*(const uint16_t*)&smem.comp.xn[tr1_1][ec ^ xsw1_1]);
                    mix2[1][n] = fmaf(hc_fast_sigmoid_tanh(d2[1][n] * (ws.x * ls1_1)), xf.x, mix2[1][n]);
                    mix3[1][n] = fmaf(hc_fast_sigmoid_tanh(d3[1][n] * (ws.y * ls1_1)), xf.y, mix3[1][n]);
                }
            }
        }
        if (discard_xn_l2 && tid < t_cnt) {
            l2_discard_128b(xn_fp8 + ((uint64_t)(t_block + tid) * 4ull + s) * 2048ull + e_block);
        }
        if (s + 1u < 4u) {
            cp_async_wait_all();
        }
        __syncthreads();
    }

    if constexpr (!FUSE_SH_GATE) {
        if (dst_bf16 != nullptr && dst_mixed_f32 == nullptr) {
            /* Fast compact BF16 SMEM epilogue + 256-bit STG.256 + PDL trigger! */
            auto cvt2 = [](float a, float b) -> uint32_t {
                const __nv_bfloat162_raw r = __float22bfloat162_rn(make_float2(a, b));
                return (uint32_t)r.x | ((uint32_t)r.y << 16);
            };
            if (warp_active) {
                const float osc0_0 = (FULL_TILE || tr0_0 < t_cnt) ? (0.25f * __ldg(xn_scales + t_block + tr0_0)) : 0.0f;
                const float osc1_0 = (FULL_TILE || tr1_0 < t_cnt) ? (0.25f * __ldg(xn_scales + t_block + tr1_0)) : 0.0f;
                const float osc0_1 = (FULL_TILE || tr0_1 < t_cnt) ? (0.25f * __ldg(xn_scales + t_block + tr0_1)) : 0.0f;
                const float osc1_1 = (FULL_TILE || tr1_1 < t_cnt) ? (0.25f * __ldg(xn_scales + t_block + tr1_1)) : 0.0f;
                #pragma unroll
                for (uint32_t n = 0u; n < 4u; ++n) {
                    const uint32_t ec2 = (e_warp >> 1) + n * 4u + tid4;
                    if (FULL_TILE || tr0_0 < t_cnt) smem.ep_b2[tr0_0][ec2] = cvt2(mix0[0][n] * osc0_0, mix1[0][n] * osc0_0);
                    if (FULL_TILE || tr1_0 < t_cnt) smem.ep_b2[tr1_0][ec2] = cvt2(mix2[0][n] * osc1_0, mix3[0][n] * osc1_0);
                    if (FULL_TILE || tr0_1 < t_cnt) smem.ep_b2[tr0_1][ec2] = cvt2(mix0[1][n] * osc0_1, mix1[1][n] * osc0_1);
                    if (FULL_TILE || tr1_1 < t_cnt) smem.ep_b2[tr1_1][ec2] = cvt2(mix2[1][n] * osc1_1, mix3[1][n] * osc1_1);
                }
            }
            __syncthreads();
            const uint32_t c16 = (tid & 7u) * 16u;
            const uint32_t r_base = tid >> 3;
            #pragma unroll
            for (uint32_t step = 0u; step < 2u; ++step) {
                const uint32_t r_loc = step * 32u + r_base;
                if (FULL_TILE || r_loc < t_cnt) {
                    const uint4 lo = *(const uint4*)&smem.ep_b2[r_loc][(c16 >> 1) + 0u];
                    const uint4 hi = *(const uint4*)&smem.ep_b2[r_loc][(c16 >> 1) + 4u];
                    void* dst = dst_bf16 + (uint64_t)(t_block + r_loc) * 2048ull + e_block + c16;
                    asm volatile("st.global.v8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};"
                                 :: "l"(dst), "r"(lo.x), "r"(lo.y), "r"(lo.z), "r"(lo.w),
                                    "r"(hi.x), "r"(hi.y), "r"(hi.z), "r"(hi.w) : "memory");
                }
            }
            pdl_launch_dependents();
            return;
        }
    }

    if (warp_active) {
        const float osc0_0 = (FULL_TILE || tr0_0 < t_cnt) ? (0.25f * __ldg(xn_scales + t_block + tr0_0)) : 0.0f;
        const float osc1_0 = (FULL_TILE || tr1_0 < t_cnt) ? (0.25f * __ldg(xn_scales + t_block + tr1_0)) : 0.0f;
        const float osc0_1 = (FULL_TILE || tr0_1 < t_cnt) ? (0.25f * __ldg(xn_scales + t_block + tr0_1)) : 0.0f;
        const float osc1_1 = (FULL_TILE || tr1_1 < t_cnt) ? (0.25f * __ldg(xn_scales + t_block + tr1_1)) : 0.0f;
        #pragma unroll
        for (uint32_t n = 0u; n < 4u; ++n) {
            const uint32_t ec = e_warp + n * 8u + tid4 * 2u;
            if (FULL_TILE || tr0_0 < t_cnt) *(float2*)&smem.ep[tr0_0][ec] = make_float2(mix0[0][n] * osc0_0, mix1[0][n] * osc0_0);
            if (FULL_TILE || tr1_0 < t_cnt) *(float2*)&smem.ep[tr1_0][ec] = make_float2(mix2[0][n] * osc1_0, mix3[0][n] * osc1_0);
            if (FULL_TILE || tr0_1 < t_cnt) *(float2*)&smem.ep[tr0_1][ec] = make_float2(mix0[1][n] * osc0_1, mix1[1][n] * osc0_1);
            if (FULL_TILE || tr1_1 < t_cnt) *(float2*)&smem.ep[tr1_1][ec] = make_float2(mix2[1][n] * osc1_1, mix3[1][n] * osc1_1);
        }
    }
    __syncthreads();

    if (dst_bf16 || FUSE_SH_GATE) {
        const uint32_t c8     = (tid & 15u) * 8u;
        const uint32_t r_base = tid >> 4;
        float4 sw0{}, sw1{};
        if constexpr (FUSE_SH_GATE) {
            const uint4 wv = *reinterpret_cast<const uint4*>(sh_gate_w + e_block + c8);
            sw0 = make_float4(bf16x2_lo_f32(wv.x), bf16x2_hi_f32(wv.x), bf16x2_lo_f32(wv.y), bf16x2_hi_f32(wv.y));
            sw1 = make_float4(bf16x2_lo_f32(wv.z), bf16x2_hi_f32(wv.z), bf16x2_lo_f32(wv.w), bf16x2_hi_f32(wv.w));
        }
        #pragma unroll
        for (uint32_t step = 0u; step < 4u; ++step) {
            const uint32_t r_loc = step * 16u + r_base;
            float psum = 0.0f;
            if (FULL_TILE || r_loc < t_cnt) {
                const float4 f0 = *(const float4*)&smem.ep[r_loc][c8 + 0u];
                const float4 f1 = *(const float4*)&smem.ep[r_loc][c8 + 4u];
                if (dst_bf16) {
                    const uint2 b0  = pack_bf16x4(f0);
                    const uint2 b1  = pack_bf16x4(f1);
                    *(uint4*)(dst_bf16 + (uint64_t)(t_block + r_loc) * 2048ull + e_block + c8) = make_uint4(b0.x, b0.y, b1.x, b1.y);
                }
                if constexpr (FUSE_SH_GATE) {
                    psum = fmaf(f0.x, sw0.x, fmaf(f0.y, sw0.y, fmaf(f0.z, sw0.z, fmaf(f0.w, sw0.w,
                           fmaf(f1.x, sw1.x, fmaf(f1.y, sw1.y, fmaf(f1.z, sw1.z, f1.w * sw1.w)))))));
                }
            }
            if constexpr (FUSE_SH_GATE) {
                psum += __shfl_xor_sync(0xffffffffu, psum, 8);
                psum += __shfl_xor_sync(0xffffffffu, psum, 4);
                psum += __shfl_xor_sync(0xffffffffu, psum, 2);
                psum += __shfl_xor_sync(0xffffffffu, psum, 1);
                if ((tid & 15u) == 0u && (FULL_TILE || r_loc < t_cnt)) {
                    atomicAdd(dst_sh_gate_logit + (t_block + r_loc), psum);
                }
            }
        }
    }
    if (dst_mixed_f32) {
        const uint32_t c4     = (tid & 31u) * 4u;
        const uint32_t r_base = tid >> 5;
        #pragma unroll
        for (uint32_t step = 0u; step < 8u; ++step) {
            const uint32_t r_loc = step * 8u + r_base;
            if (FULL_TILE || r_loc < t_cnt) {
                *(float4*)(dst_mixed_f32 + (uint64_t)(t_block + r_loc) * 2048ull + e_block + c4) = *(const float4*)&smem.ep[r_loc][c4];
            }
        }
    }
    pdl_launch_dependents();
}

static void ensure_hc_up_v2_carveout() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return;
    static std::mutex s_mu;
    static int s_dev = -1;
    std::lock_guard<std::mutex> lk(s_mu);
    if (s_dev != dev) {
        cudaFuncSetAttribute(hc_up_mix_prefill_fp8_tc_v2_kernel<false, false>,
                             cudaFuncAttributePreferredSharedMemoryCarveout,
                             cudaSharedmemCarveoutMaxShared);
        cudaFuncSetAttribute(hc_up_mix_prefill_fp8_tc_v2_kernel<false, true>,
                             cudaFuncAttributePreferredSharedMemoryCarveout,
                             cudaSharedmemCarveoutMaxShared);
        cudaFuncSetAttribute(hc_up_mix_prefill_fp8_tc_v2_kernel<true, false>,
                             cudaFuncAttributePreferredSharedMemoryCarveout,
                             cudaSharedmemCarveoutMaxShared);
        cudaFuncSetAttribute(hc_up_mix_prefill_fp8_tc_v2_kernel<true, true>,
                             cudaFuncAttributePreferredSharedMemoryCarveout,
                             cudaSharedmemCarveoutMaxShared);
        s_dev = dev;
    }
}

bool launch_hc_up_mix_prefill_fp8_tc_v2(
    const uint8_t* lo_fp8, const float* lo_sc,
    const uint8_t* up_w_data, const float* up_w_scales,
    const uint8_t* xn_fp8, const float* xn_scales,
    uint8_t* dst_fp8, float* dst_fp8_sc,
    __nv_bfloat16* dst_bf16,
    uint8_t* dst_nvfp4_q, uint8_t* dst_nvfp4_sf, float* dst_nvfp4_gsc,
    const __nv_bfloat16* sh_gate_w, float* dst_sh_gate_logit,
    float* dst_mixed_f32,
    __nv_bfloat16* tmp_bf16,
    uint32_t T, uint32_t Tp, uint32_t E, uint32_t rank, uint32_t hc, cudaStream_t stream)
{
    if (E != 2048u || rank != 256u || hc != 4u || T == 0u) return false;
    if ((((uintptr_t)lo_fp8 & 15u) != 0u) || (((uintptr_t)up_w_data & 15u) != 0u) || (((uintptr_t)xn_fp8 & 15u) != 0u)) {
        return false;
    }
    const bool want_nvfp4   = (dst_nvfp4_q != nullptr && dst_nvfp4_sf != nullptr && dst_nvfp4_gsc != nullptr);
    const bool want_sh      = (sh_gate_w != nullptr && dst_sh_gate_logit != nullptr);
    const bool fuse_sh_only = want_sh && (dst_fp8 == nullptr) && !want_nvfp4 &&
                              (((uintptr_t)sh_gate_w & 15u) == 0u);
    const bool need_post    = (dst_fp8 != nullptr) || want_nvfp4 || (want_sh && !fuse_sh_only);

    __nv_bfloat16* up_bf16 = dst_bf16 ? dst_bf16 : (need_post ? tmp_bf16 : nullptr);
    if (need_post && !up_bf16 && !dst_mixed_f32) return false;

    const bool disc_xn = (xn_fp8 != nullptr && ((uintptr_t)xn_fp8 & 127u) == 0u && xn_fp8 != dst_fp8);
    const bool full_t  = ((T & 63u) == 0u);
    ensure_hc_up_v2_carveout();
    const dim3 grid(E / 128u, (T + 63u) / 64u);
    if (fuse_sh_only) {
        if (cudaMemsetAsync(dst_sh_gate_logit, 0, static_cast<size_t>(T) * sizeof(float), stream) != cudaSuccess) {
            return false;
        }
        if (full_t) {
            hc_up_mix_prefill_fp8_tc_v2_kernel<true, true><<<grid, 256, 0, stream>>>(
                up_bf16, dst_mixed_f32, sh_gate_w, dst_sh_gate_logit,
                lo_fp8, lo_sc, up_w_data, up_w_scales, xn_fp8, xn_scales, T, disc_xn);
        } else {
            hc_up_mix_prefill_fp8_tc_v2_kernel<true, false><<<grid, 256, 0, stream>>>(
                up_bf16, dst_mixed_f32, sh_gate_w, dst_sh_gate_logit,
                lo_fp8, lo_sc, up_w_data, up_w_scales, xn_fp8, xn_scales, T, disc_xn);
        }
    } else {
        if (full_t) {
            hc_up_mix_prefill_fp8_tc_v2_kernel<false, true><<<grid, 256, 0, stream>>>(
                up_bf16, dst_mixed_f32, nullptr, nullptr,
                lo_fp8, lo_sc, up_w_data, up_w_scales, xn_fp8, xn_scales, T, disc_xn);
        } else {
            hc_up_mix_prefill_fp8_tc_v2_kernel<false, false><<<grid, 256, 0, stream>>>(
                up_bf16, dst_mixed_f32, nullptr, nullptr,
                lo_fp8, lo_sc, up_w_data, up_w_scales, xn_fp8, xn_scales, T, disc_xn);
        }
    }
    if (cudaGetLastError() != cudaSuccess) return false;

    if (need_post) {
        const bool src_is_bf16 = (up_bf16 != nullptr);
        const void* src_ptr    = src_is_bf16 ? (const void*)up_bf16 : (const void*)dst_mixed_f32;
        const bool discard_src = (tmp_bf16 != nullptr) &&
                                 (src_ptr == (const void*)tmp_bf16) &&
                                 (src_ptr != (const void*)dst_bf16) &&
                                 (((uintptr_t)src_ptr & 127u) == 0u);
        const uint32_t z = 0u;
#define LAUNCH_HC_POST_V2(BF, NV, SH) \
        pdl_launch(hc_post_mix_quant_shgate_kernel<BF, NV, SH, true>, dim3(Tp), dim3(128), 0, stream, true, \
            src_ptr, dst_fp8, dst_fp8_sc, (__nv_bfloat16*)nullptr, dst_nvfp4_q, dst_nvfp4_sf, dst_nvfp4_gsc, \
            sh_gate_w, dst_sh_gate_logit, T, Tp, discard_src, (const uint8_t*)nullptr, z)
        if (src_is_bf16) {
            if (want_nvfp4 && want_sh)       LAUNCH_HC_POST_V2(true, true, true);
            else if (want_nvfp4 && !want_sh) LAUNCH_HC_POST_V2(true, true, false);
            else if (!want_nvfp4 && want_sh) LAUNCH_HC_POST_V2(true, false, true);
            else                             LAUNCH_HC_POST_V2(true, false, false);
        } else {
            if (want_nvfp4 && want_sh)       LAUNCH_HC_POST_V2(false, true, true);
            else if (want_nvfp4 && !want_sh) LAUNCH_HC_POST_V2(false, true, false);
            else if (!want_nvfp4 && want_sh) LAUNCH_HC_POST_V2(false, false, true);
            else                             LAUNCH_HC_POST_V2(false, false, false);
        }
#undef LAUNCH_HC_POST_V2
    }
    return cudaGetLastError() == cudaSuccess;
}

/* ============================================================================
 * 4-Stream Hyper-Connection (HC) SM121 L2-Resident DRAM-Sweep Fusion
 *
 * 1. Custom SM121 QMMA.16832 3-Stage Split-K HC-Down + PDL Reduce+SiLU+Quant
 * 2. Grid-Stride Capped-CTA HC-Up (v4b, 2 CTAs/SM) + PDL Post-Mix
 * 3. SM-Partitioned 2-Stream Overlap (16 SMs HIGH-prio DRAM || 32 SMs LOW-prio TC)
 *    over double-buffered 256-token strips in reverse order!
 * 100% STACK:0 LOCAL:0, CALL.REL==0, <= 1e-4 lossless parity.
 * ============================================================================ */

static constexpr uint32_t kHcFusedStripT  = 256u;
static constexpr uint32_t kHcFusedSplitK  = 8u;
static constexpr uint32_t kHcDramCtas     = 32u;  /* 16 SMs @ 2 CTAs/SM (saturates 99% GB10 DRAM BW) */
static constexpr uint32_t kHcTcGemmCtas   = 64u;  /* 32 SMs @ 2 CTAs/SM (exact 1.0 wave @ st=256/512) */

static inline uint32_t hc_dram_ctas_env() {
    static const uint32_t val = []() -> uint32_t {
        const char* v = std::getenv("SPARKLES_HC_DRAM_CTAS");
        if (!v || v[0] == '\0') return kHcDramCtas;
        const unsigned long p = std::strtoul(v, nullptr, 10);
        return (p >= 8ul && p <= 128ul) ? (uint32_t)p : kHcDramCtas;
    }();
    return val;
}

static inline uint32_t hc_tc_ctas_env() {
    static const uint32_t val = []() -> uint32_t {
        const char* v = std::getenv("SPARKLES_HC_TC_CTAS");
        if (!v || v[0] == '\0') return kHcTcGemmCtas;
        const unsigned long p = std::strtoul(v, nullptr, 10);
        return (p >= 16ul && p <= 128ul) ? (uint32_t)p : kHcTcGemmCtas;
    }();
    return val;
}

static inline bool hc_fused_graph_overlap_env() {
    static const bool val = []() -> bool {
        const char* v = std::getenv("SPARKLES_HC_FUSED_GRAPH_OVERLAP");
        if (!v || v[0] == '\0') return true;
        return std::strcmp(v, "0") != 0 && std::strcmp(v, "false") != 0 && std::strcmp(v, "off") != 0;
    }();
    return val;
}

static inline size_t hc_align256(size_t n) { return (n + 255ull) & ~255ull; }

size_t hc_mix_l2_fused_scratch_bytes(uint32_t T_strip, uint32_t split_k) {
    if (T_strip == 0u) T_strip = kHcFusedStripT;
    if (split_k == 0u) split_k = kHcFusedSplitK;
    const size_t x_fp8_b   = hc_align256((size_t)T_strip * 8192ull);
    const size_t x_sc_b    = hc_align256((size_t)T_strip * sizeof(float));
    const size_t lo_fp8_b  = hc_align256((size_t)T_strip * 256ull);
    const size_t lo_sc_b   = hc_align256((size_t)T_strip * sizeof(float));
    const size_t part_b    = hc_align256((size_t)split_k * (size_t)T_strip * 256ull * sizeof(float));
    const size_t tmp_bf_b  = hc_align256((size_t)T_strip * 2048ull * sizeof(__nv_bfloat16));
    return 2ull * (x_fp8_b + x_sc_b + lo_fp8_b + lo_sc_b + part_b + tmp_bf_b) + 256ull;
}

static __device__ __forceinline__ void hc_st_evict_first_u4(void* ptr, uint64_t pol, uint4 v) {
#if SPARKLES_HAS_L2_CACHE_HINT
    asm volatile("st.global.L1::no_allocate.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(pol) : "memory");
#else
    (void)pol;
    hc_st_cs_u4(ptr, v);
#endif
}

static inline bool hc_post_ef_fp8_env() {
    static const bool val = []() -> bool {
        const char* v = std::getenv("SPARKLES_HC_POST_EF_FP8");
        if (!v || v[0] == '\0') return true;
        return std::strcmp(v, "0") != 0 && std::strcmp(v, "false") != 0 && std::strcmp(v, "off") != 0;
    }();
    return val;
}

static inline bool hc_boundary_uncap_env() {
    static const bool val = []() -> bool {
        const char* v = std::getenv("SPARKLES_HC_BOUNDARY_UNCAP");
        if (!v || v[0] == '\0') return true;
        return std::strcmp(v, "0") != 0 && std::strcmp(v, "false") != 0 && std::strcmp(v, "off") != 0;
    }();
    return val;
}

static inline bool hc_nqi_v2_env() {
    static const bool val = []() -> bool {
        const char* v = std::getenv("SPARKLES_HC_NQI_V2");
        if (!v || v[0] == '\0') return true; /* S37A double-buffered s_blk[2]/s_ss[2]/s_mx[2]/s_inj[2], 3 barriers/tok vs 4, bit-exact */
        return std::strcmp(v, "0") != 0 && std::strcmp(v, "false") != 0 && std::strcmp(v, "off") != 0;
    }();
    return val;
}

static inline int hc_nqi_v3_env() {
    static const int val = []() -> int {
        const char* v = std::getenv("SPARKLES_HC_NQI_V3");
        if (!v || v[0] == '\0') return 0; /* 0 = v2 (default); opt-in 1=v3, 2=v4 (MaxL1 + R[t_next] prefetch), 3=v5 (cp.async R+blk) */
        return static_cast<int>(std::strtol(v, nullptr, 10));
    }();
    return val;
}

static inline uint32_t hc_post_ctas_cap_env() {
    static const uint32_t val = []() -> uint32_t {
        const char* v = std::getenv("SPARKLES_HC_POST_CTAS");
        if (!v || v[0] == '\0') return 0u; /* 0 = default (tc_ctas*2 = 128; 64 regressed +12.3 ms in S38B A-B-C-C-B-A) */
        const unsigned long p = std::strtoul(v, nullptr, 10);
        return (p >= 16ul && p <= 512ul) ? (uint32_t)p : 0u;
    }();
    return val;
}

static inline uint32_t hc_post_ctas_env(uint32_t tc_ctas) {
    const uint32_t cap = hc_post_ctas_cap_env();
    return cap ? cap : (tc_ctas * 2u);
}

static inline bool hc_high_prio_dram_env() {
    static const bool val = []() -> bool {
        const char* v = std::getenv("SPARKLES_HC_HIGH_PRIO_DRAM");
        if (!v || v[0] == '\0') return false; /* S38B true high_p (-5) s_dram vs low_p (0) s_tc */
        return std::strcmp(v, "0") != 0 && std::strcmp(v, "false") != 0 && std::strcmp(v, "off") != 0;
    }();
    return val;
}

static inline int hc_down_tma_fused_env() {
    static const int val = []() -> int {
        const char* v = std::getenv("SPARKLES_HC_DOWN_TMA_FUSED");
        if (!v || v[0] == '\0') return 11; /* S40B default: 11=BM128_256T_S3 (2 CTAs/SM, -50% W_down L2, 1.34-1.77x solo, beats legacy on Attn+MoE HC); 0=legacy 3s+red; 10=BM128_256T_S2 */
        return static_cast<int>(std::strtol(v, nullptr, 10));
    }();
    return val;
}

static inline int hc_up_post_fused_env() {
    static const int val = []() -> int {
        const char* v = std::getenv("SPARKLES_HC_UP_POST_FUSED");
        if (!v || v[0] == '\0') return 0; /* 0=legacy v4b+post (fastest @ strip=512); 2/3=TMA fused (-624 nodes); 4=pure TMA hc_up+PDL */
        if (std::strcmp(v, "true") == 0 || std::strcmp(v, "on") == 0) return 1;
        return static_cast<int>(std::strtol(v, nullptr, 10));
    }();
    return val;
}

/* S38B Grid-stride Attn NQI v3:
 *   - Zero-bank-conflict BF16 uint4 s_blk[2][256] (8 KiB vs 16.5 KiB, 1/2 SMEM BW & energy!)
 *   - Software-pipelined cp.async.cg prefetch of blk[t + gridDim.x] hidden behind RMSNorm + inj_w + quant!
 *   - Per-stream bar.sync (s+1), 128 for RMSNorm (no full-CTA stall for s_ss!)
 *   - Branch-free <HAS_INJ_W> specialization, 100% bit-exact, STACK:0 LOCAL:0. */
template <bool HAS_INJ_W>
static __global__ void __launch_bounds__(512, 2) hc_nqi_l2_fused_v3_gs_kernel(
    __nv_bfloat16* __restrict__ R,
    uint8_t* __restrict__ x_fp8,
    float* __restrict__ x_scales,
    float* __restrict__ inj_buf,
    const __nv_bfloat16* __restrict__ blk,
    const float* __restrict__ gamma,
    const __nv_bfloat16* __restrict__ inj_w,
    uint32_t T,
    float eps)
{
    const uint32_t tid   = threadIdx.x;
    const uint32_t s     = tid >> 7;
    const uint32_t ltid  = tid & 127u;
    const uint32_t sw    = ltid >> 5;
    const uint32_t warp  = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t col16 = ltid * 16u;

    const uint64_t ef_pol   = l2_evict_first_policy();
    const uint64_t el_pol   = hc_l2_evict_last_policy();
    const bool     blk_d128 = (((uintptr_t)blk & 127u) == 0u);

    __shared__ alignas(16) uint4 s_blk[2][256]; /* 8,192 B (16B/thread x 256 threads = 4,096 B/buf!) */
    __shared__ float s_ss[2][4][4];
    __shared__ float s_mx[2][16];
    __shared__ float s_inj[2][4][16];

    if (blockIdx.x < T) {
        if (tid < 256u) {
            cp_async_cg_16_hint(&s_blk[0][tid], blk + (uint64_t)blockIdx.x * 2048ull + (uint64_t)tid * 8ull, 16, ef_pol);
        }
        cp_async_commit();
    }

    uint32_t buf = 0u;
    for (uint32_t t = blockIdx.x; t < T; t += gridDim.x) {
        const uint64_t r_base = ((uint64_t)t * 4u + s) * 2048ull;
        uint4 p0, p1;
        ld_evict_first_256b_u8(R + r_base + col16, ef_pol, p0, p1);
        const float w_inj = 2.0f * hc_fast_sigmoid_tanh(inj_buf[(uint64_t)t * 4u + s] * 0.25f);

        cp_async_wait_all();
        __syncthreads();

        const uint4 bk0 = s_blk[buf][ltid * 2u + 0u];
        const uint4 bk1 = s_blk[buf][ltid * 2u + 1u];

        const uint32_t t_next = t + gridDim.x;
        if (t_next < T) {
            if (tid < 256u) {
                cp_async_cg_16_hint(&s_blk[buf ^ 1u][tid], blk + (uint64_t)t_next * 2048ull + (uint64_t)tid * 8ull, 16, ef_pol);
            }
            cp_async_commit();
        }
        if (blk_d128 && tid < 32u) {
            l2_discard_128b((const uint8_t*)blk + (uint64_t)t * 4096ull + (uint64_t)tid * 128ull);
        }

        float4 v0 = make_float4(fmaf(w_inj, bf16x2_lo_f32(bk0.x), bf16x2_lo_f32(p0.x)),
                                fmaf(w_inj, bf16x2_hi_f32(bk0.x), bf16x2_hi_f32(p0.x)),
                                fmaf(w_inj, bf16x2_lo_f32(bk0.y), bf16x2_lo_f32(p0.y)),
                                fmaf(w_inj, bf16x2_hi_f32(bk0.y), bf16x2_hi_f32(p0.y)));
        float4 v1 = make_float4(fmaf(w_inj, bf16x2_lo_f32(bk0.z), bf16x2_lo_f32(p0.z)),
                                fmaf(w_inj, bf16x2_hi_f32(bk0.z), bf16x2_hi_f32(p0.z)),
                                fmaf(w_inj, bf16x2_lo_f32(bk0.w), bf16x2_lo_f32(p0.w)),
                                fmaf(w_inj, bf16x2_hi_f32(bk0.w), bf16x2_hi_f32(p0.w)));
        float4 v2 = make_float4(fmaf(w_inj, bf16x2_lo_f32(bk1.x), bf16x2_lo_f32(p1.x)),
                                fmaf(w_inj, bf16x2_hi_f32(bk1.x), bf16x2_hi_f32(p1.x)),
                                fmaf(w_inj, bf16x2_lo_f32(bk1.y), bf16x2_lo_f32(p1.y)),
                                fmaf(w_inj, bf16x2_hi_f32(bk1.y), bf16x2_hi_f32(p1.y)));
        float4 v3 = make_float4(fmaf(w_inj, bf16x2_lo_f32(bk1.z), bf16x2_lo_f32(p1.z)),
                                fmaf(w_inj, bf16x2_hi_f32(bk1.z), bf16x2_hi_f32(p1.z)),
                                fmaf(w_inj, bf16x2_lo_f32(bk1.w), bf16x2_lo_f32(p1.w)),
                                fmaf(w_inj, bf16x2_hi_f32(bk1.w), bf16x2_hi_f32(p1.w)));
        hc_st_evict_first_256b_u8(R + r_base + col16, ef_pol, hc_pack_bf16x8(v0, v1), hc_pack_bf16x8(v2, v3));

        float ss = fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v0.z, v0.z, v0.w * v0.w)));
        ss = fmaf(v1.x, v1.x, fmaf(v1.y, v1.y, fmaf(v1.z, v1.z, fmaf(v1.w, v1.w, ss))));
        ss = fmaf(v2.x, v2.x, fmaf(v2.y, v2.y, fmaf(v2.z, v2.z, fmaf(v2.w, v2.w, ss))));
        ss = fmaf(v3.x, v3.x, fmaf(v3.y, v3.y, fmaf(v3.z, v3.z, fmaf(v3.w, v3.w, ss))));
        ss = warp_sum(ss);
        if (lane == 0u) s_ss[buf][s][sw] = ss;
        asm volatile("bar.sync %0, 128;" :: "r"(s + 1u) : "memory");

        const float inv = rsqrtf((s_ss[buf][s][0] + s_ss[buf][s][1] + s_ss[buf][s][2] + s_ss[buf][s][3]) * (1.0f / 2048.0f) + eps);
        const float* gp = gamma;
        asm volatile("" : "+l"(gp));
        const float4* g4 = (const float4*)(gp + (uint64_t)s * 2048ull + col16);
        { const float4 gv = __ldg(g4 + 0u); v0 = make_float4(v0.x * inv * gv.x, v0.y * inv * gv.y, v0.z * inv * gv.z, v0.w * inv * gv.w); }
        { const float4 gv = __ldg(g4 + 1u); v1 = make_float4(v1.x * inv * gv.x, v1.y * inv * gv.y, v1.z * inv * gv.z, v1.w * inv * gv.w); }
        { const float4 gv = __ldg(g4 + 2u); v2 = make_float4(v2.x * inv * gv.x, v2.y * inv * gv.y, v2.z * inv * gv.z, v2.w * inv * gv.w); }
        { const float4 gv = __ldg(g4 + 3u); v3 = make_float4(v3.x * inv * gv.x, v3.y * inv * gv.y, v3.z * inv * gv.z, v3.w * inv * gv.w); }

        float mx = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v2.x), fabsf(v2.y)), fmaxf(fabsf(v2.z), fabsf(v2.w))));
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v3.x), fabsf(v3.y)), fmaxf(fabsf(v3.z), fabsf(v3.w))));
        mx = warp_max(mx);
        if (lane == 0u) s_mx[buf][warp] = mx;

        if constexpr (HAS_INJ_W) {
            const uint32_t k16_base = s * 2048u + col16;
            const uint4* wp0 = (const uint4*)(inj_w + 0ull * 8192ull + k16_base);
            const uint4* wp1 = (const uint4*)(inj_w + 1ull * 8192ull + k16_base);
            const uint4* wp2 = (const uint4*)(inj_w + 2ull * 8192ull + k16_base);
            const uint4* wp3 = (const uint4*)(inj_w + 3ull * 8192ull + k16_base);
            float d0 = bf16_oct_dot(__ldg(wp0 + 0u), v0, v1) + bf16_oct_dot(__ldg(wp0 + 1u), v2, v3);
            float d1 = bf16_oct_dot(__ldg(wp1 + 0u), v0, v1) + bf16_oct_dot(__ldg(wp1 + 1u), v2, v3);
            float d2 = bf16_oct_dot(__ldg(wp2 + 0u), v0, v1) + bf16_oct_dot(__ldg(wp2 + 1u), v2, v3);
            float d3 = bf16_oct_dot(__ldg(wp3 + 0u), v0, v1) + bf16_oct_dot(__ldg(wp3 + 1u), v2, v3);
            d0 = warp_sum(d0); d1 = warp_sum(d1); d2 = warp_sum(d2); d3 = warp_sum(d3);
            if (lane == 0u) {
                s_inj[buf][0][warp] = d0; s_inj[buf][1][warp] = d1; s_inj[buf][2][warp] = d2; s_inj[buf][3][warp] = d3;
            }
        }
        __syncthreads();

        if constexpr (HAS_INJ_W) {
            if (tid < 4u) {
                float sum = 0.0f;
                #pragma unroll
                for (uint32_t w = 0u; w < 16u; ++w) sum += s_inj[buf][tid][w];
                inj_buf[(uint64_t)t * 4u + tid] = sum;
            }
        }
        float bmx = s_mx[buf][lane & 15u];
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) bmx = fmaxf(bmx, __shfl_xor_sync(0xffffffffu, bmx, off));
        const float sc = bmx * (1.0f / 448.0f), safe_sc = (sc > 1e-30f) ? sc : 1.0f;
        if (tid == 0u) x_scales[t] = safe_sc;
        const float inv_s = fast_rcp_f32(safe_sc);
        hc_st_evict_last_u4(((uint4*)(x_fp8 + (uint64_t)t * 8192ull)) + (s * 128u + ltid), el_pol, make_uint4(
            dev_float4_to_e4m3x4_rn(make_float4(v0.x * inv_s, v0.y * inv_s, v0.z * inv_s, v0.w * inv_s)),
            dev_float4_to_e4m3x4_rn(make_float4(v1.x * inv_s, v1.y * inv_s, v1.z * inv_s, v1.w * inv_s)),
            dev_float4_to_e4m3x4_rn(make_float4(v2.x * inv_s, v2.y * inv_s, v2.z * inv_s, v2.w * inv_s)),
            dev_float4_to_e4m3x4_rn(make_float4(v3.x * inv_s, v3.y * inv_s, v3.z * inv_s, v3.w * inv_s))));
        buf ^= 1u;
    }
}

/* S38B Attn NQI v4: MAX-L1 carveout (pins 96 KiB gamma+inj_w in 109 KiB L1!),
 * pipelined cp.async blk[t_next], AND software-pipelined R[t_next] prefetch hidden behind RMSNorm+inj_w+quant! */
template <bool HAS_INJ_W>
static __global__ void __launch_bounds__(512, 2) hc_nqi_l2_fused_v4_gs_kernel(
    __nv_bfloat16* __restrict__ R,
    uint8_t* __restrict__ x_fp8,
    float* __restrict__ x_scales,
    float* __restrict__ inj_buf,
    const __nv_bfloat16* __restrict__ blk,
    const float* __restrict__ gamma,
    const __nv_bfloat16* __restrict__ inj_w,
    uint32_t T,
    float eps)
{
    const uint32_t tid   = threadIdx.x;
    const uint32_t s     = tid >> 7;
    const uint32_t ltid  = tid & 127u;
    const uint32_t sw    = ltid >> 5;
    const uint32_t warp  = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t col16 = ltid * 16u;

    const uint64_t ef_pol   = l2_evict_first_policy();
    const uint64_t el_pol   = hc_l2_evict_last_policy();
    const bool     blk_d128 = (((uintptr_t)blk & 127u) == 0u);

    __shared__ alignas(16) uint4 s_blk[2][256]; /* 8,192 B (leaves ~109 KiB L1 when carved MaxL1!) */
    __shared__ float s_ss[2][4][4];
    __shared__ float s_mx[2][16];
    __shared__ float s_inj[2][4][16];

    uint4 cur_p0{}, cur_p1{};
    if (blockIdx.x < T) {
        const uint64_t r0 = ((uint64_t)blockIdx.x * 4u + s) * 2048ull + col16;
        ld_evict_first_256b_u8(R + r0, ef_pol, cur_p0, cur_p1);
        if (tid < 256u) {
            cp_async_cg_16_hint(&s_blk[0][tid], blk + (uint64_t)blockIdx.x * 2048ull + (uint64_t)tid * 8ull, 16, ef_pol);
        }
        cp_async_commit();
    }

    uint32_t buf = 0u;
    for (uint32_t t = blockIdx.x; t < T; t += gridDim.x) {
        const uint64_t r_base = ((uint64_t)t * 4u + s) * 2048ull;
        const float w_inj = 2.0f * hc_fast_sigmoid_tanh(inj_buf[(uint64_t)t * 4u + s] * 0.25f);

        cp_async_wait_all();
        __syncthreads();

        const uint4 bk0 = s_blk[buf][ltid * 2u + 0u];
        const uint4 bk1 = s_blk[buf][ltid * 2u + 1u];

        const uint32_t t_next = t + gridDim.x;
        if (t_next < T) {
            if (tid < 256u) {
                cp_async_cg_16_hint(&s_blk[buf ^ 1u][tid], blk + (uint64_t)t_next * 2048ull + (uint64_t)tid * 8ull, 16, ef_pol);
            }
            cp_async_commit();
        }
        if (blk_d128 && tid < 32u) {
            l2_discard_128b((const uint8_t*)blk + (uint64_t)t * 4096ull + (uint64_t)tid * 128ull);
        }

        float4 v0 = make_float4(fmaf(w_inj, bf16x2_lo_f32(bk0.x), bf16x2_lo_f32(cur_p0.x)),
                                fmaf(w_inj, bf16x2_hi_f32(bk0.x), bf16x2_hi_f32(cur_p0.x)),
                                fmaf(w_inj, bf16x2_lo_f32(bk0.y), bf16x2_lo_f32(cur_p0.y)),
                                fmaf(w_inj, bf16x2_hi_f32(bk0.y), bf16x2_hi_f32(cur_p0.y)));
        float4 v1 = make_float4(fmaf(w_inj, bf16x2_lo_f32(bk0.z), bf16x2_lo_f32(cur_p0.z)),
                                fmaf(w_inj, bf16x2_hi_f32(bk0.z), bf16x2_hi_f32(cur_p0.z)),
                                fmaf(w_inj, bf16x2_lo_f32(bk0.w), bf16x2_lo_f32(cur_p0.w)),
                                fmaf(w_inj, bf16x2_hi_f32(bk0.w), bf16x2_hi_f32(cur_p0.w)));
        float4 v2 = make_float4(fmaf(w_inj, bf16x2_lo_f32(bk1.x), bf16x2_lo_f32(cur_p1.x)),
                                fmaf(w_inj, bf16x2_hi_f32(bk1.x), bf16x2_hi_f32(cur_p1.x)),
                                fmaf(w_inj, bf16x2_lo_f32(bk1.y), bf16x2_lo_f32(cur_p1.y)),
                                fmaf(w_inj, bf16x2_hi_f32(bk1.y), bf16x2_hi_f32(cur_p1.y)));
        float4 v3 = make_float4(fmaf(w_inj, bf16x2_lo_f32(bk1.z), bf16x2_lo_f32(cur_p1.z)),
                                fmaf(w_inj, bf16x2_hi_f32(bk1.z), bf16x2_hi_f32(cur_p1.z)),
                                fmaf(w_inj, bf16x2_lo_f32(bk1.w), bf16x2_lo_f32(cur_p1.w)),
                                fmaf(w_inj, bf16x2_hi_f32(bk1.w), bf16x2_hi_f32(cur_p1.w)));
        hc_st_evict_first_256b_u8(R + r_base + col16, ef_pol, hc_pack_bf16x8(v0, v1), hc_pack_bf16x8(v2, v3));

        /* cur_p0/cur_p1 are now DEAD: issue R[t_next] DRAM load RIGHT NOW so it overlaps RMSNorm+inj_w+quant! */
        if (t_next < T) {
            ld_evict_first_256b_u8(R + ((uint64_t)t_next * 4u + s) * 2048ull + col16, ef_pol, cur_p0, cur_p1);
        }

        float ss = fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v0.z, v0.z, v0.w * v0.w)));
        ss = fmaf(v1.x, v1.x, fmaf(v1.y, v1.y, fmaf(v1.z, v1.z, fmaf(v1.w, v1.w, ss))));
        ss = fmaf(v2.x, v2.x, fmaf(v2.y, v2.y, fmaf(v2.z, v2.z, fmaf(v2.w, v2.w, ss))));
        ss = fmaf(v3.x, v3.x, fmaf(v3.y, v3.y, fmaf(v3.z, v3.z, fmaf(v3.w, v3.w, ss))));
        ss = warp_sum(ss);
        if (lane == 0u) s_ss[buf][s][sw] = ss;
        asm volatile("bar.sync %0, 128;" :: "r"(s + 1u) : "memory");

        const float inv = rsqrtf((s_ss[buf][s][0] + s_ss[buf][s][1] + s_ss[buf][s][2] + s_ss[buf][s][3]) * (1.0f / 2048.0f) + eps);
        const float* gp = gamma;
        asm volatile("" : "+l"(gp));
        const float4* g4 = (const float4*)(gp + (uint64_t)s * 2048ull + col16);
        { const float4 gv = __ldg(g4 + 0u); v0 = make_float4(v0.x * inv * gv.x, v0.y * inv * gv.y, v0.z * inv * gv.z, v0.w * inv * gv.w); }
        { const float4 gv = __ldg(g4 + 1u); v1 = make_float4(v1.x * inv * gv.x, v1.y * inv * gv.y, v1.z * inv * gv.z, v1.w * inv * gv.w); }
        { const float4 gv = __ldg(g4 + 2u); v2 = make_float4(v2.x * inv * gv.x, v2.y * inv * gv.y, v2.z * inv * gv.z, v2.w * inv * gv.w); }
        { const float4 gv = __ldg(g4 + 3u); v3 = make_float4(v3.x * inv * gv.x, v3.y * inv * gv.y, v3.z * inv * gv.z, v3.w * inv * gv.w); }

        float mx = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v2.x), fabsf(v2.y)), fmaxf(fabsf(v2.z), fabsf(v2.w))));
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v3.x), fabsf(v3.y)), fmaxf(fabsf(v3.z), fabsf(v3.w))));
        mx = warp_max(mx);
        if (lane == 0u) s_mx[buf][warp] = mx;

        if constexpr (HAS_INJ_W) {
            const uint32_t k16_base = s * 2048u + col16;
            const uint4* wp0 = (const uint4*)(inj_w + 0ull * 8192ull + k16_base);
            const uint4* wp1 = (const uint4*)(inj_w + 1ull * 8192ull + k16_base);
            const uint4* wp2 = (const uint4*)(inj_w + 2ull * 8192ull + k16_base);
            const uint4* wp3 = (const uint4*)(inj_w + 3ull * 8192ull + k16_base);
            float d0 = bf16_oct_dot(__ldg(wp0 + 0u), v0, v1) + bf16_oct_dot(__ldg(wp0 + 1u), v2, v3);
            float d1 = bf16_oct_dot(__ldg(wp1 + 0u), v0, v1) + bf16_oct_dot(__ldg(wp1 + 1u), v2, v3);
            float d2 = bf16_oct_dot(__ldg(wp2 + 0u), v0, v1) + bf16_oct_dot(__ldg(wp2 + 1u), v2, v3);
            float d3 = bf16_oct_dot(__ldg(wp3 + 0u), v0, v1) + bf16_oct_dot(__ldg(wp3 + 1u), v2, v3);
            d0 = warp_sum(d0); d1 = warp_sum(d1); d2 = warp_sum(d2); d3 = warp_sum(d3);
            if (lane == 0u) {
                s_inj[buf][0][warp] = d0; s_inj[buf][1][warp] = d1; s_inj[buf][2][warp] = d2; s_inj[buf][3][warp] = d3;
            }
        }
        __syncthreads();

        if constexpr (HAS_INJ_W) {
            if (tid < 4u) {
                float sum = 0.0f;
                #pragma unroll
                for (uint32_t w = 0u; w < 16u; ++w) sum += s_inj[buf][tid][w];
                inj_buf[(uint64_t)t * 4u + tid] = sum;
            }
        }
        float bmx = s_mx[buf][lane & 15u];
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) bmx = fmaxf(bmx, __shfl_xor_sync(0xffffffffu, bmx, off));
        const float sc = bmx * (1.0f / 448.0f), safe_sc = (sc > 1e-30f) ? sc : 1.0f;
        if (tid == 0u) x_scales[t] = safe_sc;
        const float inv_s = fast_rcp_f32(safe_sc);
        hc_st_evict_last_u4(((uint4*)(x_fp8 + (uint64_t)t * 8192ull)) + (s * 128u + ltid), el_pol, make_uint4(
            dev_float4_to_e4m3x4_rn(make_float4(v0.x * inv_s, v0.y * inv_s, v0.z * inv_s, v0.w * inv_s)),
            dev_float4_to_e4m3x4_rn(make_float4(v1.x * inv_s, v1.y * inv_s, v1.z * inv_s, v1.w * inv_s)),
            dev_float4_to_e4m3x4_rn(make_float4(v2.x * inv_s, v2.y * inv_s, v2.z * inv_s, v2.w * inv_s)),
            dev_float4_to_e4m3x4_rn(make_float4(v3.x * inv_s, v3.y * inv_s, v3.z * inv_s, v3.w * inv_s))));
        buf ^= 1u;
    }
}

/* S38B Attn NQI v5: Double-buffered cp.async s_R[2][1024] (32 KiB) + s_blk[2][256] (8 KiB) = 40.75 KiB (2 CTAs/SM!).
 * ZERO register pressure for R[t_next] prefetch; full hardware cp.async overlap of 20 KiB/tok behind RMSNorm+inj_w+quant! */
template <bool HAS_INJ_W>
static __global__ void __launch_bounds__(512, 2) hc_nqi_l2_fused_v5_gs_kernel(
    __nv_bfloat16* __restrict__ R,
    uint8_t* __restrict__ x_fp8,
    float* __restrict__ x_scales,
    float* __restrict__ inj_buf,
    const __nv_bfloat16* __restrict__ blk,
    const float* __restrict__ gamma,
    const __nv_bfloat16* __restrict__ inj_w,
    uint32_t T,
    float eps)
{
    const uint32_t tid   = threadIdx.x;
    const uint32_t s     = tid >> 7;
    const uint32_t ltid  = tid & 127u;
    const uint32_t sw    = ltid >> 5;
    const uint32_t warp  = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t col16 = ltid * 16u;

    const uint64_t ef_pol   = l2_evict_first_policy();
    const uint64_t el_pol   = hc_l2_evict_last_policy();
    const bool     blk_d128 = (((uintptr_t)blk & 127u) == 0u);

    __shared__ alignas(16) uint4 s_R[2][1024];  /* 32,768 B (2 x 16 KiB) */
    __shared__ alignas(16) uint4 s_blk[2][256]; /*  8,192 B (2 x  4 KiB) */
    __shared__ float s_ss[2][4][4];
    __shared__ float s_mx[2][16];
    __shared__ float s_inj[2][4][16];

    auto issue_tok = [&](uint32_t b_idx, uint32_t tok) {
        const __nv_bfloat16* rp = R + ((uint64_t)tok * 4u + s) * 2048ull + col16;
        cp_async_cg_16_hint(&s_R[b_idx][tid * 2u + 0u], rp + 0u, 16, ef_pol);
        cp_async_cg_16_hint(&s_R[b_idx][tid * 2u + 1u], rp + 8u, 16, ef_pol);
        if (tid < 256u) {
            cp_async_cg_16_hint(&s_blk[b_idx][tid], blk + (uint64_t)tok * 2048ull + (uint64_t)tid * 8ull, 16, ef_pol);
        }
        cp_async_commit();
    };

    if (blockIdx.x < T) {
        issue_tok(0u, blockIdx.x);
    }

    uint32_t buf = 0u;
    for (uint32_t t = blockIdx.x; t < T; t += gridDim.x) {
        const uint64_t r_base = ((uint64_t)t * 4u + s) * 2048ull;
        const float w_inj = 2.0f * hc_fast_sigmoid_tanh(inj_buf[(uint64_t)t * 4u + s] * 0.25f);

        cp_async_wait_all();
        __syncthreads();

        const uint4 p0  = s_R[buf][tid * 2u + 0u];
        const uint4 p1  = s_R[buf][tid * 2u + 1u];
        const uint4 bk0 = s_blk[buf][ltid * 2u + 0u];
        const uint4 bk1 = s_blk[buf][ltid * 2u + 1u];

        const uint32_t t_next = t + gridDim.x;
        if (t_next < T) {
            issue_tok(buf ^ 1u, t_next);
        }
        if (blk_d128 && tid < 32u) {
            l2_discard_128b((const uint8_t*)blk + (uint64_t)t * 4096ull + (uint64_t)tid * 128ull);
        }

        float4 v0 = make_float4(fmaf(w_inj, bf16x2_lo_f32(bk0.x), bf16x2_lo_f32(p0.x)),
                                fmaf(w_inj, bf16x2_hi_f32(bk0.x), bf16x2_hi_f32(p0.x)),
                                fmaf(w_inj, bf16x2_lo_f32(bk0.y), bf16x2_lo_f32(p0.y)),
                                fmaf(w_inj, bf16x2_hi_f32(bk0.y), bf16x2_hi_f32(p0.y)));
        float4 v1 = make_float4(fmaf(w_inj, bf16x2_lo_f32(bk0.z), bf16x2_lo_f32(p0.z)),
                                fmaf(w_inj, bf16x2_hi_f32(bk0.z), bf16x2_hi_f32(p0.z)),
                                fmaf(w_inj, bf16x2_lo_f32(bk0.w), bf16x2_lo_f32(p0.w)),
                                fmaf(w_inj, bf16x2_hi_f32(bk0.w), bf16x2_hi_f32(p0.w)));
        float4 v2 = make_float4(fmaf(w_inj, bf16x2_lo_f32(bk1.x), bf16x2_lo_f32(p1.x)),
                                fmaf(w_inj, bf16x2_hi_f32(bk1.x), bf16x2_hi_f32(p1.x)),
                                fmaf(w_inj, bf16x2_lo_f32(bk1.y), bf16x2_lo_f32(p1.y)),
                                fmaf(w_inj, bf16x2_hi_f32(bk1.y), bf16x2_hi_f32(p1.y)));
        float4 v3 = make_float4(fmaf(w_inj, bf16x2_lo_f32(bk1.z), bf16x2_lo_f32(p1.z)),
                                fmaf(w_inj, bf16x2_hi_f32(bk1.z), bf16x2_hi_f32(p1.z)),
                                fmaf(w_inj, bf16x2_lo_f32(bk1.w), bf16x2_lo_f32(p1.w)),
                                fmaf(w_inj, bf16x2_hi_f32(bk1.w), bf16x2_hi_f32(p1.w)));
        hc_st_evict_first_256b_u8(R + r_base + col16, ef_pol, hc_pack_bf16x8(v0, v1), hc_pack_bf16x8(v2, v3));

        float ss = fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v0.z, v0.z, v0.w * v0.w)));
        ss = fmaf(v1.x, v1.x, fmaf(v1.y, v1.y, fmaf(v1.z, v1.z, fmaf(v1.w, v1.w, ss))));
        ss = fmaf(v2.x, v2.x, fmaf(v2.y, v2.y, fmaf(v2.z, v2.z, fmaf(v2.w, v2.w, ss))));
        ss = fmaf(v3.x, v3.x, fmaf(v3.y, v3.y, fmaf(v3.z, v3.z, fmaf(v3.w, v3.w, ss))));
        ss = warp_sum(ss);
        if (lane == 0u) s_ss[buf][s][sw] = ss;
        asm volatile("bar.sync %0, 128;" :: "r"(s + 1u) : "memory");

        const float inv = rsqrtf((s_ss[buf][s][0] + s_ss[buf][s][1] + s_ss[buf][s][2] + s_ss[buf][s][3]) * (1.0f / 2048.0f) + eps);
        const float* gp = gamma;
        asm volatile("" : "+l"(gp));
        const float4* g4 = (const float4*)(gp + (uint64_t)s * 2048ull + col16);
        { const float4 gv = __ldg(g4 + 0u); v0 = make_float4(v0.x * inv * gv.x, v0.y * inv * gv.y, v0.z * inv * gv.z, v0.w * inv * gv.w); }
        { const float4 gv = __ldg(g4 + 1u); v1 = make_float4(v1.x * inv * gv.x, v1.y * inv * gv.y, v1.z * inv * gv.z, v1.w * inv * gv.w); }
        { const float4 gv = __ldg(g4 + 2u); v2 = make_float4(v2.x * inv * gv.x, v2.y * inv * gv.y, v2.z * inv * gv.z, v2.w * inv * gv.w); }
        { const float4 gv = __ldg(g4 + 3u); v3 = make_float4(v3.x * inv * gv.x, v3.y * inv * gv.y, v3.z * inv * gv.z, v3.w * inv * gv.w); }

        float mx = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v2.x), fabsf(v2.y)), fmaxf(fabsf(v2.z), fabsf(v2.w))));
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v3.x), fabsf(v3.y)), fmaxf(fabsf(v3.z), fabsf(v3.w))));
        mx = warp_max(mx);
        if (lane == 0u) s_mx[buf][warp] = mx;

        if constexpr (HAS_INJ_W) {
            const uint32_t k16_base = s * 2048u + col16;
            const uint4* wp0 = (const uint4*)(inj_w + 0ull * 8192ull + k16_base);
            const uint4* wp1 = (const uint4*)(inj_w + 1ull * 8192ull + k16_base);
            const uint4* wp2 = (const uint4*)(inj_w + 2ull * 8192ull + k16_base);
            const uint4* wp3 = (const uint4*)(inj_w + 3ull * 8192ull + k16_base);
            float d0 = bf16_oct_dot(__ldg(wp0 + 0u), v0, v1) + bf16_oct_dot(__ldg(wp0 + 1u), v2, v3);
            float d1 = bf16_oct_dot(__ldg(wp1 + 0u), v0, v1) + bf16_oct_dot(__ldg(wp1 + 1u), v2, v3);
            float d2 = bf16_oct_dot(__ldg(wp2 + 0u), v0, v1) + bf16_oct_dot(__ldg(wp2 + 1u), v2, v3);
            float d3 = bf16_oct_dot(__ldg(wp3 + 0u), v0, v1) + bf16_oct_dot(__ldg(wp3 + 1u), v2, v3);
            d0 = warp_sum(d0); d1 = warp_sum(d1); d2 = warp_sum(d2); d3 = warp_sum(d3);
            if (lane == 0u) {
                s_inj[buf][0][warp] = d0; s_inj[buf][1][warp] = d1; s_inj[buf][2][warp] = d2; s_inj[buf][3][warp] = d3;
            }
        }
        __syncthreads();

        if constexpr (HAS_INJ_W) {
            if (tid < 4u) {
                float sum = 0.0f;
                #pragma unroll
                for (uint32_t w = 0u; w < 16u; ++w) sum += s_inj[buf][tid][w];
                inj_buf[(uint64_t)t * 4u + tid] = sum;
            }
        }
        float bmx = s_mx[buf][lane & 15u];
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) bmx = fmaxf(bmx, __shfl_xor_sync(0xffffffffu, bmx, off));
        const float sc = bmx * (1.0f / 448.0f), safe_sc = (sc > 1e-30f) ? sc : 1.0f;
        if (tid == 0u) x_scales[t] = safe_sc;
        const float inv_s = fast_rcp_f32(safe_sc);
        hc_st_evict_last_u4(((uint4*)(x_fp8 + (uint64_t)t * 8192ull)) + (s * 128u + ltid), el_pol, make_uint4(
            dev_float4_to_e4m3x4_rn(make_float4(v0.x * inv_s, v0.y * inv_s, v0.z * inv_s, v0.w * inv_s)),
            dev_float4_to_e4m3x4_rn(make_float4(v1.x * inv_s, v1.y * inv_s, v1.z * inv_s, v1.w * inv_s)),
            dev_float4_to_e4m3x4_rn(make_float4(v2.x * inv_s, v2.y * inv_s, v2.z * inv_s, v2.w * inv_s)),
            dev_float4_to_e4m3x4_rn(make_float4(v3.x * inv_s, v3.y * inv_s, v3.z * inv_s, v3.w * inv_s))));
        buf ^= 1u;
    }
}

/* S37A Grid-stride Attn NQI v2 (double-buffered s_blk[2]/s_ss[2]/s_mx[2]/s_inj[2], 3 barriers/tok vs 4, 1x blk load, STACK:0 LOCAL:0). */
static __global__ void __launch_bounds__(512, 2) hc_nqi_l2_fused_v2_gs_kernel(
    __nv_bfloat16* __restrict__ R,
    uint8_t* __restrict__ x_fp8,
    float* __restrict__ x_scales,
    float* __restrict__ inj_buf,
    const __nv_bfloat16* __restrict__ blk,
    const float* __restrict__ gamma,
    const __nv_bfloat16* __restrict__ inj_w,
    uint32_t T,
    float eps,
    const float* __restrict__ blk_w_scales,
    const float* __restrict__ blk_x_scales)
{
    const uint32_t tid   = threadIdx.x;
    const uint32_t s     = tid >> 7;
    const uint32_t ltid  = tid & 127u;
    const uint32_t sw    = ltid >> 5;
    const uint32_t warp  = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t col16 = ltid * 16u;

    const uint64_t ef_pol   = l2_evict_first_policy();
    const uint64_t el_pol   = hc_l2_evict_last_policy();
    const bool     blk_d128 = (((uintptr_t)blk & 127u) == 0u);

    __shared__ float4 s_blk[2][4][129];
    __shared__ float  s_ss[2][4][4];
    __shared__ float  s_mx[2][16];
    __shared__ float  s_inj[2][4][16];

    uint32_t buf = 0u;
    for (uint32_t t = blockIdx.x; t < T; t += gridDim.x) {
        const uint64_t r_base = ((uint64_t)t * 4u + s) * 2048ull;
        uint4 p0, p1;
        ld_evict_first_256b_u8(R + r_base + col16, ef_pol, p0, p1);
        {
            const uint2 sb = ld_evict_first_u2((const uint2*)blk + (uint64_t)t * 512ull + tid, ef_pol);
            if (blk_w_scales != nullptr) {
                const float xs = blk_x_scales ? __ldg(blk_x_scales + t) : 1.0f;
                const float* wsp = blk_w_scales;
                asm volatile("" : "+l"(wsp));
                const float4 ws = __ldg((const float4*)wsp + tid);
                s_blk[buf][tid & 3u][tid >> 2] = make_float4(
                    bf16x2_lo_f32(sb.x) * ws.x * xs, bf16x2_hi_f32(sb.x) * ws.y * xs,
                    bf16x2_lo_f32(sb.y) * ws.z * xs, bf16x2_hi_f32(sb.y) * ws.w * xs);
            } else {
                s_blk[buf][tid & 3u][tid >> 2] = make_float4(
                    bf16x2_lo_f32(sb.x), bf16x2_hi_f32(sb.x),
                    bf16x2_lo_f32(sb.y), bf16x2_hi_f32(sb.y));
            }
        }
        const float w_inj = 2.0f * hc_fast_sigmoid_tanh(inj_buf[(uint64_t)t * 4u + s] * 0.25f);
        __syncthreads();
        if (blk_d128 && tid < 32u) l2_discard_128b((const uint8_t*)blk + (uint64_t)t * 4096ull + (uint64_t)tid * 128ull);

        const float4 b0 = s_blk[buf][0][ltid], b1 = s_blk[buf][1][ltid], b2 = s_blk[buf][2][ltid], b3 = s_blk[buf][3][ltid];
        float4 v0 = make_float4(fmaf(w_inj, b0.x, bf16x2_lo_f32(p0.x)), fmaf(w_inj, b0.y, bf16x2_hi_f32(p0.x)),
                                fmaf(w_inj, b0.z, bf16x2_lo_f32(p0.y)), fmaf(w_inj, b0.w, bf16x2_hi_f32(p0.y)));
        float4 v1 = make_float4(fmaf(w_inj, b1.x, bf16x2_lo_f32(p0.z)), fmaf(w_inj, b1.y, bf16x2_hi_f32(p0.z)),
                                fmaf(w_inj, b1.z, bf16x2_lo_f32(p0.w)), fmaf(w_inj, b1.w, bf16x2_hi_f32(p0.w)));
        float4 v2 = make_float4(fmaf(w_inj, b2.x, bf16x2_lo_f32(p1.x)), fmaf(w_inj, b2.y, bf16x2_hi_f32(p1.x)),
                                fmaf(w_inj, b2.z, bf16x2_lo_f32(p1.y)), fmaf(w_inj, b2.w, bf16x2_hi_f32(p1.y)));
        float4 v3 = make_float4(fmaf(w_inj, b3.x, bf16x2_lo_f32(p1.z)), fmaf(w_inj, b3.y, bf16x2_hi_f32(p1.z)),
                                fmaf(w_inj, b3.z, bf16x2_lo_f32(p1.w)), fmaf(w_inj, b3.w, bf16x2_hi_f32(p1.w)));
        hc_st_evict_first_256b_u8(R + r_base + col16, ef_pol, hc_pack_bf16x8(v0, v1), hc_pack_bf16x8(v2, v3));

        float ss = fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v0.z, v0.z, v0.w * v0.w)));
        ss = fmaf(v1.x, v1.x, fmaf(v1.y, v1.y, fmaf(v1.z, v1.z, fmaf(v1.w, v1.w, ss))));
        ss = fmaf(v2.x, v2.x, fmaf(v2.y, v2.y, fmaf(v2.z, v2.z, fmaf(v2.w, v2.w, ss))));
        ss = fmaf(v3.x, v3.x, fmaf(v3.y, v3.y, fmaf(v3.z, v3.z, fmaf(v3.w, v3.w, ss))));
        ss = warp_sum(ss);
        if (lane == 0u) s_ss[buf][s][sw] = ss;
        __syncthreads();

        const float inv = rsqrtf((s_ss[buf][s][0] + s_ss[buf][s][1] + s_ss[buf][s][2] + s_ss[buf][s][3]) * (1.0f / 2048.0f) + eps);
        const float* gp = gamma;
        asm volatile("" : "+l"(gp));
        const float4* g4 = (const float4*)(gp + (uint64_t)s * 2048ull + col16);
        { const float4 gv = __ldg(g4 + 0u); v0 = make_float4(v0.x * inv * gv.x, v0.y * inv * gv.y, v0.z * inv * gv.z, v0.w * inv * gv.w); }
        { const float4 gv = __ldg(g4 + 1u); v1 = make_float4(v1.x * inv * gv.x, v1.y * inv * gv.y, v1.z * inv * gv.z, v1.w * inv * gv.w); }
        { const float4 gv = __ldg(g4 + 2u); v2 = make_float4(v2.x * inv * gv.x, v2.y * inv * gv.y, v2.z * inv * gv.z, v2.w * inv * gv.w); }
        { const float4 gv = __ldg(g4 + 3u); v3 = make_float4(v3.x * inv * gv.x, v3.y * inv * gv.y, v3.z * inv * gv.z, v3.w * inv * gv.w); }

        float mx = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v2.x), fabsf(v2.y)), fmaxf(fabsf(v2.z), fabsf(v2.w))));
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v3.x), fabsf(v3.y)), fmaxf(fabsf(v3.z), fabsf(v3.w))));
        mx = warp_max(mx);
        if (lane == 0u) s_mx[buf][warp] = mx;

        if (inj_w != nullptr) {
            const uint32_t k16_base = s * 2048u + col16;
            const uint4* wp0 = (const uint4*)(inj_w + 0ull * 8192ull + k16_base);
            const uint4* wp1 = (const uint4*)(inj_w + 1ull * 8192ull + k16_base);
            const uint4* wp2 = (const uint4*)(inj_w + 2ull * 8192ull + k16_base);
            const uint4* wp3 = (const uint4*)(inj_w + 3ull * 8192ull + k16_base);
            float d0 = bf16_oct_dot(__ldg(wp0 + 0u), v0, v1) + bf16_oct_dot(__ldg(wp0 + 1u), v2, v3);
            float d1 = bf16_oct_dot(__ldg(wp1 + 0u), v0, v1) + bf16_oct_dot(__ldg(wp1 + 1u), v2, v3);
            float d2 = bf16_oct_dot(__ldg(wp2 + 0u), v0, v1) + bf16_oct_dot(__ldg(wp2 + 1u), v2, v3);
            float d3 = bf16_oct_dot(__ldg(wp3 + 0u), v0, v1) + bf16_oct_dot(__ldg(wp3 + 1u), v2, v3);
            d0 = warp_sum(d0); d1 = warp_sum(d1); d2 = warp_sum(d2); d3 = warp_sum(d3);
            if (lane == 0u) {
                s_inj[buf][0][warp] = d0; s_inj[buf][1][warp] = d1; s_inj[buf][2][warp] = d2; s_inj[buf][3][warp] = d3;
            }
        }
        __syncthreads();

        if (inj_w != nullptr && tid < 4u) {
            float sum = 0.0f;
            #pragma unroll
            for (uint32_t w = 0u; w < 16u; ++w) sum += s_inj[buf][tid][w];
            inj_buf[(uint64_t)t * 4u + tid] = sum;
        }
        float bmx = s_mx[buf][lane & 15u];
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) bmx = fmaxf(bmx, __shfl_xor_sync(0xffffffffu, bmx, off));
        const float sc = bmx * (1.0f / 448.0f), safe_sc = (sc > 1e-30f) ? sc : 1.0f;
        if (tid == 0u) x_scales[t] = safe_sc;
        const float inv_s = fast_rcp_f32(safe_sc);
        hc_st_evict_last_u4(((uint4*)(x_fp8 + (uint64_t)t * 8192ull)) + (s * 128u + ltid), el_pol, make_uint4(
            dev_float4_to_e4m3x4_rn(make_float4(v0.x * inv_s, v0.y * inv_s, v0.z * inv_s, v0.w * inv_s)),
            dev_float4_to_e4m3x4_rn(make_float4(v1.x * inv_s, v1.y * inv_s, v1.z * inv_s, v1.w * inv_s)),
            dev_float4_to_e4m3x4_rn(make_float4(v2.x * inv_s, v2.y * inv_s, v2.z * inv_s, v2.w * inv_s)),
            dev_float4_to_e4m3x4_rn(make_float4(v3.x * inv_s, v3.y * inv_s, v3.z * inv_s, v3.w * inv_s))));
        buf ^= 1u;
    }
}

/* Grid-stride Attn NQI for BF16 residual + BF16 blk (STACK:0 LOCAL:0). */
static __global__ void __launch_bounds__(512, 2) hc_nqi_l2_fused_gs_kernel(
    __nv_bfloat16* __restrict__ R,
    uint8_t* __restrict__ x_fp8,
    float* __restrict__ x_scales,
    float* __restrict__ inj_buf,
    const __nv_bfloat16* __restrict__ blk,
    const float* __restrict__ gamma,
    const __nv_bfloat16* __restrict__ inj_w,
    uint32_t T,
    float eps,
    const float* __restrict__ blk_w_scales,
    const float* __restrict__ blk_x_scales)
{
    const uint32_t tid   = threadIdx.x;
    const uint32_t s     = tid >> 7;
    const uint32_t ltid  = tid & 127u;
    const uint32_t sw    = ltid >> 5;
    const uint32_t warp  = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t col16 = ltid * 16u;

    const uint64_t ef_pol = l2_evict_first_policy();
    const uint64_t el_pol = hc_l2_evict_last_policy();

    __shared__ float4 s_blk[4][129];
    __shared__ float  s_ss[4][4];
    __shared__ float  s_mx[16];
    __shared__ float  s_inj[4][16];

    for (uint32_t t = blockIdx.x; t < T; t += gridDim.x) {
        const uint64_t r_base = ((uint64_t)t * 4u + s) * 2048ull;
        uint4 p0, p1;
        ld_evict_first_256b_u8(R + r_base + col16, ef_pol, p0, p1);
        {
            const uint2 sb = ld_evict_first_u2((const uint2*)blk + (uint64_t)t * 512ull + tid, ef_pol);
            if (blk_w_scales != nullptr) {
                const float xs = blk_x_scales ? blk_x_scales[t] : 1.0f;
                const float* wsp = blk_w_scales;
                asm volatile("" : "+l"(wsp));
                const float4 ws = __ldg((const float4*)wsp + tid);
                s_blk[tid & 3u][tid >> 2] = make_float4(
                    bf16x2_lo_f32(sb.x) * ws.x * xs, bf16x2_hi_f32(sb.x) * ws.y * xs,
                    bf16x2_lo_f32(sb.y) * ws.z * xs, bf16x2_hi_f32(sb.y) * ws.w * xs);
            } else {
                s_blk[tid & 3u][tid >> 2] = make_float4(
                    bf16x2_lo_f32(sb.x), bf16x2_hi_f32(sb.x),
                    bf16x2_lo_f32(sb.y), bf16x2_hi_f32(sb.y));
            }
        }
        const float w_inj = 2.0f * hc_fast_sigmoid_tanh(inj_buf[(uint64_t)t * 4u + s] * 0.25f);
        __syncthreads();
        if (tid < 32u) l2_discard_128b((const uint8_t*)blk + (uint64_t)t * 4096ull + (uint64_t)tid * 128ull);

        const float4 b0 = s_blk[0][ltid], b1 = s_blk[1][ltid], b2 = s_blk[2][ltid], b3 = s_blk[3][ltid];
        float4 v0 = make_float4(fmaf(w_inj, b0.x, bf16x2_lo_f32(p0.x)), fmaf(w_inj, b0.y, bf16x2_hi_f32(p0.x)),
                                fmaf(w_inj, b0.z, bf16x2_lo_f32(p0.y)), fmaf(w_inj, b0.w, bf16x2_hi_f32(p0.y)));
        float4 v1 = make_float4(fmaf(w_inj, b1.x, bf16x2_lo_f32(p0.z)), fmaf(w_inj, b1.y, bf16x2_hi_f32(p0.z)),
                                fmaf(w_inj, b1.z, bf16x2_lo_f32(p0.w)), fmaf(w_inj, b1.w, bf16x2_hi_f32(p0.w)));
        float4 v2 = make_float4(fmaf(w_inj, b2.x, bf16x2_lo_f32(p1.x)), fmaf(w_inj, b2.y, bf16x2_hi_f32(p1.x)),
                                fmaf(w_inj, b2.z, bf16x2_lo_f32(p1.y)), fmaf(w_inj, b2.w, bf16x2_hi_f32(p1.y)));
        float4 v3 = make_float4(fmaf(w_inj, b3.x, bf16x2_lo_f32(p1.z)), fmaf(w_inj, b3.y, bf16x2_hi_f32(p1.z)),
                                fmaf(w_inj, b3.z, bf16x2_lo_f32(p1.w)), fmaf(w_inj, b3.w, bf16x2_hi_f32(p1.w)));
        hc_st_evict_first_256b_u8(R + r_base + col16, ef_pol, hc_pack_bf16x8(v0, v1), hc_pack_bf16x8(v2, v3));

        float ss = fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v0.z, v0.z, v0.w * v0.w)));
        ss = fmaf(v1.x, v1.x, fmaf(v1.y, v1.y, fmaf(v1.z, v1.z, fmaf(v1.w, v1.w, ss))));
        ss = fmaf(v2.x, v2.x, fmaf(v2.y, v2.y, fmaf(v2.z, v2.z, fmaf(v2.w, v2.w, ss))));
        ss = fmaf(v3.x, v3.x, fmaf(v3.y, v3.y, fmaf(v3.z, v3.z, fmaf(v3.w, v3.w, ss))));
        ss = warp_sum(ss);
        if (lane == 0u) s_ss[s][sw] = ss;
        __syncthreads();

        const float inv = rsqrtf((s_ss[s][0] + s_ss[s][1] + s_ss[s][2] + s_ss[s][3]) * (1.0f / 2048.0f) + eps);
        const float* gp = gamma;
        asm volatile("" : "+l"(gp));
        const float4* g4 = (const float4*)(gp + (uint64_t)s * 2048ull + col16);
        { const float4 g = __ldg(g4 + 0u); v0 = make_float4(v0.x * inv * g.x, v0.y * inv * g.y, v0.z * inv * g.z, v0.w * inv * g.w); }
        { const float4 g = __ldg(g4 + 1u); v1 = make_float4(v1.x * inv * g.x, v1.y * inv * g.y, v1.z * inv * g.z, v1.w * inv * g.w); }
        { const float4 g = __ldg(g4 + 2u); v2 = make_float4(v2.x * inv * g.x, v2.y * inv * g.y, v2.z * inv * g.z, v2.w * inv * g.w); }
        { const float4 g = __ldg(g4 + 3u); v3 = make_float4(v3.x * inv * g.x, v3.y * inv * g.y, v3.z * inv * g.z, v3.w * inv * g.w); }

        float mx = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v2.x), fabsf(v2.y)), fmaxf(fabsf(v2.z), fabsf(v2.w))));
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v3.x), fabsf(v3.y)), fmaxf(fabsf(v3.z), fabsf(v3.w))));
        mx = warp_max(mx);
        if (lane == 0u) s_mx[warp] = mx;

        if (inj_w != nullptr) {
            const uint32_t k16_base = s * 2048u + col16;
            const uint4* wp0 = (const uint4*)(inj_w + 0ull * 8192ull + k16_base);
            const uint4* wp1 = (const uint4*)(inj_w + 1ull * 8192ull + k16_base);
            const uint4* wp2 = (const uint4*)(inj_w + 2ull * 8192ull + k16_base);
            const uint4* wp3 = (const uint4*)(inj_w + 3ull * 8192ull + k16_base);
            float d0 = bf16_oct_dot(__ldg(wp0 + 0u), v0, v1) + bf16_oct_dot(__ldg(wp0 + 1u), v2, v3);
            float d1 = bf16_oct_dot(__ldg(wp1 + 0u), v0, v1) + bf16_oct_dot(__ldg(wp1 + 1u), v2, v3);
            float d2 = bf16_oct_dot(__ldg(wp2 + 0u), v0, v1) + bf16_oct_dot(__ldg(wp2 + 1u), v2, v3);
            float d3 = bf16_oct_dot(__ldg(wp3 + 0u), v0, v1) + bf16_oct_dot(__ldg(wp3 + 1u), v2, v3);
            d0 = warp_sum(d0); d1 = warp_sum(d1); d2 = warp_sum(d2); d3 = warp_sum(d3);
            if (lane == 0u) {
                s_inj[0][warp] = d0; s_inj[1][warp] = d1; s_inj[2][warp] = d2; s_inj[3][warp] = d3;
            }
        }
        __syncthreads();

        if (inj_w != nullptr && tid < 4u) {
            float sum = 0.0f;
            #pragma unroll
            for (uint32_t w = 0u; w < 16u; ++w) sum += s_inj[tid][w];
            inj_buf[(uint64_t)t * 4u + tid] = sum;
        }
        float bmx = s_mx[lane & 15u];
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) bmx = fmaxf(bmx, __shfl_xor_sync(0xffffffffu, bmx, off));
        const float sc = bmx * (1.0f / 448.0f), safe_sc = (sc > 1e-30f) ? sc : 1.0f;
        if (tid == 0u) x_scales[t] = safe_sc;
        const float inv_s = fast_rcp_f32(safe_sc);
        hc_st_evict_last_u4(((uint4*)(x_fp8 + (uint64_t)t * 8192ull)) + (s * 128u + ltid), el_pol, make_uint4(
            dev_float4_to_e4m3x4_rn(make_float4(v0.x * inv_s, v0.y * inv_s, v0.z * inv_s, v0.w * inv_s)),
            dev_float4_to_e4m3x4_rn(make_float4(v1.x * inv_s, v1.y * inv_s, v1.z * inv_s, v1.w * inv_s)),
            dev_float4_to_e4m3x4_rn(make_float4(v2.x * inv_s, v2.y * inv_s, v2.z * inv_s, v2.w * inv_s)),
            dev_float4_to_e4m3x4_rn(make_float4(v3.x * inv_s, v3.y * inv_s, v3.z * inv_s, v3.w * inv_s))));
        if (t + gridDim.x < T) __syncthreads();
    }
}

/* Custom SM121 QMMA.16832 3-Stage Split-K HC-Down GEMM (K=8192, N=256, BM=64, BN=128, BK=64).
 * 2 CTAs/SM (37 KiB SMEM, REG~92, STACK:0 LOCAL:0). */
template <bool FULL_TILE>
static __global__ void __launch_bounds__(256, 2) hc_down_3s_gs_kernel(
    float* __restrict__ d_part,
    const uint8_t* __restrict__ x_fp8,
    const uint8_t* __restrict__ w_fp8,
    uint32_t T,
    uint32_t split_k,
    uint32_t n_m_tiles)
{
    const uint32_t total_tiles = n_m_tiles * 2u * split_k;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t gid = lane >> 2, tid4 = lane & 3u;
    const uint32_t m_warp = (warp >> 2) * 32u, n_warp = (warp & 3u) * 32u;

    __shared__ alignas(16) uint32_t s_a[3][64][16];
    __shared__ alignas(16) uint32_t s_b[3][128][16];

    const uint32_t a_r = tid >> 2, a_c = tid & 3u, a_cs = a_c ^ ((a_r >> 1) & 3u);
    const uint32_t b_r0 = tid >> 2, b_r1 = b_r0 + 64u, b_c = tid & 3u, b_cs = b_c ^ ((b_r0 >> 1) & 3u);
    const uint32_t ldm_a_r = ((lane >> 3) & 1u) * 8u + (lane & 7u), ldm_a_c = lane >> 4;
    const uint32_t ldm_b_r = ((lane >> 4) * 8u) + (lane & 7u),      ldm_b_c = (lane >> 3) & 1u;
    const uint32_t a_row0 = m_warp + ldm_a_r, a_row1 = a_row0 + 16u;
    const uint32_t a_sw0 = (a_row0 >> 1) & 3u, a_sw1 = (a_row1 >> 1) & 3u;
    const uint32_t b_row0 = n_warp + ldm_b_r, b_row1 = b_row0 + 16u;
    const uint32_t b_sw0 = (b_row0 >> 1) & 3u, b_sw1 = (b_row1 >> 1) & 3u;
    const uint32_t total_steps = 128u;
    const uint32_t steps_per_sk = (total_steps + split_k - 1u) / split_k;
    const uint64_t el_pol = hc_l2_evict_last_policy();

    for (uint32_t tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
        const uint32_t sk = tile_id / (n_m_tiles * 2u);
        const uint32_t rem = tile_id - sk * (n_m_tiles * 2u);
        const uint32_t n_block = (rem & 1u) * 128u;
        const uint32_t m_block = (rem >> 1) * 64u;
        const uint32_t t_cnt = FULL_TILE ? 64u : min(64u, T - m_block), t_last = t_cnt - 1u;
        const uint32_t step0 = sk * steps_per_sk, step1 = min(step0 + steps_per_sk, total_steps);
        const uint32_t n_steps = (step1 > step0) ? (step1 - step0) : 0u;
        if (n_steps == 0u) continue;

        const uint64_t a_row_base = (uint64_t)(m_block + (FULL_TILE ? a_r : min(a_r, t_last))) * 8192ull + (uint64_t)a_c * 16ull;
        const int a_bytes = (FULL_TILE || a_r < t_cnt) ? 16 : 0;
        const uint64_t b_row0_base = (uint64_t)(n_block + b_r0) * 8192ull + (uint64_t)b_c * 16ull;
        const uint64_t b_row1_base = (uint64_t)(n_block + b_r1) * 8192ull + (uint64_t)b_c * 16ull;

        #pragma unroll
        for (uint32_t p = 0u; p < 2u; ++p) {
            if (p < n_steps) {
                const uint64_t k_off = (uint64_t)(step0 + p) * 64ull;
                cp_async_cg_16_hint(&s_a[p][a_r][a_cs * 4u], x_fp8 + a_row_base + k_off, a_bytes, el_pol);
                cp_async_cg_16_hint(&s_b[p][b_r0][b_cs * 4u], w_fp8 + b_row0_base + k_off, 16, el_pol);
                cp_async_cg_16_hint(&s_b[p][b_r1][b_cs * 4u], w_fp8 + b_row1_base + k_off, 16, el_pol);
                cp_async_commit();
            }
        }
        float d0[2][4], d1[2][4], d2[2][4], d3[2][4];
        #pragma unroll
        for (int m = 0; m < 2; ++m)
            #pragma unroll
            for (int n = 0; n < 4; ++n) d0[m][n] = d1[m][n] = d2[m][n] = d3[m][n] = 0.0f;

        if (n_steps >= 2u) hc_cp_async_wait_1(); else cp_async_wait_all();
        __syncthreads();

        uint32_t r_stg = 0u;
        for (uint32_t step = 0u; step < n_steps; ++step) {
            if (step + 2u < n_steps) {
                const uint32_t w_stg = (r_stg == 0u) ? 2u : (r_stg - 1u);
                const uint64_t k_off = (uint64_t)(step0 + step + 2u) * 64ull;
                cp_async_cg_16_hint(&s_a[w_stg][a_r][a_cs * 4u], x_fp8 + a_row_base + k_off, a_bytes, el_pol);
                cp_async_cg_16_hint(&s_b[w_stg][b_r0][b_cs * 4u], w_fp8 + b_row0_base + k_off, 16, el_pol);
                cp_async_cg_16_hint(&s_b[w_stg][b_r1][b_cs * 4u], w_fp8 + b_row1_base + k_off, 16, el_pol);
                cp_async_commit();
            }
            {
                uint32_t a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1;
                uint32_t b0_a, b1_a, b0_b, b1_b, b2_a, b3_a, b2_b, b3_b;
                /* ks = 0: load A & B, then overlap ks=1 B0 load with ks=0 B2 MMAs (0 extra regs!). */
                hc_ldmatrix_x4(a0_0, a1_0, a2_0, a3_0, (uint32_t)__cvta_generic_to_shared(&s_a[r_stg][a_row0][(ldm_a_c ^ a_sw0) * 4u]));
                hc_ldmatrix_x4(a0_1, a1_1, a2_1, a3_1, (uint32_t)__cvta_generic_to_shared(&s_a[r_stg][a_row1][(ldm_a_c ^ a_sw1) * 4u]));
                hc_ldmatrix_x4(b0_a, b1_a, b0_b, b1_b, (uint32_t)__cvta_generic_to_shared(&s_b[r_stg][b_row0][(ldm_b_c ^ b_sw0) * 4u]));
                hc_ldmatrix_x4(b2_a, b3_a, b2_b, b3_b, (uint32_t)__cvta_generic_to_shared(&s_b[r_stg][b_row1][(ldm_b_c ^ b_sw1) * 4u]));
                mma_m16n8k32_e4m3_f32(d0[0][0], d1[0][0], d2[0][0], d3[0][0], a0_0, a1_0, a2_0, a3_0, b0_a, b1_a);
                mma_m16n8k32_e4m3_f32(d0[0][1], d1[0][1], d2[0][1], d3[0][1], a0_0, a1_0, a2_0, a3_0, b0_b, b1_b);
                mma_m16n8k32_e4m3_f32(d0[1][0], d1[1][0], d2[1][0], d3[1][0], a0_1, a1_1, a2_1, a3_1, b0_a, b1_a);
                mma_m16n8k32_e4m3_f32(d0[1][1], d1[1][1], d2[1][1], d3[1][1], a0_1, a1_1, a2_1, a3_1, b0_b, b1_b);
                hc_ldmatrix_x4(b0_a, b1_a, b0_b, b1_b, (uint32_t)__cvta_generic_to_shared(&s_b[r_stg][b_row0][((2u + ldm_b_c) ^ b_sw0) * 4u]));
                mma_m16n8k32_e4m3_f32(d0[0][2], d1[0][2], d2[0][2], d3[0][2], a0_0, a1_0, a2_0, a3_0, b2_a, b3_a);
                mma_m16n8k32_e4m3_f32(d0[0][3], d1[0][3], d2[0][3], d3[0][3], a0_0, a1_0, a2_0, a3_0, b2_b, b3_b);
                hc_ldmatrix_x4(a0_0, a1_0, a2_0, a3_0, (uint32_t)__cvta_generic_to_shared(&s_a[r_stg][a_row0][((2u + ldm_a_c) ^ a_sw0) * 4u]));
                mma_m16n8k32_e4m3_f32(d0[1][2], d1[1][2], d2[1][2], d3[1][2], a0_1, a1_1, a2_1, a3_1, b2_a, b3_a);
                mma_m16n8k32_e4m3_f32(d0[1][3], d1[1][3], d2[1][3], d3[1][3], a0_1, a1_1, a2_1, a3_1, b2_b, b3_b);
                /* ks = 1: B0 and A0 already in flight / ready! */
                hc_ldmatrix_x4(a0_1, a1_1, a2_1, a3_1, (uint32_t)__cvta_generic_to_shared(&s_a[r_stg][a_row1][((2u + ldm_a_c) ^ a_sw1) * 4u]));
                hc_ldmatrix_x4(b2_a, b3_a, b2_b, b3_b, (uint32_t)__cvta_generic_to_shared(&s_b[r_stg][b_row1][((2u + ldm_b_c) ^ b_sw1) * 4u]));
                mma_m16n8k32_e4m3_f32(d0[0][0], d1[0][0], d2[0][0], d3[0][0], a0_0, a1_0, a2_0, a3_0, b0_a, b1_a);
                mma_m16n8k32_e4m3_f32(d0[0][1], d1[0][1], d2[0][1], d3[0][1], a0_0, a1_0, a2_0, a3_0, b0_b, b1_b);
                mma_m16n8k32_e4m3_f32(d0[1][0], d1[1][0], d2[1][0], d3[1][0], a0_1, a1_1, a2_1, a3_1, b0_a, b1_a);
                mma_m16n8k32_e4m3_f32(d0[1][1], d1[1][1], d2[1][1], d3[1][1], a0_1, a1_1, a2_1, a3_1, b0_b, b1_b);
                mma_m16n8k32_e4m3_f32(d0[0][2], d1[0][2], d2[0][2], d3[0][2], a0_0, a1_0, a2_0, a3_0, b2_a, b3_a);
                mma_m16n8k32_e4m3_f32(d0[0][3], d1[0][3], d2[0][3], d3[0][3], a0_0, a1_0, a2_0, a3_0, b2_b, b3_b);
                mma_m16n8k32_e4m3_f32(d0[1][2], d1[1][2], d2[1][2], d3[1][2], a0_1, a1_1, a2_1, a3_1, b2_a, b3_a);
                mma_m16n8k32_e4m3_f32(d0[1][3], d1[1][3], d2[1][3], d3[1][3], a0_1, a1_1, a2_1, a3_1, b2_b, b3_b);
            }
            if (step + 1u < n_steps) {
                if (step + 2u < n_steps) hc_cp_async_wait_1(); else cp_async_wait_all();
                __syncthreads();
                r_stg = (r_stg == 2u) ? 0u : (r_stg + 1u);
            }
        }
        float* dst_sk = d_part + (uint64_t)sk * (uint64_t)T * 256ull;
        const uint32_t tr0_0 = m_warp + gid, tr1_0 = tr0_0 + 8u, tr0_1 = tr0_0 + 16u, tr1_1 = tr0_1 + 8u;
        #pragma unroll
        for (uint32_t n = 0u; n < 4u; ++n) {
            const uint32_t nc = n_block + n_warp + n * 8u + tid4 * 2u;
            if (FULL_TILE || tr0_0 < t_cnt) *(float2*)(dst_sk + (uint64_t)(m_block + tr0_0) * 256ull + nc) = make_float2(d0[0][n], d1[0][n]);
            if (FULL_TILE || tr1_0 < t_cnt) *(float2*)(dst_sk + (uint64_t)(m_block + tr1_0) * 256ull + nc) = make_float2(d2[0][n], d3[0][n]);
            if (FULL_TILE || tr0_1 < t_cnt) *(float2*)(dst_sk + (uint64_t)(m_block + tr0_1) * 256ull + nc) = make_float2(d0[1][n], d1[1][n]);
            if (FULL_TILE || tr1_1 < t_cnt) *(float2*)(dst_sk + (uint64_t)(m_block + tr1_1) * 256ull + nc) = make_float2(d2[1][n], d3[1][n]);
        }
        if (tile_id + gridDim.x < total_tiles) __syncthreads();
    }
    __syncthreads();
    pdl_launch_dependents();
}

/* Grid-stride PDL Split-K Reduce + SiLU(x/4) + Per-Token FP8 Quant + L2 Discard of d_part. */
static __global__ void __launch_bounds__(128, 4) hc_down_red_gs_kernel(
    uint8_t* __restrict__ dst_fp8,
    float* __restrict__ dst_scales,
    const float* __restrict__ d_part,
    const float* __restrict__ w_scales,
    const float* __restrict__ x_scales,
    uint32_t T,
    uint32_t split_k,
    bool discard_part_l2,
    uint32_t zero_opaque)
{
    const uint32_t tid = threadIdx.x;
    const float2 ws = ((const float2*)w_scales)[tid];
    pdl_wait_fenced(zero_opaque);
    __shared__ float smem[2][4];
    const uint64_t stride = (uint64_t)T * 128ull;
    uint32_t buf = 0u;

    for (uint32_t t = blockIdx.x; t < T; t += gridDim.x) {
        const float xs = x_scales[t] * 0.25f;
        float s0 = 0.0f, s1 = 0.0f;
        const float2* p2 = (const float2*)d_part + (uint64_t)t * 128ull + tid;
        for (uint32_t sk = 0u; sk < split_k; ++sk) {
            const float2 v = p2[(uint64_t)sk * stride];
            s0 += v.x;
            s1 += v.y;
        }
        const float v0 = fast_silu_f32(s0 * ws.x * xs);
        const float v1 = fast_silu_f32(s1 * ws.y * xs);
        float mx = warp_max(fmaxf(fabsf(v0), fabsf(v1)));
        if ((tid & 31u) == 0u) smem[buf][tid >> 5] = mx;
        __syncthreads();
        if (discard_part_l2 && tid < 8u * split_k) {
            const uint32_t sk = tid >> 3, ln = tid & 7u;
            l2_discard_128b((const uint8_t*)d_part + ((uint64_t)sk * (uint64_t)T + t) * 1024ull + (uint64_t)ln * 128ull);
        }
        const float bmx = fmaxf(fmaxf(smem[buf][0], smem[buf][1]), fmaxf(smem[buf][2], smem[buf][3]));
        const float sc = bmx * (1.0f / 448.0f), safe_sc = (sc > 1e-30f) ? sc : 1.0f;
        if (tid == 0u) dst_scales[t] = safe_sc;
        const float inv_s = fast_rcp_f32(safe_sc);
        ((uint16_t*)(dst_fp8 + (uint64_t)t * 256ull))[tid] =
            (uint16_t)__nv_cvt_float2_to_fp8x2(make_float2(v0 * inv_s, v1 * inv_s), __NV_SATFINITE, __NV_E4M3);
        buf ^= 1u;
    }
}

/* Grid-stride HC-Up v4b (2 CTAs/SM, 40 KiB SMEM, MUFU.TANH, BF16 ep_b2 + STG.256, PDL). */
template <bool FULL_TILE, bool ST_EF = false>
static __global__ void __launch_bounds__(256, 2) hc_up_v4b_gs_kernel(
    __nv_bfloat16* __restrict__ dst_bf16,
    const uint8_t* __restrict__ lo_fp8,
    const float* __restrict__ lo_sc,
    const uint8_t* __restrict__ up_w_data,
    const float* __restrict__ up_w_scales,
    const uint8_t* __restrict__ xn_fp8,
    const float* __restrict__ xn_scales,
    uint32_t T,
    uint32_t n_t_tiles,
    bool discard_xn_l2)
{
    const uint32_t total_tiles = n_t_tiles * 16u;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t gid = lane >> 2, tid4 = lane & 3u;
    const uint32_t t_warp = (warp >> 2) * 32u, e_warp = (warp & 3u) * 32u;

    __shared__ union {
        struct { alignas(16) uint32_t lo[64][64]; alignas(16) uint32_t w[2][128][16]; alignas(16) uint8_t xn[64][128]; } comp;
        alignas(16) uint32_t ep_b2[64][68];
    } smem;

    const uint32_t lo_t_base = tid >> 4, lo_c16 = tid & 15u;
    const uint32_t w_r0 = tid >> 2, w_r1 = w_r0 + 64u, w_c16 = tid & 3u, w_c16_s = w_c16 ^ ((w_r0 >> 1) & 3u);
    const uint32_t xn_t0 = tid >> 3, xn_t1 = xn_t0 + 32u, xn_c16 = tid & 7u, xn_c16_s = xn_c16 ^ (xn_t0 & 7u);
    const uint64_t ef_pol = l2_evict_first_policy();
    const uint64_t el_pol = hc_l2_evict_last_policy();

    const uint32_t ldm_a_t_off = ((lane >> 3) & 1u) * 8u + (lane & 7u), ldm_a_c16 = lane >> 4;
    const uint32_t ldm_b_e_off = ((lane >> 4) * 8u) + (lane & 7u), ldm_b_c16 = (lane >> 3) & 1u;
    const uint32_t a_row0 = t_warp + ldm_a_t_off, a_row1 = a_row0 + 16u;
    const uint32_t a_sw0 = a_row0 & 7u, a_sw1 = a_row1 & 7u;
    const uint32_t b_row0 = e_warp + ldm_b_e_off, b_row1 = b_row0 + 16u;
    const uint32_t b_sw0 = (b_row0 >> 1) & 3u, b_sw1 = (b_row1 >> 1) & 3u;
    const uint32_t tr0_0 = t_warp + gid, tr1_0 = tr0_0 + 8u, tr0_1 = tr0_0 + 16u, tr1_1 = tr0_1 + 8u;

    for (uint32_t tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
        const uint32_t t_block = (tile_id >> 4) * 64u;
        const uint32_t e_block = (tile_id & 15u) * 128u;
        const uint32_t t_cnt = FULL_TILE ? 64u : min(64u, T - t_block), t_last = t_cnt - 1u;

        #pragma unroll
        for (uint32_t g = 0u; g < 4u; ++g) {
            const uint32_t tl = lo_t_base + g * 16u;
            const uint32_t tg = t_block + (FULL_TILE ? tl : min(tl, t_last));
            cp_async_ca_16(&smem.comp.lo[tl][(lo_c16 ^ (tl & 7u)) * 4u],
                           lo_fp8 + (uint64_t)tg * 256ull + (uint64_t)lo_c16 * 16ull, (FULL_TILE || tl < t_cnt) ? 16 : 0);
        }
        cp_async_cg_16_hint(&smem.comp.w[0][w_r0][w_c16_s * 4u], up_w_data + (uint64_t)(e_block + w_r0) * 256ull + (uint64_t)w_c16 * 16ull, 16, el_pol);
        cp_async_cg_16_hint(&smem.comp.w[0][w_r1][w_c16_s * 4u], up_w_data + (uint64_t)(e_block + w_r1) * 256ull + (uint64_t)w_c16 * 16ull, 16, el_pol);
        cp_async_commit();

        const float ls0_0 = (FULL_TILE || tr0_0 < t_cnt) ? __ldg(lo_sc + t_block + tr0_0) : 0.0f;
        const float ls1_0 = (FULL_TILE || tr1_0 < t_cnt) ? __ldg(lo_sc + t_block + tr1_0) : 0.0f;
        const float ls0_1 = (FULL_TILE || tr0_1 < t_cnt) ? __ldg(lo_sc + t_block + tr0_1) : 0.0f;
        const float ls1_1 = (FULL_TILE || tr1_1 < t_cnt) ? __ldg(lo_sc + t_block + tr1_1) : 0.0f;

        float mix0[2][4], mix1[2][4], mix2[2][4], mix3[2][4];
        #pragma unroll
        for (int m = 0; m < 2; ++m)
            #pragma unroll
            for (int n = 0; n < 4; ++n) mix0[m][n] = mix1[m][n] = mix2[m][n] = mix3[m][n] = 0.0f;

        cp_async_wait_all();
        __syncthreads();

        #pragma unroll 1
        for (uint32_t s = 0u; s < 4u; ++s) {
            float d0[2][4], d1[2][4], d2[2][4], d3[2][4];
            #pragma unroll
            for (int m = 0; m < 2; ++m)
                #pragma unroll
                for (int n = 0; n < 4; ++n) d0[m][n] = d1[m][n] = d2[m][n] = d3[m][n] = 0.0f;

            const uint64_t w_s_base0 = ((uint64_t)s * 2048ull + e_block + w_r0) * 256ull + (uint64_t)w_c16 * 16ull;
            const uint64_t w_s_base1 = ((uint64_t)s * 2048ull + e_block + w_r1) * 256ull + (uint64_t)w_c16 * 16ull;

            #pragma unroll
            for (uint32_t step = 0u; step < 4u; ++step) {
                const uint32_t stage = step & 1u, next = stage ^ 1u, k0_16 = step * 4u;
                if (step < 3u) {
                    const uint64_t soff = (uint64_t)(step + 1u) * 64ull;
                    cp_async_cg_16_hint(&smem.comp.w[next][w_r0][w_c16_s * 4u], up_w_data + w_s_base0 + soff, 16, el_pol);
                    cp_async_cg_16_hint(&smem.comp.w[next][w_r1][w_c16_s * 4u], up_w_data + w_s_base1 + soff, 16, el_pol);
                    cp_async_commit();
                    if (step == 2u) {
                        cp_async_cg_16_hint(&smem.comp.xn[xn_t0][xn_c16_s * 16u],
                                            xn_fp8 + ((uint64_t)(t_block + (FULL_TILE ? xn_t0 : min(xn_t0, t_last))) * 4ull + s) * 2048ull + e_block + xn_c16 * 16u,
                                            (FULL_TILE || xn_t0 < t_cnt) ? 16 : 0, ef_pol);
                        cp_async_cg_16_hint(&smem.comp.xn[xn_t1][xn_c16_s * 16u],
                                            xn_fp8 + ((uint64_t)(t_block + (FULL_TILE ? xn_t1 : min(xn_t1, t_last))) * 4ull + s) * 2048ull + e_block + xn_c16 * 16u,
                                            (FULL_TILE || xn_t1 < t_cnt) ? 16 : 0, ef_pol);
                        cp_async_commit();
                    }
                } else if (s + 1u < 4u) {
                    const uint64_t wn_base0 = ((uint64_t)(s + 1u) * 2048ull + e_block + w_r0) * 256ull + (uint64_t)w_c16 * 16ull;
                    const uint64_t wn_base1 = ((uint64_t)(s + 1u) * 2048ull + e_block + w_r1) * 256ull + (uint64_t)w_c16 * 16ull;
                    cp_async_cg_16_hint(&smem.comp.w[0][w_r0][w_c16_s * 4u], up_w_data + wn_base0, 16, el_pol);
                    cp_async_cg_16_hint(&smem.comp.w[0][w_r1][w_c16_s * 4u], up_w_data + wn_base1, 16, el_pol);
                    cp_async_commit();
                }
                {
                    uint32_t a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1;
                    uint32_t b0_a, b1_a, b0_b, b1_b, b2_a, b3_a, b2_b, b3_b;
                    hc_ldmatrix_x4(a0_0, a1_0, a2_0, a3_0, (uint32_t)__cvta_generic_to_shared(&smem.comp.lo[a_row0][((k0_16 + ldm_a_c16) ^ a_sw0) * 4u]));
                    hc_ldmatrix_x4(a0_1, a1_1, a2_1, a3_1, (uint32_t)__cvta_generic_to_shared(&smem.comp.lo[a_row1][((k0_16 + ldm_a_c16) ^ a_sw1) * 4u]));
                    hc_ldmatrix_x4(b0_a, b1_a, b0_b, b1_b, (uint32_t)__cvta_generic_to_shared(&smem.comp.w[stage][b_row0][(ldm_b_c16 ^ b_sw0) * 4u]));
                    hc_ldmatrix_x4(b2_a, b3_a, b2_b, b3_b, (uint32_t)__cvta_generic_to_shared(&smem.comp.w[stage][b_row1][(ldm_b_c16 ^ b_sw1) * 4u]));
                    mma_m16n8k32_e4m3_f32(d0[0][0], d1[0][0], d2[0][0], d3[0][0], a0_0, a1_0, a2_0, a3_0, b0_a, b1_a);
                    mma_m16n8k32_e4m3_f32(d0[0][1], d1[0][1], d2[0][1], d3[0][1], a0_0, a1_0, a2_0, a3_0, b0_b, b1_b);
                    mma_m16n8k32_e4m3_f32(d0[1][0], d1[1][0], d2[1][0], d3[1][0], a0_1, a1_1, a2_1, a3_1, b0_a, b1_a);
                    mma_m16n8k32_e4m3_f32(d0[1][1], d1[1][1], d2[1][1], d3[1][1], a0_1, a1_1, a2_1, a3_1, b0_b, b1_b);
                    hc_ldmatrix_x4(b0_a, b1_a, b0_b, b1_b, (uint32_t)__cvta_generic_to_shared(&smem.comp.w[stage][b_row0][((2u + ldm_b_c16) ^ b_sw0) * 4u]));
                    mma_m16n8k32_e4m3_f32(d0[0][2], d1[0][2], d2[0][2], d3[0][2], a0_0, a1_0, a2_0, a3_0, b2_a, b3_a);
                    mma_m16n8k32_e4m3_f32(d0[0][3], d1[0][3], d2[0][3], d3[0][3], a0_0, a1_0, a2_0, a3_0, b2_b, b3_b);
                    hc_ldmatrix_x4(a0_0, a1_0, a2_0, a3_0, (uint32_t)__cvta_generic_to_shared(&smem.comp.lo[a_row0][((k0_16 + 2u + ldm_a_c16) ^ a_sw0) * 4u]));
                    mma_m16n8k32_e4m3_f32(d0[1][2], d1[1][2], d2[1][2], d3[1][2], a0_1, a1_1, a2_1, a3_1, b2_a, b3_a);
                    mma_m16n8k32_e4m3_f32(d0[1][3], d1[1][3], d2[1][3], d3[1][3], a0_1, a1_1, a2_1, a3_1, b2_b, b3_b);
                    hc_ldmatrix_x4(a0_1, a1_1, a2_1, a3_1, (uint32_t)__cvta_generic_to_shared(&smem.comp.lo[a_row1][((k0_16 + 2u + ldm_a_c16) ^ a_sw1) * 4u]));
                    hc_ldmatrix_x4(b2_a, b3_a, b2_b, b3_b, (uint32_t)__cvta_generic_to_shared(&smem.comp.w[stage][b_row1][((2u + ldm_b_c16) ^ b_sw1) * 4u]));
                    mma_m16n8k32_e4m3_f32(d0[0][0], d1[0][0], d2[0][0], d3[0][0], a0_0, a1_0, a2_0, a3_0, b0_a, b1_a);
                    mma_m16n8k32_e4m3_f32(d0[0][1], d1[0][1], d2[0][1], d3[0][1], a0_0, a1_0, a2_0, a3_0, b0_b, b1_b);
                    mma_m16n8k32_e4m3_f32(d0[1][0], d1[1][0], d2[1][0], d3[1][0], a0_1, a1_1, a2_1, a3_1, b0_a, b1_a);
                    mma_m16n8k32_e4m3_f32(d0[1][1], d1[1][1], d2[1][1], d3[1][1], a0_1, a1_1, a2_1, a3_1, b0_b, b1_b);
                    mma_m16n8k32_e4m3_f32(d0[0][2], d1[0][2], d2[0][2], d3[0][2], a0_0, a1_0, a2_0, a3_0, b2_a, b3_a);
                    mma_m16n8k32_e4m3_f32(d0[0][3], d1[0][3], d2[0][3], d3[0][3], a0_0, a1_0, a2_0, a3_0, b2_b, b3_b);
                    mma_m16n8k32_e4m3_f32(d0[1][2], d1[1][2], d2[1][2], d3[1][2], a0_1, a1_1, a2_1, a3_1, b2_a, b3_a);
                    mma_m16n8k32_e4m3_f32(d0[1][3], d1[1][3], d2[1][3], d3[1][3], a0_1, a1_1, a2_1, a3_1, b2_b, b3_b);
                }
                if (step < 2u) { cp_async_wait_all(); __syncthreads(); }
                else if (step == 2u) { hc_cp_async_wait_1(); __syncthreads(); }
                else { if (s + 1u < 4u) hc_cp_async_wait_1(); else cp_async_wait_all(); __syncthreads(); }
            }
            const uint32_t xsw0_0 = (tr0_0 & 7u) << 4, xsw1_0 = (tr1_0 & 7u) << 4;
            const uint32_t xsw0_1 = (tr0_1 & 7u) << 4, xsw1_1 = (tr1_1 & 7u) << 4;
            const float* ws_s = up_w_scales + (uint64_t)s * 2048ull + e_block;
            #pragma unroll
            for (uint32_t n = 0u; n < 4u; ++n) {
                const uint32_t ec = e_warp + n * 8u + tid4 * 2u;
                const float2 ws   = __ldg((const float2*)(ws_s + ec));
                const float2 xf00 = fp8x2_to_f32x2(*(const uint16_t*)&smem.comp.xn[tr0_0][ec ^ xsw0_0]);
                const float2 xf10 = fp8x2_to_f32x2(*(const uint16_t*)&smem.comp.xn[tr1_0][ec ^ xsw1_0]);
                const float2 xf01 = fp8x2_to_f32x2(*(const uint16_t*)&smem.comp.xn[tr0_1][ec ^ xsw0_1]);
                const float2 xf11 = fp8x2_to_f32x2(*(const uint16_t*)&smem.comp.xn[tr1_1][ec ^ xsw1_1]);
                mix0[0][n] = fmaf(hc_fast_sigmoid_tanh(d0[0][n] * (ws.x * ls0_0)), xf00.x, mix0[0][n]);
                mix1[0][n] = fmaf(hc_fast_sigmoid_tanh(d1[0][n] * (ws.y * ls0_0)), xf00.y, mix1[0][n]);
                mix2[0][n] = fmaf(hc_fast_sigmoid_tanh(d2[0][n] * (ws.x * ls1_0)), xf10.x, mix2[0][n]);
                mix3[0][n] = fmaf(hc_fast_sigmoid_tanh(d3[0][n] * (ws.y * ls1_0)), xf10.y, mix3[0][n]);
                mix0[1][n] = fmaf(hc_fast_sigmoid_tanh(d0[1][n] * (ws.x * ls0_1)), xf01.x, mix0[1][n]);
                mix1[1][n] = fmaf(hc_fast_sigmoid_tanh(d1[1][n] * (ws.y * ls0_1)), xf01.y, mix1[1][n]);
                mix2[1][n] = fmaf(hc_fast_sigmoid_tanh(d2[1][n] * (ws.x * ls1_1)), xf11.x, mix2[1][n]);
                mix3[1][n] = fmaf(hc_fast_sigmoid_tanh(d3[1][n] * (ws.y * ls1_1)), xf11.y, mix3[1][n]);
            }
            if (discard_xn_l2 && tid < t_cnt) l2_discard_128b(xn_fp8 + ((uint64_t)(t_block + tid) * 4ull + s) * 2048ull + e_block);
            if (s + 1u < 4u) cp_async_wait_all();
            __syncthreads();
        }

        auto cvt2 = [](float a, float b) -> uint32_t {
            const __nv_bfloat162_raw r = __float22bfloat162_rn(make_float2(a, b));
            return (uint32_t)r.x | ((uint32_t)r.y << 16);
        };
        const float osc0_0 = (FULL_TILE || tr0_0 < t_cnt) ? (0.25f * __ldg(xn_scales + t_block + tr0_0)) : 0.0f;
        const float osc1_0 = (FULL_TILE || tr1_0 < t_cnt) ? (0.25f * __ldg(xn_scales + t_block + tr1_0)) : 0.0f;
        const float osc0_1 = (FULL_TILE || tr0_1 < t_cnt) ? (0.25f * __ldg(xn_scales + t_block + tr0_1)) : 0.0f;
        const float osc1_1 = (FULL_TILE || tr1_1 < t_cnt) ? (0.25f * __ldg(xn_scales + t_block + tr1_1)) : 0.0f;
        #pragma unroll
        for (uint32_t n = 0u; n < 4u; ++n) {
            const uint32_t ec2 = (e_warp >> 1) + n * 4u + tid4;
            if (FULL_TILE || tr0_0 < t_cnt) smem.ep_b2[tr0_0][ec2] = cvt2(mix0[0][n] * osc0_0, mix1[0][n] * osc0_0);
            if (FULL_TILE || tr1_0 < t_cnt) smem.ep_b2[tr1_0][ec2] = cvt2(mix2[0][n] * osc1_0, mix3[0][n] * osc1_0);
            if (FULL_TILE || tr0_1 < t_cnt) smem.ep_b2[tr0_1][ec2] = cvt2(mix0[1][n] * osc0_1, mix1[1][n] * osc0_1);
            if (FULL_TILE || tr1_1 < t_cnt) smem.ep_b2[tr1_1][ec2] = cvt2(mix2[1][n] * osc1_1, mix3[1][n] * osc1_1);
        }
        __syncthreads();

        const uint32_t c16 = (tid & 7u) * 16u, r_base = tid >> 3;
        #pragma unroll
        for (uint32_t step = 0u; step < 2u; ++step) {
            const uint32_t r_loc = step * 32u + r_base;
            if (FULL_TILE || r_loc < t_cnt) {
                const uint4 lo = *(const uint4*)&smem.ep_b2[r_loc][(c16 >> 1) + 0u];
                const uint4 hi = *(const uint4*)&smem.ep_b2[r_loc][(c16 >> 1) + 4u];
                void* dst = dst_bf16 + (uint64_t)(t_block + r_loc) * 2048ull + e_block + c16;
                if constexpr (ST_EF) {
                    hc_st_evict_first_256b_u8(dst, ef_pol, lo, hi);
                } else {
                    asm volatile("st.global.v8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};"
                                 :: "l"(dst), "r"(lo.x), "r"(lo.y), "r"(lo.z), "r"(lo.w),
                                    "r"(hi.x), "r"(hi.y), "r"(hi.z), "r"(hi.w) : "memory");
                }
            }
        }
        if (tile_id + gridDim.x < total_tiles) __syncthreads();
    }
    __syncthreads();
    pdl_launch_dependents();
}

static inline bool hc_up_v4c_env() {
    static const bool val = []() -> bool {
        const char* v = std::getenv("SPARKLES_HC_UP_V4C");
        if (!v || v[0] == '\0') return false; /* opt-in until A-B-B-A proven! */
        return std::strcmp(v, "0") != 0 && std::strcmp(v, "false") != 0 && std::strcmp(v, "off") != 0;
    }();
    return val;
}

/* Sprint 42C Grid-stride HC-Up v4c:
 *   - Identical 40 KiB static SMEM & 2-CTA/SM occupancy as v4b (100% bit-exact, STACK:0 LOCAL:0!).
 *   - Issues s_xn cp.async at step=0 (after w[1]) so s_xn hides behind steps 0+1 and arrives
 *     at end of step=1 -> eliminates 4 __syncthreads() per tile (20 -> 16 barriers/tile)! */
template <bool FULL_TILE, bool ST_EF = false>
static __global__ void __launch_bounds__(256, 2) hc_up_v4c_gs_kernel(
    __nv_bfloat16* __restrict__ dst_bf16,
    const uint8_t* __restrict__ lo_fp8,
    const float* __restrict__ lo_sc,
    const uint8_t* __restrict__ up_w_data,
    const float* __restrict__ up_w_scales,
    const uint8_t* __restrict__ xn_fp8,
    const float* __restrict__ xn_scales,
    uint32_t T,
    uint32_t n_t_tiles,
    bool discard_xn_l2)
{
    const uint32_t total_tiles = n_t_tiles * 16u;
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t gid = lane >> 2, tid4 = lane & 3u;
    const uint32_t t_warp = (warp >> 2) * 32u, e_warp = (warp & 3u) * 32u;

    __shared__ union {
        struct { alignas(16) uint32_t lo[64][64]; alignas(16) uint32_t w[2][128][16]; alignas(16) uint8_t xn[64][128]; } comp;
        alignas(16) uint32_t ep_b2[64][68];
    } smem;

    const uint32_t lo_t_base = tid >> 4, lo_c16 = tid & 15u;
    const uint32_t w_r0 = tid >> 2, w_r1 = w_r0 + 64u, w_c16 = tid & 3u, w_c16_s = w_c16 ^ ((w_r0 >> 1) & 3u);
    const uint32_t xn_t0 = tid >> 3, xn_t1 = xn_t0 + 32u, xn_c16 = tid & 7u, xn_c16_s = xn_c16 ^ (xn_t0 & 7u);
    const uint64_t ef_pol = l2_evict_first_policy();
    const uint64_t el_pol = hc_l2_evict_last_policy();

    const uint32_t ldm_a_t_off = ((lane >> 3) & 1u) * 8u + (lane & 7u), ldm_a_c16 = lane >> 4;
    const uint32_t ldm_b_e_off = ((lane >> 4) * 8u) + (lane & 7u), ldm_b_c16 = (lane >> 3) & 1u;
    const uint32_t a_row0 = t_warp + ldm_a_t_off, a_row1 = a_row0 + 16u;
    const uint32_t a_sw0 = a_row0 & 7u, a_sw1 = a_row1 & 7u;
    const uint32_t b_row0 = e_warp + ldm_b_e_off, b_row1 = b_row0 + 16u;
    const uint32_t b_sw0 = (b_row0 >> 1) & 3u, b_sw1 = (b_row1 >> 1) & 3u;
    const uint32_t tr0_0 = t_warp + gid, tr1_0 = tr0_0 + 8u, tr0_1 = tr0_0 + 16u, tr1_1 = tr0_1 + 8u;

    for (uint32_t tile_id = blockIdx.x; tile_id < total_tiles; tile_id += gridDim.x) {
        const uint32_t t_block = (tile_id >> 4) * 64u;
        const uint32_t e_block = (tile_id & 15u) * 128u;
        const uint32_t t_cnt = FULL_TILE ? 64u : min(64u, T - t_block), t_last = t_cnt - 1u;

        #pragma unroll
        for (uint32_t g = 0u; g < 4u; ++g) {
            const uint32_t tl = lo_t_base + g * 16u;
            const uint32_t tg = t_block + (FULL_TILE ? tl : min(tl, t_last));
            cp_async_ca_16(&smem.comp.lo[tl][(lo_c16 ^ (tl & 7u)) * 4u],
                           lo_fp8 + (uint64_t)tg * 256ull + (uint64_t)lo_c16 * 16ull, (FULL_TILE || tl < t_cnt) ? 16 : 0);
        }
        cp_async_cg_16_hint(&smem.comp.w[0][w_r0][w_c16_s * 4u], up_w_data + (uint64_t)(e_block + w_r0) * 256ull + (uint64_t)w_c16 * 16ull, 16, el_pol);
        cp_async_cg_16_hint(&smem.comp.w[0][w_r1][w_c16_s * 4u], up_w_data + (uint64_t)(e_block + w_r1) * 256ull + (uint64_t)w_c16 * 16ull, 16, el_pol);
        cp_async_commit();

        const float ls0_0 = (FULL_TILE || tr0_0 < t_cnt) ? __ldg(lo_sc + t_block + tr0_0) : 0.0f;
        const float ls1_0 = (FULL_TILE || tr1_0 < t_cnt) ? __ldg(lo_sc + t_block + tr1_0) : 0.0f;
        const float ls0_1 = (FULL_TILE || tr0_1 < t_cnt) ? __ldg(lo_sc + t_block + tr0_1) : 0.0f;
        const float ls1_1 = (FULL_TILE || tr1_1 < t_cnt) ? __ldg(lo_sc + t_block + tr1_1) : 0.0f;

        float mix0[2][4], mix1[2][4], mix2[2][4], mix3[2][4];
        #pragma unroll
        for (int m = 0; m < 2; ++m)
            #pragma unroll
            for (int n = 0; n < 4; ++n) mix0[m][n] = mix1[m][n] = mix2[m][n] = mix3[m][n] = 0.0f;

        cp_async_wait_all();
        __syncthreads();

        #pragma unroll 1
        for (uint32_t s = 0u; s < 4u; ++s) {
            float d0[2][4], d1[2][4], d2[2][4], d3[2][4];
            #pragma unroll
            for (int m = 0; m < 2; ++m)
                #pragma unroll
                for (int n = 0; n < 4; ++n) d0[m][n] = d1[m][n] = d2[m][n] = d3[m][n] = 0.0f;

            const uint64_t w_s_base0 = ((uint64_t)s * 2048ull + e_block + w_r0) * 256ull + (uint64_t)w_c16 * 16ull;
            const uint64_t w_s_base1 = ((uint64_t)s * 2048ull + e_block + w_r1) * 256ull + (uint64_t)w_c16 * 16ull;

            #pragma unroll
            for (uint32_t step = 0u; step < 4u; ++step) {
                const uint32_t stage = step & 1u, next = stage ^ 1u, k0_16 = step * 4u;
                if (step < 3u) {
                    const uint64_t soff = (uint64_t)(step + 1u) * 64ull;
                    cp_async_cg_16_hint(&smem.comp.w[next][w_r0][w_c16_s * 4u], up_w_data + w_s_base0 + soff, 16, el_pol);
                    cp_async_cg_16_hint(&smem.comp.w[next][w_r1][w_c16_s * 4u], up_w_data + w_s_base1 + soff, 16, el_pol);
                    cp_async_commit();
                    if (step == 0u) {
                        cp_async_cg_16_hint(&smem.comp.xn[xn_t0][xn_c16_s * 16u],
                                            xn_fp8 + ((uint64_t)(t_block + (FULL_TILE ? xn_t0 : min(xn_t0, t_last))) * 4ull + s) * 2048ull + e_block + xn_c16 * 16u,
                                            (FULL_TILE || xn_t0 < t_cnt) ? 16 : 0, ef_pol);
                        cp_async_cg_16_hint(&smem.comp.xn[xn_t1][xn_c16_s * 16u],
                                            xn_fp8 + ((uint64_t)(t_block + (FULL_TILE ? xn_t1 : min(xn_t1, t_last))) * 4ull + s) * 2048ull + e_block + xn_c16 * 16u,
                                            (FULL_TILE || xn_t1 < t_cnt) ? 16 : 0, ef_pol);
                        cp_async_commit();
                    }
                } else if (s + 1u < 4u) {
                    const uint64_t wn_base0 = ((uint64_t)(s + 1u) * 2048ull + e_block + w_r0) * 256ull + (uint64_t)w_c16 * 16ull;
                    const uint64_t wn_base1 = ((uint64_t)(s + 1u) * 2048ull + e_block + w_r1) * 256ull + (uint64_t)w_c16 * 16ull;
                    cp_async_cg_16_hint(&smem.comp.w[0][w_r0][w_c16_s * 4u], up_w_data + wn_base0, 16, el_pol);
                    cp_async_cg_16_hint(&smem.comp.w[0][w_r1][w_c16_s * 4u], up_w_data + wn_base1, 16, el_pol);
                    cp_async_commit();
                }
                {
                    uint32_t a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1;
                    uint32_t b0_a, b1_a, b0_b, b1_b, b2_a, b3_a, b2_b, b3_b;
                    hc_ldmatrix_x4(a0_0, a1_0, a2_0, a3_0, (uint32_t)__cvta_generic_to_shared(&smem.comp.lo[a_row0][((k0_16 + ldm_a_c16) ^ a_sw0) * 4u]));
                    hc_ldmatrix_x4(a0_1, a1_1, a2_1, a3_1, (uint32_t)__cvta_generic_to_shared(&smem.comp.lo[a_row1][((k0_16 + ldm_a_c16) ^ a_sw1) * 4u]));
                    hc_ldmatrix_x4(b0_a, b1_a, b0_b, b1_b, (uint32_t)__cvta_generic_to_shared(&smem.comp.w[stage][b_row0][(ldm_b_c16 ^ b_sw0) * 4u]));
                    hc_ldmatrix_x4(b2_a, b3_a, b2_b, b3_b, (uint32_t)__cvta_generic_to_shared(&smem.comp.w[stage][b_row1][(ldm_b_c16 ^ b_sw1) * 4u]));
                    mma_m16n8k32_e4m3_f32(d0[0][0], d1[0][0], d2[0][0], d3[0][0], a0_0, a1_0, a2_0, a3_0, b0_a, b1_a);
                    mma_m16n8k32_e4m3_f32(d0[0][1], d1[0][1], d2[0][1], d3[0][1], a0_0, a1_0, a2_0, a3_0, b0_b, b1_b);
                    mma_m16n8k32_e4m3_f32(d0[1][0], d1[1][0], d2[1][0], d3[1][0], a0_1, a1_1, a2_1, a3_1, b0_a, b1_a);
                    mma_m16n8k32_e4m3_f32(d0[1][1], d1[1][1], d2[1][1], d3[1][1], a0_1, a1_1, a2_1, a3_1, b0_b, b1_b);
                    hc_ldmatrix_x4(b0_a, b1_a, b0_b, b1_b, (uint32_t)__cvta_generic_to_shared(&smem.comp.w[stage][b_row0][((2u + ldm_b_c16) ^ b_sw0) * 4u]));
                    mma_m16n8k32_e4m3_f32(d0[0][2], d1[0][2], d2[0][2], d3[0][2], a0_0, a1_0, a2_0, a3_0, b2_a, b3_a);
                    mma_m16n8k32_e4m3_f32(d0[0][3], d1[0][3], d2[0][3], d3[0][3], a0_0, a1_0, a2_0, a3_0, b2_b, b3_b);
                    hc_ldmatrix_x4(a0_0, a1_0, a2_0, a3_0, (uint32_t)__cvta_generic_to_shared(&smem.comp.lo[a_row0][((k0_16 + 2u + ldm_a_c16) ^ a_sw0) * 4u]));
                    mma_m16n8k32_e4m3_f32(d0[1][2], d1[1][2], d2[1][2], d3[1][2], a0_1, a1_1, a2_1, a3_1, b2_a, b3_a);
                    mma_m16n8k32_e4m3_f32(d0[1][3], d1[1][3], d2[1][3], d3[1][3], a0_1, a1_1, a2_1, a3_1, b2_b, b3_b);
                    hc_ldmatrix_x4(a0_1, a1_1, a2_1, a3_1, (uint32_t)__cvta_generic_to_shared(&smem.comp.lo[a_row1][((k0_16 + 2u + ldm_a_c16) ^ a_sw1) * 4u]));
                    hc_ldmatrix_x4(b2_a, b3_a, b2_b, b3_b, (uint32_t)__cvta_generic_to_shared(&smem.comp.w[stage][b_row1][((2u + ldm_b_c16) ^ b_sw1) * 4u]));
                    mma_m16n8k32_e4m3_f32(d0[0][0], d1[0][0], d2[0][0], d3[0][0], a0_0, a1_0, a2_0, a3_0, b0_a, b1_a);
                    mma_m16n8k32_e4m3_f32(d0[0][1], d1[0][1], d2[0][1], d3[0][1], a0_0, a1_0, a2_0, a3_0, b0_b, b1_b);
                    mma_m16n8k32_e4m3_f32(d0[1][0], d1[1][0], d2[1][0], d3[1][0], a0_1, a1_1, a2_1, a3_1, b0_a, b1_a);
                    mma_m16n8k32_e4m3_f32(d0[1][1], d1[1][1], d2[1][1], d3[1][1], a0_1, a1_1, a2_1, a3_1, b0_b, b1_b);
                    mma_m16n8k32_e4m3_f32(d0[0][2], d1[0][2], d2[0][2], d3[0][2], a0_0, a1_0, a2_0, a3_0, b2_a, b3_a);
                    mma_m16n8k32_e4m3_f32(d0[0][3], d1[0][3], d2[0][3], d3[0][3], a0_0, a1_0, a2_0, a3_0, b2_b, b3_b);
                    mma_m16n8k32_e4m3_f32(d0[1][2], d1[1][2], d2[1][2], d3[1][2], a0_1, a1_1, a2_1, a3_1, b2_a, b3_a);
                    mma_m16n8k32_e4m3_f32(d0[1][3], d1[1][3], d2[1][3], d3[1][3], a0_1, a1_1, a2_1, a3_1, b2_b, b3_b);
                }
                if (step == 0u) { hc_cp_async_wait_1(); __syncthreads(); }
                else if (step < 3u) { cp_async_wait_all(); __syncthreads(); }
                /* step == 3: s_xn already completed & synced at end of step == 1! Zero barrier needed here! */
            }
            const uint32_t xsw0_0 = (tr0_0 & 7u) << 4, xsw1_0 = (tr1_0 & 7u) << 4;
            const uint32_t xsw0_1 = (tr0_1 & 7u) << 4, xsw1_1 = (tr1_1 & 7u) << 4;
            const float* ws_s = up_w_scales + (uint64_t)s * 2048ull + e_block;
            #pragma unroll
            for (uint32_t n = 0u; n < 4u; ++n) {
                const uint32_t ec = e_warp + n * 8u + tid4 * 2u;
                const float2 ws   = __ldg((const float2*)(ws_s + ec));
                const float2 xf00 = fp8x2_to_f32x2(*(const uint16_t*)&smem.comp.xn[tr0_0][ec ^ xsw0_0]);
                const float2 xf10 = fp8x2_to_f32x2(*(const uint16_t*)&smem.comp.xn[tr1_0][ec ^ xsw1_0]);
                const float2 xf01 = fp8x2_to_f32x2(*(const uint16_t*)&smem.comp.xn[tr0_1][ec ^ xsw0_1]);
                const float2 xf11 = fp8x2_to_f32x2(*(const uint16_t*)&smem.comp.xn[tr1_1][ec ^ xsw1_1]);
                mix0[0][n] = fmaf(hc_fast_sigmoid_tanh(d0[0][n] * (ws.x * ls0_0)), xf00.x, mix0[0][n]);
                mix1[0][n] = fmaf(hc_fast_sigmoid_tanh(d1[0][n] * (ws.y * ls0_0)), xf00.y, mix1[0][n]);
                mix2[0][n] = fmaf(hc_fast_sigmoid_tanh(d2[0][n] * (ws.x * ls1_0)), xf10.x, mix2[0][n]);
                mix3[0][n] = fmaf(hc_fast_sigmoid_tanh(d3[0][n] * (ws.y * ls1_0)), xf10.y, mix3[0][n]);
                mix0[1][n] = fmaf(hc_fast_sigmoid_tanh(d0[1][n] * (ws.x * ls0_1)), xf01.x, mix0[1][n]);
                mix1[1][n] = fmaf(hc_fast_sigmoid_tanh(d1[1][n] * (ws.y * ls0_1)), xf01.y, mix1[1][n]);
                mix2[1][n] = fmaf(hc_fast_sigmoid_tanh(d2[1][n] * (ws.x * ls1_1)), xf11.x, mix2[1][n]);
                mix3[1][n] = fmaf(hc_fast_sigmoid_tanh(d3[1][n] * (ws.y * ls1_1)), xf11.y, mix3[1][n]);
            }
            if (discard_xn_l2 && tid < t_cnt) l2_discard_128b(xn_fp8 + ((uint64_t)(t_block + tid) * 4ull + s) * 2048ull + e_block);
            if (s + 1u < 4u) cp_async_wait_all();
            __syncthreads();
        }

        auto cvt2 = [](float a, float b) -> uint32_t {
            const __nv_bfloat162_raw r = __float22bfloat162_rn(make_float2(a, b));
            return (uint32_t)r.x | ((uint32_t)r.y << 16);
        };
        const float osc0_0 = (FULL_TILE || tr0_0 < t_cnt) ? (0.25f * __ldg(xn_scales + t_block + tr0_0)) : 0.0f;
        const float osc1_0 = (FULL_TILE || tr1_0 < t_cnt) ? (0.25f * __ldg(xn_scales + t_block + tr1_0)) : 0.0f;
        const float osc0_1 = (FULL_TILE || tr0_1 < t_cnt) ? (0.25f * __ldg(xn_scales + t_block + tr0_1)) : 0.0f;
        const float osc1_1 = (FULL_TILE || tr1_1 < t_cnt) ? (0.25f * __ldg(xn_scales + t_block + tr1_1)) : 0.0f;
        #pragma unroll
        for (uint32_t n = 0u; n < 4u; ++n) {
            const uint32_t ec2 = (e_warp >> 1) + n * 4u + tid4;
            if (FULL_TILE || tr0_0 < t_cnt) smem.ep_b2[tr0_0][ec2] = cvt2(mix0[0][n] * osc0_0, mix1[0][n] * osc0_0);
            if (FULL_TILE || tr1_0 < t_cnt) smem.ep_b2[tr1_0][ec2] = cvt2(mix2[0][n] * osc1_0, mix3[0][n] * osc1_0);
            if (FULL_TILE || tr0_1 < t_cnt) smem.ep_b2[tr0_1][ec2] = cvt2(mix0[1][n] * osc0_1, mix1[1][n] * osc0_1);
            if (FULL_TILE || tr1_1 < t_cnt) smem.ep_b2[tr1_1][ec2] = cvt2(mix2[1][n] * osc1_1, mix3[1][n] * osc1_1);
        }
        __syncthreads();

        const uint32_t c16 = (tid & 7u) * 16u, r_base = tid >> 3;
        #pragma unroll
        for (uint32_t step = 0u; step < 2u; ++step) {
            const uint32_t r_loc = step * 32u + r_base;
            if (FULL_TILE || r_loc < t_cnt) {
                const uint4 lo = *(const uint4*)&smem.ep_b2[r_loc][(c16 >> 1) + 0u];
                const uint4 hi = *(const uint4*)&smem.ep_b2[r_loc][(c16 >> 1) + 4u];
                void* dst = dst_bf16 + (uint64_t)(t_block + r_loc) * 2048ull + e_block + c16;
                if constexpr (ST_EF) {
                    hc_st_evict_first_256b_u8(dst, ef_pol, lo, hi);
                } else {
                    asm volatile("st.global.v8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};"
                                 :: "l"(dst), "r"(lo.x), "r"(lo.y), "r"(lo.z), "r"(lo.w),
                                    "r"(hi.x), "r"(hi.y), "r"(hi.z), "r"(hi.w) : "memory");
                }
            }
        }
        if (tile_id + gridDim.x < total_tiles) __syncthreads();
    }
    __syncthreads();
    pdl_launch_dependents();
}

/* Grid-stride PDL Post-Mix Quant + Shared-Expert Gate (supports Tp zero-padding & optional dst_fp8). */
template <bool WANT_SH, bool EVICT_SRC, bool EF_FP8 = true>
static __global__ void __launch_bounds__(128, 4) hc_post_pdl_gs_kernel(
    const __nv_bfloat16* __restrict__ src_bf16,
    uint8_t* __restrict__ dst_fp8,
    float* __restrict__ dst_fp8_sc,
    const __nv_bfloat16* __restrict__ sh_gate_w,
    float* __restrict__ dst_sh_gate_logit,
    uint32_t T,
    uint32_t Tp,
    bool discard_src_l2,
    uint32_t zero_opaque,
    const uint8_t* __restrict__ discard_xn_ptr = nullptr)
{
    const uint32_t tid = threadIdx.x;
    const uint64_t ef_pol = l2_evict_first_policy();
    uint4 gw0{}, gw1{};
    if constexpr (WANT_SH) {
        gw0 = __ldg((const uint4*)(sh_gate_w + tid * 16u));
        gw1 = __ldg((const uint4*)(sh_gate_w + tid * 16u + 8u));
    }
    pdl_wait_fenced(zero_opaque);
    __shared__ float s_mx[2][4], s_sh[2][4];
    uint32_t buf = 0u;

    for (uint32_t t = blockIdx.x; t < Tp; t += gridDim.x) {
        if (t >= T) {
            if (dst_fp8 != nullptr) {
                ((uint4*)(dst_fp8 + (uint64_t)t * 2048ull))[tid] = make_uint4(0u, 0u, 0u, 0u);
                if (tid == 0u) dst_fp8_sc[t] = 1.0f;
            }
            continue;
        }
        uint4 u0, u1;
        if constexpr (EVICT_SRC) {
            ld_evict_first_256b_u8(src_bf16 + (uint64_t)t * 2048ull + (uint64_t)tid * 16ull, ef_pol, u0, u1);
        } else {
            asm volatile("ld.global.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                         : "=r"(u0.x), "=r"(u0.y), "=r"(u0.z), "=r"(u0.w),
                           "=r"(u1.x), "=r"(u1.y), "=r"(u1.z), "=r"(u1.w)
                         : "l"(src_bf16 + (uint64_t)t * 2048ull + (uint64_t)tid * 16ull) : "memory");
        }
        const float4 m0 = make_float4(bf16x2_lo_f32(u0.x), bf16x2_hi_f32(u0.x), bf16x2_lo_f32(u0.y), bf16x2_hi_f32(u0.y));
        const float4 m1 = make_float4(bf16x2_lo_f32(u0.z), bf16x2_hi_f32(u0.z), bf16x2_lo_f32(u0.w), bf16x2_hi_f32(u0.w));
        const float4 m2 = make_float4(bf16x2_lo_f32(u1.x), bf16x2_hi_f32(u1.x), bf16x2_lo_f32(u1.y), bf16x2_hi_f32(u1.y));
        const float4 m3 = make_float4(bf16x2_lo_f32(u1.z), bf16x2_hi_f32(u1.z), bf16x2_lo_f32(u1.w), bf16x2_hi_f32(u1.w));

        if (dst_fp8 != nullptr) {
            float mx = fmaxf(fmaxf(fabsf(m0.x), fabsf(m0.y)), fmaxf(fabsf(m0.z), fabsf(m0.w)));
            mx = fmaxf(mx, fmaxf(fmaxf(fabsf(m1.x), fabsf(m1.y)), fmaxf(fabsf(m1.z), fabsf(m1.w))));
            mx = fmaxf(mx, fmaxf(fmaxf(fabsf(m2.x), fabsf(m2.y)), fmaxf(fabsf(m2.z), fabsf(m2.w))));
            mx = fmaxf(mx, fmaxf(fmaxf(fabsf(m3.x), fabsf(m3.y)), fmaxf(fabsf(m3.z), fabsf(m3.w))));
            mx = warp_max(mx);
            if ((tid & 31u) == 0u) s_mx[buf][tid >> 5] = mx;
        }
        if constexpr (WANT_SH) {
            const float d = warp_sum(bf16_oct_dot(gw0, m0, m1) + bf16_oct_dot(gw1, m2, m3));
            if ((tid & 31u) == 0u) s_sh[buf][tid >> 5] = d;
        }
        __syncthreads();
        if (discard_src_l2 && tid < 32u) {
            l2_discard_128b((const uint8_t*)src_bf16 + (uint64_t)t * 4096ull + (uint64_t)tid * 128ull);
        }
        if (discard_xn_ptr != nullptr && tid < 64u) {
            l2_discard_128b(discard_xn_ptr + (uint64_t)t * 8192ull + (uint64_t)tid * 128ull);
        }
        if constexpr (WANT_SH) {
            if (tid == 0u) dst_sh_gate_logit[t] = s_sh[buf][0] + s_sh[buf][1] + s_sh[buf][2] + s_sh[buf][3];
        }
        if (dst_fp8 != nullptr) {
            const float bmx = fmaxf(fmaxf(s_mx[buf][0], s_mx[buf][1]), fmaxf(s_mx[buf][2], s_mx[buf][3]));
            const float sc = bmx * (1.0f / 448.0f), safe_sc = (sc > 1e-30f) ? sc : 1.0f;
            if (tid == 0u) dst_fp8_sc[t] = safe_sc;
            const float inv_s = fast_rcp_f32(safe_sc);
            const uint4 q4 = make_uint4(
                dev_float4_to_e4m3x4_rn(make_float4(m0.x * inv_s, m0.y * inv_s, m0.z * inv_s, m0.w * inv_s)),
                dev_float4_to_e4m3x4_rn(make_float4(m1.x * inv_s, m1.y * inv_s, m1.z * inv_s, m1.w * inv_s)),
                dev_float4_to_e4m3x4_rn(make_float4(m2.x * inv_s, m2.y * inv_s, m2.z * inv_s, m2.w * inv_s)),
                dev_float4_to_e4m3x4_rn(make_float4(m3.x * inv_s, m3.y * inv_s, m3.z * inv_s, m3.w * inv_s)));
            if constexpr (EF_FP8) {
                hc_st_evict_first_u4(((uint4*)(dst_fp8 + (uint64_t)t * 2048ull)) + tid, ef_pol, q4);
            } else {
                ((uint4*)(dst_fp8 + (uint64_t)t * 2048ull))[tid] = q4;
            }
        }
        buf ^= 1u;
    }
}

/* S37A Single-Kernel Fused HC-Up + Sigmoid + 4-Stream Mix + Post-Quant + ShGate (BM=32, E=2048, 2 CTAs/SM).
 * Eliminates hc_post_pdl_gs_kernel launch + 16x lo_fp8 reloads + amax/sh_gate global read pass! */
template <bool WANT_FP8, bool WANT_SH, bool EVICT_BF16_ON_POST>
static __global__ void __launch_bounds__(256, 2) hc_up_post_fused_gs_kernel(
    __nv_bfloat16* __restrict__ up_bf16,
    uint8_t* __restrict__ dst_fp8,
    float* __restrict__ dst_fp8_sc,
    const __nv_bfloat16* __restrict__ sh_gate_w,
    float* __restrict__ dst_sh_gate_logit,
    const uint8_t* __restrict__ lo_fp8,
    const float* __restrict__ lo_sc,
    const uint8_t* __restrict__ up_w_data,
    const float* __restrict__ up_w_scales,
    const uint8_t* __restrict__ xn_fp8,
    const float* __restrict__ xn_scales,
    uint32_t T,
    uint32_t Tp,
    uint32_t n_t_tiles,
    bool discard_xn_l2,
    bool discard_tmp_bf16)
{
    const uint32_t tid = threadIdx.x, warp = tid >> 5, lane = tid & 31u;
    const uint32_t gid = lane >> 2, tid4 = lane & 3u;
    const uint32_t wm = warp >> 2;        /* 0..1 -> 16 tokens/warp */
    const uint32_t wn = warp & 3u;        /* 0..3 -> 32 cols/warp   */
    const uint32_t t_warp = wm * 16u;
    const uint32_t e_warp = wn * 32u;

    __shared__ alignas(16) uint32_t s_lo[32][64];     /*  8,192 B (loaded ONCE per 32-tok tile!) */
    __shared__ alignas(16) uint32_t s_w[2][128][16];  /* 16,384 B (2-stage weights) */
    __shared__ alignas(16) uint8_t  s_xn[32][128];    /*  4,096 B */
    __shared__ alignas(16) uint32_t s_ep[32][68];     /*  8,704 B */
    __shared__ float s_mx[32][4];                     /*    512 B */
    __shared__ float s_sh[32][4];                     /*    512 B */
    __shared__ float s_inv_sc[32];                    /*    128 B */

    const uint32_t lo_t_base = tid >> 4, lo_c16 = tid & 15u;
    const uint32_t w_r0 = tid >> 2, w_r1 = w_r0 + 64u, w_c16 = tid & 3u, w_c16_s = w_c16 ^ ((w_r0 >> 1) & 3u);
    const uint32_t xn_t0 = tid >> 3, xn_c16 = tid & 7u, xn_c16_s = xn_c16 ^ (xn_t0 & 7u);
    const uint64_t ef_pol = l2_evict_first_policy();
    const uint64_t el_pol = hc_l2_evict_last_policy();

    const uint32_t ldm_a_t_off = ((lane >> 3) & 1u) * 8u + (lane & 7u), ldm_a_c16 = lane >> 4;
    const uint32_t ldm_b_e_off = ((lane >> 4) * 8u) + (lane & 7u),      ldm_b_c16 = (lane >> 3) & 1u;
    const uint32_t a_row0 = t_warp + ldm_a_t_off;
    const uint32_t a_sw0  = a_row0 & 7u;
    const uint32_t b_row0 = e_warp + ldm_b_e_off, b_row1 = b_row0 + 16u;
    const uint32_t b_sw0  = (b_row0 >> 1) & 3u, b_sw1 = (b_row1 >> 1) & 3u;
    const uint32_t tr0    = t_warp + gid, tr1 = tr0 + 8u;

    auto cvt2 = [](float a, float b) -> uint32_t {
        const __nv_bfloat162_raw r = __float22bfloat162_rn(make_float2(a, b));
        return (uint32_t)r.x | ((uint32_t)r.y << 16);
    };

    const uint32_t n_tp_tiles = (Tp + 31u) >> 5;
    for (uint32_t tile = blockIdx.x; tile < n_tp_tiles; tile += gridDim.x) {
        const uint32_t t_block = tile * 32u;
        if (t_block >= T) {
            if constexpr (WANT_FP8) {
                for (uint32_t r = 0u; r < 32u; ++r) {
                    const uint32_t tg = t_block + r;
                    if (tg < Tp) {
                        if (tid < 128u) ((uint4*)(dst_fp8 + (uint64_t)tg * 2048ull))[tid] = make_uint4(0u, 0u, 0u, 0u);
                        if (tid == 0u) dst_fp8_sc[tg] = 1.0f;
                    }
                }
            }
            if (tile + gridDim.x < n_tp_tiles) __syncthreads();
            continue;
        }
        const uint32_t t_cnt  = min(32u, T - t_block);
        const uint32_t t_last = t_cnt - 1u;

        /* Load lo_fp8[32][256] ONCE for all 16 e_blocks! */
        #pragma unroll
        for (uint32_t g = 0u; g < 2u; ++g) {
            const uint32_t tl = lo_t_base + g * 16u;
            const uint32_t tg = t_block + min(tl, t_last);
            cp_async_ca_16(&s_lo[tl][(lo_c16 ^ (tl & 7u)) * 4u],
                           lo_fp8 + (uint64_t)tg * 256ull + (uint64_t)lo_c16 * 16ull, (tl < t_cnt) ? 16 : 0);
        }
        cp_async_commit();

        const float ls0  = (tr0 < t_cnt) ? __ldg(lo_sc + t_block + tr0) : 0.0f;
        const float ls1  = (tr1 < t_cnt) ? __ldg(lo_sc + t_block + tr1) : 0.0f;
        const float osc0 = (tr0 < t_cnt) ? (0.25f * __ldg(xn_scales + t_block + tr0)) : 0.0f;
        const float osc1 = (tr1 < t_cnt) ? (0.25f * __ldg(xn_scales + t_block + tr1)) : 0.0f;

        float rmx0 = 0.0f, rmx1 = 0.0f;
        float rsh0 = 0.0f, rsh1 = 0.0f;

        for (uint32_t eb = 0u; eb < 16u; ++eb) {
            const uint32_t e_block = eb * 128u;
            cp_async_cg_16_hint(&s_w[0][w_r0][w_c16_s * 4u], up_w_data + (uint64_t)(e_block + w_r0) * 256ull + (uint64_t)w_c16 * 16ull, 16, el_pol);
            cp_async_cg_16_hint(&s_w[0][w_r1][w_c16_s * 4u], up_w_data + (uint64_t)(e_block + w_r1) * 256ull + (uint64_t)w_c16 * 16ull, 16, el_pol);
            cp_async_commit();

            float mix0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float mix1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float mix2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float mix3[4] = {0.0f, 0.0f, 0.0f, 0.0f};

            cp_async_wait_all();
            __syncthreads();

            #pragma unroll 1
            for (uint32_t s = 0u; s < 4u; ++s) {
                float d0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float d1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float d2[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float d3[4] = {0.0f, 0.0f, 0.0f, 0.0f};

                const uint64_t w_s_base0 = ((uint64_t)s * 2048ull + e_block + w_r0) * 256ull + (uint64_t)w_c16 * 16ull;
                const uint64_t w_s_base1 = ((uint64_t)s * 2048ull + e_block + w_r1) * 256ull + (uint64_t)w_c16 * 16ull;

                #pragma unroll
                for (uint32_t step = 0u; step < 4u; ++step) {
                    const uint32_t stage = step & 1u, next = stage ^ 1u, k0_16 = step * 4u;
                    if (step < 3u) {
                        const uint64_t soff = (uint64_t)(step + 1u) * 64ull;
                        cp_async_cg_16_hint(&s_w[next][w_r0][w_c16_s * 4u], up_w_data + w_s_base0 + soff, 16, el_pol);
                        cp_async_cg_16_hint(&s_w[next][w_r1][w_c16_s * 4u], up_w_data + w_s_base1 + soff, 16, el_pol);
                        cp_async_commit();
                        if (step == 2u) {
                            cp_async_cg_16_hint(&s_xn[xn_t0][xn_c16_s * 16u],
                                                xn_fp8 + ((uint64_t)(t_block + min(xn_t0, t_last)) * 4ull + s) * 2048ull + e_block + xn_c16 * 16u,
                                                (xn_t0 < t_cnt) ? 16 : 0, ef_pol);
                            cp_async_commit();
                        }
                    } else if (s + 1u < 4u) {
                        const uint64_t wn_base0 = ((uint64_t)(s + 1u) * 2048ull + e_block + w_r0) * 256ull + (uint64_t)w_c16 * 16ull;
                        const uint64_t wn_base1 = ((uint64_t)(s + 1u) * 2048ull + e_block + w_r1) * 256ull + (uint64_t)w_c16 * 16ull;
                        cp_async_cg_16_hint(&s_w[0][w_r0][w_c16_s * 4u], up_w_data + wn_base0, 16, el_pol);
                        cp_async_cg_16_hint(&s_w[0][w_r1][w_c16_s * 4u], up_w_data + wn_base1, 16, el_pol);
                        cp_async_commit();
                    }
                    {
                        uint32_t a0_0, a1_0, a2_0, a3_0;
                        uint32_t b0_a, b1_a, b0_b, b1_b, b2_a, b3_a, b2_b, b3_b;
                        hc_ldmatrix_x4(a0_0, a1_0, a2_0, a3_0, (uint32_t)__cvta_generic_to_shared(&s_lo[a_row0][((k0_16 + ldm_a_c16) ^ a_sw0) * 4u]));
                        hc_ldmatrix_x4(b0_a, b1_a, b0_b, b1_b, (uint32_t)__cvta_generic_to_shared(&s_w[stage][b_row0][(ldm_b_c16 ^ b_sw0) * 4u]));
                        hc_ldmatrix_x4(b2_a, b3_a, b2_b, b3_b, (uint32_t)__cvta_generic_to_shared(&s_w[stage][b_row1][(ldm_b_c16 ^ b_sw1) * 4u]));
                        mma_m16n8k32_e4m3_f32(d0[0], d1[0], d2[0], d3[0], a0_0, a1_0, a2_0, a3_0, b0_a, b1_a);
                        mma_m16n8k32_e4m3_f32(d0[1], d1[1], d2[1], d3[1], a0_0, a1_0, a2_0, a3_0, b0_b, b1_b);
                        hc_ldmatrix_x4(b0_a, b1_a, b0_b, b1_b, (uint32_t)__cvta_generic_to_shared(&s_w[stage][b_row0][((2u + ldm_b_c16) ^ b_sw0) * 4u]));
                        mma_m16n8k32_e4m3_f32(d0[2], d1[2], d2[2], d3[2], a0_0, a1_0, a2_0, a3_0, b2_a, b3_a);
                        mma_m16n8k32_e4m3_f32(d0[3], d1[3], d2[3], d3[3], a0_0, a1_0, a2_0, a3_0, b2_b, b3_b);
                        hc_ldmatrix_x4(a0_0, a1_0, a2_0, a3_0, (uint32_t)__cvta_generic_to_shared(&s_lo[a_row0][((k0_16 + 2u + ldm_a_c16) ^ a_sw0) * 4u]));
                        hc_ldmatrix_x4(b2_a, b3_a, b2_b, b3_b, (uint32_t)__cvta_generic_to_shared(&s_w[stage][b_row1][((2u + ldm_b_c16) ^ b_sw1) * 4u]));
                        mma_m16n8k32_e4m3_f32(d0[0], d1[0], d2[0], d3[0], a0_0, a1_0, a2_0, a3_0, b0_a, b1_a);
                        mma_m16n8k32_e4m3_f32(d0[1], d1[1], d2[1], d3[1], a0_0, a1_0, a2_0, a3_0, b0_b, b1_b);
                        mma_m16n8k32_e4m3_f32(d0[2], d1[2], d2[2], d3[2], a0_0, a1_0, a2_0, a3_0, b2_a, b3_a);
                        mma_m16n8k32_e4m3_f32(d0[3], d1[3], d2[3], d3[3], a0_0, a1_0, a2_0, a3_0, b2_b, b3_b);
                    }
                    if (step < 2u) { cp_async_wait_all(); __syncthreads(); }
                    else if (step == 2u) { hc_cp_async_wait_1(); __syncthreads(); }
                    else { if (s + 1u < 4u) hc_cp_async_wait_1(); else cp_async_wait_all(); __syncthreads(); }
                }

                const uint32_t xsw0 = (tr0 & 7u) << 4, xsw1 = (tr1 & 7u) << 4;
                const float* ws_s = up_w_scales + (uint64_t)s * 2048ull + e_block;
                #pragma unroll
                for (uint32_t n = 0u; n < 4u; ++n) {
                    const uint32_t ec = e_warp + n * 8u + tid4 * 2u;
                    const float2 ws   = __ldg((const float2*)(ws_s + ec));
                    const float2 xf0  = fp8x2_to_f32x2(*(const uint16_t*)&s_xn[tr0][ec ^ xsw0]);
                    const float2 xf1  = fp8x2_to_f32x2(*(const uint16_t*)&s_xn[tr1][ec ^ xsw1]);
                    mix0[n] = fmaf(hc_fast_sigmoid_tanh(d0[n] * (ws.x * ls0)), xf0.x, mix0[n]);
                    mix1[n] = fmaf(hc_fast_sigmoid_tanh(d1[n] * (ws.y * ls0)), xf0.y, mix1[n]);
                    mix2[n] = fmaf(hc_fast_sigmoid_tanh(d2[n] * (ws.x * ls1)), xf1.x, mix2[n]);
                    mix3[n] = fmaf(hc_fast_sigmoid_tanh(d3[n] * (ws.y * ls1)), xf1.y, mix3[n]);
                }
                if (discard_xn_l2 && tid < t_cnt) l2_discard_128b(xn_fp8 + ((uint64_t)(t_block + tid) * 4ull + s) * 2048ull + e_block);
                if (s + 1u < 4u) cp_async_wait_all();
                __syncthreads();
            }

            #pragma unroll
            for (uint32_t n = 0u; n < 4u; ++n) {
                const uint32_t ec  = e_warp + n * 8u + tid4 * 2u;
                const uint32_t ec2 = ec >> 1;
                const uint32_t p0  = cvt2(mix0[n] * osc0, mix1[n] * osc0);
                const uint32_t p1  = cvt2(mix2[n] * osc1, mix3[n] * osc1);
                if (tr0 < t_cnt) s_ep[tr0][ec2] = p0;
                if (tr1 < t_cnt) s_ep[tr1][ec2] = p1;
                if constexpr (WANT_FP8 || WANT_SH) {
                    const float a0 = bf16x2_lo_f32(p0), b0 = bf16x2_hi_f32(p0);
                    const float a1 = bf16x2_lo_f32(p1), b1 = bf16x2_hi_f32(p1);
                    if constexpr (WANT_FP8) {
                        rmx0 = fmaxf(rmx0, fmaxf(fabsf(a0), fabsf(b0)));
                        rmx1 = fmaxf(rmx1, fmaxf(fabsf(a1), fabsf(b1)));
                    }
                    if constexpr (WANT_SH) {
                        const uint32_t gw = __ldg((const uint32_t*)(sh_gate_w + e_block + ec));
                        const float g0 = bf16x2_lo_f32(gw), g1 = bf16x2_hi_f32(gw);
                        rsh0 = fmaf(g0, a0, fmaf(g1, b0, rsh0));
                        rsh1 = fmaf(g0, a1, fmaf(g1, b1, rsh1));
                    }
                }
            }
            __syncthreads();

            /* Write 32 x 128 BF16 slice (16B/thread x 2 = 32B STG.256) */
            const uint32_t c16 = (tid & 7u) * 16u;
            const uint32_t r_loc = tid >> 3;
            if (r_loc < t_cnt) {
                const uint4 lo = *(const uint4*)&s_ep[r_loc][(c16 >> 1) + 0u];
                const uint4 hi = *(const uint4*)&s_ep[r_loc][(c16 >> 1) + 4u];
                void* dst = up_bf16 + (uint64_t)(t_block + r_loc) * 2048ull + e_block + c16;
                if constexpr (!WANT_FP8) {
                    hc_st_evict_first_256b_u8(dst, ef_pol, lo, hi);
                } else {
                    asm volatile("st.global.v8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};"
                                 :: "l"(dst), "r"(lo.x), "r"(lo.y), "r"(lo.z), "r"(lo.w),
                                    "r"(hi.x), "r"(hi.y), "r"(hi.z), "r"(hi.w) : "memory");
                }
            }
            __syncthreads();
        }

        if constexpr (WANT_FP8 || WANT_SH) {
            if constexpr (WANT_FP8) {
                rmx0 = fmaxf(rmx0, __shfl_xor_sync(0xffffffffu, rmx0, 1));
                rmx0 = fmaxf(rmx0, __shfl_xor_sync(0xffffffffu, rmx0, 2));
                rmx1 = fmaxf(rmx1, __shfl_xor_sync(0xffffffffu, rmx1, 1));
                rmx1 = fmaxf(rmx1, __shfl_xor_sync(0xffffffffu, rmx1, 2));
                if (tid4 == 0u) {
                    s_mx[tr0][wn] = rmx0;
                    s_mx[tr1][wn] = rmx1;
                }
            }
            if constexpr (WANT_SH) {
                rsh0 += __shfl_xor_sync(0xffffffffu, rsh0, 1);
                rsh0 += __shfl_xor_sync(0xffffffffu, rsh0, 2);
                rsh1 += __shfl_xor_sync(0xffffffffu, rsh1, 1);
                rsh1 += __shfl_xor_sync(0xffffffffu, rsh1, 2);
                if (tid4 == 0u) {
                    s_sh[tr0][wn] = rsh0;
                    s_sh[tr1][wn] = rsh1;
                }
            }
            __syncthreads();

            if (tid < t_cnt) {
                if constexpr (WANT_SH) {
                    dst_sh_gate_logit[t_block + tid] = s_sh[tid][0] + s_sh[tid][1] + s_sh[tid][2] + s_sh[tid][3];
                }
                if constexpr (WANT_FP8) {
                    const float bmx = fmaxf(fmaxf(s_mx[tid][0], s_mx[tid][1]), fmaxf(s_mx[tid][2], s_mx[tid][3]));
                    const float sc = bmx * (1.0f / 448.0f), safe_sc = (sc > 1e-30f) ? sc : 1.0f;
                    dst_fp8_sc[t_block + tid] = safe_sc;
                    s_inv_sc[tid] = fast_rcp_f32(safe_sc);
                }
            }
            __syncthreads();

            if constexpr (WANT_FP8) {
                /* Quantize 32 L2-hot BF16 rows -> dst_fp8 (2 rows per iter, 128 threads/row x 16 elems = 2048!) */
                const uint32_t r_sub = tid >> 7;   /* 0..1 */
                const uint32_t c_sub = tid & 127u; /* 0..127 -> 16 elems */
                for (uint32_t r0 = 0u; r0 < 32u; r0 += 2u) {
                    const uint32_t rl = r0 + r_sub;
                    const uint32_t tg = t_block + rl;
                    if (rl < t_cnt) {
                        uint4 u0, u1;
                        if constexpr (EVICT_BF16_ON_POST) {
                            ld_evict_first_256b_u8(up_bf16 + (uint64_t)tg * 2048ull + (uint64_t)c_sub * 16ull, ef_pol, u0, u1);
                        } else {
                            asm volatile("ld.global.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                                         : "=r"(u0.x), "=r"(u0.y), "=r"(u0.z), "=r"(u0.w),
                                           "=r"(u1.x), "=r"(u1.y), "=r"(u1.z), "=r"(u1.w)
                                         : "l"(up_bf16 + (uint64_t)tg * 2048ull + (uint64_t)c_sub * 16ull) : "memory");
                        }
                        const float inv_s = s_inv_sc[rl];
                        const uint4 q4 = make_uint4(
                            dev_float4_to_e4m3x4_rn(make_float4(bf16x2_lo_f32(u0.x) * inv_s, bf16x2_hi_f32(u0.x) * inv_s,
                                                                bf16x2_lo_f32(u0.y) * inv_s, bf16x2_hi_f32(u0.y) * inv_s)),
                            dev_float4_to_e4m3x4_rn(make_float4(bf16x2_lo_f32(u0.z) * inv_s, bf16x2_hi_f32(u0.z) * inv_s,
                                                                bf16x2_lo_f32(u0.w) * inv_s, bf16x2_hi_f32(u0.w) * inv_s)),
                            dev_float4_to_e4m3x4_rn(make_float4(bf16x2_lo_f32(u1.x) * inv_s, bf16x2_hi_f32(u1.x) * inv_s,
                                                                bf16x2_lo_f32(u1.y) * inv_s, bf16x2_hi_f32(u1.y) * inv_s)),
                            dev_float4_to_e4m3x4_rn(make_float4(bf16x2_lo_f32(u1.z) * inv_s, bf16x2_hi_f32(u1.z) * inv_s,
                                                                bf16x2_lo_f32(u1.w) * inv_s, bf16x2_hi_f32(u1.w) * inv_s)));
                        hc_st_evict_first_u4(((uint4*)(dst_fp8 + (uint64_t)tg * 2048ull)) + c_sub, ef_pol, q4);
                    } else if (tg < Tp) {
                        ((uint4*)(dst_fp8 + (uint64_t)tg * 2048ull))[c_sub] = make_uint4(0u, 0u, 0u, 0u);
                        if (c_sub == 0u) dst_fp8_sc[tg] = 1.0f;
                    }
                }
                if (discard_tmp_bf16) {
                    __syncthreads();
                    for (uint32_t r = 0u; r < t_cnt; ++r) {
                        if (tid < 32u) {
                            l2_discard_128b((const uint8_t*)up_bf16 + (uint64_t)(t_block + r) * 4096ull + (uint64_t)tid * 128ull);
                        }
                    }
                }
            }
        }
        if (tile + gridDim.x < n_tp_tiles) __syncthreads();
    }
    (void)n_t_tiles;
}

bool launch_hc_down_act_quant_prefill_fp8_tc(
    uint8_t*       dst_lo_fp8,
    float*         dst_lo_scales,
    float*         d_part_scratch,
    const uint8_t* x_fp8,
    const float*   x_scales,
    const uint8_t* down_w_data,
    const float*   down_w_scales,
    uint32_t       T,
    uint32_t       hc_dim,
    uint32_t       rank,
    uint32_t       hc,
    cudaStream_t   stream,
    uint32_t       split_k,
    uint32_t       max_tc_ctas,
    uint32_t       max_red_ctas)
{
    if (T == 0u || hc_dim != 8192u || rank != 256u || hc != 4u) return false;
    if (!dst_lo_fp8 || !dst_lo_scales || !d_part_scratch || !x_fp8 || !x_scales || !down_w_data || !down_w_scales) {
        return false;
    }
    if ((((uintptr_t)x_fp8 & 15u) != 0u) || (((uintptr_t)down_w_data & 15u) != 0u) || (((uintptr_t)d_part_scratch & 15u) != 0u)) {
        return false;
    }
    const int tma_fused = hc_down_tma_fused_env();
    if (tma_fused >= 4 && tma_fused <= 8) {
        const uint32_t sk_use = (split_k > 0u) ? split_k : ((T <= 256u) ? 8u : ((T <= 512u) ? 4u : 2u));
        if (launch_fp8_hc_down_tma_splitk_fused_gs(
                dst_lo_fp8, dst_lo_scales, d_part_scratch, x_fp8, x_scales, down_w_data, down_w_scales,
                T, T, rank, hc_dim, hc, stream, sk_use, max_tc_ctas, static_cast<uint32_t>(tma_fused - 3), true)) {
            return true;
        }
    }
    if (tma_fused >= 1 && tma_fused <= 3 &&
        launch_fp8_hc_down_silu_quant_tc_gs(
            dst_lo_fp8, dst_lo_scales, x_fp8, x_scales, down_w_data, down_w_scales,
            T, T, rank, hc_dim, hc, stream, max_tc_ctas, static_cast<uint32_t>(tma_fused), true)) {
        return true;
    }
    if (split_k == 0u) {
        split_k = (T <= 256u) ? 8u : ((T <= 512u) ? 6u : 4u);
    }
    if (split_k > 16u) split_k = 16u;

    bool down_launched = false;
    if (tma_fused >= 9 && tma_fused <= 11) {
        down_launched = launch_fp8_hc_down_tma_splitk_fused_gs(
            dst_lo_fp8, dst_lo_scales, d_part_scratch, x_fp8, x_scales, down_w_data, down_w_scales,
            T, T, rank, hc_dim, hc, stream, split_k, max_tc_ctas, static_cast<uint32_t>(tma_fused - 3), true);
    }
    if (!down_launched) {
        const uint32_t n_m_tiles = (T + 63u) / 64u;
        const uint32_t full_grid = n_m_tiles * 2u * split_k;
        const uint32_t down_grid = (max_tc_ctas > 0u) ? std::min(max_tc_ctas, full_grid) : full_grid;
        if ((T & 63u) == 0u) {
            hc_down_3s_gs_kernel<true><<<down_grid, 256, 0, stream>>>(
                d_part_scratch, x_fp8, down_w_data, T, split_k, n_m_tiles);
        } else {
            hc_down_3s_gs_kernel<false><<<down_grid, 256, 0, stream>>>(
                d_part_scratch, x_fp8, down_w_data, T, split_k, n_m_tiles);
        }
    }

    const uint32_t env_post_cap = hc_post_ctas_cap_env();
    const uint32_t eff_red_cap  = (max_red_ctas > 0u && env_post_cap > 0u) ? std::min(max_red_ctas, env_post_cap) : max_red_ctas;
    const uint32_t red_grid     = (eff_red_cap > 0u) ? std::min(eff_red_cap, T) : T;
    const bool disc_part = (((uintptr_t)d_part_scratch & 127u) == 0u) && (split_k <= 16u);
    const uint32_t z = 0u;
    if (pdl_launch(hc_down_red_gs_kernel, dim3(red_grid), dim3(128), 0, stream, true,
                   dst_lo_fp8, dst_lo_scales, d_part_scratch, down_w_scales, x_scales,
                   T, split_k, disc_part, z) != cudaSuccess) {
        return false;
    }
    return true;
}

bool launch_hc_up_post_prefill_fp8_tc_gs(
    const uint8_t*       lo_fp8,
    const float*         lo_sc,
    const uint8_t*       up_w_data,
    const float*         up_w_scales,
    const uint8_t*       xn_fp8,
    const float*         xn_scales,
    __nv_bfloat16*       dst_bf16,
    uint8_t*             dst_fp8,
    float*               dst_fp8_sc,
    const __nv_bfloat16* sh_gate_w,
    float*               dst_sh_gate_logit,
    __nv_bfloat16*       tmp_bf16,
    uint32_t             T,
    uint32_t             Tp,
    uint32_t             E,
    uint32_t             rank,
    uint32_t             hc,
    cudaStream_t         stream,
    uint32_t             max_up_ctas,
    uint32_t             max_post_ctas,
    bool                 discard_xn_l2,
    bool                 evict_bf16_on_post)
{
    if (T == 0u || E != 2048u || rank != 256u || hc != 4u) return false;
    if (!lo_fp8 || !lo_sc || !up_w_data || !up_w_scales || !xn_fp8 || !xn_scales) return false;
    if ((((uintptr_t)lo_fp8 & 15u) != 0u) || (((uintptr_t)up_w_data & 15u) != 0u) || (((uintptr_t)xn_fp8 & 15u) != 0u)) {
        return false;
    }
    if (Tp < T) Tp = T;
    const bool want_fp8  = (dst_fp8 != nullptr && dst_fp8_sc != nullptr);
    const bool want_sh   = (sh_gate_w != nullptr && dst_sh_gate_logit != nullptr);
    const bool need_post = want_fp8 || want_sh;
    __nv_bfloat16* up_bf16 = dst_bf16 ? dst_bf16 : (need_post ? tmp_bf16 : nullptr);
    if (!up_bf16) return false;

    const uint32_t n_t_tiles = (T + 63u) / 64u;
    const uint32_t full_up   = n_t_tiles * 16u;
    const uint32_t up_grid   = (max_up_ctas > 0u) ? std::min(max_up_ctas, full_up) : full_up;
    const bool disc_xn       = discard_xn_l2 && (((uintptr_t)xn_fp8 & 127u) == 0u) && (xn_fp8 != dst_fp8);
    const int up_fused_mode = hc_up_post_fused_env();
    if (up_fused_mode >= 2 && up_fused_mode <= 3) {
        if (launch_fp8_hc_up_tma_post_fused_gs(
                lo_fp8, lo_sc, up_w_data, up_w_scales, xn_fp8, xn_scales,
                dst_bf16, dst_fp8, dst_fp8_sc, sh_gate_w, dst_sh_gate_logit, tmp_bf16,
                T, Tp, E, rank, hc, stream, max_up_ctas, static_cast<uint32_t>(up_fused_mode - 1),
                discard_xn_l2, evict_bf16_on_post)) {
            return true;
        }
    }
    if (up_fused_mode == 1) {
        const uint32_t n_t32   = (T + 31u) / 32u;
        const uint32_t n_tp32  = (Tp + 31u) / 32u;
        const uint32_t f_grid  = (max_up_ctas > 0u) ? std::min(max_up_ctas, n_tp32) : n_tp32;
        const bool disc_tmp    = (tmp_bf16 != nullptr) && (up_bf16 == tmp_bf16) &&
                                 (up_bf16 != dst_bf16) && (((uintptr_t)up_bf16 & 127u) == 0u);
        if (want_fp8 && want_sh) {
            if (evict_bf16_on_post)
                hc_up_post_fused_gs_kernel<true, true, true><<<f_grid, 256, 0, stream>>>(
                    up_bf16, dst_fp8, dst_fp8_sc, sh_gate_w, dst_sh_gate_logit,
                    lo_fp8, lo_sc, up_w_data, up_w_scales, xn_fp8, xn_scales,
                    T, Tp, n_t32, disc_xn, disc_tmp);
            else
                hc_up_post_fused_gs_kernel<true, true, false><<<f_grid, 256, 0, stream>>>(
                    up_bf16, dst_fp8, dst_fp8_sc, sh_gate_w, dst_sh_gate_logit,
                    lo_fp8, lo_sc, up_w_data, up_w_scales, xn_fp8, xn_scales,
                    T, Tp, n_t32, disc_xn, disc_tmp);
        } else if (want_fp8) {
            if (evict_bf16_on_post)
                hc_up_post_fused_gs_kernel<true, false, true><<<f_grid, 256, 0, stream>>>(
                    up_bf16, dst_fp8, dst_fp8_sc, (const __nv_bfloat16*)nullptr, (float*)nullptr,
                    lo_fp8, lo_sc, up_w_data, up_w_scales, xn_fp8, xn_scales,
                    T, Tp, n_t32, disc_xn, disc_tmp);
            else
                hc_up_post_fused_gs_kernel<true, false, false><<<f_grid, 256, 0, stream>>>(
                    up_bf16, dst_fp8, dst_fp8_sc, (const __nv_bfloat16*)nullptr, (float*)nullptr,
                    lo_fp8, lo_sc, up_w_data, up_w_scales, xn_fp8, xn_scales,
                    T, Tp, n_t32, disc_xn, disc_tmp);
        } else if (want_sh) {
            hc_up_post_fused_gs_kernel<false, true, false><<<f_grid, 256, 0, stream>>>(
                up_bf16, (uint8_t*)nullptr, (float*)nullptr, sh_gate_w, dst_sh_gate_logit,
                lo_fp8, lo_sc, up_w_data, up_w_scales, xn_fp8, xn_scales,
                T, Tp, n_t32, disc_xn, false);
        } else {
            hc_up_post_fused_gs_kernel<false, false, false><<<f_grid, 256, 0, stream>>>(
                up_bf16, (uint8_t*)nullptr, (float*)nullptr, (const __nv_bfloat16*)nullptr, (float*)nullptr,
                lo_fp8, lo_sc, up_w_data, up_w_scales, xn_fp8, xn_scales,
                T, Tp, n_t32, disc_xn, false);
        }
        return cudaGetLastError() == cudaSuccess;
    }
    bool up_launched = false;
    bool post_disc_xn = false;
    if (up_fused_mode >= 4 && up_fused_mode <= 9) {
        if ((up_fused_mode == 8 || up_fused_mode == 9) && !need_post) {
            up_launched = false;
        } else {
            up_launched = launch_fp8_hc_up_tma_post_fused_gs(
                lo_fp8, lo_sc, up_w_data, up_w_scales, xn_fp8, xn_scales,
                dst_bf16, dst_fp8, dst_fp8_sc, sh_gate_w, dst_sh_gate_logit, tmp_bf16,
                T, Tp, E, rank, hc, stream, max_up_ctas, static_cast<uint32_t>(up_fused_mode - 1),
                discard_xn_l2, evict_bf16_on_post);
            post_disc_xn = up_launched && (up_fused_mode == 8 || up_fused_mode == 9) && disc_xn;
        }
    }
    if (!up_launched) {
        if (hc_up_v4c_env()) {
            if ((T & 63u) == 0u) {
                if (!need_post) hc_up_v4c_gs_kernel<true,  true><<<up_grid, 256, 0, stream>>>(up_bf16, lo_fp8, lo_sc, up_w_data, up_w_scales, xn_fp8, xn_scales, T, n_t_tiles, disc_xn);
                else            hc_up_v4c_gs_kernel<true,  false><<<up_grid, 256, 0, stream>>>(up_bf16, lo_fp8, lo_sc, up_w_data, up_w_scales, xn_fp8, xn_scales, T, n_t_tiles, disc_xn);
            } else {
                if (!need_post) hc_up_v4c_gs_kernel<false, true><<<up_grid, 256, 0, stream>>>(up_bf16, lo_fp8, lo_sc, up_w_data, up_w_scales, xn_fp8, xn_scales, T, n_t_tiles, disc_xn);
                else            hc_up_v4c_gs_kernel<false, false><<<up_grid, 256, 0, stream>>>(up_bf16, lo_fp8, lo_sc, up_w_data, up_w_scales, xn_fp8, xn_scales, T, n_t_tiles, disc_xn);
            }
        } else if ((T & 63u) == 0u) {
            if (!need_post) {
                hc_up_v4b_gs_kernel<true, true><<<up_grid, 256, 0, stream>>>(
                    up_bf16, lo_fp8, lo_sc, up_w_data, up_w_scales, xn_fp8, xn_scales, T, n_t_tiles, disc_xn);
            } else {
                hc_up_v4b_gs_kernel<true, false><<<up_grid, 256, 0, stream>>>(
                    up_bf16, lo_fp8, lo_sc, up_w_data, up_w_scales, xn_fp8, xn_scales, T, n_t_tiles, disc_xn);
            }
        } else {
            if (!need_post) {
                hc_up_v4b_gs_kernel<false, true><<<up_grid, 256, 0, stream>>>(
                    up_bf16, lo_fp8, lo_sc, up_w_data, up_w_scales, xn_fp8, xn_scales, T, n_t_tiles, disc_xn);
            } else {
                hc_up_v4b_gs_kernel<false, false><<<up_grid, 256, 0, stream>>>(
                    up_bf16, lo_fp8, lo_sc, up_w_data, up_w_scales, xn_fp8, xn_scales, T, n_t_tiles, disc_xn);
            }
        }
    }

    if (need_post) {
        const uint32_t env_post_cap = hc_post_ctas_cap_env();
        const uint32_t eff_post_cap = (max_post_ctas > 0u && env_post_cap > 0u) ? std::min(max_post_ctas, env_post_cap) : max_post_ctas;
        const uint32_t post_grid    = (eff_post_cap > 0u) ? std::min(eff_post_cap, Tp) : Tp;
        const bool disc_src      = (tmp_bf16 != nullptr) && (up_bf16 == tmp_bf16) &&
                                   (up_bf16 != dst_bf16) && (((uintptr_t)up_bf16 & 127u) == 0u);
        const uint32_t z = 0u;
        const uint8_t* disc_xn_ptr = post_disc_xn ? xn_fp8 : nullptr;
        const bool ef_fp8 = hc_post_ef_fp8_env() && want_fp8;
        cudaError_t err = cudaSuccess;
        if (want_sh) {
            if (evict_bf16_on_post) {
                if (ef_fp8)
                    err = pdl_launch(hc_post_pdl_gs_kernel<true, true, true>, dim3(post_grid), dim3(128), 0, stream, true,
                                     up_bf16, dst_fp8, dst_fp8_sc, sh_gate_w, dst_sh_gate_logit, T, Tp, disc_src, z, disc_xn_ptr);
                else
                    err = pdl_launch(hc_post_pdl_gs_kernel<true, true, false>, dim3(post_grid), dim3(128), 0, stream, true,
                                     up_bf16, dst_fp8, dst_fp8_sc, sh_gate_w, dst_sh_gate_logit, T, Tp, disc_src, z, disc_xn_ptr);
            } else {
                if (ef_fp8)
                    err = pdl_launch(hc_post_pdl_gs_kernel<true, false, true>, dim3(post_grid), dim3(128), 0, stream, true,
                                     up_bf16, dst_fp8, dst_fp8_sc, sh_gate_w, dst_sh_gate_logit, T, Tp, disc_src, z, disc_xn_ptr);
                else
                    err = pdl_launch(hc_post_pdl_gs_kernel<true, false, false>, dim3(post_grid), dim3(128), 0, stream, true,
                                     up_bf16, dst_fp8, dst_fp8_sc, sh_gate_w, dst_sh_gate_logit, T, Tp, disc_src, z, disc_xn_ptr);
            }
        } else {
            if (evict_bf16_on_post) {
                if (ef_fp8)
                    err = pdl_launch(hc_post_pdl_gs_kernel<false, true, true>, dim3(post_grid), dim3(128), 0, stream, true,
                                     up_bf16, dst_fp8, dst_fp8_sc, (const __nv_bfloat16*)nullptr, (float*)nullptr, T, Tp, disc_src, z, disc_xn_ptr);
                else
                    err = pdl_launch(hc_post_pdl_gs_kernel<false, true, false>, dim3(post_grid), dim3(128), 0, stream, true,
                                     up_bf16, dst_fp8, dst_fp8_sc, (const __nv_bfloat16*)nullptr, (float*)nullptr, T, Tp, disc_src, z, disc_xn_ptr);
            } else {
                if (ef_fp8)
                    err = pdl_launch(hc_post_pdl_gs_kernel<false, false, true>, dim3(post_grid), dim3(128), 0, stream, true,
                                     up_bf16, dst_fp8, dst_fp8_sc, (const __nv_bfloat16*)nullptr, (float*)nullptr, T, Tp, disc_src, z, disc_xn_ptr);
                else
                    err = pdl_launch(hc_post_pdl_gs_kernel<false, false, false>, dim3(post_grid), dim3(128), 0, stream, true,
                                     up_bf16, dst_fp8, dst_fp8_sc, (const __nv_bfloat16*)nullptr, (float*)nullptr, T, Tp, disc_src, z, disc_xn_ptr);
            }
        }
        if (err != cudaSuccess) return false;
    }
    return true;
}

struct HcOverlapPool {
    std::mutex   mu;
    int          dev       = -1;
    cudaStream_t s_dram    = nullptr;
    cudaStream_t s_tc      = nullptr;
    cudaEvent_t  ev_entry  = nullptr;
    cudaEvent_t  ev_ready[2]{nullptr, nullptr};
    cudaEvent_t  ev_done[2]{nullptr, nullptr};

    bool ensure(int cur_dev) {
        if (dev == cur_dev && s_tc && s_dram && ev_entry) return true;
        int low_p = 0, high_p = 0;
        if (cudaDeviceGetStreamPriorityRange(&low_p, &high_p) != cudaSuccess) return false;
        if (!s_dram && cudaStreamCreateWithPriority(&s_dram, cudaStreamNonBlocking, high_p) != cudaSuccess) return false;
        if (!s_tc   && cudaStreamCreateWithPriority(&s_tc,   cudaStreamNonBlocking, low_p)  != cudaSuccess) return false;
        if (!ev_entry && cudaEventCreateWithFlags(&ev_entry, cudaEventDisableTiming) != cudaSuccess) return false;
        for (int b = 0; b < 2; ++b) {
            if (!ev_ready[b] && cudaEventCreateWithFlags(&ev_ready[b], cudaEventDisableTiming) != cudaSuccess) return false;
            if (!ev_done[b]  && cudaEventCreateWithFlags(&ev_done[b],  cudaEventDisableTiming) != cudaSuccess) return false;
        }
        dev = cur_dev;
        return true;
    }
};

static HcOverlapPool& get_hc_overlap_pool() {
    static HcOverlapPool s_pool;
    return s_pool;
}

static inline bool hc_fused_single_stream_env() {
    static const bool val = []() -> bool {
        const char* v = std::getenv("SPARKLES_HC_FUSED_SINGLE_STREAM");
        if (!v || v[0] == '\0') return false;
        return std::strcmp(v, "1") == 0 || std::strcmp(v, "true") == 0 || std::strcmp(v, "on") == 0;
    }();
    return val;
}

static inline uint32_t hc_fused_strip_t_env(uint32_t T, size_t scratch_bytes) {
    static const uint32_t env_val = []() -> uint32_t {
        const char* v = std::getenv("SPARKLES_HC_FUSED_STRIP_T");
        if (!v || v[0] == '\0') return 0u; /* 0 = auto */
        const unsigned long p = std::strtoul(v, nullptr, 10);
        if (p >= 256ul && p <= 1024ul && (p & 63ul) == 0ul) return (uint32_t)p;
        return 0u;
    }();
    const bool single_s = hc_fused_single_stream_env();
    uint32_t req = env_val ? env_val : ((T >= 2048u) ? 512u : 256u);
    const uint32_t sk_req = (req >= 1024u) ? 2u : ((req >= 512u) ? 4u : kHcFusedSplitK);
    const size_t need = single_s ? (hc_mix_l2_fused_scratch_bytes(req, sk_req) >> 1)
                                 : hc_mix_l2_fused_scratch_bytes(req, sk_req);
    if (scratch_bytes < need) {
        req = (scratch_bytes >= hc_mix_l2_fused_scratch_bytes(512u, 4u)) ? 512u : 256u;
    }
    return req;
}

static inline uint32_t hc_taper_edge_env() {
    static const uint32_t val = []() -> uint32_t {
        const char* v = std::getenv("SPARKLES_HC_TAPER");
        if (!v || v[0] == '\0') return 0u;
        const unsigned long p = std::strtoul(v, nullptr, 10);
        if (p == 1ul) return 256u;
        if (p >= 64ul && p <= 384ul && (p & 63ul) == 0ul) return (uint32_t)p;
        return 0u;
    }();
    return val;
}

static inline bool hc_shared_tc_buf_env() {
    static const bool val = []() -> bool {
        const char* v = std::getenv("SPARKLES_HC_SHARED_TC_BUF");
        if (!v || v[0] == '\0') return true; /* S38B: single-buffer strictly-FIFO s_tc intermediates (-4..6 MiB L2 footprint) */
        return std::strcmp(v, "0") != 0 && std::strcmp(v, "false") != 0 && std::strcmp(v, "off") != 0;
    }();
    return val;
}

bool launch_hc_mix_l2_fused_prefill(
    __nv_bfloat16*       R_bf16,
    float*               d_inj,
    const __nv_bfloat16* blk_bf16,
    const float*         blk_w_scales,
    const float*         blk_x_scales,
    const float*         hc_norm_gamma,
    const __nv_bfloat16* hc_inject_w,
    const uint8_t*       hc_down_w,
    const float*         hc_down_w_scales,
    const uint8_t*       hc_up_w,
    const float*         hc_up_w_scales,
    __nv_bfloat16*       dst_mixed_bf16,
    uint8_t*             dst_mixed_fp8,
    float*               dst_mixed_fp8_sc,
    const __nv_bfloat16* sh_gate_w,
    float*               dst_sh_gate_logit,
    void*                d_scratch,
    size_t               scratch_bytes,
    uint32_t             T,
    uint32_t             E,
    uint32_t             rank,
    uint32_t             hc,
    float                eps,
    cudaStream_t         stream,
    uint32_t             Tp)
{
    if (T == 0u || E != 2048u || rank != 256u || hc != 4u) return false;
    if (!R_bf16 || !d_inj || !blk_bf16 || !hc_norm_gamma || !hc_down_w || !hc_down_w_scales || !hc_up_w || !hc_up_w_scales || !d_scratch) {
        return false;
    }
    if (dst_mixed_fp8 != nullptr && dst_mixed_fp8_sc == nullptr) return false;
    if (sh_gate_w != nullptr && dst_sh_gate_logit == nullptr) return false;
    if (!dst_mixed_bf16 && !dst_mixed_fp8 && !sh_gate_w) return false;
    const uint32_t strip_t  = hc_fused_strip_t_env(T, scratch_bytes);
    const uint32_t split_k  = (strip_t >= 1024u) ? 2u : ((strip_t >= 512u) ? 4u : kHcFusedSplitK);
    const bool     single_s = hc_fused_single_stream_env();
    const size_t   need_sc  = single_s ? (hc_mix_l2_fused_scratch_bytes(strip_t, split_k) >> 1)
                                       : hc_mix_l2_fused_scratch_bytes(strip_t, split_k);
    if (scratch_bytes < need_sc) return false;
    if ((((uintptr_t)hc_down_w & 15u) != 0u) || (((uintptr_t)hc_up_w & 15u) != 0u)) return false;
    if (Tp < T) Tp = T;

    /* Partition 256B-aligned L2-hot scratch. */
    uintptr_t cur = ((uintptr_t)d_scratch + 255ull) & ~255ull;
    auto alloc_buf = [&](size_t bytes) -> uint8_t* {
        uint8_t* p = reinterpret_cast<uint8_t*>(cur);
        cur += hc_align256(bytes);
        return p;
    };
    const int n_bufs = single_s ? 1 : 2;
    const bool shared_tc = single_s || hc_shared_tc_buf_env();
    uint8_t*       x_fp8[2]  = {};
    float*         x_sc[2]   = {};
    uint8_t*       lo_fp8[2] = {};
    float*         lo_sc[2]  = {};
    float*         part[2]   = {};
    __nv_bfloat16* tmp_bf[2] = {};
    for (int b = 0; b < n_bufs; ++b) {
        x_fp8[b] = alloc_buf((size_t)strip_t * 8192ull);
        x_sc[b]  = (float*)alloc_buf((size_t)strip_t * sizeof(float));
        if (b == 0 || !shared_tc) {
            lo_fp8[b] = alloc_buf((size_t)strip_t * 256ull);
            lo_sc[b]  = (float*)alloc_buf((size_t)strip_t * sizeof(float));
            part[b]   = (float*)alloc_buf((size_t)split_k * (size_t)strip_t * 256ull * sizeof(float));
            tmp_bf[b] = (__nv_bfloat16*)alloc_buf((size_t)strip_t * 2048ull * sizeof(__nv_bfloat16));
        } else {
            lo_fp8[b] = lo_fp8[0];
            lo_sc[b]  = lo_sc[0];
            part[b]   = part[0];
            tmp_bf[b] = tmp_bf[0];
        }
    }

    /* Build reverse-order strip schedule: optional tapered edge_t head/tail shrinks unoverlapped solo head & TC tail! */
    const uint32_t edge_t = hc_taper_edge_env();
    uint32_t strip_t0[64], strip_cnt[64], strip_tp[64];
    uint32_t n_strips = 0u;
    if (edge_t > 0u && T >= edge_t * 2u + strip_t && (T / strip_t + 4u) <= 64u) {
        /* si=0 processes L2-warm tail [T - edge_t, T), middle in reverse chunks of strip_t, last strip [0, edge_t). */
        uint32_t rem_hi = T;
        strip_t0[n_strips]  = rem_hi - edge_t;
        strip_cnt[n_strips] = edge_t;
        strip_tp[n_strips]  = Tp - strip_t0[n_strips];
        rem_hi -= edge_t;
        ++n_strips;
        while (rem_hi > edge_t) {
            const uint32_t avail = rem_hi - edge_t;
            const uint32_t c = (avail > strip_t) ? strip_t : avail;
            rem_hi -= c;
            strip_t0[n_strips]  = rem_hi;
            strip_cnt[n_strips] = c;
            strip_tp[n_strips]  = c;
            ++n_strips;
        }
        strip_t0[n_strips]  = 0u;
        strip_cnt[n_strips] = edge_t;
        strip_tp[n_strips]  = edge_t;
        ++n_strips;
    } else {
        const uint32_t ns = (T + strip_t - 1u) / strip_t;
        if (ns <= 64u) {
            for (uint32_t si = 0u; si < ns; ++si) {
                const uint32_t idx = ns - 1u - si;
                const uint32_t t0  = idx * strip_t;
                const uint32_t cnt = std::min(strip_t, T - t0);
                strip_t0[si]  = t0;
                strip_cnt[si] = cnt;
                strip_tp[si]  = (idx == ns - 1u) ? (Tp - t0) : cnt;
            }
            n_strips = ns;
        } else {
            n_strips = ns;
        }
    }
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    const bool capturing = (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess) &&
                           (cap_status != cudaStreamCaptureStatusNone);
    const bool allow_graph_overlap = hc_fused_graph_overlap_env();

    const bool use_nqi_v2 = hc_nqi_v2_env();
    const int  nqi_v3_mode = (blk_w_scales == nullptr && (((uintptr_t)blk_bf16 & 15u) == 0u)) ? hc_nqi_v3_env() : 0;
    /* Keep default/MaxShared carveout on v3/v4 so 48 KiB DN=11 & 40 KiB UP=5 co-reside freely on the same SM! */
    auto launch_nqi_strip = [&](uint32_t grid, uint32_t t0, uint32_t cnt, uint32_t b, cudaStream_t s) {
        if (nqi_v3_mode == 3 && (((uintptr_t)R_bf16 & 15u) == 0u)) {
            if (hc_inject_w != nullptr) {
                hc_nqi_l2_fused_v5_gs_kernel<true><<<grid, 512, 0, s>>>(
                    R_bf16 + (uint64_t)t0 * 8192ull, x_fp8[b], x_sc[b], d_inj + (uint64_t)t0 * 4ull,
                    blk_bf16 + (uint64_t)t0 * 2048ull, hc_norm_gamma, hc_inject_w, cnt, eps);
            } else {
                hc_nqi_l2_fused_v5_gs_kernel<false><<<grid, 512, 0, s>>>(
                    R_bf16 + (uint64_t)t0 * 8192ull, x_fp8[b], x_sc[b], d_inj + (uint64_t)t0 * 4ull,
                    blk_bf16 + (uint64_t)t0 * 2048ull, hc_norm_gamma, nullptr, cnt, eps);
            }
        } else if (nqi_v3_mode == 2) {
            if (hc_inject_w != nullptr) {
                hc_nqi_l2_fused_v4_gs_kernel<true><<<grid, 512, 0, s>>>(
                    R_bf16 + (uint64_t)t0 * 8192ull, x_fp8[b], x_sc[b], d_inj + (uint64_t)t0 * 4ull,
                    blk_bf16 + (uint64_t)t0 * 2048ull, hc_norm_gamma, hc_inject_w, cnt, eps);
            } else {
                hc_nqi_l2_fused_v4_gs_kernel<false><<<grid, 512, 0, s>>>(
                    R_bf16 + (uint64_t)t0 * 8192ull, x_fp8[b], x_sc[b], d_inj + (uint64_t)t0 * 4ull,
                    blk_bf16 + (uint64_t)t0 * 2048ull, hc_norm_gamma, nullptr, cnt, eps);
            }
        } else if (nqi_v3_mode == 1) {
            if (hc_inject_w != nullptr) {
                hc_nqi_l2_fused_v3_gs_kernel<true><<<grid, 512, 0, s>>>(
                    R_bf16 + (uint64_t)t0 * 8192ull, x_fp8[b], x_sc[b], d_inj + (uint64_t)t0 * 4ull,
                    blk_bf16 + (uint64_t)t0 * 2048ull, hc_norm_gamma, hc_inject_w, cnt, eps);
            } else {
                hc_nqi_l2_fused_v3_gs_kernel<false><<<grid, 512, 0, s>>>(
                    R_bf16 + (uint64_t)t0 * 8192ull, x_fp8[b], x_sc[b], d_inj + (uint64_t)t0 * 4ull,
                    blk_bf16 + (uint64_t)t0 * 2048ull, hc_norm_gamma, nullptr, cnt, eps);
            }
        } else if (use_nqi_v2) {
            hc_nqi_l2_fused_v2_gs_kernel<<<grid, 512, 0, s>>>(
                R_bf16 + (uint64_t)t0 * 8192ull, x_fp8[b], x_sc[b], d_inj + (uint64_t)t0 * 4ull,
                blk_bf16 + (uint64_t)t0 * 2048ull, hc_norm_gamma, hc_inject_w, cnt, eps,
                blk_w_scales, blk_x_scales ? (blk_x_scales + t0) : nullptr);
        } else {
            hc_nqi_l2_fused_gs_kernel<<<grid, 512, 0, s>>>(
                R_bf16 + (uint64_t)t0 * 8192ull, x_fp8[b], x_sc[b], d_inj + (uint64_t)t0 * 4ull,
                blk_bf16 + (uint64_t)t0 * 2048ull, hc_norm_gamma, hc_inject_w, cnt, eps,
                blk_w_scales, blk_x_scales ? (blk_x_scales + t0) : nullptr);
        }
    };

    /* Single-strip, explicit single-stream, or opted-out graph capture -> single-stream execution directly on caller's stream. */
    if (n_strips <= 1u || single_s || (capturing && !allow_graph_overlap)) {
        for (uint32_t si = 0u; si < n_strips; ++si) {
            const uint32_t idx = n_strips - 1u - si;
            const uint32_t t0  = idx * strip_t;
            const uint32_t cnt = std::min(strip_t, T - t0);
            const uint32_t cnt_tp = (idx == n_strips - 1u) ? (Tp - t0) : cnt;
            launch_nqi_strip(cnt, t0, cnt, 0u, stream);
            if (!launch_hc_down_act_quant_prefill_fp8_tc(
                    lo_fp8[0], lo_sc[0], part[0], x_fp8[0], x_sc[0],
                    hc_down_w, hc_down_w_scales, cnt, 8192u, 256u, 4u, stream, split_k, 0u, 0u)) {
                return false;
            }
            if (!launch_hc_up_post_prefill_fp8_tc_gs(
                    lo_fp8[0], lo_sc[0], hc_up_w, hc_up_w_scales, x_fp8[0], x_sc[0],
                    dst_mixed_bf16 ? (dst_mixed_bf16 + (uint64_t)t0 * 2048ull) : nullptr,
                    dst_mixed_fp8  ? (dst_mixed_fp8  + (uint64_t)t0 * 2048ull) : nullptr,
                    dst_mixed_fp8_sc ? (dst_mixed_fp8_sc + t0) : nullptr,
                    sh_gate_w, dst_sh_gate_logit ? (dst_sh_gate_logit + t0) : nullptr,
                    tmp_bf[0], cnt, cnt_tp, 2048u, 256u, 4u, stream, 0u, 0u, true, true)) {
                return false;
            }
        }
        return cudaGetLastError() == cudaSuccess;
    }

    int cur_dev = 0;
    if (cudaGetDevice(&cur_dev) != cudaSuccess) return false;
    HcOverlapPool& pool = get_hc_overlap_pool();
    std::lock_guard<std::mutex> lk(pool.mu);
    {
        cudaStreamCaptureMode cap_mode = cudaStreamCaptureModeRelaxed;
        const bool swapped = capturing && (cudaThreadExchangeStreamCaptureMode(&cap_mode) == cudaSuccess);
        const bool ensured = pool.ensure(cur_dev);
        if (swapped) cudaThreadExchangeStreamCaptureMode(&cap_mode);
        if (!ensured) return false;
    }

    const uint32_t dram_ctas = hc_dram_ctas_env();
    const uint32_t tc_ctas   = hc_tc_ctas_env();
    const uint32_t post_ctas = hc_post_ctas_env(tc_ctas);
    const bool     uncap_bnd = hc_boundary_uncap_env();
    const bool     hi_dram   = hc_high_prio_dram_env();
    cudaStream_t   s_dram_use = hi_dram ? pool.s_dram : stream;

    if (hi_dram) {
        if (cudaEventRecord(pool.ev_entry, stream) != cudaSuccess) return false;
        if (cudaStreamWaitEvent(s_dram_use, pool.ev_entry, 0) != cudaSuccess) return false;
    }

    /* Run DRAM NQI on high-priority `s_dram_use` overlapped with LOW-priority `pool.s_tc`.
     * Captures as a native 2-lane fork-join DAG in CUDA Graphs! */
    for (uint32_t si = 0u; si < n_strips; ++si) {
        const uint32_t b      = si & 1u;
        const uint32_t idx    = n_strips - 1u - si;
        const uint32_t t0     = (n_strips <= 64u) ? strip_t0[si]  : (idx * strip_t);
        const uint32_t cnt    = (n_strips <= 64u) ? strip_cnt[si] : std::min(strip_t, T - t0);
        const uint32_t cnt_tp = (n_strips <= 64u) ? strip_tp[si]  : ((idx == n_strips - 1u) ? (Tp - t0) : cnt);

        if (si >= 2u) {
            if (cudaStreamWaitEvent(s_dram_use, pool.ev_done[b], 0) != cudaSuccess) return false;
        }
        const uint32_t g_dram = (uncap_bnd && si == 0u) ? std::min(96u, cnt) : std::min(dram_ctas, cnt);
        launch_nqi_strip(g_dram, t0, cnt, b, s_dram_use);
        if (cudaEventRecord(pool.ev_ready[b], s_dram_use) != cudaSuccess) return false;

        if (cudaStreamWaitEvent(pool.s_tc, pool.ev_ready[b], 0) != cudaSuccess) return false;
        const bool last_strip = (si + 1u == n_strips);
        const uint32_t cur_tc_ctas   = (uncap_bnd && last_strip) ? 0u : tc_ctas;
        const uint32_t cur_post_ctas = (uncap_bnd && last_strip) ? 0u : post_ctas;
        if (!launch_hc_down_act_quant_prefill_fp8_tc(
                lo_fp8[b], lo_sc[b], part[b], x_fp8[b], x_sc[b],
                hc_down_w, hc_down_w_scales, cnt, 8192u, 256u, 4u, pool.s_tc,
                split_k, cur_tc_ctas, cur_post_ctas)) {
            return false;
        }
        if (!launch_hc_up_post_prefill_fp8_tc_gs(
                lo_fp8[b], lo_sc[b], hc_up_w, hc_up_w_scales, x_fp8[b], x_sc[b],
                dst_mixed_bf16 ? (dst_mixed_bf16 + (uint64_t)t0 * 2048ull) : nullptr,
                dst_mixed_fp8  ? (dst_mixed_fp8  + (uint64_t)t0 * 2048ull) : nullptr,
                dst_mixed_fp8_sc ? (dst_mixed_fp8_sc + t0) : nullptr,
                sh_gate_w, dst_sh_gate_logit ? (dst_sh_gate_logit + t0) : nullptr,
                tmp_bf[b], cnt, cnt_tp, 2048u, 256u, 4u, pool.s_tc,
                cur_tc_ctas, cur_post_ctas, true, true)) {
            return false;
        }
        if (cudaEventRecord(pool.ev_done[b], pool.s_tc) != cudaSuccess) return false;
    }

    /* FIFO guarantee on pool.s_tc: waiting on the final strip's ev_done guarantees all strips complete! */
    if (cudaStreamWaitEvent(stream, pool.ev_done[(n_strips - 1u) & 1u], 0) != cudaSuccess) return false;
    return cudaGetLastError() == cudaSuccess;
}

/* ============================================================================
 * Sprint 39B: Compressed Block-16 Adaptive INT8/E3M4 (and optional Block-32 INT8)
 * Hyper-Connections Residual Stream `R` for Prefill (-43.75% / -46.88% R DRAM!)
 *
 * Storage layout (zero extra VRAM — fits inside d_R_bf16 or d_R):
 *   - R_q  : int8_t[T, 4, 2048]  (8,192 B/token, 16B coalesced uint4/thread)
 *   - R_sc : __half[T, 4, 128]   (1,024 B/token for Block-16; [T, 4, 64] = 512 B for Block-32)
 *   - Sign bit (0x8000) of __half R_sc (free since scale >= 0) selects per-block codec:
 *       0 = Symmetric INT8 [-127..127] (normal blocks: 7-bit precision, ~0.2% per-step RMS!)
 *       1 = FP8 E3M4 (outlier blocks where amax^2 > 0.50*ss: 1,024x dynamic range, 4-bit mantissa!)
 * ============================================================================ */

static __device__ __forceinline__ uint16_t hc_ld_evict_first_u16(const void* ptr, uint64_t pol) {
#if SPARKLES_HAS_L2_CACHE_HINT
    uint16_t v;
    asm volatile("ld.global.L1::no_allocate.L2::cache_hint.b16 %0, [%1], %2;"
                 : "=h"(v) : "l"(ptr), "l"(pol));
    return v;
#else
    (void)pol;
    return __ldg(reinterpret_cast<const uint16_t*>(ptr));
#endif
}

static __device__ __forceinline__ void hc_st_evict_first_u16(void* ptr, uint64_t pol, uint16_t v) {
#if SPARKLES_HAS_L2_CACHE_HINT
    asm volatile("st.global.L1::no_allocate.L2::cache_hint.b16 [%0], %1, %2;"
                 :: "l"(ptr), "h"(v), "l"(pol) : "memory");
#else
    (void)pol;
    *reinterpret_cast<uint16_t*>(ptr) = v;
#endif
}

/* Zero-XU-stall PRMT+FP32-magic INT8x4 unpack (exact for all int8_t [-128..127]). */
static __device__ __forceinline__ float4 hc_ri8_unpack_i8x4(uint32_t w, float sc) {
    const uint32_t u = w ^ 0x80808080u;
    uint32_t f0, f1, f2, f3;
    asm("prmt.b32 %0, %1, 0x4b000000, 0x7650;" : "=r"(f0) : "r"(u));
    asm("prmt.b32 %0, %1, 0x4b000000, 0x7651;" : "=r"(f1) : "r"(u));
    asm("prmt.b32 %0, %1, 0x4b000000, 0x7652;" : "=r"(f2) : "r"(u));
    asm("prmt.b32 %0, %1, 0x4b000000, 0x7653;" : "=r"(f3) : "r"(u));
    return make_float4(
        (__uint_as_float(f0) - 8388736.0f) * sc,
        (__uint_as_float(f1) - 8388736.0f) * sc,
        (__uint_as_float(f2) - 8388736.0f) * sc,
        (__uint_as_float(f3) - 8388736.0f) * sc);
}

static __device__ __forceinline__ float4 hc_ri8_unpack_i8x4_fma(
    uint32_t w, float sc, float w_inj, float4 b)
{
    const float4 r = hc_ri8_unpack_i8x4(w, sc);
    return make_float4(
        fmaf(w_inj, b.x, r.x),
        fmaf(w_inj, b.y, r.y),
        fmaf(w_inj, b.z, r.z),
        fmaf(w_inj, b.w, r.w));
}

/* Zero-XU-stall IEEE-754 RN-even INT8x4 pack into uint32_t (symmetric [-127..127]). */
static __device__ __forceinline__ uint32_t hc_ri8_pack_i8x4(float4 v, float inv_sc) {
    const float x0 = __fadd_rn(fminf(fmaxf(v.x * inv_sc, -127.0f), 127.0f), 12583040.0f);
    const float x1 = __fadd_rn(fminf(fmaxf(v.y * inv_sc, -127.0f), 127.0f), 12583040.0f);
    const float x2 = __fadd_rn(fminf(fmaxf(v.z * inv_sc, -127.0f), 127.0f), 12583040.0f);
    const float x3 = __fadd_rn(fminf(fmaxf(v.w * inv_sc, -127.0f), 127.0f), 12583040.0f);
    uint32_t p01, p23, p0123;
    asm("prmt.b32 %0, %1, %2, 0x0040;" : "=r"(p01)   : "r"(__float_as_uint(x0)), "r"(__float_as_uint(x1)));
    asm("prmt.b32 %0, %1, %2, 0x0040;" : "=r"(p23)   : "r"(__float_as_uint(x2)), "r"(__float_as_uint(x3)));
    asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(p0123) : "r"(p01), "r"(p23));
    return p0123 ^ 0x80808080u;
}

/* Exact branchless zero-I2F/F2I FP8 E3M4 (1 sign + 3 exp + 4 mant, bias=7 -> max 1.9375, subnormal step 2^-10). */
static __device__ __forceinline__ float hc_ri8_e3m4_to_f32(uint32_t b) {
    const uint32_t sign   = (b & 0x80u) << 24;
    const uint32_t em     = b & 0x7fu;
    const bool     is_sub = (em < 16u);
    const uint32_t u      = (em << 19) + (is_sub ? 0x3c800000u : 0x3c000000u);
    const float    f_abs  = __uint_as_float(u) - (is_sub ? 0.015625f : 0.0f);
    return __uint_as_float(__float_as_uint(f_abs) | sign);
}

static __device__ __forceinline__ uint32_t hc_ri8_f32_to_e3m4(float x) {
    const uint32_t u       = __float_as_uint(x);
    const uint32_t sign    = (u >> 24) & 0x80u;
    const uint32_t au      = u & 0x7fffffffu;
    const uint32_t clamped = (au < 0x3ff80000u) ? au : 0x3ff80000u;
    const bool     is_sub  = (au < 0x3c800000u);
    const uint32_t adj     = is_sub ? __float_as_uint(__fadd_rn(__uint_as_float(au), 0.015625f)) : clamped;
    const uint32_t lsb     = (adj >> 19) & 1u;
    const uint32_t r       = adj + 0x0003ffffu + lsb;
    const uint32_t bias    = is_sub ? 0x3c800000u : 0x3c000000u;
    uint32_t em = (r - bias) >> 19;
    if (em > 0x7fu) em = 0x7fu;
    return sign | em;
}

static __device__ __forceinline__ float4 hc_ri8_unpack_e3m4x4(uint32_t w, float sc) {
    return make_float4(
        hc_ri8_e3m4_to_f32(w & 0xffu) * sc,
        hc_ri8_e3m4_to_f32((w >> 8) & 0xffu) * sc,
        hc_ri8_e3m4_to_f32((w >> 16) & 0xffu) * sc,
        hc_ri8_e3m4_to_f32(w >> 24) * sc);
}

static __device__ __forceinline__ float4 hc_ri8_unpack_e3m4x4_fma(
    uint32_t w, float sc, float w_inj, float4 b)
{
    const float4 r = hc_ri8_unpack_e3m4x4(w, sc);
    return make_float4(
        fmaf(w_inj, b.x, r.x),
        fmaf(w_inj, b.y, r.y),
        fmaf(w_inj, b.z, r.z),
        fmaf(w_inj, b.w, r.w));
}

static __device__ __forceinline__ uint32_t hc_ri8_pack_e3m4x4(float4 v, float inv_sc) {
    return hc_ri8_f32_to_e3m4(v.x * inv_sc) |
          (hc_ri8_f32_to_e3m4(v.y * inv_sc) << 8) |
          (hc_ri8_f32_to_e3m4(v.z * inv_sc) << 16) |
          (hc_ri8_f32_to_e3m4(v.w * inv_sc) << 24);
}

static inline bool hc_ri8_adapt_env() {
    static const bool val = []() -> bool {
        const char* v = std::getenv("SPARKLES_HC_RI8_ADAPT");
        if (!v || v[0] == '\0') return false; /* default OFF: pure INT8 Block-32 (L4..L36: 10/10 <=0.6196, fastest) */
        return std::strcmp(v, "1") == 0 || std::strcmp(v, "true") == 0 || std::strcmp(v, "on") == 0;
    }();
    return val;
}

static inline bool hc_ri8_blk32_env() {
    static const bool val = []() -> bool {
        const char* v = std::getenv("SPARKLES_HC_RI8_BLK32");
        if (!v || v[0] == '\0') return true; /* default ON: Block-32 INT8 (1.0625 B/e, -46.9% R DRAM traffic) */
        return std::strcmp(v, "0") != 0 && std::strcmp(v, "false") != 0 && std::strcmp(v, "off") != 0;
    }();
    return val;
}

static inline uint32_t hc_ri8_dram_ctas_env() {
    static const uint32_t val = []() -> uint32_t {
        const char* v = std::getenv("SPARKLES_HC_RI8_DRAM_CTAS");
        if (!v || v[0] == '\0') return 36u; /* S41B: 36/48 SMs (75%) on NQI -> 12 dedicated SMs for 2-CTA/SM TC bursts (-21 ms / -2.2% J!) */
        const unsigned long p = std::strtoul(v, nullptr, 10);
        return (p >= 8ul && p <= 128ul) ? (uint32_t)p : 36u;
    }();
    return val;
}

static inline uint32_t hc_ri8_tc_ctas_env() {
    static const uint32_t val = []() -> uint32_t {
        const char* v = std::getenv("SPARKLES_HC_RI8_TC_CTAS");
        if (!v || v[0] == '\0') return 96u; /* S41B: 96 CTAs (2x48 SMs) dynamically load-balances 128 hc_up tiles across 12 free + 36 shared SMs */
        const unsigned long p = std::strtoul(v, nullptr, 10);
        return (p >= 16ul && p <= 128ul) ? (uint32_t)p : 96u;
    }();
    return val;
}

static inline uint32_t hc_ri8_post_ctas_env(uint32_t tc_ctas) {
    static const uint32_t cap = []() -> uint32_t {
        const char* v = std::getenv("SPARKLES_HC_RI8_POST_CTAS");
        if (!v || v[0] == '\0') return 0u;
        const unsigned long p = std::strtoul(v, nullptr, 10);
        return (p >= 16ul && p <= 512ul) ? (uint32_t)p : 0u;
    }();
    return cap ? cap : (tc_ctas * 2u);
}

static inline uint32_t hc_ri8_strip_t_env(uint32_t T, size_t scratch_bytes) {
    static const uint32_t env_val = []() -> uint32_t {
        const char* v = std::getenv("SPARKLES_HC_RI8_STRIP_T");
        if (!v || v[0] == '\0') return 0u;
        const unsigned long p = std::strtoul(v, nullptr, 10);
        if (p >= 256ul && p <= 1024ul && (p & 63ul) == 0ul) return (uint32_t)p;
        return 0u;
    }();
    const bool single_s = hc_fused_single_stream_env();
    uint32_t req = env_val ? env_val : ((T >= 2048u) ? 512u : 256u);
    const uint32_t sk_req = (req >= 1024u) ? 2u : ((req >= 512u) ? 4u : kHcFusedSplitK);
    const size_t need = single_s ? (hc_mix_l2_fused_scratch_bytes(req, sk_req) >> 1)
                                 : hc_mix_l2_fused_scratch_bytes(req, sk_req);
    if (scratch_bytes < need) {
        req = (scratch_bytes >= hc_mix_l2_fused_scratch_bytes(512u, 4u)) ? 512u : 256u;
    }
    return req;
}

/* Boundary conversion: BF16 or FP32 R[T, 4, 2048] -> Compressed (R_q[T, 4, 2048], R_sc[T, 4, 128 or 64]). */
template <bool SRC_IS_F32, bool ADAPT, bool BLK32>
static __global__ void __launch_bounds__(512, 2) hc_r_encode_i8_kernel(
    int8_t* __restrict__ R_q,
    __half* __restrict__ R_sc,
    const void* __restrict__ R_in,
    uint32_t T)
{
    const uint32_t tid   = threadIdx.x;
    const uint32_t s     = tid >> 7;
    const uint32_t ltid  = tid & 127u;
    const uint32_t col16 = ltid * 16u;
    const uint64_t ef_pol = l2_evict_first_policy();

    for (uint32_t t = blockIdx.x; t < T; t += gridDim.x) {
        const uint64_t r_base = ((uint64_t)t * 4u + s) * 2048ull;
        float4 v0, v1, v2, v3;
        if constexpr (SRC_IS_F32) {
            const float* src = reinterpret_cast<const float*>(R_in) + r_base + col16;
            uint4 u0, u1, u2, u3;
            ld_evict_first_256b_u8(src + 0u, ef_pol, u0, u1);
            ld_evict_first_256b_u8(src + 8u, ef_pol, u2, u3);
            v0 = make_float4(__uint_as_float(u0.x), __uint_as_float(u0.y), __uint_as_float(u0.z), __uint_as_float(u0.w));
            v1 = make_float4(__uint_as_float(u1.x), __uint_as_float(u1.y), __uint_as_float(u1.z), __uint_as_float(u1.w));
            v2 = make_float4(__uint_as_float(u2.x), __uint_as_float(u2.y), __uint_as_float(u2.z), __uint_as_float(u2.w));
            v3 = make_float4(__uint_as_float(u3.x), __uint_as_float(u3.y), __uint_as_float(u3.z), __uint_as_float(u3.w));
        } else {
            uint4 p0, p1;
            ld_evict_first_256b_u8(reinterpret_cast<const __nv_bfloat16*>(R_in) + r_base + col16, ef_pol, p0, p1);
            v0 = make_float4(bf16x2_lo_f32(p0.x), bf16x2_hi_f32(p0.x), bf16x2_lo_f32(p0.y), bf16x2_hi_f32(p0.y));
            v1 = make_float4(bf16x2_lo_f32(p0.z), bf16x2_hi_f32(p0.z), bf16x2_lo_f32(p0.w), bf16x2_hi_f32(p0.w));
            v2 = make_float4(bf16x2_lo_f32(p1.x), bf16x2_hi_f32(p1.x), bf16x2_lo_f32(p1.y), bf16x2_hi_f32(p1.y));
            v3 = make_float4(bf16x2_lo_f32(p1.z), bf16x2_hi_f32(p1.z), bf16x2_lo_f32(p1.w), bf16x2_hi_f32(p1.w));
        }

        float amax = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v2.x), fabsf(v2.y)), fmaxf(fabsf(v2.z), fabsf(v2.w))));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v3.x), fabsf(v3.y)), fmaxf(fabsf(v3.z), fabsf(v3.w))));

        float ss = 0.0f;
        if constexpr (ADAPT) {
            ss = fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v0.z, v0.z, v0.w * v0.w)));
            ss = fmaf(v1.x, v1.x, fmaf(v1.y, v1.y, fmaf(v1.z, v1.z, fmaf(v1.w, v1.w, ss))));
            ss = fmaf(v2.x, v2.x, fmaf(v2.y, v2.y, fmaf(v2.z, v2.z, fmaf(v2.w, v2.w, ss))));
            ss = fmaf(v3.x, v3.x, fmaf(v3.y, v3.y, fmaf(v3.z, v3.z, fmaf(v3.w, v3.w, ss))));
        }

        if constexpr (BLK32) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            if constexpr (ADAPT) ss += __shfl_xor_sync(0xffffffffu, ss, 1);
        }

        const bool use_e3m4 = ADAPT && (amax * amax > 0.68f * ss) && (amax > 0.0f) && (amax <= 120000.0f);
        uint16_t out_sc_bits;
        uint4 q_out;
        if (use_e3m4) {
            const __half sh = __float2half_rn(fminf(amax * (1.0f / 1.9375f), 65504.0f));
            const float sc_f = __half2float(sh);
            const float inv_sc = (sc_f > 0.0f) ? fast_rcp_f32(sc_f) : 0.0f;
            out_sc_bits = __half_as_ushort(sh) | 0x8000u;
            q_out = make_uint4(
                hc_ri8_pack_e3m4x4(v0, inv_sc), hc_ri8_pack_e3m4x4(v1, inv_sc),
                hc_ri8_pack_e3m4x4(v2, inv_sc), hc_ri8_pack_e3m4x4(v3, inv_sc));
        } else {
            const __half sh = __float2half_rn(fminf(amax * (1.0f / 127.0f), 65504.0f));
            const float sc_f = __half2float(sh);
            const float inv_sc = (sc_f > 0.0f) ? fast_rcp_f32(sc_f) : 0.0f;
            out_sc_bits = __half_as_ushort(sh) & 0x7fffu;
            q_out = make_uint4(
                hc_ri8_pack_i8x4(v0, inv_sc), hc_ri8_pack_i8x4(v1, inv_sc),
                hc_ri8_pack_i8x4(v2, inv_sc), hc_ri8_pack_i8x4(v3, inv_sc));
        }

        hc_st_evict_first_u4(R_q + r_base + col16, ef_pol, q_out);
        if constexpr (BLK32) {
            if ((ltid & 1u) == 0u) {
                const uint64_t sc_idx = ((uint64_t)t * 4u + s) * 64ull + (ltid >> 1);
                hc_st_evict_first_u16(R_sc + sc_idx, ef_pol, out_sc_bits);
            }
        } else {
            const uint64_t sc_idx = ((uint64_t)t * 4u + s) * 128ull + ltid;
            hc_st_evict_first_u16(R_sc + sc_idx, ef_pol, out_sc_bits);
        }
    }
}

/* Boundary conversion: Compressed (R_q, R_sc) -> BF16 or FP32 R[T, 4, 2048]. */
template <bool DST_IS_F32, bool BLK32>
static __global__ void __launch_bounds__(512, 2) hc_r_decode_i8_kernel(
    void* __restrict__ R_out,
    const int8_t* __restrict__ R_q,
    const __half* __restrict__ R_sc,
    uint32_t T)
{
    const uint32_t tid   = threadIdx.x;
    const uint32_t s     = tid >> 7;
    const uint32_t ltid  = tid & 127u;
    const uint32_t lane  = tid & 31u;
    const uint32_t col16 = ltid * 16u;
    const uint64_t ef_pol = l2_evict_first_policy();

    for (uint32_t t = blockIdx.x; t < T; t += gridDim.x) {
        const uint64_t r_base = ((uint64_t)t * 4u + s) * 2048ull;
        const uint4 rq = ld_evict_first_u4(R_q + r_base + col16, ef_pol);
        uint16_t sc_bits;
        if constexpr (BLK32) {
            uint32_t tmp = 0u;
            if ((ltid & 1u) == 0u) {
                const uint64_t sc_idx = ((uint64_t)t * 4u + s) * 64ull + (ltid >> 1);
                tmp = (uint32_t)hc_ld_evict_first_u16(R_sc + sc_idx, ef_pol);
            }
            sc_bits = (uint16_t)__shfl_sync(0xffffffffu, tmp, lane & ~1u);
        } else {
            const uint64_t sc_idx = ((uint64_t)t * 4u + s) * 128ull + ltid;
            sc_bits = hc_ld_evict_first_u16(R_sc + sc_idx, ef_pol);
        }

        const bool  is_e3m4 = (sc_bits & 0x8000u) != 0u;
        const float sc      = __half2float(__ushort_as_half((uint16_t)(sc_bits & 0x7fffu)));
        float4 v0, v1, v2, v3;
        if (is_e3m4) {
            v0 = hc_ri8_unpack_e3m4x4(rq.x, sc);
            v1 = hc_ri8_unpack_e3m4x4(rq.y, sc);
            v2 = hc_ri8_unpack_e3m4x4(rq.z, sc);
            v3 = hc_ri8_unpack_e3m4x4(rq.w, sc);
        } else {
            v0 = hc_ri8_unpack_i8x4(rq.x, sc);
            v1 = hc_ri8_unpack_i8x4(rq.y, sc);
            v2 = hc_ri8_unpack_i8x4(rq.z, sc);
            v3 = hc_ri8_unpack_i8x4(rq.w, sc);
        }

        if constexpr (DST_IS_F32) {
            float* dst = reinterpret_cast<float*>(R_out) + r_base + col16;
            hc_st_evict_first_256b_u8(dst + 0u, ef_pol,
                make_uint4(__float_as_uint(v0.x), __float_as_uint(v0.y), __float_as_uint(v0.z), __float_as_uint(v0.w)),
                make_uint4(__float_as_uint(v1.x), __float_as_uint(v1.y), __float_as_uint(v1.z), __float_as_uint(v1.w)));
            hc_st_evict_first_256b_u8(dst + 8u, ef_pol,
                make_uint4(__float_as_uint(v2.x), __float_as_uint(v2.y), __float_as_uint(v2.z), __float_as_uint(v2.w)),
                make_uint4(__float_as_uint(v3.x), __float_as_uint(v3.y), __float_as_uint(v3.z), __float_as_uint(v3.w)));
        } else {
            hc_st_evict_first_256b_u8(
                reinterpret_cast<__nv_bfloat16*>(R_out) + r_base + col16, ef_pol,
                hc_pack_bf16x8(v0, v1), hc_pack_bf16x8(v2, v3));
        }
    }
}

void launch_hc_r_bf16_to_i8(
    int8_t* R_q, __half* R_sc, const __nv_bfloat16* R_bf16, uint32_t T, cudaStream_t stream)
{
    if (T == 0u || !R_q || !R_sc || !R_bf16) return;
    const uint32_t grid = std::min(T, 96u);
    const bool adapt = hc_ri8_adapt_env();
    const bool blk32 = hc_ri8_blk32_env();
    if (blk32) {
        if (adapt) hc_r_encode_i8_kernel<false, true,  true><<<grid, 512, 0, stream>>>(R_q, R_sc, R_bf16, T);
        else       hc_r_encode_i8_kernel<false, false, true><<<grid, 512, 0, stream>>>(R_q, R_sc, R_bf16, T);
    } else {
        if (adapt) hc_r_encode_i8_kernel<false, true,  false><<<grid, 512, 0, stream>>>(R_q, R_sc, R_bf16, T);
        else       hc_r_encode_i8_kernel<false, false, false><<<grid, 512, 0, stream>>>(R_q, R_sc, R_bf16, T);
    }
}

void launch_hc_r_i8_to_bf16(
    __nv_bfloat16* R_bf16, const int8_t* R_q, const __half* R_sc, uint32_t T, cudaStream_t stream)
{
    if (T == 0u || !R_bf16 || !R_q || !R_sc) return;
    const uint32_t grid = std::min(T, 96u);
    if (hc_ri8_blk32_env()) hc_r_decode_i8_kernel<false, true><<<grid, 512, 0, stream>>>(R_bf16, R_q, R_sc, T);
    else                    hc_r_decode_i8_kernel<false, false><<<grid, 512, 0, stream>>>(R_bf16, R_q, R_sc, T);
}

void launch_hc_r_f32_to_i8(
    int8_t* R_q, __half* R_sc, const float* R_f32, uint32_t T, cudaStream_t stream)
{
    if (T == 0u || !R_q || !R_sc || !R_f32) return;
    const uint32_t grid = std::min(T, 96u);
    const bool adapt = hc_ri8_adapt_env();
    const bool blk32 = hc_ri8_blk32_env();
    if (blk32) {
        if (adapt) hc_r_encode_i8_kernel<true, true,  true><<<grid, 512, 0, stream>>>(R_q, R_sc, R_f32, T);
        else       hc_r_encode_i8_kernel<true, false, true><<<grid, 512, 0, stream>>>(R_q, R_sc, R_f32, T);
    } else {
        if (adapt) hc_r_encode_i8_kernel<true, true,  false><<<grid, 512, 0, stream>>>(R_q, R_sc, R_f32, T);
        else       hc_r_encode_i8_kernel<true, false, false><<<grid, 512, 0, stream>>>(R_q, R_sc, R_f32, T);
    }
}

void launch_hc_r_i8_to_f32(
    float* R_f32, const int8_t* R_q, const __half* R_sc, uint32_t T, cudaStream_t stream)
{
    if (T == 0u || !R_f32 || !R_q || !R_sc) return;
    const uint32_t grid = std::min(T, 96u);
    if (hc_ri8_blk32_env()) hc_r_decode_i8_kernel<true, true><<<grid, 512, 0, stream>>>(R_f32, R_q, R_sc, T);
    else                    hc_r_decode_i8_kernel<true, false><<<grid, 512, 0, stream>>>(R_f32, R_q, R_sc, T);
}

/* S39B Compressed-R Grid-Stride Attn NQI v2 (1.125 B/e Block-16 Adaptive INT8/E3M4 or 1.0625 B/e Block-32).
 * Double-buffered s_blk[2]/s_ss[2]/s_mx[2]/s_inj[2], 3 barriers/tok, 1x blk load, STACK:0 LOCAL:0. */
template <bool ADAPT, bool BLK32>
static __global__ void __launch_bounds__(512, 2) hc_nqi_l2_fused_v2_r_i8_gs_kernel(
    int8_t* __restrict__ R_q,
    __half* __restrict__ R_sc,
    uint8_t* __restrict__ x_fp8,
    float* __restrict__ x_scales,
    float* __restrict__ inj_buf,
    const __nv_bfloat16* __restrict__ blk,
    const float* __restrict__ gamma,
    const __nv_bfloat16* __restrict__ inj_w,
    uint32_t T,
    float eps,
    const float* __restrict__ blk_w_scales,
    const float* __restrict__ blk_x_scales)
{
    const uint32_t tid   = threadIdx.x;
    const uint32_t s     = tid >> 7;
    const uint32_t ltid  = tid & 127u;
    const uint32_t sw    = ltid >> 5;
    const uint32_t warp  = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t col16 = ltid * 16u;

    const uint64_t ef_pol   = l2_evict_first_policy();
    const bool     blk_d128 = (((uintptr_t)blk & 127u) == 0u);

    __shared__ float4 s_blk[2][4][129];
    __shared__ float  s_ss[2][4][4];
    __shared__ float  s_mx[2][16];
    __shared__ float  s_inj[2][4][16];

    uint32_t buf = 0u;
    for (uint32_t t = blockIdx.x; t < T; t += gridDim.x) {
        const uint64_t r_base = ((uint64_t)t * 4u + s) * 2048ull;
        const uint4 rq = ld_evict_first_u4(R_q + r_base + col16, ef_pol);
        uint16_t sc_bits;
        if constexpr (BLK32) {
            uint32_t tmp = 0u;
            if ((ltid & 1u) == 0u) {
                tmp = (uint32_t)hc_ld_evict_first_u16(R_sc + ((uint64_t)t * 4u + s) * 64ull + (ltid >> 1), ef_pol);
            }
            sc_bits = (uint16_t)__shfl_sync(0xffffffffu, tmp, lane & ~1u);
        } else {
            sc_bits = hc_ld_evict_first_u16(R_sc + ((uint64_t)t * 4u + s) * 128ull + ltid, ef_pol);
        }

        {
            const uint2 sb = ld_evict_first_u2((const uint2*)blk + (uint64_t)t * 512ull + tid, ef_pol);
            if (blk_w_scales != nullptr) {
                const float xs = blk_x_scales ? __ldg(blk_x_scales + t) : 1.0f;
                const float* wsp = blk_w_scales;
                asm volatile("" : "+l"(wsp));
                const float4 ws = __ldg((const float4*)wsp + tid);
                s_blk[buf][tid & 3u][tid >> 2] = make_float4(
                    bf16x2_lo_f32(sb.x) * ws.x * xs, bf16x2_hi_f32(sb.x) * ws.y * xs,
                    bf16x2_lo_f32(sb.y) * ws.z * xs, bf16x2_hi_f32(sb.y) * ws.w * xs);
            } else {
                s_blk[buf][tid & 3u][tid >> 2] = make_float4(
                    bf16x2_lo_f32(sb.x), bf16x2_hi_f32(sb.x),
                    bf16x2_lo_f32(sb.y), bf16x2_hi_f32(sb.y));
            }
        }
        const float w_inj = 2.0f * hc_fast_sigmoid_tanh(inj_buf[(uint64_t)t * 4u + s] * 0.25f);
        __syncthreads();
        if (blk_d128 && tid < 32u) l2_discard_128b((const uint8_t*)blk + (uint64_t)t * 4096ull + (uint64_t)tid * 128ull);

        const float4 b0 = s_blk[buf][0][ltid], b1 = s_blk[buf][1][ltid], b2 = s_blk[buf][2][ltid], b3 = s_blk[buf][3][ltid];
        const float sc_in = __half2float(__ushort_as_half((uint16_t)(sc_bits & 0x7fffu)));
        float4 v0, v1, v2, v3;
        if constexpr (ADAPT) {
            if ((sc_bits & 0x8000u) != 0u) {
                v0 = hc_ri8_unpack_e3m4x4_fma(rq.x, sc_in, w_inj, b0);
                v1 = hc_ri8_unpack_e3m4x4_fma(rq.y, sc_in, w_inj, b1);
                v2 = hc_ri8_unpack_e3m4x4_fma(rq.z, sc_in, w_inj, b2);
                v3 = hc_ri8_unpack_e3m4x4_fma(rq.w, sc_in, w_inj, b3);
            } else {
                v0 = hc_ri8_unpack_i8x4_fma(rq.x, sc_in, w_inj, b0);
                v1 = hc_ri8_unpack_i8x4_fma(rq.y, sc_in, w_inj, b1);
                v2 = hc_ri8_unpack_i8x4_fma(rq.z, sc_in, w_inj, b2);
                v3 = hc_ri8_unpack_i8x4_fma(rq.w, sc_in, w_inj, b3);
            }
        } else {
            v0 = hc_ri8_unpack_i8x4_fma(rq.x, sc_in, w_inj, b0);
            v1 = hc_ri8_unpack_i8x4_fma(rq.y, sc_in, w_inj, b1);
            v2 = hc_ri8_unpack_i8x4_fma(rq.z, sc_in, w_inj, b2);
            v3 = hc_ri8_unpack_i8x4_fma(rq.w, sc_in, w_inj, b3);
        }

        /* Compute per-thread ss (reused for BOTH adaptive outlier detection and RMSNorm!) + amax. */
        float ss = fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v0.z, v0.z, v0.w * v0.w)));
        ss = fmaf(v1.x, v1.x, fmaf(v1.y, v1.y, fmaf(v1.z, v1.z, fmaf(v1.w, v1.w, ss))));
        ss = fmaf(v2.x, v2.x, fmaf(v2.y, v2.y, fmaf(v2.z, v2.z, fmaf(v2.w, v2.w, ss))));
        ss = fmaf(v3.x, v3.x, fmaf(v3.y, v3.y, fmaf(v3.z, v3.z, fmaf(v3.w, v3.w, ss))));

        float amax = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v2.x), fabsf(v2.y)), fmaxf(fabsf(v2.z), fabsf(v2.w))));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v3.x), fabsf(v3.y)), fmaxf(fabsf(v3.z), fabsf(v3.w))));

        float blk_ss = ss;
        if constexpr (BLK32) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            if constexpr (ADAPT) blk_ss += __shfl_xor_sync(0xffffffffu, blk_ss, 1);
        }

        uint16_t out_sc_bits;
        uint4 q_out;
        if constexpr (ADAPT) {
            if ((amax * amax > 0.68f * blk_ss) && (amax > 0.0f) && (amax <= 120000.0f)) {
                const __half sh = __float2half_rn(fminf(amax * (1.0f / 1.9375f), 65504.0f));
                const float sc_f = __half2float(sh);
                const float inv_sc = (sc_f > 0.0f) ? fast_rcp_f32(sc_f) : 0.0f;
                out_sc_bits = __half_as_ushort(sh) | 0x8000u;
                q_out = make_uint4(
                    hc_ri8_pack_e3m4x4(v0, inv_sc), hc_ri8_pack_e3m4x4(v1, inv_sc),
                    hc_ri8_pack_e3m4x4(v2, inv_sc), hc_ri8_pack_e3m4x4(v3, inv_sc));
            } else {
                const __half sh = __float2half_rn(fminf(amax * (1.0f / 127.0f), 65504.0f));
                const float sc_f = __half2float(sh);
                const float inv_sc = (sc_f > 0.0f) ? fast_rcp_f32(sc_f) : 0.0f;
                out_sc_bits = __half_as_ushort(sh) & 0x7fffu;
                q_out = make_uint4(
                    hc_ri8_pack_i8x4(v0, inv_sc), hc_ri8_pack_i8x4(v1, inv_sc),
                    hc_ri8_pack_i8x4(v2, inv_sc), hc_ri8_pack_i8x4(v3, inv_sc));
            }
        } else {
            const __half sh = __float2half_rn(fminf(amax * (1.0f / 127.0f), 65504.0f));
            const float sc_f = __half2float(sh);
            const float inv_sc = (sc_f > 0.0f) ? fast_rcp_f32(sc_f) : 0.0f;
            out_sc_bits = __half_as_ushort(sh) & 0x7fffu;
            q_out = make_uint4(
                hc_ri8_pack_i8x4(v0, inv_sc), hc_ri8_pack_i8x4(v1, inv_sc),
                hc_ri8_pack_i8x4(v2, inv_sc), hc_ri8_pack_i8x4(v3, inv_sc));
        }

        hc_st_evict_first_u4(R_q + r_base + col16, ef_pol, q_out);
        if constexpr (BLK32) {
            if ((ltid & 1u) == 0u) {
                hc_st_evict_first_u16(R_sc + ((uint64_t)t * 4u + s) * 64ull + (ltid >> 1), ef_pol, out_sc_bits);
            }
        } else {
            hc_st_evict_first_u16(R_sc + ((uint64_t)t * 4u + s) * 128ull + ltid, ef_pol, out_sc_bits);
        }

        ss = warp_sum(ss);
        if (lane == 0u) s_ss[buf][s][sw] = ss;
        __syncthreads();

        const float inv = rsqrtf((s_ss[buf][s][0] + s_ss[buf][s][1] + s_ss[buf][s][2] + s_ss[buf][s][3]) * (1.0f / 2048.0f) + eps);
        const float* gp = gamma;
        asm volatile("" : "+l"(gp));
        const float4* g4 = (const float4*)(gp + (uint64_t)s * 2048ull + col16);
        { const float4 gv = __ldg(g4 + 0u); v0 = make_float4(v0.x * inv * gv.x, v0.y * inv * gv.y, v0.z * inv * gv.z, v0.w * inv * gv.w); }
        { const float4 gv = __ldg(g4 + 1u); v1 = make_float4(v1.x * inv * gv.x, v1.y * inv * gv.y, v1.z * inv * gv.z, v1.w * inv * gv.w); }
        { const float4 gv = __ldg(g4 + 2u); v2 = make_float4(v2.x * inv * gv.x, v2.y * inv * gv.y, v2.z * inv * gv.z, v2.w * inv * gv.w); }
        { const float4 gv = __ldg(g4 + 3u); v3 = make_float4(v3.x * inv * gv.x, v3.y * inv * gv.y, v3.z * inv * gv.z, v3.w * inv * gv.w); }

        float mx = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v2.x), fabsf(v2.y)), fmaxf(fabsf(v2.z), fabsf(v2.w))));
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v3.x), fabsf(v3.y)), fmaxf(fabsf(v3.z), fabsf(v3.w))));
        mx = warp_max(mx);
        if (lane == 0u) s_mx[buf][warp] = mx;

        if (inj_w != nullptr) {
            const uint32_t k16_base = s * 2048u + col16;
            const uint4* wp0 = (const uint4*)(inj_w + 0ull * 8192ull + k16_base);
            const uint4* wp1 = (const uint4*)(inj_w + 1ull * 8192ull + k16_base);
            const uint4* wp2 = (const uint4*)(inj_w + 2ull * 8192ull + k16_base);
            const uint4* wp3 = (const uint4*)(inj_w + 3ull * 8192ull + k16_base);
            float d0 = bf16_oct_dot(__ldg(wp0 + 0u), v0, v1) + bf16_oct_dot(__ldg(wp0 + 1u), v2, v3);
            float d1 = bf16_oct_dot(__ldg(wp1 + 0u), v0, v1) + bf16_oct_dot(__ldg(wp1 + 1u), v2, v3);
            float d2 = bf16_oct_dot(__ldg(wp2 + 0u), v0, v1) + bf16_oct_dot(__ldg(wp2 + 1u), v2, v3);
            float d3 = bf16_oct_dot(__ldg(wp3 + 0u), v0, v1) + bf16_oct_dot(__ldg(wp3 + 1u), v2, v3);
            d0 = warp_sum(d0); d1 = warp_sum(d1); d2 = warp_sum(d2); d3 = warp_sum(d3);
            if (lane == 0u) {
                s_inj[buf][0][warp] = d0; s_inj[buf][1][warp] = d1; s_inj[buf][2][warp] = d2; s_inj[buf][3][warp] = d3;
            }
        }
        __syncthreads();

        if (inj_w != nullptr && tid < 4u) {
            float sum = 0.0f;
            #pragma unroll
            for (uint32_t w = 0u; w < 16u; ++w) sum += s_inj[buf][tid][w];
            inj_buf[(uint64_t)t * 4u + tid] = sum;
        }
        float bmx = s_mx[buf][lane & 15u];
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) bmx = fmaxf(bmx, __shfl_xor_sync(0xffffffffu, bmx, off));
        const float sc = bmx * (1.0f / 448.0f), safe_sc = (sc > 1e-30f) ? sc : 1.0f;
        if (tid == 0u) x_scales[t] = safe_sc;
        const float inv_s = fast_rcp_f32(safe_sc);
        const uint64_t el_pol = hc_l2_evict_last_policy();
        hc_st_evict_last_u4(((uint4*)(x_fp8 + (uint64_t)t * 8192ull)) + (s * 128u + ltid), el_pol, make_uint4(
            dev_float4_to_e4m3x4_rn(make_float4(v0.x * inv_s, v0.y * inv_s, v0.z * inv_s, v0.w * inv_s)),
            dev_float4_to_e4m3x4_rn(make_float4(v1.x * inv_s, v1.y * inv_s, v1.z * inv_s, v1.w * inv_s)),
            dev_float4_to_e4m3x4_rn(make_float4(v2.x * inv_s, v2.y * inv_s, v2.z * inv_s, v2.w * inv_s)),
            dev_float4_to_e4m3x4_rn(make_float4(v3.x * inv_s, v3.y * inv_s, v3.z * inv_s, v3.w * inv_s))));
        buf ^= 1u;
    }
}

/* Sprint 42C: Compressed-R Attn NQI v4 (8 KiB BF16 s_blk + MaxL1 + per-stream bar.sync + R_q/R_sc/blk[t_next] prefetch).
 * Drops SMEM from 18.3 KiB -> 9.98 KiB (-45% SMEM -> more L1 + co-resident headroom), 100% bit-exact, STACK:0 LOCAL:0! */
static inline bool hc_ri8_nqi_v4_env() {
    static const bool val = []() -> bool {
        const char* v = std::getenv("SPARKLES_HC_RI8_NQI_V4");
        if (!v || v[0] == '\0') return false; /* opt-in until A-B-B-A proven! */
        return std::strcmp(v, "0") != 0 && std::strcmp(v, "false") != 0 && std::strcmp(v, "off") != 0;
    }();
    return val;
}

template <bool ADAPT, bool BLK32, bool HAS_INJ_W>
static __global__ void __launch_bounds__(512, 2) hc_nqi_l2_fused_v4_r_i8_gs_kernel(
    int8_t* __restrict__ R_q,
    __half* __restrict__ R_sc,
    uint8_t* __restrict__ x_fp8,
    float* __restrict__ x_scales,
    float* __restrict__ inj_buf,
    const __nv_bfloat16* __restrict__ blk,
    const float* __restrict__ gamma,
    const __nv_bfloat16* __restrict__ inj_w,
    uint32_t T,
    float eps)
{
    const uint32_t tid   = threadIdx.x;
    const uint32_t s     = tid >> 7;
    const uint32_t ltid  = tid & 127u;
    const uint32_t sw    = ltid >> 5;
    const uint32_t warp  = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t col16 = ltid * 16u;

    const uint64_t ef_pol   = l2_evict_first_policy();
    const uint64_t el_pol   = hc_l2_evict_last_policy();
    const bool     blk_d128 = (((uintptr_t)blk & 127u) == 0u);

    __shared__ alignas(16) uint4 s_blk[2][256]; /* 8,192 B (vs 16,512 B float4!) */
    __shared__ float s_ss[2][4][4];
    __shared__ float s_mx[2][16];
    __shared__ float s_inj[2][4][16];

    auto load_sc = [&](uint32_t tok) -> uint16_t {
        if constexpr (BLK32) {
            uint32_t tmp = 0u;
            if ((ltid & 1u) == 0u) {
                tmp = (uint32_t)hc_ld_evict_first_u16(R_sc + ((uint64_t)tok * 4u + s) * 64ull + (ltid >> 1), ef_pol);
            }
            return (uint16_t)__shfl_sync(0xffffffffu, tmp, lane & ~1u);
        } else {
            return hc_ld_evict_first_u16(R_sc + ((uint64_t)tok * 4u + s) * 128ull + ltid, ef_pol);
        }
    };

    uint4 cur_rq{};
    uint16_t cur_sc_bits = 0u;
    if (blockIdx.x < T) {
        const uint64_t r0 = ((uint64_t)blockIdx.x * 4u + s) * 2048ull + col16;
        cur_rq = ld_evict_first_u4(R_q + r0, ef_pol);
        cur_sc_bits = load_sc(blockIdx.x);
        if (tid < 256u) {
            cp_async_cg_16_hint(&s_blk[0][tid], blk + (uint64_t)blockIdx.x * 2048ull + (uint64_t)tid * 8ull, 16, ef_pol);
        }
        cp_async_commit();
    }

    uint32_t buf = 0u;
    for (uint32_t t = blockIdx.x; t < T; t += gridDim.x) {
        const uint64_t r_base = ((uint64_t)t * 4u + s) * 2048ull;
        const float w_inj = 2.0f * hc_fast_sigmoid_tanh(inj_buf[(uint64_t)t * 4u + s] * 0.25f);

        cp_async_wait_all();
        __syncthreads();

        const uint4 bk0 = s_blk[buf][ltid * 2u + 0u];
        const uint4 bk1 = s_blk[buf][ltid * 2u + 1u];

        const uint32_t t_next = t + gridDim.x;
        if (t_next < T) {
            if (tid < 256u) {
                cp_async_cg_16_hint(&s_blk[buf ^ 1u][tid], blk + (uint64_t)t_next * 2048ull + (uint64_t)tid * 8ull, 16, ef_pol);
            }
            cp_async_commit();
        }
        if (blk_d128 && tid < 32u) {
            l2_discard_128b((const uint8_t*)blk + (uint64_t)t * 4096ull + (uint64_t)tid * 128ull);
        }

        const float4 b0 = make_float4(bf16x2_lo_f32(bk0.x), bf16x2_hi_f32(bk0.x), bf16x2_lo_f32(bk0.y), bf16x2_hi_f32(bk0.y));
        const float4 b1 = make_float4(bf16x2_lo_f32(bk0.z), bf16x2_hi_f32(bk0.z), bf16x2_lo_f32(bk0.w), bf16x2_hi_f32(bk0.w));
        const float4 b2 = make_float4(bf16x2_lo_f32(bk1.x), bf16x2_hi_f32(bk1.x), bf16x2_lo_f32(bk1.y), bf16x2_hi_f32(bk1.y));
        const float4 b3 = make_float4(bf16x2_lo_f32(bk1.z), bf16x2_hi_f32(bk1.z), bf16x2_lo_f32(bk1.w), bf16x2_hi_f32(bk1.w));

        const float sc_in = __half2float(__ushort_as_half((uint16_t)(cur_sc_bits & 0x7fffu)));
        float4 v0, v1, v2, v3;
        if constexpr (ADAPT) {
            if ((cur_sc_bits & 0x8000u) != 0u) {
                v0 = hc_ri8_unpack_e3m4x4_fma(cur_rq.x, sc_in, w_inj, b0);
                v1 = hc_ri8_unpack_e3m4x4_fma(cur_rq.y, sc_in, w_inj, b1);
                v2 = hc_ri8_unpack_e3m4x4_fma(cur_rq.z, sc_in, w_inj, b2);
                v3 = hc_ri8_unpack_e3m4x4_fma(cur_rq.w, sc_in, w_inj, b3);
            } else {
                v0 = hc_ri8_unpack_i8x4_fma(cur_rq.x, sc_in, w_inj, b0);
                v1 = hc_ri8_unpack_i8x4_fma(cur_rq.y, sc_in, w_inj, b1);
                v2 = hc_ri8_unpack_i8x4_fma(cur_rq.z, sc_in, w_inj, b2);
                v3 = hc_ri8_unpack_i8x4_fma(cur_rq.w, sc_in, w_inj, b3);
            }
        } else {
            v0 = hc_ri8_unpack_i8x4_fma(cur_rq.x, sc_in, w_inj, b0);
            v1 = hc_ri8_unpack_i8x4_fma(cur_rq.y, sc_in, w_inj, b1);
            v2 = hc_ri8_unpack_i8x4_fma(cur_rq.z, sc_in, w_inj, b2);
            v3 = hc_ri8_unpack_i8x4_fma(cur_rq.w, sc_in, w_inj, b3);
        }

        /* cur_rq/cur_sc_bits are now DEAD: prefetch R_q/R_sc[t_next] RIGHT NOW! */
        if (t_next < T) {
            cur_rq = ld_evict_first_u4(R_q + ((uint64_t)t_next * 4u + s) * 2048ull + col16, ef_pol);
            cur_sc_bits = load_sc(t_next);
        }

        float ss = fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v0.z, v0.z, v0.w * v0.w)));
        ss = fmaf(v1.x, v1.x, fmaf(v1.y, v1.y, fmaf(v1.z, v1.z, fmaf(v1.w, v1.w, ss))));
        ss = fmaf(v2.x, v2.x, fmaf(v2.y, v2.y, fmaf(v2.z, v2.z, fmaf(v2.w, v2.w, ss))));
        ss = fmaf(v3.x, v3.x, fmaf(v3.y, v3.y, fmaf(v3.z, v3.z, fmaf(v3.w, v3.w, ss))));

        float amax = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v2.x), fabsf(v2.y)), fmaxf(fabsf(v2.z), fabsf(v2.w))));
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v3.x), fabsf(v3.y)), fmaxf(fabsf(v3.z), fabsf(v3.w))));

        float blk_ss = ss;
        if constexpr (BLK32) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            if constexpr (ADAPT) blk_ss += __shfl_xor_sync(0xffffffffu, blk_ss, 1);
        }

        uint16_t out_sc_bits;
        uint4 q_out;
        if constexpr (ADAPT) {
            if ((amax * amax > 0.68f * blk_ss) && (amax > 0.0f) && (amax <= 120000.0f)) {
                const __half sh = __float2half_rn(fminf(amax * (1.0f / 1.9375f), 65504.0f));
                const float sc_f = __half2float(sh);
                const float inv_sc = (sc_f > 0.0f) ? fast_rcp_f32(sc_f) : 0.0f;
                out_sc_bits = __half_as_ushort(sh) | 0x8000u;
                q_out = make_uint4(
                    hc_ri8_pack_e3m4x4(v0, inv_sc), hc_ri8_pack_e3m4x4(v1, inv_sc),
                    hc_ri8_pack_e3m4x4(v2, inv_sc), hc_ri8_pack_e3m4x4(v3, inv_sc));
            } else {
                const __half sh = __float2half_rn(fminf(amax * (1.0f / 127.0f), 65504.0f));
                const float sc_f = __half2float(sh);
                const float inv_sc = (sc_f > 0.0f) ? fast_rcp_f32(sc_f) : 0.0f;
                out_sc_bits = __half_as_ushort(sh) & 0x7fffu;
                q_out = make_uint4(
                    hc_ri8_pack_i8x4(v0, inv_sc), hc_ri8_pack_i8x4(v1, inv_sc),
                    hc_ri8_pack_i8x4(v2, inv_sc), hc_ri8_pack_i8x4(v3, inv_sc));
            }
        } else {
            const __half sh = __float2half_rn(fminf(amax * (1.0f / 127.0f), 65504.0f));
            const float sc_f = __half2float(sh);
            const float inv_sc = (sc_f > 0.0f) ? fast_rcp_f32(sc_f) : 0.0f;
            out_sc_bits = __half_as_ushort(sh) & 0x7fffu;
            q_out = make_uint4(
                hc_ri8_pack_i8x4(v0, inv_sc), hc_ri8_pack_i8x4(v1, inv_sc),
                hc_ri8_pack_i8x4(v2, inv_sc), hc_ri8_pack_i8x4(v3, inv_sc));
        }

        hc_st_evict_first_u4(R_q + r_base + col16, ef_pol, q_out);
        if constexpr (BLK32) {
            if ((ltid & 1u) == 0u) {
                hc_st_evict_first_u16(R_sc + ((uint64_t)t * 4u + s) * 64ull + (ltid >> 1), ef_pol, out_sc_bits);
            }
        } else {
            hc_st_evict_first_u16(R_sc + ((uint64_t)t * 4u + s) * 128ull + ltid, ef_pol, out_sc_bits);
        }

        ss = warp_sum(ss);
        if (lane == 0u) s_ss[buf][s][sw] = ss;
        asm volatile("bar.sync %0, 128;" :: "r"(s + 1u) : "memory");

        const float inv = rsqrtf((s_ss[buf][s][0] + s_ss[buf][s][1] + s_ss[buf][s][2] + s_ss[buf][s][3]) * (1.0f / 2048.0f) + eps);
        const float* gp = gamma;
        asm volatile("" : "+l"(gp));
        const float4* g4 = (const float4*)(gp + (uint64_t)s * 2048ull + col16);
        { const float4 gv = __ldg(g4 + 0u); v0 = make_float4(v0.x * inv * gv.x, v0.y * inv * gv.y, v0.z * inv * gv.z, v0.w * inv * gv.w); }
        { const float4 gv = __ldg(g4 + 1u); v1 = make_float4(v1.x * inv * gv.x, v1.y * inv * gv.y, v1.z * inv * gv.z, v1.w * inv * gv.w); }
        { const float4 gv = __ldg(g4 + 2u); v2 = make_float4(v2.x * inv * gv.x, v2.y * inv * gv.y, v2.z * inv * gv.z, v2.w * inv * gv.w); }
        { const float4 gv = __ldg(g4 + 3u); v3 = make_float4(v3.x * inv * gv.x, v3.y * inv * gv.y, v3.z * inv * gv.z, v3.w * inv * gv.w); }

        float mx = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v2.x), fabsf(v2.y)), fmaxf(fabsf(v2.z), fabsf(v2.w))));
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v3.x), fabsf(v3.y)), fmaxf(fabsf(v3.z), fabsf(v3.w))));
        mx = warp_max(mx);
        if (lane == 0u) s_mx[buf][warp] = mx;

        if constexpr (HAS_INJ_W) {
            const uint32_t k16_base = s * 2048u + col16;
            const uint4* wp0 = (const uint4*)(inj_w + 0ull * 8192ull + k16_base);
            const uint4* wp1 = (const uint4*)(inj_w + 1ull * 8192ull + k16_base);
            const uint4* wp2 = (const uint4*)(inj_w + 2ull * 8192ull + k16_base);
            const uint4* wp3 = (const uint4*)(inj_w + 3ull * 8192ull + k16_base);
            float d0 = bf16_oct_dot(__ldg(wp0 + 0u), v0, v1) + bf16_oct_dot(__ldg(wp0 + 1u), v2, v3);
            float d1 = bf16_oct_dot(__ldg(wp1 + 0u), v0, v1) + bf16_oct_dot(__ldg(wp1 + 1u), v2, v3);
            float d2 = bf16_oct_dot(__ldg(wp2 + 0u), v0, v1) + bf16_oct_dot(__ldg(wp2 + 1u), v2, v3);
            float d3 = bf16_oct_dot(__ldg(wp3 + 0u), v0, v1) + bf16_oct_dot(__ldg(wp3 + 1u), v2, v3);
            d0 = warp_sum(d0); d1 = warp_sum(d1); d2 = warp_sum(d2); d3 = warp_sum(d3);
            if (lane == 0u) {
                s_inj[buf][0][warp] = d0; s_inj[buf][1][warp] = d1; s_inj[buf][2][warp] = d2; s_inj[buf][3][warp] = d3;
            }
        }
        __syncthreads();

        if constexpr (HAS_INJ_W) {
            if (tid < 4u) {
                float sum = 0.0f;
                #pragma unroll
                for (uint32_t w = 0u; w < 16u; ++w) sum += s_inj[buf][tid][w];
                inj_buf[(uint64_t)t * 4u + tid] = sum;
            }
        }
        float bmx = s_mx[buf][lane & 15u];
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) bmx = fmaxf(bmx, __shfl_xor_sync(0xffffffffu, bmx, off));
        const float sc = bmx * (1.0f / 448.0f), safe_sc = (sc > 1e-30f) ? sc : 1.0f;
        if (tid == 0u) x_scales[t] = safe_sc;
        const float inv_s = fast_rcp_f32(safe_sc);
        hc_st_evict_last_u4(((uint4*)(x_fp8 + (uint64_t)t * 8192ull)) + (s * 128u + ltid), el_pol, make_uint4(
            dev_float4_to_e4m3x4_rn(make_float4(v0.x * inv_s, v0.y * inv_s, v0.z * inv_s, v0.w * inv_s)),
            dev_float4_to_e4m3x4_rn(make_float4(v1.x * inv_s, v1.y * inv_s, v1.z * inv_s, v1.w * inv_s)),
            dev_float4_to_e4m3x4_rn(make_float4(v2.x * inv_s, v2.y * inv_s, v2.z * inv_s, v2.w * inv_s)),
            dev_float4_to_e4m3x4_rn(make_float4(v3.x * inv_s, v3.y * inv_s, v3.z * inv_s, v3.w * inv_s))));
        buf ^= 1u;
    }
}
bool launch_hc_mix_l2_fused_prefill_ri8(
    int8_t*              R_q,
    __half*              R_sc,
    float*               d_inj,
    const __nv_bfloat16* blk_bf16,
    const float*         blk_w_scales,
    const float*         blk_x_scales,
    const float*         hc_norm_gamma,
    const __nv_bfloat16* hc_inject_w,
    const uint8_t*       hc_down_w,
    const float*         hc_down_w_scales,
    const uint8_t*       hc_up_w,
    const float*         hc_up_w_scales,
    __nv_bfloat16*       dst_mixed_bf16,
    uint8_t*             dst_mixed_fp8,
    float*               dst_mixed_fp8_sc,
    const __nv_bfloat16* sh_gate_w,
    float*               dst_sh_gate_logit,
    void*                d_scratch,
    size_t               scratch_bytes,
    uint32_t             T,
    uint32_t             E,
    uint32_t             rank,
    uint32_t             hc,
    float                eps,
    cudaStream_t         stream,
    uint32_t             Tp)
{
    if (T == 0u || E != 2048u || rank != 256u || hc != 4u) return false;
    if (!R_q || !R_sc || !d_inj || !blk_bf16 || !hc_norm_gamma ||
        !hc_down_w || !hc_down_w_scales || !hc_up_w || !hc_up_w_scales || !d_scratch) {
        return false;
    }
    if (dst_mixed_fp8 != nullptr && dst_mixed_fp8_sc == nullptr) return false;
    if (sh_gate_w != nullptr && dst_sh_gate_logit == nullptr) return false;
    if (!dst_mixed_bf16 && !dst_mixed_fp8 && !sh_gate_w) return false;
    const uint32_t strip_t  = hc_ri8_strip_t_env(T, scratch_bytes);
    const uint32_t split_k  = (strip_t >= 1024u) ? 2u : ((strip_t >= 512u) ? 4u : kHcFusedSplitK);
    const bool     single_s = hc_fused_single_stream_env();
    const size_t   need_sc  = single_s ? (hc_mix_l2_fused_scratch_bytes(strip_t, split_k) >> 1)
                                       : hc_mix_l2_fused_scratch_bytes(strip_t, split_k);
    if (scratch_bytes < need_sc) return false;
    if ((((uintptr_t)hc_down_w & 15u) != 0u) || (((uintptr_t)hc_up_w & 15u) != 0u)) return false;
    if (Tp < T) Tp = T;

    uintptr_t cur = ((uintptr_t)d_scratch + 255ull) & ~255ull;
    auto alloc_buf = [&](size_t bytes) -> uint8_t* {
        uint8_t* p = reinterpret_cast<uint8_t*>(cur);
        cur += hc_align256(bytes);
        return p;
    };
    const int  n_bufs    = single_s ? 1 : 2;
    const bool shared_tc = single_s || hc_shared_tc_buf_env();
    uint8_t*       x_fp8[2]  = {};
    float*         x_sc[2]   = {};
    uint8_t*       lo_fp8[2] = {};
    float*         lo_sc[2]  = {};
    float*         part[2]   = {};
    __nv_bfloat16* tmp_bf[2] = {};
    for (int b = 0; b < n_bufs; ++b) {
        x_fp8[b] = alloc_buf((size_t)strip_t * 8192ull);
        x_sc[b]  = (float*)alloc_buf((size_t)strip_t * sizeof(float));
        if (b == 0 || !shared_tc) {
            lo_fp8[b] = alloc_buf((size_t)strip_t * 256ull);
            lo_sc[b]  = (float*)alloc_buf((size_t)strip_t * sizeof(float));
            part[b]   = (float*)alloc_buf((size_t)split_k * (size_t)strip_t * 256ull * sizeof(float));
            tmp_bf[b] = (__nv_bfloat16*)alloc_buf((size_t)strip_t * 2048ull * sizeof(__nv_bfloat16));
        } else {
            lo_fp8[b] = lo_fp8[0];
            lo_sc[b]  = lo_sc[0];
            part[b]   = part[0];
            tmp_bf[b] = tmp_bf[0];
        }
    }

    const uint32_t edge_t = hc_taper_edge_env();
    uint32_t strip_t0[64], strip_cnt[64], strip_tp[64];
    uint32_t n_strips = 0u;
    if (edge_t > 0u && T >= edge_t * 2u + strip_t && (T / strip_t + 4u) <= 64u) {
        uint32_t rem_hi = T;
        strip_t0[n_strips]  = rem_hi - edge_t;
        strip_cnt[n_strips] = edge_t;
        strip_tp[n_strips]  = Tp - strip_t0[n_strips];
        rem_hi -= edge_t;
        ++n_strips;
        while (rem_hi > edge_t) {
            const uint32_t avail = rem_hi - edge_t;
            const uint32_t c = (avail > strip_t) ? strip_t : avail;
            rem_hi -= c;
            strip_t0[n_strips]  = rem_hi;
            strip_cnt[n_strips] = c;
            strip_tp[n_strips]  = c;
            ++n_strips;
        }
        strip_t0[n_strips]  = 0u;
        strip_cnt[n_strips] = edge_t;
        strip_tp[n_strips]  = edge_t;
        ++n_strips;
    } else {
        const uint32_t ns = (T + strip_t - 1u) / strip_t;
        if (ns <= 64u) {
            for (uint32_t si = 0u; si < ns; ++si) {
                const uint32_t idx = ns - 1u - si;
                const uint32_t t0  = idx * strip_t;
                const uint32_t cnt = std::min(strip_t, T - t0);
                strip_t0[si]  = t0;
                strip_cnt[si] = cnt;
                strip_tp[si]  = (idx == ns - 1u) ? (Tp - t0) : cnt;
            }
        }
        n_strips = ns;
    }

    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    const bool capturing = (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess) &&
                           (cap_status != cudaStreamCaptureStatusNone);
    const bool allow_graph_overlap = hc_fused_graph_overlap_env();
    const bool adapt = hc_ri8_adapt_env();
    const bool blk32 = hc_ri8_blk32_env();
    const bool use_ri8_v4 = hc_ri8_nqi_v4_env() && (blk_w_scales == nullptr) && (((uintptr_t)blk_bf16 & 15u) == 0u);
    /* Keep default/MaxShared carveout on v4_r_i8 so 48 KiB DN=11 & 40 KiB UP=5 co-reside freely on the same SM! */
    const uint64_t sc_stride_tok = blk32 ? 256ull : 512ull;

    auto launch_nqi_strip = [&](uint32_t grid, uint32_t t0, uint32_t cnt, uint32_t b, cudaStream_t s) {
        int8_t* rq_off = R_q  + (uint64_t)t0 * 8192ull;
        __half* rs_off = R_sc + (uint64_t)t0 * sc_stride_tok;
        const float* bx_off = blk_x_scales ? (blk_x_scales + t0) : nullptr;
        if (use_ri8_v4) {
            if (blk32) {
                if (adapt) {
                    if (hc_inject_w) hc_nqi_l2_fused_v4_r_i8_gs_kernel<true, true, true><<<grid, 512, 0, s>>>(rq_off, rs_off, x_fp8[b], x_sc[b], d_inj + (uint64_t)t0 * 4ull, blk_bf16 + (uint64_t)t0 * 2048ull, hc_norm_gamma, hc_inject_w, cnt, eps);
                    else             hc_nqi_l2_fused_v4_r_i8_gs_kernel<true, true, false><<<grid, 512, 0, s>>>(rq_off, rs_off, x_fp8[b], x_sc[b], d_inj + (uint64_t)t0 * 4ull, blk_bf16 + (uint64_t)t0 * 2048ull, hc_norm_gamma, nullptr, cnt, eps);
                } else {
                    if (hc_inject_w) hc_nqi_l2_fused_v4_r_i8_gs_kernel<false, true, true><<<grid, 512, 0, s>>>(rq_off, rs_off, x_fp8[b], x_sc[b], d_inj + (uint64_t)t0 * 4ull, blk_bf16 + (uint64_t)t0 * 2048ull, hc_norm_gamma, hc_inject_w, cnt, eps);
                    else             hc_nqi_l2_fused_v4_r_i8_gs_kernel<false, true, false><<<grid, 512, 0, s>>>(rq_off, rs_off, x_fp8[b], x_sc[b], d_inj + (uint64_t)t0 * 4ull, blk_bf16 + (uint64_t)t0 * 2048ull, hc_norm_gamma, nullptr, cnt, eps);
                }
            } else {
                if (adapt) {
                    if (hc_inject_w) hc_nqi_l2_fused_v4_r_i8_gs_kernel<true, false, true><<<grid, 512, 0, s>>>(rq_off, rs_off, x_fp8[b], x_sc[b], d_inj + (uint64_t)t0 * 4ull, blk_bf16 + (uint64_t)t0 * 2048ull, hc_norm_gamma, hc_inject_w, cnt, eps);
                    else             hc_nqi_l2_fused_v4_r_i8_gs_kernel<true, false, false><<<grid, 512, 0, s>>>(rq_off, rs_off, x_fp8[b], x_sc[b], d_inj + (uint64_t)t0 * 4ull, blk_bf16 + (uint64_t)t0 * 2048ull, hc_norm_gamma, nullptr, cnt, eps);
                } else {
                    if (hc_inject_w) hc_nqi_l2_fused_v4_r_i8_gs_kernel<false, false, true><<<grid, 512, 0, s>>>(rq_off, rs_off, x_fp8[b], x_sc[b], d_inj + (uint64_t)t0 * 4ull, blk_bf16 + (uint64_t)t0 * 2048ull, hc_norm_gamma, hc_inject_w, cnt, eps);
                    else             hc_nqi_l2_fused_v4_r_i8_gs_kernel<false, false, false><<<grid, 512, 0, s>>>(rq_off, rs_off, x_fp8[b], x_sc[b], d_inj + (uint64_t)t0 * 4ull, blk_bf16 + (uint64_t)t0 * 2048ull, hc_norm_gamma, nullptr, cnt, eps);
                }
            }
            return;
        }
        if (blk32) {
            if (adapt) {
                hc_nqi_l2_fused_v2_r_i8_gs_kernel<true, true><<<grid, 512, 0, s>>>(
                    rq_off, rs_off, x_fp8[b], x_sc[b], d_inj + (uint64_t)t0 * 4ull,
                    blk_bf16 + (uint64_t)t0 * 2048ull, hc_norm_gamma, hc_inject_w, cnt, eps,
                    blk_w_scales, bx_off);
            } else {
                hc_nqi_l2_fused_v2_r_i8_gs_kernel<false, true><<<grid, 512, 0, s>>>(
                    rq_off, rs_off, x_fp8[b], x_sc[b], d_inj + (uint64_t)t0 * 4ull,
                    blk_bf16 + (uint64_t)t0 * 2048ull, hc_norm_gamma, hc_inject_w, cnt, eps,
                    blk_w_scales, bx_off);
            }
        } else {
            if (adapt) {
                hc_nqi_l2_fused_v2_r_i8_gs_kernel<true, false><<<grid, 512, 0, s>>>(
                    rq_off, rs_off, x_fp8[b], x_sc[b], d_inj + (uint64_t)t0 * 4ull,
                    blk_bf16 + (uint64_t)t0 * 2048ull, hc_norm_gamma, hc_inject_w, cnt, eps,
                    blk_w_scales, bx_off);
            } else {
                hc_nqi_l2_fused_v2_r_i8_gs_kernel<false, false><<<grid, 512, 0, s>>>(
                    rq_off, rs_off, x_fp8[b], x_sc[b], d_inj + (uint64_t)t0 * 4ull,
                    blk_bf16 + (uint64_t)t0 * 2048ull, hc_norm_gamma, hc_inject_w, cnt, eps,
                    blk_w_scales, bx_off);
            }
        }
    };

    if (n_strips <= 1u || single_s || (capturing && !allow_graph_overlap)) {
        for (uint32_t si = 0u; si < n_strips; ++si) {
            const uint32_t idx = n_strips - 1u - si;
            const uint32_t t0  = idx * strip_t;
            const uint32_t cnt = std::min(strip_t, T - t0);
            const uint32_t cnt_tp = (idx == n_strips - 1u) ? (Tp - t0) : cnt;
            launch_nqi_strip(cnt, t0, cnt, 0u, stream);
            if (!launch_hc_down_act_quant_prefill_fp8_tc(
                    lo_fp8[0], lo_sc[0], part[0], x_fp8[0], x_sc[0],
                    hc_down_w, hc_down_w_scales, cnt, 8192u, 256u, 4u, stream, split_k, 0u, 0u)) {
                return false;
            }
            if (!launch_hc_up_post_prefill_fp8_tc_gs(
                    lo_fp8[0], lo_sc[0], hc_up_w, hc_up_w_scales, x_fp8[0], x_sc[0],
                    dst_mixed_bf16 ? (dst_mixed_bf16 + (uint64_t)t0 * 2048ull) : nullptr,
                    dst_mixed_fp8  ? (dst_mixed_fp8  + (uint64_t)t0 * 2048ull) : nullptr,
                    dst_mixed_fp8_sc ? (dst_mixed_fp8_sc + t0) : nullptr,
                    sh_gate_w, dst_sh_gate_logit ? (dst_sh_gate_logit + t0) : nullptr,
                    tmp_bf[0], cnt, cnt_tp, 2048u, 256u, 4u, stream, 0u, 0u, true, true)) {
                return false;
            }
        }
        return cudaGetLastError() == cudaSuccess;
    }

    int cur_dev = 0;
    if (cudaGetDevice(&cur_dev) != cudaSuccess) return false;
    HcOverlapPool& pool = get_hc_overlap_pool();
    std::lock_guard<std::mutex> lk(pool.mu);
    {
        cudaStreamCaptureMode cap_mode = cudaStreamCaptureModeRelaxed;
        const bool swapped = capturing && (cudaThreadExchangeStreamCaptureMode(&cap_mode) == cudaSuccess);
        const bool ensured = pool.ensure(cur_dev);
        if (swapped) cudaThreadExchangeStreamCaptureMode(&cap_mode);
        if (!ensured) return false;
    }

    const uint32_t dram_ctas = hc_ri8_dram_ctas_env();
    const uint32_t tc_ctas   = hc_ri8_tc_ctas_env();
    const uint32_t post_ctas = hc_ri8_post_ctas_env(tc_ctas);
    const bool     uncap_bnd = hc_boundary_uncap_env();
    const bool     hi_dram   = hc_high_prio_dram_env();
    cudaStream_t   s_dram_use = hi_dram ? pool.s_dram : stream;

    if (hi_dram) {
        if (cudaEventRecord(pool.ev_entry, stream) != cudaSuccess) return false;
        if (cudaStreamWaitEvent(s_dram_use, pool.ev_entry, 0) != cudaSuccess) return false;
    }

    for (uint32_t si = 0u; si < n_strips; ++si) {
        const uint32_t b      = si & 1u;
        const uint32_t idx    = n_strips - 1u - si;
        const uint32_t t0     = (n_strips <= 64u) ? strip_t0[si]  : (idx * strip_t);
        const uint32_t cnt    = (n_strips <= 64u) ? strip_cnt[si] : std::min(strip_t, T - t0);
        const uint32_t cnt_tp = (n_strips <= 64u) ? strip_tp[si]  : ((idx == n_strips - 1u) ? (Tp - t0) : cnt);

        if (si >= 2u) {
            if (cudaStreamWaitEvent(s_dram_use, pool.ev_done[b], 0) != cudaSuccess) return false;
        }
        const uint32_t g_dram = (uncap_bnd && si == 0u) ? std::min(96u, cnt) : std::min(dram_ctas, cnt);
        launch_nqi_strip(g_dram, t0, cnt, b, s_dram_use);
        if (cudaEventRecord(pool.ev_ready[b], s_dram_use) != cudaSuccess) return false;

        if (cudaStreamWaitEvent(pool.s_tc, pool.ev_ready[b], 0) != cudaSuccess) return false;
        const bool last_strip = (si + 1u == n_strips);
        const uint32_t cur_tc_ctas   = (uncap_bnd && last_strip) ? 0u : tc_ctas;
        const uint32_t cur_post_ctas = (uncap_bnd && last_strip) ? 0u : post_ctas;
        if (!launch_hc_down_act_quant_prefill_fp8_tc(
                lo_fp8[b], lo_sc[b], part[b], x_fp8[b], x_sc[b],
                hc_down_w, hc_down_w_scales, cnt, 8192u, 256u, 4u, pool.s_tc,
                split_k, cur_tc_ctas, cur_post_ctas)) {
            return false;
        }
        if (!launch_hc_up_post_prefill_fp8_tc_gs(
                lo_fp8[b], lo_sc[b], hc_up_w, hc_up_w_scales, x_fp8[b], x_sc[b],
                dst_mixed_bf16 ? (dst_mixed_bf16 + (uint64_t)t0 * 2048ull) : nullptr,
                dst_mixed_fp8  ? (dst_mixed_fp8  + (uint64_t)t0 * 2048ull) : nullptr,
                dst_mixed_fp8_sc ? (dst_mixed_fp8_sc + t0) : nullptr,
                sh_gate_w, dst_sh_gate_logit ? (dst_sh_gate_logit + t0) : nullptr,
                tmp_bf[b], cnt, cnt_tp, 2048u, 256u, 4u, pool.s_tc,
                cur_tc_ctas, cur_post_ctas, true, true)) {
            return false;
        }
        if (cudaEventRecord(pool.ev_done[b], pool.s_tc) != cudaSuccess) return false;
    }

    if (cudaStreamWaitEvent(stream, pool.ev_done[(n_strips - 1u) & 1u], 0) != cudaSuccess) return false;
    return cudaGetLastError() == cudaSuccess;
}

} /* namespace qwen4 */
