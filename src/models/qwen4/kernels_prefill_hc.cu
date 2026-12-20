/*
 * Hyper-Connections (HC), Prefill Quantizers/Epilogues, Token Embeddings, MTP, and Utilities.
 */
#include "qwen4_common.cuh"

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
static __device__ __forceinline__ void hc_st_cs_u4(void* ptr, uint4 v) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};" :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}

static __device__ __forceinline__ void hc_st_cs_f4(void* ptr, float4 v) {
    asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w));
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

    const float w_inj = (BLK_MODE > 0) ? (2.0f * fast_sigmoid_f32(inj_buf[(uint64_t)t * 4u + s] * 0.25f)) : 0.0f;
    const float blk_xsc = (BLK_MODE >= 2) ? (blk_x_scales ? blk_x_scales[t] : x_scales[t]) : 1.0f;

    const uint64_t r_base = ((uint64_t)t * 4u + s) * 2048ull;
    const uint32_t col16  = ltid * 16u;
    const float4* g4 = (const float4*)(gamma + (uint64_t)s * 2048ull + col16);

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

    const uint64_t ef_pol = l2_evict_first_policy();
    float4 v0, v1, v2, v3;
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
            uint4* Rb = (uint4*)((__nv_bfloat16*)R + r_base + col16);
            hc_st_cs_u4(Rb + 0u, pack_bf16x8(v0, v1));
            hc_st_cs_u4(Rb + 1u, pack_bf16x8(v2, v3));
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
            uint4* Rb = (uint4*)((__nv_bfloat16*)R + r_base + col16);
            hc_st_cs_u4(Rb + 0u, pack_bf16x8(v0, v1));
            hc_st_cs_u4(Rb + 1u, pack_bf16x8(v2, v3));
        } else {
            float4* R4 = (float4*)((float*)R + r_base + col16);
            hc_st_cs_f4(R4 + 0u, v0);
            hc_st_cs_f4(R4 + 1u, v1);
            hc_st_cs_f4(R4 + 2u, v2);
            hc_st_cs_f4(R4 + 3u, v3);
        }
    }

    float ss = fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v0.z, v0.z, v0.w * v0.w)));
    ss = fmaf(v1.x, v1.x, fmaf(v1.y, v1.y, fmaf(v1.z, v1.z, fmaf(v1.w, v1.w, ss))));
    ss = fmaf(v2.x, v2.x, fmaf(v2.y, v2.y, fmaf(v2.z, v2.z, fmaf(v2.w, v2.w, ss))));
    ss = fmaf(v3.x, v3.x, fmaf(v3.y, v3.y, fmaf(v3.z, v3.z, fmaf(v3.w, v3.w, ss))));
    ss = warp_sum(ss);

    __shared__ float s_ss[4][4];
    __shared__ float s_mx[16];
    __shared__ float s_inj[4][16];
    if (lane == 0u) s_ss[s][sw] = ss;
    __syncthreads();

    /* All 4 streams of CTA t have finished reading blk[t, 0..2047]; discard dead scratch L2 lines. */
    if constexpr (BLK_MODE == 2) {
        if (tid < 32u) l2_discard_128b((const uint8_t*)blk + (uint64_t)t * 4096ull + (uint64_t)tid * 128ull);
    } else if constexpr (BLK_MODE > 0) {
        if (tid < 64u) l2_discard_128b((const uint8_t*)blk + (uint64_t)t * 8192ull + (uint64_t)tid * 128ull);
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
    ((uint4*)(x_fp8 + (uint64_t)t * 8192ull))[s * 128u + ltid] = make_uint4(q0, q1, q2, q3);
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

/* Tiny L2-hot post-mix epilogue (E=2048, Grid=Tp, Block=128):
 * Reads L2-resident dst_bf16 (4.19 MiB @ strip=1024 — ZERO out_f32 buffer!) or dst_mixed_f32 ->
 * produces per-token dst_fp8 + dst_fp8_sc, exact FP32 sh_gate_logit (from 32-col partials or direct),
 * and optional dst_nvfp4_* in 1 single L2-hot pass! */
template <bool SRC_IS_BF16, bool WANT_NVFP4, bool WANT_SH_GATE>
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
    const uint8_t* __restrict__ discard_xn_fp8 = nullptr)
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

    float4 m0, m1, m2, m3;
    if constexpr (SRC_IS_BF16) {
        const uint4* sp = (const uint4*)((const __nv_bfloat16*)src_mixed + (uint64_t)t * 2048ull + (uint64_t)tid * 16ull);
        const uint4 u0 = sp[0], u1 = sp[1];
        m0 = make_float4(bf16x2_lo_f32(u0.x), bf16x2_hi_f32(u0.x), bf16x2_lo_f32(u0.y), bf16x2_hi_f32(u0.y));
        m1 = make_float4(bf16x2_lo_f32(u0.z), bf16x2_hi_f32(u0.z), bf16x2_lo_f32(u0.w), bf16x2_hi_f32(u0.w));
        m2 = make_float4(bf16x2_lo_f32(u1.x), bf16x2_hi_f32(u1.x), bf16x2_lo_f32(u1.y), bf16x2_hi_f32(u1.y));
        m3 = make_float4(bf16x2_lo_f32(u1.z), bf16x2_hi_f32(u1.z), bf16x2_lo_f32(u1.w), bf16x2_hi_f32(u1.w));
    } else {
        const uint64_t ef_pol = l2_evict_first_policy();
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
        const uint4 gw0 = __ldg((const uint4*)(sh_gate_w + tid * 16u));
        const uint4 gw1 = __ldg((const uint4*)(sh_gate_w + tid * 16u + 8u));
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
    st->vtoks[0]   = in->cur_tok;
    st->pos0       = in->pos0;
    st->n_acc      = 0u;
    st->rope_delta = in->rope_delta;
    st->ignore_eos = in->ignore_eos;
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
    uint32_t na = 0u;
    while (na < kd && st->ver_argmax[na] == st->vtoks[na + 1u]) {
        const int32_t t = st->ver_argmax[na];
        if (!ignore_eos && ((eos0 >= 0 && t == eos0) || (eos1 >= 0 && t == eos1))) break;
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

    const dim3 grid(E / 64u, (T + 127u) / 128u);
    hc_up_mix_prefill_fp8_tc_kernel<<<grid, 256, 0, stream>>>(
        up_bf16, out_f32, lo_fp8, lo_sc, up_w_data, up_w_scales, xn_fp8, xn_scales, T);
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

} /* namespace qwen4 */
