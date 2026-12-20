/*
 * Bespoke SM121 On-Load Quantized Dense Kernels (FP8 E4M3 & NVFP4 blk-16 UE4M3)
 * for thinkingmachines/Inkling-2-Mini on NVIDIA DGX Spark (GB10, sm_121a):
 *   - 1-pass on-load GPU quantizers (BF16 -> per-row FP8 E4M3, BF16 -> per-row + blk-16 NVFP4)
 *   - L2-hot BF16 dequantizers (L2::evict_first source read -> L2-resident BF16 scratch for cuBLAS TC)
 *   - Tail-free 100%-lane-utilized L2::evict_first FP8 & NVFP4 decode GEMVs + fused 4-way/6-way attn
 *   - Strictly zero local-memory spills (STACK:0 LOCAL:0)
 */

#include "core/sm121_nvfp4_prefill.cuh"
#include "inkling2_common.cuh"
#include "inkling2_dense_quant.h"

#include <cstdlib>
#include <cstring>

namespace sparkles {
namespace ink2 {

namespace {

__device__ __forceinline__ float halfwarp_sum(float v) {
    const uint32_t mask = (threadIdx.x & 16u) ? 0xffff0000u : 0x0000ffffu;
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        v += __shfl_xor_sync(mask, v, off);
    }
    return v;
}

__device__ __forceinline__ float halfwarp_max(float v) {
    const uint32_t mask = (threadIdx.x & 16u) ? 0xffff0000u : 0x0000ffffu;
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(mask, v, off));
    }
    return v;
}

__device__ __forceinline__ float4 bf16_u2_to_f4(uint32_t a, uint32_t b) {
    return make_float4(bf16x2_lo_f32(a), bf16x2_hi_f32(a),
                       bf16x2_lo_f32(b), bf16x2_hi_f32(b));
}

__device__ __forceinline__ void load_bf16x8_f32(const __nv_bfloat16* p, float4& lo, float4& hi) {
    const uint4 u = *(const uint4*)p;
    lo = bf16_u2_to_f4(u.x, u.y);
    hi = bf16_u2_to_f4(u.z, u.w);
}

__device__ __forceinline__ uint4 pack_bf16x8(const float4& lo, const float4& hi) {
    const uint2 a = pack_bf16x4(lo);
    const uint2 b = pack_bf16x4(hi);
    return make_uint4(a.x, a.y, b.x, b.y);
}

__device__ __forceinline__ float absmax4(const float4& v) {
    return fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
}

__device__ __forceinline__ uint32_t pack_e4m3x4(float a, float b, float c, float d) {
    const uint32_t b0 = (uint32_t)dev_float_to_e4m3_rn(a);
    const uint32_t b1 = (uint32_t)dev_float_to_e4m3_rn(b);
    const uint32_t b2 = (uint32_t)dev_float_to_e4m3_rn(c);
    const uint32_t b3 = (uint32_t)dev_float_to_e4m3_rn(d);
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

__device__ __forceinline__ uint8_t pack_e2m1x2(float a, float b) {
    return (uint8_t)__nv_cvt_float2_to_fp4x2(make_float2(a, b), __NV_E2M1, cudaRoundNearest);
}

__device__ __forceinline__ uint32_t pack_e2m1x8(const float4& lo, const float4& hi, float inv_s) {
    const uint32_t b0 = (uint32_t)pack_e2m1x2(lo.x * inv_s, lo.y * inv_s);
    const uint32_t b1 = (uint32_t)pack_e2m1x2(lo.z * inv_s, lo.w * inv_s);
    const uint32_t b2 = (uint32_t)pack_e2m1x2(hi.x * inv_s, hi.y * inv_s);
    const uint32_t b3 = (uint32_t)pack_e2m1x2(hi.z * inv_s, hi.w * inv_s);
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

__device__ __forceinline__ uint32_t e2m1x2_to_bf16x2_sm121(uint32_t qbyte_u32) {
    uint32_t out;
    asm("{\n\t"
        ".reg .b8 b;\n\t"
        "cvt.u8.u32 b, %1;\n\t"
        "cvt.rn.bf16x2.e2m1x2 %0, b;\n\t"
        "}"
        : "=r"(out) : "r"(qbyte_u32));
    return out;
}

/* Zero-F2F SM121 FP8-4 dot using native cvt.rn.bf16x2.e4m3x2 + SHL/AND */
__device__ __forceinline__ float fp8_quad_dot_sm121(uint32_t qw, const float4& xv) {
    uint32_t b01, b23;
    e4m3x4_to_bf16x2x2_sm121(qw, b01, b23);
    return fmaf(bf16x2_lo_f32(b01), xv.x,
           fmaf(bf16x2_hi_f32(b01), xv.y,
           fmaf(bf16x2_lo_f32(b23), xv.z,
                bf16x2_hi_f32(b23) * xv.w)));
}

/* Dot 8 FP8 weights (uint2 = 8 bytes) against 8 BF16 activations */
__device__ __forceinline__ float fp8_oct_dot_x(uint32_t qlo, uint32_t qhi,
                                               const float4& x0, const float4& x1) {
    return fp8_quad_dot_sm121(qlo, x0) + fp8_quad_dot_sm121(qhi, x1);
}

/* Zero-F2F SM121 NVFP4-8 dot using native cvt.rn.bf16x2.e2m1x2 + SHL/AND */
__device__ __forceinline__ float fp4_oct_dot_sm121(uint32_t q8, const float4& x0, const float4& x1) {
    const uint32_t b0 = e2m1x2_to_bf16x2_sm121(q8);
    const uint32_t b1 = e2m1x2_to_bf16x2_sm121(q8 >> 8);
    const uint32_t b2 = e2m1x2_to_bf16x2_sm121(q8 >> 16);
    const uint32_t b3 = e2m1x2_to_bf16x2_sm121(q8 >> 24);
    return fmaf(bf16x2_lo_f32(b0), x0.x,
           fmaf(bf16x2_hi_f32(b0), x0.y,
           fmaf(bf16x2_lo_f32(b1), x0.z,
           fmaf(bf16x2_hi_f32(b1), x0.w,
           fmaf(bf16x2_lo_f32(b2), x1.x,
           fmaf(bf16x2_hi_f32(b2), x1.y,
           fmaf(bf16x2_lo_f32(b3), x1.z,
                bf16x2_hi_f32(b3) * x1.w)))))));
}

__device__ __forceinline__ float e4m3_to_f32_sm121(uint8_t s) {
    return bf16x2_lo_f32(e4m3_to_bf16x2_sm121(s));
}

/* Bit-exact INT8x4 -> BF16x2x2 via SM121 PRMT + HADD2.BF16 (zero I2F/F2FP/shifts):
 * For any int8 v in [-128, 127]:
 *   a = 0x4300 | (v & 0x7f) = 128 + (v & 0x7f)  (exact BF16)
 *   c = 0xC300 | (v & 0x80) = -128 (v>=0) or -256 (v<0)
 *   a + c = v (100% bit-exact for all 256 signed int8 values!) */
__device__ __forceinline__ void int8x4_to_bf16x2x2(uint32_t qw, uint32_t& b01, uint32_t& b23) {
    const uint32_t lo    = qw & 0x7f7f7f7fu;
    const uint32_t hi    = qw & 0x80808080u;
    const uint32_t magic = 0x0000C343u; /* byte4=0x43 (+128.0), byte5=0xC3 (-128/-256) */
    uint32_t a01, c01, a23, c23;
    asm("prmt.b32 %0, %4, %6, 0x4140;\n\t"
        "prmt.b32 %1, %5, %6, 0x5150;\n\t"
        "prmt.b32 %2, %4, %6, 0x4342;\n\t"
        "prmt.b32 %3, %5, %6, 0x5352;\n"
        : "=r"(a01), "=r"(c01), "=r"(a23), "=r"(c23)
        : "r"(lo), "r"(hi), "r"(magic));
    asm("add.rn.bf16x2 %0, %2, %3;\n\t"
        "add.rn.bf16x2 %1, %4, %5;\n"
        : "=r"(b01), "=r"(b23)
        : "r"(a01), "r"(c01), "r"(a23), "r"(c23));
}

/* ============================================================================
 * 1. On-Load GPU Quantization Kernels
 * ============================================================================ */

/* 1-pass register-cached BF16 -> per-row FP8 E4M3 for fixed K (2304 -> 288 th, 3072 -> 384 th) */
template <uint32_t K_FIXED, uint32_t THREADS>
__global__ void __launch_bounds__(THREADS) k_quantize_bf16_to_fp8_fixed(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ dst_data,
    float* __restrict__ dst_scale,
    uint32_t N)
{
    static_assert(THREADS * 8u == K_FIXED, "THREADS * 8 must equal K_FIXED");
    constexpr uint32_t NWARPS = THREADS / 32u;

    const uint32_t row = blockIdx.x;
    if (row >= N) return;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t off8 = tid * 8u;

    float4 v0, v1;
    load_bf16x8_f32(src + (size_t)row * K_FIXED + off8, v0, v1);

    float am = fmaxf(absmax4(v0), absmax4(v1));
    am = warp_max(am);

    __shared__ float sm_max[NWARPS];
    if (lane == 0u) sm_max[warp] = am;
    __syncthreads();

    float row_amax = 0.0f;
    #pragma unroll
    for (uint32_t w = 0u; w < NWARPS; ++w) {
        row_amax = fmaxf(row_amax, sm_max[w]);
    }

    const float scale = (row_amax > 0.0f) ? (row_amax * (1.0f / 448.0f)) : 1.0f;
    const float inv_s = (row_amax > 0.0f) ? (448.0f / row_amax) : 0.0f;
    if (tid == 0u) dst_scale[row] = scale;

    const uint32_t q0 = pack_e4m3x4(v0.x * inv_s, v0.y * inv_s, v0.z * inv_s, v0.w * inv_s);
    const uint32_t q1 = pack_e4m3x4(v1.x * inv_s, v1.y * inv_s, v1.z * inv_s, v1.w * inv_s);
    *(uint2*)(dst_data + (size_t)row * K_FIXED + off8) = make_uint2(q0, q1);
}

/* Generic 2-pass BF16 -> per-row FP8 E4M3 for arbitrary K % 8 == 0 */
__global__ void __launch_bounds__(256) k_quantize_bf16_to_fp8_generic(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ dst_data,
    float* __restrict__ dst_scale,
    uint32_t N, uint32_t K)
{
    const uint32_t row = blockIdx.x;
    if (row >= N) return;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    const __nv_bfloat16* srow = src + (size_t)row * K;
    uint8_t* drow = dst_data + (size_t)row * K;

    float am = 0.0f;
    for (uint32_t k = tid * 8u; k < K; k += 256u * 8u) {
        float4 v0, v1;
        load_bf16x8_f32(srow + k, v0, v1);
        am = fmaxf(am, fmaxf(absmax4(v0), absmax4(v1)));
    }
    am = warp_max(am);
    __shared__ float sm_max[8];
    if (lane == 0u) sm_max[warp] = am;
    __syncthreads();

    float row_amax = 0.0f;
    #pragma unroll
    for (uint32_t w = 0u; w < 8u; ++w) row_amax = fmaxf(row_amax, sm_max[w]);

    const float scale = (row_amax > 0.0f) ? (row_amax * (1.0f / 448.0f)) : 1.0f;
    const float inv_s = (row_amax > 0.0f) ? (448.0f / row_amax) : 0.0f;
    if (tid == 0u) dst_scale[row] = scale;

    for (uint32_t k = tid * 8u; k < K; k += 256u * 8u) {
        float4 v0, v1;
        load_bf16x8_f32(srow + k, v0, v1);
        const uint32_t q0 = pack_e4m3x4(v0.x * inv_s, v0.y * inv_s, v0.z * inv_s, v0.w * inv_s);
        const uint32_t q1 = pack_e4m3x4(v1.x * inv_s, v1.y * inv_s, v1.z * inv_s, v1.w * inv_s);
        *(uint2*)(drow + k) = make_uint2(q0, q1);
    }
}

/* 1-pass register-cached BF16 -> per-row outer_scale + blk-16 UE4M3 NVFP4:
 *   1 thread owns 1 block of 16 elements (K=2304 -> 144 blocks / 160 th; K=3072 -> 192 blocks / 192 th).
 *   Uses actual quantized scale s_q = e4m3_to_f32(s_e4m3) * outer_scale when rounding E2M1 nibbles! */
template <uint32_t K_FIXED, uint32_t THREADS>
__global__ void __launch_bounds__(THREADS) k_quantize_bf16_to_nvfp4_fixed(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ dst_data,
    uint8_t* __restrict__ dst_scale,
    float* __restrict__ dst_outer_scale,
    uint32_t N)
{
    constexpr uint32_t NBLKS  = K_FIXED / 16u;
    constexpr uint32_t NWARPS = THREADS / 32u;

    const uint32_t row = blockIdx.x;
    if (row >= N) return;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    float4 v0 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    float4 v1 = v0, v2 = v0, v3 = v0;
    float blk_amax = 0.0f;

    if (tid < NBLKS) {
        const __nv_bfloat16* p = src + (size_t)row * K_FIXED + tid * 16u;
        load_bf16x8_f32(p + 0u, v0, v1);
        load_bf16x8_f32(p + 8u, v2, v3);
        blk_amax = fmaxf(fmaxf(absmax4(v0), absmax4(v1)), fmaxf(absmax4(v2), absmax4(v3)));
    }

    float wm = warp_max(blk_amax);
    __shared__ float sm_max[NWARPS];
    if (lane == 0u) sm_max[warp] = wm;
    __syncthreads();

    float row_amax = 0.0f;
    #pragma unroll
    for (uint32_t w = 0u; w < NWARPS; ++w) row_amax = fmaxf(row_amax, sm_max[w]);

    const float outer_scale = (row_amax > 0.0f) ? (row_amax * (1.0f / (6.0f * 448.0f))) : 1.0f;
    if (tid == 0u) dst_outer_scale[row] = outer_scale;

    if (tid < NBLKS) {
        const float s_raw = (row_amax > 0.0f) ? (blk_amax / (6.0f * outer_scale)) : 0.0f;
        const uint8_t s_e4m3 = dev_float_to_ue4m3_rn(s_raw);
        const float s_q = e4m3_to_f32_sm121(s_e4m3) * outer_scale;
        const float inv_sq = (s_q > 0.0f) ? (1.0f / s_q) : 0.0f;
        const uint32_t qa = pack_e2m1x8(v0, v1, inv_sq);
        const uint32_t qb = pack_e2m1x8(v2, v3, inv_sq);
        *(uint2*)(dst_data + (size_t)row * (K_FIXED / 2u) + tid * 8u) = make_uint2(qa, qb);
        dst_scale[(size_t)row * NBLKS + tid] = s_e4m3;
    }
}

/* Generic 2-pass NVFP4 quantizer for arbitrary K % 16 == 0 */
__global__ void __launch_bounds__(256) k_quantize_bf16_to_nvfp4_generic(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ dst_data,
    uint8_t* __restrict__ dst_scale,
    float* __restrict__ dst_outer_scale,
    uint32_t N, uint32_t K)
{
    const uint32_t row = blockIdx.x;
    if (row >= N) return;
    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t nblks = K >> 4;
    const __nv_bfloat16* srow = src + (size_t)row * K;

    float am = 0.0f;
    for (uint32_t b = tid; b < nblks; b += 256u) {
        float4 v0, v1, v2, v3;
        load_bf16x8_f32(srow + b * 16u + 0u, v0, v1);
        load_bf16x8_f32(srow + b * 16u + 8u, v2, v3);
        am = fmaxf(am, fmaxf(fmaxf(absmax4(v0), absmax4(v1)), fmaxf(absmax4(v2), absmax4(v3))));
    }
    am = warp_max(am);
    __shared__ float sm_max[8];
    if (lane == 0u) sm_max[warp] = am;
    __syncthreads();

    float row_amax = 0.0f;
    #pragma unroll
    for (uint32_t w = 0u; w < 8u; ++w) row_amax = fmaxf(row_amax, sm_max[w]);

    const float outer_scale = (row_amax > 0.0f) ? (row_amax * (1.0f / (6.0f * 448.0f))) : 1.0f;
    if (tid == 0u) dst_outer_scale[row] = outer_scale;

    uint8_t* drow = dst_data + (size_t)row * (K >> 1);
    uint8_t* sdst = dst_scale + (size_t)row * nblks;
    for (uint32_t b = tid; b < nblks; b += 256u) {
        float4 v0, v1, v2, v3;
        load_bf16x8_f32(srow + b * 16u + 0u, v0, v1);
        load_bf16x8_f32(srow + b * 16u + 8u, v2, v3);
        const float blk_amax = fmaxf(fmaxf(absmax4(v0), absmax4(v1)), fmaxf(absmax4(v2), absmax4(v3)));
        const float s_raw = (row_amax > 0.0f) ? (blk_amax / (6.0f * outer_scale)) : 0.0f;
        const uint8_t s_e4m3 = dev_float_to_ue4m3_rn(s_raw);
        const float s_q = e4m3_to_f32_sm121(s_e4m3) * outer_scale;
        const float inv_sq = (s_q > 0.0f) ? (1.0f / s_q) : 0.0f;
        const uint32_t qa = pack_e2m1x8(v0, v1, inv_sq);
        const uint32_t qb = pack_e2m1x8(v2, v3, inv_sq);
        *(uint2*)(drow + b * 8u) = make_uint2(qa, qb);
        sdst[b] = s_e4m3;
    }
}

/* ============================================================================
 * 2. L2-Hot Dequantization Kernels (for M > 1 Tensor-Core cuBLAS GEMMs)
 *    Source quantized weights streamed with L2::evict_first; destination BF16
 *    written normally so 1.8-14.2 MB scratch stays 100% resident in 24 MiB L2!
 * ============================================================================ */

/* 256-bit LDG.256 full-warp multi-row FP8 -> BF16 dequantizer:
 *   - K=2304: 72 threads/row x 4 rows/CTA = 288 threads (9 exact warps, zero half-warp waste)
 *   - K=3072: 96 threads/row x 2 rows/CTA = 192 threads (6 exact warps) */
template <uint32_t K_FIXED, uint32_t ROWS_PER_CTA>
__global__ void __launch_bounds__((K_FIXED / 32u) * ROWS_PER_CTA) k_dequant_fp8_to_bf16_fixed(
    const uint8_t* __restrict__ data,
    const float* __restrict__ scale,
    __nv_bfloat16* __restrict__ dst,
    uint32_t N)
{
    static_assert((K_FIXED % 32u) == 0u, "K_FIXED must be a multiple of 32");
    constexpr uint32_t TH_ROW = K_FIXED / 32u;
    const uint32_t r_loc = threadIdx.x / TH_ROW;
    const uint32_t t_col = threadIdx.x % TH_ROW;
    const uint32_t row   = blockIdx.x * ROWS_PER_CTA + r_loc;
    if (row >= N) return;

    const uint32_t k = t_col * 32u;
    const float sc = __ldg(scale + row);
    const uint64_t pol = l2_evict_first_policy();
    uint4 qa, qb;
    ld_evict_first_256b_u8(data + (size_t)row * K_FIXED + k, pol, qa, qb);
    __nv_bfloat16* drow = dst + (size_t)row * K_FIXED + k;

    auto store8 = [&](uint32_t w0, uint32_t w1, __nv_bfloat16* p) {
        uint32_t b0, b1, b2, b3;
        e4m3x4_to_bf16x2x2_sm121(w0, b0, b1);
        e4m3x4_to_bf16x2x2_sm121(w1, b2, b3);
        *(uint4*)p = pack_bf16x8(
            make_float4(bf16x2_lo_f32(b0) * sc, bf16x2_hi_f32(b0) * sc,
                        bf16x2_lo_f32(b1) * sc, bf16x2_hi_f32(b1) * sc),
            make_float4(bf16x2_lo_f32(b2) * sc, bf16x2_hi_f32(b2) * sc,
                        bf16x2_lo_f32(b3) * sc, bf16x2_hi_f32(b3) * sc));
    };
    store8(qa.x, qa.y, drow +  0u);
    store8(qa.z, qa.w, drow +  8u);
    store8(qb.x, qb.y, drow + 16u);
    store8(qb.z, qb.w, drow + 24u);
}

__global__ void __launch_bounds__(256) k_dequant_fp8_to_bf16(
    const uint8_t* __restrict__ data,
    const float* __restrict__ scale,
    __nv_bfloat16* __restrict__ dst,
    uint32_t N, uint32_t K)
{
    const uint32_t row = blockIdx.x;
    if (row >= N) return;
    const float sc = scale[row];
    const uint64_t pol = l2_evict_first_policy();
    const uint8_t* srow = data + (size_t)row * K;
    __nv_bfloat16* drow = dst + (size_t)row * K;

    for (uint32_t k = threadIdx.x * 8u; k < K; k += 256u * 8u) {
        const uint2 q = ld_evict_first_u2(srow + k, pol);
        uint32_t b0, b1, b2, b3;
        e4m3x4_to_bf16x2x2_sm121(q.x, b0, b1);
        e4m3x4_to_bf16x2x2_sm121(q.y, b2, b3);
        *(uint4*)(drow + k) = pack_bf16x8(
            make_float4(bf16x2_lo_f32(b0) * sc, bf16x2_hi_f32(b0) * sc,
                        bf16x2_lo_f32(b1) * sc, bf16x2_hi_f32(b1) * sc),
            make_float4(bf16x2_lo_f32(b2) * sc, bf16x2_hi_f32(b2) * sc,
                        bf16x2_lo_f32(b3) * sc, bf16x2_hi_f32(b3) * sc));
    }
}

template <uint32_t THREADS>
__global__ void __launch_bounds__(THREADS) k_dequant_nvfp4_to_bf16(
    const uint8_t* __restrict__ data,
    const uint8_t* __restrict__ scale,
    const float* __restrict__ outer_scale,
    __nv_bfloat16* __restrict__ dst,
    uint32_t N, uint32_t K)
{
    const uint32_t row = blockIdx.x;
    if (row >= N) return;
    const uint32_t nblks = K >> 4;
    const float osc = outer_scale[row];
    const uint64_t pol = l2_evict_first_policy();
    const uint8_t* qrow = data + (size_t)row * (K >> 1);
    const uint8_t* srow = scale + (size_t)row * nblks;
    __nv_bfloat16* drow = dst + (size_t)row * K;

    for (uint32_t b = threadIdx.x; b < nblks; b += THREADS) {
        const uint2 q = ld_evict_first_u2(qrow + b * 8u, pol);
        const float sc = e4m3_to_f32_sm121(srow[b]) * osc;

        const uint32_t b0 = e2m1x2_to_bf16x2_sm121(q.x);
        const uint32_t b1 = e2m1x2_to_bf16x2_sm121(q.x >> 8);
        const uint32_t b2 = e2m1x2_to_bf16x2_sm121(q.x >> 16);
        const uint32_t b3 = e2m1x2_to_bf16x2_sm121(q.x >> 24);
        *(uint4*)(drow + b * 16u + 0u) = pack_bf16x8(
            make_float4(bf16x2_lo_f32(b0) * sc, bf16x2_hi_f32(b0) * sc,
                        bf16x2_lo_f32(b1) * sc, bf16x2_hi_f32(b1) * sc),
            make_float4(bf16x2_lo_f32(b2) * sc, bf16x2_hi_f32(b2) * sc,
                        bf16x2_lo_f32(b3) * sc, bf16x2_hi_f32(b3) * sc));

        const uint32_t b4 = e2m1x2_to_bf16x2_sm121(q.y);
        const uint32_t b5 = e2m1x2_to_bf16x2_sm121(q.y >> 8);
        const uint32_t b6 = e2m1x2_to_bf16x2_sm121(q.y >> 16);
        const uint32_t b7 = e2m1x2_to_bf16x2_sm121(q.y >> 24);
        *(uint4*)(drow + b * 16u + 8u) = pack_bf16x8(
            make_float4(bf16x2_lo_f32(b4) * sc, bf16x2_hi_f32(b4) * sc,
                        bf16x2_lo_f32(b5) * sc, bf16x2_hi_f32(b5) * sc),
            make_float4(bf16x2_lo_f32(b6) * sc, bf16x2_hi_f32(b6) * sc,
                        bf16x2_lo_f32(b7) * sc, bf16x2_hi_f32(b7) * sc));
    }
}

/* ============================================================================
 * 3. Decode (M == 1) High-Bandwidth 256-bit (LDG.256) FP8 GEMV & Fused Attn
 *    32-lane full-warp, 256-bit ld_evict_first_256b_u8 (1024B/warp) + exact 256B tail:
 *      - K=2304: 2 x 1024B (256-bit) + 1 x 256B (64-bit) -> 3 loads/row, ZERO waste!
 *      - K=3072: 3 x 1024B (256-bit)                     -> 3 loads/row, ZERO tail!
 * ============================================================================ */

__device__ __forceinline__ void fp8_2row_dot_32(
    const __nv_bfloat16* __restrict__ x32,
    const uint4& w0_lo, const uint4& w0_hi,
    const uint4& w1_lo, const uint4& w1_hi,
    float& a0, float& a1)
{
    {
        const uint4 xv = __ldg((const uint4*)(x32 + 0u));
        const float4 x0 = bf16_u2_to_f4(xv.x, xv.y);
        const float4 x1 = bf16_u2_to_f4(xv.z, xv.w);
        a0 += fp8_oct_dot_x(w0_lo.x, w0_lo.y, x0, x1);
        a1 += fp8_oct_dot_x(w1_lo.x, w1_lo.y, x0, x1);
    }
    {
        const uint4 xv = __ldg((const uint4*)(x32 + 8u));
        const float4 x0 = bf16_u2_to_f4(xv.x, xv.y);
        const float4 x1 = bf16_u2_to_f4(xv.z, xv.w);
        a0 += fp8_oct_dot_x(w0_lo.z, w0_lo.w, x0, x1);
        a1 += fp8_oct_dot_x(w1_lo.z, w1_lo.w, x0, x1);
    }
    {
        const uint4 xv = __ldg((const uint4*)(x32 + 16u));
        const float4 x0 = bf16_u2_to_f4(xv.x, xv.y);
        const float4 x1 = bf16_u2_to_f4(xv.z, xv.w);
        a0 += fp8_oct_dot_x(w0_hi.x, w0_hi.y, x0, x1);
        a1 += fp8_oct_dot_x(w1_hi.x, w1_hi.y, x0, x1);
    }
    {
        const uint4 xv = __ldg((const uint4*)(x32 + 24u));
        const float4 x0 = bf16_u2_to_f4(xv.x, xv.y);
        const float4 x1 = bf16_u2_to_f4(xv.z, xv.w);
        a0 += fp8_oct_dot_x(w0_hi.z, w0_hi.w, x0, x1);
        a1 += fp8_oct_dot_x(w1_hi.z, w1_hi.w, x0, x1);
    }
}

__device__ __forceinline__ void fp8_2row_accum_k2304_256b(
    const __nv_bfloat16* __restrict__ xp,
    const uint8_t* __restrict__ wp0,
    const uint8_t* __restrict__ wp1,
    uint32_t lane,
    uint64_t pol,
    float& a0, float& a1)
{
    /* Issue BOTH 1024B-per-warp 256-bit chunks + 256B tail -> 4.5 KB in flight per warp! */
    const uint32_t k0 = lane * 32u;
    const uint32_t k1 = 1024u + lane * 32u;
    const uint32_t k2 = 2048u + lane * 8u;

    uint4 r0a_lo, r0a_hi, r1a_lo, r1a_hi;
    uint4 r0b_lo, r0b_hi, r1b_lo, r1b_hi;
    ld_evict_first_256b_u8(wp0 + k0, pol, r0a_lo, r0a_hi);
    ld_evict_first_256b_u8(wp1 + k0, pol, r1a_lo, r1a_hi);
    ld_evict_first_256b_u8(wp0 + k1, pol, r0b_lo, r0b_hi);
    ld_evict_first_256b_u8(wp1 + k1, pol, r1b_lo, r1b_hi);
    fp8_2row_dot_32(xp + k0, r0a_lo, r0a_hi, r1a_lo, r1a_hi, a0, a1);

    const uint2 r0c = ld_evict_first_u2(wp0 + k2, pol);
    const uint2 r1c = ld_evict_first_u2(wp1 + k2, pol);
    fp8_2row_dot_32(xp + k1, r0b_lo, r0b_hi, r1b_lo, r1b_hi, a0, a1);
    {
        const uint4 xv = __ldg((const uint4*)(xp + k2));
        const float4 x0 = bf16_u2_to_f4(xv.x, xv.y);
        const float4 x1 = bf16_u2_to_f4(xv.z, xv.w);
        a0 += fp8_oct_dot_x(r0c.x, r0c.y, x0, x1);
        a1 += fp8_oct_dot_x(r1c.x, r1c.y, x0, x1);
    }
}

__device__ __forceinline__ void fp8_2row_accum_k3072_256b(
    const __nv_bfloat16* __restrict__ xp,
    const uint8_t* __restrict__ wp0,
    const uint8_t* __restrict__ wp1,
    uint32_t lane,
    uint64_t pol,
    float& a0, float& a1)
{
    /* 3 x 1024B = 3072B EXACT! Overlap chunk it+1 loads while computing chunk it! */
    const uint32_t k0 = lane * 32u;
    const uint32_t k1 = 1024u + lane * 32u;
    const uint32_t k2 = 2048u + lane * 32u;

    uint4 r0a_lo, r0a_hi, r1a_lo, r1a_hi;
    uint4 r0b_lo, r0b_hi, r1b_lo, r1b_hi;
    ld_evict_first_256b_u8(wp0 + k0, pol, r0a_lo, r0a_hi);
    ld_evict_first_256b_u8(wp1 + k0, pol, r1a_lo, r1a_hi);
    ld_evict_first_256b_u8(wp0 + k1, pol, r0b_lo, r0b_hi);
    ld_evict_first_256b_u8(wp1 + k1, pol, r1b_lo, r1b_hi);
    fp8_2row_dot_32(xp + k0, r0a_lo, r0a_hi, r1a_lo, r1a_hi, a0, a1);

    ld_evict_first_256b_u8(wp0 + k2, pol, r0a_lo, r0a_hi);
    ld_evict_first_256b_u8(wp1 + k2, pol, r1a_lo, r1a_hi);
    fp8_2row_dot_32(xp + k1, r0b_lo, r0b_hi, r1b_lo, r1b_hi, a0, a1);
    fp8_2row_dot_32(xp + k2, r0a_lo, r0a_hi, r1a_lo, r1a_hi, a0, a1);
}

template <typename OutT, uint32_t K_FIXED>
__global__ void __launch_bounds__(128) k_fp8_gemv_2row_fw_256b(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w,
    const float* __restrict__ scale,
    OutT* __restrict__ y,
    uint32_t M, uint32_t N)
{
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t r0   = (blockIdx.x * 4u + warp) * 2u;
    const uint32_t m    = blockIdx.y;
    if (r0 >= N || m >= M) return;
    const uint32_t r1 = r0 + 1u;
    const bool h1 = (r1 < N);

    const __nv_bfloat16* xp = x + (size_t)m * K_FIXED;
    const uint8_t* wp0 = w + (size_t)r0 * K_FIXED;
    const uint8_t* wp1 = h1 ? (wp0 + K_FIXED) : wp0;
    const uint64_t pol = l2_evict_first_policy();

    float a0 = 0.0f, a1 = 0.0f;
    if constexpr (K_FIXED == 2304u) {
        fp8_2row_accum_k2304_256b(xp, wp0, wp1, lane, pol, a0, a1);
    } else {
        fp8_2row_accum_k3072_256b(xp, wp0, wp1, lane, pol, a0, a1);
    }

    a0 = warp_sum(a0);
    a1 = warp_sum(a1);
    if (lane == 0u) {
        const size_t base = (size_t)m * N;
        a0 *= scale[r0];
        if (h1) a1 *= scale[r1];
        if constexpr (sizeof(OutT) == 4) {
            y[base + r0] = a0;
            if (h1) y[base + r1] = a1;
        } else {
            y[base + r0] = f32_to_bf16(a0);
            if (h1) y[base + r1] = f32_to_bf16(a1);
        }
    }
}

/* Generic FP8 GEMV for arbitrary K % 8 == 0 */
template <typename OutT>
__global__ void __launch_bounds__(128) k_fp8_gemv_generic(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w,
    const float* __restrict__ scale,
    OutT* __restrict__ y,
    uint32_t M, uint32_t N, uint32_t K)
{
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t r = blockIdx.x * 4u + warp;
    const uint32_t m = blockIdx.y;
    if (r >= N || m >= M) return;

    const __nv_bfloat16* xp = x + (size_t)m * K;
    const uint8_t* wp = w + (size_t)r * K;
    const uint64_t pol = l2_evict_first_policy();

    float acc = 0.0f;
    for (uint32_t k = lane * 8u; k < K; k += 256u) {
        const uint2 q = ld_evict_first_u2(wp + k, pol);
        const uint4 xv = __ldg((const uint4*)(xp + k));
        acc += fp8_oct_dot_x(q.x, q.y, bf16_u2_to_f4(xv.x, xv.y), bf16_u2_to_f4(xv.z, xv.w));
    }
    acc = warp_sum(acc) * scale[r];
    if (lane == 0u) {
        if constexpr (sizeof(OutT) == 4) y[(size_t)m * N + r] = acc;
        else y[(size_t)m * N + r] = f32_to_bf16(acc);
    }
}

/* Fused 4-way (3276 pairs = 6552 rows) or 6-way (4300 pairs = 8600 rows) 256-bit FP8 attention projection:
 *   Q[0..3072), Gate[3072..6144), R[6144..6528), Sink[6528..6552)[BF16], K[6552..7576), V[7576..8600).
 *   2 rows/warp x 4 warps/CTA = 8 rows/CTA -> 819 CTAs (4-way) / 1075 CTAs (6-way), 256-bit LDG.256! */
__global__ void __launch_bounds__(128) k_fp8_gemv_attn_fused(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ wq,    const float* __restrict__ sq,
    const uint8_t* __restrict__ wr,    const float* __restrict__ sr,
    const uint8_t* __restrict__ wgate, const float* __restrict__ sgate,
    const __nv_bfloat16* __restrict__ wsink,
    const uint8_t* __restrict__ wk,    const float* __restrict__ sk,
    const uint8_t* __restrict__ wv,    const float* __restrict__ sv,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ r_out,
    __nv_bfloat16* __restrict__ gate_out,
    float* __restrict__ sink_out,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out,
    uint32_t total_pairs)
{
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t pair = blockIdx.x * 4u + warp;
    if (pair >= total_pairs) return;

    const uint32_t row_glob = pair * 2u;
    const uint64_t pol = l2_evict_first_policy();

    if (row_glob >= 6528u && row_glob < 6552u) {
        /* BF16 attn_sink_proj (24 rows = 12 pairs) */
        const uint32_t lr0 = row_glob - 6528u;
        const __nv_bfloat16* wp0 = wsink + (size_t)lr0 * INK2_H;
        const __nv_bfloat16* wp1 = wp0 + INK2_H;
        float a0 = 0.0f, a1 = 0.0f;
        #pragma unroll 1
        for (uint32_t it = 0u; it < 9u; ++it) {
            const uint32_t k = it * 256u + lane * 8u;
            const uint4 xv = __ldg((const uint4*)(x + k));
            const uint4 w0 = ld_evict_first_u4(wp0 + k, pol);
            const uint4 w1 = ld_evict_first_u4(wp1 + k, pol);
            const float4 x0 = bf16_u2_to_f4(xv.x, xv.y);
            const float4 x1 = bf16_u2_to_f4(xv.z, xv.w);
            a0 += bf16_oct_dot(w0, x0, x1);
            a1 += bf16_oct_dot(w1, x0, x1);
        }
        a0 = warp_sum(a0); a1 = warp_sum(a1);
        if (lane == 0u) {
            sink_out[lr0]      = a0;
            sink_out[lr0 + 1u] = a1;
        }
        return;
    }

    const uint8_t* wp0 = nullptr;
    const float*   sp  = nullptr;
    __nv_bfloat16* dst = nullptr;
    uint32_t lr0 = 0u;

    if (row_glob < 3072u) {
        lr0 = row_glob;
        wp0 = wq + (size_t)lr0 * INK2_H;
        sp  = sq + lr0;
        dst = q_out;
    } else if (row_glob < 6144u) {
        lr0 = row_glob - 3072u;
        wp0 = wgate + (size_t)lr0 * INK2_H;
        sp  = sgate + lr0;
        dst = gate_out;
    } else if (row_glob < 6528u) {
        lr0 = row_glob - 6144u;
        wp0 = wr + (size_t)lr0 * INK2_H;
        sp  = sr + lr0;
        dst = r_out;
    } else if (row_glob < 7576u) {
        lr0 = row_glob - 6552u;
        wp0 = wk + (size_t)lr0 * INK2_H;
        sp  = sk + lr0;
        dst = k_out;
    } else {
        lr0 = row_glob - 7576u;
        wp0 = wv + (size_t)lr0 * INK2_H;
        sp  = sv + lr0;
        dst = v_out;
    }

    float a0 = 0.0f, a1 = 0.0f;
    fp8_2row_accum_k2304_256b(x, wp0, wp0 + INK2_H, lane, pol, a0, a1);

    a0 = warp_sum(a0); a1 = warp_sum(a1);
    if (lane == 0u) {
        dst[lr0]      = f32_to_bf16(a0 * sp[0]);
        dst[lr0 + 1u] = f32_to_bf16(a1 * sp[1]);
    }
}

/* Fused K/V(1024, FP8 256-bit) + dyn_sconv weight_proj(32, BF16->F32) = 1056 rows:
 *   2 rows/warp x 4 warps/CTA = 8 rows/CTA -> 132 CTAs (2.75 waves on 48 SMs). */
__global__ void __launch_bounds__(128) k_fp8_gemv_kv_dynw_fused(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ wkv,
    const float* __restrict__ skv,
    const __nv_bfloat16* __restrict__ wwp,
    __nv_bfloat16* __restrict__ kv_out,
    float* __restrict__ dynw_out)
{
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t r0   = (blockIdx.x * 4u + warp) * 2u;
    if (r0 >= (INK2_KV_DIM + 32u)) return;

    const uint64_t pol = l2_evict_first_policy();
    if (r0 >= INK2_KV_DIM) {
        const uint32_t lr0 = r0 - INK2_KV_DIM;
        const __nv_bfloat16* wp0 = wwp + (size_t)lr0 * INK2_H;
        const __nv_bfloat16* wp1 = wp0 + INK2_H;
        float a0 = 0.0f, a1 = 0.0f;
        #pragma unroll 1
        for (uint32_t it = 0u; it < 9u; ++it) {
            const uint32_t k = it * 256u + lane * 8u;
            const uint4 xv = __ldg((const uint4*)(x + k));
            const uint4 w0 = ld_evict_first_u4(wp0 + k, pol);
            const uint4 w1 = ld_evict_first_u4(wp1 + k, pol);
            const float4 x0 = bf16_u2_to_f4(xv.x, xv.y);
            const float4 x1 = bf16_u2_to_f4(xv.z, xv.w);
            a0 += bf16_oct_dot(w0, x0, x1);
            a1 += bf16_oct_dot(w1, x0, x1);
        }
        a0 = warp_sum(a0); a1 = warp_sum(a1);
        if (lane == 0u) {
            dynw_out[lr0]      = a0;
            dynw_out[lr0 + 1u] = a1;
        }
        return;
    }

    const uint8_t* wp0 = wkv + (size_t)r0 * INK2_H;
    float a0 = 0.0f, a1 = 0.0f;
    fp8_2row_accum_k2304_256b(x, wp0, wp0 + INK2_H, lane, pol, a0, a1);
    a0 = warp_sum(a0); a1 = warp_sum(a1);
    if (lane == 0u) {
        kv_out[r0]      = f32_to_bf16(a0 * skv[r0]);
        kv_out[r0 + 1u] = f32_to_bf16(a1 * skv[r0 + 1u]);
    }
}

/* ============================================================================
 * 4. Decode (M == 1) High-Bandwidth NVFP4 (blk-16 UE4M3) GEMV & Fused Attn
 *    16-lane half-warp, 2 rows/half-warp (16 rows/CTA @ 128 th):
 *      - K=2304 (144 blks): 4 x 128-bit ld_evict_first_u4 (256B/hw) + 1 x 64-bit u2 (128B/hw)
 *      - K=3072 (192 blks): 6 x 128-bit ld_evict_first_u4 (256B/hw) -> ZERO tail!
 *      - 100.0% lane utilization on EVERY iteration!
 * ============================================================================ */

__device__ __forceinline__ void nvfp4_2row_dot_blk4(
    const __nv_bfloat16* __restrict__ x64,
    const uint4& q0_lo, const uint4& q0_hi, uint32_t sc0_u32,
    const uint4& q1_lo, const uint4& q1_hi, uint32_t sc1_u32,
    float& acc0, float& acc1)
{
    uint32_t s0a, s0b, s1a, s1b;
    e4m3x4_to_bf16x2x2_sm121(sc0_u32, s0a, s0b);
    e4m3x4_to_bf16x2x2_sm121(sc1_u32, s1a, s1b);
    auto step2 = [&](const __nv_bfloat16* xb, uint32_t qa0, uint32_t qb0, float f0,
                     uint32_t qa1, uint32_t qb1, float f1) {
        float p0, p1;
        {
            const uint4 xv = __ldg((const uint4*)(xb + 0u));
            const float4 x0 = bf16_u2_to_f4(xv.x, xv.y);
            const float4 x1 = bf16_u2_to_f4(xv.z, xv.w);
            p0 = fp4_oct_dot_sm121(qa0, x0, x1);
            p1 = fp4_oct_dot_sm121(qa1, x0, x1);
        }
        {
            const uint4 xv = __ldg((const uint4*)(xb + 8u));
            const float4 x0 = bf16_u2_to_f4(xv.x, xv.y);
            const float4 x1 = bf16_u2_to_f4(xv.z, xv.w);
            p0 += fp4_oct_dot_sm121(qb0, x0, x1);
            p1 += fp4_oct_dot_sm121(qb1, x0, x1);
        }
        acc0 = fmaf(p0, f0, acc0);
        acc1 = fmaf(p1, f1, acc1);
    };
    step2(x64 +  0u, q0_lo.x, q0_lo.y, bf16x2_lo_f32(s0a), q1_lo.x, q1_lo.y, bf16x2_lo_f32(s1a));
    step2(x64 + 16u, q0_lo.z, q0_lo.w, bf16x2_hi_f32(s0a), q1_lo.z, q1_lo.w, bf16x2_hi_f32(s1a));
    step2(x64 + 32u, q0_hi.x, q0_hi.y, bf16x2_lo_f32(s0b), q1_hi.x, q1_hi.y, bf16x2_lo_f32(s1b));
    step2(x64 + 48u, q0_hi.z, q0_hi.w, bf16x2_hi_f32(s0b), q1_hi.z, q1_hi.w, bf16x2_hi_f32(s1b));
}

__device__ __forceinline__ void nvfp4_2row_hw_accum_k2304(
    const __nv_bfloat16* __restrict__ xp,
    const uint8_t* __restrict__ wp0, const uint8_t* __restrict__ sp0,
    const uint8_t* __restrict__ wp1, const uint8_t* __restrict__ sp1,
    uint32_t hl,
    uint64_t pol,
    float& acc0, float& acc1)
{
    /* 16-lane half-warp, 256-bit LDG.256 (32B = 4 blocks = 64 weights/lane = 512B/hw):
     *   2 x 512B (blks 0..63, 64..127) + 1 x 128B (blks 128..143) -> 3 loads/row, ALL issued upfront! */
    const uint32_t qblk0 = hl;
    const uint32_t qblk1 = 16u + hl;
    const uint32_t blk2  = 128u + hl;

    uint4 r0a_lo, r0a_hi, r1a_lo, r1a_hi;
    uint4 r0b_lo, r0b_hi, r1b_lo, r1b_hi;
    ld_evict_first_256b_u8(wp0 + qblk0 * 32u, pol, r0a_lo, r0a_hi);
    ld_evict_first_256b_u8(wp1 + qblk0 * 32u, pol, r1a_lo, r1a_hi);
    ld_evict_first_256b_u8(wp0 + qblk1 * 32u, pol, r0b_lo, r0b_hi);
    ld_evict_first_256b_u8(wp1 + qblk1 * 32u, pol, r1b_lo, r1b_hi);
    const uint32_t s0a = ld_nc_u32(sp0 + qblk0 * 4u);
    const uint32_t s1a = ld_nc_u32(sp1 + qblk0 * 4u);
    const uint32_t s0b = ld_nc_u32(sp0 + qblk1 * 4u);
    const uint32_t s1b = ld_nc_u32(sp1 + qblk1 * 4u);

    nvfp4_2row_dot_blk4(xp + qblk0 * 64u, r0a_lo, r0a_hi, s0a, r1a_lo, r1a_hi, s1a, acc0, acc1);

    const uint2 r0c = ld_evict_first_u2(wp0 + blk2 * 8u, pol);
    const uint2 r1c = ld_evict_first_u2(wp1 + blk2 * 8u, pol);
    nvfp4_2row_dot_blk4(xp + qblk1 * 64u, r0b_lo, r0b_hi, s0b, r1b_lo, r1b_hi, s1b, acc0, acc1);
    {
        const __nv_bfloat16* xb = xp + blk2 * 16u;
        float p0, p1;
        {
            const uint4 xv = __ldg((const uint4*)(xb + 0u));
            const float4 x0 = bf16_u2_to_f4(xv.x, xv.y);
            const float4 x1 = bf16_u2_to_f4(xv.z, xv.w);
            p0 = fp4_oct_dot_sm121(r0c.x, x0, x1);
            p1 = fp4_oct_dot_sm121(r1c.x, x0, x1);
        }
        {
            const uint4 xv = __ldg((const uint4*)(xb + 8u));
            const float4 x0 = bf16_u2_to_f4(xv.x, xv.y);
            const float4 x1 = bf16_u2_to_f4(xv.z, xv.w);
            p0 += fp4_oct_dot_sm121(r0c.y, x0, x1);
            p1 += fp4_oct_dot_sm121(r1c.y, x0, x1);
        }
        acc0 = fmaf(p0, e4m3_to_f32_sm121(sp0[blk2]), acc0);
        acc1 = fmaf(p1, e4m3_to_f32_sm121(sp1[blk2]), acc1);
    }
}

__device__ __forceinline__ void nvfp4_2row_hw_accum_k3072(
    const __nv_bfloat16* __restrict__ xp,
    const uint8_t* __restrict__ wp0, const uint8_t* __restrict__ sp0,
    const uint8_t* __restrict__ wp1, const uint8_t* __restrict__ sp1,
    uint32_t hl,
    uint64_t pol,
    float& acc0, float& acc1)
{
    /* 192 blocks = 3 x 64 blocks = 3 x 512B (256-bit LDG.256) EXACT, ZERO tail! */
    const uint32_t qblk0 = hl;
    const uint32_t qblk1 = 16u + hl;
    const uint32_t qblk2 = 32u + hl;

    uint4 r0a_lo, r0a_hi, r1a_lo, r1a_hi;
    uint4 r0b_lo, r0b_hi, r1b_lo, r1b_hi;
    ld_evict_first_256b_u8(wp0 + qblk0 * 32u, pol, r0a_lo, r0a_hi);
    ld_evict_first_256b_u8(wp1 + qblk0 * 32u, pol, r1a_lo, r1a_hi);
    ld_evict_first_256b_u8(wp0 + qblk1 * 32u, pol, r0b_lo, r0b_hi);
    ld_evict_first_256b_u8(wp1 + qblk1 * 32u, pol, r1b_lo, r1b_hi);
    const uint32_t s0a = ld_nc_u32(sp0 + qblk0 * 4u);
    const uint32_t s1a = ld_nc_u32(sp1 + qblk0 * 4u);
    const uint32_t s0b = ld_nc_u32(sp0 + qblk1 * 4u);
    const uint32_t s1b = ld_nc_u32(sp1 + qblk1 * 4u);

    nvfp4_2row_dot_blk4(xp + qblk0 * 64u, r0a_lo, r0a_hi, s0a, r1a_lo, r1a_hi, s1a, acc0, acc1);

    ld_evict_first_256b_u8(wp0 + qblk2 * 32u, pol, r0a_lo, r0a_hi);
    ld_evict_first_256b_u8(wp1 + qblk2 * 32u, pol, r1a_lo, r1a_hi);
    const uint32_t s0c = ld_nc_u32(sp0 + qblk2 * 4u);
    const uint32_t s1c = ld_nc_u32(sp1 + qblk2 * 4u);

    nvfp4_2row_dot_blk4(xp + qblk1 * 64u, r0b_lo, r0b_hi, s0b, r1b_lo, r1b_hi, s1b, acc0, acc1);
    nvfp4_2row_dot_blk4(xp + qblk2 * 64u, r0a_lo, r0a_hi, s0c, r1a_lo, r1a_hi, s1c, acc0, acc1);
}

template <uint32_t K_FIXED, uint32_t THREADS>
__global__ void __launch_bounds__(THREADS) k_nvfp4_gemv_2row_hw_fixed(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ scale,
    const float* __restrict__ outer_scale,
    __nv_bfloat16* __restrict__ y,
    uint32_t M, uint32_t N)
{
    constexpr uint32_t NHW = THREADS / 16u;
    const uint32_t hw = threadIdx.x >> 4;
    const uint32_t hl = threadIdx.x & 15u;
    const uint32_t r0 = (blockIdx.x * NHW + hw) * 2u;
    const uint32_t m  = blockIdx.y;
    if (r0 >= N || m >= M) return;
    const uint32_t r1 = r0 + 1u;
    const bool h1 = (r1 < N);

    const __nv_bfloat16* xp = x + (size_t)m * K_FIXED;
    const uint8_t* wp0 = w     + (size_t)r0 * (K_FIXED / 2u);
    const uint8_t* sp0 = scale + (size_t)r0 * (K_FIXED / 16u);
    const uint8_t* wp1 = h1 ? (wp0 + (K_FIXED / 2u))  : wp0;
    const uint8_t* sp1 = h1 ? (sp0 + (K_FIXED / 16u)) : sp0;
    const uint64_t pol = l2_evict_first_policy();

    float acc0 = 0.0f, acc1 = 0.0f;
    if constexpr (K_FIXED == 2304u) {
        nvfp4_2row_hw_accum_k2304(xp, wp0, sp0, wp1, sp1, hl, pol, acc0, acc1);
    } else {
        nvfp4_2row_hw_accum_k3072(xp, wp0, sp0, wp1, sp1, hl, pol, acc0, acc1);
    }

    acc0 = halfwarp_sum(acc0);
    acc1 = halfwarp_sum(acc1);
    if (hl == 0u) {
        const size_t base = (size_t)m * N;
        y[base + r0] = f32_to_bf16(acc0 * outer_scale[r0]);
        if (h1) y[base + r1] = f32_to_bf16(acc1 * outer_scale[r1]);
    }
}

__global__ void __launch_bounds__(128) k_nvfp4_gemv_generic(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ scale,
    const float* __restrict__ outer_scale,
    __nv_bfloat16* __restrict__ y,
    uint32_t M, uint32_t N, uint32_t K)
{
    const uint32_t hw = threadIdx.x >> 4;
    const uint32_t hl = threadIdx.x & 15u;
    const uint32_t r  = blockIdx.x * 8u + hw;
    const uint32_t m  = blockIdx.y;
    if (r >= N || m >= M) return;

    const uint32_t nblks = K >> 4;
    const __nv_bfloat16* xp = x + (size_t)m * K;
    const uint8_t* wp = w     + (size_t)r * (K >> 1);
    const uint8_t* sp = scale + (size_t)r * nblks;
    const uint64_t pol = l2_evict_first_policy();

    float acc = 0.0f;
    for (uint32_t blk = hl; blk < nblks; blk += 16u) {
        const uint2 q = ld_evict_first_u2(wp + blk * 8u, pol);
        const __nv_bfloat16* xb = xp + blk * 16u;
        const uint4 xv0 = __ldg((const uint4*)(xb + 0u));
        const uint4 xv1 = __ldg((const uint4*)(xb + 8u));
        acc = fmaf(fp4_block16_dot_reg(q.x, q.y,
                                       bf16_u2_to_f4(xv0.x, xv0.y), bf16_u2_to_f4(xv0.z, xv0.w),
                                       bf16_u2_to_f4(xv1.x, xv1.y), bf16_u2_to_f4(xv1.z, xv1.w)),
                   e4m3_to_f32(sp[blk]), acc);
    }
    acc = halfwarp_sum(acc) * outer_scale[r];
    if (hl == 0u) y[(size_t)m * N + r] = f32_to_bf16(acc);
}

/* Fused 4-way (3276 pairs = 6552 rows) or 6-way (4300 pairs = 8600 rows) NVFP4 attention projection:
 *   Q[0..3072), Gate[3072..6144), R[6144..6528) [NVFP4 or optional FP8],
 *   Sink[6528..6552) [BF16], K[6552..7576), V[7576..8600).
 *   8 half-warps/CTA x 2 rows/half-warp = 16 rows/CTA; all segment boundaries are multiples of 4 -> ZERO warp divergence! */
__global__ void __launch_bounds__(128) k_nvfp4_gemv_attn_fused(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ wq,    const uint8_t* __restrict__ sq,    const float* __restrict__ oq,
    const uint8_t* __restrict__ wr_q4, const uint8_t* __restrict__ sr_q4, const float* __restrict__ or_q4,
    const uint8_t* __restrict__ wr_f8, const float*   __restrict__ sr_f8,
    const uint8_t* __restrict__ wg,    const uint8_t* __restrict__ sg,    const float* __restrict__ og,
    const __nv_bfloat16* __restrict__ wsink,
    const uint8_t* __restrict__ wk,    const uint8_t* __restrict__ sk,    const float* __restrict__ ok,
    const uint8_t* __restrict__ wv,    const uint8_t* __restrict__ sv,    const float* __restrict__ ov,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ r_out,
    __nv_bfloat16* __restrict__ gate_out,
    float* __restrict__ sink_out,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out,
    uint32_t total_pairs)
{
    const uint32_t hw   = threadIdx.x >> 4;
    const uint32_t hl   = threadIdx.x & 15u;
    const uint32_t pair = blockIdx.x * 8u + hw;
    if (pair >= total_pairs) return;

    const uint32_t row_glob = pair * 2u;
    const uint64_t pol = l2_evict_first_policy();

    /* BF16 attn_sink_proj: rows [6528..6552) */
    if (row_glob >= 6528u && row_glob < 6552u) {
        const uint32_t lr0 = row_glob - 6528u;
        const __nv_bfloat16* wp0 = wsink + (size_t)lr0 * INK2_H;
        const __nv_bfloat16* wp1 = wp0 + INK2_H;
        float a0 = 0.0f, a1 = 0.0f;
        #pragma unroll 1
        for (uint32_t k = hl * 16u; k < INK2_H; k += 256u) {
            const uint4 xv0 = __ldg((const uint4*)(x + k));
            const uint4 xv1 = __ldg((const uint4*)(x + k + 8u));
            uint4 w0a, w0b, w1a, w1b;
            ld_evict_first_256b_u8(wp0 + k, pol, w0a, w0b);
            ld_evict_first_256b_u8(wp1 + k, pol, w1a, w1b);
            const float4 x0 = bf16_u2_to_f4(xv0.x, xv0.y);
            const float4 x1 = bf16_u2_to_f4(xv0.z, xv0.w);
            const float4 x2 = bf16_u2_to_f4(xv1.x, xv1.y);
            const float4 x3 = bf16_u2_to_f4(xv1.z, xv1.w);
            a0 += bf16_oct_dot(w0a, x0, x1) + bf16_oct_dot(w0b, x2, x3);
            a1 += bf16_oct_dot(w1a, x0, x1) + bf16_oct_dot(w1b, x2, x3);
        }
        a0 = halfwarp_sum(a0);
        a1 = halfwarp_sum(a1);
        if (hl == 0u) {
            sink_out[lr0]      = a0;
            sink_out[lr0 + 1u] = a1;
        }
        return;
    }

    /* Optional FP8 path for wr_du: rows [6144..6528) when wr_f8 != nullptr */
    if (row_glob >= 6144u && row_glob < 6528u && wr_f8 != nullptr) {
        const uint32_t lr0 = row_glob - 6144u;
        const uint8_t* wp0 = wr_f8 + (size_t)lr0 * INK2_H;
        const uint8_t* wp1 = wp0 + INK2_H;
        float a0 = 0.0f, a1 = 0.0f;
        #pragma unroll 3
        for (uint32_t k = hl * 16u; k < INK2_H; k += 256u) {
            const uint4 w0 = ld_evict_first_u4(wp0 + k, pol);
            const uint4 w1 = ld_evict_first_u4(wp1 + k, pol);
            {
                const uint4 xv = __ldg((const uint4*)(x + k));
                const float4 x0 = bf16_u2_to_f4(xv.x, xv.y);
                const float4 x1 = bf16_u2_to_f4(xv.z, xv.w);
                a0 += fp8_oct_dot_x(w0.x, w0.y, x0, x1);
                a1 += fp8_oct_dot_x(w1.x, w1.y, x0, x1);
            }
            {
                const uint4 xv = __ldg((const uint4*)(x + k + 8u));
                const float4 x0 = bf16_u2_to_f4(xv.x, xv.y);
                const float4 x1 = bf16_u2_to_f4(xv.z, xv.w);
                a0 += fp8_oct_dot_x(w0.z, w0.w, x0, x1);
                a1 += fp8_oct_dot_x(w1.z, w1.w, x0, x1);
            }
        }
        a0 = halfwarp_sum(a0);
        a1 = halfwarp_sum(a1);
        if (hl == 0u) {
            r_out[lr0]      = f32_to_bf16(a0 * sr_f8[lr0]);
            r_out[lr0 + 1u] = f32_to_bf16(a1 * sr_f8[lr0 + 1u]);
        }
        return;
    }

    const uint8_t* wp0 = nullptr;
    const uint8_t* sp0 = nullptr;
    const float*   op  = nullptr;
    __nv_bfloat16* dst = nullptr;
    uint32_t lr0 = 0u;

    if (row_glob < 3072u) {
        lr0 = row_glob;
        wp0 = wq + (size_t)lr0 * (INK2_H / 2u);
        sp0 = sq + (size_t)lr0 * (INK2_H / 16u);
        op  = oq + lr0;
        dst = q_out;
    } else if (row_glob < 6144u) {
        lr0 = row_glob - 3072u;
        wp0 = wg + (size_t)lr0 * (INK2_H / 2u);
        sp0 = sg + (size_t)lr0 * (INK2_H / 16u);
        op  = og + lr0;
        dst = gate_out;
    } else if (row_glob < 6528u) {
        lr0 = row_glob - 6144u;
        wp0 = wr_q4 + (size_t)lr0 * (INK2_H / 2u);
        sp0 = sr_q4 + (size_t)lr0 * (INK2_H / 16u);
        op  = or_q4 + lr0;
        dst = r_out;
    } else if (row_glob < 7576u) {
        lr0 = row_glob - 6552u;
        wp0 = wk + (size_t)lr0 * (INK2_H / 2u);
        sp0 = sk + (size_t)lr0 * (INK2_H / 16u);
        op  = ok + lr0;
        dst = k_out;
    } else {
        lr0 = row_glob - 7576u;
        wp0 = wv + (size_t)lr0 * (INK2_H / 2u);
        sp0 = sv + (size_t)lr0 * (INK2_H / 16u);
        op  = ov + lr0;
        dst = v_out;
    }

    float a0 = 0.0f, a1 = 0.0f;
    nvfp4_2row_hw_accum_k2304(x,
                              wp0, sp0,
                              wp0 + (INK2_H / 2u), sp0 + (INK2_H / 16u),
                              hl, pol, a0, a1);

    a0 = halfwarp_sum(a0);
    a1 = halfwarp_sum(a1);
    if (hl == 0u) {
        dst[lr0]      = f32_to_bf16(a0 * op[0]);
        dst[lr0 + 1u] = f32_to_bf16(a1 * op[1]);
    }
}

/* Fused K/V(1024, NVFP4) + dyn_sconv weight_proj(32, BF16->F32) = 1056 rows:
 *   4 half-warps/CTA (64 threads) x 2 rows/hw = 8 rows/CTA -> 132 CTAs (2.75 waves on 48 SMs). */
__global__ void __launch_bounds__(64) k_nvfp4_gemv_kv_dynw_fused(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ wkv,
    const uint8_t* __restrict__ skv,
    const float* __restrict__ okv,
    const __nv_bfloat16* __restrict__ wwp,
    __nv_bfloat16* __restrict__ kv_out,
    float* __restrict__ dynw_out)
{
    const uint32_t hw = threadIdx.x >> 4;
    const uint32_t hl = threadIdx.x & 15u;
    const uint32_t r0 = (blockIdx.x * 4u + hw) * 2u;
    if (r0 >= (INK2_KV_DIM + 32u)) return;

    const uint64_t pol = l2_evict_first_policy();
    if (r0 >= INK2_KV_DIM) {
        const uint32_t lr0 = r0 - INK2_KV_DIM;
        const __nv_bfloat16* wp0 = wwp + (size_t)lr0 * INK2_H;
        const __nv_bfloat16* wp1 = wp0 + INK2_H;
        float a0 = 0.0f, a1 = 0.0f;
        #pragma unroll 1
        for (uint32_t k = hl * 16u; k < INK2_H; k += 256u) {
            const uint4 xv0 = __ldg((const uint4*)(x + k));
            const uint4 xv1 = __ldg((const uint4*)(x + k + 8u));
            uint4 w0a, w0b, w1a, w1b;
            ld_evict_first_256b_u8(wp0 + k, pol, w0a, w0b);
            ld_evict_first_256b_u8(wp1 + k, pol, w1a, w1b);
            const float4 x0 = bf16_u2_to_f4(xv0.x, xv0.y);
            const float4 x1 = bf16_u2_to_f4(xv0.z, xv0.w);
            const float4 x2 = bf16_u2_to_f4(xv1.x, xv1.y);
            const float4 x3 = bf16_u2_to_f4(xv1.z, xv1.w);
            a0 += bf16_oct_dot(w0a, x0, x1) + bf16_oct_dot(w0b, x2, x3);
            a1 += bf16_oct_dot(w1a, x0, x1) + bf16_oct_dot(w1b, x2, x3);
        }
        a0 = halfwarp_sum(a0);
        a1 = halfwarp_sum(a1);
        if (hl == 0u) {
            dynw_out[lr0]      = a0;
            dynw_out[lr0 + 1u] = a1;
        }
        return;
    }

    const uint8_t* wp0 = wkv + (size_t)r0 * (INK2_H / 2u);
    const uint8_t* sp0 = skv + (size_t)r0 * (INK2_H / 16u);
    float a0 = 0.0f, a1 = 0.0f;
    nvfp4_2row_hw_accum_k2304(x,
                              wp0, sp0,
                              wp0 + (INK2_H / 2u), sp0 + (INK2_H / 16u),
                              hl, pol, a0, a1);
    a0 = halfwarp_sum(a0);
    a1 = halfwarp_sum(a1);
    if (hl == 0u) {
        kv_out[r0]      = f32_to_bf16(a0 * okv[r0]);
        kv_out[r0 + 1u] = f32_to_bf16(a1 * okv[r0 + 1u]);
    }
}

} /* anonymous namespace */

/* ============================================================================
 * Host Launchers
 * ============================================================================ */

void launch_quantize_bf16_to_fp8(const __nv_bfloat16* d_src,
                                 uint8_t* d_dst_data,
                                 float* d_dst_scale,
                                 uint32_t N, uint32_t K,
                                 cudaStream_t stream) {
    if (N == 0u || K == 0u) return;
    if (K == 2304u) {
        k_quantize_bf16_to_fp8_fixed<2304u, 288u><<<N, 288, 0, stream>>>(d_src, d_dst_data, d_dst_scale, N);
    } else if (K == 3072u) {
        k_quantize_bf16_to_fp8_fixed<3072u, 384u><<<N, 384, 0, stream>>>(d_src, d_dst_data, d_dst_scale, N);
    } else {
        k_quantize_bf16_to_fp8_generic<<<N, 256, 0, stream>>>(d_src, d_dst_data, d_dst_scale, N, K);
    }
}

void launch_quantize_bf16_to_nvfp4(const __nv_bfloat16* d_src,
                                   uint8_t* d_dst_data,
                                   uint8_t* d_dst_scale,
                                   float* d_dst_outer_scale,
                                   uint32_t N, uint32_t K,
                                   cudaStream_t stream) {
    if (N == 0u || K == 0u) return;
    if (K == 2304u) {
        k_quantize_bf16_to_nvfp4_fixed<2304u, 160u><<<N, 160, 0, stream>>>(
            d_src, d_dst_data, d_dst_scale, d_dst_outer_scale, N);
    } else if (K == 3072u) {
        k_quantize_bf16_to_nvfp4_fixed<3072u, 192u><<<N, 192, 0, stream>>>(
            d_src, d_dst_data, d_dst_scale, d_dst_outer_scale, N);
    } else {
        k_quantize_bf16_to_nvfp4_generic<<<N, 256, 0, stream>>>(
            d_src, d_dst_data, d_dst_scale, d_dst_outer_scale, N, K);
    }
}

void launch_dequant_fp8_to_bf16(const uint8_t* d_data,
                                const float* d_scale,
                                __nv_bfloat16* d_dst,
                                uint32_t N, uint32_t K,
                                cudaStream_t stream) {
    if (N == 0u || K == 0u) return;
    if (K == 2304u) {
        k_dequant_fp8_to_bf16_fixed<2304u, 4u><<<(N + 3u) / 4u, 288, 0, stream>>>(d_data, d_scale, d_dst, N);
    } else if (K == 3072u) {
        k_dequant_fp8_to_bf16_fixed<3072u, 2u><<<(N + 1u) / 2u, 192, 0, stream>>>(d_data, d_scale, d_dst, N);
    } else {
        k_dequant_fp8_to_bf16<<<N, 256, 0, stream>>>(d_data, d_scale, d_dst, N, K);
    }
}

void launch_dequant_nvfp4_to_bf16(const uint8_t* d_data,
                                  const uint8_t* d_scale,
                                  const float* d_outer_scale,
                                  __nv_bfloat16* d_dst,
                                  uint32_t N, uint32_t K,
                                  cudaStream_t stream) {
    if (N == 0u || K == 0u) return;
    if (K == 2304u) {
        k_dequant_nvfp4_to_bf16<144u><<<N, 144, 0, stream>>>(d_data, d_scale, d_outer_scale, d_dst, N, K);
    } else {
        k_dequant_nvfp4_to_bf16<192u><<<N, 192, 0, stream>>>(d_data, d_scale, d_outer_scale, d_dst, N, K);
    }
}

void launch_fp8_gemv_bf16(const __nv_bfloat16* d_x,
                          const uint8_t* d_w,
                          const float* d_scale,
                          __nv_bfloat16* d_y,
                          uint32_t M, uint32_t N, uint32_t K,
                          cudaStream_t stream) {
    if (M == 0u || N == 0u) return;
    if (K == 2304u) {
        dim3 grid((N + 7u) / 8u, M);
        k_fp8_gemv_2row_fw_256b<__nv_bfloat16, 2304u><<<grid, 128, 0, stream>>>(d_x, d_w, d_scale, d_y, M, N);
    } else if (K == 3072u) {
        dim3 grid((N + 7u) / 8u, M);
        k_fp8_gemv_2row_fw_256b<__nv_bfloat16, 3072u><<<grid, 128, 0, stream>>>(d_x, d_w, d_scale, d_y, M, N);
    } else {
        dim3 grid((N + 3u) / 4u, M);
        k_fp8_gemv_generic<__nv_bfloat16><<<grid, 128, 0, stream>>>(d_x, d_w, d_scale, d_y, M, N, K);
    }
}

void launch_fp8_gemv_f32(const __nv_bfloat16* d_x,
                         const uint8_t* d_w,
                         const float* d_scale,
                         float* d_y,
                         uint32_t M, uint32_t N, uint32_t K,
                         cudaStream_t stream) {
    if (M == 0u || N == 0u) return;
    if (K == 2304u) {
        dim3 grid((N + 7u) / 8u, M);
        k_fp8_gemv_2row_fw_256b<float, 2304u><<<grid, 128, 0, stream>>>(d_x, d_w, d_scale, d_y, M, N);
    } else if (K == 3072u) {
        dim3 grid((N + 7u) / 8u, M);
        k_fp8_gemv_2row_fw_256b<float, 3072u><<<grid, 128, 0, stream>>>(d_x, d_w, d_scale, d_y, M, N);
    } else {
        dim3 grid((N + 3u) / 4u, M);
        k_fp8_gemv_generic<float><<<grid, 128, 0, stream>>>(d_x, d_w, d_scale, d_y, M, N, K);
    }
}

void launch_fp8_gemv_attn_fused(const __nv_bfloat16* d_x,
                                const DenseFp8Weight& wq,
                                const DenseFp8Weight& wr,
                                const DenseFp8Weight& wgate,
                                const __nv_bfloat16* d_wsink,
                                const DenseFp8Weight* wk,
                                const DenseFp8Weight* wv,
                                __nv_bfloat16* d_q_out,
                                __nv_bfloat16* d_r_out,
                                __nv_bfloat16* d_gate_out,
                                float* d_sink_out,
                                __nv_bfloat16* d_k_out,
                                __nv_bfloat16* d_v_out,
                                cudaStream_t stream) {
    const uint32_t total_pairs = (wk != nullptr) ? 4300u : 3276u;
    k_fp8_gemv_attn_fused<<<(total_pairs + 3u) / 4u, 128, 0, stream>>>(
        d_x,
        wq.data, wq.scale,
        wr.data, wr.scale,
        wgate.data, wgate.scale,
        d_wsink,
        wk ? wk->data  : nullptr, wk ? wk->scale : nullptr,
        wv ? wv->data  : nullptr, wv ? wv->scale : nullptr,
        d_q_out, d_r_out, d_gate_out, d_sink_out, d_k_out, d_v_out,
        total_pairs);
}

void launch_fp8_gemv_kv_dynw_fused(const __nv_bfloat16* d_x,
                                   const DenseFp8Weight& wkv,
                                   const __nv_bfloat16* d_wwp,
                                   __nv_bfloat16* d_kv_out,
                                   float* d_dynw_out,
                                   cudaStream_t stream) {
    const uint32_t total_pairs = (INK2_KV_DIM + 32u) / 2u; /* 528 pairs */
    k_fp8_gemv_kv_dynw_fused<<<(total_pairs + 3u) / 4u, 128, 0, stream>>>(
        d_x, wkv.data, wkv.scale, d_wwp, d_kv_out, d_dynw_out);
}

void launch_nvfp4_gemv_bf16(const __nv_bfloat16* d_x,
                            const uint8_t* d_w,
                            const uint8_t* d_scale,
                            const float* d_outer_scale,
                            __nv_bfloat16* d_y,
                            uint32_t M, uint32_t N, uint32_t K,
                            cudaStream_t stream) {
    if (M == 0u || N == 0u) return;
    if (K == 2304u && N <= 1024u) {
        dim3 grid((N + 7u) / 8u, M);
        k_nvfp4_gemv_2row_hw_fixed<2304u, 64u><<<grid, 64, 0, stream>>>(
            d_x, d_w, d_scale, d_outer_scale, d_y, M, N);
    } else if (K == 2304u) {
        dim3 grid((N + 15u) / 16u, M);
        k_nvfp4_gemv_2row_hw_fixed<2304u, 128u><<<grid, 128, 0, stream>>>(
            d_x, d_w, d_scale, d_outer_scale, d_y, M, N);
    } else if (K == 3072u) {
        dim3 grid((N + 15u) / 16u, M);
        k_nvfp4_gemv_2row_hw_fixed<3072u, 128u><<<grid, 128, 0, stream>>>(
            d_x, d_w, d_scale, d_outer_scale, d_y, M, N);
    } else {
        dim3 grid((N + 7u) / 8u, M);
        k_nvfp4_gemv_generic<<<grid, 128, 0, stream>>>(
            d_x, d_w, d_scale, d_outer_scale, d_y, M, N, K);
    }
}

void launch_nvfp4_gemv_attn_fused(const __nv_bfloat16* d_x,
                                  const DenseNvfp4Weight& wq,
                                  const DenseNvfp4Weight* wr_nvfp4,
                                  const DenseFp8Weight* wr_fp8,
                                  const DenseNvfp4Weight& wgate,
                                  const __nv_bfloat16* d_wsink,
                                  const DenseNvfp4Weight* wk,
                                  const DenseNvfp4Weight* wv,
                                  __nv_bfloat16* d_q_out,
                                  __nv_bfloat16* d_r_out,
                                  __nv_bfloat16* d_gate_out,
                                  float* d_sink_out,
                                  __nv_bfloat16* d_k_out,
                                  __nv_bfloat16* d_v_out,
                                  cudaStream_t stream) {
    const uint32_t total_pairs = (wk != nullptr) ? 4300u : 3276u;
    k_nvfp4_gemv_attn_fused<<<(total_pairs + 7u) / 8u, 128, 0, stream>>>(
        d_x,
        wq.data, wq.scale, wq.outer_scale,
        wr_nvfp4 ? wr_nvfp4->data        : nullptr,
        wr_nvfp4 ? wr_nvfp4->scale       : nullptr,
        wr_nvfp4 ? wr_nvfp4->outer_scale : nullptr,
        wr_fp8   ? wr_fp8->data          : nullptr,
        wr_fp8   ? wr_fp8->scale         : nullptr,
        wgate.data, wgate.scale, wgate.outer_scale,
        d_wsink,
        wk ? wk->data : nullptr, wk ? wk->scale : nullptr, wk ? wk->outer_scale : nullptr,
        wv ? wv->data : nullptr, wv ? wv->scale : nullptr, wv ? wv->outer_scale : nullptr,
        d_q_out, d_r_out, d_gate_out, d_sink_out, d_k_out, d_v_out,
        total_pairs);
}

void launch_nvfp4_gemv_kv_dynw_fused(const __nv_bfloat16* d_x,
                                     const DenseNvfp4Weight& wkv,
                                     const __nv_bfloat16* d_wwp,
                                     __nv_bfloat16* d_kv_out,
                                     float* d_dynw_out,
                                     cudaStream_t stream) {
    const uint32_t total_pairs = (INK2_KV_DIM + 32u) / 2u; /* 528 pairs */
    k_nvfp4_gemv_kv_dynw_fused<<<(total_pairs + 3u) / 4u, 64, 0, stream>>>(
        d_x, wkv.data, wkv.scale, wkv.outer_scale, d_wwp, d_kv_out, d_dynw_out);
}

/* ============================================================================
 * 5. Symmetric Block-128 INT8 Quantizer, L2-Hot Dequantizer & 256-bit GEMVs
 * ============================================================================ */

namespace {

__device__ __forceinline__ uint32_t pack_int8x4(float a, float b, float c, float d) {
    const int32_t q0 = __float2int_rn(fminf(127.0f, fmaxf(-127.0f, a)));
    const int32_t q1 = __float2int_rn(fminf(127.0f, fmaxf(-127.0f, b)));
    const int32_t q2 = __float2int_rn(fminf(127.0f, fmaxf(-127.0f, c)));
    const int32_t q3 = __float2int_rn(fminf(127.0f, fmaxf(-127.0f, d)));
    return ((uint32_t)(q0 & 0xff)) |
           ((uint32_t)(q1 & 0xff) << 8) |
           ((uint32_t)(q2 & 0xff) << 16) |
           ((uint32_t)(q3 & 0xff) << 24);
}

__device__ __forceinline__ float int8_quad_dot(uint32_t qw, const float4& xv) {
    const int32_t q = (int32_t)qw;
    const float w0 = (float)((q << 24) >> 24);
    const float w1 = (float)((q << 16) >> 24);
    const float w2 = (float)((q <<  8) >> 24);
    const float w3 = (float)( q        >> 24);
    return fmaf(w0, xv.x, fmaf(w1, xv.y, fmaf(w2, xv.z, w3 * xv.w)));
}

__device__ __forceinline__ float int8_oct_dot_x(uint32_t qlo, uint32_t qhi,
                                                const float4& x0, const float4& x1) {
    return int8_quad_dot(qlo, x0) + int8_quad_dot(qhi, x1);
}

template <uint32_t K_FIXED, uint32_t THREADS>
__global__ void __launch_bounds__(THREADS) k_quantize_bf16_to_int8_fixed(
    const __nv_bfloat16* __restrict__ src,
    int8_t* __restrict__ dst_data,
    float* __restrict__ dst_scale,
    uint32_t N)
{
    static_assert(THREADS * 8u == K_FIXED, "THREADS * 8 must equal K_FIXED");
    static_assert((K_FIXED % 128u) == 0u, "K_FIXED must be a multiple of 128");
    constexpr uint32_t NBLKS = K_FIXED / 128u;

    const uint32_t row = blockIdx.x;
    if (row >= N) return;
    const uint32_t tid  = threadIdx.x;
    const uint32_t blk  = tid >> 4;   /* 16 threads * 8 elems = 128 elems per half-warp */
    const uint32_t hl   = tid & 15u;
    const uint32_t off8 = tid * 8u;

    float4 v0, v1;
    load_bf16x8_f32(src + (size_t)row * K_FIXED + off8, v0, v1);

    const float am = fmaxf(absmax4(v0), absmax4(v1));
    const float blk_amax = halfwarp_max(am);
    const float scale = (blk_amax > 0.0f) ? (blk_amax * (1.0f / 127.0f)) : 1.0f;
    const float inv_s = (blk_amax > 0.0f) ? (127.0f / blk_amax) : 0.0f;
    if (hl == 0u) dst_scale[(size_t)row * NBLKS + blk] = scale;

    const uint32_t q0 = pack_int8x4(v0.x * inv_s, v0.y * inv_s, v0.z * inv_s, v0.w * inv_s);
    const uint32_t q1 = pack_int8x4(v1.x * inv_s, v1.y * inv_s, v1.z * inv_s, v1.w * inv_s);
    *(uint2*)(dst_data + (size_t)row * K_FIXED + off8) = make_uint2(q0, q1);
}

__global__ void __launch_bounds__(256) k_quantize_bf16_to_int8_generic(
    const __nv_bfloat16* __restrict__ src,
    int8_t* __restrict__ dst_data,
    float* __restrict__ dst_scale,
    uint32_t N, uint32_t K)
{
    const uint32_t row = blockIdx.x;
    if (row >= N) return;
    const uint32_t tid   = threadIdx.x;
    const uint32_t hw    = tid >> 4;
    const uint32_t hl    = tid & 15u;
    const uint32_t nblks = K >> 7;

    const __nv_bfloat16* srow = src + (size_t)row * K;
    int8_t* drow = dst_data + (size_t)row * K;
    float* scrow = dst_scale + (size_t)row * nblks;

    for (uint32_t b = hw; b < nblks; b += 16u) {
        const uint32_t k = b * 128u + hl * 8u;
        float4 v0, v1;
        load_bf16x8_f32(srow + k, v0, v1);
        const float blk_amax = halfwarp_max(fmaxf(absmax4(v0), absmax4(v1)));
        const float scale = (blk_amax > 0.0f) ? (blk_amax * (1.0f / 127.0f)) : 1.0f;
        const float inv_s = (blk_amax > 0.0f) ? (127.0f / blk_amax) : 0.0f;
        if (hl == 0u) scrow[b] = scale;
        const uint32_t q0 = pack_int8x4(v0.x * inv_s, v0.y * inv_s, v0.z * inv_s, v0.w * inv_s);
        const uint32_t q1 = pack_int8x4(v1.x * inv_s, v1.y * inv_s, v1.z * inv_s, v1.w * inv_s);
        *(uint2*)(drow + k) = make_uint2(q0, q1);
    }
}

/* 256-bit LDG.256 + zero-I2F PRMT/HADD2 full-warp multi-row INT8 blk-128 -> BF16 dequantizer:
 *   - K=2304: 72 threads/row x 4 rows/CTA = 288 threads (9 exact warps)
 *   - K=3072: 96 threads/row x 2 rows/CTA = 192 threads (6 exact warps)
 *   - Bit-exact with FP32 (float)int8 * scale -> BF16 (maxErr = 0.0) */
template <uint32_t K_FIXED, uint32_t ROWS_PER_CTA>
__global__ void __launch_bounds__((K_FIXED / 32u) * ROWS_PER_CTA) k_dequant_int8_to_bf16_fixed(
    const int8_t* __restrict__ data,
    const float* __restrict__ scale,
    __nv_bfloat16* __restrict__ dst,
    uint32_t N)
{
    static_assert((K_FIXED % 128u) == 0u, "K_FIXED must be a multiple of 128");
    constexpr uint32_t TH_ROW = K_FIXED / 32u;
    constexpr uint32_t NBLKS  = K_FIXED / 128u;
    const uint32_t r_loc = threadIdx.x / TH_ROW;
    const uint32_t t_col = threadIdx.x % TH_ROW;
    const uint32_t row   = blockIdx.x * ROWS_PER_CTA + r_loc;
    if (row >= N) return;

    const uint32_t k = t_col * 32u;
    const float sc = __ldg(scale + (size_t)row * NBLKS + (t_col >> 2));
    const uint64_t pol = l2_evict_first_policy();
    uint4 qa, qb;
    ld_evict_first_256b_u8((const uint8_t*)(data + (size_t)row * K_FIXED + k), pol, qa, qb);
    __nv_bfloat16* drow = dst + (size_t)row * K_FIXED + k;

    auto store8 = [&](uint32_t w0, uint32_t w1, __nv_bfloat16* p) {
        uint32_t b0, b1, b2, b3;
        int8x4_to_bf16x2x2(w0, b0, b1);
        int8x4_to_bf16x2x2(w1, b2, b3);
        *(uint4*)p = pack_bf16x8(
            make_float4(bf16x2_lo_f32(b0) * sc, bf16x2_hi_f32(b0) * sc,
                        bf16x2_lo_f32(b1) * sc, bf16x2_hi_f32(b1) * sc),
            make_float4(bf16x2_lo_f32(b2) * sc, bf16x2_hi_f32(b2) * sc,
                        bf16x2_lo_f32(b3) * sc, bf16x2_hi_f32(b3) * sc));
    };
    store8(qa.x, qa.y, drow +  0u);
    store8(qa.z, qa.w, drow +  8u);
    store8(qb.x, qb.y, drow + 16u);
    store8(qb.z, qb.w, drow + 24u);
}

__global__ void __launch_bounds__(256) k_dequant_int8_to_bf16(
    const int8_t* __restrict__ data,
    const float* __restrict__ scale,
    __nv_bfloat16* __restrict__ dst,
    uint32_t N, uint32_t K)
{
    const uint32_t row = blockIdx.x;
    if (row >= N) return;
    const uint32_t nblks = K >> 7;
    const uint64_t pol = l2_evict_first_policy();
    const uint8_t* srow = (const uint8_t*)(data + (size_t)row * K);
    const float* scrow  = scale + (size_t)row * nblks;
    __nv_bfloat16* drow = dst + (size_t)row * K;

    for (uint32_t k = threadIdx.x * 8u; k < K; k += 256u * 8u) {
        const float sc = scrow[k >> 7];
        const uint2 q  = ld_evict_first_u2(srow + k, pol);
        const int32_t qa = (int32_t)q.x;
        const int32_t qb = (int32_t)q.y;
        *(uint4*)(drow + k) = pack_bf16x8(
            make_float4((float)((qa << 24) >> 24) * sc,
                        (float)((qa << 16) >> 24) * sc,
                        (float)((qa <<  8) >> 24) * sc,
                        (float)( qa        >> 24) * sc),
            make_float4((float)((qb << 24) >> 24) * sc,
                        (float)((qb << 16) >> 24) * sc,
                        (float)((qb <<  8) >> 24) * sc,
                        (float)( qb        >> 24) * sc));
    }
}

__device__ __forceinline__ void int8_2row_dot_32(
    const __nv_bfloat16* __restrict__ x32,
    const uint4& w0_lo, const uint4& w0_hi,
    const uint4& w1_lo, const uint4& w1_hi,
    float& p0, float& p1)
{
    p0 = 0.0f;
    p1 = 0.0f;
    {
        const uint4 xv = __ldg((const uint4*)(x32 + 0u));
        const float4 x0 = bf16_u2_to_f4(xv.x, xv.y);
        const float4 x1 = bf16_u2_to_f4(xv.z, xv.w);
        p0 += int8_oct_dot_x(w0_lo.x, w0_lo.y, x0, x1);
        p1 += int8_oct_dot_x(w1_lo.x, w1_lo.y, x0, x1);
    }
    {
        const uint4 xv = __ldg((const uint4*)(x32 + 8u));
        const float4 x0 = bf16_u2_to_f4(xv.x, xv.y);
        const float4 x1 = bf16_u2_to_f4(xv.z, xv.w);
        p0 += int8_oct_dot_x(w0_lo.z, w0_lo.w, x0, x1);
        p1 += int8_oct_dot_x(w1_lo.z, w1_lo.w, x0, x1);
    }
    {
        const uint4 xv = __ldg((const uint4*)(x32 + 16u));
        const float4 x0 = bf16_u2_to_f4(xv.x, xv.y);
        const float4 x1 = bf16_u2_to_f4(xv.z, xv.w);
        p0 += int8_oct_dot_x(w0_hi.x, w0_hi.y, x0, x1);
        p1 += int8_oct_dot_x(w1_hi.x, w1_hi.y, x0, x1);
    }
    {
        const uint4 xv = __ldg((const uint4*)(x32 + 24u));
        const float4 x0 = bf16_u2_to_f4(xv.x, xv.y);
        const float4 x1 = bf16_u2_to_f4(xv.z, xv.w);
        p0 += int8_oct_dot_x(w0_hi.z, w0_hi.w, x0, x1);
        p1 += int8_oct_dot_x(w1_hi.z, w1_hi.w, x0, x1);
    }
}

__device__ __forceinline__ void int8_2row_accum_k2304_256b(
    const __nv_bfloat16* __restrict__ xp,
    const uint8_t* __restrict__ wp0, const float* __restrict__ sp0,
    const uint8_t* __restrict__ wp1, const float* __restrict__ sp1,
    uint32_t lane,
    uint64_t pol,
    float& a0, float& a1)
{
    /* Each lane's 32B (or 8B tail) lies strictly within one 128-element block! */
    const uint32_t k0   = lane * 32u;
    const uint32_t k1   = 1024u + lane * 32u;
    const uint32_t k2   = 2048u + lane * 8u;
    const uint32_t blk0 = lane >> 2;
    const uint32_t blk1 = 8u + (lane >> 2);
    const uint32_t blk2 = 16u + (lane >> 4);

    uint4 r0a_lo, r0a_hi, r1a_lo, r1a_hi;
    uint4 r0b_lo, r0b_hi, r1b_lo, r1b_hi;
    ld_evict_first_256b_u8(wp0 + k0, pol, r0a_lo, r0a_hi);
    ld_evict_first_256b_u8(wp1 + k0, pol, r1a_lo, r1a_hi);
    ld_evict_first_256b_u8(wp0 + k1, pol, r0b_lo, r0b_hi);
    ld_evict_first_256b_u8(wp1 + k1, pol, r1b_lo, r1b_hi);

    float p0, p1;
    int8_2row_dot_32(xp + k0, r0a_lo, r0a_hi, r1a_lo, r1a_hi, p0, p1);
    a0 = fmaf(p0, __ldg(sp0 + blk0), a0);
    a1 = fmaf(p1, __ldg(sp1 + blk0), a1);

    const uint2 r0c = ld_evict_first_u2(wp0 + k2, pol);
    const uint2 r1c = ld_evict_first_u2(wp1 + k2, pol);
    int8_2row_dot_32(xp + k1, r0b_lo, r0b_hi, r1b_lo, r1b_hi, p0, p1);
    a0 = fmaf(p0, __ldg(sp0 + blk1), a0);
    a1 = fmaf(p1, __ldg(sp1 + blk1), a1);

    {
        const uint4 xv = __ldg((const uint4*)(xp + k2));
        const float4 x0 = bf16_u2_to_f4(xv.x, xv.y);
        const float4 x1 = bf16_u2_to_f4(xv.z, xv.w);
        a0 = fmaf(int8_oct_dot_x(r0c.x, r0c.y, x0, x1), __ldg(sp0 + blk2), a0);
        a1 = fmaf(int8_oct_dot_x(r1c.x, r1c.y, x0, x1), __ldg(sp1 + blk2), a1);
    }
}

__device__ __forceinline__ void int8_2row_accum_k3072_256b(
    const __nv_bfloat16* __restrict__ xp,
    const uint8_t* __restrict__ wp0, const float* __restrict__ sp0,
    const uint8_t* __restrict__ wp1, const float* __restrict__ sp1,
    uint32_t lane,
    uint64_t pol,
    float& a0, float& a1)
{
    const uint32_t k0   = lane * 32u;
    const uint32_t k1   = 1024u + lane * 32u;
    const uint32_t k2   = 2048u + lane * 32u;
    const uint32_t blk0 = lane >> 2;
    const uint32_t blk1 = 8u + (lane >> 2);
    const uint32_t blk2 = 16u + (lane >> 2);

    uint4 r0a_lo, r0a_hi, r1a_lo, r1a_hi;
    uint4 r0b_lo, r0b_hi, r1b_lo, r1b_hi;
    ld_evict_first_256b_u8(wp0 + k0, pol, r0a_lo, r0a_hi);
    ld_evict_first_256b_u8(wp1 + k0, pol, r1a_lo, r1a_hi);
    ld_evict_first_256b_u8(wp0 + k1, pol, r0b_lo, r0b_hi);
    ld_evict_first_256b_u8(wp1 + k1, pol, r1b_lo, r1b_hi);

    float p0, p1;
    int8_2row_dot_32(xp + k0, r0a_lo, r0a_hi, r1a_lo, r1a_hi, p0, p1);
    a0 = fmaf(p0, __ldg(sp0 + blk0), a0);
    a1 = fmaf(p1, __ldg(sp1 + blk0), a1);

    ld_evict_first_256b_u8(wp0 + k2, pol, r0a_lo, r0a_hi);
    ld_evict_first_256b_u8(wp1 + k2, pol, r1a_lo, r1a_hi);
    int8_2row_dot_32(xp + k1, r0b_lo, r0b_hi, r1b_lo, r1b_hi, p0, p1);
    a0 = fmaf(p0, __ldg(sp0 + blk1), a0);
    a1 = fmaf(p1, __ldg(sp1 + blk1), a1);

    int8_2row_dot_32(xp + k2, r0a_lo, r0a_hi, r1a_lo, r1a_hi, p0, p1);
    a0 = fmaf(p0, __ldg(sp0 + blk2), a0);
    a1 = fmaf(p1, __ldg(sp1 + blk2), a1);
}

template <typename OutT, uint32_t K_FIXED>
__global__ void __launch_bounds__(128) k_int8_gemv_2row_fw_256b(
    const __nv_bfloat16* __restrict__ x,
    const int8_t* __restrict__ w,
    const float* __restrict__ scale,
    OutT* __restrict__ y,
    uint32_t M, uint32_t N)
{
    constexpr uint32_t NBLKS = K_FIXED / 128u;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t r0   = (blockIdx.x * 4u + warp) * 2u;
    const uint32_t m    = blockIdx.y;
    if (r0 >= N || m >= M) return;
    const uint32_t r1 = r0 + 1u;
    const bool h1 = (r1 < N);

    const __nv_bfloat16* xp = x + (size_t)m * K_FIXED;
    const uint8_t* wp0 = (const uint8_t*)(w + (size_t)r0 * K_FIXED);
    const uint8_t* wp1 = h1 ? (wp0 + K_FIXED) : wp0;
    const float*   sp0 = scale + (size_t)r0 * NBLKS;
    const float*   sp1 = h1 ? (sp0 + NBLKS) : sp0;
    const uint64_t pol = l2_evict_first_policy();

    float a0 = 0.0f, a1 = 0.0f;
    if constexpr (K_FIXED == 2304u) {
        int8_2row_accum_k2304_256b(xp, wp0, sp0, wp1, sp1, lane, pol, a0, a1);
    } else {
        int8_2row_accum_k3072_256b(xp, wp0, sp0, wp1, sp1, lane, pol, a0, a1);
    }

    a0 = warp_sum(a0);
    a1 = warp_sum(a1);
    if (lane == 0u) {
        const size_t base = (size_t)m * N;
        if constexpr (sizeof(OutT) == 4) {
            y[base + r0] = a0;
            if (h1) y[base + r1] = a1;
        } else {
            y[base + r0] = f32_to_bf16(a0);
            if (h1) y[base + r1] = f32_to_bf16(a1);
        }
    }
}

template <typename OutT>
__global__ void __launch_bounds__(128) k_int8_gemv_generic(
    const __nv_bfloat16* __restrict__ x,
    const int8_t* __restrict__ w,
    const float* __restrict__ scale,
    OutT* __restrict__ y,
    uint32_t M, uint32_t N, uint32_t K)
{
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t r = blockIdx.x * 4u + warp;
    const uint32_t m = blockIdx.y;
    if (r >= N || m >= M) return;

    const uint32_t nblks = K >> 7;
    const __nv_bfloat16* xp = x + (size_t)m * K;
    const uint8_t* wp = (const uint8_t*)(w + (size_t)r * K);
    const float*   sp = scale + (size_t)r * nblks;
    const uint64_t pol = l2_evict_first_policy();

    float acc = 0.0f;
    for (uint32_t k = lane * 8u; k < K; k += 256u) {
        const uint2 q = ld_evict_first_u2(wp + k, pol);
        const uint4 xv = __ldg((const uint4*)(xp + k));
        const float p = int8_oct_dot_x(q.x, q.y, bf16_u2_to_f4(xv.x, xv.y), bf16_u2_to_f4(xv.z, xv.w));
        acc = fmaf(p, __ldg(sp + (k >> 7)), acc);
    }
    acc = warp_sum(acc);
    if (lane == 0u) {
        if constexpr (sizeof(OutT) == 4) y[(size_t)m * N + r] = acc;
        else y[(size_t)m * N + r] = f32_to_bf16(acc);
    }
}

__global__ void __launch_bounds__(128) k_int8_gemv_attn_fused(
    const __nv_bfloat16* __restrict__ x,
    const int8_t* __restrict__ wq,    const float* __restrict__ sq,
    const int8_t* __restrict__ wr,    const float* __restrict__ sr,
    const int8_t* __restrict__ wgate, const float* __restrict__ sgate,
    const __nv_bfloat16* __restrict__ wsink,
    const int8_t* __restrict__ wk,    const float* __restrict__ sk,
    const int8_t* __restrict__ wv,    const float* __restrict__ sv,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ r_out,
    __nv_bfloat16* __restrict__ gate_out,
    float* __restrict__ sink_out,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out,
    uint32_t total_pairs)
{
    constexpr uint32_t NBLKS = INK2_H / 128u; /* 18 */
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t pair = blockIdx.x * 4u + warp;
    if (pair >= total_pairs) return;

    const uint32_t row_glob = pair * 2u;
    const uint64_t pol = l2_evict_first_policy();

    if (row_glob >= 6528u && row_glob < 6552u) {
        const uint32_t lr0 = row_glob - 6528u;
        const __nv_bfloat16* wp0 = wsink + (size_t)lr0 * INK2_H;
        const __nv_bfloat16* wp1 = wp0 + INK2_H;
        float a0 = 0.0f, a1 = 0.0f;
        #pragma unroll 1
        for (uint32_t it = 0u; it < 9u; ++it) {
            const uint32_t k = it * 256u + lane * 8u;
            const uint4 xv = __ldg((const uint4*)(x + k));
            const uint4 w0 = ld_evict_first_u4(wp0 + k, pol);
            const uint4 w1 = ld_evict_first_u4(wp1 + k, pol);
            const float4 x0 = bf16_u2_to_f4(xv.x, xv.y);
            const float4 x1 = bf16_u2_to_f4(xv.z, xv.w);
            a0 += bf16_oct_dot(w0, x0, x1);
            a1 += bf16_oct_dot(w1, x0, x1);
        }
        a0 = warp_sum(a0); a1 = warp_sum(a1);
        if (lane == 0u) {
            sink_out[lr0]      = a0;
            sink_out[lr0 + 1u] = a1;
        }
        return;
    }

    const uint8_t* wp0 = nullptr;
    const float*   sp0 = nullptr;
    __nv_bfloat16* dst = nullptr;
    uint32_t lr0 = 0u;

    if (row_glob < 3072u) {
        lr0 = row_glob;
        wp0 = (const uint8_t*)(wq + (size_t)lr0 * INK2_H);
        sp0 = sq + (size_t)lr0 * NBLKS;
        dst = q_out;
    } else if (row_glob < 6144u) {
        lr0 = row_glob - 3072u;
        wp0 = (const uint8_t*)(wgate + (size_t)lr0 * INK2_H);
        sp0 = sgate + (size_t)lr0 * NBLKS;
        dst = gate_out;
    } else if (row_glob < 6528u) {
        lr0 = row_glob - 6144u;
        wp0 = (const uint8_t*)(wr + (size_t)lr0 * INK2_H);
        sp0 = sr + (size_t)lr0 * NBLKS;
        dst = r_out;
    } else if (row_glob < 7576u) {
        lr0 = row_glob - 6552u;
        wp0 = (const uint8_t*)(wk + (size_t)lr0 * INK2_H);
        sp0 = sk + (size_t)lr0 * NBLKS;
        dst = k_out;
    } else {
        lr0 = row_glob - 7576u;
        wp0 = (const uint8_t*)(wv + (size_t)lr0 * INK2_H);
        sp0 = sv + (size_t)lr0 * NBLKS;
        dst = v_out;
    }

    float a0 = 0.0f, a1 = 0.0f;
    int8_2row_accum_k2304_256b(x, wp0, sp0, wp0 + INK2_H, sp0 + NBLKS, lane, pol, a0, a1);

    a0 = warp_sum(a0); a1 = warp_sum(a1);
    if (lane == 0u) {
        dst[lr0]      = f32_to_bf16(a0);
        dst[lr0 + 1u] = f32_to_bf16(a1);
    }
}

__global__ void __launch_bounds__(128) k_int8_gemv_kv_dynw_fused(
    const __nv_bfloat16* __restrict__ x,
    const int8_t* __restrict__ wkv,
    const float* __restrict__ skv,
    const __nv_bfloat16* __restrict__ wwp,
    __nv_bfloat16* __restrict__ kv_out,
    float* __restrict__ dynw_out)
{
    constexpr uint32_t NBLKS = INK2_H / 128u; /* 18 */
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t r0   = (blockIdx.x * 4u + warp) * 2u;
    if (r0 >= (INK2_KV_DIM + 32u)) return;

    const uint64_t pol = l2_evict_first_policy();
    if (r0 >= INK2_KV_DIM) {
        const uint32_t lr0 = r0 - INK2_KV_DIM;
        const __nv_bfloat16* wp0 = wwp + (size_t)lr0 * INK2_H;
        const __nv_bfloat16* wp1 = wp0 + INK2_H;
        float a0 = 0.0f, a1 = 0.0f;
        #pragma unroll 1
        for (uint32_t it = 0u; it < 9u; ++it) {
            const uint32_t k = it * 256u + lane * 8u;
            const uint4 xv = __ldg((const uint4*)(x + k));
            const uint4 w0 = ld_evict_first_u4(wp0 + k, pol);
            const uint4 w1 = ld_evict_first_u4(wp1 + k, pol);
            const float4 x0 = bf16_u2_to_f4(xv.x, xv.y);
            const float4 x1 = bf16_u2_to_f4(xv.z, xv.w);
            a0 += bf16_oct_dot(w0, x0, x1);
            a1 += bf16_oct_dot(w1, x0, x1);
        }
        a0 = warp_sum(a0); a1 = warp_sum(a1);
        if (lane == 0u) {
            dynw_out[lr0]      = a0;
            dynw_out[lr0 + 1u] = a1;
        }
        return;
    }

    const uint8_t* wp0 = (const uint8_t*)(wkv + (size_t)r0 * INK2_H);
    const float*   sp0 = skv + (size_t)r0 * NBLKS;
    float a0 = 0.0f, a1 = 0.0f;
    int8_2row_accum_k2304_256b(x, wp0, sp0, wp0 + INK2_H, sp0 + NBLKS, lane, pol, a0, a1);
    a0 = warp_sum(a0); a1 = warp_sum(a1);
    if (lane == 0u) {
        kv_out[r0]      = f32_to_bf16(a0);
        kv_out[r0 + 1u] = f32_to_bf16(a1);
    }
}

} /* anonymous namespace */

void launch_quantize_bf16_to_int8(const __nv_bfloat16* d_src,
                                  int8_t* d_dst_data,
                                  float* d_dst_scale,
                                  uint32_t N, uint32_t K,
                                  cudaStream_t stream) {
    if (N == 0u || K == 0u) return;
    if (K == 2304u) {
        k_quantize_bf16_to_int8_fixed<2304u, 288u><<<N, 288, 0, stream>>>(d_src, d_dst_data, d_dst_scale, N);
    } else if (K == 3072u) {
        k_quantize_bf16_to_int8_fixed<3072u, 384u><<<N, 384, 0, stream>>>(d_src, d_dst_data, d_dst_scale, N);
    } else {
        k_quantize_bf16_to_int8_generic<<<N, 256, 0, stream>>>(d_src, d_dst_data, d_dst_scale, N, K);
    }
}

void launch_dequant_int8_to_bf16(const int8_t* d_data,
                                 const float* d_scale,
                                 __nv_bfloat16* d_dst,
                                 uint32_t N, uint32_t K,
                                 cudaStream_t stream) {
    if (N == 0u || K == 0u) return;
    if (K == 2304u) {
        k_dequant_int8_to_bf16_fixed<2304u, 4u><<<(N + 3u) / 4u, 288, 0, stream>>>(d_data, d_scale, d_dst, N);
    } else if (K == 3072u) {
        k_dequant_int8_to_bf16_fixed<3072u, 2u><<<(N + 1u) / 2u, 192, 0, stream>>>(d_data, d_scale, d_dst, N);
    } else {
        k_dequant_int8_to_bf16<<<N, 256, 0, stream>>>(d_data, d_scale, d_dst, N, K);
    }
}

void launch_int8_gemv_bf16(const __nv_bfloat16* d_x,
                           const int8_t* d_w,
                           const float* d_scale,
                           __nv_bfloat16* d_y,
                           uint32_t M, uint32_t N, uint32_t K,
                           cudaStream_t stream) {
    if (M == 0u || N == 0u) return;
    if (K == 2304u) {
        dim3 grid((N + 7u) / 8u, M);
        k_int8_gemv_2row_fw_256b<__nv_bfloat16, 2304u><<<grid, 128, 0, stream>>>(d_x, d_w, d_scale, d_y, M, N);
    } else if (K == 3072u) {
        dim3 grid((N + 7u) / 8u, M);
        k_int8_gemv_2row_fw_256b<__nv_bfloat16, 3072u><<<grid, 128, 0, stream>>>(d_x, d_w, d_scale, d_y, M, N);
    } else {
        dim3 grid((N + 3u) / 4u, M);
        k_int8_gemv_generic<__nv_bfloat16><<<grid, 128, 0, stream>>>(d_x, d_w, d_scale, d_y, M, N, K);
    }
}

void launch_int8_gemv_f32(const __nv_bfloat16* d_x,
                          const int8_t* d_w,
                          const float* d_scale,
                          float* d_y,
                          uint32_t M, uint32_t N, uint32_t K,
                          cudaStream_t stream) {
    if (M == 0u || N == 0u) return;
    if (K == 2304u) {
        dim3 grid((N + 7u) / 8u, M);
        k_int8_gemv_2row_fw_256b<float, 2304u><<<grid, 128, 0, stream>>>(d_x, d_w, d_scale, d_y, M, N);
    } else if (K == 3072u) {
        dim3 grid((N + 7u) / 8u, M);
        k_int8_gemv_2row_fw_256b<float, 3072u><<<grid, 128, 0, stream>>>(d_x, d_w, d_scale, d_y, M, N);
    } else {
        dim3 grid((N + 3u) / 4u, M);
        k_int8_gemv_generic<float><<<grid, 128, 0, stream>>>(d_x, d_w, d_scale, d_y, M, N, K);
    }
}

void launch_int8_gemv_attn_fused(const __nv_bfloat16* d_x,
                                 const DenseInt8Weight& wq,
                                 const DenseInt8Weight& wr,
                                 const DenseInt8Weight& wgate,
                                 const __nv_bfloat16* d_wsink,
                                 const DenseInt8Weight* wk,
                                 const DenseInt8Weight* wv,
                                 __nv_bfloat16* d_q_out,
                                 __nv_bfloat16* d_r_out,
                                 __nv_bfloat16* d_gate_out,
                                 float* d_sink_out,
                                 __nv_bfloat16* d_k_out,
                                 __nv_bfloat16* d_v_out,
                                 cudaStream_t stream) {
    const uint32_t total_pairs = (wk != nullptr) ? 4300u : 3276u;
    k_int8_gemv_attn_fused<<<(total_pairs + 3u) / 4u, 128, 0, stream>>>(
        d_x,
        wq.data, wq.scale,
        wr.data, wr.scale,
        wgate.data, wgate.scale,
        d_wsink,
        wk ? wk->data  : nullptr, wk ? wk->scale : nullptr,
        wv ? wv->data  : nullptr, wv ? wv->scale : nullptr,
        d_q_out, d_r_out, d_gate_out, d_sink_out, d_k_out, d_v_out,
        total_pairs);
}

void launch_int8_gemv_kv_dynw_fused(const __nv_bfloat16* d_x,
                                    const DenseInt8Weight& wkv,
                                    const __nv_bfloat16* d_wwp,
                                    __nv_bfloat16* d_kv_out,
                                    float* d_dynw_out,
                                    cudaStream_t stream) {
    const uint32_t total_pairs = (INK2_KV_DIM + 32u) / 2u; /* 528 pairs */
    k_int8_gemv_kv_dynw_fused<<<(total_pairs + 3u) / 4u, 128, 0, stream>>>(
        d_x, wkv.data, wkv.scale, d_wwp, d_kv_out, d_dynw_out);
}

/* ============================================================================
 * 6. Direct Zero-Scratch Small/Medium-Batch (2 <= M <= 128+) SM121 BF16-TC
 *    FP8 & INT8 GEMMs + Fused Attention (4-way/6-way) & KV+DynW Projections
 *    - 256-bit LDG.256 / 128-bit LDG.128 L2::evict_first weight loads (1x read!)
 *    - Bit-exact SM121 PTX PRMT+HADD2.BF16 INT8->BF16 with FP32 blk-128 scales
 *    - Native SM121 cvt.rn.bf16x2.e4m3x2 FP8->BF16 with FP32 row scales
 *    - M <= 16: kw3 (16 rows x 3 K-warps, N<=4096) / nw4 (64 rows x 4 N-warps, N>4096)
 *    - M = 17..128+: 2D warp-tiled tc2d (BM in {32, 64, 128}, zero bank conflicts,
 *      zero s_red, 1x DRAM weight read across all M <= 128!)
 * ============================================================================ */

namespace {

__device__ __forceinline__ uint32_t dense_swiz_k64_u4(uint32_t tok, uint32_t c8) {
    return c8 ^ (tok & 1u);
}

__device__ __forceinline__ uint32_t dense_swiz_sw8(uint32_t row, uint32_t c_u4) {
    return c_u4 ^ (row & 7u);
}

template <uint32_t NS, uint32_t BM>
__device__ __forceinline__ void dense_fp8_mma_step4(
    float (&d0)[NS], float (&d1)[NS], float (&d2)[NS], float (&d3)[NS],
    uint32_t w0, uint32_t w1,
    const uint2 (&s_x)[BM][33], uint32_t g, uint32_t t, uint32_t p,
    uint32_t m_off = 0u)
{
    uint32_t a0, a2, a1, a3;
    e4m3x4_to_bf16x2x2_sm121(w0, a0, a2);
    e4m3x4_to_bf16x2x2_sm121(w1, a1, a3);
    const uint32_t c  = t * 8u + p;
    const uint32_t cs = c ^ ((c & 24u) >> 1);
    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        const uint2 xv = s_x[m_off + ns * 8u + g][cs];
        mma_m16n8k16_bf16_f32(d0[ns], d1[ns], d2[ns], d3[ns], a0, a1, a2, a3, xv.x, xv.y);
    }
}

template <uint32_t NS, uint32_t BM>
__device__ __forceinline__ void dense_int8_mma_step4(
    float (&b0)[NS], float (&b1)[NS], float (&b2)[NS], float (&b3)[NS],
    uint32_t w0, uint32_t w1,
    const uint2 (&s_x)[BM][33], uint32_t g, uint32_t t, uint32_t p,
    uint32_t m_off = 0u)
{
    uint32_t a0, a2, a1, a3;
    int8x4_to_bf16x2x2(w0, a0, a2);
    int8x4_to_bf16x2x2(w1, a1, a3);
    const uint32_t c  = t * 8u + p;
    const uint32_t cs = c ^ ((c & 24u) >> 1);
    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        const uint2 xv = s_x[m_off + ns * 8u + g][cs];
        mma_m16n8k16_bf16_f32(b0[ns], b1[ns], b2[ns], b3[ns], a0, a1, a2, a3, xv.x, xv.y);
    }
}

/* Cooperative 16B (uint4) activation tile loader into swizzled s_x[BM][33] (128 BF16s/row) */
template <uint32_t BM, uint32_t THREADS, uint32_t K_FIXED>
__device__ __forceinline__ void load_sx_k128_u4(
    uint2 (&s_x)[BM][33],
    const __nv_bfloat16* __restrict__ x,
    uint32_t m0, uint32_t nm, uint32_t k0, uint32_t tid)
{
    #pragma unroll
    for (uint32_t idx = tid; idx < BM * 16u; idx += THREADS) {
        const uint32_t tok = idx >> 4;
        const uint32_t c0  = (idx & 15u) << 1;
        const uint32_t cs0 = c0 ^ ((c0 & 24u) >> 1);
        if (tok < nm) {
            const uint4 xv = *(const uint4*)(x + (size_t)(m0 + tok) * K_FIXED + k0 + c0 * 4u);
            s_x[tok][cs0]      = make_uint2(xv.x, xv.y);
            s_x[tok][cs0 + 1u] = make_uint2(xv.z, xv.w);
        } else {
            s_x[tok][cs0]      = make_uint2(0u, 0u);
            s_x[tok][cs0 + 1u] = make_uint2(0u, 0u);
        }
    }
}

/* Cooperative 8-bit weight tile loader into conflict-free s_w[BN][33] (128 bytes/row) */
template <uint32_t BN, uint32_t THREADS, uint32_t K_FIXED>
__device__ __forceinline__ void load_sw_k128_u8(
    uint32_t (&s_w)[BN][33],
    const uint8_t* __restrict__ w,
    uint32_t bn0, uint32_t N, uint32_t k0, uint32_t tid,
    bool evict, uint64_t pol)
{
    static_assert(THREADS == BN * 2u || THREADS == BN * 4u || THREADS == BN * 8u, "THREADS must be 2*BN, 4*BN or 8*BN");
    if constexpr (THREADS == BN * 4u) {
        const uint32_t w_row = tid >> 2;
        const uint32_t w_t   = tid & 3u;
        const uint32_t g_row = bn0 + w_row;
        uint4 wa = make_uint4(0u, 0u, 0u, 0u), wb = make_uint4(0u, 0u, 0u, 0u);
        if (g_row < N) {
            const uint8_t* ptr = w + (size_t)g_row * K_FIXED + k0 + w_t * 32u;
            if (evict) ld_evict_first_256b_u8(ptr, pol, wa, wb);
            else       ld_stream_256b_u8(ptr, wa, wb);
        }
        const uint32_t col = w_t * 8u;
        s_w[w_row][col + 0u] = wa.x;
        s_w[w_row][col + 1u] = wa.y;
        s_w[w_row][col + 2u] = wa.z;
        s_w[w_row][col + 3u] = wa.w;
        s_w[w_row][col + 4u] = wb.x;
        s_w[w_row][col + 5u] = wb.y;
        s_w[w_row][col + 6u] = wb.z;
        s_w[w_row][col + 7u] = wb.w;
    } else if constexpr (THREADS == BN * 2u) {
        #pragma unroll
        for (uint32_t it = 0u; it < 2u; ++it) {
            const uint32_t idx   = tid + it * THREADS;
            const uint32_t w_row = idx >> 2;
            const uint32_t w_t   = idx & 3u;
            const uint32_t g_row = bn0 + w_row;
            uint4 wa = make_uint4(0u, 0u, 0u, 0u), wb = make_uint4(0u, 0u, 0u, 0u);
            if (g_row < N) {
                const uint8_t* ptr = w + (size_t)g_row * K_FIXED + k0 + w_t * 32u;
                if (evict) ld_evict_first_256b_u8(ptr, pol, wa, wb);
                else       ld_stream_256b_u8(ptr, wa, wb);
            }
            const uint32_t col = w_t * 8u;
            s_w[w_row][col + 0u] = wa.x;
            s_w[w_row][col + 1u] = wa.y;
            s_w[w_row][col + 2u] = wa.z;
            s_w[w_row][col + 3u] = wa.w;
            s_w[w_row][col + 4u] = wb.x;
            s_w[w_row][col + 5u] = wb.y;
            s_w[w_row][col + 6u] = wb.z;
            s_w[w_row][col + 7u] = wb.w;
        }
    } else {
        const uint32_t w_row = tid >> 3;
        const uint32_t w_c   = tid & 7u;
        const uint32_t g_row = bn0 + w_row;
        uint4 wv = make_uint4(0u, 0u, 0u, 0u);
        if (g_row < N) {
            const uint8_t* ptr = w + (size_t)g_row * K_FIXED + k0 + w_c * 16u;
            wv = evict ? ld_evict_first_u4(ptr, pol) : ld_cs_u4(ptr);
        }
        const uint32_t col = w_c * 4u;
        s_w[w_row][col + 0u] = wv.x;
        s_w[w_row][col + 1u] = wv.y;
        s_w[w_row][col + 2u] = wv.z;
        s_w[w_row][col + 3u] = wv.w;
    }
}

/* Large-N (unembed N=200058) FP8 BF16-TC GEMM: 64 rows/CTA (4 N-warps), K_TILE=128, LDG.256 (BM in {8,16,32}) */
template <typename OutT, uint32_t BM, uint32_t K_FIXED>
__global__ void __launch_bounds__(128) k_fp8_gemm_small_tc_nw4(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w,
    const float* __restrict__ scale,
    OutT* __restrict__ y,
    uint32_t M, uint32_t N)
{
    constexpr uint32_t NS = BM / 8u;
    const uint32_t m0 = blockIdx.y * BM;
    if (m0 >= M) return;
    const uint32_t nm = (M - m0 < BM) ? (M - m0) : BM;

    const uint32_t tid  = threadIdx.x;
    const uint32_t nw   = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    const uint32_t r0 = blockIdx.x * 64u + nw * 16u + g;
    const uint32_t r1 = r0 + 8u;
    const bool valid_r0 = (r0 < N);
    const bool valid_r1 = (r1 < N);

    __shared__ uint2 s_x[BM][33];

    float d0[NS], d1[NS], d2[NS], d3[NS];
    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        d0[ns] = 0.0f; d1[ns] = 0.0f; d2[ns] = 0.0f; d3[ns] = 0.0f;
    }

    const bool evict = (gridDim.y == 1u);
    const uint64_t pol = l2_evict_first_policy();
    const uint8_t* wp0 = valid_r0 ? (w + (size_t)r0 * K_FIXED) : nullptr;
    const uint8_t* wp1 = valid_r1 ? (w + (size_t)r1 * K_FIXED) : nullptr;

    for (uint32_t k0 = 0u; k0 < K_FIXED; k0 += 128u) {
        const uint32_t k_lane = k0 + t * 32u;
        uint4 w0a = make_uint4(0u, 0u, 0u, 0u), w0b = make_uint4(0u, 0u, 0u, 0u);
        uint4 w1a = make_uint4(0u, 0u, 0u, 0u), w1b = make_uint4(0u, 0u, 0u, 0u);
        if (valid_r0) {
            if (evict) ld_evict_first_256b_u8(wp0 + k_lane, pol, w0a, w0b);
            else       ld_stream_256b_u8(wp0 + k_lane, w0a, w0b);
        }
        if (valid_r1) {
            if (evict) ld_evict_first_256b_u8(wp1 + k_lane, pol, w1a, w1b);
            else       ld_stream_256b_u8(wp1 + k_lane, w1a, w1b);
        }

        load_sx_k128_u4<BM, 128u, K_FIXED>(s_x, x, m0, nm, k0, tid);
        __syncthreads();

        dense_fp8_mma_step4(d0, d1, d2, d3, w0a.x, w1a.x, s_x, g, t, 0u);
        dense_fp8_mma_step4(d0, d1, d2, d3, w0a.y, w1a.y, s_x, g, t, 1u);
        dense_fp8_mma_step4(d0, d1, d2, d3, w0a.z, w1a.z, s_x, g, t, 2u);
        dense_fp8_mma_step4(d0, d1, d2, d3, w0a.w, w1a.w, s_x, g, t, 3u);
        dense_fp8_mma_step4(d0, d1, d2, d3, w0b.x, w1b.x, s_x, g, t, 4u);
        dense_fp8_mma_step4(d0, d1, d2, d3, w0b.y, w1b.y, s_x, g, t, 5u);
        dense_fp8_mma_step4(d0, d1, d2, d3, w0b.z, w1b.z, s_x, g, t, 6u);
        dense_fp8_mma_step4(d0, d1, d2, d3, w0b.w, w1b.w, s_x, g, t, 7u);
        __syncthreads();
    }

    const float sc0 = valid_r0 ? scale[r0] : 0.0f;
    const float sc1 = valid_r1 ? scale[r1] : 0.0f;
    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        const uint32_t ta = ns * 8u + t * 2u;
        const uint32_t tb = ta + 1u;
        if (ta < nm) {
            const size_t row_off = (size_t)(m0 + ta) * N;
            if constexpr (sizeof(OutT) == 4) {
                if (valid_r0) y[row_off + r0] = d0[ns] * sc0;
                if (valid_r1) y[row_off + r1] = d2[ns] * sc1;
            } else {
                if (valid_r0) y[row_off + r0] = f32_to_bf16(d0[ns] * sc0);
                if (valid_r1) y[row_off + r1] = f32_to_bf16(d2[ns] * sc1);
            }
        }
        if (tb < nm) {
            const size_t row_off = (size_t)(m0 + tb) * N;
            if constexpr (sizeof(OutT) == 4) {
                if (valid_r0) y[row_off + r0] = d1[ns] * sc0;
                if (valid_r1) y[row_off + r1] = d3[ns] * sc1;
            } else {
                if (valid_r0) y[row_off + r0] = f32_to_bf16(d1[ns] * sc0);
                if (valid_r1) y[row_off + r1] = f32_to_bf16(d3[ns] * sc1);
            }
        }
    }
}

/* 2D Warp-Tiled FP8 BF16-TC GEMM for M = 17..128+ (1x weight read, zero s_red, zero bank conflicts) */
template <typename OutT, uint32_t BN, uint32_t BM, uint32_t NW, uint32_t MW, uint32_t K_FIXED>
__global__ void __launch_bounds__(NW * MW * 32u) k_fp8_gemm_small_tc_2d(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w,
    const float* __restrict__ scale,
    OutT* __restrict__ y,
    uint32_t M, uint32_t N)
{
    constexpr uint32_t THREADS = NW * MW * 32u;
    constexpr uint32_t BM_W    = BM / MW;
    constexpr uint32_t NS      = BM_W / 8u;
    static_assert(BN == NW * 16u, "BN must equal NW * 16");

    const uint32_t bn0 = blockIdx.x * BN;
    const uint32_t m0  = blockIdx.y * BM;
    if (bn0 >= N || m0 >= M) return;
    const uint32_t nm = (M - m0 < BM) ? (M - m0) : BM;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t nw   = warp % NW;
    const uint32_t mw   = warp / NW;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    const uint32_t r0_loc = nw * 16u + g;
    const uint32_t r1_loc = r0_loc + 8u;
    const uint32_t r0     = bn0 + r0_loc;
    const uint32_t r1     = bn0 + r1_loc;
    const bool valid_r0   = (r0 < N);
    const bool valid_r1   = (r1 < N);
    const uint32_t m_off  = mw * BM_W;

    __shared__ uint2    s_x[BM][33];
    __shared__ uint32_t s_w[BN][33];

    float d0[NS], d1[NS], d2[NS], d3[NS];
    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        d0[ns] = 0.0f; d1[ns] = 0.0f; d2[ns] = 0.0f; d3[ns] = 0.0f;
    }

    const bool evict = (gridDim.y == 1u);
    const uint64_t pol = l2_evict_first_policy();

    for (uint32_t k0 = 0u; k0 < K_FIXED; k0 += 128u) {
        load_sw_k128_u8<BN, THREADS, K_FIXED>(s_w, w, bn0, N, k0, tid, evict, pol);
        load_sx_k128_u4<BM, THREADS, K_FIXED>(s_x, x, m0, nm, k0, tid);
        __syncthreads();

        const uint32_t kcol = t * 8u;
        #pragma unroll
        for (uint32_t p = 0u; p < 8u; ++p) {
            const uint32_t w0 = s_w[r0_loc][kcol + p];
            const uint32_t w1 = s_w[r1_loc][kcol + p];
            dense_fp8_mma_step4(d0, d1, d2, d3, w0, w1, s_x, g, t, p, m_off);
        }
        __syncthreads();
    }

    const float sc0 = valid_r0 ? scale[r0] : 0.0f;
    const float sc1 = valid_r1 ? scale[r1] : 0.0f;
    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        const uint32_t ta = m_off + ns * 8u + t * 2u;
        const uint32_t tb = ta + 1u;
        if (ta < nm) {
            const size_t row_off = (size_t)(m0 + ta) * N;
            if constexpr (sizeof(OutT) == 4) {
                if (valid_r0) y[row_off + r0] = d0[ns] * sc0;
                if (valid_r1) y[row_off + r1] = d2[ns] * sc1;
            } else {
                if (valid_r0) y[row_off + r0] = f32_to_bf16(d0[ns] * sc0);
                if (valid_r1) y[row_off + r1] = f32_to_bf16(d2[ns] * sc1);
            }
        }
        if (tb < nm) {
            const size_t row_off = (size_t)(m0 + tb) * N;
            if constexpr (sizeof(OutT) == 4) {
                if (valid_r0) y[row_off + r0] = d1[ns] * sc0;
                if (valid_r1) y[row_off + r1] = d3[ns] * sc1;
            } else {
                if (valid_r0) y[row_off + r0] = f32_to_bf16(d1[ns] * sc0);
                if (valid_r1) y[row_off + r1] = f32_to_bf16(d3[ns] * sc1);
            }
        }
    }
}

/* Medium-N (N <= 4096, M <= 16) FP8 BF16-TC GEMM: 16 rows/CTA x 3 K-warps (96 th), K_TILE=128/warp = 384/iter */
template <typename OutT, uint32_t BM, uint32_t K_FIXED>
__global__ void __launch_bounds__(96) k_fp8_gemm_small_tc_kw3(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w,
    const float* __restrict__ scale,
    OutT* __restrict__ y,
    uint32_t M, uint32_t N)
{
    constexpr uint32_t NS = BM / 8u;
    const uint32_t m0 = blockIdx.y * BM;
    if (m0 >= M) return;
    const uint32_t nm = (M - m0 < BM) ? (M - m0) : BM;

    const uint32_t tid  = threadIdx.x;
    const uint32_t kw   = tid >> 5; /* 0..2 */
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    const uint32_t r_base = blockIdx.x * 16u;
    const uint32_t r0 = r_base + g;
    const uint32_t r1 = r0 + 8u;
    const bool valid_r0 = (r0 < N);
    const bool valid_r1 = (r1 < N);

    __shared__ uint2 s_x[3][BM][33];
    __shared__ float s_red[3][16][BM];

    float d0[NS], d1[NS], d2[NS], d3[NS];
    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        d0[ns] = 0.0f; d1[ns] = 0.0f; d2[ns] = 0.0f; d3[ns] = 0.0f;
    }

    const bool evict = (gridDim.y == 1u);
    const uint64_t pol = l2_evict_first_policy();
    const uint8_t* wp0 = valid_r0 ? (w + (size_t)r0 * K_FIXED) : nullptr;
    const uint8_t* wp1 = valid_r1 ? (w + (size_t)r1 * K_FIXED) : nullptr;

    for (uint32_t k0 = kw * 128u; k0 < K_FIXED; k0 += 384u) {
        const uint32_t k_lane = k0 + t * 32u;
        uint4 w0a = make_uint4(0u, 0u, 0u, 0u), w0b = make_uint4(0u, 0u, 0u, 0u);
        uint4 w1a = make_uint4(0u, 0u, 0u, 0u), w1b = make_uint4(0u, 0u, 0u, 0u);
        if (valid_r0) {
            if (evict) ld_evict_first_256b_u8(wp0 + k_lane, pol, w0a, w0b);
            else       ld_stream_256b_u8(wp0 + k_lane, w0a, w0b);
        }
        if (valid_r1) {
            if (evict) ld_evict_first_256b_u8(wp1 + k_lane, pol, w1a, w1b);
            else       ld_stream_256b_u8(wp1 + k_lane, w1a, w1b);
        }

        load_sx_k128_u4<BM, 32u, K_FIXED>(s_x[kw], x, m0, nm, k0, lane);
        __syncwarp();

        dense_fp8_mma_step4(d0, d1, d2, d3, w0a.x, w1a.x, s_x[kw], g, t, 0u);
        dense_fp8_mma_step4(d0, d1, d2, d3, w0a.y, w1a.y, s_x[kw], g, t, 1u);
        dense_fp8_mma_step4(d0, d1, d2, d3, w0a.z, w1a.z, s_x[kw], g, t, 2u);
        dense_fp8_mma_step4(d0, d1, d2, d3, w0a.w, w1a.w, s_x[kw], g, t, 3u);
        dense_fp8_mma_step4(d0, d1, d2, d3, w0b.x, w1b.x, s_x[kw], g, t, 4u);
        dense_fp8_mma_step4(d0, d1, d2, d3, w0b.y, w1b.y, s_x[kw], g, t, 5u);
        dense_fp8_mma_step4(d0, d1, d2, d3, w0b.z, w1b.z, s_x[kw], g, t, 6u);
        dense_fp8_mma_step4(d0, d1, d2, d3, w0b.w, w1b.w, s_x[kw], g, t, 7u);
        __syncwarp();
    }

    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        const uint32_t ta = ns * 8u + t * 2u;
        s_red[kw][g][ta]          = d0[ns];
        s_red[kw][g][ta + 1u]     = d1[ns];
        s_red[kw][g + 8u][ta]     = d2[ns];
        s_red[kw][g + 8u][ta + 1u] = d3[ns];
    }
    __syncthreads();

    for (uint32_t idx = tid; idx < 16u * BM; idx += 96u) {
        const uint32_t r_loc = idx / BM;
        const uint32_t tok   = idx % BM;
        const uint32_t r     = r_base + r_loc;
        if (r < N && tok < nm) {
            const float val = (s_red[0][r_loc][tok] + s_red[1][r_loc][tok] + s_red[2][r_loc][tok]) * scale[r];
            if constexpr (sizeof(OutT) == 4) y[(size_t)(m0 + tok) * N + r] = val;
            else y[(size_t)(m0 + tok) * N + r] = f32_to_bf16(val);
        }
    }
}

/* Large-N (unembed N=200058) INT8 blk-128 BF16-TC GEMM: 64 rows/CTA (4 N-warps), K_TILE=128 (BM in {8,16,32})
 * Preloads 64 x NBLKS scales via coalesced L2::evict_first into SMEM + double-buffers s_x for BM<=16 (halves syncs!). */
template <typename OutT, uint32_t BM, uint32_t K_FIXED>
__global__ void __launch_bounds__(128) k_int8_gemm_small_tc_nw4(
    const __nv_bfloat16* __restrict__ x,
    const int8_t* __restrict__ w,
    const float* __restrict__ scale,
    OutT* __restrict__ y,
    uint32_t M, uint32_t N)
{
    constexpr uint32_t NS    = BM / 8u;
    constexpr uint32_t NBLKS = K_FIXED / 128u;
    constexpr uint32_t NBUF  = (BM <= 16u) ? 2u : 1u;
    const uint32_t m0 = blockIdx.y * BM;
    if (m0 >= M) return;
    const uint32_t nm = (M - m0 < BM) ? (M - m0) : BM;

    const uint32_t tid  = threadIdx.x;
    const uint32_t nw   = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    const uint32_t bn0 = blockIdx.x * 64u;
    const uint32_t r0_loc = nw * 16u + g;
    const uint32_t r1_loc = r0_loc + 8u;
    const uint32_t r0 = bn0 + r0_loc;
    const uint32_t r1 = bn0 + r1_loc;
    const bool valid_r0 = (r0 < N);
    const bool valid_r1 = (r1 < N);

    __shared__ uint2 s_x[NBUF][BM][33];
    __shared__ float s_sc[64][NBLKS];

    const bool evict = (gridDim.y == 1u);
    const uint64_t pol = l2_evict_first_policy();

    /* Coalesced L2::evict_first preload of all 64 * NBLKS scales into SMEM (zero scale DRAM traffic in K-loop!) */
    if (bn0 + 64u <= N) {
        const uint4* src_v4 = reinterpret_cast<const uint4*>(scale + (size_t)bn0 * NBLKS);
        uint4* dst_v4 = reinterpret_cast<uint4*>(&s_sc[0][0]);
        constexpr uint32_t NV4 = (64u * NBLKS) / 4u;
        for (uint32_t idx = tid; idx < NV4; idx += 128u) {
            dst_v4[idx] = evict ? ld_evict_first_u4(src_v4 + idx, pol) : ld_cs_u4(src_v4 + idx);
        }
    } else {
        for (uint32_t idx = tid; idx < 64u * NBLKS; idx += 128u) {
            const uint32_t lr = idx / NBLKS;
            const uint32_t lb = idx % NBLKS;
            const uint32_t gr = bn0 + lr;
            s_sc[lr][lb] = (gr < N) ? __ldg(scale + (size_t)gr * NBLKS + lb) : 0.0f;
        }
    }

    float d0[NS], d1[NS], d2[NS], d3[NS];
    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        d0[ns] = 0.0f; d1[ns] = 0.0f; d2[ns] = 0.0f; d3[ns] = 0.0f;
    }

    const uint8_t* wp0 = valid_r0 ? (const uint8_t*)(w + (size_t)r0 * K_FIXED) : nullptr;
    const uint8_t* wp1 = valid_r1 ? (const uint8_t*)(w + (size_t)r1 * K_FIXED) : nullptr;

    for (uint32_t k0 = 0u; k0 < K_FIXED; k0 += 128u) {
        const uint32_t blk    = k0 >> 7;
        const uint32_t buf    = (NBUF == 2u) ? (blk & 1u) : 0u;
        const uint32_t k_lane = k0 + t * 32u;
        uint4 w0a = make_uint4(0u, 0u, 0u, 0u), w0b = make_uint4(0u, 0u, 0u, 0u);
        uint4 w1a = make_uint4(0u, 0u, 0u, 0u), w1b = make_uint4(0u, 0u, 0u, 0u);
        if (valid_r0) {
            if (evict) ld_evict_first_256b_u8(wp0 + k_lane, pol, w0a, w0b);
            else       ld_stream_256b_u8(wp0 + k_lane, w0a, w0b);
        }
        if (valid_r1) {
            if (evict) ld_evict_first_256b_u8(wp1 + k_lane, pol, w1a, w1b);
            else       ld_stream_256b_u8(wp1 + k_lane, w1a, w1b);
        }

        load_sx_k128_u4<BM, 128u, K_FIXED>(s_x[buf], x, m0, nm, k0, tid);
        __syncthreads();

        const float sc0 = s_sc[r0_loc][blk];
        const float sc1 = s_sc[r1_loc][blk];

        float b0[NS], b1[NS], b2[NS], b3[NS];
        #pragma unroll
        for (uint32_t ns = 0u; ns < NS; ++ns) {
            b0[ns] = 0.0f; b1[ns] = 0.0f; b2[ns] = 0.0f; b3[ns] = 0.0f;
        }
        dense_int8_mma_step4(b0, b1, b2, b3, w0a.x, w1a.x, s_x[buf], g, t, 0u);
        dense_int8_mma_step4(b0, b1, b2, b3, w0a.y, w1a.y, s_x[buf], g, t, 1u);
        dense_int8_mma_step4(b0, b1, b2, b3, w0a.z, w1a.z, s_x[buf], g, t, 2u);
        dense_int8_mma_step4(b0, b1, b2, b3, w0a.w, w1a.w, s_x[buf], g, t, 3u);
        dense_int8_mma_step4(b0, b1, b2, b3, w0b.x, w1b.x, s_x[buf], g, t, 4u);
        dense_int8_mma_step4(b0, b1, b2, b3, w0b.y, w1b.y, s_x[buf], g, t, 5u);
        dense_int8_mma_step4(b0, b1, b2, b3, w0b.z, w1b.z, s_x[buf], g, t, 6u);
        dense_int8_mma_step4(b0, b1, b2, b3, w0b.w, w1b.w, s_x[buf], g, t, 7u);
        #pragma unroll
        for (uint32_t ns = 0u; ns < NS; ++ns) {
            d0[ns] = fmaf(b0[ns], sc0, d0[ns]);
            d1[ns] = fmaf(b1[ns], sc0, d1[ns]);
            d2[ns] = fmaf(b2[ns], sc1, d2[ns]);
            d3[ns] = fmaf(b3[ns], sc1, d3[ns]);
        }
        if constexpr (NBUF == 1u) {
            __syncthreads();
        }
    }

    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        const uint32_t ta = ns * 8u + t * 2u;
        const uint32_t tb = ta + 1u;
        if (ta < nm) {
            const size_t row_off = (size_t)(m0 + ta) * N;
            if constexpr (sizeof(OutT) == 4) {
                if (valid_r0) y[row_off + r0] = d0[ns];
                if (valid_r1) y[row_off + r1] = d2[ns];
            } else {
                if (valid_r0) y[row_off + r0] = f32_to_bf16(d0[ns]);
                if (valid_r1) y[row_off + r1] = f32_to_bf16(d2[ns]);
            }
        }
        if (tb < nm) {
            const size_t row_off = (size_t)(m0 + tb) * N;
            if constexpr (sizeof(OutT) == 4) {
                if (valid_r0) y[row_off + r0] = d1[ns];
                if (valid_r1) y[row_off + r1] = d3[ns];
            } else {
                if (valid_r0) y[row_off + r0] = f32_to_bf16(d1[ns]);
                if (valid_r1) y[row_off + r1] = f32_to_bf16(d3[ns]);
            }
        }
    }
}

/* 2D Warp-Tiled INT8 blk-128 BF16-TC GEMM for M = 17..128+ (1x weight read, zero s_red, zero bank conflicts) */
template <typename OutT, uint32_t BN, uint32_t BM, uint32_t NW, uint32_t MW, uint32_t K_FIXED>
__global__ void __launch_bounds__(NW * MW * 32u) k_int8_gemm_small_tc_2d(
    const __nv_bfloat16* __restrict__ x,
    const int8_t* __restrict__ w,
    const float* __restrict__ scale,
    OutT* __restrict__ y,
    uint32_t M, uint32_t N)
{
    constexpr uint32_t THREADS = NW * MW * 32u;
    constexpr uint32_t BM_W    = BM / MW;
    constexpr uint32_t NS      = BM_W / 8u;
    constexpr uint32_t NBLKS   = K_FIXED / 128u;
    static_assert(BN == NW * 16u, "BN must equal NW * 16");

    const uint32_t bn0 = blockIdx.x * BN;
    const uint32_t m0  = blockIdx.y * BM;
    if (bn0 >= N || m0 >= M) return;
    const uint32_t nm = (M - m0 < BM) ? (M - m0) : BM;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t nw   = warp % NW;
    const uint32_t mw   = warp / NW;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    const uint32_t r0_loc = nw * 16u + g;
    const uint32_t r1_loc = r0_loc + 8u;
    const uint32_t r0     = bn0 + r0_loc;
    const uint32_t r1     = bn0 + r1_loc;
    const bool valid_r0   = (r0 < N);
    const bool valid_r1   = (r1 < N);
    const uint32_t m_off  = mw * BM_W;

    const float* sp0 = valid_r0 ? (scale + (size_t)r0 * NBLKS) : nullptr;
    const float* sp1 = valid_r1 ? (scale + (size_t)r1 * NBLKS) : nullptr;

    __shared__ uint2    s_x[BM][33];
    __shared__ uint32_t s_w[BN][33];

    float d0[NS], d1[NS], d2[NS], d3[NS];
    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        d0[ns] = 0.0f; d1[ns] = 0.0f; d2[ns] = 0.0f; d3[ns] = 0.0f;
    }

    const bool evict = (gridDim.y == 1u);
    const uint64_t pol = l2_evict_first_policy();
    const uint8_t* w_u8 = (const uint8_t*)w;

    for (uint32_t k0 = 0u; k0 < K_FIXED; k0 += 128u) {
        const uint32_t blk = k0 >> 7;
        load_sw_k128_u8<BN, THREADS, K_FIXED>(s_w, w_u8, bn0, N, k0, tid, evict, pol);
        const float sc0 = valid_r0 ? __ldg(sp0 + blk) : 0.0f;
        const float sc1 = valid_r1 ? __ldg(sp1 + blk) : 0.0f;
        load_sx_k128_u4<BM, THREADS, K_FIXED>(s_x, x, m0, nm, k0, tid);
        __syncthreads();

        float b0[NS], b1[NS], b2[NS], b3[NS];
        #pragma unroll
        for (uint32_t ns = 0u; ns < NS; ++ns) {
            b0[ns] = 0.0f; b1[ns] = 0.0f; b2[ns] = 0.0f; b3[ns] = 0.0f;
        }
        const uint32_t kcol = t * 8u;
        #pragma unroll
        for (uint32_t p = 0u; p < 8u; ++p) {
            const uint32_t w0 = s_w[r0_loc][kcol + p];
            const uint32_t w1 = s_w[r1_loc][kcol + p];
            dense_int8_mma_step4(b0, b1, b2, b3, w0, w1, s_x, g, t, p, m_off);
        }
        #pragma unroll
        for (uint32_t ns = 0u; ns < NS; ++ns) {
            d0[ns] = fmaf(b0[ns], sc0, d0[ns]);
            d1[ns] = fmaf(b1[ns], sc0, d1[ns]);
            d2[ns] = fmaf(b2[ns], sc1, d2[ns]);
            d3[ns] = fmaf(b3[ns], sc1, d3[ns]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        const uint32_t ta = m_off + ns * 8u + t * 2u;
        const uint32_t tb = ta + 1u;
        if (ta < nm) {
            const size_t row_off = (size_t)(m0 + ta) * N;
            if constexpr (sizeof(OutT) == 4) {
                if (valid_r0) y[row_off + r0] = d0[ns];
                if (valid_r1) y[row_off + r1] = d2[ns];
            } else {
                if (valid_r0) y[row_off + r0] = f32_to_bf16(d0[ns]);
                if (valid_r1) y[row_off + r1] = f32_to_bf16(d2[ns]);
            }
        }
        if (tb < nm) {
            const size_t row_off = (size_t)(m0 + tb) * N;
            if constexpr (sizeof(OutT) == 4) {
                if (valid_r0) y[row_off + r0] = d1[ns];
                if (valid_r1) y[row_off + r1] = d3[ns];
            } else {
                if (valid_r0) y[row_off + r0] = f32_to_bf16(d1[ns]);
                if (valid_r1) y[row_off + r1] = f32_to_bf16(d3[ns]);
            }
        }
    }
}

/* Medium-N (N <= 4096, M <= 16) INT8 blk-128 BF16-TC GEMM: 16 rows/CTA x 3 K-warps (96 th) */
template <typename OutT, uint32_t BM, uint32_t K_FIXED>
__global__ void __launch_bounds__(96) k_int8_gemm_small_tc_kw3(
    const __nv_bfloat16* __restrict__ x,
    const int8_t* __restrict__ w,
    const float* __restrict__ scale,
    OutT* __restrict__ y,
    uint32_t M, uint32_t N)
{
    constexpr uint32_t NS    = BM / 8u;
    constexpr uint32_t NBLKS = K_FIXED / 128u;
    const uint32_t m0 = blockIdx.y * BM;
    if (m0 >= M) return;
    const uint32_t nm = (M - m0 < BM) ? (M - m0) : BM;

    const uint32_t tid  = threadIdx.x;
    const uint32_t kw   = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    const uint32_t r_base = blockIdx.x * 16u;
    const uint32_t r0 = r_base + g;
    const uint32_t r1 = r0 + 8u;
    const bool valid_r0 = (r0 < N);
    const bool valid_r1 = (r1 < N);

    __shared__ uint2 s_x[3][BM][33];
    __shared__ float s_red[3][16][BM];

    float d0[NS], d1[NS], d2[NS], d3[NS];
    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        d0[ns] = 0.0f; d1[ns] = 0.0f; d2[ns] = 0.0f; d3[ns] = 0.0f;
    }

    const bool evict = (gridDim.y == 1u);
    const uint64_t pol = l2_evict_first_policy();
    const uint8_t* wp0 = valid_r0 ? (const uint8_t*)(w + (size_t)r0 * K_FIXED) : nullptr;
    const uint8_t* wp1 = valid_r1 ? (const uint8_t*)(w + (size_t)r1 * K_FIXED) : nullptr;
    const float*   sp0 = valid_r0 ? (scale + (size_t)r0 * NBLKS) : nullptr;
    const float*   sp1 = valid_r1 ? (scale + (size_t)r1 * NBLKS) : nullptr;

    for (uint32_t k0 = kw * 128u; k0 < K_FIXED; k0 += 384u) {
        const uint32_t blk    = k0 >> 7;
        const uint32_t k_lane = k0 + t * 32u;
        uint4 w0a = make_uint4(0u, 0u, 0u, 0u), w0b = make_uint4(0u, 0u, 0u, 0u);
        uint4 w1a = make_uint4(0u, 0u, 0u, 0u), w1b = make_uint4(0u, 0u, 0u, 0u);
        float sc0 = 0.0f, sc1 = 0.0f;
        if (valid_r0) {
            if (evict) ld_evict_first_256b_u8(wp0 + k_lane, pol, w0a, w0b);
            else       ld_stream_256b_u8(wp0 + k_lane, w0a, w0b);
            sc0 = __ldg(sp0 + blk);
        }
        if (valid_r1) {
            if (evict) ld_evict_first_256b_u8(wp1 + k_lane, pol, w1a, w1b);
            else       ld_stream_256b_u8(wp1 + k_lane, w1a, w1b);
            sc1 = __ldg(sp1 + blk);
        }

        load_sx_k128_u4<BM, 32u, K_FIXED>(s_x[kw], x, m0, nm, k0, lane);
        __syncwarp();

        float b0[NS], b1[NS], b2[NS], b3[NS];
        #pragma unroll
        for (uint32_t ns = 0u; ns < NS; ++ns) {
            b0[ns] = 0.0f; b1[ns] = 0.0f; b2[ns] = 0.0f; b3[ns] = 0.0f;
        }
        dense_int8_mma_step4(b0, b1, b2, b3, w0a.x, w1a.x, s_x[kw], g, t, 0u);
        dense_int8_mma_step4(b0, b1, b2, b3, w0a.y, w1a.y, s_x[kw], g, t, 1u);
        dense_int8_mma_step4(b0, b1, b2, b3, w0a.z, w1a.z, s_x[kw], g, t, 2u);
        dense_int8_mma_step4(b0, b1, b2, b3, w0a.w, w1a.w, s_x[kw], g, t, 3u);
        dense_int8_mma_step4(b0, b1, b2, b3, w0b.x, w1b.x, s_x[kw], g, t, 4u);
        dense_int8_mma_step4(b0, b1, b2, b3, w0b.y, w1b.y, s_x[kw], g, t, 5u);
        dense_int8_mma_step4(b0, b1, b2, b3, w0b.z, w1b.z, s_x[kw], g, t, 6u);
        dense_int8_mma_step4(b0, b1, b2, b3, w0b.w, w1b.w, s_x[kw], g, t, 7u);
        #pragma unroll
        for (uint32_t ns = 0u; ns < NS; ++ns) {
            d0[ns] = fmaf(b0[ns], sc0, d0[ns]);
            d1[ns] = fmaf(b1[ns], sc0, d1[ns]);
            d2[ns] = fmaf(b2[ns], sc1, d2[ns]);
            d3[ns] = fmaf(b3[ns], sc1, d3[ns]);
        }
        __syncwarp();
    }

    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        const uint32_t ta = ns * 8u + t * 2u;
        s_red[kw][g][ta]          = d0[ns];
        s_red[kw][g][ta + 1u]     = d1[ns];
        s_red[kw][g + 8u][ta]     = d2[ns];
        s_red[kw][g + 8u][ta + 1u] = d3[ns];
    }
    __syncthreads();

    for (uint32_t idx = tid; idx < 16u * BM; idx += 96u) {
        const uint32_t r_loc = idx / BM;
        const uint32_t tok   = idx % BM;
        const uint32_t r     = r_base + r_loc;
        if (r < N && tok < nm) {
            const float val = s_red[0][r_loc][tok] + s_red[1][r_loc][tok] + s_red[2][r_loc][tok];
            if constexpr (sizeof(OutT) == 4) y[(size_t)(m0 + tok) * N + r] = val;
            else y[(size_t)(m0 + tok) * N + r] = f32_to_bf16(val);
        }
    }
}

/* Shared BF16 helper for fused sink (24 rows) and dynw (32 rows) tiles inside K_WARPS=3 fused kernels */
template <uint32_t BM>
__device__ __forceinline__ void fused_bf16_tile_f32_k2304(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    float* __restrict__ out_f32,
    uint32_t m0, uint32_t nm,
    uint32_t lr_base, uint32_t seg_rows,
    uint2 (&s_x)[3][BM][33],
    float (&s_red)[3][16][BM])
{
    constexpr uint32_t NS = BM / 8u;
    const uint32_t tid  = threadIdx.x;
    const uint32_t kw   = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    const uint32_t r0 = lr_base + g;
    const uint32_t r1 = r0 + 8u;
    const bool valid_r0 = (r0 < seg_rows);
    const bool valid_r1 = (r1 < seg_rows);

    const __nv_bfloat16* wp0 = valid_r0 ? (w + (size_t)r0 * INK2_H) : nullptr;
    const __nv_bfloat16* wp1 = valid_r1 ? (w + (size_t)r1 * INK2_H) : nullptr;

    float d0[NS], d1[NS], d2[NS], d3[NS];
    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        d0[ns] = 0.0f; d1[ns] = 0.0f; d2[ns] = 0.0f; d3[ns] = 0.0f;
    }

    const uint64_t pol = l2_evict_first_policy();
    for (uint32_t k0 = kw * 64u; k0 < INK2_H; k0 += 192u) {
        const uint32_t k_lane = k0 + t * 16u;
        uint4 w0a = make_uint4(0u, 0u, 0u, 0u), w0b = make_uint4(0u, 0u, 0u, 0u);
        uint4 w1a = make_uint4(0u, 0u, 0u, 0u), w1b = make_uint4(0u, 0u, 0u, 0u);
        if (valid_r0) ld_evict_first_256b_u8(wp0 + k_lane, pol, w0a, w0b);
        if (valid_r1) ld_evict_first_256b_u8(wp1 + k_lane, pol, w1a, w1b);

        #pragma unroll
        for (uint32_t idx = lane; idx < BM * 16u; idx += 32u) {
            const uint32_t tok = idx >> 4;
            const uint32_t c   = idx & 15u;
            s_x[kw][tok][c] = (tok < nm)
                ? *(const uint2*)(x + (size_t)(m0 + tok) * INK2_H + k0 + c * 4u)
                : make_uint2(0u, 0u);
        }
        __syncwarp();

        #pragma unroll
        for (uint32_t ns = 0u; ns < NS; ++ns) {
            const uint32_t row = ns * 8u + g;
            const uint2 xv0 = s_x[kw][row][t * 4u + 0u];
            mma_m16n8k16_bf16_f32(d0[ns], d1[ns], d2[ns], d3[ns], w0a.x, w1a.x, w0a.y, w1a.y, xv0.x, xv0.y);
            const uint2 xv1 = s_x[kw][row][t * 4u + 1u];
            mma_m16n8k16_bf16_f32(d0[ns], d1[ns], d2[ns], d3[ns], w0a.z, w1a.z, w0a.w, w1a.w, xv1.x, xv1.y);
            const uint2 xv2 = s_x[kw][row][t * 4u + 2u];
            mma_m16n8k16_bf16_f32(d0[ns], d1[ns], d2[ns], d3[ns], w0b.x, w1b.x, w0b.y, w1b.y, xv2.x, xv2.y);
            const uint2 xv3 = s_x[kw][row][t * 4u + 3u];
            mma_m16n8k16_bf16_f32(d0[ns], d1[ns], d2[ns], d3[ns], w0b.z, w1b.z, w0b.w, w1b.w, xv3.x, xv3.y);
        }
        __syncwarp();
    }

    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        const uint32_t ta = ns * 8u + t * 2u;
        s_red[kw][g][ta]          = d0[ns];
        s_red[kw][g][ta + 1u]     = d1[ns];
        s_red[kw][g + 8u][ta]     = d2[ns];
        s_red[kw][g + 8u][ta + 1u] = d3[ns];
    }
    __syncthreads();

    for (uint32_t idx = tid; idx < 16u * BM; idx += 96u) {
        const uint32_t r_loc = idx / BM;
        const uint32_t tok   = idx % BM;
        const uint32_t r     = lr_base + r_loc;
        if (r < seg_rows && tok < nm) {
            out_f32[(size_t)(m0 + tok) * seg_rows + r] =
                s_red[0][r_loc][tok] + s_red[1][r_loc][tok] + s_red[2][r_loc][tok];
        }
    }
}

/* Shared BF16 helper for fused sink (24 rows) and dynw (32 rows) tiles inside 2D warp-tiled fused kernels (M=17..128+) */
template <uint32_t BN, uint32_t BM, uint32_t NW, uint32_t MW>
__device__ __forceinline__ void fused_bf16_tile_f32_k2304_tc2d(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    float* __restrict__ out_f32,
    uint32_t m0, uint32_t nm,
    uint32_t lr_base, uint32_t seg_rows,
    uint2 (&s_x)[BM][33],
    uint32_t (&s_w)[BN][33])
{
    constexpr uint32_t THREADS = NW * MW * 32u;
    constexpr uint32_t BM_W    = BM / MW;
    constexpr uint32_t NS      = BM_W / 8u;
    static_assert(BN == NW * 16u, "BN must equal NW * 16");
    static_assert(THREADS == BN * 2u || THREADS == BN * 4u || THREADS == BN * 8u, "THREADS must be 2*BN, 4*BN or 8*BN");

    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t nw    = warp % NW;
    const uint32_t mw    = warp / NW;
    const uint32_t g     = lane >> 2;
    const uint32_t t     = lane & 3u;
    const uint32_t m_off = mw * BM_W;

    const uint32_t r0_loc = nw * 16u + g;
    const uint32_t r1_loc = r0_loc + 8u;
    const uint32_t r0     = lr_base + r0_loc;
    const uint32_t r1     = lr_base + r1_loc;
    const bool valid_r0   = (r0 < seg_rows);
    const bool valid_r1   = (r1 < seg_rows);

    float d0[NS], d1[NS], d2[NS], d3[NS];
    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        d0[ns] = 0.0f; d1[ns] = 0.0f; d2[ns] = 0.0f; d3[ns] = 0.0f;
    }

    const uint64_t pol = l2_evict_first_policy();
    /* K_TILE = 64 BF16s = 128 bytes/row -> fits directly in s_w[BN][33] (32 u32/row) & s_x[BM][0..15] */
    for (uint32_t k0 = 0u; k0 < INK2_H; k0 += 64u) {
        if constexpr (THREADS == BN * 4u) {
            const uint32_t w_row = tid >> 2;
            const uint32_t w_t   = tid & 3u;
            const uint32_t g_row = lr_base + w_row;
            uint4 wa = make_uint4(0u, 0u, 0u, 0u), wb = make_uint4(0u, 0u, 0u, 0u);
            if (g_row < seg_rows) {
                ld_evict_first_256b_u8(w + (size_t)g_row * INK2_H + k0 + w_t * 16u, pol, wa, wb);
            }
            const uint32_t col = w_t * 8u;
            s_w[w_row][col + 0u] = wa.x; s_w[w_row][col + 1u] = wa.y;
            s_w[w_row][col + 2u] = wa.z; s_w[w_row][col + 3u] = wa.w;
            s_w[w_row][col + 4u] = wb.x; s_w[w_row][col + 5u] = wb.y;
            s_w[w_row][col + 6u] = wb.z; s_w[w_row][col + 7u] = wb.w;
        } else if constexpr (THREADS == BN * 2u) {
            #pragma unroll
            for (uint32_t it = 0u; it < 2u; ++it) {
                const uint32_t idx   = tid + it * THREADS;
                const uint32_t w_row = idx >> 2;
                const uint32_t w_t   = idx & 3u;
                const uint32_t g_row = lr_base + w_row;
                uint4 wa = make_uint4(0u, 0u, 0u, 0u), wb = make_uint4(0u, 0u, 0u, 0u);
                if (g_row < seg_rows) {
                    ld_evict_first_256b_u8(w + (size_t)g_row * INK2_H + k0 + w_t * 16u, pol, wa, wb);
                }
                const uint32_t col = w_t * 8u;
                s_w[w_row][col + 0u] = wa.x; s_w[w_row][col + 1u] = wa.y;
                s_w[w_row][col + 2u] = wa.z; s_w[w_row][col + 3u] = wa.w;
                s_w[w_row][col + 4u] = wb.x; s_w[w_row][col + 5u] = wb.y;
                s_w[w_row][col + 6u] = wb.z; s_w[w_row][col + 7u] = wb.w;
            }
        } else {
            const uint32_t w_row = tid >> 3;
            const uint32_t w_c   = tid & 7u;
            const uint32_t g_row = lr_base + w_row;
            uint4 wv = make_uint4(0u, 0u, 0u, 0u);
            if (g_row < seg_rows) {
                wv = ld_evict_first_u4(w + (size_t)g_row * INK2_H + k0 + w_c * 8u, pol);
            }
            const uint32_t col = w_c * 4u;
            s_w[w_row][col + 0u] = wv.x; s_w[w_row][col + 1u] = wv.y;
            s_w[w_row][col + 2u] = wv.z; s_w[w_row][col + 3u] = wv.w;
        }

        #pragma unroll
        for (uint32_t idx = tid; idx < BM * 8u; idx += THREADS) {
            const uint32_t tok = idx >> 3;
            const uint32_t c0  = (idx & 7u) << 1;
            if (tok < nm) {
                const uint4 xv = *(const uint4*)(x + (size_t)(m0 + tok) * INK2_H + k0 + c0 * 4u);
                s_x[tok][c0]      = make_uint2(xv.x, xv.y);
                s_x[tok][c0 + 1u] = make_uint2(xv.z, xv.w);
            } else {
                s_x[tok][c0]      = make_uint2(0u, 0u);
                s_x[tok][c0 + 1u] = make_uint2(0u, 0u);
            }
        }
        __syncthreads();

        const uint32_t kcol = t * 8u;
        #pragma unroll
        for (uint32_t p = 0u; p < 4u; ++p) {
            const uint32_t a0 = s_w[r0_loc][kcol + p * 2u];
            const uint32_t a2 = s_w[r0_loc][kcol + p * 2u + 1u];
            const uint32_t a1 = s_w[r1_loc][kcol + p * 2u];
            const uint32_t a3 = s_w[r1_loc][kcol + p * 2u + 1u];
            const uint32_t xc = t * 4u + p;
            #pragma unroll
            for (uint32_t ns = 0u; ns < NS; ++ns) {
                const uint2 xv = s_x[m_off + ns * 8u + g][xc];
                mma_m16n8k16_bf16_f32(d0[ns], d1[ns], d2[ns], d3[ns], a0, a1, a2, a3, xv.x, xv.y);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        const uint32_t ta = m_off + ns * 8u + t * 2u;
        const uint32_t tb = ta + 1u;
        if (ta < nm) {
            const size_t row_off = (size_t)(m0 + ta) * seg_rows;
            if (valid_r0) out_f32[row_off + r0] = d0[ns];
            if (valid_r1) out_f32[row_off + r1] = d2[ns];
        }
        if (tb < nm) {
            const size_t row_off = (size_t)(m0 + tb) * seg_rows;
            if (valid_r0) out_f32[row_off + r0] = d1[ns];
            if (valid_r1) out_f32[row_off + r1] = d3[ns];
        }
    }
}

/* Fused 4-way (410 tiles) or 6-way (538 tiles) small-batch (M <= 16) FP8 BF16-TC attention projection */
template <uint32_t BM>
__global__ void __launch_bounds__(96) k_fp8_gemm_small_attn_fused(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ wq,    const float* __restrict__ sq,
    const uint8_t* __restrict__ wr,    const float* __restrict__ sr,
    const uint8_t* __restrict__ wgate, const float* __restrict__ sgate,
    const __nv_bfloat16* __restrict__ wsink,
    const uint8_t* __restrict__ wk,    const float* __restrict__ sk,
    const uint8_t* __restrict__ wv,    const float* __restrict__ sv,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ r_out,
    __nv_bfloat16* __restrict__ gate_out,
    float* __restrict__ sink_out,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out,
    uint32_t M, uint32_t total_tiles)
{
    constexpr uint32_t NS = BM / 8u;
    const uint32_t tile = blockIdx.x;
    const uint32_t m0   = blockIdx.y * BM;
    if (tile >= total_tiles || m0 >= M) return;
    const uint32_t nm = (M - m0 < BM) ? (M - m0) : BM;

    __shared__ uint2 s_x[3][BM][33];
    __shared__ float s_red[3][16][BM];

    if (tile >= 408u && tile < 410u) {
        fused_bf16_tile_f32_k2304<BM>(x, wsink, sink_out, m0, nm, (tile - 408u) * 16u, INK2_HQ, s_x, s_red);
        return;
    }

    const uint8_t* w_base = nullptr;
    const float*   s_base = nullptr;
    __nv_bfloat16* dst    = nullptr;
    uint32_t lr_base = 0u;
    uint32_t out_n   = 0u;

    if (tile < 192u) {
        lr_base = tile * 16u;           w_base = wq;    s_base = sq;    dst = q_out;    out_n = INK2_Q_DIM;
    } else if (tile < 384u) {
        lr_base = (tile - 192u) * 16u;  w_base = wgate; s_base = sgate; dst = gate_out; out_n = INK2_Q_DIM;
    } else if (tile < 408u) {
        lr_base = (tile - 384u) * 16u;  w_base = wr;    s_base = sr;    dst = r_out;    out_n = INK2_REL_DIM;
    } else if (tile < 474u) {
        lr_base = (tile - 410u) * 16u;  w_base = wk;    s_base = sk;    dst = k_out;    out_n = INK2_KV_DIM;
    } else {
        lr_base = (tile - 474u) * 16u;  w_base = wv;    s_base = sv;    dst = v_out;    out_n = INK2_KV_DIM;
    }

    const uint32_t tid  = threadIdx.x;
    const uint32_t kw   = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;
    const uint32_t r0   = lr_base + g;
    const uint32_t r1   = r0 + 8u;

    const uint8_t* wp0 = w_base + (size_t)r0 * INK2_H;
    const uint8_t* wp1 = w_base + (size_t)r1 * INK2_H;

    float d0[NS], d1[NS], d2[NS], d3[NS];
    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        d0[ns] = 0.0f; d1[ns] = 0.0f; d2[ns] = 0.0f; d3[ns] = 0.0f;
    }

    const bool evict = (gridDim.y == 1u);
    const uint64_t pol = l2_evict_first_policy();
    for (uint32_t k0 = kw * 128u; k0 < INK2_H; k0 += 384u) {
        const uint32_t k_lane = k0 + t * 32u;
        uint4 w0a, w0b, w1a, w1b;
        if (evict) {
            ld_evict_first_256b_u8(wp0 + k_lane, pol, w0a, w0b);
            ld_evict_first_256b_u8(wp1 + k_lane, pol, w1a, w1b);
        } else {
            ld_stream_256b_u8(wp0 + k_lane, w0a, w0b);
            ld_stream_256b_u8(wp1 + k_lane, w1a, w1b);
        }
        load_sx_k128_u4<BM, 32u, INK2_H>(s_x[kw], x, m0, nm, k0, lane);
        __syncwarp();
        dense_fp8_mma_step4(d0, d1, d2, d3, w0a.x, w1a.x, s_x[kw], g, t, 0u);
        dense_fp8_mma_step4(d0, d1, d2, d3, w0a.y, w1a.y, s_x[kw], g, t, 1u);
        dense_fp8_mma_step4(d0, d1, d2, d3, w0a.z, w1a.z, s_x[kw], g, t, 2u);
        dense_fp8_mma_step4(d0, d1, d2, d3, w0a.w, w1a.w, s_x[kw], g, t, 3u);
        dense_fp8_mma_step4(d0, d1, d2, d3, w0b.x, w1b.x, s_x[kw], g, t, 4u);
        dense_fp8_mma_step4(d0, d1, d2, d3, w0b.y, w1b.y, s_x[kw], g, t, 5u);
        dense_fp8_mma_step4(d0, d1, d2, d3, w0b.z, w1b.z, s_x[kw], g, t, 6u);
        dense_fp8_mma_step4(d0, d1, d2, d3, w0b.w, w1b.w, s_x[kw], g, t, 7u);
        __syncwarp();
    }

    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        const uint32_t ta = ns * 8u + t * 2u;
        s_red[kw][g][ta]          = d0[ns];
        s_red[kw][g][ta + 1u]     = d1[ns];
        s_red[kw][g + 8u][ta]     = d2[ns];
        s_red[kw][g + 8u][ta + 1u] = d3[ns];
    }
    __syncthreads();

    for (uint32_t idx = tid; idx < 16u * BM; idx += 96u) {
        const uint32_t r_loc = idx / BM;
        const uint32_t tok   = idx % BM;
        if (tok < nm) {
            const uint32_t r = lr_base + r_loc;
            const float val = (s_red[0][r_loc][tok] + s_red[1][r_loc][tok] + s_red[2][r_loc][tok]) * s_base[r];
            dst[(size_t)(m0 + tok) * out_n + r] = f32_to_bf16(val);
        }
    }
}

/* Fused 4-way (103 tiles) or 6-way (135 tiles) FP8 attention projection for M = 17..128+ (BN=64, NW=4, LDG.256!) */
template <uint32_t BM, uint32_t MW>
__global__ void __launch_bounds__(4u * MW * 32u) k_fp8_gemm_small_attn_fused_tc2d(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ wq,    const float* __restrict__ sq,
    const uint8_t* __restrict__ wr,    const float* __restrict__ sr,
    const uint8_t* __restrict__ wgate, const float* __restrict__ sgate,
    const __nv_bfloat16* __restrict__ wsink,
    const uint8_t* __restrict__ wk,    const float* __restrict__ sk,
    const uint8_t* __restrict__ wv,    const float* __restrict__ sv,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ r_out,
    __nv_bfloat16* __restrict__ gate_out,
    float* __restrict__ sink_out,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out,
    uint32_t M, uint32_t total_tiles)
{
    constexpr uint32_t BN      = 64u;
    constexpr uint32_t NW      = 4u;
    constexpr uint32_t THREADS = NW * MW * 32u;
    constexpr uint32_t BM_W    = BM / MW;
    constexpr uint32_t NS      = BM_W / 8u;

    const uint32_t tile = blockIdx.x;
    const uint32_t m0   = blockIdx.y * BM;
    if (tile >= total_tiles || m0 >= M) return;
    const uint32_t nm = (M - m0 < BM) ? (M - m0) : BM;

    __shared__ uint2    s_x[BM][33];
    __shared__ uint32_t s_w[BN][33];

    if (tile == 102u) {
        fused_bf16_tile_f32_k2304_tc2d<BN, BM, NW, MW>(x, wsink, sink_out, m0, nm, 0u, INK2_HQ, s_x, s_w);
        return;
    }

    const uint8_t* w_base = nullptr;
    const float*   s_base = nullptr;
    __nv_bfloat16* dst    = nullptr;
    uint32_t lr_base = 0u;
    uint32_t out_n   = 0u;

    if (tile < 48u) {
        lr_base = tile * 64u;           w_base = wq;    s_base = sq;    dst = q_out;    out_n = INK2_Q_DIM;
    } else if (tile < 96u) {
        lr_base = (tile - 48u) * 64u;   w_base = wgate; s_base = sgate; dst = gate_out; out_n = INK2_Q_DIM;
    } else if (tile < 102u) {
        lr_base = (tile - 96u) * 64u;   w_base = wr;    s_base = sr;    dst = r_out;    out_n = INK2_REL_DIM;
    } else if (tile < 119u) {
        lr_base = (tile - 103u) * 64u;  w_base = wk;    s_base = sk;    dst = k_out;    out_n = INK2_KV_DIM;
    } else {
        lr_base = (tile - 119u) * 64u;  w_base = wv;    s_base = sv;    dst = v_out;    out_n = INK2_KV_DIM;
    }

    const uint32_t tid    = threadIdx.x;
    const uint32_t warp   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t nw     = warp % NW;
    const uint32_t mw     = warp / NW;
    const uint32_t g      = lane >> 2;
    const uint32_t t      = lane & 3u;
    const uint32_t m_off  = mw * BM_W;
    const uint32_t r0_loc = nw * 16u + g;
    const uint32_t r1_loc = r0_loc + 8u;
    const uint32_t r0     = lr_base + r0_loc;
    const uint32_t r1     = lr_base + r1_loc;

    float d0[NS], d1[NS], d2[NS], d3[NS];
    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        d0[ns] = 0.0f; d1[ns] = 0.0f; d2[ns] = 0.0f; d3[ns] = 0.0f;
    }

    const bool evict = (gridDim.y == 1u);
    const uint64_t pol = l2_evict_first_policy();
    for (uint32_t k0 = 0u; k0 < INK2_H; k0 += 128u) {
        load_sw_k128_u8<BN, THREADS, INK2_H>(s_w, w_base, lr_base, out_n, k0, tid, evict, pol);
        load_sx_k128_u4<BM, THREADS, INK2_H>(s_x, x, m0, nm, k0, tid);
        __syncthreads();

        const uint32_t kcol = t * 8u;
        #pragma unroll
        for (uint32_t p = 0u; p < 8u; ++p) {
            const uint32_t w0 = s_w[r0_loc][kcol + p];
            const uint32_t w1 = s_w[r1_loc][kcol + p];
            dense_fp8_mma_step4(d0, d1, d2, d3, w0, w1, s_x, g, t, p, m_off);
        }
        __syncthreads();
    }

    const float sc0 = s_base[r0];
    const float sc1 = s_base[r1];
    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        const uint32_t ta = m_off + ns * 8u + t * 2u;
        const uint32_t tb = ta + 1u;
        if (ta < nm) {
            const size_t row_off = (size_t)(m0 + ta) * out_n;
            dst[row_off + r0] = f32_to_bf16(d0[ns] * sc0);
            dst[row_off + r1] = f32_to_bf16(d2[ns] * sc1);
        }
        if (tb < nm) {
            const size_t row_off = (size_t)(m0 + tb) * out_n;
            dst[row_off + r0] = f32_to_bf16(d1[ns] * sc0);
            dst[row_off + r1] = f32_to_bf16(d3[ns] * sc1);
        }
    }
}

/* Fused KV(1024, FP8) + dyn_sconv weight_proj(32, BF16->F32) = 66 tiles (M <= 16) */
template <uint32_t BM>
__global__ void __launch_bounds__(96) k_fp8_gemm_small_kv_dynw_fused(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ wkv,
    const float* __restrict__ skv,
    const __nv_bfloat16* __restrict__ wwp,
    __nv_bfloat16* __restrict__ kv_out,
    float* __restrict__ dynw_out,
    uint32_t M)
{
    constexpr uint32_t NS = BM / 8u;
    const uint32_t tile = blockIdx.x;
    const uint32_t m0   = blockIdx.y * BM;
    if (tile >= 66u || m0 >= M) return;
    const uint32_t nm = (M - m0 < BM) ? (M - m0) : BM;

    __shared__ uint2 s_x[3][BM][33];
    __shared__ float s_red[3][16][BM];

    if (tile >= 64u) {
        fused_bf16_tile_f32_k2304<BM>(x, wwp, dynw_out, m0, nm, (tile - 64u) * 16u, 32u, s_x, s_red);
        return;
    }

    const uint32_t tid  = threadIdx.x;
    const uint32_t kw   = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;
    const uint32_t lr_base = tile * 16u;
    const uint32_t r0 = lr_base + g;
    const uint32_t r1 = r0 + 8u;

    const uint8_t* wp0 = wkv + (size_t)r0 * INK2_H;
    const uint8_t* wp1 = wkv + (size_t)r1 * INK2_H;

    float d0[NS], d1[NS], d2[NS], d3[NS];
    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        d0[ns] = 0.0f; d1[ns] = 0.0f; d2[ns] = 0.0f; d3[ns] = 0.0f;
    }

    const bool evict = (gridDim.y == 1u);
    const uint64_t pol = l2_evict_first_policy();
    for (uint32_t k0 = kw * 128u; k0 < INK2_H; k0 += 384u) {
        const uint32_t k_lane = k0 + t * 32u;
        uint4 w0a, w0b, w1a, w1b;
        if (evict) {
            ld_evict_first_256b_u8(wp0 + k_lane, pol, w0a, w0b);
            ld_evict_first_256b_u8(wp1 + k_lane, pol, w1a, w1b);
        } else {
            ld_stream_256b_u8(wp0 + k_lane, w0a, w0b);
            ld_stream_256b_u8(wp1 + k_lane, w1a, w1b);
        }
        load_sx_k128_u4<BM, 32u, INK2_H>(s_x[kw], x, m0, nm, k0, lane);
        __syncwarp();
        dense_fp8_mma_step4(d0, d1, d2, d3, w0a.x, w1a.x, s_x[kw], g, t, 0u);
        dense_fp8_mma_step4(d0, d1, d2, d3, w0a.y, w1a.y, s_x[kw], g, t, 1u);
        dense_fp8_mma_step4(d0, d1, d2, d3, w0a.z, w1a.z, s_x[kw], g, t, 2u);
        dense_fp8_mma_step4(d0, d1, d2, d3, w0a.w, w1a.w, s_x[kw], g, t, 3u);
        dense_fp8_mma_step4(d0, d1, d2, d3, w0b.x, w1b.x, s_x[kw], g, t, 4u);
        dense_fp8_mma_step4(d0, d1, d2, d3, w0b.y, w1b.y, s_x[kw], g, t, 5u);
        dense_fp8_mma_step4(d0, d1, d2, d3, w0b.z, w1b.z, s_x[kw], g, t, 6u);
        dense_fp8_mma_step4(d0, d1, d2, d3, w0b.w, w1b.w, s_x[kw], g, t, 7u);
        __syncwarp();
    }

    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        const uint32_t ta = ns * 8u + t * 2u;
        s_red[kw][g][ta]          = d0[ns];
        s_red[kw][g][ta + 1u]     = d1[ns];
        s_red[kw][g + 8u][ta]     = d2[ns];
        s_red[kw][g + 8u][ta + 1u] = d3[ns];
    }
    __syncthreads();

    for (uint32_t idx = tid; idx < 16u * BM; idx += 96u) {
        const uint32_t r_loc = idx / BM;
        const uint32_t tok   = idx % BM;
        if (tok < nm) {
            const uint32_t r = lr_base + r_loc;
            const float val = (s_red[0][r_loc][tok] + s_red[1][r_loc][tok] + s_red[2][r_loc][tok]) * skv[r];
            kv_out[(size_t)(m0 + tok) * INK2_KV_DIM + r] = f32_to_bf16(val);
        }
    }
}

/* Fused KV(1024, FP8) + dyn_sconv weight_proj(32, BF16->F32) for M = 17..128+ (2D warp-tiled, BN=16) */
template <uint32_t BM, uint32_t MW>
__global__ void __launch_bounds__(MW * 32u) k_fp8_gemm_small_kv_dynw_fused_tc2d(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ wkv,
    const float* __restrict__ skv,
    const __nv_bfloat16* __restrict__ wwp,
    __nv_bfloat16* __restrict__ kv_out,
    float* __restrict__ dynw_out,
    uint32_t M)
{
    constexpr uint32_t THREADS = MW * 32u;
    constexpr uint32_t BM_W    = BM / MW;
    constexpr uint32_t NS      = BM_W / 8u;

    const uint32_t tile = blockIdx.x;
    const uint32_t m0   = blockIdx.y * BM;
    if (tile >= 66u || m0 >= M) return;
    const uint32_t nm = (M - m0 < BM) ? (M - m0) : BM;

    __shared__ uint2    s_x[BM][33];
    __shared__ uint32_t s_w[16][33];

    if (tile >= 64u) {
        fused_bf16_tile_f32_k2304_tc2d<16u, BM, 1u, MW>(x, wwp, dynw_out, m0, nm, (tile - 64u) * 16u, 32u, s_x, s_w);
        return;
    }

    const uint32_t tid     = threadIdx.x;
    const uint32_t mw      = tid >> 5;
    const uint32_t lane    = tid & 31u;
    const uint32_t g       = lane >> 2;
    const uint32_t t       = lane & 3u;
    const uint32_t m_off   = mw * BM_W;
    const uint32_t lr_base = tile * 16u;
    const uint32_t r0      = lr_base + g;
    const uint32_t r1      = r0 + 8u;

    float d0[NS], d1[NS], d2[NS], d3[NS];
    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        d0[ns] = 0.0f; d1[ns] = 0.0f; d2[ns] = 0.0f; d3[ns] = 0.0f;
    }

    const bool evict = (gridDim.y == 1u);
    const uint64_t pol = l2_evict_first_policy();
    for (uint32_t k0 = 0u; k0 < INK2_H; k0 += 128u) {
        load_sw_k128_u8<16u, THREADS, INK2_H>(s_w, wkv, lr_base, INK2_KV_DIM, k0, tid, evict, pol);
        load_sx_k128_u4<BM, THREADS, INK2_H>(s_x, x, m0, nm, k0, tid);
        __syncthreads();

        const uint32_t kcol = t * 8u;
        #pragma unroll
        for (uint32_t p = 0u; p < 8u; ++p) {
            const uint32_t w0 = s_w[g][kcol + p];
            const uint32_t w1 = s_w[g + 8u][kcol + p];
            dense_fp8_mma_step4(d0, d1, d2, d3, w0, w1, s_x, g, t, p, m_off);
        }
        __syncthreads();
    }

    const float sc0 = skv[r0];
    const float sc1 = skv[r1];
    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        const uint32_t ta = m_off + ns * 8u + t * 2u;
        const uint32_t tb = ta + 1u;
        if (ta < nm) {
            const size_t row_off = (size_t)(m0 + ta) * INK2_KV_DIM;
            kv_out[row_off + r0] = f32_to_bf16(d0[ns] * sc0);
            kv_out[row_off + r1] = f32_to_bf16(d2[ns] * sc1);
        }
        if (tb < nm) {
            const size_t row_off = (size_t)(m0 + tb) * INK2_KV_DIM;
            kv_out[row_off + r0] = f32_to_bf16(d1[ns] * sc0);
            kv_out[row_off + r1] = f32_to_bf16(d3[ns] * sc1);
        }
    }
}

/* Fused 4-way (410 tiles) or 6-way (538 tiles) small-batch (M <= 16) INT8 blk-128 BF16-TC attention projection */
template <uint32_t BM>
__global__ void __launch_bounds__(96) k_int8_gemm_small_attn_fused(
    const __nv_bfloat16* __restrict__ x,
    const int8_t* __restrict__ wq,    const float* __restrict__ sq,
    const int8_t* __restrict__ wr,    const float* __restrict__ sr,
    const int8_t* __restrict__ wgate, const float* __restrict__ sgate,
    const __nv_bfloat16* __restrict__ wsink,
    const int8_t* __restrict__ wk,    const float* __restrict__ sk,
    const int8_t* __restrict__ wv,    const float* __restrict__ sv,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ r_out,
    __nv_bfloat16* __restrict__ gate_out,
    float* __restrict__ sink_out,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out,
    uint32_t M, uint32_t total_tiles)
{
    constexpr uint32_t NS    = BM / 8u;
    constexpr uint32_t NBLKS = INK2_H / 128u; /* 18 */
    const uint32_t tile = blockIdx.x;
    const uint32_t m0   = blockIdx.y * BM;
    if (tile >= total_tiles || m0 >= M) return;
    const uint32_t nm = (M - m0 < BM) ? (M - m0) : BM;

    __shared__ uint2 s_x[3][BM][33];
    __shared__ float s_red[3][16][BM];

    if (tile >= 408u && tile < 410u) {
        fused_bf16_tile_f32_k2304<BM>(x, wsink, sink_out, m0, nm, (tile - 408u) * 16u, INK2_HQ, s_x, s_red);
        return;
    }

    const int8_t*  w_base = nullptr;
    const float*   s_base = nullptr;
    __nv_bfloat16* dst    = nullptr;
    uint32_t lr_base = 0u;
    uint32_t out_n   = 0u;

    if (tile < 192u) {
        lr_base = tile * 16u;           w_base = wq;    s_base = sq;    dst = q_out;    out_n = INK2_Q_DIM;
    } else if (tile < 384u) {
        lr_base = (tile - 192u) * 16u;  w_base = wgate; s_base = sgate; dst = gate_out; out_n = INK2_Q_DIM;
    } else if (tile < 408u) {
        lr_base = (tile - 384u) * 16u;  w_base = wr;    s_base = sr;    dst = r_out;    out_n = INK2_REL_DIM;
    } else if (tile < 474u) {
        lr_base = (tile - 410u) * 16u;  w_base = wk;    s_base = sk;    dst = k_out;    out_n = INK2_KV_DIM;
    } else {
        lr_base = (tile - 474u) * 16u;  w_base = wv;    s_base = sv;    dst = v_out;    out_n = INK2_KV_DIM;
    }

    const uint32_t tid  = threadIdx.x;
    const uint32_t kw   = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;
    const uint32_t r0   = lr_base + g;
    const uint32_t r1   = r0 + 8u;

    const uint8_t* wp0 = (const uint8_t*)(w_base + (size_t)r0 * INK2_H);
    const uint8_t* wp1 = (const uint8_t*)(w_base + (size_t)r1 * INK2_H);
    const float*   sp0 = s_base + (size_t)r0 * NBLKS;
    const float*   sp1 = s_base + (size_t)r1 * NBLKS;

    float d0[NS], d1[NS], d2[NS], d3[NS];
    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        d0[ns] = 0.0f; d1[ns] = 0.0f; d2[ns] = 0.0f; d3[ns] = 0.0f;
    }

    const bool evict = (gridDim.y == 1u);
    const uint64_t pol = l2_evict_first_policy();
    for (uint32_t k0 = kw * 128u; k0 < INK2_H; k0 += 384u) {
        const uint32_t blk    = k0 >> 7;
        const uint32_t k_lane = k0 + t * 32u;
        uint4 w0a, w0b, w1a, w1b;
        if (evict) {
            ld_evict_first_256b_u8(wp0 + k_lane, pol, w0a, w0b);
            ld_evict_first_256b_u8(wp1 + k_lane, pol, w1a, w1b);
        } else {
            ld_stream_256b_u8(wp0 + k_lane, w0a, w0b);
            ld_stream_256b_u8(wp1 + k_lane, w1a, w1b);
        }
        const float sc0 = __ldg(sp0 + blk);
        const float sc1 = __ldg(sp1 + blk);
        load_sx_k128_u4<BM, 32u, INK2_H>(s_x[kw], x, m0, nm, k0, lane);
        __syncwarp();
        float b0[NS], b1[NS], b2[NS], b3[NS];
        #pragma unroll
        for (uint32_t ns = 0u; ns < NS; ++ns) {
            b0[ns] = 0.0f; b1[ns] = 0.0f; b2[ns] = 0.0f; b3[ns] = 0.0f;
        }
        dense_int8_mma_step4(b0, b1, b2, b3, w0a.x, w1a.x, s_x[kw], g, t, 0u);
        dense_int8_mma_step4(b0, b1, b2, b3, w0a.y, w1a.y, s_x[kw], g, t, 1u);
        dense_int8_mma_step4(b0, b1, b2, b3, w0a.z, w1a.z, s_x[kw], g, t, 2u);
        dense_int8_mma_step4(b0, b1, b2, b3, w0a.w, w1a.w, s_x[kw], g, t, 3u);
        dense_int8_mma_step4(b0, b1, b2, b3, w0b.x, w1b.x, s_x[kw], g, t, 4u);
        dense_int8_mma_step4(b0, b1, b2, b3, w0b.y, w1b.y, s_x[kw], g, t, 5u);
        dense_int8_mma_step4(b0, b1, b2, b3, w0b.z, w1b.z, s_x[kw], g, t, 6u);
        dense_int8_mma_step4(b0, b1, b2, b3, w0b.w, w1b.w, s_x[kw], g, t, 7u);
        #pragma unroll
        for (uint32_t ns = 0u; ns < NS; ++ns) {
            d0[ns] = fmaf(b0[ns], sc0, d0[ns]);
            d1[ns] = fmaf(b1[ns], sc0, d1[ns]);
            d2[ns] = fmaf(b2[ns], sc1, d2[ns]);
            d3[ns] = fmaf(b3[ns], sc1, d3[ns]);
        }
        __syncwarp();
    }

    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        const uint32_t ta = ns * 8u + t * 2u;
        s_red[kw][g][ta]          = d0[ns];
        s_red[kw][g][ta + 1u]     = d1[ns];
        s_red[kw][g + 8u][ta]     = d2[ns];
        s_red[kw][g + 8u][ta + 1u] = d3[ns];
    }
    __syncthreads();

    for (uint32_t idx = tid; idx < 16u * BM; idx += 96u) {
        const uint32_t r_loc = idx / BM;
        const uint32_t tok   = idx % BM;
        if (tok < nm) {
            const uint32_t r = lr_base + r_loc;
            const float val = s_red[0][r_loc][tok] + s_red[1][r_loc][tok] + s_red[2][r_loc][tok];
            dst[(size_t)(m0 + tok) * out_n + r] = f32_to_bf16(val);
        }
    }
}

/* Fused 4-way (103 tiles) or 6-way (135 tiles) INT8 blk-128 attention projection for M = 17..128+ (BN=64, NW=4, LDG.256!) */
template <uint32_t BM, uint32_t MW>
__global__ void __launch_bounds__(4u * MW * 32u) k_int8_gemm_small_attn_fused_tc2d(
    const __nv_bfloat16* __restrict__ x,
    const int8_t* __restrict__ wq,    const float* __restrict__ sq,
    const int8_t* __restrict__ wr,    const float* __restrict__ sr,
    const int8_t* __restrict__ wgate, const float* __restrict__ sgate,
    const __nv_bfloat16* __restrict__ wsink,
    const int8_t* __restrict__ wk,    const float* __restrict__ sk,
    const int8_t* __restrict__ wv,    const float* __restrict__ sv,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ r_out,
    __nv_bfloat16* __restrict__ gate_out,
    float* __restrict__ sink_out,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out,
    uint32_t M, uint32_t total_tiles)
{
    constexpr uint32_t BN      = 64u;
    constexpr uint32_t NW      = 4u;
    constexpr uint32_t THREADS = NW * MW * 32u;
    constexpr uint32_t BM_W    = BM / MW;
    constexpr uint32_t NS      = BM_W / 8u;
    constexpr uint32_t NBLKS   = INK2_H / 128u; /* 18 */

    const uint32_t tile = blockIdx.x;
    const uint32_t m0   = blockIdx.y * BM;
    if (tile >= total_tiles || m0 >= M) return;
    const uint32_t nm = (M - m0 < BM) ? (M - m0) : BM;

    __shared__ uint2    s_x[BM][33];
    __shared__ uint32_t s_w[BN][33];

    if (tile == 102u) {
        fused_bf16_tile_f32_k2304_tc2d<BN, BM, NW, MW>(x, wsink, sink_out, m0, nm, 0u, INK2_HQ, s_x, s_w);
        return;
    }

    const int8_t*  w_base = nullptr;
    const float*   s_base = nullptr;
    __nv_bfloat16* dst    = nullptr;
    uint32_t lr_base = 0u;
    uint32_t out_n   = 0u;

    if (tile < 48u) {
        lr_base = tile * 64u;           w_base = wq;    s_base = sq;    dst = q_out;    out_n = INK2_Q_DIM;
    } else if (tile < 96u) {
        lr_base = (tile - 48u) * 64u;   w_base = wgate; s_base = sgate; dst = gate_out; out_n = INK2_Q_DIM;
    } else if (tile < 102u) {
        lr_base = (tile - 96u) * 64u;   w_base = wr;    s_base = sr;    dst = r_out;    out_n = INK2_REL_DIM;
    } else if (tile < 119u) {
        lr_base = (tile - 103u) * 64u;  w_base = wk;    s_base = sk;    dst = k_out;    out_n = INK2_KV_DIM;
    } else {
        lr_base = (tile - 119u) * 64u;  w_base = wv;    s_base = sv;    dst = v_out;    out_n = INK2_KV_DIM;
    }

    const uint32_t tid    = threadIdx.x;
    const uint32_t warp   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t nw     = warp % NW;
    const uint32_t mw     = warp / NW;
    const uint32_t g      = lane >> 2;
    const uint32_t t      = lane & 3u;
    const uint32_t m_off  = mw * BM_W;
    const uint32_t r0_loc = nw * 16u + g;
    const uint32_t r1_loc = r0_loc + 8u;
    const uint32_t r0     = lr_base + r0_loc;
    const uint32_t r1     = lr_base + r1_loc;

    const float* sp0 = s_base + (size_t)r0 * NBLKS;
    const float* sp1 = s_base + (size_t)r1 * NBLKS;

    float d0[NS], d1[NS], d2[NS], d3[NS];
    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        d0[ns] = 0.0f; d1[ns] = 0.0f; d2[ns] = 0.0f; d3[ns] = 0.0f;
    }

    const bool evict = (gridDim.y == 1u);
    const uint64_t pol = l2_evict_first_policy();
    const uint8_t* w_u8 = (const uint8_t*)w_base;
    for (uint32_t k0 = 0u; k0 < INK2_H; k0 += 128u) {
        const uint32_t blk = k0 >> 7;
        load_sw_k128_u8<BN, THREADS, INK2_H>(s_w, w_u8, lr_base, out_n, k0, tid, evict, pol);
        const float sc0 = __ldg(sp0 + blk);
        const float sc1 = __ldg(sp1 + blk);
        load_sx_k128_u4<BM, THREADS, INK2_H>(s_x, x, m0, nm, k0, tid);
        __syncthreads();

        float b0[NS], b1[NS], b2[NS], b3[NS];
        #pragma unroll
        for (uint32_t ns = 0u; ns < NS; ++ns) {
            b0[ns] = 0.0f; b1[ns] = 0.0f; b2[ns] = 0.0f; b3[ns] = 0.0f;
        }
        const uint32_t kcol = t * 8u;
        #pragma unroll
        for (uint32_t p = 0u; p < 8u; ++p) {
            const uint32_t w0 = s_w[r0_loc][kcol + p];
            const uint32_t w1 = s_w[r1_loc][kcol + p];
            dense_int8_mma_step4(b0, b1, b2, b3, w0, w1, s_x, g, t, p, m_off);
        }
        #pragma unroll
        for (uint32_t ns = 0u; ns < NS; ++ns) {
            d0[ns] = fmaf(b0[ns], sc0, d0[ns]);
            d1[ns] = fmaf(b1[ns], sc0, d1[ns]);
            d2[ns] = fmaf(b2[ns], sc1, d2[ns]);
            d3[ns] = fmaf(b3[ns], sc1, d3[ns]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        const uint32_t ta = m_off + ns * 8u + t * 2u;
        const uint32_t tb = ta + 1u;
        if (ta < nm) {
            const size_t row_off = (size_t)(m0 + ta) * out_n;
            dst[row_off + r0] = f32_to_bf16(d0[ns]);
            dst[row_off + r1] = f32_to_bf16(d2[ns]);
        }
        if (tb < nm) {
            const size_t row_off = (size_t)(m0 + tb) * out_n;
            dst[row_off + r0] = f32_to_bf16(d1[ns]);
            dst[row_off + r1] = f32_to_bf16(d3[ns]);
        }
    }
}

/* Fused KV(1024, INT8 blk-128) + dyn_sconv weight_proj(32, BF16->F32) = 66 tiles (M <= 16) */
template <uint32_t BM>
__global__ void __launch_bounds__(96) k_int8_gemm_small_kv_dynw_fused(
    const __nv_bfloat16* __restrict__ x,
    const int8_t* __restrict__ wkv,
    const float* __restrict__ skv,
    const __nv_bfloat16* __restrict__ wwp,
    __nv_bfloat16* __restrict__ kv_out,
    float* __restrict__ dynw_out,
    uint32_t M)
{
    constexpr uint32_t NS    = BM / 8u;
    constexpr uint32_t NBLKS = INK2_H / 128u; /* 18 */
    const uint32_t tile = blockIdx.x;
    const uint32_t m0   = blockIdx.y * BM;
    if (tile >= 66u || m0 >= M) return;
    const uint32_t nm = (M - m0 < BM) ? (M - m0) : BM;

    __shared__ uint2 s_x[3][BM][33];
    __shared__ float s_red[3][16][BM];

    if (tile >= 64u) {
        fused_bf16_tile_f32_k2304<BM>(x, wwp, dynw_out, m0, nm, (tile - 64u) * 16u, 32u, s_x, s_red);
        return;
    }

    const uint32_t tid  = threadIdx.x;
    const uint32_t kw   = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;
    const uint32_t lr_base = tile * 16u;
    const uint32_t r0 = lr_base + g;
    const uint32_t r1 = r0 + 8u;

    const uint8_t* wp0 = (const uint8_t*)(wkv + (size_t)r0 * INK2_H);
    const uint8_t* wp1 = (const uint8_t*)(wkv + (size_t)r1 * INK2_H);
    const float*   sp0 = skv + (size_t)r0 * NBLKS;
    const float*   sp1 = skv + (size_t)r1 * NBLKS;

    float d0[NS], d1[NS], d2[NS], d3[NS];
    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        d0[ns] = 0.0f; d1[ns] = 0.0f; d2[ns] = 0.0f; d3[ns] = 0.0f;
    }

    const bool evict = (gridDim.y == 1u);
    const uint64_t pol = l2_evict_first_policy();
    for (uint32_t k0 = kw * 128u; k0 < INK2_H; k0 += 384u) {
        const uint32_t blk    = k0 >> 7;
        const uint32_t k_lane = k0 + t * 32u;
        uint4 w0a, w0b, w1a, w1b;
        if (evict) {
            ld_evict_first_256b_u8(wp0 + k_lane, pol, w0a, w0b);
            ld_evict_first_256b_u8(wp1 + k_lane, pol, w1a, w1b);
        } else {
            ld_stream_256b_u8(wp0 + k_lane, w0a, w0b);
            ld_stream_256b_u8(wp1 + k_lane, w1a, w1b);
        }
        const float sc0 = __ldg(sp0 + blk);
        const float sc1 = __ldg(sp1 + blk);
        load_sx_k128_u4<BM, 32u, INK2_H>(s_x[kw], x, m0, nm, k0, lane);
        __syncwarp();
        float b0[NS], b1[NS], b2[NS], b3[NS];
        #pragma unroll
        for (uint32_t ns = 0u; ns < NS; ++ns) {
            b0[ns] = 0.0f; b1[ns] = 0.0f; b2[ns] = 0.0f; b3[ns] = 0.0f;
        }
        dense_int8_mma_step4(b0, b1, b2, b3, w0a.x, w1a.x, s_x[kw], g, t, 0u);
        dense_int8_mma_step4(b0, b1, b2, b3, w0a.y, w1a.y, s_x[kw], g, t, 1u);
        dense_int8_mma_step4(b0, b1, b2, b3, w0a.z, w1a.z, s_x[kw], g, t, 2u);
        dense_int8_mma_step4(b0, b1, b2, b3, w0a.w, w1a.w, s_x[kw], g, t, 3u);
        dense_int8_mma_step4(b0, b1, b2, b3, w0b.x, w1b.x, s_x[kw], g, t, 4u);
        dense_int8_mma_step4(b0, b1, b2, b3, w0b.y, w1b.y, s_x[kw], g, t, 5u);
        dense_int8_mma_step4(b0, b1, b2, b3, w0b.z, w1b.z, s_x[kw], g, t, 6u);
        dense_int8_mma_step4(b0, b1, b2, b3, w0b.w, w1b.w, s_x[kw], g, t, 7u);
        #pragma unroll
        for (uint32_t ns = 0u; ns < NS; ++ns) {
            d0[ns] = fmaf(b0[ns], sc0, d0[ns]);
            d1[ns] = fmaf(b1[ns], sc0, d1[ns]);
            d2[ns] = fmaf(b2[ns], sc1, d2[ns]);
            d3[ns] = fmaf(b3[ns], sc1, d3[ns]);
        }
        __syncwarp();
    }

    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        const uint32_t ta = ns * 8u + t * 2u;
        s_red[kw][g][ta]          = d0[ns];
        s_red[kw][g][ta + 1u]     = d1[ns];
        s_red[kw][g + 8u][ta]     = d2[ns];
        s_red[kw][g + 8u][ta + 1u] = d3[ns];
    }
    __syncthreads();

    for (uint32_t idx = tid; idx < 16u * BM; idx += 96u) {
        const uint32_t r_loc = idx / BM;
        const uint32_t tok   = idx % BM;
        if (tok < nm) {
            const uint32_t r = lr_base + r_loc;
            const float val = s_red[0][r_loc][tok] + s_red[1][r_loc][tok] + s_red[2][r_loc][tok];
            kv_out[(size_t)(m0 + tok) * INK2_KV_DIM + r] = f32_to_bf16(val);
        }
    }
}

/* Fused KV(1024, INT8 blk-128) + dyn_sconv weight_proj(32, BF16->F32) for M = 17..128+ (2D warp-tiled, BN=16) */
template <uint32_t BM, uint32_t MW>
__global__ void __launch_bounds__(MW * 32u) k_int8_gemm_small_kv_dynw_fused_tc2d(
    const __nv_bfloat16* __restrict__ x,
    const int8_t* __restrict__ wkv,
    const float* __restrict__ skv,
    const __nv_bfloat16* __restrict__ wwp,
    __nv_bfloat16* __restrict__ kv_out,
    float* __restrict__ dynw_out,
    uint32_t M)
{
    constexpr uint32_t THREADS = MW * 32u;
    constexpr uint32_t BM_W    = BM / MW;
    constexpr uint32_t NS      = BM_W / 8u;
    constexpr uint32_t NBLKS   = INK2_H / 128u; /* 18 */

    const uint32_t tile = blockIdx.x;
    const uint32_t m0   = blockIdx.y * BM;
    if (tile >= 66u || m0 >= M) return;
    const uint32_t nm = (M - m0 < BM) ? (M - m0) : BM;

    __shared__ uint2    s_x[BM][33];
    __shared__ uint32_t s_w[16][33];

    if (tile >= 64u) {
        fused_bf16_tile_f32_k2304_tc2d<16u, BM, 1u, MW>(x, wwp, dynw_out, m0, nm, (tile - 64u) * 16u, 32u, s_x, s_w);
        return;
    }

    const uint32_t tid     = threadIdx.x;
    const uint32_t mw      = tid >> 5;
    const uint32_t lane    = tid & 31u;
    const uint32_t g       = lane >> 2;
    const uint32_t t       = lane & 3u;
    const uint32_t m_off   = mw * BM_W;
    const uint32_t lr_base = tile * 16u;
    const uint32_t r0      = lr_base + g;
    const uint32_t r1      = r0 + 8u;

    const float* sp0 = skv + (size_t)r0 * NBLKS;
    const float* sp1 = skv + (size_t)r1 * NBLKS;

    float d0[NS], d1[NS], d2[NS], d3[NS];
    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        d0[ns] = 0.0f; d1[ns] = 0.0f; d2[ns] = 0.0f; d3[ns] = 0.0f;
    }

    const bool evict = (gridDim.y == 1u);
    const uint64_t pol = l2_evict_first_policy();
    const uint8_t* w_u8 = (const uint8_t*)wkv;
    for (uint32_t k0 = 0u; k0 < INK2_H; k0 += 128u) {
        const uint32_t blk = k0 >> 7;
        load_sw_k128_u8<16u, THREADS, INK2_H>(s_w, w_u8, lr_base, INK2_KV_DIM, k0, tid, evict, pol);
        const float sc0 = __ldg(sp0 + blk);
        const float sc1 = __ldg(sp1 + blk);
        load_sx_k128_u4<BM, THREADS, INK2_H>(s_x, x, m0, nm, k0, tid);
        __syncthreads();

        float b0[NS], b1[NS], b2[NS], b3[NS];
        #pragma unroll
        for (uint32_t ns = 0u; ns < NS; ++ns) {
            b0[ns] = 0.0f; b1[ns] = 0.0f; b2[ns] = 0.0f; b3[ns] = 0.0f;
        }
        const uint32_t kcol = t * 8u;
        #pragma unroll
        for (uint32_t p = 0u; p < 8u; ++p) {
            const uint32_t w0 = s_w[g][kcol + p];
            const uint32_t w1 = s_w[g + 8u][kcol + p];
            dense_int8_mma_step4(b0, b1, b2, b3, w0, w1, s_x, g, t, p, m_off);
        }
        #pragma unroll
        for (uint32_t ns = 0u; ns < NS; ++ns) {
            d0[ns] = fmaf(b0[ns], sc0, d0[ns]);
            d1[ns] = fmaf(b1[ns], sc0, d1[ns]);
            d2[ns] = fmaf(b2[ns], sc1, d2[ns]);
            d3[ns] = fmaf(b3[ns], sc1, d3[ns]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        const uint32_t ta = m_off + ns * 8u + t * 2u;
        const uint32_t tb = ta + 1u;
        if (ta < nm) {
            const size_t row_off = (size_t)(m0 + ta) * INK2_KV_DIM;
            kv_out[row_off + r0] = f32_to_bf16(d0[ns]);
            kv_out[row_off + r1] = f32_to_bf16(d2[ns]);
        }
        if (tb < nm) {
            const size_t row_off = (size_t)(m0 + tb) * INK2_KV_DIM;
            kv_out[row_off + r0] = f32_to_bf16(d1[ns]);
            kv_out[row_off + r1] = f32_to_bf16(d3[ns]);
        }
    }
}

/* ============================================================================
 * 6b. High-Throughput Prefill (M = 128..1024) Direct SM121 BF16-TC Dense Kernels
 *     - Static 40 KiB SMEM (CUDA-Graph safe, 2 CTAs/SM on GB10!)
 *     - BN=64, BM=128, K_TILE=128 (LDG.256), K_SUB=64 (2-stage cp.async.ca.16)
 *     - Swizzled s_x & s_w (zero bank conflicts), LDS.128, coalesced STG.128
 *     - FP8: NW=2, MW=4 (256 th, N_TILES=2, NS=4, STACK:0 LOCAL:0)
 *     - INT8: NW=4, MW=4 (512 th, N_TILES=1, NS=4, STACK:0 LOCAL:0, exact FP32 blk-128 scale)
 * ============================================================================ */

template <typename OutT, bool IS_INT8, uint32_t NW, uint32_t MW, uint32_t K_FIXED>
__global__ void __launch_bounds__(NW * MW * 32u) k_dense_quant_tc_large(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w,
    const float* __restrict__ scale,
    OutT* __restrict__ y,
    uint32_t M, uint32_t N)
{
    constexpr uint32_t BN      = 64u;
    constexpr uint32_t BM      = 128u;
    constexpr uint32_t THREADS = NW * MW * 32u;
    constexpr uint32_t RN_W    = BN / NW;
    constexpr uint32_t N_TILES = RN_W / 16u;
    constexpr uint32_t BM_W    = BM / MW;
    constexpr uint32_t NS      = BM_W / 8u;
    constexpr uint32_t NBLKS   = K_FIXED / 128u;
    static_assert(THREADS == 256u || THREADS == 512u, "THREADS must be 256 or 512");
    static_assert((K_FIXED % 128u) == 0u, "K_FIXED must be a multiple of 128");

    const uint32_t bn0 = blockIdx.x * BN;
    const uint32_t m0  = blockIdx.y * BM;
    if (bn0 >= N || m0 >= M) return;
    const uint32_t nm = (M - m0 < BM) ? (M - m0) : BM;

    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t nw    = warp % NW;
    const uint32_t mw    = warp / NW;
    const uint32_t g     = lane >> 2;
    const uint32_t t     = lane & 3u;
    const uint32_t m_off = mw * BM_W;

    __shared__ uint4 s_x[2][BM][8];
    __shared__ uint4 s_w[BN][8];

    const bool evict = (gridDim.y == 1u);
    const uint64_t pol = l2_evict_first_policy();

    auto issue_x64 = [&](uint32_t stage, uint32_t k_sub) {
        constexpr uint32_t X_U4 = BM * 8u;
        #pragma unroll
        for (uint32_t idx = tid; idx < X_U4; idx += THREADS) {
            const uint32_t tok = idx >> 3;
            const uint32_t c8  = idx & 7u;
            const uint32_t cs  = dense_swiz_k64_u4(tok, c8);
            const int sz = (tok < nm) ? 16 : 0;
            const uint32_t t_safe = (tok < nm) ? tok : 0u;
            cp_async_ca_16(&s_x[stage][tok][cs], x + (size_t)(m0 + t_safe) * K_FIXED + k_sub + c8 * 8u, sz);
        }
        cp_async_commit();
    };

    /* BN=64 rows x 4 LDG.256/row = 256 loads (warps 0..7 active, zero warp divergence) */
    uint4 rw_a = make_uint4(0u, 0u, 0u, 0u);
    uint4 rw_b = make_uint4(0u, 0u, 0u, 0u);
    auto prefetch_w128 = [&](uint32_t k0) {
        if (tid < 256u) {
            const uint32_t row = tid >> 2;
            const uint32_t c4  = tid & 3u;
            const uint32_t gr  = bn0 + row;
            if (gr < N) {
                const uint8_t* ptr = w + (size_t)gr * K_FIXED + k0 + c4 * 32u;
                if (evict) ld_evict_first_256b_u8(ptr, pol, rw_a, rw_b);
                else       ld_stream_256b_u8(ptr, rw_a, rw_b);
            } else {
                rw_a = make_uint4(0u, 0u, 0u, 0u);
                rw_b = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };
    auto store_w128_smem = [&]() {
        if (tid < 256u) {
            const uint32_t row = tid >> 2;
            const uint32_t c4  = tid & 3u;
            s_w[row][dense_swiz_sw8(row, c4 * 2u + 0u)] = rw_a;
            s_w[row][dense_swiz_sw8(row, c4 * 2u + 1u)] = rw_b;
        }
    };

    float d0[N_TILES][NS], d1[N_TILES][NS], d2[N_TILES][NS], d3[N_TILES][NS];
    #pragma unroll
    for (uint32_t nt = 0u; nt < N_TILES; ++nt) {
        #pragma unroll
        for (uint32_t ns = 0u; ns < NS; ++ns) {
            d0[nt][ns] = 0.0f; d1[nt][ns] = 0.0f; d2[nt][ns] = 0.0f; d3[nt][ns] = 0.0f;
        }
    }

    auto compute_sub64 = [&](uint32_t x_stage, uint32_t sub_idx,
                             float (&a_d0)[N_TILES][NS], float (&a_d1)[N_TILES][NS],
                             float (&a_d2)[N_TILES][NS], float (&a_d3)[N_TILES][NS]) {
        const uint32_t w_col = sub_idx * 4u + t;
        uint4 w0[N_TILES], w1[N_TILES];
        #pragma unroll
        for (uint32_t nt = 0u; nt < N_TILES; ++nt) {
            const uint32_t r0_loc = (nw * N_TILES + nt) * 16u + g;
            const uint32_t r1_loc = r0_loc + 8u;
            w0[nt] = s_w[r0_loc][dense_swiz_sw8(r0_loc, w_col)];
            w1[nt] = s_w[r1_loc][dense_swiz_sw8(r1_loc, w_col)];
        }
        auto run_step = [&](uint32_t p, bool hi_half) {
            uint32_t a0_0[N_TILES], a1_0[N_TILES], a2_0[N_TILES], a3_0[N_TILES];
            uint32_t a0_1[N_TILES], a1_1[N_TILES], a2_1[N_TILES], a3_1[N_TILES];
            #pragma unroll
            for (uint32_t nt = 0u; nt < N_TILES; ++nt) {
                const uint32_t q0a = hi_half ? w0[nt].z : w0[nt].x;
                const uint32_t q0b = hi_half ? w0[nt].w : w0[nt].y;
                const uint32_t q1a = hi_half ? w1[nt].z : w1[nt].x;
                const uint32_t q1b = hi_half ? w1[nt].w : w1[nt].y;
                if constexpr (IS_INT8) {
                    int8x4_to_bf16x2x2(q0a, a0_0[nt], a2_0[nt]);
                    int8x4_to_bf16x2x2(q1a, a1_0[nt], a3_0[nt]);
                    int8x4_to_bf16x2x2(q0b, a0_1[nt], a2_1[nt]);
                    int8x4_to_bf16x2x2(q1b, a1_1[nt], a3_1[nt]);
                } else {
                    e4m3x4_to_bf16x2x2_sm121(q0a, a0_0[nt], a2_0[nt]);
                    e4m3x4_to_bf16x2x2_sm121(q1a, a1_0[nt], a3_0[nt]);
                    e4m3x4_to_bf16x2x2_sm121(q0b, a0_1[nt], a2_1[nt]);
                    e4m3x4_to_bf16x2x2_sm121(q1b, a1_1[nt], a3_1[nt]);
                }
            }
            const uint32_t cs = dense_swiz_k64_u4(g, t * 2u + p);
            #pragma unroll
            for (uint32_t ns = 0u; ns < NS; ++ns) {
                const uint4 xv = s_x[x_stage][m_off + ns * 8u + g][cs];
                #pragma unroll
                for (uint32_t nt = 0u; nt < N_TILES; ++nt) {
                    mma_m16n8k16_bf16_f32(a_d0[nt][ns], a_d1[nt][ns], a_d2[nt][ns], a_d3[nt][ns],
                                          a0_0[nt], a1_0[nt], a2_0[nt], a3_0[nt], xv.x, xv.y);
                    mma_m16n8k16_bf16_f32(a_d0[nt][ns], a_d1[nt][ns], a_d2[nt][ns], a_d3[nt][ns],
                                          a0_1[nt], a1_1[nt], a2_1[nt], a3_1[nt], xv.z, xv.w);
                }
            }
        };
        run_step(0u, false);
        run_step(1u, true);
    };

    prefetch_w128(0u);
    issue_x64(0u, 0u);
    store_w128_smem();
    cp_async_wait_all();
    __syncthreads();

    for (uint32_t k0 = 0u; k0 < K_FIXED; k0 += 128u) {
        const bool has_next = (k0 + 128u < K_FIXED);
        issue_x64(1u, k0 + 64u);

        if constexpr (IS_INT8) {
            const uint32_t blk = k0 >> 7;
            float sc0_v[N_TILES], sc1_v[N_TILES];
            #pragma unroll
            for (uint32_t nt = 0u; nt < N_TILES; ++nt) {
                const uint32_t r0 = bn0 + (nw * N_TILES + nt) * 16u + g;
                const uint32_t r1 = r0 + 8u;
                sc0_v[nt] = (r0 < N) ? __ldg(scale + (size_t)r0 * NBLKS + blk) : 0.0f;
                sc1_v[nt] = (r1 < N) ? __ldg(scale + (size_t)r1 * NBLKS + blk) : 0.0f;
            }
            float b0[N_TILES][NS], b1[N_TILES][NS], b2[N_TILES][NS], b3[N_TILES][NS];
            #pragma unroll
            for (uint32_t nt = 0u; nt < N_TILES; ++nt) {
                #pragma unroll
                for (uint32_t ns = 0u; ns < NS; ++ns) {
                    b0[nt][ns] = 0.0f; b1[nt][ns] = 0.0f; b2[nt][ns] = 0.0f; b3[nt][ns] = 0.0f;
                }
            }
            compute_sub64(0u, 0u, b0, b1, b2, b3);
            cp_async_wait_all();
            __syncthreads();

            if (has_next) {
                prefetch_w128(k0 + 128u);
                issue_x64(0u, k0 + 128u);
            }
            compute_sub64(1u, 1u, b0, b1, b2, b3);
            #pragma unroll
            for (uint32_t nt = 0u; nt < N_TILES; ++nt) {
                #pragma unroll
                for (uint32_t ns = 0u; ns < NS; ++ns) {
                    d0[nt][ns] = fmaf(b0[nt][ns], sc0_v[nt], d0[nt][ns]);
                    d1[nt][ns] = fmaf(b1[nt][ns], sc0_v[nt], d1[nt][ns]);
                    d2[nt][ns] = fmaf(b2[nt][ns], sc1_v[nt], d2[nt][ns]);
                    d3[nt][ns] = fmaf(b3[nt][ns], sc1_v[nt], d3[nt][ns]);
                }
            }
            __syncthreads();
        } else {
            compute_sub64(0u, 0u, d0, d1, d2, d3);
            cp_async_wait_all();
            __syncthreads();

            if (has_next) {
                prefetch_w128(k0 + 128u);
                issue_x64(0u, k0 + 128u);
            }
            compute_sub64(1u, 1u, d0, d1, d2, d3);
            __syncthreads();
        }

        if (has_next) {
            store_w128_smem();
            cp_async_wait_all();
            __syncthreads();
        }
    }

    if constexpr (sizeof(OutT) == 2) {
        __nv_bfloat16* s_epi = reinterpret_cast<__nv_bfloat16*>(&s_x[0][0][0]);
        #pragma unroll
        for (uint32_t nt = 0u; nt < N_TILES; ++nt) {
            const uint32_t r0_loc = (nw * N_TILES + nt) * 16u + g;
            const uint32_t r1_loc = r0_loc + 8u;
            const uint32_t r0 = bn0 + r0_loc;
            const uint32_t r1 = bn0 + r1_loc;
            const float sc0 = IS_INT8 ? 1.0f : ((r0 < N) ? scale[r0] : 0.0f);
            const float sc1 = IS_INT8 ? 1.0f : ((r1 < N) ? scale[r1] : 0.0f);
            #pragma unroll
            for (uint32_t ns = 0u; ns < NS; ++ns) {
                const uint32_t ta = m_off + ns * 8u + t * 2u;
                const uint32_t tb = ta + 1u;
                if (ta < nm) {
                    s_epi[ta * BN + r0_loc] = f32_to_bf16(d0[nt][ns] * sc0);
                    s_epi[ta * BN + r1_loc] = f32_to_bf16(d2[nt][ns] * sc1);
                }
                if (tb < nm) {
                    s_epi[tb * BN + r0_loc] = f32_to_bf16(d1[nt][ns] * sc0);
                    s_epi[tb * BN + r1_loc] = f32_to_bf16(d3[nt][ns] * sc1);
                }
            }
        }
        __syncthreads();
        constexpr uint32_t U4_PER_ROW = BN / 8u;
        const uint4* s_epi_u4 = reinterpret_cast<const uint4*>(s_epi);
        if (bn0 + BN <= N) {
            const uint32_t total_u4 = nm * U4_PER_ROW;
            for (uint32_t idx = tid; idx < total_u4; idx += THREADS) {
                const uint32_t tok = idx / U4_PER_ROW;
                const uint32_t c8  = idx % U4_PER_ROW;
                *(uint4*)(y + (size_t)(m0 + tok) * N + bn0 + c8 * 8u) = s_epi_u4[idx];
            }
        } else {
            for (uint32_t idx = tid; idx < nm * BN; idx += THREADS) {
                const uint32_t tok = idx / BN;
                const uint32_t c   = idx % BN;
                if (bn0 + c < N) y[(size_t)(m0 + tok) * N + bn0 + c] = s_epi[idx];
            }
        }
    } else {
        #pragma unroll
        for (uint32_t nt = 0u; nt < N_TILES; ++nt) {
            const uint32_t r0 = bn0 + (nw * N_TILES + nt) * 16u + g;
            const uint32_t r1 = r0 + 8u;
            const float sc0 = IS_INT8 ? 1.0f : ((r0 < N) ? scale[r0] : 0.0f);
            const float sc1 = IS_INT8 ? 1.0f : ((r1 < N) ? scale[r1] : 0.0f);
            #pragma unroll
            for (uint32_t ns = 0u; ns < NS; ++ns) {
                const uint32_t ta = m_off + ns * 8u + t * 2u;
                const uint32_t tb = ta + 1u;
                if (ta < nm) {
                    if (r0 < N) y[(size_t)(m0 + ta) * N + r0] = d0[nt][ns] * sc0;
                    if (r1 < N) y[(size_t)(m0 + ta) * N + r1] = d2[nt][ns] * sc1;
                }
                if (tb < nm) {
                    if (r0 < N) y[(size_t)(m0 + tb) * N + r0] = d1[nt][ns] * sc0;
                    if (r1 < N) y[(size_t)(m0 + tb) * N + r1] = d3[nt][ns] * sc1;
                }
            }
        }
    }
}

/* Fused 4-way (103 tiles) or 6-way (135 tiles) Prefill (M = 128..1024) Direct SM121 BF16-TC Attention Projection:
 *   BN=64, BM=128, K_TILE=128 (LDG.256), K_SUB=64 (2-stage cp.async), static 40 KiB SMEM, coalesced STG.128! */
template <bool IS_INT8, uint32_t NW, uint32_t MW>
__global__ void __launch_bounds__(NW * MW * 32u) k_dense_attn_fused_tc_large(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ wq,    const float* __restrict__ sq,
    const uint8_t* __restrict__ wr,    const float* __restrict__ sr,
    const uint8_t* __restrict__ wgate, const float* __restrict__ sgate,
    const __nv_bfloat16* __restrict__ wsink,
    const uint8_t* __restrict__ wk,    const float* __restrict__ sk,
    const uint8_t* __restrict__ wv,    const float* __restrict__ sv,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ r_out,
    __nv_bfloat16* __restrict__ gate_out,
    float* __restrict__ sink_out,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out,
    uint32_t M, uint32_t total_tiles)
{
    constexpr uint32_t BN      = 64u;
    constexpr uint32_t BM      = 128u;
    constexpr uint32_t THREADS = NW * MW * 32u;
    constexpr uint32_t RN_W    = BN / NW;
    constexpr uint32_t N_TILES = RN_W / 16u;
    constexpr uint32_t BM_W    = BM / MW;
    constexpr uint32_t NS      = BM_W / 8u;
    constexpr uint32_t NBLKS   = INK2_H / 128u; /* 18 */

    const uint32_t tile = blockIdx.x;
    const uint32_t m0   = blockIdx.y * BM;
    if (tile >= total_tiles || m0 >= M) return;
    const uint32_t nm = (M - m0 < BM) ? (M - m0) : BM;

    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t nw    = warp % NW;
    const uint32_t mw    = warp / NW;
    const uint32_t g     = lane >> 2;
    const uint32_t t     = lane & 3u;
    const uint32_t m_off = mw * BM_W;

    __shared__ uint4 s_x[2][BM][8];
    __shared__ uint4 s_w[BN][8];

    const bool evict = (gridDim.y == 1u);
    const uint64_t pol = l2_evict_first_policy();

    /* Tile 102: BF16 attn_sink_proj (INK2_HQ = 24 rows -> float sink_out) */
    if (tile == 102u) {
        float sd0[N_TILES][NS], sd1[N_TILES][NS], sd2[N_TILES][NS], sd3[N_TILES][NS];
        #pragma unroll
        for (uint32_t nt = 0u; nt < N_TILES; ++nt) {
            #pragma unroll
            for (uint32_t ns = 0u; ns < NS; ++ns) {
                sd0[nt][ns] = 0.0f; sd1[nt][ns] = 0.0f; sd2[nt][ns] = 0.0f; sd3[nt][ns] = 0.0f;
            }
        }
        for (uint32_t k0 = 0u; k0 < INK2_H; k0 += 64u) {
            if (tid < 256u) {
                const uint32_t row = tid >> 2;
                const uint32_t c4  = tid & 3u;
                uint4 wa = make_uint4(0u, 0u, 0u, 0u), wb = make_uint4(0u, 0u, 0u, 0u);
                if (row < INK2_HQ) {
                    const __nv_bfloat16* ptr = wsink + (size_t)row * INK2_H + k0 + c4 * 16u;
                    if (evict) ld_evict_first_256b_u8(ptr, pol, wa, wb);
                    else       ld_stream_256b_u8(ptr, wa, wb);
                }
                s_w[row][dense_swiz_sw8(row, c4 * 2u + 0u)] = wa;
                s_w[row][dense_swiz_sw8(row, c4 * 2u + 1u)] = wb;
            }
            constexpr uint32_t X_U4 = BM * 8u;
            #pragma unroll
            for (uint32_t idx = tid; idx < X_U4; idx += THREADS) {
                const uint32_t tok = idx >> 3;
                const uint32_t c8  = idx & 7u;
                const uint32_t cs  = dense_swiz_k64_u4(tok, c8);
                const int sz = (tok < nm) ? 16 : 0;
                const uint32_t t_safe = (tok < nm) ? tok : 0u;
                cp_async_ca_16(&s_x[0][tok][cs], x + (size_t)(m0 + t_safe) * INK2_H + k0 + c8 * 8u, sz);
            }
            cp_async_commit();
            cp_async_wait_all();
            __syncthreads();

            #pragma unroll
            for (uint32_t p = 0u; p < 2u; ++p) {
                const uint32_t w_col = t * 2u + p;
                const uint32_t cs    = dense_swiz_k64_u4(g, w_col);
                uint4 w0[N_TILES], w1[N_TILES];
                #pragma unroll
                for (uint32_t nt = 0u; nt < N_TILES; ++nt) {
                    const uint32_t r0_loc = (nw * N_TILES + nt) * 16u + g;
                    const uint32_t r1_loc = r0_loc + 8u;
                    w0[nt] = s_w[r0_loc][dense_swiz_sw8(r0_loc, w_col)];
                    w1[nt] = s_w[r1_loc][dense_swiz_sw8(r1_loc, w_col)];
                }
                #pragma unroll
                for (uint32_t ns = 0u; ns < NS; ++ns) {
                    const uint4 xv = s_x[0][m_off + ns * 8u + g][cs];
                    #pragma unroll
                    for (uint32_t nt = 0u; nt < N_TILES; ++nt) {
                        mma_m16n8k16_bf16_f32(sd0[nt][ns], sd1[nt][ns], sd2[nt][ns], sd3[nt][ns],
                                              w0[nt].x, w1[nt].x, w0[nt].y, w1[nt].y, xv.x, xv.y);
                        mma_m16n8k16_bf16_f32(sd0[nt][ns], sd1[nt][ns], sd2[nt][ns], sd3[nt][ns],
                                              w0[nt].z, w1[nt].z, w0[nt].w, w1[nt].w, xv.z, xv.w);
                    }
                }
            }
            __syncthreads();
        }
        #pragma unroll
        for (uint32_t nt = 0u; nt < N_TILES; ++nt) {
            const uint32_t r0 = (nw * N_TILES + nt) * 16u + g;
            const uint32_t r1 = r0 + 8u;
            #pragma unroll
            for (uint32_t ns = 0u; ns < NS; ++ns) {
                const uint32_t ta = m_off + ns * 8u + t * 2u;
                const uint32_t tb = ta + 1u;
                if (ta < nm) {
                    if (r0 < INK2_HQ) sink_out[(size_t)(m0 + ta) * INK2_HQ + r0] = sd0[nt][ns];
                    if (r1 < INK2_HQ) sink_out[(size_t)(m0 + ta) * INK2_HQ + r1] = sd2[nt][ns];
                }
                if (tb < nm) {
                    if (r0 < INK2_HQ) sink_out[(size_t)(m0 + tb) * INK2_HQ + r0] = sd1[nt][ns];
                    if (r1 < INK2_HQ) sink_out[(size_t)(m0 + tb) * INK2_HQ + r1] = sd3[nt][ns];
                }
            }
        }
        return;
    }

    const uint8_t* w_base = nullptr;
    const float*   s_base = nullptr;
    __nv_bfloat16* dst    = nullptr;
    uint32_t lr_base = 0u;
    uint32_t out_n   = 0u;

    if (tile < 48u) {
        lr_base = tile * 64u;           w_base = wq;    s_base = sq;    dst = q_out;    out_n = INK2_Q_DIM;
    } else if (tile < 96u) {
        lr_base = (tile - 48u) * 64u;   w_base = wgate; s_base = sgate; dst = gate_out; out_n = INK2_Q_DIM;
    } else if (tile < 102u) {
        lr_base = (tile - 96u) * 64u;   w_base = wr;    s_base = sr;    dst = r_out;    out_n = INK2_REL_DIM;
    } else if (tile < 119u) {
        lr_base = (tile - 103u) * 64u;  w_base = wk;    s_base = sk;    dst = k_out;    out_n = INK2_KV_DIM;
    } else {
        lr_base = (tile - 119u) * 64u;  w_base = wv;    s_base = sv;    dst = v_out;    out_n = INK2_KV_DIM;
    }

    auto issue_x64 = [&](uint32_t stage, uint32_t k_sub) {
        constexpr uint32_t X_U4 = BM * 8u;
        #pragma unroll
        for (uint32_t idx = tid; idx < X_U4; idx += THREADS) {
            const uint32_t tok = idx >> 3;
            const uint32_t c8  = idx & 7u;
            const uint32_t cs  = dense_swiz_k64_u4(tok, c8);
            const int sz = (tok < nm) ? 16 : 0;
            const uint32_t t_safe = (tok < nm) ? tok : 0u;
            cp_async_ca_16(&s_x[stage][tok][cs], x + (size_t)(m0 + t_safe) * INK2_H + k_sub + c8 * 8u, sz);
        }
        cp_async_commit();
    };

    uint4 rw_a = make_uint4(0u, 0u, 0u, 0u);
    uint4 rw_b = make_uint4(0u, 0u, 0u, 0u);
    auto prefetch_w128 = [&](uint32_t k0) {
        if (tid < 256u) {
            const uint32_t row = tid >> 2;
            const uint32_t c4  = tid & 3u;
            const uint8_t* ptr = w_base + (size_t)(lr_base + row) * INK2_H + k0 + c4 * 32u;
            if (evict) ld_evict_first_256b_u8(ptr, pol, rw_a, rw_b);
            else       ld_stream_256b_u8(ptr, rw_a, rw_b);
        }
    };
    auto store_w128_smem = [&]() {
        if (tid < 256u) {
            const uint32_t row = tid >> 2;
            const uint32_t c4  = tid & 3u;
            s_w[row][dense_swiz_sw8(row, c4 * 2u + 0u)] = rw_a;
            s_w[row][dense_swiz_sw8(row, c4 * 2u + 1u)] = rw_b;
        }
    };

    float d0[N_TILES][NS], d1[N_TILES][NS], d2[N_TILES][NS], d3[N_TILES][NS];
    #pragma unroll
    for (uint32_t nt = 0u; nt < N_TILES; ++nt) {
        #pragma unroll
        for (uint32_t ns = 0u; ns < NS; ++ns) {
            d0[nt][ns] = 0.0f; d1[nt][ns] = 0.0f; d2[nt][ns] = 0.0f; d3[nt][ns] = 0.0f;
        }
    }

    auto compute_sub64 = [&](uint32_t x_stage, uint32_t sub_idx,
                             float (&a_d0)[N_TILES][NS], float (&a_d1)[N_TILES][NS],
                             float (&a_d2)[N_TILES][NS], float (&a_d3)[N_TILES][NS]) {
        const uint32_t w_col = sub_idx * 4u + t;
        uint4 w0[N_TILES], w1[N_TILES];
        #pragma unroll
        for (uint32_t nt = 0u; nt < N_TILES; ++nt) {
            const uint32_t r0_loc = (nw * N_TILES + nt) * 16u + g;
            const uint32_t r1_loc = r0_loc + 8u;
            w0[nt] = s_w[r0_loc][dense_swiz_sw8(r0_loc, w_col)];
            w1[nt] = s_w[r1_loc][dense_swiz_sw8(r1_loc, w_col)];
        }
        auto run_step = [&](uint32_t p, bool hi_half) {
            uint32_t a0_0[N_TILES], a1_0[N_TILES], a2_0[N_TILES], a3_0[N_TILES];
            uint32_t a0_1[N_TILES], a1_1[N_TILES], a2_1[N_TILES], a3_1[N_TILES];
            #pragma unroll
            for (uint32_t nt = 0u; nt < N_TILES; ++nt) {
                const uint32_t q0a = hi_half ? w0[nt].z : w0[nt].x;
                const uint32_t q0b = hi_half ? w0[nt].w : w0[nt].y;
                const uint32_t q1a = hi_half ? w1[nt].z : w1[nt].x;
                const uint32_t q1b = hi_half ? w1[nt].w : w1[nt].y;
                if constexpr (IS_INT8) {
                    int8x4_to_bf16x2x2(q0a, a0_0[nt], a2_0[nt]);
                    int8x4_to_bf16x2x2(q1a, a1_0[nt], a3_0[nt]);
                    int8x4_to_bf16x2x2(q0b, a0_1[nt], a2_1[nt]);
                    int8x4_to_bf16x2x2(q1b, a1_1[nt], a3_1[nt]);
                } else {
                    e4m3x4_to_bf16x2x2_sm121(q0a, a0_0[nt], a2_0[nt]);
                    e4m3x4_to_bf16x2x2_sm121(q1a, a1_0[nt], a3_0[nt]);
                    e4m3x4_to_bf16x2x2_sm121(q0b, a0_1[nt], a2_1[nt]);
                    e4m3x4_to_bf16x2x2_sm121(q1b, a1_1[nt], a3_1[nt]);
                }
            }
            const uint32_t cs = dense_swiz_k64_u4(g, t * 2u + p);
            #pragma unroll
            for (uint32_t ns = 0u; ns < NS; ++ns) {
                const uint4 xv = s_x[x_stage][m_off + ns * 8u + g][cs];
                #pragma unroll
                for (uint32_t nt = 0u; nt < N_TILES; ++nt) {
                    mma_m16n8k16_bf16_f32(a_d0[nt][ns], a_d1[nt][ns], a_d2[nt][ns], a_d3[nt][ns],
                                          a0_0[nt], a1_0[nt], a2_0[nt], a3_0[nt], xv.x, xv.y);
                    mma_m16n8k16_bf16_f32(a_d0[nt][ns], a_d1[nt][ns], a_d2[nt][ns], a_d3[nt][ns],
                                          a0_1[nt], a1_1[nt], a2_1[nt], a3_1[nt], xv.z, xv.w);
                }
            }
        };
        run_step(0u, false);
        run_step(1u, true);
    };

    prefetch_w128(0u);
    issue_x64(0u, 0u);
    store_w128_smem();
    cp_async_wait_all();
    __syncthreads();

    for (uint32_t k0 = 0u; k0 < INK2_H; k0 += 128u) {
        const bool has_next = (k0 + 128u < INK2_H);
        issue_x64(1u, k0 + 64u);

        if constexpr (IS_INT8) {
            const uint32_t blk = k0 >> 7;
            float sc0_v[N_TILES], sc1_v[N_TILES];
            #pragma unroll
            for (uint32_t nt = 0u; nt < N_TILES; ++nt) {
                const uint32_t r0 = lr_base + (nw * N_TILES + nt) * 16u + g;
                const uint32_t r1 = r0 + 8u;
                sc0_v[nt] = __ldg(s_base + (size_t)r0 * NBLKS + blk);
                sc1_v[nt] = __ldg(s_base + (size_t)r1 * NBLKS + blk);
            }
            float b0[N_TILES][NS], b1[N_TILES][NS], b2[N_TILES][NS], b3[N_TILES][NS];
            #pragma unroll
            for (uint32_t nt = 0u; nt < N_TILES; ++nt) {
                #pragma unroll
                for (uint32_t ns = 0u; ns < NS; ++ns) {
                    b0[nt][ns] = 0.0f; b1[nt][ns] = 0.0f; b2[nt][ns] = 0.0f; b3[nt][ns] = 0.0f;
                }
            }
            compute_sub64(0u, 0u, b0, b1, b2, b3);
            cp_async_wait_all();
            __syncthreads();

            if (has_next) {
                prefetch_w128(k0 + 128u);
                issue_x64(0u, k0 + 128u);
            }
            compute_sub64(1u, 1u, b0, b1, b2, b3);
            #pragma unroll
            for (uint32_t nt = 0u; nt < N_TILES; ++nt) {
                #pragma unroll
                for (uint32_t ns = 0u; ns < NS; ++ns) {
                    d0[nt][ns] = fmaf(b0[nt][ns], sc0_v[nt], d0[nt][ns]);
                    d1[nt][ns] = fmaf(b1[nt][ns], sc0_v[nt], d1[nt][ns]);
                    d2[nt][ns] = fmaf(b2[nt][ns], sc1_v[nt], d2[nt][ns]);
                    d3[nt][ns] = fmaf(b3[nt][ns], sc1_v[nt], d3[nt][ns]);
                }
            }
            __syncthreads();
        } else {
            compute_sub64(0u, 0u, d0, d1, d2, d3);
            cp_async_wait_all();
            __syncthreads();

            if (has_next) {
                prefetch_w128(k0 + 128u);
                issue_x64(0u, k0 + 128u);
            }
            compute_sub64(1u, 1u, d0, d1, d2, d3);
            __syncthreads();
        }

        if (has_next) {
            store_w128_smem();
            cp_async_wait_all();
            __syncthreads();
        }
    }

    __nv_bfloat16* s_epi = reinterpret_cast<__nv_bfloat16*>(&s_x[0][0][0]);
    #pragma unroll
    for (uint32_t nt = 0u; nt < N_TILES; ++nt) {
        const uint32_t r0_loc = (nw * N_TILES + nt) * 16u + g;
        const uint32_t r1_loc = r0_loc + 8u;
        const uint32_t r0 = lr_base + r0_loc;
        const uint32_t r1 = lr_base + r1_loc;
        const float sc0 = IS_INT8 ? 1.0f : s_base[r0];
        const float sc1 = IS_INT8 ? 1.0f : s_base[r1];
        #pragma unroll
        for (uint32_t ns = 0u; ns < NS; ++ns) {
            const uint32_t ta = m_off + ns * 8u + t * 2u;
            const uint32_t tb = ta + 1u;
            if (ta < nm) {
                s_epi[ta * BN + r0_loc] = f32_to_bf16(d0[nt][ns] * sc0);
                s_epi[ta * BN + r1_loc] = f32_to_bf16(d2[nt][ns] * sc1);
            }
            if (tb < nm) {
                s_epi[tb * BN + r0_loc] = f32_to_bf16(d1[nt][ns] * sc0);
                s_epi[tb * BN + r1_loc] = f32_to_bf16(d3[nt][ns] * sc1);
            }
        }
    }
    __syncthreads();
    constexpr uint32_t U4_PER_ROW = BN / 8u;
    const uint4* s_epi_u4 = reinterpret_cast<const uint4*>(s_epi);
    const uint32_t total_u4 = nm * U4_PER_ROW;
    for (uint32_t idx = tid; idx < total_u4; idx += THREADS) {
        const uint32_t tok = idx / U4_PER_ROW;
        const uint32_t c8  = idx % U4_PER_ROW;
        *(uint4*)(dst + (size_t)(m0 + tok) * out_n + lr_base + c8 * 8u) = s_epi_u4[idx];
    }
}

template <typename OutT, uint32_t K_FIXED>
static void dispatch_fp8_gemm_small(const __nv_bfloat16* d_x,
                                    const uint8_t* d_w,
                                    const float* d_scale,
                                    OutT* d_y,
                                    uint32_t M, uint32_t N,
                                    cudaStream_t stream) {
    if (N > 4096u) {
        if (M <= 8u) {
            dim3 g((N + 63u) / 64u, 1u);
            k_fp8_gemm_small_tc_nw4<OutT, 8u, K_FIXED><<<g, 128, 0, stream>>>(d_x, d_w, d_scale, d_y, M, N);
        } else if (M <= 16u) {
            dim3 g((N + 63u) / 64u, 1u);
            k_fp8_gemm_small_tc_nw4<OutT, 16u, K_FIXED><<<g, 128, 0, stream>>>(d_x, d_w, d_scale, d_y, M, N);
        } else if (M <= 32u) {
            dim3 g((N + 63u) / 64u, 1u);
            k_fp8_gemm_small_tc_nw4<OutT, 32u, K_FIXED><<<g, 128, 0, stream>>>(d_x, d_w, d_scale, d_y, M, N);
        } else if (M <= 64u) {
            dim3 g((N + 63u) / 64u, 1u);
            k_fp8_gemm_small_tc_2d<OutT, 64u, 64u, 4u, 2u, K_FIXED><<<g, 256, 0, stream>>>(d_x, d_w, d_scale, d_y, M, N);
        } else {
            dim3 g((N + 63u) / 64u, (M + 127u) / 128u);
            k_dense_quant_tc_large<OutT, false, 2u, 4u, K_FIXED><<<g, 256, 0, stream>>>(d_x, d_w, d_scale, d_y, M, N);
        }
    } else {
        if (M <= 8u) {
            dim3 g((N + 15u) / 16u, 1u);
            k_fp8_gemm_small_tc_kw3<OutT, 8u, K_FIXED><<<g, 96, 0, stream>>>(d_x, d_w, d_scale, d_y, M, N);
        } else if (M <= 16u) {
            dim3 g((N + 15u) / 16u, 1u);
            k_fp8_gemm_small_tc_kw3<OutT, 16u, K_FIXED><<<g, 96, 0, stream>>>(d_x, d_w, d_scale, d_y, M, N);
        } else if (M <= 32u) {
            dim3 g((N + 31u) / 32u, 1u);
            k_fp8_gemm_small_tc_2d<OutT, 32u, 32u, 2u, 2u, K_FIXED><<<g, 128, 0, stream>>>(d_x, d_w, d_scale, d_y, M, N);
        } else if (M <= 64u) {
            dim3 g((N + 31u) / 32u, 1u);
            k_fp8_gemm_small_tc_2d<OutT, 32u, 64u, 2u, 2u, K_FIXED><<<g, 128, 0, stream>>>(d_x, d_w, d_scale, d_y, M, N);
        } else if (N <= 1024u && M <= 128u) {
            dim3 g((N + 31u) / 32u, 1u);
            k_fp8_gemm_small_tc_2d<OutT, 32u, 128u, 2u, 4u, K_FIXED><<<g, 256, 0, stream>>>(d_x, d_w, d_scale, d_y, M, N);
        } else {
            dim3 g((N + 63u) / 64u, (M + 127u) / 128u);
            k_dense_quant_tc_large<OutT, false, 2u, 4u, K_FIXED><<<g, 256, 0, stream>>>(d_x, d_w, d_scale, d_y, M, N);
        }
    }
}

template <typename OutT, uint32_t K_FIXED>
static void dispatch_int8_gemm_small(const __nv_bfloat16* d_x,
                                     const int8_t* d_w,
                                     const float* d_scale,
                                     OutT* d_y,
                                     uint32_t M, uint32_t N,
                                     cudaStream_t stream) {
    if (N > 4096u) {
        if (M <= 8u) {
            dim3 g((N + 63u) / 64u, 1u);
            k_int8_gemm_small_tc_nw4<OutT, 8u, K_FIXED><<<g, 128, 0, stream>>>(d_x, d_w, d_scale, d_y, M, N);
        } else if (M <= 16u) {
            dim3 g((N + 63u) / 64u, 1u);
            k_int8_gemm_small_tc_nw4<OutT, 16u, K_FIXED><<<g, 128, 0, stream>>>(d_x, d_w, d_scale, d_y, M, N);
        } else if (M <= 32u) {
            dim3 g((N + 63u) / 64u, 1u);
            k_int8_gemm_small_tc_nw4<OutT, 32u, K_FIXED><<<g, 128, 0, stream>>>(d_x, d_w, d_scale, d_y, M, N);
        } else if (M <= 64u) {
            dim3 g((N + 63u) / 64u, 1u);
            k_int8_gemm_small_tc_2d<OutT, 64u, 64u, 4u, 2u, K_FIXED><<<g, 256, 0, stream>>>(d_x, d_w, d_scale, d_y, M, N);
        } else {
            dim3 g((N + 63u) / 64u, (M + 127u) / 128u);
            k_dense_quant_tc_large<OutT, true, 4u, 4u, K_FIXED><<<g, 512, 0, stream>>>(
                d_x, reinterpret_cast<const uint8_t*>(d_w), d_scale, d_y, M, N);
        }
    } else {
        if (M <= 8u) {
            dim3 g((N + 15u) / 16u, 1u);
            k_int8_gemm_small_tc_kw3<OutT, 8u, K_FIXED><<<g, 96, 0, stream>>>(d_x, d_w, d_scale, d_y, M, N);
        } else if (M <= 16u) {
            dim3 g((N + 15u) / 16u, 1u);
            k_int8_gemm_small_tc_kw3<OutT, 16u, K_FIXED><<<g, 96, 0, stream>>>(d_x, d_w, d_scale, d_y, M, N);
        } else if (M <= 32u) {
            dim3 g((N + 31u) / 32u, 1u);
            k_int8_gemm_small_tc_2d<OutT, 32u, 32u, 2u, 2u, K_FIXED><<<g, 128, 0, stream>>>(d_x, d_w, d_scale, d_y, M, N);
        } else if (M <= 64u) {
            dim3 g((N + 31u) / 32u, 1u);
            k_int8_gemm_small_tc_2d<OutT, 32u, 64u, 2u, 2u, K_FIXED><<<g, 128, 0, stream>>>(d_x, d_w, d_scale, d_y, M, N);
        } else if (N <= 1024u && M <= 128u) {
            dim3 g((N + 31u) / 32u, 1u);
            k_int8_gemm_small_tc_2d<OutT, 32u, 128u, 2u, 4u, K_FIXED><<<g, 256, 0, stream>>>(d_x, d_w, d_scale, d_y, M, N);
        } else {
            dim3 g((N + 63u) / 64u, (M + 127u) / 128u);
            k_dense_quant_tc_large<OutT, true, 4u, 4u, K_FIXED><<<g, 512, 0, stream>>>(
                d_x, reinterpret_cast<const uint8_t*>(d_w), d_scale, d_y, M, N);
        }
    }
}

/* ============================================================================
 * 6B. Direct Small-M (M=2..63) NVFP4 BF16-TC GEMM & Fused Attention / KV+DynW
 *     - Bit-exact SM121 cvt.rn.bf16x2.e2m1x2 + mul.bf16x2(ue4m3) -> BF16 TC MMA
 *     - Eliminates dequant_nvfp4_to_bf16 + cuBLAS during DSpark verify (M=4,8,16)
 * ============================================================================ */

template <uint32_t NS, uint32_t BM>
__device__ __forceinline__ void dense_nvfp4_mma_step8(
    float (&d0)[NS], float (&d1)[NS], float (&d2)[NS], float (&d3)[NS],
    uint32_t w0_8, uint32_t w1_8,
    uint32_t sc0_bf16x2, uint32_t sc1_bf16x2,
    const uint2 (&s_x)[BM][33], uint32_t g, uint32_t t, uint32_t p_pair,
    uint32_t m_off = 0u)
{
    uint32_t a0_0, a2_0, a0_1, a2_1;
    uint32_t a1_0, a3_0, a1_1, a3_1;
    e2m1x8_to_bf16x2x4_sm121(w0_8, a0_0, a2_0, a0_1, a2_1);
    e2m1x8_to_bf16x2x4_sm121(w1_8, a1_0, a3_0, a1_1, a3_1);
    asm("mul.bf16x2 %0, %0, %4;\n\t"
        "mul.bf16x2 %1, %1, %4;\n\t"
        "mul.bf16x2 %2, %2, %4;\n\t"
        "mul.bf16x2 %3, %3, %4;\n"
        : "+r"(a0_0), "+r"(a2_0), "+r"(a0_1), "+r"(a2_1) : "r"(sc0_bf16x2));
    asm("mul.bf16x2 %0, %0, %4;\n\t"
        "mul.bf16x2 %1, %1, %4;\n\t"
        "mul.bf16x2 %2, %2, %4;\n\t"
        "mul.bf16x2 %3, %3, %4;\n"
        : "+r"(a1_0), "+r"(a3_0), "+r"(a1_1), "+r"(a3_1) : "r"(sc1_bf16x2));

    const uint32_t c0  = t * 8u + p_pair * 2u;
    const uint32_t cs0 = c0 ^ ((c0 & 24u) >> 1);
    const uint32_t c1  = c0 + 1u;
    const uint32_t cs1 = c1 ^ ((c1 & 24u) >> 1);
    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        const uint2 xv0 = s_x[m_off + ns * 8u + g][cs0];
        mma_m16n8k16_bf16_f32(d0[ns], d1[ns], d2[ns], d3[ns], a0_0, a1_0, a2_0, a3_0, xv0.x, xv0.y);
        const uint2 xv1 = s_x[m_off + ns * 8u + g][cs1];
        mma_m16n8k16_bf16_f32(d0[ns], d1[ns], d2[ns], d3[ns], a0_1, a1_1, a2_1, a3_1, xv1.x, xv1.y);
    }
}

/* Medium-N (N <= 4096, small M) NVFP4 BF16-TC GEMM: 16 rows/CTA x 3 K-warps (96 th), K_TILE=128/warp */
template <uint32_t BM, uint32_t K_FIXED>
__global__ void __launch_bounds__(96) k_nvfp4_gemm_small_tc_kw3(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ w,
    const uint8_t* __restrict__ scale,
    const float* __restrict__ outer_scale,
    __nv_bfloat16* __restrict__ y,
    uint32_t M, uint32_t N)
{
    constexpr uint32_t NS = BM / 8u;
    const uint32_t m0 = blockIdx.y * BM;
    if (m0 >= M) return;
    const uint32_t nm = (M - m0 < BM) ? (M - m0) : BM;

    const uint32_t tid  = threadIdx.x;
    const uint32_t kw   = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    const uint32_t r_base = blockIdx.x * 16u;
    const uint32_t r0 = r_base + g;
    const uint32_t r1 = r0 + 8u;
    const bool valid_r0 = (r0 < N);
    const bool valid_r1 = (r1 < N);

    __shared__ uint2 s_x[3][BM][33];
    __shared__ float s_red[3][16][BM];

    float d0[NS], d1[NS], d2[NS], d3[NS];
    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        d0[ns] = 0.0f; d1[ns] = 0.0f; d2[ns] = 0.0f; d3[ns] = 0.0f;
    }

    const bool evict = (gridDim.y == 1u);
    const uint64_t pol = l2_evict_first_policy();
    const uint8_t* wp0 = valid_r0 ? (w + (size_t)r0 * (K_FIXED >> 1)) : nullptr;
    const uint8_t* wp1 = valid_r1 ? (w + (size_t)r1 * (K_FIXED >> 1)) : nullptr;
    const uint8_t* sp0 = valid_r0 ? (scale + (size_t)r0 * (K_FIXED >> 4)) : nullptr;
    const uint8_t* sp1 = valid_r1 ? (scale + (size_t)r1 * (K_FIXED >> 4)) : nullptr;

    for (uint32_t k0 = kw * 128u; k0 < K_FIXED; k0 += 384u) {
        const uint32_t k_byte = (k0 >> 1) + t * 16u;
        const uint32_t k_sf   = (k0 >> 4) + t * 2u;
        uint4 w0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 w1 = make_uint4(0u, 0u, 0u, 0u);
        uint16_t sc0_raw = 0u, sc1_raw = 0u;
        if (valid_r0) {
            w0 = evict ? ld_evict_first_u4(wp0 + k_byte, pol) : ld_cs_u4(wp0 + k_byte);
            sc0_raw = *(const uint16_t*)(sp0 + k_sf);
        }
        if (valid_r1) {
            w1 = evict ? ld_evict_first_u4(wp1 + k_byte, pol) : ld_cs_u4(wp1 + k_byte);
            sc1_raw = *(const uint16_t*)(sp1 + k_sf);
        }
        uint32_t sc0_a, sc0_b, sc1_a, sc1_b;
        e4m3x2_to_bf16x2_pair_sm121(sc0_raw, sc0_a, sc0_b);
        e4m3x2_to_bf16x2_pair_sm121(sc1_raw, sc1_a, sc1_b);

        load_sx_k128_u4<BM, 32u, K_FIXED>(s_x[kw], x, m0, nm, k0, lane);
        __syncwarp();

        dense_nvfp4_mma_step8(d0, d1, d2, d3, w0.x, w1.x, sc0_a, sc1_a, s_x[kw], g, t, 0u);
        dense_nvfp4_mma_step8(d0, d1, d2, d3, w0.y, w1.y, sc0_a, sc1_a, s_x[kw], g, t, 1u);
        dense_nvfp4_mma_step8(d0, d1, d2, d3, w0.z, w1.z, sc0_b, sc1_b, s_x[kw], g, t, 2u);
        dense_nvfp4_mma_step8(d0, d1, d2, d3, w0.w, w1.w, sc0_b, sc1_b, s_x[kw], g, t, 3u);
        __syncwarp();
    }

    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        const uint32_t ta = ns * 8u + t * 2u;
        s_red[kw][g][ta]           = d0[ns];
        s_red[kw][g][ta + 1u]      = d1[ns];
        s_red[kw][g + 8u][ta]      = d2[ns];
        s_red[kw][g + 8u][ta + 1u] = d3[ns];
    }
    __syncthreads();

    for (uint32_t idx = tid; idx < 16u * BM; idx += 96u) {
        const uint32_t r_loc = idx / BM;
        const uint32_t tok   = idx % BM;
        const uint32_t r     = r_base + r_loc;
        if (r < N && tok < nm) {
            const float val = (s_red[0][r_loc][tok] + s_red[1][r_loc][tok] + s_red[2][r_loc][tok]) * outer_scale[r];
            y[(size_t)(m0 + tok) * N + r] = f32_to_bf16(val);
        }
    }
}

/* Fused 4-way (410 tiles) or 6-way (538 tiles) small-batch NVFP4 BF16-TC attention projection
 * (Sink stays BF16; optional wr in FP8 when wr_fp8 != nullptr). */
template <uint32_t BM>
__global__ void __launch_bounds__(96) k_nvfp4_gemm_small_attn_fused(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ wq,       const uint8_t* __restrict__ sq,    const float* __restrict__ oq,
    const uint8_t* __restrict__ wr_n4,    const uint8_t* __restrict__ sr_n4, const float* __restrict__ or_n4,
    const uint8_t* __restrict__ wr_f8,    const float*   __restrict__ sr_f8,
    const uint8_t* __restrict__ wgate,    const uint8_t* __restrict__ sgate, const float* __restrict__ ogate,
    const __nv_bfloat16* __restrict__ wsink,
    const uint8_t* __restrict__ wk,       const uint8_t* __restrict__ sk,    const float* __restrict__ ok,
    const uint8_t* __restrict__ wv,       const uint8_t* __restrict__ sv,    const float* __restrict__ ov,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ r_out,
    __nv_bfloat16* __restrict__ gate_out,
    float* __restrict__ sink_out,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out,
    uint32_t M, uint32_t total_tiles)
{
    constexpr uint32_t NS = BM / 8u;
    const uint32_t tile = blockIdx.x;
    const uint32_t m0   = blockIdx.y * BM;
    if (tile >= total_tiles || m0 >= M) return;
    const uint32_t nm = (M - m0 < BM) ? (M - m0) : BM;

    __shared__ uint2 s_x[3][BM][33];
    __shared__ float s_red[3][16][BM];

    if (tile >= 408u && tile < 410u) {
        fused_bf16_tile_f32_k2304<BM>(x, wsink, sink_out, m0, nm, (tile - 408u) * 16u, INK2_HQ, s_x, s_red);
        return;
    }

    const uint32_t tid  = threadIdx.x;
    const uint32_t kw   = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;
    const bool evict    = (gridDim.y == 1u);
    const uint64_t pol  = l2_evict_first_policy();

    /* Optional FP8 path for wr_du: tiles [384..408) when wr_f8 != nullptr */
    if (tile >= 384u && tile < 408u && wr_f8 != nullptr) {
        const uint32_t lr_base = (tile - 384u) * 16u;
        const uint32_t r0 = lr_base + g;
        const uint32_t r1 = r0 + 8u;
        const uint8_t* wp0 = wr_f8 + (size_t)r0 * INK2_H;
        const uint8_t* wp1 = wr_f8 + (size_t)r1 * INK2_H;

        float d0[NS], d1[NS], d2[NS], d3[NS];
        #pragma unroll
        for (uint32_t ns = 0u; ns < NS; ++ns) {
            d0[ns] = 0.0f; d1[ns] = 0.0f; d2[ns] = 0.0f; d3[ns] = 0.0f;
        }
        for (uint32_t k0 = kw * 128u; k0 < INK2_H; k0 += 384u) {
            const uint32_t k_lane = k0 + t * 32u;
            uint4 w0a, w0b, w1a, w1b;
            if (evict) {
                ld_evict_first_256b_u8(wp0 + k_lane, pol, w0a, w0b);
                ld_evict_first_256b_u8(wp1 + k_lane, pol, w1a, w1b);
            } else {
                ld_stream_256b_u8(wp0 + k_lane, w0a, w0b);
                ld_stream_256b_u8(wp1 + k_lane, w1a, w1b);
            }
            load_sx_k128_u4<BM, 32u, INK2_H>(s_x[kw], x, m0, nm, k0, lane);
            __syncwarp();
            dense_fp8_mma_step4(d0, d1, d2, d3, w0a.x, w1a.x, s_x[kw], g, t, 0u);
            dense_fp8_mma_step4(d0, d1, d2, d3, w0a.y, w1a.y, s_x[kw], g, t, 1u);
            dense_fp8_mma_step4(d0, d1, d2, d3, w0a.z, w1a.z, s_x[kw], g, t, 2u);
            dense_fp8_mma_step4(d0, d1, d2, d3, w0a.w, w1a.w, s_x[kw], g, t, 3u);
            dense_fp8_mma_step4(d0, d1, d2, d3, w0b.x, w1b.x, s_x[kw], g, t, 4u);
            dense_fp8_mma_step4(d0, d1, d2, d3, w0b.y, w1b.y, s_x[kw], g, t, 5u);
            dense_fp8_mma_step4(d0, d1, d2, d3, w0b.z, w1b.z, s_x[kw], g, t, 6u);
            dense_fp8_mma_step4(d0, d1, d2, d3, w0b.w, w1b.w, s_x[kw], g, t, 7u);
            __syncwarp();
        }
        #pragma unroll
        for (uint32_t ns = 0u; ns < NS; ++ns) {
            const uint32_t ta = ns * 8u + t * 2u;
            s_red[kw][g][ta]           = d0[ns];
            s_red[kw][g][ta + 1u]      = d1[ns];
            s_red[kw][g + 8u][ta]      = d2[ns];
            s_red[kw][g + 8u][ta + 1u] = d3[ns];
        }
        __syncthreads();
        for (uint32_t idx = tid; idx < 16u * BM; idx += 96u) {
            const uint32_t r_loc = idx / BM;
            const uint32_t tok   = idx % BM;
            if (tok < nm) {
                const uint32_t r = lr_base + r_loc;
                const float val = (s_red[0][r_loc][tok] + s_red[1][r_loc][tok] + s_red[2][r_loc][tok]) * sr_f8[r];
                r_out[(size_t)(m0 + tok) * INK2_REL_DIM + r] = f32_to_bf16(val);
            }
        }
        return;
    }

    const uint8_t* w_base = nullptr;
    const uint8_t* s_base = nullptr;
    const float*   o_base = nullptr;
    __nv_bfloat16* dst    = nullptr;
    uint32_t lr_base = 0u;
    uint32_t out_n   = 0u;

    if (tile < 192u) {
        lr_base = tile * 16u;          w_base = wq;    s_base = sq;    o_base = oq;    dst = q_out;    out_n = INK2_Q_DIM;
    } else if (tile < 384u) {
        lr_base = (tile - 192u) * 16u; w_base = wgate; s_base = sgate; o_base = ogate; dst = gate_out; out_n = INK2_Q_DIM;
    } else if (tile < 408u) {
        lr_base = (tile - 384u) * 16u; w_base = wr_n4; s_base = sr_n4; o_base = or_n4; dst = r_out;    out_n = INK2_REL_DIM;
    } else if (tile < 474u) {
        lr_base = (tile - 410u) * 16u; w_base = wk;    s_base = sk;    o_base = ok;    dst = k_out;    out_n = INK2_KV_DIM;
    } else {
        lr_base = (tile - 474u) * 16u; w_base = wv;    s_base = sv;    o_base = ov;    dst = v_out;    out_n = INK2_KV_DIM;
    }

    const uint32_t r0 = lr_base + g;
    const uint32_t r1 = r0 + 8u;
    const uint8_t* wp0 = w_base + (size_t)r0 * (INK2_H >> 1);
    const uint8_t* wp1 = w_base + (size_t)r1 * (INK2_H >> 1);
    const uint8_t* sp0 = s_base + (size_t)r0 * (INK2_H >> 4);
    const uint8_t* sp1 = s_base + (size_t)r1 * (INK2_H >> 4);

    float d0[NS], d1[NS], d2[NS], d3[NS];
    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        d0[ns] = 0.0f; d1[ns] = 0.0f; d2[ns] = 0.0f; d3[ns] = 0.0f;
    }

    for (uint32_t k0 = kw * 128u; k0 < INK2_H; k0 += 384u) {
        const uint32_t k_byte = (k0 >> 1) + t * 16u;
        const uint32_t k_sf   = (k0 >> 4) + t * 2u;
        const uint4 w0 = evict ? ld_evict_first_u4(wp0 + k_byte, pol) : ld_cs_u4(wp0 + k_byte);
        const uint4 w1 = evict ? ld_evict_first_u4(wp1 + k_byte, pol) : ld_cs_u4(wp1 + k_byte);
        const uint16_t sc0_raw = *(const uint16_t*)(sp0 + k_sf);
        const uint16_t sc1_raw = *(const uint16_t*)(sp1 + k_sf);
        uint32_t sc0_a, sc0_b, sc1_a, sc1_b;
        e4m3x2_to_bf16x2_pair_sm121(sc0_raw, sc0_a, sc0_b);
        e4m3x2_to_bf16x2_pair_sm121(sc1_raw, sc1_a, sc1_b);

        load_sx_k128_u4<BM, 32u, INK2_H>(s_x[kw], x, m0, nm, k0, lane);
        __syncwarp();

        dense_nvfp4_mma_step8(d0, d1, d2, d3, w0.x, w1.x, sc0_a, sc1_a, s_x[kw], g, t, 0u);
        dense_nvfp4_mma_step8(d0, d1, d2, d3, w0.y, w1.y, sc0_a, sc1_a, s_x[kw], g, t, 1u);
        dense_nvfp4_mma_step8(d0, d1, d2, d3, w0.z, w1.z, sc0_b, sc1_b, s_x[kw], g, t, 2u);
        dense_nvfp4_mma_step8(d0, d1, d2, d3, w0.w, w1.w, sc0_b, sc1_b, s_x[kw], g, t, 3u);
        __syncwarp();
    }

    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        const uint32_t ta = ns * 8u + t * 2u;
        s_red[kw][g][ta]           = d0[ns];
        s_red[kw][g][ta + 1u]      = d1[ns];
        s_red[kw][g + 8u][ta]      = d2[ns];
        s_red[kw][g + 8u][ta + 1u] = d3[ns];
    }
    __syncthreads();

    for (uint32_t idx = tid; idx < 16u * BM; idx += 96u) {
        const uint32_t r_loc = idx / BM;
        const uint32_t tok   = idx % BM;
        if (tok < nm) {
            const uint32_t r = lr_base + r_loc;
            const float val = (s_red[0][r_loc][tok] + s_red[1][r_loc][tok] + s_red[2][r_loc][tok]) * o_base[r];
            dst[(size_t)(m0 + tok) * out_n + r] = f32_to_bf16(val);
        }
    }
}

/* Fused KV(1024, NVFP4) + dyn_sconv weight_proj(32, BF16->F32) = 66 tiles (small M) */
template <uint32_t BM>
__global__ void __launch_bounds__(96) k_nvfp4_gemm_small_kv_dynw_fused(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t* __restrict__ wkv,
    const uint8_t* __restrict__ skv,
    const float* __restrict__ okv,
    const __nv_bfloat16* __restrict__ wwp,
    __nv_bfloat16* __restrict__ kv_out,
    float* __restrict__ dynw_out,
    uint32_t M)
{
    constexpr uint32_t NS = BM / 8u;
    const uint32_t tile = blockIdx.x;
    const uint32_t m0   = blockIdx.y * BM;
    if (tile >= 66u || m0 >= M) return;
    const uint32_t nm = (M - m0 < BM) ? (M - m0) : BM;

    __shared__ uint2 s_x[3][BM][33];
    __shared__ float s_red[3][16][BM];

    if (tile >= 64u) {
        fused_bf16_tile_f32_k2304<BM>(x, wwp, dynw_out, m0, nm, (tile - 64u) * 16u, 32u, s_x, s_red);
        return;
    }

    const uint32_t tid  = threadIdx.x;
    const uint32_t kw   = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;
    const uint32_t lr_base = tile * 16u;
    const uint32_t r0 = lr_base + g;
    const uint32_t r1 = r0 + 8u;

    const uint8_t* wp0 = wkv + (size_t)r0 * (INK2_H >> 1);
    const uint8_t* wp1 = wkv + (size_t)r1 * (INK2_H >> 1);
    const uint8_t* sp0 = skv + (size_t)r0 * (INK2_H >> 4);
    const uint8_t* sp1 = skv + (size_t)r1 * (INK2_H >> 4);

    float d0[NS], d1[NS], d2[NS], d3[NS];
    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        d0[ns] = 0.0f; d1[ns] = 0.0f; d2[ns] = 0.0f; d3[ns] = 0.0f;
    }

    const bool evict = (gridDim.y == 1u);
    const uint64_t pol = l2_evict_first_policy();
    for (uint32_t k0 = kw * 128u; k0 < INK2_H; k0 += 384u) {
        const uint32_t k_byte = (k0 >> 1) + t * 16u;
        const uint32_t k_sf   = (k0 >> 4) + t * 2u;
        const uint4 w0 = evict ? ld_evict_first_u4(wp0 + k_byte, pol) : ld_cs_u4(wp0 + k_byte);
        const uint4 w1 = evict ? ld_evict_first_u4(wp1 + k_byte, pol) : ld_cs_u4(wp1 + k_byte);
        const uint16_t sc0_raw = *(const uint16_t*)(sp0 + k_sf);
        const uint16_t sc1_raw = *(const uint16_t*)(sp1 + k_sf);
        uint32_t sc0_a, sc0_b, sc1_a, sc1_b;
        e4m3x2_to_bf16x2_pair_sm121(sc0_raw, sc0_a, sc0_b);
        e4m3x2_to_bf16x2_pair_sm121(sc1_raw, sc1_a, sc1_b);

        load_sx_k128_u4<BM, 32u, INK2_H>(s_x[kw], x, m0, nm, k0, lane);
        __syncwarp();

        dense_nvfp4_mma_step8(d0, d1, d2, d3, w0.x, w1.x, sc0_a, sc1_a, s_x[kw], g, t, 0u);
        dense_nvfp4_mma_step8(d0, d1, d2, d3, w0.y, w1.y, sc0_a, sc1_a, s_x[kw], g, t, 1u);
        dense_nvfp4_mma_step8(d0, d1, d2, d3, w0.z, w1.z, sc0_b, sc1_b, s_x[kw], g, t, 2u);
        dense_nvfp4_mma_step8(d0, d1, d2, d3, w0.w, w1.w, sc0_b, sc1_b, s_x[kw], g, t, 3u);
        __syncwarp();
    }

    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        const uint32_t ta = ns * 8u + t * 2u;
        s_red[kw][g][ta]           = d0[ns];
        s_red[kw][g][ta + 1u]      = d1[ns];
        s_red[kw][g + 8u][ta]      = d2[ns];
        s_red[kw][g + 8u][ta + 1u] = d3[ns];
    }
    __syncthreads();

    for (uint32_t idx = tid; idx < 16u * BM; idx += 96u) {
        const uint32_t r_loc = idx / BM;
        const uint32_t tok   = idx % BM;
        if (tok < nm) {
            const uint32_t r = lr_base + r_loc;
            const float val = (s_red[0][r_loc][tok] + s_red[1][r_loc][tok] + s_red[2][r_loc][tok]) * okv[r];
            kv_out[(size_t)(m0 + tok) * INK2_KV_DIM + r] = f32_to_bf16(val);
        }
    }
}

} /* anonymous namespace */

void launch_fp8_gemm_small_bf16(const __nv_bfloat16* d_x,
                                const uint8_t* d_w,
                                const float* d_scale,
                                __nv_bfloat16* d_y,
                                uint32_t M, uint32_t N, uint32_t K,
                                cudaStream_t stream) {
    if (M == 0u || N == 0u) return;
    if (K == 2304u) {
        dispatch_fp8_gemm_small<__nv_bfloat16, 2304u>(d_x, d_w, d_scale, d_y, M, N, stream);
    } else if (K == 3072u) {
        dispatch_fp8_gemm_small<__nv_bfloat16, 3072u>(d_x, d_w, d_scale, d_y, M, N, stream);
    } else {
        launch_fp8_gemv_bf16(d_x, d_w, d_scale, d_y, M, N, K, stream);
    }
}

void launch_fp8_gemm_small_f32(const __nv_bfloat16* d_x,
                               const uint8_t* d_w,
                               const float* d_scale,
                               float* d_y,
                               uint32_t M, uint32_t N, uint32_t K,
                               cudaStream_t stream) {
    if (M == 0u || N == 0u) return;
    if (K == 2304u) {
        dispatch_fp8_gemm_small<float, 2304u>(d_x, d_w, d_scale, d_y, M, N, stream);
    } else if (K == 3072u) {
        dispatch_fp8_gemm_small<float, 3072u>(d_x, d_w, d_scale, d_y, M, N, stream);
    } else {
        launch_fp8_gemv_f32(d_x, d_w, d_scale, d_y, M, N, K, stream);
    }
}

void launch_int8_gemm_small_bf16(const __nv_bfloat16* d_x,
                                 const int8_t* d_w,
                                 const float* d_scale,
                                 __nv_bfloat16* d_y,
                                 uint32_t M, uint32_t N, uint32_t K,
                                 cudaStream_t stream) {
    if (M == 0u || N == 0u) return;
    if (K == 2304u) {
        dispatch_int8_gemm_small<__nv_bfloat16, 2304u>(d_x, d_w, d_scale, d_y, M, N, stream);
    } else if (K == 3072u) {
        dispatch_int8_gemm_small<__nv_bfloat16, 3072u>(d_x, d_w, d_scale, d_y, M, N, stream);
    } else {
        launch_int8_gemv_bf16(d_x, d_w, d_scale, d_y, M, N, K, stream);
    }
}

void launch_int8_gemm_small_f32(const __nv_bfloat16* d_x,
                                const int8_t* d_w,
                                const float* d_scale,
                                float* d_y,
                                uint32_t M, uint32_t N, uint32_t K,
                                cudaStream_t stream) {
    if (M == 0u || N == 0u) return;
    if (K == 2304u) {
        dispatch_int8_gemm_small<float, 2304u>(d_x, d_w, d_scale, d_y, M, N, stream);
    } else if (K == 3072u) {
        dispatch_int8_gemm_small<float, 3072u>(d_x, d_w, d_scale, d_y, M, N, stream);
    } else {
        launch_int8_gemv_f32(d_x, d_w, d_scale, d_y, M, N, K, stream);
    }
}

void launch_fp8_gemm_small_attn_fused(const __nv_bfloat16* d_x,
                                      const DenseFp8Weight& wq,
                                      const DenseFp8Weight& wr,
                                      const DenseFp8Weight& wgate,
                                      const __nv_bfloat16* d_wsink,
                                      const DenseFp8Weight* wk,
                                      const DenseFp8Weight* wv,
                                      __nv_bfloat16* d_q_out,
                                      __nv_bfloat16* d_r_out,
                                      __nv_bfloat16* d_gate_out,
                                      float* d_sink_out,
                                      __nv_bfloat16* d_k_out,
                                      __nv_bfloat16* d_v_out,
                                      uint32_t M,
                                      cudaStream_t stream) {
    if (M == 0u) return;
    const uint32_t total_tiles_16 = (wk != nullptr) ? 538u : 410u;
    const uint32_t total_tiles_64 = (wk != nullptr) ? 135u : 103u;
    const uint8_t* wkd = wk ? wk->data  : nullptr;
    const float*   wks = wk ? wk->scale : nullptr;
    const uint8_t* wvd = wv ? wv->data  : nullptr;
    const float*   wvs = wv ? wv->scale : nullptr;
    if (M <= 8u) {
        k_fp8_gemm_small_attn_fused<8u><<<dim3(total_tiles_16, 1u), 96, 0, stream>>>(
            d_x, wq.data, wq.scale, wr.data, wr.scale, wgate.data, wgate.scale, d_wsink,
            wkd, wks, wvd, wvs,
            d_q_out, d_r_out, d_gate_out, d_sink_out, d_k_out, d_v_out, M, total_tiles_16);
    } else if (M <= 16u) {
        k_fp8_gemm_small_attn_fused<16u><<<dim3(total_tiles_16, 1u), 96, 0, stream>>>(
            d_x, wq.data, wq.scale, wr.data, wr.scale, wgate.data, wgate.scale, d_wsink,
            wkd, wks, wvd, wvs,
            d_q_out, d_r_out, d_gate_out, d_sink_out, d_k_out, d_v_out, M, total_tiles_16);
    } else if (M <= 32u) {
        k_fp8_gemm_small_attn_fused_tc2d<32u, 1u><<<dim3(total_tiles_64, 1u), 128, 0, stream>>>(
            d_x, wq.data, wq.scale, wr.data, wr.scale, wgate.data, wgate.scale, d_wsink,
            wkd, wks, wvd, wvs,
            d_q_out, d_r_out, d_gate_out, d_sink_out, d_k_out, d_v_out, M, total_tiles_64);
    } else if (M <= 64u) {
        k_fp8_gemm_small_attn_fused_tc2d<64u, 2u><<<dim3(total_tiles_64, 1u), 256, 0, stream>>>(
            d_x, wq.data, wq.scale, wr.data, wr.scale, wgate.data, wgate.scale, d_wsink,
            wkd, wks, wvd, wvs,
            d_q_out, d_r_out, d_gate_out, d_sink_out, d_k_out, d_v_out, M, total_tiles_64);
    } else {
        k_dense_attn_fused_tc_large<false, 2u, 4u><<<dim3(total_tiles_64, (M + 127u) / 128u), 256, 0, stream>>>(
            d_x, wq.data, wq.scale, wr.data, wr.scale, wgate.data, wgate.scale, d_wsink,
            wkd, wks, wvd, wvs,
            d_q_out, d_r_out, d_gate_out, d_sink_out, d_k_out, d_v_out, M, total_tiles_64);
    }
}

void launch_fp8_gemm_small_kv_dynw_fused(const __nv_bfloat16* d_x,
                                         const DenseFp8Weight& wkv,
                                         const __nv_bfloat16* d_wwp,
                                         __nv_bfloat16* d_kv_out,
                                         float* d_dynw_out,
                                         uint32_t M,
                                         cudaStream_t stream) {
    if (M == 0u) return;
    if (M <= 8u) {
        k_fp8_gemm_small_kv_dynw_fused<8u><<<dim3(66u, 1u), 96, 0, stream>>>(
            d_x, wkv.data, wkv.scale, d_wwp, d_kv_out, d_dynw_out, M);
    } else if (M <= 32u) {
        k_fp8_gemm_small_kv_dynw_fused<16u><<<dim3(66u, (M + 15u) / 16u), 96, 0, stream>>>(
            d_x, wkv.data, wkv.scale, d_wwp, d_kv_out, d_dynw_out, M);
    } else if (M <= 64u) {
        k_fp8_gemm_small_kv_dynw_fused_tc2d<64u, 4u><<<dim3(66u, 1u), 128, 0, stream>>>(
            d_x, wkv.data, wkv.scale, d_wwp, d_kv_out, d_dynw_out, M);
    } else {
        k_fp8_gemm_small_kv_dynw_fused_tc2d<128u, 4u><<<dim3(66u, (M + 127u) / 128u), 128, 0, stream>>>(
            d_x, wkv.data, wkv.scale, d_wwp, d_kv_out, d_dynw_out, M);
    }
}

void launch_int8_gemm_small_attn_fused(const __nv_bfloat16* d_x,
                                       const DenseInt8Weight& wq,
                                       const DenseInt8Weight& wr,
                                       const DenseInt8Weight& wgate,
                                       const __nv_bfloat16* d_wsink,
                                       const DenseInt8Weight* wk,
                                       const DenseInt8Weight* wv,
                                       __nv_bfloat16* d_q_out,
                                       __nv_bfloat16* d_r_out,
                                       __nv_bfloat16* d_gate_out,
                                       float* d_sink_out,
                                       __nv_bfloat16* d_k_out,
                                       __nv_bfloat16* d_v_out,
                                       uint32_t M,
                                       cudaStream_t stream) {
    if (M == 0u) return;
    const uint32_t total_tiles_16 = (wk != nullptr) ? 538u : 410u;
    const uint32_t total_tiles_64 = (wk != nullptr) ? 135u : 103u;
    const int8_t* wkd = wk ? wk->data  : nullptr;
    const float*  wks = wk ? wk->scale : nullptr;
    const int8_t* wvd = wv ? wv->data  : nullptr;
    const float*  wvs = wv ? wv->scale : nullptr;
    if (M <= 8u) {
        k_int8_gemm_small_attn_fused<8u><<<dim3(total_tiles_16, 1u), 96, 0, stream>>>(
            d_x, wq.data, wq.scale, wr.data, wr.scale, wgate.data, wgate.scale, d_wsink,
            wkd, wks, wvd, wvs,
            d_q_out, d_r_out, d_gate_out, d_sink_out, d_k_out, d_v_out, M, total_tiles_16);
    } else if (M <= 16u) {
        k_int8_gemm_small_attn_fused<16u><<<dim3(total_tiles_16, 1u), 96, 0, stream>>>(
            d_x, wq.data, wq.scale, wr.data, wr.scale, wgate.data, wgate.scale, d_wsink,
            wkd, wks, wvd, wvs,
            d_q_out, d_r_out, d_gate_out, d_sink_out, d_k_out, d_v_out, M, total_tiles_16);
    } else if (M <= 32u) {
        k_int8_gemm_small_attn_fused_tc2d<32u, 1u><<<dim3(total_tiles_64, 1u), 128, 0, stream>>>(
            d_x, wq.data, wq.scale, wr.data, wr.scale, wgate.data, wgate.scale, d_wsink,
            wkd, wks, wvd, wvs,
            d_q_out, d_r_out, d_gate_out, d_sink_out, d_k_out, d_v_out, M, total_tiles_64);
    } else if (M <= 64u) {
        k_int8_gemm_small_attn_fused_tc2d<64u, 2u><<<dim3(total_tiles_64, 1u), 256, 0, stream>>>(
            d_x, wq.data, wq.scale, wr.data, wr.scale, wgate.data, wgate.scale, d_wsink,
            wkd, wks, wvd, wvs,
            d_q_out, d_r_out, d_gate_out, d_sink_out, d_k_out, d_v_out, M, total_tiles_64);
    } else {
        k_dense_attn_fused_tc_large<true, 4u, 4u><<<dim3(total_tiles_64, (M + 127u) / 128u), 512, 0, stream>>>(
            d_x,
            reinterpret_cast<const uint8_t*>(wq.data), wq.scale,
            reinterpret_cast<const uint8_t*>(wr.data), wr.scale,
            reinterpret_cast<const uint8_t*>(wgate.data), wgate.scale, d_wsink,
            reinterpret_cast<const uint8_t*>(wkd), wks,
            reinterpret_cast<const uint8_t*>(wvd), wvs,
            d_q_out, d_r_out, d_gate_out, d_sink_out, d_k_out, d_v_out, M, total_tiles_64);
    }
}

void launch_int8_gemm_small_kv_dynw_fused(const __nv_bfloat16* d_x,
                                          const DenseInt8Weight& wkv,
                                          const __nv_bfloat16* d_wwp,
                                          __nv_bfloat16* d_kv_out,
                                          float* d_dynw_out,
                                          uint32_t M,
                                          cudaStream_t stream) {
    if (M == 0u) return;
    if (M <= 8u) {
        k_int8_gemm_small_kv_dynw_fused<8u><<<dim3(66u, 1u), 96, 0, stream>>>(
            d_x, wkv.data, wkv.scale, d_wwp, d_kv_out, d_dynw_out, M);
    } else if (M <= 32u) {
        k_int8_gemm_small_kv_dynw_fused<16u><<<dim3(66u, (M + 15u) / 16u), 96, 0, stream>>>(
            d_x, wkv.data, wkv.scale, d_wwp, d_kv_out, d_dynw_out, M);
    } else if (M <= 64u) {
        k_int8_gemm_small_kv_dynw_fused_tc2d<64u, 4u><<<dim3(66u, 1u), 128, 0, stream>>>(
            d_x, wkv.data, wkv.scale, d_wwp, d_kv_out, d_dynw_out, M);
    } else {
        k_int8_gemm_small_kv_dynw_fused_tc2d<128u, 4u><<<dim3(66u, (M + 127u) / 128u), 128, 0, stream>>>(
            d_x, wkv.data, wkv.scale, d_wwp, d_kv_out, d_dynw_out, M);
    }
}

void launch_nvfp4_gemm_small_bf16(const __nv_bfloat16* d_x,
                                  const uint8_t* d_w,
                                  const uint8_t* d_scale,
                                  const float* d_outer_scale,
                                  __nv_bfloat16* d_y,
                                  uint32_t M, uint32_t N, uint32_t K,
                                  cudaStream_t stream) {
    if (M == 0u || N == 0u) return;
    if (K == 2304u) {
        if (M <= 8u) {
            k_nvfp4_gemm_small_tc_kw3<8u, 2304u><<<dim3((N + 15u) / 16u, 1u), 96, 0, stream>>>(
                d_x, d_w, d_scale, d_outer_scale, d_y, M, N);
        } else {
            k_nvfp4_gemm_small_tc_kw3<16u, 2304u><<<dim3((N + 15u) / 16u, (M + 15u) / 16u), 96, 0, stream>>>(
                d_x, d_w, d_scale, d_outer_scale, d_y, M, N);
        }
    } else if (K == 3072u) {
        if (M <= 8u) {
            k_nvfp4_gemm_small_tc_kw3<8u, 3072u><<<dim3((N + 15u) / 16u, 1u), 96, 0, stream>>>(
                d_x, d_w, d_scale, d_outer_scale, d_y, M, N);
        } else {
            k_nvfp4_gemm_small_tc_kw3<16u, 3072u><<<dim3((N + 15u) / 16u, (M + 15u) / 16u), 96, 0, stream>>>(
                d_x, d_w, d_scale, d_outer_scale, d_y, M, N);
        }
    } else {
        launch_nvfp4_gemv_bf16(d_x, d_w, d_scale, d_outer_scale, d_y, M, N, K, stream);
    }
}

void launch_nvfp4_gemm_small_attn_fused(const __nv_bfloat16* d_x,
                                        const DenseNvfp4Weight& wq,
                                        const DenseNvfp4Weight* wr_nvfp4,
                                        const DenseFp8Weight* wr_fp8,
                                        const DenseNvfp4Weight& wgate,
                                        const __nv_bfloat16* d_wsink,
                                        const DenseNvfp4Weight* wk,
                                        const DenseNvfp4Weight* wv,
                                        __nv_bfloat16* d_q_out,
                                        __nv_bfloat16* d_r_out,
                                        __nv_bfloat16* d_gate_out,
                                        float* d_sink_out,
                                        __nv_bfloat16* d_k_out,
                                        __nv_bfloat16* d_v_out,
                                        uint32_t M,
                                        cudaStream_t stream) {
    if (M == 0u) return;
    const uint32_t total_tiles = (wk != nullptr) ? 538u : 410u;
    const uint8_t* wr4_d = wr_nvfp4 ? wr_nvfp4->data        : nullptr;
    const uint8_t* wr4_s = wr_nvfp4 ? wr_nvfp4->scale       : nullptr;
    const float*   wr4_o = wr_nvfp4 ? wr_nvfp4->outer_scale : nullptr;
    const uint8_t* wr8_d = wr_fp8   ? wr_fp8->data          : nullptr;
    const float*   wr8_s = wr_fp8   ? wr_fp8->scale         : nullptr;
    const uint8_t* wkd   = wk ? wk->data        : nullptr;
    const uint8_t* wks   = wk ? wk->scale       : nullptr;
    const float*   wko   = wk ? wk->outer_scale : nullptr;
    const uint8_t* wvd   = wv ? wv->data        : nullptr;
    const uint8_t* wvs   = wv ? wv->scale       : nullptr;
    const float*   wvo   = wv ? wv->outer_scale : nullptr;
    if (M <= 8u) {
        k_nvfp4_gemm_small_attn_fused<8u><<<dim3(total_tiles, 1u), 96, 0, stream>>>(
            d_x,
            wq.data, wq.scale, wq.outer_scale,
            wr4_d, wr4_s, wr4_o,
            wr8_d, wr8_s,
            wgate.data, wgate.scale, wgate.outer_scale,
            d_wsink,
            wkd, wks, wko,
            wvd, wvs, wvo,
            d_q_out, d_r_out, d_gate_out, d_sink_out, d_k_out, d_v_out, M, total_tiles);
    } else {
        k_nvfp4_gemm_small_attn_fused<16u><<<dim3(total_tiles, (M + 15u) / 16u), 96, 0, stream>>>(
            d_x,
            wq.data, wq.scale, wq.outer_scale,
            wr4_d, wr4_s, wr4_o,
            wr8_d, wr8_s,
            wgate.data, wgate.scale, wgate.outer_scale,
            d_wsink,
            wkd, wks, wko,
            wvd, wvs, wvo,
            d_q_out, d_r_out, d_gate_out, d_sink_out, d_k_out, d_v_out, M, total_tiles);
    }
}

void launch_nvfp4_gemm_small_kv_dynw_fused(const __nv_bfloat16* d_x,
                                           const DenseNvfp4Weight& wkv,
                                           const __nv_bfloat16* d_wwp,
                                           __nv_bfloat16* d_kv_out,
                                           float* d_dynw_out,
                                           uint32_t M,
                                           cudaStream_t stream) {
    if (M == 0u) return;
    if (M <= 8u) {
        k_nvfp4_gemm_small_kv_dynw_fused<8u><<<dim3(66u, 1u), 96, 0, stream>>>(
            d_x, wkv.data, wkv.scale, wkv.outer_scale, d_wwp, d_kv_out, d_dynw_out, M);
    } else {
        k_nvfp4_gemm_small_kv_dynw_fused<16u><<<dim3(66u, (M + 15u) / 16u), 96, 0, stream>>>(
            d_x, wkv.data, wkv.scale, wkv.outer_scale, d_wwp, d_kv_out, d_dynw_out, M);
    }
}

size_t ink2_nvfp4_dense_act_2term_bytes(uint32_t M, uint32_t K) {
    return sparkles::sm121::nvfp4_prefill::dense_act_2term_bytes(M, K, false);
}

void launch_transpose_nvfp4_wsf(const uint8_t* d_scale,
                                uint2* d_scale_T,
                                uint32_t N, uint32_t K,
                                cudaStream_t stream) {
    if (!d_scale || !d_scale_T || N == 0u || K == 0u || (K & 127u) != 0u) return;
    (void)sparkles::sm121::nvfp4_prefill::transpose_nvfp4_wsf<
        sparkles::sm121::nvfp4_prefill::WeightScaleLayout::LinearRowMajor>(
        d_scale, d_scale_T, N, K, stream);
}

bool launch_nvfp4_quant_act_2term(const __nv_bfloat16* d_x,
                                  uint8_t* d_act_scratch,
                                  uint32_t M, uint32_t K,
                                  cudaStream_t stream) {
    namespace np = sparkles::sm121::nvfp4_prefill;
    if (!d_x || !d_act_scratch || M == 0u || (K & 127u) != 0u) return false;
    const np::QuantizedAct2TermView view = np::make_act_2term_view(d_act_scratch, M, K, false);
    return np::quantize_bf16_to_nvfp4_2term(d_x, view, stream, false, 0u) == cudaSuccess;
}

bool launch_nvfp4_dense_prefill_2term_prequant(uint8_t* d_act_scratch,
                                               const DenseNvfp4Weight& w,
                                               __nv_bfloat16* d_y,
                                               uint32_t* d_bn_done,
                                               uint32_t M,
                                               bool discard_x_l2,
                                               cudaStream_t stream) {
    namespace np = sparkles::sm121::nvfp4_prefill;
    if (!d_act_scratch || !w.data || !w.scale_T || !d_y || M == 0u ||
        (w.N & 127u) != 0u || (w.K & 127u) != 0u) {
        return false;
    }
    const np::QuantizedAct2TermView act = np::make_act_2term_view(d_act_scratch, M, w.K, false);
    np::DenseNvfp4WeightView wv{};
    wv.w_data              = w.data;
    wv.w_scale             = w.scale;
    wv.pretransposed_wsf_T = w.scale_T;
    wv.row_scale           = w.outer_scale;
    wv.alpha_scale         = 1.0f;
    wv.N                   = w.N;
    wv.K                   = w.K;

    np::DensePrefillConfig cfg{};
    cfg.d_bn_done    = discard_x_l2 ? d_bn_done : nullptr;
    cfg.enable_pdl   = true;
    cfg.discard_x_l2 = discard_x_l2 && (d_bn_done != nullptr);

    np::EpilogueStoreBf16 ep{};
    ep.Y = d_y;
    return np::launch_nvfp4_dense_prefill_2term<
        np::WeightScaleLayout::LinearRowMajor,
        np::EpilogueStoreBf16>(act, wv, ep, cfg, stream) == cudaSuccess;
}

bool launch_nvfp4_dense_prefill_2term(const __nv_bfloat16* d_x,
                                      uint8_t* d_act_scratch,
                                      const DenseNvfp4Weight& w,
                                      __nv_bfloat16* d_y,
                                      uint32_t* d_bn_done,
                                      uint32_t M,
                                      bool discard_x_l2,
                                      cudaStream_t stream) {
    namespace np = sparkles::sm121::nvfp4_prefill;
    if (!d_x || !d_act_scratch || !w.data || !w.scale_T || !d_y || M == 0u ||
        (w.N & 127u) != 0u || (w.K & 127u) != 0u) {
        return false;
    }
    const np::QuantizedAct2TermView act = np::make_act_2term_view(d_act_scratch, M, w.K, false);
    np::DenseNvfp4WeightView wv{};
    wv.w_data              = w.data;
    wv.w_scale             = w.scale;
    wv.pretransposed_wsf_T = w.scale_T;
    wv.row_scale           = w.outer_scale;
    wv.alpha_scale         = 1.0f;
    wv.N                   = w.N;
    wv.K                   = w.K;

    np::DensePrefillConfig cfg{};
    cfg.d_bn_done    = discard_x_l2 ? d_bn_done : nullptr;
    cfg.enable_pdl   = true;
    cfg.discard_x_l2 = discard_x_l2 && (d_bn_done != nullptr);

    np::EpilogueStoreBf16 ep{};
    ep.Y = d_y;
    return np::launch_nvfp4_dense_prefill_2term<
        np::WeightScaleLayout::LinearRowMajor,
        np::EpilogueStoreBf16>(d_x, act, wv, ep, cfg, stream) == cudaSuccess;
}

/* ============================================================================
 * 7D. Native SM121 Early-TMA MXFP8 (OMMA.SF.16832, block-32 UE8M0) Dense Prefill
 *     - Quant-Once on BF16 activations (X -> E4M3 + coalesced transposed X_sf_T)
 *     - L2-hot on-the-fly INT8 blk-128 / FP8 per-row -> MXFP8 (W_e4m3 + W_sf_T)
 *       directly inside d_deq_scratch (ZERO extra persistent VRAM!)
 *     - 128-thread (2x2 warps, 64x64 warp tile -> 4.0 OMMA/LDSM) 3-stage TMA GEMM
 *       with 2 CTAs/SM, L2::evict_last on shared X, and last-CTA L2 discard on W & X!
 *     - Controlled via SPARKLES_INK2_DENSE_PREFILL=mxfp8|1 (default) vs bf16|0.
 * ============================================================================ */

namespace {

static constexpr uint32_t INK2_MXFP8_DENSE_TMA_SMEM = 49280u;

template <uint16_t BID_A, uint16_t BID_B, uint16_t TID_B>
__device__ __forceinline__ void ink2_mma_m16n8k32_mxf8_ue8m0(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb)
{
    const uint16_t bidA = BID_A, tidA = 0u, bidB = BID_B, tidB = TID_B;
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
        "%10, {%11, %12}, %13, {%14, %15};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(sfa), "h"(bidA), "h"(tidA),
          "r"(sfb), "h"(bidB), "h"(tidB));
}

__device__ __forceinline__ void ink2_ue8m0_from_amax(float amax, uint8_t& sf, float& inv_s) {
    if (amax > 0.0f) {
        const float    raw_s = amax * (1.0f / 448.0f);
        const uint32_t bits  = __float_as_uint(raw_s);
        const uint32_t exp   = (bits >> 23) & 0xFFu;
        const uint32_t man   = bits & 0x007FFFFFu;
        uint32_t e = (exp == 0u) ? 1u : (exp + ((man != 0u) ? 1u : 0u));
        if (e > 254u) e = 254u;
        sf    = static_cast<uint8_t>(e);
        inv_s = (e <= 253u) ? __uint_as_float((254u - e) << 23) : 5.877471754111438e-39f;
    } else {
        sf    = 0u;
        inv_s = 0.0f;
    }
}

__device__ __forceinline__ uint32_t ink2_bf16x4_to_e4m3x4(uint32_t b01, uint32_t b23, float mul_f) {
    uint16_t lo, hi;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(lo)
        : "f"(bf16x2_lo_f32(b01) * mul_f), "f"(bf16x2_hi_f32(b01) * mul_f));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(hi)
        : "f"(bf16x2_lo_f32(b23) * mul_f), "f"(bf16x2_hi_f32(b23) * mul_f));
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

/* Coalesced 2D-grid warp-cooperative dynamic MXFP8 (E4M3 + UE8M0 block-32) activation quantizer.
 * Grid: (K/128, ceil(M/32)), Block: 256 (32 tokens x 8 threads/tok, 16 BF16/thread -> LDG.256,
 * 1-step SHFL.BFLY absmax -> 16B STG.128 E4M3 + coalesced transposed uint32_t X_sf_T[K/128, M]). */
__global__ void __launch_bounds__(256) k_ink2_quant_bf16_to_mxfp8(
    const __nv_bfloat16* __restrict__ X,
    uint8_t* __restrict__ X_e4m3,
    uint32_t* __restrict__ X_sf_T,
    uint32_t M, uint32_t K,
    uint32_t* __restrict__ d_bn_done,
    uint32_t n_bn_tiles,
    uint32_t pdl_flags)
{
    namespace nd = sparkles::sm121::nvfp4_prefill::detail;
    const uint32_t k128    = blockIdx.x;
    const uint32_t t0      = blockIdx.y * 32u;
    const uint32_t tid     = threadIdx.x;
    const uint32_t tok_loc = tid >> 3; /* 0..31 */
    const uint32_t lane8   = tid & 7u; /* 0..7 (4 blocks-32 x 2 threads/blk) */
    const uint32_t tok     = t0 + tok_loc;
    const bool     active  = (tok < M);

    if (d_bn_done != nullptr && blockIdx.x == 0u && blockIdx.y == 0u) {
        for (uint32_t i = tid; i < n_bn_tiles; i += 256u) d_bn_done[i] = 0u;
    }

    const uint64_t ef_pol = l2_evict_first_policy();
    uint4 u0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 u1 = make_uint4(0u, 0u, 0u, 0u);
    float amax = 0.0f;
    const size_t elem_off = static_cast<size_t>(tok) * K + static_cast<size_t>(k128) * 128u + static_cast<size_t>(lane8) * 16u;
    if (active) {
        const uint4* src = reinterpret_cast<const uint4*>(X + elem_off);
        if ((reinterpret_cast<uintptr_t>(X) & 31u) == 0u) {
            ld_evict_first_256b_u8(src, ef_pol, u0, u1);
        } else {
            u0 = ld_evict_first_u4(src, ef_pol);
            u1 = ld_evict_first_u4(src + 1, ef_pol);
        }
        const uint32_t m0 = nd::bf16x2_max(nd::bf16x2_absmax(u0.x, u0.y), nd::bf16x2_absmax(u0.z, u0.w));
        const uint32_t m1 = nd::bf16x2_max(nd::bf16x2_absmax(u1.x, u1.y), nd::bf16x2_absmax(u1.z, u1.w));
        const uint32_t mm = nd::bf16x2_max(m0, m1);
        amax = fmaxf(bf16x2_lo_f32(mm), bf16x2_hi_f32(mm));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));

    uint8_t sf = 0u;
    float inv_s = 0.0f;
    if (active) {
        ink2_ue8m0_from_amax(amax, sf, inv_s);
        *reinterpret_cast<uint4*>(X_e4m3 + elem_off) = make_uint4(
            ink2_bf16x4_to_e4m3x4(u0.x, u0.y, inv_s),
            ink2_bf16x4_to_e4m3x4(u0.z, u0.w, inv_s),
            ink2_bf16x4_to_e4m3x4(u1.x, u1.y, inv_s),
            ink2_bf16x4_to_e4m3x4(u1.z, u1.w, inv_s));
    }

    __shared__ uint32_t s_sf[32];
    const uint32_t sf_u = static_cast<uint32_t>(sf);
    const uint32_t sf01 = sf_u | (__shfl_xor_sync(0xffffffffu, sf_u, 2) << 8);
    const uint32_t sf03 = sf01 | (__shfl_xor_sync(0xffffffffu, sf01, 4) << 16);
    if (lane8 == 0u) s_sf[tok_loc] = sf03;
    __syncthreads();
    if (tid < 32u && (t0 + tid) < M) {
        X_sf_T[static_cast<size_t>(k128) * M + (t0 + tid)] = s_sf[tid];
    }
    __syncthreads();
    nd::pdl_wait_flags(pdl_flags);
    nd::pdl_signal_flags(pdl_flags);
}

/* L2-hot on-the-fly INT8 blk-128 [N, K] -> MXFP8 E4M3 [N, K] + coalesced transposed W_sf_T[K/128, N].
 * Grid: (K/128, ceil(N/32)), Block: 128 (32 rows x 4 sub-blocks of 32 elems -> 1x LDG.256, 2x STG.128). */
__global__ void __launch_bounds__(128) k_ink2_dequant_int8_to_mxfp8(
    const int8_t* __restrict__ data,
    const float* __restrict__ scale,
    uint8_t* __restrict__ W_e4m3,
    uint32_t* __restrict__ W_sf_T,
    uint32_t N, uint32_t K,
    uint32_t* __restrict__ d_bm_done,
    uint32_t n_bm_tiles,
    uint32_t pdl_flags)
{
    namespace nd = sparkles::sm121::nvfp4_prefill::detail;
    const uint32_t k128    = blockIdx.x;
    const uint32_t row0    = blockIdx.y * 32u;
    const uint32_t tid     = threadIdx.x;
    const uint32_t row_loc = tid >> 2; /* 0..31 */
    const uint32_t sub32   = tid & 3u; /* 0..3 */
    const uint32_t row     = row0 + row_loc;
    const uint32_t n_k128  = K >> 7;
    const bool     active  = (row < N);

    /* Zero d_bm_done BEFORE any PDL signal so dependent GEMM can never race with the reset. */
    if (d_bm_done != nullptr && blockIdx.x == 0u && blockIdx.y == 0u) {
        for (uint32_t i = tid; i < n_bm_tiles; i += 128u) d_bm_done[i] = 0u;
        __syncthreads();
    }

    /* pdl_flags bit 1 (2): signal at entry for concurrent quant_x; bit 2 (4): signal at end for prequant GEMM. */
    if (pdl_flags & 2u) pdl_launch_dependents();

    uint8_t sf = 0u;
    if (active) {
        const size_t   elem_off = static_cast<size_t>(row) * K + static_cast<size_t>(k128) * 128u + static_cast<size_t>(sub32) * 32u;
        const float    sc128    = __ldg(scale + static_cast<size_t>(row) * n_k128 + k128);
        const uint64_t ef_pol   = l2_evict_first_policy();
        uint4 qa, qb;
        ld_evict_first_256b_u8(reinterpret_cast<const uint8_t*>(data + elem_off), ef_pol, qa, qb);

        uint32_t b[16];
        int8x4_to_bf16x2x2(qa.x, b[0],  b[1]);
        int8x4_to_bf16x2x2(qa.y, b[2],  b[3]);
        int8x4_to_bf16x2x2(qa.z, b[4],  b[5]);
        int8x4_to_bf16x2x2(qa.w, b[6],  b[7]);
        int8x4_to_bf16x2x2(qb.x, b[8],  b[9]);
        int8x4_to_bf16x2x2(qb.y, b[10], b[11]);
        int8x4_to_bf16x2x2(qb.z, b[12], b[13]);
        int8x4_to_bf16x2x2(qb.w, b[14], b[15]);

        uint32_t m0 = nd::bf16x2_max(nd::bf16x2_absmax(b[0],  b[1]),  nd::bf16x2_absmax(b[2],  b[3]));
        uint32_t m1 = nd::bf16x2_max(nd::bf16x2_absmax(b[4],  b[5]),  nd::bf16x2_absmax(b[6],  b[7]));
        uint32_t m2 = nd::bf16x2_max(nd::bf16x2_absmax(b[8],  b[9]),  nd::bf16x2_absmax(b[10], b[11]));
        uint32_t m3 = nd::bf16x2_max(nd::bf16x2_absmax(b[12], b[13]), nd::bf16x2_absmax(b[14], b[15]));
        const uint32_t mm = nd::bf16x2_max(nd::bf16x2_max(m0, m1), nd::bf16x2_max(m2, m3));
        const float amax  = fmaxf(bf16x2_lo_f32(mm), bf16x2_hi_f32(mm)) * fabsf(sc128);

        float inv_s = 0.0f;
        ink2_ue8m0_from_amax(amax, sf, inv_s);
        const float mul_f = sc128 * inv_s;

        uint4* dst_u4 = reinterpret_cast<uint4*>(W_e4m3 + elem_off);
        dst_u4[0] = make_uint4(
            ink2_bf16x4_to_e4m3x4(b[0], b[1], mul_f),
            ink2_bf16x4_to_e4m3x4(b[2], b[3], mul_f),
            ink2_bf16x4_to_e4m3x4(b[4], b[5], mul_f),
            ink2_bf16x4_to_e4m3x4(b[6], b[7], mul_f));
        dst_u4[1] = make_uint4(
            ink2_bf16x4_to_e4m3x4(b[8],  b[9],  mul_f),
            ink2_bf16x4_to_e4m3x4(b[10], b[11], mul_f),
            ink2_bf16x4_to_e4m3x4(b[12], b[13], mul_f),
            ink2_bf16x4_to_e4m3x4(b[14], b[15], mul_f));
    }

    __shared__ uint32_t s_sf[32];
    const uint32_t sf_u = static_cast<uint32_t>(sf);
    const uint32_t sf01 = sf_u | (__shfl_xor_sync(0xffffffffu, sf_u, 1) << 8);
    const uint32_t sf03 = sf01 | (__shfl_xor_sync(0xffffffffu, sf01, 2) << 16);
    if (sub32 == 0u) s_sf[row_loc] = sf03;
    __syncthreads();
    if (tid < 32u && (row0 + tid) < N) {
        W_sf_T[static_cast<size_t>(k128) * N + (row0 + tid)] = s_sf[tid];
    }
    __syncthreads();
    if (pdl_flags & 4u) pdl_launch_dependents();
}

/* L2-hot on-the-fly FP8 per-row [N, K] -> MXFP8 E4M3 [N, K] + coalesced transposed W_sf_T[K/128, N]. */
__global__ void __launch_bounds__(128) k_ink2_dequant_fp8_to_mxfp8(
    const uint8_t* __restrict__ data,
    const float* __restrict__ scale,
    uint8_t* __restrict__ W_e4m3,
    uint32_t* __restrict__ W_sf_T,
    uint32_t N, uint32_t K,
    uint32_t* __restrict__ d_bm_done,
    uint32_t n_bm_tiles,
    uint32_t pdl_flags)
{
    namespace nd = sparkles::sm121::nvfp4_prefill::detail;
    const uint32_t k128    = blockIdx.x;
    const uint32_t row0    = blockIdx.y * 32u;
    const uint32_t tid     = threadIdx.x;
    const uint32_t row_loc = tid >> 2;
    const uint32_t sub32   = tid & 3u;
    const uint32_t row     = row0 + row_loc;
    const bool     active  = (row < N);

    /* Zero d_bm_done BEFORE any PDL signal so dependent GEMM can never race with the reset. */
    if (d_bm_done != nullptr && blockIdx.x == 0u && blockIdx.y == 0u) {
        for (uint32_t i = tid; i < n_bm_tiles; i += 128u) d_bm_done[i] = 0u;
        __syncthreads();
    }

    if (pdl_flags & 2u) pdl_launch_dependents();

    uint8_t sf = 0u;
    if (active) {
        const size_t   elem_off = static_cast<size_t>(row) * K + static_cast<size_t>(k128) * 128u + static_cast<size_t>(sub32) * 32u;
        const float    sc_row   = __ldg(scale + row);
        const uint64_t ef_pol   = l2_evict_first_policy();
        uint4 qa, qb;
        ld_evict_first_256b_u8(data + elem_off, ef_pol, qa, qb);

        uint32_t b[16];
        e4m3x4_to_bf16x2x2_sm121(qa.x, b[0],  b[1]);
        e4m3x4_to_bf16x2x2_sm121(qa.y, b[2],  b[3]);
        e4m3x4_to_bf16x2x2_sm121(qa.z, b[4],  b[5]);
        e4m3x4_to_bf16x2x2_sm121(qa.w, b[6],  b[7]);
        e4m3x4_to_bf16x2x2_sm121(qb.x, b[8],  b[9]);
        e4m3x4_to_bf16x2x2_sm121(qb.y, b[10], b[11]);
        e4m3x4_to_bf16x2x2_sm121(qb.z, b[12], b[13]);
        e4m3x4_to_bf16x2x2_sm121(qb.w, b[14], b[15]);

        uint32_t m0 = nd::bf16x2_max(nd::bf16x2_absmax(b[0],  b[1]),  nd::bf16x2_absmax(b[2],  b[3]));
        uint32_t m1 = nd::bf16x2_max(nd::bf16x2_absmax(b[4],  b[5]),  nd::bf16x2_absmax(b[6],  b[7]));
        uint32_t m2 = nd::bf16x2_max(nd::bf16x2_absmax(b[8],  b[9]),  nd::bf16x2_absmax(b[10], b[11]));
        uint32_t m3 = nd::bf16x2_max(nd::bf16x2_absmax(b[12], b[13]), nd::bf16x2_absmax(b[14], b[15]));
        const uint32_t mm = nd::bf16x2_max(nd::bf16x2_max(m0, m1), nd::bf16x2_max(m2, m3));
        const float amax  = fmaxf(bf16x2_lo_f32(mm), bf16x2_hi_f32(mm)) * fabsf(sc_row);

        float inv_s = 0.0f;
        ink2_ue8m0_from_amax(amax, sf, inv_s);
        const float mul_f = sc_row * inv_s;

        uint4* dst_u4 = reinterpret_cast<uint4*>(W_e4m3 + elem_off);
        dst_u4[0] = make_uint4(
            ink2_bf16x4_to_e4m3x4(b[0], b[1], mul_f),
            ink2_bf16x4_to_e4m3x4(b[2], b[3], mul_f),
            ink2_bf16x4_to_e4m3x4(b[4], b[5], mul_f),
            ink2_bf16x4_to_e4m3x4(b[6], b[7], mul_f));
        dst_u4[1] = make_uint4(
            ink2_bf16x4_to_e4m3x4(b[8],  b[9],  mul_f),
            ink2_bf16x4_to_e4m3x4(b[10], b[11], mul_f),
            ink2_bf16x4_to_e4m3x4(b[12], b[13], mul_f),
            ink2_bf16x4_to_e4m3x4(b[14], b[15], mul_f));
    }

    __shared__ uint32_t s_sf[32];
    const uint32_t sf_u = static_cast<uint32_t>(sf);
    const uint32_t sf01 = sf_u | (__shfl_xor_sync(0xffffffffu, sf_u, 1) << 8);
    const uint32_t sf03 = sf01 | (__shfl_xor_sync(0xffffffffu, sf01, 2) << 16);
    if (sub32 == 0u) s_sf[row_loc] = sf03;
    __syncthreads();
    if (tid < 32u && (row0 + tid) < N) {
        W_sf_T[static_cast<size_t>(k128) * N + (row0 + tid)] = s_sf[tid];
    }
    __syncthreads();
    if (pdl_flags & 4u) pdl_launch_dependents();
}

template <uint16_t B0, uint16_t B1>
__device__ __forceinline__ void ink2_mxfp8_compute_k64_128t(
    float (&d0)[4][8], float (&d1)[4][8], float (&d2)[4][8], float (&d3)[4][8],
    const uint4 (&s_w)[128][4], const uint4 (&s_x)[128][4],
    uint32_t ldm_w_row0, uint32_t ldm_w_c4_off, uint32_t x0, uint32_t ldm_c4_half,
    uint32_t sfa0, uint32_t sfa1, uint32_t sfa2, uint32_t sfa3, uint32_t sfb_q0, uint32_t sfb_q1)
{
    namespace nd = sparkles::sm121::nvfp4_prefill::detail;
    uint32_t a0[4], a1[4], a2[4], a3[4];
    uint32_t b0_0, b1_0, b0_1, b1_1, nb0_0, nb1_0, nb0_1, nb1_1;
    const uint32_t sfa[4] = {sfa0, sfa1, sfa2, sfa3};

    /* ks = 0 (B0) */
    nd::ldmatrix_x4(a0[0], a1[0], a2[0], a3[0], &s_w[ldm_w_row0 +  0u][nd::swiz_w64_u4(ldm_w_row0 +  0u, ldm_w_c4_off)]);
    nd::ldmatrix_x4(a0[1], a1[1], a2[1], a3[1], &s_w[ldm_w_row0 + 16u][nd::swiz_w64_u4(ldm_w_row0 + 16u, ldm_w_c4_off)]);
    nd::ldmatrix_x4(b0_0, b1_0, b0_1, b1_1,     &s_x[x0 +  0u][nd::swiz_w64_u4(x0 +  0u, ldm_c4_half)]);
    nd::ldmatrix_x4(a0[2], a1[2], a2[2], a3[2], &s_w[ldm_w_row0 + 32u][nd::swiz_w64_u4(ldm_w_row0 + 32u, ldm_w_c4_off)]);
    nd::ldmatrix_x4(a0[3], a1[3], a2[3], a3[3], &s_w[ldm_w_row0 + 48u][nd::swiz_w64_u4(ldm_w_row0 + 48u, ldm_w_c4_off)]);
    nd::ldmatrix_x4(nb0_0, nb1_0, nb0_1, nb1_1, &s_x[x0 + 16u][nd::swiz_w64_u4(x0 + 16u, ldm_c4_half)]);
    #pragma unroll
    for (int im = 0; im < 4; ++im) {
        ink2_mma_m16n8k32_mxf8_ue8m0<B0, B0, 0u>(d0[im][0], d1[im][0], d2[im][0], d3[im][0], a0[im], a1[im], a2[im], a3[im], b0_0, b1_0, sfa[im], sfb_q0);
        ink2_mma_m16n8k32_mxf8_ue8m0<B0, B0, 1u>(d0[im][1], d1[im][1], d2[im][1], d3[im][1], a0[im], a1[im], a2[im], a3[im], b0_1, b1_1, sfa[im], sfb_q0);
    }
    nd::ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, &s_x[x0 + 32u][nd::swiz_w64_u4(x0 + 32u, ldm_c4_half)]);
    #pragma unroll
    for (int im = 0; im < 4; ++im) {
        ink2_mma_m16n8k32_mxf8_ue8m0<B0, B0, 2u>(d0[im][2], d1[im][2], d2[im][2], d3[im][2], a0[im], a1[im], a2[im], a3[im], nb0_0, nb1_0, sfa[im], sfb_q0);
        ink2_mma_m16n8k32_mxf8_ue8m0<B0, B0, 3u>(d0[im][3], d1[im][3], d2[im][3], d3[im][3], a0[im], a1[im], a2[im], a3[im], nb0_1, nb1_1, sfa[im], sfb_q0);
    }
    nd::ldmatrix_x4(nb0_0, nb1_0, nb0_1, nb1_1, &s_x[x0 + 48u][nd::swiz_w64_u4(x0 + 48u, ldm_c4_half)]);
    #pragma unroll
    for (int im = 0; im < 4; ++im) {
        ink2_mma_m16n8k32_mxf8_ue8m0<B0, B0, 0u>(d0[im][4], d1[im][4], d2[im][4], d3[im][4], a0[im], a1[im], a2[im], a3[im], b0_0, b1_0, sfa[im], sfb_q1);
        ink2_mma_m16n8k32_mxf8_ue8m0<B0, B0, 1u>(d0[im][5], d1[im][5], d2[im][5], d3[im][5], a0[im], a1[im], a2[im], a3[im], b0_1, b1_1, sfa[im], sfb_q1);
    }
    const uint32_t c4x = 2u + ldm_c4_half;
    const uint32_t c4w = 2u + ldm_w_c4_off;
    nd::ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, &s_x[x0][nd::swiz_w64_u4(x0, c4x)]);
    #pragma unroll
    for (int im = 0; im < 4; ++im) {
        ink2_mma_m16n8k32_mxf8_ue8m0<B0, B0, 2u>(d0[im][6], d1[im][6], d2[im][6], d3[im][6], a0[im], a1[im], a2[im], a3[im], nb0_0, nb1_0, sfa[im], sfb_q1);
        ink2_mma_m16n8k32_mxf8_ue8m0<B0, B0, 3u>(d0[im][7], d1[im][7], d2[im][7], d3[im][7], a0[im], a1[im], a2[im], a3[im], nb0_1, nb1_1, sfa[im], sfb_q1);
        const uint32_t rw = ldm_w_row0 + static_cast<uint32_t>(im) * 16u;
        nd::ldmatrix_x4(a0[im], a1[im], a2[im], a3[im], &s_w[rw][nd::swiz_w64_u4(rw, c4w)]);
    }

    /* ks = 1 (B1) */
    nd::ldmatrix_x4(nb0_0, nb1_0, nb0_1, nb1_1, &s_x[x0 + 16u][nd::swiz_w64_u4(x0 + 16u, c4x)]);
    #pragma unroll
    for (int im = 0; im < 4; ++im) {
        ink2_mma_m16n8k32_mxf8_ue8m0<B1, B1, 0u>(d0[im][0], d1[im][0], d2[im][0], d3[im][0], a0[im], a1[im], a2[im], a3[im], b0_0, b1_0, sfa[im], sfb_q0);
        ink2_mma_m16n8k32_mxf8_ue8m0<B1, B1, 1u>(d0[im][1], d1[im][1], d2[im][1], d3[im][1], a0[im], a1[im], a2[im], a3[im], b0_1, b1_1, sfa[im], sfb_q0);
    }
    nd::ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, &s_x[x0 + 32u][nd::swiz_w64_u4(x0 + 32u, c4x)]);
    #pragma unroll
    for (int im = 0; im < 4; ++im) {
        ink2_mma_m16n8k32_mxf8_ue8m0<B1, B1, 2u>(d0[im][2], d1[im][2], d2[im][2], d3[im][2], a0[im], a1[im], a2[im], a3[im], nb0_0, nb1_0, sfa[im], sfb_q0);
        ink2_mma_m16n8k32_mxf8_ue8m0<B1, B1, 3u>(d0[im][3], d1[im][3], d2[im][3], d3[im][3], a0[im], a1[im], a2[im], a3[im], nb0_1, nb1_1, sfa[im], sfb_q0);
    }
    nd::ldmatrix_x4(nb0_0, nb1_0, nb0_1, nb1_1, &s_x[x0 + 48u][nd::swiz_w64_u4(x0 + 48u, c4x)]);
    #pragma unroll
    for (int im = 0; im < 4; ++im) {
        ink2_mma_m16n8k32_mxf8_ue8m0<B1, B1, 0u>(d0[im][4], d1[im][4], d2[im][4], d3[im][4], a0[im], a1[im], a2[im], a3[im], b0_0, b1_0, sfa[im], sfb_q1);
        ink2_mma_m16n8k32_mxf8_ue8m0<B1, B1, 1u>(d0[im][5], d1[im][5], d2[im][5], d3[im][5], a0[im], a1[im], a2[im], a3[im], b0_1, b1_1, sfa[im], sfb_q1);
    }
    #pragma unroll
    for (int im = 0; im < 4; ++im) {
        ink2_mma_m16n8k32_mxf8_ue8m0<B1, B1, 2u>(d0[im][6], d1[im][6], d2[im][6], d3[im][6], a0[im], a1[im], a2[im], a3[im], nb0_0, nb1_0, sfa[im], sfb_q1);
        ink2_mma_m16n8k32_mxf8_ue8m0<B1, B1, 3u>(d0[im][7], d1[im][7], d2[im][7], d3[im][7], a0[im], a1[im], a2[im], a3[im], nb0_1, nb1_1, sfa[im], sfb_q1);
    }
}

/* 128-thread (2x2 warps, 64x64 warp tile -> 4.0 OMMA/LDSM) 3-stage Early-TMA 2-CTA/SM MXFP8 Dense GEMM.
 * Computes Y[M_tok, N_out] = X[M_tok, K] @ W[N_out, K]^T with L2-resident W/X and zero-writeback L2 discard. */
template <bool ST_CS>
__global__ void __launch_bounds__(128, 2) k_ink2_mxfp8_dense_tma_128t_128x128x64(
    const __grid_constant__ CUtensorMap tmapW,
    const __grid_constant__ CUtensorMap tmapX,
    const uint32_t* __restrict__ W_sf_T,
    const uint32_t* __restrict__ X_sf_T,
    __nv_bfloat16* __restrict__ Y,
    uint32_t N_out, uint32_t M_tok, uint32_t K,
    uint32_t pdl_flags,
    uint32_t early_tma_x,
    uint32_t pin_x_l2,
    const uint8_t* __restrict__ X_disc,
    uint32_t* __restrict__ d_bn_done,
    const uint8_t* __restrict__ W_disc,
    uint32_t* __restrict__ d_bm_done)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    namespace nd = sparkles::sm121::nvfp4_prefill::detail;

    /* M-stationary CTA swizzle keeping active W_e4m3 (<=3.1 MiB) + X_e4m3 (<=12.6 MiB) 100% L2-resident. */
    const uint32_t m_tiles       = gridDim.x;
    const uint32_t n_tiles       = gridDim.y;
    const uint32_t flat          = blockIdx.y * m_tiles + blockIdx.x;
    const uint32_t grp_m         = (m_tiles >= 16u) ? 8u : 4u;
    const uint32_t tiles_per_grp = n_tiles * grp_m;
    const uint32_t grp_id        = flat / tiles_per_grp;
    const uint32_t rem           = flat - grp_id * tiles_per_grp;
    const uint32_t m_base        = grp_id * grp_m;
    const uint32_t grp_h         = (m_tiles - m_base < grp_m) ? (m_tiles - m_base) : grp_m;
    const uint32_t bn_idx        = rem / grp_h;
    const uint32_t bm_idx        = m_base + (rem - bn_idx * grp_h);

    const uint32_t bm0  = bm_idx * 128u;
    const uint32_t bn0  = bn_idx * 128u;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t wm   = warp >> 1;
    const uint32_t wn   = warp & 1u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    extern __shared__ __align__(1024) uint8_t dsm[];
    struct Sm {
        union {
            struct {
                alignas(128) uint4 s_x[3][128][4];
                alignas(128) uint4 s_w[3][128][4];
            } p;
            alignas(128) __nv_bfloat16 s_out[128][136];
        } u;
        uint64_t mb[3];
        uint64_t mb_early;
        uint32_t s_is_last_x;
        uint32_t s_is_last_w;
    };
    static_assert(sizeof(Sm) <= INK2_MXFP8_DENSE_TMA_SMEM, "MXFP8 dense TMA SMEM exceeds budget");
    Sm& sm = *reinterpret_cast<Sm*>(dsm);

    const uint32_t n_k64 = K >> 6;
    const uint64_t h_el  = (tid == 0u && pin_x_l2 != 0u) ? nd::l2_evict_last_policy() : 0ull;

    if (tid == 0u) {
        nd::mbar_init(&sm.mb[0], 1u);
        nd::mbar_init(&sm.mb[1], 1u);
        nd::mbar_init(&sm.mb[2], 1u);
        nd::mbar_init(&sm.mb_early, 1u);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();

    /* Only prefetch pre-quantized X (already globally visible prior to PDL chain) onto its own
     * dedicated mb_early barrier — zero split expect_tx across ACQBULK and zero pre-ACQBULK read
     * of dynamically dequantized d_w_e4m3. */
    if (n_k64 > 0u && early_tma_x != 0u && tid == 0u) {
        nd::mbar_expect_tx(&sm.mb_early, 8192u);
        if (pin_x_l2 != 0u) {
            nd::tma_load_2d_hint(&sm.u.p.s_x[0][0][0], &tmapX, &sm.mb_early, 0, static_cast<int32_t>(bn0), h_el);
        } else {
            nd::tma_load_2d(&sm.u.p.s_x[0][0][0], &tmapX, &sm.mb_early, 0, static_cast<int32_t>(bn0));
        }
    }

    nd::pdl_wait_flags(pdl_flags);

    auto issue_tma = [&](uint32_t st, uint32_t k64) {
        if (tid == 0u) {
            nd::mbar_expect_tx(&sm.mb[st], 16384u);
            if (pin_x_l2 != 0u) {
                nd::tma_load_2d_hint(&sm.u.p.s_x[st][0][0], &tmapX, &sm.mb[st], static_cast<int32_t>(k64 << 6), static_cast<int32_t>(bn0), h_el);
            } else {
                nd::tma_load_2d(&sm.u.p.s_x[st][0][0], &tmapX, &sm.mb[st], static_cast<int32_t>(k64 << 6), static_cast<int32_t>(bn0));
            }
            nd::tma_load_2d(&sm.u.p.s_w[st][0][0], &tmapW, &sm.mb[st], static_cast<int32_t>(k64 << 6), static_cast<int32_t>(bm0));
        }
    };
    if (n_k64 > 0u && tid == 0u) {
        if (early_tma_x != 0u) {
            nd::mbar_expect_tx(&sm.mb[0], 8192u);
            nd::tma_load_2d(&sm.u.p.s_w[0][0][0], &tmapW, &sm.mb[0], 0, static_cast<int32_t>(bm0));
        } else {
            nd::mbar_expect_tx(&sm.mb[0], 16384u);
            if (pin_x_l2 != 0u) {
                nd::tma_load_2d_hint(&sm.u.p.s_x[0][0][0], &tmapX, &sm.mb[0], 0, static_cast<int32_t>(bn0), h_el);
            } else {
                nd::tma_load_2d(&sm.u.p.s_x[0][0][0], &tmapX, &sm.mb[0], 0, static_cast<int32_t>(bn0));
            }
            nd::tma_load_2d(&sm.u.p.s_w[0][0][0], &tmapW, &sm.mb[0], 0, static_cast<int32_t>(bm0));
        }
    }
    if (n_k64 > 1u) issue_tma(1u, 1u);

    float d0[4][8], d1[4][8], d2[4][8], d3[4][8];
    #pragma unroll
    for (int im = 0; im < 4; ++im) {
        #pragma unroll
        for (int in = 0; in < 8; ++in) {
            d0[im][in] = 0.0f; d1[im][in] = 0.0f; d2[im][in] = 0.0f; d3[im][in] = 0.0f;
        }
    }

    const bool     wn_active     = (bn0 + wn * 64u < M_tok);
    const uint32_t ldm_tok_local = (lane & 7u) + ((lane >> 4) * 8u);
    const uint32_t ldm_c4_half   = (lane >> 3) & 1u;
    const uint32_t ldm_w_row0    = wm * 64u + (lane & 15u);
    const uint32_t ldm_w_c4_off  = (lane >> 4) & 1u;
    const uint32_t r0            = bm0 + wm * 64u + g + ((t & 1u) ? 8u : 0u);
    const uint32_t t0            = bn0 + wn * 64u + t * 8u + g;
    const uint32_t t1            = t0 + 32u;
    const bool     vt            = (t < 2u);
    const uint32_t x0            = wn * 64u + ldm_tok_local;

    uint32_t sfa0 = (n_k64 > 0u && vt && r0 < N_out)       ? nd::pdl_ld_u32(&W_sf_T[r0])       : 0u;
    uint32_t sfa1 = (n_k64 > 0u && vt && r0 + 16u < N_out) ? nd::pdl_ld_u32(&W_sf_T[r0 + 16u]) : 0u;
    uint32_t sfa2 = (n_k64 > 0u && vt && r0 + 32u < N_out) ? nd::pdl_ld_u32(&W_sf_T[r0 + 32u]) : 0u;
    uint32_t sfa3 = (n_k64 > 0u && vt && r0 + 48u < N_out) ? nd::pdl_ld_u32(&W_sf_T[r0 + 48u]) : 0u;
    uint32_t sfb0 = (n_k64 > 0u && t0 < M_tok)             ? nd::pdl_ld_u32(&X_sf_T[t0])       : 0u;
    uint32_t sfb1 = (n_k64 > 0u && t1 < M_tok)             ? nd::pdl_ld_u32(&X_sf_T[t1])       : 0u;

    uint32_t st      = 0u;
    uint32_t ph_mask = 0u;
    for (uint32_t k64 = 0u; k64 < n_k64; k64 += 2u) {
        const uint32_t st1 = (st + 1u == 3u) ? 0u : (st + 1u);
        const uint32_t st2 = (st1 + 1u == 3u) ? 0u : (st1 + 1u);
        if (k64 + 2u < n_k64) issue_tma(st2, k64 + 2u);
        if (k64 == 0u && early_tma_x != 0u) nd::mbar_wait(&sm.mb_early, 0u);
        nd::mbar_wait(&sm.mb[st], (ph_mask >> st) & 1u);
        ph_mask ^= (1u << st);

        if (wn_active) {
            ink2_mxfp8_compute_k64_128t<0u, 1u>(
                d0, d1, d2, d3, sm.u.p.s_w[st], sm.u.p.s_x[st],
                ldm_w_row0, ldm_w_c4_off, x0, ldm_c4_half,
                sfa0, sfa1, sfa2, sfa3, sfb0, sfb1);
        }
        __syncthreads();

        if (k64 + 1u < n_k64) {
            if (k64 + 3u < n_k64) issue_tma(st, k64 + 3u);
            nd::mbar_wait(&sm.mb[st1], (ph_mask >> st1) & 1u);
            ph_mask ^= (1u << st1);

            const size_t   nk128 = static_cast<size_t>((k64 + 2u) >> 1);
            const bool     has_n = (k64 + 2u < n_k64);
            const uint32_t n0    = (has_n && vt && r0 < N_out)       ? nd::pdl_ld_u32(&W_sf_T[nk128 * N_out + r0])       : 0u;
            const uint32_t n1    = (has_n && vt && r0 + 16u < N_out) ? nd::pdl_ld_u32(&W_sf_T[nk128 * N_out + r0 + 16u]) : 0u;
            const uint32_t n2    = (has_n && vt && r0 + 32u < N_out) ? nd::pdl_ld_u32(&W_sf_T[nk128 * N_out + r0 + 32u]) : 0u;
            const uint32_t n3    = (has_n && vt && r0 + 48u < N_out) ? nd::pdl_ld_u32(&W_sf_T[nk128 * N_out + r0 + 48u]) : 0u;
            const uint32_t nb0   = (has_n && t0 < M_tok)             ? nd::pdl_ld_u32(&X_sf_T[nk128 * M_tok + t0])       : 0u;
            const uint32_t nb1   = (has_n && t1 < M_tok)             ? nd::pdl_ld_u32(&X_sf_T[nk128 * M_tok + t1])       : 0u;
            if (wn_active) {
                ink2_mxfp8_compute_k64_128t<2u, 3u>(
                    d0, d1, d2, d3, sm.u.p.s_w[st1], sm.u.p.s_x[st1],
                    ldm_w_row0, ldm_w_c4_off, x0, ldm_c4_half,
                    sfa0, sfa1, sfa2, sfa3, sfb0, sfb1);
            }
            __syncthreads();
            sfa0 = n0; sfa1 = n1; sfa2 = n2; sfa3 = n3; sfb0 = nb0; sfb1 = nb1;
        }
        st = st2;
    }

    if (tid == 0u) {
        sm.s_is_last_x = (d_bn_done != nullptr &&
                          nd::atom_global_acq_rel_add_u32(&d_bn_done[bn_idx], 1u) == (gridDim.x - 1u)) ? 1u : 0u;
        sm.s_is_last_w = (d_bm_done != nullptr &&
                          nd::atom_global_acq_rel_add_u32(&d_bm_done[bm_idx], 1u) == (gridDim.y - 1u)) ? 1u : 0u;
    }

    if (wn_active) {
        #pragma unroll
        for (uint32_t im = 0u; im < 4u; ++im) {
            const uint32_t rr0 = wm * 64u + im * 16u + g;
            const uint32_t rr1 = rr0 + 8u;
            #pragma unroll
            for (uint32_t in = 0u; in < 8u; ++in) {
                const uint32_t ta = wn * 64u + in * 8u + t * 2u;
                const uint32_t tb = ta + 1u;
                sm.u.s_out[ta][rr0] = __float2bfloat16_rn(d0[im][in]);
                sm.u.s_out[ta][rr1] = __float2bfloat16_rn(d2[im][in]);
                sm.u.s_out[tb][rr0] = __float2bfloat16_rn(d1[im][in]);
                sm.u.s_out[tb][rr1] = __float2bfloat16_rn(d3[im][in]);
            }
        }
    }
    __syncthreads();

    #pragma unroll
    for (uint32_t it = 0u; it < 16u; ++it) {
        const uint32_t idx = tid + it * 128u;
        const uint32_t tok = idx >> 4;
        const uint32_t c8  = idx & 15u;
        const uint32_t gt  = bn0 + tok;
        const uint32_t gm  = bm0 + c8 * 8u;
        if (gt < M_tok && gm + 8u <= N_out) {
            const uint4 v = *reinterpret_cast<const uint4*>(&sm.u.s_out[tok][c8 * 8u]);
            if constexpr (ST_CS) {
                nd::st_cs_u4(Y + static_cast<size_t>(gt) * N_out + gm, v);
            } else {
                *reinterpret_cast<uint4*>(Y + static_cast<size_t>(gt) * N_out + gm) = v;
            }
        }
    }

    /* Zero-extra-barrier last-CTA L2 discard of dead dirty W_e4m3 & X_e4m3 slices (eliminates DRAM writeback!). */
    if (sm.s_is_last_w && W_disc != nullptr && (reinterpret_cast<uintptr_t>(W_disc) & 127u) == 0u && bm0 < N_out) {
        const uint32_t rows    = (N_out - bm0 < 128u) ? (N_out - bm0) : 128u;
        const uint32_t n_lines = static_cast<uint32_t>((static_cast<size_t>(rows) * K) >> 7);
        const uint8_t* wb      = W_disc + static_cast<size_t>(bm0) * K;
        #pragma unroll 4
        for (uint32_t li = tid; li < n_lines; li += 128u) {
            l2_discard_128b(wb + static_cast<size_t>(li) * 128u);
        }
    }
    if (sm.s_is_last_x && X_disc != nullptr && (reinterpret_cast<uintptr_t>(X_disc) & 127u) == 0u && bn0 < M_tok) {
        const uint32_t rows    = (M_tok - bn0 < 128u) ? (M_tok - bn0) : 128u;
        const uint32_t n_lines = static_cast<uint32_t>((static_cast<size_t>(rows) * K) >> 7);
        const uint8_t* xb      = X_disc + static_cast<size_t>(bn0) * K;
        #pragma unroll 4
        for (uint32_t li = tid; li < n_lines; li += 128u) {
            l2_discard_128b(xb + static_cast<size_t>(li) * 128u);
        }
    }
#else
    (void)tmapW; (void)tmapX; (void)W_sf_T; (void)X_sf_T; (void)Y;
    (void)N_out; (void)M_tok; (void)K; (void)pdl_flags; (void)early_tma_x; (void)pin_x_l2;
    (void)X_disc; (void)d_bn_done; (void)W_disc; (void)d_bm_done;
#endif
}

inline bool launch_mxfp8_dense_tma_gemm_impl(
    const uint8_t* d_w_e4m3,
    const uint32_t* d_w_sf_t,
    uint32_t* d_bm_done,
    const uint8_t* d_x_e4m3,
    const uint32_t* d_x_sf_t,
    uint32_t* d_bn_done,
    __nv_bfloat16* d_y,
    uint32_t N_out, uint32_t M_tok, uint32_t K,
    bool discard_x_l2,
    bool stream_y_cs,
    bool use_pdl,
    bool early_tma_x,
    cudaStream_t stream)
{
    namespace np = sparkles::sm121::nvfp4_prefill;
    namespace nd = sparkles::sm121::nvfp4_prefill::detail;
    auto& tma = nd::TmaRuntime::instance();
    CUtensorMap tmW, tmX;
    if (!tma.encode_2d_u8_64xB(tmW, d_w_e4m3, N_out, K, 128u, CU_TENSOR_MAP_L2_PROMOTION_L2_128B) ||
        !tma.encode_2d_u8_64xB(tmX, d_x_e4m3, M_tok, K, 128u, CU_TENSOR_MAP_L2_PROMOTION_L2_128B)) {
        return false;
    }

    const dim3     grid((N_out + 127u) >> 7, (M_tok + 127u) >> 7);
    const bool     eff_pdl   = use_pdl && np::pdl_env_enabled();
    const bool     eff_disc  = np::l2_discard_env_enabled();
    const bool     eff_h1    = np::h1_hints_env_enabled();
    const uint32_t gemm_pdl  = eff_pdl ? 1u : 0u;
    const uint32_t pin_x_l2  = (!discard_x_l2 && eff_h1) ? 1u : 0u;
    const bool     do_disc_x = eff_disc && discard_x_l2 && (M_tok >= 512u) && (d_bn_done != nullptr);
    const bool     do_disc_w = eff_disc && (d_bm_done != nullptr);
    const uint8_t* x_disc    = do_disc_x ? d_x_e4m3 : nullptr;
    uint32_t*      bn_done   = do_disc_x ? d_bn_done : nullptr;
    const uint8_t* w_disc    = do_disc_w ? d_w_e4m3 : nullptr;
    uint32_t*      bm_done   = do_disc_w ? d_bm_done : nullptr;

    if (stream_y_cs) {
        constexpr auto k = k_ink2_mxfp8_dense_tma_128t_128x128x64<true>;
        if (!nd::ensure_kernel_smem<k>(INK2_MXFP8_DENSE_TMA_SMEM)) return false;
        return pdl_launch(k, grid, 128u, INK2_MXFP8_DENSE_TMA_SMEM, stream, eff_pdl,
                          tmW, tmX, d_w_sf_t, d_x_sf_t, d_y, N_out, M_tok, K,
                          gemm_pdl, early_tma_x ? 1u : 0u, pin_x_l2,
                          x_disc, bn_done, w_disc, bm_done) == cudaSuccess;
    } else {
        constexpr auto k = k_ink2_mxfp8_dense_tma_128t_128x128x64<false>;
        if (!nd::ensure_kernel_smem<k>(INK2_MXFP8_DENSE_TMA_SMEM)) return false;
        return pdl_launch(k, grid, 128u, INK2_MXFP8_DENSE_TMA_SMEM, stream, eff_pdl,
                          tmW, tmX, d_w_sf_t, d_x_sf_t, d_y, N_out, M_tok, K,
                          gemm_pdl, early_tma_x ? 1u : 0u, pin_x_l2,
                          x_disc, bn_done, w_disc, bm_done) == cudaSuccess;
    }
}

} /* anonymous namespace */

bool ink2_dense_prefill_want_mxfp8() {
    static int cached = -1;
    if (cached < 0) {
        const char* v = std::getenv("SPARKLES_INK2_DENSE_PREFILL");
        if (v && (std::strcmp(v, "bf16") == 0 || std::strcmp(v, "0") == 0 ||
                  std::strcmp(v, "off") == 0 || std::strcmp(v, "false") == 0)) {
            cached = 0;
        } else {
            cached = 1;
        }
    }
    return cached == 1;
}

size_t ink2_mxfp8_dense_act_bytes(uint32_t M, uint32_t K) {
    const size_t x_q_bytes    = (static_cast<size_t>(M) * K + 255u) & ~static_cast<size_t>(255u);
    const size_t x_sf_t_bytes = (static_cast<size_t>(K >> 7) * M * sizeof(uint32_t) + 255u) & ~static_cast<size_t>(255u);
    return x_q_bytes + x_sf_t_bytes;
}

bool launch_mxfp8_quant_act(const __nv_bfloat16* d_x,
                            uint8_t* d_act_scratch,
                            uint32_t* d_bn_done,
                            uint32_t M, uint32_t K,
                            cudaStream_t stream) {
    if (!d_x || !d_act_scratch || M == 0u || (K & 127u) != 0u) return false;
    const size_t   x_q_bytes  = (static_cast<size_t>(M) * K + 255u) & ~static_cast<size_t>(255u);
    uint8_t*       d_x_e4m3   = d_act_scratch;
    uint32_t*      d_x_sf_t   = reinterpret_cast<uint32_t*>(d_act_scratch + x_q_bytes);
    const uint32_t n_bn_tiles = (M + 127u) >> 7;
    const dim3     qgrid(K >> 7, (M + 31u) >> 5);
    k_ink2_quant_bf16_to_mxfp8<<<qgrid, 256u, 0, stream>>>(
        d_x, d_x_e4m3, d_x_sf_t, M, K, d_bn_done, n_bn_tiles, 0u);
    return true;
}

bool launch_int8_dense_prefill_mxfp8_prequant(uint8_t* d_act_scratch,
                                              void* d_w_scratch,
                                              const DenseInt8Weight& w,
                                              __nv_bfloat16* d_y,
                                              uint32_t* d_bn_done,
                                              uint32_t M,
                                              bool discard_x_l2,
                                              bool stream_y_cs,
                                              cudaStream_t stream) {
    if (!d_act_scratch || !d_w_scratch || !w.data || !w.scale || !d_y || M == 0u ||
        (w.N & 127u) != 0u || (w.K & 127u) != 0u) {
        return false;
    }
    const size_t   x_q_bytes  = (static_cast<size_t>(M) * w.K + 255u) & ~static_cast<size_t>(255u);
    const uint8_t* d_x_e4m3   = d_act_scratch;
    const uint32_t* d_x_sf_t  = reinterpret_cast<const uint32_t*>(d_act_scratch + x_q_bytes);

    uint8_t*       wbase      = static_cast<uint8_t*>(d_w_scratch);
    const size_t   w_q_bytes  = (static_cast<size_t>(w.N) * w.K + 255u) & ~static_cast<size_t>(255u);
    const size_t   w_sf_bytes = (static_cast<size_t>(w.K >> 7) * w.N * sizeof(uint32_t) + 255u) & ~static_cast<size_t>(255u);
    uint8_t*       d_w_e4m3   = wbase;
    uint32_t*      d_w_sf_t   = reinterpret_cast<uint32_t*>(wbase + w_q_bytes);
    uint32_t*      d_bm_done  = reinterpret_cast<uint32_t*>(wbase + w_q_bytes + w_sf_bytes);
    const uint32_t n_bm_tiles = (w.N + 127u) >> 7;
    const dim3     wgrid(w.K >> 7, (w.N + 31u) >> 5);

    const bool eff_pdl = sparkles::sm121::nvfp4_prefill::pdl_env_enabled();
    k_ink2_dequant_int8_to_mxfp8<<<wgrid, 128u, 0, stream>>>(
        w.data, w.scale, d_w_e4m3, d_w_sf_t, w.N, w.K, d_bm_done, n_bm_tiles, eff_pdl ? 4u : 0u);
    return launch_mxfp8_dense_tma_gemm_impl(
        d_w_e4m3, d_w_sf_t, d_bm_done, d_x_e4m3, d_x_sf_t, d_bn_done, d_y,
        w.N, M, w.K, discard_x_l2, stream_y_cs, /*use_pdl=*/eff_pdl, /*early_tma_x=*/true, stream);
}

bool launch_int8_dense_prefill_mxfp8(const __nv_bfloat16* d_x,
                                     uint8_t* d_act_scratch,
                                     void* d_w_scratch,
                                     const DenseInt8Weight& w,
                                     __nv_bfloat16* d_y,
                                     uint32_t* d_bn_done,
                                     uint32_t M,
                                     bool discard_x_l2,
                                     bool stream_y_cs,
                                     cudaStream_t stream) {
    if (!d_x || !d_act_scratch || !d_w_scratch || !w.data || !w.scale || !d_y || M == 0u ||
        (w.N & 127u) != 0u || (w.K & 127u) != 0u) {
        return false;
    }
    const size_t   x_q_bytes  = (static_cast<size_t>(M) * w.K + 255u) & ~static_cast<size_t>(255u);
    uint8_t*       d_x_e4m3   = d_act_scratch;
    uint32_t*      d_x_sf_t   = reinterpret_cast<uint32_t*>(d_act_scratch + x_q_bytes);
    const uint32_t n_bn_tiles = (M + 127u) >> 7;
    const dim3     qgrid(w.K >> 7, (M + 31u) >> 5);

    uint8_t*       wbase      = static_cast<uint8_t*>(d_w_scratch);
    const size_t   w_q_bytes  = (static_cast<size_t>(w.N) * w.K + 255u) & ~static_cast<size_t>(255u);
    const size_t   w_sf_bytes = (static_cast<size_t>(w.K >> 7) * w.N * sizeof(uint32_t) + 255u) & ~static_cast<size_t>(255u);
    uint8_t*       d_w_e4m3   = wbase;
    uint32_t*      d_w_sf_t   = reinterpret_cast<uint32_t*>(wbase + w_q_bytes);
    uint32_t*      d_bm_done  = reinterpret_cast<uint32_t*>(wbase + w_q_bytes + w_sf_bytes);
    const uint32_t n_bm_tiles = (w.N + 127u) >> 7;
    const dim3     wgrid(w.K >> 7, (w.N + 31u) >> 5);

    const bool eff_pdl = sparkles::sm121::nvfp4_prefill::pdl_env_enabled();
    /* PDL chain: dequant_w signals at entry -> quant_x runs concurrently, waits+signals at end -> GEMM runs after ACQBULK. */
    k_ink2_dequant_int8_to_mxfp8<<<wgrid, 128u, 0, stream>>>(
        w.data, w.scale, d_w_e4m3, d_w_sf_t, w.N, w.K, d_bm_done, n_bm_tiles, eff_pdl ? 2u : 0u);
    if (pdl_launch(k_ink2_quant_bf16_to_mxfp8, qgrid, 256u, 0, stream, eff_pdl,
                   d_x, d_x_e4m3, d_x_sf_t, M, w.K, d_bn_done, n_bn_tiles, eff_pdl ? 3u : 0u) != cudaSuccess) {
        return false;
    }
    return launch_mxfp8_dense_tma_gemm_impl(
        d_w_e4m3, d_w_sf_t, d_bm_done, d_x_e4m3, d_x_sf_t, d_bn_done, d_y,
        w.N, M, w.K, discard_x_l2, stream_y_cs, /*use_pdl=*/eff_pdl, /*early_tma_x=*/false, stream);
}

bool launch_fp8_dense_prefill_mxfp8_prequant(uint8_t* d_act_scratch,
                                             void* d_w_scratch,
                                             const DenseFp8Weight& w,
                                             __nv_bfloat16* d_y,
                                             uint32_t* d_bn_done,
                                             uint32_t M,
                                             bool discard_x_l2,
                                             bool stream_y_cs,
                                             cudaStream_t stream) {
    if (!d_act_scratch || !d_w_scratch || !w.data || !w.scale || !d_y || M == 0u ||
        (w.N & 127u) != 0u || (w.K & 127u) != 0u) {
        return false;
    }
    const size_t    x_q_bytes  = (static_cast<size_t>(M) * w.K + 255u) & ~static_cast<size_t>(255u);
    const uint8_t*  d_x_e4m3   = d_act_scratch;
    const uint32_t* d_x_sf_t   = reinterpret_cast<const uint32_t*>(d_act_scratch + x_q_bytes);

    uint8_t*       wbase      = static_cast<uint8_t*>(d_w_scratch);
    const size_t   w_q_bytes  = (static_cast<size_t>(w.N) * w.K + 255u) & ~static_cast<size_t>(255u);
    const size_t   w_sf_bytes = (static_cast<size_t>(w.K >> 7) * w.N * sizeof(uint32_t) + 255u) & ~static_cast<size_t>(255u);
    uint8_t*       d_w_e4m3   = wbase;
    uint32_t*      d_w_sf_t   = reinterpret_cast<uint32_t*>(wbase + w_q_bytes);
    uint32_t*      d_bm_done  = reinterpret_cast<uint32_t*>(wbase + w_q_bytes + w_sf_bytes);
    const uint32_t n_bm_tiles = (w.N + 127u) >> 7;
    const dim3     wgrid(w.K >> 7, (w.N + 31u) >> 5);

    const bool eff_pdl = sparkles::sm121::nvfp4_prefill::pdl_env_enabled();
    k_ink2_dequant_fp8_to_mxfp8<<<wgrid, 128u, 0, stream>>>(
        w.data, w.scale, d_w_e4m3, d_w_sf_t, w.N, w.K, d_bm_done, n_bm_tiles, eff_pdl ? 4u : 0u);
    return launch_mxfp8_dense_tma_gemm_impl(
        d_w_e4m3, d_w_sf_t, d_bm_done, d_x_e4m3, d_x_sf_t, d_bn_done, d_y,
        w.N, M, w.K, discard_x_l2, stream_y_cs, /*use_pdl=*/eff_pdl, /*early_tma_x=*/true, stream);
}

bool launch_fp8_dense_prefill_mxfp8(const __nv_bfloat16* d_x,
                                    uint8_t* d_act_scratch,
                                    void* d_w_scratch,
                                    const DenseFp8Weight& w,
                                    __nv_bfloat16* d_y,
                                    uint32_t* d_bn_done,
                                    uint32_t M,
                                    bool discard_x_l2,
                                    bool stream_y_cs,
                                    cudaStream_t stream) {
    if (!d_x || !d_act_scratch || !d_w_scratch || !w.data || !w.scale || !d_y || M == 0u ||
        (w.N & 127u) != 0u || (w.K & 127u) != 0u) {
        return false;
    }
    const size_t   x_q_bytes  = (static_cast<size_t>(M) * w.K + 255u) & ~static_cast<size_t>(255u);
    uint8_t*       d_x_e4m3   = d_act_scratch;
    uint32_t*      d_x_sf_t   = reinterpret_cast<uint32_t*>(d_act_scratch + x_q_bytes);
    const uint32_t n_bn_tiles = (M + 127u) >> 7;
    const dim3     qgrid(w.K >> 7, (M + 31u) >> 5);

    uint8_t*       wbase      = static_cast<uint8_t*>(d_w_scratch);
    const size_t   w_q_bytes  = (static_cast<size_t>(w.N) * w.K + 255u) & ~static_cast<size_t>(255u);
    const size_t   w_sf_bytes = (static_cast<size_t>(w.K >> 7) * w.N * sizeof(uint32_t) + 255u) & ~static_cast<size_t>(255u);
    uint8_t*       d_w_e4m3   = wbase;
    uint32_t*      d_w_sf_t   = reinterpret_cast<uint32_t*>(wbase + w_q_bytes);
    uint32_t*      d_bm_done  = reinterpret_cast<uint32_t*>(wbase + w_q_bytes + w_sf_bytes);
    const uint32_t n_bm_tiles = (w.N + 127u) >> 7;
    const dim3     wgrid(w.K >> 7, (w.N + 31u) >> 5);

    const bool eff_pdl = sparkles::sm121::nvfp4_prefill::pdl_env_enabled();
    k_ink2_dequant_fp8_to_mxfp8<<<wgrid, 128u, 0, stream>>>(
        w.data, w.scale, d_w_e4m3, d_w_sf_t, w.N, w.K, d_bm_done, n_bm_tiles, eff_pdl ? 2u : 0u);
    if (pdl_launch(k_ink2_quant_bf16_to_mxfp8, qgrid, 256u, 0, stream, eff_pdl,
                   d_x, d_x_e4m3, d_x_sf_t, M, w.K, d_bn_done, n_bn_tiles, eff_pdl ? 3u : 0u) != cudaSuccess) {
        return false;
    }
    return launch_mxfp8_dense_tma_gemm_impl(
        d_w_e4m3, d_w_sf_t, d_bm_done, d_x_e4m3, d_x_sf_t, d_bn_done, d_y,
        w.N, M, w.K, discard_x_l2, stream_y_cs, /*use_pdl=*/eff_pdl, /*early_tma_x=*/false, stream);
}

/* ============================================================================
 * 7. Zero-DRAM Tiled Online-Argmax Unembed (INT8 blk-128, FP8 E4M3, BF16)
 *    - Streams unembed weights ONCE with L2::evict_first, ZERO d_logits DRAM traffic!
 *    - 48 persistent CTAs (1 per GB10 SM, 16 warps/SM = 512 th/CTA) write ONLY
 *      INK2_UNEMBED_ARGMAX_PARTS (48 <= 64) partial (val, idx) pairs per row,
 *      directly reusing eng->d_argmax_v / eng->d_argmax_i with zero new allocations.
 *    - CUDA-Graph safe, deterministic smaller-ID tie-breaking, STACK:0 LOCAL:0.
 * ============================================================================ */

namespace {

__device__ __forceinline__ bool argmax_better(float av, int32_t ai, float bv, int32_t bi) {
    return (av > bv) || (av == bv && ai < bi);
}

__device__ __forceinline__ void bf16_2row_dot_16_smem(
    const __nv_bfloat16* __restrict__ x16,
    const uint4& w0a, const uint4& w0b,
    const uint4& w1a, const uint4& w1b,
    float& a0, float& a1)
{
    {
        const uint4 xv = *(const uint4*)(x16 + 0u);
        const float4 x0 = bf16_u2_to_f4(xv.x, xv.y);
        const float4 x1 = bf16_u2_to_f4(xv.z, xv.w);
        a0 += bf16_oct_dot(w0a, x0, x1);
        a1 += bf16_oct_dot(w1a, x0, x1);
    }
    {
        const uint4 xv = *(const uint4*)(x16 + 8u);
        const float4 x0 = bf16_u2_to_f4(xv.x, xv.y);
        const float4 x1 = bf16_u2_to_f4(xv.z, xv.w);
        a0 += bf16_oct_dot(w0b, x0, x1);
        a1 += bf16_oct_dot(w1b, x0, x1);
    }
}

__device__ __forceinline__ void bf16_2row_accum_k2304_256b_smem(
    const __nv_bfloat16* __restrict__ sx,
    const __nv_bfloat16* __restrict__ wp0,
    const __nv_bfloat16* __restrict__ wp1,
    uint32_t lane,
    uint64_t pol,
    float& a0, float& a1)
{
    /* K=2304 BF16 = 4 x 512 (256-bit LDG.256 = 16 BF16/lane) + 1 x 256 (128-bit LDG.128 = 8 BF16/lane) */
    #pragma unroll 1
    for (uint32_t it = 0u; it < 4u; ++it) {
        const uint32_t k = it * 512u + lane * 16u;
        uint4 r0a, r0b, r1a, r1b;
        ld_evict_first_256b_u8(wp0 + k, pol, r0a, r0b);
        ld_evict_first_256b_u8(wp1 + k, pol, r1a, r1b);
        bf16_2row_dot_16_smem(sx + k, r0a, r0b, r1a, r1b, a0, a1);
    }

    const uint32_t k_tail = 2048u + lane * 8u;
    const uint4 t0 = ld_evict_first_u4(wp0 + k_tail, pol);
    const uint4 t1 = ld_evict_first_u4(wp1 + k_tail, pol);
    const uint4 xv = *(const uint4*)(sx + k_tail);
    const float4 x0 = bf16_u2_to_f4(xv.x, xv.y);
    const float4 x1 = bf16_u2_to_f4(xv.z, xv.w);
    a0 += bf16_oct_dot(t0, x0, x1);
    a1 += bf16_oct_dot(t1, x0, x1);
}

__device__ __forceinline__ void fp8_2row_dot_32_smem(
    const __nv_bfloat16* __restrict__ x32,
    const uint4& w0_lo, const uint4& w0_hi,
    const uint4& w1_lo, const uint4& w1_hi,
    float& a0, float& a1)
{
    {
        const uint4 xv = *(const uint4*)(x32 + 0u);
        const float4 x0 = bf16_u2_to_f4(xv.x, xv.y);
        const float4 x1 = bf16_u2_to_f4(xv.z, xv.w);
        a0 += fp8_oct_dot_x(w0_lo.x, w0_lo.y, x0, x1);
        a1 += fp8_oct_dot_x(w1_lo.x, w1_lo.y, x0, x1);
    }
    {
        const uint4 xv = *(const uint4*)(x32 + 8u);
        const float4 x0 = bf16_u2_to_f4(xv.x, xv.y);
        const float4 x1 = bf16_u2_to_f4(xv.z, xv.w);
        a0 += fp8_oct_dot_x(w0_lo.z, w0_lo.w, x0, x1);
        a1 += fp8_oct_dot_x(w1_lo.z, w1_lo.w, x0, x1);
    }
    {
        const uint4 xv = *(const uint4*)(x32 + 16u);
        const float4 x0 = bf16_u2_to_f4(xv.x, xv.y);
        const float4 x1 = bf16_u2_to_f4(xv.z, xv.w);
        a0 += fp8_oct_dot_x(w0_hi.x, w0_hi.y, x0, x1);
        a1 += fp8_oct_dot_x(w1_hi.x, w1_hi.y, x0, x1);
    }
    {
        const uint4 xv = *(const uint4*)(x32 + 24u);
        const float4 x0 = bf16_u2_to_f4(xv.x, xv.y);
        const float4 x1 = bf16_u2_to_f4(xv.z, xv.w);
        a0 += fp8_oct_dot_x(w0_hi.z, w0_hi.w, x0, x1);
        a1 += fp8_oct_dot_x(w1_hi.z, w1_hi.w, x0, x1);
    }
}

__device__ __forceinline__ void fp8_2row_accum_k2304_256b_smem(
    const __nv_bfloat16* __restrict__ sx,
    const uint8_t* __restrict__ wp0,
    const uint8_t* __restrict__ wp1,
    uint32_t lane,
    uint64_t pol,
    float& a0, float& a1)
{
    const uint32_t k0 = lane * 32u;
    const uint32_t k1 = 1024u + lane * 32u;
    const uint32_t k2 = 2048u + lane * 8u;
    uint4 r0a_lo, r0a_hi, r1a_lo, r1a_hi;
    uint4 r0b_lo, r0b_hi, r1b_lo, r1b_hi;
    ld_evict_first_256b_u8(wp0 + k0, pol, r0a_lo, r0a_hi);
    ld_evict_first_256b_u8(wp1 + k0, pol, r1a_lo, r1a_hi);
    ld_evict_first_256b_u8(wp0 + k1, pol, r0b_lo, r0b_hi);
    ld_evict_first_256b_u8(wp1 + k1, pol, r1b_lo, r1b_hi);
    fp8_2row_dot_32_smem(sx + k0, r0a_lo, r0a_hi, r1a_lo, r1a_hi, a0, a1);
    const uint2 r0c = ld_evict_first_u2(wp0 + k2, pol);
    const uint2 r1c = ld_evict_first_u2(wp1 + k2, pol);
    fp8_2row_dot_32_smem(sx + k1, r0b_lo, r0b_hi, r1b_lo, r1b_hi, a0, a1);
    const uint4 xv = *(const uint4*)(sx + k2);
    const float4 x0 = bf16_u2_to_f4(xv.x, xv.y);
    const float4 x1 = bf16_u2_to_f4(xv.z, xv.w);
    a0 += fp8_oct_dot_x(r0c.x, r0c.y, x0, x1);
    a1 += fp8_oct_dot_x(r1c.x, r1c.y, x0, x1);
}

__device__ __forceinline__ void int8_2row_dot_32_smem(
    const __nv_bfloat16* __restrict__ x32,
    const uint4& w0_lo, const uint4& w0_hi,
    const uint4& w1_lo, const uint4& w1_hi,
    float& p0, float& p1)
{
    p0 = 0.0f;
    p1 = 0.0f;
    {
        const uint4 xv = *(const uint4*)(x32 + 0u);
        const float4 x0 = bf16_u2_to_f4(xv.x, xv.y);
        const float4 x1 = bf16_u2_to_f4(xv.z, xv.w);
        p0 += int8_oct_dot_x(w0_lo.x, w0_lo.y, x0, x1);
        p1 += int8_oct_dot_x(w1_lo.x, w1_lo.y, x0, x1);
    }
    {
        const uint4 xv = *(const uint4*)(x32 + 8u);
        const float4 x0 = bf16_u2_to_f4(xv.x, xv.y);
        const float4 x1 = bf16_u2_to_f4(xv.z, xv.w);
        p0 += int8_oct_dot_x(w0_lo.z, w0_lo.w, x0, x1);
        p1 += int8_oct_dot_x(w1_lo.z, w1_lo.w, x0, x1);
    }
    {
        const uint4 xv = *(const uint4*)(x32 + 16u);
        const float4 x0 = bf16_u2_to_f4(xv.x, xv.y);
        const float4 x1 = bf16_u2_to_f4(xv.z, xv.w);
        p0 += int8_oct_dot_x(w0_hi.x, w0_hi.y, x0, x1);
        p1 += int8_oct_dot_x(w1_hi.x, w1_hi.y, x0, x1);
    }
    {
        const uint4 xv = *(const uint4*)(x32 + 24u);
        const float4 x0 = bf16_u2_to_f4(xv.x, xv.y);
        const float4 x1 = bf16_u2_to_f4(xv.z, xv.w);
        p0 += int8_oct_dot_x(w0_hi.z, w0_hi.w, x0, x1);
        p1 += int8_oct_dot_x(w1_hi.z, w1_hi.w, x0, x1);
    }
}

__device__ __forceinline__ void int8_2row_accum_k2304_256b_smem(
    const __nv_bfloat16* __restrict__ sx,
    const uint8_t* __restrict__ wp0, const float* __restrict__ sp0,
    const uint8_t* __restrict__ wp1, const float* __restrict__ sp1,
    uint32_t lane,
    uint64_t pol,
    float& a0, float& a1)
{
    const uint32_t k0   = lane * 32u;
    const uint32_t k1   = 1024u + lane * 32u;
    const uint32_t k2   = 2048u + lane * 8u;
    const uint32_t blk0 = lane >> 2;
    const uint32_t blk1 = 8u + (lane >> 2);
    const uint32_t blk2 = 16u + (lane >> 4);
    uint4 r0a_lo, r0a_hi, r1a_lo, r1a_hi;
    uint4 r0b_lo, r0b_hi, r1b_lo, r1b_hi;
    ld_evict_first_256b_u8(wp0 + k0, pol, r0a_lo, r0a_hi);
    ld_evict_first_256b_u8(wp1 + k0, pol, r1a_lo, r1a_hi);
    ld_evict_first_256b_u8(wp0 + k1, pol, r0b_lo, r0b_hi);
    ld_evict_first_256b_u8(wp1 + k1, pol, r1b_lo, r1b_hi);
    float p0, p1;
    int8_2row_dot_32_smem(sx + k0, r0a_lo, r0a_hi, r1a_lo, r1a_hi, p0, p1);
    a0 = fmaf(p0, __ldg(sp0 + blk0), a0);
    a1 = fmaf(p1, __ldg(sp1 + blk0), a1);
    const uint2 r0c = ld_evict_first_u2(wp0 + k2, pol);
    const uint2 r1c = ld_evict_first_u2(wp1 + k2, pol);
    int8_2row_dot_32_smem(sx + k1, r0b_lo, r0b_hi, r1b_lo, r1b_hi, p0, p1);
    a0 = fmaf(p0, __ldg(sp0 + blk1), a0);
    a1 = fmaf(p1, __ldg(sp1 + blk1), a1);
    const uint4 xv = *(const uint4*)(sx + k2);
    const float4 x0 = bf16_u2_to_f4(xv.x, xv.y);
    const float4 x1 = bf16_u2_to_f4(xv.z, xv.w);
    a0 = fmaf(int8_oct_dot_x(r0c.x, r0c.y, x0, x1), __ldg(sp0 + blk2), a0);
    a1 = fmaf(int8_oct_dot_x(r1c.x, r1c.y, x0, x1), __ldg(sp1 + blk2), a1);
}

/* Stage-2 reduction over INK2_UNEMBED_ARGMAX_PARTS (48) partials -> final d_tok_out[M] */
__global__ void __launch_bounds__(64) k_unembed_argmax_stage2(
    const float* __restrict__ part_val,
    const int32_t* __restrict__ part_idx,
    int32_t* __restrict__ tok_out,
    uint32_t M)
{
    const uint32_t m = blockIdx.x;
    if (m >= M) return;
    const uint32_t tid = threadIdx.x;

    float bv = -INFINITY;
    int32_t bi = 0x7fffffff;
    if (tid < INK2_UNEMBED_ARGMAX_PARTS) {
        const size_t off = (size_t)m * INK2_UNEMBED_ARGMAX_PARTS + tid;
        bv = part_val[off];
        bi = part_idx[off];
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
        if (argmax_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
    }

    __shared__ float s_v[2];
    __shared__ int32_t s_i[2];
    if ((tid & 31u) == 0u) {
        s_v[tid >> 5] = bv;
        s_i[tid >> 5] = bi;
    }
    __syncthreads();

    if (tid == 0u) {
        tok_out[m] = argmax_better(s_v[1], s_i[1], s_v[0], s_i[0]) ? s_i[1] : s_i[0];
    }
}

/* M == 1 Persistent LDG.256 Online-Argmax GEMV (MODE: 0=INT8, 1=FP8, 2=BF16, K=2304):
 * 48 CTAs x 512 th (16 warps/SM, ZERO __syncthreads() in V-loop!) */
template <int MODE, uint32_t NWARPS>
__global__ void __launch_bounds__(NWARPS * 32u, 1) k_unembed_argmax_m1_k2304(
    const __nv_bfloat16* __restrict__ x,
    const void* __restrict__ w_raw,
    const float* __restrict__ scale,
    float* __restrict__ part_val,
    int32_t* __restrict__ part_idx,
    uint32_t V)
{
    constexpr uint32_t K_FIXED = 2304u;
    constexpr uint32_t NBLKS   = K_FIXED / 128u; /* 18 */
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint64_t pol  = l2_evict_first_policy();

    /* Cache x[2304] (4.5 KiB) in SMEM once to eliminate L1/TEX contention with LDG.256 weight streams */
    __shared__ __nv_bfloat16 s_x[K_FIXED];
    {
        const uint4* x_u4 = reinterpret_cast<const uint4*>(x);
        uint4* sx_u4      = reinterpret_cast<uint4*>(s_x);
        constexpr uint32_t X_U4 = K_FIXED / 8u; /* 288 */
        for (uint32_t idx = threadIdx.x; idx < X_U4; idx += NWARPS * 32u) {
            sx_u4[idx] = x_u4[idx];
        }
    }
    __syncthreads();

    float best_v   = -INFINITY;
    int32_t best_i = 0x7fffffff;

    /* Contiguous per-CTA V-chunk (aligned to NWARPS*2) for optimal DRAM row-buffer & L2 prefetcher locality */
    constexpr uint32_t STEP = NWARPS * 2u;
    const uint32_t per_cta_raw = (V + gridDim.x - 1u) / gridDim.x;
    const uint32_t chunk_rows  = ((per_cta_raw + STEP - 1u) / STEP) * STEP;
    const uint32_t v_start     = blockIdx.x * chunk_rows;
    const uint32_t v_end       = (v_start + chunk_rows < V) ? (v_start + chunk_rows) : V;

    for (uint32_t r0 = v_start + warp * 2u; r0 < v_end; r0 += STEP) {
        const uint32_t r1 = r0 + 1u;
        const bool h1 = (r1 < v_end);
        float a0 = 0.0f, a1 = 0.0f;

        if constexpr (MODE == 0) {
            const uint8_t* wp0 = reinterpret_cast<const uint8_t*>(w_raw) + (size_t)r0 * K_FIXED;
            const uint8_t* wp1 = h1 ? (wp0 + K_FIXED) : wp0;
            const float*   sp0 = scale + (size_t)r0 * NBLKS;
            const float*   sp1 = h1 ? (sp0 + NBLKS) : sp0;
            int8_2row_accum_k2304_256b_smem(s_x, wp0, sp0, wp1, sp1, lane, pol, a0, a1);
        } else if constexpr (MODE == 1) {
            const uint8_t* wp0 = reinterpret_cast<const uint8_t*>(w_raw) + (size_t)r0 * K_FIXED;
            const uint8_t* wp1 = h1 ? (wp0 + K_FIXED) : wp0;
            fp8_2row_accum_k2304_256b_smem(s_x, wp0, wp1, lane, pol, a0, a1);
        } else {
            const __nv_bfloat16* wp0 = reinterpret_cast<const __nv_bfloat16*>(w_raw) + (size_t)r0 * K_FIXED;
            const __nv_bfloat16* wp1 = h1 ? (wp0 + K_FIXED) : wp0;
            bf16_2row_accum_k2304_256b_smem(s_x, wp0, wp1, lane, pol, a0, a1);
        }

        a0 = warp_sum(a0);
        a1 = warp_sum(a1);
        if (lane == 0u) {
            if constexpr (MODE == 1) {
                a0 *= __ldg(scale + r0);
                if (h1) a1 *= __ldg(scale + r1);
            }
            /* r0 < r1 and r0 strictly increases -> strict '>' preserves smaller-ID tie-break! */
            if (a0 > best_v) { best_v = a0; best_i = (int32_t)r0; }
            if (h1 && a1 > best_v) { best_v = a1; best_i = (int32_t)r1; }
        }
    }

    __shared__ float s_v[NWARPS];
    __shared__ int32_t s_i[NWARPS];
    if (lane == 0u) {
        s_v[warp] = best_v;
        s_i[warp] = best_i;
    }
    __syncthreads();

    if (warp == 0u) {
        float bv = (lane < NWARPS) ? s_v[lane] : -INFINITY;
        int32_t bi = (lane < NWARPS) ? s_i[lane] : 0x7fffffff;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (argmax_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0u) {
            part_val[blockIdx.x] = bv;
            part_idx[blockIdx.x] = bi;
        }
    }
}

/* M = 2..128+ Persistent 2D Warp-Tiled cp.async Online-Argmax (MODE: 0=INT8, 1=FP8, 2=BF16, K=2304):
 *   - BM=16 : BN=128, NW=8, MW=2 (512 th, N_TILES=1, NS=1, <= 29.2 KiB SMEM)
 *   - BM=32 : BN=128, NW=8, MW=2 (512 th, N_TILES=1, NS=2, <= 33.2 KiB SMEM)
 *   - BM=64 : BN=128, NW=8, MW=2 (512 th, N_TILES=1, NS=4, <= 41.2 KiB SMEM)
 *   - BM=128: BN=64,  NW=4, MW=4 (512 th, N_TILES=1, NS=4, <= 44.6 KiB SMEM)
 * 48 persistent CTAs/M-slice (1 CTA/SM, 16 warps/SM), LDG.256 + 2-stage cp.async.ca.16, STACK:0 LOCAL:0! */
template <int MODE, uint32_t BN, uint32_t BM, uint32_t NW, uint32_t MW>
__global__ void __launch_bounds__(512, 1) k_unembed_argmax_tc_2d(
    const __nv_bfloat16* __restrict__ x,
    const void* __restrict__ w_raw,
    const float* __restrict__ scale,
    float* __restrict__ part_val,
    int32_t* __restrict__ part_idx,
    uint32_t M, uint32_t V)
{
    constexpr uint32_t K_FIXED = 2304u;
    constexpr uint32_t NBLKS   = K_FIXED / 128u; /* 18 */
    constexpr uint32_t THREADS = NW * MW * 32u;  /* 512 */
    constexpr uint32_t BM_W    = BM / MW;        /* 32 */
    constexpr uint32_t NS      = BM_W / 8u;      /* 4 */
    static_assert(THREADS == 512u, "THREADS must be 512");
    static_assert(BN == NW * 16u, "BN must equal NW * 16");
    static_assert(BN == 64u || BN == 128u, "BN must be 64 or 128");

    const uint32_t m0 = blockIdx.y * BM;
    if (m0 >= M) return;
    const uint32_t nm = (M - m0 < BM) ? (M - m0) : BM;

    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t nw    = warp % NW;
    const uint32_t mw    = warp / NW;
    const uint32_t g     = lane >> 2;
    const uint32_t t     = lane & 3u;
    const uint32_t m_off = mw * BM_W;

    __shared__ uint4 s_x[2][BM][8];
    __shared__ uint4 s_w[BN][8];
    __shared__ float s_sc[(MODE == 0) ? BN : 1u][(MODE == 0) ? NBLKS : 1u];

    float best_v0[NS], best_v1[NS];
    int32_t best_i0[NS], best_i1[NS];
    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        best_v0[ns] = -INFINITY; best_i0[ns] = 0x7fffffff;
        best_v1[ns] = -INFINITY; best_i1[ns] = 0x7fffffff;
    }

    const bool evict = (gridDim.y == 1u);
    const uint64_t pol = l2_evict_first_policy();
    const uint32_t per_cta_raw = (V + gridDim.x - 1u) / gridDim.x;
    const uint32_t chunk_rows  = ((per_cta_raw + BN - 1u) / BN) * BN;
    const uint32_t v_start     = blockIdx.x * chunk_rows;
    const uint32_t v_end       = (v_start + chunk_rows < V) ? (v_start + chunk_rows) : V;
    const uint32_t r0_loc = nw * 16u + g;
    const uint32_t r1_loc = r0_loc + 8u;

    auto issue_x64 = [&](uint32_t stage, uint32_t k_sub) {
        constexpr uint32_t X_U4 = BM * 8u;
        #pragma unroll
        for (uint32_t idx = tid; idx < X_U4; idx += THREADS) {
            const uint32_t tok = idx >> 3;
            const uint32_t c8  = idx & 7u;
            const uint32_t cs  = dense_swiz_k64_u4(tok, c8);
            const int sz = (tok < nm) ? 16 : 0;
            const uint32_t t_safe = (tok < nm) ? tok : 0u;
            cp_async_ca_16(&s_x[stage][tok][cs], x + (size_t)(m0 + t_safe) * K_FIXED + k_sub + c8 * 8u, sz);
        }
        cp_async_commit();
    };

    uint4 rw_a = make_uint4(0u, 0u, 0u, 0u);
    uint4 rw_b = make_uint4(0u, 0u, 0u, 0u);
    constexpr uint32_t W_LOAD_TH = BN * 4u; /* 256 for BN=64, 512 for BN=128 */

    auto prefetch_w = [&](uint32_t bn0, uint32_t k0) {
        if (tid < W_LOAD_TH) {
            const uint32_t row = tid >> 2;
            const uint32_t c4  = tid & 3u;
            const uint32_t gr  = bn0 + row;
            if (gr < v_end) {
                if constexpr (MODE == 2) {
                    const __nv_bfloat16* ptr = reinterpret_cast<const __nv_bfloat16*>(w_raw)
                        + (size_t)gr * K_FIXED + k0 + c4 * 16u;
                    if (evict) ld_evict_first_256b_u8(ptr, pol, rw_a, rw_b);
                    else       ld_stream_256b_u8(ptr, rw_a, rw_b);
                } else {
                    const uint8_t* ptr = reinterpret_cast<const uint8_t*>(w_raw)
                        + (size_t)gr * K_FIXED + k0 + c4 * 32u;
                    if (evict) ld_evict_first_256b_u8(ptr, pol, rw_a, rw_b);
                    else       ld_stream_256b_u8(ptr, rw_a, rw_b);
                }
            } else {
                rw_a = make_uint4(0u, 0u, 0u, 0u);
                rw_b = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    auto store_w_smem = [&]() {
        if (tid < W_LOAD_TH) {
            const uint32_t row = tid >> 2;
            const uint32_t c4  = tid & 3u;
            s_w[row][dense_swiz_sw8(row, c4 * 2u + 0u)] = rw_a;
            s_w[row][dense_swiz_sw8(row, c4 * 2u + 1u)] = rw_b;
        }
    };

    auto compute_quant_sub64 = [&](uint32_t x_stage, uint32_t sub_idx,
                                   float (&a_d0)[NS], float (&a_d1)[NS],
                                   float (&a_d2)[NS], float (&a_d3)[NS]) {
        if (m_off >= nm) return;
        const uint32_t w_col = sub_idx * 4u + t;
        const uint4 w0 = s_w[r0_loc][dense_swiz_sw8(r0_loc, w_col)];
        const uint4 w1 = s_w[r1_loc][dense_swiz_sw8(r1_loc, w_col)];
        auto run_step = [&](uint32_t p, bool hi_half) {
            const uint32_t q0a = hi_half ? w0.z : w0.x;
            const uint32_t q0b = hi_half ? w0.w : w0.y;
            const uint32_t q1a = hi_half ? w1.z : w1.x;
            const uint32_t q1b = hi_half ? w1.w : w1.y;
            uint32_t a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1;
            if constexpr (MODE == 0) {
                int8x4_to_bf16x2x2(q0a, a0_0, a2_0);
                int8x4_to_bf16x2x2(q1a, a1_0, a3_0);
                int8x4_to_bf16x2x2(q0b, a0_1, a2_1);
                int8x4_to_bf16x2x2(q1b, a1_1, a3_1);
            } else {
                e4m3x4_to_bf16x2x2_sm121(q0a, a0_0, a2_0);
                e4m3x4_to_bf16x2x2_sm121(q1a, a1_0, a3_0);
                e4m3x4_to_bf16x2x2_sm121(q0b, a0_1, a2_1);
                e4m3x4_to_bf16x2x2_sm121(q1b, a1_1, a3_1);
            }
            const uint32_t cs = dense_swiz_k64_u4(g, t * 2u + p);
            #pragma unroll
            for (uint32_t ns = 0u; ns < NS; ++ns) {
                const uint4 xv = s_x[x_stage][m_off + ns * 8u + g][cs];
                mma_m16n8k16_bf16_f32(a_d0[ns], a_d1[ns], a_d2[ns], a_d3[ns],
                                      a0_0, a1_0, a2_0, a3_0, xv.x, xv.y);
                mma_m16n8k16_bf16_f32(a_d0[ns], a_d1[ns], a_d2[ns], a_d3[ns],
                                      a0_1, a1_1, a2_1, a3_1, xv.z, xv.w);
            }
        };
        run_step(0u, false);
        run_step(1u, true);
    };

    auto compute_bf16_k64 = [&](uint32_t x_stage,
                                float (&a_d0)[NS], float (&a_d1)[NS],
                                float (&a_d2)[NS], float (&a_d3)[NS]) {
        if (m_off >= nm) return;
        #pragma unroll
        for (uint32_t p = 0u; p < 2u; ++p) {
            const uint32_t w_col = t * 2u + p;
            const uint4 w0 = s_w[r0_loc][dense_swiz_sw8(r0_loc, w_col)];
            const uint4 w1 = s_w[r1_loc][dense_swiz_sw8(r1_loc, w_col)];
            const uint32_t cs = dense_swiz_k64_u4(g, w_col);
            #pragma unroll
            for (uint32_t ns = 0u; ns < NS; ++ns) {
                const uint4 xv = s_x[x_stage][m_off + ns * 8u + g][cs];
                mma_m16n8k16_bf16_f32(a_d0[ns], a_d1[ns], a_d2[ns], a_d3[ns],
                                      w0.x, w1.x, w0.y, w1.y, xv.x, xv.y);
                mma_m16n8k16_bf16_f32(a_d0[ns], a_d1[ns], a_d2[ns], a_d3[ns],
                                      w0.z, w1.z, w0.w, w1.w, xv.z, xv.w);
            }
        }
    };

    for (uint32_t bn0 = v_start; bn0 < v_end; bn0 += BN) {
        const uint32_t r0     = bn0 + r0_loc;
        const uint32_t r1     = bn0 + r1_loc;
        const bool valid_r0   = (r0 < v_end);
        const bool valid_r1   = (r1 < v_end);

        if constexpr (MODE == 0) {
            if (bn0 + BN <= v_end && (((uintptr_t)scale & 15u) == 0u)) {
                const uint4* src_v4 = reinterpret_cast<const uint4*>(scale + (size_t)bn0 * NBLKS);
                uint4* dst_v4 = reinterpret_cast<uint4*>(&s_sc[0][0]);
                constexpr uint32_t NV4 = (BN * NBLKS) / 4u;
                for (uint32_t idx = tid; idx < NV4; idx += THREADS) {
                    dst_v4[idx] = evict ? ld_evict_first_u4(src_v4 + idx, pol) : ld_cs_u4(src_v4 + idx);
                }
            } else {
                for (uint32_t idx = tid; idx < BN * NBLKS; idx += THREADS) {
                    const uint32_t lr = idx / NBLKS;
                    const uint32_t lb = idx % NBLKS;
                    const uint32_t gr = bn0 + lr;
                    s_sc[lr][lb] = (gr < v_end) ? __ldg(scale + (size_t)gr * NBLKS + lb) : 0.0f;
                }
            }
        }

        float d0[NS], d1[NS], d2[NS], d3[NS];
        #pragma unroll
        for (uint32_t ns = 0u; ns < NS; ++ns) {
            d0[ns] = 0.0f; d1[ns] = 0.0f; d2[ns] = 0.0f; d3[ns] = 0.0f;
        }

        prefetch_w(bn0, 0u);
        issue_x64(0u, 0u);
        store_w_smem();
        cp_async_wait_all();
        __syncthreads();

        if constexpr (MODE == 0 || MODE == 1) {
            for (uint32_t k0 = 0u; k0 < K_FIXED; k0 += 128u) {
                const bool has_next = (k0 + 128u < K_FIXED);
                issue_x64(1u, k0 + 64u);

                if constexpr (MODE == 0) {
                    const uint32_t blk = k0 >> 7;
                    const float sc0 = s_sc[r0_loc][blk];
                    const float sc1 = s_sc[r1_loc][blk];
                    float b0[NS], b1[NS], b2[NS], b3[NS];
                    #pragma unroll
                    for (uint32_t ns = 0u; ns < NS; ++ns) {
                        b0[ns] = 0.0f; b1[ns] = 0.0f; b2[ns] = 0.0f; b3[ns] = 0.0f;
                    }
                    compute_quant_sub64(0u, 0u, b0, b1, b2, b3);
                    cp_async_wait_all();
                    __syncthreads();

                    if (has_next) {
                        prefetch_w(bn0, k0 + 128u);
                        issue_x64(0u, k0 + 128u);
                    }
                    compute_quant_sub64(1u, 1u, b0, b1, b2, b3);
                    #pragma unroll
                    for (uint32_t ns = 0u; ns < NS; ++ns) {
                        d0[ns] = fmaf(b0[ns], sc0, d0[ns]);
                        d1[ns] = fmaf(b1[ns], sc0, d1[ns]);
                        d2[ns] = fmaf(b2[ns], sc1, d2[ns]);
                        d3[ns] = fmaf(b3[ns], sc1, d3[ns]);
                    }
                    __syncthreads();
                } else {
                    compute_quant_sub64(0u, 0u, d0, d1, d2, d3);
                    cp_async_wait_all();
                    __syncthreads();

                    if (has_next) {
                        prefetch_w(bn0, k0 + 128u);
                        issue_x64(0u, k0 + 128u);
                    }
                    compute_quant_sub64(1u, 1u, d0, d1, d2, d3);
                    __syncthreads();
                }

                if (has_next) {
                    store_w_smem();
                    cp_async_wait_all();
                    __syncthreads();
                }
            }
        } else {
            for (uint32_t it = 0u; it < (K_FIXED / 64u); ++it) {
                const uint32_t cur = it & 1u;
                const uint32_t nxt = cur ^ 1u;
                const bool has_next = (it + 1u < (K_FIXED / 64u));
                if (has_next) {
                    prefetch_w(bn0, (it + 1u) * 64u);
                    issue_x64(nxt, (it + 1u) * 64u);
                }
                compute_bf16_k64(cur, d0, d1, d2, d3);
                __syncthreads();
                if (has_next) {
                    store_w_smem();
                    cp_async_wait_all();
                    __syncthreads();
                }
            }
        }

        const float sc0 = (MODE == 1 && valid_r0) ? __ldg(scale + r0) : 1.0f;
        const float sc1 = (MODE == 1 && valid_r1) ? __ldg(scale + r1) : 1.0f;
        #pragma unroll
        for (uint32_t ns = 0u; ns < NS; ++ns) {
            if (valid_r0) {
                const float v0 = (MODE == 1) ? (d0[ns] * sc0) : d0[ns];
                const float v1 = (MODE == 1) ? (d1[ns] * sc0) : d1[ns];
                if (v0 > best_v0[ns]) { best_v0[ns] = v0; best_i0[ns] = (int32_t)r0; }
                if (v1 > best_v1[ns]) { best_v1[ns] = v1; best_i1[ns] = (int32_t)r0; }
            }
            if (valid_r1) {
                const float v2 = (MODE == 1) ? (d2[ns] * sc1) : d2[ns];
                const float v3 = (MODE == 1) ? (d3[ns] * sc1) : d3[ns];
                if (v2 > best_v0[ns]) { best_v0[ns] = v2; best_i0[ns] = (int32_t)r1; }
                if (v3 > best_v1[ns]) { best_v1[ns] = v3; best_i1[ns] = (int32_t)r1; }
            }
        }
        /* Final __syncthreads() in k-loop already completed; s_sc/s_w/s_x are safe for next bn0! */
    }

    /* Reduce across g = 0..7 within each warp */
    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        #pragma unroll
        for (int off = 16; off >= 4; off >>= 1) {
            const float ov0 = __shfl_xor_sync(0xffffffffu, best_v0[ns], off);
            const int32_t oi0 = __shfl_xor_sync(0xffffffffu, best_i0[ns], off);
            if (argmax_better(ov0, oi0, best_v0[ns], best_i0[ns])) { best_v0[ns] = ov0; best_i0[ns] = oi0; }
            const float ov1 = __shfl_xor_sync(0xffffffffu, best_v1[ns], off);
            const int32_t oi1 = __shfl_xor_sync(0xffffffffu, best_i1[ns], off);
            if (argmax_better(ov1, oi1, best_v1[ns], best_i1[ns])) { best_v1[ns] = ov1; best_i1[ns] = oi1; }
        }
    }

    /* Reuse s_x for CTA-wide reduction across NW warps (NW * BM * 8B = 4 KiB <= 16-32 KiB s_x!) */
    float*   s_red_v = reinterpret_cast<float*>(&s_x[0][0][0]);
    int32_t* s_red_i = reinterpret_cast<int32_t*>(s_red_v + NW * BM);
    if (g == 0u) {
        #pragma unroll
        for (uint32_t ns = 0u; ns < NS; ++ns) {
            const uint32_t ta = m_off + ns * 8u + t * 2u;
            const uint32_t tb = ta + 1u;
            s_red_v[nw * BM + ta] = best_v0[ns];
            s_red_i[nw * BM + ta] = best_i0[ns];
            s_red_v[nw * BM + tb] = best_v1[ns];
            s_red_i[nw * BM + tb] = best_i1[ns];
        }
    }
    __syncthreads();

    if (tid < nm) {
        float bv = s_red_v[tid];
        int32_t bi = s_red_i[tid];
        #pragma unroll
        for (uint32_t w = 1u; w < NW; ++w) {
            const float ov = s_red_v[w * BM + tid];
            const int32_t oi = s_red_i[w * BM + tid];
            if (argmax_better(ov, oi, bv, bi)) { bv = ov; bi = oi; }
        }
        const size_t part_off = (size_t)(m0 + tid) * INK2_UNEMBED_ARGMAX_PARTS + blockIdx.x;
        part_val[part_off] = bv;
        part_idx[part_off] = bi;
    }
}

/* Generic fallback for arbitrary K (K % 128 == 0 for INT8, K % 8 == 0 for FP8/BF16) */
template <int MODE>
__global__ void __launch_bounds__(256) k_unembed_argmax_generic(
    const __nv_bfloat16* __restrict__ x,
    const void* __restrict__ w_raw,
    const float* __restrict__ scale,
    float* __restrict__ part_val,
    int32_t* __restrict__ part_idx,
    uint32_t M, uint32_t V, uint32_t K)
{
    const uint32_t m = blockIdx.y;
    if (m >= M) return;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint64_t pol  = l2_evict_first_policy();
    const uint32_t nblks = K >> 7;
    const __nv_bfloat16* xp = x + (size_t)m * K;

    float best_v   = -INFINITY;
    int32_t best_i = 0x7fffffff;

    for (uint32_t r = blockIdx.x * 8u + warp; r < V; r += gridDim.x * 8u) {
        float acc = 0.0f;
        if constexpr (MODE == 0) {
            const uint8_t* wp = reinterpret_cast<const uint8_t*>(w_raw) + (size_t)r * K;
            const float*   sp = scale + (size_t)r * nblks;
            for (uint32_t k = lane * 8u; k < K; k += 256u) {
                const uint2 q = ld_evict_first_u2(wp + k, pol);
                const uint4 xv = __ldg((const uint4*)(xp + k));
                const float p = int8_oct_dot_x(q.x, q.y, bf16_u2_to_f4(xv.x, xv.y), bf16_u2_to_f4(xv.z, xv.w));
                acc = fmaf(p, __ldg(sp + (k >> 7)), acc);
            }
        } else if constexpr (MODE == 1) {
            const uint8_t* wp = reinterpret_cast<const uint8_t*>(w_raw) + (size_t)r * K;
            for (uint32_t k = lane * 8u; k < K; k += 256u) {
                const uint2 q = ld_evict_first_u2(wp + k, pol);
                const uint4 xv = __ldg((const uint4*)(xp + k));
                acc += fp8_oct_dot_x(q.x, q.y, bf16_u2_to_f4(xv.x, xv.y), bf16_u2_to_f4(xv.z, xv.w));
            }
        } else {
            const __nv_bfloat16* wp = reinterpret_cast<const __nv_bfloat16*>(w_raw) + (size_t)r * K;
            for (uint32_t k = lane * 8u; k < K; k += 256u) {
                const uint4 wv = ld_evict_first_u4(wp + k, pol);
                const uint4 xv = __ldg((const uint4*)(xp + k));
                acc += bf16_oct_dot(wv, bf16_u2_to_f4(xv.x, xv.y), bf16_u2_to_f4(xv.z, xv.w));
            }
        }
        acc = warp_sum(acc);
        if (lane == 0u) {
            if constexpr (MODE == 1) acc *= __ldg(scale + r);
            if (acc > best_v) { best_v = acc; best_i = (int32_t)r; }
        }
    }

    __shared__ float s_v[8];
    __shared__ int32_t s_i[8];
    if (lane == 0u) { s_v[warp] = best_v; s_i[warp] = best_i; }
    __syncthreads();

    if (threadIdx.x == 0u) {
        float bv = s_v[0];
        int32_t bi = s_i[0];
        #pragma unroll
        for (uint32_t w = 1u; w < 8u; ++w) {
            if (argmax_better(s_v[w], s_i[w], bv, bi)) { bv = s_v[w]; bi = s_i[w]; }
        }
        const size_t part_off = (size_t)m * INK2_UNEMBED_ARGMAX_PARTS + blockIdx.x;
        part_val[part_off] = bv;
        part_idx[part_off] = bi;
    }
}

template <int MODE>
static void dispatch_unembed_argmax(
    const __nv_bfloat16* d_x,
    const void*          d_w,
    const float*         d_scale,
    float*               d_part_val,
    int32_t*             d_part_idx,
    int32_t*             d_tok_out,
    uint32_t             M,
    uint32_t             V,
    uint32_t             K,
    cudaStream_t         stream)
{
    if (M == 0u || V == 0u || K == 0u) return;

    if (K == 2304u) {
        if (M == 1u) {
            k_unembed_argmax_m1_k2304<MODE, 16u><<<INK2_UNEMBED_ARGMAX_PARTS, 512, 0, stream>>>(
                d_x, d_w, d_scale, d_part_val, d_part_idx, V);
        } else if (M <= 16u) {
            k_unembed_argmax_tc_2d<MODE, 128u, 16u, 8u, 2u><<<dim3(INK2_UNEMBED_ARGMAX_PARTS, 1u), 512, 0, stream>>>(
                d_x, d_w, d_scale, d_part_val, d_part_idx, M, V);
        } else if (M <= 32u) {
            k_unembed_argmax_tc_2d<MODE, 128u, 32u, 8u, 2u><<<dim3(INK2_UNEMBED_ARGMAX_PARTS, 1u), 512, 0, stream>>>(
                d_x, d_w, d_scale, d_part_val, d_part_idx, M, V);
        } else if (M <= 64u) {
            k_unembed_argmax_tc_2d<MODE, 128u, 64u, 8u, 2u><<<dim3(INK2_UNEMBED_ARGMAX_PARTS, 1u), 512, 0, stream>>>(
                d_x, d_w, d_scale, d_part_val, d_part_idx, M, V);
        } else {
            dim3 g(INK2_UNEMBED_ARGMAX_PARTS, (M + 127u) / 128u);
            k_unembed_argmax_tc_2d<MODE, 64u, 128u, 4u, 4u><<<g, 512, 0, stream>>>(
                d_x, d_w, d_scale, d_part_val, d_part_idx, M, V);
        }
    } else {
        dim3 g(INK2_UNEMBED_ARGMAX_PARTS, M);
        k_unembed_argmax_generic<MODE><<<g, 256, 0, stream>>>(
            d_x, d_w, d_scale, d_part_val, d_part_idx, M, V, K);
    }

    k_unembed_argmax_stage2<<<M, 64, 0, stream>>>(d_part_val, d_part_idx, d_tok_out, M);
}

} /* anonymous namespace */

void launch_int8_unembed_argmax(
    const __nv_bfloat16* d_x,
    const int8_t*        d_w,
    const float*         d_scale,
    float*               d_part_val,
    int32_t*             d_part_idx,
    int32_t*             d_tok_out,
    uint32_t             M,
    uint32_t             V,
    uint32_t             K,
    cudaStream_t         stream)
{
    dispatch_unembed_argmax<0>(d_x, d_w, d_scale, d_part_val, d_part_idx, d_tok_out, M, V, K, stream);
}

void launch_fp8_unembed_argmax(
    const __nv_bfloat16* d_x,
    const uint8_t*       d_w,
    const float*         d_scale,
    float*               d_part_val,
    int32_t*             d_part_idx,
    int32_t*             d_tok_out,
    uint32_t             M,
    uint32_t             V,
    uint32_t             K,
    cudaStream_t         stream)
{
    dispatch_unembed_argmax<1>(d_x, d_w, d_scale, d_part_val, d_part_idx, d_tok_out, M, V, K, stream);
}

void launch_bf16_unembed_argmax(
    const __nv_bfloat16* d_x,
    const __nv_bfloat16* d_w,
    float*               d_part_val,
    int32_t*             d_part_idx,
    int32_t*             d_tok_out,
    uint32_t             M,
    uint32_t             V,
    uint32_t             K,
    cudaStream_t         stream)
{
    dispatch_unembed_argmax<2>(d_x, d_w, nullptr, d_part_val, d_part_idx, d_tok_out, M, V, K, stream);
}

} /* namespace ink2 */
} /* namespace sparkles */
