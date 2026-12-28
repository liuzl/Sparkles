/*
 * Sprint 32A-2: DENSEW4R1 (B16-RHT + H2-GPTQ NVFP4) Decode & 1-Term Prefill
 * CUDA Kernels for Qwen4-35B-A3B on NVIDIA DGX Spark GB10 (sm_121a, CUDA 13.5).
 *
 * Clean-room MIT implementation:
 *   - 0 libcuda.so dependency, 0 warnings, STACK:0 LOCAL:0, CALL.REL == 0.
 *   - 100% CUDA-Graph capture safe (zero host sync, self-clearing split-K flags).
 *   - Native SM121 LDG.256 L2::evict_first weight streaming, native BF16 hi+lo
 *     m16n8k16 Tensor Core batched decode, and fused in-register B16-RHT ->
 *     1-Term NVFP4 QuantizedAct1TermView prefill quantizers.
 */

#include "kernels_dense_rht_nvfp4.h"
#include "core/sm121_nvfp4_prefill.cuh"
#include "core/sm121_primitives.cuh"

namespace qwen4 {
namespace {

using namespace sparkles::sm121;
namespace nv4 = sparkles::sm121::nvfp4_prefill;

/* ============================================================================
 * 0. In-Register & Warp B16-RHT Helpers (Bit-Exact Match to moe_int3_rht_sign)
 * ============================================================================ */

__device__ __forceinline__ void rht_bfly(float& a, float& b) {
    const float s = a + b;
    const float d = a - b;
    a = s;
    b = d;
}

/* Exact 16-element B16-RHT completely in FP32 registers (zero SMEM, zero shuffles):
 *   y = 0.25f * H_16 * diag(moe_int3_rht_sign(k_base + i, seed)) * x. */
__device__ __forceinline__ void rht16_inreg_f32(
    float& v0,  float& v1,  float& v2,  float& v3,
    float& v4,  float& v5,  float& v6,  float& v7,
    float& v8,  float& v9,  float& v10, float& v11,
    float& v12, float& v13, float& v14, float& v15,
    uint32_t k_base,
    uint32_t seed)
{
    v0  *= moe_int3_rht_sign(k_base +  0u, seed);
    v1  *= moe_int3_rht_sign(k_base +  1u, seed);
    v2  *= moe_int3_rht_sign(k_base +  2u, seed);
    v3  *= moe_int3_rht_sign(k_base +  3u, seed);
    v4  *= moe_int3_rht_sign(k_base +  4u, seed);
    v5  *= moe_int3_rht_sign(k_base +  5u, seed);
    v6  *= moe_int3_rht_sign(k_base +  6u, seed);
    v7  *= moe_int3_rht_sign(k_base +  7u, seed);
    v8  *= moe_int3_rht_sign(k_base +  8u, seed);
    v9  *= moe_int3_rht_sign(k_base +  9u, seed);
    v10 *= moe_int3_rht_sign(k_base + 10u, seed);
    v11 *= moe_int3_rht_sign(k_base + 11u, seed);
    v12 *= moe_int3_rht_sign(k_base + 12u, seed);
    v13 *= moe_int3_rht_sign(k_base + 13u, seed);
    v14 *= moe_int3_rht_sign(k_base + 14u, seed);
    v15 *= moe_int3_rht_sign(k_base + 15u, seed);

    /* Stage 1 (stride 1) */
    rht_bfly(v0,  v1);  rht_bfly(v2,  v3);  rht_bfly(v4,  v5);  rht_bfly(v6,  v7);
    rht_bfly(v8,  v9);  rht_bfly(v10, v11); rht_bfly(v12, v13); rht_bfly(v14, v15);
    /* Stage 2 (stride 2) */
    rht_bfly(v0,  v2);  rht_bfly(v1,  v3);  rht_bfly(v4,  v6);  rht_bfly(v5,  v7);
    rht_bfly(v8,  v10); rht_bfly(v9,  v11); rht_bfly(v12, v14); rht_bfly(v13, v15);
    /* Stage 3 (stride 4) */
    rht_bfly(v0,  v4);  rht_bfly(v1,  v5);  rht_bfly(v2,  v6);  rht_bfly(v3,  v7);
    rht_bfly(v8,  v12); rht_bfly(v9,  v13); rht_bfly(v10, v14); rht_bfly(v11, v15);
    /* Stage 4 (stride 8) */
    rht_bfly(v0,  v8);  rht_bfly(v1,  v9);  rht_bfly(v2,  v10); rht_bfly(v3,  v11);
    rht_bfly(v4,  v12); rht_bfly(v5,  v13); rht_bfly(v6,  v14); rht_bfly(v7,  v15);

    v0  *= 0.25f; v1  *= 0.25f; v2  *= 0.25f; v3  *= 0.25f;
    v4  *= 0.25f; v5  *= 0.25f; v6  *= 0.25f; v7  *= 0.25f;
    v8  *= 0.25f; v9  *= 0.25f; v10 *= 0.25f; v11 *= 0.25f;
    v12 *= 0.25f; v13 *= 0.25f; v14 *= 0.25f; v15 *= 0.25f;
}

__device__ __forceinline__ float warp16_fwht_f32(float v, uint32_t lane16) {
    float o;
    o = __shfl_xor_sync(0xffffffffu, v, 1); v = (lane16 & 1u) ? (o - v) : (v + o);
    o = __shfl_xor_sync(0xffffffffu, v, 2); v = (lane16 & 2u) ? (o - v) : (v + o);
    o = __shfl_xor_sync(0xffffffffu, v, 4); v = (lane16 & 4u) ? (o - v) : (v + o);
    o = __shfl_xor_sync(0xffffffffu, v, 8); v = (lane16 & 8u) ? (o - v) : (v + o);
    return v * 0.25f;
}

__device__ __forceinline__ uint16_t ld_evict_first_u16(const void* ptr, uint64_t pol) {
    unsigned short v;
#if SPARKLES_HAS_L2_CACHE_HINT
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.u16 %0, [%1], %2;"
                 : "=h"(v) : "l"(ptr), "l"(pol));
#else
    (void)pol;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.u16 %0, [%1];"
                 : "=h"(v) : "l"(ptr));
#endif
    return static_cast<uint16_t>(v);
}

/* ============================================================================
 * 1. Standalone Fast B16-RHT Kernels (FP32, BF16, FP16 -> FP32)
 * ============================================================================ */

__global__ void __launch_bounds__(128) k_rht16_f32_to_f32_elem(
    float* __restrict__ out,
    const float* __restrict__ in,
    uint32_t total,
    uint32_t K,
    uint32_t seed)
{
    const uint32_t tid   = blockIdx.x * 128u + threadIdx.x;
    const bool     valid = (tid < total);
    const uint32_t col   = ((K & (K - 1u)) == 0u) ? (tid & (K - 1u)) : (tid % K);
    const float    v     = valid ? (in[tid] * moe_int3_rht_sign(col, seed)) : 0.0f;
    const float    y     = warp16_fwht_f32(v, threadIdx.x & 15u);
    if (valid) out[tid] = y;
}

__global__ void __launch_bounds__(256) k_rht16_f32_to_f32_vec4(
    float* __restrict__ out,
    const float* __restrict__ in,
    uint32_t total_v4,
    uint32_t K_v4,
    uint32_t seed)
{
    const uint32_t idx   = blockIdx.x * 256u + threadIdx.x;
    const bool     valid = (idx < total_v4);
    const uint32_t col4  = ((K_v4 & (K_v4 - 1u)) == 0u) ? (idx & (K_v4 - 1u)) : (idx % K_v4);
    const uint32_t k0    = col4 << 2;

    float4 v = valid ? reinterpret_cast<const float4*>(in)[idx] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    v.x *= moe_int3_rht_sign(k0 + 0u, seed);
    v.y *= moe_int3_rht_sign(k0 + 1u, seed);
    v.z *= moe_int3_rht_sign(k0 + 2u, seed);
    v.w *= moe_int3_rht_sign(k0 + 3u, seed);

    /* Stride 1 & 2 in registers */
    rht_bfly(v.x, v.y);
    rht_bfly(v.z, v.w);
    rht_bfly(v.x, v.z);
    rht_bfly(v.y, v.w);

    /* Stride 4 & 8 across 4-thread group */
    const uint32_t g4 = threadIdx.x & 3u;
    float ox, oy, oz, ow;
    ox = __shfl_xor_sync(0xffffffffu, v.x, 1); v.x = (g4 & 1u) ? (ox - v.x) : (v.x + ox);
    oy = __shfl_xor_sync(0xffffffffu, v.y, 1); v.y = (g4 & 1u) ? (oy - v.y) : (v.y + oy);
    oz = __shfl_xor_sync(0xffffffffu, v.z, 1); v.z = (g4 & 1u) ? (oz - v.z) : (v.z + oz);
    ow = __shfl_xor_sync(0xffffffffu, v.w, 1); v.w = (g4 & 1u) ? (ow - v.w) : (v.w + ow);

    ox = __shfl_xor_sync(0xffffffffu, v.x, 2); v.x = (g4 & 2u) ? (ox - v.x) : (v.x + ox);
    oy = __shfl_xor_sync(0xffffffffu, v.y, 2); v.y = (g4 & 2u) ? (oy - v.y) : (v.y + oy);
    oz = __shfl_xor_sync(0xffffffffu, v.z, 2); v.z = (g4 & 2u) ? (oz - v.z) : (v.z + oz);
    ow = __shfl_xor_sync(0xffffffffu, v.w, 2); v.w = (g4 & 2u) ? (ow - v.w) : (v.w + ow);

    if (valid) {
        reinterpret_cast<float4*>(out)[idx] = make_float4(v.x * 0.25f, v.y * 0.25f, v.z * 0.25f, v.w * 0.25f);
    }
}

__global__ void __launch_bounds__(128) k_rht16_bf16_to_bf16_elem(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ in,
    uint32_t total,
    uint32_t K,
    uint32_t seed)
{
    const uint32_t tid   = blockIdx.x * 128u + threadIdx.x;
    const bool     valid = (tid < total);
    const uint32_t col   = ((K & (K - 1u)) == 0u) ? (tid & (K - 1u)) : (tid % K);
    const float    v     = valid ? (__bfloat162float(in[tid]) * moe_int3_rht_sign(col, seed)) : 0.0f;
    const float    y     = warp16_fwht_f32(v, threadIdx.x & 15u);
    if (valid) out[tid] = __float2bfloat16_rn(y);
}

__global__ void __launch_bounds__(256) k_rht16_bf16_to_bf16_vec4(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ in,
    uint32_t total_v4,
    uint32_t K_v4,
    uint32_t seed)
{
    const uint32_t idx   = blockIdx.x * 256u + threadIdx.x;
    const bool     valid = (idx < total_v4);
    const uint32_t col4  = ((K_v4 & (K_v4 - 1u)) == 0u) ? (idx & (K_v4 - 1u)) : (idx % K_v4);
    const uint32_t k0    = col4 << 2;

    const uint2 raw = valid ? reinterpret_cast<const uint2*>(in)[idx] : make_uint2(0u, 0u);
    float4 v = make_float4(
        bf16x2_lo_f32(raw.x) * moe_int3_rht_sign(k0 + 0u, seed),
        bf16x2_hi_f32(raw.x) * moe_int3_rht_sign(k0 + 1u, seed),
        bf16x2_lo_f32(raw.y) * moe_int3_rht_sign(k0 + 2u, seed),
        bf16x2_hi_f32(raw.y) * moe_int3_rht_sign(k0 + 3u, seed));

    rht_bfly(v.x, v.y);
    rht_bfly(v.z, v.w);
    rht_bfly(v.x, v.z);
    rht_bfly(v.y, v.w);

    const uint32_t g4 = threadIdx.x & 3u;
    float ox, oy, oz, ow;
    ox = __shfl_xor_sync(0xffffffffu, v.x, 1); v.x = (g4 & 1u) ? (ox - v.x) : (v.x + ox);
    oy = __shfl_xor_sync(0xffffffffu, v.y, 1); v.y = (g4 & 1u) ? (oy - v.y) : (v.y + oy);
    oz = __shfl_xor_sync(0xffffffffu, v.z, 1); v.z = (g4 & 1u) ? (oz - v.z) : (v.z + oz);
    ow = __shfl_xor_sync(0xffffffffu, v.w, 1); v.w = (g4 & 1u) ? (ow - v.w) : (v.w + ow);

    ox = __shfl_xor_sync(0xffffffffu, v.x, 2); v.x = (g4 & 2u) ? (ox - v.x) : (v.x + ox);
    oy = __shfl_xor_sync(0xffffffffu, v.y, 2); v.y = (g4 & 2u) ? (oy - v.y) : (v.y + oy);
    oz = __shfl_xor_sync(0xffffffffu, v.z, 2); v.z = (g4 & 2u) ? (oz - v.z) : (v.z + oz);
    ow = __shfl_xor_sync(0xffffffffu, v.w, 2); v.w = (g4 & 2u) ? (ow - v.w) : (v.w + ow);

    if (valid) {
        reinterpret_cast<uint2*>(out)[idx] = pack_bf16x4(
            make_float4(v.x * 0.25f, v.y * 0.25f, v.z * 0.25f, v.w * 0.25f));
    }
}

__global__ void __launch_bounds__(128) k_rht16_f16_to_f32_elem(
    float* __restrict__ out,
    const __half* __restrict__ in,
    uint32_t total,
    uint32_t K,
    uint32_t seed)
{
    const uint32_t tid   = blockIdx.x * 128u + threadIdx.x;
    const bool     valid = (tid < total);
    const uint32_t col   = ((K & (K - 1u)) == 0u) ? (tid & (K - 1u)) : (tid % K);
    const float    v     = valid ? (__half2float(in[tid]) * moe_int3_rht_sign(col, seed)) : 0.0f;
    const float    y     = warp16_fwht_f32(v, threadIdx.x & 15u);
    if (valid) out[tid] = y;
}

/* ============================================================================
 * 2. T = 1 High-BW Row-Major-Scale NVFP4 Decode GEMV Kernels
 * ============================================================================ */

__device__ __forceinline__ void fp4_block16_dot_2row(
    uint32_t q0a, uint32_t q0b, float s0,
    uint32_t q1a, uint32_t q1b, float s1,
    bool has_r1,
    const float* __restrict__ xt,
    float& acc0, float& acc1)
{
    float p0 = 0.0f, p1 = 0.0f;
    { const float4 xv = *reinterpret_cast<const float4*>(xt +  0u); p0 += fp4_quad_dot_reg(q0a,       xv); if (has_r1) p1 += fp4_quad_dot_reg(q1a,       xv); }
    { const float4 xv = *reinterpret_cast<const float4*>(xt +  4u); p0 += fp4_quad_dot_reg(q0a >> 16, xv); if (has_r1) p1 += fp4_quad_dot_reg(q1a >> 16, xv); }
    { const float4 xv = *reinterpret_cast<const float4*>(xt +  8u); p0 += fp4_quad_dot_reg(q0b,       xv); if (has_r1) p1 += fp4_quad_dot_reg(q1b,       xv); }
    { const float4 xv = *reinterpret_cast<const float4*>(xt + 12u); p0 += fp4_quad_dot_reg(q0b >> 16, xv); if (has_r1) p1 += fp4_quad_dot_reg(q1b >> 16, xv); }
    acc0 = fmaf(p0, s0, acc0);
    if (has_r1) acc1 = fmaf(p1, s1, acc1);
}

/* 2-rows/warp 256-bit LDG.256 L2::evict_first T=1 GEMV for K >= 2048 (K % 2048 == 0):
 * Covers 8192x2048, 4096x2048, 2048x4096 with 1-2 bursts/warp and zero swizzle math! */
__global__ void __launch_bounds__(128) k_dense_nvfp4_t1_2row_v8(
    float* __restrict__ out,
    const uint8_t* __restrict__ w_data,
    const uint8_t* __restrict__ w_scale,
    float global_scale,
    const float* __restrict__ x,
    uint32_t N,
    uint32_t K)
{
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t r0   = (blockIdx.x * 4u + warp) * 2u;
    if (r0 >= N) return;
    const uint32_t r1     = r0 + 1u;
    const bool     has_r1 = (r1 < N);

    const uint64_t rb    = static_cast<uint64_t>(K >> 1);
    const uint64_t sb    = static_cast<uint64_t>(K >> 4);
    const uint8_t* rq0   = w_data  + static_cast<uint64_t>(r0) * rb;
    const uint8_t* rq1   = has_r1 ? (rq0 + rb) : rq0;
    const uint8_t* rs0   = w_scale + static_cast<uint64_t>(r0) * sb;
    const uint8_t* rs1   = has_r1 ? (rs0 + sb) : rs0;
    const uint64_t l2pol = l2_evict_first_policy();

    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint32_t k = lane * 64u; k < K; k += 2048u) {
        uint4 q0a, q0b, q1a, q1b;
        ld_evict_first_256b_u8(rq0 + (k >> 1), l2pol, q0a, q0b);
        const uint32_t s0u = ld_evict_first_u32(rs0 + (k >> 4), l2pol);
        uint32_t s1u = s0u;
        if (has_r1) {
            ld_evict_first_256b_u8(rq1 + (k >> 1), l2pol, q1a, q1b);
            s1u = ld_evict_first_u32(rs1 + (k >> 4), l2pol);
        } else {
            q1a = q0a;
            q1b = q0b;
        }
        const float4 s0 = e4m3x4_to_f32x4(s0u);
        const float4 s1 = has_r1 ? e4m3x4_to_f32x4(s1u) : s0;

        const float* xt = x + k;
        fp4_block16_dot_2row(q0a.x, q0a.y, s0.x, q1a.x, q1a.y, s1.x, has_r1, xt +  0u, acc0, acc1);
        fp4_block16_dot_2row(q0a.z, q0a.w, s0.y, q1a.z, q1a.w, s1.y, has_r1, xt + 16u, acc0, acc1);
        fp4_block16_dot_2row(q0b.x, q0b.y, s0.z, q1b.x, q1b.y, s1.z, has_r1, xt + 32u, acc0, acc1);
        fp4_block16_dot_2row(q0b.z, q0b.w, s0.w, q1b.z, q1b.w, s1.w, has_r1, xt + 48u, acc0, acc1);
    }

    const float v0 = warp_sum(acc0) * global_scale;
    const float v1 = has_r1 ? (warp_sum(acc1) * global_scale) : 0.0f;
    if (lane == 0u) {
        out[r0] = v0;
        if (has_r1) out[r1] = v1;
    }
}

/* 2-rows/warp 128-bit LDG.128 T=1 GEMV for K >= 1024 (K % 32 == 0). */
__global__ void __launch_bounds__(128) k_dense_nvfp4_t1_2row_v4(
    float* __restrict__ out,
    const uint8_t* __restrict__ w_data,
    const uint8_t* __restrict__ w_scale,
    float global_scale,
    const float* __restrict__ x,
    uint32_t N,
    uint32_t K)
{
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t r0   = (blockIdx.x * 4u + warp) * 2u;
    if (r0 >= N) return;
    const uint32_t r1     = r0 + 1u;
    const bool     has_r1 = (r1 < N);

    const uint64_t rb    = static_cast<uint64_t>(K >> 1);
    const uint64_t sb    = static_cast<uint64_t>(K >> 4);
    const uint8_t* rq0   = w_data  + static_cast<uint64_t>(r0) * rb;
    const uint8_t* rq1   = has_r1 ? (rq0 + rb) : rq0;
    const uint8_t* rs0   = w_scale + static_cast<uint64_t>(r0) * sb;
    const uint8_t* rs1   = has_r1 ? (rs0 + sb) : rs0;
    const uint64_t l2pol = l2_evict_first_policy();

    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint32_t k = lane * 32u; k < K; k += 1024u) {
        const uint4 q0   = ld_evict_first_u4(rq0 + (k >> 1), l2pol);
        const float2 s0  = fp8x2_to_f32x2(ld_evict_first_u16(rs0 + (k >> 4), l2pol));
        uint4 q1 = q0;
        float2 s1 = s0;
        if (has_r1) {
            q1 = ld_evict_first_u4(rq1 + (k >> 1), l2pol);
            s1 = fp8x2_to_f32x2(ld_evict_first_u16(rs1 + (k >> 4), l2pol));
        }
        const float* xt = x + k;
        fp4_block16_dot_2row(q0.x, q0.y, s0.x, q1.x, q1.y, s1.x, has_r1, xt +  0u, acc0, acc1);
        fp4_block16_dot_2row(q0.z, q0.w, s0.y, q1.z, q1.w, s1.y, has_r1, xt + 16u, acc0, acc1);
    }

    const float v0 = warp_sum(acc0) * global_scale;
    const float v1 = has_r1 ? (warp_sum(acc1) * global_scale) : 0.0f;
    if (lane == 0u) {
        out[r0] = v0;
        if (has_r1) out[r1] = v1;
    }
}

/* Skinny-N Long-K Cooperative T=1 GEMV (1 CTA per row, zero split-K scratch/atomics!):
 *   - WARPS=4, VEC256=true : 128 threads x 64 w = 8192/burst -> hc.down [256, 8192] (256 CTAs!)
 *   - WARPS=2, VEC256=false:  64 threads x 32 w = 2048/burst -> sh.gate/up [512, 2048] (512 CTAs!) */
template <int WARPS, bool VEC256>
__global__ void __launch_bounds__(WARPS * 32) k_dense_nvfp4_t1_coop(
    float* __restrict__ out,
    const uint8_t* __restrict__ w_data,
    const uint8_t* __restrict__ w_scale,
    float global_scale,
    const float* __restrict__ x,
    uint32_t N,
    uint32_t K)
{
    const uint32_t r = blockIdx.x;
    if (r >= N) return;
    constexpr uint32_t NT = WARPS * 32u;
    const uint32_t tid    = threadIdx.x;
    const uint32_t warp   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint64_t l2pol  = l2_evict_first_policy();

    const uint8_t* rq = w_data  + static_cast<uint64_t>(r) * static_cast<uint64_t>(K >> 1);
    const uint8_t* rs = w_scale + static_cast<uint64_t>(r) * static_cast<uint64_t>(K >> 4);

    float acc = 0.0f;
    if constexpr (VEC256) {
        for (uint32_t k = tid * 64u; k < K; k += NT * 64u) {
            uint4 qa, qb;
            ld_evict_first_256b_u8(rq + (k >> 1), l2pol, qa, qb);
            const float4 s = e4m3x4_to_f32x4(ld_evict_first_u32(rs + (k >> 4), l2pol));
            const float* xt = x + k;
            acc = fmaf(fp4_block16_dot(qa.x, qa.y, xt +  0u), s.x, acc);
            acc = fmaf(fp4_block16_dot(qa.z, qa.w, xt + 16u), s.y, acc);
            acc = fmaf(fp4_block16_dot(qb.x, qb.y, xt + 32u), s.z, acc);
            acc = fmaf(fp4_block16_dot(qb.z, qb.w, xt + 48u), s.w, acc);
        }
    } else {
        for (uint32_t k = tid * 32u; k < K; k += NT * 32u) {
            const uint4  q = ld_evict_first_u4(rq + (k >> 1), l2pol);
            const float2 s = fp8x2_to_f32x2(ld_evict_first_u16(rs + (k >> 4), l2pol));
            const float* xt = x + k;
            acc = fmaf(fp4_block16_dot(q.x, q.y, xt +  0u), s.x, acc);
            acc = fmaf(fp4_block16_dot(q.z, q.w, xt + 16u), s.y, acc);
        }
    }

    __shared__ float sm[WARPS];
    const float ws = warp_sum(acc);
    if (lane == 0u) sm[warp] = ws;
    __syncthreads();
    if (tid == 0u) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < WARPS; ++w) tot += sm[w];
        out[r] = tot * global_scale;
    }
}

/* Short-K L1/SMEM-cached T=1 256-bit LDG.256 GEMV for K == 256 (hc.up) & K == 512 (sh.down):
 *   - K_FIXED=256: 64 threads (16 quads of 4 lanes x 64 w = LDG.256), 2 rows/quad = 32 rows/CTA -> 256 CTAs!
 *   - K_FIXED=512: 128 threads (16 groups of 8 lanes x 64 w = LDG.256), 1 row/group = 16 rows/CTA -> 128 CTAs! */
template <uint32_t K_FIXED>
__global__ void __launch_bounds__((K_FIXED == 256u) ? 64 : 128) k_dense_nvfp4_t1_shortk(
    float* __restrict__ out,
    const uint8_t* __restrict__ w_data,
    const uint8_t* __restrict__ w_scale,
    float global_scale,
    const float* __restrict__ x,
    uint32_t N)
{
    static_assert(K_FIXED == 256u || K_FIXED == 512u, "K_FIXED must be 256 or 512");
    const uint32_t tid   = threadIdx.x;
    const uint64_t l2pol = l2_evict_first_policy();

    if constexpr (K_FIXED == 256u) {
        /* 1 KiB x[0..255] stays 100% hot in L1 -> zero SMEM / zero __syncthreads()! */
        const uint32_t grp   = tid >> 2;  /* 0..15 */
        const uint32_t glane = tid & 3u;  /* 0..3 */
        const uint32_t qmask = 0xFu << ((tid & 31u) & ~3u);
        const uint32_t r0    = (blockIdx.x * 16u + grp) * 2u;
        if (r0 >= N) return;
        const uint32_t r1     = r0 + 1u;
        const bool     has_r1 = (r1 < N);
        const uint8_t* rq0 = w_data  + static_cast<uint64_t>(r0) * 128ull;
        const uint8_t* rq1 = has_r1 ? (rq0 + 128ull) : rq0;
        const uint8_t* rs0 = w_scale + static_cast<uint64_t>(r0) * 16ull;
        const uint8_t* rs1 = has_r1 ? (rs0 + 16ull) : rs0;

        const uint32_t k = glane * 64u;
        uint4 q0a, q0b, q1a, q1b;
        ld_evict_first_256b_u8(rq0 + (k >> 1), l2pol, q0a, q0b);
        const uint32_t s0u = ld_evict_first_u32(rs0 + (k >> 4), l2pol);
        uint32_t s1u = s0u;
        if (has_r1) {
            ld_evict_first_256b_u8(rq1 + (k >> 1), l2pol, q1a, q1b);
            s1u = ld_evict_first_u32(rs1 + (k >> 4), l2pol);
        } else {
            q1a = q0a;
            q1b = q0b;
        }
        const float4 s0 = e4m3x4_to_f32x4(s0u);
        const float4 s1 = has_r1 ? e4m3x4_to_f32x4(s1u) : s0;

        float acc0 = 0.0f, acc1 = 0.0f;
        const float* xt = x + k;
        fp4_block16_dot_2row(q0a.x, q0a.y, s0.x, q1a.x, q1a.y, s1.x, has_r1, xt +  0u, acc0, acc1);
        fp4_block16_dot_2row(q0a.z, q0a.w, s0.y, q1a.z, q1a.w, s1.y, has_r1, xt + 16u, acc0, acc1);
        fp4_block16_dot_2row(q0b.x, q0b.y, s0.z, q1b.x, q1b.y, s1.z, has_r1, xt + 32u, acc0, acc1);
        fp4_block16_dot_2row(q0b.z, q0b.w, s0.w, q1b.z, q1b.w, s1.w, has_r1, xt + 48u, acc0, acc1);

        acc0 += __shfl_xor_sync(qmask, acc0, 2);
        acc0 += __shfl_xor_sync(qmask, acc0, 1);
        if (has_r1) {
            acc1 += __shfl_xor_sync(qmask, acc1, 2);
            acc1 += __shfl_xor_sync(qmask, acc1, 1);
        }
        if (glane == 0u) {
            out[r0] = acc0 * global_scale;
            if (has_r1) out[r1] = acc1 * global_scale;
        }
    } else {
        __shared__ float sx[K_FIXED];
        #pragma unroll
        for (uint32_t i = tid; i < (K_FIXED >> 2); i += 128u) {
            reinterpret_cast<float4*>(sx)[i] = reinterpret_cast<const float4*>(x)[i];
        }
        __syncthreads();

        const uint32_t grp   = tid >> 3;  /* 0..15 */
        const uint32_t glane = tid & 7u;  /* 0..7 */
        const uint32_t qmask = 0xFFu << ((tid & 31u) & ~7u);
        const uint32_t r     = blockIdx.x * 16u + grp;
        if (r >= N) return;
        const uint8_t* rq = w_data  + static_cast<uint64_t>(r) * 256ull;
        const uint8_t* rs = w_scale + static_cast<uint64_t>(r) * 32ull;
        const uint32_t k  = glane * 64u;

        uint4 qa, qb;
        ld_evict_first_256b_u8(rq + (k >> 1), l2pol, qa, qb);
        const float4 s  = e4m3x4_to_f32x4(ld_evict_first_u32(rs + (k >> 4), l2pol));
        const float* xt = sx + k;
        float acc = 0.0f;
        acc = fmaf(fp4_block16_dot(qa.x, qa.y, xt +  0u), s.x, acc);
        acc = fmaf(fp4_block16_dot(qa.z, qa.w, xt + 16u), s.y, acc);
        acc = fmaf(fp4_block16_dot(qb.x, qb.y, xt + 32u), s.z, acc);
        acc = fmaf(fp4_block16_dot(qb.z, qb.w, xt + 48u), s.w, acc);

        acc += __shfl_xor_sync(qmask, acc, 4);
        acc += __shfl_xor_sync(qmask, acc, 2);
        acc += __shfl_xor_sync(qmask, acc, 1);
        if (glane == 0u) out[r] = acc * global_scale;
    }
}

/* Generic fallback for arbitrary (T, N, K) with K % 16 == 0. */
__global__ void __launch_bounds__(128) k_dense_nvfp4_generic(
    float* __restrict__ out,
    const uint8_t* __restrict__ w_data,
    const uint8_t* __restrict__ w_scale,
    float global_scale,
    const float* __restrict__ x,
    uint32_t T,
    uint32_t N,
    uint32_t K)
{
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t r    = blockIdx.x * 4u + warp;
    if (r >= N) return;
    const uint64_t rb = static_cast<uint64_t>(K >> 1);
    const uint64_t sb = static_cast<uint64_t>(K >> 4);
    const uint8_t* rq = w_data  + static_cast<uint64_t>(r) * rb;
    const uint8_t* rs = w_scale + static_cast<uint64_t>(r) * sb;

    for (uint32_t tok = 0u; tok < T; ++tok) {
        const float* xt = x + static_cast<uint64_t>(tok) * K;
        float acc = 0.0f;
        for (uint32_t k = lane * 16u; k < K; k += 512u) {
            const uint2 q = ld_stream_256b_u2(rq + (k >> 1));
            const float s = e4m3_to_f32(rs[k >> 4]);
            acc = fmaf(fp4_block16_dot(q.x, q.y, xt + k), s, acc);
        }
        const float v = warp_sum(acc) * global_scale;
        if (lane == 0u) out[static_cast<uint64_t>(tok) * N + r] = v;
    }
}

/* ============================================================================
 * 3. T = 2..32 High-BW SM121 BF16-TC (hi+lo) Row-Major-Scale NVFP4 GEMM
 * ============================================================================ */

/* 3A. Wide-N / Standard Batched TC GEMM (64 rows/CTA, K_TILE=256, LDG.256 + row-major u32 scale):
 * Covers 8192x2048, 4096x2048, 2048x4096 across T = 2..32 with self-clearing Split-K! */
template <int M_TILES>
__global__ void __launch_bounds__(128, (M_TILES <= 2) ? 6 : 4) k_dense_nvfp4_tc_v8_splitk(
    float* __restrict__ out,
    const uint8_t* __restrict__ w_data,
    const uint8_t* __restrict__ w_scale,
    float global_scale,
    const float* __restrict__ x,
    float* __restrict__ partials,
    uint32_t* __restrict__ flags,
    uint32_t T,
    uint32_t N,
    uint32_t K,
    uint32_t split_k)
{
    constexpr int      M_MAX      = M_TILES * 8;
    constexpr int      M_STAGE    = (M_TILES >= 3) ? 16 : M_MAX;
    constexpr int      MT_STAGE   = M_STAGE / 8;
    constexpr uint32_t K_TILE     = 256u;
    constexpr uint32_t K_Q4       = 64u;
    constexpr uint32_t COL_STRIDE = 64u;

    __shared__ union {
        struct {
            uint2 hi[M_STAGE][COL_STRIDE];
            uint2 lo[M_STAGE][COL_STRIDE];
        } x;
        uint32_t is_last;
    } smem;

    const uint32_t bid  = blockIdx.x;
    const uint32_t sp   = blockIdx.y;
    const uint32_t tid  = threadIdx.x;
    const uint32_t nw   = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    const uint32_t r_base   = bid * 64u;
    const uint32_t r0       = r_base + nw * 16u + g;
    const uint32_t r1       = r0 + 8u;
    const bool     valid_r0 = (r0 < N);
    const bool     valid_r1 = (r1 < N);

    float d[M_TILES][4];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        d[mt][0] = 0.0f; d[mt][1] = 0.0f; d[mt][2] = 0.0f; d[mt][3] = 0.0f;
    }

    const uint64_t rb          = static_cast<uint64_t>(K >> 1);
    const uint64_t sb          = static_cast<uint64_t>(K >> 4);
    const uint32_t total_tiles = K / K_TILE;
    const uint64_t l2_pol      = l2_evict_first_policy();

    for (uint32_t tile = sp; tile < total_tiles; tile += split_k) {
        const uint32_t k0       = tile * K_TILE;
        const uint32_t k_lane   = k0 + t * 64u;
        const uint64_t byte_off = static_cast<uint64_t>(k_lane >> 1);
        const uint64_t sc_off   = static_cast<uint64_t>(k_lane >> 4);

        /* Overlap 256-bit W & 32-bit row-major scale DRAM bursts with X staging! */
        uint4 q0a = make_uint4(0u, 0u, 0u, 0u), q0b = make_uint4(0u, 0u, 0u, 0u);
        uint4 q1a = make_uint4(0u, 0u, 0u, 0u), q1b = make_uint4(0u, 0u, 0u, 0u);
        uint32_t s0_u32 = 0u, s1_u32 = 0u;
        if (valid_r0) {
            ld_evict_first_256b_u8(w_data + static_cast<uint64_t>(r0) * rb + byte_off, l2_pol, q0a, q0b);
            s0_u32 = ld_evict_first_u32(w_scale + static_cast<uint64_t>(r0) * sb + sc_off, l2_pol);
        }
        if (valid_r1) {
            ld_evict_first_256b_u8(w_data + static_cast<uint64_t>(r1) * rb + byte_off, l2_pol, q1a, q1b);
            s1_u32 = ld_evict_first_u32(w_scale + static_cast<uint64_t>(r1) * sb + sc_off, l2_pol);
        }

        const uint32_t q0_arr[8] = {q0a.x, q0a.y, q0a.z, q0a.w, q0b.x, q0b.y, q0b.z, q0b.w};
        const uint32_t q1_arr[8] = {q1a.x, q1a.y, q1a.z, q1a.w, q1b.x, q1b.y, q1b.z, q1b.w};

        #pragma unroll
        for (int m_base_mt = 0; m_base_mt < M_TILES; m_base_mt += MT_STAGE) {
            const int      mt_cnt  = (m_base_mt + MT_STAGE <= M_TILES) ? MT_STAGE : (M_TILES - m_base_mt);
            const uint32_t tok_off = static_cast<uint32_t>(m_base_mt) * 8u;
            #pragma unroll
            for (uint32_t idx = tid; idx < static_cast<uint32_t>(mt_cnt * 8) * K_Q4; idx += 128u) {
                const uint32_t ltok = idx >> 6;
                const uint32_t tok  = tok_off + ltok;
                const uint32_t c    = idx & 63u;
                const uint32_t cs   = c ^ ((c & 48u) >> 2) ^ (ltok & 3u);
                if (tok < T) {
                    const float4 xv = *reinterpret_cast<const float4*>(x + static_cast<uint64_t>(tok) * K + k0 + c * 4u);
                    uint2 hi, lo;
                    float4_to_bf16x4_hilo(xv, hi, lo);
                    smem.x.hi[ltok][cs] = hi;
                    smem.x.lo[ltok][cs] = lo;
                } else {
                    smem.x.hi[ltok][cs] = make_uint2(0u, 0u);
                    smem.x.lo[ltok][cs] = make_uint2(0u, 0u);
                }
            }
            __syncthreads();

            uint32_t s0a, s0b, s0c, s0d, s1a, s1b, s1c, s1d;
            e4m3x4_to_bf16x2_quad_sm121(s0_u32, s0a, s0b, s0c, s0d);
            e4m3x4_to_bf16x2_quad_sm121(s1_u32, s1a, s1b, s1c, s1d);
            const uint32_t sc0_arr[8] = {s0a, s0a, s0b, s0b, s0c, s0c, s0d, s0d};
            const uint32_t sc1_arr[8] = {s1a, s1a, s1b, s1b, s1c, s1c, s1d, s1d};

            #pragma unroll
            for (int p = 0; p < 8; ++p) {
                uint32_t a0_0, a2_0, a0_1, a2_1, a1_0, a3_0, a1_1, a3_1;
                e2m1x8_scaled_to_bf16x2x4_sm121(q0_arr[p], sc0_arr[p], a0_0, a2_0, a0_1, a2_1);
                e2m1x8_scaled_to_bf16x2x4_sm121(q1_arr[p], sc1_arr[p], a1_0, a3_0, a1_1, a3_1);

                const uint32_t c0       = t * 16u + static_cast<uint32_t>(p * 2);
                const uint32_t c1       = c0 + 1u;
                const uint32_t cs0_base = c0 ^ ((c0 & 48u) >> 2);
                const uint32_t cs1_base = c1 ^ ((c1 & 48u) >> 2);
                #pragma unroll
                for (int lmt = 0; lmt < MT_STAGE; ++lmt) {
                    if (m_base_mt + lmt < M_TILES) {
                        const int      mt   = m_base_mt + lmt;
                        const uint32_t ltok = static_cast<uint32_t>(lmt) * 8u + g;
                        const uint32_t cs0  = cs0_base ^ (ltok & 3u);
                        const uint32_t cs1  = cs1_base ^ (ltok & 3u);
                        const uint2 xh0 = smem.x.hi[ltok][cs0], xl0 = smem.x.lo[ltok][cs0];
                        mma_m16n8k16_bf16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0_0, a1_0, a2_0, a3_0, xh0.x, xh0.y);
                        mma_m16n8k16_bf16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0_0, a1_0, a2_0, a3_0, xl0.x, xl0.y);
                        const uint2 xh1 = smem.x.hi[ltok][cs1], xl1 = smem.x.lo[ltok][cs1];
                        mma_m16n8k16_bf16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0_1, a1_1, a2_1, a3_1, xh1.x, xh1.y);
                        mma_m16n8k16_bf16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0_1, a1_1, a2_1, a3_1, xl1.x, xl1.y);
                    }
                }
            }
            __syncthreads();
        }
    }

    if (split_k == 1u) {
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            const uint32_t tok0 = static_cast<uint32_t>(mt) * 8u + 2u * t;
            const uint32_t tok1 = tok0 + 1u;
            if (valid_r0) {
                if (tok0 < T) out[static_cast<uint64_t>(tok0) * N + r0] = d[mt][0] * global_scale;
                if (tok1 < T) out[static_cast<uint64_t>(tok1) * N + r0] = d[mt][1] * global_scale;
            }
            if (valid_r1) {
                if (tok0 < T) out[static_cast<uint64_t>(tok0) * N + r1] = d[mt][2] * global_scale;
                if (tok1 < T) out[static_cast<uint64_t>(tok1) * N + r1] = d[mt][3] * global_scale;
            }
        }
        return;
    }

    const uint64_t slot_elems = static_cast<uint64_t>(M_MAX) * 64ull;
    const uint64_t pbase      = (static_cast<uint64_t>(bid) * split_k + sp) * slot_elems;
    const uint32_t r0_loc     = nw * 16u + g;
    const uint32_t r1_loc     = r0_loc + 8u;
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        const uint32_t tok0 = static_cast<uint32_t>(mt) * 8u + 2u * t;
        const uint32_t tok1 = tok0 + 1u;
        partials[pbase + static_cast<uint64_t>(tok0) * 64u + r0_loc] = d[mt][0];
        partials[pbase + static_cast<uint64_t>(tok1) * 64u + r0_loc] = d[mt][1];
        partials[pbase + static_cast<uint64_t>(tok0) * 64u + r1_loc] = d[mt][2];
        partials[pbase + static_cast<uint64_t>(tok1) * 64u + r1_loc] = d[mt][3];
    }
    __syncthreads();

    if (tid == 0u) {
        __threadfence();
        const uint32_t old = atomicAdd(&flags[bid], 1u);
        smem.is_last = (old == split_k - 1u) ? 1u : 0u;
    }
    __syncthreads();

    if (smem.is_last) {
        const uint64_t bbase = static_cast<uint64_t>(bid) * split_k * slot_elems;
        for (uint32_t idx = tid; idx < static_cast<uint32_t>(M_MAX) * 64u; idx += 128u) {
            const uint32_t r_loc = idx & 63u;
            const uint32_t tok   = idx >> 6;
            const uint32_t r     = r_base + r_loc;
            if (tok < T && r < N) {
                float total = 0.0f;
                for (uint32_t s = 0u; s < split_k; ++s) {
                    total += partials[bbase + static_cast<uint64_t>(s) * slot_elems + idx];
                }
                out[static_cast<uint64_t>(tok) * N + r] = total * global_scale;
            }
        }
        __syncthreads();
        if (tid == 0u) {
            flags[bid] = 0u;
            __threadfence();
        }
    }
}

/* 3B. Skinny-N Long-K Batched TC GEMM (16 rows/CTA, 4 K-warps, K_TILE=512, LDG.128 + u16 scale):
 * Exact 16 KiB SMEM (6 CTAs/SM across ALL M_TILES=1..4!) with 0-conflict XOR swizzle!
 * Covers hc.down [256, 8192] (16*16 = 256 CTAs!) & sh.gate/up [512, 2048] (32*4 = 128 CTAs!). */
template <int M_TILES>
__global__ void __launch_bounds__(128, 6) k_dense_nvfp4_tc_skinny_v4_splitk(
    float* __restrict__ out,
    const uint8_t* __restrict__ w_data,
    const uint8_t* __restrict__ w_scale,
    float global_scale,
    const float* __restrict__ x,
    float* __restrict__ partials,
    uint32_t* __restrict__ flags,
    uint32_t T,
    uint32_t N,
    uint32_t K,
    uint32_t split_k)
{
    constexpr int      M_MAX      = M_TILES * 8;
    constexpr int      M_STAGE    = 8;
    constexpr uint32_t K_TILE     = 512u;
    constexpr uint32_t K_PER_WARP = 128u;
    constexpr uint32_t K_Q4       = 128u;

    __shared__ union {
        struct {
            uint2 hi[M_STAGE][K_Q4];
            uint2 lo[M_STAGE][K_Q4];
        } x;
        float red[4][M_TILES][16][8];
        uint32_t is_last;
    } smem;

    const uint32_t bid  = blockIdx.x;
    const uint32_t sp   = blockIdx.y;
    const uint32_t tid  = threadIdx.x;
    const uint32_t kw   = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    const uint32_t r_base   = bid * 16u;
    const uint32_t r0       = r_base + g;
    const uint32_t r1       = r0 + 8u;
    const bool     valid_r0 = (r0 < N);
    const bool     valid_r1 = (r1 < N);

    float d[M_TILES][4];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        d[mt][0] = 0.0f; d[mt][1] = 0.0f; d[mt][2] = 0.0f; d[mt][3] = 0.0f;
    }

    const uint64_t rb          = static_cast<uint64_t>(K >> 1);
    const uint64_t sb          = static_cast<uint64_t>(K >> 4);
    const uint32_t total_tiles = K / K_TILE;
    const uint64_t l2_pol      = l2_evict_first_policy();

    for (uint32_t tile = sp; tile < total_tiles; tile += split_k) {
        const uint32_t k0     = tile * K_TILE;
        const uint32_t k_warp = k0 + kw * K_PER_WARP;
        const uint32_t c_warp = kw * 32u;
        const uint32_t k_lane = k_warp + t * 32u;

        /* Issue 128-bit W & 16-bit row-major scale loads BEFORE X staging! */
        uint4    q0     = make_uint4(0u, 0u, 0u, 0u);
        uint4    q1     = make_uint4(0u, 0u, 0u, 0u);
        uint16_t s0_u16 = 0u, s1_u16 = 0u;
        if (valid_r0) {
            q0     = ld_evict_first_u4(w_data + static_cast<uint64_t>(r0) * rb + (k_lane >> 1), l2_pol);
            s0_u16 = ld_evict_first_u16(w_scale + static_cast<uint64_t>(r0) * sb + (k_lane >> 4), l2_pol);
        }
        if (valid_r1) {
            q1     = ld_evict_first_u4(w_data + static_cast<uint64_t>(r1) * rb + (k_lane >> 1), l2_pol);
            s1_u16 = ld_evict_first_u16(w_scale + static_cast<uint64_t>(r1) * sb + (k_lane >> 4), l2_pol);
        }

        const uint32_t q0_arr[4] = {q0.x, q0.y, q0.z, q0.w};
        const uint32_t q1_arr[4] = {q1.x, q1.y, q1.z, q1.w};

        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            const uint32_t tok_off = static_cast<uint32_t>(mt) * 8u;
            #pragma unroll
            for (uint32_t idx = tid; idx < 8u * K_Q4; idx += 128u) {
                const uint32_t ltok = idx >> 7;
                const uint32_t tok  = tok_off + ltok;
                const uint32_t c    = idx & 127u;
                const uint32_t cs   = c ^ ((c & 16u) >> 2) ^ (ltok & 3u);
                if (tok < T) {
                    const float4 xv = *reinterpret_cast<const float4*>(x + static_cast<uint64_t>(tok) * K + k0 + c * 4u);
                    uint2 hi, lo;
                    float4_to_bf16x4_hilo(xv, hi, lo);
                    smem.x.hi[ltok][cs] = hi;
                    smem.x.lo[ltok][cs] = lo;
                } else {
                    smem.x.hi[ltok][cs] = make_uint2(0u, 0u);
                    smem.x.lo[ltok][cs] = make_uint2(0u, 0u);
                }
            }
            __syncthreads();

            uint32_t s0a, s0b, s1a, s1b;
            e4m3x2_to_bf16x2_pair_sm121(s0_u16, s0a, s0b);
            e4m3x2_to_bf16x2_pair_sm121(s1_u16, s1a, s1b);
            const uint32_t sc0_arr[4] = {s0a, s0a, s0b, s0b};
            const uint32_t sc1_arr[4] = {s1a, s1a, s1b, s1b};

            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                uint32_t a0_0, a2_0, a0_1, a2_1, a1_0, a3_0, a1_1, a3_1;
                e2m1x8_scaled_to_bf16x2x4_sm121(q0_arr[p], sc0_arr[p], a0_0, a2_0, a0_1, a2_1);
                e2m1x8_scaled_to_bf16x2x4_sm121(q1_arr[p], sc1_arr[p], a1_0, a3_0, a1_1, a3_1);

                const uint32_t c0  = c_warp + t * 8u + static_cast<uint32_t>(p * 2);
                const uint32_t c1  = c0 + 1u;
                const uint32_t cs0 = c0 ^ ((c0 & 16u) >> 2) ^ (g & 3u);
                const uint32_t cs1 = c1 ^ ((c1 & 16u) >> 2) ^ (g & 3u);
                const uint2 xh0 = smem.x.hi[g][cs0], xl0 = smem.x.lo[g][cs0];
                mma_m16n8k16_bf16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0_0, a1_0, a2_0, a3_0, xh0.x, xh0.y);
                mma_m16n8k16_bf16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0_0, a1_0, a2_0, a3_0, xl0.x, xl0.y);
                const uint2 xh1 = smem.x.hi[g][cs1], xl1 = smem.x.lo[g][cs1];
                mma_m16n8k16_bf16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0_1, a1_1, a2_1, a3_1, xh1.x, xh1.y);
                mma_m16n8k16_bf16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0_1, a1_1, a2_1, a3_1, xl1.x, xl1.y);
            }
            __syncthreads();
        }
    }

    /* Reduce 4 K-warps via SMEM */
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        smem.red[kw][mt][g][2u * t]            = d[mt][0];
        smem.red[kw][mt][g][2u * t + 1u]       = d[mt][1];
        smem.red[kw][mt][g + 8u][2u * t]       = d[mt][2];
        smem.red[kw][mt][g + 8u][2u * t + 1u]  = d[mt][3];
    }
    __syncthreads();

    if (split_k == 1u) {
        if (kw == 0u) {
            #pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                float s0 = smem.red[0][mt][g][2u * t]           + smem.red[1][mt][g][2u * t]
                         + smem.red[2][mt][g][2u * t]           + smem.red[3][mt][g][2u * t];
                float s1 = smem.red[0][mt][g][2u * t + 1u]      + smem.red[1][mt][g][2u * t + 1u]
                         + smem.red[2][mt][g][2u * t + 1u]      + smem.red[3][mt][g][2u * t + 1u];
                float s2 = smem.red[0][mt][g + 8u][2u * t]      + smem.red[1][mt][g + 8u][2u * t]
                         + smem.red[2][mt][g + 8u][2u * t]      + smem.red[3][mt][g + 8u][2u * t];
                float s3 = smem.red[0][mt][g + 8u][2u * t + 1u] + smem.red[1][mt][g + 8u][2u * t + 1u]
                         + smem.red[2][mt][g + 8u][2u * t + 1u] + smem.red[3][mt][g + 8u][2u * t + 1u];
                const uint32_t tok0 = static_cast<uint32_t>(mt) * 8u + 2u * t;
                const uint32_t tok1 = tok0 + 1u;
                if (valid_r0) {
                    if (tok0 < T) out[static_cast<uint64_t>(tok0) * N + r0] = s0 * global_scale;
                    if (tok1 < T) out[static_cast<uint64_t>(tok1) * N + r0] = s1 * global_scale;
                }
                if (valid_r1) {
                    if (tok0 < T) out[static_cast<uint64_t>(tok0) * N + r1] = s2 * global_scale;
                    if (tok1 < T) out[static_cast<uint64_t>(tok1) * N + r1] = s3 * global_scale;
                }
            }
        }
        return;
    }

    const uint64_t slot_elems = static_cast<uint64_t>(M_MAX) * 16ull;
    const uint64_t pbase      = (static_cast<uint64_t>(bid) * split_k + sp) * slot_elems;
    if (kw == 0u) {
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            const float s0 = smem.red[0][mt][g][2u * t]           + smem.red[1][mt][g][2u * t]
                           + smem.red[2][mt][g][2u * t]           + smem.red[3][mt][g][2u * t];
            const float s1 = smem.red[0][mt][g][2u * t + 1u]      + smem.red[1][mt][g][2u * t + 1u]
                           + smem.red[2][mt][g][2u * t + 1u]      + smem.red[3][mt][g][2u * t + 1u];
            const float s2 = smem.red[0][mt][g + 8u][2u * t]      + smem.red[1][mt][g + 8u][2u * t]
                           + smem.red[2][mt][g + 8u][2u * t]      + smem.red[3][mt][g + 8u][2u * t];
            const float s3 = smem.red[0][mt][g + 8u][2u * t + 1u] + smem.red[1][mt][g + 8u][2u * t + 1u]
                           + smem.red[2][mt][g + 8u][2u * t + 1u] + smem.red[3][mt][g + 8u][2u * t + 1u];
            const uint32_t tok0 = static_cast<uint32_t>(mt) * 8u + 2u * t;
            const uint32_t tok1 = tok0 + 1u;
            partials[pbase + static_cast<uint64_t>(tok0) * 16u + g]       = s0;
            partials[pbase + static_cast<uint64_t>(tok1) * 16u + g]       = s1;
            partials[pbase + static_cast<uint64_t>(tok0) * 16u + g + 8u]  = s2;
            partials[pbase + static_cast<uint64_t>(tok1) * 16u + g + 8u]  = s3;
        }
    }
    __syncthreads();

    if (tid == 0u) {
        __threadfence();
        const uint32_t old = atomicAdd(&flags[bid], 1u);
        smem.is_last = (old == split_k - 1u) ? 1u : 0u;
    }
    __syncthreads();

    if (smem.is_last) {
        const uint64_t bbase = static_cast<uint64_t>(bid) * split_k * slot_elems;
        for (uint32_t idx = tid; idx < static_cast<uint32_t>(M_MAX) * 16u; idx += 128u) {
            const uint32_t r_loc = idx & 15u;
            const uint32_t tok   = idx >> 4;
            const uint32_t r     = r_base + r_loc;
            if (tok < T && r < N) {
                float total = 0.0f;
                for (uint32_t s = 0u; s < split_k; ++s) {
                    total += partials[bbase + static_cast<uint64_t>(s) * slot_elems + idx];
                }
                out[static_cast<uint64_t>(tok) * N + r] = total * global_scale;
            }
        }
        __syncthreads();
        if (tid == 0u) {
            flags[bid] = 0u;
            __threadfence();
        }
    }
}

/* 3C. Short-K Single-Tile Zero-SplitK 256-bit LDG.256 Batched TC GEMM:
 *   - K_FIXED=256 (hc.up [8192, 256]): 64 threads (2 N-warps x 1 K-warp = 32 rows/CTA -> 256 CTAs!)
 *   - K_FIXED=512 (sh.down [2048, 512]): 64 threads (1 N-warp x 2 K-warps = 16 rows/CTA -> 128 CTAs!)
 * ZERO K-loop, ZERO split-K scratch, ZERO atomics! */
template <int M_TILES, uint32_t K_FIXED>
__global__ void __launch_bounds__(64, 6) k_dense_nvfp4_tc_shortk_batch(
    float* __restrict__ out,
    const uint8_t* __restrict__ w_data,
    const uint8_t* __restrict__ w_scale,
    float global_scale,
    const float* __restrict__ x,
    uint32_t T,
    uint32_t N)
{
    static_assert(K_FIXED == 256u || K_FIXED == 512u, "K_FIXED must be 256 or 512");
    constexpr uint32_t K_Q4     = K_FIXED >> 2;
    constexpr int      M_STAGE  = 8;
    constexpr bool     SPLIT_KW = (K_FIXED == 512u);

    __shared__ union {
        struct {
            uint2 hi[M_STAGE][K_Q4];
            uint2 lo[M_STAGE][K_Q4];
        } x;
        float red[2][16][8];
    } smem;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5; /* 0..1 */
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    const uint32_t nw = SPLIT_KW ? 0u : warp;
    const uint32_t kw = SPLIT_KW ? warp : 0u;

    const uint32_t rows_per_cta = SPLIT_KW ? 16u : 32u;
    const uint32_t r0           = blockIdx.x * rows_per_cta + nw * 16u + g;
    const uint32_t r1           = r0 + 8u;
    const bool     valid_r0     = (r0 < N);
    const bool     valid_r1     = (r1 < N);

    const uint64_t rb     = static_cast<uint64_t>(K_FIXED >> 1);
    const uint64_t sb     = static_cast<uint64_t>(K_FIXED >> 4);
    const uint64_t l2_pol = l2_evict_first_policy();

    const uint32_t k_lane = kw * 256u + t * 64u;
    uint4 q0a = make_uint4(0u, 0u, 0u, 0u), q0b = make_uint4(0u, 0u, 0u, 0u);
    uint4 q1a = make_uint4(0u, 0u, 0u, 0u), q1b = make_uint4(0u, 0u, 0u, 0u);
    uint32_t s0_u32 = 0u, s1_u32 = 0u;
    if (valid_r0) {
        ld_evict_first_256b_u8(w_data + static_cast<uint64_t>(r0) * rb + (k_lane >> 1), l2_pol, q0a, q0b);
        s0_u32 = ld_evict_first_u32(w_scale + static_cast<uint64_t>(r0) * sb + (k_lane >> 4), l2_pol);
    }
    if (valid_r1) {
        ld_evict_first_256b_u8(w_data + static_cast<uint64_t>(r1) * rb + (k_lane >> 1), l2_pol, q1a, q1b);
        s1_u32 = ld_evict_first_u32(w_scale + static_cast<uint64_t>(r1) * sb + (k_lane >> 4), l2_pol);
    }

    const uint32_t q0_arr[8] = {q0a.x, q0a.y, q0a.z, q0a.w, q0b.x, q0b.y, q0b.z, q0b.w};
    const uint32_t q1_arr[8] = {q1a.x, q1a.y, q1a.z, q1a.w, q1b.x, q1b.y, q1b.z, q1b.w};

    /* Single K-tile -> every mt produces final outputs directly with only 4 accumulator regs! */
    #pragma unroll 1
    for (int mt = 0; mt < M_TILES; ++mt) {
        const uint32_t tok_off = static_cast<uint32_t>(mt) * 8u;
        constexpr uint32_t kShift = (K_FIXED == 256u) ? 6u : 7u;
        #pragma unroll
        for (uint32_t idx = tid; idx < 8u * K_Q4; idx += 64u) {
            const uint32_t ltok = idx >> kShift;
            const uint32_t tok  = tok_off + ltok;
            const uint32_t c    = idx & (K_Q4 - 1u);
            const uint32_t cs   = c ^ ((c & 48u) >> 2) ^ (ltok & 3u);
            if (tok < T) {
                const float4 xv = *reinterpret_cast<const float4*>(x + static_cast<uint64_t>(tok) * K_FIXED + c * 4u);
                uint2 hi, lo;
                float4_to_bf16x4_hilo(xv, hi, lo);
                smem.x.hi[ltok][cs] = hi;
                smem.x.lo[ltok][cs] = lo;
            } else {
                smem.x.hi[ltok][cs] = make_uint2(0u, 0u);
                smem.x.lo[ltok][cs] = make_uint2(0u, 0u);
            }
        }
        __syncthreads();

        uint32_t s0a, s0b, s0c, s0d, s1a, s1b, s1c, s1d;
        e4m3x4_to_bf16x2_quad_sm121(s0_u32, s0a, s0b, s0c, s0d);
        e4m3x4_to_bf16x2_quad_sm121(s1_u32, s1a, s1b, s1c, s1d);
        const uint32_t sc0_arr[8] = {s0a, s0a, s0b, s0b, s0c, s0c, s0d, s0d};
        const uint32_t sc1_arr[8] = {s1a, s1a, s1b, s1b, s1c, s1c, s1d, s1d};

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        const uint32_t c_base = kw * 64u + t * 16u;
        #pragma unroll
        for (int p = 0; p < 8; ++p) {
            uint32_t a0_0, a2_0, a0_1, a2_1, a1_0, a3_0, a1_1, a3_1;
            e2m1x8_scaled_to_bf16x2x4_sm121(q0_arr[p], sc0_arr[p], a0_0, a2_0, a0_1, a2_1);
            e2m1x8_scaled_to_bf16x2x4_sm121(q1_arr[p], sc1_arr[p], a1_0, a3_0, a1_1, a3_1);

            const uint32_t c0  = c_base + static_cast<uint32_t>(p * 2);
            const uint32_t c1  = c0 + 1u;
            const uint32_t cs0 = c0 ^ ((c0 & 48u) >> 2) ^ (g & 3u);
            const uint32_t cs1 = c1 ^ ((c1 & 48u) >> 2) ^ (g & 3u);
            const uint2 xh0 = smem.x.hi[g][cs0], xl0 = smem.x.lo[g][cs0];
            mma_m16n8k16_bf16_f32(d0, d1, d2, d3, a0_0, a1_0, a2_0, a3_0, xh0.x, xh0.y);
            mma_m16n8k16_bf16_f32(d0, d1, d2, d3, a0_0, a1_0, a2_0, a3_0, xl0.x, xl0.y);
            const uint2 xh1 = smem.x.hi[g][cs1], xl1 = smem.x.lo[g][cs1];
            mma_m16n8k16_bf16_f32(d0, d1, d2, d3, a0_1, a1_1, a2_1, a3_1, xh1.x, xh1.y);
            mma_m16n8k16_bf16_f32(d0, d1, d2, d3, a0_1, a1_1, a2_1, a3_1, xl1.x, xl1.y);
        }
        __syncthreads();

        const uint32_t tok0 = tok_off + 2u * t;
        const uint32_t tok1 = tok0 + 1u;
        if constexpr (!SPLIT_KW) {
            if (valid_r0) {
                if (tok0 < T) out[static_cast<uint64_t>(tok0) * N + r0] = d0 * global_scale;
                if (tok1 < T) out[static_cast<uint64_t>(tok1) * N + r0] = d1 * global_scale;
            }
            if (valid_r1) {
                if (tok0 < T) out[static_cast<uint64_t>(tok0) * N + r1] = d2 * global_scale;
                if (tok1 < T) out[static_cast<uint64_t>(tok1) * N + r1] = d3 * global_scale;
            }
        } else {
            smem.red[kw][g][2u * t]            = d0;
            smem.red[kw][g][2u * t + 1u]       = d1;
            smem.red[kw][g + 8u][2u * t]       = d2;
            smem.red[kw][g + 8u][2u * t + 1u]  = d3;
            __syncthreads();
            if (kw == 0u) {
                const float s0 = smem.red[0][g][2u * t]           + smem.red[1][g][2u * t];
                const float s1 = smem.red[0][g][2u * t + 1u]      + smem.red[1][g][2u * t + 1u];
                const float s2 = smem.red[0][g + 8u][2u * t]      + smem.red[1][g + 8u][2u * t];
                const float s3 = smem.red[0][g + 8u][2u * t + 1u] + smem.red[1][g + 8u][2u * t + 1u];
                if (valid_r0) {
                    if (tok0 < T) out[static_cast<uint64_t>(tok0) * N + r0] = s0 * global_scale;
                    if (tok1 < T) out[static_cast<uint64_t>(tok1) * N + r0] = s1 * global_scale;
                }
                if (valid_r1) {
                    if (tok0 < T) out[static_cast<uint64_t>(tok0) * N + r1] = s2 * global_scale;
                    if (tok1 < T) out[static_cast<uint64_t>(tok1) * N + r1] = s3 * global_scale;
                }
            }
            __syncthreads();
        }
    }
}

/* ============================================================================
 * 4. Fused Shared Gate + Up + SwiGLU -> B16-RHT16 Decode Kernel (T = 1..32)
 *    16 output rows/CTA (= 1 exact RHT-16 block!), K_TILE=512, self-clearing Split-K!
 * ============================================================================ */

template <int M_TILES>
__global__ void __launch_bounds__(128, 4) k_dense_nvfp4_shared_gu_swiglu_rht16_tc(
    float* __restrict__ d_mid_rot,
    const uint8_t* __restrict__ wg_data,
    const uint8_t* __restrict__ wg_scale,
    float g_gscale,
    const uint8_t* __restrict__ wu_data,
    const uint8_t* __restrict__ wu_scale,
    float u_gscale,
    const float* __restrict__ x_rot,
    float* __restrict__ partials,
    uint32_t* __restrict__ flags,
    uint32_t T,
    uint32_t N,
    uint32_t K,
    uint32_t split_k,
    uint32_t rht_seed)
{
    constexpr int      M_MAX      = M_TILES * 8;
    constexpr int      M_STAGE    = 8;
    constexpr uint32_t K_TILE     = 512u;
    constexpr uint32_t K_PER_WARP = 128u;
    constexpr uint32_t K_Q4       = 128u;

    __shared__ union {
        struct {
            uint2 hi[M_STAGE][K_Q4];
            uint2 lo[M_STAGE][K_Q4];
        } x;
        struct {
            float g[4][M_TILES][16][8];
            float u[4][M_TILES][16][8];
        } red;
        uint32_t is_last;
    } smem;

    const uint32_t bid  = blockIdx.x;
    const uint32_t sp   = blockIdx.y;
    const uint32_t tid  = threadIdx.x;
    const uint32_t kw   = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    const uint32_t r_base   = bid * 16u;
    const uint32_t r0       = r_base + g;
    const uint32_t r1       = r0 + 8u;
    const bool     valid_r0 = (r0 < N);
    const bool     valid_r1 = (r1 < N);

    float dg[M_TILES][4], du[M_TILES][4];
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        dg[mt][0] = 0.0f; dg[mt][1] = 0.0f; dg[mt][2] = 0.0f; dg[mt][3] = 0.0f;
        du[mt][0] = 0.0f; du[mt][1] = 0.0f; du[mt][2] = 0.0f; du[mt][3] = 0.0f;
    }

    const uint64_t rb          = static_cast<uint64_t>(K >> 1);
    const uint64_t sb          = static_cast<uint64_t>(K >> 4);
    const uint32_t total_tiles = K / K_TILE;
    const uint64_t l2_pol      = l2_evict_first_policy();

    for (uint32_t tile = sp; tile < total_tiles; tile += split_k) {
        const uint32_t k0     = tile * K_TILE;
        const uint32_t k_warp = k0 + kw * K_PER_WARP;
        const uint32_t c_warp = kw * 32u;
        const uint32_t k_lane = k_warp + t * 32u;

        uint4    qg0 = make_uint4(0u, 0u, 0u, 0u), qg1 = make_uint4(0u, 0u, 0u, 0u);
        uint4    qu0 = make_uint4(0u, 0u, 0u, 0u), qu1 = make_uint4(0u, 0u, 0u, 0u);
        uint16_t sg0 = 0u, sg1 = 0u, su0 = 0u, su1 = 0u;
        if (valid_r0) {
            qg0 = ld_evict_first_u4(wg_data  + static_cast<uint64_t>(r0) * rb + (k_lane >> 1), l2_pol);
            sg0 = ld_evict_first_u16(wg_scale + static_cast<uint64_t>(r0) * sb + (k_lane >> 4), l2_pol);
            qu0 = ld_evict_first_u4(wu_data  + static_cast<uint64_t>(r0) * rb + (k_lane >> 1), l2_pol);
            su0 = ld_evict_first_u16(wu_scale + static_cast<uint64_t>(r0) * sb + (k_lane >> 4), l2_pol);
        }
        if (valid_r1) {
            qg1 = ld_evict_first_u4(wg_data  + static_cast<uint64_t>(r1) * rb + (k_lane >> 1), l2_pol);
            sg1 = ld_evict_first_u16(wg_scale + static_cast<uint64_t>(r1) * sb + (k_lane >> 4), l2_pol);
            qu1 = ld_evict_first_u4(wu_data  + static_cast<uint64_t>(r1) * rb + (k_lane >> 1), l2_pol);
            su1 = ld_evict_first_u16(wu_scale + static_cast<uint64_t>(r1) * sb + (k_lane >> 4), l2_pol);
        }

        const uint32_t qg0_a[4] = {qg0.x, qg0.y, qg0.z, qg0.w};
        const uint32_t qg1_a[4] = {qg1.x, qg1.y, qg1.z, qg1.w};
        const uint32_t qu0_a[4] = {qu0.x, qu0.y, qu0.z, qu0.w};
        const uint32_t qu1_a[4] = {qu1.x, qu1.y, qu1.z, qu1.w};

        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            const uint32_t tok_off = static_cast<uint32_t>(mt) * 8u;
            #pragma unroll
            for (uint32_t idx = tid; idx < 8u * K_Q4; idx += 128u) {
                const uint32_t ltok = idx >> 7;
                const uint32_t tok  = tok_off + ltok;
                const uint32_t c    = idx & 127u;
                const uint32_t cs   = c ^ ((c & 16u) >> 2) ^ (ltok & 3u);
                if (tok < T) {
                    const float4 xv = *reinterpret_cast<const float4*>(x_rot + static_cast<uint64_t>(tok) * K + k0 + c * 4u);
                    uint2 hi, lo;
                    float4_to_bf16x4_hilo(xv, hi, lo);
                    smem.x.hi[ltok][cs] = hi;
                    smem.x.lo[ltok][cs] = lo;
                } else {
                    smem.x.hi[ltok][cs] = make_uint2(0u, 0u);
                    smem.x.lo[ltok][cs] = make_uint2(0u, 0u);
                }
            }
            __syncthreads();

            uint32_t sga0, sgb0, sga1, sgb1, sua0, sub0, sua1, sub1;
            e4m3x2_to_bf16x2_pair_sm121(sg0, sga0, sgb0);
            e4m3x2_to_bf16x2_pair_sm121(sg1, sga1, sgb1);
            e4m3x2_to_bf16x2_pair_sm121(su0, sua0, sub0);
            e4m3x2_to_bf16x2_pair_sm121(su1, sua1, sub1);
            const uint32_t scg0[4] = {sga0, sga0, sgb0, sgb0};
            const uint32_t scg1[4] = {sga1, sga1, sgb1, sgb1};
            const uint32_t scu0[4] = {sua0, sua0, sub0, sub0};
            const uint32_t scu1[4] = {sua1, sua1, sub1, sub1};

            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                const uint32_t c0  = c_warp + t * 8u + static_cast<uint32_t>(p * 2);
                const uint32_t c1  = c0 + 1u;
                const uint32_t cs0 = c0 ^ ((c0 & 16u) >> 2) ^ (g & 3u);
                const uint32_t cs1 = c1 ^ ((c1 & 16u) >> 2) ^ (g & 3u);
                const uint2 xh0 = smem.x.hi[g][cs0], xl0 = smem.x.lo[g][cs0];
                const uint2 xh1 = smem.x.hi[g][cs1], xl1 = smem.x.lo[g][cs1];

                uint32_t a0_0, a2_0, a0_1, a2_1, a1_0, a3_0, a1_1, a3_1;
                e2m1x8_scaled_to_bf16x2x4_sm121(qg0_a[p], scg0[p], a0_0, a2_0, a0_1, a2_1);
                e2m1x8_scaled_to_bf16x2x4_sm121(qg1_a[p], scg1[p], a1_0, a3_0, a1_1, a3_1);
                mma_m16n8k16_bf16_f32(dg[mt][0], dg[mt][1], dg[mt][2], dg[mt][3], a0_0, a1_0, a2_0, a3_0, xh0.x, xh0.y);
                mma_m16n8k16_bf16_f32(dg[mt][0], dg[mt][1], dg[mt][2], dg[mt][3], a0_0, a1_0, a2_0, a3_0, xl0.x, xl0.y);
                mma_m16n8k16_bf16_f32(dg[mt][0], dg[mt][1], dg[mt][2], dg[mt][3], a0_1, a1_1, a2_1, a3_1, xh1.x, xh1.y);
                mma_m16n8k16_bf16_f32(dg[mt][0], dg[mt][1], dg[mt][2], dg[mt][3], a0_1, a1_1, a2_1, a3_1, xl1.x, xl1.y);

                e2m1x8_scaled_to_bf16x2x4_sm121(qu0_a[p], scu0[p], a0_0, a2_0, a0_1, a2_1);
                e2m1x8_scaled_to_bf16x2x4_sm121(qu1_a[p], scu1[p], a1_0, a3_0, a1_1, a3_1);
                mma_m16n8k16_bf16_f32(du[mt][0], du[mt][1], du[mt][2], du[mt][3], a0_0, a1_0, a2_0, a3_0, xh0.x, xh0.y);
                mma_m16n8k16_bf16_f32(du[mt][0], du[mt][1], du[mt][2], du[mt][3], a0_0, a1_0, a2_0, a3_0, xl0.x, xl0.y);
                mma_m16n8k16_bf16_f32(du[mt][0], du[mt][1], du[mt][2], du[mt][3], a0_1, a1_1, a2_1, a3_1, xh1.x, xh1.y);
                mma_m16n8k16_bf16_f32(du[mt][0], du[mt][1], du[mt][2], du[mt][3], a0_1, a1_1, a2_1, a3_1, xl1.x, xl1.y);
            }
            __syncthreads();
        }
    }

    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        smem.red.g[kw][mt][g][2u * t]            = dg[mt][0];
        smem.red.g[kw][mt][g][2u * t + 1u]       = dg[mt][1];
        smem.red.g[kw][mt][g + 8u][2u * t]       = dg[mt][2];
        smem.red.g[kw][mt][g + 8u][2u * t + 1u]  = dg[mt][3];
        smem.red.u[kw][mt][g][2u * t]            = du[mt][0];
        smem.red.u[kw][mt][g][2u * t + 1u]       = du[mt][1];
        smem.red.u[kw][mt][g + 8u][2u * t]       = du[mt][2];
        smem.red.u[kw][mt][g + 8u][2u * t + 1u]  = du[mt][3];
    }
    __syncthreads();

    if (split_k == 1u) {
        /* 8 half-warps (16 lanes each = 1 exact RHT-16 block per token!) */
        const uint32_t hw    = tid >> 4;   /* 0..7 */
        const uint32_t r_loc = tid & 15u;  /* 0..15 */
        const uint32_t r     = r_base + r_loc;
        const float    sgn   = moe_int3_rht_sign(r, rht_seed);
        for (uint32_t tok = hw; tok < static_cast<uint32_t>(M_MAX); tok += 8u) {
            const uint32_t mt = tok >> 3;
            const uint32_t tl = tok & 7u;
            float v = 0.0f;
            if (tok < T && r < N) {
                const float gv = (smem.red.g[0][mt][r_loc][tl] + smem.red.g[1][mt][r_loc][tl]
                                + smem.red.g[2][mt][r_loc][tl] + smem.red.g[3][mt][r_loc][tl]) * g_gscale;
                const float uv = (smem.red.u[0][mt][r_loc][tl] + smem.red.u[1][mt][r_loc][tl]
                                + smem.red.u[2][mt][r_loc][tl] + smem.red.u[3][mt][r_loc][tl]) * u_gscale;
                v = fast_silu_f32(gv) * uv * sgn;
            }
            const float y = warp16_fwht_f32(v, r_loc);
            if (tok < T && r < N) d_mid_rot[static_cast<uint64_t>(tok) * N + r] = y;
        }
        return;
    }

    /* Pack Gate + Up partials: [slot_elems = M_MAX * 32] -> offset 0..15 = gate, 16..31 = up */
    const uint64_t slot_elems = static_cast<uint64_t>(M_MAX) * 32ull;
    const uint64_t pbase      = (static_cast<uint64_t>(bid) * split_k + sp) * slot_elems;
    if (kw == 0u) {
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            const uint32_t tok0 = static_cast<uint32_t>(mt) * 8u + 2u * t;
            const uint32_t tok1 = tok0 + 1u;
            const float g0 = smem.red.g[0][mt][g][2u * t]           + smem.red.g[1][mt][g][2u * t]
                           + smem.red.g[2][mt][g][2u * t]           + smem.red.g[3][mt][g][2u * t];
            const float g1 = smem.red.g[0][mt][g][2u * t + 1u]      + smem.red.g[1][mt][g][2u * t + 1u]
                           + smem.red.g[2][mt][g][2u * t + 1u]      + smem.red.g[3][mt][g][2u * t + 1u];
            const float g2 = smem.red.g[0][mt][g + 8u][2u * t]      + smem.red.g[1][mt][g + 8u][2u * t]
                           + smem.red.g[2][mt][g + 8u][2u * t]      + smem.red.g[3][mt][g + 8u][2u * t];
            const float g3 = smem.red.g[0][mt][g + 8u][2u * t + 1u] + smem.red.g[1][mt][g + 8u][2u * t + 1u]
                           + smem.red.g[2][mt][g + 8u][2u * t + 1u] + smem.red.g[3][mt][g + 8u][2u * t + 1u];
            const float u0 = smem.red.u[0][mt][g][2u * t]           + smem.red.u[1][mt][g][2u * t]
                           + smem.red.u[2][mt][g][2u * t]           + smem.red.u[3][mt][g][2u * t];
            const float u1 = smem.red.u[0][mt][g][2u * t + 1u]      + smem.red.u[1][mt][g][2u * t + 1u]
                           + smem.red.u[2][mt][g][2u * t + 1u]      + smem.red.u[3][mt][g][2u * t + 1u];
            const float u2 = smem.red.u[0][mt][g + 8u][2u * t]      + smem.red.u[1][mt][g + 8u][2u * t]
                           + smem.red.u[2][mt][g + 8u][2u * t]      + smem.red.u[3][mt][g + 8u][2u * t];
            const float u3 = smem.red.u[0][mt][g + 8u][2u * t + 1u] + smem.red.u[1][mt][g + 8u][2u * t + 1u]
                           + smem.red.u[2][mt][g + 8u][2u * t + 1u] + smem.red.u[3][mt][g + 8u][2u * t + 1u];
            partials[pbase + static_cast<uint64_t>(tok0) * 32u + g]       = g0;
            partials[pbase + static_cast<uint64_t>(tok1) * 32u + g]       = g1;
            partials[pbase + static_cast<uint64_t>(tok0) * 32u + g + 8u]  = g2;
            partials[pbase + static_cast<uint64_t>(tok1) * 32u + g + 8u]  = g3;
            partials[pbase + static_cast<uint64_t>(tok0) * 32u + 16u + g]      = u0;
            partials[pbase + static_cast<uint64_t>(tok1) * 32u + 16u + g]      = u1;
            partials[pbase + static_cast<uint64_t>(tok0) * 32u + 16u + g + 8u] = u2;
            partials[pbase + static_cast<uint64_t>(tok1) * 32u + 16u + g + 8u] = u3;
        }
    }
    __syncthreads();

    if (tid == 0u) {
        __threadfence();
        const uint32_t old = atomicAdd(&flags[bid], 1u);
        smem.is_last = (old == split_k - 1u) ? 1u : 0u;
    }
    __syncthreads();

    if (smem.is_last) {
        const uint64_t bbase = static_cast<uint64_t>(bid) * split_k * slot_elems;
        const uint32_t hw    = tid >> 4;
        const uint32_t r_loc = tid & 15u;
        const uint32_t r     = r_base + r_loc;
        const float    sgn   = moe_int3_rht_sign(r, rht_seed);
        for (uint32_t tok = hw; tok < static_cast<uint32_t>(M_MAX); tok += 8u) {
            float v = 0.0f;
            if (tok < T && r < N) {
                float gt = 0.0f, ut = 0.0f;
                for (uint32_t s = 0u; s < split_k; ++s) {
                    const uint64_t off = bbase + static_cast<uint64_t>(s) * slot_elems + static_cast<uint64_t>(tok) * 32u;
                    gt += partials[off + r_loc];
                    ut += partials[off + 16u + r_loc];
                }
                v = fast_silu_f32(gt * g_gscale) * (ut * u_gscale) * sgn;
            }
            const float y = warp16_fwht_f32(v, r_loc);
            if (tok < T && r < N) d_mid_rot[static_cast<uint64_t>(tok) * N + r] = y;
        }
        __syncthreads();
        if (tid == 0u) {
            flags[bid] = 0u;
            __threadfence();
        }
    }
}

/* ============================================================================
 * 5. Fused B16-RHT -> 1-Term NVFP4 Prefill Activation Quantizers (BF16 & FP32)
 *    Produces exact QuantizedAct1TermView (x_q_hi, x_sf_1t_T, x_scale2, opt rm).
 * ============================================================================ */

template <uint32_t NT>
__global__ void __launch_bounds__(NT) k_rht16_bf16_to_nvfp4_1term(
    const __nv_bfloat16* __restrict__ X,
    uint8_t* __restrict__ X_q_hi,
    uint2* __restrict__ X_sf_1t_T,
    uint2* __restrict__ X_sf_1t_rm,
    float* __restrict__ X_scale2,
    uint32_t M,
    uint32_t K,
    uint32_t rht_seed,
    float clip_ratio = 1.0f)
{
    const uint32_t tok = blockIdx.x;
    if (tok >= M) return;
    const uint32_t tid     = threadIdx.x;
    const uint32_t n_blk16 = K >> 4;
    const uint32_t n_k128  = K >> 7;
    const uint64_t ef_pol  = l2_evict_first_policy();
    const bool     a32     = ((reinterpret_cast<uintptr_t>(X) & 31u) == 0u);

    static constexpr uint32_t NWARPS = NT >> 5;
    __shared__ float s_wmax[NWARPS];

    const __nv_bfloat16* x_row = X + static_cast<size_t>(tok) * K;
    if (n_blk16 <= NT) {
        const bool active = (tid < n_blk16);
        float v0 = 0.0f,  v1 = 0.0f,  v2 = 0.0f,  v3 = 0.0f;
        float v4 = 0.0f,  v5 = 0.0f,  v6 = 0.0f,  v7 = 0.0f;
        float v8 = 0.0f,  v9 = 0.0f,  v10 = 0.0f, v11 = 0.0f;
        float v12 = 0.0f, v13 = 0.0f, v14 = 0.0f, v15 = 0.0f;
        float bmax_hi = 0.0f;

        if (active) {
            const uint4* src = reinterpret_cast<const uint4*>(x_row + static_cast<size_t>(tid) * 16u);
            uint4 u0, u1;
            if (a32) {
                ld_evict_first_256b_u8(src, ef_pol, u0, u1);
            } else {
                u0 = ld_evict_first_u4(src, ef_pol);
                u1 = ld_evict_first_u4(src + 1, ef_pol);
            }
            v0  = bf16x2_lo_f32(u0.x); v1  = bf16x2_hi_f32(u0.x);
            v2  = bf16x2_lo_f32(u0.y); v3  = bf16x2_hi_f32(u0.y);
            v4  = bf16x2_lo_f32(u0.z); v5  = bf16x2_hi_f32(u0.z);
            v6  = bf16x2_lo_f32(u0.w); v7  = bf16x2_hi_f32(u0.w);
            v8  = bf16x2_lo_f32(u1.x); v9  = bf16x2_hi_f32(u1.x);
            v10 = bf16x2_lo_f32(u1.y); v11 = bf16x2_hi_f32(u1.y);
            v12 = bf16x2_lo_f32(u1.z); v13 = bf16x2_hi_f32(u1.z);
            v14 = bf16x2_lo_f32(u1.w); v15 = bf16x2_hi_f32(u1.w);

            rht16_inreg_f32(v0, v1, v2, v3, v4, v5, v6, v7,
                            v8, v9, v10, v11, v12, v13, v14, v15,
                            tid * 16u, rht_seed);

            bmax_hi = fmaxf(
                fmaxf(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))),
                      fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7)))),
                fmaxf(fmaxf(fmaxf(fabsf(v8), fabsf(v9)), fmaxf(fabsf(v10), fabsf(v11))),
                      fmaxf(fmaxf(fabsf(v12), fabsf(v13)), fmaxf(fabsf(v14), fabsf(v15)))));
        }

        const float wmax = warp_max(bmax_hi);
        if ((tid & 31u) == 0u) s_wmax[tid >> 5] = wmax;
        __syncthreads();
        float tok_amax = 0.0f;
        #pragma unroll
        for (uint32_t w = 0u; w < NWARPS; ++w) tok_amax = fmaxf(tok_amax, s_wmax[w]);

        const float x_scale2     = (tok_amax > 0.0f) ? (tok_amax * (1.0f / (448.0f * 6.0f))) : 1.0f;
        const float inv_xs2_div6 = (tok_amax > 0.0f) ? (448.0f * fast_rcp_f32(tok_amax)) : 0.0f;
        if (tid == 0u) X_scale2[tok] = x_scale2;

        uint8_t sf_hi = 0u;
        if (active) {
            uint2 qh;
            nv4::detail::quant_block16_1term_f32_regs(
                v0, v1, v2, v3, v4, v5, v6, v7,
                v8, v9, v10, v11, v12, v13, v14, v15,
                bmax_hi * clip_ratio, x_scale2, inv_xs2_div6, qh, sf_hi);
            const size_t q_off = static_cast<size_t>(tok) * (K >> 1) + static_cast<size_t>(tid) * 8u;
            *reinterpret_cast<uint2*>(X_q_hi + q_off) = qh;
        }

        const uint32_t hi_u = static_cast<uint32_t>(sf_hi);
        const uint32_t h01  = hi_u | (__shfl_xor_sync(0xffffffffu, hi_u, 1) << 8);
        const uint32_t h03  = h01  | (__shfl_xor_sync(0xffffffffu, h01,  2) << 16);
        const uint32_t h47  = __shfl_xor_sync(0xffffffffu, h03, 4);
        if (active && (tid & 7u) == 0u) {
            const uint32_t k128 = tid >> 3;
            const uint2 sf2 = make_uint2(h03, h47);
            if (X_sf_1t_T  != nullptr) X_sf_1t_T[static_cast<size_t>(k128) * M + tok] = sf2;
            if (X_sf_1t_rm != nullptr) X_sf_1t_rm[static_cast<size_t>(tok) * n_k128 + k128] = sf2;
        }
    } else {
        float tmax = 0.0f;
        for (uint32_t b = tid; b < n_blk16; b += NT) {
            const uint4* src = reinterpret_cast<const uint4*>(x_row + static_cast<size_t>(b) * 16u);
            const uint4 u0 = src[0], u1 = src[1];
            float v0  = bf16x2_lo_f32(u0.x), v1  = bf16x2_hi_f32(u0.x);
            float v2  = bf16x2_lo_f32(u0.y), v3  = bf16x2_hi_f32(u0.y);
            float v4  = bf16x2_lo_f32(u0.z), v5  = bf16x2_hi_f32(u0.z);
            float v6  = bf16x2_lo_f32(u0.w), v7  = bf16x2_hi_f32(u0.w);
            float v8  = bf16x2_lo_f32(u1.x), v9  = bf16x2_hi_f32(u1.x);
            float v10 = bf16x2_lo_f32(u1.y), v11 = bf16x2_hi_f32(u1.y);
            float v12 = bf16x2_lo_f32(u1.z), v13 = bf16x2_hi_f32(u1.z);
            float v14 = bf16x2_lo_f32(u1.w), v15 = bf16x2_hi_f32(u1.w);
            rht16_inreg_f32(v0, v1, v2, v3, v4, v5, v6, v7,
                            v8, v9, v10, v11, v12, v13, v14, v15,
                            b * 16u, rht_seed);
            const float bm = fmaxf(
                fmaxf(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))),
                      fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7)))),
                fmaxf(fmaxf(fmaxf(fabsf(v8), fabsf(v9)), fmaxf(fabsf(v10), fabsf(v11))),
                      fmaxf(fmaxf(fabsf(v12), fabsf(v13)), fmaxf(fabsf(v14), fabsf(v15)))));
            tmax = fmaxf(tmax, bm);
        }
        const float wmax = warp_max(tmax);
        if ((tid & 31u) == 0u) s_wmax[tid >> 5] = wmax;
        __syncthreads();
        float tok_amax = 0.0f;
        #pragma unroll
        for (uint32_t w = 0u; w < NWARPS; ++w) tok_amax = fmaxf(tok_amax, s_wmax[w]);

        const float x_scale2     = (tok_amax > 0.0f) ? (tok_amax * (1.0f / (448.0f * 6.0f))) : 1.0f;
        const float inv_xs2_div6 = (tok_amax > 0.0f) ? (448.0f * fast_rcp_f32(tok_amax)) : 0.0f;
        if (tid == 0u) X_scale2[tok] = x_scale2;

        const uint32_t n_blk16_aligned = (n_blk16 + NT - 1u) & ~(NT - 1u);
        for (uint32_t b = tid; b < n_blk16_aligned; b += NT) {
            const bool active = (b < n_blk16);
            uint8_t sf_hi = 0u;
            if (active) {
                const uint4* src = reinterpret_cast<const uint4*>(x_row + static_cast<size_t>(b) * 16u);
                const uint4 u0 = src[0], u1 = src[1];
                float v0  = bf16x2_lo_f32(u0.x), v1  = bf16x2_hi_f32(u0.x);
                float v2  = bf16x2_lo_f32(u0.y), v3  = bf16x2_hi_f32(u0.y);
                float v4  = bf16x2_lo_f32(u0.z), v5  = bf16x2_hi_f32(u0.z);
                float v6  = bf16x2_lo_f32(u0.w), v7  = bf16x2_hi_f32(u0.w);
                float v8  = bf16x2_lo_f32(u1.x), v9  = bf16x2_hi_f32(u1.x);
                float v10 = bf16x2_lo_f32(u1.y), v11 = bf16x2_hi_f32(u1.y);
                float v12 = bf16x2_lo_f32(u1.z), v13 = bf16x2_hi_f32(u1.z);
                float v14 = bf16x2_lo_f32(u1.w), v15 = bf16x2_hi_f32(u1.w);
                rht16_inreg_f32(v0, v1, v2, v3, v4, v5, v6, v7,
                                v8, v9, v10, v11, v12, v13, v14, v15,
                                b * 16u, rht_seed);
                const float bmax_hi = fmaxf(
                    fmaxf(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))),
                          fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7)))),
                    fmaxf(fmaxf(fmaxf(fabsf(v8), fabsf(v9)), fmaxf(fabsf(v10), fabsf(v11))),
                          fmaxf(fmaxf(fabsf(v12), fabsf(v13)), fmaxf(fabsf(v14), fabsf(v15)))));
                uint2 qh;
                nv4::detail::quant_block16_1term_f32_regs(
                    v0, v1, v2, v3, v4, v5, v6, v7,
                    v8, v9, v10, v11, v12, v13, v14, v15,
                    bmax_hi * clip_ratio, x_scale2, inv_xs2_div6, qh, sf_hi);
                const size_t q_off = static_cast<size_t>(tok) * (K >> 1) + static_cast<size_t>(b) * 8u;
                *reinterpret_cast<uint2*>(X_q_hi + q_off) = qh;
            }
            const uint32_t hi_u = static_cast<uint32_t>(sf_hi);
            const uint32_t h01  = hi_u | (__shfl_xor_sync(0xffffffffu, hi_u, 1) << 8);
            const uint32_t h03  = h01  | (__shfl_xor_sync(0xffffffffu, h01,  2) << 16);
            const uint32_t h47  = __shfl_xor_sync(0xffffffffu, h03, 4);
            if (active && (tid & 7u) == 0u) {
                const uint32_t k128 = b >> 3;
                const uint2 sf2 = make_uint2(h03, h47);
                if (X_sf_1t_T  != nullptr) X_sf_1t_T[static_cast<size_t>(k128) * M + tok] = sf2;
                if (X_sf_1t_rm != nullptr) X_sf_1t_rm[static_cast<size_t>(tok) * n_k128 + k128] = sf2;
            }
        }
    }
}

template <uint32_t NT>
__global__ void __launch_bounds__(NT) k_rht16_f32_to_nvfp4_1term(
    const float* __restrict__ X,
    uint8_t* __restrict__ X_q_hi,
    uint2* __restrict__ X_sf_1t_T,
    uint2* __restrict__ X_sf_1t_rm,
    float* __restrict__ X_scale2,
    uint32_t M,
    uint32_t K,
    uint32_t rht_seed,
    float clip_ratio = 1.0f)
{
    const uint32_t tok = blockIdx.x;
    if (tok >= M) return;
    const uint32_t tid     = threadIdx.x;
    const uint32_t n_blk16 = K >> 4;
    const uint32_t n_k128  = K >> 7;
    const uint64_t ef_pol  = l2_evict_first_policy();
    const bool     a32     = ((reinterpret_cast<uintptr_t>(X) & 31u) == 0u);

    static constexpr uint32_t NWARPS = NT >> 5;
    __shared__ float s_wmax[NWARPS];

    const float* x_row = X + static_cast<size_t>(tok) * K;
    if (n_blk16 <= NT) {
        const bool active = (tid < n_blk16);
        float v0 = 0.0f,  v1 = 0.0f,  v2 = 0.0f,  v3 = 0.0f;
        float v4 = 0.0f,  v5 = 0.0f,  v6 = 0.0f,  v7 = 0.0f;
        float v8 = 0.0f,  v9 = 0.0f,  v10 = 0.0f, v11 = 0.0f;
        float v12 = 0.0f, v13 = 0.0f, v14 = 0.0f, v15 = 0.0f;
        float bmax_hi = 0.0f;

        if (active) {
            const float* src = x_row + static_cast<size_t>(tid) * 16u;
            uint4 u0, u1, u2, u3;
            if (a32) {
                ld_evict_first_256b_u8(src,      ef_pol, u0, u1);
                ld_evict_first_256b_u8(src + 8u, ef_pol, u2, u3);
            } else {
                u0 = ld_evict_first_u4(src +  0u, ef_pol);
                u1 = ld_evict_first_u4(src +  4u, ef_pol);
                u2 = ld_evict_first_u4(src +  8u, ef_pol);
                u3 = ld_evict_first_u4(src + 12u, ef_pol);
            }
            v0  = __uint_as_float(u0.x); v1  = __uint_as_float(u0.y);
            v2  = __uint_as_float(u0.z); v3  = __uint_as_float(u0.w);
            v4  = __uint_as_float(u1.x); v5  = __uint_as_float(u1.y);
            v6  = __uint_as_float(u1.z); v7  = __uint_as_float(u1.w);
            v8  = __uint_as_float(u2.x); v9  = __uint_as_float(u2.y);
            v10 = __uint_as_float(u2.z); v11 = __uint_as_float(u2.w);
            v12 = __uint_as_float(u3.x); v13 = __uint_as_float(u3.y);
            v14 = __uint_as_float(u3.z); v15 = __uint_as_float(u3.w);

            rht16_inreg_f32(v0, v1, v2, v3, v4, v5, v6, v7,
                            v8, v9, v10, v11, v12, v13, v14, v15,
                            tid * 16u, rht_seed);

            bmax_hi = fmaxf(
                fmaxf(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))),
                      fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7)))),
                fmaxf(fmaxf(fmaxf(fabsf(v8), fabsf(v9)), fmaxf(fabsf(v10), fabsf(v11))),
                      fmaxf(fmaxf(fabsf(v12), fabsf(v13)), fmaxf(fabsf(v14), fabsf(v15)))));
        }

        const float wmax = warp_max(bmax_hi);
        if ((tid & 31u) == 0u) s_wmax[tid >> 5] = wmax;
        __syncthreads();
        float tok_amax = 0.0f;
        #pragma unroll
        for (uint32_t w = 0u; w < NWARPS; ++w) tok_amax = fmaxf(tok_amax, s_wmax[w]);

        const float x_scale2     = (tok_amax > 0.0f) ? (tok_amax * (1.0f / (448.0f * 6.0f))) : 1.0f;
        const float inv_xs2_div6 = (tok_amax > 0.0f) ? (448.0f * fast_rcp_f32(tok_amax)) : 0.0f;
        if (tid == 0u) X_scale2[tok] = x_scale2;

        uint8_t sf_hi = 0u;
        if (active) {
            uint2 qh;
            nv4::detail::quant_block16_1term_f32_regs(
                v0, v1, v2, v3, v4, v5, v6, v7,
                v8, v9, v10, v11, v12, v13, v14, v15,
                bmax_hi * clip_ratio, x_scale2, inv_xs2_div6, qh, sf_hi);
            const size_t q_off = static_cast<size_t>(tok) * (K >> 1) + static_cast<size_t>(tid) * 8u;
            *reinterpret_cast<uint2*>(X_q_hi + q_off) = qh;
        }

        const uint32_t hi_u = static_cast<uint32_t>(sf_hi);
        const uint32_t h01  = hi_u | (__shfl_xor_sync(0xffffffffu, hi_u, 1) << 8);
        const uint32_t h03  = h01  | (__shfl_xor_sync(0xffffffffu, h01,  2) << 16);
        const uint32_t h47  = __shfl_xor_sync(0xffffffffu, h03, 4);
        if (active && (tid & 7u) == 0u) {
            const uint32_t k128 = tid >> 3;
            const uint2 sf2 = make_uint2(h03, h47);
            if (X_sf_1t_T  != nullptr) X_sf_1t_T[static_cast<size_t>(k128) * M + tok] = sf2;
            if (X_sf_1t_rm != nullptr) X_sf_1t_rm[static_cast<size_t>(tok) * n_k128 + k128] = sf2;
        }
    } else {
        float tmax = 0.0f;
        for (uint32_t b = tid; b < n_blk16; b += NT) {
            const float4* src = reinterpret_cast<const float4*>(x_row + static_cast<size_t>(b) * 16u);
            const float4 f0 = src[0], f1 = src[1], f2 = src[2], f3 = src[3];
            float v0  = f0.x, v1  = f0.y, v2  = f0.z, v3  = f0.w;
            float v4  = f1.x, v5  = f1.y, v6  = f1.z, v7  = f1.w;
            float v8  = f2.x, v9  = f2.y, v10 = f2.z, v11 = f2.w;
            float v12 = f3.x, v13 = f3.y, v14 = f3.z, v15 = f3.w;
            rht16_inreg_f32(v0, v1, v2, v3, v4, v5, v6, v7,
                            v8, v9, v10, v11, v12, v13, v14, v15,
                            b * 16u, rht_seed);
            const float bm = fmaxf(
                fmaxf(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))),
                      fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7)))),
                fmaxf(fmaxf(fmaxf(fabsf(v8), fabsf(v9)), fmaxf(fabsf(v10), fabsf(v11))),
                      fmaxf(fmaxf(fabsf(v12), fabsf(v13)), fmaxf(fabsf(v14), fabsf(v15)))));
            tmax = fmaxf(tmax, bm);
        }
        const float wmax = warp_max(tmax);
        if ((tid & 31u) == 0u) s_wmax[tid >> 5] = wmax;
        __syncthreads();
        float tok_amax = 0.0f;
        #pragma unroll
        for (uint32_t w = 0u; w < NWARPS; ++w) tok_amax = fmaxf(tok_amax, s_wmax[w]);

        const float x_scale2     = (tok_amax > 0.0f) ? (tok_amax * (1.0f / (448.0f * 6.0f))) : 1.0f;
        const float inv_xs2_div6 = (tok_amax > 0.0f) ? (448.0f * fast_rcp_f32(tok_amax)) : 0.0f;
        if (tid == 0u) X_scale2[tok] = x_scale2;

        const uint32_t n_blk16_aligned = (n_blk16 + NT - 1u) & ~(NT - 1u);
        for (uint32_t b = tid; b < n_blk16_aligned; b += NT) {
            const bool active = (b < n_blk16);
            uint8_t sf_hi = 0u;
            if (active) {
                const float4* src = reinterpret_cast<const float4*>(x_row + static_cast<size_t>(b) * 16u);
                const float4 f0 = src[0], f1 = src[1], f2 = src[2], f3 = src[3];
                float v0  = f0.x, v1  = f0.y, v2  = f0.z, v3  = f0.w;
                float v4  = f1.x, v5  = f1.y, v6  = f1.z, v7  = f1.w;
                float v8  = f2.x, v9  = f2.y, v10 = f2.z, v11 = f2.w;
                float v12 = f3.x, v13 = f3.y, v14 = f3.z, v15 = f3.w;
                rht16_inreg_f32(v0, v1, v2, v3, v4, v5, v6, v7,
                                v8, v9, v10, v11, v12, v13, v14, v15,
                                b * 16u, rht_seed);
                const float bmax_hi = fmaxf(
                    fmaxf(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))),
                          fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7)))),
                    fmaxf(fmaxf(fmaxf(fabsf(v8), fabsf(v9)), fmaxf(fabsf(v10), fabsf(v11))),
                          fmaxf(fmaxf(fabsf(v12), fabsf(v13)), fmaxf(fabsf(v14), fabsf(v15)))));
                uint2 qh;
                nv4::detail::quant_block16_1term_f32_regs(
                    v0, v1, v2, v3, v4, v5, v6, v7,
                    v8, v9, v10, v11, v12, v13, v14, v15,
                    bmax_hi * clip_ratio, x_scale2, inv_xs2_div6, qh, sf_hi);
                const size_t q_off = static_cast<size_t>(tok) * (K >> 1) + static_cast<size_t>(b) * 8u;
                *reinterpret_cast<uint2*>(X_q_hi + q_off) = qh;
            }
            const uint32_t hi_u = static_cast<uint32_t>(sf_hi);
            const uint32_t h01  = hi_u | (__shfl_xor_sync(0xffffffffu, hi_u, 1) << 8);
            const uint32_t h03  = h01  | (__shfl_xor_sync(0xffffffffu, h01,  2) << 16);
            const uint32_t h47  = __shfl_xor_sync(0xffffffffu, h03, 4);
            if (active && (tid & 7u) == 0u) {
                const uint32_t k128 = b >> 3;
                const uint2 sf2 = make_uint2(h03, h47);
                if (X_sf_1t_T  != nullptr) X_sf_1t_T[static_cast<size_t>(k128) * M + tok] = sf2;
                if (X_sf_1t_rm != nullptr) X_sf_1t_rm[static_cast<size_t>(tok) * n_k128 + k128] = sf2;
            }
        }
    }
}

/* Fused 1-pass FP16 -> B16-RHT -> 1-Term NVFP4 Prefill Activation Quantizer (QSA o_proj: K=4096). */
template <uint32_t NT>
__global__ void __launch_bounds__(NT) k_rht16_f16_to_nvfp4_1term(
    const __half* __restrict__ X,
    uint8_t* __restrict__ X_q_hi,
    uint2* __restrict__ X_sf_1t_T,
    uint2* __restrict__ X_sf_1t_rm,
    float* __restrict__ X_scale2,
    uint32_t M,
    uint32_t K,
    uint32_t rht_seed,
    float clip_ratio = 1.0f)
{
    const uint32_t tok = blockIdx.x;
    if (tok >= M) return;
    const uint32_t tid     = threadIdx.x;
    const uint32_t n_blk16 = K >> 4;
    const uint32_t n_k128  = K >> 7;
    const uint64_t ef_pol  = l2_evict_first_policy();
    const bool     a32     = ((reinterpret_cast<uintptr_t>(X) & 31u) == 0u);

    static constexpr uint32_t NWARPS = NT >> 5;
    __shared__ float s_wmax[NWARPS];

    const __half* x_row = X + static_cast<size_t>(tok) * K;
    if (n_blk16 <= NT) {
        const bool active = (tid < n_blk16);
        float v0 = 0.0f,  v1 = 0.0f,  v2 = 0.0f,  v3 = 0.0f;
        float v4 = 0.0f,  v5 = 0.0f,  v6 = 0.0f,  v7 = 0.0f;
        float v8 = 0.0f,  v9 = 0.0f,  v10 = 0.0f, v11 = 0.0f;
        float v12 = 0.0f, v13 = 0.0f, v14 = 0.0f, v15 = 0.0f;
        float bmax_hi = 0.0f;

        if (active) {
            const uint4* src = reinterpret_cast<const uint4*>(x_row + static_cast<size_t>(tid) * 16u);
            uint4 u0, u1;
            if (a32) {
                ld_evict_first_256b_u8(src, ef_pol, u0, u1);
            } else {
                u0 = ld_evict_first_u4(src, ef_pol);
                u1 = ld_evict_first_u4(src + 1, ef_pol);
            }
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&u0.x));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&u0.y));
            const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&u0.z));
            const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&u0.w));
            const float2 f4 = __half22float2(*reinterpret_cast<const __half2*>(&u1.x));
            const float2 f5 = __half22float2(*reinterpret_cast<const __half2*>(&u1.y));
            const float2 f6 = __half22float2(*reinterpret_cast<const __half2*>(&u1.z));
            const float2 f7 = __half22float2(*reinterpret_cast<const __half2*>(&u1.w));
            v0  = f0.x; v1  = f0.y; v2  = f1.x; v3  = f1.y;
            v4  = f2.x; v5  = f2.y; v6  = f3.x; v7  = f3.y;
            v8  = f4.x; v9  = f4.y; v10 = f5.x; v11 = f5.y;
            v12 = f6.x; v13 = f6.y; v14 = f7.x; v15 = f7.y;

            rht16_inreg_f32(v0, v1, v2, v3, v4, v5, v6, v7,
                            v8, v9, v10, v11, v12, v13, v14, v15,
                            tid * 16u, rht_seed);

            bmax_hi = fmaxf(
                fmaxf(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))),
                      fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7)))),
                fmaxf(fmaxf(fmaxf(fabsf(v8), fabsf(v9)), fmaxf(fabsf(v10), fabsf(v11))),
                      fmaxf(fmaxf(fabsf(v12), fabsf(v13)), fmaxf(fabsf(v14), fabsf(v15)))));
        }

        const float wmax = warp_max(bmax_hi);
        if ((tid & 31u) == 0u) s_wmax[tid >> 5] = wmax;
        __syncthreads();
        float tok_amax = 0.0f;
        #pragma unroll
        for (uint32_t w = 0u; w < NWARPS; ++w) tok_amax = fmaxf(tok_amax, s_wmax[w]);

        const float x_scale2     = (tok_amax > 0.0f) ? (tok_amax * (1.0f / (448.0f * 6.0f))) : 1.0f;
        const float inv_xs2_div6 = (tok_amax > 0.0f) ? (448.0f * fast_rcp_f32(tok_amax)) : 0.0f;
        if (tid == 0u) X_scale2[tok] = x_scale2;

        uint8_t sf_hi = 0u;
        if (active) {
            uint2 qh;
            nv4::detail::quant_block16_1term_f32_regs(
                v0, v1, v2, v3, v4, v5, v6, v7,
                v8, v9, v10, v11, v12, v13, v14, v15,
                bmax_hi * clip_ratio, x_scale2, inv_xs2_div6, qh, sf_hi);
            const size_t q_off = static_cast<size_t>(tok) * (K >> 1) + static_cast<size_t>(tid) * 8u;
            *reinterpret_cast<uint2*>(X_q_hi + q_off) = qh;
        }

        const uint32_t hi_u = static_cast<uint32_t>(sf_hi);
        const uint32_t h01  = hi_u | (__shfl_xor_sync(0xffffffffu, hi_u, 1) << 8);
        const uint32_t h03  = h01  | (__shfl_xor_sync(0xffffffffu, h01,  2) << 16);
        const uint32_t h47  = __shfl_xor_sync(0xffffffffu, h03, 4);
        if (active && (tid & 7u) == 0u) {
            const uint32_t k128 = tid >> 3;
            const uint2 sf2 = make_uint2(h03, h47);
            if (X_sf_1t_T  != nullptr) X_sf_1t_T[static_cast<size_t>(k128) * M + tok] = sf2;
            if (X_sf_1t_rm != nullptr) X_sf_1t_rm[static_cast<size_t>(tok) * n_k128 + k128] = sf2;
        }
    } else {
        float tmax = 0.0f;
        for (uint32_t b = tid; b < n_blk16; b += NT) {
            const uint4* src = reinterpret_cast<const uint4*>(x_row + static_cast<size_t>(b) * 16u);
            const uint4 u0 = src[0], u1 = src[1];
            const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&u0.x));
            const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&u0.y));
            const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&u0.z));
            const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&u0.w));
            const float2 f4 = __half22float2(*reinterpret_cast<const __half2*>(&u1.x));
            const float2 f5 = __half22float2(*reinterpret_cast<const __half2*>(&u1.y));
            const float2 f6 = __half22float2(*reinterpret_cast<const __half2*>(&u1.z));
            const float2 f7 = __half22float2(*reinterpret_cast<const __half2*>(&u1.w));
            float v0  = f0.x, v1  = f0.y, v2  = f1.x, v3  = f1.y;
            float v4  = f2.x, v5  = f2.y, v6  = f3.x, v7  = f3.y;
            float v8  = f4.x, v9  = f4.y, v10 = f5.x, v11 = f5.y;
            float v12 = f6.x, v13 = f6.y, v14 = f7.x, v15 = f7.y;
            rht16_inreg_f32(v0, v1, v2, v3, v4, v5, v6, v7,
                            v8, v9, v10, v11, v12, v13, v14, v15,
                            b * 16u, rht_seed);
            const float bm = fmaxf(
                fmaxf(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))),
                      fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7)))),
                fmaxf(fmaxf(fmaxf(fabsf(v8), fabsf(v9)), fmaxf(fabsf(v10), fabsf(v11))),
                      fmaxf(fmaxf(fabsf(v12), fabsf(v13)), fmaxf(fabsf(v14), fabsf(v15)))));
            tmax = fmaxf(tmax, bm);
        }
        const float wmax = warp_max(tmax);
        if ((tid & 31u) == 0u) s_wmax[tid >> 5] = wmax;
        __syncthreads();
        float tok_amax = 0.0f;
        #pragma unroll
        for (uint32_t w = 0u; w < NWARPS; ++w) tok_amax = fmaxf(tok_amax, s_wmax[w]);

        const float x_scale2     = (tok_amax > 0.0f) ? (tok_amax * (1.0f / (448.0f * 6.0f))) : 1.0f;
        const float inv_xs2_div6 = (tok_amax > 0.0f) ? (448.0f * fast_rcp_f32(tok_amax)) : 0.0f;
        if (tid == 0u) X_scale2[tok] = x_scale2;

        const uint32_t n_blk16_aligned = (n_blk16 + NT - 1u) & ~(NT - 1u);
        for (uint32_t b = tid; b < n_blk16_aligned; b += NT) {
            const bool active = (b < n_blk16);
            uint8_t sf_hi = 0u;
            if (active) {
                const uint4* src = reinterpret_cast<const uint4*>(x_row + static_cast<size_t>(b) * 16u);
                const uint4 u0 = src[0], u1 = src[1];
                const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&u0.x));
                const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&u0.y));
                const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&u0.z));
                const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&u0.w));
                const float2 f4 = __half22float2(*reinterpret_cast<const __half2*>(&u1.x));
                const float2 f5 = __half22float2(*reinterpret_cast<const __half2*>(&u1.y));
                const float2 f6 = __half22float2(*reinterpret_cast<const __half2*>(&u1.z));
                const float2 f7 = __half22float2(*reinterpret_cast<const __half2*>(&u1.w));
                float v0  = f0.x, v1  = f0.y, v2  = f1.x, v3  = f1.y;
                float v4  = f2.x, v5  = f2.y, v6  = f3.x, v7  = f3.y;
                float v8  = f4.x, v9  = f4.y, v10 = f5.x, v11 = f5.y;
                float v12 = f6.x, v13 = f6.y, v14 = f7.x, v15 = f7.y;
                rht16_inreg_f32(v0, v1, v2, v3, v4, v5, v6, v7,
                                v8, v9, v10, v11, v12, v13, v14, v15,
                                b * 16u, rht_seed);
                const float bmax_hi = fmaxf(
                    fmaxf(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))),
                          fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7)))),
                    fmaxf(fmaxf(fmaxf(fabsf(v8), fabsf(v9)), fmaxf(fabsf(v10), fabsf(v11))),
                          fmaxf(fmaxf(fabsf(v12), fabsf(v13)), fmaxf(fabsf(v14), fabsf(v15)))));
                uint2 qh;
                nv4::detail::quant_block16_1term_f32_regs(
                    v0, v1, v2, v3, v4, v5, v6, v7,
                    v8, v9, v10, v11, v12, v13, v14, v15,
                    bmax_hi * clip_ratio, x_scale2, inv_xs2_div6, qh, sf_hi);
                const size_t q_off = static_cast<size_t>(tok) * (K >> 1) + static_cast<size_t>(b) * 8u;
                *reinterpret_cast<uint2*>(X_q_hi + q_off) = qh;
            }
            const uint32_t hi_u = static_cast<uint32_t>(sf_hi);
            const uint32_t h01  = hi_u | (__shfl_xor_sync(0xffffffffu, hi_u, 1) << 8);
            const uint32_t h03  = h01  | (__shfl_xor_sync(0xffffffffu, h01,  2) << 16);
            const uint32_t h47  = __shfl_xor_sync(0xffffffffu, h03, 4);
            if (active && (tid & 7u) == 0u) {
                const uint32_t k128 = b >> 3;
                const uint2 sf2 = make_uint2(h03, h47);
                if (X_sf_1t_T  != nullptr) X_sf_1t_T[static_cast<size_t>(k128) * M + tok] = sf2;
                if (X_sf_1t_rm != nullptr) X_sf_1t_rm[static_cast<size_t>(tok) * n_k128 + k128] = sf2;
            }
        }
    }
}

__device__ __forceinline__ uint16_t rht_f32x4_to_e2m1x4(
    float v0, float v1, float v2, float v3)
{
    uint16_t out;
    asm("{\n\t"
        ".reg .b8 b0, b1;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n\t"
        "mov.b16 %0, {b0, b1};\n\t"
        "}"
        : "=h"(out)
        : "f"(v0), "f"(v1), "f"(v2), "f"(v3));
    return out;
}

/* Exact 4-lane warp B16-RHT on float4 (each group of 4 lanes holds 16 contiguous elements):
 * bit-exact match to rht16_inreg_f32 with zero SMEM! */
__device__ __forceinline__ void rht16_lane4_f32x4(
    float4& v, uint32_t k0, uint32_t lane, uint32_t seed)
{
    v.x *= moe_int3_rht_sign(k0 + 0u, seed);
    v.y *= moe_int3_rht_sign(k0 + 1u, seed);
    v.z *= moe_int3_rht_sign(k0 + 2u, seed);
    v.w *= moe_int3_rht_sign(k0 + 3u, seed);
    /* Stride 1 & 2 in registers */
    rht_bfly(v.x, v.y);
    rht_bfly(v.z, v.w);
    rht_bfly(v.x, v.z);
    rht_bfly(v.y, v.w);
    /* Stride 4 across lane ^ 1 */
    const bool s1 = (lane & 1u) != 0u;
    {
        const float ox = __shfl_xor_sync(0xffffffffu, v.x, 1);
        const float oy = __shfl_xor_sync(0xffffffffu, v.y, 1);
        const float oz = __shfl_xor_sync(0xffffffffu, v.z, 1);
        const float ow = __shfl_xor_sync(0xffffffffu, v.w, 1);
        v.x = s1 ? (ox - v.x) : (v.x + ox);
        v.y = s1 ? (oy - v.y) : (v.y + oy);
        v.z = s1 ? (oz - v.z) : (v.z + oz);
        v.w = s1 ? (ow - v.w) : (v.w + ow);
    }
    /* Stride 8 across lane ^ 2 */
    const bool s2 = (lane & 2u) != 0u;
    {
        const float ox = __shfl_xor_sync(0xffffffffu, v.x, 2);
        const float oy = __shfl_xor_sync(0xffffffffu, v.y, 2);
        const float oz = __shfl_xor_sync(0xffffffffu, v.z, 2);
        const float ow = __shfl_xor_sync(0xffffffffu, v.w, 2);
        v.x = (s2 ? (ox - v.x) : (v.x + ox)) * 0.25f;
        v.y = (s2 ? (oy - v.y) : (v.y + oy)) * 0.25f;
        v.z = (s2 ? (oz - v.z) : (v.z + oz)) * 0.25f;
        v.w = (s2 ? (ow - v.w) : (v.w + ow)) * 0.25f;
    }
}

/* Fused 1-pass GDN Out-RMSNorm + Z-Gate + B16-RHT -> 1-Term NVFP4 Quantizer (Hv=32, Dl=128 -> K=4096).
 * Each warp owns 4 heads (= 4 k128 slabs); each 4-lane group owns 1 exact RHT-16 & NVFP4 block-16.
 * Zero BF16 bounce, zero x_q_lo, half SF traffic, inline L2 discard of consumed lin_o & z_raw! */
template <bool Z_IS_BF16, bool O_IS_F16, bool IS_STRIP>
__global__ void __launch_bounds__(256, 2) k_gdn_out_norm_gate_rht16_nvfp4_1term(
    uint8_t* __restrict__ X_q_hi,
    uint2* __restrict__ X_sf_1t_T,
    float* __restrict__ X_scale2,
    const void* __restrict__ lin_o,
    const void* __restrict__ z_raw,
    const float* __restrict__ z_wscales,
    const float* __restrict__ z_xscales,
    const float* __restrict__ norm_w,
    uint32_t dst_t0,
    uint32_t st_T,
    uint32_t M_total,
    float eps,
    uint32_t rht_seed,
    float clip_ratio = 1.0f)
{
    const uint32_t lt = blockIdx.x;
    if (lt >= st_T) return;
    const uint32_t gt     = dst_t0 + lt;
    const uint32_t tid    = threadIdx.x;
    const uint32_t warp   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const float    zxs    = (z_wscales && z_xscales) ? z_xscales[gt] : 1.0f;
    const float4   nw     = reinterpret_cast<const float4*>(norm_w)[lane];
    const uint64_t ef_pol = l2_evict_first_policy();

    float4 v[4];
    float mx = 0.0f;
    #pragma unroll
    for (uint32_t hi = 0u; hi < 4u; ++hi) {
        const uint32_t h      = warp * 4u + hi;
        const uint64_t off4_o = (static_cast<uint64_t>(IS_STRIP ? lt : gt) * 32u + h) * 32ull + lane;
        const uint64_t off4_z = (static_cast<uint64_t>(gt) * 32u + h) * 32ull + lane;
        float4 ov;
        if constexpr (O_IS_F16) {
            const uint2 ob = reinterpret_cast<const uint2*>(lin_o)[off4_o];
            const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&ob.x));
            const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&ob.y));
            ov = make_float4(a.x, a.y, b.x, b.y);
        } else {
            ov = reinterpret_cast<const float4*>(lin_o)[off4_o];
        }
        const float ss = warp_sum(fmaf(ov.x, ov.x, fmaf(ov.y, ov.y, fmaf(ov.z, ov.z, ov.w * ov.w))));
        const float r  = rsqrtf(ss * (1.0f / 128.0f) + eps);
        float4 zv;
        if constexpr (Z_IS_BF16) {
            const uint2 zb = ld_evict_first_u2(reinterpret_cast<const uint2*>(z_raw) + off4_z, ef_pol);
            zv = make_float4(bf16x2_lo_f32(zb.x), bf16x2_hi_f32(zb.x), bf16x2_lo_f32(zb.y), bf16x2_hi_f32(zb.y));
        } else {
            const uint4 zu = ld_evict_first_u4(reinterpret_cast<const uint4*>(z_raw) + off4_z, ef_pol);
            zv = make_float4(__uint_as_float(zu.x), __uint_as_float(zu.y), __uint_as_float(zu.z), __uint_as_float(zu.w));
        }
        if (z_wscales != nullptr) {
            const float4 ws = reinterpret_cast<const float4*>(z_wscales)[static_cast<uint64_t>(h) * 32ull + lane];
            zv = make_float4(zv.x * ws.x * zxs, zv.y * ws.y * zxs, zv.z * ws.z * zxs, zv.w * ws.w * zxs);
        }
        v[hi] = make_float4(
            ov.x * r * nw.x * fast_sigmoid_f32(zv.x),
            ov.y * r * nw.y * fast_sigmoid_f32(zv.y),
            ov.z * r * nw.z * fast_sigmoid_f32(zv.z),
            ov.w * r * nw.w * fast_sigmoid_f32(zv.w));
        rht16_lane4_f32x4(v[hi], h * 128u + lane * 4u, lane, rht_seed);
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v[hi].x), fabsf(v[hi].y)), fmaxf(fabsf(v[hi].z), fabsf(v[hi].w))));
    }

    const float wmax = warp_max(mx);
    __shared__ float s_wmax[8];
    if (lane == 0u) s_wmax[warp] = wmax;
    __syncthreads();

    if constexpr (O_IS_F16) {
        if (tid < 64u) {
            const uint64_t o_tok = static_cast<uint64_t>(IS_STRIP ? lt : gt);
            if ((reinterpret_cast<uintptr_t>(lin_o) & 127u) == 0u) {
                l2_discard_128b(reinterpret_cast<const uint8_t*>(lin_o) + o_tok * 8192ull + static_cast<uint64_t>(tid) * 128ull);
            }
            if constexpr (Z_IS_BF16) {
                if ((reinterpret_cast<uintptr_t>(z_raw) & 127u) == 0u) {
                    l2_discard_128b(reinterpret_cast<const uint8_t*>(z_raw) + static_cast<uint64_t>(gt) * 8192ull + static_cast<uint64_t>(tid) * 128ull);
                }
            }
        }
        if constexpr (!Z_IS_BF16) {
            if (tid < 128u && (reinterpret_cast<uintptr_t>(z_raw) & 127u) == 0u) {
                l2_discard_128b(reinterpret_cast<const uint8_t*>(z_raw) + static_cast<uint64_t>(gt) * 16384ull + static_cast<uint64_t>(tid) * 128ull);
            }
        }
    }

    float tok_amax = 0.0f;
    #pragma unroll
    for (uint32_t w = 0u; w < 8u; ++w) tok_amax = fmaxf(tok_amax, s_wmax[w]);

    const float x_scale2     = (tok_amax > 0.0f) ? (tok_amax * (1.0f / (448.0f * 6.0f))) : 1.0f;
    const float inv_xs2_div6 = (tok_amax > 0.0f) ? (448.0f * fast_rcp_f32(tok_amax)) : 0.0f;
    if (tid == 0u) X_scale2[gt] = x_scale2;

    const size_t row_q_base = static_cast<size_t>(gt) * 2048u;
    #pragma unroll
    for (uint32_t hi = 0u; hi < 4u; ++hi) {
        const uint32_t h = warp * 4u + hi;
        float bmax_hi = fmaxf(fmaxf(fabsf(v[hi].x), fabsf(v[hi].y)), fmaxf(fabsf(v[hi].z), fabsf(v[hi].w)));
        bmax_hi = fmaxf(bmax_hi, __shfl_xor_sync(0xffffffffu, bmax_hi, 1));
        bmax_hi = fmaxf(bmax_hi, __shfl_xor_sync(0xffffffffu, bmax_hi, 2));

        uint8_t  sf_hi = 0u;
        uint16_t qh16  = 0u;
        if (bmax_hi > 0.0f) {
            sf_hi = nv4::detail::f32_to_ue4m3_fast((bmax_hi * clip_ratio) * inv_xs2_div6);
            if (sf_hi == 0u) sf_hi = 1u;
            const float eff_s = e4m3_to_f32(sf_hi) * x_scale2;
            const float inv_s = fast_rcp_f32(eff_s);
            qh16 = rht_f32x4_to_e2m1x4(v[hi].x * inv_s, v[hi].y * inv_s, v[hi].z * inv_s, v[hi].w * inv_s);
        }

        const uint32_t qh32 = static_cast<uint32_t>(qh16) | (__shfl_xor_sync(0xffffffffu, static_cast<uint32_t>(qh16), 1) << 16);
        if ((lane & 1u) == 0u) {
            const size_t q_off = row_q_base + static_cast<size_t>(h) * 64u + static_cast<size_t>(lane >> 1) * 4u;
            *reinterpret_cast<uint32_t*>(X_q_hi + q_off) = qh32;
        }

        const uint32_t hi_u = static_cast<uint32_t>(sf_hi);
        const uint32_t h01  = hi_u | (__shfl_xor_sync(0xffffffffu, hi_u,  4) << 8);
        const uint32_t h03  = h01  | (__shfl_xor_sync(0xffffffffu, h01,   8) << 16);
        const uint32_t h47  = __shfl_xor_sync(0xffffffffu, h03, 16);
        if (lane == 0u) {
            X_sf_1t_T[static_cast<size_t>(h) * M_total + gt] = make_uint2(h03, h47);
        }
    }
}

/* Fused 1-pass BF16 SwiGLU(gate, up) + B16-RHT -> 1-Term NVFP4 Quantizer (shared_down: K=512).
 * 4 warps/CTA, 1 warp per token (32 lanes x 16 elems = 512 elems -> 100% register-resident, zero SMEM!). */
__global__ void __launch_bounds__(128) k_swiglu_rht16_nvfp4_1term_bf16_k512(
    const __nv_bfloat16* __restrict__ d_gate,
    const __nv_bfloat16* __restrict__ d_up,
    uint8_t* __restrict__ X_q_hi,
    uint2* __restrict__ X_sf_1t_T,
    float* __restrict__ X_scale2,
    uint32_t M,
    uint32_t rht_seed,
    bool discard_inputs_l2,
    float clip_ratio = 1.0f)
{
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t tok  = blockIdx.x * 4u + warp;
    if (tok >= M) return;

    const uint64_t ef_pol = l2_evict_first_policy();
    const uint4* g_src = reinterpret_cast<const uint4*>(d_gate + static_cast<size_t>(tok) * 512u + static_cast<size_t>(lane) * 16u);
    const uint4* u_src = reinterpret_cast<const uint4*>(d_up   + static_cast<size_t>(tok) * 512u + static_cast<size_t>(lane) * 16u);
    uint4 g0, g1, u0, u1;
    ld_evict_first_256b_u8(g_src, ef_pol, g0, g1);
    ld_evict_first_256b_u8(u_src, ef_pol, u0, u1);

    float v0  = fast_silu_f32(bf16x2_lo_f32(g0.x)) * bf16x2_lo_f32(u0.x);
    float v1  = fast_silu_f32(bf16x2_hi_f32(g0.x)) * bf16x2_hi_f32(u0.x);
    float v2  = fast_silu_f32(bf16x2_lo_f32(g0.y)) * bf16x2_lo_f32(u0.y);
    float v3  = fast_silu_f32(bf16x2_hi_f32(g0.y)) * bf16x2_hi_f32(u0.y);
    float v4  = fast_silu_f32(bf16x2_lo_f32(g0.z)) * bf16x2_lo_f32(u0.z);
    float v5  = fast_silu_f32(bf16x2_hi_f32(g0.z)) * bf16x2_hi_f32(u0.z);
    float v6  = fast_silu_f32(bf16x2_lo_f32(g0.w)) * bf16x2_lo_f32(u0.w);
    float v7  = fast_silu_f32(bf16x2_hi_f32(g0.w)) * bf16x2_hi_f32(u0.w);
    float v8  = fast_silu_f32(bf16x2_lo_f32(g1.x)) * bf16x2_lo_f32(u1.x);
    float v9  = fast_silu_f32(bf16x2_hi_f32(g1.x)) * bf16x2_hi_f32(u1.x);
    float v10 = fast_silu_f32(bf16x2_lo_f32(g1.y)) * bf16x2_lo_f32(u1.y);
    float v11 = fast_silu_f32(bf16x2_hi_f32(g1.y)) * bf16x2_hi_f32(u1.y);
    float v12 = fast_silu_f32(bf16x2_lo_f32(g1.z)) * bf16x2_lo_f32(u1.z);
    float v13 = fast_silu_f32(bf16x2_hi_f32(g1.z)) * bf16x2_hi_f32(u1.z);
    float v14 = fast_silu_f32(bf16x2_lo_f32(g1.w)) * bf16x2_lo_f32(u1.w);
    float v15 = fast_silu_f32(bf16x2_hi_f32(g1.w)) * bf16x2_hi_f32(u1.w);

    if (discard_inputs_l2) {
        __syncwarp();
        if (lane < 8u) {
            if ((reinterpret_cast<uintptr_t>(d_gate) & 127u) == 0u) {
                l2_discard_128b(reinterpret_cast<const uint8_t*>(d_gate) + static_cast<uint64_t>(tok) * 1024ull + static_cast<uint64_t>(lane) * 128ull);
            }
            if ((reinterpret_cast<uintptr_t>(d_up) & 127u) == 0u) {
                l2_discard_128b(reinterpret_cast<const uint8_t*>(d_up) + static_cast<uint64_t>(tok) * 1024ull + static_cast<uint64_t>(lane) * 128ull);
            }
        }
    }

    rht16_inreg_f32(v0, v1, v2, v3, v4, v5, v6, v7,
                    v8, v9, v10, v11, v12, v13, v14, v15,
                    lane * 16u, rht_seed);

    const float bmax_hi = fmaxf(
        fmaxf(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))),
              fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7)))),
        fmaxf(fmaxf(fmaxf(fabsf(v8), fabsf(v9)), fmaxf(fabsf(v10), fabsf(v11))),
              fmaxf(fmaxf(fabsf(v12), fabsf(v13)), fmaxf(fabsf(v14), fabsf(v15)))));
    const float tok_amax     = warp_max(bmax_hi);
    const float x_scale2     = (tok_amax > 0.0f) ? (tok_amax * (1.0f / (448.0f * 6.0f))) : 1.0f;
    const float inv_xs2_div6 = (tok_amax > 0.0f) ? (448.0f * fast_rcp_f32(tok_amax)) : 0.0f;
    if (lane == 0u) X_scale2[tok] = x_scale2;

    uint2   qh;
    uint8_t sf_hi = 0u;
    nv4::detail::quant_block16_1term_f32_regs(
        v0, v1, v2, v3, v4, v5, v6, v7,
        v8, v9, v10, v11, v12, v13, v14, v15,
        bmax_hi * clip_ratio, x_scale2, inv_xs2_div6, qh, sf_hi);
    *reinterpret_cast<uint2*>(X_q_hi + static_cast<size_t>(tok) * 256u + static_cast<size_t>(lane) * 8u) = qh;

    const uint32_t hi_u = static_cast<uint32_t>(sf_hi);
    const uint32_t h01  = hi_u | (__shfl_xor_sync(0xffffffffu, hi_u, 1) << 8);
    const uint32_t h03  = h01  | (__shfl_xor_sync(0xffffffffu, h01,  2) << 16);
    const uint32_t h47  = __shfl_xor_sync(0xffffffffu, h03, 4);
    if ((lane & 7u) == 0u) {
        const uint32_t k128 = lane >> 3;
        X_sf_1t_T[static_cast<size_t>(k128) * M + tok] = make_uint2(h03, h47);
    }
}

/* Sprint 38C: Coalesced 16-token tiled BF16 -> B16-RHT -> 1-Term NVFP4 Quantizer (K == 2048).
 * Eliminates 16x L2 sector write amplification on X_sf_1t_T[16, M] via padded SMEM transpose
 * (flushing 16 full 128-byte coalesced cache lines per CTA) and ping-pong s_wmax (1 sync/token). */
__global__ void __launch_bounds__(128, 6) k_rht16_bf16_to_nvfp4_1term_k2048_tile16(
    const __nv_bfloat16* __restrict__ X,
    uint8_t* __restrict__ X_q_hi,
    uint2* __restrict__ X_sf_1t_T,
    float* __restrict__ X_scale2,
    uint32_t M,
    uint32_t rht_seed,
    float clip_ratio)
{
    const uint32_t tok0   = blockIdx.x * 16u;
    if (tok0 >= M) return;
    const uint32_t tid    = threadIdx.x;
    const uint32_t warp   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t n_val  = min(16u, M - tok0);
    const uint64_t ef_pol = l2_evict_first_policy();
    const bool     a32    = ((reinterpret_cast<uintptr_t>(X) & 31u) == 0u);

    __shared__ float s_wmax[2][4];
    __shared__ uint2 s_sf[16][17];
    __shared__ float s_xs2[16];

    for (uint32_t lt = 0u; lt < n_val; ++lt) {
        const uint32_t tok = tok0 + lt;
        const __nv_bfloat16* x_row = X + static_cast<size_t>(tok) * 2048u;
        const uint4* src = reinterpret_cast<const uint4*>(x_row + static_cast<size_t>(tid) * 16u);
        uint4 u0, u1;
        if (a32) {
            ld_evict_first_256b_u8(src, ef_pol, u0, u1);
        } else {
            u0 = ld_evict_first_u4(src, ef_pol);
            u1 = ld_evict_first_u4(src + 1, ef_pol);
        }
        float v0  = bf16x2_lo_f32(u0.x), v1  = bf16x2_hi_f32(u0.x);
        float v2  = bf16x2_lo_f32(u0.y), v3  = bf16x2_hi_f32(u0.y);
        float v4  = bf16x2_lo_f32(u0.z), v5  = bf16x2_hi_f32(u0.z);
        float v6  = bf16x2_lo_f32(u0.w), v7  = bf16x2_hi_f32(u0.w);
        float v8  = bf16x2_lo_f32(u1.x), v9  = bf16x2_hi_f32(u1.x);
        float v10 = bf16x2_lo_f32(u1.y), v11 = bf16x2_hi_f32(u1.y);
        float v12 = bf16x2_lo_f32(u1.z), v13 = bf16x2_hi_f32(u1.z);
        float v14 = bf16x2_lo_f32(u1.w), v15 = bf16x2_hi_f32(u1.w);

        rht16_inreg_f32(v0, v1, v2, v3, v4, v5, v6, v7,
                        v8, v9, v10, v11, v12, v13, v14, v15,
                        tid * 16u, rht_seed);

        const float bmax_hi = fmaxf(
            fmaxf(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))),
                  fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7)))),
            fmaxf(fmaxf(fmaxf(fabsf(v8), fabsf(v9)), fmaxf(fabsf(v10), fabsf(v11))),
                  fmaxf(fmaxf(fabsf(v12), fabsf(v13)), fmaxf(fabsf(v14), fabsf(v15)))));

        const uint32_t pp = lt & 1u;
        const float wmax = warp_max(bmax_hi);
        if (lane == 0u) s_wmax[pp][warp] = wmax;
        __syncthreads();
        const float tok_amax = fmaxf(fmaxf(s_wmax[pp][0], s_wmax[pp][1]), fmaxf(s_wmax[pp][2], s_wmax[pp][3]));
        const float x_scale2     = (tok_amax > 0.0f) ? (tok_amax * (1.0f / (448.0f * 6.0f))) : 1.0f;
        const float inv_xs2_div6 = (tok_amax > 0.0f) ? (448.0f * fast_rcp_f32(tok_amax)) : 0.0f;
        if (tid == 0u) s_xs2[lt] = x_scale2;

        uint2 qh;
        uint8_t sf_hi = 0u;
        nv4::detail::quant_block16_1term_f32_regs(
            v0, v1, v2, v3, v4, v5, v6, v7,
            v8, v9, v10, v11, v12, v13, v14, v15,
            bmax_hi * clip_ratio, x_scale2, inv_xs2_div6, qh, sf_hi);
        *reinterpret_cast<uint2*>(X_q_hi + static_cast<size_t>(tok) * 1024u + static_cast<size_t>(tid) * 8u) = qh;

        const uint32_t hi_u = static_cast<uint32_t>(sf_hi);
        const uint32_t h01  = hi_u | (__shfl_xor_sync(0xffffffffu, hi_u, 1) << 8);
        const uint32_t h03  = h01  | (__shfl_xor_sync(0xffffffffu, h01,  2) << 16);
        const uint32_t h47  = __shfl_xor_sync(0xffffffffu, h03, 4);
        if ((tid & 7u) == 0u) {
            s_sf[tid >> 3][lt] = make_uint2(h03, h47);
        }
    }
    __syncthreads();

    if (tid < n_val) X_scale2[tok0 + tid] = s_xs2[tid];
    #pragma unroll
    for (uint32_t iter = 0u; iter < 2u; ++iter) {
        const uint32_t idx  = iter * 128u + tid;
        const uint32_t k128 = idx >> 4;
        const uint32_t lt   = idx & 15u;
        if (lt < n_val) {
            X_sf_1t_T[static_cast<size_t>(k128) * M + tok0 + lt] = s_sf[k128][lt];
        }
    }
}

/* Sprint 38C: Coalesced 16-token tiled FP16 -> B16-RHT -> 1-Term NVFP4 Quantizer (QSA o_proj: K == 4096). */
__global__ void __launch_bounds__(256, 4) k_rht16_f16_to_nvfp4_1term_k4096_tile16(
    const __half* __restrict__ X,
    uint8_t* __restrict__ X_q_hi,
    uint2* __restrict__ X_sf_1t_T,
    float* __restrict__ X_scale2,
    uint32_t M,
    uint32_t rht_seed,
    float clip_ratio)
{
    const uint32_t tok0   = blockIdx.x * 16u;
    if (tok0 >= M) return;
    const uint32_t tid    = threadIdx.x;
    const uint32_t warp   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t n_val  = min(16u, M - tok0);
    const uint64_t ef_pol = l2_evict_first_policy();
    const bool     a32    = ((reinterpret_cast<uintptr_t>(X) & 31u) == 0u);

    __shared__ float s_wmax[2][8];
    __shared__ uint2 s_sf[32][17];
    __shared__ float s_xs2[16];

    for (uint32_t lt = 0u; lt < n_val; ++lt) {
        const uint32_t tok = tok0 + lt;
        const __half* x_row = X + static_cast<size_t>(tok) * 4096u;
        const uint4* src = reinterpret_cast<const uint4*>(x_row + static_cast<size_t>(tid) * 16u);
        uint4 u0, u1;
        if (a32) {
            ld_evict_first_256b_u8(src, ef_pol, u0, u1);
        } else {
            u0 = ld_evict_first_u4(src, ef_pol);
            u1 = ld_evict_first_u4(src + 1, ef_pol);
        }
        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&u0.x));
        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&u0.y));
        const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&u0.z));
        const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&u0.w));
        const float2 f4 = __half22float2(*reinterpret_cast<const __half2*>(&u1.x));
        const float2 f5 = __half22float2(*reinterpret_cast<const __half2*>(&u1.y));
        const float2 f6 = __half22float2(*reinterpret_cast<const __half2*>(&u1.z));
        const float2 f7 = __half22float2(*reinterpret_cast<const __half2*>(&u1.w));
        float v0  = f0.x, v1  = f0.y, v2  = f1.x, v3  = f1.y;
        float v4  = f2.x, v5  = f2.y, v6  = f3.x, v7  = f3.y;
        float v8  = f4.x, v9  = f4.y, v10 = f5.x, v11 = f5.y;
        float v12 = f6.x, v13 = f6.y, v14 = f7.x, v15 = f7.y;

        rht16_inreg_f32(v0, v1, v2, v3, v4, v5, v6, v7,
                        v8, v9, v10, v11, v12, v13, v14, v15,
                        tid * 16u, rht_seed);

        const float bmax_hi = fmaxf(
            fmaxf(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))),
                  fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7)))),
            fmaxf(fmaxf(fmaxf(fabsf(v8), fabsf(v9)), fmaxf(fabsf(v10), fabsf(v11))),
                  fmaxf(fmaxf(fabsf(v12), fabsf(v13)), fmaxf(fabsf(v14), fabsf(v15)))));

        const uint32_t pp = lt & 1u;
        const float wmax = warp_max(bmax_hi);
        if (lane == 0u) s_wmax[pp][warp] = wmax;
        __syncthreads();
        float tok_amax = 0.0f;
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) tok_amax = fmaxf(tok_amax, s_wmax[pp][w]);

        const float x_scale2     = (tok_amax > 0.0f) ? (tok_amax * (1.0f / (448.0f * 6.0f))) : 1.0f;
        const float inv_xs2_div6 = (tok_amax > 0.0f) ? (448.0f * fast_rcp_f32(tok_amax)) : 0.0f;
        if (tid == 0u) s_xs2[lt] = x_scale2;

        uint2 qh;
        uint8_t sf_hi = 0u;
        nv4::detail::quant_block16_1term_f32_regs(
            v0, v1, v2, v3, v4, v5, v6, v7,
            v8, v9, v10, v11, v12, v13, v14, v15,
            bmax_hi * clip_ratio, x_scale2, inv_xs2_div6, qh, sf_hi);
        *reinterpret_cast<uint2*>(X_q_hi + static_cast<size_t>(tok) * 2048u + static_cast<size_t>(tid) * 8u) = qh;

        const uint32_t hi_u = static_cast<uint32_t>(sf_hi);
        const uint32_t h01  = hi_u | (__shfl_xor_sync(0xffffffffu, hi_u, 1) << 8);
        const uint32_t h03  = h01  | (__shfl_xor_sync(0xffffffffu, h01,  2) << 16);
        const uint32_t h47  = __shfl_xor_sync(0xffffffffu, h03, 4);
        if ((tid & 7u) == 0u) {
            s_sf[tid >> 3][lt] = make_uint2(h03, h47);
        }
    }
    __syncthreads();

    if (tid < n_val) X_scale2[tok0 + tid] = s_xs2[tid];
    #pragma unroll
    for (uint32_t iter = 0u; iter < 2u; ++iter) {
        const uint32_t idx  = iter * 256u + tid;
        const uint32_t k128 = idx >> 4;
        const uint32_t lt   = idx & 15u;
        if (lt < n_val) {
            X_sf_1t_T[static_cast<size_t>(k128) * M + tok0 + lt] = s_sf[k128][lt];
        }
    }
}

/* Sprint 38C: Coalesced Tiled GDN Out-RMSNorm + Z-Gate + B16-RHT -> 1-Term NVFP4 Quantizer (K=4096).
 * Reuses norm_w across TILE_T tokens, packs STG.64 (uint2) for X_q_hi, and coalesces X_sf_1t_T
 * (4x sector coalescing for 256-tok strips, 16x full 128B cache-line coalescing for full chunks). */
template <bool Z_IS_BF16, bool O_IS_F16, bool IS_STRIP, uint32_t TILE_T>
__global__ void __launch_bounds__(256, 2) k_gdn_out_norm_gate_rht16_nvfp4_1term_tiled(
    uint8_t* __restrict__ X_q_hi,
    uint2* __restrict__ X_sf_1t_T,
    float* __restrict__ X_scale2,
    const void* __restrict__ lin_o,
    const void* __restrict__ z_raw,
    const float* __restrict__ z_wscales,
    const float* __restrict__ z_xscales,
    const float* __restrict__ norm_w,
    uint32_t dst_t0,
    uint32_t st_T,
    uint32_t M_total,
    float eps,
    uint32_t rht_seed,
    float clip_ratio)
{
    static_assert(TILE_T == 4u || TILE_T == 16u, "TILE_T must be 4 or 16");
    const uint32_t lt0 = blockIdx.x * TILE_T;
    if (lt0 >= st_T) return;
    const uint32_t n_val  = min(TILE_T, st_T - lt0);
    const uint32_t tid    = threadIdx.x;
    const uint32_t warp   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const float4   nw     = reinterpret_cast<const float4*>(norm_w)[lane];
    const uint64_t ef_pol = l2_evict_first_policy();
    const bool     o_a128 = ((reinterpret_cast<uintptr_t>(lin_o) & 127u) == 0u);
    const bool     z_a128 = ((reinterpret_cast<uintptr_t>(z_raw) & 127u) == 0u);

    __shared__ float s_wmax[2][8];
    __shared__ uint2 s_sf[32][TILE_T + 1u];
    __shared__ float s_xs2[TILE_T];

    for (uint32_t ti = 0u; ti < n_val; ++ti) {
        const uint32_t lt  = lt0 + ti;
        const uint32_t gt  = dst_t0 + lt;
        const float    zxs = (z_wscales && z_xscales) ? z_xscales[gt] : 1.0f;

        float4 v[4];
        float mx = 0.0f;
        #pragma unroll
        for (uint32_t hi = 0u; hi < 4u; ++hi) {
            const uint32_t h      = warp * 4u + hi;
            const uint64_t off4_o = (static_cast<uint64_t>(IS_STRIP ? lt : gt) * 32u + h) * 32ull + lane;
            const uint64_t off4_z = (static_cast<uint64_t>(gt) * 32u + h) * 32ull + lane;
            float4 ov;
            if constexpr (O_IS_F16) {
                const uint2 ob = reinterpret_cast<const uint2*>(lin_o)[off4_o];
                const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&ob.x));
                const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&ob.y));
                ov = make_float4(a.x, a.y, b.x, b.y);
            } else {
                ov = reinterpret_cast<const float4*>(lin_o)[off4_o];
            }
            const float ss = warp_sum(fmaf(ov.x, ov.x, fmaf(ov.y, ov.y, fmaf(ov.z, ov.z, ov.w * ov.w))));
            const float r  = rsqrtf(ss * (1.0f / 128.0f) + eps);
            float4 zv;
            if constexpr (Z_IS_BF16) {
                const uint2 zb = ld_evict_first_u2(reinterpret_cast<const uint2*>(z_raw) + off4_z, ef_pol);
                zv = make_float4(bf16x2_lo_f32(zb.x), bf16x2_hi_f32(zb.x), bf16x2_lo_f32(zb.y), bf16x2_hi_f32(zb.y));
            } else {
                const uint4 zu = ld_evict_first_u4(reinterpret_cast<const uint4*>(z_raw) + off4_z, ef_pol);
                zv = make_float4(__uint_as_float(zu.x), __uint_as_float(zu.y), __uint_as_float(zu.z), __uint_as_float(zu.w));
            }
            if (z_wscales != nullptr) {
                const float4 ws = reinterpret_cast<const float4*>(z_wscales)[static_cast<uint64_t>(h) * 32ull + lane];
                zv = make_float4(zv.x * ws.x * zxs, zv.y * ws.y * zxs, zv.z * ws.z * zxs, zv.w * ws.w * zxs);
            }
            v[hi] = make_float4(
                ov.x * r * nw.x * fast_sigmoid_f32(zv.x),
                ov.y * r * nw.y * fast_sigmoid_f32(zv.y),
                ov.z * r * nw.z * fast_sigmoid_f32(zv.z),
                ov.w * r * nw.w * fast_sigmoid_f32(zv.w));
            rht16_lane4_f32x4(v[hi], h * 128u + lane * 4u, lane, rht_seed);
            mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v[hi].x), fabsf(v[hi].y)), fmaxf(fabsf(v[hi].z), fabsf(v[hi].w))));
        }

        const uint32_t pp = ti & 1u;
        const float wmax = warp_max(mx);
        if (lane == 0u) s_wmax[pp][warp] = wmax;
        __syncthreads();

        if constexpr (O_IS_F16) {
            if (tid < 64u) {
                const uint64_t o_tok = static_cast<uint64_t>(IS_STRIP ? lt : gt);
                if (o_a128) {
                    l2_discard_128b(reinterpret_cast<const uint8_t*>(lin_o) + o_tok * 8192ull + static_cast<uint64_t>(tid) * 128ull);
                }
                if constexpr (Z_IS_BF16) {
                    if (z_a128) {
                        l2_discard_128b(reinterpret_cast<const uint8_t*>(z_raw) + static_cast<uint64_t>(gt) * 8192ull + static_cast<uint64_t>(tid) * 128ull);
                    }
                }
            }
            if constexpr (!Z_IS_BF16) {
                if (tid < 128u && z_a128) {
                    l2_discard_128b(reinterpret_cast<const uint8_t*>(z_raw) + static_cast<uint64_t>(gt) * 16384ull + static_cast<uint64_t>(tid) * 128ull);
                }
            }
        }

        float tok_amax = 0.0f;
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) tok_amax = fmaxf(tok_amax, s_wmax[pp][w]);

        const float x_scale2     = (tok_amax > 0.0f) ? (tok_amax * (1.0f / (448.0f * 6.0f))) : 1.0f;
        const float inv_xs2_div6 = (tok_amax > 0.0f) ? (448.0f * fast_rcp_f32(tok_amax)) : 0.0f;
        if (tid == 0u) s_xs2[ti] = x_scale2;

        const size_t row_q_base = static_cast<size_t>(gt) * 2048u;
        #pragma unroll
        for (uint32_t hi = 0u; hi < 4u; ++hi) {
            const uint32_t h = warp * 4u + hi;
            float bmax_hi = fmaxf(fmaxf(fabsf(v[hi].x), fabsf(v[hi].y)), fmaxf(fabsf(v[hi].z), fabsf(v[hi].w)));
            bmax_hi = fmaxf(bmax_hi, __shfl_xor_sync(0xffffffffu, bmax_hi, 1));
            bmax_hi = fmaxf(bmax_hi, __shfl_xor_sync(0xffffffffu, bmax_hi, 2));

            uint8_t  sf_hi = 0u;
            uint16_t qh16  = 0u;
            if (bmax_hi > 0.0f) {
                sf_hi = nv4::detail::f32_to_ue4m3_fast((bmax_hi * clip_ratio) * inv_xs2_div6);
                if (sf_hi == 0u) sf_hi = 1u;
                const float eff_s = e4m3_to_f32(sf_hi) * x_scale2;
                const float inv_s = fast_rcp_f32(eff_s);
                qh16 = rht_f32x4_to_e2m1x4(v[hi].x * inv_s, v[hi].y * inv_s, v[hi].z * inv_s, v[hi].w * inv_s);
            }

            /* Pack 4 lanes -> uint2 (STG.64): 8 coalesced 8B writes/warp (2x fewer store ops). */
            const uint32_t qh32 = static_cast<uint32_t>(qh16) | (__shfl_xor_sync(0xffffffffu, static_cast<uint32_t>(qh16), 1) << 16);
            const uint32_t qh32_hi = __shfl_xor_sync(0xffffffffu, qh32, 2);
            if ((lane & 3u) == 0u) {
                const size_t q_off = row_q_base + static_cast<size_t>(h) * 64u + static_cast<size_t>(lane >> 2) * 8u;
                *reinterpret_cast<uint2*>(X_q_hi + q_off) = make_uint2(qh32, qh32_hi);
            }

            const uint32_t hi_u = static_cast<uint32_t>(sf_hi);
            const uint32_t h01  = hi_u | (__shfl_xor_sync(0xffffffffu, hi_u,  4) << 8);
            const uint32_t h03  = h01  | (__shfl_xor_sync(0xffffffffu, h01,   8) << 16);
            const uint32_t h47  = __shfl_xor_sync(0xffffffffu, h03, 16);
            if (lane == 0u) {
                s_sf[h][ti] = make_uint2(h03, h47);
            }
        }
    }
    __syncthreads();

    const uint32_t gt0 = dst_t0 + lt0;
    if (tid < n_val) X_scale2[gt0 + tid] = s_xs2[tid];
    constexpr uint32_t kTotSf = 32u * TILE_T;
    #pragma unroll
    for (uint32_t idx = tid; idx < kTotSf; idx += 256u) {
        const uint32_t h  = idx / TILE_T;
        const uint32_t ti = idx - h * TILE_T;
        if (ti < n_val) {
            X_sf_1t_T[static_cast<size_t>(h) * M_total + gt0 + ti] = s_sf[h][ti];
        }
    }
}

/* Sprint 38C: Coalesced 16-token tiled BF16 SwiGLU + B16-RHT -> 1-Term NVFP4 Quantizer (K=512).
 * 4 warps x 4 tokens/warp = 16 tokens/CTA; zero sync inside loop; flushes 4 full 128B cache lines! */
__global__ void __launch_bounds__(128, 6) k_swiglu_rht16_nvfp4_1term_bf16_k512_tile16(
    const __nv_bfloat16* __restrict__ d_gate,
    const __nv_bfloat16* __restrict__ d_up,
    uint8_t* __restrict__ X_q_hi,
    uint2* __restrict__ X_sf_1t_T,
    float* __restrict__ X_scale2,
    uint32_t M,
    uint32_t rht_seed,
    bool discard_inputs_l2,
    float clip_ratio)
{
    const uint32_t tok0   = blockIdx.x * 16u;
    if (tok0 >= M) return;
    const uint32_t tid    = threadIdx.x;
    const uint32_t warp   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t n_val  = min(16u, M - tok0);
    const uint64_t ef_pol = l2_evict_first_policy();
    const bool     g_a128 = ((reinterpret_cast<uintptr_t>(d_gate) & 127u) == 0u);
    const bool     u_a128 = ((reinterpret_cast<uintptr_t>(d_up) & 127u) == 0u);

    __shared__ uint2 s_sf[4][17];
    __shared__ float s_xs2[16];

    #pragma unroll
    for (uint32_t iter = 0u; iter < 4u; ++iter) {
        const uint32_t lt  = iter * 4u + warp;
        if (lt < n_val) {
            const uint32_t tok = tok0 + lt;
            const uint4* g_src = reinterpret_cast<const uint4*>(d_gate + static_cast<size_t>(tok) * 512u + static_cast<size_t>(lane) * 16u);
            const uint4* u_src = reinterpret_cast<const uint4*>(d_up   + static_cast<size_t>(tok) * 512u + static_cast<size_t>(lane) * 16u);
            uint4 g0, g1, u0, u1;
            ld_evict_first_256b_u8(g_src, ef_pol, g0, g1);
            ld_evict_first_256b_u8(u_src, ef_pol, u0, u1);

            float v0  = fast_silu_f32(bf16x2_lo_f32(g0.x)) * bf16x2_lo_f32(u0.x);
            float v1  = fast_silu_f32(bf16x2_hi_f32(g0.x)) * bf16x2_hi_f32(u0.x);
            float v2  = fast_silu_f32(bf16x2_lo_f32(g0.y)) * bf16x2_lo_f32(u0.y);
            float v3  = fast_silu_f32(bf16x2_hi_f32(g0.y)) * bf16x2_hi_f32(u0.y);
            float v4  = fast_silu_f32(bf16x2_lo_f32(g0.z)) * bf16x2_lo_f32(u0.z);
            float v5  = fast_silu_f32(bf16x2_hi_f32(g0.z)) * bf16x2_hi_f32(u0.z);
            float v6  = fast_silu_f32(bf16x2_lo_f32(g0.w)) * bf16x2_lo_f32(u0.w);
            float v7  = fast_silu_f32(bf16x2_hi_f32(g0.w)) * bf16x2_hi_f32(u0.w);
            float v8  = fast_silu_f32(bf16x2_lo_f32(g1.x)) * bf16x2_lo_f32(u1.x);
            float v9  = fast_silu_f32(bf16x2_hi_f32(g1.x)) * bf16x2_hi_f32(u1.x);
            float v10 = fast_silu_f32(bf16x2_lo_f32(g1.y)) * bf16x2_lo_f32(u1.y);
            float v11 = fast_silu_f32(bf16x2_hi_f32(g1.y)) * bf16x2_hi_f32(u1.y);
            float v12 = fast_silu_f32(bf16x2_lo_f32(g1.z)) * bf16x2_lo_f32(u1.z);
            float v13 = fast_silu_f32(bf16x2_hi_f32(g1.z)) * bf16x2_hi_f32(u1.z);
            float v14 = fast_silu_f32(bf16x2_lo_f32(g1.w)) * bf16x2_lo_f32(u1.w);
            float v15 = fast_silu_f32(bf16x2_hi_f32(g1.w)) * bf16x2_hi_f32(u1.w);

            if (discard_inputs_l2) {
                __syncwarp();
                if (lane < 8u) {
                    if (g_a128) l2_discard_128b(reinterpret_cast<const uint8_t*>(d_gate) + static_cast<uint64_t>(tok) * 1024ull + static_cast<uint64_t>(lane) * 128ull);
                    if (u_a128) l2_discard_128b(reinterpret_cast<const uint8_t*>(d_up)   + static_cast<uint64_t>(tok) * 1024ull + static_cast<uint64_t>(lane) * 128ull);
                }
            }

            rht16_inreg_f32(v0, v1, v2, v3, v4, v5, v6, v7,
                            v8, v9, v10, v11, v12, v13, v14, v15,
                            lane * 16u, rht_seed);

            const float bmax_hi = fmaxf(
                fmaxf(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))),
                      fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7)))),
                fmaxf(fmaxf(fmaxf(fabsf(v8), fabsf(v9)), fmaxf(fabsf(v10), fabsf(v11))),
                      fmaxf(fmaxf(fabsf(v12), fabsf(v13)), fmaxf(fabsf(v14), fabsf(v15)))));
            const float tok_amax     = warp_max(bmax_hi);
            const float x_scale2     = (tok_amax > 0.0f) ? (tok_amax * (1.0f / (448.0f * 6.0f))) : 1.0f;
            const float inv_xs2_div6 = (tok_amax > 0.0f) ? (448.0f * fast_rcp_f32(tok_amax)) : 0.0f;
            if (lane == 0u) s_xs2[lt] = x_scale2;

            uint2   qh;
            uint8_t sf_hi = 0u;
            nv4::detail::quant_block16_1term_f32_regs(
                v0, v1, v2, v3, v4, v5, v6, v7,
                v8, v9, v10, v11, v12, v13, v14, v15,
                bmax_hi * clip_ratio, x_scale2, inv_xs2_div6, qh, sf_hi);
            *reinterpret_cast<uint2*>(X_q_hi + static_cast<size_t>(tok) * 256u + static_cast<size_t>(lane) * 8u) = qh;

            const uint32_t hi_u = static_cast<uint32_t>(sf_hi);
            const uint32_t h01  = hi_u | (__shfl_xor_sync(0xffffffffu, hi_u, 1) << 8);
            const uint32_t h03  = h01  | (__shfl_xor_sync(0xffffffffu, h01,  2) << 16);
            const uint32_t h47  = __shfl_xor_sync(0xffffffffu, h03, 4);
            if ((lane & 7u) == 0u) {
                s_sf[lane >> 3][lt] = make_uint2(h03, h47);
            }
        }
    }
    __syncthreads();

    if (tid < n_val) X_scale2[tok0 + tid] = s_xs2[tid];
    if (tid < 64u) {
        const uint32_t k128 = tid >> 4;
        const uint32_t lt   = tid & 15u;
        if (lt < n_val) {
            X_sf_1t_T[static_cast<size_t>(k128) * M + tok0 + lt] = s_sf[k128][lt];
        }
    }
}

/* Generic BF16 SwiGLU + B16-RHT -> 1-Term NVFP4 Quantizer for arbitrary K % 128 == 0. */
template <uint32_t NT>
__global__ void __launch_bounds__(NT) k_swiglu_rht16_nvfp4_1term_bf16_gen(
    const __nv_bfloat16* __restrict__ d_gate,
    const __nv_bfloat16* __restrict__ d_up,
    uint8_t* __restrict__ X_q_hi,
    uint2* __restrict__ X_sf_1t_T,
    float* __restrict__ X_scale2,
    uint32_t M,
    uint32_t K,
    uint32_t rht_seed,
    float clip_ratio = 1.0f)
{
    const uint32_t tok = blockIdx.x;
    if (tok >= M) return;
    const uint32_t tid     = threadIdx.x;
    const uint32_t n_blk16 = K >> 4;
    static constexpr uint32_t NWARPS = NT >> 5;
    __shared__ float s_wmax[NWARPS];

    const __nv_bfloat16* g_row = d_gate + static_cast<size_t>(tok) * K;
    const __nv_bfloat16* u_row = d_up   + static_cast<size_t>(tok) * K;
    const bool active = (tid < n_blk16);
    float v0 = 0.0f,  v1 = 0.0f,  v2 = 0.0f,  v3 = 0.0f;
    float v4 = 0.0f,  v5 = 0.0f,  v6 = 0.0f,  v7 = 0.0f;
    float v8 = 0.0f,  v9 = 0.0f,  v10 = 0.0f, v11 = 0.0f;
    float v12 = 0.0f, v13 = 0.0f, v14 = 0.0f, v15 = 0.0f;
    float bmax_hi = 0.0f;
    if (active) {
        const uint4* gs = reinterpret_cast<const uint4*>(g_row + static_cast<size_t>(tid) * 16u);
        const uint4* us = reinterpret_cast<const uint4*>(u_row + static_cast<size_t>(tid) * 16u);
        const uint4 g0 = gs[0], g1 = gs[1], u0 = us[0], u1 = us[1];
        v0  = fast_silu_f32(bf16x2_lo_f32(g0.x)) * bf16x2_lo_f32(u0.x);
        v1  = fast_silu_f32(bf16x2_hi_f32(g0.x)) * bf16x2_hi_f32(u0.x);
        v2  = fast_silu_f32(bf16x2_lo_f32(g0.y)) * bf16x2_lo_f32(u0.y);
        v3  = fast_silu_f32(bf16x2_hi_f32(g0.y)) * bf16x2_hi_f32(u0.y);
        v4  = fast_silu_f32(bf16x2_lo_f32(g0.z)) * bf16x2_lo_f32(u0.z);
        v5  = fast_silu_f32(bf16x2_hi_f32(g0.z)) * bf16x2_hi_f32(u0.z);
        v6  = fast_silu_f32(bf16x2_lo_f32(g0.w)) * bf16x2_lo_f32(u0.w);
        v7  = fast_silu_f32(bf16x2_hi_f32(g0.w)) * bf16x2_hi_f32(u0.w);
        v8  = fast_silu_f32(bf16x2_lo_f32(g1.x)) * bf16x2_lo_f32(u1.x);
        v9  = fast_silu_f32(bf16x2_hi_f32(g1.x)) * bf16x2_hi_f32(u1.x);
        v10 = fast_silu_f32(bf16x2_lo_f32(g1.y)) * bf16x2_lo_f32(u1.y);
        v11 = fast_silu_f32(bf16x2_hi_f32(g1.y)) * bf16x2_hi_f32(u1.y);
        v12 = fast_silu_f32(bf16x2_lo_f32(g1.z)) * bf16x2_lo_f32(u1.z);
        v13 = fast_silu_f32(bf16x2_hi_f32(g1.z)) * bf16x2_hi_f32(u1.z);
        v14 = fast_silu_f32(bf16x2_lo_f32(g1.w)) * bf16x2_lo_f32(u1.w);
        v15 = fast_silu_f32(bf16x2_hi_f32(g1.w)) * bf16x2_hi_f32(u1.w);
        rht16_inreg_f32(v0, v1, v2, v3, v4, v5, v6, v7,
                        v8, v9, v10, v11, v12, v13, v14, v15,
                        tid * 16u, rht_seed);
        bmax_hi = fmaxf(
            fmaxf(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))),
                  fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7)))),
            fmaxf(fmaxf(fmaxf(fabsf(v8), fabsf(v9)), fmaxf(fabsf(v10), fabsf(v11))),
                  fmaxf(fmaxf(fabsf(v12), fabsf(v13)), fmaxf(fabsf(v14), fabsf(v15)))));
    }
    const float wmax = warp_max(bmax_hi);
    if ((tid & 31u) == 0u) s_wmax[tid >> 5] = wmax;
    __syncthreads();
    float tok_amax = 0.0f;
    #pragma unroll
    for (uint32_t w = 0u; w < NWARPS; ++w) tok_amax = fmaxf(tok_amax, s_wmax[w]);
    const float x_scale2     = (tok_amax > 0.0f) ? (tok_amax * (1.0f / (448.0f * 6.0f))) : 1.0f;
    const float inv_xs2_div6 = (tok_amax > 0.0f) ? (448.0f * fast_rcp_f32(tok_amax)) : 0.0f;
    if (tid == 0u) X_scale2[tok] = x_scale2;
    uint8_t sf_hi = 0u;
    if (active) {
        uint2 qh;
        nv4::detail::quant_block16_1term_f32_regs(
            v0, v1, v2, v3, v4, v5, v6, v7,
            v8, v9, v10, v11, v12, v13, v14, v15,
            bmax_hi * clip_ratio, x_scale2, inv_xs2_div6, qh, sf_hi);
        *reinterpret_cast<uint2*>(X_q_hi + static_cast<size_t>(tok) * (K >> 1) + static_cast<size_t>(tid) * 8u) = qh;
    }
    const uint32_t hi_u = static_cast<uint32_t>(sf_hi);
    const uint32_t h01  = hi_u | (__shfl_xor_sync(0xffffffffu, hi_u, 1) << 8);
    const uint32_t h03  = h01  | (__shfl_xor_sync(0xffffffffu, h01,  2) << 16);
    const uint32_t h47  = __shfl_xor_sync(0xffffffffu, h03, 4);
    if (active && (tid & 7u) == 0u) {
        X_sf_1t_T[static_cast<size_t>(tid >> 3) * M + tok] = make_uint2(h03, h47);
    }
}

static inline uint32_t dense_rht_bn_env_override() {
    static const uint32_t val = []() -> uint32_t {
        const char* v = std::getenv("SPARKLES_DENSE_RHT_BN");
        if (!v || v[0] == '\0') return 0u;
        if (std::strcmp(v, "256") == 0) return 256u;
        if (std::strcmp(v, "128") == 0) return 128u;
        return 0u;
    }();
    return val;
}

static inline float dense_rht_1t_clip_ratio_env() {
    static const float val = []() -> float {
        const char* v = std::getenv("SPARKLES_RHT_1T_CLIP_RATIO");
        if (!v || v[0] == '\0') return 1.0f; /* 1.0f = exact amax; 0.85..0.95 = outlier-clipped E2M1 MSE reduction */
        char* end = nullptr;
        const float p = std::strtof(v, &end);
        if (end == v || !(p >= 0.5f && p <= 1.0f)) return 1.0f;
        return p;
    }();
    return val;
}

static inline bool dense_rht_quant_tiled_env() {
    static const bool val = []() -> bool {
        const char* v = std::getenv("SPARKLES_S38C_QUANT_TILED");
        if (!v || v[0] == '\0') return true;
        return std::strcmp(v, "0") != 0;
    }();
    return val;
}

/* ============================================================================
 * 6. Load-Time Row-Major -> Swizzled128x4 UE4M3 Scale Converter
 * ============================================================================ */

__global__ void __launch_bounds__(256) k_swizzle_nvfp4_scales_rm_to_128x4(
    const uint8_t* __restrict__ rm_scales,
    uint8_t* __restrict__ sw_scales,
    uint32_t N,
    uint32_t Np,
    uint32_t J_rm,
    uint32_t J_p)
{
    const uint32_t j4_tot = J_p >> 2;
    const uint32_t j4     = blockIdx.x * 32u + (threadIdx.x & 31u);
    const uint32_t r      = blockIdx.y * 8u  + (threadIdx.x >> 5);
    if (j4 >= j4_tot || r >= Np) return;

    const uint64_t j = static_cast<uint64_t>(j4) << 2;

    uint32_t val = 0u;
    if (r < N) {
        if (j + 4ull <= J_rm) {
            const uint8_t* p = rm_scales + static_cast<uint64_t>(r) * J_rm + j;
            val = static_cast<uint32_t>(p[0])
                | (static_cast<uint32_t>(p[1]) << 8)
                | (static_cast<uint32_t>(p[2]) << 16)
                | (static_cast<uint32_t>(p[3]) << 24);
        } else {
            for (uint64_t b = 0ull; b < 4ull && (j + b) < J_rm; ++b) {
                val |= static_cast<uint32_t>(rm_scales[static_cast<uint64_t>(r) * J_rm + j + b]) << (b * 8ull);
            }
        }
    }

    const uint64_t dst_off = nv4::swizzled_128x4_scale_offset(r, j, J_p);
    *reinterpret_cast<uint32_t*>(sw_scales + dst_off) = val;
}

/* ============================================================================
 * 7. Dispatch Helpers
 * ============================================================================ */

template <int M_TILES>
static bool launch_dense_nvfp4_decode_tc_mt(
    float* d_out,
    const uint8_t* w_data,
    const uint8_t* w_scale,
    float global_scale,
    const float* d_x,
    float* d_splitk_part,
    uint32_t* d_splitk_flags,
    uint32_t T,
    uint32_t N,
    uint32_t K,
    cudaStream_t stream)
{
    const bool x_a16 = ((reinterpret_cast<uintptr_t>(d_x) & 15u) == 0u);
    const bool w_a32 = ((reinterpret_cast<uintptr_t>(w_data) & 31u) == 0u);
    const bool w_a16 = ((reinterpret_cast<uintptr_t>(w_data) & 15u) == 0u);
    const bool s_a4  = ((reinterpret_cast<uintptr_t>(w_scale) & 3u) == 0u);
    const bool s_a2  = ((reinterpret_cast<uintptr_t>(w_scale) & 1u) == 0u);

    /* Short-K single-tile zero-splitK paths: hc.up [8192, 256] & sh.down [2048, 512] */
    if (x_a16 && w_a32 && s_a4 && K == 256u) {
        const uint32_t grid = (N + 31u) / 32u;
        k_dense_nvfp4_tc_shortk_batch<M_TILES, 256u><<<grid, 64u, 0, stream>>>(
            d_out, w_data, w_scale, global_scale, d_x, T, N);
        return cudaGetLastError() == cudaSuccess;
    }
    if (x_a16 && w_a32 && s_a4 && K == 512u) {
        const uint32_t grid = (N + 15u) / 16u;
        k_dense_nvfp4_tc_shortk_batch<M_TILES, 512u><<<grid, 64u, 0, stream>>>(
            d_out, w_data, w_scale, global_scale, d_x, T, N);
        return cudaGetLastError() == cudaSuccess;
    }

    /* Skinny-N Long-K path: hc.down [256, 8192], sh.gate/up [512, 2048] */
    if (x_a16 && w_a16 && s_a2 && N <= 640u && K >= 1024u && (K & 511u) == 0u) {
        const uint32_t nb          = (N + 15u) / 16u;
        const uint32_t total_tiles = K / 512u;
        uint32_t sk = 1u;
        if (d_splitk_part != nullptr && d_splitk_flags != nullptr && nb <= 128u) {
            sk = (nb <= 16u) ? 16u : ((nb <= 32u) ? 8u : 4u);
            if (sk > total_tiles) sk = total_tiles;
            if (nb * sk > 256u) sk = 256u / nb;
            if (sk == 0u) sk = 1u;
        }
        k_dense_nvfp4_tc_skinny_v4_splitk<M_TILES><<<dim3(nb, sk, 1u), 128u, 0, stream>>>(
            d_out, w_data, w_scale, global_scale, d_x, d_splitk_part, d_splitk_flags, T, N, K, sk);
        return cudaGetLastError() == cudaSuccess;
    }

    /* Standard / Wide-N 256-bit LDG.256 Split-K path: 8192x2048, 4096x2048, 2048x4096 */
    if (x_a16 && w_a32 && s_a4 && K >= 1024u && (K & 255u) == 0u) {
        const uint32_t nb          = (N + 63u) / 64u;
        const uint32_t total_tiles = K / 256u;
        uint32_t sk = 1u;
        if (d_splitk_part != nullptr && d_splitk_flags != nullptr && nb <= 128u) {
            sk = (nb <= 32u) ? 8u : ((nb <= 64u) ? 4u : 2u);
            if (sk > total_tiles) sk = total_tiles;
            if (nb * sk > 256u) sk = 256u / nb;
            if (sk == 0u) sk = 1u;
        }
        k_dense_nvfp4_tc_v8_splitk<M_TILES><<<dim3(nb, sk, 1u), 128u, 0, stream>>>(
            d_out, w_data, w_scale, global_scale, d_x, d_splitk_part, d_splitk_flags, T, N, K, sk);
        return cudaGetLastError() == cudaSuccess;
    }

    const uint32_t grid = (N + 3u) / 4u;
    k_dense_nvfp4_generic<<<grid, 128u, 0, stream>>>(
        d_out, w_data, w_scale, global_scale, d_x, T, N, K);
    return cudaGetLastError() == cudaSuccess;
}

template <int M_TILES>
static bool launch_shared_gu_swiglu_rht16_mt(
    float* d_mid_rot,
    const uint8_t* wg_data, const uint8_t* wg_scale, float g_gscale,
    const uint8_t* wu_data, const uint8_t* wu_scale, float u_gscale,
    const float* d_x_rot,
    float* d_splitk_part, uint32_t* d_splitk_flags,
    uint32_t T, uint32_t N, uint32_t K, uint32_t rht_seed,
    cudaStream_t stream)
{
    const uint32_t nb          = (N + 15u) / 16u;
    const uint32_t total_tiles = K / 512u;
    uint32_t sk = 1u;
    if (d_splitk_part != nullptr && d_splitk_flags != nullptr && nb <= 128u) {
        sk = (nb <= 32u) ? 4u : 2u;
        if (sk > total_tiles) sk = total_tiles;
        /* Scratch requirement: nb * sk * 32 * M_MAX floats <= 16384 * M_MAX -> nb * sk <= 512 */
        if (nb * sk > 512u) sk = 512u / nb;
        if (sk == 0u) sk = 1u;
    }
    k_dense_nvfp4_shared_gu_swiglu_rht16_tc<M_TILES><<<dim3(nb, sk, 1u), 128u, 0, stream>>>(
        d_mid_rot, wg_data, wg_scale, g_gscale, wu_data, wu_scale, u_gscale,
        d_x_rot, d_splitk_part, d_splitk_flags, T, N, K, sk, rht_seed);
    return cudaGetLastError() == cudaSuccess;
}

} /* anonymous namespace */

/* ============================================================================
 * Public Host Launchers
 * ============================================================================ */

bool launch_rht16_f32_to_f32_rows(
    float*       d_out,
    const float* d_in,
    uint32_t     rows,
    uint32_t     K,
    uint32_t     rht_seed,
    cudaStream_t stream)
{
    if (!d_out || !d_in || rows == 0u || K == 0u || (K & 15u) != 0u) return false;
    const uint64_t total64 = static_cast<uint64_t>(rows) * static_cast<uint64_t>(K);
    if (total64 > 0xFFFFFFFFull) return false;
    const uint32_t total = static_cast<uint32_t>(total64);
    const bool a16 = (((reinterpret_cast<uintptr_t>(d_in) | reinterpret_cast<uintptr_t>(d_out)) & 15u) == 0u);
    if (a16 && total > 32768u) {
        const uint32_t total_v4 = total >> 2;
        const uint32_t grid     = (total_v4 + 255u) / 256u;
        k_rht16_f32_to_f32_vec4<<<grid, 256u, 0, stream>>>(d_out, d_in, total_v4, K >> 2, rht_seed);
    } else {
        const uint32_t grid = (total + 127u) / 128u;
        k_rht16_f32_to_f32_elem<<<grid, 128u, 0, stream>>>(d_out, d_in, total, K, rht_seed);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool launch_rht16_bf16_to_bf16_rows(
    __nv_bfloat16*       d_out,
    const __nv_bfloat16* d_in,
    uint32_t             rows,
    uint32_t             K,
    uint32_t             rht_seed,
    cudaStream_t         stream)
{
    if (!d_out || !d_in || rows == 0u || K == 0u || (K & 15u) != 0u) return false;
    const uint64_t total64 = static_cast<uint64_t>(rows) * static_cast<uint64_t>(K);
    if (total64 > 0xFFFFFFFFull) return false;
    const uint32_t total = static_cast<uint32_t>(total64);
    const bool a8 = (((reinterpret_cast<uintptr_t>(d_in) | reinterpret_cast<uintptr_t>(d_out)) & 7u) == 0u);
    if (a8 && total > 32768u) {
        const uint32_t total_v4 = total >> 2;
        const uint32_t grid     = (total_v4 + 255u) / 256u;
        k_rht16_bf16_to_bf16_vec4<<<grid, 256u, 0, stream>>>(d_out, d_in, total_v4, K >> 2, rht_seed);
    } else {
        const uint32_t grid = (total + 127u) / 128u;
        k_rht16_bf16_to_bf16_elem<<<grid, 128u, 0, stream>>>(d_out, d_in, total, K, rht_seed);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool launch_rht16_f16_to_f32_rows(
    float*        d_out,
    const __half* d_in,
    uint32_t      rows,
    uint32_t      K,
    uint32_t      rht_seed,
    cudaStream_t  stream)
{
    if (!d_out || !d_in || rows == 0u || K == 0u || (K & 15u) != 0u) return false;
    const uint64_t total64 = static_cast<uint64_t>(rows) * static_cast<uint64_t>(K);
    if (total64 > 0xFFFFFFFFull) return false;
    const uint32_t total = static_cast<uint32_t>(total64);
    const uint32_t grid  = (total + 127u) / 128u;
    k_rht16_f16_to_f32_elem<<<grid, 128u, 0, stream>>>(d_out, d_in, total, K, rht_seed);
    return cudaGetLastError() == cudaSuccess;
}

bool launch_dense_nvfp4_decode_tc(
    float*         d_out,
    const uint8_t* w_data,
    const uint8_t* w_scale,
    float          global_scale,
    const float*   d_x,
    float*         d_splitk_part,
    uint32_t*      d_splitk_flags,
    uint32_t       T,
    uint32_t       N,
    uint32_t       K,
    cudaStream_t   stream)
{
    if (!d_out || !w_data || !w_scale || !d_x || T == 0u || T > 32u || N == 0u || K == 0u || (K & 15u) != 0u) {
        return false;
    }

    if (T == 1u) {
        const bool x_a16 = ((reinterpret_cast<uintptr_t>(d_x) & 15u) == 0u);
        const bool w_a32 = ((reinterpret_cast<uintptr_t>(w_data) & 31u) == 0u);
        const bool w_a16 = ((reinterpret_cast<uintptr_t>(w_data) & 15u) == 0u);
        const bool s_a4  = ((reinterpret_cast<uintptr_t>(w_scale) & 3u) == 0u);
        const bool s_a2  = ((reinterpret_cast<uintptr_t>(w_scale) & 1u) == 0u);

        if (x_a16 && w_a32 && s_a4 && K == 256u) {
            const uint32_t grid = (N + 31u) / 32u;
            k_dense_nvfp4_t1_shortk<256u><<<grid, 64u, 0, stream>>>(
                d_out, w_data, w_scale, global_scale, d_x, N);
            return cudaGetLastError() == cudaSuccess;
        }
        if (x_a16 && w_a32 && s_a4 && K == 512u) {
            const uint32_t grid = (N + 15u) / 16u;
            k_dense_nvfp4_t1_shortk<512u><<<grid, 128u, 0, stream>>>(
                d_out, w_data, w_scale, global_scale, d_x, N);
            return cudaGetLastError() == cudaSuccess;
        }
        if (x_a16 && N <= 512u && K >= 4096u && (K & 63u) == 0u && w_a32 && s_a4) {
            k_dense_nvfp4_t1_coop<4, true><<<N, 128u, 0, stream>>>(
                d_out, w_data, w_scale, global_scale, d_x, N, K);
            return cudaGetLastError() == cudaSuccess;
        }
        if (x_a16 && N <= 512u && K >= 2048u && (K & 31u) == 0u && w_a16 && s_a2) {
            k_dense_nvfp4_t1_coop<2, false><<<N, 64u, 0, stream>>>(
                d_out, w_data, w_scale, global_scale, d_x, N, K);
            return cudaGetLastError() == cudaSuccess;
        }
        if (x_a16 && w_a32 && s_a4 && K >= 2048u && (K & 2047u) == 0u) {
            const uint32_t grid = (N + 7u) / 8u;
            k_dense_nvfp4_t1_2row_v8<<<grid, 128u, 0, stream>>>(
                d_out, w_data, w_scale, global_scale, d_x, N, K);
            return cudaGetLastError() == cudaSuccess;
        }
        if (x_a16 && w_a16 && s_a2 && K >= 1024u && (K & 31u) == 0u) {
            const uint32_t grid = (N + 7u) / 8u;
            k_dense_nvfp4_t1_2row_v4<<<grid, 128u, 0, stream>>>(
                d_out, w_data, w_scale, global_scale, d_x, N, K);
            return cudaGetLastError() == cudaSuccess;
        }
        const uint32_t grid = (N + 3u) / 4u;
        k_dense_nvfp4_generic<<<grid, 128u, 0, stream>>>(
            d_out, w_data, w_scale, global_scale, d_x, 1u, N, K);
        return cudaGetLastError() == cudaSuccess;
    }

    if (T <= 8u)  return launch_dense_nvfp4_decode_tc_mt<1>(d_out, w_data, w_scale, global_scale, d_x, d_splitk_part, d_splitk_flags, T, N, K, stream);
    if (T <= 16u) return launch_dense_nvfp4_decode_tc_mt<2>(d_out, w_data, w_scale, global_scale, d_x, d_splitk_part, d_splitk_flags, T, N, K, stream);
    if (T <= 24u) return launch_dense_nvfp4_decode_tc_mt<3>(d_out, w_data, w_scale, global_scale, d_x, d_splitk_part, d_splitk_flags, T, N, K, stream);
    return launch_dense_nvfp4_decode_tc_mt<4>(d_out, w_data, w_scale, global_scale, d_x, d_splitk_part, d_splitk_flags, T, N, K, stream);
}

bool launch_dense_nvfp4_shared_gu_swiglu_rht16(
    float*         d_mid_rot,
    const uint8_t* w_gate_data,
    const uint8_t* w_gate_scale,
    float          gate_global_scale,
    const uint8_t* w_up_data,
    const uint8_t* w_up_scale,
    float          up_global_scale,
    const float*   d_x_rot,
    float*         d_splitk_part,
    uint32_t*      d_splitk_flags,
    uint32_t       T,
    uint32_t       N,
    uint32_t       K,
    uint32_t       rht_seed,
    cudaStream_t   stream)
{
    if (!d_mid_rot || !w_gate_data || !w_gate_scale || !w_up_data || !w_up_scale || !d_x_rot ||
        T == 0u || T > 32u || N == 0u || (N & 15u) != 0u || K == 0u || (K & 511u) != 0u) {
        return false;
    }
    if ((((reinterpret_cast<uintptr_t>(d_x_rot) |
           reinterpret_cast<uintptr_t>(w_gate_data) |
           reinterpret_cast<uintptr_t>(w_up_data)) & 15u) != 0u) ||
        (((reinterpret_cast<uintptr_t>(w_gate_scale) |
           reinterpret_cast<uintptr_t>(w_up_scale)) & 1u) != 0u)) {
        return false;
    }

    if (T <= 8u)  return launch_shared_gu_swiglu_rht16_mt<1>(d_mid_rot, w_gate_data, w_gate_scale, gate_global_scale, w_up_data, w_up_scale, up_global_scale, d_x_rot, d_splitk_part, d_splitk_flags, T, N, K, rht_seed, stream);
    if (T <= 16u) return launch_shared_gu_swiglu_rht16_mt<2>(d_mid_rot, w_gate_data, w_gate_scale, gate_global_scale, w_up_data, w_up_scale, up_global_scale, d_x_rot, d_splitk_part, d_splitk_flags, T, N, K, rht_seed, stream);
    if (T <= 24u) return launch_shared_gu_swiglu_rht16_mt<3>(d_mid_rot, w_gate_data, w_gate_scale, gate_global_scale, w_up_data, w_up_scale, up_global_scale, d_x_rot, d_splitk_part, d_splitk_flags, T, N, K, rht_seed, stream);
    return launch_shared_gu_swiglu_rht16_mt<4>(d_mid_rot, w_gate_data, w_gate_scale, gate_global_scale, w_up_data, w_up_scale, up_global_scale, d_x_rot, d_splitk_part, d_splitk_flags, T, N, K, rht_seed, stream);
}

bool launch_rht16_bf16_to_nvfp4_1term_ex(
    const __nv_bfloat16* d_X,
    uint8_t*             x_q_hi,
    uint2*               x_sf_1t_T,
    float*               x_scale2,
    uint32_t             M,
    uint32_t             K,
    uint32_t             rht_seed,
    float                clip_ratio,
    bool                 use_tiled,
    cudaStream_t         stream,
    uint2*               x_sf_1t_rm)
{
    if (!d_X || !x_q_hi || !x_scale2 || M == 0u || K == 0u || (K & 127u) != 0u) return false;
    if (use_tiled && K == 2048u && M >= 512u && x_sf_1t_T != nullptr && x_sf_1t_rm == nullptr) {
        const uint32_t grid = (M + 15u) >> 4;
        k_rht16_bf16_to_nvfp4_1term_k2048_tile16<<<grid, 128u, 0, stream>>>(
            d_X, x_q_hi, x_sf_1t_T, x_scale2, M, rht_seed, clip_ratio);
        return cudaGetLastError() == cudaSuccess;
    }
    const uint32_t n_blk16 = K >> 4;
    if (n_blk16 <= 128u) {
        k_rht16_bf16_to_nvfp4_1term<128u><<<M, 128u, 0, stream>>>(
            d_X, x_q_hi, x_sf_1t_T, x_sf_1t_rm, x_scale2, M, K, rht_seed, clip_ratio);
    } else if (n_blk16 <= 256u) {
        k_rht16_bf16_to_nvfp4_1term<256u><<<M, 256u, 0, stream>>>(
            d_X, x_q_hi, x_sf_1t_T, x_sf_1t_rm, x_scale2, M, K, rht_seed, clip_ratio);
    } else if (n_blk16 <= 512u) {
        k_rht16_bf16_to_nvfp4_1term<512u><<<M, 512u, 0, stream>>>(
            d_X, x_q_hi, x_sf_1t_T, x_sf_1t_rm, x_scale2, M, K, rht_seed, clip_ratio);
    } else {
        k_rht16_bf16_to_nvfp4_1term<256u><<<M, 256u, 0, stream>>>(
            d_X, x_q_hi, x_sf_1t_T, x_sf_1t_rm, x_scale2, M, K, rht_seed, clip_ratio);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool launch_rht16_bf16_to_nvfp4_1term(
    const __nv_bfloat16* d_X,
    uint8_t*             x_q_hi,
    uint2*               x_sf_1t_T,
    float*               x_scale2,
    uint32_t             M,
    uint32_t             K,
    uint32_t             rht_seed,
    cudaStream_t         stream,
    uint2*               x_sf_1t_rm)
{
    /* Empirically optimal on GB10: 1-tok wins when L2-resident (M<=4096), tile16 wins when DRAM-streaming (M>=6144, +8%). */
    const bool use_tiled = dense_rht_quant_tiled_env() && (M >= 6144u);
    return launch_rht16_bf16_to_nvfp4_1term_ex(
        d_X, x_q_hi, x_sf_1t_T, x_scale2, M, K, rht_seed,
        dense_rht_1t_clip_ratio_env(), use_tiled, stream, x_sf_1t_rm);
}

bool launch_rht16_f32_to_nvfp4_1term(
    const float* d_X,
    uint8_t*     x_q_hi,
    uint2*       x_sf_1t_T,
    float*       x_scale2,
    uint32_t     M,
    uint32_t     K,
    uint32_t     rht_seed,
    cudaStream_t stream,
    uint2*       x_sf_1t_rm)
{
    if (!d_X || !x_q_hi || !x_scale2 || M == 0u || K == 0u || (K & 127u) != 0u) return false;
    const uint32_t n_blk16 = K >> 4;
    const float clip = dense_rht_1t_clip_ratio_env();
    if (n_blk16 <= 128u) {
        k_rht16_f32_to_nvfp4_1term<128u><<<M, 128u, 0, stream>>>(
            d_X, x_q_hi, x_sf_1t_T, x_sf_1t_rm, x_scale2, M, K, rht_seed, clip);
    } else if (n_blk16 <= 256u) {
        k_rht16_f32_to_nvfp4_1term<256u><<<M, 256u, 0, stream>>>(
            d_X, x_q_hi, x_sf_1t_T, x_sf_1t_rm, x_scale2, M, K, rht_seed, clip);
    } else if (n_blk16 <= 512u) {
        k_rht16_f32_to_nvfp4_1term<512u><<<M, 512u, 0, stream>>>(
            d_X, x_q_hi, x_sf_1t_T, x_sf_1t_rm, x_scale2, M, K, rht_seed, clip);
    } else {
        k_rht16_f32_to_nvfp4_1term<256u><<<M, 256u, 0, stream>>>(
            d_X, x_q_hi, x_sf_1t_T, x_sf_1t_rm, x_scale2, M, K, rht_seed, clip);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool launch_rht16_f16_to_nvfp4_1term_ex(
    const __half* d_X,
    uint8_t*      x_q_hi,
    uint2*        x_sf_1t_T,
    float*        x_scale2,
    uint32_t      M,
    uint32_t      K,
    uint32_t      rht_seed,
    float         clip_ratio,
    bool          use_tiled,
    cudaStream_t  stream,
    uint2*        x_sf_1t_rm)
{
    if (!d_X || !x_q_hi || !x_scale2 || M == 0u || K == 0u || (K & 127u) != 0u) return false;
    if (use_tiled && K == 4096u && M >= 512u && x_sf_1t_T != nullptr && x_sf_1t_rm == nullptr) {
        const uint32_t grid = (M + 15u) >> 4;
        k_rht16_f16_to_nvfp4_1term_k4096_tile16<<<grid, 256u, 0, stream>>>(
            d_X, x_q_hi, x_sf_1t_T, x_scale2, M, rht_seed, clip_ratio);
        return cudaGetLastError() == cudaSuccess;
    }
    const uint32_t n_blk16 = K >> 4;
    if (n_blk16 <= 128u) {
        k_rht16_f16_to_nvfp4_1term<128u><<<M, 128u, 0, stream>>>(
            d_X, x_q_hi, x_sf_1t_T, x_sf_1t_rm, x_scale2, M, K, rht_seed, clip_ratio);
    } else if (n_blk16 <= 256u) {
        k_rht16_f16_to_nvfp4_1term<256u><<<M, 256u, 0, stream>>>(
            d_X, x_q_hi, x_sf_1t_T, x_sf_1t_rm, x_scale2, M, K, rht_seed, clip_ratio);
    } else if (n_blk16 <= 512u) {
        k_rht16_f16_to_nvfp4_1term<512u><<<M, 512u, 0, stream>>>(
            d_X, x_q_hi, x_sf_1t_T, x_sf_1t_rm, x_scale2, M, K, rht_seed, clip_ratio);
    } else {
        k_rht16_f16_to_nvfp4_1term<256u><<<M, 256u, 0, stream>>>(
            d_X, x_q_hi, x_sf_1t_T, x_sf_1t_rm, x_scale2, M, K, rht_seed, clip_ratio);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool launch_rht16_f16_to_nvfp4_1term(
    const __half* d_X,
    uint8_t*      x_q_hi,
    uint2*        x_sf_1t_T,
    float*        x_scale2,
    uint32_t      M,
    uint32_t      K,
    uint32_t      rht_seed,
    cudaStream_t  stream,
    uint2*        x_sf_1t_rm)
{
    const bool use_tiled = dense_rht_quant_tiled_env() && (M >= 2048u && M <= 6144u);
    return launch_rht16_f16_to_nvfp4_1term_ex(
        d_X, x_q_hi, x_sf_1t_T, x_scale2, M, K, rht_seed,
        dense_rht_1t_clip_ratio_env(), use_tiled, stream, x_sf_1t_rm);
}

bool launch_gdn_out_norm_gate_rht16_nvfp4_1term_ex(
    bool         z_is_bf16,
    bool         o_is_f16,
    bool         is_strip,
    uint8_t*     x_q_hi,
    uint2*       x_sf_1t_T,
    float*       x_scale2,
    uint32_t     M_total,
    const void*  lin_o,
    const void*  z_raw,
    const float* z_w_scales,
    const float* z_x_scales,
    const float* norm_w,
    uint32_t     dst_t0,
    uint32_t     st_T,
    float        eps,
    uint32_t     rht_seed,
    float        clip_ratio,
    bool         use_tiled,
    cudaStream_t stream)
{
    if (st_T == 0u) return true;
    if (!x_q_hi || !x_sf_1t_T || !x_scale2 || !lin_o || !z_raw || !norm_w || M_total == 0u) {
        return false;
    }
    if (use_tiled && st_T >= 128u) {
        const bool use_t16 = (st_T >= 1536u);
        if (use_t16) {
            const uint32_t grid = (st_T + 15u) >> 4;
            if (is_strip) {
                if (z_is_bf16) {
                    k_gdn_out_norm_gate_rht16_nvfp4_1term_tiled<true, true, true, 16u><<<grid, 256u, 0, stream>>>(
                        x_q_hi, x_sf_1t_T, x_scale2, lin_o, z_raw, z_w_scales, z_x_scales, norm_w, dst_t0, st_T, M_total, eps, rht_seed, clip_ratio);
                } else {
                    k_gdn_out_norm_gate_rht16_nvfp4_1term_tiled<false, true, true, 16u><<<grid, 256u, 0, stream>>>(
                        x_q_hi, x_sf_1t_T, x_scale2, lin_o, z_raw, z_w_scales, z_x_scales, norm_w, dst_t0, st_T, M_total, eps, rht_seed, clip_ratio);
                }
            } else if (z_is_bf16 && o_is_f16) {
                k_gdn_out_norm_gate_rht16_nvfp4_1term_tiled<true, true, false, 16u><<<grid, 256u, 0, stream>>>(
                    x_q_hi, x_sf_1t_T, x_scale2, lin_o, z_raw, z_w_scales, z_x_scales, norm_w, dst_t0, st_T, M_total, eps, rht_seed, clip_ratio);
            } else if (z_is_bf16 && !o_is_f16) {
                k_gdn_out_norm_gate_rht16_nvfp4_1term_tiled<true, false, false, 16u><<<grid, 256u, 0, stream>>>(
                    x_q_hi, x_sf_1t_T, x_scale2, lin_o, z_raw, z_w_scales, z_x_scales, norm_w, dst_t0, st_T, M_total, eps, rht_seed, clip_ratio);
            } else if (!z_is_bf16 && o_is_f16) {
                k_gdn_out_norm_gate_rht16_nvfp4_1term_tiled<false, true, false, 16u><<<grid, 256u, 0, stream>>>(
                    x_q_hi, x_sf_1t_T, x_scale2, lin_o, z_raw, z_w_scales, z_x_scales, norm_w, dst_t0, st_T, M_total, eps, rht_seed, clip_ratio);
            } else {
                k_gdn_out_norm_gate_rht16_nvfp4_1term_tiled<false, false, false, 16u><<<grid, 256u, 0, stream>>>(
                    x_q_hi, x_sf_1t_T, x_scale2, lin_o, z_raw, z_w_scales, z_x_scales, norm_w, dst_t0, st_T, M_total, eps, rht_seed, clip_ratio);
            }
        } else {
            const uint32_t grid = (st_T + 3u) >> 2;
            if (is_strip) {
                if (z_is_bf16) {
                    k_gdn_out_norm_gate_rht16_nvfp4_1term_tiled<true, true, true, 4u><<<grid, 256u, 0, stream>>>(
                        x_q_hi, x_sf_1t_T, x_scale2, lin_o, z_raw, z_w_scales, z_x_scales, norm_w, dst_t0, st_T, M_total, eps, rht_seed, clip_ratio);
                } else {
                    k_gdn_out_norm_gate_rht16_nvfp4_1term_tiled<false, true, true, 4u><<<grid, 256u, 0, stream>>>(
                        x_q_hi, x_sf_1t_T, x_scale2, lin_o, z_raw, z_w_scales, z_x_scales, norm_w, dst_t0, st_T, M_total, eps, rht_seed, clip_ratio);
                }
            } else if (z_is_bf16 && o_is_f16) {
                k_gdn_out_norm_gate_rht16_nvfp4_1term_tiled<true, true, false, 4u><<<grid, 256u, 0, stream>>>(
                    x_q_hi, x_sf_1t_T, x_scale2, lin_o, z_raw, z_w_scales, z_x_scales, norm_w, dst_t0, st_T, M_total, eps, rht_seed, clip_ratio);
            } else if (z_is_bf16 && !o_is_f16) {
                k_gdn_out_norm_gate_rht16_nvfp4_1term_tiled<true, false, false, 4u><<<grid, 256u, 0, stream>>>(
                    x_q_hi, x_sf_1t_T, x_scale2, lin_o, z_raw, z_w_scales, z_x_scales, norm_w, dst_t0, st_T, M_total, eps, rht_seed, clip_ratio);
            } else if (!z_is_bf16 && o_is_f16) {
                k_gdn_out_norm_gate_rht16_nvfp4_1term_tiled<false, true, false, 4u><<<grid, 256u, 0, stream>>>(
                    x_q_hi, x_sf_1t_T, x_scale2, lin_o, z_raw, z_w_scales, z_x_scales, norm_w, dst_t0, st_T, M_total, eps, rht_seed, clip_ratio);
            } else {
                k_gdn_out_norm_gate_rht16_nvfp4_1term_tiled<false, false, false, 4u><<<grid, 256u, 0, stream>>>(
                    x_q_hi, x_sf_1t_T, x_scale2, lin_o, z_raw, z_w_scales, z_x_scales, norm_w, dst_t0, st_T, M_total, eps, rht_seed, clip_ratio);
            }
        }
        return cudaGetLastError() == cudaSuccess;
    }

    if (is_strip) {
        if (z_is_bf16) {
            k_gdn_out_norm_gate_rht16_nvfp4_1term<true, true, true><<<st_T, 256u, 0, stream>>>(
                x_q_hi, x_sf_1t_T, x_scale2, lin_o, z_raw, z_w_scales, z_x_scales, norm_w, dst_t0, st_T, M_total, eps, rht_seed, clip_ratio);
        } else {
            k_gdn_out_norm_gate_rht16_nvfp4_1term<false, true, true><<<st_T, 256u, 0, stream>>>(
                x_q_hi, x_sf_1t_T, x_scale2, lin_o, z_raw, z_w_scales, z_x_scales, norm_w, dst_t0, st_T, M_total, eps, rht_seed, clip_ratio);
        }
    } else if (z_is_bf16 && o_is_f16) {
        k_gdn_out_norm_gate_rht16_nvfp4_1term<true, true, false><<<st_T, 256u, 0, stream>>>(
            x_q_hi, x_sf_1t_T, x_scale2, lin_o, z_raw, z_w_scales, z_x_scales, norm_w, dst_t0, st_T, M_total, eps, rht_seed, clip_ratio);
    } else if (z_is_bf16 && !o_is_f16) {
        k_gdn_out_norm_gate_rht16_nvfp4_1term<true, false, false><<<st_T, 256u, 0, stream>>>(
            x_q_hi, x_sf_1t_T, x_scale2, lin_o, z_raw, z_w_scales, z_x_scales, norm_w, dst_t0, st_T, M_total, eps, rht_seed, clip_ratio);
    } else if (!z_is_bf16 && o_is_f16) {
        k_gdn_out_norm_gate_rht16_nvfp4_1term<false, true, false><<<st_T, 256u, 0, stream>>>(
            x_q_hi, x_sf_1t_T, x_scale2, lin_o, z_raw, z_w_scales, z_x_scales, norm_w, dst_t0, st_T, M_total, eps, rht_seed, clip_ratio);
    } else {
        k_gdn_out_norm_gate_rht16_nvfp4_1term<false, false, false><<<st_T, 256u, 0, stream>>>(
            x_q_hi, x_sf_1t_T, x_scale2, lin_o, z_raw, z_w_scales, z_x_scales, norm_w, dst_t0, st_T, M_total, eps, rht_seed, clip_ratio);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool launch_gdn_out_norm_gate_rht16_nvfp4_1term_strip(
    bool          z_is_bf16,
    uint8_t*      x_q_hi,
    uint2*        x_sf_1t_T,
    float*        x_scale2,
    uint32_t      M_total,
    const __half* lin_o_strip,
    const void*   z_raw,
    const float*  z_w_scales,
    const float*  z_x_scales,
    const float*  norm_w,
    uint32_t      dst_t0,
    uint32_t      st_T,
    float         eps,
    uint32_t      rht_seed,
    cudaStream_t  stream)
{
    return launch_gdn_out_norm_gate_rht16_nvfp4_1term_ex(
        z_is_bf16, true, true, x_q_hi, x_sf_1t_T, x_scale2, M_total,
        lin_o_strip, z_raw, z_w_scales, z_x_scales, norm_w,
        dst_t0, st_T, eps, rht_seed, dense_rht_1t_clip_ratio_env(), dense_rht_quant_tiled_env(), stream);
}

bool launch_gdn_out_norm_gate_rht16_nvfp4_1term(
    bool         z_is_bf16,
    bool         o_is_f16,
    uint8_t*     x_q_hi,
    uint2*       x_sf_1t_T,
    float*       x_scale2,
    uint32_t     M_total,
    const void*  lin_o,
    const void*  z_raw,
    const float* z_w_scales,
    const float* z_x_scales,
    const float* norm_w,
    uint32_t     T,
    float        eps,
    uint32_t     rht_seed,
    cudaStream_t stream)
{
    if (T > M_total) return false;
    const bool use_tiled = dense_rht_quant_tiled_env() && (T <= 6144u);
    return launch_gdn_out_norm_gate_rht16_nvfp4_1term_ex(
        z_is_bf16, o_is_f16, false, x_q_hi, x_sf_1t_T, x_scale2, M_total,
        lin_o, z_raw, z_w_scales, z_x_scales, norm_w,
        0u, T, eps, rht_seed, dense_rht_1t_clip_ratio_env(), use_tiled, stream);
}

bool launch_swiglu_rht16_nvfp4_1term_bf16_ex(
    const __nv_bfloat16* d_gate_bf16,
    const __nv_bfloat16* d_up_bf16,
    uint8_t*             x_q_hi,
    uint2*               x_sf_1t_T,
    float*               x_scale2,
    uint32_t             M,
    uint32_t             K,
    uint32_t             rht_seed,
    float                clip_ratio,
    bool                 discard_inputs_l2,
    bool                 use_tiled,
    cudaStream_t         stream)
{
    if (!d_gate_bf16 || !d_up_bf16 || !x_q_hi || !x_sf_1t_T || !x_scale2 || M == 0u || K == 0u || (K & 127u) != 0u) {
        return false;
    }
    if (K == 512u &&
        (((reinterpret_cast<uintptr_t>(d_gate_bf16) | reinterpret_cast<uintptr_t>(d_up_bf16)) & 31u) == 0u)) {
        if (use_tiled && M >= 512u) {
            const uint32_t grid = (M + 15u) >> 4;
            k_swiglu_rht16_nvfp4_1term_bf16_k512_tile16<<<grid, 128u, 0, stream>>>(
                d_gate_bf16, d_up_bf16, x_q_hi, x_sf_1t_T, x_scale2, M, rht_seed, discard_inputs_l2, clip_ratio);
            return cudaGetLastError() == cudaSuccess;
        }
        const uint32_t grid = (M + 3u) / 4u;
        k_swiglu_rht16_nvfp4_1term_bf16_k512<<<grid, 128u, 0, stream>>>(
            d_gate_bf16, d_up_bf16, x_q_hi, x_sf_1t_T, x_scale2, M, rht_seed, discard_inputs_l2, clip_ratio);
        return cudaGetLastError() == cudaSuccess;
    }
    const uint32_t n_blk16 = K >> 4;
    if (n_blk16 <= 128u) {
        k_swiglu_rht16_nvfp4_1term_bf16_gen<128u><<<M, 128u, 0, stream>>>(
            d_gate_bf16, d_up_bf16, x_q_hi, x_sf_1t_T, x_scale2, M, K, rht_seed, clip_ratio);
    } else if (n_blk16 <= 256u) {
        k_swiglu_rht16_nvfp4_1term_bf16_gen<256u><<<M, 256u, 0, stream>>>(
            d_gate_bf16, d_up_bf16, x_q_hi, x_sf_1t_T, x_scale2, M, K, rht_seed, clip_ratio);
    } else if (n_blk16 <= 512u) {
        k_swiglu_rht16_nvfp4_1term_bf16_gen<512u><<<M, 512u, 0, stream>>>(
            d_gate_bf16, d_up_bf16, x_q_hi, x_sf_1t_T, x_scale2, M, K, rht_seed, clip_ratio);
    } else {
        return false;
    }
    return cudaGetLastError() == cudaSuccess;
}

bool launch_swiglu_rht16_nvfp4_1term_bf16(
    const __nv_bfloat16* d_gate_bf16,
    const __nv_bfloat16* d_up_bf16,
    uint8_t*             x_q_hi,
    uint2*               x_sf_1t_T,
    float*               x_scale2,
    uint32_t             M,
    uint32_t             K,
    uint32_t             rht_seed,
    cudaStream_t         stream,
    bool                 discard_inputs_l2)
{
    /* Single-warp/token k512 stays 100% L2-hot (~1,259 GB/s on GB10); tile16 available via _ex. */
    return launch_swiglu_rht16_nvfp4_1term_bf16_ex(
        d_gate_bf16, d_up_bf16, x_q_hi, x_sf_1t_T, x_scale2, M, K, rht_seed,
        dense_rht_1t_clip_ratio_env(), discard_inputs_l2, false, stream);
}

bool launch_swizzle_nvfp4_scales_rm_to_128x4(
    const uint8_t* d_rm_scales,
    uint8_t*       d_swizzled_scales,
    uint32_t       N,
    uint32_t       K,
    cudaStream_t   stream)
{
    if (!d_rm_scales || !d_swizzled_scales || N == 0u || K == 0u || (K & 15u) != 0u) return false;
    const uint32_t Np     = (N + 127u) & ~127u;
    const uint32_t Kp     = (K + 63u) & ~63u;
    const uint32_t J_rm   = K >> 4;
    const uint32_t J_p    = Kp >> 4;
    const uint32_t j4_tot = J_p >> 2;
    const dim3     grid((j4_tot + 31u) / 32u, (Np + 7u) / 8u);
    k_swizzle_nvfp4_scales_rm_to_128x4<<<grid, 256u, 0, stream>>>(
        d_rm_scales, d_swizzled_scales, N, Np, J_rm, J_p);
    return cudaGetLastError() == cudaSuccess;
}

bool launch_transpose_nvfp4_scales_rm_to_wsf_T(
    const uint8_t* d_rm_scales,
    uint2*         d_wsf_T,
    uint32_t       N,
    uint32_t       K,
    cudaStream_t   stream)
{
    return nv4::transpose_nvfp4_wsf<nv4::WeightScaleLayout::LinearRowMajor>(
        d_rm_scales, d_wsf_T, N, K, stream) == cudaSuccess;
}

size_t dense_rht_nvfp4_wsf_T_bytes(uint32_t N, uint32_t K) {
    return static_cast<size_t>(K >> 7) * static_cast<size_t>(N) * sizeof(uint2);
}

static constexpr uint32_t kQwen4Dense1t16wSmemBytes    = 49408u; /* 3-stage BN=128 TMA (49,152 B) + mbar -> 2 CTAs/SM (98.8 KiB <= 99 KiB)! */
static constexpr uint32_t kQwen4Dense1tBn2563sSmemBytes = 73856u; /* 3-stage BN=256 TMA (73,728 B) + mbar -> 1 CTA/SM (72.1 KiB <= 99 KiB)! */

static __device__ __forceinline__ void st_evict_first_256b_u4(void* ptr, uint64_t pol, uint4 lo, uint4 hi) {
#if SPARKLES_HAS_L2_CACHE_HINT
    asm volatile("st.global.L1::no_allocate.L2::cache_hint.v8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8}, %9;"
                 :: "l"(ptr), "r"(lo.x), "r"(lo.y), "r"(lo.z), "r"(lo.w),
                    "r"(hi.x), "r"(hi.y), "r"(hi.z), "r"(hi.w), "l"(pol) : "memory");
#else
    (void)pol;
    uint4* p = reinterpret_cast<uint4*>(ptr);
    p[0] = lo;
    p[1] = hi;
#endif
}

template <bool W_STAT>
static __device__ __forceinline__ void dense_rht_cta_swizzle(
    uint32_t N, uint32_t& bn_idx, uint32_t& bm_idx)
{
    const uint32_t n_tiles = gridDim.x;
    const uint32_t m_tiles = gridDim.y;
    const uint32_t flat    = blockIdx.y * n_tiles + blockIdx.x;
    if constexpr (W_STAT) {
        const uint32_t grp_n         = (N >= 12288u) ? 4u : 8u;
        const uint32_t tiles_per_grp = m_tiles * grp_n;
        const uint32_t grp_id        = flat / tiles_per_grp;
        const uint32_t rem           = flat - grp_id * tiles_per_grp;
        const uint32_t n_base        = grp_id * grp_n;
        const uint32_t grp_h         = (n_tiles - n_base < grp_n) ? (n_tiles - n_base) : grp_n;
        bm_idx                       = rem / grp_h;
        bn_idx                       = n_base + (rem - bm_idx * grp_h);
    } else {
        const uint32_t grp_m         = 32u;
        const uint32_t tiles_per_grp = n_tiles * grp_m;
        const uint32_t grp_id        = flat / tiles_per_grp;
        const uint32_t rem           = flat - grp_id * tiles_per_grp;
        const uint32_t m_base        = grp_id * grp_m;
        const uint32_t grp_w         = (m_tiles - m_base < grp_m) ? (m_tiles - m_base) : grp_m;
        bn_idx                       = rem / grp_w;
        bm_idx                       = m_base + (rem - bn_idx * grp_w);
    }
}

static __device__ __forceinline__ uint2 ld_ro_u2(const uint2* ptr) {
    uint2 v;
    asm volatile("ld.global.nc.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(ptr));
    return v;
}

/* Sprint 34C / 38C: 16-Warp/SM (256 threads x 2 CTAs/SM, REG <= 128) 3-Stage TMA Dense 1-Term NVFP4 GEMM.
 * Upgraded in Sprint 38C with direction-aware L2 policy (W_STAT=true keeps smaller W hot in L2 for
 * N < M shapes like gdn_out/qsa_o/sh_down/sh_gu; W_STAT=false keeps X hot for wide N >= M shapes)
 * plus L2::evict_first on streaming scale tables and STG.256 L2::evict_first epilogue. */
template <bool ST_EF, bool W_STAT>
__global__ void __launch_bounds__(256, 2) k_qwen4_dense_nvfp4_1term_16w(
    const __grid_constant__ CUtensorMap tmapW,
    const __grid_constant__ CUtensorMap tmapXh,
    const uint2* __restrict__ W_sf_T,
    const uint2* __restrict__ X_sf_1t_T,
    const float* __restrict__ X_scale2,
    __nv_bfloat16* __restrict__ Y_bf16,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    float alpha_scale,
    uint32_t pdl_flags,
    const uint8_t* __restrict__ X_qh_disc,
    uint32_t* __restrict__ d_bm_done,
    uint32_t allow_h1)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    constexpr uint32_t kWBytes  = 8192u;
    constexpr uint32_t kXBytes  = 8192u;
    constexpr uint32_t kTxBytes = 16384u;

    uint32_t bn_idx, bm_idx;
    dense_rht_cta_swizzle<W_STAT>(N, bn_idx, bm_idx);

    const uint32_t bn0  = bn_idx * 128u;
    const uint32_t bm0  = bm_idx * 128u;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t wn   = warp >> 2; /* 0..1 -> 64 W-rows/warp */
    const uint32_t wm   = warp & 3u; /* 0..3 -> 32 tokens/warp */
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    extern __shared__ __align__(1024) uint8_t dsm[];
    struct Sm {
        union {
            struct {
                alignas(128) uint4 s_xh[3][128][4]; /* 24,576 B */
                alignas(128) uint4 s_w[3][128][4];  /* 24,576 B */
            } p;
            struct {
                alignas(128) __nv_bfloat16 s_out[128][136]; /* 34,816 B */
                alignas(16)  float         s_xs2[128];      /*    512 B */
            } e;
        } u;
        uint64_t mb[3];
        uint64_t mb_early;
        uint32_t s_is_last;
    };
    static_assert(sizeof(Sm) <= kQwen4Dense1t16wSmemBytes, "Dense 1T 16w SMEM exceeds 2-CTA/SM budget");
    Sm& sm = *reinterpret_cast<Sm*>(dsm);

    const uint32_t n_k128 = K >> 7;
    const bool     use_h1 = (allow_h1 != 0u) && (K <= 4096u);
    const uint64_t h_ef   = use_h1 ? l2_evict_first_policy() : 0ull;
    const uint64_t h_el   = (tid == 0u && use_h1) ? nv4::detail::l2_evict_last_policy() : 0ull;
    const uint64_t h_w    = W_STAT ? h_el : h_ef;
    const uint64_t h_x    = W_STAT ? h_ef : h_el;

    if (tid == 0u) {
        nv4::detail::mbar_init(&sm.mb[0], 1u);
        nv4::detail::mbar_init(&sm.mb[1], 1u);
        nv4::detail::mbar_init(&sm.mb[2], 1u);
        nv4::detail::mbar_init(&sm.mb_early, 1u);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();

    if (n_k128 > 0u && tid == 0u) {
        nv4::detail::mbar_expect_tx(&sm.mb_early, kWBytes);
        if (use_h1) {
            nv4::detail::tma_load_2d_hint(&sm.u.p.s_w[0][0][0], &tmapW, &sm.mb_early, 0, static_cast<int32_t>(bn0), h_w);
        } else {
            nv4::detail::tma_load_2d(&sm.u.p.s_w[0][0][0], &tmapW, &sm.mb_early, 0, static_cast<int32_t>(bn0));
        }
    }

    nv4::detail::pdl_wait_flags(pdl_flags);

    auto issue_both = [&](uint32_t st, uint32_t k128) {
        if (tid == 0u) {
            nv4::detail::mbar_expect_tx(&sm.mb[st], kTxBytes);
            const int32_t kc = static_cast<int32_t>(k128 << 6);
            if (use_h1) {
                nv4::detail::tma_load_2d_hint(&sm.u.p.s_xh[st][0][0], &tmapXh, &sm.mb[st], kc, static_cast<int32_t>(bm0), h_x);
                nv4::detail::tma_load_2d_hint(&sm.u.p.s_w[st][0][0],  &tmapW,  &sm.mb[st], kc, static_cast<int32_t>(bn0), h_w);
            } else {
                nv4::detail::tma_load_2d(&sm.u.p.s_xh[st][0][0], &tmapXh, &sm.mb[st], kc, static_cast<int32_t>(bm0));
                nv4::detail::tma_load_2d(&sm.u.p.s_w[st][0][0],  &tmapW,  &sm.mb[st], kc, static_cast<int32_t>(bn0));
            }
        }
    };

    if (n_k128 > 0u && tid == 0u) {
        nv4::detail::mbar_expect_tx(&sm.mb[0], kXBytes);
        if (use_h1) {
            nv4::detail::tma_load_2d_hint(&sm.u.p.s_xh[0][0][0], &tmapXh, &sm.mb[0], 0, static_cast<int32_t>(bm0), h_x);
        } else {
            nv4::detail::tma_load_2d(&sm.u.p.s_xh[0][0][0], &tmapXh, &sm.mb[0], 0, static_cast<int32_t>(bm0));
        }
    }
    if (n_k128 > 1u) issue_both(1u, 1u);

    float d0[4][4], d1[4][4], d2[4][4], d3[4][4];
    #pragma unroll
    for (int im = 0; im < 4; ++im) {
        #pragma unroll
        for (int in = 0; in < 4; ++in) {
            d0[im][in] = 0.0f; d1[im][in] = 0.0f; d2[im][in] = 0.0f; d3[im][in] = 0.0f;
        }
    }

    const bool     wm_active     = (bm0 + wm * 32u < M);
    const uint32_t ldm_tok_local = (lane & 7u) + ((lane >> 4) * 8u);
    const uint32_t ldm_c4_half   = (lane >> 3) & 1u;
    const uint32_t ldm_w_row0    = wn * 64u + (lane & 15u);
    const uint32_t ldm_w_c4_off  = (lane >> 4) & 1u;
    const uint32_t r0            = bn0 + wn * 64u + g + ((t & 1u) ? 8u : 0u);
    const bool     vt            = (t < 2u);
    const uint32_t t0            = bm0 + wm * 32u + t * 8u + g;
    const uint32_t x0            = wm * 32u + ldm_tok_local;

    auto ld_wsf = [&](const uint2* p) -> uint2 {
        if constexpr (!W_STAT) return use_h1 ? ld_evict_first_u2(p, h_ef) : ld_ro_u2(p);
        else                   return ld_ro_u2(p);
    };
    auto ld_xsf = [&](const uint2* p) -> uint2 {
        if constexpr (W_STAT)  return use_h1 ? ld_evict_first_u2(p, h_ef) : ld_ro_u2(p);
        else                   return ld_ro_u2(p);
    };

    uint2 sfa0 = (n_k128 > 0u && vt && r0 < N)       ? ld_wsf(&W_sf_T[r0])       : make_uint2(0u, 0u);
    uint2 sfa1 = (n_k128 > 0u && vt && r0 + 16u < N) ? ld_wsf(&W_sf_T[r0 + 16u]) : make_uint2(0u, 0u);
    uint2 sfa2 = (n_k128 > 0u && vt && r0 + 32u < N) ? ld_wsf(&W_sf_T[r0 + 32u]) : make_uint2(0u, 0u);
    uint2 sfa3 = (n_k128 > 0u && vt && r0 + 48u < N) ? ld_wsf(&W_sf_T[r0 + 48u]) : make_uint2(0u, 0u);
    uint2 sfb0 = (n_k128 > 0u && t0 < M)             ? ld_xsf(&X_sf_1t_T[t0])    : make_uint2(0u, 0u);

    uint32_t ph_mask = 0u;
    uint32_t st      = 0u;
    uint32_t st2     = 2u;
    for (uint32_t k128 = 0u; k128 < n_k128; ++k128) {
        if (k128 + 2u < n_k128) issue_both(st2, k128 + 2u);
        if (k128 == 0u) nv4::detail::mbar_wait(&sm.mb_early, 0u);
        nv4::detail::mbar_wait(&sm.mb[st], (ph_mask >> st) & 1u);
        ph_mask ^= (1u << st);

        uint32_t a0[4], a1[4], a2[4], a3[4];
        uint32_t bh0 = 0u, bh1 = 0u, bh2 = 0u, bh3 = 0u;
        uint32_t bn0_r = 0u, bn1_r = 0u, bn2_r = 0u, bn3_r = 0u;
        const uint32_t c4w = 2u + ldm_w_c4_off;
        const uint32_t c4x = 2u + ldm_c4_half;

        if (wm_active) {
            const uint32_t sfa_x[4] = {sfa0.x, sfa1.x, sfa2.x, sfa3.x};
            nv4::detail::ldmatrix_x4(a0[0], a1[0], a2[0], a3[0], &sm.u.p.s_w[st][ldm_w_row0 +  0u][nv4::detail::swiz_w64_u4(ldm_w_row0 +  0u, ldm_w_c4_off)]);
            nv4::detail::ldmatrix_x4(a0[1], a1[1], a2[1], a3[1], &sm.u.p.s_w[st][ldm_w_row0 + 16u][nv4::detail::swiz_w64_u4(ldm_w_row0 + 16u, ldm_w_c4_off)]);
            nv4::detail::ldmatrix_x4(bh0, bh1, bh2, bh3,         &sm.u.p.s_xh[st][x0 +  0u][nv4::detail::swiz_w64_u4(x0 +  0u, ldm_c4_half)]);
            nv4::detail::ldmatrix_x4(a0[2], a1[2], a2[2], a3[2], &sm.u.p.s_w[st][ldm_w_row0 + 32u][nv4::detail::swiz_w64_u4(ldm_w_row0 + 32u, ldm_w_c4_off)]);
            nv4::detail::ldmatrix_x4(a0[3], a1[3], a2[3], a3[3], &sm.u.p.s_w[st][ldm_w_row0 + 48u][nv4::detail::swiz_w64_u4(ldm_w_row0 + 48u, ldm_w_c4_off)]);
            nv4::detail::ldmatrix_x4(bn0_r, bn1_r, bn2_r, bn3_r, &sm.u.p.s_xh[st][x0 + 16u][nv4::detail::swiz_w64_u4(x0 + 16u, ldm_c4_half)]);

            #pragma unroll
            for (int im = 0; im < 4; ++im) {
                nv4::detail::mma_m16n8k64_nvf4_ue4m3<0u>(d0[im][0], d1[im][0], d2[im][0], d3[im][0], a0[im], a1[im], a2[im], a3[im], bh0, bh1, sfa_x[im], sfb0.x);
                nv4::detail::mma_m16n8k64_nvf4_ue4m3<1u>(d0[im][1], d1[im][1], d2[im][1], d3[im][1], a0[im], a1[im], a2[im], a3[im], bh2, bh3, sfa_x[im], sfb0.x);
            }
            nv4::detail::ldmatrix_x4(bh0, bh1, bh2, bh3, &sm.u.p.s_xh[st][x0 + 0u][nv4::detail::swiz_w64_u4(x0 + 0u, c4x)]);
            #pragma unroll
            for (int im = 0; im < 4; ++im) {
                nv4::detail::mma_m16n8k64_nvf4_ue4m3<2u>(d0[im][2], d1[im][2], d2[im][2], d3[im][2], a0[im], a1[im], a2[im], a3[im], bn0_r, bn1_r, sfa_x[im], sfb0.x);
                nv4::detail::mma_m16n8k64_nvf4_ue4m3<3u>(d0[im][3], d1[im][3], d2[im][3], d3[im][3], a0[im], a1[im], a2[im], a3[im], bn2_r, bn3_r, sfa_x[im], sfb0.x);
                const uint32_t rw = ldm_w_row0 + static_cast<uint32_t>(im) * 16u;
                nv4::detail::ldmatrix_x4(a0[im], a1[im], a2[im], a3[im], &sm.u.p.s_w[st][rw][nv4::detail::swiz_w64_u4(rw, c4w)]);
            }
        }

        const bool   has_n = (k128 + 1u < n_k128);
        const size_t nk    = static_cast<size_t>(k128 + 1u);
        const uint2  n_a0  = (has_n && vt && r0 < N)       ? ld_wsf(&W_sf_T[nk * N + r0])       : make_uint2(0u, 0u);
        const uint2  n_a1  = (has_n && vt && r0 + 16u < N) ? ld_wsf(&W_sf_T[nk * N + r0 + 16u]) : make_uint2(0u, 0u);
        const uint2  n_a2  = (has_n && vt && r0 + 32u < N) ? ld_wsf(&W_sf_T[nk * N + r0 + 32u]) : make_uint2(0u, 0u);
        const uint2  n_a3  = (has_n && vt && r0 + 48u < N) ? ld_wsf(&W_sf_T[nk * N + r0 + 48u]) : make_uint2(0u, 0u);
        const uint2  n_b0  = (has_n && t0 < M)             ? ld_xsf(&X_sf_1t_T[nk * M + t0])    : make_uint2(0u, 0u);

        if (wm_active) {
            const uint32_t sfa_y[4] = {sfa0.y, sfa1.y, sfa2.y, sfa3.y};
            nv4::detail::ldmatrix_x4(bn0_r, bn1_r, bn2_r, bn3_r, &sm.u.p.s_xh[st][x0 + 16u][nv4::detail::swiz_w64_u4(x0 + 16u, c4x)]);
            #pragma unroll
            for (int im = 0; im < 4; ++im) {
                nv4::detail::mma_m16n8k64_nvf4_ue4m3<0u>(d0[im][0], d1[im][0], d2[im][0], d3[im][0], a0[im], a1[im], a2[im], a3[im], bh0, bh1, sfa_y[im], sfb0.y);
                nv4::detail::mma_m16n8k64_nvf4_ue4m3<1u>(d0[im][1], d1[im][1], d2[im][1], d3[im][1], a0[im], a1[im], a2[im], a3[im], bh2, bh3, sfa_y[im], sfb0.y);
            }
            #pragma unroll
            for (int im = 0; im < 4; ++im) {
                nv4::detail::mma_m16n8k64_nvf4_ue4m3<2u>(d0[im][2], d1[im][2], d2[im][2], d3[im][2], a0[im], a1[im], a2[im], a3[im], bn0_r, bn1_r, sfa_y[im], sfb0.y);
                nv4::detail::mma_m16n8k64_nvf4_ue4m3<3u>(d0[im][3], d1[im][3], d2[im][3], d3[im][3], a0[im], a1[im], a2[im], a3[im], bn2_r, bn3_r, sfa_y[im], sfb0.y);
            }
        }
        __syncthreads();
        sfa0 = n_a0; sfa1 = n_a1; sfa2 = n_a2; sfa3 = n_a3;
        sfb0 = n_b0;
        st2 = st;
        st  = (st == 2u) ? 0u : (st + 1u);
    }

    if (tid < 128u) {
        sm.u.e.s_xs2[tid] = (bm0 + tid < M) ? (pdl_load_dep_f32(&X_scale2[bm0 + tid]) * alpha_scale) : 0.0f;
    }
    if (tid == 0u) {
        sm.s_is_last = (d_bm_done != nullptr &&
                        nv4::detail::atom_global_acq_rel_add_u32(&d_bm_done[bm_idx], 1u) == (gridDim.x - 1u)) ? 1u : 0u;
    }
    __syncthreads();

    if (wm_active) {
        #pragma unroll
        for (uint32_t im = 0u; im < 4u; ++im) {
            const uint32_t rr0 = wn * 64u + im * 16u + g;
            const uint32_t rr1 = rr0 + 8u;
            #pragma unroll
            for (uint32_t in = 0u; in < 4u; ++in) {
                const uint32_t ta = wm * 32u + in * 8u + t * 2u;
                const uint32_t tb = ta + 1u;
                const float sa    = sm.u.e.s_xs2[ta];
                const float sb    = sm.u.e.s_xs2[tb];
                sm.u.e.s_out[ta][rr0] = __float2bfloat16_rn(d0[im][in] * sa);
                sm.u.e.s_out[tb][rr0] = __float2bfloat16_rn(d1[im][in] * sb);
                sm.u.e.s_out[ta][rr1] = __float2bfloat16_rn(d2[im][in] * sa);
                sm.u.e.s_out[tb][rr1] = __float2bfloat16_rn(d3[im][in] * sb);
            }
        }
    }
    __syncthreads();

    const uint64_t y_ef = ST_EF ? l2_evict_first_policy() : 0ull;
    const bool vec256_ok = ((N & 15u) == 0u) && ((reinterpret_cast<uintptr_t>(Y_bf16) & 31u) == 0u);
    const uint32_t col16 = (lane & 7u) * 16u;
    const uint32_t r_sub = (lane >> 3);
    const uint32_t gn    = bn0 + col16;
    #pragma unroll
    for (uint32_t iter = 0u; iter < 4u; ++iter) {
        const uint32_t tok = iter * 32u + warp * 4u + r_sub;
        const uint32_t gt  = bm0 + tok;
        if (gt < M && gn < N) {
            __nv_bfloat16* dst = Y_bf16 + static_cast<size_t>(gt) * N + gn;
            if (vec256_ok && gn + 16u <= N) {
                const uint4 lo = *reinterpret_cast<const uint4*>(&sm.u.e.s_out[tok][col16]);
                const uint4 hi = *reinterpret_cast<const uint4*>(&sm.u.e.s_out[tok][col16 + 8u]);
                if constexpr (ST_EF) {
                    st_evict_first_256b_u4(dst, y_ef, lo, hi);
                } else {
                    uint4* d4 = reinterpret_cast<uint4*>(dst);
                    d4[0] = lo;
                    d4[1] = hi;
                }
            } else {
                #pragma unroll 1
                for (uint32_t j = 0u; j < 16u && gn + j < N; ++j) {
                    dst[j] = sm.u.e.s_out[tok][col16 + j];
                }
            }
        }
    }

    if (X_qh_disc != nullptr && sm.s_is_last != 0u) {
        const uint32_t m_rem = (bm0 < M) ? min(128u, M - bm0) : 0u;
        const uint32_t row_lines = (K >> 1) >> 7;
        const uint32_t tot_lines = m_rem * row_lines;
        const uint8_t* base_qh = X_qh_disc + static_cast<size_t>(bm0) * (K >> 1);
        for (uint32_t li = tid; li < tot_lines; li += 256u) {
            l2_discard_128b(base_qh + static_cast<size_t>(li) * 128ull);
        }
    }
    nv4::detail::pdl_signal_flags(pdl_flags);
#else
    (void)tmapW; (void)tmapXh; (void)W_sf_T; (void)X_sf_1t_T; (void)X_scale2;
    (void)Y_bf16; (void)M; (void)N; (void)K; (void)alpha_scale; (void)pdl_flags;
    (void)X_qh_disc; (void)d_bm_done; (void)allow_h1;
#endif
}

/* Sprint 38C: 3-Stage TMA BN=256 BM=128 Dense 1-Term NVFP4 OMMA.SF.16864 GEMM (256 threads, 72.1 KiB SMEM).
 * Halves X TMA/L2 traffic vs BN=128, doubles OMMA/sync compute density (64 OMMA.SF/K-step/warp),
 * uses 3-stage TMA overlap (vs 2-stage core), direction-aware L2 policy + L2::evict_first scales,
 * and 256-bit STG.256 L2::evict_first epilogue to push GB10 toward its 368-400 TF roof. */
template <bool ST_EF, bool W_STAT>
__global__ void __launch_bounds__(256, 1) k_qwen4_dense_nvfp4_1term_bn256_3s(
    const __grid_constant__ CUtensorMap tmapW,
    const __grid_constant__ CUtensorMap tmapXh,
    const uint2* __restrict__ W_sf_T,
    const uint2* __restrict__ X_sf_1t_T,
    const float* __restrict__ X_scale2,
    __nv_bfloat16* __restrict__ Y_bf16,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    float alpha_scale,
    uint32_t pdl_flags,
    const uint8_t* __restrict__ X_qh_disc,
    uint32_t* __restrict__ d_bm_done,
    uint32_t allow_h1)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    constexpr uint32_t kWBytes  = 16384u;
    constexpr uint32_t kXBytes  = 8192u;
    constexpr uint32_t kTxBytes = 24576u;

    uint32_t bn_idx, bm_idx;
    dense_rht_cta_swizzle<W_STAT>(N, bn_idx, bm_idx);

    const uint32_t bn0  = bn_idx * 256u;
    const uint32_t bm0  = bm_idx * 128u;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t wn   = warp >> 1; /* 0..3 -> 64 W-rows/warp (256 total) */
    const uint32_t wm   = warp & 1u; /* 0..1 -> 64 M-tokens/warp (128 total) */
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    extern __shared__ __align__(1024) uint8_t dsm[];
    struct Sm {
        union {
            struct {
                alignas(128) uint4 s_xh[3][128][4]; /* 24,576 B */
                alignas(128) uint4 s_w[3][256][4];  /* 49,152 B */
            } p;
            struct {
                alignas(128) __nv_bfloat16 s_out[128][264]; /* 67,584 B */
                alignas(16)  float         s_xs2[128];      /*    512 B */
            } e;
        } u;
        uint64_t mb[3];
        uint64_t mb_early;
        uint32_t s_is_last;
    };
    static_assert(sizeof(Sm) <= kQwen4Dense1tBn2563sSmemBytes, "Dense 1T BN256-3S SMEM exceeds budget");
    Sm& sm = *reinterpret_cast<Sm*>(dsm);

    const uint32_t n_k128 = K >> 7;
    const bool     use_h1 = (allow_h1 != 0u) && (K <= 4096u);
    const uint64_t h_ef   = use_h1 ? l2_evict_first_policy() : 0ull;
    const uint64_t h_el   = (tid == 0u && use_h1) ? nv4::detail::l2_evict_last_policy() : 0ull;
    const uint64_t h_w    = W_STAT ? h_el : h_ef;
    const uint64_t h_x    = W_STAT ? h_ef : h_el;

    if (tid == 0u) {
        nv4::detail::mbar_init(&sm.mb[0], 1u);
        nv4::detail::mbar_init(&sm.mb[1], 1u);
        nv4::detail::mbar_init(&sm.mb[2], 1u);
        nv4::detail::mbar_init(&sm.mb_early, 1u);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();

    if (n_k128 > 0u && tid == 0u) {
        nv4::detail::mbar_expect_tx(&sm.mb_early, kWBytes);
        if (use_h1) {
            nv4::detail::tma_load_2d_hint(&sm.u.p.s_w[0][0][0],   &tmapW, &sm.mb_early, 0, static_cast<int32_t>(bn0),        h_w);
            nv4::detail::tma_load_2d_hint(&sm.u.p.s_w[0][128][0], &tmapW, &sm.mb_early, 0, static_cast<int32_t>(bn0 + 128u), h_w);
        } else {
            nv4::detail::tma_load_2d(&sm.u.p.s_w[0][0][0],   &tmapW, &sm.mb_early, 0, static_cast<int32_t>(bn0));
            nv4::detail::tma_load_2d(&sm.u.p.s_w[0][128][0], &tmapW, &sm.mb_early, 0, static_cast<int32_t>(bn0 + 128u));
        }
    }

    nv4::detail::pdl_wait_flags(pdl_flags);

    auto issue_both = [&](uint32_t st, uint32_t k128) {
        if (tid == 0u) {
            nv4::detail::mbar_expect_tx(&sm.mb[st], kTxBytes);
            const int32_t kc = static_cast<int32_t>(k128 << 6);
            if (use_h1) {
                nv4::detail::tma_load_2d_hint(&sm.u.p.s_xh[st][0][0],  &tmapXh, &sm.mb[st], kc, static_cast<int32_t>(bm0),        h_x);
                nv4::detail::tma_load_2d_hint(&sm.u.p.s_w[st][0][0],   &tmapW,  &sm.mb[st], kc, static_cast<int32_t>(bn0),        h_w);
                nv4::detail::tma_load_2d_hint(&sm.u.p.s_w[st][128][0], &tmapW,  &sm.mb[st], kc, static_cast<int32_t>(bn0 + 128u), h_w);
            } else {
                nv4::detail::tma_load_2d(&sm.u.p.s_xh[st][0][0],  &tmapXh, &sm.mb[st], kc, static_cast<int32_t>(bm0));
                nv4::detail::tma_load_2d(&sm.u.p.s_w[st][0][0],   &tmapW,  &sm.mb[st], kc, static_cast<int32_t>(bn0));
                nv4::detail::tma_load_2d(&sm.u.p.s_w[st][128][0], &tmapW,  &sm.mb[st], kc, static_cast<int32_t>(bn0 + 128u));
            }
        }
    };

    if (n_k128 > 0u && tid == 0u) {
        nv4::detail::mbar_expect_tx(&sm.mb[0], kXBytes);
        if (use_h1) {
            nv4::detail::tma_load_2d_hint(&sm.u.p.s_xh[0][0][0], &tmapXh, &sm.mb[0], 0, static_cast<int32_t>(bm0), h_x);
        } else {
            nv4::detail::tma_load_2d(&sm.u.p.s_xh[0][0][0], &tmapXh, &sm.mb[0], 0, static_cast<int32_t>(bm0));
        }
    }
    if (n_k128 > 1u) issue_both(1u, 1u);

    float d0[4][8], d1[4][8], d2[4][8], d3[4][8];
    #pragma unroll
    for (int im = 0; im < 4; ++im) {
        #pragma unroll
        for (int in = 0; in < 8; ++in) {
            d0[im][in] = 0.0f; d1[im][in] = 0.0f; d2[im][in] = 0.0f; d3[im][in] = 0.0f;
        }
    }

    const bool     wm_active     = (bm0 + wm * 64u < M);
    const uint32_t ldm_tok_local = (lane & 7u) + ((lane >> 4) * 8u);
    const uint32_t ldm_c4_half   = (lane >> 3) & 1u;
    const uint32_t ldm_w_row0    = wn * 64u + (lane & 15u);
    const uint32_t ldm_w_c4_off  = (lane >> 4) & 1u;
    const uint32_t r0            = bn0 + wn * 64u + g + ((t & 1u) ? 8u : 0u);
    const bool     vt            = (t < 2u);
    const uint32_t t0            = bm0 + wm * 64u + t * 8u + g;
    const uint32_t t1            = t0 + 32u;
    const uint32_t x0            = wm * 64u + ldm_tok_local;

    auto ld_wsf = [&](const uint2* p) -> uint2 {
        if constexpr (!W_STAT) return use_h1 ? ld_evict_first_u2(p, h_ef) : ld_ro_u2(p);
        else                   return ld_ro_u2(p);
    };
    auto ld_xsf = [&](const uint2* p) -> uint2 {
        if constexpr (W_STAT)  return use_h1 ? ld_evict_first_u2(p, h_ef) : ld_ro_u2(p);
        else                   return ld_ro_u2(p);
    };

    uint2 sfa0 = (n_k128 > 0u && vt && r0 < N)       ? ld_wsf(&W_sf_T[r0])       : make_uint2(0u, 0u);
    uint2 sfa1 = (n_k128 > 0u && vt && r0 + 16u < N) ? ld_wsf(&W_sf_T[r0 + 16u]) : make_uint2(0u, 0u);
    uint2 sfa2 = (n_k128 > 0u && vt && r0 + 32u < N) ? ld_wsf(&W_sf_T[r0 + 32u]) : make_uint2(0u, 0u);
    uint2 sfa3 = (n_k128 > 0u && vt && r0 + 48u < N) ? ld_wsf(&W_sf_T[r0 + 48u]) : make_uint2(0u, 0u);
    uint2 sfb0 = (n_k128 > 0u && t0 < M)             ? ld_xsf(&X_sf_1t_T[t0])    : make_uint2(0u, 0u);
    uint2 sfb1 = (n_k128 > 0u && t1 < M)             ? ld_xsf(&X_sf_1t_T[t1])    : make_uint2(0u, 0u);

    uint32_t ph_mask = 0u;
    uint32_t st      = 0u;
    uint32_t st2     = 2u;
    for (uint32_t k128 = 0u; k128 < n_k128; ++k128) {
        if (k128 + 2u < n_k128) issue_both(st2, k128 + 2u);
        if (k128 == 0u) nv4::detail::mbar_wait(&sm.mb_early, 0u);
        nv4::detail::mbar_wait(&sm.mb[st], (ph_mask >> st) & 1u);
        ph_mask ^= (1u << st);

        uint32_t a0[4], a1[4], a2[4], a3[4];
        uint32_t bh0 = 0u, bh1 = 0u, bh2 = 0u, bh3 = 0u;
        if (wm_active) {
            nv4::detail::dense_compute_ks0_1term<256u>(
                d0, d1, d2, d3, a0, a1, a2, a3, bh0, bh1, bh2, bh3,
                sm.u.p.s_w[st], sm.u.p.s_xh[st],
                ldm_w_row0, ldm_w_c4_off, x0, ldm_c4_half,
                sfa0.x, sfa1.x, sfa2.x, sfa3.x,
                sfb0.x, sfb1.x);
        }

        const bool   has_n = (k128 + 1u < n_k128);
        const size_t nk    = static_cast<size_t>(k128 + 1u);
        const uint2  n_a0  = (has_n && vt && r0 < N)       ? ld_wsf(&W_sf_T[nk * N + r0])       : make_uint2(0u, 0u);
        const uint2  n_a1  = (has_n && vt && r0 + 16u < N) ? ld_wsf(&W_sf_T[nk * N + r0 + 16u]) : make_uint2(0u, 0u);
        const uint2  n_a2  = (has_n && vt && r0 + 32u < N) ? ld_wsf(&W_sf_T[nk * N + r0 + 32u]) : make_uint2(0u, 0u);
        const uint2  n_a3  = (has_n && vt && r0 + 48u < N) ? ld_wsf(&W_sf_T[nk * N + r0 + 48u]) : make_uint2(0u, 0u);
        const uint2  n_b0  = (has_n && t0 < M)             ? ld_xsf(&X_sf_1t_T[nk * M + t0])    : make_uint2(0u, 0u);
        const uint2  n_b1  = (has_n && t1 < M)             ? ld_xsf(&X_sf_1t_T[nk * M + t1])    : make_uint2(0u, 0u);

        if (wm_active) {
            nv4::detail::dense_compute_ks1_1term(
                d0, d1, d2, d3, a0, a1, a2, a3, bh0, bh1, bh2, bh3,
                sm.u.p.s_xh[st],
                x0, ldm_c4_half,
                sfa0.y, sfa1.y, sfa2.y, sfa3.y,
                sfb0.y, sfb1.y);
        }
        __syncthreads();
        sfa0 = n_a0; sfa1 = n_a1; sfa2 = n_a2; sfa3 = n_a3;
        sfb0 = n_b0; sfb1 = n_b1;
        st2 = st;
        st  = (st == 2u) ? 0u : (st + 1u);
    }

    if (tid < 128u) {
        sm.u.e.s_xs2[tid] = (bm0 + tid < M) ? (pdl_load_dep_f32(&X_scale2[bm0 + tid]) * alpha_scale) : 0.0f;
    }
    if (tid == 0u) {
        sm.s_is_last = (d_bm_done != nullptr &&
                        nv4::detail::atom_global_acq_rel_add_u32(&d_bm_done[bm_idx], 1u) == (gridDim.x - 1u)) ? 1u : 0u;
    }
    __syncthreads();

    if (wm_active) {
        #pragma unroll
        for (uint32_t im = 0u; im < 4u; ++im) {
            const uint32_t rr0 = wn * 64u + im * 16u + g;
            const uint32_t rr1 = rr0 + 8u;
            #pragma unroll
            for (uint32_t in = 0u; in < 8u; ++in) {
                const uint32_t ta = wm * 64u + in * 8u + t * 2u;
                const uint32_t tb = ta + 1u;
                const float sa    = sm.u.e.s_xs2[ta];
                const float sb    = sm.u.e.s_xs2[tb];
                sm.u.e.s_out[ta][rr0] = __float2bfloat16_rn(d0[im][in] * sa);
                sm.u.e.s_out[tb][rr0] = __float2bfloat16_rn(d1[im][in] * sb);
                sm.u.e.s_out[ta][rr1] = __float2bfloat16_rn(d2[im][in] * sa);
                sm.u.e.s_out[tb][rr1] = __float2bfloat16_rn(d3[im][in] * sb);
            }
        }
    }
    __syncthreads();

    /* Coalesced STG.256 epilogue: 16 lanes x 16 BF16 = 256 cols (512 B = 4 cache lines) per half-warp! */
    const uint64_t y_ef      = ST_EF ? l2_evict_first_policy() : 0ull;
    const bool     vec256_ok = ((N & 15u) == 0u) && ((reinterpret_cast<uintptr_t>(Y_bf16) & 31u) == 0u);
    const uint32_t col16     = (lane & 15u) * 16u;
    const uint32_t r_sub     = (lane >> 4); /* 0..1 -> 2 tokens/warp/iter = 16 tokens/CTA/iter */
    const uint32_t gn        = bn0 + col16;
    #pragma unroll
    for (uint32_t iter = 0u; iter < 8u; ++iter) {
        const uint32_t tok = iter * 16u + warp * 2u + r_sub;
        const uint32_t gt  = bm0 + tok;
        if (gt < M && gn < N) {
            __nv_bfloat16* dst = Y_bf16 + static_cast<size_t>(gt) * N + gn;
            if (vec256_ok && gn + 16u <= N) {
                const uint4 lo = *reinterpret_cast<const uint4*>(&sm.u.e.s_out[tok][col16]);
                const uint4 hi = *reinterpret_cast<const uint4*>(&sm.u.e.s_out[tok][col16 + 8u]);
                if constexpr (ST_EF) {
                    st_evict_first_256b_u4(dst, y_ef, lo, hi);
                } else {
                    uint4* d4 = reinterpret_cast<uint4*>(dst);
                    d4[0] = lo;
                    d4[1] = hi;
                }
            } else {
                #pragma unroll 1
                for (uint32_t j = 0u; j < 16u && gn + j < N; ++j) {
                    dst[j] = sm.u.e.s_out[tok][col16 + j];
                }
            }
        }
    }

    if (X_qh_disc != nullptr && sm.s_is_last != 0u) {
        const uint32_t m_rem     = (bm0 < M) ? min(128u, M - bm0) : 0u;
        const uint32_t row_lines = (K >> 1) >> 7;
        const uint32_t tot_lines = m_rem * row_lines;
        const uint8_t* base_qh   = X_qh_disc + static_cast<size_t>(bm0) * (K >> 1);
        for (uint32_t li = tid; li < tot_lines; li += 256u) {
            l2_discard_128b(base_qh + static_cast<size_t>(li) * 128ull);
        }
    }
    nv4::detail::pdl_signal_flags(pdl_flags);
#else
    (void)tmapW; (void)tmapXh; (void)W_sf_T; (void)X_sf_1t_T; (void)X_scale2;
    (void)Y_bf16; (void)M; (void)N; (void)K; (void)alpha_scale; (void)pdl_flags;
    (void)X_qh_disc; (void)d_bm_done; (void)allow_h1;
#endif
}

static __device__ __forceinline__ void dense_rht_cta_swizzle_snkx(
    uint32_t grp_m, uint32_t& bn_idx, uint32_t& bm_idx)
{
    const uint32_t n_tiles       = gridDim.x;
    const uint32_t m_tiles       = gridDim.y;
    const uint32_t flat          = blockIdx.y * n_tiles + blockIdx.x;
    const uint32_t g             = (grp_m > m_tiles) ? m_tiles : grp_m;
    const uint32_t tiles_per_grp = n_tiles * g;
    const uint32_t grp_id        = flat / tiles_per_grp;
    const uint32_t rem           = flat - grp_id * tiles_per_grp;
    const uint32_t m_base        = grp_id * g;
    const uint32_t grp_w         = (m_tiles - m_base < g) ? (m_tiles - m_base) : g;
    uint32_t       n_pos         = rem / grp_w;
    const uint32_t m_off         = rem - n_pos * grp_w;
    if ((grp_id & 1u) != 0u) n_pos = n_tiles - 1u - n_pos;
    bn_idx = n_pos;
    bm_idx = m_base + m_off;
}

/* Sprint 42B: 4-Warp/CTA x 2-CTA/SM (128 threads, 4x8 warp tile, 48.25 KiB SMEM, STACK:0 LOCAL:0)
 * 3-Stage Early-TMA Dense 1-Term NVFP4 OMMA.SF.16864 GEMM with 2D row-major snake swizzle (snkX)
 * for optimal DRAM row-buffer locality on Y_bf16 STG.256 writes + 100% L2 reuse on W & X!
 * 100% bit-exact (0 bit_diff vs CORE, 0.0000 NLL drift). */
template <bool ST_EF, bool USE_EL>
__global__ void __launch_bounds__(128, 2) k_qwen4_dense_nvfp4_1term_w4_3s(
    const __grid_constant__ CUtensorMap tmapW,
    const __grid_constant__ CUtensorMap tmapXh,
    const uint2* __restrict__ W_sf_T,
    const uint2* __restrict__ X_sf_1t_T,
    const float* __restrict__ X_scale2,
    __nv_bfloat16* __restrict__ Y_bf16,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    float alpha_scale,
    uint32_t pdl_flags,
    const uint8_t* __restrict__ X_qh_disc,
    uint32_t* __restrict__ d_bm_done,
    uint32_t grp_m)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    constexpr uint32_t kWBytes  = 8192u;
    constexpr uint32_t kXBytes  = 8192u;
    constexpr uint32_t kTxBytes = 16384u;

    uint32_t bn_idx, bm_idx;
    dense_rht_cta_swizzle_snkx(grp_m, bn_idx, bm_idx);

    const uint32_t bn0  = bn_idx * 128u;
    const uint32_t bm0  = bm_idx * 128u;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t wn   = warp >> 1; /* 0..1 -> 64 W-rows/warp */
    const uint32_t wm   = warp & 1u; /* 0..1 -> 64 M-tokens/warp */
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    extern __shared__ __align__(1024) uint8_t dsm[];
    struct Sm {
        union {
            struct {
                alignas(128) uint4 s_xh[3][128][4]; /* 24,576 B */
                alignas(128) uint4 s_w[3][128][4];  /* 24,576 B */
            } p;
            struct {
                alignas(128) __nv_bfloat16 s_out[128][136]; /* 34,816 B */
                alignas(16)  float         s_xs2[128];      /*    512 B */
            } e;
        } u;
        uint64_t mb[3];
        uint64_t mb_early;
        uint32_t s_is_last;
    };
    static_assert(sizeof(Sm) <= kQwen4Dense1t16wSmemBytes, "Dense 1T W4-3S SMEM exceeds 2-CTA/SM budget");
    Sm& sm = *reinterpret_cast<Sm*>(dsm);

    const uint32_t n_k128 = K >> 7;
    const uint64_t h_el   = (tid == 0u && USE_EL) ? nv4::detail::l2_evict_last_policy() : 0ull;

    if (tid == 0u) {
        nv4::detail::mbar_init(&sm.mb[0], 1u);
        nv4::detail::mbar_init(&sm.mb[1], 1u);
        nv4::detail::mbar_init(&sm.mb[2], 1u);
        nv4::detail::mbar_init(&sm.mb_early, 1u);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();

    if (n_k128 > 0u && tid == 0u) {
        nv4::detail::mbar_expect_tx(&sm.mb_early, kWBytes);
        if constexpr (USE_EL) {
            nv4::detail::tma_load_2d_hint(&sm.u.p.s_w[0][0][0], &tmapW, &sm.mb_early, 0, static_cast<int32_t>(bn0), h_el);
        } else {
            nv4::detail::tma_load_2d(&sm.u.p.s_w[0][0][0], &tmapW, &sm.mb_early, 0, static_cast<int32_t>(bn0));
        }
    }

    nv4::detail::pdl_wait_flags(pdl_flags);

    auto issue_both = [&](uint32_t st, uint32_t k128) {
        if (tid == 0u) {
            nv4::detail::mbar_expect_tx(&sm.mb[st], kTxBytes);
            const int32_t kc = static_cast<int32_t>(k128 << 6);
            if constexpr (USE_EL) {
                nv4::detail::tma_load_2d_hint(&sm.u.p.s_xh[st][0][0], &tmapXh, &sm.mb[st], kc, static_cast<int32_t>(bm0), h_el);
                nv4::detail::tma_load_2d_hint(&sm.u.p.s_w[st][0][0],  &tmapW,  &sm.mb[st], kc, static_cast<int32_t>(bn0), h_el);
            } else {
                nv4::detail::tma_load_2d(&sm.u.p.s_xh[st][0][0], &tmapXh, &sm.mb[st], kc, static_cast<int32_t>(bm0));
                nv4::detail::tma_load_2d(&sm.u.p.s_w[st][0][0],  &tmapW,  &sm.mb[st], kc, static_cast<int32_t>(bn0));
            }
        }
    };

    if (n_k128 > 0u && tid == 0u) {
        nv4::detail::mbar_expect_tx(&sm.mb[0], kXBytes);
        if constexpr (USE_EL) {
            nv4::detail::tma_load_2d_hint(&sm.u.p.s_xh[0][0][0], &tmapXh, &sm.mb[0], 0, static_cast<int32_t>(bm0), h_el);
        } else {
            nv4::detail::tma_load_2d(&sm.u.p.s_xh[0][0][0], &tmapXh, &sm.mb[0], 0, static_cast<int32_t>(bm0));
        }
    }
    if (n_k128 > 1u) issue_both(1u, 1u);

    float d0[4][8], d1[4][8], d2[4][8], d3[4][8];
    #pragma unroll
    for (int im = 0; im < 4; ++im) {
        #pragma unroll
        for (int in = 0; in < 8; ++in) {
            d0[im][in] = 0.0f; d1[im][in] = 0.0f; d2[im][in] = 0.0f; d3[im][in] = 0.0f;
        }
    }

    const bool     wm_active     = (bm0 + wm * 64u < M);
    const uint32_t ldm_tok_local = (lane & 7u) + ((lane >> 4) * 8u);
    const uint32_t ldm_c4_half   = (lane >> 3) & 1u;
    const uint32_t ldm_w_row0    = wn * 64u + (lane & 15u);
    const uint32_t ldm_w_c4_off  = (lane >> 4) & 1u;
    const uint32_t r0            = bn0 + wn * 64u + g + ((t & 1u) ? 8u : 0u);
    const bool     vt            = (t < 2u);
    const uint32_t t0            = bm0 + wm * 64u + t * 8u + g;
    const uint32_t t1            = t0 + 32u;
    const uint32_t x0            = wm * 64u + ldm_tok_local;

    uint2 sfa0 = (n_k128 > 0u && vt && r0 < N)       ? ld_ro_u2(&W_sf_T[r0])       : make_uint2(0u, 0u);
    uint2 sfa1 = (n_k128 > 0u && vt && r0 + 16u < N) ? ld_ro_u2(&W_sf_T[r0 + 16u]) : make_uint2(0u, 0u);
    uint2 sfa2 = (n_k128 > 0u && vt && r0 + 32u < N) ? ld_ro_u2(&W_sf_T[r0 + 32u]) : make_uint2(0u, 0u);
    uint2 sfa3 = (n_k128 > 0u && vt && r0 + 48u < N) ? ld_ro_u2(&W_sf_T[r0 + 48u]) : make_uint2(0u, 0u);
    uint2 sfb0 = (n_k128 > 0u && t0 < M)             ? ld_ro_u2(&X_sf_1t_T[t0])    : make_uint2(0u, 0u);
    uint2 sfb1 = (n_k128 > 0u && t1 < M)             ? ld_ro_u2(&X_sf_1t_T[t1])    : make_uint2(0u, 0u);

    uint32_t ph_mask = 0u;
    uint32_t st      = 0u;
    uint32_t st2     = 2u;
    for (uint32_t k128 = 0u; k128 < n_k128; ++k128) {
        if (k128 + 2u < n_k128) issue_both(st2, k128 + 2u);
        if (k128 == 0u) nv4::detail::mbar_wait(&sm.mb_early, 0u);
        nv4::detail::mbar_wait(&sm.mb[st], (ph_mask >> st) & 1u);
        ph_mask ^= (1u << st);

        uint32_t a0[4], a1[4], a2[4], a3[4];
        uint32_t bh0 = 0u, bh1 = 0u, bh2 = 0u, bh3 = 0u;
        if (wm_active) {
            nv4::detail::dense_compute_ks0_1term<128u>(
                d0, d1, d2, d3, a0, a1, a2, a3, bh0, bh1, bh2, bh3,
                sm.u.p.s_w[st], sm.u.p.s_xh[st],
                ldm_w_row0, ldm_w_c4_off, x0, ldm_c4_half,
                sfa0.x, sfa1.x, sfa2.x, sfa3.x,
                sfb0.x, sfb1.x);
        }

        const bool   has_n = (k128 + 1u < n_k128);
        const size_t nk    = static_cast<size_t>(k128 + 1u);
        const uint2  n_a0  = (has_n && vt && r0 < N)       ? ld_ro_u2(&W_sf_T[nk * N + r0])       : make_uint2(0u, 0u);
        const uint2  n_a1  = (has_n && vt && r0 + 16u < N) ? ld_ro_u2(&W_sf_T[nk * N + r0 + 16u]) : make_uint2(0u, 0u);
        const uint2  n_a2  = (has_n && vt && r0 + 32u < N) ? ld_ro_u2(&W_sf_T[nk * N + r0 + 32u]) : make_uint2(0u, 0u);
        const uint2  n_a3  = (has_n && vt && r0 + 48u < N) ? ld_ro_u2(&W_sf_T[nk * N + r0 + 48u]) : make_uint2(0u, 0u);
        const uint2  n_b0  = (has_n && t0 < M)             ? ld_ro_u2(&X_sf_1t_T[nk * M + t0])    : make_uint2(0u, 0u);
        const uint2  n_b1  = (has_n && t1 < M)             ? ld_ro_u2(&X_sf_1t_T[nk * M + t1])    : make_uint2(0u, 0u);

        if (wm_active) {
            nv4::detail::dense_compute_ks1_1term(
                d0, d1, d2, d3, a0, a1, a2, a3, bh0, bh1, bh2, bh3,
                sm.u.p.s_xh[st], x0, ldm_c4_half,
                sfa0.y, sfa1.y, sfa2.y, sfa3.y,
                sfb0.y, sfb1.y);
        }
        __syncthreads();
        sfa0 = n_a0; sfa1 = n_a1; sfa2 = n_a2; sfa3 = n_a3;
        sfb0 = n_b0; sfb1 = n_b1;
        st2 = st;
        st  = (st == 2u) ? 0u : (st + 1u);
    }

    sm.u.e.s_xs2[tid] = (bm0 + tid < M) ? (pdl_load_dep_f32(&X_scale2[bm0 + tid]) * alpha_scale) : 0.0f;
    if (tid == 0u) {
        sm.s_is_last = (d_bm_done != nullptr &&
                        nv4::detail::atom_global_acq_rel_add_u32(&d_bm_done[bm_idx], 1u) == (gridDim.x - 1u)) ? 1u : 0u;
    }
    __syncthreads();

    if (wm_active) {
        #pragma unroll
        for (uint32_t im = 0u; im < 4u; ++im) {
            const uint32_t rr0 = wn * 64u + im * 16u + g;
            const uint32_t rr1 = rr0 + 8u;
            #pragma unroll
            for (uint32_t in = 0u; in < 8u; ++in) {
                const uint32_t ta = wm * 64u + in * 8u + t * 2u;
                const uint32_t tb = ta + 1u;
                const float sa    = sm.u.e.s_xs2[ta];
                const float sb    = sm.u.e.s_xs2[tb];
                sm.u.e.s_out[ta][rr0] = __float2bfloat16_rn(d0[im][in] * sa);
                sm.u.e.s_out[tb][rr0] = __float2bfloat16_rn(d1[im][in] * sb);
                sm.u.e.s_out[ta][rr1] = __float2bfloat16_rn(d2[im][in] * sa);
                sm.u.e.s_out[tb][rr1] = __float2bfloat16_rn(d3[im][in] * sb);
            }
        }
    }
    __syncthreads();

    const uint64_t y_ef      = ST_EF ? l2_evict_first_policy() : 0ull;
    const bool     vec256_ok = ((N & 15u) == 0u) && ((reinterpret_cast<uintptr_t>(Y_bf16) & 31u) == 0u);
    const uint32_t col16     = (lane & 7u) * 16u;
    const uint32_t r_sub     = (lane >> 3);
    const uint32_t gn        = bn0 + col16;
    #pragma unroll
    for (uint32_t iter = 0u; iter < 8u; ++iter) {
        const uint32_t tok = iter * 16u + warp * 4u + r_sub;
        const uint32_t gt  = bm0 + tok;
        if (gt < M && gn < N) {
            __nv_bfloat16* dst = Y_bf16 + static_cast<size_t>(gt) * N + gn;
            if (vec256_ok && gn + 16u <= N) {
                const uint4 lo = *reinterpret_cast<const uint4*>(&sm.u.e.s_out[tok][col16]);
                const uint4 hi = *reinterpret_cast<const uint4*>(&sm.u.e.s_out[tok][col16 + 8u]);
                if constexpr (ST_EF) {
                    st_evict_first_256b_u4(dst, y_ef, lo, hi);
                } else {
                    uint4* d4 = reinterpret_cast<uint4*>(dst);
                    d4[0] = lo;
                    d4[1] = hi;
                }
            } else {
                #pragma unroll 1
                for (uint32_t j = 0u; j < 16u && gn + j < N; ++j) {
                    dst[j] = sm.u.e.s_out[tok][col16 + j];
                }
            }
        }
    }

    if (X_qh_disc != nullptr && sm.s_is_last != 0u) {
        const uint32_t m_rem     = (bm0 < M) ? min(128u, M - bm0) : 0u;
        const uint32_t row_lines = (K >> 1) >> 7;
        const uint32_t tot_lines = m_rem * row_lines;
        const uint8_t* base_qh   = X_qh_disc + static_cast<size_t>(bm0) * (K >> 1);
        for (uint32_t li = tid; li < tot_lines; li += 128u) {
            l2_discard_128b(base_qh + static_cast<size_t>(li) * 128ull);
        }
    }
    nv4::detail::pdl_signal_flags(pdl_flags);
#else
    (void)tmapW; (void)tmapXh; (void)W_sf_T; (void)X_sf_1t_T; (void)X_scale2;
    (void)Y_bf16; (void)M; (void)N; (void)K; (void)alpha_scale; (void)pdl_flags;
    (void)X_qh_disc; (void)d_bm_done; (void)grp_m;
#endif
}

static inline bool dense_rht_w4_3s_env() {
    static const bool val = []() -> bool {
        const char* v = std::getenv("SPARKLES_S42B_DENSE_1T_W4");
        if (!v || v[0] == '\0') return true;
        return std::strcmp(v, "0") != 0 && std::strcmp(v, "false") != 0 &&
               std::strcmp(v, "FALSE") != 0 && std::strcmp(v, "off") != 0;
    }();
    return val;
}

template <bool ST_EF, bool USE_EL>
static bool launch_w4_3s_impl(
    const CUtensorMap& tmW, const CUtensorMap& tmXh,
    const uint2* d_wsf_T, const uint2* d_xsf_T, const float* d_xs2,
    __nv_bfloat16* d_Y, uint32_t M, uint32_t N, uint32_t K, float alpha,
    const uint8_t* x_disc, uint32_t* bm_done, uint32_t grp_m,
    dim3 grid, cudaStream_t stream)
{
    if (!nv4::detail::ensure_kernel_smem<k_qwen4_dense_nvfp4_1term_w4_3s<ST_EF, USE_EL>>(kQwen4Dense1t16wSmemBytes)) {
        return false;
    }
    return pdl_launch(k_qwen4_dense_nvfp4_1term_w4_3s<ST_EF, USE_EL>, grid, 128u, kQwen4Dense1t16wSmemBytes, stream, false,
                      tmW, tmXh, d_wsf_T, d_xsf_T, d_xs2, d_Y, M, N, K, alpha, 0u, x_disc, bm_done, grp_m) == cudaSuccess;
}

static inline int dense_rht_16w_env() {
    static const int val = []() -> int {
        const char* v = std::getenv("SPARKLES_S34C_DENSE_16W");
        if (!v || v[0] == '\0') return 1; /* 0=baseline, 1=auto (bn256_3s/16w ST_EF=1), 2=ST_EF=0 */
        char* end = nullptr;
        const long p = std::strtol(v, &end, 10);
        if (end == v || p <= 0) return 0;
        return (p >= 2) ? 2 : 1;
    }();
    return val;
}

template <bool ST_EF, bool W_STAT>
static bool launch_16w_impl(
    const CUtensorMap& tmW, const CUtensorMap& tmXh,
    const uint2* d_wsf_T, const uint2* d_xsf_T, const float* d_xs2,
    __nv_bfloat16* d_Y, uint32_t M, uint32_t N, uint32_t K, float alpha,
    const uint8_t* x_disc, uint32_t* bm_done, uint32_t use_h1,
    dim3 grid, cudaStream_t stream)
{
    if (!nv4::detail::ensure_kernel_smem<k_qwen4_dense_nvfp4_1term_16w<ST_EF, W_STAT>>(kQwen4Dense1t16wSmemBytes)) {
        return false;
    }
    return pdl_launch(k_qwen4_dense_nvfp4_1term_16w<ST_EF, W_STAT>, grid, 256u, kQwen4Dense1t16wSmemBytes, stream, false,
                      tmW, tmXh, d_wsf_T, d_xsf_T, d_xs2, d_Y, M, N, K, alpha, 0u, x_disc, bm_done, use_h1) == cudaSuccess;
}

template <bool ST_EF, bool W_STAT>
static bool launch_bn256_3s_impl(
    const CUtensorMap& tmW, const CUtensorMap& tmXh,
    const uint2* d_wsf_T, const uint2* d_xsf_T, const float* d_xs2,
    __nv_bfloat16* d_Y, uint32_t M, uint32_t N, uint32_t K, float alpha,
    const uint8_t* x_disc, uint32_t* bm_done, uint32_t use_h1,
    dim3 grid, cudaStream_t stream)
{
    if (!nv4::detail::ensure_kernel_smem<k_qwen4_dense_nvfp4_1term_bn256_3s<ST_EF, W_STAT>>(kQwen4Dense1tBn2563sSmemBytes)) {
        return false;
    }
    return pdl_launch(k_qwen4_dense_nvfp4_1term_bn256_3s<ST_EF, W_STAT>, grid, 256u, kQwen4Dense1tBn2563sSmemBytes, stream, false,
                      tmW, tmXh, d_wsf_T, d_xsf_T, d_xs2, d_Y, M, N, K, alpha, 0u, x_disc, bm_done, use_h1) == cudaSuccess;
}

bool launch_dense_rht_nvfp4_prefill_1term_prequant_mode(
    const uint8_t*       d_x_q_hi,
    const uint2*         d_x_sf_1t_T,
    const float*         d_x_scale2,
    const uint8_t*       d_w_data,
    const uint8_t*       d_w_scale_rm,
    const uint2*         d_pretransposed_wsf_T,
    float                global_scale,
    __nv_bfloat16*       d_Y_bf16,
    uint32_t             M,
    uint32_t             N,
    uint32_t             K,
    uint2*               d_wsf_T_scratch,
    uint32_t*            d_bm_done,
    bool                 discard_x_l2,
    uint32_t             force_bn,
    DenseRht1TermGemmMode mode,
    cudaStream_t         stream)
{
    const uint32_t env_bn   = dense_rht_bn_env_override();
    const int      mode_16w = dense_rht_16w_env();
    const bool     use_w4   = dense_rht_w4_3s_env();
    const bool tma_eligible =
        (d_pretransposed_wsf_T != nullptr) && (K & 127u) == 0u && K >= 128u && (N & 127u) == 0u &&
        (((reinterpret_cast<uintptr_t>(d_w_data) | reinterpret_cast<uintptr_t>(d_x_q_hi)) & 15u) == 0u);

    DenseRht1TermGemmMode eff_mode = mode;
    if (eff_mode == DenseRht1TermGemmMode::AUTO) {
        if (mode_16w <= 0 || env_bn != 0u || force_bn != 0u || !tma_eligible) {
            eff_mode = DenseRht1TermGemmMode::CORE;
        } else if (use_w4 && N >= 4096u && M >= 4096u) {
            /* Sprint 42B GB10 empirical winner: 4w/CTA x 2-CTA/SM 3-stage TMA + 2D snkX snake swizzle
             * (gdn_qkv/qsa_q [8192,8192,2048] 278.8 TF -225us; gdn_z [8192,4096,2048] 279.8 TF -153us). */
            eff_mode = DenseRht1TermGemmMode::W4_3S;
        } else if (N >= 6144u && (N & 255u) == 0u && M >= 2048u && M <= 6144u) {
            /* GB10 empirical winner for wide N>=6144 at M=2048..3072. */
            eff_mode = DenseRht1TermGemmMode::BN256_3S;
        } else if ((N >= 8192u && M > 6144u) ||
                   (N == 2048u && M >= 1024u && M <= 6144u) ||
                   (N == 512u  && M >= 6144u)) {
            eff_mode = DenseRht1TermGemmMode::K16W;
        } else {
            eff_mode = DenseRht1TermGemmMode::CORE;
        }
    }

    if (eff_mode == DenseRht1TermGemmMode::W4_3S && tma_eligible) {
        auto& tma = nv4::detail::TmaRuntime::instance();
        CUtensorMap tmW{}, tmXh{};
        if (tma.encode_2d_u8_64xB(tmW,  d_w_data, N, K >> 1, 128u, CU_TENSOR_MAP_L2_PROMOTION_L2_128B) &&
            tma.encode_2d_u8_64xB(tmXh, d_x_q_hi, M, K >> 1, 128u, CU_TENSOR_MAP_L2_PROMOTION_L2_128B)) {
            const bool     use_st_ef  = (mode_16w != 2) && ((static_cast<uint64_t>(M) * N * 2ull) >= (16ull << 20));
            const uint32_t n_bm_tiles = (M + 127u) >> 7;
            const bool     use_disc   = discard_x_l2 && nv4::l2_discard_env_enabled() && (M >= 512u) &&
                                        (d_bm_done != nullptr) && ((reinterpret_cast<uintptr_t>(d_x_q_hi) & 127u) == 0u);
            const uint8_t* x_disc     = use_disc ? d_x_q_hi : nullptr;
            uint32_t*      bm_done    = use_disc ? d_bm_done : nullptr;
            if (bm_done != nullptr) {
                cudaMemsetAsync(bm_done, 0, static_cast<size_t>(n_bm_tiles) * sizeof(uint32_t), stream);
            }
            const dim3     grid((N + 127u) >> 7, n_bm_tiles);
            const uint32_t grp_m  = (N >= 8192u) ? 2u : 8u;
            const bool     use_el = (N >= 8192u && M >= 6144u) && nv4::h1_hints_env_enabled();
            if (use_st_ef && use_el)   return launch_w4_3s_impl<true,  true >(tmW, tmXh, d_pretransposed_wsf_T, d_x_sf_1t_T, d_x_scale2, d_Y_bf16, M, N, K, global_scale, x_disc, bm_done, grp_m, grid, stream);
            if (use_st_ef && !use_el)  return launch_w4_3s_impl<true,  false>(tmW, tmXh, d_pretransposed_wsf_T, d_x_sf_1t_T, d_x_scale2, d_Y_bf16, M, N, K, global_scale, x_disc, bm_done, grp_m, grid, stream);
            if (!use_st_ef && use_el)  return launch_w4_3s_impl<false, true >(tmW, tmXh, d_pretransposed_wsf_T, d_x_sf_1t_T, d_x_scale2, d_Y_bf16, M, N, K, global_scale, x_disc, bm_done, grp_m, grid, stream);
            return launch_w4_3s_impl<false, false>(tmW, tmXh, d_pretransposed_wsf_T, d_x_sf_1t_T, d_x_scale2, d_Y_bf16, M, N, K, global_scale, x_disc, bm_done, grp_m, grid, stream);
        }
    }

    if ((eff_mode == DenseRht1TermGemmMode::BN256_3S || eff_mode == DenseRht1TermGemmMode::K16W) && tma_eligible) {
        const bool want_bn256 = (eff_mode == DenseRht1TermGemmMode::BN256_3S) && ((N & 255u) == 0u);
        auto& tma = nv4::detail::TmaRuntime::instance();
        CUtensorMap tmW{}, tmXh{};
        const uint32_t use_h1 = nv4::h1_hints_env_enabled() ? 1u : 0u;
        const bool     w_stat = (N < M);
        const CUtensorMapL2promotion w_promo =
            (use_h1 != 0u && !w_stat && N >= 2048u) ? CU_TENSOR_MAP_L2_PROMOTION_NONE : CU_TENSOR_MAP_L2_PROMOTION_L2_128B;
        const CUtensorMapL2promotion x_promo =
            (use_h1 != 0u &&  w_stat && M >= 2048u) ? CU_TENSOR_MAP_L2_PROMOTION_NONE : CU_TENSOR_MAP_L2_PROMOTION_L2_128B;
        if (tma.encode_2d_u8_64xB(tmW,  d_w_data, N, K >> 1, 128u, w_promo) &&
            tma.encode_2d_u8_64xB(tmXh, d_x_q_hi, M, K >> 1, 128u, x_promo)) {
            const bool     use_st_ef  = (mode_16w != 2) && ((static_cast<uint64_t>(M) * N * 2ull) >= (16ull << 20));
            const uint32_t n_bm_tiles = (M + 127u) >> 7;
            const bool     use_disc   = discard_x_l2 && nv4::l2_discard_env_enabled() && (M >= 512u) &&
                                        (d_bm_done != nullptr) && ((reinterpret_cast<uintptr_t>(d_x_q_hi) & 127u) == 0u);
            const uint8_t* x_disc     = use_disc ? d_x_q_hi : nullptr;
            uint32_t*      bm_done    = use_disc ? d_bm_done : nullptr;
            if (bm_done != nullptr) {
                cudaMemsetAsync(bm_done, 0, static_cast<size_t>(n_bm_tiles) * sizeof(uint32_t), stream);
            }
            if (want_bn256) {
                const dim3 grid((N + 255u) >> 8, n_bm_tiles);
                if (use_st_ef && !w_stat) return launch_bn256_3s_impl<true,  false>(tmW, tmXh, d_pretransposed_wsf_T, d_x_sf_1t_T, d_x_scale2, d_Y_bf16, M, N, K, global_scale, x_disc, bm_done, use_h1, grid, stream);
                if (use_st_ef &&  w_stat) return launch_bn256_3s_impl<true,  true >(tmW, tmXh, d_pretransposed_wsf_T, d_x_sf_1t_T, d_x_scale2, d_Y_bf16, M, N, K, global_scale, x_disc, bm_done, use_h1, grid, stream);
                if (!use_st_ef && !w_stat) return launch_bn256_3s_impl<false, false>(tmW, tmXh, d_pretransposed_wsf_T, d_x_sf_1t_T, d_x_scale2, d_Y_bf16, M, N, K, global_scale, x_disc, bm_done, use_h1, grid, stream);
                return launch_bn256_3s_impl<false, true >(tmW, tmXh, d_pretransposed_wsf_T, d_x_sf_1t_T, d_x_scale2, d_Y_bf16, M, N, K, global_scale, x_disc, bm_done, use_h1, grid, stream);
            } else {
                const dim3 grid((N + 127u) >> 7, n_bm_tiles);
                if (use_st_ef && !w_stat) return launch_16w_impl<true,  false>(tmW, tmXh, d_pretransposed_wsf_T, d_x_sf_1t_T, d_x_scale2, d_Y_bf16, M, N, K, global_scale, x_disc, bm_done, use_h1, grid, stream);
                if (use_st_ef &&  w_stat) return launch_16w_impl<true,  true >(tmW, tmXh, d_pretransposed_wsf_T, d_x_sf_1t_T, d_x_scale2, d_Y_bf16, M, N, K, global_scale, x_disc, bm_done, use_h1, grid, stream);
                if (!use_st_ef && !w_stat) return launch_16w_impl<false, false>(tmW, tmXh, d_pretransposed_wsf_T, d_x_sf_1t_T, d_x_scale2, d_Y_bf16, M, N, K, global_scale, x_disc, bm_done, use_h1, grid, stream);
                return launch_16w_impl<false, true >(tmW, tmXh, d_pretransposed_wsf_T, d_x_sf_1t_T, d_x_scale2, d_Y_bf16, M, N, K, global_scale, x_disc, bm_done, use_h1, grid, stream);
            }
        }
    }

    nv4::QuantizedAct1TermView act{};
    act.x_q_hi    = const_cast<uint8_t*>(d_x_q_hi);
    act.x_sf_1t_T = const_cast<uint2*>(d_x_sf_1t_T);
    act.x_scale2  = const_cast<float*>(d_x_scale2);
    act.M         = M;
    act.K         = K;

    nv4::DenseNvfp4WeightView w{};
    w.w_data              = d_w_data;
    w.w_scale             = d_w_scale_rm;
    w.pretransposed_wsf_T = d_pretransposed_wsf_T;
    w.row_scale           = nullptr;
    w.alpha_scale         = global_scale;
    w.N                   = N;
    w.K                   = K;

    nv4::EpilogueStoreBf16 epi{};
    epi.Y = d_Y_bf16;

    uint32_t eff_bn = env_bn ? env_bn : force_bn;
    if (eff_bn == 0u) {
        eff_bn = (N >= 8192u && (N & 255u) == 0u && M >= 3072u) ? 256u : 128u;
    }

    nv4::DensePrefillConfig cfg{};
    cfg.d_wsf_T_scratch = d_wsf_T_scratch;
    cfg.d_bn_done       = d_bm_done;
    cfg.force_bn        = eff_bn;
    cfg.enable_pdl      = true;
    cfg.discard_x_l2    = discard_x_l2;

    return nv4::launch_nvfp4_dense_prefill_1term<
               nv4::WeightScaleLayout::LinearRowMajor,
               nv4::EpilogueStoreBf16>(act, w, epi, cfg, stream) == cudaSuccess;
}

bool launch_dense_rht_nvfp4_prefill_1term_prequant(
    const uint8_t* d_x_q_hi,
    const uint2*   d_x_sf_1t_T,
    const float*   d_x_scale2,
    const uint8_t* d_w_data,
    const uint8_t* d_w_scale_rm,
    const uint2*   d_pretransposed_wsf_T,
    float          global_scale,
    __nv_bfloat16* d_Y_bf16,
    uint32_t       M,
    uint32_t       N,
    uint32_t       K,
    uint2*         d_wsf_T_scratch,
    uint32_t*      d_bm_done,
    bool           discard_x_l2,
    uint32_t       force_bn,
    cudaStream_t   stream)
{
    return launch_dense_rht_nvfp4_prefill_1term_prequant_mode(
        d_x_q_hi, d_x_sf_1t_T, d_x_scale2, d_w_data, d_w_scale_rm, d_pretransposed_wsf_T,
        global_scale, d_Y_bf16, M, N, K, d_wsf_T_scratch, d_bm_done, discard_x_l2,
        force_bn, DenseRht1TermGemmMode::AUTO, stream);
}

} /* namespace qwen4 */
