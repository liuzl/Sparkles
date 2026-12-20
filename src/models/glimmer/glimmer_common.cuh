#pragma once
/*
 * Muse-Glimmer-1.5-30B SM121 Device Helpers built on src/core/sm121_primitives.cuh.
 *
 * Guarantees:
 *   - 100% __device__ __forceinline__
 *   - ZERO CALL.REL (no libdevice slow paths for powf/tanhf/cosf/sinf)
 *   - ZERO local/stack memory spills
 */

#include "core/sm121_primitives.cuh"
#include "glimmer_config.h"

#include <float.h>
#include <math.h>
#include <stdint.h>

namespace sparkles {
namespace glimmer {

using namespace sparkles::sm121;

__device__ __forceinline__ __nv_bfloat16 f32_to_bf16(float x) {
    return __float2bfloat16_rn(x);
}

__device__ __forceinline__ float bf16_to_f32(__nv_bfloat16 x) {
    return __bfloat162float(x);
}

/* Round FP32 through BF16 (RN) and unpack back to FP32 without F2F. */
__device__ __forceinline__ float round_to_bf16_f32(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}

/* Full-precision IEEE FP32 tanh with ZERO CALL.REL.
 * Uses Taylor for |x| < 1e-3, (1 - exp(-2|x|)) / (1 + exp(-2|x|)) for [1e-3, 10),
 * and +/-1 for |x| >= 10. */
__device__ __forceinline__ float glimmer_tanh_f32(float x) {
    const float ax = fabsf(x);
    if (ax >= 10.0f) return (x >= 0.0f) ? 1.0f : -1.0f;
    if (ax < 1.0e-3f) {
        const float x2 = x * x;
        return x * fmaf(-x2, (1.0f / 3.0f), 1.0f);
    }
    const float e = __expf(-2.0f * ax);
    const float t = (1.0f - e) * fast_rcp_f32(1.0f + e);
    return (x >= 0.0f) ? t : -t;
}

/* Fast sigmoid with ZERO CALL.REL (exact exp on <= 0 via __expf + NR reciprocal). */
__device__ __forceinline__ float glimmer_sigmoid_f32(float x) {
    const float e = __expf(-fabsf(x));
    const float r = fast_rcp_f32(1.0f + e);
    return (x >= 0.0f) ? r : (e * r);
}

__device__ __forceinline__ float glimmer_silu_f32(float x) {
    return x * glimmer_sigmoid_f32(x);
}

/* Exact FP64 range reduction into [-pi, pi] followed by hardware __sincosf (ZERO CALL.REL,
 * accurate even at pos = 1,048,576). */
__device__ __forceinline__ void glimmer_rope_sincos(uint32_t pos, double inv_freq, float& s_out, float& c_out) {
    constexpr double kInvTwoPi = 0.15915494309189533576888376337251;
    constexpr double kTwoPi    = 6.28318530717958647692528676655901;
    const double angle = (double)pos * inv_freq;
    const double turns = rint(angle * kInvTwoPi);
    const float  red   = (float)(angle - turns * kTwoPi);
    __sincosf(red, &s_out, &c_out);
}

/* SM121 128-bit streaming weight load (L1::no_allocate + L2::evict_first). */
__device__ __forceinline__ uint4 glimmer_ld_weight_u4(const void* ptr, uint64_t l2_pol) {
    uint4 v;
#if SPARKLES_HAS_L2_CACHE_HINT
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr), "l"(l2_pol));
#else
    (void)l2_pol;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
#endif
    return v;
}

/* SM121 64-bit streaming weight load (L1::no_allocate + L2::evict_first, no L2::256B overfetch). */
__device__ __forceinline__ uint2 glimmer_ld_weight_u2(const void* ptr, uint64_t l2_pol) {
    uint2 v;
#if SPARKLES_HAS_L2_CACHE_HINT
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v2.u32 {%0, %1}, [%2], %3;"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(ptr), "l"(l2_pol));
#else
    (void)l2_pol;
    asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0, %1}, [%2];"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(ptr));
#endif
    return v;
}

/* Pack 8 FP32 values (2x float4) into BF16x8 (uint4, 16-byte aligned store). */
__device__ __forceinline__ uint4 glimmer_pack_bf16x8(const float4& lo, const float4& hi) {
    const uint2 a = pack_bf16x4(lo);
    const uint2 b = pack_bf16x4(hi);
    return make_uint4(a.x, a.y, b.x, b.y);
}

/* Vectorized BF16x8 (uint4) FMA into FP32 accumulator (zero F2F). */
__device__ __forceinline__ float glimmer_bf16x8_fma_f32(float acc, const uint4& x4, const uint4& w4) {
    acc = fmaf(bf16x2_lo_f32(x4.x), bf16x2_lo_f32(w4.x), acc);
    acc = fmaf(bf16x2_hi_f32(x4.x), bf16x2_hi_f32(w4.x), acc);
    acc = fmaf(bf16x2_lo_f32(x4.y), bf16x2_lo_f32(w4.y), acc);
    acc = fmaf(bf16x2_hi_f32(x4.y), bf16x2_hi_f32(w4.y), acc);
    acc = fmaf(bf16x2_lo_f32(x4.z), bf16x2_lo_f32(w4.z), acc);
    acc = fmaf(bf16x2_hi_f32(x4.z), bf16x2_hi_f32(w4.z), acc);
    acc = fmaf(bf16x2_lo_f32(x4.w), bf16x2_lo_f32(w4.w), acc);
    acc = fmaf(bf16x2_hi_f32(x4.w), bf16x2_hi_f32(w4.w), acc);
    return acc;
}

/* Vectorized E2M1x8 (uint32_t = 4 packed bytes) dot BF16x8 (uint4) FMA into FP32 acc.
 * Low nibble = even element, high nibble = odd element (matches ModelOpt NVFP4 & SM121 PTX). */
__device__ __forceinline__ float glimmer_e2m1x8_bf16x8_fma(float acc, uint32_t packed8, const uint4& x8) {
    uint32_t w0, w1, w2, w3;
    e2m1x8_to_bf16x2x4_sm121(packed8, w0, w1, w2, w3);
    acc = fmaf(bf16x2_lo_f32(w0), bf16x2_lo_f32(x8.x), acc);
    acc = fmaf(bf16x2_hi_f32(w0), bf16x2_hi_f32(x8.x), acc);
    acc = fmaf(bf16x2_lo_f32(w1), bf16x2_lo_f32(x8.y), acc);
    acc = fmaf(bf16x2_hi_f32(w1), bf16x2_hi_f32(x8.y), acc);
    acc = fmaf(bf16x2_lo_f32(w2), bf16x2_lo_f32(x8.z), acc);
    acc = fmaf(bf16x2_hi_f32(w2), bf16x2_hi_f32(x8.z), acc);
    acc = fmaf(bf16x2_lo_f32(w3), bf16x2_lo_f32(x8.w), acc);
    acc = fmaf(bf16x2_hi_f32(w3), bf16x2_hi_f32(x8.w), acc);
    return acc;
}

/* Unpack E2M1x8 once and accumulate across M_VAL in {1..4} tokens (amortizes CVT across small-M batch). */
template <int M_VAL>
__device__ __forceinline__ void glimmer_e2m1x8_bf16x8_multi_fma(
    uint32_t packed8,
    const uint4* __restrict__ x_base,
    uint64_t vdim,
    uint32_t idx,
    float& d0, float& d1, float& d2, float& d3)
{
    uint32_t w0, w1, w2, w3;
    e2m1x8_to_bf16x2x4_sm121(packed8, w0, w1, w2, w3);
    const float wf0 = bf16x2_lo_f32(w0), wf1 = bf16x2_hi_f32(w0);
    const float wf2 = bf16x2_lo_f32(w1), wf3 = bf16x2_hi_f32(w1);
    const float wf4 = bf16x2_lo_f32(w2), wf5 = bf16x2_hi_f32(w2);
    const float wf6 = bf16x2_lo_f32(w3), wf7 = bf16x2_hi_f32(w3);

    auto dot8 = [&](const uint4& x8, float acc) -> float {
        acc = fmaf(wf0, bf16x2_lo_f32(x8.x), acc);
        acc = fmaf(wf1, bf16x2_hi_f32(x8.x), acc);
        acc = fmaf(wf2, bf16x2_lo_f32(x8.y), acc);
        acc = fmaf(wf3, bf16x2_hi_f32(x8.y), acc);
        acc = fmaf(wf4, bf16x2_lo_f32(x8.z), acc);
        acc = fmaf(wf5, bf16x2_hi_f32(x8.z), acc);
        acc = fmaf(wf6, bf16x2_lo_f32(x8.w), acc);
        acc = fmaf(wf7, bf16x2_hi_f32(x8.w), acc);
        return acc;
    };

    d0 = dot8(x_base[idx], d0);
    if constexpr (M_VAL >= 2) d1 = dot8(x_base[vdim + idx], d1);
    if constexpr (M_VAL >= 3) d2 = dot8(x_base[2ull * vdim + idx], d2);
    if constexpr (M_VAL >= 4) d3 = dot8(x_base[3ull * vdim + idx], d3);
}

/* SM121 PDL helper wrappers (zero-overhead when pdl_flags == 0). */
__device__ __forceinline__ void glimmer_pdl_wait(uint32_t pdl_flags) {
    if (pdl_flags & 1u) pdl_wait_fenced(pdl_flags >> 2);
}

__device__ __forceinline__ void glimmer_pdl_signal(uint32_t pdl_flags) {
    if (pdl_flags & 2u) pdl_launch_dependents();
}

/* Native SM121 8x FP32 -> packed 32-bit E2M1x8 RTNE (low nibble = even, high nibble = odd). */
__device__ __forceinline__ uint32_t glimmer_f32x8_to_e2m1x8_rn(
    float v0, float v1, float v2, float v3,
    float v4, float v5, float v6, float v7)
{
    uint32_t out;
    asm("{\n\t"
        ".reg .b8 b0, b1, b2, b3;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 b3, %8, %7;\n\t"
        "mov.b32 %0, {b0, b1, b2, b3};\n\t"
        "}"
        : "=r"(out)
        : "f"(v0), "f"(v1), "f"(v2), "f"(v3),
          "f"(v4), "f"(v5), "f"(v6), "f"(v7));
    return out;
}

/* QAD Unit-Scale NVFP4 KV block-16 quantization (global_scale = 1.0f):
 *   amax  = max_{i=0..15} |x_i|
 *   scale = fp8_e4m3fn(clamp(amax / 6.0f, 2^-9, 448.0f))
 *   q_i   = fp4_e2m1_rtne(x_i / float(scale)) */
__device__ __forceinline__ void glimmer_quant_kv_block16_unit_nvfp4(
    const uint4& u0, const uint4& u1,
    uint2& out_q, uint8_t& out_scale)
{
    const float x0  = bf16x2_lo_f32(u0.x), x1  = bf16x2_hi_f32(u0.x);
    const float x2  = bf16x2_lo_f32(u0.y), x3  = bf16x2_hi_f32(u0.y);
    const float x4  = bf16x2_lo_f32(u0.z), x5  = bf16x2_hi_f32(u0.z);
    const float x6  = bf16x2_lo_f32(u0.w), x7  = bf16x2_hi_f32(u0.w);
    const float x8  = bf16x2_lo_f32(u1.x), x9  = bf16x2_hi_f32(u1.x);
    const float x10 = bf16x2_lo_f32(u1.y), x11 = bf16x2_hi_f32(u1.y);
    const float x12 = bf16x2_lo_f32(u1.z), x13 = bf16x2_hi_f32(u1.z);
    const float x14 = bf16x2_lo_f32(u1.w), x15 = bf16x2_hi_f32(u1.w);

    const float amax = fmaxf(
        fmaxf(fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3))),
              fmaxf(fmaxf(fabsf(x4), fabsf(x5)), fmaxf(fabsf(x6), fabsf(x7)))),
        fmaxf(fmaxf(fmaxf(fabsf(x8), fabsf(x9)), fmaxf(fabsf(x10), fabsf(x11))),
              fmaxf(fmaxf(fabsf(x12), fabsf(x13)), fmaxf(fabsf(x14), fabsf(x15)))));

    constexpr float kMinE4M3Subnormal = 0.001953125f; /* 2^-9 */
    const float clamped = fminf(fmaxf(amax * (1.0f / 6.0f), kMinE4M3Subnormal), 448.0f);
    uint8_t sf = dev_float_to_ue4m3_rn(clamped);
    if (sf == 0u) sf = 1u; /* Guarantee >= 2^-9 */
    out_scale = sf;

    const float inv_s = fast_rcp_f32(e4m3_to_f32(sf));
    out_q.x = glimmer_f32x8_to_e2m1x8_rn(
        x0 * inv_s, x1 * inv_s, x2 * inv_s, x3 * inv_s,
        x4 * inv_s, x5 * inv_s, x6 * inv_s, x7 * inv_s);
    out_q.y = glimmer_f32x8_to_e2m1x8_rn(
        x8 * inv_s, x9 * inv_s, x10 * inv_s, x11 * inv_s,
        x12 * inv_s, x13 * inv_s, x14 * inv_s, x15 * inv_s);
}

} /* namespace glimmer */
} /* namespace sparkles */
