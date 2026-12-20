#pragma once
/*
 * Mistral 5 (Nano & Flash — NemotronShortcut) SM121 Device Helpers
 * built on top of src/core/sm121_primitives.cuh.
 */

#include "core/sm121_primitives.cuh"
#include "m5_config.h"

#include <cstdlib>
#include <cstring>
#include <utility>

namespace sparkles {
namespace m5 {

using namespace sparkles::sm121;

/* ============================================================================
 * SM121 Programmatic Dependent Launch (PDL / griddepcontrol) Primitives
 * ============================================================================ */

/* Runtime A/B toggle (default ON; set SPARKLES_M5_PDL=0/false/off to disable PDL attr). */
inline bool m5_pdl_enabled() {
    static const bool enabled = []() -> bool {
        const char* env = std::getenv("SPARKLES_M5_PDL");
        if (!env || env[0] == '\0') return true;
        return std::strcmp(env, "0") != 0 && std::strcmp(env, "false") != 0 &&
               std::strcmp(env, "FALSE") != 0 && std::strcmp(env, "off") != 0;
    }();
    return enabled;
}

__device__ __forceinline__ void m5_pdl_launch_dependents() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void m5_pdl_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
}

/* Fenced PDL wait: prevents ptxas from hoisting ACQBULK above pre-wait cold weight LDGs. */
__device__ __forceinline__ void m5_pdl_wait_fenced(uint32_t zero_opaque) {
    sparkles::sm121::pdl_wait_fenced(zero_opaque);
}

/* Coherent global loads (strictly NO .nc / LDG.CONSTANT) for PDL-dependent buffers.
 * Ensures coherent L1/L2 reads and prevents compiler hoisting above m5_pdl_wait(). */
__device__ __forceinline__ uint4 m5_pdl_ld_u4(const void* ptr) {
    uint4 v;
    asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ float4 m5_pdl_ld_f4(const void* ptr) {
    float4 v;
    asm volatile("ld.global.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint2 m5_pdl_ld_u2(const void* ptr) {
    uint2 v;
    asm volatile("ld.global.v2.u32 {%0, %1}, [%2];"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint32_t m5_pdl_ld_u32(const void* ptr) {
    uint32_t v;
    asm volatile("ld.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ int32_t m5_pdl_ld_i32(const void* ptr) {
    int32_t v;
    asm volatile("ld.global.s32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ float m5_pdl_ld_f32(const void* ptr) {
    float v;
    asm volatile("ld.global.f32 %0, [%1];" : "=f"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ __nv_bfloat16 m5_pdl_ld_bf16(const __nv_bfloat16* ptr) {
    unsigned short v;
    asm volatile("ld.global.u16 %0, [%1];" : "=h"(v) : "l"(ptr));
    __nv_bfloat16_raw r;
    r.x = v;
    return __nv_bfloat16(r);
}

/* CUDA Graph-safe PDL kernel launcher (attaches cudaLaunchAttributeProgrammaticStreamSerialization
 * when m5_pdl_enabled() is true). */
template <class... Params, class... Args>
inline cudaError_t m5_launch_pdl(
    void (*kernel)(Params...),
    dim3 grid, dim3 block, size_t smem_bytes, cudaStream_t stream,
    Args&&... args)
{
    return sparkles::sm121::pdl_launch(
        kernel, grid, block, smem_bytes, stream, m5_pdl_enabled(),
        std::forward<Args>(args)...);
}

/* Decode MXFP8 / MXFP4 UE8M0 scale byte: 2^(s - 127), branchless (zero BSSY/BRA/BSYNC).
 * s == 0 -> 2^-127 (0x00400000 subnormal); s == 255 -> NaN in IEEE, clamp safely to 0. */
__device__ __forceinline__ float ue8m0_to_f32(uint8_t s) {
    const uint32_t bits = (s == 255u) ? 0u : ((s == 0u) ? 0x00400000u : ((uint32_t)s << 23));
    return __uint_as_float(bits);
}

/* Encode positive FP32 block scale to UE8M0 (round-up ceiling power-of-2, matching Triton mxfp8). */
__device__ __forceinline__ uint8_t f32_to_ue8m0_ceil(float scale) {
    if (!(scale > 0.0f)) return 0u;
    float e = ceilf(log2f(fmaxf(scale, 1.1754943508222875e-38f))) + 127.0f;
    e = fminf(fmaxf(e, 0.0f), 254.0f);
    return (uint8_t)(int)e;
}

__device__ __forceinline__ __nv_bfloat16 f32_to_bf16(float x) {
    return __float2bfloat16_rn(x);
}

__device__ __forceinline__ float bf16_to_f32(__nv_bfloat16 x) {
    return __bfloat162float(x);
}

/* Mistral 5 Clamped Squared-ReLU:
 *   if clamp > 0: y = relu(clamp * tanh(x / clamp))^2
 *   else:         y = relu(x)^2
 * Matches NemotronShortcutClampedActivation & mistral/model/ffn_activations.py:squared_relu. */
__device__ __forceinline__ float dev_clamped_relu2(float x, float clamp_val) {
    float v = x;
    if (clamp_val > 0.0f) {
        v = clamp_val * tanhf(x * fast_rcp_f32(clamp_val));
        /* Match BF16 intermediate rounding from vLLM NemotronShortcutClampedActivation */
        v = __bfloat162float(__float2bfloat16_rn(v));
    }
    v = fmaxf(v, 0.0f);
    return v * v;
}

/* Single-barrier block reduction (requires s_red[NWARPS] NOT to be overwritten again
 * without an intervening barrier; zero barriers when NWARPS == 1). */
template <int NWARPS>
__device__ __forceinline__ float m5_block_sum_once(float v, float* s_red) {
    v = warp_sum(v);
    if constexpr (NWARPS == 1) {
        (void)s_red;
        return v;
    } else {
        if ((threadIdx.x & 31u) == 0u) s_red[threadIdx.x >> 5] = v;
        __syncthreads();
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < NWARPS; ++w) tot += s_red[w];
        return tot;
    }
}

/* Round two FP32 values to BF16 (RN) and unpack back to FP32 via a single CVT.RN.BF16X2.F32. */
__device__ __forceinline__ void m5_round_bf16x2_to_f32x2(float a, float b, float& oa, float& ob) {
    const __nv_bfloat162 h = __float22bfloat162_rn(make_float2(a, b));
    const uint32_t u = *reinterpret_cast<const uint32_t*>(&h);
    oa = bf16x2_lo_f32(u);
    ob = bf16x2_hi_f32(u);
}

/* Wide Residual read factor: c_k = sigmoid(read_logit_k) */
__device__ __forceinline__ float wide_read_factor(float read_logit) {
    return fast_sigmoid_f32(read_logit);
}

/* Wide Residual write factor: w_k = 2 * sigmoid(write_logit_k) */
__device__ __forceinline__ float wide_write_factor(float write_logit) {
    return 2.0f * fast_sigmoid_f32(write_logit);
}

/* Wide Residual retention discount: gamma_k = 1 - max_forget * sigmoid(-retention_logit_k) */
__device__ __forceinline__ float wide_retention_factor(float retention_logit, float max_forget) {
    return 1.0f - max_forget * fast_sigmoid_f32(-retention_logit);
}

/* Portable hardware E4M3 FP8 -> FP32 (native SM121 cvt.rn.bf16x2.e4m3x2, bit-exact, zero F2F). */
__device__ __forceinline__ float m5_e4m3_to_f32(uint8_t b) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    return e4m3_to_f32(b);
#else
    const __half_raw hr = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)b, __NV_E4M3);
    return __half2float(__half(hr));
#endif
}

/* Unpack 2 E2M1 FP4 nibbles from one packed uint8 byte -> float2 (lo, hi).
 * Uses native SM121 cvt.rn.bf16x2.e2m1x2 (bit-exact, zero F2F). */
__device__ __forceinline__ float2 m5_fp4x2_to_f32x2(uint8_t packed) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    return fp4x2_to_f32x2(packed);
#else
    const __half2_raw h2 = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)packed, __NV_E2M1);
    return __half22float2(__half2(h2));
#endif
}

/* Vectorized BF16x4 (uint2 = 8B) FMA into FP32 accumulator (zero F2F). */
__device__ __forceinline__ float m5_bf16x4_fma_f32(float acc, const uint2& x2, const uint2& w2) {
    acc = fmaf(bf16x2_lo_f32(x2.x), bf16x2_lo_f32(w2.x), acc);
    acc = fmaf(bf16x2_hi_f32(x2.x), bf16x2_hi_f32(w2.x), acc);
    acc = fmaf(bf16x2_lo_f32(x2.y), bf16x2_lo_f32(w2.y), acc);
    acc = fmaf(bf16x2_hi_f32(x2.y), bf16x2_hi_f32(w2.y), acc);
    return acc;
}

/* Vectorized BF16x8 (uint4 = 16B) FMA into FP32 accumulator (zero F2F). */
__device__ __forceinline__ float m5_bf16x8_fma_f32(float acc, const uint4& x4, const uint4& w4) {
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

/* SM121 128-bit streaming weight load with L1::no_allocate + L2::evict_first and NO L2::256B overfetch. */
__device__ __forceinline__ uint4 m5_ld_evict_first_128b(const void* ptr, uint64_t l2_pol) {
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

/* SM121 256-bit streaming weight load with L1::no_allocate + L2::evict_first and NO L2::256B
 * prefetch overfetch (a full warp of v8.b32 already spans 1024B = 8 contiguous 128B L2 lines). */
__device__ __forceinline__ void m5_ld_evict_first_256b(
    const void* ptr, uint64_t l2_pol, uint4& lo, uint4& hi)
{
#if SPARKLES_HAS_L2_CACHE_HINT
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8], %9;"
                 : "=r"(lo.x), "=r"(lo.y), "=r"(lo.z), "=r"(lo.w),
                   "=r"(hi.x), "=r"(hi.y), "=r"(hi.z), "=r"(hi.w)
                 : "l"(ptr), "l"(l2_pol));
#else
    (void)l2_pol;
    asm volatile("ld.global.nc.L1::no_allocate.v8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
                 : "=r"(lo.x), "=r"(lo.y), "=r"(lo.z), "=r"(lo.w),
                   "=r"(hi.x), "=r"(hi.y), "=r"(hi.z), "=r"(hi.w)
                 : "l"(ptr));
#endif
}

/* Vectorized E4M3x4 (uint32_t) dot 4 pre-unpacked FP32 activations (amortizes BF16->FP32 across rows). */
__device__ __forceinline__ float m5_e4m3x4_f32x4_fma(
    float acc, uint32_t qw, float x0, float x1, float x2, float x3)
{
    uint32_t w01, w23;
    e4m3x4_to_bf16x2x2_sm121(qw, w01, w23);
    acc = fmaf(bf16x2_lo_f32(w01), x0, acc);
    acc = fmaf(bf16x2_hi_f32(w01), x1, acc);
    acc = fmaf(bf16x2_lo_f32(w23), x2, acc);
    acc = fmaf(bf16x2_hi_f32(w23), x3, acc);
    return acc;
}

/* Vectorized E4M3x4 (uint32_t) dot float4 activation into FP32 accumulator. */
__device__ __forceinline__ float m5_e4m3x4_float4_fma(
    float acc, uint32_t qw, const float4& xv)
{
    return m5_e4m3x4_f32x4_fma(acc, qw, xv.x, xv.y, xv.z, xv.w);
}

/* Unpack E4M3x4 and accumulate ps * v[0..3] into o0..o3 (used in FP8-KV attention V path). */
__device__ __forceinline__ void m5_e4m3x4_scale_acc(
    uint32_t qv, float ps, float& o0, float& o1, float& o2, float& o3)
{
    uint32_t v01, v23;
    e4m3x4_to_bf16x2x2_sm121(qv, v01, v23);
    o0 = fmaf(ps, bf16x2_lo_f32(v01), o0);
    o1 = fmaf(ps, bf16x2_hi_f32(v01), o1);
    o2 = fmaf(ps, bf16x2_lo_f32(v23), o2);
    o3 = fmaf(ps, bf16x2_hi_f32(v23), o3);
}

/* Unpack E4M3x4 ONCE and accumulate across 4 tokens from padded FP32 SMEM (4x less W unpack!). */
__device__ __forceinline__ void m5_e4m3x4_t4_smem_fma(
    uint32_t qw,
    const float4& x0, const float4& x1, const float4& x2, const float4& x3,
    float& d0, float& d1, float& d2, float& d3)
{
    uint32_t w01, w23;
    e4m3x4_to_bf16x2x2_sm121(qw, w01, w23);
    const float wf0 = bf16x2_lo_f32(w01);
    const float wf1 = bf16x2_hi_f32(w01);
    const float wf2 = bf16x2_lo_f32(w23);
    const float wf3 = bf16x2_hi_f32(w23);
    d0 = fmaf(wf0, x0.x, d0); d0 = fmaf(wf1, x0.y, d0); d0 = fmaf(wf2, x0.z, d0); d0 = fmaf(wf3, x0.w, d0);
    d1 = fmaf(wf0, x1.x, d1); d1 = fmaf(wf1, x1.y, d1); d1 = fmaf(wf2, x1.z, d1); d1 = fmaf(wf3, x1.w, d1);
    d2 = fmaf(wf0, x2.x, d2); d2 = fmaf(wf1, x2.y, d2); d2 = fmaf(wf2, x2.z, d2); d2 = fmaf(wf3, x2.w, d2);
    d3 = fmaf(wf0, x3.x, d3); d3 = fmaf(wf1, x3.y, d3); d3 = fmaf(wf2, x3.z, d3); d3 = fmaf(wf3, x3.w, d3);
}

/* Unpack E4M3x4 ONCE and accumulate across 2 tokens from padded FP32 SMEM (adaptive MTP-1 verify). */
__device__ __forceinline__ void m5_e4m3x4_t2_smem_fma(
    uint32_t qw,
    const float4& x0, const float4& x1,
    float& d0, float& d1)
{
    uint32_t w01, w23;
    e4m3x4_to_bf16x2x2_sm121(qw, w01, w23);
    const float wf0 = bf16x2_lo_f32(w01);
    const float wf1 = bf16x2_hi_f32(w01);
    const float wf2 = bf16x2_lo_f32(w23);
    const float wf3 = bf16x2_hi_f32(w23);
    d0 = fmaf(wf0, x0.x, d0); d0 = fmaf(wf1, x0.y, d0); d0 = fmaf(wf2, x0.z, d0); d0 = fmaf(wf3, x0.w, d0);
    d1 = fmaf(wf0, x1.x, d1); d1 = fmaf(wf1, x1.y, d1); d1 = fmaf(wf2, x1.z, d1); d1 = fmaf(wf3, x1.w, d1);
}

/* Unpack E4M3x4 ONCE and accumulate across 3 tokens from padded FP32 SMEM (adaptive MTP-2 verify). */
__device__ __forceinline__ void m5_e4m3x4_t3_smem_fma(
    uint32_t qw,
    const float4& x0, const float4& x1, const float4& x2,
    float& d0, float& d1, float& d2)
{
    uint32_t w01, w23;
    e4m3x4_to_bf16x2x2_sm121(qw, w01, w23);
    const float wf0 = bf16x2_lo_f32(w01);
    const float wf1 = bf16x2_hi_f32(w01);
    const float wf2 = bf16x2_lo_f32(w23);
    const float wf3 = bf16x2_hi_f32(w23);
    d0 = fmaf(wf0, x0.x, d0); d0 = fmaf(wf1, x0.y, d0); d0 = fmaf(wf2, x0.z, d0); d0 = fmaf(wf3, x0.w, d0);
    d1 = fmaf(wf0, x1.x, d1); d1 = fmaf(wf1, x1.y, d1); d1 = fmaf(wf2, x1.z, d1); d1 = fmaf(wf3, x1.w, d1);
    d2 = fmaf(wf0, x2.x, d2); d2 = fmaf(wf1, x2.y, d2); d2 = fmaf(wf2, x2.z, d2); d2 = fmaf(wf3, x2.w, d2);
}

/* Unpack E4M3x4 ONCE and accumulate across 4 tokens from L1-cached BF16 uint2 pointers (<= 48 REG!). */
__device__ __forceinline__ void m5_e4m3x4_t4_u2_fma(
    uint32_t qw,
    const uint2* __restrict__ x0_ptr,
    uint64_t q4_stride,
    float& d0, float& d1, float& d2, float& d3)
{
    uint32_t w01, w23;
    e4m3x4_to_bf16x2x2_sm121(qw, w01, w23);
    const float wf0 = bf16x2_lo_f32(w01);
    const float wf1 = bf16x2_hi_f32(w01);
    const float wf2 = bf16x2_lo_f32(w23);
    const float wf3 = bf16x2_hi_f32(w23);
    auto dot4 = [&](const uint2& u, float acc) {
        acc = fmaf(wf0, bf16x2_lo_f32(u.x), acc);
        acc = fmaf(wf1, bf16x2_hi_f32(u.x), acc);
        acc = fmaf(wf2, bf16x2_lo_f32(u.y), acc);
        acc = fmaf(wf3, bf16x2_hi_f32(u.y), acc);
        return acc;
    };
    d0 = dot4(x0_ptr[0], d0);
    d1 = dot4(x0_ptr[q4_stride], d1);
    d2 = dot4(x0_ptr[q4_stride * 2ull], d2);
    d3 = dot4(x0_ptr[q4_stride * 3ull], d3);
}

/* Vectorized E4M3x4 (uint32_t) dot BF16x4 (2x uint32_t) FMA into FP32 accumulator. */
__device__ __forceinline__ float m5_e4m3x4_bf16x4_fma(
    float acc, uint32_t qw, uint32_t x01, uint32_t x23)
{
    uint32_t w01, w23;
    e4m3x4_to_bf16x2x2_sm121(qw, w01, w23);
    acc = fmaf(bf16x2_lo_f32(w01), bf16x2_lo_f32(x01), acc);
    acc = fmaf(bf16x2_hi_f32(w01), bf16x2_hi_f32(x01), acc);
    acc = fmaf(bf16x2_lo_f32(w23), bf16x2_lo_f32(x23), acc);
    acc = fmaf(bf16x2_hi_f32(w23), bf16x2_hi_f32(x23), acc);
    return acc;
}

/* Vectorized E4M3x16 (1x uint4 = 16B) dot BF16x16 (2x uint4 = 32B) FMA into FP32 accumulator. */
__device__ __forceinline__ float m5_e4m3x16_bf16x16_fma(
    float acc, const uint4& w16, const uint4& x0, const uint4& x1)
{
    acc = m5_e4m3x4_bf16x4_fma(acc, w16.x, x0.x, x0.y);
    acc = m5_e4m3x4_bf16x4_fma(acc, w16.y, x0.z, x0.w);
    acc = m5_e4m3x4_bf16x4_fma(acc, w16.z, x1.x, x1.y);
    acc = m5_e4m3x4_bf16x4_fma(acc, w16.w, x1.z, x1.w);
    return acc;
}

/* Vectorized E2M1x8 (uint32_t = 4 packed bytes) dot BF16x8 (1x uint4 = 16B) FMA into FP32 acc. */
__device__ __forceinline__ float m5_e2m1x8_bf16x8_fma(
    float acc, uint32_t packed8, const uint4& x8)
{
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

/* Vectorized E2M1x32 (1x uint4 = 16B = 1 MXFP4 block-32) dot BF16x32 at xv[0..3]. */
__device__ __forceinline__ float m5_e2m1x32_bf16x32_dot_ptr(
    const uint4& w32, const uint4* __restrict__ xv)
{
    float blk = 0.0f;
    blk = m5_e2m1x8_bf16x8_fma(blk, w32.x, xv[0]);
    blk = m5_e2m1x8_bf16x8_fma(blk, w32.y, xv[1]);
    blk = m5_e2m1x8_bf16x8_fma(blk, w32.z, xv[2]);
    blk = m5_e2m1x8_bf16x8_fma(blk, w32.w, xv[3]);
    return blk;
}

/* Encode one float value in [-6, 6] to 4-bit E2M1 nibble (nearest-even). */
__device__ __forceinline__ uint8_t m5_f32_to_e2m1(float v) {
    const uint8_t sign = (v < 0.0f) ? 8u : 0u;
    const float a = fabsf(v);
    uint8_t mag = 0u;
    if      (a < 0.25f) mag = 0u; /* 0.0 */
    else if (a < 0.75f) mag = 1u; /* 0.5 */
    else if (a < 1.25f) mag = 2u; /* 1.0 */
    else if (a < 1.75f) mag = 3u; /* 1.5 */
    else if (a < 2.50f) mag = 4u; /* 2.0 */
    else if (a < 3.50f) mag = 5u; /* 3.0 */
    else if (a < 5.00f) mag = 6u; /* 4.0 */
    else                mag = 7u; /* 6.0 */
    return (uint8_t)(sign | mag);
}

} /* namespace m5 */
} /* namespace sparkles */
