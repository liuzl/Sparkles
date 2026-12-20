#pragma once
/*
 * Header-only NVIDIA Blackwell GB10 (SM121 / sm_121a) CUDA primitives shared
 * across bespoke per-model kernel translation units.
 *
 * Zero-overhead rule:
 *   - 100% __device__ __forceinline__ or inline host launch templates.
 *   - ZERO virtual calls, ZERO dynamic dispatch, ZERO model-specific shapes.
 *   - Every model backend compiles its own fused kernels directly on top of
 *     these primitives with full intra-TU ptxas inlining (-rdc=false).
 */

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <stdint.h>
#include <float.h>
#include <math.h>
#include <utility>

/* SM121 streaming loads:
 * - On CUDA 13.4+ (fixed ptxas L2::cache_hint register init), provide L2::evict_first helpers
 *   for large single-use weight streams (>= 16 MiB: MoE experts, lm_head, etc.).
 * - Default streaming loads use .L1::no_allocate.L2::256B so activations stay hot in L1. */
#if defined(__CUDACC_VER_MAJOR__) && \
    (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 4))
#define SPARKLES_HAS_L2_CACHE_HINT 1
#else
#define SPARKLES_HAS_L2_CACHE_HINT 0
#endif

namespace sparkles {
namespace sm121 {

/* ============================================================================
 * 1. Seppia-Style Fenced PDL (Programmatic Dependent Launch, sm_90+ / sm_121a)
 * - NEVER use .nc on PDL-dependent activation/state loads!
 * - pdl_wait_fenced(zero_opaque) prevents ptxas from sinking weight LDGs past wait.
 * ============================================================================ */

__device__ __forceinline__ void pdl_launch_dependents() {
#if __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
#endif
}

__device__ __forceinline__ void pdl_wait_fenced(uint32_t zero_opaque) {
#if __CUDA_ARCH__ >= 900
#pragma unroll 1
    for (uint32_t i = 0u; i <= zero_opaque; ++i) {
        asm volatile("griddepcontrol.wait;" ::: "memory");
    }
#else
    (void)zero_opaque;
#endif
}

__device__ __forceinline__ float4 pdl_load_dep_f4(const void* ptr) {
    float4 v;
    asm volatile("ld.global.v4.f32 {%0,%1,%2,%3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w)
                 : "l"(ptr)
                 : "memory");
    return v;
}

__device__ __forceinline__ float pdl_load_dep_f32(const float* ptr) {
    float v;
    asm volatile("ld.global.f32 %0, [%1];" : "=f"(v) : "l"(ptr) : "memory");
    return v;
}

template <class... Params, class... Args>
inline cudaError_t pdl_launch(void (*kernel)(Params...), dim3 grid, dim3 block, size_t smem_bytes,
                              cudaStream_t stream, bool enable_pdl, Args&&... args) {
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = smem_bytes;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1]{};
    if (enable_pdl) {
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = attr;
        cfg.numAttrs = 1;
    }
    return cudaLaunchKernelEx(&cfg, kernel, std::forward<Args>(args)...);
}

/* ============================================================================
 * 2. Warp / Block Reductions & Elementwise Activations
 * ============================================================================ */

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

__device__ __forceinline__ float block_sum(float v, float* smem) {
    v = warp_sum(v);
    if ((threadIdx.x & 31u) == 0u) {
        smem[threadIdx.x >> 5] = v;
    }
    __syncthreads();
    const uint32_t nwarps = blockDim.x >> 5;
    float total = 0.0f;
    for (uint32_t i = 0; i < nwarps; ++i) {
        total += smem[i];
    }
    __syncthreads();
    return total;
}

__device__ __forceinline__ float dev_sigmoid(float x) {
    const float e = expf(-fabsf(x));
    return x >= 0.0f ? (1.0f / (1.0f + e)) : (e / (1.0f + e));
}

__device__ __forceinline__ float dev_silu(float x) {
    return x * dev_sigmoid(x);
}

__device__ __forceinline__ float dev_softplus(float x) {
    return x > 20.0f ? x : (x < -20.0f ? expf(x) : log1pf(expf(x)));
}

/* ============================================================================
 * 3. SM121 Streaming / L2 Cache-Hint Global Loads
 * ============================================================================ */

__device__ __forceinline__ uint64_t l2_evict_first_policy() {
    unsigned long long pol = 0;
#if SPARKLES_HAS_L2_CACHE_HINT
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
#endif
    return (uint64_t)pol;
}

/* Invalidate a 128-byte aligned L2 cache line without writeback (sm_80+ / sm_121a).
 * SAFETY: ptr MUST be 128-byte aligned, every reader across all CTAs MUST have finished
 * reading the entire 128-byte line, and the line MUST be overwritten before any future read. */
__device__ __forceinline__ void l2_discard_128b(const void* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("discard.global.L2 [%0], 128;" :: "l"(ptr) : "memory");
#else
    (void)ptr;
#endif
}

__device__ __forceinline__ uint4 ld_cs_u4(const void* ptr) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint4 ld_evict_first_u4(const void* ptr, uint64_t pol) {
    uint4 v;
#if SPARKLES_HAS_L2_CACHE_HINT
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr), "l"(pol));
#else
    (void)pol;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
#endif
    return v;
}

__device__ __forceinline__ void ld_stream_256b_u8(const void* ptr, uint4& lo, uint4& hi) {
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];"
                 : "=r"(lo.x), "=r"(lo.y), "=r"(lo.z), "=r"(lo.w),
                   "=r"(hi.x), "=r"(hi.y), "=r"(hi.z), "=r"(hi.w)
                 : "l"(ptr));
}

__device__ __forceinline__ void cp_async_ca_16(void* smem_dst, const void* gmem_src, int src_size) {
    const uint32_t saddr = (uint32_t)__cvta_generic_to_shared(smem_dst);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(saddr), "l"(gmem_src), "r"(src_size) : "memory");
}

__device__ __forceinline__ void cp_async_cg_16(void* smem_dst, const void* gmem_src, int src_size) {
    const uint32_t saddr = (uint32_t)__cvta_generic_to_shared(smem_dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(saddr), "l"(gmem_src), "r"(src_size) : "memory");
}

__device__ __forceinline__ void cp_async_cg_16_hint(void* smem_dst, const void* gmem_src, int src_size, uint64_t l2_pol) {
    const uint32_t saddr = (uint32_t)__cvta_generic_to_shared(smem_dst);
    asm volatile("cp.async.cg.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;\n"
                 :: "r"(saddr), "l"(gmem_src), "r"(src_size), "l"(l2_pol) : "memory");
}

__device__ __forceinline__ void cp_async_ca_8_hint(void* smem_dst, const void* gmem_src, int src_size, uint64_t l2_pol) {
    const uint32_t saddr = (uint32_t)__cvta_generic_to_shared(smem_dst);
    asm volatile("cp.async.ca.shared.global.L2::cache_hint [%0], [%1], 8, %2, %3;\n"
                 :: "r"(saddr), "l"(gmem_src), "r"(src_size), "l"(l2_pol) : "memory");
}

__device__ __forceinline__ void cp_async_ca_8(void* smem_dst, const void* gmem_src, int src_size) {
    const uint32_t saddr = (uint32_t)__cvta_generic_to_shared(smem_dst);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n"
                 :: "r"(saddr), "l"(gmem_src), "r"(src_size) : "memory");
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

__device__ __forceinline__ void cp_async_wait_all() {
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}

__device__ __forceinline__ void ld_evict_first_256b_u8(const void* ptr, uint64_t pol, uint4& lo, uint4& hi) {
#if SPARKLES_HAS_L2_CACHE_HINT
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8], %9;"
                 : "=r"(lo.x), "=r"(lo.y), "=r"(lo.z), "=r"(lo.w),
                   "=r"(hi.x), "=r"(hi.y), "=r"(hi.z), "=r"(hi.w)
                 : "l"(ptr), "l"(pol));
#else
    (void)pol;
    ld_stream_256b_u8(ptr, lo, hi);
#endif
}

__device__ __forceinline__ uint2 ld_stream_256b_u2(const void* ptr) {
    uint2 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v2.u32 {%0, %1}, [%2];"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint2 ld_evict_first_u2(const void* ptr, uint64_t pol) {
    uint2 v;
#if SPARKLES_HAS_L2_CACHE_HINT
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v2.u32 {%0, %1}, [%2], %3;"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(ptr), "l"(pol));
#else
    (void)pol;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v2.u32 {%0, %1}, [%2];"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(ptr));
#endif
    return v;
}

__device__ __forceinline__ uint32_t ld_nc_u32(const void* ptr) {
    uint32_t v;
    asm volatile("ld.global.nc.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint32_t ld_cs_u32(const void* ptr) {
    uint32_t v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.u32 %0, [%1];"
                 : "=r"(v) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint32_t ld_evict_first_u32(const void* ptr, uint64_t pol) {
    uint32_t v;
#if SPARKLES_HAS_L2_CACHE_HINT
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.u32 %0, [%1], %2;"
                 : "=r"(v) : "l"(ptr), "l"(pol));
#else
    (void)pol;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.u32 %0, [%1];"
                 : "=r"(v) : "l"(ptr));
#endif
    return v;
}

__device__ __forceinline__ uint16_t ld_nc_u16(const void* ptr) {
    unsigned short v;
    asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(v) : "l"(ptr));
    return (uint16_t)v;
}

/* ============================================================================
 * 4. Scalar / Vectorized BF16, FP8 (E4M3), and NVFP4 (E2M1) Conversions & Dots
 * ============================================================================ */

__device__ __forceinline__ float bf16x2_lo_f32(uint32_t u) {
    return __uint_as_float(u << 16);
}

__device__ __forceinline__ float bf16x2_hi_f32(uint32_t u) {
    return __uint_as_float(u & 0xFFFF0000u);
}

__device__ __forceinline__ float e4m3_to_f32(uint8_t b) {
    const uint16_t pair = (uint16_t)b;
    uint32_t out;
    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(out) : "h"(pair));
    return bf16x2_lo_f32(out);
}

__device__ __forceinline__ float2 fp4x2_to_f32x2(uint8_t b) {
    uint32_t out;
    asm("{\n\t"
        ".reg .b8 qb;\n\t"
        "cvt.u8.u32 qb, %1;\n\t"
        "cvt.rn.bf16x2.e2m1x2 %0, qb;\n\t"
        "}" : "=r"(out) : "r"((uint32_t)b));
    return make_float2(bf16x2_lo_f32(out), bf16x2_hi_f32(out));
}

__device__ __forceinline__ float2 fp8x2_to_f32x2(uint16_t u) {
    uint32_t out;
    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(out) : "h"(u));
    return make_float2(bf16x2_lo_f32(out), bf16x2_hi_f32(out));
}

__device__ __forceinline__ float4 e4m3x4_to_f32x4(uint32_t u) {
    uint32_t b01, b23;
    asm("{\n\t"
        ".reg .b16 h01, h23;\n\t"
        "mov.b32 {h01, h23}, %2;\n\t"
        "cvt.rn.bf16x2.e4m3x2 %0, h01;\n\t"
        "cvt.rn.bf16x2.e4m3x2 %1, h23;\n\t"
        "}" : "=r"(b01), "=r"(b23) : "r"(u));
    return make_float4(bf16x2_lo_f32(b01), bf16x2_hi_f32(b01),
                       bf16x2_lo_f32(b23), bf16x2_hi_f32(b23));
}

__device__ __forceinline__ uint8_t dev_float_to_e4m3_rn(float v) {
    v = fminf(fmaxf(v, -448.0f), 448.0f);
    uint8_t c = (uint8_t)__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3);
    if ((c & 0x7Fu) == 0x7Fu) c = (uint8_t)((c & 0x80u) | 0x7Eu);
    return c;
}

/* Paired hardware SM121 FP32x4 -> FP8 E4M3x4 (2x cvt.rn.satfinite.e4m3x2.f32, zero branches!) */
__device__ __forceinline__ uint32_t dev_float4_to_e4m3x4_rn(float4 v) {
    const uint16_t lo = (uint16_t)__nv_cvt_float2_to_fp8x2(make_float2(v.x, v.y), __NV_SATFINITE, __NV_E4M3);
    const uint16_t hi = (uint16_t)__nv_cvt_float2_to_fp8x2(make_float2(v.z, v.w), __NV_SATFINITE, __NV_E4M3);
    return (uint32_t)lo | ((uint32_t)hi << 16);
}

__device__ __forceinline__ uint8_t dev_float_to_ue4m3_rn(float v) {
    if (v <= 0.0f) return 0u;
    if (v >= 448.0f) return 0x7Eu;
    uint8_t c = (uint8_t)__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3) & 0x7Fu;
    if (c >= 0x7Fu) c = 0x7Eu;
    return c;
}

/* Native Blackwell SM121 8x E2M1 -> 4x BF16x2 exact unpack (zero PRMT/LOP3 byte-masking, zero HADD2.F32!) */
__device__ __forceinline__ void e2m1x8_to_bf16x2x4_sm121(
    uint32_t packed8, uint32_t& w0, uint32_t& w1, uint32_t& w2, uint32_t& w3)
{
    asm("{\n\t"
        ".reg .b8 b0, b1, b2, b3;\n\t"
        ".reg .b32 t1, t2, t3;\n\t"
        "shr.u32 t1, %4, 8;\n\t"
        "shr.u32 t2, %4, 16;\n\t"
        "shr.u32 t3, %4, 24;\n\t"
        "cvt.u8.u32 b0, %4;\n\t"
        "cvt.u8.u32 b1, t1;\n\t"
        "cvt.u8.u32 b2, t2;\n\t"
        "cvt.u8.u32 b3, t3;\n\t"
        "cvt.rn.bf16x2.e2m1x2 %0, b0;\n\t"
        "cvt.rn.bf16x2.e2m1x2 %1, b1;\n\t"
        "cvt.rn.bf16x2.e2m1x2 %2, b2;\n\t"
        "cvt.rn.bf16x2.e2m1x2 %3, b3;\n\t"
        "}"
        : "=&r"(w0), "=&r"(w1), "=&r"(w2), "=&r"(w3) : "r"(packed8));
}

/* Streaming FP4 quad (4-element) dot helper against a single float4 activation (4 live x regs -> high occupancy!).
 * Uses native SM121 cvt.rn.bf16x2.e2m1x2 + zero-FMA-pipe BF16->F32 shift/mask (100% bit-exact!). */
__device__ __forceinline__ float fp4_quad_dot_reg(uint32_t q16, const float4& x0) {
    uint32_t w0, w1;
    asm("{\n\t"
        ".reg .b8 b0, b1;\n\t"
        ".reg .b32 t1;\n\t"
        "shr.u32 t1, %2, 8;\n\t"
        "cvt.u8.u32 b0, %2;\n\t"
        "cvt.u8.u32 b1, t1;\n\t"
        "cvt.rn.bf16x2.e2m1x2 %0, b0;\n\t"
        "cvt.rn.bf16x2.e2m1x2 %1, b1;\n\t"
        "}" : "=r"(w0), "=r"(w1) : "r"(q16));
    float p = bf16x2_hi_f32(w0) * x0.y;
    p = fmaf(bf16x2_lo_f32(w0), x0.x, p);
    p = fmaf(bf16x2_hi_f32(w1), x0.w, p);
    p = fmaf(bf16x2_lo_f32(w1), x0.z, p);
    return p;
}

/* Streaming FP4 block-16 dot helper against preloaded float4 activation registers.
 * Uses native SM121 cvt.rn.bf16x2.e2m1x2 + zero-FMA-pipe BF16->F32 shift/mask (100% bit-exact, minimal regs!). */
__device__ __forceinline__ float fp4_block16_dot_reg(
    uint32_t qa, uint32_t qb,
    const float4& x0, const float4& x1, const float4& x2, const float4& x3)
{
    auto pair_bf16 = [](uint32_t byte_val) -> uint32_t {
        uint32_t out;
        asm("{\n\t"
            ".reg .b8 qb;\n\t"
            "cvt.u8.u32 qb, %1;\n\t"
            "cvt.rn.bf16x2.e2m1x2 %0, qb;\n\t"
            "}" : "=r"(out) : "r"(byte_val));
        return out;
    };
    uint32_t w = pair_bf16(qa);
    float p = bf16x2_hi_f32(w) * x0.y;
    p = fmaf(bf16x2_lo_f32(w), x0.x, p);
    w = pair_bf16(qa >> 8);
    p = fmaf(bf16x2_hi_f32(w), x0.w, p);
    p = fmaf(bf16x2_lo_f32(w), x0.z, p);
    w = pair_bf16(qa >> 16);
    p = fmaf(bf16x2_hi_f32(w), x1.y, p);
    p = fmaf(bf16x2_lo_f32(w), x1.x, p);
    w = pair_bf16(qa >> 24);
    p = fmaf(bf16x2_hi_f32(w), x1.w, p);
    p = fmaf(bf16x2_lo_f32(w), x1.z, p);

    w = pair_bf16(qb);
    p = fmaf(bf16x2_hi_f32(w), x2.y, p);
    p = fmaf(bf16x2_lo_f32(w), x2.x, p);
    w = pair_bf16(qb >> 8);
    p = fmaf(bf16x2_hi_f32(w), x2.w, p);
    p = fmaf(bf16x2_lo_f32(w), x2.z, p);
    w = pair_bf16(qb >> 16);
    p = fmaf(bf16x2_hi_f32(w), x3.y, p);
    p = fmaf(bf16x2_lo_f32(w), x3.x, p);
    w = pair_bf16(qb >> 24);
    p = fmaf(bf16x2_hi_f32(w), x3.w, p);
    p = fmaf(bf16x2_lo_f32(w), x3.z, p);
    return p;
}

/* Native Blackwell HFMA2.BF16 block-16 FP4 dot against pre-packed BF16x2 activation registers.
 * 8x HFMA2.BF16 (dual-ILP) per 16 weights + FP32 outer block-scale accumulation. */
__device__ __forceinline__ float fp4_block16_dot_bf16_reg(
    uint32_t qa, uint32_t qb,
    const uint2& x0, const uint2& x1, const uint2& x2, const uint2& x3)
{
    uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
    e2m1x8_to_bf16x2x4_sm121(qa, w0, w1, w2, w3);
    e2m1x8_to_bf16x2x4_sm121(qb, w4, w5, w6, w7);
    uint32_t p0, p1;
    asm("mul.bf16x2 %0, %2, %6;\n\t"
        "mul.bf16x2 %1, %3, %7;\n\t"
        "fma.rn.bf16x2 %0, %4, %8, %0;\n\t"
        "fma.rn.bf16x2 %1, %5, %9, %1;\n"
        : "=r"(p0), "=r"(p1)
        : "r"(w0), "r"(w1), "r"(w2), "r"(w3),
          "r"(x0.x), "r"(x0.y), "r"(x1.x), "r"(x1.y));
    asm("fma.rn.bf16x2 %0, %2, %6, %0;\n\t"
        "fma.rn.bf16x2 %1, %3, %7, %1;\n\t"
        "fma.rn.bf16x2 %0, %4, %8, %0;\n\t"
        "fma.rn.bf16x2 %1, %5, %9, %1;\n"
        : "+r"(p0), "+r"(p1)
        : "r"(w4), "r"(w5), "r"(w6), "r"(w7),
          "r"(x2.x), "r"(x2.y), "r"(x3.x), "r"(x3.y));
    return (bf16x2_lo_f32(p0) + bf16x2_hi_f32(p0)) + (bf16x2_lo_f32(p1) + bf16x2_hi_f32(p1));
}

__device__ __forceinline__ float fp4_block16_dot(uint32_t qa, uint32_t qb, const float* __restrict__ xt) {
    return fp4_block16_dot_reg(qa, qb,
        *(const float4*)(xt + 0u), *(const float4*)(xt + 4u),
        *(const float4*)(xt + 8u), *(const float4*)(xt + 12u));
}

/* Streaming FP8-4 dot helper (1 x uint32_t = 4 weights against float4 activation, native BF16 unpack, 100% bit-exact!) */
__device__ __forceinline__ float fp8_quad_dot(uint32_t qw, const float4& xv) {
    uint32_t b01, b23;
    asm("{\n\t"
        ".reg .b16 h01, h23;\n\t"
        "mov.b32 {h01, h23}, %2;\n\t"
        "cvt.rn.bf16x2.e4m3x2 %0, h01;\n\t"
        "cvt.rn.bf16x2.e4m3x2 %1, h23;\n\t"
        "}" : "=r"(b01), "=r"(b23) : "r"(qw));
    return fmaf(bf16x2_lo_f32(b01), xv.x, fmaf(bf16x2_hi_f32(b01), xv.y,
           fmaf(bf16x2_lo_f32(b23), xv.z, bf16x2_hi_f32(b23) * xv.w)));
}

/* Streaming BF16-8 dot helper (1 x uint4 = 8 weights against 2 x float4 activations, zero F2F) */
__device__ __forceinline__ float bf16_oct_dot(const uint4& wv, const float4& x0, const float4& x1) {
    return fmaf(bf16x2_lo_f32(wv.x), x0.x,
           fmaf(bf16x2_hi_f32(wv.x), x0.y,
           fmaf(bf16x2_lo_f32(wv.y), x0.z,
           fmaf(bf16x2_hi_f32(wv.y), x0.w,
           fmaf(bf16x2_lo_f32(wv.z), x1.x,
           fmaf(bf16x2_hi_f32(wv.z), x1.y,
           fmaf(bf16x2_lo_f32(wv.w), x1.z,
                bf16x2_hi_f32(wv.w) * x1.w)))))));
}

/* ============================================================================
 * 5. SM121 Native PTX Tensor-Core Helpers (FP16 & BF16 m16n8k16 MMA)
 * ============================================================================ */

__device__ __forceinline__ void e4m3x4_to_f16x2_quad_sm121(
    uint32_t sc4, uint32_t& s0, uint32_t& s1, uint32_t& s2, uint32_t& s3)
{
    const __half2_raw h01_r = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(sc4 & 0xffffu), __NV_E4M3);
    const __half2_raw h23_r = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(sc4 >> 16), __NV_E4M3);
    const uint32_t b01 = *(const uint32_t*)&h01_r;
    const uint32_t b23 = *(const uint32_t*)&h23_r;
    asm("prmt.b32 %0, %4, %4, 0x1010;\n\t"
        "prmt.b32 %1, %4, %4, 0x3232;\n\t"
        "prmt.b32 %2, %5, %5, 0x1010;\n\t"
        "prmt.b32 %3, %5, %5, 0x3232;\n"
        : "=r"(s0), "=r"(s1), "=r"(s2), "=r"(s3) : "r"(b01), "r"(b23));
}

__device__ __forceinline__ uint32_t e2m1x2_scaled_f16x2_sm121(uint8_t qbyte, uint32_t sc_f16x2) {
    const __half2_raw v_r = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)qbyte, __NV_E2M1);
    const __half2 v = __half2(v_r);
    const __half2 s = *(const __half2*)&sc_f16x2;
    const __half2 p = __hmul2(v, s);
    return *(const uint32_t*)&p;
}

/* Native SM121 16x NVFP4 (E2M1) + UE4M3 block scale -> 16x FP8 E4M3 (pre-scaled by 0.125f = 2^-3).
 * |e2m1| <= 6, 0 <= bscale <= 448 -> |e2m1 * bscale * 0.125f| <= 336 <= 448 (ZERO saturation!).
 * Exact power-of-2 shift avoids mantissa rounding loss; caller multiplies outer scale by 8.0f. */
__device__ __forceinline__ uint4 e2m1x16_scaled_to_e4m3x16_sm121(uint2 q16, uint8_t bscale_u8) {
    const uint16_t pair = (uint16_t)bscale_u8 | ((uint16_t)bscale_u8 << 8);
    const __half2_raw bs_r = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)pair, __NV_E4M3);
    const __half2 sc = __hmul2(__half2(bs_r), __float2half2_rn(0.125f));
    auto cvt4 = [&](uint32_t w) -> uint32_t {
        const __half2 h0 = __hmul2(__half2(__nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)(w & 0xFFu), __NV_E2M1)), sc);
        const __half2 h1 = __hmul2(__half2(__nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)((w >> 8) & 0xFFu), __NV_E2M1)), sc);
        const uint16_t e0 = (uint16_t)__nv_cvt_halfraw2_to_fp8x2(static_cast<__half2_raw>(h0), __NV_SATFINITE, __NV_E4M3);
        const uint16_t e1 = (uint16_t)__nv_cvt_halfraw2_to_fp8x2(static_cast<__half2_raw>(h1), __NV_SATFINITE, __NV_E4M3);
        return (uint32_t)e0 | ((uint32_t)e1 << 16);
    };
    return make_uint4(cvt4(q16.x), cvt4(q16.x >> 16), cvt4(q16.y), cvt4(q16.y >> 16));
}

/* Native Blackwell SM121 16x E2M1 * UE4M3 -> 16x E5M2 exact-range unpack (ZERO 0.125f downscale!):
 * |e2m1| in {0, 0.5..6}, bscale in [2^-9, 448] -> |e2m1 * bscale| in [2^-10, 2688], which lies 100%
 * inside E5M2's normal range [2^-14, 57344] with ZERO underflow, ZERO saturation, and 1 fewer HMUL2! */
__device__ __forceinline__ uint4 e2m1x16_scaled_to_e5m2x16_sm121(uint2 q16, uint8_t bscale_u8) {
    const uint16_t pair = (uint16_t)bscale_u8 | ((uint16_t)bscale_u8 << 8);
    const __half2 sc = __half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)pair, __NV_E4M3));
    auto cvt4 = [&](uint32_t w) -> uint32_t {
        const __half2 h0 = __hmul2(__half2(__nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)(w & 0xFFu), __NV_E2M1)), sc);
        const __half2 h1 = __hmul2(__half2(__nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)((w >> 8) & 0xFFu), __NV_E2M1)), sc);
        const uint16_t e0 = (uint16_t)__nv_cvt_halfraw2_to_fp8x2(static_cast<__half2_raw>(h0), __NV_SATFINITE, __NV_E5M2);
        const uint16_t e1 = (uint16_t)__nv_cvt_halfraw2_to_fp8x2(static_cast<__half2_raw>(h1), __NV_SATFINITE, __NV_E5M2);
        return (uint32_t)e0 | ((uint32_t)e1 << 16);
    };
    return make_uint4(cvt4(q16.x), cvt4(q16.x >> 16), cvt4(q16.y), cvt4(q16.y >> 16));
}

__device__ __forceinline__ void mma_m16n8k16_f16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint2 pack_bf16x4(const float4& v) {
    const __nv_bfloat162 b0 = __float22bfloat162_rn(make_float2(v.x, v.y));
    const __nv_bfloat162 b1 = __float22bfloat162_rn(make_float2(v.z, v.w));
    return make_uint2(*(const uint32_t*)&b0, *(const uint32_t*)&b1);
}

__device__ __forceinline__ float fast_rcp_f32(float x) {
    float r;
    asm("rcp.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    r = fmaf(fmaf(-x, r, 1.0f), r, r); /* 1-step NR -> full 24-bit IEEE FP32 accuracy, 0 CALL.REL! */
    return r;
}

__device__ __forceinline__ float fast_sigmoid_f32(float x) {
    const float e = expf(-fabsf(x));   /* Always in [0, 1]: exact IEEE exp, 0 overflow, 0 CALL.REL! */
    const float r = fast_rcp_f32(1.0f + e);
    return (x >= 0.0f) ? r : (e * r);
}

__device__ __forceinline__ float fast_silu_f32(float x) {
    return x * fast_sigmoid_f32(x);
}

__device__ __forceinline__ uint32_t pack_f16x2_clamped(float a, float b) {
    const __half2 h = __floats2half2_rn(fminf(fmaxf(a, -65500.0f), 65500.0f),
                                        fminf(fmaxf(b, -65500.0f), 65500.0f));
    return *(const uint32_t*)&h;
}

__device__ __forceinline__ uint32_t e4m3_to_bf16x2_sm121(uint8_t sc) {
    const uint16_t pair = (uint16_t)sc | ((uint16_t)sc << 8);
    uint32_t out;
    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(out) : "h"(pair));
    return out;
}

__device__ __forceinline__ void e4m3x2_to_bf16x2_pair_sm121(
    uint16_t sc2, uint32_t& s0, uint32_t& s1)
{
    uint32_t both;
    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(both) : "h"(sc2));
    asm("prmt.b32 %0, %2, %2, 0x1010;\n\t"
        "prmt.b32 %1, %2, %2, 0x3232;"
        : "=r"(s0), "=r"(s1) : "r"(both));
}

__device__ __forceinline__ void e4m3x4_to_bf16x2_quad_sm121(
    uint32_t sc4, uint32_t& s0, uint32_t& s1, uint32_t& s2, uint32_t& s3)
{
    asm("{\n\t"
        ".reg .b16 h01, h23;\n\t"
        ".reg .b32 b01, b23;\n\t"
        "mov.b32 {h01, h23}, %4;\n\t"
        "cvt.rn.bf16x2.e4m3x2 b01, h01;\n\t"
        "cvt.rn.bf16x2.e4m3x2 b23, h23;\n\t"
        "prmt.b32 %0, b01, b01, 0x1010;\n\t"
        "prmt.b32 %1, b01, b01, 0x3232;\n\t"
        "prmt.b32 %2, b23, b23, 0x1010;\n\t"
        "prmt.b32 %3, b23, b23, 0x3232;\n\t"
        "}"
        : "=r"(s0), "=r"(s1), "=r"(s2), "=r"(s3) : "r"(sc4));
}

__device__ __forceinline__ void e4m3x4_to_bf16x2x2_sm121(
    uint32_t qw, uint32_t& b01, uint32_t& b23)
{
    const uint16_t lo = (uint16_t)(qw & 0xffffu);
    const uint16_t hi = (uint16_t)(qw >> 16);
    asm("cvt.rn.bf16x2.e4m3x2 %0, %2;\n\t"
        "cvt.rn.bf16x2.e4m3x2 %1, %3;"
        : "=r"(b01), "=r"(b23) : "h"(lo), "h"(hi));
}

__device__ __forceinline__ void e2m1x8_scaled_to_bf16x2x4_sm121(
    uint32_t packed8, uint32_t sc_bf16x2,
    uint32_t& w0, uint32_t& w1, uint32_t& w2, uint32_t& w3)
{
    asm("{\n\t"
        ".reg .b8 b0, b1, b2, b3;\n\t"
        ".reg .b32 t1, t2, t3;\n\t"
        ".reg .b32 v0, v1, v2, v3;\n\t"
        "shr.u32 t1, %4, 8;\n\t"
        "shr.u32 t2, %4, 16;\n\t"
        "shr.u32 t3, %4, 24;\n\t"
        "cvt.u8.u32 b0, %4;\n\t"
        "cvt.u8.u32 b1, t1;\n\t"
        "cvt.u8.u32 b2, t2;\n\t"
        "cvt.u8.u32 b3, t3;\n\t"
        "cvt.rn.bf16x2.e2m1x2 v0, b0;\n\t"
        "cvt.rn.bf16x2.e2m1x2 v1, b1;\n\t"
        "cvt.rn.bf16x2.e2m1x2 v2, b2;\n\t"
        "cvt.rn.bf16x2.e2m1x2 v3, b3;\n\t"
        "mul.bf16x2 %0, v0, %5;\n\t"
        "mul.bf16x2 %1, v1, %5;\n\t"
        "mul.bf16x2 %2, v2, %5;\n\t"
        "mul.bf16x2 %3, v3, %5;\n\t"
        "}"
        : "=&r"(w0), "=&r"(w1), "=&r"(w2), "=&r"(w3)
        : "r"(packed8), "r"(sc_bf16x2));
}

__device__ __forceinline__ void mma_m16n8k16_bf16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t f32_to_tf32_rna(float x) {
    uint32_t out;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(out) : "f"(x));
    return out;
}

__device__ __forceinline__ void mma_m16n8k8_tf32_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_m16n8k32_e4m3_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

/* Native SM121 UE4M3 block-scale * exact 0.125f (2^-3) -> packed BF16x2 (0x3E00 = BF16 0.125). */
__device__ __forceinline__ uint32_t ue4m3_scaled0125_to_bf16x2_sm121(uint8_t sc) {
    const uint16_t pair = (uint16_t)sc | ((uint16_t)sc << 8);
    const uint32_t c0125 = 0x3E003E00u;
    uint32_t out;
    asm("{\n\t"
        ".reg .b32 tmp;\n\t"
        "cvt.rn.bf16x2.e4m3x2 tmp, %1;\n\t"
        "mul.bf16x2 %0, tmp, %2;\n\t"
        "}" : "=r"(out) : "h"(pair), "r"(c0125));
    return out;
}

/* Native SM121 8x NVFP4 (E2M1) * pre-scaled BF16x2 -> 8x FP8 E4M3 (2x uint32_t, 0 PRMTs via F2FP.UNPACK_B_MERGE_C). */
__device__ __forceinline__ void e2m1x8_scaled_to_e4m3x8_sm121(
    uint32_t packed8, uint32_t sc_bf16x2,
    uint32_t& out_lo, uint32_t& out_hi)
{
    asm("{\n\t"
        ".reg .b8 b0, b1, b2, b3;\n\t"
        ".reg .b16 e0, e1, e2, e3;\n\t"
        ".reg .b32 t1, t2, t3;\n\t"
        ".reg .b32 v0, v1, v2, v3;\n\t"
        "shr.u32 t1, %2, 8;\n\t"
        "shr.u32 t2, %2, 16;\n\t"
        "shr.u32 t3, %2, 24;\n\t"
        "cvt.u8.u32 b0, %2;\n\t"
        "cvt.u8.u32 b1, t1;\n\t"
        "cvt.u8.u32 b2, t2;\n\t"
        "cvt.u8.u32 b3, t3;\n\t"
        "cvt.rn.bf16x2.e2m1x2 v0, b0;\n\t"
        "cvt.rn.bf16x2.e2m1x2 v1, b1;\n\t"
        "cvt.rn.bf16x2.e2m1x2 v2, b2;\n\t"
        "cvt.rn.bf16x2.e2m1x2 v3, b3;\n\t"
        "mul.bf16x2 v0, v0, %3;\n\t"
        "mul.bf16x2 v1, v1, %3;\n\t"
        "mul.bf16x2 v2, v2, %3;\n\t"
        "mul.bf16x2 v3, v3, %3;\n\t"
        "cvt.rn.satfinite.e4m3x2.bf16x2 e0, v0;\n\t"
        "cvt.rn.satfinite.e4m3x2.bf16x2 e1, v1;\n\t"
        "cvt.rn.satfinite.e4m3x2.bf16x2 e2, v2;\n\t"
        "cvt.rn.satfinite.e4m3x2.bf16x2 e3, v3;\n\t"
        "mov.b32 %0, {e0, e1};\n\t"
        "mov.b32 %1, {e2, e3};\n\t"
        "}"
        : "=r"(out_lo), "=r"(out_hi)
        : "r"(packed8), "r"(sc_bf16x2));
}

/* Native SM121 16x NVFP4 (E2M1) * (UE4M3 * 0.125f) -> 16x FP8 E4M3 via BF16 (0 saturation, 0 PRMTs). */
__device__ __forceinline__ uint4 e2m1x16_scaled0125_to_e4m3x16_sm121(uint2 q16, uint8_t bscale_u8) {
    const uint32_t sc_bf16x2 = ue4m3_scaled0125_to_bf16x2_sm121(bscale_u8);
    uint4 out;
    e2m1x8_scaled_to_e4m3x8_sm121(q16.x, sc_bf16x2, out.x, out.y);
    e2m1x8_scaled_to_e4m3x8_sm121(q16.y, sc_bf16x2, out.z, out.w);
    return out;
}

__device__ __forceinline__ void float4_to_bf16x4_hilo(
    const float4& v, uint2& hi, uint2& lo)
{
    const __nv_bfloat162 h0 = __float22bfloat162_rn(make_float2(v.x, v.y));
    const __nv_bfloat162 h1 = __float22bfloat162_rn(make_float2(v.z, v.w));
    const float2 f0 = __bfloat1622float2(h0);
    const float2 f1 = __bfloat1622float2(h1);
    const __nv_bfloat162 l0 = __float22bfloat162_rn(make_float2(v.x - f0.x, v.y - f0.y));
    const __nv_bfloat162 l1 = __float22bfloat162_rn(make_float2(v.z - f1.x, v.w - f1.y));
    hi = make_uint2(*(const uint32_t*)&h0, *(const uint32_t*)&h1);
    lo = make_uint2(*(const uint32_t*)&l0, *(const uint32_t*)&l1);
}

} /* namespace sm121 */
} /* namespace sparkles */
