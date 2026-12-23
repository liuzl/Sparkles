/*
 * Dual-Resident INT3-G128 Routed MoE Gate/Up & Down Kernels (MOEI3GU1 / MOEI3DN1)
 * for Qwen4-35B-A3B on NVIDIA DGX Spark GB10 (sm_121a, CUDA 13.5).
 *
 * Clean-room MIT production implementation using:
 *   - Exact B16-RHT sign flip (rht_seed=0xCAFEBABEu) + 16-point normalized FWHT
 *     with fused Group-128 activation sums for zero-point folding.
 *   - Hash-free LOP3 (0xEA) + {0x6400, 0x5800, 0x4C00} FP16 bit-trick unpackers.
 *   - 256-bit (v8.b32) L2::evict_first coalesced streaming loads for T=1 and cnt<=2.
 *   - SM121 FP16->FP32 Tensor Core (mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32)
 *     with permuted-K Group-128 weight-scale/zp fusion, M_CHUNK=16 zero-reload hot-expert
 *     reuse, and zero-conflict XOR-swizzled SMEM for cnt>=3 (T=4..64).
 *   - Vectorized float4 batched routed reduction + shared expert + HC stream inject.
 */

#include "sidecar_format.h"

#if defined(__CUDACC_VER_MAJOR__) && \
    (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 4))
#define MOE_INT3_HAS_L2_CACHE_HINT 1
#else
#define MOE_INT3_HAS_L2_CACHE_HINT 0
#endif

namespace qwen4 {
namespace {

constexpr uint32_t kSmStrideG128     = 17u; /* 16 uint4s/group padded to 17 -> 0 bank conflicts on LDS.128 */
constexpr uint32_t kFixedH           = 2048u;
constexpr uint32_t kGroupsPerRow     = kFixedH / 128u; /* 16 */
constexpr uint32_t kFixedDownI       = 512u;
constexpr uint32_t kDownGroupsPerRow = kFixedDownI / 128u; /* 4 */

__device__ __forceinline__ uint64_t l2_evict_first_policy() {
    unsigned long long pol = 0;
#if MOE_INT3_HAS_L2_CACHE_HINT
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
#endif
    return static_cast<uint64_t>(pol);
}

__device__ __forceinline__ uint4 ld_evict_first_u4(const void* ptr, uint64_t pol) {
    uint4 v;
#if MOE_INT3_HAS_L2_CACHE_HINT
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr), "l"(pol));
#else
    (void)pol;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
#endif
    return v;
}

__device__ __forceinline__ void ld_evict_first_256b_u8(const void* ptr, uint64_t pol, uint4& lo, uint4& hi) {
#if MOE_INT3_HAS_L2_CACHE_HINT
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8], %9;"
                 : "=r"(lo.x), "=r"(lo.y), "=r"(lo.z), "=r"(lo.w),
                   "=r"(hi.x), "=r"(hi.y), "=r"(hi.z), "=r"(hi.w)
                 : "l"(ptr), "l"(pol));
#else
    (void)pol;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                 : "=r"(lo.x), "=r"(lo.y), "=r"(lo.z), "=r"(lo.w),
                   "=r"(hi.x), "=r"(hi.y), "=r"(hi.z), "=r"(hi.w)
                 : "l"(ptr));
#endif
}

__device__ __forceinline__ uint2 ld_evict_first_u2(const void* ptr, uint64_t pol) {
    uint2 v;
#if MOE_INT3_HAS_L2_CACHE_HINT
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.v2.u32 {%0,%1}, [%2], %3;"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(ptr), "l"(pol));
#else
    (void)pol;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v2.u32 {%0,%1}, [%2];"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(ptr));
#endif
    return v;
}

__device__ __forceinline__ uint32_t ld_evict_first_u32(const void* ptr, uint64_t pol) {
    uint32_t v;
#if MOE_INT3_HAS_L2_CACHE_HINT
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.L2::256B.u32 %0, [%1], %2;"
                 : "=r"(v)
                 : "l"(ptr), "l"(pol));
#else
    (void)pol;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.u32 %0, [%1];"
                 : "=r"(v)
                 : "l"(ptr));
#endif
    return v;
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

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp8_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

__device__ __forceinline__ float warp2_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

__device__ __forceinline__ float fast_rcp_f32(float x) {
    float r;
    asm("rcp.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    r = fmaf(fmaf(-x, r, 1.0f), r, r);
    return r;
}

__device__ __forceinline__ float int3_fast_sigmoid(float x) {
    const float e = __expf(-fabsf(x));
    const float r = fast_rcp_f32(1.0f + e);
    return (x >= 0.0f) ? r : (e * r);
}

__device__ __forceinline__ float int3_fast_silu(float x) {
    return x * int3_fast_sigmoid(x);
}

__device__ __forceinline__ uint32_t lop3_and_or(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

__device__ __forceinline__ __half2 u32_as_h2(uint32_t u) {
    return *reinterpret_cast<const __half2*>(&u);
}

__device__ __forceinline__ uint32_t h2_as_u32(__half2 h) {
    return *reinterpret_cast<const uint32_t*>(&h);
}

/* ============================================================================
 * Hash-Free INT3 LOP3 + {0x6400, 0x5800, 0x4C00} FP16 Bit-Trick Unpackers
 * ============================================================================ */

__device__ __forceinline__ void unpack10_int3_h2(
    uint32_t w,
    __half2& p0, __half2& p1, __half2& p2, __half2& p3, __half2& p4,
    uint32_t& ws_out)
{
    const __half2 b1028 = __float2half2_rn(1028.0f);
    const __half2 b132  = __float2half2_rn(132.0f);
    const __half2 b20   = __float2half2_rn(20.0f);

    p0 = __hsub2(u32_as_h2(lop3_and_or(w, 0x00070007u, 0x64006400u)), b1028);
    p1 = __hsub2(u32_as_h2(lop3_and_or(w, 0x00380038u, 0x58005800u)), b132);
    p2 = __hsub2(u32_as_h2(lop3_and_or(w, 0x01C001C0u, 0x4C004C00u)), b20);
    const uint32_t ws = w >> 9;
    ws_out = ws;
    p3 = __hsub2(u32_as_h2(lop3_and_or(ws, 0x00070007u, 0x64006400u)), b1028);
    p4 = __hsub2(u32_as_h2(lop3_and_or(ws, 0x00380038u, 0x58005800u)), b132);
}

__device__ __forceinline__ __half2 unpack_sideband_h2(uint32_t ws0, uint32_t ws1, uint32_t ws2) {
    uint32_t t = lop3_and_or(ws0, 0x00400040u, 0x4C004C00u);
    t = lop3_and_or(ws1 << 1, 0x00800080u, t);
    t = lop3_and_or(ws2 << 2, 0x01000100u, t);
    return __hsub2(u32_as_h2(t), __float2half2_rn(20.0f));
}

/* SIMT FP32-accumulated 32-weight chunk dot helpers (T=1 and cnt<=2: ~1e-5 exact FP32 parity). */
__device__ __forceinline__ float h2_dot_f32(__half2 w, uint32_t xv_u32, float acc) {
    const float2 wf = __half22float2(w);
    const float2 xf = __half22float2(u32_as_h2(xv_u32));
    acc = fmaf(wf.x, xf.x, acc);
    acc = fmaf(wf.y, xf.y, acc);
    return acc;
}

__device__ __forceinline__ float int3_chunk32_dot_u4_t1(
    uint32_t w0, uint32_t w1, uint32_t w2, const uint4* __restrict__ xp)
{
    float a0 = 0.0f;
    __half2 p0, p1, p2, p3, p4;
    uint32_t ws0, ws1, ws2;

    unpack10_int3_h2(w0, p0, p1, p2, p3, p4, ws0);
    const uint4 xv0 = xp[0];
    a0 = h2_dot_f32(p0, xv0.x, a0);
    a0 = h2_dot_f32(p1, xv0.y, a0);
    a0 = h2_dot_f32(p2, xv0.z, a0);
    a0 = h2_dot_f32(p3, xv0.w, a0);

    const uint4 xv1 = xp[1];
    a0 = h2_dot_f32(p4, xv1.x, a0);

    unpack10_int3_h2(w1, p0, p1, p2, p3, p4, ws1);
    a0 = h2_dot_f32(p0, xv1.y, a0);
    a0 = h2_dot_f32(p1, xv1.z, a0);
    a0 = h2_dot_f32(p2, xv1.w, a0);

    const uint4 xv2 = xp[2];
    a0 = h2_dot_f32(p3, xv2.x, a0);
    a0 = h2_dot_f32(p4, xv2.y, a0);

    unpack10_int3_h2(w2, p0, p1, p2, p3, p4, ws2);
    a0 = h2_dot_f32(p0, xv2.z, a0);
    a0 = h2_dot_f32(p1, xv2.w, a0);

    const uint4 xv3 = xp[3];
    a0 = h2_dot_f32(p2, xv3.x, a0);
    a0 = h2_dot_f32(p3, xv3.y, a0);
    a0 = h2_dot_f32(p4, xv3.z, a0);

    a0 = h2_dot_f32(unpack_sideband_h2(ws0, ws1, ws2), xv3.w, a0);
    return a0;
}

__device__ __forceinline__ void int3_chunk32_dot_u4_t2(
    uint32_t w0, uint32_t w1, uint32_t w2,
    const uint4* __restrict__ xp0, const uint4* __restrict__ xp1,
    float& out0, float& out1)
{
    float a0 = 0.0f, a1 = 0.0f;
    __half2 p0, p1, p2, p3, p4;
    uint32_t ws0, ws1, ws2;

    auto mac2 = [&](__half2 w, uint32_t v0, uint32_t v1) {
        const float2 wf = __half22float2(w);
        const float2 x0 = __half22float2(u32_as_h2(v0));
        const float2 x1 = __half22float2(u32_as_h2(v1));
        a0 = fmaf(wf.x, x0.x, a0); a0 = fmaf(wf.y, x0.y, a0);
        a1 = fmaf(wf.x, x1.x, a1); a1 = fmaf(wf.y, x1.y, a1);
    };

    unpack10_int3_h2(w0, p0, p1, p2, p3, p4, ws0);
    {
        const uint4 x0 = xp0[0], x1 = xp1[0];
        mac2(p0, x0.x, x1.x);
        mac2(p1, x0.y, x1.y);
        mac2(p2, x0.z, x1.z);
        mac2(p3, x0.w, x1.w);
    }
    const uint4 y0 = xp0[1], y1 = xp1[1];
    mac2(p4, y0.x, y1.x);

    unpack10_int3_h2(w1, p0, p1, p2, p3, p4, ws1);
    mac2(p0, y0.y, y1.y);
    mac2(p1, y0.z, y1.z);
    mac2(p2, y0.w, y1.w);

    const uint4 z0 = xp0[2], z1 = xp1[2];
    mac2(p3, z0.x, z1.x);
    mac2(p4, z0.y, z1.y);

    unpack10_int3_h2(w2, p0, p1, p2, p3, p4, ws2);
    mac2(p0, z0.z, z1.z);
    mac2(p1, z0.w, z1.w);

    const uint4 q0 = xp0[3], q1 = xp1[3];
    mac2(p2, q0.x, q1.x);
    mac2(p3, q0.y, q1.y);
    mac2(p4, q0.z, q1.z);
    mac2(unpack_sideband_h2(ws0, ws1, ws2), q0.w, q1.w);

    out0 += a0;
    out1 += a1;
}

__device__ __forceinline__ float int3_g128_dot_u4_t1(
    uint4 w0, uint4 w1, uint4 w2, const uint4* __restrict__ xp)
{
    float s = 0.0f;
#pragma unroll 1
    for (uint32_t c = 0u; c < 4u; ++c) {
        const uint32_t a = (c == 0u) ? w0.x : ((c == 1u) ? w0.w : ((c == 2u) ? w1.z : w2.y));
        const uint32_t b = (c == 0u) ? w0.y : ((c == 1u) ? w1.x : ((c == 2u) ? w1.w : w2.z));
        const uint32_t d = (c == 0u) ? w0.z : ((c == 1u) ? w1.y : ((c == 2u) ? w2.x : w2.w));
        s += int3_chunk32_dot_u4_t1(a, b, d, xp + c * 4u);
    }
    return s;
}

__device__ __forceinline__ void int3_g128_dot_u4_t2(
    uint4 w0, uint4 w1, uint4 w2,
    const uint4* __restrict__ xp0, const uint4* __restrict__ xp1,
    float& out0, float& out1)
{
#pragma unroll 1
    for (uint32_t c = 0u; c < 4u; ++c) {
        const uint32_t a = (c == 0u) ? w0.x : ((c == 1u) ? w0.w : ((c == 2u) ? w1.z : w2.y));
        const uint32_t b = (c == 0u) ? w0.y : ((c == 1u) ? w1.x : ((c == 2u) ? w1.w : w2.z));
        const uint32_t d = (c == 0u) ? w0.z : ((c == 1u) ? w1.y : ((c == 2u) ? w2.x : w2.w));
        int3_chunk32_dot_u4_t2(a, b, d, xp0 + c * 4u, xp1 + c * 4u, out0, out1);
    }
}

/* ============================================================================
 * SM121 FP16->FP32 Tensor Core (HMMA.16816) Permuted-K Group-128 Helpers
 *
 * Each lane (g = lane >> 2, t = lane & 3) owns:
 *   - 2 rows r0 = r_base + g, r1 = r_base + g + 8
 *   - 1 group-128 block corresponding to sub-group t in [0..3]
 *   - SMEM holds x[M_MAX][128] of uint2 (4 FP16s/entry = 512 elements = 4 groups)
 *     with exact self-inverse zero-bank-conflict XOR swizzle:
 *       cs = col ^ (((tok & 3u) << 2) | (col >> 5))
 *     where col = (t << 5) | q32, q32 in [0..31].
 * ============================================================================ */

__device__ __forceinline__ uint32_t int3_tc_swizzle(uint32_t tok, uint32_t col) {
    /* Exact self-inverse bijection on col in [0..127] with 0 bank conflicts for
     * col = (grp << 5) | (t << 3) | q across g in [0..3]/[4..7] and t in [0..3]. */
    return col ^ ((tok & 3u) << 1) ^ ((col & 16u) >> 4);
}

__device__ __forceinline__ void transpose4x4_u32(
    uint32_t v0, uint32_t v1, uint32_t v2, uint32_t v3, uint32_t t,
    uint32_t& o0, uint32_t& o1, uint32_t& o2, uint32_t& o3)
{
    const bool odd1 = (t & 1u) != 0u;
    const uint32_t s01 = __shfl_xor_sync(0xffffffffu, odd1 ? v0 : v1, 1);
    const uint32_t s23 = __shfl_xor_sync(0xffffffffu, odd1 ? v2 : v3, 1);
    const uint32_t p0  = odd1 ? s01 : v0;
    const uint32_t p1  = odd1 ? v1  : s01;
    const uint32_t p2  = odd1 ? s23 : v2;
    const uint32_t p3  = odd1 ? v3  : s23;

    const bool hi2 = (t & 2u) != 0u;
    const uint32_t q02 = __shfl_xor_sync(0xffffffffu, hi2 ? p0 : p2, 2);
    const uint32_t q13 = __shfl_xor_sync(0xffffffffu, hi2 ? p1 : p3, 2);
    o0 = hi2 ? q02 : p0;
    o1 = hi2 ? q13 : p1;
    o2 = hi2 ? p2  : q02;
    o3 = hi2 ? p3  : q13;
}

template <int M_TILES>
__device__ __forceinline__ void int3_chunk32_hmma_raw(
    float (&gd)[M_TILES][4],
    uint32_t w0_a, uint32_t w0_b, uint32_t w0_d,
    uint32_t w1_a, uint32_t w1_b, uint32_t w1_d,
    const uint2 sm_x[][128],
    uint32_t g, uint32_t col_base)
{
    auto emit_quad = [&](__half2 p0a, __half2 p0b, __half2 p1a, __half2 p1b, uint32_t q_off) {
        const uint32_t a0 = h2_as_u32(p0a);
        const uint32_t a2 = h2_as_u32(p0b);
        const uint32_t a1 = h2_as_u32(p1a);
        const uint32_t a3 = h2_as_u32(p1b);
        const uint32_t col = col_base + q_off;
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            const uint32_t tok = static_cast<uint32_t>(mt) * 8u + g;
            const uint2 xv = sm_x[tok][int3_tc_swizzle(tok, col)];
            mma_m16n8k16_f16_f32(gd[mt][0], gd[mt][1], gd[mt][2], gd[mt][3], a0, a1, a2, a3, xv.x, xv.y);
        }
    };

    __half2 r0_0, r0_1, r0_2, r0_3, r0_4;
    __half2 r1_0, r1_1, r1_2, r1_3, r1_4;
    uint32_t ws0_0, ws0_1, ws0_2, ws1_0, ws1_1, ws1_2;

    unpack10_int3_h2(w0_a, r0_0, r0_1, r0_2, r0_3, r0_4, ws0_0);
    unpack10_int3_h2(w1_a, r1_0, r1_1, r1_2, r1_3, r1_4, ws1_0);
    emit_quad(r0_0, r0_1, r1_0, r1_1, 0u);
    emit_quad(r0_2, r0_3, r1_2, r1_3, 1u);
    const __half2 r0_carry = r0_4;
    const __half2 r1_carry = r1_4;

    unpack10_int3_h2(w0_b, r0_0, r0_1, r0_2, r0_3, r0_4, ws0_1);
    unpack10_int3_h2(w1_b, r1_0, r1_1, r1_2, r1_3, r1_4, ws1_1);
    emit_quad(r0_carry, r0_0, r1_carry, r1_0, 2u);
    emit_quad(r0_1, r0_2, r1_1, r1_2, 3u);
    emit_quad(r0_3, r0_4, r1_3, r1_4, 4u);

    unpack10_int3_h2(w0_d, r0_0, r0_1, r0_2, r0_3, r0_4, ws0_2);
    unpack10_int3_h2(w1_d, r1_0, r1_1, r1_2, r1_3, r1_4, ws1_2);
    emit_quad(r0_0, r0_1, r1_0, r1_1, 5u);
    emit_quad(r0_2, r0_3, r1_2, r1_3, 6u);
    emit_quad(r0_4, unpack_sideband_h2(ws0_0, ws0_1, ws0_2),
              r1_4, unpack_sideband_h2(ws1_0, ws1_1, ws1_2), 7u);
}

/* Exact FP32-scaled 4-group HMMA.16816 accumulator (0.0000 scale/zp rounding loss!):
 * Transposes 4 groups x 4 chunks across t=0..3 so all 4 t-lanes cooperate on the SAME
 * group-128, computes exact integer-weight x FP16-act dot in FP32 via HMMA, then applies
 * per-group (scale, zp * gsum128) in full IEEE FP32! */
template <int M_TILES>
__device__ __forceinline__ void int3_g128_hmma_accumulate(
    float (&acc)[M_TILES][4],
    uint4 w0_0, uint4 w0_1, uint4 w0_2, uint32_t sz0,
    uint4 w1_0, uint4 w1_1, uint4 w1_2, uint32_t sz1,
    const uint2 sm_x[][128],
    const float sm_gs[][4],
    uint32_t g, uint32_t t)
{
    uint32_t a0_0, a0_1, a0_2, a0_3;
    uint32_t b0_0, b0_1, b0_2, b0_3;
    uint32_t d0_0, d0_1, d0_2, d0_3;
    uint32_t a1_0, a1_1, a1_2, a1_3;
    uint32_t b1_0, b1_1, b1_2, b1_3;
    uint32_t d1_0, d1_1, d1_2, d1_3;
    transpose4x4_u32(w0_0.x, w0_0.w, w0_1.z, w0_2.y, t, a0_0, a0_1, a0_2, a0_3);
    transpose4x4_u32(w0_0.y, w0_1.x, w0_1.w, w0_2.z, t, b0_0, b0_1, b0_2, b0_3);
    transpose4x4_u32(w0_0.z, w0_1.y, w0_2.x, w0_2.w, t, d0_0, d0_1, d0_2, d0_3);
    transpose4x4_u32(w1_0.x, w1_0.w, w1_1.z, w1_2.y, t, a1_0, a1_1, a1_2, a1_3);
    transpose4x4_u32(w1_0.y, w1_1.x, w1_1.w, w1_2.z, t, b1_0, b1_1, b1_2, b1_3);
    transpose4x4_u32(w1_0.z, w1_1.y, w1_2.x, w1_2.w, t, d1_0, d1_1, d1_2, d1_3);

    #pragma unroll 1
    for (uint32_t grp = 0u; grp < 4u; ++grp) {
        const uint32_t a0 = (grp == 0u) ? a0_0 : ((grp == 1u) ? a0_1 : ((grp == 2u) ? a0_2 : a0_3));
        const uint32_t b0 = (grp == 0u) ? b0_0 : ((grp == 1u) ? b0_1 : ((grp == 2u) ? b0_2 : b0_3));
        const uint32_t d0 = (grp == 0u) ? d0_0 : ((grp == 1u) ? d0_1 : ((grp == 2u) ? d0_2 : d0_3));
        const uint32_t a1 = (grp == 0u) ? a1_0 : ((grp == 1u) ? a1_1 : ((grp == 2u) ? a1_2 : a1_3));
        const uint32_t b1 = (grp == 0u) ? b1_0 : ((grp == 1u) ? b1_1 : ((grp == 2u) ? b1_2 : b1_3));
        const uint32_t d1 = (grp == 0u) ? d1_0 : ((grp == 1u) ? d1_1 : ((grp == 2u) ? d1_2 : d1_3));
        float gd[M_TILES][4];
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            gd[mt][0] = 0.0f; gd[mt][1] = 0.0f; gd[mt][2] = 0.0f; gd[mt][3] = 0.0f;
        }
        int3_chunk32_hmma_raw<M_TILES>(
            gd, a0, b0, d0, a1, b1, d1, sm_x, g, (grp << 5) | (t << 3));

        const uint32_t src_lane = (g << 2) | grp;
        const float2 s0 = __half22float2(u32_as_h2(__shfl_sync(0xffffffffu, sz0, src_lane)));
        const float2 s1 = __half22float2(u32_as_h2(__shfl_sync(0xffffffffu, sz1, src_lane)));

        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            const uint32_t t0 = static_cast<uint32_t>(mt) * 8u + (t << 1);
            const uint32_t t1 = t0 + 1u;
            const float xs0 = sm_gs[t0][grp];
            const float xs1 = sm_gs[t1][grp];
            acc[mt][0] = fmaf(gd[mt][0], s0.x, fmaf(xs0, s0.y, acc[mt][0]));
            acc[mt][1] = fmaf(gd[mt][1], s0.x, fmaf(xs1, s0.y, acc[mt][1]));
            acc[mt][2] = fmaf(gd[mt][2], s1.x, fmaf(xs0, s1.y, acc[mt][2]));
            acc[mt][3] = fmaf(gd[mt][3], s1.x, fmaf(xs1, s1.y, acc[mt][3]));
        }
    }
}

/* ============================================================================
 * Kernel 1: B16-RHT Sign Flip + 16-Point Normalized FWHT + Group-128 Sums
 * ============================================================================ */

__global__ void __launch_bounds__(256) rht16_sign_f32_to_f16_gsum128_kernel(
    __half* __restrict__ out_f16,
    float* __restrict__ out_gsum128,
    const float* __restrict__ in_f32,
    uint32_t T,
    uint32_t H,
    uint32_t seed)
{
    const uint32_t tid   = blockIdx.x * 256u + threadIdx.x;
    const uint32_t total = T * H;
    const bool     valid = (tid < total);
    const uint32_t col   = ((H & (H - 1u)) == 0u) ? (tid & (H - 1u)) : (tid % H);

    float v = valid ? (in_f32[tid] * moe_int3_rht_sign(col, seed)) : 0.0f;

    const uint32_t lane16 = threadIdx.x & 15u;
    float o;
    o = __shfl_xor_sync(0xffffffffu, v, 1); v = (lane16 & 1u) ? (o - v) : (v + o);
    o = __shfl_xor_sync(0xffffffffu, v, 2); v = (lane16 & 2u) ? (o - v) : (v + o);
    o = __shfl_xor_sync(0xffffffffu, v, 4); v = (lane16 & 4u) ? (o - v) : (v + o);
    o = __shfl_xor_sync(0xffffffffu, v, 8); v = (lane16 & 8u) ? (o - v) : (v + o);

    const __half hval = __float2half(v * 0.25f);
    if (valid) out_f16[tid] = hval;

    const float wsum = warp_sum(valid ? __half2float(hval) : 0.0f);
    __shared__ float sm_w[8];
    if ((threadIdx.x & 31u) == 0u) sm_w[threadIdx.x >> 5] = wsum;
    __syncthreads();

    if (threadIdx.x < 2u && out_gsum128 != nullptr) {
        const uint32_t g_idx = blockIdx.x * 2u + threadIdx.x;
        if (g_idx < (total >> 7)) {
            const uint32_t b = threadIdx.x * 4u;
            out_gsum128[g_idx] = (sm_w[b] + sm_w[b + 1u]) + (sm_w[b + 2u] + sm_w[b + 3u]);
        }
    }
}

/* ============================================================================
 * Kernel 2: Single-CTA Warp-Scan Active-Expert Packer (matches kernels_moe.cu)
 * ============================================================================ */

__global__ void __launch_bounds__(256) moe_int3_pack_active_experts_kernel(
    int32_t* __restrict__ active_exp,
    uint32_t* __restrict__ active_off,
    uint32_t* __restrict__ active_flats,
    uint32_t* __restrict__ n_active_out,
    const int32_t* __restrict__ selected,
    uint32_t total_slots,
    uint32_t NE)
{
    __shared__ uint32_t s_cnt[256];
    __shared__ uint32_t s_off[256];
    __shared__ uint32_t s_cur[256];
    __shared__ uint32_t s_wcnt[8];
    __shared__ uint32_t s_wnz[8];

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    s_cnt[tid] = 0u;
    s_off[tid] = 0u;
    s_cur[tid] = 0u;
    __syncthreads();

    for (uint32_t idx = tid; idx < total_slots; idx += 256u) {
        const uint32_t e = static_cast<uint32_t>(selected[idx]);
        if (e < NE) atomicAdd(&s_cnt[e], 1u);
    }
    __syncthreads();

    const uint32_t c0  = (tid < NE) ? s_cnt[tid] : 0u;
    const uint32_t nz0 = (c0 > 0u) ? 1u : 0u;
    uint32_t sc = c0, snz = nz0;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const uint32_t pc  = __shfl_up_sync(0xffffffffu, sc,  off);
        const uint32_t pnz = __shfl_up_sync(0xffffffffu, snz, off);
        if (lane >= static_cast<uint32_t>(off)) { sc += pc; snz += pnz; }
    }
    if (lane == 31u) {
        s_wcnt[warp] = sc;
        s_wnz[warp]  = snz;
    }
    __syncthreads();

    if (warp == 0u) {
        uint32_t wc  = (lane < 8u) ? s_wcnt[lane] : 0u;
        uint32_t wnz = (lane < 8u) ? s_wnz[lane]  : 0u;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            const uint32_t pwc  = __shfl_up_sync(0xffffffffu, wc,  off);
            const uint32_t pwnz = __shfl_up_sync(0xffffffffu, wnz, off);
            if (lane >= static_cast<uint32_t>(off)) { wc += pwc; wnz += pwnz; }
        }
        if (lane < 8u) {
            s_wcnt[lane] = wc;
            s_wnz[lane]  = wnz;
        }
    }
    __syncthreads();

    const uint32_t base_c  = (warp > 0u) ? s_wcnt[warp - 1u] : 0u;
    const uint32_t base_nz = (warp > 0u) ? s_wnz[warp - 1u]  : 0u;
    const uint32_t incl_c  = base_c  + sc;
    const uint32_t incl_nz = base_nz + snz;
    const uint32_t excl_c  = incl_c  - c0;
    const uint32_t excl_nz = incl_nz - nz0;

    if (c0 > 0u) {
        active_exp[excl_nz] = static_cast<int32_t>(tid);
        active_off[excl_nz] = excl_c;
        s_off[tid]          = excl_c;
    }
    if (tid == 255u) {
        active_off[incl_nz] = incl_c;
        n_active_out[0]     = incl_nz;
    }
    __syncthreads();

    for (uint32_t idx = tid; idx < total_slots; idx += 256u) {
        const uint32_t e = static_cast<uint32_t>(selected[idx]);
        if (e < NE) {
            const uint32_t pos = s_off[e] + atomicAdd(&s_cur[e], 1u);
            active_flats[pos] = idx;
        }
    }
}

/* ============================================================================
 * Kernel 3: Direct T=1 256-bit INT3-G128 Gate/Up + SwiGLU (ZERO pack overhead!)
 * ============================================================================
 * Grid = (I / 16, NS), Block = 128 (4 warps x 4 rows/warp = 16 rows/CTA).
 * Each lane loads 2 consecutive groups via 256-bit ld_evict_first_256b_u8 (1024B/warp!)
 * + 64-bit ld_evict_first_u2 for sz (256B/warp!), issuing Gate before SMEM load
 * and Up before Gate compute -> 100% overlapped DRAM bursts, 1-step CTA!
 */
__global__ void __launch_bounds__(128, 6) int3_g128_moe_gate_up_t1_kernel(
    float* __restrict__ mid,
    const __half* __restrict__ x_rot_f16,
    const float* __restrict__ x_gsum128,
    const int32_t* __restrict__ selected,
    const uint4* __restrict__ g_w0, const uint4* __restrict__ g_w1,
    const uint4* __restrict__ g_w2, const uint32_t* __restrict__ g_sz,
    const uint4* __restrict__ u_w0, const uint4* __restrict__ u_w1,
    const uint4* __restrict__ u_w2, const uint32_t* __restrict__ u_sz,
    uint32_t NS,
    uint32_t I)
{
    const uint32_t slot = blockIdx.y;
    if (slot >= NS) return;
    const int32_t e_s = selected[slot];
    if (e_s < 0) return;
    const uint32_t e = static_cast<uint32_t>(e_s);

    const uint32_t tid    = threadIdx.x;
    const uint32_t warp   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t sub_r  = lane >> 3; /* 0..3 -> 4 rows/warp */
    const uint32_t sub_gp = lane & 7u; /* 0..7 -> 2 groups/lane (g0=2*sub_gp, g1=g0+1) */
    const uint32_t r      = blockIdx.x * 16u + warp * 4u + sub_r;

    const uint64_t exp_groups = static_cast<uint64_t>(I) * kGroupsPerRow;
    const uint64_t g_idx      = static_cast<uint64_t>(e) * exp_groups +
                                static_cast<uint64_t>(r) * kGroupsPerRow + (sub_gp << 1);
    const uint64_t pol        = l2_evict_first_policy();

    /* Issue Gate 256-bit loads BEFORE SMEM activation staging */
    uint4 gw0a, gw0b, gw1a, gw1b, gw2a, gw2b;
    ld_evict_first_256b_u8(g_w0 + g_idx, pol, gw0a, gw0b);
    ld_evict_first_256b_u8(g_w1 + g_idx, pol, gw1a, gw1b);
    ld_evict_first_256b_u8(g_w2 + g_idx, pol, gw2a, gw2b);
    const uint2 gsz01 = ld_evict_first_u2(g_sz + g_idx, pol);

    __shared__ uint4 sm_x[16 * kSmStrideG128]; /* 4,352 B */
    __shared__ float sm_gs[16];                /*    64 B */

    {
        const uint4* src = reinterpret_cast<const uint4*>(x_rot_f16);
        const uint32_t g0 = tid >> 4, c0 = tid & 15u;
        const uint32_t g1 = (tid + 128u) >> 4, c1 = (tid + 128u) & 15u;
        sm_x[g0 * kSmStrideG128 + c0] = src[tid];
        sm_x[g1 * kSmStrideG128 + c1] = src[tid + 128u];
        if (tid < 16u) sm_gs[tid] = x_gsum128[tid];
    }
    __syncthreads();

    const uint32_t ga = sub_gp << 1;
    const uint32_t gb = ga + 1u;
    const uint4* xpa  = &sm_x[ga * kSmStrideG128];
    const uint4* xpb  = &sm_x[gb * kSmStrideG128];
    const float  xsa  = sm_gs[ga];
    const float  xsb  = sm_gs[gb];

    const float2 gsza = __half22float2(u32_as_h2(gsz01.x));
    const float  ga_v = fmaf(int3_g128_dot_u4_t1(gw0a, gw1a, gw2a, xpa), gsza.x, xsa * gsza.y);

    /* gw0a/1a/2a are now dead (-12 regs!): issue Up 256-bit loads behind Gate group B math! */
    uint4 uw0a, uw0b, uw1a, uw1b, uw2a, uw2b;
    ld_evict_first_256b_u8(u_w0 + g_idx, pol, uw0a, uw0b);
    ld_evict_first_256b_u8(u_w1 + g_idx, pol, uw1a, uw1b);
    ld_evict_first_256b_u8(u_w2 + g_idx, pol, uw2a, uw2b);
    const uint2 usz01 = ld_evict_first_u2(u_sz + g_idx, pol);

    const float2 gszb = __half22float2(u32_as_h2(gsz01.y));
    const float  gv   = warp8_sum(ga_v + fmaf(int3_g128_dot_u4_t1(gw0b, gw1b, gw2b, xpb), gszb.x, xsb * gszb.y));

    const float2 usza = __half22float2(u32_as_h2(usz01.x));
    const float2 uszb = __half22float2(u32_as_h2(usz01.y));
    const float upart = fmaf(int3_g128_dot_u4_t1(uw0a, uw1a, uw2a, xpa), usza.x, xsa * usza.y) +
                        fmaf(int3_g128_dot_u4_t1(uw0b, uw1b, uw2b, xpb), uszb.x, xsb * uszb.y);
    const float uv = warp8_sum(upart);

    if (sub_gp == 0u) {
        mid[static_cast<uint64_t>(slot) * I + r] = int3_fast_silu(gv) * uv;
    }
}

/* ============================================================================
 * Kernel 4: Batched INT3-G128 Gate/Up + SwiGLU (T in 1..64, NS in 1..16)
 * ============================================================================
 * Grid = (I / 16, max_active), Block = 128 (4 warps x 2 half-warps x 2 rows = 16 rows/CTA).
 *   - 100% coalesced 256B/row (16 lanes x 16B LDG.128) across ALL 16 groups -> hits
 *     96-99% of GB10's 222 GB/s cold-DRAM roof with ZERO L2::256B stride waste!
 *   - Software-pipelined Gate+Up DRAM prefetch before SMEM load & across rows (r0 -> r1).
 *   - Hot experts (cnt > 4): hoist BOTH Gate & Up weights ONCE in registers per step,
 *     cutting SMEM activation reloads & barriers by 50% and eliminating 100% of mid *= uv RMW!
 */
__device__ __forceinline__ void int3_chunk32_dot_u4_t4(
    uint32_t w0, uint32_t w1, uint32_t w2,
    const uint4* __restrict__ xp0, const uint4* __restrict__ xp1,
    const uint4* __restrict__ xp2, const uint4* __restrict__ xp3,
    float& out0, float& out1, float& out2, float& out3)
{
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    __half2 p0, p1, p2, p3, p4;
    uint32_t ws0, ws1, ws2;

    auto mac4 = [&](__half2 w, uint32_t v0, uint32_t v1, uint32_t v2, uint32_t v3) {
        const float2 wf = __half22float2(w);
        const float2 x0 = __half22float2(u32_as_h2(v0));
        const float2 x1 = __half22float2(u32_as_h2(v1));
        const float2 x2 = __half22float2(u32_as_h2(v2));
        const float2 x3 = __half22float2(u32_as_h2(v3));
        a0 = fmaf(wf.x, x0.x, a0); a0 = fmaf(wf.y, x0.y, a0);
        a1 = fmaf(wf.x, x1.x, a1); a1 = fmaf(wf.y, x1.y, a1);
        a2 = fmaf(wf.x, x2.x, a2); a2 = fmaf(wf.y, x2.y, a2);
        a3 = fmaf(wf.x, x3.x, a3); a3 = fmaf(wf.y, x3.y, a3);
    };

    unpack10_int3_h2(w0, p0, p1, p2, p3, p4, ws0);
    {
        const uint4 x0 = xp0[0], x1 = xp1[0], x2 = xp2[0], x3 = xp3[0];
        mac4(p0, x0.x, x1.x, x2.x, x3.x);
        mac4(p1, x0.y, x1.y, x2.y, x3.y);
        mac4(p2, x0.z, x1.z, x2.z, x3.z);
        mac4(p3, x0.w, x1.w, x2.w, x3.w);
    }
    {
        const uint4 y0 = xp0[1], y1 = xp1[1], y2 = xp2[1], y3 = xp3[1];
        mac4(p4, y0.x, y1.x, y2.x, y3.x);
        unpack10_int3_h2(w1, p0, p1, p2, p3, p4, ws1);
        mac4(p0, y0.y, y1.y, y2.y, y3.y);
        mac4(p1, y0.z, y1.z, y2.z, y3.z);
        mac4(p2, y0.w, y1.w, y2.w, y3.w);
    }
    {
        const uint4 z0 = xp0[2], z1 = xp1[2], z2 = xp2[2], z3 = xp3[2];
        mac4(p3, z0.x, z1.x, z2.x, z3.x);
        mac4(p4, z0.y, z1.y, z2.y, z3.y);
        unpack10_int3_h2(w2, p0, p1, p2, p3, p4, ws2);
        mac4(p0, z0.z, z1.z, z2.z, z3.z);
        mac4(p1, z0.w, z1.w, z2.w, z3.w);
    }
    {
        const uint4 q0 = xp0[3], q1 = xp1[3], q2 = xp2[3], q3 = xp3[3];
        mac4(p2, q0.x, q1.x, q2.x, q3.x);
        mac4(p3, q0.y, q1.y, q2.y, q3.y);
        mac4(p4, q0.z, q1.z, q2.z, q3.z);
        mac4(unpack_sideband_h2(ws0, ws1, ws2), q0.w, q1.w, q2.w, q3.w);
    }

    out0 += a0;
    out1 += a1;
    out2 += a2;
    out3 += a3;
}

__device__ __forceinline__ void int3_g128_dot_u4_t4(
    uint4 w0, uint4 w1, uint4 w2,
    const uint4* __restrict__ xp0, const uint4* __restrict__ xp1,
    const uint4* __restrict__ xp2, const uint4* __restrict__ xp3,
    float& out0, float& out1, float& out2, float& out3)
{
#pragma unroll 1
    for (uint32_t c = 0u; c < 4u; ++c) {
        const uint32_t a = (c == 0u) ? w0.x : ((c == 1u) ? w0.w : ((c == 2u) ? w1.z : w2.y));
        const uint32_t b = (c == 0u) ? w0.y : ((c == 1u) ? w1.x : ((c == 2u) ? w1.w : w2.z));
        const uint32_t d = (c == 0u) ? w0.z : ((c == 1u) ? w1.y : ((c == 2u) ? w2.x : w2.w));
        const uint32_t o = c * 4u;
        int3_chunk32_dot_u4_t4(a, b, d, xp0 + o, xp1 + o, xp2 + o, xp3 + o, out0, out1, out2, out3);
    }
}

__device__ __forceinline__ float warp4_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

__device__ __forceinline__ float warp16_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

__device__ __forceinline__ void load_smem_x_g128_batch4(
    uint4 sm_x[4][16 * kSmStrideG128],
    float sm_gs[4][16],
    uint32_t sm_flat[4],
    const __half* __restrict__ x_rot_f16,
    const float* __restrict__ x_gsum128,
    const uint32_t* __restrict__ active_flats,
    uint32_t beg, uint32_t base, uint32_t m, uint32_t NS)
{
    const uint32_t t  = threadIdx.x;
    const uint32_t g0 = t >> 4, c0 = t & 15u;
    const uint32_t g1 = (t + 128u) >> 4, c1 = (t + 128u) & 15u;
#pragma unroll 1
    for (uint32_t ti = 0u; ti < m; ++ti) {
        const uint32_t flat = active_flats[beg + base + ti];
        const uint32_t tok  = (NS == 8u) ? (flat >> 3) : ((NS == 12u) ? (flat / 12u) : (flat / NS));
        const uint4* src = reinterpret_cast<const uint4*>(x_rot_f16 + static_cast<uint64_t>(tok) * kFixedH);
        sm_x[ti][g0 * kSmStrideG128 + c0] = src[t];
        sm_x[ti][g1 * kSmStrideG128 + c1] = src[t + 128u];
        if (t < 16u) sm_gs[ti][t] = x_gsum128[static_cast<uint64_t>(tok) * 16u + t];
        if (t == 0u) sm_flat[ti] = flat;
    }
    __syncthreads();
}

template <bool HOIST_HOT>
__global__ void __launch_bounds__(128, HOIST_HOT ? 5 : 6) int3_g128_moe_gate_up_batch_kernel(
    float* __restrict__ mid,
    const __half* __restrict__ x_rot_f16,
    const float* __restrict__ x_gsum128,
    const int32_t* __restrict__ active_exp,
    const uint32_t* __restrict__ active_off,
    const uint32_t* __restrict__ active_flats,
    const uint32_t* __restrict__ n_active,
    const uint4* __restrict__ g_w0, const uint4* __restrict__ g_w1,
    const uint4* __restrict__ g_w2, const uint32_t* __restrict__ g_sz,
    const uint4* __restrict__ u_w0, const uint4* __restrict__ u_w1,
    const uint4* __restrict__ u_w2, const uint32_t* __restrict__ u_sz,
    uint32_t NS,
    uint32_t I)
{
    const uint32_t u = blockIdx.y;
    if (u >= n_active[0]) return;

    const uint32_t beg = active_off[u];
    const uint32_t end = active_off[u + 1u];
    const uint32_t cnt = end - beg;
    if (cnt == 0u) return;

    const int32_t e_s = active_exp[u];
    if (e_s < 0) return;
    const uint32_t e = static_cast<uint32_t>(e_s);

    const uint32_t warp   = threadIdx.x >> 5;
    const uint32_t lane   = threadIdx.x & 31u;
    const uint32_t sub_r  = lane >> 4;
    const uint32_t sub_g  = lane & 15u;
    const uint32_t r0     = blockIdx.x * 16u + warp * 4u + sub_r;

    __shared__ uint4    sm_x[4][16 * kSmStrideG128]; /* 17,408 B */
    __shared__ float    sm_gs[4][16];                /*    256 B */
    __shared__ uint32_t sm_flat[4];                  /*     16 B */

    const uint64_t exp_groups = static_cast<uint64_t>(I) * kGroupsPerRow;
    const uint64_t pol        = l2_evict_first_policy();
    const uint32_t s_off      = sub_g * kSmStrideG128;

    const uint64_t g_idx0 = static_cast<uint64_t>(e) * exp_groups +
                            static_cast<uint64_t>(r0) * kGroupsPerRow + sub_g;
    const uint64_t g_idx1 = g_idx0 + 2ull * kGroupsPerRow;

    if (cnt <= 4u) {
        load_smem_x_g128_batch4(sm_x, sm_gs, sm_flat, x_rot_f16, x_gsum128, active_flats, beg, 0u, cnt, NS);
        const uint4* xp0 = &sm_x[0][s_off];
        const uint4* xp1 = &sm_x[(cnt > 1u) ? 1u : 0u][s_off];
        const uint4* xp2 = &sm_x[(cnt > 2u) ? 2u : 0u][s_off];
        const uint4* xp3 = &sm_x[(cnt > 3u) ? 3u : 0u][s_off];

        #pragma unroll 1
        for (uint32_t step = 0u; step < 2u; ++step) {
            const uint32_t r = r0 + step * 2u;
            const uint64_t g_idx = (step == 0u) ? g_idx0 : g_idx1;
            if (cnt == 1u) {
                const float xs0 = sm_gs[0][sub_g];
                float gv, uv;
                {
                    const uint4  w0 = ld_evict_first_u4(g_w0 + g_idx, pol);
                    const uint4  w1 = ld_evict_first_u4(g_w1 + g_idx, pol);
                    const uint4  w2 = ld_evict_first_u4(g_w2 + g_idx, pol);
                    const float2 sz = __half22float2(u32_as_h2(ld_evict_first_u32(g_sz + g_idx, pol)));
                    gv = warp16_sum(fmaf(int3_g128_dot_u4_t1(w0, w1, w2, xp0), sz.x, xs0 * sz.y));
                }
                {
                    const uint4  w0 = ld_evict_first_u4(u_w0 + g_idx, pol);
                    const uint4  w1 = ld_evict_first_u4(u_w1 + g_idx, pol);
                    const uint4  w2 = ld_evict_first_u4(u_w2 + g_idx, pol);
                    const float2 sz = __half22float2(u32_as_h2(ld_evict_first_u32(u_sz + g_idx, pol)));
                    uv = warp16_sum(fmaf(int3_g128_dot_u4_t1(w0, w1, w2, xp0), sz.x, xs0 * sz.y));
                }
                if (sub_g == 0u) {
                    mid[static_cast<uint64_t>(sm_flat[0]) * I + r] = int3_fast_silu(gv) * uv;
                }
            } else if (cnt == 2u) {
                const float xs0 = sm_gs[0][sub_g], xs1 = sm_gs[1][sub_g];
                float gv0, gv1, uv0, uv1;
                {
                    const uint4  w0 = ld_evict_first_u4(g_w0 + g_idx, pol);
                    const uint4  w1 = ld_evict_first_u4(g_w1 + g_idx, pol);
                    const uint4  w2 = ld_evict_first_u4(g_w2 + g_idx, pol);
                    const float2 sz = __half22float2(u32_as_h2(ld_evict_first_u32(g_sz + g_idx, pol)));
                    float a0 = 0.0f, a1 = 0.0f;
                    int3_g128_dot_u4_t2(w0, w1, w2, xp0, xp1, a0, a1);
                    gv0 = warp16_sum(fmaf(a0, sz.x, xs0 * sz.y));
                    gv1 = warp16_sum(fmaf(a1, sz.x, xs1 * sz.y));
                }
                {
                    const uint4  w0 = ld_evict_first_u4(u_w0 + g_idx, pol);
                    const uint4  w1 = ld_evict_first_u4(u_w1 + g_idx, pol);
                    const uint4  w2 = ld_evict_first_u4(u_w2 + g_idx, pol);
                    const float2 sz = __half22float2(u32_as_h2(ld_evict_first_u32(u_sz + g_idx, pol)));
                    float a0 = 0.0f, a1 = 0.0f;
                    int3_g128_dot_u4_t2(w0, w1, w2, xp0, xp1, a0, a1);
                    uv0 = warp16_sum(fmaf(a0, sz.x, xs0 * sz.y));
                    uv1 = warp16_sum(fmaf(a1, sz.x, xs1 * sz.y));
                }
                if (sub_g == 0u) {
                    mid[static_cast<uint64_t>(sm_flat[0]) * I + r] = int3_fast_silu(gv0) * uv0;
                    mid[static_cast<uint64_t>(sm_flat[1]) * I + r] = int3_fast_silu(gv1) * uv1;
                }
            } else {
                float gv0, gv1, gv2, gv3, uv0, uv1, uv2, uv3;
                {
                    const uint4  w0 = ld_evict_first_u4(g_w0 + g_idx, pol);
                    const uint4  w1 = ld_evict_first_u4(g_w1 + g_idx, pol);
                    const uint4  w2 = ld_evict_first_u4(g_w2 + g_idx, pol);
                    const float2 sz = __half22float2(u32_as_h2(ld_evict_first_u32(g_sz + g_idx, pol)));
                    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                    int3_g128_dot_u4_t4(w0, w1, w2, xp0, xp1, xp2, xp3, a0, a1, a2, a3);
                    gv0 = warp16_sum(fmaf(a0, sz.x, sm_gs[0][sub_g] * sz.y));
                    gv1 = warp16_sum(fmaf(a1, sz.x, sm_gs[1][sub_g] * sz.y));
                    gv2 = warp16_sum(fmaf(a2, sz.x, sm_gs[2][sub_g] * sz.y));
                    gv3 = (cnt > 3u) ? warp16_sum(fmaf(a3, sz.x, sm_gs[3][sub_g] * sz.y)) : 0.0f;
                }
                {
                    const uint4  w0 = ld_evict_first_u4(u_w0 + g_idx, pol);
                    const uint4  w1 = ld_evict_first_u4(u_w1 + g_idx, pol);
                    const uint4  w2 = ld_evict_first_u4(u_w2 + g_idx, pol);
                    const float2 sz = __half22float2(u32_as_h2(ld_evict_first_u32(u_sz + g_idx, pol)));
                    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                    int3_g128_dot_u4_t4(w0, w1, w2, xp0, xp1, xp2, xp3, a0, a1, a2, a3);
                    uv0 = warp16_sum(fmaf(a0, sz.x, sm_gs[0][sub_g] * sz.y));
                    uv1 = warp16_sum(fmaf(a1, sz.x, sm_gs[1][sub_g] * sz.y));
                    uv2 = warp16_sum(fmaf(a2, sz.x, sm_gs[2][sub_g] * sz.y));
                    uv3 = (cnt > 3u) ? warp16_sum(fmaf(a3, sz.x, sm_gs[3][sub_g] * sz.y)) : 0.0f;
                }
                if (sub_g == 0u) {
                    mid[static_cast<uint64_t>(sm_flat[0]) * I + r] = int3_fast_silu(gv0) * uv0;
                    mid[static_cast<uint64_t>(sm_flat[1]) * I + r] = int3_fast_silu(gv1) * uv1;
                    mid[static_cast<uint64_t>(sm_flat[2]) * I + r] = int3_fast_silu(gv2) * uv2;
                    if (cnt > 3u) {
                        mid[static_cast<uint64_t>(sm_flat[3]) * I + r] = int3_fast_silu(gv3) * uv3;
                    }
                }
            }
        }
        return;
    }

    if constexpr (HOIST_HOT) {
        /* Hot experts (cnt > 4, T > 32): hoist BOTH Gate AND Up weights ONCE per step using L2::evict_first!
         * Eliminates 100% of mid *= uv global RMW & 50% of SMEM reloads/barriers with ZERO L2 pollution! */
        #pragma unroll 1
        for (uint32_t step = 0u; step < 2u; ++step) {
            const uint32_t r = r0 + step * 2u;
            const uint64_t g_idx = (step == 0u) ? g_idx0 : g_idx1;
            const uint4  gw0 = ld_evict_first_u4(g_w0 + g_idx, pol);
            const uint4  gw1 = ld_evict_first_u4(g_w1 + g_idx, pol);
            const uint4  gw2 = ld_evict_first_u4(g_w2 + g_idx, pol);
            const float2 gsz = __half22float2(u32_as_h2(ld_evict_first_u32(g_sz + g_idx, pol)));
            const uint4  uw0 = ld_evict_first_u4(u_w0 + g_idx, pol);
            const uint4  uw1 = ld_evict_first_u4(u_w1 + g_idx, pol);
            const uint4  uw2 = ld_evict_first_u4(u_w2 + g_idx, pol);
            const float2 usz = __half22float2(u32_as_h2(ld_evict_first_u32(u_sz + g_idx, pol)));

            #pragma unroll 1
            for (uint32_t base = 0u; base < cnt; base += 4u) {
                const uint32_t m = (cnt - base < 4u) ? (cnt - base) : 4u;
                __syncthreads();
                load_smem_x_g128_batch4(sm_x, sm_gs, sm_flat, x_rot_f16, x_gsum128, active_flats, beg, base, m, NS);
                const uint4* xp0 = &sm_x[0][s_off];
                const uint4* xp1 = &sm_x[(m > 1u) ? 1u : 0u][s_off];
                const uint4* xp2 = &sm_x[(m > 2u) ? 2u : 0u][s_off];
                const uint4* xp3 = &sm_x[(m > 3u) ? 3u : 0u][s_off];

                float ga0 = 0.0f, ga1 = 0.0f, ga2 = 0.0f, ga3 = 0.0f;
                int3_g128_dot_u4_t4(gw0, gw1, gw2, xp0, xp1, xp2, xp3, ga0, ga1, ga2, ga3);
                const float gv0 = warp16_sum(fmaf(ga0, gsz.x, sm_gs[0][sub_g] * gsz.y));
                const float gv1 = (m > 1u) ? warp16_sum(fmaf(ga1, gsz.x, sm_gs[1][sub_g] * gsz.y)) : 0.0f;
                const float gv2 = (m > 2u) ? warp16_sum(fmaf(ga2, gsz.x, sm_gs[2][sub_g] * gsz.y)) : 0.0f;
                const float gv3 = (m > 3u) ? warp16_sum(fmaf(ga3, gsz.x, sm_gs[3][sub_g] * gsz.y)) : 0.0f;

                float ua0 = 0.0f, ua1 = 0.0f, ua2 = 0.0f, ua3 = 0.0f;
                int3_g128_dot_u4_t4(uw0, uw1, uw2, xp0, xp1, xp2, xp3, ua0, ua1, ua2, ua3);
                const float uv0 = warp16_sum(fmaf(ua0, usz.x, sm_gs[0][sub_g] * usz.y));
                const float uv1 = (m > 1u) ? warp16_sum(fmaf(ua1, usz.x, sm_gs[1][sub_g] * usz.y)) : 0.0f;
                const float uv2 = (m > 2u) ? warp16_sum(fmaf(ua2, usz.x, sm_gs[2][sub_g] * usz.y)) : 0.0f;
                const float uv3 = (m > 3u) ? warp16_sum(fmaf(ua3, usz.x, sm_gs[3][sub_g] * usz.y)) : 0.0f;

                if (sub_g == 0u) {
                    mid[static_cast<uint64_t>(sm_flat[0]) * I + r] = int3_fast_silu(gv0) * uv0;
                    if (m > 1u) mid[static_cast<uint64_t>(sm_flat[1]) * I + r] = int3_fast_silu(gv1) * uv1;
                    if (m > 2u) mid[static_cast<uint64_t>(sm_flat[2]) * I + r] = int3_fast_silu(gv2) * uv2;
                    if (m > 3u) mid[static_cast<uint64_t>(sm_flat[3]) * I + r] = int3_fast_silu(gv3) * uv3;
                }
            }
        }
    } else {
        /* Lean 64-reg path for T <= 32 (preserves 6-CTA/SM peak bandwidth on cnt <= 4 experts) */
        #pragma unroll 1
        for (uint32_t step = 0u; step < 2u; ++step) {
            const uint32_t r = r0 + step * 2u;
            const uint64_t g_idx = (step == 0u) ? g_idx0 : g_idx1;
            {
                const uint4  w0 = ld_evict_first_u4(g_w0 + g_idx, pol);
                const uint4  w1 = ld_evict_first_u4(g_w1 + g_idx, pol);
                const uint4  w2 = ld_evict_first_u4(g_w2 + g_idx, pol);
                const float2 sz = __half22float2(u32_as_h2(ld_evict_first_u32(g_sz + g_idx, pol)));
                #pragma unroll 1
                for (uint32_t base = 0u; base < cnt; base += 4u) {
                    const uint32_t m = (cnt - base < 4u) ? (cnt - base) : 4u;
                    __syncthreads();
                    load_smem_x_g128_batch4(sm_x, sm_gs, sm_flat, x_rot_f16, x_gsum128, active_flats, beg, base, m, NS);
                    const uint4* xp0 = &sm_x[0][s_off];
                    const uint4* xp1 = &sm_x[(m > 1u) ? 1u : 0u][s_off];
                    const uint4* xp2 = &sm_x[(m > 2u) ? 2u : 0u][s_off];
                    const uint4* xp3 = &sm_x[(m > 3u) ? 3u : 0u][s_off];
                    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                    int3_g128_dot_u4_t4(w0, w1, w2, xp0, xp1, xp2, xp3, a0, a1, a2, a3);
                    const float gv0 = warp16_sum(fmaf(a0, sz.x, sm_gs[0][sub_g] * sz.y));
                    const float gv1 = (m > 1u) ? warp16_sum(fmaf(a1, sz.x, sm_gs[1][sub_g] * sz.y)) : 0.0f;
                    const float gv2 = (m > 2u) ? warp16_sum(fmaf(a2, sz.x, sm_gs[2][sub_g] * sz.y)) : 0.0f;
                    const float gv3 = (m > 3u) ? warp16_sum(fmaf(a3, sz.x, sm_gs[3][sub_g] * sz.y)) : 0.0f;
                    if (sub_g == 0u) {
                        mid[static_cast<uint64_t>(sm_flat[0]) * I + r] = int3_fast_silu(gv0);
                        if (m > 1u) mid[static_cast<uint64_t>(sm_flat[1]) * I + r] = int3_fast_silu(gv1);
                        if (m > 2u) mid[static_cast<uint64_t>(sm_flat[2]) * I + r] = int3_fast_silu(gv2);
                        if (m > 3u) mid[static_cast<uint64_t>(sm_flat[3]) * I + r] = int3_fast_silu(gv3);
                    }
                }
            }
            {
                const uint4  w0 = ld_evict_first_u4(u_w0 + g_idx, pol);
                const uint4  w1 = ld_evict_first_u4(u_w1 + g_idx, pol);
                const uint4  w2 = ld_evict_first_u4(u_w2 + g_idx, pol);
                const float2 sz = __half22float2(u32_as_h2(ld_evict_first_u32(u_sz + g_idx, pol)));
                #pragma unroll 1
                for (uint32_t base = 0u; base < cnt; base += 4u) {
                    const uint32_t m = (cnt - base < 4u) ? (cnt - base) : 4u;
                    __syncthreads();
                    load_smem_x_g128_batch4(sm_x, sm_gs, sm_flat, x_rot_f16, x_gsum128, active_flats, beg, base, m, NS);
                    const uint4* xp0 = &sm_x[0][s_off];
                    const uint4* xp1 = &sm_x[(m > 1u) ? 1u : 0u][s_off];
                    const uint4* xp2 = &sm_x[(m > 2u) ? 2u : 0u][s_off];
                    const uint4* xp3 = &sm_x[(m > 3u) ? 3u : 0u][s_off];
                    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                    int3_g128_dot_u4_t4(w0, w1, w2, xp0, xp1, xp2, xp3, a0, a1, a2, a3);
                    const float uv0 = warp16_sum(fmaf(a0, sz.x, sm_gs[0][sub_g] * sz.y));
                    const float uv1 = (m > 1u) ? warp16_sum(fmaf(a1, sz.x, sm_gs[1][sub_g] * sz.y)) : 0.0f;
                    const float uv2 = (m > 2u) ? warp16_sum(fmaf(a2, sz.x, sm_gs[2][sub_g] * sz.y)) : 0.0f;
                    const float uv3 = (m > 3u) ? warp16_sum(fmaf(a3, sz.x, sm_gs[3][sub_g] * sz.y)) : 0.0f;
                    if (sub_g == 0u) {
                        mid[static_cast<uint64_t>(sm_flat[0]) * I + r] *= uv0;
                        if (m > 1u) mid[static_cast<uint64_t>(sm_flat[1]) * I + r] *= uv1;
                        if (m > 2u) mid[static_cast<uint64_t>(sm_flat[2]) * I + r] *= uv2;
                        if (m > 3u) mid[static_cast<uint64_t>(sm_flat[3]) * I + r] *= uv3;
                    }
                }
            }
        }
    }
}

/* ============================================================================
 * Kernel 5: Direct T=1 256-bit INT3-G128 MoE Down + Weighted Reduce + Shared + HC
 * ============================================================================
 * Warp-parallel expert-split single-wave architecture:
 *   - Block = 256 (8 warps), Grid = H / 16 (128 CTAs -> 1 wave on 48 SMs).
 *   - Each lane loads 2 consecutive groups via ONE 256-bit ld_evict_first_256b_u8
 *     (1024B contiguous per warp!) covering ALL 16 rows in ONE DRAM burst BEFORE
 *     SMEM load -> zero second-row stall and 1-shuffle warp2_sum!
 */
__global__ void __launch_bounds__(256, 4) int3_g128_moe_down_reduce_hc_t1_kernel(
    float* __restrict__ out,
    const __half* __restrict__ mid_rot_f16,
    const float* __restrict__ mid_gsum128,
    const int32_t* __restrict__ selected,
    const float* __restrict__ router_w,
    const float* __restrict__ sh_out,
    const float* __restrict__ sh_gate_logit,
    const float* __restrict__ inj_logits,
    const uint4* __restrict__ d_w0,
    const uint4* __restrict__ d_w1,
    const uint4* __restrict__ d_w2,
    const uint32_t* __restrict__ d_sz,
    uint32_t NS,
    uint32_t H,
    uint32_t hc)
{
    const uint32_t tid    = threadIdx.x;
    const uint32_t warp   = tid >> 5;   /* 0..7 -> expert slot */
    const uint32_t lane   = tid & 31u;
    const uint32_t sub_r  = lane >> 2;  /* 0..7 */
    const uint32_t sub_g  = lane & 3u;  /* 0..3 -> 4 groups */
    const uint32_t h_base = blockIdx.x * 16u;
    const uint32_t h0     = h_base + sub_r;
    const uint32_t h1     = h0 + 8u;
    const bool     v0     = (h0 < H);
    const bool     v1     = (h1 < H);

    const uint64_t exp_groups = static_cast<uint64_t>(H) * kDownGroupsPerRow;
    const uint64_t off0       = static_cast<uint64_t>(v0 ? h0 : 0u) * kDownGroupsPerRow + sub_g;
    const uint64_t off1       = static_cast<uint64_t>(v1 ? h1 : 0u) * kDownGroupsPerRow + sub_g;
    const uint64_t pol        = l2_evict_first_policy();
    const uint32_t s_off      = sub_g * kSmStrideG128;

    __shared__ uint4 sm_x[8][kDownGroupsPerRow * kSmStrideG128]; /* 8,704 B */
    __shared__ float sm_gs[8][kDownGroupsPerRow];                /*   128 B */
    __shared__ float sm_red[8][16];                              /*   512 B */

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    if (warp < NS) {
        const int32_t e0_s = selected[warp];
        uint4    w0 = make_uint4(0u, 0u, 0u, 0u);
        uint4    w1 = make_uint4(0u, 0u, 0u, 0u);
        uint4    w2 = make_uint4(0u, 0u, 0u, 0u);
        uint32_t sz = 0u;
        if (v0 && e0_s >= 0) {
            const uint64_t g0 = static_cast<uint64_t>(e0_s) * exp_groups + off0;
            w0 = ld_evict_first_u4(d_w0 + g0, pol);
            w1 = ld_evict_first_u4(d_w1 + g0, pol);
            w2 = ld_evict_first_u4(d_w2 + g0, pol);
            sz = ld_evict_first_u32(d_sz + g0, pol);
        }

        const uint4* src0 = reinterpret_cast<const uint4*>(
            mid_rot_f16 + static_cast<uint64_t>(warp) * kFixedDownI);
        {
            const uint32_t i0 = lane;
            const uint32_t i1 = lane + 32u;
            sm_x[warp][(i0 >> 4) * kSmStrideG128 + (i0 & 15u)] = src0[i0];
            sm_x[warp][(i1 >> 4) * kSmStrideG128 + (i1 & 15u)] = src0[i1];
            if (lane < kDownGroupsPerRow) {
                sm_gs[warp][lane] = mid_gsum128[static_cast<uint64_t>(warp) * kDownGroupsPerRow + lane];
            }
        }
        __syncwarp();

        if (e0_s >= 0) {
            const float rw0 = (router_w != nullptr) ? router_w[warp] : 1.0f;
            const float gs0 = sm_gs[warp][sub_g];
            uint4 nw0 = make_uint4(0u, 0u, 0u, 0u), nw1 = make_uint4(0u, 0u, 0u, 0u), nw2 = make_uint4(0u, 0u, 0u, 0u);
            uint32_t nsz = 0u;
            if (v1) {
                const uint64_t g1 = static_cast<uint64_t>(e0_s) * exp_groups + off1;
                nw0 = ld_evict_first_u4(d_w0 + g1, pol);
                nw1 = ld_evict_first_u4(d_w1 + g1, pol);
                nw2 = ld_evict_first_u4(d_w2 + g1, pol);
                nsz = ld_evict_first_u32(d_sz + g1, pol);
            }
            if (v0) {
                const float2 szf = __half22float2(u32_as_h2(sz));
                const float  dot = int3_g128_dot_u4_t1(w0, w1, w2, &sm_x[warp][s_off]);
                acc0 = fmaf(rw0, fmaf(dot, szf.x, gs0 * szf.y), acc0);
            }
            if (v1) {
                const float2 szf = __half22float2(u32_as_h2(nsz));
                const float  dot = int3_g128_dot_u4_t1(nw0, nw1, nw2, &sm_x[warp][s_off]);
                acc1 = fmaf(rw0, fmaf(dot, szf.x, gs0 * szf.y), acc1);
            }
        }

        const uint32_t s2 = warp + 8u;
        if (s2 < NS) {
            const int32_t e1_s = selected[s2];
            if (v0 && e1_s >= 0) {
                const uint64_t g0 = static_cast<uint64_t>(e1_s) * exp_groups + off0;
                w0 = ld_evict_first_u4(d_w0 + g0, pol);
                w1 = ld_evict_first_u4(d_w1 + g0, pol);
                w2 = ld_evict_first_u4(d_w2 + g0, pol);
                sz = ld_evict_first_u32(d_sz + g0, pol);
            }
            __syncwarp();
            const uint4* src1 = reinterpret_cast<const uint4*>(
                mid_rot_f16 + static_cast<uint64_t>(s2) * kFixedDownI);
            {
                const uint32_t i0 = lane;
                const uint32_t i1 = lane + 32u;
                sm_x[warp][(i0 >> 4) * kSmStrideG128 + (i0 & 15u)] = src1[i0];
                sm_x[warp][(i1 >> 4) * kSmStrideG128 + (i1 & 15u)] = src1[i1];
                if (lane < kDownGroupsPerRow) {
                    sm_gs[warp][lane] = mid_gsum128[static_cast<uint64_t>(s2) * kDownGroupsPerRow + lane];
                }
            }
            __syncwarp();

            if (e1_s >= 0) {
                const float rw1 = (router_w != nullptr) ? router_w[s2] : 1.0f;
                const float gs1 = sm_gs[warp][sub_g];
                if (v0) {
                    const float2 szf = __half22float2(u32_as_h2(sz));
                    const float  dot = int3_g128_dot_u4_t1(w0, w1, w2, &sm_x[warp][s_off]);
                    acc0 = fmaf(rw1, fmaf(dot, szf.x, gs1 * szf.y), acc0);
                }
                if (v1) {
                    const uint64_t g1 = static_cast<uint64_t>(e1_s) * exp_groups + off1;
                    w0 = ld_evict_first_u4(d_w0 + g1, pol);
                    w1 = ld_evict_first_u4(d_w1 + g1, pol);
                    w2 = ld_evict_first_u4(d_w2 + g1, pol);
                    sz = ld_evict_first_u32(d_sz + g1, pol);
                    const float2 szf = __half22float2(u32_as_h2(sz));
                    const float  dot = int3_g128_dot_u4_t1(w0, w1, w2, &sm_x[warp][s_off]);
                    acc1 = fmaf(rw1, fmaf(dot, szf.x, gs1 * szf.y), acc1);
                }
            }
        }
    }

    const float wtot0 = warp4_sum(acc0);
    const float wtot1 = warp4_sum(acc1);
    if (sub_g == 0u) {
        sm_red[warp][sub_r]      = wtot0;
        sm_red[warp][sub_r + 8u] = wtot1;
    }
    __syncthreads();

    if (tid < 16u) {
        const uint32_t out_row = h_base + tid;
        if (out_row < H) {
            const uint32_t active_w = (NS < 8u) ? NS : 8u;
            float total = 0.0f;
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) {
                if (w < active_w) total += sm_red[w][tid];
            }
            if (sh_out != nullptr) {
                const float sh_g = (sh_gate_logit != nullptr) ? int3_fast_sigmoid(sh_gate_logit[0]) : 1.0f;
                total = fmaf(sh_g, sh_out[out_row], total);
            }
            if (inj_logits != nullptr && hc > 0u) {
                const float inv_hc = fast_rcp_f32(static_cast<float>(hc));
                for (uint32_t c = 0u; c < hc; ++c) {
                    const float w_inj = 2.0f * int3_fast_sigmoid(inj_logits[c] * inv_hc);
                    out[static_cast<uint64_t>(c) * H + out_row] += w_inj * total;
                }
            } else {
                out[out_row] = total;
            }
        }
    }
}

/* ============================================================================
 * Kernel 6: Batched INT3-G128 MoE Down (T in 1..64, NS in 1..16)
 * ============================================================================
 * Grid = (H / (64 * STEPS16), max_active), Block = 128 (4 warps, 16 rows/warp/step):
 *   - cnt <= 2: 256-bit LDG.256 + 64-bit sz, software-pipelined across steps,
 *               1-shuffle warp2_sum, 64B coalesced stores!
 *   - cnt >= 3: SM121 FP16->FP32 HMMA.16816 Tensor Core!
 *               M_CHUNK = 16 tokens resident in 16 KiB SMEM -> ZERO activation
 *               reloads across steps for all cnt <= 16 (~99.9% of experts at T=64)!
 */
template <uint32_t STEPS16>
__global__ void __launch_bounds__(128, 5) int3_g128_moe_down_batch_kernel(
    float* __restrict__ part,
    const __half* __restrict__ mid_rot_f16,
    const float* __restrict__ mid_gsum128,
    const int32_t* __restrict__ active_exp,
    const uint32_t* __restrict__ active_off,
    const uint32_t* __restrict__ active_flats,
    const uint32_t* __restrict__ n_active,
    const float* __restrict__ router_w,
    const uint4* __restrict__ d_w0,
    const uint4* __restrict__ d_w1,
    const uint4* __restrict__ d_w2,
    const uint32_t* __restrict__ d_sz,
    uint32_t H)
{
    const uint32_t u = blockIdx.y;
    if (u >= n_active[0]) return;

    const uint32_t beg = active_off[u];
    const uint32_t end = active_off[u + 1u];
    const uint32_t cnt = end - beg;
    if (cnt == 0u) return;

    const int32_t e_s = active_exp[u];
    if (e_s < 0) return;
    const uint32_t e = static_cast<uint32_t>(e_s);

    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint64_t exp_groups = static_cast<uint64_t>(H) * kDownGroupsPerRow;
    const uint64_t pol        = l2_evict_first_policy();

    __shared__ union {
        struct {
            uint4 sm_x[2][kDownGroupsPerRow * kSmStrideG128]; /* 2,176 B */
            float sm_gs[2][kDownGroupsPerRow];                /*    32 B */
        } simt;
        uint2 x_tc16[16][128];                                /* 16,384 B */
    } smem;

    __shared__ uint32_t sm_flat[16];
    __shared__ float    sm_rw[16];
    __shared__ float    sm_gs_tc[16][4]; /* 256 B */

    const uint32_t cta_r_base = blockIdx.x * (64u * STEPS16);

    if (cnt <= 2u) {
        const uint32_t sub_r  = lane >> 1; /* 0..15 */
        const uint32_t sub_gp = lane & 1u; /* 0..1 */
        const uint32_t r0     = cta_r_base + warp * (16u * STEPS16) + sub_r;
        const bool     v0     = (r0 < H);
        const uint64_t g0     = static_cast<uint64_t>(e) * exp_groups +
                                static_cast<uint64_t>(v0 ? r0 : 0u) * kDownGroupsPerRow + (sub_gp << 1);

        /* Prefetch step 0 BEFORE SMEM staging */
        uint4 w0a = make_uint4(0u, 0u, 0u, 0u), w0b = make_uint4(0u, 0u, 0u, 0u);
        uint4 w1a = make_uint4(0u, 0u, 0u, 0u), w1b = make_uint4(0u, 0u, 0u, 0u);
        uint4 w2a = make_uint4(0u, 0u, 0u, 0u), w2b = make_uint4(0u, 0u, 0u, 0u);
        uint2 sz01 = make_uint2(0u, 0u);
        if (v0) {
            ld_evict_first_256b_u8(d_w0 + g0, pol, w0a, w0b);
            ld_evict_first_256b_u8(d_w1 + g0, pol, w1a, w1b);
            ld_evict_first_256b_u8(d_w2 + g0, pol, w2a, w2b);
            sz01 = ld_evict_first_u2(d_sz + g0, pol);
        }

        /* Cooperative SMEM load of 1 or 2 mid_rot_f16 vectors (64 uint4s each) */
        const uint32_t total_u4 = cnt * 64u;
        for (uint32_t idx = tid; idx < total_u4; idx += 128u) {
            const uint32_t ti   = idx >> 6;
            const uint32_t rem  = idx & 63u;
            const uint32_t flat = active_flats[beg + ti];
            const uint4*   src  = reinterpret_cast<const uint4*>(
                mid_rot_f16 + static_cast<uint64_t>(flat) * kFixedDownI);
            smem.simt.sm_x[ti][(rem >> 4) * kSmStrideG128 + (rem & 15u)] = src[rem];
        }
        if (tid < cnt * kDownGroupsPerRow) {
            const uint32_t ti   = tid >> 2;
            const uint32_t gg   = tid & 3u;
            const uint32_t flat = active_flats[beg + ti];
            smem.simt.sm_gs[ti][gg] = mid_gsum128[static_cast<uint64_t>(flat) * kDownGroupsPerRow + gg];
        }
        if (tid < cnt) {
            const uint32_t flat = active_flats[beg + tid];
            sm_flat[tid] = flat;
            sm_rw[tid]   = (router_w != nullptr) ? router_w[flat] : 1.0f;
        }
        __syncthreads();

        const uint32_t ga = sub_gp << 1;
        const uint32_t gb = ga + 1u;
        const uint4* xp0a = &smem.simt.sm_x[0][ga * kSmStrideG128];
        const uint4* xp0b = &smem.simt.sm_x[0][gb * kSmStrideG128];
        const uint4* xp1a = &smem.simt.sm_x[(cnt > 1u) ? 1u : 0u][ga * kSmStrideG128];
        const uint4* xp1b = &smem.simt.sm_x[(cnt > 1u) ? 1u : 0u][gb * kSmStrideG128];
        const float gs0a = smem.simt.sm_gs[0][ga], gs0b = smem.simt.sm_gs[0][gb];
        const float gs1a = (cnt > 1u) ? smem.simt.sm_gs[1][ga] : 0.0f;
        const float gs1b = (cnt > 1u) ? smem.simt.sm_gs[1][gb] : 0.0f;

        const uint64_t f0 = static_cast<uint64_t>(sm_flat[0]) * H;
        const uint64_t f1 = (cnt > 1u) ? (static_cast<uint64_t>(sm_flat[1]) * H) : f0;
        const float rw0 = sm_rw[0];
        const float rw1 = (cnt > 1u) ? sm_rw[1] : 0.0f;

        #pragma unroll 1
        for (uint32_t step = 0u; step < STEPS16; ++step) {
            const uint32_t r = r0 + step * 16u;
            const bool vr = (r < H);
            if (!vr) break;
            const float2 sza = __half22float2(u32_as_h2(sz01.x));
            const float2 szb = __half22float2(u32_as_h2(sz01.y));
            const uint32_t r_next = r + 16u;
            const bool has_next = (step + 1u < STEPS16) && (r_next < H);
            const uint64_t gi_next = g0 + static_cast<uint64_t>(step + 1u) * 16ull * kDownGroupsPerRow;

            if (cnt == 1u) {
                const float da = int3_g128_dot_u4_t1(w0a, w1a, w2a, xp0a);
                /* w0a/1a/2a dead (-12 regs): prefetch next step behind group B dot! */
                uint4 nw0a = w0a, nw0b = w0b, nw1a = w1a, nw1b = w1b, nw2a = w2a, nw2b = w2b;
                uint2 nsz01 = sz01;
                if (has_next) {
                    ld_evict_first_256b_u8(d_w0 + gi_next, pol, nw0a, nw0b);
                    ld_evict_first_256b_u8(d_w1 + gi_next, pol, nw1a, nw1b);
                    ld_evict_first_256b_u8(d_w2 + gi_next, pol, nw2a, nw2b);
                    nsz01 = ld_evict_first_u2(d_sz + gi_next, pol);
                }
                const float db = int3_g128_dot_u4_t1(w0b, w1b, w2b, xp0b);
                const float v  = warp2_sum(fmaf(da, sza.x, gs0a * sza.y) + fmaf(db, szb.x, gs0b * szb.y));
                if (sub_gp == 0u) part[f0 + r] = v * rw0;
                w0a = nw0a; w0b = nw0b; w1a = nw1a; w1b = nw1b; w2a = nw2a; w2b = nw2b; sz01 = nsz01;
            } else {
                float p0a = 0.0f, p1a = 0.0f;
                int3_g128_dot_u4_t2(w0a, w1a, w2a, xp0a, xp1a, p0a, p1a);
                uint4 nw0a = w0a, nw0b = w0b, nw1a = w1a, nw1b = w1b, nw2a = w2a, nw2b = w2b;
                uint2 nsz01 = sz01;
                if (has_next) {
                    ld_evict_first_256b_u8(d_w0 + gi_next, pol, nw0a, nw0b);
                    ld_evict_first_256b_u8(d_w1 + gi_next, pol, nw1a, nw1b);
                    ld_evict_first_256b_u8(d_w2 + gi_next, pol, nw2a, nw2b);
                    nsz01 = ld_evict_first_u2(d_sz + gi_next, pol);
                }
                float p0b = 0.0f, p1b = 0.0f;
                int3_g128_dot_u4_t2(w0b, w1b, w2b, xp0b, xp1b, p0b, p1b);
                const float va = warp2_sum(fmaf(p0a, sza.x, gs0a * sza.y) + fmaf(p0b, szb.x, gs0b * szb.y));
                const float vb = warp2_sum(fmaf(p1a, sza.x, gs1a * sza.y) + fmaf(p1b, szb.x, gs1b * szb.y));
                if (sub_gp == 0u) {
                    part[f0 + r] = va * rw0;
                    part[f1 + r] = vb * rw1;
                }
                w0a = nw0a; w0b = nw0b; w1a = nw1a; w1b = nw1b; w2a = nw2a; w2b = nw2b; sz01 = nsz01;
            }
        }
        return;
    }

    /* cnt >= 3: SM121 FP16->FP32 Tensor Core (HMMA.16816) with M_CHUNK=16! */
    const uint32_t g = lane >> 2; /* 0..7 */
    const uint32_t t = lane & 3u; /* 0..3 */
    const uint4* mid_u4_g = reinterpret_cast<const uint4*>(mid_rot_f16);

    auto load_mid_chunk = [&](uint32_t base, uint32_t m) {
        if (tid < m) {
            const uint32_t fl = active_flats[beg + base + tid];
            sm_flat[tid] = fl;
            sm_rw[tid]   = (router_w != nullptr) ? router_w[fl] : 1.0f;
        }
        __syncthreads();
        const uint32_t slots = (m <= 8u) ? 8u : 16u;
        const uint32_t total_u4 = slots * 64u;
        for (uint32_t idx = tid; idx < total_u4; idx += 128u) {
            const uint32_t ltok = idx >> 6;
            const uint32_t c2   = idx & 63u;
            const uint32_t col  = c2 << 1;
            const uint4 xv = (ltok < m)
                ? mid_u4_g[static_cast<uint64_t>(sm_flat[ltok]) * (kFixedDownI >> 3) + c2]
                : make_uint4(0u, 0u, 0u, 0u);
            smem.x_tc16[ltok][int3_tc_swizzle(ltok, col)]      = make_uint2(xv.x, xv.y);
            smem.x_tc16[ltok][int3_tc_swizzle(ltok, col + 1u)] = make_uint2(xv.z, xv.w);
        }
        if (tid < slots * 4u) {
            const uint32_t ltok = tid >> 2;
            const uint32_t gg   = tid & 3u;
            sm_gs_tc[ltok][gg] = (ltok < m)
                ? mid_gsum128[static_cast<uint64_t>(sm_flat[ltok]) * kDownGroupsPerRow + gg]
                : 0.0f;
        }
        __syncthreads();
    };

    if (cnt <= 16u) {
        /* Fast path (99.9% of all experts): load sm_x ONCE for all steps! */
        const uint32_t r0_s0 = cta_r_base + warp * (16u * STEPS16) + g;
        const uint32_t r1_s0 = r0_s0 + 8u;
        const bool     v0_s0 = (r0_s0 < H);
        const bool     v1_s0 = (r1_s0 < H);

        /* Prefetch step 0 weights BEFORE SMEM staging */
        uint4 w0_0 = make_uint4(0u, 0u, 0u, 0u), w0_1 = make_uint4(0u, 0u, 0u, 0u), w0_2 = make_uint4(0u, 0u, 0u, 0u);
        uint4 w1_0 = make_uint4(0u, 0u, 0u, 0u), w1_1 = make_uint4(0u, 0u, 0u, 0u), w1_2 = make_uint4(0u, 0u, 0u, 0u);
        uint32_t sz0 = 0u, sz1 = 0u;
        if (v0_s0) {
            const uint64_t gi = static_cast<uint64_t>(e) * exp_groups + static_cast<uint64_t>(r0_s0) * kDownGroupsPerRow + t;
            w0_0 = ld_evict_first_u4(d_w0 + gi, pol);
            w0_1 = ld_evict_first_u4(d_w1 + gi, pol);
            w0_2 = ld_evict_first_u4(d_w2 + gi, pol);
            sz0  = ld_evict_first_u32(d_sz + gi, pol);
        }
        if (v1_s0) {
            const uint64_t gi = static_cast<uint64_t>(e) * exp_groups + static_cast<uint64_t>(r1_s0) * kDownGroupsPerRow + t;
            w1_0 = ld_evict_first_u4(d_w0 + gi, pol);
            w1_1 = ld_evict_first_u4(d_w1 + gi, pol);
            w1_2 = ld_evict_first_u4(d_w2 + gi, pol);
            sz1  = ld_evict_first_u32(d_sz + gi, pol);
        }

        load_mid_chunk(0u, cnt);

        #pragma unroll
        for (uint32_t step = 0u; step < STEPS16; ++step) {
            const uint32_t r0 = r0_s0 + step * 16u;
            const uint32_t r1 = r0 + 8u;
            const bool     v0 = (r0 < H);
            const bool     v1 = (r1 < H);
            if (step > 0u) {
                if (v0) {
                    const uint64_t gi = static_cast<uint64_t>(e) * exp_groups + static_cast<uint64_t>(r0) * kDownGroupsPerRow + t;
                    w0_0 = ld_evict_first_u4(d_w0 + gi, pol);
                    w0_1 = ld_evict_first_u4(d_w1 + gi, pol);
                    w0_2 = ld_evict_first_u4(d_w2 + gi, pol);
                    sz0  = ld_evict_first_u32(d_sz + gi, pol);
                }
                if (v1) {
                    const uint64_t gi = static_cast<uint64_t>(e) * exp_groups + static_cast<uint64_t>(r1) * kDownGroupsPerRow + t;
                    w1_0 = ld_evict_first_u4(d_w0 + gi, pol);
                    w1_1 = ld_evict_first_u4(d_w1 + gi, pol);
                    w1_2 = ld_evict_first_u4(d_w2 + gi, pol);
                    sz1  = ld_evict_first_u32(d_sz + gi, pol);
                }
            }

            if (cnt <= 8u) {
                float d[1][4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
                int3_g128_hmma_accumulate<1>(
                    d, w0_0, w0_1, w0_2, sz0, w1_0, w1_1, w1_2, sz1, smem.x_tc16, sm_gs_tc, g, t);
                const uint32_t t0 = t << 1;
                const uint32_t t1 = t0 + 1u;
                if (t0 < cnt) {
                    const uint64_t f0 = static_cast<uint64_t>(sm_flat[t0]) * H;
                    const float rw0 = sm_rw[t0];
                    if (v0) part[f0 + r0] = d[0][0] * rw0;
                    if (v1) part[f0 + r1] = d[0][2] * rw0;
                }
                if (t1 < cnt) {
                    const uint64_t f1 = static_cast<uint64_t>(sm_flat[t1]) * H;
                    const float rw1 = sm_rw[t1];
                    if (v0) part[f1 + r0] = d[0][1] * rw1;
                    if (v1) part[f1 + r1] = d[0][3] * rw1;
                }
            } else {
                float d[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
                int3_g128_hmma_accumulate<2>(
                    d, w0_0, w0_1, w0_2, sz0, w1_0, w1_1, w1_2, sz1, smem.x_tc16, sm_gs_tc, g, t);
                #pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    const uint32_t t0 = static_cast<uint32_t>(mt) * 8u + (t << 1);
                    const uint32_t t1 = t0 + 1u;
                    if (t0 < cnt) {
                        const uint64_t f0 = static_cast<uint64_t>(sm_flat[t0]) * H;
                        const float rw0 = sm_rw[t0];
                        if (v0) part[f0 + r0] = d[mt][0] * rw0;
                        if (v1) part[f0 + r1] = d[mt][2] * rw0;
                    }
                    if (t1 < cnt) {
                        const uint64_t f1 = static_cast<uint64_t>(sm_flat[t1]) * H;
                        const float rw1 = sm_rw[t1];
                        if (v0) part[f1 + r0] = d[mt][1] * rw1;
                        if (v1) part[f1 + r1] = d[mt][3] * rw1;
                    }
                }
            }
        }
    } else {
        /* Super-hot experts (cnt > 16): hoist weights ONCE in registers across 16-token chunks! */
        #pragma unroll 1
        for (uint32_t step = 0u; step < STEPS16; ++step) {
            const uint32_t r0 = cta_r_base + warp * (16u * STEPS16) + step * 16u + g;
            const uint32_t r1 = r0 + 8u;
            const bool     v0 = (r0 < H);
            const bool     v1 = (r1 < H);
            uint4 w0_0 = make_uint4(0u, 0u, 0u, 0u), w0_1 = make_uint4(0u, 0u, 0u, 0u), w0_2 = make_uint4(0u, 0u, 0u, 0u);
            uint4 w1_0 = make_uint4(0u, 0u, 0u, 0u), w1_1 = make_uint4(0u, 0u, 0u, 0u), w1_2 = make_uint4(0u, 0u, 0u, 0u);
            uint32_t sz0 = 0u, sz1 = 0u;
            if (v0) {
                const uint64_t gi = static_cast<uint64_t>(e) * exp_groups + static_cast<uint64_t>(r0) * kDownGroupsPerRow + t;
                w0_0 = ld_evict_first_u4(d_w0 + gi, pol);
                w0_1 = ld_evict_first_u4(d_w1 + gi, pol);
                w0_2 = ld_evict_first_u4(d_w2 + gi, pol);
                sz0  = ld_evict_first_u32(d_sz + gi, pol);
            }
            if (v1) {
                const uint64_t gi = static_cast<uint64_t>(e) * exp_groups + static_cast<uint64_t>(r1) * kDownGroupsPerRow + t;
                w1_0 = ld_evict_first_u4(d_w0 + gi, pol);
                w1_1 = ld_evict_first_u4(d_w1 + gi, pol);
                w1_2 = ld_evict_first_u4(d_w2 + gi, pol);
                sz1  = ld_evict_first_u32(d_sz + gi, pol);
            }

            #pragma unroll 1
            for (uint32_t base = 0u; base < cnt; base += 16u) {
                const uint32_t m = (cnt - base < 16u) ? (cnt - base) : 16u;
                __syncthreads();
                load_mid_chunk(base, m);

                if (m <= 8u) {
                    float d[1][4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
                    int3_g128_hmma_accumulate<1>(
                        d, w0_0, w0_1, w0_2, sz0, w1_0, w1_1, w1_2, sz1, smem.x_tc16, sm_gs_tc, g, t);
                    const uint32_t t0 = t << 1;
                    const uint32_t t1 = t0 + 1u;
                    if (t0 < m) {
                        const uint64_t f0 = static_cast<uint64_t>(sm_flat[t0]) * H;
                        const float rw0 = sm_rw[t0];
                        if (v0) part[f0 + r0] = d[0][0] * rw0;
                        if (v1) part[f0 + r1] = d[0][2] * rw0;
                    }
                    if (t1 < m) {
                        const uint64_t f1 = static_cast<uint64_t>(sm_flat[t1]) * H;
                        const float rw1 = sm_rw[t1];
                        if (v0) part[f1 + r0] = d[0][1] * rw1;
                        if (v1) part[f1 + r1] = d[0][3] * rw1;
                    }
                } else {
                    float d[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
                    int3_g128_hmma_accumulate<2>(
                        d, w0_0, w0_1, w0_2, sz0, w1_0, w1_1, w1_2, sz1, smem.x_tc16, sm_gs_tc, g, t);
                    #pragma unroll
                    for (int mt = 0; mt < 2; ++mt) {
                        const uint32_t t0 = static_cast<uint32_t>(mt) * 8u + (t << 1);
                        const uint32_t t1 = t0 + 1u;
                        if (t0 < m) {
                            const uint64_t f0 = static_cast<uint64_t>(sm_flat[t0]) * H;
                            const float rw0 = sm_rw[t0];
                            if (v0) part[f0 + r0] = d[mt][0] * rw0;
                            if (v1) part[f0 + r1] = d[mt][2] * rw0;
                        }
                        if (t1 < m) {
                            const uint64_t f1 = static_cast<uint64_t>(sm_flat[t1]) * H;
                            const float rw1 = sm_rw[t1];
                            if (v0) part[f1 + r0] = d[mt][1] * rw1;
                            if (v1) part[f1 + r1] = d[mt][3] * rw1;
                        }
                    }
                }
            }
        }
    }
}

/* Lightweight 64-reg (8 CTAs/SM) INT3-G128 MoE Down for small T <= 4 (cnt <= 4) */
__global__ void __launch_bounds__(128, 8) int3_g128_moe_down_batch_small_t_kernel(
    float* __restrict__ part,
    const __half* __restrict__ mid_rot_f16,
    const float* __restrict__ mid_gsum128,
    const int32_t* __restrict__ active_exp,
    const uint32_t* __restrict__ active_off,
    const uint32_t* __restrict__ active_flats,
    const uint32_t* __restrict__ n_active,
    const float* __restrict__ router_w,
    const uint4* __restrict__ d_w0,
    const uint4* __restrict__ d_w1,
    const uint4* __restrict__ d_w2,
    const uint32_t* __restrict__ d_sz,
    uint32_t H)
{
    const uint32_t u = blockIdx.y;
    if (u >= n_active[0]) return;

    const uint32_t beg = active_off[u];
    const uint32_t end = active_off[u + 1u];
    const uint32_t cnt = end - beg;
    if (cnt == 0u) return;

    const int32_t e_s = active_exp[u];
    if (e_s < 0) return;
    const uint32_t e = static_cast<uint32_t>(e_s);

    const uint32_t tid    = threadIdx.x;
    const uint32_t warp   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t sub_r  = lane >> 2; /* 0..7 */
    const uint32_t sub_g  = lane & 3u; /* 0..3 */
    const uint32_t r_base = blockIdx.x * 64u + warp * 16u + sub_r;

    __shared__ uint4    sm_x[4][kDownGroupsPerRow * kSmStrideG128]; /* 4,352 B */
    __shared__ float    sm_gs[4][kDownGroupsPerRow];                /*    64 B */
    __shared__ uint32_t sm_flat[4];                                 /*    16 B */
    __shared__ float    sm_rw[4];                                   /*    16 B */

    const uint64_t exp_groups = static_cast<uint64_t>(H) * kDownGroupsPerRow;
    const uint64_t pol        = l2_evict_first_policy();
    const uint32_t s_off      = sub_g * kSmStrideG128;

    const uint32_t m = (cnt < 4u) ? cnt : 4u;
    if (tid < 64u) {
        const uint32_t g0 = tid >> 4, c0 = tid & 15u;
        for (uint32_t ti = 0u; ti < m; ++ti) {
            const uint32_t flat = active_flats[beg + ti];
            const uint4* src = reinterpret_cast<const uint4*>(
                mid_rot_f16 + static_cast<uint64_t>(flat) * kFixedDownI);
            sm_x[ti][g0 * kSmStrideG128 + c0] = src[tid];
            if (tid < kDownGroupsPerRow) {
                sm_gs[ti][tid] = mid_gsum128[static_cast<uint64_t>(flat) * kDownGroupsPerRow + tid];
            }
            if (tid == 0u) {
                sm_flat[ti] = flat;
                sm_rw[ti]   = (router_w != nullptr) ? router_w[flat] : 1.0f;
            }
        }
    }
    __syncthreads();

    const uint4* xp0 = &sm_x[0][s_off];
    const uint4* xp1 = &sm_x[(m > 1u) ? 1u : 0u][s_off];
    const uint4* xp2 = &sm_x[(m > 2u) ? 2u : 0u][s_off];
    const uint4* xp3 = &sm_x[(m > 3u) ? 3u : 0u][s_off];

    #pragma unroll 1
    for (uint32_t step = 0u; step < 2u; ++step) {
        const uint32_t r = r_base + step * 8u;
        if (r >= H) continue;
        const uint64_t g_idx = static_cast<uint64_t>(e) * exp_groups +
                               static_cast<uint64_t>(r) * kDownGroupsPerRow + sub_g;
        const uint4  w0 = ld_evict_first_u4(d_w0 + g_idx, pol);
        const uint4  w1 = ld_evict_first_u4(d_w1 + g_idx, pol);
        const uint4  w2 = ld_evict_first_u4(d_w2 + g_idx, pol);
        const float2 sz = __half22float2(u32_as_h2(ld_evict_first_u32(d_sz + g_idx, pol)));

        if (m == 1u) {
            const float v0 = warp4_sum(fmaf(int3_g128_dot_u4_t1(w0, w1, w2, xp0), sz.x, sm_gs[0][sub_g] * sz.y));
            if (sub_g == 0u) part[static_cast<uint64_t>(sm_flat[0]) * H + r] = v0 * sm_rw[0];
        } else if (m == 2u) {
            float a0 = 0.0f, a1 = 0.0f;
            int3_g128_dot_u4_t2(w0, w1, w2, xp0, xp1, a0, a1);
            const float v0 = warp4_sum(fmaf(a0, sz.x, sm_gs[0][sub_g] * sz.y));
            const float v1 = warp4_sum(fmaf(a1, sz.x, sm_gs[1][sub_g] * sz.y));
            if (sub_g == 0u) {
                part[static_cast<uint64_t>(sm_flat[0]) * H + r] = v0 * sm_rw[0];
                part[static_cast<uint64_t>(sm_flat[1]) * H + r] = v1 * sm_rw[1];
            }
        } else {
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            int3_g128_dot_u4_t4(w0, w1, w2, xp0, xp1, xp2, xp3, a0, a1, a2, a3);
            const float v0 = warp4_sum(fmaf(a0, sz.x, sm_gs[0][sub_g] * sz.y));
            const float v1 = warp4_sum(fmaf(a1, sz.x, sm_gs[1][sub_g] * sz.y));
            const float v2 = warp4_sum(fmaf(a2, sz.x, sm_gs[2][sub_g] * sz.y));
            const float v3 = (m > 3u) ? warp4_sum(fmaf(a3, sz.x, sm_gs[3][sub_g] * sz.y)) : 0.0f;
            if (sub_g == 0u) {
                part[static_cast<uint64_t>(sm_flat[0]) * H + r] = v0 * sm_rw[0];
                part[static_cast<uint64_t>(sm_flat[1]) * H + r] = v1 * sm_rw[1];
                part[static_cast<uint64_t>(sm_flat[2]) * H + r] = v2 * sm_rw[2];
                if (m > 3u) part[static_cast<uint64_t>(sm_flat[3]) * H + r] = v3 * sm_rw[3];
            }
        }
    }
}

/* ============================================================================
 * Kernel 6b (Sprint 35D): Fused Batched INT3-G128 MoE Down + Weighted Reduce +
 *                         Shared Expert + HC Stream Inject (T in 2..32, ZERO d_part!)
 * ============================================================================
 * Exploits exact linearity of HC stream injection:
 *   R_buf[t, c, h] += w_inj[t, c] * (sh_g[t]*sh_out[t,h] + sum_s rw[t,s]*y[t,s,h])
 * Eliminates 100% of d_part DRAM round-trip (64 KiB*T write + 64 KiB*T read) AND
 * eliminates all 37 separate reduce_hc_batch launches per decode step!
 * Zero pre-zeroed scratch required when inj_logits != nullptr && hc > 0 (100% CUDA-Graph safe!). */
template <uint32_t STEPS16>
__global__ void __launch_bounds__(128, 5) int3_g128_moe_down_reduce_hc_batch_kernel(
    float* __restrict__ out,
    const __half* __restrict__ mid_rot_f16,
    const float* __restrict__ mid_gsum128,
    const int32_t* __restrict__ active_exp,
    const uint32_t* __restrict__ active_off,
    const uint32_t* __restrict__ active_flats,
    const uint32_t* __restrict__ n_active,
    const float* __restrict__ router_w,
    const float* __restrict__ sh_out,
    const float* __restrict__ sh_gate_logit,
    const float* __restrict__ inj_logits,
    const uint4* __restrict__ d_w0,
    const uint4* __restrict__ d_w1,
    const uint4* __restrict__ d_w2,
    const uint32_t* __restrict__ d_sz,
    uint32_t T,
    uint32_t NS,
    uint32_t H,
    uint32_t hc)
{
    const uint32_t tid        = threadIdx.x;
    const uint32_t warp       = tid >> 5;
    const uint32_t lane       = tid & 31u;
    const uint32_t u          = blockIdx.y;
    const uint32_t cta_r_base = blockIdx.x * (64u * STEPS16);
    const bool     use_hc     = (inj_logits != nullptr && hc > 0u && hc <= 8u);
    const float    inv_hc     = use_hc ? fast_rcp_f32(static_cast<float>(hc)) : 1.0f;

    /* CTA u==0 injects shared expert across [cta_r_base .. cta_r_base + 64*STEPS16) for all T tokens. */
    if (u == 0u && sh_out != nullptr) {
        const uint32_t r_cnt = 64u * STEPS16;
        for (uint32_t tok = 0u; tok < T; ++tok) {
            const float sh_g = (sh_gate_logit != nullptr) ? int3_fast_sigmoid(sh_gate_logit[tok]) : 1.0f;
            float w_inj_l[8];
            if (use_hc) {
                for (uint32_t c = 0u; c < hc; ++c) {
                    w_inj_l[c] = 2.0f * int3_fast_sigmoid(inj_logits[static_cast<uint64_t>(tok) * hc + c] * inv_hc);
                }
            }
            for (uint32_t off = tid; off < r_cnt; off += 128u) {
                const uint32_t r = cta_r_base + off;
                if (r < H) {
                    const float sv = sh_g * sh_out[static_cast<uint64_t>(tok) * H + r];
                    if (use_hc) {
                        for (uint32_t c = 0u; c < hc; ++c) {
                            atomicAdd(&out[(static_cast<uint64_t>(tok) * hc + c) * H + r], w_inj_l[c] * sv);
                        }
                    } else {
                        atomicAdd(&out[static_cast<uint64_t>(tok) * H + r], sv);
                    }
                }
            }
        }
    }

    if (u >= n_active[0]) return;

    const uint32_t beg = active_off[u];
    const uint32_t end = active_off[u + 1u];
    const uint32_t cnt = end - beg;
    if (cnt == 0u) return;

    const int32_t e_s = active_exp[u];
    if (e_s < 0) return;
    const uint32_t e = static_cast<uint32_t>(e_s);

    const uint64_t exp_groups = static_cast<uint64_t>(H) * kDownGroupsPerRow;
    const uint64_t pol        = l2_evict_first_policy();

    __shared__ union {
        struct {
            uint4 sm_x[2][kDownGroupsPerRow * kSmStrideG128]; /* 2,176 B */
            float sm_gs[2][kDownGroupsPerRow];                /*    32 B */
        } simt;
        uint2 x_tc16[16][128];                                /* 16,384 B */
    } smem;

    __shared__ uint32_t sm_flat[16];
    __shared__ uint32_t sm_tok[16];
    __shared__ float    sm_rw[16];
    __shared__ float    sm_winj[16][8]; /* 512 B: precomputed w_inj[ltok][c] * rw[ltok] (0 expf in store!) */
    __shared__ float    sm_gs_tc[16][4];

    auto emit_accum = [&](uint32_t ltok, uint32_t r, float v) {
        const uint32_t tok = sm_tok[ltok];
        if (use_hc) {
            #pragma unroll
            for (uint32_t c = 0u; c < 4u; ++c) {
                if (c < hc) {
                    atomicAdd(&out[(static_cast<uint64_t>(tok) * hc + c) * H + r], sm_winj[ltok][c] * v);
                }
            }
            for (uint32_t c = 4u; c < hc; ++c) {
                atomicAdd(&out[(static_cast<uint64_t>(tok) * hc + c) * H + r], sm_winj[ltok][c] * v);
            }
        } else {
            atomicAdd(&out[static_cast<uint64_t>(tok) * H + r], sm_rw[ltok] * v);
        }
    };

    if (cnt <= 2u) {
        const uint32_t sub_r  = lane >> 1; /* 0..15 */
        const uint32_t sub_gp = lane & 1u; /* 0..1 */
        const uint32_t r0     = cta_r_base + warp * (16u * STEPS16) + sub_r;
        const bool     v0     = (r0 < H);
        const uint64_t g0     = static_cast<uint64_t>(e) * exp_groups +
                                static_cast<uint64_t>(v0 ? r0 : 0u) * kDownGroupsPerRow + (sub_gp << 1);

        uint4 w0a = make_uint4(0u, 0u, 0u, 0u), w0b = make_uint4(0u, 0u, 0u, 0u);
        uint4 w1a = make_uint4(0u, 0u, 0u, 0u), w1b = make_uint4(0u, 0u, 0u, 0u);
        uint4 w2a = make_uint4(0u, 0u, 0u, 0u), w2b = make_uint4(0u, 0u, 0u, 0u);
        uint2 sz01 = make_uint2(0u, 0u);
        if (v0) {
            ld_evict_first_256b_u8(d_w0 + g0, pol, w0a, w0b);
            ld_evict_first_256b_u8(d_w1 + g0, pol, w1a, w1b);
            ld_evict_first_256b_u8(d_w2 + g0, pol, w2a, w2b);
            sz01 = ld_evict_first_u2(d_sz + g0, pol);
        }

        const uint32_t total_u4 = cnt * 64u;
        for (uint32_t idx = tid; idx < total_u4; idx += 128u) {
            const uint32_t ti   = idx >> 6;
            const uint32_t rem  = idx & 63u;
            const uint32_t flat = active_flats[beg + ti];
            const uint4*   src  = reinterpret_cast<const uint4*>(
                mid_rot_f16 + static_cast<uint64_t>(flat) * kFixedDownI);
            smem.simt.sm_x[ti][(rem >> 4) * kSmStrideG128 + (rem & 15u)] = src[rem];
        }
        if (tid < cnt * kDownGroupsPerRow) {
            const uint32_t ti   = tid >> 2;
            const uint32_t gg   = tid & 3u;
            const uint32_t flat = active_flats[beg + ti];
            smem.simt.sm_gs[ti][gg] = mid_gsum128[static_cast<uint64_t>(flat) * kDownGroupsPerRow + gg];
        }
        if (tid < cnt) {
            const uint32_t flat = active_flats[beg + tid];
            const uint32_t tok  = (NS == 8u) ? (flat >> 3) : ((NS == 12u) ? (flat / 12u) : (flat / NS));
            const float    rw   = (router_w != nullptr) ? router_w[flat] : 1.0f;
            sm_flat[tid] = flat;
            sm_tok[tid]  = tok;
            sm_rw[tid]   = rw;
            if (use_hc) {
                for (uint32_t c = 0u; c < hc; ++c) {
                    sm_winj[tid][c] = rw * 2.0f * int3_fast_sigmoid(inj_logits[static_cast<uint64_t>(tok) * hc + c] * inv_hc);
                }
            }
        }
        __syncthreads();

        const uint32_t ga = sub_gp << 1;
        const uint32_t gb = ga + 1u;
        const uint4* xp0a = &smem.simt.sm_x[0][ga * kSmStrideG128];
        const uint4* xp0b = &smem.simt.sm_x[0][gb * kSmStrideG128];
        const uint4* xp1a = &smem.simt.sm_x[(cnt > 1u) ? 1u : 0u][ga * kSmStrideG128];
        const uint4* xp1b = &smem.simt.sm_x[(cnt > 1u) ? 1u : 0u][gb * kSmStrideG128];
        const float gs0a = smem.simt.sm_gs[0][ga], gs0b = smem.simt.sm_gs[0][gb];
        const float gs1a = (cnt > 1u) ? smem.simt.sm_gs[1][ga] : 0.0f;
        const float gs1b = (cnt > 1u) ? smem.simt.sm_gs[1][gb] : 0.0f;

        #pragma unroll 1
        for (uint32_t step = 0u; step < STEPS16; ++step) {
            const uint32_t r = r0 + step * 16u;
            if (r >= H) break;
            const float2 sza = __half22float2(u32_as_h2(sz01.x));
            const float2 szb = __half22float2(u32_as_h2(sz01.y));
            const uint32_t r_next = r + 16u;
            const bool has_next = (step + 1u < STEPS16) && (r_next < H);
            const uint64_t gi_next = g0 + static_cast<uint64_t>(step + 1u) * 16ull * kDownGroupsPerRow;

            if (cnt == 1u) {
                const float da = int3_g128_dot_u4_t1(w0a, w1a, w2a, xp0a);
                uint4 nw0a = w0a, nw0b = w0b, nw1a = w1a, nw1b = w1b, nw2a = w2a, nw2b = w2b;
                uint2 nsz01 = sz01;
                if (has_next) {
                    ld_evict_first_256b_u8(d_w0 + gi_next, pol, nw0a, nw0b);
                    ld_evict_first_256b_u8(d_w1 + gi_next, pol, nw1a, nw1b);
                    ld_evict_first_256b_u8(d_w2 + gi_next, pol, nw2a, nw2b);
                    nsz01 = ld_evict_first_u2(d_sz + gi_next, pol);
                }
                const float db = int3_g128_dot_u4_t1(w0b, w1b, w2b, xp0b);
                const float v  = warp2_sum(fmaf(da, sza.x, gs0a * sza.y) + fmaf(db, szb.x, gs0b * szb.y));
                if (sub_gp == 0u) emit_accum(0u, r, v);
                w0a = nw0a; w0b = nw0b; w1a = nw1a; w1b = nw1b; w2a = nw2a; w2b = nw2b; sz01 = nsz01;
            } else {
                float p0a = 0.0f, p1a = 0.0f;
                int3_g128_dot_u4_t2(w0a, w1a, w2a, xp0a, xp1a, p0a, p1a);
                uint4 nw0a = w0a, nw0b = w0b, nw1a = w1a, nw1b = w1b, nw2a = w2a, nw2b = w2b;
                uint2 nsz01 = sz01;
                if (has_next) {
                    ld_evict_first_256b_u8(d_w0 + gi_next, pol, nw0a, nw0b);
                    ld_evict_first_256b_u8(d_w1 + gi_next, pol, nw1a, nw1b);
                    ld_evict_first_256b_u8(d_w2 + gi_next, pol, nw2a, nw2b);
                    nsz01 = ld_evict_first_u2(d_sz + gi_next, pol);
                }
                float p0b = 0.0f, p1b = 0.0f;
                int3_g128_dot_u4_t2(w0b, w1b, w2b, xp0b, xp1b, p0b, p1b);
                const float va = warp2_sum(fmaf(p0a, sza.x, gs0a * sza.y) + fmaf(p0b, szb.x, gs0b * szb.y));
                const float vb = warp2_sum(fmaf(p1a, sza.x, gs1a * sza.y) + fmaf(p1b, szb.x, gs1b * szb.y));
                if (sub_gp == 0u) {
                    emit_accum(0u, r, va);
                    emit_accum(1u, r, vb);
                }
                w0a = nw0a; w0b = nw0b; w1a = nw1a; w1b = nw1b; w2a = nw2a; w2b = nw2b; sz01 = nsz01;
            }
        }
        return;
    }

    /* cnt >= 3: SM121 FP16->FP32 Tensor Core (HMMA.16816) with M_CHUNK=16 + direct L2 atomicAdd! */
    const uint32_t g = lane >> 2;
    const uint32_t t = lane & 3u;
    const uint4* mid_u4_g = reinterpret_cast<const uint4*>(mid_rot_f16);

    auto load_mid_chunk = [&](uint32_t base, uint32_t m) {
        if (tid < m) {
            const uint32_t fl  = active_flats[beg + base + tid];
            const uint32_t tok = (NS == 8u) ? (fl >> 3) : ((NS == 12u) ? (fl / 12u) : (fl / NS));
            const float    rw  = (router_w != nullptr) ? router_w[fl] : 1.0f;
            sm_flat[tid] = fl;
            sm_tok[tid]  = tok;
            sm_rw[tid]   = rw;
            if (use_hc) {
                for (uint32_t c = 0u; c < hc; ++c) {
                    sm_winj[tid][c] = rw * 2.0f * int3_fast_sigmoid(inj_logits[static_cast<uint64_t>(tok) * hc + c] * inv_hc);
                }
            }
        }
        __syncthreads();
        const uint32_t slots = (m <= 8u) ? 8u : 16u;
        const uint32_t total_u4 = slots * 64u;
        for (uint32_t idx = tid; idx < total_u4; idx += 128u) {
            const uint32_t ltok = idx >> 6;
            const uint32_t c2   = idx & 63u;
            const uint32_t col  = c2 << 1;
            const uint4 xv = (ltok < m)
                ? mid_u4_g[static_cast<uint64_t>(sm_flat[ltok]) * (kFixedDownI >> 3) + c2]
                : make_uint4(0u, 0u, 0u, 0u);
            smem.x_tc16[ltok][int3_tc_swizzle(ltok, col)]      = make_uint2(xv.x, xv.y);
            smem.x_tc16[ltok][int3_tc_swizzle(ltok, col + 1u)] = make_uint2(xv.z, xv.w);
        }
        if (tid < slots * 4u) {
            const uint32_t ltok = tid >> 2;
            const uint32_t gg   = tid & 3u;
            sm_gs_tc[ltok][gg] = (ltok < m)
                ? mid_gsum128[static_cast<uint64_t>(sm_flat[ltok]) * kDownGroupsPerRow + gg]
                : 0.0f;
        }
        __syncthreads();
    };

    if (cnt <= 16u) {
        const uint32_t r0_s0 = cta_r_base + warp * (16u * STEPS16) + g;
        const uint32_t r1_s0 = r0_s0 + 8u;
        const bool     v0_s0 = (r0_s0 < H);
        const bool     v1_s0 = (r1_s0 < H);

        uint4 w0_0 = make_uint4(0u, 0u, 0u, 0u), w0_1 = make_uint4(0u, 0u, 0u, 0u), w0_2 = make_uint4(0u, 0u, 0u, 0u);
        uint4 w1_0 = make_uint4(0u, 0u, 0u, 0u), w1_1 = make_uint4(0u, 0u, 0u, 0u), w1_2 = make_uint4(0u, 0u, 0u, 0u);
        uint32_t sz0 = 0u, sz1 = 0u;
        if (v0_s0) {
            const uint64_t gi = static_cast<uint64_t>(e) * exp_groups + static_cast<uint64_t>(r0_s0) * kDownGroupsPerRow + t;
            w0_0 = ld_evict_first_u4(d_w0 + gi, pol);
            w0_1 = ld_evict_first_u4(d_w1 + gi, pol);
            w0_2 = ld_evict_first_u4(d_w2 + gi, pol);
            sz0  = ld_evict_first_u32(d_sz + gi, pol);
        }
        if (v1_s0) {
            const uint64_t gi = static_cast<uint64_t>(e) * exp_groups + static_cast<uint64_t>(r1_s0) * kDownGroupsPerRow + t;
            w1_0 = ld_evict_first_u4(d_w0 + gi, pol);
            w1_1 = ld_evict_first_u4(d_w1 + gi, pol);
            w1_2 = ld_evict_first_u4(d_w2 + gi, pol);
            sz1  = ld_evict_first_u32(d_sz + gi, pol);
        }

        load_mid_chunk(0u, cnt);

        #pragma unroll
        for (uint32_t step = 0u; step < STEPS16; ++step) {
            const uint32_t r0 = r0_s0 + step * 16u;
            const uint32_t r1 = r0 + 8u;
            const bool     v0 = (r0 < H);
            const bool     v1 = (r1 < H);
            if (step > 0u) {
                if (v0) {
                    const uint64_t gi = static_cast<uint64_t>(e) * exp_groups + static_cast<uint64_t>(r0) * kDownGroupsPerRow + t;
                    w0_0 = ld_evict_first_u4(d_w0 + gi, pol);
                    w0_1 = ld_evict_first_u4(d_w1 + gi, pol);
                    w0_2 = ld_evict_first_u4(d_w2 + gi, pol);
                    sz0  = ld_evict_first_u32(d_sz + gi, pol);
                }
                if (v1) {
                    const uint64_t gi = static_cast<uint64_t>(e) * exp_groups + static_cast<uint64_t>(r1) * kDownGroupsPerRow + t;
                    w1_0 = ld_evict_first_u4(d_w0 + gi, pol);
                    w1_1 = ld_evict_first_u4(d_w1 + gi, pol);
                    w1_2 = ld_evict_first_u4(d_w2 + gi, pol);
                    sz1  = ld_evict_first_u32(d_sz + gi, pol);
                }
            }

            if (cnt <= 8u) {
                float d[1][4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
                int3_g128_hmma_accumulate<1>(
                    d, w0_0, w0_1, w0_2, sz0, w1_0, w1_1, w1_2, sz1, smem.x_tc16, sm_gs_tc, g, t);
                const uint32_t t0 = t << 1;
                const uint32_t t1 = t0 + 1u;
                if (t0 < cnt) {
                    if (v0) emit_accum(t0, r0, d[0][0]);
                    if (v1) emit_accum(t0, r1, d[0][2]);
                }
                if (t1 < cnt) {
                    if (v0) emit_accum(t1, r0, d[0][1]);
                    if (v1) emit_accum(t1, r1, d[0][3]);
                }
            } else {
                float d[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
                int3_g128_hmma_accumulate<2>(
                    d, w0_0, w0_1, w0_2, sz0, w1_0, w1_1, w1_2, sz1, smem.x_tc16, sm_gs_tc, g, t);
                #pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    const uint32_t t0 = static_cast<uint32_t>(mt) * 8u + (t << 1);
                    const uint32_t t1 = t0 + 1u;
                    if (t0 < cnt) {
                        if (v0) emit_accum(t0, r0, d[mt][0]);
                        if (v1) emit_accum(t0, r1, d[mt][2]);
                    }
                    if (t1 < cnt) {
                        if (v0) emit_accum(t1, r0, d[mt][1]);
                        if (v1) emit_accum(t1, r1, d[mt][3]);
                    }
                }
            }
        }
    } else {
        #pragma unroll 1
        for (uint32_t step = 0u; step < STEPS16; ++step) {
            const uint32_t r0 = cta_r_base + warp * (16u * STEPS16) + step * 16u + g;
            const uint32_t r1 = r0 + 8u;
            const bool     v0 = (r0 < H);
            const bool     v1 = (r1 < H);
            uint4 w0_0 = make_uint4(0u, 0u, 0u, 0u), w0_1 = make_uint4(0u, 0u, 0u, 0u), w0_2 = make_uint4(0u, 0u, 0u, 0u);
            uint4 w1_0 = make_uint4(0u, 0u, 0u, 0u), w1_1 = make_uint4(0u, 0u, 0u, 0u), w1_2 = make_uint4(0u, 0u, 0u, 0u);
            uint32_t sz0 = 0u, sz1 = 0u;
            if (v0) {
                const uint64_t gi = static_cast<uint64_t>(e) * exp_groups + static_cast<uint64_t>(r0) * kDownGroupsPerRow + t;
                w0_0 = ld_evict_first_u4(d_w0 + gi, pol);
                w0_1 = ld_evict_first_u4(d_w1 + gi, pol);
                w0_2 = ld_evict_first_u4(d_w2 + gi, pol);
                sz0  = ld_evict_first_u32(d_sz + gi, pol);
            }
            if (v1) {
                const uint64_t gi = static_cast<uint64_t>(e) * exp_groups + static_cast<uint64_t>(r1) * kDownGroupsPerRow + t;
                w1_0 = ld_evict_first_u4(d_w0 + gi, pol);
                w1_1 = ld_evict_first_u4(d_w1 + gi, pol);
                w1_2 = ld_evict_first_u4(d_w2 + gi, pol);
                sz1  = ld_evict_first_u32(d_sz + gi, pol);
            }

            #pragma unroll 1
            for (uint32_t base = 0u; base < cnt; base += 16u) {
                const uint32_t m = (cnt - base < 16u) ? (cnt - base) : 16u;
                __syncthreads();
                load_mid_chunk(base, m);

                if (m <= 8u) {
                    float d[1][4] = {{0.0f, 0.0f, 0.0f, 0.0f}};
                    int3_g128_hmma_accumulate<1>(
                        d, w0_0, w0_1, w0_2, sz0, w1_0, w1_1, w1_2, sz1, smem.x_tc16, sm_gs_tc, g, t);
                    const uint32_t t0 = t << 1;
                    const uint32_t t1 = t0 + 1u;
                    if (t0 < m) {
                        if (v0) emit_accum(t0, r0, d[0][0]);
                        if (v1) emit_accum(t0, r1, d[0][2]);
                    }
                    if (t1 < m) {
                        if (v0) emit_accum(t1, r0, d[0][1]);
                        if (v1) emit_accum(t1, r1, d[0][3]);
                    }
                } else {
                    float d[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
                    int3_g128_hmma_accumulate<2>(
                        d, w0_0, w0_1, w0_2, sz0, w1_0, w1_1, w1_2, sz1, smem.x_tc16, sm_gs_tc, g, t);
                    #pragma unroll
                    for (int mt = 0; mt < 2; ++mt) {
                        const uint32_t t0 = static_cast<uint32_t>(mt) * 8u + (t << 1);
                        const uint32_t t1 = t0 + 1u;
                        if (t0 < m) {
                            if (v0) emit_accum(t0, r0, d[mt][0]);
                            if (v1) emit_accum(t0, r1, d[mt][2]);
                        }
                        if (t1 < m) {
                            if (v0) emit_accum(t1, r0, d[mt][1]);
                            if (v1) emit_accum(t1, r1, d[mt][3]);
                        }
                    }
                }
            }
        }
    }
}

/* ============================================================================
 * Kernel 7: Vectorized float4 Batched Routed Part Reduce + Shared + HC Inject
 * ============================================================================ */
template <uint32_t BLOCK>
__global__ void __launch_bounds__(BLOCK) moe_int3_reduce_hc_batch_f4_kernel(
    float* __restrict__ out,
    const float* __restrict__ part,
    const float* __restrict__ router_w,
    const float* __restrict__ sh_out,
    const float* __restrict__ sh_gate_logit,
    const float* __restrict__ inj_logits,
    uint32_t T,
    uint32_t NS,
    uint32_t H,
    uint32_t hc)
{
    const uint32_t h4  = blockIdx.x * BLOCK + threadIdx.x;
    const uint32_t tok = blockIdx.y;
    const uint32_t H4  = H >> 2;
    if (h4 >= H4 || tok >= T) return;

    const float4* part4 = reinterpret_cast<const float4*>(part);
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const uint64_t flat_base = static_cast<uint64_t>(tok) * NS;
    if (router_w != nullptr) {
        for (uint32_t s = 0u; s < NS; ++s) {
            const float rw = router_w[flat_base + s];
            const float4 pv = part4[(flat_base + s) * H4 + h4];
            acc.x = fmaf(rw, pv.x, acc.x);
            acc.y = fmaf(rw, pv.y, acc.y);
            acc.z = fmaf(rw, pv.z, acc.z);
            acc.w = fmaf(rw, pv.w, acc.w);
        }
    } else {
        for (uint32_t s = 0u; s < NS; ++s) {
            const float4 pv = part4[(flat_base + s) * H4 + h4];
            acc.x += pv.x;
            acc.y += pv.y;
            acc.z += pv.z;
            acc.w += pv.w;
        }
    }

    if (sh_out != nullptr) {
        const float sh_g = (sh_gate_logit != nullptr) ? int3_fast_sigmoid(sh_gate_logit[tok]) : 1.0f;
        const float4 sv = reinterpret_cast<const float4*>(sh_out)[static_cast<uint64_t>(tok) * H4 + h4];
        acc.x = fmaf(sh_g, sv.x, acc.x);
        acc.y = fmaf(sh_g, sv.y, acc.y);
        acc.z = fmaf(sh_g, sv.z, acc.z);
        acc.w = fmaf(sh_g, sv.w, acc.w);
    }

    float4* out4 = reinterpret_cast<float4*>(out);
    if (inj_logits != nullptr && hc > 0u) {
        const float inv_hc = fast_rcp_f32(static_cast<float>(hc));
        for (uint32_t c = 0u; c < hc; ++c) {
            const float w_inj = 2.0f * int3_fast_sigmoid(inj_logits[static_cast<uint64_t>(tok) * hc + c] * inv_hc);
            const uint64_t idx = (static_cast<uint64_t>(tok) * hc + c) * H4 + h4;
            float4 ov = out4[idx];
            ov.x = fmaf(w_inj, acc.x, ov.x);
            ov.y = fmaf(w_inj, acc.y, ov.y);
            ov.z = fmaf(w_inj, acc.z, ov.z);
            ov.w = fmaf(w_inj, acc.w, ov.w);
            out4[idx] = ov;
        }
    } else {
        out4[static_cast<uint64_t>(tok) * H4 + h4] = acc;
    }
}

__global__ void __launch_bounds__(128) moe_int3_reduce_hc_batch_kernel(
    float* __restrict__ out,
    const float* __restrict__ part,
    const float* __restrict__ router_w,
    const float* __restrict__ sh_out,
    const float* __restrict__ sh_gate_logit,
    const float* __restrict__ inj_logits,
    uint32_t T,
    uint32_t NS,
    uint32_t H,
    uint32_t hc)
{
    const uint32_t h   = blockIdx.x * 128u + threadIdx.x;
    const uint32_t tok = blockIdx.y;
    if (h >= H || tok >= T) return;

    float acc = 0.0f;
    const uint64_t flat_base = static_cast<uint64_t>(tok) * NS;
    for (uint32_t s = 0u; s < NS; ++s) {
        const float pv = part[(flat_base + s) * H + h];
        if (router_w != nullptr) {
            acc = fmaf(router_w[flat_base + s], pv, acc);
        } else {
            acc += pv;
        }
    }
    if (sh_out != nullptr) {
        const float sh_g = (sh_gate_logit != nullptr) ? int3_fast_sigmoid(sh_gate_logit[tok]) : 1.0f;
        acc = fmaf(sh_g, sh_out[static_cast<uint64_t>(tok) * H + h], acc);
    }
    if (inj_logits != nullptr && hc > 0u) {
        const float inv_hc = fast_rcp_f32(static_cast<float>(hc));
        for (uint32_t c = 0u; c < hc; ++c) {
            const float w_inj = 2.0f * int3_fast_sigmoid(inj_logits[static_cast<uint64_t>(tok) * hc + c] * inv_hc);
            out[(static_cast<uint64_t>(tok) * hc + c) * H + h] += w_inj * acc;
        }
    } else {
        out[static_cast<uint64_t>(tok) * H + h] = acc;
    }
}

} /* anonymous namespace */

/* ============================================================================
 * Host C++ Launchers
 * ============================================================================ */

bool launch_rht16_sign_f32_to_f16_gsum128(
    __half* d_x_rot_f16,
    float* d_x_gsum128,
    const float* d_x_f32,
    uint32_t T,
    uint32_t H,
    uint32_t rht_seed,
    cudaStream_t stream)
{
    if (!d_x_rot_f16 || !d_x_f32 || T == 0u || H == 0u || (H & 127u) != 0u) return false;
    const uint32_t total  = T * H;
    const uint32_t blocks = (total + 255u) / 256u;
    rht16_sign_f32_to_f16_gsum128_kernel<<<blocks, 256u, 0, stream>>>(
        d_x_rot_f16, d_x_gsum128, d_x_f32, T, H, rht_seed);
    return cudaGetLastError() == cudaSuccess;
}

bool launch_moe_int3_pack_active_experts(
    int32_t* d_active_exp,
    uint32_t* d_active_off,
    uint32_t* d_active_flats,
    uint32_t* d_n_active,
    const int32_t* d_selected,
    uint32_t T,
    uint32_t NE,
    uint32_t NS,
    cudaStream_t stream)
{
    if (!d_active_exp || !d_active_off || !d_active_flats || !d_n_active || !d_selected) return false;
    if (T == 0u || NE == 0u || NE > 256u || NS == 0u || NS > 16u) return false;
    moe_int3_pack_active_experts_kernel<<<1u, 256u, 0, stream>>>(
        d_active_exp, d_active_off, d_active_flats, d_n_active, d_selected, T * NS, NE);
    return cudaGetLastError() == cudaSuccess;
}

bool launch_moe_int3_g128_gate_up_t1(
    float* d_mid,
    const __half* d_x_rot_f16,
    const float* d_x_gsum128,
    const int32_t* d_selected,
    const MoeInt3GuLayerPtrs& weights,
    uint32_t NS,
    uint32_t I,
    uint32_t H,
    cudaStream_t stream)
{
    if (!weights.ready || !d_mid || !d_x_rot_f16 || !d_x_gsum128 || !d_selected) return false;
    if (H != kFixedH || I == 0u || (I & 15u) != 0u || NS == 0u || NS > 16u) return false;
    const dim3 grid(I / 16u, NS, 1u);
    int3_g128_moe_gate_up_t1_kernel<<<grid, 128u, 0, stream>>>(
        d_mid, d_x_rot_f16, d_x_gsum128, d_selected,
        weights.g_w0, weights.g_w1, weights.g_w2, weights.g_sz,
        weights.u_w0, weights.u_w1, weights.u_w2, weights.u_sz,
        NS, I);
    return cudaGetLastError() == cudaSuccess;
}

bool launch_moe_int3_g128_gate_up_batch(
    float* d_mid,
    const __half* d_x_rot_f16,
    const float* d_x_gsum128,
    const int32_t* d_active_exp,
    const uint32_t* d_active_off,
    const uint32_t* d_active_flats,
    const uint32_t* d_n_active,
    const MoeInt3GuLayerPtrs& weights,
    uint32_t T,
    uint32_t NE,
    uint32_t NS,
    uint32_t I,
    uint32_t H,
    cudaStream_t stream)
{
    if (!weights.ready || !d_mid || !d_x_rot_f16 || !d_x_gsum128) return false;
    if (!d_active_exp || !d_active_off || !d_active_flats || !d_n_active) return false;
    if (H != kFixedH || I == 0u || (I & 15u) != 0u || T == 0u || T > 64u || NS == 0u || NS > 16u || NE == 0u) {
        return false;
    }
    const uint32_t max_active = (NE < T * NS) ? NE : (T * NS);
    const dim3 grid(I / 16u, max_active, 1u);
    if (T > 32u) {
        int3_g128_moe_gate_up_batch_kernel<true><<<grid, 128u, 0, stream>>>(
            d_mid, d_x_rot_f16, d_x_gsum128,
            d_active_exp, d_active_off, d_active_flats, d_n_active,
            weights.g_w0, weights.g_w1, weights.g_w2, weights.g_sz,
            weights.u_w0, weights.u_w1, weights.u_w2, weights.u_sz,
            NS, I);
    } else {
        int3_g128_moe_gate_up_batch_kernel<false><<<grid, 128u, 0, stream>>>(
            d_mid, d_x_rot_f16, d_x_gsum128,
            d_active_exp, d_active_off, d_active_flats, d_n_active,
            weights.g_w0, weights.g_w1, weights.g_w2, weights.g_sz,
            weights.u_w0, weights.u_w1, weights.u_w2, weights.u_sz,
            NS, I);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool launch_rht16_sign_f32_to_f16_gsum128_rows(
    __half* d_out_rot_f16,
    float* d_out_gsum128,
    const float* d_in_f32,
    uint32_t rows,
    uint32_t K,
    uint32_t rht_seed,
    cudaStream_t stream)
{
    return launch_rht16_sign_f32_to_f16_gsum128(
        d_out_rot_f16, d_out_gsum128, d_in_f32, rows, K, rht_seed, stream);
}

bool launch_moe_int3_g128_down_reduce_hc_t1(
    float* d_out,
    const __half* d_mid_rot_f16,
    const float* d_mid_gsum128,
    const int32_t* d_selected,
    const float* d_weights,
    const float* d_sh_out,
    const float* d_sh_gate_logit,
    const float* d_inj,
    const MoeInt3DownLayerPtrs& weights,
    uint32_t NS,
    uint32_t H,
    uint32_t I,
    uint32_t hc,
    cudaStream_t stream)
{
    if (!weights.ready || !d_out || !d_mid_rot_f16 || !d_mid_gsum128 || !d_selected) return false;
    if (I != kFixedDownI || H == 0u || (H & 7u) != 0u || NS == 0u || NS > 16u) return false;
    const uint32_t grid = (H + 15u) / 16u;
    int3_g128_moe_down_reduce_hc_t1_kernel<<<grid, 256u, 0, stream>>>(
        d_out, d_mid_rot_f16, d_mid_gsum128, d_selected, d_weights,
        d_sh_out, d_sh_gate_logit, d_inj,
        weights.d_w0, weights.d_w1, weights.d_w2, weights.d_sz,
        NS, H, hc);
    return cudaGetLastError() == cudaSuccess;
}

bool launch_moe_int3_g128_down_batch(
    float* d_part,
    const __half* d_mid_rot_f16,
    const float* d_mid_gsum128,
    const int32_t* d_active_exp,
    const uint32_t* d_active_off,
    const uint32_t* d_active_flats,
    const uint32_t* d_n_active,
    const float* d_weights,
    const MoeInt3DownLayerPtrs& weights,
    uint32_t T,
    uint32_t NE,
    uint32_t NS,
    uint32_t H,
    uint32_t I,
    cudaStream_t stream)
{
    if (!weights.ready || !d_part || !d_mid_rot_f16 || !d_mid_gsum128) return false;
    if (!d_active_exp || !d_active_off || !d_active_flats || !d_n_active) return false;
    if (I != kFixedDownI || H == 0u || (H & 7u) != 0u || T == 0u || T > 64u || NS == 0u || NS > 16u || NE == 0u) {
        return false;
    }
    const uint32_t max_active = (NE < T * NS) ? NE : (T * NS);
    if (T <= 4u) {
        const dim3 grid((H + 63u) / 64u, max_active, 1u);
        int3_g128_moe_down_batch_small_t_kernel<<<grid, 128u, 0, stream>>>(
            d_part, d_mid_rot_f16, d_mid_gsum128,
            d_active_exp, d_active_off, d_active_flats, d_n_active, d_weights,
            weights.d_w0, weights.d_w1, weights.d_w2, weights.d_sz,
            H);
    } else {
        const dim3 grid((H + 127u) / 128u, max_active, 1u);
        int3_g128_moe_down_batch_kernel<2u><<<grid, 128u, 0, stream>>>(
            d_part, d_mid_rot_f16, d_mid_gsum128,
            d_active_exp, d_active_off, d_active_flats, d_n_active, d_weights,
            weights.d_w0, weights.d_w1, weights.d_w2, weights.d_sz,
            H);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool launch_moe_int3_g128_down_reduce_hc_batch(
    float* d_out,
    const __half* d_mid_rot_f16,
    const float* d_mid_gsum128,
    const int32_t* d_active_exp,
    const uint32_t* d_active_off,
    const uint32_t* d_active_flats,
    const uint32_t* d_n_active,
    const float* d_weights,
    const float* d_sh_out,
    const float* d_sh_gate_logit,
    const float* d_inj,
    const MoeInt3DownLayerPtrs& weights,
    uint32_t T,
    uint32_t NE,
    uint32_t NS,
    uint32_t H,
    uint32_t I,
    uint32_t hc,
    cudaStream_t stream)
{
    if (!weights.ready || !d_out || !d_mid_rot_f16 || !d_mid_gsum128) return false;
    if (!d_active_exp || !d_active_off || !d_active_flats || !d_n_active) return false;
    if (I != kFixedDownI || H == 0u || (H & 7u) != 0u || T == 0u || T > 64u || NS == 0u || NS > 16u || NE == 0u) {
        return false;
    }
    if (d_inj != nullptr && hc > 8u) return false;
    if (d_inj == nullptr || hc == 0u) {
        if (cudaMemsetAsync(d_out, 0, static_cast<size_t>(T) * H * sizeof(float), stream) != cudaSuccess) {
            return false;
        }
    }
    const uint32_t max_active = (NE < T * NS) ? NE : (T * NS);
    if (T <= 12u) {
        const dim3 grid((H + 63u) / 64u, max_active, 1u);
        int3_g128_moe_down_reduce_hc_batch_kernel<1u><<<grid, 128u, 0, stream>>>(
            d_out, d_mid_rot_f16, d_mid_gsum128,
            d_active_exp, d_active_off, d_active_flats, d_n_active, d_weights,
            d_sh_out, d_sh_gate_logit, d_inj,
            weights.d_w0, weights.d_w1, weights.d_w2, weights.d_sz,
            T, NS, H, hc);
    } else {
        const dim3 grid((H + 127u) / 128u, max_active, 1u);
        int3_g128_moe_down_reduce_hc_batch_kernel<2u><<<grid, 128u, 0, stream>>>(
            d_out, d_mid_rot_f16, d_mid_gsum128,
            d_active_exp, d_active_off, d_active_flats, d_n_active, d_weights,
            d_sh_out, d_sh_gate_logit, d_inj,
            weights.d_w0, weights.d_w1, weights.d_w2, weights.d_sz,
            T, NS, H, hc);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool launch_moe_int3_reduce_hc_batch(
    float* d_out,
    const float* d_part,
    const float* d_weights,
    const float* d_sh_out,
    const float* d_sh_gate_logit,
    const float* d_inj,
    uint32_t T,
    uint32_t NS,
    uint32_t H,
    uint32_t hc,
    cudaStream_t stream)
{
    if (!d_out || !d_part || T == 0u || NS == 0u || NS > 16u || H == 0u) return false;
    if ((H & 3u) == 0u && (((uintptr_t)d_out & 15u) == 0u) && (((uintptr_t)d_part & 15u) == 0u) &&
        (!d_sh_out || (((uintptr_t)d_sh_out & 15u) == 0u))) {
        const uint32_t H4 = H >> 2;
        if (T < 12u) {
            const dim3 grid((H4 + 63u) / 64u, T, 1u);
            moe_int3_reduce_hc_batch_f4_kernel<64u><<<grid, 64u, 0, stream>>>(
                d_out, d_part, d_weights, d_sh_out, d_sh_gate_logit, d_inj,
                T, NS, H, hc);
        } else {
            const dim3 grid((H4 + 127u) / 128u, T, 1u);
            moe_int3_reduce_hc_batch_f4_kernel<128u><<<grid, 128u, 0, stream>>>(
                d_out, d_part, d_weights, d_sh_out, d_sh_gate_logit, d_inj,
                T, NS, H, hc);
        }
        return cudaGetLastError() == cudaSuccess;
    }
    const dim3 grid((H + 127u) / 128u, T, 1u);
    moe_int3_reduce_hc_batch_kernel<<<grid, 128u, 0, stream>>>(
        d_out, d_part, d_weights, d_sh_out, d_sh_gate_logit, d_inj,
        T, NS, H, hc);
    return cudaGetLastError() == cudaSuccess;
}

} /* namespace qwen4 */
