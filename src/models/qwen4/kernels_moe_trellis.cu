/*
 * Clean-Room MIT Zero-Spill SM121 CUDA Kernels for 16x16 Pair-State Trellis MoE
 * Decode ("MOETRL1") in Qwen4-35B-A3B on NVIDIA DGX Spark GB10 (sm_121a, CUDA 13.5).
 *
 * Key architectural features:
 *   - Shared per-layer hidden-side 128-point Sylvester Hadamard rotation (H128):
 *       * Input activation rotated ONCE per layer (reused across all active experts).
 *       * Output inverse H128 applied ONCE per token after routed reduction.
 *   - 12-bit pair-state trellis decode (k2 in {4,5,6} -> K in {2.0, 2.5, 3.0} bpw):
 *       * Every lane's 4 pair-states (8 weights = 4 half2 MMA fragments) are extracted
 *         via ONE SINGLE 32-bit __funnelshift_l across 2 words (zero w2, zero branches!).
 *       * Exact mma.m16n8k16 register fragment placement -> ZERO weight SMEM transpose
 *         and ZERO warp shuffles!
 *       * Supports PMCGX (E4M3 & FP16) and PMUL1X (E4M3 & FP16) pair codebooks.
 *   - 100% coalesced 128-bit / 256-bit L2::evict_first K128 super-tile streaming
 *     (512B / 640B / 768B per 8-tile block) with register prefetch pipelining.
 *   - Direct SIMT FP32-accumulated path for T=1 & cnt<=2, and SM121 FP16->FP32
 *     Tensor Core (mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32) for cnt>=3.
 *   - 100% STACK:0 LOCAL:0, CALL.REL == 0, ZERO warnings, ZERO libcuda.so.
 */

#include "kernels_moe_trellis.h"

#include <cuda_fp8.h>

#if defined(__CUDACC_VER_MAJOR__) && \
    (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 4))
#define MOE_TRELLIS_HAS_L2_CACHE_HINT 1
#else
#define MOE_TRELLIS_HAS_L2_CACHE_HINT 0
#endif

namespace qwen4 {
namespace {

constexpr uint32_t kFixedH       = 2048u;
constexpr uint32_t kFixedI       = 512u;
constexpr uint32_t kHBlocks128   = kFixedH / 128u; /* 16 */
constexpr uint32_t kIBlocks128   = kFixedI / 128u; /* 4 */
constexpr float    kInvSqrt128   = 0.08838834764831845f; /* 1 / sqrt(128) */
constexpr float    kCMul1        = 0.00676727294921875f; /* fp16 0x1EEE */
constexpr uint32_t kPmcgxMul1    = 0xCBAC1FEDu;
constexpr uint32_t kPmcgxMul2    = 0xBCA14C51u;
constexpr uint32_t kPmul1xMul1   = 0x13755EC1u;
constexpr uint32_t kPmul1xMul2   = 0xF8D9B559u;

/* Padded SMEM row strides (in uint4 = 8 halfs) for zero bank conflicts on LDS.128 / LDS.32 */
constexpr uint32_t kSmXStride128H2 = 68u;  /* 64 half2s (128 halfs) + 4 pad -> 272 B/row */
constexpr uint32_t kSmXStride512H2 = 260u; /* 256 half2s (512 halfs) + 4 pad -> 1040 B/row */

/* ============================================================================
 * Low-Level PTX / SM121 Primitives
 * ============================================================================ */

__device__ __forceinline__ uint64_t l2_evict_first_policy() {
    unsigned long long pol = 0;
#if MOE_TRELLIS_HAS_L2_CACHE_HINT
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
#endif
    return static_cast<uint64_t>(pol);
}

__device__ __forceinline__ uint64_t l2_evict_normal_policy() {
    unsigned long long pol = 0;
#if MOE_TRELLIS_HAS_L2_CACHE_HINT
    asm("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pol));
#endif
    return static_cast<uint64_t>(pol);
}

__device__ __forceinline__ uint64_t l2_evict_last_policy() {
    unsigned long long pol = 0;
#if MOE_TRELLIS_HAS_L2_CACHE_HINT
    asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
#endif
    return static_cast<uint64_t>(pol);
}

__device__ __forceinline__ uint4 ld_evict_last_u4(const void* ptr, uint64_t pol) {
    uint4 v;
#if MOE_TRELLIS_HAS_L2_CACHE_HINT
    asm volatile("ld.global.nc.L2::cache_hint.L2::128B.v4.u32 {%0,%1,%2,%3}, [%4], %5;"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr), "l"(pol));
#else
    (void)pol;
    v = *reinterpret_cast<const uint4*>(ptr);
#endif
    return v;
}

__device__ __forceinline__ void st_evict_first_u2(void* ptr, uint2 v, uint64_t pol) {
#if MOE_TRELLIS_HAS_L2_CACHE_HINT
    asm volatile("st.global.L1::no_allocate.L2::cache_hint.v2.u32 [%0], {%1,%2}, %3;"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "l"(pol) : "memory");
#else
    (void)pol;
    *reinterpret_cast<uint2*>(ptr) = v;
#endif
}

__device__ __forceinline__ void st_evict_first_u32(void* ptr, uint32_t v, uint64_t pol) {
#if MOE_TRELLIS_HAS_L2_CACHE_HINT
    asm volatile("st.global.L1::no_allocate.L2::cache_hint.u32 [%0], %1, %2;"
                 :: "l"(ptr), "r"(v), "l"(pol) : "memory");
#else
    (void)pol;
    *reinterpret_cast<uint32_t*>(ptr) = v;
#endif
}

__device__ __forceinline__ void st_evict_last_u32(void* ptr, uint32_t v, uint64_t pol) {
#if MOE_TRELLIS_HAS_L2_CACHE_HINT
    asm volatile("st.global.L2::cache_hint.u32 [%0], %1, %2;"
                 :: "l"(ptr), "r"(v), "l"(pol) : "memory");
#else
    (void)pol;
    *reinterpret_cast<uint32_t*>(ptr) = v;
#endif
}

__device__ __forceinline__ void st_evict_last_zero_256b(void* dst, uint64_t pol) {
#if MOE_TRELLIS_HAS_L2_CACHE_HINT
    const uint32_t z = 0u;
    asm volatile("st.global.L2::cache_hint.v8.u32 [%0], {%1,%1,%1,%1,%1,%1,%1,%1}, %2;"
                 :: "l"(dst), "r"(z), "l"(pol) : "memory");
#else
    (void)pol;
    const uint4 zv = make_uint4(0u, 0u, 0u, 0u);
    uint4* p = reinterpret_cast<uint4*>(dst);
    p[0] = zv;
    p[1] = zv;
#endif
}

__device__ __forceinline__ void l2_discard_128b(const void* ptr) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("discard.global.L2 [%0], 128;" :: "l"(ptr) : "memory");
#else
    (void)ptr;
#endif
}

__device__ __forceinline__ void cp_async_ca_16_z(void* smem_ptr, const void* gmem_ptr, bool valid) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    const uint32_t src_bytes = valid ? 16u : 0u;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_bytes) : "memory");
#else
    *reinterpret_cast<uint4*>(smem_ptr) = valid ? *reinterpret_cast<const uint4*>(gmem_ptr) : make_uint4(0u, 0u, 0u, 0u);
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

__device__ __forceinline__ void red_global_add_v4_f16x2(void* addr, uint4 v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("red.global.add.noftz.v4.f16x2 [%0], {%1, %2, %3, %4};"
                 :: "l"(addr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
#else
    uint32_t* p = reinterpret_cast<uint32_t*>(addr);
    asm volatile("red.global.add.noftz.f16x2 [%0], %1;" :: "l"(p + 0), "r"(v.x) : "memory");
    asm volatile("red.global.add.noftz.f16x2 [%0], %1;" :: "l"(p + 1), "r"(v.y) : "memory");
    asm volatile("red.global.add.noftz.f16x2 [%0], %1;" :: "l"(p + 2), "r"(v.z) : "memory");
    asm volatile("red.global.add.noftz.f16x2 [%0], %1;" :: "l"(p + 3), "r"(v.w) : "memory");
#endif
}

__device__ __forceinline__ void red_global_add_v4_f32(float* addr, float4 v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};"
                 :: "l"(addr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
#else
    atomicAdd(addr + 0, v.x);
    atomicAdd(addr + 1, v.y);
    atomicAdd(addr + 2, v.z);
    atomicAdd(addr + 3, v.w);
#endif
}

__device__ __forceinline__ uint4 ld_evict_first_u4(const void* ptr, uint64_t pol) {
    uint4 v;
#if MOE_TRELLIS_HAS_L2_CACHE_HINT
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
#if MOE_TRELLIS_HAS_L2_CACHE_HINT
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

__device__ __forceinline__ void ldmatrix_x4_b16(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr)
{
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared::cta.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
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

__device__ __forceinline__ void mma_m16n8k32_e4m3_f16(
    uint32_t& d0, uint32_t& d1,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 "
        "{%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%0, %1};\n"
        : "+r"(d0), "+r"(d1)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t pack_h2_pair_to_e4m3x4(uint32_t h_lo, uint32_t h_hi) {
    uint16_t e0, e1;
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(e0) : "r"(h_lo));
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(e1) : "r"(h_hi));
    return static_cast<uint32_t>(e0) | (static_cast<uint32_t>(e1) << 16);
}

__device__ __forceinline__ uint32_t pack_f32x4_to_e4m3x4(float v0, float v1, float v2, float v3) {
    uint16_t e0, e1;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(e0) : "f"(v0), "f"(v1));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(e1) : "f"(v2), "f"(v3));
    return static_cast<uint32_t>(e0) | (static_cast<uint32_t>(e1) << 16);
}

__device__ __forceinline__ float warp_max_f32(float v) {
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

__device__ __forceinline__ uint32_t lop3_and_xor(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t d;
    asm("lop3.b32 %0, %1, %2, %3, 0x6A;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

__device__ __forceinline__ uint32_t dp4a_u32(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t d;
    asm("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

__device__ __forceinline__ __half2 u32_as_h2(uint32_t u) {
    return *reinterpret_cast<const __half2*>(&u);
}

__device__ __forceinline__ uint32_t h2_as_u32(__half2 h) {
    return *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ __half2 round_h2_to_e4m3_h2(__half2 h) {
    uint16_t fp8x2;
    const uint32_t hu = h2_as_u32(h);
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(fp8x2) : "r"(hu));
    uint32_t out_u;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(out_u) : "h"(fp8x2));
    return u32_as_h2(out_u);
}

__device__ __forceinline__ float fast_rcp_f32(float x) {
    float r;
    asm("rcp.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    r = fmaf(fmaf(-x, r, 1.0f), r, r);
    return r;
}

__device__ __forceinline__ float trellis_fast_sigmoid(float x) {
    const float e = __expf(-fabsf(x));
    const float r = fast_rcp_f32(1.0f + e);
    return (x >= 0.0f) ? r : (e * r);
}

__device__ __forceinline__ float trellis_fast_silu(float x) {
    return x * trellis_fast_sigmoid(x);
}

/* In-register 128-point normalized Sylvester FWHT across 1 warp (lane holds 4 contiguous elems). */
__device__ __forceinline__ void warp_had128(float (&v)[4], uint32_t lane) {
    const float a0 = v[0] + v[1];
    const float a1 = v[0] - v[1];
    const float a2 = v[2] + v[3];
    const float a3 = v[2] - v[3];
    v[0] = a0 + a2;
    v[1] = a1 + a3;
    v[2] = a0 - a2;
    v[3] = a1 - a3;
#pragma unroll
    for (uint32_t h = 1u; h < 32u; h <<= 1) {
        const bool hi = (lane & h) != 0u;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float p = __shfl_xor_sync(0xffffffffu, v[i], static_cast<int>(h));
            v[i] = hi ? (p - v[i]) : (v[i] + p);
        }
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[i] *= kInvSqrt128;
    }
}

/* ============================================================================
 * 12-Bit Pair-State Trellis Codebook Decoders -> Packed half2 MMA Registers
 * ============================================================================ */

template <uint32_t CB>
__device__ __forceinline__ uint32_t decode_pair_state_u32(uint32_t state) {
    if constexpr (CB == MOE_TRELLIS_CB_PMCGX_F16 || CB == MOE_TRELLIS_CB_PMCGX_E4M3) {
        const uint32_t x1 = lop3_and_xor(state * kPmcgxMul1, 0x8FFF8FFFu, 0x3B603B60u);
        const uint32_t x2 = lop3_and_xor(state * kPmcgxMul2, 0x8FFF8FFFu, 0x3B603B60u);
        const uint32_t x2_sw = __byte_perm(x2, x2, 0x1032u);
        __half2 h = __hadd2(u32_as_h2(x1), u32_as_h2(x2_sw));
        if constexpr (CB == MOE_TRELLIS_CB_PMCGX_E4M3) {
            h = round_h2_to_e4m3_h2(h);
        }
        return h2_as_u32(h);
    } else if constexpr (CB == MOE_TRELLIS_CB_PMUL1X_F16) {
        /* Exact integer (S - 510) in FP16; C_MUL1 is folded once into block scale! */
        const uint32_t x1 = state * kPmul1xMul1;
        const uint32_t x2 = state * kPmul1xMul2;
        const uint32_t p0 = __byte_perm(x1, x2, 0x7610u);
        const uint32_t p1 = __byte_perm(x1, x2, 0x5432u);
        const uint32_t h0 = dp4a_u32(p0, 0x01010101u, 0x6400u);
        const uint32_t h1 = dp4a_u32(p1, 0x01010101u, 0x6400u);
        const uint32_t h2_u = __byte_perm(h0, h1, 0x5410u);
        const __half2 h = __hsub2(u32_as_h2(h2_u), __float2half2_rn(1534.0f));
        return h2_as_u32(h);
    } else {
        static_assert(CB == MOE_TRELLIS_CB_PMUL1X_E4M3, "Invalid codebook id");
        const uint32_t x1 = state * kPmul1xMul1;
        const uint32_t x2 = state * kPmul1xMul2;
        const uint32_t p0 = __byte_perm(x1, x2, 0x7610u);
        const uint32_t p1 = __byte_perm(x1, x2, 0x5432u);
        const uint32_t h0 = dp4a_u32(p0, 0x01010101u, 0x6400u);
        const uint32_t h1 = dp4a_u32(p1, 0x01010101u, 0x6400u);
        const uint32_t h2_u = __byte_perm(h0, h1, 0x5410u);
        const __half2 c_h2 = u32_as_h2(0x1EEE1EEEu);
        const __half2 d_h2 = u32_as_h2(0xC931C931u);
        const __half2 h = round_h2_to_e4m3_h2(__hfma2(u32_as_h2(h2_u), c_h2, d_h2));
        return h2_as_u32(h);
    }
}

template <uint32_t CB>
__device__ __forceinline__ float codebook_post_scale() {
    if constexpr (CB == MOE_TRELLIS_CB_PMUL1X_F16) {
        return kCMul1;
    } else {
        return 1.0f;
    }
}

/* Decode lane's 4 pair-states (8 weights = 4 half2 MMA fragments b0..b3) from SMEM tile. */
template <uint32_t K2, uint32_t CB>
__device__ __forceinline__ void decode_tile_lane_h2(
    const uint32_t* __restrict__ sm_tile_base,
    uint32_t a,
    uint32_t a1,
    uint32_t b0_shift,
    uint32_t& b0,
    uint32_t& b1,
    uint32_t& b2,
    uint32_t& b3)
{
    const uint32_t w0 = sm_tile_base[a];
    const uint32_t w1 = sm_tile_base[a1];
    const uint32_t win = __funnelshift_l(w1, w0, b0_shift);
    const uint32_t s0 = win >> 20;
    const uint32_t s1 = (win >> (20u - K2)) & 0xFFFu;
    const uint32_t s2 = (win >> (20u - 2u * K2)) & 0xFFFu;
    const uint32_t s3 = (win >> (20u - 3u * K2)) & 0xFFFu;
    b0 = decode_pair_state_u32<CB>(s0);
    b1 = decode_pair_state_u32<CB>(s1);
    b2 = decode_pair_state_u32<CB>(s2);
    b3 = decode_pair_state_u32<CB>(s3);
}

/* Precompute per-lane ring word offsets (a, a1, b0_shift) ONCE outside the K-loop. */
template <uint32_t K2>
__device__ __forceinline__ void lane_ring_offsets(uint32_t lane, uint32_t& a, uint32_t& a1, uint32_t& b0_shift) {
    constexpr uint32_t kNW    = 4u * K2;      /* 16, 20, or 24 uint32s/tile */
    constexpr uint32_t kTotal = 32u * kNW;    /* 512, 640, or 768 bits/tile */
    int first = static_cast<int>(K2 * (4u * lane + 1u)) - 12;
    if (first < 0) first += static_cast<int>(kTotal);
    const uint32_t f_u = static_cast<uint32_t>(first);
    a        = f_u >> 5;
    a1       = (a + 1u == kNW) ? 0u : (a + 1u);
    b0_shift = f_u & 31u;
}

/* Coalesced 128-bit / 256-bit L2::evict_first prefetch of ONE K128 super-tile (8 tiles) into regs. */
template <uint32_t K2>
__device__ __forceinline__ void prefetch_k128_supertile_regs(
    const uint32_t* __restrict__ src_u32,
    uint32_t lane,
    uint64_t pol,
    uint4& r_lo,
    uint4& r_hi)
{
    const uint4* src_u4 = reinterpret_cast<const uint4*>(src_u32);
    if constexpr (K2 == 4u) {
        /* 8 tiles x 64B = 512B = 32 uint4 -> 1 x 128b load per lane */
        r_lo = ld_evict_first_u4(src_u4 + lane, pol);
    } else if constexpr (K2 == 5u) {
        /* 8 tiles x 80B = 640B = 40 uint4 = 20 x 256b -> 1 x 256b load on lanes 0..19 */
        if (lane < 20u) {
            ld_evict_first_256b_u8(src_u4 + (lane << 1), pol, r_lo, r_hi);
        }
    } else {
        static_assert(K2 == 6u, "K2 must be 4, 5, or 6");
        /* 8 tiles x 96B = 768B = 48 uint4 = 24 x 256b -> 1 x 256b load on lanes 0..23 */
        if (lane < 24u) {
            ld_evict_first_256b_u8(src_u4 + (lane << 1), pol, r_lo, r_hi);
        }
    }
}

template <uint32_t K2>
__device__ __forceinline__ void commit_k128_supertile_smem(
    uint32_t* __restrict__ sm_u32,
    uint32_t lane,
    const uint4& r_lo,
    const uint4& r_hi)
{
    __syncwarp();
    uint4* sm_u4 = reinterpret_cast<uint4*>(sm_u32);
    if constexpr (K2 == 4u) {
        sm_u4[lane] = r_lo;
    } else if constexpr (K2 == 5u) {
        if (lane < 20u) {
            sm_u4[(lane << 1) + 0u] = r_lo;
            sm_u4[(lane << 1) + 1u] = r_hi;
        }
    } else {
        if (lane < 24u) {
            sm_u4[(lane << 1) + 0u] = r_lo;
            sm_u4[(lane << 1) + 1u] = r_hi;
        }
    }
    __syncwarp();
}

__device__ __forceinline__ float h2_dot_f32(uint32_t w_u32, float2 xf, float acc) {
    const float2 wf = __half22float2(u32_as_h2(w_u32));
    acc = fmaf(wf.x, xf.x, acc);
    acc = fmaf(wf.y, xf.y, acc);
    return acc;
}

__device__ __forceinline__ float warp4_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

/* ============================================================================
 * Kernel 1: Shared Per-Layer Hidden-Side H128 Rotation (F32 -> FP16)
 * ============================================================================ */

__global__ void __launch_bounds__(128) had128_sign_f32_to_f16_kernel(
    __half* __restrict__ x_rot_f16,
    const float* __restrict__ x_f32,
    uint32_t total_blocks,
    uint32_t H,
    uint32_t sign_seed)
{
    const uint32_t warp_id = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (warp_id >= total_blocks) return;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t nb   = H >> 7;
    const uint32_t tok  = warp_id / nb;
    const uint32_t blk  = warp_id - tok * nb;
    const uint32_t h0   = blk * 128u + lane * 4u;
    const uint64_t off  = static_cast<uint64_t>(tok) * H + h0;

    const float4 xv = reinterpret_cast<const float4*>(x_f32 + off)[0];
    float v[4];
    v[0] = xv.x * trellis_rht_sign(h0 + 0u, sign_seed);
    v[1] = xv.y * trellis_rht_sign(h0 + 1u, sign_seed);
    v[2] = xv.z * trellis_rht_sign(h0 + 2u, sign_seed);
    v[3] = xv.w * trellis_rht_sign(h0 + 3u, sign_seed);

    warp_had128(v, lane);

    uint2 out_h2;
    out_h2.x = h2_as_u32(__floats2half2_rn(v[0], v[1]));
    out_h2.y = h2_as_u32(__floats2half2_rn(v[2], v[3]));
    reinterpret_cast<uint2*>(x_rot_f16 + off)[0] = out_h2;
}

/* ============================================================================
 * Kernel 2: Active-Expert CSR Packing (Single-CTA, T*NS <= 1024, NE <= 256)
 * ============================================================================ */

__global__ void __launch_bounds__(256) moe_trellis_pack_active_experts_kernel(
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
    s_cur[tid] = 0u;
    __syncthreads();

    for (uint32_t idx = tid; idx < total_slots; idx += 256u) {
        const uint32_t e = static_cast<uint32_t>(selected[idx]);
        if (e < NE) atomicAdd(&s_cnt[e], 1u);
    }
    __syncthreads();

    const uint32_t c0  = (tid < NE) ? s_cnt[tid] : 0u;
    if (total_slots < 256u) {
        const uint32_t nz0 = (c0 > 0u) ? 1u : 0u;
        uint32_t sc  = c0;
        uint32_t snz = nz0;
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
    } else {
        /* Stage 3C LPT (Longest-Processing-Time-First) 4-bucket hot-expert scheduling for T >= 32:
         * Schedules hot experts (cnt>=33, 17..32, 9..16) in Wave 0 so cold experts fill tail waves! */
        const uint32_t my_bkt = (c0 >= 33u) ? 0u : ((c0 >= 17u) ? 1u : ((c0 >= 9u) ? 2u : ((c0 > 0u) ? 3u : 4u)));
        uint32_t run_c  = 0u;
        uint32_t run_nz = 0u;
#pragma unroll
        for (uint32_t bkt = 0u; bkt < 4u; ++bkt) {
            const bool     hit = (my_bkt == bkt);
            const uint32_t cb  = hit ? c0 : 0u;
            const uint32_t nzb = hit ? 1u : 0u;
            uint32_t sc  = cb;
            uint32_t snz = nzb;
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
            const uint32_t excl_c  = run_c  + base_c  + sc  - cb;
            const uint32_t excl_nz = run_nz + base_nz + snz - nzb;
            if (hit) {
                active_exp[excl_nz] = static_cast<int32_t>(tid);
                active_off[excl_nz] = excl_c;
                s_off[tid]          = excl_c;
            }
            run_c  += s_wcnt[7];
            run_nz += s_wnz[7];
            __syncthreads();
        }
        if (tid == 0u) {
            active_off[run_nz] = run_c;
            n_active_out[0]    = run_nz;
        }
        __syncthreads();
    }

    for (uint32_t idx = tid; idx < total_slots; idx += 256u) {
        const uint32_t e = static_cast<uint32_t>(selected[idx]);
        if (e < NE) {
            const uint32_t pos = s_off[e] + atomicAdd(&s_cur[e], 1u);
            active_flats[pos] = idx;
        }
    }
}

/* ============================================================================
 * Kernel 3: Direct T=1 16x16 Trellis Gate/Up -> d_gu_rot [NS, 2, I]
 * ============================================================================
 * Grid = (I / 16 = 32, NS), Block = 128 (4 warps split K=2048 into 4x4 K128 blocks).
 * 256 CTAs for NS=8 (5.33 CTAs/SM on GB10) with software-pipelined Gate/Up
 * 256-bit L2::evict_first K128 super-tile streaming!
 */
template <uint32_t K2, uint32_t CB>
__global__ void __launch_bounds__(128, 6) moe_trellis_gate_up_t1_kernel(
    float* __restrict__ gu_rot,
    const __half* __restrict__ x_rot_f16,
    const int32_t* __restrict__ selected,
    const uint32_t* __restrict__ g_tiles,
    const __half* __restrict__ g_su_block,
    const uint32_t* __restrict__ u_tiles,
    const __half* __restrict__ u_su_block,
    uint32_t NS,
    uint32_t I)
{
    constexpr uint32_t kNW        = 4u * K2;      /* uint32s per tile */
    constexpr uint32_t kK128Words = 8u * kNW;     /* uint32s per K128 super-tile */
    constexpr uint32_t kRowWords  = 16u * kK128Words; /* uint32s per n16 row (K=2048) */

    const uint32_t slot = blockIdx.y;
    if (slot >= NS) return;
    const int32_t e_s = selected[slot];
    if (e_s < 0) return;
    const uint32_t e   = static_cast<uint32_t>(e_s);
    const uint32_t n16 = blockIdx.x;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t grp  = lane >> 2;
    const uint32_t tid4 = lane & 3u;

    const uint64_t row_off = (static_cast<uint64_t>(e) * (I >> 4) + n16) * kRowWords;
    const uint32_t* g_row  = g_tiles + row_off;
    const uint32_t* u_row  = u_tiles + row_off;
    const __half*   g_su   = g_su_block + static_cast<uint64_t>(e) * kHBlocks128;
    const __half*   u_su   = u_su_block + static_cast<uint64_t>(e) * kHBlocks128;
    const uint64_t  pol    = l2_evict_first_policy();

    __shared__ uint32_t sm_x_h2[1024];              /* 2048 FP16s = 4096 B */
    __shared__ uint32_t sm_tile[4][kK128Words];     /* 2048..3072 B */
    __shared__ float    sm_red[4][32];              /* 512 B */

    /* Prefetch first Gate K128 super-tile BEFORE SMEM activation load */
    uint4 p_lo{}, p_hi{};
    prefetch_k128_supertile_regs<K2>(g_row + static_cast<uint64_t>(warp) * kK128Words, lane, pol, p_lo, p_hi);

    {
        const uint4* src = reinterpret_cast<const uint4*>(x_rot_f16);
        uint4* dst = reinterpret_cast<uint4*>(sm_x_h2);
        dst[tid]        = src[tid];
        dst[tid + 128u] = src[tid + 128u];
    }
    __syncthreads();

    uint32_t a, a1, b0_shift;
    lane_ring_offsets<K2>(lane, a, a1, b0_shift);

    float g_tot0 = 0.0f, g_tot1 = 0.0f;
    float u_tot0 = 0.0f, u_tot1 = 0.0f;
    const float cb_sc = codebook_post_scale<CB>();
    uint32_t* sm_w = sm_tile[warp];

#pragma unroll 1
    for (uint32_t step = 0u; step < 4u; ++step) {
        const uint32_t blk = warp + step * 4u;
        const uint32_t* sm_x_blk = sm_x_h2 + blk * 64u;

        commit_k128_supertile_smem<K2>(sm_w, lane, p_lo, p_hi);
        prefetch_k128_supertile_regs<K2>(u_row + static_cast<uint64_t>(blk) * kK128Words, lane, pol, p_lo, p_hi);

        float ga0 = 0.0f, ga1 = 0.0f;
#pragma unroll
        for (uint32_t ti = 0u; ti < 8u; ++ti) {
            uint32_t b0, b1, b2, b3;
            decode_tile_lane_h2<K2, CB>(sm_w + ti * kNW, a, a1, b0_shift, b0, b1, b2, b3);
            const float2 x_lo = __half22float2(u32_as_h2(sm_x_blk[ti * 8u + tid4]));
            const float2 x_hi = __half22float2(u32_as_h2(sm_x_blk[ti * 8u + 4u + tid4]));
            ga0 = h2_dot_f32(b0, x_lo, ga0);
            ga0 = h2_dot_f32(b1, x_hi, ga0);
            ga1 = h2_dot_f32(b2, x_lo, ga1);
            ga1 = h2_dot_f32(b3, x_hi, ga1);
        }
        const float gs = __half2float(g_su[blk]) * cb_sc;
        g_tot0 = fmaf(ga0, gs, g_tot0);
        g_tot1 = fmaf(ga1, gs, g_tot1);

        commit_k128_supertile_smem<K2>(sm_w, lane, p_lo, p_hi);
        if (step + 1u < 4u) {
            prefetch_k128_supertile_regs<K2>(g_row + static_cast<uint64_t>(blk + 4u) * kK128Words, lane, pol, p_lo, p_hi);
        }

        float ua0 = 0.0f, ua1 = 0.0f;
#pragma unroll
        for (uint32_t ti = 0u; ti < 8u; ++ti) {
            uint32_t b0, b1, b2, b3;
            decode_tile_lane_h2<K2, CB>(sm_w + ti * kNW, a, a1, b0_shift, b0, b1, b2, b3);
            const float2 x_lo = __half22float2(u32_as_h2(sm_x_blk[ti * 8u + tid4]));
            const float2 x_hi = __half22float2(u32_as_h2(sm_x_blk[ti * 8u + 4u + tid4]));
            ua0 = h2_dot_f32(b0, x_lo, ua0);
            ua0 = h2_dot_f32(b1, x_hi, ua0);
            ua1 = h2_dot_f32(b2, x_lo, ua1);
            ua1 = h2_dot_f32(b3, x_hi, ua1);
        }
        const float us = __half2float(u_su[blk]) * cb_sc;
        u_tot0 = fmaf(ua0, us, u_tot0);
        u_tot1 = fmaf(ua1, us, u_tot1);
    }

    g_tot0 = warp4_sum(g_tot0);
    g_tot1 = warp4_sum(g_tot1);
    u_tot0 = warp4_sum(u_tot0);
    u_tot1 = warp4_sum(u_tot1);

    if (tid4 == 0u) {
        sm_red[warp][grp]       = g_tot0;
        sm_red[warp][grp + 8u]  = g_tot1;
        sm_red[warp][grp + 16u] = u_tot0;
        sm_red[warp][grp + 24u] = u_tot1;
    }
    __syncthreads();

    if (tid < 32u) {
        const float sum = sm_red[0][tid] + sm_red[1][tid] + sm_red[2][tid] + sm_red[3][tid];
        const uint32_t is_up = tid >> 4;
        const uint32_t r     = n16 * 16u + (tid & 15u);
        gu_rot[(static_cast<uint64_t>(slot) * 2u + is_up) * I + r] = sum;
    }
}

/* ============================================================================
 * Kernel 4: Batched T=1..64 16x16 Trellis Gate/Up -> d_gu_rot [T*NS, 2, I]
 * ============================================================================
 * Grid = (I / 64 = 8, max_active) (or I / 32 = 16 for small T), Block = 128 (4 warps).
 *   - N_PER_CTA = 64 (4 warps x 1 n16/warp) when SMALL_T=false (T >= 3):
 *       All 4 warps share ONE 4.35 KB K128 activation staging tile across 64 Gate + 64 Up rows!
 *   - N_PER_CTA = 32 (2 warp pairs x 1 n16/pair) when SMALL_T=true (T <= 2):
 *       2x more CTAs (16 x U) for 100% SM saturation at small T!
 *   - cnt == 1 / cnt == 2: SIMT FP32 FMA path.
 *   - cnt >= 3: SM121 mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 Tensor Core
 *               in M_CHUNK = 16 batches (zero weight reloads for cnt <= 16!).
 */
template <uint32_t K2, uint32_t CB, uint32_t WARPS_PER_CTA, bool ENABLE_M32 = false>
__global__ void __launch_bounds__(WARPS_PER_CTA * 32u, WARPS_PER_CTA == 2u ? 8 : (ENABLE_M32 ? 4 : 6)) moe_trellis_gate_up_batch_kernel(
    float* __restrict__ gu_rot,
    const __half* __restrict__ x_rot_f16,
    const int32_t* __restrict__ active_exp,
    const uint32_t* __restrict__ active_off,
    const uint32_t* __restrict__ active_flats,
    const uint32_t* __restrict__ n_active,
    const uint32_t* __restrict__ g_tiles,
    const __half* __restrict__ g_su_block,
    const uint32_t* __restrict__ u_tiles,
    const __half* __restrict__ u_su_block,
    uint32_t NS,
    uint32_t I)
{
    constexpr uint32_t kThreads   = WARPS_PER_CTA * 32u;
    constexpr uint32_t kNW        = 4u * K2;
    constexpr uint32_t kK128Words = 8u * kNW;
    constexpr uint32_t kRowWords  = 16u * kK128Words;

    const uint32_t u = blockIdx.y;
    if (u >= n_active[0]) return;
    const uint32_t beg = active_off[u];
    const uint32_t end = active_off[u + 1u];
    const uint32_t cnt = end - beg;
    if (cnt == 0u) return;

    const int32_t e_s = active_exp[u];
    if (e_s < 0) return;
    const uint32_t e = static_cast<uint32_t>(e_s);

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t grp  = lane >> 2;
    const uint32_t tid4 = lane & 3u;

    const uint32_t n16 = blockIdx.x * WARPS_PER_CTA + warp;
    if (n16 * 16u >= I) return;

    const uint64_t row_off = (static_cast<uint64_t>(e) * (I >> 4) + n16) * kRowWords;
    const uint32_t* g_row  = g_tiles + row_off;
    const uint32_t* u_row  = u_tiles + row_off;
    const __half*   g_su   = g_su_block + static_cast<uint64_t>(e) * kHBlocks128;
    const __half*   u_su   = u_su_block + static_cast<uint64_t>(e) * kHBlocks128;
    const uint64_t  pol    = l2_evict_first_policy();
    const float     cb_sc  = codebook_post_scale<CB>();

    __shared__ uint32_t sm_x[2][16][kSmXStride128H2]; /* 8.7 KiB: double-buf 16r OR single-buf 32r when ENABLE_M32! */
    __shared__ uint32_t sm_tile[WARPS_PER_CTA][kK128Words];
    __shared__ uint32_t sm_flat[ENABLE_M32 ? 32 : 16];
    __shared__ uint32_t sm_tok[ENABLE_M32 ? 32 : 16];

    uint32_t a, a1, b0_shift;
    lane_ring_offsets<K2>(lane, a, a1, b0_shift);
    uint32_t* sm_w = sm_tile[warp];

    /* Track 42A: Unified compact TC path for cnt <= 8u (1 barrier for cnt<=2, 2 for cnt<=4, 4 for cnt<=8)!
     * Collapsing cnt==1,2,3..4,5..8 into ONE compact loop keeps REG <= 80 -> 6 CTAs/SM (24 warps/SM) with 0 spills! */
    if (cnt <= 8u) {
        if (tid < cnt) {
            const uint32_t flat = active_flats[beg + tid];
            sm_flat[tid] = flat;
            sm_tok[tid]  = (NS == 8u) ? (flat >> 3) : ((NS == 12u) ? (flat / 12u) : (flat / NS));
        }
        __syncthreads();

        float gt0 = 0.0f, gt1 = 0.0f, gt4 = 0.0f, gt5 = 0.0f;
        float ut0 = 0.0f, ut1 = 0.0f, ut4 = 0.0f, ut5 = 0.0f;
        const bool valid_m = (grp < cnt);

        uint4 p_lo{}, p_hi{};
        prefetch_k128_supertile_regs<K2>(g_row, lane, pol, p_lo, p_hi);

        const uint32_t blks_per_chunk = (cnt <= 2u) ? 16u : ((cnt <= 4u) ? 8u : 4u);
        const uint32_t n_chunks       = (cnt <= 2u) ? 1u  : ((cnt <= 4u) ? 2u : 4u);
        const uint32_t slot_stride    = (cnt <= 2u) ? 2u  : ((cnt <= 4u) ? 4u : 8u);
        const uint32_t u4_per_tok     = blks_per_chunk * 16u; /* 256, 128, or 64 uint4s */
        const uint32_t total_u4       = cnt * u4_per_tok;

#pragma unroll 1
        for (uint32_t chunk = 0u; chunk < n_chunks; ++chunk) {
            const uint32_t blk_base = chunk * blks_per_chunk;
            for (uint32_t idx = tid; idx < total_u4; idx += kThreads) {
                uint32_t m, c;
                if (cnt <= 2u) {
                    m = idx >> 8; c = idx & 255u;
                } else if (cnt <= 4u) {
                    m = idx >> 7; c = idx & 127u;
                } else {
                    m = idx >> 6; c = idx & 63u;
                }
                const uint32_t lb   = c >> 4;
                const uint32_t c4   = c & 15u;
                const uint32_t row  = lb * slot_stride + m;
                const uint4*   src  = reinterpret_cast<const uint4*>(
                    x_rot_f16 + static_cast<uint64_t>(sm_tok[m]) * kFixedH + (blk_base + lb) * 128u);
                reinterpret_cast<uint4*>(sm_x[row >> 4][row & 15u])[c4] = src[c4];
            }
            __syncthreads();

#pragma unroll 1
            for (uint32_t lb = 0u; lb < blks_per_chunk; ++lb) {
                const uint32_t blk = blk_base + lb;
                const uint32_t row = lb * slot_stride + grp;
                const uint32_t* xb = valid_m ? sm_x[row >> 4][row & 15u] : sm_x[0][0];

                commit_k128_supertile_smem<K2>(sm_w, lane, p_lo, p_hi);
                prefetch_k128_supertile_regs<K2>(u_row + static_cast<uint64_t>(blk) * kK128Words, lane, pol, p_lo, p_hi);

                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                float d4 = 0.0f, d5 = 0.0f, d6 = 0.0f, d7 = 0.0f;
#pragma unroll
                for (uint32_t ti = 0u; ti < 8u; ++ti) {
                    uint32_t b0, b1, b2, b3;
                    decode_tile_lane_h2<K2, CB>(sm_w + ti * kNW, a, a1, b0_shift, b0, b1, b2, b3);
                    const uint32_t k_off = ti * 8u + tid4;
                    const uint32_t a0 = valid_m ? xb[k_off] : 0u;
                    const uint32_t a2 = valid_m ? xb[k_off + 4u] : 0u;
                    mma_m16n8k16_f16_f32(d0, d1, d2, d3, a0, 0u, a2, 0u, b0, b1);
                    mma_m16n8k16_f16_f32(d4, d5, d6, d7, a0, 0u, a2, 0u, b2, b3);
                }
                const float gs = __half2float(g_su[blk]) * cb_sc;
                gt0 = fmaf(d0, gs, gt0); gt1 = fmaf(d1, gs, gt1);
                gt4 = fmaf(d4, gs, gt4); gt5 = fmaf(d5, gs, gt5);

                commit_k128_supertile_smem<K2>(sm_w, lane, p_lo, p_hi);
                if (blk + 1u < kHBlocks128) {
                    prefetch_k128_supertile_regs<K2>(g_row + static_cast<uint64_t>(blk + 1u) * kK128Words, lane, pol, p_lo, p_hi);
                }

                d0 = 0.0f; d1 = 0.0f; d2 = 0.0f; d3 = 0.0f;
                d4 = 0.0f; d5 = 0.0f; d6 = 0.0f; d7 = 0.0f;
#pragma unroll
                for (uint32_t ti = 0u; ti < 8u; ++ti) {
                    uint32_t b0, b1, b2, b3;
                    decode_tile_lane_h2<K2, CB>(sm_w + ti * kNW, a, a1, b0_shift, b0, b1, b2, b3);
                    const uint32_t k_off = ti * 8u + tid4;
                    const uint32_t a0 = valid_m ? xb[k_off] : 0u;
                    const uint32_t a2 = valid_m ? xb[k_off + 4u] : 0u;
                    mma_m16n8k16_f16_f32(d0, d1, d2, d3, a0, 0u, a2, 0u, b0, b1);
                    mma_m16n8k16_f16_f32(d4, d5, d6, d7, a0, 0u, a2, 0u, b2, b3);
                }
                const float us = __half2float(u_su[blk]) * cb_sc;
                ut0 = fmaf(d0, us, ut0); ut1 = fmaf(d1, us, ut1);
                ut4 = fmaf(d4, us, ut4); ut5 = fmaf(d5, us, ut5);
            }
            if (chunk + 1u < n_chunks) __syncthreads();
        }

        const uint32_t r_base = n16 * 16u + tid4 * 2u;
        if (valid_m) {
            const uint64_t f0 = sm_flat[grp];
            gu_rot[(f0 * 2u + 0u) * I + r_base + 0u] = gt0;
            gu_rot[(f0 * 2u + 0u) * I + r_base + 1u] = gt1;
            gu_rot[(f0 * 2u + 0u) * I + r_base + 8u] = gt4;
            gu_rot[(f0 * 2u + 0u) * I + r_base + 9u] = gt5;
            gu_rot[(f0 * 2u + 1u) * I + r_base + 0u] = ut0;
            gu_rot[(f0 * 2u + 1u) * I + r_base + 1u] = ut1;
            gu_rot[(f0 * 2u + 1u) * I + r_base + 8u] = ut4;
            gu_rot[(f0 * 2u + 1u) * I + r_base + 9u] = ut5;
        }
        return;
    }

    /* Stage 3C C16/C32 Hot-Expert M_CHUNK=32 path (cnt > 16, T >= 32 ONLY -> 2x fewer weight loads & decodes!):
     * Reuses the EXACT same 8.7 KiB sm_x[2][16] buffer as 32 single-buffered rows (0 extra SMEM!). */
    if constexpr (ENABLE_M32) {
        if (cnt > 16u) {
#pragma unroll 1
            for (uint32_t base = 0u; base < cnt; base += 32u) {
                const uint32_t m_cur = ((cnt - base) < 32u) ? (cnt - base) : 32u;
                if (tid < m_cur) {
                    const uint32_t flat = active_flats[beg + base + tid];
                    sm_flat[tid] = flat;
                    sm_tok[tid]  = (NS == 8u) ? (flat >> 3) : ((NS == 12u) ? (flat / 12u) : (flat / NS));
                }
                __syncthreads();

                float gt0 = 0.0f, gt1 = 0.0f, gt2 = 0.0f, gt3 = 0.0f;
                float gt4 = 0.0f, gt5 = 0.0f, gt6 = 0.0f, gt7 = 0.0f;
                float gt8 = 0.0f, gt9 = 0.0f, gt10 = 0.0f, gt11 = 0.0f;
                float gt12 = 0.0f, gt13 = 0.0f, gt14 = 0.0f, gt15 = 0.0f;
                float ut0 = 0.0f, ut1 = 0.0f, ut2 = 0.0f, ut3 = 0.0f;
                float ut4 = 0.0f, ut5 = 0.0f, ut6 = 0.0f, ut7 = 0.0f;
                float ut8 = 0.0f, ut9 = 0.0f, ut10 = 0.0f, ut11 = 0.0f;
                float ut12 = 0.0f, ut13 = 0.0f, ut14 = 0.0f, ut15 = 0.0f;

                const bool has_hi16 = (m_cur > 16u);
                uint4 p_lo{}, p_hi{};
                prefetch_k128_supertile_regs<K2>(g_row, lane, pol, p_lo, p_hi);

                /* Zero unused rows [m_cur..31] ONCE before the K128 loop! */
                for (uint32_t idx = tid; idx < 32u * 16u; idx += kThreads) {
                    const uint32_t m = idx >> 4;
                    if (m >= m_cur) {
                        reinterpret_cast<uint4*>(sm_x[m >> 4][m & 15u])[idx & 15u] = make_uint4(0u, 0u, 0u, 0u);
                    }
                }

#pragma unroll 1
                for (uint32_t blk = 0u; blk < kHBlocks128; ++blk) {
                    for (uint32_t idx = tid; idx < m_cur * 16u; idx += kThreads) {
                        const uint32_t m = idx >> 4;
                        const uint32_t c = idx & 15u;
                        const uint4* src = reinterpret_cast<const uint4*>(
                            x_rot_f16 + static_cast<uint64_t>(sm_tok[m]) * kFixedH + blk * 128u);
                        reinterpret_cast<uint4*>(sm_x[m >> 4][m & 15u])[c] = src[c];
                    }
                    __syncthreads();

                    /* Gate K128 block: decode trellis tiles ONCE, reuse across M=0..15 AND M=16..31! */
                    commit_k128_supertile_smem<K2>(sm_w, lane, p_lo, p_hi);
                    prefetch_k128_supertile_regs<K2>(u_row + static_cast<uint64_t>(blk) * kK128Words, lane, pol, p_lo, p_hi);

                    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                    float d4 = 0.0f, d5 = 0.0f, d6 = 0.0f, d7 = 0.0f;
                    float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;
                    float e4 = 0.0f, e5 = 0.0f, e6 = 0.0f, e7 = 0.0f;
#pragma unroll
                    for (uint32_t ti = 0u; ti < 8u; ++ti) {
                        uint32_t b0, b1, b2, b3;
                        decode_tile_lane_h2<K2, CB>(sm_w + ti * kNW, a, a1, b0_shift, b0, b1, b2, b3);
                        const uint32_t k_off = ti * 8u + tid4;
                        {
                            const uint32_t a0   = sm_x[0][grp][k_off];
                            const uint32_t a1_r = sm_x[0][grp + 8u][k_off];
                            const uint32_t a2   = sm_x[0][grp][k_off + 4u];
                            const uint32_t a3   = sm_x[0][grp + 8u][k_off + 4u];
                            mma_m16n8k16_f16_f32(d0, d1, d2, d3, a0, a1_r, a2, a3, b0, b1);
                            mma_m16n8k16_f16_f32(d4, d5, d6, d7, a0, a1_r, a2, a3, b2, b3);
                        }
                        if (has_hi16) {
                            const uint32_t a0   = sm_x[1][grp][k_off];
                            const uint32_t a1_r = sm_x[1][grp + 8u][k_off];
                            const uint32_t a2   = sm_x[1][grp][k_off + 4u];
                            const uint32_t a3   = sm_x[1][grp + 8u][k_off + 4u];
                            mma_m16n8k16_f16_f32(e0, e1, e2, e3, a0, a1_r, a2, a3, b0, b1);
                            mma_m16n8k16_f16_f32(e4, e5, e6, e7, a0, a1_r, a2, a3, b2, b3);
                        }
                    }
                    const float gs = __half2float(g_su[blk]) * cb_sc;
                    gt0  = fmaf(d0, gs, gt0);  gt1  = fmaf(d1, gs, gt1);  gt2  = fmaf(d2, gs, gt2);  gt3  = fmaf(d3, gs, gt3);
                    gt4  = fmaf(d4, gs, gt4);  gt5  = fmaf(d5, gs, gt5);  gt6  = fmaf(d6, gs, gt6);  gt7  = fmaf(d7, gs, gt7);
                    if (has_hi16) {
                        gt8  = fmaf(e0, gs, gt8);  gt9  = fmaf(e1, gs, gt9);  gt10 = fmaf(e2, gs, gt10); gt11 = fmaf(e3, gs, gt11);
                        gt12 = fmaf(e4, gs, gt12); gt13 = fmaf(e5, gs, gt13); gt14 = fmaf(e6, gs, gt14); gt15 = fmaf(e7, gs, gt15);
                    }

                    /* Up K128 block: decode trellis tiles ONCE, reuse across M=0..15 AND M=16..31! */
                    commit_k128_supertile_smem<K2>(sm_w, lane, p_lo, p_hi);
                    if (blk + 1u < kHBlocks128) {
                        prefetch_k128_supertile_regs<K2>(g_row + static_cast<uint64_t>(blk + 1u) * kK128Words, lane, pol, p_lo, p_hi);
                    }

                    d0 = 0.0f; d1 = 0.0f; d2 = 0.0f; d3 = 0.0f;
                    d4 = 0.0f; d5 = 0.0f; d6 = 0.0f; d7 = 0.0f;
                    e0 = 0.0f; e1 = 0.0f; e2 = 0.0f; e3 = 0.0f;
                    e4 = 0.0f; e5 = 0.0f; e6 = 0.0f; e7 = 0.0f;
#pragma unroll
                    for (uint32_t ti = 0u; ti < 8u; ++ti) {
                        uint32_t b0, b1, b2, b3;
                        decode_tile_lane_h2<K2, CB>(sm_w + ti * kNW, a, a1, b0_shift, b0, b1, b2, b3);
                        const uint32_t k_off = ti * 8u + tid4;
                        {
                            const uint32_t a0   = sm_x[0][grp][k_off];
                            const uint32_t a1_r = sm_x[0][grp + 8u][k_off];
                            const uint32_t a2   = sm_x[0][grp][k_off + 4u];
                            const uint32_t a3   = sm_x[0][grp + 8u][k_off + 4u];
                            mma_m16n8k16_f16_f32(d0, d1, d2, d3, a0, a1_r, a2, a3, b0, b1);
                            mma_m16n8k16_f16_f32(d4, d5, d6, d7, a0, a1_r, a2, a3, b2, b3);
                        }
                        if (has_hi16) {
                            const uint32_t a0   = sm_x[1][grp][k_off];
                            const uint32_t a1_r = sm_x[1][grp + 8u][k_off];
                            const uint32_t a2   = sm_x[1][grp][k_off + 4u];
                            const uint32_t a3   = sm_x[1][grp + 8u][k_off + 4u];
                            mma_m16n8k16_f16_f32(e0, e1, e2, e3, a0, a1_r, a2, a3, b0, b1);
                            mma_m16n8k16_f16_f32(e4, e5, e6, e7, a0, a1_r, a2, a3, b2, b3);
                        }
                    }
                    const float us = __half2float(u_su[blk]) * cb_sc;
                    ut0  = fmaf(d0, us, ut0);  ut1  = fmaf(d1, us, ut1);  ut2  = fmaf(d2, us, ut2);  ut3  = fmaf(d3, us, ut3);
                    ut4  = fmaf(d4, us, ut4);  ut5  = fmaf(d5, us, ut5);  ut6  = fmaf(d6, us, ut6);  ut7  = fmaf(d7, us, ut7);
                    if (has_hi16) {
                        ut8  = fmaf(e0, us, ut8);  ut9  = fmaf(e1, us, ut9);  ut10 = fmaf(e2, us, ut10); ut11 = fmaf(e3, us, ut11);
                        ut12 = fmaf(e4, us, ut12); ut13 = fmaf(e5, us, ut13); ut14 = fmaf(e6, us, ut14); ut15 = fmaf(e7, us, ut15);
                    }
                    if (blk + 1u < kHBlocks128) __syncthreads();
                }

                const uint32_t r_base = n16 * 16u + tid4 * 2u;
                auto store_row = [&](uint32_t mi, float g0, float g1, float g4, float g5,
                                     float u0, float u1, float u4, float u5) __attribute__((always_inline)) {
                    if (mi < m_cur) {
                        const uint64_t fl = sm_flat[mi];
                        gu_rot[(fl * 2u + 0u) * I + r_base + 0u] = g0;
                        gu_rot[(fl * 2u + 0u) * I + r_base + 1u] = g1;
                        gu_rot[(fl * 2u + 0u) * I + r_base + 8u] = g4;
                        gu_rot[(fl * 2u + 0u) * I + r_base + 9u] = g5;
                        gu_rot[(fl * 2u + 1u) * I + r_base + 0u] = u0;
                        gu_rot[(fl * 2u + 1u) * I + r_base + 1u] = u1;
                        gu_rot[(fl * 2u + 1u) * I + r_base + 8u] = u4;
                        gu_rot[(fl * 2u + 1u) * I + r_base + 9u] = u5;
                    }
                };
                store_row(grp,       gt0,  gt1,  gt4,  gt5,  ut0,  ut1,  ut4,  ut5);
                store_row(grp + 8u,  gt2,  gt3,  gt6,  gt7,  ut2,  ut3,  ut6,  ut7);
                if (has_hi16) {
                    store_row(grp + 16u, gt8,  gt9,  gt12, gt13, ut8,  ut9,  ut12, ut13);
                    store_row(grp + 24u, gt10, gt11, gt14, gt15, ut10, ut11, ut14, ut15);
                }
                if (base + 32u < cnt) __syncthreads();
            }
            return;
        }
    }

    /* cnt >= 9: Double-Buffered SM121 FP16->FP32 Tensor Core (1 barrier/block instead of 2!) */
#pragma unroll 1
    for (uint32_t base = 0u; base < cnt; base += 16u) {
        const uint32_t m_cur = ((cnt - base) < 16u) ? (cnt - base) : 16u;
        if (tid < m_cur) {
            const uint32_t flat = active_flats[beg + base + tid];
            sm_flat[tid] = flat;
            sm_tok[tid]  = (NS == 8u) ? (flat >> 3) : ((NS == 12u) ? (flat / 12u) : (flat / NS));
        }
        __syncthreads();

        float gt0 = 0.0f, gt1 = 0.0f, gt2 = 0.0f, gt3 = 0.0f;
        float gt4 = 0.0f, gt5 = 0.0f, gt6 = 0.0f, gt7 = 0.0f;
        float ut0 = 0.0f, ut1 = 0.0f, ut2 = 0.0f, ut3 = 0.0f;
        float ut4 = 0.0f, ut5 = 0.0f, ut6 = 0.0f, ut7 = 0.0f;

        uint4 p_lo{}, p_hi{};
        prefetch_k128_supertile_regs<K2>(g_row, lane, pol, p_lo, p_hi);

        /* Zero unused rows [m_cur..15] in BOTH buffers ONCE before the K128 loop! */
        for (uint32_t idx = tid; idx < 16u * 16u; idx += kThreads) {
            const uint32_t m = idx >> 4;
            if (m >= m_cur) {
                reinterpret_cast<uint4*>(sm_x[0][m])[idx & 15u] = make_uint4(0u, 0u, 0u, 0u);
                reinterpret_cast<uint4*>(sm_x[1][m])[idx & 15u] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        /* Preload blk=0 into sm_x[0] */
        for (uint32_t idx = tid; idx < m_cur * 16u; idx += kThreads) {
            const uint32_t m = idx >> 4;
            const uint32_t c = idx & 15u;
            const uint4* src = reinterpret_cast<const uint4*>(
                x_rot_f16 + static_cast<uint64_t>(sm_tok[m]) * kFixedH);
            reinterpret_cast<uint4*>(sm_x[0][m])[c] = src[c];
        }
        __syncthreads();

#pragma unroll 1
        for (uint32_t blk = 0u; blk < kHBlocks128; ++blk) {
            const uint32_t cur = blk & 1u;
            const uint32_t nxt = cur ^ 1u;

            /* Gate K128 block */
            commit_k128_supertile_smem<K2>(sm_w, lane, p_lo, p_hi);
            prefetch_k128_supertile_regs<K2>(u_row + static_cast<uint64_t>(blk) * kK128Words, lane, pol, p_lo, p_hi);

            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            float d4 = 0.0f, d5 = 0.0f, d6 = 0.0f, d7 = 0.0f;
#pragma unroll
            for (uint32_t ti = 0u; ti < 8u; ++ti) {
                uint32_t b0, b1, b2, b3;
                decode_tile_lane_h2<K2, CB>(sm_w + ti * kNW, a, a1, b0_shift, b0, b1, b2, b3);
                const uint32_t k_off = ti * 8u + tid4;
                const uint32_t a0   = sm_x[cur][grp][k_off];
                const uint32_t a1_r = sm_x[cur][grp + 8u][k_off];
                const uint32_t a2   = sm_x[cur][grp][k_off + 4u];
                const uint32_t a3   = sm_x[cur][grp + 8u][k_off + 4u];
                mma_m16n8k16_f16_f32(d0, d1, d2, d3, a0, a1_r, a2, a3, b0, b1);
                mma_m16n8k16_f16_f32(d4, d5, d6, d7, a0, a1_r, a2, a3, b2, b3);
            }
            const float gs = __half2float(g_su[blk]) * cb_sc;
            gt0 = fmaf(d0, gs, gt0); gt1 = fmaf(d1, gs, gt1); gt2 = fmaf(d2, gs, gt2); gt3 = fmaf(d3, gs, gt3);
            gt4 = fmaf(d4, gs, gt4); gt5 = fmaf(d5, gs, gt5); gt6 = fmaf(d6, gs, gt6); gt7 = fmaf(d7, gs, gt7);

            /* Up K128 block + overlap NEXT blk sm_x[nxt] load! */
            commit_k128_supertile_smem<K2>(sm_w, lane, p_lo, p_hi);
            if (blk + 1u < kHBlocks128) {
                prefetch_k128_supertile_regs<K2>(g_row + static_cast<uint64_t>(blk + 1u) * kK128Words, lane, pol, p_lo, p_hi);
                for (uint32_t idx = tid; idx < m_cur * 16u; idx += kThreads) {
                    const uint32_t m = idx >> 4;
                    const uint32_t c = idx & 15u;
                    const uint4* src = reinterpret_cast<const uint4*>(
                        x_rot_f16 + static_cast<uint64_t>(sm_tok[m]) * kFixedH + (blk + 1u) * 128u);
                    reinterpret_cast<uint4*>(sm_x[nxt][m])[c] = src[c];
                }
            }

            d0 = 0.0f; d1 = 0.0f; d2 = 0.0f; d3 = 0.0f;
            d4 = 0.0f; d5 = 0.0f; d6 = 0.0f; d7 = 0.0f;
#pragma unroll
            for (uint32_t ti = 0u; ti < 8u; ++ti) {
                uint32_t b0, b1, b2, b3;
                decode_tile_lane_h2<K2, CB>(sm_w + ti * kNW, a, a1, b0_shift, b0, b1, b2, b3);
                const uint32_t k_off = ti * 8u + tid4;
                const uint32_t a0   = sm_x[cur][grp][k_off];
                const uint32_t a1_r = sm_x[cur][grp + 8u][k_off];
                const uint32_t a2   = sm_x[cur][grp][k_off + 4u];
                const uint32_t a3   = sm_x[cur][grp + 8u][k_off + 4u];
                mma_m16n8k16_f16_f32(d0, d1, d2, d3, a0, a1_r, a2, a3, b0, b1);
                mma_m16n8k16_f16_f32(d4, d5, d6, d7, a0, a1_r, a2, a3, b2, b3);
            }
            const float us = __half2float(u_su[blk]) * cb_sc;
            ut0 = fmaf(d0, us, ut0); ut1 = fmaf(d1, us, ut1); ut2 = fmaf(d2, us, ut2); ut3 = fmaf(d3, us, ut3);
            ut4 = fmaf(d4, us, ut4); ut5 = fmaf(d5, us, ut5); ut6 = fmaf(d6, us, ut6); ut7 = fmaf(d7, us, ut7);
            if (blk + 1u < kHBlocks128) __syncthreads();
        }

        const uint32_t r_base = n16 * 16u + tid4 * 2u;
        if (grp < m_cur) {
            const uint64_t f0 = sm_flat[grp];
            gu_rot[(f0 * 2u + 0u) * I + r_base + 0u] = gt0;
            gu_rot[(f0 * 2u + 0u) * I + r_base + 1u] = gt1;
            gu_rot[(f0 * 2u + 0u) * I + r_base + 8u] = gt4;
            gu_rot[(f0 * 2u + 0u) * I + r_base + 9u] = gt5;
            gu_rot[(f0 * 2u + 1u) * I + r_base + 0u] = ut0;
            gu_rot[(f0 * 2u + 1u) * I + r_base + 1u] = ut1;
            gu_rot[(f0 * 2u + 1u) * I + r_base + 8u] = ut4;
            gu_rot[(f0 * 2u + 1u) * I + r_base + 9u] = ut5;
        }
        if (grp + 8u < m_cur) {
            const uint64_t f1 = sm_flat[grp + 8u];
            gu_rot[(f1 * 2u + 0u) * I + r_base + 0u] = gt2;
            gu_rot[(f1 * 2u + 0u) * I + r_base + 1u] = gt3;
            gu_rot[(f1 * 2u + 0u) * I + r_base + 8u] = gt6;
            gu_rot[(f1 * 2u + 0u) * I + r_base + 9u] = gt7;
            gu_rot[(f1 * 2u + 1u) * I + r_base + 0u] = ut2;
            gu_rot[(f1 * 2u + 1u) * I + r_base + 1u] = ut3;
            gu_rot[(f1 * 2u + 1u) * I + r_base + 8u] = ut6;
            gu_rot[(f1 * 2u + 1u) * I + r_base + 9u] = ut7;
        }
        __syncthreads();
    }
}

/* ============================================================================
 * Kernel 5: Fused Intermediate H128 + svh + SwiGLU (+ Forward H128 * suh_down)
 * ============================================================================ */

__global__ void __launch_bounds__(128) moe_trellis_swiglu_had128_kernel(
    float* __restrict__ mid_out,
    __half* __restrict__ mid_rot_f16,
    const float* __restrict__ gu_rot,
    const int32_t* __restrict__ selected,
    const __half* __restrict__ g_svh,
    const __half* __restrict__ u_svh,
    const __half* __restrict__ down_suh,
    uint32_t total_slots,
    uint32_t I)
{
    const uint32_t nb      = I >> 7;
    const uint32_t warp_id = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const uint32_t total_w = total_slots * nb;
    if (warp_id >= total_w) return;

    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t slot = warp_id / nb;
    const uint32_t blk  = warp_id - slot * nb;
    const int32_t  e_s  = selected[slot];
    if (e_s < 0) return;
    const uint32_t e    = static_cast<uint32_t>(e_s);
    const uint32_t i0   = blk * 128u + lane * 4u;

    const uint64_t g_off = (static_cast<uint64_t>(slot) * 2u + 0u) * I + i0;
    const uint64_t u_off = (static_cast<uint64_t>(slot) * 2u + 1u) * I + i0;
    const float4 gv4 = reinterpret_cast<const float4*>(gu_rot + g_off)[0];
    const float4 uv4 = reinterpret_cast<const float4*>(gu_rot + u_off)[0];

    float g[4] = {gv4.x, gv4.y, gv4.z, gv4.w};
    float u[4] = {uv4.x, uv4.y, uv4.z, uv4.w};
    warp_had128(g, lane);
    warp_had128(u, lane);

    const uint64_t sv_off = static_cast<uint64_t>(e) * I + i0;
    const uint2 gsv_u = reinterpret_cast<const uint2*>(g_svh + sv_off)[0];
    const uint2 usv_u = reinterpret_cast<const uint2*>(u_svh + sv_off)[0];
    const float2 gs01 = __half22float2(u32_as_h2(gsv_u.x));
    const float2 gs23 = __half22float2(u32_as_h2(gsv_u.y));
    const float2 us01 = __half22float2(u32_as_h2(usv_u.x));
    const float2 us23 = __half22float2(u32_as_h2(usv_u.y));

    float m[4];
    m[0] = trellis_fast_silu(g[0] * gs01.x) * (u[0] * us01.x);
    m[1] = trellis_fast_silu(g[1] * gs01.y) * (u[1] * us01.y);
    m[2] = trellis_fast_silu(g[2] * gs23.x) * (u[2] * us23.x);
    m[3] = trellis_fast_silu(g[3] * gs23.y) * (u[3] * us23.y);

    const uint64_t m_off = static_cast<uint64_t>(slot) * I + i0;
    if (mid_out != nullptr) {
        reinterpret_cast<float4*>(mid_out + m_off)[0] = make_float4(m[0], m[1], m[2], m[3]);
    }
    if (mid_rot_f16 != nullptr && down_suh != nullptr) {
        const uint2 dsu_u = reinterpret_cast<const uint2*>(down_suh + sv_off)[0];
        const float2 ds01 = __half22float2(u32_as_h2(dsu_u.x));
        const float2 ds23 = __half22float2(u32_as_h2(dsu_u.y));
        m[0] *= ds01.x;
        m[1] *= ds01.y;
        m[2] *= ds23.x;
        m[3] *= ds23.y;
        warp_had128(m, lane);
        uint2 out_h2;
        out_h2.x = h2_as_u32(__floats2half2_rn(m[0], m[1]));
        out_h2.y = h2_as_u32(__floats2half2_rn(m[2], m[3]));
        reinterpret_cast<uint2*>(mid_rot_f16 + m_off)[0] = out_h2;
    }
}

/* ============================================================================
 * Kernel 6: Direct T=1 16x16 Trellis Down + Fused NS Reduction -> d_y_rot [H]
 * ============================================================================
 * Grid = (H / 16 = 128), Block = 128 (4 warps = 4 K128 blocks of I = 512).
 * 128 CTAs saturate all 48 SMs on GB10 with software-pipelined expert prefetch!
 */
template <uint32_t K2, uint32_t CB>
__global__ void __launch_bounds__(128, 6) moe_trellis_down_t1_kernel(
    float* __restrict__ y_rot,
    const __half* __restrict__ mid_rot_f16,
    const int32_t* __restrict__ selected,
    const float* __restrict__ router_w,
    const uint32_t* __restrict__ d_tiles,
    const __half* __restrict__ d_sv_block,
    uint32_t NS,
    uint32_t H)
{
    constexpr uint32_t kNW        = 4u * K2;
    constexpr uint32_t kK128Words = 8u * kNW;
    constexpr uint32_t kRowWords  = 4u * kK128Words; /* I = 512 = 4 K128 blocks */

    const uint32_t n16 = blockIdx.x;
    if (n16 * 16u >= H) return;
    const uint32_t n_blk = n16 >> 3; /* H / 128 block index */

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t grp  = lane >> 2;
    const uint32_t tid4 = lane & 3u;

    const uint64_t pol        = l2_evict_first_policy();
    const float    cb_sc      = codebook_post_scale<CB>();
    const uint64_t exp_stride = static_cast<uint64_t>(H >> 4) * kRowWords;

    __shared__ uint32_t sm_tile[4][kK128Words];
    __shared__ uint32_t sm_m[4][64]; /* 4 warps x 128 FP16s = 1024 B */
    __shared__ float    sm_red[4][16];

    uint32_t a, a1, b0_shift;
    lane_ring_offsets<K2>(lane, a, a1, b0_shift);
    uint32_t* sm_w = sm_tile[warp];

    float tot0 = 0.0f, tot1 = 0.0f;

    uint4 p_lo{}, p_hi{};
    int32_t e_cur = (NS > 0u) ? selected[0] : -1;
    if (e_cur >= 0) {
        const uint64_t off0 = static_cast<uint64_t>(e_cur) * exp_stride +
                              static_cast<uint64_t>(n16) * kRowWords +
                              static_cast<uint64_t>(warp) * kK128Words;
        prefetch_k128_supertile_regs<K2>(d_tiles + off0, lane, pol, p_lo, p_hi);
    }

#pragma unroll 1
    for (uint32_t s = 0u; s < NS; ++s) {
        const int32_t e_next = (s + 1u < NS) ? selected[s + 1u] : -1;
        if (e_cur >= 0) {
            const uint32_t e = static_cast<uint32_t>(e_cur);
            __syncwarp();
            const uint32_t* m_src = reinterpret_cast<const uint32_t*>(
                mid_rot_f16 + static_cast<uint64_t>(s) * kFixedI + warp * 128u);
            sm_m[warp][lane]       = m_src[lane];
            sm_m[warp][lane + 32u] = m_src[lane + 32u];

            commit_k128_supertile_smem<K2>(sm_w, lane, p_lo, p_hi);
            if (e_next >= 0) {
                const uint64_t off_n = static_cast<uint64_t>(e_next) * exp_stride +
                                       static_cast<uint64_t>(n16) * kRowWords +
                                       static_cast<uint64_t>(warp) * kK128Words;
                prefetch_k128_supertile_regs<K2>(d_tiles + off_n, lane, pol, p_lo, p_hi);
            }

            float a0 = 0.0f, a1_v = 0.0f;
#pragma unroll
            for (uint32_t ti = 0u; ti < 8u; ++ti) {
                uint32_t b0, b1, b2, b3;
                decode_tile_lane_h2<K2, CB>(sm_w + ti * kNW, a, a1, b0_shift, b0, b1, b2, b3);
                const float2 x_lo = __half22float2(u32_as_h2(sm_m[warp][ti * 8u + tid4]));
                const float2 x_hi = __half22float2(u32_as_h2(sm_m[warp][ti * 8u + 4u + tid4]));
                a0   = h2_dot_f32(b0, x_lo, a0);
                a0   = h2_dot_f32(b1, x_hi, a0);
                a1_v = h2_dot_f32(b2, x_lo, a1_v);
                a1_v = h2_dot_f32(b3, x_hi, a1_v);
            }
            const float rw = (router_w != nullptr) ? router_w[s] : 1.0f;
            const float sv = __half2float(d_sv_block[static_cast<uint64_t>(e) * (H >> 7) + n_blk]) * rw * cb_sc;
            tot0 = fmaf(a0, sv, tot0);
            tot1 = fmaf(a1_v, sv, tot1);
        } else if (e_next >= 0) {
            const uint64_t off_n = static_cast<uint64_t>(e_next) * exp_stride +
                                   static_cast<uint64_t>(n16) * kRowWords +
                                   static_cast<uint64_t>(warp) * kK128Words;
            prefetch_k128_supertile_regs<K2>(d_tiles + off_n, lane, pol, p_lo, p_hi);
        }
        e_cur = e_next;
    }

    tot0 = warp4_sum(tot0);
    tot1 = warp4_sum(tot1);
    if (tid4 == 0u) {
        sm_red[warp][grp]      = tot0;
        sm_red[warp][grp + 8u] = tot1;
    }
    __syncthreads();

    if (tid < 16u) {
        y_rot[n16 * 16u + tid] = sm_red[0][tid] + sm_red[1][tid] + sm_red[2][tid] + sm_red[3][tid];
    }
}

/* ============================================================================
 * Kernel 7: Batched T=1..64 16x16 Trellis Down -> d_part [T*NS, H]
 * ============================================================================
 * Template TILES_PER_WARP = 1 (64 rows/CTA, T<=4) or 2 (128 rows/CTA, T>4).
 * Stages ALL K=512 of mid_rot_f16 for up to M_CHUNK=16 tokens ONCE in SMEM
 * (16 x 260 uint32 = 16,640 B) and runs SM121 mma.m16n8k16 for cnt >= 3!
 */
/* Track 42A: Unified TC (mma.m16n8k16) + cross-nt weight prefetch + 4 CTAs/SM for M_CHUNK=16 + 6 CTAs/SM for M_CHUNK=8! */
template <uint32_t K2, uint32_t CB, uint32_t TILES_PER_WARP, uint32_t M_CHUNK = 16u>
__global__ void __launch_bounds__(128, (M_CHUNK <= 8u) ? 6 : 4) moe_trellis_down_batch_kernel(
    float* __restrict__ part,
    const __half* __restrict__ mid_rot_f16,
    const int32_t* __restrict__ active_exp,
    const uint32_t* __restrict__ active_off,
    const uint32_t* __restrict__ active_flats,
    const uint32_t* __restrict__ n_active,
    const float* __restrict__ router_w,
    const uint32_t* __restrict__ d_tiles,
    const __half* __restrict__ d_sv_block,
    uint32_t H)
{
    constexpr uint32_t kNW        = 4u * K2;
    constexpr uint32_t kK128Words = 8u * kNW;
    constexpr uint32_t kRowWords  = 4u * kK128Words; /* I = 512 = 4 K128 blocks */

    const uint32_t u = blockIdx.y;
    if (u >= n_active[0]) return;
    const uint32_t beg = active_off[u];
    const uint32_t end = active_off[u + 1u];
    const uint32_t cnt = end - beg;
    if (cnt == 0u) return;

    const int32_t e_s = active_exp[u];
    if (e_s < 0) return;
    const uint32_t e = static_cast<uint32_t>(e_s);

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t grp  = lane >> 2;
    const uint32_t tid4 = lane & 3u;

    const uint32_t n16_base = blockIdx.x * (4u * TILES_PER_WARP) + warp * TILES_PER_WARP;
    if (n16_base * 16u >= H) return;

    const uint64_t pol        = l2_evict_first_policy();
    const float    cb_sc      = codebook_post_scale<CB>();
    const uint64_t exp_stride = static_cast<uint64_t>(H >> 4) * kRowWords;
    const uint32_t* exp_tiles = d_tiles + static_cast<uint64_t>(e) * exp_stride;
    const __half*   exp_sv    = d_sv_block + static_cast<uint64_t>(e) * (H >> 7);

    __shared__ uint32_t sm_x[M_CHUNK][kSmXStride512H2];
    __shared__ uint32_t sm_tile[4][kK128Words];
    __shared__ uint32_t sm_flat[M_CHUNK];
    __shared__ float    sm_rw[M_CHUNK];

    uint32_t a, a1, b0_shift;
    lane_ring_offsets<K2>(lane, a, a1, b0_shift);
    uint32_t* sm_w = sm_tile[warp];

    /* Unified TC (mma.m16n8k16) across ALL cnt >= 1 with cross-nt weight prefetch & zero unused SMEM loads! */
#pragma unroll 1
    for (uint32_t base = 0u; base < cnt; base += M_CHUNK) {
        const uint32_t m_cur = ((cnt - base) < M_CHUNK) ? (cnt - base) : M_CHUNK;
        if (tid < m_cur) {
            const uint32_t flat = active_flats[beg + base + tid];
            sm_flat[tid] = flat;
            sm_rw[tid]   = (router_w != nullptr) ? router_w[flat] : 1.0f;
        }
        __syncthreads();

        /* Prefetch nt=0, blk=0 BEFORE loading sm_x so DRAM latency hides behind sm_x staging! */
        uint4 p_lo{}, p_hi{};
        prefetch_k128_supertile_regs<K2>(
            exp_tiles + static_cast<uint64_t>(n16_base) * kRowWords, lane, pol, p_lo, p_hi);

        /* Load ONLY active m_cur rows into sm_x (zero wasted writes for unused rows!) */
        for (uint32_t idx = tid; idx < m_cur * 64u; idx += 128u) {
            const uint32_t m = idx >> 6;
            const uint32_t c = idx & 63u;
            const uint4* src = reinterpret_cast<const uint4*>(
                mid_rot_f16 + static_cast<uint64_t>(sm_flat[m]) * kFixedI);
            reinterpret_cast<uint4*>(sm_x[m])[c] = src[c];
        }
        __syncthreads();

        const bool valid_m0 = (grp < m_cur);
        const bool has_hi8  = (M_CHUNK > 8u) && (m_cur > 8u);
        const bool valid_m1 = has_hi8 && (grp + 8u < m_cur);

#pragma unroll
        for (uint32_t nt = 0u; nt < TILES_PER_WARP; ++nt) {
            const uint32_t n16 = n16_base + nt;
            if (n16 * 16u >= H) break;
            const uint32_t n_blk = n16 >> 3;
            const uint32_t* row_ptr = exp_tiles + static_cast<uint64_t>(n16) * kRowWords;
            const float sv = __half2float(exp_sv[n_blk]) * cb_sc;

            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            float d4 = 0.0f, d5 = 0.0f, d6 = 0.0f, d7 = 0.0f;

#pragma unroll 1
            for (uint32_t blk = 0u; blk < kIBlocks128; ++blk) {
                commit_k128_supertile_smem<K2>(sm_w, lane, p_lo, p_hi);
                if (blk + 1u < kIBlocks128) {
                    prefetch_k128_supertile_regs<K2>(
                        row_ptr + static_cast<uint64_t>(blk + 1u) * kK128Words, lane, pol, p_lo, p_hi);
                } else if (nt + 1u < TILES_PER_WARP && (n16 + 1u) * 16u < H) {
                    /* Cross-nt prefetch: overlap nt+1, blk=0 DRAM load with nt, blk=3 MMA! */
                    prefetch_k128_supertile_regs<K2>(
                        exp_tiles + static_cast<uint64_t>(n16 + 1u) * kRowWords, lane, pol, p_lo, p_hi);
                }
                const uint32_t x_blk = blk * 64u;
                if (!has_hi8) {
#pragma unroll
                    for (uint32_t ti = 0u; ti < 8u; ++ti) {
                        uint32_t b0, b1, b2, b3;
                        decode_tile_lane_h2<K2, CB>(sm_w + ti * kNW, a, a1, b0_shift, b0, b1, b2, b3);
                        const uint32_t k_off = x_blk + ti * 8u + tid4;
                        const uint32_t a0 = valid_m0 ? sm_x[grp][k_off] : 0u;
                        const uint32_t a2 = valid_m0 ? sm_x[grp][k_off + 4u] : 0u;
                        mma_m16n8k16_f16_f32(d0, d1, d2, d3, a0, 0u, a2, 0u, b0, b1);
                        mma_m16n8k16_f16_f32(d4, d5, d6, d7, a0, 0u, a2, 0u, b2, b3);
                    }
                } else {
#pragma unroll
                    for (uint32_t ti = 0u; ti < 8u; ++ti) {
                        uint32_t b0, b1, b2, b3;
                        decode_tile_lane_h2<K2, CB>(sm_w + ti * kNW, a, a1, b0_shift, b0, b1, b2, b3);
                        const uint32_t k_off = x_blk + ti * 8u + tid4;
                        const uint32_t a0   = valid_m0 ? sm_x[grp][k_off] : 0u;
                        const uint32_t a1_r = valid_m1 ? sm_x[grp + 8u][k_off] : 0u;
                        const uint32_t a2   = valid_m0 ? sm_x[grp][k_off + 4u] : 0u;
                        const uint32_t a3   = valid_m1 ? sm_x[grp + 8u][k_off + 4u] : 0u;
                        mma_m16n8k16_f16_f32(d0, d1, d2, d3, a0, a1_r, a2, a3, b0, b1);
                        mma_m16n8k16_f16_f32(d4, d5, d6, d7, a0, a1_r, a2, a3, b2, b3);
                    }
                }
            }

            const uint32_t r_base = n16 * 16u + tid4 * 2u;
            if (valid_m0) {
                const uint64_t f0 = sm_flat[grp];
                const float s0 = sv * sm_rw[grp];
                part[f0 * H + r_base + 0u] = d0 * s0;
                part[f0 * H + r_base + 1u] = d1 * s0;
                part[f0 * H + r_base + 8u] = d4 * s0;
                part[f0 * H + r_base + 9u] = d5 * s0;
            }
            if (valid_m1) {
                const uint64_t f1 = sm_flat[grp + 8u];
                const float s1 = sv * sm_rw[grp + 8u];
                part[f1 * H + r_base + 0u] = d2 * s1;
                part[f1 * H + r_base + 1u] = d3 * s1;
                part[f1 * H + r_base + 8u] = d6 * s1;
                part[f1 * H + r_base + 9u] = d7 * s1;
            }
        }
        if (base + M_CHUNK < cnt) __syncthreads();
    }
}

/* Stage 3C C16/C32 M_CHUNK=32 K128-Streamed Trellis Down (T >= 32 ONLY -> 2x fewer weight reloads & 6 CTAs/SM!):
 * Streams 4 K128 blocks into 8.7 KiB sm_x[32][68], reusing each block across BOTH nt=0 and nt=1 AND
 * reusing each decoded trellis tile across rows 0..15 AND rows 16..31! ZERO regression at T<=24. */
template <uint32_t K2, uint32_t CB>
__global__ void __launch_bounds__(128, 4) moe_trellis_down_batch_m32_kernel(
    float* __restrict__ part,
    const __half* __restrict__ mid_rot_f16,
    const int32_t* __restrict__ active_exp,
    const uint32_t* __restrict__ active_off,
    const uint32_t* __restrict__ active_flats,
    const uint32_t* __restrict__ n_active,
    const float* __restrict__ router_w,
    const uint32_t* __restrict__ d_tiles,
    const __half* __restrict__ d_sv_block,
    uint32_t H)
{
    constexpr uint32_t kNW        = 4u * K2;
    constexpr uint32_t kK128Words = 8u * kNW;
    constexpr uint32_t kRowWords  = 4u * kK128Words; /* I = 512 = 4 K128 blocks */

    const uint32_t u = blockIdx.y;
    if (u >= n_active[0]) return;
    const uint32_t beg = active_off[u];
    const uint32_t end = active_off[u + 1u];
    const uint32_t cnt = end - beg;
    if (cnt == 0u) return;

    const int32_t e_s = active_exp[u];
    if (e_s < 0) return;
    const uint32_t e = static_cast<uint32_t>(e_s);

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t grp  = lane >> 2;
    const uint32_t tid4 = lane & 3u;

    const uint32_t n16_0 = blockIdx.x * 8u + warp * 2u;
    if (n16_0 * 16u >= H) return;
    const uint32_t n16_1 = n16_0 + 1u;
    const bool has_nt1   = (n16_1 * 16u < H);

    const uint64_t pol        = l2_evict_first_policy();
    const float    cb_sc      = codebook_post_scale<CB>();
    const uint64_t exp_stride = static_cast<uint64_t>(H >> 4) * kRowWords;
    const uint32_t* row0_ptr  = d_tiles + static_cast<uint64_t>(e) * exp_stride + static_cast<uint64_t>(n16_0) * kRowWords;
    const uint32_t* row1_ptr  = row0_ptr + kRowWords;
    const __half*   exp_sv    = d_sv_block + static_cast<uint64_t>(e) * (H >> 7);
    const float     sv0       = __half2float(exp_sv[n16_0 >> 3]) * cb_sc;
    const float     sv1       = has_nt1 ? (__half2float(exp_sv[n16_1 >> 3]) * cb_sc) : 0.0f;

    __shared__ uint32_t sm_x[32][kSmXStride128H2]; /* 8.7 KiB */
    __shared__ uint32_t sm_tile[4][kK128Words];
    __shared__ uint32_t sm_flat[32];
    __shared__ float    sm_rw[32];

    uint32_t a, a1, b0_shift;
    lane_ring_offsets<K2>(lane, a, a1, b0_shift);
    uint32_t* sm_w = sm_tile[warp];

#pragma unroll 1
    for (uint32_t base = 0u; base < cnt; base += 32u) {
        const uint32_t m_cur = ((cnt - base) < 32u) ? (cnt - base) : 32u;
        if (tid < m_cur) {
            const uint32_t flat = active_flats[beg + base + tid];
            sm_flat[tid] = flat;
            sm_rw[tid]   = (router_w != nullptr) ? router_w[flat] : 1.0f;
        }
        __syncthreads();

        const bool valid_m0 = (grp < m_cur);
        const bool valid_m1 = (grp + 8u < m_cur);
        const bool has_hi16 = (m_cur > 16u);
        const bool valid_m2 = has_hi16 && (grp + 16u < m_cur);
        const bool valid_m3 = has_hi16 && (grp + 24u < m_cur);

        float a0_0 = 0.0f, a0_1 = 0.0f, a0_2 = 0.0f, a0_3 = 0.0f;
        float a0_4 = 0.0f, a0_5 = 0.0f, a0_6 = 0.0f, a0_7 = 0.0f;
        float b0_0 = 0.0f, b0_1 = 0.0f, b0_2 = 0.0f, b0_3 = 0.0f;
        float b0_4 = 0.0f, b0_5 = 0.0f, b0_6 = 0.0f, b0_7 = 0.0f;

        float a1_0 = 0.0f, a1_1 = 0.0f, a1_2 = 0.0f, a1_3 = 0.0f;
        float a1_4 = 0.0f, a1_5 = 0.0f, a1_6 = 0.0f, a1_7 = 0.0f;
        float b1_0 = 0.0f, b1_1 = 0.0f, b1_2 = 0.0f, b1_3 = 0.0f;
        float b1_4 = 0.0f, b1_5 = 0.0f, b1_6 = 0.0f, b1_7 = 0.0f;

        uint4 p_lo{}, p_hi{};
        prefetch_k128_supertile_regs<K2>(row0_ptr, lane, pol, p_lo, p_hi);

#pragma unroll 1
        for (uint32_t blk = 0u; blk < kIBlocks128; ++blk) {
            for (uint32_t idx = tid; idx < m_cur * 16u; idx += 128u) {
                const uint32_t m = idx >> 4;
                const uint32_t c = idx & 15u;
                const uint4* src = reinterpret_cast<const uint4*>(
                    mid_rot_f16 + static_cast<uint64_t>(sm_flat[m]) * kFixedI + blk * 128u);
                reinterpret_cast<uint4*>(sm_x[m])[c] = src[c];
            }
            __syncthreads();

            /* nt = 0 */
            commit_k128_supertile_smem<K2>(sm_w, lane, p_lo, p_hi);
            if (has_nt1) {
                prefetch_k128_supertile_regs<K2>(row1_ptr + static_cast<uint64_t>(blk) * kK128Words, lane, pol, p_lo, p_hi);
            } else if (blk + 1u < kIBlocks128) {
                prefetch_k128_supertile_regs<K2>(row0_ptr + static_cast<uint64_t>(blk + 1u) * kK128Words, lane, pol, p_lo, p_hi);
            }
#pragma unroll
            for (uint32_t ti = 0u; ti < 8u; ++ti) {
                uint32_t w0, w1, w2, w3;
                decode_tile_lane_h2<K2, CB>(sm_w + ti * kNW, a, a1, b0_shift, w0, w1, w2, w3);
                const uint32_t k_off = ti * 8u + tid4;
                {
                    const uint32_t x0 = valid_m0 ? sm_x[grp][k_off] : 0u;
                    const uint32_t x1 = valid_m1 ? sm_x[grp + 8u][k_off] : 0u;
                    const uint32_t x2 = valid_m0 ? sm_x[grp][k_off + 4u] : 0u;
                    const uint32_t x3 = valid_m1 ? sm_x[grp + 8u][k_off + 4u] : 0u;
                    mma_m16n8k16_f16_f32(a0_0, a0_1, a0_2, a0_3, x0, x1, x2, x3, w0, w1);
                    mma_m16n8k16_f16_f32(a0_4, a0_5, a0_6, a0_7, x0, x1, x2, x3, w2, w3);
                }
                if (has_hi16) {
                    const uint32_t x0 = valid_m2 ? sm_x[grp + 16u][k_off] : 0u;
                    const uint32_t x1 = valid_m3 ? sm_x[grp + 24u][k_off] : 0u;
                    const uint32_t x2 = valid_m2 ? sm_x[grp + 16u][k_off + 4u] : 0u;
                    const uint32_t x3 = valid_m3 ? sm_x[grp + 24u][k_off + 4u] : 0u;
                    mma_m16n8k16_f16_f32(b0_0, b0_1, b0_2, b0_3, x0, x1, x2, x3, w0, w1);
                    mma_m16n8k16_f16_f32(b0_4, b0_5, b0_6, b0_7, x0, x1, x2, x3, w2, w3);
                }
            }

            /* nt = 1 */
            if (has_nt1) {
                commit_k128_supertile_smem<K2>(sm_w, lane, p_lo, p_hi);
                if (blk + 1u < kIBlocks128) {
                    prefetch_k128_supertile_regs<K2>(row0_ptr + static_cast<uint64_t>(blk + 1u) * kK128Words, lane, pol, p_lo, p_hi);
                }
#pragma unroll
                for (uint32_t ti = 0u; ti < 8u; ++ti) {
                    uint32_t w0, w1, w2, w3;
                    decode_tile_lane_h2<K2, CB>(sm_w + ti * kNW, a, a1, b0_shift, w0, w1, w2, w3);
                    const uint32_t k_off = ti * 8u + tid4;
                    {
                        const uint32_t x0 = valid_m0 ? sm_x[grp][k_off] : 0u;
                        const uint32_t x1 = valid_m1 ? sm_x[grp + 8u][k_off] : 0u;
                        const uint32_t x2 = valid_m0 ? sm_x[grp][k_off + 4u] : 0u;
                        const uint32_t x3 = valid_m1 ? sm_x[grp + 8u][k_off + 4u] : 0u;
                        mma_m16n8k16_f16_f32(a1_0, a1_1, a1_2, a1_3, x0, x1, x2, x3, w0, w1);
                        mma_m16n8k16_f16_f32(a1_4, a1_5, a1_6, a1_7, x0, x1, x2, x3, w2, w3);
                    }
                    if (has_hi16) {
                        const uint32_t x0 = valid_m2 ? sm_x[grp + 16u][k_off] : 0u;
                        const uint32_t x1 = valid_m3 ? sm_x[grp + 24u][k_off] : 0u;
                        const uint32_t x2 = valid_m2 ? sm_x[grp + 16u][k_off + 4u] : 0u;
                        const uint32_t x3 = valid_m3 ? sm_x[grp + 24u][k_off + 4u] : 0u;
                        mma_m16n8k16_f16_f32(b1_0, b1_1, b1_2, b1_3, x0, x1, x2, x3, w0, w1);
                        mma_m16n8k16_f16_f32(b1_4, b1_5, b1_6, b1_7, x0, x1, x2, x3, w2, w3);
                    }
                }
            }
            if (blk + 1u < kIBlocks128) __syncthreads();
        }

        const uint32_t r0_base = n16_0 * 16u + tid4 * 2u;
        const uint32_t r1_base = n16_1 * 16u + tid4 * 2u;
        auto store_dn = [&](bool ok, uint32_t mi,
                            float d0, float d1, float d4, float d5,
                            float e0, float e1, float e4, float e5) __attribute__((always_inline)) {
            if (!ok) return;
            const uint64_t fl = sm_flat[mi];
            const float rw    = sm_rw[mi];
            const float s0    = sv0 * rw;
            part[fl * H + r0_base + 0u] = d0 * s0;
            part[fl * H + r0_base + 1u] = d1 * s0;
            part[fl * H + r0_base + 8u] = d4 * s0;
            part[fl * H + r0_base + 9u] = d5 * s0;
            if (has_nt1) {
                const float s1 = sv1 * rw;
                part[fl * H + r1_base + 0u] = e0 * s1;
                part[fl * H + r1_base + 1u] = e1 * s1;
                part[fl * H + r1_base + 8u] = e4 * s1;
                part[fl * H + r1_base + 9u] = e5 * s1;
            }
        };
        store_dn(valid_m0, grp,       a0_0, a0_1, a0_4, a0_5, a1_0, a1_1, a1_4, a1_5);
        store_dn(valid_m1, grp + 8u,  a0_2, a0_3, a0_6, a0_7, a1_2, a1_3, a1_6, a1_7);
        if (has_hi16) {
            store_dn(valid_m2, grp + 16u, b0_0, b0_1, b0_4, b0_5, b1_0, b1_1, b1_4, b1_5);
            store_dn(valid_m3, grp + 24u, b0_2, b0_3, b0_6, b0_7, b1_2, b1_3, b1_6, b1_7);
        }
        if (base + 32u < cnt) __syncthreads();
    }
}

/* ============================================================================
 * Kernel 8: Fused Reduction + ONCE-Per-Token Inverse H128 * signs_out + SH + HC
 * ============================================================================
 * Grid = (H / 512 = 4, T), Block = 128 (4 warps x 128 channels = 512 channels/CTA).
 */
__global__ void __launch_bounds__(128) moe_trellis_reduce_had128_hc_kernel(
    float* __restrict__ out,
    const float* __restrict__ part,
    const float* __restrict__ router_w,
    const float* __restrict__ sh_out,
    const float* __restrict__ sh_gate_logit,
    const float* __restrict__ inj_logits,
    uint32_t T,
    uint32_t NS_reduce,
    uint32_t H,
    uint32_t hc,
    uint32_t sign_seed_out)
{
    const uint32_t tok  = blockIdx.y;
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t blk  = blockIdx.x * (blockDim.x >> 5) + warp;
    const uint32_t h0   = blk * 128u + lane * 4u;
    if (tok >= T || h0 >= H) return;

    const uint32_t H4 = H >> 2;
    const uint32_t h4 = h0 >> 2;
    const float4* part4 = reinterpret_cast<const float4*>(part);

    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    const uint64_t flat_base = static_cast<uint64_t>(tok) * NS_reduce;
    if (router_w != nullptr && NS_reduce > 1u) {
        for (uint32_t s = 0u; s < NS_reduce; ++s) {
            const float rw = router_w[flat_base + s];
            const float4 pv = part4[(flat_base + s) * H4 + h4];
            acc.x = fmaf(rw, pv.x, acc.x);
            acc.y = fmaf(rw, pv.y, acc.y);
            acc.z = fmaf(rw, pv.z, acc.z);
            acc.w = fmaf(rw, pv.w, acc.w);
        }
    } else {
        for (uint32_t s = 0u; s < NS_reduce; ++s) {
            const float4 pv = part4[(flat_base + s) * H4 + h4];
            acc.x += pv.x;
            acc.y += pv.y;
            acc.z += pv.z;
            acc.w += pv.w;
        }
    }

    float v[4] = {acc.x, acc.y, acc.z, acc.w};
    warp_had128(v, lane);
    acc.x = v[0] * trellis_rht_sign(h0 + 0u, sign_seed_out);
    acc.y = v[1] * trellis_rht_sign(h0 + 1u, sign_seed_out);
    acc.z = v[2] * trellis_rht_sign(h0 + 2u, sign_seed_out);
    acc.w = v[3] * trellis_rht_sign(h0 + 3u, sign_seed_out);

    if (sh_out != nullptr) {
        const float sh_g = (sh_gate_logit != nullptr) ? trellis_fast_sigmoid(sh_gate_logit[tok]) : 1.0f;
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
            const float w_inj = 2.0f * trellis_fast_sigmoid(inj_logits[static_cast<uint64_t>(tok) * hc + c] * inv_hc);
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

/* ============================================================================
 * Prefill Kernels (Grouped-Expert BM=64, BN=128 HMMA.16816 & QMMA.16832)
 * ============================================================================ */

constexpr uint32_t kPrefillBM         = 64u;  /* HMMA fallback BM=64 */
constexpr uint32_t kPrefillTileSpan   = 256u; /* BM=256 tiles: 1.00x W decode at M=4096 Unif, -40% at M=8192! */
constexpr uint32_t kSmXStride128Fp8U4 = 36u;  /* 32 uint32 (128 bytes) + 4 pad -> 0-way bank conflict */
constexpr uint32_t kSmEpStride128     = 132u;

template <bool IS_PMUL1X>
__device__ __forceinline__ uint32_t decode_pair_state_fp8src_h2(uint32_t state) {
    if constexpr (!IS_PMUL1X) {
        const uint32_t x1 = lop3_and_xor(state * kPmcgxMul1, 0x8FFF8FFFu, 0x3B603B60u);
        const uint32_t x2 = lop3_and_xor(state * kPmcgxMul2, 0x8FFF8FFFu, 0x3B603B60u);
        const uint32_t x2_sw = __byte_perm(x2, x2, 0x1032u);
        return h2_as_u32(__hadd2(u32_as_h2(x1), u32_as_h2(x2_sw)));
    } else {
        const uint32_t x1 = state * kPmul1xMul1;
        const uint32_t x2 = state * kPmul1xMul2;
        const uint32_t p0 = __byte_perm(x1, x2, 0x7610u);
        const uint32_t p1 = __byte_perm(x1, x2, 0x5432u);
        const uint32_t h0 = dp4a_u32(p0, 0x01010101u, 0x6400u);
        const uint32_t h1 = dp4a_u32(p1, 0x01010101u, 0x6400u);
        const uint32_t h2_u = __byte_perm(h0, h1, 0x5410u);
        const __half2 c_h2 = u32_as_h2(0x1EEE1EEEu);
        const __half2 d_h2 = u32_as_h2(0xC931C931u);
        return h2_as_u32(__hfma2(u32_as_h2(h2_u), c_h2, d_h2));
    }
}

template <uint32_t K2, bool IS_PMUL1X>
__device__ __forceinline__ void decode_tile_lane_e4m3x4_pair(
    const uint32_t* __restrict__ sm_tile_base,
    uint32_t a,
    uint32_t a1,
    uint32_t b0_shift,
    uint32_t& e_r0,
    uint32_t& e_r1)
{
    const uint32_t w0 = sm_tile_base[a];
    const uint32_t w1 = sm_tile_base[a1];
    const uint32_t win = __funnelshift_l(w1, w0, b0_shift);
    const uint32_t s0 = win >> 20;
    const uint32_t s1 = (win >> (20u - K2)) & 0xFFFu;
    const uint32_t s2 = (win >> (20u - 2u * K2)) & 0xFFFu;
    const uint32_t s3 = (win >> (20u - 3u * K2)) & 0xFFFu;
    const uint32_t h0 = decode_pair_state_fp8src_h2<IS_PMUL1X>(s0);
    const uint32_t h1 = decode_pair_state_fp8src_h2<IS_PMUL1X>(s1);
    const uint32_t h2 = decode_pair_state_fp8src_h2<IS_PMUL1X>(s2);
    const uint32_t h3 = decode_pair_state_fp8src_h2<IS_PMUL1X>(s3);
    e_r0 = pack_h2_pair_to_e4m3x4(h0, h1);
    e_r1 = pack_h2_pair_to_e4m3x4(h2, h3);
}

template <uint32_t K2, bool IS_PMUL1X>
__device__ __forceinline__ void decode_tile_lane_e4m3x4_pair_scaled(
    const uint32_t* __restrict__ sm_tile_base,
    uint32_t a,
    uint32_t a1,
    uint32_t b0_shift,
    __half2 rel_su_h2,
    uint32_t& e_r0,
    uint32_t& e_r1)
{
    const uint32_t w0 = sm_tile_base[a];
    const uint32_t w1 = sm_tile_base[a1];
    const uint32_t win = __funnelshift_l(w1, w0, b0_shift);
    const uint32_t s0 = win >> 20;
    const uint32_t s1 = (win >> (20u - K2)) & 0xFFFu;
    const uint32_t s2 = (win >> (20u - 2u * K2)) & 0xFFFu;
    const uint32_t s3 = (win >> (20u - 3u * K2)) & 0xFFFu;
    const uint32_t h0 = h2_as_u32(__hmul2(u32_as_h2(decode_pair_state_fp8src_h2<IS_PMUL1X>(s0)), rel_su_h2));
    const uint32_t h1 = h2_as_u32(__hmul2(u32_as_h2(decode_pair_state_fp8src_h2<IS_PMUL1X>(s1)), rel_su_h2));
    const uint32_t h2 = h2_as_u32(__hmul2(u32_as_h2(decode_pair_state_fp8src_h2<IS_PMUL1X>(s2)), rel_su_h2));
    const uint32_t h3 = h2_as_u32(__hmul2(u32_as_h2(decode_pair_state_fp8src_h2<IS_PMUL1X>(s3)), rel_su_h2));
    e_r0 = pack_h2_pair_to_e4m3x4(h0, h1);
    e_r1 = pack_h2_pair_to_e4m3x4(h2, h3);
}

/* Permute 16 FP8 bytes {0..15} -> {{0,1,8,9},{2,3,10,11},{4,5,12,13},{6,7,14,15}} for QMMA.16832! */
__device__ __forceinline__ uint4 permute_fp8x16_for_qmma(uint4 x) {
    return make_uint4(
        __byte_perm(x.x, x.z, 0x5410u),
        __byte_perm(x.x, x.z, 0x7632u),
        __byte_perm(x.y, x.w, 0x5410u),
        __byte_perm(x.y, x.w, 0x7632u));
}

/* Pre-permute 4 consecutive lanes' packed FP8x4 into QMMA.16832 A-fragment order at write time! */
__device__ __forceinline__ uint32_t warp_prepermute_fp8x4_for_qmma(uint32_t v, uint32_t lane) {
    const uint32_t base = lane & ~3u;
    const uint32_t t    = lane & 3u;
    const uint32_t a    = __shfl_sync(0xffffffffu, v, static_cast<int>(base + (t >> 1)));
    const uint32_t b    = __shfl_sync(0xffffffffu, v, static_cast<int>(base + (t >> 1) + 2u));
    return (t & 1u) ? __byte_perm(a, b, 0x7632u) : __byte_perm(a, b, 0x5410u);
}

__device__ __forceinline__ uint32_t swiz_x_u4(uint32_t row, uint32_t c4) {
    return c4 ^ (row & 7u);
}

/* Coalesced 128-bit load of 4 tiles (half of a K128 super-tile) per warp for cooperative decode. */
template <uint32_t K2>
__device__ __forceinline__ uint4 prefetch_k64_halftile_reg(
    const uint32_t* __restrict__ src_u32,
    uint32_t lane,
    uint64_t pol)
{
    constexpr uint32_t kNumU4 = 4u * K2; /* 16 (K2=4), 20 (K2=5), 24 (K2=6) */
    uint4 r = make_uint4(0u, 0u, 0u, 0u);
    if (lane < kNumU4) {
        r = ld_evict_first_u4(reinterpret_cast<const uint4*>(src_u32) + lane, pol);
    }
    return r;
}

template <uint32_t K2>
__device__ __forceinline__ void commit_k64_halftile_smem(
    uint32_t* __restrict__ sm_u32,
    uint32_t lane,
    const uint4& r)
{
    constexpr uint32_t kNumU4 = 4u * K2;
    if (lane < kNumU4) {
        reinterpret_cast<uint4*>(sm_u32)[lane] = r;
    }
    __syncwarp();
}

/* Stage 0: Fast Vectorized Expert CSR + Descending Bitonic Sort + BM=256 Tile Table + Scatter (E <= 256). */
__global__ void __launch_bounds__(256) moe_trellis_prefill_build_tiles_kernel(
    MoeTrellisPrefillTile* __restrict__ tiles_out,
    uint32_t* __restrict__ num_tiles_out,
    uint32_t* __restrict__ sorted_tok,
    float* __restrict__ sorted_w,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    uint32_t P,
    uint32_t top_k,
    uint32_t E)
{
    __shared__ uint32_t s_cnt[256];
    __shared__ uint32_t s_off[256];
    __shared__ uint32_t s_key[256];
    __shared__ uint32_t s_wcnt[8];
    __shared__ uint32_t s_wnt[8];

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    s_cnt[tid] = 0u;
    __syncthreads();

    const bool vec4 = (((reinterpret_cast<uintptr_t>(topk_ids) |
                         reinterpret_cast<uintptr_t>(topk_weights)) & 15u) == 0u);
    const uint32_t P4 = vec4 ? (P & ~3u) : 0u;
    if (P4 > 0u) {
        const int4* ids4 = reinterpret_cast<const int4*>(topk_ids);
        for (uint32_t p4 = tid; p4 < (P4 >> 2); p4 += 256u) {
            const int4 v = ids4[p4];
            if (static_cast<uint32_t>(v.x) < E) atomicAdd(&s_cnt[static_cast<uint32_t>(v.x)], 1u);
            if (static_cast<uint32_t>(v.y) < E) atomicAdd(&s_cnt[static_cast<uint32_t>(v.y)], 1u);
            if (static_cast<uint32_t>(v.z) < E) atomicAdd(&s_cnt[static_cast<uint32_t>(v.z)], 1u);
            if (static_cast<uint32_t>(v.w) < E) atomicAdd(&s_cnt[static_cast<uint32_t>(v.w)], 1u);
        }
    }
    for (uint32_t idx = P4 + tid; idx < P; idx += 256u) {
        const uint32_t e = static_cast<uint32_t>(topk_ids[idx]);
        if (e < E) atomicAdd(&s_cnt[e], 1u);
    }
    __syncthreads();

    /* Descending bitonic sort by expert token count so heavy experts schedule first (zero tail straggler!) */
    s_key[tid] = (tid < E) ? ((s_cnt[tid] << 9) | (256u + (255u - tid))) : 0u;
    __syncthreads();
    for (uint32_t k = 2u; k <= 256u; k <<= 1) {
        for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
            const uint32_t ixj = tid ^ j;
            if (ixj > tid) {
                const uint32_t a = s_key[tid];
                const uint32_t b = s_key[ixj];
                const bool desc_dir = ((tid & k) == 0u);
                if (desc_dir ? (a < b) : (a > b)) {
                    s_key[tid] = b;
                    s_key[ixj] = a;
                }
            }
            __syncthreads();
        }
    }

    const uint32_t orig_e = (tid < E) ? (255u - (s_key[tid] & 255u)) : tid;
    const uint32_t c0     = (tid < E) ? s_cnt[orig_e] : 0u;
    const uint32_t nt0    = (c0 + kPrefillTileSpan - 1u) / kPrefillTileSpan;

    uint32_t sc  = c0;
    uint32_t snt = nt0;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const uint32_t pc  = __shfl_up_sync(0xffffffffu, sc,  off);
        const uint32_t pnt = __shfl_up_sync(0xffffffffu, snt, off);
        if (lane >= static_cast<uint32_t>(off)) { sc += pc; snt += pnt; }
    }
    if (lane == 31u) {
        s_wcnt[warp] = sc;
        s_wnt[warp]  = snt;
    }
    __syncthreads();

    if (warp == 0u) {
        uint32_t wc  = (lane < 8u) ? s_wcnt[lane] : 0u;
        uint32_t wnt = (lane < 8u) ? s_wnt[lane]  : 0u;
        const uint32_t w0c = wc, w0nt = wnt;
#pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            const uint32_t pwc  = __shfl_up_sync(0xffffffffu, wc,  off);
            const uint32_t pwnt = __shfl_up_sync(0xffffffffu, wnt, off);
            if (lane >= static_cast<uint32_t>(off)) { wc += pwc; wnt += pwnt; }
        }
        if (lane < 8u) {
            s_wcnt[lane] = wc  - w0c;
            s_wnt[lane]  = wnt - w0nt;
        }
    }
    __syncthreads();

    const uint32_t excl_c  = (sc  - c0)  + s_wcnt[warp];
    const uint32_t excl_nt = (snt - nt0) + s_wnt[warp];
    if (tid < E) {
        s_off[orig_e] = excl_c;
        for (uint32_t t = 0u; t < nt0; ++t) {
            const uint32_t m_beg = excl_c + t * kPrefillTileSpan;
            const uint32_t rem   = c0 - t * kPrefillTileSpan;
            const uint32_t m_cnt = (rem < kPrefillTileSpan) ? rem : kPrefillTileSpan;
            const uint32_t flag  = (t + 1u == nt0) ? 0x80000000u : 0u;
            MoeTrellisPrefillTile td{orig_e, m_beg, m_cnt, c0 | flag};
            reinterpret_cast<uint4*>(tiles_out)[excl_nt + t] = *reinterpret_cast<const uint4*>(&td);
        }
    }
    if (tid == 255u) {
        num_tiles_out[0] = excl_nt + nt0;
    }
    __syncthreads();

    const bool pow2_k = ((top_k & (top_k - 1u)) == 0u);
    const uint32_t k_shift = pow2_k ? static_cast<uint32_t>(__ffs(static_cast<int>(top_k)) - 1) : 0u;
    if (P4 > 0u) {
        const int4* ids4 = reinterpret_cast<const int4*>(topk_ids);
        const float4* wts4 = (topk_weights != nullptr) ? reinterpret_cast<const float4*>(topk_weights) : nullptr;
        for (uint32_t p4 = tid; p4 < (P4 >> 2); p4 += 256u) {
            const int4 iv = ids4[p4];
            const float4 wv = (wts4 != nullptr) ? wts4[p4] : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
            const uint32_t p0 = p4 << 2;
            const uint32_t es[4] = {static_cast<uint32_t>(iv.x), static_cast<uint32_t>(iv.y),
                                    static_cast<uint32_t>(iv.z), static_cast<uint32_t>(iv.w)};
            const float ws[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                if (es[j] < E) {
                    const uint32_t pos = atomicAdd(&s_off[es[j]], 1u);
                    sorted_tok[pos] = pow2_k ? ((p0 + j) >> k_shift) : ((p0 + j) / top_k);
                    sorted_w[pos]   = ws[j];
                }
            }
        }
    }
    for (uint32_t idx = P4 + tid; idx < P; idx += 256u) {
        const uint32_t e = static_cast<uint32_t>(topk_ids[idx]);
        if (e < E) {
            const uint32_t pos = atomicAdd(&s_off[e], 1u);
            sorted_tok[pos] = pow2_k ? (idx >> k_shift) : (idx / top_k);
            sorted_w[pos]   = (topk_weights != nullptr) ? topk_weights[idx] : 1.0f;
        }
    }
}

/* Stage 1a: Shared hidden-side H128 rotation from BF16 -> FP16 (+ optional zero of d_zero_f32 [M, H]). */
__global__ void __launch_bounds__(128) had128_sign_bf16_to_f16_kernel(
    __half* __restrict__ x_rot_f16,
    float* __restrict__ zero_f32,
    const __nv_bfloat16* __restrict__ x_bf16,
    uint32_t total_blocks,
    uint32_t H,
    uint32_t sign_seed)
{
    const uint32_t warp_id = blockIdx.x * 4u + (threadIdx.x >> 5);
    if (warp_id >= total_blocks) return;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t nb   = H >> 7;
    const uint32_t tok  = warp_id / nb;
    const uint32_t blk  = warp_id - tok * nb;
    const uint32_t h0   = blk * 128u + lane * 4u;
    const uint64_t off  = static_cast<uint64_t>(tok) * H + h0;

    const uint2 raw = reinterpret_cast<const uint2*>(x_bf16 + off)[0];
    const float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
    const float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
    float v[4];
    v[0] = f01.x * trellis_rht_sign(h0 + 0u, sign_seed);
    v[1] = f01.y * trellis_rht_sign(h0 + 1u, sign_seed);
    v[2] = f23.x * trellis_rht_sign(h0 + 2u, sign_seed);
    v[3] = f23.y * trellis_rht_sign(h0 + 3u, sign_seed);

    warp_had128(v, lane);

    uint2 out_h2;
    out_h2.x = h2_as_u32(__floats2half2_rn(v[0], v[1]));
    out_h2.y = h2_as_u32(__floats2half2_rn(v[2], v[3]));
    reinterpret_cast<uint2*>(x_rot_f16 + off)[0] = out_h2;

    if (zero_f32 != nullptr) {
        reinterpret_cast<float4*>(zero_f32 + off)[0] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
}

/* Stage 1b: 1-CTA/token (512t = 16 warps) H128 rotation BF16 -> pre-permuted per-TOKEN FP8 E4M3!
 * Storing ONE FP32 per-token scale in x_rot_sc (reinterpret_cast<float*>(x_rot_sc)[tok]) eliminates
 * 100% of per-K128 FFMA rescaling inside Gate+Up for full 250.7 TF QMMA.16832.F32 direct accumulation! */
__global__ void __launch_bounds__(512) had128_sign_bf16_to_fp8_kernel(
    uint8_t* __restrict__ x_rot_fp8,
    __half* __restrict__ x_rot_sc,
    float* __restrict__ zero_f32,
    const __nv_bfloat16* __restrict__ x_bf16,
    uint32_t M,
    uint32_t H,
    uint32_t sign_seed)
{
    const uint32_t tok = blockIdx.x;
    if (tok >= M) return;
    const uint32_t blk  = threadIdx.x >> 5; /* 0..15 for H=2048 */
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t h0   = blk * 128u + lane * 4u;
    const uint64_t off  = static_cast<uint64_t>(tok) * H + h0;

    const uint2 raw = reinterpret_cast<const uint2*>(x_bf16 + off)[0];
    const float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
    const float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
    float v[4];
    v[0] = f01.x * trellis_rht_sign(h0 + 0u, sign_seed);
    v[1] = f01.y * trellis_rht_sign(h0 + 1u, sign_seed);
    v[2] = f23.x * trellis_rht_sign(h0 + 2u, sign_seed);
    v[3] = f23.y * trellis_rht_sign(h0 + 3u, sign_seed);

    warp_had128(v, lane);

    const float lmax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    const float bmax = warp_max_f32(lmax);

    __shared__ float s_bmax[16];
    if (lane == 0u) s_bmax[blk] = bmax;
    __syncthreads();

    float tmax = s_bmax[0];
#pragma unroll
    for (uint32_t b = 1u; b < 16u; ++b) tmax = fmaxf(tmax, s_bmax[b]);

    const float sc   = (tmax > 0.0f) ? (tmax * (1.0f / 32.0f)) : 1.0f;
    const float inv  = (tmax > 0.0f) ? (32.0f * fast_rcp_f32(tmax)) : 0.0f;
    const uint32_t q = warp_prepermute_fp8x4_for_qmma(
        pack_f32x4_to_e4m3x4(v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv), lane);
    const uint64_t pol_el = l2_evict_last_policy();
    st_evict_last_u32(x_rot_fp8 + off, q, pol_el);
    if (threadIdx.x == 0u) {
        reinterpret_cast<float*>(x_rot_sc)[tok] = sc;
    }
    if (zero_f32 != nullptr) {
        reinterpret_cast<float4*>(zero_f32 + off)[0] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
}

/* Stage 0+1 Fused Co-Scheduled Build-Tiles (blockIdx.x == 0 on SM 0) + Per-Token H128->FP8 (blockIdx.x = 1..M on SMs 1..47):
 *   - Completely hides build_tiles (60-115 us) behind had128_in with ZERO extra barriers, ZERO races, 100% bit-exact! */
__global__ void __launch_bounds__(512) moe_trellis_prefill_build_and_had128_fp8_kernel(
    MoeTrellisPrefillTile* __restrict__ tiles_out,
    uint32_t* __restrict__ num_tiles_out,
    uint32_t* __restrict__ sorted_tok,
    float* __restrict__ sorted_w,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    uint32_t P,
    uint32_t top_k,
    uint32_t E,
    uint8_t* __restrict__ x_rot_fp8,
    __half* __restrict__ x_rot_sc,
    const __nv_bfloat16* __restrict__ x_bf16,
    uint32_t M,
    uint32_t H,
    uint32_t sign_seed)
{
    const uint32_t tid = threadIdx.x;
    if (blockIdx.x == 0u) {
        __shared__ uint32_t s_cnt[256];
        __shared__ uint32_t s_off[256];
        __shared__ uint32_t s_key[256];
        __shared__ uint32_t s_wcnt[8];
        __shared__ uint32_t s_wnt[8];

        if (tid < 256u) s_cnt[tid] = 0u;
        __syncthreads();

        const bool vec4 = (((reinterpret_cast<uintptr_t>(topk_ids) |
                             reinterpret_cast<uintptr_t>(topk_weights)) & 15u) == 0u);
        const uint32_t P4 = vec4 ? (P & ~3u) : 0u;
        if (P4 > 0u) {
            const int4* ids4 = reinterpret_cast<const int4*>(topk_ids);
            for (uint32_t p4 = tid; p4 < (P4 >> 2); p4 += 512u) {
                const int4 v = ids4[p4];
                if (static_cast<uint32_t>(v.x) < E) atomicAdd(&s_cnt[static_cast<uint32_t>(v.x)], 1u);
                if (static_cast<uint32_t>(v.y) < E) atomicAdd(&s_cnt[static_cast<uint32_t>(v.y)], 1u);
                if (static_cast<uint32_t>(v.z) < E) atomicAdd(&s_cnt[static_cast<uint32_t>(v.z)], 1u);
                if (static_cast<uint32_t>(v.w) < E) atomicAdd(&s_cnt[static_cast<uint32_t>(v.w)], 1u);
            }
        }
        for (uint32_t idx = P4 + tid; idx < P; idx += 512u) {
            const uint32_t e = static_cast<uint32_t>(topk_ids[idx]);
            if (e < E) atomicAdd(&s_cnt[e], 1u);
        }
        __syncthreads();

        if (tid < 256u) {
            s_key[tid] = (tid < E) ? ((s_cnt[tid] << 9) | (256u + (255u - tid))) : 0u;
        }
        __syncthreads();
        for (uint32_t k = 2u; k <= 256u; k <<= 1) {
            for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
                if (tid < 256u) {
                    const uint32_t ixj = tid ^ j;
                    if (ixj > tid) {
                        const uint32_t a = s_key[tid];
                        const uint32_t b = s_key[ixj];
                        const bool desc_dir = ((tid & k) == 0u);
                        if (desc_dir ? (a < b) : (a > b)) {
                            s_key[tid] = b;
                            s_key[ixj] = a;
                        }
                    }
                }
                __syncthreads();
            }
        }

        const uint32_t warp = tid >> 5;
        const uint32_t lane = tid & 31u;
        uint32_t orig_e = 0u, c0 = 0u, nt0 = 0u, sc = 0u, snt = 0u;
        if (tid < 256u) {
            orig_e = (tid < E) ? (255u - (s_key[tid] & 255u)) : tid;
            c0     = (tid < E) ? s_cnt[orig_e] : 0u;
            nt0    = (c0 + kPrefillTileSpan - 1u) / kPrefillTileSpan;
            sc     = c0;
            snt    = nt0;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const uint32_t pc  = __shfl_up_sync(0xffffffffu, sc,  off);
                const uint32_t pnt = __shfl_up_sync(0xffffffffu, snt, off);
                if (lane >= static_cast<uint32_t>(off)) { sc += pc; snt += pnt; }
            }
            if (lane == 31u) {
                s_wcnt[warp] = sc;
                s_wnt[warp]  = snt;
            }
        }
        __syncthreads();

        if (warp == 0u) {
            uint32_t wc  = (lane < 8u) ? s_wcnt[lane] : 0u;
            uint32_t wnt = (lane < 8u) ? s_wnt[lane]  : 0u;
            const uint32_t w0c = wc, w0nt = wnt;
#pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                const uint32_t pwc  = __shfl_up_sync(0xffffffffu, wc,  off);
                const uint32_t pwnt = __shfl_up_sync(0xffffffffu, wnt, off);
                if (lane >= static_cast<uint32_t>(off)) { wc += pwc; wnt += pwnt; }
            }
            if (lane < 8u) {
                s_wcnt[lane] = wc  - w0c;
                s_wnt[lane]  = wnt - w0nt;
            }
        }
        __syncthreads();

        if (tid < 256u) {
            const uint32_t excl_c  = (sc  - c0)  + s_wcnt[warp];
            const uint32_t excl_nt = (snt - nt0) + s_wnt[warp];
            if (tid < E) {
                s_off[orig_e] = excl_c;
                for (uint32_t t = 0u; t < nt0; ++t) {
                    const uint32_t m_beg = excl_c + t * kPrefillTileSpan;
                    const uint32_t rem   = c0 - t * kPrefillTileSpan;
                    const uint32_t m_cnt = (rem < kPrefillTileSpan) ? rem : kPrefillTileSpan;
                    const uint32_t flag  = (t + 1u == nt0) ? 0x80000000u : 0u;
                    MoeTrellisPrefillTile td{orig_e, m_beg, m_cnt, c0 | flag};
                    reinterpret_cast<uint4*>(tiles_out)[excl_nt + t] = *reinterpret_cast<const uint4*>(&td);
                }
            }
            if (tid == 255u) {
                num_tiles_out[0] = excl_nt + nt0;
            }
        }
        __syncthreads();

        const bool pow2_k = ((top_k & (top_k - 1u)) == 0u);
        const uint32_t k_shift = pow2_k ? static_cast<uint32_t>(__ffs(static_cast<int>(top_k)) - 1) : 0u;
        if (P4 > 0u) {
            const int4* ids4 = reinterpret_cast<const int4*>(topk_ids);
            const float4* wts4 = (topk_weights != nullptr) ? reinterpret_cast<const float4*>(topk_weights) : nullptr;
            for (uint32_t p4 = tid; p4 < (P4 >> 2); p4 += 512u) {
                const int4 iv = ids4[p4];
                const float4 wv = (wts4 != nullptr) ? wts4[p4] : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
                const uint32_t p0 = p4 << 2;
                const uint32_t es[4] = {static_cast<uint32_t>(iv.x), static_cast<uint32_t>(iv.y),
                                        static_cast<uint32_t>(iv.z), static_cast<uint32_t>(iv.w)};
                const float ws[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    if (es[j] < E) {
                        const uint32_t pos = atomicAdd(&s_off[es[j]], 1u);
                        sorted_tok[pos] = pow2_k ? ((p0 + j) >> k_shift) : ((p0 + j) / top_k);
                        sorted_w[pos]   = ws[j];
                    }
                }
            }
        }
        for (uint32_t idx = P4 + tid; idx < P; idx += 512u) {
            const uint32_t e = static_cast<uint32_t>(topk_ids[idx]);
            if (e < E) {
                const uint32_t pos = atomicAdd(&s_off[e], 1u);
                sorted_tok[pos] = pow2_k ? (idx >> k_shift) : (idx / top_k);
                sorted_w[pos]   = (topk_weights != nullptr) ? topk_weights[idx] : 1.0f;
            }
        }
        return;
    }

    const uint32_t tok = blockIdx.x - 1u;
    if (tok >= M) return;
    const uint32_t blk  = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t h0   = blk * 128u + lane * 4u;
    const uint64_t off  = static_cast<uint64_t>(tok) * H + h0;

    const uint2 raw = reinterpret_cast<const uint2*>(x_bf16 + off)[0];
    const float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.x));
    const float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&raw.y));
    float v[4];
    v[0] = f01.x * trellis_rht_sign(h0 + 0u, sign_seed);
    v[1] = f01.y * trellis_rht_sign(h0 + 1u, sign_seed);
    v[2] = f23.x * trellis_rht_sign(h0 + 2u, sign_seed);
    v[3] = f23.y * trellis_rht_sign(h0 + 3u, sign_seed);

    warp_had128(v, lane);

    const float lmax = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    const float bmax = warp_max_f32(lmax);

    __shared__ float s_bmax[16];
    if (lane == 0u) s_bmax[blk] = bmax;
    __syncthreads();

    float tmax = s_bmax[0];
#pragma unroll
    for (uint32_t b = 1u; b < 16u; ++b) tmax = fmaxf(tmax, s_bmax[b]);

    const float sc   = (tmax > 0.0f) ? (tmax * (1.0f / 32.0f)) : 1.0f;
    const float inv  = (tmax > 0.0f) ? (32.0f * fast_rcp_f32(tmax)) : 0.0f;
    const uint32_t q = warp_prepermute_fp8x4_for_qmma(
        pack_f32x4_to_e4m3x4(v[0] * inv, v[1] * inv, v[2] * inv, v[3] * inv), lane);
    const uint64_t pol_el = l2_evict_last_policy();
    st_evict_last_u32(x_rot_fp8 + off, q, pol_el);
    if (tid == 0u) {
        reinterpret_cast<float*>(x_rot_sc)[tok] = sc;
    }
}

/* L2-hot 256-bit zeroer for <= 8 MiB band-local y_rot_f16 scratch (zero DRAM write traffic!). */
__global__ void __launch_bounds__(256) moe_trellis_zero_l2_hot_kernel(
    void* __restrict__ dst_ptr,
    uint64_t num_vec8)
{
    const uint64_t pol = l2_evict_last_policy();
    uint8_t* base = static_cast<uint8_t*>(dst_ptr);
    const uint64_t tid = static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t st  = static_cast<uint64_t>(gridDim.x) * blockDim.x;
    for (uint64_t i = tid; i < num_vec8; i += st) {
        st_evict_last_zero_256b(base + (i << 5), pol);
    }
}

/* Shared-SMEM layouts for 256-thread (1 M-warp x 8 N-warps) BM=64 BN=128 Prefill (<= 43 KiB -> 2 CTAs/SM!). */
template <uint32_t K2, bool FP8_TC>
struct alignas(16) PrefillGuSmem {
    static constexpr uint32_t kK128Words = 32u * K2;
    union {
        struct {
            alignas(16) uint32_t x[kPrefillBM][FP8_TC ? kSmXStride128Fp8U4 : kSmXStride128H2];
            alignas(16) float    xsc[FP8_TC ? kPrefillBM : 1];
            alignas(16) uint32_t tile[8][kK128Words];
        } kloop;
        float ep[2][32][kSmEpStride128]; /* 33.8 KiB */
    } u;
    uint32_t tok[kPrefillBM];
};

template <uint32_t K2, bool FP8_TC>
struct alignas(16) PrefillDnSmem {
    static constexpr uint32_t kRowWords = 128u * K2;
    union {
        struct {
            alignas(16) uint32_t x[kPrefillBM][FP8_TC ? kSmXStride128Fp8U4 : kSmXStride128H2];
            alignas(16) float    xsc[FP8_TC ? kPrefillBM : 1];
        } kloop;
        alignas(16) float ep[32][kSmEpStride128]; /* 16.9 KiB */
    } u;
    alignas(16) uint32_t w_all[8][kRowWords]; /* ALL I=512 weights (<= 24 KiB) loaded ONCE per CTA! */
    uint32_t tok[kPrefillBM];
    float    rw[kPrefillBM];
};

/* Stage 2: Grouped-Expert BM=64 BN=128 (512 threads = 2 M-warps x 8 N-warps) Trellis Gate+Up + Fused SwiGLU + H128.
 *   - 2 M-warps x 8 N-warps keeps register pressure <= 96 regs/thread -> 100% STACK:0 LOCAL:0 across all K2/CB! */
template <uint32_t K2, uint32_t CB, bool FP8_TC>
__global__ void __launch_bounds__(512, 1) moe_trellis_prefill_gate_up_kernel(
    void* __restrict__ mid_rot_out,
    __half* __restrict__ mid_rot_sc_out,
    const void* __restrict__ x_rot_in,
    const __half* __restrict__ x_rot_sc_in,
    const MoeTrellisPrefillTile* __restrict__ tiles,
    const uint32_t* __restrict__ num_tiles,
    const uint32_t* __restrict__ sorted_tok,
    const uint32_t* __restrict__ g_tiles,
    const __half* __restrict__ g_su_block,
    const __half* __restrict__ g_svh,
    const uint32_t* __restrict__ u_tiles,
    const __half* __restrict__ u_su_block,
    const __half* __restrict__ u_svh,
    const __half* __restrict__ down_suh,
    uint32_t I)
{
    constexpr uint32_t kNW        = 4u * K2;
    constexpr uint32_t kK128Words = 8u * kNW;
    constexpr uint32_t kRowWords  = 16u * kK128Words;
    constexpr bool     kIsPmul1x  = (CB == MOE_TRELLIS_CB_PMUL1X_E4M3 || CB == MOE_TRELLIS_CB_PMUL1X_F16);

    const uint32_t tile_idx = blockIdx.y;
    if (tile_idx >= num_tiles[0]) return;
    const uint4 td_u4 = reinterpret_cast<const uint4*>(tiles)[tile_idx];
    const uint32_t e        = td_u4.x;
    const uint32_t tile_beg = td_u4.y;
    const uint32_t tile_cnt = td_u4.z;
    if (tile_cnt == 0u) return;

    const uint32_t n128   = blockIdx.x;
    const uint32_t tid    = threadIdx.x;
    const uint32_t warp   = tid >> 5;   /* 0..15 */
    const uint32_t m_warp = warp >> 3;  /* 0..1: 32 rows each -> BM=64 */
    const uint32_t n_warp = warp & 7u;  /* 0..7: 1 n16 (16 cols) each -> BN=128 */
    const uint32_t lane   = tid & 31u;
    const uint32_t grp    = lane >> 2;
    const uint32_t tid4   = lane & 3u;
    if (n128 * 128u >= I) return;

    extern __shared__ uint8_t dyn_smem[];
    auto& smem = *reinterpret_cast<PrefillGuSmem<K2, FP8_TC>*>(dyn_smem);

    const uint32_t n16     = n128 * 8u + n_warp;
    const uint64_t row_off = (static_cast<uint64_t>(e) * (I >> 4) + n16) * kRowWords;
    const uint32_t* load_row = (m_warp == 0u) ? (g_tiles + row_off) : (u_tiles + row_off);
    const __half*   g_su   = g_su_block + static_cast<uint64_t>(e) * kHBlocks128;
    const __half*   u_su   = u_su_block + static_cast<uint64_t>(e) * kHBlocks128;
    const uint64_t  pol_ef = l2_evict_first_policy();
    const uint64_t  pol_nm = l2_evict_normal_policy();
    const uint64_t  x_pol  = l2_evict_last_policy();
    const float     cb_sc  = FP8_TC ? 1.0f : codebook_post_scale<CB>();

    uint32_t a, a1, b0_shift;
    lane_ring_offsets<K2>(lane, a, a1, b0_shift);
    uint32_t* sm_w = smem.u.kloop.tile[n_warp];
    const uint32_t m_base_w = m_warp * 32u;

#pragma unroll 1
    for (uint32_t sub = 0u; sub < tile_cnt; sub += kPrefillBM) {
        const uint32_t m_beg = tile_beg + sub;
        const uint32_t rem   = tile_cnt - sub;
        const uint32_t m_cnt = (rem < kPrefillBM) ? rem : kPrefillBM;
        const uint64_t pol   = (sub + kPrefillBM < tile_cnt) ? pol_nm : pol_ef;

        if (tid < kPrefillBM) {
            smem.tok[tid] = (tid < m_cnt) ? sorted_tok[m_beg + tid] : 0u;
        }
        __syncthreads();

        float gt[2][8];
        float ut[2][8];
#pragma unroll
        for (int lm = 0; lm < 2; ++lm) {
#pragma unroll
            for (int j = 0; j < 8; ++j) { gt[lm][j] = 0.0f; ut[lm][j] = 0.0f; }
        }

        auto load_x_block = [&](uint32_t blk) {
            if constexpr (!FP8_TC) {
                const __half* x_f16 = static_cast<const __half*>(x_rot_in);
                /* 64 rows x 16 uint4 = 1024 uint4s across 512 threads = 2 uint4/thread */
#pragma unroll
                for (uint32_t it = 0u; it < 2u; ++it) {
                    const uint32_t idx = tid + it * 512u;
                    const uint32_t m   = idx >> 4;
                    const uint32_t c   = idx & 15u;
                    uint4 v = make_uint4(0u, 0u, 0u, 0u);
                    if (m < m_cnt) {
                        const uint4* src = reinterpret_cast<const uint4*>(
                            x_f16 + static_cast<uint64_t>(smem.tok[m]) * kFixedH + blk * 128u);
                        v = ld_evict_last_u4(src + c, x_pol);
                    }
                    reinterpret_cast<uint4*>(smem.u.kloop.x[m])[c] = v;
                }
            } else {
                const uint8_t* x_fp8 = static_cast<const uint8_t*>(x_rot_in);
                /* 64 rows x 8 uint4 = 512 uint4s across 512 threads = 1 uint4/thread */
                const uint32_t m = tid >> 3;
                const uint32_t c = tid & 7u;
                uint4 v = make_uint4(0u, 0u, 0u, 0u);
                if (m < m_cnt) {
                    const uint4* src = reinterpret_cast<const uint4*>(
                        x_fp8 + static_cast<uint64_t>(smem.tok[m]) * kFixedH + blk * 128u);
                    v = permute_fp8x16_for_qmma(ld_evict_last_u4(src + c, x_pol));
                }
                reinterpret_cast<uint4*>(smem.u.kloop.x[m])[c] = v;
                if (tid < kPrefillBM) {
                    smem.u.kloop.xsc[tid] = (tid < m_cnt)
                        ? __half2float(x_rot_sc_in[static_cast<uint64_t>(smem.tok[tid]) * kHBlocks128 + blk])
                        : 0.0f;
                }
            }
        };

        uint4 p_lo{}, p_hi{};
        prefetch_k128_supertile_regs<K2>(load_row, lane, pol, p_lo, p_hi);

#pragma unroll 1
        for (uint32_t blk = 0u; blk < kHBlocks128; ++blk) {
            load_x_block(blk);
            if (m_warp == 0u) {
                commit_k128_supertile_smem<K2>(sm_w, lane, p_lo, p_hi);
            }
            __syncthreads();
            if (m_warp == 0u && blk + 1u < kHBlocks128) {
                prefetch_k128_supertile_regs<K2>(load_row + static_cast<uint64_t>(blk + 1u) * kK128Words, lane, pol, p_lo, p_hi);
            }

            /* ---- GATE K128 ---- */
            float d[2][8];
#pragma unroll
            for (int lm = 0; lm < 2; ++lm) {
#pragma unroll
                for (int j = 0; j < 8; ++j) d[lm][j] = 0.0f;
            }
            if constexpr (FP8_TC) {
#pragma unroll
                for (uint32_t k32 = 0u; k32 < 4u; ++k32) {
                    uint32_t b_lo0, b_lo1, b_hi0, b_hi1;
                    decode_tile_lane_e4m3x4_pair<K2, kIsPmul1x>(sm_w + (2u * k32 + 0u) * kNW, a, a1, b0_shift, b_lo0, b_lo1);
                    decode_tile_lane_e4m3x4_pair<K2, kIsPmul1x>(sm_w + (2u * k32 + 1u) * kNW, a, a1, b0_shift, b_hi0, b_hi1);
                    const uint32_t k_off = k32 * 8u + tid4;
#pragma unroll
                    for (int lm = 0; lm < 2; ++lm) {
                        const uint32_t m0 = m_base_w + static_cast<uint32_t>(lm) * 16u + grp;
                        const uint32_t a0 = smem.u.kloop.x[m0][k_off];
                        const uint32_t a1_r = smem.u.kloop.x[m0 + 8u][k_off];
                        const uint32_t a2 = smem.u.kloop.x[m0][k_off + 4u];
                        const uint32_t a3 = smem.u.kloop.x[m0 + 8u][k_off + 4u];
                        mma_m16n8k32_e4m3_f32(d[lm][0], d[lm][1], d[lm][2], d[lm][3], a0, a1_r, a2, a3, b_lo0, b_hi0);
                        mma_m16n8k32_e4m3_f32(d[lm][4], d[lm][5], d[lm][6], d[lm][7], a0, a1_r, a2, a3, b_lo1, b_hi1);
                    }
                }
                const float gs = __half2float(g_su[blk]);
#pragma unroll
                for (int lm = 0; lm < 2; ++lm) {
                    const uint32_t m0 = m_base_w + static_cast<uint32_t>(lm) * 16u + grp;
                    const float sc0 = gs * smem.u.kloop.xsc[m0];
                    const float sc1 = gs * smem.u.kloop.xsc[m0 + 8u];
                    gt[lm][0] = fmaf(d[lm][0], sc0, gt[lm][0]); gt[lm][1] = fmaf(d[lm][1], sc0, gt[lm][1]);
                    gt[lm][2] = fmaf(d[lm][2], sc1, gt[lm][2]); gt[lm][3] = fmaf(d[lm][3], sc1, gt[lm][3]);
                    gt[lm][4] = fmaf(d[lm][4], sc0, gt[lm][4]); gt[lm][5] = fmaf(d[lm][5], sc0, gt[lm][5]);
                    gt[lm][6] = fmaf(d[lm][6], sc1, gt[lm][6]); gt[lm][7] = fmaf(d[lm][7], sc1, gt[lm][7]);
                }
            } else {
#pragma unroll
                for (uint32_t ti = 0u; ti < 8u; ++ti) {
                    uint32_t b0, b1, b2, b3;
                    decode_tile_lane_h2<K2, CB>(sm_w + ti * kNW, a, a1, b0_shift, b0, b1, b2, b3);
                    const uint32_t k_off = ti * 8u + tid4;
#pragma unroll
                    for (int lm = 0; lm < 2; ++lm) {
                        const uint32_t m0 = m_base_w + static_cast<uint32_t>(lm) * 16u + grp;
                        const uint32_t a0 = smem.u.kloop.x[m0][k_off];
                        const uint32_t a1_r = smem.u.kloop.x[m0 + 8u][k_off];
                        const uint32_t a2 = smem.u.kloop.x[m0][k_off + 4u];
                        const uint32_t a3 = smem.u.kloop.x[m0 + 8u][k_off + 4u];
                        mma_m16n8k16_f16_f32(d[lm][0], d[lm][1], d[lm][2], d[lm][3], a0, a1_r, a2, a3, b0, b1);
                        mma_m16n8k16_f16_f32(d[lm][4], d[lm][5], d[lm][6], d[lm][7], a0, a1_r, a2, a3, b2, b3);
                    }
                }
                const float gs = __half2float(g_su[blk]) * cb_sc;
#pragma unroll
                for (int lm = 0; lm < 2; ++lm) {
#pragma unroll
                    for (int j = 0; j < 8; ++j) gt[lm][j] = fmaf(d[lm][j], gs, gt[lm][j]);
                }
            }

            /* ---- UP K128 ---- */
            __syncthreads();
            if (m_warp == 1u) {
                commit_k128_supertile_smem<K2>(sm_w, lane, p_lo, p_hi);
            }
            __syncthreads();
            if (m_warp == 1u && blk + 1u < kHBlocks128) {
                prefetch_k128_supertile_regs<K2>(load_row + static_cast<uint64_t>(blk + 1u) * kK128Words, lane, pol, p_lo, p_hi);
            }

#pragma unroll
            for (int lm = 0; lm < 2; ++lm) {
#pragma unroll
                for (int j = 0; j < 8; ++j) d[lm][j] = 0.0f;
            }
            if constexpr (FP8_TC) {
#pragma unroll
                for (uint32_t k32 = 0u; k32 < 4u; ++k32) {
                    uint32_t b_lo0, b_lo1, b_hi0, b_hi1;
                    decode_tile_lane_e4m3x4_pair<K2, kIsPmul1x>(sm_w + (2u * k32 + 0u) * kNW, a, a1, b0_shift, b_lo0, b_lo1);
                    decode_tile_lane_e4m3x4_pair<K2, kIsPmul1x>(sm_w + (2u * k32 + 1u) * kNW, a, a1, b0_shift, b_hi0, b_hi1);
                    const uint32_t k_off = k32 * 8u + tid4;
#pragma unroll
                    for (int lm = 0; lm < 2; ++lm) {
                        const uint32_t m0 = m_base_w + static_cast<uint32_t>(lm) * 16u + grp;
                        const uint32_t a0 = smem.u.kloop.x[m0][k_off];
                        const uint32_t a1_r = smem.u.kloop.x[m0 + 8u][k_off];
                        const uint32_t a2 = smem.u.kloop.x[m0][k_off + 4u];
                        const uint32_t a3 = smem.u.kloop.x[m0 + 8u][k_off + 4u];
                        mma_m16n8k32_e4m3_f32(d[lm][0], d[lm][1], d[lm][2], d[lm][3], a0, a1_r, a2, a3, b_lo0, b_hi0);
                        mma_m16n8k32_e4m3_f32(d[lm][4], d[lm][5], d[lm][6], d[lm][7], a0, a1_r, a2, a3, b_lo1, b_hi1);
                    }
                }
                const float us = __half2float(u_su[blk]);
#pragma unroll
                for (int lm = 0; lm < 2; ++lm) {
                    const uint32_t m0 = m_base_w + static_cast<uint32_t>(lm) * 16u + grp;
                    const float sc0 = us * smem.u.kloop.xsc[m0];
                    const float sc1 = us * smem.u.kloop.xsc[m0 + 8u];
                    ut[lm][0] = fmaf(d[lm][0], sc0, ut[lm][0]); ut[lm][1] = fmaf(d[lm][1], sc0, ut[lm][1]);
                    ut[lm][2] = fmaf(d[lm][2], sc1, ut[lm][2]); ut[lm][3] = fmaf(d[lm][3], sc1, ut[lm][3]);
                    ut[lm][4] = fmaf(d[lm][4], sc0, ut[lm][4]); ut[lm][5] = fmaf(d[lm][5], sc0, ut[lm][5]);
                    ut[lm][6] = fmaf(d[lm][6], sc1, ut[lm][6]); ut[lm][7] = fmaf(d[lm][7], sc1, ut[lm][7]);
                }
            } else {
#pragma unroll
                for (uint32_t ti = 0u; ti < 8u; ++ti) {
                    uint32_t b0, b1, b2, b3;
                    decode_tile_lane_h2<K2, CB>(sm_w + ti * kNW, a, a1, b0_shift, b0, b1, b2, b3);
                    const uint32_t k_off = ti * 8u + tid4;
#pragma unroll
                    for (int lm = 0; lm < 2; ++lm) {
                        const uint32_t m0 = m_base_w + static_cast<uint32_t>(lm) * 16u + grp;
                        const uint32_t a0 = smem.u.kloop.x[m0][k_off];
                        const uint32_t a1_r = smem.u.kloop.x[m0 + 8u][k_off];
                        const uint32_t a2 = smem.u.kloop.x[m0][k_off + 4u];
                        const uint32_t a3 = smem.u.kloop.x[m0 + 8u][k_off + 4u];
                        mma_m16n8k16_f16_f32(d[lm][0], d[lm][1], d[lm][2], d[lm][3], a0, a1_r, a2, a3, b0, b1);
                        mma_m16n8k16_f16_f32(d[lm][4], d[lm][5], d[lm][6], d[lm][7], a0, a1_r, a2, a3, b2, b3);
                    }
                }
                const float us = __half2float(u_su[blk]) * cb_sc;
#pragma unroll
                for (int lm = 0; lm < 2; ++lm) {
#pragma unroll
                    for (int j = 0; j < 8; ++j) ut[lm][j] = fmaf(d[lm][j], us, ut[lm][j]);
                }
            }
            if (blk + 1u < kHBlocks128) __syncthreads();
        }

        /* Fused Epilogue: 2 halves of 32 rows (m_warp==0 then m_warp==1), all 16 warps process 2 rows each! */
        const uint32_t i_lane = n128 * 128u + lane * 4u;
        const uint64_t sv_off = static_cast<uint64_t>(e) * I + i_lane;
        const uint2 gsv_u = reinterpret_cast<const uint2*>(g_svh + sv_off)[0];
        const uint2 usv_u = reinterpret_cast<const uint2*>(u_svh + sv_off)[0];
        const uint2 dsu_u = reinterpret_cast<const uint2*>(down_suh + sv_off)[0];
        const float2 gs01 = __half22float2(u32_as_h2(gsv_u.x));
        const float2 gs23 = __half22float2(u32_as_h2(gsv_u.y));
        const float2 us01 = __half22float2(u32_as_h2(usv_u.x));
        const float2 us23 = __half22float2(u32_as_h2(usv_u.y));
        const float2 ds01 = __half22float2(u32_as_h2(dsu_u.x));
        const float2 ds23 = __half22float2(u32_as_h2(dsu_u.y));
        const uint32_t i_nb = I >> 7;
        const uint32_t cb_col = n_warp * 16u + tid4 * 2u;

#pragma unroll
        for (uint32_t hm = 0u; hm < 2u; ++hm) {
            const uint32_t m_off = hm * 32u;
            if (m_off >= m_cnt) break;
            __syncthreads();
            if (m_warp == hm) {
#pragma unroll
                for (uint32_t lm = 0u; lm < 2u; ++lm) {
                    const uint32_t r0 = lm * 16u + grp;
                    const uint32_t r1 = r0 + 8u;
                    smem.u.ep[0][r0][cb_col + 0u] = gt[lm][0]; smem.u.ep[0][r0][cb_col + 1u] = gt[lm][1];
                    smem.u.ep[0][r1][cb_col + 0u] = gt[lm][2]; smem.u.ep[0][r1][cb_col + 1u] = gt[lm][3];
                    smem.u.ep[0][r0][cb_col + 8u] = gt[lm][4]; smem.u.ep[0][r0][cb_col + 9u] = gt[lm][5];
                    smem.u.ep[0][r1][cb_col + 8u] = gt[lm][6]; smem.u.ep[0][r1][cb_col + 9u] = gt[lm][7];

                    smem.u.ep[1][r0][cb_col + 0u] = ut[lm][0]; smem.u.ep[1][r0][cb_col + 1u] = ut[lm][1];
                    smem.u.ep[1][r1][cb_col + 0u] = ut[lm][2]; smem.u.ep[1][r1][cb_col + 1u] = ut[lm][3];
                    smem.u.ep[1][r0][cb_col + 8u] = ut[lm][4]; smem.u.ep[1][r0][cb_col + 9u] = ut[lm][5];
                    smem.u.ep[1][r1][cb_col + 8u] = ut[lm][6]; smem.u.ep[1][r1][cb_col + 9u] = ut[lm][7];
                }
            }
            __syncthreads();

#pragma unroll
            for (uint32_t j = 0u; j < 2u; ++j) {
                const uint32_t r = warp + j * 16u;
                if (m_off + r < m_cnt) {
                    const float4 gv4 = reinterpret_cast<const float4*>(&smem.u.ep[0][r][lane * 4u])[0];
                    const float4 uv4 = reinterpret_cast<const float4*>(&smem.u.ep[1][r][lane * 4u])[0];
                    float g[4] = {gv4.x, gv4.y, gv4.z, gv4.w};
                    float u[4] = {uv4.x, uv4.y, uv4.z, uv4.w};
                    warp_had128(g, lane);
                    warp_had128(u, lane);
                    float m[4];
                    m[0] = trellis_fast_silu(g[0] * gs01.x) * (u[0] * us01.x) * ds01.x;
                    m[1] = trellis_fast_silu(g[1] * gs01.y) * (u[1] * us01.y) * ds01.y;
                    m[2] = trellis_fast_silu(g[2] * gs23.x) * (u[2] * us23.x) * ds23.x;
                    m[3] = trellis_fast_silu(g[3] * gs23.y) * (u[3] * us23.y) * ds23.y;
                    warp_had128(m, lane);

                    const uint64_t sorted_pos = static_cast<uint64_t>(m_beg + m_off + r);
                    if constexpr (!FP8_TC) {
                        uint2 out_h2;
                        out_h2.x = h2_as_u32(__floats2half2_rn(m[0], m[1]));
                        out_h2.y = h2_as_u32(__floats2half2_rn(m[2], m[3]));
                        __half* dst = static_cast<__half*>(mid_rot_out) + sorted_pos * I + i_lane;
                        st_evict_first_u2(dst, out_h2, pol_ef);
                    } else {
                        const float lmax = fmaxf(fmaxf(fabsf(m[0]), fabsf(m[1])), fmaxf(fabsf(m[2]), fabsf(m[3])));
                        const float bmax = warp_max_f32(lmax);
                        const float sc   = (bmax > 0.0f) ? (bmax * (1.0f / 448.0f)) : 1.0f;
                        const float inv  = (bmax > 0.0f) ? (448.0f * fast_rcp_f32(bmax)) : 0.0f;
                        uint8_t* dst = static_cast<uint8_t*>(mid_rot_out) + sorted_pos * I + i_lane;
                        st_evict_first_u32(dst, pack_f32x4_to_e4m3x4(m[0] * inv, m[1] * inv, m[2] * inv, m[3] * inv), pol_ef);
                        if (lane == 0u) {
                            mid_rot_sc_out[sorted_pos * i_nb + n128] = __float2half(sc);
                        }
                    }
                }
            }
        }
        if (sub + kPrefillBM < tile_cnt) __syncthreads();
    }
}

/* Stage 3: Grouped-Expert BM=64 BN=128 (256t = 1 M-warp x 8 N-warps) SMEM-Resident-Weight Trellis Down + red.global.add.v4.f32!
 *   - 2 CTAs/SM, 1.0x DRAM weight reads (24 KiB w_all in SMEM), 0 redundant decodes, 100% STACK:0 LOCAL:0! */
template <uint32_t K2, uint32_t CB, bool FP8_TC>
__global__ void __launch_bounds__(256, 2) moe_trellis_prefill_down_kernel(
    float* __restrict__ y_rot_f32,
    const void* __restrict__ mid_rot_in,
    const __half* __restrict__ mid_rot_sc_in,
    const MoeTrellisPrefillTile* __restrict__ tiles,
    const uint32_t* __restrict__ num_tiles,
    const uint32_t* __restrict__ sorted_tok,
    const float* __restrict__ sorted_w,
    const uint32_t* __restrict__ d_tiles,
    const __half* __restrict__ d_sv_block,
    uint32_t H)
{
    constexpr uint32_t kNW        = 4u * K2;
    constexpr uint32_t kK128Words = 8u * kNW;
    constexpr uint32_t kRowWords  = 4u * kK128Words; /* I = 512 = 4 K128 blocks */
    constexpr bool     kIsPmul1x  = (CB == MOE_TRELLIS_CB_PMUL1X_E4M3 || CB == MOE_TRELLIS_CB_PMUL1X_F16);

    const uint32_t band_n128 = 4u; /* 4 x 128 = 512 cols -> 8 MiB y_rot_f32 per band (100% L2-resident!) */
    const uint32_t tile_idx  = blockIdx.x >> 2;
    const uint32_t n128      = blockIdx.y * band_n128 + (blockIdx.x & 3u);
    if (tile_idx >= num_tiles[0] || n128 * 128u >= H) return;
    const uint4 td_u4 = reinterpret_cast<const uint4*>(tiles)[tile_idx];
    const uint32_t e        = td_u4.x;
    const uint32_t tile_beg = td_u4.y;
    const uint32_t tile_cnt = td_u4.z;
    if (tile_cnt == 0u) return;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5; /* 0..7: 1 n16 per warp -> BN=128 */
    const uint32_t lane = tid & 31u;
    const uint32_t grp  = lane >> 2;
    const uint32_t tid4 = lane & 3u;

    extern __shared__ uint8_t dyn_smem[];
    auto& smem = *reinterpret_cast<PrefillDnSmem<K2, FP8_TC>*>(dyn_smem);

    const uint32_t n16     = n128 * 8u + warp;
    const uint64_t row_off = (static_cast<uint64_t>(e) * (H >> 4) + n16) * kRowWords;
    const uint32_t* d_row  = d_tiles + row_off;
    const uint64_t  pol    = l2_evict_first_policy();
    const float     cb_sc  = FP8_TC ? 1.0f : codebook_post_scale<CB>();
    const float     sv     = __half2float(d_sv_block[static_cast<uint64_t>(e) * (H >> 7) + n128]) * cb_sc;

    /* Load ALL 4 K128 super-tiles of W_dn[e, n16] ONCE into SMEM (1.0x DRAM weight reads)! */
    {
        uint4 p_lo{}, p_hi{};
        prefetch_k128_supertile_regs<K2>(d_row, lane, pol, p_lo, p_hi);
#pragma unroll
        for (uint32_t b = 0u; b < kIBlocks128; ++b) {
            commit_k128_supertile_smem<K2>(smem.w_all[warp] + b * kK128Words, lane, p_lo, p_hi);
            if (b + 1u < kIBlocks128) {
                prefetch_k128_supertile_regs<K2>(d_row + static_cast<uint64_t>(b + 1u) * kK128Words, lane, pol, p_lo, p_hi);
            }
        }
    }

    uint32_t a, a1, b0_shift;
    lane_ring_offsets<K2>(lane, a, a1, b0_shift);
    const uint32_t h_base = n128 * 128u;
    const uint32_t cb_col = warp * 16u + tid4 * 2u;

#pragma unroll 1
    for (uint32_t sub = 0u; sub < tile_cnt; sub += kPrefillBM) {
        const uint32_t m_beg = tile_beg + sub;
        const uint32_t rem   = tile_cnt - sub;
        const uint32_t m_cnt = (rem < kPrefillBM) ? rem : kPrefillBM;

        if (tid < kPrefillBM) {
            if (tid < m_cnt) {
                smem.tok[tid] = sorted_tok[m_beg + tid];
                smem.rw[tid]  = sorted_w[m_beg + tid];
            } else {
                smem.tok[tid] = 0u;
                smem.rw[tid]  = 0.0f;
            }
        }
        __syncthreads();

        float acc[4][8];
#pragma unroll
        for (int lm = 0; lm < 4; ++lm) {
#pragma unroll
            for (int j = 0; j < 8; ++j) acc[lm][j] = 0.0f;
        }

        auto load_mid_block = [&](uint32_t blk) {
            if constexpr (!FP8_TC) {
                const __half* m_f16 = static_cast<const __half*>(mid_rot_in);
#pragma unroll
                for (uint32_t it = 0u; it < 4u; ++it) {
                    const uint32_t idx = tid + it * 256u;
                    const uint32_t m   = idx >> 4;
                    const uint32_t c   = idx & 15u;
                    uint4 v = make_uint4(0u, 0u, 0u, 0u);
                    if (m < m_cnt) {
                        const uint4* src = reinterpret_cast<const uint4*>(
                            m_f16 + static_cast<uint64_t>(m_beg + m) * kFixedI + blk * 128u);
                        v = src[c];
                    }
                    reinterpret_cast<uint4*>(smem.u.kloop.x[m])[c] = v;
                }
            } else {
                const uint8_t* m_fp8 = static_cast<const uint8_t*>(mid_rot_in);
#pragma unroll
                for (uint32_t it = 0u; it < 2u; ++it) {
                    const uint32_t idx = tid + it * 256u;
                    const uint32_t m   = idx >> 3;
                    const uint32_t c   = idx & 7u;
                    uint4 v = make_uint4(0u, 0u, 0u, 0u);
                    if (m < m_cnt) {
                        const uint4* src = reinterpret_cast<const uint4*>(
                            m_fp8 + static_cast<uint64_t>(m_beg + m) * kFixedI + blk * 128u);
                        v = permute_fp8x16_for_qmma(src[c]);
                    }
                    reinterpret_cast<uint4*>(smem.u.kloop.x[m])[c] = v;
                }
                if (tid < kPrefillBM) {
                    smem.u.kloop.xsc[tid] = (tid < m_cnt)
                        ? __half2float(mid_rot_sc_in[static_cast<uint64_t>(m_beg + tid) * kIBlocks128 + blk])
                        : 0.0f;
                }
            }
        };

#pragma unroll 1
        for (uint32_t blk = 0u; blk < kIBlocks128; ++blk) {
            load_mid_block(blk);
            __syncthreads();
            const uint32_t* sm_src = smem.w_all[warp] + blk * kK128Words;

            if constexpr (FP8_TC) {
                uint4 wr[4];
#pragma unroll
                for (uint32_t k32 = 0u; k32 < 4u; ++k32) {
                    uint32_t b_lo0, b_lo1, b_hi0, b_hi1;
                    decode_tile_lane_e4m3x4_pair<K2, kIsPmul1x>(sm_src + (2u * k32 + 0u) * kNW, a, a1, b0_shift, b_lo0, b_lo1);
                    decode_tile_lane_e4m3x4_pair<K2, kIsPmul1x>(sm_src + (2u * k32 + 1u) * kNW, a, a1, b0_shift, b_hi0, b_hi1);
                    wr[k32] = make_uint4(b_lo0, b_hi0, b_lo1, b_hi1);
                }
#pragma unroll
                for (int lm = 0; lm < 4; ++lm) {
                    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                    float d4 = 0.0f, d5 = 0.0f, d6 = 0.0f, d7 = 0.0f;
                    const uint32_t m0 = static_cast<uint32_t>(lm) * 16u + grp;
#pragma unroll
                    for (uint32_t k32 = 0u; k32 < 4u; ++k32) {
                        const uint32_t k_off = k32 * 8u + tid4;
                        const uint32_t a0 = smem.u.kloop.x[m0][k_off];
                        const uint32_t a1_r = smem.u.kloop.x[m0 + 8u][k_off];
                        const uint32_t a2 = smem.u.kloop.x[m0][k_off + 4u];
                        const uint32_t a3 = smem.u.kloop.x[m0 + 8u][k_off + 4u];
                        mma_m16n8k32_e4m3_f32(d0, d1, d2, d3, a0, a1_r, a2, a3, wr[k32].x, wr[k32].y);
                        mma_m16n8k32_e4m3_f32(d4, d5, d6, d7, a0, a1_r, a2, a3, wr[k32].z, wr[k32].w);
                    }
                    const float sc0 = smem.u.kloop.xsc[m0];
                    const float sc1 = smem.u.kloop.xsc[m0 + 8u];
                    acc[lm][0] = fmaf(d0, sc0, acc[lm][0]); acc[lm][1] = fmaf(d1, sc0, acc[lm][1]);
                    acc[lm][2] = fmaf(d2, sc1, acc[lm][2]); acc[lm][3] = fmaf(d3, sc1, acc[lm][3]);
                    acc[lm][4] = fmaf(d4, sc0, acc[lm][4]); acc[lm][5] = fmaf(d5, sc0, acc[lm][5]);
                    acc[lm][6] = fmaf(d6, sc1, acc[lm][6]); acc[lm][7] = fmaf(d7, sc1, acc[lm][7]);
                }
            } else {
#pragma unroll
                for (uint32_t ti = 0u; ti < 8u; ++ti) {
                    uint32_t b0, b1, b2, b3;
                    decode_tile_lane_h2<K2, CB>(sm_src + ti * kNW, a, a1, b0_shift, b0, b1, b2, b3);
                    const uint32_t k_off = ti * 8u + tid4;
#pragma unroll
                    for (int lm = 0; lm < 4; ++lm) {
                        const uint32_t m0 = static_cast<uint32_t>(lm) * 16u + grp;
                        const uint32_t a0 = smem.u.kloop.x[m0][k_off];
                        const uint32_t a1_r = smem.u.kloop.x[m0 + 8u][k_off];
                        const uint32_t a2 = smem.u.kloop.x[m0][k_off + 4u];
                        const uint32_t a3 = smem.u.kloop.x[m0 + 8u][k_off + 4u];
                        mma_m16n8k16_f16_f32(acc[lm][0], acc[lm][1], acc[lm][2], acc[lm][3], a0, a1_r, a2, a3, b0, b1);
                        mma_m16n8k16_f16_f32(acc[lm][4], acc[lm][5], acc[lm][6], acc[lm][7], a0, a1_r, a2, a3, b2, b3);
                    }
                }
            }
            if (blk + 1u < kIBlocks128) __syncthreads();
        }

        /* Vectorized 128-bit red.global.add.v4.f32 epilogue (4x fewer atomic transactions!) */
#pragma unroll
        for (uint32_t hm = 0u; hm < 2u; ++hm) {
            const uint32_t m_off = hm * 32u;
            if (m_off >= m_cnt) break;
            __syncthreads();
#pragma unroll
            for (uint32_t lm = 0u; lm < 2u; ++lm) {
                const uint32_t lmi = hm * 2u + lm;
                const uint32_t r0 = lm * 16u + grp;
                const uint32_t r1 = r0 + 8u;
                const float s0 = sv * smem.rw[m_off + r0];
                const float s1 = sv * smem.rw[m_off + r1];
                smem.u.ep[r0][cb_col + 0u] = acc[lmi][0] * s0; smem.u.ep[r0][cb_col + 1u] = acc[lmi][1] * s0;
                smem.u.ep[r1][cb_col + 0u] = acc[lmi][2] * s1; smem.u.ep[r1][cb_col + 1u] = acc[lmi][3] * s1;
                smem.u.ep[r0][cb_col + 8u] = acc[lmi][4] * s0; smem.u.ep[r0][cb_col + 9u] = acc[lmi][5] * s0;
                smem.u.ep[r1][cb_col + 8u] = acc[lmi][6] * s1; smem.u.ep[r1][cb_col + 9u] = acc[lmi][7] * s1;
            }
            __syncthreads();

#pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint32_t r = warp + j * 8u;
                if (m_off + r < m_cnt) {
                    const uint64_t dst_row = static_cast<uint64_t>(smem.tok[m_off + r]) * H + h_base;
                    const float4 v = reinterpret_cast<const float4*>(&smem.u.ep[r][lane * 4u])[0];
                    red_global_add_v4_f32(&y_rot_f32[dst_row + lane * 4u], v);
                }
            }
        }
        if (sub + kPrefillBM < tile_cnt) __syncthreads();
    }
}

/* ============================================================================
 * Sprint 38A V7 BM=256 Single-Pass Fused Gate+Up & Persistent-SMEM Down FP8-TC:
 *   1. Gate+Up V7 (BM=256, BN=128, 512t = 4 M-warps x 4 N-warps, 97.0 KiB SMEM):
 *        - Direct full-H QMMA.16832.F16 (250.6 TF, half acc regs -> 64 regs hold
 *          ALL 256 rows x 128 cols of BOTH Gate AND Up simultaneously, STACK:0!).
 *        - Decodes W_gate + W_up ONCE per 256 tokens -> 1.00x W decode at M=4096 Unif!
 *        - Double-buffered b_g/b_u (64 KiB) + double-buffered x[2][128][32] (32 KiB).
 *   2. Down V7 (BM=256, BN=128, 512t = 4 M-warps x 4 N-warps, 96.0 KiB SMEM):
 *        - Persistent 64 KiB SMEM b_fp8[4][8][4][32] holds ALL I=512 decoded W_down
 *          for the ENTIRE 256-token tile (decoded ONCE, 0 CTA barriers during decode!).
 *        - Epilogue overlays x[2][128][32] (32 KiB) so b_fp8 stays untouched across
 *          all 128-row m_sub chunks -> pure 250.7 TF QMMA.16832.F32!
 *        - Band-local L2-hot prescaled FP16 y_rot + per-band inv_had128 + L2 discard!
 * ============================================================================ */

constexpr float kPrefillYRotF16Prescale    = 0.5f;
constexpr float kPrefillYRotF16InvPrescale = 2.0f;

struct alignas(128) PrefillGuFp8V2Smem {
    union {
        struct {
            alignas(128) uint4    b_g[2][8][4][32]; /* 32,768 B: double-buffered K128 decoded Gate */
            alignas(128) uint4    b_u[2][8][4][32]; /* 32,768 B: double-buffered K128 decoded Up   */
            alignas(128) uint32_t x[2][128][32];    /* 32,768 B: double-buffered 128-row K128 XOR-swizzled X_fp8 */
        } kloop;
        alignas(128) float ep[2][32][132];          /* 33,792 B: fused Gate+Up 32-row H128 epilogue staging */
    } u;
    alignas(16) uint32_t tok[256];                  /*  1,024 B */
};
static_assert(sizeof(PrefillGuFp8V2Smem) <= 100352u, "PrefillGuFp8V2Smem exceeds SM121 dynamic SMEM budget");

struct alignas(128) PrefillDnFp8V2Smem {
    alignas(128) uint4 b_fp8[4][8][4][32];          /* 65,536 B: ALL I=512 decoded W_down (persistent across m_sub!) */
    union {
        alignas(128) uint32_t x[2][128][32];        /* 32,768 B: double-buffered 128-row K128 XOR-swizzled mid_rot_fp8 */
        struct {
            alignas(128) uint16_t f16[64][136];     /* 17,408 B */
            alignas(16)  uint32_t tok[128];         /*    512 B */
            alignas(16)  float    rw[128];          /*    512 B */
        } ep16;
        struct {
            alignas(128) float    f32[32][132];     /* 16,896 B */
            alignas(16)  uint32_t tok[128];         /*    512 B */
            alignas(16)  float    rw[128];          /*    512 B */
        } ep32;
    } u;
};
static_assert(sizeof(PrefillDnFp8V2Smem) <= 100352u, "PrefillDnFp8V2Smem exceeds SM121 dynamic SMEM budget");

template <uint32_t K2, bool IS_PMUL1X>
__global__ void __launch_bounds__(512, 1) moe_trellis_prefill_gate_up_fp8_v2_kernel(
    uint8_t* __restrict__ mid_rot_fp8,
    __half* __restrict__ mid_rot_sc,
    const uint8_t* __restrict__ x_rot_fp8,
    const __half* __restrict__ x_rot_sc,
    const MoeTrellisPrefillTile* __restrict__ tiles,
    const uint32_t* __restrict__ num_tiles,
    const uint32_t* __restrict__ sorted_tok,
    const uint32_t* __restrict__ g_tiles,
    const __half* __restrict__ g_su_block,
    const __half* __restrict__ g_svh,
    const uint32_t* __restrict__ u_tiles,
    const __half* __restrict__ u_su_block,
    const __half* __restrict__ u_svh,
    const __half* __restrict__ down_suh,
    uint32_t I)
{
    constexpr uint32_t kNW        = 4u * K2;
    constexpr uint32_t kK128Words = 8u * kNW;
    constexpr uint32_t kRowWords  = 16u * kK128Words;

    const uint32_t tile_idx = blockIdx.x;
    if (tile_idx >= num_tiles[0]) return;
    const uint4 td_u4 = reinterpret_cast<const uint4*>(tiles)[tile_idx];
    const uint32_t e        = td_u4.x;
    const uint32_t tile_beg = td_u4.y;
    const uint32_t m_cnt    = td_u4.z;
    const bool     evict_w  = (td_u4.w & 0x80000000u) != 0u;
    if (m_cnt == 0u) return;

    const uint32_t n128   = blockIdx.y;
    if (n128 * 128u >= I) return;

    const uint32_t tid      = threadIdx.x;
    const uint32_t warp     = tid >> 5;
    const uint32_t lane     = tid & 31u;
    const uint32_t m_warp   = warp >> 2;
    const uint32_t n_warp   = warp & 3u;
    const uint32_t grp      = lane >> 2;
    const uint32_t tid4     = lane & 3u;
    const uint32_t dec_n16  = warp >> 1;
    const uint32_t dec_half = warp & 1u;

    extern __shared__ uint8_t dyn_smem[];
    auto& smem = *reinterpret_cast<PrefillGuFp8V2Smem*>(dyn_smem);

    if (tid < 256u) {
        smem.tok[tid] = (tid < m_cnt) ? sorted_tok[tile_beg + tid] : 0u;
    }
    __syncthreads();

    const __half* g_su = g_su_block + static_cast<uint64_t>(e) * kHBlocks128;
    const __half* u_su = u_su_block + static_cast<uint64_t>(e) * kHBlocks128;
    float g_max_su = 0.0f, u_max_su = 0.0f;
#pragma unroll
    for (uint32_t b = 0u; b < kHBlocks128; ++b) {
        g_max_su = fmaxf(g_max_su, fabsf(__half2float(g_su[b])));
        u_max_su = fmaxf(u_max_su, fabsf(__half2float(u_su[b])));
    }
    const float g_inv_max = (g_max_su > 0.0f) ? fast_rcp_f32(g_max_su) : 0.0f;
    const float u_inv_max = (u_max_su > 0.0f) ? fast_rcp_f32(u_max_su) : 0.0f;

    const uint64_t pol_ef = l2_evict_first_policy();
    const uint64_t w_pol  = evict_w ? pol_ef : l2_evict_normal_policy();

    uint32_t a, a1, b0_shift;
    lane_ring_offsets<K2>(lane, a, a1, b0_shift);

    const uint64_t warp_w_off =
        (static_cast<uint64_t>(e) * (I >> 4) + n128 * 8u + dec_n16) * kRowWords +
        static_cast<uint64_t>(dec_half) * (4u * kNW);
    const uint32_t* g_base = g_tiles + warp_w_off;
    const uint32_t* u_base = u_tiles + warp_w_off;

    const uint32_t xm0 = tid >> 3;
    const uint32_t xm1 = xm0 + 64u;
    const uint32_t xc  = tid & 7u;
    const uint32_t x_sw0 = swiz_x_u4(xm0, xc) << 2;
    const uint32_t x_sw1 = swiz_x_u4(xm1, xc) << 2;

    const bool has_hi  = (m_cnt > 128u);
    auto issue_x_half = [&](uint32_t xbuf, uint32_t blk, uint32_t m_base) __attribute__((always_inline)) {
        const uint32_t r0 = m_base + xm0;
        const uint32_t r1 = m_base + xm1;
        const bool v0 = (r0 < m_cnt);
        const bool v1 = (r1 < m_cnt);
        const uint64_t boff = static_cast<uint64_t>(blk) * 128u + xc * 16u;
        const uint8_t* p0 = v0 ? (x_rot_fp8 + static_cast<uint64_t>(smem.tok[r0]) * kFixedH + boff) : x_rot_fp8;
        const uint8_t* p1 = v1 ? (x_rot_fp8 + static_cast<uint64_t>(smem.tok[r1]) * kFixedH + boff) : x_rot_fp8;
        cp_async_ca_16_z(&smem.u.kloop.x[xbuf][xm0][x_sw0], p0, v0);
        cp_async_ca_16_z(&smem.u.kloop.x[xbuf][xm1][x_sw1], p1, v1);
        cp_async_commit();
    };
    auto issue_x_lo = [&](uint32_t xbuf, uint32_t blk) __attribute__((always_inline)) { issue_x_half(xbuf, blk, 0u); };
    auto issue_x_hi = [&](uint32_t xbuf, uint32_t blk) __attribute__((always_inline)) { issue_x_half(xbuf, blk, 128u); };

    auto decode_w_inplace = [&](uint4 (&dst_b)[2][8][4][32], uint32_t stage, const uint4& p_reg, __half2 rel_h2) __attribute__((always_inline)) {
        uint32_t* sm_w = reinterpret_cast<uint32_t*>(&dst_b[stage][dec_n16][2u * dec_half][0]);
        commit_k64_halftile_smem<K2>(sm_w, lane, p_reg);
        uint32_t r0, r1, r2, r3, r4, r5, r6, r7;
        decode_tile_lane_e4m3x4_pair_scaled<K2, IS_PMUL1X>(sm_w + 0u * kNW, a, a1, b0_shift, rel_h2, r0, r2);
        decode_tile_lane_e4m3x4_pair_scaled<K2, IS_PMUL1X>(sm_w + 1u * kNW, a, a1, b0_shift, rel_h2, r1, r3);
        decode_tile_lane_e4m3x4_pair_scaled<K2, IS_PMUL1X>(sm_w + 2u * kNW, a, a1, b0_shift, rel_h2, r4, r6);
        decode_tile_lane_e4m3x4_pair_scaled<K2, IS_PMUL1X>(sm_w + 3u * kNW, a, a1, b0_shift, rel_h2, r5, r7);
        __syncwarp();
        dst_b[stage][dec_n16][2u * dec_half + 0u][lane] = make_uint4(r0, r1, r2, r3);
        dst_b[stage][dec_n16][2u * dec_half + 1u][lane] = make_uint4(r4, r5, r6, r7);
    };

    uint32_t gt[4][8];
    uint32_t ut[4][8];
#pragma unroll
    for (int lm = 0; lm < 4; ++lm) {
#pragma unroll
        for (int j = 0; j < 8; ++j) { gt[lm][j] = 0u; ut[lm][j] = 0u; }
    }

    const uint32_t nw0    = n_warp * 2u;
    const uint32_t ldm_r0 = m_warp * 16u + (lane & 15u);
    const uint32_t ldm_r1 = 64u + ldm_r0;
    const uint32_t ldm_c4 = lane >> 4;
    const bool has_m0     = (m_warp * 16u < m_cnt);
    const bool has_m1     = (64u + m_warp * 16u < m_cnt);
    const bool has_m2     = (128u + m_warp * 16u < m_cnt);
    const bool has_m3     = (192u + m_warp * 16u < m_cnt);

    auto run_half_qmma = [&](uint32_t w_st, uint32_t xbuf, int lm0, bool hm0, bool hm1) __attribute__((always_inline)) {
        if (!hm0) return;
#pragma unroll
        for (uint32_t k32 = 0u; k32 < 4u; ++k32) {
            const uint32_t c4 = 2u * k32 + ldm_c4;
            uint32_t a0, a1_r, a2, a3;
            ldmatrix_x4_b16(a0, a1_r, a2, a3, &smem.u.kloop.x[xbuf][ldm_r0][swiz_x_u4(ldm_r0, c4) << 2]);
            const uint4 bg0 = smem.u.kloop.b_g[w_st][nw0 + 0u][k32][lane];
            const uint4 bg1 = smem.u.kloop.b_g[w_st][nw0 + 1u][k32][lane];
            const uint4 bu0 = smem.u.kloop.b_u[w_st][nw0 + 0u][k32][lane];
            const uint4 bu1 = smem.u.kloop.b_u[w_st][nw0 + 1u][k32][lane];
            mma_m16n8k32_e4m3_f16(gt[lm0][0], gt[lm0][1], a0, a1_r, a2, a3, bg0.x, bg0.y);
            mma_m16n8k32_e4m3_f16(gt[lm0][2], gt[lm0][3], a0, a1_r, a2, a3, bg0.z, bg0.w);
            mma_m16n8k32_e4m3_f16(gt[lm0][4], gt[lm0][5], a0, a1_r, a2, a3, bg1.x, bg1.y);
            mma_m16n8k32_e4m3_f16(gt[lm0][6], gt[lm0][7], a0, a1_r, a2, a3, bg1.z, bg1.w);
            mma_m16n8k32_e4m3_f16(ut[lm0][0], ut[lm0][1], a0, a1_r, a2, a3, bu0.x, bu0.y);
            mma_m16n8k32_e4m3_f16(ut[lm0][2], ut[lm0][3], a0, a1_r, a2, a3, bu0.z, bu0.w);
            mma_m16n8k32_e4m3_f16(ut[lm0][4], ut[lm0][5], a0, a1_r, a2, a3, bu1.x, bu1.y);
            mma_m16n8k32_e4m3_f16(ut[lm0][6], ut[lm0][7], a0, a1_r, a2, a3, bu1.z, bu1.w);
            if (hm1) {
                ldmatrix_x4_b16(a0, a1_r, a2, a3, &smem.u.kloop.x[xbuf][ldm_r1][swiz_x_u4(ldm_r1, c4) << 2]);
                mma_m16n8k32_e4m3_f16(gt[lm0 + 1][0], gt[lm0 + 1][1], a0, a1_r, a2, a3, bg0.x, bg0.y);
                mma_m16n8k32_e4m3_f16(gt[lm0 + 1][2], gt[lm0 + 1][3], a0, a1_r, a2, a3, bg0.z, bg0.w);
                mma_m16n8k32_e4m3_f16(gt[lm0 + 1][4], gt[lm0 + 1][5], a0, a1_r, a2, a3, bg1.x, bg1.y);
                mma_m16n8k32_e4m3_f16(gt[lm0 + 1][6], gt[lm0 + 1][7], a0, a1_r, a2, a3, bg1.z, bg1.w);
                mma_m16n8k32_e4m3_f16(ut[lm0 + 1][0], ut[lm0 + 1][1], a0, a1_r, a2, a3, bu0.x, bu0.y);
                mma_m16n8k32_e4m3_f16(ut[lm0 + 1][2], ut[lm0 + 1][3], a0, a1_r, a2, a3, bu0.z, bu0.w);
                mma_m16n8k32_e4m3_f16(ut[lm0 + 1][4], ut[lm0 + 1][5], a0, a1_r, a2, a3, bu1.x, bu1.y);
                mma_m16n8k32_e4m3_f16(ut[lm0 + 1][6], ut[lm0 + 1][7], a0, a1_r, a2, a3, bu1.z, bu1.w);
            }
        }
    };

    uint4 pg_cur = prefetch_k64_halftile_reg<K2>(g_base, lane, w_pol);
    uint4 pu_cur = prefetch_k64_halftile_reg<K2>(u_base, lane, w_pol);
    issue_x_lo(0u, 0u);
    uint4 pg_nxt = prefetch_k64_halftile_reg<K2>(g_base + kK128Words, lane, w_pol);
    uint4 pu_nxt = prefetch_k64_halftile_reg<K2>(u_base + kK128Words, lane, w_pol);
    decode_w_inplace(smem.u.kloop.b_g, 0u, pg_cur, __float2half2_rn(__half2float(g_su[0]) * g_inv_max));
    decode_w_inplace(smem.u.kloop.b_u, 0u, pu_cur, __float2half2_rn(__half2float(u_su[0]) * u_inv_max));
    cp_async_wait<0>();
    __syncthreads();

    uint32_t st = 0u;
    if (!has_hi) {
        /* Fast BM<=128 path: 16 CTA barriers total for ALL H=2048! */
#pragma unroll 1
        for (uint32_t blk = 0u; blk < kHBlocks128; ++blk) {
            const uint32_t st1 = st ^ 1u;
            if (blk + 1u < kHBlocks128) {
                issue_x_lo(st1, blk + 1u);
                pg_cur = pg_nxt;
                pu_cur = pu_nxt;
                if (blk + 2u < kHBlocks128) {
                    const uint64_t w_off2 = static_cast<uint64_t>(blk + 2u) * kK128Words;
                    pg_nxt = prefetch_k64_halftile_reg<K2>(g_base + w_off2, lane, w_pol);
                    pu_nxt = prefetch_k64_halftile_reg<K2>(u_base + w_off2, lane, w_pol);
                }
                decode_w_inplace(smem.u.kloop.b_g, st1, pg_cur, __float2half2_rn(__half2float(g_su[blk + 1u]) * g_inv_max));
                decode_w_inplace(smem.u.kloop.b_u, st1, pu_cur, __float2half2_rn(__half2float(u_su[blk + 1u]) * u_inv_max));
            }
            run_half_qmma(st, st, 0, has_m0, has_m1);
            if (blk + 1u < kHBlocks128) {
                cp_async_wait<0>();
                __syncthreads();
                st = st1;
            }
        }
    } else {
        /* Full BM=256 path: decodes W_gate + W_up ONCE for ALL 256 tokens (zero extra barriers/128-rows)! */
        issue_x_hi(1u, 0u);
#pragma unroll 1
        for (uint32_t blk = 0u; blk < kHBlocks128; ++blk) {
            const uint32_t st1 = st ^ 1u;
            run_half_qmma(st, 0u, 0, has_m0, has_m1);
            cp_async_wait<0>();
            __syncthreads();
            if (blk + 1u < kHBlocks128) {
                issue_x_lo(0u, blk + 1u);
                pg_cur = pg_nxt;
                pu_cur = pu_nxt;
                if (blk + 2u < kHBlocks128) {
                    const uint64_t w_off2 = static_cast<uint64_t>(blk + 2u) * kK128Words;
                    pg_nxt = prefetch_k64_halftile_reg<K2>(g_base + w_off2, lane, w_pol);
                    pu_nxt = prefetch_k64_halftile_reg<K2>(u_base + w_off2, lane, w_pol);
                }
                decode_w_inplace(smem.u.kloop.b_g, st1, pg_cur, __float2half2_rn(__half2float(g_su[blk + 1u]) * g_inv_max));
                decode_w_inplace(smem.u.kloop.b_u, st1, pu_cur, __float2half2_rn(__half2float(u_su[blk + 1u]) * u_inv_max));
            }
            run_half_qmma(st, 1u, 2, has_m2, has_m3);
            if (blk + 1u < kHBlocks128) {
                cp_async_wait<0>();
                __syncthreads();
                st = st1;
                issue_x_hi(1u, blk + 1u);
            }
        }
    }

    /* Single-Pass Fused Epilogue: H128(g)*g_svh -> SiLU * (H128(u)*u_svh) * down_suh -> H128 -> Pre-Permuted FP8! */
    const uint32_t i_lane = n128 * 128u + lane * 4u;
    const uint64_t sv_off = static_cast<uint64_t>(e) * I + i_lane;
    const uint2 gsv_u = reinterpret_cast<const uint2*>(g_svh + sv_off)[0];
    const uint2 usv_u = reinterpret_cast<const uint2*>(u_svh + sv_off)[0];
    const uint2 dsu_u = reinterpret_cast<const uint2*>(down_suh + sv_off)[0];
    const float2 gs01 = __half22float2(u32_as_h2(gsv_u.x));
    const float2 gs23 = __half22float2(u32_as_h2(gsv_u.y));
    const float2 us01 = __half22float2(u32_as_h2(usv_u.x));
    const float2 us23 = __half22float2(u32_as_h2(usv_u.y));
    const float2 ds01 = __half22float2(u32_as_h2(dsu_u.x));
    const float2 ds23 = __half22float2(u32_as_h2(dsu_u.y));
    const uint32_t i_nb   = I >> 7;
    const uint32_t cb_col = n_warp * 32u + tid4 * 2u;
    const float* x_sc_f32 = reinterpret_cast<const float*>(x_rot_sc);

#pragma unroll 1
    for (uint32_t lm = 0u; lm < 4u; ++lm) {
        if (lm * 64u >= m_cnt) break;
        uint32_t gc[8], uc[8];
        if (lm == 0u) {
#pragma unroll
            for (int j = 0; j < 8; ++j) { gc[j] = gt[0][j]; uc[j] = ut[0][j]; }
        } else if (lm == 1u) {
#pragma unroll
            for (int j = 0; j < 8; ++j) { gc[j] = gt[1][j]; uc[j] = ut[1][j]; }
        } else if (lm == 2u) {
#pragma unroll
            for (int j = 0; j < 8; ++j) { gc[j] = gt[2][j]; uc[j] = ut[2][j]; }
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) { gc[j] = gt[3][j]; uc[j] = ut[3][j]; }
        }
#pragma unroll 1
        for (uint32_t hm = 0u; hm < 2u; ++hm) {
            const uint32_t m_off = lm * 64u + hm * 32u;
            if (m_off >= m_cnt) break;
            __syncthreads();
            if ((m_warp >> 1) == hm) {
                const uint32_t r0 = (m_warp & 1u) * 16u + grp;
                const uint32_t r1 = r0 + 8u;
                const float x0 = (m_off + r0 < m_cnt) ? __ldg(&x_sc_f32[smem.tok[m_off + r0]]) : 0.0f;
                const float x1 = (m_off + r1 < m_cnt) ? __ldg(&x_sc_f32[smem.tok[m_off + r1]]) : 0.0f;
                const float g0 = g_max_su * x0, g1 = g_max_su * x1;
                const float u0 = u_max_su * x0, u1 = u_max_su * x1;
                auto store_ep_h2 = [&](uint32_t buf, uint32_t r, uint32_t c, uint32_t h2u, float s) __attribute__((always_inline)) {
                    const float2 f = __half22float2(u32_as_h2(h2u));
                    smem.u.ep[buf][r][c + 0u] = f.x * s;
                    smem.u.ep[buf][r][c + 1u] = f.y * s;
                };
                store_ep_h2(0u, r0, cb_col +  0u, gc[0], g0); store_ep_h2(0u, r1, cb_col +  0u, gc[1], g1);
                store_ep_h2(0u, r0, cb_col +  8u, gc[2], g0); store_ep_h2(0u, r1, cb_col +  8u, gc[3], g1);
                store_ep_h2(0u, r0, cb_col + 16u, gc[4], g0); store_ep_h2(0u, r1, cb_col + 16u, gc[5], g1);
                store_ep_h2(0u, r0, cb_col + 24u, gc[6], g0); store_ep_h2(0u, r1, cb_col + 24u, gc[7], g1);
                store_ep_h2(1u, r0, cb_col +  0u, uc[0], u0); store_ep_h2(1u, r1, cb_col +  0u, uc[1], u1);
                store_ep_h2(1u, r0, cb_col +  8u, uc[2], u0); store_ep_h2(1u, r1, cb_col +  8u, uc[3], u1);
                store_ep_h2(1u, r0, cb_col + 16u, uc[4], u0); store_ep_h2(1u, r1, cb_col + 16u, uc[5], u1);
                store_ep_h2(1u, r0, cb_col + 24u, uc[6], u0); store_ep_h2(1u, r1, cb_col + 24u, uc[7], u1);
            }
            __syncthreads();
#pragma unroll 1
            for (uint32_t j = 0u; j < 2u; ++j) {
                const uint32_t r = warp + j * 16u;
                if (m_off + r < m_cnt) {
                    const float4 gv4 = reinterpret_cast<const float4*>(&smem.u.ep[0][r][lane * 4u])[0];
                    const float4 uv4 = reinterpret_cast<const float4*>(&smem.u.ep[1][r][lane * 4u])[0];
                    float g[4] = {gv4.x, gv4.y, gv4.z, gv4.w};
                    float u[4] = {uv4.x, uv4.y, uv4.z, uv4.w};
                    warp_had128(g, lane);
                    warp_had128(u, lane);
                    float m[4];
                    m[0] = trellis_fast_silu(g[0] * gs01.x) * (u[0] * us01.x) * ds01.x;
                    m[1] = trellis_fast_silu(g[1] * gs01.y) * (u[1] * us01.y) * ds01.y;
                    m[2] = trellis_fast_silu(g[2] * gs23.x) * (u[2] * us23.x) * ds23.x;
                    m[3] = trellis_fast_silu(g[3] * gs23.y) * (u[3] * us23.y) * ds23.y;
                    warp_had128(m, lane);

                    const float lmax = fmaxf(fmaxf(fabsf(m[0]), fabsf(m[1])), fmaxf(fabsf(m[2]), fabsf(m[3])));
                    const float bmax = warp_max_f32(lmax);
                    const float sc   = (bmax > 0.0f) ? (bmax * (1.0f / 448.0f)) : 1.0f;
                    const float inv  = (bmax > 0.0f) ? (448.0f * fast_rcp_f32(bmax)) : 0.0f;
                    const uint32_t q = warp_prepermute_fp8x4_for_qmma(
                        pack_f32x4_to_e4m3x4(m[0] * inv, m[1] * inv, m[2] * inv, m[3] * inv), lane);

                    const uint64_t sorted_pos = static_cast<uint64_t>(tile_beg + m_off + r);
                    st_evict_first_u32(mid_rot_fp8 + sorted_pos * I + i_lane, q, pol_ef);
                    if (lane == 0u) {
                        mid_rot_sc[sorted_pos * i_nb + n128] = __float2half(sc);
                    }
                }
            }
        }
    }
}

template <uint32_t K2, bool IS_PMUL1X, bool Y_ROT_F16>
__global__ void __launch_bounds__(512, 1) moe_trellis_prefill_down_fp8_v2_kernel(
    void* __restrict__ y_rot_out,
    const uint8_t* __restrict__ mid_rot_fp8,
    const __half* __restrict__ mid_rot_sc,
    const MoeTrellisPrefillTile* __restrict__ tiles,
    const uint32_t* __restrict__ num_tiles,
    const uint32_t* __restrict__ sorted_tok,
    const float* __restrict__ sorted_w,
    const uint32_t* __restrict__ d_tiles,
    const __half* __restrict__ d_sv_block,
    uint32_t H,
    uint32_t band_idx,
    uint32_t band_n128)
{
    constexpr uint32_t kNW        = 4u * K2;
    constexpr uint32_t kK128Words = 8u * kNW;
    constexpr uint32_t kRowWords  = 4u * kK128Words; /* I = 512 = 4 K128 blocks */

    const uint32_t tile_idx = blockIdx.x / band_n128;
    const uint32_t local_n  = blockIdx.x - tile_idx * band_n128;
    const uint32_t n128     = band_idx * band_n128 + local_n;
    if (tile_idx >= num_tiles[0] || n128 * 128u >= H) return;

    const uint4 td_u4 = reinterpret_cast<const uint4*>(tiles)[tile_idx];
    const uint32_t e        = td_u4.x;
    const uint32_t tile_beg = td_u4.y;
    const uint32_t tile_cnt = td_u4.z;
    const bool     evict_w  = (td_u4.w & 0x80000000u) != 0u;
    if (tile_cnt == 0u) return;

    const uint32_t tid      = threadIdx.x;
    const uint32_t warp     = tid >> 5;
    const uint32_t lane     = tid & 31u;
    const uint32_t m_warp   = warp >> 2;
    const uint32_t n_warp   = warp & 3u;
    const uint32_t grp      = lane >> 2;
    const uint32_t tid4     = lane & 3u;
    const uint32_t dec_n16  = warp >> 1;
    const uint32_t dec_half = warp & 1u;

    extern __shared__ uint8_t dyn_smem[];
    auto& smem = *reinterpret_cast<PrefillDnFp8V2Smem*>(dyn_smem);

    const float sv = __half2float(d_sv_block[static_cast<uint64_t>(e) * (H >> 7) + n128]) *
                     (Y_ROT_F16 ? kPrefillYRotF16Prescale : 1.0f);

    const uint64_t w_pol = evict_w ? l2_evict_first_policy() : l2_evict_normal_policy();
    const uint64_t warp_w_off =
        (static_cast<uint64_t>(e) * (H >> 4) + n128 * 8u + dec_n16) * kRowWords +
        static_cast<uint64_t>(dec_half) * (4u * kNW);
    const uint32_t* d_base = d_tiles + warp_w_off;

    uint32_t a, a1, b0_shift;
    lane_ring_offsets<K2>(lane, a, a1, b0_shift);

    const uint32_t xm0   = tid >> 3;
    const uint32_t xm1   = xm0 + 64u;
    const uint32_t xc    = tid & 7u;
    const uint32_t x_sw0 = swiz_x_u4(xm0, xc) << 2;
    const uint32_t x_sw1 = swiz_x_u4(xm1, xc) << 2;

    auto issue_mid_k128 = [&](uint32_t stage, uint32_t m_sub, uint32_t cur_m, uint32_t blk) __attribute__((always_inline)) {
        const bool v0 = (xm0 < cur_m);
        const bool v1 = (xm1 < cur_m);
        const uint64_t boff = static_cast<uint64_t>(blk) * 128u + xc * 16u;
        const uint8_t* p0 = v0 ? (mid_rot_fp8 + static_cast<uint64_t>(tile_beg + m_sub + xm0) * kFixedI + boff) : mid_rot_fp8;
        const uint8_t* p1 = v1 ? (mid_rot_fp8 + static_cast<uint64_t>(tile_beg + m_sub + xm1) * kFixedI + boff) : mid_rot_fp8;
        cp_async_ca_16_z(&smem.u.x[stage][xm0][x_sw0], p0, v0);
        cp_async_ca_16_z(&smem.u.x[stage][xm1][x_sw1], p1, v1);
        cp_async_commit();
    };

    /* Phase 1: Decode ALL I=512 (4 K128 blocks) of W_down ONCE into persistent 64 KiB SMEM (0 CTA barriers!),
     * overlapped with cp.async of the first 128-row mid_rot_fp8 chunk! */
    const uint32_t first_m = (tile_cnt < 128u) ? tile_cnt : 128u;
    issue_mid_k128(0u, 0u, first_m, 0u);
    {
        uint4 p_cur = prefetch_k64_halftile_reg<K2>(d_base, lane, w_pol);
#pragma unroll
        for (uint32_t blk = 0u; blk < kIBlocks128; ++blk) {
            uint4 p_nxt = make_uint4(0u, 0u, 0u, 0u);
            if (blk + 1u < kIBlocks128) {
                p_nxt = prefetch_k64_halftile_reg<K2>(d_base + static_cast<uint64_t>(blk + 1u) * kK128Words, lane, w_pol);
            }
            uint32_t* sm_w = reinterpret_cast<uint32_t*>(&smem.b_fp8[blk][dec_n16][2u * dec_half][0]);
            commit_k64_halftile_smem<K2>(sm_w, lane, p_cur);
            uint32_t r0, r1, r2, r3, r4, r5, r6, r7;
            decode_tile_lane_e4m3x4_pair<K2, IS_PMUL1X>(sm_w + 0u * kNW, a, a1, b0_shift, r0, r2);
            decode_tile_lane_e4m3x4_pair<K2, IS_PMUL1X>(sm_w + 1u * kNW, a, a1, b0_shift, r1, r3);
            decode_tile_lane_e4m3x4_pair<K2, IS_PMUL1X>(sm_w + 2u * kNW, a, a1, b0_shift, r4, r6);
            decode_tile_lane_e4m3x4_pair<K2, IS_PMUL1X>(sm_w + 3u * kNW, a, a1, b0_shift, r5, r7);
            __syncwarp();
            smem.b_fp8[blk][dec_n16][2u * dec_half + 0u][lane] = make_uint4(r0, r1, r2, r3);
            smem.b_fp8[blk][dec_n16][2u * dec_half + 1u][lane] = make_uint4(r4, r5, r6, r7);
            p_cur = p_nxt;
        }
    }

    const uint32_t nw0        = n_warp * 2u;
    const uint32_t ldm_r0     = m_warp * 16u + (lane & 15u);
    const uint32_t ldm_r1     = 64u + ldm_r0;
    const uint32_t ldm_c4     = lane >> 4;
    const uint32_t cb_col     = n_warp * 32u + tid4 * 2u;
    const uint32_t out_stride = Y_ROT_F16 ? (band_n128 << 7) : H;
    const uint32_t out_col0   = Y_ROT_F16 ? (local_n << 7) : (n128 << 7);

    /* Phase 2: Loop over 128-row chunks (1 iter at M=4096 Unif, 2 iters at M=8192) with ZERO W re-decode! */
#pragma unroll 1
    for (uint32_t m_sub = 0u; m_sub < tile_cnt; m_sub += 128u) {
        const uint32_t m_cnt  = (tile_cnt - m_sub < 128u) ? (tile_cnt - m_sub) : 128u;
        const bool     has_m0 = (m_warp * 16u < m_cnt);
        const bool     has_m1 = (64u + m_warp * 16u < m_cnt);

        if (m_sub > 0u) {
            __syncthreads();
            issue_mid_k128(0u, m_sub, m_cnt, 0u);
        }
        cp_async_wait<0>();
        __syncthreads();

        float acc[2][16];
#pragma unroll
        for (int lm = 0; lm < 2; ++lm) {
#pragma unroll
            for (int j = 0; j < 16; ++j) acc[lm][j] = 0.0f;
        }

        uint32_t st = 0u;
#pragma unroll
        for (uint32_t blk = 0u; blk < kIBlocks128; ++blk) {
            const uint32_t st1 = st ^ 1u;
            if (blk + 1u < kIBlocks128) {
                issue_mid_k128(st1, m_sub, m_cnt, blk + 1u);
            }

            if (has_m0) {
                float d0[16], d1[16];
#pragma unroll
                for (int j = 0; j < 16; ++j) { d0[j] = 0.0f; d1[j] = 0.0f; }

#pragma unroll
                for (uint32_t k32 = 0u; k32 < 4u; ++k32) {
                    const uint32_t c4 = 2u * k32 + ldm_c4;
                    const uint4 b0 = smem.b_fp8[blk][nw0 + 0u][k32][lane];
                    const uint4 b1 = smem.b_fp8[blk][nw0 + 1u][k32][lane];
                    {
                        uint32_t a0, a1_r, a2, a3;
                        ldmatrix_x4_b16(a0, a1_r, a2, a3, &smem.u.x[st][ldm_r0][swiz_x_u4(ldm_r0, c4) << 2]);
                        mma_m16n8k32_e4m3_f32(d0[ 0], d0[ 1], d0[ 2], d0[ 3], a0, a1_r, a2, a3, b0.x, b0.y);
                        mma_m16n8k32_e4m3_f32(d0[ 4], d0[ 5], d0[ 6], d0[ 7], a0, a1_r, a2, a3, b0.z, b0.w);
                        mma_m16n8k32_e4m3_f32(d0[ 8], d0[ 9], d0[10], d0[11], a0, a1_r, a2, a3, b1.x, b1.y);
                        mma_m16n8k32_e4m3_f32(d0[12], d0[13], d0[14], d0[15], a0, a1_r, a2, a3, b1.z, b1.w);
                    }
                    if (has_m1) {
                        uint32_t a0, a1_r, a2, a3;
                        ldmatrix_x4_b16(a0, a1_r, a2, a3, &smem.u.x[st][ldm_r1][swiz_x_u4(ldm_r1, c4) << 2]);
                        mma_m16n8k32_e4m3_f32(d1[ 0], d1[ 1], d1[ 2], d1[ 3], a0, a1_r, a2, a3, b0.x, b0.y);
                        mma_m16n8k32_e4m3_f32(d1[ 4], d1[ 5], d1[ 6], d1[ 7], a0, a1_r, a2, a3, b0.z, b0.w);
                        mma_m16n8k32_e4m3_f32(d1[ 8], d1[ 9], d1[10], d1[11], a0, a1_r, a2, a3, b1.x, b1.y);
                        mma_m16n8k32_e4m3_f32(d1[12], d1[13], d1[14], d1[15], a0, a1_r, a2, a3, b1.z, b1.w);
                    }
                }
                {
                    const uint32_t m0 = m_warp * 16u + grp;
                    const float sc0 = (m0 < m_cnt) ? __half2float(__ldg(&mid_rot_sc[static_cast<uint64_t>(tile_beg + m_sub + m0) * kIBlocks128 + blk])) : 0.0f;
                    const float sc1 = (m0 + 8u < m_cnt) ? __half2float(__ldg(&mid_rot_sc[static_cast<uint64_t>(tile_beg + m_sub + m0 + 8u) * kIBlocks128 + blk])) : 0.0f;
                    acc[0][ 0] = fmaf(d0[ 0], sc0, acc[0][ 0]); acc[0][ 1] = fmaf(d0[ 1], sc0, acc[0][ 1]);
                    acc[0][ 2] = fmaf(d0[ 2], sc1, acc[0][ 2]); acc[0][ 3] = fmaf(d0[ 3], sc1, acc[0][ 3]);
                    acc[0][ 4] = fmaf(d0[ 4], sc0, acc[0][ 4]); acc[0][ 5] = fmaf(d0[ 5], sc0, acc[0][ 5]);
                    acc[0][ 6] = fmaf(d0[ 6], sc1, acc[0][ 6]); acc[0][ 7] = fmaf(d0[ 7], sc1, acc[0][ 7]);
                    acc[0][ 8] = fmaf(d0[ 8], sc0, acc[0][ 8]); acc[0][ 9] = fmaf(d0[ 9], sc0, acc[0][ 9]);
                    acc[0][10] = fmaf(d0[10], sc1, acc[0][10]); acc[0][11] = fmaf(d0[11], sc1, acc[0][11]);
                    acc[0][12] = fmaf(d0[12], sc0, acc[0][12]); acc[0][13] = fmaf(d0[13], sc0, acc[0][13]);
                    acc[0][14] = fmaf(d0[14], sc1, acc[0][14]); acc[0][15] = fmaf(d0[15], sc1, acc[0][15]);
                }
                if (has_m1) {
                    const uint32_t m0 = 64u + m_warp * 16u + grp;
                    const float sc0 = (m0 < m_cnt) ? __half2float(__ldg(&mid_rot_sc[static_cast<uint64_t>(tile_beg + m_sub + m0) * kIBlocks128 + blk])) : 0.0f;
                    const float sc1 = (m0 + 8u < m_cnt) ? __half2float(__ldg(&mid_rot_sc[static_cast<uint64_t>(tile_beg + m_sub + m0 + 8u) * kIBlocks128 + blk])) : 0.0f;
                    acc[1][ 0] = fmaf(d1[ 0], sc0, acc[1][ 0]); acc[1][ 1] = fmaf(d1[ 1], sc0, acc[1][ 1]);
                    acc[1][ 2] = fmaf(d1[ 2], sc1, acc[1][ 2]); acc[1][ 3] = fmaf(d1[ 3], sc1, acc[1][ 3]);
                    acc[1][ 4] = fmaf(d1[ 4], sc0, acc[1][ 4]); acc[1][ 5] = fmaf(d1[ 5], sc0, acc[1][ 5]);
                    acc[1][ 6] = fmaf(d1[ 6], sc1, acc[1][ 6]); acc[1][ 7] = fmaf(d1[ 7], sc1, acc[1][ 7]);
                    acc[1][ 8] = fmaf(d1[ 8], sc0, acc[1][ 8]); acc[1][ 9] = fmaf(d1[ 9], sc0, acc[1][ 9]);
                    acc[1][10] = fmaf(d1[10], sc1, acc[1][10]); acc[1][11] = fmaf(d1[11], sc1, acc[1][11]);
                    acc[1][12] = fmaf(d1[12], sc0, acc[1][12]); acc[1][13] = fmaf(d1[13], sc0, acc[1][13]);
                    acc[1][14] = fmaf(d1[14], sc1, acc[1][14]); acc[1][15] = fmaf(d1[15], sc1, acc[1][15]);
                }
            }

            if (blk + 1u < kIBlocks128) {
                cp_async_wait<0>();
                __syncthreads();
                st = st1;
            }
        }

        if constexpr (Y_ROT_F16) {
            __half* y_f16 = static_cast<__half*>(y_rot_out);
            const uint32_t sub_t = lane >> 4;
            const uint32_t c0    = (lane & 15u) * 8u;
            __syncthreads();
            if (tid < 128u) {
                if (tid < m_cnt) {
                    smem.u.ep16.tok[tid] = sorted_tok[tile_beg + m_sub + tid];
                    smem.u.ep16.rw[tid]  = sorted_w[tile_beg + m_sub + tid] * sv;
                } else {
                    smem.u.ep16.tok[tid] = 0u;
                    smem.u.ep16.rw[tid]  = 0.0f;
                }
            }
#pragma unroll
            for (uint32_t lm = 0u; lm < 2u; ++lm) {
                const uint32_t m_off = lm * 64u;
                if (m_off >= m_cnt) break;
                __syncthreads();
                const uint32_t r0 = m_warp * 16u + grp;
                const uint32_t r1 = r0 + 8u;
                const float s0 = smem.u.ep16.rw[m_off + r0];
                const float s1 = smem.u.ep16.rw[m_off + r1];
                *reinterpret_cast<uint32_t*>(&smem.u.ep16.f16[r0][cb_col +  0u]) = h2_as_u32(__floats2half2_rn(acc[lm][ 0] * s0, acc[lm][ 1] * s0));
                *reinterpret_cast<uint32_t*>(&smem.u.ep16.f16[r1][cb_col +  0u]) = h2_as_u32(__floats2half2_rn(acc[lm][ 2] * s1, acc[lm][ 3] * s1));
                *reinterpret_cast<uint32_t*>(&smem.u.ep16.f16[r0][cb_col +  8u]) = h2_as_u32(__floats2half2_rn(acc[lm][ 4] * s0, acc[lm][ 5] * s0));
                *reinterpret_cast<uint32_t*>(&smem.u.ep16.f16[r1][cb_col +  8u]) = h2_as_u32(__floats2half2_rn(acc[lm][ 6] * s1, acc[lm][ 7] * s1));
                *reinterpret_cast<uint32_t*>(&smem.u.ep16.f16[r0][cb_col + 16u]) = h2_as_u32(__floats2half2_rn(acc[lm][ 8] * s0, acc[lm][ 9] * s0));
                *reinterpret_cast<uint32_t*>(&smem.u.ep16.f16[r1][cb_col + 16u]) = h2_as_u32(__floats2half2_rn(acc[lm][10] * s1, acc[lm][11] * s1));
                *reinterpret_cast<uint32_t*>(&smem.u.ep16.f16[r0][cb_col + 24u]) = h2_as_u32(__floats2half2_rn(acc[lm][12] * s0, acc[lm][13] * s0));
                *reinterpret_cast<uint32_t*>(&smem.u.ep16.f16[r1][cb_col + 24u]) = h2_as_u32(__floats2half2_rn(acc[lm][14] * s1, acc[lm][15] * s1));
                __syncthreads();
#pragma unroll
                for (uint32_t j = 0u; j < 2u; ++j) {
                    const uint32_t r = j * 32u + warp * 2u + sub_t;
                    if (m_off + r < m_cnt) {
                        const uint64_t dst_off = static_cast<uint64_t>(smem.u.ep16.tok[m_off + r]) * out_stride + out_col0 + c0;
                        const uint4 v = *reinterpret_cast<const uint4*>(&smem.u.ep16.f16[r][c0]);
                        red_global_add_v4_f16x2(y_f16 + dst_off, v);
                    }
                }
            }
        } else {
            float* y_f32 = static_cast<float*>(y_rot_out);
            __syncthreads();
            if (tid < 128u) {
                if (tid < m_cnt) {
                    smem.u.ep32.tok[tid] = sorted_tok[tile_beg + m_sub + tid];
                    smem.u.ep32.rw[tid]  = sorted_w[tile_beg + m_sub + tid] * sv;
                } else {
                    smem.u.ep32.tok[tid] = 0u;
                    smem.u.ep32.rw[tid]  = 0.0f;
                }
            }
#pragma unroll
            for (uint32_t lm = 0u; lm < 2u; ++lm) {
#pragma unroll 1
                for (uint32_t hm = 0u; hm < 2u; ++hm) {
                    const uint32_t m_off = lm * 64u + hm * 32u;
                    if (m_off >= m_cnt) break;
                    __syncthreads();
                    if ((m_warp >> 1) == hm) {
                        const uint32_t r0 = (m_warp & 1u) * 16u + grp;
                        const uint32_t r1 = r0 + 8u;
                        const float s0 = smem.u.ep32.rw[m_off + r0];
                        const float s1 = smem.u.ep32.rw[m_off + r1];
                        smem.u.ep32.f32[r0][cb_col +  0u] = acc[lm][ 0] * s0; smem.u.ep32.f32[r0][cb_col +  1u] = acc[lm][ 1] * s0;
                        smem.u.ep32.f32[r1][cb_col +  0u] = acc[lm][ 2] * s1; smem.u.ep32.f32[r1][cb_col +  1u] = acc[lm][ 3] * s1;
                        smem.u.ep32.f32[r0][cb_col +  8u] = acc[lm][ 4] * s0; smem.u.ep32.f32[r0][cb_col +  9u] = acc[lm][ 5] * s0;
                        smem.u.ep32.f32[r1][cb_col +  8u] = acc[lm][ 6] * s1; smem.u.ep32.f32[r1][cb_col +  9u] = acc[lm][ 7] * s1;
                        smem.u.ep32.f32[r0][cb_col + 16u] = acc[lm][ 8] * s0; smem.u.ep32.f32[r0][cb_col + 17u] = acc[lm][ 9] * s0;
                        smem.u.ep32.f32[r1][cb_col + 16u] = acc[lm][10] * s1; smem.u.ep32.f32[r1][cb_col + 17u] = acc[lm][11] * s1;
                        smem.u.ep32.f32[r0][cb_col + 24u] = acc[lm][12] * s0; smem.u.ep32.f32[r0][cb_col + 25u] = acc[lm][13] * s0;
                        smem.u.ep32.f32[r1][cb_col + 24u] = acc[lm][14] * s1; smem.u.ep32.f32[r1][cb_col + 25u] = acc[lm][15] * s1;
                    }
                    __syncthreads();
#pragma unroll 1
                    for (uint32_t j = 0u; j < 2u; ++j) {
                        const uint32_t r = warp + j * 16u;
                        if (m_off + r < m_cnt) {
                            const uint64_t dst_off = static_cast<uint64_t>(smem.u.ep32.tok[m_off + r]) * out_stride + out_col0 + lane * 4u;
                            const float4 v = reinterpret_cast<const float4*>(&smem.u.ep32.f32[r][lane * 4u])[0];
                            red_global_add_v4_f32(y_f32 + dst_off, v);
                        }
                    }
                }
            }
        }
    }
}

/* Per-band inverse H128 * signs_out from L2-hot prescaled FP16 y_rot_band -> d_Y_bf16 / d_Y_f32 (+ L2 discard!). */
__global__ void __launch_bounds__(128) moe_trellis_prefill_inv_had128_band_f16_kernel(
    __nv_bfloat16* __restrict__ Y_bf16,
    float* __restrict__ Y_f32,
    const __half* __restrict__ y_rot_band_f16,
    uint32_t total_blocks,
    uint32_t H,
    uint32_t band_col0,
    uint32_t band_cols,
    uint32_t sign_seed_out,
    bool     discard_l2)
{
    const uint32_t warp_id = blockIdx.x * 4u + (threadIdx.x >> 5);
    if (warp_id >= total_blocks) return;
    const uint32_t lane   = threadIdx.x & 31u;
    const uint32_t nb     = band_cols >> 7;
    const uint32_t tok    = warp_id / nb;
    const uint32_t blk    = warp_id - tok * nb;
    const uint32_t loc_h0 = blk * 128u + lane * 4u;
    const uint32_t h0     = band_col0 + loc_h0;
    const uint64_t in_off = static_cast<uint64_t>(tok) * band_cols + loc_h0;
    const uint64_t out_off = static_cast<uint64_t>(tok) * H + h0;

    const uint2 raw  = reinterpret_cast<const uint2*>(y_rot_band_f16 + in_off)[0];
    const float2 f01 = __half22float2(u32_as_h2(raw.x));
    const float2 f23 = __half22float2(u32_as_h2(raw.y));
    float v[4] = {
        f01.x * kPrefillYRotF16InvPrescale,
        f01.y * kPrefillYRotF16InvPrescale,
        f23.x * kPrefillYRotF16InvPrescale,
        f23.y * kPrefillYRotF16InvPrescale
    };

    if (discard_l2) {
        __syncwarp();
        if (lane == 0u) {
            const uint8_t* p = reinterpret_cast<const uint8_t*>(y_rot_band_f16 + static_cast<uint64_t>(tok) * band_cols + blk * 128u);
            l2_discard_128b(p);
            l2_discard_128b(p + 128u);
        }
    }

    warp_had128(v, lane);
    v[0] *= trellis_rht_sign(h0 + 0u, sign_seed_out);
    v[1] *= trellis_rht_sign(h0 + 1u, sign_seed_out);
    v[2] *= trellis_rht_sign(h0 + 2u, sign_seed_out);
    v[3] *= trellis_rht_sign(h0 + 3u, sign_seed_out);

    if (Y_bf16 != nullptr) {
        const __nv_bfloat162 b01 = __floats2bfloat162_rn(v[0], v[1]);
        const __nv_bfloat162 b23 = __floats2bfloat162_rn(v[2], v[3]);
        uint2 packed;
        packed.x = *reinterpret_cast<const uint32_t*>(&b01);
        packed.y = *reinterpret_cast<const uint32_t*>(&b23);
        reinterpret_cast<uint2*>(Y_bf16 + out_off)[0] = packed;
    }
    if (Y_f32 != nullptr) {
        reinterpret_cast<float4*>(Y_f32 + out_off)[0] = make_float4(v[0], v[1], v[2], v[3]);
    }
}

/* Stage 4: ONCE-per-token inverse H128 * signs_out -> d_Y_bf16 [M, H] (and/or d_Y_f32 [M, H]). */
__global__ void __launch_bounds__(128) moe_trellis_prefill_inv_had128_kernel(
    __nv_bfloat16* __restrict__ Y_bf16,
    float* __restrict__ Y_f32,
    const float* __restrict__ y_rot_f32,
    uint32_t total_blocks,
    uint32_t H,
    uint32_t sign_seed_out)
{
    const uint32_t warp_id = blockIdx.x * 4u + (threadIdx.x >> 5);
    if (warp_id >= total_blocks) return;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t nb   = H >> 7;
    const uint32_t tok  = warp_id / nb;
    const uint32_t blk  = warp_id - tok * nb;
    const uint32_t h0   = blk * 128u + lane * 4u;
    const uint64_t off  = static_cast<uint64_t>(tok) * H + h0;

    const float4 yv = reinterpret_cast<const float4*>(y_rot_f32 + off)[0];
    float v[4] = {yv.x, yv.y, yv.z, yv.w};
    warp_had128(v, lane);
    v[0] *= trellis_rht_sign(h0 + 0u, sign_seed_out);
    v[1] *= trellis_rht_sign(h0 + 1u, sign_seed_out);
    v[2] *= trellis_rht_sign(h0 + 2u, sign_seed_out);
    v[3] *= trellis_rht_sign(h0 + 3u, sign_seed_out);

    if (Y_bf16 != nullptr) {
        const __nv_bfloat162 b01 = __floats2bfloat162_rn(v[0], v[1]);
        const __nv_bfloat162 b23 = __floats2bfloat162_rn(v[2], v[3]);
        uint2 packed;
        packed.x = *reinterpret_cast<const uint32_t*>(&b01);
        packed.y = *reinterpret_cast<const uint32_t*>(&b23);
        reinterpret_cast<uint2*>(Y_bf16 + off)[0] = packed;
    }
    if (Y_f32 != nullptr) {
        reinterpret_cast<float4*>(Y_f32 + off)[0] = make_float4(v[0], v[1], v[2], v[3]);
    }
}

/* ============================================================================
 * Template Dispatch Helper (k2 in {4,5,6} x cb in {0,1,2,3})
 * ============================================================================ */

template <uint32_t K2, typename Fn>
static inline bool dispatch_cb(uint32_t cb, Fn&& fn) {
    switch (cb) {
        case MOE_TRELLIS_CB_PMCGX_E4M3:  fn.template operator()<K2, MOE_TRELLIS_CB_PMCGX_E4M3>();  return true;
        case MOE_TRELLIS_CB_PMCGX_F16:   fn.template operator()<K2, MOE_TRELLIS_CB_PMCGX_F16>();   return true;
        case MOE_TRELLIS_CB_PMUL1X_E4M3: fn.template operator()<K2, MOE_TRELLIS_CB_PMUL1X_E4M3>(); return true;
        case MOE_TRELLIS_CB_PMUL1X_F16:  fn.template operator()<K2, MOE_TRELLIS_CB_PMUL1X_F16>();  return true;
        default: return false;
    }
}

template <typename Fn>
static inline bool dispatch_k2_cb(uint32_t k2, uint32_t cb, Fn&& fn) {
    switch (k2) {
        case 4u: return dispatch_cb<4u>(cb, fn);
        case 5u: return dispatch_cb<5u>(cb, fn);
        case 6u: return dispatch_cb<6u>(cb, fn);
        default: return false;
    }
}

template <uint32_t K2, typename Fn>
static inline bool dispatch_fp8_cb(uint32_t cb, Fn&& fn) {
    switch (cb) {
        case MOE_TRELLIS_CB_PMCGX_E4M3:
        case MOE_TRELLIS_CB_PMCGX_F16:
            fn.template operator()<K2, MOE_TRELLIS_CB_PMCGX_F16>();
            return true;
        case MOE_TRELLIS_CB_PMUL1X_E4M3:
        case MOE_TRELLIS_CB_PMUL1X_F16:
            fn.template operator()<K2, MOE_TRELLIS_CB_PMUL1X_E4M3>();
            return true;
        default: return false;
    }
}

template <typename Fn>
static inline bool dispatch_k2_fp8_cb(uint32_t k2, uint32_t cb, Fn&& fn) {
    switch (k2) {
        case 4u: return dispatch_fp8_cb<4u>(cb, fn);
        case 5u: return dispatch_fp8_cb<5u>(cb, fn);
        case 6u: return dispatch_fp8_cb<6u>(cb, fn);
        default: return false;
    }
}

} /* anonymous namespace */

/* ============================================================================
 * Host C++ Launchers
 * ============================================================================ */

bool launch_had128_sign_f32_to_f16(
    __half* d_x_rot_f16,
    const float* d_x_f32,
    uint32_t T,
    uint32_t H,
    uint32_t sign_seed,
    cudaStream_t stream)
{
    if (!d_x_rot_f16 || !d_x_f32 || T == 0u || H == 0u || (H & 127u) != 0u) return false;
    const uint32_t total_blocks = T * (H >> 7);
    if (total_blocks <= 64u) {
        had128_sign_f32_to_f16_kernel<<<total_blocks, 32u, 0, stream>>>(
            d_x_rot_f16, d_x_f32, total_blocks, H, sign_seed);
    } else {
        const uint32_t grid = (total_blocks + 3u) >> 2;
        had128_sign_f32_to_f16_kernel<<<grid, 128u, 0, stream>>>(
            d_x_rot_f16, d_x_f32, total_blocks, H, sign_seed);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool launch_moe_trellis_pack_active_experts(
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
    moe_trellis_pack_active_experts_kernel<<<1u, 256u, 0, stream>>>(
        d_active_exp, d_active_off, d_active_flats, d_n_active, d_selected, T * NS, NE);
    return cudaGetLastError() == cudaSuccess;
}

namespace {

struct GuT1Launcher {
    float* d_gu_rot;
    const __half* d_x_rot_f16;
    const int32_t* d_selected;
    const MoeTrellisGuLayerPtrs* w;
    uint32_t NS, I;
    cudaStream_t stream;

    template <uint32_t K2, uint32_t CB>
    void operator()() const {
        const dim3 grid(I >> 4, NS, 1u);
        moe_trellis_gate_up_t1_kernel<K2, CB><<<grid, 128u, 0, stream>>>(
            d_gu_rot, d_x_rot_f16, d_selected,
            w->g_tiles, w->g_su_block, w->u_tiles, w->u_su_block, NS, I);
    }
};

struct GuBatchLauncher {
    float* d_gu_rot;
    const __half* d_x_rot_f16;
    const int32_t* d_active_exp;
    const uint32_t* d_active_off;
    const uint32_t* d_active_flats;
    const uint32_t* d_n_active;
    const MoeTrellisGuLayerPtrs* w;
    uint32_t T, max_active, NS, I;
    cudaStream_t stream;

    template <uint32_t K2, uint32_t CB>
    void operator()() const {
        static const uint32_t gu_w2_max_t = []() -> uint32_t {
            const char* ev = std::getenv("SPARKLES_S40D_TRL_GU_W2_MAX_T");
            return ev ? static_cast<uint32_t>(std::atoi(ev)) : 8u; /* Track 42A: W4 beats W2 at T>=12 (+10% BW!) */
        }();
        if (T <= gu_w2_max_t) {
            const dim3 grid((I + 31u) >> 5, max_active, 1u);
            moe_trellis_gate_up_batch_kernel<K2, CB, 2u, false><<<grid, 64u, 0, stream>>>(
                d_gu_rot, d_x_rot_f16, d_active_exp, d_active_off, d_active_flats, d_n_active,
                w->g_tiles, w->g_su_block, w->u_tiles, w->u_su_block, NS, I);
        } else if (T < 32u) {
            const dim3 grid((I + 63u) >> 6, max_active, 1u);
            moe_trellis_gate_up_batch_kernel<K2, CB, 4u, false><<<grid, 128u, 0, stream>>>(
                d_gu_rot, d_x_rot_f16, d_active_exp, d_active_off, d_active_flats, d_n_active,
                w->g_tiles, w->g_su_block, w->u_tiles, w->u_su_block, NS, I);
        } else {
            const dim3 grid((I + 63u) >> 6, max_active, 1u);
            moe_trellis_gate_up_batch_kernel<K2, CB, 4u, true><<<grid, 128u, 0, stream>>>(
                d_gu_rot, d_x_rot_f16, d_active_exp, d_active_off, d_active_flats, d_n_active,
                w->g_tiles, w->g_su_block, w->u_tiles, w->u_su_block, NS, I);
        }
    }
};

struct DownT1Launcher {
    float* d_y_rot;
    const __half* d_mid_rot_f16;
    const int32_t* d_selected;
    const float* d_router_w;
    const MoeTrellisDownLayerPtrs* w;
    uint32_t NS, H;
    cudaStream_t stream;

    template <uint32_t K2, uint32_t CB>
    void operator()() const {
        const dim3 grid(H >> 4, 1u, 1u);
        moe_trellis_down_t1_kernel<K2, CB><<<grid, 128u, 0, stream>>>(
            d_y_rot, d_mid_rot_f16, d_selected, d_router_w,
            w->d_tiles, w->d_sv_block, NS, H);
    }
};

struct DownBatchLauncher {
    float* d_part;
    const __half* d_mid_rot_f16;
    const int32_t* d_active_exp;
    const uint32_t* d_active_off;
    const uint32_t* d_active_flats;
    const uint32_t* d_n_active;
    const float* d_router_w;
    const MoeTrellisDownLayerPtrs* w;
    uint32_t T, max_active, H;
    cudaStream_t stream;

    template <uint32_t K2, uint32_t CB>
    void operator()() const {
        static const uint32_t dn_m8_max_t = []() -> uint32_t {
            const char* ev = std::getenv("SPARKLES_S40D_TRL_DN_M8_MAX_T");
            return ev ? static_cast<uint32_t>(std::atoi(ev)) : 12u; /* Track 42A: M_CHUNK=8 at T<=12 (-20 us/L!), M_CHUNK=16 at T>=16 (0 weight reloads!) */
        }();
        if (T <= 4u) {
            const dim3 grid((H + 63u) >> 6, max_active, 1u);
            moe_trellis_down_batch_kernel<K2, CB, 1u, 4u><<<grid, 128u, 0, stream>>>(
                d_part, d_mid_rot_f16, d_active_exp, d_active_off, d_active_flats, d_n_active,
                d_router_w, w->d_tiles, w->d_sv_block, H);
        } else if (T <= dn_m8_max_t) {
            const dim3 grid((H + 127u) >> 7, max_active, 1u);
            moe_trellis_down_batch_kernel<K2, CB, 2u, 8u><<<grid, 128u, 0, stream>>>(
                d_part, d_mid_rot_f16, d_active_exp, d_active_off, d_active_flats, d_n_active,
                d_router_w, w->d_tiles, w->d_sv_block, H);
        } else if (T < 32u) {
            const dim3 grid((H + 127u) >> 7, max_active, 1u);
            moe_trellis_down_batch_kernel<K2, CB, 2u, 16u><<<grid, 128u, 0, stream>>>(
                d_part, d_mid_rot_f16, d_active_exp, d_active_off, d_active_flats, d_n_active,
                d_router_w, w->d_tiles, w->d_sv_block, H);
        } else {
            const dim3 grid((H + 127u) >> 7, max_active, 1u);
            moe_trellis_down_batch_m32_kernel<K2, CB><<<grid, 128u, 0, stream>>>(
                d_part, d_mid_rot_f16, d_active_exp, d_active_off, d_active_flats, d_n_active,
                d_router_w, w->d_tiles, w->d_sv_block, H);
        }
    }
};

} /* anonymous namespace */

bool launch_moe_trellis_gate_up_t1(
    float* d_gu_rot,
    const __half* d_x_rot_f16,
    const int32_t* d_selected,
    const MoeTrellisGuLayerPtrs& weights,
    uint32_t NS,
    uint32_t I,
    uint32_t H,
    cudaStream_t stream)
{
    if (!weights.ready || !d_gu_rot || !d_x_rot_f16 || !d_selected) return false;
    if (H != kFixedH || I == 0u || (I & 127u) != 0u || NS == 0u || NS > 16u) return false;
    const GuT1Launcher fn{d_gu_rot, d_x_rot_f16, d_selected, &weights, NS, I, stream};
    if (!dispatch_k2_cb(weights.k2, weights.codebook_id, fn)) return false;
    return cudaGetLastError() == cudaSuccess;
}

bool launch_moe_trellis_gate_up_batch(
    float* d_gu_rot,
    const __half* d_x_rot_f16,
    const int32_t* d_active_exp,
    const uint32_t* d_active_off,
    const uint32_t* d_active_flats,
    const uint32_t* d_n_active,
    const MoeTrellisGuLayerPtrs& weights,
    uint32_t T,
    uint32_t NE,
    uint32_t NS,
    uint32_t I,
    uint32_t H,
    cudaStream_t stream)
{
    if (!weights.ready || !d_gu_rot || !d_x_rot_f16) return false;
    if (!d_active_exp || !d_active_off || !d_active_flats || !d_n_active) return false;
    if (H != kFixedH || I == 0u || (I & 127u) != 0u || T == 0u || T > 256u || NS == 0u || NS > 16u || NE == 0u) {
        return false;
    }
    const uint32_t max_active = (NE < T * NS) ? NE : (T * NS);
    const GuBatchLauncher fn{
        d_gu_rot, d_x_rot_f16, d_active_exp, d_active_off, d_active_flats, d_n_active,
        &weights, T, max_active, NS, I, stream};
    if (!dispatch_k2_cb(weights.k2, weights.codebook_id, fn)) return false;
    return cudaGetLastError() == cudaSuccess;
}

bool launch_moe_trellis_swiglu_had128(
    float* d_mid,
    __half* d_mid_rot_f16,
    const float* d_gu_rot,
    const int32_t* d_selected,
    const __half* d_g_svh,
    const __half* d_u_svh,
    const __half* d_down_suh,
    uint32_t total_slots,
    uint32_t I,
    cudaStream_t stream)
{
    if (!d_gu_rot || !d_selected || !d_g_svh || !d_u_svh || total_slots == 0u || I == 0u || (I & 127u) != 0u) {
        return false;
    }
    const uint32_t total_warps = total_slots * (I >> 7);
    if (total_warps <= 128u) {
        moe_trellis_swiglu_had128_kernel<<<total_warps, 32u, 0, stream>>>(
            d_mid, d_mid_rot_f16, d_gu_rot, d_selected, d_g_svh, d_u_svh, d_down_suh, total_slots, I);
    } else {
        const uint32_t grid = (total_warps + 3u) >> 2;
        moe_trellis_swiglu_had128_kernel<<<grid, 128u, 0, stream>>>(
            d_mid, d_mid_rot_f16, d_gu_rot, d_selected, d_g_svh, d_u_svh, d_down_suh, total_slots, I);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool launch_moe_trellis_down_t1(
    float* d_y_rot,
    const __half* d_mid_rot_f16,
    const int32_t* d_selected,
    const float* d_router_w,
    const MoeTrellisDownLayerPtrs& weights,
    uint32_t NS,
    uint32_t H,
    uint32_t I,
    cudaStream_t stream)
{
    if (!weights.ready || !d_y_rot || !d_mid_rot_f16 || !d_selected) return false;
    if (I != kFixedI || H == 0u || (H & 127u) != 0u || NS == 0u || NS > 16u) return false;
    const DownT1Launcher fn{d_y_rot, d_mid_rot_f16, d_selected, d_router_w, &weights, NS, H, stream};
    if (!dispatch_k2_cb(weights.k2, weights.codebook_id, fn)) return false;
    return cudaGetLastError() == cudaSuccess;
}

bool launch_moe_trellis_down_batch(
    float* d_part,
    const __half* d_mid_rot_f16,
    const int32_t* d_active_exp,
    const uint32_t* d_active_off,
    const uint32_t* d_active_flats,
    const uint32_t* d_n_active,
    const float* d_router_w,
    const MoeTrellisDownLayerPtrs& weights,
    uint32_t T,
    uint32_t NE,
    uint32_t NS,
    uint32_t H,
    uint32_t I,
    cudaStream_t stream)
{
    if (!weights.ready || !d_part || !d_mid_rot_f16) return false;
    if (!d_active_exp || !d_active_off || !d_active_flats || !d_n_active) return false;
    if (I != kFixedI || H == 0u || (H & 127u) != 0u || T == 0u || T > 256u || NS == 0u || NS > 16u || NE == 0u) {
        return false;
    }
    const uint32_t max_active = (NE < T * NS) ? NE : (T * NS);
    const DownBatchLauncher fn{
        d_part, d_mid_rot_f16, d_active_exp, d_active_off, d_active_flats, d_n_active,
        d_router_w, &weights, T, max_active, H, stream};
    if (!dispatch_k2_cb(weights.k2, weights.codebook_id, fn)) return false;
    return cudaGetLastError() == cudaSuccess;
}

bool launch_moe_trellis_reduce_had128_hc(
    float* d_out,
    const float* d_part_or_yrot,
    const float* d_router_w,
    const float* d_sh_out,
    const float* d_sh_gate_logit,
    const float* d_inj_logits,
    uint32_t T,
    uint32_t NS_reduce,
    uint32_t H,
    uint32_t hc,
    uint32_t sign_seed_out,
    cudaStream_t stream)
{
    if (!d_out || !d_part_or_yrot || T == 0u || NS_reduce == 0u || NS_reduce > 16u || H == 0u || (H & 127u) != 0u) {
        return false;
    }
    const uint32_t n_blocks128 = H >> 7;
    if (T * n_blocks128 <= 64u) {
        const dim3 grid(n_blocks128, T, 1u);
        moe_trellis_reduce_had128_hc_kernel<<<grid, 32u, 0, stream>>>(
            d_out, d_part_or_yrot, d_router_w, d_sh_out, d_sh_gate_logit, d_inj_logits,
            T, NS_reduce, H, hc, sign_seed_out);
    } else {
        const dim3 grid((n_blocks128 + 3u) >> 2, T, 1u);
        moe_trellis_reduce_had128_hc_kernel<<<grid, 128u, 0, stream>>>(
            d_out, d_part_or_yrot, d_router_w, d_sh_out, d_sh_gate_logit, d_inj_logits,
            T, NS_reduce, H, hc, sign_seed_out);
    }
    return cudaGetLastError() == cudaSuccess;
}

/* ============================================================================
 * Grouped-Expert Prefill Host Launchers
 * ============================================================================ */

namespace {

static inline size_t prefill_align256(size_t x) {
    return (x + 255ull) & ~255ull;
}

static inline uint32_t prefill_max_tiles(uint32_t M, uint32_t top_k, uint32_t E) {
    const uint32_t P = M * top_k;
    return (P + kPrefillTileSpan - 1u) / kPrefillTileSpan + E;
}

template <bool FP8_TC>
struct PrefillGuLauncher {
    void* d_mid_rot;
    __half* d_mid_rot_sc;
    const void* d_x_rot;
    const __half* d_x_rot_sc;
    const MoeTrellisPrefillTile* d_tiles;
    const uint32_t* d_num_tiles;
    const uint32_t* d_sorted_tok;
    const MoeTrellisGuLayerPtrs* w;
    const __half* d_down_suh;
    uint32_t max_tiles, I;
    cudaStream_t stream;

    template <uint32_t K2, uint32_t CB>
    void operator()() const {
        if constexpr (FP8_TC) {
            constexpr bool kIsPmul1x = (CB == MOE_TRELLIS_CB_PMUL1X_E4M3 || CB == MOE_TRELLIS_CB_PMUL1X_F16);
            constexpr size_t smem_b  = sizeof(PrefillGuFp8V2Smem);
            auto kernel = moe_trellis_prefill_gate_up_fp8_v2_kernel<K2, kIsPmul1x>;
            static bool attr_set = false;
            if (!attr_set) {
                cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_b));
                attr_set = true;
            }
            const dim3 grid(max_tiles, I >> 7, 1u);
            kernel<<<grid, 512u, smem_b, stream>>>(
                static_cast<uint8_t*>(d_mid_rot), d_mid_rot_sc,
                static_cast<const uint8_t*>(d_x_rot), d_x_rot_sc,
                d_tiles, d_num_tiles, d_sorted_tok,
                w->g_tiles, w->g_su_block, w->g_svh,
                w->u_tiles, w->u_su_block, w->u_svh,
                d_down_suh, I);
        } else {
            constexpr size_t smem_b = sizeof(PrefillGuSmem<K2, false>);
            auto kernel = moe_trellis_prefill_gate_up_kernel<K2, CB, false>;
            if constexpr (smem_b > 49152u) {
                cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_b));
            }
            const dim3 grid(I >> 7, max_tiles, 1u);
            kernel<<<grid, 512u, smem_b, stream>>>(
                d_mid_rot, d_mid_rot_sc, d_x_rot, d_x_rot_sc,
                d_tiles, d_num_tiles, d_sorted_tok,
                w->g_tiles, w->g_su_block, w->g_svh,
                w->u_tiles, w->u_su_block, w->u_svh,
                d_down_suh, I);
        }
    }
};

template <bool FP8_TC, bool Y_ROT_F16 = false>
struct PrefillDownLauncher {
    void* d_y_rot_out;
    const void* d_mid_rot;
    const __half* d_mid_rot_sc;
    const MoeTrellisPrefillTile* d_tiles;
    const uint32_t* d_num_tiles;
    const uint32_t* d_sorted_tok;
    const float* d_sorted_w;
    const MoeTrellisDownLayerPtrs* w;
    uint32_t max_tiles, H, band_idx, band_n128;
    cudaStream_t stream;

    template <uint32_t K2, uint32_t CB>
    void operator()() const {
        if constexpr (FP8_TC) {
            constexpr bool kIsPmul1x = (CB == MOE_TRELLIS_CB_PMUL1X_E4M3 || CB == MOE_TRELLIS_CB_PMUL1X_F16);
            constexpr size_t smem_b  = sizeof(PrefillDnFp8V2Smem);
            auto kernel = moe_trellis_prefill_down_fp8_v2_kernel<K2, kIsPmul1x, Y_ROT_F16>;
            static bool attr_set = false;
            if (!attr_set) {
                cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_b));
                attr_set = true;
            }
            if constexpr (Y_ROT_F16) {
                const dim3 grid(max_tiles * band_n128, 1u, 1u);
                kernel<<<grid, 512u, smem_b, stream>>>(
                    d_y_rot_out, static_cast<const uint8_t*>(d_mid_rot), d_mid_rot_sc,
                    d_tiles, d_num_tiles, d_sorted_tok, d_sorted_w,
                    w->d_tiles, w->d_sv_block, H, band_idx, band_n128);
            } else {
                const uint32_t num_bands = ((H >> 7) + band_n128 - 1u) / band_n128;
                for (uint32_t b = 0u; b < num_bands; ++b) {
                    const dim3 grid(max_tiles * band_n128, 1u, 1u);
                    kernel<<<grid, 512u, smem_b, stream>>>(
                        d_y_rot_out, static_cast<const uint8_t*>(d_mid_rot), d_mid_rot_sc,
                        d_tiles, d_num_tiles, d_sorted_tok, d_sorted_w,
                        w->d_tiles, w->d_sv_block, H, b, band_n128);
                }
            }
        } else {
            constexpr size_t smem_b = sizeof(PrefillDnSmem<K2, false>);
            auto kernel = moe_trellis_prefill_down_kernel<K2, CB, false>;
            if constexpr (smem_b > 49152u) {
                cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem_b));
            }
            const uint32_t num_bands = ((H >> 7) + 3u) >> 2;
            const dim3 grid(max_tiles * 4u, num_bands, 1u);
            kernel<<<grid, 256u, smem_b, stream>>>(
                static_cast<float*>(d_y_rot_out), d_mid_rot, d_mid_rot_sc,
                d_tiles, d_num_tiles, d_sorted_tok, d_sorted_w,
                w->d_tiles, w->d_sv_block, H);
        }
    }
};

static inline uint32_t prefill_fp8_yrot_band_n128(uint32_t M, uint32_t H) {
    /* Keep band-local FP16 y_rot <= max_band (default 8 MiB; env override for A/B) so zero + reduce + inv_had stay L2-hot! */
    static const size_t max_band = []() -> size_t {
        const char* v = std::getenv("SPARKLES_MOE_TRELLIS_MAX_BAND_MB");
        if (v && v[0] != '\0') {
            const long mb = std::strtol(v, nullptr, 10);
            if (mb >= 4 && mb <= 32) return static_cast<size_t>(mb) << 20;
        }
        return 8ull << 20;
    }();
    const uint32_t total_n128 = H >> 7;
    const size_t full_bytes   = static_cast<size_t>(M) * static_cast<size_t>(H) * sizeof(__half);
    uint32_t nb = 1u;
    while (nb < total_n128 && ((total_n128 % nb) != 0u || (full_bytes / nb) > max_band)) {
        nb <<= 1;
    }
    if ((total_n128 % nb) != 0u) nb = 1u;
    return total_n128 / nb;
}

} /* anonymous namespace */

size_t moe_trellis_prefill_scratch_bytes(
    uint32_t M,
    uint32_t top_k,
    uint32_t E,
    uint32_t H,
    uint32_t I,
    bool     use_fp8_tc)
{
    if (M == 0u || top_k == 0u || E == 0u || H == 0u || I == 0u) return 0u;
    const size_t P          = static_cast<size_t>(M) * top_k;
    const size_t max_tiles  = static_cast<size_t>(prefill_max_tiles(M, top_k, E));
    size_t off = 0u;
    off = prefill_align256(off + static_cast<size_t>(M) * H * sizeof(float));             /* d_y_rot_f32 / out_y_f32 */
    if (use_fp8_tc) {
        const uint32_t band_cols = prefill_fp8_yrot_band_n128(M, H) << 7;
        off = prefill_align256(off + static_cast<size_t>(M) * band_cols * sizeof(__half)); /* <= 8 MiB L2-hot band */
    }
    off = prefill_align256(off + static_cast<size_t>(M) * H * (use_fp8_tc ? 1u : 2u));    /* d_x_rot */
    if (use_fp8_tc) {
        off = prefill_align256(off + static_cast<size_t>(M) * (H >> 7) * sizeof(__half)); /* d_x_rot_sc */
    }
    off = prefill_align256(off + P * I * (use_fp8_tc ? 1u : 2u));                         /* d_mid_rot */
    if (use_fp8_tc) {
        off = prefill_align256(off + P * (I >> 7) * sizeof(__half));                      /* d_mid_rot_sc */
    }
    off = prefill_align256(off + max_tiles * sizeof(MoeTrellisPrefillTile));              /* d_tiles */
    off = prefill_align256(off + sizeof(uint32_t));                                       /* d_num_tiles */
    off = prefill_align256(off + P * sizeof(uint32_t));                                   /* d_sorted_tok */
    off = prefill_align256(off + P * sizeof(float));                                      /* d_sorted_w */
    return off;
}

bool launch_moe_trellis_prefill_build_tiles(
    MoeTrellisPrefillTile* d_tiles,
    uint32_t*              d_num_tiles,
    uint32_t*              d_sorted_tok,
    float*                 d_sorted_w,
    const int32_t*         d_topk_ids,
    const float*           d_topk_weights,
    uint32_t               M,
    uint32_t               top_k,
    uint32_t               E,
    cudaStream_t           stream)
{
    if (!d_tiles || !d_num_tiles || !d_sorted_tok || !d_sorted_w || !d_topk_ids) return false;
    if (M == 0u || top_k == 0u || E == 0u || E > 256u) return false;
    moe_trellis_prefill_build_tiles_kernel<<<1u, 256u, 0, stream>>>(
        d_tiles, d_num_tiles, d_sorted_tok, d_sorted_w,
        d_topk_ids, d_topk_weights, M * top_k, top_k, E);
    return cudaGetLastError() == cudaSuccess;
}

bool launch_had128_sign_bf16_to_f16(
    __half*              d_x_rot_f16,
    float*               d_zero_f32,
    const __nv_bfloat16* d_x_bf16,
    uint32_t             M,
    uint32_t             H,
    uint32_t             sign_seed,
    cudaStream_t         stream)
{
    if (!d_x_rot_f16 || !d_x_bf16 || M == 0u || H == 0u || (H & 127u) != 0u) return false;
    const uint32_t total_blocks = M * (H >> 7);
    const uint32_t grid = (total_blocks + 3u) >> 2;
    had128_sign_bf16_to_f16_kernel<<<grid, 128u, 0, stream>>>(
        d_x_rot_f16, d_zero_f32, d_x_bf16, total_blocks, H, sign_seed);
    return cudaGetLastError() == cudaSuccess;
}

bool launch_had128_sign_bf16_to_fp8(
    uint8_t*             d_x_rot_fp8,
    __half*              d_x_rot_sc,
    float*               d_zero_f32,
    const __nv_bfloat16* d_x_bf16,
    uint32_t             M,
    uint32_t             H,
    uint32_t             sign_seed,
    cudaStream_t         stream)
{
    if (!d_x_rot_fp8 || !d_x_rot_sc || !d_x_bf16 || M == 0u || H != kFixedH) return false;
    had128_sign_bf16_to_fp8_kernel<<<M, 512u, 0, stream>>>(
        d_x_rot_fp8, d_x_rot_sc, d_zero_f32, d_x_bf16, M, H, sign_seed);
    return cudaGetLastError() == cudaSuccess;
}

bool launch_moe_trellis_prefill_gate_up(
    void*                        d_mid_rot,
    __half*                      d_mid_rot_sc,
    const void*                  d_x_rot,
    const __half*                d_x_rot_sc,
    const MoeTrellisPrefillTile* d_tiles,
    const uint32_t*              d_num_tiles,
    const uint32_t*              d_sorted_tok,
    const MoeTrellisGuLayerPtrs& weights,
    const __half*                d_down_suh,
    uint32_t                     max_tiles,
    uint32_t                     I,
    uint32_t                     H,
    bool                         use_fp8_tc,
    cudaStream_t                 stream)
{
    if (!weights.ready || !d_mid_rot || !d_x_rot || !d_tiles || !d_num_tiles || !d_sorted_tok || !d_down_suh) {
        return false;
    }
    if (use_fp8_tc && (!d_mid_rot_sc || !d_x_rot_sc)) return false;
    if (H != kFixedH || I == 0u || (I & 127u) != 0u || max_tiles == 0u) return false;
    if (use_fp8_tc) {
        const PrefillGuLauncher<true> fn{
            d_mid_rot, d_mid_rot_sc, d_x_rot, d_x_rot_sc,
            d_tiles, d_num_tiles, d_sorted_tok, &weights, d_down_suh, max_tiles, I, stream};
        if (!dispatch_k2_fp8_cb(weights.k2, weights.codebook_id, fn)) return false;
    } else {
        const PrefillGuLauncher<false> fn{
            d_mid_rot, d_mid_rot_sc, d_x_rot, d_x_rot_sc,
            d_tiles, d_num_tiles, d_sorted_tok, &weights, d_down_suh, max_tiles, I, stream};
        if (!dispatch_k2_cb(weights.k2, weights.codebook_id, fn)) return false;
    }
    return cudaGetLastError() == cudaSuccess;
}

bool launch_moe_trellis_prefill_down(
    float*                         d_y_rot_f32,
    const void*                    d_mid_rot,
    const __half*                  d_mid_rot_sc,
    const MoeTrellisPrefillTile*   d_tiles,
    const uint32_t*                d_num_tiles,
    const uint32_t*                d_sorted_tok,
    const float*                   d_sorted_w,
    const MoeTrellisDownLayerPtrs& weights,
    uint32_t                       max_tiles,
    uint32_t                       H,
    uint32_t                       I,
    bool                           use_fp8_tc,
    cudaStream_t                   stream)
{
    if (!weights.ready || !d_y_rot_f32 || !d_mid_rot || !d_tiles || !d_num_tiles || !d_sorted_tok || !d_sorted_w) {
        return false;
    }
    if (use_fp8_tc && !d_mid_rot_sc) return false;
    if (I != kFixedI || H == 0u || (H & 127u) != 0u || max_tiles == 0u) return false;
    if (use_fp8_tc) {
        const PrefillDownLauncher<true, false> fn{
            d_y_rot_f32, d_mid_rot, d_mid_rot_sc,
            d_tiles, d_num_tiles, d_sorted_tok, d_sorted_w, &weights, max_tiles, H, 0u, 4u, stream};
        if (!dispatch_k2_fp8_cb(weights.k2, weights.codebook_id, fn)) return false;
    } else {
        const PrefillDownLauncher<false, false> fn{
            d_y_rot_f32, d_mid_rot, d_mid_rot_sc,
            d_tiles, d_num_tiles, d_sorted_tok, d_sorted_w, &weights, max_tiles, H, 0u, 4u, stream};
        if (!dispatch_k2_cb(weights.k2, weights.codebook_id, fn)) return false;
    }
    return cudaGetLastError() == cudaSuccess;
}

bool launch_moe_trellis_prefill_inv_had128(
    __nv_bfloat16* d_Y_bf16,
    float*         d_Y_f32,
    const float*   d_y_rot_f32,
    uint32_t       M,
    uint32_t       H,
    uint32_t       sign_seed_out,
    cudaStream_t   stream)
{
    if ((!d_Y_bf16 && !d_Y_f32) || !d_y_rot_f32 || M == 0u || H == 0u || (H & 127u) != 0u) return false;
    const uint32_t total_blocks = M * (H >> 7);
    const uint32_t grid = (total_blocks + 3u) >> 2;
    moe_trellis_prefill_inv_had128_kernel<<<grid, 128u, 0, stream>>>(
        d_Y_bf16, d_Y_f32, d_y_rot_f32, total_blocks, H, sign_seed_out);
    return cudaGetLastError() == cudaSuccess;
}

bool launch_moe_trellis_prefill_qwen4(
    const __nv_bfloat16*           d_X_bf16,
    const int32_t*                 d_topk_ids,
    const float*                   d_topk_weights,
    const MoeTrellisGuLayerPtrs&   gu_weights,
    const MoeTrellisDownLayerPtrs& dn_weights,
    __nv_bfloat16*                 d_Y_bf16,
    uint8_t*                       d_scratch_base,
    size_t                         scratch_bytes,
    uint32_t                       M,
    uint32_t                       top_k,
    uint32_t                       E,
    uint32_t                       H,
    uint32_t                       I,
    cudaStream_t                   stream,
    bool                           use_fp8_tc,
    bool                           skip_bf16_cast,
    float**                        out_y_f32)
{
    if (!d_X_bf16 || !d_topk_ids || !d_topk_weights || !d_scratch_base) return false;
    if (!gu_weights.ready || !dn_weights.ready) return false;
    if (!skip_bf16_cast && !d_Y_bf16) return false;
    if (H != kFixedH || I != kFixedI || M == 0u || top_k == 0u || E == 0u || E > 256u) return false;
    const size_t need = moe_trellis_prefill_scratch_bytes(M, top_k, E, H, I, use_fp8_tc);
    if (need == 0u || scratch_bytes < need) return false;

    const size_t P = static_cast<size_t>(M) * top_k;
    const uint32_t max_tiles = prefill_max_tiles(M, top_k, E);
    const uint32_t band_n128 = use_fp8_tc ? prefill_fp8_yrot_band_n128(M, H) : 4u;
    const uint32_t band_cols = band_n128 << 7;
    size_t off = 0u;
    float* d_y_rot_f32 = reinterpret_cast<float*>(d_scratch_base + off);
    off = prefill_align256(off + static_cast<size_t>(M) * H * sizeof(float));
    __half* d_y_rot_band_f16 = nullptr;
    if (use_fp8_tc) {
        d_y_rot_band_f16 = reinterpret_cast<__half*>(d_scratch_base + off);
        off = prefill_align256(off + static_cast<size_t>(M) * band_cols * sizeof(__half));
    }
    void* d_x_rot = d_scratch_base + off;
    off = prefill_align256(off + static_cast<size_t>(M) * H * (use_fp8_tc ? 1u : 2u));
    __half* d_x_rot_sc = nullptr;
    if (use_fp8_tc) {
        d_x_rot_sc = reinterpret_cast<__half*>(d_scratch_base + off);
        off = prefill_align256(off + static_cast<size_t>(M) * (H >> 7) * sizeof(__half));
    }
    void* d_mid_rot = d_scratch_base + off;
    off = prefill_align256(off + P * I * (use_fp8_tc ? 1u : 2u));
    __half* d_mid_rot_sc = nullptr;
    if (use_fp8_tc) {
        d_mid_rot_sc = reinterpret_cast<__half*>(d_scratch_base + off);
        off = prefill_align256(off + P * (I >> 7) * sizeof(__half));
    }
    MoeTrellisPrefillTile* d_tiles = reinterpret_cast<MoeTrellisPrefillTile*>(d_scratch_base + off);
    off = prefill_align256(off + static_cast<size_t>(max_tiles) * sizeof(MoeTrellisPrefillTile));
    uint32_t* d_num_tiles = reinterpret_cast<uint32_t*>(d_scratch_base + off);
    off = prefill_align256(off + sizeof(uint32_t));
    uint32_t* d_sorted_tok = reinterpret_cast<uint32_t*>(d_scratch_base + off);
    off = prefill_align256(off + P * sizeof(uint32_t));
    float* d_sorted_w = reinterpret_cast<float*>(d_scratch_base + off);

    if (use_fp8_tc) {
        /* Fused Co-Scheduled Build-Tiles (blockIdx.x==0) + Per-Token H128->FP8 (blockIdx.x=1..M):
         * hides build_tiles behind had128_in with ZERO extra barriers & ZERO 32 MiB DRAM zero! */
        moe_trellis_prefill_build_and_had128_fp8_kernel<<<M + 1u, 512u, 0, stream>>>(
            d_tiles, d_num_tiles, d_sorted_tok, d_sorted_w,
            d_topk_ids, d_topk_weights, static_cast<uint32_t>(P), top_k, E,
            static_cast<uint8_t*>(d_x_rot), d_x_rot_sc,
            d_X_bf16, M, H, gu_weights.sign_seed);
        if (cudaGetLastError() != cudaSuccess) return false;
        if (!launch_moe_trellis_prefill_gate_up(
                d_mid_rot, d_mid_rot_sc, d_x_rot, d_x_rot_sc,
                d_tiles, d_num_tiles, d_sorted_tok,
                gu_weights, dn_weights.d_suh, max_tiles, I, H, true, stream)) {
            return false;
        }
        /* Banded L2-hot Down + per-band inv_had128 + final-band L2 discard -> ZERO y_rot DRAM traffic! */
        const uint32_t num_bands = (H >> 7) / band_n128;
        const uint64_t band_bytes = static_cast<uint64_t>(M) * band_cols * sizeof(__half);
        const uint64_t band_vec8  = band_bytes >> 5;
        const uint32_t z_grid     = static_cast<uint32_t>((band_vec8 + 255ull) / 256ull);
        const uint32_t z_grid_cap = (z_grid < 192u) ? z_grid : 192u;
        const uint32_t inv_blocks = M * band_n128;
        const uint32_t inv_grid   = (inv_blocks + 3u) >> 2;
        for (uint32_t b = 0u; b < num_bands; ++b) {
            if (band_vec8 > 0ull) {
                moe_trellis_zero_l2_hot_kernel<<<z_grid_cap, 256u, 0, stream>>>(d_y_rot_band_f16, band_vec8);
            }
            const PrefillDownLauncher<true, true> fn{
                d_y_rot_band_f16, d_mid_rot, d_mid_rot_sc,
                d_tiles, d_num_tiles, d_sorted_tok, d_sorted_w, &dn_weights, max_tiles, H, b, band_n128, stream};
            if (!dispatch_k2_fp8_cb(dn_weights.k2, dn_weights.codebook_id, fn)) return false;
            const bool is_final = (b + 1u == num_bands);
            moe_trellis_prefill_inv_had128_band_f16_kernel<<<inv_grid, 128u, 0, stream>>>(
                skip_bf16_cast ? nullptr : d_Y_bf16,
                skip_bf16_cast ? d_y_rot_f32 : nullptr,
                d_y_rot_band_f16, inv_blocks, H, b * band_cols, band_cols,
                dn_weights.sign_seed, is_final);
        }
        if (cudaGetLastError() != cudaSuccess) return false;
    } else {
        if (!launch_moe_trellis_prefill_build_tiles(
                d_tiles, d_num_tiles, d_sorted_tok, d_sorted_w,
                d_topk_ids, d_topk_weights, M, top_k, E, stream)) {
            return false;
        }
        if (!launch_had128_sign_bf16_to_f16(
                static_cast<__half*>(d_x_rot), d_y_rot_f32,
                d_X_bf16, M, H, gu_weights.sign_seed, stream)) {
            return false;
        }
        if (!launch_moe_trellis_prefill_gate_up(
                d_mid_rot, d_mid_rot_sc, d_x_rot, d_x_rot_sc,
                d_tiles, d_num_tiles, d_sorted_tok,
                gu_weights, dn_weights.d_suh, max_tiles, I, H, false, stream)) {
            return false;
        }
        if (!launch_moe_trellis_prefill_down(
                d_y_rot_f32, d_mid_rot, d_mid_rot_sc,
                d_tiles, d_num_tiles, d_sorted_tok, d_sorted_w,
                dn_weights, max_tiles, H, I, false, stream)) {
            return false;
        }
        if (!launch_moe_trellis_prefill_inv_had128(
                skip_bf16_cast ? nullptr : d_Y_bf16,
                skip_bf16_cast ? d_y_rot_f32 : nullptr,
                d_y_rot_f32, M, H, dn_weights.sign_seed, stream)) {
            return false;
        }
    }
    if (out_y_f32 != nullptr) {
        *out_y_f32 = skip_bf16_cast ? d_y_rot_f32 : nullptr;
    }
    return true;
}

bool launch_moe_trellis_fp8_prefill_qwen4(
    const __nv_bfloat16*           d_X_bf16,
    const int32_t*                 d_topk_ids,
    const float*                   d_topk_weights,
    const MoeTrellisGuLayerPtrs&   gu_weights,
    const MoeTrellisDownLayerPtrs& dn_weights,
    __nv_bfloat16*                 d_Y_bf16,
    uint8_t*                       d_scratch_base,
    size_t                         scratch_bytes,
    uint32_t                       M,
    uint32_t                       top_k,
    uint32_t                       E,
    uint32_t                       H,
    uint32_t                       I,
    cudaStream_t                   stream,
    bool                           skip_bf16_cast,
    float**                        out_y_f32)
{
    return launch_moe_trellis_prefill_qwen4(
        d_X_bf16, d_topk_ids, d_topk_weights,
        gu_weights, dn_weights, d_Y_bf16,
        d_scratch_base, scratch_bytes,
        M, top_k, E, H, I, stream,
        true, skip_bf16_cast, out_y_f32);
}

} /* namespace qwen4 */
