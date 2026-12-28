/*
 * Core SM121 CUDA Kernels for Mistral 5 (Nano & Flash — NemotronShortcut):
 *   - Wide Residual streams (R=3) init, fused read+RMSNorm, write with retention
 *   - Plain RMSNorm, residual add, MTP enorm/hnorm concat, clamped ReLU²
 *   - Vectorized BF16 / MXFP8 / MXFP4 / NVFP4 linear projections
 *   - On-load GPU BF16 -> NVFP4 block-16 quantizer
 *   - LM head & deterministic / stochastic token sampler
 */

#include "m5_common.cuh"
#include "m5_kernels.h"

#include <atomic>
#include <math.h>
#include <stdint.h>
#include <type_traits>

namespace sparkles {
namespace m5 {

namespace {

/* ============================================================================
 * 1. Wide Residual Streams & Norms
 * ============================================================================ */

__global__ void k_embed_to_wide_streams(
    const __nv_bfloat16* __restrict__ embed_table,
    const int32_t* __restrict__ token_ids,
    void* __restrict__ streams_out,
    uint32_t T, uint32_t R, uint32_t H,
    bool residual_fp32)
{
    const uint32_t t = blockIdx.y;
    if (t >= T) return;
    const int32_t tok = token_ids[t];
    const uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= H) return;

    const __nv_bfloat16 v_bf16 = (tok >= 0)
        ? embed_table[(uint64_t)tok * (uint64_t)H + col]
        : __float2bfloat16_rn(0.0f);

    m5_pdl_launch_dependents();

    if (residual_fp32) {
        const float v = __bfloat162float(v_bf16);
        float* dst = reinterpret_cast<float*>(streams_out) + (uint64_t)t * (uint64_t)R * (uint64_t)H;
        for (uint32_t r = 0u; r < R; ++r) {
            dst[(uint64_t)r * H + col] = v;
        }
    } else {
        __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(streams_out)
                           + (uint64_t)t * (uint64_t)R * (uint64_t)H;
        for (uint32_t r = 0u; r < R; ++r) {
            dst[(uint64_t)r * H + col] = v_bf16;
        }
    }
}

__global__ void k_scatter_vision_to_streams(
    const __nv_bfloat16* __restrict__ vision_embeds,
    void* __restrict__ streams,
    uint32_t dst_tok_offset,
    uint32_t n_vis, uint32_t R, uint32_t H,
    bool residual_fp32)
{
    const uint32_t vi = blockIdx.y;
    if (vi >= n_vis) return;
    const uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= H) return;

    const __nv_bfloat16 v_bf16 = vision_embeds[(uint64_t)vi * H + col];
    const uint64_t t = (uint64_t)(dst_tok_offset + vi);
    if (residual_fp32) {
        const float v = __bfloat162float(v_bf16);
        float* dst = reinterpret_cast<float*>(streams) + t * (uint64_t)R * H;
        for (uint32_t r = 0u; r < R; ++r) {
            dst[(uint64_t)r * H + col] = v;
        }
    } else {
        __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(streams) + t * (uint64_t)R * H;
        for (uint32_t r = 0u; r < R; ++r) {
            dst[(uint64_t)r * H + col] = v_bf16;
        }
    }
}

/* SM121 256-bit (v8.b32) non-.nc streaming / L1-bypass helpers for RW buffers (streams, relu2)
 * and cached 256-bit loads for small read-only tables (norm_w). */
__device__ __forceinline__ void m5_core_ld_rw_ef_256b(const void* ptr, uint64_t l2_pol, uint4& lo, uint4& hi) {
#if SPARKLES_HAS_L2_CACHE_HINT
    asm volatile("ld.global.L1::no_allocate.L2::cache_hint.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8], %9;"
                 : "=r"(lo.x), "=r"(lo.y), "=r"(lo.z), "=r"(lo.w),
                   "=r"(hi.x), "=r"(hi.y), "=r"(hi.z), "=r"(hi.w)
                 : "l"(ptr), "l"(l2_pol));
#else
    (void)l2_pol;
    asm volatile("ld.global.L1::no_allocate.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                 : "=r"(lo.x), "=r"(lo.y), "=r"(lo.z), "=r"(lo.w),
                   "=r"(hi.x), "=r"(hi.y), "=r"(hi.z), "=r"(hi.w)
                 : "l"(ptr));
#endif
}

__device__ __forceinline__ void m5_core_ld_rw_na_256b(const void* ptr, uint4& lo, uint4& hi) {
    asm volatile("ld.global.L1::no_allocate.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                 : "=r"(lo.x), "=r"(lo.y), "=r"(lo.z), "=r"(lo.w),
                   "=r"(hi.x), "=r"(hi.y), "=r"(hi.z), "=r"(hi.w)
                 : "l"(ptr));
}

__device__ __forceinline__ void m5_core_st_ef_256b(void* ptr, uint64_t l2_pol, const uint4& lo, const uint4& hi) {
#if SPARKLES_HAS_L2_CACHE_HINT
    asm volatile("st.global.L1::no_allocate.L2::cache_hint.v8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8}, %9;"
                 :: "l"(ptr),
                    "r"(lo.x), "r"(lo.y), "r"(lo.z), "r"(lo.w),
                    "r"(hi.x), "r"(hi.y), "r"(hi.z), "r"(hi.w), "l"(l2_pol)
                 : "memory");
#else
    (void)l2_pol;
    asm volatile("st.global.L1::no_allocate.v8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};"
                 :: "l"(ptr),
                    "r"(lo.x), "r"(lo.y), "r"(lo.z), "r"(lo.w),
                    "r"(hi.x), "r"(hi.y), "r"(hi.z), "r"(hi.w)
                 : "memory");
#endif
}

__device__ __forceinline__ void m5_core_st_na_256b(void* ptr, const uint4& lo, const uint4& hi) {
    asm volatile("st.global.L1::no_allocate.v8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8};"
                 :: "l"(ptr),
                    "r"(lo.x), "r"(lo.y), "r"(lo.z), "r"(lo.w),
                    "r"(hi.x), "r"(hi.y), "r"(hi.z), "r"(hi.w)
                 : "memory");
}

__device__ __forceinline__ void m5_core_ld_nc_256b(const void* ptr, uint4& lo, uint4& hi) {
    asm volatile("ld.global.nc.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
                 : "=r"(lo.x), "=r"(lo.y), "=r"(lo.z), "=r"(lo.w),
                   "=r"(hi.x), "=r"(hi.y), "=r"(hi.z), "=r"(hi.w)
                 : "l"(ptr));
}

__device__ __forceinline__ uint4 m5_core_ld_nc_128b(const void* ptr) {
    uint4 v;
    asm volatile("ld.global.nc.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ void m5_core_st_ef_128b(void* ptr, uint64_t l2_pol, const uint4& v) {
#if SPARKLES_HAS_L2_CACHE_HINT
    asm volatile("st.global.L1::no_allocate.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(l2_pol)
                 : "memory");
#else
    (void)l2_pol;
    asm volatile("st.global.L1::no_allocate.v4.u32 [%0], {%1,%2,%3,%4};"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w)
                 : "memory");
#endif
}

/* Single-pass zero-SMEM 256-bit streaming Wide-Residual Read + RMSNorm for R == 3 BF16 prefill (T >= 64):
 *   - 192 threads (H=3072, 6 warps) or 352 threads (H=5632, 11 warps) -> 0 dead threads, 8 CTAs/SM.
 *   - Reverse token order (T-1 -> 0): hits the L2-warm tail of ascending wide_write AND leaves
 *     out[0..~3800] (~23 MiB) hot in L2 for the immediately following ascending k_m5_quant_bf16_to_mxfp8!
 *   - 3x 256-bit L1::no_allocate + L2::evict_first loads on streams, 1x cached 256-bit load on norm_w,
 *     1x normal-L2 256-bit store on out; only 1 __syncthreads(), REG:40, STACK:0. */
template <uint32_t H>
__global__ void __launch_bounds__(H >> 4, (H <= 3072u ? 8 : 4)) k_wide_read_rmsnorm_r3_bf16_v8_1pass(
    const __nv_bfloat16* __restrict__ streams,
    const float* __restrict__ read_logit,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out,
    uint32_t T, float eps)
{
    constexpr uint32_t VEC16     = H >> 4;
    constexpr int      NWARPS    = (int)(VEC16 >> 5);
    constexpr uint64_t STR_BYTES = (uint64_t)H * 2ull;

    const uint32_t bidx = blockIdx.x;
    if (bidx >= T) return;
    const uint32_t t    = T - 1u - bidx;
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;

    const uint64_t l2_pol = l2_evict_first_policy();
    const uint8_t* s_base = reinterpret_cast<const uint8_t*>(streams + (uint64_t)t * (3ull * H)) + (tid << 5);

    /* Compute read_logit factors BEFORE m5_pdl_wait() so expf/rcp hides behind producer tail! */
    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f;
    if (lane == 0u) {
        f0 = wide_read_factor(read_logit[0]);
        f1 = wide_read_factor(read_logit[1]);
        f2 = wide_read_factor(read_logit[2]);
    }
    f0 = __shfl_sync(0xffffffffu, f0, 0);
    f1 = __shfl_sync(0xffffffffu, f1, 0);
    f2 = __shfl_sync(0xffffffffu, f2, 0);

    m5_pdl_wait_fenced((uint32_t)(T == 0xFFFFFFFFu));

    /* Coherent 256-bit stream loads (NEVER .nc on PDL-dependent streams!). */
    uint4 s0a, s0b, s1a, s1b, s2a, s2b;
    m5_core_ld_rw_ef_256b(s_base + 0ull * STR_BYTES, l2_pol, s0a, s0b);
    m5_core_ld_rw_ef_256b(s_base + 1ull * STR_BYTES, l2_pol, s1a, s1b);
    m5_core_ld_rw_ef_256b(s_base + 2ull * STR_BYTES, l2_pol, s2a, s2b);

    auto comb4 = [&](uint32_t a0, uint32_t a1, uint32_t a2, uint32_t b0, uint32_t b1, uint32_t b2) -> uint2 {
        return pack_bf16x4(make_float4(
            fmaf(f2, bf16x2_lo_f32(a2), fmaf(f1, bf16x2_lo_f32(a1), f0 * bf16x2_lo_f32(a0))),
            fmaf(f2, bf16x2_hi_f32(a2), fmaf(f1, bf16x2_hi_f32(a1), f0 * bf16x2_hi_f32(a0))),
            fmaf(f2, bf16x2_lo_f32(b2), fmaf(f1, bf16x2_lo_f32(b1), f0 * bf16x2_lo_f32(b0))),
            fmaf(f2, bf16x2_hi_f32(b2), fmaf(f1, bf16x2_hi_f32(b1), f0 * bf16x2_hi_f32(b0)))));
    };

    const uint2 x0 = comb4(s0a.x, s1a.x, s2a.x, s0a.y, s1a.y, s2a.y);
    const uint2 x1 = comb4(s0a.z, s1a.z, s2a.z, s0a.w, s1a.w, s2a.w);
    const uint2 x2 = comb4(s0b.x, s1b.x, s2b.x, s0b.y, s1b.y, s2b.y);
    const uint2 x3 = comb4(s0b.z, s1b.z, s2b.z, s0b.w, s1b.w, s2b.w);

    auto sq2 = [](uint32_t u, float acc) -> float {
        const float lo = bf16x2_lo_f32(u);
        const float hi = bf16x2_hi_f32(u);
        return fmaf(hi, hi, fmaf(lo, lo, acc));
    };
    const float sum0 = sq2(x0.x, sq2(x0.y, sq2(x1.x, sq2(x1.y, 0.0f))));
    const float sum1 = sq2(x2.x, sq2(x2.y, sq2(x3.x, sq2(x3.y, 0.0f))));

    __shared__ float s_red[NWARPS];
    const float inv_rms = rsqrtf(m5_block_sum_once<NWARPS>(sum0 + sum1, s_red) * (1.0f / (float)H) + eps);
    m5_pdl_launch_dependents();

    uint4 wa, wb;
    m5_core_ld_nc_256b(reinterpret_cast<const uint8_t*>(norm_w) + (tid << 5), wa, wb);

    auto norm4 = [&](const uint2& xv, uint32_t w0, uint32_t w1) -> uint2 {
        return pack_bf16x4(make_float4(
            bf16x2_lo_f32(xv.x) * inv_rms * bf16x2_lo_f32(w0),
            bf16x2_hi_f32(xv.x) * inv_rms * bf16x2_hi_f32(w0),
            bf16x2_lo_f32(xv.y) * inv_rms * bf16x2_lo_f32(w1),
            bf16x2_hi_f32(xv.y) * inv_rms * bf16x2_hi_f32(w1)));
    };
    const uint2 o0 = norm4(x0, wa.x, wa.y);
    const uint2 o1 = norm4(x1, wa.z, wa.w);
    const uint2 o2 = norm4(x2, wb.x, wb.y);
    const uint2 o3 = norm4(x3, wb.z, wb.w);
    m5_core_st_na_256b(reinterpret_cast<uint8_t*>(out + (uint64_t)t * H) + (tid << 5),
                       make_uint4(o0.x, o0.y, o1.x, o1.y),
                       make_uint4(o2.x, o2.y, o3.x, o3.y));
}

/* Bit-exact 1-global-read 128-bit vectorized Wide-Residual Read + RMSNorm for R == 3 BF16 streams:
 *   - 256 threads cooperatively load all 3 streams ONCE via uint4 (16x fewer LDGs vs scalar 2-pass),
 *     combine & BF16-round into 6 KiB (H=3072) SMEM s_x[H].
 *   - Computes sum_sq in the EXACT original strided-256 / 8-warp FP32 order from SMEM -> 0-ULP bit-exact!
 *   - Vectorized uint4 norm_w load and uint4 output store. */
template <uint32_t H>
__global__ void __launch_bounds__(256) k_wide_read_rmsnorm_r3_bf16_exact(
    const __nv_bfloat16* __restrict__ streams,
    const float* __restrict__ read_logit,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out,
    uint32_t T, float eps)
{
    constexpr uint32_t VEC8 = H >> 3;

    const uint32_t t = blockIdx.x;
    if (t >= T) return;

    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;

    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f;
    if (lane == 0u) {
        f0 = wide_read_factor(read_logit[0]);
        f1 = wide_read_factor(read_logit[1]);
        f2 = wide_read_factor(read_logit[2]);
    }
    f0 = __shfl_sync(0xffffffffu, f0, 0);
    f1 = __shfl_sync(0xffffffffu, f1, 0);
    f2 = __shfl_sync(0xffffffffu, f2, 0);

    __shared__ __align__(16) __nv_bfloat16 s_x[H];
    __shared__ float s_red[8];

    const uint4* base = reinterpret_cast<const uint4*>(streams + (uint64_t)t * (3ull * H));
    const uint4* wv   = reinterpret_cast<const uint4*>(norm_w);
    uint4*       sx4  = reinterpret_cast<uint4*>(s_x);
    /* Pre-fetch first norm_w slice BEFORE fenced PDL wait! */
    const uint4 w4_pre = (tid < VEC8) ? m5_core_ld_nc_128b(wv + tid) : make_uint4(0u, 0u, 0u, 0u);

    m5_pdl_wait_fenced((uint32_t)(T == 0xFFFFFFFFu));

    for (uint32_t vi = tid; vi < VEC8; vi += 256u) {
        const uint4 s0 = m5_pdl_ld_u4(base + 0u * VEC8 + vi);
        const uint4 s1 = m5_pdl_ld_u4(base + 1u * VEC8 + vi);
        const uint4 s2 = m5_pdl_ld_u4(base + 2u * VEC8 + vi);
        const uint2 lo = pack_bf16x4(make_float4(
            fmaf(f2, bf16x2_lo_f32(s2.x), fmaf(f1, bf16x2_lo_f32(s1.x), f0 * bf16x2_lo_f32(s0.x))),
            fmaf(f2, bf16x2_hi_f32(s2.x), fmaf(f1, bf16x2_hi_f32(s1.x), f0 * bf16x2_hi_f32(s0.x))),
            fmaf(f2, bf16x2_lo_f32(s2.y), fmaf(f1, bf16x2_lo_f32(s1.y), f0 * bf16x2_lo_f32(s0.y))),
            fmaf(f2, bf16x2_hi_f32(s2.y), fmaf(f1, bf16x2_hi_f32(s1.y), f0 * bf16x2_hi_f32(s0.y)))));
        const uint2 hi = pack_bf16x4(make_float4(
            fmaf(f2, bf16x2_lo_f32(s2.z), fmaf(f1, bf16x2_lo_f32(s1.z), f0 * bf16x2_lo_f32(s0.z))),
            fmaf(f2, bf16x2_hi_f32(s2.z), fmaf(f1, bf16x2_hi_f32(s1.z), f0 * bf16x2_hi_f32(s0.z))),
            fmaf(f2, bf16x2_lo_f32(s2.w), fmaf(f1, bf16x2_lo_f32(s1.w), f0 * bf16x2_lo_f32(s0.w))),
            fmaf(f2, bf16x2_hi_f32(s2.w), fmaf(f1, bf16x2_hi_f32(s1.w), f0 * bf16x2_hi_f32(s0.w)))));
        sx4[vi] = make_uint4(lo.x, lo.y, hi.x, hi.y);
    }
    __syncthreads();

    float sum_sq = 0.0f;
    #pragma unroll
    for (uint32_t i = tid; i < H; i += 256u) {
        const float x = __bfloat162float(s_x[i]);
        sum_sq += x * x;
    }
    const float total_sq = m5_block_sum_once<8>(sum_sq, s_red);
    const float inv_rms  = rsqrtf(total_sq * fast_rcp_f32((float)H) + eps);
    m5_pdl_launch_dependents();

    uint4* dst = reinterpret_cast<uint4*>(out + (uint64_t)t * H);
    for (uint32_t vi = tid; vi < VEC8; vi += 256u) {
        const uint4 x4 = sx4[vi];
        const uint4 w4 = (vi == tid) ? w4_pre : wv[vi];
        const uint2 lo = pack_bf16x4(make_float4(
            bf16x2_lo_f32(x4.x) * inv_rms * bf16x2_lo_f32(w4.x),
            bf16x2_hi_f32(x4.x) * inv_rms * bf16x2_hi_f32(w4.x),
            bf16x2_lo_f32(x4.y) * inv_rms * bf16x2_lo_f32(w4.y),
            bf16x2_hi_f32(x4.y) * inv_rms * bf16x2_hi_f32(w4.y)));
        const uint2 hi = pack_bf16x4(make_float4(
            bf16x2_lo_f32(x4.z) * inv_rms * bf16x2_lo_f32(w4.z),
            bf16x2_hi_f32(x4.z) * inv_rms * bf16x2_hi_f32(w4.z),
            bf16x2_lo_f32(x4.w) * inv_rms * bf16x2_lo_f32(w4.w),
            bf16x2_hi_f32(x4.w) * inv_rms * bf16x2_hi_f32(w4.w)));
        dst[vi] = make_uint4(lo.x, lo.y, hi.x, hi.y);
    }
}

/* Single-pass 128-bit vectorized Wide-Residual Read + RMSNorm for R == 3 FP32 streams
 * (e.g. Flash H=5632 -> NWARPS=22 / 704 threads, 2x float4 = 8 elems per thread). */
template <int NWARPS>
__global__ void __launch_bounds__(NWARPS * 32) k_wide_read_rmsnorm_r3_fp32_1pass(
    const float* __restrict__ streams,
    const float* __restrict__ read_logit,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out,
    uint32_t T, float eps)
{
    constexpr uint32_t VEC8  = (uint32_t)(NWARPS * 32);
    constexpr uint32_t VEC4  = VEC8 * 2u;
    constexpr uint32_t H     = VEC8 * 8u;
    constexpr float    INV_H = 1.0f / (float)H;

    const uint32_t t = blockIdx.x;
    if (t >= T) return;

    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;

    float f0 = 0.0f, f1 = 0.0f, f2 = 0.0f;
    if (lane == 0u) {
        f0 = wide_read_factor(read_logit[0]);
        f1 = wide_read_factor(read_logit[1]);
        f2 = wide_read_factor(read_logit[2]);
    }
    f0 = __shfl_sync(0xffffffffu, f0, 0);
    f1 = __shfl_sync(0xffffffffu, f1, 0);
    f2 = __shfl_sync(0xffffffffu, f2, 0);

    const uint4   w4   = reinterpret_cast<const uint4*>(norm_w)[tid];
    const float4* base = reinterpret_cast<const float4*>(streams + (uint64_t)t * (3ull * H));

    m5_pdl_wait();

    const float4  a0   = m5_pdl_ld_f4(base + 0u * VEC4 + tid * 2u + 0u);
    const float4  b0   = m5_pdl_ld_f4(base + 0u * VEC4 + tid * 2u + 1u);
    const float4  a1   = m5_pdl_ld_f4(base + 1u * VEC4 + tid * 2u + 0u);
    const float4  b1   = m5_pdl_ld_f4(base + 1u * VEC4 + tid * 2u + 1u);
    const float4  a2   = m5_pdl_ld_f4(base + 2u * VEC4 + tid * 2u + 0u);
    const float4  b2   = m5_pdl_ld_f4(base + 2u * VEC4 + tid * 2u + 1u);

    float x0, x1, x2, x3, x4, x5, x6, x7;
    m5_round_bf16x2_to_f32x2(
        fmaf(f2, a2.x, fmaf(f1, a1.x, f0 * a0.x)),
        fmaf(f2, a2.y, fmaf(f1, a1.y, f0 * a0.y)),
        x0, x1);
    m5_round_bf16x2_to_f32x2(
        fmaf(f2, a2.z, fmaf(f1, a1.z, f0 * a0.z)),
        fmaf(f2, a2.w, fmaf(f1, a1.w, f0 * a0.w)),
        x2, x3);
    m5_round_bf16x2_to_f32x2(
        fmaf(f2, b2.x, fmaf(f1, b1.x, f0 * b0.x)),
        fmaf(f2, b2.y, fmaf(f1, b1.y, f0 * b0.y)),
        x4, x5);
    m5_round_bf16x2_to_f32x2(
        fmaf(f2, b2.z, fmaf(f1, b1.z, f0 * b0.z)),
        fmaf(f2, b2.w, fmaf(f1, b1.w, f0 * b0.w)),
        x6, x7);

    const float sum_sq = fmaf(x0, x0, fmaf(x1, x1, fmaf(x2, x2, fmaf(x3, x3,
                         fmaf(x4, x4, fmaf(x5, x5, fmaf(x6, x6, x7 * x7)))))));

    __shared__ float s_red[NWARPS];
    const float inv_rms = rsqrtf(m5_block_sum_once<NWARPS>(sum_sq, s_red) * INV_H + eps);

    m5_pdl_launch_dependents();

    const uint2 lo = pack_bf16x4(make_float4(
        x0 * inv_rms * bf16x2_lo_f32(w4.x),
        x1 * inv_rms * bf16x2_hi_f32(w4.x),
        x2 * inv_rms * bf16x2_lo_f32(w4.y),
        x3 * inv_rms * bf16x2_hi_f32(w4.y)));
    const uint2 hi = pack_bf16x4(make_float4(
        x4 * inv_rms * bf16x2_lo_f32(w4.z),
        x5 * inv_rms * bf16x2_hi_f32(w4.z),
        x6 * inv_rms * bf16x2_lo_f32(w4.w),
        x7 * inv_rms * bf16x2_hi_f32(w4.w)));
    reinterpret_cast<uint4*>(out + (uint64_t)t * H)[tid] = make_uint4(lo.x, lo.y, hi.x, hi.y);
}

__global__ void k_wide_read_rmsnorm(
    const void* __restrict__ streams,
    const float* __restrict__ read_logit,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out,
    uint32_t T, uint32_t R, uint32_t H,
    float eps, bool residual_fp32)
{
    const uint32_t t = blockIdx.x;
    if (t >= T) return;

    __shared__ float s_factors[8];
    __shared__ float s_red[32];

    if (threadIdx.x < R && threadIdx.x < 8u) {
        s_factors[threadIdx.x] = wide_read_factor(read_logit[threadIdx.x]);
    }
    __syncthreads();

    float sum_sq = 0.0f;
    if (residual_fp32) {
        const float* base = reinterpret_cast<const float*>(streams)
                          + (uint64_t)t * (uint64_t)R * H;
        for (uint32_t i = threadIdx.x; i < H; i += blockDim.x) {
            float acc = 0.0f;
            for (uint32_t r = 0u; r < R; ++r) {
                acc += s_factors[r] * base[(uint64_t)r * H + i];
            }
            /* Cast to BF16 before RMSNorm to match NemotronShortcutWideResidualConnection.read */
            const float x = __bfloat162float(__float2bfloat16_rn(acc));
            sum_sq += x * x;
        }
    } else {
        const __nv_bfloat16* base = reinterpret_cast<const __nv_bfloat16*>(streams)
                                  + (uint64_t)t * (uint64_t)R * H;
        for (uint32_t i = threadIdx.x; i < H; i += blockDim.x) {
            float acc = 0.0f;
            for (uint32_t r = 0u; r < R; ++r) {
                acc += s_factors[r] * __bfloat162float(base[(uint64_t)r * H + i]);
            }
            const float x = __bfloat162float(__float2bfloat16_rn(acc));
            sum_sq += x * x;
        }
    }

    const float total_sq = block_sum(sum_sq, s_red);
    const float inv_rms = rsqrtf(total_sq * fast_rcp_f32((float)H) + eps);
    __nv_bfloat16* dst = out + (uint64_t)t * H;

    if (residual_fp32) {
        const float* base = reinterpret_cast<const float*>(streams)
                          + (uint64_t)t * (uint64_t)R * H;
        for (uint32_t i = threadIdx.x; i < H; i += blockDim.x) {
            float acc = 0.0f;
            for (uint32_t r = 0u; r < R; ++r) {
                acc += s_factors[r] * base[(uint64_t)r * H + i];
            }
            const float x = __bfloat162float(__float2bfloat16_rn(acc));
            const float w = __bfloat162float(norm_w[i]);
            dst[i] = __float2bfloat16_rn(x * inv_rms * w);
        }
    } else {
        const __nv_bfloat16* base = reinterpret_cast<const __nv_bfloat16*>(streams)
                                  + (uint64_t)t * (uint64_t)R * H;
        for (uint32_t i = threadIdx.x; i < H; i += blockDim.x) {
            float acc = 0.0f;
            for (uint32_t r = 0u; r < R; ++r) {
                acc += s_factors[r] * __bfloat162float(base[(uint64_t)r * H + i]);
            }
            const float x = __bfloat162float(__float2bfloat16_rn(acc));
            const float w = __bfloat162float(norm_w[i]);
            dst[i] = __float2bfloat16_rn(x * inv_rms * w);
        }
    }
}

/* Canonical 0-ULP BF16x8 wide-residual update: bf16(fmaf(w, u, __fmul_rn(g, s))).
 * Locking the exact FMUL+FFMA contraction order of baseline k_wide_write_r3_bf16_v8
 * guarantees 0-ULP bit-exactness across unfused and fused wide-write/read-rmsnorm
 * kernels AND 0.00000 KLMax against golden logprob vectors regardless of ptxas scheduling. */
__device__ __forceinline__ uint4 m5_wide_upd8(const uint4& s, const uint4& u, float g, float w) {
    const uint2 lo = pack_bf16x4(make_float4(
        fmaf(w, bf16x2_lo_f32(u.x), __fmul_rn(g, bf16x2_lo_f32(s.x))),
        fmaf(w, bf16x2_hi_f32(u.x), __fmul_rn(g, bf16x2_hi_f32(s.x))),
        fmaf(w, bf16x2_lo_f32(u.y), __fmul_rn(g, bf16x2_lo_f32(s.y))),
        fmaf(w, bf16x2_hi_f32(u.y), __fmul_rn(g, bf16x2_hi_f32(s.y)))));
    const uint2 hi = pack_bf16x4(make_float4(
        fmaf(w, bf16x2_lo_f32(u.z), __fmul_rn(g, bf16x2_lo_f32(s.z))),
        fmaf(w, bf16x2_hi_f32(u.z), __fmul_rn(g, bf16x2_hi_f32(s.z))),
        fmaf(w, bf16x2_lo_f32(u.w), __fmul_rn(g, bf16x2_lo_f32(s.w))),
        fmaf(w, bf16x2_hi_f32(u.w), __fmul_rn(g, bf16x2_hi_f32(s.w)))));
    return make_uint4(lo.x, lo.y, hi.x, hi.y);
}

/* Bit-exact 256-bit (v8.b32) Wide-Residual Write for R == 3 BF16 streams (H=3072/5632):
 *   - 192 threads (H=3072, 6 warps) or 352 threads (H=5632, 11 warps) -> 0 dead threads!
 *   - Pre-loads ALL 4 256-bit vectors (u, s0, s1, s2) BEFORE any store (eliminates 3x serialized round-trips).
 *   - STREAM_EF=true (T >= 64 prefill): L1::no_allocate + L2::evict_first on streams & update, ascending order
 *     leaving the tail of d_streams hot in L2 for reverse-order k_wide_read_rmsnorm_r3_bf16_v8_1pass!
 *   - STREAM_EF=false (T < 64 decode/serve): normal L2 allocation keeps small streams resident in L2.
 *   - 100% 0-ULP bit-exact to k_wide_write_r3_bf16_u4 for ALL T! */
template <uint32_t H, bool STREAM_EF>
__global__ void __launch_bounds__(H >> 4) k_wide_write_r3_bf16_v8(
    __nv_bfloat16* __restrict__ streams,
    const __nv_bfloat16* __restrict__ update,
    const float* __restrict__ write_logit,
    const float* __restrict__ retention_logit,
    float max_forget,
    uint32_t T)
{
    constexpr uint64_t STR_BYTES = (uint64_t)H * 2ull;
    const uint32_t t = blockIdx.x;
    if (t >= T) return;
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;

    float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f;
    float g0 = 1.0f, g1 = 1.0f, g2 = 1.0f;
    if (lane == 0u) {
        w0 = wide_write_factor(write_logit[0]);
        w1 = wide_write_factor(write_logit[1]);
        w2 = wide_write_factor(write_logit[2]);
        if (retention_logit) {
            g0 = wide_retention_factor(retention_logit[0], max_forget);
            g1 = wide_retention_factor(retention_logit[1], max_forget);
            g2 = wide_retention_factor(retention_logit[2], max_forget);
        }
    }
    w0 = __shfl_sync(0xffffffffu, w0, 0);
    w1 = __shfl_sync(0xffffffffu, w1, 0);
    w2 = __shfl_sync(0xffffffffu, w2, 0);
    g0 = __shfl_sync(0xffffffffu, g0, 0);
    g1 = __shfl_sync(0xffffffffu, g1, 0);
    g2 = __shfl_sync(0xffffffffu, g2, 0);

    const uint64_t l2_pol = l2_evict_first_policy();
    const uint8_t* u_ptr  = reinterpret_cast<const uint8_t*>(update + (uint64_t)t * H) + (tid << 5);
    uint8_t*       s_base = reinterpret_cast<uint8_t*>(streams + (uint64_t)t * (3ull * H)) + (tid << 5);

    auto upd8 = [](const uint4& s, const uint4& u, float g, float w) -> uint4 {
        return m5_wide_upd8(s, u, g, w);
    };

    m5_pdl_wait();

    uint4 ua, ub, s0a, s0b, s1a, s1b, s2a, s2b;
    if constexpr (STREAM_EF) {
        m5_core_ld_rw_ef_256b(u_ptr, l2_pol, ua, ub);
        m5_core_ld_rw_ef_256b(s_base + 0ull * STR_BYTES, l2_pol, s0a, s0b);
        m5_core_ld_rw_ef_256b(s_base + 1ull * STR_BYTES, l2_pol, s1a, s1b);
        m5_core_ld_rw_ef_256b(s_base + 2ull * STR_BYTES, l2_pol, s2a, s2b);
    } else {
        m5_core_ld_rw_na_256b(u_ptr, ua, ub);
        m5_core_ld_rw_na_256b(s_base + 0ull * STR_BYTES, s0a, s0b);
        m5_core_ld_rw_na_256b(s_base + 1ull * STR_BYTES, s1a, s1b);
        m5_core_ld_rw_na_256b(s_base + 2ull * STR_BYTES, s2a, s2b);
    }
    m5_pdl_launch_dependents();
    {
        const uint4 o0a = upd8(s0a, ua, g0, w0);
        const uint4 o0b = upd8(s0b, ub, g0, w0);
        if constexpr (STREAM_EF) m5_core_st_ef_256b(s_base + 0ull * STR_BYTES, l2_pol, o0a, o0b);
        else m5_core_st_na_256b(s_base + 0ull * STR_BYTES, o0a, o0b);
    }
    {
        const uint4 o1a = upd8(s1a, ua, g1, w1);
        const uint4 o1b = upd8(s1b, ub, g1, w1);
        if constexpr (STREAM_EF) m5_core_st_ef_256b(s_base + 1ull * STR_BYTES, l2_pol, o1a, o1b);
        else m5_core_st_na_256b(s_base + 1ull * STR_BYTES, o1a, o1b);
    }
    {
        const uint4 o2a = upd8(s2a, ua, g2, w2);
        const uint4 o2b = upd8(s2b, ub, g2, w2);
        if constexpr (STREAM_EF) m5_core_st_ef_256b(s_base + 2ull * STR_BYTES, l2_pol, o2a, o2b);
        else m5_core_st_na_256b(s_base + 2ull * STR_BYTES, o2a, o2b);
    }
}

/* Vectorized 128-bit Wide-Residual Write for R == 3 BF16 streams (0 redundant expf!). */
__global__ void __launch_bounds__(256) k_wide_write_r3_bf16_u4(
    __nv_bfloat16* __restrict__ streams,
    const __nv_bfloat16* __restrict__ update,
    const float* __restrict__ write_logit,
    const float* __restrict__ retention_logit,
    float max_forget,
    uint32_t T, uint32_t H)
{
    const uint32_t t = blockIdx.y;
    if (t >= T) return;
    const uint32_t vec8 = H >> 3;
    const uint32_t col  = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= vec8) return;

    const uint32_t lane = threadIdx.x & 31u;
    float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f;
    float g0 = 1.0f, g1 = 1.0f, g2 = 1.0f;
    if (lane == 0u) {
        w0 = wide_write_factor(write_logit[0]);
        w1 = wide_write_factor(write_logit[1]);
        w2 = wide_write_factor(write_logit[2]);
        if (retention_logit) {
            g0 = wide_retention_factor(retention_logit[0], max_forget);
            g1 = wide_retention_factor(retention_logit[1], max_forget);
            g2 = wide_retention_factor(retention_logit[2], max_forget);
        }
    }
    w0 = __shfl_sync(0xffffffffu, w0, 0);
    w1 = __shfl_sync(0xffffffffu, w1, 0);
    w2 = __shfl_sync(0xffffffffu, w2, 0);
    g0 = __shfl_sync(0xffffffffu, g0, 0);
    g1 = __shfl_sync(0xffffffffu, g1, 0);
    g2 = __shfl_sync(0xffffffffu, g2, 0);

    const uint4 u4 = reinterpret_cast<const uint4*>(update + (uint64_t)t * H)[col];
    const float u0 = bf16x2_lo_f32(u4.x), u1 = bf16x2_hi_f32(u4.x);
    const float u2 = bf16x2_lo_f32(u4.y), u3 = bf16x2_hi_f32(u4.y);
    const float u4f = bf16x2_lo_f32(u4.z), u5 = bf16x2_hi_f32(u4.z);
    const float u6 = bf16x2_lo_f32(u4.w), u7 = bf16x2_hi_f32(u4.w);

    uint4* base = reinterpret_cast<uint4*>(streams + (uint64_t)t * (3ull * H));
    auto upd_stream = [&](uint32_t r, float g, float w) {
        const uint4 s = base[(uint64_t)r * vec8 + col];
        const uint2 lo = pack_bf16x4(make_float4(
            g * bf16x2_lo_f32(s.x) + w * u0,
            g * bf16x2_hi_f32(s.x) + w * u1,
            g * bf16x2_lo_f32(s.y) + w * u2,
            g * bf16x2_hi_f32(s.y) + w * u3));
        const uint2 hi = pack_bf16x4(make_float4(
            g * bf16x2_lo_f32(s.z) + w * u4f,
            g * bf16x2_hi_f32(s.z) + w * u5,
            g * bf16x2_lo_f32(s.w) + w * u6,
            g * bf16x2_hi_f32(s.w) + w * u7));
        base[(uint64_t)r * vec8 + col] = make_uint4(lo.x, lo.y, hi.x, hi.y);
    };
    upd_stream(0u, g0, w0);
    upd_stream(1u, g1, w1);
    upd_stream(2u, g2, w2);
}

/* Vectorized 128-bit Wide-Residual Write for R == 3 FP32 streams (Flash). */
__global__ void __launch_bounds__(256) k_wide_write_r3_fp32_f4(
    float* __restrict__ streams,
    const __nv_bfloat16* __restrict__ update,
    const float* __restrict__ write_logit,
    const float* __restrict__ retention_logit,
    float max_forget,
    uint32_t T, uint32_t H)
{
    const uint32_t t = blockIdx.y;
    if (t >= T) return;
    const uint32_t vec4 = H >> 2;
    const uint32_t col  = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= vec4) return;

    const uint32_t lane = threadIdx.x & 31u;
    float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f;
    float g0 = 1.0f, g1 = 1.0f, g2 = 1.0f;
    if (lane == 0u) {
        w0 = wide_write_factor(write_logit[0]);
        w1 = wide_write_factor(write_logit[1]);
        w2 = wide_write_factor(write_logit[2]);
        if (retention_logit) {
            g0 = wide_retention_factor(retention_logit[0], max_forget);
            g1 = wide_retention_factor(retention_logit[1], max_forget);
            g2 = wide_retention_factor(retention_logit[2], max_forget);
        }
    }
    w0 = __shfl_sync(0xffffffffu, w0, 0);
    w1 = __shfl_sync(0xffffffffu, w1, 0);
    w2 = __shfl_sync(0xffffffffu, w2, 0);
    g0 = __shfl_sync(0xffffffffu, g0, 0);
    g1 = __shfl_sync(0xffffffffu, g1, 0);
    g2 = __shfl_sync(0xffffffffu, g2, 0);

    const uint2 u2 = reinterpret_cast<const uint2*>(update + (uint64_t)t * H)[col];
    const float u0 = bf16x2_lo_f32(u2.x), u1 = bf16x2_hi_f32(u2.x);
    const float u2f = bf16x2_lo_f32(u2.y), u3 = bf16x2_hi_f32(u2.y);

    float4* base = reinterpret_cast<float4*>(streams + (uint64_t)t * (3ull * H));
    auto upd_stream = [&](uint32_t r, float g, float w) {
        const float4 s = base[(uint64_t)r * vec4 + col];
        base[(uint64_t)r * vec4 + col] = make_float4(
            fmaf(g, s.x, w * u0), fmaf(g, s.y, w * u1),
            fmaf(g, s.z, w * u2f), fmaf(g, s.w, w * u3));
    };
    upd_stream(0u, g0, w0);
    upd_stream(1u, g1, w1);
    upd_stream(2u, g2, w2);
}

__global__ void k_wide_write(
    void* __restrict__ streams,
    const __nv_bfloat16* __restrict__ update,
    const float* __restrict__ write_logit,
    const float* __restrict__ retention_logit,
    float max_forget,
    uint32_t T, uint32_t R, uint32_t H,
    bool residual_fp32)
{
    const uint32_t t = blockIdx.y;
    if (t >= T) return;
    const uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= H) return;

    const float u = __bfloat162float(update[(uint64_t)t * H + col]);
    if (residual_fp32) {
        float* base = reinterpret_cast<float*>(streams) + (uint64_t)t * (uint64_t)R * H;
        for (uint32_t r = 0u; r < R; ++r) {
            const float w = wide_write_factor(write_logit[r]);
            const float g = retention_logit
                ? wide_retention_factor(retention_logit[r], max_forget)
                : 1.0f;
            const uint64_t idx = (uint64_t)r * H + col;
            base[idx] = g * base[idx] + w * u;
        }
    } else {
        __nv_bfloat16* base = reinterpret_cast<__nv_bfloat16*>(streams)
                            + (uint64_t)t * (uint64_t)R * H;
        for (uint32_t r = 0u; r < R; ++r) {
            const float w = wide_write_factor(write_logit[r]);
            const float g = retention_logit
                ? wide_retention_factor(retention_logit[r], max_forget)
                : 1.0f;
            const uint64_t idx = (uint64_t)r * H + col;
            const float x = __bfloat162float(base[idx]);
            base[idx] = __float2bfloat16_rn(g * x + w * u);
        }
    }
}

/* Fused 256-bit (v8.b32) dual-input Wide-Residual Write for R == 3 BF16 streams (H=3072/5632):
 *   Computes branch = bf16_to_f32(update_a) + bf16_to_f32(update_b) in FP32 and updates all 3
 *   wide residual streams in ONE kernel pass (eliminating accumulate=true RMW on d_moe_out and
 *   allowing Track A Shared Expert to overlap concurrently with Track B Routed MoE before ev_join). */
template <uint32_t H, bool STREAM_EF>
__global__ void __launch_bounds__(H >> 4) k_wide_write_r3_bf16_v8_add(
    __nv_bfloat16* __restrict__ streams,
    const __nv_bfloat16* __restrict__ update_a,
    const __nv_bfloat16* __restrict__ update_b,
    const float* __restrict__ write_logit,
    const float* __restrict__ retention_logit,
    float max_forget,
    uint32_t T)
{
    constexpr uint64_t STR_BYTES = (uint64_t)H * 2ull;
    const uint32_t t = blockIdx.x;
    if (t >= T) return;
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;

    float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f;
    float g0 = 1.0f, g1 = 1.0f, g2 = 1.0f;
    if (lane == 0u) {
        w0 = wide_write_factor(write_logit[0]);
        w1 = wide_write_factor(write_logit[1]);
        w2 = wide_write_factor(write_logit[2]);
        if (retention_logit) {
            g0 = wide_retention_factor(retention_logit[0], max_forget);
            g1 = wide_retention_factor(retention_logit[1], max_forget);
            g2 = wide_retention_factor(retention_logit[2], max_forget);
        }
    }
    w0 = __shfl_sync(0xffffffffu, w0, 0);
    w1 = __shfl_sync(0xffffffffu, w1, 0);
    w2 = __shfl_sync(0xffffffffu, w2, 0);
    g0 = __shfl_sync(0xffffffffu, g0, 0);
    g1 = __shfl_sync(0xffffffffu, g1, 0);
    g2 = __shfl_sync(0xffffffffu, g2, 0);

    const uint64_t l2_pol = l2_evict_first_policy();
    const uint8_t* a_ptr  = reinterpret_cast<const uint8_t*>(update_a + (uint64_t)t * H) + (tid << 5);
    const uint8_t* b_ptr  = reinterpret_cast<const uint8_t*>(update_b + (uint64_t)t * H) + (tid << 5);
    uint8_t*       s_base = reinterpret_cast<uint8_t*>(streams + (uint64_t)t * (3ull * H)) + (tid << 5);

    m5_pdl_wait();

    uint4 aa, ab, ba, bb, s0a, s0b;
    if constexpr (STREAM_EF) {
        m5_core_ld_rw_ef_256b(a_ptr, l2_pol, aa, ab);
        m5_core_ld_rw_ef_256b(b_ptr, l2_pol, ba, bb);
        m5_core_ld_rw_ef_256b(s_base + 0ull * STR_BYTES, l2_pol, s0a, s0b);
    } else {
        m5_core_ld_rw_na_256b(a_ptr, aa, ab);
        m5_core_ld_rw_na_256b(b_ptr, ba, bb);
        m5_core_ld_rw_na_256b(s_base + 0ull * STR_BYTES, s0a, s0b);
    }
    m5_pdl_launch_dependents();

    auto add4_bf16 = [](uint32_t a0, uint32_t b0, uint32_t a1, uint32_t b1) -> uint2 {
        return pack_bf16x4(make_float4(
            bf16x2_lo_f32(a0) + bf16x2_lo_f32(b0),
            bf16x2_hi_f32(a0) + bf16x2_hi_f32(b0),
            bf16x2_lo_f32(a1) + bf16x2_lo_f32(b1),
            bf16x2_hi_f32(a1) + bf16x2_hi_f32(b1)));
    };
    const uint2 u01 = add4_bf16(aa.x, ba.x, aa.y, ba.y);
    const uint2 u23 = add4_bf16(aa.z, ba.z, aa.w, ba.w);
    const uint2 u45 = add4_bf16(ab.x, bb.x, ab.y, bb.y);
    const uint2 u67 = add4_bf16(ab.z, bb.z, ab.w, bb.w);
    const uint4 ua  = make_uint4(u01.x, u01.y, u23.x, u23.y);
    const uint4 ub  = make_uint4(u45.x, u45.y, u67.x, u67.y);

    auto upd8 = [](const uint4& s, const uint4& u, float g, float w) -> uint4 {
        return m5_wide_upd8(s, u, g, w);
    };

    {
        const uint4 o0a = upd8(s0a, ua, g0, w0);
        const uint4 o0b = upd8(s0b, ub, g0, w0);
        if constexpr (STREAM_EF) m5_core_st_ef_256b(s_base + 0ull * STR_BYTES, l2_pol, o0a, o0b);
        else m5_core_st_na_256b(s_base + 0ull * STR_BYTES, o0a, o0b);
    }
    {
        uint4 s1a, s1b;
        if constexpr (STREAM_EF) m5_core_ld_rw_ef_256b(s_base + 1ull * STR_BYTES, l2_pol, s1a, s1b);
        else m5_core_ld_rw_na_256b(s_base + 1ull * STR_BYTES, s1a, s1b);
        const uint4 o1a = upd8(s1a, ua, g1, w1);
        const uint4 o1b = upd8(s1b, ub, g1, w1);
        if constexpr (STREAM_EF) m5_core_st_ef_256b(s_base + 1ull * STR_BYTES, l2_pol, o1a, o1b);
        else m5_core_st_na_256b(s_base + 1ull * STR_BYTES, o1a, o1b);
    }
    {
        uint4 s2a, s2b;
        if constexpr (STREAM_EF) m5_core_ld_rw_ef_256b(s_base + 2ull * STR_BYTES, l2_pol, s2a, s2b);
        else m5_core_ld_rw_na_256b(s_base + 2ull * STR_BYTES, s2a, s2b);
        const uint4 o2a = upd8(s2a, ua, g2, w2);
        const uint4 o2b = upd8(s2b, ub, g2, w2);
        if constexpr (STREAM_EF) m5_core_st_ef_256b(s_base + 2ull * STR_BYTES, l2_pol, o2a, o2b);
        else m5_core_st_na_256b(s_base + 2ull * STR_BYTES, o2a, o2b);
    }
}

/* Vectorized 128-bit dual-input Wide-Residual Write for R == 3 BF16 streams (synthetic / general H%8==0). */
__global__ void __launch_bounds__(256) k_wide_write_r3_bf16_u4_add(
    __nv_bfloat16* __restrict__ streams,
    const __nv_bfloat16* __restrict__ update_a,
    const __nv_bfloat16* __restrict__ update_b,
    const float* __restrict__ write_logit,
    const float* __restrict__ retention_logit,
    float max_forget,
    uint32_t T, uint32_t H)
{
    const uint32_t t = blockIdx.y;
    if (t >= T) return;
    const uint32_t vec8 = H >> 3;
    const uint32_t col  = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= vec8) return;

    const uint32_t lane = threadIdx.x & 31u;
    float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f;
    float g0 = 1.0f, g1 = 1.0f, g2 = 1.0f;
    if (lane == 0u) {
        w0 = wide_write_factor(write_logit[0]);
        w1 = wide_write_factor(write_logit[1]);
        w2 = wide_write_factor(write_logit[2]);
        if (retention_logit) {
            g0 = wide_retention_factor(retention_logit[0], max_forget);
            g1 = wide_retention_factor(retention_logit[1], max_forget);
            g2 = wide_retention_factor(retention_logit[2], max_forget);
        }
    }
    w0 = __shfl_sync(0xffffffffu, w0, 0);
    w1 = __shfl_sync(0xffffffffu, w1, 0);
    w2 = __shfl_sync(0xffffffffu, w2, 0);
    g0 = __shfl_sync(0xffffffffu, g0, 0);
    g1 = __shfl_sync(0xffffffffu, g1, 0);
    g2 = __shfl_sync(0xffffffffu, g2, 0);

    const uint4 a4 = reinterpret_cast<const uint4*>(update_a + (uint64_t)t * H)[col];
    const uint4 b4 = reinterpret_cast<const uint4*>(update_b + (uint64_t)t * H)[col];
    const float u0  = bf16x2_lo_f32(a4.x) + bf16x2_lo_f32(b4.x);
    const float u1  = bf16x2_hi_f32(a4.x) + bf16x2_hi_f32(b4.x);
    const float u2  = bf16x2_lo_f32(a4.y) + bf16x2_lo_f32(b4.y);
    const float u3  = bf16x2_hi_f32(a4.y) + bf16x2_hi_f32(b4.y);
    const float u4f = bf16x2_lo_f32(a4.z) + bf16x2_lo_f32(b4.z);
    const float u5  = bf16x2_hi_f32(a4.z) + bf16x2_hi_f32(b4.z);
    const float u6  = bf16x2_lo_f32(a4.w) + bf16x2_lo_f32(b4.w);
    const float u7  = bf16x2_hi_f32(a4.w) + bf16x2_hi_f32(b4.w);

    uint4* base = reinterpret_cast<uint4*>(streams + (uint64_t)t * (3ull * H));
    auto upd_stream = [&](uint32_t r, float g, float w) {
        const uint4 s = base[(uint64_t)r * vec8 + col];
        const uint2 lo = pack_bf16x4(make_float4(
            g * bf16x2_lo_f32(s.x) + w * u0,
            g * bf16x2_hi_f32(s.x) + w * u1,
            g * bf16x2_lo_f32(s.y) + w * u2,
            g * bf16x2_hi_f32(s.y) + w * u3));
        const uint2 hi = pack_bf16x4(make_float4(
            g * bf16x2_lo_f32(s.z) + w * u4f,
            g * bf16x2_hi_f32(s.z) + w * u5,
            g * bf16x2_lo_f32(s.w) + w * u6,
            g * bf16x2_hi_f32(s.w) + w * u7));
        base[(uint64_t)r * vec8 + col] = make_uint4(lo.x, lo.y, hi.x, hi.y);
    };
    upd_stream(0u, g0, w0);
    upd_stream(1u, g1, w1);
    upd_stream(2u, g2, w2);
}

/* Vectorized 128-bit dual-input Wide-Residual Write for R == 3 FP32 streams (Flash). */
__global__ void __launch_bounds__(256) k_wide_write_r3_fp32_f4_add(
    float* __restrict__ streams,
    const __nv_bfloat16* __restrict__ update_a,
    const __nv_bfloat16* __restrict__ update_b,
    const float* __restrict__ write_logit,
    const float* __restrict__ retention_logit,
    float max_forget,
    uint32_t T, uint32_t H)
{
    const uint32_t t = blockIdx.y;
    if (t >= T) return;
    const uint32_t vec4 = H >> 2;
    const uint32_t col  = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= vec4) return;

    const uint32_t lane = threadIdx.x & 31u;
    float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f;
    float g0 = 1.0f, g1 = 1.0f, g2 = 1.0f;
    if (lane == 0u) {
        w0 = wide_write_factor(write_logit[0]);
        w1 = wide_write_factor(write_logit[1]);
        w2 = wide_write_factor(write_logit[2]);
        if (retention_logit) {
            g0 = wide_retention_factor(retention_logit[0], max_forget);
            g1 = wide_retention_factor(retention_logit[1], max_forget);
            g2 = wide_retention_factor(retention_logit[2], max_forget);
        }
    }
    w0 = __shfl_sync(0xffffffffu, w0, 0);
    w1 = __shfl_sync(0xffffffffu, w1, 0);
    w2 = __shfl_sync(0xffffffffu, w2, 0);
    g0 = __shfl_sync(0xffffffffu, g0, 0);
    g1 = __shfl_sync(0xffffffffu, g1, 0);
    g2 = __shfl_sync(0xffffffffu, g2, 0);

    const uint2 a2 = reinterpret_cast<const uint2*>(update_a + (uint64_t)t * H)[col];
    const uint2 b2 = reinterpret_cast<const uint2*>(update_b + (uint64_t)t * H)[col];
    const float u0  = bf16x2_lo_f32(a2.x) + bf16x2_lo_f32(b2.x);
    const float u1  = bf16x2_hi_f32(a2.x) + bf16x2_hi_f32(b2.x);
    const float u2f = bf16x2_lo_f32(a2.y) + bf16x2_lo_f32(b2.y);
    const float u3  = bf16x2_hi_f32(a2.y) + bf16x2_hi_f32(b2.y);

    float4* base = reinterpret_cast<float4*>(streams + (uint64_t)t * (3ull * H));
    auto upd_stream = [&](uint32_t r, float g, float w) {
        const float4 s = base[(uint64_t)r * vec4 + col];
        base[(uint64_t)r * vec4 + col] = make_float4(
            fmaf(g, s.x, w * u0), fmaf(g, s.y, w * u1),
            fmaf(g, s.z, w * u2f), fmaf(g, s.w, w * u3));
    };
    upd_stream(0u, g0, w0);
    upd_stream(1u, g1, w1);
    upd_stream(2u, g2, w2);
}

/* General scalar fallback dual-input Wide-Residual Write for arbitrary R, H, alignment. */
__global__ void k_wide_write_add(
    void* __restrict__ streams,
    const __nv_bfloat16* __restrict__ update_a,
    const __nv_bfloat16* __restrict__ update_b,
    const float* __restrict__ write_logit,
    const float* __restrict__ retention_logit,
    float max_forget,
    uint32_t T, uint32_t R, uint32_t H,
    bool residual_fp32)
{
    const uint32_t t = blockIdx.y;
    if (t >= T) return;
    const uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= H) return;

    const float u = __bfloat162float(update_a[(uint64_t)t * H + col]) +
                    __bfloat162float(update_b[(uint64_t)t * H + col]);
    if (residual_fp32) {
        float* base = reinterpret_cast<float*>(streams) + (uint64_t)t * (uint64_t)R * H;
        for (uint32_t r = 0u; r < R; ++r) {
            const float w = wide_write_factor(write_logit[r]);
            const float g = retention_logit
                ? wide_retention_factor(retention_logit[r], max_forget)
                : 1.0f;
            const uint64_t idx = (uint64_t)r * H + col;
            base[idx] = g * base[idx] + w * u;
        }
    } else {
        __nv_bfloat16* base = reinterpret_cast<__nv_bfloat16*>(streams)
                            + (uint64_t)t * (uint64_t)R * H;
        for (uint32_t r = 0u; r < R; ++r) {
            const float w = wide_write_factor(write_logit[r]);
            const float g = retention_logit
                ? wide_retention_factor(retention_logit[r], max_forget)
                : 1.0f;
            const uint64_t idx = (uint64_t)r * H + col;
            const float x = __bfloat162float(base[idx]);
            base[idx] = __float2bfloat16_rn(g * x + w * u);
        }
    }
}

/* Fused 0-ULP 256-bit (v8.b32) dual-input Wide-Residual Write combining BF16 update_bf16 (d_moe_out)
 * + FP32 update_f32 (d_shared_out_f32):
 *   u = bf16(update_f32 + bf16_to_f32(update_bf16))
 *   streams[r] = bf16(g_r * streams[r] + w_r * u)
 * 100% 0-ULP bit-exact to shared_down_proj(..., accumulate=true, out=d_moe_out) + launch_wide_write! */
template <uint32_t H, bool STREAM_EF>
__global__ void __launch_bounds__(H >> 4) k_wide_write_r3_bf16_v8_add_f32(
    __nv_bfloat16* __restrict__ streams,
    const __nv_bfloat16* __restrict__ update_bf16,
    const float* __restrict__ update_f32,
    const float* __restrict__ write_logit,
    const float* __restrict__ retention_logit,
    float max_forget,
    uint32_t T)
{
    constexpr uint64_t STR_BYTES = (uint64_t)H * 2ull;
    const uint32_t t = blockIdx.x;
    if (t >= T) return;
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;

    float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f;
    float g0 = 1.0f, g1 = 1.0f, g2 = 1.0f;
    if (lane == 0u) {
        w0 = wide_write_factor(write_logit[0]);
        w1 = wide_write_factor(write_logit[1]);
        w2 = wide_write_factor(write_logit[2]);
        if (retention_logit) {
            g0 = wide_retention_factor(retention_logit[0], max_forget);
            g1 = wide_retention_factor(retention_logit[1], max_forget);
            g2 = wide_retention_factor(retention_logit[2], max_forget);
        }
    }
    w0 = __shfl_sync(0xffffffffu, w0, 0);
    w1 = __shfl_sync(0xffffffffu, w1, 0);
    w2 = __shfl_sync(0xffffffffu, w2, 0);
    g0 = __shfl_sync(0xffffffffu, g0, 0);
    g1 = __shfl_sync(0xffffffffu, g1, 0);
    g2 = __shfl_sync(0xffffffffu, g2, 0);

    const uint64_t l2_pol = l2_evict_first_policy();
    const uint8_t* a_ptr  = reinterpret_cast<const uint8_t*>(update_bf16 + (uint64_t)t * H) + (tid << 5);
    const uint8_t* b_ptr  = reinterpret_cast<const uint8_t*>(update_f32  + (uint64_t)t * H) + (tid << 6);
    uint8_t*       s_base = reinterpret_cast<uint8_t*>(streams + (uint64_t)t * (3ull * H)) + (tid << 5);

    m5_pdl_wait();

    uint4 aa, ab, b0a, b0b, b1a, b1b, s0a, s0b;
    if constexpr (STREAM_EF) {
        m5_core_ld_rw_ef_256b(a_ptr, l2_pol, aa, ab);
        m5_core_ld_rw_ef_256b(b_ptr, l2_pol, b0a, b0b);
        m5_core_ld_rw_ef_256b(b_ptr + 32u, l2_pol, b1a, b1b);
        m5_core_ld_rw_ef_256b(s_base + 0ull * STR_BYTES, l2_pol, s0a, s0b);
    } else {
        m5_core_ld_rw_na_256b(a_ptr, aa, ab);
        m5_core_ld_rw_na_256b(b_ptr, b0a, b0b);
        m5_core_ld_rw_na_256b(b_ptr + 32u, b1a, b1b);
        m5_core_ld_rw_na_256b(s_base + 0ull * STR_BYTES, s0a, s0b);
    }
    m5_pdl_launch_dependents();

    auto add4_f32_to_bf16 = [](uint32_t a01, uint32_t a23, const uint4& b4) -> uint2 {
        return pack_bf16x4(make_float4(
            __uint_as_float(b4.x) + bf16x2_lo_f32(a01),
            __uint_as_float(b4.y) + bf16x2_hi_f32(a01),
            __uint_as_float(b4.z) + bf16x2_lo_f32(a23),
            __uint_as_float(b4.w) + bf16x2_hi_f32(a23)));
    };
    const uint2 u01 = add4_f32_to_bf16(aa.x, aa.y, b0a);
    const uint2 u23 = add4_f32_to_bf16(aa.z, aa.w, b0b);
    const uint2 u45 = add4_f32_to_bf16(ab.x, ab.y, b1a);
    const uint2 u67 = add4_f32_to_bf16(ab.z, ab.w, b1b);
    const uint4 ua  = make_uint4(u01.x, u01.y, u23.x, u23.y);
    const uint4 ub  = make_uint4(u45.x, u45.y, u67.x, u67.y);

    auto upd8 = [](const uint4& s, const uint4& u, float g, float w) -> uint4 {
        return m5_wide_upd8(s, u, g, w);
    };

    {
        const uint4 o0a = upd8(s0a, ua, g0, w0);
        const uint4 o0b = upd8(s0b, ub, g0, w0);
        if constexpr (STREAM_EF) m5_core_st_ef_256b(s_base + 0ull * STR_BYTES, l2_pol, o0a, o0b);
        else m5_core_st_na_256b(s_base + 0ull * STR_BYTES, o0a, o0b);
    }
    {
        uint4 s1a, s1b;
        if constexpr (STREAM_EF) m5_core_ld_rw_ef_256b(s_base + 1ull * STR_BYTES, l2_pol, s1a, s1b);
        else m5_core_ld_rw_na_256b(s_base + 1ull * STR_BYTES, s1a, s1b);
        const uint4 o1a = upd8(s1a, ua, g1, w1);
        const uint4 o1b = upd8(s1b, ub, g1, w1);
        if constexpr (STREAM_EF) m5_core_st_ef_256b(s_base + 1ull * STR_BYTES, l2_pol, o1a, o1b);
        else m5_core_st_na_256b(s_base + 1ull * STR_BYTES, o1a, o1b);
    }
    {
        uint4 s2a, s2b;
        if constexpr (STREAM_EF) m5_core_ld_rw_ef_256b(s_base + 2ull * STR_BYTES, l2_pol, s2a, s2b);
        else m5_core_ld_rw_na_256b(s_base + 2ull * STR_BYTES, s2a, s2b);
        const uint4 o2a = upd8(s2a, ua, g2, w2);
        const uint4 o2b = upd8(s2b, ub, g2, w2);
        if constexpr (STREAM_EF) m5_core_st_ef_256b(s_base + 2ull * STR_BYTES, l2_pol, o2a, o2b);
        else m5_core_st_na_256b(s_base + 2ull * STR_BYTES, o2a, o2b);
    }
}

/* Vectorized 128-bit 0-ULP dual-input Wide-Residual Write (BF16 + FP32 -> BF16 streams, H%8==0). */
__global__ void __launch_bounds__(256) k_wide_write_r3_bf16_u4_add_f32(
    __nv_bfloat16* __restrict__ streams,
    const __nv_bfloat16* __restrict__ update_bf16,
    const float* __restrict__ update_f32,
    const float* __restrict__ write_logit,
    const float* __restrict__ retention_logit,
    float max_forget,
    uint32_t T, uint32_t H)
{
    const uint32_t t = blockIdx.y;
    if (t >= T) return;
    const uint32_t vec8 = H >> 3;
    const uint32_t col  = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= vec8) return;

    const uint32_t lane = threadIdx.x & 31u;
    float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f;
    float g0 = 1.0f, g1 = 1.0f, g2 = 1.0f;
    if (lane == 0u) {
        w0 = wide_write_factor(write_logit[0]);
        w1 = wide_write_factor(write_logit[1]);
        w2 = wide_write_factor(write_logit[2]);
        if (retention_logit) {
            g0 = wide_retention_factor(retention_logit[0], max_forget);
            g1 = wide_retention_factor(retention_logit[1], max_forget);
            g2 = wide_retention_factor(retention_logit[2], max_forget);
        }
    }
    w0 = __shfl_sync(0xffffffffu, w0, 0);
    w1 = __shfl_sync(0xffffffffu, w1, 0);
    w2 = __shfl_sync(0xffffffffu, w2, 0);
    g0 = __shfl_sync(0xffffffffu, g0, 0);
    g1 = __shfl_sync(0xffffffffu, g1, 0);
    g2 = __shfl_sync(0xffffffffu, g2, 0);

    const uint4  a4  = reinterpret_cast<const uint4*>(update_bf16 + (uint64_t)t * H)[col];
    const float4 b0  = reinterpret_cast<const float4*>(update_f32 + (uint64_t)t * H)[col * 2u + 0u];
    const float4 b1  = reinterpret_cast<const float4*>(update_f32 + (uint64_t)t * H)[col * 2u + 1u];
    const uint2  ulo = pack_bf16x4(make_float4(
        b0.x + bf16x2_lo_f32(a4.x), b0.y + bf16x2_hi_f32(a4.x),
        b0.z + bf16x2_lo_f32(a4.y), b0.w + bf16x2_hi_f32(a4.y)));
    const uint2  uhi = pack_bf16x4(make_float4(
        b1.x + bf16x2_lo_f32(a4.z), b1.y + bf16x2_hi_f32(a4.z),
        b1.z + bf16x2_lo_f32(a4.w), b1.w + bf16x2_hi_f32(a4.w)));
    const float u0 = bf16x2_lo_f32(ulo.x), u1 = bf16x2_hi_f32(ulo.x);
    const float u2 = bf16x2_lo_f32(ulo.y), u3 = bf16x2_hi_f32(ulo.y);
    const float u4f = bf16x2_lo_f32(uhi.x), u5 = bf16x2_hi_f32(uhi.x);
    const float u6 = bf16x2_lo_f32(uhi.y), u7 = bf16x2_hi_f32(uhi.y);

    uint4* base = reinterpret_cast<uint4*>(streams + (uint64_t)t * (3ull * H));
    auto upd_stream = [&](uint32_t r, float g, float w) {
        const uint4 s = base[(uint64_t)r * vec8 + col];
        const uint2 lo = pack_bf16x4(make_float4(
            g * bf16x2_lo_f32(s.x) + w * u0,
            g * bf16x2_hi_f32(s.x) + w * u1,
            g * bf16x2_lo_f32(s.y) + w * u2,
            g * bf16x2_hi_f32(s.y) + w * u3));
        const uint2 hi = pack_bf16x4(make_float4(
            g * bf16x2_lo_f32(s.z) + w * u4f,
            g * bf16x2_hi_f32(s.z) + w * u5,
            g * bf16x2_lo_f32(s.w) + w * u6,
            g * bf16x2_hi_f32(s.w) + w * u7));
        base[(uint64_t)r * vec8 + col] = make_uint4(lo.x, lo.y, hi.x, hi.y);
    };
    upd_stream(0u, g0, w0);
    upd_stream(1u, g1, w1);
    upd_stream(2u, g2, w2);
}

/* Vectorized 128-bit 0-ULP dual-input Wide-Residual Write (BF16 + FP32 -> FP32 streams, Flash). */
__global__ void __launch_bounds__(256) k_wide_write_r3_fp32_f4_add_f32(
    float* __restrict__ streams,
    const __nv_bfloat16* __restrict__ update_bf16,
    const float* __restrict__ update_f32,
    const float* __restrict__ write_logit,
    const float* __restrict__ retention_logit,
    float max_forget,
    uint32_t T, uint32_t H)
{
    const uint32_t t = blockIdx.y;
    if (t >= T) return;
    const uint32_t vec4 = H >> 2;
    const uint32_t col  = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= vec4) return;

    const uint32_t lane = threadIdx.x & 31u;
    float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f;
    float g0 = 1.0f, g1 = 1.0f, g2 = 1.0f;
    if (lane == 0u) {
        w0 = wide_write_factor(write_logit[0]);
        w1 = wide_write_factor(write_logit[1]);
        w2 = wide_write_factor(write_logit[2]);
        if (retention_logit) {
            g0 = wide_retention_factor(retention_logit[0], max_forget);
            g1 = wide_retention_factor(retention_logit[1], max_forget);
            g2 = wide_retention_factor(retention_logit[2], max_forget);
        }
    }
    w0 = __shfl_sync(0xffffffffu, w0, 0);
    w1 = __shfl_sync(0xffffffffu, w1, 0);
    w2 = __shfl_sync(0xffffffffu, w2, 0);
    g0 = __shfl_sync(0xffffffffu, g0, 0);
    g1 = __shfl_sync(0xffffffffu, g1, 0);
    g2 = __shfl_sync(0xffffffffu, g2, 0);

    const uint2  a2 = reinterpret_cast<const uint2*>(update_bf16 + (uint64_t)t * H)[col];
    const float4 b4 = reinterpret_cast<const float4*>(update_f32 + (uint64_t)t * H)[col];
    const uint2  u2 = pack_bf16x4(make_float4(
        b4.x + bf16x2_lo_f32(a2.x), b4.y + bf16x2_hi_f32(a2.x),
        b4.z + bf16x2_lo_f32(a2.y), b4.w + bf16x2_hi_f32(a2.y)));
    const float u0  = bf16x2_lo_f32(u2.x), u1 = bf16x2_hi_f32(u2.x);
    const float u2f = bf16x2_lo_f32(u2.y), u3 = bf16x2_hi_f32(u2.y);

    float4* base = reinterpret_cast<float4*>(streams + (uint64_t)t * (3ull * H));
    auto upd_stream = [&](uint32_t r, float g, float w) {
        const float4 s = base[(uint64_t)r * vec4 + col];
        base[(uint64_t)r * vec4 + col] = make_float4(
            fmaf(g, s.x, w * u0), fmaf(g, s.y, w * u1),
            fmaf(g, s.z, w * u2f), fmaf(g, s.w, w * u3));
    };
    upd_stream(0u, g0, w0);
    upd_stream(1u, g1, w1);
    upd_stream(2u, g2, w2);
}

/* General scalar fallback 0-ULP dual-input Wide-Residual Write (BF16 + FP32). */
__global__ void k_wide_write_add_f32(
    void* __restrict__ streams,
    const __nv_bfloat16* __restrict__ update_bf16,
    const float* __restrict__ update_f32,
    const float* __restrict__ write_logit,
    const float* __restrict__ retention_logit,
    float max_forget,
    uint32_t T, uint32_t R, uint32_t H,
    bool residual_fp32)
{
    const uint32_t t = blockIdx.y;
    if (t >= T) return;
    const uint32_t col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= H) return;

    const float u = __bfloat162float(__float2bfloat16_rn(
        update_f32[(uint64_t)t * H + col] + __bfloat162float(update_bf16[(uint64_t)t * H + col])));
    if (residual_fp32) {
        float* base = reinterpret_cast<float*>(streams) + (uint64_t)t * (uint64_t)R * H;
        for (uint32_t r = 0u; r < R; ++r) {
            const float w = wide_write_factor(write_logit[r]);
            const float g = retention_logit
                ? wide_retention_factor(retention_logit[r], max_forget)
                : 1.0f;
            const uint64_t idx = (uint64_t)r * H + col;
            base[idx] = g * base[idx] + w * u;
        }
    } else {
        __nv_bfloat16* base = reinterpret_cast<__nv_bfloat16*>(streams)
                            + (uint64_t)t * (uint64_t)R * H;
        for (uint32_t r = 0u; r < R; ++r) {
            const float w = wide_write_factor(write_logit[r]);
            const float g = retention_logit
                ? wide_retention_factor(retention_logit[r], max_forget)
                : 1.0f;
            const uint64_t idx = (uint64_t)r * H + col;
            const float x = __bfloat162float(base[idx]);
            base[idx] = __float2bfloat16_rn(g * x + w * u);
        }
    }
}

/* ============================================================================
 * 1B. Fused Layer-Boundary Wide-Residual Write + 1 or 2 Immediate Read+RMSNorm(s)
 *     - MODE 0: single BF16 update_a
 *     - MODE 1: dual BF16 update_a + update_b -> BF16 rounded
 *     - MODE 2: dual BF16 update_a + FP32 update_f32 -> BF16 rounded
 *     - v8 (T >= 64, 192/352 threads, 256-bit LDG/STG, zero-SMEM): 0-ULP bit-exact
 *       to k_wide_write_r3_bf16_v8* + k_wide_read_rmsnorm_r3_bf16_v8_1pass!
 *     - exact (T < 64, 256 threads, 128-bit LDG/STG, strided-256 sum_sq): 0-ULP
 *       bit-exact to k_wide_write_r3_bf16_v8* + k_wide_read_rmsnorm_r3_bf16_exact!
 *     - Supports out_a == update_a in-place (every CTA reads update_a[t,:] fully
 *       before __syncthreads() and writes out_a[t,:] strictly after __syncthreads()).
 * ============================================================================ */

enum M5WideWriteFusionMode : int {
    M5_WWF_SINGLE   = 0,
    M5_WWF_ADD_BF16 = 1,
    M5_WWF_ADD_F32  = 2
};

template <uint32_t H, int MODE, bool DUAL_READ, bool STREAM_EF>
__global__ void __launch_bounds__(
    H >> 4,
    (DUAL_READ ? (H <= 3072u ? 3 : 1) : (H <= 3072u ? 4 : 2)))
k_wide_write_and_read_rmsnorm_r3_bf16_v8(
    __nv_bfloat16* __restrict__ streams,
    const __nv_bfloat16* __restrict__ update_a,
    const __nv_bfloat16* __restrict__ update_b,
    const float* __restrict__ update_f32,
    const float* __restrict__ write_logit,
    const float* __restrict__ retention_logit,
    float max_forget,
    const float* __restrict__ read_logit_a,
    const __nv_bfloat16* __restrict__ norm_w_a,
    __nv_bfloat16* __restrict__ out_a,
    const float* __restrict__ read_logit_b,
    const __nv_bfloat16* __restrict__ norm_w_b,
    __nv_bfloat16* __restrict__ out_b,
    uint32_t T, float eps)
{
    constexpr uint32_t VEC16     = H >> 4;
    constexpr int      NWARPS    = (int)(VEC16 >> 5);
    constexpr uint64_t STR_BYTES = (uint64_t)H * 2ull;

    const uint32_t bidx = blockIdx.x;
    if (bidx >= T) return;
    const uint32_t t    = T - 1u - bidx;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    /* Compute write/retention scalars BEFORE fenced PDL wait; defer read_logit scalars
     * until after the stream burst-load/update/store to keep peak register pressure <= 48! */
    float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f;
    float g0 = 1.0f, g1 = 1.0f, g2 = 1.0f;
    if (lane == 0u) {
        w0 = wide_write_factor(write_logit[0]);
        w1 = wide_write_factor(write_logit[1]);
        w2 = wide_write_factor(write_logit[2]);
        if (retention_logit) {
            g0 = wide_retention_factor(retention_logit[0], max_forget);
            g1 = wide_retention_factor(retention_logit[1], max_forget);
            g2 = wide_retention_factor(retention_logit[2], max_forget);
        }
    }
    w0 = __shfl_sync(0xffffffffu, w0, 0);
    w1 = __shfl_sync(0xffffffffu, w1, 0);
    w2 = __shfl_sync(0xffffffffu, w2, 0);
    g0 = __shfl_sync(0xffffffffu, g0, 0);
    g1 = __shfl_sync(0xffffffffu, g1, 0);
    g2 = __shfl_sync(0xffffffffu, g2, 0);

    const uint64_t l2_pol = l2_evict_first_policy();
    uint8_t* s_base = reinterpret_cast<uint8_t*>(streams + (uint64_t)t * (3ull * H)) + (tid << 5);

    m5_pdl_wait_fenced((uint32_t)(T == 0xFFFFFFFFu));

    /* 1. Burst-load update + ALL 3 streams together (eliminates 3x serialized DRAM round-trips!) */
    uint4 ua, ub;
    uint4 s0a, s0b, s1a, s1b, s2a, s2b;
    if constexpr (MODE == M5_WWF_SINGLE) {
        const uint8_t* u_ptr = reinterpret_cast<const uint8_t*>(update_a + (uint64_t)t * H) + (tid << 5);
        if constexpr (STREAM_EF) {
            m5_core_ld_rw_ef_256b(u_ptr, l2_pol, ua, ub);
            m5_core_ld_rw_ef_256b(s_base + 0ull * STR_BYTES, l2_pol, s0a, s0b);
            m5_core_ld_rw_ef_256b(s_base + 1ull * STR_BYTES, l2_pol, s1a, s1b);
            m5_core_ld_rw_ef_256b(s_base + 2ull * STR_BYTES, l2_pol, s2a, s2b);
        } else {
            m5_core_ld_rw_na_256b(u_ptr, ua, ub);
            m5_core_ld_rw_na_256b(s_base + 0ull * STR_BYTES, s0a, s0b);
            m5_core_ld_rw_na_256b(s_base + 1ull * STR_BYTES, s1a, s1b);
            m5_core_ld_rw_na_256b(s_base + 2ull * STR_BYTES, s2a, s2b);
        }
    } else if constexpr (MODE == M5_WWF_ADD_BF16) {
        const uint8_t* a_ptr = reinterpret_cast<const uint8_t*>(update_a + (uint64_t)t * H) + (tid << 5);
        const uint8_t* b_ptr = reinterpret_cast<const uint8_t*>(update_b + (uint64_t)t * H) + (tid << 5);
        uint4 aa, ab, ba, bb;
        if constexpr (STREAM_EF) {
            m5_core_ld_rw_ef_256b(a_ptr, l2_pol, aa, ab);
            m5_core_ld_rw_ef_256b(b_ptr, l2_pol, ba, bb);
            m5_core_ld_rw_ef_256b(s_base + 0ull * STR_BYTES, l2_pol, s0a, s0b);
            m5_core_ld_rw_ef_256b(s_base + 1ull * STR_BYTES, l2_pol, s1a, s1b);
            m5_core_ld_rw_ef_256b(s_base + 2ull * STR_BYTES, l2_pol, s2a, s2b);
        } else {
            m5_core_ld_rw_na_256b(a_ptr, aa, ab);
            m5_core_ld_rw_na_256b(b_ptr, ba, bb);
            m5_core_ld_rw_na_256b(s_base + 0ull * STR_BYTES, s0a, s0b);
            m5_core_ld_rw_na_256b(s_base + 1ull * STR_BYTES, s1a, s1b);
            m5_core_ld_rw_na_256b(s_base + 2ull * STR_BYTES, s2a, s2b);
        }
        auto add4_bf16 = [](uint32_t a0, uint32_t b0, uint32_t a1, uint32_t b1) -> uint2 {
            return pack_bf16x4(make_float4(
                bf16x2_lo_f32(a0) + bf16x2_lo_f32(b0),
                bf16x2_hi_f32(a0) + bf16x2_hi_f32(b0),
                bf16x2_lo_f32(a1) + bf16x2_lo_f32(b1),
                bf16x2_hi_f32(a1) + bf16x2_hi_f32(b1)));
        };
        const uint2 u01 = add4_bf16(aa.x, ba.x, aa.y, ba.y);
        const uint2 u23 = add4_bf16(aa.z, ba.z, aa.w, ba.w);
        const uint2 u45 = add4_bf16(ab.x, bb.x, ab.y, bb.y);
        const uint2 u67 = add4_bf16(ab.z, bb.z, ab.w, bb.w);
        ua = make_uint4(u01.x, u01.y, u23.x, u23.y);
        ub = make_uint4(u45.x, u45.y, u67.x, u67.y);
    } else {
        const uint8_t* a_ptr = reinterpret_cast<const uint8_t*>(update_a + (uint64_t)t * H) + (tid << 5);
        const uint8_t* b_ptr = reinterpret_cast<const uint8_t*>(update_f32 + (uint64_t)t * H) + (tid << 6);
        auto add4_f32_to_bf16 = [](uint32_t a01, uint32_t a23, const uint4& b4) -> uint2 {
            return pack_bf16x4(make_float4(
                __uint_as_float(b4.x) + bf16x2_lo_f32(a01),
                __uint_as_float(b4.y) + bf16x2_hi_f32(a01),
                __uint_as_float(b4.z) + bf16x2_lo_f32(a23),
                __uint_as_float(b4.w) + bf16x2_hi_f32(a23)));
        };
        uint4 aa, ab;
        if constexpr (STREAM_EF) m5_core_ld_rw_ef_256b(a_ptr, l2_pol, aa, ab);
        else m5_core_ld_rw_na_256b(a_ptr, aa, ab);
        {
            uint4 b0a, b0b;
            if constexpr (STREAM_EF) m5_core_ld_rw_ef_256b(b_ptr, l2_pol, b0a, b0b);
            else m5_core_ld_rw_na_256b(b_ptr, b0a, b0b);
            const uint2 u01 = add4_f32_to_bf16(aa.x, aa.y, b0a);
            const uint2 u23 = add4_f32_to_bf16(aa.z, aa.w, b0b);
            ua = make_uint4(u01.x, u01.y, u23.x, u23.y);
        }
        {
            uint4 b1a, b1b;
            if constexpr (STREAM_EF) m5_core_ld_rw_ef_256b(b_ptr + 32u, l2_pol, b1a, b1b);
            else m5_core_ld_rw_na_256b(b_ptr + 32u, b1a, b1b);
            const uint2 u45 = add4_f32_to_bf16(ab.x, ab.y, b1a);
            const uint2 u67 = add4_f32_to_bf16(ab.z, ab.w, b1b);
            ub = make_uint4(u45.x, u45.y, u67.x, u67.y);
        }
        if constexpr (STREAM_EF) {
            m5_core_ld_rw_ef_256b(s_base + 0ull * STR_BYTES, l2_pol, s0a, s0b);
            m5_core_ld_rw_ef_256b(s_base + 1ull * STR_BYTES, l2_pol, s1a, s1b);
            m5_core_ld_rw_ef_256b(s_base + 2ull * STR_BYTES, l2_pol, s2a, s2b);
        } else {
            m5_core_ld_rw_na_256b(s_base + 0ull * STR_BYTES, s0a, s0b);
            m5_core_ld_rw_na_256b(s_base + 1ull * STR_BYTES, s1a, s1b);
            m5_core_ld_rw_na_256b(s_base + 2ull * STR_BYTES, s2a, s2b);
        }
    }

    /* 2. In-place stream update & back-to-back 256-bit stores (single read -> write phase!) */
    s0a = m5_wide_upd8(s0a, ua, g0, w0);
    s0b = m5_wide_upd8(s0b, ub, g0, w0);
    if constexpr (STREAM_EF) m5_core_st_ef_256b(s_base + 0ull * STR_BYTES, l2_pol, s0a, s0b);
    else m5_core_st_na_256b(s_base + 0ull * STR_BYTES, s0a, s0b);

    s1a = m5_wide_upd8(s1a, ua, g1, w1);
    s1b = m5_wide_upd8(s1b, ub, g1, w1);
    if constexpr (STREAM_EF) m5_core_st_ef_256b(s_base + 1ull * STR_BYTES, l2_pol, s1a, s1b);
    else m5_core_st_na_256b(s_base + 1ull * STR_BYTES, s1a, s1b);

    s2a = m5_wide_upd8(s2a, ua, g2, w2);
    s2b = m5_wide_upd8(s2b, ub, g2, w2);
    if constexpr (STREAM_EF) m5_core_st_ef_256b(s_base + 2ull * STR_BYTES, l2_pol, s2a, s2b);
    else m5_core_st_na_256b(s_base + 2ull * STR_BYTES, s2a, s2b);

    /* 3. Compute 0-ULP bit-exact combined BF16x16 read(s) directly from (s0, s1, s2) with ZERO
     *    persistent FP32 accumulators (cuts live regs by 16-32 vs streaming accumulation!) */
    float fa0 = 0.0f, fa1 = 0.0f, fa2 = 0.0f;
    float fb0 = 0.0f, fb1 = 0.0f, fb2 = 0.0f;
    if (lane == 0u) {
        fa0 = wide_read_factor(read_logit_a[0]);
        fa1 = wide_read_factor(read_logit_a[1]);
        fa2 = wide_read_factor(read_logit_a[2]);
        if constexpr (DUAL_READ) {
            fb0 = wide_read_factor(read_logit_b[0]);
            fb1 = wide_read_factor(read_logit_b[1]);
            fb2 = wide_read_factor(read_logit_b[2]);
        }
    }
    fa0 = __shfl_sync(0xffffffffu, fa0, 0);
    fa1 = __shfl_sync(0xffffffffu, fa1, 0);
    fa2 = __shfl_sync(0xffffffffu, fa2, 0);
    if constexpr (DUAL_READ) {
        fb0 = __shfl_sync(0xffffffffu, fb0, 0);
        fb1 = __shfl_sync(0xffffffffu, fb1, 0);
        fb2 = __shfl_sync(0xffffffffu, fb2, 0);
    }

    auto comb4 = [](uint32_t a0, uint32_t a1, uint32_t a2,
                    uint32_t b0, uint32_t b1, uint32_t b2,
                    float f0, float f1, float f2) -> uint2 {
        return pack_bf16x4(make_float4(
            fmaf(f2, bf16x2_lo_f32(a2), fmaf(f1, bf16x2_lo_f32(a1), f0 * bf16x2_lo_f32(a0))),
            fmaf(f2, bf16x2_hi_f32(a2), fmaf(f1, bf16x2_hi_f32(a1), f0 * bf16x2_hi_f32(a0))),
            fmaf(f2, bf16x2_lo_f32(b2), fmaf(f1, bf16x2_lo_f32(b1), f0 * bf16x2_lo_f32(b0))),
            fmaf(f2, bf16x2_hi_f32(b2), fmaf(f1, bf16x2_hi_f32(b1), f0 * bf16x2_hi_f32(b0)))));
    };

    const uint2 xa0 = comb4(s0a.x, s1a.x, s2a.x, s0a.y, s1a.y, s2a.y, fa0, fa1, fa2);
    const uint2 xa1 = comb4(s0a.z, s1a.z, s2a.z, s0a.w, s1a.w, s2a.w, fa0, fa1, fa2);
    const uint2 xa2 = comb4(s0b.x, s1b.x, s2b.x, s0b.y, s1b.y, s2b.y, fa0, fa1, fa2);
    const uint2 xa3 = comb4(s0b.z, s1b.z, s2b.z, s0b.w, s1b.w, s2b.w, fa0, fa1, fa2);

    uint2 xb0 = make_uint2(0u, 0u), xb1 = make_uint2(0u, 0u);
    uint2 xb2 = make_uint2(0u, 0u), xb3 = make_uint2(0u, 0u);
    if constexpr (DUAL_READ) {
        xb0 = comb4(s0a.x, s1a.x, s2a.x, s0a.y, s1a.y, s2a.y, fb0, fb1, fb2);
        xb1 = comb4(s0a.z, s1a.z, s2a.z, s0a.w, s1a.w, s2a.w, fb0, fb1, fb2);
        xb2 = comb4(s0b.x, s1b.x, s2b.x, s0b.y, s1b.y, s2b.y, fb0, fb1, fb2);
        xb3 = comb4(s0b.z, s1b.z, s2b.z, s0b.w, s1b.w, s2b.w, fb0, fb1, fb2);
    }

    auto sq2 = [](uint32_t u, float acc) -> float {
        const float lo = bf16x2_lo_f32(u);
        const float hi = bf16x2_hi_f32(u);
        return fmaf(hi, hi, fmaf(lo, lo, acc));
    };

    const float sum_a = sq2(xa0.x, sq2(xa0.y, sq2(xa1.x, sq2(xa1.y, 0.0f))))
                      + sq2(xa2.x, sq2(xa2.y, sq2(xa3.x, sq2(xa3.y, 0.0f))));
    float inv_rms_a = 0.0f;
    float inv_rms_b = 0.0f;

    if constexpr (!DUAL_READ) {
        __shared__ float s_red[NWARPS];
        inv_rms_a = rsqrtf(m5_block_sum_once<NWARPS>(sum_a, s_red) * (1.0f / (float)H) + eps);
    } else {
        const float sum_b = sq2(xb0.x, sq2(xb0.y, sq2(xb1.x, sq2(xb1.y, 0.0f))))
                          + sq2(xb2.x, sq2(xb2.y, sq2(xb3.x, sq2(xb3.y, 0.0f))));
        __shared__ float s_red[2][NWARPS];
        const float wa = warp_sum(sum_a);
        const float wb = warp_sum(sum_b);
        if (lane == 0u) {
            s_red[0][warp] = wa;
            s_red[1][warp] = wb;
        }
        __syncthreads();
        float tot_a = 0.0f, tot_b = 0.0f;
        #pragma unroll
        for (int w = 0; w < NWARPS; ++w) {
            tot_a += s_red[0][w];
            tot_b += s_red[1][w];
        }
        inv_rms_a = rsqrtf(tot_a * (1.0f / (float)H) + eps);
        inv_rms_b = rsqrtf(tot_b * (1.0f / (float)H) + eps);
    }

    m5_pdl_launch_dependents();

    auto norm4 = [](const uint2& xv, uint32_t nw0, uint32_t nw1, float irms) -> uint2 {
        return pack_bf16x4(make_float4(
            bf16x2_lo_f32(xv.x) * irms * bf16x2_lo_f32(nw0),
            bf16x2_hi_f32(xv.x) * irms * bf16x2_hi_f32(nw0),
            bf16x2_lo_f32(xv.y) * irms * bf16x2_lo_f32(nw1),
            bf16x2_hi_f32(xv.y) * irms * bf16x2_hi_f32(nw1)));
    };

    {
        uint4 wa, wb;
        m5_core_ld_nc_256b(reinterpret_cast<const uint8_t*>(norm_w_a) + (tid << 5), wa, wb);
        const uint2 o0 = norm4(xa0, wa.x, wa.y, inv_rms_a);
        const uint2 o1 = norm4(xa1, wa.z, wa.w, inv_rms_a);
        const uint2 o2 = norm4(xa2, wb.x, wb.y, inv_rms_a);
        const uint2 o3 = norm4(xa3, wb.z, wb.w, inv_rms_a);
        /* When DUAL_READ && STREAM_EF, out_a is d_moe_routed_in (deferred until after mixer) while
         * out_b is d_x_norm (consumed immediately next); stream out_a with L2::evict_first so
         * out_b stays 100% L2-resident without 50 MiB > 24 MiB L2 thrash! */
        if constexpr (DUAL_READ && STREAM_EF) {
            m5_core_st_ef_256b(reinterpret_cast<uint8_t*>(out_a + (uint64_t)t * H) + (tid << 5),
                               l2_evict_first_policy(),
                               make_uint4(o0.x, o0.y, o1.x, o1.y),
                               make_uint4(o2.x, o2.y, o3.x, o3.y));
        } else {
            m5_core_st_na_256b(reinterpret_cast<uint8_t*>(out_a + (uint64_t)t * H) + (tid << 5),
                               make_uint4(o0.x, o0.y, o1.x, o1.y),
                               make_uint4(o2.x, o2.y, o3.x, o3.y));
        }
    }
    if constexpr (DUAL_READ) {
        uint4 wa, wb;
        m5_core_ld_nc_256b(reinterpret_cast<const uint8_t*>(norm_w_b) + (tid << 5), wa, wb);
        const uint2 o0 = norm4(xb0, wa.x, wa.y, inv_rms_b);
        const uint2 o1 = norm4(xb1, wa.z, wa.w, inv_rms_b);
        const uint2 o2 = norm4(xb2, wb.x, wb.y, inv_rms_b);
        const uint2 o3 = norm4(xb3, wb.z, wb.w, inv_rms_b);
        m5_core_st_na_256b(reinterpret_cast<uint8_t*>(out_b + (uint64_t)t * H) + (tid << 5),
                           make_uint4(o0.x, o0.y, o1.x, o1.y),
                           make_uint4(o2.x, o2.y, o3.x, o3.y));
    }
}

template <uint32_t H, int MODE, bool DUAL_READ>
__global__ void __launch_bounds__(256) k_wide_write_and_read_rmsnorm_r3_bf16_exact(
    __nv_bfloat16* __restrict__ streams,
    const __nv_bfloat16* __restrict__ update_a,
    const __nv_bfloat16* __restrict__ update_b,
    const float* __restrict__ update_f32,
    const float* __restrict__ write_logit,
    const float* __restrict__ retention_logit,
    float max_forget,
    const float* __restrict__ read_logit_a,
    const __nv_bfloat16* __restrict__ norm_w_a,
    __nv_bfloat16* __restrict__ out_a,
    const float* __restrict__ read_logit_b,
    const __nv_bfloat16* __restrict__ norm_w_b,
    __nv_bfloat16* __restrict__ out_b,
    uint32_t T, float eps)
{
    constexpr uint32_t VEC8 = H >> 3;

    const uint32_t t = blockIdx.x;
    if (t >= T) return;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    float w0 = 0.0f, w1 = 0.0f, w2 = 0.0f;
    float g0 = 1.0f, g1 = 1.0f, g2 = 1.0f;
    float fa0 = 0.0f, fa1 = 0.0f, fa2 = 0.0f;
    float fb0 = 0.0f, fb1 = 0.0f, fb2 = 0.0f;
    if (lane == 0u) {
        w0 = wide_write_factor(write_logit[0]);
        w1 = wide_write_factor(write_logit[1]);
        w2 = wide_write_factor(write_logit[2]);
        if (retention_logit) {
            g0 = wide_retention_factor(retention_logit[0], max_forget);
            g1 = wide_retention_factor(retention_logit[1], max_forget);
            g2 = wide_retention_factor(retention_logit[2], max_forget);
        }
        fa0 = wide_read_factor(read_logit_a[0]);
        fa1 = wide_read_factor(read_logit_a[1]);
        fa2 = wide_read_factor(read_logit_a[2]);
        if constexpr (DUAL_READ) {
            fb0 = wide_read_factor(read_logit_b[0]);
            fb1 = wide_read_factor(read_logit_b[1]);
            fb2 = wide_read_factor(read_logit_b[2]);
        }
    }
    w0  = __shfl_sync(0xffffffffu, w0, 0);
    w1  = __shfl_sync(0xffffffffu, w1, 0);
    w2  = __shfl_sync(0xffffffffu, w2, 0);
    g0  = __shfl_sync(0xffffffffu, g0, 0);
    g1  = __shfl_sync(0xffffffffu, g1, 0);
    g2  = __shfl_sync(0xffffffffu, g2, 0);
    fa0 = __shfl_sync(0xffffffffu, fa0, 0);
    fa1 = __shfl_sync(0xffffffffu, fa1, 0);
    fa2 = __shfl_sync(0xffffffffu, fa2, 0);
    if constexpr (DUAL_READ) {
        fb0 = __shfl_sync(0xffffffffu, fb0, 0);
        fb1 = __shfl_sync(0xffffffffu, fb1, 0);
        fb2 = __shfl_sync(0xffffffffu, fb2, 0);
    }

    __shared__ __align__(16) __nv_bfloat16 s_xa[H];
    __shared__ __align__(16) __nv_bfloat16 s_xb[DUAL_READ ? H : 8];
    __shared__ float s_red[2][8];

    uint4*       sbase = reinterpret_cast<uint4*>(streams + (uint64_t)t * (3ull * H));
    const uint4* wv_a  = reinterpret_cast<const uint4*>(norm_w_a);
    const uint4* wv_b  = DUAL_READ ? reinterpret_cast<const uint4*>(norm_w_b) : nullptr;
    uint4*       sxa4  = reinterpret_cast<uint4*>(s_xa);
    uint4*       sxb4  = reinterpret_cast<uint4*>(s_xb);

    /* Pre-fetch first norm_w slice(s) BEFORE fenced PDL wait! */
    const uint4 w4_pre_a = (tid < VEC8) ? m5_core_ld_nc_128b(wv_a + tid) : make_uint4(0u, 0u, 0u, 0u);
    const uint4 w4_pre_b = (DUAL_READ && tid < VEC8) ? m5_core_ld_nc_128b(wv_b + tid) : make_uint4(0u, 0u, 0u, 0u);

    m5_pdl_wait_fenced((uint32_t)(T == 0xFFFFFFFFu));

    const uint4*  ua_v = reinterpret_cast<const uint4*>(update_a + (uint64_t)t * H);
    const uint4*  ub_v = (MODE == M5_WWF_ADD_BF16) ? reinterpret_cast<const uint4*>(update_b + (uint64_t)t * H) : nullptr;
    const float4* uf_v = (MODE == M5_WWF_ADD_F32)  ? reinterpret_cast<const float4*>(update_f32 + (uint64_t)t * H) : nullptr;

    auto upd8 = [](const uint4& s, const uint4& u, float g, float w) -> uint4 {
        return m5_wide_upd8(s, u, g, w);
    };

    auto comb8 = [](const uint4& o0, const uint4& o1, const uint4& o2,
                    float f0, float f1, float f2) -> uint4 {
        const uint2 lo = pack_bf16x4(make_float4(
            fmaf(f2, bf16x2_lo_f32(o2.x), fmaf(f1, bf16x2_lo_f32(o1.x), f0 * bf16x2_lo_f32(o0.x))),
            fmaf(f2, bf16x2_hi_f32(o2.x), fmaf(f1, bf16x2_hi_f32(o1.x), f0 * bf16x2_hi_f32(o0.x))),
            fmaf(f2, bf16x2_lo_f32(o2.y), fmaf(f1, bf16x2_lo_f32(o1.y), f0 * bf16x2_lo_f32(o0.y))),
            fmaf(f2, bf16x2_hi_f32(o2.y), fmaf(f1, bf16x2_hi_f32(o1.y), f0 * bf16x2_hi_f32(o0.y)))));
        const uint2 hi = pack_bf16x4(make_float4(
            fmaf(f2, bf16x2_lo_f32(o2.z), fmaf(f1, bf16x2_lo_f32(o1.z), f0 * bf16x2_lo_f32(o0.z))),
            fmaf(f2, bf16x2_hi_f32(o2.z), fmaf(f1, bf16x2_hi_f32(o1.z), f0 * bf16x2_hi_f32(o0.z))),
            fmaf(f2, bf16x2_lo_f32(o2.w), fmaf(f1, bf16x2_lo_f32(o1.w), f0 * bf16x2_lo_f32(o0.w))),
            fmaf(f2, bf16x2_hi_f32(o2.w), fmaf(f1, bf16x2_hi_f32(o1.w), f0 * bf16x2_hi_f32(o0.w)))));
        return make_uint4(lo.x, lo.y, hi.x, hi.y);
    };

    for (uint32_t vi = tid; vi < VEC8; vi += 256u) {
        uint4 u4;
        if constexpr (MODE == M5_WWF_SINGLE) {
            u4 = m5_pdl_ld_u4(ua_v + vi);
        } else if constexpr (MODE == M5_WWF_ADD_BF16) {
            const uint4 a4 = m5_pdl_ld_u4(ua_v + vi);
            const uint4 b4 = m5_pdl_ld_u4(ub_v + vi);
            const uint2 lo = pack_bf16x4(make_float4(
                bf16x2_lo_f32(a4.x) + bf16x2_lo_f32(b4.x),
                bf16x2_hi_f32(a4.x) + bf16x2_hi_f32(b4.x),
                bf16x2_lo_f32(a4.y) + bf16x2_lo_f32(b4.y),
                bf16x2_hi_f32(a4.y) + bf16x2_hi_f32(b4.y)));
            const uint2 hi = pack_bf16x4(make_float4(
                bf16x2_lo_f32(a4.z) + bf16x2_lo_f32(b4.z),
                bf16x2_hi_f32(a4.z) + bf16x2_hi_f32(b4.z),
                bf16x2_lo_f32(a4.w) + bf16x2_lo_f32(b4.w),
                bf16x2_hi_f32(a4.w) + bf16x2_hi_f32(b4.w)));
            u4 = make_uint4(lo.x, lo.y, hi.x, hi.y);
        } else {
            const uint4  a4 = m5_pdl_ld_u4(ua_v + vi);
            const float4 f0 = m5_pdl_ld_f4(uf_v + vi * 2u + 0u);
            const float4 f1 = m5_pdl_ld_f4(uf_v + vi * 2u + 1u);
            const uint2 lo = pack_bf16x4(make_float4(
                f0.x + bf16x2_lo_f32(a4.x), f0.y + bf16x2_hi_f32(a4.x),
                f0.z + bf16x2_lo_f32(a4.y), f0.w + bf16x2_hi_f32(a4.y)));
            const uint2 hi = pack_bf16x4(make_float4(
                f1.x + bf16x2_lo_f32(a4.z), f1.y + bf16x2_hi_f32(a4.z),
                f1.z + bf16x2_lo_f32(a4.w), f1.w + bf16x2_hi_f32(a4.w)));
            u4 = make_uint4(lo.x, lo.y, hi.x, hi.y);
        }

        const uint4 o0 = upd8(m5_pdl_ld_u4(sbase + 0u * VEC8 + vi), u4, g0, w0);
        const uint4 o1 = upd8(m5_pdl_ld_u4(sbase + 1u * VEC8 + vi), u4, g1, w1);
        const uint4 o2 = upd8(m5_pdl_ld_u4(sbase + 2u * VEC8 + vi), u4, g2, w2);
        sbase[0u * VEC8 + vi] = o0;
        sbase[1u * VEC8 + vi] = o1;
        sbase[2u * VEC8 + vi] = o2;

        sxa4[vi] = comb8(o0, o1, o2, fa0, fa1, fa2);
        if constexpr (DUAL_READ) {
            sxb4[vi] = comb8(o0, o1, o2, fb0, fb1, fb2);
        }
    }
    __syncthreads();

    float sum_sq_a = 0.0f;
    float sum_sq_b = 0.0f;
    #pragma unroll
    for (uint32_t i = tid; i < H; i += 256u) {
        const float xa = __bfloat162float(s_xa[i]);
        sum_sq_a += xa * xa;
        if constexpr (DUAL_READ) {
            const float xb = __bfloat162float(s_xb[i]);
            sum_sq_b += xb * xb;
        }
    }

    float inv_rms_a = 0.0f;
    float inv_rms_b = 0.0f;
    if constexpr (!DUAL_READ) {
        const float total_sq_a = m5_block_sum_once<8>(sum_sq_a, s_red[0]);
        inv_rms_a = rsqrtf(total_sq_a * fast_rcp_f32((float)H) + eps);
    } else {
        const float wa = warp_sum(sum_sq_a);
        const float wb = warp_sum(sum_sq_b);
        if (lane == 0u) {
            s_red[0][warp] = wa;
            s_red[1][warp] = wb;
        }
        __syncthreads();
        float tot_a = 0.0f, tot_b = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            tot_a += s_red[0][w];
            tot_b += s_red[1][w];
        }
        const float inv_H = fast_rcp_f32((float)H);
        inv_rms_a = rsqrtf(tot_a * inv_H + eps);
        inv_rms_b = rsqrtf(tot_b * inv_H + eps);
    }

    /* For DUAL_READ=true (MoE layer boundary immediately preceding ev_fork), do NOT fire
     * PREEXIT early on st: otherwise Track A's 290-CTA gdp_in_proj launches via PDL ahead
     * of the cross-stream ev_fork dependency, delaying Track B persistent MoE on c=16! */
    if constexpr (!DUAL_READ) {
        m5_pdl_launch_dependents();
    }

    auto norm8 = [](const uint4& x4, const uint4& w4, float irms) -> uint4 {
        const uint2 lo = pack_bf16x4(make_float4(
            bf16x2_lo_f32(x4.x) * irms * bf16x2_lo_f32(w4.x),
            bf16x2_hi_f32(x4.x) * irms * bf16x2_hi_f32(w4.x),
            bf16x2_lo_f32(x4.y) * irms * bf16x2_lo_f32(w4.y),
            bf16x2_hi_f32(x4.y) * irms * bf16x2_hi_f32(w4.y)));
        const uint2 hi = pack_bf16x4(make_float4(
            bf16x2_lo_f32(x4.z) * irms * bf16x2_lo_f32(w4.z),
            bf16x2_hi_f32(x4.z) * irms * bf16x2_hi_f32(w4.z),
            bf16x2_lo_f32(x4.w) * irms * bf16x2_lo_f32(w4.w),
            bf16x2_hi_f32(x4.w) * irms * bf16x2_hi_f32(w4.w)));
        return make_uint4(lo.x, lo.y, hi.x, hi.y);
    };

    uint4* dst_a = reinterpret_cast<uint4*>(out_a + (uint64_t)t * H);
    uint4* dst_b = DUAL_READ ? reinterpret_cast<uint4*>(out_b + (uint64_t)t * H) : nullptr;
    for (uint32_t vi = tid; vi < VEC8; vi += 256u) {
        const uint4 w4a = (vi == tid) ? w4_pre_a : m5_core_ld_nc_128b(wv_a + vi);
        dst_a[vi] = norm8(sxa4[vi], w4a, inv_rms_a);
        if constexpr (DUAL_READ) {
            const uint4 w4b = (vi == tid) ? w4_pre_b : m5_core_ld_nc_128b(wv_b + vi);
            dst_b[vi] = norm8(sxb4[vi], w4b, inv_rms_b);
        }
    }
}

/* Bit-exact 1-global-read 128-bit vectorized RMSNorm (D=768/1536/3072/5632):
 *   - 256 threads load x ONCE via uint4 into SMEM s_x[D], sum sum_sq in exact original
 *     strided-256 / 8-warp FP32 order (0-ULP bit-exact), then uint4 store out. */
template <uint32_t D>
__global__ void __launch_bounds__(256) k_rmsnorm_bf16_exact(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    uint32_t T, float eps)
{
    constexpr uint32_t VEC8 = D >> 3;

    const uint32_t t = blockIdx.x;
    if (t >= T) return;

    const uint32_t tid = threadIdx.x;
    __shared__ __align__(16) __nv_bfloat16 s_x[D];
    __shared__ float s_red[8];

    const uint4* xv  = reinterpret_cast<const uint4*>(x + (uint64_t)t * D);
    const uint4* wv  = reinterpret_cast<const uint4*>(w);
    uint4*       sx4 = reinterpret_cast<uint4*>(s_x);
    const uint4  w4_pre = (tid < VEC8) ? m5_core_ld_nc_128b(wv + tid) : make_uint4(0u, 0u, 0u, 0u);
    m5_pdl_wait_fenced((uint32_t)(T == 0xFFFFFFFFu));
    for (uint32_t vi = tid; vi < VEC8; vi += 256u) {
        sx4[vi] = m5_pdl_ld_u4(xv + vi);
    }
    __syncthreads();

    float sum_sq = 0.0f;
    #pragma unroll
    for (uint32_t i = tid; i < D; i += 256u) {
        const float v = __bfloat162float(s_x[i]);
        sum_sq += v * v;
    }
    const float inv_rms = rsqrtf(m5_block_sum_once<8>(sum_sq, s_red) * fast_rcp_f32((float)D) + eps);
    m5_pdl_launch_dependents();

    uint4* dst = reinterpret_cast<uint4*>(out + (uint64_t)t * D);
    for (uint32_t vi = tid; vi < VEC8; vi += 256u) {
        const uint4 x4 = sx4[vi];
        const uint4 w4 = (vi == tid) ? w4_pre : wv[vi];
        const uint2 lo = pack_bf16x4(make_float4(
            bf16x2_lo_f32(x4.x) * inv_rms * bf16x2_lo_f32(w4.x),
            bf16x2_hi_f32(x4.x) * inv_rms * bf16x2_hi_f32(w4.x),
            bf16x2_lo_f32(x4.y) * inv_rms * bf16x2_lo_f32(w4.y),
            bf16x2_hi_f32(x4.y) * inv_rms * bf16x2_hi_f32(w4.y)));
        const uint2 hi = pack_bf16x4(make_float4(
            bf16x2_lo_f32(x4.z) * inv_rms * bf16x2_lo_f32(w4.z),
            bf16x2_hi_f32(x4.z) * inv_rms * bf16x2_hi_f32(w4.z),
            bf16x2_lo_f32(x4.w) * inv_rms * bf16x2_lo_f32(w4.w),
            bf16x2_hi_f32(x4.w) * inv_rms * bf16x2_hi_f32(w4.w)));
        dst[vi] = make_uint4(lo.x, lo.y, hi.x, hi.y);
    }
}

__global__ void k_rmsnorm_bf16(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    uint32_t T, uint32_t D, float eps)
{
    const uint32_t t = blockIdx.x;
    if (t >= T) return;

    __shared__ float s_red[32];
    const __nv_bfloat16* row_in = x + (uint64_t)t * D;
    __nv_bfloat16* row_out = out + (uint64_t)t * D;

    float sum_sq = 0.0f;
    for (uint32_t i = threadIdx.x; i < D; i += blockDim.x) {
        const float v = __bfloat162float(row_in[i]);
        sum_sq += v * v;
    }
    const float inv_rms = rsqrtf(block_sum(sum_sq, s_red) * fast_rcp_f32((float)D) + eps);
    for (uint32_t i = threadIdx.x; i < D; i += blockDim.x) {
        const float v = __bfloat162float(row_in[i]);
        const float gw = __bfloat162float(w[i]);
        row_out[i] = __float2bfloat16_rn(v * inv_rms * gw);
    }
}

/* Zero-barrier 1-warp LayerNorm for D == 128 (DSA indexer k_norm: 32 lanes x 4 BF16 = 128). */
__global__ void __launch_bounds__(32) k_layernorm_bf16_d128(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ b,
    __nv_bfloat16* __restrict__ out,
    uint32_t T, float eps)
{
    const uint32_t t = blockIdx.x;
    if (t >= T) return;
    const uint32_t lane = threadIdx.x;

    float w0 = 1.0f, w1 = 1.0f, w2 = 1.0f, w3 = 1.0f;
    if (w) {
        const uint2 w2v = reinterpret_cast<const uint2*>(w)[lane];
        w0 = bf16x2_lo_f32(w2v.x); w1 = bf16x2_hi_f32(w2v.x);
        w2 = bf16x2_lo_f32(w2v.y); w3 = bf16x2_hi_f32(w2v.y);
    }
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
    if (b) {
        const uint2 b2v = reinterpret_cast<const uint2*>(b)[lane];
        b0 = bf16x2_lo_f32(b2v.x); b1 = bf16x2_hi_f32(b2v.x);
        b2 = bf16x2_lo_f32(b2v.y); b3 = bf16x2_hi_f32(b2v.y);
    }

    m5_pdl_wait_fenced((uint32_t)(T == 0xFFFFFFFFu));

    const uint2 x2 = m5_pdl_ld_u2(reinterpret_cast<const uint2*>(x + (uint64_t)t * 128ull) + lane);
    const float v0 = bf16x2_lo_f32(x2.x), v1 = bf16x2_hi_f32(x2.x);
    const float v2 = bf16x2_lo_f32(x2.y), v3 = bf16x2_hi_f32(x2.y);

    const float mean = warp_sum((v0 + v1) + (v2 + v3)) * (1.0f / 128.0f);
    const float d0 = v0 - mean, d1 = v1 - mean, d2 = v2 - mean, d3 = v3 - mean;
    const float inv_std = rsqrtf(warp_sum(fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, d3 * d3)))) * (1.0f / 128.0f) + eps);
    m5_pdl_launch_dependents();

    reinterpret_cast<uint2*>(out + (uint64_t)t * 128ull)[lane] = pack_bf16x4(make_float4(
        fmaf(d0 * inv_std, w0, b0),
        fmaf(d1 * inv_std, w1, b1),
        fmaf(d2 * inv_std, w2, b2),
        fmaf(d3 * inv_std, w3, b3)));
}

/* Single-global-read 128-bit LayerNorm for D == NWARPS * 256 (DSA indexer q_input_norm: D=3072/5632). */
template <int NWARPS>
__global__ void __launch_bounds__(NWARPS * 32) k_layernorm_bf16_1pass(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ b,
    __nv_bfloat16* __restrict__ out,
    uint32_t T, float eps)
{
    constexpr uint32_t VEC8  = (uint32_t)(NWARPS * 32);
    constexpr uint32_t D     = VEC8 * 8u;

    const uint32_t t = blockIdx.x;
    if (t >= T) return;

    const uint32_t tid = threadIdx.x;
    m5_pdl_wait();
    const uint4 x4 = m5_pdl_ld_u4(reinterpret_cast<const uint4*>(x + (uint64_t)t * D) + tid);
    const float v0 = bf16x2_lo_f32(x4.x), v1 = bf16x2_hi_f32(x4.x);
    const float v2 = bf16x2_lo_f32(x4.y), v3 = bf16x2_hi_f32(x4.y);
    const float v4 = bf16x2_lo_f32(x4.z), v5 = bf16x2_hi_f32(x4.z);
    const float v6 = bf16x2_lo_f32(x4.w), v7 = bf16x2_hi_f32(x4.w);

    __shared__ float s_red_m[NWARPS];
    __shared__ float s_red_v[NWARPS];
    const float inv_D = fast_rcp_f32((float)D);
    const float sum  = ((v0 + v1) + (v2 + v3)) + ((v4 + v5) + (v6 + v7));
    const float mean = m5_block_sum_once<NWARPS>(sum, s_red_m) * inv_D;

    const float d0 = v0 - mean, d1 = v1 - mean, d2 = v2 - mean, d3 = v3 - mean;
    const float d4 = v4 - mean, d5 = v5 - mean, d6 = v6 - mean, d7 = v7 - mean;
    const float var_sum = fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, fmaf(d3, d3,
                          fmaf(d4, d4, fmaf(d5, d5, fmaf(d6, d6, d7 * d7)))))));
    const float inv_std = rsqrtf(m5_block_sum_once<NWARPS>(var_sum, s_red_v) * inv_D + eps);
    m5_pdl_launch_dependents();

    float w0 = 1.0f, w1 = 1.0f, w2 = 1.0f, w3 = 1.0f;
    float w4f = 1.0f, w5 = 1.0f, w6 = 1.0f, w7 = 1.0f;
    if (w) {
        const uint4 w4 = reinterpret_cast<const uint4*>(w)[tid];
        w0 = bf16x2_lo_f32(w4.x); w1 = bf16x2_hi_f32(w4.x);
        w2 = bf16x2_lo_f32(w4.y); w3 = bf16x2_hi_f32(w4.y);
        w4f = bf16x2_lo_f32(w4.z); w5 = bf16x2_hi_f32(w4.z);
        w6 = bf16x2_lo_f32(w4.w); w7 = bf16x2_hi_f32(w4.w);
    }
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
    float b4f = 0.0f, b5 = 0.0f, b6 = 0.0f, b7 = 0.0f;
    if (b) {
        const uint4 b4 = reinterpret_cast<const uint4*>(b)[tid];
        b0 = bf16x2_lo_f32(b4.x); b1 = bf16x2_hi_f32(b4.x);
        b2 = bf16x2_lo_f32(b4.y); b3 = bf16x2_hi_f32(b4.y);
        b4f = bf16x2_lo_f32(b4.z); b5 = bf16x2_hi_f32(b4.z);
        b6 = bf16x2_lo_f32(b4.w); b7 = bf16x2_hi_f32(b4.w);
    }

    const uint2 lo = pack_bf16x4(make_float4(
        fmaf(d0 * inv_std, w0, b0), fmaf(d1 * inv_std, w1, b1),
        fmaf(d2 * inv_std, w2, b2), fmaf(d3 * inv_std, w3, b3)));
    const uint2 hi = pack_bf16x4(make_float4(
        fmaf(d4 * inv_std, w4f, b4f), fmaf(d5 * inv_std, w5, b5),
        fmaf(d6 * inv_std, w6, b6), fmaf(d7 * inv_std, w7, b7)));
    reinterpret_cast<uint4*>(out + (uint64_t)t * D)[tid] = make_uint4(lo.x, lo.y, hi.x, hi.y);
}

__global__ void k_layernorm_bf16(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ b,
    __nv_bfloat16* __restrict__ out,
    uint32_t T, uint32_t D, float eps)
{
    const uint32_t t = blockIdx.x;
    if (t >= T) return;

    __shared__ float s_red[32];
    const __nv_bfloat16* row_in = x + (uint64_t)t * D;
    __nv_bfloat16* row_out = out + (uint64_t)t * D;

    const float inv_D = fast_rcp_f32((float)D);
    float sum = 0.0f;
    for (uint32_t i = threadIdx.x; i < D; i += blockDim.x) {
        sum += __bfloat162float(row_in[i]);
    }
    const float mean = block_sum(sum, s_red) * inv_D;

    float var_sum = 0.0f;
    for (uint32_t i = threadIdx.x; i < D; i += blockDim.x) {
        const float d = __bfloat162float(row_in[i]) - mean;
        var_sum += d * d;
    }
    const float inv_std = rsqrtf(block_sum(var_sum, s_red) * inv_D + eps);

    for (uint32_t i = threadIdx.x; i < D; i += blockDim.x) {
        const float n = (__bfloat162float(row_in[i]) - mean) * inv_std;
        const float gw = w ? __bfloat162float(w[i]) : 1.0f;
        const float gb = b ? __bfloat162float(b[i]) : 0.0f;
        row_out[i] = __float2bfloat16_rn(n * gw + gb);
    }
}

__global__ void __launch_bounds__(256) k_add_bf16_u4(
    __nv_bfloat16* __restrict__ dst,
    const __nv_bfloat16* __restrict__ src,
    uint32_t N)
{
    const uint32_t vec8 = N >> 3;
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < vec8) {
        uint4*       dv = reinterpret_cast<uint4*>(dst);
        const uint4* sv = reinterpret_cast<const uint4*>(src);
        const uint4 a = dv[i];
        const uint4 b = sv[i];
        const uint2 lo = pack_bf16x4(make_float4(
            bf16x2_lo_f32(a.x) + bf16x2_lo_f32(b.x),
            bf16x2_hi_f32(a.x) + bf16x2_hi_f32(b.x),
            bf16x2_lo_f32(a.y) + bf16x2_lo_f32(b.y),
            bf16x2_hi_f32(a.y) + bf16x2_hi_f32(b.y)));
        const uint2 hi = pack_bf16x4(make_float4(
            bf16x2_lo_f32(a.z) + bf16x2_lo_f32(b.z),
            bf16x2_hi_f32(a.z) + bf16x2_hi_f32(b.z),
            bf16x2_lo_f32(a.w) + bf16x2_lo_f32(b.w),
            bf16x2_hi_f32(a.w) + bf16x2_hi_f32(b.w)));
        dv[i] = make_uint4(lo.x, lo.y, hi.x, hi.y);
    } else if (i == vec8) {
        for (uint32_t t = vec8 << 3; t < N; ++t) {
            dst[t] = __float2bfloat16_rn(__bfloat162float(dst[t]) + __bfloat162float(src[t]));
        }
    }
}

__global__ void k_add_bf16(
    __nv_bfloat16* __restrict__ dst,
    const __nv_bfloat16* __restrict__ src,
    uint32_t N)
{
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        dst[i] = __float2bfloat16_rn(__bfloat162float(dst[i]) + __bfloat162float(src[i]));
    }
}

/* Bit-exact 1-global-read 128-bit MTP enorm+hnorm concat for H=3072/5632.
 * Uses 256 threads with exact strided-256 sum_sq reduction order matching k_mtp_enorm_hnorm_concat. */
template <uint32_t H>
__global__ void __launch_bounds__(256) k_mtp_enorm_hnorm_concat_exact(
    const __nv_bfloat16* __restrict__ e_in,
    const __nv_bfloat16* __restrict__ h_in,
    const __nv_bfloat16* __restrict__ enorm_w,
    const __nv_bfloat16* __restrict__ hnorm_w,
    __nv_bfloat16* __restrict__ out_2h,
    uint32_t T, float eps)
{
    constexpr uint32_t VEC8 = H >> 3;
    const uint32_t t = blockIdx.x;
    if (t >= T) return;

    __shared__ __align__(16) __nv_bfloat16 s_e[H];
    __shared__ __align__(16) __nv_bfloat16 s_h[H];
    __shared__ float s_re[8];
    __shared__ float s_rh[8];

    const uint32_t tid = threadIdx.x;
    const uint4* er4 = reinterpret_cast<const uint4*>(e_in + (uint64_t)t * H);
    const uint4* hr4 = reinterpret_cast<const uint4*>(h_in + (uint64_t)t * H);
    uint4* se4 = reinterpret_cast<uint4*>(s_e);
    uint4* sh4 = reinterpret_cast<uint4*>(s_h);
    for (uint32_t v = tid; v < VEC8; v += 256u) {
        se4[v] = er4[v];
        sh4[v] = hr4[v];
    }
    __syncthreads();

    float e_sq = 0.0f;
    float h_sq = 0.0f;
    for (uint32_t i = tid; i < H; i += 256u) {
        const float ev = __bfloat162float(s_e[i]);
        const float hv = __bfloat162float(s_h[i]);
        e_sq += ev * ev;
        h_sq += hv * hv;
    }
    e_sq = warp_sum(e_sq);
    h_sq = warp_sum(h_sq);
    if ((tid & 31u) == 0u) {
        s_re[tid >> 5] = e_sq;
        s_rh[tid >> 5] = h_sq;
    }
    __syncthreads();

    float e_tot = 0.0f, h_tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        e_tot += s_re[w];
        h_tot += s_rh[w];
    }
    const float inv_H = fast_rcp_f32((float)H);
    const float e_inv = rsqrtf(e_tot * inv_H + eps);
    const float h_inv = rsqrtf(h_tot * inv_H + eps);

    const uint4* ew4 = reinterpret_cast<const uint4*>(enorm_w);
    const uint4* hw4 = reinterpret_cast<const uint4*>(hnorm_w);
    uint4* dst = reinterpret_cast<uint4*>(out_2h + (uint64_t)t * (2ull * H));
    for (uint32_t v = tid; v < VEC8; v += 256u) {
        const uint4 ev = se4[v];
        const uint4 ew = ew4[v];
        const uint2 elo = pack_bf16x4(make_float4(
            bf16x2_lo_f32(ev.x) * e_inv * bf16x2_lo_f32(ew.x),
            bf16x2_hi_f32(ev.x) * e_inv * bf16x2_hi_f32(ew.x),
            bf16x2_lo_f32(ev.y) * e_inv * bf16x2_lo_f32(ew.y),
            bf16x2_hi_f32(ev.y) * e_inv * bf16x2_hi_f32(ew.y)));
        const uint2 ehi = pack_bf16x4(make_float4(
            bf16x2_lo_f32(ev.z) * e_inv * bf16x2_lo_f32(ew.z),
            bf16x2_hi_f32(ev.z) * e_inv * bf16x2_hi_f32(ew.z),
            bf16x2_lo_f32(ev.w) * e_inv * bf16x2_lo_f32(ew.w),
            bf16x2_hi_f32(ev.w) * e_inv * bf16x2_hi_f32(ew.w)));
        dst[v] = make_uint4(elo.x, elo.y, ehi.x, ehi.y);

        const uint4 hv = sh4[v];
        const uint4 hw = hw4[v];
        const uint2 hlo = pack_bf16x4(make_float4(
            bf16x2_lo_f32(hv.x) * h_inv * bf16x2_lo_f32(hw.x),
            bf16x2_hi_f32(hv.x) * h_inv * bf16x2_hi_f32(hw.x),
            bf16x2_lo_f32(hv.y) * h_inv * bf16x2_lo_f32(hw.y),
            bf16x2_hi_f32(hv.y) * h_inv * bf16x2_hi_f32(hw.y)));
        const uint2 hhi = pack_bf16x4(make_float4(
            bf16x2_lo_f32(hv.z) * h_inv * bf16x2_lo_f32(hw.z),
            bf16x2_hi_f32(hv.z) * h_inv * bf16x2_hi_f32(hw.z),
            bf16x2_lo_f32(hv.w) * h_inv * bf16x2_lo_f32(hw.w),
            bf16x2_hi_f32(hv.w) * h_inv * bf16x2_hi_f32(hw.w)));
        dst[VEC8 + v] = make_uint4(hlo.x, hlo.y, hhi.x, hhi.y);
    }
}

__global__ void k_mtp_enorm_hnorm_concat(
    const __nv_bfloat16* __restrict__ e_in,
    const __nv_bfloat16* __restrict__ h_in,
    const __nv_bfloat16* __restrict__ enorm_w,
    const __nv_bfloat16* __restrict__ hnorm_w,
    __nv_bfloat16* __restrict__ out_2h,
    uint32_t T, uint32_t H, float eps)
{
    const uint32_t t = blockIdx.x;
    if (t >= T) return;

    __shared__ float s_red[32];
    const __nv_bfloat16* er = e_in + (uint64_t)t * H;
    const __nv_bfloat16* hr = h_in + (uint64_t)t * H;
    __nv_bfloat16* dst = out_2h + (uint64_t)t * (2ull * H);

    const float inv_H = fast_rcp_f32((float)H);
    float e_sq = 0.0f;
    for (uint32_t i = threadIdx.x; i < H; i += blockDim.x) {
        const float v = __bfloat162float(er[i]);
        e_sq += v * v;
    }
    const float e_inv = rsqrtf(block_sum(e_sq, s_red) * inv_H + eps);
    for (uint32_t i = threadIdx.x; i < H; i += blockDim.x) {
        dst[i] = __float2bfloat16_rn(__bfloat162float(er[i]) * e_inv * __bfloat162float(enorm_w[i]));
    }

    float h_sq = 0.0f;
    for (uint32_t i = threadIdx.x; i < H; i += blockDim.x) {
        const float v = __bfloat162float(hr[i]);
        h_sq += v * v;
    }
    const float h_inv = rsqrtf(block_sum(h_sq, s_red) * inv_H + eps);
    for (uint32_t i = threadIdx.x; i < H; i += blockDim.x) {
        dst[H + i] = __float2bfloat16_rn(__bfloat162float(hr[i]) * h_inv * __bfloat162float(hnorm_w[i]));
    }
}

/* Fast SM121 Clamped Squared-ReLU:
 *   - Skips all x <= 0.0f (~50% of activations, 100% mathematically 0-ULP exact!).
 *   - Hoists inv_clamp = fast_rcp_f32(clamp_val) once per thread.
 *   - FAST_TANH=true uses single-instruction hardware MUFU.TANH (tanh.approx.f32), verified
 *     0/65536 bit-diffs (0-ULP exact across ALL 65,536 BF16 values) at clamp_val == 16.0f! */
template <bool FAST_TANH>
__device__ __forceinline__ float dev_clamped_relu2_v8(float x, float clamp_val, float inv_clamp) {
    if (!(x > 0.0f)) return 0.0f;
    float v = x;
    if (clamp_val > 0.0f) {
        if constexpr (FAST_TANH) {
            float t;
            asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(x * inv_clamp));
            v = __bfloat162float(__float2bfloat16_rn(clamp_val * t));
        } else {
            v = clamp_val * tanhf(x * inv_clamp);
            v = __bfloat162float(__float2bfloat16_rn(v));
        }
    }
    return v * v;
}

/* 256-bit (v8.b32) Clamped Squared-ReLU in-place:
 *   - REV=true (large prefill N >= 262144): processes tail->head so the L2-warm tail of up_proj
 *     hits L2 first AND leaves the head [0..24MB] hot in L2 for ascending down_proj quantizer! */
template <bool FAST_TANH, bool REV>
__global__ void __launch_bounds__(256) k_clamped_relu2_inplace_v8(
    __nv_bfloat16* __restrict__ x,
    uint32_t N,
    float clamp_val)
{
    const uint32_t vec16 = N >> 4;
    const uint32_t gi    = blockIdx.x * blockDim.x + threadIdx.x;
    const float inv_clamp = (clamp_val > 0.0f) ? fast_rcp_f32(clamp_val) : 0.0f;
    m5_pdl_wait();
    if (gi < vec16) {
        const uint32_t idx = REV ? (vec16 - 1u - gi) : gi;
        uint8_t* ptr = reinterpret_cast<uint8_t*>(x) + ((uint64_t)idx << 5);
        uint4 va, vb;
        m5_core_ld_rw_na_256b(ptr, va, vb);
        auto proc4 = [&](uint32_t p0, uint32_t p1) -> uint2 {
            return pack_bf16x4(make_float4(
                dev_clamped_relu2_v8<FAST_TANH>(bf16x2_lo_f32(p0), clamp_val, inv_clamp),
                dev_clamped_relu2_v8<FAST_TANH>(bf16x2_hi_f32(p0), clamp_val, inv_clamp),
                dev_clamped_relu2_v8<FAST_TANH>(bf16x2_lo_f32(p1), clamp_val, inv_clamp),
                dev_clamped_relu2_v8<FAST_TANH>(bf16x2_hi_f32(p1), clamp_val, inv_clamp)));
        };
        const uint2 o0 = proc4(va.x, va.y);
        const uint2 o1 = proc4(va.z, va.w);
        const uint2 o2 = proc4(vb.x, vb.y);
        const uint2 o3 = proc4(vb.z, vb.w);
        m5_pdl_launch_dependents();
        m5_core_st_na_256b(ptr, make_uint4(o0.x, o0.y, o1.x, o1.y), make_uint4(o2.x, o2.y, o3.x, o3.y));
    } else if (gi == vec16) {
        m5_pdl_launch_dependents();
        for (uint32_t t = vec16 << 4; t < N; ++t) {
            x[t] = __float2bfloat16_rn(dev_clamped_relu2_v8<FAST_TANH>(__bfloat162float(m5_pdl_ld_bf16(x + t)), clamp_val, inv_clamp));
        }
    }
}

__global__ void __launch_bounds__(256) k_clamped_relu2_inplace_u4(
    __nv_bfloat16* __restrict__ x,
    uint32_t N,
    float clamp_val)
{
    const uint32_t vec8 = N >> 3;
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < vec8) {
        uint4* xv = reinterpret_cast<uint4*>(x);
        const uint4 v = xv[i];
        const uint2 lo = pack_bf16x4(make_float4(
            dev_clamped_relu2(bf16x2_lo_f32(v.x), clamp_val),
            dev_clamped_relu2(bf16x2_hi_f32(v.x), clamp_val),
            dev_clamped_relu2(bf16x2_lo_f32(v.y), clamp_val),
            dev_clamped_relu2(bf16x2_hi_f32(v.y), clamp_val)));
        const uint2 hi = pack_bf16x4(make_float4(
            dev_clamped_relu2(bf16x2_lo_f32(v.z), clamp_val),
            dev_clamped_relu2(bf16x2_hi_f32(v.z), clamp_val),
            dev_clamped_relu2(bf16x2_lo_f32(v.w), clamp_val),
            dev_clamped_relu2(bf16x2_hi_f32(v.w), clamp_val)));
        xv[i] = make_uint4(lo.x, lo.y, hi.x, hi.y);
    } else if (i == vec8) {
        for (uint32_t t = vec8 << 3; t < N; ++t) {
            x[t] = __float2bfloat16_rn(dev_clamped_relu2(__bfloat162float(x[t]), clamp_val));
        }
    }
}

__global__ void k_clamped_relu2_inplace(
    __nv_bfloat16* __restrict__ x,
    uint32_t N,
    float clamp_val)
{
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        const float v = __bfloat162float(x[i]);
        x[i] = __float2bfloat16_rn(dev_clamped_relu2(v, clamp_val));
    }
}

/* ============================================================================
 * 2. Multi-Precision SM121 Vectorized Linear & LM-Head Kernels
 *    (BF16 / MXFP8 / FP8_{TENSOR,CHANNEL,BLOCK128} / NVFP4 / MXFP4)
 *    - 128-bit (uint4) & 256-bit (v8.b32) coalesced L2::evict_first loads
 *    - Multi-row warp tiling for T==1 decode (reuses each activation load across
 *      2-4 rows) and 2-row x 4-token tiling for T>1 MTP verify / prefill (reuses
 *      each weight load across up to 4 tokens!)
 *    - Clean scalar fallback for unaligned pointers or non-multiple dimensions
 * ============================================================================ */

/* 0-ULP bit-exact fused Clamped Squared-ReLU helper for BF16 linear epilogues.
 * Input `x` MUST already be BF16-rounded (__bfloat162float(__float2bfloat16_rn(acc))) so
 * the result matches launch_linear_bf16 -> BF16 -> launch_clamped_relu2_inplace bit-for-bit.
 * Uses hardware MUFU.TANH (tanh.approx.f32) when clamp_val == 16.0f (0/65536 bit-diffs
 * across all 65,536 BF16 values) and exact tanhf otherwise. */
__device__ __forceinline__ float m5_dev_clamped_relu2_epilogue(float x, float clamp_val, float inv_clamp) {
    if (!(x > 0.0f)) return 0.0f;
    float v = x;
    if (clamp_val > 0.0f) {
        const float arg = x * inv_clamp;
        if (clamp_val == 16.0f) {
            float t;
            asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(arg));
            v = __bfloat162float(__float2bfloat16_rn(clamp_val * t));
        } else {
            v = __bfloat162float(__float2bfloat16_rn(clamp_val * tanhf(arg)));
        }
    }
    return v * v;
}

__device__ __forceinline__ uint4 m5_bf16x8_clamped_relu2(const uint4& v, float clamp_val, float inv_clamp) {
    const uint2 lo = pack_bf16x4(make_float4(
        m5_dev_clamped_relu2_epilogue(bf16x2_lo_f32(v.x), clamp_val, inv_clamp),
        m5_dev_clamped_relu2_epilogue(bf16x2_hi_f32(v.x), clamp_val, inv_clamp),
        m5_dev_clamped_relu2_epilogue(bf16x2_lo_f32(v.y), clamp_val, inv_clamp),
        m5_dev_clamped_relu2_epilogue(bf16x2_hi_f32(v.y), clamp_val, inv_clamp)));
    const uint2 hi = pack_bf16x4(make_float4(
        m5_dev_clamped_relu2_epilogue(bf16x2_lo_f32(v.z), clamp_val, inv_clamp),
        m5_dev_clamped_relu2_epilogue(bf16x2_hi_f32(v.z), clamp_val, inv_clamp),
        m5_dev_clamped_relu2_epilogue(bf16x2_lo_f32(v.w), clamp_val, inv_clamp),
        m5_dev_clamped_relu2_epilogue(bf16x2_hi_f32(v.w), clamp_val, inv_clamp)));
    return make_uint4(lo.x, lo.y, hi.x, hi.y);
}

template <bool IS_LM_HEAD, bool FUSE_RELU2 = false>
__device__ __forceinline__ void store_linear_out(
    void* __restrict__ Y_raw,
    uint64_t out_idx,
    float acc,
    bool accumulate,
    float relu2_clamp = 0.0f)
{
    if constexpr (IS_LM_HEAD) {
        (void)relu2_clamp;
        reinterpret_cast<float*>(Y_raw)[out_idx] = acc;
    } else {
        __nv_bfloat16* Y = reinterpret_cast<__nv_bfloat16*>(Y_raw);
        if (accumulate) acc += __bfloat162float(Y[out_idx]);
        if constexpr (FUSE_RELU2) {
            const float x = __bfloat162float(__float2bfloat16_rn(acc));
            const float inv_clamp = (relu2_clamp > 0.0f) ? fast_rcp_f32(relu2_clamp) : 0.0f;
            Y[out_idx] = __float2bfloat16_rn(m5_dev_clamped_relu2_epilogue(x, relu2_clamp, inv_clamp));
        } else {
            Y[out_idx] = __float2bfloat16_rn(acc);
        }
    }
}

/* Dedicated aligned SM121 T==1 BF16 kernel (0-ULP bit-exact to k_linear_bf16_t1):
 *   - Pre-issues all ROWS_PER_WARP 128-bit L2::evict_first weight loads before FMA chain.
 *   - Unpacks X[vi] (8 BF16 -> 8 FP32) ONCE and shares across all ROWS_PER_WARP rows.
 *   - Caller guarantees (cols & 7)==0, (rows % ROWS_PER_WARP)==0, 16B-aligned X and W. */
template <int ROWS_PER_WARP, int WARPS, bool IS_LM_HEAD, bool FUSE_RELU2 = false>
__global__ void __launch_bounds__(WARPS * 32) k_linear_bf16_t1_fast(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    void* __restrict__ Y_raw,
    uint32_t rows, uint32_t cols,
    bool accumulate,
    float relu2_clamp = 0.0f)
{
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t row0    = (blockIdx.x * (uint32_t)WARPS + warp_id) * (uint32_t)ROWS_PER_WARP;
    if (row0 >= rows) return;

    const uint32_t vec_cols = cols >> 3;
    const uint64_t l2_pol   = l2_evict_first_policy();
    const uint4*   xv       = reinterpret_cast<const uint4*>(X);
    const uint4*   wv0      = reinterpret_cast<const uint4*>(W) + (uint64_t)row0 * vec_cols;

    float acc[ROWS_PER_WARP];
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) acc[r] = 0.0f;

    auto proc_vi = [&](uint32_t vi, const uint4 (&wv)[ROWS_PER_WARP]) {
        const uint4 x4 = m5_pdl_ld_u4(xv + vi);
        const float x0 = bf16x2_lo_f32(x4.x), x1 = bf16x2_hi_f32(x4.x);
        const float x2 = bf16x2_lo_f32(x4.y), x3 = bf16x2_hi_f32(x4.y);
        const float x4f = bf16x2_lo_f32(x4.z), x5 = bf16x2_hi_f32(x4.z);
        const float x6 = bf16x2_lo_f32(x4.w), x7 = bf16x2_hi_f32(x4.w);
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            float a = acc[r];
            a = fmaf(x0,  bf16x2_lo_f32(wv[r].x), a);
            a = fmaf(x1,  bf16x2_hi_f32(wv[r].x), a);
            a = fmaf(x2,  bf16x2_lo_f32(wv[r].y), a);
            a = fmaf(x3,  bf16x2_hi_f32(wv[r].y), a);
            a = fmaf(x4f, bf16x2_lo_f32(wv[r].z), a);
            a = fmaf(x5,  bf16x2_hi_f32(wv[r].z), a);
            a = fmaf(x6,  bf16x2_lo_f32(wv[r].w), a);
            a = fmaf(x7,  bf16x2_hi_f32(wv[r].w), a);
            acc[r] = a;
        }
    };

    uint4 wv0_pre[ROWS_PER_WARP];
    if (lane < vec_cols) {
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            wv0_pre[r] = m5_ld_evict_first_128b(wv0 + (uint64_t)r * vec_cols + lane, l2_pol);
        }
    }
    m5_pdl_wait_fenced((uint32_t)(cols == 0xFFFFFFFFu));
    if (lane < vec_cols) {
        proc_vi(lane, wv0_pre);
    }
    for (uint32_t vi = lane + 32u; vi < vec_cols; vi += 32u) {
        uint4 wv[ROWS_PER_WARP];
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            wv[r] = m5_ld_evict_first_128b(wv0 + (uint64_t)r * vec_cols + vi, l2_pol);
        }
        proc_vi(vi, wv);
    }

    m5_pdl_launch_dependents();

    #pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        const float s = warp_sum(acc[r]);
        if (lane == 0u) store_linear_out<IS_LM_HEAD, FUSE_RELU2>(Y_raw, (uint64_t)(row0 + (uint32_t)r), s, accumulate, relu2_clamp);
    }
}

/* Dedicated aligned SM121 T in {2,3,4} BF16 SMEM-staged kernel (0-ULP bit-exact to k_linear_bf16_tm):
 *   - Cooperatively stages X[NT, 32] uint4s (<= 2 KiB SMEM, zero LDS.128 bank conflicts) ONCE per CTA.
 *   - Unpacks each 8-elem BF16 weight vector ONCE and reuses across all NT tokens in exact vi order.
 *   - Caller guarantees T % NT == 0, rows % ROWS_PER_W == 0, cols % 8 == 0, 16B-aligned X and W. */
template <int NT, int WARPS, int ROWS_PER_W, bool IS_LM_HEAD, bool FUSE_RELU2 = false>
__global__ void __launch_bounds__(WARPS * 32) k_linear_bf16_tm_smem(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    void* __restrict__ Y_raw,
    uint32_t T, uint32_t rows, uint32_t cols,
    bool accumulate,
    float relu2_clamp = 0.0f)
{
    __shared__ __align__(16) uint4 s_x[NT][32];

    const uint32_t tid     = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane    = tid & 31u;
    const uint32_t row0    = (blockIdx.x * (uint32_t)WARPS + warp_id) * (uint32_t)ROWS_PER_W;
    const uint32_t t0      = blockIdx.y * (uint32_t)NT;
    const bool     active  = (row0 + (uint32_t)ROWS_PER_W <= rows && t0 + (uint32_t)NT <= T);

    const uint32_t vec_cols = cols >> 3;
    const uint64_t l2_pol   = l2_evict_first_policy();
    const uint4*   xv_base  = reinterpret_cast<const uint4*>(X) + (uint64_t)t0 * vec_cols;
    const uint4*   wv_base  = reinterpret_cast<const uint4*>(W) + (uint64_t)row0 * vec_cols;

    float acc[ROWS_PER_W][NT];
    #pragma unroll
    for (int r = 0; r < ROWS_PER_W; ++r) {
        #pragma unroll
        for (int k = 0; k < NT; ++k) acc[r][k] = 0.0f;
    }

    uint4 w0_pre = make_uint4(0u, 0u, 0u, 0u);
    if (active && lane < vec_cols) {
        w0_pre = m5_ld_evict_first_128b(wv_base + lane, l2_pol);
    }
    m5_pdl_wait_fenced((uint32_t)(cols == 0xFFFFFFFFu));

    for (uint32_t vi0 = 0u; vi0 < vec_cols; vi0 += 32u) {
        const uint32_t tile_u4 = (vec_cols - vi0 < 32u) ? (vec_cols - vi0) : 32u;
        if (t0 + (uint32_t)NT <= T) {
            #pragma unroll
            for (uint32_t idx = tid; idx < (uint32_t)NT * 32u; idx += (uint32_t)(WARPS * 32)) {
                const uint32_t tk = idx >> 5;
                const uint32_t u  = idx & 31u;
                if (u < tile_u4) {
                    s_x[tk][u] = m5_pdl_ld_u4(xv_base + (uint64_t)tk * vec_cols + vi0 + u);
                }
            }
        }
        __syncthreads();

        if (active && lane < tile_u4) {
            const uint32_t vi = vi0 + lane;
            uint4 x_tok[NT];
            #pragma unroll
            for (int k = 0; k < NT; ++k) x_tok[k] = s_x[k][lane];

            #pragma unroll
            for (int r = 0; r < ROWS_PER_W; ++r) {
                const uint4 w4 = (r == 0 && vi0 == 0u) ? w0_pre
                               : m5_ld_evict_first_128b(wv_base + (uint64_t)r * vec_cols + vi, l2_pol);
                const float w0 = bf16x2_lo_f32(w4.x), w1 = bf16x2_hi_f32(w4.x);
                const float w2 = bf16x2_lo_f32(w4.y), w3 = bf16x2_hi_f32(w4.y);
                const float w4f = bf16x2_lo_f32(w4.z), w5 = bf16x2_hi_f32(w4.z);
                const float w6 = bf16x2_lo_f32(w4.w), w7 = bf16x2_hi_f32(w4.w);
                #pragma unroll
                for (int k = 0; k < NT; ++k) {
                    float a = acc[r][k];
                    a = fmaf(bf16x2_lo_f32(x_tok[k].x), w0,  a);
                    a = fmaf(bf16x2_hi_f32(x_tok[k].x), w1,  a);
                    a = fmaf(bf16x2_lo_f32(x_tok[k].y), w2,  a);
                    a = fmaf(bf16x2_hi_f32(x_tok[k].y), w3,  a);
                    a = fmaf(bf16x2_lo_f32(x_tok[k].z), w4f, a);
                    a = fmaf(bf16x2_hi_f32(x_tok[k].z), w5,  a);
                    a = fmaf(bf16x2_lo_f32(x_tok[k].w), w6,  a);
                    a = fmaf(bf16x2_hi_f32(x_tok[k].w), w7,  a);
                    acc[r][k] = a;
                }
            }
        }
        if (vi0 + 32u < vec_cols) __syncthreads();
    }

    m5_pdl_launch_dependents();

    if (active) {
        #pragma unroll
        for (int r = 0; r < ROWS_PER_W; ++r) {
            #pragma unroll
            for (int k = 0; k < NT; ++k) {
                const float s = warp_sum(acc[r][k]);
                if (lane == 0u) {
                    store_linear_out<IS_LM_HEAD, FUSE_RELU2>(
                        Y_raw, (uint64_t)(t0 + (uint32_t)k) * rows + (row0 + (uint32_t)r), s, accumulate, relu2_clamp);
                }
            }
        }
    }
}

/* Fused DSA indexer wk + weights_proj dual-weight BF16 kernels (T = 1 and T = 2..4, 0-ULP bit-exact):
 *   - Reads X once per CTA, launches ONE grid covering all (rows_k + rows_w) rows! */
template <int WARPS>
__global__ void __launch_bounds__(WARPS * 32) k_idx_wk_w_bf16_t1(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W_k,
    const __nv_bfloat16* __restrict__ W_w,
    __nv_bfloat16* __restrict__ Y_k,
    __nv_bfloat16* __restrict__ Y_w,
    uint32_t rows_k, uint32_t rows_w, uint32_t cols)
{
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t r       = blockIdx.x * (uint32_t)WARPS + warp_id;
    if (r >= rows_k + rows_w) return;

    const bool     is_k     = (r < rows_k);
    const uint32_t local_r  = is_k ? r : (r - rows_k);
    const uint32_t vec_cols = cols >> 3;
    const uint64_t l2_pol   = l2_evict_first_policy();
    const uint4*   xv       = reinterpret_cast<const uint4*>(X);
    const uint4*   wv       = reinterpret_cast<const uint4*>(is_k ? W_k : W_w) + (uint64_t)local_r * vec_cols;

    float acc = 0.0f;
    uint4 w4_pre{};
    if (lane < vec_cols) {
        w4_pre = m5_ld_evict_first_128b(wv + lane, l2_pol);
    }
    m5_pdl_wait();
    if (lane < vec_cols) {
        acc = m5_bf16x8_fma_f32(acc, m5_pdl_ld_u4(xv + lane), w4_pre);
    }
    for (uint32_t vi = lane + 32u; vi < vec_cols; vi += 32u) {
        const uint4 x4 = m5_pdl_ld_u4(xv + vi);
        const uint4 w4 = m5_ld_evict_first_128b(wv + vi, l2_pol);
        acc = m5_bf16x8_fma_f32(acc, x4, w4);
    }
    m5_pdl_launch_dependents();
    const float s = warp_sum(acc);
    if (lane == 0u) {
        if (is_k) Y_k[local_r] = __float2bfloat16_rn(s);
        else      Y_w[local_r] = __float2bfloat16_rn(s);
    }
}

template <int NT, int WARPS>
__global__ void __launch_bounds__(WARPS * 32) k_idx_wk_w_bf16_tm(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W_k,
    const __nv_bfloat16* __restrict__ W_w,
    __nv_bfloat16* __restrict__ Y_k,
    __nv_bfloat16* __restrict__ Y_w,
    uint32_t T, uint32_t rows_k, uint32_t rows_w, uint32_t cols)
{
    __shared__ __align__(16) uint4 s_x[NT][32];

    const uint32_t tid     = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane    = tid & 31u;
    const uint32_t r       = blockIdx.x * (uint32_t)WARPS + warp_id;
    const bool     active  = (r < rows_k + rows_w);
    const bool     is_k    = (r < rows_k);
    const uint32_t local_r = is_k ? r : (r - rows_k);

    const uint32_t vec_cols = cols >> 3;
    const uint64_t l2_pol   = l2_evict_first_policy();
    const uint4*   xv_base  = reinterpret_cast<const uint4*>(X);
    const uint4*   wv       = active ? (reinterpret_cast<const uint4*>(is_k ? W_k : W_w) + (uint64_t)local_r * vec_cols) : nullptr;

    float acc[NT];
    #pragma unroll
    for (int k = 0; k < NT; ++k) acc[k] = 0.0f;

    m5_pdl_wait();

    for (uint32_t vi0 = 0u; vi0 < vec_cols; vi0 += 32u) {
        const uint32_t tile_u4 = (vec_cols - vi0 < 32u) ? (vec_cols - vi0) : 32u;
        #pragma unroll
        for (uint32_t idx = tid; idx < (uint32_t)NT * 32u; idx += (uint32_t)(WARPS * 32)) {
            const uint32_t tk = idx >> 5;
            const uint32_t u  = idx & 31u;
            if (u < tile_u4 && tk < T) {
                s_x[tk][u] = m5_pdl_ld_u4(xv_base + (uint64_t)tk * vec_cols + vi0 + u);
            }
        }
        __syncthreads();

        if (active && lane < tile_u4) {
            const uint4 w4 = m5_ld_evict_first_128b(wv + vi0 + lane, l2_pol);
            const float w0 = bf16x2_lo_f32(w4.x), w1 = bf16x2_hi_f32(w4.x);
            const float w2 = bf16x2_lo_f32(w4.y), w3 = bf16x2_hi_f32(w4.y);
            const float w4f = bf16x2_lo_f32(w4.z), w5 = bf16x2_hi_f32(w4.z);
            const float w6 = bf16x2_lo_f32(w4.w), w7 = bf16x2_hi_f32(w4.w);
            #pragma unroll
            for (int k = 0; k < NT; ++k) {
                if ((uint32_t)k < T) {
                    const uint4 x4 = s_x[k][lane];
                    float a = acc[k];
                    a = fmaf(bf16x2_lo_f32(x4.x), w0,  a);
                    a = fmaf(bf16x2_hi_f32(x4.x), w1,  a);
                    a = fmaf(bf16x2_lo_f32(x4.y), w2,  a);
                    a = fmaf(bf16x2_hi_f32(x4.y), w3,  a);
                    a = fmaf(bf16x2_lo_f32(x4.z), w4f, a);
                    a = fmaf(bf16x2_hi_f32(x4.z), w5,  a);
                    a = fmaf(bf16x2_lo_f32(x4.w), w6,  a);
                    a = fmaf(bf16x2_hi_f32(x4.w), w7,  a);
                    acc[k] = a;
                }
            }
        }
        if (vi0 + 32u < vec_cols) __syncthreads();
    }

    m5_pdl_launch_dependents();

    if (active) {
        #pragma unroll
        for (int k = 0; k < NT; ++k) {
            if ((uint32_t)k < T) {
                const float s = warp_sum(acc[k]);
                if (lane == 0u) {
                    if (is_k) Y_k[(uint64_t)(uint32_t)k * rows_k + local_r] = __float2bfloat16_rn(s);
                    else      Y_w[(uint64_t)(uint32_t)k * rows_w + local_r] = __float2bfloat16_rn(s);
                }
            }
        }
    }
}

template <int ROWS_PER_WARP, int WARPS, bool IS_LM_HEAD, bool FUSE_RELU2 = false>
__global__ void __launch_bounds__(WARPS * 32) k_linear_bf16_t1(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    void* __restrict__ Y_raw,
    uint32_t rows, uint32_t cols,
    bool accumulate,
    float relu2_clamp = 0.0f)
{
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t row0    = (blockIdx.x * (uint32_t)WARPS + warp_id) * (uint32_t)ROWS_PER_WARP;
    if (row0 >= rows) return;

    const uint64_t l2_pol = l2_evict_first_policy();
    float acc[ROWS_PER_WARP];
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) acc[r] = 0.0f;

    const bool fast_u4 = ((cols & 7u) == 0u) && ((((uintptr_t)X | (uintptr_t)W) & 15u) == 0u);
    if (fast_u4) {
        const uint32_t vec_cols = cols >> 3; /* 8 BF16 = 16 bytes = uint4 */
        const uint4* xv = reinterpret_cast<const uint4*>(X);
        const uint4* wv = reinterpret_cast<const uint4*>(W);
        for (uint32_t vi = lane; vi < vec_cols; vi += 32u) {
            const uint4 x4 = xv[vi];
            #pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) {
                const uint32_t rr = row0 + (uint32_t)r;
                if (rr < rows) {
                    const uint4 w4 = m5_ld_evict_first_128b(wv + (uint64_t)rr * vec_cols + vi, l2_pol);
                    acc[r] = m5_bf16x8_fma_f32(acc[r], x4, w4);
                }
            }
        }
    } else {
        for (uint32_t c = lane; c < cols; c += 32u) {
            const float xv = __bfloat162float(X[c]);
            #pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) {
                const uint32_t rr = row0 + (uint32_t)r;
                if (rr < rows) {
                    acc[r] = fmaf(xv, __bfloat162float(W[(uint64_t)rr * cols + c]), acc[r]);
                }
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        const uint32_t rr = row0 + (uint32_t)r;
        if (rr < rows) {
            const float s = warp_sum(acc[r]);
            if (lane == 0u) store_linear_out<IS_LM_HEAD, FUSE_RELU2>(Y_raw, (uint64_t)rr, s, accumulate, relu2_clamp);
        }
    }
}

template <int T_TILE, bool IS_LM_HEAD, bool FUSE_RELU2 = false>
__global__ void __launch_bounds__(128) k_linear_bf16_tm(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    void* __restrict__ Y_raw,
    uint32_t T, uint32_t rows, uint32_t cols,
    bool accumulate,
    float relu2_clamp = 0.0f)
{
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t row0    = (blockIdx.x * 4u + warp_id) * 2u;
    const uint32_t t0      = blockIdx.y * (uint32_t)T_TILE;
    if (row0 >= rows || t0 >= T) return;

    const uint32_t nt     = (T - t0 < (uint32_t)T_TILE) ? (T - t0) : (uint32_t)T_TILE;
    const bool     valid1 = (row0 + 1u < rows);
    const uint64_t l2_pol = l2_evict_first_policy();

    float acc0[T_TILE];
    float acc1[T_TILE];
    #pragma unroll
    for (int k = 0; k < T_TILE; ++k) { acc0[k] = 0.0f; acc1[k] = 0.0f; }

    const bool fast_u4 = ((cols & 7u) == 0u) && ((((uintptr_t)X | (uintptr_t)W) & 15u) == 0u);
    if (fast_u4) {
        const uint32_t vec_cols = cols >> 3;
        const uint4* xv_base = reinterpret_cast<const uint4*>(X) + (uint64_t)t0 * vec_cols;
        const uint4* wv0     = reinterpret_cast<const uint4*>(W) + (uint64_t)row0 * vec_cols;
        const uint4* wv1     = wv0 + vec_cols;

        for (uint32_t vi = lane; vi < vec_cols; vi += 32u) {
            const uint4 w0 = m5_ld_evict_first_128b(wv0 + vi, l2_pol);
            uint4 w1{};
            if (valid1) w1 = m5_ld_evict_first_128b(wv1 + vi, l2_pol);
            #pragma unroll
            for (int k = 0; k < T_TILE; ++k) {
                if ((uint32_t)k < nt) {
                    const uint4 x4 = xv_base[(uint64_t)k * vec_cols + vi];
                    acc0[k] = m5_bf16x8_fma_f32(acc0[k], x4, w0);
                    if (valid1) acc1[k] = m5_bf16x8_fma_f32(acc1[k], x4, w1);
                }
            }
        }
    } else {
        const __nv_bfloat16* x_base = X + (uint64_t)t0 * cols;
        const __nv_bfloat16* w0p    = W + (uint64_t)row0 * cols;
        const __nv_bfloat16* w1p    = w0p + cols;
        for (uint32_t c = lane; c < cols; c += 32u) {
            const float w0v = __bfloat162float(w0p[c]);
            const float w1v = valid1 ? __bfloat162float(w1p[c]) : 0.0f;
            #pragma unroll
            for (int k = 0; k < T_TILE; ++k) {
                if ((uint32_t)k < nt) {
                    const float xv = __bfloat162float(x_base[(uint64_t)k * cols + c]);
                    acc0[k] = fmaf(xv, w0v, acc0[k]);
                    if (valid1) acc1[k] = fmaf(xv, w1v, acc1[k]);
                }
            }
        }
    }

    #pragma unroll
    for (int k = 0; k < T_TILE; ++k) {
        if ((uint32_t)k < nt) {
            const float s0 = warp_sum(acc0[k]);
            if (lane == 0u) {
                store_linear_out<IS_LM_HEAD, FUSE_RELU2>(Y_raw, (uint64_t)(t0 + (uint32_t)k) * rows + row0, s0, accumulate, relu2_clamp);
            }
            if (valid1) {
                const float s1 = warp_sum(acc1[k]);
                if (lane == 0u) {
                    store_linear_out<IS_LM_HEAD, FUSE_RELU2>(Y_raw, (uint64_t)(t0 + (uint32_t)k) * rows + (row0 + 1u), s1, accumulate, relu2_clamp);
                }
            }
        }
    }
}

__device__ __forceinline__ void load_mxfp8_blk32(
    const uint8_t* __restrict__ ptr, uint64_t l2_pol, bool aligned32, uint4& lo, uint4& hi)
{
    if (aligned32) {
        m5_ld_evict_first_256b(ptr, l2_pol, lo, hi);
    } else {
        lo = ld_evict_first_u4(ptr, l2_pol);
        hi = ld_evict_first_u4(ptr + 16u, l2_pol);
    }
}

/* Dedicated aligned SM121 T==1 MXFP8 kernel (zero fallback register bloat -> <= 48 REG, 5 CTAs/SM):
 *   - Caller guarantees (cols & 31)==0, (rows % ROWS_PER_W)==0, 32B-aligned W, 16B-aligned X.
 *   - ROWS_PER_W == 1 (small rows <= 512, e.g. k_proj/v_proj): 64+ CTAs saturate all 48 GB10 SMs.
 *   - ROWS_PER_W == 2 (large rows >= 768): 5 CTAs/SM (83% occ), 256-bit POL2 loads, 0 spills. */
template <int WARPS, int ROWS_PER_W, bool IS_LM_HEAD, bool FUSE_RELU2 = false>
__global__ void __launch_bounds__(WARPS * 32) k_linear_mxfp8_t1_fast(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ W_scale,
    void* __restrict__ Y_raw,
    uint32_t rows, uint32_t cols,
    bool accumulate,
    float relu2_clamp = 0.0f)
{
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t row0    = (blockIdx.x * (uint32_t)WARPS + warp_id) * (uint32_t)ROWS_PER_W;
    if (row0 >= rows) return;

    const uint32_t n_blocks = cols >> 5;
    const uint64_t l2_pol   = l2_evict_first_policy();
    const uint4*   xv       = reinterpret_cast<const uint4*>(X);

    const uint8_t* w0_row = W + (uint64_t)row0 * cols;
    const uint8_t* s0_row = W_scale + (uint64_t)row0 * n_blocks;

    if constexpr (ROWS_PER_W == 1) {
        float acc0 = 0.0f;
        auto proc_blk1 = [&](uint32_t blk, const uint4& w0a, const uint4& w0b, float sc0) {
            const uint4* xb = xv + (blk << 2);
            float d0 = 0.0f;
            {
                const uint4 x0 = m5_pdl_ld_u4(xb + 0);
                d0 = m5_e4m3x4_bf16x4_fma(d0, w0a.x, x0.x, x0.y);
                d0 = m5_e4m3x4_bf16x4_fma(d0, w0a.y, x0.z, x0.w);
            }
            {
                const uint4 x1 = m5_pdl_ld_u4(xb + 1);
                d0 = m5_e4m3x4_bf16x4_fma(d0, w0a.z, x1.x, x1.y);
                d0 = m5_e4m3x4_bf16x4_fma(d0, w0a.w, x1.z, x1.w);
            }
            {
                const uint4 x2 = m5_pdl_ld_u4(xb + 2);
                d0 = m5_e4m3x4_bf16x4_fma(d0, w0b.x, x2.x, x2.y);
                d0 = m5_e4m3x4_bf16x4_fma(d0, w0b.y, x2.z, x2.w);
            }
            {
                const uint4 x3 = m5_pdl_ld_u4(xb + 3);
                d0 = m5_e4m3x4_bf16x4_fma(d0, w0b.z, x3.x, x3.y);
                d0 = m5_e4m3x4_bf16x4_fma(d0, w0b.w, x3.z, x3.w);
            }
            acc0 = fmaf(d0, sc0, acc0);
        };
        uint4 w0a_p{}, w0b_p{};
        float sc0_p = 0.0f;
        if (lane < n_blocks) {
            m5_ld_evict_first_256b(w0_row + (lane << 5), l2_pol, w0a_p, w0b_p);
            sc0_p = ue8m0_to_f32(s0_row[lane]);
        }
        m5_pdl_wait_fenced((uint32_t)(cols == 0xFFFFFFFFu));
        if (lane < n_blocks) {
            proc_blk1(lane, w0a_p, w0b_p, sc0_p);
        }
        for (uint32_t blk = lane + 32u; blk < n_blocks; blk += 32u) {
            uint4 w0a, w0b;
            m5_ld_evict_first_256b(w0_row + (blk << 5), l2_pol, w0a, w0b);
            const float sc0 = ue8m0_to_f32(s0_row[blk]);
            proc_blk1(blk, w0a, w0b, sc0);
        }
        m5_pdl_launch_dependents();
        const float r0 = warp_sum(acc0);
        if (lane == 0u) store_linear_out<IS_LM_HEAD, FUSE_RELU2>(Y_raw, (uint64_t)row0, r0, accumulate, relu2_clamp);
    } else {
        const uint8_t* w1_row = w0_row + cols;
        const uint8_t* s1_row = s0_row + n_blocks;
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        auto proc_blk2 = [&](uint32_t blk, const uint4& w0a, const uint4& w0b,
                             const uint4& w1a, const uint4& w1b, float sc0, float sc1) {
            const uint4* xb = xv + (blk << 2);
            float d0 = 0.0f, d1 = 0.0f;
            {
                const uint4 x0 = m5_pdl_ld_u4(xb + 0);
                float f0 = bf16x2_lo_f32(x0.x), f1 = bf16x2_hi_f32(x0.x);
                float f2 = bf16x2_lo_f32(x0.y), f3 = bf16x2_hi_f32(x0.y);
                d0 = m5_e4m3x4_f32x4_fma(d0, w0a.x, f0, f1, f2, f3);
                d1 = m5_e4m3x4_f32x4_fma(d1, w1a.x, f0, f1, f2, f3);
                f0 = bf16x2_lo_f32(x0.z); f1 = bf16x2_hi_f32(x0.z);
                f2 = bf16x2_lo_f32(x0.w); f3 = bf16x2_hi_f32(x0.w);
                d0 = m5_e4m3x4_f32x4_fma(d0, w0a.y, f0, f1, f2, f3);
                d1 = m5_e4m3x4_f32x4_fma(d1, w1a.y, f0, f1, f2, f3);
            }
            {
                const uint4 x1 = m5_pdl_ld_u4(xb + 1);
                float f0 = bf16x2_lo_f32(x1.x), f1 = bf16x2_hi_f32(x1.x);
                float f2 = bf16x2_lo_f32(x1.y), f3 = bf16x2_hi_f32(x1.y);
                d0 = m5_e4m3x4_f32x4_fma(d0, w0a.z, f0, f1, f2, f3);
                d1 = m5_e4m3x4_f32x4_fma(d1, w1a.z, f0, f1, f2, f3);
                f0 = bf16x2_lo_f32(x1.z); f1 = bf16x2_hi_f32(x1.z);
                f2 = bf16x2_lo_f32(x1.w); f3 = bf16x2_hi_f32(x1.w);
                d0 = m5_e4m3x4_f32x4_fma(d0, w0a.w, f0, f1, f2, f3);
                d1 = m5_e4m3x4_f32x4_fma(d1, w1a.w, f0, f1, f2, f3);
            }
            {
                const uint4 x2 = m5_pdl_ld_u4(xb + 2);
                float f0 = bf16x2_lo_f32(x2.x), f1 = bf16x2_hi_f32(x2.x);
                float f2 = bf16x2_lo_f32(x2.y), f3 = bf16x2_hi_f32(x2.y);
                d0 = m5_e4m3x4_f32x4_fma(d0, w0b.x, f0, f1, f2, f3);
                d1 = m5_e4m3x4_f32x4_fma(d1, w1b.x, f0, f1, f2, f3);
                f0 = bf16x2_lo_f32(x2.z); f1 = bf16x2_hi_f32(x2.z);
                f2 = bf16x2_lo_f32(x2.w); f3 = bf16x2_hi_f32(x2.w);
                d0 = m5_e4m3x4_f32x4_fma(d0, w0b.y, f0, f1, f2, f3);
                d1 = m5_e4m3x4_f32x4_fma(d1, w1b.y, f0, f1, f2, f3);
            }
            {
                const uint4 x3 = m5_pdl_ld_u4(xb + 3);
                float f0 = bf16x2_lo_f32(x3.x), f1 = bf16x2_hi_f32(x3.x);
                float f2 = bf16x2_lo_f32(x3.y), f3 = bf16x2_hi_f32(x3.y);
                d0 = m5_e4m3x4_f32x4_fma(d0, w0b.z, f0, f1, f2, f3);
                d1 = m5_e4m3x4_f32x4_fma(d1, w1b.z, f0, f1, f2, f3);
                f0 = bf16x2_lo_f32(x3.z); f1 = bf16x2_hi_f32(x3.z);
                f2 = bf16x2_lo_f32(x3.w); f3 = bf16x2_hi_f32(x3.w);
                d0 = m5_e4m3x4_f32x4_fma(d0, w0b.w, f0, f1, f2, f3);
                d1 = m5_e4m3x4_f32x4_fma(d1, w1b.w, f0, f1, f2, f3);
            }
            acc0 = fmaf(d0, sc0, acc0);
            acc1 = fmaf(d1, sc1, acc1);
        };
        uint4 w0a_p{}, w0b_p{}, w1a_p{}, w1b_p{};
        float sc0_p = 0.0f, sc1_p = 0.0f;
        if (lane < n_blocks) {
            m5_ld_evict_first_256b(w0_row + (lane << 5), l2_pol, w0a_p, w0b_p);
            m5_ld_evict_first_256b(w1_row + (lane << 5), l2_pol, w1a_p, w1b_p);
            sc0_p = ue8m0_to_f32(s0_row[lane]);
            sc1_p = ue8m0_to_f32(s1_row[lane]);
        }
        m5_pdl_wait();
        if (lane < n_blocks) {
            proc_blk2(lane, w0a_p, w0b_p, w1a_p, w1b_p, sc0_p, sc1_p);
        }
        for (uint32_t blk = lane + 32u; blk < n_blocks; blk += 32u) {
            uint4 w0a, w0b, w1a, w1b;
            m5_ld_evict_first_256b(w0_row + (blk << 5), l2_pol, w0a, w0b);
            m5_ld_evict_first_256b(w1_row + (blk << 5), l2_pol, w1a, w1b);
            const float sc0 = ue8m0_to_f32(s0_row[blk]);
            const float sc1 = ue8m0_to_f32(s1_row[blk]);
            proc_blk2(blk, w0a, w0b, w1a, w1b, sc0, sc1);
        }
        m5_pdl_launch_dependents();
        const float r0 = warp_sum(acc0);
        const float r1 = warp_sum(acc1);
        if (lane == 0u) {
            store_linear_out<IS_LM_HEAD, FUSE_RELU2>(Y_raw, (uint64_t)row0, r0, accumulate, relu2_clamp);
            store_linear_out<IS_LM_HEAD, FUSE_RELU2>(Y_raw, (uint64_t)(row0 + 1u), r1, accumulate, relu2_clamp);
        }
    }
}

template <int WARPS, bool IS_LM_HEAD, bool FUSE_RELU2 = false>
__global__ void __launch_bounds__(WARPS * 32) k_linear_mxfp8_t1(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ W_scale,
    void* __restrict__ Y_raw,
    uint32_t rows, uint32_t cols,
    bool accumulate,
    float relu2_clamp = 0.0f)
{
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t row0    = (blockIdx.x * (uint32_t)WARPS + warp_id) * 2u;
    if (row0 >= rows) return;

    const bool     valid1   = (row0 + 1u < rows);
    const uint32_t n_blocks = cols >> 5; /* block-32 */
    const uint64_t l2_pol   = l2_evict_first_policy();

    const uint8_t* w0_row = W + (uint64_t)row0 * cols;
    const uint8_t* w1_row = w0_row + cols;
    const uint8_t* s0_row = W_scale + (uint64_t)row0 * n_blocks;
    const uint8_t* s1_row = s0_row + n_blocks;

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    const bool fast_vec = ((cols & 31u) == 0u) && ((((uintptr_t)X | (uintptr_t)W) & 15u) == 0u);
    if (fast_vec) {
        const bool aligned32_w = (((uintptr_t)W & 31u) == 0u);
        const uint4* xv = reinterpret_cast<const uint4*>(X);
        if (aligned32_w && valid1) {
            /* Branchless hot path: 256-bit POL2 weight loads, cached scale loads,
             * streamed 4-elem FP32 X unpack shared across both rows (48 REG, 0 spills). */
            for (uint32_t blk = lane; blk < n_blocks; blk += 32u) {
                uint4 w0a, w0b, w1a, w1b;
                m5_ld_evict_first_256b(w0_row + (blk << 5), l2_pol, w0a, w0b);
                m5_ld_evict_first_256b(w1_row + (blk << 5), l2_pol, w1a, w1b);
                const float sc0 = ue8m0_to_f32(s0_row[blk]);
                const float sc1 = ue8m0_to_f32(s1_row[blk]);
                const uint4* xb = xv + (blk << 2);
                float d0 = 0.0f, d1 = 0.0f;
                {
                    const uint4 x0 = xb[0];
                    float f0 = bf16x2_lo_f32(x0.x), f1 = bf16x2_hi_f32(x0.x);
                    float f2 = bf16x2_lo_f32(x0.y), f3 = bf16x2_hi_f32(x0.y);
                    d0 = m5_e4m3x4_f32x4_fma(d0, w0a.x, f0, f1, f2, f3);
                    d1 = m5_e4m3x4_f32x4_fma(d1, w1a.x, f0, f1, f2, f3);
                    f0 = bf16x2_lo_f32(x0.z); f1 = bf16x2_hi_f32(x0.z);
                    f2 = bf16x2_lo_f32(x0.w); f3 = bf16x2_hi_f32(x0.w);
                    d0 = m5_e4m3x4_f32x4_fma(d0, w0a.y, f0, f1, f2, f3);
                    d1 = m5_e4m3x4_f32x4_fma(d1, w1a.y, f0, f1, f2, f3);
                }
                {
                    const uint4 x1 = xb[1];
                    float f0 = bf16x2_lo_f32(x1.x), f1 = bf16x2_hi_f32(x1.x);
                    float f2 = bf16x2_lo_f32(x1.y), f3 = bf16x2_hi_f32(x1.y);
                    d0 = m5_e4m3x4_f32x4_fma(d0, w0a.z, f0, f1, f2, f3);
                    d1 = m5_e4m3x4_f32x4_fma(d1, w1a.z, f0, f1, f2, f3);
                    f0 = bf16x2_lo_f32(x1.z); f1 = bf16x2_hi_f32(x1.z);
                    f2 = bf16x2_lo_f32(x1.w); f3 = bf16x2_hi_f32(x1.w);
                    d0 = m5_e4m3x4_f32x4_fma(d0, w0a.w, f0, f1, f2, f3);
                    d1 = m5_e4m3x4_f32x4_fma(d1, w1a.w, f0, f1, f2, f3);
                }
                {
                    const uint4 x2 = xb[2];
                    float f0 = bf16x2_lo_f32(x2.x), f1 = bf16x2_hi_f32(x2.x);
                    float f2 = bf16x2_lo_f32(x2.y), f3 = bf16x2_hi_f32(x2.y);
                    d0 = m5_e4m3x4_f32x4_fma(d0, w0b.x, f0, f1, f2, f3);
                    d1 = m5_e4m3x4_f32x4_fma(d1, w1b.x, f0, f1, f2, f3);
                    f0 = bf16x2_lo_f32(x2.z); f1 = bf16x2_hi_f32(x2.z);
                    f2 = bf16x2_lo_f32(x2.w); f3 = bf16x2_hi_f32(x2.w);
                    d0 = m5_e4m3x4_f32x4_fma(d0, w0b.y, f0, f1, f2, f3);
                    d1 = m5_e4m3x4_f32x4_fma(d1, w1b.y, f0, f1, f2, f3);
                }
                {
                    const uint4 x3 = xb[3];
                    float f0 = bf16x2_lo_f32(x3.x), f1 = bf16x2_hi_f32(x3.x);
                    float f2 = bf16x2_lo_f32(x3.y), f3 = bf16x2_hi_f32(x3.y);
                    d0 = m5_e4m3x4_f32x4_fma(d0, w0b.z, f0, f1, f2, f3);
                    d1 = m5_e4m3x4_f32x4_fma(d1, w1b.z, f0, f1, f2, f3);
                    f0 = bf16x2_lo_f32(x3.z); f1 = bf16x2_hi_f32(x3.z);
                    f2 = bf16x2_lo_f32(x3.w); f3 = bf16x2_hi_f32(x3.w);
                    d0 = m5_e4m3x4_f32x4_fma(d0, w0b.w, f0, f1, f2, f3);
                    d1 = m5_e4m3x4_f32x4_fma(d1, w1b.w, f0, f1, f2, f3);
                }
                acc0 = fmaf(d0, sc0, acc0);
                acc1 = fmaf(d1, sc1, acc1);
            }
        } else {
            for (uint32_t blk = lane; blk < n_blocks; blk += 32u) {
                uint4 w0a, w0b, w1a{}, w1b{};
                load_mxfp8_blk32(w0_row + (blk << 5), l2_pol, aligned32_w, w0a, w0b);
                const float sc0 = ue8m0_to_f32(s0_row[blk]);
                float sc1 = 0.0f;
                if (valid1) {
                    load_mxfp8_blk32(w1_row + (blk << 5), l2_pol, aligned32_w, w1a, w1b);
                    sc1 = ue8m0_to_f32(s1_row[blk]);
                }
                const uint4* xb = xv + (blk << 2);
                float d0 = 0.0f, d1 = 0.0f;
                {
                    const uint4 x0 = xb[0];
                    const uint4 x1 = xb[1];
                    d0 = m5_e4m3x16_bf16x16_fma(0.0f, w0a, x0, x1);
                    if (valid1) d1 = m5_e4m3x16_bf16x16_fma(0.0f, w1a, x0, x1);
                }
                {
                    const uint4 x2 = xb[2];
                    const uint4 x3 = xb[3];
                    d0 = m5_e4m3x16_bf16x16_fma(d0, w0b, x2, x3);
                    if (valid1) d1 = m5_e4m3x16_bf16x16_fma(d1, w1b, x2, x3);
                }
                acc0 = fmaf(d0, sc0, acc0);
                if (valid1) acc1 = fmaf(d1, sc1, acc1);
            }
        }
    } else {
        for (uint32_t blk = 0u; blk < n_blocks; ++blk) {
            const uint32_t c = (blk << 5) + lane;
            const float xv = __bfloat162float(X[c]);
            acc0 = fmaf(xv, m5_e4m3_to_f32(w0_row[c]) * ue8m0_to_f32(s0_row[blk]), acc0);
            if (valid1) {
                acc1 = fmaf(xv, m5_e4m3_to_f32(w1_row[c]) * ue8m0_to_f32(s1_row[blk]), acc1);
            }
        }
    }

    const float r0 = warp_sum(acc0);
    if (lane == 0u) store_linear_out<IS_LM_HEAD, FUSE_RELU2>(Y_raw, (uint64_t)row0, r0, accumulate, relu2_clamp);
    if (valid1) {
        const float r1 = warp_sum(acc1);
        if (lane == 0u) store_linear_out<IS_LM_HEAD, FUSE_RELU2>(Y_raw, (uint64_t)(row0 + 1u), r1, accumulate, relu2_clamp);
    }
}

/* SM121 high-throughput T={2,3,4} MXFP8 kernel (MTP-1..3 verify & c2..c8 serving):
 *   - CTA-shared padded FP32 activation tile s_x[NT][32][36] (ZERO LDS.128 bank conflicts)
 *   - Unpacks E4M3 weights ONCE per quad and reuses across all NT tokens (up to 4x fewer unpack insts!)
 *   - 256-bit POL2 weight loads (no L2::256B overfetch), cached scales, REG <= 64 (48 for R=1), 0 spills!
 *   - Caller guarantees T % NT == 0, rows % ROWS_PER_W == 0, cols % 32 == 0, 32B-aligned W & 16B-aligned X. */
template <int NT, int WARPS, int ROWS_PER_W, bool IS_LM_HEAD, bool FUSE_RELU2 = false>
__global__ void __launch_bounds__(WARPS * 32, (ROWS_PER_W == 1 && NT != 3 ? 5 : 4)) k_linear_mxfp8_tm_smem(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ W_scale,
    void* __restrict__ Y_raw,
    uint32_t T, uint32_t rows, uint32_t cols,
    bool accumulate,
    float relu2_clamp = 0.0f)
{
    constexpr uint32_t K_TILE_BLKS = 32u;
    constexpr uint32_t STRIDE      = 36u; /* 32 + 4 pad floats = 144B -> 0 LDS.128 bank conflicts */
    __shared__ __align__(16) float s_x[(uint32_t)NT * K_TILE_BLKS * STRIDE];

    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t row0    = (blockIdx.x * (uint32_t)WARPS + warp_id) * (uint32_t)ROWS_PER_W;
    const uint32_t t0      = blockIdx.y * (uint32_t)NT;
    const bool     active  = (row0 + (uint32_t)ROWS_PER_W <= rows && t0 + (uint32_t)NT <= T);

    const uint32_t n_blocks = cols >> 5;
    const uint32_t vec_cols = cols >> 3;
    const uint64_t l2_pol   = l2_evict_first_policy();
    const uint4*   xv_base  = reinterpret_cast<const uint4*>(X) + (uint64_t)t0 * vec_cols;
    const uint8_t* w_base   = W + (uint64_t)row0 * cols;
    const uint8_t* s_base   = W_scale + (uint64_t)row0 * n_blocks;

    float acc[ROWS_PER_W][NT];
    #pragma unroll
    for (int r = 0; r < ROWS_PER_W; ++r) {
        #pragma unroll
        for (int k = 0; k < NT; ++k) acc[r][k] = 0.0f;
    }

    constexpr uint32_t THREADS_PER_TOK = (NT == 2) ? ((WARPS * 32u) / 2u) : ((WARPS * 32u) / 4u);
    const uint32_t tk = threadIdx.x / THREADS_PER_TOK;
    const uint32_t lt = threadIdx.x & (THREADS_PER_TOK - 1u);

    m5_pdl_wait();

    for (uint32_t blk0 = 0u; blk0 < n_blocks; blk0 += K_TILE_BLKS) {
        const uint32_t tile_blks = (n_blocks - blk0 < K_TILE_BLKS) ? (n_blocks - blk0) : K_TILE_BLKS;
        const uint32_t blk_u4    = tile_blks << 2;
        if (tk < (uint32_t)NT && t0 + (uint32_t)NT <= T) {
            for (uint32_t u = lt; u < blk_u4; u += THREADS_PER_TOK) {
                const uint32_t b = u >> 2;
                const uint32_t q = u & 3u;
                const uint4 x8 = m5_pdl_ld_u4(xv_base + (uint64_t)tk * vec_cols + ((blk0 + b) << 2) + q);
                float4* dst = reinterpret_cast<float4*>(s_x + (tk * K_TILE_BLKS + b) * STRIDE + (q << 3));
                dst[0] = make_float4(bf16x2_lo_f32(x8.x), bf16x2_hi_f32(x8.x),
                                     bf16x2_lo_f32(x8.y), bf16x2_hi_f32(x8.y));
                dst[1] = make_float4(bf16x2_lo_f32(x8.z), bf16x2_hi_f32(x8.z),
                                     bf16x2_lo_f32(x8.w), bf16x2_hi_f32(x8.w));
            }
        }
        __syncthreads();

        if (active && lane < tile_blks) {
            const uint32_t blk = blk0 + lane;
            const float4* x0 = reinterpret_cast<const float4*>(s_x + (0u * K_TILE_BLKS + lane) * STRIDE);
            const float4* x1 = reinterpret_cast<const float4*>(s_x + (1u * K_TILE_BLKS + lane) * STRIDE);
            #pragma unroll
            for (int r = 0; r < ROWS_PER_W; ++r) {
                uint4 wa, wb;
                m5_ld_evict_first_256b(w_base + (uint64_t)r * cols + (blk << 5), l2_pol, wa, wb);
                const float sc = ue8m0_to_f32(s_base[(uint64_t)r * n_blocks + blk]);
                if constexpr (NT == 4) {
                    const float4* x2 = reinterpret_cast<const float4*>(s_x + (2u * K_TILE_BLKS + lane) * STRIDE);
                    const float4* x3 = reinterpret_cast<const float4*>(s_x + (3u * K_TILE_BLKS + lane) * STRIDE);
                    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                    m5_e4m3x4_t4_smem_fma(wa.x, x0[0], x1[0], x2[0], x3[0], d0, d1, d2, d3);
                    m5_e4m3x4_t4_smem_fma(wa.y, x0[1], x1[1], x2[1], x3[1], d0, d1, d2, d3);
                    m5_e4m3x4_t4_smem_fma(wa.z, x0[2], x1[2], x2[2], x3[2], d0, d1, d2, d3);
                    m5_e4m3x4_t4_smem_fma(wa.w, x0[3], x1[3], x2[3], x3[3], d0, d1, d2, d3);
                    m5_e4m3x4_t4_smem_fma(wb.x, x0[4], x1[4], x2[4], x3[4], d0, d1, d2, d3);
                    m5_e4m3x4_t4_smem_fma(wb.y, x0[5], x1[5], x2[5], x3[5], d0, d1, d2, d3);
                    m5_e4m3x4_t4_smem_fma(wb.z, x0[6], x1[6], x2[6], x3[6], d0, d1, d2, d3);
                    m5_e4m3x4_t4_smem_fma(wb.w, x0[7], x1[7], x2[7], x3[7], d0, d1, d2, d3);
                    acc[r][0] = fmaf(d0, sc, acc[r][0]);
                    acc[r][1] = fmaf(d1, sc, acc[r][1]);
                    acc[r][2] = fmaf(d2, sc, acc[r][2]);
                    acc[r][3] = fmaf(d3, sc, acc[r][3]);
                } else if constexpr (NT == 3) {
                    const float4* x2 = reinterpret_cast<const float4*>(s_x + (2u * K_TILE_BLKS + lane) * STRIDE);
                    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f;
                    m5_e4m3x4_t3_smem_fma(wa.x, x0[0], x1[0], x2[0], d0, d1, d2);
                    m5_e4m3x4_t3_smem_fma(wa.y, x0[1], x1[1], x2[1], d0, d1, d2);
                    m5_e4m3x4_t3_smem_fma(wa.z, x0[2], x1[2], x2[2], d0, d1, d2);
                    m5_e4m3x4_t3_smem_fma(wa.w, x0[3], x1[3], x2[3], d0, d1, d2);
                    m5_e4m3x4_t3_smem_fma(wb.x, x0[4], x1[4], x2[4], d0, d1, d2);
                    m5_e4m3x4_t3_smem_fma(wb.y, x0[5], x1[5], x2[5], d0, d1, d2);
                    m5_e4m3x4_t3_smem_fma(wb.z, x0[6], x1[6], x2[6], d0, d1, d2);
                    m5_e4m3x4_t3_smem_fma(wb.w, x0[7], x1[7], x2[7], d0, d1, d2);
                    acc[r][0] = fmaf(d0, sc, acc[r][0]);
                    acc[r][1] = fmaf(d1, sc, acc[r][1]);
                    acc[r][2] = fmaf(d2, sc, acc[r][2]);
                } else {
                    float d0 = 0.0f, d1 = 0.0f;
                    m5_e4m3x4_t2_smem_fma(wa.x, x0[0], x1[0], d0, d1);
                    m5_e4m3x4_t2_smem_fma(wa.y, x0[1], x1[1], d0, d1);
                    m5_e4m3x4_t2_smem_fma(wa.z, x0[2], x1[2], d0, d1);
                    m5_e4m3x4_t2_smem_fma(wa.w, x0[3], x1[3], d0, d1);
                    m5_e4m3x4_t2_smem_fma(wb.x, x0[4], x1[4], d0, d1);
                    m5_e4m3x4_t2_smem_fma(wb.y, x0[5], x1[5], d0, d1);
                    m5_e4m3x4_t2_smem_fma(wb.z, x0[6], x1[6], d0, d1);
                    m5_e4m3x4_t2_smem_fma(wb.w, x0[7], x1[7], d0, d1);
                    acc[r][0] = fmaf(d0, sc, acc[r][0]);
                    acc[r][1] = fmaf(d1, sc, acc[r][1]);
                }
            }
        }
        __syncthreads();
    }

    m5_pdl_launch_dependents();

    if (active) {
        #pragma unroll
        for (int r = 0; r < ROWS_PER_W; ++r) {
            #pragma unroll
            for (int k = 0; k < NT; ++k) {
                const float v = warp_sum(acc[r][k]);
                if (lane == 0u) {
                    store_linear_out<IS_LM_HEAD, FUSE_RELU2>(
                        Y_raw, (uint64_t)(t0 + (uint32_t)k) * rows + (row0 + (uint32_t)r), v, accumulate, relu2_clamp);
                }
            }
        }
    }
}

template <int T_TILE, bool IS_LM_HEAD, bool FUSE_RELU2 = false>
__global__ void __launch_bounds__(128) k_linear_mxfp8_tm(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ W_scale,
    void* __restrict__ Y_raw,
    uint32_t T, uint32_t rows, uint32_t cols,
    bool accumulate,
    float relu2_clamp = 0.0f)
{
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t row0    = (blockIdx.x * 4u + warp_id) * 2u;
    const uint32_t t0      = blockIdx.y * (uint32_t)T_TILE;
    if (row0 >= rows || t0 >= T) return;

    const uint32_t nt       = (T - t0 < (uint32_t)T_TILE) ? (T - t0) : (uint32_t)T_TILE;
    const bool     valid1   = (row0 + 1u < rows);
    const uint32_t n_blocks = cols >> 5;
    const uint64_t l2_pol   = l2_evict_first_policy();

    const uint8_t* w0_row = W + (uint64_t)row0 * cols;
    const uint8_t* w1_row = w0_row + cols;
    const uint8_t* s0_row = W_scale + (uint64_t)row0 * n_blocks;
    const uint8_t* s1_row = s0_row + n_blocks;

    float acc0[T_TILE];
    float acc1[T_TILE];
    #pragma unroll
    for (int k = 0; k < T_TILE; ++k) { acc0[k] = 0.0f; acc1[k] = 0.0f; }

    const bool fast_vec = ((cols & 31u) == 0u) && ((((uintptr_t)X | (uintptr_t)W) & 15u) == 0u);
    if (fast_vec) {
        const bool aligned32_w = (((uintptr_t)W & 31u) == 0u);
        const uint32_t vec_cols = cols >> 3;
        const uint4* xv_base = reinterpret_cast<const uint4*>(X) + (uint64_t)t0 * vec_cols;

        for (uint32_t blk = lane; blk < n_blocks; blk += 32u) {
            {
                uint4 w0a, w0b;
                load_mxfp8_blk32(w0_row + (blk << 5), l2_pol, aligned32_w, w0a, w0b);
                const float sc0 = ue8m0_to_f32(s0_row[blk]);
                #pragma unroll
                for (int k = 0; k < T_TILE; ++k) {
                    if ((uint32_t)k < nt) {
                        const uint4* xb = xv_base + (uint64_t)k * vec_cols + (blk << 2);
                        float d0 = m5_e4m3x16_bf16x16_fma(0.0f, w0a, xb[0], xb[1]);
                        d0       = m5_e4m3x16_bf16x16_fma(d0,   w0b, xb[2], xb[3]);
                        acc0[k]  = fmaf(d0, sc0, acc0[k]);
                    }
                }
            }
            if (valid1) {
                uint4 w1a, w1b;
                load_mxfp8_blk32(w1_row + (blk << 5), l2_pol, aligned32_w, w1a, w1b);
                const float sc1 = ue8m0_to_f32(s1_row[blk]);
                #pragma unroll
                for (int k = 0; k < T_TILE; ++k) {
                    if ((uint32_t)k < nt) {
                        const uint4* xb = xv_base + (uint64_t)k * vec_cols + (blk << 2);
                        float d1 = m5_e4m3x16_bf16x16_fma(0.0f, w1a, xb[0], xb[1]);
                        d1       = m5_e4m3x16_bf16x16_fma(d1,   w1b, xb[2], xb[3]);
                        acc1[k]  = fmaf(d1, sc1, acc1[k]);
                    }
                }
            }
        }
    } else {
        const __nv_bfloat16* x_base = X + (uint64_t)t0 * cols;
        for (uint32_t blk = 0u; blk < n_blocks; ++blk) {
            const uint32_t c = (blk << 5) + lane;
            const float w0v = m5_e4m3_to_f32(w0_row[c]) * ue8m0_to_f32(s0_row[blk]);
            const float w1v = valid1 ? (m5_e4m3_to_f32(w1_row[c]) * ue8m0_to_f32(s1_row[blk])) : 0.0f;
            #pragma unroll
            for (int k = 0; k < T_TILE; ++k) {
                if ((uint32_t)k < nt) {
                    const float xv = __bfloat162float(x_base[(uint64_t)k * cols + c]);
                    acc0[k] = fmaf(xv, w0v, acc0[k]);
                    if (valid1) acc1[k] = fmaf(xv, w1v, acc1[k]);
                }
            }
        }
    }

    #pragma unroll
    for (int k = 0; k < T_TILE; ++k) {
        if ((uint32_t)k < nt) {
            const float r0 = warp_sum(acc0[k]);
            if (lane == 0u) {
                store_linear_out<IS_LM_HEAD, FUSE_RELU2>(Y_raw, (uint64_t)(t0 + (uint32_t)k) * rows + row0, r0, accumulate, relu2_clamp);
            }
            if (valid1) {
                const float r1 = warp_sum(acc1[k]);
                if (lane == 0u) {
                    store_linear_out<IS_LM_HEAD, FUSE_RELU2>(Y_raw, (uint64_t)(t0 + (uint32_t)k) * rows + (row0 + 1u), r1, accumulate, relu2_clamp);
                }
            }
        }
    }
}

/* ============================================================================
 * 2B. Graph-Safe Zero-Scratch Single-Pass SM121 HMMA.16816 Batched Decode &
 *     LM-Head Kernels (T >= 5, MXFP8 w8a16 & BF16):
 *     - Reads every weight block ONCE across N_TILE in {8, 16, 32} tokens
 *       (eliminates 2x/4x/8x weight re-reads inside CUDA-Graph capture!)
 *     - Zero global scratch, zero cudaMalloc, zero cuBLASLt, 100% Graph-safe
 *     - Direct 128-bit L2::evict_first weight loads into registers + 4x4 lane
 *       transpose (zero W SMEM) + 2-stage cp.async swizzled BF16 X SMEM
 *     - Exact W8A16 precision (cosine >= 0.999999 vs B=1)
 * ============================================================================ */

__device__ __forceinline__ uint32_t m5_core_ue8m0_to_bf16x2(uint8_t s) {
    const uint32_t h = (s == 0u) ? 0x0040u : ((s == 255u) ? 0u : ((uint32_t)s << 7));
    return h | (h << 16);
}

__device__ __forceinline__ void m5_core_e4m3x4_scaled_to_bf16x2x2(
    uint32_t qw, uint32_t sc, uint32_t& lo, uint32_t& hi)
{
    asm("{\n\t"
        ".reg .b16 h0, h1;\n\t"
        ".reg .b32 b0, b1;\n\t"
        "mov.b32 {h0, h1}, %2;\n\t"
        "cvt.rn.bf16x2.e4m3x2 b0, h0;\n\t"
        "cvt.rn.bf16x2.e4m3x2 b1, h1;\n\t"
        "mul.bf16x2 %0, b0, %3;\n\t"
        "mul.bf16x2 %1, b1, %3;\n\t"
        "}" : "=r"(lo), "=r"(hi) : "r"(qw), "r"(sc));
}

__device__ __forceinline__ uint32_t m5_core_prmt_b32(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t out;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(out) : "r"(a), "r"(b), "r"(sel));
    return out;
}

__device__ __forceinline__ void m5_core_transpose_4x4_lanes(
    uint32_t& p0, uint32_t& p1, uint32_t& p2, uint32_t& p3, uint32_t t)
{
    const bool s1 = (t & 1u) != 0u;
    const uint32_t ex0 = __shfl_xor_sync(0xffffffffu, s1 ? p0 : p1, 1);
    const uint32_t ex1 = __shfl_xor_sync(0xffffffffu, s1 ? p2 : p3, 1);
    if (s1) { p0 = ex0; p2 = ex1; } else { p1 = ex0; p3 = ex1; }

    const bool s2 = (t & 2u) != 0u;
    const uint32_t ex2 = __shfl_xor_sync(0xffffffffu, s2 ? p0 : p2, 2);
    const uint32_t ex3 = __shfl_xor_sync(0xffffffffu, s2 ? p1 : p3, 2);
    if (s2) { p0 = ex2; p1 = ex3; } else { p2 = ex2; p3 = ex3; }
}

__device__ __forceinline__ void m5_core_repack_mxfp8_u4_to_4ks(
    const uint4& w, uint32_t t,
    uint32_t& k0, uint32_t& k1, uint32_t& k2, uint32_t& k3)
{
    k0 = m5_core_prmt_b32(w.x, w.z, 0x5410u);
    k1 = m5_core_prmt_b32(w.x, w.z, 0x7632u);
    k2 = m5_core_prmt_b32(w.y, w.w, 0x5410u);
    k3 = m5_core_prmt_b32(w.y, w.w, 0x7632u);
    m5_core_transpose_4x4_lanes(k0, k1, k2, k3, t);
}

__device__ __forceinline__ uint32_t m5_core_swiz_x64(uint32_t row, uint32_t c8) {
    return c8 ^ (row & 7u);
}

__device__ __forceinline__ uint32_t m5_core_swiz_x128(uint32_t row, uint32_t c16) {
    return c16 ^ (row & 7u);
}

__device__ __forceinline__ uint32_t m5_core_swiz_x32(uint32_t row, uint32_t c4) {
    return c4 ^ (row & 3u);
}

__device__ __forceinline__ void m5_core_ldmatrix_x2(
    uint32_t& r0, uint32_t& r1, const void* ptr)
{
    const uint32_t s = (uint32_t)__cvta_generic_to_shared(ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(s));
}

__device__ __forceinline__ void m5_core_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr)
{
    const uint32_t s = (uint32_t)__cvta_generic_to_shared(ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(s));
}

/* Single-pass W8A16 MXFP8 HMMA.16816 kernel for B in [5..32] (and tiled Y for B > 32).
 * Supports (WARPS_M, WARPS_K) in {(4,1), (2,2), (1,4)} -> 128 threads; L2_CACHE_W=true keeps small W
 * (e.g. k_proj/v_proj 256x3072) cached in L2 across gy > 1 token tiles for full 48-SM saturation.
 * Caller guarantees: (cols % (WARPS_K * 64)) == 0, 16B-aligned X and W, W_scale != nullptr. */
template <int N_TILE, int WARPS_M, int WARPS_K, bool IS_LM_HEAD, bool L2_CACHE_W = false, bool FUSE_RELU2 = false>
__global__ void __launch_bounds__(WARPS_M * WARPS_K * 32, (WARPS_K == 4 && N_TILE == 32 ? 3 : 4)) k_linear_mxfp8_hmma(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ W_scale,
    void* __restrict__ Y_raw,
    uint32_t T, uint32_t rows, uint32_t cols,
    bool accumulate,
    float relu2_clamp = 0.0f)
{
    static_assert(WARPS_M * WARPS_K == 4, "k_linear_mxfp8_hmma uses 4 warps (128 threads)");
    static_assert(N_TILE == 8 || N_TILE == 16 || N_TILE == 32, "N_TILE must be 8, 16, or 32");

    constexpr uint32_t THREADS   = (uint32_t)(WARPS_M * WARPS_K * 32);
    constexpr uint32_t M_TILE    = (uint32_t)WARPS_M * 16u;
    constexpr uint32_t K_CTA     = (uint32_t)WARPS_K * 64u;
    constexpr uint32_t N_SUB     = (uint32_t)N_TILE / 8u;
    constexpr uint32_t TOTAL_XU4 = (uint32_t)WARPS_K * (uint32_t)N_TILE * 8u;
    constexpr uint32_t X_ITERS   = (TOTAL_XU4 + THREADS - 1u) / THREADS;

    const uint32_t bm0     = blockIdx.x * M_TILE;
    const uint32_t t0      = blockIdx.y * (uint32_t)N_TILE;
    const uint32_t tid     = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane    = tid & 31u;
    const uint32_t wm      = (WARPS_K == 1) ? warp_id : (warp_id / (uint32_t)WARPS_K);
    const uint32_t wk      = (WARPS_K == 1) ? 0u      : (warp_id % (uint32_t)WARPS_K);
    const uint32_t g       = lane >> 2;
    const uint32_t t       = lane & 3u;

    __shared__ union {
        alignas(16) uint4         s_x[2][WARPS_K][N_TILE][8];
        alignas(16) float4        s_red[WARPS_M][WARPS_K > 1 ? WARPS_K - 1 : 1][N_SUB][32];
        alignas(16) __nv_bfloat16 s_out_bf16[N_TILE][M_TILE + 8u];
        alignas(16) float         s_out_f32[N_TILE][M_TILE + 4u];
    } sm;

    float d0[N_SUB], d1[N_SUB], d2[N_SUB], d3[N_SUB];
    #pragma unroll
    for (uint32_t in = 0u; in < N_SUB; ++in) {
        d0[in] = 0.0f; d1[in] = 0.0f; d2[in] = 0.0f; d3[in] = 0.0f;
    }

    const uint64_t l2_pol   = l2_evict_first_policy();
    const uint32_t n_blocks = cols >> 5;
    const uint32_t n_k      = cols / K_CTA;

    const uint32_t gr0    = bm0 + wm * 16u + g;
    const uint32_t gr1    = gr0 + 8u;
    const bool     valid0 = (gr0 < rows);
    const bool     valid1 = (gr1 < rows);

    const uint8_t* w0_row = valid0 ? (W + (uint64_t)gr0 * cols + wk * 64u + t * 16u) : W;
    const uint8_t* w1_row = valid1 ? (W + (uint64_t)gr1 * cols + wk * 64u + t * 16u) : W;
    const uint8_t* s0_row = valid0 ? (W_scale + (uint64_t)gr0 * n_blocks + (wk << 1)) : W_scale;
    const uint8_t* s1_row = valid1 ? (W_scale + (uint64_t)gr1 * n_blocks + (wk << 1)) : W_scale;

    auto ld_w128 = [&](const void* ptr) -> uint4 {
        if constexpr (L2_CACHE_W) return m5_core_ld_nc_128b(ptr);
        else return m5_ld_evict_first_128b(ptr, l2_pol);
    };

    auto issue_x = [&](uint32_t st, uint32_t ki) {
        const uint32_t k_base = ki * K_CTA;
        #pragma unroll
        for (uint32_t it = 0u; it < X_ITERS; ++it) {
            const uint32_t idx = tid + it * THREADS;
            if (idx < TOTAL_XU4) {
                const uint32_t c8    = idx & 7u;
                const uint32_t wk_ld = (WARPS_K == 1) ? 0u : ((idx >> 3) % (uint32_t)WARPS_K);
                const uint32_t tok   = (WARPS_K == 1) ? (idx >> 3) : ((idx >> 3) / (uint32_t)WARPS_K);
                const uint32_t gt    = t0 + tok;
                const bool     vx    = (gt < T);
                const uint32_t k_col = k_base + wk_ld * 64u + (c8 << 3);
                cp_async_ca_16(&sm.s_x[st][wk_ld][tok][m5_core_swiz_x64(tok, c8)],
                               vx ? (X + (uint64_t)gt * cols + k_col) : X,
                               vx ? 16 : 0);
            }
        }
        cp_async_commit();
    };

    const uint32_t ldm_tok_x2  = lane & 7u;
    const uint32_t ldm_tok_x4  = (lane & 7u) + ((lane >> 4) * 8u);
    const uint32_t ldm_c8_half = (lane >> 3) & 1u;

    uint4   w0_cur = make_uint4(0u, 0u, 0u, 0u);
    uint4   w1_cur = make_uint4(0u, 0u, 0u, 0u);
    uint8_t s0a_cur = 0u, s0b_cur = 0u, s1a_cur = 0u, s1b_cur = 0u;

    if (n_k > 0u) {
        if (valid0) {
            w0_cur  = ld_w128(w0_row);
            s0a_cur = s0_row[0];
            s0b_cur = s0_row[1];
        }
        if (valid1) {
            w1_cur  = ld_w128(w1_row);
            s1a_cur = s1_row[0];
            s1b_cur = s1_row[1];
        }
    }
    m5_pdl_wait_fenced((uint32_t)(cols == 0xFFFFFFFFu));
    if (n_k > 0u) {
        issue_x(0u, 0u);
    }

    for (uint32_t ki = 0u; ki < n_k; ++ki) {
        const uint32_t st = ki & 1u;
        cp_async_wait_all();
        __syncthreads();
        if (ki + 1u < n_k) {
            issue_x(st ^ 1u, ki + 1u);
        }

        uint32_t p0[4], p1[4];
        m5_core_repack_mxfp8_u4_to_4ks(w0_cur, t, p0[0], p0[1], p0[2], p0[3]);
        m5_core_repack_mxfp8_u4_to_4ks(w1_cur, t, p1[0], p1[1], p1[2], p1[3]);
        const uint32_t sc0_a = m5_core_ue8m0_to_bf16x2(s0a_cur);
        const uint32_t sc0_b = m5_core_ue8m0_to_bf16x2(s0b_cur);
        const uint32_t sc1_a = m5_core_ue8m0_to_bf16x2(s1a_cur);
        const uint32_t sc1_b = m5_core_ue8m0_to_bf16x2(s1b_cur);

        /* Software-pipeline next K-tile's W loads while Tensor Cores execute current tile. */
        if (ki + 1u < n_k) {
            const uint32_t k_off_next = (ki + 1u) * K_CTA;
            const uint32_t s_off_next = (ki + 1u) * ((uint32_t)WARPS_K << 1);
            if (valid0) {
                w0_cur  = ld_w128(w0_row + k_off_next);
                s0a_cur = s0_row[s_off_next];
                s0b_cur = s0_row[s_off_next + 1u];
            }
            if (valid1) {
                w1_cur  = ld_w128(w1_row + k_off_next);
                s1a_cur = s1_row[s_off_next];
                s1b_cur = s1_row[s_off_next + 1u];
            }
        }

        #pragma unroll
        for (uint32_t ks = 0u; ks < 4u; ++ks) {
            uint32_t a0, a1, a2, a3;
            const uint32_t sc0 = (ks < 2u) ? sc0_a : sc0_b;
            const uint32_t sc1 = (ks < 2u) ? sc1_a : sc1_b;
            m5_core_e4m3x4_scaled_to_bf16x2x2(p0[ks], sc0, a0, a2);
            m5_core_e4m3x4_scaled_to_bf16x2x2(p1[ks], sc1, a1, a3);

            const uint32_t c8_x = ks * 2u + ldm_c8_half;
            if constexpr (N_TILE == 8) {
                uint32_t b0, b1;
                m5_core_ldmatrix_x2(b0, b1, &sm.s_x[st][wk][ldm_tok_x2][m5_core_swiz_x64(ldm_tok_x2, c8_x)]);
                mma_m16n8k16_bf16_f32(d0[0], d1[0], d2[0], d3[0], a0, a1, a2, a3, b0, b1);
            } else if constexpr (N_TILE == 16) {
                uint32_t b0_0, b1_0, b0_1, b1_1;
                m5_core_ldmatrix_x4(b0_0, b1_0, b0_1, b1_1,
                                    &sm.s_x[st][wk][ldm_tok_x4][m5_core_swiz_x64(ldm_tok_x4, c8_x)]);
                mma_m16n8k16_bf16_f32(d0[0], d1[0], d2[0], d3[0], a0, a1, a2, a3, b0_0, b1_0);
                mma_m16n8k16_bf16_f32(d0[1], d1[1], d2[1], d3[1], a0, a1, a2, a3, b0_1, b1_1);
            } else {
                uint32_t b0, b1, b2, b3;
                m5_core_ldmatrix_x4(b0, b1, b2, b3,
                                    &sm.s_x[st][wk][ldm_tok_x4][m5_core_swiz_x64(ldm_tok_x4, c8_x)]);
                mma_m16n8k16_bf16_f32(d0[0], d1[0], d2[0], d3[0], a0, a1, a2, a3, b0, b1);
                mma_m16n8k16_bf16_f32(d0[1], d1[1], d2[1], d3[1], a0, a1, a2, a3, b2, b3);
                const uint32_t xrow1 = ldm_tok_x4 + 16u;
                m5_core_ldmatrix_x4(b0, b1, b2, b3,
                                    &sm.s_x[st][wk][xrow1][m5_core_swiz_x64(xrow1, c8_x)]);
                mma_m16n8k16_bf16_f32(d0[2], d1[2], d2[2], d3[2], a0, a1, a2, a3, b0, b1);
                mma_m16n8k16_bf16_f32(d0[3], d1[3], d2[3], d3[3], a0, a1, a2, a3, b2, b3);
            }
        }
    }

    __syncthreads();

    if constexpr (WARPS_K > 1) {
        if (wk > 0u) {
            #pragma unroll
            for (uint32_t in = 0u; in < N_SUB; ++in) {
                sm.s_red[wm][wk - 1u][in][lane] = make_float4(d0[in], d1[in], d2[in], d3[in]);
            }
        }
        __syncthreads();
        if (wk == 0u) {
            #pragma unroll
            for (uint32_t k = 0u; k < (uint32_t)(WARPS_K - 1); ++k) {
                #pragma unroll
                for (uint32_t in = 0u; in < N_SUB; ++in) {
                    const float4 r = sm.s_red[wm][k][in][lane];
                    d0[in] += r.x; d1[in] += r.y; d2[in] += r.z; d3[in] += r.w;
                }
            }
        }
        __syncthreads();
    }

    if constexpr (IS_LM_HEAD) {
        if (wk == 0u) {
            const uint32_t r0 = wm * 16u + g;
            const uint32_t r1 = r0 + 8u;
            #pragma unroll
            for (uint32_t in = 0u; in < N_SUB; ++in) {
                const uint32_t ta = in * 8u + t * 2u;
                const uint32_t tb = ta + 1u;
                sm.s_out_f32[ta][r0] = d0[in];
                sm.s_out_f32[ta][r1] = d2[in];
                sm.s_out_f32[tb][r0] = d1[in];
                sm.s_out_f32[tb][r1] = d3[in];
            }
        }
        __syncthreads();
        m5_pdl_launch_dependents();

        float* Y_f32 = reinterpret_cast<float*>(Y_raw);
        constexpr uint32_t M_VEC4    = M_TILE >> 2;
        constexpr uint32_t TOTAL_V4  = (uint32_t)N_TILE * M_VEC4;
        constexpr uint32_t OUT_ITERS = (TOTAL_V4 + THREADS - 1u) / THREADS;
        const bool vec_y = ((((uintptr_t)Y_raw) & 15u) == 0u) && ((rows & 3u) == 0u);
        #pragma unroll
        for (uint32_t it = 0u; it < OUT_ITERS; ++it) {
            const uint32_t idx = tid + it * THREADS;
            if (idx < TOTAL_V4) {
                const uint32_t tok = idx / M_VEC4;
                const uint32_t c4  = idx & (M_VEC4 - 1u);
                const uint32_t gt  = t0 + tok;
                const uint32_t gm  = bm0 + (c4 << 2);
                if (gt < T) {
                    if (vec_y && (gm + 4u <= rows)) {
                        *reinterpret_cast<float4*>(Y_f32 + (uint64_t)gt * rows + gm) =
                            *reinterpret_cast<const float4*>(&sm.s_out_f32[tok][c4 << 2]);
                    } else if (gm < rows) {
                        for (uint32_t j = 0u; j < 4u && gm + j < rows; ++j) {
                            Y_f32[(uint64_t)gt * rows + gm + j] = sm.s_out_f32[tok][(c4 << 2) + j];
                        }
                    }
                }
            }
        }
    } else {
        __nv_bfloat16* Y_bf16 = reinterpret_cast<__nv_bfloat16*>(Y_raw);
        constexpr uint32_t M_VEC8    = M_TILE >> 3;
        constexpr uint32_t TOTAL_V8  = (uint32_t)N_TILE * M_VEC8;
        constexpr uint32_t OUT_ITERS = (TOTAL_V8 + THREADS - 1u) / THREADS;
        const bool vec_y = ((((uintptr_t)Y_raw) & 15u) == 0u) && ((rows & 7u) == 0u);

        if constexpr (!FUSE_RELU2) {
            if (accumulate) {
                #pragma unroll
                for (uint32_t it = 0u; it < OUT_ITERS; ++it) {
                    const uint32_t idx = tid + it * THREADS;
                    if (idx < TOTAL_V8) {
                        const uint32_t tok = idx / M_VEC8;
                        const uint32_t c8  = idx & (M_VEC8 - 1u);
                        const uint32_t gt  = t0 + tok;
                        const uint32_t gm  = bm0 + (c8 << 3);
                        if (gt < T) {
                            if (vec_y && (gm + 8u <= rows)) {
                                *reinterpret_cast<uint4*>(&sm.s_out_bf16[tok][c8 << 3]) =
                                    *reinterpret_cast<const uint4*>(Y_bf16 + (uint64_t)gt * rows + gm);
                            } else if (gm < rows) {
                                for (uint32_t j = 0u; j < 8u && gm + j < rows; ++j) {
                                    sm.s_out_bf16[tok][(c8 << 3) + j] = Y_bf16[(uint64_t)gt * rows + gm + j];
                                }
                            }
                        }
                    }
                }
                __syncthreads();
            }
        }

        if (wk == 0u) {
            const uint32_t r0 = wm * 16u + g;
            const uint32_t r1 = r0 + 8u;
            #pragma unroll
            for (uint32_t in = 0u; in < N_SUB; ++in) {
                const uint32_t ta = in * 8u + t * 2u;
                const uint32_t tb = ta + 1u;
                float v0 = d0[in], v1 = d1[in], v2 = d2[in], v3 = d3[in];
                if constexpr (!FUSE_RELU2) {
                    if (accumulate) {
                        if (t0 + ta < T) {
                            if (valid0) v0 += __bfloat162float(sm.s_out_bf16[ta][r0]);
                            if (valid1) v2 += __bfloat162float(sm.s_out_bf16[ta][r1]);
                        }
                        if (t0 + tb < T) {
                            if (valid0) v1 += __bfloat162float(sm.s_out_bf16[tb][r0]);
                            if (valid1) v3 += __bfloat162float(sm.s_out_bf16[tb][r1]);
                        }
                    }
                }
                sm.s_out_bf16[ta][r0] = __float2bfloat16_rn(v0);
                sm.s_out_bf16[ta][r1] = __float2bfloat16_rn(v2);
                sm.s_out_bf16[tb][r0] = __float2bfloat16_rn(v1);
                sm.s_out_bf16[tb][r1] = __float2bfloat16_rn(v3);
            }
        }
        __syncthreads();
        m5_pdl_launch_dependents();

        const float inv_clamp = (FUSE_RELU2 && relu2_clamp > 0.0f) ? fast_rcp_f32(relu2_clamp) : 0.0f;
        #pragma unroll
        for (uint32_t it = 0u; it < OUT_ITERS; ++it) {
            const uint32_t idx = tid + it * THREADS;
            if (idx < TOTAL_V8) {
                const uint32_t tok = idx / M_VEC8;
                const uint32_t c8  = idx & (M_VEC8 - 1u);
                const uint32_t gt  = t0 + tok;
                const uint32_t gm  = bm0 + (c8 << 3);
                if (gt < T) {
                    if (vec_y && (gm + 8u <= rows)) {
                        uint4 v4 = *reinterpret_cast<const uint4*>(&sm.s_out_bf16[tok][c8 << 3]);
                        if constexpr (FUSE_RELU2) {
                            v4 = m5_bf16x8_clamped_relu2(v4, relu2_clamp, inv_clamp);
                        }
                        *reinterpret_cast<uint4*>(Y_bf16 + (uint64_t)gt * rows + gm) = v4;
                    } else if (gm < rows) {
                        for (uint32_t j = 0u; j < 8u && gm + j < rows; ++j) {
                            __nv_bfloat16 val = sm.s_out_bf16[tok][(c8 << 3) + j];
                            if constexpr (FUSE_RELU2) {
                                val = __float2bfloat16_rn(
                                    m5_dev_clamped_relu2_epilogue(__bfloat162float(val), relu2_clamp, inv_clamp));
                            }
                            Y_bf16[(uint64_t)gt * rows + gm + j] = val;
                        }
                    }
                }
            }
        }
    }
}

/* Single-pass BF16 HMMA.16816 kernel for B in [5..32] (and tiled Y for B > 32).
 * Supports (WARPS_M, WARPS_K) in {(4,1), (2,2), (1,4)} (128 threads) and (1,8) (256 threads, M_TILE=16,
 * K_CTA=256 for small-M fc1_latent/idx_q_proj/idx_k_proj!). L2_CACHE_W=true shares tiny W in L2 across gy > 1.
 * Caller guarantees: (cols % (WARPS_K * 32)) == 0, 16B-aligned X and W. */
template <int N_TILE, int WARPS_M, int WARPS_K, bool IS_LM_HEAD, bool L2_CACHE_W = false, bool FUSE_RELU2 = false>
__global__ void __launch_bounds__(WARPS_M * WARPS_K * 32, (WARPS_K == 8 ? 3 : 4)) k_linear_bf16_hmma(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    void* __restrict__ Y_raw,
    uint32_t T, uint32_t rows, uint32_t cols,
    bool accumulate,
    float relu2_clamp = 0.0f)
{
    static_assert(WARPS_M * WARPS_K == 4 || WARPS_M * WARPS_K == 8, "k_linear_bf16_hmma uses 4 or 8 warps");
    static_assert(N_TILE == 8 || N_TILE == 16 || N_TILE == 32, "N_TILE must be 8, 16, or 32");

    constexpr uint32_t THREADS   = (uint32_t)(WARPS_M * WARPS_K * 32);
    constexpr uint32_t M_TILE    = (uint32_t)WARPS_M * 16u;
    constexpr uint32_t K_CTA     = (uint32_t)WARPS_K * 32u;
    constexpr uint32_t N_SUB     = (uint32_t)N_TILE / 8u;
    constexpr uint32_t TOTAL_XU4 = (uint32_t)WARPS_K * (uint32_t)N_TILE * 4u;
    constexpr uint32_t X_ITERS   = (TOTAL_XU4 + THREADS - 1u) / THREADS;

    const uint32_t bm0     = blockIdx.x * M_TILE;
    const uint32_t t0      = blockIdx.y * (uint32_t)N_TILE;
    const uint32_t tid     = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane    = tid & 31u;
    const uint32_t wm      = (WARPS_K == 1) ? warp_id : (warp_id / (uint32_t)WARPS_K);
    const uint32_t wk      = (WARPS_K == 1) ? 0u      : (warp_id % (uint32_t)WARPS_K);
    const uint32_t g       = lane >> 2;
    const uint32_t t       = lane & 3u;

    __shared__ union {
        alignas(16) uint4         s_x[2][WARPS_K][N_TILE][4];
        alignas(16) float4        s_red[WARPS_M][WARPS_K > 1 ? WARPS_K - 1 : 1][N_SUB][32];
        alignas(16) __nv_bfloat16 s_out_bf16[N_TILE][M_TILE + 8u];
        alignas(16) float         s_out_f32[N_TILE][M_TILE + 4u];
    } sm;

    float d0[N_SUB], d1[N_SUB], d2[N_SUB], d3[N_SUB];
    #pragma unroll
    for (uint32_t in = 0u; in < N_SUB; ++in) {
        d0[in] = 0.0f; d1[in] = 0.0f; d2[in] = 0.0f; d3[in] = 0.0f;
    }

    const uint64_t l2_pol = l2_evict_first_policy();
    const uint32_t n_k    = cols / K_CTA;

    const uint32_t gr0    = bm0 + wm * 16u + g;
    const uint32_t gr1    = gr0 + 8u;
    const bool     valid0 = (gr0 < rows);
    const bool     valid1 = (gr1 < rows);

    const __nv_bfloat16* w0_row = valid0 ? (W + (uint64_t)gr0 * cols + wk * 32u + t * 8u) : W;
    const __nv_bfloat16* w1_row = valid1 ? (W + (uint64_t)gr1 * cols + wk * 32u + t * 8u) : W;

    auto ld_w128 = [&](const void* ptr) -> uint4 {
        if constexpr (L2_CACHE_W) return m5_core_ld_nc_128b(ptr);
        else return m5_ld_evict_first_128b(ptr, l2_pol);
    };

    auto issue_x = [&](uint32_t st, uint32_t ki) {
        const uint32_t k_base = ki * K_CTA;
        #pragma unroll
        for (uint32_t it = 0u; it < X_ITERS; ++it) {
            const uint32_t idx = tid + it * THREADS;
            if (idx < TOTAL_XU4) {
                const uint32_t c4    = idx & 3u;
                const uint32_t wk_ld = (WARPS_K == 1) ? 0u : ((idx >> 2) % (uint32_t)WARPS_K);
                const uint32_t tok   = (WARPS_K == 1) ? (idx >> 2) : ((idx >> 2) / (uint32_t)WARPS_K);
                const uint32_t gt    = t0 + tok;
                const bool     vx    = (gt < T);
                const uint32_t k_col = k_base + wk_ld * 32u + (c4 << 3);
                cp_async_ca_16(&sm.s_x[st][wk_ld][tok][m5_core_swiz_x32(tok, c4)],
                               vx ? (X + (uint64_t)gt * cols + k_col) : X,
                               vx ? 16 : 0);
            }
        }
        cp_async_commit();
    };

    const uint32_t ldm_tok_x2  = lane & 7u;
    const uint32_t ldm_tok_x4  = (lane & 7u) + ((lane >> 4) * 8u);
    const uint32_t ldm_c4_half = (lane >> 3) & 1u;

    uint4 w0_cur = make_uint4(0u, 0u, 0u, 0u);
    uint4 w1_cur = make_uint4(0u, 0u, 0u, 0u);

    if (n_k > 0u) {
        if (valid0) w0_cur = ld_w128(w0_row);
        if (valid1) w1_cur = ld_w128(w1_row);
    }
    m5_pdl_wait_fenced((uint32_t)(cols == 0xFFFFFFFFu));
    if (n_k > 0u) {
        issue_x(0u, 0u);
    }

    for (uint32_t ki = 0u; ki < n_k; ++ki) {
        const uint32_t st = ki & 1u;
        cp_async_wait_all();
        __syncthreads();
        if (ki + 1u < n_k) {
            issue_x(st ^ 1u, ki + 1u);
        }

        uint32_t a0_0 = w0_cur.x, a2_0 = w0_cur.y, a0_1 = w0_cur.z, a2_1 = w0_cur.w;
        uint32_t a1_0 = w1_cur.x, a3_0 = w1_cur.y, a1_1 = w1_cur.z, a3_1 = w1_cur.w;
        m5_core_transpose_4x4_lanes(a0_0, a2_0, a0_1, a2_1, t);
        m5_core_transpose_4x4_lanes(a1_0, a3_0, a1_1, a3_1, t);

        if (ki + 1u < n_k) {
            const uint32_t k_off_next = (ki + 1u) * K_CTA;
            if (valid0) w0_cur = ld_w128(w0_row + k_off_next);
            if (valid1) w1_cur = ld_w128(w1_row + k_off_next);
        }

        #pragma unroll
        for (uint32_t ks = 0u; ks < 2u; ++ks) {
            const uint32_t a0 = (ks == 0u) ? a0_0 : a0_1;
            const uint32_t a1 = (ks == 0u) ? a1_0 : a1_1;
            const uint32_t a2 = (ks == 0u) ? a2_0 : a2_1;
            const uint32_t a3 = (ks == 0u) ? a3_0 : a3_1;
            const uint32_t c4_x = ks * 2u + ldm_c4_half;

            if constexpr (N_TILE == 8) {
                uint32_t b0, b1;
                m5_core_ldmatrix_x2(b0, b1, &sm.s_x[st][wk][ldm_tok_x2][m5_core_swiz_x32(ldm_tok_x2, c4_x)]);
                mma_m16n8k16_bf16_f32(d0[0], d1[0], d2[0], d3[0], a0, a1, a2, a3, b0, b1);
            } else if constexpr (N_TILE == 16) {
                uint32_t b0_0, b1_0, b0_1, b1_1;
                m5_core_ldmatrix_x4(b0_0, b1_0, b0_1, b1_1,
                                    &sm.s_x[st][wk][ldm_tok_x4][m5_core_swiz_x32(ldm_tok_x4, c4_x)]);
                mma_m16n8k16_bf16_f32(d0[0], d1[0], d2[0], d3[0], a0, a1, a2, a3, b0_0, b1_0);
                mma_m16n8k16_bf16_f32(d0[1], d1[1], d2[1], d3[1], a0, a1, a2, a3, b0_1, b1_1);
            } else {
                uint32_t b0, b1, b2, b3;
                m5_core_ldmatrix_x4(b0, b1, b2, b3,
                                    &sm.s_x[st][wk][ldm_tok_x4][m5_core_swiz_x32(ldm_tok_x4, c4_x)]);
                mma_m16n8k16_bf16_f32(d0[0], d1[0], d2[0], d3[0], a0, a1, a2, a3, b0, b1);
                mma_m16n8k16_bf16_f32(d0[1], d1[1], d2[1], d3[1], a0, a1, a2, a3, b2, b3);
                const uint32_t xrow1 = ldm_tok_x4 + 16u;
                m5_core_ldmatrix_x4(b0, b1, b2, b3,
                                    &sm.s_x[st][wk][xrow1][m5_core_swiz_x32(xrow1, c4_x)]);
                mma_m16n8k16_bf16_f32(d0[2], d1[2], d2[2], d3[2], a0, a1, a2, a3, b0, b1);
                mma_m16n8k16_bf16_f32(d0[3], d1[3], d2[3], d3[3], a0, a1, a2, a3, b2, b3);
            }
        }
    }

    __syncthreads();

    if constexpr (WARPS_K > 1) {
        if (wk > 0u) {
            #pragma unroll
            for (uint32_t in = 0u; in < N_SUB; ++in) {
                sm.s_red[wm][wk - 1u][in][lane] = make_float4(d0[in], d1[in], d2[in], d3[in]);
            }
        }
        __syncthreads();
        if (wk == 0u) {
            #pragma unroll
            for (uint32_t k = 0u; k < (uint32_t)(WARPS_K - 1); ++k) {
                #pragma unroll
                for (uint32_t in = 0u; in < N_SUB; ++in) {
                    const float4 r = sm.s_red[wm][k][in][lane];
                    d0[in] += r.x; d1[in] += r.y; d2[in] += r.z; d3[in] += r.w;
                }
            }
        }
        __syncthreads();
    }

    if constexpr (IS_LM_HEAD) {
        if (wk == 0u) {
            const uint32_t r0 = wm * 16u + g;
            const uint32_t r1 = r0 + 8u;
            #pragma unroll
            for (uint32_t in = 0u; in < N_SUB; ++in) {
                const uint32_t ta = in * 8u + t * 2u;
                const uint32_t tb = ta + 1u;
                sm.s_out_f32[ta][r0] = d0[in];
                sm.s_out_f32[ta][r1] = d2[in];
                sm.s_out_f32[tb][r0] = d1[in];
                sm.s_out_f32[tb][r1] = d3[in];
            }
        }
        __syncthreads();
        m5_pdl_launch_dependents();

        float* Y_f32 = reinterpret_cast<float*>(Y_raw);
        constexpr uint32_t M_VEC4    = M_TILE >> 2;
        constexpr uint32_t TOTAL_V4  = (uint32_t)N_TILE * M_VEC4;
        constexpr uint32_t OUT_ITERS = (TOTAL_V4 + THREADS - 1u) / THREADS;
        const bool vec_y = ((((uintptr_t)Y_raw) & 15u) == 0u) && ((rows & 3u) == 0u);
        #pragma unroll
        for (uint32_t it = 0u; it < OUT_ITERS; ++it) {
            const uint32_t idx = tid + it * THREADS;
            if (idx < TOTAL_V4) {
                const uint32_t tok = idx / M_VEC4;
                const uint32_t c4  = idx & (M_VEC4 - 1u);
                const uint32_t gt  = t0 + tok;
                const uint32_t gm  = bm0 + (c4 << 2);
                if (gt < T) {
                    if (vec_y && (gm + 4u <= rows)) {
                        *reinterpret_cast<float4*>(Y_f32 + (uint64_t)gt * rows + gm) =
                            *reinterpret_cast<const float4*>(&sm.s_out_f32[tok][c4 << 2]);
                    } else if (gm < rows) {
                        for (uint32_t j = 0u; j < 4u && gm + j < rows; ++j) {
                            Y_f32[(uint64_t)gt * rows + gm + j] = sm.s_out_f32[tok][(c4 << 2) + j];
                        }
                    }
                }
            }
        }
    } else {
        __nv_bfloat16* Y_bf16 = reinterpret_cast<__nv_bfloat16*>(Y_raw);
        constexpr uint32_t M_VEC8    = M_TILE >> 3;
        constexpr uint32_t TOTAL_V8  = (uint32_t)N_TILE * M_VEC8;
        constexpr uint32_t OUT_ITERS = (TOTAL_V8 + THREADS - 1u) / THREADS;
        const bool vec_y = ((((uintptr_t)Y_raw) & 15u) == 0u) && ((rows & 7u) == 0u);

        if constexpr (!FUSE_RELU2) {
            if (accumulate) {
                #pragma unroll
                for (uint32_t it = 0u; it < OUT_ITERS; ++it) {
                    const uint32_t idx = tid + it * THREADS;
                    if (idx < TOTAL_V8) {
                        const uint32_t tok = idx / M_VEC8;
                        const uint32_t c8  = idx & (M_VEC8 - 1u);
                        const uint32_t gt  = t0 + tok;
                        const uint32_t gm  = bm0 + (c8 << 3);
                        if (gt < T) {
                            if (vec_y && (gm + 8u <= rows)) {
                                *reinterpret_cast<uint4*>(&sm.s_out_bf16[tok][c8 << 3]) =
                                    *reinterpret_cast<const uint4*>(Y_bf16 + (uint64_t)gt * rows + gm);
                            } else if (gm < rows) {
                                for (uint32_t j = 0u; j < 8u && gm + j < rows; ++j) {
                                    sm.s_out_bf16[tok][(c8 << 3) + j] = Y_bf16[(uint64_t)gt * rows + gm + j];
                                }
                            }
                        }
                    }
                }
                __syncthreads();
            }
        }

        if (wk == 0u) {
            const uint32_t r0 = wm * 16u + g;
            const uint32_t r1 = r0 + 8u;
            #pragma unroll
            for (uint32_t in = 0u; in < N_SUB; ++in) {
                const uint32_t ta = in * 8u + t * 2u;
                const uint32_t tb = ta + 1u;
                float v0 = d0[in], v1 = d1[in], v2 = d2[in], v3 = d3[in];
                if constexpr (!FUSE_RELU2) {
                    if (accumulate) {
                        if (t0 + ta < T) {
                            if (valid0) v0 += __bfloat162float(sm.s_out_bf16[ta][r0]);
                            if (valid1) v2 += __bfloat162float(sm.s_out_bf16[ta][r1]);
                        }
                        if (t0 + tb < T) {
                            if (valid0) v1 += __bfloat162float(sm.s_out_bf16[tb][r0]);
                            if (valid1) v3 += __bfloat162float(sm.s_out_bf16[tb][r1]);
                        }
                    }
                }
                sm.s_out_bf16[ta][r0] = __float2bfloat16_rn(v0);
                sm.s_out_bf16[ta][r1] = __float2bfloat16_rn(v2);
                sm.s_out_bf16[tb][r0] = __float2bfloat16_rn(v1);
                sm.s_out_bf16[tb][r1] = __float2bfloat16_rn(v3);
            }
        }
        __syncthreads();
        m5_pdl_launch_dependents();

        const float inv_clamp = (FUSE_RELU2 && relu2_clamp > 0.0f) ? fast_rcp_f32(relu2_clamp) : 0.0f;
        #pragma unroll
        for (uint32_t it = 0u; it < OUT_ITERS; ++it) {
            const uint32_t idx = tid + it * THREADS;
            if (idx < TOTAL_V8) {
                const uint32_t tok = idx / M_VEC8;
                const uint32_t c8  = idx & (M_VEC8 - 1u);
                const uint32_t gt  = t0 + tok;
                const uint32_t gm  = bm0 + (c8 << 3);
                if (gt < T) {
                    if (vec_y && (gm + 8u <= rows)) {
                        uint4 v4 = *reinterpret_cast<const uint4*>(&sm.s_out_bf16[tok][c8 << 3]);
                        if constexpr (FUSE_RELU2) {
                            v4 = m5_bf16x8_clamped_relu2(v4, relu2_clamp, inv_clamp);
                        }
                        *reinterpret_cast<uint4*>(Y_bf16 + (uint64_t)gt * rows + gm) = v4;
                    } else if (gm < rows) {
                        for (uint32_t j = 0u; j < 8u && gm + j < rows; ++j) {
                            __nv_bfloat16 val = sm.s_out_bf16[tok][(c8 << 3) + j];
                            if constexpr (FUSE_RELU2) {
                                val = __float2bfloat16_rn(
                                    m5_dev_clamped_relu2_epilogue(__bfloat162float(val), relu2_clamp, inv_clamp));
                            }
                            Y_bf16[(uint64_t)gt * rows + gm + j] = val;
                        }
                    }
                }
            }
        }
    }
}

/* High-bandwidth 256-bit (1 full 128B cache line/row) W8A16 MXFP8 HMMA.16816 kernel:
 *   - Supports (WARPS_M, WARPS_K) in {(4,1) -> M_TILE=64, K_CTA=128; (2,2) -> M_TILE=32, K_CTA=256;
 *     (8,1) -> M_TILE=128, K_CTA=128 for lm_head (halves X L2 traffic!)}.
 *   - Half-tile W software pipelining: repacks w0b/w1b into p0/p1 freeing w0a..w1b, then issues next
 *     K-tile's 256-bit LDG + 32-bit coalesced scale load IN PARALLEL with 16 HMMA.16816 instructions!
 *   - On-the-fly UE8M0 decode + split ldmatrix.x4 -> REG<=96 (5 CTAs/SM for 4x1), STACK:0 LOCAL:0.
 *   - Caller guarantees: (cols % (WARPS_K * 128)) == 0, 32B-aligned W, 4B-aligned W_scale, 16B-aligned X. */
template <int N_TILE, int WARPS_M, int WARPS_K, bool IS_LM_HEAD, bool ST_EF = false, bool FUSE_RELU2 = false>
__global__ void __launch_bounds__(WARPS_M * WARPS_K * 32, ((WARPS_M * WARPS_K == 8) ? 2 : (WARPS_K == 2 ? (N_TILE == 32 ? 3 : 4) : 5)))
k_linear_mxfp8_hmma_k128(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ W_scale,
    void* __restrict__ Y_raw,
    uint32_t T, uint32_t rows, uint32_t cols,
    bool accumulate,
    float relu2_clamp = 0.0f)
{
    static_assert(N_TILE == 8 || N_TILE == 16 || N_TILE == 32, "N_TILE must be 8, 16, or 32");
    static_assert((WARPS_M == 4 && WARPS_K == 1) || (WARPS_M == 2 && WARPS_K == 2) ||
                  (WARPS_M == 8 && WARPS_K == 1) || (WARPS_M == 4 && WARPS_K == 2),
                  "k_linear_mxfp8_hmma_k128 supports (4,1), (2,2), (8,1), and (4,2)");

    constexpr uint32_t THREADS   = (uint32_t)(WARPS_M * WARPS_K * 32);
    constexpr uint32_t M_TILE    = (uint32_t)WARPS_M * 16u;
    constexpr uint32_t K_CTA     = (uint32_t)WARPS_K * 128u;
    constexpr uint32_t N_SUB     = (uint32_t)N_TILE / 8u;
    constexpr uint32_t TOTAL_XU4 = (uint32_t)WARPS_K * (uint32_t)N_TILE * 16u;
    constexpr uint32_t X_ITERS   = (TOTAL_XU4 + THREADS - 1u) / THREADS;

    const uint32_t bm0     = blockIdx.x * M_TILE;
    const uint32_t t0      = blockIdx.y * (uint32_t)N_TILE;
    const uint32_t tid     = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane    = tid & 31u;
    const uint32_t wm      = (WARPS_K == 1) ? warp_id : (warp_id >> 1);
    const uint32_t wk      = (WARPS_K == 1) ? 0u      : (warp_id & 1u);
    const uint32_t g       = lane >> 2;
    const uint32_t t       = lane & 3u;

    __shared__ union {
        alignas(16) uint4         s_x[2][WARPS_K][N_TILE][16];
        alignas(16) float4        s_red[WARPS_M][N_SUB][32];
        alignas(16) __nv_bfloat16 s_out_bf16[N_TILE][M_TILE + 8u];
        alignas(16) float         s_out_f32[N_TILE][M_TILE + 4u];
    } sm;

    float d0[N_SUB], d1[N_SUB], d2[N_SUB], d3[N_SUB];
    #pragma unroll
    for (uint32_t in = 0u; in < N_SUB; ++in) {
        d0[in] = 0.0f; d1[in] = 0.0f; d2[in] = 0.0f; d3[in] = 0.0f;
    }

    const uint64_t l2_pol   = l2_evict_first_policy();
    const uint32_t n_blocks = cols >> 5;
    const uint32_t n_k      = cols / K_CTA;

    const uint32_t gr0    = bm0 + wm * 16u + g;
    const uint32_t gr1    = gr0 + 8u;
    const bool     valid0 = (gr0 < rows);
    const bool     valid1 = (gr1 < rows);

    const uint8_t*  w0_row   = valid0 ? (W + (uint64_t)gr0 * cols + wk * 128u + (t << 5)) : W;
    const uint8_t*  w1_row   = valid1 ? (W + (uint64_t)gr1 * cols + wk * 128u + (t << 5)) : W;
    const uint32_t* s0_row32 = reinterpret_cast<const uint32_t*>(
                                   valid0 ? (W_scale + (uint64_t)gr0 * n_blocks + (wk << 2)) : W_scale);
    const uint32_t* s1_row32 = reinterpret_cast<const uint32_t*>(
                                   valid1 ? (W_scale + (uint64_t)gr1 * n_blocks + (wk << 2)) : W_scale);

    auto issue_x = [&](uint32_t st, uint32_t ki) {
        const uint32_t k_base = ki * K_CTA;
        #pragma unroll
        for (uint32_t it = 0u; it < X_ITERS; ++it) {
            const uint32_t idx = tid + it * THREADS;
            if (idx < TOTAL_XU4) {
                const uint32_t c16   = idx & 15u;
                const uint32_t wk_ld = (WARPS_K == 1) ? 0u : ((idx >> 4) & 1u);
                const uint32_t tok   = (WARPS_K == 1) ? (idx >> 4) : (idx >> 5);
                const uint32_t gt    = t0 + tok;
                const bool     vx    = (gt < T);
                cp_async_ca_16(&sm.s_x[st][wk_ld][tok][m5_core_swiz_x128(tok, c16)],
                               vx ? (X + (uint64_t)gt * cols + k_base + wk_ld * 128u + (c16 << 3)) : X,
                               vx ? 16 : 0);
            }
        }
        cp_async_commit();
    };

    const uint32_t ldm_tok_x2   = lane & 7u;
    const uint32_t ldm_tok_x4   = (lane & 7u) + ((lane >> 4) * 8u);
    const uint32_t ldm_c16_half = (lane >> 3) & 1u;

    auto run_mma_kslice = [&](uint32_t st, uint32_t ks, uint32_t p0_w, uint32_t p1_w,
                              uint32_t sc0, uint32_t sc1) {
        uint32_t a0, a1, a2, a3;
        m5_core_e4m3x4_scaled_to_bf16x2x2(p0_w, sc0, a0, a2);
        m5_core_e4m3x4_scaled_to_bf16x2x2(p1_w, sc1, a1, a3);

        const uint32_t c16_x = ks * 2u + ldm_c16_half;
        if constexpr (N_TILE == 8) {
            uint32_t b0, b1;
            m5_core_ldmatrix_x2(b0, b1, &sm.s_x[st][wk][ldm_tok_x2][m5_core_swiz_x128(ldm_tok_x2, c16_x)]);
            mma_m16n8k16_bf16_f32(d0[0], d1[0], d2[0], d3[0], a0, a1, a2, a3, b0, b1);
        } else if constexpr (N_TILE == 16) {
            uint32_t b0_0, b1_0, b0_1, b1_1;
            m5_core_ldmatrix_x4(b0_0, b1_0, b0_1, b1_1,
                                &sm.s_x[st][wk][ldm_tok_x4][m5_core_swiz_x128(ldm_tok_x4, c16_x)]);
            mma_m16n8k16_bf16_f32(d0[0], d1[0], d2[0], d3[0], a0, a1, a2, a3, b0_0, b1_0);
            mma_m16n8k16_bf16_f32(d0[1], d1[1], d2[1], d3[1], a0, a1, a2, a3, b0_1, b1_1);
        } else {
            uint32_t b0, b1, b2, b3;
            m5_core_ldmatrix_x4(b0, b1, b2, b3,
                                &sm.s_x[st][wk][ldm_tok_x4][m5_core_swiz_x128(ldm_tok_x4, c16_x)]);
            mma_m16n8k16_bf16_f32(d0[0], d1[0], d2[0], d3[0], a0, a1, a2, a3, b0, b1);
            mma_m16n8k16_bf16_f32(d0[1], d1[1], d2[1], d3[1], a0, a1, a2, a3, b2, b3);
            const uint32_t xrow1 = ldm_tok_x4 + 16u;
            m5_core_ldmatrix_x4(b0, b1, b2, b3,
                                &sm.s_x[st][wk][xrow1][m5_core_swiz_x128(xrow1, c16_x)]);
            mma_m16n8k16_bf16_f32(d0[2], d1[2], d2[2], d3[2], a0, a1, a2, a3, b0, b1);
            mma_m16n8k16_bf16_f32(d0[3], d1[3], d2[3], d3[3], a0, a1, a2, a3, b2, b3);
        }
    };

    uint4 w0a = make_uint4(0u, 0u, 0u, 0u), w0b = make_uint4(0u, 0u, 0u, 0u);
    uint4 w1a = make_uint4(0u, 0u, 0u, 0u), w1b = make_uint4(0u, 0u, 0u, 0u);
    uint32_t s0_pack = 0u, s1_pack = 0u;

    if (n_k > 0u) {
        if (valid0) {
            m5_ld_evict_first_256b(w0_row, l2_pol, w0a, w0b);
            s0_pack = s0_row32[0];
        }
        if (valid1) {
            m5_ld_evict_first_256b(w1_row, l2_pol, w1a, w1b);
            s1_pack = s1_row32[0];
        }
    }
    m5_pdl_wait_fenced((uint32_t)(cols == 0xFFFFFFFFu));
    if (n_k > 0u) {
        issue_x(0u, 0u);
    }

    for (uint32_t ki = 0u; ki < n_k; ++ki) {
        const uint32_t st = ki & 1u;
        cp_async_wait_all();
        __syncthreads();
        if (ki + 1u < n_k) {
            issue_x(st ^ 1u, ki + 1u);
        }

        const uint32_t s0_cur = s0_pack;
        const uint32_t s1_cur = s1_pack;

        /* First half: even 16B slices (ks = 0, 2, 4, 6) */
        {
            uint32_t p0[4], p1[4];
            m5_core_repack_mxfp8_u4_to_4ks(w0a, t, p0[0], p0[1], p0[2], p0[3]);
            m5_core_repack_mxfp8_u4_to_4ks(w1a, t, p1[0], p1[1], p1[2], p1[3]);
            run_mma_kslice(st, 0u, p0[0], p1[0], m5_core_ue8m0_to_bf16x2((uint8_t)(s0_cur & 0xFFu)),
                           m5_core_ue8m0_to_bf16x2((uint8_t)(s1_cur & 0xFFu)));
            run_mma_kslice(st, 2u, p0[1], p1[1], m5_core_ue8m0_to_bf16x2((uint8_t)((s0_cur >> 8) & 0xFFu)),
                           m5_core_ue8m0_to_bf16x2((uint8_t)((s1_cur >> 8) & 0xFFu)));
            run_mma_kslice(st, 4u, p0[2], p1[2], m5_core_ue8m0_to_bf16x2((uint8_t)((s0_cur >> 16) & 0xFFu)),
                           m5_core_ue8m0_to_bf16x2((uint8_t)((s1_cur >> 16) & 0xFFu)));
            run_mma_kslice(st, 6u, p0[3], p1[3], m5_core_ue8m0_to_bf16x2((uint8_t)(s0_cur >> 24)),
                           m5_core_ue8m0_to_bf16x2((uint8_t)(s1_cur >> 24)));
        }

        /* Repack second half into p0/p1 freeing w0a..w1b, then pipeline next K-tile's 256-bit W loads! */
        uint32_t p0[4], p1[4];
        m5_core_repack_mxfp8_u4_to_4ks(w0b, t, p0[0], p0[1], p0[2], p0[3]);
        m5_core_repack_mxfp8_u4_to_4ks(w1b, t, p1[0], p1[1], p1[2], p1[3]);

        if (ki + 1u < n_k) {
            const uint32_t k_off_next = (ki + 1u) * K_CTA;
            const uint32_t s_off_next = (ki + 1u) * (uint32_t)WARPS_K;
            if (valid0) {
                m5_ld_evict_first_256b(w0_row + k_off_next, l2_pol, w0a, w0b);
                s0_pack = s0_row32[s_off_next];
            }
            if (valid1) {
                m5_ld_evict_first_256b(w1_row + k_off_next, l2_pol, w1a, w1b);
                s1_pack = s1_row32[s_off_next];
            }
        }

        /* Second half: odd 16B slices (ks = 1, 3, 5, 7) overlapping next W DRAM loads! */
        run_mma_kslice(st, 1u, p0[0], p1[0], m5_core_ue8m0_to_bf16x2((uint8_t)(s0_cur & 0xFFu)),
                       m5_core_ue8m0_to_bf16x2((uint8_t)(s1_cur & 0xFFu)));
        run_mma_kslice(st, 3u, p0[1], p1[1], m5_core_ue8m0_to_bf16x2((uint8_t)((s0_cur >> 8) & 0xFFu)),
                       m5_core_ue8m0_to_bf16x2((uint8_t)((s1_cur >> 8) & 0xFFu)));
        run_mma_kslice(st, 5u, p0[2], p1[2], m5_core_ue8m0_to_bf16x2((uint8_t)((s0_cur >> 16) & 0xFFu)),
                       m5_core_ue8m0_to_bf16x2((uint8_t)((s1_cur >> 16) & 0xFFu)));
        run_mma_kslice(st, 7u, p0[3], p1[3], m5_core_ue8m0_to_bf16x2((uint8_t)(s0_cur >> 24)),
                       m5_core_ue8m0_to_bf16x2((uint8_t)(s1_cur >> 24)));
    }

    __syncthreads();

    if constexpr (WARPS_K == 2) {
        if (wk == 1u) {
            #pragma unroll
            for (uint32_t in = 0u; in < N_SUB; ++in) {
                sm.s_red[wm][in][lane] = make_float4(d0[in], d1[in], d2[in], d3[in]);
            }
        }
        __syncthreads();
        if (wk == 0u) {
            #pragma unroll
            for (uint32_t in = 0u; in < N_SUB; ++in) {
                const float4 r = sm.s_red[wm][in][lane];
                d0[in] += r.x; d1[in] += r.y; d2[in] += r.z; d3[in] += r.w;
            }
        }
        __syncthreads();
    }

    if constexpr (IS_LM_HEAD) {
        if (wk == 0u) {
            const uint32_t r0 = wm * 16u + g;
            const uint32_t r1 = r0 + 8u;
            #pragma unroll
            for (uint32_t in = 0u; in < N_SUB; ++in) {
                const uint32_t ta = in * 8u + t * 2u;
                const uint32_t tb = ta + 1u;
                sm.s_out_f32[ta][r0] = d0[in];
                sm.s_out_f32[ta][r1] = d2[in];
                sm.s_out_f32[tb][r0] = d1[in];
                sm.s_out_f32[tb][r1] = d3[in];
            }
        }
        __syncthreads();
        m5_pdl_launch_dependents();

        float* Y_f32 = reinterpret_cast<float*>(Y_raw);
        constexpr uint32_t M_VEC4    = M_TILE >> 2;
        constexpr uint32_t TOTAL_V4  = (uint32_t)N_TILE * M_VEC4;
        constexpr uint32_t OUT_ITERS = (TOTAL_V4 + THREADS - 1u) / THREADS;
        const bool vec_y = ((((uintptr_t)Y_raw) & 15u) == 0u) && ((rows & 3u) == 0u);
        #pragma unroll
        for (uint32_t it = 0u; it < OUT_ITERS; ++it) {
            const uint32_t idx = tid + it * THREADS;
            if (idx < TOTAL_V4) {
                const uint32_t tok = idx / M_VEC4;
                const uint32_t c4  = idx & (M_VEC4 - 1u);
                const uint32_t gt  = t0 + tok;
                const uint32_t gm  = bm0 + (c4 << 2);
                if (gt < T) {
                    if (vec_y && (gm + 4u <= rows)) {
                        const uint4 v = *reinterpret_cast<const uint4*>(&sm.s_out_f32[tok][c4 << 2]);
                        if constexpr (ST_EF) {
                            m5_core_st_ef_128b(Y_f32 + (uint64_t)gt * rows + gm, l2_pol, v);
                        } else {
                            *reinterpret_cast<uint4*>(Y_f32 + (uint64_t)gt * rows + gm) = v;
                        }
                    } else if (gm < rows) {
                        for (uint32_t j = 0u; j < 4u && gm + j < rows; ++j) {
                            Y_f32[(uint64_t)gt * rows + gm + j] = sm.s_out_f32[tok][(c4 << 2) + j];
                        }
                    }
                }
            }
        }
    } else {
        __nv_bfloat16* Y_bf16 = reinterpret_cast<__nv_bfloat16*>(Y_raw);
        constexpr uint32_t M_VEC8    = M_TILE >> 3;
        constexpr uint32_t TOTAL_V8  = (uint32_t)N_TILE * M_VEC8;
        constexpr uint32_t OUT_ITERS = (TOTAL_V8 + THREADS - 1u) / THREADS;
        const bool vec_y = ((((uintptr_t)Y_raw) & 15u) == 0u) && ((rows & 7u) == 0u);

        if constexpr (!FUSE_RELU2) {
            if (accumulate) {
                #pragma unroll
                for (uint32_t it = 0u; it < OUT_ITERS; ++it) {
                    const uint32_t idx = tid + it * THREADS;
                    if (idx < TOTAL_V8) {
                        const uint32_t tok = idx / M_VEC8;
                        const uint32_t c8  = idx & (M_VEC8 - 1u);
                        const uint32_t gt  = t0 + tok;
                        const uint32_t gm  = bm0 + (c8 << 3);
                        if (gt < T) {
                            if (vec_y && (gm + 8u <= rows)) {
                                *reinterpret_cast<uint4*>(&sm.s_out_bf16[tok][c8 << 3]) =
                                    *reinterpret_cast<const uint4*>(Y_bf16 + (uint64_t)gt * rows + gm);
                            } else if (gm < rows) {
                                for (uint32_t j = 0u; j < 8u && gm + j < rows; ++j) {
                                    sm.s_out_bf16[tok][(c8 << 3) + j] = Y_bf16[(uint64_t)gt * rows + gm + j];
                                }
                            }
                        }
                    }
                }
                __syncthreads();
            }
        }

        if (wk == 0u) {
            const uint32_t r0 = wm * 16u + g;
            const uint32_t r1 = r0 + 8u;
            #pragma unroll
            for (uint32_t in = 0u; in < N_SUB; ++in) {
                const uint32_t ta = in * 8u + t * 2u;
                const uint32_t tb = ta + 1u;
                float v0 = d0[in], v1 = d1[in], v2 = d2[in], v3 = d3[in];
                if constexpr (!FUSE_RELU2) {
                    if (accumulate) {
                        if (t0 + ta < T) {
                            if (valid0) v0 += __bfloat162float(sm.s_out_bf16[ta][r0]);
                            if (valid1) v2 += __bfloat162float(sm.s_out_bf16[ta][r1]);
                        }
                        if (t0 + tb < T) {
                            if (valid0) v1 += __bfloat162float(sm.s_out_bf16[tb][r0]);
                            if (valid1) v3 += __bfloat162float(sm.s_out_bf16[tb][r1]);
                        }
                    }
                }
                sm.s_out_bf16[ta][r0] = __float2bfloat16_rn(v0);
                sm.s_out_bf16[ta][r1] = __float2bfloat16_rn(v2);
                sm.s_out_bf16[tb][r0] = __float2bfloat16_rn(v1);
                sm.s_out_bf16[tb][r1] = __float2bfloat16_rn(v3);
            }
        }
        __syncthreads();
        m5_pdl_launch_dependents();

        const float inv_clamp = (FUSE_RELU2 && relu2_clamp > 0.0f) ? fast_rcp_f32(relu2_clamp) : 0.0f;
        #pragma unroll
        for (uint32_t it = 0u; it < OUT_ITERS; ++it) {
            const uint32_t idx = tid + it * THREADS;
            if (idx < TOTAL_V8) {
                const uint32_t tok = idx / M_VEC8;
                const uint32_t c8  = idx & (M_VEC8 - 1u);
                const uint32_t gt  = t0 + tok;
                const uint32_t gm  = bm0 + (c8 << 3);
                if (gt < T) {
                    if (vec_y && (gm + 8u <= rows)) {
                        uint4 v4 = *reinterpret_cast<const uint4*>(&sm.s_out_bf16[tok][c8 << 3]);
                        if constexpr (FUSE_RELU2) {
                            v4 = m5_bf16x8_clamped_relu2(v4, relu2_clamp, inv_clamp);
                        }
                        *reinterpret_cast<uint4*>(Y_bf16 + (uint64_t)gt * rows + gm) = v4;
                    } else if (gm < rows) {
                        for (uint32_t j = 0u; j < 8u && gm + j < rows; ++j) {
                            __nv_bfloat16 val = sm.s_out_bf16[tok][(c8 << 3) + j];
                            if constexpr (FUSE_RELU2) {
                                val = __float2bfloat16_rn(
                                    m5_dev_clamped_relu2_epilogue(__bfloat162float(val), relu2_clamp, inv_clamp));
                            }
                            Y_bf16[(uint64_t)gt * rows + gm + j] = val;
                        }
                    }
                }
            }
        }
    }
}

template <bool IS_LM_HEAD, bool FUSE_RELU2 = false>
inline void launch_mxfp8_hmma_batched(
    const __nv_bfloat16* X,
    const uint8_t* W,
    const uint8_t* W_scale,
    void* Y_raw,
    uint32_t T, uint32_t rows, uint32_t cols,
    bool accumulate,
    cudaStream_t stream,
    float relu2_clamp = 0.0f)
{
    dim3 block(128u);
    const bool aligned_k128 = ((cols & 127u) == 0u) && ((((uintptr_t)W) & 31u) == 0u)
                           && ((((uintptr_t)W_scale) & 3u) == 0u);
    if constexpr (!IS_LM_HEAD) {
        /* Tiny-M MXFP8 projections (e.g. k_proj/v_proj 256x3072 = 0.81 MB):
         * M_TILE=16, WARPS_K=4 + N_TILE=8 (gy=(T+7)/8) with L2-cached W saturates all 48 SMs (64 CTAs vs 8 CTAs!). */
        if (rows <= 512u && ((cols & 255u) == 0u)) {
            const uint32_t gx = (rows + 15u) / 16u;
            if (rows <= 256u || T <= 8u) {
                const uint32_t gy = (T + 7u) / 8u;
                m5_launch_pdl(k_linear_mxfp8_hmma<8, 1, 4, false, true, FUSE_RELU2>, dim3(gx, gy), block, 0, stream,
                    X, W, W_scale, Y_raw, T, rows, cols, accumulate, relu2_clamp);
            } else {
                const uint32_t gy = (T + 15u) / 16u;
                m5_launch_pdl(k_linear_mxfp8_hmma<16, 1, 4, false, true, FUSE_RELU2>, dim3(gx, gy), block, 0, stream,
                    X, W, W_scale, Y_raw, T, rows, cols, accumulate, relu2_clamp);
            }
            return;
        }
        /* Medium-M MXFP8 projections (e.g. shared_up 4096x3072, q_proj 4096x3072, shared_down 3072x4096,
         * o_proj 3072x4096, gdp_out 3072x1536): 256-bit (2,2) K_CTA=256 avoids wave quantization at M=4096
         * and boosts shared_down T=16 by +20%! Allowed for IS_LM_HEAD=true too (LM head has rows >> 4608). */
    }
    if (rows <= 4608u && aligned_k128 && ((cols & 255u) == 0u) && (rows >= 3072u && cols >= 1536u)) {
        const uint32_t gx = (rows + 31u) / 32u;
        if (T <= 8u) {
            m5_launch_pdl(k_linear_mxfp8_hmma_k128<8, 2, 2, IS_LM_HEAD, false, FUSE_RELU2>, dim3(gx, 1u), block, 0, stream,
                X, W, W_scale, Y_raw, T, rows, cols, accumulate, relu2_clamp);
        } else if (T <= 16u) {
            m5_launch_pdl(k_linear_mxfp8_hmma_k128<16, 2, 2, IS_LM_HEAD, false, FUSE_RELU2>, dim3(gx, 1u), block, 0, stream,
                X, W, W_scale, Y_raw, T, rows, cols, accumulate, relu2_clamp);
        } else {
            const uint32_t gy = (T + 31u) / 32u;
            m5_launch_pdl(k_linear_mxfp8_hmma_k128<32, 2, 2, IS_LM_HEAD, false, FUSE_RELU2>, dim3(gx, gy), block, 0, stream,
                X, W, W_scale, Y_raw, T, rows, cols, accumulate, relu2_clamp);
        }
        return;
    }
    if constexpr (!IS_LM_HEAD) {
        if (rows < 4096u && ((cols & 127u) == 0u)) {
            const uint32_t gx = (rows + 31u) / 32u;
            if (T <= 8u) {
                m5_launch_pdl(k_linear_mxfp8_hmma<8, 2, 2, false, false, FUSE_RELU2>, dim3(gx, 1u), block, 0, stream,
                    X, W, W_scale, Y_raw, T, rows, cols, accumulate, relu2_clamp);
            } else if (T <= 16u) {
                m5_launch_pdl(k_linear_mxfp8_hmma<16, 2, 2, false, false, FUSE_RELU2>, dim3(gx, 1u), block, 0, stream,
                    X, W, W_scale, Y_raw, T, rows, cols, accumulate, relu2_clamp);
            } else {
                const uint32_t gy = (T + 31u) / 32u;
                m5_launch_pdl(k_linear_mxfp8_hmma<32, 2, 2, false, false, FUSE_RELU2>, dim3(gx, gy), block, 0, stream,
                    X, W, W_scale, Y_raw, T, rows, cols, accumulate, relu2_clamp);
            }
            return;
        }
    }
    if (aligned_k128) {
        if constexpr (IS_LM_HEAD) {
            if (T > 16u && rows >= 32768u && ((cols & 255u) == 0u)) {
                const uint32_t gx4 = (rows + 63u) / 64u;
                const uint32_t gy  = (T + 31u) / 32u;
                m5_launch_pdl(k_linear_mxfp8_hmma_k128<32, 4, 2, true, true, false>, dim3(gx4, gy), dim3(256u), 0, stream,
                    X, W, W_scale, Y_raw, T, rows, cols, accumulate, 0.0f);
                return;
            }
            if (T > 8u && T <= 16u && rows >= 32768u) {
                const uint32_t gx4 = (rows + 63u) / 64u;
                m5_launch_pdl(k_linear_mxfp8_hmma_k128<16, 4, 1, true, true, false>, dim3(gx4, 1u), block, 0, stream,
                    X, W, W_scale, Y_raw, T, rows, cols, accumulate, 0.0f);
                return;
            }
        }
        const uint32_t gx = (rows + 63u) / 64u;
        if (T <= 8u) {
            m5_launch_pdl(k_linear_mxfp8_hmma_k128<8, 4, 1, IS_LM_HEAD, false, FUSE_RELU2>, dim3(gx, 1u), block, 0, stream,
                X, W, W_scale, Y_raw, T, rows, cols, accumulate, relu2_clamp);
        } else if (T <= 16u) {
            m5_launch_pdl(k_linear_mxfp8_hmma_k128<16, 4, 1, IS_LM_HEAD, false, FUSE_RELU2>, dim3(gx, 1u), block, 0, stream,
                X, W, W_scale, Y_raw, T, rows, cols, accumulate, relu2_clamp);
        } else {
            const uint32_t gy = (T + 31u) / 32u;
            m5_launch_pdl(k_linear_mxfp8_hmma_k128<32, 4, 1, IS_LM_HEAD, false, FUSE_RELU2>, dim3(gx, gy), block, 0, stream,
                X, W, W_scale, Y_raw, T, rows, cols, accumulate, relu2_clamp);
        }
    } else {
        const uint32_t gx = (rows + 63u) / 64u;
        if (T <= 8u) {
            m5_launch_pdl(k_linear_mxfp8_hmma<8, 4, 1, IS_LM_HEAD, false, FUSE_RELU2>, dim3(gx, 1u), block, 0, stream,
                X, W, W_scale, Y_raw, T, rows, cols, accumulate, relu2_clamp);
        } else if (T <= 16u) {
            m5_launch_pdl(k_linear_mxfp8_hmma<16, 4, 1, IS_LM_HEAD, false, FUSE_RELU2>, dim3(gx, 1u), block, 0, stream,
                X, W, W_scale, Y_raw, T, rows, cols, accumulate, relu2_clamp);
        } else {
            const uint32_t gy = (T + 31u) / 32u;
            m5_launch_pdl(k_linear_mxfp8_hmma<32, 4, 1, IS_LM_HEAD, false, FUSE_RELU2>, dim3(gx, gy), block, 0, stream,
                X, W, W_scale, Y_raw, T, rows, cols, accumulate, relu2_clamp);
        }
    }
}

/* High-bandwidth 256-bit (1 full 128B cache line/row) BF16 HMMA.16816 kernel (K_WARP=64, 4 k-slices/tile):
 *   - Supports (WARPS_M, WARPS_K) in {(1,4) -> M_TILE=16, K_CTA=256 for fc1_latent 768x3072;
 *     (2,2) -> M_TILE=32, K_CTA=128 for fc2_latent 3072x768; (4,1) -> M_TILE=64, K_CTA=64}.
 *   - Zero PRMTs: 4x4 lane transpose on w0a/w0b directly feeds all 4 k-slices (ks = 0..3).
 *   - Half-tile W software pipelining overlaps next 256-bit W DRAM load with ks = 2, 3 HMMA instructions.
 *   - Caller guarantees: (cols % (WARPS_K * 64)) == 0, 32B-aligned W, 16B-aligned X. */
template <int N_TILE, int WARPS_M, int WARPS_K, bool IS_LM_HEAD, bool L2_CACHE_W = false, bool FUSE_RELU2 = false>
__global__ void __launch_bounds__(WARPS_M * WARPS_K * 32, (WARPS_K == 4 && N_TILE == 32 ? 3 : 4))
k_linear_bf16_hmma_k64(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    void* __restrict__ Y_raw,
    uint32_t T, uint32_t rows, uint32_t cols,
    bool accumulate,
    float relu2_clamp = 0.0f)
{
    static_assert(WARPS_M * WARPS_K == 4, "k_linear_bf16_hmma_k64 uses 4 warps (128 threads)");
    static_assert(N_TILE == 8 || N_TILE == 16 || N_TILE == 32, "N_TILE must be 8, 16, or 32");

    constexpr uint32_t THREADS   = 128u;
    constexpr uint32_t M_TILE    = (uint32_t)WARPS_M * 16u;
    constexpr uint32_t K_CTA     = (uint32_t)WARPS_K * 64u;
    constexpr uint32_t N_SUB     = (uint32_t)N_TILE / 8u;
    constexpr uint32_t TOTAL_XU4 = (uint32_t)WARPS_K * (uint32_t)N_TILE * 8u;
    constexpr uint32_t X_ITERS   = (TOTAL_XU4 + THREADS - 1u) / THREADS;

    const uint32_t bm0     = blockIdx.x * M_TILE;
    const uint32_t t0      = blockIdx.y * (uint32_t)N_TILE;
    const uint32_t tid     = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane    = tid & 31u;
    const uint32_t wm      = (WARPS_K == 1) ? warp_id : (warp_id / (uint32_t)WARPS_K);
    const uint32_t wk      = (WARPS_K == 1) ? 0u      : (warp_id % (uint32_t)WARPS_K);
    const uint32_t g       = lane >> 2;
    const uint32_t t       = lane & 3u;

    __shared__ union {
        alignas(16) uint4         s_x[2][WARPS_K][N_TILE][8];
        alignas(16) float4        s_red[WARPS_M][WARPS_K > 1 ? WARPS_K - 1 : 1][N_SUB][32];
        alignas(16) __nv_bfloat16 s_out_bf16[N_TILE][M_TILE + 8u];
        alignas(16) float         s_out_f32[N_TILE][M_TILE + 4u];
    } sm;

    float d0[N_SUB], d1[N_SUB], d2[N_SUB], d3[N_SUB];
    #pragma unroll
    for (uint32_t in = 0u; in < N_SUB; ++in) {
        d0[in] = 0.0f; d1[in] = 0.0f; d2[in] = 0.0f; d3[in] = 0.0f;
    }

    const uint64_t l2_pol = l2_evict_first_policy();
    const uint32_t n_k    = cols / K_CTA;

    const uint32_t gr0    = bm0 + wm * 16u + g;
    const uint32_t gr1    = gr0 + 8u;
    const bool     valid0 = (gr0 < rows);
    const bool     valid1 = (gr1 < rows);

    const __nv_bfloat16* w0_row = valid0 ? (W + (uint64_t)gr0 * cols + wk * 64u + (t << 4)) : W;
    const __nv_bfloat16* w1_row = valid1 ? (W + (uint64_t)gr1 * cols + wk * 64u + (t << 4)) : W;

    auto ld_w256 = [&](const void* ptr, uint4& lo, uint4& hi) {
        if constexpr (L2_CACHE_W) m5_core_ld_nc_256b(ptr, lo, hi);
        else m5_ld_evict_first_256b(ptr, l2_pol, lo, hi);
    };

    auto issue_x = [&](uint32_t st, uint32_t ki) {
        const uint32_t k_base = ki * K_CTA;
        #pragma unroll
        for (uint32_t it = 0u; it < X_ITERS; ++it) {
            const uint32_t idx = tid + it * THREADS;
            if (idx < TOTAL_XU4) {
                const uint32_t c8    = idx & 7u;
                const uint32_t wk_ld = (WARPS_K == 1) ? 0u : ((idx >> 3) & ((uint32_t)WARPS_K - 1u));
                const uint32_t tok   = (WARPS_K == 1) ? (idx >> 3) : ((WARPS_K == 2) ? (idx >> 4) : (idx >> 5));
                const uint32_t gt    = t0 + tok;
                const bool     vx    = (gt < T);
                cp_async_ca_16(&sm.s_x[st][wk_ld][tok][m5_core_swiz_x64(tok, c8)],
                               vx ? (X + (uint64_t)gt * cols + k_base + wk_ld * 64u + (c8 << 3)) : X,
                               vx ? 16 : 0);
            }
        }
        cp_async_commit();
    };

    const uint32_t ldm_tok_x2  = lane & 7u;
    const uint32_t ldm_tok_x4  = (lane & 7u) + ((lane >> 4) * 8u);
    const uint32_t ldm_c8_half = (lane >> 3) & 1u;

    auto run_mma_kslice = [&](uint32_t st, uint32_t ks, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3) {
        const uint32_t c8_x = ks * 2u + ldm_c8_half;
        if constexpr (N_TILE == 8) {
            uint32_t b0, b1;
            m5_core_ldmatrix_x2(b0, b1, &sm.s_x[st][wk][ldm_tok_x2][m5_core_swiz_x64(ldm_tok_x2, c8_x)]);
            mma_m16n8k16_bf16_f32(d0[0], d1[0], d2[0], d3[0], a0, a1, a2, a3, b0, b1);
        } else if constexpr (N_TILE == 16) {
            uint32_t b0_0, b1_0, b0_1, b1_1;
            m5_core_ldmatrix_x4(b0_0, b1_0, b0_1, b1_1,
                                &sm.s_x[st][wk][ldm_tok_x4][m5_core_swiz_x64(ldm_tok_x4, c8_x)]);
            mma_m16n8k16_bf16_f32(d0[0], d1[0], d2[0], d3[0], a0, a1, a2, a3, b0_0, b1_0);
            mma_m16n8k16_bf16_f32(d0[1], d1[1], d2[1], d3[1], a0, a1, a2, a3, b0_1, b1_1);
        } else {
            uint32_t b0, b1, b2, b3;
            m5_core_ldmatrix_x4(b0, b1, b2, b3,
                                &sm.s_x[st][wk][ldm_tok_x4][m5_core_swiz_x64(ldm_tok_x4, c8_x)]);
            mma_m16n8k16_bf16_f32(d0[0], d1[0], d2[0], d3[0], a0, a1, a2, a3, b0, b1);
            mma_m16n8k16_bf16_f32(d0[1], d1[1], d2[1], d3[1], a0, a1, a2, a3, b2, b3);
            const uint32_t xrow1 = ldm_tok_x4 + 16u;
            m5_core_ldmatrix_x4(b0, b1, b2, b3,
                                &sm.s_x[st][wk][xrow1][m5_core_swiz_x64(xrow1, c8_x)]);
            mma_m16n8k16_bf16_f32(d0[2], d1[2], d2[2], d3[2], a0, a1, a2, a3, b0, b1);
            mma_m16n8k16_bf16_f32(d0[3], d1[3], d2[3], d3[3], a0, a1, a2, a3, b2, b3);
        }
    };

    uint4 w0a = make_uint4(0u, 0u, 0u, 0u), w0b = make_uint4(0u, 0u, 0u, 0u);
    uint4 w1a = make_uint4(0u, 0u, 0u, 0u), w1b = make_uint4(0u, 0u, 0u, 0u);

    if (n_k > 0u) {
        if (valid0) ld_w256(w0_row, w0a, w0b);
        if (valid1) ld_w256(w1_row, w1a, w1b);
    }
    m5_pdl_wait_fenced((uint32_t)(cols == 0xFFFFFFFFu));
    if (n_k > 0u) {
        issue_x(0u, 0u);
    }

    for (uint32_t ki = 0u; ki < n_k; ++ki) {
        const uint32_t st = ki & 1u;
        cp_async_wait_all();
        __syncthreads();
        if (ki + 1u < n_k) {
            issue_x(st ^ 1u, ki + 1u);
        }

        m5_core_transpose_4x4_lanes(w0a.x, w0a.y, w0a.z, w0a.w, t);
        m5_core_transpose_4x4_lanes(w0b.x, w0b.y, w0b.z, w0b.w, t);
        m5_core_transpose_4x4_lanes(w1a.x, w1a.y, w1a.z, w1a.w, t);
        m5_core_transpose_4x4_lanes(w1b.x, w1b.y, w1b.z, w1b.w, t);

        run_mma_kslice(st, 0u, w0a.x, w1a.x, w0b.x, w1b.x);
        run_mma_kslice(st, 1u, w0a.y, w1a.y, w0b.y, w1b.y);

        const uint32_t r0_2 = w0a.z, r1_2 = w1a.z, r2_2 = w0b.z, r3_2 = w1b.z;
        const uint32_t r0_3 = w0a.w, r1_3 = w1a.w, r2_3 = w0b.w, r3_3 = w1b.w;

        if (ki + 1u < n_k) {
            const uint32_t k_off_next = (ki + 1u) * K_CTA;
            if (valid0) ld_w256(w0_row + k_off_next, w0a, w0b);
            if (valid1) ld_w256(w1_row + k_off_next, w1a, w1b);
        }

        run_mma_kslice(st, 2u, r0_2, r1_2, r2_2, r3_2);
        run_mma_kslice(st, 3u, r0_3, r1_3, r2_3, r3_3);
    }

    __syncthreads();

    if constexpr (WARPS_K > 1) {
        if (wk > 0u) {
            #pragma unroll
            for (uint32_t in = 0u; in < N_SUB; ++in) {
                sm.s_red[wm][wk - 1u][in][lane] = make_float4(d0[in], d1[in], d2[in], d3[in]);
            }
        }
        __syncthreads();
        if (wk == 0u) {
            #pragma unroll
            for (uint32_t k = 0u; k < (uint32_t)(WARPS_K - 1); ++k) {
                #pragma unroll
                for (uint32_t in = 0u; in < N_SUB; ++in) {
                    const float4 r = sm.s_red[wm][k][in][lane];
                    d0[in] += r.x; d1[in] += r.y; d2[in] += r.z; d3[in] += r.w;
                }
            }
        }
        __syncthreads();
    }

    if constexpr (IS_LM_HEAD) {
        if (wk == 0u) {
            const uint32_t r0 = wm * 16u + g;
            const uint32_t r1 = r0 + 8u;
            #pragma unroll
            for (uint32_t in = 0u; in < N_SUB; ++in) {
                const uint32_t ta = in * 8u + t * 2u;
                const uint32_t tb = ta + 1u;
                sm.s_out_f32[ta][r0] = d0[in];
                sm.s_out_f32[ta][r1] = d2[in];
                sm.s_out_f32[tb][r0] = d1[in];
                sm.s_out_f32[tb][r1] = d3[in];
            }
        }
        __syncthreads();
        m5_pdl_launch_dependents();

        float* Y_f32 = reinterpret_cast<float*>(Y_raw);
        constexpr uint32_t M_VEC4    = M_TILE >> 2;
        constexpr uint32_t TOTAL_V4  = (uint32_t)N_TILE * M_VEC4;
        constexpr uint32_t OUT_ITERS = (TOTAL_V4 + THREADS - 1u) / THREADS;
        const bool vec_y = ((((uintptr_t)Y_raw) & 15u) == 0u) && ((rows & 3u) == 0u);
        #pragma unroll
        for (uint32_t it = 0u; it < OUT_ITERS; ++it) {
            const uint32_t idx = tid + it * THREADS;
            if (idx < TOTAL_V4) {
                const uint32_t tok = idx / M_VEC4;
                const uint32_t c4  = idx & (M_VEC4 - 1u);
                const uint32_t gt  = t0 + tok;
                const uint32_t gm  = bm0 + (c4 << 2);
                if (gt < T) {
                    if (vec_y && (gm + 4u <= rows)) {
                        *reinterpret_cast<float4*>(Y_f32 + (uint64_t)gt * rows + gm) =
                            *reinterpret_cast<const float4*>(&sm.s_out_f32[tok][c4 << 2]);
                    } else if (gm < rows) {
                        for (uint32_t j = 0u; j < 4u && gm + j < rows; ++j) {
                            Y_f32[(uint64_t)gt * rows + gm + j] = sm.s_out_f32[tok][(c4 << 2) + j];
                        }
                    }
                }
            }
        }
    } else {
        __nv_bfloat16* Y_bf16 = reinterpret_cast<__nv_bfloat16*>(Y_raw);
        constexpr uint32_t M_VEC8    = M_TILE >> 3;
        constexpr uint32_t TOTAL_V8  = (uint32_t)N_TILE * M_VEC8;
        constexpr uint32_t OUT_ITERS = (TOTAL_V8 + THREADS - 1u) / THREADS;
        const bool vec_y = ((((uintptr_t)Y_raw) & 15u) == 0u) && ((rows & 7u) == 0u);

        if constexpr (!FUSE_RELU2) {
            if (accumulate) {
                #pragma unroll
                for (uint32_t it = 0u; it < OUT_ITERS; ++it) {
                    const uint32_t idx = tid + it * THREADS;
                    if (idx < TOTAL_V8) {
                        const uint32_t tok = idx / M_VEC8;
                        const uint32_t c8  = idx & (M_VEC8 - 1u);
                        const uint32_t gt  = t0 + tok;
                        const uint32_t gm  = bm0 + (c8 << 3);
                        if (gt < T) {
                            if (vec_y && (gm + 8u <= rows)) {
                                *reinterpret_cast<uint4*>(&sm.s_out_bf16[tok][c8 << 3]) =
                                    *reinterpret_cast<const uint4*>(Y_bf16 + (uint64_t)gt * rows + gm);
                            } else if (gm < rows) {
                                for (uint32_t j = 0u; j < 8u && gm + j < rows; ++j) {
                                    sm.s_out_bf16[tok][(c8 << 3) + j] = Y_bf16[(uint64_t)gt * rows + gm + j];
                                }
                            }
                        }
                    }
                }
                __syncthreads();
            }
        }

        if (wk == 0u) {
            const uint32_t r0 = wm * 16u + g;
            const uint32_t r1 = r0 + 8u;
            #pragma unroll
            for (uint32_t in = 0u; in < N_SUB; ++in) {
                const uint32_t ta = in * 8u + t * 2u;
                const uint32_t tb = ta + 1u;
                float v0 = d0[in], v1 = d1[in], v2 = d2[in], v3 = d3[in];
                if constexpr (!FUSE_RELU2) {
                    if (accumulate) {
                        if (t0 + ta < T) {
                            if (valid0) v0 += __bfloat162float(sm.s_out_bf16[ta][r0]);
                            if (valid1) v2 += __bfloat162float(sm.s_out_bf16[ta][r1]);
                        }
                        if (t0 + tb < T) {
                            if (valid0) v1 += __bfloat162float(sm.s_out_bf16[tb][r0]);
                            if (valid1) v3 += __bfloat162float(sm.s_out_bf16[tb][r1]);
                        }
                    }
                }
                sm.s_out_bf16[ta][r0] = __float2bfloat16_rn(v0);
                sm.s_out_bf16[ta][r1] = __float2bfloat16_rn(v2);
                sm.s_out_bf16[tb][r0] = __float2bfloat16_rn(v1);
                sm.s_out_bf16[tb][r1] = __float2bfloat16_rn(v3);
            }
        }
        __syncthreads();
        m5_pdl_launch_dependents();

        const float inv_clamp = (FUSE_RELU2 && relu2_clamp > 0.0f) ? fast_rcp_f32(relu2_clamp) : 0.0f;
        #pragma unroll
        for (uint32_t it = 0u; it < OUT_ITERS; ++it) {
            const uint32_t idx = tid + it * THREADS;
            if (idx < TOTAL_V8) {
                const uint32_t tok = idx / M_VEC8;
                const uint32_t c8  = idx & (M_VEC8 - 1u);
                const uint32_t gt  = t0 + tok;
                const uint32_t gm  = bm0 + (c8 << 3);
                if (gt < T) {
                    if (vec_y && (gm + 8u <= rows)) {
                        uint4 v4 = *reinterpret_cast<const uint4*>(&sm.s_out_bf16[tok][c8 << 3]);
                        if constexpr (FUSE_RELU2) {
                            v4 = m5_bf16x8_clamped_relu2(v4, relu2_clamp, inv_clamp);
                        }
                        *reinterpret_cast<uint4*>(Y_bf16 + (uint64_t)gt * rows + gm) = v4;
                    } else if (gm < rows) {
                        for (uint32_t j = 0u; j < 8u && gm + j < rows; ++j) {
                            __nv_bfloat16 val = sm.s_out_bf16[tok][(c8 << 3) + j];
                            if constexpr (FUSE_RELU2) {
                                val = __float2bfloat16_rn(
                                    m5_dev_clamped_relu2_epilogue(__bfloat162float(val), relu2_clamp, inv_clamp));
                            }
                            Y_bf16[(uint64_t)gt * rows + gm + j] = val;
                        }
                    }
                }
            }
        }
    }
}

/* Fused DSA indexer wk + weights_proj dual-weight BF16 HMMA.16816 kernel for T >= 5:
 *   - Single CUDA-Graph-safe launch reading X once and writing both Y_k[T, rows_k] & Y_w[T, rows_w]. */
template <int N_TILE, int WARPS_K>
__global__ void __launch_bounds__(WARPS_K * 32, (WARPS_K == 8 ? 3 : 4)) k_idx_wk_w_bf16_hmma(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W_k,
    const __nv_bfloat16* __restrict__ W_w,
    __nv_bfloat16* __restrict__ Y_k,
    __nv_bfloat16* __restrict__ Y_w,
    uint32_t T, uint32_t rows_k, uint32_t rows_w, uint32_t cols)
{
    static_assert(N_TILE == 8, "k_idx_wk_w_bf16_hmma uses N_TILE == 8");
    static_assert(WARPS_K == 1 || WARPS_K == 8, "k_idx_wk_w_bf16_hmma supports WARPS_K in {1, 8}");

    constexpr uint32_t THREADS   = (uint32_t)(WARPS_K * 32);
    constexpr uint32_t K_CTA     = (uint32_t)WARPS_K * 32u;
    constexpr uint32_t TOTAL_XU4 = (uint32_t)WARPS_K * (uint32_t)N_TILE * 4u;
    constexpr uint32_t X_ITERS   = (TOTAL_XU4 + THREADS - 1u) / THREADS;

    const uint32_t bm0        = blockIdx.x * 16u;
    const uint32_t t0         = blockIdx.y * (uint32_t)N_TILE;
    const uint32_t tid        = threadIdx.x;
    const uint32_t wk         = (WARPS_K == 1) ? 0u : (tid >> 5);
    const uint32_t lane       = tid & 31u;
    const uint32_t g          = lane >> 2;
    const uint32_t t          = lane & 3u;
    const uint32_t total_rows = rows_k + rows_w;

    __shared__ union {
        alignas(16) uint4         s_x[2][WARPS_K][N_TILE][4];
        alignas(16) float4        s_red[WARPS_K > 1 ? WARPS_K - 1 : 1][32];
        alignas(16) __nv_bfloat16 s_out_bf16[N_TILE][24];
    } sm;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    const uint32_t n_k    = cols / K_CTA;
    const uint32_t gr0    = bm0 + g;
    const uint32_t gr1    = gr0 + 8u;
    const bool     valid0 = (gr0 < total_rows);
    const bool     valid1 = (gr1 < total_rows);

    const __nv_bfloat16* w0_row = valid0
        ? ((gr0 < rows_k) ? (W_k + (uint64_t)gr0 * cols + wk * 32u + t * 8u)
                          : (W_w + (uint64_t)(gr0 - rows_k) * cols + wk * 32u + t * 8u))
        : W_k;
    const __nv_bfloat16* w1_row = valid1
        ? ((gr1 < rows_k) ? (W_k + (uint64_t)gr1 * cols + wk * 32u + t * 8u)
                          : (W_w + (uint64_t)(gr1 - rows_k) * cols + wk * 32u + t * 8u))
        : W_k;

    auto issue_x = [&](uint32_t st, uint32_t ki) {
        const uint32_t k_base = ki * K_CTA;
        #pragma unroll
        for (uint32_t it = 0u; it < X_ITERS; ++it) {
            const uint32_t idx = tid + it * THREADS;
            if (idx < TOTAL_XU4) {
                const uint32_t c4    = idx & 3u;
                const uint32_t wk_ld = (WARPS_K == 1) ? 0u : ((idx >> 2) & ((uint32_t)WARPS_K - 1u));
                const uint32_t tok   = (WARPS_K == 1) ? (idx >> 2) : (idx >> 5);
                const uint32_t gt    = t0 + tok;
                const bool     vx    = (gt < T);
                cp_async_ca_16(&sm.s_x[st][wk_ld][tok][m5_core_swiz_x32(tok, c4)],
                               vx ? (X + (uint64_t)gt * cols + k_base + wk_ld * 32u + (c4 << 3)) : X,
                               vx ? 16 : 0);
            }
        }
        cp_async_commit();
    };

    const uint32_t ldm_tok_x2  = lane & 7u;
    const uint32_t ldm_c4_half = (lane >> 3) & 1u;

    uint4 w0_cur = make_uint4(0u, 0u, 0u, 0u);
    uint4 w1_cur = make_uint4(0u, 0u, 0u, 0u);

    if (n_k > 0u) {
        if (valid0) w0_cur = m5_core_ld_nc_128b(w0_row);
        if (valid1) w1_cur = m5_core_ld_nc_128b(w1_row);
    }
    m5_pdl_wait_fenced((uint32_t)(cols == 0xFFFFFFFFu));
    if (n_k > 0u) {
        issue_x(0u, 0u);
    }

    for (uint32_t ki = 0u; ki < n_k; ++ki) {
        const uint32_t st = ki & 1u;
        cp_async_wait_all();
        __syncthreads();
        if (ki + 1u < n_k) {
            issue_x(st ^ 1u, ki + 1u);
        }

        uint32_t a0_0 = w0_cur.x, a2_0 = w0_cur.y, a0_1 = w0_cur.z, a2_1 = w0_cur.w;
        uint32_t a1_0 = w1_cur.x, a3_0 = w1_cur.y, a1_1 = w1_cur.z, a3_1 = w1_cur.w;
        m5_core_transpose_4x4_lanes(a0_0, a2_0, a0_1, a2_1, t);
        m5_core_transpose_4x4_lanes(a1_0, a3_0, a1_1, a3_1, t);

        if (ki + 1u < n_k) {
            const uint32_t k_off_next = (ki + 1u) * K_CTA;
            if (valid0) w0_cur = m5_core_ld_nc_128b(w0_row + k_off_next);
            if (valid1) w1_cur = m5_core_ld_nc_128b(w1_row + k_off_next);
        }

        uint32_t b0, b1;
        m5_core_ldmatrix_x2(b0, b1, &sm.s_x[st][wk][ldm_tok_x2][m5_core_swiz_x32(ldm_tok_x2, ldm_c4_half)]);
        mma_m16n8k16_bf16_f32(d0, d1, d2, d3, a0_0, a1_0, a2_0, a3_0, b0, b1);

        m5_core_ldmatrix_x2(b0, b1, &sm.s_x[st][wk][ldm_tok_x2][m5_core_swiz_x32(ldm_tok_x2, 2u + ldm_c4_half)]);
        mma_m16n8k16_bf16_f32(d0, d1, d2, d3, a0_1, a1_1, a2_1, a3_1, b0, b1);
    }

    __syncthreads();

    if constexpr (WARPS_K > 1) {
        if (wk > 0u) {
            sm.s_red[wk - 1u][lane] = make_float4(d0, d1, d2, d3);
        }
        __syncthreads();
        if (wk == 0u) {
            #pragma unroll
            for (uint32_t k = 0u; k < (uint32_t)(WARPS_K - 1); ++k) {
                const float4 r = sm.s_red[k][lane];
                d0 += r.x; d1 += r.y; d2 += r.z; d3 += r.w;
            }
        }
        __syncthreads();
    }

    if (wk == 0u) {
        const uint32_t ta = t * 2u;
        const uint32_t tb = ta + 1u;
        sm.s_out_bf16[ta][g]      = __float2bfloat16_rn(d0);
        sm.s_out_bf16[ta][g + 8u] = __float2bfloat16_rn(d2);
        sm.s_out_bf16[tb][g]      = __float2bfloat16_rn(d1);
        sm.s_out_bf16[tb][g + 8u] = __float2bfloat16_rn(d3);
    }
    __syncthreads();
    m5_pdl_launch_dependents();

    constexpr uint32_t OUT_ELEMS = (uint32_t)N_TILE * 16u;
    for (uint32_t idx = tid; idx < OUT_ELEMS; idx += THREADS) {
        const uint32_t tok = idx >> 4;
        const uint32_t lm  = idx & 15u;
        const uint32_t gt  = t0 + tok;
        const uint32_t gm  = bm0 + lm;
        if (gt < T) {
            if (gm < rows_k) {
                Y_k[(uint64_t)gt * rows_k + gm] = sm.s_out_bf16[tok][lm];
            } else if (gm < total_rows) {
                Y_w[(uint64_t)gt * rows_w + (gm - rows_k)] = sm.s_out_bf16[tok][lm];
            }
        }
    }
}

/* ============================================================================
 * 2B-WHT. Block-16 Randomized Hadamard Transform (WHT-16 / DENSEW4R1) Helpers
 *         Bit-exact orthogonal R_16 = (1/4) * H_16 * diag(sign(col, seed)).
 * ============================================================================ */

__device__ __forceinline__ float m5_wht16_apply_sign_f32(float v, uint32_t col, uint32_t seed) {
    uint32_t h = (col ^ seed) * 0x27D4EB2Du;
    h ^= (h >> 15);
    return __uint_as_float(__float_as_uint(v) ^ (h << 31));
}

__device__ __forceinline__ void m5_wht16_bfly(float& a, float& b) {
    const float s = a + b;
    const float d = a - b;
    a = s;
    b = d;
}

template <bool APPLY_SCALE = true>
__device__ __forceinline__ void m5_rht16_inreg_f32(
    float& v0,  float& v1,  float& v2,  float& v3,
    float& v4,  float& v5,  float& v6,  float& v7,
    float& v8,  float& v9,  float& v10, float& v11,
    float& v12, float& v13, float& v14, float& v15,
    uint32_t k_base,
    uint32_t seed)
{
    v0  = m5_wht16_apply_sign_f32(v0,  k_base +  0u, seed);
    v1  = m5_wht16_apply_sign_f32(v1,  k_base +  1u, seed);
    v2  = m5_wht16_apply_sign_f32(v2,  k_base +  2u, seed);
    v3  = m5_wht16_apply_sign_f32(v3,  k_base +  3u, seed);
    v4  = m5_wht16_apply_sign_f32(v4,  k_base +  4u, seed);
    v5  = m5_wht16_apply_sign_f32(v5,  k_base +  5u, seed);
    v6  = m5_wht16_apply_sign_f32(v6,  k_base +  6u, seed);
    v7  = m5_wht16_apply_sign_f32(v7,  k_base +  7u, seed);
    v8  = m5_wht16_apply_sign_f32(v8,  k_base +  8u, seed);
    v9  = m5_wht16_apply_sign_f32(v9,  k_base +  9u, seed);
    v10 = m5_wht16_apply_sign_f32(v10, k_base + 10u, seed);
    v11 = m5_wht16_apply_sign_f32(v11, k_base + 11u, seed);
    v12 = m5_wht16_apply_sign_f32(v12, k_base + 12u, seed);
    v13 = m5_wht16_apply_sign_f32(v13, k_base + 13u, seed);
    v14 = m5_wht16_apply_sign_f32(v14, k_base + 14u, seed);
    v15 = m5_wht16_apply_sign_f32(v15, k_base + 15u, seed);

    /* Stage 1 (stride 1) */
    m5_wht16_bfly(v0,  v1);  m5_wht16_bfly(v2,  v3);  m5_wht16_bfly(v4,  v5);  m5_wht16_bfly(v6,  v7);
    m5_wht16_bfly(v8,  v9);  m5_wht16_bfly(v10, v11); m5_wht16_bfly(v12, v13); m5_wht16_bfly(v14, v15);
    /* Stage 2 (stride 2) */
    m5_wht16_bfly(v0,  v2);  m5_wht16_bfly(v1,  v3);  m5_wht16_bfly(v4,  v6);  m5_wht16_bfly(v5,  v7);
    m5_wht16_bfly(v8,  v10); m5_wht16_bfly(v9,  v11); m5_wht16_bfly(v12, v14); m5_wht16_bfly(v13, v15);
    /* Stage 3 (stride 4) */
    m5_wht16_bfly(v0,  v4);  m5_wht16_bfly(v1,  v5);  m5_wht16_bfly(v2,  v6);  m5_wht16_bfly(v3,  v7);
    m5_wht16_bfly(v8,  v12); m5_wht16_bfly(v9,  v13); m5_wht16_bfly(v10, v14); m5_wht16_bfly(v11, v15);
    /* Stage 4 (stride 8) */
    m5_wht16_bfly(v0,  v8);  m5_wht16_bfly(v1,  v9);  m5_wht16_bfly(v2,  v10); m5_wht16_bfly(v3,  v11);
    m5_wht16_bfly(v4,  v12); m5_wht16_bfly(v5,  v13); m5_wht16_bfly(v6,  v14); m5_wht16_bfly(v7,  v15);

    if constexpr (APPLY_SCALE) {
        v0  *= 0.25f; v1  *= 0.25f; v2  *= 0.25f; v3  *= 0.25f;
        v4  *= 0.25f; v5  *= 0.25f; v6  *= 0.25f; v7  *= 0.25f;
        v8  *= 0.25f; v9  *= 0.25f; v10 *= 0.25f; v11 *= 0.25f;
        v12 *= 0.25f; v13 *= 0.25f; v14 *= 0.25f; v15 *= 0.25f;
    }
}

__device__ __forceinline__ void m5_unpack_bf16x16_f32(
    const uint4& u0, const uint4& u1,
    float& v0,  float& v1,  float& v2,  float& v3,
    float& v4,  float& v5,  float& v6,  float& v7,
    float& v8,  float& v9,  float& v10, float& v11,
    float& v12, float& v13, float& v14, float& v15)
{
    v0  = bf16x2_lo_f32(u0.x); v1  = bf16x2_hi_f32(u0.x);
    v2  = bf16x2_lo_f32(u0.y); v3  = bf16x2_hi_f32(u0.y);
    v4  = bf16x2_lo_f32(u0.z); v5  = bf16x2_hi_f32(u0.z);
    v6  = bf16x2_lo_f32(u0.w); v7  = bf16x2_hi_f32(u0.w);
    v8  = bf16x2_lo_f32(u1.x); v9  = bf16x2_hi_f32(u1.x);
    v10 = bf16x2_lo_f32(u1.y); v11 = bf16x2_hi_f32(u1.y);
    v12 = bf16x2_lo_f32(u1.z); v13 = bf16x2_hi_f32(u1.z);
    v14 = bf16x2_lo_f32(u1.w); v15 = bf16x2_hi_f32(u1.w);
}

template <bool APPLY_SCALE = true>
__device__ __forceinline__ void m5_rht16_bf16x16_to_bf16x16(
    const uint4& u0, const uint4& u1,
    uint32_t k_base, uint32_t seed,
    uint4& out0, uint4& out1)
{
    float v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15;
    m5_unpack_bf16x16_f32(u0, u1, v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15);
    m5_rht16_inreg_f32<APPLY_SCALE>(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15, k_base, seed);
    const uint2 p0 = pack_bf16x4(make_float4(v0,  v1,  v2,  v3));
    const uint2 p1 = pack_bf16x4(make_float4(v4,  v5,  v6,  v7));
    const uint2 p2 = pack_bf16x4(make_float4(v8,  v9,  v10, v11));
    const uint2 p3 = pack_bf16x4(make_float4(v12, v13, v14, v15));
    out0 = make_uint4(p0.x, p0.y, p1.x, p1.y);
    out1 = make_uint4(p2.x, p2.y, p3.x, p3.y);
}

/* ============================================================================
 * 2C. Graph-Safe Zero-Scratch Single-Pass SM121 HMMA.16816 Batched Decode
 *     Kernel for M5_WEIGHT_NVFP4 (T >= 5, block-16 E2M1 x E4M3 x scale2 -> BF16):
 *     - Reads 128 elements (= 64B packed E2M1 + 8B E4M3 scales) per row per warp
 *       via 128-bit L2::evict_first loads (2 full 32B sectors/row) + 8-byte scale load.
 *     - Each m16n8k16 K-slice = EXACTLY 1 NVFP4 block-16 (16 elements, 1 E4M3 scale!).
 *     - Native SM121 cvt.rn.bf16x2.e2m1x2 * cvt.rn.bf16x2.e4m3x2 is 100% exact in BF16!
 *     - Full-tile W software pipelining: next K-tile's DRAM loads overlap ALL 8 k-slices!
 *     - Supports accumulate=false/true and IS_LM_HEAD=false/true (FP32 out for Shared Expert!).
 *     - Caller guarantees: (cols % (WARPS_K * 128)) == 0, 16B-aligned X & W_packed, 8B-aligned W_scale.
 * ============================================================================ */

__device__ __forceinline__ void m5_core_repack_nvfp4_u4_to_4p(
    const uint4& w, uint32_t t,
    uint32_t& p0, uint32_t& p1, uint32_t& p2, uint32_t& p3)
{
    const uint32_t lo01 = m5_core_prmt_b32(w.x, w.y, 0x5140u);
    const uint32_t lo23 = m5_core_prmt_b32(w.x, w.y, 0x7362u);
    const uint32_t hi01 = m5_core_prmt_b32(w.z, w.w, 0x5140u);
    const uint32_t hi23 = m5_core_prmt_b32(w.z, w.w, 0x7362u);
    p0 = m5_core_prmt_b32(lo01, hi01, 0x5410u);
    p1 = m5_core_prmt_b32(lo01, hi01, 0x7632u);
    p2 = m5_core_prmt_b32(lo23, hi23, 0x5410u);
    p3 = m5_core_prmt_b32(lo23, hi23, 0x7632u);
    m5_core_transpose_4x4_lanes(p0, p1, p2, p3, t);
}

__device__ __forceinline__ void m5_core_e2m1x4_scaled_to_bf16x2x2(
    uint32_t q16, uint32_t sc_bf16x2, uint32_t& lo, uint32_t& hi)
{
    asm("{\n\t"
        ".reg .b8 b0, b1;\n\t"
        ".reg .b32 t1, v0, v1;\n\t"
        "shr.u32 t1, %2, 8;\n\t"
        "cvt.u8.u32 b0, %2;\n\t"
        "cvt.u8.u32 b1, t1;\n\t"
        "cvt.rn.bf16x2.e2m1x2 v0, b0;\n\t"
        "cvt.rn.bf16x2.e2m1x2 v1, b1;\n\t"
        "mul.bf16x2 %0, v0, %3;\n\t"
        "mul.bf16x2 %1, v1, %3;\n\t"
        "}" : "=r"(lo), "=r"(hi) : "r"(q16), "r"(sc_bf16x2));
}

template <int N_TILE, int WARPS_M, int WARPS_K, bool IS_LM_HEAD, bool L2_CACHE_W = false, bool FUSE_RELU2 = false, bool WHT16 = false>
__global__ void __launch_bounds__(WARPS_M * WARPS_K * 32,
    (WARPS_K == 4 ? (N_TILE >= 16 ? 3 : 4) : (WARPS_K == 2 ? (N_TILE == 32 ? 3 : 4) : 5)))
k_linear_nvfp4_hmma(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W_packed,
    const uint8_t* __restrict__ W_scale,
    float scale2,
    void* __restrict__ Y_raw,
    uint32_t T, uint32_t rows, uint32_t cols,
    bool accumulate,
    float relu2_clamp = 0.0f,
    uint32_t wht16_seed = 0u)
{
    static_assert(WARPS_M * WARPS_K == 4, "k_linear_nvfp4_hmma uses 4 warps (128 threads)");
    static_assert(N_TILE == 8 || N_TILE == 16 || N_TILE == 32, "N_TILE must be 8, 16, or 32");
    static_assert(!(WARPS_K == 4 && N_TILE == 32), "WARPS_K=4 N_TILE=32 exceeds 48 KiB static SMEM");

    constexpr uint32_t THREADS   = 128u;
    constexpr uint32_t M_TILE    = (uint32_t)WARPS_M * 16u;
    constexpr uint32_t K_CTA     = (uint32_t)WARPS_K * 128u;
    constexpr uint32_t N_SUB     = (uint32_t)N_TILE / 8u;
    constexpr uint32_t TOTAL_XU4 = (uint32_t)WARPS_K * (uint32_t)N_TILE * 16u;
    constexpr uint32_t X_ITERS   = (TOTAL_XU4 + THREADS - 1u) / THREADS;
    const float        eff_scale2 = WHT16 ? (scale2 * 0.25f) : scale2;

    const uint32_t bm0     = blockIdx.x * M_TILE;
    const uint32_t t0      = blockIdx.y * (uint32_t)N_TILE;
    const uint32_t tid     = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane    = tid & 31u;
    const uint32_t wm      = (WARPS_K == 1) ? warp_id : (warp_id / (uint32_t)WARPS_K);
    const uint32_t wk      = (WARPS_K == 1) ? 0u      : (warp_id % (uint32_t)WARPS_K);
    const uint32_t g       = lane >> 2;
    const uint32_t t       = lane & 3u;

    __shared__ union {
        alignas(16) uint4         s_x[2][WARPS_K][N_TILE][16];
        alignas(16) float4        s_red[WARPS_M][WARPS_K > 1 ? WARPS_K - 1 : 1][N_SUB][32];
        alignas(16) __nv_bfloat16 s_out_bf16[N_TILE][M_TILE + 8u];
        alignas(16) float         s_out_f32[N_TILE][M_TILE + 4u];
    } sm;

    float d0[N_SUB], d1[N_SUB], d2[N_SUB], d3[N_SUB];
    #pragma unroll
    for (uint32_t in = 0u; in < N_SUB; ++in) {
        d0[in] = 0.0f; d1[in] = 0.0f; d2[in] = 0.0f; d3[in] = 0.0f;
    }

    const uint64_t l2_pol    = l2_evict_first_policy();
    const uint32_t half_cols = cols >> 1;
    const uint32_t n_blk16   = cols >> 4;
    const uint32_t n_k       = cols / K_CTA;

    const uint32_t gr0    = bm0 + wm * 16u + g;
    const uint32_t gr1    = gr0 + 8u;
    const bool     valid0 = (gr0 < rows);
    const bool     valid1 = (gr1 < rows);

    const uint8_t* w0_row   = valid0 ? (W_packed + (uint64_t)gr0 * half_cols + wk * 64u + (t << 4)) : W_packed;
    const uint8_t* w1_row   = valid1 ? (W_packed + (uint64_t)gr1 * half_cols + wk * 64u + (t << 4)) : W_packed;
    const uint2*   s0_row64 = reinterpret_cast<const uint2*>(
                                  valid0 ? (W_scale + (uint64_t)gr0 * n_blk16 + (wk << 3)) : W_scale);
    const uint2*   s1_row64 = reinterpret_cast<const uint2*>(
                                  valid1 ? (W_scale + (uint64_t)gr1 * n_blk16 + (wk << 3)) : W_scale);

    auto ld_w128 = [&](const void* ptr) -> uint4 {
        if constexpr (L2_CACHE_W) return m5_core_ld_nc_128b(ptr);
        else return m5_ld_evict_first_128b(ptr, l2_pol);
    };

    auto issue_x = [&](uint32_t st, uint32_t ki) {
        const uint32_t k_base = ki * K_CTA;
        if constexpr (WHT16) {
            constexpr uint32_t TOTAL_B16 = TOTAL_XU4 >> 1;
            constexpr uint32_t X16_ITERS = (TOTAL_B16 + THREADS - 1u) / THREADS;
            #pragma unroll
            for (uint32_t it = 0u; it < X16_ITERS; ++it) {
                const uint32_t bidx = tid + it * THREADS;
                if (bidx < TOTAL_B16) {
                    const uint32_t b8    = bidx & 7u;
                    const uint32_t wk_ld = (WARPS_K == 1) ? 0u : ((bidx >> 3) & ((uint32_t)WARPS_K - 1u));
                    const uint32_t tok   = (WARPS_K == 1) ? (bidx >> 3) : ((WARPS_K == 2) ? (bidx >> 4) : (bidx >> 5));
                    const uint32_t gt    = t0 + tok;
                    const uint32_t c16_0 = b8 << 1;
                    const uint32_t c16_1 = c16_0 + 1u;
                    uint4 out0 = make_uint4(0u, 0u, 0u, 0u);
                    uint4 out1 = make_uint4(0u, 0u, 0u, 0u);
                    if (gt < T) {
                        const uint32_t k_off = k_base + wk_ld * 128u + (b8 << 4);
                        const uint4* src = reinterpret_cast<const uint4*>(X + (uint64_t)gt * cols + k_off);
                        const uint4 u0 = m5_pdl_ld_u4(src + 0);
                        const uint4 u1 = m5_pdl_ld_u4(src + 1);
                        m5_rht16_bf16x16_to_bf16x16<false>(u0, u1, k_off, wht16_seed, out0, out1);
                    }
                    sm.s_x[st][wk_ld][tok][m5_core_swiz_x128(tok, c16_0)] = out0;
                    sm.s_x[st][wk_ld][tok][m5_core_swiz_x128(tok, c16_1)] = out1;
                }
            }
        } else {
            #pragma unroll
            for (uint32_t it = 0u; it < X_ITERS; ++it) {
                const uint32_t idx = tid + it * THREADS;
                if (idx < TOTAL_XU4) {
                    const uint32_t c16   = idx & 15u;
                    const uint32_t wk_ld = (WARPS_K == 1) ? 0u : ((idx >> 4) & ((uint32_t)WARPS_K - 1u));
                    const uint32_t tok   = (WARPS_K == 1) ? (idx >> 4) : ((WARPS_K == 2) ? (idx >> 5) : (idx >> 6));
                    const uint32_t gt    = t0 + tok;
                    const bool     vx    = (gt < T);
                    cp_async_ca_16(&sm.s_x[st][wk_ld][tok][m5_core_swiz_x128(tok, c16)],
                                   vx ? (X + (uint64_t)gt * cols + k_base + wk_ld * 128u + (c16 << 3)) : X,
                                   vx ? 16 : 0);
                }
            }
            cp_async_commit();
        }
    };

    const uint32_t ldm_tok_x2   = lane & 7u;
    const uint32_t ldm_tok_x4   = (lane & 7u) + ((lane >> 4) * 8u);
    const uint32_t ldm_c16_half = (lane >> 3) & 1u;

    auto run_mma_kslice = [&](uint32_t st, uint32_t ks, uint32_t q0_16, uint32_t q1_16,
                              uint32_t sc0, uint32_t sc1) {
        uint32_t a0, a1, a2, a3;
        m5_core_e2m1x4_scaled_to_bf16x2x2(q0_16, sc0, a0, a2);
        m5_core_e2m1x4_scaled_to_bf16x2x2(q1_16, sc1, a1, a3);

        const uint32_t c16_x = ks * 2u + ldm_c16_half;
        if constexpr (N_TILE == 8) {
            uint32_t b0, b1;
            m5_core_ldmatrix_x2(b0, b1, &sm.s_x[st][wk][ldm_tok_x2][m5_core_swiz_x128(ldm_tok_x2, c16_x)]);
            mma_m16n8k16_bf16_f32(d0[0], d1[0], d2[0], d3[0], a0, a1, a2, a3, b0, b1);
        } else if constexpr (N_TILE == 16) {
            uint32_t b0_0, b1_0, b0_1, b1_1;
            m5_core_ldmatrix_x4(b0_0, b1_0, b0_1, b1_1,
                                &sm.s_x[st][wk][ldm_tok_x4][m5_core_swiz_x128(ldm_tok_x4, c16_x)]);
            mma_m16n8k16_bf16_f32(d0[0], d1[0], d2[0], d3[0], a0, a1, a2, a3, b0_0, b1_0);
            mma_m16n8k16_bf16_f32(d0[1], d1[1], d2[1], d3[1], a0, a1, a2, a3, b0_1, b1_1);
        } else {
            uint32_t b0, b1, b2, b3;
            m5_core_ldmatrix_x4(b0, b1, b2, b3,
                                &sm.s_x[st][wk][ldm_tok_x4][m5_core_swiz_x128(ldm_tok_x4, c16_x)]);
            mma_m16n8k16_bf16_f32(d0[0], d1[0], d2[0], d3[0], a0, a1, a2, a3, b0, b1);
            mma_m16n8k16_bf16_f32(d0[1], d1[1], d2[1], d3[1], a0, a1, a2, a3, b2, b3);
            const uint32_t xrow1 = ldm_tok_x4 + 16u;
            m5_core_ldmatrix_x4(b0, b1, b2, b3,
                                &sm.s_x[st][wk][xrow1][m5_core_swiz_x128(xrow1, c16_x)]);
            mma_m16n8k16_bf16_f32(d0[2], d1[2], d2[2], d3[2], a0, a1, a2, a3, b0, b1);
            mma_m16n8k16_bf16_f32(d0[3], d1[3], d2[3], d3[3], a0, a1, a2, a3, b2, b3);
        }
    };

    uint4 w0_cur = make_uint4(0u, 0u, 0u, 0u);
    uint4 w1_cur = make_uint4(0u, 0u, 0u, 0u);
    uint2 s0_cur = make_uint2(0u, 0u);
    uint2 s1_cur = make_uint2(0u, 0u);

    if (n_k > 0u) {
        if (valid0) {
            w0_cur = ld_w128(w0_row);
            s0_cur = s0_row64[0];
        }
        if (valid1) {
            w1_cur = ld_w128(w1_row);
            s1_cur = s1_row64[0];
        }
    }
    m5_pdl_wait_fenced((uint32_t)(cols == 0xFFFFFFFFu));
    if (n_k > 0u) {
        issue_x(0u, 0u);
    }

    for (uint32_t ki = 0u; ki < n_k; ++ki) {
        const uint32_t st = ki & 1u;
        if constexpr (!WHT16) cp_async_wait_all();
        __syncthreads();
        if (ki + 1u < n_k) {
            issue_x(st ^ 1u, ki + 1u);
        }

        uint32_t p0[4], p1[4];
        m5_core_repack_nvfp4_u4_to_4p(w0_cur, t, p0[0], p0[1], p0[2], p0[3]);
        m5_core_repack_nvfp4_u4_to_4p(w1_cur, t, p1[0], p1[1], p1[2], p1[3]);
        const uint2 s0_tile = s0_cur;
        const uint2 s1_tile = s1_cur;

        /* Pipeline next K-tile's W & scale loads BEFORE all 8 k-slices (up to 32 HMMAs overlap DRAM!). */
        if (ki + 1u < n_k) {
            const uint32_t w_off_next = (ki + 1u) * (K_CTA >> 1);
            const uint32_t s_off_next = (ki + 1u) * (uint32_t)WARPS_K;
            if (valid0) {
                w0_cur = ld_w128(w0_row + w_off_next);
                s0_cur = s0_row64[s_off_next];
            }
            if (valid1) {
                w1_cur = ld_w128(w1_row + w_off_next);
                s1_cur = s1_row64[s_off_next];
            }
        }

        {
            uint32_t sc0_e, sc0_o, sc1_e, sc1_o;
            e4m3x2_to_bf16x2_pair_sm121((uint16_t)(s0_tile.x & 0xFFFFu), sc0_e, sc0_o);
            e4m3x2_to_bf16x2_pair_sm121((uint16_t)(s1_tile.x & 0xFFFFu), sc1_e, sc1_o);
            run_mma_kslice(st, 0u, p0[0],        p1[0],        sc0_e, sc1_e);
            run_mma_kslice(st, 1u, p0[0] >> 16,  p1[0] >> 16,  sc0_o, sc1_o);
        }
        {
            uint32_t sc0_e, sc0_o, sc1_e, sc1_o;
            e4m3x2_to_bf16x2_pair_sm121((uint16_t)(s0_tile.x >> 16), sc0_e, sc0_o);
            e4m3x2_to_bf16x2_pair_sm121((uint16_t)(s1_tile.x >> 16), sc1_e, sc1_o);
            run_mma_kslice(st, 2u, p0[1],        p1[1],        sc0_e, sc1_e);
            run_mma_kslice(st, 3u, p0[1] >> 16,  p1[1] >> 16,  sc0_o, sc1_o);
        }
        {
            uint32_t sc0_e, sc0_o, sc1_e, sc1_o;
            e4m3x2_to_bf16x2_pair_sm121((uint16_t)(s0_tile.y & 0xFFFFu), sc0_e, sc0_o);
            e4m3x2_to_bf16x2_pair_sm121((uint16_t)(s1_tile.y & 0xFFFFu), sc1_e, sc1_o);
            run_mma_kslice(st, 4u, p0[2],        p1[2],        sc0_e, sc1_e);
            run_mma_kslice(st, 5u, p0[2] >> 16,  p1[2] >> 16,  sc0_o, sc1_o);
        }
        {
            uint32_t sc0_e, sc0_o, sc1_e, sc1_o;
            e4m3x2_to_bf16x2_pair_sm121((uint16_t)(s0_tile.y >> 16), sc0_e, sc0_o);
            e4m3x2_to_bf16x2_pair_sm121((uint16_t)(s1_tile.y >> 16), sc1_e, sc1_o);
            run_mma_kslice(st, 6u, p0[3],        p1[3],        sc0_e, sc1_e);
            run_mma_kslice(st, 7u, p0[3] >> 16,  p1[3] >> 16,  sc0_o, sc1_o);
        }
    }

    __syncthreads();

    if constexpr (WARPS_K > 1) {
        if (wk > 0u) {
            #pragma unroll
            for (uint32_t in = 0u; in < N_SUB; ++in) {
                sm.s_red[wm][wk - 1u][in][lane] = make_float4(d0[in], d1[in], d2[in], d3[in]);
            }
        }
        __syncthreads();
        if (wk == 0u) {
            #pragma unroll
            for (uint32_t k = 0u; k < (uint32_t)(WARPS_K - 1); ++k) {
                #pragma unroll
                for (uint32_t in = 0u; in < N_SUB; ++in) {
                    const float4 r = sm.s_red[wm][k][in][lane];
                    d0[in] += r.x; d1[in] += r.y; d2[in] += r.z; d3[in] += r.w;
                }
            }
        }
        __syncthreads();
    }

    if constexpr (IS_LM_HEAD) {
        if (wk == 0u) {
            const uint32_t r0 = wm * 16u + g;
            const uint32_t r1 = r0 + 8u;
            #pragma unroll
            for (uint32_t in = 0u; in < N_SUB; ++in) {
                const uint32_t ta = in * 8u + t * 2u;
                const uint32_t tb = ta + 1u;
                sm.s_out_f32[ta][r0] = d0[in] * eff_scale2;
                sm.s_out_f32[ta][r1] = d2[in] * eff_scale2;
                sm.s_out_f32[tb][r0] = d1[in] * eff_scale2;
                sm.s_out_f32[tb][r1] = d3[in] * eff_scale2;
            }
        }
        __syncthreads();
        m5_pdl_launch_dependents();

        float* Y_f32 = reinterpret_cast<float*>(Y_raw);
        constexpr uint32_t M_VEC4    = M_TILE >> 2;
        constexpr uint32_t TOTAL_V4  = (uint32_t)N_TILE * M_VEC4;
        constexpr uint32_t OUT_ITERS = (TOTAL_V4 + THREADS - 1u) / THREADS;
        const bool vec_y = ((((uintptr_t)Y_raw) & 15u) == 0u) && ((rows & 3u) == 0u);
        #pragma unroll
        for (uint32_t it = 0u; it < OUT_ITERS; ++it) {
            const uint32_t idx = tid + it * THREADS;
            if (idx < TOTAL_V4) {
                const uint32_t tok = idx / M_VEC4;
                const uint32_t c4  = idx & (M_VEC4 - 1u);
                const uint32_t gt  = t0 + tok;
                const uint32_t gm  = bm0 + (c4 << 2);
                if (gt < T) {
                    if (vec_y && (gm + 4u <= rows)) {
                        *reinterpret_cast<float4*>(Y_f32 + (uint64_t)gt * rows + gm) =
                            *reinterpret_cast<const float4*>(&sm.s_out_f32[tok][c4 << 2]);
                    } else if (gm < rows) {
                        for (uint32_t j = 0u; j < 4u && gm + j < rows; ++j) {
                            Y_f32[(uint64_t)gt * rows + gm + j] = sm.s_out_f32[tok][(c4 << 2) + j];
                        }
                    }
                }
            }
        }
    } else {
        __nv_bfloat16* Y_bf16 = reinterpret_cast<__nv_bfloat16*>(Y_raw);
        constexpr uint32_t M_VEC8    = M_TILE >> 3;
        constexpr uint32_t TOTAL_V8  = (uint32_t)N_TILE * M_VEC8;
        constexpr uint32_t OUT_ITERS = (TOTAL_V8 + THREADS - 1u) / THREADS;
        const bool vec_y = ((((uintptr_t)Y_raw) & 15u) == 0u) && ((rows & 7u) == 0u);

        if constexpr (!FUSE_RELU2) {
            if (accumulate) {
                #pragma unroll
                for (uint32_t it = 0u; it < OUT_ITERS; ++it) {
                    const uint32_t idx = tid + it * THREADS;
                    if (idx < TOTAL_V8) {
                        const uint32_t tok = idx / M_VEC8;
                        const uint32_t c8  = idx & (M_VEC8 - 1u);
                        const uint32_t gt  = t0 + tok;
                        const uint32_t gm  = bm0 + (c8 << 3);
                        if (gt < T) {
                            if (vec_y && (gm + 8u <= rows)) {
                                *reinterpret_cast<uint4*>(&sm.s_out_bf16[tok][c8 << 3]) =
                                    *reinterpret_cast<const uint4*>(Y_bf16 + (uint64_t)gt * rows + gm);
                            } else if (gm < rows) {
                                for (uint32_t j = 0u; j < 8u && gm + j < rows; ++j) {
                                    sm.s_out_bf16[tok][(c8 << 3) + j] = Y_bf16[(uint64_t)gt * rows + gm + j];
                                }
                            }
                        }
                    }
                }
                __syncthreads();
            }
        }

        if (wk == 0u) {
            const uint32_t r0 = wm * 16u + g;
            const uint32_t r1 = r0 + 8u;
            #pragma unroll
            for (uint32_t in = 0u; in < N_SUB; ++in) {
                const uint32_t ta = in * 8u + t * 2u;
                const uint32_t tb = ta + 1u;
                float v0 = d0[in] * eff_scale2;
                float v1 = d1[in] * eff_scale2;
                float v2 = d2[in] * eff_scale2;
                float v3 = d3[in] * eff_scale2;
                if constexpr (!FUSE_RELU2) {
                    if (accumulate) {
                        if (t0 + ta < T) {
                            if (valid0) v0 += __bfloat162float(sm.s_out_bf16[ta][r0]);
                            if (valid1) v2 += __bfloat162float(sm.s_out_bf16[ta][r1]);
                        }
                        if (t0 + tb < T) {
                            if (valid0) v1 += __bfloat162float(sm.s_out_bf16[tb][r0]);
                            if (valid1) v3 += __bfloat162float(sm.s_out_bf16[tb][r1]);
                        }
                    }
                }
                sm.s_out_bf16[ta][r0] = __float2bfloat16_rn(v0);
                sm.s_out_bf16[ta][r1] = __float2bfloat16_rn(v2);
                sm.s_out_bf16[tb][r0] = __float2bfloat16_rn(v1);
                sm.s_out_bf16[tb][r1] = __float2bfloat16_rn(v3);
            }
        }
        __syncthreads();
        m5_pdl_launch_dependents();

        const float inv_clamp = (FUSE_RELU2 && relu2_clamp > 0.0f) ? fast_rcp_f32(relu2_clamp) : 0.0f;
        #pragma unroll
        for (uint32_t it = 0u; it < OUT_ITERS; ++it) {
            const uint32_t idx = tid + it * THREADS;
            if (idx < TOTAL_V8) {
                const uint32_t tok = idx / M_VEC8;
                const uint32_t c8  = idx & (M_VEC8 - 1u);
                const uint32_t gt  = t0 + tok;
                const uint32_t gm  = bm0 + (c8 << 3);
                if (gt < T) {
                    if (vec_y && (gm + 8u <= rows)) {
                        uint4 v4 = *reinterpret_cast<const uint4*>(&sm.s_out_bf16[tok][c8 << 3]);
                        if constexpr (FUSE_RELU2) {
                            v4 = m5_bf16x8_clamped_relu2(v4, relu2_clamp, inv_clamp);
                        }
                        *reinterpret_cast<uint4*>(Y_bf16 + (uint64_t)gt * rows + gm) = v4;
                    } else if (gm < rows) {
                        for (uint32_t j = 0u; j < 8u && gm + j < rows; ++j) {
                            __nv_bfloat16 val = sm.s_out_bf16[tok][(c8 << 3) + j];
                            if constexpr (FUSE_RELU2) {
                                val = __float2bfloat16_rn(
                                    m5_dev_clamped_relu2_epilogue(__bfloat162float(val), relu2_clamp, inv_clamp));
                            }
                            Y_bf16[(uint64_t)gt * rows + gm + j] = val;
                        }
                    }
                }
            }
        }
    }
}

__device__ __forceinline__ uint32_t m5_core_swiz_x256(uint32_t tok, uint32_t c32) {
    return (c32 & 16u) | ((c32 & 15u) ^ ((tok & 7u) << 1));
}

/* High-bandwidth 256-bit (1 full 128B DRAM cache line/row) NVFP4 HMMA.16816 kernel (K_WARP=256, 16 k-slices/tile):
 *   - Reads 256 elements (= 128B packed E2M1 via v8.b32 + 16B E4M3 scales via uint4) per row per warp.
 *   - Halves __syncthreads() count and eliminates 64B half-line DRAM transactions vs K_WARP=128.
 *   - Half-tile W software pipelining overlaps next 256-bit W + 16B scale loads with second 8 k-slices!
 *   - Caller guarantees (cols % 256)==0, 32B-aligned W_packed, 16B-aligned X & W_scale. */
template <int N_TILE, int WARPS_M, int WARPS_K, bool IS_LM_HEAD, bool L2_CACHE_W = false, bool FUSE_RELU2 = false, bool WHT16 = false>
__global__ void __launch_bounds__(WARPS_M * WARPS_K * 32, (N_TILE == 32 ? 3 : 4))
k_linear_nvfp4_hmma_k256(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W_packed,
    const uint8_t* __restrict__ W_scale,
    float scale2,
    void* __restrict__ Y_raw,
    uint32_t T, uint32_t rows, uint32_t cols,
    bool accumulate,
    float relu2_clamp = 0.0f,
    uint32_t wht16_seed = 0u)
{
    static_assert(WARPS_M == 4 && WARPS_K == 1, "k_linear_nvfp4_hmma_k256 uses (4, 1) (128 threads, M_TILE=64, K_CTA=256)");
    static_assert(N_TILE == 8 || N_TILE == 16 || N_TILE == 32, "N_TILE must be 8, 16, or 32");

    constexpr uint32_t THREADS   = 128u;
    constexpr uint32_t M_TILE    = 64u;
    constexpr uint32_t K_CTA     = 256u;
    constexpr uint32_t N_SUB     = (uint32_t)N_TILE / 8u;
    constexpr uint32_t TOTAL_XU4 = (uint32_t)N_TILE * 32u;
    constexpr uint32_t X_ITERS   = (TOTAL_XU4 + THREADS - 1u) / THREADS;
    const float        eff_scale2 = WHT16 ? (scale2 * 0.25f) : scale2;

    const uint32_t bm0     = blockIdx.x * M_TILE;
    const uint32_t t0      = blockIdx.y * (uint32_t)N_TILE;
    const uint32_t tid     = threadIdx.x;
    const uint32_t wm      = tid >> 5;
    const uint32_t lane    = tid & 31u;
    const uint32_t g       = lane >> 2;
    const uint32_t t       = lane & 3u;

    __shared__ union {
        alignas(16) uint4         s_x[2][N_TILE][32];
        alignas(16) __nv_bfloat16 s_out_bf16[N_TILE][M_TILE + 8u];
        alignas(16) float         s_out_f32[N_TILE][M_TILE + 4u];
    } sm;

    float d0[N_SUB], d1[N_SUB], d2[N_SUB], d3[N_SUB];
    #pragma unroll
    for (uint32_t in = 0u; in < N_SUB; ++in) {
        d0[in] = 0.0f; d1[in] = 0.0f; d2[in] = 0.0f; d3[in] = 0.0f;
    }

    const uint64_t l2_pol    = l2_evict_first_policy();
    const uint32_t half_cols = cols >> 1;
    const uint32_t n_blk16   = cols >> 4;
    const uint32_t n_k       = cols / K_CTA;

    const uint32_t gr0    = bm0 + wm * 16u + g;
    const uint32_t gr1    = gr0 + 8u;
    const bool     valid0 = (gr0 < rows);
    const bool     valid1 = (gr1 < rows);

    const uint8_t* w0_row    = valid0 ? (W_packed + (uint64_t)gr0 * half_cols + (t << 5)) : W_packed;
    const uint8_t* w1_row    = valid1 ? (W_packed + (uint64_t)gr1 * half_cols + (t << 5)) : W_packed;
    const uint4*   s0_row128 = reinterpret_cast<const uint4*>(valid0 ? (W_scale + (uint64_t)gr0 * n_blk16) : W_scale);
    const uint4*   s1_row128 = reinterpret_cast<const uint4*>(valid1 ? (W_scale + (uint64_t)gr1 * n_blk16) : W_scale);

    auto ld_w256 = [&](const void* ptr, uint4& lo, uint4& hi) {
        if constexpr (L2_CACHE_W) m5_core_ld_nc_256b(ptr, lo, hi);
        else m5_ld_evict_first_256b(ptr, l2_pol, lo, hi);
    };

    auto issue_x = [&](uint32_t st, uint32_t ki) {
        const uint32_t k_base = ki * K_CTA;
        if constexpr (WHT16) {
            constexpr uint32_t TOTAL_B16 = TOTAL_XU4 >> 1;
            constexpr uint32_t X16_ITERS = (TOTAL_B16 + THREADS - 1u) / THREADS;
            #pragma unroll
            for (uint32_t it = 0u; it < X16_ITERS; ++it) {
                const uint32_t bidx = tid + it * THREADS;
                if (bidx < TOTAL_B16) {
                    const uint32_t b16   = bidx & 15u;
                    const uint32_t tok   = bidx >> 4;
                    const uint32_t gt    = t0 + tok;
                    const uint32_t c32_0 = b16 << 1;
                    const uint32_t c32_1 = c32_0 + 1u;
                    uint4 out0 = make_uint4(0u, 0u, 0u, 0u);
                    uint4 out1 = make_uint4(0u, 0u, 0u, 0u);
                    if (gt < T) {
                        const uint32_t k_off = k_base + (b16 << 4);
                        const uint4* src = reinterpret_cast<const uint4*>(X + (uint64_t)gt * cols + k_off);
                        const uint4 u0 = m5_pdl_ld_u4(src + 0);
                        const uint4 u1 = m5_pdl_ld_u4(src + 1);
                        m5_rht16_bf16x16_to_bf16x16<false>(u0, u1, k_off, wht16_seed, out0, out1);
                    }
                    sm.s_x[st][tok][m5_core_swiz_x256(tok, c32_0)] = out0;
                    sm.s_x[st][tok][m5_core_swiz_x256(tok, c32_1)] = out1;
                }
            }
        } else {
            #pragma unroll
            for (uint32_t it = 0u; it < X_ITERS; ++it) {
                const uint32_t idx = tid + it * THREADS;
                if (idx < TOTAL_XU4) {
                    const uint32_t c32 = idx & 31u;
                    const uint32_t tok = idx >> 5;
                    const uint32_t gt  = t0 + tok;
                    const bool     vx  = (gt < T);
                    cp_async_ca_16(&sm.s_x[st][tok][m5_core_swiz_x256(tok, c32)],
                                   vx ? (X + (uint64_t)gt * cols + k_base + (c32 << 3)) : X,
                                   vx ? 16 : 0);
                }
            }
            cp_async_commit();
        }
    };

    const uint32_t ldm_tok_x2   = lane & 7u;
    const uint32_t ldm_tok_x4   = (lane & 7u) + ((lane >> 4) * 8u);
    const uint32_t ldm_c32_half = (lane >> 3) & 1u;

    auto run_mma_kslice = [&](uint32_t st, uint32_t ks, uint32_t q0_16, uint32_t q1_16,
                              uint32_t sc0, uint32_t sc1) {
        uint32_t a0, a1, a2, a3;
        m5_core_e2m1x4_scaled_to_bf16x2x2(q0_16, sc0, a0, a2);
        m5_core_e2m1x4_scaled_to_bf16x2x2(q1_16, sc1, a1, a3);

        const uint32_t c32_x = ks * 2u + ldm_c32_half;
        if constexpr (N_TILE == 8) {
            uint32_t b0, b1;
            m5_core_ldmatrix_x2(b0, b1, &sm.s_x[st][ldm_tok_x2][m5_core_swiz_x256(ldm_tok_x2, c32_x)]);
            mma_m16n8k16_bf16_f32(d0[0], d1[0], d2[0], d3[0], a0, a1, a2, a3, b0, b1);
        } else if constexpr (N_TILE == 16) {
            uint32_t b0_0, b1_0, b0_1, b1_1;
            m5_core_ldmatrix_x4(b0_0, b1_0, b0_1, b1_1,
                                &sm.s_x[st][ldm_tok_x4][m5_core_swiz_x256(ldm_tok_x4, c32_x)]);
            mma_m16n8k16_bf16_f32(d0[0], d1[0], d2[0], d3[0], a0, a1, a2, a3, b0_0, b1_0);
            mma_m16n8k16_bf16_f32(d0[1], d1[1], d2[1], d3[1], a0, a1, a2, a3, b0_1, b1_1);
        } else {
            uint32_t b0, b1, b2, b3;
            m5_core_ldmatrix_x4(b0, b1, b2, b3,
                                &sm.s_x[st][ldm_tok_x4][m5_core_swiz_x256(ldm_tok_x4, c32_x)]);
            mma_m16n8k16_bf16_f32(d0[0], d1[0], d2[0], d3[0], a0, a1, a2, a3, b0, b1);
            mma_m16n8k16_bf16_f32(d0[1], d1[1], d2[1], d3[1], a0, a1, a2, a3, b2, b3);
            const uint32_t xrow1 = ldm_tok_x4 + 16u;
            m5_core_ldmatrix_x4(b0, b1, b2, b3,
                                &sm.s_x[st][xrow1][m5_core_swiz_x256(xrow1, c32_x)]);
            mma_m16n8k16_bf16_f32(d0[2], d1[2], d2[2], d3[2], a0, a1, a2, a3, b0, b1);
            mma_m16n8k16_bf16_f32(d0[3], d1[3], d2[3], d3[3], a0, a1, a2, a3, b2, b3);
        }
    };

    uint4 w0a = make_uint4(0u, 0u, 0u, 0u), w0b = make_uint4(0u, 0u, 0u, 0u);
    uint4 w1a = make_uint4(0u, 0u, 0u, 0u), w1b = make_uint4(0u, 0u, 0u, 0u);
    uint4 s0_cur = make_uint4(0u, 0u, 0u, 0u), s1_cur = make_uint4(0u, 0u, 0u, 0u);

    if (n_k > 0u) {
        if (valid0) { ld_w256(w0_row, w0a, w0b); s0_cur = s0_row128[0]; }
        if (valid1) { ld_w256(w1_row, w1a, w1b); s1_cur = s1_row128[0]; }
    }
    m5_pdl_wait_fenced((uint32_t)(cols == 0xFFFFFFFFu));
    if (n_k > 0u) {
        issue_x(0u, 0u);
    }

    for (uint32_t ki = 0u; ki < n_k; ++ki) {
        const uint32_t st = ki & 1u;
        if constexpr (!WHT16) cp_async_wait_all();
        __syncthreads();
        if (ki + 1u < n_k) {
            issue_x(st ^ 1u, ki + 1u);
        }

        const uint4 s0_tile = s0_cur;
        const uint4 s1_tile = s1_cur;

        /* First half (w0a/w1a): k-slices (0,1), (4,5), (8,9), (12,13) */
        {
            uint32_t p0[4], p1[4];
            m5_core_repack_nvfp4_u4_to_4p(w0a, t, p0[0], p0[1], p0[2], p0[3]);
            m5_core_repack_nvfp4_u4_to_4p(w1a, t, p1[0], p1[1], p1[2], p1[3]);
            uint32_t sc0_e, sc0_o, sc1_e, sc1_o;
            e4m3x2_to_bf16x2_pair_sm121((uint16_t)(s0_tile.x & 0xFFFFu), sc0_e, sc0_o);
            e4m3x2_to_bf16x2_pair_sm121((uint16_t)(s1_tile.x & 0xFFFFu), sc1_e, sc1_o);
            run_mma_kslice(st, 0u,  p0[0],        p1[0],        sc0_e, sc1_e);
            run_mma_kslice(st, 1u,  p0[0] >> 16,  p1[0] >> 16,  sc0_o, sc1_o);
            e4m3x2_to_bf16x2_pair_sm121((uint16_t)(s0_tile.y & 0xFFFFu), sc0_e, sc0_o);
            e4m3x2_to_bf16x2_pair_sm121((uint16_t)(s1_tile.y & 0xFFFFu), sc1_e, sc1_o);
            run_mma_kslice(st, 4u,  p0[1],        p1[1],        sc0_e, sc1_e);
            run_mma_kslice(st, 5u,  p0[1] >> 16,  p1[1] >> 16,  sc0_o, sc1_o);
            e4m3x2_to_bf16x2_pair_sm121((uint16_t)(s0_tile.z & 0xFFFFu), sc0_e, sc0_o);
            e4m3x2_to_bf16x2_pair_sm121((uint16_t)(s1_tile.z & 0xFFFFu), sc1_e, sc1_o);
            run_mma_kslice(st, 8u,  p0[2],        p1[2],        sc0_e, sc1_e);
            run_mma_kslice(st, 9u,  p0[2] >> 16,  p1[2] >> 16,  sc0_o, sc1_o);
            e4m3x2_to_bf16x2_pair_sm121((uint16_t)(s0_tile.w & 0xFFFFu), sc0_e, sc0_o);
            e4m3x2_to_bf16x2_pair_sm121((uint16_t)(s1_tile.w & 0xFFFFu), sc1_e, sc1_o);
            run_mma_kslice(st, 12u, p0[3],        p1[3],        sc0_e, sc1_e);
            run_mma_kslice(st, 13u, p0[3] >> 16,  p1[3] >> 16,  sc0_o, sc1_o);
        }

        /* Repack second half (w0b/w1b) freeing w0a..w1b, then pipeline next K-tile's 256-bit W loads! */
        uint32_t p0[4], p1[4];
        m5_core_repack_nvfp4_u4_to_4p(w0b, t, p0[0], p0[1], p0[2], p0[3]);
        m5_core_repack_nvfp4_u4_to_4p(w1b, t, p1[0], p1[1], p1[2], p1[3]);

        if (ki + 1u < n_k) {
            const uint32_t w_off_next = (ki + 1u) * (K_CTA >> 1);
            const uint32_t s_off_next = (ki + 1u);
            if (valid0) { ld_w256(w0_row + w_off_next, w0a, w0b); s0_cur = s0_row128[s_off_next]; }
            if (valid1) { ld_w256(w1_row + w_off_next, w1a, w1b); s1_cur = s1_row128[s_off_next]; }
        }

        /* Second half (w0b/w1b): k-slices (2,3), (6,7), (10,11), (14,15) overlapping next W DRAM loads! */
        {
            uint32_t sc0_e, sc0_o, sc1_e, sc1_o;
            e4m3x2_to_bf16x2_pair_sm121((uint16_t)(s0_tile.x >> 16), sc0_e, sc0_o);
            e4m3x2_to_bf16x2_pair_sm121((uint16_t)(s1_tile.x >> 16), sc1_e, sc1_o);
            run_mma_kslice(st, 2u,  p0[0],        p1[0],        sc0_e, sc1_e);
            run_mma_kslice(st, 3u,  p0[0] >> 16,  p1[0] >> 16,  sc0_o, sc1_o);
            e4m3x2_to_bf16x2_pair_sm121((uint16_t)(s0_tile.y >> 16), sc0_e, sc0_o);
            e4m3x2_to_bf16x2_pair_sm121((uint16_t)(s1_tile.y >> 16), sc1_e, sc1_o);
            run_mma_kslice(st, 6u,  p0[1],        p1[1],        sc0_e, sc1_e);
            run_mma_kslice(st, 7u,  p0[1] >> 16,  p1[1] >> 16,  sc0_o, sc1_o);
            e4m3x2_to_bf16x2_pair_sm121((uint16_t)(s0_tile.z >> 16), sc0_e, sc0_o);
            e4m3x2_to_bf16x2_pair_sm121((uint16_t)(s1_tile.z >> 16), sc1_e, sc1_o);
            run_mma_kslice(st, 10u, p0[2],        p1[2],        sc0_e, sc1_e);
            run_mma_kslice(st, 11u, p0[2] >> 16,  p1[2] >> 16,  sc0_o, sc1_o);
            e4m3x2_to_bf16x2_pair_sm121((uint16_t)(s0_tile.w >> 16), sc0_e, sc0_o);
            e4m3x2_to_bf16x2_pair_sm121((uint16_t)(s1_tile.w >> 16), sc1_e, sc1_o);
            run_mma_kslice(st, 14u, p0[3],        p1[3],        sc0_e, sc1_e);
            run_mma_kslice(st, 15u, p0[3] >> 16,  p1[3] >> 16,  sc0_o, sc1_o);
        }
    }

    __syncthreads();

    if constexpr (IS_LM_HEAD) {
        const uint32_t r0 = wm * 16u + g;
        const uint32_t r1 = r0 + 8u;
        #pragma unroll
        for (uint32_t in = 0u; in < N_SUB; ++in) {
            const uint32_t ta = in * 8u + t * 2u;
            const uint32_t tb = ta + 1u;
            sm.s_out_f32[ta][r0] = d0[in] * eff_scale2;
            sm.s_out_f32[ta][r1] = d2[in] * eff_scale2;
            sm.s_out_f32[tb][r0] = d1[in] * eff_scale2;
            sm.s_out_f32[tb][r1] = d3[in] * eff_scale2;
        }
        __syncthreads();
        m5_pdl_launch_dependents();

        float* Y_f32 = reinterpret_cast<float*>(Y_raw);
        constexpr uint32_t M_VEC4    = M_TILE >> 2;
        constexpr uint32_t TOTAL_V4  = (uint32_t)N_TILE * M_VEC4;
        constexpr uint32_t OUT_ITERS = (TOTAL_V4 + THREADS - 1u) / THREADS;
        const bool vec_y = ((((uintptr_t)Y_raw) & 15u) == 0u) && ((rows & 3u) == 0u);
        #pragma unroll
        for (uint32_t it = 0u; it < OUT_ITERS; ++it) {
            const uint32_t idx = tid + it * THREADS;
            if (idx < TOTAL_V4) {
                const uint32_t tok = idx / M_VEC4;
                const uint32_t c4  = idx & (M_VEC4 - 1u);
                const uint32_t gt  = t0 + tok;
                const uint32_t gm  = bm0 + (c4 << 2);
                if (gt < T) {
                    if (vec_y && (gm + 4u <= rows)) {
                        *reinterpret_cast<float4*>(Y_f32 + (uint64_t)gt * rows + gm) =
                            *reinterpret_cast<const float4*>(&sm.s_out_f32[tok][c4 << 2]);
                    } else if (gm < rows) {
                        for (uint32_t j = 0u; j < 4u && gm + j < rows; ++j) {
                            Y_f32[(uint64_t)gt * rows + gm + j] = sm.s_out_f32[tok][(c4 << 2) + j];
                        }
                    }
                }
            }
        }
    } else {
        __nv_bfloat16* Y_bf16 = reinterpret_cast<__nv_bfloat16*>(Y_raw);
        constexpr uint32_t M_VEC8    = M_TILE >> 3;
        constexpr uint32_t TOTAL_V8  = (uint32_t)N_TILE * M_VEC8;
        constexpr uint32_t OUT_ITERS = (TOTAL_V8 + THREADS - 1u) / THREADS;
        const bool vec_y = ((((uintptr_t)Y_raw) & 15u) == 0u) && ((rows & 7u) == 0u);

        if constexpr (!FUSE_RELU2) {
            if (accumulate) {
                #pragma unroll
                for (uint32_t it = 0u; it < OUT_ITERS; ++it) {
                    const uint32_t idx = tid + it * THREADS;
                    if (idx < TOTAL_V8) {
                        const uint32_t tok = idx / M_VEC8;
                        const uint32_t c8  = idx & (M_VEC8 - 1u);
                        const uint32_t gt  = t0 + tok;
                        const uint32_t gm  = bm0 + (c8 << 3);
                        if (gt < T) {
                            if (vec_y && (gm + 8u <= rows)) {
                                *reinterpret_cast<uint4*>(&sm.s_out_bf16[tok][c8 << 3]) =
                                    *reinterpret_cast<const uint4*>(Y_bf16 + (uint64_t)gt * rows + gm);
                            } else if (gm < rows) {
                                for (uint32_t j = 0u; j < 8u && gm + j < rows; ++j) {
                                    sm.s_out_bf16[tok][(c8 << 3) + j] = Y_bf16[(uint64_t)gt * rows + gm + j];
                                }
                            }
                        }
                    }
                }
                __syncthreads();
            }
        }

        const uint32_t r0 = wm * 16u + g;
        const uint32_t r1 = r0 + 8u;
        #pragma unroll
        for (uint32_t in = 0u; in < N_SUB; ++in) {
            const uint32_t ta = in * 8u + t * 2u;
            const uint32_t tb = ta + 1u;
            float v0 = d0[in] * eff_scale2;
            float v1 = d1[in] * eff_scale2;
            float v2 = d2[in] * eff_scale2;
            float v3 = d3[in] * eff_scale2;
            if constexpr (!FUSE_RELU2) {
                if (accumulate) {
                    if (t0 + ta < T) {
                        if (valid0) v0 += __bfloat162float(sm.s_out_bf16[ta][r0]);
                        if (valid1) v2 += __bfloat162float(sm.s_out_bf16[ta][r1]);
                    }
                    if (t0 + tb < T) {
                        if (valid0) v1 += __bfloat162float(sm.s_out_bf16[tb][r0]);
                        if (valid1) v3 += __bfloat162float(sm.s_out_bf16[tb][r1]);
                    }
                }
            }
            sm.s_out_bf16[ta][r0] = __float2bfloat16_rn(v0);
            sm.s_out_bf16[ta][r1] = __float2bfloat16_rn(v2);
            sm.s_out_bf16[tb][r0] = __float2bfloat16_rn(v1);
            sm.s_out_bf16[tb][r1] = __float2bfloat16_rn(v3);
        }
        __syncthreads();
        m5_pdl_launch_dependents();

        const float inv_clamp = (FUSE_RELU2 && relu2_clamp > 0.0f) ? fast_rcp_f32(relu2_clamp) : 0.0f;
        #pragma unroll
        for (uint32_t it = 0u; it < OUT_ITERS; ++it) {
            const uint32_t idx = tid + it * THREADS;
            if (idx < TOTAL_V8) {
                const uint32_t tok = idx / M_VEC8;
                const uint32_t c8  = idx & (M_VEC8 - 1u);
                const uint32_t gt  = t0 + tok;
                const uint32_t gm  = bm0 + (c8 << 3);
                if (gt < T) {
                    if (vec_y && (gm + 8u <= rows)) {
                        uint4 v4 = *reinterpret_cast<const uint4*>(&sm.s_out_bf16[tok][c8 << 3]);
                        if constexpr (FUSE_RELU2) {
                            v4 = m5_bf16x8_clamped_relu2(v4, relu2_clamp, inv_clamp);
                        }
                        *reinterpret_cast<uint4*>(Y_bf16 + (uint64_t)gt * rows + gm) = v4;
                    } else if (gm < rows) {
                        for (uint32_t j = 0u; j < 8u && gm + j < rows; ++j) {
                            __nv_bfloat16 val = sm.s_out_bf16[tok][(c8 << 3) + j];
                            if constexpr (FUSE_RELU2) {
                                val = __float2bfloat16_rn(
                                    m5_dev_clamped_relu2_epilogue(__bfloat162float(val), relu2_clamp, inv_clamp));
                            }
                            Y_bf16[(uint64_t)gt * rows + gm + j] = val;
                        }
                    }
                }
            }
        }
    }
}

template <bool IS_LM_HEAD, bool FUSE_RELU2 = false, bool WHT16 = false>
inline void launch_nvfp4_hmma_batched(
    const __nv_bfloat16* X,
    const uint8_t* W_packed,
    const uint8_t* W_scale,
    float scale2,
    void* Y_raw,
    uint32_t T, uint32_t rows, uint32_t cols,
    bool accumulate,
    cudaStream_t stream,
    float relu2_clamp = 0.0f,
    uint32_t wht16_seed = 0u)
{
    dim3 block(128u);
    const bool aligned_k256 = ((cols & 255u) == 0u) && ((((uintptr_t)W_packed) & 31u) == 0u)
                           && ((((uintptr_t)W_scale) & 15u) == 0u);
    if constexpr (!IS_LM_HEAD) {
        /* Tiny-M NVFP4 projections (e.g. k_proj/v_proj 256x3072 = 0.43 MB):
         * M_TILE=16, WARPS_K=4 (K_CTA=512) + N_TILE=8 with L2-cached W saturates all 48 SMs! */
        if (rows <= 512u && ((cols & 511u) == 0u)) {
            const uint32_t gx = (rows + 15u) / 16u;
            if (rows <= 256u || T <= 8u) {
                const uint32_t gy = (T + 7u) / 8u;
                m5_launch_pdl(k_linear_nvfp4_hmma<8, 1, 4, false, true, FUSE_RELU2, WHT16>, dim3(gx, gy), block, 0, stream,
                    X, W_packed, W_scale, scale2, Y_raw, T, rows, cols, accumulate, relu2_clamp, wht16_seed);
            } else {
                const uint32_t gy = (T + 15u) / 16u;
                m5_launch_pdl(k_linear_nvfp4_hmma<16, 1, 4, false, true, FUSE_RELU2, WHT16>, dim3(gx, gy), block, 0, stream,
                    X, W_packed, W_scale, scale2, Y_raw, T, rows, cols, accumulate, relu2_clamp, wht16_seed);
            }
            return;
        }
    }
    /* High-bandwidth 256-bit (128B full cache-line/row) path for large solo rows > 4608
     * (mlp_up 12288x3072, gdp_in 18528x3072): M_TILE=64, WARPS_K=1, K_CTA=256!
     * Keep rows <= 4608 (shared_up 4096x3072 on aux_stream) on (2,2) so concurrent fc1_latent_proj
     * on main_stream is never SMEM-starved on GB10's 48 SMs. */
    if (rows > 4608u && aligned_k256) {
        const uint32_t gx = (rows + 63u) / 64u;
        if (T <= 8u) {
            m5_launch_pdl(k_linear_nvfp4_hmma_k256<8, 4, 1, IS_LM_HEAD, false, FUSE_RELU2, WHT16>, dim3(gx, 1u), block, 0, stream,
                X, W_packed, W_scale, scale2, Y_raw, T, rows, cols, accumulate, relu2_clamp, wht16_seed);
        } else if (T <= 16u) {
            m5_launch_pdl(k_linear_nvfp4_hmma_k256<16, 4, 1, IS_LM_HEAD, false, FUSE_RELU2, WHT16>, dim3(gx, 1u), block, 0, stream,
                X, W_packed, W_scale, scale2, Y_raw, T, rows, cols, accumulate, relu2_clamp, wht16_seed);
        } else {
            const uint32_t gy = (T + 31u) / 32u;
            m5_launch_pdl(k_linear_nvfp4_hmma_k256<32, 4, 1, IS_LM_HEAD, false, FUSE_RELU2, WHT16>, dim3(gx, gy), block, 0, stream,
                X, W_packed, W_scale, scale2, Y_raw, T, rows, cols, accumulate, relu2_clamp, wht16_seed);
        }
        return;
    }
    /* Medium-M NVFP4 projections (gdp_out 3072x1536, shared_down 3072x4096, o_proj 3072x4096,
     * mlp_down 3072x12288): M_TILE=32, WARPS_K=2 (K_CTA=256) gives exact 2.0-wave SM saturation on 48 SMs! */
    if (rows <= 4608u && ((cols & 255u) == 0u)) {
        const uint32_t gx = (rows + 31u) / 32u;
        if (T <= 8u) {
            m5_launch_pdl(k_linear_nvfp4_hmma<8, 2, 2, IS_LM_HEAD, false, FUSE_RELU2, WHT16>, dim3(gx, 1u), block, 0, stream,
                X, W_packed, W_scale, scale2, Y_raw, T, rows, cols, accumulate, relu2_clamp, wht16_seed);
        } else if (T <= 16u) {
            m5_launch_pdl(k_linear_nvfp4_hmma<16, 2, 2, IS_LM_HEAD, false, FUSE_RELU2, WHT16>, dim3(gx, 1u), block, 0, stream,
                X, W_packed, W_scale, scale2, Y_raw, T, rows, cols, accumulate, relu2_clamp, wht16_seed);
        } else {
            const uint32_t gy = (T + 31u) / 32u;
            m5_launch_pdl(k_linear_nvfp4_hmma<32, 2, 2, IS_LM_HEAD, false, FUSE_RELU2, WHT16>, dim3(gx, gy), block, 0, stream,
                X, W_packed, W_scale, scale2, Y_raw, T, rows, cols, accumulate, relu2_clamp, wht16_seed);
        }
        return;
    }
    /* Fallback for large-M with cols%256!=0 or unaligned W: M_TILE=64, WARPS_K=1 (K_CTA=128). */
    const uint32_t gx = (rows + 63u) / 64u;
    if (T <= 8u) {
        m5_launch_pdl(k_linear_nvfp4_hmma<8, 4, 1, IS_LM_HEAD, false, FUSE_RELU2, WHT16>, dim3(gx, 1u), block, 0, stream,
            X, W_packed, W_scale, scale2, Y_raw, T, rows, cols, accumulate, relu2_clamp, wht16_seed);
    } else if (T <= 16u) {
        m5_launch_pdl(k_linear_nvfp4_hmma<16, 4, 1, IS_LM_HEAD, false, FUSE_RELU2, WHT16>, dim3(gx, 1u), block, 0, stream,
            X, W_packed, W_scale, scale2, Y_raw, T, rows, cols, accumulate, relu2_clamp, wht16_seed);
    } else {
        const uint32_t gy = (T + 31u) / 32u;
        m5_launch_pdl(k_linear_nvfp4_hmma<32, 4, 1, IS_LM_HEAD, false, FUSE_RELU2, WHT16>, dim3(gx, gy), block, 0, stream,
            X, W_packed, W_scale, scale2, Y_raw, T, rows, cols, accumulate, relu2_clamp, wht16_seed);
    }
}

template <bool IS_LM_HEAD, bool FUSE_RELU2 = false>
inline void launch_bf16_hmma_batched(
    const __nv_bfloat16* X,
    const __nv_bfloat16* W,
    void* Y_raw,
    uint32_t T, uint32_t rows, uint32_t cols,
    bool accumulate,
    cudaStream_t stream,
    float relu2_clamp = 0.0f)
{
    dim3 block(128u);
    const bool aligned_k64 = ((cols & 63u) == 0u) && ((((uintptr_t)W) & 31u) == 0u);
    if constexpr (!IS_LM_HEAD) {
        /* Small-M BF16 projections (idx_k_proj 128x3072, idx_q_proj 512x3072, fc1_latent 768x3072):
         * For rows in (256, 1536] with 32B-aligned W (fc1_latent 768x3072), 256-bit full cache-line
         * k_linear_bf16_hmma_k64<N_TILE, 1, 4> halves barrier count and thread sync overhead! */
        if (rows <= 1536u && ((cols & 255u) == 0u)) {
            const uint32_t gx = (rows + 15u) / 16u;
            if (rows <= 256u) {
                const uint32_t gy = (T + 7u) / 8u;
                m5_launch_pdl(k_linear_bf16_hmma<8, 1, 8, false, true, FUSE_RELU2>, dim3(gx, gy), dim3(256u), 0, stream,
                    X, W, Y_raw, T, rows, cols, accumulate, relu2_clamp);
            } else if (aligned_k64) {
                if (T <= 8u) {
                    m5_launch_pdl(k_linear_bf16_hmma_k64<8, 1, 4, false, false, FUSE_RELU2>, dim3(gx, 1u), block, 0, stream,
                        X, W, Y_raw, T, rows, cols, accumulate, relu2_clamp);
                } else if (T <= 16u) {
                    m5_launch_pdl(k_linear_bf16_hmma_k64<16, 1, 4, false, false, FUSE_RELU2>, dim3(gx, 1u), block, 0, stream,
                        X, W, Y_raw, T, rows, cols, accumulate, relu2_clamp);
                } else {
                    const uint32_t gy = (T + 31u) / 32u;
                    m5_launch_pdl(k_linear_bf16_hmma_k64<32, 1, 4, false, false, FUSE_RELU2>, dim3(gx, gy), block, 0, stream,
                        X, W, Y_raw, T, rows, cols, accumulate, relu2_clamp);
                }
            } else if (T <= 8u) {
                m5_launch_pdl(k_linear_bf16_hmma<8, 1, 8, false, false, FUSE_RELU2>, dim3(gx, 1u), dim3(256u), 0, stream,
                    X, W, Y_raw, T, rows, cols, accumulate, relu2_clamp);
            } else if (T <= 16u) {
                m5_launch_pdl(k_linear_bf16_hmma<16, 1, 8, false, false, FUSE_RELU2>, dim3(gx, 1u), dim3(256u), 0, stream,
                    X, W, Y_raw, T, rows, cols, accumulate, relu2_clamp);
            } else {
                const uint32_t gy = (T + 31u) / 32u;
                m5_launch_pdl(k_linear_bf16_hmma<32, 1, 8, false, false, FUSE_RELU2>, dim3(gx, gy), dim3(256u), 0, stream,
                    X, W, Y_raw, T, rows, cols, accumulate, relu2_clamp);
            }
            return;
        }
        /* Skinny-K medium-M BF16 projections (fc2_latent 3072x768): 256-bit full cache-line
         * k_linear_bf16_hmma_k64<N_TILE, 2, 2> gives 96 CTAs (2.0 waves) & 2x fewer K-barriers! */
        if (rows < 4096u && aligned_k64 && ((cols & 127u) == 0u)) {
            const uint32_t gx = (rows + 31u) / 32u;
            if (T <= 8u) {
                m5_launch_pdl(k_linear_bf16_hmma_k64<8, 2, 2, false, false, FUSE_RELU2>, dim3(gx, 1u), block, 0, stream,
                    X, W, Y_raw, T, rows, cols, accumulate, relu2_clamp);
            } else if (T <= 16u) {
                m5_launch_pdl(k_linear_bf16_hmma_k64<16, 2, 2, false, false, FUSE_RELU2>, dim3(gx, 1u), block, 0, stream,
                    X, W, Y_raw, T, rows, cols, accumulate, relu2_clamp);
            } else {
                const uint32_t gy = (T + 31u) / 32u;
                m5_launch_pdl(k_linear_bf16_hmma_k64<32, 2, 2, false, false, FUSE_RELU2>, dim3(gx, gy), block, 0, stream,
                    X, W, Y_raw, T, rows, cols, accumulate, relu2_clamp);
            }
            return;
        }
        if (rows < 4096u && ((cols & 63u) == 0u)) {
            const uint32_t gx = (rows + 31u) / 32u;
            if (T <= 8u) {
                m5_launch_pdl(k_linear_bf16_hmma<8, 2, 2, false, false, FUSE_RELU2>, dim3(gx, 1u), block, 0, stream,
                    X, W, Y_raw, T, rows, cols, accumulate, relu2_clamp);
            } else if (T <= 16u) {
                m5_launch_pdl(k_linear_bf16_hmma<16, 2, 2, false, false, FUSE_RELU2>, dim3(gx, 1u), block, 0, stream,
                    X, W, Y_raw, T, rows, cols, accumulate, relu2_clamp);
            } else {
                const uint32_t gy = (T + 31u) / 32u;
                m5_launch_pdl(k_linear_bf16_hmma<32, 2, 2, false, false, FUSE_RELU2>, dim3(gx, gy), block, 0, stream,
                    X, W, Y_raw, T, rows, cols, accumulate, relu2_clamp);
            }
            return;
        }
    } else if (rows < 4096u && ((cols & 63u) == 0u)) {
        const uint32_t gx = (rows + 31u) / 32u;
        if (T <= 8u) {
            m5_launch_pdl(k_linear_bf16_hmma<8, 2, 2, true, false, false>, dim3(gx, 1u), block, 0, stream,
                X, W, Y_raw, T, rows, cols, accumulate, 0.0f);
        } else if (T <= 16u) {
            m5_launch_pdl(k_linear_bf16_hmma<16, 2, 2, true, false, false>, dim3(gx, 1u), block, 0, stream,
                X, W, Y_raw, T, rows, cols, accumulate, 0.0f);
        } else {
            const uint32_t gy = (T + 31u) / 32u;
            m5_launch_pdl(k_linear_bf16_hmma<32, 2, 2, true, false, false>, dim3(gx, gy), block, 0, stream,
                X, W, Y_raw, T, rows, cols, accumulate, 0.0f);
        }
        return;
    }
    const uint32_t gx = (rows + 63u) / 64u;
    if (T <= 8u) {
        m5_launch_pdl(k_linear_bf16_hmma<8, 4, 1, IS_LM_HEAD, false, FUSE_RELU2>, dim3(gx, 1u), block, 0, stream,
            X, W, Y_raw, T, rows, cols, accumulate, relu2_clamp);
    } else if (T <= 16u) {
        m5_launch_pdl(k_linear_bf16_hmma<16, 4, 1, IS_LM_HEAD, false, FUSE_RELU2>, dim3(gx, 1u), block, 0, stream,
            X, W, Y_raw, T, rows, cols, accumulate, relu2_clamp);
    } else {
        const uint32_t gy = (T + 31u) / 32u;
        m5_launch_pdl(k_linear_bf16_hmma<32, 4, 1, IS_LM_HEAD, false, FUSE_RELU2>, dim3(gx, gy), block, 0, stream,
            X, W, Y_raw, T, rows, cols, accumulate, relu2_clamp);
    }
}

__device__ __forceinline__ void m5_e4m3x2_to_f32x2(uint16_t s2, float& s_lo, float& s_hi) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    uint32_t b;
    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(b) : "h"(s2));
    s_lo = bf16x2_lo_f32(b);
    s_hi = bf16x2_hi_f32(b);
#else
    s_lo = m5_e4m3_to_f32((uint8_t)(s2 & 0xFFu));
    s_hi = m5_e4m3_to_f32((uint8_t)(s2 >> 8));
#endif
}

__device__ __forceinline__ float m5_e2m1x8_f32x8_fma(
    float acc, uint32_t packed8,
    float f0, float f1, float f2, float f3,
    float f4, float f5, float f6, float f7)
{
    uint32_t w0, w1, w2, w3;
    e2m1x8_to_bf16x2x4_sm121(packed8, w0, w1, w2, w3);
    acc = fmaf(bf16x2_lo_f32(w0), f0, acc);
    acc = fmaf(bf16x2_hi_f32(w0), f1, acc);
    acc = fmaf(bf16x2_lo_f32(w1), f2, acc);
    acc = fmaf(bf16x2_hi_f32(w1), f3, acc);
    acc = fmaf(bf16x2_lo_f32(w2), f4, acc);
    acc = fmaf(bf16x2_hi_f32(w2), f5, acc);
    acc = fmaf(bf16x2_lo_f32(w3), f6, acc);
    acc = fmaf(bf16x2_hi_f32(w3), f7, acc);
    return acc;
}

template <int NT>
__device__ __forceinline__ void m5_e2m1x4_smem_nt_fma(
    uint32_t w0, uint32_t w1,
    const float4& x0, const float4& x1, const float4& x2, const float4& x3,
    float& d0, float& d1, float& d2, float& d3)
{
    const float wf0 = bf16x2_lo_f32(w0), wf1 = bf16x2_hi_f32(w0);
    const float wf2 = bf16x2_lo_f32(w1), wf3 = bf16x2_hi_f32(w1);
    d0 = fmaf(wf0, x0.x, d0); d0 = fmaf(wf1, x0.y, d0); d0 = fmaf(wf2, x0.z, d0); d0 = fmaf(wf3, x0.w, d0);
    if constexpr (NT >= 2) {
        d1 = fmaf(wf0, x1.x, d1); d1 = fmaf(wf1, x1.y, d1); d1 = fmaf(wf2, x1.z, d1); d1 = fmaf(wf3, x1.w, d1);
    }
    if constexpr (NT >= 3) {
        d2 = fmaf(wf0, x2.x, d2); d2 = fmaf(wf1, x2.y, d2); d2 = fmaf(wf2, x2.z, d2); d2 = fmaf(wf3, x2.w, d2);
    }
    if constexpr (NT >= 4) {
        d3 = fmaf(wf0, x3.x, d3); d3 = fmaf(wf1, x3.y, d3); d3 = fmaf(wf2, x3.z, d3); d3 = fmaf(wf3, x3.w, d3);
    }
}

template <int NT>
__device__ __forceinline__ void m5_e2m1x8_smem_nt_fma(
    uint32_t packed8,
    const float4* __restrict__ x0, const float4* __restrict__ x1,
    const float4* __restrict__ x2, const float4* __restrict__ x3,
    uint32_t off,
    float& d0, float& d1, float& d2, float& d3)
{
    uint32_t w0, w1, w2, w3;
    e2m1x8_to_bf16x2x4_sm121(packed8, w0, w1, w2, w3);
    m5_e2m1x4_smem_nt_fma<NT>(w0, w1, x0[off], x1[off], x2[off], x3[off], d0, d1, d2, d3);
    m5_e2m1x4_smem_nt_fma<NT>(w2, w3, x0[off + 1u], x1[off + 1u], x2[off + 1u], x3[off + 1u], d0, d1, d2, d3);
}

/* Dedicated aligned SM121 T==1 NVFP4 kernel (0-ULP bit-exact to k_linear_nvfp4<1>):
 *   - Unpacks X (BF16x8 -> 8 FP32) ONCE and shares across ROWS_PER_W rows (up to 4x less X L1/ALU!).
 *   - Uses m5_ld_evict_first_128b (NO L2::256B overfetch!) + single 16-bit coalesced E4M3x2 scale load.
 *   - Pre-issues blk==lane cold weights before m5_pdl_wait_fenced for SM121 PDL overlap.
 *   - Caller guarantees (cols & 31)==0, (rows % ROWS_PER_W)==0, 16B-aligned X & W_packed, 2B-aligned W_scale. */
template <int WARPS, int ROWS_PER_W, bool IS_LM_HEAD, bool FUSE_RELU2 = false, bool WHT16 = false>
__global__ void __launch_bounds__(WARPS * 32) k_linear_nvfp4_t1_fast(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W_packed,
    const uint8_t* __restrict__ W_scale,
    float scale2,
    void* __restrict__ Y_raw,
    uint32_t rows, uint32_t cols,
    bool accumulate,
    float relu2_clamp = 0.0f,
    uint32_t wht16_seed = 0u)
{
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t row0    = (blockIdx.x * (uint32_t)WARPS + warp_id) * (uint32_t)ROWS_PER_W;
    if (row0 >= rows) return;

    const uint32_t n_blk32   = cols >> 5; /* 1 uint4 packed = 32 FP4 elems = 2 block-16s */
    const uint64_t l2_pol    = l2_evict_first_policy();
    const uint4*   xv        = reinterpret_cast<const uint4*>(X);
    const uint4*   wv0       = reinterpret_cast<const uint4*>(W_packed) + (uint64_t)row0 * n_blk32;
    const uint16_t* sv0      = reinterpret_cast<const uint16_t*>(W_scale) + (uint64_t)row0 * n_blk32;
    const float    eff_scale2 = WHT16 ? (scale2 * 0.25f) : scale2;

    float acc[ROWS_PER_W];
    #pragma unroll
    for (int r = 0; r < ROWS_PER_W; ++r) acc[r] = 0.0f;

    auto proc_blk = [&](uint32_t blk, const uint4 (&wv)[ROWS_PER_W], const uint16_t (&sv)[ROWS_PER_W]) {
        const uint4* xb = xv + (blk << 2);
        if constexpr (WHT16) {
            float sc_lo[ROWS_PER_W], sc_hi[ROWS_PER_W];
            #pragma unroll
            for (int r = 0; r < ROWS_PER_W; ++r) {
                m5_e4m3x2_to_f32x2(sv[r], sc_lo[r], sc_hi[r]);
            }
            /* Split block-0 (0..15) and block-1 (16..31) to keep live X regs at 16 (zero spills!). */
            {
                const uint4 x0 = m5_pdl_ld_u4(xb + 0);
                const uint4 x1 = m5_pdl_ld_u4(xb + 1);
                float xf0, xf1, xf2, xf3, xf4, xf5, xf6, xf7;
                float xf8, xf9, xf10, xf11, xf12, xf13, xf14, xf15;
                m5_unpack_bf16x16_f32(x0, x1, xf0, xf1, xf2, xf3, xf4, xf5, xf6, xf7,
                                      xf8, xf9, xf10, xf11, xf12, xf13, xf14, xf15);
                m5_rht16_inreg_f32<false>(xf0, xf1, xf2, xf3, xf4, xf5, xf6, xf7,
                                          xf8, xf9, xf10, xf11, xf12, xf13, xf14, xf15,
                                          blk << 5, wht16_seed);
                #pragma unroll
                for (int r = 0; r < ROWS_PER_W; ++r) {
                    float p0 = m5_e2m1x8_f32x8_fma(0.0f, wv[r].x, xf0, xf1, xf2, xf3, xf4, xf5, xf6, xf7);
                    p0       = m5_e2m1x8_f32x8_fma(p0,   wv[r].y, xf8, xf9, xf10, xf11, xf12, xf13, xf14, xf15);
                    acc[r]   = fmaf(p0, sc_lo[r], acc[r]);
                }
            }
            {
                const uint4 x2 = m5_pdl_ld_u4(xb + 2);
                const uint4 x3 = m5_pdl_ld_u4(xb + 3);
                float xf0, xf1, xf2, xf3, xf4, xf5, xf6, xf7;
                float xf8, xf9, xf10, xf11, xf12, xf13, xf14, xf15;
                m5_unpack_bf16x16_f32(x2, x3, xf0, xf1, xf2, xf3, xf4, xf5, xf6, xf7,
                                      xf8, xf9, xf10, xf11, xf12, xf13, xf14, xf15);
                m5_rht16_inreg_f32<false>(xf0, xf1, xf2, xf3, xf4, xf5, xf6, xf7,
                                          xf8, xf9, xf10, xf11, xf12, xf13, xf14, xf15,
                                          (blk << 5) + 16u, wht16_seed);
                #pragma unroll
                for (int r = 0; r < ROWS_PER_W; ++r) {
                    float p1 = m5_e2m1x8_f32x8_fma(0.0f, wv[r].z, xf0, xf1, xf2, xf3, xf4, xf5, xf6, xf7);
                    p1       = m5_e2m1x8_f32x8_fma(p1,   wv[r].w, xf8, xf9, xf10, xf11, xf12, xf13, xf14, xf15);
                    acc[r]   = fmaf(p1, sc_hi[r], acc[r]);
                }
            }
        } else {
            const uint4 x0 = m5_pdl_ld_u4(xb + 0);
            const uint4 x1 = m5_pdl_ld_u4(xb + 1);
            const uint4 x2 = m5_pdl_ld_u4(xb + 2);
            const uint4 x3 = m5_pdl_ld_u4(xb + 3);
            const float xf0  = bf16x2_lo_f32(x0.x), xf1  = bf16x2_hi_f32(x0.x);
            const float xf2  = bf16x2_lo_f32(x0.y), xf3  = bf16x2_hi_f32(x0.y);
            const float xf4  = bf16x2_lo_f32(x0.z), xf5  = bf16x2_hi_f32(x0.z);
            const float xf6  = bf16x2_lo_f32(x0.w), xf7  = bf16x2_hi_f32(x0.w);
            const float xf8  = bf16x2_lo_f32(x1.x), xf9  = bf16x2_hi_f32(x1.x);
            const float xf10 = bf16x2_lo_f32(x1.y), xf11 = bf16x2_hi_f32(x1.y);
            const float xf12 = bf16x2_lo_f32(x1.z), xf13 = bf16x2_hi_f32(x1.z);
            const float xf14 = bf16x2_lo_f32(x1.w), xf15 = bf16x2_hi_f32(x1.w);
            const float xf16 = bf16x2_lo_f32(x2.x), xf17 = bf16x2_hi_f32(x2.x);
            const float xf18 = bf16x2_lo_f32(x2.y), xf19 = bf16x2_hi_f32(x2.y);
            const float xf20 = bf16x2_lo_f32(x2.z), xf21 = bf16x2_hi_f32(x2.z);
            const float xf22 = bf16x2_lo_f32(x2.w), xf23 = bf16x2_hi_f32(x2.w);
            const float xf24 = bf16x2_lo_f32(x3.x), xf25 = bf16x2_hi_f32(x3.x);
            const float xf26 = bf16x2_lo_f32(x3.y), xf27 = bf16x2_hi_f32(x3.y);
            const float xf28 = bf16x2_lo_f32(x3.z), xf29 = bf16x2_hi_f32(x3.z);
            const float xf30 = bf16x2_lo_f32(x3.w), xf31 = bf16x2_hi_f32(x3.w);
            #pragma unroll
            for (int r = 0; r < ROWS_PER_W; ++r) {
                float sc_lo, sc_hi;
                m5_e4m3x2_to_f32x2(sv[r], sc_lo, sc_hi);
                float p0 = m5_e2m1x8_f32x8_fma(0.0f, wv[r].x, xf0, xf1, xf2, xf3, xf4, xf5, xf6, xf7);
                p0       = m5_e2m1x8_f32x8_fma(p0,   wv[r].y, xf8, xf9, xf10, xf11, xf12, xf13, xf14, xf15);
                acc[r]   = fmaf(p0, sc_lo, acc[r]);
                float p1 = m5_e2m1x8_f32x8_fma(0.0f, wv[r].z, xf16, xf17, xf18, xf19, xf20, xf21, xf22, xf23);
                p1       = m5_e2m1x8_f32x8_fma(p1,   wv[r].w, xf24, xf25, xf26, xf27, xf28, xf29, xf30, xf31);
                acc[r]   = fmaf(p1, sc_hi, acc[r]);
            }
        }
    };

    uint4 w_pre[ROWS_PER_W];
    uint16_t s_pre[ROWS_PER_W];
    if (lane < n_blk32) {
        #pragma unroll
        for (int r = 0; r < ROWS_PER_W; ++r) {
            w_pre[r] = m5_ld_evict_first_128b(wv0 + (uint64_t)r * n_blk32 + lane, l2_pol);
            s_pre[r] = sv0[(uint64_t)r * n_blk32 + lane];
        }
    }
    m5_pdl_wait_fenced((uint32_t)(cols == 0xFFFFFFFFu));
    if (lane < n_blk32) {
        proc_blk(lane, w_pre, s_pre);
    }
    for (uint32_t blk = lane + 32u; blk < n_blk32; blk += 32u) {
        uint4 wv[ROWS_PER_W];
        uint16_t sv[ROWS_PER_W];
        #pragma unroll
        for (int r = 0; r < ROWS_PER_W; ++r) {
            wv[r] = m5_ld_evict_first_128b(wv0 + (uint64_t)r * n_blk32 + blk, l2_pol);
            sv[r] = sv0[(uint64_t)r * n_blk32 + blk];
        }
        proc_blk(blk, wv, sv);
    }

    m5_pdl_launch_dependents();

    #pragma unroll
    for (int r = 0; r < ROWS_PER_W; ++r) {
        const float v = warp_sum(acc[r] * eff_scale2);
        if (lane == 0u) {
            store_linear_out<IS_LM_HEAD, FUSE_RELU2>(Y_raw, (uint64_t)(row0 + (uint32_t)r), v, accumulate, relu2_clamp);
        }
    }
}

/* SM121 high-throughput T in {2,3,4} NVFP4 SMEM-staged kernel (0-ULP bit-exact to k_linear_nvfp4<4>):
 *   - Cooperatively stages padded FP32 X[NT][32][36] (ZERO LDS.128 bank conflicts).
 *   - Unpacks each E2M1x8 weight word ONCE and reuses across all NT tokens (up to 4x fewer unpacks!).
 *   - Uses m5_ld_evict_first_128b (NO L2::256B overfetch!) + single 16-bit E4M3x2 scale load.
 *   - Caller guarantees T % NT == 0, rows % ROWS_PER_W == 0, cols % 32 == 0, 16B-aligned X & W_packed, 2B-aligned W_scale. */
template <int NT, int WARPS, int ROWS_PER_W, bool IS_LM_HEAD, bool FUSE_RELU2 = false, bool WHT16 = false>
__global__ void __launch_bounds__(WARPS * 32, (!WHT16 && ROWS_PER_W == 1 && NT == 4 ? 5 : 4)) k_linear_nvfp4_tm_smem(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W_packed,
    const uint8_t* __restrict__ W_scale,
    float scale2,
    void* __restrict__ Y_raw,
    uint32_t T, uint32_t rows, uint32_t cols,
    bool accumulate,
    float relu2_clamp = 0.0f,
    uint32_t wht16_seed = 0u)
{
    constexpr uint32_t K_TILE_BLKS = 32u;
    constexpr uint32_t STRIDE      = 36u;
    __shared__ __align__(16) float s_x[(uint32_t)NT * K_TILE_BLKS * STRIDE];

    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t row0    = (blockIdx.x * (uint32_t)WARPS + warp_id) * (uint32_t)ROWS_PER_W;
    const uint32_t t0      = blockIdx.y * (uint32_t)NT;
    const bool     active  = (row0 + (uint32_t)ROWS_PER_W <= rows && t0 + (uint32_t)NT <= T);

    const uint32_t n_blk32   = cols >> 5;
    const uint32_t vec_cols  = cols >> 3;
    const uint64_t l2_pol    = l2_evict_first_policy();
    const uint4*   xv_base   = reinterpret_cast<const uint4*>(X) + (uint64_t)t0 * vec_cols;
    const uint4*   wv_base   = reinterpret_cast<const uint4*>(W_packed) + (uint64_t)row0 * n_blk32;
    const uint16_t* sv_base  = reinterpret_cast<const uint16_t*>(W_scale) + (uint64_t)row0 * n_blk32;
    const float    eff_scale2 = WHT16 ? (scale2 * 0.25f) : scale2;

    float acc[ROWS_PER_W][NT];
    #pragma unroll
    for (int r = 0; r < ROWS_PER_W; ++r) {
        #pragma unroll
        for (int k = 0; k < NT; ++k) acc[r][k] = 0.0f;
    }

    constexpr uint32_t THREADS_PER_TOK = (NT == 2) ? ((WARPS * 32u) / 2u) : ((WARPS * 32u) / 4u);
    const uint32_t tk = threadIdx.x / THREADS_PER_TOK;
    const uint32_t lt = threadIdx.x & (THREADS_PER_TOK - 1u);

    m5_pdl_wait();

    for (uint32_t blk0 = 0u; blk0 < n_blk32; blk0 += K_TILE_BLKS) {
        const uint32_t tile_blks = (n_blk32 - blk0 < K_TILE_BLKS) ? (n_blk32 - blk0) : K_TILE_BLKS;
        if (tk < (uint32_t)NT && t0 + (uint32_t)NT <= T) {
            if constexpr (WHT16) {
                const uint32_t blk_16 = tile_blks << 1;
                for (uint32_t u16 = lt; u16 < blk_16; u16 += THREADS_PER_TOK) {
                    const uint32_t b    = u16 >> 1;
                    const uint32_t half = u16 & 1u;
                    const uint4*   xptr = xv_base + (uint64_t)tk * vec_cols + ((blk0 + b) << 2) + (half << 1);
                    const uint4    x8_0 = m5_pdl_ld_u4(xptr + 0);
                    const uint4    x8_1 = m5_pdl_ld_u4(xptr + 1);
                    float v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15;
                    m5_unpack_bf16x16_f32(x8_0, x8_1, v0, v1, v2, v3, v4, v5, v6, v7,
                                          v8, v9, v10, v11, v12, v13, v14, v15);
                    m5_rht16_inreg_f32<false>(v0, v1, v2, v3, v4, v5, v6, v7,
                                              v8, v9, v10, v11, v12, v13, v14, v15,
                                              ((blk0 + b) << 5) + (half << 4), wht16_seed);
                    float4* dst = reinterpret_cast<float4*>(s_x + (tk * K_TILE_BLKS + b) * STRIDE + (half << 4));
                    dst[0] = make_float4(v0,  v1,  v2,  v3);
                    dst[1] = make_float4(v4,  v5,  v6,  v7);
                    dst[2] = make_float4(v8,  v9,  v10, v11);
                    dst[3] = make_float4(v12, v13, v14, v15);
                }
            } else {
                const uint32_t blk_u4 = tile_blks << 2;
                for (uint32_t u = lt; u < blk_u4; u += THREADS_PER_TOK) {
                    const uint32_t b = u >> 2;
                    const uint32_t q = u & 3u;
                    const uint4 x8 = m5_pdl_ld_u4(xv_base + (uint64_t)tk * vec_cols + ((blk0 + b) << 2) + q);
                    float4* dst = reinterpret_cast<float4*>(s_x + (tk * K_TILE_BLKS + b) * STRIDE + (q << 3));
                    dst[0] = make_float4(bf16x2_lo_f32(x8.x), bf16x2_hi_f32(x8.x),
                                         bf16x2_lo_f32(x8.y), bf16x2_hi_f32(x8.y));
                    dst[1] = make_float4(bf16x2_lo_f32(x8.z), bf16x2_hi_f32(x8.z),
                                         bf16x2_lo_f32(x8.w), bf16x2_hi_f32(x8.w));
                }
            }
        }
        __syncthreads();

        if (active && lane < tile_blks) {
            const uint32_t blk = blk0 + lane;
            const float4* x0 = reinterpret_cast<const float4*>(s_x + (0u * K_TILE_BLKS + lane) * STRIDE);
            const float4* x1 = reinterpret_cast<const float4*>(s_x + (1u * K_TILE_BLKS + lane) * STRIDE);
            const float4* x2 = (NT >= 3) ? reinterpret_cast<const float4*>(s_x + (2u * K_TILE_BLKS + lane) * STRIDE) : x0;
            const float4* x3 = (NT >= 4) ? reinterpret_cast<const float4*>(s_x + (3u * K_TILE_BLKS + lane) * STRIDE) : x0;
            #pragma unroll
            for (int r = 0; r < ROWS_PER_W; ++r) {
                const uint4 w4 = m5_ld_evict_first_128b(wv_base + (uint64_t)r * n_blk32 + blk, l2_pol);
                const uint16_t s16 = sv_base[(uint64_t)r * n_blk32 + blk];
                float sc_lo, sc_hi;
                m5_e4m3x2_to_f32x2(s16, sc_lo, sc_hi);

                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                m5_e2m1x8_smem_nt_fma<NT>(w4.x, x0, x1, x2, x3, 0u, d0, d1, d2, d3);
                m5_e2m1x8_smem_nt_fma<NT>(w4.y, x0, x1, x2, x3, 2u, d0, d1, d2, d3);
                acc[r][0] = fmaf(d0, sc_lo, acc[r][0]);
                if constexpr (NT >= 2) acc[r][1] = fmaf(d1, sc_lo, acc[r][1]);
                if constexpr (NT >= 3) acc[r][2] = fmaf(d2, sc_lo, acc[r][2]);
                if constexpr (NT >= 4) acc[r][3] = fmaf(d3, sc_lo, acc[r][3]);

                d0 = 0.0f; d1 = 0.0f; d2 = 0.0f; d3 = 0.0f;
                m5_e2m1x8_smem_nt_fma<NT>(w4.z, x0, x1, x2, x3, 4u, d0, d1, d2, d3);
                m5_e2m1x8_smem_nt_fma<NT>(w4.w, x0, x1, x2, x3, 6u, d0, d1, d2, d3);
                acc[r][0] = fmaf(d0, sc_hi, acc[r][0]);
                if constexpr (NT >= 2) acc[r][1] = fmaf(d1, sc_hi, acc[r][1]);
                if constexpr (NT >= 3) acc[r][2] = fmaf(d2, sc_hi, acc[r][2]);
                if constexpr (NT >= 4) acc[r][3] = fmaf(d3, sc_hi, acc[r][3]);
            }
        }
        __syncthreads();
    }

    m5_pdl_launch_dependents();

    if (active) {
        #pragma unroll
        for (int r = 0; r < ROWS_PER_W; ++r) {
            #pragma unroll
            for (int k = 0; k < NT; ++k) {
                const float v = warp_sum(acc[r][k] * eff_scale2);
                if (lane == 0u) {
                    store_linear_out<IS_LM_HEAD, FUSE_RELU2>(
                        Y_raw, (uint64_t)(t0 + (uint32_t)k) * rows + (row0 + (uint32_t)r), v, accumulate, relu2_clamp);
                }
            }
        }
    }
}

template <int T_TILE, bool IS_LM_HEAD = false, bool FUSE_RELU2 = false, bool WHT16 = false>
__global__ void __launch_bounds__(128) k_linear_nvfp4(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W_packed,
    const uint8_t* __restrict__ W_scale,
    float scale2,
    void* __restrict__ Y_raw,
    uint32_t T, uint32_t rows, uint32_t cols,
    bool accumulate,
    float relu2_clamp = 0.0f,
    uint32_t wht16_seed = 0u)
{
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t row0    = (blockIdx.x * 4u + warp_id) * 2u;
    const uint32_t t0      = blockIdx.y * (uint32_t)T_TILE;
    if (row0 >= rows || t0 >= T) return;

    const uint32_t nt         = (T - t0 < (uint32_t)T_TILE) ? (T - t0) : (uint32_t)T_TILE;
    const bool     valid1     = (row0 + 1u < rows);
    const uint32_t half_cols  = cols >> 1;
    const uint32_t n_blk16    = cols >> 4;
    const uint64_t l2_pol     = l2_evict_first_policy();
    const float    eff_scale2 = WHT16 ? (scale2 * 0.25f) : scale2;

    const uint8_t* w0_row = W_packed + (uint64_t)row0 * half_cols;
    const uint8_t* w1_row = w0_row + half_cols;
    const uint8_t* s0_row = W_scale + (uint64_t)row0 * n_blk16;
    const uint8_t* s1_row = s0_row + n_blk16;

    float acc0[T_TILE];
    float acc1[T_TILE];
    #pragma unroll
    for (int k = 0; k < T_TILE; ++k) { acc0[k] = 0.0f; acc1[k] = 0.0f; }

    const bool fast_u4 = ((cols & 31u) == 0u) && ((((uintptr_t)X | (uintptr_t)W_packed) & 15u) == 0u);
    if (fast_u4) {
        const uint32_t n_blk32  = cols >> 5;
        const uint32_t vec_cols = cols >> 3;
        const uint4* xv_base = reinterpret_cast<const uint4*>(X) + (uint64_t)t0 * vec_cols;
        const uint4* wv0     = reinterpret_cast<const uint4*>(w0_row);
        const uint4* wv1     = reinterpret_cast<const uint4*>(w1_row);

        auto proc_nvfp4_blk = [&](uint32_t blk, const uint4& w0, float sc0_lo, float sc0_hi,
                                  const uint4& w1, float sc1_lo, float sc1_hi) {
            #pragma unroll
            for (int k = 0; k < T_TILE; ++k) {
                if ((uint32_t)k < nt) {
                    const uint4* xb = xv_base + (uint64_t)k * vec_cols + (blk << 2);
                    if constexpr (WHT16) {
                        {
                            const uint4 x0 = m5_pdl_ld_u4(xb + 0);
                            const uint4 x1 = m5_pdl_ld_u4(xb + 1);
                            float xf0, xf1, xf2, xf3, xf4, xf5, xf6, xf7;
                            float xf8, xf9, xf10, xf11, xf12, xf13, xf14, xf15;
                            m5_unpack_bf16x16_f32(x0, x1, xf0, xf1, xf2, xf3, xf4, xf5, xf6, xf7,
                                                  xf8, xf9, xf10, xf11, xf12, xf13, xf14, xf15);
                            m5_rht16_inreg_f32<false>(xf0, xf1, xf2, xf3, xf4, xf5, xf6, xf7,
                                                      xf8, xf9, xf10, xf11, xf12, xf13, xf14, xf15,
                                                      blk << 5, wht16_seed);
                            float d0_lo = m5_e2m1x8_f32x8_fma(0.0f, w0.x, xf0, xf1, xf2, xf3, xf4, xf5, xf6, xf7);
                            d0_lo       = m5_e2m1x8_f32x8_fma(d0_lo, w0.y, xf8, xf9, xf10, xf11, xf12, xf13, xf14, xf15);
                            acc0[k]     = fmaf(d0_lo, sc0_lo, acc0[k]);
                            if (valid1) {
                                float d1_lo = m5_e2m1x8_f32x8_fma(0.0f, w1.x, xf0, xf1, xf2, xf3, xf4, xf5, xf6, xf7);
                                d1_lo       = m5_e2m1x8_f32x8_fma(d1_lo, w1.y, xf8, xf9, xf10, xf11, xf12, xf13, xf14, xf15);
                                acc1[k]     = fmaf(d1_lo, sc1_lo, acc1[k]);
                            }
                        }
                        {
                            const uint4 x2 = m5_pdl_ld_u4(xb + 2);
                            const uint4 x3 = m5_pdl_ld_u4(xb + 3);
                            float xf0, xf1, xf2, xf3, xf4, xf5, xf6, xf7;
                            float xf8, xf9, xf10, xf11, xf12, xf13, xf14, xf15;
                            m5_unpack_bf16x16_f32(x2, x3, xf0, xf1, xf2, xf3, xf4, xf5, xf6, xf7,
                                                  xf8, xf9, xf10, xf11, xf12, xf13, xf14, xf15);
                            m5_rht16_inreg_f32<false>(xf0, xf1, xf2, xf3, xf4, xf5, xf6, xf7,
                                                      xf8, xf9, xf10, xf11, xf12, xf13, xf14, xf15,
                                                      (blk << 5) + 16u, wht16_seed);
                            float d0_hi = m5_e2m1x8_f32x8_fma(0.0f, w0.z, xf0, xf1, xf2, xf3, xf4, xf5, xf6, xf7);
                            d0_hi       = m5_e2m1x8_f32x8_fma(d0_hi, w0.w, xf8, xf9, xf10, xf11, xf12, xf13, xf14, xf15);
                            acc0[k]     = fmaf(d0_hi, sc0_hi, acc0[k]);
                            if (valid1) {
                                float d1_hi = m5_e2m1x8_f32x8_fma(0.0f, w1.z, xf0, xf1, xf2, xf3, xf4, xf5, xf6, xf7);
                                d1_hi       = m5_e2m1x8_f32x8_fma(d1_hi, w1.w, xf8, xf9, xf10, xf11, xf12, xf13, xf14, xf15);
                                acc1[k]     = fmaf(d1_hi, sc1_hi, acc1[k]);
                            }
                        }
                    } else {
                        float d0_lo = 0.0f, d1_lo = 0.0f;
                        {
                            const uint4 x0 = m5_pdl_ld_u4(xb + 0);
                            d0_lo = m5_e2m1x8_bf16x8_fma(0.0f, w0.x, x0);
                            if (valid1) d1_lo = m5_e2m1x8_bf16x8_fma(0.0f, w1.x, x0);
                        }
                        {
                            const uint4 x1 = m5_pdl_ld_u4(xb + 1);
                            d0_lo = m5_e2m1x8_bf16x8_fma(d0_lo, w0.y, x1);
                            if (valid1) d1_lo = m5_e2m1x8_bf16x8_fma(d1_lo, w1.y, x1);
                        }
                        acc0[k] = fmaf(d0_lo, sc0_lo, acc0[k]);
                        if (valid1) acc1[k] = fmaf(d1_lo, sc1_lo, acc1[k]);

                        float d0_hi = 0.0f, d1_hi = 0.0f;
                        {
                            const uint4 x2 = m5_pdl_ld_u4(xb + 2);
                            d0_hi = m5_e2m1x8_bf16x8_fma(0.0f, w0.z, x2);
                            if (valid1) d1_hi = m5_e2m1x8_bf16x8_fma(0.0f, w1.z, x2);
                        }
                        {
                            const uint4 x3 = m5_pdl_ld_u4(xb + 3);
                            d0_hi = m5_e2m1x8_bf16x8_fma(d0_hi, w0.w, x3);
                            if (valid1) d1_hi = m5_e2m1x8_bf16x8_fma(d1_hi, w1.w, x3);
                        }
                        acc0[k] = fmaf(d0_hi, sc0_hi, acc0[k]);
                        if (valid1) acc1[k] = fmaf(d1_hi, sc1_hi, acc1[k]);
                    }
                }
            }
        };

        uint4 w0_p{}, w1_p{};
        float sc0_lo_p = 0.0f, sc0_hi_p = 0.0f, sc1_lo_p = 0.0f, sc1_hi_p = 0.0f;
        if (lane < n_blk32) {
            w0_p     = ld_evict_first_u4(wv0 + lane, l2_pol);
            sc0_lo_p = m5_e4m3_to_f32(s0_row[lane * 2u]);
            sc0_hi_p = m5_e4m3_to_f32(s0_row[lane * 2u + 1u]);
            if (valid1) {
                w1_p     = ld_evict_first_u4(wv1 + lane, l2_pol);
                sc1_lo_p = m5_e4m3_to_f32(s1_row[lane * 2u]);
                sc1_hi_p = m5_e4m3_to_f32(s1_row[lane * 2u + 1u]);
            }
        }
        m5_pdl_wait_fenced((uint32_t)(cols == 0xFFFFFFFFu));
        if (lane < n_blk32) {
            proc_nvfp4_blk(lane, w0_p, sc0_lo_p, sc0_hi_p, w1_p, sc1_lo_p, sc1_hi_p);
        }
        for (uint32_t blk = lane + 32u; blk < n_blk32; blk += 32u) {
            const uint4 w0 = ld_evict_first_u4(wv0 + blk, l2_pol);
            const float sc0_lo = m5_e4m3_to_f32(s0_row[blk * 2u]);
            const float sc0_hi = m5_e4m3_to_f32(s0_row[blk * 2u + 1u]);
            uint4 w1{};
            float sc1_lo = 0.0f, sc1_hi = 0.0f;
            if (valid1) {
                w1 = ld_evict_first_u4(wv1 + blk, l2_pol);
                sc1_lo = m5_e4m3_to_f32(s1_row[blk * 2u]);
                sc1_hi = m5_e4m3_to_f32(s1_row[blk * 2u + 1u]);
            }
            proc_nvfp4_blk(blk, w0, sc0_lo, sc0_hi, w1, sc1_lo, sc1_hi);
        }
    } else {
        m5_pdl_wait();
        const __nv_bfloat16* x_base = X + (uint64_t)t0 * cols;
        if constexpr (WHT16) {
            const uint32_t half_cols_aligned = (half_cols + 31u) & ~31u;
            const uint32_t g8 = lane & 7u;
            for (uint32_t hi = lane; hi < half_cols_aligned; hi += 32u) {
                const bool in_b = (hi < half_cols);
                const uint32_t blk = hi >> 3;
                const float sc0 = in_b ? m5_e4m3_to_f32(s0_row[blk]) : 0.0f;
                const float2 w0_2 = in_b ? m5_fp4x2_to_f32x2(w0_row[hi]) : make_float2(0.0f, 0.0f);
                float sc1 = 0.0f;
                float2 w1_2 = make_float2(0.0f, 0.0f);
                if (in_b && valid1) {
                    sc1 = m5_e4m3_to_f32(s1_row[blk]);
                    w1_2 = m5_fp4x2_to_f32x2(w1_row[hi]);
                }
                const uint32_t c = hi << 1;
                #pragma unroll
                for (int k = 0; k < T_TILE; ++k) {
                    if ((uint32_t)k < nt) {
                        float x0 = in_b ? m5_wht16_apply_sign_f32(
                            __bfloat162float(m5_pdl_ld_bf16(x_base + (uint64_t)k * cols + c)), c, wht16_seed) : 0.0f;
                        float x1 = in_b ? m5_wht16_apply_sign_f32(
                            __bfloat162float(m5_pdl_ld_bf16(x_base + (uint64_t)k * cols + c + 1u)), c + 1u, wht16_seed) : 0.0f;
                        m5_wht16_bfly(x0, x1);
                        float o0, o1;
                        o0 = __shfl_xor_sync(0xffffffffu, x0, 1); x0 = (g8 & 1u) ? (o0 - x0) : (x0 + o0);
                        o1 = __shfl_xor_sync(0xffffffffu, x1, 1); x1 = (g8 & 1u) ? (o1 - x1) : (x1 + o1);
                        o0 = __shfl_xor_sync(0xffffffffu, x0, 2); x0 = (g8 & 2u) ? (o0 - x0) : (x0 + o0);
                        o1 = __shfl_xor_sync(0xffffffffu, x1, 2); x1 = (g8 & 2u) ? (o1 - x1) : (x1 + o1);
                        o0 = __shfl_xor_sync(0xffffffffu, x0, 4); x0 = (g8 & 4u) ? (o0 - x0) : (x0 + o0);
                        o1 = __shfl_xor_sync(0xffffffffu, x1, 4); x1 = (g8 & 4u) ? (o1 - x1) : (x1 + o1);
                        if (in_b) {
                            acc0[k] = fmaf(x0 * w0_2.x + x1 * w0_2.y, sc0, acc0[k]);
                            if (valid1) acc1[k] = fmaf(x0 * w1_2.x + x1 * w1_2.y, sc1, acc1[k]);
                        }
                    }
                }
            }
        } else {
            for (uint32_t hi = lane; hi < half_cols; hi += 32u) {
                const uint32_t blk = hi >> 3; /* 8 packed bytes = 16 elements */
                const float sc0 = m5_e4m3_to_f32(s0_row[blk]);
                const float2 w0_2 = m5_fp4x2_to_f32x2(w0_row[hi]);
                float sc1 = 0.0f;
                float2 w1_2 = make_float2(0.0f, 0.0f);
                if (valid1) {
                    sc1 = m5_e4m3_to_f32(s1_row[blk]);
                    w1_2 = m5_fp4x2_to_f32x2(w1_row[hi]);
                }
                const uint32_t c = hi << 1;
                #pragma unroll
                for (int k = 0; k < T_TILE; ++k) {
                    if ((uint32_t)k < nt) {
                        const float x0 = __bfloat162float(m5_pdl_ld_bf16(x_base + (uint64_t)k * cols + c));
                        const float x1 = __bfloat162float(m5_pdl_ld_bf16(x_base + (uint64_t)k * cols + c + 1u));
                        acc0[k] = fmaf(x0 * w0_2.x + x1 * w0_2.y, sc0, acc0[k]);
                        if (valid1) acc1[k] = fmaf(x0 * w1_2.x + x1 * w1_2.y, sc1, acc1[k]);
                    }
                }
            }
        }
    }

    m5_pdl_launch_dependents();

    #pragma unroll
    for (int k = 0; k < T_TILE; ++k) {
        if ((uint32_t)k < nt) {
            const float r0 = warp_sum(acc0[k] * eff_scale2);
            if (lane == 0u) {
                store_linear_out<IS_LM_HEAD, FUSE_RELU2>(Y_raw, (uint64_t)(t0 + (uint32_t)k) * rows + row0, r0, accumulate, relu2_clamp);
            }
            if (valid1) {
                const float r1 = warp_sum(acc1[k] * eff_scale2);
                if (lane == 0u) {
                    store_linear_out<IS_LM_HEAD, FUSE_RELU2>(Y_raw, (uint64_t)(t0 + (uint32_t)k) * rows + (row0 + 1u), r1, accumulate, relu2_clamp);
                }
            }
        }
    }
}

template <int T_TILE, bool FUSE_RELU2 = false>
__global__ void __launch_bounds__(128) k_linear_mxfp4(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W_packed,
    const uint8_t* __restrict__ W_scale,
    __nv_bfloat16* __restrict__ Y,
    uint32_t T, uint32_t rows, uint32_t cols,
    bool accumulate,
    float relu2_clamp = 0.0f)
{
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t row0    = (blockIdx.x * 4u + warp_id) * 2u;
    const uint32_t t0      = blockIdx.y * (uint32_t)T_TILE;
    if (row0 >= rows || t0 >= T) return;

    const uint32_t nt       = (T - t0 < (uint32_t)T_TILE) ? (T - t0) : (uint32_t)T_TILE;
    const bool     valid1   = (row0 + 1u < rows);
    const uint32_t half_cols = cols >> 1;
    const uint32_t n_blk32  = cols >> 5;
    const uint64_t l2_pol   = l2_evict_first_policy();

    const uint8_t* w0_row = W_packed + (uint64_t)row0 * half_cols;
    const uint8_t* w1_row = w0_row + half_cols;
    const uint8_t* s0_row = W_scale + (uint64_t)row0 * n_blk32;
    const uint8_t* s1_row = s0_row + n_blk32;

    float acc0[T_TILE];
    float acc1[T_TILE];
    #pragma unroll
    for (int k = 0; k < T_TILE; ++k) { acc0[k] = 0.0f; acc1[k] = 0.0f; }

    const bool fast_u4 = ((cols & 31u) == 0u) && ((((uintptr_t)X | (uintptr_t)W_packed) & 15u) == 0u);
    if (fast_u4) {
        const uint32_t vec_cols = cols >> 3;
        const uint4* xv_base = reinterpret_cast<const uint4*>(X) + (uint64_t)t0 * vec_cols;
        const uint4* wv0     = reinterpret_cast<const uint4*>(w0_row);
        const uint4* wv1     = reinterpret_cast<const uint4*>(w1_row);

        for (uint32_t blk = lane; blk < n_blk32; blk += 32u) {
            const uint4 w0 = ld_evict_first_u4(wv0 + blk, l2_pol);
            const float sc0 = ue8m0_to_f32(s0_row[blk]);
            uint4 w1{};
            float sc1 = 0.0f;
            if (valid1) {
                w1 = ld_evict_first_u4(wv1 + blk, l2_pol);
                sc1 = ue8m0_to_f32(s1_row[blk]);
            }
            #pragma unroll
            for (int k = 0; k < T_TILE; ++k) {
                if ((uint32_t)k < nt) {
                    const uint4* xb = xv_base + (uint64_t)k * vec_cols + (blk << 2);
                    float d0 = 0.0f, d1 = 0.0f;
                    {
                        const uint4 x0 = xb[0];
                        d0 = m5_e2m1x8_bf16x8_fma(0.0f, w0.x, x0);
                        if (valid1) d1 = m5_e2m1x8_bf16x8_fma(0.0f, w1.x, x0);
                    }
                    {
                        const uint4 x1 = xb[1];
                        d0 = m5_e2m1x8_bf16x8_fma(d0, w0.y, x1);
                        if (valid1) d1 = m5_e2m1x8_bf16x8_fma(d1, w1.y, x1);
                    }
                    {
                        const uint4 x2 = xb[2];
                        d0 = m5_e2m1x8_bf16x8_fma(d0, w0.z, x2);
                        if (valid1) d1 = m5_e2m1x8_bf16x8_fma(d1, w1.z, x2);
                    }
                    {
                        const uint4 x3 = xb[3];
                        d0 = m5_e2m1x8_bf16x8_fma(d0, w0.w, x3);
                        if (valid1) d1 = m5_e2m1x8_bf16x8_fma(d1, w1.w, x3);
                    }
                    acc0[k] = fmaf(d0, sc0, acc0[k]);
                    if (valid1) acc1[k] = fmaf(d1, sc1, acc1[k]);
                }
            }
        }
    } else {
        const __nv_bfloat16* x_base = X + (uint64_t)t0 * cols;
        for (uint32_t hi = lane; hi < half_cols; hi += 32u) {
            const uint32_t blk = hi >> 4;
            const float sc0 = ue8m0_to_f32(s0_row[blk]);
            const float2 w0_2 = m5_fp4x2_to_f32x2(w0_row[hi]);
            float sc1 = 0.0f;
            float2 w1_2 = make_float2(0.0f, 0.0f);
            if (valid1) {
                sc1 = ue8m0_to_f32(s1_row[blk]);
                w1_2 = m5_fp4x2_to_f32x2(w1_row[hi]);
            }
            const uint32_t c = hi << 1;
            #pragma unroll
            for (int k = 0; k < T_TILE; ++k) {
                if ((uint32_t)k < nt) {
                    const float x0 = __bfloat162float(x_base[(uint64_t)k * cols + c]);
                    const float x1 = __bfloat162float(x_base[(uint64_t)k * cols + c + 1u]);
                    acc0[k] = fmaf(x0 * w0_2.x + x1 * w0_2.y, sc0, acc0[k]);
                    if (valid1) acc1[k] = fmaf(x0 * w1_2.x + x1 * w1_2.y, sc1, acc1[k]);
                }
            }
        }
    }

    #pragma unroll
    for (int k = 0; k < T_TILE; ++k) {
        if ((uint32_t)k < nt) {
            const float r0 = warp_sum(acc0[k]);
            if (lane == 0u) {
                store_linear_out<false, FUSE_RELU2>(Y, (uint64_t)(t0 + (uint32_t)k) * rows + row0, r0, accumulate, relu2_clamp);
            }
            if (valid1) {
                const float r1 = warp_sum(acc1[k]);
                if (lane == 0u) {
                    store_linear_out<false, FUSE_RELU2>(Y, (uint64_t)(t0 + (uint32_t)k) * rows + (row0 + 1u), r1, accumulate, relu2_clamp);
                }
            }
        }
    }
}

template <M5WeightFormat FMT, int ROWS_PER_WARP, bool IS_LM_HEAD, bool FUSE_RELU2 = false>
__global__ void __launch_bounds__(128) k_linear_fp8_t1(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W,
    const float* __restrict__ scale_f32,
    float scale_tensor,
    void* __restrict__ Y_raw,
    uint32_t rows, uint32_t cols,
    bool accumulate,
    float relu2_clamp = 0.0f)
{
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t row0    = (blockIdx.x * 4u + warp_id) * (uint32_t)ROWS_PER_WARP;
    if (row0 >= rows) return;

    const uint64_t l2_pol = l2_evict_first_policy();
    float acc[ROWS_PER_WARP];
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) acc[r] = 0.0f;

    /* Note: ROWS_PER_WARP is 2 or 4, both divide 128 -> all rows in warp share row0 >> 7! */
    const uint32_t s_cols = (cols + 127u) >> 7;
    const float*   s_blk_row = (FMT == M5_WEIGHT_FP8_BLOCK128)
                             ? (scale_f32 + (uint64_t)(row0 >> 7) * s_cols)
                             : nullptr;

    const bool fast_u4 = ((cols & 15u) == 0u) && ((((uintptr_t)X | (uintptr_t)W) & 15u) == 0u);
    if (fast_u4) {
        const uint32_t vec16 = cols >> 4; /* 16 E4M3 = 16B = uint4 */
        const uint4* xv = reinterpret_cast<const uint4*>(X);
        const uint4* wv = reinterpret_cast<const uint4*>(W);

        for (uint32_t vi = lane; vi < vec16; vi += 32u) {
            const uint4 x0 = xv[vi * 2u];
            const uint4 x1 = xv[vi * 2u + 1u];
            const float blk_sc = (FMT == M5_WEIGHT_FP8_BLOCK128) ? s_blk_row[vi >> 3] : 1.0f;
            #pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) {
                const uint32_t rr = row0 + (uint32_t)r;
                if (rr < rows) {
                    const uint4 w16 = ld_evict_first_u4(wv + (uint64_t)rr * vec16 + vi, l2_pol);
                    if constexpr (FMT == M5_WEIGHT_FP8_BLOCK128) {
                        acc[r] = fmaf(m5_e4m3x16_bf16x16_fma(0.0f, w16, x0, x1), blk_sc, acc[r]);
                    } else {
                        acc[r] = m5_e4m3x16_bf16x16_fma(acc[r], w16, x0, x1);
                    }
                }
            }
        }
    } else {
        for (uint32_t c = lane; c < cols; c += 32u) {
            const float xv = __bfloat162float(X[c]);
            const float blk_sc = (FMT == M5_WEIGHT_FP8_BLOCK128) ? s_blk_row[c >> 7] : 1.0f;
            #pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) {
                const uint32_t rr = row0 + (uint32_t)r;
                if (rr < rows) {
                    const float wv = m5_e4m3_to_f32(W[(uint64_t)rr * cols + c]);
                    if constexpr (FMT == M5_WEIGHT_FP8_BLOCK128) {
                        acc[r] = fmaf(xv, wv * blk_sc, acc[r]);
                    } else {
                        acc[r] = fmaf(xv, wv, acc[r]);
                    }
                }
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        const uint32_t rr = row0 + (uint32_t)r;
        if (rr < rows) {
            float v = acc[r];
            if constexpr (FMT == M5_WEIGHT_FP8_TENSOR) {
                v *= scale_tensor;
            } else if constexpr (FMT == M5_WEIGHT_FP8_CHANNEL) {
                v *= scale_f32[rr];
            }
            v = warp_sum(v);
            if (lane == 0u) store_linear_out<IS_LM_HEAD, FUSE_RELU2>(Y_raw, (uint64_t)rr, v, accumulate, relu2_clamp);
        }
    }
}

template <M5WeightFormat FMT, int T_TILE, bool IS_LM_HEAD, bool FUSE_RELU2 = false>
__global__ void __launch_bounds__(128) k_linear_fp8_tm(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W,
    const float* __restrict__ scale_f32,
    float scale_tensor,
    void* __restrict__ Y_raw,
    uint32_t T, uint32_t rows, uint32_t cols,
    bool accumulate,
    float relu2_clamp = 0.0f)
{
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t row0    = (blockIdx.x * 4u + warp_id) * 2u;
    const uint32_t t0      = blockIdx.y * (uint32_t)T_TILE;
    if (row0 >= rows || t0 >= T) return;

    const uint32_t nt     = (T - t0 < (uint32_t)T_TILE) ? (T - t0) : (uint32_t)T_TILE;
    const bool     valid1 = (row0 + 1u < rows);
    const uint64_t l2_pol = l2_evict_first_policy();

    const uint32_t s_cols = (cols + 127u) >> 7;
    const float*   s_blk_row = (FMT == M5_WEIGHT_FP8_BLOCK128)
                             ? (scale_f32 + (uint64_t)(row0 >> 7) * s_cols)
                             : nullptr;

    float acc0[T_TILE];
    float acc1[T_TILE];
    #pragma unroll
    for (int k = 0; k < T_TILE; ++k) { acc0[k] = 0.0f; acc1[k] = 0.0f; }

    const bool fast_u4 = ((cols & 15u) == 0u) && ((((uintptr_t)X | (uintptr_t)W) & 15u) == 0u);
    if (fast_u4) {
        const uint32_t vec16    = cols >> 4;
        const uint32_t vec_cols = cols >> 3;
        const uint4* xv_base = reinterpret_cast<const uint4*>(X) + (uint64_t)t0 * vec_cols;
        const uint4* wv0     = reinterpret_cast<const uint4*>(W) + (uint64_t)row0 * vec16;
        const uint4* wv1     = wv0 + vec16;

        for (uint32_t vi = lane; vi < vec16; vi += 32u) {
            const uint4 w0 = ld_evict_first_u4(wv0 + vi, l2_pol);
            uint4 w1{};
            if (valid1) w1 = ld_evict_first_u4(wv1 + vi, l2_pol);
            const float blk_sc = (FMT == M5_WEIGHT_FP8_BLOCK128) ? s_blk_row[vi >> 3] : 1.0f;

            #pragma unroll
            for (int k = 0; k < T_TILE; ++k) {
                if ((uint32_t)k < nt) {
                    const uint4* xb = xv_base + (uint64_t)k * vec_cols + (vi << 1);
                    const uint4 x0 = xb[0];
                    const uint4 x1 = xb[1];
                    if constexpr (FMT == M5_WEIGHT_FP8_BLOCK128) {
                        acc0[k] = fmaf(m5_e4m3x16_bf16x16_fma(0.0f, w0, x0, x1), blk_sc, acc0[k]);
                        if (valid1) acc1[k] = fmaf(m5_e4m3x16_bf16x16_fma(0.0f, w1, x0, x1), blk_sc, acc1[k]);
                    } else {
                        acc0[k] = m5_e4m3x16_bf16x16_fma(acc0[k], w0, x0, x1);
                        if (valid1) acc1[k] = m5_e4m3x16_bf16x16_fma(acc1[k], w1, x0, x1);
                    }
                }
            }
        }
    } else {
        const __nv_bfloat16* x_base = X + (uint64_t)t0 * cols;
        const uint8_t* w0p = W + (uint64_t)row0 * cols;
        const uint8_t* w1p = w0p + cols;
        for (uint32_t c = lane; c < cols; c += 32u) {
            const float blk_sc = (FMT == M5_WEIGHT_FP8_BLOCK128) ? s_blk_row[c >> 7] : 1.0f;
            float w0v = m5_e4m3_to_f32(w0p[c]);
            float w1v = valid1 ? m5_e4m3_to_f32(w1p[c]) : 0.0f;
            if constexpr (FMT == M5_WEIGHT_FP8_BLOCK128) {
                w0v *= blk_sc;
                w1v *= blk_sc;
            }
            #pragma unroll
            for (int k = 0; k < T_TILE; ++k) {
                if ((uint32_t)k < nt) {
                    const float xv = __bfloat162float(x_base[(uint64_t)k * cols + c]);
                    acc0[k] = fmaf(xv, w0v, acc0[k]);
                    if (valid1) acc1[k] = fmaf(xv, w1v, acc1[k]);
                }
            }
        }
    }

    const float sc0 = (FMT == M5_WEIGHT_FP8_TENSOR) ? scale_tensor
                    : (FMT == M5_WEIGHT_FP8_CHANNEL) ? scale_f32[row0] : 1.0f;
    const float sc1 = (FMT == M5_WEIGHT_FP8_TENSOR) ? scale_tensor
                    : (FMT == M5_WEIGHT_FP8_CHANNEL && valid1) ? scale_f32[row0 + 1u] : 1.0f;

    #pragma unroll
    for (int k = 0; k < T_TILE; ++k) {
        if ((uint32_t)k < nt) {
            const float r0 = warp_sum(acc0[k] * sc0);
            if (lane == 0u) {
                store_linear_out<IS_LM_HEAD, FUSE_RELU2>(Y_raw, (uint64_t)(t0 + (uint32_t)k) * rows + row0, r0, accumulate, relu2_clamp);
            }
            if (valid1) {
                const float r1 = warp_sum(acc1[k] * sc1);
                if (lane == 0u) {
                    store_linear_out<IS_LM_HEAD, FUSE_RELU2>(Y_raw, (uint64_t)(t0 + (uint32_t)k) * rows + (row0 + 1u), r1, accumulate, relu2_clamp);
                }
            }
        }
    }
}

__global__ void k_dequant_fp8_to_bf16(
    const uint8_t* __restrict__ src_e4m3,
    uint32_t fmt,
    const uint8_t* __restrict__ scale_u8,
    const float* __restrict__ scale_f32,
    float scale_tensor,
    __nv_bfloat16* __restrict__ dst_bf16,
    uint32_t src_rows, uint32_t src_cols,
    bool transpose)
{
    const uint32_t r = blockIdx.x;
    const uint32_t c = blockIdx.y * blockDim.x + threadIdx.x;
    if (r >= src_rows || c >= src_cols) return;
    const uint64_t idx = (uint64_t)r * src_cols + c;

    float sc = 1.0f;
    if (fmt == (uint32_t)M5_WEIGHT_MXFP8) {
        sc = ue8m0_to_f32(scale_u8[(uint64_t)r * (src_cols >> 5) + (c >> 5)]);
    } else if (fmt == (uint32_t)M5_WEIGHT_FP8_TENSOR) {
        sc = scale_tensor;
    } else if (fmt == (uint32_t)M5_WEIGHT_FP8_CHANNEL) {
        sc = scale_f32[r];
    } else if (fmt == (uint32_t)M5_WEIGHT_FP8_BLOCK128) {
        const uint32_t s_cols = (src_cols + 127u) >> 7;
        sc = scale_f32[(uint64_t)(r >> 7) * s_cols + (c >> 7)];
    }

    const __nv_bfloat16 v = __float2bfloat16_rn(m5_e4m3_to_f32(src_e4m3[idx]) * sc);
    const uint64_t dst_idx = transpose ? ((uint64_t)c * src_rows + r) : idx;
    dst_bf16[dst_idx] = v;
}

__global__ void k_transpose_bf16(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    uint32_t src_rows, uint32_t src_cols)
{
    const uint32_t r = blockIdx.x;
    const uint32_t c = blockIdx.y * blockDim.x + threadIdx.x;
    if (r >= src_rows || c >= src_cols) return;
    const uint64_t idx = (uint64_t)r * src_cols + c;
    dst[(uint64_t)c * src_rows + r] = src[idx];
}

__global__ void k_compute_global_amax(
    const __nv_bfloat16* __restrict__ src,
    uint64_t N,
    float* __restrict__ out_amax)
{
    __shared__ float s_max[32];
    float local_max = 0.0f;
    const uint64_t stride = (uint64_t)gridDim.x * blockDim.x;
    for (uint64_t i = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x; i < N; i += stride) {
        local_max = fmaxf(local_max, fabsf(__bfloat162float(src[i])));
    }
    local_max = warp_max(local_max);
    if ((threadIdx.x & 31u) == 0u) s_max[threadIdx.x >> 5] = local_max;
    __syncthreads();
    if (threadIdx.x == 0u) {
        float m = 0.0f;
        const uint32_t nw = blockDim.x >> 5;
        for (uint32_t w = 0u; w < nw; ++w) m = fmaxf(m, s_max[w]);
        /* Atomic FP32 max for non-negative values via integer CAS */
        unsigned int* addr = reinterpret_cast<unsigned int*>(out_amax);
        unsigned int old = *addr;
        unsigned int desired = __float_as_uint(m);
        while (desired > old) {
            unsigned int prev = atomicCAS(addr, old, desired);
            if (prev == old) break;
            old = prev;
        }
    }
}

__global__ void __launch_bounds__(256) k_compute_global_amax_wht16(
    const __nv_bfloat16* __restrict__ src,
    uint32_t rows, uint32_t cols,
    uint32_t wht16_seed,
    float* __restrict__ out_amax)
{
    __shared__ float s_max[8];
    const uint32_t n_blocks = cols >> 4;
    const uint4*   src4     = reinterpret_cast<const uint4*>(src);
    float local_max = 0.0f;
    for (uint32_t r = blockIdx.x; r < rows; r += gridDim.x) {
        const uint64_t row_blk = (uint64_t)r * n_blocks;
        for (uint32_t cb = threadIdx.x; cb < n_blocks; cb += blockDim.x) {
            const uint64_t bid = row_blk + cb;
            const uint4 r0 = src4[(bid << 1) + 0u];
            const uint4 r1 = src4[(bid << 1) + 1u];
            float v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15;
            m5_unpack_bf16x16_f32(r0, r1, v0, v1, v2, v3, v4, v5, v6, v7,
                                  v8, v9, v10, v11, v12, v13, v14, v15);
            m5_rht16_inreg_f32<true>(v0, v1, v2, v3, v4, v5, v6, v7,
                                     v8, v9, v10, v11, v12, v13, v14, v15,
                                     cb << 4, wht16_seed);
            const float m0 = fmaxf(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))),
                                   fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7))));
            const float m1 = fmaxf(fmaxf(fmaxf(fabsf(v8), fabsf(v9)), fmaxf(fabsf(v10), fabsf(v11))),
                                   fmaxf(fmaxf(fabsf(v12), fabsf(v13)), fmaxf(fabsf(v14), fabsf(v15))));
            local_max = fmaxf(local_max, fmaxf(m0, m1));
        }
    }
    local_max = warp_max(local_max);
    if ((threadIdx.x & 31u) == 0u) s_max[threadIdx.x >> 5] = local_max;
    __syncthreads();
    if (threadIdx.x == 0u) {
        float m = 0.0f;
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) m = fmaxf(m, s_max[w]);
        unsigned int* addr = reinterpret_cast<unsigned int*>(out_amax);
        unsigned int old = *addr;
        unsigned int desired = __float_as_uint(m);
        while (desired > old) {
            unsigned int prev = atomicCAS(addr, old, desired);
            if (prev == old) break;
            old = prev;
        }
    }
}

__device__ double g_nvfp4_energy_ring[64][2];

__global__ void k_finalize_nvfp4_scale2(float* __restrict__ d_scale2, uint32_t energy_slot) {
    if (threadIdx.x == 0u && blockIdx.x == 0u) {
        const float amax = *d_scale2;
        /* NVFP4 global scale_2 maps tensor amax into E4M3(448) * E2M1(6) = 2688 */
        *d_scale2 = (amax > 0.0f) ? (amax * (1.0f / (448.0f * 6.0f))) : 1.0f;
        g_nvfp4_energy_ring[energy_slot][0] = 0.0;
        g_nvfp4_energy_ring[energy_slot][1] = 0.0;
    }
}

__global__ void k_apply_nvfp4_norm_comp(float* __restrict__ d_scale2, uint32_t energy_slot) {
    if (threadIdx.x == 0u && blockIdx.x == 0u) {
        const float w2  = (float)g_nvfp4_energy_ring[energy_slot][0];
        const float wh2 = (float)g_nvfp4_energy_ring[energy_slot][1];
        if (w2 > 0.0f && wh2 > 0.0f) {
            const float ratio = w2 * fast_rcp_f32(wh2);
            float alpha;
            asm("sqrt.approx.f32 %0, %1;" : "=f"(alpha) : "f"(ratio));
            alpha = 0.5f * (alpha + ratio * fast_rcp_f32(alpha)); /* 1-step NR -> 24-bit IEEE, 0 CALL.REL */
            alpha = fminf(fmaxf(alpha, 0.95f), 1.05f);
            *d_scale2 *= alpha;
        }
    }
}

template <bool WHT16 = false>
__global__ void k_quantize_bf16_to_nvfp4_blocks(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ dst_packed,
    uint8_t* __restrict__ dst_scale,
    const float* __restrict__ d_scale2,
    uint32_t rows, uint32_t cols,
    uint32_t wht16_seed = 0u)
{
    const uint32_t n_blocks = cols >> 4;
    uint64_t bid;
    uint32_t cb;
    if constexpr (WHT16) {
        const uint32_t r = blockIdx.y;
        cb = blockIdx.x * blockDim.x + threadIdx.x;
        if (r >= rows || cb >= n_blocks) return;
        bid = (uint64_t)r * n_blocks + cb;
    } else {
        const uint64_t total_blocks = (uint64_t)rows * n_blocks;
        bid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
        if (bid >= total_blocks) return;
        cb = 0u;
    }

    const float scale2 = *d_scale2;
    const uint64_t base = bid << 4;
    float vals[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        vals[i] = __bfloat162float(src[base + (uint32_t)i]);
    }
    if constexpr (WHT16) {
        m5_rht16_inreg_f32<true>(
            vals[0], vals[1], vals[2], vals[3], vals[4], vals[5], vals[6], vals[7],
            vals[8], vals[9], vals[10], vals[11], vals[12], vals[13], vals[14], vals[15],
            cb << 4, wht16_seed);
    }
    float bmax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        bmax = fmaxf(bmax, fabsf(vals[i]));
    }
    const float raw_s = (scale2 > 0.0f) ? (bmax * fast_rcp_f32(6.0f * scale2)) : 0.0f;
    const uint8_t e4 = dev_float_to_e4m3_rn(raw_s);
    dst_scale[bid] = e4;
    const float eff_s = m5_e4m3_to_f32(e4) * scale2;
    const float inv_s = (eff_s > 0.0f) ? fast_rcp_f32(eff_s) : 0.0f;

    uint8_t* out_p = dst_packed + (bid << 3);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint8_t lo = m5_f32_to_e2m1(vals[2 * i]     * inv_s);
        const uint8_t hi = m5_f32_to_e2m1(vals[2 * i + 1] * inv_s);
        out_p[i] = (uint8_t)((hi << 4) | (lo & 0x0Fu));
    }
}

/* Per-pair exact E2M1 quantization squared error (FP32 inputs, 100% bit-exact to SM121 E2M1 decode). */
__device__ __forceinline__ float m5_f32x2_e2m1_sq_err(
    float v0, float v1, float inv_s, float eff_s)
{
    const float u0 = v0 * inv_s;
    const float u1 = v1 * inv_s;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    uint32_t q_bf16x2;
    asm("{\n\t"
        ".reg .b8 qb;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 qb, %2, %1;\n\t"
        "cvt.rn.bf16x2.e2m1x2 %0, qb;\n\t"
        "}" : "=r"(q_bf16x2) : "f"(u0), "f"(u1));
    const float e0 = fmaf(-bf16x2_lo_f32(q_bf16x2), eff_s, v0);
    const float e1 = fmaf(-bf16x2_hi_f32(q_bf16x2), eff_s, v1);
#else
    const uint8_t lo = m5_f32_to_e2m1(u0);
    const uint8_t hi = m5_f32_to_e2m1(u1);
    const float2 qf = m5_fp4x2_to_f32x2((uint8_t)((hi << 4) | (lo & 0x0Fu)));
    const float e0 = fmaf(-qf.x, eff_s, v0);
    const float e1 = fmaf(-qf.y, eff_s, v1);
#endif
    return fmaf(e0, e0, e1 * e1);
}

/* Per-pair exact E2M1 quantization squared error (100% bit-exact to SM121 hardware E2M1 decode). */
__device__ __forceinline__ float m5_bf16x2_e2m1_sq_err(
    uint32_t bf16x2_u, float inv_s, float eff_s)
{
    return m5_f32x2_e2m1_sq_err(bf16x2_lo_f32(bf16x2_u), bf16x2_hi_f32(bf16x2_u), inv_s, eff_s);
}

__device__ __forceinline__ uint32_t m5_f32x8_to_e2m1x8(
    float v0, float v1, float v2, float v3,
    float v4, float v5, float v6, float v7,
    float inv_s)
{
    const float u0 = v0 * inv_s, u1 = v1 * inv_s, u2 = v2 * inv_s, u3 = v3 * inv_s;
    const float u4 = v4 * inv_s, u5 = v5 * inv_s, u6 = v6 * inv_s, u7 = v7 * inv_s;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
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
        : "f"(u0), "f"(u1), "f"(u2), "f"(u3),
          "f"(u4), "f"(u5), "f"(u6), "f"(u7));
    return out;
#else
    const uint32_t b0 = (uint32_t)((m5_f32_to_e2m1(u1) << 4) | (m5_f32_to_e2m1(u0) & 0x0Fu));
    const uint32_t b1 = (uint32_t)((m5_f32_to_e2m1(u3) << 4) | (m5_f32_to_e2m1(u2) & 0x0Fu));
    const uint32_t b2 = (uint32_t)((m5_f32_to_e2m1(u5) << 4) | (m5_f32_to_e2m1(u4) & 0x0Fu));
    const uint32_t b3 = (uint32_t)((m5_f32_to_e2m1(u7) << 4) | (m5_f32_to_e2m1(u6) & 0x0Fu));
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
#endif
}

/* Sum of squared reconstructed E2M1 magnitudes (unscaled) for 8 packed nibbles in uint32_t. */
__device__ __forceinline__ float m5_e2m1x8_sum_sq(uint32_t packed8) {
    uint32_t w0, w1, w2, w3;
    e2m1x8_to_bf16x2x4_sm121(packed8, w0, w1, w2, w3);
    auto pair_sq = [](uint32_t u) -> float {
        const float a = bf16x2_lo_f32(u);
        const float b = bf16x2_hi_f32(u);
        return fmaf(a, a, b * b);
    };
    return (pair_sq(w0) + pair_sq(w1)) + (pair_sq(w2) + pair_sq(w3));
}

/* Pack 8 BF16 elements (1x uint4 = 4x BF16x2) -> packed E2M1x8 (uint32_t = 4 bytes). */
__device__ __forceinline__ uint32_t m5_bf16x8_to_e2m1x8(const uint4& r, float inv_s) {
    const float v0 = bf16x2_lo_f32(r.x) * inv_s;
    const float v1 = bf16x2_hi_f32(r.x) * inv_s;
    const float v2 = bf16x2_lo_f32(r.y) * inv_s;
    const float v3 = bf16x2_hi_f32(r.y) * inv_s;
    const float v4 = bf16x2_lo_f32(r.z) * inv_s;
    const float v5 = bf16x2_hi_f32(r.z) * inv_s;
    const float v6 = bf16x2_lo_f32(r.w) * inv_s;
    const float v7 = bf16x2_hi_f32(r.w) * inv_s;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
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
#else
    const uint32_t b0 = (uint32_t)((m5_f32_to_e2m1(v1) << 4) | (m5_f32_to_e2m1(v0) & 0x0Fu));
    const uint32_t b1 = (uint32_t)((m5_f32_to_e2m1(v3) << 4) | (m5_f32_to_e2m1(v2) & 0x0Fu));
    const uint32_t b2 = (uint32_t)((m5_f32_to_e2m1(v5) << 4) | (m5_f32_to_e2m1(v4) & 0x0Fu));
    const uint32_t b3 = (uint32_t)((m5_f32_to_e2m1(v7) << 4) | (m5_f32_to_e2m1(v6) & 0x0Fu));
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
#endif
}

/* Per-group MSE-optimal UE4M3 block-16 NVFP4 quantizer (zero runtime decode/prefill overhead):
 * Searches exact representable positive UE4M3 scale byte codes in
 *   c in [max(1, c0 - 16), min(0x7E, c0 + 2)]
 * around the absmax code c0 (strictly excluding NaN 0x7F and negative codes >= 0x80),
 * minimizing exact FP32 squared reconstruction error with ties broken in favor of larger scale /
 * lower clipping, and accumulates exact tensor Frobenius energies (||W||_F^2, ||W_hat||_F^2)
 * so global scale_2 preserves exact layer output variance (zero L2 shrinkage bias). */
template <bool WHT16 = false>
__global__ void __launch_bounds__(256) k_quantize_bf16_to_nvfp4_blocks_mse(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ dst_packed,
    uint8_t* __restrict__ dst_scale,
    const float* __restrict__ d_scale2,
    uint32_t rows, uint32_t cols,
    uint32_t energy_slot,
    uint32_t wht16_seed = 0u)
{
    __shared__ float s_w2[8];
    __shared__ float s_wh2[8];

    const uint32_t n_blocks = cols >> 4;
    bool     in_bounds = false;
    uint64_t bid       = 0ull;
    uint32_t cb        = 0u;
    if constexpr (WHT16) {
        const uint32_t r = blockIdx.y;
        cb = blockIdx.x * blockDim.x + threadIdx.x;
        in_bounds = (r < rows && cb < n_blocks);
        bid = (uint64_t)r * n_blocks + cb;
    } else {
        const uint64_t total_blocks = (uint64_t)rows * n_blocks;
        bid = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
        in_bounds = (bid < total_blocks);
    }

    float blk_w2  = 0.0f;
    float blk_wh2 = 0.0f;

    if (in_bounds) {
        const uint4* src4 = reinterpret_cast<const uint4*>(src) + (bid << 1);
        const uint4 r0 = src4[0];
        const uint4 r1 = src4[1];

        uint2* out_p2 = reinterpret_cast<uint2*>(dst_packed) + bid;
        const float scale2 = *d_scale2;

        if constexpr (WHT16) {
            float v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15;
            m5_unpack_bf16x16_f32(r0, r1, v0, v1, v2, v3, v4, v5, v6, v7,
                                  v8, v9, v10, v11, v12, v13, v14, v15);
            m5_rht16_inreg_f32<true>(v0, v1, v2, v3, v4, v5, v6, v7,
                                     v8, v9, v10, v11, v12, v13, v14, v15,
                                     cb << 4, wht16_seed);
            const float m0 = fmaxf(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))),
                                   fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7))));
            const float m1 = fmaxf(fmaxf(fmaxf(fabsf(v8), fabsf(v9)), fmaxf(fabsf(v10), fabsf(v11))),
                                   fmaxf(fmaxf(fabsf(v12), fabsf(v13)), fmaxf(fabsf(v14), fabsf(v15))));
            const float bmax = fmaxf(m0, m1);
            const float sum_sq =
                fmaf(v0, v0, fmaf(v1, v1, fmaf(v2, v2, fmaf(v3, v3,
                fmaf(v4, v4, fmaf(v5, v5, fmaf(v6, v6, v7 * v7))))))) +
                fmaf(v8, v8, fmaf(v9, v9, fmaf(v10, v10, fmaf(v11, v11,
                fmaf(v12, v12, fmaf(v13, v13, fmaf(v14, v14, v15 * v15)))))));

            if (!(bmax > 0.0f) || !(scale2 > 0.0f)) {
                dst_scale[bid] = 0u;
                *out_p2 = make_uint2(0u, 0u);
            } else {
                blk_w2 = sum_sq;
                const float raw_s = bmax * fast_rcp_f32(6.0f * scale2);
                const uint32_t c0 = (uint32_t)dev_float_to_ue4m3_rn(raw_s);

                constexpr uint32_t kMseDownSteps = 16u;
                constexpr uint32_t kMseUpSteps   = 2u;
                constexpr uint32_t kMaxUe4m3Code = 0x7Eu;

                uint32_t best_c;
                float    best_mse;
                uint32_t c_lo;
                uint32_t c_hi;
                if (c0 == 0u) {
                    best_c   = 0u;
                    best_mse = sum_sq;
                    c_lo     = 1u;
                    c_hi     = 1u;
                } else {
                    best_c   = c0;
                    best_mse = FLT_MAX;
                    c_hi     = (c0 + kMseUpSteps <= kMaxUe4m3Code) ? (c0 + kMseUpSteps) : kMaxUe4m3Code;
                    c_lo     = (c0 > kMseDownSteps) ? (c0 - kMseDownSteps) : 1u;
                }

                #pragma unroll 1
                for (uint32_t c = c_hi; ; --c) {
                    const float eff_s = m5_e4m3_to_f32((uint8_t)c) * scale2;
                    const float inv_s = fast_rcp_f32(eff_s);
                    float mse = m5_f32x2_e2m1_sq_err(v0,  v1,  inv_s, eff_s);
                    mse += m5_f32x2_e2m1_sq_err(v2,  v3,  inv_s, eff_s);
                    mse += m5_f32x2_e2m1_sq_err(v4,  v5,  inv_s, eff_s);
                    mse += m5_f32x2_e2m1_sq_err(v6,  v7,  inv_s, eff_s);
                    mse += m5_f32x2_e2m1_sq_err(v8,  v9,  inv_s, eff_s);
                    mse += m5_f32x2_e2m1_sq_err(v10, v11, inv_s, eff_s);
                    mse += m5_f32x2_e2m1_sq_err(v12, v13, inv_s, eff_s);
                    mse += m5_f32x2_e2m1_sq_err(v14, v15, inv_s, eff_s);
                    if (mse < best_mse) {
                        best_mse = mse;
                        best_c   = c;
                    }
                    if (c == c_lo) break;
                }

                dst_scale[bid] = (uint8_t)best_c;
                if (best_c == 0u) {
                    *out_p2 = make_uint2(0u, 0u);
                } else {
                    const float eff_s = m5_e4m3_to_f32((uint8_t)best_c) * scale2;
                    const float inv_s = fast_rcp_f32(eff_s);
                    const uint32_t p0 = m5_f32x8_to_e2m1x8(v0, v1, v2, v3, v4, v5, v6, v7, inv_s);
                    const uint32_t p1 = m5_f32x8_to_e2m1x8(v8, v9, v10, v11, v12, v13, v14, v15, inv_s);
                    *out_p2 = make_uint2(p0, p1);
                    const float q_sq = m5_e2m1x8_sum_sq(p0) + m5_e2m1x8_sum_sq(p1);
                    blk_wh2 = q_sq * (eff_s * eff_s);
                }
            }
        } else {
            auto pair_stats = [](uint32_t u, float& bmax, float& sum_sq) {
                const float v0 = bf16x2_lo_f32(u);
                const float v1 = bf16x2_hi_f32(u);
                bmax   = fmaxf(bmax, fmaxf(fabsf(v0), fabsf(v1)));
                sum_sq = fmaf(v0, v0, fmaf(v1, v1, sum_sq));
            };
            float bmax   = 0.0f;
            float sum_sq = 0.0f;
            pair_stats(r0.x, bmax, sum_sq);
            pair_stats(r0.y, bmax, sum_sq);
            pair_stats(r0.z, bmax, sum_sq);
            pair_stats(r0.w, bmax, sum_sq);
            pair_stats(r1.x, bmax, sum_sq);
            pair_stats(r1.y, bmax, sum_sq);
            pair_stats(r1.z, bmax, sum_sq);
            pair_stats(r1.w, bmax, sum_sq);

            if (!(bmax > 0.0f) || !(scale2 > 0.0f)) {
                dst_scale[bid] = 0u;
                *out_p2 = make_uint2(0u, 0u);
            } else {
                blk_w2 = sum_sq;
                const float raw_s = bmax * fast_rcp_f32(6.0f * scale2);
                const uint32_t c0 = (uint32_t)dev_float_to_ue4m3_rn(raw_s); /* Strictly in [0, 0x7E] */

                constexpr uint32_t kMseDownSteps = 16u;
                constexpr uint32_t kMseUpSteps   = 2u;
                constexpr uint32_t kMaxUe4m3Code = 0x7Eu; /* 448.0f; 0x7F is NaN, >= 0x80 is negative */

                uint32_t best_c;
                float    best_mse;
                uint32_t c_lo;
                uint32_t c_hi;
                if (c0 == 0u) {
                    best_c   = 0u;
                    best_mse = sum_sq;
                    c_lo     = 1u;
                    c_hi     = 1u;
                } else {
                    best_c   = c0;
                    best_mse = FLT_MAX;
                    c_hi     = (c0 + kMseUpSteps <= kMaxUe4m3Code) ? (c0 + kMseUpSteps) : kMaxUe4m3Code;
                    c_lo     = (c0 > kMseDownSteps) ? (c0 - kMseDownSteps) : 1u;
                }

                /* Iterate descending from c_hi down to c_lo so exact ties favor larger scale / lower clipping. */
                #pragma unroll 1
                for (uint32_t c = c_hi; ; --c) {
                    const float eff_s = m5_e4m3_to_f32((uint8_t)c) * scale2;
                    const float inv_s = fast_rcp_f32(eff_s);
                    float mse = m5_bf16x2_e2m1_sq_err(r0.x, inv_s, eff_s);
                    mse += m5_bf16x2_e2m1_sq_err(r0.y, inv_s, eff_s);
                    mse += m5_bf16x2_e2m1_sq_err(r0.z, inv_s, eff_s);
                    mse += m5_bf16x2_e2m1_sq_err(r0.w, inv_s, eff_s);
                    mse += m5_bf16x2_e2m1_sq_err(r1.x, inv_s, eff_s);
                    mse += m5_bf16x2_e2m1_sq_err(r1.y, inv_s, eff_s);
                    mse += m5_bf16x2_e2m1_sq_err(r1.z, inv_s, eff_s);
                    mse += m5_bf16x2_e2m1_sq_err(r1.w, inv_s, eff_s);
                    if (mse < best_mse) {
                        best_mse = mse;
                        best_c   = c;
                    }
                    if (c == c_lo) break;
                }

                dst_scale[bid] = (uint8_t)best_c;
                if (best_c == 0u) {
                    *out_p2 = make_uint2(0u, 0u);
                } else {
                    const float eff_s = m5_e4m3_to_f32((uint8_t)best_c) * scale2;
                    const float inv_s = fast_rcp_f32(eff_s);
                    const uint32_t p0 = m5_bf16x8_to_e2m1x8(r0, inv_s);
                    const uint32_t p1 = m5_bf16x8_to_e2m1x8(r1, inv_s);
                    *out_p2 = make_uint2(p0, p1);
                    const float q_sq = m5_e2m1x8_sum_sq(p0) + m5_e2m1x8_sum_sq(p1);
                    blk_wh2 = q_sq * (eff_s * eff_s);
                }
            }
        }
    }

    blk_w2  = warp_sum(blk_w2);
    blk_wh2 = warp_sum(blk_wh2);
    if ((threadIdx.x & 31u) == 0u) {
        s_w2[threadIdx.x >> 5]  = blk_w2;
        s_wh2[threadIdx.x >> 5] = blk_wh2;
    }
    __syncthreads();
    if (threadIdx.x == 0u) {
        double cta_w2  = 0.0;
        double cta_wh2 = 0.0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            cta_w2  += (double)s_w2[w];
            cta_wh2 += (double)s_wh2[w];
        }
        if (cta_w2 > 0.0)  atomicAdd(&g_nvfp4_energy_ring[energy_slot][0], cta_w2);
        if (cta_wh2 > 0.0) atomicAdd(&g_nvfp4_energy_ring[energy_slot][1], cta_wh2);
    }
}

/* ============================================================================
 * 4. Sampler (LM Head shares the vectorized multi-row/multi-token kernels above)
 * ============================================================================ */

__device__ __forceinline__ float philox_u01(uint64_t seed, uint64_t counter, uint32_t salt) {
    uint64_t x = seed ^ (counter * 0x9E3779B97F4A7C15ull) ^ ((uint64_t)salt * 0xBF58476D1CE4E5B9ull);
    x ^= x >> 30; x *= 0xBF58476D1CE4E5B9ull;
    x ^= x >> 27; x *= 0x94D049BB133111EBull;
    x ^= x >> 31;
    return (float)((x >> 40) & 0xFFFFFFu) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ float block_sum_f32(float v, float* s_buf) {
    v = warp_sum(v);
    if ((threadIdx.x & 31u) == 0u) s_buf[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x == 0u) {
        float tot = 0.0f;
        const uint32_t nw = blockDim.x >> 5;
        for (uint32_t w = 0u; w < nw; ++w) tot += s_buf[w];
        s_buf[0] = tot;
    }
    __syncthreads();
    const float res = s_buf[0];
    __syncthreads();
    return res;
}

__device__ __forceinline__ uint32_t block_sum_u32(uint32_t v, uint32_t* s_buf) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    if ((threadIdx.x & 31u) == 0u) s_buf[threadIdx.x >> 5] = v;
    __syncthreads();
    if (threadIdx.x == 0u) {
        uint32_t tot = 0u;
        const uint32_t nw = blockDim.x >> 5;
        for (uint32_t w = 0u; w < nw; ++w) tot += s_buf[w];
        s_buf[0] = tot;
    }
    __syncthreads();
    const uint32_t res = s_buf[0];
    __syncthreads();
    return res;
}

struct M5FilterThresholds {
    float    max_logit;
    int32_t  argmax_idx;
    float    thr_k;
    int32_t  tie_max_idx;
    float    thr_minp;
    float    thr_p;
    float    inv_t;
    bool     use_topk;
    bool     use_presence;
    float    presence_penalty;
    bool     cand_ready;
    uint32_t n_cand_final;
};

static constexpr uint32_t M5_SAMPLER_THREADS  = 512u;
static constexpr uint32_t M5_SAMPLER_MAX_CAND = 1024u;

struct M5SamplerSmem {
    float    val[32];
    int32_t  idx[32];
    uint32_t ncand;
    uint32_t prefix;
    uint32_t rem_k;
    uint32_t strict_above;
    uint32_t bin_cnt;
    uint32_t n_final;
    float    target_mass;
    float    bcast_thr_k;
    int32_t  bcast_tie_idx;
    float    bcast_thr_p;
    union {
        struct {
            float   v[M5_SAMPLER_MAX_CAND];
            int32_t i[M5_SAMPLER_MAX_CAND];
        } cand;
        uint32_t hist_u32[2048];
        float    hist_f32[2048];
    } u;
};

__device__ __forceinline__ uint32_t f32_to_sortable_u32(float f) {
    /* Normalize -0.0f -> +0.0f so equal floats always share identical sortable bits. */
    const uint32_t u = __float_as_uint(f + 0.0f);
    const uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

__device__ __forceinline__ float sortable_u32_to_f32(uint32_t ku) {
    const uint32_t mask = (ku & 0x80000000u) ? 0x80000000u : 0xFFFFFFFFu;
    return __uint_as_float(ku ^ mask);
}

__device__ __forceinline__ float read_adj_logit(
    const float* __restrict__ row,
    const uint32_t* __restrict__ seen_mask,
    bool use_presence, float presence_penalty, uint32_t i)
{
    float v = m5_pdl_ld_f32(row + i);
    if (use_presence && ((seen_mask[i >> 5] >> (i & 31u)) & 1u)) {
        v -= presence_penalty;
    }
    return v;
}

__device__ __forceinline__ float4 read_adj_logit4(
    const float4* __restrict__ row4,
    const uint32_t* __restrict__ seen_mask,
    bool use_presence, float presence_penalty, uint32_t vi)
{
    float4 v = m5_pdl_ld_f4(row4 + vi);
    if (use_presence) {
        const uint32_t nib = (seen_mask[vi >> 3] >> ((vi & 7u) << 2)) & 0xFu;
        if (nib & 1u) v.x -= presence_penalty;
        if (nib & 2u) v.y -= presence_penalty;
        if (nib & 4u) v.z -= presence_penalty;
        if (nib & 8u) v.w -= presence_penalty;
    }
    return v;
}

__device__ __forceinline__ bool passes_base_filter(
    const M5FilterThresholds& ft, uint32_t i, float lv)
{
    if (lv < ft.thr_minp) return false;
    if (ft.use_topk) {
        if (lv < ft.thr_k) return false;
        if (lv == ft.thr_k && (int32_t)i >= ft.tie_max_idx) return false;
    }
    return true;
}

__device__ __forceinline__ bool passes_full_filter(
    const M5FilterThresholds& ft, uint32_t i, float lv)
{
    if (!passes_base_filter(ft, i, lv)) return false;
    if (lv < ft.thr_p) return false;
    return true;
}

/* Vectorized scan helper calling fn(uint32_t idx, float lv) across all i in [0, V). */
template <typename Fn>
__device__ __forceinline__ void for_each_adj_logit(
    const float* __restrict__ row,
    const uint32_t* __restrict__ seen_mask,
    uint32_t V, bool use_presence, float presence_penalty,
    Fn&& fn)
{
    if ((((uintptr_t)row) & 15u) == 0u) {
        const uint32_t vec4 = V >> 2;
        const float4* row4 = reinterpret_cast<const float4*>(row);
        for (uint32_t vi = threadIdx.x; vi < vec4; vi += blockDim.x) {
            const float4 v4 = read_adj_logit4(row4, seen_mask, use_presence, presence_penalty, vi);
            const uint32_t i0 = vi << 2;
            fn(i0 + 0u, v4.x);
            fn(i0 + 1u, v4.y);
            fn(i0 + 2u, v4.z);
            fn(i0 + 3u, v4.w);
        }
        const uint32_t tail0 = vec4 << 2;
        for (uint32_t i = tail0 + threadIdx.x; i < V; i += blockDim.x) {
            fn(i, read_adj_logit(row, seen_mask, use_presence, presence_penalty, i));
        }
    } else {
        for (uint32_t i = threadIdx.x; i < V; i += blockDim.x) {
            fn(i, read_adj_logit(row, seen_mask, use_presence, presence_penalty, i));
        }
    }
}

__device__ void compute_filter_thresholds(
    const float* __restrict__ row,
    const uint32_t* __restrict__ seen_mask,
    uint32_t V,
    const M5SamplingParams& sp,
    M5SamplerSmem& smem,
    M5FilterThresholds& out)
{
    const bool use_presence = (seen_mask != nullptr && sp.presence_penalty != 0.0f);
    out.use_presence     = use_presence;
    out.presence_penalty = sp.presence_penalty;
    out.use_topk         = (sp.top_k > 1u && sp.top_k < V);
    out.thr_k            = -FLT_MAX;
    out.tie_max_idx      = (int32_t)V;
    out.thr_minp         = -FLT_MAX;
    out.thr_p            = -FLT_MAX;
    out.inv_t            = (sp.temperature > 0.0f) ? fast_rcp_f32(sp.temperature) : 0.0f;
    out.cand_ready       = false;
    out.n_cand_final     = 0u;

    /* Pass 1: vectorized exact max and argmax of presence-adjusted logits. */
    float   best_v = -FLT_MAX;
    int32_t best_i = 0;
    for_each_adj_logit(row, seen_mask, V, use_presence, sp.presence_penalty,
        [&](uint32_t i, float v) {
            if (v > best_v || (v == best_v && (int32_t)i < best_i)) {
                best_v = v;
                best_i = (int32_t)i;
            }
        });

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float   ov = __shfl_xor_sync(0xffffffffu, best_v, off);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if ((threadIdx.x & 31u) == 0u) {
        smem.val[threadIdx.x >> 5] = best_v;
        smem.idx[threadIdx.x >> 5] = best_i;
    }
    __syncthreads();
    if (threadIdx.x == 0u) {
        float   mv = smem.val[0];
        int32_t mi = smem.idx[0];
        const uint32_t nw = blockDim.x >> 5;
        for (uint32_t w = 1u; w < nw; ++w) {
            if (smem.val[w] > mv || (smem.val[w] == mv && smem.idx[w] < mi)) {
                mv = smem.val[w];
                mi = smem.idx[w];
            }
        }
        smem.val[0] = mv;
        smem.idx[0] = mi;
    }
    __syncthreads();

    out.max_logit  = smem.val[0];
    out.argmax_idx = smem.idx[0];
    __syncthreads();

    /* Fast path 0: greedy / top_k == 1 -> done in 1 vectorized pass! */
    if (sp.temperature <= 0.0f || sp.top_k == 1u) {
        return;
    }

    /* Exact O(1) min_p cutoff: exp((lv - max_logit) / T) >= min_p <=> lv >= max_logit + T * ln(min_p). */
    const bool use_minp = (sp.min_p > 0.0f);
    if (use_minp) {
        const float mp = fminf(sp.min_p, 1.0f);
        out.thr_minp = out.max_logit + sp.temperature * logf(mp);
    }

    const bool use_topp = (sp.top_p > 0.0f && sp.top_p < 1.0f);

    /* Fast path 1 (Mistral 5 production default: temperature > 0, min_p > 0, top_p == 1.0, top_k == 0):
     * ZERO binary search passes! Exact min_p threshold is already computed in O(1). */
    if (!out.use_topk && !use_topp) {
        return;
    }

    /* Fast path 2: When min_p > 0 and (top_k or top_p) is active, collect all min_p survivors into SMEM
     * in 1 vectorized pass. For normal LLM distributions (typically 1..100 survivors <= 1024), exact
     * bitonic sort in SMEM computes top_k + top_p with ZERO additional global memory passes! */
    if (use_minp) {
        if (threadIdx.x == 0u) smem.ncand = 0u;
        __syncthreads();

        const float thr_mp = out.thr_minp;
        for_each_adj_logit(row, seen_mask, V, use_presence, sp.presence_penalty,
            [&](uint32_t i, float lv) {
                if (lv >= thr_mp) {
                    const uint32_t pos = atomicAdd(&smem.ncand, 1u);
                    if (pos < M5_SAMPLER_MAX_CAND) {
                        smem.u.cand.v[pos] = lv;
                        smem.u.cand.i[pos] = (int32_t)i;
                    }
                }
            });
        __syncthreads();

        const uint32_t nc = smem.ncand;
        if (nc > 0u && nc <= M5_SAMPLER_MAX_CAND) {
            uint32_t np2 = 1u;
            while (np2 < nc) np2 <<= 1;
            for (uint32_t idx = nc + threadIdx.x; idx < np2; idx += blockDim.x) {
                smem.u.cand.v[idx] = -FLT_MAX;
                smem.u.cand.i[idx] = (int32_t)V;
            }
            __syncthreads();

            /* Parallel bitonic sort by (v DESC, i ASC) */
            for (uint32_t k = 2u; k <= np2; k <<= 1) {
                for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
                    for (uint32_t idx = threadIdx.x; idx < np2; idx += blockDim.x) {
                        const uint32_t ixj = idx ^ j;
                        if (ixj > idx) {
                            const bool asc = ((idx & k) == 0u);
                            const float   va = smem.u.cand.v[idx];
                            const int32_t ia = smem.u.cand.i[idx];
                            const float   vb = smem.u.cand.v[ixj];
                            const int32_t ib = smem.u.cand.i[ixj];
                            const bool b_better = (vb > va) || (vb == va && ib < ia);
                            if (asc ? b_better : !b_better) {
                                smem.u.cand.v[idx] = vb;
                                smem.u.cand.i[idx] = ib;
                                smem.u.cand.v[ixj] = va;
                                smem.u.cand.i[ixj] = ia;
                            }
                        }
                    }
                    __syncthreads();
                }
            }

            if (threadIdx.x == 0u) {
                uint32_t n_eff = nc;
                float thr_k = -FLT_MAX;
                int32_t tie_idx = (int32_t)V;
                if (out.use_topk && sp.top_k < nc) {
                    thr_k = smem.u.cand.v[sp.top_k - 1u];
                    if (smem.u.cand.v[sp.top_k] == thr_k) {
                        tie_idx = smem.u.cand.i[sp.top_k - 1u] + 1;
                    }
                    n_eff = sp.top_k;
                }
                float thr_p = -FLT_MAX;
                uint32_t n_fin = n_eff;
                if (use_topp) {
                    float Z = 0.0f;
                    for (uint32_t m = 0u; m < n_eff; ++m) {
                        Z += __expf((smem.u.cand.v[m] - out.max_logit) * out.inv_t);
                    }
                    const float target = sp.top_p * Z;
                    float acc = 0.0f;
                    uint32_t cut = n_eff - 1u;
                    for (uint32_t m = 0u; m < n_eff; ++m) {
                        acc += __expf((smem.u.cand.v[m] - out.max_logit) * out.inv_t);
                        if (acc >= target) { cut = m; break; }
                    }
                    thr_p = fminf(smem.u.cand.v[cut], out.max_logit);
                    while (cut + 1u < n_eff && smem.u.cand.v[cut + 1u] >= thr_p) {
                        ++cut;
                    }
                    n_fin = cut + 1u;
                }
                smem.bcast_thr_k   = thr_k;
                smem.bcast_tie_idx = tie_idx;
                smem.bcast_thr_p   = thr_p;
                smem.n_final       = n_fin;
            }
            __syncthreads();
            out.thr_k        = smem.bcast_thr_k;
            out.tie_max_idx  = smem.bcast_tie_idx;
            out.thr_p        = smem.bcast_thr_p;
            out.cand_ready   = true;
            out.n_cand_final = smem.n_final;
            return;
        }
        __syncthreads();
    }

    /* Fast path 3 (Exact 3-pass 11-bit/11-bit/10-bit SMEM radix select when min_p == 0 or > 1024 survivors):
     * Replaces 28+20+28=76 scalar binary-search passes with 3+3 vectorized passes (100% IEEE-exact!). */
    if (out.use_topk) {
        if (threadIdx.x == 0u) {
            smem.prefix       = 0u;
            smem.rem_k        = sp.top_k;
            smem.strict_above = 0u;
            smem.bin_cnt      = 0u;
        }
        __syncthreads();

        for (int p = 0; p < 3; ++p) {
            const uint32_t nb   = (p < 2) ? 2048u : 1024u;
            const uint32_t sh   = (p == 0) ? 21u : ((p == 1) ? 10u : 0u);
            const uint32_t pm   = (p == 0) ? 0u : ((p == 1) ? 0xFFE00000u : 0xFFFFFC00u);
            const uint32_t bmsk = nb - 1u;
            const uint32_t pref = smem.prefix;
            for (uint32_t b = threadIdx.x; b < nb; b += blockDim.x) {
                smem.u.hist_u32[b] = 0u;
            }
            __syncthreads();

            for_each_adj_logit(row, seen_mask, V, use_presence, sp.presence_penalty,
                [&](uint32_t /*i*/, float lv) {
                    const uint32_t ku = f32_to_sortable_u32(lv);
                    if ((ku & pm) == pref) {
                        atomicAdd(&smem.u.hist_u32[(ku >> sh) & bmsk], 1u);
                    }
                });
            __syncthreads();

            if (threadIdx.x == 0u) {
                uint32_t acc = 0u;
                const uint32_t rk = smem.rem_k;
                uint32_t chosen_bin = 0u;
                uint32_t chosen_cnt = 0u;
                for (int b = (int)nb - 1; b >= 0; --b) {
                    const uint32_t c = smem.u.hist_u32[b];
                    if (acc + c >= rk) {
                        chosen_bin = (uint32_t)b;
                        chosen_cnt = c;
                        break;
                    }
                    acc += c;
                }
                smem.strict_above += acc;
                smem.rem_k        -= acc;
                smem.prefix       |= (chosen_bin << sh);
                smem.bin_cnt       = chosen_cnt;
            }
            __syncthreads();
        }

        out.thr_k = sortable_u32_to_f32(smem.prefix);
        const uint32_t cnt_strict = smem.strict_above;
        const uint32_t cnt_ge     = cnt_strict + smem.bin_cnt;

        if (cnt_ge > sp.top_k) {
            /* Deterministic lowest-index tie-breaking via 2-pass 11-bit index radix (covers V <= 4M). */
            const uint32_t need = sp.top_k - cnt_strict;
            const float target_k = out.thr_k;
            if (V <= (2048u * 2048u)) {
                if (threadIdx.x == 0u) {
                    smem.prefix = 0u;
                    smem.rem_k  = need;
                }
                __syncthreads();

                for (int ip = 0; ip < 2; ++ip) {
                    const uint32_t sh = (ip == 0) ? 11u : 0u;
                    const uint32_t pm = (ip == 0) ? 0u : 0xFFFFF800u;
                    const uint32_t pref = smem.prefix;
                    for (uint32_t b = threadIdx.x; b < 2048u; b += blockDim.x) {
                        smem.u.hist_u32[b] = 0u;
                    }
                    __syncthreads();

                    for_each_adj_logit(row, seen_mask, V, use_presence, sp.presence_penalty,
                        [&](uint32_t i, float lv) {
                            if (lv == target_k && (i & pm) == pref) {
                                atomicAdd(&smem.u.hist_u32[(i >> sh) & 0x7FFu], 1u);
                            }
                        });
                    __syncthreads();

                    if (threadIdx.x == 0u) {
                        uint32_t acc = 0u;
                        const uint32_t rk = smem.rem_k;
                        uint32_t chosen_bin = 2047u;
                        for (uint32_t b = 0u; b < 2048u; ++b) {
                            const uint32_t c = smem.u.hist_u32[b];
                            if (acc + c >= rk) {
                                chosen_bin = b;
                                break;
                            }
                            acc += c;
                        }
                        smem.rem_k  -= acc;
                        smem.prefix |= (chosen_bin << sh);
                    }
                    __syncthreads();
                }
                out.tie_max_idx = (int32_t)(smem.prefix + 1u);
            } else {
                uint32_t ilo = 0u, ihi = V;
                for (int it = 0; it < 24 && ilo < ihi; ++it) {
                    const uint32_t imid = ilo + ((ihi - ilo) >> 1);
                    uint32_t leq = 0u;
                    for (uint32_t i = threadIdx.x; i < imid; i += blockDim.x) {
                        if (read_adj_logit(row, seen_mask, use_presence, sp.presence_penalty, i) == target_k) {
                            ++leq;
                        }
                    }
                    const uint32_t ceq = block_sum_u32(leq, smem.u.hist_u32);
                    if (ceq >= need) ihi = imid;
                    else             ilo = imid + 1u;
                }
                out.tie_max_idx = (int32_t)ihi;
            }
        }
        __syncthreads();
    }

    /* Step B: Exact 3-pass 11-bit/11-bit/10-bit SMEM radix mass select for top_p (nucleus). */
    if (use_topp) {
        if (threadIdx.x == 0u) {
            smem.prefix      = 0u;
            smem.target_mass = 0.0f;
        }
        __syncthreads();

        for (int p = 0; p < 3; ++p) {
            const uint32_t nb   = (p < 2) ? 2048u : 1024u;
            const uint32_t sh   = (p == 0) ? 21u : ((p == 1) ? 10u : 0u);
            const uint32_t pm   = (p == 0) ? 0u : ((p == 1) ? 0xFFE00000u : 0xFFFFFC00u);
            const uint32_t bmsk = nb - 1u;
            const uint32_t pref = smem.prefix;
            for (uint32_t b = threadIdx.x; b < nb; b += blockDim.x) {
                smem.u.hist_f32[b] = 0.0f;
            }
            __syncthreads();

            for_each_adj_logit(row, seen_mask, V, use_presence, sp.presence_penalty,
                [&](uint32_t i, float lv) {
                    if (!passes_base_filter(out, i, lv)) return;
                    const uint32_t ku = f32_to_sortable_u32(lv);
                    if ((ku & pm) == pref) {
                        const float w = __expf((lv - out.max_logit) * out.inv_t);
                        atomicAdd(&smem.u.hist_f32[(ku >> sh) & bmsk], w);
                    }
                });
            __syncthreads();

            if (threadIdx.x == 0u) {
                if (p == 0) {
                    float Z = 0.0f;
                    for (uint32_t b = 0u; b < nb; ++b) Z += smem.u.hist_f32[b];
                    smem.target_mass = sp.top_p * Z;
                }
                const float rem = smem.target_mass;
                float acc = 0.0f;
                int chosen_bin = -1;
                int last_nz    = -1;
                for (int b = (int)nb - 1; b >= 0; --b) {
                    const float m = smem.u.hist_f32[b];
                    if (m > 0.0f) last_nz = b;
                    if (acc + m >= rem && m > 0.0f) {
                        chosen_bin = b;
                        break;
                    }
                    acc += m;
                }
                if (chosen_bin < 0) {
                    chosen_bin = (last_nz >= 0) ? last_nz : 0;
                }
                smem.target_mass = fmaxf(rem - acc, 0.0f);
                smem.prefix     |= ((uint32_t)chosen_bin << sh);
            }
            __syncthreads();
        }
        out.thr_p = fminf(sortable_u32_to_f32(smem.prefix), out.max_logit);
        __syncthreads();
    }
}

__global__ void __launch_bounds__(M5_SAMPLER_THREADS) k_sample_tokens(
    const float* __restrict__ logits_fp32,
    uint32_t B, uint32_t V,
    const M5SamplingParams* __restrict__ d_params,
    int32_t* __restrict__ d_out_tokens,
    uint32_t* __restrict__ d_seen_masks,
    const uint32_t* __restrict__ d_slot_ids,
    uint32_t mask_words)
{
    const uint32_t b = blockIdx.x;
    if (b >= B) return;

    const float* row = logits_fp32 + (uint64_t)b * V;
    const M5SamplingParams sp = d_params ? d_params[b] : M5SamplingParams{};

    uint32_t* slot_mask = nullptr;
    if (d_seen_masks != nullptr && mask_words > 0u) {
        const uint32_t slot = d_slot_ids ? d_slot_ids[b] : b;
        slot_mask = d_seen_masks + (uint64_t)slot * mask_words;
        if (sp.presence_reset) {
            for (uint32_t w = threadIdx.x; w < mask_words; w += blockDim.x) {
                slot_mask[w] = 0u;
            }
            __syncthreads();
        }
    }

    __shared__ M5SamplerSmem smem;

    m5_pdl_wait();

    M5FilterThresholds ft{};
    compute_filter_thresholds(row, slot_mask, V, sp, smem, ft);

    int32_t chosen = ft.argmax_idx;
    if (sp.temperature > 0.0f && sp.top_k != 1u) {
        float   g_best = -FLT_MAX;
        int32_t g_idx  = ft.argmax_idx;
        if (ft.cand_ready) {
            /* Ultra-fast in-SMEM Gumbel-max over exact surviving candidates (0 extra global reads!) */
            for (uint32_t m = threadIdx.x; m < ft.n_cand_final; m += blockDim.x) {
                const float   lv = smem.u.cand.v[m];
                const int32_t ti = smem.u.cand.i[m];
                const float u = fmaxf(philox_u01(sp.seed, sp.counter, (uint32_t)ti + b * 2654435761u), 1e-7f);
                const float g = (lv - ft.max_logit) * ft.inv_t - __logf(-__logf(u));
                if (g > g_best) {
                    g_best = g;
                    g_idx  = ti;
                }
            }
        } else {
            /* Vectorized float4 Gumbel-max pass (only computes Philox + log on surviving tokens!) */
            for_each_adj_logit(row, slot_mask, V, ft.use_presence, ft.presence_penalty,
                [&](uint32_t i, float lv) {
                    if (!passes_full_filter(ft, i, lv)) return;
                    const float u = fmaxf(philox_u01(sp.seed, sp.counter, i + b * 2654435761u), 1e-7f);
                    const float g = (lv - ft.max_logit) * ft.inv_t - __logf(-__logf(u));
                    if (g > g_best) {
                        g_best = g;
                        g_idx  = (int32_t)i;
                    }
                });
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float   ov = __shfl_xor_sync(0xffffffffu, g_best, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, g_idx, off);
            if (ov > g_best) { g_best = ov; g_idx = oi; }
        }
        if ((threadIdx.x & 31u) == 0u) {
            smem.val[threadIdx.x >> 5] = g_best;
            smem.idx[threadIdx.x >> 5] = g_idx;
        }
        __syncthreads();
        if (threadIdx.x == 0u) {
            float   mv = smem.val[0];
            int32_t mi = smem.idx[0];
            const uint32_t nw = blockDim.x >> 5;
            for (uint32_t w = 1u; w < nw; ++w) {
                if (smem.val[w] > mv) { mv = smem.val[w]; mi = smem.idx[w]; }
            }
            chosen = mi;
        }
    }

    if (threadIdx.x == 0u) {
        d_out_tokens[b] = chosen;
        if (slot_mask != nullptr && chosen >= 0 && (uint32_t)chosen < V) {
            slot_mask[(uint32_t)chosen >> 5] |= (1u << ((uint32_t)chosen & 31u));
        }
    }
}

__global__ void __launch_bounds__(M5_SAMPLER_THREADS) k_compute_filtered_probs(
    const float* __restrict__ logits_fp32,
    uint32_t V,
    const M5SamplingParams* __restrict__ d_param,
    const uint32_t* __restrict__ d_seen_mask,
    float* __restrict__ d_probs_out)
{
    const M5SamplingParams sp = d_param ? d_param[0] : M5SamplingParams{};

    __shared__ M5SamplerSmem smem;

    M5FilterThresholds ft{};
    compute_filter_thresholds(logits_fp32, d_seen_mask, V, sp, smem, ft);

    if (sp.temperature <= 0.0f || sp.top_k == 1u) {
        for (uint32_t i = threadIdx.x; i < V; i += blockDim.x) {
            d_probs_out[i] = ((int32_t)i == ft.argmax_idx) ? 1.0f : 0.0f;
        }
        return;
    }

    if (ft.cand_ready) {
        /* Fast path: zero output vector + scatter only the <= 1024 exact surviving probabilities! */
        for (uint32_t i = threadIdx.x; i < V; i += blockDim.x) {
            d_probs_out[i] = 0.0f;
        }
        float local_z = 0.0f;
        for (uint32_t m = threadIdx.x; m < ft.n_cand_final; m += blockDim.x) {
            const float w = __expf((smem.u.cand.v[m] - ft.max_logit) * ft.inv_t);
            local_z += w;
        }
        const float Z = block_sum_f32(local_z, smem.val);
        const float inv_z = (Z > 0.0f) ? fast_rcp_f32(Z) : 0.0f;
        __syncthreads();
        if (inv_z > 0.0f) {
            for (uint32_t m = threadIdx.x; m < ft.n_cand_final; m += blockDim.x) {
                const float w = __expf((smem.u.cand.v[m] - ft.max_logit) * ft.inv_t);
                d_probs_out[smem.u.cand.i[m]] = w * inv_z;
            }
        } else if (threadIdx.x == 0u) {
            d_probs_out[ft.argmax_idx] = 1.0f;
        }
        return;
    }

    float local_z = 0.0f;
    for_each_adj_logit(logits_fp32, d_seen_mask, V, ft.use_presence, ft.presence_penalty,
        [&](uint32_t i, float lv) {
            float w = 0.0f;
            if (passes_full_filter(ft, i, lv)) {
                w = __expf((lv - ft.max_logit) * ft.inv_t);
                local_z += w;
            }
            d_probs_out[i] = w;
        });
    const float Z = block_sum_f32(local_z, smem.val);
    const float inv_z = (Z > 0.0f) ? fast_rcp_f32(Z) : 0.0f;
    for (uint32_t i = threadIdx.x; i < V; i += blockDim.x) {
        if (inv_z > 0.0f) d_probs_out[i] *= inv_z;
        else              d_probs_out[i] = ((int32_t)i == ft.argmax_idx) ? 1.0f : 0.0f;
    }
}

/* Exact inverse-CDF categorical sample from probs_fp32[V] in 1 CTA (256 threads). */
__global__ void k_sample_from_probs(
    const float* __restrict__ probs_fp32,
    uint32_t V,
    uint64_t seed, uint64_t counter, uint32_t salt,
    uint32_t* __restrict__ d_seen_mask,
    int32_t* __restrict__ d_out_tok)
{
    __shared__ float s_part[256];
    __shared__ float s_pref[256];

    const uint32_t tid   = threadIdx.x;
    const uint32_t chunk = (V + blockDim.x - 1u) / blockDim.x;
    const uint32_t beg   = tid * chunk;
    const uint32_t end   = (beg + chunk < V) ? (beg + chunk) : V;

    float local_sum = 0.0f;
    for (uint32_t i = beg; i < end; ++i) {
        local_sum += fmaxf(probs_fp32[i], 0.0f);
    }
    s_part[tid] = local_sum;
    __syncthreads();

    if (tid == 0u) {
        float acc = 0.0f;
        for (uint32_t t = 0u; t < blockDim.x; ++t) {
            s_pref[t] = acc;
            acc += s_part[t];
        }
        s_part[0] = acc; /* total mass */
    }
    __syncthreads();

    const float total = s_part[0];
    if (total <= 0.0f) {
        if (tid == 0u) *d_out_tok = 0;
        return;
    }

    const float target = philox_u01(seed, counter, salt) * total;
    const float my_lo  = s_pref[tid];
    const float my_hi  = my_lo + ((tid + 1u < blockDim.x) ? (s_pref[tid + 1u] - my_lo) : (total - my_lo));

    /* Find the unique thread whose interval [my_lo, my_hi) contains target (or last positive bucket). */
    __shared__ int32_t s_chosen;
    if (tid == 0u) s_chosen = -1;
    __syncthreads();

    if (target >= my_lo && (target < my_hi || tid + 1u == blockDim.x) && beg < end) {
        float c = my_lo;
        int32_t pick = (int32_t)(end - 1u);
        for (uint32_t i = beg; i < end; ++i) {
            const float p = fmaxf(probs_fp32[i], 0.0f);
            if (p <= 0.0f) continue;
            c += p;
            pick = (int32_t)i;
            if (c >= target) break;
        }
        atomicCAS(&s_chosen, -1, pick);
    }
    __syncthreads();

    if (tid == 0u) {
        int32_t tok = s_chosen;
        if (tok < 0) {
            /* Floating-point rounding fallback: pick last positive token. */
            tok = 0;
            for (int32_t i = (int32_t)V - 1; i >= 0; --i) {
                if (probs_fp32[i] > 0.0f) { tok = i; break; }
            }
        }
        *d_out_tok = tok;
        if (d_seen_mask != nullptr && tok >= 0 && (uint32_t)tok < V) {
            d_seen_mask[(uint32_t)tok >> 5] |= (1u << ((uint32_t)tok & 31u));
        }
    }
}

__global__ void k_spec_residual_probs(
    const float* __restrict__ p_probs,
    const float* __restrict__ q_probs,
    uint32_t V,
    float* __restrict__ d_res_probs,
    float* __restrict__ d_res_sum)
{
    __shared__ float s_buf[32];
    float local_sum = 0.0f;
    for (uint32_t i = threadIdx.x; i < V; i += blockDim.x) {
        const float r = fmaxf(0.0f, p_probs[i] - q_probs[i]);
        d_res_probs[i] = r;
        local_sum += r;
    }
    const float tot = block_sum_f32(local_sum, s_buf);
    if (threadIdx.x == 0u) d_res_sum[0] = tot;
}

__global__ void k_mark_seen_token(uint32_t* __restrict__ d_seen_mask, uint32_t V, int32_t tok_id) {
    if (d_seen_mask != nullptr && tok_id >= 0 && (uint32_t)tok_id < V) {
        d_seen_mask[(uint32_t)tok_id >> 5] |= (1u << ((uint32_t)tok_id & 31u));
    }
}

__global__ void __launch_bounds__(256) k_apply_vocab_bitmask(
    float* __restrict__ logits_fp32,
    const uint32_t* __restrict__ d_vocab_masks,
    const uint8_t* __restrict__ d_mask_active,
    const uint32_t* __restrict__ d_slot_ids,
    uint32_t B, uint32_t V, uint32_t mask_words)
{
    const uint32_t b = blockIdx.y;
    if (b >= B) return;
    const uint32_t slot = d_slot_ids ? d_slot_ids[b] : b;
    if (!d_mask_active || !d_mask_active[slot]) return;

    const uint32_t* mask = d_vocab_masks + (uint64_t)slot * mask_words;
    float* row = logits_fp32 + (uint64_t)b * V;
    const uint32_t stride = blockDim.x * gridDim.x;
    for (uint32_t v = blockIdx.x * blockDim.x + threadIdx.x; v < V; v += stride) {
        if (((mask[v >> 5] >> (v & 31u)) & 1u) == 0u) {
            row[v] = -INFINITY;
        }
    }
}

} /* anonymous namespace */

/* ============================================================================
 * Host Launchers
 * ============================================================================ */

void launch_embed_to_wide_streams(
    const __nv_bfloat16* embed_table,
    const int32_t* token_ids,
    void* streams_out,
    uint32_t T, uint32_t R, uint32_t H,
    bool residual_fp32,
    cudaStream_t stream)
{
    if (T == 0u) return;
    dim3 block(256u);
    dim3 grid((H + 255u) / 256u, T);
    k_embed_to_wide_streams<<<grid, block, 0, stream>>>(
        embed_table, token_ids, streams_out, T, R, H, residual_fp32);
}

void launch_scatter_vision_to_streams(
    const __nv_bfloat16* vision_embeds,
    void* streams,
    uint32_t dst_tok_offset,
    uint32_t n_vis, uint32_t R, uint32_t H,
    bool residual_fp32,
    cudaStream_t stream)
{
    if (n_vis == 0u) return;
    dim3 block(256u);
    dim3 grid((H + 255u) / 256u, n_vis);
    k_scatter_vision_to_streams<<<grid, block, 0, stream>>>(
        vision_embeds, streams, dst_tok_offset, n_vis, R, H, residual_fp32);
}

void launch_wide_read_rmsnorm(
    const void* streams,
    const float* read_logit,
    const __nv_bfloat16* norm_w,
    __nv_bfloat16* out,
    uint32_t T, uint32_t R, uint32_t H,
    float eps, bool residual_fp32,
    cudaStream_t stream)
{
    if (T == 0u) return;
    const bool aligned16 = ((((uintptr_t)streams | (uintptr_t)norm_w | (uintptr_t)out) & 15u) == 0u);
    const bool aligned32 = ((((uintptr_t)streams | (uintptr_t)norm_w | (uintptr_t)out) & 31u) == 0u);
    if (R == 3u && aligned16) {
        if (!residual_fp32) {
            /* Keep T < 64 on 0-ULP bit-exact SMEM kernel (preserves golden logprobs & MTP-3 == AR parity).
             * Dispatch prefill (T >= 64) to zero-SMEM 256-bit streaming 1-pass kernel. */
            if (T >= 64u && aligned32) {
                if (H == 3072u) {
                    m5_launch_pdl(k_wide_read_rmsnorm_r3_bf16_v8_1pass<3072u>, dim3(T), dim3(192u), 0, stream,
                        reinterpret_cast<const __nv_bfloat16*>(streams), read_logit, norm_w, out, T, eps);
                    return;
                }
                if (H == 5632u) {
                    m5_launch_pdl(k_wide_read_rmsnorm_r3_bf16_v8_1pass<5632u>, dim3(T), dim3(352u), 0, stream,
                        reinterpret_cast<const __nv_bfloat16*>(streams), read_logit, norm_w, out, T, eps);
                    return;
                }
            }
            if (H == 3072u) {
                m5_launch_pdl(k_wide_read_rmsnorm_r3_bf16_exact<3072u>, dim3(T), dim3(256u), 0, stream,
                    reinterpret_cast<const __nv_bfloat16*>(streams), read_logit, norm_w, out, T, eps);
                return;
            }
            if (H == 5632u) {
                m5_launch_pdl(k_wide_read_rmsnorm_r3_bf16_exact<5632u>, dim3(T), dim3(256u), 0, stream,
                    reinterpret_cast<const __nv_bfloat16*>(streams), read_logit, norm_w, out, T, eps);
                return;
            }
        } else {
            if (H == 3072u) {
                m5_launch_pdl(k_wide_read_rmsnorm_r3_fp32_1pass<12>, dim3(T), dim3(384u), 0, stream,
                    reinterpret_cast<const float*>(streams), read_logit, norm_w, out, T, eps);
                return;
            }
            if (H == 5632u) {
                m5_launch_pdl(k_wide_read_rmsnorm_r3_fp32_1pass<22>, dim3(T), dim3(704u), 0, stream,
                    reinterpret_cast<const float*>(streams), read_logit, norm_w, out, T, eps);
                return;
            }
        }
    }
    k_wide_read_rmsnorm<<<T, 256u, 0, stream>>>(
        streams, read_logit, norm_w, out, T, R, H, eps, residual_fp32);
}

void launch_wide_write(
    void* streams,
    const __nv_bfloat16* update,
    const float* write_logit,
    const float* retention_logit,
    float max_forget,
    uint32_t T, uint32_t R, uint32_t H,
    bool residual_fp32,
    cudaStream_t stream)
{
    if (T == 0u) return;
    if (R == 3u && !residual_fp32 && ((((uintptr_t)streams | (uintptr_t)update) & 31u) == 0u)) {
        if (H == 3072u) {
            if (T >= 64u) {
                m5_launch_pdl(k_wide_write_r3_bf16_v8<3072u, true>, dim3(T), dim3(192u), 0, stream,
                    reinterpret_cast<__nv_bfloat16*>(streams), update, write_logit, retention_logit, max_forget, T);
            } else {
                m5_launch_pdl(k_wide_write_r3_bf16_v8<3072u, false>, dim3(T), dim3(192u), 0, stream,
                    reinterpret_cast<__nv_bfloat16*>(streams), update, write_logit, retention_logit, max_forget, T);
            }
            return;
        }
        if (H == 5632u) {
            if (T >= 64u) {
                m5_launch_pdl(k_wide_write_r3_bf16_v8<5632u, true>, dim3(T), dim3(352u), 0, stream,
                    reinterpret_cast<__nv_bfloat16*>(streams), update, write_logit, retention_logit, max_forget, T);
            } else {
                m5_launch_pdl(k_wide_write_r3_bf16_v8<5632u, false>, dim3(T), dim3(352u), 0, stream,
                    reinterpret_cast<__nv_bfloat16*>(streams), update, write_logit, retention_logit, max_forget, T);
            }
            return;
        }
    }
    if (R == 3u && !residual_fp32 && ((H & 7u) == 0u) &&
        ((((uintptr_t)streams | (uintptr_t)update) & 15u) == 0u)) {
        const uint32_t vec8 = H >> 3;
        dim3 block(256u);
        dim3 grid((vec8 + 255u) / 256u, T);
        k_wide_write_r3_bf16_u4<<<grid, block, 0, stream>>>(
            reinterpret_cast<__nv_bfloat16*>(streams), update, write_logit, retention_logit, max_forget, T, H);
        return;
    }
    if (R == 3u && residual_fp32 && ((H & 3u) == 0u) &&
        ((((uintptr_t)streams) & 15u) == 0u) && ((((uintptr_t)update) & 7u) == 0u)) {
        const uint32_t vec4 = H >> 2;
        dim3 block(256u);
        dim3 grid((vec4 + 255u) / 256u, T);
        k_wide_write_r3_fp32_f4<<<grid, block, 0, stream>>>(
            reinterpret_cast<float*>(streams), update, write_logit, retention_logit, max_forget, T, H);
        return;
    }
    dim3 block(256u);
    dim3 grid((H + 255u) / 256u, T);
    k_wide_write<<<grid, block, 0, stream>>>(
        streams, update, write_logit, retention_logit, max_forget, T, R, H, residual_fp32);
}

void launch_wide_write_add(
    void* streams,
    const __nv_bfloat16* update_a,
    const __nv_bfloat16* update_b,
    const float* write_logit,
    const float* retention_logit,
    float max_forget,
    uint32_t T, uint32_t R, uint32_t H,
    bool residual_fp32,
    cudaStream_t stream)
{
    if (T == 0u) return;
    if (R == 3u && !residual_fp32 &&
        ((((uintptr_t)streams | (uintptr_t)update_a | (uintptr_t)update_b) & 31u) == 0u)) {
        if (H == 3072u) {
            if (T >= 64u) {
                m5_launch_pdl(k_wide_write_r3_bf16_v8_add<3072u, true>, dim3(T), dim3(192u), 0, stream,
                    reinterpret_cast<__nv_bfloat16*>(streams), update_a, update_b,
                    write_logit, retention_logit, max_forget, T);
            } else {
                m5_launch_pdl(k_wide_write_r3_bf16_v8_add<3072u, false>, dim3(T), dim3(192u), 0, stream,
                    reinterpret_cast<__nv_bfloat16*>(streams), update_a, update_b,
                    write_logit, retention_logit, max_forget, T);
            }
            return;
        }
        if (H == 5632u) {
            if (T >= 64u) {
                m5_launch_pdl(k_wide_write_r3_bf16_v8_add<5632u, true>, dim3(T), dim3(352u), 0, stream,
                    reinterpret_cast<__nv_bfloat16*>(streams), update_a, update_b,
                    write_logit, retention_logit, max_forget, T);
            } else {
                m5_launch_pdl(k_wide_write_r3_bf16_v8_add<5632u, false>, dim3(T), dim3(352u), 0, stream,
                    reinterpret_cast<__nv_bfloat16*>(streams), update_a, update_b,
                    write_logit, retention_logit, max_forget, T);
            }
            return;
        }
    }
    if (R == 3u && !residual_fp32 && ((H & 7u) == 0u) &&
        ((((uintptr_t)streams | (uintptr_t)update_a | (uintptr_t)update_b) & 15u) == 0u)) {
        const uint32_t vec8 = H >> 3;
        dim3 block(256u);
        dim3 grid((vec8 + 255u) / 256u, T);
        k_wide_write_r3_bf16_u4_add<<<grid, block, 0, stream>>>(
            reinterpret_cast<__nv_bfloat16*>(streams), update_a, update_b,
            write_logit, retention_logit, max_forget, T, H);
        return;
    }
    if (R == 3u && residual_fp32 && ((H & 3u) == 0u) &&
        ((((uintptr_t)streams) & 15u) == 0u) &&
        ((((uintptr_t)update_a | (uintptr_t)update_b) & 7u) == 0u)) {
        const uint32_t vec4 = H >> 2;
        dim3 block(256u);
        dim3 grid((vec4 + 255u) / 256u, T);
        k_wide_write_r3_fp32_f4_add<<<grid, block, 0, stream>>>(
            reinterpret_cast<float*>(streams), update_a, update_b,
            write_logit, retention_logit, max_forget, T, H);
        return;
    }
    dim3 block(256u);
    dim3 grid((H + 255u) / 256u, T);
    k_wide_write_add<<<grid, block, 0, stream>>>(
        streams, update_a, update_b, write_logit, retention_logit, max_forget, T, R, H, residual_fp32);
}

void launch_wide_write_add_f32(
    void* streams,
    const __nv_bfloat16* update_bf16,
    const float* update_f32,
    const float* write_logit,
    const float* retention_logit,
    float max_forget,
    uint32_t T, uint32_t R, uint32_t H,
    bool residual_fp32,
    cudaStream_t stream)
{
    if (T == 0u) return;
    if (R == 3u && !residual_fp32 &&
        ((((uintptr_t)streams | (uintptr_t)update_bf16 | (uintptr_t)update_f32) & 31u) == 0u)) {
        if (H == 3072u) {
            if (T >= 64u) {
                m5_launch_pdl(k_wide_write_r3_bf16_v8_add_f32<3072u, true>, dim3(T), dim3(192u), 0, stream,
                    reinterpret_cast<__nv_bfloat16*>(streams), update_bf16, update_f32,
                    write_logit, retention_logit, max_forget, T);
            } else {
                m5_launch_pdl(k_wide_write_r3_bf16_v8_add_f32<3072u, false>, dim3(T), dim3(192u), 0, stream,
                    reinterpret_cast<__nv_bfloat16*>(streams), update_bf16, update_f32,
                    write_logit, retention_logit, max_forget, T);
            }
            return;
        }
        if (H == 5632u) {
            if (T >= 64u) {
                m5_launch_pdl(k_wide_write_r3_bf16_v8_add_f32<5632u, true>, dim3(T), dim3(352u), 0, stream,
                    reinterpret_cast<__nv_bfloat16*>(streams), update_bf16, update_f32,
                    write_logit, retention_logit, max_forget, T);
            } else {
                m5_launch_pdl(k_wide_write_r3_bf16_v8_add_f32<5632u, false>, dim3(T), dim3(352u), 0, stream,
                    reinterpret_cast<__nv_bfloat16*>(streams), update_bf16, update_f32,
                    write_logit, retention_logit, max_forget, T);
            }
            return;
        }
    }
    if (R == 3u && !residual_fp32 && ((H & 7u) == 0u) &&
        ((((uintptr_t)streams | (uintptr_t)update_bf16 | (uintptr_t)update_f32) & 15u) == 0u)) {
        const uint32_t vec8 = H >> 3;
        dim3 block(256u);
        dim3 grid((vec8 + 255u) / 256u, T);
        k_wide_write_r3_bf16_u4_add_f32<<<grid, block, 0, stream>>>(
            reinterpret_cast<__nv_bfloat16*>(streams), update_bf16, update_f32,
            write_logit, retention_logit, max_forget, T, H);
        return;
    }
    if (R == 3u && residual_fp32 && ((H & 3u) == 0u) &&
        ((((uintptr_t)streams | (uintptr_t)update_f32) & 15u) == 0u) &&
        ((((uintptr_t)update_bf16) & 7u) == 0u)) {
        const uint32_t vec4 = H >> 2;
        dim3 block(256u);
        dim3 grid((vec4 + 255u) / 256u, T);
        k_wide_write_r3_fp32_f4_add_f32<<<grid, block, 0, stream>>>(
            reinterpret_cast<float*>(streams), update_bf16, update_f32,
            write_logit, retention_logit, max_forget, T, H);
        return;
    }
    dim3 block(256u);
    dim3 grid((H + 255u) / 256u, T);
    k_wide_write_add_f32<<<grid, block, 0, stream>>>(
        streams, update_bf16, update_f32, write_logit, retention_logit, max_forget, T, R, H, residual_fp32);
}

namespace {

template <int MODE>
inline bool try_launch_wide_write_and_read_rmsnorm_fast(
    void* streams,
    const __nv_bfloat16* update_a,
    const __nv_bfloat16* update_b,
    const float* update_f32,
    const float* write_logit,
    const float* retention_logit,
    float max_forget,
    const float* read_logit_a,
    const __nv_bfloat16* norm_w_a,
    __nv_bfloat16* out_a,
    const float* read_logit_b,
    const __nv_bfloat16* norm_w_b,
    __nv_bfloat16* out_b,
    uint32_t T, uint32_t R, uint32_t H,
    float eps, bool residual_fp32,
    cudaStream_t stream)
{
    if (R != 3u || residual_fp32 || (H != 3072u && H != 5632u)) return false;
    const bool dual = (read_logit_b != nullptr && norm_w_b != nullptr && out_b != nullptr);
    uintptr_t ptr_or = (uintptr_t)streams | (uintptr_t)update_a | (uintptr_t)norm_w_a | (uintptr_t)out_a;
    if constexpr (MODE == M5_WWF_ADD_BF16) ptr_or |= (uintptr_t)update_b;
    if constexpr (MODE == M5_WWF_ADD_F32)  ptr_or |= (uintptr_t)update_f32;
    if (dual) ptr_or |= (uintptr_t)norm_w_b | (uintptr_t)out_b;

    const bool aligned16 = ((ptr_or & 15u) == 0u);
    const bool aligned32 = ((ptr_or & 31u) == 0u);
    if (!aligned16) return false;

    __nv_bfloat16* s_bf16 = reinterpret_cast<__nv_bfloat16*>(streams);
    if (T >= 64u && aligned32) {
        if (H == 3072u) {
            if (dual) {
                m5_launch_pdl(k_wide_write_and_read_rmsnorm_r3_bf16_v8<3072u, MODE, true, true>,
                    dim3(T), dim3(192u), 0, stream,
                    s_bf16, update_a, update_b, update_f32, write_logit, retention_logit, max_forget,
                    read_logit_a, norm_w_a, out_a, read_logit_b, norm_w_b, out_b, T, eps);
            } else {
                m5_launch_pdl(k_wide_write_and_read_rmsnorm_r3_bf16_v8<3072u, MODE, false, true>,
                    dim3(T), dim3(192u), 0, stream,
                    s_bf16, update_a, update_b, update_f32, write_logit, retention_logit, max_forget,
                    read_logit_a, norm_w_a, out_a, read_logit_b, norm_w_b, out_b, T, eps);
            }
            return true;
        }
        if (H == 5632u) {
            if (dual) {
                m5_launch_pdl(k_wide_write_and_read_rmsnorm_r3_bf16_v8<5632u, MODE, true, true>,
                    dim3(T), dim3(352u), 0, stream,
                    s_bf16, update_a, update_b, update_f32, write_logit, retention_logit, max_forget,
                    read_logit_a, norm_w_a, out_a, read_logit_b, norm_w_b, out_b, T, eps);
            } else {
                m5_launch_pdl(k_wide_write_and_read_rmsnorm_r3_bf16_v8<5632u, MODE, false, true>,
                    dim3(T), dim3(352u), 0, stream,
                    s_bf16, update_a, update_b, update_f32, write_logit, retention_logit, max_forget,
                    read_logit_a, norm_w_a, out_a, read_logit_b, norm_w_b, out_b, T, eps);
            }
            return true;
        }
    }

    if (H == 3072u) {
        if (dual) {
            m5_launch_pdl(k_wide_write_and_read_rmsnorm_r3_bf16_exact<3072u, MODE, true>,
                dim3(T), dim3(256u), 0, stream,
                s_bf16, update_a, update_b, update_f32, write_logit, retention_logit, max_forget,
                read_logit_a, norm_w_a, out_a, read_logit_b, norm_w_b, out_b, T, eps);
        } else {
            m5_launch_pdl(k_wide_write_and_read_rmsnorm_r3_bf16_exact<3072u, MODE, false>,
                dim3(T), dim3(256u), 0, stream,
                s_bf16, update_a, update_b, update_f32, write_logit, retention_logit, max_forget,
                read_logit_a, norm_w_a, out_a, read_logit_b, norm_w_b, out_b, T, eps);
        }
        return true;
    }
    if (H == 5632u) {
        if (dual) {
            m5_launch_pdl(k_wide_write_and_read_rmsnorm_r3_bf16_exact<5632u, MODE, true>,
                dim3(T), dim3(256u), 0, stream,
                s_bf16, update_a, update_b, update_f32, write_logit, retention_logit, max_forget,
                read_logit_a, norm_w_a, out_a, read_logit_b, norm_w_b, out_b, T, eps);
        } else {
            m5_launch_pdl(k_wide_write_and_read_rmsnorm_r3_bf16_exact<5632u, MODE, false>,
                dim3(T), dim3(256u), 0, stream,
                s_bf16, update_a, update_b, update_f32, write_logit, retention_logit, max_forget,
                read_logit_a, norm_w_a, out_a, read_logit_b, norm_w_b, out_b, T, eps);
        }
        return true;
    }
    return false;
}

} /* anonymous namespace */

void launch_wide_write_and_read_rmsnorm(
    void* streams,
    const __nv_bfloat16* update,
    const float* write_logit,
    const float* retention_logit,
    float max_forget,
    const float* read_logit_a,
    const __nv_bfloat16* norm_w_a,
    __nv_bfloat16* out_a,
    const float* read_logit_b,
    const __nv_bfloat16* norm_w_b,
    __nv_bfloat16* out_b,
    uint32_t T, uint32_t R, uint32_t H,
    float eps, bool residual_fp32,
    cudaStream_t stream)
{
    if (T == 0u) return;
    if (try_launch_wide_write_and_read_rmsnorm_fast<M5_WWF_SINGLE>(
            streams, update, nullptr, nullptr, write_logit, retention_logit, max_forget,
            read_logit_a, norm_w_a, out_a, read_logit_b, norm_w_b, out_b,
            T, R, H, eps, residual_fp32, stream)) {
        return;
    }
    launch_wide_write(streams, update, write_logit, retention_logit, max_forget, T, R, H, residual_fp32, stream);
    launch_wide_read_rmsnorm(streams, read_logit_a, norm_w_a, out_a, T, R, H, eps, residual_fp32, stream);
    if (read_logit_b && norm_w_b && out_b) {
        launch_wide_read_rmsnorm(streams, read_logit_b, norm_w_b, out_b, T, R, H, eps, residual_fp32, stream);
    }
}

void launch_wide_write_add_and_read_rmsnorm(
    void* streams,
    const __nv_bfloat16* update_a,
    const __nv_bfloat16* update_b,
    const float* write_logit,
    const float* retention_logit,
    float max_forget,
    const float* read_logit_a,
    const __nv_bfloat16* norm_w_a,
    __nv_bfloat16* out_a,
    const float* read_logit_b,
    const __nv_bfloat16* norm_w_b,
    __nv_bfloat16* out_b,
    uint32_t T, uint32_t R, uint32_t H,
    float eps, bool residual_fp32,
    cudaStream_t stream)
{
    if (T == 0u) return;
    if (try_launch_wide_write_and_read_rmsnorm_fast<M5_WWF_ADD_BF16>(
            streams, update_a, update_b, nullptr, write_logit, retention_logit, max_forget,
            read_logit_a, norm_w_a, out_a, read_logit_b, norm_w_b, out_b,
            T, R, H, eps, residual_fp32, stream)) {
        return;
    }
    launch_wide_write_add(streams, update_a, update_b, write_logit, retention_logit, max_forget, T, R, H, residual_fp32, stream);
    launch_wide_read_rmsnorm(streams, read_logit_a, norm_w_a, out_a, T, R, H, eps, residual_fp32, stream);
    if (read_logit_b && norm_w_b && out_b) {
        launch_wide_read_rmsnorm(streams, read_logit_b, norm_w_b, out_b, T, R, H, eps, residual_fp32, stream);
    }
}

void launch_wide_write_add_f32_and_read_rmsnorm(
    void* streams,
    const __nv_bfloat16* update_bf16,
    const float* update_f32,
    const float* write_logit,
    const float* retention_logit,
    float max_forget,
    const float* read_logit_a,
    const __nv_bfloat16* norm_w_a,
    __nv_bfloat16* out_a,
    const float* read_logit_b,
    const __nv_bfloat16* norm_w_b,
    __nv_bfloat16* out_b,
    uint32_t T, uint32_t R, uint32_t H,
    float eps, bool residual_fp32,
    cudaStream_t stream)
{
    if (T == 0u) return;
    if (try_launch_wide_write_and_read_rmsnorm_fast<M5_WWF_ADD_F32>(
            streams, update_bf16, nullptr, update_f32, write_logit, retention_logit, max_forget,
            read_logit_a, norm_w_a, out_a, read_logit_b, norm_w_b, out_b,
            T, R, H, eps, residual_fp32, stream)) {
        return;
    }
    launch_wide_write_add_f32(streams, update_bf16, update_f32, write_logit, retention_logit, max_forget, T, R, H, residual_fp32, stream);
    launch_wide_read_rmsnorm(streams, read_logit_a, norm_w_a, out_a, T, R, H, eps, residual_fp32, stream);
    if (read_logit_b && norm_w_b && out_b) {
        launch_wide_read_rmsnorm(streams, read_logit_b, norm_w_b, out_b, T, R, H, eps, residual_fp32, stream);
    }
}

void launch_rmsnorm_bf16(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    __nv_bfloat16* out,
    uint32_t T, uint32_t D, float eps,
    cudaStream_t stream)
{
    if (T == 0u) return;
    const bool aligned16 = ((((uintptr_t)x | (uintptr_t)w | (uintptr_t)out) & 15u) == 0u);
    if (aligned16) {
        if (D == 768u) {
            m5_launch_pdl(k_rmsnorm_bf16_exact<768u>, dim3(T), dim3(256u), 0, stream, x, w, out, T, eps);
            return;
        }
        if (D == 1536u) {
            m5_launch_pdl(k_rmsnorm_bf16_exact<1536u>, dim3(T), dim3(256u), 0, stream, x, w, out, T, eps);
            return;
        }
        if (D == 3072u) {
            m5_launch_pdl(k_rmsnorm_bf16_exact<3072u>, dim3(T), dim3(256u), 0, stream, x, w, out, T, eps);
            return;
        }
        if (D == 5632u) {
            m5_launch_pdl(k_rmsnorm_bf16_exact<5632u>, dim3(T), dim3(256u), 0, stream, x, w, out, T, eps);
            return;
        }
    }
    k_rmsnorm_bf16<<<T, 256u, 0, stream>>>(x, w, out, T, D, eps);
}

void launch_layernorm_bf16(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    const __nv_bfloat16* b,
    __nv_bfloat16* out,
    uint32_t T, uint32_t D, float eps,
    cudaStream_t stream)
{
    if (T == 0u) return;
    if (D == 128u && ((((uintptr_t)x | (uintptr_t)out | (uintptr_t)w | (uintptr_t)b) & 7u) == 0u)) {
        m5_launch_pdl(k_layernorm_bf16_d128, dim3(T), dim3(32u), 0, stream, x, w, b, out, T, eps);
        return;
    }
    const bool aligned16 = ((((uintptr_t)x | (uintptr_t)out | (uintptr_t)w | (uintptr_t)b) & 15u) == 0u);
    if (aligned16) {
        if (D == 3072u) {
            m5_launch_pdl(k_layernorm_bf16_1pass<12>, dim3(T), dim3(384u), 0, stream, x, w, b, out, T, eps);
            return;
        }
        if (D == 5632u) {
            m5_launch_pdl(k_layernorm_bf16_1pass<22>, dim3(T), dim3(704u), 0, stream, x, w, b, out, T, eps);
            return;
        }
    }
    k_layernorm_bf16<<<T, 256u, 0, stream>>>(x, w, b, out, T, D, eps);
}

void launch_add_bf16(
    __nv_bfloat16* dst,
    const __nv_bfloat16* src,
    uint32_t N,
    cudaStream_t stream)
{
    if (N == 0u) return;
    if (N >= 8u && ((((uintptr_t)dst | (uintptr_t)src) & 15u) == 0u)) {
        const uint32_t n_threads = (N >> 3) + (((N & 7u) != 0u) ? 1u : 0u);
        k_add_bf16_u4<<<(n_threads + 255u) / 256u, 256u, 0, stream>>>(dst, src, N);
        return;
    }
    k_add_bf16<<<(N + 255u) / 256u, 256u, 0, stream>>>(dst, src, N);
}

void launch_mtp_enorm_hnorm_concat(
    const __nv_bfloat16* e_in,
    const __nv_bfloat16* h_in,
    const __nv_bfloat16* enorm_w,
    const __nv_bfloat16* hnorm_w,
    __nv_bfloat16* out_2h,
    uint32_t T, uint32_t H, float eps,
    cudaStream_t stream)
{
    if (T == 0u) return;
    const bool aligned16 = ((((uintptr_t)e_in | (uintptr_t)h_in | (uintptr_t)enorm_w |
                              (uintptr_t)hnorm_w | (uintptr_t)out_2h) & 15u) == 0u);
    if (aligned16) {
        if (H == 3072u) {
            k_mtp_enorm_hnorm_concat_exact<3072u><<<T, 256u, 0, stream>>>(
                e_in, h_in, enorm_w, hnorm_w, out_2h, T, eps);
            return;
        }
        if (H == 5632u) {
            k_mtp_enorm_hnorm_concat_exact<5632u><<<T, 256u, 0, stream>>>(
                e_in, h_in, enorm_w, hnorm_w, out_2h, T, eps);
            return;
        }
    }
    k_mtp_enorm_hnorm_concat<<<T, 256u, 0, stream>>>(
        e_in, h_in, enorm_w, hnorm_w, out_2h, T, H, eps);
}

void launch_clamped_relu2_inplace(
    __nv_bfloat16* x,
    uint32_t N,
    float clamp_val,
    cudaStream_t stream)
{
    if (N == 0u) return;
    if (N >= 16u && ((((uintptr_t)x) & 31u) == 0u)) {
        const uint32_t n_threads = (N >> 4) + (((N & 15u) != 0u) ? 1u : 0u);
        const uint32_t blocks    = (n_threads + 255u) / 256u;
        const bool use_rev = (N > 12u * 1024u * 1024u);
        if (use_rev) {
            m5_launch_pdl(k_clamped_relu2_inplace_v8<true, true>, dim3(blocks), dim3(256u), 0, stream, x, N, clamp_val);
        } else if (clamp_val == 16.0f || N >= 64u * 4096u) {
            m5_launch_pdl(k_clamped_relu2_inplace_v8<true, false>, dim3(blocks), dim3(256u), 0, stream, x, N, clamp_val);
        } else {
            m5_launch_pdl(k_clamped_relu2_inplace_v8<false, false>, dim3(blocks), dim3(256u), 0, stream, x, N, clamp_val);
        }
        return;
    }
    if (N >= 8u && ((((uintptr_t)x) & 15u) == 0u)) {
        const uint32_t n_threads = (N >> 3) + (((N & 7u) != 0u) ? 1u : 0u);
        k_clamped_relu2_inplace_u4<<<(n_threads + 255u) / 256u, 256u, 0, stream>>>(x, N, clamp_val);
        return;
    }
    k_clamped_relu2_inplace<<<(N + 255u) / 256u, 256u, 0, stream>>>(x, N, clamp_val);
}

template <bool FUSE_RELU2>
inline void launch_linear_bf16_impl(
    const __nv_bfloat16* X,
    const M5LinearWeight& W,
    __nv_bfloat16* Y,
    uint32_t T,
    bool accumulate,
    float relu2_clamp,
    cudaStream_t stream)
{
    if (T == 0u || W.rows == 0u || W.cols == 0u) return;

    /* For NVFP4 weights with T in [5, 63], bypass the cuBLASLt BF16-dequant fallback inside
     * try_launch_linear_bf16_prefill_tc (native NVFP4 OMMA.SF TMA engages at T >= 64) and
     * dispatch directly to zero-scratch k_linear_nvfp4_hmma (8x less DRAM traffic, ~5x faster!). */
    const bool nvfp4_hmma_small_t =
        (W.format == M5_WEIGHT_NVFP4) && (T >= 5u && T < 64u) &&
        (W.scale != nullptr) && ((W.cols & 127u) == 0u) &&
        ((((uintptr_t)X | (uintptr_t)W.data) & 15u) == 0u) &&
        ((((uintptr_t)W.scale) & 7u) == 0u);

    /* Dispatch dense prefill (T >= 16, or T >= 8 for large matrices) to cuBLASLt/TMA Tensor Core GEMM;
     * keep decode (T=1), MTP verify (T=2..4), and NVFP4 T=5..63 on direct kernels_core.cu paths. */
    const bool use_tc = !nvfp4_hmma_small_t &&
                        ((T >= 16u) || (T >= 8u && W.rows >= 256u && W.cols >= 256u));
    if (use_tc && try_launch_linear_bf16_prefill_tc(X, W, Y, T, accumulate, stream)) {
        if constexpr (FUSE_RELU2) {
            launch_clamped_relu2_inplace(Y, T * W.rows, relu2_clamp, stream);
        }
        return;
    }

    dim3 block(128u); /* 4 warps per CTA */
    const uint32_t grid_x_8  = (W.rows + 7u) / 8u;
    const uint32_t grid_x_16 = (W.rows + 15u) / 16u;
    const uint32_t grid_y_4  = (T + 3u) / 4u;

    switch (W.format) {
        case M5_WEIGHT_BF16: {
            const bool aligned_bf16 = ((W.cols & 7u) == 0u) && ((((uintptr_t)X | (uintptr_t)W.data) & 15u) == 0u);
            if (T == 1u) {
                if (aligned_bf16 && W.rows >= 1024u && ((W.rows & 3u) == 0u)) {
                    m5_launch_pdl(k_linear_bf16_t1_fast<4, 4, false, FUSE_RELU2>, dim3(grid_x_16), block, 0, stream,
                        X, reinterpret_cast<const __nv_bfloat16*>(W.data), static_cast<void*>(Y), W.rows, W.cols, accumulate, relu2_clamp);
                } else if (aligned_bf16 && W.rows > 256u) {
                    m5_launch_pdl(k_linear_bf16_t1_fast<1, 4, false, FUSE_RELU2>, dim3((W.rows + 3u) / 4u), block, 0, stream,
                        X, reinterpret_cast<const __nv_bfloat16*>(W.data), static_cast<void*>(Y), W.rows, W.cols, accumulate, relu2_clamp);
                } else if (W.rows >= 1024u) {
                    k_linear_bf16_t1<4, 4, false, FUSE_RELU2><<<grid_x_16, block, 0, stream>>>(
                        X, reinterpret_cast<const __nv_bfloat16*>(W.data), Y, W.rows, W.cols, accumulate, relu2_clamp);
                } else if (W.rows <= 256u) {
                    k_linear_bf16_t1<1, 2, false, FUSE_RELU2><<<(W.rows + 1u) / 2u, dim3(64u), 0, stream>>>(
                        X, reinterpret_cast<const __nv_bfloat16*>(W.data), Y, W.rows, W.cols, accumulate, relu2_clamp);
                } else {
                    k_linear_bf16_t1<2, 4, false, FUSE_RELU2><<<grid_x_8, block, 0, stream>>>(
                        X, reinterpret_cast<const __nv_bfloat16*>(W.data), Y, W.rows, W.cols, accumulate, relu2_clamp);
                }
            } else if (T >= 5u && ((W.cols & 31u) == 0u) && ((((uintptr_t)X | (uintptr_t)W.data) & 15u) == 0u)) {
                launch_bf16_hmma_batched<false, FUSE_RELU2>(
                    X, reinterpret_cast<const __nv_bfloat16*>(W.data), Y, T, W.rows, W.cols, accumulate, stream, relu2_clamp);
            } else if (aligned_bf16 && (T & 3u) == 0u && W.rows >= 2048u && ((W.rows & 1u) == 0u)) {
                m5_launch_pdl(k_linear_bf16_tm_smem<4, 8, 2, false, FUSE_RELU2>, dim3(grid_x_16, grid_y_4), dim3(256u), 0, stream,
                    X, reinterpret_cast<const __nv_bfloat16*>(W.data), static_cast<void*>(Y), T, W.rows, W.cols, accumulate, relu2_clamp);
            } else if (aligned_bf16 && (T & 3u) == 0u && W.rows >= 256u) {
                m5_launch_pdl(k_linear_bf16_tm_smem<4, 8, 1, false, FUSE_RELU2>, dim3(grid_x_8, grid_y_4), dim3(256u), 0, stream,
                    X, reinterpret_cast<const __nv_bfloat16*>(W.data), static_cast<void*>(Y), T, W.rows, W.cols, accumulate, relu2_clamp);
            } else if (aligned_bf16 && T == 3u && W.rows >= 256u) {
                m5_launch_pdl(k_linear_bf16_tm_smem<3, 8, 1, false, FUSE_RELU2>, dim3(grid_x_8, 1u), dim3(256u), 0, stream,
                    X, reinterpret_cast<const __nv_bfloat16*>(W.data), static_cast<void*>(Y), T, W.rows, W.cols, accumulate, relu2_clamp);
            } else if (aligned_bf16 && T == 2u && W.rows >= 256u) {
                m5_launch_pdl(k_linear_bf16_tm_smem<2, 8, 1, false, FUSE_RELU2>, dim3(grid_x_8, 1u), dim3(256u), 0, stream,
                    X, reinterpret_cast<const __nv_bfloat16*>(W.data), static_cast<void*>(Y), T, W.rows, W.cols, accumulate, relu2_clamp);
            } else {
                k_linear_bf16_tm<4, false, FUSE_RELU2><<<dim3(grid_x_8, grid_y_4), block, 0, stream>>>(
                    X, reinterpret_cast<const __nv_bfloat16*>(W.data), Y, T, W.rows, W.cols, accumulate, relu2_clamp);
            }
            break;
        }
        case M5_WEIGHT_MXFP8: {
            const bool aligned_mxfp8 = ((W.cols & 31u) == 0u)
                                    && (((uintptr_t)X & 15u) == 0u)
                                    && (((uintptr_t)W.data & 31u) == 0u);
            if (T == 1u) {
                if (aligned_mxfp8 && W.rows >= 768u && (W.rows & 1u) == 0u) {
                    m5_launch_pdl(k_linear_mxfp8_t1_fast<8, 2, false, FUSE_RELU2>, dim3(grid_x_16), dim3(256u), 0, stream,
                        X, reinterpret_cast<const uint8_t*>(W.data), W.scale, static_cast<void*>(Y), W.rows, W.cols, accumulate, relu2_clamp);
                } else if (aligned_mxfp8 && W.rows <= 512u) {
                    m5_launch_pdl(k_linear_mxfp8_t1_fast<4, 1, false, FUSE_RELU2>, dim3((W.rows + 3u) / 4u), block, 0, stream,
                        X, reinterpret_cast<const uint8_t*>(W.data), W.scale, static_cast<void*>(Y), W.rows, W.cols, accumulate, relu2_clamp);
                } else if (W.rows >= 768u) {
                    k_linear_mxfp8_t1<8, false, FUSE_RELU2><<<grid_x_16, dim3(256u), 0, stream>>>(
                        X, reinterpret_cast<const uint8_t*>(W.data), W.scale, Y, W.rows, W.cols, accumulate, relu2_clamp);
                } else {
                    k_linear_mxfp8_t1<4, false, FUSE_RELU2><<<grid_x_8, block, 0, stream>>>(
                        X, reinterpret_cast<const uint8_t*>(W.data), W.scale, Y, W.rows, W.cols, accumulate, relu2_clamp);
                }
            } else if (T >= 5u && W.scale != nullptr && ((W.cols & 63u) == 0u) &&
                       ((((uintptr_t)X | (uintptr_t)W.data) & 15u) == 0u)) {
                launch_mxfp8_hmma_batched<false, FUSE_RELU2>(
                    X, reinterpret_cast<const uint8_t*>(W.data), W.scale, Y, T, W.rows, W.cols, accumulate, stream, relu2_clamp);
            } else {
                const bool use_r2 = (W.rows & 1u) == 0u && W.rows >= 3072u && W.cols >= 3072u;
                const uint32_t grid_x_4 = (W.rows + 3u) / 4u;
                if (aligned_mxfp8 && (T & 3u) == 0u && use_r2) {
                    m5_launch_pdl(k_linear_mxfp8_tm_smem<4, 8, 2, false, FUSE_RELU2>, dim3(grid_x_16, grid_y_4), dim3(256u), 0, stream,
                        X, reinterpret_cast<const uint8_t*>(W.data), W.scale, static_cast<void*>(Y), T, W.rows, W.cols, accumulate, relu2_clamp);
                } else if (aligned_mxfp8 && (T & 3u) == 0u && W.rows >= 768u) {
                    m5_launch_pdl(k_linear_mxfp8_tm_smem<4, 8, 1, false, FUSE_RELU2>, dim3(grid_x_8, grid_y_4), dim3(256u), 0, stream,
                        X, reinterpret_cast<const uint8_t*>(W.data), W.scale, static_cast<void*>(Y), T, W.rows, W.cols, accumulate, relu2_clamp);
                } else if (aligned_mxfp8 && (T & 3u) == 0u && W.rows >= 128u) {
                    m5_launch_pdl(k_linear_mxfp8_tm_smem<4, 4, 1, false, FUSE_RELU2>, dim3(grid_x_4, grid_y_4), block, 0, stream,
                        X, reinterpret_cast<const uint8_t*>(W.data), W.scale, static_cast<void*>(Y), T, W.rows, W.cols, accumulate, relu2_clamp);
                } else if (aligned_mxfp8 && T == 3u && use_r2) {
                    m5_launch_pdl(k_linear_mxfp8_tm_smem<3, 8, 2, false, FUSE_RELU2>, dim3(grid_x_16, 1u), dim3(256u), 0, stream,
                        X, reinterpret_cast<const uint8_t*>(W.data), W.scale, static_cast<void*>(Y), T, W.rows, W.cols, accumulate, relu2_clamp);
                } else if (aligned_mxfp8 && T == 3u && W.rows >= 768u) {
                    m5_launch_pdl(k_linear_mxfp8_tm_smem<3, 8, 1, false, FUSE_RELU2>, dim3(grid_x_8, 1u), dim3(256u), 0, stream,
                        X, reinterpret_cast<const uint8_t*>(W.data), W.scale, static_cast<void*>(Y), T, W.rows, W.cols, accumulate, relu2_clamp);
                } else if (aligned_mxfp8 && T == 3u && W.rows >= 128u) {
                    m5_launch_pdl(k_linear_mxfp8_tm_smem<3, 4, 1, false, FUSE_RELU2>, dim3(grid_x_4, 1u), block, 0, stream,
                        X, reinterpret_cast<const uint8_t*>(W.data), W.scale, static_cast<void*>(Y), T, W.rows, W.cols, accumulate, relu2_clamp);
                } else if (aligned_mxfp8 && T == 2u && W.rows >= 768u) {
                    m5_launch_pdl(k_linear_mxfp8_tm_smem<2, 8, 1, false, FUSE_RELU2>, dim3(grid_x_8, 1u), dim3(256u), 0, stream,
                        X, reinterpret_cast<const uint8_t*>(W.data), W.scale, static_cast<void*>(Y), T, W.rows, W.cols, accumulate, relu2_clamp);
                } else if (aligned_mxfp8 && T == 2u && W.rows >= 128u) {
                    m5_launch_pdl(k_linear_mxfp8_tm_smem<2, 4, 1, false, FUSE_RELU2>, dim3(grid_x_4, 1u), block, 0, stream,
                        X, reinterpret_cast<const uint8_t*>(W.data), W.scale, static_cast<void*>(Y), T, W.rows, W.cols, accumulate, relu2_clamp);
                } else {
                    k_linear_mxfp8_tm<4, false, FUSE_RELU2><<<dim3(grid_x_8, grid_y_4), block, 0, stream>>>(
                        X, reinterpret_cast<const uint8_t*>(W.data), W.scale, Y, T, W.rows, W.cols, accumulate, relu2_clamp);
                }
            }
            break;
        }
        case M5_WEIGHT_NVFP4: {
            auto run_nvfp4 = [&](auto wht_tag) {
                constexpr bool WHT16 = decltype(wht_tag)::value;
                const uint32_t seed = WHT16 ? W.wht16_seed : 0u;
                const bool aligned_nvfp4 = (W.scale != nullptr) && ((W.cols & 31u) == 0u) &&
                                           ((((uintptr_t)X | (uintptr_t)W.data) & 15u) == 0u) &&
                                           ((((uintptr_t)W.scale) & 1u) == 0u);
                if (T == 1u) {
                    if (aligned_nvfp4 && W.rows >= 1024u && ((W.rows & 1u) == 0u)) {
                        m5_launch_pdl(k_linear_nvfp4_t1_fast<8, 2, false, FUSE_RELU2, WHT16>, dim3(grid_x_16), dim3(256u), 0, stream,
                            X, reinterpret_cast<const uint8_t*>(W.data), W.scale, W.scale2, static_cast<void*>(Y), W.rows, W.cols, accumulate, relu2_clamp, seed);
                    } else if (aligned_nvfp4 && W.rows <= 512u) {
                        m5_launch_pdl(k_linear_nvfp4_t1_fast<4, 1, false, FUSE_RELU2, WHT16>, dim3((W.rows + 3u) / 4u), block, 0, stream,
                            X, reinterpret_cast<const uint8_t*>(W.data), W.scale, W.scale2, static_cast<void*>(Y), W.rows, W.cols, accumulate, relu2_clamp, seed);
                    } else if (aligned_nvfp4 && ((W.rows & 1u) == 0u)) {
                        m5_launch_pdl(k_linear_nvfp4_t1_fast<4, 2, false, FUSE_RELU2, WHT16>, dim3(grid_x_8), block, 0, stream,
                            X, reinterpret_cast<const uint8_t*>(W.data), W.scale, W.scale2, static_cast<void*>(Y), W.rows, W.cols, accumulate, relu2_clamp, seed);
                    } else {
                        m5_launch_pdl(k_linear_nvfp4<1, false, FUSE_RELU2, WHT16>, dim3(grid_x_8, 1u), block, 0, stream,
                            X, reinterpret_cast<const uint8_t*>(W.data), W.scale, W.scale2, static_cast<void*>(Y), 1u, W.rows, W.cols, accumulate, relu2_clamp, seed);
                    }
                } else if (T >= 5u && W.scale != nullptr && ((W.cols & 127u) == 0u) &&
                           ((((uintptr_t)X | (uintptr_t)W.data) & 15u) == 0u) &&
                           ((((uintptr_t)W.scale) & 7u) == 0u)) {
                    launch_nvfp4_hmma_batched<false, FUSE_RELU2, WHT16>(
                        X, reinterpret_cast<const uint8_t*>(W.data), W.scale, W.scale2, Y, T, W.rows, W.cols, accumulate, stream, relu2_clamp, seed);
                } else {
                    const bool use_r2 = (W.rows & 1u) == 0u && W.rows >= 3072u && W.cols >= 3072u;
                    const uint32_t grid_x_4 = (W.rows + 3u) / 4u;
                    if (aligned_nvfp4 && (T & 3u) == 0u && use_r2) {
                        m5_launch_pdl(k_linear_nvfp4_tm_smem<4, 8, 2, false, FUSE_RELU2, WHT16>, dim3(grid_x_16, grid_y_4), dim3(256u), 0, stream,
                            X, reinterpret_cast<const uint8_t*>(W.data), W.scale, W.scale2, static_cast<void*>(Y), T, W.rows, W.cols, accumulate, relu2_clamp, seed);
                    } else if (aligned_nvfp4 && (T & 3u) == 0u && W.rows >= 768u) {
                        m5_launch_pdl(k_linear_nvfp4_tm_smem<4, 8, 1, false, FUSE_RELU2, WHT16>, dim3(grid_x_8, grid_y_4), dim3(256u), 0, stream,
                            X, reinterpret_cast<const uint8_t*>(W.data), W.scale, W.scale2, static_cast<void*>(Y), T, W.rows, W.cols, accumulate, relu2_clamp, seed);
                    } else if (aligned_nvfp4 && (T & 3u) == 0u && W.rows >= 128u) {
                        m5_launch_pdl(k_linear_nvfp4_tm_smem<4, 4, 1, false, FUSE_RELU2, WHT16>, dim3(grid_x_4, grid_y_4), block, 0, stream,
                            X, reinterpret_cast<const uint8_t*>(W.data), W.scale, W.scale2, static_cast<void*>(Y), T, W.rows, W.cols, accumulate, relu2_clamp, seed);
                    } else if (aligned_nvfp4 && T == 3u && use_r2) {
                        m5_launch_pdl(k_linear_nvfp4_tm_smem<3, 8, 2, false, FUSE_RELU2, WHT16>, dim3(grid_x_16, 1u), dim3(256u), 0, stream,
                            X, reinterpret_cast<const uint8_t*>(W.data), W.scale, W.scale2, static_cast<void*>(Y), T, W.rows, W.cols, accumulate, relu2_clamp, seed);
                    } else if (aligned_nvfp4 && T == 3u && W.rows >= 768u) {
                        m5_launch_pdl(k_linear_nvfp4_tm_smem<3, 8, 1, false, FUSE_RELU2, WHT16>, dim3(grid_x_8, 1u), dim3(256u), 0, stream,
                            X, reinterpret_cast<const uint8_t*>(W.data), W.scale, W.scale2, static_cast<void*>(Y), T, W.rows, W.cols, accumulate, relu2_clamp, seed);
                    } else if (aligned_nvfp4 && T == 3u && W.rows >= 128u) {
                        m5_launch_pdl(k_linear_nvfp4_tm_smem<3, 4, 1, false, FUSE_RELU2, WHT16>, dim3(grid_x_4, 1u), block, 0, stream,
                            X, reinterpret_cast<const uint8_t*>(W.data), W.scale, W.scale2, static_cast<void*>(Y), T, W.rows, W.cols, accumulate, relu2_clamp, seed);
                    } else if (aligned_nvfp4 && T == 2u && W.rows >= 768u) {
                        m5_launch_pdl(k_linear_nvfp4_tm_smem<2, 8, 1, false, FUSE_RELU2, WHT16>, dim3(grid_x_8, 1u), dim3(256u), 0, stream,
                            X, reinterpret_cast<const uint8_t*>(W.data), W.scale, W.scale2, static_cast<void*>(Y), T, W.rows, W.cols, accumulate, relu2_clamp, seed);
                    } else if (aligned_nvfp4 && T == 2u && W.rows >= 128u) {
                        m5_launch_pdl(k_linear_nvfp4_tm_smem<2, 4, 1, false, FUSE_RELU2, WHT16>, dim3(grid_x_4, 1u), block, 0, stream,
                            X, reinterpret_cast<const uint8_t*>(W.data), W.scale, W.scale2, static_cast<void*>(Y), T, W.rows, W.cols, accumulate, relu2_clamp, seed);
                    } else {
                        m5_launch_pdl(k_linear_nvfp4<4, false, FUSE_RELU2, WHT16>, dim3(grid_x_8, grid_y_4), block, 0, stream,
                            X, reinterpret_cast<const uint8_t*>(W.data), W.scale, W.scale2, static_cast<void*>(Y), T, W.rows, W.cols, accumulate, relu2_clamp, seed);
                    }
                }
            };
            if (W.wht16_rht) run_nvfp4(std::true_type{});
            else             run_nvfp4(std::false_type{});
            break;
        }
        case M5_WEIGHT_MXFP4:
            if (T == 1u) {
                k_linear_mxfp4<1, FUSE_RELU2><<<dim3(grid_x_8, 1u), block, 0, stream>>>(
                    X, reinterpret_cast<const uint8_t*>(W.data), W.scale, Y, 1u, W.rows, W.cols, accumulate, relu2_clamp);
            } else {
                k_linear_mxfp4<4, FUSE_RELU2><<<dim3(grid_x_8, grid_y_4), block, 0, stream>>>(
                    X, reinterpret_cast<const uint8_t*>(W.data), W.scale, Y, T, W.rows, W.cols, accumulate, relu2_clamp);
            }
            break;
        case M5_WEIGHT_FP8_TENSOR:
            if (T == 1u) {
                if (W.rows >= 1024u) {
                    k_linear_fp8_t1<M5_WEIGHT_FP8_TENSOR, 4, false, FUSE_RELU2><<<grid_x_16, block, 0, stream>>>(
                        X, reinterpret_cast<const uint8_t*>(W.data), nullptr, W.scale2, Y, W.rows, W.cols, accumulate, relu2_clamp);
                } else {
                    k_linear_fp8_t1<M5_WEIGHT_FP8_TENSOR, 2, false, FUSE_RELU2><<<grid_x_8, block, 0, stream>>>(
                        X, reinterpret_cast<const uint8_t*>(W.data), nullptr, W.scale2, Y, W.rows, W.cols, accumulate, relu2_clamp);
                }
            } else {
                k_linear_fp8_tm<M5_WEIGHT_FP8_TENSOR, 4, false, FUSE_RELU2><<<dim3(grid_x_8, grid_y_4), block, 0, stream>>>(
                    X, reinterpret_cast<const uint8_t*>(W.data), nullptr, W.scale2, Y, T, W.rows, W.cols, accumulate, relu2_clamp);
            }
            break;
        case M5_WEIGHT_FP8_CHANNEL:
            if (T == 1u) {
                if (W.rows >= 1024u) {
                    k_linear_fp8_t1<M5_WEIGHT_FP8_CHANNEL, 4, false, FUSE_RELU2><<<grid_x_16, block, 0, stream>>>(
                        X, reinterpret_cast<const uint8_t*>(W.data), W.scale_f32, 1.0f, Y, W.rows, W.cols, accumulate, relu2_clamp);
                } else {
                    k_linear_fp8_t1<M5_WEIGHT_FP8_CHANNEL, 2, false, FUSE_RELU2><<<grid_x_8, block, 0, stream>>>(
                        X, reinterpret_cast<const uint8_t*>(W.data), W.scale_f32, 1.0f, Y, W.rows, W.cols, accumulate, relu2_clamp);
                }
            } else {
                k_linear_fp8_tm<M5_WEIGHT_FP8_CHANNEL, 4, false, FUSE_RELU2><<<dim3(grid_x_8, grid_y_4), block, 0, stream>>>(
                    X, reinterpret_cast<const uint8_t*>(W.data), W.scale_f32, 1.0f, Y, T, W.rows, W.cols, accumulate, relu2_clamp);
            }
            break;
        case M5_WEIGHT_FP8_BLOCK128:
            if (T == 1u) {
                if (W.rows >= 1024u) {
                    k_linear_fp8_t1<M5_WEIGHT_FP8_BLOCK128, 4, false, FUSE_RELU2><<<grid_x_16, block, 0, stream>>>(
                        X, reinterpret_cast<const uint8_t*>(W.data), W.scale_f32, 1.0f, Y, W.rows, W.cols, accumulate, relu2_clamp);
                } else {
                    k_linear_fp8_t1<M5_WEIGHT_FP8_BLOCK128, 2, false, FUSE_RELU2><<<grid_x_8, block, 0, stream>>>(
                        X, reinterpret_cast<const uint8_t*>(W.data), W.scale_f32, 1.0f, Y, W.rows, W.cols, accumulate, relu2_clamp);
                }
            } else {
                k_linear_fp8_tm<M5_WEIGHT_FP8_BLOCK128, 4, false, FUSE_RELU2><<<dim3(grid_x_8, grid_y_4), block, 0, stream>>>(
                    X, reinterpret_cast<const uint8_t*>(W.data), W.scale_f32, 1.0f, Y, T, W.rows, W.cols, accumulate, relu2_clamp);
            }
            break;
    }
}

void launch_linear_bf16(
    const __nv_bfloat16* X,
    const M5LinearWeight& W,
    __nv_bfloat16* Y,
    uint32_t T,
    bool accumulate,
    cudaStream_t stream)
{
    launch_linear_bf16_impl<false>(X, W, Y, T, accumulate, 0.0f, stream);
}

void launch_linear_bf16_relu2(
    const __nv_bfloat16* X,
    const M5LinearWeight& W,
    __nv_bfloat16* Y,
    uint32_t T,
    float relu2_clamp,
    cudaStream_t stream)
{
    if (T == 0u || W.rows == 0u || W.cols == 0u) return;
    if (T >= 64u) {
        if (relu2_clamp > 0.0f &&
            try_launch_linear_bf16_prefill_tc(X, W, Y, T, false, stream, relu2_clamp)) {
            return;
        }
        launch_linear_bf16(X, W, Y, T, false, stream);
        launch_clamped_relu2_inplace(Y, T * W.rows, relu2_clamp, stream);
        return;
    }
    launch_linear_bf16_impl<true>(X, W, Y, T, false, relu2_clamp, stream);
}

void launch_idx_wk_w_bf16(
    const __nv_bfloat16* X,
    const M5LinearWeight& W_k,
    const M5LinearWeight& W_w,
    __nv_bfloat16* Y_k,
    __nv_bfloat16* Y_w,
    uint32_t T,
    cudaStream_t stream)
{
    if (T == 0u) return;
    const bool valid_pair = (W_k.format == M5_WEIGHT_BF16 && W_w.format == M5_WEIGHT_BF16 &&
                             W_k.rows > 0u && W_w.rows > 0u && W_k.cols > 0u && W_k.cols == W_w.cols &&
                             X != nullptr && W_k.data != nullptr && W_w.data != nullptr &&
                             Y_k != nullptr && Y_w != nullptr);
    if (!valid_pair) {
        launch_linear_bf16(X, W_k, Y_k, T, false, stream);
        launch_linear_bf16(X, W_w, Y_w, T, false, stream);
        return;
    }

    const uint32_t cols       = W_k.cols;
    const uint32_t total_rows = W_k.rows + W_w.rows;
    const bool     aligned16  = ((cols & 7u) == 0u) &&
                                ((((uintptr_t)X | (uintptr_t)W_k.data | (uintptr_t)W_w.data) & 15u) == 0u);
    if (!aligned16) {
        launch_linear_bf16(X, W_k, Y_k, T, false, stream);
        launch_linear_bf16(X, W_w, Y_w, T, false, stream);
        return;
    }

    const __nv_bfloat16* Wk_p = reinterpret_cast<const __nv_bfloat16*>(W_k.data);
    const __nv_bfloat16* Ww_p = reinterpret_cast<const __nv_bfloat16*>(W_w.data);

    if (T == 1u) {
        m5_launch_pdl(k_idx_wk_w_bf16_t1<2>, dim3((total_rows + 1u) / 2u), dim3(64u), 0, stream,
            X, Wk_p, Ww_p, Y_k, Y_w, W_k.rows, W_w.rows, cols);
        return;
    }
    if (T <= 4u) {
        const uint32_t gx = (total_rows + 1u) / 2u;
        if (T == 4u) {
            m5_launch_pdl(k_idx_wk_w_bf16_tm<4, 2>, dim3(gx), dim3(64u), 0, stream,
                X, Wk_p, Ww_p, Y_k, Y_w, T, W_k.rows, W_w.rows, cols);
        } else if (T == 3u) {
            m5_launch_pdl(k_idx_wk_w_bf16_tm<3, 2>, dim3(gx), dim3(64u), 0, stream,
                X, Wk_p, Ww_p, Y_k, Y_w, T, W_k.rows, W_w.rows, cols);
        } else {
            m5_launch_pdl(k_idx_wk_w_bf16_tm<2, 2>, dim3(gx), dim3(64u), 0, stream,
                X, Wk_p, Ww_p, Y_k, Y_w, T, W_k.rows, W_w.rows, cols);
        }
        return;
    }
    if ((cols & 255u) == 0u) {
        const uint32_t gx = (total_rows + 15u) / 16u;
        const uint32_t gy = (T + 7u) / 8u;
        m5_launch_pdl(k_idx_wk_w_bf16_hmma<8, 8>, dim3(gx, gy), dim3(256u), 0, stream,
            X, Wk_p, Ww_p, Y_k, Y_w, T, W_k.rows, W_w.rows, cols);
        return;
    }
    if ((cols & 31u) == 0u) {
        const uint32_t gx = (total_rows + 15u) / 16u;
        const uint32_t gy = (T + 7u) / 8u;
        m5_launch_pdl(k_idx_wk_w_bf16_hmma<8, 1>, dim3(gx, gy), dim3(32u), 0, stream,
            X, Wk_p, Ww_p, Y_k, Y_w, T, W_k.rows, W_w.rows, cols);
        return;
    }
    launch_linear_bf16(X, W_k, Y_k, T, false, stream);
    launch_linear_bf16(X, W_w, Y_w, T, false, stream);
}

bool try_launch_linear_fp32_out(
    const __nv_bfloat16* X,
    const M5LinearWeight& W,
    float* Y_f32,
    uint32_t T,
    cudaStream_t stream)
{
    if (T == 0u || W.rows == 0u || W.cols == 0u || !X || !W.data || !Y_f32) return false;
    if (W.format == M5_WEIGHT_MXFP4) return false;

    /* Preserve prefill Tensor Core path for non-capturing T >= 8 (only use FP32-out on
     * CUDA-Graph decode/verify or T < 8 where launch_linear_bf16 uses kernels_core.cu directly). */
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    const bool capturing = (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess &&
                            cap_st != cudaStreamCaptureStatusNone);
    const bool would_use_tc = !capturing && ((T >= 16u) || (T >= 8u && W.rows >= 256u && W.cols >= 256u));
    if (would_use_tc) return false;

    dim3 block(128u);
    const uint32_t grid_x_8  = (W.rows + 7u) / 8u;
    const uint32_t grid_x_16 = (W.rows + 15u) / 16u;
    const uint32_t grid_y_4  = (T + 3u) / 4u;

    switch (W.format) {
        case M5_WEIGHT_BF16:
            if (T == 1u) {
                if (W.rows >= 1024u) {
                    k_linear_bf16_t1<4, 4, true><<<grid_x_16, block, 0, stream>>>(
                        X, reinterpret_cast<const __nv_bfloat16*>(W.data), Y_f32, W.rows, W.cols, false);
                } else if (W.rows <= 256u) {
                    k_linear_bf16_t1<1, 2, true><<<(W.rows + 1u) / 2u, dim3(64u), 0, stream>>>(
                        X, reinterpret_cast<const __nv_bfloat16*>(W.data), Y_f32, W.rows, W.cols, false);
                } else {
                    k_linear_bf16_t1<2, 4, true><<<grid_x_8, block, 0, stream>>>(
                        X, reinterpret_cast<const __nv_bfloat16*>(W.data), Y_f32, W.rows, W.cols, false);
                }
            } else if (T >= 5u && ((W.cols & 31u) == 0u) && ((((uintptr_t)X | (uintptr_t)W.data) & 15u) == 0u)) {
                launch_bf16_hmma_batched<true>(
                    X, reinterpret_cast<const __nv_bfloat16*>(W.data), Y_f32, T, W.rows, W.cols, false, stream);
            } else {
                k_linear_bf16_tm<4, true><<<dim3(grid_x_8, grid_y_4), block, 0, stream>>>(
                    X, reinterpret_cast<const __nv_bfloat16*>(W.data), Y_f32, T, W.rows, W.cols, false);
            }
            return true;
        case M5_WEIGHT_MXFP8: {
            const bool aligned_mxfp8 = ((W.cols & 31u) == 0u)
                                    && (((uintptr_t)X & 15u) == 0u)
                                    && (((uintptr_t)W.data & 31u) == 0u);
            if (T == 1u) {
                if (aligned_mxfp8 && W.rows >= 768u && (W.rows & 1u) == 0u) {
                    m5_launch_pdl(k_linear_mxfp8_t1_fast<8, 2, true>, dim3(grid_x_16), dim3(256u), 0, stream,
                        X, reinterpret_cast<const uint8_t*>(W.data), W.scale, static_cast<void*>(Y_f32), W.rows, W.cols, false, 0.0f);
                } else if (aligned_mxfp8 && W.rows <= 512u) {
                    m5_launch_pdl(k_linear_mxfp8_t1_fast<4, 1, true>, dim3((W.rows + 3u) / 4u), block, 0, stream,
                        X, reinterpret_cast<const uint8_t*>(W.data), W.scale, static_cast<void*>(Y_f32), W.rows, W.cols, false, 0.0f);
                } else if (W.rows >= 768u) {
                    k_linear_mxfp8_t1<8, true><<<grid_x_16, dim3(256u), 0, stream>>>(
                        X, reinterpret_cast<const uint8_t*>(W.data), W.scale, Y_f32, W.rows, W.cols, false, 0.0f);
                } else {
                    k_linear_mxfp8_t1<4, true><<<grid_x_8, block, 0, stream>>>(
                        X, reinterpret_cast<const uint8_t*>(W.data), W.scale, Y_f32, W.rows, W.cols, false, 0.0f);
                }
            } else if (T >= 5u && W.scale != nullptr && ((W.cols & 63u) == 0u) &&
                       ((((uintptr_t)X | (uintptr_t)W.data) & 15u) == 0u)) {
                launch_mxfp8_hmma_batched<true>(
                    X, reinterpret_cast<const uint8_t*>(W.data), W.scale, Y_f32, T, W.rows, W.cols, false, stream);
            } else {
                const bool use_r2 = (W.rows & 1u) == 0u && W.rows >= 3072u && W.cols >= 3072u;
                const uint32_t grid_x_4 = (W.rows + 3u) / 4u;
                if (aligned_mxfp8 && (T & 3u) == 0u && use_r2) {
                    m5_launch_pdl(k_linear_mxfp8_tm_smem<4, 8, 2, true>, dim3(grid_x_16, grid_y_4), dim3(256u), 0, stream,
                        X, reinterpret_cast<const uint8_t*>(W.data), W.scale, static_cast<void*>(Y_f32), T, W.rows, W.cols, false, 0.0f);
                } else if (aligned_mxfp8 && (T & 3u) == 0u && W.rows >= 768u) {
                    m5_launch_pdl(k_linear_mxfp8_tm_smem<4, 8, 1, true>, dim3(grid_x_8, grid_y_4), dim3(256u), 0, stream,
                        X, reinterpret_cast<const uint8_t*>(W.data), W.scale, static_cast<void*>(Y_f32), T, W.rows, W.cols, false, 0.0f);
                } else if (aligned_mxfp8 && (T & 3u) == 0u && W.rows >= 128u) {
                    m5_launch_pdl(k_linear_mxfp8_tm_smem<4, 4, 1, true>, dim3(grid_x_4, grid_y_4), block, 0, stream,
                        X, reinterpret_cast<const uint8_t*>(W.data), W.scale, static_cast<void*>(Y_f32), T, W.rows, W.cols, false, 0.0f);
                } else if (aligned_mxfp8 && T == 3u && use_r2) {
                    m5_launch_pdl(k_linear_mxfp8_tm_smem<3, 8, 2, true>, dim3(grid_x_16, 1u), dim3(256u), 0, stream,
                        X, reinterpret_cast<const uint8_t*>(W.data), W.scale, static_cast<void*>(Y_f32), T, W.rows, W.cols, false, 0.0f);
                } else if (aligned_mxfp8 && T == 3u && W.rows >= 768u) {
                    m5_launch_pdl(k_linear_mxfp8_tm_smem<3, 8, 1, true>, dim3(grid_x_8, 1u), dim3(256u), 0, stream,
                        X, reinterpret_cast<const uint8_t*>(W.data), W.scale, static_cast<void*>(Y_f32), T, W.rows, W.cols, false, 0.0f);
                } else if (aligned_mxfp8 && T == 3u && W.rows >= 128u) {
                    m5_launch_pdl(k_linear_mxfp8_tm_smem<3, 4, 1, true>, dim3(grid_x_4, 1u), block, 0, stream,
                        X, reinterpret_cast<const uint8_t*>(W.data), W.scale, static_cast<void*>(Y_f32), T, W.rows, W.cols, false, 0.0f);
                } else if (aligned_mxfp8 && T == 2u && W.rows >= 768u) {
                    m5_launch_pdl(k_linear_mxfp8_tm_smem<2, 8, 1, true>, dim3(grid_x_8, 1u), dim3(256u), 0, stream,
                        X, reinterpret_cast<const uint8_t*>(W.data), W.scale, static_cast<void*>(Y_f32), T, W.rows, W.cols, false, 0.0f);
                } else if (aligned_mxfp8 && T == 2u && W.rows >= 128u) {
                    m5_launch_pdl(k_linear_mxfp8_tm_smem<2, 4, 1, true>, dim3(grid_x_4, 1u), block, 0, stream,
                        X, reinterpret_cast<const uint8_t*>(W.data), W.scale, static_cast<void*>(Y_f32), T, W.rows, W.cols, false, 0.0f);
                } else {
                    k_linear_mxfp8_tm<4, true><<<dim3(grid_x_8, grid_y_4), block, 0, stream>>>(
                        X, reinterpret_cast<const uint8_t*>(W.data), W.scale, Y_f32, T, W.rows, W.cols, false, 0.0f);
                }
            }
            return true;
        }
        case M5_WEIGHT_NVFP4: {
            auto run_nvfp4_f32 = [&](auto wht_tag) {
                constexpr bool WHT16 = decltype(wht_tag)::value;
                const uint32_t seed = WHT16 ? W.wht16_seed : 0u;
                const bool aligned_nvfp4 = (W.scale != nullptr) && ((W.cols & 31u) == 0u) &&
                                           ((((uintptr_t)X | (uintptr_t)W.data) & 15u) == 0u) &&
                                           ((((uintptr_t)W.scale) & 1u) == 0u);
                if (T == 1u) {
                    if (aligned_nvfp4 && W.rows >= 1024u && ((W.rows & 1u) == 0u)) {
                        m5_launch_pdl(k_linear_nvfp4_t1_fast<8, 2, true, false, WHT16>, dim3(grid_x_16), dim3(256u), 0, stream,
                            X, reinterpret_cast<const uint8_t*>(W.data), W.scale, W.scale2, static_cast<void*>(Y_f32), W.rows, W.cols, false, 0.0f, seed);
                    } else if (aligned_nvfp4 && W.rows <= 512u) {
                        m5_launch_pdl(k_linear_nvfp4_t1_fast<4, 1, true, false, WHT16>, dim3((W.rows + 3u) / 4u), block, 0, stream,
                            X, reinterpret_cast<const uint8_t*>(W.data), W.scale, W.scale2, static_cast<void*>(Y_f32), W.rows, W.cols, false, 0.0f, seed);
                    } else {
                        m5_launch_pdl(k_linear_nvfp4<1, true, false, WHT16>, dim3(grid_x_8, 1u), block, 0, stream,
                            X, reinterpret_cast<const uint8_t*>(W.data), W.scale, W.scale2, static_cast<void*>(Y_f32), 1u, W.rows, W.cols, false, 0.0f, seed);
                    }
                } else if (T >= 5u && W.scale != nullptr && ((W.cols & 127u) == 0u) &&
                           ((((uintptr_t)X | (uintptr_t)W.data) & 15u) == 0u) &&
                           ((((uintptr_t)W.scale) & 7u) == 0u)) {
                    launch_nvfp4_hmma_batched<true, false, WHT16>(
                        X, reinterpret_cast<const uint8_t*>(W.data), W.scale, W.scale2, Y_f32, T, W.rows, W.cols, false, stream, 0.0f, seed);
                } else {
                    const bool use_r2 = (W.rows & 1u) == 0u && W.rows >= 3072u && W.cols >= 3072u;
                    const uint32_t grid_x_4 = (W.rows + 3u) / 4u;
                    if (aligned_nvfp4 && (T & 3u) == 0u && use_r2) {
                        m5_launch_pdl(k_linear_nvfp4_tm_smem<4, 8, 2, true, false, WHT16>, dim3(grid_x_16, grid_y_4), dim3(256u), 0, stream,
                            X, reinterpret_cast<const uint8_t*>(W.data), W.scale, W.scale2, static_cast<void*>(Y_f32), T, W.rows, W.cols, false, 0.0f, seed);
                    } else if (aligned_nvfp4 && (T & 3u) == 0u && W.rows >= 768u) {
                        m5_launch_pdl(k_linear_nvfp4_tm_smem<4, 8, 1, true, false, WHT16>, dim3(grid_x_8, grid_y_4), dim3(256u), 0, stream,
                            X, reinterpret_cast<const uint8_t*>(W.data), W.scale, W.scale2, static_cast<void*>(Y_f32), T, W.rows, W.cols, false, 0.0f, seed);
                    } else if (aligned_nvfp4 && T == 3u && use_r2) {
                        m5_launch_pdl(k_linear_nvfp4_tm_smem<3, 8, 2, true, false, WHT16>, dim3(grid_x_16, 1u), dim3(256u), 0, stream,
                            X, reinterpret_cast<const uint8_t*>(W.data), W.scale, W.scale2, static_cast<void*>(Y_f32), T, W.rows, W.cols, false, 0.0f, seed);
                    } else if (aligned_nvfp4 && T == 3u && W.rows >= 768u) {
                        m5_launch_pdl(k_linear_nvfp4_tm_smem<3, 8, 1, true, false, WHT16>, dim3(grid_x_8, 1u), dim3(256u), 0, stream,
                            X, reinterpret_cast<const uint8_t*>(W.data), W.scale, W.scale2, static_cast<void*>(Y_f32), T, W.rows, W.cols, false, 0.0f, seed);
                    } else if (aligned_nvfp4 && T == 2u && W.rows >= 768u) {
                        m5_launch_pdl(k_linear_nvfp4_tm_smem<2, 8, 1, true, false, WHT16>, dim3(grid_x_8, 1u), dim3(256u), 0, stream,
                            X, reinterpret_cast<const uint8_t*>(W.data), W.scale, W.scale2, static_cast<void*>(Y_f32), T, W.rows, W.cols, false, 0.0f, seed);
                    } else if (aligned_nvfp4 && T == 2u && W.rows >= 128u) {
                        m5_launch_pdl(k_linear_nvfp4_tm_smem<2, 4, 1, true, false, WHT16>, dim3(grid_x_4, 1u), block, 0, stream,
                            X, reinterpret_cast<const uint8_t*>(W.data), W.scale, W.scale2, static_cast<void*>(Y_f32), T, W.rows, W.cols, false, 0.0f, seed);
                    } else {
                        m5_launch_pdl(k_linear_nvfp4<4, true, false, WHT16>, dim3(grid_x_8, grid_y_4), block, 0, stream,
                            X, reinterpret_cast<const uint8_t*>(W.data), W.scale, W.scale2, static_cast<void*>(Y_f32), T, W.rows, W.cols, false, 0.0f, seed);
                    }
                }
            };
            if (W.wht16_rht) run_nvfp4_f32(std::true_type{});
            else             run_nvfp4_f32(std::false_type{});
            return true;
        }
        case M5_WEIGHT_FP8_TENSOR:
            if (T == 1u) {
                if (W.rows >= 1024u) {
                    k_linear_fp8_t1<M5_WEIGHT_FP8_TENSOR, 4, true><<<grid_x_16, block, 0, stream>>>(
                        X, reinterpret_cast<const uint8_t*>(W.data), nullptr, W.scale2, Y_f32, W.rows, W.cols, false);
                } else {
                    k_linear_fp8_t1<M5_WEIGHT_FP8_TENSOR, 2, true><<<grid_x_8, block, 0, stream>>>(
                        X, reinterpret_cast<const uint8_t*>(W.data), nullptr, W.scale2, Y_f32, W.rows, W.cols, false);
                }
            } else {
                k_linear_fp8_tm<M5_WEIGHT_FP8_TENSOR, 4, true><<<dim3(grid_x_8, grid_y_4), block, 0, stream>>>(
                    X, reinterpret_cast<const uint8_t*>(W.data), nullptr, W.scale2, Y_f32, T, W.rows, W.cols, false);
            }
            return true;
        case M5_WEIGHT_FP8_CHANNEL:
            if (T == 1u) {
                if (W.rows >= 1024u) {
                    k_linear_fp8_t1<M5_WEIGHT_FP8_CHANNEL, 4, true><<<grid_x_16, block, 0, stream>>>(
                        X, reinterpret_cast<const uint8_t*>(W.data), W.scale_f32, 1.0f, Y_f32, W.rows, W.cols, false);
                } else {
                    k_linear_fp8_t1<M5_WEIGHT_FP8_CHANNEL, 2, true><<<grid_x_8, block, 0, stream>>>(
                        X, reinterpret_cast<const uint8_t*>(W.data), W.scale_f32, 1.0f, Y_f32, W.rows, W.cols, false);
                }
            } else {
                k_linear_fp8_tm<M5_WEIGHT_FP8_CHANNEL, 4, true><<<dim3(grid_x_8, grid_y_4), block, 0, stream>>>(
                    X, reinterpret_cast<const uint8_t*>(W.data), W.scale_f32, 1.0f, Y_f32, T, W.rows, W.cols, false);
            }
            return true;
        case M5_WEIGHT_FP8_BLOCK128:
            if (T == 1u) {
                if (W.rows >= 1024u) {
                    k_linear_fp8_t1<M5_WEIGHT_FP8_BLOCK128, 4, true><<<grid_x_16, block, 0, stream>>>(
                        X, reinterpret_cast<const uint8_t*>(W.data), W.scale_f32, 1.0f, Y_f32, W.rows, W.cols, false);
                } else {
                    k_linear_fp8_t1<M5_WEIGHT_FP8_BLOCK128, 2, true><<<grid_x_8, block, 0, stream>>>(
                        X, reinterpret_cast<const uint8_t*>(W.data), W.scale_f32, 1.0f, Y_f32, W.rows, W.cols, false);
                }
            } else {
                k_linear_fp8_tm<M5_WEIGHT_FP8_BLOCK128, 4, true><<<dim3(grid_x_8, grid_y_4), block, 0, stream>>>(
                    X, reinterpret_cast<const uint8_t*>(W.data), W.scale_f32, 1.0f, Y_f32, T, W.rows, W.cols, false);
            }
            return true;
        default:
            return false;
    }
}

void launch_dequant_fp8_to_bf16(
    const uint8_t* src_e4m3,
    M5WeightFormat fmt,
    const uint8_t* scale_u8,
    const float* scale_f32,
    float scale_tensor,
    __nv_bfloat16* dst_bf16,
    uint32_t src_rows, uint32_t src_cols,
    bool transpose,
    cudaStream_t stream)
{
    const uint64_t total = (uint64_t)src_rows * src_cols;
    if (total == 0ull) return;
    dim3 grid(src_rows, (src_cols + 255u) / 256u);
    k_dequant_fp8_to_bf16<<<grid, 256u, 0, stream>>>(
        src_e4m3, (uint32_t)fmt, scale_u8, scale_f32, scale_tensor, dst_bf16,
        src_rows, src_cols, transpose);
}

void launch_transpose_bf16(
    const __nv_bfloat16* src,
    __nv_bfloat16* dst,
    uint32_t src_rows, uint32_t src_cols,
    cudaStream_t stream)
{
    const uint64_t total = (uint64_t)src_rows * src_cols;
    if (total == 0ull) return;
    dim3 grid(src_rows, (src_cols + 255u) / 256u);
    k_transpose_bf16<<<grid, 256u, 0, stream>>>(
        src, dst, src_rows, src_cols);
}

void launch_quantize_bf16_to_nvfp4(
    const __nv_bfloat16* src,
    uint8_t* dst_packed,
    uint8_t* dst_scale,
    float* dst_scale2,
    uint32_t rows, uint32_t cols,
    cudaStream_t stream,
    bool wht16_rht,
    uint32_t wht16_seed)
{
    const uint64_t N = (uint64_t)rows * cols;
    if (N == 0u) return;
    static std::atomic<uint32_t> s_energy_slot{0u};
    const uint32_t slot = s_energy_slot.fetch_add(1u, std::memory_order_relaxed) & 63u;
    const bool do_wht16 = wht16_rht && ((cols & 15u) == 0u);
    cudaMemsetAsync(dst_scale2, 0, sizeof(float), stream);
    if (do_wht16) {
        const uint32_t r_grid = (rows < 256u) ? rows : 256u;
        k_compute_global_amax_wht16<<<r_grid, 256u, 0, stream>>>(src, rows, cols, wht16_seed, dst_scale2);
    } else {
        const uint32_t blocks = (uint32_t)((N + 1023ull) / 1024ull);
        k_compute_global_amax<<<blocks < 256u ? blocks : 256u, 256u, 0, stream>>>(src, N, dst_scale2);
    }
    k_finalize_nvfp4_scale2<<<1u, 1u, 0, stream>>>(dst_scale2, slot);
    const char* env_mse = std::getenv("SPARKLES_M5_NVFP4_MSE");
    const bool use_mse = (!env_mse || env_mse[0] == '\0') ||
                         (std::strcmp(env_mse, "0") != 0 && std::strcmp(env_mse, "false") != 0 &&
                          std::strcmp(env_mse, "FALSE") != 0 && std::strcmp(env_mse, "off") != 0);
    if (do_wht16) {
        const uint32_t n_blocks = cols >> 4;
        const dim3 grid_2d((n_blocks + 255u) / 256u, rows);
        if (use_mse) {
            k_quantize_bf16_to_nvfp4_blocks_mse<true><<<grid_2d, 256u, 0, stream>>>(
                src, dst_packed, dst_scale, dst_scale2, rows, cols, slot, wht16_seed);
            k_apply_nvfp4_norm_comp<<<1u, 1u, 0, stream>>>(dst_scale2, slot);
        } else {
            k_quantize_bf16_to_nvfp4_blocks<true><<<grid_2d, 256u, 0, stream>>>(
                src, dst_packed, dst_scale, dst_scale2, rows, cols, wht16_seed);
        }
    } else {
        const uint64_t total_b16 = N >> 4;
        const uint32_t grid_b16 = (uint32_t)((total_b16 + 255ull) / 256ull);
        if (use_mse) {
            k_quantize_bf16_to_nvfp4_blocks_mse<false><<<grid_b16, 256u, 0, stream>>>(
                src, dst_packed, dst_scale, dst_scale2, rows, cols, slot, 0u);
            k_apply_nvfp4_norm_comp<<<1u, 1u, 0, stream>>>(dst_scale2, slot);
        } else {
            k_quantize_bf16_to_nvfp4_blocks<false><<<grid_b16, 256u, 0, stream>>>(
                src, dst_packed, dst_scale, dst_scale2, rows, cols, 0u);
        }
    }
}

void launch_lm_head_fp32(
    const __nv_bfloat16* hidden,
    const M5LinearWeight& lm_head,
    float* logits_fp32,
    uint32_t B,
    cudaStream_t stream)
{
    if (B == 0u || lm_head.rows == 0u) return;
    dim3 block(128u);
    const uint32_t grid_x_8  = (lm_head.rows + 7u) / 8u;
    const uint32_t grid_x_16 = (lm_head.rows + 15u) / 16u;
    const uint32_t grid_y_4  = (B + 3u) / 4u;

    if (lm_head.format == M5_WEIGHT_MXFP8) {
        const bool aligned_lm = ((lm_head.cols & 31u) == 0u)
                             && (((uintptr_t)hidden & 15u) == 0u)
                             && (((uintptr_t)lm_head.data & 31u) == 0u);
        if (B == 1u) {
            if (aligned_lm && lm_head.rows >= 768u && (lm_head.rows & 1u) == 0u) {
                m5_launch_pdl(k_linear_mxfp8_t1_fast<8, 2, true>, dim3(grid_x_16), dim3(256u), 0, stream,
                    hidden, reinterpret_cast<const uint8_t*>(lm_head.data), lm_head.scale,
                    static_cast<void*>(logits_fp32), lm_head.rows, lm_head.cols, false, 0.0f);
            } else if (lm_head.rows >= 768u) {
                k_linear_mxfp8_t1<8, true><<<grid_x_16, dim3(256u), 0, stream>>>(
                    hidden, reinterpret_cast<const uint8_t*>(lm_head.data), lm_head.scale,
                    logits_fp32, lm_head.rows, lm_head.cols, false, 0.0f);
            } else {
                k_linear_mxfp8_t1<4, true><<<grid_x_8, block, 0, stream>>>(
                    hidden, reinterpret_cast<const uint8_t*>(lm_head.data), lm_head.scale,
                    logits_fp32, lm_head.rows, lm_head.cols, false, 0.0f);
            }
        } else if (B >= 5u && lm_head.scale != nullptr && ((lm_head.cols & 63u) == 0u) &&
                   ((((uintptr_t)hidden | (uintptr_t)lm_head.data) & 15u) == 0u)) {
            launch_mxfp8_hmma_batched<true>(
                hidden, reinterpret_cast<const uint8_t*>(lm_head.data), lm_head.scale,
                logits_fp32, B, lm_head.rows, lm_head.cols, false, stream);
        } else {
            if (aligned_lm && (B & 3u) == 0u) {
                m5_launch_pdl(k_linear_mxfp8_tm_smem<4, 8, 1, true>, dim3(grid_x_8, grid_y_4), dim3(256u), 0, stream,
                    hidden, reinterpret_cast<const uint8_t*>(lm_head.data), lm_head.scale,
                    static_cast<void*>(logits_fp32), B, lm_head.rows, lm_head.cols, false, 0.0f);
            } else if (aligned_lm && B == 3u) {
                m5_launch_pdl(k_linear_mxfp8_tm_smem<3, 8, 1, true>, dim3(grid_x_8, 1u), dim3(256u), 0, stream,
                    hidden, reinterpret_cast<const uint8_t*>(lm_head.data), lm_head.scale,
                    static_cast<void*>(logits_fp32), B, lm_head.rows, lm_head.cols, false, 0.0f);
            } else if (aligned_lm && B == 2u) {
                m5_launch_pdl(k_linear_mxfp8_tm_smem<2, 8, 1, true>, dim3(grid_x_8, 1u), dim3(256u), 0, stream,
                    hidden, reinterpret_cast<const uint8_t*>(lm_head.data), lm_head.scale,
                    static_cast<void*>(logits_fp32), B, lm_head.rows, lm_head.cols, false, 0.0f);
            } else {
                k_linear_mxfp8_tm<4, true><<<dim3(grid_x_8, grid_y_4), block, 0, stream>>>(
                    hidden, reinterpret_cast<const uint8_t*>(lm_head.data), lm_head.scale,
                    logits_fp32, B, lm_head.rows, lm_head.cols, false, 0.0f);
            }
        }
    } else if (lm_head.format == M5_WEIGHT_NVFP4) {
        auto run_lm_nvfp4 = [&](auto wht_tag) {
            constexpr bool WHT16 = decltype(wht_tag)::value;
            const uint32_t seed = WHT16 ? lm_head.wht16_seed : 0u;
            const bool aligned_lm_nvfp4 = (lm_head.scale != nullptr) && ((lm_head.cols & 31u) == 0u) &&
                                          ((((uintptr_t)hidden | (uintptr_t)lm_head.data) & 15u) == 0u) &&
                                          ((((uintptr_t)lm_head.scale) & 1u) == 0u);
            if (B == 1u) {
                if (aligned_lm_nvfp4 && lm_head.rows >= 1024u && ((lm_head.rows & 1u) == 0u)) {
                    m5_launch_pdl(k_linear_nvfp4_t1_fast<8, 2, true, false, WHT16>, dim3(grid_x_16), dim3(256u), 0, stream,
                        hidden, reinterpret_cast<const uint8_t*>(lm_head.data), lm_head.scale, lm_head.scale2,
                        static_cast<void*>(logits_fp32), lm_head.rows, lm_head.cols, false, 0.0f, seed);
                } else {
                    m5_launch_pdl(k_linear_nvfp4<1, true, false, WHT16>, dim3(grid_x_8, 1u), block, 0, stream,
                        hidden, reinterpret_cast<const uint8_t*>(lm_head.data), lm_head.scale, lm_head.scale2,
                        static_cast<void*>(logits_fp32), 1u, lm_head.rows, lm_head.cols, false, 0.0f, seed);
                }
            } else if (B >= 5u && lm_head.scale != nullptr && ((lm_head.cols & 127u) == 0u) &&
                       ((((uintptr_t)hidden | (uintptr_t)lm_head.data) & 15u) == 0u) &&
                       ((((uintptr_t)lm_head.scale) & 7u) == 0u)) {
                launch_nvfp4_hmma_batched<true, false, WHT16>(
                    hidden, reinterpret_cast<const uint8_t*>(lm_head.data), lm_head.scale, lm_head.scale2,
                    logits_fp32, B, lm_head.rows, lm_head.cols, false, stream, 0.0f, seed);
            } else if (aligned_lm_nvfp4 && (B & 3u) == 0u) {
                m5_launch_pdl(k_linear_nvfp4_tm_smem<4, 8, 1, true, false, WHT16>, dim3(grid_x_8, grid_y_4), dim3(256u), 0, stream,
                    hidden, reinterpret_cast<const uint8_t*>(lm_head.data), lm_head.scale, lm_head.scale2,
                    static_cast<void*>(logits_fp32), B, lm_head.rows, lm_head.cols, false, 0.0f, seed);
            } else if (aligned_lm_nvfp4 && B == 3u) {
                m5_launch_pdl(k_linear_nvfp4_tm_smem<3, 8, 1, true, false, WHT16>, dim3(grid_x_8, 1u), dim3(256u), 0, stream,
                    hidden, reinterpret_cast<const uint8_t*>(lm_head.data), lm_head.scale, lm_head.scale2,
                    static_cast<void*>(logits_fp32), B, lm_head.rows, lm_head.cols, false, 0.0f, seed);
            } else if (aligned_lm_nvfp4 && B == 2u) {
                m5_launch_pdl(k_linear_nvfp4_tm_smem<2, 8, 1, true, false, WHT16>, dim3(grid_x_8, 1u), dim3(256u), 0, stream,
                    hidden, reinterpret_cast<const uint8_t*>(lm_head.data), lm_head.scale, lm_head.scale2,
                    static_cast<void*>(logits_fp32), B, lm_head.rows, lm_head.cols, false, 0.0f, seed);
            } else {
                m5_launch_pdl(k_linear_nvfp4<4, true, false, WHT16>, dim3(grid_x_8, grid_y_4), block, 0, stream,
                    hidden, reinterpret_cast<const uint8_t*>(lm_head.data), lm_head.scale, lm_head.scale2,
                    static_cast<void*>(logits_fp32), B, lm_head.rows, lm_head.cols, false, 0.0f, seed);
            }
        };
        if (lm_head.wht16_rht) run_lm_nvfp4(std::true_type{});
        else                   run_lm_nvfp4(std::false_type{});
    } else if (lm_head.format == M5_WEIGHT_FP8_TENSOR) {
        if (B == 1u) {
            k_linear_fp8_t1<M5_WEIGHT_FP8_TENSOR, 4, true><<<grid_x_16, block, 0, stream>>>(
                hidden, reinterpret_cast<const uint8_t*>(lm_head.data), nullptr, lm_head.scale2,
                logits_fp32, lm_head.rows, lm_head.cols, false);
        } else {
            k_linear_fp8_tm<M5_WEIGHT_FP8_TENSOR, 4, true><<<dim3(grid_x_8, grid_y_4), block, 0, stream>>>(
                hidden, reinterpret_cast<const uint8_t*>(lm_head.data), nullptr, lm_head.scale2,
                logits_fp32, B, lm_head.rows, lm_head.cols, false);
        }
    } else if (lm_head.format == M5_WEIGHT_FP8_CHANNEL) {
        if (B == 1u) {
            k_linear_fp8_t1<M5_WEIGHT_FP8_CHANNEL, 4, true><<<grid_x_16, block, 0, stream>>>(
                hidden, reinterpret_cast<const uint8_t*>(lm_head.data), lm_head.scale_f32, 1.0f,
                logits_fp32, lm_head.rows, lm_head.cols, false);
        } else {
            k_linear_fp8_tm<M5_WEIGHT_FP8_CHANNEL, 4, true><<<dim3(grid_x_8, grid_y_4), block, 0, stream>>>(
                hidden, reinterpret_cast<const uint8_t*>(lm_head.data), lm_head.scale_f32, 1.0f,
                logits_fp32, B, lm_head.rows, lm_head.cols, false);
        }
    } else if (lm_head.format == M5_WEIGHT_FP8_BLOCK128) {
        if (B == 1u) {
            k_linear_fp8_t1<M5_WEIGHT_FP8_BLOCK128, 4, true><<<grid_x_16, block, 0, stream>>>(
                hidden, reinterpret_cast<const uint8_t*>(lm_head.data), lm_head.scale_f32, 1.0f,
                logits_fp32, lm_head.rows, lm_head.cols, false);
        } else {
            k_linear_fp8_tm<M5_WEIGHT_FP8_BLOCK128, 4, true><<<dim3(grid_x_8, grid_y_4), block, 0, stream>>>(
                hidden, reinterpret_cast<const uint8_t*>(lm_head.data), lm_head.scale_f32, 1.0f,
                logits_fp32, B, lm_head.rows, lm_head.cols, false);
        }
    } else {
        if (B == 1u) {
            k_linear_bf16_t1<4, 4, true><<<grid_x_16, block, 0, stream>>>(
                hidden, reinterpret_cast<const __nv_bfloat16*>(lm_head.data),
                logits_fp32, lm_head.rows, lm_head.cols, false);
        } else if (B >= 5u && ((lm_head.cols & 31u) == 0u) &&
                   ((((uintptr_t)hidden | (uintptr_t)lm_head.data) & 15u) == 0u)) {
            launch_bf16_hmma_batched<true>(
                hidden, reinterpret_cast<const __nv_bfloat16*>(lm_head.data),
                logits_fp32, B, lm_head.rows, lm_head.cols, false, stream);
        } else {
            k_linear_bf16_tm<4, true><<<dim3(grid_x_8, grid_y_4), block, 0, stream>>>(
                hidden, reinterpret_cast<const __nv_bfloat16*>(lm_head.data),
                logits_fp32, B, lm_head.rows, lm_head.cols, false);
        }
    }
}

void launch_sample_tokens(
    const float* logits_fp32,
    uint32_t B, uint32_t V,
    const M5SamplingParams* d_params,
    int32_t* d_out_tokens,
    cudaStream_t stream,
    uint32_t* d_seen_masks,
    const uint32_t* d_slot_ids,
    uint32_t mask_words)
{
    if (B == 0u || V == 0u) return;
    m5_launch_pdl(k_sample_tokens, dim3(B), dim3(M5_SAMPLER_THREADS), 0, stream,
        logits_fp32, B, V, d_params, d_out_tokens, d_seen_masks, d_slot_ids, mask_words);
}

void launch_compute_filtered_probs(
    const float* logits_fp32,
    uint32_t V,
    const M5SamplingParams* d_param,
    const uint32_t* d_seen_mask,
    float* d_probs_out,
    cudaStream_t stream)
{
    if (V == 0u) return;
    k_compute_filtered_probs<<<1u, M5_SAMPLER_THREADS, 0, stream>>>(
        logits_fp32, V, d_param, d_seen_mask, d_probs_out);
}

void launch_sample_from_probs(
    const float* probs_fp32,
    uint32_t V,
    uint64_t seed, uint64_t counter, uint32_t salt,
    uint32_t* d_seen_mask,
    int32_t* d_out_tok,
    cudaStream_t stream)
{
    if (V == 0u) return;
    k_sample_from_probs<<<1u, 256u, 0, stream>>>(
        probs_fp32, V, seed, counter, salt, d_seen_mask, d_out_tok);
}

void launch_spec_residual_probs(
    const float* p_probs,
    const float* q_probs,
    uint32_t V,
    float* d_res_probs,
    float* d_res_sum,
    cudaStream_t stream)
{
    if (V == 0u) return;
    k_spec_residual_probs<<<1u, 256u, 0, stream>>>(p_probs, q_probs, V, d_res_probs, d_res_sum);
}

void launch_mark_seen_token(
    uint32_t* d_seen_mask,
    uint32_t V,
    int32_t tok_id,
    cudaStream_t stream)
{
    if (!d_seen_mask || V == 0u) return;
    k_mark_seen_token<<<1u, 1u, 0, stream>>>(d_seen_mask, V, tok_id);
}

void launch_apply_vocab_bitmask(
    float* d_logits_fp32,
    const uint32_t* d_vocab_masks,
    const uint8_t* d_mask_active,
    const uint32_t* d_slot_ids,
    uint32_t B, uint32_t V, uint32_t mask_words,
    cudaStream_t stream)
{
    if (!d_logits_fp32 || !d_vocab_masks || !d_mask_active || B == 0u || V == 0u || mask_words == 0u) return;
    const uint32_t blocks_x = (V + 255u) / 256u;
    const uint32_t gx = (blocks_x > 256u) ? 256u : blocks_x;
    k_apply_vocab_bitmask<<<dim3(gx, B), 256u, 0, stream>>>(
        d_logits_fp32, d_vocab_masks, d_mask_active, d_slot_ids, B, V, mask_words);
}

} /* namespace m5 */
} /* namespace sparkles */
