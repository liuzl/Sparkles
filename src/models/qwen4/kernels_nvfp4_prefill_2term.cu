/*
 * Qwen4-35B-A3B SM121 Native 2-Term Residual NVFP4 Prefill Kernels & Launchers.
 *
 * Instantiates `sparkles::sm121::nvfp4_prefill` (OMMA.SF.16864 Early-TMA dense GEMM
 * + PDL-chained grouped MoE prefill) for Qwen4's native `Q4GB10 H2` weight layout
 * (`WeightScaleLayout::Swizzled128x4`, `MoeGateUpLayout::Split`, `SwiGluActivation`),
 * plus zero-bounce fused FP16 / GDN-out-norm-gate 2-term quantizers and BF16 MoE HC reducer.
 */

#include "kernels_nvfp4_prefill_2term.h"
#include "core/sm121_nvfp4_prefill.cuh"

#include <mutex>

namespace qwen4 {

namespace nv4 = sparkles::sm121::nvfp4_prefill;
using namespace sparkles::sm121;

/* Host-side registry mapping internal d_acc_f32/d_acc_f16 scratch pointers (when skip_bf16_cast=true)
 * to their exact (M, band_H, is_f16, inv_prescale) layout so stripped HC reducers (part_t0, st_T) index
 * [num_bands, M, band_H] with zero caller ABI changes in qwen4_engine.cu. */
struct AccF32LayoutEntry {
    const void* ptr          = nullptr;
    uint32_t    M            = 0u;
    uint32_t    band_H       = 0u;
    bool        is_f16       = false;
    float       inv_prescale = 1.0f;
};

static std::mutex        g_acc_f32_layout_mu;
static AccF32LayoutEntry g_acc_f32_layouts[16];
static uint32_t          g_acc_f32_layout_next = 0u;

static inline void register_acc_f32_layout(
    const void* ptr, uint32_t M, uint32_t band_H, bool is_f16 = false, float inv_prescale = 1.0f)
{
    if (!ptr) return;
    std::lock_guard<std::mutex> lk(g_acc_f32_layout_mu);
    for (uint32_t i = 0u; i < 16u; ++i) {
        if (g_acc_f32_layouts[i].ptr == ptr) {
            g_acc_f32_layouts[i].M            = M;
            g_acc_f32_layouts[i].band_H       = band_H;
            g_acc_f32_layouts[i].is_f16       = is_f16;
            g_acc_f32_layouts[i].inv_prescale = inv_prescale;
            return;
        }
    }
    g_acc_f32_layouts[g_acc_f32_layout_next] = {ptr, M, band_H, is_f16, inv_prescale};
    g_acc_f32_layout_next = (g_acc_f32_layout_next + 1u) & 15u;
}

static inline void lookup_acc_f32_layout(
    const void* ptr, uint32_t fallback_M,
    uint32_t& out_M, uint32_t& out_band_H, bool& out_is_f16, float& out_inv_prescale)
{
    if (ptr) {
        std::lock_guard<std::mutex> lk(g_acc_f32_layout_mu);
        for (uint32_t i = 0u; i < 16u; ++i) {
            if (g_acc_f32_layouts[i].ptr == ptr) {
                out_M            = g_acc_f32_layouts[i].M;
                out_band_H       = g_acc_f32_layouts[i].band_H;
                out_is_f16       = g_acc_f32_layouts[i].is_f16;
                out_inv_prescale = g_acc_f32_layouts[i].inv_prescale;
                return;
            }
        }
    }
    out_M            = fallback_M;
    out_band_H       = 0u;
    out_is_f16       = false;
    out_inv_prescale = 1.0f;
}

/* ============================================================================
 * 1. Device Helpers & Fused Quantizers (FP16 / GDN Out-Norm+Gate -> 2-Term NVFP4)
 * ============================================================================ */

static __device__ __forceinline__ uint16_t f32x4_to_e2m1x4(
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

#if !SPARKLES_HAS_L2_CACHE_HINT
static __device__ __forceinline__ void st_cs_u4_local(void* ptr, uint4 v) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}
#endif

static __device__ __forceinline__ void st_cs_f4_local(void* ptr, float4 v) {
    asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};"
                 :: "l"(ptr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}

static __device__ __forceinline__ float moe_hc_fast_sigmoid_tanh(float x) {
    float t;
    asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(x * 0.5f));
    return fmaf(0.5f, t, 0.5f);
}

static __device__ __forceinline__ uint64_t moe_hc_l2_evict_last_policy() {
    unsigned long long pol = 0;
#if SPARKLES_HAS_L2_CACHE_HINT
    asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
#endif
    return (uint64_t)pol;
}

static __device__ __forceinline__ void moe_hc_st_evict_first_256b_u8(void* ptr, uint64_t pol, uint4 lo, uint4 hi) {
#if SPARKLES_HAS_L2_CACHE_HINT
    asm volatile("st.global.L1::no_allocate.L2::cache_hint.v8.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8}, %9;"
                 :: "l"(ptr), "r"(lo.x), "r"(lo.y), "r"(lo.z), "r"(lo.w),
                    "r"(hi.x), "r"(hi.y), "r"(hi.z), "r"(hi.w), "l"(pol) : "memory");
#else
    (void)pol;
    st_cs_u4_local(ptr, lo);
    st_cs_u4_local(reinterpret_cast<uint4*>(ptr) + 1, hi);
#endif
}

static __device__ __forceinline__ void moe_hc_st_evict_first_u4(void* ptr, uint64_t pol, uint4 v) {
#if SPARKLES_HAS_L2_CACHE_HINT
    asm volatile("st.global.L1::no_allocate.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(pol) : "memory");
#else
    (void)pol;
    st_cs_u4_local(ptr, v);
#endif
}

static __device__ __forceinline__ void moe_hc_st_evict_last_u4(void* ptr, uint64_t pol, uint4 v) {
#if SPARKLES_HAS_L2_CACHE_HINT
    asm volatile("st.global.L2::cache_hint.v4.u32 [%0], {%1,%2,%3,%4}, %5;"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(pol) : "memory");
#else
    (void)pol;
    *reinterpret_cast<uint4*>(ptr) = v;
#endif
}

static __device__ __forceinline__ void moe_hc_st_evict_last_u2(void* ptr, uint64_t pol, uint2 v) {
#if SPARKLES_HAS_L2_CACHE_HINT
    asm volatile("st.global.L2::cache_hint.v2.u32 [%0], {%1,%2}, %3;"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "l"(pol) : "memory");
#else
    (void)pol;
    *reinterpret_cast<uint2*>(ptr) = v;
#endif
}

static __device__ __forceinline__ void moe_hc_st_evict_first_u2(void* ptr, uint64_t pol, uint2 v) {
#if SPARKLES_HAS_L2_CACHE_HINT
    asm volatile("st.global.L1::no_allocate.L2::cache_hint.v2.u32 [%0], {%1,%2}, %3;"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "l"(pol) : "memory");
#else
    (void)pol;
    *reinterpret_cast<uint2*>(ptr) = v;
#endif
}

static __device__ __forceinline__ void moe_hc_st_evict_first_u32(void* ptr, uint64_t pol, uint32_t v) {
#if SPARKLES_HAS_L2_CACHE_HINT
    asm volatile("st.global.L1::no_allocate.L2::cache_hint.u32 [%0], %1, %2;"
                 :: "l"(ptr), "r"(v), "l"(pol) : "memory");
#else
    (void)pol;
    *reinterpret_cast<uint32_t*>(ptr) = v;
#endif
}

static __device__ __forceinline__ uint32_t moe_ld_evict_first_u32(const void* ptr, uint64_t pol) {
    uint32_t v;
#if SPARKLES_HAS_L2_CACHE_HINT
    asm volatile("ld.global.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;"
                 : "=r"(v) : "l"(ptr), "l"(pol));
#else
    (void)pol;
    v = __ldg(reinterpret_cast<const uint32_t*>(ptr));
#endif
    return v;
}

static __device__ __forceinline__ uint4 moe_hc_pack_bf16x8(float4 a, float4 b) {
    const __nv_bfloat162_raw a0 = __float22bfloat162_rn(make_float2(a.x, a.y));
    const __nv_bfloat162_raw a1 = __float22bfloat162_rn(make_float2(a.z, a.w));
    const __nv_bfloat162_raw b0 = __float22bfloat162_rn(make_float2(b.x, b.y));
    const __nv_bfloat162_raw b1 = __float22bfloat162_rn(make_float2(b.z, b.w));
    return make_uint4(static_cast<uint32_t>(a0.x) | (static_cast<uint32_t>(a0.y) << 16),
                      static_cast<uint32_t>(a1.x) | (static_cast<uint32_t>(a1.y) << 16),
                      static_cast<uint32_t>(b0.x) | (static_cast<uint32_t>(b0.y) << 16),
                      static_cast<uint32_t>(b1.x) | (static_cast<uint32_t>(b1.y) << 16));
}

/* Single-pass FP16 [M, K] -> 2-term residual NVFP4 (zero FP16->BF16 DRAM bounce for qsa.o_proj). */
template <uint32_t NT>
static __global__ void __launch_bounds__(NT) k_quant_f16_to_nvfp4_2term(
    const __half* __restrict__ X,
    uint8_t* __restrict__ X_q_hi,
    uint8_t* __restrict__ X_q_lo,
    uint4* __restrict__ X_sf_2t_T,
    float* __restrict__ X_scale2,
    uint32_t M,
    uint32_t K)
{
    const uint32_t tok = blockIdx.x;
    if (tok >= M) return;
    const uint32_t tid     = threadIdx.x;
    const uint32_t n_blk16 = K >> 4;
    const uint64_t ef_pol  = l2_evict_first_policy();
    const bool     a32     = ((reinterpret_cast<uintptr_t>(X) & 31u) == 0u);

    static constexpr uint32_t NWARPS = NT >> 5;
    __shared__ float s_wmax[NWARPS];

    const __half* x_row = X + static_cast<size_t>(tok) * K;
    if (n_blk16 <= NT) {
        const bool active = (tid < n_blk16);
        uint4 u0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 u1 = make_uint4(0u, 0u, 0u, 0u);
        float bmax_hi = 0.0f;
        float2 f0 = make_float2(0.0f, 0.0f), f1 = f0, f2 = f0, f3 = f0;
        float2 f4 = f0, f5 = f0, f6 = f0, f7 = f0;
        if (active) {
            const uint4* src = reinterpret_cast<const uint4*>(x_row + static_cast<size_t>(tid) * 16u);
            if (a32) {
                ld_evict_first_256b_u8(src, ef_pol, u0, u1);
            } else {
                u0 = ld_evict_first_u4(src, ef_pol);
                u1 = ld_evict_first_u4(src + 1, ef_pol);
            }
            f0 = __half22float2(*reinterpret_cast<const __half2*>(&u0.x));
            f1 = __half22float2(*reinterpret_cast<const __half2*>(&u0.y));
            f2 = __half22float2(*reinterpret_cast<const __half2*>(&u0.z));
            f3 = __half22float2(*reinterpret_cast<const __half2*>(&u0.w));
            f4 = __half22float2(*reinterpret_cast<const __half2*>(&u1.x));
            f5 = __half22float2(*reinterpret_cast<const __half2*>(&u1.y));
            f6 = __half22float2(*reinterpret_cast<const __half2*>(&u1.z));
            f7 = __half22float2(*reinterpret_cast<const __half2*>(&u1.w));
            bmax_hi = fmaxf(
                fmaxf(fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))),
                      fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y)))),
                fmaxf(fmaxf(fmaxf(fabsf(f4.x), fabsf(f4.y)), fmaxf(fabsf(f5.x), fabsf(f5.y))),
                      fmaxf(fmaxf(fabsf(f6.x), fabsf(f6.y)), fmaxf(fabsf(f7.x), fabsf(f7.y)))));
        }

        const float wmax = warp_max(bmax_hi);
        if ((tid & 31u) == 0u) s_wmax[tid >> 5] = wmax;
        __syncthreads();
        if (((reinterpret_cast<uintptr_t>(x_row) & 127u) == 0u) && (K & 63u) == 0u) {
            const uint32_t row_lines = (K * 2u) >> 7;
            if (tid < row_lines) {
                l2_discard_128b(reinterpret_cast<const uint8_t*>(x_row) + static_cast<size_t>(tid) * 128ull);
            }
        }
        float tok_amax = 0.0f;
        #pragma unroll
        for (uint32_t w = 0u; w < NWARPS; ++w) tok_amax = fmaxf(tok_amax, s_wmax[w]);

        const float x_scale2     = (tok_amax > 0.0f) ? (tok_amax * (1.0f / (448.0f * 6.0f))) : 1.0f;
        const float inv_xs2_div6 = (tok_amax > 0.0f) ? (448.0f * fast_rcp_f32(tok_amax)) : 0.0f;
        if (tid == 0u) X_scale2[tok] = x_scale2;

        uint8_t sf_hi = 0u, sf_lo = 0u;
        if (active) {
            uint2 qh, ql;
            nv4::detail::quant_block16_2term_f32_regs(
                f0.x, f0.y, f1.x, f1.y, f2.x, f2.y, f3.x, f3.y,
                f4.x, f4.y, f5.x, f5.y, f6.x, f6.y, f7.x, f7.y,
                bmax_hi, x_scale2, inv_xs2_div6, qh, ql, sf_hi, sf_lo);
            const size_t q_off = static_cast<size_t>(tok) * (K >> 1) + static_cast<size_t>(tid) * 8u;
            *reinterpret_cast<uint2*>(X_q_hi + q_off) = qh;
            *reinterpret_cast<uint2*>(X_q_lo + q_off) = ql;
        }

        const uint32_t hi_u = static_cast<uint32_t>(sf_hi);
        const uint32_t h01  = hi_u | (__shfl_xor_sync(0xffffffffu, hi_u, 1) << 8);
        const uint32_t h03  = h01  | (__shfl_xor_sync(0xffffffffu, h01,  2) << 16);
        const uint32_t h47  = __shfl_xor_sync(0xffffffffu, h03, 4);
        const uint32_t lo_u = static_cast<uint32_t>(sf_lo);
        const uint32_t l01  = lo_u | (__shfl_xor_sync(0xffffffffu, lo_u, 1) << 8);
        const uint32_t l03  = l01  | (__shfl_xor_sync(0xffffffffu, l01,  2) << 16);
        const uint32_t l47  = __shfl_xor_sync(0xffffffffu, l03, 4);
        if (active && (tid & 7u) == 0u) {
            const uint32_t k128 = tid >> 3;
            X_sf_2t_T[static_cast<size_t>(k128) * M + tok] = make_uint4(h03, h47, l03, l47);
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
            const float bm = fmaxf(
                fmaxf(fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))),
                      fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y)))),
                fmaxf(fmaxf(fmaxf(fabsf(f4.x), fabsf(f4.y)), fmaxf(fabsf(f5.x), fabsf(f5.y))),
                      fmaxf(fmaxf(fabsf(f6.x), fabsf(f6.y)), fmaxf(fabsf(f7.x), fabsf(f7.y)))));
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
            uint8_t sf_hi = 0u, sf_lo = 0u;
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
                const float bmax_hi = fmaxf(
                    fmaxf(fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))),
                          fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y)))),
                    fmaxf(fmaxf(fmaxf(fabsf(f4.x), fabsf(f4.y)), fmaxf(fabsf(f5.x), fabsf(f5.y))),
                          fmaxf(fmaxf(fabsf(f6.x), fabsf(f6.y)), fmaxf(fabsf(f7.x), fabsf(f7.y)))));
                uint2 qh, ql;
                nv4::detail::quant_block16_2term_f32_regs(
                    f0.x, f0.y, f1.x, f1.y, f2.x, f2.y, f3.x, f3.y,
                    f4.x, f4.y, f5.x, f5.y, f6.x, f6.y, f7.x, f7.y,
                    bmax_hi, x_scale2, inv_xs2_div6, qh, ql, sf_hi, sf_lo);
                const size_t q_off = static_cast<size_t>(tok) * (K >> 1) + static_cast<size_t>(b) * 8u;
                *reinterpret_cast<uint2*>(X_q_hi + q_off) = qh;
                *reinterpret_cast<uint2*>(X_q_lo + q_off) = ql;
            }
            const uint32_t hi_u = static_cast<uint32_t>(sf_hi);
            const uint32_t h01  = hi_u | (__shfl_xor_sync(0xffffffffu, hi_u, 1) << 8);
            const uint32_t h03  = h01  | (__shfl_xor_sync(0xffffffffu, h01,  2) << 16);
            const uint32_t h47  = __shfl_xor_sync(0xffffffffu, h03, 4);
            const uint32_t lo_u = static_cast<uint32_t>(sf_lo);
            const uint32_t l01  = lo_u | (__shfl_xor_sync(0xffffffffu, lo_u, 1) << 8);
            const uint32_t l03  = l01  | (__shfl_xor_sync(0xffffffffu, l01,  2) << 16);
            const uint32_t l47  = __shfl_xor_sync(0xffffffffu, l03, 4);
            if (active && (tid & 7u) == 0u) {
                const uint32_t k128 = b >> 3;
                X_sf_2t_T[static_cast<size_t>(k128) * M + tok] = make_uint4(h03, h47, l03, l47);
            }
        }
    }
}

/* Row-wise FP16 -> 1-term NVFP4 activation quantizer (QSA o_proj: d_attn_o [M, 4096] FP16). */
template <uint32_t NT>
static __global__ void __launch_bounds__(NT) k_quant_f16_to_nvfp4_1term(
    const __half* __restrict__ X,
    uint8_t* __restrict__ X_q_hi,
    uint2* __restrict__ X_sf_1t_T,
    float* __restrict__ X_scale2,
    uint32_t M,
    uint32_t K)
{
    static constexpr uint32_t NWARPS = NT >> 5;
    const uint32_t tok = blockIdx.x;
    if (tok >= M) return;
    const uint32_t tid     = threadIdx.x;
    const uint32_t n_blk16 = K >> 4;
    const __half*  x_row   = X + static_cast<size_t>(tok) * K;
    __shared__ float s_wmax[NWARPS];

    if (n_blk16 <= NT) {
        const bool active = (tid < n_blk16);
        float2 f0{}, f1{}, f2{}, f3{}, f4{}, f5{}, f6{}, f7{};
        float bmax_hi = 0.0f;
        if (active) {
            const uint4* src = reinterpret_cast<const uint4*>(x_row + static_cast<size_t>(tid) * 16u);
            const uint4 u0 = src[0], u1 = src[1];
            f0 = __half22float2(*reinterpret_cast<const __half2*>(&u0.x));
            f1 = __half22float2(*reinterpret_cast<const __half2*>(&u0.y));
            f2 = __half22float2(*reinterpret_cast<const __half2*>(&u0.z));
            f3 = __half22float2(*reinterpret_cast<const __half2*>(&u0.w));
            f4 = __half22float2(*reinterpret_cast<const __half2*>(&u1.x));
            f5 = __half22float2(*reinterpret_cast<const __half2*>(&u1.y));
            f6 = __half22float2(*reinterpret_cast<const __half2*>(&u1.z));
            f7 = __half22float2(*reinterpret_cast<const __half2*>(&u1.w));
            bmax_hi = fmaxf(
                fmaxf(fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))),
                      fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y)))),
                fmaxf(fmaxf(fmaxf(fabsf(f4.x), fabsf(f4.y)), fmaxf(fabsf(f5.x), fabsf(f5.y))),
                      fmaxf(fmaxf(fabsf(f6.x), fabsf(f6.y)), fmaxf(fabsf(f7.x), fabsf(f7.y)))));
        }
        const float wmax = warp_max(bmax_hi);
        if ((tid & 31u) == 0u) s_wmax[tid >> 5] = wmax;
        __syncthreads();
        if (((reinterpret_cast<uintptr_t>(x_row) & 127u) == 0u) && (K & 63u) == 0u) {
            const uint32_t row_lines = (K * 2u) >> 7;
            if (tid < row_lines) {
                l2_discard_128b(reinterpret_cast<const uint8_t*>(x_row) + static_cast<size_t>(tid) * 128ull);
            }
        }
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
                f0.x, f0.y, f1.x, f1.y, f2.x, f2.y, f3.x, f3.y,
                f4.x, f4.y, f5.x, f5.y, f6.x, f6.y, f7.x, f7.y,
                bmax_hi, x_scale2, inv_xs2_div6, qh, sf_hi);
            const size_t q_off = static_cast<size_t>(tok) * (K >> 1) + static_cast<size_t>(tid) * 8u;
            *reinterpret_cast<uint2*>(X_q_hi + q_off) = qh;
        }

        const uint32_t hi_u = static_cast<uint32_t>(sf_hi);
        const uint32_t h01  = hi_u | (__shfl_xor_sync(0xffffffffu, hi_u, 1) << 8);
        const uint32_t h03  = h01  | (__shfl_xor_sync(0xffffffffu, h01,  2) << 16);
        const uint32_t h47  = __shfl_xor_sync(0xffffffffu, h03, 4);
        if (active && (tid & 7u) == 0u) {
            const uint32_t k128 = tid >> 3;
            X_sf_1t_T[static_cast<size_t>(k128) * M + tok] = make_uint2(h03, h47);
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
            const float bm = fmaxf(
                fmaxf(fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))),
                      fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y)))),
                fmaxf(fmaxf(fmaxf(fabsf(f4.x), fabsf(f4.y)), fmaxf(fabsf(f5.x), fabsf(f5.y))),
                      fmaxf(fmaxf(fabsf(f6.x), fabsf(f6.y)), fmaxf(fabsf(f7.x), fabsf(f7.y)))));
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
                const float bmax_hi = fmaxf(
                    fmaxf(fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y))),
                          fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y)))),
                    fmaxf(fmaxf(fmaxf(fabsf(f4.x), fabsf(f4.y)), fmaxf(fabsf(f5.x), fabsf(f5.y))),
                          fmaxf(fmaxf(fabsf(f6.x), fabsf(f6.y)), fmaxf(fabsf(f7.x), fabsf(f7.y)))));
                uint2 qh;
                nv4::detail::quant_block16_1term_f32_regs(
                    f0.x, f0.y, f1.x, f1.y, f2.x, f2.y, f3.x, f3.y,
                    f4.x, f4.y, f5.x, f5.y, f6.x, f6.y, f7.x, f7.y,
                    bmax_hi, x_scale2, inv_xs2_div6, qh, sf_hi);
                const size_t q_off = static_cast<size_t>(tok) * (K >> 1) + static_cast<size_t>(b) * 8u;
                *reinterpret_cast<uint2*>(X_q_hi + q_off) = qh;
            }
            const uint32_t hi_u = static_cast<uint32_t>(sf_hi);
            const uint32_t h01  = hi_u | (__shfl_xor_sync(0xffffffffu, hi_u, 1) << 8);
            const uint32_t h03  = h01  | (__shfl_xor_sync(0xffffffffu, h01,  2) << 16);
            const uint32_t h47  = __shfl_xor_sync(0xffffffffu, h03, 4);
            if (active && (tid & 7u) == 0u) {
                const uint32_t k128 = b >> 3;
                X_sf_1t_T[static_cast<size_t>(k128) * M + tok] = make_uint2(h03, h47);
            }
        }
    }
}

/* Fused 1-pass GDN Out-RMSNorm + Z-Gate + 2-Term NVFP4 Quantizer (Hv=32, Dl=128 -> K=4096).
 * Sprint 42B: 4 CTAs/SM (__launch_bounds__(256, 4), REG<=64, STACK:0 LOCAL:0), drops redundant
 * l2_discard_128b on read-only z_raw (keeps L2 discard on dirty lin_o_strip), coalesced STG.128
 * on X_q_hi/lo, and adaptive evict_last (M_total<=4096) vs normal store (M_total>4096).
 * 100.000% bit-exact (0 bit_diff vs baseline, 0.0000 NLL drift). */
template <bool Z_IS_BF16, bool O_IS_F16, bool IS_STRIP, bool USE_EL = true>
static __global__ void __launch_bounds__(256, 4) k_gdn_out_norm_gate_quant_nvfp4_2term(
    uint8_t* __restrict__ X_q_hi,
    uint8_t* __restrict__ X_q_lo,
    uint4* __restrict__ X_sf_2t_T,
    float* __restrict__ X_scale2,
    const void* __restrict__ lin_o,
    const void* __restrict__ z_raw,
    const float* __restrict__ z_wscales,
    const float* __restrict__ z_xscales,
    const float* __restrict__ norm_w,
    uint32_t dst_t0,
    uint32_t st_T,
    uint32_t M_total,
    float eps)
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
    const uint64_t el_pol = USE_EL ? moe_hc_l2_evict_last_policy() : 0ull;

    float4 v[4];
    float mx = 0.0f;
    #pragma unroll
    for (uint32_t hi = 0u; hi < 4u; ++hi) {
        const uint32_t h      = warp * 4u + hi;
        const uint64_t off4_o = (static_cast<uint64_t>(IS_STRIP ? lt : gt) * 32u + h) * 32ull + lane;
        const uint64_t off4_z = (static_cast<uint64_t>(gt) * 32u + h) * 32ull + lane;
        float4 ov;
        if constexpr (O_IS_F16) {
            const uint2 ob = ld_evict_first_u2(reinterpret_cast<const uint2*>(lin_o) + off4_o, ef_pol);
            const float2 a = __half22float2(*reinterpret_cast<const __half2*>(&ob.x));
            const float2 b = __half22float2(*reinterpret_cast<const __half2*>(&ob.y));
            ov = make_float4(a.x, a.y, b.x, b.y);
        } else {
            const uint4 ou = ld_evict_first_u4(reinterpret_cast<const uint4*>(lin_o) + off4_o, ef_pol);
            ov = make_float4(__uint_as_float(ou.x), __uint_as_float(ou.y), __uint_as_float(ou.z), __uint_as_float(ou.w));
        }
        /* Issue z_raw load BEFORE warp_sum + rsqrtf so DRAM latency overlaps reduction! */
        float4 zv;
        if constexpr (Z_IS_BF16) {
            const uint2 zb = ld_evict_first_u2(reinterpret_cast<const uint2*>(z_raw) + off4_z, ef_pol);
            zv = make_float4(bf16x2_lo_f32(zb.x), bf16x2_hi_f32(zb.x), bf16x2_lo_f32(zb.y), bf16x2_hi_f32(zb.y));
        } else {
            const uint4 zu = ld_evict_first_u4(reinterpret_cast<const uint4*>(z_raw) + off4_z, ef_pol);
            zv = make_float4(__uint_as_float(zu.x), __uint_as_float(zu.y), __uint_as_float(zu.z), __uint_as_float(zu.w));
        }
        const float ss = warp_sum(fmaf(ov.x, ov.x, fmaf(ov.y, ov.y, fmaf(ov.z, ov.z, ov.w * ov.w))));
        const float r  = rsqrtf(ss * (1.0f / 128.0f) + eps);
        if (z_wscales != nullptr) {
            const float4 ws = __ldg(reinterpret_cast<const float4*>(z_wscales) + static_cast<uint64_t>(h) * 32ull + lane);
            zv = make_float4(zv.x * ws.x * zxs, zv.y * ws.y * zxs, zv.z * ws.z * zxs, zv.w * ws.w * zxs);
        }
        v[hi] = make_float4(
            ov.x * r * nw.x * fast_sigmoid_f32(zv.x),
            ov.y * r * nw.y * fast_sigmoid_f32(zv.y),
            ov.z * r * nw.z * fast_sigmoid_f32(zv.z),
            ov.w * r * nw.w * fast_sigmoid_f32(zv.w));
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v[hi].x), fabsf(v[hi].y)), fmaxf(fabsf(v[hi].z), fabsf(v[hi].w))));
    }

    const float wmax = warp_max(mx);
    __shared__ float s_wmax[8];
    if (lane == 0u) s_wmax[warp] = wmax;
    __syncthreads();

    /* Discard ONLY dirty lin_o_strip (prevents DRAM writeback); skip useless discard on read-only z_raw! */
    if constexpr (O_IS_F16) {
        if (tid < 64u && (reinterpret_cast<uintptr_t>(lin_o) & 127u) == 0u) {
            const uint64_t o_tok = static_cast<uint64_t>(IS_STRIP ? lt : gt);
            l2_discard_128b(reinterpret_cast<const uint8_t*>(lin_o) + o_tok * 8192ull + static_cast<uint64_t>(tid) * 128ull);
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
        const uint32_t h = warp * 4u + hi; /* Exact k128 slab index (0..31)! */
        float bmax_hi = fmaxf(fmaxf(fabsf(v[hi].x), fabsf(v[hi].y)), fmaxf(fabsf(v[hi].z), fabsf(v[hi].w)));
        bmax_hi = fmaxf(bmax_hi, __shfl_xor_sync(0xffffffffu, bmax_hi, 1));
        bmax_hi = fmaxf(bmax_hi, __shfl_xor_sync(0xffffffffu, bmax_hi, 2));

        uint8_t  sf_hi = 0u, sf_lo = 0u;
        uint16_t qh16  = 0u, ql16  = 0u;
        float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
        if (bmax_hi > 0.0f) {
            sf_hi = nv4::detail::f32_to_ue4m3_fast(bmax_hi * inv_xs2_div6);
            if (sf_hi == 0u) sf_hi = 1u;
            const float eff_s = e4m3_to_f32(sf_hi) * x_scale2;
            const float inv_s = fast_rcp_f32(eff_s);
            qh16 = f32x4_to_e2m1x4(v[hi].x * inv_s, v[hi].y * inv_s, v[hi].z * inv_s, v[hi].w * inv_s);

            uint32_t d0, d1, d2, d3;
            e2m1x8_to_bf16x2x4_sm121(static_cast<uint32_t>(qh16), d0, d1, d2, d3);
            r0 = fmaf(-bf16x2_lo_f32(d0), eff_s, v[hi].x);
            r1 = fmaf(-bf16x2_hi_f32(d0), eff_s, v[hi].y);
            r2 = fmaf(-bf16x2_lo_f32(d1), eff_s, v[hi].z);
            r3 = fmaf(-bf16x2_hi_f32(d1), eff_s, v[hi].w);
        }
        float bmax_lo = fmaxf(fmaxf(fabsf(r0), fabsf(r1)), fmaxf(fabsf(r2), fabsf(r3)));
        bmax_lo = fmaxf(bmax_lo, __shfl_xor_sync(0xffffffffu, bmax_lo, 1));
        bmax_lo = fmaxf(bmax_lo, __shfl_xor_sync(0xffffffffu, bmax_lo, 2));
        if (bmax_hi > 0.0f && bmax_lo > 0.0f) {
            sf_lo = nv4::detail::f32_to_ue4m3_fast(bmax_lo * inv_xs2_div6);
            if (sf_lo > 0u) {
                const float eff_sl = e4m3_to_f32(sf_lo) * x_scale2;
                const float inv_sl = fast_rcp_f32(eff_sl);
                ql16 = f32x4_to_e2m1x4(r0 * inv_sl, r1 * inv_sl, r2 * inv_sl, r3 * inv_sl);
            }
        }

        const uint32_t qh32    = static_cast<uint32_t>(qh16) | (__shfl_xor_sync(0xffffffffu, static_cast<uint32_t>(qh16), 1) << 16);
        const uint32_t ql32    = static_cast<uint32_t>(ql16) | (__shfl_xor_sync(0xffffffffu, static_cast<uint32_t>(ql16), 1) << 16);
        const uint32_t qh32_hi = __shfl_xor_sync(0xffffffffu, qh32, 2);
        const uint32_t ql32_hi = __shfl_xor_sync(0xffffffffu, ql32, 2);
        const uint32_t qh32_2  = __shfl_xor_sync(0xffffffffu, qh32, 4);
        const uint32_t qh32_3  = __shfl_xor_sync(0xffffffffu, qh32_hi, 4);
        const uint32_t ql32_2  = __shfl_xor_sync(0xffffffffu, ql32, 4);
        const uint32_t ql32_3  = __shfl_xor_sync(0xffffffffu, ql32_hi, 4);
        if ((lane & 7u) == 0u) {
            const size_t q_off = row_q_base + static_cast<size_t>(h) * 64u + static_cast<size_t>(lane >> 3) * 16u;
            if constexpr (USE_EL) {
                moe_hc_st_evict_last_u4(X_q_hi + q_off, el_pol, make_uint4(qh32, qh32_hi, qh32_2, qh32_3));
                moe_hc_st_evict_last_u4(X_q_lo + q_off, el_pol, make_uint4(ql32, ql32_hi, ql32_2, ql32_3));
            } else {
                *reinterpret_cast<uint4*>(X_q_hi + q_off) = make_uint4(qh32, qh32_hi, qh32_2, qh32_3);
                *reinterpret_cast<uint4*>(X_q_lo + q_off) = make_uint4(ql32, ql32_hi, ql32_2, ql32_3);
            }
        }

        const uint32_t hi_u = static_cast<uint32_t>(sf_hi);
        const uint32_t h01  = hi_u | (__shfl_xor_sync(0xffffffffu, hi_u,  4) << 8);
        const uint32_t h03  = h01  | (__shfl_xor_sync(0xffffffffu, h01,   8) << 16);
        const uint32_t h47  = __shfl_xor_sync(0xffffffffu, h03, 16);
        const uint32_t lo_u = static_cast<uint32_t>(sf_lo);
        const uint32_t l01  = lo_u | (__shfl_xor_sync(0xffffffffu, lo_u,  4) << 8);
        const uint32_t l03  = l01  | (__shfl_xor_sync(0xffffffffu, l01,   8) << 16);
        const uint32_t l47  = __shfl_xor_sync(0xffffffffu, l03, 16);
        if (lane == 0u) {
            X_sf_2t_T[static_cast<size_t>(h) * M_total + gt] = make_uint4(h03, h47, l03, l47);
        }
    }
}

/* ============================================================================
 * 2. Fused BF16 Routed-MoE Output + Shared Expert + HC Combine (+ Next Attn-HC)
 * ============================================================================ */

/* MOE_FMT: 0 = BF16 row-major, 1 = FP32 (row-major or band-major), 2 = Prescaled FP16 (row-major or band-major) */
template <int SH_MODE, bool R_BF16, int MOE_FMT = 0>
static __global__ void __launch_bounds__(512, 2) k_moe_bf16_reduce_hc_norm_quant_inject_prefill(
    void* __restrict__ R,
    uint8_t* __restrict__ x_fp8,
    float* __restrict__ x_scales,
    float* __restrict__ inj_buf,
    const void* __restrict__ moe_out,
    const void* __restrict__ sh_out,
    const float* __restrict__ sh_gate_logit,
    const float* __restrict__ next_gamma,
    const __nv_bfloat16* __restrict__ next_inj_w,
    uint32_t T,
    uint32_t Tp,
    float eps,
    const float* __restrict__ sh_w_scales,
    const float* __restrict__ sh_x_scales,
    uint32_t part_t0,
    uint32_t moe_M,
    uint32_t moe_band_H,
    bool moe_disc_l2,
    float moe_inv_prescale = 1.0f)
{
    const uint32_t t = blockIdx.x;
    if (t >= Tp) return;
    const uint32_t tid = threadIdx.x;
    uint32_t* xfp8_4 = reinterpret_cast<uint32_t*>(x_fp8 + static_cast<uint64_t>(t) * 8192ull);

    if (t >= T) {
        for (uint32_t i = tid; i < 2048u; i += 512u) xfp8_4[i] = 0u;
        if (tid == 0u) x_scales[t] = 1.0f;
        return;
    }

    __shared__ float4 s_moe[4][129];
    __shared__ float  s_ss[4][4];
    __shared__ float  s_mx[16];
    __shared__ float  s_inj[4][16];

    const uint32_t s    = tid >> 7;
    const uint32_t ltid = tid & 127u;
    const uint32_t sw   = ltid >> 5;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint64_t r_base = (static_cast<uint64_t>(t) * 4u + s) * 2048ull;
    const uint32_t col16  = ltid * 16u;

    const uint64_t ef_pol = l2_evict_first_policy();
    const uint64_t el_pol = moe_hc_l2_evict_last_policy();

    /* Overlap 64 MiB R_bf16 256-bit load BEFORE __syncthreads() in parallel with moe_out + sh_out! */
    uint4 r_p0{}, r_p1{};
    if constexpr (R_BF16) {
        ld_evict_first_256b_u8(reinterpret_cast<const __nv_bfloat16*>(R) + r_base + col16, ef_pol, r_p0, r_p1);
    }

    const uint32_t band_f4_shift = (moe_band_H > 0u && ((moe_band_H & (moe_band_H - 1u)) == 0u))
                                       ? static_cast<uint32_t>(__ffs(static_cast<int>(moe_band_H >> 2)) - 1)
                                       : 0u;
    {
        float m0, m1, m2, m3;
        if constexpr (MOE_FMT == 1) {
            (void)moe_inv_prescale;
            const uint64_t m_tok = static_cast<uint64_t>(part_t0 + t);
            uint64_t idx_f4 = m_tok * 512ull + tid;
            if (moe_band_H > 0u) {
                const uint32_t band_f4  = moe_band_H >> 2;
                const uint32_t band     = (band_f4_shift > 0u) ? (tid >> band_f4_shift) : (tid / band_f4);
                const uint32_t local_f4 = (band_f4_shift > 0u) ? (tid & (band_f4 - 1u)) : (tid - band * band_f4);
                idx_f4 = (static_cast<uint64_t>(band) * static_cast<uint64_t>(moe_M) + m_tok) *
                             static_cast<uint64_t>(band_f4) +
                         static_cast<uint64_t>(local_f4);
            }
            const uint4 mf = ld_evict_first_u4(reinterpret_cast<const uint4*>(moe_out) + idx_f4, ef_pol);
            m0 = __uint_as_float(mf.x);
            m1 = __uint_as_float(mf.y);
            m2 = __uint_as_float(mf.z);
            m3 = __uint_as_float(mf.w);
        } else if constexpr (MOE_FMT == 2) {
            const uint64_t m_tok = static_cast<uint64_t>(part_t0 + t);
            uint64_t idx_h4 = m_tok * 512ull + tid;
            if (moe_band_H > 0u) {
                const uint32_t band_f4  = moe_band_H >> 2;
                const uint32_t band     = (band_f4_shift > 0u) ? (tid >> band_f4_shift) : (tid / band_f4);
                const uint32_t local_f4 = (band_f4_shift > 0u) ? (tid & (band_f4 - 1u)) : (tid - band * band_f4);
                idx_h4 = (static_cast<uint64_t>(band) * static_cast<uint64_t>(moe_M) + m_tok) *
                             static_cast<uint64_t>(band_f4) +
                         static_cast<uint64_t>(local_f4);
            }
            const uint2 mh = ld_evict_first_u2(reinterpret_cast<const uint2*>(moe_out) + idx_h4, ef_pol);
            const float2 ha = __half22float2(*reinterpret_cast<const __half2*>(&mh.x));
            const float2 hb = __half22float2(*reinterpret_cast<const __half2*>(&mh.y));
            m0 = ha.x * moe_inv_prescale;
            m1 = ha.y * moe_inv_prescale;
            m2 = hb.x * moe_inv_prescale;
            m3 = hb.y * moe_inv_prescale;
        } else {
            (void)moe_M;
            (void)moe_band_H;
            (void)moe_inv_prescale;
            const uint2 mb = ld_evict_first_u2(
                reinterpret_cast<const uint2*>(moe_out) + static_cast<uint64_t>(part_t0 + t) * 512ull + tid, ef_pol);
            m0 = bf16x2_lo_f32(mb.x);
            m1 = bf16x2_hi_f32(mb.x);
            m2 = bf16x2_lo_f32(mb.y);
            m3 = bf16x2_hi_f32(mb.y);
        }

        const float sh_g = moe_hc_fast_sigmoid_tanh(sh_gate_logit[t]);
        if constexpr (SH_MODE == 0) {
            const uint4 u = ld_evict_first_u4(reinterpret_cast<const uint4*>(sh_out) + static_cast<uint64_t>(t) * 512ull + tid, ef_pol);
            const float4 shv = make_float4(__uint_as_float(u.x), __uint_as_float(u.y), __uint_as_float(u.z), __uint_as_float(u.w));
            s_moe[tid & 3u][tid >> 2] = make_float4(fmaf(sh_g, shv.x, m0), fmaf(sh_g, shv.y, m1),
                                                    fmaf(sh_g, shv.z, m2), fmaf(sh_g, shv.w, m3));
        } else {
            const float sh_comb = sh_g * (sh_x_scales ? sh_x_scales[t] : 1.0f);
            const float4 ws = sh_w_scales ? __ldg(reinterpret_cast<const float4*>(sh_w_scales) + tid) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
            float4 shv;
            if constexpr (SH_MODE == 1) {
                const uint2 b = ld_evict_first_u2(reinterpret_cast<const uint2*>(sh_out) + static_cast<uint64_t>(t) * 512ull + tid, ef_pol);
                shv = make_float4(bf16x2_lo_f32(b.x), bf16x2_hi_f32(b.x), bf16x2_lo_f32(b.y), bf16x2_hi_f32(b.y));
            } else {
                const uint4 u = ld_evict_first_u4(reinterpret_cast<const uint4*>(sh_out) + static_cast<uint64_t>(t) * 512ull + tid, ef_pol);
                shv = make_float4(__uint_as_float(u.x), __uint_as_float(u.y), __uint_as_float(u.z), __uint_as_float(u.w));
            }
            s_moe[tid & 3u][tid >> 2] = make_float4(fmaf(sh_comb * ws.x, shv.x, m0), fmaf(sh_comb * ws.y, shv.y, m1),
                                                    fmaf(sh_comb * ws.z, shv.z, m2), fmaf(sh_comb * ws.w, shv.w, m3));
        }
    }
    const float w_inj = 2.0f * moe_hc_fast_sigmoid_tanh(inj_buf[static_cast<uint64_t>(t) * 4u + s] * 0.25f);
    __syncthreads();

    /* Discard CTA-private dead scratch moe_out (8 KiB F32 = 64 lines or 4 KiB F16/BF16 = 32 lines) and sh_out. */
    if constexpr (MOE_FMT == 1) {
        if (moe_disc_l2 && tid < 64u && (reinterpret_cast<uintptr_t>(moe_out) & 127u) == 0u) {
            const uint64_t m_tok = static_cast<uint64_t>(part_t0 + t);
            uint64_t byte_off = m_tok * 8192ull + static_cast<uint64_t>(tid) * 128ull;
            if (moe_band_H > 0u) {
                const uint32_t band_lines = moe_band_H >> 5;
                const uint32_t d_band     = (band_f4_shift >= 3u) ? (tid >> (band_f4_shift - 3u)) : (tid / band_lines);
                const uint32_t d_line     = (band_f4_shift >= 3u) ? (tid & (band_lines - 1u)) : (tid - d_band * band_lines);
                byte_off = (static_cast<uint64_t>(d_band) * static_cast<uint64_t>(moe_M) + m_tok) *
                               (static_cast<uint64_t>(moe_band_H) << 2) +
                           static_cast<uint64_t>(d_line) * 128ull;
            }
            l2_discard_128b(reinterpret_cast<const uint8_t*>(moe_out) + byte_off);
        }
    } else if constexpr (MOE_FMT == 2) {
        if (moe_disc_l2 && tid < 32u && (reinterpret_cast<uintptr_t>(moe_out) & 127u) == 0u) {
            const uint64_t m_tok = static_cast<uint64_t>(part_t0 + t);
            uint64_t byte_off = m_tok * 4096ull + static_cast<uint64_t>(tid) * 128ull;
            if (moe_band_H > 0u) {
                const uint32_t band_lines = moe_band_H >> 6;
                const uint32_t d_band     = (band_f4_shift >= 4u) ? (tid >> (band_f4_shift - 4u)) : (tid / band_lines);
                const uint32_t d_line     = (band_f4_shift >= 4u) ? (tid & (band_lines - 1u)) : (tid - d_band * band_lines);
                byte_off = (static_cast<uint64_t>(d_band) * static_cast<uint64_t>(moe_M) + m_tok) *
                               (static_cast<uint64_t>(moe_band_H) << 1) +
                           static_cast<uint64_t>(d_line) * 128ull;
            }
            l2_discard_128b(reinterpret_cast<const uint8_t*>(moe_out) + byte_off);
        }
    } else {
        if (moe_disc_l2 && tid < 32u && (reinterpret_cast<uintptr_t>(moe_out) & 127u) == 0u) {
            l2_discard_128b(reinterpret_cast<const uint8_t*>(moe_out) + static_cast<uint64_t>(part_t0 + t) * 4096ull + static_cast<uint64_t>(tid) * 128ull);
        }
    }
    if constexpr (SH_MODE == 1) {
        if (moe_disc_l2 && tid < 32u && (reinterpret_cast<uintptr_t>(sh_out) & 127u) == 0u) {
            l2_discard_128b(reinterpret_cast<const uint8_t*>(sh_out) + static_cast<uint64_t>(t) * 4096ull + static_cast<uint64_t>(tid) * 128ull);
        }
    } else {
        if (moe_disc_l2 && tid < 64u && (reinterpret_cast<uintptr_t>(sh_out) & 127u) == 0u) {
            l2_discard_128b(reinterpret_cast<const uint8_t*>(sh_out) + static_cast<uint64_t>(t) * 8192ull + static_cast<uint64_t>(tid) * 128ull);
        }
    }

    const float4* g4 = reinterpret_cast<const float4*>(next_gamma + static_cast<uint64_t>(s) * 2048ull + col16);
    const float4 b0 = s_moe[0][ltid];
    const float4 b1 = s_moe[1][ltid];
    const float4 b2 = s_moe[2][ltid];
    const float4 b3 = s_moe[3][ltid];

    float4 v0, v1, v2, v3;
    if constexpr (R_BF16) {
        v0 = make_float4(fmaf(w_inj, b0.x, bf16x2_lo_f32(r_p0.x)), fmaf(w_inj, b0.y, bf16x2_hi_f32(r_p0.x)),
                         fmaf(w_inj, b0.z, bf16x2_lo_f32(r_p0.y)), fmaf(w_inj, b0.w, bf16x2_hi_f32(r_p0.y)));
        v1 = make_float4(fmaf(w_inj, b1.x, bf16x2_lo_f32(r_p0.z)), fmaf(w_inj, b1.y, bf16x2_hi_f32(r_p0.z)),
                         fmaf(w_inj, b1.z, bf16x2_lo_f32(r_p0.w)), fmaf(w_inj, b1.w, bf16x2_hi_f32(r_p0.w)));
        v2 = make_float4(fmaf(w_inj, b2.x, bf16x2_lo_f32(r_p1.x)), fmaf(w_inj, b2.y, bf16x2_hi_f32(r_p1.x)),
                         fmaf(w_inj, b2.z, bf16x2_lo_f32(r_p1.y)), fmaf(w_inj, b2.w, bf16x2_hi_f32(r_p1.y)));
        v3 = make_float4(fmaf(w_inj, b3.x, bf16x2_lo_f32(r_p1.z)), fmaf(w_inj, b3.y, bf16x2_hi_f32(r_p1.z)),
                         fmaf(w_inj, b3.z, bf16x2_lo_f32(r_p1.w)), fmaf(w_inj, b3.w, bf16x2_hi_f32(r_p1.w)));
        moe_hc_st_evict_first_256b_u8(reinterpret_cast<__nv_bfloat16*>(R) + r_base + col16, ef_pol,
                                      moe_hc_pack_bf16x8(v0, v1), moe_hc_pack_bf16x8(v2, v3));
    } else {
        const float* Rf = reinterpret_cast<const float*>(R) + r_base + col16;
        uint4 u0, u1, u2, u3;
        ld_evict_first_256b_u8(Rf + 0u, ef_pol, u0, u1);
        ld_evict_first_256b_u8(Rf + 8u, ef_pol, u2, u3);
        v0 = make_float4(fmaf(w_inj, b0.x, __uint_as_float(u0.x)), fmaf(w_inj, b0.y, __uint_as_float(u0.y)),
                         fmaf(w_inj, b0.z, __uint_as_float(u0.z)), fmaf(w_inj, b0.w, __uint_as_float(u0.w)));
        v1 = make_float4(fmaf(w_inj, b1.x, __uint_as_float(u1.x)), fmaf(w_inj, b1.y, __uint_as_float(u1.y)),
                         fmaf(w_inj, b1.z, __uint_as_float(u1.z)), fmaf(w_inj, b1.w, __uint_as_float(u1.w)));
        v2 = make_float4(fmaf(w_inj, b2.x, __uint_as_float(u2.x)), fmaf(w_inj, b2.y, __uint_as_float(u2.y)),
                         fmaf(w_inj, b2.z, __uint_as_float(u2.z)), fmaf(w_inj, b2.w, __uint_as_float(u2.w)));
        v3 = make_float4(fmaf(w_inj, b3.x, __uint_as_float(u3.x)), fmaf(w_inj, b3.y, __uint_as_float(u3.y)),
                         fmaf(w_inj, b3.z, __uint_as_float(u3.z)), fmaf(w_inj, b3.w, __uint_as_float(u3.w)));
        float4* R4 = reinterpret_cast<float4*>(reinterpret_cast<float*>(R) + r_base + col16);
        st_cs_f4_local(R4 + 0u, v0);
        st_cs_f4_local(R4 + 1u, v1);
        st_cs_f4_local(R4 + 2u, v2);
        st_cs_f4_local(R4 + 3u, v3);
    }

    float ss = fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v0.z, v0.z, v0.w * v0.w)));
    ss = fmaf(v1.x, v1.x, fmaf(v1.y, v1.y, fmaf(v1.z, v1.z, fmaf(v1.w, v1.w, ss))));
    ss = fmaf(v2.x, v2.x, fmaf(v2.y, v2.y, fmaf(v2.z, v2.z, fmaf(v2.w, v2.w, ss))));
    ss = fmaf(v3.x, v3.x, fmaf(v3.y, v3.y, fmaf(v3.z, v3.z, fmaf(v3.w, v3.w, ss))));
    ss = warp_sum(ss);
    if (lane == 0u) s_ss[s][sw] = ss;
    __syncthreads();

    const float inv = rsqrtf((s_ss[s][0] + s_ss[s][1] + s_ss[s][2] + s_ss[s][3]) * (1.0f / 2048.0f) + eps);
    const float4 g0 = __ldg(g4 + 0u);
    const float4 g1 = __ldg(g4 + 1u);
    const float4 g2 = __ldg(g4 + 2u);
    const float4 g3 = __ldg(g4 + 3u);
    v0 = make_float4(v0.x * inv * g0.x, v0.y * inv * g0.y, v0.z * inv * g0.z, v0.w * inv * g0.w);
    v1 = make_float4(v1.x * inv * g1.x, v1.y * inv * g1.y, v1.z * inv * g1.z, v1.w * inv * g1.w);
    v2 = make_float4(v2.x * inv * g2.x, v2.y * inv * g2.y, v2.z * inv * g2.z, v2.w * inv * g2.w);
    v3 = make_float4(v3.x * inv * g3.x, v3.y * inv * g3.y, v3.z * inv * g3.z, v3.w * inv * g3.w);

    float mx = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
    mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
    mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v2.x), fabsf(v2.y)), fmaxf(fabsf(v2.z), fabsf(v2.w))));
    mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v3.x), fabsf(v3.y)), fmaxf(fabsf(v3.z), fabsf(v3.w))));
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
    if (lane == 0u) s_mx[warp] = mx;

    if (next_inj_w && inj_buf) {
        const uint32_t k16_base = s * 2048u + col16;
        #pragma unroll
        for (uint32_t r = 0u; r < 4u; ++r) {
            const uint4* wp = reinterpret_cast<const uint4*>(next_inj_w + static_cast<uint64_t>(r) * 8192ull + k16_base);
            const uint4 w0 = __ldg(wp + 0u);
            const uint4 w1 = __ldg(wp + 1u);
            float d = bf16_oct_dot(w0, v0, v1) + bf16_oct_dot(w1, v2, v3);
            d = warp_sum(d);
            if (lane == 0u) s_inj[r][warp] = d;
        }
    }
    __syncthreads();

    if (next_inj_w && inj_buf && tid < 4u) {
        float sum = 0.0f;
        #pragma unroll
        for (uint32_t w = 0u; w < 16u; ++w) sum += s_inj[tid][w];
        inj_buf[static_cast<uint64_t>(t) * 4u + tid] = sum;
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
    moe_hc_st_evict_last_u4(reinterpret_cast<uint4*>(x_fp8 + static_cast<uint64_t>(t) * 8192ull) + (s * 128u + ltid), el_pol, make_uint4(q0, q1, q2, q3));
}

template <int SH_MODE, bool R_BF16, int MOE_FMT = 0>
static __global__ void __launch_bounds__(256) k_moe_bf16_reduce_hc_simple(
    void* __restrict__ R,
    const void* __restrict__ moe_out,
    const void* __restrict__ sh_out,
    const float* __restrict__ sh_gate_logit,
    const float* __restrict__ inj_logits,
    uint32_t E,
    uint32_t hc,
    float inv_hc,
    const float* __restrict__ sh_w_scales,
    const float* __restrict__ sh_x_scales,
    uint32_t part_t0,
    uint32_t moe_M,
    uint32_t moe_band_H,
    bool moe_disc_l2,
    float moe_inv_prescale = 1.0f)
{
    const uint32_t d4 = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t t  = blockIdx.y;
    const uint32_t E4 = E >> 2;
    if (d4 >= E4) return;

    float v0, v1, v2, v3;
    if constexpr (MOE_FMT == 1) {
        (void)moe_inv_prescale;
        const uint64_t ef_pol = l2_evict_first_policy();
        const uint64_t m_tok  = static_cast<uint64_t>(part_t0 + t);
        uint64_t idx_f4 = m_tok * E4 + d4;
        if (moe_band_H > 0u) {
            const uint32_t band_f4  = moe_band_H >> 2;
            const uint32_t band     = d4 / band_f4;
            const uint32_t local_f4 = d4 - band * band_f4;
            idx_f4 = (static_cast<uint64_t>(band) * static_cast<uint64_t>(moe_M) + m_tok) *
                         static_cast<uint64_t>(band_f4) +
                     static_cast<uint64_t>(local_f4);
        }
        const uint4 mf = ld_evict_first_u4(reinterpret_cast<const uint4*>(moe_out) + idx_f4, ef_pol);
        v0 = __uint_as_float(mf.x);
        v1 = __uint_as_float(mf.y);
        v2 = __uint_as_float(mf.z);
        v3 = __uint_as_float(mf.w);
        if (moe_disc_l2 && (E & 31u) == 0u && (reinterpret_cast<uintptr_t>(moe_out) & 127u) == 0u) {
            __syncwarp(__activemask());
            if ((d4 & 7u) == 0u && (d4 + 8u <= E4)) {
                l2_discard_128b(reinterpret_cast<const uint8_t*>(moe_out) + idx_f4 * 16ull);
            }
        }
    } else if constexpr (MOE_FMT == 2) {
        const uint64_t ef_pol = l2_evict_first_policy();
        const uint64_t m_tok  = static_cast<uint64_t>(part_t0 + t);
        uint64_t idx_h4 = m_tok * E4 + d4;
        if (moe_band_H > 0u) {
            const uint32_t band_f4  = moe_band_H >> 2;
            const uint32_t band     = d4 / band_f4;
            const uint32_t local_f4 = d4 - band * band_f4;
            idx_h4 = (static_cast<uint64_t>(band) * static_cast<uint64_t>(moe_M) + m_tok) *
                         static_cast<uint64_t>(band_f4) +
                     static_cast<uint64_t>(local_f4);
        }
        const uint2 mh = ld_evict_first_u2(reinterpret_cast<const uint2*>(moe_out) + idx_h4, ef_pol);
        const float2 ha = __half22float2(*reinterpret_cast<const __half2*>(&mh.x));
        const float2 hb = __half22float2(*reinterpret_cast<const __half2*>(&mh.y));
        v0 = ha.x * moe_inv_prescale;
        v1 = ha.y * moe_inv_prescale;
        v2 = hb.x * moe_inv_prescale;
        v3 = hb.y * moe_inv_prescale;
        if (moe_disc_l2 && (E & 63u) == 0u && (reinterpret_cast<uintptr_t>(moe_out) & 127u) == 0u) {
            __syncwarp(__activemask());
            if ((d4 & 15u) == 0u && (d4 + 16u <= E4)) {
                l2_discard_128b(reinterpret_cast<const uint8_t*>(moe_out) + idx_h4 * 8ull);
            }
        }
    } else {
        (void)moe_M;
        (void)moe_band_H;
        (void)moe_disc_l2;
        (void)moe_inv_prescale;
        const uint2 mb = reinterpret_cast<const uint2*>(moe_out)[static_cast<uint64_t>(part_t0 + t) * E4 + d4];
        v0 = bf16x2_lo_f32(mb.x);
        v1 = bf16x2_hi_f32(mb.x);
        v2 = bf16x2_lo_f32(mb.y);
        v3 = bf16x2_hi_f32(mb.y);
    }

    const uint64_t ef_pol_sh = l2_evict_first_policy();
    const float sh_g = fast_sigmoid_f32(sh_gate_logit[t]);
    const uint64_t sh_idx = static_cast<uint64_t>(t) * E4 + d4;
    if constexpr (SH_MODE == 0) {
        const uint4 u = ld_evict_first_u4(reinterpret_cast<const uint4*>(sh_out) + sh_idx, ef_pol_sh);
        const float4 shv = make_float4(__uint_as_float(u.x), __uint_as_float(u.y), __uint_as_float(u.z), __uint_as_float(u.w));
        v0 = fmaf(sh_g, shv.x, v0); v1 = fmaf(sh_g, shv.y, v1);
        v2 = fmaf(sh_g, shv.z, v2); v3 = fmaf(sh_g, shv.w, v3);
    } else {
        const float sh_comb = sh_g * (sh_x_scales ? sh_x_scales[t] : 1.0f);
        const float4 ws = sh_w_scales ? __ldg(reinterpret_cast<const float4*>(sh_w_scales) + d4) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
        float4 shv;
        if constexpr (SH_MODE == 1) {
            const uint2 b = ld_evict_first_u2(reinterpret_cast<const uint2*>(sh_out) + sh_idx, ef_pol_sh);
            shv = make_float4(bf16x2_lo_f32(b.x), bf16x2_hi_f32(b.x), bf16x2_lo_f32(b.y), bf16x2_hi_f32(b.y));
        } else {
            const uint4 u = ld_evict_first_u4(reinterpret_cast<const uint4*>(sh_out) + sh_idx, ef_pol_sh);
            shv = make_float4(__uint_as_float(u.x), __uint_as_float(u.y), __uint_as_float(u.z), __uint_as_float(u.w));
        }
        v0 = fmaf(sh_comb * ws.x, shv.x, v0); v1 = fmaf(sh_comb * ws.y, shv.y, v1);
        v2 = fmaf(sh_comb * ws.z, shv.z, v2); v3 = fmaf(sh_comb * ws.w, shv.w, v3);
    }
    if (moe_disc_l2 && (E & 63u) == 0u && (reinterpret_cast<uintptr_t>(sh_out) & 127u) == 0u) {
        __syncwarp(__activemask());
        if constexpr (SH_MODE == 1) {
            if ((d4 & 15u) == 0u && (d4 + 16u <= E4)) {
                l2_discard_128b(reinterpret_cast<const uint8_t*>(sh_out) + sh_idx * 8ull);
            }
        } else {
            if ((d4 & 7u) == 0u && (d4 + 8u <= E4)) {
                l2_discard_128b(reinterpret_cast<const uint8_t*>(sh_out) + sh_idx * 16ull);
            }
        }
    }

    for (uint32_t s = 0u; s < hc; ++s) {
        const float w_inj = 2.0f * fast_sigmoid_f32(inj_logits[static_cast<uint64_t>(t) * hc + s] * inv_hc);
        if constexpr (R_BF16) {
            uint2* dst = reinterpret_cast<uint2*>(R) + (static_cast<uint64_t>(t) * hc + s) * E4 + d4;
            const uint2 p = *dst;
            const float4 nv = make_float4(
                fmaf(w_inj, v0, bf16x2_lo_f32(p.x)), fmaf(w_inj, v1, bf16x2_hi_f32(p.x)),
                fmaf(w_inj, v2, bf16x2_lo_f32(p.y)), fmaf(w_inj, v3, bf16x2_hi_f32(p.y)));
            const __nv_bfloat162_raw a = __float22bfloat162_rn(make_float2(nv.x, nv.y));
            const __nv_bfloat162_raw b = __float22bfloat162_rn(make_float2(nv.z, nv.w));
            *dst = make_uint2(static_cast<uint32_t>(a.x) | (static_cast<uint32_t>(a.y) << 16),
                              static_cast<uint32_t>(b.x) | (static_cast<uint32_t>(b.y) << 16));
        } else {
            const uint64_t r_off4 = (static_cast<uint64_t>(t) * hc + s) * E4 + d4;
            const uint4 cur_u = ld_evict_first_u4(reinterpret_cast<const uint4*>(R) + r_off4, ef_pol_sh);
            const float4 cur = make_float4(__uint_as_float(cur_u.x), __uint_as_float(cur_u.y),
                                           __uint_as_float(cur_u.z), __uint_as_float(cur_u.w));
            st_cs_f4_local(reinterpret_cast<float4*>(R) + r_off4,
                           make_float4(fmaf(w_inj, v0, cur.x), fmaf(w_inj, v1, cur.y),
                                       fmaf(w_inj, v2, cur.z), fmaf(w_inj, v3, cur.w)));
        }
    }
}

/* Sprint 40A: Zero-barrier 256-bit streaming reducer for E=2048, hc=4 (L0 FP32 R & L39 BF16 R).
 *   - R_BF16=false (L0): 256 threads x 8 FP32/thread = 256-bit LDG.256 + STG.256 on R & moe_out.
 *   - R_BF16=true (L39): 128 threads x 16 BF16/thread = 256-bit LDG.256 + STG.256 on R & sh_out!
 *   - Zero __syncthreads(), zero SMEM, L2::evict_first on R + L2 discard on dead moe_out/sh_out.
 *   - 100% bit-exact vs k_moe_bf16_reduce_hc_simple. */
template <int SH_MODE, int MOE_FMT = 0>
static __global__ void __launch_bounds__(256, 2) k_moe_bf16_reduce_hc_simple_e2048_f32_vec8(
    void* __restrict__ R,
    const void* __restrict__ moe_out,
    const void* __restrict__ sh_out,
    const float* __restrict__ sh_gate_logit,
    const float* __restrict__ inj_logits,
    const float* __restrict__ sh_w_scales,
    const float* __restrict__ sh_x_scales,
    uint32_t part_t0,
    uint32_t moe_M,
    uint32_t moe_band_H,
    bool moe_disc_l2,
    float moe_inv_prescale = 1.0f)
{
    const uint32_t t   = blockIdx.x;
    const uint32_t tid = threadIdx.x; /* 0..255 -> 8 consecutive cols [tid*8 .. tid*8+7] */
    const uint64_t ef_pol = l2_evict_first_policy();

    float4 va, vb;
    if constexpr (MOE_FMT == 1) {
        (void)moe_inv_prescale;
        const uint64_t m_tok = static_cast<uint64_t>(part_t0 + t);
        uint64_t idx_f8 = m_tok * 256ull + tid;
        if (moe_band_H > 0u) {
            const uint32_t band_f8  = moe_band_H >> 3;
            const uint32_t band     = tid / band_f8;
            const uint32_t local_f8 = tid - band * band_f8;
            idx_f8 = (static_cast<uint64_t>(band) * static_cast<uint64_t>(moe_M) + m_tok) *
                         static_cast<uint64_t>(band_f8) +
                     static_cast<uint64_t>(local_f8);
        }
        uint4 m0, m1;
        ld_evict_first_256b_u8(reinterpret_cast<const float*>(moe_out) + idx_f8 * 8ull, ef_pol, m0, m1);
        va = make_float4(__uint_as_float(m0.x), __uint_as_float(m0.y), __uint_as_float(m0.z), __uint_as_float(m0.w));
        vb = make_float4(__uint_as_float(m1.x), __uint_as_float(m1.y), __uint_as_float(m1.z), __uint_as_float(m1.w));
        if (moe_disc_l2 && (reinterpret_cast<uintptr_t>(moe_out) & 127u) == 0u) {
            __syncwarp(0xffffffffu);
            if ((tid & 3u) == 0u) l2_discard_128b(reinterpret_cast<const uint8_t*>(moe_out) + idx_f8 * 32ull);
        }
    } else if constexpr (MOE_FMT == 2) {
        const uint64_t m_tok = static_cast<uint64_t>(part_t0 + t);
        uint64_t idx_h8 = m_tok * 256ull + tid;
        if (moe_band_H > 0u) {
            const uint32_t band_f8  = moe_band_H >> 3;
            const uint32_t band     = tid / band_f8;
            const uint32_t local_f8 = tid - band * band_f8;
            idx_h8 = (static_cast<uint64_t>(band) * static_cast<uint64_t>(moe_M) + m_tok) *
                         static_cast<uint64_t>(band_f8) +
                     static_cast<uint64_t>(local_f8);
        }
        const uint4 mh = ld_evict_first_u4(reinterpret_cast<const uint4*>(moe_out) + idx_h8, ef_pol);
        const float2 h0 = __half22float2(*reinterpret_cast<const __half2*>(&mh.x));
        const float2 h1 = __half22float2(*reinterpret_cast<const __half2*>(&mh.y));
        const float2 h2 = __half22float2(*reinterpret_cast<const __half2*>(&mh.z));
        const float2 h3 = __half22float2(*reinterpret_cast<const __half2*>(&mh.w));
        va = make_float4(h0.x * moe_inv_prescale, h0.y * moe_inv_prescale, h1.x * moe_inv_prescale, h1.y * moe_inv_prescale);
        vb = make_float4(h2.x * moe_inv_prescale, h2.y * moe_inv_prescale, h3.x * moe_inv_prescale, h3.y * moe_inv_prescale);
        if (moe_disc_l2 && (reinterpret_cast<uintptr_t>(moe_out) & 127u) == 0u) {
            __syncwarp(0xffffffffu);
            if ((tid & 7u) == 0u) l2_discard_128b(reinterpret_cast<const uint8_t*>(moe_out) + idx_h8 * 16ull);
        }
    } else {
        (void)moe_M; (void)moe_band_H; (void)moe_inv_prescale;
        const uint64_t idx_b8 = static_cast<uint64_t>(part_t0 + t) * 256ull + tid;
        const uint4 mb = ld_evict_first_u4(reinterpret_cast<const uint4*>(moe_out) + idx_b8, ef_pol);
        va = make_float4(bf16x2_lo_f32(mb.x), bf16x2_hi_f32(mb.x), bf16x2_lo_f32(mb.y), bf16x2_hi_f32(mb.y));
        vb = make_float4(bf16x2_lo_f32(mb.z), bf16x2_hi_f32(mb.z), bf16x2_lo_f32(mb.w), bf16x2_hi_f32(mb.w));
        if (moe_disc_l2 && (reinterpret_cast<uintptr_t>(moe_out) & 127u) == 0u) {
            __syncwarp(0xffffffffu);
            if ((tid & 7u) == 0u) l2_discard_128b(reinterpret_cast<const uint8_t*>(moe_out) + idx_b8 * 16ull);
        }
    }

    const float    sh_g    = fast_sigmoid_f32(__ldg(&sh_gate_logit[t]));
    const float    sh_comb = (SH_MODE == 0) ? sh_g : (sh_g * (sh_x_scales ? __ldg(&sh_x_scales[t]) : 1.0f));
    const uint64_t sh_idx8 = static_cast<uint64_t>(t) * 256ull + tid;
    if constexpr (SH_MODE == 0) {
        uint4 s0, s1;
        ld_evict_first_256b_u8(reinterpret_cast<const float*>(sh_out) + sh_idx8 * 8ull, ef_pol, s0, s1);
        va = make_float4(fmaf(sh_comb, __uint_as_float(s0.x), va.x), fmaf(sh_comb, __uint_as_float(s0.y), va.y),
                         fmaf(sh_comb, __uint_as_float(s0.z), va.z), fmaf(sh_comb, __uint_as_float(s0.w), va.w));
        vb = make_float4(fmaf(sh_comb, __uint_as_float(s1.x), vb.x), fmaf(sh_comb, __uint_as_float(s1.y), vb.y),
                         fmaf(sh_comb, __uint_as_float(s1.z), vb.z), fmaf(sh_comb, __uint_as_float(s1.w), vb.w));
    } else {
        const float4 wsa = sh_w_scales ? __ldg(reinterpret_cast<const float4*>(sh_w_scales) + tid * 2u)      : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
        const float4 wsb = sh_w_scales ? __ldg(reinterpret_cast<const float4*>(sh_w_scales) + tid * 2u + 1u) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
        float4 sha, shb;
        if constexpr (SH_MODE == 1) {
            const uint4 b = ld_evict_first_u4(reinterpret_cast<const uint4*>(sh_out) + sh_idx8, ef_pol);
            sha = make_float4(bf16x2_lo_f32(b.x), bf16x2_hi_f32(b.x), bf16x2_lo_f32(b.y), bf16x2_hi_f32(b.y));
            shb = make_float4(bf16x2_lo_f32(b.z), bf16x2_hi_f32(b.z), bf16x2_lo_f32(b.w), bf16x2_hi_f32(b.w));
        } else {
            uint4 u0, u1;
            ld_evict_first_256b_u8(reinterpret_cast<const float*>(sh_out) + sh_idx8 * 8ull, ef_pol, u0, u1);
            sha = make_float4(__uint_as_float(u0.x), __uint_as_float(u0.y), __uint_as_float(u0.z), __uint_as_float(u0.w));
            shb = make_float4(__uint_as_float(u1.x), __uint_as_float(u1.y), __uint_as_float(u1.z), __uint_as_float(u1.w));
        }
        va = make_float4(fmaf(sh_comb * wsa.x, sha.x, va.x), fmaf(sh_comb * wsa.y, sha.y, va.y),
                         fmaf(sh_comb * wsa.z, sha.z, va.z), fmaf(sh_comb * wsa.w, sha.w, va.w));
        vb = make_float4(fmaf(sh_comb * wsb.x, shb.x, vb.x), fmaf(sh_comb * wsb.y, shb.y, vb.y),
                         fmaf(sh_comb * wsb.z, shb.z, vb.z), fmaf(sh_comb * wsb.w, shb.w, vb.w));
    }
    if (moe_disc_l2 && (reinterpret_cast<uintptr_t>(sh_out) & 127u) == 0u) {
        __syncwarp(0xffffffffu);
        if constexpr (SH_MODE == 1) {
            if ((tid & 7u) == 0u) l2_discard_128b(reinterpret_cast<const uint8_t*>(sh_out) + sh_idx8 * 16ull);
        } else {
            if ((tid & 3u) == 0u) l2_discard_128b(reinterpret_cast<const uint8_t*>(sh_out) + sh_idx8 * 32ull);
        }
    }

    const float4 il = __ldg(reinterpret_cast<const float4*>(inj_logits) + t);
    const float  wi[4] = {
        2.0f * fast_sigmoid_f32(il.x * 0.25f), 2.0f * fast_sigmoid_f32(il.y * 0.25f),
        2.0f * fast_sigmoid_f32(il.z * 0.25f), 2.0f * fast_sigmoid_f32(il.w * 0.25f),
    };
    #pragma unroll
    for (uint32_t s = 0u; s < 4u; ++s) {
        const float w_inj = wi[s];
        float* dst = reinterpret_cast<float*>(R) + ((static_cast<uint64_t>(t) * 4ull + s) * 256ull + tid) * 8ull;
        uint4 c0, c1;
        ld_evict_first_256b_u8(dst, ef_pol, c0, c1);
        const uint4 o0 = make_uint4(
            __float_as_uint(fmaf(w_inj, va.x, __uint_as_float(c0.x))),
            __float_as_uint(fmaf(w_inj, va.y, __uint_as_float(c0.y))),
            __float_as_uint(fmaf(w_inj, va.z, __uint_as_float(c0.z))),
            __float_as_uint(fmaf(w_inj, va.w, __uint_as_float(c0.w))));
        const uint4 o1 = make_uint4(
            __float_as_uint(fmaf(w_inj, vb.x, __uint_as_float(c1.x))),
            __float_as_uint(fmaf(w_inj, vb.y, __uint_as_float(c1.y))),
            __float_as_uint(fmaf(w_inj, vb.z, __uint_as_float(c1.z))),
            __float_as_uint(fmaf(w_inj, vb.w, __uint_as_float(c1.w))));
        moe_hc_st_evict_first_256b_u8(dst, ef_pol, o0, o1);
    }
}

/* ============================================================================
 * 3. Public Host Launch Wrappers
 * ============================================================================ */

size_t nvfp4_2term_moe_scratch_bytes(uint32_t M, uint32_t top_k, uint32_t E, uint32_t H, uint32_t I) {
    return nv4::moe_prefill_scratch_bytes(M, top_k, E, H, I);
}

size_t nvfp4_2term_dense_wsf_T_bytes(uint32_t N, uint32_t K) {
    if (N == 0u || K == 0u || (K & 127u) != 0u) return 0u;
    return nv4::align_up_256(static_cast<size_t>(K >> 7) * static_cast<size_t>(N) * sizeof(uint2));
}

bool launch_nvfp4_2term_transpose_wsf_swizzled(
    const uint8_t* d_w_block_scales,
    uint2*         d_w_sf_T,
    uint32_t       N,
    uint32_t       K,
    cudaStream_t   stream)
{
    return nv4::transpose_nvfp4_wsf<nv4::WeightScaleLayout::Swizzled128x4>(
        d_w_block_scales, d_w_sf_T, N, K, stream) == cudaSuccess;
}

static inline nv4::QuantizedAct2TermView to_core_act(const Nvfp4Act2TermView& v) {
    nv4::QuantizedAct2TermView out{};
    out.x_q_hi     = v.x_q_hi;
    out.x_q_lo     = v.x_q_lo;
    out.x_sf_2t_T  = v.x_sf_2t_T;
    out.x_sf_2t_rm = nullptr;
    out.x_scale2   = v.x_scale2;
    out.M          = v.M;
    out.K          = v.K;
    return out;
}

bool launch_quant_bf16_to_nvfp4_2term(
    const __nv_bfloat16*    d_X,
    const Nvfp4Act2TermView& dst,
    cudaStream_t            stream)
{
    return nv4::quantize_bf16_to_nvfp4_2term(d_X, to_core_act(dst), stream, false, 0u) == cudaSuccess;
}

bool launch_quant_f16_to_nvfp4_2term(
    const __half*           d_X,
    const Nvfp4Act2TermView& dst,
    cudaStream_t            stream)
{
    if (!d_X || !dst.x_q_hi || !dst.x_q_lo || !dst.x_sf_2t_T || !dst.x_scale2 ||
        dst.M == 0u || dst.K == 0u || (dst.K & 127u) != 0u) {
        return false;
    }
    const uint32_t n_blk16 = dst.K >> 4;
    if (n_blk16 <= 128u) {
        k_quant_f16_to_nvfp4_2term<128u><<<dst.M, 128u, 0, stream>>>(
            d_X, dst.x_q_hi, dst.x_q_lo, dst.x_sf_2t_T, dst.x_scale2, dst.M, dst.K);
    } else if (n_blk16 <= 192u) {
        k_quant_f16_to_nvfp4_2term<192u><<<dst.M, 192u, 0, stream>>>(
            d_X, dst.x_q_hi, dst.x_q_lo, dst.x_sf_2t_T, dst.x_scale2, dst.M, dst.K);
    } else if (n_blk16 <= 256u) {
        k_quant_f16_to_nvfp4_2term<256u><<<dst.M, 256u, 0, stream>>>(
            d_X, dst.x_q_hi, dst.x_q_lo, dst.x_sf_2t_T, dst.x_scale2, dst.M, dst.K);
    } else {
        k_quant_f16_to_nvfp4_2term<256u><<<dst.M, 256u, 0, stream>>>(
            d_X, dst.x_q_hi, dst.x_q_lo, dst.x_sf_2t_T, dst.x_scale2, dst.M, dst.K);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool launch_gdn_out_norm_gate_quant_nvfp4_2term_strip(
    bool                    z_is_bf16,
    const Nvfp4Act2TermView& dst,
    const __half*           lin_o_strip,
    const void*             z_raw,
    const float*            z_w_scales,
    const float*            z_x_scales,
    const float*            norm_w,
    uint32_t                dst_t0,
    uint32_t                st_T,
    float                   eps,
    cudaStream_t            stream)
{
    if (st_T == 0u) return true;
    if (!dst.x_q_hi || !dst.x_q_lo || !dst.x_sf_2t_T || !dst.x_scale2 || dst.K != 4096u || dst.M == 0u) {
        return false;
    }
    const bool use_el = (dst.M <= 4096u);
    if (z_is_bf16) {
        if (use_el) {
            k_gdn_out_norm_gate_quant_nvfp4_2term<true, true, true, true><<<st_T, 256u, 0, stream>>>(
                dst.x_q_hi, dst.x_q_lo, dst.x_sf_2t_T, dst.x_scale2,
                lin_o_strip, z_raw, z_w_scales, z_x_scales, norm_w, dst_t0, st_T, dst.M, eps);
        } else {
            k_gdn_out_norm_gate_quant_nvfp4_2term<true, true, true, false><<<st_T, 256u, 0, stream>>>(
                dst.x_q_hi, dst.x_q_lo, dst.x_sf_2t_T, dst.x_scale2,
                lin_o_strip, z_raw, z_w_scales, z_x_scales, norm_w, dst_t0, st_T, dst.M, eps);
        }
    } else {
        k_gdn_out_norm_gate_quant_nvfp4_2term<false, true, true, true><<<st_T, 256u, 0, stream>>>(
            dst.x_q_hi, dst.x_q_lo, dst.x_sf_2t_T, dst.x_scale2,
            lin_o_strip, z_raw, z_w_scales, z_x_scales, norm_w, dst_t0, st_T, dst.M, eps);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool launch_gdn_out_norm_gate_quant_nvfp4_2term(
    bool                    z_is_bf16,
    bool                    o_is_f16,
    const Nvfp4Act2TermView& dst,
    const void*             lin_o,
    const void*             z_raw,
    const float*            z_w_scales,
    const float*            z_x_scales,
    const float*            norm_w,
    uint32_t                T,
    float                   eps,
    cudaStream_t            stream)
{
    if (T == 0u) return true;
    if (!dst.x_q_hi || !dst.x_q_lo || !dst.x_sf_2t_T || !dst.x_scale2 || dst.K != 4096u || dst.M < T) {
        return false;
    }
    if (z_is_bf16 && o_is_f16) {
        k_gdn_out_norm_gate_quant_nvfp4_2term<true, true, false><<<T, 256u, 0, stream>>>(
            dst.x_q_hi, dst.x_q_lo, dst.x_sf_2t_T, dst.x_scale2,
            lin_o, z_raw, z_w_scales, z_x_scales, norm_w, 0u, T, dst.M, eps);
    } else if (z_is_bf16 && !o_is_f16) {
        k_gdn_out_norm_gate_quant_nvfp4_2term<true, false, false><<<T, 256u, 0, stream>>>(
            dst.x_q_hi, dst.x_q_lo, dst.x_sf_2t_T, dst.x_scale2,
            lin_o, z_raw, z_w_scales, z_x_scales, norm_w, 0u, T, dst.M, eps);
    } else if (!z_is_bf16 && o_is_f16) {
        k_gdn_out_norm_gate_quant_nvfp4_2term<false, true, false><<<T, 256u, 0, stream>>>(
            dst.x_q_hi, dst.x_q_lo, dst.x_sf_2t_T, dst.x_scale2,
            lin_o, z_raw, z_w_scales, z_x_scales, norm_w, 0u, T, dst.M, eps);
    } else {
        k_gdn_out_norm_gate_quant_nvfp4_2term<false, false, false><<<T, 256u, 0, stream>>>(
            dst.x_q_hi, dst.x_q_lo, dst.x_sf_2t_T, dst.x_scale2,
            lin_o, z_raw, z_w_scales, z_x_scales, norm_w, 0u, T, dst.M, eps);
    }
    return cudaGetLastError() == cudaSuccess;
}

static inline bool dense_2t_stcs_env() {
    static const bool val = []() -> bool {
        const char* v = std::getenv("SPARKLES_S34C_DENSE_2T_STCS");
        if (!v || v[0] == '\0') return true;
        return std::strcmp(v, "0") != 0 && std::strcmp(v, "false") != 0 &&
               std::strcmp(v, "FALSE") != 0 && std::strcmp(v, "off") != 0;
    }();
    return val;
}

static inline int dense_2t_16w_env() {
    static const int val = []() -> int {
        const char* v = std::getenv("SPARKLES_S35A_DENSE_2T_16W");
        if (!v || v[0] == '\0') return 0; /* 0=AUTO (W4_WSTAT @ 8K N=2048, K16W @ 4K N=2048, CORE else); -1=CORE; 1..4=override */
        char* end = nullptr;
        const long p = std::strtol(v, &end, 10);
        if (end == v) return 0;
        return static_cast<int>(p);
    }();
    return val;
}

static constexpr uint32_t kQwen4Dense2t16wSmemBytes   = 49408u; /* 2-stage BN=128 TMA (49,152 B) + mbar -> 2 CTAs/SM (98.8 KiB <= 99 KiB)! */
static constexpr uint32_t kQwen4Dense2tBn256SmemBytes = 68352u; /* 2-stage BN=256 TMA (65,536 B) / epilogue (68,096 B) -> 1 CTA/SM! */

template <bool W_STAT>
static __device__ __forceinline__ void dense_2t_cta_swizzle(
    uint32_t N, uint32_t& bn_idx, uint32_t& bm_idx)
{
    const uint32_t n_tiles = gridDim.x;
    const uint32_t m_tiles = gridDim.y;
    const uint32_t flat    = blockIdx.y * n_tiles + blockIdx.x;
    if constexpr (W_STAT) {
        /* Keep entire N=2048 W (4 MiB) resident in 1 sweep (grp_n=16 -> 1x W + 1x X DRAM!); larger N uses grp_n=8. */
        const uint32_t grp_n         = (N <= 2048u) ? 16u : ((N >= 12288u) ? 4u : 8u);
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

static __device__ __forceinline__ uint2 dense_2t_ld_ro_u2(const uint2* ptr) {
    uint2 v;
    asm volatile("ld.global.nc.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(ptr));
    return v;
}

static __device__ __forceinline__ uint4 dense_2t_ld_ro_u4(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
}

/* Sprint 35A / 40A: 16-Warp/SM (256 threads x 2 CTAs/SM, REG <= 128, STACK:0 LOCAL:0)
 * Early-TMA Dense 2-Term Residual NVFP4 OMMA.SF.16864 GEMM with direction-aware W_STAT L2 policy
 * (W_STAT = N < 2*M because X_hi+X_lo is 2x bytes/elem vs W!), ks0/ks1 scale-prefetch overlap,
 * and true 256-bit STG.256 L2::evict_first epilogue. 100% bit-exact zero-NLL math. */
template <bool ST_EF, bool W_STAT>
static __global__ void __launch_bounds__(256, 2) k_qwen4_dense_nvfp4_2term_16w(
    const __grid_constant__ CUtensorMap tmapW,
    const __grid_constant__ CUtensorMap tmapXh,
    const __grid_constant__ CUtensorMap tmapXl,
    const uint2* __restrict__ W_sf_T,
    const uint4* __restrict__ X_sf_2t_T,
    const float* __restrict__ X_scale2,
    __nv_bfloat16* __restrict__ Y_bf16,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    float alpha_scale,
    uint32_t pdl_flags,
    const uint8_t* __restrict__ X_qh_disc,
    const uint8_t* __restrict__ X_ql_disc,
    uint32_t* __restrict__ d_bm_done,
    uint32_t allow_h1)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    constexpr uint32_t kWBytes  = 8192u;
    constexpr uint32_t kXBytes  = 16384u;
    constexpr uint32_t kTxBytes = 24576u;

    uint32_t bn_idx, bm_idx;
    dense_2t_cta_swizzle<W_STAT>(N, bn_idx, bm_idx);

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
                alignas(128) uint4 s_xh[2][128][4]; /* 16,384 B */
                alignas(128) uint4 s_xl[2][128][4]; /* 16,384 B */
                alignas(128) uint4 s_w[2][128][4];  /* 16,384 B */
            } p;
            struct {
                alignas(128) __nv_bfloat16 s_out[128][136]; /* 34,816 B */
                alignas(16)  float         s_xs2[128];      /*    512 B */
            } e;
        } u;
        uint64_t mb[2];
        uint64_t mb_early;
        uint32_t s_is_last;
    };
    static_assert(sizeof(Sm) <= kQwen4Dense2t16wSmemBytes, "Dense 2T 16w SMEM exceeds 2-CTA/SM budget");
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
        nv4::detail::mbar_init(&sm.mb_early, 1u);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();

    /* Overlap k=0 weight TMA load with upstream quantizer tail via dedicated mb_early. */
    if (n_k128 > 0u && tid == 0u) {
        nv4::detail::mbar_expect_tx(&sm.mb_early, kWBytes);
        if (use_h1) {
            nv4::detail::tma_load_2d_hint(&sm.u.p.s_w[0][0][0], &tmapW, &sm.mb_early, 0, static_cast<int32_t>(bn0), h_w);
        } else {
            nv4::detail::tma_load_2d(&sm.u.p.s_w[0][0][0], &tmapW, &sm.mb_early, 0, static_cast<int32_t>(bn0));
        }
    }

    nv4::detail::pdl_wait_flags(pdl_flags);

    auto issue = [&](uint32_t st, uint32_t k128) {
        if (tid == 0u) {
            nv4::detail::mbar_expect_tx(&sm.mb[st], kTxBytes);
            const int32_t kc = static_cast<int32_t>(k128 << 6);
            if (use_h1) {
                nv4::detail::tma_load_2d_hint(&sm.u.p.s_xh[st][0][0], &tmapXh, &sm.mb[st], kc, static_cast<int32_t>(bm0), h_x);
                nv4::detail::tma_load_2d_hint(&sm.u.p.s_xl[st][0][0], &tmapXl, &sm.mb[st], kc, static_cast<int32_t>(bm0), h_x);
                nv4::detail::tma_load_2d_hint(&sm.u.p.s_w[st][0][0],  &tmapW,  &sm.mb[st], kc, static_cast<int32_t>(bn0), h_w);
            } else {
                nv4::detail::tma_load_2d(&sm.u.p.s_xh[st][0][0], &tmapXh, &sm.mb[st], kc, static_cast<int32_t>(bm0));
                nv4::detail::tma_load_2d(&sm.u.p.s_xl[st][0][0], &tmapXl, &sm.mb[st], kc, static_cast<int32_t>(bm0));
                nv4::detail::tma_load_2d(&sm.u.p.s_w[st][0][0],  &tmapW,  &sm.mb[st], kc, static_cast<int32_t>(bn0));
            }
        }
    };

    if (n_k128 > 0u && tid == 0u) {
        nv4::detail::mbar_expect_tx(&sm.mb[0], kXBytes);
        if (use_h1) {
            nv4::detail::tma_load_2d_hint(&sm.u.p.s_xh[0][0][0], &tmapXh, &sm.mb[0], 0, static_cast<int32_t>(bm0), h_x);
            nv4::detail::tma_load_2d_hint(&sm.u.p.s_xl[0][0][0], &tmapXl, &sm.mb[0], 0, static_cast<int32_t>(bm0), h_x);
        } else {
            nv4::detail::tma_load_2d(&sm.u.p.s_xh[0][0][0], &tmapXh, &sm.mb[0], 0, static_cast<int32_t>(bm0));
            nv4::detail::tma_load_2d(&sm.u.p.s_xl[0][0][0], &tmapXl, &sm.mb[0], 0, static_cast<int32_t>(bm0));
        }
    }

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
        if constexpr (!W_STAT) return use_h1 ? ld_evict_first_u2(p, h_ef) : dense_2t_ld_ro_u2(p);
        else                   return dense_2t_ld_ro_u2(p);
    };
    auto ld_xsf = [&](const uint4* p) -> uint4 {
        if constexpr (W_STAT)  return use_h1 ? ld_evict_first_u4(p, h_ef) : dense_2t_ld_ro_u4(p);
        else                   return dense_2t_ld_ro_u4(p);
    };

    uint2 sfa0 = (n_k128 > 0u && vt && r0 < N)       ? ld_wsf(&W_sf_T[r0])       : make_uint2(0u, 0u);
    uint2 sfa1 = (n_k128 > 0u && vt && r0 + 16u < N) ? ld_wsf(&W_sf_T[r0 + 16u]) : make_uint2(0u, 0u);
    uint2 sfa2 = (n_k128 > 0u && vt && r0 + 32u < N) ? ld_wsf(&W_sf_T[r0 + 32u]) : make_uint2(0u, 0u);
    uint2 sfa3 = (n_k128 > 0u && vt && r0 + 48u < N) ? ld_wsf(&W_sf_T[r0 + 48u]) : make_uint2(0u, 0u);
    uint4 sfb0 = (n_k128 > 0u && t0 < M)             ? ld_xsf(&X_sf_2t_T[t0])    : make_uint4(0u, 0u, 0u, 0u);

    uint32_t ph_mask = 0u;
    for (uint32_t k128 = 0u; k128 < n_k128; ++k128) {
        const uint32_t st  = k128 & 1u;
        const uint32_t st1 = st ^ 1u;
        if (k128 + 1u < n_k128) issue(st1, k128 + 1u);
        if (k128 == 0u) nv4::detail::mbar_wait(&sm.mb_early, 0u);
        nv4::detail::mbar_wait(&sm.mb[st], (ph_mask >> st) & 1u);
        ph_mask ^= (1u << st);

        uint32_t a0[4], a1[4], a2[4], a3[4];
        uint32_t bh0 = 0u, bh1 = 0u, bh2 = 0u, bh3 = 0u;
        uint32_t bl0 = 0u, bl1 = 0u, bl2 = 0u, bl3 = 0u;
        const uint32_t c4w = 2u + ldm_w_c4_off;
        const uint32_t c4x = 2u + ldm_c4_half;

        if (wm_active) {
            const uint32_t sfa_x[4] = {sfa0.x, sfa1.x, sfa2.x, sfa3.x};
            const uint32_t sfb_x    = sfb0.x;
            const uint32_t sfb_z    = sfb0.z;
            nv4::detail::ldmatrix_x4(a0[0], a1[0], a2[0], a3[0], &sm.u.p.s_w[st][ldm_w_row0 +  0u][nv4::detail::swiz_w64_u4(ldm_w_row0 +  0u, ldm_w_c4_off)]);
            nv4::detail::ldmatrix_x4(a0[1], a1[1], a2[1], a3[1], &sm.u.p.s_w[st][ldm_w_row0 + 16u][nv4::detail::swiz_w64_u4(ldm_w_row0 + 16u, ldm_w_c4_off)]);
            nv4::detail::ldmatrix_x4(bh0, bh1, bh2, bh3,         &sm.u.p.s_xh[st][x0 +  0u][nv4::detail::swiz_w64_u4(x0 +  0u, ldm_c4_half)]);
            nv4::detail::ldmatrix_x4(a0[2], a1[2], a2[2], a3[2], &sm.u.p.s_w[st][ldm_w_row0 + 32u][nv4::detail::swiz_w64_u4(ldm_w_row0 + 32u, ldm_w_c4_off)]);
            nv4::detail::ldmatrix_x4(a0[3], a1[3], a2[3], a3[3], &sm.u.p.s_w[st][ldm_w_row0 + 48u][nv4::detail::swiz_w64_u4(ldm_w_row0 + 48u, ldm_w_c4_off)]);
            nv4::detail::ldmatrix_x4(bl0, bl1, bl2, bl3,         &sm.u.p.s_xl[st][x0 +  0u][nv4::detail::swiz_w64_u4(x0 +  0u, ldm_c4_half)]);

            #pragma unroll
            for (int im = 0; im < 4; ++im) {
                nv4::detail::mma_m16n8k64_nvf4_ue4m3<0u>(d0[im][0], d1[im][0], d2[im][0], d3[im][0], a0[im], a1[im], a2[im], a3[im], bh0, bh1, sfa_x[im], sfb_x);
                nv4::detail::mma_m16n8k64_nvf4_ue4m3<1u>(d0[im][1], d1[im][1], d2[im][1], d3[im][1], a0[im], a1[im], a2[im], a3[im], bh2, bh3, sfa_x[im], sfb_x);
            }
            nv4::detail::ldmatrix_x4(bh0, bh1, bh2, bh3, &sm.u.p.s_xh[st][x0 + 16u][nv4::detail::swiz_w64_u4(x0 + 16u, ldm_c4_half)]);
            #pragma unroll
            for (int im = 0; im < 4; ++im) {
                nv4::detail::mma_m16n8k64_nvf4_ue4m3<0u>(d0[im][0], d1[im][0], d2[im][0], d3[im][0], a0[im], a1[im], a2[im], a3[im], bl0, bl1, sfa_x[im], sfb_z);
                nv4::detail::mma_m16n8k64_nvf4_ue4m3<1u>(d0[im][1], d1[im][1], d2[im][1], d3[im][1], a0[im], a1[im], a2[im], a3[im], bl2, bl3, sfa_x[im], sfb_z);
            }
            nv4::detail::ldmatrix_x4(bl0, bl1, bl2, bl3, &sm.u.p.s_xl[st][x0 + 16u][nv4::detail::swiz_w64_u4(x0 + 16u, ldm_c4_half)]);

            #pragma unroll
            for (int im = 0; im < 4; ++im) {
                nv4::detail::mma_m16n8k64_nvf4_ue4m3<2u>(d0[im][2], d1[im][2], d2[im][2], d3[im][2], a0[im], a1[im], a2[im], a3[im], bh0, bh1, sfa_x[im], sfb_x);
                nv4::detail::mma_m16n8k64_nvf4_ue4m3<3u>(d0[im][3], d1[im][3], d2[im][3], d3[im][3], a0[im], a1[im], a2[im], a3[im], bh2, bh3, sfa_x[im], sfb_x);
            }
            nv4::detail::ldmatrix_x4(bh0, bh1, bh2, bh3, &sm.u.p.s_xh[st][x0 + 0u][nv4::detail::swiz_w64_u4(x0 + 0u, c4x)]);
            #pragma unroll
            for (int im = 0; im < 4; ++im) {
                nv4::detail::mma_m16n8k64_nvf4_ue4m3<2u>(d0[im][2], d1[im][2], d2[im][2], d3[im][2], a0[im], a1[im], a2[im], a3[im], bl0, bl1, sfa_x[im], sfb_z);
                nv4::detail::mma_m16n8k64_nvf4_ue4m3<3u>(d0[im][3], d1[im][3], d2[im][3], d3[im][3], a0[im], a1[im], a2[im], a3[im], bl2, bl3, sfa_x[im], sfb_z);
                const uint32_t rw = ldm_w_row0 + static_cast<uint32_t>(im) * 16u;
                nv4::detail::ldmatrix_x4(a0[im], a1[im], a2[im], a3[im], &sm.u.p.s_w[st][rw][nv4::detail::swiz_w64_u4(rw, c4w)]);
            }
        }

        if (wm_active) {
            const uint32_t sfa_y[4] = {sfa0.y, sfa1.y, sfa2.y, sfa3.y};
            const uint32_t sfb_y    = sfb0.y;
            const uint32_t sfb_w    = sfb0.w;
            nv4::detail::ldmatrix_x4(bl0, bl1, bl2, bl3, &sm.u.p.s_xl[st][x0 + 0u][nv4::detail::swiz_w64_u4(x0 + 0u, c4x)]);
            #pragma unroll
            for (int im = 0; im < 4; ++im) {
                nv4::detail::mma_m16n8k64_nvf4_ue4m3<0u>(d0[im][0], d1[im][0], d2[im][0], d3[im][0], a0[im], a1[im], a2[im], a3[im], bh0, bh1, sfa_y[im], sfb_y);
                nv4::detail::mma_m16n8k64_nvf4_ue4m3<1u>(d0[im][1], d1[im][1], d2[im][1], d3[im][1], a0[im], a1[im], a2[im], a3[im], bh2, bh3, sfa_y[im], sfb_y);
            }
            nv4::detail::ldmatrix_x4(bh0, bh1, bh2, bh3, &sm.u.p.s_xh[st][x0 + 16u][nv4::detail::swiz_w64_u4(x0 + 16u, c4x)]);
            #pragma unroll
            for (int im = 0; im < 4; ++im) {
                nv4::detail::mma_m16n8k64_nvf4_ue4m3<0u>(d0[im][0], d1[im][0], d2[im][0], d3[im][0], a0[im], a1[im], a2[im], a3[im], bl0, bl1, sfa_y[im], sfb_w);
                nv4::detail::mma_m16n8k64_nvf4_ue4m3<1u>(d0[im][1], d1[im][1], d2[im][1], d3[im][1], a0[im], a1[im], a2[im], a3[im], bl2, bl3, sfa_y[im], sfb_w);
            }
            nv4::detail::ldmatrix_x4(bl0, bl1, bl2, bl3, &sm.u.p.s_xl[st][x0 + 16u][nv4::detail::swiz_w64_u4(x0 + 16u, c4x)]);
            #pragma unroll
            for (int im = 0; im < 4; ++im) {
                nv4::detail::mma_m16n8k64_nvf4_ue4m3<2u>(d0[im][2], d1[im][2], d2[im][2], d3[im][2], a0[im], a1[im], a2[im], a3[im], bh0, bh1, sfa_y[im], sfb_y);
                nv4::detail::mma_m16n8k64_nvf4_ue4m3<3u>(d0[im][3], d1[im][3], d2[im][3], d3[im][3], a0[im], a1[im], a2[im], a3[im], bh2, bh3, sfa_y[im], sfb_y);
            }
            #pragma unroll
            for (int im = 0; im < 4; ++im) {
                nv4::detail::mma_m16n8k64_nvf4_ue4m3<2u>(d0[im][2], d1[im][2], d2[im][2], d3[im][2], a0[im], a1[im], a2[im], a3[im], bl0, bl1, sfa_y[im], sfb_w);
                nv4::detail::mma_m16n8k64_nvf4_ue4m3<3u>(d0[im][3], d1[im][3], d2[im][3], d3[im][3], a0[im], a1[im], a2[im], a3[im], bl2, bl3, sfa_y[im], sfb_w);
            }
        }
        if (k128 + 1u < n_k128) {
            const size_t nk = static_cast<size_t>(k128 + 1u);
            sfa0 = (vt && r0 < N)       ? ld_wsf(&W_sf_T[nk * N + r0])       : make_uint2(0u, 0u);
            sfa1 = (vt && r0 + 16u < N) ? ld_wsf(&W_sf_T[nk * N + r0 + 16u]) : make_uint2(0u, 0u);
            sfa2 = (vt && r0 + 32u < N) ? ld_wsf(&W_sf_T[nk * N + r0 + 32u]) : make_uint2(0u, 0u);
            sfa3 = (vt && r0 + 48u < N) ? ld_wsf(&W_sf_T[nk * N + r0 + 48u]) : make_uint2(0u, 0u);
            sfb0 = (t0 < M)             ? ld_xsf(&X_sf_2t_T[nk * M + t0])    : make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();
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

    const uint64_t y_ef      = ST_EF ? l2_evict_first_policy() : 0ull;
    const bool     vec256_ok = ((N & 15u) == 0u) && ((reinterpret_cast<uintptr_t>(Y_bf16) & 31u) == 0u);
    const uint32_t col16     = (lane & 7u) * 16u;
    const uint32_t r_sub     = (lane >> 3);
    const uint32_t gn        = bn0 + col16;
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
                    moe_hc_st_evict_first_256b_u8(dst, y_ef, lo, hi);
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

    if (sm.s_is_last != 0u && X_qh_disc != nullptr && X_ql_disc != nullptr && bm0 < M) {
        const uint32_t rows      = (M - bm0 < 128u) ? (M - bm0) : 128u;
        const size_t   k_half    = static_cast<size_t>(K >> 1);
        const uint32_t tot_lines = static_cast<uint32_t>((static_cast<size_t>(rows) * k_half) >> 7);
        const uint8_t* hb        = X_qh_disc + static_cast<size_t>(bm0) * k_half;
        const uint8_t* lb        = X_ql_disc + static_cast<size_t>(bm0) * k_half;
        for (uint32_t li = tid; li < tot_lines; li += 256u) {
            l2_discard_128b(hb + static_cast<size_t>(li) * 128ull);
            l2_discard_128b(lb + static_cast<size_t>(li) * 128ull);
        }
    }
#else
    (void)tmapW; (void)tmapXh; (void)tmapXl; (void)W_sf_T; (void)X_sf_2t_T; (void)X_scale2;
    (void)Y_bf16; (void)M; (void)N; (void)K; (void)alpha_scale; (void)pdl_flags;
    (void)X_qh_disc; (void)X_ql_disc; (void)d_bm_done; (void)allow_h1;
#endif
}

/* Sprint 40A: BN=256 BM=128 2-Stage TMA Dense 2-Term Residual NVFP4 OMMA.SF.16864 GEMM (256 threads, 66.8 KiB SMEM).
 * Halves X_hi + X_lo TMA/L2 traffic vs BN=128 (-50% activation reads!), doubles OMMA/sync compute density
 * (128 OMMA.SF/K-step/warp), uses direction-aware W_STAT L2 policy + ks0/ks1 scale-prefetch overlap +
 * 256-bit STG.256 L2::evict_first epilogue. 100% bit-exact zero-NLL math. */
template <bool ST_EF, bool W_STAT>
static __global__ void __launch_bounds__(256, 1) k_qwen4_dense_nvfp4_2term_bn256(
    const __grid_constant__ CUtensorMap tmapW,
    const __grid_constant__ CUtensorMap tmapXh,
    const __grid_constant__ CUtensorMap tmapXl,
    const uint2* __restrict__ W_sf_T,
    const uint4* __restrict__ X_sf_2t_T,
    const float* __restrict__ X_scale2,
    __nv_bfloat16* __restrict__ Y_bf16,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    float alpha_scale,
    uint32_t pdl_flags,
    const uint8_t* __restrict__ X_qh_disc,
    const uint8_t* __restrict__ X_ql_disc,
    uint32_t* __restrict__ d_bm_done,
    uint32_t allow_h1)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    constexpr uint32_t kWBytes  = 16384u;
    constexpr uint32_t kXBytes  = 16384u;
    constexpr uint32_t kTxBytes = 32768u;

    uint32_t bn_idx, bm_idx;
    dense_2t_cta_swizzle<W_STAT>(N, bn_idx, bm_idx);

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
                alignas(128) uint4 s_xh[2][128][4]; /* 16,384 B */
                alignas(128) uint4 s_xl[2][128][4]; /* 16,384 B */
                alignas(128) uint4 s_w[2][256][4];  /* 32,768 B */
            } p;
            struct {
                alignas(128) __nv_bfloat16 s_out[128][264]; /* 67,584 B */
                alignas(16)  float         s_xs2[128];      /*    512 B */
            } e;
        } u;
        uint64_t mb[2];
        uint64_t mb_early;
        uint32_t s_is_last;
    };
    static_assert(sizeof(Sm) <= kQwen4Dense2tBn256SmemBytes, "Dense 2T BN256 SMEM exceeds budget");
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

    auto issue = [&](uint32_t st, uint32_t k128) {
        if (tid == 0u) {
            nv4::detail::mbar_expect_tx(&sm.mb[st], kTxBytes);
            const int32_t kc = static_cast<int32_t>(k128 << 6);
            if (use_h1) {
                nv4::detail::tma_load_2d_hint(&sm.u.p.s_xh[st][0][0],  &tmapXh, &sm.mb[st], kc, static_cast<int32_t>(bm0),        h_x);
                nv4::detail::tma_load_2d_hint(&sm.u.p.s_xl[st][0][0],  &tmapXl, &sm.mb[st], kc, static_cast<int32_t>(bm0),        h_x);
                nv4::detail::tma_load_2d_hint(&sm.u.p.s_w[st][0][0],   &tmapW,  &sm.mb[st], kc, static_cast<int32_t>(bn0),        h_w);
                nv4::detail::tma_load_2d_hint(&sm.u.p.s_w[st][128][0], &tmapW,  &sm.mb[st], kc, static_cast<int32_t>(bn0 + 128u), h_w);
            } else {
                nv4::detail::tma_load_2d(&sm.u.p.s_xh[st][0][0],  &tmapXh, &sm.mb[st], kc, static_cast<int32_t>(bm0));
                nv4::detail::tma_load_2d(&sm.u.p.s_xl[st][0][0],  &tmapXl, &sm.mb[st], kc, static_cast<int32_t>(bm0));
                nv4::detail::tma_load_2d(&sm.u.p.s_w[st][0][0],   &tmapW,  &sm.mb[st], kc, static_cast<int32_t>(bn0));
                nv4::detail::tma_load_2d(&sm.u.p.s_w[st][128][0], &tmapW,  &sm.mb[st], kc, static_cast<int32_t>(bn0 + 128u));
            }
        }
    };

    if (n_k128 > 0u && tid == 0u) {
        nv4::detail::mbar_expect_tx(&sm.mb[0], kXBytes);
        if (use_h1) {
            nv4::detail::tma_load_2d_hint(&sm.u.p.s_xh[0][0][0], &tmapXh, &sm.mb[0], 0, static_cast<int32_t>(bm0), h_x);
            nv4::detail::tma_load_2d_hint(&sm.u.p.s_xl[0][0][0], &tmapXl, &sm.mb[0], 0, static_cast<int32_t>(bm0), h_x);
        } else {
            nv4::detail::tma_load_2d(&sm.u.p.s_xh[0][0][0], &tmapXh, &sm.mb[0], 0, static_cast<int32_t>(bm0));
            nv4::detail::tma_load_2d(&sm.u.p.s_xl[0][0][0], &tmapXl, &sm.mb[0], 0, static_cast<int32_t>(bm0));
        }
    }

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
        if constexpr (!W_STAT) return use_h1 ? ld_evict_first_u2(p, h_ef) : dense_2t_ld_ro_u2(p);
        else                   return dense_2t_ld_ro_u2(p);
    };
    auto ld_xsf = [&](const uint4* p) -> uint4 {
        if constexpr (W_STAT)  return use_h1 ? ld_evict_first_u4(p, h_ef) : dense_2t_ld_ro_u4(p);
        else                   return dense_2t_ld_ro_u4(p);
    };

    uint2 sfa0 = (n_k128 > 0u && vt && r0 < N)       ? ld_wsf(&W_sf_T[r0])       : make_uint2(0u, 0u);
    uint2 sfa1 = (n_k128 > 0u && vt && r0 + 16u < N) ? ld_wsf(&W_sf_T[r0 + 16u]) : make_uint2(0u, 0u);
    uint2 sfa2 = (n_k128 > 0u && vt && r0 + 32u < N) ? ld_wsf(&W_sf_T[r0 + 32u]) : make_uint2(0u, 0u);
    uint2 sfa3 = (n_k128 > 0u && vt && r0 + 48u < N) ? ld_wsf(&W_sf_T[r0 + 48u]) : make_uint2(0u, 0u);
    uint4 sfb0 = (n_k128 > 0u && t0 < M)             ? ld_xsf(&X_sf_2t_T[t0])    : make_uint4(0u, 0u, 0u, 0u);
    uint4 sfb1 = (n_k128 > 0u && t1 < M)             ? ld_xsf(&X_sf_2t_T[t1])    : make_uint4(0u, 0u, 0u, 0u);

    uint32_t ph_mask = 0u;
    for (uint32_t k128 = 0u; k128 < n_k128; ++k128) {
        const uint32_t st  = k128 & 1u;
        const uint32_t st1 = st ^ 1u;
        if (k128 + 1u < n_k128) issue(st1, k128 + 1u);
        if (k128 == 0u) nv4::detail::mbar_wait(&sm.mb_early, 0u);
        nv4::detail::mbar_wait(&sm.mb[st], (ph_mask >> st) & 1u);
        ph_mask ^= (1u << st);

        uint32_t a0[4], a1[4], a2[4], a3[4];
        uint32_t bh0 = 0u, bh1 = 0u, bh2 = 0u, bh3 = 0u;
        uint32_t bl0 = 0u, bl1 = 0u, bl2 = 0u, bl3 = 0u;
        const uint32_t c4w = 2u + ldm_w_c4_off;
        const uint32_t c4x = 2u + ldm_c4_half;

        if (wm_active) {
            const uint32_t sfa_x[4] = {sfa0.x, sfa1.x, sfa2.x, sfa3.x};
            nv4::detail::ldmatrix_x4(a0[0], a1[0], a2[0], a3[0], &sm.u.p.s_w[st][ldm_w_row0 +  0u][nv4::detail::swiz_w64_u4(ldm_w_row0 +  0u, ldm_w_c4_off)]);
            nv4::detail::ldmatrix_x4(a0[1], a1[1], a2[1], a3[1], &sm.u.p.s_w[st][ldm_w_row0 + 16u][nv4::detail::swiz_w64_u4(ldm_w_row0 + 16u, ldm_w_c4_off)]);
            nv4::detail::ldmatrix_x4(bh0, bh1, bh2, bh3,         &sm.u.p.s_xh[st][x0 +  0u][nv4::detail::swiz_w64_u4(x0 +  0u, ldm_c4_half)]);
            nv4::detail::ldmatrix_x4(a0[2], a1[2], a2[2], a3[2], &sm.u.p.s_w[st][ldm_w_row0 + 32u][nv4::detail::swiz_w64_u4(ldm_w_row0 + 32u, ldm_w_c4_off)]);
            nv4::detail::ldmatrix_x4(a0[3], a1[3], a2[3], a3[3], &sm.u.p.s_w[st][ldm_w_row0 + 48u][nv4::detail::swiz_w64_u4(ldm_w_row0 + 48u, ldm_w_c4_off)]);
            nv4::detail::ldmatrix_x4(bl0, bl1, bl2, bl3,         &sm.u.p.s_xl[st][x0 +  0u][nv4::detail::swiz_w64_u4(x0 +  0u, ldm_c4_half)]);

            /* Slice 0: tokens 0..15 (sfb0) */
            #pragma unroll
            for (int im = 0; im < 4; ++im) {
                nv4::detail::mma_m16n8k64_nvf4_ue4m3<0u>(d0[im][0], d1[im][0], d2[im][0], d3[im][0], a0[im], a1[im], a2[im], a3[im], bh0, bh1, sfa_x[im], sfb0.x);
                nv4::detail::mma_m16n8k64_nvf4_ue4m3<1u>(d0[im][1], d1[im][1], d2[im][1], d3[im][1], a0[im], a1[im], a2[im], a3[im], bh2, bh3, sfa_x[im], sfb0.x);
            }
            nv4::detail::ldmatrix_x4(bh0, bh1, bh2, bh3, &sm.u.p.s_xh[st][x0 + 16u][nv4::detail::swiz_w64_u4(x0 + 16u, ldm_c4_half)]);
            #pragma unroll
            for (int im = 0; im < 4; ++im) {
                nv4::detail::mma_m16n8k64_nvf4_ue4m3<0u>(d0[im][0], d1[im][0], d2[im][0], d3[im][0], a0[im], a1[im], a2[im], a3[im], bl0, bl1, sfa_x[im], sfb0.z);
                nv4::detail::mma_m16n8k64_nvf4_ue4m3<1u>(d0[im][1], d1[im][1], d2[im][1], d3[im][1], a0[im], a1[im], a2[im], a3[im], bl2, bl3, sfa_x[im], sfb0.z);
            }
            nv4::detail::ldmatrix_x4(bl0, bl1, bl2, bl3, &sm.u.p.s_xl[st][x0 + 16u][nv4::detail::swiz_w64_u4(x0 + 16u, ldm_c4_half)]);

            /* Slice 1: tokens 16..31 (sfb0) */
            #pragma unroll
            for (int im = 0; im < 4; ++im) {
                nv4::detail::mma_m16n8k64_nvf4_ue4m3<2u>(d0[im][2], d1[im][2], d2[im][2], d3[im][2], a0[im], a1[im], a2[im], a3[im], bh0, bh1, sfa_x[im], sfb0.x);
                nv4::detail::mma_m16n8k64_nvf4_ue4m3<3u>(d0[im][3], d1[im][3], d2[im][3], d3[im][3], a0[im], a1[im], a2[im], a3[im], bh2, bh3, sfa_x[im], sfb0.x);
            }
            nv4::detail::ldmatrix_x4(bh0, bh1, bh2, bh3, &sm.u.p.s_xh[st][x0 + 32u][nv4::detail::swiz_w64_u4(x0 + 32u, ldm_c4_half)]);
            #pragma unroll
            for (int im = 0; im < 4; ++im) {
                nv4::detail::mma_m16n8k64_nvf4_ue4m3<2u>(d0[im][2], d1[im][2], d2[im][2], d3[im][2], a0[im], a1[im], a2[im], a3[im], bl0, bl1, sfa_x[im], sfb0.z);
                nv4::detail::mma_m16n8k64_nvf4_ue4m3<3u>(d0[im][3], d1[im][3], d2[im][3], d3[im][3], a0[im], a1[im], a2[im], a3[im], bl2, bl3, sfa_x[im], sfb0.z);
            }
            nv4::detail::ldmatrix_x4(bl0, bl1, bl2, bl3, &sm.u.p.s_xl[st][x0 + 32u][nv4::detail::swiz_w64_u4(x0 + 32u, ldm_c4_half)]);

            /* Slice 2: tokens 32..47 (sfb1) */
            #pragma unroll
            for (int im = 0; im < 4; ++im) {
                nv4::detail::mma_m16n8k64_nvf4_ue4m3<0u>(d0[im][4], d1[im][4], d2[im][4], d3[im][4], a0[im], a1[im], a2[im], a3[im], bh0, bh1, sfa_x[im], sfb1.x);
                nv4::detail::mma_m16n8k64_nvf4_ue4m3<1u>(d0[im][5], d1[im][5], d2[im][5], d3[im][5], a0[im], a1[im], a2[im], a3[im], bh2, bh3, sfa_x[im], sfb1.x);
            }
            nv4::detail::ldmatrix_x4(bh0, bh1, bh2, bh3, &sm.u.p.s_xh[st][x0 + 48u][nv4::detail::swiz_w64_u4(x0 + 48u, ldm_c4_half)]);
            #pragma unroll
            for (int im = 0; im < 4; ++im) {
                nv4::detail::mma_m16n8k64_nvf4_ue4m3<0u>(d0[im][4], d1[im][4], d2[im][4], d3[im][4], a0[im], a1[im], a2[im], a3[im], bl0, bl1, sfa_x[im], sfb1.z);
                nv4::detail::mma_m16n8k64_nvf4_ue4m3<1u>(d0[im][5], d1[im][5], d2[im][5], d3[im][5], a0[im], a1[im], a2[im], a3[im], bl2, bl3, sfa_x[im], sfb1.z);
            }
            nv4::detail::ldmatrix_x4(bl0, bl1, bl2, bl3, &sm.u.p.s_xl[st][x0 + 48u][nv4::detail::swiz_w64_u4(x0 + 48u, ldm_c4_half)]);

            /* Slice 3: tokens 48..63 (sfb1) + preload ks=1 A & bh0 */
            #pragma unroll
            for (int im = 0; im < 4; ++im) {
                nv4::detail::mma_m16n8k64_nvf4_ue4m3<2u>(d0[im][6], d1[im][6], d2[im][6], d3[im][6], a0[im], a1[im], a2[im], a3[im], bh0, bh1, sfa_x[im], sfb1.x);
                nv4::detail::mma_m16n8k64_nvf4_ue4m3<3u>(d0[im][7], d1[im][7], d2[im][7], d3[im][7], a0[im], a1[im], a2[im], a3[im], bh2, bh3, sfa_x[im], sfb1.x);
            }
            nv4::detail::ldmatrix_x4(bh0, bh1, bh2, bh3, &sm.u.p.s_xh[st][x0 + 0u][nv4::detail::swiz_w64_u4(x0 + 0u, c4x)]);
            #pragma unroll
            for (int im = 0; im < 4; ++im) {
                nv4::detail::mma_m16n8k64_nvf4_ue4m3<2u>(d0[im][6], d1[im][6], d2[im][6], d3[im][6], a0[im], a1[im], a2[im], a3[im], bl0, bl1, sfa_x[im], sfb1.z);
                nv4::detail::mma_m16n8k64_nvf4_ue4m3<3u>(d0[im][7], d1[im][7], d2[im][7], d3[im][7], a0[im], a1[im], a2[im], a3[im], bl2, bl3, sfa_x[im], sfb1.z);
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
        const uint4  n_b0  = (has_n && t0 < M)             ? ld_xsf(&X_sf_2t_T[nk * M + t0])    : make_uint4(0u, 0u, 0u, 0u);
        const uint4  n_b1  = (has_n && t1 < M)             ? ld_xsf(&X_sf_2t_T[nk * M + t1])    : make_uint4(0u, 0u, 0u, 0u);

        if (wm_active) {
            const uint32_t sfa_y[4] = {sfa0.y, sfa1.y, sfa2.y, sfa3.y};
            nv4::detail::ldmatrix_x4(bl0, bl1, bl2, bl3, &sm.u.p.s_xl[st][x0 + 0u][nv4::detail::swiz_w64_u4(x0 + 0u, c4x)]);
            /* Slice 0 */
            #pragma unroll
            for (int im = 0; im < 4; ++im) {
                nv4::detail::mma_m16n8k64_nvf4_ue4m3<0u>(d0[im][0], d1[im][0], d2[im][0], d3[im][0], a0[im], a1[im], a2[im], a3[im], bh0, bh1, sfa_y[im], sfb0.y);
                nv4::detail::mma_m16n8k64_nvf4_ue4m3<1u>(d0[im][1], d1[im][1], d2[im][1], d3[im][1], a0[im], a1[im], a2[im], a3[im], bh2, bh3, sfa_y[im], sfb0.y);
            }
            nv4::detail::ldmatrix_x4(bh0, bh1, bh2, bh3, &sm.u.p.s_xh[st][x0 + 16u][nv4::detail::swiz_w64_u4(x0 + 16u, c4x)]);
            #pragma unroll
            for (int im = 0; im < 4; ++im) {
                nv4::detail::mma_m16n8k64_nvf4_ue4m3<0u>(d0[im][0], d1[im][0], d2[im][0], d3[im][0], a0[im], a1[im], a2[im], a3[im], bl0, bl1, sfa_y[im], sfb0.w);
                nv4::detail::mma_m16n8k64_nvf4_ue4m3<1u>(d0[im][1], d1[im][1], d2[im][1], d3[im][1], a0[im], a1[im], a2[im], a3[im], bl2, bl3, sfa_y[im], sfb0.w);
            }
            nv4::detail::ldmatrix_x4(bl0, bl1, bl2, bl3, &sm.u.p.s_xl[st][x0 + 16u][nv4::detail::swiz_w64_u4(x0 + 16u, c4x)]);
            /* Slice 1 */
            #pragma unroll
            for (int im = 0; im < 4; ++im) {
                nv4::detail::mma_m16n8k64_nvf4_ue4m3<2u>(d0[im][2], d1[im][2], d2[im][2], d3[im][2], a0[im], a1[im], a2[im], a3[im], bh0, bh1, sfa_y[im], sfb0.y);
                nv4::detail::mma_m16n8k64_nvf4_ue4m3<3u>(d0[im][3], d1[im][3], d2[im][3], d3[im][3], a0[im], a1[im], a2[im], a3[im], bh2, bh3, sfa_y[im], sfb0.y);
            }
            nv4::detail::ldmatrix_x4(bh0, bh1, bh2, bh3, &sm.u.p.s_xh[st][x0 + 32u][nv4::detail::swiz_w64_u4(x0 + 32u, c4x)]);
            #pragma unroll
            for (int im = 0; im < 4; ++im) {
                nv4::detail::mma_m16n8k64_nvf4_ue4m3<2u>(d0[im][2], d1[im][2], d2[im][2], d3[im][2], a0[im], a1[im], a2[im], a3[im], bl0, bl1, sfa_y[im], sfb0.w);
                nv4::detail::mma_m16n8k64_nvf4_ue4m3<3u>(d0[im][3], d1[im][3], d2[im][3], d3[im][3], a0[im], a1[im], a2[im], a3[im], bl2, bl3, sfa_y[im], sfb0.w);
            }
            nv4::detail::ldmatrix_x4(bl0, bl1, bl2, bl3, &sm.u.p.s_xl[st][x0 + 32u][nv4::detail::swiz_w64_u4(x0 + 32u, c4x)]);
            /* Slice 2 */
            #pragma unroll
            for (int im = 0; im < 4; ++im) {
                nv4::detail::mma_m16n8k64_nvf4_ue4m3<0u>(d0[im][4], d1[im][4], d2[im][4], d3[im][4], a0[im], a1[im], a2[im], a3[im], bh0, bh1, sfa_y[im], sfb1.y);
                nv4::detail::mma_m16n8k64_nvf4_ue4m3<1u>(d0[im][5], d1[im][5], d2[im][5], d3[im][5], a0[im], a1[im], a2[im], a3[im], bh2, bh3, sfa_y[im], sfb1.y);
            }
            nv4::detail::ldmatrix_x4(bh0, bh1, bh2, bh3, &sm.u.p.s_xh[st][x0 + 48u][nv4::detail::swiz_w64_u4(x0 + 48u, c4x)]);
            #pragma unroll
            for (int im = 0; im < 4; ++im) {
                nv4::detail::mma_m16n8k64_nvf4_ue4m3<0u>(d0[im][4], d1[im][4], d2[im][4], d3[im][4], a0[im], a1[im], a2[im], a3[im], bl0, bl1, sfa_y[im], sfb1.w);
                nv4::detail::mma_m16n8k64_nvf4_ue4m3<1u>(d0[im][5], d1[im][5], d2[im][5], d3[im][5], a0[im], a1[im], a2[im], a3[im], bl2, bl3, sfa_y[im], sfb1.w);
            }
            nv4::detail::ldmatrix_x4(bl0, bl1, bl2, bl3, &sm.u.p.s_xl[st][x0 + 48u][nv4::detail::swiz_w64_u4(x0 + 48u, c4x)]);
            /* Slice 3 */
            #pragma unroll
            for (int im = 0; im < 4; ++im) {
                nv4::detail::mma_m16n8k64_nvf4_ue4m3<2u>(d0[im][6], d1[im][6], d2[im][6], d3[im][6], a0[im], a1[im], a2[im], a3[im], bh0, bh1, sfa_y[im], sfb1.y);
                nv4::detail::mma_m16n8k64_nvf4_ue4m3<3u>(d0[im][7], d1[im][7], d2[im][7], d3[im][7], a0[im], a1[im], a2[im], a3[im], bh2, bh3, sfa_y[im], sfb1.y);
            }
            #pragma unroll
            for (int im = 0; im < 4; ++im) {
                nv4::detail::mma_m16n8k64_nvf4_ue4m3<2u>(d0[im][6], d1[im][6], d2[im][6], d3[im][6], a0[im], a1[im], a2[im], a3[im], bl0, bl1, sfa_y[im], sfb1.w);
                nv4::detail::mma_m16n8k64_nvf4_ue4m3<3u>(d0[im][7], d1[im][7], d2[im][7], d3[im][7], a0[im], a1[im], a2[im], a3[im], bl2, bl3, sfa_y[im], sfb1.w);
            }
        }
        sfa0 = n_a0; sfa1 = n_a1; sfa2 = n_a2; sfa3 = n_a3;
        sfb0 = n_b0; sfb1 = n_b1;
        __syncthreads();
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
                    moe_hc_st_evict_first_256b_u8(dst, y_ef, lo, hi);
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

    if (sm.s_is_last != 0u && X_qh_disc != nullptr && X_ql_disc != nullptr && bm0 < M) {
        const uint32_t rows      = (M - bm0 < 128u) ? (M - bm0) : 128u;
        const size_t   k_half    = static_cast<size_t>(K >> 1);
        const uint32_t tot_lines = static_cast<uint32_t>((static_cast<size_t>(rows) * k_half) >> 7);
        const uint8_t* hb        = X_qh_disc + static_cast<size_t>(bm0) * k_half;
        const uint8_t* lb        = X_ql_disc + static_cast<size_t>(bm0) * k_half;
        for (uint32_t li = tid; li < tot_lines; li += 256u) {
            l2_discard_128b(hb + static_cast<size_t>(li) * 128ull);
            l2_discard_128b(lb + static_cast<size_t>(li) * 128ull);
        }
    }
#else
    (void)tmapW; (void)tmapXh; (void)tmapXl; (void)W_sf_T; (void)X_sf_2t_T; (void)X_scale2;
    (void)Y_bf16; (void)M; (void)N; (void)K; (void)alpha_scale; (void)pdl_flags;
    (void)X_qh_disc; (void)X_ql_disc; (void)d_bm_done; (void)allow_h1;
#endif
}

/* Sprint 40A: 4-Warp/CTA x 2-CTA/SM (128 threads, 48.25 KiB SMEM, 0 spills!) BN=128 BM=128
 * Early-TMA Dense 2-Term Residual NVFP4 OMMA.SF.16864 GEMM with direction-aware W_STAT L2 policy
 * (W_STAT = N < 2*M -> pins 4-8 MiB W in L2, evicts 16-32 MiB X_hi+X_lo!), ks0/ks1 scale prefetch
 * overlap, L2::evict_first streaming scales, and 256-bit STG.256 L2::evict_first epilogue. */
template <bool ST_EF, bool W_STAT>
static __global__ void __launch_bounds__(128, 2) k_qwen4_dense_nvfp4_2term_4w_wstat(
    const __grid_constant__ CUtensorMap tmapW,
    const __grid_constant__ CUtensorMap tmapXh,
    const __grid_constant__ CUtensorMap tmapXl,
    const uint2* __restrict__ W_sf_T,
    const uint4* __restrict__ X_sf_2t_T,
    const float* __restrict__ X_scale2,
    __nv_bfloat16* __restrict__ Y_bf16,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    float alpha_scale,
    uint32_t pdl_flags,
    const uint8_t* __restrict__ X_qh_disc,
    const uint8_t* __restrict__ X_ql_disc,
    uint32_t* __restrict__ d_bm_done,
    uint32_t allow_h1)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    constexpr uint32_t kWBytes  = 8192u;
    constexpr uint32_t kXBytes  = 16384u;
    constexpr uint32_t kTxBytes = 24576u;

    uint32_t bn_idx, bm_idx;
    dense_2t_cta_swizzle<W_STAT>(N, bn_idx, bm_idx);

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
                alignas(128) uint4 s_xh[2][128][4]; /* 16,384 B */
                alignas(128) uint4 s_xl[2][128][4]; /* 16,384 B */
                alignas(128) uint4 s_w[2][128][4];  /* 16,384 B */
            } p;
            struct {
                alignas(128) __nv_bfloat16 s_out[128][136]; /* 34,816 B */
                alignas(16)  float         s_xs2[128];      /*    512 B */
            } e;
        } u;
        uint64_t mb[2];
        uint64_t mb_early;
        uint32_t s_is_last;
    };
    static_assert(sizeof(Sm) <= kQwen4Dense2t16wSmemBytes, "Dense 2T 4w SMEM exceeds 2-CTA/SM budget");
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

    auto issue = [&](uint32_t st, uint32_t k128) {
        if (tid == 0u) {
            nv4::detail::mbar_expect_tx(&sm.mb[st], kTxBytes);
            const int32_t kc = static_cast<int32_t>(k128 << 6);
            if (use_h1) {
                nv4::detail::tma_load_2d_hint(&sm.u.p.s_xh[st][0][0], &tmapXh, &sm.mb[st], kc, static_cast<int32_t>(bm0), h_x);
                nv4::detail::tma_load_2d_hint(&sm.u.p.s_xl[st][0][0], &tmapXl, &sm.mb[st], kc, static_cast<int32_t>(bm0), h_x);
                nv4::detail::tma_load_2d_hint(&sm.u.p.s_w[st][0][0],  &tmapW,  &sm.mb[st], kc, static_cast<int32_t>(bn0), h_w);
            } else {
                nv4::detail::tma_load_2d(&sm.u.p.s_xh[st][0][0], &tmapXh, &sm.mb[st], kc, static_cast<int32_t>(bm0));
                nv4::detail::tma_load_2d(&sm.u.p.s_xl[st][0][0], &tmapXl, &sm.mb[st], kc, static_cast<int32_t>(bm0));
                nv4::detail::tma_load_2d(&sm.u.p.s_w[st][0][0],  &tmapW,  &sm.mb[st], kc, static_cast<int32_t>(bn0));
            }
        }
    };
    if (n_k128 > 0u && tid == 0u) {
        nv4::detail::mbar_expect_tx(&sm.mb[0], kXBytes);
        if (use_h1) {
            nv4::detail::tma_load_2d_hint(&sm.u.p.s_xh[0][0][0], &tmapXh, &sm.mb[0], 0, static_cast<int32_t>(bm0), h_x);
            nv4::detail::tma_load_2d_hint(&sm.u.p.s_xl[0][0][0], &tmapXl, &sm.mb[0], 0, static_cast<int32_t>(bm0), h_x);
        } else {
            nv4::detail::tma_load_2d(&sm.u.p.s_xh[0][0][0], &tmapXh, &sm.mb[0], 0, static_cast<int32_t>(bm0));
            nv4::detail::tma_load_2d(&sm.u.p.s_xl[0][0][0], &tmapXl, &sm.mb[0], 0, static_cast<int32_t>(bm0));
        }
    }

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
        if constexpr (!W_STAT) return use_h1 ? ld_evict_first_u2(p, h_ef) : dense_2t_ld_ro_u2(p);
        else                   return dense_2t_ld_ro_u2(p);
    };
    auto ld_xsf = [&](const uint4* p) -> uint4 {
        if constexpr (W_STAT)  return use_h1 ? ld_evict_first_u4(p, h_ef) : dense_2t_ld_ro_u4(p);
        else                   return dense_2t_ld_ro_u4(p);
    };

    uint2 sfa0 = (n_k128 > 0u && vt && r0 < N)       ? ld_wsf(&W_sf_T[r0])       : make_uint2(0u, 0u);
    uint2 sfa1 = (n_k128 > 0u && vt && r0 + 16u < N) ? ld_wsf(&W_sf_T[r0 + 16u]) : make_uint2(0u, 0u);
    uint2 sfa2 = (n_k128 > 0u && vt && r0 + 32u < N) ? ld_wsf(&W_sf_T[r0 + 32u]) : make_uint2(0u, 0u);
    uint2 sfa3 = (n_k128 > 0u && vt && r0 + 48u < N) ? ld_wsf(&W_sf_T[r0 + 48u]) : make_uint2(0u, 0u);
    uint4 sfb0 = (n_k128 > 0u && t0 < M)             ? ld_xsf(&X_sf_2t_T[t0])    : make_uint4(0u, 0u, 0u, 0u);
    uint4 sfb1 = (n_k128 > 0u && t1 < M)             ? ld_xsf(&X_sf_2t_T[t1])    : make_uint4(0u, 0u, 0u, 0u);

    uint32_t ph_mask = 0u;
    for (uint32_t k128 = 0u; k128 < n_k128; ++k128) {
        const uint32_t st  = k128 & 1u;
        const uint32_t st1 = st ^ 1u;
        if (k128 + 1u < n_k128) issue(st1, k128 + 1u);
        if (k128 == 0u) nv4::detail::mbar_wait(&sm.mb_early, 0u);
        nv4::detail::mbar_wait(&sm.mb[st], (ph_mask >> st) & 1u);
        ph_mask ^= (1u << st);

        uint32_t a0[4], a1[4], a2[4], a3[4];
        uint32_t bh0 = 0u, bh1 = 0u, bh2 = 0u, bh3 = 0u;
        if (wm_active) {
            nv4::detail::dense_compute_ks0_2term<128u>(
                d0, d1, d2, d3, a0, a1, a2, a3, bh0, bh1, bh2, bh3,
                sm.u.p.s_w[st], sm.u.p.s_xh[st], sm.u.p.s_xl[st],
                ldm_w_row0, ldm_w_c4_off, x0, ldm_c4_half,
                sfa0.x, sfa1.x, sfa2.x, sfa3.x,
                sfb0.x, sfb0.z, sfb1.x, sfb1.z);
        }

        const bool   has_n = (k128 + 1u < n_k128);
        const size_t nk    = static_cast<size_t>(k128 + 1u);
        const uint2  n_a0  = (has_n && vt && r0 < N)       ? ld_wsf(&W_sf_T[nk * N + r0])       : make_uint2(0u, 0u);
        const uint2  n_a1  = (has_n && vt && r0 + 16u < N) ? ld_wsf(&W_sf_T[nk * N + r0 + 16u]) : make_uint2(0u, 0u);
        const uint2  n_a2  = (has_n && vt && r0 + 32u < N) ? ld_wsf(&W_sf_T[nk * N + r0 + 32u]) : make_uint2(0u, 0u);
        const uint2  n_a3  = (has_n && vt && r0 + 48u < N) ? ld_wsf(&W_sf_T[nk * N + r0 + 48u]) : make_uint2(0u, 0u);
        const uint4  n_b0  = (has_n && t0 < M)             ? ld_xsf(&X_sf_2t_T[nk * M + t0])    : make_uint4(0u, 0u, 0u, 0u);
        const uint4  n_b1  = (has_n && t1 < M)             ? ld_xsf(&X_sf_2t_T[nk * M + t1])    : make_uint4(0u, 0u, 0u, 0u);

        if (wm_active) {
            nv4::detail::dense_compute_ks1_2term(
                d0, d1, d2, d3, a0, a1, a2, a3, bh0, bh1, bh2, bh3,
                sm.u.p.s_xh[st], sm.u.p.s_xl[st],
                x0, ldm_c4_half,
                sfa0.y, sfa1.y, sfa2.y, sfa3.y,
                sfb0.y, sfb0.w, sfb1.y, sfb1.w);
        }
        __syncthreads();
        sfa0 = n_a0; sfa1 = n_a1; sfa2 = n_a2; sfa3 = n_a3;
        sfb0 = n_b0; sfb1 = n_b1;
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
    const uint32_t col16     = (lane & 7u) * 16u; /* 8 lanes x 16 BF16 = 128 cols (256 B) */
    const uint32_t r_sub     = (lane >> 3);       /* 4 rows/warp/iter = 16 rows/CTA/iter */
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
                    moe_hc_st_evict_first_256b_u8(dst, y_ef, lo, hi);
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

    if (sm.s_is_last != 0u && X_qh_disc != nullptr && X_ql_disc != nullptr && bm0 < M) {
        const uint32_t rows      = (M - bm0 < 128u) ? (M - bm0) : 128u;
        const size_t   k_half    = static_cast<size_t>(K >> 1);
        const uint32_t tot_lines = static_cast<uint32_t>((static_cast<size_t>(rows) * k_half) >> 7);
        const uint8_t* hb        = X_qh_disc + static_cast<size_t>(bm0) * k_half;
        const uint8_t* lb        = X_ql_disc + static_cast<size_t>(bm0) * k_half;
        for (uint32_t li = tid; li < tot_lines; li += 128u) {
            l2_discard_128b(hb + static_cast<size_t>(li) * 128ull);
            l2_discard_128b(lb + static_cast<size_t>(li) * 128ull);
        }
    }
    nv4::detail::pdl_signal_flags(pdl_flags);
#else
    (void)tmapW; (void)tmapXh; (void)tmapXl; (void)W_sf_T; (void)X_sf_2t_T; (void)X_scale2;
    (void)Y_bf16; (void)M; (void)N; (void)K; (void)alpha_scale; (void)pdl_flags;
    (void)X_qh_disc; (void)X_ql_disc; (void)d_bm_done; (void)allow_h1;
#endif
}

static __device__ __forceinline__ void dense_2t_cta_swizzle_snkx(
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
 * Early-TMA Dense 2-Term Residual NVFP4 OMMA.SF.16864 GEMM with 2D row-major snake swizzle (snkX),
 * L2_PROMOTION_L2_128B normal TMA loads on BOTH W and X_hi/X_lo (zero premature X/W eviction!),
 * and 256-bit STG.256 L2::evict_first epilogue. 100% bit-exact (0 bit_diff vs CORE, 0.0000 NLL drift). */
template <bool ST_EF>
static __global__ void __launch_bounds__(128, 2) k_qwen4_dense_nvfp4_2term_4w_snkx(
    const __grid_constant__ CUtensorMap tmapW,
    const __grid_constant__ CUtensorMap tmapXh,
    const __grid_constant__ CUtensorMap tmapXl,
    const uint2* __restrict__ W_sf_T,
    const uint4* __restrict__ X_sf_2t_T,
    const float* __restrict__ X_scale2,
    __nv_bfloat16* __restrict__ Y_bf16,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    float alpha_scale,
    uint32_t pdl_flags,
    const uint8_t* __restrict__ X_qh_disc,
    const uint8_t* __restrict__ X_ql_disc,
    uint32_t* __restrict__ d_bm_done,
    uint32_t grp_m)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    constexpr uint32_t kWBytes  = 8192u;
    constexpr uint32_t kXBytes  = 16384u;
    constexpr uint32_t kTxBytes = 24576u;

    uint32_t bn_idx, bm_idx;
    dense_2t_cta_swizzle_snkx(grp_m, bn_idx, bm_idx);

    const uint32_t bn0  = bn_idx * 128u;
    const uint32_t bm0  = bm_idx * 128u;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t wn   = warp >> 1;
    const uint32_t wm   = warp & 1u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    extern __shared__ __align__(1024) uint8_t dsm[];
    struct Sm {
        union {
            struct {
                alignas(128) uint4 s_xh[2][128][4]; /* 16,384 B */
                alignas(128) uint4 s_xl[2][128][4]; /* 16,384 B */
                alignas(128) uint4 s_w[2][128][4];  /* 16,384 B */
            } p;
            struct {
                alignas(128) __nv_bfloat16 s_out[128][136]; /* 34,816 B */
                alignas(16)  float         s_xs2[128];      /*    512 B */
            } e;
        } u;
        uint64_t mb[2];
        uint64_t mb_early;
        uint32_t s_is_last;
    };
    static_assert(sizeof(Sm) <= kQwen4Dense2t16wSmemBytes, "Dense 2T 4w snkX SMEM exceeds 2-CTA/SM budget");
    Sm& sm = *reinterpret_cast<Sm*>(dsm);

    const uint32_t n_k128 = K >> 7;
    if (tid == 0u) {
        nv4::detail::mbar_init(&sm.mb[0], 1u);
        nv4::detail::mbar_init(&sm.mb[1], 1u);
        nv4::detail::mbar_init(&sm.mb_early, 1u);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();

    if (n_k128 > 0u && tid == 0u) {
        nv4::detail::mbar_expect_tx(&sm.mb_early, kWBytes);
        nv4::detail::tma_load_2d(&sm.u.p.s_w[0][0][0], &tmapW, &sm.mb_early, 0, static_cast<int32_t>(bn0));
    }

    nv4::detail::pdl_wait_flags(pdl_flags);

    auto issue = [&](uint32_t st, uint32_t k128) {
        if (tid == 0u) {
            nv4::detail::mbar_expect_tx(&sm.mb[st], kTxBytes);
            const int32_t kc = static_cast<int32_t>(k128 << 6);
            nv4::detail::tma_load_2d(&sm.u.p.s_xh[st][0][0], &tmapXh, &sm.mb[st], kc, static_cast<int32_t>(bm0));
            nv4::detail::tma_load_2d(&sm.u.p.s_xl[st][0][0], &tmapXl, &sm.mb[st], kc, static_cast<int32_t>(bm0));
            nv4::detail::tma_load_2d(&sm.u.p.s_w[st][0][0],  &tmapW,  &sm.mb[st], kc, static_cast<int32_t>(bn0));
        }
    };
    if (n_k128 > 0u && tid == 0u) {
        nv4::detail::mbar_expect_tx(&sm.mb[0], kXBytes);
        nv4::detail::tma_load_2d(&sm.u.p.s_xh[0][0][0], &tmapXh, &sm.mb[0], 0, static_cast<int32_t>(bm0));
        nv4::detail::tma_load_2d(&sm.u.p.s_xl[0][0][0], &tmapXl, &sm.mb[0], 0, static_cast<int32_t>(bm0));
    }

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

    uint2 sfa0 = (n_k128 > 0u && vt && r0 < N)       ? dense_2t_ld_ro_u2(&W_sf_T[r0])       : make_uint2(0u, 0u);
    uint2 sfa1 = (n_k128 > 0u && vt && r0 + 16u < N) ? dense_2t_ld_ro_u2(&W_sf_T[r0 + 16u]) : make_uint2(0u, 0u);
    uint2 sfa2 = (n_k128 > 0u && vt && r0 + 32u < N) ? dense_2t_ld_ro_u2(&W_sf_T[r0 + 32u]) : make_uint2(0u, 0u);
    uint2 sfa3 = (n_k128 > 0u && vt && r0 + 48u < N) ? dense_2t_ld_ro_u2(&W_sf_T[r0 + 48u]) : make_uint2(0u, 0u);
    uint4 sfb0 = (n_k128 > 0u && t0 < M)             ? dense_2t_ld_ro_u4(&X_sf_2t_T[t0])    : make_uint4(0u, 0u, 0u, 0u);
    uint4 sfb1 = (n_k128 > 0u && t1 < M)             ? dense_2t_ld_ro_u4(&X_sf_2t_T[t1])    : make_uint4(0u, 0u, 0u, 0u);

    uint32_t ph_mask = 0u;
    for (uint32_t k128 = 0u; k128 < n_k128; ++k128) {
        const uint32_t st  = k128 & 1u;
        const uint32_t st1 = st ^ 1u;
        if (k128 + 1u < n_k128) issue(st1, k128 + 1u);
        if (k128 == 0u) nv4::detail::mbar_wait(&sm.mb_early, 0u);
        nv4::detail::mbar_wait(&sm.mb[st], (ph_mask >> st) & 1u);
        ph_mask ^= (1u << st);

        uint32_t a0[4], a1[4], a2[4], a3[4];
        uint32_t bh0 = 0u, bh1 = 0u, bh2 = 0u, bh3 = 0u;
        if (wm_active) {
            nv4::detail::dense_compute_ks0_2term<128u>(
                d0, d1, d2, d3, a0, a1, a2, a3, bh0, bh1, bh2, bh3,
                sm.u.p.s_w[st], sm.u.p.s_xh[st], sm.u.p.s_xl[st],
                ldm_w_row0, ldm_w_c4_off, x0, ldm_c4_half,
                sfa0.x, sfa1.x, sfa2.x, sfa3.x,
                sfb0.x, sfb0.z, sfb1.x, sfb1.z);
        }

        const bool   has_n = (k128 + 1u < n_k128);
        const size_t nk    = static_cast<size_t>(k128 + 1u);
        const uint2  n_a0  = (has_n && vt && r0 < N)       ? dense_2t_ld_ro_u2(&W_sf_T[nk * N + r0])       : make_uint2(0u, 0u);
        const uint2  n_a1  = (has_n && vt && r0 + 16u < N) ? dense_2t_ld_ro_u2(&W_sf_T[nk * N + r0 + 16u]) : make_uint2(0u, 0u);
        const uint2  n_a2  = (has_n && vt && r0 + 32u < N) ? dense_2t_ld_ro_u2(&W_sf_T[nk * N + r0 + 32u]) : make_uint2(0u, 0u);
        const uint2  n_a3  = (has_n && vt && r0 + 48u < N) ? dense_2t_ld_ro_u2(&W_sf_T[nk * N + r0 + 48u]) : make_uint2(0u, 0u);
        const uint4  n_b0  = (has_n && t0 < M)             ? dense_2t_ld_ro_u4(&X_sf_2t_T[nk * M + t0])    : make_uint4(0u, 0u, 0u, 0u);
        const uint4  n_b1  = (has_n && t1 < M)             ? dense_2t_ld_ro_u4(&X_sf_2t_T[nk * M + t1])    : make_uint4(0u, 0u, 0u, 0u);

        if (wm_active) {
            nv4::detail::dense_compute_ks1_2term(
                d0, d1, d2, d3, a0, a1, a2, a3, bh0, bh1, bh2, bh3,
                sm.u.p.s_xh[st], sm.u.p.s_xl[st],
                x0, ldm_c4_half,
                sfa0.y, sfa1.y, sfa2.y, sfa3.y,
                sfb0.y, sfb0.w, sfb1.y, sfb1.w);
        }
        __syncthreads();
        sfa0 = n_a0; sfa1 = n_a1; sfa2 = n_a2; sfa3 = n_a3;
        sfb0 = n_b0; sfb1 = n_b1;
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
                    moe_hc_st_evict_first_256b_u8(dst, y_ef, lo, hi);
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

    if (sm.s_is_last != 0u && X_qh_disc != nullptr && X_ql_disc != nullptr && bm0 < M) {
        const uint32_t rows      = (M - bm0 < 128u) ? (M - bm0) : 128u;
        const size_t   k_half    = static_cast<size_t>(K >> 1);
        const uint32_t tot_lines = static_cast<uint32_t>((static_cast<size_t>(rows) * k_half) >> 7);
        const uint8_t* hb        = X_qh_disc + static_cast<size_t>(bm0) * k_half;
        const uint8_t* lb        = X_ql_disc + static_cast<size_t>(bm0) * k_half;
        for (uint32_t li = tid; li < tot_lines; li += 128u) {
            l2_discard_128b(hb + static_cast<size_t>(li) * 128ull);
            l2_discard_128b(lb + static_cast<size_t>(li) * 128ull);
        }
    }
    nv4::detail::pdl_signal_flags(pdl_flags);
#else
    (void)tmapW; (void)tmapXh; (void)tmapXl; (void)W_sf_T; (void)X_sf_2t_T; (void)X_scale2;
    (void)Y_bf16; (void)M; (void)N; (void)K; (void)alpha_scale; (void)pdl_flags;
    (void)X_qh_disc; (void)X_ql_disc; (void)d_bm_done; (void)grp_m;
#endif
}

template <bool ST_EF>
static bool launch_dense_2t_4w_snkx_impl(
    const CUtensorMap& tmW, const CUtensorMap& tmXh, const CUtensorMap& tmXl,
    const uint2* d_wsf_T, const uint4* d_xsf_T, const float* d_xs2,
    __nv_bfloat16* d_Y, uint32_t M, uint32_t N, uint32_t K, float alpha,
    uint32_t pdl_f, bool use_pdl, const uint8_t* xh_disc, const uint8_t* xl_disc,
    uint32_t* bm_done, uint32_t grp_m, dim3 grid, cudaStream_t stream)
{
    if (!nv4::detail::ensure_kernel_smem<k_qwen4_dense_nvfp4_2term_4w_snkx<ST_EF>>(kQwen4Dense2t16wSmemBytes)) return false;
    return pdl_launch(k_qwen4_dense_nvfp4_2term_4w_snkx<ST_EF>, grid, 128u, kQwen4Dense2t16wSmemBytes, stream, use_pdl,
                      tmW, tmXh, tmXl, d_wsf_T, d_xsf_T, d_xs2, d_Y, M, N, K, alpha, pdl_f, xh_disc, xl_disc, bm_done, grp_m) == cudaSuccess;
}

template <bool ST_EF, bool W_STAT>
static bool launch_dense_2t_4w_wstat_impl(
    const CUtensorMap& tmW, const CUtensorMap& tmXh, const CUtensorMap& tmXl,
    const uint2* d_wsf_T, const uint4* d_xsf_T, const float* d_xs2,
    __nv_bfloat16* d_Y, uint32_t M, uint32_t N, uint32_t K, float alpha,
    uint32_t pdl_f, bool use_pdl, const uint8_t* xh_disc, const uint8_t* xl_disc,
    uint32_t* bm_done, uint32_t use_h1, dim3 grid, cudaStream_t stream)
{
    if (!nv4::detail::ensure_kernel_smem<k_qwen4_dense_nvfp4_2term_4w_wstat<ST_EF, W_STAT>>(kQwen4Dense2t16wSmemBytes)) return false;
    return pdl_launch(k_qwen4_dense_nvfp4_2term_4w_wstat<ST_EF, W_STAT>, grid, 128u, kQwen4Dense2t16wSmemBytes, stream, use_pdl,
                      tmW, tmXh, tmXl, d_wsf_T, d_xsf_T, d_xs2, d_Y, M, N, K, alpha, pdl_f, xh_disc, xl_disc, bm_done, use_h1) == cudaSuccess;
}

template <bool ST_EF, bool W_STAT>
static bool launch_dense_2t_16w_impl(
    const CUtensorMap& tmW, const CUtensorMap& tmXh, const CUtensorMap& tmXl,
    const uint2* d_wsf_T, const uint4* d_xsf_T, const float* d_xs2,
    __nv_bfloat16* d_Y, uint32_t M, uint32_t N, uint32_t K, float alpha,
    uint32_t pdl_f, bool use_pdl, const uint8_t* xh_disc, const uint8_t* xl_disc,
    uint32_t* bm_done, uint32_t use_h1, dim3 grid, cudaStream_t stream)
{
    if (!nv4::detail::ensure_kernel_smem<k_qwen4_dense_nvfp4_2term_16w<ST_EF, W_STAT>>(kQwen4Dense2t16wSmemBytes)) return false;
    return pdl_launch(k_qwen4_dense_nvfp4_2term_16w<ST_EF, W_STAT>, grid, 256u, kQwen4Dense2t16wSmemBytes, stream, use_pdl,
                      tmW, tmXh, tmXl, d_wsf_T, d_xsf_T, d_xs2, d_Y, M, N, K, alpha, pdl_f, xh_disc, xl_disc, bm_done, use_h1) == cudaSuccess;
}

template <bool ST_EF, bool W_STAT>
static bool launch_dense_2t_bn256_impl(
    const CUtensorMap& tmW, const CUtensorMap& tmXh, const CUtensorMap& tmXl,
    const uint2* d_wsf_T, const uint4* d_xsf_T, const float* d_xs2,
    __nv_bfloat16* d_Y, uint32_t M, uint32_t N, uint32_t K, float alpha,
    uint32_t pdl_f, bool use_pdl, const uint8_t* xh_disc, const uint8_t* xl_disc,
    uint32_t* bm_done, uint32_t use_h1, dim3 grid, cudaStream_t stream)
{
    if (!nv4::detail::ensure_kernel_smem<k_qwen4_dense_nvfp4_2term_bn256<ST_EF, W_STAT>>(kQwen4Dense2tBn256SmemBytes)) return false;
    return pdl_launch(k_qwen4_dense_nvfp4_2term_bn256<ST_EF, W_STAT>, grid, 256u, kQwen4Dense2tBn256SmemBytes, stream, use_pdl,
                      tmW, tmXh, tmXl, d_wsf_T, d_xsf_T, d_xs2, d_Y, M, N, K, alpha, pdl_f, xh_disc, xl_disc, bm_done, use_h1) == cudaSuccess;
}

static bool try_launch_dense_2term_custom(
    const Nvfp4Act2TermView& act,
    const uint8_t*          d_w_data,
    const uint2*            d_pretransposed_wsf_T,
    float                   alpha_scale,
    __nv_bfloat16*          d_Y_bf16,
    uint32_t                N,
    uint32_t                K,
    uint32_t*               d_bm_done,
    bool                    discard_x_l2,
    uint32_t                force_bn,
    bool                    pdl_wait_upstream,
    Dense2TermGemmMode      mode,
    cudaStream_t            stream)
{
    const int mode_env = dense_2t_16w_env();
    Dense2TermGemmMode eff = mode;
    if (eff == Dense2TermGemmMode::AUTO) {
        if (force_bn != 0u) return false;
        if (mode_env == 1 || mode_env == 2)      eff = Dense2TermGemmMode::K16W;
        else if (mode_env == 3)                  eff = Dense2TermGemmMode::BN256;
        else if (mode_env == 4)                  eff = Dense2TermGemmMode::W4_WSTAT;
        else if (mode_env == 5)                  eff = Dense2TermGemmMode::W4_SNKX;
        else if (mode_env < 0)                   return false; /* SPARKLES_S35A_DENSE_2T_16W=-1 forces CORE */
        else if (act.M >= 4096u && N >= 2048u)   eff = Dense2TermGemmMode::W4_SNKX; /* S42B: qsa_q 211 TF, gdn_z 205 TF, gdn_out 210 TF! */
        else if (N == 2048u && K == 4096u && act.M >= 2048u) eff = Dense2TermGemmMode::K16W;
        else return false;
    }
    if (eff != Dense2TermGemmMode::K16W && eff != Dense2TermGemmMode::BN256 &&
        eff != Dense2TermGemmMode::W4_WSTAT && eff != Dense2TermGemmMode::W4_SNKX) return false;
    if (d_pretransposed_wsf_T == nullptr || act.M < 512u || N < 2048u || (K & 127u) != 0u || K < 128u ||
        !act.x_q_hi || !act.x_q_lo || !act.x_sf_2t_T || !act.x_scale2 || !d_w_data || !d_Y_bf16) {
        return false;
    }
    if (eff == Dense2TermGemmMode::BN256 && (N & 255u) != 0u) return false;
    if ((((reinterpret_cast<uintptr_t>(d_w_data) | reinterpret_cast<uintptr_t>(act.x_q_hi) |
           reinterpret_cast<uintptr_t>(act.x_q_lo)) & 15u) != 0u)) {
        return false;
    }
    auto& tma = nv4::detail::TmaRuntime::instance();
    CUtensorMap tmW{}, tmXh{}, tmXl{};
    const uint32_t use_h1 = nv4::h1_hints_env_enabled() ? 1u : 0u;
    const bool     w_stat = (eff != Dense2TermGemmMode::W4_SNKX) && (N <= 2048u && act.M >= 4096u);
    const CUtensorMapL2promotion w_promo =
        (eff == Dense2TermGemmMode::W4_SNKX) ? CU_TENSOR_MAP_L2_PROMOTION_L2_128B
        : ((use_h1 != 0u && !w_stat && N >= 2048u) ? CU_TENSOR_MAP_L2_PROMOTION_NONE : CU_TENSOR_MAP_L2_PROMOTION_L2_128B);
    const CUtensorMapL2promotion x_promo =
        (eff == Dense2TermGemmMode::W4_SNKX) ? CU_TENSOR_MAP_L2_PROMOTION_L2_128B
        : ((use_h1 != 0u &&  w_stat && act.M >= 2048u) ? CU_TENSOR_MAP_L2_PROMOTION_NONE : CU_TENSOR_MAP_L2_PROMOTION_L2_128B);
    if (!tma.encode_2d_u8_64xB(tmW,  d_w_data,   N,     K >> 1, 128u, w_promo) ||
        !tma.encode_2d_u8_64xB(tmXh, act.x_q_hi, act.M, K >> 1, 128u, x_promo) ||
        !tma.encode_2d_u8_64xB(tmXl, act.x_q_lo, act.M, K >> 1, 128u, x_promo)) {
        return false;
    }
    const bool use_st_ef = (mode_env != 2) && dense_2t_stcs_env() &&
                           ((static_cast<uint64_t>(act.M) * N * 2ull) >= (16ull << 20));
    const uint32_t n_bm_tiles = (act.M + 127u) >> 7;
    const bool use_disc = discard_x_l2 && nv4::l2_discard_env_enabled() && (act.M >= 512u) &&
                          (d_bm_done != nullptr) &&
                          (((reinterpret_cast<uintptr_t>(act.x_q_hi) | reinterpret_cast<uintptr_t>(act.x_q_lo)) & 127u) == 0u);
    const uint8_t* xh_disc = use_disc ? act.x_q_hi : nullptr;
    const uint8_t* xl_disc = use_disc ? act.x_q_lo : nullptr;
    uint32_t*      bm_done = use_disc ? d_bm_done : nullptr;
    if (bm_done != nullptr && !pdl_wait_upstream) {
        cudaMemsetAsync(bm_done, 0, static_cast<size_t>(n_bm_tiles) * sizeof(uint32_t), stream);
    }
    const bool     use_pdl = pdl_wait_upstream && nv4::pdl_env_enabled();
    const uint32_t pdl_f   = use_pdl ? 1u : 0u;
    if (eff == Dense2TermGemmMode::W4_SNKX) {
        const dim3     grid((N + 127u) >> 7, n_bm_tiles);
        const uint32_t grp_m = (N >= 8192u) ? 2u : 4u;
        if (use_st_ef) return launch_dense_2t_4w_snkx_impl<true >(tmW, tmXh, tmXl, d_pretransposed_wsf_T, act.x_sf_2t_T, act.x_scale2, d_Y_bf16, act.M, N, K, alpha_scale, pdl_f, use_pdl, xh_disc, xl_disc, bm_done, grp_m, grid, stream);
        return launch_dense_2t_4w_snkx_impl<false>(tmW, tmXh, tmXl, d_pretransposed_wsf_T, act.x_sf_2t_T, act.x_scale2, d_Y_bf16, act.M, N, K, alpha_scale, pdl_f, use_pdl, xh_disc, xl_disc, bm_done, grp_m, grid, stream);
    } else if (eff == Dense2TermGemmMode::W4_WSTAT) {
        const dim3 grid((N + 127u) >> 7, n_bm_tiles);
        if (use_st_ef && !w_stat) return launch_dense_2t_4w_wstat_impl<true,  false>(tmW, tmXh, tmXl, d_pretransposed_wsf_T, act.x_sf_2t_T, act.x_scale2, d_Y_bf16, act.M, N, K, alpha_scale, pdl_f, use_pdl, xh_disc, xl_disc, bm_done, use_h1, grid, stream);
        if (use_st_ef &&  w_stat) return launch_dense_2t_4w_wstat_impl<true,  true >(tmW, tmXh, tmXl, d_pretransposed_wsf_T, act.x_sf_2t_T, act.x_scale2, d_Y_bf16, act.M, N, K, alpha_scale, pdl_f, use_pdl, xh_disc, xl_disc, bm_done, use_h1, grid, stream);
        if (!use_st_ef && !w_stat) return launch_dense_2t_4w_wstat_impl<false, false>(tmW, tmXh, tmXl, d_pretransposed_wsf_T, act.x_sf_2t_T, act.x_scale2, d_Y_bf16, act.M, N, K, alpha_scale, pdl_f, use_pdl, xh_disc, xl_disc, bm_done, use_h1, grid, stream);
        return launch_dense_2t_4w_wstat_impl<false, true >(tmW, tmXh, tmXl, d_pretransposed_wsf_T, act.x_sf_2t_T, act.x_scale2, d_Y_bf16, act.M, N, K, alpha_scale, pdl_f, use_pdl, xh_disc, xl_disc, bm_done, use_h1, grid, stream);
    } else if (eff == Dense2TermGemmMode::BN256) {
        const dim3 grid((N + 255u) >> 8, n_bm_tiles);
        if (use_st_ef && !w_stat) return launch_dense_2t_bn256_impl<true,  false>(tmW, tmXh, tmXl, d_pretransposed_wsf_T, act.x_sf_2t_T, act.x_scale2, d_Y_bf16, act.M, N, K, alpha_scale, pdl_f, use_pdl, xh_disc, xl_disc, bm_done, use_h1, grid, stream);
        if (use_st_ef &&  w_stat) return launch_dense_2t_bn256_impl<true,  true >(tmW, tmXh, tmXl, d_pretransposed_wsf_T, act.x_sf_2t_T, act.x_scale2, d_Y_bf16, act.M, N, K, alpha_scale, pdl_f, use_pdl, xh_disc, xl_disc, bm_done, use_h1, grid, stream);
        if (!use_st_ef && !w_stat) return launch_dense_2t_bn256_impl<false, false>(tmW, tmXh, tmXl, d_pretransposed_wsf_T, act.x_sf_2t_T, act.x_scale2, d_Y_bf16, act.M, N, K, alpha_scale, pdl_f, use_pdl, xh_disc, xl_disc, bm_done, use_h1, grid, stream);
        return launch_dense_2t_bn256_impl<false, true >(tmW, tmXh, tmXl, d_pretransposed_wsf_T, act.x_sf_2t_T, act.x_scale2, d_Y_bf16, act.M, N, K, alpha_scale, pdl_f, use_pdl, xh_disc, xl_disc, bm_done, use_h1, grid, stream);
    } else {
        const dim3 grid((N + 127u) >> 7, n_bm_tiles);
        if (use_st_ef && !w_stat) return launch_dense_2t_16w_impl<true,  false>(tmW, tmXh, tmXl, d_pretransposed_wsf_T, act.x_sf_2t_T, act.x_scale2, d_Y_bf16, act.M, N, K, alpha_scale, pdl_f, use_pdl, xh_disc, xl_disc, bm_done, use_h1, grid, stream);
        if (use_st_ef &&  w_stat) return launch_dense_2t_16w_impl<true,  true >(tmW, tmXh, tmXl, d_pretransposed_wsf_T, act.x_sf_2t_T, act.x_scale2, d_Y_bf16, act.M, N, K, alpha_scale, pdl_f, use_pdl, xh_disc, xl_disc, bm_done, use_h1, grid, stream);
        if (!use_st_ef && !w_stat) return launch_dense_2t_16w_impl<false, false>(tmW, tmXh, tmXl, d_pretransposed_wsf_T, act.x_sf_2t_T, act.x_scale2, d_Y_bf16, act.M, N, K, alpha_scale, pdl_f, use_pdl, xh_disc, xl_disc, bm_done, use_h1, grid, stream);
        return launch_dense_2t_16w_impl<false, true >(tmW, tmXh, tmXl, d_pretransposed_wsf_T, act.x_sf_2t_T, act.x_scale2, d_Y_bf16, act.M, N, K, alpha_scale, pdl_f, use_pdl, xh_disc, xl_disc, bm_done, use_h1, grid, stream);
    }
}

bool launch_nvfp4_dense_prefill_2term_prequant_mode(
    const Nvfp4Act2TermView& act,
    const uint8_t*          d_w_data,
    const uint8_t*          d_w_block_scales,
    const uint2*            d_pretransposed_wsf_T,
    float                   alpha_scale,
    __nv_bfloat16*          d_Y_bf16,
    uint32_t                N,
    uint32_t                K,
    uint32_t*               d_bm_done,
    bool                    discard_x_l2,
    uint32_t                force_bn,
    Dense2TermGemmMode      mode,
    cudaStream_t            stream)
{
    if (try_launch_dense_2term_custom(
            act, d_w_data, d_pretransposed_wsf_T, alpha_scale, d_Y_bf16,
            N, K, d_bm_done, discard_x_l2, force_bn, false, mode, stream)) {
        return true;
    }
    nv4::DenseNvfp4WeightView wv{};
    wv.w_data              = d_w_data;
    wv.w_scale             = d_w_block_scales;
    wv.pretransposed_wsf_T = d_pretransposed_wsf_T;
    wv.row_scale           = nullptr;
    wv.alpha_scale         = alpha_scale;
    wv.N                   = N;
    wv.K                   = K;

    nv4::EpilogueStoreBf16 epi{};
    epi.Y = d_Y_bf16;

    nv4::DensePrefillConfig cfg{};
    cfg.d_wsf_T_scratch = nullptr;
    cfg.d_bn_done       = d_bm_done;
    cfg.force_bn        = (mode == Dense2TermGemmMode::CORE_BN256) ? 256u
                        : ((mode == Dense2TermGemmMode::CORE_BN128) ? 128u : force_bn);
    cfg.enable_pdl      = true;
    cfg.discard_x_l2    = discard_x_l2;
    cfg.streaming_store = dense_2t_stcs_env() && ((static_cast<uint64_t>(act.M) * N * 2ull) >= (16ull << 20));

    return nv4::launch_nvfp4_dense_prefill_2term<
        nv4::WeightScaleLayout::Swizzled128x4, nv4::EpilogueStoreBf16>(
        to_core_act(act), wv, epi, cfg, stream) == cudaSuccess;
}

bool launch_nvfp4_dense_prefill_2term_prequant(
    const Nvfp4Act2TermView& act,
    const uint8_t*          d_w_data,
    const uint8_t*          d_w_block_scales,
    const uint2*            d_pretransposed_wsf_T,
    float                   alpha_scale,
    __nv_bfloat16*          d_Y_bf16,
    uint32_t                N,
    uint32_t                K,
    uint32_t*               d_bm_done,
    bool                    discard_x_l2,
    uint32_t                force_bn,
    cudaStream_t            stream)
{
    return launch_nvfp4_dense_prefill_2term_prequant_mode(
        act, d_w_data, d_w_block_scales, d_pretransposed_wsf_T, alpha_scale, d_Y_bf16,
        N, K, d_bm_done, discard_x_l2, force_bn, Dense2TermGemmMode::AUTO, stream);
}

bool launch_nvfp4_dense_prefill_2term_bf16(
    const __nv_bfloat16*    d_X,
    const Nvfp4Act2TermView& act_scratch,
    const uint8_t*          d_w_data,
    const uint8_t*          d_w_block_scales,
    const uint2*            d_pretransposed_wsf_T,
    float                   alpha_scale,
    __nv_bfloat16*          d_Y_bf16,
    uint32_t                N,
    uint32_t                K,
    uint32_t*               d_bm_done,
    bool                    discard_x_l2,
    uint32_t                force_bn,
    cudaStream_t            stream)
{
    const int mode_16w = dense_2t_16w_env();
    if (mode_16w > 0 && force_bn == 0u && d_pretransposed_wsf_T != nullptr &&
        act_scratch.M >= 512u && N >= 2048u && (K & 127u) == 0u && K >= 128u &&
        d_X && act_scratch.x_q_hi && act_scratch.x_q_lo && act_scratch.x_sf_2t_T && act_scratch.x_scale2 &&
        d_w_data && d_Y_bf16 &&
        (((reinterpret_cast<uintptr_t>(d_w_data) | reinterpret_cast<uintptr_t>(act_scratch.x_q_hi) |
           reinterpret_cast<uintptr_t>(act_scratch.x_q_lo)) & 15u) == 0u)) {
        const bool use_disc = discard_x_l2 && nv4::l2_discard_env_enabled() && (act_scratch.M >= 512u) &&
                              (d_bm_done != nullptr) &&
                              (((reinterpret_cast<uintptr_t>(act_scratch.x_q_hi) | reinterpret_cast<uintptr_t>(act_scratch.x_q_lo)) & 127u) == 0u);
        if (use_disc) {
            const uint32_t n_bm_tiles = (act_scratch.M + 127u) >> 7;
            cudaMemsetAsync(d_bm_done, 0, static_cast<size_t>(n_bm_tiles) * sizeof(uint32_t), stream);
        }
        const bool use_pdl = nv4::pdl_env_enabled();
        if (nv4::quantize_bf16_to_nvfp4_2term(d_X, to_core_act(act_scratch), stream, use_pdl, use_pdl ? 2u : 0u) == cudaSuccess &&
            try_launch_dense_2term_custom(
                act_scratch, d_w_data, d_pretransposed_wsf_T, alpha_scale, d_Y_bf16,
                N, K, d_bm_done, discard_x_l2, force_bn, true, Dense2TermGemmMode::AUTO, stream)) {
            return true;
        }
    }
    nv4::DenseNvfp4WeightView wv{};
    wv.w_data              = d_w_data;
    wv.w_scale             = d_w_block_scales;
    wv.pretransposed_wsf_T = d_pretransposed_wsf_T;
    wv.row_scale           = nullptr;
    wv.alpha_scale         = alpha_scale;
    wv.N                   = N;
    wv.K                   = K;

    nv4::EpilogueStoreBf16 epi{};
    epi.Y = d_Y_bf16;

    nv4::DensePrefillConfig cfg{};
    cfg.d_wsf_T_scratch = nullptr;
    cfg.d_bn_done       = d_bm_done;
    cfg.force_bn        = force_bn;
    cfg.enable_pdl      = true;
    cfg.discard_x_l2    = discard_x_l2;
    cfg.streaming_store = dense_2t_stcs_env() && ((static_cast<uint64_t>(act_scratch.M) * N * 2ull) >= (16ull << 20));

    return nv4::launch_nvfp4_dense_prefill_2term<
        nv4::WeightScaleLayout::Swizzled128x4, nv4::EpilogueStoreBf16>(
        d_X, to_core_act(act_scratch), wv, epi, cfg, stream) == cudaSuccess;
}

static inline nv4::QuantizedAct1TermView to_core_act_1term(const Nvfp4Act1TermView& v) {
    nv4::QuantizedAct1TermView out{};
    out.x_q_hi     = v.x_q_hi;
    out.x_sf_1t_T  = v.x_sf_1t_T;
    out.x_sf_1t_rm = nullptr;
    out.x_scale2   = v.x_scale2;
    out.M          = v.M;
    out.K          = v.K;
    return out;
}

bool launch_quant_f16_to_nvfp4_1term(
    const __half*           d_X,
    const Nvfp4Act1TermView& dst,
    cudaStream_t            stream)
{
    if (!d_X || !dst.x_q_hi || !dst.x_sf_1t_T || !dst.x_scale2 ||
        dst.M == 0u || dst.K == 0u || (dst.K & 127u) != 0u) {
        return false;
    }
    const uint32_t n_blk16 = dst.K >> 4;
    if (n_blk16 <= 128u) {
        k_quant_f16_to_nvfp4_1term<128u><<<dst.M, 128u, 0, stream>>>(
            d_X, dst.x_q_hi, dst.x_sf_1t_T, dst.x_scale2, dst.M, dst.K);
    } else if (n_blk16 <= 192u) {
        k_quant_f16_to_nvfp4_1term<192u><<<dst.M, 192u, 0, stream>>>(
            d_X, dst.x_q_hi, dst.x_sf_1t_T, dst.x_scale2, dst.M, dst.K);
    } else {
        k_quant_f16_to_nvfp4_1term<256u><<<dst.M, 256u, 0, stream>>>(
            d_X, dst.x_q_hi, dst.x_sf_1t_T, dst.x_scale2, dst.M, dst.K);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool launch_nvfp4_dense_prefill_1term_prequant(
    const Nvfp4Act1TermView& act,
    const uint8_t*          d_w_data,
    const uint8_t*          d_w_block_scales,
    const uint2*            d_pretransposed_wsf_T,
    float                   alpha_scale,
    __nv_bfloat16*          d_Y_bf16,
    uint32_t                N,
    uint32_t                K,
    uint32_t*               d_bm_done,
    bool                    discard_x_l2,
    uint32_t                force_bn,
    cudaStream_t            stream)
{
    nv4::DenseNvfp4WeightView wv{};
    wv.w_data              = d_w_data;
    wv.w_scale             = d_w_block_scales;
    wv.pretransposed_wsf_T = d_pretransposed_wsf_T;
    wv.row_scale           = nullptr;
    wv.alpha_scale         = alpha_scale;
    wv.N                   = N;
    wv.K                   = K;

    nv4::EpilogueStoreBf16 epi{};
    epi.Y = d_Y_bf16;

    nv4::DensePrefillConfig cfg{};
    cfg.d_wsf_T_scratch = nullptr;
    cfg.d_bn_done       = d_bm_done;
    cfg.force_bn        = force_bn;
    cfg.enable_pdl      = true;
    cfg.discard_x_l2    = discard_x_l2;
    cfg.streaming_store = false;

    return nv4::launch_nvfp4_dense_prefill_1term<
        nv4::WeightScaleLayout::Swizzled128x4, nv4::EpilogueStoreBf16>(
        to_core_act_1term(act), wv, epi, cfg, stream) == cudaSuccess;
}

bool launch_nvfp4_dense_prefill_1term_bf16(
    const __nv_bfloat16*    d_X,
    const Nvfp4Act1TermView& act_scratch,
    const uint8_t*          d_w_data,
    const uint8_t*          d_w_block_scales,
    const uint2*            d_pretransposed_wsf_T,
    float                   alpha_scale,
    __nv_bfloat16*          d_Y_bf16,
    uint32_t                N,
    uint32_t                K,
    uint32_t*               d_bm_done,
    bool                    discard_x_l2,
    uint32_t                force_bn,
    cudaStream_t            stream)
{
    nv4::DenseNvfp4WeightView wv{};
    wv.w_data              = d_w_data;
    wv.w_scale             = d_w_block_scales;
    wv.pretransposed_wsf_T = d_pretransposed_wsf_T;
    wv.row_scale           = nullptr;
    wv.alpha_scale         = alpha_scale;
    wv.N                   = N;
    wv.K                   = K;

    nv4::EpilogueStoreBf16 epi{};
    epi.Y = d_Y_bf16;

    nv4::DensePrefillConfig cfg{};
    cfg.d_wsf_T_scratch = nullptr;
    cfg.d_bn_done       = d_bm_done;
    cfg.force_bn        = force_bn;
    cfg.enable_pdl      = true;
    cfg.discard_x_l2    = discard_x_l2;
    cfg.streaming_store = false;

    return nv4::launch_nvfp4_dense_prefill_1term<
        nv4::WeightScaleLayout::Swizzled128x4, nv4::EpilogueStoreBf16>(
        d_X, to_core_act_1term(act_scratch), wv, epi, cfg, stream) == cudaSuccess;
}

static inline int moe_1term_mode_env() {
    static const int val = []() -> int {
        const char* v = std::getenv("SPARKLES_MOE_1TERM_MODE");
        if (!v || v[0] == '\0') return 2; /* Sprint 30C+30E Fidelity-gated default: fixed TMA SWIZZLE_64B 1-term gate_up + down (s2=0.125, L2..L38, T>=512) */
        char* end = nullptr;
        const long p = std::strtol(v, &end, 10);
        if (end == v || p <= 0) return 0;
        return (p >= 2) ? 2 : 1;
    }();
    return val;
}

static inline uint32_t moe_1term_min_t_env() {
    static const uint32_t val = []() -> uint32_t {
        const char* v = std::getenv("SPARKLES_MOE_1TERM_MIN_T");
        if (!v || v[0] == '\0') return 512u; /* Compute-bound prefill chunks only; preserves 2-term short-prompt exactness */
        char* end = nullptr;
        const long p = std::strtol(v, &end, 10);
        if (end == v || p < 0) return 512u;
        return static_cast<uint32_t>(p);
    }();
    return val;
}

static inline uint32_t moe_1term_start_layer_env() {
    static const uint32_t val = []() -> uint32_t {
        const char* v = std::getenv("SPARKLES_MOE_1TERM_START_LAYER");
        if (!v || v[0] == '\0') return 2u; /* Sprint 40E fidelity+parity certified: L2..L38 achieves 5/5 32K<=0.6190 (mean 0.61753), bit-exact short 1.326873 & 16/16 Test 9C */
        char* end = nullptr;
        const long p = std::strtol(v, &end, 10);
        if (end == v || p < 0) return 2u;
        return static_cast<uint32_t>(p);
    }();
    return val;
}

static inline uint32_t moe_1term_end_layer_env() {
    static const uint32_t val = []() -> uint32_t {
        const char* v = std::getenv("SPARKLES_MOE_1TERM_END_LAYER");
        if (!v || v[0] == '\0') return 38u; /* Sprint 40E fidelity certified: L39 stays exact 2-term MoE (L2..L39 pushed 32K mean to 0.61925, max 0.62150) */
        char* end = nullptr;
        const long p = std::strtol(v, &end, 10);
        if (end == v || p < 0) return 38u;
        return static_cast<uint32_t>(p);
    }();
    return val;
}

static inline bool moe_down_bn256_env() {
    static const bool val = []() -> bool {
        const char* v = std::getenv("SPARKLES_MOE_DOWN_BN256");
        if (!v || v[0] == '\0') return true;
        return std::strcmp(v, "0") != 0 && std::strcmp(v, "false") != 0 &&
               std::strcmp(v, "FALSE") != 0 && std::strcmp(v, "off") != 0;
    }();
    return val;
}

static inline uint32_t moe_down_bm_env() {
    static const uint32_t val = []() -> uint32_t {
        const char* v = std::getenv("SPARKLES_MOE_DOWN_BM");
        if (!v || v[0] == '\0') return 0u;
        char* end = nullptr;
        const long p = std::strtol(v, &end, 10);
        if (end == v || (p != 64 && p != 128)) return 0u;
        return static_cast<uint32_t>(p);
    }();
    return val;
}

static inline bool s33a_moe_opt_env() {
    static const bool val = []() -> bool {
        const char* v = std::getenv("SPARKLES_S33A_MOE_OPT");
        if (!v || v[0] == '\0') return true;
        return std::strcmp(v, "0") != 0 && std::strcmp(v, "false") != 0 &&
               std::strcmp(v, "FALSE") != 0 && std::strcmp(v, "off") != 0;
    }();
    return val;
}

/* ============================================================================
 * 2B. Sprint 33A Qwen4-Specialized 1-Term MoE Down Fast Path:
 *   - Eliminates Stage-1 32 MiB DRAM acc_zero write + Stage-3 32 MiB DRAM RFO!
 *   - Per-H-band (8 MiB < 24 MiB L2) L2::evict_last 256-bit zeroer immediately
 *     before each band's BN=256 TMA Down kernel (PDL-chained, ~5 us L2 write).
 *   - Fixes sm121_nvfp4_prefill.cuh's hband_n256>0 evict_w=true L2-thrash bug:
 *     non-final tiles of multi-tile experts keep w_down[e] in L2 (evict_normal),
 *     final tile of each expert uses L2::evict_first.
 *   - Final band uses L2::evict_first on mid_q_hi so Band 3's 8 MiB acc_f32
 *     stays hot in L2 for k_moe_bf16_reduce_hc_norm_quant_inject_prefill.
 *   - 2-CTA/SM occupancy for BM=64 (41 KiB SMEM), 1-CTA/SM for BM=128 (68 KiB).
 * ============================================================================ */

static __device__ __forceinline__ void st_evict_last_zero_256b(void* dst, uint64_t pol) {
#if SPARKLES_HAS_L2_CACHE_HINT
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

static __global__ void __launch_bounds__(256) k_qwen4_zero_f32_l2_hot(
    float* __restrict__ dst,
    uint64_t n_vec8,
    uint32_t use_l2_hints,
    uint32_t pdl_flags)
{
    const uint64_t el_pol = (use_l2_hints != 0u) ? moe_hc_l2_evict_last_policy() : 0ull;
    const uint64_t stride = static_cast<uint64_t>(gridDim.x) * 256ull;
    for (uint64_t i = static_cast<uint64_t>(blockIdx.x) * 256ull + threadIdx.x; i < n_vec8; i += stride) {
        if (use_l2_hints != 0u) {
            st_evict_last_zero_256b(dst + i * 8ull, el_pol);
        } else {
            const uint4 zv = make_uint4(0u, 0u, 0u, 0u);
            uint4* p = reinterpret_cast<uint4*>(dst + i * 8ull);
            p[0] = zv;
            p[1] = zv;
        }
    }
    /* Wait for predecessor (disjoint k_gu or prev band) before signaling dependent band's Down kernel. */
    nv4::detail::pdl_wait_flags(pdl_flags);
    nv4::detail::pdl_signal_flags(pdl_flags);
}

static inline int moe_down_acc_f16_env() {
    static const int val = []() -> int {
        const char* v = std::getenv("SPARKLES_MOE_DOWN_ACC_F16");
        if (!v || v[0] == '\0') return 2; /* S34C/S35A GB10-optimal default: <= 8 MiB/band prescaled FP16 (L8..L38) */
        char* end = nullptr;
        const long p = std::strtol(v, &end, 10);
        if (end == v || p <= 0) return 0; /* 0 = <=8 MiB/band FP32 baseline */
        return (p >= 2) ? 2 : 1;          /* 1 = <=16 MiB FP16; 2 = <=8 MiB/band FP16 (L2-sweet-spot!) */
    }();
    return val;
}

static inline uint32_t moe_down_acc_f16_start_layer_env() {
    static const uint32_t val = []() -> uint32_t {
        const char* v = std::getenv("SPARKLES_MOE_DOWN_ACC_F16_START_LAYER");
        if (!v || v[0] == '\0') return 4u; /* S35E Pareto lock: exact FP32 on sensitive L2..L3 + 0.5f prescale L4..L38 */
        char* end = nullptr;
        const long p = std::strtol(v, &end, 10);
        if (end == v || p < 0) return 4u;
        return static_cast<uint32_t>(p);
    }();
    return val;
}

static inline uint32_t moe_down_acc_f16_end_layer_env() {
    static const uint32_t val = []() -> uint32_t {
        const char* v = std::getenv("SPARKLES_MOE_DOWN_ACC_F16_END_LAYER");
        if (!v || v[0] == '\0') return 38u; /* S40A safety lock: keep L39 exact FP32 acc even if 1-term MoE runs on L39! */
        char* end = nullptr;
        const long p = std::strtol(v, &end, 10);
        if (end == v || p < 0) return 38u;
        return static_cast<uint32_t>(p);
    }();
    return val;
}

static inline bool s40a_simple_red_vec8_env() {
    static const bool val = []() -> bool {
        const char* v = std::getenv("SPARKLES_S40A_SIMPLE_RED_VEC8");
        if (!v || v[0] == '\0') return true;
        return std::strcmp(v, "0") != 0 && std::strcmp(v, "false") != 0 && std::strcmp(v, "off") != 0;
    }();
    return val;
}

static inline float moe_down_acc_f16_prescale_env() {
    static const float val = []() -> float {
        const char* v = std::getenv("SPARKLES_MOE_DOWN_ACC_F16_PRESCALE");
        if (!v || v[0] == '\0') return 0.5f; /* S35A/S35E default: 4x tighter than 0.125f, safe up to 131K, cuts subnormal drift */
        char* end = nullptr;
        const float p = std::strtof(v, &end);
        if (end == v || !(p >= 0.0625f && p <= 4.0f)) return 0.5f;
        return p;
    }();
    return val;
}

static inline int s35a_moe_opt_env() {
    static const int val = []() -> int {
        const char* v = std::getenv("SPARKLES_S35A_MOE_OPT");
        if (!v || v[0] == '\0') return 8; /* S38A verified: 8=BM=128 3-stage GU + 16w/SM 3-stage BN128 Down (bit-exact vs 2, faster at M=4096 & M=8192!) */
        char* end = nullptr;
        const long p = std::strtol(v, &end, 10);
        if (end == v || p <= 0) return 0;
        return static_cast<int>(p);
    }();
    return val;
}

static inline bool s38a_fused_build_quant_env() {
    static const bool val = []() -> bool {
        const char* v = std::getenv("SPARKLES_S38A_FUSED_BUILD_QUANT");
        if (!v || v[0] == '\0') return true; /* S38A co-scheduled build_and_scatter (CTA 0) + 2-tok/CTA 1-term quant_x (CTAs 1..ceil(M/2)) */
        return std::strcmp(v, "0") != 0 && std::strcmp(v, "false") != 0 && std::strcmp(v, "off") != 0;
    }();
    return val;
}

static inline bool moe_hc_nqi_v2_env() {
    static const bool val = []() -> bool {
        const char* v = std::getenv("SPARKLES_HC_NQI_V2");
        if (!v || v[0] == '\0') return true; /* S37A double-buffered s_moe[2]/s_ss[2]/s_mx[2]/s_inj[2], 3 barriers/tok vs 4, bit-exact (-17 ms/32K!) */
        return std::strcmp(v, "0") != 0 && std::strcmp(v, "false") != 0 && std::strcmp(v, "off") != 0;
    }();
    return val;
}

static inline bool moe_build_v2_env() {
    static const bool val = []() -> bool {
        const char* v = std::getenv("SPARKLES_S37A_MOE_BUILD_V2");
        if (!v || v[0] == '\0') return true; /* S37A fast E<=256 256-elem bitonic build+scatter (100% bit-exact) */
        return std::strcmp(v, "0") != 0 && std::strcmp(v, "false") != 0 && std::strcmp(v, "off") != 0;
    }();
    return val;
}

/* S37A Fast Qwen4 E<=256 Single-CTA Histogram + 256-elem Bitonic Sort + Tile Builder + Scatter.
 * Cuts bitonic syncs from 45 (512-elem) to 36 (256-elem) and uses 256-thread histogram/scatter. */
template <uint32_t BM>
static __global__ void __launch_bounds__(256) k_qwen4_moe_build_and_scatter_e256(
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    nv4::MoeTileMeta* __restrict__ d_tiles,
    uint32_t* __restrict__ d_num_tiles,
    int32_t* __restrict__ d_sorted_tok,
    float* __restrict__ d_sorted_w,
    uint32_t P,
    uint32_t top_k,
    uint32_t E,
    uint32_t pdl_flags,
    bool sort_desc)
{
    nv4::detail::pdl_signal_flags(pdl_flags);

    __shared__ uint32_t s_counts[256];
    __shared__ uint32_t s_write_pos[256];
    __shared__ uint32_t s_key[256];
    __shared__ uint32_t s_warp_c[8];
    __shared__ uint32_t s_warp_nt[8];

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    s_counts[tid] = 0u;
    __syncthreads();

    const bool vec4 = (((reinterpret_cast<uintptr_t>(topk_ids) | reinterpret_cast<uintptr_t>(topk_weights)) & 15u) == 0u);
    const uint32_t P4 = vec4 ? (P & ~3u) : 0u;
    if (P4 > 0u) {
        const int4* ids4 = reinterpret_cast<const int4*>(topk_ids);
        for (uint32_t p4 = tid; p4 < (P4 >> 2); p4 += 256u) {
            const int4 v = ids4[p4];
            if (static_cast<uint32_t>(v.x) < E) atomicAdd(&s_counts[static_cast<uint32_t>(v.x)], 1u);
            if (static_cast<uint32_t>(v.y) < E) atomicAdd(&s_counts[static_cast<uint32_t>(v.y)], 1u);
            if (static_cast<uint32_t>(v.z) < E) atomicAdd(&s_counts[static_cast<uint32_t>(v.z)], 1u);
            if (static_cast<uint32_t>(v.w) < E) atomicAdd(&s_counts[static_cast<uint32_t>(v.w)], 1u);
        }
    }
    for (uint32_t p = P4 + tid; p < P; p += 256u) {
        const uint32_t e = static_cast<uint32_t>(topk_ids[p]);
        if (e < E) atomicAdd(&s_counts[e], 1u);
    }
    __syncthreads();

    uint32_t orig_e = tid;
    if (sort_desc) {
        s_key[tid] = (tid < E) ? ((s_counts[tid] << 9) | (256u + (255u - tid))) : 0u;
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
        if (tid < E) orig_e = 255u - (s_key[tid] & 255u);
    }

    const uint32_t c  = (tid < E) ? s_counts[orig_e] : 0u;
    const uint32_t nt = (c + BM - 1u) / BM;
    uint32_t wc = c, wnt = nt;
    #pragma unroll
    for (uint32_t off = 1u; off < 32u; off <<= 1) {
        const uint32_t pc  = __shfl_up_sync(0xffffffffu, wc,  off);
        const uint32_t pnt = __shfl_up_sync(0xffffffffu, wnt, off);
        if (lane >= off) { wc += pc; wnt += pnt; }
    }
    if (lane == 31u) {
        s_warp_c[warp]  = wc;
        s_warp_nt[warp] = wnt;
    }
    __syncthreads();

    if (warp == 0u) {
        uint32_t bc  = (lane < 8u) ? s_warp_c[lane]  : 0u;
        uint32_t bnt = (lane < 8u) ? s_warp_nt[lane] : 0u;
        const uint32_t b0c = bc, b0nt = bnt;
        #pragma unroll
        for (uint32_t off = 1u; off < 8u; off <<= 1) {
            const uint32_t pc  = __shfl_up_sync(0xffffffffu, bc,  off);
            const uint32_t pnt = __shfl_up_sync(0xffffffffu, bnt, off);
            if (lane >= off) { bc += pc; bnt += pnt; }
        }
        if (lane < 8u) {
            s_warp_c[lane]  = bc  - b0c;
            s_warp_nt[lane] = bnt - b0nt;
        }
    }
    __syncthreads();

    const uint32_t tok_off  = (wc  - c)  + s_warp_c[warp];
    const uint32_t tile_off = (wnt - nt) + s_warp_nt[warp];
    if (tid < E) {
        s_write_pos[orig_e] = tok_off;
        if (c > 0u) {
            uint32_t t_idx = tile_off;
            for (uint32_t off = 0u; off < c; off += BM) {
                const uint32_t rem     = c - off;
                const uint32_t bsz     = (rem < BM) ? rem : BM;
                const bool     is_last = (off + BM >= c);
                d_tiles[t_idx].expert    = static_cast<uint16_t>(orig_e | (is_last ? 0x8000u : 0u));
                d_tiles[t_idx].tok_cnt   = static_cast<uint16_t>(bsz);
                d_tiles[t_idx].tok_start = tok_off + off;
                d_tiles[t_idx].done_cnt  = 0u;
                d_tiles[t_idx]._pad      = 0u;
                ++t_idx;
            }
        }
    }
    if (tid == E - 1u) {
        d_num_tiles[0] = tile_off + nt;
        d_num_tiles[1] = 0u;
        d_num_tiles[2] = 0u;
        d_num_tiles[3] = 0u;
    }
    __syncthreads();

    const bool pow2_k = ((top_k & (top_k - 1u)) == 0u);
    const uint32_t k_shift = pow2_k ? static_cast<uint32_t>(__ffs(static_cast<int>(top_k)) - 1) : 0u;
    if (P4 > 0u) {
        const int4*   ids4 = reinterpret_cast<const int4*>(topk_ids);
        const float4* wts4 = reinterpret_cast<const float4*>(topk_weights);
        for (uint32_t p4 = tid; p4 < (P4 >> 2); p4 += 256u) {
            const int4   iv = ids4[p4];
            const float4 wv = wts4[p4];
            const uint32_t p0 = p4 << 2;
            const uint32_t es[4] = {static_cast<uint32_t>(iv.x), static_cast<uint32_t>(iv.y),
                                    static_cast<uint32_t>(iv.z), static_cast<uint32_t>(iv.w)};
            const float    ws[4] = {wv.x, wv.y, wv.z, wv.w};
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                if (es[j] < E) {
                    const uint32_t dst = atomicAdd(&s_write_pos[es[j]], 1u);
                    d_sorted_tok[dst] = static_cast<int32_t>(pow2_k ? ((p0 + j) >> k_shift) : ((p0 + j) / top_k));
                    d_sorted_w[dst]   = ws[j];
                }
            }
        }
    }
    for (uint32_t p = P4 + tid; p < P; p += 256u) {
        const uint32_t e = static_cast<uint32_t>(topk_ids[p]);
        if (e < E) {
            const uint32_t dst = atomicAdd(&s_write_pos[e], 1u);
            d_sorted_tok[dst] = static_cast<int32_t>(pow2_k ? (p >> k_shift) : (p / top_k));
            d_sorted_w[dst]   = topk_weights[p];
        }
    }
}

/* S38A Co-Scheduled Build-Tiles (blockIdx.x == 0 on SM 0) + 2-Tokens/CTA 1-Term Quant-X (blockIdx.x >= 1 on SMs 1..47):
 *   - Eliminates Stage 0 -> Stage 1 PDL serialization (100% hides 62-120 us build_and_scatter behind quant_x!),
 *   - Uses 256-bit evict_first loads on BF16 d_X and L2::evict_last stores on X_q_1t / X_sf_1t,
 *   - 100% bit-exact with k_qwen4_moe_build_and_scatter_e256<BM> + k_quant_x_moe_nvfp4_2term_zero_acc<128, true>! */
template <uint32_t BM>
static __global__ void __launch_bounds__(256) k_qwen4_moe_build_and_quant_x_1term_e256(
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    nv4::MoeTileMeta* __restrict__ d_tiles,
    uint32_t* __restrict__ d_num_tiles,
    int32_t* __restrict__ d_sorted_tok,
    float* __restrict__ d_sorted_w,
    uint32_t P,
    uint32_t top_k,
    uint32_t E,
    bool sort_desc,
    const __nv_bfloat16* __restrict__ X,
    uint8_t* __restrict__ X_q_1t,
    uint2* __restrict__ X_sf_1t,
    float* __restrict__ X_scale2,
    uint32_t M,
    uint32_t H,
    uint32_t use_l2_hints,
    uint32_t pdl_flags)
{
    const uint32_t tid = threadIdx.x;
    if (blockIdx.x == 0u) {
        __shared__ uint32_t s_counts[256];
        __shared__ uint32_t s_write_pos[256];
        __shared__ uint32_t s_key[256];
        __shared__ uint32_t s_warp_c[8];
        __shared__ uint32_t s_warp_nt[8];

        const uint32_t warp = tid >> 5;
        const uint32_t lane = tid & 31u;
        s_counts[tid] = 0u;
        __syncthreads();

        const bool vec4 = (((reinterpret_cast<uintptr_t>(topk_ids) | reinterpret_cast<uintptr_t>(topk_weights)) & 15u) == 0u);
        const uint32_t P4 = vec4 ? (P & ~3u) : 0u;
        if (P4 > 0u) {
            const int4* ids4 = reinterpret_cast<const int4*>(topk_ids);
            for (uint32_t p4 = tid; p4 < (P4 >> 2); p4 += 256u) {
                const int4 v = ids4[p4];
                if (static_cast<uint32_t>(v.x) < E) atomicAdd(&s_counts[static_cast<uint32_t>(v.x)], 1u);
                if (static_cast<uint32_t>(v.y) < E) atomicAdd(&s_counts[static_cast<uint32_t>(v.y)], 1u);
                if (static_cast<uint32_t>(v.z) < E) atomicAdd(&s_counts[static_cast<uint32_t>(v.z)], 1u);
                if (static_cast<uint32_t>(v.w) < E) atomicAdd(&s_counts[static_cast<uint32_t>(v.w)], 1u);
            }
        }
        for (uint32_t p = P4 + tid; p < P; p += 256u) {
            const uint32_t e = static_cast<uint32_t>(topk_ids[p]);
            if (e < E) atomicAdd(&s_counts[e], 1u);
        }
        __syncthreads();

        uint32_t orig_e = tid;
        if (sort_desc) {
            s_key[tid] = (tid < E) ? ((s_counts[tid] << 9) | (256u + (255u - tid))) : 0u;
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
            if (tid < E) orig_e = 255u - (s_key[tid] & 255u);
        }

        const uint32_t c  = (tid < E) ? s_counts[orig_e] : 0u;
        const uint32_t nt = (c + BM - 1u) / BM;
        uint32_t wc = c, wnt = nt;
        #pragma unroll
        for (uint32_t off = 1u; off < 32u; off <<= 1) {
            const uint32_t pc  = __shfl_up_sync(0xffffffffu, wc,  off);
            const uint32_t pnt = __shfl_up_sync(0xffffffffu, wnt, off);
            if (lane >= off) { wc += pc; wnt += pnt; }
        }
        if (lane == 31u) {
            s_warp_c[warp]  = wc;
            s_warp_nt[warp] = wnt;
        }
        __syncthreads();

        if (warp == 0u) {
            uint32_t bc  = (lane < 8u) ? s_warp_c[lane]  : 0u;
            uint32_t bnt = (lane < 8u) ? s_warp_nt[lane] : 0u;
            const uint32_t b0c = bc, b0nt = bnt;
            #pragma unroll
            for (uint32_t off = 1u; off < 8u; off <<= 1) {
                const uint32_t pc  = __shfl_up_sync(0xffffffffu, bc,  off);
                const uint32_t pnt = __shfl_up_sync(0xffffffffu, bnt, off);
                if (lane >= off) { bc += pc; bnt += pnt; }
            }
            if (lane < 8u) {
                s_warp_c[lane]  = bc  - b0c;
                s_warp_nt[lane] = bnt - b0nt;
            }
        }
        __syncthreads();

        const uint32_t tok_off  = (wc  - c)  + s_warp_c[warp];
        const uint32_t tile_off = (wnt - nt) + s_warp_nt[warp];
        if (tid < E) {
            s_write_pos[orig_e] = tok_off;
            if (c > 0u) {
                uint32_t t_idx = tile_off;
                for (uint32_t off = 0u; off < c; off += BM) {
                    const uint32_t rem     = c - off;
                    const uint32_t bsz     = (rem < BM) ? rem : BM;
                    const bool     is_last = (off + BM >= c);
                    d_tiles[t_idx].expert    = static_cast<uint16_t>(orig_e | (is_last ? 0x8000u : 0u));
                    d_tiles[t_idx].tok_cnt   = static_cast<uint16_t>(bsz);
                    d_tiles[t_idx].tok_start = tok_off + off;
                    d_tiles[t_idx].done_cnt  = 0u;
                    d_tiles[t_idx]._pad      = 0u;
                    ++t_idx;
                }
            }
        }
        if (tid == E - 1u) {
            d_num_tiles[0] = tile_off + nt;
            d_num_tiles[1] = 0u;
            d_num_tiles[2] = 0u;
            d_num_tiles[3] = 0u;
        }
        __syncthreads();

        const bool pow2_k = ((top_k & (top_k - 1u)) == 0u);
        const uint32_t k_shift = pow2_k ? static_cast<uint32_t>(__ffs(static_cast<int>(top_k)) - 1) : 0u;
        if (P4 > 0u) {
            const int4*   ids4 = reinterpret_cast<const int4*>(topk_ids);
            const float4* wts4 = reinterpret_cast<const float4*>(topk_weights);
            for (uint32_t p4 = tid; p4 < (P4 >> 2); p4 += 256u) {
                const int4   iv = ids4[p4];
                const float4 wv = wts4[p4];
                const uint32_t p0 = p4 << 2;
                const uint32_t es[4] = {static_cast<uint32_t>(iv.x), static_cast<uint32_t>(iv.y),
                                        static_cast<uint32_t>(iv.z), static_cast<uint32_t>(iv.w)};
                const float    ws[4] = {wv.x, wv.y, wv.z, wv.w};
                #pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    if (es[j] < E) {
                        const uint32_t dst = atomicAdd(&s_write_pos[es[j]], 1u);
                        d_sorted_tok[dst] = static_cast<int32_t>(pow2_k ? ((p0 + j) >> k_shift) : ((p0 + j) / top_k));
                        d_sorted_w[dst]   = ws[j];
                    }
                }
            }
        }
        for (uint32_t p = P4 + tid; p < P; p += 256u) {
            const uint32_t e = static_cast<uint32_t>(topk_ids[p]);
            if (e < E) {
                const uint32_t dst = atomicAdd(&s_write_pos[e], 1u);
                d_sorted_tok[dst] = static_cast<int32_t>(pow2_k ? (p >> k_shift) : (p / top_k));
                d_sorted_w[dst]   = topk_weights[p];
            }
        }
        nv4::detail::pdl_signal_flags(pdl_flags);
        return;
    }

    const uint32_t half_cta = tid >> 7;        /* 0..1 -> 2 tokens per 256-thread CTA! */
    const uint32_t ltid     = tid & 127u;      /* 0..127 -> 16-elem blocks across H<=2048 */
    const uint32_t tok      = ((blockIdx.x - 1u) << 1) + half_cta;
    const uint32_t n_blk16  = H >> 4;
    const uint32_t n_k128   = H >> 7;
    const bool     active   = (tok < M) && (ltid < n_blk16);
    const uint64_t ef_pol   = l2_evict_first_policy();
    const uint64_t el_pol   = (use_l2_hints != 0u) ? moe_hc_l2_evict_last_policy() : 0ull;
    const bool     a32      = ((reinterpret_cast<uintptr_t>(X) & 31u) == 0u);

    __shared__ float s_wmax[2][4];
    uint4 u0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 u1 = make_uint4(0u, 0u, 0u, 0u);
    float bmax_hi = 0.0f;
    if (active) {
        const __nv_bfloat16* x_row = X + static_cast<size_t>(tok) * H;
        const uint4* src = reinterpret_cast<const uint4*>(x_row + static_cast<size_t>(ltid) * 16u);
        if (a32) {
            ld_evict_first_256b_u8(src, ef_pol, u0, u1);
        } else {
            u0 = ld_evict_first_u4(src, ef_pol);
            u1 = ld_evict_first_u4(src + 1, ef_pol);
        }
        const uint32_t m0 = nv4::detail::bf16x2_max(nv4::detail::bf16x2_absmax(u0.x, u0.y),
                                                    nv4::detail::bf16x2_absmax(u0.z, u0.w));
        const uint32_t m1 = nv4::detail::bf16x2_max(nv4::detail::bf16x2_absmax(u1.x, u1.y),
                                                    nv4::detail::bf16x2_absmax(u1.z, u1.w));
        const uint32_t mm = nv4::detail::bf16x2_max(m0, m1);
        bmax_hi = fmaxf(bf16x2_lo_f32(mm), bf16x2_hi_f32(mm));
    }
    const float wmax = warp_max(bmax_hi);
    if ((ltid & 31u) == 0u) s_wmax[half_cta][ltid >> 5] = wmax;
    __syncthreads();

    float tok_amax = fmaxf(fmaxf(s_wmax[half_cta][0], s_wmax[half_cta][1]),
                           fmaxf(s_wmax[half_cta][2], s_wmax[half_cta][3]));
    const float x_scale2     = (tok_amax > 0.0f) ? (tok_amax * (1.0f / (448.0f * 6.0f))) : 1.0f;
    const float inv_xs2_div6 = (tok_amax > 0.0f) ? (448.0f * fast_rcp_f32(tok_amax)) : 0.0f;
    if (tok < M && ltid == 0u) X_scale2[tok] = x_scale2;

    uint8_t sf_hi = 0u;
    if (active) {
        const uint32_t k128 = ltid >> 3;
        const uint32_t sub8 = ltid & 7u;
        uint2 qh;
        nv4::detail::quant_block16_1term_bf16(u0, u1, bmax_hi, x_scale2, inv_xs2_div6, qh, sf_hi);
        const size_t base = static_cast<size_t>(tok) * (H >> 1) + static_cast<size_t>(k128) * 64u;
        uint8_t* dst_q = X_q_1t + base + static_cast<size_t>(sub8) * 8u;
        if (use_l2_hints != 0u) {
            moe_hc_st_evict_last_u2(dst_q, el_pol, qh);
        } else {
            *reinterpret_cast<uint2*>(dst_q) = qh;
        }
    }
    const uint32_t hi_u = static_cast<uint32_t>(sf_hi);
    const uint32_t h01  = hi_u | (__shfl_xor_sync(0xffffffffu, hi_u, 1) << 8);
    const uint32_t h03  = h01  | (__shfl_xor_sync(0xffffffffu, h01,  2) << 16);
    const uint32_t h47  = __shfl_xor_sync(0xffffffffu, h03, 4);
    if (active && (ltid & 7u) == 0u) {
        uint2* dst_sf = &X_sf_1t[static_cast<size_t>(tok) * n_k128 + (ltid >> 3)];
        if (use_l2_hints != 0u) {
            moe_hc_st_evict_last_u2(dst_sf, el_pol, make_uint2(h03, h47));
        } else {
            *dst_sf = make_uint2(h03, h47);
        }
    }
    nv4::detail::pdl_signal_flags(pdl_flags);
}

static inline bool moe_gu_w_no_l2_promo_env() {
    static const bool val = []() -> bool {
        const char* v = std::getenv("SPARKLES_MOE_GU_W_NO_L2_PROMO");
        if (!v || v[0] == '\0') return true;
        return std::strcmp(v, "0") != 0 && std::strcmp(v, "false") != 0 &&
               std::strcmp(v, "FALSE") != 0 && std::strcmp(v, "off") != 0;
    }();
    return val;
}

/* Sprint 35A: Qwen4-Specialized 1-Term MoE Gate+Up+SwiGLU+MidQuant (3-stage TMA W + 3-stage cp.async X).
 * - Supports BM=128 (2 CTAs/SM, 16 warps/SM, REG<=128) and BM=192 (1 CTA/SM, -33% tiles & -33% W TMA loads!).
 * - Per-half-batch 17 KiB s_ep[64][68] keeps total SMEM <= 41 KiB even with 3-stage W+X.
 * - Issues W[k128+2] before mbar_wait, keeps 2 X gathers in-flight (cp_async_wait<1>), uses L2::evict_first
 *   on final-tile w_gate_scale/w_up_scale, and MUFU.TANH SwiGLU. */
static constexpr uint32_t kQwen4MoeGu3sSmemBytes = 42496u; /* <= 49.4 KiB -> fits 2 CTAs/SM */

template <uint32_t BM, bool DUAL_L2 = false, bool STREAM_MID = false>
static __global__ void __launch_bounds__(256, (BM == 128u) ? 2 : 1)
k_qwen4_moe_gate_up_1term_3s(
    const __grid_constant__ CUtensorMap tmapW0,
    const __grid_constant__ CUtensorMap tmapW1,
    const __grid_constant__ CUtensorMap tmapW0_keep,
    const __grid_constant__ CUtensorMap tmapW1_keep,
    const uint8_t* __restrict__ x_q_1t,
    const uint2* __restrict__ x_sf_1t,
    const float* __restrict__ x_scale2,
    const uint8_t* __restrict__ w_gate_scale,
    const uint8_t* __restrict__ w_up_scale,
    const float* __restrict__ w_gate_sc,
    const float* __restrict__ w_up_sc,
    nv4::MoeTileMeta* __restrict__ d_tiles,
    uint32_t* __restrict__ d_num_tiles,
    const int32_t* __restrict__ d_sorted_tok,
    uint8_t* __restrict__ mid_q_hi,
    uint32_t* __restrict__ mid_sf_u1,
    uint32_t H,
    uint32_t I,
    size_t gate_scale_exp_stride,
    size_t up_scale_exp_stride,
    float mid_scale2,
    uint32_t x_disc_lines,
    uint32_t pdl_flags,
    uint32_t use_l2_hints)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    static_assert(BM == 128u || BM == 192u || BM == 256u, "BM must be 128, 192, or 256");
    const uint32_t tid = threadIdx.x;
    extern __shared__ __align__(1024) uint8_t dsm[];
    struct Sm {
        union {
            struct {
                alignas(128) uint4 s_w[3][128][4];   /* 24,576 B (3-stage TMA SWIZZLE_64B) */
                alignas(128) uint4 s_xh[3][64][4];   /* 12,288 B (3-stage cp.async X) */
                alignas(16)  uint2 s_xsf[3][64];     /*  1,536 B (3-stage cp.async X sf) */
            } p;
            alignas(128) float s_ep[64][68];         /* 17,408 B (per-half-batch epilogue!) */
        } u;
        uint32_t s_toks[BM];
        float    s_xsc[BM];
        uint32_t s_gw_row;
        uint32_t s_tok_start;
        uint32_t s_num_tiles;
        uint32_t s_is_last;
        uint32_t s_keep_w;
        uint64_t s_w_pol;
        uint64_t mb[3];
    };
    static_assert(sizeof(Sm) <= kQwen4MoeGu3sSmemBytes, "Qwen4 MoE Gate+Up 3s SMEM exceeds budget");
    Sm& sm = *reinterpret_cast<Sm*>(dsm);

    if (tid == 0u) {
        nv4::detail::mbar_init(&sm.mb[0], 1u);
        nv4::detail::mbar_init(&sm.mb[1], 1u);
        nv4::detail::mbar_init(&sm.mb[2], 1u);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    nv4::detail::pdl_wait_flags(pdl_flags);

    const uint32_t num_tiles = nv4::detail::pdl_ld_u32(&d_num_tiles[0]);
    const uint32_t tile_id   = blockIdx.y;
    if (tile_id >= num_tiles) return;

    uint32_t e, batch, tok_start_init;
    bool evict_w;
    nv4::detail::moe_load_tile_meta(&d_tiles[tile_id], e, evict_w, batch, tok_start_init);

    const uint32_t warp   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t g      = lane >> 2;
    const uint32_t t      = lane & 3u;
    const uint32_t n_k128 = H >> 7;
    const uint64_t J_h    = static_cast<uint64_t>(H >> 4);
    const uint32_t col64  = blockIdx.x * 64u;

    if (tid == 0u) {
        sm.s_gw_row    = e * I + col64;
        sm.s_tok_start = tok_start_init;
        sm.s_num_tiles = num_tiles;
        sm.s_keep_w    = (DUAL_L2 && !evict_w && use_l2_hints != 0u) ? 1u : 0u;
        if constexpr (DUAL_L2) {
            sm.s_w_pol = (use_l2_hints != 0u) ? nv4::detail::l2_policy_for_tile(evict_w) : 0ull;
        } else {
            sm.s_w_pol = (use_l2_hints != 0u) ? nv4::detail::l2_policy_for_tile(evict_w) : 0ull;
        }
    }
    __syncthreads();

    auto issue_w = [&](uint32_t st, uint32_t k128) {
        if (tid == 0u) {
            nv4::detail::mbar_expect_tx(&sm.mb[st], 8192u);
            const int32_t kc = static_cast<int32_t>(k128 << 6);
            const int32_t gr = static_cast<int32_t>(sm.s_gw_row);
            if constexpr (DUAL_L2) {
                if (sm.s_keep_w != 0u) {
                    nv4::detail::tma_load_2d_hint(&sm.u.p.s_w[st][0][0],  &tmapW0_keep, &sm.mb[st], kc, gr, sm.s_w_pol);
                    nv4::detail::tma_load_2d_hint(&sm.u.p.s_w[st][64][0], &tmapW1_keep, &sm.mb[st], kc, gr, sm.s_w_pol);
                } else if (use_l2_hints != 0u) {
                    nv4::detail::tma_load_2d_hint(&sm.u.p.s_w[st][0][0],  &tmapW0, &sm.mb[st], kc, gr, sm.s_w_pol);
                    nv4::detail::tma_load_2d_hint(&sm.u.p.s_w[st][64][0], &tmapW1, &sm.mb[st], kc, gr, sm.s_w_pol);
                } else {
                    nv4::detail::tma_load_2d(&sm.u.p.s_w[st][0][0],  &tmapW0, &sm.mb[st], kc, gr);
                    nv4::detail::tma_load_2d(&sm.u.p.s_w[st][64][0], &tmapW1, &sm.mb[st], kc, gr);
                }
            } else {
                if (use_l2_hints != 0u) {
                    nv4::detail::tma_load_2d_hint(&sm.u.p.s_w[st][0][0],  &tmapW0, &sm.mb[st], kc, gr, sm.s_w_pol);
                    nv4::detail::tma_load_2d_hint(&sm.u.p.s_w[st][64][0], &tmapW1, &sm.mb[st], kc, gr, sm.s_w_pol);
                } else {
                    nv4::detail::tma_load_2d(&sm.u.p.s_w[st][0][0],  &tmapW0, &sm.mb[st], kc, gr);
                    nv4::detail::tma_load_2d(&sm.u.p.s_w[st][64][0], &tmapW1, &sm.mb[st], kc, gr);
                }
            }
        }
    };
    if (n_k128 > 0u) issue_w(0u, 0u);
    if (n_k128 > 1u) issue_w(1u, 1u);

    if (tid < BM) {
        if (tid < batch) {
            const uint32_t tok = nv4::detail::pdl_ld_u32(reinterpret_cast<const uint32_t*>(&d_sorted_tok[tok_start_init + tid]));
            sm.s_toks[tid] = tok;
            sm.s_xsc[tid]  = pdl_load_dep_f32(&x_scale2[tok]);
        } else {
            sm.s_toks[tid] = 0u;
            sm.s_xsc[tid]  = 0.0f;
        }
    }
    __syncthreads();

    const uint32_t active_hb = (batch + 63u) >> 6;
    const uint32_t total_x   = n_k128 * active_hb;

    auto issue_x64 = [&](uint32_t xs, uint32_t k128, uint32_t hb) {
        const uint32_t tok_base = hb << 6;
        const uint32_t x_tloc   = tid >> 2;
        const uint32_t x_c4     = tid & 3u;
        const uint32_t tl       = tok_base + x_tloc;
        const size_t   k_off    = static_cast<size_t>(k128) * 64u + static_cast<size_t>(x_c4) * 16u;
        void* d0 = static_cast<void*>(&sm.u.p.s_xh[xs][x_tloc][nv4::detail::swiz_w64_u4(x_tloc, x_c4)]);
        cp_async_ca_16(d0, (tl < batch) ? (x_q_1t + static_cast<size_t>(sm.s_toks[tl]) * (H >> 1) + k_off) : x_q_1t,
                       (tl < batch) ? 16 : 0);
        if (tid < 64u) {
            const uint32_t tsf = tok_base + tid;
            cp_async_ca_8(&sm.u.p.s_xsf[xs][tid],
                          (tsf < batch) ? (&x_sf_1t[static_cast<size_t>(sm.s_toks[tsf]) * n_k128 + k128]) : x_sf_1t,
                          (tsf < batch) ? 8 : 0);
        }
        cp_async_commit();
    };

    uint32_t iss_k = 0u, iss_hb = 0u, iss_xs = 0u;
    auto advance_iss = [&]() __attribute__((always_inline)) {
        ++iss_hb;
        if (iss_hb >= active_hb) { iss_hb = 0u; ++iss_k; }
        iss_xs = (iss_xs == 2u) ? 0u : (iss_xs + 1u);
    };
    if (total_x > 0u) { issue_x64(0u, 0u, 0u); advance_iss(); }
    if (total_x > 1u) { issue_x64(iss_xs, iss_k, iss_hb); advance_iss(); }

    constexpr uint32_t kMaxHb = BM >> 6;
    constexpr uint32_t kNumNs = BM >> 4;
    float d0[2][kNumNs], d1[2][kNumNs], d2[2][kNumNs], d3[2][kNumNs];
    #pragma unroll
    for (int im = 0; im < 2; ++im) {
        #pragma unroll
        for (uint32_t ns = 0u; ns < kNumNs; ++ns) {
            d0[im][ns] = 0.0f; d1[im][ns] = 0.0f; d2[im][ns] = 0.0f; d3[im][ns] = 0.0f;
        }
    }

    const uint32_t wm          = warp >> 1;
    const uint32_t wn          = warp & 1u;
    const bool     is_up_warp  = (wm >= 2u);
    const uint32_t ldm_w_row0  = wm * 32u + (lane & 15u);
    const uint32_t ldm_w_c4    = (lane >> 4) & 1u;
    const uint32_t ldm_tok_off = ((lane >> 4) * 8u) + (lane & 7u);
    const uint32_t ldm_c4_b    = (lane >> 3) & 1u;
    const bool     vt          = (t < 2u);

    const uint8_t* w_sb = is_up_warp ? (w_up_scale + static_cast<size_t>(e) * up_scale_exp_stride)
                                     : (w_gate_scale + static_cast<size_t>(e) * gate_scale_exp_stride);
    const uint32_t w_sf_row0 = col64 + (wm & 1u) * 32u + g + ((t & 1u) ? 8u : 0u);
    const bool     v_sf0     = vt && (w_sf_row0 < I);
    const bool     v_sf1     = vt && (w_sf_row0 + 16u < I);
    const bool     sf_evict  = (use_l2_hints != 0u) && evict_w;
    const uint64_t sf_ef_pol = sf_evict ? l2_evict_first_policy() : 0ull;

    auto load_wsf = [&](uint32_t row, uint32_t k128) __attribute__((always_inline)) -> uint2 {
        const uint64_t j0 = static_cast<uint64_t>(k128) << 3;
        const uint8_t* p0 = w_sb + nv4::swizzled_128x4_scale_offset(row, j0, J_h);
        const uint8_t* p1 = w_sb + nv4::swizzled_128x4_scale_offset(row, j0 + 4ull, J_h);
        if (sf_evict) {
            return make_uint2(moe_ld_evict_first_u32(p0, sf_ef_pol), moe_ld_evict_first_u32(p1, sf_ef_pol));
        }
        return make_uint2(ld_nc_u32(p0), ld_nc_u32(p1));
    };

    uint2 sfa0_cur = (n_k128 > 0u && v_sf0) ? load_wsf(w_sf_row0,       0u) : make_uint2(0u, 0u);
    uint2 sfa1_cur = (n_k128 > 0u && v_sf1) ? load_wsf(w_sf_row0 + 16u, 0u) : make_uint2(0u, 0u);

    uint32_t ph_mask = 0u;
    uint32_t w_st    = 0u;
    uint32_t xs_cur  = 0u;
    uint32_t xi      = 0u;
    #pragma unroll 1
    for (uint32_t k128 = 0u; k128 < n_k128; ++k128) {
        /* 3-stage TMA W: issue k128+2 into (w_st+2)%3 BEFORE mbar_wait(w_st);
         * for k128>=1, all threads already passed hb=0's __syncthreads() after reading (w_st+2)%3! */
        if (k128 + 2u < n_k128) {
            const uint32_t w_iss = (w_st == 0u) ? 2u : (w_st - 1u);
            issue_w(w_iss, k128 + 2u);
        }
        nv4::detail::mbar_wait(&sm.mb[w_st], (ph_mask >> w_st) & 1u);
        ph_mask ^= (1u << w_st);

        const uint2 sfa0_next = (k128 + 1u < n_k128 && v_sf0) ? load_wsf(w_sf_row0,       k128 + 1u) : make_uint2(0u, 0u);
        const uint2 sfa1_next = (k128 + 1u < n_k128 && v_sf1) ? load_wsf(w_sf_row0 + 16u, k128 + 1u) : make_uint2(0u, 0u);

        uint32_t a0_0[2], a1_0[2], a2_0[2], a3_0[2];
        uint32_t a0_1[2], a1_1[2], a2_1[2], a3_1[2];
        nv4::detail::ldmatrix_x4(a0_0[0], a1_0[0], a2_0[0], a3_0[0], &sm.u.p.s_w[w_st][ldm_w_row0 +  0u][nv4::detail::swiz_w64_u4(ldm_w_row0 +  0u, ldm_w_c4)]);
        nv4::detail::ldmatrix_x4(a0_0[1], a1_0[1], a2_0[1], a3_0[1], &sm.u.p.s_w[w_st][ldm_w_row0 + 16u][nv4::detail::swiz_w64_u4(ldm_w_row0 + 16u, ldm_w_c4)]);
        nv4::detail::ldmatrix_x4(a0_1[0], a1_1[0], a2_1[0], a3_1[0], &sm.u.p.s_w[w_st][ldm_w_row0 +  0u][nv4::detail::swiz_w64_u4(ldm_w_row0 +  0u, 2u + ldm_w_c4)]);
        nv4::detail::ldmatrix_x4(a0_1[1], a1_1[1], a2_1[1], a3_1[1], &sm.u.p.s_w[w_st][ldm_w_row0 + 16u][nv4::detail::swiz_w64_u4(ldm_w_row0 + 16u, 2u + ldm_w_c4)]);

        #pragma unroll
        for (uint32_t hb = 0u; hb < kMaxHb; ++hb) {
            if (hb >= active_hb) break;
            if (xi + 1u < total_x) nv4::detail::cp_async_wait<1>();
            else                   nv4::detail::cp_async_wait<0>();
            __syncthreads();
            if (xi + 2u < total_x) {
                issue_x64(iss_xs, iss_k, iss_hb);
                advance_iss();
            }

            const uint32_t tok_q4 = (hb << 6) + (wn << 5);
            if (tok_q4 < batch) {
                const uint32_t ns0    = hb << 2;
                const uint32_t sf_idx = (wn << 5) + t * 8u + g;
                const uint32_t ra     = (wn << 5) + ldm_tok_off;
                const uint32_t rb     = ra + 16u;
                const bool     has_rb = (tok_q4 + 16u < batch);
                const uint2    sfb    = sm.u.p.s_xsf[xs_cur][sf_idx];
                uint32_t bh0, bh1, bh2, bh3, bn0, bn1, bn2, bn3;

                nv4::detail::ldmatrix_x4(bh0, bh1, bh2, bh3, &sm.u.p.s_xh[xs_cur][ra][nv4::detail::swiz_w64_u4(ra, ldm_c4_b)]);
                if (has_rb) nv4::detail::ldmatrix_x4(bn0, bn1, bn2, bn3, &sm.u.p.s_xh[xs_cur][rb][nv4::detail::swiz_w64_u4(rb, ldm_c4_b)]);
                nv4::detail::mma_m16n8k64_nvf4_ue4m3<0u>(d0[0][ns0+0u], d1[0][ns0+0u], d2[0][ns0+0u], d3[0][ns0+0u], a0_0[0], a1_0[0], a2_0[0], a3_0[0], bh0, bh1, sfa0_cur.x, sfb.x);
                nv4::detail::mma_m16n8k64_nvf4_ue4m3<1u>(d0[0][ns0+1u], d1[0][ns0+1u], d2[0][ns0+1u], d3[0][ns0+1u], a0_0[0], a1_0[0], a2_0[0], a3_0[0], bh2, bh3, sfa0_cur.x, sfb.x);
                nv4::detail::mma_m16n8k64_nvf4_ue4m3<0u>(d0[1][ns0+0u], d1[1][ns0+0u], d2[1][ns0+0u], d3[1][ns0+0u], a0_0[1], a1_0[1], a2_0[1], a3_0[1], bh0, bh1, sfa1_cur.x, sfb.x);
                nv4::detail::mma_m16n8k64_nvf4_ue4m3<1u>(d0[1][ns0+1u], d1[1][ns0+1u], d2[1][ns0+1u], d3[1][ns0+1u], a0_0[1], a1_0[1], a2_0[1], a3_0[1], bh2, bh3, sfa1_cur.x, sfb.x);
                nv4::detail::ldmatrix_x4(bh0, bh1, bh2, bh3, &sm.u.p.s_xh[xs_cur][ra][nv4::detail::swiz_w64_u4(ra, 2u + ldm_c4_b)]);
                if (has_rb) {
                    nv4::detail::mma_m16n8k64_nvf4_ue4m3<2u>(d0[0][ns0+2u], d1[0][ns0+2u], d2[0][ns0+2u], d3[0][ns0+2u], a0_0[0], a1_0[0], a2_0[0], a3_0[0], bn0, bn1, sfa0_cur.x, sfb.x);
                    nv4::detail::mma_m16n8k64_nvf4_ue4m3<3u>(d0[0][ns0+3u], d1[0][ns0+3u], d2[0][ns0+3u], d3[0][ns0+3u], a0_0[0], a1_0[0], a2_0[0], a3_0[0], bn2, bn3, sfa0_cur.x, sfb.x);
                    nv4::detail::mma_m16n8k64_nvf4_ue4m3<2u>(d0[1][ns0+2u], d1[1][ns0+2u], d2[1][ns0+2u], d3[1][ns0+2u], a0_0[1], a1_0[1], a2_0[1], a3_0[1], bn0, bn1, sfa1_cur.x, sfb.x);
                    nv4::detail::mma_m16n8k64_nvf4_ue4m3<3u>(d0[1][ns0+3u], d1[1][ns0+3u], d2[1][ns0+3u], d3[1][ns0+3u], a0_0[1], a1_0[1], a2_0[1], a3_0[1], bn2, bn3, sfa1_cur.x, sfb.x);
                    nv4::detail::ldmatrix_x4(bn0, bn1, bn2, bn3, &sm.u.p.s_xh[xs_cur][rb][nv4::detail::swiz_w64_u4(rb, 2u + ldm_c4_b)]);
                }
                nv4::detail::mma_m16n8k64_nvf4_ue4m3<0u>(d0[0][ns0+0u], d1[0][ns0+0u], d2[0][ns0+0u], d3[0][ns0+0u], a0_1[0], a1_1[0], a2_1[0], a3_1[0], bh0, bh1, sfa0_cur.y, sfb.y);
                nv4::detail::mma_m16n8k64_nvf4_ue4m3<1u>(d0[0][ns0+1u], d1[0][ns0+1u], d2[0][ns0+1u], d3[0][ns0+1u], a0_1[0], a1_1[0], a2_1[0], a3_1[0], bh2, bh3, sfa0_cur.y, sfb.y);
                nv4::detail::mma_m16n8k64_nvf4_ue4m3<0u>(d0[1][ns0+0u], d1[1][ns0+0u], d2[1][ns0+0u], d3[1][ns0+0u], a0_1[1], a1_1[1], a2_1[1], a3_1[1], bh0, bh1, sfa1_cur.y, sfb.y);
                nv4::detail::mma_m16n8k64_nvf4_ue4m3<1u>(d0[1][ns0+1u], d1[1][ns0+1u], d2[1][ns0+1u], d3[1][ns0+1u], a0_1[1], a1_1[1], a2_1[1], a3_1[1], bh2, bh3, sfa1_cur.y, sfb.y);
                if (has_rb) {
                    nv4::detail::mma_m16n8k64_nvf4_ue4m3<2u>(d0[0][ns0+2u], d1[0][ns0+2u], d2[0][ns0+2u], d3[0][ns0+2u], a0_1[0], a1_1[0], a2_1[0], a3_1[0], bn0, bn1, sfa0_cur.y, sfb.y);
                    nv4::detail::mma_m16n8k64_nvf4_ue4m3<3u>(d0[0][ns0+3u], d1[0][ns0+3u], d2[0][ns0+3u], d3[0][ns0+3u], a0_1[0], a1_1[0], a2_1[0], a3_1[0], bn2, bn3, sfa0_cur.y, sfb.y);
                    nv4::detail::mma_m16n8k64_nvf4_ue4m3<2u>(d0[1][ns0+2u], d1[1][ns0+2u], d2[1][ns0+2u], d3[1][ns0+2u], a0_1[1], a1_1[1], a2_1[1], a3_1[1], bn0, bn1, sfa1_cur.y, sfb.y);
                    nv4::detail::mma_m16n8k64_nvf4_ue4m3<3u>(d0[1][ns0+3u], d1[1][ns0+3u], d2[1][ns0+3u], d3[1][ns0+3u], a0_1[1], a1_1[1], a2_1[1], a3_1[1], bn2, bn3, sfa1_cur.y, sfb.y);
                }
            }
            xs_cur = (xs_cur == 2u) ? 0u : (xs_cur + 1u);
            ++xi;
        }
        sfa0_cur = sfa0_next;
        sfa1_cur = sfa1_next;
        w_st     = (w_st == 2u) ? 0u : (w_st + 1u);
    }
    __syncthreads();

    if (tid == 0u) {
        sm.s_is_last = (x_disc_lines > 0u &&
                        nv4::detail::atom_global_acq_rel_add_u32(&d_num_tiles[1], 1u) == (gridDim.x * sm.s_num_tiles - 1u)) ? 1u : 0u;
    }
    nv4::detail::pdl_signal_flags(pdl_flags);

    /* Per-half-batch SwiGLU + 1-term NVFP4 mid quantizer (uses only 17 KiB s_ep[64][68]!). */
    const float    g_gs      = (w_gate_sc != nullptr) ? w_gate_sc[e] : 1.0f;
    const float    u_gs      = (w_up_sc   != nullptr) ? w_up_sc[e]   : 1.0f;
    const uint32_t lr_base   = (wm & 1u) * 32u + g;
    const uint32_t tok_start = sm.s_tok_start;
    const float    inv_6ms2  = fast_rcp_f32(6.0f * mid_scale2);
    const uint32_t q_b4      = tid & 3u;
    const uint32_t n_c64     = I >> 6;
    const bool     stream_m  = STREAM_MID && (use_l2_hints != 0u) && (tile_id + 160u < sm.s_num_tiles);
    const uint64_t mid_ef_p  = stream_m ? l2_evict_first_policy() : 0ull;

    #pragma unroll
    for (uint32_t hb = 0u; hb < kMaxHb; ++hb) {
        if (hb >= active_hb) break;
        const uint32_t hb_tok0 = hb << 6;
        if (!is_up_warp) {
            #pragma unroll
            for (uint32_t q = 0u; q < 4u; ++q) {
                const uint32_t ns     = (hb << 2) + q;
                const uint32_t ta_loc = (wn << 5) + q * 8u + t * 2u;
                const uint32_t tb_loc = ta_loc + 1u;
                const uint32_t ta     = hb_tok0 + ta_loc;
                const uint32_t tb     = ta + 1u;
                if (ta < batch) {
                    const float sca = g_gs * sm.s_xsc[ta];
                    sm.u.s_ep[ta_loc][lr_base +  0u] = d0[0][ns] * sca;
                    sm.u.s_ep[ta_loc][lr_base +  8u] = d2[0][ns] * sca;
                    sm.u.s_ep[ta_loc][lr_base + 16u] = d0[1][ns] * sca;
                    sm.u.s_ep[ta_loc][lr_base + 24u] = d2[1][ns] * sca;
                }
                if (tb < batch) {
                    const float scb = g_gs * sm.s_xsc[tb];
                    sm.u.s_ep[tb_loc][lr_base +  0u] = d1[0][ns] * scb;
                    sm.u.s_ep[tb_loc][lr_base +  8u] = d3[0][ns] * scb;
                    sm.u.s_ep[tb_loc][lr_base + 16u] = d1[1][ns] * scb;
                    sm.u.s_ep[tb_loc][lr_base + 24u] = d3[1][ns] * scb;
                }
            }
        }
        __syncthreads();
        if (is_up_warp) {
            /* Exact SwiGLU matching nv4::SwiGluActivation -> 100% bit-exact parity (0.000000 NLL delta)! */
            nv4::SwiGluActivation act_fn{};
            #pragma unroll
            for (uint32_t q = 0u; q < 4u; ++q) {
                const uint32_t ns     = (hb << 2) + q;
                const uint32_t ta_loc = (wn << 5) + q * 8u + t * 2u;
                const uint32_t tb_loc = ta_loc + 1u;
                const uint32_t ta     = hb_tok0 + ta_loc;
                const uint32_t tb     = ta + 1u;
                if (ta < batch) {
                    const float sca = u_gs * sm.s_xsc[ta];
                    sm.u.s_ep[ta_loc][lr_base +  0u] = act_fn(sm.u.s_ep[ta_loc][lr_base +  0u], d0[0][ns] * sca);
                    sm.u.s_ep[ta_loc][lr_base +  8u] = act_fn(sm.u.s_ep[ta_loc][lr_base +  8u], d2[0][ns] * sca);
                    sm.u.s_ep[ta_loc][lr_base + 16u] = act_fn(sm.u.s_ep[ta_loc][lr_base + 16u], d0[1][ns] * sca);
                    sm.u.s_ep[ta_loc][lr_base + 24u] = act_fn(sm.u.s_ep[ta_loc][lr_base + 24u], d2[1][ns] * sca);
                }
                if (tb < batch) {
                    const float scb = u_gs * sm.s_xsc[tb];
                    sm.u.s_ep[tb_loc][lr_base +  0u] = act_fn(sm.u.s_ep[tb_loc][lr_base +  0u], d1[0][ns] * scb);
                    sm.u.s_ep[tb_loc][lr_base +  8u] = act_fn(sm.u.s_ep[tb_loc][lr_base +  8u], d3[0][ns] * scb);
                    sm.u.s_ep[tb_loc][lr_base + 16u] = act_fn(sm.u.s_ep[tb_loc][lr_base + 16u], d1[1][ns] * scb);
                    sm.u.s_ep[tb_loc][lr_base + 24u] = act_fn(sm.u.s_ep[tb_loc][lr_base + 24u], d3[1][ns] * scb);
                }
            }
        }
        __syncthreads();

        const uint32_t q_loc = tid >> 2;
        const uint32_t q_tok = hb_tok0 + q_loc;
        uint8_t sf_hi = 0u;
        if (q_tok < batch) {
            const float* sp = &sm.u.s_ep[q_loc][q_b4 * 16u];
            const float4 f0 = *reinterpret_cast<const float4*>(sp +  0u);
            const float4 f1 = *reinterpret_cast<const float4*>(sp +  4u);
            const float4 f2 = *reinterpret_cast<const float4*>(sp +  8u);
            const float4 f3 = *reinterpret_cast<const float4*>(sp + 12u);
            const float bmax = fmaxf(
                fmaxf(fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f0.z), fabsf(f0.w))),
                      fmaxf(fmaxf(fabsf(f1.x), fabsf(f1.y)), fmaxf(fabsf(f1.z), fabsf(f1.w)))),
                fmaxf(fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f2.z), fabsf(f2.w))),
                      fmaxf(fmaxf(fabsf(f3.x), fabsf(f3.y)), fmaxf(fabsf(f3.z), fabsf(f3.w)))));
            uint2 qh;
            nv4::detail::quant_block16_1term_f32_regs(
                f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w,
                f2.x, f2.y, f2.z, f2.w, f3.x, f3.y, f3.z, f3.w,
                bmax, mid_scale2, inv_6ms2, qh, sf_hi);
            const size_t p_slot = static_cast<size_t>(tok_start + q_tok);
            const size_t q_off  = p_slot * (I >> 1) + static_cast<size_t>(col64 >> 1) + static_cast<size_t>(q_b4) * 8u;
            if constexpr (STREAM_MID) {
                if (stream_m) {
                    moe_hc_st_evict_first_u2(mid_q_hi + q_off, mid_ef_p, qh);
                } else {
                    *reinterpret_cast<uint2*>(mid_q_hi + q_off) = qh;
                }
            } else {
                *reinterpret_cast<uint2*>(mid_q_hi + q_off) = qh;
            }
        }
        const uint32_t hi_u = static_cast<uint32_t>(sf_hi);
        const uint32_t h01  = hi_u | (__shfl_xor_sync(0xffffffffu, hi_u, 1) << 8);
        const uint32_t h03  = h01  | (__shfl_xor_sync(0xffffffffu, h01,  2) << 16);
        if (q_tok < batch && q_b4 == 0u) {
            const size_t p_slot = static_cast<size_t>(tok_start + q_tok);
            if constexpr (STREAM_MID) {
                if (stream_m) {
                    moe_hc_st_evict_first_u32(&mid_sf_u1[p_slot * n_c64 + blockIdx.x], mid_ef_p, h03);
                } else {
                    mid_sf_u1[p_slot * n_c64 + blockIdx.x] = h03;
                }
            } else {
                mid_sf_u1[p_slot * n_c64 + blockIdx.x] = h03;
            }
        }
        if (hb + 1u < active_hb) __syncthreads();
    }

    if (sm.s_is_last != 0u && x_disc_lines > 0u) {
        for (uint32_t li = tid; li < x_disc_lines; li += 256u) {
            l2_discard_128b(x_q_1t + static_cast<size_t>(li) * 128ull);
        }
    }
#else
    (void)tmapW0; (void)tmapW1; (void)tmapW0_keep; (void)tmapW1_keep; (void)x_q_1t; (void)x_sf_1t; (void)x_scale2;
    (void)w_gate_scale; (void)w_up_scale; (void)w_gate_sc; (void)w_up_sc;
    (void)d_tiles; (void)d_num_tiles; (void)d_sorted_tok; (void)mid_q_hi; (void)mid_sf_u1;
    (void)H; (void)I; (void)gate_scale_exp_stride; (void)up_scale_exp_stride;
    (void)mid_scale2; (void)x_disc_lines; (void)pdl_flags; (void)use_l2_hints;
#endif
}

/* Sprint 41A: Co-Scheduled Build-Tiles (CTA 0) + 2-Tokens/CTA 2-Term Quant-X (CTAs 1..ceil(M/2)) for L0/L1/L39.
 * Eliminates Stage-0->Stage-1 PDL serialization AND 64 MiB DRAM acc_zero write! 100% bit-exact 2-term! */
template <uint32_t BM>
static __global__ void __launch_bounds__(256) k_qwen4_moe_build_and_quant_x_2term_e256(
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    nv4::MoeTileMeta* __restrict__ d_tiles,
    uint32_t* __restrict__ d_num_tiles,
    int32_t* __restrict__ d_sorted_tok,
    float* __restrict__ d_sorted_w,
    uint32_t P,
    uint32_t top_k,
    uint32_t E,
    bool sort_desc,
    const __nv_bfloat16* __restrict__ X,
    uint8_t* __restrict__ X_q_2t,
    uint4* __restrict__ X_sf_2t,
    float* __restrict__ X_scale2,
    uint32_t M,
    uint32_t H,
    uint32_t use_l2_hints,
    uint32_t pdl_flags)
{
    const uint32_t tid = threadIdx.x;
    if (blockIdx.x == 0u) {
        __shared__ uint32_t s_counts[256];
        __shared__ uint32_t s_write_pos[256];
        __shared__ uint32_t s_key[256];
        __shared__ uint32_t s_warp_c[8];
        __shared__ uint32_t s_warp_nt[8];

        const uint32_t warp = tid >> 5;
        const uint32_t lane = tid & 31u;
        s_counts[tid] = 0u;
        __syncthreads();

        const bool vec4 = (((reinterpret_cast<uintptr_t>(topk_ids) | reinterpret_cast<uintptr_t>(topk_weights)) & 15u) == 0u);
        const uint32_t P4 = vec4 ? (P & ~3u) : 0u;
        if (P4 > 0u) {
            const int4* ids4 = reinterpret_cast<const int4*>(topk_ids);
            for (uint32_t p4 = tid; p4 < (P4 >> 2); p4 += 256u) {
                const int4 v = ids4[p4];
                if (static_cast<uint32_t>(v.x) < E) atomicAdd(&s_counts[static_cast<uint32_t>(v.x)], 1u);
                if (static_cast<uint32_t>(v.y) < E) atomicAdd(&s_counts[static_cast<uint32_t>(v.y)], 1u);
                if (static_cast<uint32_t>(v.z) < E) atomicAdd(&s_counts[static_cast<uint32_t>(v.z)], 1u);
                if (static_cast<uint32_t>(v.w) < E) atomicAdd(&s_counts[static_cast<uint32_t>(v.w)], 1u);
            }
        }
        for (uint32_t p = P4 + tid; p < P; p += 256u) {
            const uint32_t e = static_cast<uint32_t>(topk_ids[p]);
            if (e < E) atomicAdd(&s_counts[e], 1u);
        }
        __syncthreads();

        uint32_t orig_e = tid;
        if (sort_desc) {
            s_key[tid] = (tid < E) ? ((s_counts[tid] << 9) | (256u + (255u - tid))) : 0u;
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
            if (tid < E) orig_e = 255u - (s_key[tid] & 255u);
        }

        const uint32_t c  = (tid < E) ? s_counts[orig_e] : 0u;
        const uint32_t nt = (c + BM - 1u) / BM;
        uint32_t wc = c, wnt = nt;
        #pragma unroll
        for (uint32_t off = 1u; off < 32u; off <<= 1) {
            const uint32_t pc  = __shfl_up_sync(0xffffffffu, wc,  off);
            const uint32_t pnt = __shfl_up_sync(0xffffffffu, wnt, off);
            if (lane >= off) { wc += pc; wnt += pnt; }
        }
        if (lane == 31u) {
            s_warp_c[warp]  = wc;
            s_warp_nt[warp] = wnt;
        }
        __syncthreads();

        if (warp == 0u) {
            uint32_t bc  = (lane < 8u) ? s_warp_c[lane]  : 0u;
            uint32_t bnt = (lane < 8u) ? s_warp_nt[lane] : 0u;
            const uint32_t b0c = bc, b0nt = bnt;
            #pragma unroll
            for (uint32_t off = 1u; off < 8u; off <<= 1) {
                const uint32_t pc  = __shfl_up_sync(0xffffffffu, bc,  off);
                const uint32_t pnt = __shfl_up_sync(0xffffffffu, bnt, off);
                if (lane >= off) { bc += pc; bnt += pnt; }
            }
            if (lane < 8u) {
                s_warp_c[lane]  = bc  - b0c;
                s_warp_nt[lane] = bnt - b0nt;
            }
        }
        __syncthreads();

        const uint32_t tok_off  = (wc  - c)  + s_warp_c[warp];
        const uint32_t tile_off = (wnt - nt) + s_warp_nt[warp];
        if (tid < E) {
            s_write_pos[orig_e] = tok_off;
            if (c > 0u) {
                uint32_t t_idx = tile_off;
                for (uint32_t off = 0u; off < c; off += BM) {
                    const uint32_t rem     = c - off;
                    const uint32_t bsz     = (rem < BM) ? rem : BM;
                    const bool     is_last = (off + BM >= c);
                    d_tiles[t_idx].expert    = static_cast<uint16_t>(orig_e | (is_last ? 0x8000u : 0u));
                    d_tiles[t_idx].tok_cnt   = static_cast<uint16_t>(bsz);
                    d_tiles[t_idx].tok_start = tok_off + off;
                    d_tiles[t_idx].done_cnt  = 0u;
                    d_tiles[t_idx]._pad      = 0u;
                    ++t_idx;
                }
            }
        }
        if (tid == E - 1u) {
            d_num_tiles[0] = tile_off + nt;
            d_num_tiles[1] = 0u;
            d_num_tiles[2] = 0u;
            d_num_tiles[3] = 0u;
        }
        __syncthreads();

        const bool pow2_k = ((top_k & (top_k - 1u)) == 0u);
        const uint32_t k_shift = pow2_k ? static_cast<uint32_t>(__ffs(static_cast<int>(top_k)) - 1) : 0u;
        if (P4 > 0u) {
            const int4*   ids4 = reinterpret_cast<const int4*>(topk_ids);
            const float4* wts4 = reinterpret_cast<const float4*>(topk_weights);
            for (uint32_t p4 = tid; p4 < (P4 >> 2); p4 += 256u) {
                const int4   iv = ids4[p4];
                const float4 wv = wts4[p4];
                const uint32_t p0 = p4 << 2;
                const uint32_t es[4] = {static_cast<uint32_t>(iv.x), static_cast<uint32_t>(iv.y),
                                        static_cast<uint32_t>(iv.z), static_cast<uint32_t>(iv.w)};
                const float    ws[4] = {wv.x, wv.y, wv.z, wv.w};
                #pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    if (es[j] < E) {
                        const uint32_t dst = atomicAdd(&s_write_pos[es[j]], 1u);
                        d_sorted_tok[dst] = static_cast<int32_t>(pow2_k ? ((p0 + j) >> k_shift) : ((p0 + j) / top_k));
                        d_sorted_w[dst]   = ws[j];
                    }
                }
            }
        }
        for (uint32_t p = P4 + tid; p < P; p += 256u) {
            const uint32_t e = static_cast<uint32_t>(topk_ids[p]);
            if (e < E) {
                const uint32_t dst = atomicAdd(&s_write_pos[e], 1u);
                d_sorted_tok[dst] = static_cast<int32_t>(pow2_k ? (p >> k_shift) : (p / top_k));
                d_sorted_w[dst]   = topk_weights[p];
            }
        }
        nv4::detail::pdl_signal_flags(pdl_flags);
        return;
    }

    const uint32_t half_cta = tid >> 7;
    const uint32_t ltid     = tid & 127u;
    const uint32_t tok      = ((blockIdx.x - 1u) << 1) + half_cta;
    const uint32_t n_blk16  = H >> 4;
    const uint32_t n_k128   = H >> 7;
    const bool     active   = (tok < M) && (ltid < n_blk16);
    const uint64_t ef_pol   = l2_evict_first_policy();
    const uint64_t el_pol   = (use_l2_hints != 0u) ? moe_hc_l2_evict_last_policy() : 0ull;
    const bool     a32      = ((reinterpret_cast<uintptr_t>(X) & 31u) == 0u);

    __shared__ float s_wmax[2][4];
    uint4 u0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 u1 = make_uint4(0u, 0u, 0u, 0u);
    float bmax_hi = 0.0f;
    if (active) {
        const __nv_bfloat16* x_row = X + static_cast<size_t>(tok) * H;
        const uint4* src = reinterpret_cast<const uint4*>(x_row + static_cast<size_t>(ltid) * 16u);
        if (a32) {
            ld_evict_first_256b_u8(src, ef_pol, u0, u1);
        } else {
            u0 = ld_evict_first_u4(src, ef_pol);
            u1 = ld_evict_first_u4(src + 1, ef_pol);
        }
        const uint32_t m0 = nv4::detail::bf16x2_max(nv4::detail::bf16x2_absmax(u0.x, u0.y),
                                                    nv4::detail::bf16x2_absmax(u0.z, u0.w));
        const uint32_t m1 = nv4::detail::bf16x2_max(nv4::detail::bf16x2_absmax(u1.x, u1.y),
                                                    nv4::detail::bf16x2_absmax(u1.z, u1.w));
        const uint32_t mm = nv4::detail::bf16x2_max(m0, m1);
        bmax_hi = fmaxf(bf16x2_lo_f32(mm), bf16x2_hi_f32(mm));
    }
    const float wmax = warp_max(bmax_hi);
    if ((ltid & 31u) == 0u) s_wmax[half_cta][ltid >> 5] = wmax;
    __syncthreads();

    const float tok_amax     = fmaxf(fmaxf(s_wmax[half_cta][0], s_wmax[half_cta][1]),
                                     fmaxf(s_wmax[half_cta][2], s_wmax[half_cta][3]));
    const float x_scale2     = (tok_amax > 0.0f) ? (tok_amax * (1.0f / (448.0f * 6.0f))) : 1.0f;
    const float inv_xs2_div6 = (tok_amax > 0.0f) ? (448.0f * fast_rcp_f32(tok_amax)) : 0.0f;
    if (tok < M && ltid == 0u) X_scale2[tok] = x_scale2;

    uint8_t sf_hi = 0u, sf_lo = 0u;
    if (active) {
        const uint32_t k128 = ltid >> 3;
        const uint32_t sub8 = ltid & 7u;
        uint2 qh, ql;
        nv4::detail::quant_block16_2term_bf16(u0, u1, bmax_hi, x_scale2, inv_xs2_div6, qh, ql, sf_hi, sf_lo);
        const size_t base = static_cast<size_t>(tok) * H + static_cast<size_t>(k128) * 128u;
        uint8_t* dst_qh = X_q_2t + base + static_cast<size_t>(sub8) * 8u;
        uint8_t* dst_ql = X_q_2t + base + 64u + static_cast<size_t>(sub8) * 8u;
        if (use_l2_hints != 0u) {
            moe_hc_st_evict_last_u2(dst_qh, el_pol, qh);
            moe_hc_st_evict_last_u2(dst_ql, el_pol, ql);
        } else {
            *reinterpret_cast<uint2*>(dst_qh) = qh;
            *reinterpret_cast<uint2*>(dst_ql) = ql;
        }
    }
    const uint32_t hi_u = static_cast<uint32_t>(sf_hi);
    const uint32_t h01  = hi_u | (__shfl_xor_sync(0xffffffffu, hi_u, 1) << 8);
    const uint32_t h03  = h01  | (__shfl_xor_sync(0xffffffffu, h01,  2) << 16);
    const uint32_t h47  = __shfl_xor_sync(0xffffffffu, h03, 4);
    const uint32_t lo_u = static_cast<uint32_t>(sf_lo);
    const uint32_t l01  = lo_u | (__shfl_xor_sync(0xffffffffu, lo_u, 1) << 8);
    const uint32_t l03  = l01  | (__shfl_xor_sync(0xffffffffu, l01,  2) << 16);
    const uint32_t l47  = __shfl_xor_sync(0xffffffffu, l03, 4);
    if (active && (ltid & 7u) == 0u) {
        uint4* dst_sf = &X_sf_2t[static_cast<size_t>(tok) * n_k128 + (ltid >> 3)];
        if (use_l2_hints != 0u) {
            moe_hc_st_evict_last_u4(dst_sf, el_pol, make_uint4(h03, h47, l03, l47));
        } else {
            *dst_sf = make_uint4(h03, h47, l03, l47);
        }
    }
    nv4::detail::pdl_signal_flags(pdl_flags);
}

/* Sprint 41A: 2-CTA/SM (16 Warps/SM, 256t) BM=128 3-Stage-W / 2-Stage-X Exact 2-Term MoE Gate+Up for L0/L1/L39.
 * Fits in 46,080 B SMEM (<= 49,408 B -> guaranteed 2 CTAs/SM = 16 warps/SM vs legacy 1 CTA/SM 2-stage!),
 * uses 64 acc regs (STACK:0 LOCAL:0), streams non-tail mid_q_hi/lo with L2::evict_first, and is 100% bit-exact! */
static constexpr uint32_t kQwen4MoeGu2t3s16wSmemBytes = 46080u; /* <= 49.4 KiB -> 2 CTAs/SM */

static __global__ void __launch_bounds__(256, 2)
k_qwen4_moe_gate_up_2term_3s_16w(
    const __grid_constant__ CUtensorMap tmapW0,
    const __grid_constant__ CUtensorMap tmapW1,
    const uint8_t* __restrict__ x_q_2t,
    const uint4* __restrict__ x_sf_2t,
    const float* __restrict__ x_scale2,
    const uint8_t* __restrict__ w_gate_scale,
    const uint8_t* __restrict__ w_up_scale,
    const float* __restrict__ w_gate_sc,
    const float* __restrict__ w_up_sc,
    nv4::MoeTileMeta* __restrict__ d_tiles,
    uint32_t* __restrict__ d_num_tiles,
    const int32_t* __restrict__ d_sorted_tok,
    uint8_t* __restrict__ mid_q_hi,
    uint8_t* __restrict__ mid_q_lo,
    uint2* __restrict__ mid_sf_u2,
    uint32_t H,
    uint32_t I,
    size_t gate_scale_exp_stride,
    size_t up_scale_exp_stride,
    float mid_scale2,
    uint32_t x_disc_lines,
    uint32_t pdl_flags,
    uint32_t use_l2_hints)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    const uint32_t tid = threadIdx.x;
    extern __shared__ __align__(1024) uint8_t dsm[];
    struct Sm {
        union {
            struct {
                alignas(128) uint4 s_w[3][128][4];  /* 24,576 B (3-stage TMA SWIZZLE_64B) */
                alignas(128) uint4 s_xh[2][64][4];  /*  8,192 B (2-stage cp.async X hi, 64 tok/hb) */
                alignas(128) uint4 s_xl[2][64][4];  /*  8,192 B (2-stage cp.async X lo, 64 tok/hb) */
                alignas(16)  uint4 s_xsf[2][64];    /*  2,048 B (2-stage cp.async X sf, 64 tok/hb) */
            } p;                                    /* 43,008 B */
            alignas(128) float s_ep[64][68];        /* 17,408 B */
        } u;
        uint32_t s_toks[128];
        float    s_xsc[128];
        uint32_t s_gw_row;
        uint32_t s_tok_start;
        uint32_t s_num_tiles;
        uint32_t s_is_last;
        uint64_t s_w_pol;
        uint64_t mb[3];
    };
    static_assert(sizeof(Sm) <= kQwen4MoeGu2t3s16wSmemBytes, "Qwen4 MoE Gate+Up 2t 3s 16w SMEM exceeds 2-CTA/SM budget");
    Sm& sm = *reinterpret_cast<Sm*>(dsm);

    if (tid == 0u) {
        nv4::detail::mbar_init(&sm.mb[0], 1u);
        nv4::detail::mbar_init(&sm.mb[1], 1u);
        nv4::detail::mbar_init(&sm.mb[2], 1u);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    nv4::detail::pdl_wait_flags(pdl_flags);

    const uint32_t num_tiles = nv4::detail::pdl_ld_u32(&d_num_tiles[0]);
    const uint32_t tile_id   = blockIdx.y;
    if (tile_id >= num_tiles) return;

    uint32_t e, batch, tok_start_init;
    bool evict_w;
    nv4::detail::moe_load_tile_meta(&d_tiles[tile_id], e, evict_w, batch, tok_start_init);

    const uint32_t warp   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t g      = lane >> 2;
    const uint32_t t      = lane & 3u;
    const uint32_t n_k128 = H >> 7;
    const uint64_t J_h    = static_cast<uint64_t>(H >> 4);
    const uint32_t col64  = blockIdx.x * 64u;

    if (tid == 0u) {
        sm.s_gw_row    = e * I + col64;
        sm.s_tok_start = tok_start_init;
        sm.s_num_tiles = num_tiles;
        sm.s_w_pol     = (use_l2_hints != 0u) ? nv4::detail::l2_policy_for_tile(evict_w) : 0ull;
    }
    __syncthreads();

    auto issue_w = [&](uint32_t st, uint32_t k128) {
        if (tid == 0u) {
            nv4::detail::mbar_expect_tx(&sm.mb[st], 8192u);
            const int32_t kc = static_cast<int32_t>(k128 << 6);
            const int32_t gr = static_cast<int32_t>(sm.s_gw_row);
            if (use_l2_hints != 0u) {
                nv4::detail::tma_load_2d_hint(&sm.u.p.s_w[st][0][0],  &tmapW0, &sm.mb[st], kc, gr, sm.s_w_pol);
                nv4::detail::tma_load_2d_hint(&sm.u.p.s_w[st][64][0], &tmapW1, &sm.mb[st], kc, gr, sm.s_w_pol);
            } else {
                nv4::detail::tma_load_2d(&sm.u.p.s_w[st][0][0],  &tmapW0, &sm.mb[st], kc, gr);
                nv4::detail::tma_load_2d(&sm.u.p.s_w[st][64][0], &tmapW1, &sm.mb[st], kc, gr);
            }
        }
    };
    if (n_k128 > 0u) issue_w(0u, 0u);
    if (n_k128 > 1u) issue_w(1u, 1u);

    if (tid < 128u) {
        if (tid < batch) {
            const uint32_t tok = nv4::detail::pdl_ld_u32(reinterpret_cast<const uint32_t*>(&d_sorted_tok[tok_start_init + tid]));
            sm.s_toks[tid] = tok;
            sm.s_xsc[tid]  = pdl_load_dep_f32(&x_scale2[tok]);
        } else {
            sm.s_toks[tid] = 0u;
            sm.s_xsc[tid]  = 0.0f;
        }
    }
    __syncthreads();

    const uint32_t active_hb = (batch + 63u) >> 6;
    auto issue_x64_2t = [&](uint32_t xs, uint32_t k128, uint32_t hb) {
        const uint32_t tok_base = hb << 6;
        const uint32_t x_tloc   = tid >> 3; /* 0..31 */
        const uint32_t x_c16    = tid & 7u; /* 0..3 hi, 4..7 lo */
        const uint32_t x_c4     = x_c16 & 3u;
        const bool     x_is_lo  = (x_c16 >= 4u);
        const uint32_t tl0      = tok_base + x_tloc;
        const uint32_t tl1      = tl0 + 32u;
        const size_t   k_off    = static_cast<size_t>(k128) * 128u + static_cast<size_t>(x_c16) * 16u;
        void* d0 = x_is_lo ? static_cast<void*>(&sm.u.p.s_xl[xs][x_tloc][nv4::detail::swiz_w64_u4(x_tloc, x_c4)])
                           : static_cast<void*>(&sm.u.p.s_xh[xs][x_tloc][nv4::detail::swiz_w64_u4(x_tloc, x_c4)]);
        void* d1 = x_is_lo ? static_cast<void*>(&sm.u.p.s_xl[xs][x_tloc + 32u][nv4::detail::swiz_w64_u4(x_tloc + 32u, x_c4)])
                           : static_cast<void*>(&sm.u.p.s_xh[xs][x_tloc + 32u][nv4::detail::swiz_w64_u4(x_tloc + 32u, x_c4)]);
        cp_async_ca_16(d0, (tl0 < batch) ? (x_q_2t + static_cast<size_t>(sm.s_toks[tl0]) * H + k_off) : x_q_2t,
                       (tl0 < batch) ? 16 : 0);
        cp_async_ca_16(d1, (tl1 < batch) ? (x_q_2t + static_cast<size_t>(sm.s_toks[tl1]) * H + k_off) : x_q_2t,
                       (tl1 < batch) ? 16 : 0);
        if (tid < 64u) {
            const uint32_t tsf = tok_base + tid;
            cp_async_ca_16(&sm.u.p.s_xsf[xs][tid],
                           (tsf < batch) ? (&x_sf_2t[static_cast<size_t>(sm.s_toks[tsf]) * n_k128 + k128]) : x_sf_2t,
                           (tsf < batch) ? 16 : 0);
        }
        cp_async_commit();
    };
    if (n_k128 > 0u) issue_x64_2t(0u, 0u, 0u);

    float d0[2][8], d1[2][8], d2[2][8], d3[2][8];
    #pragma unroll
    for (int im = 0; im < 2; ++im) {
        #pragma unroll
        for (uint32_t ns = 0u; ns < 8u; ++ns) {
            d0[im][ns] = 0.0f; d1[im][ns] = 0.0f; d2[im][ns] = 0.0f; d3[im][ns] = 0.0f;
        }
    }

    const uint32_t wm          = warp >> 1;
    const uint32_t wn          = warp & 1u;
    const bool     is_up_warp  = (wm >= 2u);
    const uint32_t ldm_w_row0  = wm * 32u + (lane & 15u);
    const uint32_t ldm_w_c4    = (lane >> 4) & 1u;
    const uint32_t ldm_tok_off = ((lane >> 4) * 8u) + (lane & 7u);
    const uint32_t ldm_c4_b    = (lane >> 3) & 1u;
    const bool     vt          = (t < 2u);

    const uint8_t* w_sb = is_up_warp ? (w_up_scale + static_cast<size_t>(e) * up_scale_exp_stride)
                                     : (w_gate_scale + static_cast<size_t>(e) * gate_scale_exp_stride);
    const uint32_t w_sf_row0 = col64 + (wm & 1u) * 32u + g + ((t & 1u) ? 8u : 0u);
    const bool     v_sf0     = vt && (w_sf_row0 < I);
    const bool     v_sf1     = vt && (w_sf_row0 + 16u < I);
    const bool     sf_evict  = (use_l2_hints != 0u) && evict_w;
    const uint64_t sf_ef_pol = sf_evict ? l2_evict_first_policy() : 0ull;

    auto load_wsf = [&](uint32_t row, uint32_t k128) __attribute__((always_inline)) -> uint2 {
        const uint64_t j0 = static_cast<uint64_t>(k128) << 3;
        const uint8_t* p0 = w_sb + nv4::swizzled_128x4_scale_offset(row, j0, J_h);
        const uint8_t* p1 = w_sb + nv4::swizzled_128x4_scale_offset(row, j0 + 4ull, J_h);
        if (sf_evict) {
            return make_uint2(moe_ld_evict_first_u32(p0, sf_ef_pol), moe_ld_evict_first_u32(p1, sf_ef_pol));
        }
        return make_uint2(ld_nc_u32(p0), ld_nc_u32(p1));
    };

    uint2 sfa0_cur = (n_k128 > 0u && v_sf0) ? load_wsf(w_sf_row0,       0u) : make_uint2(0u, 0u);
    uint2 sfa1_cur = (n_k128 > 0u && v_sf1) ? load_wsf(w_sf_row0 + 16u, 0u) : make_uint2(0u, 0u);

    uint32_t ph_mask = 0u;
    uint32_t w_st    = 0u;
    uint32_t xs_cur  = 0u;
    #pragma unroll 1
    for (uint32_t k128 = 0u; k128 < n_k128; ++k128) {
        if (k128 + 2u < n_k128) {
            const uint32_t w_iss = (w_st == 0u) ? 2u : (w_st - 1u);
            issue_w(w_iss, k128 + 2u);
        }
        nv4::detail::mbar_wait(&sm.mb[w_st], (ph_mask >> w_st) & 1u);
        ph_mask ^= (1u << w_st);

        uint32_t a0_0[2], a1_0[2], a2_0[2], a3_0[2];
        uint32_t a0_1[2], a1_1[2], a2_1[2], a3_1[2];
        nv4::detail::ldmatrix_x4(a0_0[0], a1_0[0], a2_0[0], a3_0[0], &sm.u.p.s_w[w_st][ldm_w_row0 +  0u][nv4::detail::swiz_w64_u4(ldm_w_row0 +  0u, ldm_w_c4)]);
        nv4::detail::ldmatrix_x4(a0_0[1], a1_0[1], a2_0[1], a3_0[1], &sm.u.p.s_w[w_st][ldm_w_row0 + 16u][nv4::detail::swiz_w64_u4(ldm_w_row0 + 16u, ldm_w_c4)]);
        nv4::detail::ldmatrix_x4(a0_1[0], a1_1[0], a2_1[0], a3_1[0], &sm.u.p.s_w[w_st][ldm_w_row0 +  0u][nv4::detail::swiz_w64_u4(ldm_w_row0 +  0u, 2u + ldm_w_c4)]);
        nv4::detail::ldmatrix_x4(a0_1[1], a1_1[1], a2_1[1], a3_1[1], &sm.u.p.s_w[w_st][ldm_w_row0 + 16u][nv4::detail::swiz_w64_u4(ldm_w_row0 + 16u, 2u + ldm_w_c4)]);

        #pragma unroll
        for (uint32_t hb = 0u; hb < 2u; ++hb) {
            if (hb >= active_hb) break;
            const bool     has_next_x = (hb + 1u < active_hb) || (k128 + 1u < n_k128);
            const uint32_t next_xs    = xs_cur ^ 1u;
            nv4::detail::cp_async_wait<0>();
            __syncthreads();
            if (has_next_x) {
                if (hb + 1u < active_hb) issue_x64_2t(next_xs, k128, hb + 1u);
                else                     issue_x64_2t(next_xs, k128 + 1u, 0u);
            }

            const uint32_t tok_q4 = (hb << 6) + (wn << 5);
            if (tok_q4 < batch) {
                const uint32_t ns0    = hb << 2;
                const uint32_t sf_idx = (wn << 5) + t * 8u + g;
                const uint32_t ra     = (wn << 5) + ldm_tok_off;
                const uint32_t rb     = ra + 16u;
                const bool     has_rb = (tok_q4 + 16u < batch);
                const uint4    sfb    = sm.u.p.s_xsf[xs_cur][sf_idx];
                uint32_t bh0, bh1, bh2, bh3, bl0, bl1, bl2, bl3;

                nv4::detail::ldmatrix_x4(bh0, bh1, bh2, bh3, &sm.u.p.s_xh[xs_cur][ra][nv4::detail::swiz_w64_u4(ra, ldm_c4_b)]);
                nv4::detail::ldmatrix_x4(bl0, bl1, bl2, bl3, &sm.u.p.s_xl[xs_cur][ra][nv4::detail::swiz_w64_u4(ra, ldm_c4_b)]);
                nv4::detail::mma_m16n8k64_nvf4_ue4m3<0u>(d0[0][ns0+0u], d1[0][ns0+0u], d2[0][ns0+0u], d3[0][ns0+0u], a0_0[0], a1_0[0], a2_0[0], a3_0[0], bh0, bh1, sfa0_cur.x, sfb.x);
                nv4::detail::mma_m16n8k64_nvf4_ue4m3<1u>(d0[0][ns0+1u], d1[0][ns0+1u], d2[0][ns0+1u], d3[0][ns0+1u], a0_0[0], a1_0[0], a2_0[0], a3_0[0], bh2, bh3, sfa0_cur.x, sfb.x);
                nv4::detail::mma_m16n8k64_nvf4_ue4m3<0u>(d0[1][ns0+0u], d1[1][ns0+0u], d2[1][ns0+0u], d3[1][ns0+0u], a0_0[1], a1_0[1], a2_0[1], a3_0[1], bh0, bh1, sfa1_cur.x, sfb.x);
                nv4::detail::mma_m16n8k64_nvf4_ue4m3<1u>(d0[1][ns0+1u], d1[1][ns0+1u], d2[1][ns0+1u], d3[1][ns0+1u], a0_0[1], a1_0[1], a2_0[1], a3_0[1], bh2, bh3, sfa1_cur.x, sfb.x);
                if (has_rb) nv4::detail::ldmatrix_x4(bh0, bh1, bh2, bh3, &sm.u.p.s_xh[xs_cur][rb][nv4::detail::swiz_w64_u4(rb, ldm_c4_b)]);
                nv4::detail::mma_m16n8k64_nvf4_ue4m3<0u>(d0[0][ns0+0u], d1[0][ns0+0u], d2[0][ns0+0u], d3[0][ns0+0u], a0_0[0], a1_0[0], a2_0[0], a3_0[0], bl0, bl1, sfa0_cur.x, sfb.z);
                nv4::detail::mma_m16n8k64_nvf4_ue4m3<1u>(d0[0][ns0+1u], d1[0][ns0+1u], d2[0][ns0+1u], d3[0][ns0+1u], a0_0[0], a1_0[0], a2_0[0], a3_0[0], bl2, bl3, sfa0_cur.x, sfb.z);
                nv4::detail::mma_m16n8k64_nvf4_ue4m3<0u>(d0[1][ns0+0u], d1[1][ns0+0u], d2[1][ns0+0u], d3[1][ns0+0u], a0_0[1], a1_0[1], a2_0[1], a3_0[1], bl0, bl1, sfa1_cur.x, sfb.z);
                nv4::detail::mma_m16n8k64_nvf4_ue4m3<1u>(d0[1][ns0+1u], d1[1][ns0+1u], d2[1][ns0+1u], d3[1][ns0+1u], a0_0[1], a1_0[1], a2_0[1], a3_0[1], bl2, bl3, sfa1_cur.x, sfb.z);
                if (has_rb) {
                    nv4::detail::ldmatrix_x4(bl0, bl1, bl2, bl3, &sm.u.p.s_xl[xs_cur][rb][nv4::detail::swiz_w64_u4(rb, ldm_c4_b)]);
                    nv4::detail::mma_m16n8k64_nvf4_ue4m3<2u>(d0[0][ns0+2u], d1[0][ns0+2u], d2[0][ns0+2u], d3[0][ns0+2u], a0_0[0], a1_0[0], a2_0[0], a3_0[0], bh0, bh1, sfa0_cur.x, sfb.x);
                    nv4::detail::mma_m16n8k64_nvf4_ue4m3<3u>(d0[0][ns0+3u], d1[0][ns0+3u], d2[0][ns0+3u], d3[0][ns0+3u], a0_0[0], a1_0[0], a2_0[0], a3_0[0], bh2, bh3, sfa0_cur.x, sfb.x);
                    nv4::detail::mma_m16n8k64_nvf4_ue4m3<2u>(d0[1][ns0+2u], d1[1][ns0+2u], d2[1][ns0+2u], d3[1][ns0+2u], a0_0[1], a1_0[1], a2_0[1], a3_0[1], bh0, bh1, sfa1_cur.x, sfb.x);
                    nv4::detail::mma_m16n8k64_nvf4_ue4m3<3u>(d0[1][ns0+3u], d1[1][ns0+3u], d2[1][ns0+3u], d3[1][ns0+3u], a0_0[1], a1_0[1], a2_0[1], a3_0[1], bh2, bh3, sfa1_cur.x, sfb.x);
                    nv4::detail::ldmatrix_x4(bh0, bh1, bh2, bh3, &sm.u.p.s_xh[xs_cur][ra][nv4::detail::swiz_w64_u4(ra, 2u + ldm_c4_b)]);
                    nv4::detail::mma_m16n8k64_nvf4_ue4m3<2u>(d0[0][ns0+2u], d1[0][ns0+2u], d2[0][ns0+2u], d3[0][ns0+2u], a0_0[0], a1_0[0], a2_0[0], a3_0[0], bl0, bl1, sfa0_cur.x, sfb.z);
                    nv4::detail::mma_m16n8k64_nvf4_ue4m3<3u>(d0[0][ns0+3u], d1[0][ns0+3u], d2[0][ns0+3u], d3[0][ns0+3u], a0_0[0], a1_0[0], a2_0[0], a3_0[0], bl2, bl3, sfa0_cur.x, sfb.z);
                    nv4::detail::mma_m16n8k64_nvf4_ue4m3<2u>(d0[1][ns0+2u], d1[1][ns0+2u], d2[1][ns0+2u], d3[1][ns0+2u], a0_0[1], a1_0[1], a2_0[1], a3_0[1], bl0, bl1, sfa1_cur.x, sfb.z);
                    nv4::detail::mma_m16n8k64_nvf4_ue4m3<3u>(d0[1][ns0+3u], d1[1][ns0+3u], d2[1][ns0+3u], d3[1][ns0+3u], a0_0[1], a1_0[1], a2_0[1], a3_0[1], bl2, bl3, sfa1_cur.x, sfb.z);
                } else {
                    nv4::detail::ldmatrix_x4(bh0, bh1, bh2, bh3, &sm.u.p.s_xh[xs_cur][ra][nv4::detail::swiz_w64_u4(ra, 2u + ldm_c4_b)]);
                }

                nv4::detail::ldmatrix_x4(bl0, bl1, bl2, bl3, &sm.u.p.s_xl[xs_cur][ra][nv4::detail::swiz_w64_u4(ra, 2u + ldm_c4_b)]);
                nv4::detail::mma_m16n8k64_nvf4_ue4m3<0u>(d0[0][ns0+0u], d1[0][ns0+0u], d2[0][ns0+0u], d3[0][ns0+0u], a0_1[0], a1_1[0], a2_1[0], a3_1[0], bh0, bh1, sfa0_cur.y, sfb.y);
                nv4::detail::mma_m16n8k64_nvf4_ue4m3<1u>(d0[0][ns0+1u], d1[0][ns0+1u], d2[0][ns0+1u], d3[0][ns0+1u], a0_1[0], a1_1[0], a2_1[0], a3_1[0], bh2, bh3, sfa0_cur.y, sfb.y);
                nv4::detail::mma_m16n8k64_nvf4_ue4m3<0u>(d0[1][ns0+0u], d1[1][ns0+0u], d2[1][ns0+0u], d3[1][ns0+0u], a0_1[1], a1_1[1], a2_1[1], a3_1[1], bh0, bh1, sfa1_cur.y, sfb.y);
                nv4::detail::mma_m16n8k64_nvf4_ue4m3<1u>(d0[1][ns0+1u], d1[1][ns0+1u], d2[1][ns0+1u], d3[1][ns0+1u], a0_1[1], a1_1[1], a2_1[1], a3_1[1], bh2, bh3, sfa1_cur.y, sfb.y);
                if (has_rb) nv4::detail::ldmatrix_x4(bh0, bh1, bh2, bh3, &sm.u.p.s_xh[xs_cur][rb][nv4::detail::swiz_w64_u4(rb, 2u + ldm_c4_b)]);
                nv4::detail::mma_m16n8k64_nvf4_ue4m3<0u>(d0[0][ns0+0u], d1[0][ns0+0u], d2[0][ns0+0u], d3[0][ns0+0u], a0_1[0], a1_1[0], a2_1[0], a3_1[0], bl0, bl1, sfa0_cur.y, sfb.w);
                nv4::detail::mma_m16n8k64_nvf4_ue4m3<1u>(d0[0][ns0+1u], d1[0][ns0+1u], d2[0][ns0+1u], d3[0][ns0+1u], a0_1[0], a1_1[0], a2_1[0], a3_1[0], bl2, bl3, sfa0_cur.y, sfb.w);
                nv4::detail::mma_m16n8k64_nvf4_ue4m3<0u>(d0[1][ns0+0u], d1[1][ns0+0u], d2[1][ns0+0u], d3[1][ns0+0u], a0_1[1], a1_1[1], a2_1[1], a3_1[1], bl0, bl1, sfa1_cur.y, sfb.w);
                nv4::detail::mma_m16n8k64_nvf4_ue4m3<1u>(d0[1][ns0+1u], d1[1][ns0+1u], d2[1][ns0+1u], d3[1][ns0+1u], a0_1[1], a1_1[1], a2_1[1], a3_1[1], bl2, bl3, sfa1_cur.y, sfb.w);
                if (has_rb) {
                    nv4::detail::ldmatrix_x4(bl0, bl1, bl2, bl3, &sm.u.p.s_xl[xs_cur][rb][nv4::detail::swiz_w64_u4(rb, 2u + ldm_c4_b)]);
                    nv4::detail::mma_m16n8k64_nvf4_ue4m3<2u>(d0[0][ns0+2u], d1[0][ns0+2u], d2[0][ns0+2u], d3[0][ns0+2u], a0_1[0], a1_1[0], a2_1[0], a3_1[0], bh0, bh1, sfa0_cur.y, sfb.y);
                    nv4::detail::mma_m16n8k64_nvf4_ue4m3<3u>(d0[0][ns0+3u], d1[0][ns0+3u], d2[0][ns0+3u], d3[0][ns0+3u], a0_1[0], a1_1[0], a2_1[0], a3_1[0], bh2, bh3, sfa0_cur.y, sfb.y);
                    nv4::detail::mma_m16n8k64_nvf4_ue4m3<2u>(d0[1][ns0+2u], d1[1][ns0+2u], d2[1][ns0+2u], d3[1][ns0+2u], a0_1[1], a1_1[1], a2_1[1], a3_1[1], bh0, bh1, sfa1_cur.y, sfb.y);
                    nv4::detail::mma_m16n8k64_nvf4_ue4m3<3u>(d0[1][ns0+3u], d1[1][ns0+3u], d2[1][ns0+3u], d3[1][ns0+3u], a0_1[1], a1_1[1], a2_1[1], a3_1[1], bh2, bh3, sfa1_cur.y, sfb.y);
                    nv4::detail::mma_m16n8k64_nvf4_ue4m3<2u>(d0[0][ns0+2u], d1[0][ns0+2u], d2[0][ns0+2u], d3[0][ns0+2u], a0_1[0], a1_1[0], a2_1[0], a3_1[0], bl0, bl1, sfa0_cur.y, sfb.w);
                    nv4::detail::mma_m16n8k64_nvf4_ue4m3<3u>(d0[0][ns0+3u], d1[0][ns0+3u], d2[0][ns0+3u], d3[0][ns0+3u], a0_1[0], a1_1[0], a2_1[0], a3_1[0], bl2, bl3, sfa0_cur.y, sfb.w);
                    nv4::detail::mma_m16n8k64_nvf4_ue4m3<2u>(d0[1][ns0+2u], d1[1][ns0+2u], d2[1][ns0+2u], d3[1][ns0+2u], a0_1[1], a1_1[1], a2_1[1], a3_1[1], bl0, bl1, sfa1_cur.y, sfb.w);
                    nv4::detail::mma_m16n8k64_nvf4_ue4m3<3u>(d0[1][ns0+3u], d1[1][ns0+3u], d2[1][ns0+3u], d3[1][ns0+3u], a0_1[1], a1_1[1], a2_1[1], a3_1[1], bl2, bl3, sfa1_cur.y, sfb.w);
                }
            }
            xs_cur = next_xs;
        }
        if (k128 + 1u < n_k128) {
            sfa0_cur = v_sf0 ? load_wsf(w_sf_row0,       k128 + 1u) : make_uint2(0u, 0u);
            sfa1_cur = v_sf1 ? load_wsf(w_sf_row0 + 16u, k128 + 1u) : make_uint2(0u, 0u);
        }
        w_st = (w_st == 2u) ? 0u : (w_st + 1u);
    }
    __syncthreads();

    if (tid == 0u) {
        sm.s_is_last = (x_disc_lines > 0u &&
                        nv4::detail::atom_global_acq_rel_add_u32(&d_num_tiles[1], 1u) == (gridDim.x * sm.s_num_tiles - 1u)) ? 1u : 0u;
    }
    nv4::detail::pdl_signal_flags(pdl_flags);

    const float    g_gs      = (w_gate_sc != nullptr) ? w_gate_sc[e] : 1.0f;
    const float    u_gs      = (w_up_sc   != nullptr) ? w_up_sc[e]   : 1.0f;
    const uint32_t lr_base   = (wm & 1u) * 32u + g;
    const uint32_t tok_start = sm.s_tok_start;
    const float    inv_6ms2  = fast_rcp_f32(6.0f * mid_scale2);
    const uint32_t q_b4      = tid & 3u;
    const uint32_t n_c64     = I >> 6;
    const bool     stream_m  = (use_l2_hints != 0u) && (tile_id + 128u < sm.s_num_tiles);
    const uint64_t mid_ef_p  = stream_m ? l2_evict_first_policy() : 0ull;

    #pragma unroll
    for (uint32_t hb = 0u; hb < 2u; ++hb) {
        if (hb >= active_hb) break;
        const uint32_t hb_tok0 = hb << 6;
        if (!is_up_warp) {
            #pragma unroll
            for (uint32_t q = 0u; q < 4u; ++q) {
                const uint32_t ns     = (hb << 2) + q;
                const uint32_t ta_loc = (wn << 5) + q * 8u + t * 2u;
                const uint32_t tb_loc = ta_loc + 1u;
                const uint32_t ta     = hb_tok0 + ta_loc;
                const uint32_t tb     = ta + 1u;
                if (ta < batch) {
                    const float sca = g_gs * sm.s_xsc[ta];
                    sm.u.s_ep[ta_loc][lr_base +  0u] = d0[0][ns] * sca;
                    sm.u.s_ep[ta_loc][lr_base +  8u] = d2[0][ns] * sca;
                    sm.u.s_ep[ta_loc][lr_base + 16u] = d0[1][ns] * sca;
                    sm.u.s_ep[ta_loc][lr_base + 24u] = d2[1][ns] * sca;
                }
                if (tb < batch) {
                    const float scb = g_gs * sm.s_xsc[tb];
                    sm.u.s_ep[tb_loc][lr_base +  0u] = d1[0][ns] * scb;
                    sm.u.s_ep[tb_loc][lr_base +  8u] = d3[0][ns] * scb;
                    sm.u.s_ep[tb_loc][lr_base + 16u] = d1[1][ns] * scb;
                    sm.u.s_ep[tb_loc][lr_base + 24u] = d3[1][ns] * scb;
                }
            }
        }
        __syncthreads();
        if (is_up_warp) {
            nv4::SwiGluActivation act_fn{};
            #pragma unroll
            for (uint32_t q = 0u; q < 4u; ++q) {
                const uint32_t ns     = (hb << 2) + q;
                const uint32_t ta_loc = (wn << 5) + q * 8u + t * 2u;
                const uint32_t tb_loc = ta_loc + 1u;
                const uint32_t ta     = hb_tok0 + ta_loc;
                const uint32_t tb     = ta + 1u;
                if (ta < batch) {
                    const float sca = u_gs * sm.s_xsc[ta];
                    sm.u.s_ep[ta_loc][lr_base +  0u] = act_fn(sm.u.s_ep[ta_loc][lr_base +  0u], d0[0][ns] * sca);
                    sm.u.s_ep[ta_loc][lr_base +  8u] = act_fn(sm.u.s_ep[ta_loc][lr_base +  8u], d2[0][ns] * sca);
                    sm.u.s_ep[ta_loc][lr_base + 16u] = act_fn(sm.u.s_ep[ta_loc][lr_base + 16u], d0[1][ns] * sca);
                    sm.u.s_ep[ta_loc][lr_base + 24u] = act_fn(sm.u.s_ep[ta_loc][lr_base + 24u], d2[1][ns] * sca);
                }
                if (tb < batch) {
                    const float scb = u_gs * sm.s_xsc[tb];
                    sm.u.s_ep[tb_loc][lr_base +  0u] = act_fn(sm.u.s_ep[tb_loc][lr_base +  0u], d1[0][ns] * scb);
                    sm.u.s_ep[tb_loc][lr_base +  8u] = act_fn(sm.u.s_ep[tb_loc][lr_base +  8u], d3[0][ns] * scb);
                    sm.u.s_ep[tb_loc][lr_base + 16u] = act_fn(sm.u.s_ep[tb_loc][lr_base + 16u], d1[1][ns] * scb);
                    sm.u.s_ep[tb_loc][lr_base + 24u] = act_fn(sm.u.s_ep[tb_loc][lr_base + 24u], d3[1][ns] * scb);
                }
            }
        }
        __syncthreads();

        const uint32_t q_loc = tid >> 2;
        const uint32_t q_tok = hb_tok0 + q_loc;
        uint8_t sf_hi = 0u, sf_lo = 0u;
        if (q_tok < batch) {
            const float* sp = &sm.u.s_ep[q_loc][q_b4 * 16u];
            const float4 f0 = *reinterpret_cast<const float4*>(sp +  0u);
            const float4 f1 = *reinterpret_cast<const float4*>(sp +  4u);
            const float4 f2 = *reinterpret_cast<const float4*>(sp +  8u);
            const float4 f3 = *reinterpret_cast<const float4*>(sp + 12u);
            const float bmax = fmaxf(
                fmaxf(fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f0.z), fabsf(f0.w))),
                      fmaxf(fmaxf(fabsf(f1.x), fabsf(f1.y)), fmaxf(fabsf(f1.z), fabsf(f1.w)))),
                fmaxf(fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f2.z), fabsf(f2.w))),
                      fmaxf(fmaxf(fabsf(f3.x), fabsf(f3.y)), fmaxf(fabsf(f3.z), fabsf(f3.w)))));
            uint2 qh, ql;
            nv4::detail::quant_block16_2term_f32_regs(
                f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w,
                f2.x, f2.y, f2.z, f2.w, f3.x, f3.y, f3.z, f3.w,
                bmax, mid_scale2, inv_6ms2, qh, ql, sf_hi, sf_lo);
            const size_t p_slot = static_cast<size_t>(tok_start + q_tok);
            const size_t q_off  = p_slot * (I >> 1) + static_cast<size_t>(col64 >> 1) + static_cast<size_t>(q_b4) * 8u;
            if (stream_m) {
                moe_hc_st_evict_first_u2(mid_q_hi + q_off, mid_ef_p, qh);
                moe_hc_st_evict_first_u2(mid_q_lo + q_off, mid_ef_p, ql);
            } else {
                *reinterpret_cast<uint2*>(mid_q_hi + q_off) = qh;
                *reinterpret_cast<uint2*>(mid_q_lo + q_off) = ql;
            }
        }
        const uint32_t hi_u = static_cast<uint32_t>(sf_hi);
        const uint32_t h01  = hi_u | (__shfl_xor_sync(0xffffffffu, hi_u, 1) << 8);
        const uint32_t h03  = h01  | (__shfl_xor_sync(0xffffffffu, h01,  2) << 16);
        const uint32_t lo_u = static_cast<uint32_t>(sf_lo);
        const uint32_t l01  = lo_u | (__shfl_xor_sync(0xffffffffu, lo_u, 1) << 8);
        const uint32_t l03  = l01  | (__shfl_xor_sync(0xffffffffu, l01,  2) << 16);
        if (q_tok < batch && q_b4 == 0u) {
            const size_t p_slot = static_cast<size_t>(tok_start + q_tok);
            if (stream_m) {
                moe_hc_st_evict_first_u2(&mid_sf_u2[p_slot * n_c64 + blockIdx.x], mid_ef_p, make_uint2(h03, l03));
            } else {
                mid_sf_u2[p_slot * n_c64 + blockIdx.x] = make_uint2(h03, l03);
            }
        }
        if (hb + 1u < active_hb) __syncthreads();
    }

    if (sm.s_is_last != 0u && x_disc_lines > 0u) {
        for (uint32_t li = tid; li < x_disc_lines; li += 256u) {
            l2_discard_128b(x_q_2t + static_cast<size_t>(li) * 128ull);
        }
    }
#else
    (void)tmapW0; (void)tmapW1; (void)x_q_2t; (void)x_sf_2t; (void)x_scale2;
    (void)w_gate_scale; (void)w_up_scale; (void)w_gate_sc; (void)w_up_sc;
    (void)d_tiles; (void)d_num_tiles; (void)d_sorted_tok; (void)mid_q_hi; (void)mid_q_lo; (void)mid_sf_u2;
    (void)H; (void)I; (void)gate_scale_exp_stride; (void)up_scale_exp_stride;
    (void)mid_scale2; (void)x_disc_lines; (void)pdl_flags; (void)use_l2_hints;
#endif
}

static __device__ __forceinline__ void red_add_f16x8(void* addr, uint4 v) {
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

template <bool ACCUMULATE>
static __global__ void __launch_bounds__(256) k_qwen4_moe_f16_to_bf16_vec_hband(
    const __half* __restrict__ acc_f16,
    __nv_bfloat16* __restrict__ out_bf16,
    uint64_t total_elems,
    bool discard_acc,
    uint32_t pdl_flags,
    uint32_t M,
    uint32_t H,
    uint32_t hband_n,
    float inv_prescale)
{
    nv4::detail::pdl_wait_flags(pdl_flags);
    const uint64_t idx4 = static_cast<uint64_t>(blockIdx.x) * 256ull + threadIdx.x;
    const uint64_t off  = idx4 << 2;
    uint64_t src_off = off;
    if (off < total_elems && hband_n > 0u) {
        const uint32_t n_tiles_h  = H >> 7;
        const uint32_t band_H     = hband_n << 7;
        const uint32_t warp_idx   = static_cast<uint32_t>(idx4 >> 5);
        const uint32_t tok        = warp_idx / n_tiles_h;
        const uint32_t tile_col   = warp_idx - tok * n_tiles_h;
        const uint32_t band       = tile_col / hband_n;
        const uint32_t local_tile = tile_col - band * hband_n;
        const uint32_t local_col  = (local_tile << 7) + ((static_cast<uint32_t>(idx4) & 31u) << 2);
        src_off = (static_cast<uint64_t>(band) * static_cast<uint64_t>(M) + static_cast<uint64_t>(tok)) *
                      static_cast<uint64_t>(band_H) +
                  static_cast<uint64_t>(local_col);
    }
    const bool do_disc = discard_acc && ((off & 63ull) == 0ull) && (off + 64ull <= total_elems) &&
                         ((reinterpret_cast<uintptr_t>(acc_f16) & 127u) == 0u);
    if (off + 4ull <= total_elems) {
        const uint2 mh = nv4::detail::pdl_ld_u2(reinterpret_cast<const uint2*>(acc_f16 + src_off));
        const float2 ha = __half22float2(*reinterpret_cast<const __half2*>(&mh.x));
        const float2 hb = __half22float2(*reinterpret_cast<const __half2*>(&mh.y));
        const float4 v = make_float4(ha.x * inv_prescale, ha.y * inv_prescale,
                                     hb.x * inv_prescale, hb.y * inv_prescale);
        uint2 out_u2;
        if constexpr (ACCUMULATE) {
            const uint2 prev = *reinterpret_cast<const uint2*>(out_bf16 + off);
            out_u2 = pack_bf16x4(make_float4(
                v.x + bf16x2_lo_f32(prev.x), v.y + bf16x2_hi_f32(prev.x),
                v.z + bf16x2_lo_f32(prev.y), v.w + bf16x2_hi_f32(prev.y)));
        } else {
            out_u2 = pack_bf16x4(v);
        }
        *reinterpret_cast<uint2*>(out_bf16 + off) = out_u2;
    }
    __syncwarp();
    if (do_disc) {
        l2_discard_128b(acc_f16 + src_off);
    }
}

static constexpr uint32_t kQwen4MoeDown1tSmemBm128     = 70656u; /* 1 CTA/SM (BN=256) */
static constexpr uint32_t kQwen4MoeDown1tSmemBm64      = 43008u; /* 42 KiB -> 2 CTAs/SM (BN=256) */
static constexpr uint32_t kQwen4MoeDown1tSmemBn128_16w = 49408u; /* 48.25 KiB -> 2 CTAs/SM (16 warps/SM, 3-stage TMA, BN=128) */
static constexpr uint32_t kQwen4MoeDown2tSmemBn128_16w = 49408u; /* 48.25 KiB -> 2 CTAs/SM (16 warps/SM, 2-stage 2-term TMA, BN=128) */

/* Sprint 35A+41A: 16-Warp/SM 3-Stage TMA MoE Down (BN=128, BM_STEP=128, 256 threads x 2 CTAs/SM, REG<=128, STACK:0).
 * Loops over 128-token chunks for BM=192/256 tiles while keeping w_down[e] L2-hot across chunks! */
template <bool ACC_F16 = false, bool DUAL_L2 = false>
static __global__ void __launch_bounds__(256, 2)
k_qwen4_moe_down_1term_band_tma_bn128_16w(
    const __grid_constant__ CUtensorMap tmapW,
    const __grid_constant__ CUtensorMap tmapW_keep,
    const __grid_constant__ CUtensorMap tmapMh,
    const uint2* __restrict__ mid_sf_1t,
    const uint8_t* __restrict__ w_down_scale,
    const float* __restrict__ w_down_sc,
    nv4::MoeTileMeta* __restrict__ d_tiles,
    const uint32_t* __restrict__ d_num_tiles,
    const int32_t* __restrict__ d_sorted_tok,
    const float* __restrict__ d_sorted_w,
    void* __restrict__ acc_band_base,
    uint32_t H,
    uint32_t I,
    size_t down_scale_exp_stride,
    float mid_scale2,
    uint32_t band_idx,
    uint32_t hband_n128,
    bool forward_tiles,
    bool is_final_band,
    uint32_t pdl_flags,
    uint32_t use_l2_hints,
    float acc_prescale = 0.5f)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    const uint32_t num_tiles = nv4::detail::pdl_ld_u32(&d_num_tiles[0]);
    const uint32_t tile_pos  = ((hband_n128 & (hband_n128 - 1u)) == 0u)
                                   ? (blockIdx.x >> (static_cast<uint32_t>(__ffs(static_cast<int>(hband_n128)) - 1)))
                                   : (blockIdx.x / hband_n128);
    if (tile_pos >= num_tiles) {
        nv4::detail::pdl_wait_flags(pdl_flags);
        return;
    }
    const uint32_t local_n = ((hband_n128 & (hband_n128 - 1u)) == 0u)
                                 ? (blockIdx.x & (hband_n128 - 1u))
                                 : (blockIdx.x - tile_pos * hband_n128);
    const uint32_t n_tile  = band_idx * hband_n128 + local_n;
    const uint32_t tile_id = forward_tiles ? tile_pos : (num_tiles - 1u - tile_pos);

    uint32_t e, batch, tok_start;
    bool evict_fwd;
    nv4::detail::moe_load_tile_meta(&d_tiles[tile_id], e, evict_fwd, batch, tok_start);

    bool evict_w = evict_fwd;
    if (!forward_tiles) {
        uint32_t prev_ex = 0xffffffffu;
        if (tile_id > 0u) {
            const uint32_t pw = nv4::detail::pdl_ld_u32(reinterpret_cast<const uint32_t*>(&d_tiles[tile_id - 1u]));
            prev_ex = pw & 0x7fffu;
        }
        evict_w = (tile_id == 0u) || (prev_ex != e);
    }

    const uint32_t tid      = threadIdx.x;
    const uint32_t warp     = tid >> 5;
    const uint32_t lane     = tid & 31u;
    const uint32_t wn       = warp >> 2; /* 0..1 -> 64 H-rows/warp */
    const uint32_t wm       = warp & 3u; /* 0..3 -> 32 toks/warp */
    const uint32_t g        = lane >> 2;
    const uint32_t t        = lane & 3u;
    const uint32_t row_base = n_tile * 128u;
    const uint32_t g_w_row0 = e * H + row_base;
    const uint32_t n_k128   = I >> 7;
    const uint64_t J_i      = static_cast<uint64_t>(I >> 4);
    const bool     evict_mh = (local_n + 1u == hband_n128) && (is_final_band || (tile_pos + 160u < num_tiles));
    const uint64_t mh_pol   = (tid == 0u && use_l2_hints != 0u && evict_mh) ? l2_evict_first_policy() : 0ull;
    constexpr uint32_t kWBytes = 8192u;

    extern __shared__ __align__(1024) uint8_t dsm[];
    using EpElemT = typename std::conditional<ACC_F16, __half, __nv_bfloat16>::type;
    struct Sm {
        union {
            struct {
                alignas(128) uint4 s_xh[3][128][4]; /* 24,576 B */
                alignas(128) uint4 s_w[3][128][4];  /* 24,576 B */
            } p;
            struct {
                alignas(128) EpElemT  s_out[128][136]; /* 34,816 B */
                alignas(16)  uint32_t s_toks[128];     /*    512 B */
                alignas(16)  float    s_rw[128];       /*    512 B */
            } e;
        } u;
        uint64_t mb[3];
        uint64_t mb_early;
    };
    static_assert(sizeof(Sm) <= kQwen4MoeDown1tSmemBn128_16w, "MoE Down BN128 16w SMEM exceeds 2-CTA/SM budget");
    Sm& sm = *reinterpret_cast<Sm*>(dsm);

    if (tid == 0u) {
        nv4::detail::mbar_init(&sm.mb[0], 1u);
        nv4::detail::mbar_init(&sm.mb[1], 1u);
        nv4::detail::mbar_init(&sm.mb[2], 1u);
        nv4::detail::mbar_init(&sm.mb_early, 1u);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();

    const uint32_t warp_tok0     = wm * 32u;
    const uint32_t ldm_tok_local = (lane & 7u) + ((lane >> 4) * 8u);
    const uint32_t ldm_c4_half   = (lane >> 3) & 1u;
    const uint32_t ldm_w_row0    = wn * 64u + (lane & 15u);
    const uint32_t ldm_w_c4_off  = (lane >> 4) & 1u;
    const uint32_t r0            = row_base + wn * 64u + g + ((t & 1u) ? 8u : 0u);
    const bool     vt            = (t < 2u);
    const uint32_t t0_loc        = warp_tok0 + t * 8u + g;
    const uint32_t x0            = warp_tok0 + ldm_tok_local;
    const uint8_t* w_sb          = w_down_scale + static_cast<size_t>(e) * down_scale_exp_stride;
    const float    w_gs          = ((w_down_sc != nullptr) ? w_down_sc[e] : 1.0f) * mid_scale2 * (ACC_F16 ? acc_prescale : 1.0f);
    const uint32_t acc_stride    = hband_n128 << 7;
    const uint32_t acc_col_base  = local_n << 7;

    uint32_t ph_mask  = 0u;
    uint32_t early_ph = 0u;
    for (uint32_t m_off = 0u; m_off < batch; m_off += 128u) {
        if (m_off > 0u) __syncthreads();
        const uint32_t cur_batch     = (batch - m_off < 128u) ? (batch - m_off) : 128u;
        const uint32_t cur_tok_start = tok_start + m_off;
        const bool     is_last_chunk = (m_off + 128u >= batch);
        const bool     need_hi       = (cur_batch > 64u);
        const uint32_t mid_bytes     = need_hi ? 8192u : 4096u;
        const uint32_t tx_bytes      = kWBytes + mid_bytes;
        const bool     sf_evict      = (use_l2_hints != 0u) && evict_w && is_last_chunk;
        const bool     keep_w        = DUAL_L2 && (use_l2_hints != 0u) && !(evict_w && is_last_chunk);
        const uint64_t w_pol         = (tid == 0u && use_l2_hints != 0u)
                                           ? nv4::detail::l2_policy_for_tile(evict_w && is_last_chunk)
                                           : 0ull;
        const uint64_t sf_ef_pol     = sf_evict ? l2_evict_first_policy() : 0ull;

        if (n_k128 > 0u && tid == 0u) {
            nv4::detail::mbar_expect_tx(&sm.mb_early, kWBytes);
            if constexpr (DUAL_L2) {
                if (keep_w) {
                    nv4::detail::tma_load_2d_hint(&sm.u.p.s_w[0][0][0], &tmapW_keep, &sm.mb_early, 0, static_cast<int32_t>(g_w_row0), w_pol);
                } else if (use_l2_hints != 0u) {
                    nv4::detail::tma_load_2d_hint(&sm.u.p.s_w[0][0][0], &tmapW, &sm.mb_early, 0, static_cast<int32_t>(g_w_row0), w_pol);
                } else {
                    nv4::detail::tma_load_2d(&sm.u.p.s_w[0][0][0], &tmapW, &sm.mb_early, 0, static_cast<int32_t>(g_w_row0));
                }
            } else {
                if (use_l2_hints != 0u) {
                    nv4::detail::tma_load_2d_hint(&sm.u.p.s_w[0][0][0], &tmapW, &sm.mb_early, 0, static_cast<int32_t>(g_w_row0), w_pol);
                } else {
                    nv4::detail::tma_load_2d(&sm.u.p.s_w[0][0][0], &tmapW, &sm.mb_early, 0, static_cast<int32_t>(g_w_row0));
                }
            }
        }
        if (m_off == 0u) nv4::detail::pdl_wait_flags(pdl_flags);

        auto issue_mh = [&](uint32_t st, int32_t kc) {
            if (use_l2_hints != 0u && evict_mh) {
                nv4::detail::tma_load_2d_hint(&sm.u.p.s_xh[st][0][0], &tmapMh, &sm.mb[st], kc, static_cast<int32_t>(cur_tok_start), mh_pol);
                if (need_hi) nv4::detail::tma_load_2d_hint(&sm.u.p.s_xh[st][64][0], &tmapMh, &sm.mb[st], kc, static_cast<int32_t>(cur_tok_start + 64u), mh_pol);
            } else {
                nv4::detail::tma_load_2d(&sm.u.p.s_xh[st][0][0], &tmapMh, &sm.mb[st], kc, static_cast<int32_t>(cur_tok_start));
                if (need_hi) nv4::detail::tma_load_2d(&sm.u.p.s_xh[st][64][0], &tmapMh, &sm.mb[st], kc, static_cast<int32_t>(cur_tok_start + 64u));
            }
        };
        auto issue = [&](uint32_t st, uint32_t k128) {
            if (tid == 0u) {
                nv4::detail::mbar_expect_tx(&sm.mb[st], tx_bytes);
                const int32_t kc = static_cast<int32_t>(k128 << 6);
                issue_mh(st, kc);
                if constexpr (DUAL_L2) {
                    if (keep_w) {
                        nv4::detail::tma_load_2d_hint(&sm.u.p.s_w[st][0][0], &tmapW_keep, &sm.mb[st], kc, static_cast<int32_t>(g_w_row0), w_pol);
                    } else if (use_l2_hints != 0u) {
                        nv4::detail::tma_load_2d_hint(&sm.u.p.s_w[st][0][0], &tmapW, &sm.mb[st], kc, static_cast<int32_t>(g_w_row0), w_pol);
                    } else {
                        nv4::detail::tma_load_2d(&sm.u.p.s_w[st][0][0], &tmapW, &sm.mb[st], kc, static_cast<int32_t>(g_w_row0));
                    }
                } else {
                    if (use_l2_hints != 0u) {
                        nv4::detail::tma_load_2d_hint(&sm.u.p.s_w[st][0][0], &tmapW, &sm.mb[st], kc, static_cast<int32_t>(g_w_row0), w_pol);
                    } else {
                        nv4::detail::tma_load_2d(&sm.u.p.s_w[st][0][0], &tmapW, &sm.mb[st], kc, static_cast<int32_t>(g_w_row0));
                    }
                }
            }
        };
        if (n_k128 > 0u && tid == 0u) {
            nv4::detail::mbar_expect_tx(&sm.mb[0], mid_bytes);
            issue_mh(0u, 0);
        }
        if (n_k128 > 1u) issue(1u, 1u);

        float d0[4][4], d1[4][4], d2[4][4], d3[4][4];
        #pragma unroll
        for (int im = 0; im < 4; ++im) {
            #pragma unroll
            for (int in = 0; in < 4; ++in) {
                d0[im][in] = 0.0f; d1[im][in] = 0.0f; d2[im][in] = 0.0f; d3[im][in] = 0.0f;
            }
        }

        const bool wm_active = (warp_tok0 < cur_batch);
        auto load_wsf = [&](uint32_t row, uint32_t k128) __attribute__((always_inline)) -> uint2 {
            const uint64_t j0 = static_cast<uint64_t>(k128) << 3;
            const uint8_t* p0 = w_sb + nv4::swizzled_128x4_scale_offset(row, j0, J_i);
            const uint8_t* p1 = w_sb + nv4::swizzled_128x4_scale_offset(row, j0 + 4ull, J_i);
            if (sf_evict) return make_uint2(moe_ld_evict_first_u32(p0, sf_ef_pol), moe_ld_evict_first_u32(p1, sf_ef_pol));
            return make_uint2(ld_nc_u32(p0), ld_nc_u32(p1));
        };
        uint2 sfa0 = (n_k128 > 0u && wm_active && vt && r0 +  0u < H) ? load_wsf(r0 +  0u, 0u) : make_uint2(0u, 0u);
        uint2 sfa1 = (n_k128 > 0u && wm_active && vt && r0 + 16u < H) ? load_wsf(r0 + 16u, 0u) : make_uint2(0u, 0u);
        uint2 sfa2 = (n_k128 > 0u && wm_active && vt && r0 + 32u < H) ? load_wsf(r0 + 32u, 0u) : make_uint2(0u, 0u);
        uint2 sfa3 = (n_k128 > 0u && wm_active && vt && r0 + 48u < H) ? load_wsf(r0 + 48u, 0u) : make_uint2(0u, 0u);
        uint2 sfb0 = (n_k128 > 0u && t0_loc < cur_batch)
                         ? nv4::detail::pdl_ld_u2(&mid_sf_1t[static_cast<size_t>(cur_tok_start + t0_loc) * n_k128])
                         : make_uint2(0u, 0u);

        uint32_t st = 0u;
        for (uint32_t k128 = 0u; k128 < n_k128; ++k128) {
            if (k128 + 2u < n_k128) {
                const uint32_t st_iss = (st == 0u) ? 2u : (st - 1u);
                issue(st_iss, k128 + 2u);
            }
            if (k128 == 0u) {
                nv4::detail::mbar_wait(&sm.mb_early, early_ph);
                early_ph ^= 1u;
            }
            nv4::detail::mbar_wait(&sm.mb[st], (ph_mask >> st) & 1u);
            ph_mask ^= (1u << st);

            uint32_t a0[4], a1[4], a2[4], a3[4];
            uint32_t bh0 = 0u, bh1 = 0u, bh2 = 0u, bh3 = 0u;
            uint32_t bn0 = 0u, bn1 = 0u, bn2 = 0u, bn3 = 0u;
            const uint32_t c4w = 2u + ldm_w_c4_off;
            const uint32_t c4x = 2u + ldm_c4_half;

            if (wm_active) {
                const uint32_t sfa_x[4] = {sfa0.x, sfa1.x, sfa2.x, sfa3.x};
                const uint32_t sfb_x    = sfb0.x;
                nv4::detail::ldmatrix_x4(a0[0], a1[0], a2[0], a3[0], &sm.u.p.s_w[st][ldm_w_row0 +  0u][nv4::detail::swiz_w64_u4(ldm_w_row0 +  0u, ldm_w_c4_off)]);
                nv4::detail::ldmatrix_x4(a0[1], a1[1], a2[1], a3[1], &sm.u.p.s_w[st][ldm_w_row0 + 16u][nv4::detail::swiz_w64_u4(ldm_w_row0 + 16u, ldm_w_c4_off)]);
                nv4::detail::ldmatrix_x4(bh0, bh1, bh2, bh3,         &sm.u.p.s_xh[st][x0 +  0u][nv4::detail::swiz_w64_u4(x0 +  0u, ldm_c4_half)]);
                nv4::detail::ldmatrix_x4(a0[2], a1[2], a2[2], a3[2], &sm.u.p.s_w[st][ldm_w_row0 + 32u][nv4::detail::swiz_w64_u4(ldm_w_row0 + 32u, ldm_w_c4_off)]);
                nv4::detail::ldmatrix_x4(a0[3], a1[3], a2[3], a3[3], &sm.u.p.s_w[st][ldm_w_row0 + 48u][nv4::detail::swiz_w64_u4(ldm_w_row0 + 48u, ldm_w_c4_off)]);
                nv4::detail::ldmatrix_x4(bn0, bn1, bn2, bn3,         &sm.u.p.s_xh[st][x0 + 16u][nv4::detail::swiz_w64_u4(x0 + 16u, ldm_c4_half)]);
                #pragma unroll
                for (int im = 0; im < 4; ++im) {
                    nv4::detail::mma_m16n8k64_nvf4_ue4m3<0u>(d0[im][0], d1[im][0], d2[im][0], d3[im][0], a0[im], a1[im], a2[im], a3[im], bh0, bh1, sfa_x[im], sfb_x);
                    nv4::detail::mma_m16n8k64_nvf4_ue4m3<1u>(d0[im][1], d1[im][1], d2[im][1], d3[im][1], a0[im], a1[im], a2[im], a3[im], bh2, bh3, sfa_x[im], sfb_x);
                }
                nv4::detail::ldmatrix_x4(bh0, bh1, bh2, bh3, &sm.u.p.s_xh[st][x0 + 0u][nv4::detail::swiz_w64_u4(x0 + 0u, c4x)]);
                #pragma unroll
                for (int im = 0; im < 4; ++im) {
                    nv4::detail::mma_m16n8k64_nvf4_ue4m3<2u>(d0[im][2], d1[im][2], d2[im][2], d3[im][2], a0[im], a1[im], a2[im], a3[im], bn0, bn1, sfa_x[im], sfb_x);
                    nv4::detail::mma_m16n8k64_nvf4_ue4m3<3u>(d0[im][3], d1[im][3], d2[im][3], d3[im][3], a0[im], a1[im], a2[im], a3[im], bn2, bn3, sfa_x[im], sfb_x);
                    const uint32_t rw = ldm_w_row0 + static_cast<uint32_t>(im) * 16u;
                    nv4::detail::ldmatrix_x4(a0[im], a1[im], a2[im], a3[im], &sm.u.p.s_w[st][rw][nv4::detail::swiz_w64_u4(rw, c4w)]);
                }
            }

            const uint32_t sfa_y[4] = {sfa0.y, sfa1.y, sfa2.y, sfa3.y};
            const uint32_t sfb_y    = sfb0.y;
            if (k128 + 1u < n_k128 && wm_active) {
                sfa0 = (vt && r0 +  0u < H) ? load_wsf(r0 +  0u, k128 + 1u) : make_uint2(0u, 0u);
                sfa1 = (vt && r0 + 16u < H) ? load_wsf(r0 + 16u, k128 + 1u) : make_uint2(0u, 0u);
                sfa2 = (vt && r0 + 32u < H) ? load_wsf(r0 + 32u, k128 + 1u) : make_uint2(0u, 0u);
                sfa3 = (vt && r0 + 48u < H) ? load_wsf(r0 + 48u, k128 + 1u) : make_uint2(0u, 0u);
                sfb0 = (t0_loc < cur_batch)
                           ? nv4::detail::pdl_ld_u2(&mid_sf_1t[static_cast<size_t>(cur_tok_start + t0_loc) * n_k128 + (k128 + 1u)])
                           : make_uint2(0u, 0u);
            }

            if (wm_active) {
                nv4::detail::ldmatrix_x4(bn0, bn1, bn2, bn3, &sm.u.p.s_xh[st][x0 + 16u][nv4::detail::swiz_w64_u4(x0 + 16u, c4x)]);
                #pragma unroll
                for (int im = 0; im < 4; ++im) {
                    nv4::detail::mma_m16n8k64_nvf4_ue4m3<0u>(d0[im][0], d1[im][0], d2[im][0], d3[im][0], a0[im], a1[im], a2[im], a3[im], bh0, bh1, sfa_y[im], sfb_y);
                    nv4::detail::mma_m16n8k64_nvf4_ue4m3<1u>(d0[im][1], d1[im][1], d2[im][1], d3[im][1], a0[im], a1[im], a2[im], a3[im], bh2, bh3, sfa_y[im], sfb_y);
                }
                #pragma unroll
                for (int im = 0; im < 4; ++im) {
                    nv4::detail::mma_m16n8k64_nvf4_ue4m3<2u>(d0[im][2], d1[im][2], d2[im][2], d3[im][2], a0[im], a1[im], a2[im], a3[im], bn0, bn1, sfa_y[im], sfb_y);
                    nv4::detail::mma_m16n8k64_nvf4_ue4m3<3u>(d0[im][3], d1[im][3], d2[im][3], d3[im][3], a0[im], a1[im], a2[im], a3[im], bn2, bn3, sfa_y[im], sfb_y);
                }
            }
            __syncthreads();
            st = (st == 2u) ? 0u : (st + 1u);
        }

        if (is_last_chunk) nv4::detail::pdl_signal_flags(pdl_flags);

        if (tid < 128u) {
            if (tid < cur_batch) {
                sm.u.e.s_toks[tid] = nv4::detail::pdl_ld_u32(reinterpret_cast<const uint32_t*>(&d_sorted_tok[cur_tok_start + tid]));
                sm.u.e.s_rw[tid]   = pdl_load_dep_f32(&d_sorted_w[cur_tok_start + tid]) * w_gs;
            } else {
                sm.u.e.s_toks[tid] = 0u;
                sm.u.e.s_rw[tid]   = 0.0f;
            }
        }
        __syncthreads();

        if (wm_active) {
            #pragma unroll
            for (uint32_t im = 0u; im < 4u; ++im) {
                const uint32_t rr0 = wn * 64u + im * 16u + g;
                const uint32_t rr1 = rr0 + 8u;
                #pragma unroll
                for (uint32_t in = 0u; in < 4u; ++in) {
                    const uint32_t ta = warp_tok0 + in * 8u + t * 2u;
                    const uint32_t tb = ta + 1u;
                    if (ta < cur_batch) {
                        const float sa = sm.u.e.s_rw[ta];
                        if constexpr (ACC_F16) {
                            sm.u.e.s_out[ta][rr0] = __float2half_rn(d0[im][in] * sa);
                            sm.u.e.s_out[ta][rr1] = __float2half_rn(d2[im][in] * sa);
                        } else {
                            sm.u.e.s_out[ta][rr0] = __float2bfloat16_rn(d0[im][in] * sa);
                            sm.u.e.s_out[ta][rr1] = __float2bfloat16_rn(d2[im][in] * sa);
                        }
                    }
                    if (tb < cur_batch) {
                        const float sb = sm.u.e.s_rw[tb];
                        if constexpr (ACC_F16) {
                            sm.u.e.s_out[tb][rr0] = __float2half_rn(d1[im][in] * sb);
                            sm.u.e.s_out[tb][rr1] = __float2half_rn(d3[im][in] * sb);
                        } else {
                            sm.u.e.s_out[tb][rr0] = __float2bfloat16_rn(d1[im][in] * sb);
                            sm.u.e.s_out[tb][rr1] = __float2bfloat16_rn(d3[im][in] * sb);
                        }
                    }
                }
            }
        }
        __syncthreads();

        if constexpr (ACC_F16) {
            const uint32_t sub_t = lane >> 4;        /* 0..1 -> 2 tokens per warp in parallel! */
            const uint32_t c0    = (lane & 15u) * 8u; /* 16 * 8 = 128 halfs */
            for (uint32_t tok = warp * 2u + sub_t; tok < cur_batch; tok += 16u) {
                __half* dst = reinterpret_cast<__half*>(acc_band_base) +
                              static_cast<size_t>(sm.u.e.s_toks[tok]) * acc_stride + acc_col_base;
                if (row_base + c0 + 8u <= H) {
                    const uint4 v0 = *reinterpret_cast<const uint4*>(&sm.u.e.s_out[tok][c0]);
                    red_add_f16x8(dst + c0, v0);
                }
            }
        } else {
            const uint32_t c0 = lane * 4u; /* 32 * 4 = 128 floats */
            for (uint32_t tok = warp; tok < cur_batch; tok += 8u) {
                float* dst = reinterpret_cast<float*>(acc_band_base) +
                             static_cast<size_t>(sm.u.e.s_toks[tok]) * acc_stride + acc_col_base;
                if (row_base + c0 + 4u <= H) {
                    const uint2 v0 = *reinterpret_cast<const uint2*>(&sm.u.e.s_out[tok][c0]);
                    nv4::detail::red_add_f32x4(dst + c0,
                                               bf16x2_lo_f32(v0.x), bf16x2_hi_f32(v0.x),
                                               bf16x2_lo_f32(v0.y), bf16x2_hi_f32(v0.y));
                }
            }
        }
    }
#else
    (void)tmapW; (void)tmapW_keep; (void)tmapMh; (void)mid_sf_1t; (void)w_down_scale; (void)w_down_sc;
    (void)d_tiles; (void)d_num_tiles; (void)d_sorted_tok; (void)d_sorted_w; (void)acc_band_base;
    (void)H; (void)I; (void)down_scale_exp_stride; (void)mid_scale2; (void)band_idx;
    (void)hband_n128; (void)forward_tiles; (void)is_final_band; (void)pdl_flags; (void)use_l2_hints;
    (void)acc_prescale;
#endif
}

/* Sprint 41A: 2-CTA/SM (16 Warps/SM) 2-Stage TMA Exact 2-Term MoE Down (BN=128, BM_STEP=128, 49,408 B SMEM)
 * for L0/L1/L39! Replaces 1-CTA/SM 8-warp/SM bn256 with 2x occupancy + 8 MiB L2-hot FP32 bands + Dual-TMA L2 reuse! */
static __global__ void __launch_bounds__(256, 2)
k_qwen4_moe_down_2term_band_tma_bn128_16w(
    const __grid_constant__ CUtensorMap tmapW,
    const __grid_constant__ CUtensorMap tmapW_keep,
    const __grid_constant__ CUtensorMap tmapMh,
    const __grid_constant__ CUtensorMap tmapMl,
    const uint4* __restrict__ mid_sf_u4,
    const uint8_t* __restrict__ w_down_scale,
    const float* __restrict__ w_down_sc,
    nv4::MoeTileMeta* __restrict__ d_tiles,
    const uint32_t* __restrict__ d_num_tiles,
    const int32_t* __restrict__ d_sorted_tok,
    const float* __restrict__ d_sorted_w,
    float* __restrict__ acc_band_base,
    uint32_t H,
    uint32_t I,
    size_t down_scale_exp_stride,
    float mid_scale2,
    uint32_t band_idx,
    uint32_t hband_n128,
    bool forward_tiles,
    bool is_final_band,
    uint32_t pdl_flags,
    uint32_t use_l2_hints)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    const uint32_t num_tiles = nv4::detail::pdl_ld_u32(&d_num_tiles[0]);
    const uint32_t tile_pos  = ((hband_n128 & (hband_n128 - 1u)) == 0u)
                                   ? (blockIdx.x >> (static_cast<uint32_t>(__ffs(static_cast<int>(hband_n128)) - 1)))
                                   : (blockIdx.x / hband_n128);
    if (tile_pos >= num_tiles) {
        nv4::detail::pdl_wait_flags(pdl_flags);
        return;
    }
    const uint32_t local_n = ((hband_n128 & (hband_n128 - 1u)) == 0u)
                                 ? (blockIdx.x & (hband_n128 - 1u))
                                 : (blockIdx.x - tile_pos * hband_n128);
    const uint32_t n_tile  = band_idx * hband_n128 + local_n;
    const uint32_t tile_id = forward_tiles ? tile_pos : (num_tiles - 1u - tile_pos);

    uint32_t e, batch, tok_start;
    bool evict_fwd;
    nv4::detail::moe_load_tile_meta(&d_tiles[tile_id], e, evict_fwd, batch, tok_start);

    bool evict_w = evict_fwd;
    if (!forward_tiles) {
        uint32_t prev_ex = 0xffffffffu;
        if (tile_id > 0u) {
            const uint32_t pw = nv4::detail::pdl_ld_u32(reinterpret_cast<const uint32_t*>(&d_tiles[tile_id - 1u]));
            prev_ex = pw & 0x7fffu;
        }
        evict_w = (tile_id == 0u) || (prev_ex != e);
    }

    const uint32_t tid      = threadIdx.x;
    const uint32_t warp     = tid >> 5;
    const uint32_t lane     = tid & 31u;
    const uint32_t wn       = warp >> 2;
    const uint32_t wm       = warp & 3u;
    const uint32_t g        = lane >> 2;
    const uint32_t t        = lane & 3u;
    const uint32_t row_base = n_tile * 128u;
    const uint32_t g_w_row0 = e * H + row_base;
    const uint32_t n_k128   = I >> 7;
    const uint64_t J_i      = static_cast<uint64_t>(I >> 4);
    const bool     evict_mh = (local_n + 1u == hband_n128) && (is_final_band || (tile_pos + 96u < num_tiles));
    const uint64_t mh_pol   = (tid == 0u && use_l2_hints != 0u && evict_mh) ? l2_evict_first_policy() : 0ull;
    constexpr uint32_t kWBytes = 8192u;

    extern __shared__ __align__(1024) uint8_t dsm[];
    struct Sm {
        union {
            struct {
                alignas(128) uint4 s_xh[2][128][4]; /* 16,384 B */
                alignas(128) uint4 s_xl[2][128][4]; /* 16,384 B */
                alignas(128) uint4 s_w[2][128][4];  /* 16,384 B */
            } p;                                    /* 49,152 B */
            struct {
                alignas(128) __nv_bfloat16 s_out[128][136]; /* 34,816 B */
                alignas(16)  uint32_t      s_toks[128];     /*    512 B */
                alignas(16)  float         s_rw[128];       /*    512 B */
            } e;
        } u;
        uint64_t mb[2];
        uint64_t mb_early;
    };
    static_assert(sizeof(Sm) <= kQwen4MoeDown2tSmemBn128_16w, "MoE Down 2t BN128 16w SMEM exceeds 2-CTA/SM budget");
    Sm& sm = *reinterpret_cast<Sm*>(dsm);

    if (tid == 0u) {
        nv4::detail::mbar_init(&sm.mb[0], 1u);
        nv4::detail::mbar_init(&sm.mb[1], 1u);
        nv4::detail::mbar_init(&sm.mb_early, 1u);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();

    const uint32_t warp_tok0     = wm * 32u;
    const uint32_t ldm_tok_local = (lane & 7u) + ((lane >> 4) * 8u);
    const uint32_t ldm_c4_half   = (lane >> 3) & 1u;
    const uint32_t ldm_w_row0    = wn * 64u + (lane & 15u);
    const uint32_t ldm_w_c4_off  = (lane >> 4) & 1u;
    const uint32_t r0            = row_base + wn * 64u + g + ((t & 1u) ? 8u : 0u);
    const bool     vt            = (t < 2u);
    const uint32_t t0_loc        = warp_tok0 + t * 8u + g;
    const uint32_t x0            = warp_tok0 + ldm_tok_local;
    const uint8_t* w_sb          = w_down_scale + static_cast<size_t>(e) * down_scale_exp_stride;
    const float    w_gs          = ((w_down_sc != nullptr) ? w_down_sc[e] : 1.0f) * mid_scale2;
    const uint32_t acc_stride    = hband_n128 << 7;
    const uint32_t acc_col_base  = local_n << 7;

    uint32_t ph_mask  = 0u;
    uint32_t early_ph = 0u;
    for (uint32_t m_off = 0u; m_off < batch; m_off += 128u) {
        if (m_off > 0u) __syncthreads();
        const uint32_t cur_batch     = (batch - m_off < 128u) ? (batch - m_off) : 128u;
        const uint32_t cur_tok_start = tok_start + m_off;
        const bool     is_last_chunk = (m_off + 128u >= batch);
        const bool     need_hi       = (cur_batch > 64u);
        const uint32_t mid_bytes     = need_hi ? 16384u : 8192u;
        const uint32_t tx_bytes      = kWBytes + mid_bytes;
        const bool     sf_evict      = (use_l2_hints != 0u) && evict_w && is_last_chunk;
        const bool     keep_w        = (use_l2_hints != 0u) && !(evict_w && is_last_chunk);
        const uint64_t w_pol         = (tid == 0u && use_l2_hints != 0u)
                                           ? nv4::detail::l2_policy_for_tile(evict_w && is_last_chunk)
                                           : 0ull;
        const uint64_t sf_ef_pol     = sf_evict ? l2_evict_first_policy() : 0ull;

        if (n_k128 > 0u && tid == 0u) {
            nv4::detail::mbar_expect_tx(&sm.mb_early, kWBytes);
            if (keep_w) {
                nv4::detail::tma_load_2d_hint(&sm.u.p.s_w[0][0][0], &tmapW_keep, &sm.mb_early, 0, static_cast<int32_t>(g_w_row0), w_pol);
            } else if (use_l2_hints != 0u) {
                nv4::detail::tma_load_2d_hint(&sm.u.p.s_w[0][0][0], &tmapW, &sm.mb_early, 0, static_cast<int32_t>(g_w_row0), w_pol);
            } else {
                nv4::detail::tma_load_2d(&sm.u.p.s_w[0][0][0], &tmapW, &sm.mb_early, 0, static_cast<int32_t>(g_w_row0));
            }
        }
        if (m_off == 0u) nv4::detail::pdl_wait_flags(pdl_flags);

        auto issue_mid = [&](uint32_t st, int32_t kc) {
            if (use_l2_hints != 0u && evict_mh) {
                nv4::detail::tma_load_2d_hint(&sm.u.p.s_xh[st][0][0], &tmapMh, &sm.mb[st], kc, static_cast<int32_t>(cur_tok_start), mh_pol);
                nv4::detail::tma_load_2d_hint(&sm.u.p.s_xl[st][0][0], &tmapMl, &sm.mb[st], kc, static_cast<int32_t>(cur_tok_start), mh_pol);
                if (need_hi) {
                    nv4::detail::tma_load_2d_hint(&sm.u.p.s_xh[st][64][0], &tmapMh, &sm.mb[st], kc, static_cast<int32_t>(cur_tok_start + 64u), mh_pol);
                    nv4::detail::tma_load_2d_hint(&sm.u.p.s_xl[st][64][0], &tmapMl, &sm.mb[st], kc, static_cast<int32_t>(cur_tok_start + 64u), mh_pol);
                }
            } else {
                nv4::detail::tma_load_2d(&sm.u.p.s_xh[st][0][0], &tmapMh, &sm.mb[st], kc, static_cast<int32_t>(cur_tok_start));
                nv4::detail::tma_load_2d(&sm.u.p.s_xl[st][0][0], &tmapMl, &sm.mb[st], kc, static_cast<int32_t>(cur_tok_start));
                if (need_hi) {
                    nv4::detail::tma_load_2d(&sm.u.p.s_xh[st][64][0], &tmapMh, &sm.mb[st], kc, static_cast<int32_t>(cur_tok_start + 64u));
                    nv4::detail::tma_load_2d(&sm.u.p.s_xl[st][64][0], &tmapMl, &sm.mb[st], kc, static_cast<int32_t>(cur_tok_start + 64u));
                }
            }
        };
        auto issue = [&](uint32_t st, uint32_t k128) {
            if (tid == 0u) {
                nv4::detail::mbar_expect_tx(&sm.mb[st], tx_bytes);
                const int32_t kc = static_cast<int32_t>(k128 << 6);
                issue_mid(st, kc);
                if (keep_w) {
                    nv4::detail::tma_load_2d_hint(&sm.u.p.s_w[st][0][0], &tmapW_keep, &sm.mb[st], kc, static_cast<int32_t>(g_w_row0), w_pol);
                } else if (use_l2_hints != 0u) {
                    nv4::detail::tma_load_2d_hint(&sm.u.p.s_w[st][0][0], &tmapW, &sm.mb[st], kc, static_cast<int32_t>(g_w_row0), w_pol);
                } else {
                    nv4::detail::tma_load_2d(&sm.u.p.s_w[st][0][0], &tmapW, &sm.mb[st], kc, static_cast<int32_t>(g_w_row0));
                }
            }
        };
        if (n_k128 > 0u && tid == 0u) {
            nv4::detail::mbar_expect_tx(&sm.mb[0], mid_bytes);
            issue_mid(0u, 0);
        }

        float d0[4][4], d1[4][4], d2[4][4], d3[4][4];
        #pragma unroll
        for (int im = 0; im < 4; ++im) {
            #pragma unroll
            for (int in = 0; in < 4; ++in) {
                d0[im][in] = 0.0f; d1[im][in] = 0.0f; d2[im][in] = 0.0f; d3[im][in] = 0.0f;
            }
        }

        const bool wm_active = (warp_tok0 < cur_batch);
        auto load_wsf = [&](uint32_t row, uint32_t k128) __attribute__((always_inline)) -> uint2 {
            const uint64_t j0 = static_cast<uint64_t>(k128) << 3;
            const uint8_t* p0 = w_sb + nv4::swizzled_128x4_scale_offset(row, j0, J_i);
            const uint8_t* p1 = w_sb + nv4::swizzled_128x4_scale_offset(row, j0 + 4ull, J_i);
            if (sf_evict) return make_uint2(moe_ld_evict_first_u32(p0, sf_ef_pol), moe_ld_evict_first_u32(p1, sf_ef_pol));
            return make_uint2(ld_nc_u32(p0), ld_nc_u32(p1));
        };
        uint2 sfa0 = (n_k128 > 0u && wm_active && vt && r0 +  0u < H) ? load_wsf(r0 +  0u, 0u) : make_uint2(0u, 0u);
        uint2 sfa1 = (n_k128 > 0u && wm_active && vt && r0 + 16u < H) ? load_wsf(r0 + 16u, 0u) : make_uint2(0u, 0u);
        uint2 sfa2 = (n_k128 > 0u && wm_active && vt && r0 + 32u < H) ? load_wsf(r0 + 32u, 0u) : make_uint2(0u, 0u);
        uint2 sfa3 = (n_k128 > 0u && wm_active && vt && r0 + 48u < H) ? load_wsf(r0 + 48u, 0u) : make_uint2(0u, 0u);
        uint4 sfb0 = (n_k128 > 0u && t0_loc < cur_batch)
                         ? nv4::detail::pdl_ld_u4(&mid_sf_u4[static_cast<size_t>(cur_tok_start + t0_loc) * n_k128])
                         : make_uint4(0u, 0u, 0u, 0u);

        for (uint32_t k128 = 0u; k128 < n_k128; ++k128) {
            const uint32_t st  = k128 & 1u;
            const uint32_t st1 = st ^ 1u;
            if (k128 + 1u < n_k128) issue(st1, k128 + 1u);
            if (k128 == 0u) {
                nv4::detail::mbar_wait(&sm.mb_early, early_ph);
                early_ph ^= 1u;
            }
            nv4::detail::mbar_wait(&sm.mb[st], (ph_mask >> st) & 1u);
            ph_mask ^= (1u << st);

            uint32_t a0[4], a1[4], a2[4], a3[4];
            uint32_t bh0 = 0u, bh1 = 0u, bh2 = 0u, bh3 = 0u;
            uint32_t bl0 = 0u, bl1 = 0u, bl2 = 0u, bl3 = 0u;
            const uint32_t c4w = 2u + ldm_w_c4_off;
            const uint32_t c4x = 2u + ldm_c4_half;

            if (wm_active) {
                const uint32_t sfa_x[4] = {sfa0.x, sfa1.x, sfa2.x, sfa3.x};
                nv4::detail::ldmatrix_x4(a0[0], a1[0], a2[0], a3[0], &sm.u.p.s_w[st][ldm_w_row0 +  0u][nv4::detail::swiz_w64_u4(ldm_w_row0 +  0u, ldm_w_c4_off)]);
                nv4::detail::ldmatrix_x4(a0[1], a1[1], a2[1], a3[1], &sm.u.p.s_w[st][ldm_w_row0 + 16u][nv4::detail::swiz_w64_u4(ldm_w_row0 + 16u, ldm_w_c4_off)]);
                nv4::detail::ldmatrix_x4(bh0, bh1, bh2, bh3,         &sm.u.p.s_xh[st][x0 +  0u][nv4::detail::swiz_w64_u4(x0 +  0u, ldm_c4_half)]);
                nv4::detail::ldmatrix_x4(a0[2], a1[2], a2[2], a3[2], &sm.u.p.s_w[st][ldm_w_row0 + 32u][nv4::detail::swiz_w64_u4(ldm_w_row0 + 32u, ldm_w_c4_off)]);
                nv4::detail::ldmatrix_x4(a0[3], a1[3], a2[3], a3[3], &sm.u.p.s_w[st][ldm_w_row0 + 48u][nv4::detail::swiz_w64_u4(ldm_w_row0 + 48u, ldm_w_c4_off)]);
                nv4::detail::ldmatrix_x4(bl0, bl1, bl2, bl3,         &sm.u.p.s_xl[st][x0 +  0u][nv4::detail::swiz_w64_u4(x0 +  0u, ldm_c4_half)]);
                #pragma unroll
                for (int im = 0; im < 4; ++im) {
                    nv4::detail::mma_m16n8k64_nvf4_ue4m3<0u>(d0[im][0], d1[im][0], d2[im][0], d3[im][0], a0[im], a1[im], a2[im], a3[im], bh0, bh1, sfa_x[im], sfb0.x);
                    nv4::detail::mma_m16n8k64_nvf4_ue4m3<1u>(d0[im][1], d1[im][1], d2[im][1], d3[im][1], a0[im], a1[im], a2[im], a3[im], bh2, bh3, sfa_x[im], sfb0.x);
                }
                nv4::detail::ldmatrix_x4(bh0, bh1, bh2, bh3, &sm.u.p.s_xh[st][x0 + 16u][nv4::detail::swiz_w64_u4(x0 + 16u, ldm_c4_half)]);
                #pragma unroll
                for (int im = 0; im < 4; ++im) {
                    nv4::detail::mma_m16n8k64_nvf4_ue4m3<0u>(d0[im][0], d1[im][0], d2[im][0], d3[im][0], a0[im], a1[im], a2[im], a3[im], bl0, bl1, sfa_x[im], sfb0.y);
                    nv4::detail::mma_m16n8k64_nvf4_ue4m3<1u>(d0[im][1], d1[im][1], d2[im][1], d3[im][1], a0[im], a1[im], a2[im], a3[im], bl2, bl3, sfa_x[im], sfb0.y);
                }
                nv4::detail::ldmatrix_x4(bl0, bl1, bl2, bl3, &sm.u.p.s_xl[st][x0 + 16u][nv4::detail::swiz_w64_u4(x0 + 16u, ldm_c4_half)]);
                #pragma unroll
                for (int im = 0; im < 4; ++im) {
                    nv4::detail::mma_m16n8k64_nvf4_ue4m3<2u>(d0[im][2], d1[im][2], d2[im][2], d3[im][2], a0[im], a1[im], a2[im], a3[im], bh0, bh1, sfa_x[im], sfb0.x);
                    nv4::detail::mma_m16n8k64_nvf4_ue4m3<3u>(d0[im][3], d1[im][3], d2[im][3], d3[im][3], a0[im], a1[im], a2[im], a3[im], bh2, bh3, sfa_x[im], sfb0.x);
                }
                nv4::detail::ldmatrix_x4(bh0, bh1, bh2, bh3, &sm.u.p.s_xh[st][x0 + 0u][nv4::detail::swiz_w64_u4(x0 + 0u, c4x)]);
                #pragma unroll
                for (int im = 0; im < 4; ++im) {
                    nv4::detail::mma_m16n8k64_nvf4_ue4m3<2u>(d0[im][2], d1[im][2], d2[im][2], d3[im][2], a0[im], a1[im], a2[im], a3[im], bl0, bl1, sfa_x[im], sfb0.y);
                    nv4::detail::mma_m16n8k64_nvf4_ue4m3<3u>(d0[im][3], d1[im][3], d2[im][3], d3[im][3], a0[im], a1[im], a2[im], a3[im], bl2, bl3, sfa_x[im], sfb0.y);
                    const uint32_t rw = ldm_w_row0 + static_cast<uint32_t>(im) * 16u;
                    nv4::detail::ldmatrix_x4(a0[im], a1[im], a2[im], a3[im], &sm.u.p.s_w[st][rw][nv4::detail::swiz_w64_u4(rw, c4w)]);
                }
            }

            const uint32_t sfa_y[4] = {sfa0.y, sfa1.y, sfa2.y, sfa3.y};
            const uint32_t sfb_z    = sfb0.z;
            const uint32_t sfb_w    = sfb0.w;
            if (k128 + 1u < n_k128 && wm_active) {
                sfa0 = (vt && r0 +  0u < H) ? load_wsf(r0 +  0u, k128 + 1u) : make_uint2(0u, 0u);
                sfa1 = (vt && r0 + 16u < H) ? load_wsf(r0 + 16u, k128 + 1u) : make_uint2(0u, 0u);
                sfa2 = (vt && r0 + 32u < H) ? load_wsf(r0 + 32u, k128 + 1u) : make_uint2(0u, 0u);
                sfa3 = (vt && r0 + 48u < H) ? load_wsf(r0 + 48u, k128 + 1u) : make_uint2(0u, 0u);
                sfb0 = (t0_loc < cur_batch)
                           ? nv4::detail::pdl_ld_u4(&mid_sf_u4[static_cast<size_t>(cur_tok_start + t0_loc) * n_k128 + (k128 + 1u)])
                           : make_uint4(0u, 0u, 0u, 0u);
            }

            if (wm_active) {
                nv4::detail::ldmatrix_x4(bl0, bl1, bl2, bl3, &sm.u.p.s_xl[st][x0 + 0u][nv4::detail::swiz_w64_u4(x0 + 0u, c4x)]);
                #pragma unroll
                for (int im = 0; im < 4; ++im) {
                    nv4::detail::mma_m16n8k64_nvf4_ue4m3<0u>(d0[im][0], d1[im][0], d2[im][0], d3[im][0], a0[im], a1[im], a2[im], a3[im], bh0, bh1, sfa_y[im], sfb_z);
                    nv4::detail::mma_m16n8k64_nvf4_ue4m3<1u>(d0[im][1], d1[im][1], d2[im][1], d3[im][1], a0[im], a1[im], a2[im], a3[im], bh2, bh3, sfa_y[im], sfb_z);
                }
                nv4::detail::ldmatrix_x4(bh0, bh1, bh2, bh3, &sm.u.p.s_xh[st][x0 + 16u][nv4::detail::swiz_w64_u4(x0 + 16u, c4x)]);
                #pragma unroll
                for (int im = 0; im < 4; ++im) {
                    nv4::detail::mma_m16n8k64_nvf4_ue4m3<0u>(d0[im][0], d1[im][0], d2[im][0], d3[im][0], a0[im], a1[im], a2[im], a3[im], bl0, bl1, sfa_y[im], sfb_w);
                    nv4::detail::mma_m16n8k64_nvf4_ue4m3<1u>(d0[im][1], d1[im][1], d2[im][1], d3[im][1], a0[im], a1[im], a2[im], a3[im], bl2, bl3, sfa_y[im], sfb_w);
                }
                nv4::detail::ldmatrix_x4(bl0, bl1, bl2, bl3, &sm.u.p.s_xl[st][x0 + 16u][nv4::detail::swiz_w64_u4(x0 + 16u, c4x)]);
                #pragma unroll
                for (int im = 0; im < 4; ++im) {
                    nv4::detail::mma_m16n8k64_nvf4_ue4m3<2u>(d0[im][2], d1[im][2], d2[im][2], d3[im][2], a0[im], a1[im], a2[im], a3[im], bh0, bh1, sfa_y[im], sfb_z);
                    nv4::detail::mma_m16n8k64_nvf4_ue4m3<3u>(d0[im][3], d1[im][3], d2[im][3], d3[im][3], a0[im], a1[im], a2[im], a3[im], bh2, bh3, sfa_y[im], sfb_z);
                }
                #pragma unroll
                for (int im = 0; im < 4; ++im) {
                    nv4::detail::mma_m16n8k64_nvf4_ue4m3<2u>(d0[im][2], d1[im][2], d2[im][2], d3[im][2], a0[im], a1[im], a2[im], a3[im], bl0, bl1, sfa_y[im], sfb_w);
                    nv4::detail::mma_m16n8k64_nvf4_ue4m3<3u>(d0[im][3], d1[im][3], d2[im][3], d3[im][3], a0[im], a1[im], a2[im], a3[im], bl2, bl3, sfa_y[im], sfb_w);
                }
            }
            __syncthreads();
        }

        if (is_last_chunk) nv4::detail::pdl_signal_flags(pdl_flags);

        if (tid < 128u) {
            if (tid < cur_batch) {
                sm.u.e.s_toks[tid] = nv4::detail::pdl_ld_u32(reinterpret_cast<const uint32_t*>(&d_sorted_tok[cur_tok_start + tid]));
                sm.u.e.s_rw[tid]   = pdl_load_dep_f32(&d_sorted_w[cur_tok_start + tid]) * w_gs;
            } else {
                sm.u.e.s_toks[tid] = 0u;
                sm.u.e.s_rw[tid]   = 0.0f;
            }
        }
        __syncthreads();

        if (wm_active) {
            #pragma unroll
            for (uint32_t im = 0u; im < 4u; ++im) {
                const uint32_t rr0 = wn * 64u + im * 16u + g;
                const uint32_t rr1 = rr0 + 8u;
                #pragma unroll
                for (uint32_t in = 0u; in < 4u; ++in) {
                    const uint32_t ta = warp_tok0 + in * 8u + t * 2u;
                    const uint32_t tb = ta + 1u;
                    if (ta < cur_batch) {
                        const float sa = sm.u.e.s_rw[ta];
                        sm.u.e.s_out[ta][rr0] = __float2bfloat16_rn(d0[im][in] * sa);
                        sm.u.e.s_out[ta][rr1] = __float2bfloat16_rn(d2[im][in] * sa);
                    }
                    if (tb < cur_batch) {
                        const float sb = sm.u.e.s_rw[tb];
                        sm.u.e.s_out[tb][rr0] = __float2bfloat16_rn(d1[im][in] * sb);
                        sm.u.e.s_out[tb][rr1] = __float2bfloat16_rn(d3[im][in] * sb);
                    }
                }
            }
        }
        __syncthreads();

        const uint32_t c0 = lane * 4u;
        for (uint32_t tok = warp; tok < cur_batch; tok += 8u) {
            float* dst = acc_band_base + static_cast<size_t>(sm.u.e.s_toks[tok]) * acc_stride + acc_col_base;
            if (row_base + c0 + 4u <= H) {
                const uint2 v0 = *reinterpret_cast<const uint2*>(&sm.u.e.s_out[tok][c0]);
                nv4::detail::red_add_f32x4(dst + c0,
                                           bf16x2_lo_f32(v0.x), bf16x2_hi_f32(v0.x),
                                           bf16x2_lo_f32(v0.y), bf16x2_hi_f32(v0.y));
            }
        }
    }
#else
    (void)tmapW; (void)tmapW_keep; (void)tmapMh; (void)tmapMl; (void)mid_sf_u4; (void)w_down_scale; (void)w_down_sc;
    (void)d_tiles; (void)d_num_tiles; (void)d_sorted_tok; (void)d_sorted_w; (void)acc_band_base;
    (void)H; (void)I; (void)down_scale_exp_stride; (void)mid_scale2; (void)band_idx;
    (void)hband_n128; (void)forward_tiles; (void)is_final_band; (void)pdl_flags; (void)use_l2_hints;
#endif
}

template <uint32_t BM, bool ACC_F16 = false>
static __global__ void __launch_bounds__(256, (BM == 64u) ? 2 : 1)
k_qwen4_moe_down_1term_band_tma_bn256(
    const __grid_constant__ CUtensorMap tmapW,
    const __grid_constant__ CUtensorMap tmapMh,
    const uint2* __restrict__ mid_sf_1t,
    const uint8_t* __restrict__ w_down_scale,
    const float* __restrict__ w_down_sc,
    nv4::MoeTileMeta* __restrict__ d_tiles,
    const uint32_t* __restrict__ d_num_tiles,
    const int32_t* __restrict__ d_sorted_tok,
    const float* __restrict__ d_sorted_w,
    void* __restrict__ acc_band_base,
    uint32_t H,
    uint32_t I,
    size_t down_scale_exp_stride,
    float mid_scale2,
    uint32_t band_idx,
    uint32_t hband_n256,
    bool forward_tiles,
    bool is_final_band,
    uint32_t pdl_flags,
    uint32_t use_l2_hints,
    float acc_prescale = 0.5f)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    static_assert(BM == 64u || BM == 128u, "BM must be 64 or 128");
    const uint32_t num_tiles = nv4::detail::pdl_ld_u32(&d_num_tiles[0]);
    const uint32_t tile_pos  = ((hband_n256 & (hband_n256 - 1u)) == 0u)
                                   ? (blockIdx.x >> (static_cast<uint32_t>(__ffs(static_cast<int>(hband_n256)) - 1)))
                                   : (blockIdx.x / hband_n256);
    if (tile_pos >= num_tiles) {
        nv4::detail::pdl_wait_flags(pdl_flags);
        return;
    }
    const uint32_t local_n = ((hband_n256 & (hband_n256 - 1u)) == 0u)
                                 ? (blockIdx.x & (hband_n256 - 1u))
                                 : (blockIdx.x - tile_pos * hband_n256);
    const uint32_t n_tile  = band_idx * hband_n256 + local_n;
    const uint32_t tile_id = forward_tiles ? tile_pos : (num_tiles - 1u - tile_pos);

    uint32_t e, batch, tok_start;
    bool evict_fwd;
    nv4::detail::moe_load_tile_meta(&d_tiles[tile_id], e, evict_fwd, batch, tok_start);

    /* Exact multi-tile L2 retention for w_down[e]: only evict on the FINAL tile of expert e! */
    bool evict_w = evict_fwd;
    if (!forward_tiles) {
        uint32_t prev_ex = 0xffffffffu;
        if (tile_id > 0u) {
            const uint32_t pw = nv4::detail::pdl_ld_u32(reinterpret_cast<const uint32_t*>(&d_tiles[tile_id - 1u]));
            prev_ex = pw & 0x7fffu;
        }
        evict_w = (tile_id == 0u) || (prev_ex != e);
    }

    const uint32_t tid      = threadIdx.x;
    const uint32_t warp     = tid >> 5;
    const uint32_t lane     = tid & 31u;
    const uint32_t wn       = warp >> 1; /* 0..3 -> 64 H-rows/warp */
    const uint32_t wm       = warp & 1u; /* 0..1 -> 64 or 32 toks/warp */
    const uint32_t g        = lane >> 2;
    const uint32_t t        = lane & 3u;
    const uint32_t row_base = n_tile * 256u;
    const uint32_t g_w_row0 = e * H + row_base;
    const uint32_t n_k128   = I >> 7;
    const uint64_t J_i      = static_cast<uint64_t>(I >> 4);
    const bool     evict_mh = is_final_band && (local_n + 1u == hband_n256);
    const uint64_t mh_pol   = (tid == 0u && use_l2_hints != 0u && evict_mh) ? l2_evict_first_policy() : 0ull;
    constexpr uint32_t kWBytes = 16384u;

    extern __shared__ __align__(1024) uint8_t dsm[];
    using EpElemT = typename std::conditional<ACC_F16, __half, __nv_bfloat16>::type;
    struct Sm {
        union {
            struct {
                alignas(128) uint4 s_xh[2][BM][4];
                alignas(128) uint4 s_w[2][256][4];
            } p;
            struct {
                alignas(128) EpElemT  s_out[BM][264];
                alignas(16)  uint32_t s_toks[BM];
                alignas(16)  float    s_rw[BM];
            } e;
        } u;
        uint64_t mb[2];
        uint64_t mb_early;
    };
    static_assert(sizeof(Sm) <= ((BM == 128u) ? kQwen4MoeDown1tSmemBm128 : kQwen4MoeDown1tSmemBm64),
                  "Qwen4 1-term MoE Down SMEM exceeds budget");
    Sm& sm = *reinterpret_cast<Sm*>(dsm);

    if (tid == 0u) {
        nv4::detail::mbar_init(&sm.mb[0], 1u);
        nv4::detail::mbar_init(&sm.mb[1], 1u);
        nv4::detail::mbar_init(&sm.mb_early, 1u);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();

    const uint32_t warp_tok0     = wm * (BM >> 1);
    const uint32_t ldm_tok_local = (lane & 7u) + ((lane >> 4) * 8u);
    const uint32_t ldm_c4_half   = (lane >> 3) & 1u;
    const uint32_t ldm_w_row0    = wn * 64u + (lane & 15u);
    const uint32_t ldm_w_c4_off  = (lane >> 4) & 1u;
    const uint32_t r0            = row_base + wn * 64u + g + ((t & 1u) ? 8u : 0u);
    const bool     vt            = (t < 2u);
    const uint32_t t0_loc        = warp_tok0 + t * 8u + g;
    const uint32_t t1_loc        = t0_loc + 32u;
    const uint32_t x0            = warp_tok0 + ldm_tok_local;
    const uint8_t* w_sb          = w_down_scale + static_cast<size_t>(e) * down_scale_exp_stride;
    const float    w_gs          = ((w_down_sc != nullptr) ? w_down_sc[e] : 1.0f) * mid_scale2 * (ACC_F16 ? acc_prescale : 1.0f);
    const uint32_t acc_stride    = hband_n256 << 8;
    const uint32_t acc_col_base  = local_n << 8;

    auto load_sfa_pol = [&](uint32_t k128, bool sf_ef, uint64_t ef_p, uint2& a0, uint2& a1, uint2& a2, uint2& a3) __attribute__((always_inline)) {
        auto ld1 = [&](uint32_t row) __attribute__((always_inline)) -> uint2 {
            const uint64_t j0 = static_cast<uint64_t>(k128) << 3;
            const uint8_t* p0 = w_sb + nv4::swizzled_128x4_scale_offset(row, j0, J_i);
            const uint8_t* p1 = w_sb + nv4::swizzled_128x4_scale_offset(row, j0 + 4ull, J_i);
            if constexpr (BM == 128u) {
                if (sf_ef) return make_uint2(moe_ld_evict_first_u32(p0, ef_p), moe_ld_evict_first_u32(p1, ef_p));
            } else {
                (void)sf_ef; (void)ef_p;
            }
            return make_uint2(ld_nc_u32(p0), ld_nc_u32(p1));
        };
        a0 = (vt && r0 +  0u < H) ? ld1(r0 +  0u) : make_uint2(0u, 0u);
        a1 = (vt && r0 + 16u < H) ? ld1(r0 + 16u) : make_uint2(0u, 0u);
        a2 = (vt && r0 + 32u < H) ? ld1(r0 + 32u) : make_uint2(0u, 0u);
        a3 = (vt && r0 + 48u < H) ? ld1(r0 + 48u) : make_uint2(0u, 0u);
    };

    uint32_t ph_mask  = 0u;
    uint32_t early_ph = 0u;
    for (uint32_t m_off = 0u; m_off < batch; m_off += BM) {
        if (m_off > 0u) __syncthreads();
        const uint32_t cur_batch     = (batch - m_off < BM) ? (batch - m_off) : BM;
        const uint32_t cur_tok_start = tok_start + m_off;
        const bool     is_last_chunk = (m_off + BM >= batch);
        const bool     need_hi       = (BM == 128u) && (cur_batch > 64u);
        const uint32_t mid_bytes     = need_hi ? 8192u : 4096u;
        const uint32_t tx_bytes      = kWBytes + mid_bytes;
        const bool     sf_evict      = (use_l2_hints != 0u) && evict_w && is_last_chunk;
        const uint64_t sf_ef_pol     = sf_evict ? l2_evict_first_policy() : 0ull;
        const uint64_t w_pol         = (tid == 0u && use_l2_hints != 0u) ? nv4::detail::l2_policy_for_tile(evict_w && is_last_chunk) : 0ull;

        if (n_k128 > 0u && tid == 0u) {
            nv4::detail::mbar_expect_tx(&sm.mb_early, kWBytes);
            if (use_l2_hints != 0u) {
                nv4::detail::tma_load_2d_hint(&sm.u.p.s_w[0][0][0],   &tmapW, &sm.mb_early, 0, static_cast<int32_t>(g_w_row0),        w_pol);
                nv4::detail::tma_load_2d_hint(&sm.u.p.s_w[0][128][0], &tmapW, &sm.mb_early, 0, static_cast<int32_t>(g_w_row0 + 128u), w_pol);
            } else {
                nv4::detail::tma_load_2d(&sm.u.p.s_w[0][0][0],   &tmapW, &sm.mb_early, 0, static_cast<int32_t>(g_w_row0));
                nv4::detail::tma_load_2d(&sm.u.p.s_w[0][128][0], &tmapW, &sm.mb_early, 0, static_cast<int32_t>(g_w_row0 + 128u));
            }
        }

        /* Wait for band's L2-hot zeroer (if PDL-chained) BEFORE any global acc_band_base write;
         * early TMA of w_down[0] already overlapped the zeroer! */
        if (m_off == 0u) nv4::detail::pdl_wait_flags(pdl_flags);

        auto issue_mh = [&](uint32_t st, int32_t kc) {
            if (use_l2_hints != 0u && evict_mh) {
                nv4::detail::tma_load_2d_hint(&sm.u.p.s_xh[st][0][0], &tmapMh, &sm.mb[st], kc, static_cast<int32_t>(cur_tok_start), mh_pol);
                if constexpr (BM == 128u) {
                    if (need_hi) {
                        nv4::detail::tma_load_2d_hint(&sm.u.p.s_xh[st][64][0], &tmapMh, &sm.mb[st], kc, static_cast<int32_t>(cur_tok_start + 64u), mh_pol);
                    }
                }
            } else {
                nv4::detail::tma_load_2d(&sm.u.p.s_xh[st][0][0], &tmapMh, &sm.mb[st], kc, static_cast<int32_t>(cur_tok_start));
                if constexpr (BM == 128u) {
                    if (need_hi) {
                        nv4::detail::tma_load_2d(&sm.u.p.s_xh[st][64][0], &tmapMh, &sm.mb[st], kc, static_cast<int32_t>(cur_tok_start + 64u));
                    }
                }
            }
        };

        auto issue = [&](uint32_t st, uint32_t k128) {
            if (tid == 0u) {
                nv4::detail::mbar_expect_tx(&sm.mb[st], tx_bytes);
                const int32_t kc = static_cast<int32_t>(k128 << 6);
                issue_mh(st, kc);
                if (use_l2_hints != 0u) {
                    nv4::detail::tma_load_2d_hint(&sm.u.p.s_w[st][0][0],   &tmapW, &sm.mb[st], kc, static_cast<int32_t>(g_w_row0),        w_pol);
                    nv4::detail::tma_load_2d_hint(&sm.u.p.s_w[st][128][0], &tmapW, &sm.mb[st], kc, static_cast<int32_t>(g_w_row0 + 128u), w_pol);
                } else {
                    nv4::detail::tma_load_2d(&sm.u.p.s_w[st][0][0],   &tmapW, &sm.mb[st], kc, static_cast<int32_t>(g_w_row0));
                    nv4::detail::tma_load_2d(&sm.u.p.s_w[st][128][0], &tmapW, &sm.mb[st], kc, static_cast<int32_t>(g_w_row0 + 128u));
                }
            }
        };
        if (n_k128 > 0u && tid == 0u) {
            nv4::detail::mbar_expect_tx(&sm.mb[0], mid_bytes);
            issue_mh(0u, 0);
        }

        constexpr uint32_t kWarpIn = (BM == 128u) ? 8u : 4u;
        float d0[4][kWarpIn], d1[4][kWarpIn], d2[4][kWarpIn], d3[4][kWarpIn];
        #pragma unroll
        for (int im = 0; im < 4; ++im) {
            #pragma unroll
            for (uint32_t in = 0u; in < kWarpIn; ++in) {
                d0[im][in] = 0.0f; d1[im][in] = 0.0f; d2[im][in] = 0.0f; d3[im][in] = 0.0f;
            }
        }

        const bool wm_active = (warp_tok0 < cur_batch);
        auto load_sfb = [&](uint32_t k128, uint2& b0, uint2& b1) __attribute__((always_inline)) {
            b0 = (t0_loc < cur_batch) ? nv4::detail::pdl_ld_u2(&mid_sf_1t[static_cast<size_t>(cur_tok_start + t0_loc) * n_k128 + k128])
                                      : make_uint2(0u, 0u);
            if constexpr (BM == 128u) {
                b1 = (t1_loc < cur_batch) ? nv4::detail::pdl_ld_u2(&mid_sf_1t[static_cast<size_t>(cur_tok_start + t1_loc) * n_k128 + k128])
                                          : make_uint2(0u, 0u);
            } else {
                b1 = make_uint2(0u, 0u);
            }
        };

        uint2 sfa0 = make_uint2(0u, 0u), sfa1 = make_uint2(0u, 0u), sfa2 = make_uint2(0u, 0u), sfa3 = make_uint2(0u, 0u);
        uint2 sfb0 = make_uint2(0u, 0u), sfb1 = make_uint2(0u, 0u);
        if (n_k128 > 0u && wm_active) {
            load_sfa_pol(0u, sf_evict, sf_ef_pol, sfa0, sfa1, sfa2, sfa3);
            load_sfb(0u, sfb0, sfb1);
        }

        for (uint32_t k128 = 0u; k128 < n_k128; ++k128) {
            const uint32_t st  = k128 & 1u;
            const uint32_t st1 = st ^ 1u;
            if (k128 + 1u < n_k128) issue(st1, k128 + 1u);
            if (k128 == 0u) {
                nv4::detail::mbar_wait(&sm.mb_early, early_ph);
                early_ph ^= 1u;
            }
            nv4::detail::mbar_wait(&sm.mb[st], (ph_mask >> st) & 1u);
            ph_mask ^= (1u << st);

            uint32_t a0[4], a1[4], a2[4], a3[4];
            uint32_t bh0 = 0u, bh1 = 0u, bh2 = 0u, bh3 = 0u;
            uint32_t bl0 = 0u, bl1 = 0u, bl2 = 0u, bl3 = 0u;

            if constexpr (BM == 128u) {
                if (wm_active) {
                    nv4::detail::dense_compute_ks0_1term<256u>(
                        d0, d1, d2, d3, a0, a1, a2, a3, bh0, bh1, bh2, bh3,
                        sm.u.p.s_w[st], sm.u.p.s_xh[st],
                        ldm_w_row0, ldm_w_c4_off, x0, ldm_c4_half,
                        sfa0.x, sfa1.x, sfa2.x, sfa3.x,
                        sfb0.x, sfb1.x);
                }
            } else {
                if (wm_active) {
                    const uint32_t sfa_x[4] = {sfa0.x, sfa1.x, sfa2.x, sfa3.x};
                    nv4::detail::ldmatrix_x4(a0[0], a1[0], a2[0], a3[0], &sm.u.p.s_w[st][ldm_w_row0 +  0u][nv4::detail::swiz_w64_u4(ldm_w_row0 +  0u, ldm_w_c4_off)]);
                    nv4::detail::ldmatrix_x4(a0[1], a1[1], a2[1], a3[1], &sm.u.p.s_w[st][ldm_w_row0 + 16u][nv4::detail::swiz_w64_u4(ldm_w_row0 + 16u, ldm_w_c4_off)]);
                    nv4::detail::ldmatrix_x4(bh0, bh1, bh2, bh3,         &sm.u.p.s_xh[st][x0 +  0u][nv4::detail::swiz_w64_u4(x0 +  0u, ldm_c4_half)]);
                    nv4::detail::ldmatrix_x4(a0[2], a1[2], a2[2], a3[2], &sm.u.p.s_w[st][ldm_w_row0 + 32u][nv4::detail::swiz_w64_u4(ldm_w_row0 + 32u, ldm_w_c4_off)]);
                    nv4::detail::ldmatrix_x4(a0[3], a1[3], a2[3], a3[3], &sm.u.p.s_w[st][ldm_w_row0 + 48u][nv4::detail::swiz_w64_u4(ldm_w_row0 + 48u, ldm_w_c4_off)]);
                    nv4::detail::ldmatrix_x4(bl0, bl1, bl2, bl3,         &sm.u.p.s_xh[st][x0 + 16u][nv4::detail::swiz_w64_u4(x0 + 16u, ldm_c4_half)]);
                    const uint32_t c4w = 2u + ldm_w_c4_off;
                    const uint32_t c4x = 2u + ldm_c4_half;
                    #pragma unroll
                    for (int im = 0; im < 4; ++im) {
                        nv4::detail::mma_m16n8k64_nvf4_ue4m3<0u>(d0[im][0], d1[im][0], d2[im][0], d3[im][0], a0[im], a1[im], a2[im], a3[im], bh0, bh1, sfa_x[im], sfb0.x);
                        nv4::detail::mma_m16n8k64_nvf4_ue4m3<1u>(d0[im][1], d1[im][1], d2[im][1], d3[im][1], a0[im], a1[im], a2[im], a3[im], bh2, bh3, sfa_x[im], sfb0.x);
                    }
                    nv4::detail::ldmatrix_x4(bh0, bh1, bh2, bh3, &sm.u.p.s_xh[st][x0 + 0u][nv4::detail::swiz_w64_u4(x0 + 0u, c4x)]);
                    #pragma unroll
                    for (int im = 0; im < 4; ++im) {
                        nv4::detail::mma_m16n8k64_nvf4_ue4m3<2u>(d0[im][2], d1[im][2], d2[im][2], d3[im][2], a0[im], a1[im], a2[im], a3[im], bl0, bl1, sfa_x[im], sfb0.x);
                        nv4::detail::mma_m16n8k64_nvf4_ue4m3<3u>(d0[im][3], d1[im][3], d2[im][3], d3[im][3], a0[im], a1[im], a2[im], a3[im], bl2, bl3, sfa_x[im], sfb0.x);
                        const uint32_t rw = ldm_w_row0 + static_cast<uint32_t>(im) * 16u;
                        nv4::detail::ldmatrix_x4(a0[im], a1[im], a2[im], a3[im], &sm.u.p.s_w[st][rw][nv4::detail::swiz_w64_u4(rw, c4w)]);
                    }
                }
            }

            uint2 n_a0 = make_uint2(0u, 0u), n_a1 = make_uint2(0u, 0u), n_a2 = make_uint2(0u, 0u), n_a3 = make_uint2(0u, 0u);
            uint2 n_b0 = make_uint2(0u, 0u), n_b1 = make_uint2(0u, 0u);
            if (k128 + 1u < n_k128 && wm_active) {
                load_sfa_pol(k128 + 1u, sf_evict, sf_ef_pol, n_a0, n_a1, n_a2, n_a3);
                load_sfb(k128 + 1u, n_b0, n_b1);
            }

            if constexpr (BM == 128u) {
                if (wm_active) {
                    nv4::detail::dense_compute_ks1_1term(
                        d0, d1, d2, d3, a0, a1, a2, a3, bh0, bh1, bh2, bh3,
                        sm.u.p.s_xh[st],
                        x0, ldm_c4_half,
                        sfa0.y, sfa1.y, sfa2.y, sfa3.y,
                        sfb0.y, sfb1.y);
                }
            } else {
                if (wm_active) {
                    const uint32_t sfa_y[4] = {sfa0.y, sfa1.y, sfa2.y, sfa3.y};
                    const uint32_t c4x = 2u + ldm_c4_half;
                    nv4::detail::ldmatrix_x4(bl0, bl1, bl2, bl3, &sm.u.p.s_xh[st][x0 + 16u][nv4::detail::swiz_w64_u4(x0 + 16u, c4x)]);
                    #pragma unroll
                    for (int im = 0; im < 4; ++im) {
                        nv4::detail::mma_m16n8k64_nvf4_ue4m3<0u>(d0[im][0], d1[im][0], d2[im][0], d3[im][0], a0[im], a1[im], a2[im], a3[im], bh0, bh1, sfa_y[im], sfb0.y);
                        nv4::detail::mma_m16n8k64_nvf4_ue4m3<1u>(d0[im][1], d1[im][1], d2[im][1], d3[im][1], a0[im], a1[im], a2[im], a3[im], bh2, bh3, sfa_y[im], sfb0.y);
                    }
                    #pragma unroll
                    for (int im = 0; im < 4; ++im) {
                        nv4::detail::mma_m16n8k64_nvf4_ue4m3<2u>(d0[im][2], d1[im][2], d2[im][2], d3[im][2], a0[im], a1[im], a2[im], a3[im], bl0, bl1, sfa_y[im], sfb0.y);
                        nv4::detail::mma_m16n8k64_nvf4_ue4m3<3u>(d0[im][3], d1[im][3], d2[im][3], d3[im][3], a0[im], a1[im], a2[im], a3[im], bl2, bl3, sfa_y[im], sfb0.y);
                    }
                }
            }
            __syncthreads();
            sfa0 = n_a0; sfa1 = n_a1; sfa2 = n_a2; sfa3 = n_a3;
            sfb0 = n_b0; sfb1 = n_b1;
        }

        if (is_last_chunk) nv4::detail::pdl_signal_flags(pdl_flags);

        if (tid < BM) {
            if (tid < cur_batch) {
                sm.u.e.s_toks[tid] = nv4::detail::pdl_ld_u32(reinterpret_cast<const uint32_t*>(&d_sorted_tok[cur_tok_start + tid]));
                sm.u.e.s_rw[tid]   = pdl_load_dep_f32(&d_sorted_w[cur_tok_start + tid]) * w_gs;
            } else {
                sm.u.e.s_toks[tid] = 0u;
                sm.u.e.s_rw[tid]   = 0.0f;
            }
        }
        __syncthreads();

        if (wm_active) {
            #pragma unroll
            for (uint32_t im = 0u; im < 4u; ++im) {
                const uint32_t rr0 = wn * 64u + im * 16u + g;
                const uint32_t rr1 = rr0 + 8u;
                #pragma unroll
                for (uint32_t in = 0u; in < kWarpIn; ++in) {
                    const uint32_t ta = warp_tok0 + in * 8u + t * 2u;
                    const uint32_t tb = ta + 1u;
                    if (ta < cur_batch) {
                        const float sa = sm.u.e.s_rw[ta];
                        if constexpr (ACC_F16) {
                            sm.u.e.s_out[ta][rr0] = __float2half_rn(d0[im][in] * sa);
                            sm.u.e.s_out[ta][rr1] = __float2half_rn(d2[im][in] * sa);
                        } else {
                            sm.u.e.s_out[ta][rr0] = __float2bfloat16_rn(d0[im][in] * sa);
                            sm.u.e.s_out[ta][rr1] = __float2bfloat16_rn(d2[im][in] * sa);
                        }
                    }
                    if (tb < cur_batch) {
                        const float sb = sm.u.e.s_rw[tb];
                        if constexpr (ACC_F16) {
                            sm.u.e.s_out[tb][rr0] = __float2half_rn(d1[im][in] * sb);
                            sm.u.e.s_out[tb][rr1] = __float2half_rn(d3[im][in] * sb);
                        } else {
                            sm.u.e.s_out[tb][rr0] = __float2bfloat16_rn(d1[im][in] * sb);
                            sm.u.e.s_out[tb][rr1] = __float2bfloat16_rn(d3[im][in] * sb);
                        }
                    }
                }
            }
        }
        __syncthreads();

        for (uint32_t tok = warp; tok < cur_batch; tok += 8u) {
            if constexpr (ACC_F16) {
                __half* dst = reinterpret_cast<__half*>(acc_band_base) +
                              static_cast<size_t>(sm.u.e.s_toks[tok]) * acc_stride + acc_col_base;
                const uint32_t c0 = lane * 8u;
                if (row_base + c0 + 8u <= H) {
                    const uint4 v0 = *reinterpret_cast<const uint4*>(&sm.u.e.s_out[tok][c0]);
                    red_add_f16x8(dst + c0, v0);
                }
            } else {
                float* dst = reinterpret_cast<float*>(acc_band_base) +
                             static_cast<size_t>(sm.u.e.s_toks[tok]) * acc_stride + acc_col_base;
                const uint32_t c0 = lane * 4u;
                if (row_base + c0 + 4u <= H) {
                    const uint2 v0 = *reinterpret_cast<const uint2*>(&sm.u.e.s_out[tok][c0]);
                    nv4::detail::red_add_f32x4(dst + c0,
                                               bf16x2_lo_f32(v0.x), bf16x2_hi_f32(v0.x),
                                               bf16x2_lo_f32(v0.y), bf16x2_hi_f32(v0.y));
                }
                const uint32_t c1 = 128u + lane * 4u;
                if (row_base + c1 + 4u <= H) {
                    const uint2 v1 = *reinterpret_cast<const uint2*>(&sm.u.e.s_out[tok][c1]);
                    nv4::detail::red_add_f32x4(dst + c1,
                                               bf16x2_lo_f32(v1.x), bf16x2_hi_f32(v1.x),
                                               bf16x2_lo_f32(v1.y), bf16x2_hi_f32(v1.y));
                }
            }
        }
    }
#else
    (void)tmapW; (void)tmapMh; (void)mid_sf_1t; (void)w_down_scale; (void)w_down_sc;
    (void)d_tiles; (void)d_num_tiles; (void)d_sorted_tok; (void)d_sorted_w; (void)acc_band_base;
    (void)H; (void)I; (void)down_scale_exp_stride; (void)mid_scale2; (void)band_idx;
    (void)hband_n256; (void)forward_tiles; (void)is_final_band; (void)pdl_flags; (void)use_l2_hints;
    (void)acc_prescale;
#endif
}

static inline int s41a_moe_1t_mode_env() {
    static const int val = []() -> int {
        const char* v = std::getenv("SPARKLES_S41A_MOE_1T_MODE");
        if (!v || v[0] == '\0') return -1; /* -1 = AUTO (shape-optimal Sprint 41A default) */
        char* end = nullptr;
        const long p = std::strtol(v, &end, 10);
        if (end == v) return -1;
        return static_cast<int>(p);
    }();
    return val;
}

static inline int s41a_moe_2t_mode_env() {
    static const int val = []() -> int {
        const char* v = std::getenv("SPARKLES_S41A_MOE_2T_MODE");
        if (!v || v[0] == '\0') return -1; /* -1 = AUTO (shape-optimal Sprint 41A default) */
        char* end = nullptr;
        const long p = std::strtol(v, &end, 10);
        if (end == v) return -1;
        return static_cast<int>(p);
    }();
    return val;
}

static bool launch_qwen4_moe_prefill_1term_opt(
    const __nv_bfloat16*          d_X,
    const int32_t*                d_topk_ids,
    const float*                  d_topk_weights,
    const nv4::MoeNvfp4WeightsView& w,
    __nv_bfloat16*                d_Y,
    const nv4::MoePrefillScratch& sc,
    uint32_t                      M,
    uint32_t                      top_k,
    const nv4::MoeLaunchConfig&   cfg,
    uint32_t                      layer_idx,
    MoePrefillOptMode             opt_mode,
    float*&                       out_acc_f32,
    uint32_t&                     out_acc_hband_cols,
    bool&                         out_acc_is_f16,
    float&                        out_acc_inv_prescale,
    cudaStream_t                  stream)
{
    const uint32_t hband_n_f32 = nv4::moe_down_hband_tiles(w.H);
    if (hband_n_f32 == 0u || (hband_n_f32 & 1u) != 0u || !cfg.down_bn256 || !cfg.one_term_gate_up || !cfg.one_term_down) {
        return false;
    }
    const size_t need_bytes = nv4::moe_prefill_scratch_bytes(M, top_k, w.E, w.H, w.I);
    if (!d_X || !d_topk_ids || !d_topk_weights || !sc.base || sc.bytes < need_bytes) return false;
    if (!cfg.skip_bf16_cast && !d_Y) return false;
    if (M < 1024u || top_k == 0u || w.E == 0u || w.E > nv4::kMoeMaxExperts || (w.H & 255u) != 0u || (w.I & 127u) != 0u) {
        return false;
    }

    const uint32_t P = M * top_k;
    const uint32_t avg_toks_per_exp = P / w.E;
    MoePrefillOptMode eff_mode = opt_mode;
    if (eff_mode == MoePrefillOptMode::AUTO) {
        const int env_m = s41a_moe_1t_mode_env();
        if (env_m == 1) eff_mode = MoePrefillOptMode::LEGACY_1T_BM128;
        else            eff_mode = MoePrefillOptMode::OPT_1T_STREAM_PP;
    }

    const bool use_dual_l2   = false;
    const bool use_stream_m  = (eff_mode == MoePrefillOptMode::OPT_1T_STREAM_PP);
    const bool use_ping_pong = (eff_mode == MoePrefillOptMode::OPT_1T_STREAM_PP);
    const bool use_band16    = false;
    const bool eff_sort_desc = cfg.sort_tiles_desc;
    const bool dn_fwd_tiles  = cfg.sort_tiles_desc;

    const int      s35a_mode  = s35a_moe_opt_env();
    const bool     use_s35a   = (s35a_mode > 0) && (cfg.force_bm == 0u) && (avg_toks_per_exp >= 32u);
    const bool     use_bm256  = use_s35a && ((s35a_mode == 6 || s35a_mode == 7) ||
                                             (s35a_mode == 1 && avg_toks_per_exp >= 64u));
    const bool     use_bm192  = !use_bm256 && use_s35a && ((s35a_mode == 3 || s35a_mode == 4 || s35a_mode == 5) ||
                                                           (s35a_mode == 1 && avg_toks_per_exp >= 48u));
    const bool     use_bm128  = !use_bm256 && !use_bm192 && ((cfg.force_bm == 128u) ? true
                                                           : ((cfg.force_bm == 64u) ? false : (avg_toks_per_exp >= 32u)));
    const bool     down_bn128 = use_stream_m || (use_s35a && (s35a_mode == 5 || s35a_mode == 7 || s35a_mode == 8));
    const bool     down_bm128 = (use_bm192 || use_bm256) ? (s35a_mode != 3) : use_bm128;
    const uint32_t bm_val     = use_bm256 ? 256u : (use_bm192 ? 192u : (use_bm128 ? 128u : 64u));
    const uint32_t max_tiles  = std::min(P, w.E + (P / bm_val) + 1u);

    uint8_t* ptr = sc.base;
    auto take = [&](size_t bytes) -> uint8_t* {
        uint8_t* p = ptr;
        ptr += nv4::align_up_256(bytes);
        return p;
    };
    uint32_t*         d_num_tiles  = reinterpret_cast<uint32_t*>(take(4u * sizeof(uint32_t)));
    nv4::MoeTileMeta* d_tiles      = reinterpret_cast<nv4::MoeTileMeta*>(
        take(std::min<size_t>(P, static_cast<size_t>(w.E) + (P / 64u) + 1u) * sizeof(nv4::MoeTileMeta)));
    int32_t*          d_sorted_tok = reinterpret_cast<int32_t*>(take(static_cast<size_t>(P) * sizeof(int32_t)));
    float*            d_sorted_w   = reinterpret_cast<float*>(take(static_cast<size_t>(P) * sizeof(float)));
    uint8_t*          d_x_q_2t     = take(static_cast<size_t>(M) * w.H);
    uint4*            d_x_sf_2t    = reinterpret_cast<uint4*>(take(static_cast<size_t>(M) * (w.H >> 3)));
    float*            d_x_scale2   = reinterpret_cast<float*>(take(static_cast<size_t>(M) * sizeof(float)));
    uint8_t*          d_mid_q_hi   = take(static_cast<size_t>(P) * (w.I >> 1));
    uint8_t*          d_mid_q_lo   = take(static_cast<size_t>(P) * (w.I >> 1));
    uint2*            d_mid_sf_u2  = reinterpret_cast<uint2*>(take(static_cast<size_t>(P) * (w.I >> 3)));
    float*            d_acc_f32    = reinterpret_cast<float*>(take(static_cast<size_t>(M) * w.H * sizeof(float)));

    const size_t gate_sc_stride = w.gate_scale_exp_stride ? w.gate_scale_exp_stride
                                                          : (static_cast<size_t>(w.I) * (w.H >> 4));
    const size_t up_sc_stride   = w.up_scale_exp_stride   ? w.up_scale_exp_stride
                                                          : (static_cast<size_t>(w.I) * (w.H >> 4));
    const size_t down_sc_stride = w.down_scale_exp_stride ? w.down_scale_exp_stride
                                                          : (static_cast<size_t>(w.H) * (w.I >> 4));

    const bool     use_pdl      = cfg.enable_pdl && nv4::pdl_env_enabled();
    const bool     use_disc     = cfg.discard_l2 && nv4::l2_discard_env_enabled();
    const uint32_t use_hints    = nv4::h1_hints_env_enabled() ? 1u : 0u;
    const uint32_t x_disc_lines = (use_disc && ((reinterpret_cast<uintptr_t>(d_x_q_2t) & 127u) == 0u))
                                      ? ((M * (w.H >> 1)) >> 7) : 0u;

    CUtensorMap tmW0{}, tmW1{}, tmW0_keep{}, tmW1_keep{}, tmWd{}, tmWd_keep{}, tmMh{};
    auto& tma = nv4::detail::TmaRuntime::instance();
    const CUtensorMapL2promotion wgu_l2_promo =
        (use_hints != 0u && moe_gu_w_no_l2_promo_env()) ? CU_TENSOR_MAP_L2_PROMOTION_NONE : CU_TENSOR_MAP_L2_PROMOTION_L2_256B;
    const CUtensorMapL2promotion wd_l2_promo =
        (use_hints != 0u) ? CU_TENSOR_MAP_L2_PROMOTION_NONE : CU_TENSOR_MAP_L2_PROMOTION_L2_128B;
    if (!tma.encode_2d_u8_64xB(tmW0, w.w_gate, w.E * w.I, w.H >> 1, 64u, wgu_l2_promo) ||
        !tma.encode_2d_u8_64xB(tmW1, w.w_up,   w.E * w.I, w.H >> 1, 64u, wgu_l2_promo) ||
        !tma.encode_2d_u8_64xB(tmWd, w.w_down, w.E * w.H, w.I >> 1, 128u, wd_l2_promo) ||
        !tma.encode_2d_u8_64xB(tmMh, d_mid_q_hi, P, w.I >> 1, 64u, CU_TENSOR_MAP_L2_PROMOTION_L2_128B)) {
        return false;
    }
    if (use_dual_l2) {
        if (!tma.encode_2d_u8_64xB(tmW0_keep, w.w_gate, w.E * w.I, w.H >> 1, 64u,  CU_TENSOR_MAP_L2_PROMOTION_L2_128B) ||
            !tma.encode_2d_u8_64xB(tmW1_keep, w.w_up,   w.E * w.I, w.H >> 1, 64u,  CU_TENSOR_MAP_L2_PROMOTION_L2_128B) ||
            !tma.encode_2d_u8_64xB(tmWd_keep, w.w_down, w.E * w.H, w.I >> 1, 128u, CU_TENSOR_MAP_L2_PROMOTION_L2_128B)) {
            return false;
        }
    } else {
        tmW0_keep = tmW0;
        tmW1_keep = tmW1;
        tmWd_keep = tmWd;
    }

    /* Stage 0+1: Co-Scheduled Build-Tiles (CTA 0) + 2-Tok/CTA 1-Term Quant-X (CTAs 1..ceil(M/2)) when E<=256 & H<=2048! */
    const bool     fast_e256   = moe_build_v2_env() && (w.E <= 256u);
    const uint32_t n_blk16     = w.H >> 4;
    const bool     fused_bq    = fast_e256 && (n_blk16 <= 128u) && s38a_fused_build_quant_env();
    cudaError_t    err         = cudaSuccess;
    if (fused_bq) {
        const uint32_t bq_grid = 1u + ((M + 1u) >> 1);
        const uint32_t bq_pdl  = use_pdl ? 2u : 0u;
        if (use_bm256) {
            err = pdl_launch(k_qwen4_moe_build_and_quant_x_1term_e256<256u>, dim3(bq_grid), 256u, 0, stream, use_pdl,
                             d_topk_ids, d_topk_weights, d_tiles, d_num_tiles, d_sorted_tok, d_sorted_w,
                             P, top_k, w.E, eff_sort_desc,
                             d_X, d_x_q_2t, reinterpret_cast<uint2*>(d_x_sf_2t), d_x_scale2, M, w.H, use_hints, bq_pdl);
        } else if (use_bm192) {
            err = pdl_launch(k_qwen4_moe_build_and_quant_x_1term_e256<192u>, dim3(bq_grid), 256u, 0, stream, use_pdl,
                             d_topk_ids, d_topk_weights, d_tiles, d_num_tiles, d_sorted_tok, d_sorted_w,
                             P, top_k, w.E, eff_sort_desc,
                             d_X, d_x_q_2t, reinterpret_cast<uint2*>(d_x_sf_2t), d_x_scale2, M, w.H, use_hints, bq_pdl);
        } else if (use_bm128) {
            err = pdl_launch(k_qwen4_moe_build_and_quant_x_1term_e256<128u>, dim3(bq_grid), 256u, 0, stream, use_pdl,
                             d_topk_ids, d_topk_weights, d_tiles, d_num_tiles, d_sorted_tok, d_sorted_w,
                             P, top_k, w.E, eff_sort_desc,
                             d_X, d_x_q_2t, reinterpret_cast<uint2*>(d_x_sf_2t), d_x_scale2, M, w.H, use_hints, bq_pdl);
        } else {
            err = pdl_launch(k_qwen4_moe_build_and_quant_x_1term_e256<64u>, dim3(bq_grid), 256u, 0, stream, use_pdl,
                             d_topk_ids, d_topk_weights, d_tiles, d_num_tiles, d_sorted_tok, d_sorted_w,
                             P, top_k, w.E, eff_sort_desc,
                             d_X, d_x_q_2t, reinterpret_cast<uint2*>(d_x_sf_2t), d_x_scale2, M, w.H, use_hints, bq_pdl);
        }
        if (err != cudaSuccess) return false;
    } else {
        if (use_bm256) {
            if (fast_e256) {
                k_qwen4_moe_build_and_scatter_e256<256u><<<1u, 256u, 0, stream>>>(
                    d_topk_ids, d_topk_weights, d_tiles, d_num_tiles, d_sorted_tok, d_sorted_w,
                    P, top_k, w.E, use_pdl ? 2u : 0u, eff_sort_desc);
            } else {
                nv4::detail::k_moe_build_and_scatter<256u><<<1u, 512u, 0, stream>>>(
                    d_topk_ids, d_topk_weights, d_tiles, d_num_tiles, d_sorted_tok, d_sorted_w,
                    P, top_k, w.E, use_pdl ? 2u : 0u, eff_sort_desc);
            }
        } else if (use_bm192) {
            if (fast_e256) {
                k_qwen4_moe_build_and_scatter_e256<192u><<<1u, 256u, 0, stream>>>(
                    d_topk_ids, d_topk_weights, d_tiles, d_num_tiles, d_sorted_tok, d_sorted_w,
                    P, top_k, w.E, use_pdl ? 2u : 0u, eff_sort_desc);
            } else {
                nv4::detail::k_moe_build_and_scatter<192u><<<1u, 512u, 0, stream>>>(
                    d_topk_ids, d_topk_weights, d_tiles, d_num_tiles, d_sorted_tok, d_sorted_w,
                    P, top_k, w.E, use_pdl ? 2u : 0u, eff_sort_desc);
            }
        } else if (use_bm128) {
            if (fast_e256) {
                k_qwen4_moe_build_and_scatter_e256<128u><<<1u, 256u, 0, stream>>>(
                    d_topk_ids, d_topk_weights, d_tiles, d_num_tiles, d_sorted_tok, d_sorted_w,
                    P, top_k, w.E, use_pdl ? 2u : 0u, eff_sort_desc);
            } else {
                nv4::detail::k_moe_build_and_scatter<128u><<<1u, 512u, 0, stream>>>(
                    d_topk_ids, d_topk_weights, d_tiles, d_num_tiles, d_sorted_tok, d_sorted_w,
                    P, top_k, w.E, use_pdl ? 2u : 0u, eff_sort_desc);
            }
        } else {
            if (fast_e256) {
                k_qwen4_moe_build_and_scatter_e256<64u><<<1u, 256u, 0, stream>>>(
                    d_topk_ids, d_topk_weights, d_tiles, d_num_tiles, d_sorted_tok, d_sorted_w,
                    P, top_k, w.E, use_pdl ? 2u : 0u, eff_sort_desc);
            } else {
                nv4::detail::k_moe_build_and_scatter<64u><<<1u, 512u, 0, stream>>>(
                    d_topk_ids, d_topk_weights, d_tiles, d_num_tiles, d_sorted_tok, d_sorted_w,
                    P, top_k, w.E, use_pdl ? 2u : 0u, eff_sort_desc);
            }
        }

        const uint32_t q_pdl = use_pdl ? 3u : 0u;
        if (n_blk16 <= 128u) {
            err = pdl_launch(nv4::detail::k_quant_x_moe_nvfp4_2term_zero_acc<128u, true>, dim3(M), 128u, 0, stream, use_pdl,
                             d_X, d_x_q_2t, d_x_sf_2t, d_x_scale2, static_cast<float*>(nullptr), M, w.H, q_pdl);
        } else if (n_blk16 <= 192u) {
            err = pdl_launch(nv4::detail::k_quant_x_moe_nvfp4_2term_zero_acc<192u, true>, dim3(M), 192u, 0, stream, use_pdl,
                             d_X, d_x_q_2t, d_x_sf_2t, d_x_scale2, static_cast<float*>(nullptr), M, w.H, q_pdl);
        } else {
            err = pdl_launch(nv4::detail::k_quant_x_moe_nvfp4_2term_zero_acc<256u, true>, dim3(M), 256u, 0, stream, use_pdl,
                             d_X, d_x_q_2t, d_x_sf_2t, d_x_scale2, static_cast<float*>(nullptr), M, w.H, q_pdl);
        }
        if (err != cudaSuccess) return false;
    }

    /* Stage 2: 1-Term Gate+Up+SwiGLU+MidQuant (S41A STREAM_MID BM=128 / S35A baseline). */
    float mid_s2 = (cfg.mid_scale2 > 0.0f) ? cfg.mid_scale2 : 0.125f;
    const float ov = (cfg.one_term_mid_scale2 > 0.0f) ? cfg.one_term_mid_scale2 : nv4::moe_1term_mid_scale2_env();
    if (ov > 0.0f) mid_s2 = ov;

    const uint32_t gu_grid_x = (w.I + 63u) / 64u;
    if (use_s35a && use_bm256) {
        if (!nv4::detail::ensure_kernel_smem<k_qwen4_moe_gate_up_1term_3s<256u, false>>(kQwen4MoeGu3sSmemBytes)) return false;
        err = pdl_launch(k_qwen4_moe_gate_up_1term_3s<256u, false>, dim3(gu_grid_x, max_tiles), 256u, kQwen4MoeGu3sSmemBytes, stream, use_pdl,
                         tmW0, tmW1, tmW0_keep, tmW1_keep, d_x_q_2t, reinterpret_cast<const uint2*>(d_x_sf_2t), d_x_scale2,
                         w.w_gate_scale, w.w_up_scale, w.w_gate_sc, w.w_up_sc,
                         d_tiles, d_num_tiles, d_sorted_tok,
                         d_mid_q_hi, reinterpret_cast<uint32_t*>(d_mid_sf_u2),
                         w.H, w.I, gate_sc_stride, up_sc_stride, mid_s2, x_disc_lines,
                         use_pdl ? 3u : 0u, use_hints);
    } else if (use_s35a && use_bm192) {
        if (!nv4::detail::ensure_kernel_smem<k_qwen4_moe_gate_up_1term_3s<192u, false>>(kQwen4MoeGu3sSmemBytes)) return false;
        err = pdl_launch(k_qwen4_moe_gate_up_1term_3s<192u, false>, dim3(gu_grid_x, max_tiles), 256u, kQwen4MoeGu3sSmemBytes, stream, use_pdl,
                         tmW0, tmW1, tmW0_keep, tmW1_keep, d_x_q_2t, reinterpret_cast<const uint2*>(d_x_sf_2t), d_x_scale2,
                         w.w_gate_scale, w.w_up_scale, w.w_gate_sc, w.w_up_sc,
                         d_tiles, d_num_tiles, d_sorted_tok,
                         d_mid_q_hi, reinterpret_cast<uint32_t*>(d_mid_sf_u2),
                         w.H, w.I, gate_sc_stride, up_sc_stride, mid_s2, x_disc_lines,
                         use_pdl ? 3u : 0u, use_hints);
    } else if (use_s35a && use_bm128) {
        if (use_stream_m && use_dual_l2) {
            if (!nv4::detail::ensure_kernel_smem<k_qwen4_moe_gate_up_1term_3s<128u, true, true>>(kQwen4MoeGu3sSmemBytes)) return false;
            err = pdl_launch(k_qwen4_moe_gate_up_1term_3s<128u, true, true>, dim3(gu_grid_x, max_tiles), 256u, kQwen4MoeGu3sSmemBytes, stream, use_pdl,
                             tmW0, tmW1, tmW0_keep, tmW1_keep, d_x_q_2t, reinterpret_cast<const uint2*>(d_x_sf_2t), d_x_scale2,
                             w.w_gate_scale, w.w_up_scale, w.w_gate_sc, w.w_up_sc,
                             d_tiles, d_num_tiles, d_sorted_tok,
                             d_mid_q_hi, reinterpret_cast<uint32_t*>(d_mid_sf_u2),
                             w.H, w.I, gate_sc_stride, up_sc_stride, mid_s2, x_disc_lines,
                             use_pdl ? 3u : 0u, use_hints);
        } else if (use_stream_m) {
            if (!nv4::detail::ensure_kernel_smem<k_qwen4_moe_gate_up_1term_3s<128u, false, true>>(kQwen4MoeGu3sSmemBytes)) return false;
            err = pdl_launch(k_qwen4_moe_gate_up_1term_3s<128u, false, true>, dim3(gu_grid_x, max_tiles), 256u, kQwen4MoeGu3sSmemBytes, stream, use_pdl,
                             tmW0, tmW1, tmW0_keep, tmW1_keep, d_x_q_2t, reinterpret_cast<const uint2*>(d_x_sf_2t), d_x_scale2,
                             w.w_gate_scale, w.w_up_scale, w.w_gate_sc, w.w_up_sc,
                             d_tiles, d_num_tiles, d_sorted_tok,
                             d_mid_q_hi, reinterpret_cast<uint32_t*>(d_mid_sf_u2),
                             w.H, w.I, gate_sc_stride, up_sc_stride, mid_s2, x_disc_lines,
                             use_pdl ? 3u : 0u, use_hints);
        } else if (use_dual_l2) {
            if (!nv4::detail::ensure_kernel_smem<k_qwen4_moe_gate_up_1term_3s<128u, true, false>>(kQwen4MoeGu3sSmemBytes)) return false;
            err = pdl_launch(k_qwen4_moe_gate_up_1term_3s<128u, true, false>, dim3(gu_grid_x, max_tiles), 256u, kQwen4MoeGu3sSmemBytes, stream, use_pdl,
                             tmW0, tmW1, tmW0_keep, tmW1_keep, d_x_q_2t, reinterpret_cast<const uint2*>(d_x_sf_2t), d_x_scale2,
                             w.w_gate_scale, w.w_up_scale, w.w_gate_sc, w.w_up_sc,
                             d_tiles, d_num_tiles, d_sorted_tok,
                             d_mid_q_hi, reinterpret_cast<uint32_t*>(d_mid_sf_u2),
                             w.H, w.I, gate_sc_stride, up_sc_stride, mid_s2, x_disc_lines,
                             use_pdl ? 3u : 0u, use_hints);
        } else {
            if (!nv4::detail::ensure_kernel_smem<k_qwen4_moe_gate_up_1term_3s<128u, false, false>>(kQwen4MoeGu3sSmemBytes)) return false;
            err = pdl_launch(k_qwen4_moe_gate_up_1term_3s<128u, false, false>, dim3(gu_grid_x, max_tiles), 256u, kQwen4MoeGu3sSmemBytes, stream, use_pdl,
                             tmW0, tmW1, tmW0_keep, tmW1_keep, d_x_q_2t, reinterpret_cast<const uint2*>(d_x_sf_2t), d_x_scale2,
                             w.w_gate_scale, w.w_up_scale, w.w_gate_sc, w.w_up_sc,
                             d_tiles, d_num_tiles, d_sorted_tok,
                             d_mid_q_hi, reinterpret_cast<uint32_t*>(d_mid_sf_u2),
                             w.H, w.I, gate_sc_stride, up_sc_stride, mid_s2, x_disc_lines,
                             use_pdl ? 3u : 0u, use_hints);
        }
    } else if (use_bm128) {
        nv4::SwiGluActivation act_fn{};
        constexpr auto k_gu = nv4::detail::k_moe_nvfp4_2term_gate_up_tma<
            128u, nv4::MoeGateUpLayout::Split, nv4::WeightScaleLayout::Swizzled128x4, nv4::SwiGluActivation, true>;
        if (!nv4::detail::ensure_kernel_smem<k_gu>(nv4::detail::kMoeGateUpSmemBytes)) return false;
        err = pdl_launch(k_gu, dim3(gu_grid_x, max_tiles), 256u, nv4::detail::kMoeGateUpSmemBytes, stream, use_pdl,
                         tmW0, tmW1, d_x_q_2t, d_x_sf_2t, d_x_scale2,
                         w.w_gate_scale, w.w_up_scale, w.w_gate_sc, w.w_up_sc,
                         d_tiles, d_num_tiles, d_sorted_tok,
                         d_mid_q_hi, d_mid_q_lo, d_mid_sf_u2,
                         w.H, w.I, gate_sc_stride, up_sc_stride, mid_s2, x_disc_lines, act_fn,
                         use_pdl ? 3u : 0u, use_hints, 1u, 0.0f);
    } else {
        nv4::SwiGluActivation act_fn{};
        constexpr auto k_gu = nv4::detail::k_moe_nvfp4_2term_gate_up_tma<
            64u, nv4::MoeGateUpLayout::Split, nv4::WeightScaleLayout::Swizzled128x4, nv4::SwiGluActivation, true>;
        if (!nv4::detail::ensure_kernel_smem<k_gu>(nv4::detail::kMoeGateUpSmemBytes)) return false;
        err = pdl_launch(k_gu, dim3(gu_grid_x, max_tiles), 256u, nv4::detail::kMoeGateUpSmemBytes, stream, use_pdl,
                         tmW0, tmW1, d_x_q_2t, d_x_sf_2t, d_x_scale2,
                         w.w_gate_scale, w.w_up_scale, w.w_gate_sc, w.w_up_sc,
                         d_tiles, d_num_tiles, d_sorted_tok,
                         d_mid_q_hi, d_mid_q_lo, d_mid_sf_u2,
                         w.H, w.I, gate_sc_stride, up_sc_stride, mid_s2, x_disc_lines, act_fn,
                         use_pdl ? 3u : 0u, use_hints, 1u, 0.0f);
    }
    if (err != cudaSuccess) return false;

    /* Stage 3: L2-Resident MoE Down (Layer-selective Prescaled FP16 on L>=start_layer..end_layer, exact FP32 on early/final layers!). */
    const int      acc_f16_mode  = moe_down_acc_f16_env();
    const uint32_t f16_start_lyr = moe_down_acc_f16_start_layer_env();
    const uint32_t f16_end_lyr   = moe_down_acc_f16_end_layer_env();
    const bool     layer_ok_f16  = (layer_idx == 0xFFFFFFFFu) || (layer_idx >= f16_start_lyr && layer_idx <= f16_end_lyr);
    const bool     use_acc_f16   = (acc_f16_mode > 0) && layer_ok_f16 && ((w.H & 255u) == 0u);
    const float    acc_prescale  = use_acc_f16 ? moe_down_acc_f16_prescale_env() : 1.0f;
    const float    acc_inv_pre   = use_acc_f16 ? (1.0f / acc_prescale) : 1.0f;
    const uint32_t total_n256    = w.H >> 8;

    uint32_t num_bands  = 1u;
    uint32_t hband_n256 = total_n256;
    if (use_acc_f16) {
        const size_t full_f16_bytes = static_cast<size_t>(M) * static_cast<size_t>(w.H) * sizeof(__half);
        const size_t max_band_bytes = (use_band16 || acc_f16_mode == 1) ? (16ull << 20) : (8ull << 20);
        if (full_f16_bytes <= max_band_bytes) {
            num_bands  = 1u;
            hband_n256 = total_n256;
        } else {
            uint32_t nb = 2u;
            while (nb < total_n256 && ((total_n256 % nb) != 0u || (full_f16_bytes / nb) > max_band_bytes)) {
                nb <<= 1;
            }
            if ((total_n256 % nb) != 0u) nb = 1u;
            num_bands  = nb;
            hband_n256 = total_n256 / nb;
        }
    } else {
        const size_t full_f32_bytes = static_cast<size_t>(M) * static_cast<size_t>(w.H) * sizeof(float);
        const size_t max_f32_band   = use_band16 ? (16ull << 20) : (8ull << 20);
        uint32_t nb = total_n256 / (hband_n_f32 >> 1);
        while (nb < total_n256 && ((total_n256 % nb) != 0u || (full_f32_bytes / nb) > max_f32_band)) {
            nb <<= 1;
        }
        if ((total_n256 % nb) != 0u) nb = total_n256 / (hband_n_f32 >> 1);
        num_bands  = nb;
        hband_n256 = total_n256 / nb;
    }

    const uint32_t band_cols  = hband_n256 << 8;
    const uint64_t band_elems = static_cast<uint64_t>(M) * static_cast<uint64_t>(band_cols);
    const uint64_t band_bytes = band_elems * (use_acc_f16 ? sizeof(__half) : sizeof(float));
    const uint64_t band_vec8  = band_bytes >> 5;
    const uint32_t z_grid     = static_cast<uint32_t>(std::min<uint64_t>(192ull, (band_vec8 + 255ull) / 256ull));
    const dim3     dn_grid(hband_n256 * max_tiles, 1u, 1u);
    const uint32_t hband_n128_dn = hband_n256 << 1;
    const dim3     dn_grid_128(hband_n128_dn * max_tiles, 1u, 1u);

    if (down_bn128) {
        if (use_dual_l2) {
            if (use_acc_f16) {
                if (!nv4::detail::ensure_kernel_smem<k_qwen4_moe_down_1term_band_tma_bn128_16w<true, true>>(kQwen4MoeDown1tSmemBn128_16w)) return false;
            } else {
                if (!nv4::detail::ensure_kernel_smem<k_qwen4_moe_down_1term_band_tma_bn128_16w<false, true>>(kQwen4MoeDown1tSmemBn128_16w)) return false;
            }
        } else {
            if (use_acc_f16) {
                if (!nv4::detail::ensure_kernel_smem<k_qwen4_moe_down_1term_band_tma_bn128_16w<true, false>>(kQwen4MoeDown1tSmemBn128_16w)) return false;
            } else {
                if (!nv4::detail::ensure_kernel_smem<k_qwen4_moe_down_1term_band_tma_bn128_16w<false, false>>(kQwen4MoeDown1tSmemBn128_16w)) return false;
            }
        }
    } else if (use_acc_f16) {
        if (down_bm128) {
            if (!nv4::detail::ensure_kernel_smem<k_qwen4_moe_down_1term_band_tma_bn256<128u, true>>(kQwen4MoeDown1tSmemBm128)) return false;
        } else {
            if (!nv4::detail::ensure_kernel_smem<k_qwen4_moe_down_1term_band_tma_bn256<64u, true>>(kQwen4MoeDown1tSmemBm64)) return false;
        }
    } else {
        if (down_bm128) {
            if (!nv4::detail::ensure_kernel_smem<k_qwen4_moe_down_1term_band_tma_bn256<128u, false>>(kQwen4MoeDown1tSmemBm128)) return false;
        } else {
            if (!nv4::detail::ensure_kernel_smem<k_qwen4_moe_down_1term_band_tma_bn256<64u, false>>(kQwen4MoeDown1tSmemBm64)) return false;
        }
    }

    for (uint32_t b = 0u; b < num_bands; ++b) {
        void* const band_ptr   = reinterpret_cast<uint8_t*>(d_acc_f32) + static_cast<size_t>(b) * band_bytes;
        const bool  final_band = (b + 1u == num_bands);
        const bool  b_fwd      = use_ping_pong ? ((b & 1u) != 0u) : dn_fwd_tiles;
        const uint32_t z_pdl   = use_pdl ? 3u : 0u;
        const uint32_t d_pdl   = use_pdl ? ((!final_band || !cfg.skip_bf16_cast) ? 3u : 1u) : 0u;

        err = pdl_launch(k_qwen4_zero_f32_l2_hot, dim3(z_grid), 256u, 0, stream, use_pdl,
                         reinterpret_cast<float*>(band_ptr), band_vec8, use_hints, z_pdl);
        if (err != cudaSuccess) return false;

        if (down_bn128) {
            if (use_dual_l2) {
                if (use_acc_f16) {
                    err = pdl_launch(k_qwen4_moe_down_1term_band_tma_bn128_16w<true, true>, dn_grid_128, 256u, kQwen4MoeDown1tSmemBn128_16w, stream, use_pdl,
                                     tmWd, tmWd_keep, tmMh, d_mid_sf_u2, w.w_down_scale, w.w_down_sc,
                                     d_tiles, d_num_tiles, d_sorted_tok, d_sorted_w, band_ptr,
                                     w.H, w.I, down_sc_stride, mid_s2, b, hband_n128_dn,
                                     b_fwd, final_band, d_pdl, use_hints, acc_prescale);
                } else {
                    err = pdl_launch(k_qwen4_moe_down_1term_band_tma_bn128_16w<false, true>, dn_grid_128, 256u, kQwen4MoeDown1tSmemBn128_16w, stream, use_pdl,
                                     tmWd, tmWd_keep, tmMh, d_mid_sf_u2, w.w_down_scale, w.w_down_sc,
                                     d_tiles, d_num_tiles, d_sorted_tok, d_sorted_w, band_ptr,
                                     w.H, w.I, down_sc_stride, mid_s2, b, hband_n128_dn,
                                     b_fwd, final_band, d_pdl, use_hints, 1.0f);
                }
            } else {
                if (use_acc_f16) {
                    err = pdl_launch(k_qwen4_moe_down_1term_band_tma_bn128_16w<true, false>, dn_grid_128, 256u, kQwen4MoeDown1tSmemBn128_16w, stream, use_pdl,
                                     tmWd, tmWd_keep, tmMh, d_mid_sf_u2, w.w_down_scale, w.w_down_sc,
                                     d_tiles, d_num_tiles, d_sorted_tok, d_sorted_w, band_ptr,
                                     w.H, w.I, down_sc_stride, mid_s2, b, hband_n128_dn,
                                     b_fwd, final_band, d_pdl, use_hints, acc_prescale);
                } else {
                    err = pdl_launch(k_qwen4_moe_down_1term_band_tma_bn128_16w<false, false>, dn_grid_128, 256u, kQwen4MoeDown1tSmemBn128_16w, stream, use_pdl,
                                     tmWd, tmWd_keep, tmMh, d_mid_sf_u2, w.w_down_scale, w.w_down_sc,
                                     d_tiles, d_num_tiles, d_sorted_tok, d_sorted_w, band_ptr,
                                     w.H, w.I, down_sc_stride, mid_s2, b, hband_n128_dn,
                                     b_fwd, final_band, d_pdl, use_hints, 1.0f);
                }
            }
        } else if (use_acc_f16) {
            if (down_bm128) {
                err = pdl_launch(k_qwen4_moe_down_1term_band_tma_bn256<128u, true>, dn_grid, 256u, kQwen4MoeDown1tSmemBm128, stream, use_pdl,
                                 tmWd, tmMh, d_mid_sf_u2, w.w_down_scale, w.w_down_sc,
                                 d_tiles, d_num_tiles, d_sorted_tok, d_sorted_w, band_ptr,
                                 w.H, w.I, down_sc_stride, mid_s2, b, hband_n256,
                                 eff_sort_desc, final_band, d_pdl, use_hints, acc_prescale);
            } else {
                err = pdl_launch(k_qwen4_moe_down_1term_band_tma_bn256<64u, true>, dn_grid, 256u, kQwen4MoeDown1tSmemBm64, stream, use_pdl,
                                 tmWd, tmMh, d_mid_sf_u2, w.w_down_scale, w.w_down_sc,
                                 d_tiles, d_num_tiles, d_sorted_tok, d_sorted_w, band_ptr,
                                 w.H, w.I, down_sc_stride, mid_s2, b, hband_n256,
                                 eff_sort_desc, final_band, d_pdl, use_hints, acc_prescale);
            }
        } else {
            if (down_bm128) {
                err = pdl_launch(k_qwen4_moe_down_1term_band_tma_bn256<128u, false>, dn_grid, 256u, kQwen4MoeDown1tSmemBm128, stream, use_pdl,
                                 tmWd, tmMh, d_mid_sf_u2, w.w_down_scale, w.w_down_sc,
                                 d_tiles, d_num_tiles, d_sorted_tok, d_sorted_w, band_ptr,
                                 w.H, w.I, down_sc_stride, mid_s2, b, hband_n256,
                                 eff_sort_desc, final_band, d_pdl, use_hints, 1.0f);
            } else {
                err = pdl_launch(k_qwen4_moe_down_1term_band_tma_bn256<64u, false>, dn_grid, 256u, kQwen4MoeDown1tSmemBm64, stream, use_pdl,
                                 tmWd, tmMh, d_mid_sf_u2, w.w_down_scale, w.w_down_sc,
                                 d_tiles, d_num_tiles, d_sorted_tok, d_sorted_w, band_ptr,
                                 w.H, w.I, down_sc_stride, mid_s2, b, hband_n256,
                                 eff_sort_desc, final_band, d_pdl, use_hints, 1.0f);
            }
        }
        if (err != cudaSuccess) return false;
    }

    out_acc_f32          = d_acc_f32;
    out_acc_hband_cols   = (num_bands > 1u) ? band_cols : 0u;
    out_acc_is_f16       = use_acc_f16;
    out_acc_inv_prescale = acc_inv_pre;
    if (cfg.skip_bf16_cast) return true;

    const uint64_t total_out = static_cast<uint64_t>(M) * static_cast<uint64_t>(w.H);
    const uint32_t cast_grid = static_cast<uint32_t>(((total_out >> 2) + 255ull) / 256ull);
    const uint32_t hband_n128 = (num_bands > 1u) ? (hband_n256 << 1) : 0u;
    if (use_acc_f16) {
        if (cfg.accumulate_out) {
            err = pdl_launch(k_qwen4_moe_f16_to_bf16_vec_hband<true>, dim3(cast_grid), 256u, 0, stream, use_pdl,
                             reinterpret_cast<const __half*>(d_acc_f32), d_Y, total_out, use_disc, use_pdl ? 1u : 0u,
                             M, w.H, hband_n128, acc_inv_pre);
        } else {
            err = pdl_launch(k_qwen4_moe_f16_to_bf16_vec_hband<false>, dim3(cast_grid), 256u, 0, stream, use_pdl,
                             reinterpret_cast<const __half*>(d_acc_f32), d_Y, total_out, use_disc, use_pdl ? 1u : 0u,
                             M, w.H, hband_n128, acc_inv_pre);
        }
    } else {
        const uint32_t hband_n128_f32 = hband_n256 << 1;
        if (cfg.accumulate_out) {
            err = pdl_launch(nv4::detail::k_moe_f32_to_bf16_vec_hband<true>, dim3(cast_grid), 256u, 0, stream, use_pdl,
                             d_acc_f32, d_Y, total_out, use_disc, use_pdl ? 1u : 0u, M, w.H, hband_n128_f32);
        } else {
            err = pdl_launch(nv4::detail::k_moe_f32_to_bf16_vec_hband<false>, dim3(cast_grid), 256u, 0, stream, use_pdl,
                             d_acc_f32, d_Y, total_out, use_disc, use_pdl ? 1u : 0u, M, w.H, hband_n128_f32);
        }
    }
    return err == cudaSuccess;
}

/* Sprint 41A: Exact 2-Term MoE Fast Path for L0 / L1 / L39 (0.0000 NLL drift, Test 9C bit-exact!):
 *   - Eliminates 64 MiB DRAM acc_zero write + 64 MiB DRAM RFO via per-band 8 MiB L2-hot zeroer.
 *   - Co-scheduled build + 2-term quant_x (hides tile build behind 2-tok/CTA quant_x).
 *   - 2-CTA/SM (16w/SM) 3-stage-W STREAM_MID Gate+Up (46 KiB SMEM, STACK:0 LOCAL:0).
 *   - 2-CTA/SM (16w/SM) bn128_16w 2-term Down over 8 MiB L2-hot FP32 bands + ping-pong + non-tail evict_mh! */
static bool launch_qwen4_moe_prefill_2term_opt(
    const __nv_bfloat16*          d_X,
    const int32_t*                d_topk_ids,
    const float*                  d_topk_weights,
    const nv4::MoeNvfp4WeightsView& w,
    __nv_bfloat16*                d_Y,
    const nv4::MoePrefillScratch& sc,
    uint32_t                      M,
    uint32_t                      top_k,
    const nv4::MoeLaunchConfig&   cfg,
    MoePrefillOptMode             opt_mode,
    float*&                       out_acc_f32,
    uint32_t&                     out_acc_hband_cols,
    cudaStream_t                  stream)
{
    const uint32_t hband_n_f32 = nv4::moe_down_hband_tiles(w.H);
    if (hband_n_f32 == 0u || (hband_n_f32 & 1u) != 0u || !cfg.down_bn256) return false;
    const size_t need_bytes = nv4::moe_prefill_scratch_bytes(M, top_k, w.E, w.H, w.I);
    if (!d_X || !d_topk_ids || !d_topk_weights || !sc.base || sc.bytes < need_bytes) return false;
    if (!cfg.skip_bf16_cast && !d_Y) return false;
    if (M < 1024u || top_k == 0u || w.E == 0u || w.E > 256u || (w.H & 255u) != 0u || (w.I & 127u) != 0u || (w.H >> 4) > 128u) {
        return false;
    }

    const uint32_t P = M * top_k;
    const uint32_t avg_toks_per_exp = P / w.E;
    MoePrefillOptMode eff_mode = opt_mode;
    if (eff_mode == MoePrefillOptMode::AUTO) {
        const int env_m = s41a_moe_2t_mode_env();
        if (env_m == 0)      return false; /* explicit fallback to core 2-term */
        else if (env_m == 4) eff_mode = MoePrefillOptMode::OPT_2T_BN128_16W;
        else                 eff_mode = MoePrefillOptMode::OPT_2T_3S16W_B8;
    }

    const bool use_gu_3s16w  = (eff_mode == MoePrefillOptMode::OPT_2T_3S16W_B8);
    const bool use_2t_b16    = false;
    const bool use_2t_pp     = use_gu_3s16w;
    const bool use_bm128     = use_gu_3s16w || (cfg.force_bm == 128u) || (cfg.force_bm == 0u && avg_toks_per_exp >= 32u);
    const uint32_t bm_val    = use_bm128 ? 128u : 64u;
    const uint32_t max_tiles = std::min(P, w.E + (P / bm_val) + 1u);
    const bool eff_sort_desc = cfg.sort_tiles_desc;
    const bool dn_fwd_tiles  = cfg.sort_tiles_desc;

    uint8_t* ptr = sc.base;
    auto take = [&](size_t bytes) -> uint8_t* {
        uint8_t* p = ptr;
        ptr += nv4::align_up_256(bytes);
        return p;
    };
    uint32_t*         d_num_tiles  = reinterpret_cast<uint32_t*>(take(4u * sizeof(uint32_t)));
    nv4::MoeTileMeta* d_tiles      = reinterpret_cast<nv4::MoeTileMeta*>(
        take(std::min<size_t>(P, static_cast<size_t>(w.E) + (P / 64u) + 1u) * sizeof(nv4::MoeTileMeta)));
    int32_t*          d_sorted_tok = reinterpret_cast<int32_t*>(take(static_cast<size_t>(P) * sizeof(int32_t)));
    float*            d_sorted_w   = reinterpret_cast<float*>(take(static_cast<size_t>(P) * sizeof(float)));
    uint8_t*          d_x_q_2t     = take(static_cast<size_t>(M) * w.H);
    uint4*            d_x_sf_2t    = reinterpret_cast<uint4*>(take(static_cast<size_t>(M) * (w.H >> 3)));
    float*            d_x_scale2   = reinterpret_cast<float*>(take(static_cast<size_t>(M) * sizeof(float)));
    uint8_t*          d_mid_q_hi   = take(static_cast<size_t>(P) * (w.I >> 1));
    uint8_t*          d_mid_q_lo   = take(static_cast<size_t>(P) * (w.I >> 1));
    uint2*            d_mid_sf_u2  = reinterpret_cast<uint2*>(take(static_cast<size_t>(P) * (w.I >> 3)));
    float*            d_acc_f32    = reinterpret_cast<float*>(take(static_cast<size_t>(M) * w.H * sizeof(float)));

    const size_t gate_sc_stride = w.gate_scale_exp_stride ? w.gate_scale_exp_stride
                                                          : (static_cast<size_t>(w.I) * (w.H >> 4));
    const size_t up_sc_stride   = w.up_scale_exp_stride   ? w.up_scale_exp_stride
                                                          : (static_cast<size_t>(w.I) * (w.H >> 4));
    const size_t down_sc_stride = w.down_scale_exp_stride ? w.down_scale_exp_stride
                                                          : (static_cast<size_t>(w.H) * (w.I >> 4));

    const bool     use_pdl      = cfg.enable_pdl && nv4::pdl_env_enabled();
    const bool     use_disc     = cfg.discard_l2 && nv4::l2_discard_env_enabled();
    const uint32_t use_hints    = nv4::h1_hints_env_enabled() ? 1u : 0u;
    const uint32_t x_disc_lines = (use_disc && ((reinterpret_cast<uintptr_t>(d_x_q_2t) & 127u) == 0u))
                                      ? static_cast<uint32_t>((static_cast<size_t>(M) * w.H) >> 7) : 0u;

    CUtensorMap tmW0{}, tmW1{}, tmW0_keep{}, tmW1_keep{}, tmWd{}, tmWd_keep{}, tmMh{}, tmMl{};
    auto& tma = nv4::detail::TmaRuntime::instance();
    const CUtensorMapL2promotion wgu_ev =
        (use_hints != 0u) ? CU_TENSOR_MAP_L2_PROMOTION_NONE : CU_TENSOR_MAP_L2_PROMOTION_L2_256B;
    const CUtensorMapL2promotion wd_ev =
        (use_hints != 0u) ? CU_TENSOR_MAP_L2_PROMOTION_NONE : CU_TENSOR_MAP_L2_PROMOTION_L2_128B;
    if (!tma.encode_2d_u8_64xB(tmW0,      w.w_gate,   w.E * w.I, w.H >> 1, 64u,  wgu_ev) ||
        !tma.encode_2d_u8_64xB(tmW1,      w.w_up,     w.E * w.I, w.H >> 1, 64u,  wgu_ev) ||
        !tma.encode_2d_u8_64xB(tmWd,      w.w_down,   w.E * w.H, w.I >> 1, 128u, wd_ev) ||
        !tma.encode_2d_u8_64xB(tmMh,      d_mid_q_hi, P,         w.I >> 1, 64u,  CU_TENSOR_MAP_L2_PROMOTION_L2_128B) ||
        !tma.encode_2d_u8_64xB(tmMl,      d_mid_q_lo, P,         w.I >> 1, 64u,  CU_TENSOR_MAP_L2_PROMOTION_L2_128B)) {
        return false;
    }
    tmW0_keep = tmW0;
    tmW1_keep = tmW1;
    tmWd_keep = tmWd;

    /* Stage 0+1: Co-Scheduled Build + 2-Term Quant-X (NO 64 MiB DRAM acc_zero write!). */
    const uint32_t bq_grid = 1u + ((M + 1u) >> 1);
    const uint32_t bq_pdl  = use_pdl ? 2u : 0u;
    cudaError_t err = cudaSuccess;
    if (use_bm128) {
        err = pdl_launch(k_qwen4_moe_build_and_quant_x_2term_e256<128u>, dim3(bq_grid), 256u, 0, stream, use_pdl,
                         d_topk_ids, d_topk_weights, d_tiles, d_num_tiles, d_sorted_tok, d_sorted_w,
                         P, top_k, w.E, eff_sort_desc,
                         d_X, d_x_q_2t, d_x_sf_2t, d_x_scale2, M, w.H, use_hints, bq_pdl);
    } else {
        err = pdl_launch(k_qwen4_moe_build_and_quant_x_2term_e256<64u>, dim3(bq_grid), 256u, 0, stream, use_pdl,
                         d_topk_ids, d_topk_weights, d_tiles, d_num_tiles, d_sorted_tok, d_sorted_w,
                         P, top_k, w.E, eff_sort_desc,
                         d_X, d_x_q_2t, d_x_sf_2t, d_x_scale2, M, w.H, use_hints, bq_pdl);
    }
    if (err != cudaSuccess) return false;

    /* Stage 2: Exact 2-Term Gate+Up+SwiGLU+MidQuant. */
    const float    mid_s2    = (cfg.mid_scale2 > 0.0f) ? cfg.mid_scale2 : 0.125f;
    const uint32_t gu_grid_x = (w.I + 63u) / 64u;
    if (use_gu_3s16w) {
        if (!nv4::detail::ensure_kernel_smem<k_qwen4_moe_gate_up_2term_3s_16w>(kQwen4MoeGu2t3s16wSmemBytes)) return false;
        err = pdl_launch(k_qwen4_moe_gate_up_2term_3s_16w, dim3(gu_grid_x, max_tiles), 256u, kQwen4MoeGu2t3s16wSmemBytes, stream, use_pdl,
                         tmW0, tmW1, d_x_q_2t, d_x_sf_2t, d_x_scale2,
                         w.w_gate_scale, w.w_up_scale, w.w_gate_sc, w.w_up_sc,
                         d_tiles, d_num_tiles, d_sorted_tok,
                         d_mid_q_hi, d_mid_q_lo, d_mid_sf_u2,
                         w.H, w.I, gate_sc_stride, up_sc_stride, mid_s2, x_disc_lines,
                         use_pdl ? 3u : 0u, use_hints);
    } else if (use_bm128) {
        nv4::SwiGluActivation act_fn{};
        constexpr auto k_gu = nv4::detail::k_moe_nvfp4_2term_gate_up_tma<
            128u, nv4::MoeGateUpLayout::Split, nv4::WeightScaleLayout::Swizzled128x4, nv4::SwiGluActivation, false>;
        if (!nv4::detail::ensure_kernel_smem<k_gu>(nv4::detail::kMoeGateUpSmemBytes)) return false;
        err = pdl_launch(k_gu, dim3(gu_grid_x, max_tiles), 256u, nv4::detail::kMoeGateUpSmemBytes, stream, use_pdl,
                         tmW0_keep, tmW1_keep, d_x_q_2t, d_x_sf_2t, d_x_scale2,
                         w.w_gate_scale, w.w_up_scale, w.w_gate_sc, w.w_up_sc,
                         d_tiles, d_num_tiles, d_sorted_tok,
                         d_mid_q_hi, d_mid_q_lo, d_mid_sf_u2,
                         w.H, w.I, gate_sc_stride, up_sc_stride, mid_s2, x_disc_lines, act_fn,
                         use_pdl ? 3u : 0u, use_hints, 0u, 0.0f);
    } else {
        nv4::SwiGluActivation act_fn{};
        constexpr auto k_gu = nv4::detail::k_moe_nvfp4_2term_gate_up_tma<
            64u, nv4::MoeGateUpLayout::Split, nv4::WeightScaleLayout::Swizzled128x4, nv4::SwiGluActivation, false>;
        if (!nv4::detail::ensure_kernel_smem<k_gu>(nv4::detail::kMoeGateUpSmemBytes)) return false;
        err = pdl_launch(k_gu, dim3(gu_grid_x, max_tiles), 256u, nv4::detail::kMoeGateUpSmemBytes, stream, use_pdl,
                         tmW0_keep, tmW1_keep, d_x_q_2t, d_x_sf_2t, d_x_scale2,
                         w.w_gate_scale, w.w_up_scale, w.w_gate_sc, w.w_up_sc,
                         d_tiles, d_num_tiles, d_sorted_tok,
                         d_mid_q_hi, d_mid_q_lo, d_mid_sf_u2,
                         w.H, w.I, gate_sc_stride, up_sc_stride, mid_s2, x_disc_lines, act_fn,
                         use_pdl ? 3u : 0u, use_hints, 0u, 0.0f);
    }
    if (err != cudaSuccess) return false;

    /* Stage 3: Exact 2-Term FP32 MoE Down over L2-hot bands (16 warps/SM!). */
    const uint32_t total_n256     = w.H >> 8;
    const size_t   full_f32_bytes = static_cast<size_t>(M) * static_cast<size_t>(w.H) * sizeof(float);
    const size_t   max_f32_band   = use_2t_b16 ? (16ull << 20) : (8ull << 20);
    uint32_t num_bands = 1u;
    while (num_bands < total_n256 && ((total_n256 % num_bands) != 0u || (full_f32_bytes / num_bands) > max_f32_band)) {
        num_bands <<= 1;
    }
    if ((total_n256 % num_bands) != 0u) num_bands = total_n256 / (hband_n_f32 >> 1);
    const uint32_t hband_n256    = total_n256 / num_bands;
    const uint32_t hband_n128_dn = hband_n256 << 1;
    const uint32_t band_cols     = hband_n256 << 8;
    const uint64_t band_elems    = static_cast<uint64_t>(M) * static_cast<uint64_t>(band_cols);
    const uint64_t band_bytes    = band_elems * sizeof(float);
    const uint64_t band_vec8     = band_bytes >> 5;
    const uint32_t z_grid        = static_cast<uint32_t>(std::min<uint64_t>(192ull, (band_vec8 + 255ull) / 256ull));
    const dim3     dn_grid_128(hband_n128_dn * max_tiles, 1u, 1u);

    if (!nv4::detail::ensure_kernel_smem<k_qwen4_moe_down_2term_band_tma_bn128_16w>(kQwen4MoeDown2tSmemBn128_16w)) return false;

    for (uint32_t b = 0u; b < num_bands; ++b) {
        float* const   band_ptr   = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(d_acc_f32) + static_cast<size_t>(b) * band_bytes);
        const bool     final_band = (b + 1u == num_bands);
        const bool     b_fwd      = use_2t_pp ? ((b & 1u) != 0u) : dn_fwd_tiles;
        const uint32_t z_pdl      = use_pdl ? 3u : 0u;
        const uint32_t d_pdl      = use_pdl ? ((!final_band || !cfg.skip_bf16_cast) ? 3u : 1u) : 0u;

        err = pdl_launch(k_qwen4_zero_f32_l2_hot, dim3(z_grid), 256u, 0, stream, use_pdl,
                         band_ptr, band_vec8, use_hints, z_pdl);
        if (err != cudaSuccess) return false;

        err = pdl_launch(k_qwen4_moe_down_2term_band_tma_bn128_16w, dn_grid_128, 256u, kQwen4MoeDown2tSmemBn128_16w, stream, use_pdl,
                         tmWd, tmWd_keep, tmMh, tmMl, reinterpret_cast<const uint4*>(d_mid_sf_u2),
                         w.w_down_scale, w.w_down_sc,
                         d_tiles, d_num_tiles, d_sorted_tok, d_sorted_w, band_ptr,
                         w.H, w.I, down_sc_stride, mid_s2, b, hband_n128_dn,
                         b_fwd, final_band, d_pdl, use_hints);
        if (err != cudaSuccess) return false;
    }

    out_acc_f32        = d_acc_f32;
    out_acc_hband_cols = (num_bands > 1u) ? band_cols : 0u;
    if (cfg.skip_bf16_cast) return true;

    const uint64_t total_out  = static_cast<uint64_t>(M) * static_cast<uint64_t>(w.H);
    const uint32_t cast_grid  = static_cast<uint32_t>(((total_out >> 2) + 255ull) / 256ull);
    const uint32_t hband_n128 = hband_n256 << 1;
    if (cfg.accumulate_out) {
        err = pdl_launch(nv4::detail::k_moe_f32_to_bf16_vec_hband<true>, dim3(cast_grid), 256u, 0, stream, use_pdl,
                         d_acc_f32, d_Y, total_out, use_disc, use_pdl ? 1u : 0u, M, w.H, hband_n128);
    } else {
        err = pdl_launch(nv4::detail::k_moe_f32_to_bf16_vec_hband<false>, dim3(cast_grid), 256u, 0, stream, use_pdl,
                         d_acc_f32, d_Y, total_out, use_disc, use_pdl ? 1u : 0u, M, w.H, hband_n128);
    }
    return err == cudaSuccess;
}

bool launch_nvfp4_moe_prefill_2term_qwen4_mode(
    const __nv_bfloat16* d_X,
    const int32_t*       d_topk_ids,
    const float*         d_topk_weights,
    const uint8_t*       d_w_gate,
    const uint8_t*       d_w_gate_scale,
    const float*         d_w_gate_sc,
    const uint8_t*       d_w_up,
    const uint8_t*       d_w_up_scale,
    const float*         d_w_up_sc,
    const uint8_t*       d_w_down,
    const uint8_t*       d_w_down_scale,
    const float*         d_w_down_sc,
    size_t               gate_scale_exp_stride,
    size_t               up_scale_exp_stride,
    size_t               down_scale_exp_stride,
    __nv_bfloat16*       d_Y_bf16,
    uint8_t*             d_scratch_base,
    size_t               scratch_bytes,
    uint32_t             M,
    uint32_t             top_k,
    uint32_t             E,
    uint32_t             H,
    uint32_t             I,
    cudaStream_t         stream,
    MoePrefillOptMode    opt_mode,
    bool                 sort_tiles_desc,
    bool                 skip_bf16_cast,
    float**              out_acc_f32,
    uint32_t             layer_idx)
{
    nv4::MoeNvfp4WeightsView wv{};
    wv.w_gate                = d_w_gate;
    wv.w_gate_scale          = d_w_gate_scale;
    wv.w_gate_sc             = d_w_gate_sc;
    wv.w_up                  = d_w_up;
    wv.w_up_scale            = d_w_up_scale;
    wv.w_up_sc               = d_w_up_sc;
    wv.w_down                = d_w_down;
    wv.w_down_scale          = d_w_down_scale;
    wv.w_down_sc             = d_w_down_sc;
    wv.gate_scale_exp_stride = gate_scale_exp_stride;
    wv.up_scale_exp_stride   = up_scale_exp_stride;
    wv.down_scale_exp_stride = down_scale_exp_stride;
    wv.E                     = E;
    wv.H                     = H;
    wv.I                     = I;

    nv4::MoePrefillScratch sc{};
    sc.base  = d_scratch_base;
    sc.bytes = scratch_bytes;

    float*   acc_f32_ptr      = nullptr;
    uint32_t acc_hband_cols   = 0u;
    bool     acc_is_f16       = false;
    float    acc_inv_prescale = 1.0f;

    const int      ot_mode  = moe_1term_mode_env();
    const uint32_t ot_min_t = moe_1term_min_t_env();
    const uint32_t ot_start = moe_1term_start_layer_env();
    const uint32_t ot_end   = moe_1term_end_layer_env();
    const bool force_1t = (opt_mode == MoePrefillOptMode::LEGACY_1T_BM128 ||
                           opt_mode == MoePrefillOptMode::OPT_1T_STREAM_PP);
    const bool force_2t = (opt_mode == MoePrefillOptMode::LEGACY_2T_CORE ||
                           opt_mode == MoePrefillOptMode::OPT_2T_BN128_16W ||
                           opt_mode == MoePrefillOptMode::OPT_2T_3S16W_B8);
    const bool use_1t   = force_1t || (!force_2t && (ot_mode > 0) && (M >= ot_min_t) &&
                                       (layer_idx != 0xFFFFFFFFu) && (layer_idx >= ot_start) && (layer_idx <= ot_end));

    nv4::MoeLaunchConfig cfg{};
    cfg.force_bm           = moe_down_bm_env();
    cfg.mid_scale2         = 0.125f;
    cfg.enable_pdl         = true;
    cfg.discard_l2         = true;
    cfg.accumulate_out     = false;
    cfg.sort_tiles_desc    = sort_tiles_desc;
    cfg.skip_bf16_cast     = skip_bf16_cast;
    cfg.out_acc_f32        = &acc_f32_ptr;
    cfg.out_acc_hband_cols = &acc_hband_cols;
    cfg.one_term_gate_up   = use_1t;
    cfg.one_term_down      = use_1t && (force_1t || ot_mode >= 2);
    cfg.down_bn256         = moe_down_bn256_env();

    bool ok = false;
    if (s33a_moe_opt_env() && cfg.one_term_gate_up && cfg.one_term_down && cfg.down_bn256) {
        ok = launch_qwen4_moe_prefill_1term_opt(
            d_X, d_topk_ids, d_topk_weights, wv, d_Y_bf16, sc, M, top_k, cfg, layer_idx, opt_mode,
            acc_f32_ptr, acc_hband_cols, acc_is_f16, acc_inv_prescale, stream);
    }
    if (!ok && !cfg.one_term_gate_up && !cfg.one_term_down && opt_mode != MoePrefillOptMode::LEGACY_2T_CORE && s33a_moe_opt_env()) {
        acc_is_f16       = false;
        acc_inv_prescale = 1.0f;
        ok = launch_qwen4_moe_prefill_2term_opt(
            d_X, d_topk_ids, d_topk_weights, wv, d_Y_bf16, sc, M, top_k, cfg, opt_mode,
            acc_f32_ptr, acc_hband_cols, stream);
    }
    if (!ok) {
        acc_is_f16       = false;
        acc_inv_prescale = 1.0f;
        ok = nv4::launch_nvfp4_moe_prefill_2term<
            nv4::MoeGateUpLayout::Split,
            nv4::WeightScaleLayout::Swizzled128x4,
            nv4::SwiGluActivation>(
            d_X, d_topk_ids, d_topk_weights, wv, d_Y_bf16, sc, M, top_k, cfg, stream) == cudaSuccess;
    }
    if (out_acc_f32 != nullptr) *out_acc_f32 = ok ? acc_f32_ptr : nullptr;
    if (ok && skip_bf16_cast && acc_f32_ptr != nullptr) {
        register_acc_f32_layout(acc_f32_ptr, M, acc_hband_cols, acc_is_f16, acc_inv_prescale);
    }
    return ok;
}

bool launch_nvfp4_moe_prefill_2term_qwen4(
    const __nv_bfloat16* d_X,
    const int32_t*       d_topk_ids,
    const float*         d_topk_weights,
    const uint8_t*       d_w_gate,
    const uint8_t*       d_w_gate_scale,
    const float*         d_w_gate_sc,
    const uint8_t*       d_w_up,
    const uint8_t*       d_w_up_scale,
    const float*         d_w_up_sc,
    const uint8_t*       d_w_down,
    const uint8_t*       d_w_down_scale,
    const float*         d_w_down_sc,
    size_t               gate_scale_exp_stride,
    size_t               up_scale_exp_stride,
    size_t               down_scale_exp_stride,
    __nv_bfloat16*       d_Y_bf16,
    uint8_t*             d_scratch_base,
    size_t               scratch_bytes,
    uint32_t             M,
    uint32_t             top_k,
    uint32_t             E,
    uint32_t             H,
    uint32_t             I,
    cudaStream_t         stream,
    bool                 sort_tiles_desc,
    bool                 skip_bf16_cast,
    float**              out_acc_f32,
    uint32_t             layer_idx)
{
    return launch_nvfp4_moe_prefill_2term_qwen4_mode(
        d_X, d_topk_ids, d_topk_weights,
        d_w_gate, d_w_gate_scale, d_w_gate_sc,
        d_w_up, d_w_up_scale, d_w_up_sc,
        d_w_down, d_w_down_scale, d_w_down_sc,
        gate_scale_exp_stride, up_scale_exp_stride, down_scale_exp_stride,
        d_Y_bf16, d_scratch_base, scratch_bytes, M, top_k, E, H, I, stream,
        MoePrefillOptMode::AUTO, sort_tiles_desc, skip_bf16_cast, out_acc_f32, layer_idx);
}

void launch_moe_bf16_reduce_hc_prefill(
    void*                R_buf,
    float*               d_xn,
    uint8_t*             d_x_fp8,
    float*               d_lt_x_scale,
    float*               d_inj,
    const void*          d_moe_out,
    const void*          d_sh_out,
    const float*         d_sh_gate_logit,
    const float*         next_hc_norm,
    const __nv_bfloat16* next_hc_inject_w,
    uint32_t             E,
    uint32_t             hc,
    uint32_t             T,
    uint32_t             Tp_hc,
    float                eps,
    bool                 fuse_next_hc,
    cudaStream_t         stream,
    int                  sh_mode,
    const float*         sh_w_scales,
    const float*         sh_x_scales,
    bool                 r_is_bf16,
    uint32_t             part_t0,
    bool                 moe_is_f32)
{
    (void)d_xn;
    uint32_t moe_M            = T;
    uint32_t moe_band_H       = 0u;
    bool     moe_is_f16       = false;
    float    moe_inv_prescale = 1.0f;
    if (moe_is_f32) {
        lookup_acc_f32_layout(d_moe_out, T, moe_M, moe_band_H, moe_is_f16, moe_inv_prescale);
    }
    const int moe_fmt = moe_is_f32 ? (moe_is_f16 ? 2 : 1) : 0;
    const bool moe_disc_l2 = nv4::l2_discard_env_enabled();
    if (fuse_next_hc) {
#define LAUNCH_MBF16_F(SM, RB, FMT) \
        k_moe_bf16_reduce_hc_norm_quant_inject_prefill<SM, RB, FMT><<<Tp_hc, 512u, 0, stream>>>( \
            R_buf, d_x_fp8, d_lt_x_scale, d_inj, d_moe_out, d_sh_out, d_sh_gate_logit, \
            next_hc_norm, next_hc_inject_w, T, Tp_hc, eps, sh_w_scales, sh_x_scales, part_t0, \
            moe_M, moe_band_H, moe_disc_l2, moe_inv_prescale)
#define DISPATCH_MBF16_F(FMT) do { \
        if (r_is_bf16) { \
            if (sh_mode == 1)      LAUNCH_MBF16_F(1, true, FMT); \
            else if (sh_mode == 2) LAUNCH_MBF16_F(2, true, FMT); \
            else                   LAUNCH_MBF16_F(0, true, FMT); \
        } else { \
            if (sh_mode == 1)      LAUNCH_MBF16_F(1, false, FMT); \
            else if (sh_mode == 2) LAUNCH_MBF16_F(2, false, FMT); \
            else                   LAUNCH_MBF16_F(0, false, FMT); \
        } \
    } while (0)
        if (moe_fmt == 2)      DISPATCH_MBF16_F(2);
        else if (moe_fmt == 1) DISPATCH_MBF16_F(1);
        else                   DISPATCH_MBF16_F(0);
#undef DISPATCH_MBF16_F
#undef LAUNCH_MBF16_F
    } else {
        /* Sprint 40A: Use zero-barrier 256-bit f32_vec8 for FP32 R (L0: 204.3 GB/s vs 182.9 GB/s legacy, -366 us/chunk!);
         * keep legacy L2-RMW path for BF16 R (L39: 202.2 GB/s vs 162.9 GB/s evict_first bypass!). */
        const bool vec_ok = !r_is_bf16 && s40a_simple_red_vec8_env() && (E == 2048u) && (hc == 4u) && (T > 0u) &&
                            ((reinterpret_cast<uintptr_t>(R_buf) & 31u) == 0u) &&
                            ((reinterpret_cast<uintptr_t>(d_moe_out) & 31u) == 0u) &&
                            ((reinterpret_cast<uintptr_t>(d_sh_out) & 31u) == 0u) &&
                            (moe_band_H == 0u || (moe_band_H & 7u) == 0u);
        if (vec_ok) {
#define LAUNCH_MBF16_S8_F32(SM, FMT) \
            k_moe_bf16_reduce_hc_simple_e2048_f32_vec8<SM, FMT><<<T, 256u, 0, stream>>>( \
                R_buf, d_moe_out, d_sh_out, d_sh_gate_logit, d_inj, \
                sh_w_scales, sh_x_scales, part_t0, \
                moe_M, moe_band_H, moe_disc_l2, moe_inv_prescale)
#define DISPATCH_MBF16_S8(FMT) do { \
            if (sh_mode == 1)      LAUNCH_MBF16_S8_F32(1, FMT); \
            else if (sh_mode == 2) LAUNCH_MBF16_S8_F32(2, FMT); \
            else                   LAUNCH_MBF16_S8_F32(0, FMT); \
        } while (0)
            if (moe_fmt == 2)      DISPATCH_MBF16_S8(2);
            else if (moe_fmt == 1) DISPATCH_MBF16_S8(1);
            else                   DISPATCH_MBF16_S8(0);
#undef DISPATCH_MBF16_S8
#undef LAUNCH_MBF16_S8_F32
            return;
        }
        const uint32_t E4 = E >> 2;
        const float inv_hc = 1.0f / static_cast<float>(hc);
#define LAUNCH_MBF16_S(SM, RB, FMT) \
        k_moe_bf16_reduce_hc_simple<SM, RB, FMT><<<dim3((E4 + 255u) / 256u, T), 256u, 0, stream>>>( \
            R_buf, d_moe_out, d_sh_out, d_sh_gate_logit, d_inj, \
            E, hc, inv_hc, sh_w_scales, sh_x_scales, part_t0, \
            moe_M, moe_band_H, moe_disc_l2, moe_inv_prescale)
#define DISPATCH_MBF16_S(FMT) do { \
        if (r_is_bf16) { \
            if (sh_mode == 1)      LAUNCH_MBF16_S(1, true, FMT); \
            else if (sh_mode == 2) LAUNCH_MBF16_S(2, true, FMT); \
            else                   LAUNCH_MBF16_S(0, true, FMT); \
        } else { \
            if (sh_mode == 1)      LAUNCH_MBF16_S(1, false, FMT); \
            else if (sh_mode == 2) LAUNCH_MBF16_S(2, false, FMT); \
            else                   LAUNCH_MBF16_S(0, false, FMT); \
        } \
    } while (0)
        if (moe_fmt == 2)      DISPATCH_MBF16_S(2);
        else if (moe_fmt == 1) DISPATCH_MBF16_S(1);
        else                   DISPATCH_MBF16_S(0);
#undef DISPATCH_MBF16_S
#undef LAUNCH_MBF16_S
    }
}

/* ============================================================================
 * 3. SM-Partitioned 2-Stream L2-Resident MoE -> Next-Attn HC Prefill Fusion
 *    (16 SMs HIGH-prio DRAM MoE-NQI || 32 SMs LOW-prio TC hc_down+hc_up+post)
 * ============================================================================ */

template <int MOE_FMT>
static __global__ void __launch_bounds__(512, 2) k_moe_hc_nqi_l2_fused_gs(
    __nv_bfloat16* __restrict__ R,
    uint8_t* __restrict__ x_fp8,
    float* __restrict__ x_scales,
    float* __restrict__ inj_buf,
    const void* __restrict__ moe_out,
    const __nv_bfloat16* __restrict__ sh_out,
    const float* __restrict__ sh_gate_logit,
    const float* __restrict__ next_gamma,
    const __nv_bfloat16* __restrict__ next_inj_w,
    uint32_t T,
    float eps,
    const float* __restrict__ sh_w_scales,
    const float* __restrict__ sh_x_scales,
    uint32_t part_t0,
    uint32_t moe_M,
    uint32_t moe_band_H,
    bool moe_disc_l2,
    float moe_inv_prescale = 1.0f)
{
    const uint32_t tid   = threadIdx.x;
    const uint32_t s     = tid >> 7;
    const uint32_t ltid  = tid & 127u;
    const uint32_t sw    = ltid >> 5;
    const uint32_t warp  = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t col16 = ltid * 16u;

    __shared__ float4 s_moe[4][129];
    __shared__ float  s_ss[4][4];
    __shared__ float  s_mx[16];
    __shared__ float  s_inj[4][16];

    const uint64_t ef_pol = l2_evict_first_policy();
    const uint64_t el_pol = moe_hc_l2_evict_last_policy();

    /* Hoist loop-invariant band addressing outside the token loop! */
    const bool     has_band = (moe_band_H > 0u);
    const uint32_t band_f4  = has_band ? (moe_band_H >> 2) : 512u;
    const uint32_t band_id  = has_band ? (((band_f4 & (band_f4 - 1u)) == 0u)
                                              ? (tid >> (static_cast<uint32_t>(__ffs(static_cast<int>(band_f4)) - 1)))
                                              : (tid / band_f4))
                                       : 0u;
    const uint32_t local_f4 = has_band ? (tid - band_id * band_f4) : tid;
    const uint64_t band_m_base = static_cast<uint64_t>(band_id) * static_cast<uint64_t>(moe_M);

    const uint32_t disc_lines = (MOE_FMT == 1) ? (moe_band_H >> 5) : (moe_band_H >> 6);
    const uint32_t disc_band  = (has_band && disc_lines > 0u)
                                    ? (((disc_lines & (disc_lines - 1u)) == 0u)
                                           ? (tid >> (static_cast<uint32_t>(__ffs(static_cast<int>(disc_lines)) - 1)))
                                           : (tid / disc_lines))
                                    : 0u;
    const uint32_t disc_line  = (has_band && disc_lines > 0u) ? (tid - disc_band * disc_lines) : tid;
    const uint64_t disc_m_base = static_cast<uint64_t>(disc_band) * static_cast<uint64_t>(moe_M);
    const uint64_t disc_row_b  = (MOE_FMT == 1) ? (static_cast<uint64_t>(moe_band_H) << 2)
                                                : (static_cast<uint64_t>(moe_band_H) << 1);

    for (uint32_t t = blockIdx.x; t < T; t += gridDim.x) {
        const uint64_t r_base = (static_cast<uint64_t>(t) * 4u + s) * 2048ull;
        uint4 p0, p1;
        ld_evict_first_256b_u8(R + r_base + col16, ef_pol, p0, p1);
        {
            const uint64_t m_tok = static_cast<uint64_t>(part_t0 + t);
            float m0, m1, m2, m3;
            if constexpr (MOE_FMT == 1) {
                (void)moe_inv_prescale;
                const uint64_t idx_f4 = has_band
                    ? ((band_m_base + m_tok) * static_cast<uint64_t>(band_f4) + static_cast<uint64_t>(local_f4))
                    : (m_tok * 512ull + tid);
                const uint4 mf = ld_evict_first_u4(reinterpret_cast<const uint4*>(moe_out) + idx_f4, ef_pol);
                m0 = __uint_as_float(mf.x);
                m1 = __uint_as_float(mf.y);
                m2 = __uint_as_float(mf.z);
                m3 = __uint_as_float(mf.w);
            } else if constexpr (MOE_FMT == 2) {
                const uint64_t idx_h4 = has_band
                    ? ((band_m_base + m_tok) * static_cast<uint64_t>(band_f4) + static_cast<uint64_t>(local_f4))
                    : (m_tok * 512ull + tid);
                const uint2 mh = ld_evict_first_u2(reinterpret_cast<const uint2*>(moe_out) + idx_h4, ef_pol);
                const float2 ha = __half22float2(*reinterpret_cast<const __half2*>(&mh.x));
                const float2 hb = __half22float2(*reinterpret_cast<const __half2*>(&mh.y));
                m0 = ha.x * moe_inv_prescale;
                m1 = ha.y * moe_inv_prescale;
                m2 = hb.x * moe_inv_prescale;
                m3 = hb.y * moe_inv_prescale;
            } else {
                (void)moe_inv_prescale;
                const uint2 mb = ld_evict_first_u2(reinterpret_cast<const uint2*>(moe_out) + m_tok * 512ull + tid, ef_pol);
                m0 = bf16x2_lo_f32(mb.x);
                m1 = bf16x2_hi_f32(mb.x);
                m2 = bf16x2_lo_f32(mb.y);
                m3 = bf16x2_hi_f32(mb.y);
            }
            const uint2 sb = ld_evict_first_u2(reinterpret_cast<const uint2*>(sh_out) + static_cast<uint64_t>(t) * 512ull + tid, ef_pol);
            const float sh_comb = moe_hc_fast_sigmoid_tanh(sh_gate_logit[t]) * (sh_x_scales ? sh_x_scales[t] : 1.0f);
            const float4 ws = sh_w_scales ? __ldg(reinterpret_cast<const float4*>(sh_w_scales) + tid) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
            s_moe[tid & 3u][tid >> 2] = make_float4(
                fmaf(sh_comb * ws.x, bf16x2_lo_f32(sb.x), m0),
                fmaf(sh_comb * ws.y, bf16x2_hi_f32(sb.x), m1),
                fmaf(sh_comb * ws.z, bf16x2_lo_f32(sb.y), m2),
                fmaf(sh_comb * ws.w, bf16x2_hi_f32(sb.y), m3));
        }
        const float w_inj = 2.0f * moe_hc_fast_sigmoid_tanh(inj_buf[static_cast<uint64_t>(t) * 4u + s] * 0.25f);
        __syncthreads();

        if (moe_disc_l2) {
            if constexpr (MOE_FMT == 1) {
                if (tid < 64u && (reinterpret_cast<uintptr_t>(moe_out) & 127u) == 0u) {
                    const uint64_t m_tok = static_cast<uint64_t>(part_t0 + t);
                    const uint64_t byte_off = has_band
                        ? ((disc_m_base + m_tok) * disc_row_b + static_cast<uint64_t>(disc_line) * 128ull)
                        : (m_tok * 8192ull + static_cast<uint64_t>(tid) * 128ull);
                    l2_discard_128b(reinterpret_cast<const uint8_t*>(moe_out) + byte_off);
                }
            } else if constexpr (MOE_FMT == 2) {
                if (tid < 32u && (reinterpret_cast<uintptr_t>(moe_out) & 127u) == 0u) {
                    const uint64_t m_tok = static_cast<uint64_t>(part_t0 + t);
                    const uint64_t byte_off = has_band
                        ? ((disc_m_base + m_tok) * disc_row_b + static_cast<uint64_t>(disc_line) * 128ull)
                        : (m_tok * 4096ull + static_cast<uint64_t>(tid) * 128ull);
                    l2_discard_128b(reinterpret_cast<const uint8_t*>(moe_out) + byte_off);
                }
            } else {
                if (tid < 32u && (reinterpret_cast<uintptr_t>(moe_out) & 127u) == 0u) {
                    l2_discard_128b(reinterpret_cast<const uint8_t*>(moe_out) + static_cast<uint64_t>(part_t0 + t) * 4096ull + static_cast<uint64_t>(tid) * 128ull);
                }
            }
            if (tid < 32u && (reinterpret_cast<uintptr_t>(sh_out) & 127u) == 0u) {
                l2_discard_128b(reinterpret_cast<const uint8_t*>(sh_out) + static_cast<uint64_t>(t) * 4096ull + static_cast<uint64_t>(tid) * 128ull);
            }
        }

        const float4 b0 = s_moe[0][ltid], b1 = s_moe[1][ltid], b2 = s_moe[2][ltid], b3 = s_moe[3][ltid];
        float4 v0 = make_float4(fmaf(w_inj, b0.x, bf16x2_lo_f32(p0.x)), fmaf(w_inj, b0.y, bf16x2_hi_f32(p0.x)),
                                fmaf(w_inj, b0.z, bf16x2_lo_f32(p0.y)), fmaf(w_inj, b0.w, bf16x2_hi_f32(p0.y)));
        float4 v1 = make_float4(fmaf(w_inj, b1.x, bf16x2_lo_f32(p0.z)), fmaf(w_inj, b1.y, bf16x2_hi_f32(p0.z)),
                                fmaf(w_inj, b1.z, bf16x2_lo_f32(p0.w)), fmaf(w_inj, b1.w, bf16x2_hi_f32(p0.w)));
        float4 v2 = make_float4(fmaf(w_inj, b2.x, bf16x2_lo_f32(p1.x)), fmaf(w_inj, b2.y, bf16x2_hi_f32(p1.x)),
                                fmaf(w_inj, b2.z, bf16x2_lo_f32(p1.y)), fmaf(w_inj, b2.w, bf16x2_hi_f32(p1.y)));
        float4 v3 = make_float4(fmaf(w_inj, b3.x, bf16x2_lo_f32(p1.z)), fmaf(w_inj, b3.y, bf16x2_hi_f32(p1.z)),
                                fmaf(w_inj, b3.z, bf16x2_lo_f32(p1.w)), fmaf(w_inj, b3.w, bf16x2_hi_f32(p1.w)));
        moe_hc_st_evict_first_256b_u8(R + r_base + col16, ef_pol, moe_hc_pack_bf16x8(v0, v1), moe_hc_pack_bf16x8(v2, v3));

        float ss = fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v0.z, v0.z, v0.w * v0.w)));
        ss = fmaf(v1.x, v1.x, fmaf(v1.y, v1.y, fmaf(v1.z, v1.z, fmaf(v1.w, v1.w, ss))));
        ss = fmaf(v2.x, v2.x, fmaf(v2.y, v2.y, fmaf(v2.z, v2.z, fmaf(v2.w, v2.w, ss))));
        ss = fmaf(v3.x, v3.x, fmaf(v3.y, v3.y, fmaf(v3.z, v3.z, fmaf(v3.w, v3.w, ss))));
        ss = warp_sum(ss);
        if (lane == 0u) s_ss[s][sw] = ss;
        __syncthreads();

        const float inv = rsqrtf((s_ss[s][0] + s_ss[s][1] + s_ss[s][2] + s_ss[s][3]) * (1.0f / 2048.0f) + eps);
        const float4* g4 = reinterpret_cast<const float4*>(next_gamma + static_cast<uint64_t>(s) * 2048ull + col16);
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

        if (next_inj_w != nullptr) {
            const uint32_t k16_base = s * 2048u + col16;
            const uint4* wp0 = reinterpret_cast<const uint4*>(next_inj_w + 0ull * 8192ull + k16_base);
            const uint4* wp1 = reinterpret_cast<const uint4*>(next_inj_w + 1ull * 8192ull + k16_base);
            const uint4* wp2 = reinterpret_cast<const uint4*>(next_inj_w + 2ull * 8192ull + k16_base);
            const uint4* wp3 = reinterpret_cast<const uint4*>(next_inj_w + 3ull * 8192ull + k16_base);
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

        if (next_inj_w != nullptr && tid < 4u) {
            float sum = 0.0f;
            #pragma unroll
            for (uint32_t w = 0u; w < 16u; ++w) sum += s_inj[tid][w];
            inj_buf[static_cast<uint64_t>(t) * 4u + tid] = sum;
        }
        float bmx = s_mx[lane & 15u];
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) bmx = fmaxf(bmx, __shfl_xor_sync(0xffffffffu, bmx, off));
        const float sc = bmx * (1.0f / 448.0f), safe_sc = (sc > 1e-30f) ? sc : 1.0f;
        if (tid == 0u) x_scales[t] = safe_sc;
        const float inv_s = fast_rcp_f32(safe_sc);
        moe_hc_st_evict_last_u4(reinterpret_cast<uint4*>(x_fp8 + static_cast<uint64_t>(t) * 8192ull) + (s * 128u + ltid), el_pol, make_uint4(
            dev_float4_to_e4m3x4_rn(make_float4(v0.x * inv_s, v0.y * inv_s, v0.z * inv_s, v0.w * inv_s)),
            dev_float4_to_e4m3x4_rn(make_float4(v1.x * inv_s, v1.y * inv_s, v1.z * inv_s, v1.w * inv_s)),
            dev_float4_to_e4m3x4_rn(make_float4(v2.x * inv_s, v2.y * inv_s, v2.z * inv_s, v2.w * inv_s)),
            dev_float4_to_e4m3x4_rn(make_float4(v3.x * inv_s, v3.y * inv_s, v3.z * inv_s, v3.w * inv_s))));
        if (t + gridDim.x < T) __syncthreads();
    }
}

/* S37A MoE-NQI v2 (double-buffered s_moe[2]/s_ss[2]/s_mx[2]/s_inj[2], 1x moe+sh read,
 * per-stream bar.sync for RMS, 256-bit inj_w loads, zero end-of-loop barrier, STACK:0 LOCAL:0). */
template <int MOE_FMT>
static __global__ void __launch_bounds__(512, 2) k_moe_hc_nqi_l2_fused_v2_gs(
    __nv_bfloat16* __restrict__ R,
    uint8_t* __restrict__ x_fp8,
    float* __restrict__ x_scales,
    float* __restrict__ inj_buf,
    const void* __restrict__ moe_out,
    const __nv_bfloat16* __restrict__ sh_out,
    const float* __restrict__ sh_gate_logit,
    const float* __restrict__ next_gamma,
    const __nv_bfloat16* __restrict__ next_inj_w,
    uint32_t T,
    float eps,
    const float* __restrict__ sh_w_scales,
    const float* __restrict__ sh_x_scales,
    uint32_t part_t0,
    uint32_t moe_M,
    uint32_t moe_band_H,
    bool moe_disc_l2,
    float moe_inv_prescale = 1.0f)
{
    const uint32_t tid   = threadIdx.x;
    const uint32_t s     = tid >> 7;
    const uint32_t ltid  = tid & 127u;
    const uint32_t sw    = ltid >> 5;
    const uint32_t warp  = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t col16 = ltid * 16u;

    __shared__ float4 s_moe[2][4][129];
    __shared__ float  s_ss[2][4][4];
    __shared__ float  s_mx[2][16];
    __shared__ float  s_inj[2][4][16];

    const uint64_t ef_pol = l2_evict_first_policy();
    const uint64_t el_pol = moe_hc_l2_evict_last_policy();
    const bool     mo_d128 = (((uintptr_t)moe_out & 127u) == 0u);
    const bool     sh_d128 = (((uintptr_t)sh_out & 127u) == 0u);

    const bool     has_band = (moe_band_H > 0u);
    const uint32_t band_f4  = has_band ? (moe_band_H >> 2) : 512u;
    const uint32_t band_id  = has_band ? (((band_f4 & (band_f4 - 1u)) == 0u)
                                              ? (tid >> (static_cast<uint32_t>(__ffs(static_cast<int>(band_f4)) - 1)))
                                              : (tid / band_f4))
                                       : 0u;
    const uint32_t local_f4 = has_band ? (tid - band_id * band_f4) : tid;
    const uint64_t band_m_base = static_cast<uint64_t>(band_id) * static_cast<uint64_t>(moe_M);

    const uint32_t disc_lines = (MOE_FMT == 1) ? (moe_band_H >> 5) : (moe_band_H >> 6);
    const uint32_t disc_band  = (has_band && disc_lines > 0u)
                                    ? (((disc_lines & (disc_lines - 1u)) == 0u)
                                           ? (tid >> (static_cast<uint32_t>(__ffs(static_cast<int>(disc_lines)) - 1)))
                                           : (tid / disc_lines))
                                    : 0u;
    const uint32_t disc_line  = (has_band && disc_lines > 0u) ? (tid - disc_band * disc_lines) : tid;
    const uint64_t disc_m_base = static_cast<uint64_t>(disc_band) * static_cast<uint64_t>(moe_M);
    const uint64_t disc_row_b  = (MOE_FMT == 1) ? (static_cast<uint64_t>(moe_band_H) << 2)
                                                : (static_cast<uint64_t>(moe_band_H) << 1);

    uint32_t buf = 0u;
    for (uint32_t t = blockIdx.x; t < T; t += gridDim.x) {
        const uint64_t r_base = (static_cast<uint64_t>(t) * 4u + s) * 2048ull;
        const uint64_t m_tok  = static_cast<uint64_t>(part_t0 + t);
        uint4 p0, p1;
        ld_evict_first_256b_u8(R + r_base + col16, ef_pol, p0, p1);
        {
            float m0, m1, m2, m3;
            if constexpr (MOE_FMT == 1) {
                (void)moe_inv_prescale;
                const uint64_t idx_f4 = has_band
                    ? ((band_m_base + m_tok) * static_cast<uint64_t>(band_f4) + static_cast<uint64_t>(local_f4))
                    : (m_tok * 512ull + tid);
                const uint4 mf = ld_evict_first_u4(reinterpret_cast<const uint4*>(moe_out) + idx_f4, ef_pol);
                m0 = __uint_as_float(mf.x); m1 = __uint_as_float(mf.y);
                m2 = __uint_as_float(mf.z); m3 = __uint_as_float(mf.w);
            } else if constexpr (MOE_FMT == 2) {
                const uint64_t idx_h4 = has_band
                    ? ((band_m_base + m_tok) * static_cast<uint64_t>(band_f4) + static_cast<uint64_t>(local_f4))
                    : (m_tok * 512ull + tid);
                const uint2 mh = ld_evict_first_u2(reinterpret_cast<const uint2*>(moe_out) + idx_h4, ef_pol);
                const float2 ha = __half22float2(*reinterpret_cast<const __half2*>(&mh.x));
                const float2 hb = __half22float2(*reinterpret_cast<const __half2*>(&mh.y));
                m0 = ha.x * moe_inv_prescale; m1 = ha.y * moe_inv_prescale;
                m2 = hb.x * moe_inv_prescale; m3 = hb.y * moe_inv_prescale;
            } else {
                (void)moe_inv_prescale;
                const uint2 mb = ld_evict_first_u2(reinterpret_cast<const uint2*>(moe_out) + m_tok * 512ull + tid, ef_pol);
                m0 = bf16x2_lo_f32(mb.x); m1 = bf16x2_hi_f32(mb.x);
                m2 = bf16x2_lo_f32(mb.y); m3 = bf16x2_hi_f32(mb.y);
            }
            const uint2 sb = ld_evict_first_u2(reinterpret_cast<const uint2*>(sh_out) + static_cast<uint64_t>(t) * 512ull + tid, ef_pol);
            const float sh_comb = moe_hc_fast_sigmoid_tanh(__ldg(sh_gate_logit + t)) * (sh_x_scales ? __ldg(sh_x_scales + t) : 1.0f);
            const float4 ws = sh_w_scales ? __ldg(reinterpret_cast<const float4*>(sh_w_scales) + tid) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
            s_moe[buf][tid & 3u][tid >> 2] = make_float4(
                fmaf(sh_comb * ws.x, bf16x2_lo_f32(sb.x), m0),
                fmaf(sh_comb * ws.y, bf16x2_hi_f32(sb.x), m1),
                fmaf(sh_comb * ws.z, bf16x2_lo_f32(sb.y), m2),
                fmaf(sh_comb * ws.w, bf16x2_hi_f32(sb.y), m3));
        }
        const float w_inj = 2.0f * moe_hc_fast_sigmoid_tanh(inj_buf[static_cast<uint64_t>(t) * 4u + s] * 0.25f);
        __syncthreads();

        if (moe_disc_l2) {
            if constexpr (MOE_FMT == 1) {
                if (tid < 64u && mo_d128) {
                    const uint64_t byte_off = has_band
                        ? ((disc_m_base + m_tok) * disc_row_b + static_cast<uint64_t>(disc_line) * 128ull)
                        : (m_tok * 8192ull + static_cast<uint64_t>(tid) * 128ull);
                    l2_discard_128b(reinterpret_cast<const uint8_t*>(moe_out) + byte_off);
                }
            } else if constexpr (MOE_FMT == 2) {
                if (tid < 32u && mo_d128) {
                    const uint64_t byte_off = has_band
                        ? ((disc_m_base + m_tok) * disc_row_b + static_cast<uint64_t>(disc_line) * 128ull)
                        : (m_tok * 4096ull + static_cast<uint64_t>(tid) * 128ull);
                    l2_discard_128b(reinterpret_cast<const uint8_t*>(moe_out) + byte_off);
                }
            } else {
                if (tid < 32u && mo_d128) {
                    l2_discard_128b(reinterpret_cast<const uint8_t*>(moe_out) + m_tok * 4096ull + static_cast<uint64_t>(tid) * 128ull);
                }
            }
            if (tid < 32u && sh_d128) {
                l2_discard_128b(reinterpret_cast<const uint8_t*>(sh_out) + static_cast<uint64_t>(t) * 4096ull + static_cast<uint64_t>(tid) * 128ull);
            }
        }

        const float4 b0 = s_moe[buf][0][ltid], b1 = s_moe[buf][1][ltid], b2 = s_moe[buf][2][ltid], b3 = s_moe[buf][3][ltid];
        float4 v0 = make_float4(fmaf(w_inj, b0.x, bf16x2_lo_f32(p0.x)), fmaf(w_inj, b0.y, bf16x2_hi_f32(p0.x)),
                                fmaf(w_inj, b0.z, bf16x2_lo_f32(p0.y)), fmaf(w_inj, b0.w, bf16x2_hi_f32(p0.y)));
        float4 v1 = make_float4(fmaf(w_inj, b1.x, bf16x2_lo_f32(p0.z)), fmaf(w_inj, b1.y, bf16x2_hi_f32(p0.z)),
                                fmaf(w_inj, b1.z, bf16x2_lo_f32(p0.w)), fmaf(w_inj, b1.w, bf16x2_hi_f32(p0.w)));
        float4 v2 = make_float4(fmaf(w_inj, b2.x, bf16x2_lo_f32(p1.x)), fmaf(w_inj, b2.y, bf16x2_hi_f32(p1.x)),
                                fmaf(w_inj, b2.z, bf16x2_lo_f32(p1.y)), fmaf(w_inj, b2.w, bf16x2_hi_f32(p1.y)));
        float4 v3 = make_float4(fmaf(w_inj, b3.x, bf16x2_lo_f32(p1.z)), fmaf(w_inj, b3.y, bf16x2_hi_f32(p1.z)),
                                fmaf(w_inj, b3.z, bf16x2_lo_f32(p1.w)), fmaf(w_inj, b3.w, bf16x2_hi_f32(p1.w)));
        moe_hc_st_evict_first_256b_u8(R + r_base + col16, ef_pol, moe_hc_pack_bf16x8(v0, v1), moe_hc_pack_bf16x8(v2, v3));

        float ss = fmaf(v0.x, v0.x, fmaf(v0.y, v0.y, fmaf(v0.z, v0.z, v0.w * v0.w)));
        ss = fmaf(v1.x, v1.x, fmaf(v1.y, v1.y, fmaf(v1.z, v1.z, fmaf(v1.w, v1.w, ss))));
        ss = fmaf(v2.x, v2.x, fmaf(v2.y, v2.y, fmaf(v2.z, v2.z, fmaf(v2.w, v2.w, ss))));
        ss = fmaf(v3.x, v3.x, fmaf(v3.y, v3.y, fmaf(v3.z, v3.z, fmaf(v3.w, v3.w, ss))));
        ss = warp_sum(ss);
        if (lane == 0u) s_ss[buf][s][sw] = ss;
        __syncthreads();

        const float inv = rsqrtf((s_ss[buf][s][0] + s_ss[buf][s][1] + s_ss[buf][s][2] + s_ss[buf][s][3]) * (1.0f / 2048.0f) + eps);
        const float4* g4 = reinterpret_cast<const float4*>(next_gamma + static_cast<uint64_t>(s) * 2048ull + col16);
        { const float4 g = __ldg(g4 + 0u); v0 = make_float4(v0.x * inv * g.x, v0.y * inv * g.y, v0.z * inv * g.z, v0.w * inv * g.w); }
        { const float4 g = __ldg(g4 + 1u); v1 = make_float4(v1.x * inv * g.x, v1.y * inv * g.y, v1.z * inv * g.z, v1.w * inv * g.w); }
        { const float4 g = __ldg(g4 + 2u); v2 = make_float4(v2.x * inv * g.x, v2.y * inv * g.y, v2.z * inv * g.z, v2.w * inv * g.w); }
        { const float4 g = __ldg(g4 + 3u); v3 = make_float4(v3.x * inv * g.x, v3.y * inv * g.y, v3.z * inv * g.z, v3.w * inv * g.w); }

        float mx = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v2.x), fabsf(v2.y)), fmaxf(fabsf(v2.z), fabsf(v2.w))));
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v3.x), fabsf(v3.y)), fmaxf(fabsf(v3.z), fabsf(v3.w))));
        mx = warp_max(mx);
        if (lane == 0u) s_mx[buf][warp] = mx;

        if (next_inj_w != nullptr) {
            const uint32_t k16_base = s * 2048u + col16;
            const uint4* wp0 = reinterpret_cast<const uint4*>(next_inj_w + 0ull * 8192ull + k16_base);
            const uint4* wp1 = reinterpret_cast<const uint4*>(next_inj_w + 1ull * 8192ull + k16_base);
            const uint4* wp2 = reinterpret_cast<const uint4*>(next_inj_w + 2ull * 8192ull + k16_base);
            const uint4* wp3 = reinterpret_cast<const uint4*>(next_inj_w + 3ull * 8192ull + k16_base);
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

        if (next_inj_w != nullptr && tid < 4u) {
            float sum = 0.0f;
            #pragma unroll
            for (uint32_t w = 0u; w < 16u; ++w) sum += s_inj[buf][tid][w];
            inj_buf[static_cast<uint64_t>(t) * 4u + tid] = sum;
        }
        float bmx = s_mx[buf][lane & 15u];
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) bmx = fmaxf(bmx, __shfl_xor_sync(0xffffffffu, bmx, off));
        const float sc = bmx * (1.0f / 448.0f), safe_sc = (sc > 1e-30f) ? sc : 1.0f;
        if (tid == 0u) x_scales[t] = safe_sc;
        const float inv_s = fast_rcp_f32(safe_sc);
        moe_hc_st_evict_last_u4(reinterpret_cast<uint4*>(x_fp8 + static_cast<uint64_t>(t) * 8192ull) + (s * 128u + ltid), el_pol, make_uint4(
            dev_float4_to_e4m3x4_rn(make_float4(v0.x * inv_s, v0.y * inv_s, v0.z * inv_s, v0.w * inv_s)),
            dev_float4_to_e4m3x4_rn(make_float4(v1.x * inv_s, v1.y * inv_s, v1.z * inv_s, v1.w * inv_s)),
            dev_float4_to_e4m3x4_rn(make_float4(v2.x * inv_s, v2.y * inv_s, v2.z * inv_s, v2.w * inv_s)),
            dev_float4_to_e4m3x4_rn(make_float4(v3.x * inv_s, v3.y * inv_s, v3.z * inv_s, v3.w * inv_s))));
        buf ^= 1u;
    }
}

struct MoeHcOverlapPool {
    std::mutex   mu;
    int          dev  = -1;
    cudaStream_t s_tc = nullptr;
    cudaEvent_t  ev_ready[2]{nullptr, nullptr};
    cudaEvent_t  ev_done[2]{nullptr, nullptr};

    bool ensure(int cur_dev) {
        if (dev == cur_dev && s_tc) return true;
        int low_p = 0, high_p = 0;
        if (cudaDeviceGetStreamPriorityRange(&low_p, &high_p) != cudaSuccess) return false;
        if (cudaStreamCreateWithPriority(&s_tc, cudaStreamNonBlocking, low_p) != cudaSuccess) return false;
        for (int b = 0; b < 2; ++b) {
            if (cudaEventCreateWithFlags(&ev_ready[b], cudaEventDisableTiming) != cudaSuccess) return false;
            if (cudaEventCreateWithFlags(&ev_done[b],  cudaEventDisableTiming) != cudaSuccess) return false;
        }
        dev = cur_dev;
        return true;
    }
};

static MoeHcOverlapPool& get_moe_hc_overlap_pool() {
    static MoeHcOverlapPool s_pool;
    return s_pool;
}

static inline size_t moe_hc_align256(size_t n) { return (n + 255ull) & ~255ull; }

static inline uint32_t moe_hc_dram_ctas_env() {
    static const uint32_t val = []() -> uint32_t {
        const char* v = std::getenv("SPARKLES_HC_DRAM_CTAS");
        if (!v || v[0] == '\0') return 32u;
        const unsigned long p = std::strtoul(v, nullptr, 10);
        return (p >= 8ul && p <= 128ul) ? (uint32_t)p : 32u;
    }();
    return val;
}

static inline uint32_t moe_hc_tc_ctas_env() {
    static const uint32_t val = []() -> uint32_t {
        const char* v = std::getenv("SPARKLES_HC_TC_CTAS");
        if (!v || v[0] == '\0') return 64u;
        const unsigned long p = std::strtoul(v, nullptr, 10);
        return (p >= 16ul && p <= 128ul) ? (uint32_t)p : 64u;
    }();
    return val;
}

static inline bool moe_hc_fused_graph_overlap_env() {
    static const bool val = []() -> bool {
        const char* v = std::getenv("SPARKLES_HC_FUSED_GRAPH_OVERLAP");
        if (!v || v[0] == '\0') return true;
        return std::strcmp(v, "0") != 0 && std::strcmp(v, "false") != 0 && std::strcmp(v, "off") != 0;
    }();
    return val;
}

static inline bool moe_hc_fused_single_stream_env() {
    static const bool val = []() -> bool {
        const char* v = std::getenv("SPARKLES_HC_FUSED_SINGLE_STREAM");
        if (!v || v[0] == '\0') return false;
        return std::strcmp(v, "1") == 0 || std::strcmp(v, "true") == 0 || std::strcmp(v, "on") == 0;
    }();
    return val;
}

static inline uint32_t moe_hc_fused_strip_t_env(uint32_t T, size_t scratch_bytes) {
    static const uint32_t env_val = []() -> uint32_t {
        const char* v = std::getenv("SPARKLES_HC_FUSED_STRIP_T");
        if (!v || v[0] == '\0') return 0u; /* 0 = auto */
        const unsigned long p = std::strtoul(v, nullptr, 10);
        if (p == 1024ul) return 1024u;
        if (p == 512ul)  return 512u;
        if (p == 256ul)  return 256u;
        return 0u;
    }();
    const bool single_s = moe_hc_fused_single_stream_env();
    uint32_t req = env_val ? env_val : ((T >= 1024u) ? 512u : 256u);
    if (req == 1024u) {
        const size_t need = single_s ? (hc_mix_l2_fused_scratch_bytes(1024u, 2u) >> 1)
                                     : hc_mix_l2_fused_scratch_bytes(1024u, 2u);
        if (scratch_bytes < need) req = 512u;
    }
    if (req == 512u && scratch_bytes < hc_mix_l2_fused_scratch_bytes(512u, 4u)) {
        req = 256u;
    }
    return req;
}

static inline bool moe_hc_shared_tc_buf_env() {
    static const bool val = []() -> bool {
        const char* v = std::getenv("SPARKLES_HC_SHARED_TC_BUF");
        if (!v || v[0] == '\0') return true; /* S38B/38E: single-buffer strictly-FIFO s_tc intermediates (-4..6 MiB L2 footprint) */
        return std::strcmp(v, "0") != 0 && std::strcmp(v, "false") != 0 && std::strcmp(v, "off") != 0;
    }();
    return val;
}

bool launch_moe_hc_mix_l2_fused_prefill(
    __nv_bfloat16*       R_bf16,
    float*               d_inj,
    const void*          d_moe_out,
    bool                 moe_is_f32,
    const __nv_bfloat16* d_sh_out_bf16,
    const float*         d_sh_gate_logit,
    const float*         sh_w_scales,
    const float*         sh_x_scales,
    const float*         next_hc_norm,
    const __nv_bfloat16* next_hc_inject_w,
    const uint8_t*       next_hc_down_w,
    const float*         next_hc_down_sc,
    const uint8_t*       next_hc_up_w,
    const float*         next_hc_up_sc,
    __nv_bfloat16*       dst_mixed_bf16,
    uint8_t*             dst_mixed_fp8,
    float*               dst_mixed_fp8_sc,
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
    if (!R_bf16 || !d_inj || !d_moe_out || !d_sh_out_bf16 || !d_sh_gate_logit ||
        !next_hc_norm || !next_hc_down_w || !next_hc_down_sc || !next_hc_up_w || !next_hc_up_sc || !d_scratch) {
        return false;
    }
    if (dst_mixed_fp8 != nullptr && dst_mixed_fp8_sc == nullptr) return false;
    if (!dst_mixed_bf16 && !dst_mixed_fp8) return false;
    const uint32_t strip_t  = moe_hc_fused_strip_t_env(T, scratch_bytes);
    const uint32_t split_k  = (strip_t >= 1024u) ? 2u : ((strip_t >= 512u) ? 4u : 8u);
    const bool     single_s = moe_hc_fused_single_stream_env();
    const size_t   need_sc  = single_s ? (hc_mix_l2_fused_scratch_bytes(strip_t, split_k) >> 1)
                                       : hc_mix_l2_fused_scratch_bytes(strip_t, split_k);
    if (scratch_bytes < need_sc) return false;
    if ((((uintptr_t)next_hc_down_w & 15u) != 0u) || (((uintptr_t)next_hc_up_w & 15u) != 0u)) return false;
    if (Tp < T) Tp = T;

    uint32_t moe_M = T, moe_band_H = 0u;
    bool     moe_is_f16 = false;
    float    moe_inv_prescale = 1.0f;
    if (moe_is_f32) {
        lookup_acc_f32_layout(d_moe_out, T, moe_M, moe_band_H, moe_is_f16, moe_inv_prescale);
    }
    const int  moe_fmt     = moe_is_f32 ? (moe_is_f16 ? 2 : 1) : 0;
    const bool moe_disc_l2 = nv4::l2_discard_env_enabled();

    uintptr_t cur = ((uintptr_t)d_scratch + 255ull) & ~255ull;
    auto alloc_buf = [&](size_t bytes) -> uint8_t* {
        uint8_t* p = reinterpret_cast<uint8_t*>(cur);
        cur += moe_hc_align256(bytes);
        return p;
    };
    const int n_bufs = single_s ? 1 : 2;
    const bool shared_tc = single_s || moe_hc_shared_tc_buf_env();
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

    const bool use_nqi_v2 = moe_hc_nqi_v2_env();
    auto launch_moe_nqi = [&](uint32_t grid, uint32_t t0, uint32_t cnt, uint32_t b, cudaStream_t s) {
        if (use_nqi_v2) {
            if (moe_fmt == 2) {
                k_moe_hc_nqi_l2_fused_v2_gs<2><<<grid, 512u, 0, s>>>(
                    R_bf16 + (uint64_t)t0 * 8192ull, x_fp8[b], x_sc[b], d_inj + (uint64_t)t0 * 4ull,
                    d_moe_out, d_sh_out_bf16 + (uint64_t)t0 * 2048ull, d_sh_gate_logit + t0,
                    next_hc_norm, next_hc_inject_w, cnt, eps,
                    sh_w_scales, sh_x_scales ? (sh_x_scales + t0) : nullptr,
                    t0, moe_M, moe_band_H, moe_disc_l2, moe_inv_prescale);
            } else if (moe_fmt == 1) {
                k_moe_hc_nqi_l2_fused_v2_gs<1><<<grid, 512u, 0, s>>>(
                    R_bf16 + (uint64_t)t0 * 8192ull, x_fp8[b], x_sc[b], d_inj + (uint64_t)t0 * 4ull,
                    d_moe_out, d_sh_out_bf16 + (uint64_t)t0 * 2048ull, d_sh_gate_logit + t0,
                    next_hc_norm, next_hc_inject_w, cnt, eps,
                    sh_w_scales, sh_x_scales ? (sh_x_scales + t0) : nullptr,
                    t0, moe_M, moe_band_H, moe_disc_l2, 1.0f);
            } else {
                k_moe_hc_nqi_l2_fused_v2_gs<0><<<grid, 512u, 0, s>>>(
                    R_bf16 + (uint64_t)t0 * 8192ull, x_fp8[b], x_sc[b], d_inj + (uint64_t)t0 * 4ull,
                    d_moe_out, d_sh_out_bf16 + (uint64_t)t0 * 2048ull, d_sh_gate_logit + t0,
                    next_hc_norm, next_hc_inject_w, cnt, eps,
                    sh_w_scales, sh_x_scales ? (sh_x_scales + t0) : nullptr,
                    t0, moe_M, moe_band_H, moe_disc_l2, 1.0f);
            }
            return;
        }
        if (moe_fmt == 2) {
            k_moe_hc_nqi_l2_fused_gs<2><<<grid, 512u, 0, s>>>(
                R_bf16 + (uint64_t)t0 * 8192ull, x_fp8[b], x_sc[b], d_inj + (uint64_t)t0 * 4ull,
                d_moe_out, d_sh_out_bf16 + (uint64_t)t0 * 2048ull, d_sh_gate_logit + t0,
                next_hc_norm, next_hc_inject_w, cnt, eps,
                sh_w_scales, sh_x_scales ? (sh_x_scales + t0) : nullptr,
                t0, moe_M, moe_band_H, moe_disc_l2, moe_inv_prescale);
        } else if (moe_fmt == 1) {
            k_moe_hc_nqi_l2_fused_gs<1><<<grid, 512u, 0, s>>>(
                R_bf16 + (uint64_t)t0 * 8192ull, x_fp8[b], x_sc[b], d_inj + (uint64_t)t0 * 4ull,
                d_moe_out, d_sh_out_bf16 + (uint64_t)t0 * 2048ull, d_sh_gate_logit + t0,
                next_hc_norm, next_hc_inject_w, cnt, eps,
                sh_w_scales, sh_x_scales ? (sh_x_scales + t0) : nullptr,
                t0, moe_M, moe_band_H, moe_disc_l2, 1.0f);
        } else {
            k_moe_hc_nqi_l2_fused_gs<0><<<grid, 512u, 0, s>>>(
                R_bf16 + (uint64_t)t0 * 8192ull, x_fp8[b], x_sc[b], d_inj + (uint64_t)t0 * 4ull,
                d_moe_out, d_sh_out_bf16 + (uint64_t)t0 * 2048ull, d_sh_gate_logit + t0,
                next_hc_norm, next_hc_inject_w, cnt, eps,
                sh_w_scales, sh_x_scales ? (sh_x_scales + t0) : nullptr,
                t0, moe_M, moe_band_H, moe_disc_l2, 1.0f);
        }
    };

    const uint32_t n_strips = (T + strip_t - 1u) / strip_t;
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    const bool capturing = (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess) &&
                           (cap_status != cudaStreamCaptureStatusNone);
    const bool allow_graph_overlap = moe_hc_fused_graph_overlap_env();

    if (n_strips <= 1u || single_s || (capturing && !allow_graph_overlap)) {
        for (uint32_t si = 0u; si < n_strips; ++si) {
            const uint32_t idx = n_strips - 1u - si;
            const uint32_t t0  = idx * strip_t;
            const uint32_t cnt = std::min(strip_t, T - t0);
            const uint32_t cnt_tp = (idx == n_strips - 1u) ? (Tp - t0) : cnt;
            launch_moe_nqi(cnt, t0, cnt, 0u, stream);
            if (!launch_hc_down_act_quant_prefill_fp8_tc(
                    lo_fp8[0], lo_sc[0], part[0], x_fp8[0], x_sc[0],
                    next_hc_down_w, next_hc_down_sc, cnt, 8192u, 256u, 4u, stream, split_k, 0u, 0u)) {
                return false;
            }
            if (!launch_hc_up_post_prefill_fp8_tc_gs(
                    lo_fp8[0], lo_sc[0], next_hc_up_w, next_hc_up_sc, x_fp8[0], x_sc[0],
                    dst_mixed_bf16 ? (dst_mixed_bf16 + (uint64_t)t0 * 2048ull) : nullptr,
                    dst_mixed_fp8  ? (dst_mixed_fp8  + (uint64_t)t0 * 2048ull) : nullptr,
                    dst_mixed_fp8_sc ? (dst_mixed_fp8_sc + t0) : nullptr,
                    nullptr, nullptr, tmp_bf[0], cnt, cnt_tp, 2048u, 256u, 4u, stream, 0u, 0u, true, true)) {
                return false;
            }
        }
        return cudaGetLastError() == cudaSuccess;
    }

    int cur_dev = 0;
    if (cudaGetDevice(&cur_dev) != cudaSuccess) return false;
    MoeHcOverlapPool& pool = get_moe_hc_overlap_pool();
    std::lock_guard<std::mutex> lk(pool.mu);
    {
        cudaStreamCaptureMode cap_mode = cudaStreamCaptureModeRelaxed;
        const bool swapped = capturing && (cudaThreadExchangeStreamCaptureMode(&cap_mode) == cudaSuccess);
        const bool ensured = pool.ensure(cur_dev);
        if (swapped) cudaThreadExchangeStreamCaptureMode(&cap_mode);
        if (!ensured) return false;
    }

    const uint32_t dram_ctas = moe_hc_dram_ctas_env();
    const uint32_t tc_ctas   = moe_hc_tc_ctas_env();
    const uint32_t post_ctas = tc_ctas * 2u;

    /* Run DRAM MoE-NQI directly on caller's `stream` (16 SMs, zero entry handoff!) overlapped with
     * LOW-priority helper `pool.s_tc` (32 SMs TC). Captures as a native 2-lane fork-join DAG in CUDA Graphs! */
    for (uint32_t si = 0u; si < n_strips; ++si) {
        const uint32_t b   = si & 1u;
        const uint32_t idx = n_strips - 1u - si;
        const uint32_t t0  = idx * strip_t;
        const uint32_t cnt = std::min(strip_t, T - t0);
        const uint32_t cnt_tp = (idx == n_strips - 1u) ? (Tp - t0) : cnt;

        if (si >= 2u) {
            if (cudaStreamWaitEvent(stream, pool.ev_done[b], 0) != cudaSuccess) return false;
        }
        launch_moe_nqi(std::min(dram_ctas, cnt), t0, cnt, b, stream);
        if (cudaEventRecord(pool.ev_ready[b], stream) != cudaSuccess) return false;

        if (cudaStreamWaitEvent(pool.s_tc, pool.ev_ready[b], 0) != cudaSuccess) return false;
        if (!launch_hc_down_act_quant_prefill_fp8_tc(
                lo_fp8[b], lo_sc[b], part[b], x_fp8[b], x_sc[b],
                next_hc_down_w, next_hc_down_sc, cnt, 8192u, 256u, 4u, pool.s_tc,
                split_k, tc_ctas, post_ctas)) {
            return false;
        }
        if (!launch_hc_up_post_prefill_fp8_tc_gs(
                lo_fp8[b], lo_sc[b], next_hc_up_w, next_hc_up_sc, x_fp8[b], x_sc[b],
                dst_mixed_bf16 ? (dst_mixed_bf16 + (uint64_t)t0 * 2048ull) : nullptr,
                dst_mixed_fp8  ? (dst_mixed_fp8  + (uint64_t)t0 * 2048ull) : nullptr,
                dst_mixed_fp8_sc ? (dst_mixed_fp8_sc + t0) : nullptr,
                nullptr, nullptr, tmp_bf[b], cnt, cnt_tp, 2048u, 256u, 4u, pool.s_tc,
                tc_ctas, post_ctas, true, true)) {
            return false;
        }
        if (cudaEventRecord(pool.ev_done[b], pool.s_tc) != cudaSuccess) return false;
    }

    if (cudaStreamWaitEvent(stream, pool.ev_done[(n_strips - 1u) & 1u], 0) != cudaSuccess) return false;
    return cudaGetLastError() == cudaSuccess;
}

/* ============================================================================
 * Sprint 39B: Compressed Block-16 Adaptive INT8/E3M4 (and optional Block-32 INT8)
 * MoE -> Next-Attn HC L2-Resident Prefill Fusion (-43.75% / -46.88% R DRAM!)
 * ============================================================================ */

static __device__ __forceinline__ uint16_t moe_hc_ld_evict_first_u16(const void* ptr, uint64_t pol) {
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

static __device__ __forceinline__ void moe_hc_st_evict_first_u16(void* ptr, uint64_t pol, uint16_t v) {
#if SPARKLES_HAS_L2_CACHE_HINT
    asm volatile("st.global.L1::no_allocate.L2::cache_hint.b16 [%0], %1, %2;"
                 :: "l"(ptr), "h"(v), "l"(pol) : "memory");
#else
    (void)pol;
    *reinterpret_cast<uint16_t*>(ptr) = v;
#endif
}

static __device__ __forceinline__ float4 moe_hc_ri8_unpack_i8x4_fma(
    uint32_t w, float sc, float w_inj, float4 b)
{
    const uint32_t u = w ^ 0x80808080u;
    uint32_t f0, f1, f2, f3;
    asm("prmt.b32 %0, %1, 0x4b000000, 0x7650;" : "=r"(f0) : "r"(u));
    asm("prmt.b32 %0, %1, 0x4b000000, 0x7651;" : "=r"(f1) : "r"(u));
    asm("prmt.b32 %0, %1, 0x4b000000, 0x7652;" : "=r"(f2) : "r"(u));
    asm("prmt.b32 %0, %1, 0x4b000000, 0x7653;" : "=r"(f3) : "r"(u));
    return make_float4(
        fmaf(w_inj, b.x, (__uint_as_float(f0) - 8388736.0f) * sc),
        fmaf(w_inj, b.y, (__uint_as_float(f1) - 8388736.0f) * sc),
        fmaf(w_inj, b.z, (__uint_as_float(f2) - 8388736.0f) * sc),
        fmaf(w_inj, b.w, (__uint_as_float(f3) - 8388736.0f) * sc));
}

static __device__ __forceinline__ uint32_t moe_hc_ri8_pack_i8x4(float4 v, float inv_sc) {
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

static __device__ __forceinline__ float moe_hc_ri8_e3m4_to_f32(uint32_t b) {
    const uint32_t sign   = (b & 0x80u) << 24;
    const uint32_t em     = b & 0x7fu;
    const bool     is_sub = (em < 16u);
    const uint32_t u      = (em << 19) + (is_sub ? 0x3c800000u : 0x3c000000u);
    const float    f_abs  = __uint_as_float(u) - (is_sub ? 0.015625f : 0.0f);
    return __uint_as_float(__float_as_uint(f_abs) | sign);
}

static __device__ __forceinline__ uint32_t moe_hc_ri8_f32_to_e3m4(float x) {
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

static __device__ __forceinline__ float4 moe_hc_ri8_unpack_e3m4x4_fma(
    uint32_t w, float sc, float w_inj, float4 b)
{
    return make_float4(
        fmaf(w_inj, b.x, moe_hc_ri8_e3m4_to_f32(w & 0xffu) * sc),
        fmaf(w_inj, b.y, moe_hc_ri8_e3m4_to_f32((w >> 8) & 0xffu) * sc),
        fmaf(w_inj, b.z, moe_hc_ri8_e3m4_to_f32((w >> 16) & 0xffu) * sc),
        fmaf(w_inj, b.w, moe_hc_ri8_e3m4_to_f32(w >> 24) * sc));
}

static __device__ __forceinline__ uint32_t moe_hc_ri8_pack_e3m4x4(float4 v, float inv_sc) {
    return moe_hc_ri8_f32_to_e3m4(v.x * inv_sc) |
          (moe_hc_ri8_f32_to_e3m4(v.y * inv_sc) << 8) |
          (moe_hc_ri8_f32_to_e3m4(v.z * inv_sc) << 16) |
          (moe_hc_ri8_f32_to_e3m4(v.w * inv_sc) << 24);
}

static inline bool moe_hc_ri8_adapt_env() {
    static const bool val = []() -> bool {
        const char* v = std::getenv("SPARKLES_HC_RI8_ADAPT");
        if (!v || v[0] == '\0') return false; /* default OFF: pure INT8 Block-32 (L4..L36: 10/10 <=0.6196, fastest) */
        return std::strcmp(v, "1") == 0 || std::strcmp(v, "true") == 0 || std::strcmp(v, "on") == 0;
    }();
    return val;
}

static inline bool moe_hc_ri8_blk32_env() {
    static const bool val = []() -> bool {
        const char* v = std::getenv("SPARKLES_HC_RI8_BLK32");
        if (!v || v[0] == '\0') return true; /* default ON: Block-32 INT8 (1.0625 B/e, -46.9% R DRAM traffic) */
        return std::strcmp(v, "0") != 0 && std::strcmp(v, "false") != 0 && std::strcmp(v, "off") != 0;
    }();
    return val;
}

static inline uint32_t moe_hc_ri8_dram_ctas_env() {
    static const uint32_t val = []() -> uint32_t {
        const char* v = std::getenv("SPARKLES_HC_RI8_DRAM_CTAS");
        if (!v || v[0] == '\0') return 36u; /* S41B/41E mirror: 36/48 SMs (75%) on NQI -> 12 dedicated SMs for 2-CTA/SM TC bursts */
        const unsigned long p = std::strtoul(v, nullptr, 10);
        return (p >= 8ul && p <= 128ul) ? (uint32_t)p : 36u;
    }();
    return val;
}

static inline uint32_t moe_hc_ri8_tc_ctas_env() {
    static const uint32_t val = []() -> uint32_t {
        const char* v = std::getenv("SPARKLES_HC_RI8_TC_CTAS");
        if (!v || v[0] == '\0') return 96u; /* S41B/41E mirror: 96 CTAs (2x48 SMs) dynamically load-balances hc_up tiles */
        const unsigned long p = std::strtoul(v, nullptr, 10);
        return (p >= 16ul && p <= 128ul) ? (uint32_t)p : 96u;
    }();
    return val;
}

static inline uint32_t moe_hc_ri8_post_ctas_env(uint32_t tc_ctas) {
    static const uint32_t cap = []() -> uint32_t {
        const char* v = std::getenv("SPARKLES_HC_RI8_POST_CTAS");
        if (!v || v[0] == '\0') return 0u;
        const unsigned long p = std::strtoul(v, nullptr, 10);
        return (p >= 16ul && p <= 512ul) ? (uint32_t)p : 0u;
    }();
    return cap ? cap : (tc_ctas * 2u);
}

static inline bool moe_hc_ri8_boundary_uncap_env() {
    static const bool val = []() -> bool {
        const char* v = std::getenv("SPARKLES_HC_BOUNDARY_UNCAP");
        if (!v || v[0] == '\0') return true;
        return std::strcmp(v, "0") != 0 && std::strcmp(v, "false") != 0 && std::strcmp(v, "off") != 0;
    }();
    return val;
}

static inline uint32_t moe_hc_ri8_strip_t_env(uint32_t T, size_t scratch_bytes) {
    static const uint32_t env_val = []() -> uint32_t {
        const char* v = std::getenv("SPARKLES_HC_RI8_STRIP_T");
        if (!v || v[0] == '\0') return 0u;
        const unsigned long p = std::strtoul(v, nullptr, 10);
        if (p == 1024ul) return 1024u;
        if (p == 512ul)  return 512u;
        if (p == 256ul)  return 256u;
        return 0u;
    }();
    const bool single_s = moe_hc_fused_single_stream_env();
    uint32_t req = env_val ? env_val : ((T >= 1024u) ? 512u : 256u);
    if (req == 1024u) {
        const size_t need = single_s ? (hc_mix_l2_fused_scratch_bytes(1024u, 2u) >> 1)
                                     : hc_mix_l2_fused_scratch_bytes(1024u, 2u);
        if (scratch_bytes < need) req = 512u;
    }
    if (req == 512u && scratch_bytes < hc_mix_l2_fused_scratch_bytes(512u, 4u)) {
        req = 256u;
    }
    return req;
}

template <int MOE_FMT, bool ADAPT, bool BLK32>
static __global__ void __launch_bounds__(512, 2) k_moe_hc_nqi_l2_fused_v2_r_i8_gs(
    int8_t* __restrict__ R_q,
    __half* __restrict__ R_sc,
    uint8_t* __restrict__ x_fp8,
    float* __restrict__ x_scales,
    float* __restrict__ inj_buf,
    const void* __restrict__ moe_out,
    const __nv_bfloat16* __restrict__ sh_out,
    const float* __restrict__ sh_gate_logit,
    const float* __restrict__ next_gamma,
    const __nv_bfloat16* __restrict__ next_inj_w,
    uint32_t T,
    float eps,
    const float* __restrict__ sh_w_scales,
    const float* __restrict__ sh_x_scales,
    uint32_t part_t0,
    uint32_t moe_M,
    uint32_t moe_band_H,
    bool moe_disc_l2,
    float moe_inv_prescale = 1.0f)
{
    const uint32_t tid   = threadIdx.x;
    const uint32_t s     = tid >> 7;
    const uint32_t ltid  = tid & 127u;
    const uint32_t sw    = ltid >> 5;
    const uint32_t warp  = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t col16 = ltid * 16u;

    __shared__ float4 s_moe[2][4][129];
    __shared__ float  s_ss[2][4][4];
    __shared__ float  s_mx[2][16];
    __shared__ float  s_inj[2][4][16];

    const uint64_t ef_pol = l2_evict_first_policy();
    const bool     mo_d128 = (((uintptr_t)moe_out & 127u) == 0u);
    const bool     sh_d128 = (((uintptr_t)sh_out & 127u) == 0u);

    const bool     has_band = (moe_band_H > 0u);
    const uint32_t band_f4  = has_band ? (moe_band_H >> 2) : 512u;
    const uint32_t band_id  = has_band ? (((band_f4 & (band_f4 - 1u)) == 0u)
                                              ? (tid >> (static_cast<uint32_t>(__ffs(static_cast<int>(band_f4)) - 1)))
                                              : (tid / band_f4))
                                       : 0u;
    const uint32_t local_f4 = has_band ? (tid - band_id * band_f4) : tid;
    const uint64_t band_m_base = static_cast<uint64_t>(band_id) * static_cast<uint64_t>(moe_M);

    const uint32_t disc_lines = (MOE_FMT == 1) ? (moe_band_H >> 5) : (moe_band_H >> 6);
    const uint32_t disc_band  = (has_band && disc_lines > 0u)
                                    ? (((disc_lines & (disc_lines - 1u)) == 0u)
                                           ? (tid >> (static_cast<uint32_t>(__ffs(static_cast<int>(disc_lines)) - 1)))
                                           : (tid / disc_lines))
                                    : 0u;
    const uint32_t disc_line  = (has_band && disc_lines > 0u) ? (tid - disc_band * disc_lines) : tid;
    const uint64_t disc_m_base = static_cast<uint64_t>(disc_band) * static_cast<uint64_t>(moe_M);
    const uint64_t disc_row_b  = (MOE_FMT == 1) ? (static_cast<uint64_t>(moe_band_H) << 2)
                                                : (static_cast<uint64_t>(moe_band_H) << 1);

    uint32_t buf = 0u;
    for (uint32_t t = blockIdx.x; t < T; t += gridDim.x) {
        const uint64_t r_base = (static_cast<uint64_t>(t) * 4u + s) * 2048ull;
        const uint64_t m_tok  = static_cast<uint64_t>(part_t0 + t);
        const uint4 rq = ld_evict_first_u4(R_q + r_base + col16, ef_pol);
        uint16_t sc_bits;
        if constexpr (BLK32) {
            uint32_t tmp = 0u;
            if ((ltid & 1u) == 0u) {
                tmp = static_cast<uint32_t>(moe_hc_ld_evict_first_u16(
                    R_sc + (static_cast<uint64_t>(t) * 4u + s) * 64ull + (ltid >> 1), ef_pol));
            }
            sc_bits = static_cast<uint16_t>(__shfl_sync(0xffffffffu, tmp, lane & ~1u));
        } else {
            sc_bits = moe_hc_ld_evict_first_u16(
                R_sc + (static_cast<uint64_t>(t) * 4u + s) * 128ull + ltid, ef_pol);
        }

        {
            float m0, m1, m2, m3;
            if constexpr (MOE_FMT == 1) {
                (void)moe_inv_prescale;
                const uint64_t idx_f4 = has_band
                    ? ((band_m_base + m_tok) * static_cast<uint64_t>(band_f4) + static_cast<uint64_t>(local_f4))
                    : (m_tok * 512ull + tid);
                const uint4 mf = ld_evict_first_u4(reinterpret_cast<const uint4*>(moe_out) + idx_f4, ef_pol);
                m0 = __uint_as_float(mf.x); m1 = __uint_as_float(mf.y);
                m2 = __uint_as_float(mf.z); m3 = __uint_as_float(mf.w);
            } else if constexpr (MOE_FMT == 2) {
                const uint64_t idx_h4 = has_band
                    ? ((band_m_base + m_tok) * static_cast<uint64_t>(band_f4) + static_cast<uint64_t>(local_f4))
                    : (m_tok * 512ull + tid);
                const uint2 mh = ld_evict_first_u2(reinterpret_cast<const uint2*>(moe_out) + idx_h4, ef_pol);
                const float2 ha = __half22float2(*reinterpret_cast<const __half2*>(&mh.x));
                const float2 hb = __half22float2(*reinterpret_cast<const __half2*>(&mh.y));
                m0 = ha.x * moe_inv_prescale; m1 = ha.y * moe_inv_prescale;
                m2 = hb.x * moe_inv_prescale; m3 = hb.y * moe_inv_prescale;
            } else {
                (void)moe_inv_prescale;
                const uint2 mb = ld_evict_first_u2(reinterpret_cast<const uint2*>(moe_out) + m_tok * 512ull + tid, ef_pol);
                m0 = bf16x2_lo_f32(mb.x); m1 = bf16x2_hi_f32(mb.x);
                m2 = bf16x2_lo_f32(mb.y); m3 = bf16x2_hi_f32(mb.y);
            }
            const uint2 sb = ld_evict_first_u2(reinterpret_cast<const uint2*>(sh_out) + static_cast<uint64_t>(t) * 512ull + tid, ef_pol);
            const float sh_comb = moe_hc_fast_sigmoid_tanh(__ldg(sh_gate_logit + t)) * (sh_x_scales ? __ldg(sh_x_scales + t) : 1.0f);
            const float4 ws = sh_w_scales ? __ldg(reinterpret_cast<const float4*>(sh_w_scales) + tid) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
            s_moe[buf][tid & 3u][tid >> 2] = make_float4(
                fmaf(sh_comb * ws.x, bf16x2_lo_f32(sb.x), m0),
                fmaf(sh_comb * ws.y, bf16x2_hi_f32(sb.x), m1),
                fmaf(sh_comb * ws.z, bf16x2_lo_f32(sb.y), m2),
                fmaf(sh_comb * ws.w, bf16x2_hi_f32(sb.y), m3));
        }
        const float w_inj = 2.0f * moe_hc_fast_sigmoid_tanh(inj_buf[static_cast<uint64_t>(t) * 4u + s] * 0.25f);
        __syncthreads();

        if (moe_disc_l2) {
            if constexpr (MOE_FMT == 1) {
                if (tid < 64u && mo_d128) {
                    const uint64_t byte_off = has_band
                        ? ((disc_m_base + m_tok) * disc_row_b + static_cast<uint64_t>(disc_line) * 128ull)
                        : (m_tok * 8192ull + static_cast<uint64_t>(tid) * 128ull);
                    l2_discard_128b(reinterpret_cast<const uint8_t*>(moe_out) + byte_off);
                }
            } else if constexpr (MOE_FMT == 2) {
                if (tid < 32u && mo_d128) {
                    const uint64_t byte_off = has_band
                        ? ((disc_m_base + m_tok) * disc_row_b + static_cast<uint64_t>(disc_line) * 128ull)
                        : (m_tok * 4096ull + static_cast<uint64_t>(tid) * 128ull);
                    l2_discard_128b(reinterpret_cast<const uint8_t*>(moe_out) + byte_off);
                }
            } else {
                if (tid < 32u && mo_d128) {
                    l2_discard_128b(reinterpret_cast<const uint8_t*>(moe_out) + m_tok * 4096ull + static_cast<uint64_t>(tid) * 128ull);
                }
            }
            if (tid < 32u && sh_d128) {
                l2_discard_128b(reinterpret_cast<const uint8_t*>(sh_out) + static_cast<uint64_t>(t) * 4096ull + static_cast<uint64_t>(tid) * 128ull);
            }
        }

        const float4 b0 = s_moe[buf][0][ltid], b1 = s_moe[buf][1][ltid], b2 = s_moe[buf][2][ltid], b3 = s_moe[buf][3][ltid];
        const float sc_in = __half2float(__ushort_as_half(static_cast<uint16_t>(sc_bits & 0x7fffu)));
        float4 v0, v1, v2, v3;
        if constexpr (ADAPT) {
            if ((sc_bits & 0x8000u) != 0u) {
                v0 = moe_hc_ri8_unpack_e3m4x4_fma(rq.x, sc_in, w_inj, b0);
                v1 = moe_hc_ri8_unpack_e3m4x4_fma(rq.y, sc_in, w_inj, b1);
                v2 = moe_hc_ri8_unpack_e3m4x4_fma(rq.z, sc_in, w_inj, b2);
                v3 = moe_hc_ri8_unpack_e3m4x4_fma(rq.w, sc_in, w_inj, b3);
            } else {
                v0 = moe_hc_ri8_unpack_i8x4_fma(rq.x, sc_in, w_inj, b0);
                v1 = moe_hc_ri8_unpack_i8x4_fma(rq.y, sc_in, w_inj, b1);
                v2 = moe_hc_ri8_unpack_i8x4_fma(rq.z, sc_in, w_inj, b2);
                v3 = moe_hc_ri8_unpack_i8x4_fma(rq.w, sc_in, w_inj, b3);
            }
        } else {
            v0 = moe_hc_ri8_unpack_i8x4_fma(rq.x, sc_in, w_inj, b0);
            v1 = moe_hc_ri8_unpack_i8x4_fma(rq.y, sc_in, w_inj, b1);
            v2 = moe_hc_ri8_unpack_i8x4_fma(rq.z, sc_in, w_inj, b2);
            v3 = moe_hc_ri8_unpack_i8x4_fma(rq.w, sc_in, w_inj, b3);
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
                    moe_hc_ri8_pack_e3m4x4(v0, inv_sc), moe_hc_ri8_pack_e3m4x4(v1, inv_sc),
                    moe_hc_ri8_pack_e3m4x4(v2, inv_sc), moe_hc_ri8_pack_e3m4x4(v3, inv_sc));
            } else {
                const __half sh = __float2half_rn(fminf(amax * (1.0f / 127.0f), 65504.0f));
                const float sc_f = __half2float(sh);
                const float inv_sc = (sc_f > 0.0f) ? fast_rcp_f32(sc_f) : 0.0f;
                out_sc_bits = __half_as_ushort(sh) & 0x7fffu;
                q_out = make_uint4(
                    moe_hc_ri8_pack_i8x4(v0, inv_sc), moe_hc_ri8_pack_i8x4(v1, inv_sc),
                    moe_hc_ri8_pack_i8x4(v2, inv_sc), moe_hc_ri8_pack_i8x4(v3, inv_sc));
            }
        } else {
            const __half sh = __float2half_rn(fminf(amax * (1.0f / 127.0f), 65504.0f));
            const float sc_f = __half2float(sh);
            const float inv_sc = (sc_f > 0.0f) ? fast_rcp_f32(sc_f) : 0.0f;
            out_sc_bits = __half_as_ushort(sh) & 0x7fffu;
            q_out = make_uint4(
                moe_hc_ri8_pack_i8x4(v0, inv_sc), moe_hc_ri8_pack_i8x4(v1, inv_sc),
                moe_hc_ri8_pack_i8x4(v2, inv_sc), moe_hc_ri8_pack_i8x4(v3, inv_sc));
        }

        moe_hc_st_evict_first_u4(R_q + r_base + col16, ef_pol, q_out);
        if constexpr (BLK32) {
            if ((ltid & 1u) == 0u) {
                moe_hc_st_evict_first_u16(
                    R_sc + (static_cast<uint64_t>(t) * 4u + s) * 64ull + (ltid >> 1), ef_pol, out_sc_bits);
            }
        } else {
            moe_hc_st_evict_first_u16(
                R_sc + (static_cast<uint64_t>(t) * 4u + s) * 128ull + ltid, ef_pol, out_sc_bits);
        }

        ss = warp_sum(ss);
        if (lane == 0u) s_ss[buf][s][sw] = ss;
        __syncthreads();

        const float inv = rsqrtf((s_ss[buf][s][0] + s_ss[buf][s][1] + s_ss[buf][s][2] + s_ss[buf][s][3]) * (1.0f / 2048.0f) + eps);
        const float4* g4 = reinterpret_cast<const float4*>(next_gamma + static_cast<uint64_t>(s) * 2048ull + col16);
        { const float4 g = __ldg(g4 + 0u); v0 = make_float4(v0.x * inv * g.x, v0.y * inv * g.y, v0.z * inv * g.z, v0.w * inv * g.w); }
        { const float4 g = __ldg(g4 + 1u); v1 = make_float4(v1.x * inv * g.x, v1.y * inv * g.y, v1.z * inv * g.z, v1.w * inv * g.w); }
        { const float4 g = __ldg(g4 + 2u); v2 = make_float4(v2.x * inv * g.x, v2.y * inv * g.y, v2.z * inv * g.z, v2.w * inv * g.w); }
        { const float4 g = __ldg(g4 + 3u); v3 = make_float4(v3.x * inv * g.x, v3.y * inv * g.y, v3.z * inv * g.z, v3.w * inv * g.w); }

        float mx = fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w)));
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v2.x), fabsf(v2.y)), fmaxf(fabsf(v2.z), fabsf(v2.w))));
        mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v3.x), fabsf(v3.y)), fmaxf(fabsf(v3.z), fabsf(v3.w))));
        mx = warp_max(mx);
        if (lane == 0u) s_mx[buf][warp] = mx;

        if (next_inj_w != nullptr) {
            const uint32_t k16_base = s * 2048u + col16;
            const uint4* wp0 = reinterpret_cast<const uint4*>(next_inj_w + 0ull * 8192ull + k16_base);
            const uint4* wp1 = reinterpret_cast<const uint4*>(next_inj_w + 1ull * 8192ull + k16_base);
            const uint4* wp2 = reinterpret_cast<const uint4*>(next_inj_w + 2ull * 8192ull + k16_base);
            const uint4* wp3 = reinterpret_cast<const uint4*>(next_inj_w + 3ull * 8192ull + k16_base);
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

        if (next_inj_w != nullptr && tid < 4u) {
            float sum = 0.0f;
            #pragma unroll
            for (uint32_t w = 0u; w < 16u; ++w) sum += s_inj[buf][tid][w];
            inj_buf[static_cast<uint64_t>(t) * 4u + tid] = sum;
        }
        float bmx = s_mx[buf][lane & 15u];
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) bmx = fmaxf(bmx, __shfl_xor_sync(0xffffffffu, bmx, off));
        const float sc = bmx * (1.0f / 448.0f), safe_sc = (sc > 1e-30f) ? sc : 1.0f;
        if (tid == 0u) x_scales[t] = safe_sc;
        const float inv_s = fast_rcp_f32(safe_sc);
        const uint64_t el_pol = moe_hc_l2_evict_last_policy();
        moe_hc_st_evict_last_u4(reinterpret_cast<uint4*>(x_fp8 + static_cast<uint64_t>(t) * 8192ull) + (s * 128u + ltid), el_pol, make_uint4(
            dev_float4_to_e4m3x4_rn(make_float4(v0.x * inv_s, v0.y * inv_s, v0.z * inv_s, v0.w * inv_s)),
            dev_float4_to_e4m3x4_rn(make_float4(v1.x * inv_s, v1.y * inv_s, v1.z * inv_s, v1.w * inv_s)),
            dev_float4_to_e4m3x4_rn(make_float4(v2.x * inv_s, v2.y * inv_s, v2.z * inv_s, v2.w * inv_s)),
            dev_float4_to_e4m3x4_rn(make_float4(v3.x * inv_s, v3.y * inv_s, v3.z * inv_s, v3.w * inv_s))));
        buf ^= 1u;
    }
}

bool launch_moe_hc_mix_l2_fused_prefill_ri8(
    int8_t*              R_q,
    __half*              R_sc,
    float*               d_inj,
    const void*          d_moe_out,
    bool                 moe_is_f32,
    const __nv_bfloat16* d_sh_out_bf16,
    const float*         d_sh_gate_logit,
    const float*         sh_w_scales,
    const float*         sh_x_scales,
    const float*         next_hc_norm,
    const __nv_bfloat16* next_hc_inject_w,
    const uint8_t*       next_hc_down_w,
    const float*         next_hc_down_sc,
    const uint8_t*       next_hc_up_w,
    const float*         next_hc_up_sc,
    __nv_bfloat16*       dst_mixed_bf16,
    uint8_t*             dst_mixed_fp8,
    float*               dst_mixed_fp8_sc,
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
    if (!R_q || !R_sc || !d_inj || !d_moe_out || !d_sh_out_bf16 || !d_sh_gate_logit ||
        !next_hc_norm || !next_hc_down_w || !next_hc_down_sc || !next_hc_up_w || !next_hc_up_sc || !d_scratch) {
        return false;
    }
    if (dst_mixed_fp8 != nullptr && dst_mixed_fp8_sc == nullptr) return false;
    if (!dst_mixed_bf16 && !dst_mixed_fp8) return false;
    const uint32_t strip_t  = moe_hc_ri8_strip_t_env(T, scratch_bytes);
    const uint32_t split_k  = (strip_t >= 1024u) ? 2u : ((strip_t >= 512u) ? 4u : 8u);
    const bool     single_s = moe_hc_fused_single_stream_env();
    const size_t   need_sc  = single_s ? (hc_mix_l2_fused_scratch_bytes(strip_t, split_k) >> 1)
                                       : hc_mix_l2_fused_scratch_bytes(strip_t, split_k);
    if (scratch_bytes < need_sc) return false;
    if ((((uintptr_t)next_hc_down_w & 15u) != 0u) || (((uintptr_t)next_hc_up_w & 15u) != 0u)) return false;
    if (Tp < T) Tp = T;

    uint32_t moe_M = T, moe_band_H = 0u;
    bool     moe_is_f16 = false;
    float    moe_inv_prescale = 1.0f;
    if (moe_is_f32) {
        lookup_acc_f32_layout(d_moe_out, T, moe_M, moe_band_H, moe_is_f16, moe_inv_prescale);
    }
    const int  moe_fmt     = moe_is_f32 ? (moe_is_f16 ? 2 : 1) : 0;
    const bool moe_disc_l2 = nv4::l2_discard_env_enabled();

    uintptr_t cur = ((uintptr_t)d_scratch + 255ull) & ~255ull;
    auto alloc_buf = [&](size_t bytes) -> uint8_t* {
        uint8_t* p = reinterpret_cast<uint8_t*>(cur);
        cur += moe_hc_align256(bytes);
        return p;
    };
    const int  n_bufs    = single_s ? 1 : 2;
    const bool shared_tc = single_s || moe_hc_shared_tc_buf_env();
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

    const bool     adapt         = moe_hc_ri8_adapt_env();
    const bool     blk32         = moe_hc_ri8_blk32_env();
    const uint64_t sc_stride_tok = blk32 ? 256ull : 512ull;

    auto launch_moe_nqi = [&](uint32_t grid, uint32_t t0, uint32_t cnt, uint32_t b, cudaStream_t s) {
        int8_t* rq_off = R_q  + (uint64_t)t0 * 8192ull;
        __half* rs_off = R_sc + (uint64_t)t0 * sc_stride_tok;
        const float* sh_xsc_off = sh_x_scales ? (sh_x_scales + t0) : nullptr;
#define LAUNCH_MOE_RI8(FMT, ADP, B32, INVP) \
        k_moe_hc_nqi_l2_fused_v2_r_i8_gs<FMT, ADP, B32><<<grid, 512u, 0, s>>>( \
            rq_off, rs_off, x_fp8[b], x_sc[b], d_inj + (uint64_t)t0 * 4ull, \
            d_moe_out, d_sh_out_bf16 + (uint64_t)t0 * 2048ull, d_sh_gate_logit + t0, \
            next_hc_norm, next_hc_inject_w, cnt, eps, \
            sh_w_scales, sh_xsc_off, t0, moe_M, moe_band_H, moe_disc_l2, INVP)
#define DISPATCH_MOE_RI8_FMT(ADP, B32) do { \
        if (moe_fmt == 2)      LAUNCH_MOE_RI8(2, ADP, B32, moe_inv_prescale); \
        else if (moe_fmt == 1) LAUNCH_MOE_RI8(1, ADP, B32, 1.0f); \
        else                   LAUNCH_MOE_RI8(0, ADP, B32, 1.0f); \
    } while (0)
        if (blk32) {
            if (adapt) DISPATCH_MOE_RI8_FMT(true,  true);
            else       DISPATCH_MOE_RI8_FMT(false, true);
        } else {
            if (adapt) DISPATCH_MOE_RI8_FMT(true,  false);
            else       DISPATCH_MOE_RI8_FMT(false, false);
        }
#undef DISPATCH_MOE_RI8_FMT
#undef LAUNCH_MOE_RI8
    };

    const uint32_t n_strips = (T + strip_t - 1u) / strip_t;
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    const bool capturing = (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess) &&
                           (cap_status != cudaStreamCaptureStatusNone);
    const bool allow_graph_overlap = moe_hc_fused_graph_overlap_env();

    if (n_strips <= 1u || single_s || (capturing && !allow_graph_overlap)) {
        for (uint32_t si = 0u; si < n_strips; ++si) {
            const uint32_t idx = n_strips - 1u - si;
            const uint32_t t0  = idx * strip_t;
            const uint32_t cnt = std::min(strip_t, T - t0);
            const uint32_t cnt_tp = (idx == n_strips - 1u) ? (Tp - t0) : cnt;
            launch_moe_nqi(cnt, t0, cnt, 0u, stream);
            if (!launch_hc_down_act_quant_prefill_fp8_tc(
                    lo_fp8[0], lo_sc[0], part[0], x_fp8[0], x_sc[0],
                    next_hc_down_w, next_hc_down_sc, cnt, 8192u, 256u, 4u, stream, split_k, 0u, 0u)) {
                return false;
            }
            if (!launch_hc_up_post_prefill_fp8_tc_gs(
                    lo_fp8[0], lo_sc[0], next_hc_up_w, next_hc_up_sc, x_fp8[0], x_sc[0],
                    dst_mixed_bf16 ? (dst_mixed_bf16 + (uint64_t)t0 * 2048ull) : nullptr,
                    dst_mixed_fp8  ? (dst_mixed_fp8  + (uint64_t)t0 * 2048ull) : nullptr,
                    dst_mixed_fp8_sc ? (dst_mixed_fp8_sc + t0) : nullptr,
                    nullptr, nullptr, tmp_bf[0], cnt, cnt_tp, 2048u, 256u, 4u, stream, 0u, 0u, true, true)) {
                return false;
            }
        }
        return cudaGetLastError() == cudaSuccess;
    }

    int cur_dev = 0;
    if (cudaGetDevice(&cur_dev) != cudaSuccess) return false;
    MoeHcOverlapPool& pool = get_moe_hc_overlap_pool();
    std::lock_guard<std::mutex> lk(pool.mu);
    {
        cudaStreamCaptureMode cap_mode = cudaStreamCaptureModeRelaxed;
        const bool swapped = capturing && (cudaThreadExchangeStreamCaptureMode(&cap_mode) == cudaSuccess);
        const bool ensured = pool.ensure(cur_dev);
        if (swapped) cudaThreadExchangeStreamCaptureMode(&cap_mode);
        if (!ensured) return false;
    }

    const uint32_t dram_ctas = moe_hc_ri8_dram_ctas_env();
    const uint32_t tc_ctas   = moe_hc_ri8_tc_ctas_env();
    const uint32_t post_ctas = moe_hc_ri8_post_ctas_env(tc_ctas);
    const bool     uncap_bnd = moe_hc_ri8_boundary_uncap_env();

    for (uint32_t si = 0u; si < n_strips; ++si) {
        const uint32_t b   = si & 1u;
        const uint32_t idx = n_strips - 1u - si;
        const uint32_t t0  = idx * strip_t;
        const uint32_t cnt = std::min(strip_t, T - t0);
        const uint32_t cnt_tp = (idx == n_strips - 1u) ? (Tp - t0) : cnt;

        if (si >= 2u) {
            if (cudaStreamWaitEvent(stream, pool.ev_done[b], 0) != cudaSuccess) return false;
        }
        const uint32_t g_dram = (uncap_bnd && si == 0u) ? std::min(96u, cnt) : std::min(dram_ctas, cnt);
        launch_moe_nqi(g_dram, t0, cnt, b, stream);
        if (cudaEventRecord(pool.ev_ready[b], stream) != cudaSuccess) return false;

        if (cudaStreamWaitEvent(pool.s_tc, pool.ev_ready[b], 0) != cudaSuccess) return false;
        const bool last_strip = (si + 1u == n_strips);
        const uint32_t cur_tc_ctas   = (uncap_bnd && last_strip) ? 0u : tc_ctas;
        const uint32_t cur_post_ctas = (uncap_bnd && last_strip) ? 0u : post_ctas;
        if (!launch_hc_down_act_quant_prefill_fp8_tc(
                lo_fp8[b], lo_sc[b], part[b], x_fp8[b], x_sc[b],
                next_hc_down_w, next_hc_down_sc, cnt, 8192u, 256u, 4u, pool.s_tc,
                split_k, cur_tc_ctas, cur_post_ctas)) {
            return false;
        }
        if (!launch_hc_up_post_prefill_fp8_tc_gs(
                lo_fp8[b], lo_sc[b], next_hc_up_w, next_hc_up_sc, x_fp8[b], x_sc[b],
                dst_mixed_bf16 ? (dst_mixed_bf16 + (uint64_t)t0 * 2048ull) : nullptr,
                dst_mixed_fp8  ? (dst_mixed_fp8  + (uint64_t)t0 * 2048ull) : nullptr,
                dst_mixed_fp8_sc ? (dst_mixed_fp8_sc + t0) : nullptr,
                nullptr, nullptr, tmp_bf[b], cnt, cnt_tp, 2048u, 256u, 4u, pool.s_tc,
                cur_tc_ctas, cur_post_ctas, true, true)) {
            return false;
        }
        if (cudaEventRecord(pool.ev_done[b], pool.s_tc) != cudaSuccess) return false;
    }

    if (cudaStreamWaitEvent(stream, pool.ev_done[(n_strips - 1u) & 1u], 0) != cudaSuccess) return false;
    return cudaGetLastError() == cudaSuccess;
}

} /* namespace qwen4 */
