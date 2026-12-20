/*
 * Core SM121 CUDA Kernels for Muse-Glimmer-1.5-30B:
 *   - Normed embedding lookup (BF16 and native ModelOpt NVFP4, weightless RMSNorm)
 *   - Centered RMSNorm (1 + w) & Standard RMSNorm (w)
 *   - Fused Centered RMSNorm + Residual Add (post-attention & post-FFN)
 *   - Fused Split-GateUp SwiGLU activation
 *   - Coalesced SM121 BF16 & ModelOpt NVFP4 GEMV (M = 1..4, BF16 & FP32 outputs)
 *   - Streaming SM121 NVFP4 -> BF16 tile dequantization (M > 4 cuBLAS prefill)
 *   - Post-LM-head output_multiplier + final_logit_softcapping (tanh)
 *   - Exact batched sampler (greedy, temperature, top-k, top-p, min-p, presence penalty)
 *   - Exact teacher-forced target logprob kernel
 *
 * Guarantees: STACK:0, LOCAL:0, CALL.REL == 0 across all kernels.
 */

#include "glimmer_common.cuh"
#include "glimmer_kernels.h"
#include "core/sm121_nvfp4_prefill.cuh"
#include "core/lm_head_q2.cuh"

#include <float.h>
#include <math.h>
#include <stdint.h>

namespace sparkles {
namespace glimmer {

struct GlimmerNvfp4LmHeadView {
    const uint8_t* data;
    const uint8_t* scale;
    const float*   row_scale2;
    float          scale2;
    uint32_t       V;
    uint32_t       H;
};

} /* namespace glimmer */
namespace sm121 {
namespace lm_head_q2 {
namespace detail {

/* Exact NVFP4 block-16 Stage-2 rescore specialization matching k_nvfp4_gemv_vec32 bit-for-bit. */
template <>
__device__ __forceinline__ float exact_row_dot_dispatch<sparkles::glimmer::GlimmerNvfp4LmHeadView, __nv_bfloat16>(
    const sparkles::glimmer::GlimmerNvfp4LmHeadView& w,
    const __nv_bfloat16* x_row,
    uint32_t row,
    uint32_t lane)
{
    const uint32_t  n_blk32 = w.H >> 5;
    const uint4*    w_row   = reinterpret_cast<const uint4*>(w.data) + (uint64_t)row * n_blk32;
    const uint16_t* s_row   = reinterpret_cast<const uint16_t*>(w.scale) + (uint64_t)row * n_blk32;
    const uint4*    x_u4    = reinterpret_cast<const uint4*>(x_row);
    float acc = 0.0f;
    for (uint32_t blk = lane; blk < n_blk32; blk += 32u) {
        const uint4    w4 = ld_cs_u4(w_row + blk);
        const float2   sc = fp8x2_to_f32x2(s_row[blk]);
        const uint32_t x0 = blk << 2;

        float d0 = 0.0f;
        d0 = sparkles::glimmer::glimmer_e2m1x8_bf16x8_fma(d0, w4.x, x_u4[x0 + 0u]);
        d0 = sparkles::glimmer::glimmer_e2m1x8_bf16x8_fma(d0, w4.y, x_u4[x0 + 1u]);
        acc = fmaf(d0, sc.x, acc);

        float d1 = 0.0f;
        d1 = sparkles::glimmer::glimmer_e2m1x8_bf16x8_fma(d1, w4.z, x_u4[x0 + 2u]);
        d1 = sparkles::glimmer::glimmer_e2m1x8_bf16x8_fma(d1, w4.w, x_u4[x0 + 3u]);
        acc = fmaf(d1, sc.y, acc);
    }
    const float s2 = (w.row_scale2 != nullptr) ? w.row_scale2[row] : w.scale2;
    return warp_sum(acc) * s2;
}

} /* namespace detail */
} /* namespace lm_head_q2 */
} /* namespace sm121 */
} /* namespace sparkles */

namespace sparkles {
namespace glimmer {
namespace {

static constexpr uint32_t kCoreBlock = 256u;

/* ============================================================================
 * 1. MuseGlimmerTextNormedEmbedding (Embedding + Weightless RMSNorm)
 * ============================================================================ */

__global__ void __launch_bounds__(kCoreBlock) k_embed_normed(
    const __nv_bfloat16* __restrict__ embed_table,
    const int32_t* __restrict__ token_ids,
    __nv_bfloat16* __restrict__ out,
    uint32_t T, uint32_t H, uint32_t V,
    float eps,
    uint32_t pdl_flags)
{
    glimmer_pdl_wait(pdl_flags);
    const uint32_t t = blockIdx.x;
    if (t >= T) {
        glimmer_pdl_signal(pdl_flags);
        return;
    }

    const int32_t tok = token_ids[t];
    __nv_bfloat16* dst = out + (uint64_t)t * H;
    if (tok < 0 || (uint32_t)tok >= V) {
        for (uint32_t i = threadIdx.x; i < H; i += blockDim.x) {
            dst[i] = f32_to_bf16(0.0f);
        }
        __syncthreads();
        glimmer_pdl_signal(pdl_flags);
        return;
    }

    const __nv_bfloat16* src = embed_table + (uint64_t)(uint32_t)tok * H;
    const bool vec_ok = ((H & 7u) == 0u) && ((((uintptr_t)src | (uintptr_t)dst) & 15u) == 0u);

    __shared__ float s_red[8];
    float sq = 0.0f;

    if (vec_ok) {
        const uint32_t vdim = H >> 3;
        const uint4* sv = reinterpret_cast<const uint4*>(src);
        for (uint32_t i = threadIdx.x; i < vdim; i += blockDim.x) {
            const uint4 u = sv[i];
            const float x0 = bf16x2_lo_f32(u.x), x1 = bf16x2_hi_f32(u.x);
            const float x2 = bf16x2_lo_f32(u.y), x3 = bf16x2_hi_f32(u.y);
            const float x4 = bf16x2_lo_f32(u.z), x5 = bf16x2_hi_f32(u.z);
            const float x6 = bf16x2_lo_f32(u.w), x7 = bf16x2_hi_f32(u.w);
            sq = fmaf(x0, x0, sq); sq = fmaf(x1, x1, sq);
            sq = fmaf(x2, x2, sq); sq = fmaf(x3, x3, sq);
            sq = fmaf(x4, x4, sq); sq = fmaf(x5, x5, sq);
            sq = fmaf(x6, x6, sq); sq = fmaf(x7, x7, sq);
        }
    } else {
        for (uint32_t i = threadIdx.x; i < H; i += blockDim.x) {
            const float x = bf16_to_f32(src[i]);
            sq = fmaf(x, x, sq);
        }
    }

    const float tot = block_sum(sq, s_red);
    const float inv_rms = rsqrtf(tot * fast_rcp_f32((float)H) + eps);

    if (vec_ok) {
        const uint32_t vdim = H >> 3;
        const uint4* sv = reinterpret_cast<const uint4*>(src);
        uint4*       dv = reinterpret_cast<uint4*>(dst);
        for (uint32_t i = threadIdx.x; i < vdim; i += blockDim.x) {
            const uint4 u = sv[i];
            const uint2 lo = pack_bf16x4(make_float4(
                bf16x2_lo_f32(u.x) * inv_rms, bf16x2_hi_f32(u.x) * inv_rms,
                bf16x2_lo_f32(u.y) * inv_rms, bf16x2_hi_f32(u.y) * inv_rms));
            const uint2 hi = pack_bf16x4(make_float4(
                bf16x2_lo_f32(u.z) * inv_rms, bf16x2_hi_f32(u.z) * inv_rms,
                bf16x2_lo_f32(u.w) * inv_rms, bf16x2_hi_f32(u.w) * inv_rms));
            dv[i] = make_uint4(lo.x, lo.y, hi.x, hi.y);
        }
    } else {
        for (uint32_t i = threadIdx.x; i < H; i += blockDim.x) {
            dst[i] = f32_to_bf16(bf16_to_f32(src[i]) * inv_rms);
        }
    }
    __syncthreads();
    glimmer_pdl_signal(pdl_flags);
}

__global__ void __launch_bounds__(kCoreBlock) k_embed_normed_nvfp4(
    const uint8_t* __restrict__ embed_w,
    const uint8_t* __restrict__ embed_s,
    float scale2,
    const int32_t* __restrict__ token_ids,
    __nv_bfloat16* __restrict__ out,
    uint32_t T, uint32_t H, uint32_t V,
    float eps,
    uint32_t pdl_flags)
{
    glimmer_pdl_wait(pdl_flags);
    const uint32_t t = blockIdx.x;
    if (t >= T) {
        glimmer_pdl_signal(pdl_flags);
        return;
    }

    const int32_t tok = token_ids[t];
    __nv_bfloat16* dst = out + (uint64_t)t * H;
    if (tok < 0 || (uint32_t)tok >= V) {
        for (uint32_t i = threadIdx.x; i < H; i += blockDim.x) {
            dst[i] = f32_to_bf16(0.0f);
        }
        __syncthreads();
        glimmer_pdl_signal(pdl_flags);
        return;
    }

    const uint32_t half_h  = H >> 1;
    const uint32_t n_blk16 = H >> 4;
    const uint8_t* w_row   = embed_w + (uint64_t)(uint32_t)tok * half_h;
    const uint8_t* s_row   = embed_s + (uint64_t)(uint32_t)tok * n_blk16;
    const bool vec_ok = ((H & 15u) == 0u) &&
                        (((uintptr_t)w_row & 7u) == 0u) &&
                        (((uintptr_t)dst & 15u) == 0u);

    __shared__ float s_red[8];
    float sq = 0.0f;

    if (vec_ok) {
        const uint2* wv = reinterpret_cast<const uint2*>(w_row);
        for (uint32_t b = threadIdx.x; b < n_blk16; b += blockDim.x) {
            const uint2 q  = wv[b];
            const float sc = e4m3_to_f32(s_row[b]) * scale2;
            uint32_t w0, w1, w2, w3;
            e2m1x8_to_bf16x2x4_sm121(q.x, w0, w1, w2, w3);
            float v;
            v = bf16x2_lo_f32(w0) * sc; sq = fmaf(v, v, sq);
            v = bf16x2_hi_f32(w0) * sc; sq = fmaf(v, v, sq);
            v = bf16x2_lo_f32(w1) * sc; sq = fmaf(v, v, sq);
            v = bf16x2_hi_f32(w1) * sc; sq = fmaf(v, v, sq);
            v = bf16x2_lo_f32(w2) * sc; sq = fmaf(v, v, sq);
            v = bf16x2_hi_f32(w2) * sc; sq = fmaf(v, v, sq);
            v = bf16x2_lo_f32(w3) * sc; sq = fmaf(v, v, sq);
            v = bf16x2_hi_f32(w3) * sc; sq = fmaf(v, v, sq);

            e2m1x8_to_bf16x2x4_sm121(q.y, w0, w1, w2, w3);
            v = bf16x2_lo_f32(w0) * sc; sq = fmaf(v, v, sq);
            v = bf16x2_hi_f32(w0) * sc; sq = fmaf(v, v, sq);
            v = bf16x2_lo_f32(w1) * sc; sq = fmaf(v, v, sq);
            v = bf16x2_hi_f32(w1) * sc; sq = fmaf(v, v, sq);
            v = bf16x2_lo_f32(w2) * sc; sq = fmaf(v, v, sq);
            v = bf16x2_hi_f32(w2) * sc; sq = fmaf(v, v, sq);
            v = bf16x2_lo_f32(w3) * sc; sq = fmaf(v, v, sq);
            v = bf16x2_hi_f32(w3) * sc; sq = fmaf(v, v, sq);
        }
    } else {
        for (uint32_t i = threadIdx.x; i < half_h; i += blockDim.x) {
            const float sc  = e4m3_to_f32(s_row[i >> 3]) * scale2;
            const float2 p  = fp4x2_to_f32x2(w_row[i]);
            const float v0  = p.x * sc;
            const float v1  = p.y * sc;
            sq = fmaf(v0, v0, sq);
            sq = fmaf(v1, v1, sq);
        }
    }

    const float tot     = block_sum(sq, s_red);
    const float inv_rms = rsqrtf(tot * fast_rcp_f32((float)H) + eps);

    if (vec_ok) {
        const uint2* wv = reinterpret_cast<const uint2*>(w_row);
        uint4*       dv = reinterpret_cast<uint4*>(dst);
        for (uint32_t b = threadIdx.x; b < n_blk16; b += blockDim.x) {
            const uint2 q   = wv[b];
            const float eff = (e4m3_to_f32(s_row[b]) * scale2) * inv_rms;
            uint32_t w0, w1, w2, w3;
            e2m1x8_to_bf16x2x4_sm121(q.x, w0, w1, w2, w3);
            dv[(uint64_t)b * 2u + 0u] = glimmer_pack_bf16x8(
                make_float4(bf16x2_lo_f32(w0) * eff, bf16x2_hi_f32(w0) * eff,
                            bf16x2_lo_f32(w1) * eff, bf16x2_hi_f32(w1) * eff),
                make_float4(bf16x2_lo_f32(w2) * eff, bf16x2_hi_f32(w2) * eff,
                            bf16x2_lo_f32(w3) * eff, bf16x2_hi_f32(w3) * eff));

            e2m1x8_to_bf16x2x4_sm121(q.y, w0, w1, w2, w3);
            dv[(uint64_t)b * 2u + 1u] = glimmer_pack_bf16x8(
                make_float4(bf16x2_lo_f32(w0) * eff, bf16x2_hi_f32(w0) * eff,
                            bf16x2_lo_f32(w1) * eff, bf16x2_hi_f32(w1) * eff),
                make_float4(bf16x2_lo_f32(w2) * eff, bf16x2_hi_f32(w2) * eff,
                            bf16x2_lo_f32(w3) * eff, bf16x2_hi_f32(w3) * eff));
        }
    } else {
        for (uint32_t i = threadIdx.x; i < half_h; i += blockDim.x) {
            const float eff = (e4m3_to_f32(s_row[i >> 3]) * scale2) * inv_rms;
            const float2 p  = fp4x2_to_f32x2(w_row[i]);
            dst[i * 2u + 0u] = f32_to_bf16(p.x * eff);
            dst[i * 2u + 1u] = f32_to_bf16(p.y * eff);
        }
    }
    __syncthreads();
    glimmer_pdl_signal(pdl_flags);
}

/* ============================================================================
 * 2. Centered RMSNorm (1 + w) and Standard RMSNorm (w)
 * ============================================================================ */

template <bool CENTERED>
__global__ void __launch_bounds__(kCoreBlock) k_rmsnorm_bf16(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    uint32_t T, uint32_t D, float eps,
    uint32_t pdl_flags)
{
    glimmer_pdl_wait(pdl_flags);
    const uint32_t t = blockIdx.x;
    if (t >= T) {
        glimmer_pdl_signal(pdl_flags);
        return;
    }

    const __nv_bfloat16* src = x + (uint64_t)t * D;
    __nv_bfloat16*       dst = out + (uint64_t)t * D;
    const bool vec_ok = ((D & 7u) == 0u) &&
                        ((((uintptr_t)src | (uintptr_t)w | (uintptr_t)dst) & 15u) == 0u);

    __shared__ float s_red[8];
    float sq = 0.0f;

    if (vec_ok) {
        const uint32_t vdim = D >> 3;
        const uint4* sv = reinterpret_cast<const uint4*>(src);
        for (uint32_t i = threadIdx.x; i < vdim; i += blockDim.x) {
            const uint4 u = sv[i];
            const float x0 = bf16x2_lo_f32(u.x), x1 = bf16x2_hi_f32(u.x);
            const float x2 = bf16x2_lo_f32(u.y), x3 = bf16x2_hi_f32(u.y);
            const float x4 = bf16x2_lo_f32(u.z), x5 = bf16x2_hi_f32(u.z);
            const float x6 = bf16x2_lo_f32(u.w), x7 = bf16x2_hi_f32(u.w);
            sq = fmaf(x0, x0, sq); sq = fmaf(x1, x1, sq);
            sq = fmaf(x2, x2, sq); sq = fmaf(x3, x3, sq);
            sq = fmaf(x4, x4, sq); sq = fmaf(x5, x5, sq);
            sq = fmaf(x6, x6, sq); sq = fmaf(x7, x7, sq);
        }
    } else {
        for (uint32_t i = threadIdx.x; i < D; i += blockDim.x) {
            const float v = bf16_to_f32(src[i]);
            sq = fmaf(v, v, sq);
        }
    }

    const float tot = block_sum(sq, s_red);
    const float inv_rms = rsqrtf(tot * fast_rcp_f32((float)D) + eps);
    constexpr float kWOff = CENTERED ? 1.0f : 0.0f;

    if (vec_ok) {
        const uint32_t vdim = D >> 3;
        const uint4* sv = reinterpret_cast<const uint4*>(src);
        const uint4* wv = reinterpret_cast<const uint4*>(w);
        uint4*       dv = reinterpret_cast<uint4*>(dst);
        for (uint32_t i = threadIdx.x; i < vdim; i += blockDim.x) {
            const uint4 xu = sv[i];
            const uint4 wu = wv[i];
            const uint2 lo = pack_bf16x4(make_float4(
                (bf16x2_lo_f32(xu.x) * inv_rms) * (kWOff + bf16x2_lo_f32(wu.x)),
                (bf16x2_hi_f32(xu.x) * inv_rms) * (kWOff + bf16x2_hi_f32(wu.x)),
                (bf16x2_lo_f32(xu.y) * inv_rms) * (kWOff + bf16x2_lo_f32(wu.y)),
                (bf16x2_hi_f32(xu.y) * inv_rms) * (kWOff + bf16x2_hi_f32(wu.y))));
            const uint2 hi = pack_bf16x4(make_float4(
                (bf16x2_lo_f32(xu.z) * inv_rms) * (kWOff + bf16x2_lo_f32(wu.z)),
                (bf16x2_hi_f32(xu.z) * inv_rms) * (kWOff + bf16x2_hi_f32(wu.z)),
                (bf16x2_lo_f32(xu.w) * inv_rms) * (kWOff + bf16x2_lo_f32(wu.w)),
                (bf16x2_hi_f32(xu.w) * inv_rms) * (kWOff + bf16x2_hi_f32(wu.w))));
            dv[i] = make_uint4(lo.x, lo.y, hi.x, hi.y);
        }
    } else {
        for (uint32_t i = threadIdx.x; i < D; i += blockDim.x) {
            const float v = bf16_to_f32(src[i]);
            const float g = kWOff + bf16_to_f32(w[i]);
            dst[i] = f32_to_bf16((v * inv_rms) * g);
        }
    }
    __syncthreads();
    glimmer_pdl_signal(pdl_flags);
}

/* ============================================================================
 * 3. Fused Centered RMSNorm (1 + w) + Residual Add
 * ============================================================================ */

__global__ void __launch_bounds__(kCoreBlock) k_centered_rmsnorm_residual_add_bf16(
    __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ sub,
    const __nv_bfloat16* __restrict__ w,
    uint32_t T, uint32_t D, float eps,
    uint32_t pdl_flags)
{
    glimmer_pdl_wait(pdl_flags);
    const uint32_t t = blockIdx.x;
    if (t >= T) {
        glimmer_pdl_signal(pdl_flags);
        return;
    }

    __nv_bfloat16*       res = residual + (uint64_t)t * D;
    const __nv_bfloat16* src = sub      + (uint64_t)t * D;
    const bool vec_ok = ((D & 7u) == 0u) &&
                        ((((uintptr_t)res | (uintptr_t)src | (uintptr_t)w) & 15u) == 0u);

    __shared__ float s_red[8];
    float sq = 0.0f;

    if (vec_ok) {
        const uint32_t vdim = D >> 3;
        const uint4* sv = reinterpret_cast<const uint4*>(src);
        for (uint32_t i = threadIdx.x; i < vdim; i += blockDim.x) {
            const uint4 u = sv[i];
            const float x0 = bf16x2_lo_f32(u.x), x1 = bf16x2_hi_f32(u.x);
            const float x2 = bf16x2_lo_f32(u.y), x3 = bf16x2_hi_f32(u.y);
            const float x4 = bf16x2_lo_f32(u.z), x5 = bf16x2_hi_f32(u.z);
            const float x6 = bf16x2_lo_f32(u.w), x7 = bf16x2_hi_f32(u.w);
            sq = fmaf(x0, x0, sq); sq = fmaf(x1, x1, sq);
            sq = fmaf(x2, x2, sq); sq = fmaf(x3, x3, sq);
            sq = fmaf(x4, x4, sq); sq = fmaf(x5, x5, sq);
            sq = fmaf(x6, x6, sq); sq = fmaf(x7, x7, sq);
        }
    } else {
        for (uint32_t i = threadIdx.x; i < D; i += blockDim.x) {
            const float v = bf16_to_f32(src[i]);
            sq = fmaf(v, v, sq);
        }
    }

    const float tot = block_sum(sq, s_red);
    const float inv_rms = rsqrtf(tot * fast_rcp_f32((float)D) + eps);

    if (vec_ok) {
        const uint32_t vdim = D >> 3;
        uint4*       rv = reinterpret_cast<uint4*>(res);
        const uint4* sv = reinterpret_cast<const uint4*>(src);
        const uint4* wv = reinterpret_cast<const uint4*>(w);
        for (uint32_t i = threadIdx.x; i < vdim; i += blockDim.x) {
            const uint4 ru = rv[i];
            const uint4 su = sv[i];
            const uint4 wu = wv[i];
            const uint2 nlo = pack_bf16x4(make_float4(
                (bf16x2_lo_f32(su.x) * inv_rms) * (1.0f + bf16x2_lo_f32(wu.x)),
                (bf16x2_hi_f32(su.x) * inv_rms) * (1.0f + bf16x2_hi_f32(wu.x)),
                (bf16x2_lo_f32(su.y) * inv_rms) * (1.0f + bf16x2_lo_f32(wu.y)),
                (bf16x2_hi_f32(su.y) * inv_rms) * (1.0f + bf16x2_hi_f32(wu.y))));
            const uint2 nhi = pack_bf16x4(make_float4(
                (bf16x2_lo_f32(su.z) * inv_rms) * (1.0f + bf16x2_lo_f32(wu.z)),
                (bf16x2_hi_f32(su.z) * inv_rms) * (1.0f + bf16x2_hi_f32(wu.z)),
                (bf16x2_lo_f32(su.w) * inv_rms) * (1.0f + bf16x2_lo_f32(wu.w)),
                (bf16x2_hi_f32(su.w) * inv_rms) * (1.0f + bf16x2_hi_f32(wu.w))));
            const uint2 olo = pack_bf16x4(make_float4(
                bf16x2_lo_f32(ru.x) + bf16x2_lo_f32(nlo.x),
                bf16x2_hi_f32(ru.x) + bf16x2_hi_f32(nlo.x),
                bf16x2_lo_f32(ru.y) + bf16x2_lo_f32(nlo.y),
                bf16x2_hi_f32(ru.y) + bf16x2_hi_f32(nlo.y)));
            const uint2 ohi = pack_bf16x4(make_float4(
                bf16x2_lo_f32(ru.z) + bf16x2_lo_f32(nhi.x),
                bf16x2_hi_f32(ru.z) + bf16x2_hi_f32(nhi.x),
                bf16x2_lo_f32(ru.w) + bf16x2_lo_f32(nhi.y),
                bf16x2_hi_f32(ru.w) + bf16x2_hi_f32(nhi.y)));
            rv[i] = make_uint4(olo.x, olo.y, ohi.x, ohi.y);
        }
    } else {
        for (uint32_t i = threadIdx.x; i < D; i += blockDim.x) {
            const float n = round_to_bf16_f32((bf16_to_f32(src[i]) * inv_rms) * (1.0f + bf16_to_f32(w[i])));
            res[i] = f32_to_bf16(bf16_to_f32(res[i]) + n);
        }
    }
    __syncthreads();
    glimmer_pdl_signal(pdl_flags);
}

/* ============================================================================
 * 4. Fused Split-GateUp SwiGLU: gate_up[T, 2*I] -> act[T, I]
 * ============================================================================ */

__global__ void __launch_bounds__(kCoreBlock) k_swiglu_split_bf16_vec8(
    const __nv_bfloat16* __restrict__ gate_up,
    __nv_bfloat16* __restrict__ act,
    uint32_t T, uint32_t I,
    uint32_t pdl_flags)
{
    glimmer_pdl_wait(pdl_flags);
    const uint32_t t    = blockIdx.y;
    const uint32_t vdim = I >> 3;
    const uint32_t idx  = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < T && idx < vdim) {
        const __nv_bfloat16* row = gate_up + (uint64_t)t * (2ull * I);
        const uint4 g = reinterpret_cast<const uint4*>(row)[idx];
        const uint4 u = reinterpret_cast<const uint4*>(row + I)[idx];

        auto swiglu_pair = [](uint32_t gp, uint32_t up) -> uint32_t {
            const float s0 = round_to_bf16_f32(glimmer_silu_f32(bf16x2_lo_f32(gp)));
            const float s1 = round_to_bf16_f32(glimmer_silu_f32(bf16x2_hi_f32(gp)));
            const __nv_bfloat162 b = __float22bfloat162_rn(make_float2(
                s0 * bf16x2_lo_f32(up),
                s1 * bf16x2_hi_f32(up)));
            return *reinterpret_cast<const uint32_t*>(&b);
        };

        const uint4 out_v = make_uint4(
            swiglu_pair(g.x, u.x),
            swiglu_pair(g.y, u.y),
            swiglu_pair(g.z, u.z),
            swiglu_pair(g.w, u.w));
        reinterpret_cast<uint4*>(act + (uint64_t)t * I)[idx] = out_v;
    }
    __syncthreads();
    glimmer_pdl_signal(pdl_flags);
}

__global__ void __launch_bounds__(kCoreBlock) k_swiglu_split_bf16_scalar(
    const __nv_bfloat16* __restrict__ gate_up,
    __nv_bfloat16* __restrict__ act,
    uint32_t T, uint32_t I,
    uint32_t pdl_flags)
{
    glimmer_pdl_wait(pdl_flags);
    const uint32_t t = blockIdx.y;
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < T && i < I) {
        const __nv_bfloat16* row = gate_up + (uint64_t)t * (2ull * I);
        const float g = bf16_to_f32(row[i]);
        const float u = bf16_to_f32(row[I + i]);
        const float s = round_to_bf16_f32(glimmer_silu_f32(g));
        act[(uint64_t)t * I + i] = f32_to_bf16(s * u);
    }
    __syncthreads();
    glimmer_pdl_signal(pdl_flags);
}

/* ============================================================================
 * 5. Coalesced SM121 BF16 GEMV / Small-M Matmul (M = 1..4)
 *    8 warps per CTA (256 threads) = 8 output rows per CTA.
 *    Streams W with L1::no_allocate + L2::evict_first; keeps X hot in L1.
 * ============================================================================ */

template <int M_VAL, bool OUT_F32>
__global__ void __launch_bounds__(256) k_bf16_gemv_vec8(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    void* __restrict__ Y,
    uint32_t N, uint32_t K,
    uint32_t pdl_flags)
{
    glimmer_pdl_wait(pdl_flags);
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t row     = blockIdx.x * 8u + warp_id;
    if (row < N) {
        const uint32_t vdim   = K >> 3;
        const uint64_t l2_pol = l2_evict_first_policy();
        const uint4* w_row    = reinterpret_cast<const uint4*>(W + (uint64_t)row * K);
        const uint4* x_base   = reinterpret_cast<const uint4*>(X);

        float acc0 = 0.0f;
        float acc1 = 0.0f;
        float acc2 = 0.0f;
        float acc3 = 0.0f;

        for (uint32_t i = lane; i < vdim; i += 32u) {
            const uint4 wv = glimmer_ld_weight_u4(w_row + i, l2_pol);
            acc0 = glimmer_bf16x8_fma_f32(acc0, x_base[i], wv);
            if constexpr (M_VAL >= 2) acc1 = glimmer_bf16x8_fma_f32(acc1, x_base[(uint64_t)vdim + i], wv);
            if constexpr (M_VAL >= 3) acc2 = glimmer_bf16x8_fma_f32(acc2, x_base[(uint64_t)2u * vdim + i], wv);
            if constexpr (M_VAL >= 4) acc3 = glimmer_bf16x8_fma_f32(acc3, x_base[(uint64_t)3u * vdim + i], wv);
        }

        acc0 = warp_sum(acc0);
        if constexpr (M_VAL >= 2) acc1 = warp_sum(acc1);
        if constexpr (M_VAL >= 3) acc2 = warp_sum(acc2);
        if constexpr (M_VAL >= 4) acc3 = warp_sum(acc3);

        if (lane == 0u) {
            if constexpr (OUT_F32) {
                float* out = reinterpret_cast<float*>(Y);
                out[row] = acc0;
                if constexpr (M_VAL >= 2) out[(uint64_t)N + row]      = acc1;
                if constexpr (M_VAL >= 3) out[(uint64_t)2u * N + row] = acc2;
                if constexpr (M_VAL >= 4) out[(uint64_t)3u * N + row] = acc3;
            } else {
                __nv_bfloat16* out = reinterpret_cast<__nv_bfloat16*>(Y);
                out[row] = f32_to_bf16(acc0);
                if constexpr (M_VAL >= 2) out[(uint64_t)N + row]      = f32_to_bf16(acc1);
                if constexpr (M_VAL >= 3) out[(uint64_t)2u * N + row] = f32_to_bf16(acc2);
                if constexpr (M_VAL >= 4) out[(uint64_t)3u * N + row] = f32_to_bf16(acc3);
            }
        }
    }
    __syncthreads();
    glimmer_pdl_signal(pdl_flags);
}

/* 1-pass BF16 GEMV for M in {5..8} (reads W once across all M tokens; CUDA-graph safe, 0 cuBLAS). */
template <bool OUT_F32>
__global__ void __launch_bounds__(256) k_bf16_gemv_vec8_m58(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    void* __restrict__ Y,
    uint32_t M, uint32_t N, uint32_t K,
    uint32_t pdl_flags)
{
    glimmer_pdl_wait(pdl_flags);
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t row     = blockIdx.x * 8u + warp_id;
    if (row < N) {
        const uint32_t vdim   = K >> 3;
        const uint64_t l2_pol = l2_evict_first_policy();
        const uint4* w_row    = reinterpret_cast<const uint4*>(W + (uint64_t)row * K);
        const uint4* x_base   = reinterpret_cast<const uint4*>(X);

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

        for (uint32_t i = lane; i < vdim; i += 32u) {
            const uint4 wv = glimmer_ld_weight_u4(w_row + i, l2_pol);
            a0 = glimmer_bf16x8_fma_f32(a0, x_base[i], wv);
            a1 = glimmer_bf16x8_fma_f32(a1, x_base[(uint64_t)1u * vdim + i], wv);
            a2 = glimmer_bf16x8_fma_f32(a2, x_base[(uint64_t)2u * vdim + i], wv);
            a3 = glimmer_bf16x8_fma_f32(a3, x_base[(uint64_t)3u * vdim + i], wv);
            a4 = glimmer_bf16x8_fma_f32(a4, x_base[(uint64_t)4u * vdim + i], wv);
            if (M >= 6u) a5 = glimmer_bf16x8_fma_f32(a5, x_base[(uint64_t)5u * vdim + i], wv);
            if (M >= 7u) a6 = glimmer_bf16x8_fma_f32(a6, x_base[(uint64_t)6u * vdim + i], wv);
            if (M >= 8u) a7 = glimmer_bf16x8_fma_f32(a7, x_base[(uint64_t)7u * vdim + i], wv);
        }

        a0 = warp_sum(a0); a1 = warp_sum(a1); a2 = warp_sum(a2); a3 = warp_sum(a3);
        a4 = warp_sum(a4);
        if (M >= 6u) a5 = warp_sum(a5);
        if (M >= 7u) a6 = warp_sum(a6);
        if (M >= 8u) a7 = warp_sum(a7);

        if (lane == 0u) {
            if constexpr (OUT_F32) {
                float* out = reinterpret_cast<float*>(Y);
                out[(uint64_t)0u * N + row] = a0;
                out[(uint64_t)1u * N + row] = a1;
                out[(uint64_t)2u * N + row] = a2;
                out[(uint64_t)3u * N + row] = a3;
                out[(uint64_t)4u * N + row] = a4;
                if (M >= 6u) out[(uint64_t)5u * N + row] = a5;
                if (M >= 7u) out[(uint64_t)6u * N + row] = a6;
                if (M >= 8u) out[(uint64_t)7u * N + row] = a7;
            } else {
                __nv_bfloat16* out = reinterpret_cast<__nv_bfloat16*>(Y);
                out[(uint64_t)0u * N + row] = f32_to_bf16(a0);
                out[(uint64_t)1u * N + row] = f32_to_bf16(a1);
                out[(uint64_t)2u * N + row] = f32_to_bf16(a2);
                out[(uint64_t)3u * N + row] = f32_to_bf16(a3);
                out[(uint64_t)4u * N + row] = f32_to_bf16(a4);
                if (M >= 6u) out[(uint64_t)5u * N + row] = f32_to_bf16(a5);
                if (M >= 7u) out[(uint64_t)6u * N + row] = f32_to_bf16(a6);
                if (M >= 8u) out[(uint64_t)7u * N + row] = f32_to_bf16(a7);
            }
        }
    }
    __syncthreads();
    glimmer_pdl_signal(pdl_flags);
}

/* ============================================================================
 * 5a2. High-SOL SM121 BF16 Tensor-Core GEMM for M in {5..16} (K % 256 == 0)
 *      128 threads/CTA (4 K-warps), 16 output rows/CTA, 256-bit LDG.256 weight
 *      streaming (1x weight read across all M tokens!), zero bank conflicts.
 * ============================================================================ */

template <bool M_HI, bool OUT_F32>
__global__ void __launch_bounds__(128) k_bf16_gemm_tc_m16(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    void* __restrict__ Y,
    uint32_t M, uint32_t N, uint32_t K,
    uint32_t pdl_flags)
{
    constexpr uint32_t M_SLOTS = M_HI ? 16u : 8u;
    __shared__ union {
        uint2 s_x[4][M_SLOTS][17];
        float s_red[4][16][M_SLOTS];
    } sm;

    const uint32_t tid      = threadIdx.x;
    const uint32_t kw       = tid >> 5;
    const uint32_t lane     = tid & 31u;
    const uint32_t g        = lane >> 2;
    const uint32_t t        = lane & 3u;
    const uint32_t r_base   = blockIdx.x * 16u;
    const uint32_t r0       = r_base + g;
    const uint32_t r1       = r0 + 8u;
    const bool     valid_r0 = (r0 < N);
    const bool     valid_r1 = (r1 < N);
    const uint64_t l2_pol   = l2_evict_first_policy();

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;

    /* Prefetch first 256-bit weight tile before PDL wait to overlap upstream norm/SwiGLU. */
    const uint32_t k0_first = kw * 64u;
    uint4 w0a{}, w0b{}, w1a{}, w1b{};
    if (k0_first < K) {
        const uint32_t k_lane = k0_first + t * 16u;
        if (valid_r0) ld_evict_first_256b_u8(W + (uint64_t)r0 * K + k_lane, l2_pol, w0a, w0b);
        if (valid_r1) ld_evict_first_256b_u8(W + (uint64_t)r1 * K + k_lane, l2_pol, w1a, w1b);
    }
    glimmer_pdl_wait(pdl_flags);

    const uint32_t lx_tok_off = lane >> 3; /* 0..3 */
    const uint32_t lx_v       = lane & 7u; /* 0..7 (8 BF16s per uint4 = 64 BF16s/tok) */

    for (uint32_t k0 = k0_first; k0 < K; k0 += 256u) {
        if (k0 != k0_first) {
            const uint32_t k_lane = k0 + t * 16u;
            if (valid_r0) ld_evict_first_256b_u8(W + (uint64_t)r0 * K + k_lane, l2_pol, w0a, w0b);
            if (valid_r1) ld_evict_first_256b_u8(W + (uint64_t)r1 * K + k_lane, l2_pol, w1a, w1b);
        }

        #pragma unroll
        for (uint32_t tb = 0u; tb < M_SLOTS; tb += 4u) {
            const uint32_t tok = tb + lx_tok_off;
            const uint4 xv = (tok < M)
                ? reinterpret_cast<const uint4*>(X + (uint64_t)tok * K + k0)[lx_v]
                : make_uint4(0u, 0u, 0u, 0u);
            sm.s_x[kw][tok][lx_v * 2u + 0u] = make_uint2(xv.x, xv.y);
            sm.s_x[kw][tok][lx_v * 2u + 1u] = make_uint2(xv.z, xv.w);
        }
        __syncwarp();

        const uint32_t c_base = t * 4u;
        const uint2 x0 = sm.s_x[kw][g][c_base + 0u];
        const uint2 x1 = sm.s_x[kw][g][c_base + 1u];
        const uint2 x2 = sm.s_x[kw][g][c_base + 2u];
        const uint2 x3 = sm.s_x[kw][g][c_base + 3u];
        mma_m16n8k16_bf16_f32(d0, d1, d2, d3, w0a.x, w1a.x, w0a.y, w1a.y, x0.x, x0.y);
        mma_m16n8k16_bf16_f32(d0, d1, d2, d3, w0a.z, w1a.z, w0a.w, w1a.w, x1.x, x1.y);
        mma_m16n8k16_bf16_f32(d0, d1, d2, d3, w0b.x, w1b.x, w0b.y, w1b.y, x2.x, x2.y);
        mma_m16n8k16_bf16_f32(d0, d1, d2, d3, w0b.z, w1b.z, w0b.w, w1b.w, x3.x, x3.y);

        if constexpr (M_HI) {
            const uint2 y0 = sm.s_x[kw][8u + g][c_base + 0u];
            const uint2 y1 = sm.s_x[kw][8u + g][c_base + 1u];
            const uint2 y2 = sm.s_x[kw][8u + g][c_base + 2u];
            const uint2 y3 = sm.s_x[kw][8u + g][c_base + 3u];
            mma_m16n8k16_bf16_f32(e0, e1, e2, e3, w0a.x, w1a.x, w0a.y, w1a.y, y0.x, y0.y);
            mma_m16n8k16_bf16_f32(e0, e1, e2, e3, w0a.z, w1a.z, w0a.w, w1a.w, y1.x, y1.y);
            mma_m16n8k16_bf16_f32(e0, e1, e2, e3, w0b.x, w1b.x, w0b.y, w1b.y, y2.x, y2.y);
            mma_m16n8k16_bf16_f32(e0, e1, e2, e3, w0b.z, w1b.z, w0b.w, w1b.w, y3.x, y3.y);
        }
        __syncwarp();
    }
    __syncthreads();

    sm.s_red[kw][g][2u * t]           = d0;
    sm.s_red[kw][g][2u * t + 1u]      = d1;
    sm.s_red[kw][g + 8u][2u * t]      = d2;
    sm.s_red[kw][g + 8u][2u * t + 1u] = d3;
    if constexpr (M_HI) {
        sm.s_red[kw][g][8u + 2u * t]           = e0;
        sm.s_red[kw][g][8u + 2u * t + 1u]      = e1;
        sm.s_red[kw][g + 8u][8u + 2u * t]      = e2;
        sm.s_red[kw][g + 8u][8u + 2u * t + 1u] = e3;
    }
    __syncthreads();

    const uint32_t r_loc = tid >> 3;
    const uint32_t tok0  = tid & 7u;
    const uint32_t r     = r_base + r_loc;
    if (r < N) {
        if (tok0 < M) {
            const float sum0 = sm.s_red[0][r_loc][tok0] + sm.s_red[1][r_loc][tok0] +
                               sm.s_red[2][r_loc][tok0] + sm.s_red[3][r_loc][tok0];
            if constexpr (OUT_F32) {
                reinterpret_cast<float*>(Y)[(uint64_t)tok0 * N + r] = sum0;
            } else {
                reinterpret_cast<__nv_bfloat16*>(Y)[(uint64_t)tok0 * N + r] = f32_to_bf16(sum0);
            }
        }
        if constexpr (M_HI) {
            const uint32_t tok1 = tok0 + 8u;
            if (tok1 < M) {
                const float sum1 = sm.s_red[0][r_loc][tok1] + sm.s_red[1][r_loc][tok1] +
                                   sm.s_red[2][r_loc][tok1] + sm.s_red[3][r_loc][tok1];
                if constexpr (OUT_F32) {
                    reinterpret_cast<float*>(Y)[(uint64_t)tok1 * N + r] = sum1;
                } else {
                    reinterpret_cast<__nv_bfloat16*>(Y)[(uint64_t)tok1 * N + r] = f32_to_bf16(sum1);
                }
            }
        }
    }
    __syncthreads();
    glimmer_pdl_signal(pdl_flags);
}

template <bool OUT_F32>
__global__ void __launch_bounds__(256) k_bf16_gemv_scalar(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    void* __restrict__ Y,
    uint32_t M, uint32_t N, uint32_t K)
{
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t row     = blockIdx.x * 8u + warp_id;
    const uint32_t m       = blockIdx.y;
    if (row >= N || m >= M) return;

    const __nv_bfloat16* w_row = W + (uint64_t)row * K;
    const __nv_bfloat16* x_row = X + (uint64_t)m * K;
    float acc = 0.0f;
    for (uint32_t k = lane; k < K; k += 32u) {
        acc = fmaf(bf16_to_f32(x_row[k]), bf16_to_f32(w_row[k]), acc);
    }
    acc = warp_sum(acc);
    if (lane == 0u) {
        if constexpr (OUT_F32) {
            reinterpret_cast<float*>(Y)[(uint64_t)m * N + row] = acc;
        } else {
            reinterpret_cast<__nv_bfloat16*>(Y)[(uint64_t)m * N + row] = f32_to_bf16(acc);
        }
    }
}

/* ============================================================================
 * 5b. High-SOL SM121 ModelOpt NVFP4 GEMV / Small-M Matmul (M = 1..8)
 *     - M == 1 (K % 64 == 0): 2 rows/warp (16 rows/CTA), LDG.256 (32B = 64 FP4
 *       weights = 4 block-16s per lane) with L1::no_allocate + L2::evict_first +
 *       Seppia-style PDL weight prefetch overlapping upstream RMSNorm/SwiGLU!
 *     - M == 2..4 & 5..8 (K % 64 == 0): 1 row/warp (8 rows/CTA), LDG.256
 *       1-pass weight streaming across all M tokens.
 *     - Fallback vec32 / blk16 for non-64-aligned synthetic K.
 * ============================================================================ */

template <bool OUT_F32>
__global__ void __launch_bounds__(256) k_nvfp4_gemv_m1_vec64(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W_packed,
    const uint8_t* __restrict__ W_scale,
    float scale2,
    const float* __restrict__ row_scale2,
    void* __restrict__ Y,
    uint32_t N, uint32_t K,
    uint32_t pdl_flags)
{
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t row0    = blockIdx.x * 16u + warp_id * 2u;
    const uint32_t row1    = row0 + 1u;

    const uint32_t  n_blk64    = K >> 6; /* 32B packed = 64 FP4 weights = 4 block-16s */
    const uint64_t  row_w_step = (uint64_t)(K >> 1);
    const uint64_t  l2_pol     = l2_evict_first_policy();
    const bool      has_r0     = (row0 < N);
    const bool      has_r1     = (row1 < N);

    const uint8_t*  w_row0 = W_packed + (uint64_t)row0 * row_w_step;
    const uint32_t* s_row0 = reinterpret_cast<const uint32_t*>(W_scale) + (uint64_t)row0 * n_blk64;

    /* Overlap first 256-bit weight burst with upstream norm/SwiGLU tail via SM121 PDL. */
    uint4    w0a{}, w0b{}, w1a{}, w1b{};
    uint32_t s0_u32 = 0u, s1_u32 = 0u;
    if (has_r0 && lane < n_blk64) {
        ld_evict_first_256b_u8(w_row0 + (uint64_t)lane * 32u, l2_pol, w0a, w0b);
        s0_u32 = ld_evict_first_u32(s_row0 + lane, l2_pol);
        if (has_r1) {
            ld_evict_first_256b_u8(w_row0 + row_w_step + (uint64_t)lane * 32u, l2_pol, w1a, w1b);
            s1_u32 = ld_evict_first_u32(s_row0 + n_blk64 + lane, l2_pol);
        }
    }

    glimmer_pdl_wait(pdl_flags);

    if (has_r0) {
        const uint4* x_base = reinterpret_cast<const uint4*>(X);
        float acc0 = 0.0f;
        float acc1 = 0.0f;

        auto dot_blk64_pair = [&](const uint4& p0a, const uint4& p0b,
                                  const uint4& p1a, const uint4& p1b,
                                  uint32_t cs0, uint32_t cs1, uint32_t blk) {
            const uint32_t x0 = blk << 3;
            auto blk16 = [&](uint32_t a0, uint32_t b0, uint32_t a1, uint32_t b1,
                             uint32_t xi, uint8_t sc0_b, uint8_t sc1_b) {
                float d0 = 0.0f, d1 = 0.0f;
                {
                    const uint4 xa = x_base[xi + 0u];
                    d0 = glimmer_e2m1x8_bf16x8_fma(d0, a0, xa);
                    if (has_r1) d1 = glimmer_e2m1x8_bf16x8_fma(d1, a1, xa);
                }
                {
                    const uint4 xb = x_base[xi + 1u];
                    d0 = glimmer_e2m1x8_bf16x8_fma(d0, b0, xb);
                    if (has_r1) d1 = glimmer_e2m1x8_bf16x8_fma(d1, b1, xb);
                }
                acc0 = fmaf(d0, e4m3_to_f32(sc0_b), acc0);
                if (has_r1) acc1 = fmaf(d1, e4m3_to_f32(sc1_b), acc1);
            };
            blk16(p0a.x, p0a.y, p1a.x, p1a.y, x0 + 0u, (uint8_t)(cs0),       (uint8_t)(cs1));
            blk16(p0a.z, p0a.w, p1a.z, p1a.w, x0 + 2u, (uint8_t)(cs0 >> 8),  (uint8_t)(cs1 >> 8));
            blk16(p0b.x, p0b.y, p1b.x, p1b.y, x0 + 4u, (uint8_t)(cs0 >> 16), (uint8_t)(cs1 >> 16));
            blk16(p0b.z, p0b.w, p1b.z, p1b.w, x0 + 6u, (uint8_t)(cs0 >> 24), (uint8_t)(cs1 >> 24));
        };

        if (lane < n_blk64) {
            dot_blk64_pair(w0a, w0b, w1a, w1b, s0_u32, s1_u32, lane);
        }
        for (uint32_t blk = lane + 32u; blk < n_blk64; blk += 32u) {
            uint4 lw0a, lw0b, lw1a{}, lw1b{};
            ld_evict_first_256b_u8(w_row0 + (uint64_t)blk * 32u, l2_pol, lw0a, lw0b);
            const uint32_t ls0 = ld_evict_first_u32(s_row0 + blk, l2_pol);
            uint32_t ls1 = 0u;
            if (has_r1) {
                ld_evict_first_256b_u8(w_row0 + row_w_step + (uint64_t)blk * 32u, l2_pol, lw1a, lw1b);
                ls1 = ld_evict_first_u32(s_row0 + n_blk64 + blk, l2_pol);
            }
            dot_blk64_pair(lw0a, lw0b, lw1a, lw1b, ls0, ls1, blk);
        }

        const float s2_0 = (row_scale2 != nullptr) ? row_scale2[row0] : scale2;
        acc0 = warp_sum(acc0) * s2_0;
        if (has_r1) {
            const float s2_1 = (row_scale2 != nullptr) ? row_scale2[row1] : scale2;
            acc1 = warp_sum(acc1) * s2_1;
        }

        if (lane == 0u) {
            if constexpr (OUT_F32) {
                float* out = reinterpret_cast<float*>(Y);
                out[row0] = acc0;
                if (has_r1) out[row1] = acc1;
            } else {
                __nv_bfloat16* out = reinterpret_cast<__nv_bfloat16*>(Y);
                out[row0] = f32_to_bf16(acc0);
                if (has_r1) out[row1] = f32_to_bf16(acc1);
            }
        }
    }
    __syncthreads();
    glimmer_pdl_signal(pdl_flags);
}

template <int M_VAL, bool OUT_F32>
__global__ void __launch_bounds__(256) k_nvfp4_gemv_vec64(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W_packed,
    const uint8_t* __restrict__ W_scale,
    float scale2,
    const float* __restrict__ row_scale2,
    void* __restrict__ Y,
    uint32_t N, uint32_t K,
    uint32_t pdl_flags)
{
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t row     = blockIdx.x * 8u + warp_id;

    const uint32_t  n_blk64 = K >> 6;
    const uint32_t  vdim    = K >> 3;
    const uint64_t  l2_pol  = l2_evict_first_policy();
    const uint8_t*  w_row   = W_packed + (uint64_t)row * (K >> 1);
    const uint32_t* s_row   = reinterpret_cast<const uint32_t*>(W_scale) + (uint64_t)row * n_blk64;

    glimmer_pdl_wait(pdl_flags);

    if (row < N) {
        const uint4* x_base = reinterpret_cast<const uint4*>(X);
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

        auto accum_blk16 = [&](uint32_t pa, uint32_t pb, uint32_t x_idx, float sc) {
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            glimmer_e2m1x8_bf16x8_multi_fma<M_VAL>(pa, x_base, (uint64_t)vdim, x_idx + 0u, d0, d1, d2, d3);
            glimmer_e2m1x8_bf16x8_multi_fma<M_VAL>(pb, x_base, (uint64_t)vdim, x_idx + 1u, d0, d1, d2, d3);
            acc0 = fmaf(d0, sc, acc0);
            if constexpr (M_VAL >= 2) acc1 = fmaf(d1, sc, acc1);
            if constexpr (M_VAL >= 3) acc2 = fmaf(d2, sc, acc2);
            if constexpr (M_VAL >= 4) acc3 = fmaf(d3, sc, acc3);
        };

        for (uint32_t blk = lane; blk < n_blk64; blk += 32u) {
            uint4 wa, wb;
            ld_evict_first_256b_u8(w_row + (uint64_t)blk * 32u, l2_pol, wa, wb);
            const float4   sc = e4m3x4_to_f32x4(ld_evict_first_u32(s_row + blk, l2_pol));
            const uint32_t x0 = blk << 3;
            accum_blk16(wa.x, wa.y, x0 + 0u, sc.x);
            accum_blk16(wa.z, wa.w, x0 + 2u, sc.y);
            accum_blk16(wb.x, wb.y, x0 + 4u, sc.z);
            accum_blk16(wb.z, wb.w, x0 + 6u, sc.w);
        }

        const float s2 = (row_scale2 != nullptr) ? row_scale2[row] : scale2;
        acc0 = warp_sum(acc0) * s2;
        if constexpr (M_VAL >= 2) acc1 = warp_sum(acc1) * s2;
        if constexpr (M_VAL >= 3) acc2 = warp_sum(acc2) * s2;
        if constexpr (M_VAL >= 4) acc3 = warp_sum(acc3) * s2;

        if (lane == 0u) {
            if constexpr (OUT_F32) {
                float* out = reinterpret_cast<float*>(Y);
                out[row] = acc0;
                if constexpr (M_VAL >= 2) out[(uint64_t)N + row]      = acc1;
                if constexpr (M_VAL >= 3) out[(uint64_t)2u * N + row] = acc2;
                if constexpr (M_VAL >= 4) out[(uint64_t)3u * N + row] = acc3;
            } else {
                __nv_bfloat16* out = reinterpret_cast<__nv_bfloat16*>(Y);
                out[row] = f32_to_bf16(acc0);
                if constexpr (M_VAL >= 2) out[(uint64_t)N + row]      = f32_to_bf16(acc1);
                if constexpr (M_VAL >= 3) out[(uint64_t)2u * N + row] = f32_to_bf16(acc2);
                if constexpr (M_VAL >= 4) out[(uint64_t)3u * N + row] = f32_to_bf16(acc3);
            }
        }
    }
    __syncthreads();
    glimmer_pdl_signal(pdl_flags);
}

/* 1-pass streaming NVFP4 GEMV for serving decode M in {5..8} (1x weight read, REG <= 64, STACK:0). */
template <bool OUT_F32>
__global__ void __launch_bounds__(256) k_nvfp4_gemv_vec64_m58(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W_packed,
    const uint8_t* __restrict__ W_scale,
    float scale2,
    const float* __restrict__ row_scale2,
    void* __restrict__ Y,
    uint32_t M, uint32_t N, uint32_t K,
    uint32_t pdl_flags)
{
    glimmer_pdl_wait(pdl_flags);
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t row     = blockIdx.x * 8u + warp_id;

    if (row < N) {
        const uint32_t  n_blk32 = K >> 5;
        const uint32_t  vdim    = K >> 3;
        const uint64_t  l2_pol  = l2_evict_first_policy();
        const uint4*    w_row   = reinterpret_cast<const uint4*>(W_packed) + (uint64_t)row * n_blk32;
        const uint16_t* s_row   = reinterpret_cast<const uint16_t*>(W_scale) + (uint64_t)row * n_blk32;
        const uint4*    x_base  = reinterpret_cast<const uint4*>(X);

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

        auto dot_tok = [&](uint32_t pa, uint32_t pb, uint32_t m_idx, uint32_t x_idx, float sc, float& acc) {
            const uint4* xm = x_base + (uint64_t)m_idx * vdim + x_idx;
            float d = 0.0f;
            d = glimmer_e2m1x8_bf16x8_fma(d, pa, xm[0]);
            d = glimmer_e2m1x8_bf16x8_fma(d, pb, xm[1]);
            acc = fmaf(d, sc, acc);
        };

        auto accum_blk16 = [&](uint32_t pa, uint32_t pb, uint32_t x_idx, float sc) {
            dot_tok(pa, pb, 0u, x_idx, sc, a0);
            dot_tok(pa, pb, 1u, x_idx, sc, a1);
            dot_tok(pa, pb, 2u, x_idx, sc, a2);
            dot_tok(pa, pb, 3u, x_idx, sc, a3);
            dot_tok(pa, pb, 4u, x_idx, sc, a4);
            if (M >= 6u) dot_tok(pa, pb, 5u, x_idx, sc, a5);
            if (M >= 7u) dot_tok(pa, pb, 6u, x_idx, sc, a6);
            if (M >= 8u) dot_tok(pa, pb, 7u, x_idx, sc, a7);
        };

        for (uint32_t blk = lane; blk < n_blk32; blk += 32u) {
            const uint4    w4 = glimmer_ld_weight_u4(w_row + blk, l2_pol);
            const float2   sc = fp8x2_to_f32x2(s_row[blk]);
            const uint32_t x0 = blk << 2;
            accum_blk16(w4.x, w4.y, x0 + 0u, sc.x);
            accum_blk16(w4.z, w4.w, x0 + 2u, sc.y);
        }

        const float s2 = (row_scale2 != nullptr) ? row_scale2[row] : scale2;
        a0 = warp_sum(a0) * s2; a1 = warp_sum(a1) * s2;
        a2 = warp_sum(a2) * s2; a3 = warp_sum(a3) * s2;
        a4 = warp_sum(a4) * s2;
        if (M >= 6u) a5 = warp_sum(a5) * s2;
        if (M >= 7u) a6 = warp_sum(a6) * s2;
        if (M >= 8u) a7 = warp_sum(a7) * s2;

        if (lane == 0u) {
            if constexpr (OUT_F32) {
                float* out = reinterpret_cast<float*>(Y);
                out[(uint64_t)0u * N + row] = a0; out[(uint64_t)1u * N + row] = a1;
                out[(uint64_t)2u * N + row] = a2; out[(uint64_t)3u * N + row] = a3;
                out[(uint64_t)4u * N + row] = a4;
                if (M >= 6u) out[(uint64_t)5u * N + row] = a5;
                if (M >= 7u) out[(uint64_t)6u * N + row] = a6;
                if (M >= 8u) out[(uint64_t)7u * N + row] = a7;
            } else {
                __nv_bfloat16* out = reinterpret_cast<__nv_bfloat16*>(Y);
                out[(uint64_t)0u * N + row] = f32_to_bf16(a0); out[(uint64_t)1u * N + row] = f32_to_bf16(a1);
                out[(uint64_t)2u * N + row] = f32_to_bf16(a2); out[(uint64_t)3u * N + row] = f32_to_bf16(a3);
                out[(uint64_t)4u * N + row] = f32_to_bf16(a4);
                if (M >= 6u) out[(uint64_t)5u * N + row] = f32_to_bf16(a5);
                if (M >= 7u) out[(uint64_t)6u * N + row] = f32_to_bf16(a6);
                if (M >= 8u) out[(uint64_t)7u * N + row] = f32_to_bf16(a7);
            }
        }
    }
    __syncthreads();
    glimmer_pdl_signal(pdl_flags);
}

/* ============================================================================
 * 5b2. High-SOL SM121 W4A16_NVFP4 Tensor-Core GEMM for M in {5..16} (K % 256 == 0)
 *      - 128 threads/CTA (2 N-warps x 2 K-warps), 32 output rows/CTA, 256-bit
 *        LDG.256 weight streaming (reads W_packed + W_scale ONCE across all M <= 16).
 *      - Warps sharing the same K-slice share one swizzled s_x[kw][M_SLOTS][64]
 *        tile -> cuts SMEM in HALF (16 KiB for M=9..16, 8 KiB for M=5..8), halves
 *        L2 activation traffic, and enables 4-5 CTAs/SM occupancy (REG <= 96).
 *      - Matches exact W4A16 arithmetic of AR decode. STACK:0 LOCAL:0, CALL.REL == 0.
 * ============================================================================ */

template <bool M_HI>
__device__ __forceinline__ void glimmer_nvfp4_mma_step8(
    float& d0, float& d1, float& d2, float& d3,
    float& e0, float& e1, float& e2, float& e3,
    uint32_t q0, uint32_t q1, uint32_t sc0, uint32_t sc1,
    const uint2* __restrict__ sx_lo,
    const uint2* __restrict__ sx_hi,
    uint32_t g_mod4, uint32_t t, uint32_t p)
{
    uint32_t a0_0, a2_0, a0_1, a2_1, a1_0, a3_0, a1_1, a3_1;
    e2m1x8_scaled_to_bf16x2x4_sm121(q0, sc0, a0_0, a2_0, a0_1, a2_1);
    e2m1x8_scaled_to_bf16x2x4_sm121(q1, sc1, a1_0, a3_0, a1_1, a3_1);

    const uint32_t c0  = t * 16u + p * 2u;
    const uint32_t swz = ((c0 & 48u) >> 2) ^ g_mod4;
    const uint32_t i0  = c0 ^ swz;
    const uint32_t i1  = (c0 + 1u) ^ swz;
    const uint2 xv0 = sx_lo[i0];
    mma_m16n8k16_bf16_f32(d0, d1, d2, d3, a0_0, a1_0, a2_0, a3_0, xv0.x, xv0.y);
    const uint2 xv1 = sx_lo[i1];
    mma_m16n8k16_bf16_f32(d0, d1, d2, d3, a0_1, a1_1, a2_1, a3_1, xv1.x, xv1.y);

    if constexpr (M_HI) {
        const uint2 yv0 = sx_hi[i0];
        mma_m16n8k16_bf16_f32(e0, e1, e2, e3, a0_0, a1_0, a2_0, a3_0, yv0.x, yv0.y);
        const uint2 yv1 = sx_hi[i1];
        mma_m16n8k16_bf16_f32(e0, e1, e2, e3, a0_1, a1_1, a2_1, a3_1, yv1.x, yv1.y);
    }
}

template <bool M_HI, bool OUT_F32>
__global__ void __launch_bounds__(128, 5) k_nvfp4_gemm_tc_m16(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W_packed,
    const uint8_t* __restrict__ W_scale,
    float scale2,
    const float* __restrict__ row_scale2,
    void* __restrict__ Y,
    uint32_t M, uint32_t N, uint32_t K,
    uint32_t pdl_flags)
{
    constexpr uint32_t M_SLOTS = M_HI ? 16u : 8u;
    constexpr uint32_t M_HALF  = M_SLOTS >> 1;
    __shared__ union {
        uint2 s_x[2][M_SLOTS][64];   /* 16,384 B (M_HI) / 8,192 B (!M_HI), bank-conflict-free swizzle */
        float s_red[2][32][M_SLOTS]; /*  4,096 B (M_HI) / 2,048 B (!M_HI) */
    } sm;

    const uint32_t tid      = threadIdx.x;
    const uint32_t warp_id  = tid >> 5;
    const uint32_t nw       = warp_id >> 1; /* 0..1: 16-row N-slice within 32-row CTA */
    const uint32_t kw       = warp_id & 1u; /* 0..1: 256-col K-slice within 512-col step */
    const uint32_t lane     = tid & 31u;
    const uint32_t g        = lane >> 2;
    const uint32_t t        = lane & 3u;
    const uint32_t r_cta    = blockIdx.x * 32u;
    const uint32_t r_base   = r_cta + nw * 16u;
    const uint32_t r0       = r_base + g;
    const uint32_t r1       = r0 + 8u;
    const bool     valid_r0 = (r0 < N);
    const bool     valid_r1 = (r1 < N);

    const uint64_t rb     = static_cast<uint64_t>(K >> 1);
    const uint64_t J      = static_cast<uint64_t>(K >> 4);
    const uint64_t l2_pol = l2_evict_first_policy();

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;

    /* Prefetch first 256-bit weight tile before PDL wait to overlap upstream norm/SwiGLU. */
    const uint32_t k0_first = kw * 256u;
    uint4 q0a{}, q0b{}, q1a{}, q1b{};
    uint32_t s0_u32 = 0u, s1_u32 = 0u;
    if (k0_first < K) {
        const uint32_t k_lane = k0_first + t * 64u;
        if (valid_r0) {
            ld_evict_first_256b_u8(W_packed + (uint64_t)r0 * rb + (k_lane >> 1), l2_pol, q0a, q0b);
            s0_u32 = ld_evict_first_u32(W_scale + (uint64_t)r0 * J + (k_lane >> 4), l2_pol);
        }
        if (valid_r1) {
            ld_evict_first_256b_u8(W_packed + (uint64_t)r1 * rb + (k_lane >> 1), l2_pol, q1a, q1b);
            s1_u32 = ld_evict_first_u32(W_scale + (uint64_t)r1 * J + (k_lane >> 4), l2_pol);
        }
    }
    glimmer_pdl_wait(pdl_flags);

    const uint32_t c_wr       = lane << 1;
    const uint32_t c_swz_base = (c_wr & 48u) >> 2;
    const uint32_t g_mod4     = g & 3u;
    const uint32_t tok_start  = nw * M_HALF;
    const uint2* sx_lo        = sm.s_x[kw][g];
    const uint2* sx_hi        = M_HI ? sm.s_x[kw][8u + g] : nullptr;

    /* All 4 warps iterate k_tile in lockstep (0, 512, 1024, ...) so __syncthreads()
     * is guaranteed uniform even if K % 512 == 256. */
    for (uint32_t k_tile = 0u; k_tile < K; k_tile += 512u) {
        const uint32_t k0 = k_tile + k0_first;
        const bool k_active = (k0 < K);

        if (k_tile != 0u && k_active) {
            const uint32_t k_lane = k0 + t * 64u;
            if (valid_r0) {
                ld_evict_first_256b_u8(W_packed + (uint64_t)r0 * rb + (k_lane >> 1), l2_pol, q0a, q0b);
                s0_u32 = ld_evict_first_u32(W_scale + (uint64_t)r0 * J + (k_lane >> 4), l2_pol);
            }
            if (valid_r1) {
                ld_evict_first_256b_u8(W_packed + (uint64_t)r1 * rb + (k_lane >> 1), l2_pol, q1a, q1b);
                s1_u32 = ld_evict_first_u32(W_scale + (uint64_t)r1 * J + (k_lane >> 4), l2_pol);
            }
        }

        if (k_active) {
            #pragma unroll 4
            for (uint32_t ti = 0u; ti < M_HALF; ++ti) {
                const uint32_t tok = tok_start + ti;
                const uint32_t swz = c_swz_base ^ (tok & 3u);
                const uint4 xv = (tok < M)
                    ? reinterpret_cast<const uint4*>(X + (uint64_t)tok * K + k0)[lane]
                    : make_uint4(0u, 0u, 0u, 0u);
                sm.s_x[kw][tok][c_wr ^ swz]        = make_uint2(xv.x, xv.y);
                sm.s_x[kw][tok][(c_wr + 1u) ^ swz] = make_uint2(xv.z, xv.w);
            }
        }
        __syncthreads();

        if (k_active) {
            uint32_t s0a, s0b, s1a, s1b;
            s0a = e4m3_to_bf16x2_sm121(static_cast<uint8_t>(s0_u32 & 0xFFu));
            s1a = e4m3_to_bf16x2_sm121(static_cast<uint8_t>(s1_u32 & 0xFFu));
            glimmer_nvfp4_mma_step8<M_HI>(d0, d1, d2, d3, e0, e1, e2, e3, q0a.x, q1a.x, s0a, s1a, sx_lo, sx_hi, g_mod4, t, 0u);
            glimmer_nvfp4_mma_step8<M_HI>(d0, d1, d2, d3, e0, e1, e2, e3, q0a.y, q1a.y, s0a, s1a, sx_lo, sx_hi, g_mod4, t, 1u);

            s0b = e4m3_to_bf16x2_sm121(static_cast<uint8_t>((s0_u32 >> 8) & 0xFFu));
            s1b = e4m3_to_bf16x2_sm121(static_cast<uint8_t>((s1_u32 >> 8) & 0xFFu));
            glimmer_nvfp4_mma_step8<M_HI>(d0, d1, d2, d3, e0, e1, e2, e3, q0a.z, q1a.z, s0b, s1b, sx_lo, sx_hi, g_mod4, t, 2u);
            glimmer_nvfp4_mma_step8<M_HI>(d0, d1, d2, d3, e0, e1, e2, e3, q0a.w, q1a.w, s0b, s1b, sx_lo, sx_hi, g_mod4, t, 3u);

            s0a = e4m3_to_bf16x2_sm121(static_cast<uint8_t>((s0_u32 >> 16) & 0xFFu));
            s1a = e4m3_to_bf16x2_sm121(static_cast<uint8_t>((s1_u32 >> 16) & 0xFFu));
            glimmer_nvfp4_mma_step8<M_HI>(d0, d1, d2, d3, e0, e1, e2, e3, q0b.x, q1b.x, s0a, s1a, sx_lo, sx_hi, g_mod4, t, 4u);
            glimmer_nvfp4_mma_step8<M_HI>(d0, d1, d2, d3, e0, e1, e2, e3, q0b.y, q1b.y, s0a, s1a, sx_lo, sx_hi, g_mod4, t, 5u);

            s0b = e4m3_to_bf16x2_sm121(static_cast<uint8_t>((s0_u32 >> 24) & 0xFFu));
            s1b = e4m3_to_bf16x2_sm121(static_cast<uint8_t>((s1_u32 >> 24) & 0xFFu));
            glimmer_nvfp4_mma_step8<M_HI>(d0, d1, d2, d3, e0, e1, e2, e3, q0b.z, q1b.z, s0b, s1b, sx_lo, sx_hi, g_mod4, t, 6u);
            glimmer_nvfp4_mma_step8<M_HI>(d0, d1, d2, d3, e0, e1, e2, e3, q0b.w, q1b.w, s0b, s1b, sx_lo, sx_hi, g_mod4, t, 7u);
        }
        __syncthreads();
    }

    const uint32_t row_off = nw * 16u;
    sm.s_red[kw][row_off + g][2u * t]           = d0;
    sm.s_red[kw][row_off + g][2u * t + 1u]      = d1;
    sm.s_red[kw][row_off + g + 8u][2u * t]      = d2;
    sm.s_red[kw][row_off + g + 8u][2u * t + 1u] = d3;
    if constexpr (M_HI) {
        sm.s_red[kw][row_off + g][8u + 2u * t]           = e0;
        sm.s_red[kw][row_off + g][8u + 2u * t + 1u]      = e1;
        sm.s_red[kw][row_off + g + 8u][8u + 2u * t]      = e2;
        sm.s_red[kw][row_off + g + 8u][8u + 2u * t + 1u] = e3;
    }
    __syncthreads();

    const uint32_t r_loc = tid >> 2; /* 0..31 */
    const uint32_t tok_g = tid & 3u; /* 0..3 */
    const uint32_t r     = r_cta + r_loc;
    if (r < N) {
        const float s2 = (row_scale2 != nullptr) ? row_scale2[r] : scale2;
        #pragma unroll
        for (uint32_t tok = tok_g; tok < M_SLOTS; tok += 4u) {
            if (tok < M) {
                const float sum = (sm.s_red[0][r_loc][tok] + sm.s_red[1][r_loc][tok]) * s2;
                if constexpr (OUT_F32) {
                    reinterpret_cast<float*>(Y)[(uint64_t)tok * N + r] = sum;
                } else {
                    reinterpret_cast<__nv_bfloat16*>(Y)[(uint64_t)tok * N + r] = f32_to_bf16(sum);
                }
            }
        }
    }
    __syncthreads();
    glimmer_pdl_signal(pdl_flags);
}

template <int M_VAL, bool OUT_F32>
__global__ void __launch_bounds__(256) k_nvfp4_gemv_vec32(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W_packed,
    const uint8_t* __restrict__ W_scale,
    float scale2,
    const float* __restrict__ row_scale2,
    void* __restrict__ Y,
    uint32_t N, uint32_t K)
{
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t row     = blockIdx.x * 8u + warp_id;
    if (row >= N) return;

    const uint32_t  n_blk32 = K >> 5; /* 1 uint4 packed = 32 FP4 weights = 2 block-16s */
    const uint32_t  vdim    = K >> 3; /* 1 uint4 BF16   = 8 activations */
    const uint64_t  l2_pol  = l2_evict_first_policy();
    const uint4*    w_row   = reinterpret_cast<const uint4*>(W_packed) + (uint64_t)row * n_blk32;
    const uint16_t* s_row   = reinterpret_cast<const uint16_t*>(W_scale) + (uint64_t)row * n_blk32;
    const uint4*    x_base  = reinterpret_cast<const uint4*>(X);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;

    for (uint32_t blk = lane; blk < n_blk32; blk += 32u) {
        const uint4  w4    = glimmer_ld_weight_u4(w_row + blk, l2_pol);
        const float2 sc    = fp8x2_to_f32x2(s_row[blk]);
        const uint32_t x0  = blk << 2;

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        glimmer_e2m1x8_bf16x8_multi_fma<M_VAL>(w4.x, x_base, (uint64_t)vdim, x0 + 0u, d0, d1, d2, d3);
        glimmer_e2m1x8_bf16x8_multi_fma<M_VAL>(w4.y, x_base, (uint64_t)vdim, x0 + 1u, d0, d1, d2, d3);
        acc0 = fmaf(d0, sc.x, acc0);
        if constexpr (M_VAL >= 2) acc1 = fmaf(d1, sc.x, acc1);
        if constexpr (M_VAL >= 3) acc2 = fmaf(d2, sc.x, acc2);
        if constexpr (M_VAL >= 4) acc3 = fmaf(d3, sc.x, acc3);

        d0 = 0.0f; d1 = 0.0f; d2 = 0.0f; d3 = 0.0f;
        glimmer_e2m1x8_bf16x8_multi_fma<M_VAL>(w4.z, x_base, (uint64_t)vdim, x0 + 2u, d0, d1, d2, d3);
        glimmer_e2m1x8_bf16x8_multi_fma<M_VAL>(w4.w, x_base, (uint64_t)vdim, x0 + 3u, d0, d1, d2, d3);
        acc0 = fmaf(d0, sc.y, acc0);
        if constexpr (M_VAL >= 2) acc1 = fmaf(d1, sc.y, acc1);
        if constexpr (M_VAL >= 3) acc2 = fmaf(d2, sc.y, acc2);
        if constexpr (M_VAL >= 4) acc3 = fmaf(d3, sc.y, acc3);
    }

    const float s2 = (row_scale2 != nullptr) ? row_scale2[row] : scale2;
    acc0 = warp_sum(acc0) * s2;
    if constexpr (M_VAL >= 2) acc1 = warp_sum(acc1) * s2;
    if constexpr (M_VAL >= 3) acc2 = warp_sum(acc2) * s2;
    if constexpr (M_VAL >= 4) acc3 = warp_sum(acc3) * s2;

    if (lane == 0u) {
        if constexpr (OUT_F32) {
            float* out = reinterpret_cast<float*>(Y);
            out[row] = acc0;
            if constexpr (M_VAL >= 2) out[(uint64_t)N + row]      = acc1;
            if constexpr (M_VAL >= 3) out[(uint64_t)2u * N + row] = acc2;
            if constexpr (M_VAL >= 4) out[(uint64_t)3u * N + row] = acc3;
        } else {
            __nv_bfloat16* out = reinterpret_cast<__nv_bfloat16*>(Y);
            out[row] = f32_to_bf16(acc0);
            if constexpr (M_VAL >= 2) out[(uint64_t)N + row]      = f32_to_bf16(acc1);
            if constexpr (M_VAL >= 3) out[(uint64_t)2u * N + row] = f32_to_bf16(acc2);
            if constexpr (M_VAL >= 4) out[(uint64_t)3u * N + row] = f32_to_bf16(acc3);
        }
    }
}

template <bool OUT_F32>
__global__ void __launch_bounds__(256) k_nvfp4_gemv_blk16(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W_packed,
    const uint8_t* __restrict__ W_scale,
    float scale2,
    const float* __restrict__ row_scale2,
    void* __restrict__ Y,
    uint32_t M, uint32_t N, uint32_t K)
{
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t row     = blockIdx.x * 8u + warp_id;
    const uint32_t m       = blockIdx.y;
    if (row >= N || m >= M) return;

    const uint32_t n_blk16 = K >> 4;
    const uint8_t* w_row   = W_packed + (uint64_t)row * (K >> 1);
    const uint8_t* s_row   = W_scale  + (uint64_t)row * n_blk16;
    const __nv_bfloat16* x_row = X + (uint64_t)m * K;

    float acc = 0.0f;
    for (uint32_t b = lane; b < n_blk16; b += 32u) {
        const float sc = e4m3_to_f32(s_row[b]);
        const uint8_t* wb = w_row + (uint64_t)b * 8u;
        const __nv_bfloat16* xb = x_row + (uint64_t)b * 16u;
        float blk_dot = 0.0f;
        #pragma unroll
        for (uint32_t j = 0u; j < 8u; ++j) {
            const float2 w2 = fp4x2_to_f32x2(wb[j]);
            blk_dot = fmaf(w2.x, bf16_to_f32(xb[j * 2u + 0u]), blk_dot);
            blk_dot = fmaf(w2.y, bf16_to_f32(xb[j * 2u + 1u]), blk_dot);
        }
        acc = fmaf(blk_dot, sc, acc);
    }

    const float s2 = (row_scale2 != nullptr) ? row_scale2[row] : scale2;
    acc = warp_sum(acc) * s2;
    if (lane == 0u) {
        if constexpr (OUT_F32) {
            reinterpret_cast<float*>(Y)[(uint64_t)m * N + row] = acc;
        } else {
            reinterpret_cast<__nv_bfloat16*>(Y)[(uint64_t)m * N + row] = f32_to_bf16(acc);
        }
    }
}

/* ============================================================================
 * 5c. Streaming SM121 ModelOpt NVFP4 -> BF16 Tile Dequantization (M > 4 Prefill)
 * ============================================================================ */

__global__ void __launch_bounds__(kCoreBlock) k_dequant_nvfp4_to_bf16_vec16(
    const uint8_t* __restrict__ W_packed,
    const uint8_t* __restrict__ W_scale,
    float scale2,
    const float* __restrict__ row_scale2,
    __nv_bfloat16* __restrict__ dst,
    uint32_t N, uint32_t K)
{
    const uint32_t row = blockIdx.x;
    if (row >= N) return;

    const uint32_t n_blk16 = K >> 4;
    const float    s2      = (row_scale2 != nullptr) ? row_scale2[row] : scale2;
    const uint64_t l2_pol  = l2_evict_first_policy();
    const uint8_t* qrow    = W_packed + (uint64_t)row * (K >> 1);
    const uint8_t* srow    = W_scale  + (uint64_t)row * n_blk16;
    uint4*         drow_v  = reinterpret_cast<uint4*>(dst + (uint64_t)row * K);

    for (uint32_t b = threadIdx.x; b < n_blk16; b += blockDim.x) {
        const uint2 q  = glimmer_ld_weight_u2(qrow + (uint64_t)b * 8u, l2_pol);
        const float sc = e4m3_to_f32(srow[b]) * s2;
        uint32_t w0, w1, w2, w3;

        e2m1x8_to_bf16x2x4_sm121(q.x, w0, w1, w2, w3);
        drow_v[(uint64_t)b * 2u + 0u] = glimmer_pack_bf16x8(
            make_float4(bf16x2_lo_f32(w0) * sc, bf16x2_hi_f32(w0) * sc,
                        bf16x2_lo_f32(w1) * sc, bf16x2_hi_f32(w1) * sc),
            make_float4(bf16x2_lo_f32(w2) * sc, bf16x2_hi_f32(w2) * sc,
                        bf16x2_lo_f32(w3) * sc, bf16x2_hi_f32(w3) * sc));

        e2m1x8_to_bf16x2x4_sm121(q.y, w0, w1, w2, w3);
        drow_v[(uint64_t)b * 2u + 1u] = glimmer_pack_bf16x8(
            make_float4(bf16x2_lo_f32(w0) * sc, bf16x2_hi_f32(w0) * sc,
                        bf16x2_lo_f32(w1) * sc, bf16x2_hi_f32(w1) * sc),
            make_float4(bf16x2_lo_f32(w2) * sc, bf16x2_hi_f32(w2) * sc,
                        bf16x2_lo_f32(w3) * sc, bf16x2_hi_f32(w3) * sc));
    }
}

__global__ void __launch_bounds__(kCoreBlock) k_dequant_nvfp4_to_bf16_scalar(
    const uint8_t* __restrict__ W_packed,
    const uint8_t* __restrict__ W_scale,
    float scale2,
    const float* __restrict__ row_scale2,
    __nv_bfloat16* __restrict__ dst,
    uint32_t N, uint32_t K)
{
    const uint32_t row = blockIdx.x;
    if (row >= N) return;

    const uint32_t half_k  = K >> 1;
    const uint32_t n_blk16 = K >> 4;
    const float    s2      = (row_scale2 != nullptr) ? row_scale2[row] : scale2;
    const uint8_t* qrow    = W_packed + (uint64_t)row * half_k;
    const uint8_t* srow    = W_scale  + (uint64_t)row * n_blk16;
    __nv_bfloat16* drow    = dst      + (uint64_t)row * K;

    for (uint32_t i = threadIdx.x; i < half_k; i += blockDim.x) {
        const float  sc = e4m3_to_f32(srow[i >> 3]) * s2;
        const float2 p  = fp4x2_to_f32x2(qrow[i]);
        drow[i * 2u + 0u] = f32_to_bf16(p.x * sc);
        drow[i * 2u + 1u] = f32_to_bf16(p.y * sc);
    }
}

/* ============================================================================
 * 6. Post-LM-Head Output Multiplier + Final Logit Softcapping
 * ============================================================================ */

__global__ void __launch_bounds__(kCoreBlock) k_logit_scale_softcap_vec4(
    float* __restrict__ logits,
    uint32_t B, uint32_t V,
    float mult, float softcap, float inv_softcap)
{
    const uint32_t b = blockIdx.y;
    if (b >= B) return;
    const uint32_t v4  = V >> 2;
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= v4) return;

    float4* row = reinterpret_cast<float4*>(logits + (uint64_t)b * V);
    float4 v = row[idx];
    v.x *= mult; v.y *= mult; v.z *= mult; v.w *= mult;
    if (softcap > 0.0f) {
        v.x = softcap * glimmer_tanh_f32(v.x * inv_softcap);
        v.y = softcap * glimmer_tanh_f32(v.y * inv_softcap);
        v.z = softcap * glimmer_tanh_f32(v.z * inv_softcap);
        v.w = softcap * glimmer_tanh_f32(v.w * inv_softcap);
    }
    row[idx] = v;
}

__global__ void __launch_bounds__(kCoreBlock) k_logit_scale_softcap_scalar(
    float* __restrict__ logits,
    uint32_t B, uint32_t V,
    float mult, float softcap, float inv_softcap)
{
    const uint32_t b = blockIdx.y;
    if (b >= B) return;
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= V) return;

    const uint64_t off = (uint64_t)b * V + i;
    float v = logits[off] * mult;
    if (softcap > 0.0f) {
        v = softcap * glimmer_tanh_f32(v * inv_softcap);
    }
    logits[off] = v;
}

/* ============================================================================
 * 7. Exact Batched Sampler (Greedy + Temp / Top-K / Top-P / Min-P / Presence)
 * ============================================================================ */

static constexpr uint32_t kSamplerThreads = 256u;

__device__ __forceinline__ uint32_t f32_to_sortable_u32(float v) {
    const uint32_t u = __float_as_uint(v);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

__device__ __forceinline__ float sortable_u32_to_f32(uint32_t k) {
    const uint32_t u = (k & 0x80000000u) ? (k ^ 0x80000000u) : ~k;
    return __uint_as_float(u);
}

/* Philox-4x32-10 PRNG returning uniform float strictly in (0, 1). */
__device__ __forceinline__ float philox_u01(uint64_t seed, uint64_t counter, uint32_t salt) {
    uint32_t k0 = (uint32_t)(seed & 0xffffffffull);
    uint32_t k1 = (uint32_t)(seed >> 32);
    uint32_t c0 = (uint32_t)(counter & 0xffffffffull);
    uint32_t c1 = (uint32_t)(counter >> 32);
    uint32_t c2 = salt;
    uint32_t c3 = 0x9E3779B9u;
    #pragma unroll
    for (int r = 0; r < 10; ++r) {
        const uint64_t p0 = (uint64_t)0xD2511F53u * (uint64_t)c0;
        const uint64_t p1 = (uint64_t)0xCD9E8D57u * (uint64_t)c2;
        const uint32_t hi0 = (uint32_t)(p0 >> 32);
        const uint32_t lo0 = (uint32_t)(p0 & 0xffffffffull);
        const uint32_t hi1 = (uint32_t)(p1 >> 32);
        const uint32_t lo1 = (uint32_t)(p1 & 0xffffffffull);
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    const uint32_t m = (c0 >> 8); /* [0, 16777215] */
    const float u = (float)(m + 1u) * (1.0f / 16777218.0f);
    return fminf(fmaxf(u, 5.9604645e-8f), 0.99999988f);
}

__device__ __forceinline__ float read_adj_logit(
    const float* __restrict__ row,
    const uint32_t* __restrict__ seen_mask,
    bool use_presence,
    float presence_penalty,
    uint32_t i)
{
    float lv = row[i];
    if (use_presence && ((seen_mask[i >> 5] >> (i & 31u)) & 1u)) {
        lv -= presence_penalty;
    }
    return lv;
}

struct SamplerSmem {
    float    val[8];
    int32_t  idx[8];
    uint32_t prefix;
    uint32_t rem_k;
    uint32_t strict_above;
    uint32_t bin_cnt;
    float    target_mass;
    union {
        uint32_t hist_u32[2048];
        float    hist_f32[2048];
    } u;
};

__global__ void __launch_bounds__(kSamplerThreads) k_sample_tokens(
    const float* __restrict__ logits_fp32,
    uint32_t B, uint32_t V,
    const GlimmerSamplingParams* __restrict__ d_params,
    int32_t* __restrict__ d_out_tokens,
    uint32_t* __restrict__ d_seen_masks,
    const uint32_t* __restrict__ d_slot_ids,
    uint32_t mask_words)
{
    const uint32_t b = blockIdx.x;
    if (b >= B) return;

    const float* row = logits_fp32 + (uint64_t)b * V;
    const GlimmerSamplingParams sp = d_params ? d_params[b] : GlimmerSamplingParams{};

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

    const bool use_presence = (slot_mask != nullptr) && (sp.presence_penalty != 0.0f);
    __shared__ SamplerSmem smem;

    /* Pass 1: find exact max_logit & lowest-index argmax */
    float   local_max = -FLT_MAX;
    int32_t local_arg = 0;
    for (uint32_t i = threadIdx.x; i < V; i += blockDim.x) {
        const float lv = read_adj_logit(row, slot_mask, use_presence, sp.presence_penalty, i);
        if (lv > local_max || (lv == local_max && (int32_t)i < local_arg)) {
            local_max = lv;
            local_arg = (int32_t)i;
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float   ov = __shfl_xor_sync(0xffffffffu, local_max, off);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, local_arg, off);
        if (ov > local_max || (ov == local_max && oi < local_arg)) {
            local_max = ov;
            local_arg = oi;
        }
    }
    if ((threadIdx.x & 31u) == 0u) {
        smem.val[threadIdx.x >> 5] = local_max;
        smem.idx[threadIdx.x >> 5] = local_arg;
    }
    __syncthreads();
    if (threadIdx.x == 0u) {
        float   mv = smem.val[0];
        int32_t mi = smem.idx[0];
        for (uint32_t w = 1u; w < 8u; ++w) {
            if (smem.val[w] > mv || (smem.val[w] == mv && smem.idx[w] < mi)) {
                mv = smem.val[w];
                mi = smem.idx[w];
            }
        }
        smem.val[0] = mv;
        smem.idx[0] = mi;
    }
    __syncthreads();

    const float   max_logit  = smem.val[0];
    const int32_t argmax_idx = smem.idx[0];
    int32_t chosen = argmax_idx;

    if (sp.temperature > 0.0f && sp.top_k != 1u) {
        const float inv_t    = fast_rcp_f32(sp.temperature);
        const bool  use_minp = (sp.min_p > 0.0f && sp.min_p < 1.0f);
        const float thr_minp = use_minp ? (max_logit + sp.temperature * __logf(sp.min_p)) : -FLT_MAX;
        const bool  use_topk = (sp.top_k > 1u && sp.top_k < V);
        const bool  use_topp = (sp.top_p > 0.0f && sp.top_p < 1.0f);

        float   thr_k       = -FLT_MAX;
        int32_t tie_max_idx = (int32_t)V;
        float   thr_p       = -FLT_MAX;

        /* Top-K 3-pass 11+11+10-bit SMEM radix select */
        if (use_topk) {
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
                for (uint32_t h = threadIdx.x; h < nb; h += blockDim.x) {
                    smem.u.hist_u32[h] = 0u;
                }
                __syncthreads();

                for (uint32_t i = threadIdx.x; i < V; i += blockDim.x) {
                    const float    lv = read_adj_logit(row, slot_mask, use_presence, sp.presence_penalty, i);
                    const uint32_t ku = f32_to_sortable_u32(lv);
                    if ((ku & pm) == pref) {
                        atomicAdd(&smem.u.hist_u32[(ku >> sh) & bmsk], 1u);
                    }
                }
                __syncthreads();

                if (threadIdx.x == 0u) {
                    uint32_t acc = 0u;
                    const uint32_t rk = smem.rem_k;
                    uint32_t chosen_bin = 0u;
                    uint32_t chosen_cnt = 0u;
                    for (int h = (int)nb - 1; h >= 0; --h) {
                        const uint32_t c = smem.u.hist_u32[h];
                        if (acc + c >= rk) {
                            chosen_bin = (uint32_t)h;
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

            thr_k = sortable_u32_to_f32(smem.prefix);
            const uint32_t cnt_strict = smem.strict_above;
            const uint32_t cnt_ge     = cnt_strict + smem.bin_cnt;
            __syncthreads();

            if (cnt_ge > sp.top_k && V <= (2048u * 2048u)) {
                const uint32_t need = sp.top_k - cnt_strict;
                if (threadIdx.x == 0u) {
                    smem.prefix = 0u;
                    smem.rem_k  = need;
                }
                __syncthreads();
                for (int ip = 0; ip < 2; ++ip) {
                    const uint32_t sh   = (ip == 0) ? 11u : 0u;
                    const uint32_t pm   = (ip == 0) ? 0u : 0xFFFFF800u;
                    const uint32_t pref = smem.prefix;
                    for (uint32_t h = threadIdx.x; h < 2048u; h += blockDim.x) {
                        smem.u.hist_u32[h] = 0u;
                    }
                    __syncthreads();
                    for (uint32_t i = threadIdx.x; i < V; i += blockDim.x) {
                        const float lv = read_adj_logit(row, slot_mask, use_presence, sp.presence_penalty, i);
                        if (lv == thr_k && (i & pm) == pref) {
                            atomicAdd(&smem.u.hist_u32[(i >> sh) & 0x7FFu], 1u);
                        }
                    }
                    __syncthreads();
                    if (threadIdx.x == 0u) {
                        uint32_t acc = 0u;
                        const uint32_t rk = smem.rem_k;
                        uint32_t chosen_bin = 2047u;
                        for (uint32_t h = 0u; h < 2048u; ++h) {
                            const uint32_t c = smem.u.hist_u32[h];
                            if (acc + c >= rk) {
                                chosen_bin = h;
                                break;
                            }
                            acc += c;
                        }
                        smem.rem_k  -= acc;
                        smem.prefix |= (chosen_bin << sh);
                    }
                    __syncthreads();
                }
                tie_max_idx = (int32_t)(smem.prefix + 1u);
                __syncthreads();
            }
        }

        auto passes_base = [&](uint32_t i, float lv) -> bool {
            if (lv < thr_minp) return false;
            if (use_topk) {
                if (lv < thr_k) return false;
                if (lv == thr_k && (int32_t)i >= tie_max_idx) return false;
            }
            return true;
        };

        /* Top-P 3-pass 11+11+10-bit SMEM radix mass select */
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
                for (uint32_t h = threadIdx.x; h < nb; h += blockDim.x) {
                    smem.u.hist_f32[h] = 0.0f;
                }
                __syncthreads();

                for (uint32_t i = threadIdx.x; i < V; i += blockDim.x) {
                    const float lv = read_adj_logit(row, slot_mask, use_presence, sp.presence_penalty, i);
                    if (!passes_base(i, lv)) continue;
                    const uint32_t ku = f32_to_sortable_u32(lv);
                    if ((ku & pm) == pref) {
                        const float w = __expf((lv - max_logit) * inv_t);
                        atomicAdd(&smem.u.hist_f32[(ku >> sh) & bmsk], w);
                    }
                }
                __syncthreads();

                if (threadIdx.x == 0u) {
                    if (p == 0) {
                        float Z = 0.0f;
                        for (uint32_t h = 0u; h < nb; ++h) Z += smem.u.hist_f32[h];
                        smem.target_mass = sp.top_p * Z;
                    }
                    const float rem = smem.target_mass;
                    float acc = 0.0f;
                    int chosen_bin = -1;
                    int last_nz    = -1;
                    for (int h = (int)nb - 1; h >= 0; --h) {
                        const float m = smem.u.hist_f32[h];
                        if (m > 0.0f) last_nz = h;
                        if (acc + m >= rem && m > 0.0f) {
                            chosen_bin = h;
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
            thr_p = fminf(sortable_u32_to_f32(smem.prefix), max_logit);
            __syncthreads();
        }

        /* Gumbel-max over surviving tokens */
        float   g_best = -FLT_MAX;
        int32_t g_idx  = argmax_idx;
        for (uint32_t i = threadIdx.x; i < V; i += blockDim.x) {
            const float lv = read_adj_logit(row, slot_mask, use_presence, sp.presence_penalty, i);
            if (!passes_base(i, lv)) continue;
            if (use_topp && lv < thr_p) continue;
            const float u = philox_u01(sp.seed, sp.counter, i + b * 2654435761u);
            const float g = (lv - max_logit) * inv_t - __logf(-__logf(u));
            if (g > g_best) {
                g_best = g;
                g_idx  = (int32_t)i;
            }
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
            for (uint32_t w = 1u; w < 8u; ++w) {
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

/* ============================================================================
 * 8. Exact Teacher-Forced Target Logprob Kernel
 * ============================================================================ */

__global__ void __launch_bounds__(kCoreBlock) k_compute_target_logprobs(
    const float* __restrict__ logits_fp32,
    const int32_t* __restrict__ d_targets,
    float* __restrict__ d_out_logprobs,
    uint32_t B, uint32_t V)
{
    const uint32_t b = blockIdx.x;
    if (b >= B) return;
    const int32_t tgt = d_targets[b];
    if (tgt < 0 || (uint32_t)tgt >= V) {
        if (threadIdx.x == 0u) d_out_logprobs[b] = 0.0f;
        return;
    }

    const float* row = logits_fp32 + (uint64_t)b * V;
    __shared__ float s_red[8];

    float lmax = -FLT_MAX;
    for (uint32_t i = threadIdx.x; i < V; i += blockDim.x) {
        const float v = row[i];
        if (v > lmax) lmax = v;
    }
    lmax = warp_max(lmax);
    if ((threadIdx.x & 31u) == 0u) s_red[threadIdx.x >> 5] = lmax;
    __syncthreads();
    float max_v = s_red[0];
    #pragma unroll
    for (uint32_t w = 1u; w < 8u; ++w) max_v = fmaxf(max_v, s_red[w]);
    __syncthreads();

    float sum_e = 0.0f;
    for (uint32_t i = threadIdx.x; i < V; i += blockDim.x) {
        sum_e += __expf(row[i] - max_v);
    }
    const float tot_e = block_sum(sum_e, s_red);

    if (threadIdx.x == 0u) {
        const float lse = max_v + __logf(fmaxf(tot_e, 1.0e-38f));
        d_out_logprobs[b] = row[(uint32_t)tgt] - lse;
    }
}

/* ============================================================================
 * 9. CUDA-Graph-Safe Batched Logits Scatter
 * ============================================================================ */

__global__ void __launch_bounds__(kCoreBlock) k_scatter_slot_logits_vec4(
    const float* __restrict__ src_logits,
    float* __restrict__ dst_slot_logits,
    const uint32_t* __restrict__ d_slot_ids,
    uint32_t B, uint32_t V)
{
    const uint32_t b = blockIdx.y;
    if (b >= B) return;
    const uint32_t v4  = V >> 2;
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= v4) return;
    const uint32_t slot = d_slot_ids[b];
    const float4* src = reinterpret_cast<const float4*>(src_logits      + (uint64_t)b    * V);
    float4*       dst = reinterpret_cast<float4*>(dst_slot_logits + (uint64_t)slot * V);
    dst[idx] = src[idx];
}

__global__ void __launch_bounds__(kCoreBlock) k_scatter_slot_logits_scalar(
    const float* __restrict__ src_logits,
    float* __restrict__ dst_slot_logits,
    const uint32_t* __restrict__ d_slot_ids,
    uint32_t B, uint32_t V)
{
    const uint32_t b = blockIdx.y;
    if (b >= B) return;
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= V) return;
    const uint32_t slot = d_slot_ids[b];
    dst_slot_logits[(uint64_t)slot * V + i] = src_logits[(uint64_t)b * V + i];
}

} /* anonymous namespace */

/* ============================================================================
 * Host Launchers
 * ============================================================================ */

void launch_embed_normed(
    const __nv_bfloat16* embed_table,
    const int32_t* token_ids,
    __nv_bfloat16* out,
    uint32_t T, uint32_t H, uint32_t V,
    float eps,
    cudaStream_t stream,
    uint32_t pdl_flags)
{
    if (T == 0u || H == 0u) return;
    if (pdl_flags != 0u) {
        (void)pdl_launch(k_embed_normed, dim3(T), kCoreBlock, 0, stream, true,
                         embed_table, token_ids, out, T, H, V, eps, pdl_flags);
    } else {
        k_embed_normed<<<T, kCoreBlock, 0, stream>>>(embed_table, token_ids, out, T, H, V, eps, 0u);
    }
}

void launch_embed_normed_nvfp4(
    const uint8_t* embed_w,
    const uint8_t* embed_s,
    float scale2,
    const int32_t* token_ids,
    __nv_bfloat16* out,
    uint32_t T, uint32_t H, uint32_t V,
    float eps,
    cudaStream_t stream,
    uint32_t pdl_flags)
{
    if (T == 0u || H == 0u) return;
    if (pdl_flags != 0u) {
        (void)pdl_launch(k_embed_normed_nvfp4, dim3(T), kCoreBlock, 0, stream, true,
                         embed_w, embed_s, scale2, token_ids, out, T, H, V, eps, pdl_flags);
    } else {
        k_embed_normed_nvfp4<<<T, kCoreBlock, 0, stream>>>(
            embed_w, embed_s, scale2, token_ids, out, T, H, V, eps, 0u);
    }
}

void launch_rmsnorm_bf16(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    __nv_bfloat16* out,
    uint32_t T, uint32_t D,
    float eps,
    bool centered_weight,
    cudaStream_t stream,
    uint32_t pdl_flags)
{
    if (T == 0u || D == 0u) return;
    if (pdl_flags != 0u) {
        if (centered_weight) {
            (void)pdl_launch(k_rmsnorm_bf16<true>, dim3(T), kCoreBlock, 0, stream, true,
                             x, w, out, T, D, eps, pdl_flags);
        } else {
            (void)pdl_launch(k_rmsnorm_bf16<false>, dim3(T), kCoreBlock, 0, stream, true,
                             x, w, out, T, D, eps, pdl_flags);
        }
    } else {
        if (centered_weight) {
            k_rmsnorm_bf16<true><<<T, kCoreBlock, 0, stream>>>(x, w, out, T, D, eps, 0u);
        } else {
            k_rmsnorm_bf16<false><<<T, kCoreBlock, 0, stream>>>(x, w, out, T, D, eps, 0u);
        }
    }
}

void launch_centered_rmsnorm_residual_add_bf16(
    __nv_bfloat16* residual,
    const __nv_bfloat16* sub,
    const __nv_bfloat16* w,
    uint32_t T, uint32_t D,
    float eps,
    cudaStream_t stream,
    uint32_t pdl_flags)
{
    if (T == 0u || D == 0u) return;
    if (pdl_flags != 0u) {
        (void)pdl_launch(k_centered_rmsnorm_residual_add_bf16, dim3(T), kCoreBlock, 0, stream, true,
                         residual, sub, w, T, D, eps, pdl_flags);
    } else {
        k_centered_rmsnorm_residual_add_bf16<<<T, kCoreBlock, 0, stream>>>(
            residual, sub, w, T, D, eps, 0u);
    }
}

void launch_swiglu_split_bf16(
    const __nv_bfloat16* gate_up,
    __nv_bfloat16* act,
    uint32_t T, uint32_t I,
    cudaStream_t stream,
    uint32_t pdl_flags)
{
    if (T == 0u || I == 0u) return;
    const bool vec_ok = ((I & 7u) == 0u) &&
                        ((((uintptr_t)gate_up | (uintptr_t)act) & 15u) == 0u);
    if (vec_ok) {
        const uint32_t vdim = I >> 3;
        const dim3 grid((vdim + kCoreBlock - 1u) / kCoreBlock, T);
        if (pdl_flags != 0u) {
            (void)pdl_launch(k_swiglu_split_bf16_vec8, grid, kCoreBlock, 0, stream, true,
                             gate_up, act, T, I, pdl_flags);
        } else {
            k_swiglu_split_bf16_vec8<<<grid, kCoreBlock, 0, stream>>>(gate_up, act, T, I, 0u);
        }
    } else {
        const dim3 grid((I + kCoreBlock - 1u) / kCoreBlock, T);
        if (pdl_flags != 0u) {
            (void)pdl_launch(k_swiglu_split_bf16_scalar, grid, kCoreBlock, 0, stream, true,
                             gate_up, act, T, I, pdl_flags);
        } else {
            k_swiglu_split_bf16_scalar<<<grid, kCoreBlock, 0, stream>>>(gate_up, act, T, I, 0u);
        }
    }
}

void launch_bf16_gemv_bf16(
    const __nv_bfloat16* X,
    const __nv_bfloat16* W,
    __nv_bfloat16* Y,
    uint32_t M, uint32_t N, uint32_t K,
    cudaStream_t stream,
    uint32_t pdl_flags)
{
    if (M == 0u || N == 0u || K == 0u) return;
    const bool tc_ok = ((K & 255u) == 0u) &&
                       (((uintptr_t)W & 31u) == 0u) &&
                       (((uintptr_t)X & 15u) == 0u);
    const bool use_pdl = (pdl_flags != 0u);
    if (tc_ok && M >= 5u && M <= 16u) {
        const uint32_t gx16 = (N + 15u) / 16u;
        if (M <= 8u) {
            (void)pdl_launch(k_bf16_gemm_tc_m16<false, false>, dim3(gx16), 128u, 0, stream, use_pdl,
                             X, W, static_cast<void*>(Y), M, N, K, pdl_flags);
        } else {
            (void)pdl_launch(k_bf16_gemm_tc_m16<true, false>, dim3(gx16), 128u, 0, stream, use_pdl,
                             X, W, static_cast<void*>(Y), M, N, K, pdl_flags);
        }
        return;
    }
    const uint32_t gx = (N + 7u) / 8u;
    const bool vec_ok = ((K & 7u) == 0u) && ((((uintptr_t)X | (uintptr_t)W) & 15u) == 0u);
    if (vec_ok && M == 1u) {
        (void)pdl_launch(k_bf16_gemv_vec8<1, false>, dim3(gx), 256u, 0, stream, use_pdl,
                         X, W, static_cast<void*>(Y), N, K, pdl_flags);
    } else if (vec_ok && M == 2u) {
        (void)pdl_launch(k_bf16_gemv_vec8<2, false>, dim3(gx), 256u, 0, stream, use_pdl,
                         X, W, static_cast<void*>(Y), N, K, pdl_flags);
    } else if (vec_ok && M == 3u) {
        (void)pdl_launch(k_bf16_gemv_vec8<3, false>, dim3(gx), 256u, 0, stream, use_pdl,
                         X, W, static_cast<void*>(Y), N, K, pdl_flags);
    } else if (vec_ok && M == 4u) {
        (void)pdl_launch(k_bf16_gemv_vec8<4, false>, dim3(gx), 256u, 0, stream, use_pdl,
                         X, W, static_cast<void*>(Y), N, K, pdl_flags);
    } else if (vec_ok && M >= 5u && M <= 8u) {
        (void)pdl_launch(k_bf16_gemv_vec8_m58<false>, dim3(gx), 256u, 0, stream, use_pdl,
                         X, W, static_cast<void*>(Y), M, N, K, pdl_flags);
    } else {
        k_bf16_gemv_scalar<false><<<dim3(gx, M), 256u, 0, stream>>>(X, W, Y, M, N, K);
    }
}

void launch_bf16_gemv_f32(
    const __nv_bfloat16* X,
    const __nv_bfloat16* W,
    float* Y,
    uint32_t M, uint32_t N, uint32_t K,
    cudaStream_t stream,
    uint32_t pdl_flags)
{
    if (M == 0u || N == 0u || K == 0u) return;
    const bool tc_ok = ((K & 255u) == 0u) &&
                       (((uintptr_t)W & 31u) == 0u) &&
                       (((uintptr_t)X & 15u) == 0u);
    const bool use_pdl = (pdl_flags != 0u);
    if (tc_ok && M >= 5u && M <= 16u) {
        const uint32_t gx16 = (N + 15u) / 16u;
        if (M <= 8u) {
            (void)pdl_launch(k_bf16_gemm_tc_m16<false, true>, dim3(gx16), 128u, 0, stream, use_pdl,
                             X, W, static_cast<void*>(Y), M, N, K, pdl_flags);
        } else {
            (void)pdl_launch(k_bf16_gemm_tc_m16<true, true>, dim3(gx16), 128u, 0, stream, use_pdl,
                             X, W, static_cast<void*>(Y), M, N, K, pdl_flags);
        }
        return;
    }
    const uint32_t gx = (N + 7u) / 8u;
    const bool vec_ok = ((K & 7u) == 0u) && ((((uintptr_t)X | (uintptr_t)W) & 15u) == 0u);
    if (vec_ok && M == 1u) {
        (void)pdl_launch(k_bf16_gemv_vec8<1, true>, dim3(gx), 256u, 0, stream, use_pdl,
                         X, W, static_cast<void*>(Y), N, K, pdl_flags);
    } else if (vec_ok && M == 2u) {
        (void)pdl_launch(k_bf16_gemv_vec8<2, true>, dim3(gx), 256u, 0, stream, use_pdl,
                         X, W, static_cast<void*>(Y), N, K, pdl_flags);
    } else if (vec_ok && M == 3u) {
        (void)pdl_launch(k_bf16_gemv_vec8<3, true>, dim3(gx), 256u, 0, stream, use_pdl,
                         X, W, static_cast<void*>(Y), N, K, pdl_flags);
    } else if (vec_ok && M == 4u) {
        (void)pdl_launch(k_bf16_gemv_vec8<4, true>, dim3(gx), 256u, 0, stream, use_pdl,
                         X, W, static_cast<void*>(Y), N, K, pdl_flags);
    } else if (vec_ok && M >= 5u && M <= 8u) {
        (void)pdl_launch(k_bf16_gemv_vec8_m58<true>, dim3(gx), 256u, 0, stream, use_pdl,
                         X, W, static_cast<void*>(Y), M, N, K, pdl_flags);
    } else {
        k_bf16_gemv_scalar<true><<<dim3(gx, M), 256u, 0, stream>>>(X, W, Y, M, N, K);
    }
}

void launch_nvfp4_gemv_bf16(
    const __nv_bfloat16* X,
    const uint8_t* W_packed,
    const uint8_t* W_scale,
    float scale2,
    const float* row_scale2,
    __nv_bfloat16* Y,
    uint32_t M, uint32_t N, uint32_t K,
    cudaStream_t stream,
    uint32_t pdl_flags)
{
    if (M == 0u || N == 0u || K == 0u) return;
    const bool vec64_ok = ((K & 63u) == 0u) &&
                          (((uintptr_t)W_packed & 31u) == 0u) &&
                          (((uintptr_t)W_scale & 3u) == 0u) &&
                          (((uintptr_t)X & 15u) == 0u);
    const bool use_pdl  = (pdl_flags != 0u);
    if (vec64_ok && M == 1u) {
        const uint32_t gx16 = (N + 15u) / 16u;
        (void)pdl_launch(k_nvfp4_gemv_m1_vec64<false>, dim3(gx16), 256u, 0, stream, use_pdl,
                         X, W_packed, W_scale, scale2, row_scale2, static_cast<void*>(Y), N, K, pdl_flags);
        return;
    }
    const bool tc_ok = vec64_ok && ((K & 255u) == 0u);
    if (tc_ok && M >= 5u && M <= 16u) {
        const uint32_t gx32 = (N + 31u) / 32u;
        if (M <= 8u) {
            (void)pdl_launch(k_nvfp4_gemm_tc_m16<false, false>, dim3(gx32), 128u, 0, stream, use_pdl,
                             X, W_packed, W_scale, scale2, row_scale2, static_cast<void*>(Y), M, N, K, pdl_flags);
        } else {
            (void)pdl_launch(k_nvfp4_gemm_tc_m16<true, false>, dim3(gx32), 128u, 0, stream, use_pdl,
                             X, W_packed, W_scale, scale2, row_scale2, static_cast<void*>(Y), M, N, K, pdl_flags);
        }
        return;
    }
    const uint32_t gx = (N + 7u) / 8u;
    if (vec64_ok && M == 2u) {
        (void)pdl_launch(k_nvfp4_gemv_vec64<2, false>, dim3(gx), 256u, 0, stream, use_pdl,
                         X, W_packed, W_scale, scale2, row_scale2, static_cast<void*>(Y), N, K, pdl_flags);
        return;
    } else if (vec64_ok && M == 3u) {
        (void)pdl_launch(k_nvfp4_gemv_vec64<3, false>, dim3(gx), 256u, 0, stream, use_pdl,
                         X, W_packed, W_scale, scale2, row_scale2, static_cast<void*>(Y), N, K, pdl_flags);
        return;
    } else if (vec64_ok && M == 4u) {
        (void)pdl_launch(k_nvfp4_gemv_vec64<4, false>, dim3(gx), 256u, 0, stream, use_pdl,
                         X, W_packed, W_scale, scale2, row_scale2, static_cast<void*>(Y), N, K, pdl_flags);
        return;
    } else if (vec64_ok && M >= 5u && M <= 8u) {
        (void)pdl_launch(k_nvfp4_gemv_vec64_m58<false>, dim3(gx), 256u, 0, stream, use_pdl,
                         X, W_packed, W_scale, scale2, row_scale2, static_cast<void*>(Y), M, N, K, pdl_flags);
        return;
    }

    const bool vec32_ok = ((K & 31u) == 0u) &&
                          ((((uintptr_t)X | (uintptr_t)W_packed) & 15u) == 0u) &&
                          (((uintptr_t)W_scale & 1u) == 0u);
    if (vec32_ok && M == 1u) {
        k_nvfp4_gemv_vec32<1, false><<<gx, 256u, 0, stream>>>(X, W_packed, W_scale, scale2, row_scale2, Y, N, K);
    } else if (vec32_ok && M == 2u) {
        k_nvfp4_gemv_vec32<2, false><<<gx, 256u, 0, stream>>>(X, W_packed, W_scale, scale2, row_scale2, Y, N, K);
    } else if (vec32_ok && M == 3u) {
        k_nvfp4_gemv_vec32<3, false><<<gx, 256u, 0, stream>>>(X, W_packed, W_scale, scale2, row_scale2, Y, N, K);
    } else if (vec32_ok && M == 4u) {
        k_nvfp4_gemv_vec32<4, false><<<gx, 256u, 0, stream>>>(X, W_packed, W_scale, scale2, row_scale2, Y, N, K);
    } else {
        k_nvfp4_gemv_blk16<false><<<dim3(gx, M), 256u, 0, stream>>>(X, W_packed, W_scale, scale2, row_scale2, Y, M, N, K);
    }
}

void launch_nvfp4_gemv_f32(
    const __nv_bfloat16* X,
    const uint8_t* W_packed,
    const uint8_t* W_scale,
    float scale2,
    const float* row_scale2,
    float* Y,
    uint32_t M, uint32_t N, uint32_t K,
    cudaStream_t stream,
    uint32_t pdl_flags)
{
    if (M == 0u || N == 0u || K == 0u) return;
    const bool vec64_ok = ((K & 63u) == 0u) &&
                          (((uintptr_t)W_packed & 31u) == 0u) &&
                          (((uintptr_t)W_scale & 3u) == 0u) &&
                          (((uintptr_t)X & 15u) == 0u);
    const bool use_pdl  = (pdl_flags != 0u);
    if (vec64_ok && M == 1u) {
        const uint32_t gx16 = (N + 15u) / 16u;
        (void)pdl_launch(k_nvfp4_gemv_m1_vec64<true>, dim3(gx16), 256u, 0, stream, use_pdl,
                         X, W_packed, W_scale, scale2, row_scale2, static_cast<void*>(Y), N, K, pdl_flags);
        return;
    }
    const bool tc_ok = vec64_ok && ((K & 255u) == 0u);
    if (tc_ok && M >= 5u && M <= 16u) {
        const uint32_t gx32 = (N + 31u) / 32u;
        if (M <= 8u) {
            (void)pdl_launch(k_nvfp4_gemm_tc_m16<false, true>, dim3(gx32), 128u, 0, stream, use_pdl,
                             X, W_packed, W_scale, scale2, row_scale2, static_cast<void*>(Y), M, N, K, pdl_flags);
        } else {
            (void)pdl_launch(k_nvfp4_gemm_tc_m16<true, true>, dim3(gx32), 128u, 0, stream, use_pdl,
                             X, W_packed, W_scale, scale2, row_scale2, static_cast<void*>(Y), M, N, K, pdl_flags);
        }
        return;
    }
    const uint32_t gx = (N + 7u) / 8u;
    if (vec64_ok && M == 2u) {
        (void)pdl_launch(k_nvfp4_gemv_vec64<2, true>, dim3(gx), 256u, 0, stream, use_pdl,
                         X, W_packed, W_scale, scale2, row_scale2, static_cast<void*>(Y), N, K, pdl_flags);
        return;
    } else if (vec64_ok && M == 3u) {
        (void)pdl_launch(k_nvfp4_gemv_vec64<3, true>, dim3(gx), 256u, 0, stream, use_pdl,
                         X, W_packed, W_scale, scale2, row_scale2, static_cast<void*>(Y), N, K, pdl_flags);
        return;
    } else if (vec64_ok && M == 4u) {
        (void)pdl_launch(k_nvfp4_gemv_vec64<4, true>, dim3(gx), 256u, 0, stream, use_pdl,
                         X, W_packed, W_scale, scale2, row_scale2, static_cast<void*>(Y), N, K, pdl_flags);
        return;
    } else if (vec64_ok && M >= 5u && M <= 8u) {
        (void)pdl_launch(k_nvfp4_gemv_vec64_m58<true>, dim3(gx), 256u, 0, stream, use_pdl,
                         X, W_packed, W_scale, scale2, row_scale2, static_cast<void*>(Y), M, N, K, pdl_flags);
        return;
    }

    const bool vec32_ok = ((K & 31u) == 0u) &&
                          ((((uintptr_t)X | (uintptr_t)W_packed) & 15u) == 0u) &&
                          (((uintptr_t)W_scale & 1u) == 0u);
    if (vec32_ok && M == 1u) {
        k_nvfp4_gemv_vec32<1, true><<<gx, 256u, 0, stream>>>(X, W_packed, W_scale, scale2, row_scale2, Y, N, K);
    } else if (vec32_ok && M == 2u) {
        k_nvfp4_gemv_vec32<2, true><<<gx, 256u, 0, stream>>>(X, W_packed, W_scale, scale2, row_scale2, Y, N, K);
    } else if (vec32_ok && M == 3u) {
        k_nvfp4_gemv_vec32<3, true><<<gx, 256u, 0, stream>>>(X, W_packed, W_scale, scale2, row_scale2, Y, N, K);
    } else if (vec32_ok && M == 4u) {
        k_nvfp4_gemv_vec32<4, true><<<gx, 256u, 0, stream>>>(X, W_packed, W_scale, scale2, row_scale2, Y, N, K);
    } else {
        k_nvfp4_gemv_blk16<true><<<dim3(gx, M), 256u, 0, stream>>>(X, W_packed, W_scale, scale2, row_scale2, Y, M, N, K);
    }
}

void configure_nvfp4_tc_m16_carveout()
{
    (void)cudaFuncSetAttribute(
        k_nvfp4_gemm_tc_m16<true, false>,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        cudaSharedmemCarveoutMaxShared);
    (void)cudaFuncSetAttribute(
        k_nvfp4_gemm_tc_m16<false, false>,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        cudaSharedmemCarveoutMaxShared);
    (void)cudaFuncSetAttribute(
        k_nvfp4_gemm_tc_m16<true, true>,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        cudaSharedmemCarveoutMaxShared);
    (void)cudaFuncSetAttribute(
        k_nvfp4_gemm_tc_m16<false, true>,
        cudaFuncAttributePreferredSharedMemoryCarveout,
        cudaSharedmemCarveoutMaxShared);
}

size_t glimmer_nvfp4_act_2term_bytes(uint32_t M, uint32_t K) {
    return sparkles::sm121::nvfp4_prefill::dense_act_2term_bytes(M, K, /*include_row_major_sf=*/false);
}

bool launch_nvfp4_dense_prefill_2term_bf16(
    const __nv_bfloat16* X,
    const uint8_t* W_packed,
    const uint8_t* W_scale,
    float scale2,
    const float* row_scale2,
    __nv_bfloat16* Y,
    uint8_t* d_act_scratch,
    uint2* d_wsf_T_scratch,
    uint32_t* d_bm_done,
    uint32_t M, uint32_t N, uint32_t K,
    bool discard_x_l2,
    bool enable_pdl,
    cudaStream_t stream)
{
    namespace np = sparkles::sm121::nvfp4_prefill;
    if (!X || !W_packed || !W_scale || !Y || !d_act_scratch || !d_wsf_T_scratch) return false;
    if (M == 0u || N == 0u || K == 0u || (K & 127u) != 0u || (N & 127u) != 0u) return false;

    const np::QuantizedAct2TermView act_view = np::make_act_2term_view(
        d_act_scratch, M, K, /*include_row_major_sf=*/false);

    np::DenseNvfp4WeightView w_view{};
    w_view.w_data              = W_packed;
    w_view.w_scale             = W_scale;
    w_view.pretransposed_wsf_T = nullptr;
    w_view.row_scale           = row_scale2;
    w_view.alpha_scale         = (row_scale2 != nullptr) ? 1.0f : scale2;
    w_view.N                   = N;
    w_view.K                   = K;

    np::DensePrefillConfig cfg{};
    cfg.d_wsf_T_scratch = d_wsf_T_scratch;
    cfg.d_bn_done       = d_bm_done;
    cfg.force_bn        = 0u;
    cfg.enable_pdl      = enable_pdl;
    cfg.discard_x_l2    = discard_x_l2 && (d_bm_done != nullptr);
    cfg.streaming_store = false;

    np::EpilogueStoreBf16 epi{};
    epi.Y = Y;

    const cudaError_t err = np::launch_nvfp4_dense_prefill_2term<np::WeightScaleLayout::LinearRowMajor>(
        X, act_view, w_view, epi, cfg, stream);
    return err == cudaSuccess;
}

bool glimmer_can_use_q2_greedy_screen(
    float temperature,
    bool need_logprobs,
    bool echo,
    bool has_logit_bias,
    bool has_penalties)
{
    return sparkles::sm121::lm_head_q2::can_use_q2_greedy_screen(
        temperature, need_logprobs, echo, has_logit_bias, has_penalties);
}

size_t glimmer_q2_codes_bytes(uint32_t V, uint32_t H) {
    return sparkles::sm121::lm_head_q2::q2_codes_bytes(V, H);
}

size_t glimmer_q2_meta_bytes(uint32_t V, uint32_t H) {
    return sparkles::sm121::lm_head_q2::q2_meta_bytes(V, H);
}

size_t glimmer_q2_workspace_bytes(uint32_t max_T, uint32_t max_candidates, uint32_t V, uint32_t H) {
    return sparkles::sm121::lm_head_q2::workspace_bytes(
        static_cast<int>(max_T), static_cast<int>(max_candidates), V, H);
}

bool launch_build_lm_head_q2_bf16(
    const __nv_bfloat16* lm_head_w,
    uint32_t V, uint32_t H,
    uint32_t* d_q2_codes,
    void* d_q2_meta,
    cudaStream_t stream)
{
    namespace q2 = sparkles::sm121::lm_head_q2;
    q2::Bf16WeightView w{lm_head_w, V, H};
    q2::Q2ScreenWeights dst{d_q2_codes, static_cast<__half2*>(d_q2_meta), V, H};
    return q2::build_q2_from_bf16(w, dst, stream) == cudaSuccess;
}

bool launch_build_lm_head_q2_nvfp4(
    const uint8_t* lm_head_w,
    const uint8_t* lm_head_s,
    float scale2,
    const float* row_scale2,
    __nv_bfloat16* d_dequant_scratch,
    size_t dequant_scratch_elems,
    uint32_t V, uint32_t H,
    uint32_t* d_q2_codes,
    void* d_q2_meta,
    cudaStream_t stream)
{
    namespace q2 = sparkles::sm121::lm_head_q2;
    if (!lm_head_w || !lm_head_s || !d_dequant_scratch || !d_q2_codes || !d_q2_meta) return false;
    if (V == 0u || H == 0u || (H & 127u) != 0u) return false;

    uint32_t tile_rows = static_cast<uint32_t>(
        (dequant_scratch_elems / static_cast<size_t>(H)) < static_cast<size_t>(V)
            ? (dequant_scratch_elems / static_cast<size_t>(H))
            : static_cast<size_t>(V));
    if (tile_rows == 0u) return false;
    if (tile_rows < V) {
        tile_rows &= ~15u; /* Must align on 16-row Q2 tile boundaries */
        if (tile_rows == 0u) return false;
    }

    const size_t half_h = static_cast<size_t>(H >> 1);
    const size_t blk_h  = static_cast<size_t>(H >> 4);
    __half2* meta_base  = static_cast<__half2*>(d_q2_meta);

    for (uint32_t row0 = 0u; row0 < V; row0 += tile_rows) {
        const uint32_t n_tile = (V - row0 < tile_rows) ? (V - row0) : tile_rows;
        launch_dequant_nvfp4_to_bf16(
            lm_head_w + static_cast<size_t>(row0) * half_h,
            lm_head_s + static_cast<size_t>(row0) * blk_h,
            scale2,
            row_scale2 ? (row_scale2 + row0) : nullptr,
            d_dequant_scratch,
            n_tile, H, stream);

        const uint32_t rt_off = row0 >> 4;
        q2::Bf16WeightView  w_tile{d_dequant_scratch, n_tile, H};
        q2::Q2ScreenWeights dst_tile{
            d_q2_codes + static_cast<size_t>(rt_off) * H,
            meta_base  + static_cast<size_t>(rt_off) * (H >> 1),
            n_tile, H};
        if (q2::build_q2_from_bf16(w_tile, dst_tile, stream) != cudaSuccess) {
            return false;
        }
    }
    return true;
}

bool launch_lm_head_q2_greedy_bf16(
    const uint32_t* d_q2_codes,
    const void* d_q2_meta,
    const __nv_bfloat16* lm_head_w,
    const __nv_bfloat16* d_x_norm,
    uint32_t T, uint32_t V, uint32_t H,
    void* d_q2_ws, size_t q2_ws_bytes,
    uint32_t max_T, uint32_t max_candidates,
    float output_multiplier, float softcap,
    int32_t* d_out_tokens,
    uint32_t* d_out_fallback_flags,
    cudaStream_t stream)
{
    namespace q2 = sparkles::sm121::lm_head_q2;
    q2::Q2ScreenWorkspace ws{};
    if (!ws.bind(d_q2_ws, q2_ws_bytes, static_cast<int>(max_T), static_cast<int>(max_candidates), V, H)) {
        return false;
    }
    q2::Q2ScreenWeights table{
        const_cast<uint32_t*>(d_q2_codes),
        const_cast<__half2*>(static_cast<const __half2*>(d_q2_meta)),
        V, H};
    q2::Bf16WeightView exact_w{lm_head_w, V, H};
    q2::Q2ScreenParams params{};
    params.output_multiplier       = output_multiplier;
    params.final_logit_softcapping = softcap;
    q2::Q2ScreenOutput out{};
    out.token_id       = d_out_tokens;
    out.fallback_flags = d_out_fallback_flags;
    return q2::launch_lm_head_q2_greedy(table, exact_w, d_x_norm, T, ws, params, out, stream) == cudaSuccess;
}

bool launch_lm_head_q2_greedy_nvfp4(
    const uint32_t* d_q2_codes,
    const void* d_q2_meta,
    const uint8_t* lm_head_w,
    const uint8_t* lm_head_s,
    float scale2,
    const float* row_scale2,
    const __nv_bfloat16* d_x_norm,
    uint32_t T, uint32_t V, uint32_t H,
    void* d_q2_ws, size_t q2_ws_bytes,
    uint32_t max_T, uint32_t max_candidates,
    float output_multiplier, float softcap,
    int32_t* d_out_tokens,
    uint32_t* d_out_fallback_flags,
    cudaStream_t stream)
{
    namespace q2 = sparkles::sm121::lm_head_q2;
    q2::Q2ScreenWorkspace ws{};
    if (!ws.bind(d_q2_ws, q2_ws_bytes, static_cast<int>(max_T), static_cast<int>(max_candidates), V, H)) {
        return false;
    }
    q2::Q2ScreenWeights table{
        const_cast<uint32_t*>(d_q2_codes),
        const_cast<__half2*>(static_cast<const __half2*>(d_q2_meta)),
        V, H};
    GlimmerNvfp4LmHeadView exact_w{lm_head_w, lm_head_s, row_scale2, scale2, V, H};
    q2::Q2ScreenParams params{};
    params.output_multiplier       = output_multiplier;
    params.final_logit_softcapping = softcap;
    q2::Q2ScreenOutput out{};
    out.token_id       = d_out_tokens;
    out.fallback_flags = d_out_fallback_flags;
    return q2::launch_lm_head_q2_greedy(table, exact_w, d_x_norm, T, ws, params, out, stream) == cudaSuccess;
}

void launch_scatter_slot_logits(
    const float* src_logits,
    float* dst_slot_logits,
    const uint32_t* d_slot_ids,
    uint32_t B, uint32_t V,
    cudaStream_t stream)
{
    if (B == 0u || V == 0u) return;
    const bool vec_ok = ((V & 3u) == 0u) &&
                        ((((uintptr_t)src_logits | (uintptr_t)dst_slot_logits) & 15u) == 0u);
    if (vec_ok) {
        const uint32_t v4 = V >> 2;
        const dim3 grid((v4 + kCoreBlock - 1u) / kCoreBlock, B);
        k_scatter_slot_logits_vec4<<<grid, kCoreBlock, 0, stream>>>(
            src_logits, dst_slot_logits, d_slot_ids, B, V);
    } else {
        const dim3 grid((V + kCoreBlock - 1u) / kCoreBlock, B);
        k_scatter_slot_logits_scalar<<<grid, kCoreBlock, 0, stream>>>(
            src_logits, dst_slot_logits, d_slot_ids, B, V);
    }
}

void launch_dequant_nvfp4_to_bf16(
    const uint8_t* W_packed,
    const uint8_t* W_scale,
    float scale2,
    const float* row_scale2,
    __nv_bfloat16* dst,
    uint32_t N, uint32_t K,
    cudaStream_t stream)
{
    if (N == 0u || K == 0u) return;
    const bool vec_ok = ((K & 15u) == 0u) &&
                        (((uintptr_t)W_packed & 7u) == 0u) &&
                        (((uintptr_t)dst & 15u) == 0u);
    if (vec_ok) {
        k_dequant_nvfp4_to_bf16_vec16<<<N, kCoreBlock, 0, stream>>>(
            W_packed, W_scale, scale2, row_scale2, dst, N, K);
    } else {
        k_dequant_nvfp4_to_bf16_scalar<<<N, kCoreBlock, 0, stream>>>(
            W_packed, W_scale, scale2, row_scale2, dst, N, K);
    }
}

void launch_logit_scale_softcap(
    float* logits_fp32,
    uint32_t B, uint32_t V,
    float output_multiplier,
    float softcap,
    cudaStream_t stream)
{
    if (B == 0u || V == 0u) return;
    const float inv_softcap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;
    const bool vec_ok = ((V & 3u) == 0u) && (((uintptr_t)logits_fp32 & 15u) == 0u);
    if (vec_ok) {
        const uint32_t v4 = V >> 2;
        const dim3 grid((v4 + kCoreBlock - 1u) / kCoreBlock, B);
        k_logit_scale_softcap_vec4<<<grid, kCoreBlock, 0, stream>>>(
            logits_fp32, B, V, output_multiplier, softcap, inv_softcap);
    } else {
        const dim3 grid((V + kCoreBlock - 1u) / kCoreBlock, B);
        k_logit_scale_softcap_scalar<<<grid, kCoreBlock, 0, stream>>>(
            logits_fp32, B, V, output_multiplier, softcap, inv_softcap);
    }
}

void launch_sample_tokens(
    const float* logits_fp32,
    uint32_t B, uint32_t V,
    const GlimmerSamplingParams* d_params,
    int32_t* d_out_tokens,
    uint32_t* d_seen_masks,
    const uint32_t* d_slot_ids,
    uint32_t mask_words,
    cudaStream_t stream)
{
    if (B == 0u || V == 0u) return;
    k_sample_tokens<<<B, kSamplerThreads, 0, stream>>>(
        logits_fp32, B, V, d_params, d_out_tokens, d_seen_masks, d_slot_ids, mask_words);
}

void launch_compute_target_logprobs(
    const float* logits_fp32,
    const int32_t* d_targets,
    float* d_out_logprobs,
    uint32_t B, uint32_t V,
    cudaStream_t stream)
{
    if (B == 0u || V == 0u) return;
    k_compute_target_logprobs<<<B, kCoreBlock, 0, stream>>>(logits_fp32, d_targets, d_out_logprobs, B, V);
}

} /* namespace glimmer */
} /* namespace sparkles */
