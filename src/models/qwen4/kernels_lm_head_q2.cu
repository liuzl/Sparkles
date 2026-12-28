/*
 * Qwen4-35B-A3B Exact 2-Stage Greedy Q2 LM-Head Wrapper Implementation (NVIDIA GB10, sm_121a).
 *
 * Single translation unit owning src/core/lm_head_q2.cuh kernel instantiations + Qwen4 FP32->BF16
 * staging + zero-host-sync CUDA-Graph-safe exact device fallback & FP32 tie-break kernels.
 */

#include "kernels_lm_head_q2.h"
#include "core/lm_head_q2.cuh"
#include "core/lm_head_pca32.cuh"

#include <math_constants.h>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

namespace q2 = sparkles::sm121::lm_head_q2;

static_assert(QWEN4_Q2_FLAG_NONE             == q2::kFlagNone,             "flag mismatch");
static_assert(QWEN4_Q2_FLAG_OVERFLOW_TOTAL   == q2::kFlagOverflowTotal,    "flag mismatch");
static_assert(QWEN4_Q2_FLAG_OVERFLOW_PRIMARY == q2::kFlagOverflowPrimary,  "flag mismatch");
static_assert(QWEN4_Q2_FLAG_AMBIGUOUS_MARGIN == q2::kFlagAmbiguousMargin,  "flag mismatch");
static_assert(QWEN4_Q2_FLAG_NONFINITE_EMPTY  == q2::kFlagNonFiniteOrEmpty, "flag mismatch");

/* ============================================================================
 * 1. Device Helpers (100% __forceinline__, STACK:0 LOCAL:0, CALL.REL == 0)
 * ============================================================================ */

__device__ __forceinline__ uint64_t pack_logit_row_u64(float v, uint32_t r) {
    /* Normalize -0.0f to +0.0f so ties between -0.0f and +0.0f follow IEEE == (smallest ID wins). */
    const float    vn    = (v == 0.0f) ? 0.0f : v;
    const uint32_t ord   = q2::detail::float_to_ordered_u32(vn);
    const uint32_t inv_r = 0xFFFFFFFFu - r;
    return (static_cast<uint64_t>(ord) << 32) | static_cast<uint64_t>(inv_r);
}

template <typename ActT>
__device__ __forceinline__ float4 load_act_f4_ext(const ActT* ptr);

template <>
__device__ __forceinline__ float4 load_act_f4_ext<float>(const float* ptr) {
    return *reinterpret_cast<const float4*>(ptr);
}

template <>
__device__ __forceinline__ float4 load_act_f4_ext<__nv_bfloat16>(const __nv_bfloat16* ptr) {
    return q2::detail::load_act_f4<__nv_bfloat16>(ptr);
}

template <>
__device__ __forceinline__ float4 load_act_f4_ext<__half>(const __half* ptr) {
    return q2::detail::load_act_f4<__half>(ptr);
}

template <typename ActT>
__device__ __forceinline__ float exact_row_dot_fp8_ext(
    const q2::Fp8RowWeightView& w, const ActT* x_row, uint32_t row, uint32_t lane)
{
    const uint8_t* wp = w.data + static_cast<uint64_t>(row) * w.H;
    float acc = 0.0f;
    for (uint32_t k = lane * 16u; k < w.H; k += 512u) {
        const uint4 wv = sparkles::sm121::ld_cs_u4(wp + k);
        acc += q2::detail::fp8_quad_dot_f16cvt(wv.x, load_act_f4_ext<ActT>(x_row + k + 0u));
        acc += q2::detail::fp8_quad_dot_f16cvt(wv.y, load_act_f4_ext<ActT>(x_row + k + 4u));
        acc += q2::detail::fp8_quad_dot_f16cvt(wv.z, load_act_f4_ext<ActT>(x_row + k + 8u));
        acc += q2::detail::fp8_quad_dot_f16cvt(wv.w, load_act_f4_ext<ActT>(x_row + k + 12u));
    }
    const float dot = sparkles::sm121::warp_sum(acc);
    const float sc  = (w.row_scales ? w.row_scales[row] : 1.0f) * w.global_scale;
    return dot * sc;
}

template <typename ActT>
__device__ __forceinline__ float exact_row_dot_bf16_ext(
    const q2::Bf16WeightView& w, const ActT* x_row, uint32_t row, uint32_t lane)
{
    const __nv_bfloat16* wp = w.data + static_cast<uint64_t>(row) * w.H;
    float acc = 0.0f;
    for (uint32_t k = lane * 8u; k < w.H; k += 256u) {
        const uint4  wv = sparkles::sm121::ld_cs_u4(wp + k);
        const float4 x0 = load_act_f4_ext<ActT>(x_row + k);
        const float4 x1 = load_act_f4_ext<ActT>(x_row + k + 4u);
        acc += sparkles::sm121::bf16_oct_dot(wv, x0, x1);
    }
    return sparkles::sm121::warp_sum(acc);
}

template <typename WeightViewT, typename ActT>
__device__ __forceinline__ float exact_row_dot_ext(
    const WeightViewT& w, const ActT* x_row, uint32_t row, uint32_t lane);

template <>
__device__ __forceinline__ float exact_row_dot_ext<q2::Fp8RowWeightView, float>(
    const q2::Fp8RowWeightView& w, const float* x_row, uint32_t row, uint32_t lane)
{
    return exact_row_dot_fp8_ext<float>(w, x_row, row, lane);
}
template <>
__device__ __forceinline__ float exact_row_dot_ext<q2::Fp8RowWeightView, __nv_bfloat16>(
    const q2::Fp8RowWeightView& w, const __nv_bfloat16* x_row, uint32_t row, uint32_t lane)
{
    return exact_row_dot_fp8_ext<__nv_bfloat16>(w, x_row, row, lane);
}
template <>
__device__ __forceinline__ float exact_row_dot_ext<q2::Fp8RowWeightView, __half>(
    const q2::Fp8RowWeightView& w, const __half* x_row, uint32_t row, uint32_t lane)
{
    return exact_row_dot_fp8_ext<__half>(w, x_row, row, lane);
}
template <>
__device__ __forceinline__ float exact_row_dot_ext<q2::Bf16WeightView, float>(
    const q2::Bf16WeightView& w, const float* x_row, uint32_t row, uint32_t lane)
{
    return exact_row_dot_bf16_ext<float>(w, x_row, row, lane);
}
template <>
__device__ __forceinline__ float exact_row_dot_ext<q2::Bf16WeightView, __nv_bfloat16>(
    const q2::Bf16WeightView& w, const __nv_bfloat16* x_row, uint32_t row, uint32_t lane)
{
    return exact_row_dot_bf16_ext<__nv_bfloat16>(w, x_row, row, lane);
}
template <>
__device__ __forceinline__ float exact_row_dot_ext<q2::Bf16WeightView, __half>(
    const q2::Bf16WeightView& w, const __half* x_row, uint32_t row, uint32_t lane)
{
    return exact_row_dot_bf16_ext<__half>(w, x_row, row, lane);
}

/* ============================================================================
 * 2. Zero-Host-Sync CUDA-Graph-Safe Exact Device Fallback Kernel
 *
 * Fast path (>99.99% of steps): every CTA reads immutable flags[0..T-1],
 * sees zero work, and returns immediately (~2-3 us). Stage 2 already rescores
 * directly in exact FP32 (for launch_f32), eliminating tie_rescore stalls!
 *
 * Slow path (only for flagged rows):
 *   - flags[t] != 0: all gridDim.x CTAs cooperatively scan ALL V rows with exact
 *     target weights & exact input activations, reducing via 64-bit atomicMax with
 *     deterministic smallest-ID tie-breaking.
 *   - Last arriving CTA writes exact out_tokens[t] (and optional out_top1_logit[t]),
 *     increments telemetry counter, and cleanly resets reduction state to 0 for the
 *     next call / CUDA Graph replay.
 * ============================================================================ */

template <typename WeightViewT, typename ActT, bool ALLOW_TIE_RESCORE>
__global__ void __launch_bounds__(128) k_qwen4_q2_exact_fallback(
    WeightViewT w,
    const ActT* __restrict__ x,
    const uint32_t* __restrict__ flags,
    const float* __restrict__ in_top1_logit,
    const float* __restrict__ in_top2_logit,
    const int32_t* __restrict__ cand_ids,
    const uint32_t* __restrict__ cand_count,
    uint64_t* __restrict__ fb_best_packed,
    uint32_t* __restrict__ fb_done_ctas,
    int32_t* __restrict__ out_tokens,
    float* __restrict__ out_top1_logit,
    uint64_t* __restrict__ d_fallback_count,
    uint64_t* __restrict__ d_tie_rescore_cnt,
    uint32_t T,
    uint32_t max_candidates,
    float output_multiplier,
    float softcap,
    float tie_guard)
{
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    /* Copy Stage-2 top1_logit to caller buffer if requested (fallback/tie-break overwrites flagged rows below). */
    if (out_top1_logit && blockIdx.x == 0u) {
        for (uint32_t t = tid; t < T; t += 128u) {
            out_top1_logit[t] = in_top1_logit[t];
        }
    }

    /* Fast path: single-pass immutable check across T <= 32 rows (zero SMEM, zero barriers, zero atomics). */
    bool any_work = false;
    for (uint32_t t = 0u; t < T; ++t) {
        if (flags[t] != 0u) {
            any_work = true;
            break;
        }
        if constexpr (ALLOW_TIE_RESCORE) {
            if (tie_guard > 0.0f) {
                const float v1 = in_top1_logit[t];
                const float v2 = in_top2_logit[t];
                if (v2 > -1e30f && (v1 - v2) < tie_guard) {
                    any_work = true;
                    break;
                }
            }
        }
    }
    if (!any_work) return;

    __shared__ uint64_t s_warp_best[4];

    for (uint32_t t = 0u; t < T; ++t) {
        const bool do_full = (flags[t] != 0u);
        bool       do_tie  = false;
        if constexpr (ALLOW_TIE_RESCORE) {
            if (!do_full && tie_guard > 0.0f) {
                const float v1 = in_top1_logit[t];
                const float v2 = in_top2_logit[t];
                if (v2 > -1e30f && (v1 - v2) < tie_guard) {
                    do_tie = true;
                }
            }
        }
        if (!do_full && !do_tie) continue;

        const ActT* x_row = x + static_cast<uint64_t>(t) * w.H;
        uint64_t    best_packed = 0ull;

        if (do_full) {
            const uint32_t row_start = blockIdx.x * 4u + warp;
            const uint32_t row_step  = gridDim.x * 4u;
            for (uint32_t r = row_start; r < w.V; r += row_step) {
                const float dot = exact_row_dot_ext<WeightViewT, ActT>(w, x_row, r, lane);
                if (lane == 0u) {
                    const float v = dot * output_multiplier;
                    if (!isnan(v)) {
                        const uint64_t p = pack_logit_row_u64(v, r);
                        if (p > best_packed) best_packed = p;
                    }
                }
            }
        } else {
            const uint32_t n_cand   = cand_count[t];
            const int32_t* ids_row  = cand_ids + static_cast<uint64_t>(t) * max_candidates;
            const uint32_t ci_start = blockIdx.x * 4u + warp;
            const uint32_t ci_step  = gridDim.x * 4u;
            for (uint32_t ci = ci_start; ci < n_cand; ci += ci_step) {
                const int32_t r = ids_row[ci];
                if (r >= 0 && static_cast<uint32_t>(r) < w.V) {
                    const float dot = exact_row_dot_ext<WeightViewT, ActT>(w, x_row, static_cast<uint32_t>(r), lane);
                    if (lane == 0u) {
                        const float v = dot * output_multiplier;
                        if (!isnan(v)) {
                            const uint64_t p = pack_logit_row_u64(v, static_cast<uint32_t>(r));
                            if (p > best_packed) best_packed = p;
                        }
                    }
                }
            }
        }

        if (lane == 0u) s_warp_best[warp] = best_packed;
        __syncthreads();

        if (tid == 0u) {
            uint64_t cta_best = s_warp_best[0];
            if (s_warp_best[1] > cta_best) cta_best = s_warp_best[1];
            if (s_warp_best[2] > cta_best) cta_best = s_warp_best[2];
            if (s_warp_best[3] > cta_best) cta_best = s_warp_best[3];

            if (cta_best != 0ull) {
                atomicMax(reinterpret_cast<unsigned long long*>(&fb_best_packed[t]),
                          static_cast<unsigned long long>(cta_best));
            }
            __threadfence();
            const uint32_t arrived = atomicAdd(&fb_done_ctas[t], 1u) + 1u;
            if (arrived == gridDim.x) {
                const uint64_t win = static_cast<uint64_t>(
                    atomicOr(reinterpret_cast<unsigned long long*>(&fb_best_packed[t]), 0ull));
                if (win != 0ull) {
                    const int32_t win_id = static_cast<int32_t>(
                        0xFFFFFFFFu - static_cast<uint32_t>(win & 0xFFFFFFFFull));
                    const float win_val = q2::detail::ordered_u32_to_float(
                        static_cast<uint32_t>(win >> 32));
                    out_tokens[t] = win_id;
                    if (out_top1_logit) {
                        out_top1_logit[t] = q2::detail::apply_softcap_f32(win_val, softcap);
                    }
                } else if (do_full) {
                    out_tokens[t] = 0;
                    if (out_top1_logit) out_top1_logit[t] = -FLT_MAX;
                }
                /* Reset per-row reduction state cleanly for the next launch / CUDA Graph replay. */
                fb_best_packed[t] = 0ull;
                fb_done_ctas[t]   = 0u;
                if (do_full) {
                    if (d_fallback_count) {
                        atomicAdd(reinterpret_cast<unsigned long long*>(d_fallback_count), 1ull);
                    }
                } else {
                    if (d_tie_rescore_cnt) {
                        atomicAdd(reinterpret_cast<unsigned long long*>(d_tie_rescore_cnt), 1ull);
                    }
                }
            }
        }
        __syncthreads();
    }
}

/* ============================================================================
 * 3. Sprint 31C Block-64 Affine Q2 Screening + FP16 approx_logits (158.92 MB)
 *    - Halves meta table (63.57 MB -> 31.78 MB, -31.78 MiB VRAM & DRAM/step).
 *    - Halves Stage-1A/1B approx_logits DRAM traffic via FP16 storage.
 *    - Zero-reload SMEM X cache for T<=8, H==2048 (0 __syncthreads() in loop!).
 *    - Exact Stage-2 FP32 rescore + zero-sync exact fallback guarantees 100.000%
 *      bit-exact greedy argmax on every input (STACK:0 LOCAL:0, CALL.REL == 0).
 * ============================================================================ */

static inline size_t q2_b64_meta_bytes(uint32_t V, uint32_t H) {
    return static_cast<size_t>(q2::q2_padded_rows(V)) * static_cast<size_t>(H >> 4);
}

template <bool IS_FP8>
__global__ void __launch_bounds__(256) k_qwen4_build_q2_b64(
    const void* __restrict__ w_data,
    const float* __restrict__ w_row_scales,
    float global_scale,
    uint32_t* __restrict__ dst_codes,
    __half2* __restrict__ dst_meta64,
    uint32_t V,
    uint32_t H)
{
    const uint32_t num_rt = (V + 15u) >> 4;
    const uint32_t tid    = threadIdx.x;
    const uint32_t warp   = tid >> 5; /* 0..7 */
    const uint32_t lane   = tid & 31u;

    __shared__ uint32_t s_codes[256];
    __shared__ __half2  s_meta[64];
    __shared__ float    s_rsc[16];

    for (uint32_t rt = blockIdx.x; rt < num_rt; rt += gridDim.x) {
        const uint32_t r_base = rt << 4;
        uint32_t* tc = dst_codes  + static_cast<uint64_t>(rt) * H;
        __half2*  tm = dst_meta64 + static_cast<uint64_t>(rt) * (H >> 2);

        if constexpr (IS_FP8) {
            if (tid < 16u) {
                const uint32_t r = r_base + tid;
                s_rsc[tid] = (r < V) ? (w_row_scales ? (w_row_scales[r] * global_scale) : global_scale) : 0.0f;
            }
            __syncthreads();
        }

        for (uint32_t k0 = 0u; k0 < H; k0 += 256u) {
            const uint32_t t_dst  = warp & 3u;
            const uint32_t half_r = warp >> 2;
            const uint32_t k_blk  = k0 + (t_dst << 6);

            for (uint32_t g_dst = 0u; g_dst < 8u; ++g_dst) {
                const uint32_t r_loc = (half_r << 3) | g_dst;
                const uint32_t row   = r_base + r_loc;
                float v0 = 0.0f, v1 = 0.0f;
                if (row < V) {
                    if constexpr (IS_FP8) {
                        const float rsc = s_rsc[r_loc];
                        const uint8_t* rp = reinterpret_cast<const uint8_t*>(w_data) + static_cast<uint64_t>(row) * H + k_blk;
                        v0 = fminf(fmaxf(q2::detail::e4m3_byte_to_f32(rp[lane]) * rsc, -65000.0f), 65000.0f);
                        v1 = fminf(fmaxf(q2::detail::e4m3_byte_to_f32(rp[lane + 32u]) * rsc, -65000.0f), 65000.0f);
                    } else {
                        const __nv_bfloat16* rp = reinterpret_cast<const __nv_bfloat16*>(w_data) + static_cast<uint64_t>(row) * H + k_blk;
                        v0 = fminf(fmaxf(__bfloat162float(rp[lane]), -65000.0f), 65000.0f);
                        v1 = fminf(fmaxf(__bfloat162float(rp[lane + 32u]), -65000.0f), 65000.0f);
                    }
                }
                const float w_min = q2::detail::warp_min(fminf(v0, v1));
                const float w_max = sparkles::sm121::warp_max(fmaxf(v0, v1));
                const __half sc_h = __float2half_rn((w_max - w_min) * (1.0f / 3.0f));
                const __half mn_h = __float2half_rn(w_min);
                const float  sc_q = __half2float(sc_h);
                const float  mn_q = __half2float(mn_h);
                const float  inv  = (sc_q > 0.0f) ? sparkles::sm121::fast_rcp_f32(sc_q) : 0.0f;

                auto pack16 = [&](float v) -> uint32_t {
                    uint32_t q = 0u;
                    if (sc_q > 0.0f) {
                        q = static_cast<uint32_t>(__float2int_rn(fminf(fmaxf((v - mn_q) * inv, 0.0f), 3.0f)));
                    }
                    const uint32_t jj    = lane & 15u;
                    const uint32_t shift = ((jj & 1u) << 4) | ((jj >> 1) << 1);
                    uint32_t bits = q << shift;
                    #pragma unroll
                    for (int off = 8; off > 0; off >>= 1) {
                        bits |= __shfl_xor_sync(0xffffffffu, bits, off);
                    }
                    return bits;
                };

                const uint32_t b0 = pack16(v0);
                const uint32_t b1 = pack16(v1);
                const uint32_t lane_dst = (g_dst << 2) | t_dst;
                const uint32_t c_slot   = (lane_dst << 3) + (half_r << 2);
                if (lane == 0u) {
                    s_codes[c_slot + 0u] = b0;
                    s_codes[c_slot + 2u] = b1;
                    s_meta[(lane_dst << 1) + half_r] = __halves2half2(sc_h, mn_h);
                } else if (lane == 16u) {
                    s_codes[c_slot + 1u] = b0;
                    s_codes[c_slot + 3u] = b1;
                }
            }
            __syncthreads();
            tc[k0 + tid] = s_codes[tid];
            if (tid < 64u) tm[(k0 >> 2) + tid] = s_meta[tid];
            __syncthreads();
        }
    }
}

template <typename ActT>
__global__ void __launch_bounds__(256) k_qwen4_q2_b64_prep_x(
    const ActT* __restrict__ x,
    __half* __restrict__ x_fp16,
    float* __restrict__ x_scale,
    float* __restrict__ x_blk64_sum,
    uint32_t* __restrict__ approx_max_u32,
    uint32_t* __restrict__ pri_count,
    uint32_t* __restrict__ sec_count,
    uint32_t* __restrict__ cand_count,
    uint32_t* __restrict__ overflow_flag,
    uint32_t* __restrict__ fallback_flags,
    uint32_t T,
    uint32_t H)
{
    const uint32_t t = blockIdx.x;
    if (t >= T) return;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    const ActT* x_row = x + static_cast<uint64_t>(t) * H;
    __half* dst_row   = x_fp16 + static_cast<uint64_t>(t) * H;

    float local_max = 0.0f;
    if constexpr (sizeof(ActT) == 4) {
        const float4* x4 = reinterpret_cast<const float4*>(x_row);
        const uint32_t H4 = H >> 2;
        for (uint32_t k4 = tid; k4 < H4; k4 += 256u) {
            const float4 v = x4[k4];
            local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
    } else {
        for (uint32_t k = tid; k < H; k += 256u) {
            local_max = fmaxf(local_max, fabsf(q2::detail::act_to_f32<ActT>(x_row[k])));
        }
    }
    local_max = sparkles::sm121::warp_max(local_max);
    __shared__ float s_max[8];
    if (lane == 0u) s_max[warp] = local_max;
    __syncthreads();

    if (warp == 0u) {
        float v = (lane < 8u) ? s_max[lane] : 0.0f;
        v = sparkles::sm121::warp_max(v);
        if (lane == 0u) {
            s_max[0]          = v;
            x_scale[t]        = (v > 0.0f) ? (v * (1.0f / 16.0f)) : 1.0f;
            approx_max_u32[t] = 0u;
            pri_count[t]      = 0u;
            sec_count[t]      = 0u;
            cand_count[t]     = 0u;
            overflow_flag[t]  = 0u;
            fallback_flags[t] = 0u;
        }
    }
    __syncthreads();

    const float tok_max = s_max[0];
    const float inv_sc  = (tok_max > 0.0f) ? (16.0f * sparkles::sm121::fast_rcp_f32(tok_max)) : 0.0f;
    const uint32_t n_blk64 = H >> 6;
    float* blk_row = x_blk64_sum + static_cast<uint64_t>(t) * n_blk64;

    if constexpr (sizeof(ActT) == 4) {
        const float4* x4 = reinterpret_cast<const float4*>(x_row);
        uint2* dst2      = reinterpret_cast<uint2*>(dst_row);
        for (uint32_t b = warp; b < n_blk64; b += 8u) {
            float s_loc = 0.0f;
            if (lane < 16u) {
                const uint32_t k4 = (b << 4) + lane;
                const float4 v = x4[k4];
                const __half h0 = __float2half_rn(v.x * inv_sc);
                const __half h1 = __float2half_rn(v.y * inv_sc);
                const __half h2 = __float2half_rn(v.z * inv_sc);
                const __half h3 = __float2half_rn(v.w * inv_sc);
                const __half2 p0 = __halves2half2(h0, h1);
                const __half2 p1 = __halves2half2(h2, h3);
                uint32_t u0, u1;
                memcpy(&u0, &p0, sizeof(u0));
                memcpy(&u1, &p1, sizeof(u1));
                dst2[k4] = make_uint2(u0, u1);
                s_loc = (__half2float(h0) + __half2float(h1)) + (__half2float(h2) + __half2float(h3));
            }
            const float s = sparkles::sm121::warp_sum(s_loc);
            if (lane == 0u) blk_row[b] = s;
        }
    } else {
        for (uint32_t b = warp; b < n_blk64; b += 8u) {
            const uint32_t k0 = (b << 6) + lane;
            const __half h0 = __float2half_rn(q2::detail::act_to_f32<ActT>(x_row[k0]) * inv_sc);
            const __half h1 = __float2half_rn(q2::detail::act_to_f32<ActT>(x_row[k0 + 32u]) * inv_sc);
            dst_row[k0]       = h0;
            dst_row[k0 + 32u] = h1;
            const float s = sparkles::sm121::warp_sum(__half2float(h0) + __half2float(h1));
            if (lane == 0u) blk_row[b] = s;
        }
    }
}

__global__ void __launch_bounds__(128, 6) k_qwen4_q2_b64_screen_t1(
    const uint32_t* __restrict__ codes,
    const __half2* __restrict__ meta64,
    const __half* __restrict__ x_fp16,
    const float* __restrict__ x_scale,
    const float* __restrict__ x_blk64_sum,
    __half* __restrict__ approx_logits_f16,
    float* __restrict__ cta_max_out,
    uint32_t* __restrict__ approx_max_u32,
    uint32_t V,
    uint32_t H,
    float output_multiplier)
{
    extern __shared__ uint8_t dyn_smem[];
    uint4* s_x_u4  = reinterpret_cast<uint4*>(dyn_smem);
    float* s_x_sum = reinterpret_cast<float*>(dyn_smem + H * sizeof(__half));

    const uint32_t tid     = threadIdx.x;
    const uint32_t warp    = tid >> 5;
    const uint32_t lane    = tid & 31u;
    const uint32_t g       = lane >> 2;
    const uint32_t t       = lane & 3u;
    const uint32_t num_rt  = (V + 15u) >> 4;
    const uint32_t n_blk64 = H >> 6;

    const uint4* x_u4_g = reinterpret_cast<const uint4*>(x_fp16);
    for (uint32_t i = tid; i < (H >> 3); i += 128u) s_x_u4[i] = x_u4_g[i];
    for (uint32_t b = tid; b < n_blk64; b += 128u)  s_x_sum[b] = x_blk64_sum[b];
    __syncthreads();

    const float final_scale = x_scale[0] * output_multiplier;
    const uint64_t l2_pol   = sparkles::sm121::l2_evict_first_policy();
    const uint32_t* meta_u32 = reinterpret_cast<const uint32_t*>(meta64);

    const uint32_t rt_step = gridDim.x * 4u;

    float local_max = -FLT_MAX;
    bool  saw_nan   = false;

    auto dot_u32_pair_h2 = [](uint32_t c0, uint32_t c1, const uint4& x0, const uint4& x1,
                              uint32_t& a0_lo, uint32_t& a0_hi, uint32_t& a1_lo, uint32_t& a1_hi) {
        a0_lo = q2::detail::hfma2_u32(q2::detail::q2_extract_q_h2<0>(c0), x0.x, a0_lo);
        a0_hi = q2::detail::hfma2_u32(q2::detail::q2_extract_q_h2<1>(c0), x0.y, a0_hi);
        a1_lo = q2::detail::hfma2_u32(q2::detail::q2_extract_q_h2<0>(c1), x0.x, a1_lo);
        a1_hi = q2::detail::hfma2_u32(q2::detail::q2_extract_q_h2<1>(c1), x0.y, a1_hi);
        a0_lo = q2::detail::hfma2_u32(q2::detail::q2_extract_q_h2<2>(c0), x0.z, a0_lo);
        a0_hi = q2::detail::hfma2_u32(q2::detail::q2_extract_q_h2<3>(c0), x0.w, a0_hi);
        a1_lo = q2::detail::hfma2_u32(q2::detail::q2_extract_q_h2<2>(c1), x0.z, a1_lo);
        a1_hi = q2::detail::hfma2_u32(q2::detail::q2_extract_q_h2<3>(c1), x0.w, a1_hi);
        const uint32_t c0h = c0 >> 8;
        const uint32_t c1h = c1 >> 8;
        a0_lo = q2::detail::hfma2_u32(q2::detail::q2_extract_q_h2<0>(c0h), x1.x, a0_lo);
        a0_hi = q2::detail::hfma2_u32(q2::detail::q2_extract_q_h2<1>(c0h), x1.y, a0_hi);
        a1_lo = q2::detail::hfma2_u32(q2::detail::q2_extract_q_h2<0>(c1h), x1.x, a1_lo);
        a1_hi = q2::detail::hfma2_u32(q2::detail::q2_extract_q_h2<1>(c1h), x1.y, a1_hi);
        a0_lo = q2::detail::hfma2_u32(q2::detail::q2_extract_q_h2<2>(c0h), x1.z, a0_lo);
        a0_hi = q2::detail::hfma2_u32(q2::detail::q2_extract_q_h2<3>(c0h), x1.w, a0_hi);
        a1_lo = q2::detail::hfma2_u32(q2::detail::q2_extract_q_h2<2>(c1h), x1.z, a1_lo);
        a1_hi = q2::detail::hfma2_u32(q2::detail::q2_extract_q_h2<3>(c1h), x1.w, a1_hi);
    };

    for (uint32_t rt = blockIdx.x * 4u + warp; rt < num_rt; rt += rt_step) {
        const uint32_t r0 = (rt << 4) + g;
        const uint32_t r1 = r0 + 8u;
        const uint32_t* tc = codes    + static_cast<uint64_t>(rt) * H;
        const uint32_t* tm = meta_u32 + static_cast<uint64_t>(rt) * (H >> 2);

        float acc0 = 0.0f, acc1 = 0.0f;
        for (uint32_t k0 = 0u; k0 < H; k0 += 256u) {
            uint4 c0, c1;
            sparkles::sm121::ld_evict_first_256b_u8(tc + k0 + (lane << 3), l2_pol, c0, c1);
            const uint2 m01 = sparkles::sm121::ld_evict_first_u2(tm + (k0 >> 2) + (lane << 1), l2_pol);

            const uint32_t k_lane = k0 + (t << 6);
            const uint32_t x4_off = k_lane >> 3;
            const uint32_t b64    = k_lane >> 6;

            uint32_t a0_lo = 0u, a0_hi = 0u, a1_lo = 0u, a1_hi = 0u;
            dot_u32_pair_h2(c0.x, c1.x, s_x_u4[x4_off + 0u], s_x_u4[x4_off + 1u], a0_lo, a0_hi, a1_lo, a1_hi);
            dot_u32_pair_h2(c0.y, c1.y, s_x_u4[x4_off + 2u], s_x_u4[x4_off + 3u], a0_lo, a0_hi, a1_lo, a1_hi);
            dot_u32_pair_h2(c0.z, c1.z, s_x_u4[x4_off + 4u], s_x_u4[x4_off + 5u], a0_lo, a0_hi, a1_lo, a1_hi);
            dot_u32_pair_h2(c0.w, c1.w, s_x_u4[x4_off + 6u], s_x_u4[x4_off + 7u], a0_lo, a0_hi, a1_lo, a1_hi);

            const float  sx  = s_x_sum[b64];
            const float2 sm0 = q2::detail::f16x2_to_f32x2(m01.x);
            const float2 sm1 = q2::detail::f16x2_to_f32x2(m01.y);
            acc0 = fmaf(sm0.x, q2::detail::half2_sum_f32(a0_lo) + q2::detail::half2_sum_f32(a0_hi), fmaf(sm0.y, sx, acc0));
            acc1 = fmaf(sm1.x, q2::detail::half2_sum_f32(a1_lo) + q2::detail::half2_sum_f32(a1_hi), fmaf(sm1.y, sx, acc1));
        }

        acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
        acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1);
        acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
        acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1);

        if (t == 0u) {
            if (r0 < V) {
                const float v0 = acc0 * final_scale;
                if (!isfinite(v0) || fabsf(v0) > 60000.0f) {
                    saw_nan = true;
                    approx_logits_f16[r0] = __float2half_rn(0.0f);
                } else {
                    approx_logits_f16[r0] = __float2half_rn(v0);
                    local_max = fmaxf(local_max, v0);
                }
            }
            if (r1 < V) {
                const float v1 = acc1 * final_scale;
                if (!isfinite(v1) || fabsf(v1) > 60000.0f) {
                    saw_nan = true;
                    approx_logits_f16[r1] = __float2half_rn(0.0f);
                } else {
                    approx_logits_f16[r1] = __float2half_rn(v1);
                    local_max = fmaxf(local_max, v1);
                }
            }
        }
    }

    local_max = sparkles::sm121::warp_max(local_max);
    const uint32_t nan_mask = __ballot_sync(0xffffffffu, saw_nan);
    __shared__ float    s_wmax[4];
    __shared__ uint32_t s_wnan[4];
    if (lane == 0u) {
        s_wmax[warp] = local_max;
        s_wnan[warp] = (nan_mask != 0u) ? 1u : 0u;
    }
    __syncthreads();
    if (tid == 0u) {
        const float    cmax = fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3]));
        const uint32_t cnan = s_wnan[0] | s_wnan[1] | s_wnan[2] | s_wnan[3];
        if (cta_max_out != nullptr) cta_max_out[blockIdx.x] = cmax;
        if (cnan) {
            atomicMax(&approx_max_u32[0], 0xFFFFFFFFu);
        } else if (cmax > -FLT_MAX || blockIdx.x == 0u) {
            atomicMax(&approx_max_u32[0], q2::detail::float_to_ordered_u32(cmax));
        }
    }
}

__device__ __forceinline__ void q2_b64_store_tile_coalesced(
    __half* __restrict__ approx_logits_f16,
    float d0, float d1, float d2, float d3,
    float s0, float s1,
    float& local_max0, float& local_max1,
    uint32_t& saw_nan_mask,
    uint32_t b0_bit, uint32_t b1_bit,
    uint32_t mt_base_tok,
    uint32_t rt, bool has_rt,
    uint32_t r0, uint32_t r1, bool valid0, bool valid1,
    uint32_t lane, uint32_t g, uint32_t t,
    uint32_t T, uint32_t V)
{
    const uint32_t t0 = mt_base_tok + (t << 1);
    const uint32_t t1 = t0 + 1u;

    auto conv_track = [&](float dv, float sc, bool val_r, bool val_t,
                          float& lmax, uint32_t nan_bit) -> uint32_t {
        if (!val_r || !val_t) return 0u;
        const float v = dv * sc;
        if (!isfinite(v) || fabsf(v) > 60000.0f) {
            saw_nan_mask |= nan_bit;
            return 0u;
        }
        lmax = fmaxf(lmax, v);
        const __half h = __float2half_rn(v);
        uint16_t bits;
        memcpy(&bits, &h, sizeof(bits));
        return static_cast<uint32_t>(bits);
    };

    const uint32_t h0 = conv_track(d0, s0, valid0, t0 < T, local_max0, b0_bit);
    const uint32_t h1 = conv_track(d1, s1, valid0, t1 < T, local_max1, b1_bit);
    const uint32_t h2 = conv_track(d2, s0, valid1, t0 < T, local_max0, b0_bit);
    const uint32_t h3 = conv_track(d3, s1, valid1, t1 < T, local_max1, b1_bit);

    if ((V & 1u) == 0u && (((uintptr_t)approx_logits_f16 & 3u) == 0u)) {
        const uint32_t h0_o = __shfl_xor_sync(0xffffffffu, h0, 4);
        const uint32_t h1_o = __shfl_xor_sync(0xffffffffu, h1, 4);
        const uint32_t h2_o = __shfl_xor_sync(0xffffffffu, h2, 4);
        const uint32_t h3_o = __shfl_xor_sync(0xffffffffu, h3, 4);
        const bool even_g   = ((g & 1u) == 0u);
        const uint32_t pair_lo = even_g ? (h0 | (h0_o << 16)) : (h1_o | (h1 << 16));
        const uint32_t pair_hi = even_g ? (h2 | (h2_o << 16)) : (h3_o | (h3 << 16));

        const uint32_t tok_q    = lane >> 3;
        const uint32_t p_idx    = lane & 7u;
        const uint32_t p3       = p_idx & 3u;
        const uint32_t row_pair = (rt << 3) + p_idx;
        const bool valid_pair   = has_rt && ((row_pair << 1) + 1u < V);
        uint32_t* approx_u32    = reinterpret_cast<uint32_t*>(approx_logits_f16);
        const uint64_t V2       = static_cast<uint64_t>(V >> 1);

        const uint32_t src_a = (p3 << 3) | ((tok_q & 1u) << 2) | (tok_q >> 1);
        const uint32_t lo_a  = __shfl_sync(0xffffffffu, pair_lo, src_a);
        const uint32_t hi_a  = __shfl_sync(0xffffffffu, pair_hi, src_a);
        const uint32_t tok_a = mt_base_tok + tok_q;
        if (valid_pair && tok_a < T) {
            approx_u32[static_cast<uint64_t>(tok_a) * V2 + row_pair] = (p_idx < 4u) ? lo_a : hi_a;
        }

        const uint32_t src_b = (p3 << 3) | ((tok_q & 1u) << 2) | ((tok_q >> 1) + 2u);
        const uint32_t lo_b  = __shfl_sync(0xffffffffu, pair_lo, src_b);
        const uint32_t hi_b  = __shfl_sync(0xffffffffu, pair_hi, src_b);
        const uint32_t tok_b = mt_base_tok + 4u + tok_q;
        if (valid_pair && tok_b < T) {
            approx_u32[static_cast<uint64_t>(tok_b) * V2 + row_pair] = (p_idx < 4u) ? lo_b : hi_b;
        }
    } else {
        auto u16_to_h = [](uint32_t u) -> __half {
            const uint16_t b = static_cast<uint16_t>(u);
            __half h;
            memcpy(&h, &b, sizeof(h));
            return h;
        };
        if (valid0) {
            if (t0 < T) approx_logits_f16[static_cast<uint64_t>(t0) * V + r0] = u16_to_h(h0);
            if (t1 < T) approx_logits_f16[static_cast<uint64_t>(t1) * V + r0] = u16_to_h(h1);
        }
        if (valid1) {
            if (t0 < T) approx_logits_f16[static_cast<uint64_t>(t0) * V + r1] = u16_to_h(h2);
            if (t1 < T) approx_logits_f16[static_cast<uint64_t>(t1) * V + r1] = u16_to_h(h3);
        }
    }
}

/* M_FULL_ROWS == 4 (16 KiB SMEM -> 6 CTAs/SM for T=2..4!), 0 (streaming x_tile: 8 KiB -> 6 CTAs/SM for T=5..8!).
 * Each CTA owns a contiguous row-tile range [rt_beg, rt_end) and emits ONE single cta_max float per token at CTA exit
 * -> ZERO inner-loop overhead AND 12x-60x less DRAM read traffic in Stage-1B compact! */
template <int M_TILES, int M_FULL_ROWS>
__global__ void __launch_bounds__(128, (M_FULL_ROWS == 8) ? 3 : ((M_FULL_ROWS == 4 || M_TILES == 1) ? 6 : ((M_TILES == 2) ? 5 : 4)))
k_qwen4_q2_b64_screen_tc(
    const uint32_t* __restrict__ codes,
    const __half2* __restrict__ meta64,
    const __half* __restrict__ x_fp16,
    const float* __restrict__ x_scale,
    __half* __restrict__ approx_logits_f16,
    float* __restrict__ cta_max_out,
    uint32_t* __restrict__ approx_max_u32,
    uint32_t T,
    uint32_t V,
    uint32_t H,
    uint32_t cta_stride,
    float output_multiplier)
{
    constexpr bool     FULL_X_SMEM = (M_FULL_ROWS > 0);
    constexpr int      M_MAX       = M_TILES * 8;
    constexpr int      STAGES      = (!FULL_X_SMEM && M_TILES <= 3) ? 2 : 1;
    constexpr uint32_t K_Q4        = 64u;

    __shared__ union {
        uint2 x_full[FULL_X_SMEM ? M_FULL_ROWS : 1][FULL_X_SMEM ? 512 : 1];
        uint2 x_tile[FULL_X_SMEM ? 1 : STAGES][FULL_X_SMEM ? 1 : M_MAX][FULL_X_SMEM ? 1 : K_Q4];
        struct {
            float    wmax[4][M_MAX];
            uint32_t wnan[4][M_MAX];
        } red;
    } smem;

    const uint32_t tid      = threadIdx.x;
    const uint32_t warp     = tid >> 5;
    const uint32_t lane     = tid & 31u;
    const uint32_t g        = lane >> 2;
    const uint32_t t        = lane & 3u;
    const uint32_t h_u4     = H >> 3;
    const uint32_t num_rt   = (V + 15u) >> 4;
    const uint4*   x_u4_g   = reinterpret_cast<const uint4*>(x_fp16);
    const uint32_t* meta_u32 = reinterpret_cast<const uint32_t*>(meta64);
    const uint64_t l2_pol   = sparkles::sm121::l2_evict_first_policy();

    if constexpr (FULL_X_SMEM) {
        for (uint32_t idx = tid; idx < static_cast<uint32_t>(M_FULL_ROWS) * 256u; idx += 128u) {
            const uint32_t tok = idx >> 8;
            const uint32_t c2  = idx & 255u;
            const uint32_t c   = c2 << 1;
            const uint32_t cs  = c ^ ((tok & 3u) << 2) ^ ((c & 63u) >> 4);
            const uint4 xv = (tok < T) ? x_u4_g[static_cast<uint64_t>(tok) * h_u4 + c2] : make_uint4(0u, 0u, 0u, 0u);
            smem.x_full[tok][cs]      = make_uint2(xv.x, xv.y);
            smem.x_full[tok][cs ^ 1u] = make_uint2(xv.z, xv.w);
        }
        __syncthreads();
    }

    float local_max0[M_TILES], local_max1[M_TILES];
    float sc0_tok[M_TILES], sc1_tok[M_TILES];
    uint32_t saw_nan_mask = 0u;
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        local_max0[mt] = -FLT_MAX;
        local_max1[mt] = -FLT_MAX;
        const uint32_t t0 = static_cast<uint32_t>(mt) * 8u + (t << 1);
        const uint32_t t1 = t0 + 1u;
        sc0_tok[mt] = (t0 < T) ? (x_scale[t0] * output_multiplier) : 0.0f;
        sc1_tok[mt] = (t1 < T) ? (x_scale[t1] * output_multiplier) : 0.0f;
    }

    constexpr bool USE_CTA_CHUNK = (M_TILES >= 2);
    const uint32_t rt_per_cta = (num_rt + gridDim.x - 1u) / gridDim.x;
    const uint32_t rt_beg     = USE_CTA_CHUNK ? (blockIdx.x * rt_per_cta) : (blockIdx.x * 4u);
    const uint32_t rt_end     = USE_CTA_CHUNK ? ((rt_beg + rt_per_cta < num_rt) ? (rt_beg + rt_per_cta) : num_rt) : num_rt;
    const uint32_t rt_stride  = USE_CTA_CHUNK ? 4u : (gridDim.x * 4u);
    uint32_t stage = 0u;

    for (uint32_t rt_base = rt_beg; rt_base < rt_end; rt_base += rt_stride) {
        const uint32_t rt         = rt_base + warp;
        const bool     has_rt     = (rt < rt_end);
        const uint32_t rt_clamped = has_rt ? rt : 0u;
        const uint32_t r0         = (rt << 4) + g;
        const uint32_t r1         = r0 + 8u;
        const bool     valid0     = has_rt && (r0 < V);
        const bool     valid1     = has_rt && (r1 < V);

        float d[M_TILES][4];
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            d[mt][0] = 0.0f; d[mt][1] = 0.0f; d[mt][2] = 0.0f; d[mt][3] = 0.0f;
        }

        const uint32_t* tc = codes    + static_cast<uint64_t>(rt_clamped) * H;
        const uint32_t* tm = meta_u32 + static_cast<uint64_t>(rt_clamped) * (H >> 2);

        if constexpr (FULL_X_SMEM) {
            for (uint32_t k0 = 0u; k0 < H; k0 += 256u) {
                uint4 c0 = make_uint4(0u, 0u, 0u, 0u), c1 = make_uint4(0u, 0u, 0u, 0u);
                uint2 m01 = make_uint2(0u, 0u);
                if (has_rt) {
                    sparkles::sm121::ld_evict_first_256b_u8(tc + k0 + (lane << 3), l2_pol, c0, c1);
                    m01 = sparkles::sm121::ld_evict_first_u2(tm + (k0 >> 2) + (lane << 1), l2_pol);
                }

                uint32_t sc0, mn0, sc1, mn1;
                q2::detail::unpack_meta_h2(m01.x, sc0, mn0);
                q2::detail::unpack_meta_h2(m01.y, sc1, mn1);

                const uint32_t q0 = k0 >> 2;
                const bool g_in = (g < static_cast<uint32_t>(M_FULL_ROWS));
                const uint32_t g_clamped = g_in ? g : 0u;
                const uint32_t g_swz = ((g_clamped & 3u) << 2) ^ t;

                auto run_u32_4steps = [&](uint32_t w0_u32, uint32_t w1_u32, uint32_t s_base) {
                    auto do_pair = [&](uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t s_off) {
                        const uint32_t c_loc = (t << 4) + s_off;
                        const uint2 xv = g_in ? smem.x_full[g_clamped][(q0 + c_loc) ^ g_swz] : make_uint2(0u, 0u);
                        sparkles::sm121::mma_m16n8k16_f16_f32(
                            d[0][0], d[0][1], d[0][2], d[0][3], a0, a1, a2, a3, xv.x, xv.y);
                    };
                    do_pair(q2::detail::q2_extract_w_h2<0>(w0_u32, sc0, mn0), q2::detail::q2_extract_w_h2<0>(w1_u32, sc1, mn1),
                            q2::detail::q2_extract_w_h2<1>(w0_u32, sc0, mn0), q2::detail::q2_extract_w_h2<1>(w1_u32, sc1, mn1), s_base);
                    do_pair(q2::detail::q2_extract_w_h2<2>(w0_u32, sc0, mn0), q2::detail::q2_extract_w_h2<2>(w1_u32, sc1, mn1),
                            q2::detail::q2_extract_w_h2<3>(w0_u32, sc0, mn0), q2::detail::q2_extract_w_h2<3>(w1_u32, sc1, mn1), s_base + 1u);
                    const uint32_t w0_hi = w0_u32 >> 8;
                    const uint32_t w1_hi = w1_u32 >> 8;
                    do_pair(q2::detail::q2_extract_w_h2<0>(w0_hi, sc0, mn0), q2::detail::q2_extract_w_h2<0>(w1_hi, sc1, mn1),
                            q2::detail::q2_extract_w_h2<1>(w0_hi, sc0, mn0), q2::detail::q2_extract_w_h2<1>(w1_hi, sc1, mn1), s_base + 2u);
                    do_pair(q2::detail::q2_extract_w_h2<2>(w0_hi, sc0, mn0), q2::detail::q2_extract_w_h2<2>(w1_hi, sc1, mn1),
                            q2::detail::q2_extract_w_h2<3>(w0_hi, sc0, mn0), q2::detail::q2_extract_w_h2<3>(w1_hi, sc1, mn1), s_base + 3u);
                };
                run_u32_4steps(c0.x, c1.x, 0u);
                run_u32_4steps(c0.y, c1.y, 4u);
                run_u32_4steps(c0.z, c1.z, 8u);
                run_u32_4steps(c0.w, c1.w, 12u);
            }
        } else {
            for (uint32_t k0 = 0u; k0 < H; k0 += 256u) {
                uint4 c0 = make_uint4(0u, 0u, 0u, 0u), c1 = make_uint4(0u, 0u, 0u, 0u);
                uint2 m01 = make_uint2(0u, 0u);
                if (has_rt) {
                    sparkles::sm121::ld_evict_first_256b_u8(tc + k0 + (lane << 3), l2_pol, c0, c1);
                    m01 = sparkles::sm121::ld_evict_first_u2(tm + (k0 >> 2) + (lane << 1), l2_pol);
                }

                const uint32_t stg = (STAGES == 2) ? stage : 0u;
                const uint32_t u0  = k0 >> 3;
                #pragma unroll
                for (uint32_t idx = tid; idx < static_cast<uint32_t>(M_MAX) * (K_Q4 >> 1); idx += 128u) {
                    const uint32_t tok = idx >> 5;
                    const uint32_t c2  = idx & 31u;
                    const uint32_t c   = c2 << 1;
                    const uint32_t cs  = c ^ ((tok & 3u) << 2) ^ (c >> 4);
                    const uint4 xv = (tok < T)
                        ? x_u4_g[static_cast<uint64_t>(tok) * h_u4 + u0 + c2]
                        : make_uint4(0u, 0u, 0u, 0u);
                    smem.x_tile[stg][tok][cs]      = make_uint2(xv.x, xv.y);
                    smem.x_tile[stg][tok][cs ^ 1u] = make_uint2(xv.z, xv.w);
                }
                __syncthreads();

                uint32_t sc0, mn0, sc1, mn1;
                q2::detail::unpack_meta_h2(m01.x, sc0, mn0);
                q2::detail::unpack_meta_h2(m01.y, sc1, mn1);

                auto run_u32_4steps = [&](uint32_t w0_u32, uint32_t w1_u32, uint32_t s_base) {
                    auto do_pair = [&](uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t s_off) {
                        const uint32_t c_loc = (t << 4) + s_off;
                        #pragma unroll
                        for (int mt = 0; mt < M_TILES; ++mt) {
                            const uint32_t tok = static_cast<uint32_t>(mt) * 8u + g;
                            const uint32_t cs  = c_loc ^ ((tok & 3u) << 2) ^ t;
                            const uint2 xv     = smem.x_tile[stg][tok][cs];
                            sparkles::sm121::mma_m16n8k16_f16_f32(
                                d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0, a1, a2, a3, xv.x, xv.y);
                        }
                    };
                    do_pair(q2::detail::q2_extract_w_h2<0>(w0_u32, sc0, mn0), q2::detail::q2_extract_w_h2<0>(w1_u32, sc1, mn1),
                            q2::detail::q2_extract_w_h2<1>(w0_u32, sc0, mn0), q2::detail::q2_extract_w_h2<1>(w1_u32, sc1, mn1), s_base);
                    do_pair(q2::detail::q2_extract_w_h2<2>(w0_u32, sc0, mn0), q2::detail::q2_extract_w_h2<2>(w1_u32, sc1, mn1),
                            q2::detail::q2_extract_w_h2<3>(w0_u32, sc0, mn0), q2::detail::q2_extract_w_h2<3>(w1_u32, sc1, mn1), s_base + 1u);
                    const uint32_t w0_hi = w0_u32 >> 8;
                    const uint32_t w1_hi = w1_u32 >> 8;
                    do_pair(q2::detail::q2_extract_w_h2<0>(w0_hi, sc0, mn0), q2::detail::q2_extract_w_h2<0>(w1_hi, sc1, mn1),
                            q2::detail::q2_extract_w_h2<1>(w0_hi, sc0, mn0), q2::detail::q2_extract_w_h2<1>(w1_hi, sc1, mn1), s_base + 2u);
                    do_pair(q2::detail::q2_extract_w_h2<2>(w0_hi, sc0, mn0), q2::detail::q2_extract_w_h2<2>(w1_hi, sc1, mn1),
                            q2::detail::q2_extract_w_h2<3>(w0_hi, sc0, mn0), q2::detail::q2_extract_w_h2<3>(w1_hi, sc1, mn1), s_base + 3u);
                };
                run_u32_4steps(c0.x, c1.x, 0u);
                run_u32_4steps(c0.y, c1.y, 4u);
                run_u32_4steps(c0.z, c1.z, 8u);
                run_u32_4steps(c0.w, c1.w, 12u);

                if constexpr (STAGES == 2) stage ^= 1u;
                else __syncthreads();
            }
        }

        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            q2_b64_store_tile_coalesced(
                approx_logits_f16,
                d[mt][0], d[mt][1], d[mt][2], d[mt][3],
                sc0_tok[mt], sc1_tok[mt],
                local_max0[mt], local_max1[mt],
                saw_nan_mask,
                1u << (2 * mt), 1u << (2 * mt + 1),
                static_cast<uint32_t>(mt) * 8u,
                rt, has_rt, r0, r1, valid0, valid1,
                lane, g, t, T, V);
        }
    }

    __syncthreads();
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        float m0 = local_max0[mt];
        float m1 = local_max1[mt];
        uint32_t n0 = (saw_nan_mask >> (2 * mt)) & 1u;
        uint32_t n1 = (saw_nan_mask >> (2 * mt + 1)) & 1u;
        #pragma unroll
        for (int off = 16; off >= 4; off >>= 1) {
            m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, off));
            m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, off));
            n0 |= __shfl_xor_sync(0xffffffffu, n0, off);
            n1 |= __shfl_xor_sync(0xffffffffu, n1, off);
        }
        if (g == 0u) {
            const uint32_t t0 = static_cast<uint32_t>(mt) * 8u + (t << 1);
            smem.red.wmax[warp][t0]      = m0;
            smem.red.wmax[warp][t0 + 1u] = m1;
            smem.red.wnan[warp][t0]      = n0;
            smem.red.wnan[warp][t0 + 1u] = n1;
        }
    }
    __syncthreads();

    if (tid < T) {
        const float cmax = fmaxf(
            fmaxf(smem.red.wmax[0][tid], smem.red.wmax[1][tid]),
            fmaxf(smem.red.wmax[2][tid], smem.red.wmax[3][tid]));
        const uint32_t cnan = smem.red.wnan[0][tid] | smem.red.wnan[1][tid] |
                              smem.red.wnan[2][tid] | smem.red.wnan[3][tid];
        if (cta_max_out != nullptr) cta_max_out[static_cast<uint64_t>(tid) * cta_stride + blockIdx.x] = cmax;
        if (cnan) {
            atomicMax(&approx_max_u32[tid], 0xFFFFFFFFu);
        } else if (cmax > -FLT_MAX || blockIdx.x == 0u) {
            atomicMax(&approx_max_u32[tid], q2::detail::float_to_ordered_u32(cmax));
        }
    }
}

/* Sprint 34D + 35D: Single-Pass Large-Batch Q2-B64 Screening (T in 33..64, M_TILES=6 or 8) + cta_max! */
template <int M_TILES>
__global__ void __launch_bounds__(128, (M_TILES == 8) ? 3 : 4) k_qwen4_q2_b64_screen_tc_large(
    const uint32_t* __restrict__ codes,
    const __half2* __restrict__ meta64,
    const __half* __restrict__ x_fp16,
    const float* __restrict__ x_scale,
    __half* __restrict__ approx_logits_f16,
    float* __restrict__ cta_max_out,
    uint32_t* __restrict__ approx_max_u32,
    uint32_t T,
    uint32_t V,
    uint32_t H,
    uint32_t cta_stride,
    float output_multiplier)
{
    static_assert(M_TILES == 6 || M_TILES == 8, "M_TILES must be 6 or 8");
    constexpr int      M_MAX   = M_TILES * 8;
    constexpr int      M_STAGE = 32;
    constexpr int      MT_STG  = 4;
    constexpr uint32_t K_Q4    = 64u;

    __shared__ union {
        uint2 x_tile[M_STAGE][K_Q4]; /* 16,384 B */
        struct {
            float    wmax[4][M_MAX];
            uint32_t wnan[4][M_MAX];
        } red;
    } smem;

    const uint32_t tid      = threadIdx.x;
    const uint32_t warp     = tid >> 5;
    const uint32_t lane     = tid & 31u;
    const uint32_t g        = lane >> 2;
    const uint32_t t        = lane & 3u;
    const uint32_t h_u4     = H >> 3;
    const uint32_t num_rt   = (V + 15u) >> 4;
    const uint4*   x_u4_g   = reinterpret_cast<const uint4*>(x_fp16);
    const uint32_t* meta_u32 = reinterpret_cast<const uint32_t*>(meta64);
    const uint64_t l2_pol   = sparkles::sm121::l2_evict_first_policy();

    float local_max0[M_TILES], local_max1[M_TILES];
    uint32_t saw_nan_mask = 0u;
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        local_max0[mt] = -FLT_MAX;
        local_max1[mt] = -FLT_MAX;
    }

    const uint32_t rt_per_cta = (num_rt + gridDim.x - 1u) / gridDim.x;
    const uint32_t rt_beg     = blockIdx.x * rt_per_cta;
    const uint32_t rt_end     = (rt_beg + rt_per_cta < num_rt) ? (rt_beg + rt_per_cta) : num_rt;

    for (uint32_t rt_base = rt_beg; rt_base < rt_end; rt_base += 4u) {
        const uint32_t rt         = rt_base + warp;
        const bool     has_rt     = (rt < rt_end);
        const uint32_t rt_clamped = has_rt ? rt : 0u;
        const uint32_t r0         = (rt << 4) + g;
        const uint32_t r1         = r0 + 8u;
        const bool     valid0     = has_rt && (r0 < V);
        const bool     valid1     = has_rt && (r1 < V);

        float d[M_TILES][4];
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            d[mt][0] = 0.0f; d[mt][1] = 0.0f; d[mt][2] = 0.0f; d[mt][3] = 0.0f;
        }

        const uint32_t* tc = codes    + static_cast<uint64_t>(rt_clamped) * H;
        const uint32_t* tm = meta_u32 + static_cast<uint64_t>(rt_clamped) * (H >> 2);

        for (uint32_t k0 = 0u; k0 < H; k0 += 256u) {
            uint4 c0 = make_uint4(0u, 0u, 0u, 0u), c1 = make_uint4(0u, 0u, 0u, 0u);
            uint2 m01 = make_uint2(0u, 0u);
            if (has_rt) {
                sparkles::sm121::ld_evict_first_256b_u8(tc + k0 + (lane << 3), l2_pol, c0, c1);
                m01 = sparkles::sm121::ld_evict_first_u2(tm + (k0 >> 2) + (lane << 1), l2_pol);
            }

            uint32_t sc0, mn0, sc1, mn1;
            q2::detail::unpack_meta_h2(m01.x, sc0, mn0);
            q2::detail::unpack_meta_h2(m01.y, sc1, mn1);

            const uint32_t u0 = k0 >> 3;
            #pragma unroll
            for (int mb = 0; mb < M_TILES; mb += MT_STG) {
                constexpr int mt_cnt = (M_TILES == 6) ? 2 : 4;
                const int active_mt = (mb == 0) ? MT_STG : mt_cnt;
                const uint32_t stage_toks = static_cast<uint32_t>(active_mt) * 8u;
                const uint32_t tok_base   = static_cast<uint32_t>(mb) * 8u;

                for (uint32_t idx = tid; idx < stage_toks * (K_Q4 >> 1); idx += 128u) {
                    const uint32_t ltok = idx >> 5;
                    const uint32_t tok  = tok_base + ltok;
                    const uint32_t c2   = idx & 31u;
                    const uint32_t c    = c2 << 1;
                    const uint32_t cs   = c ^ ((ltok & 3u) << 2) ^ (c >> 4);
                    const uint4 xv = (tok < T)
                        ? x_u4_g[static_cast<uint64_t>(tok) * h_u4 + u0 + c2]
                        : make_uint4(0u, 0u, 0u, 0u);
                    smem.x_tile[ltok][cs]      = make_uint2(xv.x, xv.y);
                    smem.x_tile[ltok][cs ^ 1u] = make_uint2(xv.z, xv.w);
                }
                __syncthreads();

                auto run_u32_4steps = [&](uint32_t w0_u32, uint32_t w1_u32, uint32_t s_base) {
                    auto do_pair = [&](uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t s_off) {
                        const uint32_t c_loc = (t << 4) + s_off;
                        if (mb == 0) {
                            #pragma unroll
                            for (int m = 0; m < MT_STG; ++m) {
                                const uint32_t ltok = static_cast<uint32_t>(m) * 8u + g;
                                const uint32_t cs   = c_loc ^ ((ltok & 3u) << 2) ^ t;
                                const uint2 xv      = smem.x_tile[ltok][cs];
                                sparkles::sm121::mma_m16n8k16_f16_f32(
                                    d[m][0], d[m][1], d[m][2], d[m][3], a0, a1, a2, a3, xv.x, xv.y);
                            }
                        } else {
                            #pragma unroll
                            for (int m = 0; m < mt_cnt; ++m) {
                                const uint32_t ltok = static_cast<uint32_t>(m) * 8u + g;
                                const uint32_t cs   = c_loc ^ ((ltok & 3u) << 2) ^ t;
                                const uint2 xv      = smem.x_tile[ltok][cs];
                                sparkles::sm121::mma_m16n8k16_f16_f32(
                                    d[4 + m][0], d[4 + m][1], d[4 + m][2], d[4 + m][3], a0, a1, a2, a3, xv.x, xv.y);
                            }
                        }
                    };
                    do_pair(q2::detail::q2_extract_w_h2<0>(w0_u32, sc0, mn0), q2::detail::q2_extract_w_h2<0>(w1_u32, sc1, mn1),
                            q2::detail::q2_extract_w_h2<1>(w0_u32, sc0, mn0), q2::detail::q2_extract_w_h2<1>(w1_u32, sc1, mn1), s_base);
                    do_pair(q2::detail::q2_extract_w_h2<2>(w0_u32, sc0, mn0), q2::detail::q2_extract_w_h2<2>(w1_u32, sc1, mn1),
                            q2::detail::q2_extract_w_h2<3>(w0_u32, sc0, mn0), q2::detail::q2_extract_w_h2<3>(w1_u32, sc1, mn1), s_base + 1u);
                    const uint32_t w0_hi = w0_u32 >> 8;
                    const uint32_t w1_hi = w1_u32 >> 8;
                    do_pair(q2::detail::q2_extract_w_h2<0>(w0_hi, sc0, mn0), q2::detail::q2_extract_w_h2<0>(w1_hi, sc1, mn1),
                            q2::detail::q2_extract_w_h2<1>(w0_hi, sc0, mn0), q2::detail::q2_extract_w_h2<1>(w1_hi, sc1, mn1), s_base + 2u);
                    do_pair(q2::detail::q2_extract_w_h2<2>(w0_hi, sc0, mn0), q2::detail::q2_extract_w_h2<2>(w1_hi, sc1, mn1),
                            q2::detail::q2_extract_w_h2<3>(w0_hi, sc0, mn0), q2::detail::q2_extract_w_h2<3>(w1_hi, sc1, mn1), s_base + 3u);
                };
                run_u32_4steps(c0.x, c1.x, 0u);
                run_u32_4steps(c0.y, c1.y, 4u);
                run_u32_4steps(c0.z, c1.z, 8u);
                run_u32_4steps(c0.w, c1.w, 12u);
                __syncthreads();
            }
        }

        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            const uint32_t t0 = static_cast<uint32_t>(mt) * 8u + (t << 1);
            const uint32_t t1 = t0 + 1u;
            const float s0 = (t0 < T) ? (x_scale[t0] * output_multiplier) : 0.0f;
            const float s1 = (t1 < T) ? (x_scale[t1] * output_multiplier) : 0.0f;
            q2_b64_store_tile_coalesced(
                approx_logits_f16,
                d[mt][0], d[mt][1], d[mt][2], d[mt][3],
                s0, s1,
                local_max0[mt], local_max1[mt],
                saw_nan_mask,
                1u << (2 * mt), 1u << (2 * mt + 1),
                static_cast<uint32_t>(mt) * 8u,
                rt, has_rt, r0, r1, valid0, valid1,
                lane, g, t, T, V);
        }
    }

    __syncthreads();
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        float m0 = local_max0[mt];
        float m1 = local_max1[mt];
        uint32_t n0 = (saw_nan_mask >> (2 * mt)) & 1u;
        uint32_t n1 = (saw_nan_mask >> (2 * mt + 1)) & 1u;
        #pragma unroll
        for (int off = 16; off >= 4; off >>= 1) {
            m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, off));
            m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, off));
            n0 |= __shfl_xor_sync(0xffffffffu, n0, off);
            n1 |= __shfl_xor_sync(0xffffffffu, n1, off);
        }
        if (g == 0u) {
            const uint32_t t0 = static_cast<uint32_t>(mt) * 8u + (t << 1);
            smem.red.wmax[warp][t0]      = m0;
            smem.red.wmax[warp][t0 + 1u] = m1;
            smem.red.wnan[warp][t0]      = n0;
            smem.red.wnan[warp][t0 + 1u] = n1;
        }
    }
    __syncthreads();

    if (tid < T) {
        const float cmax = fmaxf(
            fmaxf(smem.red.wmax[0][tid], smem.red.wmax[1][tid]),
            fmaxf(smem.red.wmax[2][tid], smem.red.wmax[3][tid]));
        const uint32_t cnan = smem.red.wnan[0][tid] | smem.red.wnan[1][tid] |
                              smem.red.wnan[2][tid] | smem.red.wnan[3][tid];
        if (cta_max_out != nullptr) cta_max_out[static_cast<uint64_t>(tid) * cta_stride + blockIdx.x] = cmax;
        if (cnan) {
            atomicMax(&approx_max_u32[tid], 0xFFFFFFFFu);
        } else if (cmax > -FLT_MAX || blockIdx.x == 0u) {
            atomicMax(&approx_max_u32[tid], q2::detail::float_to_ordered_u32(cmax));
        }
    }
}

__global__ void __launch_bounds__(256) k_qwen4_q2_b64_compact_f16(
    const __half* __restrict__ approx_logits_f16,
    const uint32_t* __restrict__ approx_max_u32,
    float* __restrict__ approx_max_out,
    int32_t* __restrict__ cand_ids,
    int32_t* __restrict__ sec_ids,
    uint32_t* __restrict__ pri_count,
    uint32_t* __restrict__ sec_count,
    uint32_t T,
    uint32_t V,
    uint32_t max_candidates,
    float margin_lo,
    float margin_hi)
{
    const uint32_t t = blockIdx.y;
    if (t >= T) return;

    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;

    const float amax = q2::detail::ordered_u32_to_float(approx_max_u32[t]);
    if (blockIdx.x == 0u && tid == 0u) approx_max_out[t] = amax;
    if (!isfinite(amax)) return;

    const float eff_lo  = fmaxf(margin_lo, 0.0f);
    const float eff_hi  = fmaxf(margin_hi, eff_lo);
    /* Widen thresholds by 0.05f to conservatively absorb FP16 approx_logits quantization (<= 0.015). */
    const float thr_pri = amax - eff_lo - 0.05f;
    const float thr_sec = amax - eff_hi - 0.05f;

    const __half* row_logits = approx_logits_f16 + static_cast<uint64_t>(t) * V;
    int32_t*      dst_pri    = cand_ids + static_cast<uint64_t>(t) * max_candidates;
    int32_t*      dst_sec    = sec_ids  + static_cast<uint64_t>(t) * max_candidates;

    const uint32_t lane_lt_mask = (1u << lane) - 1u;

    auto emit_warp = [&](bool match, int32_t row_id, uint32_t* counter, int32_t* dst) {
        const uint32_t mask = __ballot_sync(0xffffffffu, match);
        if (mask) {
            uint32_t base = 0u;
            if (lane == 0u) base = atomicAdd(counter, static_cast<uint32_t>(__popc(mask)));
            base = __shfl_sync(0xffffffffu, base, 0);
            if (match) {
                const uint32_t off = base + static_cast<uint32_t>(__popc(mask & lane_lt_mask));
                if (off < max_candidates) dst[off] = row_id;
            }
        }
    };

    if ((V & 7u) == 0u && (((uintptr_t)row_logits & 15u) == 0u)) {
        /* 128-bit vectorized scan (8 FP16s/thread) + warp-level fast rejection (>99.9% skipped in 4 ops!) */
        const uint4*   row_u4    = reinterpret_cast<const uint4*>(row_logits);
        const uint32_t V8        = V >> 3;
        const uint32_t stride8   = gridDim.x * 256u;
        const uint32_t n_iters8  = (V8 + stride8 - 1u) / stride8;

        for (uint32_t it = 0u; it < n_iters8; ++it) {
            const uint32_t r8 = it * stride8 + blockIdx.x * 256u + tid;
            uint4 v4 = make_uint4(0u, 0u, 0u, 0u);
            bool any_local = false;
            if (r8 < V8) {
                v4 = row_u4[r8];
                __half2 p0, p1, p2, p3;
                memcpy(&p0, &v4.x, sizeof(p0));
                memcpy(&p1, &v4.y, sizeof(p1));
                memcpy(&p2, &v4.z, sizeof(p2));
                memcpy(&p3, &v4.w, sizeof(p3));
                const __half2 m01 = __hmax2(p0, p1);
                const __half2 m23 = __hmax2(p2, p3);
                const __half2 m   = __hmax2(m01, m23);
                const float2 mf   = __half22float2(m);
                any_local = (fmaxf(mf.x, mf.y) >= thr_sec);
            }
            if (__ballot_sync(0xffffffffu, any_local) == 0u) continue;

            const uint32_t base_r = r8 << 3;
            const uint32_t words[4] = {v4.x, v4.y, v4.z, v4.w};
            #pragma unroll
            for (uint32_t w = 0u; w < 4u; ++w) {
                __half2 p;
                memcpy(&p, &words[w], sizeof(p));
                const float2 vf = __half22float2(p);
                const bool ok = (r8 < V8);
                const bool p0_pri = ok && (vf.x >= thr_pri);
                const bool p0_sec = ok && (!p0_pri) && (vf.x >= thr_sec);
                emit_warp(p0_pri, static_cast<int32_t>(base_r + (w << 1)), &pri_count[t], dst_pri);
                emit_warp(p0_sec, static_cast<int32_t>(base_r + (w << 1)), &sec_count[t], dst_sec);
                const bool p1_pri = ok && (vf.y >= thr_pri);
                const bool p1_sec = ok && (!p1_pri) && (vf.y >= thr_sec);
                emit_warp(p1_pri, static_cast<int32_t>(base_r + (w << 1) + 1u), &pri_count[t], dst_pri);
                emit_warp(p1_sec, static_cast<int32_t>(base_r + (w << 1) + 1u), &sec_count[t], dst_sec);
            }
        }
        return;
    }

    const uint32_t stride  = gridDim.x * 256u;
    const uint32_t n_iters = (V + stride - 1u) / stride;
    for (uint32_t it = 0u; it < n_iters; ++it) {
        const uint32_t r = it * stride + blockIdx.x * 256u + tid;
        bool is_pri = false;
        bool is_sec = false;
        if (r < V) {
            const float v = __half2float(row_logits[r]);
            is_pri = (v >= thr_pri);
            is_sec = (!is_pri) && (v >= thr_sec);
        }
        emit_warp(is_pri, static_cast<int32_t>(r), &pri_count[t], dst_pri);
        emit_warp(is_sec, static_cast<int32_t>(r), &sec_count[t], dst_sec);
    }
}

/* Sprint 35D: Fused CTA-Max Pruned Compact + Primary/Secondary Merge (1 CTA per token, ~4-6 us!).
 * Reads ONLY 144..288 L2-resident cta_max floats per token (<= 1.1 KiB!), skipping 90-97% of vocab chunks
 * with ZERO DRAM reads, and fuses k_q2_merge_candidates inside the SAME CTA with ZERO global atomics! */
__global__ void __launch_bounds__(256) k_qwen4_q2_b64_compact_merge_cta(
    const __half* __restrict__ approx_logits_f16,
    const float* __restrict__ cta_max_in,
    const uint32_t* __restrict__ approx_max_u32,
    float* __restrict__ approx_max_out,
    int32_t* __restrict__ cand_ids,
    int32_t* __restrict__ sec_ids,
    uint32_t* __restrict__ cand_count,
    uint32_t* __restrict__ overflow_flag,
    uint32_t T,
    uint32_t V,
    uint32_t n_ctas,
    uint32_t cta_stride,
    uint32_t max_candidates,
    float margin_lo,
    float margin_hi)
{
    const uint32_t t = blockIdx.x;
    if (t >= T) return;

    const uint32_t tid    = threadIdx.x;
    const uint32_t num_rt = (V + 15u) >> 4;
    const uint32_t rt_per_cta = (num_rt + n_ctas - 1u) / n_ctas;

    const float amax = q2::detail::ordered_u32_to_float(approx_max_u32[t]);
    if (tid == 0u) approx_max_out[t] = amax;

    if (!isfinite(amax)) {
        if (tid == 0u) {
            cand_count[t]    = 0u;
            overflow_flag[t] = q2::kFlagNone;
        }
        return;
    }

    __shared__ uint32_t s_pri;
    __shared__ uint32_t s_sec;
    __shared__ uint32_t s_active_ctas[320];
    __shared__ uint32_t s_n_active;
    if (tid == 0u) {
        s_pri = 0u;
        s_sec = 0u;
        s_n_active = 0u;
    }
    __syncthreads();

    const float eff_lo   = fmaxf(margin_lo, 0.0f);
    const float eff_hi   = fmaxf(margin_hi, eff_lo);
    const float fp16_tol = fmaxf(0.06f, fabsf(amax) * 2e-3f);
    const float thr_pri  = amax - eff_lo - fp16_tol;
    const float thr_sec  = amax - eff_hi - fp16_tol;

    const float* row_cmax = cta_max_in ? (cta_max_in + static_cast<uint64_t>(t) * cta_stride) : nullptr;
    for (uint32_t c = tid; c < n_ctas; c += 256u) {
        if (row_cmax == nullptr || row_cmax[c] >= thr_sec) {
            const uint32_t idx = atomicAdd(&s_n_active, 1u);
            if (idx < 320u) s_active_ctas[idx] = c;
        }
    }
    __syncthreads();

    const uint32_t n_act = (s_n_active < 320u) ? s_n_active : 320u;
    const __half* row_logits = approx_logits_f16 + static_cast<uint64_t>(t) * V;
    int32_t*      dst_pri    = cand_ids + static_cast<uint64_t>(t) * max_candidates;
    int32_t*      dst_sec    = sec_ids  + static_cast<uint64_t>(t) * max_candidates;
    const bool    vec8_ok    = ((V & 7u) == 0u) && (((uintptr_t)row_logits & 15u) == 0u);

    for (uint32_t ai = 0u; ai < n_act; ++ai) {
        const uint32_t c      = s_active_ctas[ai];
        const uint32_t r_beg  = (c * rt_per_cta) << 4;
        const uint32_t r_end0 = ((c + 1u) * rt_per_cta) << 4;
        const uint32_t r_end  = (r_end0 < V) ? r_end0 : V;
        if (r_beg >= r_end) continue;

        if (vec8_ok) {
            const uint4* row_u4 = reinterpret_cast<const uint4*>(row_logits);
            const uint32_t b8 = r_beg >> 3;
            const uint32_t e8 = r_end >> 3;
            for (uint32_t r8 = b8 + tid; r8 < e8; r8 += 256u) {
                const uint4 v4 = row_u4[r8];
                __half2 p0, p1, p2, p3;
                memcpy(&p0, &v4.x, sizeof(p0));
                memcpy(&p1, &v4.y, sizeof(p1));
                memcpy(&p2, &v4.z, sizeof(p2));
                memcpy(&p3, &v4.w, sizeof(p3));
                const __half2 m = __hmax2(__hmax2(p0, p1), __hmax2(p2, p3));
                const float2 mf = __half22float2(m);
                if (fmaxf(mf.x, mf.y) < thr_sec) continue;
                const uint32_t base_r = r8 << 3;
                const uint32_t words[4] = {v4.x, v4.y, v4.z, v4.w};
                #pragma unroll
                for (uint32_t w = 0u; w < 4u; ++w) {
                    __half2 p;
                    memcpy(&p, &words[w], sizeof(p));
                    const float2 vf = __half22float2(p);
                    if (vf.x >= thr_pri) {
                        const uint32_t pos = atomicAdd(&s_pri, 1u);
                        if (pos < max_candidates) dst_pri[pos] = static_cast<int32_t>(base_r + (w << 1));
                    } else if (vf.x >= thr_sec) {
                        const uint32_t pos = atomicAdd(&s_sec, 1u);
                        if (pos < max_candidates) dst_sec[pos] = static_cast<int32_t>(base_r + (w << 1));
                    }
                    if (vf.y >= thr_pri) {
                        const uint32_t pos = atomicAdd(&s_pri, 1u);
                        if (pos < max_candidates) dst_pri[pos] = static_cast<int32_t>(base_r + (w << 1) + 1u);
                    } else if (vf.y >= thr_sec) {
                        const uint32_t pos = atomicAdd(&s_sec, 1u);
                        if (pos < max_candidates) dst_sec[pos] = static_cast<int32_t>(base_r + (w << 1) + 1u);
                    }
                }
            }
        } else {
            for (uint32_t r = r_beg + tid; r < r_end; r += 256u) {
                const float v = __half2float(row_logits[r]);
                if (v >= thr_pri) {
                    const uint32_t pos = atomicAdd(&s_pri, 1u);
                    if (pos < max_candidates) dst_pri[pos] = static_cast<int32_t>(r);
                } else if (v >= thr_sec) {
                    const uint32_t pos = atomicAdd(&s_sec, 1u);
                    if (pos < max_candidates) dst_sec[pos] = static_cast<int32_t>(r);
                }
            }
        }
    }
    __syncthreads();

    const uint32_t n_pri_raw = s_pri;
    const uint32_t n_sec_raw = s_sec;
    const uint32_t n_pri     = (n_pri_raw < max_candidates) ? n_pri_raw : max_candidates;
    const uint32_t room      = max_candidates - n_pri;
    const uint32_t n_sec     = (n_sec_raw < room) ? n_sec_raw : room;

    for (uint32_t i = tid; i < n_sec; i += 256u) {
        dst_pri[n_pri + i] = dst_sec[i];
    }

    if (tid == 0u) {
        cand_count[t] = n_pri + n_sec;
        uint32_t ov = q2::kFlagNone;
        if (n_pri_raw + n_sec_raw >= max_candidates) ov |= q2::kFlagOverflowTotal;
        if (n_pri_raw >= max_candidates)             ov |= q2::kFlagOverflowPrimary;
        overflow_flag[t] = ov;
    }
}

/* Sprint 35D: 256-bit L2::evict_first + SMEM-X Exact Stage-2 Rescore for Fp8RowWeightView + FP32 (H==2048):
 * Halves DRAM transactions (2x 256-bit bursts vs 4x 128-bit) and caches x_row once in 8 KiB SMEM! */
__global__ void __launch_bounds__(128, 6) k_qwen4_q2_exact_rescore_fp8_f32_h2048(
    q2::Fp8RowWeightView w,
    const float* __restrict__ x,
    const int32_t* __restrict__ cand_ids,
    const uint32_t* __restrict__ cand_count,
    float* __restrict__ cand_logits,
    uint32_t T,
    uint32_t max_candidates,
    float output_multiplier)
{
    const uint32_t t = blockIdx.y;
    if (t >= T) return;

    const uint32_t n_cand = cand_count[t];
    if (n_cand == 0u) return;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    __shared__ float4 s_x4[512]; /* 2048 floats = 8 KiB */
    const float4* x4_g = reinterpret_cast<const float4*>(x + static_cast<uint64_t>(t) * 2048ull);
    for (uint32_t i = tid; i < 512u; i += 128u) s_x4[i] = x4_g[i];
    __syncthreads();

    const int32_t* ids_row = cand_ids    + static_cast<uint64_t>(t) * max_candidates;
    float*         out_row = cand_logits + static_cast<uint64_t>(t) * max_candidates;
    const uint64_t l2_pol  = sparkles::sm121::l2_evict_first_policy();
    const uint32_t ci_step = gridDim.x * 4u;

    for (uint32_t ci = blockIdx.x * 4u + warp; ci < n_cand; ci += ci_step) {
        const int32_t row = ids_row[ci];
        if (row >= 0 && static_cast<uint32_t>(row) < w.V) {
            const uint8_t* wp = w.data + static_cast<uint64_t>(row) * 2048ull;
            uint4 wa0, wb0, wa1, wb1;
            sparkles::sm121::ld_evict_first_256b_u8(wp + lane * 32u,          l2_pol, wa0, wb0);
            sparkles::sm121::ld_evict_first_256b_u8(wp + 1024u + lane * 32u,  l2_pol, wa1, wb1);
            const uint32_t x0 = lane * 8u;
            const uint32_t x1 = 256u + lane * 8u;
            float acc = 0.0f;
            acc += q2::detail::fp8_quad_dot_f16cvt(wa0.x, s_x4[x0 + 0u]);
            acc += q2::detail::fp8_quad_dot_f16cvt(wa0.y, s_x4[x0 + 1u]);
            acc += q2::detail::fp8_quad_dot_f16cvt(wa0.z, s_x4[x0 + 2u]);
            acc += q2::detail::fp8_quad_dot_f16cvt(wa0.w, s_x4[x0 + 3u]);
            acc += q2::detail::fp8_quad_dot_f16cvt(wb0.x, s_x4[x0 + 4u]);
            acc += q2::detail::fp8_quad_dot_f16cvt(wb0.y, s_x4[x0 + 5u]);
            acc += q2::detail::fp8_quad_dot_f16cvt(wb0.z, s_x4[x0 + 6u]);
            acc += q2::detail::fp8_quad_dot_f16cvt(wb0.w, s_x4[x0 + 7u]);
            acc += q2::detail::fp8_quad_dot_f16cvt(wa1.x, s_x4[x1 + 0u]);
            acc += q2::detail::fp8_quad_dot_f16cvt(wa1.y, s_x4[x1 + 1u]);
            acc += q2::detail::fp8_quad_dot_f16cvt(wa1.z, s_x4[x1 + 2u]);
            acc += q2::detail::fp8_quad_dot_f16cvt(wa1.w, s_x4[x1 + 3u]);
            acc += q2::detail::fp8_quad_dot_f16cvt(wb1.x, s_x4[x1 + 4u]);
            acc += q2::detail::fp8_quad_dot_f16cvt(wb1.y, s_x4[x1 + 5u]);
            acc += q2::detail::fp8_quad_dot_f16cvt(wb1.z, s_x4[x1 + 6u]);
            acc += q2::detail::fp8_quad_dot_f16cvt(wb1.w, s_x4[x1 + 7u]);
            const float dot = sparkles::sm121::warp_sum(acc);
            if (lane == 0u) {
                const float sc = (w.row_scales ? w.row_scales[row] : 1.0f) * w.global_scale;
                out_row[ci] = (dot * sc) * output_multiplier;
            }
        } else if (lane == 0u) {
            out_row[ci] = -FLT_MAX;
        }
    }
}

template <typename WeightViewT, typename ActT>
static cudaError_t launch_q2_b64_greedy_impl(
    const Qwen4LmHeadQ2* st,
    const WeightViewT& exact_w,
    const ActT* x,
    uint32_t T,
    const q2::Q2ScreenWorkspace& ws,
    const q2::Q2ScreenParams& params,
    const q2::Q2ScreenOutput& out,
    cudaStream_t stream)
{
    k_qwen4_q2_b64_prep_x<ActT><<<T, 256, 0, stream>>>(
        x, ws.x_fp16, ws.x_scale, ws.x_blk_sum,
        ws.approx_max_u32, ws.pri_count, ws.sec_count,
        ws.cand_count, ws.overflow_flag, ws.fallback_flags,
        T, st->H);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    /* First half of ws.approx_logits (T*V*4 B) holds approx_f16 (T*V*2 B);
     * unused second half holds tiny L1/L2-resident cta_max (T*320*4 B = 1.25 KiB/tok!). */
    constexpr uint32_t kCtaStride = 320u;
    const size_t   f16_bytes   = q2::align_up_256(static_cast<size_t>(T) * st->V * sizeof(__half));
    const size_t   cmax_bytes  = static_cast<size_t>(T) * kCtaStride * sizeof(float);
    const size_t   ws_al_bytes = static_cast<size_t>(ws.max_T) * ws.max_V * sizeof(float);
    __half*        approx_f16  = reinterpret_cast<__half*>(ws.approx_logits);
    float*         cta_max_buf = (f16_bytes + cmax_bytes <= ws_al_bytes)
                                   ? reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(ws.approx_logits) + f16_bytes)
                                   : nullptr;

    const uint32_t row_ctas = (st->V + 63u) / 64u;
    const uint32_t grid_t1  = (row_ctas < 288u) ? row_ctas : 288u;
    const uint32_t grid_m1f = (row_ctas < 144u) ? row_ctas : 144u;
    const uint32_t grid_m1  = (row_ctas < 288u) ? row_ctas : 288u;
    const uint32_t grid_m2  = (row_ctas < 240u) ? row_ctas : 240u;
    const uint32_t grid_m4  = (row_ctas < 192u) ? row_ctas : 192u;
    const uint32_t grid_m8  = (row_ctas < 144u) ? row_ctas : 144u;

    const bool use_cta_skip = (T > 8u && cta_max_buf != nullptr);
    uint32_t used_ctas = grid_m4;
    if (T == 1u) {
        const size_t smem_bytes = static_cast<size_t>(st->H) * sizeof(__half) +
                                  static_cast<size_t>(st->H >> 6) * sizeof(float);
        k_qwen4_q2_b64_screen_t1<<<grid_t1, 128, smem_bytes, stream>>>(
            st->d_q2_codes, st->d_q2_meta, ws.x_fp16, ws.x_scale, ws.x_blk_sum,
            approx_f16, nullptr, ws.approx_max_u32,
            st->V, st->H, params.output_multiplier);
    } else if (T > 32u && T <= 64u) {
        if (T <= 48u) {
            used_ctas = grid_m4;
            k_qwen4_q2_b64_screen_tc_large<6><<<used_ctas, 128, 0, stream>>>(
                st->d_q2_codes, st->d_q2_meta, ws.x_fp16, ws.x_scale,
                approx_f16, cta_max_buf, ws.approx_max_u32,
                T, st->V, st->H, kCtaStride, params.output_multiplier);
        } else {
            used_ctas = grid_m8;
            k_qwen4_q2_b64_screen_tc_large<8><<<used_ctas, 128, 0, stream>>>(
                st->d_q2_codes, st->d_q2_meta, ws.x_fp16, ws.x_scale,
                approx_f16, cta_max_buf, ws.approx_max_u32,
                T, st->V, st->H, kCtaStride, params.output_multiplier);
        }
    } else {
        for (uint32_t t_off = 0u; t_off < T; t_off += 32u) {
            const uint32_t tc     = (T - t_off > 32u) ? 32u : (T - t_off);
            const __half*  x_sub  = ws.x_fp16 + static_cast<uint64_t>(t_off) * st->H;
            const float*   sc_sub = ws.x_scale + t_off;
            __half*        al_sub = approx_f16 + static_cast<uint64_t>(t_off) * st->V;
            float*         cm_sub = use_cta_skip ? (cta_max_buf + static_cast<uint64_t>(t_off) * kCtaStride) : nullptr;
            uint32_t*      am_sub = ws.approx_max_u32 + t_off;
            if (tc <= 4u && st->H == 2048u && T <= 16u) {
                /* 16 KiB full-X SMEM -> 6 CTAs/SM (288 CTAs, 2x occupancy vs 32 KiB <1,8>) + 0 K-loop barriers! */
                k_qwen4_q2_b64_screen_tc<1, 4><<<grid_m1, 128, 0, stream>>>(
                    st->d_q2_codes, st->d_q2_meta, x_sub, sc_sub, al_sub, nullptr, am_sub,
                    tc, st->V, st->H, kCtaStride, params.output_multiplier);
            } else if (tc <= 8u && T <= 16u) {
                if (st->H == 2048u) {
                    k_qwen4_q2_b64_screen_tc<1, 8><<<grid_m1f, 128, 0, stream>>>(
                        st->d_q2_codes, st->d_q2_meta, x_sub, sc_sub, al_sub, nullptr, am_sub,
                        tc, st->V, st->H, kCtaStride, params.output_multiplier);
                } else {
                    k_qwen4_q2_b64_screen_tc<1, 0><<<grid_m1, 128, 0, stream>>>(
                        st->d_q2_codes, st->d_q2_meta, x_sub, sc_sub, al_sub, nullptr, am_sub,
                        tc, st->V, st->H, kCtaStride, params.output_multiplier);
                }
            } else if (tc <= 16u && T <= 16u) {
                used_ctas = grid_m2;
                k_qwen4_q2_b64_screen_tc<2, 0><<<used_ctas, 128, 0, stream>>>(
                    st->d_q2_codes, st->d_q2_meta, x_sub, sc_sub, al_sub, cm_sub, am_sub,
                    tc, st->V, st->H, kCtaStride, params.output_multiplier);
            } else if (tc <= 24u && T <= 32u) {
                used_ctas = grid_m4;
                k_qwen4_q2_b64_screen_tc<3, 0><<<used_ctas, 128, 0, stream>>>(
                    st->d_q2_codes, st->d_q2_meta, x_sub, sc_sub, al_sub, cm_sub, am_sub,
                    tc, st->V, st->H, kCtaStride, params.output_multiplier);
            } else {
                used_ctas = grid_m4;
                k_qwen4_q2_b64_screen_tc<4, 0><<<used_ctas, 128, 0, stream>>>(
                    st->d_q2_codes, st->d_q2_meta, x_sub, sc_sub, al_sub, cm_sub, am_sub,
                    tc, st->V, st->H, kCtaStride, params.output_multiplier);
            }
        }
    }
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    if (use_cta_skip) {
        k_qwen4_q2_b64_compact_merge_cta<<<T, 256, 0, stream>>>(
            approx_f16, cta_max_buf, ws.approx_max_u32, ws.approx_max,
            ws.cand_ids, ws.sec_ids, ws.cand_count, ws.overflow_flag,
            T, st->V, used_ctas, kCtaStride, ws.max_candidates, params.margin_lo, params.margin_hi);
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;
    } else {
        const uint32_t compact_max_x = (T <= 4u) ? 48u : ((T <= 16u) ? 16u : 8u);
        const uint32_t compact_need  = (st->V + 2047u) / 2048u;
        const uint32_t compact_x     = (compact_need < compact_max_x) ? ((compact_need > 0u) ? compact_need : 1u) : compact_max_x;
        k_qwen4_q2_b64_compact_f16<<<dim3(compact_x, T), 256, 0, stream>>>(
            approx_f16, ws.approx_max_u32, ws.approx_max,
            ws.cand_ids, ws.sec_ids, ws.pri_count, ws.sec_count,
            T, st->V, ws.max_candidates, params.margin_lo, params.margin_hi);
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;

        q2::detail::k_q2_merge_candidates<><<<T, 256, 0, stream>>>(
            ws.cand_ids, ws.sec_ids, ws.pri_count, ws.sec_count,
            ws.cand_count, ws.overflow_flag, T, ws.max_candidates);
        err = cudaGetLastError();
        if (err != cudaSuccess) return err;
    }

    const uint32_t rescore_max_x = (T <= 2u) ? 48u : ((T <= 8u) ? 16u : 8u);
    const uint32_t rescore_need  = (ws.max_candidates + 3u) / 4u;
    const uint32_t rescore_x     = (rescore_need < rescore_max_x) ? ((rescore_need > 0u) ? rescore_need : 1u) : rescore_max_x;
    if constexpr (std::is_same<WeightViewT, q2::Fp8RowWeightView>::value && std::is_same<ActT, float>::value) {
        if (st->H == 2048u && (((uintptr_t)exact_w.data & 31u) == 0u) && (((uintptr_t)x & 15u) == 0u)) {
            k_qwen4_q2_exact_rescore_fp8_f32_h2048<<<dim3(rescore_x, T), 128, 0, stream>>>(
                exact_w, x, ws.cand_ids, ws.cand_count, ws.cand_logits,
                T, ws.max_candidates, params.output_multiplier);
        } else {
            q2::detail::k_q2_exact_rescore<WeightViewT, ActT><<<dim3(rescore_x, T), 128, 0, stream>>>(
                exact_w, x, ws.cand_ids, ws.cand_count, ws.cand_logits,
                T, ws.max_candidates, params.output_multiplier);
        }
    } else {
        q2::detail::k_q2_exact_rescore<WeightViewT, ActT><<<dim3(rescore_x, T), 128, 0, stream>>>(
            exact_w, x, ws.cand_ids, ws.cand_count, ws.cand_logits,
            T, ws.max_candidates, params.output_multiplier);
    }
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    q2::detail::k_q2_select_top2_and_check<><<<T, 256, 0, stream>>>(
        ws.cand_ids, ws.cand_logits, ws.cand_count, ws.approx_max,
        ws.overflow_flag, ws.fallback_flags,
        out.token_id, out.top1_logit, out.top2_logit,
        out.cand_count, out.overflow_flag, out.fallback_flags,
        T, ws.max_candidates,
        params.margin_lo, params.margin_hi,
        params.ambiguity_guard, params.final_logit_softcapping);
    return cudaGetLastError();
}

/* ============================================================================
 * 4. Internal Allocation & Dispatch Helpers
 * ============================================================================ */

static size_t compute_aux_bytes(uint32_t max_T, uint32_t H) {
    const size_t T = static_cast<size_t>(max_T);
    size_t off = 0u;
    off = q2::align_up_256(off + T * static_cast<size_t>(H) * sizeof(__nv_bfloat16)); /* d_x_bf16 */
    off = q2::align_up_256(off + T * sizeof(int32_t));                                /* d_top1_id */
    off = q2::align_up_256(off + T * sizeof(float));                                  /* d_stage2_top1 */
    off = q2::align_up_256(off + T * sizeof(float));                                  /* d_stage2_top2 */
    off = q2::align_up_256(off + T * sizeof(uint32_t));                               /* d_cand_count */
    off = q2::align_up_256(off + T * sizeof(uint32_t));                               /* d_overflow_flag */
    off = q2::align_up_256(off + T * sizeof(uint32_t));                               /* d_fallback_flags */
    off = q2::align_up_256(off + T * sizeof(uint64_t));                               /* d_fb_best_packed */
    off = q2::align_up_256(off + T * sizeof(uint32_t));                               /* d_fb_done_ctas */
    off = q2::align_up_256(off + sizeof(uint64_t));                                   /* d_fallback_count */
    off = q2::align_up_256(off + sizeof(uint64_t));                                   /* d_tie_rescore_cnt */
    return off;
}

static bool alloc_common_buffers(
    Qwen4LmHeadQ2* st,
    uint32_t       V,
    uint32_t       H,
    uint32_t       max_T,
    uint32_t       max_candidates,
    cudaStream_t   stream)
{
    const size_t codes_bytes = q2::q2_codes_bytes(V, H);
    const size_t meta_bytes  = st->use_b64 ? q2_b64_meta_bytes(V, H) : q2::q2_meta_bytes(V, H);
    const size_t ws_bytes    = q2::workspace_bytes(static_cast<int>(max_T),
                                                   static_cast<int>(max_candidates), V, H);
    const size_t aux_bytes   = compute_aux_bytes(max_T, H);
    if (codes_bytes == 0u || meta_bytes == 0u || ws_bytes == 0u || aux_bytes == 0u) {
        return false;
    }

    if (cudaMalloc(&st->d_q2_codes, codes_bytes) != cudaSuccess) return false;
    if (cudaMalloc(&st->d_q2_meta,  meta_bytes)  != cudaSuccess) return false;
    if (cudaMalloc(&st->d_ws_buf,   ws_bytes)    != cudaSuccess) return false;
    if (cudaMalloc(&st->d_aux_buf,  aux_bytes)   != cudaSuccess) return false;

    st->ws_bytes  = ws_bytes;
    st->aux_bytes = aux_bytes;
    st->allocated_bytes = static_cast<uint64_t>(codes_bytes) +
                          static_cast<uint64_t>(meta_bytes) +
                          static_cast<uint64_t>(ws_bytes) +
                          static_cast<uint64_t>(aux_bytes);

    uint8_t* p = reinterpret_cast<uint8_t*>(st->d_aux_buf);
    const size_t T = static_cast<size_t>(max_T);
    auto take = [&](size_t bytes) -> void* {
        void* cur = p;
        p += q2::align_up_256(bytes);
        return cur;
    };

    st->d_x_bf16          = reinterpret_cast<__nv_bfloat16*>(take(T * static_cast<size_t>(H) * sizeof(__nv_bfloat16)));
    st->d_top1_id         = reinterpret_cast<int32_t*>(take(T * sizeof(int32_t)));
    st->d_stage2_top1     = reinterpret_cast<float*>(take(T * sizeof(float)));
    st->d_stage2_top2     = reinterpret_cast<float*>(take(T * sizeof(float)));
    st->d_cand_count      = reinterpret_cast<uint32_t*>(take(T * sizeof(uint32_t)));
    st->d_overflow_flag   = reinterpret_cast<uint32_t*>(take(T * sizeof(uint32_t)));
    st->d_fallback_flags  = reinterpret_cast<uint32_t*>(take(T * sizeof(uint32_t)));
    st->d_fb_best_packed  = reinterpret_cast<uint64_t*>(take(T * sizeof(uint64_t)));
    st->d_fb_done_ctas    = reinterpret_cast<uint32_t*>(take(T * sizeof(uint32_t)));
    st->d_fallback_count  = reinterpret_cast<uint64_t*>(take(sizeof(uint64_t)));
    st->d_tie_rescore_cnt = reinterpret_cast<uint64_t*>(take(sizeof(uint64_t)));

    if (cudaMemsetAsync(st->d_aux_buf, 0, st->aux_bytes, stream) != cudaSuccess) {
        return false;
    }
    return true;
}

static inline q2::Q2ScreenParams make_params(const Qwen4LmHeadQ2* st) {
    q2::Q2ScreenParams p{};
    p.margin_lo               = st->margin_lo;
    p.margin_hi               = st->margin_hi;
    p.ambiguity_guard         = st->ambiguity_guard;
    p.output_multiplier       = st->output_multiplier;
    p.final_logit_softcapping = st->softcap;
    return p;
}

static inline q2::Q2ScreenWeights make_weights(const Qwen4LmHeadQ2* st) {
    q2::Q2ScreenWeights w{};
    w.codes = st->d_q2_codes;
    w.meta  = st->d_q2_meta;
    w.V     = st->V;
    w.H     = st->H;
    return w;
}

static inline bool bind_workspace(const Qwen4LmHeadQ2* st, q2::Q2ScreenWorkspace& ws) {
    return ws.bind(st->d_ws_buf, st->ws_bytes,
                   static_cast<int>(st->max_T),
                   static_cast<int>(st->max_candidates),
                   st->V, st->H);
}

static inline q2::Fp8RowWeightView make_fp8_view(const Qwen4LmHeadQ2* st) {
    q2::Fp8RowWeightView v{};
    v.data         = reinterpret_cast<const uint8_t*>(st->w_data);
    v.row_scales   = st->w_row_scales;
    v.V            = st->V;
    v.H            = st->H;
    v.global_scale = st->w_global_scale;
    return v;
}

static inline q2::Bf16WeightView make_bf16_view(const Qwen4LmHeadQ2* st) {
    q2::Bf16WeightView v{};
    v.data = reinterpret_cast<const __nv_bfloat16*>(st->w_data);
    v.V    = st->V;
    v.H    = st->H;
    return v;
}

template <typename ScreenActT, typename ExactActT, bool ALLOW_TIE_RESCORE>
static bool launch_impl(
    const Qwen4LmHeadQ2* st,
    const ScreenActT*    d_h_screen,
    const ExactActT*     d_h_exact,
    uint32_t             T,
    int32_t*             d_out_tokens,
    cudaStream_t         stream,
    uint32_t*            d_out_flags,
    float*               d_out_top1_logit,
    bool                 run_device_fallback)
{
    if (T == 0u) return true;
    if (!st || !st->initialized || !d_h_screen || !d_h_exact || T > st->max_T) {
        return false;
    }

    int32_t* tok_dst = d_out_tokens ? d_out_tokens : st->d_top1_id;
    q2::Q2ScreenWorkspace ws{};
    if (!bind_workspace(st, ws)) return false;

    const q2::Q2ScreenWeights q2w    = make_weights(st);
    const q2::Q2ScreenParams  params = make_params(st);

    q2::Q2ScreenOutput out{};
    out.token_id       = tok_dst;
    out.top1_logit     = st->d_stage2_top1; /* Always write to immutable internal slot (zero aliasing) */
    out.top2_logit     = st->d_stage2_top2;
    out.cand_count     = st->d_cand_count;
    out.overflow_flag  = st->d_overflow_flag;
    out.fallback_flags = d_out_flags ? d_out_flags : st->d_fallback_flags;

    cudaError_t err = cudaSuccess;
    if (st->is_fp8_row) {
        const q2::Fp8RowWeightView exact_w = make_fp8_view(st);
        if (st->use_b64) {
            err = launch_q2_b64_greedy_impl(st, exact_w, d_h_screen, T, ws, params, out, stream);
        } else {
            err = q2::launch_lm_head_q2_greedy(q2w, exact_w, d_h_screen, T, ws, params, out, stream);
        }
    } else {
        const q2::Bf16WeightView exact_w = make_bf16_view(st);
        if (st->use_b64) {
            err = launch_q2_b64_greedy_impl(st, exact_w, d_h_screen, T, ws, params, out, stream);
        } else {
            err = q2::launch_lm_head_q2_greedy(q2w, exact_w, d_h_screen, T, ws, params, out, stream);
        }
    }
    if (err != cudaSuccess) return false;

    if (!run_device_fallback) {
        if (d_out_top1_logit && d_out_top1_logit != st->d_stage2_top1) {
            if (cudaMemcpyAsync(d_out_top1_logit, st->d_stage2_top1,
                                static_cast<size_t>(T) * sizeof(float),
                                cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
                return false;
            }
        }
        return true;
    }

    /* Zero-host-sync exact device fallback (+ FP32 candidate tie-break when ALLOW_TIE_RESCORE).
     * Never aliases st->d_stage2_top1 (caller output is copied safely inside the kernel). */
    float* safe_top1_out = (d_out_top1_logit && d_out_top1_logit != st->d_stage2_top1)
                               ? d_out_top1_logit
                               : nullptr;
    const uint32_t row_ctas = (st->V + 63u) / 64u;
    const uint32_t fb_grid  = (row_ctas < 192u) ? ((row_ctas > 0u) ? row_ctas : 1u) : 192u;
    const float    tie_g    = ALLOW_TIE_RESCORE ? st->f32_tie_guard : 0.0f;

    if (st->is_fp8_row) {
        const q2::Fp8RowWeightView exact_w = make_fp8_view(st);
        k_qwen4_q2_exact_fallback<q2::Fp8RowWeightView, ExactActT, ALLOW_TIE_RESCORE>
            <<<fb_grid, 128, 0, stream>>>(
                exact_w, d_h_exact, ws.fallback_flags,
                st->d_stage2_top1, st->d_stage2_top2,
                ws.cand_ids, ws.cand_count,
                st->d_fb_best_packed, st->d_fb_done_ctas,
                tok_dst, safe_top1_out,
                st->d_fallback_count, st->d_tie_rescore_cnt,
                T, st->max_candidates,
                st->output_multiplier, st->softcap, tie_g);
    } else {
        const q2::Bf16WeightView exact_w = make_bf16_view(st);
        k_qwen4_q2_exact_fallback<q2::Bf16WeightView, ExactActT, ALLOW_TIE_RESCORE>
            <<<fb_grid, 128, 0, stream>>>(
                exact_w, d_h_exact, ws.fallback_flags,
                st->d_stage2_top1, st->d_stage2_top2,
                ws.cand_ids, ws.cand_count,
                st->d_fb_best_packed, st->d_fb_done_ctas,
                tok_dst, safe_top1_out,
                st->d_fallback_count, st->d_tie_rescore_cnt,
                T, st->max_candidates,
                st->output_multiplier, st->softcap, tie_g);
    }
    return cudaGetLastError() == cudaSuccess;
}

} /* anonymous namespace */

/* ============================================================================
 * 5. Public Host API
 * ============================================================================ */

bool qwen4_lm_head_q2_init_fp8(
    Qwen4LmHeadQ2* st,
    const uint8_t* d_w_fp8,
    const float*   d_row_scales,
    uint32_t       V,
    uint32_t       H,
    float          global_scale,
    uint32_t       max_T,
    uint32_t       max_candidates,
    cudaStream_t   stream)
{
    if (!st || !d_w_fp8 || V == 0u || H == 0u || (H & 127u) != 0u) return false;
    if (max_T == 0u) max_T = 16u;
    if (max_candidates == 0u) max_candidates = 2048u;

    qwen4_lm_head_q2_free(st);

    st->V              = V;
    st->H              = H;
    st->max_T          = max_T;
    st->max_candidates = max_candidates;
    st->w_data         = d_w_fp8;
    st->w_row_scales   = d_row_scales;
    st->w_global_scale = global_scale;
    st->is_fp8_row     = true;
    st->use_b64        = ((H & 255u) == 0u) && qwen4_lm_head_q2_b64_enabled();

    if (!alloc_common_buffers(st, V, H, max_T, max_candidates, stream)) {
        qwen4_lm_head_q2_free(st);
        return false;
    }

    cudaError_t err = cudaSuccess;
    if (st->use_b64) {
        const uint32_t num_rt = (V + 15u) >> 4;
        const uint32_t grid   = (num_rt < 384u) ? num_rt : 384u;
        k_qwen4_build_q2_b64<true><<<grid, 256, 0, stream>>>(
            d_w_fp8, d_row_scales, global_scale, st->d_q2_codes, st->d_q2_meta, V, H);
        err = cudaGetLastError();
    } else {
        const q2::Fp8RowWeightView wv  = make_fp8_view(st);
        const q2::Q2ScreenWeights  q2w = make_weights(st);
        err = q2::build_q2_from_fp8_rowscale(wv, q2w, stream);
    }
    if (err == cudaSuccess) err = cudaStreamSynchronize(stream);
    if (err != cudaSuccess) {
        std::fprintf(stderr, "qwen4_lm_head_q2_init_fp8 failed: %s\n", cudaGetErrorString(err));
        qwen4_lm_head_q2_free(st);
        return false;
    }
    st->initialized = true;
    return true;
}

bool qwen4_lm_head_q2_init_bf16(
    Qwen4LmHeadQ2*       st,
    const __nv_bfloat16* d_w_bf16,
    uint32_t             V,
    uint32_t             H,
    uint32_t             max_T,
    uint32_t             max_candidates,
    cudaStream_t         stream)
{
    if (!st || !d_w_bf16 || V == 0u || H == 0u || (H & 127u) != 0u) return false;
    if (max_T == 0u) max_T = 16u;
    if (max_candidates == 0u) max_candidates = 2048u;

    qwen4_lm_head_q2_free(st);

    st->V              = V;
    st->H              = H;
    st->max_T          = max_T;
    st->max_candidates = max_candidates;
    st->w_data         = d_w_bf16;
    st->w_row_scales   = nullptr;
    st->w_global_scale = 1.0f;
    st->is_fp8_row     = false;
    st->use_b64        = ((H & 255u) == 0u) && qwen4_lm_head_q2_b64_enabled();

    if (!alloc_common_buffers(st, V, H, max_T, max_candidates, stream)) {
        qwen4_lm_head_q2_free(st);
        return false;
    }

    cudaError_t err = cudaSuccess;
    if (st->use_b64) {
        const uint32_t num_rt = (V + 15u) >> 4;
        const uint32_t grid   = (num_rt < 384u) ? num_rt : 384u;
        k_qwen4_build_q2_b64<false><<<grid, 256, 0, stream>>>(
            d_w_bf16, nullptr, 1.0f, st->d_q2_codes, st->d_q2_meta, V, H);
        err = cudaGetLastError();
    } else {
        const q2::Bf16WeightView  wv  = make_bf16_view(st);
        const q2::Q2ScreenWeights q2w = make_weights(st);
        err = q2::build_q2_from_bf16(wv, q2w, stream);
    }
    if (err == cudaSuccess) err = cudaStreamSynchronize(stream);
    if (err != cudaSuccess) {
        std::fprintf(stderr, "qwen4_lm_head_q2_init_bf16 failed: %s\n", cudaGetErrorString(err));
        qwen4_lm_head_q2_free(st);
        return false;
    }
    st->initialized = true;
    return true;
}

void qwen4_lm_head_q2_free(Qwen4LmHeadQ2* st) {
    if (!st) return;
    if (st->d_q2_codes) cudaFree(st->d_q2_codes);
    if (st->d_q2_meta)  cudaFree(st->d_q2_meta);
    if (st->d_ws_buf)   cudaFree(st->d_ws_buf);
    if (st->d_aux_buf)  cudaFree(st->d_aux_buf);
    *st = Qwen4LmHeadQ2{};
}

bool qwen4_lm_head_q2_can_use(
    const Qwen4LmHeadQ2* st,
    uint32_t             T,
    float                temperature,
    bool                 need_logprobs,
    bool                 echo,
    bool                 need_full_logits,
    float                presence_penalty,
    float                repetition_penalty,
    bool                 has_logit_bias,
    bool                 has_grammar_mask,
    uint32_t             V_limit)
{
    if (!qwen4_lm_head_q2_enabled()) return false;
    if (!st || !st->initialized) return false;
    if (T == 0u || T > st->max_T) return false;
    if (need_full_logits) return false;
    if (V_limit > 0u && V_limit < st->V) return false;
    if (!std::isfinite(temperature)) return false;

    const bool has_penalties =
        (!std::isfinite(presence_penalty)   || presence_penalty   != 0.0f) ||
        (!std::isfinite(repetition_penalty) || repetition_penalty != 1.0f);

    return q2::can_use_q2_greedy_screen(
        temperature,
        need_logprobs,
        echo,
        has_logit_bias || has_grammar_mask,
        has_penalties);
}

bool qwen4_lm_head_q2_launch_f32(
    const Qwen4LmHeadQ2* st,
    const float*         d_h_f32,
    uint32_t             T,
    int32_t*             d_out_tokens,
    cudaStream_t         stream,
    uint32_t*            d_out_flags,
    float*               d_out_top1_logit,
    bool                 run_device_fallback)
{
    if (T == 0u) return true;
    if (!st || !st->initialized || !d_h_f32 || T > st->max_T) return false;

    /* Feed FP32 activations directly to Stage-1 prep + Stage-2 exact FP32 rescore:
     * zero BF16 conversion launch and zero BF16-vs-FP32 tie-rescore stalls! */
    return launch_impl<float, float, false>(
        st, d_h_f32, d_h_f32, T, d_out_tokens, stream,
        d_out_flags, d_out_top1_logit, run_device_fallback);
}

bool qwen4_lm_head_q2_launch_bf16(
    const Qwen4LmHeadQ2* st,
    const __nv_bfloat16* d_h_bf16,
    uint32_t             T,
    int32_t*             d_out_tokens,
    cudaStream_t         stream,
    uint32_t*            d_out_flags,
    float*               d_out_top1_logit,
    bool                 run_device_fallback)
{
    return launch_impl<__nv_bfloat16, __nv_bfloat16, false>(
        st, d_h_bf16, d_h_bf16, T, d_out_tokens, stream,
        d_out_flags, d_out_top1_logit, run_device_fallback);
}

bool qwen4_lm_head_q2_launch_fp16(
    const Qwen4LmHeadQ2* st,
    const __half*        d_h_fp16,
    uint32_t             T,
    int32_t*             d_out_tokens,
    cudaStream_t         stream,
    uint32_t*            d_out_flags,
    float*               d_out_top1_logit,
    bool                 run_device_fallback)
{
    return launch_impl<__half, __half, false>(
        st, d_h_fp16, d_h_fp16, T, d_out_tokens, stream,
        d_out_flags, d_out_top1_logit, run_device_fallback);
}

bool qwen4_lm_head_q2_read_stats(const Qwen4LmHeadQ2* st, Qwen4LmHeadQ2Stats* out, cudaStream_t stream) {
    if (!st || !st->initialized || !out) return false;
    uint64_t fb = 0ull;
    uint64_t tr = 0ull;
    if (cudaMemcpyAsync(&fb, st->d_fallback_count,  sizeof(uint64_t), cudaMemcpyDeviceToHost, stream) != cudaSuccess) return false;
    if (cudaMemcpyAsync(&tr, st->d_tie_rescore_cnt, sizeof(uint64_t), cudaMemcpyDeviceToHost, stream) != cudaSuccess) return false;
    if (cudaStreamSynchronize(stream) != cudaSuccess) return false;
    out->fallback_rows    = fb;
    out->tie_rescore_rows = tr;
    return true;
}

bool qwen4_lm_head_q2_reset_stats(const Qwen4LmHeadQ2* st, cudaStream_t stream) {
    if (!st || !st->initialized) return false;
    if (cudaMemsetAsync(st->d_fallback_count,  0, sizeof(uint64_t), stream) != cudaSuccess) return false;
    if (cudaMemsetAsync(st->d_tie_rescore_cnt, 0, sizeof(uint64_t), stream) != cudaSuccess) return false;
    return true;
}

/* ============================================================================
 * 6. L2-Resident PCA-32 Exact-Certificate Greedy LM-Head ("LMPCA321", v1)
 *
 * All device kernels are 100% __forceinline__ / STACK:0 / LOCAL:0 / CALL.REL==0
 * and 100% CUDA-Graph-capture-safe (zero host syncs, auto-resetting counters).
 * ============================================================================ */

namespace {

static uint32_t pca32_ieee_crc32(const void* buf, size_t len) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(buf);
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
        crc ^= static_cast<uint32_t>(p[i]);
        for (int b = 0; b < 8; ++b) {
            crc = (crc >> 1) ^ (0xEDB88320u & static_cast<uint32_t>(-static_cast<int32_t>(crc & 1u)));
        }
    }
    return ~crc;
}

__device__ __forceinline__ float fast_sqrt_f32(float x) {
    float r;
    asm("sqrt.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ uint64_t warp_max_u64(uint64_t v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const unsigned long long o = __shfl_xor_sync(0xffffffffu, static_cast<unsigned long long>(v), off);
        if (static_cast<uint64_t>(o) > v) v = static_cast<uint64_t>(o);
    }
    return v;
}

__device__ __forceinline__ float warp_max_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

/* Stage 0: Project x[t] -> x_p[t, 0..31], exact x_res_norm = ||x - x_p U^T||_2,
 * mu_dot_x, token_eps, and zero all per-token scratch counters (CUDA-Graph safe!).
 * Grid = T, Block = 256 (8 warps, lane = k in 0..31 -> 100% coalesced 128B loads on U[j, 0..31]). */
template <typename ActT>
__global__ void __launch_bounds__(256) k_pca32_prep(
    const ActT* __restrict__ x,
    const float* __restrict__ U,
    const float* __restrict__ mu,
    float* __restrict__ d_xp,
    float* __restrict__ d_x_res_norm,
    float* __restrict__ d_mu_dot_x,
    float* __restrict__ d_token_eps,
    uint64_t* __restrict__ d_seed_dot,
    uint64_t* __restrict__ d_seed_ub,
    uint32_t* __restrict__ d_max_lb_u32,
    uint64_t* __restrict__ d_seed_best_packed,
    uint32_t* __restrict__ d_cand_count,
    uint32_t* __restrict__ d_fallback_flags,
    uint64_t* __restrict__ d_rescore_best_packed,
    uint32_t* __restrict__ d_rescore_done_ctas,
    uint32_t H,
    float eps_xp_coef)
{
    const uint32_t t    = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const ActT* x_row   = x + static_cast<uint64_t>(t) * H;

    __shared__ float s_warp_xp[8][32];
    __shared__ float s_warp_x2[8];
    __shared__ float s_warp_mu[8];
    __shared__ float s_warp_res2[8];
    __shared__ float s_xp[32];
    __shared__ float s_x_norm;
    __shared__ float s_xp_norm;
    __shared__ float s_mu_dot;

    /* Pass A: x_p = x @ U, ||x||_2^2, mu . x */
    float acc_xp = 0.0f;
    float acc_x2 = 0.0f;
    float acc_mu = 0.0f;
    for (uint32_t j = warp; j < H; j += 8u) {
        const float xj = q2::detail::act_to_f32<ActT>(x_row[j]);
        acc_xp = fmaf(xj, __ldg(U + static_cast<uint64_t>(j) * 32u + lane), acc_xp);
        if (lane == 0u) {
            acc_x2 = fmaf(xj, xj, acc_x2);
            if (mu) acc_mu = fmaf(xj, __ldg(mu + j), acc_mu);
        }
    }
    s_warp_xp[warp][lane] = acc_xp;
    if (lane == 0u) {
        s_warp_x2[warp] = acc_x2;
        s_warp_mu[warp] = acc_mu;
    }
    __syncthreads();

    if (warp == 0u) {
        float sum_k = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) sum_k += s_warp_xp[w][lane];
        s_xp[lane] = sum_k;
        d_xp[static_cast<uint64_t>(t) * 32u + lane] = sum_k;
        const float xp2 = sparkles::sm121::warp_sum(sum_k * sum_k);
        if (lane == 0u) {
            float x2 = 0.0f, md = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                x2 += s_warp_x2[w];
                md += s_warp_mu[w];
            }
            s_x_norm  = fast_sqrt_f32(fmaxf(0.0f, x2));
            s_xp_norm = fast_sqrt_f32(fmaxf(0.0f, xp2));
            s_mu_dot  = md;
        }
    }
    __syncthreads();

    /* Pass B: exact residual L2 norm ||x - x_p U^T||_2 (avoids sqrt(a^2 - b^2) cancellation!) */
    const float xp_lane = s_xp[lane];
    float acc_res2 = 0.0f;
    for (uint32_t j = warp; j < H; j += 8u) {
        const float proj_j = sparkles::sm121::warp_sum(
            xp_lane * __ldg(U + static_cast<uint64_t>(j) * 32u + lane));
        if (lane == 0u) {
            const float diff = q2::detail::act_to_f32<ActT>(x_row[j]) - proj_j;
            acc_res2 = fmaf(diff, diff, acc_res2);
        }
    }
    if (lane == 0u) s_warp_res2[warp] = acc_res2;
    __syncthreads();

    if (tid < 8u) {
        d_seed_dot[static_cast<uint64_t>(t) * 8u + tid] = 0ull;
    }
    if (tid < 4u) {
        d_seed_ub[static_cast<uint64_t>(t) * 4u + tid] = 0ull;
    }
    if (tid == 0u) {
        float res2 = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) res2 += s_warp_res2[w];
        const float res_norm = fast_sqrt_f32(fmaxf(0.0f, res2)) * 1.00001f;
        const float xn       = s_x_norm;
        const float xpn      = s_xp_norm;
        const float md       = s_mu_dot;
        const bool  bad      = (!isfinite(res_norm)) || (!isfinite(xn)) || (!isfinite(xpn)) || (!isfinite(md));

        d_x_res_norm[t]          = res_norm;
        d_mu_dot_x[t]            = md;
        d_token_eps[t]           = eps_xp_coef * xpn + 1e-5f * xn + 1e-5f;
        d_max_lb_u32[t]          = q2::detail::float_to_ordered_u32(-FLT_MAX);
        d_seed_best_packed[t]    = 0ull;
        d_cand_count[t]          = 0u;
        d_fallback_flags[t]      = bad ? QWEN4_Q2_FLAG_NONFINITE_EMPTY : QWEN4_Q2_FLAG_NONE;
        d_rescore_best_packed[t] = 0ull;
        d_rescore_done_ctas[t]   = 0u;
    }
}

/* Stage 1: L2-resident PCA-32 screening across all V rows (4 lanes/row -> 8 rows/warp -> 32 rows/CTA).
 * Reads C [V, 32] FP16 (15.16 MiB) + R [V] FP32 (0.95 MiB) ONCE per TILE_T tokens with 100% coalesced
 * 128-bit cached loads, writes d_ub[t, row], and tracks 8 dot_p + 4 ub seeds + global max_lb. */
template <int TILE_T>
__global__ void __launch_bounds__(128, 4) k_pca32_screen(
    const __half* __restrict__ C,
    const float* __restrict__ R,
    const float* __restrict__ d_xp,
    const float* __restrict__ d_x_res_norm,
    const float* __restrict__ d_mu_dot_x,
    const uint32_t* __restrict__ d_fallback_flags,
    float* __restrict__ d_ub,
    uint64_t* __restrict__ d_seed_dot,
    uint64_t* __restrict__ d_seed_ub,
    uint32_t* __restrict__ d_max_lb_u32,
    uint32_t V,
    uint32_t T)
{
    const uint32_t t_base = blockIdx.y * static_cast<uint32_t>(TILE_T);
    if (t_base >= T) return;
    const uint32_t t_cnt = ((T - t_base) < static_cast<uint32_t>(TILE_T))
                             ? (T - t_base)
                             : static_cast<uint32_t>(TILE_T);

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;  /* 0..7: row within warp's 8-row tile */
    const uint32_t s    = lane & 3u;  /* 0..3: 8-element slice of K=32 */

    __shared__ float s_xp[TILE_T][32];
    __shared__ float s_xres[TILE_T];
    __shared__ float s_mudot[TILE_T];
    __shared__ uint32_t s_valid_mask;

    if (tid == 0u) s_valid_mask = 0u;
    __syncthreads();

    for (uint32_t idx = tid; idx < t_cnt * 32u; idx += 128u) {
        const uint32_t dt = idx >> 5;
        const uint32_t k  = idx & 31u;
        s_xp[dt][k] = d_xp[static_cast<uint64_t>(t_base + dt) * 32u + k];
    }
    if (tid < t_cnt) {
        const uint32_t t = t_base + tid;
        s_xres[tid]  = d_x_res_norm[t];
        s_mudot[tid] = d_mu_dot_x[t];
        if (d_fallback_flags[t] == QWEN4_Q2_FLAG_NONE) {
            atomicOr(&s_valid_mask, 1u << tid);
        }
    }
    __syncthreads();

    const uint32_t valid_mask = s_valid_mask;
    if (valid_mask == 0u) return;

    uint64_t best_dot[TILE_T];
    uint64_t best_ub[TILE_T];
    float    best_lb[TILE_T];
    #pragma unroll
    for (int dt = 0; dt < TILE_T; ++dt) {
        best_dot[dt] = 0ull;
        best_ub[dt]  = 0ull;
        best_lb[dt]  = -FLT_MAX;
    }

    const uint32_t s_off      = s * 8u;
    const uint32_t row_start  = (blockIdx.x * 4u + warp) * 8u + g;
    const uint32_t row_stride = gridDim.x * 32u;
    float* const   ub_base    = d_ub + static_cast<uint64_t>(t_base) * V;

    for (uint32_t row = row_start; row < V; row += row_stride) {
        /* 100% coalesced 128-bit cached load: 32 lanes read 512 contiguous bytes (8 rows x 64 B)! */
        const uint4  cv = __ldg(reinterpret_cast<const uint4*>(C + static_cast<uint64_t>(row) * 32u + s_off));
        const float2 c0 = q2::detail::f16x2_to_f32x2(cv.x);
        const float2 c1 = q2::detail::f16x2_to_f32x2(cv.y);
        const float2 c2 = q2::detail::f16x2_to_f32x2(cv.z);
        const float2 c3 = q2::detail::f16x2_to_f32x2(cv.w);
        const float  ri = (s == 0u) ? __ldg(R + row) : 0.0f;

        #pragma unroll
        for (int dt = 0; dt < TILE_T; ++dt) {
            if (valid_mask & (1u << dt)) {
                const float* xp_s = &s_xp[dt][s_off];
                float acc = fmaf(c0.x, xp_s[0],
                            fmaf(c0.y, xp_s[1],
                            fmaf(c1.x, xp_s[2],
                            fmaf(c1.y, xp_s[3],
                            fmaf(c2.x, xp_s[4],
                            fmaf(c2.y, xp_s[5],
                            fmaf(c3.x, xp_s[6], c3.y * xp_s[7])))))));
                acc += __shfl_xor_sync(0xffffffffu, acc, 1);
                acc += __shfl_xor_sync(0xffffffffu, acc, 2);
                if (s == 0u) {
                    const float dot_p = acc + s_mudot[dt];
                    const float rx    = ri * s_xres[dt];
                    const float ub    = dot_p + rx;
                    const float lb    = dot_p - rx;
                    ub_base[static_cast<uint64_t>(dt) * V + row] = ub;
                    if (!isnan(dot_p)) {
                        const uint64_t pd = pack_logit_row_u64(dot_p, row);
                        if (pd > best_dot[dt]) best_dot[dt] = pd;
                    }
                    if (!isnan(ub)) {
                        const uint64_t pu = pack_logit_row_u64(ub, row);
                        if (pu > best_ub[dt]) best_ub[dt] = pu;
                    }
                    if (lb > best_lb[dt]) best_lb[dt] = lb;
                }
            }
        }
    }

    __shared__ uint64_t s_red_dot[4];
    __shared__ uint64_t s_red_ub[4];
    __shared__ float    s_red_lb[4];

    const uint32_t dot_bkt = blockIdx.x & 7u;
    const uint32_t ub_bkt  = blockIdx.x & 3u;

    #pragma unroll
    for (int dt = 0; dt < TILE_T; ++dt) {
        if (valid_mask & (1u << dt)) {
            const uint64_t wd = warp_max_u64(best_dot[dt]);
            const uint64_t wu = warp_max_u64(best_ub[dt]);
            const float    wl = warp_max_f32(best_lb[dt]);
            if (lane == 0u) {
                s_red_dot[warp] = wd;
                s_red_ub[warp]  = wu;
                s_red_lb[warp]  = wl;
            }
            __syncthreads();
            if (tid == 0u) {
                uint64_t cd = s_red_dot[0];
                uint64_t cu = s_red_ub[0];
                float    cl = s_red_lb[0];
                #pragma unroll
                for (int w = 1; w < 4; ++w) {
                    if (s_red_dot[w] > cd) cd = s_red_dot[w];
                    if (s_red_ub[w]  > cu) cu = s_red_ub[w];
                    cl = fmaxf(cl, s_red_lb[w]);
                }
                const uint32_t t = t_base + static_cast<uint32_t>(dt);
                if (cd != 0ull) {
                    atomicMax(reinterpret_cast<unsigned long long*>(&d_seed_dot[static_cast<uint64_t>(t) * 8u + dot_bkt]),
                              static_cast<unsigned long long>(cd));
                }
                if (cu != 0ull) {
                    atomicMax(reinterpret_cast<unsigned long long*>(&d_seed_ub[static_cast<uint64_t>(t) * 4u + ub_bkt]),
                              static_cast<unsigned long long>(cu));
                }
                if (cl > -FLT_MAX) {
                    atomicMax(&d_max_lb_u32[t], q2::detail::float_to_ordered_u32(cl));
                }
            }
            __syncthreads();
        }
    }
}

/* Stage 1b: Evaluate exact full-H dot product of the 12 seed rows per token -> tightest exact tau[t].
 * Grid = T, Block = 128 (4 warps). */
template <typename WeightViewT, typename ActT>
__global__ void __launch_bounds__(128) k_pca32_eval_seeds(
    WeightViewT w,
    const ActT* __restrict__ x,
    const uint64_t* __restrict__ d_seed_dot,
    const uint64_t* __restrict__ d_seed_ub,
    const uint32_t* __restrict__ d_max_lb_u32,
    const float* __restrict__ d_token_eps,
    uint32_t* __restrict__ d_fallback_flags,
    float* __restrict__ d_tau,
    uint64_t* __restrict__ d_seed_best_packed,
    float output_multiplier)
{
    const uint32_t t = blockIdx.x;
    if (d_fallback_flags[t] != QWEN4_Q2_FLAG_NONE) return;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    __shared__ uint32_t s_seeds[12];
    __shared__ uint32_t s_nseeds;
    __shared__ float    s_warp_raw[4];
    __shared__ uint64_t s_warp_pack[4];

    if (tid == 0u) {
        uint32_t n = 0u;
        for (uint32_t i = 0u; i < 8u; ++i) {
            const uint64_t p = d_seed_dot[static_cast<uint64_t>(t) * 8u + i];
            if (p != 0ull) {
                const uint32_t r = 0xFFFFFFFFu - static_cast<uint32_t>(p & 0xFFFFFFFFull);
                if (r < w.V) {
                    bool dup = false;
                    for (uint32_t j = 0u; j < n; ++j) {
                        if (s_seeds[j] == r) { dup = true; break; }
                    }
                    if (!dup) s_seeds[n++] = r;
                }
            }
        }
        for (uint32_t i = 0u; i < 4u; ++i) {
            const uint64_t p = d_seed_ub[static_cast<uint64_t>(t) * 4u + i];
            if (p != 0ull) {
                const uint32_t r = 0xFFFFFFFFu - static_cast<uint32_t>(p & 0xFFFFFFFFull);
                if (r < w.V) {
                    bool dup = false;
                    for (uint32_t j = 0u; j < n; ++j) {
                        if (s_seeds[j] == r) { dup = true; break; }
                    }
                    if (!dup) s_seeds[n++] = r;
                }
            }
        }
        s_nseeds = n;
    }
    __syncthreads();

    const uint32_t n_seeds = s_nseeds;
    const ActT*    x_row   = x + static_cast<uint64_t>(t) * w.H;
    float          best_raw  = -FLT_MAX;
    uint64_t       best_pack = 0ull;

    for (uint32_t i = warp; i < n_seeds; i += 4u) {
        const uint32_t r   = s_seeds[i];
        const float    dot = exact_row_dot_ext<WeightViewT, ActT>(w, x_row, r, lane);
        if (lane == 0u && isfinite(dot)) {
            if (dot > best_raw) best_raw = dot;
            const uint64_t pk = pack_logit_row_u64(dot * output_multiplier, r);
            if (pk > best_pack) best_pack = pk;
        }
    }
    if (lane == 0u) {
        s_warp_raw[warp]  = best_raw;
        s_warp_pack[warp] = best_pack;
    }
    __syncthreads();

    if (tid == 0u) {
        float    max_raw  = s_warp_raw[0];
        uint64_t max_pack = s_warp_pack[0];
        #pragma unroll
        for (int ww = 1; ww < 4; ++ww) {
            max_raw = fmaxf(max_raw, s_warp_raw[ww]);
            if (s_warp_pack[ww] > max_pack) max_pack = s_warp_pack[ww];
        }
        const float max_lb = q2::detail::ordered_u32_to_float(d_max_lb_u32[t]);
        const float floor_v = fmaxf(max_lb, max_raw);
        if (!isfinite(floor_v) || max_pack == 0ull) {
            d_fallback_flags[t] |= QWEN4_Q2_FLAG_NONFINITE_EMPTY;
            d_tau[t]             = FLT_MAX;
            d_seed_best_packed[t] = 0ull;
        } else {
            d_tau[t]              = floor_v - d_token_eps[t];
            d_seed_best_packed[t] = max_pack;
        }
    }
}

/* Stage 2: L2-hot vectorized warp-ballot survivor filter (ub[t, i] >= tau[t]).
 * Grid = dim3(min(256, ceil(V / 1024)), T), Block = 256. */
__global__ void __launch_bounds__(256) k_pca32_filter(
    const float* __restrict__ d_ub,
    const float* __restrict__ d_tau,
    int32_t* __restrict__ d_cand_ids,
    uint32_t* __restrict__ d_cand_count,
    uint32_t* __restrict__ d_fallback_flags,
    uint32_t V,
    uint32_t max_candidates)
{
    const uint32_t t = blockIdx.y;
    if (d_fallback_flags[t] != QWEN4_Q2_FLAG_NONE) return;

    const float    tau    = d_tau[t];
    const float*   ub_row = d_ub + static_cast<uint64_t>(t) * V;
    int32_t*       dst    = d_cand_ids + static_cast<uint64_t>(t) * max_candidates;
    const uint32_t tid    = threadIdx.x;
    const uint32_t lane   = tid & 31u;
    const uint32_t V4     = V >> 2;

    auto emit_lane = [&](bool keep, uint32_t row) __attribute__((always_inline)) {
        const uint32_t mask = __ballot_sync(0xffffffffu, keep);
        if (mask == 0u) return;
        const uint32_t cnt = static_cast<uint32_t>(__popc(mask));
        uint32_t base = 0u;
        if (lane == 0u) {
            base = atomicAdd(&d_cand_count[t], cnt);
        }
        base = __shfl_sync(0xffffffffu, base, 0);
        if (keep) {
            const uint32_t rank = static_cast<uint32_t>(__popc(mask & ((1u << lane) - 1u)));
            const uint32_t pos  = base + rank;
            if (pos < max_candidates) {
                dst[pos] = static_cast<int32_t>(row);
            } else {
                atomicOr(&d_fallback_flags[t], QWEN4_Q2_FLAG_OVERFLOW_TOTAL);
            }
        }
    };

    const float4* ub4 = reinterpret_cast<const float4*>(ub_row);
    const uint32_t stride4 = gridDim.x * 256u;
    for (uint32_t q = blockIdx.x * 256u + tid; q < V4; q += stride4) {
        const float4   v  = __ldg(ub4 + q);
        const uint32_t r0 = q << 2;
        emit_lane((v.x >= tau) || isnan(v.x), r0 + 0u);
        emit_lane((v.y >= tau) || isnan(v.y), r0 + 1u);
        emit_lane((v.z >= tau) || isnan(v.z), r0 + 2u);
        emit_lane((v.w >= tau) || isnan(v.w), r0 + 3u);
    }

    /* Tail rows when V % 4 != 0 */
    if (blockIdx.x == 0u) {
        const uint32_t tail_start = V4 << 2;
        const uint32_t row        = tail_start + tid;
        const bool     keep       = (row < V) && ((ub_row[row] >= tau) || isnan(ub_row[row]));
        emit_lane(keep, row);
    }
}

/* Stage 3: Exact FP32 rescore over surviving candidates (folds in evaluated seed best!).
 * Grid = dim3(32, T), Block = 128 (4 warps/CTA -> 128 warps/token). */
template <typename WeightViewT, typename ActT>
__global__ void __launch_bounds__(128) k_pca32_rescore(
    WeightViewT w,
    const ActT* __restrict__ x,
    const int32_t* __restrict__ d_cand_ids,
    const uint32_t* __restrict__ d_cand_count,
    const uint64_t* __restrict__ d_seed_best_packed,
    uint32_t* __restrict__ d_fallback_flags,
    uint64_t* __restrict__ d_rescore_best_packed,
    uint32_t* __restrict__ d_rescore_done_ctas,
    int32_t* __restrict__ out_tokens,
    float* __restrict__ out_top1_logit,
    uint64_t* __restrict__ d_total_rows,
    uint64_t* __restrict__ d_total_survivors,
    uint32_t max_candidates,
    float output_multiplier,
    float softcap)
{
    const uint32_t t     = blockIdx.y;
    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5;
    const uint32_t lane  = tid & 31u;
    const uint32_t flags = d_fallback_flags[t];
    const uint32_t raw_n = d_cand_count[t];

    if (flags != QWEN4_Q2_FLAG_NONE || raw_n == 0u) {
        if (blockIdx.x == 0u && tid == 0u) {
            if (flags == QWEN4_Q2_FLAG_NONE && raw_n == 0u) {
                d_fallback_flags[t] = QWEN4_Q2_FLAG_NONFINITE_EMPTY;
            }
            if (d_total_rows) {
                atomicAdd(reinterpret_cast<unsigned long long*>(d_total_rows), 1ull);
            }
            if (d_total_survivors) {
                const uint32_t clamped = (raw_n < max_candidates) ? raw_n : max_candidates;
                atomicAdd(reinterpret_cast<unsigned long long*>(d_total_survivors),
                          static_cast<unsigned long long>(clamped));
            }
        }
        return;
    }

    const uint32_t n_cand   = (raw_n < max_candidates) ? raw_n : max_candidates;
    const ActT*    x_row    = x + static_cast<uint64_t>(t) * w.H;
    const int32_t* ids_row  = d_cand_ids + static_cast<uint64_t>(t) * max_candidates;
    const uint32_t ci_start = blockIdx.x * 4u + warp;
    const uint32_t ci_step  = gridDim.x * 4u;

    uint64_t best_packed = 0ull;
    for (uint32_t ci = ci_start; ci < n_cand; ci += ci_step) {
        const int32_t r = ids_row[ci];
        if (r >= 0 && static_cast<uint32_t>(r) < w.V) {
            const float dot = exact_row_dot_ext<WeightViewT, ActT>(w, x_row, static_cast<uint32_t>(r), lane);
            if (lane == 0u) {
                const float v = dot * output_multiplier;
                if (!isnan(v)) {
                    const uint64_t pk = pack_logit_row_u64(v, static_cast<uint32_t>(r));
                    if (pk > best_packed) best_packed = pk;
                }
            }
        }
    }

    __shared__ uint64_t s_warp_best[4];
    if (lane == 0u) s_warp_best[warp] = best_packed;
    __syncthreads();

    if (tid == 0u) {
        uint64_t cta_best = s_warp_best[0];
        if (s_warp_best[1] > cta_best) cta_best = s_warp_best[1];
        if (s_warp_best[2] > cta_best) cta_best = s_warp_best[2];
        if (s_warp_best[3] > cta_best) cta_best = s_warp_best[3];

        if (cta_best != 0ull) {
            atomicMax(reinterpret_cast<unsigned long long*>(&d_rescore_best_packed[t]),
                      static_cast<unsigned long long>(cta_best));
        }
        __threadfence();
        const uint32_t arrived = atomicAdd(&d_rescore_done_ctas[t], 1u) + 1u;
        if (arrived == gridDim.x) {
            uint64_t win = static_cast<uint64_t>(
                atomicOr(reinterpret_cast<unsigned long long*>(&d_rescore_best_packed[t]), 0ull));
            const uint64_t seed_win = d_seed_best_packed[t];
            if (seed_win > win) win = seed_win;

            if (win != 0ull) {
                const int32_t win_id = static_cast<int32_t>(
                    0xFFFFFFFFu - static_cast<uint32_t>(win & 0xFFFFFFFFull));
                const float win_val = q2::detail::ordered_u32_to_float(
                    static_cast<uint32_t>(win >> 32));
                out_tokens[t] = win_id;
                if (out_top1_logit) {
                    out_top1_logit[t] = q2::detail::apply_softcap_f32(win_val, softcap);
                }
            } else {
                d_fallback_flags[t] |= QWEN4_Q2_FLAG_NONFINITE_EMPTY;
            }

            d_rescore_best_packed[t] = 0ull;
            d_rescore_done_ctas[t]   = 0u;
            if (d_total_rows) {
                atomicAdd(reinterpret_cast<unsigned long long*>(d_total_rows), 1ull);
            }
            if (d_total_survivors) {
                atomicAdd(reinterpret_cast<unsigned long long*>(d_total_survivors),
                          static_cast<unsigned long long>(n_cand));
            }
        }
    }
}

static size_t compute_pca32_ws_bytes(uint32_t max_T, uint32_t V, uint32_t max_candidates) {
    const size_t T = static_cast<size_t>(max_T);
    const size_t K = static_cast<size_t>(max_candidates);
    size_t off = 0u;
    off = q2::align_up_256(off + T * 32u * sizeof(float));             /* d_xp */
    off = q2::align_up_256(off + T * sizeof(float));                   /* d_x_res_norm */
    off = q2::align_up_256(off + T * sizeof(float));                   /* d_mu_dot_x */
    off = q2::align_up_256(off + T * sizeof(float));                   /* d_token_eps */
    off = q2::align_up_256(off + T * static_cast<size_t>(V) * sizeof(float)); /* d_ub */
    off = q2::align_up_256(off + T * 8u * sizeof(uint64_t));           /* d_seed_dot */
    off = q2::align_up_256(off + T * 4u * sizeof(uint64_t));           /* d_seed_ub */
    off = q2::align_up_256(off + T * sizeof(uint32_t));                /* d_max_lb_u32 */
    off = q2::align_up_256(off + T * sizeof(float));                   /* d_tau */
    off = q2::align_up_256(off + T * sizeof(uint64_t));                /* d_seed_best_packed */
    off = q2::align_up_256(off + T * K * sizeof(int32_t));             /* d_cand_ids */
    off = q2::align_up_256(off + T * sizeof(uint32_t));                /* d_cand_count */
    off = q2::align_up_256(off + T * sizeof(uint32_t));                /* d_fallback_flags */
    off = q2::align_up_256(off + T * sizeof(int32_t));                 /* d_top1_id */
    off = q2::align_up_256(off + T * sizeof(float));                   /* d_top1_logit */
    off = q2::align_up_256(off + T * sizeof(uint64_t));                /* d_rescore_best_packed */
    off = q2::align_up_256(off + T * sizeof(uint32_t));                /* d_rescore_done_ctas */
    off = q2::align_up_256(off + T * sizeof(uint64_t));                /* d_fb_best_packed */
    off = q2::align_up_256(off + T * sizeof(uint32_t));                /* d_fb_done_ctas */
    off = q2::align_up_256(off + sizeof(uint64_t));                    /* d_total_rows */
    off = q2::align_up_256(off + sizeof(uint64_t));                    /* d_total_survivors */
    off = q2::align_up_256(off + sizeof(uint64_t));                    /* d_fallback_count */
    return off;
}

static bool init_pca32_common(
    Qwen4LmHeadPca32* st,
    const char*       sidecar_path,
    uint32_t          V,
    uint32_t          H,
    uint32_t          max_T,
    uint32_t          max_candidates,
    cudaStream_t      stream)
{
    if (!st || !sidecar_path || !*sidecar_path || V == 0u || H == 0u) return false;

    std::FILE* fp = std::fopen(sidecar_path, "rb");
    if (!fp) {
        std::fprintf(stderr, "qwen4_lm_head_pca32: failed to open %s\n", sidecar_path);
        return false;
    }

    Qwen4LmHeadPca32Header hdr{};
    const bool hdr_ok = (std::fread(&hdr, 1, sizeof(hdr), fp) == sizeof(hdr));
    if (!hdr_ok) {
        std::fclose(fp);
        std::fprintf(stderr, "qwen4_lm_head_pca32: short header in %s\n", sidecar_path);
        return false;
    }

    if (std::memcmp(hdr.magic, QWEN4_LMPCA32_MAGIC, 8) != 0 ||
        hdr.version != QWEN4_LMPCA32_VERSION ||
        hdr.header_size != QWEN4_LMPCA32_HEADER_SIZE) {
        std::fclose(fp);
        std::fprintf(stderr, "qwen4_lm_head_pca32: invalid magic/version in %s\n", sidecar_path);
        return false;
    }

    const uint32_t calc_crc = pca32_ieee_crc32(&hdr, 128u);
    if (calc_crc != hdr.header_crc32) {
        std::fclose(fp);
        std::fprintf(stderr, "qwen4_lm_head_pca32: header CRC32 mismatch in %s (got 0x%08x, exp 0x%08x)\n",
                     sidecar_path, calc_crc, hdr.header_crc32);
        return false;
    }

    if (hdr.vocab_size != V || hdr.hidden_size != H || hdr.pca_dim != 32u) {
        std::fclose(fp);
        std::fprintf(stderr, "qwen4_lm_head_pca32: geometry mismatch in %s (file V=%u H=%u K=%u vs req V=%u H=%u K=32)\n",
                     sidecar_path, hdr.vocab_size, hdr.hidden_size, hdr.pca_dim, V, H);
        return false;
    }

    const bool has_mu = (hdr.flags & QWEN4_LMPCA32_FLAG_HAS_MU) != 0u;
    const uint64_t exp_u_len  = static_cast<uint64_t>(H) * 32ull * sizeof(float);
    const uint64_t exp_c_len  = static_cast<uint64_t>(V) * 32ull * sizeof(__half);
    const uint64_t exp_r_len  = static_cast<uint64_t>(V) * sizeof(float);
    const uint64_t exp_mu_len = has_mu ? (static_cast<uint64_t>(H) * sizeof(float)) : 0ull;

    if (hdr.u_length != exp_u_len || hdr.c_length != exp_c_len ||
        hdr.r_length != exp_r_len || hdr.mu_length != exp_mu_len) {
        std::fclose(fp);
        std::fprintf(stderr, "qwen4_lm_head_pca32: payload length mismatch in %s\n", sidecar_path);
        return false;
    }

    std::vector<uint8_t> h_u(exp_u_len);
    std::vector<uint8_t> h_c(exp_c_len);
    std::vector<uint8_t> h_r(exp_r_len);
    std::vector<uint8_t> h_mu(exp_mu_len);

    auto read_at = [&](uint64_t off, void* dst, size_t n) -> bool {
        if (n == 0u) return true;
        if (std::fseek(fp, static_cast<long>(off), SEEK_SET) != 0) return false;
        return std::fread(dst, 1, n, fp) == n;
    };

    const bool payload_ok =
        read_at(hdr.u_offset, h_u.data(), h_u.size()) &&
        read_at(hdr.c_offset, h_c.data(), h_c.size()) &&
        read_at(hdr.r_offset, h_r.data(), h_r.size()) &&
        (!has_mu || read_at(hdr.mu_offset, h_mu.data(), h_mu.size()));
    std::fclose(fp);

    if (!payload_ok) {
        std::fprintf(stderr, "qwen4_lm_head_pca32: failed to read payload from %s\n", sidecar_path);
        return false;
    }

    const size_t ws_bytes = compute_pca32_ws_bytes(max_T, V, max_candidates);
    if (ws_bytes == 0u) return false;

    if (cudaMalloc(&st->d_U, exp_u_len) != cudaSuccess) return false;
    if (cudaMalloc(&st->d_C, exp_c_len) != cudaSuccess) return false;
    if (cudaMalloc(&st->d_R, exp_r_len) != cudaSuccess) return false;
    if (has_mu) {
        if (cudaMalloc(&st->d_mu, exp_mu_len) != cudaSuccess) return false;
    }
    if (cudaMalloc(&st->d_ws_buf, ws_bytes) != cudaSuccess) return false;

    if (cudaMemcpyAsync(st->d_U, h_u.data(), exp_u_len, cudaMemcpyHostToDevice, stream) != cudaSuccess) return false;
    if (cudaMemcpyAsync(st->d_C, h_c.data(), exp_c_len, cudaMemcpyHostToDevice, stream) != cudaSuccess) return false;
    if (cudaMemcpyAsync(st->d_R, h_r.data(), exp_r_len, cudaMemcpyHostToDevice, stream) != cudaSuccess) return false;
    if (has_mu) {
        if (cudaMemcpyAsync(st->d_mu, h_mu.data(), exp_mu_len, cudaMemcpyHostToDevice, stream) != cudaSuccess) return false;
    }
    if (cudaMemsetAsync(st->d_ws_buf, 0, ws_bytes, stream) != cudaSuccess) return false;
    if (cudaStreamSynchronize(stream) != cudaSuccess) return false;

    st->ws_bytes        = ws_bytes;
    st->allocated_bytes = exp_u_len + exp_c_len + exp_r_len + exp_mu_len + static_cast<uint64_t>(ws_bytes);
    st->max_dc_norm     = hdr.max_dc_norm;
    st->u_orth_err      = hdr.u_orth_err;
    st->max_w_norm      = hdr.max_w_norm;
    st->energy_captured = hdr.energy_captured;
    st->eps_xp_coef     = hdr.max_dc_norm * 1.05f + 1e-5f + hdr.u_orth_err * hdr.max_w_norm;
    st->has_mu          = has_mu;
    st->pca_dim         = 32u;

    uint8_t* p = reinterpret_cast<uint8_t*>(st->d_ws_buf);
    const size_t T = static_cast<size_t>(max_T);
    const size_t K = static_cast<size_t>(max_candidates);
    auto take = [&](size_t bytes) -> void* {
        void* cur = p;
        p += q2::align_up_256(bytes);
        return cur;
    };

    st->d_xp                  = reinterpret_cast<float*>(take(T * 32u * sizeof(float)));
    st->d_x_res_norm          = reinterpret_cast<float*>(take(T * sizeof(float)));
    st->d_mu_dot_x            = reinterpret_cast<float*>(take(T * sizeof(float)));
    st->d_token_eps           = reinterpret_cast<float*>(take(T * sizeof(float)));
    st->d_ub                  = reinterpret_cast<float*>(take(T * static_cast<size_t>(V) * sizeof(float)));
    st->d_seed_dot            = reinterpret_cast<uint64_t*>(take(T * 8u * sizeof(uint64_t)));
    st->d_seed_ub             = reinterpret_cast<uint64_t*>(take(T * 4u * sizeof(uint64_t)));
    st->d_max_lb_u32          = reinterpret_cast<uint32_t*>(take(T * sizeof(uint32_t)));
    st->d_tau                 = reinterpret_cast<float*>(take(T * sizeof(float)));
    st->d_seed_best_packed    = reinterpret_cast<uint64_t*>(take(T * sizeof(uint64_t)));
    st->d_cand_ids            = reinterpret_cast<int32_t*>(take(T * K * sizeof(int32_t)));
    st->d_cand_count          = reinterpret_cast<uint32_t*>(take(T * sizeof(uint32_t)));
    st->d_fallback_flags      = reinterpret_cast<uint32_t*>(take(T * sizeof(uint32_t)));
    st->d_top1_id             = reinterpret_cast<int32_t*>(take(T * sizeof(int32_t)));
    st->d_top1_logit          = reinterpret_cast<float*>(take(T * sizeof(float)));
    st->d_rescore_best_packed = reinterpret_cast<uint64_t*>(take(T * sizeof(uint64_t)));
    st->d_rescore_done_ctas   = reinterpret_cast<uint32_t*>(take(T * sizeof(uint32_t)));
    st->d_fb_best_packed      = reinterpret_cast<uint64_t*>(take(T * sizeof(uint64_t)));
    st->d_fb_done_ctas        = reinterpret_cast<uint32_t*>(take(T * sizeof(uint32_t)));
    st->d_total_rows          = reinterpret_cast<uint64_t*>(take(sizeof(uint64_t)));
    st->d_total_survivors     = reinterpret_cast<uint64_t*>(take(sizeof(uint64_t)));
    st->d_fallback_count      = reinterpret_cast<uint64_t*>(take(sizeof(uint64_t)));
    return true;
}

static inline q2::Fp8RowWeightView make_pca32_fp8_view(const Qwen4LmHeadPca32* st) {
    q2::Fp8RowWeightView v{};
    v.data         = reinterpret_cast<const uint8_t*>(st->w_data);
    v.row_scales   = st->w_row_scales;
    v.V            = st->V;
    v.H            = st->H;
    v.global_scale = st->w_global_scale;
    return v;
}

static inline q2::Bf16WeightView make_pca32_bf16_view(const Qwen4LmHeadPca32* st) {
    q2::Bf16WeightView v{};
    v.data = reinterpret_cast<const __nv_bfloat16*>(st->w_data);
    v.V    = st->V;
    v.H    = st->H;
    return v;
}

template <typename ActT>
static bool launch_pca32_impl(
    const Qwen4LmHeadPca32* st,
    const ActT*             d_h,
    uint32_t                T,
    int32_t*                d_out_tokens,
    cudaStream_t            stream,
    uint32_t*               d_out_flags,
    float*                  d_out_top1_logit,
    bool                    run_device_fallback)
{
    if (T == 0u) return true;
    if (!st || !st->initialized || !d_h || T > st->max_T) return false;

    int32_t*  tok_dst   = d_out_tokens ? d_out_tokens : st->d_top1_id;
    uint32_t* flags_dst = d_out_flags ? d_out_flags : st->d_fallback_flags;

    /* Stage 0: Project hidden state(s) onto U, exact residual L2 norm, reset per-step counters. */
    k_pca32_prep<ActT><<<T, 256, 0, stream>>>(
        d_h, st->d_U, st->d_mu,
        st->d_xp, st->d_x_res_norm, st->d_mu_dot_x, st->d_token_eps,
        st->d_seed_dot, st->d_seed_ub, st->d_max_lb_u32,
        st->d_seed_best_packed, st->d_cand_count, flags_dst,
        st->d_rescore_best_packed, st->d_rescore_done_ctas,
        st->H, st->eps_xp_coef);
    if (cudaGetLastError() != cudaSuccess) return false;

    /* Stage 1: L2-resident PCA-32 upper-bound & seed screen across all V rows. */
    const uint32_t row_ctas_all = (st->V + 31u) / 32u;
    const uint32_t screen_gx    = (row_ctas_all < 384u) ? ((row_ctas_all > 0u) ? row_ctas_all : 1u) : 384u;
    if (T == 1u) {
        k_pca32_screen<1><<<dim3(screen_gx, 1u), 128, 0, stream>>>(
            st->d_C, st->d_R, st->d_xp, st->d_x_res_norm, st->d_mu_dot_x, flags_dst,
            st->d_ub, st->d_seed_dot, st->d_seed_ub, st->d_max_lb_u32, st->V, T);
    } else if (T == 2u) {
        k_pca32_screen<2><<<dim3(screen_gx, 1u), 128, 0, stream>>>(
            st->d_C, st->d_R, st->d_xp, st->d_x_res_norm, st->d_mu_dot_x, flags_dst,
            st->d_ub, st->d_seed_dot, st->d_seed_ub, st->d_max_lb_u32, st->V, T);
    } else if (T <= 4u) {
        k_pca32_screen<4><<<dim3(screen_gx, 1u), 128, 0, stream>>>(
            st->d_C, st->d_R, st->d_xp, st->d_x_res_norm, st->d_mu_dot_x, flags_dst,
            st->d_ub, st->d_seed_dot, st->d_seed_ub, st->d_max_lb_u32, st->V, T);
    } else {
        const uint32_t gy = (T + 7u) / 8u;
        k_pca32_screen<8><<<dim3(screen_gx, gy), 128, 0, stream>>>(
            st->d_C, st->d_R, st->d_xp, st->d_x_res_norm, st->d_mu_dot_x, flags_dst,
            st->d_ub, st->d_seed_dot, st->d_seed_ub, st->d_max_lb_u32, st->V, T);
    }
    if (cudaGetLastError() != cudaSuccess) return false;

    /* Stage 1b: Exact evaluation of top-12 seeds -> tightest exact pruning threshold tau[t]. */
    if (st->is_fp8_row) {
        const q2::Fp8RowWeightView exact_w = make_pca32_fp8_view(st);
        k_pca32_eval_seeds<q2::Fp8RowWeightView, ActT><<<T, 128, 0, stream>>>(
            exact_w, d_h, st->d_seed_dot, st->d_seed_ub, st->d_max_lb_u32, st->d_token_eps,
            flags_dst, st->d_tau, st->d_seed_best_packed, st->output_multiplier);
    } else {
        const q2::Bf16WeightView exact_w = make_pca32_bf16_view(st);
        k_pca32_eval_seeds<q2::Bf16WeightView, ActT><<<T, 128, 0, stream>>>(
            exact_w, d_h, st->d_seed_dot, st->d_seed_ub, st->d_max_lb_u32, st->d_token_eps,
            flags_dst, st->d_tau, st->d_seed_best_packed, st->output_multiplier);
    }
    if (cudaGetLastError() != cudaSuccess) return false;

    /* Stage 2: Vectorized warp-ballot survivor compaction from L2-hot d_ub. */
    const uint32_t filt_blocks = (st->V + 1023u) / 1024u;
    const uint32_t filt_gx     = (filt_blocks < 256u) ? ((filt_blocks > 0u) ? filt_blocks : 1u) : 256u;
    k_pca32_filter<<<dim3(filt_gx, T), 256, 0, stream>>>(
        st->d_ub, st->d_tau, st->d_cand_ids, st->d_cand_count, flags_dst,
        st->V, st->max_candidates);
    if (cudaGetLastError() != cudaSuccess) return false;

    /* Stage 3: Exact FP32 rescore over all surviving candidates. */
    const uint32_t rescore_gx = 32u;
    if (st->is_fp8_row) {
        const q2::Fp8RowWeightView exact_w = make_pca32_fp8_view(st);
        k_pca32_rescore<q2::Fp8RowWeightView, ActT><<<dim3(rescore_gx, T), 128, 0, stream>>>(
            exact_w, d_h, st->d_cand_ids, st->d_cand_count, st->d_seed_best_packed,
            flags_dst, st->d_rescore_best_packed, st->d_rescore_done_ctas,
            tok_dst, st->d_top1_logit, st->d_total_rows, st->d_total_survivors,
            st->max_candidates, st->output_multiplier, st->softcap);
    } else {
        const q2::Bf16WeightView exact_w = make_pca32_bf16_view(st);
        k_pca32_rescore<q2::Bf16WeightView, ActT><<<dim3(rescore_gx, T), 128, 0, stream>>>(
            exact_w, d_h, st->d_cand_ids, st->d_cand_count, st->d_seed_best_packed,
            flags_dst, st->d_rescore_best_packed, st->d_rescore_done_ctas,
            tok_dst, st->d_top1_logit, st->d_total_rows, st->d_total_survivors,
            st->max_candidates, st->output_multiplier, st->softcap);
    }
    if (cudaGetLastError() != cudaSuccess) return false;

    if (!run_device_fallback) {
        if (d_out_top1_logit && d_out_top1_logit != st->d_top1_logit) {
            if (cudaMemcpyAsync(d_out_top1_logit, st->d_top1_logit,
                                static_cast<size_t>(T) * sizeof(float),
                                cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
                return false;
            }
        }
        return true;
    }

    /* Stage 4: Zero-host-sync exact full-vocab device fallback for any overflow/non-finite row. */
    float* safe_top1_out = (d_out_top1_logit && d_out_top1_logit != st->d_top1_logit)
                               ? d_out_top1_logit
                               : nullptr;
    const uint32_t fb_rows = (st->V + 63u) / 64u;
    const uint32_t fb_grid = (fb_rows < 192u) ? ((fb_rows > 0u) ? fb_rows : 1u) : 192u;
    if (st->is_fp8_row) {
        const q2::Fp8RowWeightView exact_w = make_pca32_fp8_view(st);
        k_qwen4_q2_exact_fallback<q2::Fp8RowWeightView, ActT, false>
            <<<fb_grid, 128, 0, stream>>>(
                exact_w, d_h, flags_dst,
                st->d_top1_logit, nullptr,
                st->d_cand_ids, st->d_cand_count,
                st->d_fb_best_packed, st->d_fb_done_ctas,
                tok_dst, safe_top1_out,
                st->d_fallback_count, nullptr,
                T, st->max_candidates,
                st->output_multiplier, st->softcap, 0.0f);
    } else {
        const q2::Bf16WeightView exact_w = make_pca32_bf16_view(st);
        k_qwen4_q2_exact_fallback<q2::Bf16WeightView, ActT, false>
            <<<fb_grid, 128, 0, stream>>>(
                exact_w, d_h, flags_dst,
                st->d_top1_logit, nullptr,
                st->d_cand_ids, st->d_cand_count,
                st->d_fb_best_packed, st->d_fb_done_ctas,
                tok_dst, safe_top1_out,
                st->d_fallback_count, nullptr,
                T, st->max_candidates,
                st->output_multiplier, st->softcap, 0.0f);
    }
    return cudaGetLastError() == cudaSuccess;
}

} /* anonymous namespace */

bool qwen4_lm_head_pca32_init_fp8(
    Qwen4LmHeadPca32* st,
    const char*       sidecar_path,
    const uint8_t*    d_w_fp8,
    const float*      d_row_scales,
    uint32_t          V,
    uint32_t          H,
    float             global_scale,
    uint32_t          max_T,
    uint32_t          max_candidates,
    cudaStream_t      stream)
{
    if (!st || !sidecar_path || !d_w_fp8 || V == 0u || H == 0u || (H & 15u) != 0u) return false;
    if (max_T == 0u) max_T = 32u;
    if (max_candidates == 0u) max_candidates = 4096u;

    qwen4_lm_head_pca32_free(st);

    st->V              = V;
    st->H              = H;
    st->max_T          = max_T;
    st->max_candidates = max_candidates;
    st->w_data         = d_w_fp8;
    st->w_row_scales   = d_row_scales;
    st->w_global_scale = global_scale;
    st->is_fp8_row     = true;

    if (!init_pca32_common(st, sidecar_path, V, H, max_T, max_candidates, stream)) {
        qwen4_lm_head_pca32_free(st);
        return false;
    }
    st->initialized = true;
    return true;
}

bool qwen4_lm_head_pca32_init_bf16(
    Qwen4LmHeadPca32*    st,
    const char*          sidecar_path,
    const __nv_bfloat16* d_w_bf16,
    uint32_t             V,
    uint32_t             H,
    uint32_t             max_T,
    uint32_t             max_candidates,
    cudaStream_t         stream)
{
    if (!st || !sidecar_path || !d_w_bf16 || V == 0u || H == 0u || (H & 15u) != 0u) return false;
    if (max_T == 0u) max_T = 32u;
    if (max_candidates == 0u) max_candidates = 4096u;

    qwen4_lm_head_pca32_free(st);

    st->V              = V;
    st->H              = H;
    st->max_T          = max_T;
    st->max_candidates = max_candidates;
    st->w_data         = d_w_bf16;
    st->w_row_scales   = nullptr;
    st->w_global_scale = 1.0f;
    st->is_fp8_row     = false;

    if (!init_pca32_common(st, sidecar_path, V, H, max_T, max_candidates, stream)) {
        qwen4_lm_head_pca32_free(st);
        return false;
    }
    st->initialized = true;
    return true;
}

void qwen4_lm_head_pca32_free(Qwen4LmHeadPca32* st) {
    if (!st) return;
    if (st->d_U)      cudaFree(st->d_U);
    if (st->d_C)      cudaFree(st->d_C);
    if (st->d_R)      cudaFree(st->d_R);
    if (st->d_mu)     cudaFree(st->d_mu);
    if (st->d_ws_buf) cudaFree(st->d_ws_buf);
    *st = Qwen4LmHeadPca32{};
}

bool qwen4_lm_head_pca32_can_use(
    const Qwen4LmHeadPca32* st,
    uint32_t                T,
    float                   temperature,
    bool                    need_logprobs,
    bool                    echo,
    bool                    need_full_logits,
    float                   presence_penalty,
    float                   repetition_penalty,
    bool                    has_logit_bias,
    bool                    has_grammar_mask,
    uint32_t                V_limit,
    bool                    bypass_env_check)
{
    if (!bypass_env_check && !qwen4_lm_head_pca32_enabled()) return false;
    if (!st || !st->initialized) return false;
    if (T == 0u || T > st->max_T) return false;
    if (need_full_logits) return false;
    if (V_limit > 0u && V_limit < st->V) return false;
    if (!std::isfinite(temperature)) return false;
    if (!std::isfinite(st->output_multiplier) || st->output_multiplier <= 0.0f) return false;

    const bool has_penalties =
        (!std::isfinite(presence_penalty)   || presence_penalty   != 0.0f) ||
        (!std::isfinite(repetition_penalty) || repetition_penalty != 1.0f);

    return q2::can_use_q2_greedy_screen(
        temperature,
        need_logprobs,
        echo,
        has_logit_bias || has_grammar_mask,
        has_penalties);
}

bool qwen4_lm_head_pca32_launch_f32(
    const Qwen4LmHeadPca32* st,
    const float*            d_h_f32,
    uint32_t                T,
    int32_t*                d_out_tokens,
    cudaStream_t            stream,
    uint32_t*               d_out_flags,
    float*                  d_out_top1_logit,
    bool                    run_device_fallback)
{
    return launch_pca32_impl<float>(
        st, d_h_f32, T, d_out_tokens, stream, d_out_flags, d_out_top1_logit, run_device_fallback);
}

bool qwen4_lm_head_pca32_launch_bf16(
    const Qwen4LmHeadPca32* st,
    const __nv_bfloat16*    d_h_bf16,
    uint32_t                T,
    int32_t*                d_out_tokens,
    cudaStream_t            stream,
    uint32_t*               d_out_flags,
    float*                  d_out_top1_logit,
    bool                    run_device_fallback)
{
    return launch_pca32_impl<__nv_bfloat16>(
        st, d_h_bf16, T, d_out_tokens, stream, d_out_flags, d_out_top1_logit, run_device_fallback);
}

bool qwen4_lm_head_pca32_launch_fp16(
    const Qwen4LmHeadPca32* st,
    const __half*           d_h_fp16,
    uint32_t                T,
    int32_t*                d_out_tokens,
    cudaStream_t            stream,
    uint32_t*               d_out_flags,
    float*                  d_out_top1_logit,
    bool                    run_device_fallback)
{
    return launch_pca32_impl<__half>(
        st, d_h_fp16, T, d_out_tokens, stream, d_out_flags, d_out_top1_logit, run_device_fallback);
}

bool qwen4_lm_head_pca32_read_stats(
    const Qwen4LmHeadPca32* st, Qwen4LmHeadPca32Stats* out, cudaStream_t stream)
{
    if (!st || !st->initialized || !out) return false;
    uint64_t tr = 0ull, ts = 0ull, fb = 0ull;
    if (cudaMemcpyAsync(&tr, st->d_total_rows,      sizeof(uint64_t), cudaMemcpyDeviceToHost, stream) != cudaSuccess) return false;
    if (cudaMemcpyAsync(&ts, st->d_total_survivors, sizeof(uint64_t), cudaMemcpyDeviceToHost, stream) != cudaSuccess) return false;
    if (cudaMemcpyAsync(&fb, st->d_fallback_count,  sizeof(uint64_t), cudaMemcpyDeviceToHost, stream) != cudaSuccess) return false;
    if (cudaStreamSynchronize(stream) != cudaSuccess) return false;
    out->total_rows      = tr;
    out->total_survivors = ts;
    out->fallback_rows   = fb;
    return true;
}

bool qwen4_lm_head_pca32_reset_stats(const Qwen4LmHeadPca32* st, cudaStream_t stream) {
    if (!st || !st->initialized) return false;
    if (cudaMemsetAsync(st->d_total_rows,      0, sizeof(uint64_t), stream) != cudaSuccess) return false;
    if (cudaMemsetAsync(st->d_total_survivors, 0, sizeof(uint64_t), stream) != cudaSuccess) return false;
    if (cudaMemsetAsync(st->d_fallback_count,  0, sizeof(uint64_t), stream) != cudaSuccess) return false;
    return true;
}

/* ============================================================================
 * 7. Certified Exact Block-64 Affine Q4 (AffQ4-b64) Sampled LM-Head Wrapper
 *
 * All device kernels are 100% __forceinline__ / STACK:0 / LOCAL:0 / CALL.REL==0
 * and 100% CUDA-Graph-capture-safe (zero host syncs, zero dynamic allocations).
 * ============================================================================ */

namespace {

namespace affq4 = sparkles::sm121::lm_head_exact_stoch;

static_assert(sizeof(Qwen4AffQ4RowParams) == sizeof(affq4::StochSampleParams),
              "Qwen4AffQ4RowParams size mismatch");
static_assert(alignof(Qwen4AffQ4RowParams) == alignof(affq4::StochSampleParams),
              "Qwen4AffQ4RowParams align mismatch");
static_assert(offsetof(Qwen4AffQ4RowParams, temperature) == offsetof(affq4::StochSampleParams, temperature) &&
              offsetof(Qwen4AffQ4RowParams, top_p)       == offsetof(affq4::StochSampleParams, top_p) &&
              offsetof(Qwen4AffQ4RowParams, min_p)       == offsetof(affq4::StochSampleParams, min_p) &&
              offsetof(Qwen4AffQ4RowParams, top_k)       == offsetof(affq4::StochSampleParams, top_k) &&
              offsetof(Qwen4AffQ4RowParams, seed)        == offsetof(affq4::StochSampleParams, seed) &&
              offsetof(Qwen4AffQ4RowParams, counter)     == offsetof(affq4::StochSampleParams, counter),
              "Qwen4AffQ4RowParams field layout mismatch");

static_assert(QWEN4_AFFQ4_FLAG_NONE             == affq4::kFlagNone,             "affq4 flag mismatch");
static_assert(QWEN4_AFFQ4_FLAG_OVERFLOW         == affq4::kFlagOverflow,         "affq4 flag mismatch");
static_assert(QWEN4_AFFQ4_FLAG_NONFINITE_EMPTY  == affq4::kFlagNonFiniteOrEmpty, "affq4 flag mismatch");
static_assert(QWEN4_AFFQ4_FLAG_INVALID_PARAMS   == affq4::kFlagInvalidParams,    "affq4 flag mismatch");
static_assert(QWEN4_AFFQ4_FLAG_SAMPLER_OVERFLOW == affq4::kFlagSamplerOverflow,  "affq4 flag mismatch");
static_assert(QWEN4_AFFQ4_FLAG_TOPP_CERT_FAIL   == affq4::kFlagTopPCertFail,     "affq4 flag mismatch");

__global__ void __launch_bounds__(32) k_qwen4_affq4_fill_uniform_params(
    affq4::StochSampleParams* __restrict__ dst,
    uint32_t T,
    float temperature,
    float top_p,
    float min_p,
    uint32_t top_k)
{
    for (uint32_t i = threadIdx.x; i < T; i += blockDim.x) {
        affq4::StochSampleParams p{};
        p.temperature = temperature;
        p.top_p       = top_p;
        p.min_p       = min_p;
        p.top_k       = top_k;
        p.seed        = 0ull;
        p.counter     = 0ull;
        dst[i]        = p;
    }
}

/* Zero-host-sync CUDA-Graph-safe exact full-vocab fallback + telemetry updater.
 * Fast path (>99.9% of calls): CTA 0 tid 0 updates stats; all CTAs see flags == 0 and exit (~2 us).
 * Slow path (only rows with flags[t] != 0): all CTAs cooperatively write exact full-vocab FP32 logits. */
template <typename WeightViewT, typename ActT>
__global__ void __launch_bounds__(128) k_qwen4_affq4_exact_fallback(
    WeightViewT w,
    const ActT* __restrict__ x,
    const uint32_t* __restrict__ flags,
    const uint32_t* __restrict__ cand_count,
    float* __restrict__ d_logits_out,
    uint64_t* __restrict__ d_total_rows,
    uint64_t* __restrict__ d_total_survivors,
    uint64_t* __restrict__ d_fallback_rows,
    uint32_t T,
    float output_multiplier)
{
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    bool any_fb = false;
    uint64_t sum_surv = 0ull;
    uint64_t sum_fb   = 0ull;
    for (uint32_t t = 0u; t < T; ++t) {
        if (flags[t] != 0u) {
            any_fb = true;
            ++sum_fb;
        } else {
            sum_surv += static_cast<uint64_t>(cand_count[t]);
        }
    }
    if (blockIdx.x == 0u && tid == 0u) {
        if (d_total_rows) {
            atomicAdd(reinterpret_cast<unsigned long long*>(d_total_rows), static_cast<unsigned long long>(T));
        }
        if (d_total_survivors && sum_surv > 0ull) {
            atomicAdd(reinterpret_cast<unsigned long long*>(d_total_survivors), static_cast<unsigned long long>(sum_surv));
        }
        if (d_fallback_rows && sum_fb > 0ull) {
            atomicAdd(reinterpret_cast<unsigned long long*>(d_fallback_rows), static_cast<unsigned long long>(sum_fb));
        }
    }
    if (!any_fb) return;

    const uint32_t row_start = blockIdx.x * 4u + warp;
    const uint32_t row_step  = gridDim.x * 4u;
    for (uint32_t t = 0u; t < T; ++t) {
        if (flags[t] == 0u) continue;
        const ActT* x_row   = x + static_cast<uint64_t>(t) * w.H;
        float*      out_row = d_logits_out + static_cast<uint64_t>(t) * w.V;
        for (uint32_t r = row_start; r < w.V; r += row_step) {
            const float dot = exact_row_dot_ext<WeightViewT, ActT>(w, x_row, r, lane);
            if (lane == 0u) {
                out_row[r] = dot * output_multiplier;
            }
        }
    }
}

static size_t compute_affq4_aux_bytes(uint32_t max_T) {
    const size_t T = static_cast<size_t>(max_T);
    size_t off = 0u;
    off = affq4::align_up_256(off + T * sizeof(Qwen4AffQ4RowParams)); /* d_row_params */
    off = affq4::align_up_256(off + T * sizeof(uint32_t));            /* d_fallback_flags */
    off = affq4::align_up_256(off + T * sizeof(uint32_t));            /* d_cand_count */
    off = affq4::align_up_256(off + sizeof(uint64_t));                /* d_total_rows */
    off = affq4::align_up_256(off + sizeof(uint64_t));                /* d_total_survivors */
    off = affq4::align_up_256(off + sizeof(uint64_t));                /* d_fallback_rows */
    return off;
}

static bool alloc_affq4_buffers(
    Qwen4LmHeadAffQ4* st,
    uint32_t          V,
    uint32_t          H,
    uint32_t          max_T,
    uint32_t          max_candidates,
    cudaStream_t      stream)
{
    const size_t codes_bytes = affq4::q4_codes_bytes(V, H);
    const size_t meta_bytes  = affq4::q4_meta_bytes(V, H);
    const size_t err_bytes   = affq4::q4_err_bytes(V);
    const size_t ws_bytes    = affq4::workspace_bytes(static_cast<int>(max_T),
                                                      static_cast<int>(max_candidates), V, H);
    const size_t aux_bytes   = compute_affq4_aux_bytes(max_T);
    if (codes_bytes == 0u || meta_bytes == 0u || err_bytes == 0u || ws_bytes == 0u || aux_bytes == 0u) {
        return false;
    }

    if (cudaMalloc(&st->d_q4_codes,      codes_bytes) != cudaSuccess) return false;
    if (cudaMalloc(&st->d_q4_meta,       meta_bytes)  != cudaSuccess) return false;
    if (cudaMalloc(&st->d_q4_row_err_l2, err_bytes)   != cudaSuccess) return false;
    if (cudaMalloc(&st->d_q4_max_w_l2,   256u)        != cudaSuccess) return false;
    if (cudaMalloc(&st->d_ws_buf,        ws_bytes)    != cudaSuccess) return false;
    if (cudaMalloc(&st->d_aux_buf,       aux_bytes)   != cudaSuccess) return false;

    st->ws_bytes        = ws_bytes;
    st->aux_bytes       = aux_bytes;
    st->table_bytes     = static_cast<uint64_t>(codes_bytes) +
                          static_cast<uint64_t>(meta_bytes) +
                          static_cast<uint64_t>(err_bytes) + 256ull;
    st->allocated_bytes = st->table_bytes +
                          static_cast<uint64_t>(ws_bytes) +
                          static_cast<uint64_t>(aux_bytes);

    uint8_t* p = reinterpret_cast<uint8_t*>(st->d_aux_buf);
    const size_t T = static_cast<size_t>(max_T);
    auto take = [&](size_t bytes) -> void* {
        void* cur = p;
        p += affq4::align_up_256(bytes);
        return cur;
    };
    st->d_row_params      = reinterpret_cast<Qwen4AffQ4RowParams*>(take(T * sizeof(Qwen4AffQ4RowParams)));
    st->d_fallback_flags  = reinterpret_cast<uint32_t*>(take(T * sizeof(uint32_t)));
    st->d_cand_count      = reinterpret_cast<uint32_t*>(take(T * sizeof(uint32_t)));
    st->d_total_rows      = reinterpret_cast<uint64_t*>(take(sizeof(uint64_t)));
    st->d_total_survivors = reinterpret_cast<uint64_t*>(take(sizeof(uint64_t)));
    st->d_fallback_rows   = reinterpret_cast<uint64_t*>(take(sizeof(uint64_t)));

    if (cudaMemsetAsync(st->d_ws_buf,  0, st->ws_bytes,  stream) != cudaSuccess) return false;
    if (cudaMemsetAsync(st->d_aux_buf, 0, st->aux_bytes, stream) != cudaSuccess) return false;
    return true;
}

static inline affq4::Q4Block64Weights make_affq4_weights(const Qwen4LmHeadAffQ4* st) {
    affq4::Q4Block64Weights w{};
    w.codes      = st->d_q4_codes;
    w.meta       = st->d_q4_meta;
    w.row_err_l2 = st->d_q4_row_err_l2;
    w.d_max_w_l2 = st->d_q4_max_w_l2;
    w.V          = st->V;
    w.H          = st->H;
    return w;
}

static inline q2::Fp8RowWeightView make_affq4_fp8_view(const Qwen4LmHeadAffQ4* st) {
    q2::Fp8RowWeightView v{};
    v.data         = reinterpret_cast<const uint8_t*>(st->w_data);
    v.row_scales   = st->w_row_scales;
    v.V            = st->V;
    v.H            = st->H;
    v.global_scale = st->w_global_scale;
    return v;
}

static inline q2::Bf16WeightView make_affq4_bf16_view(const Qwen4LmHeadAffQ4* st) {
    q2::Bf16WeightView v{};
    v.data = reinterpret_cast<const __nv_bfloat16*>(st->w_data);
    v.V    = st->V;
    v.H    = st->H;
    return v;
}

} /* anonymous namespace */

bool qwen4_lm_head_affq4_init_fp8(
    Qwen4LmHeadAffQ4* st,
    const uint8_t*    d_w_fp8,
    const float*      d_row_scales,
    uint32_t          V,
    uint32_t          H,
    float             global_scale,
    uint32_t          max_T,
    uint32_t          max_candidates,
    cudaStream_t      stream)
{
    if (!st || !d_w_fp8 || V == 0u || H == 0u || (H & 127u) != 0u) return false;
    if (max_T == 0u) max_T = QWEN4_AFFQ4_MAX_T;
    if (max_T > QWEN4_AFFQ4_MAX_T) max_T = QWEN4_AFFQ4_MAX_T;
    if (max_candidates < 512u) max_candidates = 8192u;

    qwen4_lm_head_affq4_free(st);

    st->V              = V;
    st->H              = H;
    st->max_T          = max_T;
    st->max_candidates = max_candidates;
    st->w_data         = d_w_fp8;
    st->w_row_scales   = d_row_scales;
    st->w_global_scale = global_scale;
    st->is_fp8_row     = true;

    if (!alloc_affq4_buffers(st, V, H, max_T, max_candidates, stream)) {
        qwen4_lm_head_affq4_free(st);
        return false;
    }

    const q2::Fp8RowWeightView    wv  = make_affq4_fp8_view(st);
    const affq4::Q4Block64Weights q4w = make_affq4_weights(st);
    cudaError_t err = affq4::build_q4_from_fp8_rowscale(wv, q4w, stream);
    if (err == cudaSuccess) err = cudaStreamSynchronize(stream);
    if (err != cudaSuccess) {
        std::fprintf(stderr, "qwen4_lm_head_affq4_init_fp8 failed: %s\n", cudaGetErrorString(err));
        qwen4_lm_head_affq4_free(st);
        return false;
    }
    st->initialized = true;
    return true;
}

bool qwen4_lm_head_affq4_init_bf16(
    Qwen4LmHeadAffQ4*    st,
    const __nv_bfloat16* d_w_bf16,
    uint32_t             V,
    uint32_t             H,
    uint32_t             max_T,
    uint32_t             max_candidates,
    cudaStream_t         stream)
{
    if (!st || !d_w_bf16 || V == 0u || H == 0u || (H & 127u) != 0u) return false;
    if (max_T == 0u) max_T = QWEN4_AFFQ4_MAX_T;
    if (max_T > QWEN4_AFFQ4_MAX_T) max_T = QWEN4_AFFQ4_MAX_T;
    if (max_candidates < 512u) max_candidates = 8192u;

    qwen4_lm_head_affq4_free(st);

    st->V              = V;
    st->H              = H;
    st->max_T          = max_T;
    st->max_candidates = max_candidates;
    st->w_data         = d_w_bf16;
    st->w_row_scales   = nullptr;
    st->w_global_scale = 1.0f;
    st->is_fp8_row     = false;

    if (!alloc_affq4_buffers(st, V, H, max_T, max_candidates, stream)) {
        qwen4_lm_head_affq4_free(st);
        return false;
    }

    const q2::Bf16WeightView      wv  = make_affq4_bf16_view(st);
    const affq4::Q4Block64Weights q4w = make_affq4_weights(st);
    cudaError_t err = affq4::build_q4_from_bf16(wv, q4w, stream);
    if (err == cudaSuccess) err = cudaStreamSynchronize(stream);
    if (err != cudaSuccess) {
        std::fprintf(stderr, "qwen4_lm_head_affq4_init_bf16 failed: %s\n", cudaGetErrorString(err));
        qwen4_lm_head_affq4_free(st);
        return false;
    }
    st->initialized = true;
    return true;
}

void qwen4_lm_head_affq4_free(Qwen4LmHeadAffQ4* st) {
    if (!st) return;
    if (st->d_q4_codes)      cudaFree(st->d_q4_codes);
    if (st->d_q4_meta)       cudaFree(st->d_q4_meta);
    if (st->d_q4_row_err_l2) cudaFree(st->d_q4_row_err_l2);
    if (st->d_q4_max_w_l2)   cudaFree(st->d_q4_max_w_l2);
    if (st->d_ws_buf)        cudaFree(st->d_ws_buf);
    if (st->d_aux_buf)       cudaFree(st->d_aux_buf);
    *st = Qwen4LmHeadAffQ4{};
}

bool qwen4_lm_head_affq4_can_use(
    const Qwen4LmHeadAffQ4* st,
    uint32_t                T,
    float                   temperature,
    float                   min_p,
    uint32_t                top_k,
    bool                    need_logprobs,
    bool                    echo,
    float                   presence_penalty,
    float                   repetition_penalty,
    bool                    has_logit_bias,
    bool                    has_grammar_mask,
    uint32_t                V_limit,
    bool                    bypass_env_check,
    float                   top_p)
{
    if (!bypass_env_check && !qwen4_lm_head_affq4_enabled()) return false;
    if (!st || !st->initialized) return false;
    if (T == 0u || T > st->max_T || T > QWEN4_AFFQ4_MAX_T) return false;
    if ((st->V & 3u) != 0u && T > 1u) return false;
    if (V_limit > 0u && V_limit < st->V) return false;
    if (!std::isfinite(temperature) || !std::isfinite(min_p) || min_p < 0.0f) return false;
    if (!std::isfinite(top_p) || top_p <= 0.0f || top_p > 1.0f) return false;
    if (!std::isfinite(st->output_multiplier) || st->output_multiplier <= 0.0f) return false;

    const bool has_penalties =
        (!std::isfinite(presence_penalty)   || presence_penalty   != 0.0f) ||
        (!std::isfinite(repetition_penalty) || repetition_penalty != 1.0f);

    return affq4::can_use_exact_stoch_or_topk_screen(
        temperature,
        min_p,
        top_k,
        need_logprobs,
        echo,
        has_logit_bias || has_grammar_mask,
        has_penalties,
        top_p);
}

bool qwen4_lm_head_affq4_launch(
    const Qwen4LmHeadAffQ4*    st,
    const float*               d_h_f32,
    const Qwen4AffQ4RowParams* d_params,
    uint32_t                   T,
    float*                     d_logits_out,
    cudaStream_t               stream,
    uint32_t*                  d_out_flags,
    bool                       run_device_fallback)
{
    if (T == 0u) return true;
    if (!st || !st->initialized || !d_h_f32 || !d_params || !d_logits_out || T > st->max_T) {
        return false;
    }

    affq4::ExactStochWorkspace ws{};
    if (!ws.bind(st->d_ws_buf, st->ws_bytes,
                 static_cast<int>(st->max_T),
                 static_cast<int>(st->max_candidates),
                 st->V, st->H)) {
        return false;
    }

    const affq4::Q4Block64Weights   q4w = make_affq4_weights(st);
    const affq4::StochSampleParams* sp  = reinterpret_cast<const affq4::StochSampleParams*>(d_params);
    uint32_t* flags_dst = d_out_flags ? d_out_flags : st->d_fallback_flags;

    cudaError_t err = cudaSuccess;
    if (st->is_fp8_row) {
        const q2::Fp8RowWeightView exact_w = make_affq4_fp8_view(st);
        err = affq4::launch_lm_head_exact_stoch_logits(
            q4w, exact_w, d_h_f32, sp, T, ws, d_logits_out,
            flags_dst, st->d_cand_count, st->output_multiplier, stream,
            /*allow_topk_no_minp=*/true, /*pruned_fill_val=*/-INFINITY);
    } else {
        const q2::Bf16WeightView exact_w = make_affq4_bf16_view(st);
        err = affq4::launch_lm_head_exact_stoch_logits(
            q4w, exact_w, d_h_f32, sp, T, ws, d_logits_out,
            flags_dst, st->d_cand_count, st->output_multiplier, stream,
            /*allow_topk_no_minp=*/true, /*pruned_fill_val=*/-INFINITY);
    }
    if (err != cudaSuccess) return false;

    if (!run_device_fallback) return true;

    const uint32_t row_ctas = (st->V + 63u) / 64u;
    const uint32_t fb_grid  = (row_ctas < 192u) ? ((row_ctas > 0u) ? row_ctas : 1u) : 192u;
    if (st->is_fp8_row) {
        const q2::Fp8RowWeightView exact_w = make_affq4_fp8_view(st);
        k_qwen4_affq4_exact_fallback<q2::Fp8RowWeightView, float><<<fb_grid, 128, 0, stream>>>(
            exact_w, d_h_f32, ws.fallback_flags, st->d_cand_count, d_logits_out,
            st->d_total_rows, st->d_total_survivors, st->d_fallback_rows,
            T, st->output_multiplier);
    } else {
        const q2::Bf16WeightView exact_w = make_affq4_bf16_view(st);
        k_qwen4_affq4_exact_fallback<q2::Bf16WeightView, float><<<fb_grid, 128, 0, stream>>>(
            exact_w, d_h_f32, ws.fallback_flags, st->d_cand_count, d_logits_out,
            st->d_total_rows, st->d_total_survivors, st->d_fallback_rows,
            T, st->output_multiplier);
    }
    return cudaGetLastError() == cudaSuccess;
}

bool qwen4_lm_head_affq4_launch_uniform(
    const Qwen4LmHeadAffQ4* st,
    const float*            d_h_f32,
    uint32_t                T,
    float                   temperature,
    float                   top_p,
    float                   min_p,
    uint32_t                top_k,
    float*                  d_logits_out,
    cudaStream_t            stream,
    uint32_t*               d_out_flags,
    bool                    run_device_fallback)
{
    if (T == 0u) return true;
    if (!st || !st->initialized || T > st->max_T) return false;
    k_qwen4_affq4_fill_uniform_params<<<1, 32, 0, stream>>>(
        reinterpret_cast<affq4::StochSampleParams*>(st->d_row_params),
        T, temperature, top_p, min_p, top_k);
    if (cudaGetLastError() != cudaSuccess) return false;
    return qwen4_lm_head_affq4_launch(
        st, d_h_f32, st->d_row_params, T, d_logits_out, stream, d_out_flags, run_device_fallback);
}

bool qwen4_lm_head_affq4_read_stats(
    const Qwen4LmHeadAffQ4* st, Qwen4LmHeadAffQ4Stats* out, cudaStream_t stream)
{
    if (!st || !st->initialized || !out) return false;
    uint64_t tr = 0ull, ts = 0ull, fb = 0ull;
    if (cudaMemcpyAsync(&tr, st->d_total_rows,      sizeof(uint64_t), cudaMemcpyDeviceToHost, stream) != cudaSuccess) return false;
    if (cudaMemcpyAsync(&ts, st->d_total_survivors, sizeof(uint64_t), cudaMemcpyDeviceToHost, stream) != cudaSuccess) return false;
    if (cudaMemcpyAsync(&fb, st->d_fallback_rows,   sizeof(uint64_t), cudaMemcpyDeviceToHost, stream) != cudaSuccess) return false;
    if (cudaStreamSynchronize(stream) != cudaSuccess) return false;
    out->total_rows      = tr;
    out->total_survivors = ts;
    out->fallback_rows   = fb;
    return true;
}

bool qwen4_lm_head_affq4_reset_stats(const Qwen4LmHeadAffQ4* st, cudaStream_t stream) {
    if (!st || !st->initialized) return false;
    if (cudaMemsetAsync(st->d_total_rows,      0, sizeof(uint64_t), stream) != cudaSuccess) return false;
    if (cudaMemsetAsync(st->d_total_survivors, 0, sizeof(uint64_t), stream) != cudaSuccess) return false;
    if (cudaMemsetAsync(st->d_fallback_rows,   0, sizeof(uint64_t), stream) != cudaSuccess) return false;
    return true;
}
