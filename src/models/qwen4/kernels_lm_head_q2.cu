/*
 * Qwen4-35B-A3B Exact 2-Stage Greedy Q2 LM-Head Wrapper Implementation (NVIDIA GB10, sm_121a).
 *
 * Single translation unit owning src/core/lm_head_q2.cuh kernel instantiations + Qwen4 FP32->BF16
 * staging + zero-host-sync CUDA-Graph-safe exact device fallback & FP32 tie-break kernels.
 */

#include "kernels_lm_head_q2.h"
#include "core/lm_head_q2.cuh"

#include <cmath>
#include <cstdio>
#include <cstring>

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
    const size_t meta_bytes  = q2::q2_meta_bytes(V, H);
    const size_t ws_bytes    = q2::workspace_bytes(static_cast<int>(max_T),
                                                   static_cast<int>(max_candidates), V, H);
    const size_t aux_bytes   = compute_aux_bytes(max_T, H);
    if (codes_bytes == 0u || meta_bytes == 0u || ws_bytes == 0u || aux_bytes == 0u) {
        return false;
    }

    if (!st->borrowed_tables) {
        if (cudaMalloc(&st->d_q2_codes, codes_bytes) != cudaSuccess) return false;
        if (cudaMalloc(&st->d_q2_meta, meta_bytes) != cudaSuccess) return false;
    }
    if (cudaMalloc(&st->d_ws_buf,   ws_bytes)    != cudaSuccess) return false;
    if (cudaMalloc(&st->d_aux_buf,  aux_bytes)   != cudaSuccess) return false;

    st->ws_bytes  = ws_bytes;
    st->aux_bytes = aux_bytes;
    st->allocated_bytes = (st->borrowed_tables ? 0ull : codes_bytes + meta_bytes) +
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
        err = q2::launch_lm_head_q2_greedy(q2w, exact_w, d_h_screen, T, ws, params, out, stream);
    } else {
        const q2::Bf16WeightView exact_w = make_bf16_view(st);
        err = q2::launch_lm_head_q2_greedy(q2w, exact_w, d_h_screen, T, ws, params, out, stream);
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
    cudaStream_t   stream,
    const Qwen4LmHeadQ2* owner)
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
    // The packed index is immutable. Candidate buffers and counters remain per stream.
    if (owner && owner->initialized && owner->is_fp8_row && owner->V == V && owner->H == H &&
        owner->w_data == d_w_fp8 && owner->w_row_scales == d_row_scales &&
        owner->w_global_scale == global_scale && !owner->borrowed_tables) {
        st->borrowed_tables = true;
        st->d_q2_codes = owner->d_q2_codes;
        st->d_q2_meta = owner->d_q2_meta;
    }

    if (!alloc_common_buffers(st, V, H, max_T, max_candidates, stream)) {
        qwen4_lm_head_q2_free(st);
        return false;
    }

    if (st->borrowed_tables) { st->initialized = true; return true; }
    const q2::Fp8RowWeightView wv  = make_fp8_view(st);
    const q2::Q2ScreenWeights  q2w = make_weights(st);
    cudaError_t err = q2::build_q2_from_fp8_rowscale(wv, q2w, stream);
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

    if (!alloc_common_buffers(st, V, H, max_T, max_candidates, stream)) {
        qwen4_lm_head_q2_free(st);
        return false;
    }

    const q2::Bf16WeightView  wv  = make_bf16_view(st);
    const q2::Q2ScreenWeights q2w = make_weights(st);
    cudaError_t err = q2::build_q2_from_bf16(wv, q2w, stream);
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
    if (!st->borrowed_tables && st->d_q2_codes) cudaFree(st->d_q2_codes);
    if (!st->borrowed_tables && st->d_q2_meta)  cudaFree(st->d_q2_meta);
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
