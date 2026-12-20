#pragma once
/*
 * Qwen4-35B-A3B Exact 2-Stage Greedy Q2 LM-Head Wrapper for NVIDIA GB10 (sm_121a).
 *
 * Wraps sparkles::sm121::lm_head_q2 (src/core/lm_head_q2.cuh) with:
 *   - One-time on-GPU Q2 screening table construction from FP8_ROW or BF16 lm_head (~191 MB for V=248320, H=2048).
 *   - Zero-allocation, 100% CUDA-Graph-capture-safe greedy launchers for FP32 (eng->d_mixed), BF16, and FP16 inputs.
 *   - Strict bypass gate (qwen4_lm_head_q2_can_use) guaranteeing 0.0000 NLL / fidelity regression whenever
 *     temperature > 0, logprobs, echo, full logits, penalties, logit bias, grammar masks, or shortlist vocab apply.
 *   - Zero-host-sync device-side exact fallback (for any Q2 overflow/ambiguity/non-finite flag) + FP32 tie-break
 *     rescoring (for razor-thin top1-top2 margins), guaranteeing 100.000% exact argmax inside captured CUDA Graphs.
 *
 * NOTE: src/core/lm_head_q2.cuh is intentionally included ONLY in kernels_lm_head_q2.cu (never in this header)
 *       so its non-template __global__ kernels have a single TU definition across the entire binary.
 */

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <stddef.h>
#include <cstdlib>

/* Fallback status bitmask (mirrors sparkles::sm121::lm_head_q2::kFlag*). */
static constexpr uint32_t QWEN4_Q2_FLAG_NONE              = 0u;
static constexpr uint32_t QWEN4_Q2_FLAG_OVERFLOW_TOTAL    = 1u << 0;
static constexpr uint32_t QWEN4_Q2_FLAG_OVERFLOW_PRIMARY  = 1u << 1;
static constexpr uint32_t QWEN4_Q2_FLAG_AMBIGUOUS_MARGIN  = 1u << 2;
static constexpr uint32_t QWEN4_Q2_FLAG_NONFINITE_EMPTY   = 1u << 3;

struct Qwen4LmHeadQ2 {
    /* Owned packed Q2 screening table (warp-coalesced 16-row tiles; ~190.71 MB for V=248320, H=2048) */
    uint32_t*      d_q2_codes         = nullptr;
    __half2*       d_q2_meta          = nullptr;

    /* Owned contiguous workspace buffer bound to Q2ScreenWorkspace (~16.36 MB for max_T=16, K=2048) */
    void*          d_ws_buf           = nullptr;
    size_t         ws_bytes           = 0;

    /* Owned contiguous auxiliary device scratch (~67 KiB) */
    void*          d_aux_buf          = nullptr;
    size_t         aux_bytes          = 0;
    __nv_bfloat16* d_x_bf16           = nullptr; /* [max_T, H] FP32->BF16 staging for eng->d_mixed */
    int32_t*       d_top1_id          = nullptr; /* [max_T] internal default token_id buffer */
    float*         d_stage2_top1      = nullptr; /* [max_T] immutable Stage-2 top-1 logit (read by fallback) */
    float*         d_stage2_top2      = nullptr; /* [max_T] immutable Stage-2 top-2 logit (read by fallback) */
    uint32_t*      d_cand_count       = nullptr; /* [max_T] Stage-1 compacted candidate count */
    uint32_t*      d_overflow_flag    = nullptr; /* [max_T] Stage-1 overflow bitmask */
    uint32_t*      d_fallback_flags   = nullptr; /* [max_T] Stage-2 fallback bitmask */
    uint64_t*      d_fb_best_packed   = nullptr; /* [max_T] 64-bit packed (ordered_logit, ~row_id) */
    uint32_t*      d_fb_done_ctas     = nullptr; /* [max_T] CTA arrival counter (auto-reset by last CTA) */
    uint64_t*      d_fallback_count   = nullptr; /* [1] cumulative full-vocab fallback rows resolved on GPU */
    uint64_t*      d_tie_rescore_cnt  = nullptr; /* [1] cumulative FP32 tie-break rows resolved on GPU */

    /* Cached non-owning exact target weight descriptor (points into Qwen4Engine::lm_head) */
    const void*    w_data             = nullptr; /* uint8_t* (FP8_ROW) or __nv_bfloat16* (BF16) */
    const float*   w_row_scales       = nullptr; /* FP32 [V] for FP8_ROW, nullptr for BF16 */
    float          w_global_scale     = 1.0f;
    bool           is_fp8_row         = false;

    /* Geometry and screening parameters */
    uint32_t       V                  = 0u;
    uint32_t       H                  = 0u;
    uint32_t       max_T              = 16u;
    uint32_t       max_candidates     = 2048u;
    float          margin_lo          = 3.5f;
    float          margin_hi          = 7.5f;
    float          ambiguity_guard    = 1.0f;
    float          f32_tie_guard      = 0.15f;   /* FP32 candidate re-score when (top1 - top2) < f32_tie_guard */
    float          output_multiplier  = 1.0f;
    float          softcap            = 0.0f;

    /* Memory accounting & readiness */
    uint64_t       allocated_bytes    = 0ull;
    bool           initialized        = false;
    bool           borrowed_tables    = false; // owner outlives this peer
};

struct Qwen4LmHeadQ2Stats {
    uint64_t fallback_rows    = 0ull;
    uint64_t tie_rescore_rows = 0ull;
};

/* Cached runtime env toggle: SPARKLES_LM_HEAD_Q2 (default: 1/enabled; set =0 for instant A/B opt-out). */
inline bool qwen4_lm_head_q2_enabled() {
    static const bool enabled = []() -> bool {
        const char* v = std::getenv("SPARKLES_LM_HEAD_Q2");
        if (!v || !*v) return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        if (v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') return false;
        if ((v[0] == 'o' || v[0] == 'O') && (v[1] == 'f' || v[1] == 'F')) return false;
        return true;
    }();
    return enabled;
}

/* One-time on-GPU Q2 table build + workspace allocation from FP8_ROW lm_head [V, H] + FP32 row scales [V]. */
bool qwen4_lm_head_q2_init_fp8(
    Qwen4LmHeadQ2* st,
    const uint8_t* d_w_fp8,
    const float*   d_row_scales,
    uint32_t       V,
    uint32_t       H,
    float          global_scale   = 1.0f,
    uint32_t       max_T          = 16u,
    uint32_t       max_candidates = 2048u,
    cudaStream_t   stream         = nullptr,
    const Qwen4LmHeadQ2* owner    = nullptr);

/* One-time on-GPU Q2 table build + workspace allocation from BF16 lm_head [V, H]. */
bool qwen4_lm_head_q2_init_bf16(
    Qwen4LmHeadQ2*       st,
    const __nv_bfloat16* d_w_bf16,
    uint32_t             V,
    uint32_t             H,
    uint32_t             max_T          = 16u,
    uint32_t             max_candidates = 2048u,
    cudaStream_t         stream         = nullptr);

/* Free all owned device allocations and reset *st cleanly (idempotent). */
void qwen4_lm_head_q2_free(Qwen4LmHeadQ2* st);

/* Strict bypass gate wrapping sparkles::sm121::lm_head_q2::can_use_q2_greedy_screen(...).
 * Returns true ONLY when Q2 is enabled, initialized, T in [1..max_T], full vocab, and strictly greedy
 * with zero penalties, zero logit bias, zero grammar masks, no logprobs, no echo, and no full-logits request. */
bool qwen4_lm_head_q2_can_use(
    const Qwen4LmHeadQ2* st,
    uint32_t             T,
    float                temperature        = 0.0f,
    bool                 need_logprobs      = false,
    bool                 echo               = false,
    bool                 need_full_logits   = false,
    float                presence_penalty   = 0.0f,
    float                repetition_penalty = 1.0f,
    bool                 has_logit_bias     = false,
    bool                 has_grammar_mask   = false,
    uint32_t             V_limit            = 0u);

/* CUDA-Graph-capture-safe greedy launcher for Qwen4 FP32 hidden state (eng->d_mixed, [T, H]).
 * Converts FP32 -> BF16 into internal staging, runs 2-stage Q2 screening + exact rescore, and resolves any
 * flagged row (full-vocab exact FP32 fallback) or razor-thin tie (exact FP32 candidate rescore) on-device
 * with ZERO host sync. Guaranteed 100.000% exact argmax in d_out_tokens[0..T-1]. */
bool qwen4_lm_head_q2_launch_f32(
    const Qwen4LmHeadQ2* st,
    const float*         d_h_f32,
    uint32_t             T,
    int32_t*             d_out_tokens,
    cudaStream_t         stream,
    uint32_t*            d_out_flags         = nullptr,
    float*               d_out_top1_logit    = nullptr,
    bool                 run_device_fallback = true);

/* CUDA-Graph-capture-safe greedy launcher for BF16 hidden state ([T, H]).
 * Zero conversion overhead; resolves any flagged row on-device with exact full-vocab BF16-act dot product. */
bool qwen4_lm_head_q2_launch_bf16(
    const Qwen4LmHeadQ2* st,
    const __nv_bfloat16* d_h_bf16,
    uint32_t             T,
    int32_t*             d_out_tokens,
    cudaStream_t         stream,
    uint32_t*            d_out_flags         = nullptr,
    float*               d_out_top1_logit    = nullptr,
    bool                 run_device_fallback = true);

/* CUDA-Graph-capture-safe greedy launcher for FP16 hidden state ([T, H]).
 * Zero conversion overhead; resolves any flagged row on-device with exact full-vocab FP16-act dot product. */
bool qwen4_lm_head_q2_launch_fp16(
    const Qwen4LmHeadQ2* st,
    const __half*        d_h_fp16,
    uint32_t             T,
    int32_t*             d_out_tokens,
    cudaStream_t         stream,
    uint32_t*            d_out_flags         = nullptr,
    float*               d_out_top1_logit    = nullptr,
    bool                 run_device_fallback = true);

/* Read / reset on-GPU diagnostic counters (host syncs stream before returning stats). */
bool qwen4_lm_head_q2_read_stats(const Qwen4LmHeadQ2* st, Qwen4LmHeadQ2Stats* out, cudaStream_t stream = nullptr);
bool qwen4_lm_head_q2_reset_stats(const Qwen4LmHeadQ2* st, cudaStream_t stream = nullptr);
