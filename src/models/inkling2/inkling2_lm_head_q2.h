#pragma once
/*
 * Inkling-2-Mini Exact 2-Stage Greedy Target lm_head (Q2 Screening + Exact Target Rescore)
 * built on src/core/lm_head_q2.cuh with SM121 INT8 blk-128 support and zero-sync
 * CUDA-Graph-safe GPU conditional exact fallback.
 */

#include "inkling2_config.h"
#include "inkling2_dense_quant.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

namespace sparkles {
namespace ink2 {

enum Ink2Q2WeightMode : uint8_t {
    INK2_Q2_MODE_NONE = 0u,
    INK2_Q2_MODE_BF16 = 1u,
    INK2_Q2_MODE_FP8  = 2u,
    INK2_Q2_MODE_INT8 = 3u
};

/* Default Q2 greedy routing cutoff & candidate buffer capacity for V=200058, H=2304.
 * GB10 L2-cold microbench: Q2 beats online-argmax by 2.03x..5.24x across T=1..32 on BF16/FP8/INT8. */
static constexpr uint32_t INK2_Q2_DEFAULT_MAX_T          = 32u;
static constexpr uint32_t INK2_Q2_DEFAULT_MAX_CANDIDATES = 2048u;
static constexpr uint32_t INK2_Q2_FALLBACK_PARTS         = 48u;

struct Ink2Q2LmHead {
    bool                enabled          = false;
    Ink2Q2WeightMode    mode             = INK2_Q2_MODE_NONE;
    uint32_t            V                = 0u;
    uint32_t            H                = 0u;
    uint32_t            max_T            = 0u;
    uint32_t            max_candidates   = 0u;

    /* Owned packed block-32 Q2 screening table (~173 MiB for V=200058, H=2304) */
    uint32_t*           d_codes          = nullptr;
    void*               d_meta           = nullptr; /* __half2* */

    /* Owned CUDA-Graph-safe workspace (~13.5 MiB for max_T=16, ~27 MiB for max_T=32) */
    void*               d_workspace      = nullptr;
    size_t              workspace_bytes  = 0u;

    /* Owned GPU conditional-fallback partials [max_T, 48] + cumulative fallback counter */
    float*              d_fb_part_val    = nullptr;
    int32_t*            d_fb_part_idx    = nullptr;
    unsigned long long* d_fallback_count = nullptr;

    /* Borrowed exact target unembed pointers (owned by Inkling2Engine) */
    const __nv_bfloat16* w_bf16          = nullptr;
    const uint8_t*       w_fp8_data      = nullptr;
    const float*         w_fp8_scale     = nullptr;
    const int8_t*        w_int8_data     = nullptr;
    const float*         w_int8_scale    = nullptr;

    /* Stage-1/2 screening windows (defaults match src/core/lm_head_q2.cuh) */
    float               margin_lo        = 3.5f;
    float               margin_hi        = 7.5f;
    float               ambiguity_guard  = 1.0f;
    float               logit_softcap    = 0.0f;

    /* Total device memory owned by this struct (bytes) */
    size_t              vram_bytes       = 0u;
};

/* Returns true unless SPARKLES_DISABLE_Q2_LM_HEAD is set to a truthy non-zero value. */
bool ink2_q2_lm_head_env_enabled();

/* Strict bypass gate delegating directly to sparkles::sm121::lm_head_q2::can_use_q2_greedy_screen. */
bool ink2_q2_can_use_greedy_screen(float temperature,
                                   bool need_logprobs,
                                   bool echo,
                                   bool has_logit_bias = false,
                                   bool has_penalties = false);

/* Initialize Q2 screening table & workspace from borrowed exact target unembed weights. */
bool ink2_q2_lm_head_init_bf16(Ink2Q2LmHead* q2,
                               const __nv_bfloat16* d_unembed,
                               uint32_t V, uint32_t H,
                               uint32_t max_T, uint32_t max_candidates,
                               cudaStream_t stream);

bool ink2_q2_lm_head_init_fp8(Ink2Q2LmHead* q2,
                              const uint8_t* d_data,
                              const float* d_row_scales,
                              uint32_t V, uint32_t H,
                              uint32_t max_T, uint32_t max_candidates,
                              cudaStream_t stream);

bool ink2_q2_lm_head_init_int8(Ink2Q2LmHead* q2,
                               const int8_t* d_data,
                               const float* d_blk128_scales,
                               uint32_t V, uint32_t H,
                               uint32_t max_T, uint32_t max_candidates,
                               cudaStream_t stream);

void ink2_q2_lm_head_free(Ink2Q2LmHead* q2);

/* CUDA-Graph-capture-safe 2-stage Q2 greedy argmax + conditional GPU exact fallback.
 * Guarantees 100% exact argmax in d_tok_out[0..M-1] with zero host syncs. */
bool ink2_q2_lm_head_argmax(const Ink2Q2LmHead* q2,
                            const __nv_bfloat16* d_x,
                            int32_t* d_tok_out,
                            uint32_t M,
                            cudaStream_t stream,
                            float* d_top1_logit_out = nullptr,
                            uint32_t* d_fallback_flags_out = nullptr);

/* Read cumulative GPU exact-fallback count (safe for /health telemetry). */
uint64_t ink2_q2_lm_head_fallback_count(const Ink2Q2LmHead* q2);

} /* namespace ink2 */
} /* namespace sparkles */
