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
    bool           use_b64            = false;   /* Sprint 31C: Block-64 Q2 meta (-31.8 MiB) + FP16 approx_logits */
};

struct Qwen4LmHeadQ2Stats {
    uint64_t fallback_rows    = 0ull;
    uint64_t tie_rescore_rows = 0ull;
};

/* Cached runtime env toggle: SPARKLES_LM_HEAD_Q2_B64 (default: 1/enabled; set =0 for legacy Block-32 A/B). */
inline bool qwen4_lm_head_q2_b64_enabled() {
    static const bool enabled = []() -> bool {
        const char* v = std::getenv("SPARKLES_LM_HEAD_Q2_B64");
        if (!v || !*v) return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        if (v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') return false;
        if ((v[0] == 'o' || v[0] == 'O') && (v[1] == 'f' || v[1] == 'F')) return false;
        return true;
    }();
    return enabled;
}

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
    cudaStream_t   stream         = nullptr);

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

/* ============================================================================
 * Optional L2-Resident PCA-32 Exact-Certificate Greedy LM-Head ("LMPCA321", v1)
 *
 * Opt-in via SPARKLES_LM_HEAD_PCA32=1 + sidecar .bin (tools/pack_lm_pca32.py).
 * Keeps C [V, 32] FP16 (15.16 MiB) + R [V] FP32 (0.95 MiB) resident inside GB10's
 * 24 MiB L2 cache, proves a 100% mathematically exact Cauchy-Schwarz upper bound
 * against exact-evaluated seed candidates, and rescores all survivors directly in
 * FP32 with zero-host-sync exact full-vocab fallback on overflow/non-finite.
 * Zero impact on Qwen4LmHeadQ2 when absent or disabled.
 * ============================================================================ */

#define QWEN4_LMPCA32_MAGIC       "LMPCA321"
#define QWEN4_LMPCA32_VERSION     1u
#define QWEN4_LMPCA32_HEADER_SIZE 256u
#define QWEN4_LMPCA32_ALIGN       4096u
#define QWEN4_LMPCA32_FLAG_HAS_MU (1u << 0)

struct __attribute__((packed)) Qwen4LmHeadPca32Header {
    char     magic[8];          /*   0: "LMPCA321" */
    uint32_t version;           /*   8: 1 */
    uint32_t header_size;       /*  12: 256 */
    uint32_t vocab_size;        /*  16: V */
    uint32_t hidden_size;       /*  20: H */
    uint32_t pca_dim;           /*  24: 32 */
    uint32_t flags;             /*  28: QWEN4_LMPCA32_FLAG_* */
    uint64_t data_offset;       /*  32: 4096 */
    uint64_t u_offset;          /*  40: float32 [H, 32] */
    uint64_t u_length;          /*  48 */
    uint64_t c_offset;          /*  56: float16 [V, 32] row-major */
    uint64_t c_length;          /*  64 */
    uint64_t r_offset;          /*  72: float32 [V] conservative residual L2 norm */
    uint64_t r_length;          /*  80 */
    uint64_t mu_offset;         /*  88: float32 [H] optional mean vector */
    uint64_t mu_length;         /*  96 */
    uint64_t file_size;         /* 104: exact total file size */
    float    max_dc_norm;       /* 112: max_i ||c_i_f32 - float32(c_i_f16)||_2 */
    float    u_orth_err;        /* 116: ||U^T U - I||_F */
    float    max_w_norm;        /* 120: max_i ||w_i - mu||_2 */
    float    energy_captured;   /* 124: ||C||_F^2 / ||W - mu||_F^2 */
    uint32_t header_crc32;      /* 128: IEEE CRC32 over bytes [0..127] */
    uint8_t  reserved[124];     /* 132..255 */
};

static_assert(sizeof(Qwen4LmHeadPca32Header) == 256, "Qwen4LmHeadPca32Header must be 256 bytes");

struct Qwen4LmHeadPca32 {
    /* Owned L2-resident sidecar weights (~16.36 MiB total for V=248320, H=2048) */
    float*    d_U                   = nullptr; /* [H, 32] FP32 orthonormal columns */
    __half*   d_C                   = nullptr; /* [V, 32] FP16 row-major projected coords */
    float*    d_R                   = nullptr; /* [V]     FP32 conservative residual L2 norm */
    float*    d_mu                  = nullptr; /* [H]     FP32 optional mean vector (nullable) */

    /* Owned contiguous device workspace (CUDA-Graph-capture-safe, zero step allocs) */
    void*     d_ws_buf              = nullptr;
    size_t    ws_bytes              = 0;
    float*    d_xp                  = nullptr; /* [max_T, 32] */
    float*    d_x_res_norm          = nullptr; /* [max_T] */
    float*    d_mu_dot_x            = nullptr; /* [max_T] */
    float*    d_token_eps           = nullptr; /* [max_T] */
    float*    d_ub                  = nullptr; /* [max_T, V] upper bounds */
    uint64_t* d_seed_dot            = nullptr; /* [max_T, 8] 8-bucket argmax(dot_p) seeds */
    uint64_t* d_seed_ub             = nullptr; /* [max_T, 4] 4-bucket argmax(ub) seeds */
    uint32_t* d_max_lb_u32          = nullptr; /* [max_T] global max lower bound */
    float*    d_tau                 = nullptr; /* [max_T] exact pruning threshold */
    uint64_t* d_seed_best_packed    = nullptr; /* [max_T] exact best seed (ordered_logit, ~id) */
    int32_t*  d_cand_ids            = nullptr; /* [max_T, max_candidates] survivor row IDs */
    uint32_t* d_cand_count          = nullptr; /* [max_T] survivor count */
    uint32_t* d_fallback_flags      = nullptr; /* [max_T] fallback status bitmask */
    int32_t*  d_top1_id             = nullptr; /* [max_T] default internal token_id dst */
    float*    d_top1_logit          = nullptr; /* [max_T] immutable stage-2 top-1 logit */
    uint64_t* d_rescore_best_packed = nullptr; /* [max_T] stage-3 packed best */
    uint32_t* d_rescore_done_ctas   = nullptr; /* [max_T] stage-3 CTA arrival counter */
    uint64_t* d_fb_best_packed      = nullptr; /* [max_T] exact fallback packed best */
    uint32_t* d_fb_done_ctas        = nullptr; /* [max_T] exact fallback CTA arrival counter */
    uint64_t* d_total_rows          = nullptr; /* [1] cumulative greedy rows processed */
    uint64_t* d_total_survivors     = nullptr; /* [1] cumulative survivor rows rescored */
    uint64_t* d_fallback_count      = nullptr; /* [1] cumulative full-vocab fallback rows */

    /* Cached non-owning exact target weight descriptor */
    const void*  w_data             = nullptr;
    const float* w_row_scales       = nullptr;
    float        w_global_scale     = 1.0f;
    bool         is_fp8_row         = false;

    /* Certificate parameters loaded from LMPCA321 header */
    float    max_dc_norm            = 0.0f;
    float    u_orth_err             = 0.0f;
    float    max_w_norm             = 0.0f;
    float    energy_captured        = 0.0f;
    float    eps_xp_coef            = 0.0f;    /* max_dc_norm * 1.05 + 1e-5 + u_orth_err * max_w_norm */
    bool     has_mu                 = false;

    /* Geometry & runtime config */
    uint32_t V                      = 0u;
    uint32_t H                      = 0u;
    uint32_t pca_dim                = 32u;
    uint32_t max_T                  = 32u;
    uint32_t max_candidates         = 4096u;
    float    output_multiplier      = 1.0f;
    float    softcap                = 0.0f;
    uint64_t allocated_bytes        = 0ull;
    bool     initialized            = false;
};

struct Qwen4LmHeadPca32Stats {
    uint64_t total_rows      = 0ull;
    uint64_t total_survivors = 0ull;
    uint64_t fallback_rows   = 0ull;
};

/* Cached opt-in runtime env toggle: SPARKLES_LM_HEAD_PCA32 (default: 0/off; set =1 to enable). */
inline bool qwen4_lm_head_pca32_enabled() {
    static const bool enabled = []() -> bool {
        const char* v = std::getenv("SPARKLES_LM_HEAD_PCA32");
        if (!v || !*v) return false;
        if (v[0] == '1' && v[1] == '\0') return true;
        if (v[0] == 't' || v[0] == 'T' || v[0] == 'y' || v[0] == 'Y') return true;
        if ((v[0] == 'o' || v[0] == 'O') && (v[1] == 'n' || v[1] == 'N')) return true;
        return false;
    }();
    return enabled;
}

/* Load LMPCA321 sidecar file, validate CRC32 & geometry, upload to GPU, and bind FP8_ROW exact weights. */
bool qwen4_lm_head_pca32_init_fp8(
    Qwen4LmHeadPca32* st,
    const char*       sidecar_path,
    const uint8_t*    d_w_fp8,
    const float*      d_row_scales,
    uint32_t          V,
    uint32_t          H,
    float             global_scale   = 1.0f,
    uint32_t          max_T          = 32u,
    uint32_t          max_candidates = 4096u,
    cudaStream_t      stream         = nullptr);

/* Load LMPCA321 sidecar file, validate CRC32 & geometry, upload to GPU, and bind BF16 exact weights. */
bool qwen4_lm_head_pca32_init_bf16(
    Qwen4LmHeadPca32*    st,
    const char*          sidecar_path,
    const __nv_bfloat16* d_w_bf16,
    uint32_t             V,
    uint32_t             H,
    uint32_t             max_T          = 32u,
    uint32_t             max_candidates = 4096u,
    cudaStream_t         stream         = nullptr);

/* Free all owned device allocations and reset *st cleanly (idempotent). */
void qwen4_lm_head_pca32_free(Qwen4LmHeadPca32* st);

/* Strict bypass gate (identical Fidelity contract to qwen4_lm_head_q2_can_use, plus opt-in check
 * unless bypass_env_check == true for standalone tests/benchmarks). */
bool qwen4_lm_head_pca32_can_use(
    const Qwen4LmHeadPca32* st,
    uint32_t                T,
    float                   temperature        = 0.0f,
    bool                    need_logprobs      = false,
    bool                    echo               = false,
    bool                    need_full_logits   = false,
    float                   presence_penalty   = 0.0f,
    float                   repetition_penalty = 1.0f,
    bool                    has_logit_bias     = false,
    bool                    has_grammar_mask   = false,
    uint32_t                V_limit            = 0u,
    bool                    bypass_env_check   = false);

/* CUDA-Graph-capture-safe L2-resident PCA-32 exact-certificate greedy launchers (FP32 / BF16 / FP16). */
bool qwen4_lm_head_pca32_launch_f32(
    const Qwen4LmHeadPca32* st,
    const float*            d_h_f32,
    uint32_t                T,
    int32_t*                d_out_tokens,
    cudaStream_t            stream,
    uint32_t*               d_out_flags         = nullptr,
    float*                  d_out_top1_logit    = nullptr,
    bool                    run_device_fallback = true);

bool qwen4_lm_head_pca32_launch_bf16(
    const Qwen4LmHeadPca32* st,
    const __nv_bfloat16*    d_h_bf16,
    uint32_t                T,
    int32_t*                d_out_tokens,
    cudaStream_t            stream,
    uint32_t*               d_out_flags         = nullptr,
    float*                  d_out_top1_logit    = nullptr,
    bool                    run_device_fallback = true);

bool qwen4_lm_head_pca32_launch_fp16(
    const Qwen4LmHeadPca32* st,
    const __half*           d_h_fp16,
    uint32_t                T,
    int32_t*                d_out_tokens,
    cudaStream_t            stream,
    uint32_t*               d_out_flags         = nullptr,
    float*                  d_out_top1_logit    = nullptr,
    bool                    run_device_fallback = true);

bool qwen4_lm_head_pca32_read_stats(const Qwen4LmHeadPca32* st, Qwen4LmHeadPca32Stats* out, cudaStream_t stream = nullptr);
bool qwen4_lm_head_pca32_reset_stats(const Qwen4LmHeadPca32* st, cudaStream_t stream = nullptr);

/* ============================================================================
 * Certified Exact Block-64 Affine Q4 (AffQ4-b64) Sampled LM-Head (T > 0)
 *
 * Wraps sparkles::sm121::lm_head_exact_stoch (src/core/lm_head_pca32.cuh):
 *   - Built directly on GPU at model load from live FP8_ROW or BF16 lm_head (~274 MiB table,
 *     < 0.05s build time, zero disk sidecar).
 *   - 100% mathematically lossless (0.000000 KL) for ALL THREE stochastic modes:
 *       (a) min_p > 0 (top_k != 1; general sampled decode),
 *       (b) min_p == 0 && top_k in [1..64] (Qwen4 standard top_k=20..64, any top_p), AND
 *       (c) min_p == 0 && top_k == 0 && 0 < top_p < 1 (top_p-only Cauchy-Schwarz pruned-mass cert).
 *   - 100% CUDA-Graph-capture-safe with zero-host-sync exact full-vocab device fallback
 *     whenever survivors overflow, top_p certificate fails, or any non-finite/sanity check triggers.
 *   - Outputs exact FP32 logits for every certified survivor and -INFINITY for pruned rows,
 *     directly compatible with kernels_sampler.cu & launch_dflash2_verify_sampled.
 * ============================================================================ */

static constexpr uint32_t QWEN4_AFFQ4_MAX_T    = 32u;
static constexpr uint32_t QWEN4_AFFQ4_MAX_TOPK = 64u;

/* AffQ4 fallback status bitmask (mirrors sparkles::sm121::lm_head_exact_stoch::kFlag*). */
static constexpr uint32_t QWEN4_AFFQ4_FLAG_NONE             = 0u;
static constexpr uint32_t QWEN4_AFFQ4_FLAG_OVERFLOW         = 1u << 0;
static constexpr uint32_t QWEN4_AFFQ4_FLAG_NONFINITE_EMPTY  = 1u << 1;
static constexpr uint32_t QWEN4_AFFQ4_FLAG_INVALID_PARAMS   = 1u << 2;
static constexpr uint32_t QWEN4_AFFQ4_FLAG_SAMPLER_OVERFLOW = 1u << 3;
static constexpr uint32_t QWEN4_AFFQ4_FLAG_TOPP_CERT_FAIL   = 1u << 4;

/* Layout-identical to sparkles::sm121::lm_head_exact_stoch::StochSampleParams. */
struct alignas(16) Qwen4AffQ4RowParams {
    float    temperature = 1.0f;
    float    top_p       = 1.0f;
    float    min_p       = 0.0f;
    uint32_t top_k       = 0u;
    uint64_t seed        = 0ull;
    uint64_t counter     = 0ull;
};

struct Qwen4LmHeadAffQ4 {
    /* Owned AffQ4-b64 screening table (~273.8 MiB for V=248320, H=2048) */
    uint32_t* d_q4_codes        = nullptr;
    __half2*  d_q4_meta         = nullptr;
    float*    d_q4_row_err_l2   = nullptr;
    float*    d_q4_max_w_l2     = nullptr;

    /* Owned contiguous workspace bound to ExactStochWorkspace (~32.5 MiB for max_T=32, K=8192) */
    void*     d_ws_buf          = nullptr;
    size_t    ws_bytes          = 0;

    /* Owned contiguous auxiliary device scratch (uniform params + flags + telemetry) */
    void*                d_aux_buf         = nullptr;
    size_t               aux_bytes         = 0;
    Qwen4AffQ4RowParams* d_row_params      = nullptr; /* [max_T] internal scratch for uniform launch */
    uint32_t*            d_fallback_flags  = nullptr; /* [max_T] */
    uint32_t*            d_cand_count      = nullptr; /* [max_T] */
    uint64_t*            d_total_rows      = nullptr; /* [1] */
    uint64_t*            d_total_survivors = nullptr; /* [1] */
    uint64_t*            d_fallback_rows   = nullptr; /* [1] */

    /* Cached non-owning exact target weight descriptor */
    const void*  w_data            = nullptr;
    const float* w_row_scales      = nullptr;
    float        w_global_scale    = 1.0f;
    bool         is_fp8_row        = false;

    /* Geometry & runtime config */
    uint32_t V                 = 0u;
    uint32_t H                 = 0u;
    uint32_t max_T             = QWEN4_AFFQ4_MAX_T;
    uint32_t max_candidates    = 16384u;
    float    output_multiplier = 1.0f;
    uint64_t table_bytes       = 0ull;
    uint64_t allocated_bytes   = 0ull;
    bool     initialized       = false;
};

struct Qwen4LmHeadAffQ4Stats {
    uint64_t total_rows      = 0ull;
    uint64_t total_survivors = 0ull;
    uint64_t fallback_rows   = 0ull;
};

/* Cached runtime env toggle: SPARKLES_LM_HEAD_AFFQ4 (default: 1/enabled; set =0 for instant A/B opt-out). */
inline bool qwen4_lm_head_affq4_enabled() {
    static const bool enabled = []() -> bool {
        const char* v = std::getenv("SPARKLES_LM_HEAD_AFFQ4");
        if (!v || !*v) return true;
        if (v[0] == '0' && v[1] == '\0') return false;
        if (v[0] == 'f' || v[0] == 'F' || v[0] == 'n' || v[0] == 'N') return false;
        if ((v[0] == 'o' || v[0] == 'O') && (v[1] == 'f' || v[1] == 'F')) return false;
        return true;
    }();
    return enabled;
}

/* One-time on-GPU AffQ4-b64 table build + workspace allocation from live FP8_ROW lm_head [V, H]. */
bool qwen4_lm_head_affq4_init_fp8(
    Qwen4LmHeadAffQ4* st,
    const uint8_t*    d_w_fp8,
    const float*      d_row_scales,
    uint32_t          V,
    uint32_t          H,
    float             global_scale   = 1.0f,
    uint32_t          max_T          = QWEN4_AFFQ4_MAX_T,
    uint32_t          max_candidates = 16384u,
    cudaStream_t      stream         = nullptr);

/* One-time on-GPU AffQ4-b64 table build + workspace allocation from live BF16 lm_head [V, H]. */
bool qwen4_lm_head_affq4_init_bf16(
    Qwen4LmHeadAffQ4*    st,
    const __nv_bfloat16* d_w_bf16,
    uint32_t             V,
    uint32_t             H,
    uint32_t             max_T          = QWEN4_AFFQ4_MAX_T,
    uint32_t             max_candidates = 16384u,
    cudaStream_t         stream         = nullptr);

/* Free all owned device allocations and reset *st cleanly (idempotent). */
void qwen4_lm_head_affq4_free(Qwen4LmHeadAffQ4* st);

/* Safe eligibility gate: T in [1..min(max_T, QWEN4_AFFQ4_MAX_T)], temp > 0, no echo/logprobs/grammar/bias/penalties,
 * and (min_p > 0 [top_k != 1] || (min_p == 0 && top_k in [1..64]) || (min_p == 0 && top_k == 0 && 0 < top_p < 1)). */
bool qwen4_lm_head_affq4_can_use(
    const Qwen4LmHeadAffQ4* st,
    uint32_t                T,
    float                   temperature,
    float                   min_p,
    uint32_t                top_k,
    bool                    need_logprobs      = false,
    bool                    echo               = false,
    float                   presence_penalty   = 0.0f,
    float                   repetition_penalty = 1.0f,
    bool                    has_logit_bias     = false,
    bool                    has_grammar_mask   = false,
    uint32_t                V_limit            = 0u,
    bool                    bypass_env_check   = false,
    float                   top_p              = 1.0f);

/* CUDA-Graph-capture-safe sampled LM-head launcher (FP32 hidden state [T, H], per-row device params).
 * Writes exact FP32 logits for every certified survivor and -INFINITY for pruned rows (with automatic
 * zero-host-sync exact full-vocab fallback on any flagged row). */
bool qwen4_lm_head_affq4_launch(
    const Qwen4LmHeadAffQ4*    st,
    const float*               d_h_f32,
    const Qwen4AffQ4RowParams* d_params,
    uint32_t                   T,
    float*                     d_logits_out,
    cudaStream_t               stream,
    uint32_t*                  d_out_flags         = nullptr,
    bool                       run_device_fallback = true);

/* Convenience CUDA-Graph-safe uniform-parameter launcher (writes uniform params on GPU, zero host sync). */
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
    uint32_t*               d_out_flags         = nullptr,
    bool                    run_device_fallback = true);

bool qwen4_lm_head_affq4_read_stats(const Qwen4LmHeadAffQ4* st, Qwen4LmHeadAffQ4Stats* out, cudaStream_t stream = nullptr);
bool qwen4_lm_head_affq4_reset_stats(const Qwen4LmHeadAffQ4* st, cudaStream_t stream = nullptr);
