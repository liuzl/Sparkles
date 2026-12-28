/*
 * Forward Execution Runtime for Mistral 5 (Nano & Flash — NemotronShortcut).
 *
 * Executes Wide Residual R=3, 3-Householder GDP, NoPE MQA + SDSA Top-K,
 * Shortcut Latent MoE, Dense MLP, Multimodal Vision Scatter (Wave 3),
 * and Transactional MTP Speculative Verification (Wave 2).
 */

#include "m5_common.cuh"
#include "m5_engine_internal.h"
#include "core/lm_head_q2.cuh"
#include "core/lm_head_pca32.cuh"
#include "core/steering_svec.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace sparkles::m5;

struct M5LmHeadQ2State {
    bool                                           ready          = false;
    uint32_t                                       max_T          = 0u;
    uint32_t                                       max_candidates = 1024u;
    sparkles::sm121::lm_head_q2::Q2ScreenWeights   weights{};
    sparkles::sm121::lm_head_q2::Q2ScreenWorkspace ws{};
    sparkles::sm121::lm_head_q2::Q2ScreenParams    params{};
    double                                         build_ms       = 0.0;

    /* Device buffers (tracked in eng->gpu_allocs) */
    int32_t*          d_tokens    = nullptr; /* [max_T] */
    uint32_t*         d_fallback  = nullptr; /* [max_T] */
    M5SamplingParams* d_greedy_sp = nullptr; /* [1] exact greedy params for fallback rescore */

    /* Pinned host buffers (freed in m5_engine_destroy_lm_head_q2) */
    int32_t*          h_tokens    = nullptr; /* [max_T] */
    uint32_t*         h_fallback  = nullptr; /* [max_T] */

    /* Wave 19D: Certified Exact T > 0 Stochastic Screening (AffQ4-b64 + Cauchy-Schwarz UB) */
    bool                                                         stoch_ready          = false;
    uint32_t                                                     stoch_max_T          = 0u;
    uint32_t                                                     stoch_max_candidates = 8192u;
    sparkles::sm121::lm_head_exact_stoch::Q4Block64Weights       stoch_weights{};
    sparkles::sm121::lm_head_exact_stoch::ExactStochWorkspace    stoch_ws{};
    double                                                       stoch_build_ms       = 0.0;
    sparkles::sm121::lm_head_exact_stoch::StochSampleParams*     d_stoch_params       = nullptr; /* [max_T] */
    sparkles::sm121::lm_head_exact_stoch::StochSampleParams*     h_stoch_params       = nullptr; /* pinned [max_T] */
    int32_t*                                                     d_stoch_tokens       = nullptr; /* [max_T] */
    uint32_t*                                                    d_stoch_fallback     = nullptr; /* [max_T] */
    uint32_t*                                                    d_stoch_fb_slot      = nullptr; /* [1] */
    M5SamplingParams*                                            d_stoch_fb_sp        = nullptr; /* [1] */
    int32_t*                                                     h_stoch_tokens       = nullptr; /* pinned [max_T] */
    uint32_t*                                                    h_stoch_fallback     = nullptr; /* pinned [max_T] */
    M5DecodeGraphSlot decode_stoch[2][M5DecodeGraphCache::MAX_GRAPH_B + 1u]{};
    M5DecodeGraphSlot verify_stoch[2][M5DecodeGraphCache::MAX_VERIFY_B + 1u][M5DecodeGraphCache::MAX_VERIFY_K + 1u]{};
    std::atomic<uint64_t> stoch_calls{0ull};
    std::atomic<uint64_t> stoch_fallbacks{0ull};

    void destroy_stoch_graphs() {
        for (int m = 0; m < 2; ++m) {
            for (uint32_t b = 0u; b <= M5DecodeGraphCache::MAX_GRAPH_B; ++b) {
                if (decode_stoch[m][b].exec)  { cudaGraphExecDestroy(decode_stoch[m][b].exec);  decode_stoch[m][b].exec  = nullptr; }
                if (decode_stoch[m][b].graph) { cudaGraphDestroy(decode_stoch[m][b].graph);     decode_stoch[m][b].graph = nullptr; }
                decode_stoch[m][b].failed = false;
            }
            for (uint32_t b = 0u; b <= M5DecodeGraphCache::MAX_VERIFY_B; ++b) {
                for (uint32_t k = 0u; k <= M5DecodeGraphCache::MAX_VERIFY_K; ++k) {
                    if (verify_stoch[m][b][k].exec)  { cudaGraphExecDestroy(verify_stoch[m][b][k].exec);  verify_stoch[m][b][k].exec  = nullptr; }
                    if (verify_stoch[m][b][k].graph) { cudaGraphDestroy(verify_stoch[m][b][k].graph);     verify_stoch[m][b][k].graph = nullptr; }
                    verify_stoch[m][b][k].failed = false;
                }
            }
        }
    }
};

namespace {

enum class M5LmHeadMode : int {
    kExactFull  = 0,
    kQ2Greedy   = 1,
    kExactStoch = 2
};

struct M5ActiveStochVerifyCtx {
    const M5Engine*         eng     = nullptr;
    const M5SamplingParams* params  = nullptr;
    uint32_t                n_slots = 0u;
};

thread_local M5ActiveStochVerifyCtx g_tl_stoch_verify{};

struct M5StochVerifyScope {
    M5ActiveStochVerifyCtx prev{};
    M5StochVerifyScope(const M5Engine* eng, const M5SamplingParams* params, uint32_t n_slots)
        : prev(g_tl_stoch_verify) {
        if (eng && params && n_slots > 0u) {
            g_tl_stoch_verify = {eng, params, n_slots};
        }
    }
    ~M5StochVerifyScope() { g_tl_stoch_verify = prev; }
};

bool stoch_screen_env_enabled() {
    auto is_disabled = [](const char* v) -> bool {
        if (!v || v[0] == '\0') return false;
        return std::strcmp(v, "0") == 0 || std::strcmp(v, "false") == 0 ||
               std::strcmp(v, "FALSE") == 0 || std::strcmp(v, "off") == 0 ||
               std::strcmp(v, "OFF") == 0;
    };
    if (is_disabled(std::getenv("SPARKLES_M5_LM_HEAD_PCA32"))) return false;
    if (is_disabled(std::getenv("SPARKLES_M5_LM_HEAD_STOCH_SCREEN"))) return false;
    return true;
}

inline bool m5_has_exact_stoch_screen(const M5Engine* eng) {
    return eng && eng->q2_lm_head && eng->q2_lm_head->stoch_ready;
}

inline sparkles::sm121::lm_head_exact_stoch::StochSampleParams to_stoch_params(const M5SamplingParams& sp) {
    sparkles::sm121::lm_head_exact_stoch::StochSampleParams out{};
    out.temperature = sp.temperature;
    out.top_p       = sp.top_p;
    out.min_p       = sp.min_p;
    out.top_k       = sp.top_k;
    out.seed        = sp.seed;
    out.counter     = sp.counter;
    return out;
}

bool enqueue_lm_head_exact_stoch_sample(M5Engine* eng,
                                        const __nv_bfloat16* d_hidden,
                                        uint32_t T,
                                        cudaStream_t st) {
    namespace sns = sparkles::sm121::lm_head_exact_stoch;
    if (!m5_has_exact_stoch_screen(eng) || !d_hidden || T == 0u || T > eng->q2_lm_head->stoch_max_T) {
        return false;
    }
    M5LmHeadQ2State* q2s = eng->q2_lm_head;
    sns::ExactStochOutput out{};
    out.token_id          = q2s->d_stoch_tokens;
    out.fallback_flags    = q2s->d_stoch_fallback;
    out.d_seen_masks      = eng->d_seen_mask;
    out.d_slot_ids        = eng->d_slot_ids;
    out.mask_words        = eng->seen_mask_words;
    out.output_multiplier = 1.0f;

    cudaError_t err = cudaErrorInvalidValue;
    const M5LinearWeight& w = eng->lm_head;
    if (w.format == M5_WEIGHT_MXFP8 && w.scale != nullptr) {
        sns::Mxfp8G32WeightView vw{};
        vw.data   = reinterpret_cast<const uint8_t*>(w.data);
        vw.scales = w.scale;
        vw.V      = w.rows;
        vw.H      = w.cols;
        err = sns::launch_lm_head_exact_stoch_sample(
            q2s->stoch_weights, vw, d_hidden, q2s->d_stoch_params, T, q2s->stoch_ws, out, st,
            /*allow_topk_no_minp=*/true);
    } else if (w.format == M5_WEIGHT_BF16) {
        sns::Bf16WeightView vw{};
        vw.data = reinterpret_cast<const __nv_bfloat16*>(w.data);
        vw.V    = w.rows;
        vw.H    = w.cols;
        err = sns::launch_lm_head_exact_stoch_sample(
            q2s->stoch_weights, vw, d_hidden, q2s->d_stoch_params, T, q2s->stoch_ws, out, st,
            /*allow_topk_no_minp=*/true);
    } else if (w.format == M5_WEIGHT_FP8_CHANNEL && w.scale_f32 != nullptr) {
        sns::Fp8RowWeightView vw{};
        vw.data         = reinterpret_cast<const uint8_t*>(w.data);
        vw.row_scales   = w.scale_f32;
        vw.V            = w.rows;
        vw.H            = w.cols;
        vw.global_scale = 1.0f;
        err = sns::launch_lm_head_exact_stoch_sample(
            q2s->stoch_weights, vw, d_hidden, q2s->d_stoch_params, T, q2s->stoch_ws, out, st,
            /*allow_topk_no_minp=*/true);
    } else if (w.format == M5_WEIGHT_FP8_TENSOR) {
        sns::Fp8RowWeightView vw{};
        vw.data         = reinterpret_cast<const uint8_t*>(w.data);
        vw.row_scales   = nullptr;
        vw.V            = w.rows;
        vw.H            = w.cols;
        vw.global_scale = w.scale2;
        err = sns::launch_lm_head_exact_stoch_sample(
            q2s->stoch_weights, vw, d_hidden, q2s->d_stoch_params, T, q2s->stoch_ws, out, st,
            /*allow_topk_no_minp=*/true);
    }
    return (err == cudaSuccess);
}

bool enqueue_lm_head_exact_stoch_logits(M5Engine* eng,
                                        const __nv_bfloat16* d_hidden,
                                        float* d_logits_out,
                                        uint32_t T,
                                        cudaStream_t st) {
    namespace sns = sparkles::sm121::lm_head_exact_stoch;
    if (!m5_has_exact_stoch_screen(eng) || !d_hidden || !d_logits_out ||
        T == 0u || T > eng->q2_lm_head->stoch_max_T) {
        return false;
    }
    M5LmHeadQ2State* q2s = eng->q2_lm_head;
    cudaError_t err = cudaErrorInvalidValue;
    const M5LinearWeight& w = eng->lm_head;
    if (w.format == M5_WEIGHT_MXFP8 && w.scale != nullptr) {
        sns::Mxfp8G32WeightView vw{};
        vw.data   = reinterpret_cast<const uint8_t*>(w.data);
        vw.scales = w.scale;
        vw.V      = w.rows;
        vw.H      = w.cols;
        err = sns::launch_lm_head_exact_stoch_logits(
            q2s->stoch_weights, vw, d_hidden, q2s->d_stoch_params, T, q2s->stoch_ws,
            d_logits_out, q2s->d_stoch_fallback, nullptr, 1.0f, st,
            /*allow_topk_no_minp=*/true);
    } else if (w.format == M5_WEIGHT_BF16) {
        sns::Bf16WeightView vw{};
        vw.data = reinterpret_cast<const __nv_bfloat16*>(w.data);
        vw.V    = w.rows;
        vw.H    = w.cols;
        err = sns::launch_lm_head_exact_stoch_logits(
            q2s->stoch_weights, vw, d_hidden, q2s->d_stoch_params, T, q2s->stoch_ws,
            d_logits_out, q2s->d_stoch_fallback, nullptr, 1.0f, st,
            /*allow_topk_no_minp=*/true);
    } else if (w.format == M5_WEIGHT_FP8_CHANNEL && w.scale_f32 != nullptr) {
        sns::Fp8RowWeightView vw{};
        vw.data         = reinterpret_cast<const uint8_t*>(w.data);
        vw.row_scales   = w.scale_f32;
        vw.V            = w.rows;
        vw.H            = w.cols;
        vw.global_scale = 1.0f;
        err = sns::launch_lm_head_exact_stoch_logits(
            q2s->stoch_weights, vw, d_hidden, q2s->d_stoch_params, T, q2s->stoch_ws,
            d_logits_out, q2s->d_stoch_fallback, nullptr, 1.0f, st,
            /*allow_topk_no_minp=*/true);
    } else if (w.format == M5_WEIGHT_FP8_TENSOR) {
        sns::Fp8RowWeightView vw{};
        vw.data         = reinterpret_cast<const uint8_t*>(w.data);
        vw.row_scales   = nullptr;
        vw.V            = w.rows;
        vw.H            = w.cols;
        vw.global_scale = w.scale2;
        err = sns::launch_lm_head_exact_stoch_logits(
            q2s->stoch_weights, vw, d_hidden, q2s->d_stoch_params, T, q2s->stoch_ws,
            d_logits_out, q2s->d_stoch_fallback, nullptr, 1.0f, st,
            /*allow_topk_no_minp=*/true);
    }
    return (err == cudaSuccess);
}

/* Single-sync D2H of exact stochastic token_ids + fallback_flags, with immediate exact full-vocab
 * lm_head + sampler rescore on any row t where fallback_flags[t] != 0 (0.000000 KL guaranteed). */
bool resolve_exact_stoch_sample_outputs(M5Engine* eng,
                                        const __nv_bfloat16* d_hidden,
                                        uint32_t T,
                                        const M5SamplingParams* h_sp,
                                        const uint32_t* slot_ids,
                                        int32_t* h_out_tokens,
                                        cudaStream_t st) {
    if (!m5_has_exact_stoch_screen(eng) || !d_hidden || !h_sp || !h_out_tokens ||
        T == 0u || T > eng->q2_lm_head->max_T) {
        return false;
    }
    M5LmHeadQ2State* q2s = eng->q2_lm_head;
    if (cudaMemcpyAsync(q2s->h_stoch_tokens,   q2s->d_stoch_tokens,   (size_t)T * sizeof(int32_t),  cudaMemcpyDeviceToHost, st) != cudaSuccess ||
        cudaMemcpyAsync(q2s->h_stoch_fallback, q2s->d_stoch_fallback, (size_t)T * sizeof(uint32_t), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess) {
        return false;
    }

    q2s->stoch_calls.fetch_add((uint64_t)T, std::memory_order_relaxed);
    const uint32_t H = eng->cfg.hidden_size;
    const uint32_t V = eng->cfg.vocab_size;

    for (uint32_t t = 0u; t < T; ++t) {
        int32_t tok = q2s->h_stoch_tokens[t];
        if (q2s->h_stoch_fallback[t] != 0u) {
            q2s->stoch_fallbacks.fetch_add(1ull, std::memory_order_relaxed);
            const __nv_bfloat16* d_row_h = d_hidden + (size_t)t * H;
            const uint32_t sid = slot_ids ? slot_ids[t] : t;
            if (cudaMemcpyAsync(q2s->d_stoch_fb_sp,   &h_sp[t], sizeof(M5SamplingParams), cudaMemcpyHostToDevice, st) != cudaSuccess ||
                cudaMemcpyAsync(q2s->d_stoch_fb_slot, &sid,     sizeof(uint32_t),         cudaMemcpyHostToDevice, st) != cudaSuccess) {
                return false;
            }
            launch_lm_head_fp32(d_row_h, eng->lm_head, eng->d_logits, 1u, st);
            launch_sample_tokens(eng->d_logits, 1u, V, q2s->d_stoch_fb_sp, eng->d_out_tokens, st,
                                 eng->d_seen_mask, q2s->d_stoch_fb_slot, eng->seen_mask_words);
            if (cudaMemcpyAsync(&tok, eng->d_out_tokens, sizeof(int32_t), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
                cudaStreamSynchronize(st) != cudaSuccess) {
                return false;
            }
        }
        h_out_tokens[t] = tok;
    }
    return true;
}

bool resolve_exact_stoch_verify_logits(M5Engine* eng,
                                       const __nv_bfloat16* d_hidden,
                                       uint32_t T,
                                       float* d_logits_out,
                                       cudaStream_t st) {
    if (!m5_has_exact_stoch_screen(eng) || !d_hidden || !d_logits_out ||
        T == 0u || T > eng->q2_lm_head->max_T) {
        return false;
    }
    M5LmHeadQ2State* q2s = eng->q2_lm_head;
    if (cudaMemcpyAsync(q2s->h_stoch_fallback, q2s->d_stoch_fallback,
                        (size_t)T * sizeof(uint32_t), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess) {
        return false;
    }
    q2s->stoch_calls.fetch_add((uint64_t)T, std::memory_order_relaxed);
    const uint32_t H = eng->cfg.hidden_size;
    const uint32_t V = eng->cfg.vocab_size;
    for (uint32_t t = 0u; t < T; ++t) {
        if (q2s->h_stoch_fallback[t] != 0u) {
            q2s->stoch_fallbacks.fetch_add(1ull, std::memory_order_relaxed);
            launch_lm_head_fp32(d_hidden + (size_t)t * H, eng->lm_head,
                                d_logits_out + (size_t)t * V, 1u, st);
        }
    }
    return true;
}

bool enqueue_lm_head_q2_greedy(M5Engine* eng,
                               const __nv_bfloat16* d_hidden,
                               uint32_t T,
                               cudaStream_t st) {
    namespace q2ns = sparkles::sm121::lm_head_q2;
    if (!eng || !eng->q2_lm_head || !eng->q2_lm_head->ready ||
        !d_hidden || T == 0u || T > eng->q2_lm_head->max_T) {
        return false;
    }
    M5LmHeadQ2State* q2s = eng->q2_lm_head;
    q2ns::Q2ScreenOutput out{};
    out.token_id       = q2s->d_tokens;
    out.fallback_flags = q2s->d_fallback;

    cudaError_t err = cudaErrorInvalidValue;
    const M5LinearWeight& w = eng->lm_head;
    if (w.format == M5_WEIGHT_MXFP8 && w.scale != nullptr) {
        q2ns::Mxfp8G32WeightView vw{};
        vw.data   = reinterpret_cast<const uint8_t*>(w.data);
        vw.scales = w.scale;
        vw.V      = w.rows;
        vw.H      = w.cols;
        err = q2ns::launch_lm_head_q2_greedy(q2s->weights, vw, d_hidden, T, q2s->ws, q2s->params, out, st);
    } else if (w.format == M5_WEIGHT_BF16) {
        q2ns::Bf16WeightView vw{};
        vw.data = reinterpret_cast<const __nv_bfloat16*>(w.data);
        vw.V    = w.rows;
        vw.H    = w.cols;
        err = q2ns::launch_lm_head_q2_greedy(q2s->weights, vw, d_hidden, T, q2s->ws, q2s->params, out, st);
    } else if (w.format == M5_WEIGHT_FP8_CHANNEL && w.scale_f32 != nullptr) {
        q2ns::Fp8RowWeightView vw{};
        vw.data         = reinterpret_cast<const uint8_t*>(w.data);
        vw.row_scales   = w.scale_f32;
        vw.V            = w.rows;
        vw.H            = w.cols;
        vw.global_scale = 1.0f;
        err = q2ns::launch_lm_head_q2_greedy(q2s->weights, vw, d_hidden, T, q2s->ws, q2s->params, out, st);
    } else if (w.format == M5_WEIGHT_FP8_TENSOR) {
        q2ns::Fp8RowWeightView vw{};
        vw.data         = reinterpret_cast<const uint8_t*>(w.data);
        vw.row_scales   = nullptr;
        vw.V            = w.rows;
        vw.H            = w.cols;
        vw.global_scale = w.scale2;
        err = q2ns::launch_lm_head_q2_greedy(q2s->weights, vw, d_hidden, T, q2s->ws, q2s->params, out, st);
    }
    return (err == cudaSuccess);
}

/* Single-sync D2H of Q2 token_ids + fallback_flags, with immediate exact full-vocab
 * lm_head + argmax rescore on any row t where fallback_flags[t] != 0. */
bool resolve_q2_greedy_outputs(M5Engine* eng,
                               const __nv_bfloat16* d_hidden,
                               uint32_t T,
                               int32_t* h_out_tokens,
                               cudaStream_t st) {
    if (!eng || !eng->q2_lm_head || !eng->q2_lm_head->ready ||
        !d_hidden || !h_out_tokens || T == 0u || T > eng->q2_lm_head->max_T) {
        return false;
    }
    M5LmHeadQ2State* q2s = eng->q2_lm_head;
    if (cudaMemcpyAsync(q2s->h_tokens,   q2s->d_tokens,   (size_t)T * sizeof(int32_t),  cudaMemcpyDeviceToHost, st) != cudaSuccess ||
        cudaMemcpyAsync(q2s->h_fallback, q2s->d_fallback, (size_t)T * sizeof(uint32_t), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess) {
        return false;
    }

    eng->q2_calls.fetch_add((uint64_t)T, std::memory_order_relaxed);
    const uint32_t H = eng->cfg.hidden_size;
    const uint32_t V = eng->cfg.vocab_size;

    for (uint32_t t = 0u; t < T; ++t) {
        int32_t tok = q2s->h_tokens[t];
        if (q2s->h_fallback[t] != 0u) {
            eng->q2_fallbacks.fetch_add(1ull, std::memory_order_relaxed);
            const __nv_bfloat16* d_row_h = d_hidden + (size_t)t * H;
            launch_lm_head_fp32(d_row_h, eng->lm_head, eng->d_logits, 1u, st);
            launch_sample_tokens(eng->d_logits, 1u, V, q2s->d_greedy_sp, eng->d_out_tokens, st,
                                 nullptr, nullptr, 0u);
            if (cudaMemcpyAsync(&tok, eng->d_out_tokens, sizeof(int32_t), cudaMemcpyDeviceToHost, st) != cudaSuccess ||
                cudaStreamSynchronize(st) != cudaSuccess) {
                return false;
            }
        }
        h_out_tokens[t] = tok;
    }
    return true;
}

std::atomic<bool> g_m5_debug_layers{false};

inline float m5_bf16_bits_to_f32(uint16_t u) {
    const uint32_t bits = ((uint32_t)u) << 16;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(float));
    return f;
}

void debug_print_bf16_stats(cudaStream_t st, int layer_idx, const char* tag,
                            const __nv_bfloat16* d_buf, uint32_t T, uint32_t H) {
    if (!d_buf || T == 0u || H == 0u) return;
    std::vector<uint16_t> row(H, 0u);
    cudaStreamSynchronize(st);
    if (cudaMemcpy(row.data(), d_buf + (size_t)(T - 1u) * H,
                   (size_t)H * sizeof(uint16_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
        return;
    }
    double sq = 0.0;
    double max_abs = 0.0;
    for (uint32_t i = 0u; i < H; ++i) {
        const double v = (double)m5_bf16_bits_to_f32(row[i]);
        sq += v * v;
        const double av = std::fabs(v);
        if (av > max_abs) max_abs = av;
    }
    const float h0 = (H > 0u) ? m5_bf16_bits_to_f32(row[0]) : 0.0f;
    const float h1 = (H > 1u) ? m5_bf16_bits_to_f32(row[1]) : 0.0f;
    const float h2 = (H > 2u) ? m5_bf16_bits_to_f32(row[2]) : 0.0f;
    const float h3 = (H > 3u) ? m5_bf16_bits_to_f32(row[3]) : 0.0f;
    std::fprintf(stderr,
                 "[M5 DBG L=%2d %-20s] l2=%.4f rms=%.5f max_abs=%.4f head4=[%.4f, %.4f, %.4f, %.4f]\n",
                 layer_idx, tag, std::sqrt(sq), std::sqrt(sq / (double)H), max_abs,
                 h0, h1, h2, h3);
}

void debug_print_streams_stats(cudaStream_t st, int layer_idx, const char* tag,
                               const void* d_streams, uint32_t T, uint32_t R, uint32_t H,
                               bool residual_fp32) {
    if (!d_streams || T == 0u || R == 0u || H == 0u) return;
    const size_t elems = (size_t)R * H;
    const size_t tok_off = (size_t)(T - 1u) * elems;
    cudaStreamSynchronize(st);
    double sq = 0.0;
    double max_abs = 0.0;
    float head4[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (residual_fp32) {
        std::vector<float> buf(elems, 0.0f);
        if (cudaMemcpy(buf.data(), static_cast<const float*>(d_streams) + tok_off,
                       elems * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
            return;
        }
        for (size_t i = 0u; i < elems; ++i) {
            const double v = (double)buf[i];
            sq += v * v;
            const double av = std::fabs(v);
            if (av > max_abs) max_abs = av;
        }
        for (uint32_t j = 0u; j < 4u && j < elems; ++j) head4[j] = buf[j];
    } else {
        std::vector<uint16_t> buf(elems, 0u);
        if (cudaMemcpy(buf.data(), static_cast<const uint16_t*>(d_streams) + tok_off,
                       elems * sizeof(uint16_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
            return;
        }
        for (size_t i = 0u; i < elems; ++i) {
            const double v = (double)m5_bf16_bits_to_f32(buf[i]);
            sq += v * v;
            const double av = std::fabs(v);
            if (av > max_abs) max_abs = av;
        }
        for (uint32_t j = 0u; j < 4u && j < elems; ++j) head4[j] = m5_bf16_bits_to_f32(buf[j]);
    }
    std::fprintf(stderr,
                 "[M5 DBG L=%2d %-20s] l2=%.4f rms=%.5f max_abs=%.4f s0_head4=[%.4f, %.4f, %.4f, %.4f]\n",
                 layer_idx, tag, std::sqrt(sq), std::sqrt(sq / (double)elems), max_abs,
                 head4[0], head4[1], head4[2], head4[3]);
}

void debug_print_moe_router(cudaStream_t st, int layer_idx,
                            const int32_t* d_topk_ids, const float* d_topk_w,
                            uint32_t T, uint32_t top_k) {
    if (!d_topk_ids || !d_topk_w || T == 0u || top_k == 0u) return;
    std::vector<int32_t> ids(top_k, 0);
    std::vector<float> ws(top_k, 0.0f);
    cudaStreamSynchronize(st);
    if (cudaMemcpy(ids.data(), d_topk_ids + (size_t)(T - 1u) * top_k,
                   (size_t)top_k * sizeof(int32_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
        return;
    }
    if (cudaMemcpy(ws.data(), d_topk_w + (size_t)(T - 1u) * top_k,
                   (size_t)top_k * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
        return;
    }
    std::fprintf(stderr, "[M5 DBG L=%2d moe_router          ] topk=[", layer_idx);
    for (uint32_t k = 0u; k < top_k; ++k) {
        std::fprintf(stderr, "%s%d:%.4f", k ? ", " : "", ids[k], ws[k]);
    }
    std::fprintf(stderr, "]\n");
}

__global__ void split_qkv_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out,
    uint32_t T, uint32_t q_dim, uint32_t kv_dim)
{
    const uint32_t t = blockIdx.y;
    const uint32_t total = q_dim + 2u * kv_dim;
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T || idx >= total) return;
    const __nv_bfloat16 val = qkv[(size_t)t * total + idx];
    if (idx < q_dim)                 q_out[(size_t)t * q_dim + idx] = val;
    else if (idx < q_dim + kv_dim)   k_out[(size_t)t * kv_dim + (idx - q_dim)] = val;
    else                             v_out[(size_t)t * kv_dim + (idx - q_dim - kv_dim)] = val;
}

void launch_split_qkv(const __nv_bfloat16* qkv,
                      __nv_bfloat16* q_out, __nv_bfloat16* k_out, __nv_bfloat16* v_out,
                      uint32_t T, uint32_t q_dim, uint32_t kv_dim, cudaStream_t stream) {
    const uint32_t total = q_dim + 2u * kv_dim;
    const dim3 grid((total + 255u) / 256u, T);
    split_qkv_kernel<<<grid, 256, 0, stream>>>(qkv, q_out, k_out, v_out, T, q_dim, kv_dim);
}

/* ============================================================================
 * Graph-Safe Batched Decode Helpers (Device-Resident Metadata, Zero Host Sync)
 * ============================================================================ */

__global__ void __launch_bounds__(256) scatter_slot_hidden_kernel(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    const uint32_t* __restrict__ d_slot_ids,
    uint32_t B, uint32_t H, uint32_t max_slot)
{
    const uint32_t b = blockIdx.y;
    if (b >= B) return;
    const uint32_t slot = d_slot_ids[b];
    if (slot >= max_slot) return;
    const __nv_bfloat16* s_row = src + (size_t)b * H;
    __nv_bfloat16*       d_row = dst + (size_t)slot * H;
    const uint32_t tid    = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    if (((H & 7u) == 0u) && ((((uintptr_t)s_row | (uintptr_t)d_row) & 15u) == 0u)) {
        const uint32_t vdim = H >> 3;
        const uint4* sv = reinterpret_cast<const uint4*>(s_row);
        uint4*       dv = reinterpret_cast<uint4*>(d_row);
        for (uint32_t i = tid; i < vdim; i += stride) dv[i] = sv[i];
    } else {
        for (uint32_t i = tid; i < H; i += stride) d_row[i] = s_row[i];
    }
}

void launch_scatter_slot_hidden(
    const __nv_bfloat16* src,
    __nv_bfloat16* dst,
    const uint32_t* d_slot_ids,
    uint32_t B, uint32_t H,
    cudaStream_t stream,
    uint32_t max_slot = UINT32_MAX)
{
    if (B == 0u || H == 0u) return;
    const uint32_t vdim = (H + 7u) / 8u;
    const uint32_t gx   = std::max(1u, std::min<uint32_t>((vdim + 255u) / 256u, 32u));
    const dim3 grid(gx, B);
    scatter_slot_hidden_kernel<<<grid, 256u, 0, stream>>>(src, dst, d_slot_ids, B, H, max_slot);
}

__global__ void __launch_bounds__(256) scatter_slot_logits_kernel(
    const float* __restrict__ src,
    float* __restrict__ dst,
    const uint32_t* __restrict__ d_slot_ids,
    uint32_t B, uint32_t V, uint32_t max_slot)
{
    const uint32_t b = blockIdx.y;
    if (b >= B) return;
    const uint32_t slot = d_slot_ids[b];
    if (slot >= max_slot) return;
    const float* s_row = src + (size_t)b * V;
    float*       d_row = dst + (size_t)slot * V;
    const uint32_t tid    = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    if (((V & 3u) == 0u) && ((((uintptr_t)s_row | (uintptr_t)d_row) & 15u) == 0u)) {
        const uint32_t vdim = V >> 2;
        const uint4* sv = reinterpret_cast<const uint4*>(s_row);
        uint4*       dv = reinterpret_cast<uint4*>(d_row);
        for (uint32_t i = tid; i < vdim; i += stride) dv[i] = sv[i];
    } else {
        const uint32_t* su = reinterpret_cast<const uint32_t*>(s_row);
        uint32_t*       du = reinterpret_cast<uint32_t*>(d_row);
        for (uint32_t i = tid; i < V; i += stride) du[i] = su[i];
    }
}

void launch_scatter_slot_logits(
    const float* src,
    float* dst,
    const uint32_t* d_slot_ids,
    uint32_t B, uint32_t V,
    cudaStream_t stream,
    uint32_t max_slot = UINT32_MAX)
{
    if (B == 0u || V == 0u) return;
    const uint32_t vdim = (V + 3u) / 4u;
    const uint32_t gx   = std::max(1u, std::min<uint32_t>((vdim + 255u) / 256u, 256u));
    const dim3 grid(gx, B);
    scatter_slot_logits_kernel<<<grid, 256u, 0, stream>>>(src, dst, d_slot_ids, B, V, max_slot);
}

/* ============================================================================
 * 0-ULP Bit-Exact Batched GDP Verify Kernels (B = 1..4, K = 2..4, Dynamic d_slot_ids)
 *
 * Mirrors kernels_gdp.cu::k_gdp_rec_2cta_reg32<true> + k_gdp_rms_norm_gated with
 * Grid = (2, n_heads, B) and per-(batch_slot, step, layer) in-GPU checkpoints,
 * enabling ONE Fork-Join CUDA Graph verify pass for B=1..4 across arbitrary
 * active slot_ids[0..B-1] with STACK:0 LOCAL:0 and 0-ULP parity!
 * ============================================================================ */

template <int BYTE_OFF>
__device__ __forceinline__ float eng_gdp_ld_na_f32_imm(const float* base, uint64_t pol) {
    float v;
#if SPARKLES_HAS_L2_CACHE_HINT
    asm volatile("ld.global.L1::no_allocate.L2::cache_hint.f32 %0, [%1+%2], %3;"
                 : "=f"(v) : "l"(base), "n"(BYTE_OFF), "l"(pol));
#else
    (void)pol;
    asm volatile("ld.global.L1::no_allocate.f32 %0, [%1+%2];"
                 : "=f"(v) : "l"(base), "n"(BYTE_OFF));
#endif
    return v;
}

template <int BYTE_OFF>
__device__ __forceinline__ void eng_gdp_st_na_f32_imm(float* base, float v, uint64_t pol) {
#if SPARKLES_HAS_L2_CACHE_HINT
    asm volatile("st.global.L1::no_allocate.L2::cache_hint.f32 [%0+%1], %2, %3;"
                 :: "l"(base), "n"(BYTE_OFF), "f"(v), "l"(pol) : "memory");
#else
    (void)pol;
    asm volatile("st.global.L1::no_allocate.f32 [%0+%1], %2;"
                 :: "l"(base), "n"(BYTE_OFF), "f"(v) : "memory");
#endif
}

template <int BASE_K>
__device__ __forceinline__ void eng_gdp_ld_na_f32_8(const float* base, float* dst, uint64_t pol) {
    dst[BASE_K + 0] = eng_gdp_ld_na_f32_imm<(BASE_K + 0) * 256>(base, pol);
    dst[BASE_K + 1] = eng_gdp_ld_na_f32_imm<(BASE_K + 1) * 256>(base, pol);
    dst[BASE_K + 2] = eng_gdp_ld_na_f32_imm<(BASE_K + 2) * 256>(base, pol);
    dst[BASE_K + 3] = eng_gdp_ld_na_f32_imm<(BASE_K + 3) * 256>(base, pol);
    dst[BASE_K + 4] = eng_gdp_ld_na_f32_imm<(BASE_K + 4) * 256>(base, pol);
    dst[BASE_K + 5] = eng_gdp_ld_na_f32_imm<(BASE_K + 5) * 256>(base, pol);
    dst[BASE_K + 6] = eng_gdp_ld_na_f32_imm<(BASE_K + 6) * 256>(base, pol);
    dst[BASE_K + 7] = eng_gdp_ld_na_f32_imm<(BASE_K + 7) * 256>(base, pol);
}

template <int BASE_K>
__device__ __forceinline__ void eng_gdp_st_na_f32_8(float* base, const float* src, uint64_t pol) {
    eng_gdp_st_na_f32_imm<(BASE_K + 0) * 256>(base, src[BASE_K + 0], pol);
    eng_gdp_st_na_f32_imm<(BASE_K + 1) * 256>(base, src[BASE_K + 1], pol);
    eng_gdp_st_na_f32_imm<(BASE_K + 2) * 256>(base, src[BASE_K + 2], pol);
    eng_gdp_st_na_f32_imm<(BASE_K + 3) * 256>(base, src[BASE_K + 3], pol);
    eng_gdp_st_na_f32_imm<(BASE_K + 4) * 256>(base, src[BASE_K + 4], pol);
    eng_gdp_st_na_f32_imm<(BASE_K + 5) * 256>(base, src[BASE_K + 5], pol);
    eng_gdp_st_na_f32_imm<(BASE_K + 6) * 256>(base, src[BASE_K + 6], pol);
    eng_gdp_st_na_f32_imm<(BASE_K + 7) * 256>(base, src[BASE_K + 7], pol);
}

__device__ __forceinline__ uint2 eng_gdp_ld_na_u2(const void* ptr, uint64_t pol) {
    uint2 v;
#if SPARKLES_HAS_L2_CACHE_HINT
    asm volatile("ld.global.L1::no_allocate.L2::cache_hint.v2.u32 {%0, %1}, [%2], %3;"
                 : "=r"(v.x), "=r"(v.y) : "l"(ptr), "l"(pol));
#else
    (void)pol;
    asm volatile("ld.global.L1::no_allocate.v2.u32 {%0, %1}, [%2];"
                 : "=r"(v.x), "=r"(v.y) : "l"(ptr));
#endif
    return v;
}

__device__ __forceinline__ void eng_gdp_st_na_u2(void* ptr, uint2 v, uint64_t pol) {
#if SPARKLES_HAS_L2_CACHE_HINT
    asm volatile("st.global.L1::no_allocate.L2::cache_hint.v2.u32 [%0], {%1, %2}, %3;"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "l"(pol) : "memory");
#else
    (void)pol;
    asm volatile("st.global.L1::no_allocate.v2.u32 [%0], {%1, %2};"
                 :: "l"(ptr), "r"(v.x), "r"(v.y) : "memory");
#endif
}

__device__ __forceinline__ uint32_t eng_gdp_ld_na_u32(const void* ptr, uint64_t pol) {
    uint32_t v;
#if SPARKLES_HAS_L2_CACHE_HINT
    asm volatile("ld.global.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;"
                 : "=r"(v) : "l"(ptr), "l"(pol));
#else
    (void)pol;
    asm volatile("ld.global.L1::no_allocate.u32 %0, [%1];"
                 : "=r"(v) : "l"(ptr));
#endif
    return v;
}

__device__ __forceinline__ void eng_gdp_st_na_u32(void* ptr, uint32_t v, uint64_t pol) {
#if SPARKLES_HAS_L2_CACHE_HINT
    asm volatile("st.global.L1::no_allocate.L2::cache_hint.u32 [%0], %1, %2;"
                 :: "l"(ptr), "r"(v), "l"(pol) : "memory");
#else
    (void)pol;
    asm volatile("st.global.L1::no_allocate.u32 [%0], %1;"
                 :: "l"(ptr), "r"(v) : "memory");
#endif
}

__global__ void __launch_bounds__(32, 4) k_m5_gdp_verify_batch_reg32(
    const __nv_bfloat16* __restrict__ proj_all,
    const __nv_bfloat16* __restrict__ conv_w,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    __nv_bfloat16* __restrict__ conv_state_pool,
    float* __restrict__ ssm_state_pool,
    const uint32_t* __restrict__ d_slot_ids,
    __nv_bfloat16* __restrict__ out_pre_norm,
    uint32_t B, uint32_t K, uint32_t n_heads, uint32_t key_head_dim,
    bool has_g_clamp, float g_clamp_val,
    float* __restrict__ d_ssm_ckpt_layer,
    __nv_bfloat16* __restrict__ d_conv_ckpt_layer,
    float* __restrict__ d_deep_ssm_ckpt_layer,
    __nv_bfloat16* __restrict__ d_deep_conv_ckpt_layer,
    uint64_t ssm_ckpt_slot_stride,
    uint64_t ssm_ckpt_step_stride,
    uint64_t conv_ckpt_slot_stride,
    uint64_t conv_ckpt_step_stride,
    uint32_t ckpt_base_steps,
    uint32_t ckpt_max_steps,
    uint32_t ckpt_shift,
    uint32_t pdl_mode)
{
    const uint32_t v_blk = blockIdx.x;
    const uint32_t h     = blockIdx.y;
    const uint32_t b     = blockIdx.z;
    if (h >= n_heads || b >= B) return;

    const uint32_t lane  = threadIdx.x; /* 0..31 */
    const uint32_t v_off = v_blk * 32u;
    const uint32_t dv    = v_off + lane;

    const uint32_t V_dim       = n_heads * 64u;
    const uint32_t K_dim       = n_heads * 128u;
    const uint32_t conv_dim    = 3u * V_dim + 4u * K_dim;
    const uint32_t in_proj_dim = V_dim + conv_dim + 4u * n_heads;
    const uint32_t off_V       = V_dim;
    const uint32_t off_K       = V_dim + 3u * V_dim;
    const uint32_t off_beta    = V_dim + conv_dim;
    const uint32_t off_a       = off_beta + 3u * n_heads;

    __shared__ alignas(16) float s_kq[4][128];
    __shared__ alignas(16) float s_v[3][32];
    __shared__ alignas(16) uint2 s_kh[4][32][3];
    __shared__ alignas(16) uint32_t s_vh[3][16][3];
    __shared__ float s_const[3]; /* [0]=a_amp, [1]=dt_b, [2]=qk_scale */

    /* 0. Pre-wait immutable scalar weight prefetch (overlapped with gdp_in_proj tail under SM121 PDL). */
    if (lane == 0u) {
        s_const[0] = expf(A_log[h]);
        s_const[1] = dt_bias[h];
        s_const[2] = rsqrtf((float)key_head_dim);
    }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    #pragma unroll 1
    for (uint32_t i = 0u; i < pdl_mode; ++i) {
        asm volatile("griddepcontrol.wait;" ::: "memory");
    }
#endif

    const uint32_t slot       = d_slot_ids ? m5_pdl_ld_u32(d_slot_ids + b) : b;
    __nv_bfloat16* conv_state = conv_state_pool + (uint64_t)slot * (uint64_t)conv_dim * 3ull;
    float* slot_ssm           = ssm_state_pool + ((uint64_t)slot * n_heads + h) * 8192ull;

    /* 1. Load conv4 history into SMEM */
    {
        const uint64_t pol = l2_evict_first_policy();
        #pragma unroll 1
        for (uint32_t uq = 0u; uq < 4u; ++uq) {
            const uint32_t ch0 = 3u * V_dim + uq * K_dim + h * 128u + lane * 4u;
            const uint2* src_u2 = reinterpret_cast<const uint2*>(conv_state + (uint64_t)ch0 * 3ull);
            s_kh[uq][lane][0] = eng_gdp_ld_na_u2(src_u2 + 0, pol);
            s_kh[uq][lane][1] = eng_gdp_ld_na_u2(src_u2 + 1, pol);
            s_kh[uq][lane][2] = eng_gdp_ld_na_u2(src_u2 + 2, pol);
        }
        if (lane < 16u) {
            #pragma unroll 1
            for (uint32_t u = 0u; u < 3u; ++u) {
                const uint32_t vch0 = u * V_dim + h * 64u + v_off + lane * 2u;
                const uint32_t* src_u32 = reinterpret_cast<const uint32_t*>(conv_state + (uint64_t)vch0 * 3ull);
                s_vh[u][lane][0] = eng_gdp_ld_na_u32(src_u32 + 0, pol);
                s_vh[u][lane][1] = eng_gdp_ld_na_u32(src_u32 + 1, pol);
                s_vh[u][lane][2] = eng_gdp_ld_na_u32(src_u32 + 2, pol);
            }
        }
    }

    /* 2. Load S[0..127, dv] into 128 registers via immediate offsets (STACK:0 LOCAL:0) */
    float s[128];
    {
        const uint64_t pol = l2_evict_first_policy();
        const float* base = slot_ssm + dv;
        eng_gdp_ld_na_f32_8<  0>(base, s, pol); eng_gdp_ld_na_f32_8<  8>(base, s, pol);
        eng_gdp_ld_na_f32_8< 16>(base, s, pol); eng_gdp_ld_na_f32_8< 24>(base, s, pol);
        eng_gdp_ld_na_f32_8< 32>(base, s, pol); eng_gdp_ld_na_f32_8< 40>(base, s, pol);
        eng_gdp_ld_na_f32_8< 48>(base, s, pol); eng_gdp_ld_na_f32_8< 56>(base, s, pol);
        eng_gdp_ld_na_f32_8< 64>(base, s, pol); eng_gdp_ld_na_f32_8< 72>(base, s, pol);
        eng_gdp_ld_na_f32_8< 80>(base, s, pol); eng_gdp_ld_na_f32_8< 88>(base, s, pol);
        eng_gdp_ld_na_f32_8< 96>(base, s, pol); eng_gdp_ld_na_f32_8<104>(base, s, pol);
        eng_gdp_ld_na_f32_8<112>(base, s, pol); eng_gdp_ld_na_f32_8<120>(base, s, pol);
    }
    __syncwarp();

    const uint32_t ckpt_mask = (1u << ckpt_shift) - 1u;
    for (uint32_t t = 0u; t < K; ++t) {
        const uint64_t tok_idx   = (uint64_t)b * K + t;
        const __nv_bfloat16* row = proj_all + tok_idx * in_proj_dim;
        const uint32_t ckpt_slot = t >> ckpt_shift;
        const bool do_ckpt_t     = (t + 1u < K) && ((t & ckpt_mask) == 0u) && (ckpt_slot < ckpt_max_steps);
        const bool deep_t        = do_ckpt_t && (b == 0u) && (ckpt_slot >= ckpt_base_steps);
        __nv_bfloat16* ckpt_conv_t = nullptr;
        if (do_ckpt_t) {
            if (deep_t) {
                if (d_deep_conv_ckpt_layer != nullptr) {
                    ckpt_conv_t = d_deep_conv_ckpt_layer + (uint64_t)(ckpt_slot - ckpt_base_steps) * conv_ckpt_step_stride;
                }
            } else if (d_conv_ckpt_layer != nullptr) {
                ckpt_conv_t = d_conv_ckpt_layer + (uint64_t)b * conv_ckpt_slot_stride + (uint64_t)ckpt_slot * conv_ckpt_step_stride;
            }
        }

        /* 2a. K0..K2, Q conv4 + SiLU + 0-ULP L2-norm */
        #pragma unroll 1
        for (uint32_t uq = 0u; uq < 4u; ++uq) {
            const uint32_t k_off = uq * K_dim + h * 128u + lane * 4u;
            const uint32_t ch0   = 3u * V_dim + k_off;
            const uint2 x4_u2    = m5_pdl_ld_u2(row + off_K + k_off);
            const uint2 u0 = s_kh[uq][lane][0];
            const uint2 u1 = s_kh[uq][lane][1];
            const uint2 u2 = s_kh[uq][lane][2];
            const uint4 w01 = *reinterpret_cast<const uint4*>(conv_w + (uint64_t)ch0 * 4ull + 0u);
            const uint4 w23 = *reinterpret_cast<const uint4*>(conv_w + (uint64_t)ch0 * 4ull + 8u);

            float a0 = bf16x2_lo_f32(u0.x) * bf16x2_lo_f32(w01.x);
            a0 = fmaf(bf16x2_hi_f32(u0.x), bf16x2_hi_f32(w01.x), a0);
            a0 = fmaf(bf16x2_lo_f32(u0.y), bf16x2_lo_f32(w01.y), a0);
            a0 = fmaf(bf16x2_lo_f32(x4_u2.x), bf16x2_hi_f32(w01.y), a0);

            float a1 = bf16x2_hi_f32(u0.y) * bf16x2_lo_f32(w01.z);
            a1 = fmaf(bf16x2_lo_f32(u1.x), bf16x2_hi_f32(w01.z), a1);
            a1 = fmaf(bf16x2_hi_f32(u1.x), bf16x2_lo_f32(w01.w), a1);
            a1 = fmaf(bf16x2_hi_f32(x4_u2.x), bf16x2_hi_f32(w01.w), a1);

            float a2 = bf16x2_lo_f32(u1.y) * bf16x2_lo_f32(w23.x);
            a2 = fmaf(bf16x2_hi_f32(u1.y), bf16x2_hi_f32(w23.x), a2);
            a2 = fmaf(bf16x2_lo_f32(u2.x), bf16x2_lo_f32(w23.y), a2);
            a2 = fmaf(bf16x2_lo_f32(x4_u2.y), bf16x2_hi_f32(w23.y), a2);

            float a3 = bf16x2_hi_f32(u2.x) * bf16x2_lo_f32(w23.z);
            a3 = fmaf(bf16x2_lo_f32(u2.y), bf16x2_hi_f32(w23.z), a3);
            a3 = fmaf(bf16x2_hi_f32(u2.y), bf16x2_lo_f32(w23.w), a3);
            a3 = fmaf(bf16x2_hi_f32(x4_u2.y), bf16x2_hi_f32(w23.w), a3);

            const uint2 n0 = make_uint2((u0.x >> 16) | (u0.y << 16), (x4_u2.x & 0xFFFFu) | (u1.x << 16));
            const uint2 n1 = make_uint2((u1.x >> 16) | (x4_u2.x & 0xFFFF0000u), (u1.y >> 16) | (u2.x << 16));
            const uint2 n2 = make_uint2((x4_u2.y & 0xFFFFu) | (u2.y << 16), (u2.y >> 16) | (x4_u2.y & 0xFFFF0000u));
            s_kh[uq][lane][0] = n0;
            s_kh[uq][lane][1] = n1;
            s_kh[uq][lane][2] = n2;
            if (v_blk == 0u && ckpt_conv_t != nullptr) {
                const uint64_t pol = l2_evict_first_policy();
                uint2* ck_u2 = reinterpret_cast<uint2*>(ckpt_conv_t + (uint64_t)ch0 * 3ull);
                eng_gdp_st_na_u2(ck_u2 + 0, n0, pol);
                eng_gdp_st_na_u2(ck_u2 + 1, n1, pol);
                eng_gdp_st_na_u2(ck_u2 + 2, n2, pol);
            }
            *reinterpret_cast<float4*>(&s_kq[uq][lane * 4u]) =
                make_float4(fast_silu_f32(a0), fast_silu_f32(a1), fast_silu_f32(a2), fast_silu_f32(a3));
            __syncwarp();
            const float c0  = s_kq[uq][lane];
            const float c32 = s_kq[uq][lane + 32u];
            const float c64 = s_kq[uq][lane + 64u];
            const float c96 = s_kq[uq][lane + 96u];
            const float sum0 = warp_sum(fmaf(c64, c64, fmaf(c0, c0, 0.0f)));
            const float sum1 = warp_sum(fmaf(c96, c96, fmaf(c32, c32, 0.0f)));
            float inv = rsqrtf((sum0 + sum1) + M5_GDP_L2_EPS);
            if (uq == 3u) inv *= s_const[2];
            s_kq[uq][lane]       = c0 * inv;
            s_kq[uq][lane + 32u] = c32 * inv;
            s_kq[uq][lane + 64u] = c64 * inv;
            s_kq[uq][lane + 96u] = c96 * inv;
        }

        /* 2b. V0..V2 conv4 + SiLU */
        if (lane < 16u) {
            #pragma unroll 1
            for (uint32_t u = 0u; u < 3u; ++u) {
                const uint32_t ch0 = u * V_dim + h * 64u + v_off + lane * 2u;
                const uint32_t x2_u32 = m5_pdl_ld_u32(row + off_V + ch0);
                const uint32_t t0 = s_vh[u][lane][0];
                const uint32_t t1 = s_vh[u][lane][1];
                const uint32_t t2 = s_vh[u][lane][2];
                const uint4 w01 = *reinterpret_cast<const uint4*>(conv_w + (uint64_t)ch0 * 4ull);
                float a0 = bf16x2_lo_f32(t0) * bf16x2_lo_f32(w01.x);
                a0 = fmaf(bf16x2_hi_f32(t0), bf16x2_hi_f32(w01.x), a0);
                a0 = fmaf(bf16x2_lo_f32(t1), bf16x2_lo_f32(w01.y), a0);
                a0 = fmaf(bf16x2_lo_f32(x2_u32), bf16x2_hi_f32(w01.y), a0);
                float a1 = bf16x2_hi_f32(t1) * bf16x2_lo_f32(w01.z);
                a1 = fmaf(bf16x2_lo_f32(t2), bf16x2_hi_f32(w01.z), a1);
                a1 = fmaf(bf16x2_hi_f32(t2), bf16x2_lo_f32(w01.w), a1);
                a1 = fmaf(bf16x2_hi_f32(x2_u32), bf16x2_hi_f32(w01.w), a1);
                const uint32_t n0 = (t0 >> 16) | (t1 << 16);
                const uint32_t n1 = (x2_u32 & 0xFFFFu) | (t2 << 16);
                const uint32_t n2 = (t2 >> 16) | (x2_u32 & 0xFFFF0000u);
                s_vh[u][lane][0] = n0;
                s_vh[u][lane][1] = n1;
                s_vh[u][lane][2] = n2;
                if (ckpt_conv_t != nullptr) {
                    const uint64_t pol = l2_evict_first_policy();
                    uint32_t* ck_u32 = reinterpret_cast<uint32_t*>(ckpt_conv_t + (uint64_t)ch0 * 3ull);
                    eng_gdp_st_na_u32(ck_u32 + 0, n0, pol);
                    eng_gdp_st_na_u32(ck_u32 + 1, n1, pol);
                    eng_gdp_st_na_u32(ck_u32 + 2, n2, pol);
                }
                *reinterpret_cast<float2*>(&s_v[u][lane * 2u]) =
                    make_float2(fast_silu_f32(a0), fast_silu_f32(a1));
            }
        }
        __syncwarp();

        const float a_val = __bfloat162float(m5_pdl_ld_bf16(row + off_a + h));
        float log_g = -s_const[0] * dev_softplus(a_val + s_const[1]);
        if (has_g_clamp && log_g < g_clamp_val) log_g = g_clamp_val;
        const float decay = expf(log_g);

        /* 2c. Three 0-ULP Bit-Exact Householder updates with __syncwarp() LDS cap -> STACK:0 */
        {
            const float beta0 = fast_sigmoid_f32(__bfloat162float(m5_pdl_ld_bf16(row + off_beta + 0u * n_heads + h)));
            const float4* k_f4 = reinterpret_cast<const float4*>(&s_kq[0][0]);
            float pred = 0.0f;
            #pragma unroll
            for (uint32_t blk = 0u; blk < 16u; ++blk) {
                #pragma unroll
                for (uint32_t j = 0u; j < 2u; ++j) {
                    const uint32_t kf = blk * 2u + j;
                    const float4 qk = k_f4[kf];
                    pred = fmaf(qk.x, __fmul_rn(s[kf * 4u + 0u], decay), pred);
                    pred = fmaf(qk.y, __fmul_rn(s[kf * 4u + 1u], decay), pred);
                    pred = fmaf(qk.z, __fmul_rn(s[kf * 4u + 2u], decay), pred);
                    pred = fmaf(qk.w, __fmul_rn(s[kf * 4u + 3u], decay), pred);
                }
                __syncwarp();
            }
            const float delta = beta0 * (s_v[0][lane] - pred);
            #pragma unroll
            for (uint32_t blk = 0u; blk < 16u; ++blk) {
                #pragma unroll
                for (uint32_t j = 0u; j < 2u; ++j) {
                    const uint32_t kf = blk * 2u + j;
                    const float4 qk = k_f4[kf];
                    s[kf * 4u + 0u] = fmaf(s[kf * 4u + 0u], decay, __fmul_rn(qk.x, delta));
                    s[kf * 4u + 1u] = fmaf(s[kf * 4u + 1u], decay, __fmul_rn(qk.y, delta));
                    s[kf * 4u + 2u] = fmaf(s[kf * 4u + 2u], decay, __fmul_rn(qk.z, delta));
                    s[kf * 4u + 3u] = fmaf(s[kf * 4u + 3u], decay, __fmul_rn(qk.w, delta));
                }
                __syncwarp();
            }
        }
        #pragma unroll 1
        for (uint32_t u = 1u; u < 3u; ++u) {
            const float beta_u = fast_sigmoid_f32(__bfloat162float(m5_pdl_ld_bf16(row + off_beta + u * n_heads + h)));
            const float4* k_f4 = reinterpret_cast<const float4*>(&s_kq[u][0]);
            float pred = 0.0f;
            #pragma unroll
            for (uint32_t blk = 0u; blk < 16u; ++blk) {
                #pragma unroll
                for (uint32_t j = 0u; j < 2u; ++j) {
                    const uint32_t kf = blk * 2u + j;
                    const float4 qk = k_f4[kf];
                    pred = fmaf(qk.x, s[kf * 4u + 0u], pred);
                    pred = fmaf(qk.y, s[kf * 4u + 1u], pred);
                    pred = fmaf(qk.z, s[kf * 4u + 2u], pred);
                    pred = fmaf(qk.w, s[kf * 4u + 3u], pred);
                }
                __syncwarp();
            }
            const float delta = beta_u * (s_v[u][lane] - pred);
            #pragma unroll
            for (uint32_t blk = 0u; blk < 16u; ++blk) {
                #pragma unroll
                for (uint32_t j = 0u; j < 2u; ++j) {
                    const uint32_t kf = blk * 2u + j;
                    const float4 qk = k_f4[kf];
                    s[kf * 4u + 0u] = __fadd_rn(s[kf * 4u + 0u], __fmul_rn(qk.x, delta));
                    s[kf * 4u + 1u] = __fadd_rn(s[kf * 4u + 1u], __fmul_rn(qk.y, delta));
                    s[kf * 4u + 2u] = __fadd_rn(s[kf * 4u + 2u], __fmul_rn(qk.z, delta));
                    s[kf * 4u + 3u] = __fadd_rn(s[kf * 4u + 3u], __fmul_rn(qk.w, delta));
                }
                __syncwarp();
            }
        }

        if (do_ckpt_t) {
            float* ssm_dst = nullptr;
            if (deep_t) {
                if (d_deep_ssm_ckpt_layer != nullptr) {
                    ssm_dst = d_deep_ssm_ckpt_layer + (uint64_t)(ckpt_slot - ckpt_base_steps) * ssm_ckpt_step_stride;
                }
            } else if (d_ssm_ckpt_layer != nullptr) {
                ssm_dst = d_ssm_ckpt_layer + (uint64_t)b * ssm_ckpt_slot_stride + (uint64_t)ckpt_slot * ssm_ckpt_step_stride;
            }
            if (ssm_dst != nullptr) {
                const uint64_t pol = l2_evict_first_policy();
                float* base = ssm_dst + (uint64_t)h * 8192ull + dv;
                eng_gdp_st_na_f32_8<  0>(base, s, pol); eng_gdp_st_na_f32_8<  8>(base, s, pol);
                eng_gdp_st_na_f32_8< 16>(base, s, pol); eng_gdp_st_na_f32_8< 24>(base, s, pol);
                eng_gdp_st_na_f32_8< 32>(base, s, pol); eng_gdp_st_na_f32_8< 40>(base, s, pol);
                eng_gdp_st_na_f32_8< 48>(base, s, pol); eng_gdp_st_na_f32_8< 56>(base, s, pol);
                eng_gdp_st_na_f32_8< 64>(base, s, pol); eng_gdp_st_na_f32_8< 72>(base, s, pol);
                eng_gdp_st_na_f32_8< 80>(base, s, pol); eng_gdp_st_na_f32_8< 88>(base, s, pol);
                eng_gdp_st_na_f32_8< 96>(base, s, pol); eng_gdp_st_na_f32_8<104>(base, s, pol);
                eng_gdp_st_na_f32_8<112>(base, s, pol); eng_gdp_st_na_f32_8<120>(base, s, pol);
            }
        }

        float o_val = 0.0f;
        {
            const float4* q_f4 = reinterpret_cast<const float4*>(&s_kq[3][0]);
            #pragma unroll
            for (uint32_t blk = 0u; blk < 16u; ++blk) {
                #pragma unroll
                for (uint32_t j = 0u; j < 2u; ++j) {
                    const uint32_t kf = blk * 2u + j;
                    const float4 qk = q_f4[kf];
                    o_val = fmaf(qk.x, s[kf * 4u + 0u], o_val);
                    o_val = fmaf(qk.y, s[kf * 4u + 1u], o_val);
                    o_val = fmaf(qk.z, s[kf * 4u + 2u], o_val);
                    o_val = fmaf(qk.w, s[kf * 4u + 3u], o_val);
                }
                __syncwarp();
            }
        }
        out_pre_norm[tok_idx * V_dim + h * 64u + dv] = __float2bfloat16_rn(o_val);
    }

    /* Signal k_m5_gdp_verify_rms_norm_gated early so its prologue overlaps final SSM/conv writeback. */
    if (pdl_mode != 0u) m5_pdl_launch_dependents();

    /* 3. Write final FP32 SSM state & final BF16 conv4 history ONCE back to DRAM (L2::evict_first) */
    {
        const uint64_t pol = l2_evict_first_policy();
        float* base = slot_ssm + dv;
        eng_gdp_st_na_f32_8<  0>(base, s, pol); eng_gdp_st_na_f32_8<  8>(base, s, pol);
        eng_gdp_st_na_f32_8< 16>(base, s, pol); eng_gdp_st_na_f32_8< 24>(base, s, pol);
        eng_gdp_st_na_f32_8< 32>(base, s, pol); eng_gdp_st_na_f32_8< 40>(base, s, pol);
        eng_gdp_st_na_f32_8< 48>(base, s, pol); eng_gdp_st_na_f32_8< 56>(base, s, pol);
        eng_gdp_st_na_f32_8< 64>(base, s, pol); eng_gdp_st_na_f32_8< 72>(base, s, pol);
        eng_gdp_st_na_f32_8< 80>(base, s, pol); eng_gdp_st_na_f32_8< 88>(base, s, pol);
        eng_gdp_st_na_f32_8< 96>(base, s, pol); eng_gdp_st_na_f32_8<104>(base, s, pol);
        eng_gdp_st_na_f32_8<112>(base, s, pol); eng_gdp_st_na_f32_8<120>(base, s, pol);
        if (v_blk == 0u) {
            #pragma unroll 1
            for (uint32_t uq = 0u; uq < 4u; ++uq) {
                const uint32_t ch0 = 3u * V_dim + uq * K_dim + h * 128u + lane * 4u;
                uint2* dst_u2 = reinterpret_cast<uint2*>(conv_state + (uint64_t)ch0 * 3ull);
                eng_gdp_st_na_u2(dst_u2 + 0, s_kh[uq][lane][0], pol);
                eng_gdp_st_na_u2(dst_u2 + 1, s_kh[uq][lane][1], pol);
                eng_gdp_st_na_u2(dst_u2 + 2, s_kh[uq][lane][2], pol);
            }
        }
        if (lane < 16u) {
            #pragma unroll 1
            for (uint32_t u = 0u; u < 3u; ++u) {
                const uint32_t ch0 = u * V_dim + h * 64u + v_off + lane * 2u;
                uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(conv_state + (uint64_t)ch0 * 3ull);
                eng_gdp_st_na_u32(dst_u32 + 0, s_vh[u][lane][0], pol);
                eng_gdp_st_na_u32(dst_u32 + 1, s_vh[u][lane][1], pol);
                eng_gdp_st_na_u32(dst_u32 + 2, s_vh[u][lane][2], pol);
            }
        }
    }
}

__global__ void __launch_bounds__(128) k_m5_gdp_verify_rms_norm_gated(
    __nv_bfloat16* __restrict__ inout_normed,
    const __nv_bfloat16* __restrict__ proj_all,
    const __nv_bfloat16* __restrict__ norm_w,
    uint32_t T,
    uint32_t n_heads,
    uint32_t in_proj_dim,
    float norm_eps,
    uint32_t pdl_mode)
{
    const uint32_t h    = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t t    = blockIdx.y * 4u + warp;
    if (t >= T) return;

    const uint32_t V_dim  = n_heads * 64u;
    const uint64_t o_base = (uint64_t)t * V_dim + h * 64u;
    const uint64_t g_base = (uint64_t)t * in_proj_dim + h * 64u;

    /* Preload immutable norm_w before griddepcontrol.wait */
    const float nw0 = __bfloat162float(norm_w[h * 64u + lane]);
    const float nw1 = __bfloat162float(norm_w[h * 64u + lane + 32u]);

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    #pragma unroll 1
    for (uint32_t i = 0u; i < pdl_mode; ++i) {
        asm volatile("griddepcontrol.wait;" ::: "memory");
    }
#endif

    const float z0 = __bfloat162float(m5_pdl_ld_bf16(inout_normed + o_base + lane)) *
                     fast_silu_f32(__bfloat162float(m5_pdl_ld_bf16(proj_all + g_base + lane)));
    const float z1 = __bfloat162float(m5_pdl_ld_bf16(inout_normed + o_base + lane + 32u)) *
                     fast_silu_f32(__bfloat162float(m5_pdl_ld_bf16(proj_all + g_base + lane + 32u)));
    const float sum0  = warp_sum(fmaf(z0, z0, 0.0f));
    const float sum1  = warp_sum(fmaf(z1, z1, 0.0f));
    const float z_inv = rsqrtf((sum0 + sum1) * 0.015625f + norm_eps);
    const __nv_bfloat16 y0 = __float2bfloat16_rn(z0 * z_inv * nw0);
    const __nv_bfloat16 y1 = __float2bfloat16_rn(z1 * z_inv * nw1);
    if (pdl_mode != 0u) m5_pdl_launch_dependents();
    inout_normed[o_base + lane]       = y0;
    inout_normed[o_base + lane + 32u] = y1;
}

__device__ __forceinline__ float eng_gdp_block_sum64(float v, float* s_red) {
    v = warp_sum(v);
    if ((threadIdx.x & 31u) == 0u) s_red[threadIdx.x >> 5] = v;
    __syncthreads();
    const float tot = s_red[0] + s_red[1];
    __syncthreads();
    return tot;
}

__device__ __forceinline__ float eng_gdp_conv_step_silu_ckpt(
    float x_cur,
    __nv_bfloat16* __restrict__ state_row,
    const __nv_bfloat16* __restrict__ w_row,
    uint32_t conv_k,
    __nv_bfloat16* __restrict__ ckpt_row)
{
    const uint32_t slen = conv_k - 1u;
    float acc = 0.0f;
    for (uint32_t j = 0u; j < slen; ++j) {
        acc = fmaf(__bfloat162float(state_row[j]), __bfloat162float(w_row[j]), acc);
    }
    acc = fmaf(x_cur, __bfloat162float(w_row[slen]), acc);
    for (uint32_t j = 0u; j + 1u < slen; ++j) {
        state_row[j] = state_row[j + 1u];
    }
    if (slen > 0u) {
        state_row[slen - 1u] = __float2bfloat16_rn(x_cur);
    }
    if (ckpt_row != nullptr) {
        for (uint32_t j = 0u; j < slen; ++j) {
            ckpt_row[j] = state_row[j];
        }
    }
    return fast_silu_f32(acc);
}

/* General arbitrary-shape batched GDP verify fallback (e.g. synthetic test models with D_k != 128). */
__global__ void __launch_bounds__(64, 2) k_m5_gdp_verify_batch_general(
    const __nv_bfloat16* __restrict__ proj_all,
    const __nv_bfloat16* __restrict__ conv_w,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ conv_state_pool,
    float* __restrict__ ssm_state_pool,
    const uint32_t* __restrict__ d_slot_ids,
    __nv_bfloat16* __restrict__ out_normed,
    uint32_t B, uint32_t K,
    uint32_t n_heads, uint32_t key_head_dim, uint32_t head_dim,
    uint32_t conv_k, uint32_t num_householder,
    float norm_eps, bool has_g_clamp, float g_clamp_val,
    float* __restrict__ d_ssm_ckpt_layer,
    __nv_bfloat16* __restrict__ d_conv_ckpt_layer,
    float* __restrict__ d_deep_ssm_ckpt_layer,
    __nv_bfloat16* __restrict__ d_deep_conv_ckpt_layer,
    uint64_t ssm_ckpt_slot_stride,
    uint64_t ssm_ckpt_step_stride,
    uint64_t conv_ckpt_slot_stride,
    uint64_t conv_ckpt_step_stride,
    uint32_t ckpt_base_steps,
    uint32_t ckpt_max_steps,
    uint32_t ckpt_shift)
{
    const uint32_t h = blockIdx.x;
    const uint32_t b = blockIdx.y;
    if (h >= n_heads || b >= B) return;

    const uint32_t slot = d_slot_ids ? d_slot_ids[b] : b;
    const uint32_t tid  = threadIdx.x;

    const uint32_t V_dim       = n_heads * head_dim;
    const uint32_t K_dim       = n_heads * key_head_dim;
    const uint32_t conv_dim    = num_householder * V_dim + (num_householder + 1u) * K_dim;
    const uint32_t in_proj_dim = V_dim + conv_dim + (num_householder + 1u) * n_heads;
    const uint32_t slen        = conv_k - 1u;

    const uint32_t off_V    = V_dim;
    const uint32_t off_K    = V_dim + num_householder * V_dim;
    const uint32_t off_Q    = off_K + num_householder * K_dim;
    const uint32_t off_beta = V_dim + conv_dim;
    const uint32_t off_a    = off_beta + num_householder * n_heads;

    extern __shared__ float smem[];
    float* s_state = smem;
    float* s_qk    = s_state + (size_t)key_head_dim * head_dim;
    float* s_v     = s_qk + key_head_dim;
    float* s_red   = s_v + head_dim;

    __nv_bfloat16* slot_conv = conv_state_pool + (uint64_t)slot * (uint64_t)conv_dim * slen;
    float* slot_ssm          = ssm_state_pool + ((uint64_t)slot * n_heads + h) * (uint64_t)key_head_dim * head_dim;
    const uint32_t state_elems = key_head_dim * head_dim;

    for (uint32_t idx = tid; idx < state_elems; idx += blockDim.x) {
        s_state[idx] = slot_ssm[idx];
    }
    __syncthreads();

    const float a_amp        = expf(A_log[h]);
    const float dt_b         = dt_bias[h];
    const float qk_scale     = rsqrtf((float)key_head_dim);
    const float inv_head_dim = fast_rcp_f32((float)head_dim);

    const uint32_t ckpt_mask = (1u << ckpt_shift) - 1u;
    for (uint32_t t = 0u; t < K; ++t) {
        const uint64_t tok_idx   = (uint64_t)b * K + t;
        const __nv_bfloat16* row = proj_all + tok_idx * in_proj_dim;
        const uint32_t ckpt_slot = t >> ckpt_shift;
        const bool do_ckpt_t     = (t + 1u < K) && ((t & ckpt_mask) == 0u) && (ckpt_slot < ckpt_max_steps);
        const bool deep_t        = do_ckpt_t && (b == 0u) && (ckpt_slot >= ckpt_base_steps);
        __nv_bfloat16* ckpt_conv_t = nullptr;
        if (do_ckpt_t) {
            if (deep_t) {
                if (d_deep_conv_ckpt_layer != nullptr) {
                    ckpt_conv_t = d_deep_conv_ckpt_layer + (uint64_t)(ckpt_slot - ckpt_base_steps) * conv_ckpt_step_stride;
                }
            } else if (d_conv_ckpt_layer != nullptr) {
                ckpt_conv_t = d_conv_ckpt_layer + (uint64_t)b * conv_ckpt_slot_stride + (uint64_t)ckpt_slot * conv_ckpt_step_stride;
            }
        }

        const float a_val = __bfloat162float(row[off_a + h]);
        float log_g = -a_amp * dev_softplus(a_val + dt_b);
        if (has_g_clamp && log_g < g_clamp_val) log_g = g_clamp_val;
        const float decay = expf(log_g);

        if (num_householder == 0u) {
            for (uint32_t idx = tid; idx < state_elems; idx += blockDim.x) {
                s_state[idx] *= decay;
            }
            __syncthreads();
        }

        for (uint32_t u = 0u; u < num_householder; ++u) {
            const float beta_u = fast_sigmoid_f32(__bfloat162float(row[off_beta + u * n_heads + h]));
            const uint32_t k_conv_base = num_householder * V_dim + u * K_dim + h * key_head_dim;
            float k_sq = 0.0f;
            for (uint32_t k = tid; k < key_head_dim; k += blockDim.x) {
                const uint32_t ch = k_conv_base + k;
                const float xk = __bfloat162float(row[off_K + u * K_dim + h * key_head_dim + k]);
                __nv_bfloat16* ck_k = ckpt_conv_t ? (ckpt_conv_t + (uint64_t)ch * slen) : nullptr;
                const float ck = eng_gdp_conv_step_silu_ckpt(
                    xk, slot_conv + (uint64_t)ch * slen, conv_w + (uint64_t)ch * conv_k, conv_k, ck_k);
                s_qk[k] = ck;
                k_sq = fmaf(ck, ck, k_sq);
            }
            const float k_inv = rsqrtf(eng_gdp_block_sum64(k_sq, s_red) + M5_GDP_L2_EPS);
            for (uint32_t k = tid; k < key_head_dim; k += blockDim.x) {
                s_qk[k] *= k_inv;
            }
            const uint32_t v_conv_base = u * V_dim + h * head_dim;
            for (uint32_t v = tid; v < head_dim; v += blockDim.x) {
                const uint32_t ch = v_conv_base + v;
                const float xv = __bfloat162float(row[off_V + u * V_dim + h * head_dim + v]);
                __nv_bfloat16* ck_v = ckpt_conv_t ? (ckpt_conv_t + (uint64_t)ch * slen) : nullptr;
                s_v[v] = eng_gdp_conv_step_silu_ckpt(
                    xv, slot_conv + (uint64_t)ch * slen, conv_w + (uint64_t)ch * conv_k, conv_k, ck_v);
            }
            __syncthreads();

            const float u_decay = (u == 0u) ? decay : 1.0f;
            for (uint32_t v = tid; v < head_dim; v += blockDim.x) {
                float pred = 0.0f;
                for (uint32_t k = 0u; k < key_head_dim; ++k) {
                    pred = fmaf(s_qk[k], s_state[k * head_dim + v] * u_decay, pred);
                }
                const float delta = beta_u * (s_v[v] - pred);
                for (uint32_t k = 0u; k < key_head_dim; ++k) {
                    s_state[k * head_dim + v] = fmaf(s_state[k * head_dim + v], u_decay, s_qk[k] * delta);
                }
            }
            __syncthreads();
        }

        if (do_ckpt_t) {
            float* dst_ssm = nullptr;
            if (deep_t) {
                if (d_deep_ssm_ckpt_layer != nullptr) {
                    dst_ssm = d_deep_ssm_ckpt_layer
                            + (uint64_t)(ckpt_slot - ckpt_base_steps) * ssm_ckpt_step_stride
                            + (uint64_t)h * state_elems;
                }
            } else if (d_ssm_ckpt_layer != nullptr) {
                dst_ssm = d_ssm_ckpt_layer
                        + (uint64_t)b * ssm_ckpt_slot_stride
                        + (uint64_t)ckpt_slot * ssm_ckpt_step_stride
                        + (uint64_t)h * state_elems;
            }
            if (dst_ssm != nullptr) {
                for (uint32_t idx = tid; idx < state_elems; idx += blockDim.x) {
                    dst_ssm[idx] = s_state[idx];
                }
            }
        }

        const uint32_t q_conv_base = num_householder * (V_dim + K_dim) + h * key_head_dim;
        float q_sq = 0.0f;
        for (uint32_t k = tid; k < key_head_dim; k += blockDim.x) {
            const uint32_t ch = q_conv_base + k;
            const float xq = __bfloat162float(row[off_Q + h * key_head_dim + k]);
            __nv_bfloat16* ck_q = ckpt_conv_t ? (ckpt_conv_t + (uint64_t)ch * slen) : nullptr;
            const float cq = eng_gdp_conv_step_silu_ckpt(
                xq, slot_conv + (uint64_t)ch * slen, conv_w + (uint64_t)ch * conv_k, conv_k, ck_q);
            s_qk[k] = cq;
            q_sq = fmaf(cq, cq, q_sq);
        }
        const float q_scale = rsqrtf(eng_gdp_block_sum64(q_sq, s_red) + M5_GDP_L2_EPS) * qk_scale;
        for (uint32_t k = tid; k < key_head_dim; k += blockDim.x) {
            s_qk[k] *= q_scale;
        }
        __syncthreads();

        float z_sq = 0.0f;
        for (uint32_t v = tid; v < head_dim; v += blockDim.x) {
            float o_val = 0.0f;
            for (uint32_t k = 0u; k < key_head_dim; ++k) {
                o_val = fmaf(s_qk[k], s_state[k * head_dim + v], o_val);
            }
            const float o_bf16 = __bfloat162float(__float2bfloat16_rn(o_val));
            const float gate_v = __bfloat162float(row[h * head_dim + v]);
            const float zv     = o_bf16 * fast_silu_f32(gate_v);
            s_v[v] = zv;
            z_sq = fmaf(zv, zv, z_sq);
        }
        const float z_inv = rsqrtf(eng_gdp_block_sum64(z_sq, s_red) * inv_head_dim + norm_eps);
        __nv_bfloat16* dst = out_normed + tok_idx * V_dim + h * head_dim;
        for (uint32_t v = tid; v < head_dim; v += blockDim.x) {
            const float nw = __bfloat162float(norm_w[h * head_dim + v]);
            dst[v] = __float2bfloat16_rn(s_v[v] * z_inv * nw);
        }
        __syncthreads();
    }

    for (uint32_t idx = tid; idx < state_elems; idx += blockDim.x) {
        slot_ssm[idx] = s_state[idx];
    }
}

void launch_gdp_verify_batch(
    const __nv_bfloat16* proj_all,
    const __nv_bfloat16* conv_w,
    const float* A_log,
    const float* dt_bias,
    const __nv_bfloat16* norm_w,
    __nv_bfloat16* conv_state_pool,
    float* ssm_state_pool,
    const uint32_t* d_slot_ids,
    __nv_bfloat16* out_normed,
    uint32_t B, uint32_t K, uint32_t gdp_layer_idx,
    const M5ModelConfig& c,
    const M5MtpGdpCkptDesc& ckpt,
    cudaStream_t st)
{
    if (B == 0u || K == 0u || c.gdp_num_heads == 0u) return;

    const uint32_t ckpt_shift   = M5DecodeGraphCache::verify_ckpt_shift(B, K);
    const uint32_t need_slots   = (K >= 2u) ? (((K - 2u) >> ckpt_shift) + 1u) : 0u;
    const uint32_t eff_step_cap = (B == 1u) ? ckpt.max_steps : ckpt.base_steps;
    const bool need_deep = (B == 1u) && (need_slots > ckpt.base_steps);
    const bool has_ckpt =
        (ckpt.d_ssm_ckpts != nullptr) &&
        (B <= ckpt.max_batch) &&
        (K >= 2u) &&
        (need_slots <= eff_step_cap) &&
        (!need_deep || (ckpt.d_deep_ssm_ckpts != nullptr &&
                        (ckpt.conv_elems == 0u || ckpt.d_deep_conv_ckpts != nullptr))) &&
        (gdp_layer_idx < ckpt.num_layers);

    float* d_ssm_ckpt_layer = has_ckpt
        ? (ckpt.d_ssm_ckpts + (uint64_t)gdp_layer_idx * ckpt.ssm_elems)
        : nullptr;
    __nv_bfloat16* d_conv_ckpt_layer = (has_ckpt && ckpt.conv_elems > 0u && ckpt.d_conv_ckpts != nullptr)
        ? (ckpt.d_conv_ckpts + (uint64_t)gdp_layer_idx * ckpt.conv_elems)
        : nullptr;
    float* d_deep_ssm_ckpt_layer = (has_ckpt && need_deep && ckpt.d_deep_ssm_ckpts != nullptr)
        ? (ckpt.d_deep_ssm_ckpts + (uint64_t)gdp_layer_idx * ckpt.ssm_elems)
        : nullptr;
    __nv_bfloat16* d_deep_conv_ckpt_layer = (has_ckpt && need_deep && ckpt.conv_elems > 0u && ckpt.d_deep_conv_ckpts != nullptr)
        ? (ckpt.d_deep_conv_ckpts + (uint64_t)gdp_layer_idx * ckpt.conv_elems)
        : nullptr;
    const uint64_t ssm_step_stride  = (uint64_t)ckpt.num_layers * ckpt.ssm_elems;
    const uint64_t ssm_slot_stride  = (uint64_t)ckpt.base_steps * ssm_step_stride;
    const uint64_t conv_step_stride = (uint64_t)ckpt.num_layers * ckpt.conv_elems;
    const uint64_t conv_slot_stride = (uint64_t)ckpt.base_steps * conv_step_stride;
    const uint32_t ckpt_base_steps  = has_ckpt ? ckpt.base_steps : 0u;
    const uint32_t ckpt_max_steps   = has_ckpt ? eff_step_cap : 0u;

    const uint32_t V_dim       = c.gdp_num_heads * c.gdp_head_dim;
    const uint32_t K_dim       = c.gdp_num_heads * c.gdp_key_head_dim;
    const uint32_t conv_dim    = c.gdp_num_householder * V_dim + (c.gdp_num_householder + 1u) * K_dim;
    const uint32_t in_proj_dim = V_dim + conv_dim + (c.gdp_num_householder + 1u) * c.gdp_num_heads;

    const bool fast_shape =
        (c.gdp_key_head_dim == 128u) &&
        (c.gdp_head_dim == 64u) &&
        (c.gdp_conv_kernel == 4u) &&
        (c.gdp_num_householder == 3u) &&
        ((in_proj_dim & 3u) == 0u) &&
        (((conv_dim * 3u) & 3u) == 0u) &&
        ((((uintptr_t)ssm_state_pool) & 15u) == 0u) &&
        ((((uintptr_t)proj_all) & 7u) == 0u) &&
        ((((uintptr_t)conv_w) & 15u) == 0u) &&
        ((((uintptr_t)conv_state_pool) & 7u) == 0u) &&
        (d_ssm_ckpt_layer == nullptr ||
         ((((uintptr_t)d_ssm_ckpt_layer) & 15u) == 0u &&
          (ssm_step_stride & 3ull) == 0ull &&
          (ssm_slot_stride & 3ull) == 0ull)) &&
        (d_conv_ckpt_layer == nullptr ||
         ((((uintptr_t)d_conv_ckpt_layer) & 7u) == 0u &&
          (conv_step_stride & 3ull) == 0ull &&
          (conv_slot_stride & 3ull) == 0ull)) &&
        (d_deep_ssm_ckpt_layer == nullptr ||
         (((uintptr_t)d_deep_ssm_ckpt_layer) & 15u) == 0u) &&
        (d_deep_conv_ckpt_layer == nullptr ||
         (((uintptr_t)d_deep_conv_ckpt_layer) & 7u) == 0u);

    if (fast_shape) {
        const bool     pdl_on   = m5_pdl_enabled() && (B <= 4u);
        const uint32_t pdl_mode = pdl_on ? 1u : 0u;
        sparkles::sm121::pdl_launch(
            k_m5_gdp_verify_batch_reg32, dim3(2u, c.gdp_num_heads, B), dim3(32u), 0, st, pdl_on,
            proj_all, conv_w, A_log, dt_bias,
            conv_state_pool, ssm_state_pool, d_slot_ids, out_normed,
            B, K, c.gdp_num_heads, c.gdp_key_head_dim,
            c.gdp_has_g_clamp, c.gdp_g_clamp_value,
            d_ssm_ckpt_layer, d_conv_ckpt_layer,
            d_deep_ssm_ckpt_layer, d_deep_conv_ckpt_layer,
            ssm_slot_stride, ssm_step_stride,
            conv_slot_stride, conv_step_stride,
            ckpt_base_steps, ckpt_max_steps, ckpt_shift, pdl_mode);
        const uint32_t T_total = B * K;
        sparkles::sm121::pdl_launch(
            k_m5_gdp_verify_rms_norm_gated, dim3(c.gdp_num_heads, (T_total + 3u) >> 2), dim3(128u), 0, st, pdl_on,
            out_normed, proj_all, norm_w, T_total, c.gdp_num_heads, in_proj_dim, c.gdp_norm_eps, pdl_mode);
        return;
    }

    const size_t smem_bytes =
        ((size_t)c.gdp_key_head_dim * c.gdp_head_dim + c.gdp_key_head_dim + c.gdp_head_dim + 32u) * sizeof(float);
    k_m5_gdp_verify_batch_general<<<dim3(c.gdp_num_heads, B), 64u, smem_bytes, st>>>(
        proj_all, conv_w, A_log, dt_bias, norm_w,
        conv_state_pool, ssm_state_pool, d_slot_ids, out_normed,
        B, K, c.gdp_num_heads, c.gdp_key_head_dim, c.gdp_head_dim,
        c.gdp_conv_kernel, c.gdp_num_householder,
        c.gdp_norm_eps, c.gdp_has_g_clamp, c.gdp_g_clamp_value,
        d_ssm_ckpt_layer, d_conv_ckpt_layer,
        d_deep_ssm_ckpt_layer, d_deep_conv_ckpt_layer,
        ssm_slot_stride, ssm_step_stride,
        conv_slot_stride, conv_step_stride,
        ckpt_base_steps, ckpt_max_steps, ckpt_shift);
}

/* ============================================================================
 * Runtime .svec Activation Steering on Wide Residual Streams (R=3, Zero CALL.REL)
 *
 * Computes the collapsed mean representation h_mean[t, :] = (1/R) * sum_r streams[t, r, :],
 * projects onto each rank component U_k in FP32:
 *   delta[i] = sum_{k=0}^{rank-1} (add_scale - proj_scale * <h_mean, U_k>) * U_k[i]
 * and adds delta equally to every wide residual stream r in [0..R-1].
 * Inactive / zero-scale / untargeted-layer blocks return immediately with zero writes.
 * ============================================================================ */

template <bool RESIDUAL_FP32>
__global__ void __launch_bounds__(256) k_m5_svec_steer(
    void* __restrict__ streams,
    const uint32_t* __restrict__ d_slot_ids,
    uint32_t fixed_slot,
    uint32_t slot_cap,
    const M5SlotSteeringDev* __restrict__ d_slot_cfg,
    const M5SteerBank* __restrict__ d_bank,
    uint32_t layer_idx,
    bool is_attn,
    uint32_t R,
    float inv_R,
    uint32_t H)
{
    const uint32_t t    = blockIdx.x;
    const uint32_t slot = (d_slot_ids != nullptr) ? d_slot_ids[t] : fixed_slot;
    if (slot >= slot_cap) return;

    const M5SlotSteeringDev cfg = d_slot_cfg[slot];
    if (cfg.active == 0u || cfg.vector_id < 0 ||
        (cfg.proj_scale == 0.0f && cfg.add_scale == 0.0f)) {
        return;
    }

    const uint32_t vid = static_cast<uint32_t>(cfg.vector_id);
    if (vid >= d_bank->num_vecs || vid >= M5_STEER_MAX_VECS || layer_idx >= 64u) {
        return;
    }
    const M5SteerVecDesc& vd = d_bank->vecs[vid];
    if (vd.rank == 0u || vd.rank > sparkles::SVEC_MAX_RANK) return;

    const uint64_t lmask = is_attn ? vd.attn_layer_mask : vd.ffn_layer_mask;
    const uint64_t lbit  = 1ull << layer_idx;
    if ((lmask & lbit) == 0ull) return;

    const __nv_bfloat16* payload = is_attn ? vd.attn_data : vd.ffn_data;
    if (!payload) return;

    const uint32_t lidx = static_cast<uint32_t>(__popcll(lmask & (lbit - 1ull)));
    const uint32_t vec8 = H >> 3;
    const uint4* u4_base = reinterpret_cast<const uint4*>(
        payload + (uint64_t)lidx * (uint64_t)vd.rank * (uint64_t)H);

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    __shared__ float s_dot[sparkles::SVEC_MAX_RANK][8];

    float c0 = cfg.add_scale;
    float c1 = cfg.add_scale;
    float c2 = cfg.add_scale;
    float c3 = cfg.add_scale;

    if (cfg.proj_scale != 0.0f) {
        float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
        for (uint32_t vi = tid; vi < vec8; vi += 256u) {
            float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;
            float m4 = 0.0f, m5 = 0.0f, m6 = 0.0f, m7 = 0.0f;
            if constexpr (RESIDUAL_FP32) {
                const float4* sbase = reinterpret_cast<const float4*>(
                    static_cast<const float*>(streams) + (uint64_t)t * (uint64_t)R * (uint64_t)H);
                const uint32_t vec4 = vec8 << 1;
                for (uint32_t r = 0u; r < R; ++r) {
                    const float4 a = sbase[(uint64_t)r * vec4 + vi * 2u + 0u];
                    const float4 b = sbase[(uint64_t)r * vec4 + vi * 2u + 1u];
                    m0 += a.x; m1 += a.y; m2 += a.z; m3 += a.w;
                    m4 += b.x; m5 += b.y; m6 += b.z; m7 += b.w;
                }
            } else {
                const uint4* sbase = reinterpret_cast<const uint4*>(
                    static_cast<const __nv_bfloat16*>(streams) + (uint64_t)t * (uint64_t)R * (uint64_t)H);
                for (uint32_t r = 0u; r < R; ++r) {
                    const uint4 s = sbase[(uint64_t)r * vec8 + vi];
                    m0 += bf16x2_lo_f32(s.x); m1 += bf16x2_hi_f32(s.x);
                    m2 += bf16x2_lo_f32(s.y); m3 += bf16x2_hi_f32(s.y);
                    m4 += bf16x2_lo_f32(s.z); m5 += bf16x2_hi_f32(s.z);
                    m6 += bf16x2_lo_f32(s.w); m7 += bf16x2_hi_f32(s.w);
                }
            }
            m0 *= inv_R; m1 *= inv_R; m2 *= inv_R; m3 *= inv_R;
            m4 *= inv_R; m5 *= inv_R; m6 *= inv_R; m7 *= inv_R;

            auto dot8 = [&](const uint4& u4) -> float {
                float d = 0.0f;
                d = fmaf(m0, bf16x2_lo_f32(u4.x), d);
                d = fmaf(m1, bf16x2_hi_f32(u4.x), d);
                d = fmaf(m2, bf16x2_lo_f32(u4.y), d);
                d = fmaf(m3, bf16x2_hi_f32(u4.y), d);
                d = fmaf(m4, bf16x2_lo_f32(u4.z), d);
                d = fmaf(m5, bf16x2_hi_f32(u4.z), d);
                d = fmaf(m6, bf16x2_lo_f32(u4.w), d);
                d = fmaf(m7, bf16x2_hi_f32(u4.w), d);
                return d;
            };

            p0 += dot8(__ldg(u4_base + vi));
            if (vd.rank > 1u) p1 += dot8(__ldg(u4_base + (uint64_t)1u * vec8 + vi));
            if (vd.rank > 2u) p2 += dot8(__ldg(u4_base + (uint64_t)2u * vec8 + vi));
            if (vd.rank > 3u) p3 += dot8(__ldg(u4_base + (uint64_t)3u * vec8 + vi));
        }

        p0 = warp_sum(p0);
        if (vd.rank > 1u) p1 = warp_sum(p1);
        if (vd.rank > 2u) p2 = warp_sum(p2);
        if (vd.rank > 3u) p3 = warp_sum(p3);
        if (lane == 0u) {
            s_dot[0][warp] = p0;
            if (vd.rank > 1u) s_dot[1][warp] = p1;
            if (vd.rank > 2u) s_dot[2][warp] = p2;
            if (vd.rank > 3u) s_dot[3][warp] = p3;
        }
        __syncthreads();

        auto sum8 = [](const float* row) -> float {
            return (row[0] + row[1]) + (row[2] + row[3]) + (row[4] + row[5]) + (row[6] + row[7]);
        };
        c0 = fmaf(-cfg.proj_scale, sum8(s_dot[0]), cfg.add_scale);
        if (vd.rank > 1u) c1 = fmaf(-cfg.proj_scale, sum8(s_dot[1]), cfg.add_scale);
        if (vd.rank > 2u) c2 = fmaf(-cfg.proj_scale, sum8(s_dot[2]), cfg.add_scale);
        if (vd.rank > 3u) c3 = fmaf(-cfg.proj_scale, sum8(s_dot[3]), cfg.add_scale);
    }

    for (uint32_t vi = tid; vi < vec8; vi += 256u) {
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        float d4 = 0.0f, d5 = 0.0f, d6 = 0.0f, d7 = 0.0f;
        auto acc8 = [&](const uint4& u4, float c) {
            d0 = fmaf(c, bf16x2_lo_f32(u4.x), d0);
            d1 = fmaf(c, bf16x2_hi_f32(u4.x), d1);
            d2 = fmaf(c, bf16x2_lo_f32(u4.y), d2);
            d3 = fmaf(c, bf16x2_hi_f32(u4.y), d3);
            d4 = fmaf(c, bf16x2_lo_f32(u4.z), d4);
            d5 = fmaf(c, bf16x2_hi_f32(u4.z), d5);
            d6 = fmaf(c, bf16x2_lo_f32(u4.w), d6);
            d7 = fmaf(c, bf16x2_hi_f32(u4.w), d7);
        };
        acc8(__ldg(u4_base + vi), c0);
        if (vd.rank > 1u) acc8(__ldg(u4_base + (uint64_t)1u * vec8 + vi), c1);
        if (vd.rank > 2u) acc8(__ldg(u4_base + (uint64_t)2u * vec8 + vi), c2);
        if (vd.rank > 3u) acc8(__ldg(u4_base + (uint64_t)3u * vec8 + vi), c3);

        if constexpr (RESIDUAL_FP32) {
            float4* sbase = reinterpret_cast<float4*>(
                static_cast<float*>(streams) + (uint64_t)t * (uint64_t)R * (uint64_t)H);
            const uint32_t vec4 = vec8 << 1;
            for (uint32_t r = 0u; r < R; ++r) {
                float4 a = sbase[(uint64_t)r * vec4 + vi * 2u + 0u];
                float4 b = sbase[(uint64_t)r * vec4 + vi * 2u + 1u];
                a.x += d0; a.y += d1; a.z += d2; a.w += d3;
                b.x += d4; b.y += d5; b.z += d6; b.w += d7;
                sbase[(uint64_t)r * vec4 + vi * 2u + 0u] = a;
                sbase[(uint64_t)r * vec4 + vi * 2u + 1u] = b;
            }
        } else {
            uint4* sbase = reinterpret_cast<uint4*>(
                static_cast<__nv_bfloat16*>(streams) + (uint64_t)t * (uint64_t)R * (uint64_t)H);
            for (uint32_t r = 0u; r < R; ++r) {
                const uint4 s = sbase[(uint64_t)r * vec8 + vi];
                const uint2 lo = pack_bf16x4(make_float4(
                    bf16x2_lo_f32(s.x) + d0, bf16x2_hi_f32(s.x) + d1,
                    bf16x2_lo_f32(s.y) + d2, bf16x2_hi_f32(s.y) + d3));
                const uint2 hi = pack_bf16x4(make_float4(
                    bf16x2_lo_f32(s.z) + d4, bf16x2_hi_f32(s.z) + d5,
                    bf16x2_lo_f32(s.w) + d6, bf16x2_hi_f32(s.w) + d7));
                sbase[(uint64_t)r * vec8 + vi] = make_uint4(lo.x, lo.y, hi.x, hi.y);
            }
        }
    }
}

void launch_m5_svec_steer(
    void* d_streams,
    const uint32_t* d_slot_ids,
    uint32_t fixed_slot,
    uint32_t slot_cap,
    const M5SlotSteeringDev* d_slot_cfg,
    const M5SteerBank* d_bank,
    uint32_t layer_idx,
    bool is_attn,
    uint32_t T,
    uint32_t R,
    uint32_t H,
    bool residual_fp32,
    cudaStream_t stream)
{
    if (!d_streams || !d_slot_cfg || !d_bank || T == 0u || R == 0u ||
        H == 0u || (H & 7u) != 0u || layer_idx >= 64u) {
        return;
    }
    const float inv_R = 1.0f / static_cast<float>(R);
    if (residual_fp32) {
        k_m5_svec_steer<true><<<T, 256u, 0, stream>>>(
            d_streams, d_slot_ids, fixed_slot, slot_cap,
            d_slot_cfg, d_bank, layer_idx, is_attn, R, inv_R, H);
    } else {
        k_m5_svec_steer<false><<<T, 256u, 0, stream>>>(
            d_streams, d_slot_ids, fixed_slot, slot_cap,
            d_slot_cfg, d_bank, layer_idx, is_attn, R, inv_R, H);
    }
}

void run_attn_indexer_proj(M5Engine* eng, const M5LayerWeights& lw,
                           const __nv_bfloat16* x_norm, uint32_t T,
                           cudaStream_t st, bool k_only = false,
                           uint32_t q_row_off = 0u, uint32_t q_rows = 0u) {
    const M5ModelConfig& c = eng->cfg;
    const uint32_t T_q = (q_rows > 0u) ? q_rows : T;
    const __nv_bfloat16* x_q = x_norm + (size_t)q_row_off * c.hidden_size;
    if (lw.idx_multi_head) {
        /* Mistral 5 / DeepSeek-V3.2 multi-head DSA Lightning Indexer:
         *   q_in = LayerNorm(x_norm, q_input_norm) -> idx_q = wq_b(q_in) [T_q, H_idx * D_idx]
         *   idx_k = LayerNorm(wk(x_norm), k_norm)                        [T, D_idx]
         *   idx_w = weights_proj(x_norm)                                 [T_q, H_idx] */
        if (!k_only) {
            if (lw.idx_q_norm_w) {
                launch_layernorm_linear_bf16(x_q, lw.idx_q_norm_w, lw.idx_q_norm_b,
                                             lw.idx_q_proj, eng->d_idx_q, eng->d_idx_q_in,
                                             T_q, c.index_norm_eps, st);
            } else {
                launch_linear_bf16(x_q, lw.idx_q_proj, eng->d_idx_q, T_q, false, st);
            }
        }
        if (!k_only && q_row_off == 0u && T_q == T && T <= 32u &&
            lw.idx_k_proj.format == M5_WEIGHT_BF16 && lw.idx_w_proj.format == M5_WEIGHT_BF16 &&
            lw.idx_k_proj.cols == lw.idx_w_proj.cols) {
            launch_idx_wk_w_bf16(x_norm, lw.idx_k_proj, lw.idx_w_proj,
                                 eng->d_idx_k, eng->d_idx_w, T, st);
            if (lw.idx_k_norm_w) {
                launch_layernorm_bf16(eng->d_idx_k, lw.idx_k_norm_w, lw.idx_k_norm_b,
                                      eng->d_idx_k, T, c.index_head_dim, c.index_norm_eps, st);
            }
        } else {
            launch_linear_bf16(x_norm, lw.idx_k_proj, eng->d_idx_k, T, false, st);
            if (lw.idx_k_norm_w) {
                launch_layernorm_bf16(eng->d_idx_k, lw.idx_k_norm_w, lw.idx_k_norm_b,
                                      eng->d_idx_k, T, c.index_head_dim, c.index_norm_eps, st);
            }
            if (!k_only) {
                launch_linear_bf16(x_q, lw.idx_w_proj, eng->d_idx_w, T_q, false, st);
            }
        }
    } else {
        if (!k_only) {
            launch_linear_bf16(x_q, lw.idx_q_proj, eng->d_idx_q, T_q, false, st);
        }
        launch_linear_bf16(x_norm, lw.idx_k_proj, eng->d_idx_k, T, false, st);
    }
}

inline bool m5_l43_tail_skip_enabled() {
    static const bool enabled = []() -> bool {
        const char* env = std::getenv("SPARKLES_M5_L43_TAIL_SKIP");
        if (!env || env[0] == '\0') return true;
        return std::strcmp(env, "0") != 0 && std::strcmp(env, "false") != 0 &&
               std::strcmp(env, "FALSE") != 0 && std::strcmp(env, "off") != 0;
    }();
    return enabled;
}

inline bool m5_prefill_shared_fold_enabled() {
    static const bool enabled = []() -> bool {
        const char* env = std::getenv("SPARKLES_M5_PREFILL_SHARED_FOLD");
        if (!env || env[0] == '\0') return false;
        return std::strcmp(env, "0") != 0 && std::strcmp(env, "false") != 0 &&
               std::strcmp(env, "FALSE") != 0 && std::strcmp(env, "off") != 0;
    }();
    return enabled;
}

/* Granular dense 1-term projection mask for ablation & production selection:
 *   bit 0 (1): post-ReLU2 down projections (shared_down_proj, mlp_down_proj)
 *   bit 1 (2): RMSNorm-input up projections (shared_up_proj, mlp_up_proj)
 *   bit 2 (4): gdp_out_proj (un-normalized recurrent output; kept 2-term by default)
 *   bit 3 (8): RMSNorm-input gdp_in_proj */
inline uint32_t m5_prefill_1term_dense_mask() {
    static const uint32_t mask = []() -> uint32_t {
        if (const char* env = std::getenv("SPARKLES_M5_PREFILL_1TERM_DENSE_MASK")) {
            if (env[0] != '\0') return (uint32_t)std::strtoul(env, nullptr, 0);
        }
        return 11u; /* default: gdp_in + shared_up/down + mlp_up/down (keeps gdp_out on 2-term) */
    }();
    return mask;
}

inline bool m5_prefill_is_interior_moe_1term_layer(uint32_t l, uint32_t num_layers) {
    static const int min_l = []() -> int {
        if (const char* env = std::getenv("SPARKLES_M5_PREFILL_1TERM_MOE_MIN_LAYER")) {
            if (env[0] != '\0') return std::atoi(env);
        }
        return 0;
    }();
    static const int max_l = []() -> int {
        if (const char* env = std::getenv("SPARKLES_M5_PREFILL_1TERM_MOE_MAX_LAYER")) {
            if (env[0] != '\0') return std::atoi(env);
        }
        return -1;
    }();
    if (num_layers == 0u) return false;
    const uint32_t lo = (min_l > 0) ? (uint32_t)min_l : 0u;
    const uint32_t hi = (max_l >= 0) ? (uint32_t)max_l : (num_layers - 1u);
    return (l >= lo) && (l <= hi);
}

inline bool m5_prefill_is_interior_1term_layer(uint32_t l, uint32_t num_layers) {
    static const int min_l = []() -> int {
        if (const char* env = std::getenv("SPARKLES_M5_PREFILL_1TERM_MIN_LAYER")) {
            if (env[0] != '\0') return std::atoi(env);
        }
        return 0; /* default: L0..L42 (keeps final layer L43 on 2-term) */
    }();
    static const int max_l = []() -> int {
        if (const char* env = std::getenv("SPARKLES_M5_PREFILL_1TERM_MAX_LAYER")) {
            if (env[0] != '\0') return std::atoi(env);
        }
        return -1; /* default: num_layers - 2 (keeps final layer L43 on 2-term) */
    }();
    if (num_layers <= 2u) return false;
    const uint32_t lo = (min_l > 0) ? (uint32_t)min_l : 0u;
    const uint32_t hi = (max_l >= 0) ? (uint32_t)max_l : (num_layers - 2u);
    return (l >= lo) && (l <= hi);
}

struct M5PrefillNvfp41TermScope {
    explicit M5PrefillNvfp41TermScope(bool allow = false) {
        m5_prefill_set_nvfp4_1term_scope(allow);
        m5_prefill_set_moe_1term_scope(true);
    }
    ~M5PrefillNvfp41TermScope() {
        m5_prefill_set_nvfp4_1term_scope(false);
        m5_prefill_set_moe_1term_scope(true);
    }
    void set(bool allow) {
        m5_prefill_set_nvfp4_1term_scope(allow);
    }
    void set_moe(bool allow) {
        m5_prefill_set_moe_1term_scope(allow);
    }
};

void run_shortcut_moe_routed(M5Engine* eng, const M5LayerWeights& lw, uint32_t T, cudaStream_t st) {
    const M5ModelConfig& c = eng->cfg;
    const uint32_t H = c.hidden_size;

    launch_m5_moe_router(
        eng->d_moe_routed_in, lw.gate_w_bf16, lw.gate_w_fp32, lw.e_score_bias,
        eng->d_topk_ids, eng->d_topk_w,
        T, H, c.n_routed_experts, c.num_experts_per_tok,
        c.routed_scaling_factor, c.router_bias_space, st);

    launch_linear_bf16(eng->d_moe_routed_in, lw.fc1_latent_proj, eng->d_moe_latent_in, T, false, st);

    const bool want_fc2_norm = (c.moe_use_norm_before_up && lw.fc2_norm_w != nullptr);
    bool fused_norm_done = false;
    if (want_fc2_norm && T >= 16u && lw.experts.format == M5_WEIGHT_MXFP4) {
        fused_norm_done = try_launch_m5_routed_experts_mxfp4_prefill_tc_ex(
            eng->d_moe_latent_in, lw.experts, eng->d_topk_ids, eng->d_topk_w,
            eng->d_moe_latent_out, eng->d_moe_mid, eng->d_moe_acc,
            T, c.num_experts_per_tok, c.activation_clamp_value,
            lw.fc2_norm_w, c.rms_norm_eps, st);
    }
    if (!fused_norm_done) {
        launch_m5_routed_experts(
            eng->d_moe_latent_in, lw.experts, eng->d_topk_ids, eng->d_topk_w,
            eng->d_moe_latent_out, eng->d_moe_mid, eng->d_moe_acc,
            T, c.num_experts_per_tok, c.activation_clamp_value, st);

        if (want_fc2_norm) {
            launch_rmsnorm_bf16(eng->d_moe_latent_out, lw.fc2_norm_w, eng->d_moe_latent_out,
                                T, c.moe_latent_size, c.rms_norm_eps, st);
        }
    }
    launch_linear_bf16(eng->d_moe_latent_out, lw.fc2_latent_proj, eng->d_moe_out, T, false, st);
}

bool can_use_fused_shared_write(const M5Engine* eng, const M5LayerWeights& lw) {
    const M5ModelConfig& c = eng->cfg;
    return !(c.moe_shortcut_post_norm && lw.shortcut_post_norm_w) &&
           (c.shared_intermediate_size > 0u) &&
           (lw.shared_up_proj.data != nullptr) &&
           (lw.shared_down_proj.data != nullptr) &&
           (eng->d_shared_mid != nullptr) &&
           (eng->d_shared_out != nullptr) &&
           (eng->d_shared_out_f32 != nullptr);
}

/* Compute Shared Expert into Track A scratch (d_shared_mid -> d_shared_out_f32 or d_shared_out).
 * Strictly disjoint from Track B (moe_stream) so it overlaps routed MoE before ev_join.
 * Returns true if exact FP32 output was written to d_shared_out_f32 (0-ULP bit-exact path). */
bool run_shortcut_moe_shared_proj(M5Engine* eng, const M5LayerWeights& lw, uint32_t T, cudaStream_t st) {
    const M5ModelConfig& c = eng->cfg;
    launch_linear_bf16_relu2(eng->d_moe_shared_in, lw.shared_up_proj, eng->d_shared_mid,
                             T, c.activation_clamp_value, st);
    if (try_launch_linear_fp32_out(eng->d_shared_mid, lw.shared_down_proj, eng->d_shared_out_f32, T, st)) {
        return true;
    }
    launch_linear_bf16(eng->d_shared_mid, lw.shared_down_proj, eng->d_shared_out, T, false, st);
    return false;
}

/* Optional fused post-write WideRead+RMSNorm target(s) for layer-boundary & intra-layer fusion. */
struct M5FusedWideReadPlan {
    const float*         read_logit_a = nullptr;
    const __nv_bfloat16* norm_w_a     = nullptr;
    __nv_bfloat16*       out_a        = nullptr;
    const float*         read_logit_b = nullptr;
    const __nv_bfloat16* norm_w_b     = nullptr;
    __nv_bfloat16*       out_b        = nullptr;
    bool                 a_is_routed  = false;
    bool                 a_is_xnorm   = false;
    bool                 a_is_final   = false;
    bool                 b_is_xnorm   = false;
    bool has_a() const { return read_logit_a != nullptr && norm_w_a != nullptr && out_a != nullptr; }
    bool has_b() const { return read_logit_b != nullptr && norm_w_b != nullptr && out_b != nullptr; }
};

/* True iff writing [out_ptr, out_ptr + out_bytes) in a per-row fused CTA kernel cannot alias
 * reads from [in_ptr, in_ptr + in_bytes): either strictly disjoint, OR same_row_ok && exact
 * same [T, H] BF16 buffer (CTA t loads row t completely before __syncthreads(), stores after). */
inline bool m5_fused_out_safe(const void* out_ptr, size_t out_bytes,
                              const void* in_ptr, size_t in_bytes,
                              bool same_row_ok) {
    if (!out_ptr || !in_ptr || out_bytes == 0u || in_bytes == 0u) return true;
    const uintptr_t o0 = reinterpret_cast<uintptr_t>(out_ptr);
    const uintptr_t i0 = reinterpret_cast<uintptr_t>(in_ptr);
    if (same_row_ok && o0 == i0 && out_bytes == in_bytes) return true;
    return (o0 + out_bytes <= i0) || (i0 + in_bytes <= o0);
}

inline M5FusedWideReadPlan make_post_layer_read_plan(M5Engine* eng, uint32_t l, bool allow_fuse) {
    M5FusedWideReadPlan p{};
    if (!allow_fuse || !eng) return p;
    const M5ModelConfig& c = eng->cfg;
    if (l + 1u < c.num_hidden_layers) {
        const M5LayerWeights& nlw = eng->layers[l + 1u];
        const bool next_is_moe = (nlw.type == M5_LAYER_SHORTCUT_MOE_ATTN || nlw.type == M5_LAYER_SHORTCUT_MOE_GDP);
        if (next_is_moe) {
            p.read_logit_a = nlw.shortcut_read_logit;
            p.norm_w_a     = nlw.shortcut_input_ln_w;
            p.out_a        = eng->d_moe_routed_in;
            p.a_is_routed  = true;
            p.read_logit_b = nlw.read_logit;
            p.norm_w_b     = nlw.input_ln_w;
            p.out_b        = eng->d_x_norm;
            p.b_is_xnorm   = true;
        } else {
            p.read_logit_a = nlw.read_logit;
            p.norm_w_a     = nlw.input_ln_w;
            p.out_a        = eng->d_x_norm;
            p.a_is_xnorm   = true;
        }
    } else {
        p.read_logit_a = eng->residual_readout_logit;
        p.norm_w_a     = eng->final_norm_w;
        p.out_a        = eng->d_final_hidden;
        p.a_is_final   = true;
    }
    return p;
}

inline void apply_fused_read_flags(const M5FusedWideReadPlan& p, bool done_a, bool done_b,
                                   bool& routed_ready, bool& xnorm_ready, bool& final_ready) {
    if (done_a) {
        if (p.a_is_routed) routed_ready = true;
        if (p.a_is_xnorm)  xnorm_ready  = true;
        if (p.a_is_final)  final_ready  = true;
    }
    if (done_b && p.b_is_xnorm) {
        xnorm_ready = true;
    }
}

void run_wide_write_with_plan(M5Engine* eng,
                              const __nv_bfloat16* update_a,
                              const float* write_logit,
                              const float* retention_logit,
                              uint32_t T,
                              const M5FusedWideReadPlan& plan,
                              bool& done_a, bool& done_b,
                              cudaStream_t st) {
    const M5ModelConfig& c = eng->cfg;
    const size_t bf16_b = (size_t)T * c.hidden_size * sizeof(__nv_bfloat16);
    done_a = false;
    done_b = false;
    if (plan.has_a() && m5_fused_out_safe(plan.out_a, bf16_b, update_a, bf16_b, /*same_row_ok=*/true)) {
        const bool use_b = plan.has_b() &&
                           m5_fused_out_safe(plan.out_b, bf16_b, update_a, bf16_b, /*same_row_ok=*/true) &&
                           m5_fused_out_safe(plan.out_b, bf16_b, plan.out_a, bf16_b, /*same_row_ok=*/false);
        launch_wide_write_and_read_rmsnorm(
            eng->d_streams, update_a, write_logit, retention_logit, c.wide_max_forget,
            plan.read_logit_a, plan.norm_w_a, plan.out_a,
            use_b ? plan.read_logit_b : nullptr,
            use_b ? plan.norm_w_b : nullptr,
            use_b ? plan.out_b : nullptr,
            T, c.wide_streams, c.hidden_size, c.rms_norm_eps, c.residual_in_fp32, st);
        done_a = true;
        done_b = use_b;
        return;
    }
    launch_wide_write(eng->d_streams, update_a, write_logit, retention_logit, c.wide_max_forget,
                      T, c.wide_streams, c.hidden_size, c.residual_in_fp32, st);
}

void run_shortcut_moe_fused_write(M5Engine* eng, const M5LayerWeights& lw, uint32_t T,
                                  bool shared_is_f32, cudaStream_t st,
                                  const M5FusedWideReadPlan* plan = nullptr,
                                  bool* done_a_out = nullptr, bool* done_b_out = nullptr) {
    const M5ModelConfig& c = eng->cfg;
    const size_t bf16_b = (size_t)T * c.hidden_size * sizeof(__nv_bfloat16);
    const size_t f32_b  = (size_t)T * c.hidden_size * sizeof(float);
    bool done_a = false, done_b = false;
    if (shared_is_f32) {
        if (plan && plan->has_a() &&
            m5_fused_out_safe(plan->out_a, bf16_b, eng->d_moe_out, bf16_b, /*same_row_ok=*/true) &&
            m5_fused_out_safe(plan->out_a, bf16_b, eng->d_shared_out_f32, f32_b, /*same_row_ok=*/false)) {
            const bool use_b = plan->has_b() &&
                               m5_fused_out_safe(plan->out_b, bf16_b, eng->d_moe_out, bf16_b, /*same_row_ok=*/true) &&
                               m5_fused_out_safe(plan->out_b, bf16_b, eng->d_shared_out_f32, f32_b, /*same_row_ok=*/false) &&
                               m5_fused_out_safe(plan->out_b, bf16_b, plan->out_a, bf16_b, /*same_row_ok=*/false);
            launch_wide_write_add_f32_and_read_rmsnorm(
                eng->d_streams, eng->d_moe_out, eng->d_shared_out_f32,
                lw.moe_write_logit, lw.moe_retention_logit, c.wide_max_forget,
                plan->read_logit_a, plan->norm_w_a, plan->out_a,
                use_b ? plan->read_logit_b : nullptr,
                use_b ? plan->norm_w_b : nullptr,
                use_b ? plan->out_b : nullptr,
                T, c.wide_streams, c.hidden_size, c.rms_norm_eps, c.residual_in_fp32, st);
            done_a = true;
            done_b = use_b;
        } else {
            launch_wide_write_add_f32(eng->d_streams, eng->d_moe_out, eng->d_shared_out_f32,
                                      lw.moe_write_logit, lw.moe_retention_logit, c.wide_max_forget,
                                      T, c.wide_streams, c.hidden_size, c.residual_in_fp32, st);
        }
    } else {
        if (plan && plan->has_a() &&
            m5_fused_out_safe(plan->out_a, bf16_b, eng->d_moe_out, bf16_b, /*same_row_ok=*/true) &&
            m5_fused_out_safe(plan->out_a, bf16_b, eng->d_shared_out, bf16_b, /*same_row_ok=*/true)) {
            const bool use_b = plan->has_b() &&
                               m5_fused_out_safe(plan->out_b, bf16_b, eng->d_moe_out, bf16_b, /*same_row_ok=*/true) &&
                               m5_fused_out_safe(plan->out_b, bf16_b, eng->d_shared_out, bf16_b, /*same_row_ok=*/true) &&
                               m5_fused_out_safe(plan->out_b, bf16_b, plan->out_a, bf16_b, /*same_row_ok=*/false);
            launch_wide_write_add_and_read_rmsnorm(
                eng->d_streams, eng->d_moe_out, eng->d_shared_out,
                lw.moe_write_logit, lw.moe_retention_logit, c.wide_max_forget,
                plan->read_logit_a, plan->norm_w_a, plan->out_a,
                use_b ? plan->read_logit_b : nullptr,
                use_b ? plan->norm_w_b : nullptr,
                use_b ? plan->out_b : nullptr,
                T, c.wide_streams, c.hidden_size, c.rms_norm_eps, c.residual_in_fp32, st);
            done_a = true;
            done_b = use_b;
        } else {
            launch_wide_write_add(eng->d_streams, eng->d_moe_out, eng->d_shared_out,
                                  lw.moe_write_logit, lw.moe_retention_logit, c.wide_max_forget,
                                  T, c.wide_streams, c.hidden_size, c.residual_in_fp32, st);
        }
    }
    if (done_a_out) *done_a_out = done_a;
    if (done_b_out) *done_b_out = done_b;
}

void run_shortcut_moe_shared_finish(M5Engine* eng, const M5LayerWeights& lw, uint32_t T, cudaStream_t st,
                                    const M5FusedWideReadPlan* plan = nullptr,
                                    bool* done_a_out = nullptr, bool* done_b_out = nullptr,
                                    bool interior_1term = false) {
    const M5ModelConfig& c = eng->cfg;
    const uint32_t H = c.hidden_size;
    const uint32_t dmask = m5_prefill_1term_dense_mask();

    m5_prefill_set_nvfp4_1term_scope(interior_1term && ((dmask & 2u) != 0u));
    launch_linear_bf16_relu2(eng->d_moe_shared_in, lw.shared_up_proj, eng->d_moe_mid,
                             T, c.activation_clamp_value, st);
    m5_prefill_set_nvfp4_1term_scope(interior_1term && ((dmask & 1u) != 0u));

    /* Prefill Shared-Expert Add Fold into WideWrite:
     * Once shared_up_proj finishes reading d_moe_shared_in, reuse dead d_moe_shared_in
     * as non-accumulating shared_down_proj output and fold (d_moe_out + d_moe_shared_in)
     * directly into launch_wide_write_add_and_read_rmsnorm, eliminating the full-tensor
     * read-modify-write pass in shared_down_proj while keeping out_a/out_b fusion intact. */
    const size_t bf16_b = (size_t)T * H * sizeof(__nv_bfloat16);
    const size_t mid_b  = (size_t)T * c.shared_intermediate_size * sizeof(__nv_bfloat16);
    const bool can_fold_ww = m5_prefill_shared_fold_enabled() &&
                             (T >= 64u) &&
                             !(c.moe_shortcut_post_norm && lw.shortcut_post_norm_w) &&
                             (eng->d_moe_shared_in != nullptr) &&
                             m5_fused_out_safe(eng->d_moe_shared_in, bf16_b, eng->d_moe_out, bf16_b, /*same_row_ok=*/false) &&
                             m5_fused_out_safe(eng->d_moe_shared_in, bf16_b, eng->d_moe_mid, mid_b, /*same_row_ok=*/false) &&
                             (!plan || !plan->has_a() ||
                              m5_fused_out_safe(plan->out_a, bf16_b, eng->d_moe_shared_in, bf16_b, /*same_row_ok=*/true)) &&
                             (!plan || !plan->has_b() ||
                              m5_fused_out_safe(plan->out_b, bf16_b, eng->d_moe_shared_in, bf16_b, /*same_row_ok=*/true));
    if (can_fold_ww) {
        launch_linear_bf16(eng->d_moe_mid, lw.shared_down_proj, eng->d_moe_shared_in, T, /*accumulate=*/false, st);
        bool done_a = false, done_b = false;
        if (plan && plan->has_a() &&
            m5_fused_out_safe(plan->out_a, bf16_b, eng->d_moe_out, bf16_b, /*same_row_ok=*/true)) {
            const bool use_b = plan->has_b() &&
                               m5_fused_out_safe(plan->out_b, bf16_b, eng->d_moe_out, bf16_b, /*same_row_ok=*/true) &&
                               m5_fused_out_safe(plan->out_b, bf16_b, plan->out_a, bf16_b, /*same_row_ok=*/false);
            launch_wide_write_add_and_read_rmsnorm(
                eng->d_streams, eng->d_moe_out, eng->d_moe_shared_in,
                lw.moe_write_logit, lw.moe_retention_logit, c.wide_max_forget,
                plan->read_logit_a, plan->norm_w_a, plan->out_a,
                use_b ? plan->read_logit_b : nullptr,
                use_b ? plan->norm_w_b : nullptr,
                use_b ? plan->out_b : nullptr,
                T, c.wide_streams, H, c.rms_norm_eps, c.residual_in_fp32, st);
            done_a = true;
            done_b = use_b;
        } else {
            launch_wide_write_add(eng->d_streams, eng->d_moe_out, eng->d_moe_shared_in,
                                  lw.moe_write_logit, lw.moe_retention_logit, c.wide_max_forget,
                                  T, c.wide_streams, H, c.residual_in_fp32, st);
        }
        if (done_a_out) *done_a_out = done_a;
        if (done_b_out) *done_b_out = done_b;
        return;
    }

    launch_linear_bf16(eng->d_moe_mid, lw.shared_down_proj, eng->d_moe_out, T, /*accumulate=*/true, st);

    if (c.moe_shortcut_post_norm && lw.shortcut_post_norm_w) {
        launch_rmsnorm_bf16(eng->d_moe_out, lw.shortcut_post_norm_w, eng->d_moe_out,
                            T, H, c.rms_norm_eps, st);
    }
    bool done_a = false, done_b = false;
    if (plan && plan->has_a()) {
        run_wide_write_with_plan(eng, eng->d_moe_out, lw.moe_write_logit, lw.moe_retention_logit,
                                 T, *plan, done_a, done_b, st);
    } else {
        launch_wide_write(eng->d_streams, eng->d_moe_out,
                          lw.moe_write_logit, lw.moe_retention_logit, c.wide_max_forget,
                          T, c.wide_streams, H, c.residual_in_fp32, st);
    }
    if (done_a_out) *done_a_out = done_a;
    if (done_b_out) *done_b_out = done_b;
}

/* Fork-Join Shortcut MoE tail: run Shared Expert on Track A (st) concurrently with Routed MoE
 * on Track B (moe_st), join only right before the fused dual-input wide-residual write.
 * Preserves the c.moe_shortcut_post_norm == true path untouched via run_shortcut_moe_shared_finish. */
void run_shortcut_moe_fork_join_finish(M5Engine* eng, const M5LayerWeights& lw, uint32_t T,
                                       cudaStream_t st, cudaStream_t moe_st, cudaEvent_t ev_join,
                                       bool shared_in_ready = false,
                                       const M5FusedWideReadPlan* plan = nullptr,
                                       bool* done_a_out = nullptr, bool* done_b_out = nullptr) {
    const M5ModelConfig& c = eng->cfg;
    if (!shared_in_ready) {
        launch_wide_read_rmsnorm(eng->d_streams, lw.moe_read_logit, lw.pre_moe_ln_w,
                                 eng->d_moe_shared_in, T, c.wide_streams, c.hidden_size,
                                 c.rms_norm_eps, c.residual_in_fp32, st);
    }
    if (can_use_fused_shared_write(eng, lw)) {
        const bool shared_f32 = run_shortcut_moe_shared_proj(eng, lw, T, st);
        cudaEventRecord(ev_join, moe_st);
        cudaStreamWaitEvent(st, ev_join, 0);
        run_shortcut_moe_fused_write(eng, lw, T, shared_f32, st, plan, done_a_out, done_b_out);
    } else {
        cudaEventRecord(ev_join, moe_st);
        cudaStreamWaitEvent(st, ev_join, 0);
        run_shortcut_moe_shared_finish(eng, lw, T, st, plan, done_a_out, done_b_out);
    }
}

void run_shortcut_moe(M5Engine* eng, const M5LayerWeights& lw, uint32_t T, cudaStream_t st,
                      bool force_unfused = false, bool shared_in_ready = false,
                      const M5FusedWideReadPlan* plan = nullptr,
                      bool* done_a_out = nullptr, bool* done_b_out = nullptr,
                      bool interior_1term = false) {
    const M5ModelConfig& c = eng->cfg;
    run_shortcut_moe_routed(eng, lw, T, st);
    if (!shared_in_ready) {
        launch_wide_read_rmsnorm(eng->d_streams, lw.moe_read_logit, lw.pre_moe_ln_w,
                                 eng->d_moe_shared_in, T, c.wide_streams, c.hidden_size,
                                 c.rms_norm_eps, c.residual_in_fp32, st);
    }
    /* Single-stream prefill (T >= 8) uses Tensor Core OMMA/cuBLASLt where hiding the BF16 add in the
     * GEMM epilogue (accumulate=true) avoids an extra 24 MiB read in bandwidth-bound wide_write.
     * For small T < 8, 0-ULP FP32 dual-input wide_write eliminates accumulate=true RMW cleanly. */
    const bool use_fused = !force_unfused && can_use_fused_shared_write(eng, lw) && (T < 8u);
    if (use_fused) {
        const bool shared_f32 = run_shortcut_moe_shared_proj(eng, lw, T, st);
        run_shortcut_moe_fused_write(eng, lw, T, shared_f32, st, plan, done_a_out, done_b_out);
    } else {
        run_shortcut_moe_shared_finish(eng, lw, T, st, plan, done_a_out, done_b_out, interior_1term);
    }
}

bool engine_has_sdsa_layers(const M5Engine* eng) {
    if (!eng || eng->cfg.index_topk == 0u) return false;
    for (const M5LayerWeights& lw : eng->layers) {
        if ((lw.type == M5_LAYER_FULL_ATTN || lw.type == M5_LAYER_SHORTCUT_MOE_ATTN) && lw.has_indexer) {
            return true;
        }
    }
    return false;
}

bool ensure_decode_graph_resources(M5Engine* eng) {
    if (!eng) return false;
    M5DecodeGraphCache& gc = eng->decode_graphs;
    if (!gc.capture_stream) {
        if (cudaStreamCreateWithFlags(&gc.capture_stream, cudaStreamNonBlocking) != cudaSuccess) {
            cudaGetLastError();
            gc.capture_stream = nullptr;
            return false;
        }
    }
    if (!gc.moe_stream) {
        if (cudaStreamCreateWithFlags(&gc.moe_stream, cudaStreamNonBlocking) != cudaSuccess) {
            cudaGetLastError();
            gc.moe_stream = nullptr;
        }
    }
    if (!gc.ev_fork) {
        if (cudaEventCreateWithFlags(&gc.ev_fork, cudaEventDisableTiming) != cudaSuccess) {
            cudaGetLastError();
            gc.ev_fork = nullptr;
        }
    }
    if (!gc.ev_join) {
        if (cudaEventCreateWithFlags(&gc.ev_join, cudaEventDisableTiming) != cudaSuccess) {
            cudaGetLastError();
            gc.ev_join = nullptr;
        }
    }
    const uint32_t need = std::max(1u, eng->opts.max_batch);
    if (gc.pinned_cap < need) {
        if (gc.h_token_ids)  { cudaFreeHost(gc.h_token_ids);  gc.h_token_ids  = nullptr; }
        if (gc.h_slot_ids)   { cudaFreeHost(gc.h_slot_ids);   gc.h_slot_ids   = nullptr; }
        if (gc.h_positions)  { cudaFreeHost(gc.h_positions);  gc.h_positions  = nullptr; }
        if (gc.h_seq_lens)   { cudaFreeHost(gc.h_seq_lens);   gc.h_seq_lens   = nullptr; }
        if (gc.h_sampling)   { cudaFreeHost(gc.h_sampling);   gc.h_sampling   = nullptr; }
        if (gc.h_out_tokens) { cudaFreeHost(gc.h_out_tokens); gc.h_out_tokens = nullptr; }
        gc.pinned_cap = 0u;
        const bool ok =
            (cudaMallocHost(&gc.h_token_ids,  (size_t)need * sizeof(int32_t))          == cudaSuccess) &&
            (cudaMallocHost(&gc.h_slot_ids,   (size_t)need * sizeof(uint32_t))         == cudaSuccess) &&
            (cudaMallocHost(&gc.h_positions,  (size_t)need * sizeof(uint32_t))         == cudaSuccess) &&
            (cudaMallocHost(&gc.h_seq_lens,   (size_t)need * sizeof(uint32_t))         == cudaSuccess) &&
            (cudaMallocHost(&gc.h_sampling,   (size_t)need * sizeof(M5SamplingParams)) == cudaSuccess) &&
            (cudaMallocHost(&gc.h_out_tokens, (size_t)need * sizeof(int32_t))          == cudaSuccess);
        if (!ok) {
            cudaGetLastError();
            if (gc.h_token_ids)  { cudaFreeHost(gc.h_token_ids);  gc.h_token_ids  = nullptr; }
            if (gc.h_slot_ids)   { cudaFreeHost(gc.h_slot_ids);   gc.h_slot_ids   = nullptr; }
            if (gc.h_positions)  { cudaFreeHost(gc.h_positions);  gc.h_positions  = nullptr; }
            if (gc.h_seq_lens)   { cudaFreeHost(gc.h_seq_lens);   gc.h_seq_lens   = nullptr; }
            if (gc.h_sampling)   { cudaFreeHost(gc.h_sampling);   gc.h_sampling   = nullptr; }
            if (gc.h_out_tokens) { cudaFreeHost(gc.h_out_tokens); gc.h_out_tokens = nullptr; }
            return false;
        }
        gc.pinned_cap = need;
    }
    if (!gc.d_verify_meta) {
        if (cudaMalloc(&gc.d_verify_meta, M5DecodeGraphCache::VERIFY_META_WORDS * sizeof(uint32_t)) != cudaSuccess) {
            cudaGetLastError();
            gc.d_verify_meta = nullptr;
        } else {
            cudaMemset(gc.d_verify_meta, 0, M5DecodeGraphCache::VERIFY_META_WORDS * sizeof(uint32_t));
        }
    }
    if (!gc.h_verify_meta) {
        if (cudaMallocHost(&gc.h_verify_meta, M5DecodeGraphCache::VERIFY_META_WORDS * sizeof(uint32_t)) != cudaSuccess) {
            cudaGetLastError();
            gc.h_verify_meta = nullptr;
        } else {
            std::memset(gc.h_verify_meta, 0, M5DecodeGraphCache::VERIFY_META_WORDS * sizeof(uint32_t));
        }
    }
    if (!gc.h_verify_toks) {
        if (cudaMallocHost(&gc.h_verify_toks, M5DecodeGraphCache::MAX_VERIFY_T * sizeof(int32_t)) != cudaSuccess) {
            cudaGetLastError();
            gc.h_verify_toks = nullptr;
        } else {
            std::memset(gc.h_verify_toks, 0, M5DecodeGraphCache::MAX_VERIFY_T * sizeof(int32_t));
        }
    }
    return true;
}

/* Enqueue one complete B-slot decode step (embed -> all layers -> final norm -> slot_hidden ->
 * lm_head -> last_logits -> sampler) reading all dynamic inputs from device-resident buffers.
 * When moe_st/ev_fork/ev_join are provided, Shortcut MoE layers overlap the independent routed
 * MoE branch concurrently with the GDP/Attention mixer in a fork-join CUDA Graph DAG. */
void enqueue_decode_step(M5Engine* eng, uint32_t B, bool use_sparse_sdsa, cudaStream_t st,
                         cudaStream_t moe_st = nullptr,
                         cudaEvent_t ev_fork = nullptr,
                         cudaEvent_t ev_join = nullptr,
                         M5LmHeadMode lm_mode = M5LmHeadMode::kExactFull,
                         bool apply_vocab_mask = false) {
    const M5ModelConfig& c = eng->cfg;
    const uint32_t H = c.hidden_size;
    const uint32_t R = c.wide_streams;
    const uint32_t q_dim = c.num_attention_heads * c.head_dim;
    const bool allow_fork = (moe_st != nullptr && ev_fork != nullptr && ev_join != nullptr);
    const bool steer_ready = eng->steer_bank_ready && eng->d_steer_bank && eng->d_slot_steering;

    launch_embed_to_wide_streams(eng->embed_tokens, eng->d_token_ids, eng->d_streams,
                                 B, R, H, c.residual_in_fp32, st);

    bool routed_in_ready = false;
    bool x_norm_ready    = false;
    bool final_h_ready   = false;
    const size_t row_bf16_b = (size_t)B * H * sizeof(__nv_bfloat16);

    for (uint32_t l = 0u; l < c.num_hidden_layers; ++l) {
        const M5LayerWeights& lw = eng->layers[l];
        const bool is_moe = (lw.type == M5_LAYER_SHORTCUT_MOE_ATTN || lw.type == M5_LAYER_SHORTCUT_MOE_GDP);
        const bool forked = is_moe && allow_fork;

        if (is_moe) {
            if (!routed_in_ready) {
                launch_wide_read_rmsnorm(eng->d_streams, lw.shortcut_read_logit, lw.shortcut_input_ln_w,
                                         eng->d_moe_routed_in, B, R, H, c.rms_norm_eps, c.residual_in_fp32, st);
            }
            routed_in_ready = false;
            if (forked) {
                cudaEventRecord(ev_fork, st);
                cudaStreamWaitEvent(moe_st, ev_fork, 0);
                run_shortcut_moe_routed(eng, lw, B, moe_st);
            }
        }
        if (!x_norm_ready) {
            launch_wide_read_rmsnorm(eng->d_streams, lw.read_logit, lw.input_ln_w,
                                     eng->d_x_norm, B, R, H, c.rms_norm_eps, c.residual_in_fp32, st);
        }
        x_norm_ready = false;

        if (lw.type == M5_LAYER_GDP || lw.type == M5_LAYER_SHORTCUT_MOE_GDP) {
            const uint32_t g = lw.gdp_idx;
            launch_linear_bf16(eng->d_x_norm, lw.gdp_in_proj, eng->d_mixer_proj, B, false, st);
            launch_gdp_decode_batch(
                eng->d_mixer_proj, lw.gdp_conv_w, lw.gdp_A_log, lw.gdp_dt_bias, lw.gdp_norm_w,
                eng->gdp_conv_states[g], eng->gdp_ssm_states[g], eng->d_slot_ids,
                eng->d_mixer_tmp, B, 1u,
                c.gdp_num_heads, c.gdp_key_head_dim, c.gdp_head_dim,
                c.gdp_conv_kernel, c.gdp_num_householder,
                c.gdp_norm_eps, c.gdp_has_g_clamp, c.gdp_g_clamp_value, st);
            launch_linear_bf16(eng->d_mixer_tmp, lw.gdp_out_proj, eng->d_mixer_out, B, false, st);
        } else if (lw.type == M5_LAYER_FULL_ATTN || lw.type == M5_LAYER_SHORTCUT_MOE_ATTN) {
            const uint32_t a = lw.attn_idx;
            if (lw.fused_qkv) {
                launch_linear_bf16(eng->d_x_norm, lw.qkv_proj, eng->d_mixer_proj, B, false, st);
                launch_split_qkv(eng->d_mixer_proj, eng->d_q_buf, eng->d_k_buf, eng->d_v_buf, B, q_dim, c.head_dim, st);
            } else {
                launch_linear_bf16(eng->d_x_norm, lw.q_proj, eng->d_q_buf, B, false, st);
                launch_linear_bf16(eng->d_x_norm, lw.k_proj, eng->d_k_buf, B, false, st);
                launch_linear_bf16(eng->d_x_norm, lw.v_proj, eng->d_v_buf, B, false, st);
            }
            const bool layer_has_sdsa = (c.index_topk > 0u && lw.has_indexer);
            const bool run_sparse     = layer_has_sdsa && use_sparse_sdsa;
            if (layer_has_sdsa) {
                /* When all slots have ctx <= index_topk, still populate idx_k cache for future
                 * sparse steps while skipping unused idx_q / idx_w projections and Top-K selection. */
                run_attn_indexer_proj(eng, lw, eng->d_x_norm, B, st, /*k_only=*/!run_sparse);
            }
            launch_kv_write_decode_batch_ex(
                eng->d_k_buf, eng->d_v_buf, layer_has_sdsa ? eng->d_idx_k : nullptr,
                eng->k_pools[a], eng->v_pools[a],
                eng->kv_fp8 ? eng->k_scale_pools[a] : nullptr,
                eng->kv_fp8 ? eng->v_scale_pools[a] : nullptr,
                layer_has_sdsa ? eng->idx_k_pools[a] : nullptr,
                (layer_has_sdsa && eng->idx_fp8) ? eng->idx_k_scale_pools[a] : nullptr,
                eng->d_page_tables, eng->d_slot_ids, eng->d_positions,
                B, eng->max_pages_per_seq, M5_KV_PAGE_TOKENS,
                c.head_dim, c.index_head_dim, eng->kv_fp8, eng->idx_fp8, st);
            if (run_sparse) {
                launch_sdsa_select_topk_decode_batch_ex(
                    eng->d_idx_q, eng->idx_k_pools[a],
                    eng->idx_fp8 ? eng->idx_k_scale_pools[a] : nullptr,
                    lw.idx_multi_head ? eng->d_idx_w : nullptr,
                    eng->d_page_tables, eng->d_slot_ids, eng->d_seq_lens,
                    B, eng->max_pages_per_seq, eng->opts.max_ctx,
                    M5_KV_PAGE_TOKENS, lw.idx_n_heads, c.index_head_dim, c.index_topk,
                    eng->d_sdsa_scores, eng->d_sdsa_topk, eng->d_sdsa_counts,
                    eng->idx_fp8, st);
            }
            launch_nope_mqa_decode_batch(
                eng->d_q_buf, eng->k_pools[a], eng->v_pools[a],
                eng->kv_fp8 ? eng->k_scale_pools[a] : nullptr,
                eng->kv_fp8 ? eng->v_scale_pools[a] : nullptr,
                eng->d_page_tables, eng->d_slot_ids, eng->d_seq_lens,
                run_sparse ? eng->d_sdsa_topk : nullptr,
                run_sparse ? eng->d_sdsa_counts : nullptr,
                eng->d_mixer_tmp, B, eng->max_pages_per_seq,
                c.num_attention_heads, c.head_dim, M5_KV_PAGE_TOKENS, c.index_topk,
                1.0f / std::sqrt((float)c.head_dim), eng->kv_fp8, st);
            launch_linear_bf16(eng->d_mixer_tmp, lw.o_proj, eng->d_mixer_out, B, false, st);
        } else if (lw.type == M5_LAYER_MLP) {
            launch_linear_bf16_relu2(eng->d_x_norm, lw.mlp_up_proj, eng->d_moe_mid,
                                     B, c.activation_clamp_value, st);
            launch_linear_bf16(eng->d_moe_mid, lw.mlp_down_proj, eng->d_mixer_out, B, false, st);
        }

        const bool steer_attn = steer_ready && l < 64u && ((eng->h_steer_bank.union_attn_mask >> l) & 1ULL);
        const bool steer_ffn  = steer_ready && l < 64u && ((eng->h_steer_bank.union_ffn_mask >> l) & 1ULL);

        if (is_moe) {
            bool shared_in_ready = false;
            if (!steer_attn && m5_fused_out_safe(eng->d_moe_shared_in, row_bf16_b, eng->d_mixer_out, row_bf16_b, true)) {
                launch_wide_write_and_read_rmsnorm(
                    eng->d_streams, eng->d_mixer_out,
                    lw.write_logit, lw.retention_logit, c.wide_max_forget,
                    lw.moe_read_logit, lw.pre_moe_ln_w, eng->d_moe_shared_in,
                    nullptr, nullptr, nullptr,
                    B, R, H, c.rms_norm_eps, c.residual_in_fp32, st);
                shared_in_ready = true;
            } else {
                launch_wide_write(eng->d_streams, eng->d_mixer_out,
                                  lw.write_logit, lw.retention_logit, c.wide_max_forget,
                                  B, R, H, c.residual_in_fp32, st);
                if (steer_attn) {
                    launch_m5_svec_steer(eng->d_streams, eng->d_slot_ids, 0u, eng->steer_slot_cap,
                                         eng->d_slot_steering, eng->d_steer_bank,
                                         l, /*is_attn=*/true, B, R, H, c.residual_in_fp32, st);
                }
            }
            const M5FusedWideReadPlan post_plan = make_post_layer_read_plan(eng, l, /*allow_fuse=*/!steer_ffn);
            bool done_a = false, done_b = false;
            if (forked) {
                run_shortcut_moe_fork_join_finish(eng, lw, B, st, moe_st, ev_join,
                                                  shared_in_ready, &post_plan, &done_a, &done_b);
            } else {
                run_shortcut_moe(eng, lw, B, st, false, shared_in_ready, &post_plan, &done_a, &done_b);
            }
            apply_fused_read_flags(post_plan, done_a, done_b, routed_in_ready, x_norm_ready, final_h_ready);
            if (steer_ffn) {
                launch_m5_svec_steer(eng->d_streams, eng->d_slot_ids, 0u, eng->steer_slot_cap,
                                     eng->d_slot_steering, eng->d_steer_bank,
                                     l, /*is_attn=*/false, B, R, H, c.residual_in_fp32, st);
            }
        } else {
            const M5FusedWideReadPlan post_plan = make_post_layer_read_plan(eng, l, /*allow_fuse=*/(!steer_attn && !steer_ffn));
            bool done_a = false, done_b = false;
            run_wide_write_with_plan(eng, eng->d_mixer_out, lw.write_logit, lw.retention_logit,
                                     B, post_plan, done_a, done_b, st);
            apply_fused_read_flags(post_plan, done_a, done_b, routed_in_ready, x_norm_ready, final_h_ready);
            if (steer_attn) {
                launch_m5_svec_steer(eng->d_streams, eng->d_slot_ids, 0u, eng->steer_slot_cap,
                                     eng->d_slot_steering, eng->d_steer_bank,
                                     l, /*is_attn=*/true, B, R, H, c.residual_in_fp32, st);
            }
            if (steer_ffn) {
                launch_m5_svec_steer(eng->d_streams, eng->d_slot_ids, 0u, eng->steer_slot_cap,
                                     eng->d_slot_steering, eng->d_steer_bank,
                                     l, /*is_attn=*/false, B, R, H, c.residual_in_fp32, st);
            }
        }
    }

    if (!final_h_ready) {
        launch_wide_read_rmsnorm(eng->d_streams, eng->residual_readout_logit, eng->final_norm_w,
                                 eng->d_final_hidden, B, R, H, c.rms_norm_eps, c.residual_in_fp32, st);
    }

    launch_scatter_slot_hidden(eng->d_final_hidden, eng->d_slot_hidden, eng->d_slot_ids, B, H, st, eng->opts.max_batch);
    if (eng->mtp && m5_mtp_is_ready(eng->mtp)) {
        if (__nv_bfloat16* mtp_sh = m5_mtp_slot_hidden_ptr(eng->mtp)) {
            launch_scatter_slot_hidden(eng->d_final_hidden, mtp_sh, eng->d_slot_ids, B, H, st, eng->opts.max_batch);
        }
    }
    if (lm_mode == M5LmHeadMode::kQ2Greedy) {
        enqueue_lm_head_q2_greedy(eng, eng->d_final_hidden, B, st);
    } else if (lm_mode == M5LmHeadMode::kExactStoch) {
        enqueue_lm_head_exact_stoch_sample(eng, eng->d_final_hidden, B, st);
    } else {
        launch_lm_head_fp32(eng->d_final_hidden, eng->lm_head, eng->d_logits, B, st);
        launch_scatter_slot_logits(eng->d_logits, eng->d_last_logits, eng->d_slot_ids, B, c.vocab_size, st, eng->opts.max_batch);
        if (apply_vocab_mask && eng->d_vocab_masks && eng->d_vocab_mask_active) {
            launch_apply_vocab_bitmask(eng->d_logits, eng->d_vocab_masks, eng->d_vocab_mask_active,
                                       eng->d_slot_ids, B, c.vocab_size, eng->vocab_mask_words, st);
        }
        launch_sample_tokens(eng->d_logits, B, c.vocab_size, eng->d_sampling, eng->d_out_tokens, st,
                             eng->d_seen_mask, eng->d_slot_ids, eng->seen_mask_words);
    }
}

bool ensure_decode_graph(M5Engine* eng, uint32_t B, bool use_sparse_sdsa, M5LmHeadMode lm_mode = M5LmHeadMode::kExactFull) {
    if (!eng || !eng->opts.use_cuda_graph || B == 0u || B > M5DecodeGraphCache::MAX_GRAPH_B) return false;
    if (lm_mode == M5LmHeadMode::kQ2Greedy && (!eng->q2_lm_head || !eng->q2_lm_head->ready || B > eng->q2_lm_head->max_T)) {
        return false;
    }
    if (lm_mode == M5LmHeadMode::kExactStoch && (!m5_has_exact_stoch_screen(eng) || B > eng->q2_lm_head->stoch_max_T)) {
        return false;
    }
    const int mode = use_sparse_sdsa ? 1 : 0;
    M5DecodeGraphSlot& slot = (lm_mode == M5LmHeadMode::kQ2Greedy)
        ? eng->decode_graphs.decode_q2[mode][B]
        : ((lm_mode == M5LmHeadMode::kExactStoch)
               ? eng->q2_lm_head->decode_stoch[mode][B]
               : eng->decode_graphs.decode[mode][B]);
    if (slot.exec)   return true;
    if (slot.failed) return false;

    if (!ensure_decode_graph_resources(eng)) {
        slot.failed = true;
        return false;
    }

    cudaStream_t cap_st = eng->decode_graphs.capture_stream;
    if (cudaStreamBeginCapture(cap_st, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        cudaGetLastError();
        slot.failed = true;
        return false;
    }

    enqueue_decode_step(eng, B, use_sparse_sdsa, cap_st,
                        eng->decode_graphs.moe_stream,
                        eng->decode_graphs.ev_fork,
                        eng->decode_graphs.ev_join,
                        lm_mode);

    const cudaError_t ce = cudaStreamEndCapture(cap_st, &slot.graph);
    const char* mode_tag = (lm_mode == M5LmHeadMode::kQ2Greedy)
        ? "-Q2" : ((lm_mode == M5LmHeadMode::kExactStoch) ? "-Stoch" : "");
    if (ce != cudaSuccess || !slot.graph) {
        if (slot.graph) { cudaGraphDestroy(slot.graph); slot.graph = nullptr; }
        cudaGetLastError();
        slot.failed = true;
        std::fprintf(stderr, "[m5_engine] Decode%s CUDA Graph capture failed for B=%u (%s); using eager fallback\n",
                     mode_tag, B, use_sparse_sdsa ? "sparse" : "dense");
        return false;
    }

    const cudaError_t ie = cudaGraphInstantiate(&slot.exec, slot.graph, 0);
    cudaGraphDestroy(slot.graph);
    slot.graph = nullptr;
    if (ie != cudaSuccess || !slot.exec) {
        slot.exec   = nullptr;
        cudaGetLastError();
        slot.failed = true;
        std::fprintf(stderr, "[m5_engine] Decode%s CUDA Graph instantiate failed for B=%u (%s); using eager fallback\n",
                     mode_tag, B, use_sparse_sdsa ? "sparse" : "dense");
        return false;
    }

    if (eng->stream) {
        (void)cudaGraphUpload(slot.exec, eng->stream);
    }
    if (!eng->decode_graphs.in_warmup) {
        eng->lazy_graph_captures.fetch_add(1ull, std::memory_order_relaxed);
        std::fprintf(stderr, "[m5_engine] LAZY decode graph capture: B=%u sparse=%d lm_mode=%d\n",
                     B, use_sparse_sdsa ? 1 : 0, (int)lm_mode);
    }
    return true;
}

bool ensure_prefill_capture_prealloc_for_t(M5Engine* eng, uint32_t min_T);

void m5_ensure_vocab_num_table(M5Engine* eng) {
    if (!eng || eng->vocab_num_loaded) return;
    eng->vocab_num_loaded = true;
    if (eng->model_dir.empty()) return;
    const std::string tekken_path = eng->model_dir + "/tekken.json";
    eng->vocab_num_table.load_from_tekken_json(tekken_path);
}

/* Enqueue one complete dynamic-slot MTP verify pass for B in {1..8} slots x K in {2..4} tokens
 * (T = B * K <= 64 tokens total, slot-major [b*K + k]) reading dynamic slot/pos/seq_len metadata
 * from eng->decode_graphs.d_verify_meta:
 *   [0..63]   = d_v_slots (per token)
 *   [64..127] = d_v_pos   (per token)
 *   [128..191]= d_v_seq   (per token)
 *   [192..199]= d_v_uniq  (1 per batch slot for batched GDP recurrence)
 * Overlaps Routed MoE on moe_st concurrently with GDP/Attention mixer on st across all Shortcut MoE
 * layers (for T < 64; T == 64 executes sequentially on st to avoid M5PrefillState scratch races)
 * and writes per-(b, step, layer) GDP verify checkpoints directly in-GPU. */
void enqueue_verify_step_batch(M5Engine* eng, uint32_t B, uint32_t K, bool use_sparse_sdsa,
                               const M5MtpGdpCkptDesc& ckpt, cudaStream_t st,
                               cudaStream_t moe_st = nullptr,
                               cudaEvent_t ev_fork = nullptr,
                               cudaEvent_t ev_join = nullptr,
                               M5LmHeadMode lm_mode = M5LmHeadMode::kExactFull) {
    const M5ModelConfig& c = eng->cfg;
    const uint32_t H = c.hidden_size;
    const uint32_t R = c.wide_streams;
    const uint32_t T = B * K;
    const uint32_t q_dim = c.num_attention_heads * c.head_dim;
    const bool allow_fork = (T < 64u) && (moe_st != nullptr && ev_fork != nullptr && ev_join != nullptr);
    const bool steer_ready = eng->steer_bank_ready && eng->d_steer_bank && eng->d_slot_steering;
    const uint32_t* d_v_slots = eng->decode_graphs.d_verify_meta + 0u;
    const uint32_t* d_v_pos   = eng->decode_graphs.d_verify_meta + M5DecodeGraphCache::MAX_VERIFY_T;
    const uint32_t* d_v_seq   = eng->decode_graphs.d_verify_meta + 2u * M5DecodeGraphCache::MAX_VERIFY_T;
    const uint32_t* d_v_uniq  = eng->decode_graphs.d_verify_meta + 3u * M5DecodeGraphCache::MAX_VERIFY_T;

    launch_embed_to_wide_streams(eng->embed_tokens, eng->d_token_ids, eng->d_streams,
                                 T, R, H, c.residual_in_fp32, st);

    bool routed_in_ready = false;
    bool x_norm_ready    = false;
    bool final_h_ready   = false;
    const size_t row_bf16_b = (size_t)T * H * sizeof(__nv_bfloat16);

    for (uint32_t l = 0u; l < c.num_hidden_layers; ++l) {
        const M5LayerWeights& lw = eng->layers[l];
        const bool is_moe = (lw.type == M5_LAYER_SHORTCUT_MOE_ATTN || lw.type == M5_LAYER_SHORTCUT_MOE_GDP);
        const bool forked = is_moe && allow_fork;

        if (is_moe) {
            if (!routed_in_ready) {
                launch_wide_read_rmsnorm(eng->d_streams, lw.shortcut_read_logit, lw.shortcut_input_ln_w,
                                         eng->d_moe_routed_in, T, R, H, c.rms_norm_eps, c.residual_in_fp32, st);
            }
            routed_in_ready = false;
            if (forked) {
                cudaEventRecord(ev_fork, st);
                cudaStreamWaitEvent(moe_st, ev_fork, 0);
                run_shortcut_moe_routed(eng, lw, T, moe_st);
            }
        }
        if (!x_norm_ready) {
            launch_wide_read_rmsnorm(eng->d_streams, lw.read_logit, lw.input_ln_w,
                                     eng->d_x_norm, T, R, H, c.rms_norm_eps, c.residual_in_fp32, st);
        }
        x_norm_ready = false;

        if (lw.type == M5_LAYER_GDP || lw.type == M5_LAYER_SHORTCUT_MOE_GDP) {
            const uint32_t g = lw.gdp_idx;
            launch_linear_bf16(eng->d_x_norm, lw.gdp_in_proj, eng->d_mixer_proj, T, false, st);
            launch_gdp_verify_batch(
                eng->d_mixer_proj, lw.gdp_conv_w, lw.gdp_A_log, lw.gdp_dt_bias, lw.gdp_norm_w,
                eng->gdp_conv_states[g], eng->gdp_ssm_states[g], d_v_uniq,
                eng->d_mixer_tmp, B, K, g, c, ckpt, st);
            launch_linear_bf16(eng->d_mixer_tmp, lw.gdp_out_proj, eng->d_mixer_out, T, false, st);
        } else if (lw.type == M5_LAYER_FULL_ATTN || lw.type == M5_LAYER_SHORTCUT_MOE_ATTN) {
            const uint32_t a = lw.attn_idx;
            if (lw.fused_qkv) {
                launch_linear_bf16(eng->d_x_norm, lw.qkv_proj, eng->d_mixer_proj, T, false, st);
                launch_split_qkv(eng->d_mixer_proj, eng->d_q_buf, eng->d_k_buf, eng->d_v_buf, T, q_dim, c.head_dim, st);
            } else {
                launch_linear_bf16(eng->d_x_norm, lw.q_proj, eng->d_q_buf, T, false, st);
                launch_linear_bf16(eng->d_x_norm, lw.k_proj, eng->d_k_buf, T, false, st);
                launch_linear_bf16(eng->d_x_norm, lw.v_proj, eng->d_v_buf, T, false, st);
            }
            const bool layer_has_sdsa = (c.index_topk > 0u && lw.has_indexer);
            const bool run_sparse     = layer_has_sdsa && use_sparse_sdsa;
            if (layer_has_sdsa) {
                run_attn_indexer_proj(eng, lw, eng->d_x_norm, T, st, /*k_only=*/!run_sparse);
            }
            launch_kv_write_decode_batch_ex(
                eng->d_k_buf, eng->d_v_buf, layer_has_sdsa ? eng->d_idx_k : nullptr,
                eng->k_pools[a], eng->v_pools[a],
                eng->kv_fp8 ? eng->k_scale_pools[a] : nullptr,
                eng->kv_fp8 ? eng->v_scale_pools[a] : nullptr,
                layer_has_sdsa ? eng->idx_k_pools[a] : nullptr,
                (layer_has_sdsa && eng->idx_fp8) ? eng->idx_k_scale_pools[a] : nullptr,
                eng->d_page_tables, d_v_slots, d_v_pos,
                T, eng->max_pages_per_seq, M5_KV_PAGE_TOKENS,
                c.head_dim, c.index_head_dim, eng->kv_fp8, eng->idx_fp8, st);
            if (run_sparse) {
                launch_sdsa_select_topk_verify_grouped_ex(
                    eng->d_idx_q, eng->idx_k_pools[a],
                    eng->idx_fp8 ? eng->idx_k_scale_pools[a] : nullptr,
                    lw.idx_multi_head ? eng->d_idx_w : nullptr,
                    eng->d_page_tables, d_v_slots, d_v_seq,
                    B, K, eng->max_pages_per_seq, eng->opts.max_ctx,
                    M5_KV_PAGE_TOKENS, lw.idx_n_heads, c.index_head_dim, c.index_topk,
                    eng->d_sdsa_scores, eng->d_sdsa_topk, eng->d_sdsa_counts,
                    eng->idx_fp8, st);
            }
            launch_nope_mqa_decode_batch(
                eng->d_q_buf, eng->k_pools[a], eng->v_pools[a],
                eng->kv_fp8 ? eng->k_scale_pools[a] : nullptr,
                eng->kv_fp8 ? eng->v_scale_pools[a] : nullptr,
                eng->d_page_tables, d_v_slots, d_v_seq,
                run_sparse ? eng->d_sdsa_topk : nullptr,
                run_sparse ? eng->d_sdsa_counts : nullptr,
                eng->d_mixer_tmp, T, eng->max_pages_per_seq,
                c.num_attention_heads, c.head_dim, M5_KV_PAGE_TOKENS, c.index_topk,
                1.0f / std::sqrt((float)c.head_dim), eng->kv_fp8, st);
            launch_linear_bf16(eng->d_mixer_tmp, lw.o_proj, eng->d_mixer_out, T, false, st);
        } else if (lw.type == M5_LAYER_MLP) {
            launch_linear_bf16_relu2(eng->d_x_norm, lw.mlp_up_proj, eng->d_moe_mid,
                                     T, c.activation_clamp_value, st);
            launch_linear_bf16(eng->d_moe_mid, lw.mlp_down_proj, eng->d_mixer_out, T, false, st);
        }

        const bool steer_attn = steer_ready && l < 64u && ((eng->h_steer_bank.union_attn_mask >> l) & 1ULL);
        const bool steer_ffn  = steer_ready && l < 64u && ((eng->h_steer_bank.union_ffn_mask >> l) & 1ULL);

        if (is_moe) {
            bool shared_in_ready = false;
            if (!steer_attn && m5_fused_out_safe(eng->d_moe_shared_in, row_bf16_b, eng->d_mixer_out, row_bf16_b, true)) {
                launch_wide_write_and_read_rmsnorm(
                    eng->d_streams, eng->d_mixer_out,
                    lw.write_logit, lw.retention_logit, c.wide_max_forget,
                    lw.moe_read_logit, lw.pre_moe_ln_w, eng->d_moe_shared_in,
                    nullptr, nullptr, nullptr,
                    T, R, H, c.rms_norm_eps, c.residual_in_fp32, st);
                shared_in_ready = true;
            } else {
                launch_wide_write(eng->d_streams, eng->d_mixer_out,
                                  lw.write_logit, lw.retention_logit, c.wide_max_forget,
                                  T, R, H, c.residual_in_fp32, st);
                if (steer_attn) {
                    launch_m5_svec_steer(eng->d_streams, d_v_slots, 0u, eng->steer_slot_cap,
                                         eng->d_slot_steering, eng->d_steer_bank,
                                         l, /*is_attn=*/true, T, R, H, c.residual_in_fp32, st);
                }
            }
            const M5FusedWideReadPlan post_plan = make_post_layer_read_plan(eng, l, /*allow_fuse=*/!steer_ffn);
            bool done_a = false, done_b = false;
            if (forked) {
                run_shortcut_moe_fork_join_finish(eng, lw, T, st, moe_st, ev_join,
                                                  shared_in_ready, &post_plan, &done_a, &done_b);
            } else {
                run_shortcut_moe(eng, lw, T, st, false, shared_in_ready, &post_plan, &done_a, &done_b);
            }
            apply_fused_read_flags(post_plan, done_a, done_b, routed_in_ready, x_norm_ready, final_h_ready);
            if (steer_ffn) {
                launch_m5_svec_steer(eng->d_streams, d_v_slots, 0u, eng->steer_slot_cap,
                                     eng->d_slot_steering, eng->d_steer_bank,
                                     l, /*is_attn=*/false, T, R, H, c.residual_in_fp32, st);
            }
        } else {
            const M5FusedWideReadPlan post_plan = make_post_layer_read_plan(eng, l, /*allow_fuse=*/(!steer_attn && !steer_ffn));
            bool done_a = false, done_b = false;
            run_wide_write_with_plan(eng, eng->d_mixer_out, lw.write_logit, lw.retention_logit,
                                     T, post_plan, done_a, done_b, st);
            apply_fused_read_flags(post_plan, done_a, done_b, routed_in_ready, x_norm_ready, final_h_ready);
            if (steer_attn) {
                launch_m5_svec_steer(eng->d_streams, d_v_slots, 0u, eng->steer_slot_cap,
                                     eng->d_slot_steering, eng->d_steer_bank,
                                     l, /*is_attn=*/true, T, R, H, c.residual_in_fp32, st);
            }
            if (steer_ffn) {
                launch_m5_svec_steer(eng->d_streams, d_v_slots, 0u, eng->steer_slot_cap,
                                     eng->d_slot_steering, eng->d_steer_bank,
                                     l, /*is_attn=*/false, T, R, H, c.residual_in_fp32, st);
            }
        }
    }

    if (!final_h_ready) {
        launch_wide_read_rmsnorm(eng->d_streams, eng->residual_readout_logit, eng->final_norm_w,
                                 eng->d_final_hidden, T, R, H, c.rms_norm_eps, c.residual_in_fp32, st);
    }
    if (lm_mode == M5LmHeadMode::kQ2Greedy) {
        enqueue_lm_head_q2_greedy(eng, eng->d_final_hidden, T, st);
    } else if (lm_mode == M5LmHeadMode::kExactStoch) {
        enqueue_lm_head_exact_stoch_logits(eng, eng->d_final_hidden, eng->d_logits, T, st);
    } else {
        launch_lm_head_fp32(eng->d_final_hidden, eng->lm_head, eng->d_logits, T, st);
    }
}

bool ensure_verify_graph(M5Engine* eng, uint32_t B, uint32_t K, bool use_sparse_sdsa, M5LmHeadMode lm_mode = M5LmHeadMode::kExactFull) {
    const int bj_idx = (B == 1u && lm_mode == M5LmHeadMode::kQ2Greedy)
        ? M5DecodeGraphCache::bigjump_k_index(K) : -1;
    const uint32_t k_cap = (B == 1u) ? M5DecodeGraphCache::MAX_VERIFY_K : M5DecodeGraphCache::MAX_VERIFY_BATCH_K;
    if (!eng || !eng->opts.use_cuda_graph ||
        B == 0u || B > M5DecodeGraphCache::MAX_VERIFY_B || B > eng->opts.max_batch ||
        (bj_idx < 0 && (K < 2u || K > k_cap)) ||
        (B * K) > eng->max_work_tokens || (B * K) > M5DecodeGraphCache::MAX_VERIFY_T) {
        return false;
    }
    if (lm_mode == M5LmHeadMode::kQ2Greedy && (!eng->q2_lm_head || !eng->q2_lm_head->ready || (B * K) > eng->q2_lm_head->max_T)) {
        return false;
    }
    if (lm_mode == M5LmHeadMode::kExactStoch && (!m5_has_exact_stoch_screen(eng) || (B * K) > eng->q2_lm_head->stoch_max_T)) {
        return false;
    }
    if (!eng->mtp || !m5_mtp_is_ready(eng->mtp)) return false;

    const int mode = use_sparse_sdsa ? 1 : 0;
    M5DecodeGraphSlot& slot = (bj_idx >= 0)
        ? eng->decode_graphs.verify_q2_bigjump[mode][bj_idx]
        : ((lm_mode == M5LmHeadMode::kQ2Greedy)
               ? eng->decode_graphs.verify_q2[mode][B][K]
               : ((lm_mode == M5LmHeadMode::kExactStoch)
                      ? eng->q2_lm_head->verify_stoch[mode][B][K]
                      : eng->decode_graphs.verify[mode][B][K]));
    if (slot.exec)   return true;
    if (slot.failed) return false;

    if (!ensure_decode_graph_resources(eng) ||
        !eng->decode_graphs.d_verify_meta ||
        !eng->decode_graphs.h_verify_meta) {
        slot.failed = true;
        return false;
    }

    M5MtpGdpCkptDesc ckpt{};
    if (!m5_mtp_get_gdp_ckpt_desc(eng->mtp, ckpt)) {
        slot.failed = true;
        return false;
    }
    const uint32_t ckpt_shift = M5DecodeGraphCache::verify_ckpt_shift(B, K);
    const uint32_t need_slots = ((K - 2u) >> ckpt_shift) + 1u;
    const uint32_t step_cap   = (B == 1u) ? ckpt.max_steps : ckpt.base_steps;
    const bool need_deep      = (B == 1u) && (need_slots > ckpt.base_steps);
    if (eng->num_gdp_layers > 0u &&
        (B > ckpt.max_batch || need_slots > step_cap || !ckpt.d_ssm_ckpts ||
         (need_deep && (!ckpt.d_deep_ssm_ckpts || (ckpt.conv_elems > 0u && !ckpt.d_deep_conv_ckpts))))) {
        slot.failed = true;
        return false;
    }

    /* Wave 23C: T == 64 verify graphs invoke SM121 prefill TC/TMA kernels; ensure prefill
     * scratch & immutable W_sf_T are pre-allocated BEFORE cudaStreamBeginCapture! */
    if ((B * K) >= 64u && !ensure_prefill_capture_prealloc_for_t(eng, B * K)) {
        slot.failed = true;
        return false;
    }

    cudaStream_t cap_st = eng->decode_graphs.capture_stream;
    if (cudaStreamBeginCapture(cap_st, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        cudaGetLastError();
        slot.failed = true;
        return false;
    }

    enqueue_verify_step_batch(eng, B, K, use_sparse_sdsa, ckpt, cap_st,
                              eng->decode_graphs.moe_stream,
                              eng->decode_graphs.ev_fork,
                              eng->decode_graphs.ev_join,
                              lm_mode);

    const cudaError_t ce = cudaStreamEndCapture(cap_st, &slot.graph);
    const char* mode_tag = (lm_mode == M5LmHeadMode::kQ2Greedy)
        ? "-Q2" : ((lm_mode == M5LmHeadMode::kExactStoch) ? "-Stoch" : "");
    if (ce != cudaSuccess || !slot.graph) {
        if (slot.graph) { cudaGraphDestroy(slot.graph); slot.graph = nullptr; }
        cudaGetLastError();
        slot.failed = true;
        std::fprintf(stderr, "[m5_engine] Verify%s CUDA Graph capture failed for B=%u K=%u (%s); using eager fallback\n",
                     mode_tag, B, K, use_sparse_sdsa ? "sparse" : "dense");
        return false;
    }

    const cudaError_t ie = cudaGraphInstantiate(&slot.exec, slot.graph, 0);
    cudaGraphDestroy(slot.graph);
    slot.graph = nullptr;
    if (ie != cudaSuccess || !slot.exec) {
        slot.exec   = nullptr;
        cudaGetLastError();
        slot.failed = true;
        std::fprintf(stderr, "[m5_engine] Verify%s CUDA Graph instantiate failed for B=%u K=%u (%s); using eager fallback\n",
                     mode_tag, B, K, use_sparse_sdsa ? "sparse" : "dense");
        return false;
    }

    if (eng->stream) {
        (void)cudaGraphUpload(slot.exec, eng->stream);
    }
    if (!eng->decode_graphs.in_warmup) {
        eng->lazy_graph_captures.fetch_add(1ull, std::memory_order_relaxed);
        std::fprintf(stderr, "[m5_engine] LAZY verify graph capture: B=%u K=%u sparse=%d lm_mode=%d\n",
                     B, K, use_sparse_sdsa ? 1 : 0, (int)lm_mode);
    }
    return true;
}

void run_single_slot_layers(M5Engine* eng, uint32_t sess, uint32_t start_pos, uint32_t T,
                            bool dump_layer_debug = false, bool steer_active = false,
                            bool tail_last_only = false) {
    const M5ModelConfig& c = eng->cfg;
    const uint32_t H = c.hidden_size;
    const uint32_t R = c.wide_streams;
    const uint32_t q_dim = c.num_attention_heads * c.head_dim;
    const size_t conv_stride = (size_t)c.gdp_conv_dim() * (c.gdp_conv_kernel - 1u);
    const size_t ssm_stride  = (size_t)c.gdp_num_heads * c.gdp_key_head_dim * c.gdp_head_dim;
    const int32_t* page_table = eng->d_page_tables + (size_t)sess * eng->max_pages_per_seq;
    const bool steer_on = steer_active && eng->steer_bank_ready && eng->d_steer_bank && eng->d_slot_steering;
    cudaStream_t st = eng->stream;

    if (dump_layer_debug) {
        debug_print_streams_stats(st, -1, "embed_streams", eng->d_streams, T, R, H, c.residual_in_fp32);
    }

    bool routed_in_ready    = false;
    bool x_norm_ready       = false;
    bool final_h_ready      = false;
    bool tail_compacted_l43 = false;
    const size_t row_bf16_b = (size_t)T * H * sizeof(__nv_bfloat16);
    const bool do_tail_skip = tail_last_only && m5_l43_tail_skip_enabled() &&
                              (T > 1u) && !dump_layer_debug && (c.num_hidden_layers >= 1u) &&
                              (eng->layers[c.num_hidden_layers - 1u].type == M5_LAYER_MLP);
    const size_t stream_tok_bytes = (size_t)R * H * (c.residual_in_fp32 ? sizeof(float) : sizeof(__nv_bfloat16));
    const uint32_t dense_1t_mask = m5_prefill_1term_dense_mask();
    M5PrefillNvfp41TermScope nvfp4_1t_scope(false);

    for (uint32_t l = 0u; l < c.num_hidden_layers; ++l) {
        const M5LayerWeights& lw = eng->layers[l];
        const bool is_moe = (lw.type == M5_LAYER_SHORTCUT_MOE_ATTN || lw.type == M5_LAYER_SHORTCUT_MOE_GDP);
        const bool interior_1t = m5_prefill_is_interior_1term_layer(l, c.num_hidden_layers);
        nvfp4_1t_scope.set(false);
        nvfp4_1t_scope.set_moe(m5_prefill_is_interior_moe_1term_layer(l, c.num_hidden_layers));

        /* Exact L43 tail skip when only token (T-1) is needed (no echo/prompt-logprobs, no MTP):
         * L43 is a purely tokenwise dense MLP (zero KV/GDP state), so compute only token T-1. */
        if (do_tail_skip && (l + 1u == c.num_hidden_layers) && (lw.type == M5_LAYER_MLP)) {
            nvfp4_1t_scope.set(false);
            const uint32_t last_t = T - 1u;
            void* d_streams_last = reinterpret_cast<uint8_t*>(eng->d_streams) + (size_t)last_t * stream_tok_bytes;
            __nv_bfloat16* d_final_last = eng->d_final_hidden + (size_t)last_t * H;
            const __nv_bfloat16* l43_in = eng->d_x_norm;
            if (!x_norm_ready) {
                launch_wide_read_rmsnorm(d_streams_last, lw.read_logit, lw.input_ln_w,
                                         eng->d_x_norm, 1u, R, H, c.rms_norm_eps, c.residual_in_fp32, st);
            } else if (!tail_compacted_l43) {
                l43_in = eng->d_x_norm + (size_t)last_t * H;
            }
            x_norm_ready = false;

            launch_linear_bf16_relu2(l43_in, lw.mlp_up_proj, eng->d_moe_mid,
                                     1u, c.activation_clamp_value, st);
            launch_linear_bf16(eng->d_moe_mid, lw.mlp_down_proj, eng->d_mixer_out, 1u, false, st);

            const bool steer_attn = steer_on && l < 64u && ((eng->h_steer_bank.union_attn_mask >> l) & 1ULL);
            const bool steer_ffn  = steer_on && l < 64u && ((eng->h_steer_bank.union_ffn_mask >> l) & 1ULL);
            if (!steer_attn && !steer_ffn) {
                launch_wide_write_and_read_rmsnorm(
                    d_streams_last, eng->d_mixer_out,
                    lw.write_logit, lw.retention_logit, c.wide_max_forget,
                    eng->residual_readout_logit, eng->final_norm_w, d_final_last,
                    nullptr, nullptr, nullptr,
                    1u, R, H, c.rms_norm_eps, c.residual_in_fp32, st);
            } else {
                launch_wide_write(d_streams_last, eng->d_mixer_out,
                                  lw.write_logit, lw.retention_logit, c.wide_max_forget,
                                  1u, R, H, c.residual_in_fp32, st);
                if (steer_attn) {
                    launch_m5_svec_steer(d_streams_last, nullptr, sess, eng->steer_slot_cap,
                                         eng->d_slot_steering, eng->d_steer_bank,
                                         l, /*is_attn=*/true, 1u, R, H, c.residual_in_fp32, st);
                }
                if (steer_ffn) {
                    launch_m5_svec_steer(d_streams_last, nullptr, sess, eng->steer_slot_cap,
                                         eng->d_slot_steering, eng->d_steer_bank,
                                         l, /*is_attn=*/false, 1u, R, H, c.residual_in_fp32, st);
                }
                launch_wide_read_rmsnorm(d_streams_last, eng->residual_readout_logit, eng->final_norm_w,
                                         d_final_last, 1u, R, H, c.rms_norm_eps, c.residual_in_fp32, st);
            }
            final_h_ready = true;
            continue;
        }

        if (is_moe) {
            if (!routed_in_ready) {
                launch_wide_read_rmsnorm(eng->d_streams, lw.shortcut_read_logit, lw.shortcut_input_ln_w,
                                         eng->d_moe_routed_in, T, R, H, c.rms_norm_eps, c.residual_in_fp32, st);
            }
            routed_in_ready = false;
        }

        if (!x_norm_ready) {
            launch_wide_read_rmsnorm(eng->d_streams, lw.read_logit, lw.input_ln_w,
                                     eng->d_x_norm, T, R, H, c.rms_norm_eps, c.residual_in_fp32, st);
        }
        x_norm_ready = false;

        if (lw.type == M5_LAYER_GDP || lw.type == M5_LAYER_SHORTCUT_MOE_GDP) {
            const uint32_t g = lw.gdp_idx;
            nvfp4_1t_scope.set(interior_1t && ((dense_1t_mask & 8u) != 0u));
            launch_linear_bf16(eng->d_x_norm, lw.gdp_in_proj, eng->d_mixer_proj, T, false, st);
            nvfp4_1t_scope.set(false);
            launch_gdp_prefill(
                eng->d_mixer_proj, lw.gdp_conv_w, lw.gdp_A_log, lw.gdp_dt_bias, lw.gdp_norm_w,
                eng->gdp_conv_states[g] + (size_t)sess * conv_stride,
                eng->gdp_ssm_states[g]  + (size_t)sess * ssm_stride,
                eng->d_mixer_tmp, T,
                c.gdp_num_heads, c.gdp_key_head_dim, c.gdp_head_dim,
                c.gdp_conv_kernel, c.gdp_num_householder,
                c.gdp_norm_eps, c.gdp_has_g_clamp, c.gdp_g_clamp_value, st);
            /* If this is L42 (plain GDP immediately preceding tokenwise L43 MLP) and tail skip
             * is active, GDP conv/ssm state is now fully updated for all T tokens; only token T-1
             * needs gdp_out_proj + wide_write + L43 wide_read_rmsnorm! */
            if (do_tail_skip && (lw.type == M5_LAYER_GDP) && (l + 2u == c.num_hidden_layers)) {
                const uint32_t last_t = T - 1u;
                void* d_streams_last = reinterpret_cast<uint8_t*>(eng->d_streams) + (size_t)last_t * stream_tok_bytes;
                const __nv_bfloat16* d_tmp_last = eng->d_mixer_tmp + (size_t)last_t * c.gdp_value_dim();
                launch_linear_bf16(d_tmp_last, lw.gdp_out_proj, eng->d_mixer_out, 1u, false, st);

                const bool steer_attn = steer_on && l < 64u && ((eng->h_steer_bank.union_attn_mask >> l) & 1ULL);
                const bool steer_ffn  = steer_on && l < 64u && ((eng->h_steer_bank.union_ffn_mask >> l) & 1ULL);
                const M5LayerWeights& nlw = eng->layers[l + 1u];
                if (!steer_attn && !steer_ffn) {
                    launch_wide_write_and_read_rmsnorm(
                        d_streams_last, eng->d_mixer_out,
                        lw.write_logit, lw.retention_logit, c.wide_max_forget,
                        nlw.read_logit, nlw.input_ln_w, eng->d_x_norm,
                        nullptr, nullptr, nullptr,
                        1u, R, H, c.rms_norm_eps, c.residual_in_fp32, st);
                    x_norm_ready = true;
                } else {
                    launch_wide_write(d_streams_last, eng->d_mixer_out,
                                      lw.write_logit, lw.retention_logit, c.wide_max_forget,
                                      1u, R, H, c.residual_in_fp32, st);
                    if (steer_attn) {
                        launch_m5_svec_steer(d_streams_last, nullptr, sess, eng->steer_slot_cap,
                                             eng->d_slot_steering, eng->d_steer_bank,
                                             l, /*is_attn=*/true, 1u, R, H, c.residual_in_fp32, st);
                    }
                    if (steer_ffn) {
                        launch_m5_svec_steer(d_streams_last, nullptr, sess, eng->steer_slot_cap,
                                             eng->d_slot_steering, eng->d_steer_bank,
                                             l, /*is_attn=*/false, 1u, R, H, c.residual_in_fp32, st);
                    }
                }
                tail_compacted_l43 = true;
                continue;
            }
            nvfp4_1t_scope.set(interior_1t && ((dense_1t_mask & 4u) != 0u));
            launch_linear_bf16(eng->d_mixer_tmp, lw.gdp_out_proj, eng->d_mixer_out, T, false, st);
            nvfp4_1t_scope.set(false);
        } else if (lw.type == M5_LAYER_FULL_ATTN || lw.type == M5_LAYER_SHORTCUT_MOE_ATTN) {
            const uint32_t a = lw.attn_idx;
            if (lw.fused_qkv) {
                launch_linear_bf16(eng->d_x_norm, lw.qkv_proj, eng->d_mixer_proj, T, false, st);
                launch_split_qkv(eng->d_mixer_proj, eng->d_q_buf, eng->d_k_buf, eng->d_v_buf,
                                 T, q_dim, c.head_dim, st);
            } else {
                launch_linear_bf16(eng->d_x_norm, lw.q_proj, eng->d_q_buf, T, false, st);
                launch_linear_bf16(eng->d_x_norm, lw.k_proj, eng->d_k_buf, T, false, st);
                launch_linear_bf16(eng->d_x_norm, lw.v_proj, eng->d_v_buf, T, false, st);
            }

            const bool use_sdsa    = (c.index_topk > 0u && lw.has_indexer);
            const bool need_sparse = use_sdsa && (start_pos + T > c.index_topk);
            const uint32_t sdsa_row_off = (need_sparse && start_pos < c.index_topk)
                                        ? (c.index_topk - start_pos)
                                        : 0u;
            const uint32_t sdsa_t_sparse = need_sparse ? (T - sdsa_row_off) : 0u;
            if (use_sdsa) {
                /* Dense-window skip + straddle slice: always populate idx_k for all T rows
                 * so future chunks have full history, while skipping idx_q/idx_w + Top-K
                 * for dense rows (start_pos + t < index_topk). */
                run_attn_indexer_proj(eng, lw, eng->d_x_norm, T, st,
                                      /*k_only=*/!need_sparse, sdsa_row_off, sdsa_t_sparse);
            }

            launch_kv_write_prefill_ex(
                eng->d_k_buf, eng->d_v_buf, use_sdsa ? eng->d_idx_k : nullptr,
                eng->k_pools[a], eng->v_pools[a],
                eng->kv_fp8 ? eng->k_scale_pools[a] : nullptr,
                eng->kv_fp8 ? eng->v_scale_pools[a] : nullptr,
                use_sdsa ? eng->idx_k_pools[a] : nullptr,
                (use_sdsa && eng->idx_fp8) ? eng->idx_k_scale_pools[a] : nullptr,
                page_table, start_pos, T,
                M5_KV_PAGE_TOKENS, c.head_dim, c.index_head_dim, eng->kv_fp8, eng->idx_fp8, st);

            if (need_sparse) {
                /* Sub-batch SDSA scoring/Top-K so d_sdsa_scores stays bounded to <= 256 MiB
                 * even at max_ctx = 1,048,576 while preserving 1-launch full-batch on 4K-16K ctx. */
                constexpr size_t kSdsaBudgetBytes = 256ull * 1024ull * 1024ull;
                const size_t alloc_stride = ((size_t)eng->opts.max_ctx + 3u) & ~size_t(3u);
                const size_t alloc_row_b  = alloc_stride * sizeof(float);
                const uint32_t budget_rows = (alloc_row_b > 0u)
                    ? static_cast<uint32_t>(std::min<size_t>((size_t)eng->max_work_tokens, kSdsaBudgetBytes / alloc_row_b))
                    : eng->max_work_tokens;
                const uint32_t alloc_rows = std::min<uint32_t>(
                    eng->max_work_tokens,
                    std::max<uint32_t>(std::max<uint32_t>(64u, eng->opts.max_batch), budget_rows));
                const size_t cap_floats  = (size_t)alloc_rows * alloc_stride;
                const size_t step_stride = ((size_t)(start_pos + T) + 3u) & ~size_t(3u);
                uint32_t sub_cap = (step_stride > 0u)
                    ? static_cast<uint32_t>(std::min<size_t>((size_t)eng->max_work_tokens, cap_floats / step_stride))
                    : eng->max_work_tokens;
                if (sub_cap >= 16u) sub_cap &= ~15u;
                if (sub_cap == 0u)  sub_cap = 1u;
                if (const char* env = std::getenv("SPARKLES_M5_SDSA_SCORE_MAX_ROWS")) {
                    if (env[0] != '\0') {
                        const unsigned long v = std::strtoul(env, nullptr, 10);
                        if (v > 0ul && (uint32_t)v < sub_cap) sub_cap = (uint32_t)v;
                    }
                }
                const uint32_t idx_q_stride = (lw.idx_multi_head ? lw.idx_n_heads : 1u) * c.index_head_dim;
                for (uint32_t sub_off = 0u; sub_off < sdsa_t_sparse; sub_off += sub_cap) {
                    const uint32_t sub_T = std::min(sub_cap, sdsa_t_sparse - sub_off);
                    launch_sdsa_select_topk_ex(
                        eng->d_idx_q + (size_t)sub_off * idx_q_stride,
                        eng->idx_k_pools[a],
                        eng->idx_fp8 ? eng->idx_k_scale_pools[a] : nullptr,
                        page_table, start_pos + sdsa_row_off + sub_off, sub_T,
                        M5_KV_PAGE_TOKENS, c.index_head_dim, c.index_topk,
                        eng->d_sdsa_scores,
                        eng->d_sdsa_topk + (size_t)(sdsa_row_off + sub_off) * c.index_topk,
                        eng->d_sdsa_counts + sdsa_row_off + sub_off,
                        eng->idx_fp8, st,
                        lw.idx_multi_head ? (eng->d_idx_w + (size_t)sub_off * lw.idx_n_heads) : nullptr,
                        lw.idx_n_heads);
                }
            }

            launch_nope_mqa_prefill(
                eng->d_q_buf, eng->k_pools[a], eng->v_pools[a],
                eng->kv_fp8 ? eng->k_scale_pools[a] : nullptr,
                eng->kv_fp8 ? eng->v_scale_pools[a] : nullptr,
                page_table,
                need_sparse ? eng->d_sdsa_topk : nullptr,
                need_sparse ? eng->d_sdsa_counts : nullptr,
                eng->d_mixer_tmp, start_pos, T,
                c.num_attention_heads, c.head_dim,
                M5_KV_PAGE_TOKENS, c.index_topk,
                1.0f / std::sqrt((float)c.head_dim), eng->kv_fp8, st);

            launch_linear_bf16(eng->d_mixer_tmp, lw.o_proj, eng->d_mixer_out, T, false, st);
        } else if (lw.type == M5_LAYER_MLP) {
            nvfp4_1t_scope.set(interior_1t && ((dense_1t_mask & 2u) != 0u));
            launch_linear_bf16_relu2(eng->d_x_norm, lw.mlp_up_proj, eng->d_moe_mid,
                                     T, c.activation_clamp_value, st);
            nvfp4_1t_scope.set(interior_1t && ((dense_1t_mask & 1u) != 0u));
            launch_linear_bf16(eng->d_moe_mid, lw.mlp_down_proj, eng->d_mixer_out, T, false, st);
            nvfp4_1t_scope.set(false);
        }

        const bool steer_attn = steer_on && l < 64u && ((eng->h_steer_bank.union_attn_mask >> l) & 1ULL);
        const bool steer_ffn  = steer_on && l < 64u && ((eng->h_steer_bank.union_ffn_mask >> l) & 1ULL);

        if (is_moe) {
            bool shared_in_ready = false;
            if (!steer_attn && !dump_layer_debug &&
                m5_fused_out_safe(eng->d_moe_shared_in, row_bf16_b, eng->d_mixer_out, row_bf16_b, true)) {
                launch_wide_write_and_read_rmsnorm(
                    eng->d_streams, eng->d_mixer_out,
                    lw.write_logit, lw.retention_logit, c.wide_max_forget,
                    lw.moe_read_logit, lw.pre_moe_ln_w, eng->d_moe_shared_in,
                    nullptr, nullptr, nullptr,
                    T, R, H, c.rms_norm_eps, c.residual_in_fp32, st);
                shared_in_ready = true;
            } else {
                launch_wide_write(eng->d_streams, eng->d_mixer_out,
                                  lw.write_logit, lw.retention_logit, c.wide_max_forget,
                                  T, R, H, c.residual_in_fp32, st);
                if (steer_attn) {
                    launch_m5_svec_steer(eng->d_streams, nullptr, sess, eng->steer_slot_cap,
                                         eng->d_slot_steering, eng->d_steer_bank,
                                         l, /*is_attn=*/true, T, R, H, c.residual_in_fp32, st);
                }
                if (dump_layer_debug) {
                    debug_print_bf16_stats(st, (int)l, m5_layer_type_name(lw.type), eng->d_mixer_out, T, H);
                }
            }
            const M5FusedWideReadPlan post_plan = make_post_layer_read_plan(eng, l, /*allow_fuse=*/(!steer_ffn && !dump_layer_debug));
            bool done_a = false, done_b = false;
            run_shortcut_moe(eng, lw, T, st, dump_layer_debug, shared_in_ready, &post_plan, &done_a, &done_b, interior_1t);
            nvfp4_1t_scope.set(false);
            apply_fused_read_flags(post_plan, done_a, done_b, routed_in_ready, x_norm_ready, final_h_ready);
            if (dump_layer_debug) {
                debug_print_bf16_stats(st, (int)l, "shortcut_moe_out", eng->d_moe_out, T, H);
                debug_print_moe_router(st, (int)l, eng->d_topk_ids, eng->d_topk_w, T, c.num_experts_per_tok);
            }
            if (steer_ffn) {
                launch_m5_svec_steer(eng->d_streams, nullptr, sess, eng->steer_slot_cap,
                                     eng->d_slot_steering, eng->d_steer_bank,
                                     l, /*is_attn=*/false, T, R, H, c.residual_in_fp32, st);
            }
        } else {
            const M5FusedWideReadPlan post_plan = make_post_layer_read_plan(eng, l, /*allow_fuse=*/(!steer_attn && !steer_ffn && !dump_layer_debug));
            bool done_a = false, done_b = false;
            run_wide_write_with_plan(eng, eng->d_mixer_out, lw.write_logit, lw.retention_logit,
                                     T, post_plan, done_a, done_b, st);
            apply_fused_read_flags(post_plan, done_a, done_b, routed_in_ready, x_norm_ready, final_h_ready);
            if (steer_attn) {
                launch_m5_svec_steer(eng->d_streams, nullptr, sess, eng->steer_slot_cap,
                                     eng->d_slot_steering, eng->d_steer_bank,
                                     l, /*is_attn=*/true, T, R, H, c.residual_in_fp32, st);
            }
            if (dump_layer_debug) {
                debug_print_bf16_stats(st, (int)l, m5_layer_type_name(lw.type), eng->d_mixer_out, T, H);
            }
            if (steer_ffn) {
                launch_m5_svec_steer(eng->d_streams, nullptr, sess, eng->steer_slot_cap,
                                     eng->d_slot_steering, eng->d_steer_bank,
                                     l, /*is_attn=*/false, T, R, H, c.residual_in_fp32, st);
            }
        }

        if (dump_layer_debug) {
            debug_print_streams_stats(st, (int)l, "post_layer_streams", eng->d_streams, T, R, H, c.residual_in_fp32);
        }
    }

    if (!final_h_ready) {
        launch_wide_read_rmsnorm(eng->d_streams, eng->residual_readout_logit, eng->final_norm_w,
                                 eng->d_final_hidden, T, R, H, c.rms_norm_eps, c.residual_in_fp32, st);
    }
    if (dump_layer_debug) {
        debug_print_bf16_stats(st, (int)c.num_hidden_layers, "final_norm", eng->d_final_hidden, T, H);
    }
}

/* Wave 22A: Pre-Warmed Prefill Chunk CUDA Graphs (inter-GDP / inter-Attn segment graphs).
 * Captures all start_pos/sess-invariant dense, quant, wide-residual, MoE router/TC, and
 * indexer-proj kernels into pre-warmed segment graphs while keeping fast k_gdp_wy_ring_f16
 * and dynamic-start_pos kv_write/sdsa/nope_mqa eager between segments. 0-ULP bit-exact! */
void enqueue_prefill_segment(M5Engine* eng, uint32_t seg_idx, uint32_t T, uint32_t variant, cudaStream_t st) {
    const M5ModelConfig& c = eng->cfg;
    const M5Engine::M5PrefillGraphCache& pg = eng->prefill_graphs;
    const uint32_t H = c.hidden_size;
    const uint32_t R = c.wide_streams;
    const uint32_t q_dim = c.num_attention_heads * c.head_dim;
    const size_t row_bf16_b = (size_t)T * H * sizeof(__nv_bfloat16);
    const size_t stream_tok_bytes = (size_t)R * H * (c.residual_in_fp32 ? sizeof(float) : sizeof(__nv_bfloat16));
    const uint32_t dense_1t_mask = m5_prefill_1term_dense_mask();

    const uint32_t n_breaks = static_cast<uint32_t>(pg.breaks.size());
    const bool is_first = (seg_idx == 0u);
    const bool is_last  = (seg_idx == n_breaks);
    const bool tail_last_only = is_last && (variant == 1u);
    const bool do_tail_skip = tail_last_only && m5_l43_tail_skip_enabled() &&
                              (T > 1u) && (c.num_hidden_layers >= 1u) &&
                              (eng->layers[c.num_hidden_layers - 1u].type == M5_LAYER_MLP);

    bool routed_in_ready    = false;
    bool x_norm_ready       = false;
    bool final_h_ready      = false;
    bool tail_compacted_l43 = false;
    M5PrefillNvfp41TermScope nvfp4_1t_scope(false);

    uint32_t l_start = 0u;
    if (is_first) {
        launch_embed_to_wide_streams(eng->embed_tokens, eng->d_token_ids, eng->d_streams,
                                     T, R, H, c.residual_in_fp32, st);
    } else {
        const M5Engine::M5PrefillBreak& pbr = pg.breaks[seg_idx - 1u];
        const uint32_t prev_l = pbr.layer_idx;
        const M5LayerWeights& plw = eng->layers[prev_l];
        const bool prev_is_moe = (plw.type == M5_LAYER_SHORTCUT_MOE_ATTN || plw.type == M5_LAYER_SHORTCUT_MOE_GDP);
        const bool prev_interior_1t = m5_prefill_is_interior_1term_layer(prev_l, c.num_hidden_layers);
        nvfp4_1t_scope.set(false);
        nvfp4_1t_scope.set_moe(m5_prefill_is_interior_moe_1term_layer(prev_l, c.num_hidden_layers));

        if (do_tail_skip && (plw.type == M5_LAYER_GDP) && (prev_l + 2u == c.num_hidden_layers)) {
            const uint32_t last_t = T - 1u;
            void* d_streams_last = reinterpret_cast<uint8_t*>(eng->d_streams) + (size_t)last_t * stream_tok_bytes;
            const __nv_bfloat16* d_tmp_last = eng->d_mixer_tmp + (size_t)last_t * c.gdp_value_dim();
            launch_linear_bf16(d_tmp_last, plw.gdp_out_proj, eng->d_mixer_out, 1u, false, st);

            const M5LayerWeights& nlw = eng->layers[prev_l + 1u];
            launch_wide_write_and_read_rmsnorm(
                d_streams_last, eng->d_mixer_out,
                plw.write_logit, plw.retention_logit, c.wide_max_forget,
                nlw.read_logit, nlw.input_ln_w, eng->d_x_norm,
                nullptr, nullptr, nullptr,
                1u, R, H, c.rms_norm_eps, c.residual_in_fp32, st);
            x_norm_ready       = true;
            tail_compacted_l43 = true;
        } else {
            if (pbr.is_attn) {
                launch_linear_bf16(eng->d_mixer_tmp, plw.o_proj, eng->d_mixer_out, T, false, st);
            } else {
                nvfp4_1t_scope.set(prev_interior_1t && ((dense_1t_mask & 4u) != 0u));
                launch_linear_bf16(eng->d_mixer_tmp, plw.gdp_out_proj, eng->d_mixer_out, T, false, st);
                nvfp4_1t_scope.set(false);
            }

            if (prev_is_moe) {
                bool shared_in_ready = false;
                if (m5_fused_out_safe(eng->d_moe_shared_in, row_bf16_b, eng->d_mixer_out, row_bf16_b, true)) {
                    launch_wide_write_and_read_rmsnorm(
                        eng->d_streams, eng->d_mixer_out,
                        plw.write_logit, plw.retention_logit, c.wide_max_forget,
                        plw.moe_read_logit, plw.pre_moe_ln_w, eng->d_moe_shared_in,
                        nullptr, nullptr, nullptr,
                        T, R, H, c.rms_norm_eps, c.residual_in_fp32, st);
                    shared_in_ready = true;
                } else {
                    launch_wide_write(eng->d_streams, eng->d_mixer_out,
                                      plw.write_logit, plw.retention_logit, c.wide_max_forget,
                                      T, R, H, c.residual_in_fp32, st);
                }
                const M5FusedWideReadPlan post_plan = make_post_layer_read_plan(eng, prev_l, /*allow_fuse=*/true);
                bool done_a = false, done_b = false;
                run_shortcut_moe(eng, plw, T, st, false, shared_in_ready, &post_plan, &done_a, &done_b, prev_interior_1t);
                nvfp4_1t_scope.set(false);
                apply_fused_read_flags(post_plan, done_a, done_b, routed_in_ready, x_norm_ready, final_h_ready);
            } else {
                const M5FusedWideReadPlan post_plan = make_post_layer_read_plan(eng, prev_l, /*allow_fuse=*/true);
                bool done_a = false, done_b = false;
                run_wide_write_with_plan(eng, eng->d_mixer_out, plw.write_logit, plw.retention_logit,
                                         T, post_plan, done_a, done_b, st);
                apply_fused_read_flags(post_plan, done_a, done_b, routed_in_ready, x_norm_ready, final_h_ready);
            }
        }
        l_start = prev_l + 1u;
    }

    const uint32_t l_end = is_last ? c.num_hidden_layers : pg.breaks[seg_idx].layer_idx;
    for (uint32_t l = l_start; l < l_end; ++l) {
        const M5LayerWeights& lw = eng->layers[l];
        const bool interior_1t = m5_prefill_is_interior_1term_layer(l, c.num_hidden_layers);
        nvfp4_1t_scope.set(false);
        nvfp4_1t_scope.set_moe(m5_prefill_is_interior_moe_1term_layer(l, c.num_hidden_layers));

        if (do_tail_skip && (l + 1u == c.num_hidden_layers) && (lw.type == M5_LAYER_MLP)) {
            const uint32_t last_t = T - 1u;
            void* d_streams_last = reinterpret_cast<uint8_t*>(eng->d_streams) + (size_t)last_t * stream_tok_bytes;
            __nv_bfloat16* d_final_last = eng->d_final_hidden + (size_t)last_t * H;
            const __nv_bfloat16* l43_in = eng->d_x_norm;
            if (!x_norm_ready) {
                launch_wide_read_rmsnorm(d_streams_last, lw.read_logit, lw.input_ln_w,
                                         eng->d_x_norm, 1u, R, H, c.rms_norm_eps, c.residual_in_fp32, st);
            } else if (!tail_compacted_l43) {
                l43_in = eng->d_x_norm + (size_t)last_t * H;
            }
            x_norm_ready = false;

            launch_linear_bf16_relu2(l43_in, lw.mlp_up_proj, eng->d_moe_mid,
                                     1u, c.activation_clamp_value, st);
            launch_linear_bf16(eng->d_moe_mid, lw.mlp_down_proj, eng->d_mixer_out, 1u, false, st);
            launch_wide_write_and_read_rmsnorm(
                d_streams_last, eng->d_mixer_out,
                lw.write_logit, lw.retention_logit, c.wide_max_forget,
                eng->residual_readout_logit, eng->final_norm_w, d_final_last,
                nullptr, nullptr, nullptr,
                1u, R, H, c.rms_norm_eps, c.residual_in_fp32, st);
            final_h_ready = true;
            continue;
        }

        if (!x_norm_ready) {
            launch_wide_read_rmsnorm(eng->d_streams, lw.read_logit, lw.input_ln_w,
                                     eng->d_x_norm, T, R, H, c.rms_norm_eps, c.residual_in_fp32, st);
        }
        x_norm_ready = false;

        nvfp4_1t_scope.set(interior_1t && ((dense_1t_mask & 2u) != 0u));
        launch_linear_bf16_relu2(eng->d_x_norm, lw.mlp_up_proj, eng->d_moe_mid,
                                 T, c.activation_clamp_value, st);
        nvfp4_1t_scope.set(interior_1t && ((dense_1t_mask & 1u) != 0u));
        launch_linear_bf16(eng->d_moe_mid, lw.mlp_down_proj, eng->d_mixer_out, T, false, st);
        nvfp4_1t_scope.set(false);

        const M5FusedWideReadPlan post_plan = make_post_layer_read_plan(eng, l, /*allow_fuse=*/true);
        bool done_a = false, done_b = false;
        run_wide_write_with_plan(eng, eng->d_mixer_out, lw.write_logit, lw.retention_logit,
                                 T, post_plan, done_a, done_b, st);
        apply_fused_read_flags(post_plan, done_a, done_b, routed_in_ready, x_norm_ready, final_h_ready);
    }

    if (is_last) {
        if (!final_h_ready) {
            launch_wide_read_rmsnorm(eng->d_streams, eng->residual_readout_logit, eng->final_norm_w,
                                     eng->d_final_hidden, T, R, H, c.rms_norm_eps, c.residual_in_fp32, st);
        }
        return;
    }

    const M5Engine::M5PrefillBreak& nbr = pg.breaks[seg_idx];
    const uint32_t bl = nbr.layer_idx;
    const M5LayerWeights& lw = eng->layers[bl];
    const bool is_moe = (lw.type == M5_LAYER_SHORTCUT_MOE_ATTN || lw.type == M5_LAYER_SHORTCUT_MOE_GDP);
    const bool interior_1t = m5_prefill_is_interior_1term_layer(bl, c.num_hidden_layers);
    nvfp4_1t_scope.set(false);
    nvfp4_1t_scope.set_moe(m5_prefill_is_interior_moe_1term_layer(bl, c.num_hidden_layers));

    if (is_moe && !routed_in_ready) {
        launch_wide_read_rmsnorm(eng->d_streams, lw.shortcut_read_logit, lw.shortcut_input_ln_w,
                                 eng->d_moe_routed_in, T, R, H, c.rms_norm_eps, c.residual_in_fp32, st);
    }
    if (!x_norm_ready) {
        launch_wide_read_rmsnorm(eng->d_streams, lw.read_logit, lw.input_ln_w,
                                 eng->d_x_norm, T, R, H, c.rms_norm_eps, c.residual_in_fp32, st);
    }

    if (!nbr.is_attn) {
        nvfp4_1t_scope.set(interior_1t && ((dense_1t_mask & 8u) != 0u));
        launch_linear_bf16(eng->d_x_norm, lw.gdp_in_proj, eng->d_mixer_proj, T, false, st);
        nvfp4_1t_scope.set(false);
    } else {
        if (lw.fused_qkv) {
            launch_linear_bf16(eng->d_x_norm, lw.qkv_proj, eng->d_mixer_proj, T, false, st);
            launch_split_qkv(eng->d_mixer_proj, eng->d_q_buf, eng->d_k_buf, eng->d_v_buf,
                             T, q_dim, c.head_dim, st);
        } else {
            launch_linear_bf16(eng->d_x_norm, lw.q_proj, eng->d_q_buf, T, false, st);
            launch_linear_bf16(eng->d_x_norm, lw.k_proj, eng->d_k_buf, T, false, st);
            launch_linear_bf16(eng->d_x_norm, lw.v_proj, eng->d_v_buf, T, false, st);
        }
        if (c.index_topk > 0u && lw.has_indexer) {
            if (variant == 0u) {
                run_attn_indexer_proj(eng, lw, eng->d_x_norm, T, st, /*k_only=*/true, 0u, 0u);
            } else if (variant == 2u && T > c.index_topk) {
                run_attn_indexer_proj(eng, lw, eng->d_x_norm, T, st, /*k_only=*/false,
                                      c.index_topk, T - c.index_topk);
            } else {
                run_attn_indexer_proj(eng, lw, eng->d_x_norm, T, st, /*k_only=*/false, 0u, T);
            }
        }
    }
}

void register_engine_immutable_wsf(M5Engine* eng, cudaStream_t st) {
    if (!eng) return;
    eng->wsf_owner_guard.owner = eng;
    auto reg_w = [&](const M5LinearWeight& w) {
        if (!w.data || w.rows == 0u || w.cols == 0u || (w.cols & 127u) != 0u) return;
        if (w.format == M5_WEIGHT_MXFP8 && w.scale != nullptr) {
            m5_prefill_register_immutable_wsf(eng, w.scale, w.rows, w.cols, /*is_nvfp4=*/false, st);
        } else if (w.format == M5_WEIGHT_NVFP4) {
            if (w.prefill_mxfp8_data != nullptr && w.prefill_mxfp8_scale != nullptr) {
                m5_prefill_register_immutable_wsf(eng, w.prefill_mxfp8_scale, w.rows, w.cols, /*is_nvfp4=*/false, st);
            } else if (w.scale != nullptr) {
                m5_prefill_register_immutable_wsf(eng, w.scale, w.rows, w.cols, /*is_nvfp4=*/true, st);
            }
        }
    };
    for (const M5LayerWeights& lw : eng->layers) {
        reg_w(lw.gdp_in_proj);
        reg_w(lw.gdp_out_proj);
        reg_w(lw.qkv_proj);
        reg_w(lw.q_proj);
        reg_w(lw.k_proj);
        reg_w(lw.v_proj);
        reg_w(lw.o_proj);
        reg_w(lw.idx_q_proj);
        reg_w(lw.idx_k_proj);
        reg_w(lw.idx_w_proj);
        reg_w(lw.mlp_up_proj);
        reg_w(lw.mlp_down_proj);
        reg_w(lw.fc1_latent_proj);
        reg_w(lw.fc2_latent_proj);
        reg_w(lw.shared_up_proj);
        reg_w(lw.shared_down_proj);
    }
}

bool ensure_prefill_capture_prealloc_for_t(M5Engine* eng, uint32_t min_T) {
    if (!eng || eng->layers.empty()) return false;
    register_engine_immutable_wsf(eng, eng->stream);
    const M5ModelConfig& c = eng->cfg;
    uint32_t max_K = c.hidden_size;
    uint32_t max_M = c.hidden_size;
    auto track_w = [&](const M5LinearWeight& w) {
        if (!w.data) return;
        if (w.cols > max_K) max_K = w.cols;
        if (w.rows > max_M) max_M = w.rows;
    };
    for (const M5LayerWeights& lw : eng->layers) {
        track_w(lw.gdp_in_proj);    track_w(lw.gdp_out_proj);
        track_w(lw.qkv_proj);       track_w(lw.q_proj);
        track_w(lw.k_proj);         track_w(lw.v_proj);
        track_w(lw.o_proj);         track_w(lw.idx_q_proj);
        track_w(lw.idx_k_proj);     track_w(lw.idx_w_proj);
        track_w(lw.mlp_up_proj);    track_w(lw.mlp_down_proj);
        track_w(lw.fc1_latent_proj); track_w(lw.fc2_latent_proj);
        track_w(lw.shared_up_proj); track_w(lw.shared_down_proj);
    }
    const uint32_t prealloc_T = std::max(min_T, eng->max_work_tokens);
    return m5_prefill_prealloc_for_capture(
        prealloc_T, max_K, max_M,
        c.n_routed_experts, c.num_experts_per_tok, c.moe_latent_size,
        eng->stream);
}

bool warmup_prefill_chunk_graphs(M5Engine* eng) {
    if (!eng) return false;
    eng->prefill_graphs.destroy();
    const uint32_t T = eng->opts.prefill_chunk;
    if (!eng->opts.use_cuda_graph || !m5_prefill_graph_enabled() ||
        T < 64u || T > eng->max_work_tokens || eng->layers.empty()) {
        return true;
    }

    const M5ModelConfig& c = eng->cfg;
    if (!ensure_prefill_capture_prealloc_for_t(eng, T)) {
        return true; /* cleanly stay on eager prefill */
    }
    if (!ensure_decode_graph_resources(eng) || !eng->decode_graphs.capture_stream) {
        return true;
    }

    M5Engine::M5PrefillGraphCache& pg = eng->prefill_graphs;
    pg.breaks.clear();
    for (uint32_t l = 0u; l < c.num_hidden_layers; ++l) {
        const M5LayerWeights& lw = eng->layers[l];
        if (lw.type == M5_LAYER_GDP || lw.type == M5_LAYER_SHORTCUT_MOE_GDP) {
            pg.breaks.push_back(M5Engine::M5PrefillBreak{l, false, false});
        } else if (lw.type == M5_LAYER_FULL_ATTN || lw.type == M5_LAYER_SHORTCUT_MOE_ATTN) {
            pg.breaks.push_back(M5Engine::M5PrefillBreak{l, true, (c.index_topk > 0u && lw.has_indexer)});
        }
    }
    const uint32_t n_breaks = static_cast<uint32_t>(pg.breaks.size());
    const uint32_t n_segs   = n_breaks + 1u;
    pg.segs.resize(n_segs);
    pg.captured_T   = T;
    pg.has_straddle = (c.index_topk > 0u && T > c.index_topk);

    cudaStream_t cap_st = eng->decode_graphs.capture_stream;
    auto capture_one = [&](uint32_t seg_idx, uint32_t variant) -> bool {
        M5DecodeGraphSlot& slot = pg.segs[seg_idx][variant];
        if (cudaStreamBeginCapture(cap_st, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
            cudaGetLastError();
            slot.failed = true;
            return false;
        }
        enqueue_prefill_segment(eng, seg_idx, T, variant, cap_st);
        const cudaError_t ce = cudaStreamEndCapture(cap_st, &slot.graph);
        if (ce != cudaSuccess || !slot.graph) {
            if (slot.graph) { cudaGraphDestroy(slot.graph); slot.graph = nullptr; }
            cudaGetLastError();
            slot.failed = true;
            return false;
        }
        const cudaError_t ie = cudaGraphInstantiate(&slot.exec, slot.graph, 0);
        cudaGraphDestroy(slot.graph);
        slot.graph = nullptr;
        if (ie != cudaSuccess || !slot.exec) {
            slot.exec  = nullptr;
            cudaGetLastError();
            slot.failed = true;
            return false;
        }
        if (eng->stream) {
            (void)cudaGraphUpload(slot.exec, eng->stream);
        }
        return true;
    };

    bool all_ok = true;
    for (uint32_t s = 0u; s < n_breaks && all_ok; ++s) {
        if (!capture_one(s, 0u)) { all_ok = false; break; }
        if (pg.breaks[s].is_attn && pg.breaks[s].has_indexer) {
            if (!capture_one(s, 1u)) { all_ok = false; break; }
            if (pg.has_straddle && !capture_one(s, 2u)) { all_ok = false; break; }
        }
    }
    if (all_ok) {
        if (!capture_one(n_breaks, 0u) || !capture_one(n_breaks, 1u)) {
            all_ok = false;
        }
    }

    if (!all_ok) {
        std::fprintf(stderr, "[m5_engine] Prefill chunk CUDA Graph warmup fell back to eager for T=%u\n", T);
        pg.destroy();
        return true;
    }
    pg.ready = true;
    return true;
}

bool try_run_prefill_chunk_graphed(M5Engine* eng, uint32_t sess, uint32_t start_pos, uint32_t T,
                                   bool tail_last_only) {
    if (!eng || !eng->opts.use_cuda_graph || !m5_prefill_graph_enabled()) return false;
    const M5Engine::M5PrefillGraphCache& pg = eng->prefill_graphs;
    if (!pg.ready || T != pg.captured_T) return false;

    const M5ModelConfig& c = eng->cfg;
    const bool has_sdsa    = (c.index_topk > 0u);
    const bool need_sparse = has_sdsa && (start_pos + T > c.index_topk);
    const bool is_straddle = need_sparse && (start_pos < c.index_topk);
    if (is_straddle && !(start_pos == 0u && pg.has_straddle)) {
        return false;
    }

    const uint32_t attn_var = !need_sparse ? 0u : (is_straddle ? 2u : 1u);
    const uint32_t tail_var = tail_last_only ? 1u : 0u;
    const uint32_t n_breaks = static_cast<uint32_t>(pg.breaks.size());

    const size_t conv_stride = (size_t)c.gdp_conv_dim() * (c.gdp_conv_kernel - 1u);
    const size_t ssm_stride  = (size_t)c.gdp_num_heads * c.gdp_key_head_dim * c.gdp_head_dim;
    const int32_t* page_table = eng->d_page_tables + (size_t)sess * eng->max_pages_per_seq;
    cudaStream_t st = eng->stream;

    for (uint32_t s = 0u; s < n_breaks; ++s) {
        const M5Engine::M5PrefillBreak& br = pg.breaks[s];
        const uint32_t var = (br.is_attn && br.has_indexer) ? attn_var : 0u;
        cudaGraphExec_t exec = pg.segs[s][var].exec;
        if (!exec || cudaGraphLaunch(exec, st) != cudaSuccess) return false;

        const M5LayerWeights& lw = eng->layers[br.layer_idx];
        if (!br.is_attn) {
            const uint32_t g = lw.gdp_idx;
            launch_gdp_prefill(
                eng->d_mixer_proj, lw.gdp_conv_w, lw.gdp_A_log, lw.gdp_dt_bias, lw.gdp_norm_w,
                eng->gdp_conv_states[g] + (size_t)sess * conv_stride,
                eng->gdp_ssm_states[g]  + (size_t)sess * ssm_stride,
                eng->d_mixer_tmp, T,
                c.gdp_num_heads, c.gdp_key_head_dim, c.gdp_head_dim,
                c.gdp_conv_kernel, c.gdp_num_householder,
                c.gdp_norm_eps, c.gdp_has_g_clamp, c.gdp_g_clamp_value, st);
        } else {
            const uint32_t a = lw.attn_idx;
            const bool use_sdsa_l    = (c.index_topk > 0u && lw.has_indexer);
            const bool need_sparse_l = use_sdsa_l && (start_pos + T > c.index_topk);
            const uint32_t sdsa_row_off  = (need_sparse_l && start_pos < c.index_topk) ? (c.index_topk - start_pos) : 0u;
            const uint32_t sdsa_t_sparse = need_sparse_l ? (T - sdsa_row_off) : 0u;

            launch_kv_write_prefill_ex(
                eng->d_k_buf, eng->d_v_buf, use_sdsa_l ? eng->d_idx_k : nullptr,
                eng->k_pools[a], eng->v_pools[a],
                eng->kv_fp8 ? eng->k_scale_pools[a] : nullptr,
                eng->kv_fp8 ? eng->v_scale_pools[a] : nullptr,
                use_sdsa_l ? eng->idx_k_pools[a] : nullptr,
                (use_sdsa_l && eng->idx_fp8) ? eng->idx_k_scale_pools[a] : nullptr,
                page_table, start_pos, T,
                M5_KV_PAGE_TOKENS, c.head_dim, c.index_head_dim, eng->kv_fp8, eng->idx_fp8, st);

            if (need_sparse_l) {
                constexpr size_t kSdsaBudgetBytes = 256ull * 1024ull * 1024ull;
                const size_t alloc_stride = ((size_t)eng->opts.max_ctx + 3u) & ~size_t(3u);
                const size_t alloc_row_b  = alloc_stride * sizeof(float);
                const uint32_t budget_rows = (alloc_row_b > 0u)
                    ? static_cast<uint32_t>(std::min<size_t>((size_t)eng->max_work_tokens, kSdsaBudgetBytes / alloc_row_b))
                    : eng->max_work_tokens;
                const uint32_t alloc_rows = std::min<uint32_t>(
                    eng->max_work_tokens,
                    std::max<uint32_t>(std::max<uint32_t>(64u, eng->opts.max_batch), budget_rows));
                const size_t cap_floats  = (size_t)alloc_rows * alloc_stride;
                const size_t step_stride = ((size_t)(start_pos + T) + 3u) & ~size_t(3u);
                uint32_t sub_cap = (step_stride > 0u)
                    ? static_cast<uint32_t>(std::min<size_t>((size_t)eng->max_work_tokens, cap_floats / step_stride))
                    : eng->max_work_tokens;
                if (sub_cap >= 16u) sub_cap &= ~15u;
                if (sub_cap == 0u)  sub_cap = 1u;
                if (const char* env = std::getenv("SPARKLES_M5_SDSA_SCORE_MAX_ROWS")) {
                    if (env[0] != '\0') {
                        const unsigned long v = std::strtoul(env, nullptr, 10);
                        if (v > 0ul && (uint32_t)v < sub_cap) sub_cap = (uint32_t)v;
                    }
                }
                const uint32_t idx_q_stride = (lw.idx_multi_head ? lw.idx_n_heads : 1u) * c.index_head_dim;
                for (uint32_t sub_off = 0u; sub_off < sdsa_t_sparse; sub_off += sub_cap) {
                    const uint32_t sub_T = std::min(sub_cap, sdsa_t_sparse - sub_off);
                    launch_sdsa_select_topk_ex(
                        eng->d_idx_q + (size_t)sub_off * idx_q_stride,
                        eng->idx_k_pools[a],
                        eng->idx_fp8 ? eng->idx_k_scale_pools[a] : nullptr,
                        page_table, start_pos + sdsa_row_off + sub_off, sub_T,
                        M5_KV_PAGE_TOKENS, c.index_head_dim, c.index_topk,
                        eng->d_sdsa_scores,
                        eng->d_sdsa_topk + (size_t)(sdsa_row_off + sub_off) * c.index_topk,
                        eng->d_sdsa_counts + sdsa_row_off + sub_off,
                        eng->idx_fp8, st,
                        lw.idx_multi_head ? (eng->d_idx_w + (size_t)sub_off * lw.idx_n_heads) : nullptr,
                        lw.idx_n_heads);
                }
            }

            launch_nope_mqa_prefill(
                eng->d_q_buf, eng->k_pools[a], eng->v_pools[a],
                eng->kv_fp8 ? eng->k_scale_pools[a] : nullptr,
                eng->kv_fp8 ? eng->v_scale_pools[a] : nullptr,
                page_table,
                need_sparse_l ? eng->d_sdsa_topk : nullptr,
                need_sparse_l ? eng->d_sdsa_counts : nullptr,
                eng->d_mixer_tmp, start_pos, T,
                c.num_attention_heads, c.head_dim,
                M5_KV_PAGE_TOKENS, c.index_topk,
                1.0f / std::sqrt((float)c.head_dim), eng->kv_fp8, st);
        }
    }

    cudaGraphExec_t tail_exec = pg.segs[n_breaks][tail_var].exec;
    return tail_exec != nullptr && cudaGraphLaunch(tail_exec, st) == cudaSuccess;
}

size_t kv_pg_data_b(const M5ModelConfig& c, bool fp8) {
    return (size_t)M5_KV_PAGE_TOKENS * c.head_dim * (fp8 ? 1u : 2u);
}

size_t kv_pg_scale_b(const M5ModelConfig& c, bool fp8) {
    return fp8 ? (size_t)M5_KV_PAGE_TOKENS * (c.head_dim / 32u) * sizeof(float) : 0u;
}

size_t kv_pg_idx_b(const M5ModelConfig& c, bool idx_fp8) {
    return (c.index_topk > 0u)
        ? (size_t)M5_KV_PAGE_TOKENS * c.index_head_dim * (idx_fp8 ? 1u : 2u)
        : 0u;
}

size_t kv_pg_idx_scale_b(const M5ModelConfig& c, bool idx_fp8) {
    return (c.index_topk > 0u && idx_fp8)
        ? (size_t)M5_KV_PAGE_TOKENS * (c.index_head_dim / 32u) * sizeof(float)
        : 0u;
}

size_t m5_eng_vmm_chunk_for_bytes(size_t bytes) {
    if (bytes >= (256ULL << 20)) return (4ULL << 20);
    if (bytes >= (2ULL << 20))   return (2ULL << 20);
    return (4ULL << 20);
}

bool m5_eng_vmm_demand_enabled() {
    const char* env = std::getenv("SPARKLES_M5_VMM_DEMAND");
    if (env != nullptr && env[0] != '\0') {
        return std::strcmp(env, "0") != 0;
    }
    return true;
}

uint64_t m5_read_proc_memtotal_bytes() {
    std::ifstream f("/proc/meminfo");
    if (f) {
        std::string line;
        while (std::getline(f, line)) {
            if (line.compare(0, 9, "MemTotal:") == 0) {
                const char* p = line.c_str() + 9;
                while (*p == ' ' || *p == '\t') ++p;
                const unsigned long long kib = std::strtoull(p, nullptr, 10);
                if (kib > 0ull) return (uint64_t)kib * 1024ull;
            }
        }
    }
    size_t free_b = 0u, tot_b = 0u;
    if (cudaMemGetInfo(&free_b, &tot_b) == cudaSuccess && tot_b > 0u) {
        return (uint64_t)tot_b;
    }
    return 0ull;
}

inline uint32_t m5_decode_graph_bucket(uint32_t B, uint32_t max_batch) noexcept {
    if (B <= 8u) return B;
    uint32_t bk = B;
    if (B <= 12u)      bk = 12u;
    else if (B <= 16u) bk = 16u;
    else if (B <= 24u) bk = 24u;
    else if (B <= 32u) bk = 32u;
    return std::min(bk, max_batch);
}

bool m5_kv_ensure_pages_mapped(M5Engine* eng, uint32_t min_pages, cudaStream_t zero_stream) {
    if (!eng || min_pages == 0u) return true;
    M5EngineVmmState& v = eng->vmm;
    if (!v.kv_active) {
        return m5_vmm_ensure_kv_pages_mapped(eng, min_pages, zero_stream);
    }
    if (min_pages <= v.kv_mapped_pages.load(std::memory_order_acquire)) return true;
    if (min_pages > v.kv_pool_pages) return false;

    std::lock_guard<std::mutex> lk(v.kv_mu);
    if (min_pages <= v.kv_mapped_pages.load(std::memory_order_relaxed)) return true;

    auto map_list = [&](const std::vector<sparkles::VmmSlab*>& slabs, size_t req_bytes) -> bool {
        if (req_bytes == 0u || slabs.empty()) return true;
        for (sparkles::VmmSlab* slab : slabs) {
            if (!slab) continue;
            const size_t before = slab->mapped();
            if (!slab->ensure_mapped(req_bytes, zero_stream)) {
                std::fprintf(stderr, "[m5_engine] KV VmmSlab::ensure_mapped(%zu B) failed\n", req_bytes);
                return false;
            }
            const size_t after = slab->mapped();
            if (after > before) {
                const size_t delta = after - before;
                v.kv_mapped_bytes.fetch_add((uint64_t)delta, std::memory_order_relaxed);
                eng->gpu_bytes += delta;
            }
        }
        return true;
    };

    if (!map_list(v.kv_data_slabs,     (size_t)min_pages * v.pg_data_b))      return false;
    if (!map_list(v.kv_scale_slabs,    (size_t)min_pages * v.pg_scale_b))     return false;
    if (!map_list(v.idx_k_slabs,       (size_t)min_pages * v.pg_idx_b))       return false;
    if (!map_list(v.idx_k_scale_slabs, (size_t)min_pages * v.pg_idx_scale_b)) return false;

    v.kv_mapped_pages.store(min_pages, std::memory_order_release);
    return true;
}

bool m5_kv_ensure_session_mapped(M5Engine* eng, uint32_t sess, uint32_t end_pos, cudaStream_t zero_stream) {
    if (!eng || sess >= eng->opts.max_batch || end_pos == 0u) return true;
    if (!eng->vmm.kv_active) {
        return m5_vmm_ensure_session_kv_mapped(eng, sess, end_pos, zero_stream);
    }
    const uint32_t clamped = std::min(end_pos, eng->opts.max_ctx);
    const uint32_t need_pages = (clamped + M5_KV_PAGE_TOKENS - 1u) / M5_KV_PAGE_TOKENS;
    if (need_pages == 0u) return true;
    if (!eng->opts.paged_kv) {
        const uint32_t max_phys = static_cast<uint32_t>(
            std::min<uint64_t>(eng->kv_pool_pages, (uint64_t)sess * eng->max_pages_per_seq + need_pages));
        return m5_kv_ensure_pages_mapped(eng, max_phys, zero_stream);
    }
    const int32_t* pt = eng->h_page_tables.data() + (size_t)sess * eng->max_pages_per_seq;
    const uint32_t limit = std::min(need_pages, eng->max_pages_per_seq);
    uint32_t max_phys_plus_1 = 0u;
    for (uint32_t p = 0u; p < limit; ++p) {
        const int32_t phys = pt[p];
        if (phys >= 0 && (uint32_t)phys < eng->kv_pool_pages) {
            const uint32_t end_p = (uint32_t)phys + 1u;
            if (end_p > max_phys_plus_1) max_phys_plus_1 = end_p;
        }
    }
    return (max_phys_plus_1 > 0u) ? m5_kv_ensure_pages_mapped(eng, max_phys_plus_1, zero_stream) : true;
}

bool m5_gdp_ensure_slot_mapped(M5Engine* eng, uint32_t sess, cudaStream_t zero_stream) {
    if (!eng) return false;
    M5EngineVmmState& v = eng->vmm;
    if (!v.gdp_active || eng->num_gdp_layers == 0u) return true;
    if (sess >= v.gdp_total_slots) return false;
    if (sess < v.gdp_contig_slots.load(std::memory_order_acquire)) return true;

    std::lock_guard<std::mutex> lk(v.gdp_mu);
    if (sess < v.gdp_slot_mapped.size() && v.gdp_slot_mapped[sess] != 0u) return true;

    const size_t conv_off = (size_t)sess * v.gdp_conv_stride_b;
    const size_t ssm_off  = (size_t)sess * v.gdp_ssm_stride_b;
    for (uint32_t g = 0u; g < eng->num_gdp_layers; ++g) {
        if (g < v.gdp_conv_slabs.size() && v.gdp_conv_slabs[g] && v.gdp_conv_stride_b > 0u) {
            const size_t before = v.gdp_conv_slabs[g]->mapped();
            if (!v.gdp_conv_slabs[g]->ensure_range_mapped(conv_off, v.gdp_conv_stride_b, zero_stream)) {
                return false;
            }
            const size_t after = v.gdp_conv_slabs[g]->mapped();
            if (after > before) {
                const size_t delta = after - before;
                v.gdp_mapped_bytes.fetch_add((uint64_t)delta, std::memory_order_relaxed);
                eng->gpu_bytes += delta;
            }
        }
        if (g < v.gdp_ssm_slabs.size() && v.gdp_ssm_slabs[g] && v.gdp_ssm_stride_b > 0u) {
            const size_t before = v.gdp_ssm_slabs[g]->mapped();
            if (!v.gdp_ssm_slabs[g]->ensure_range_mapped(ssm_off, v.gdp_ssm_stride_b, zero_stream)) {
                return false;
            }
            const size_t after = v.gdp_ssm_slabs[g]->mapped();
            if (after > before) {
                const size_t delta = after - before;
                v.gdp_mapped_bytes.fetch_add((uint64_t)delta, std::memory_order_relaxed);
                eng->gpu_bytes += delta;
            }
        }
    }
    if (sess < v.gdp_slot_mapped.size()) {
        v.gdp_slot_mapped[sess] = 1u;
        uint32_t contig = v.gdp_contig_slots.load(std::memory_order_relaxed);
        while (contig < v.gdp_slot_mapped.size() && v.gdp_slot_mapped[contig] != 0u) {
            ++contig;
        }
        v.gdp_contig_slots.store(contig, std::memory_order_release);
    }
    return true;
}

} /* anonymous namespace */

/* ============================================================================
 * Queries, Stream & Slot / Page Management
 * ============================================================================ */

const M5ModelConfig* m5_engine_config(const M5Engine* eng) { return eng ? &eng->cfg : nullptr; }
double m5_engine_gpu_allocated_gb(const M5Engine* eng) {
    if (!eng) return 0.0;
    double gb = (double)eng->gpu_bytes / (1024.0 * 1024.0 * 1024.0);
    if (eng->mtp)    gb += m5_mtp_gpu_allocated_gb(eng->mtp);
    if (eng->vision) gb += m5_vision_gpu_allocated_gb(eng->vision);
    return gb;
}
uint32_t m5_engine_max_batch(const M5Engine* eng)         { return eng ? eng->opts.max_batch : 0u; }
uint32_t m5_engine_max_ctx(const M5Engine* eng)           { return eng ? eng->opts.max_ctx : 0u; }
uint32_t m5_engine_prefill_chunk_cap(const M5Engine* eng) { return eng ? eng->opts.prefill_chunk : 0u; }
bool     m5_engine_is_paged_kv(const M5Engine* eng)       { return eng && eng->opts.paged_kv; }
uint32_t m5_engine_kv_pool_pages(const M5Engine* eng)     { return eng ? eng->kv_pool_pages : 0u; }
uint32_t m5_engine_max_pages_per_seq(const M5Engine* eng) { return eng ? eng->max_pages_per_seq : 0u; }
bool     m5_engine_is_kv_fp8(const M5Engine* eng)         { return eng && eng->kv_fp8; }
M5DenseQuantMode m5_engine_dense_mode(const M5Engine* eng) { return eng ? eng->opts.dense_mode : M5_DENSE_AUTO; }
bool     m5_engine_has_sdsa(const M5Engine* eng)          { return eng && eng->cfg.index_topk > 0u; }
M5WeightFormat m5_engine_expert_format(const M5Engine* eng) { return eng ? eng->expert_format : M5_WEIGHT_BF16; }
bool     m5_engine_has_mtp(const M5Engine* eng)           { return eng && eng->mtp && m5_mtp_is_ready(eng->mtp); }
uint32_t m5_engine_mtp_depth(const M5Engine* eng)         { return m5_engine_has_mtp(eng) ? m5_mtp_depth(eng->mtp) : 0u; }
void     m5_engine_set_runtime_mtp_depth(M5Engine* eng, uint32_t depth) {
    if (eng && eng->mtp && m5_mtp_is_ready(eng->mtp)) {
        m5_mtp_set_runtime_depth(eng->mtp, depth);
    }
}
/* M5 executes its own GB10-calibrated per-B adaptive depth controller inside m5_mtp.cu
 * using per-slot accept_ema, so disable the scheduler's Qwen4-prior BatchMtpAdaptiveState
 * (avoiding wasted kd=2 warmup cycles on B=2 and s1 EMA pollution from B>=5 AR waves). */
bool     m5_engine_mtp_adaptive(const M5Engine* eng)      { (void)eng; return false; }
uint32_t m5_engine_mtp_slot_pos(const M5Engine* eng, uint32_t sess) {
    return m5_engine_has_mtp(eng) ? m5_mtp_slot_pos(eng->mtp, sess) : 0u;
}
void m5_engine_mtp_depth_hist(const M5Engine* eng, uint64_t out_hist[8]) {
    if (!out_hist) return;
    for (uint32_t i = 0u; i < 8u; ++i) out_hist[i] = 0ull;
    if (m5_engine_has_mtp(eng)) m5_mtp_get_depth_hist(eng->mtp, out_hist);
}
bool     m5_engine_use_suffix(const M5Engine* eng)        { return eng && eng->opts.use_suffix; }
void     m5_engine_set_use_suffix(M5Engine* eng, bool enabled) {
    if (eng) eng->opts.use_suffix = enabled;
}
bool     m5_engine_has_vision(const M5Engine* eng)        { return eng && eng->vision && m5_vision_is_ready(eng->vision); }
bool     m5_engine_vision_is_fp8(const M5Engine* eng)     { return m5_engine_has_vision(eng) && m5_vision_is_fp8(eng->vision); }
bool m5_engine_ensure_graph_resources(M5Engine* eng) {
    return ensure_decode_graph_resources(eng);
}

bool m5_engine_warmup_serving_graphs(M5Engine* eng, double* out_warmup_ms) {
    if (out_warmup_ms) *out_warmup_ms = 0.0;
    if (!eng) return false;

    const auto t0 = std::chrono::steady_clock::now();
    /* Wave 23C: Build compact O(1) Tekken numeric token table once for Cycle/Counter Suffix. */
    m5_ensure_vocab_num_table(eng);
    /* Wave 22A: Pre-transpose immutable dense MXFP8/NVFP4 W_sf_T and init pinned token ring
     * even when CUDA graphs are disabled so A/B runs get zero-sync chunk handoff & cached W_sf_T. */
    register_engine_immutable_wsf(eng, eng->stream);
    eng->prefill_tok_ring.init(eng->max_work_tokens);

    if (!eng->opts.use_cuda_graph) {
        cudaStreamSynchronize(eng->stream);
        if (out_warmup_ms) {
            *out_warmup_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - t0).count();
        }
        return true;
    }

    if (!ensure_decode_graph_resources(eng)) return false;

    /* Ensure dummy warmup KV page(s) and GDP slot 0 are physically backed before graph capture/upload. */
    if (eng->kv_pool_pages > 0u) {
        if (!m5_kv_ensure_pages_mapped(eng, 1u, eng->stream)) return false;
        if (!m5_kv_ensure_session_mapped(eng, 0u, 1u, eng->stream)) return false;
    }
    if (!m5_gdp_ensure_slot_mapped(eng, 0u, eng->stream)) return false;

    /* Pre-zero transient per-step input buffers (never touches session KV/GDP state). */
    const uint32_t max_b = eng->opts.max_batch;
    const uint32_t zero_tok_n = std::min(eng->max_work_tokens, std::max(max_b, M5DecodeGraphCache::MAX_VERIFY_T));
    if (eng->d_token_ids && zero_tok_n > 0u) cudaMemsetAsync(eng->d_token_ids, 0, (size_t)zero_tok_n * sizeof(int32_t), eng->stream);
    if (eng->d_slot_ids)  cudaMemsetAsync(eng->d_slot_ids,  0, (size_t)max_b * sizeof(uint32_t), eng->stream);
    if (eng->d_positions) cudaMemsetAsync(eng->d_positions, 0, (size_t)max_b * sizeof(uint32_t), eng->stream);
    if (eng->d_seq_lens)  cudaMemsetAsync(eng->d_seq_lens,  0, (size_t)max_b * sizeof(uint32_t), eng->stream);
    if (eng->d_sampling)  cudaMemsetAsync(eng->d_sampling,  0, (size_t)max_b * sizeof(M5SamplingParams), eng->stream);
    if (eng->decode_graphs.d_verify_meta) {
        cudaMemsetAsync(eng->decode_graphs.d_verify_meta, 0,
                        M5DecodeGraphCache::VERIFY_META_WORDS * sizeof(uint32_t), eng->stream);
    }
    cudaStreamSynchronize(eng->stream);

    struct WarmupGuard {
        M5Engine* e;
        explicit WarmupGuard(M5Engine* eng_) : e(eng_) { e->decode_graphs.in_warmup = true; }
        ~WarmupGuard() { e->decode_graphs.in_warmup = false; }
    } guard(eng);

    const uint32_t cap_b = std::min(max_b, M5DecodeGraphCache::MAX_GRAPH_B);
    const bool capture_sparse = engine_has_sdsa_layers(eng) && (eng->opts.max_ctx > eng->cfg.index_topk);
    const bool capture_q2     = m5_engine_has_lm_head_q2(eng);
    const bool capture_stoch  = m5_has_exact_stoch_screen(eng);
    const bool prune_exact_full = capture_q2 && capture_stoch;
    const uint32_t q2_max_t    = capture_q2 ? eng->q2_lm_head->max_T : 0u;
    const uint32_t stoch_max_t = capture_stoch ? eng->q2_lm_head->stoch_max_T : 0u;

    bool ok = true;
    auto warm_decode_b = [&](uint32_t b, bool warm_exact_full) {
        if (warm_exact_full) {
            if (!ensure_decode_graph(eng, b, false, M5LmHeadMode::kExactFull)) ok = false;
            if (capture_sparse && !ensure_decode_graph(eng, b, true, M5LmHeadMode::kExactFull)) ok = false;
        }
        if (capture_q2 && b <= q2_max_t) {
            if (!ensure_decode_graph(eng, b, false, M5LmHeadMode::kQ2Greedy)) ok = false;
            if (capture_sparse && !ensure_decode_graph(eng, b, true, M5LmHeadMode::kQ2Greedy)) ok = false;
        }
        if (capture_stoch && b <= stoch_max_t) {
            if (!ensure_decode_graph(eng, b, false, M5LmHeadMode::kExactStoch)) ok = false;
            if (capture_sparse && !ensure_decode_graph(eng, b, true, M5LmHeadMode::kExactStoch)) ok = false;
        }
    };

    /* Stage 3B-1: Keep b = 1..8 exact (B=1 also keeps ExactFull pre-warmed for echo/logprobs/penalties),
     * bucket b = 9..32 into {12, 16, 24, 32}, and lazy-capture ExactFull for B >= 2 when both Q2Greedy
     * and ExactStoch are active (cutting ~366 -> ~168 44-layer graphs while preserving lazy_graph_captures == 0). */
    const uint32_t exact_cap = std::min(cap_b, 8u);
    for (uint32_t b = 1u; b <= exact_cap; ++b) {
        const bool warm_full = (b == 1u) || !prune_exact_full;
        warm_decode_b(b, warm_full);
    }
    if (cap_b > 8u) {
        const uint32_t buckets[4] = {12u, 16u, 24u, 32u};
        uint32_t last_b = exact_cap;
        for (uint32_t raw_b : buckets) {
            const uint32_t b = std::min(raw_b, cap_b);
            if (b > last_b) {
                warm_decode_b(b, !prune_exact_full);
                last_b = b;
            }
            if (b >= cap_b) break;
        }
        if (cap_b > 32u) {
            if (cap_b >= 64u && last_b < 64u) {
                warm_decode_b(64u, !prune_exact_full);
                last_b = 64u;
            }
            if (cap_b != last_b) {
                warm_decode_b(cap_b, !prune_exact_full);
            }
        }
    }

    /* Pre-capture Fork-Join B == 1 (K = 2..8 incl. K=5/7) and B = 2..max_spec_b (K = 2..4)
     * verify graphs (Q2Greedy + ExactStoch; ExactFull lazy when both are active) AND draft graphs. */
    if (eng->mtp && m5_mtp_is_ready(eng->mtp)) {
        const uint32_t max_vk = std::min(1u + m5_mtp_depth(eng->mtp), M5DecodeGraphCache::MAX_VERIFY_K);
        const uint32_t max_vb = std::min({m5_mtp_max_batch_spec(eng->mtp),
                                          eng->opts.max_batch,
                                          M5DecodeGraphCache::MAX_VERIFY_B});
        for (uint32_t b = 1u; b <= max_vb; ++b) {
            const uint32_t k_cap = (b == 1u) ? max_vk : M5DecodeGraphCache::MAX_VERIFY_BATCH_K;
            const uint32_t b_max_vk = std::min(1u + m5_mtp_max_kd_for_batch(eng->mtp, b), k_cap);
            for (uint32_t k = 2u; k <= b_max_vk; ++k) {
                if (!prune_exact_full) {
                    if (!ensure_verify_graph(eng, b, k, false, M5LmHeadMode::kExactFull)) ok = false;
                    if (capture_sparse && !ensure_verify_graph(eng, b, k, true, M5LmHeadMode::kExactFull)) ok = false;
                }
                if (capture_q2 && (b * k) <= q2_max_t) {
                    if (!ensure_verify_graph(eng, b, k, false, M5LmHeadMode::kQ2Greedy)) ok = false;
                    if (capture_sparse && !ensure_verify_graph(eng, b, k, true, M5LmHeadMode::kQ2Greedy)) ok = false;
                }
                if (capture_stoch && (b * k) <= stoch_max_t) {
                    if (!ensure_verify_graph(eng, b, k, false, M5LmHeadMode::kExactStoch)) ok = false;
                    if (capture_sparse && !ensure_verify_graph(eng, b, k, true, M5LmHeadMode::kExactStoch)) ok = false;
                }
            }
        }
        /* Wave 21A / 23C: Pre-capture B == 1 linear Q2-greedy Suffix Big-Jump verify graphs (K in {16, 32, 64})
         * so high-confidence verbatim/structured jumps incur 0 lazy captures (dense & sparse). */
        const uint32_t bj_max_k = eng->suffix_runtime_enabled() ? m5_suffix_bigjump_max_k() : 0u;
        if (capture_q2 && bj_max_k >= 16u && m5_mtp_depth(eng->mtp) > 0u) {
            if (bj_max_k >= 64u && eng->max_work_tokens >= 64u) {
                (void)ensure_prefill_capture_prealloc_for_t(eng, 64u);
            }
            const uint32_t bj_ks[M5DecodeGraphCache::NUM_BIGJUMP_K] = {16u, 32u, 64u};
            for (uint32_t bj_k : bj_ks) {
                if (bj_k > bj_max_k || bj_k > q2_max_t || bj_k > eng->max_work_tokens) continue;
                if (!ensure_verify_graph(eng, 1u, bj_k, false, M5LmHeadMode::kQ2Greedy)) ok = false;
                if (capture_sparse && !ensure_verify_graph(eng, 1u, bj_k, true, M5LmHeadMode::kQ2Greedy)) ok = false;
            }
        }
        if (!m5_mtp_warmup_draft_graphs(eng, eng->mtp)) ok = false;
    }

    /* Warm cuBLASLt + native SM121 TMA (T >= 64) Tensor Core prefill handles, workspace, and
     * staging buffers on pure scratch tensors (never touches session KV or GDP state) so the
     * very first live prefill chunk pays 0 cold init / TMA / cuBLASLt setup latency. */
    if (eng->max_work_tokens >= 16u && eng->d_x_norm && eng->d_mixer_proj && !eng->layers.empty()) {
        const M5ModelConfig& c = eng->cfg;
        const uint32_t warm_T = (eng->max_work_tokens >= 64u) ? 64u : 16u;
        cudaMemsetAsync(eng->d_x_norm, 0, (size_t)warm_T * c.hidden_size * sizeof(__nv_bfloat16), eng->stream);
        bool warmed_linear = false;
        bool warmed_bf16   = false;
        bool warmed_router = false;
        for (const M5LayerWeights& lw : eng->layers) {
            if (!warmed_linear) {
                const M5LinearWeight* w_ptr = nullptr;
                if ((lw.type == M5_LAYER_GDP || lw.type == M5_LAYER_SHORTCUT_MOE_GDP) && lw.gdp_in_proj.data) {
                    w_ptr = &lw.gdp_in_proj;
                } else if (lw.type == M5_LAYER_FULL_ATTN || lw.type == M5_LAYER_SHORTCUT_MOE_ATTN) {
                    if (lw.fused_qkv && lw.qkv_proj.data) w_ptr = &lw.qkv_proj;
                    else if (!lw.fused_qkv && lw.q_proj.data) w_ptr = &lw.q_proj;
                }
                if (w_ptr && w_ptr->cols == c.hidden_size && w_ptr->rows >= 16u) {
                    launch_linear_bf16(eng->d_x_norm, *w_ptr, eng->d_mixer_proj, 16u, false, eng->stream);
                    if (warm_T >= 64u) {
                        launch_linear_bf16(eng->d_x_norm, *w_ptr, eng->d_mixer_proj, 64u, false, eng->stream);
                    }
                    warmed_linear = true;
                    if (w_ptr->format == M5_WEIGHT_BF16) warmed_bf16 = true;
                }
            }
            if (!warmed_bf16 &&
                (lw.type == M5_LAYER_SHORTCUT_MOE_ATTN || lw.type == M5_LAYER_SHORTCUT_MOE_GDP) &&
                lw.fc1_latent_proj.data && lw.fc1_latent_proj.format == M5_WEIGHT_BF16 &&
                lw.fc1_latent_proj.cols == c.hidden_size && lw.fc1_latent_proj.rows >= 16u) {
                launch_linear_bf16(eng->d_x_norm, lw.fc1_latent_proj, eng->d_mixer_proj, 16u, false, eng->stream);
                warmed_bf16 = true;
            }
            if (!warmed_router &&
                (lw.type == M5_LAYER_SHORTCUT_MOE_ATTN || lw.type == M5_LAYER_SHORTCUT_MOE_GDP) &&
                (lw.gate_w_bf16 || lw.gate_w_fp32) &&
                eng->d_topk_ids && eng->d_topk_w) {
                launch_m5_moe_router(
                    eng->d_x_norm, lw.gate_w_bf16, lw.gate_w_fp32, lw.e_score_bias,
                    eng->d_topk_ids, eng->d_topk_w,
                    16u, c.hidden_size, c.n_routed_experts, c.num_experts_per_tok,
                    c.routed_scaling_factor, c.router_bias_space, eng->stream);
                if (warm_T >= 64u) {
                    launch_m5_moe_router(
                        eng->d_x_norm, lw.gate_w_bf16, lw.gate_w_fp32, lw.e_score_bias,
                        eng->d_topk_ids, eng->d_topk_w,
                        64u, c.hidden_size, c.n_routed_experts, c.num_experts_per_tok,
                        c.routed_scaling_factor, c.router_bias_space, eng->stream);
                }
                warmed_router = true;
            }
            if (warmed_linear && warmed_bf16 && warmed_router) break;
        }
    }

    /* Wave 22A: Pre-warm prefill chunk segment CUDA graphs (never executes kernels,
     * leaves KV/GDP/MTP state 100% pristine and lazy_graph_captures == 0). */
    if (!warmup_prefill_chunk_graphs(eng)) ok = false;

    cudaStreamSynchronize(eng->stream);
    eng->prefill_tok_ring.mark_all_idle();
    eng->lazy_graph_captures.store(0ull, std::memory_order_relaxed);
    if (out_warmup_ms) {
        *out_warmup_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
    }
    return ok;
}

bool m5_engine_init_lm_head_q2(M5Engine* eng) {
    namespace q2ns = sparkles::sm121::lm_head_q2;
    if (eng) m5_ensure_vocab_num_table(eng);
    if (!eng || !eng->opts.use_lm_head_q2) return true;
    const M5ModelConfig& c = eng->cfg;
    const M5LinearWeight& w = eng->lm_head;
    if (!w.data || c.vocab_size == 0u || c.hidden_size < 128u || (c.hidden_size & 127u) != 0u) {
        return true; /* Unsupported synthetic/small shape: cleanly stay on exact lm_head */
    }
    const bool fmt_ok =
        (w.format == M5_WEIGHT_MXFP8 && w.scale != nullptr) ||
        (w.format == M5_WEIGHT_BF16) ||
        (w.format == M5_WEIGHT_FP8_CHANNEL && w.scale_f32 != nullptr) ||
        (w.format == M5_WEIGHT_FP8_TENSOR);
    if (!fmt_ok) return true;

    const auto t0 = std::chrono::steady_clock::now();
    const uint32_t V = c.vocab_size;
    const uint32_t H = c.hidden_size;
    const uint32_t base_verify_t = (eng->opts.use_mtp && c.num_nextn_predict_layers > 0u)
        ? ((eng->opts.max_batch == 1u)
               ? M5DecodeGraphCache::MAX_VERIFY_K
               : std::min(eng->opts.max_batch * M5DecodeGraphCache::MAX_VERIFY_BATCH_K,
                          M5DecodeGraphCache::MAX_VERIFY_T))
        : 1u;
    const uint32_t bj_verify_t = (eng->opts.use_mtp && c.num_nextn_predict_layers > 0u &&
                                  eng->suffix_runtime_enabled() && m5_suffix_bigjump_max_k() >= 16u)
        ? std::min(m5_suffix_bigjump_max_k(), std::min(eng->max_work_tokens, M5DecodeGraphCache::MAX_VERIFY_T))
        : 1u;
    const uint32_t max_verify_t = std::max(base_verify_t, bj_verify_t);
    const uint32_t max_T = std::max(std::min(eng->opts.max_batch, M5DecodeGraphCache::MAX_GRAPH_B),
                                    std::max(1u, max_verify_t));
    const uint32_t stoch_max_T = std::max(std::min(eng->opts.max_batch, M5DecodeGraphCache::MAX_GRAPH_B),
                                          std::max(1u, base_verify_t));
    constexpr uint32_t kMaxCandidates = 1024u;

    auto* q2s = new M5LmHeadQ2State();
    q2s->max_T          = max_T;
    q2s->stoch_max_T    = stoch_max_T;
    q2s->max_candidates = kMaxCandidates;

    const size_t codes_bytes = q2ns::q2_codes_bytes(V, H);
    const size_t meta_bytes  = q2ns::q2_meta_bytes(V, H);
    const size_t ws_bytes    = q2ns::workspace_bytes((int)max_T, (int)kMaxCandidates, V, H);

    uint8_t* d_codes = eng->alloc_gpu<uint8_t>(codes_bytes);
    uint8_t* d_meta  = eng->alloc_gpu<uint8_t>(meta_bytes);
    uint8_t* d_ws    = eng->alloc_gpu<uint8_t>(ws_bytes);
    q2s->d_tokens    = eng->alloc_gpu<int32_t>(max_T);
    q2s->d_fallback  = eng->alloc_gpu<uint32_t>(max_T);
    q2s->d_greedy_sp = eng->alloc_gpu<M5SamplingParams>(1u);

    bool ok = (d_codes != nullptr) && (d_meta != nullptr) && (d_ws != nullptr) &&
              (q2s->d_tokens != nullptr) && (q2s->d_fallback != nullptr) &&
              (q2s->d_greedy_sp != nullptr);
    if (ok) {
        q2s->weights.codes = reinterpret_cast<uint32_t*>(d_codes);
        q2s->weights.meta  = reinterpret_cast<__half2*>(d_meta);
        q2s->weights.V     = V;
        q2s->weights.H     = H;
        ok = q2s->ws.bind(d_ws, ws_bytes, (int)max_T, (int)kMaxCandidates, V, H);
    }
    if (ok) {
        ok = (cudaMallocHost(&q2s->h_tokens,   (size_t)max_T * sizeof(int32_t))  == cudaSuccess) &&
             (cudaMallocHost(&q2s->h_fallback, (size_t)max_T * sizeof(uint32_t)) == cudaSuccess);
    }
    if (ok) {
        std::memset(q2s->h_tokens,   0, (size_t)max_T * sizeof(int32_t));
        std::memset(q2s->h_fallback, 0, (size_t)max_T * sizeof(uint32_t));
        M5SamplingParams greedy_sp{};
        greedy_sp.temperature      = 0.0f;
        greedy_sp.top_p            = 1.0f;
        greedy_sp.min_p            = 0.0f;
        greedy_sp.top_k            = 0u;
        greedy_sp.presence_penalty = 0.0f;
        greedy_sp.presence_reset   = false;
        ok = (cudaMemsetAsync(d_ws,            0, ws_bytes,                           eng->stream) == cudaSuccess) &&
             (cudaMemsetAsync(q2s->d_tokens,   0, (size_t)max_T * sizeof(int32_t),    eng->stream) == cudaSuccess) &&
             (cudaMemsetAsync(q2s->d_fallback, 0, (size_t)max_T * sizeof(uint32_t),   eng->stream) == cudaSuccess) &&
             (cudaMemcpyAsync(q2s->d_greedy_sp, &greedy_sp, sizeof(M5SamplingParams),
                              cudaMemcpyHostToDevice, eng->stream) == cudaSuccess);
    }
    if (ok) {
        cudaError_t berr = cudaErrorInvalidValue;
        if (w.format == M5_WEIGHT_MXFP8 && w.scale != nullptr) {
            q2ns::Mxfp8G32WeightView vw{};
            vw.data   = reinterpret_cast<const uint8_t*>(w.data);
            vw.scales = w.scale;
            vw.V      = w.rows;
            vw.H      = w.cols;
            berr = q2ns::build_q2_from_mxfp8_g32(vw, q2s->weights, eng->stream);
        } else if (w.format == M5_WEIGHT_BF16) {
            q2ns::Bf16WeightView vw{};
            vw.data = reinterpret_cast<const __nv_bfloat16*>(w.data);
            vw.V    = w.rows;
            vw.H    = w.cols;
            berr = q2ns::build_q2_from_bf16(vw, q2s->weights, eng->stream);
        } else if (w.format == M5_WEIGHT_FP8_CHANNEL && w.scale_f32 != nullptr) {
            q2ns::Fp8RowWeightView vw{};
            vw.data         = reinterpret_cast<const uint8_t*>(w.data);
            vw.row_scales   = w.scale_f32;
            vw.V            = w.rows;
            vw.H            = w.cols;
            vw.global_scale = 1.0f;
            berr = q2ns::build_q2_from_fp8_rowscale(vw, q2s->weights, eng->stream);
        } else if (w.format == M5_WEIGHT_FP8_TENSOR) {
            q2ns::Fp8RowWeightView vw{};
            vw.data         = reinterpret_cast<const uint8_t*>(w.data);
            vw.row_scales   = nullptr;
            vw.V            = w.rows;
            vw.H            = w.cols;
            vw.global_scale = w.scale2;
            berr = q2ns::build_q2_from_fp8_rowscale(vw, q2s->weights, eng->stream);
        }
        ok = (berr == cudaSuccess) && (cudaStreamSynchronize(eng->stream) == cudaSuccess);
    }

    if (!ok) {
        cudaGetLastError();
        if (q2s->h_tokens)   cudaFreeHost(q2s->h_tokens);
        if (q2s->h_fallback) cudaFreeHost(q2s->h_fallback);
        delete q2s;
        return false;
    }

    q2s->ready    = true;
    q2s->build_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();

    /* Wave 19D: Build certified exact T > 0 AffQ4-b64 + Cauchy-Schwarz screening table.
     * Controlled by kill switch SPARKLES_M5_LM_HEAD_PCA32=0 / SPARKLES_M5_LM_HEAD_STOCH_SCREEN=0. */
    if (stoch_screen_env_enabled()) {
        namespace sns = sparkles::sm121::lm_head_exact_stoch;
        const auto ts0 = std::chrono::steady_clock::now();
        constexpr uint32_t kStochMaxCand = 8192u;
        q2s->stoch_max_candidates = kStochMaxCand;

        const size_t q4_codes_b = sns::q4_codes_bytes(V, H);
        const size_t q4_meta_b  = sns::q4_meta_bytes(V, H);
        const size_t q4_err_b   = sns::q4_err_bytes(V);
        const size_t q4_ws_b    = sns::workspace_bytes((int)stoch_max_T, (int)kStochMaxCand, V, H);

        uint8_t* d_q4_codes = eng->alloc_gpu<uint8_t>(q4_codes_b);
        uint8_t* d_q4_meta  = eng->alloc_gpu<uint8_t>(q4_meta_b);
        float*   d_q4_err   = eng->alloc_gpu<float>(q4_err_b / sizeof(float));
        float*   d_q4_mwl2  = eng->alloc_gpu<float>(1u);
        uint8_t* d_q4_ws    = eng->alloc_gpu<uint8_t>(q4_ws_b);
        q2s->d_stoch_params   = eng->alloc_gpu<sns::StochSampleParams>(stoch_max_T);
        q2s->d_stoch_tokens   = eng->alloc_gpu<int32_t>(stoch_max_T);
        q2s->d_stoch_fallback = eng->alloc_gpu<uint32_t>(stoch_max_T);
        q2s->d_stoch_fb_slot  = eng->alloc_gpu<uint32_t>(1u);
        q2s->d_stoch_fb_sp    = eng->alloc_gpu<M5SamplingParams>(1u);

        bool sok = (d_q4_codes != nullptr) && (d_q4_meta != nullptr) &&
                   (d_q4_err != nullptr) && (d_q4_mwl2 != nullptr) && (d_q4_ws != nullptr) &&
                   (q2s->d_stoch_params != nullptr) && (q2s->d_stoch_tokens != nullptr) &&
                   (q2s->d_stoch_fallback != nullptr) && (q2s->d_stoch_fb_slot != nullptr) &&
                   (q2s->d_stoch_fb_sp != nullptr);
        if (sok) {
            q2s->stoch_weights.codes      = reinterpret_cast<uint32_t*>(d_q4_codes);
            q2s->stoch_weights.meta       = reinterpret_cast<__half2*>(d_q4_meta);
            q2s->stoch_weights.row_err_l2 = d_q4_err;
            q2s->stoch_weights.d_max_w_l2 = d_q4_mwl2;
            q2s->stoch_weights.V          = V;
            q2s->stoch_weights.H          = H;
            sok = q2s->stoch_ws.bind(d_q4_ws, q4_ws_b, (int)stoch_max_T, (int)kStochMaxCand, V, H);
        }
        if (sok) {
            sok = (cudaMallocHost(&q2s->h_stoch_params,   (size_t)stoch_max_T * sizeof(sns::StochSampleParams)) == cudaSuccess) &&
                  (cudaMallocHost(&q2s->h_stoch_tokens,   (size_t)stoch_max_T * sizeof(int32_t)) == cudaSuccess) &&
                  (cudaMallocHost(&q2s->h_stoch_fallback, (size_t)stoch_max_T * sizeof(uint32_t)) == cudaSuccess);
        }
        if (sok) {
            for (uint32_t i = 0u; i < stoch_max_T; ++i) {
                q2s->h_stoch_params[i] = sns::StochSampleParams{};
                q2s->h_stoch_params[i].temperature = 0.6f;
                q2s->h_stoch_params[i].min_p       = 0.005f;
                q2s->h_stoch_tokens[i]   = 0;
                q2s->h_stoch_fallback[i] = 0u;
            }
            sok = (cudaMemsetAsync(d_q4_ws,              0, q4_ws_b,                                 eng->stream) == cudaSuccess) &&
                  (cudaMemsetAsync(q2s->d_stoch_tokens,  0, (size_t)stoch_max_T * sizeof(int32_t),   eng->stream) == cudaSuccess) &&
                  (cudaMemsetAsync(q2s->d_stoch_fallback,0, (size_t)stoch_max_T * sizeof(uint32_t),  eng->stream) == cudaSuccess) &&
                  (cudaMemsetAsync(q2s->d_stoch_fb_slot, 0, sizeof(uint32_t),                        eng->stream) == cudaSuccess) &&
                  (cudaMemsetAsync(q2s->d_stoch_fb_sp,   0, sizeof(M5SamplingParams),                eng->stream) == cudaSuccess) &&
                  (cudaMemcpyAsync(q2s->d_stoch_params, q2s->h_stoch_params,
                                   (size_t)stoch_max_T * sizeof(sns::StochSampleParams),
                                   cudaMemcpyHostToDevice, eng->stream) == cudaSuccess);
        }
        if (sok) {
            cudaError_t serr = cudaErrorInvalidValue;
            if (w.format == M5_WEIGHT_MXFP8 && w.scale != nullptr) {
                sns::Mxfp8G32WeightView vw{};
                vw.data   = reinterpret_cast<const uint8_t*>(w.data);
                vw.scales = w.scale;
                vw.V      = w.rows;
                vw.H      = w.cols;
                serr = sns::build_q4_from_mxfp8_g32(vw, q2s->stoch_weights, eng->stream);
            } else if (w.format == M5_WEIGHT_BF16) {
                sns::Bf16WeightView vw{};
                vw.data = reinterpret_cast<const __nv_bfloat16*>(w.data);
                vw.V    = w.rows;
                vw.H    = w.cols;
                serr = sns::build_q4_from_bf16(vw, q2s->stoch_weights, eng->stream);
            } else if (w.format == M5_WEIGHT_FP8_CHANNEL && w.scale_f32 != nullptr) {
                sns::Fp8RowWeightView vw{};
                vw.data         = reinterpret_cast<const uint8_t*>(w.data);
                vw.row_scales   = w.scale_f32;
                vw.V            = w.rows;
                vw.H            = w.cols;
                vw.global_scale = 1.0f;
                serr = sns::build_q4_from_fp8_rowscale(vw, q2s->stoch_weights, eng->stream);
            } else if (w.format == M5_WEIGHT_FP8_TENSOR) {
                sns::Fp8RowWeightView vw{};
                vw.data         = reinterpret_cast<const uint8_t*>(w.data);
                vw.row_scales   = nullptr;
                vw.V            = w.rows;
                vw.H            = w.cols;
                vw.global_scale = w.scale2;
                serr = sns::build_q4_from_fp8_rowscale(vw, q2s->stoch_weights, eng->stream);
            }
            sok = (serr == cudaSuccess) && (cudaStreamSynchronize(eng->stream) == cudaSuccess);
        }
        if (sok) {
            q2s->stoch_ready    = true;
            q2s->stoch_build_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - ts0).count();
        } else {
            cudaGetLastError();
            if (q2s->h_stoch_params)   { cudaFreeHost(q2s->h_stoch_params);   q2s->h_stoch_params   = nullptr; }
            if (q2s->h_stoch_tokens)   { cudaFreeHost(q2s->h_stoch_tokens);   q2s->h_stoch_tokens   = nullptr; }
            if (q2s->h_stoch_fallback) { cudaFreeHost(q2s->h_stoch_fallback); q2s->h_stoch_fallback = nullptr; }
            q2s->stoch_ready = false;
        }
    }

    eng->q2_lm_head = q2s;
    return true;
}

void m5_engine_destroy_lm_head_q2(M5Engine* eng) {
    if (!eng || !eng->q2_lm_head) return;
    M5LmHeadQ2State* q2s = eng->q2_lm_head;
    q2s->destroy_stoch_graphs();
    if (q2s->h_stoch_params)   { cudaFreeHost(q2s->h_stoch_params);   q2s->h_stoch_params   = nullptr; }
    if (q2s->h_stoch_tokens)   { cudaFreeHost(q2s->h_stoch_tokens);   q2s->h_stoch_tokens   = nullptr; }
    if (q2s->h_stoch_fallback) { cudaFreeHost(q2s->h_stoch_fallback); q2s->h_stoch_fallback = nullptr; }
    if (q2s->h_tokens)         { cudaFreeHost(q2s->h_tokens);         q2s->h_tokens         = nullptr; }
    if (q2s->h_fallback)       { cudaFreeHost(q2s->h_fallback);       q2s->h_fallback       = nullptr; }
    delete q2s;
    eng->q2_lm_head = nullptr;
}

bool m5_engine_has_lm_head_q2(const M5Engine* eng) {
    return eng && eng->q2_lm_head && eng->q2_lm_head->ready;
}

bool m5_engine_get_q2_lm_head_view(const M5Engine* eng, M5Q2LmHeadView* out) {
    if (!out) return false;
    *out = M5Q2LmHeadView{};
    if (!eng || !eng->q2_lm_head || !eng->q2_lm_head->ready ||
        !eng->q2_lm_head->weights.codes || !eng->q2_lm_head->weights.meta ||
        eng->q2_lm_head->weights.V == 0u || eng->q2_lm_head->weights.H == 0u) {
        return false;
    }
    out->codes = eng->q2_lm_head->weights.codes;
    out->meta  = eng->q2_lm_head->weights.meta;
    out->V     = eng->q2_lm_head->weights.V;
    out->H     = eng->q2_lm_head->weights.H;
    return true;
}

uint64_t m5_engine_q2_calls(const M5Engine* eng) {
    return eng ? eng->q2_calls.load(std::memory_order_relaxed) : 0ull;
}

uint64_t m5_engine_q2_fallbacks(const M5Engine* eng) {
    return eng ? eng->q2_fallbacks.load(std::memory_order_relaxed) : 0ull;
}

uint64_t m5_engine_stoch_calls(const M5Engine* eng) {
    return (eng && eng->q2_lm_head) ? eng->q2_lm_head->stoch_calls.load(std::memory_order_relaxed) : 0ull;
}

uint64_t m5_engine_stoch_fallbacks(const M5Engine* eng) {
    return (eng && eng->q2_lm_head) ? eng->q2_lm_head->stoch_fallbacks.load(std::memory_order_relaxed) : 0ull;
}

bool m5_engine_finalize_vmm_and_modules(M5Engine* eng,
                                        bool enable_mtp,
                                        bool enable_lm_head_q2,
                                        uint32_t explicit_kv_pool_pages) {
    if (!eng) return false;
    const M5ModelConfig& c = eng->cfg;
    M5EngineVmmState& v = eng->vmm;
    int cur_dev = 0;
    (void)cudaGetDevice(&cur_dev);

    auto free_tracked_alloc = [&](void* ptr, size_t bytes) {
        if (!ptr) return;
        for (auto it = eng->gpu_allocs.begin(); it != eng->gpu_allocs.end(); ++it) {
            if (it->ptr == ptr) {
                if (it->dev != 0) cudaSetDevice(it->dev);
                cudaFree(ptr);
                if (it->dev != 0) cudaSetDevice(0);
                eng->gpu_allocs.erase(it);
                if (eng->gpu_bytes >= bytes) eng->gpu_bytes -= bytes;
                else                         eng->gpu_bytes = 0u;
                return;
            }
        }
    };

    const uint32_t pad_slots = (eng->opts.max_batch > 8u)
        ? M5EngineVmmState::MAX_BUCKET_PAD_SLOTS
        : 0u;
    const uint32_t total_slots = eng->opts.max_batch + pad_slots;

    /* 1. Replace eager GDP conv & SSM pools with demand-paged VmmSlab backing
     *    (slot 0 mapped at boot, remaining slots + isolated bucket pad slots on demand)
     *    BEFORE m5_mtp_create_from_engine() caches eng->gdp_*_states pointers! */
    if (eng->num_gdp_layers > 0u) {
        const size_t conv_stride_b = (size_t)c.gdp_conv_dim() * (c.gdp_conv_kernel - 1u) * sizeof(__nv_bfloat16);
        const size_t ssm_stride_b  = (size_t)c.gdp_num_heads * c.gdp_key_head_dim * c.gdp_head_dim * sizeof(float);
        const size_t conv_total_b  = (size_t)total_slots * conv_stride_b;
        const size_t ssm_total_b   = (size_t)total_slots * ssm_stride_b;
        const size_t old_conv_b    = (size_t)eng->opts.max_batch * conv_stride_b;
        const size_t old_ssm_b     = (size_t)eng->opts.max_batch * ssm_stride_b;

        std::vector<std::unique_ptr<sparkles::VmmSlab>> new_conv_slabs(eng->num_gdp_layers);
        std::vector<std::unique_ptr<sparkles::VmmSlab>> new_ssm_slabs(eng->num_gdp_layers);
        const bool demand_lazy = m5_eng_vmm_demand_enabled();
        bool gdp_ok = true;
        for (uint32_t g = 0u; g < eng->num_gdp_layers && gdp_ok; ++g) {
            auto cs = std::make_unique<sparkles::VmmSlab>();
            auto ss = std::make_unique<sparkles::VmmSlab>();
            const size_t conv_init = demand_lazy ? conv_stride_b : conv_total_b;
            const size_t ssm_init  = demand_lazy ? ssm_stride_b  : ssm_total_b;
            if (!cs->reserve(conv_total_b, (2ULL << 20), conv_init, cur_dev) ||
                !ss->reserve(ssm_total_b,  (2ULL << 20), ssm_init,  cur_dev)) {
                gdp_ok = false;
                break;
            }
            new_conv_slabs[g] = std::move(cs);
            new_ssm_slabs[g]  = std::move(ss);
        }
        if (!gdp_ok) {
            std::fprintf(stderr, "[m5_engine] Failed to reserve VmmSlab GDP state pools\n");
            return false;
        }
        for (uint32_t g = 0u; g < eng->num_gdp_layers; ++g) {
            free_tracked_alloc(eng->gdp_conv_states[g], old_conv_b);
            free_tracked_alloc(eng->gdp_ssm_states[g],  old_ssm_b);
            eng->gdp_conv_states[g] = static_cast<__nv_bfloat16*>(new_conv_slabs[g]->data());
            eng->gdp_ssm_states[g]  = static_cast<float*>(new_ssm_slabs[g]->data());
            const size_t mapped_b   = new_conv_slabs[g]->mapped() + new_ssm_slabs[g]->mapped();
            eng->gpu_bytes += mapped_b;
            v.gdp_mapped_bytes.fetch_add((uint64_t)mapped_b, std::memory_order_relaxed);
        }
        v.gdp_conv_slabs    = std::move(new_conv_slabs);
        v.gdp_ssm_slabs     = std::move(new_ssm_slabs);
        v.gdp_conv_stride_b = conv_stride_b;
        v.gdp_ssm_stride_b  = ssm_stride_b;
        v.gdp_total_slots   = total_slots;
        v.gdp_slot_mapped.assign(total_slots, demand_lazy ? 0u : 1u);
        if (total_slots > 0u) v.gdp_slot_mapped[0] = 1u;
        v.gdp_contig_slots.store(demand_lazy ? (total_slots > 0u ? 1u : 0u) : total_slots,
                                 std::memory_order_release);
        v.gdp_active        = true;
    }

    /* 2. Extend per-slot device tables for isolated bucketed-decode pad slots when max_batch > 8 */
    if (pad_slots > 0u) {
        const size_t old_pt_bytes = (size_t)eng->opts.max_batch * eng->max_pages_per_seq * sizeof(int32_t);
        const size_t new_pt_elems = (size_t)total_slots * eng->max_pages_per_seq;
        int32_t* new_d_pt = eng->alloc_gpu<int32_t>(new_pt_elems);
        if (!new_d_pt) return false;
        free_tracked_alloc(eng->d_page_tables, old_pt_bytes);
        eng->d_page_tables = new_d_pt;
        eng->h_page_tables.assign(new_pt_elems, -1);

        const size_t old_sm_bytes = (size_t)eng->opts.max_batch * eng->seen_mask_words * sizeof(uint32_t);
        const size_t new_sm_elems = (size_t)total_slots * eng->seen_mask_words;
        uint32_t* new_d_sm = eng->alloc_gpu<uint32_t>(new_sm_elems);
        if (!new_d_sm) return false;
        free_tracked_alloc(eng->d_seen_mask, old_sm_bytes);
        eng->d_seen_mask = new_d_sm;
        cudaMemset(eng->d_seen_mask, 0, new_sm_elems * sizeof(uint32_t));

        if (eng->steer_slot_cap < total_slots) {
            const M5SlotSteeringDev inactive_steer{-1, 0.0f, 0.0f, 0u, {0u, 0u, 0u}};
            eng->steer_slot_cap = total_slots;
            eng->h_slot_steer_decode.resize(total_slots, inactive_steer);
            eng->h_slot_steer_prefill.resize(total_slots, inactive_steer);
        }
        v.pad_slot_base  = eng->opts.max_batch;
        v.pad_slot_count = pad_slots;
        v.pad_slot_ready = true;
    }

    /* 3. Initialize MTP now that eng->gdp_*_states hold stable VmmSlab virtual addresses */
    eng->opts.use_mtp = enable_mtp;
    if (eng->opts.use_mtp && c.num_nextn_predict_layers > 0u) {
        eng->mtp = m5_mtp_create_from_engine(eng, eng->model_dir.c_str(),
                                             eng->opts.mtp_depth, eng->opts.mtp_adaptive);
    }

    /* 4. Initialize Q2 greedy + AffQ4-b64 exact stochastic lm_head screening */
    eng->opts.use_lm_head_q2 = enable_lm_head_q2;
    if (const char* env_q2 = std::getenv("SPARKLES_M5_LM_HEAD_Q2")) {
        if (env_q2[0] != '\0' && std::strcmp(env_q2, "0") == 0) {
            eng->opts.use_lm_head_q2 = false;
        }
    }
    if (eng->opts.use_lm_head_q2) {
        if (!m5_engine_init_lm_head_q2(eng)) {
            std::fprintf(stderr, "[m5_engine] Warning: Q2 greedy lm_head init failed; falling back to exact lm_head\n");
        }
    }

    /* 5. Compute UMA-aware kv_pool_pages cap (when explicit_kv_pool_pages == 0) and
     *    install engine-owned VmmSlab KV + DSA indexer pools with live trim_above support. */
    const size_t pg_data_b      = kv_pg_data_b(c, eng->kv_fp8);
    const size_t pg_scale_b     = kv_pg_scale_b(c, eng->kv_fp8);
    const size_t pg_idx_b       = kv_pg_idx_b(c, eng->idx_fp8);
    const size_t pg_idx_scale_b = kv_pg_idx_scale_b(c, eng->idx_fp8);
    const size_t bytes_per_page = (size_t)eng->num_attn_layers *
        (2u * pg_data_b + 2u * pg_scale_b + pg_idx_b + pg_idx_scale_b);

    const uint64_t default_pool_pages = (uint64_t)eng->opts.max_batch * eng->max_pages_per_seq;
    uint32_t target_kv_pages = 0u;
    if (explicit_kv_pool_pages > 0u) {
        target_kv_pages = explicit_kv_pool_pages;
    } else if (bytes_per_page > 0u) {
        const uint64_t uma_total   = m5_read_proc_memtotal_bytes();
        const uint64_t model_bytes = static_cast<uint64_t>(
            std::max(0.0, m5_engine_gpu_allocated_gb(eng)) * (1024.0 * 1024.0 * 1024.0));
        uint64_t max_kv_bytes = (16ULL << 30);
        if (uma_total > 0ull) {
            /* Reserve ~38% of UMA (min 24 GiB) for OS + CUDA graphs + activations + safety margin below 102 GiB,
             * and cap auto KV pool at 16 GiB (~186K pages = ~2.98M tokens on M5 Nano) so long-running prefix
             * caches trigger LRU eviction + VmmSlab::trim_above() well below the 102 GiB GB10 UMA ceiling. */
            const uint64_t reserve_bytes = std::max<uint64_t>(24ULL << 30, (uma_total * 38ULL) / 100ULL);
            const uint64_t avail_for_kv  = (uma_total > reserve_bytes + model_bytes)
                                               ? (uma_total - reserve_bytes - model_bytes)
                                               : (4ULL << 30);
            max_kv_bytes = std::max<uint64_t>(4ULL << 30, std::min<uint64_t>(avail_for_kv, 16ULL << 30));
        }
        if (const char* env_gb = std::getenv("SPARKLES_M5_MAX_KV_GB")) {
            if (env_gb[0] != '\0') {
                const double g = std::strtod(env_gb, nullptr);
                if (g >= 1.0 && g <= 256.0) {
                    max_kv_bytes = static_cast<uint64_t>(g * (1024.0 * 1024.0 * 1024.0));
                }
            }
        }
        uint64_t cap_pages = max_kv_bytes / bytes_per_page;
        /* Always guarantee single-slot max_ctx (e.g. 1 x 1M) + 64 pages fits cleanly. */
        const uint64_t min_pages = (uint64_t)eng->max_pages_per_seq + 64ull;
        if (cap_pages < min_pages) cap_pages = min_pages;
        target_kv_pages = static_cast<uint32_t>(std::min<uint64_t>({
            default_pool_pages, cap_pages, (uint64_t)INT32_MAX
        }));
    } else {
        target_kv_pages = static_cast<uint32_t>(std::min<uint64_t>(default_pool_pages, (uint64_t)INT32_MAX));
    }

    eng->kv_pool_pages      = target_kv_pages;
    eng->opts.kv_pool_pages = explicit_kv_pool_pages;

    if (eng->num_attn_layers > 0u && target_kv_pages > 0u) {
        const bool demand_lazy = m5_eng_vmm_demand_enabled();
        v.pg_data_b      = pg_data_b;
        v.pg_scale_b     = pg_scale_b;
        v.pg_idx_b       = pg_idx_b;
        v.pg_idx_scale_b = pg_idx_scale_b;
        v.kv_pool_pages  = target_kv_pages;

        auto alloc_kv_slab = [&](void** out_ptr, size_t total_bytes,
                                 std::vector<sparkles::VmmSlab*>& cat_vec) -> bool {
            if (total_bytes == 0u) {
                *out_ptr = nullptr;
                return true;
            }
            auto slab = std::make_unique<sparkles::VmmSlab>();
            const size_t chunk_b = m5_eng_vmm_chunk_for_bytes(total_bytes);
            const size_t init_b  = demand_lazy ? 0u : total_bytes;
            if (!slab->reserve(total_bytes, chunk_b, init_b, cur_dev)) {
                std::fprintf(stderr, "[m5_engine] KV VmmSlab::reserve(%zu B) failed\n", total_bytes);
                return false;
            }
            const size_t mapped_b = slab->mapped();
            eng->gpu_bytes += mapped_b;
            if (slab->using_vmm()) {
                v.kv_active = true;
                v.kv_reserved_bytes += (uint64_t)slab->reserved();
                v.kv_mapped_bytes.fetch_add((uint64_t)mapped_b, std::memory_order_relaxed);
                cat_vec.push_back(slab.get());
            }
            *out_ptr = slab->data();
            v.kv_slabs.push_back(std::move(slab));
            return true;
        };

        const size_t data_pool_b      = (size_t)target_kv_pages * pg_data_b;
        const size_t scale_pool_b     = (size_t)target_kv_pages * pg_scale_b;
        const size_t idx_pool_b       = (size_t)target_kv_pages * pg_idx_b;
        const size_t idx_scale_pool_b = (size_t)target_kv_pages * pg_idx_scale_b;

        for (uint32_t a = 0u; a < eng->num_attn_layers; ++a) {
            if (!alloc_kv_slab(&eng->k_pools[a], data_pool_b, v.kv_data_slabs) ||
                !alloc_kv_slab(&eng->v_pools[a], data_pool_b, v.kv_data_slabs)) {
                return false;
            }
            if (eng->kv_fp8) {
                void* ks = nullptr;
                void* vs = nullptr;
                if (!alloc_kv_slab(&ks, scale_pool_b, v.kv_scale_slabs) ||
                    !alloc_kv_slab(&vs, scale_pool_b, v.kv_scale_slabs)) {
                    return false;
                }
                eng->k_scale_pools[a] = static_cast<float*>(ks);
                eng->v_scale_pools[a] = static_cast<float*>(vs);
            }
            if (c.index_topk > 0u) {
                if (!alloc_kv_slab(&eng->idx_k_pools[a], idx_pool_b, v.idx_k_slabs)) {
                    return false;
                }
                if (eng->idx_fp8) {
                    void* iks = nullptr;
                    if (!alloc_kv_slab(&iks, idx_scale_pool_b, v.idx_k_scale_slabs)) {
                        return false;
                    }
                    eng->idx_k_scale_pools[a] = static_cast<float*>(iks);
                }
            }
        }
        v.kv_mapped_pages.store(demand_lazy ? 0u : target_kv_pages, std::memory_order_release);
    }

    /* Re-populate page tables (identity for live slots up to kv_pool_pages; -1 for pad slots) */
    const size_t pt_elems = (size_t)total_slots * eng->max_pages_per_seq;
    eng->h_page_tables.assign(pt_elems, -1);
    for (uint32_t b = 0u; b < eng->opts.max_batch; ++b) {
        for (uint32_t p = 0u; p < eng->max_pages_per_seq; ++p) {
            const uint64_t pid = (uint64_t)b * eng->max_pages_per_seq + p;
            if (pid < (uint64_t)eng->kv_pool_pages) {
                eng->h_page_tables[(size_t)b * eng->max_pages_per_seq + p] = static_cast<int32_t>(pid);
            }
        }
    }
    if (cudaMemcpy(eng->d_page_tables, eng->h_page_tables.data(),
                   pt_elems * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess) {
        return false;
    }
    return true;
}

size_t m5_engine_trim_kv_vmm(M5Engine* eng, uint32_t max_live_page_plus_one) {
    if (!eng) return 0u;
    if (eng->stream) (void)cudaStreamSynchronize(eng->stream);
    M5EngineVmmState& v = eng->vmm;
    size_t total_freed = 0u;

    if (v.kv_active) {
        std::lock_guard<std::mutex> lk(v.kv_mu);
        auto trim_list = [&](const std::vector<sparkles::VmmSlab*>& slabs, size_t keep_bytes) -> size_t {
            size_t freed = 0u;
            for (sparkles::VmmSlab* slab : slabs) {
                if (!slab) continue;
                freed += slab->trim_above(keep_bytes);
            }
            return freed;
        };
        const size_t freed_kv =
            trim_list(v.kv_data_slabs,     (size_t)max_live_page_plus_one * v.pg_data_b) +
            trim_list(v.kv_scale_slabs,    (size_t)max_live_page_plus_one * v.pg_scale_b) +
            trim_list(v.idx_k_slabs,       (size_t)max_live_page_plus_one * v.pg_idx_b) +
            trim_list(v.idx_k_scale_slabs, (size_t)max_live_page_plus_one * v.pg_idx_scale_b);
        if (freed_kv > 0u) {
            const uint64_t prev_m = v.kv_mapped_bytes.load(std::memory_order_relaxed);
            v.kv_mapped_bytes.store((prev_m >= freed_kv) ? (prev_m - freed_kv) : 0ull,
                                    std::memory_order_release);
            if (eng->gpu_bytes >= freed_kv) eng->gpu_bytes -= freed_kv;
            else                            eng->gpu_bytes = 0u;
            total_freed += freed_kv;
        }
        const uint32_t cur_mp = v.kv_mapped_pages.load(std::memory_order_relaxed);
        if (max_live_page_plus_one < cur_mp) {
            v.kv_mapped_pages.store(max_live_page_plus_one, std::memory_order_release);
        }
    }

    /* When completely idle (0 live KV pages and all non-zero sessions at pos 0),
     * also trim GDP recurrent state VMM slabs above slot 0 (reclaiming idle slots + pad slots). */
    if (v.gdp_active && max_live_page_plus_one == 0u) {
        bool all_upper_idle = true;
        for (uint32_t s = 1u; s < eng->sess_pos.size(); ++s) {
            if (eng->sess_pos[s] != 0u) {
                all_upper_idle = false;
                break;
            }
        }
        if (all_upper_idle) {
            std::lock_guard<std::mutex> lk(v.gdp_mu);
            size_t freed_gdp = 0u;
            for (auto& slab : v.gdp_conv_slabs) {
                if (slab) freed_gdp += slab->trim_above(v.gdp_conv_stride_b);
            }
            for (auto& slab : v.gdp_ssm_slabs) {
                if (slab) freed_gdp += slab->trim_above(v.gdp_ssm_stride_b);
            }
            if (freed_gdp > 0u) {
                const uint64_t prev_m = v.gdp_mapped_bytes.load(std::memory_order_relaxed);
                v.gdp_mapped_bytes.store((prev_m >= freed_gdp) ? (prev_m - freed_gdp) : 0ull,
                                         std::memory_order_release);
                if (eng->gpu_bytes >= freed_gdp) eng->gpu_bytes -= freed_gdp;
                else                             eng->gpu_bytes = 0u;
                total_freed += freed_gdp;
            }
            if (v.gdp_slot_mapped.size() > 1u) {
                std::fill(v.gdp_slot_mapped.begin() + 1u, v.gdp_slot_mapped.end(), 0u);
                v.gdp_contig_slots.store(1u, std::memory_order_release);
            }
        }
    }
    return total_freed;
}

bool m5_engine_ensure_gdp_slot_mapped(M5Engine* eng, uint32_t sess) {
    return eng ? m5_gdp_ensure_slot_mapped(eng, sess, eng->stream) : false;
}

bool m5_engine_ensure_kv_pages_mapped_list(M5Engine* eng, const int32_t* pages, uint32_t num_pages) {
    if (!eng || num_pages == 0u) return true;
    if (!pages) return false;
    uint32_t max_phys_plus_1 = 0u;
    for (uint32_t i = 0u; i < num_pages; ++i) {
        const int32_t pid = pages[i];
        if (pid >= 0 && (uint32_t)pid < eng->kv_pool_pages) {
            const uint32_t end_p = (uint32_t)pid + 1u;
            if (end_p > max_phys_plus_1) max_phys_plus_1 = end_p;
        }
    }
    return (max_phys_plus_1 > 0u) ? m5_kv_ensure_pages_mapped(eng, max_phys_plus_1, eng->stream) : true;
}

void m5_engine_set_q2_screen_params_for_test(M5Engine* eng,
                                             float margin_lo,
                                             float margin_hi,
                                             float ambiguity_guard) {
    if (!eng || !eng->q2_lm_head || !eng->q2_lm_head->ready) return;
    if (eng->stream) cudaStreamSynchronize(eng->stream);
    eng->q2_lm_head->params.margin_lo       = margin_lo;
    eng->q2_lm_head->params.margin_hi       = margin_hi;
    eng->q2_lm_head->params.ambiguity_guard = ambiguity_guard;
    /* Invalidate cached Q2/Stoch CUDA graphs so updated kernel-arg params take effect immediately. */
    eng->decode_graphs.invalidate_graphs();
    eng->q2_lm_head->destroy_stoch_graphs();
}

bool m5_engine_can_use_q2_greedy(const M5Engine* eng,
                                 float temperature,
                                 bool need_logprobs,
                                 bool echo,
                                 bool has_logit_bias,
                                 bool has_penalties) {
    if (!m5_engine_has_lm_head_q2(eng)) return false;
    return sparkles::sm121::lm_head_q2::can_use_q2_greedy_screen(
        temperature, need_logprobs, echo, has_logit_bias, has_penalties);
}

uint64_t m5_engine_lazy_graph_captures(const M5Engine* eng) {
    return eng ? eng->lazy_graph_captures.load(std::memory_order_relaxed) : 0ull;
}

void m5_engine_sync_stream(M5Engine* eng) {
    if (eng && eng->stream) {
        cudaStreamSynchronize(eng->stream);
        eng->prefill_tok_ring.mark_all_idle();
    }
}

void m5_engine_reset_session(M5Engine* eng, uint32_t sess) {
    if (!eng || sess >= eng->opts.max_batch) return;
    eng->clear_slot_snap_links(sess);
    eng->sess_pos[sess] = 0u;
    eng->reset_slot_suffix_state(sess);
    if (!m5_gdp_ensure_slot_mapped(eng, sess, eng->stream)) return;
    const size_t conv_b = (size_t)eng->cfg.gdp_conv_dim() * (eng->cfg.gdp_conv_kernel - 1u) * sizeof(__nv_bfloat16);
    const size_t ssm_b  = (size_t)eng->cfg.gdp_num_heads * eng->cfg.gdp_key_head_dim * eng->cfg.gdp_head_dim * sizeof(float);
    for (uint32_t g = 0u; g < eng->num_gdp_layers; ++g) {
        cudaMemsetAsync(reinterpret_cast<uint8_t*>(eng->gdp_conv_states[g]) + (size_t)sess * conv_b, 0, conv_b, eng->stream);
        cudaMemsetAsync(reinterpret_cast<uint8_t*>(eng->gdp_ssm_states[g])  + (size_t)sess * ssm_b,  0, ssm_b,  eng->stream);
    }
    if (eng->d_seen_mask && eng->seen_mask_words > 0u) {
        cudaMemsetAsync(eng->d_seen_mask + (size_t)sess * eng->seen_mask_words, 0,
                        eng->seen_mask_words * sizeof(uint32_t), eng->stream);
    }
    if (sess < eng->h_vocab_mask_active.size() && eng->h_vocab_mask_active[sess]) {
        eng->h_vocab_mask_active[sess] = 0u;
        if (eng->active_vocab_mask_cnt > 0u) eng->active_vocab_mask_cnt -= 1u;
        if (eng->d_vocab_mask_active) {
            cudaMemcpyAsync(eng->d_vocab_mask_active + sess,
                            eng->h_vocab_mask_active.data() + sess, sizeof(uint8_t),
                            cudaMemcpyHostToDevice, eng->stream);
        }
    }
    if (eng->mtp) m5_mtp_reset_slot(eng->mtp, sess);
}

bool m5_engine_set_slot_vocab_mask(M5Engine* eng, uint32_t sess, const uint32_t* mask_words, uint32_t num_words) {
    if (!eng || sess >= eng->opts.max_batch) return false;
    if (sess >= eng->h_vocab_mask_active.size()) {
        eng->h_vocab_mask_active.resize(eng->opts.max_batch, 0u);
    }
    if (!mask_words || num_words == 0u) {
        if (eng->h_vocab_mask_active[sess]) {
            eng->h_vocab_mask_active[sess] = 0u;
            if (eng->active_vocab_mask_cnt > 0u) eng->active_vocab_mask_cnt -= 1u;
            if (eng->d_vocab_mask_active) {
                cudaMemcpyAsync(eng->d_vocab_mask_active + sess,
                                eng->h_vocab_mask_active.data() + sess, sizeof(uint8_t),
                                cudaMemcpyHostToDevice, eng->stream);
            }
        }
        return true;
    }
    const uint32_t expected_words = (eng->cfg.vocab_size + 31u) / 32u;
    if (num_words != expected_words) return false;

    if (!eng->d_vocab_masks) {
        const size_t mask_bytes = (size_t)eng->opts.max_batch * expected_words * sizeof(uint32_t);
        if (cudaMalloc(&eng->d_vocab_masks, mask_bytes) != cudaSuccess) {
            eng->d_vocab_masks = nullptr;
            return false;
        }
        if (cudaMalloc(&eng->d_vocab_mask_active, (size_t)eng->opts.max_batch * sizeof(uint8_t)) != cudaSuccess) {
            cudaFree(eng->d_vocab_masks);
            eng->d_vocab_masks = nullptr;
            eng->d_vocab_mask_active = nullptr;
            return false;
        }
        cudaMemsetAsync(eng->d_vocab_mask_active, 0,
                        (size_t)eng->opts.max_batch * sizeof(uint8_t), eng->stream);
        eng->vocab_mask_words = expected_words;
    }

    if (cudaMemcpyAsync(eng->d_vocab_masks + (size_t)sess * expected_words, mask_words,
                        (size_t)expected_words * sizeof(uint32_t),
                        cudaMemcpyHostToDevice, eng->stream) != cudaSuccess) {
        return false;
    }
    if (!eng->h_vocab_mask_active[sess]) {
        eng->h_vocab_mask_active[sess] = 1u;
        eng->active_vocab_mask_cnt += 1u;
        if (cudaMemcpyAsync(eng->d_vocab_mask_active + sess,
                            eng->h_vocab_mask_active.data() + sess, sizeof(uint8_t),
                            cudaMemcpyHostToDevice, eng->stream) != cudaSuccess) {
            return false;
        }
    }
    return true;
}

uint32_t m5_engine_session_pos(const M5Engine* eng, uint32_t sess) {
    return (eng && sess < eng->opts.max_batch) ? eng->sess_pos[sess] : 0u;
}

bool m5_engine_set_session_pages(M5Engine* eng, uint32_t sess, const int32_t* pages, uint32_t num_pages) {
    if (!eng || sess >= eng->opts.max_batch || num_pages > eng->max_pages_per_seq) return false;
    uint32_t max_phys_plus_1 = 0u;
    int32_t* h_row = eng->h_page_tables.data() + (size_t)sess * eng->max_pages_per_seq;
    for (uint32_t i = 0u; i < eng->max_pages_per_seq; ++i) {
        const int32_t pid = (i < num_pages && pages) ? pages[i] : -1;
        h_row[i] = pid;
        if (pid >= 0 && (uint32_t)pid < eng->kv_pool_pages) {
            const uint32_t end_p = (uint32_t)pid + 1u;
            if (end_p > max_phys_plus_1) max_phys_plus_1 = end_p;
        }
    }
    if (max_phys_plus_1 > 0u && !m5_kv_ensure_pages_mapped(eng, max_phys_plus_1, eng->stream)) {
        return false;
    }
    cudaMemcpyAsync(eng->d_page_tables + (size_t)sess * eng->max_pages_per_seq,
                    h_row, eng->max_pages_per_seq * sizeof(int32_t), cudaMemcpyHostToDevice, eng->stream);
    return true;
}

namespace {

__device__ __forceinline__ void m5_copy_bytes_block(uint8_t* dst, const uint8_t* src, size_t nbytes) {
    if (nbytes == 0u) return;
    if ((((uintptr_t)dst | (uintptr_t)src | nbytes) & 15u) == 0u) {
        uint4*       d4 = reinterpret_cast<uint4*>(dst);
        const uint4* s4 = reinterpret_cast<const uint4*>(src);
        const size_t n4 = nbytes >> 4;
        for (size_t i = threadIdx.x; i < n4; i += blockDim.x) {
            d4[i] = s4[i];
        }
    } else {
        for (size_t i = threadIdx.x; i < nbytes; i += blockDim.x) {
            dst[i] = src[i];
        }
    }
}

__global__ void __launch_bounds__(256) k_m5_copy_kv_page_all_layers(
    uint8_t* const* __restrict__ k_ptrs,
    uint8_t* const* __restrict__ v_ptrs,
    uint8_t* const* __restrict__ ks_ptrs,
    uint8_t* const* __restrict__ vs_ptrs,
    uint8_t* const* __restrict__ idx_ptrs,
    uint8_t* const* __restrict__ idxs_ptrs,
    uint32_t dst_page,
    uint32_t src_page,
    size_t data_b,
    size_t scale_b,
    size_t idx_b,
    size_t idx_scale_b)
{
    const uint32_t a = blockIdx.x;
    #pragma unroll 1
    for (int f = 0; f < 6; ++f) {
        uint8_t* base = nullptr;
        size_t   nb   = 0u;
        if (f == 0)      { base = k_ptrs[a]; nb = data_b; }
        else if (f == 1) { base = v_ptrs[a]; nb = data_b; }
        else if (f == 2) { if (scale_b > 0u && ks_ptrs && vs_ptrs) { base = ks_ptrs[a]; nb = scale_b; } }
        else if (f == 3) { if (scale_b > 0u && ks_ptrs && vs_ptrs) { base = vs_ptrs[a]; nb = scale_b; } }
        else if (f == 4) { if (idx_b > 0u && idx_ptrs) { base = idx_ptrs[a]; nb = idx_b; } }
        else             { if (idx_scale_b > 0u && idxs_ptrs) { base = idxs_ptrs[a]; nb = idx_scale_b; } }
        if (nb > 0u && base) {
            m5_copy_bytes_block(base + (size_t)dst_page * nb, base + (size_t)src_page * nb, nb);
        }
    }
}

template <bool IS_GATHER>
__global__ void __launch_bounds__(256) k_m5_kv_step1_copy(
    uint8_t* const* __restrict__ k_ptrs,
    uint8_t* const* __restrict__ v_ptrs,
    uint8_t* const* __restrict__ ks_ptrs,
    uint8_t* const* __restrict__ vs_ptrs,
    uint8_t* const* __restrict__ idx_ptrs,
    uint8_t* const* __restrict__ idxs_ptrs,
    const int32_t* __restrict__ page_table,
    uint32_t pos,
    uint32_t page_tokens,
    uint8_t* __restrict__ slice_buf,
    size_t tok_kv_b,
    size_t tok_sc_b,
    size_t tok_idx_b,
    size_t tok_idxs_b,
    size_t per_layer_b)
{
    const uint32_t a   = blockIdx.x;
    const uint32_t lp  = pos / page_tokens;
    const uint32_t off = pos % page_tokens;
    const int32_t  pp  = page_table[lp];
    if (pp < 0) return;

    const size_t slot_idx = (size_t)pp * (size_t)page_tokens + (size_t)off;
    uint8_t* cur = slice_buf + (size_t)a * per_layer_b;

    #pragma unroll 1
    for (int f = 0; f < 6; ++f) {
        uint8_t* pool_base = nullptr;
        size_t   field_b   = 0u;
        if (f == 0)      { pool_base = k_ptrs[a]; field_b = tok_kv_b; }
        else if (f == 1) { pool_base = v_ptrs[a]; field_b = tok_kv_b; }
        else if (f == 2) { if (tok_sc_b > 0u && ks_ptrs && vs_ptrs) { pool_base = ks_ptrs[a]; field_b = tok_sc_b; } }
        else if (f == 3) { if (tok_sc_b > 0u && ks_ptrs && vs_ptrs) { pool_base = vs_ptrs[a]; field_b = tok_sc_b; } }
        else if (f == 4) { if (tok_idx_b > 0u && idx_ptrs) { pool_base = idx_ptrs[a]; field_b = tok_idx_b; } }
        else             { if (tok_idxs_b > 0u && idxs_ptrs) { pool_base = idxs_ptrs[a]; field_b = tok_idxs_b; } }
        if (field_b == 0u || !pool_base) continue;
        uint8_t* kv_ptr = pool_base + slot_idx * field_b;
        if constexpr (IS_GATHER) {
            m5_copy_bytes_block(cur, kv_ptr, field_b);
        } else {
            m5_copy_bytes_block(kv_ptr, cur, field_b);
        }
        cur += field_b;
    }
}

struct M5Step1KvLayout {
    size_t tok_kv_b    = 0u;
    size_t tok_sc_b    = 0u;
    size_t tok_idx_b   = 0u;
    size_t tok_idxs_b  = 0u;
    size_t per_layer_b = 0u;
    size_t total_b     = 0u;
};

M5Step1KvLayout compute_step1_kv_layout(const M5Engine* eng) {
    M5Step1KvLayout l{};
    if (!eng || eng->num_attn_layers == 0u) return l;
    const M5ModelConfig& c = eng->cfg;
    l.tok_kv_b    = (size_t)c.head_dim * (eng->kv_fp8 ? 1u : 2u);
    l.tok_sc_b    = eng->kv_fp8 ? ((size_t)(c.head_dim / 32u) * sizeof(float)) : 0u;
    l.tok_idx_b   = (c.index_topk > 0u) ? ((size_t)c.index_head_dim * (eng->idx_fp8 ? 1u : 2u)) : 0u;
    l.tok_idxs_b  = (c.index_topk > 0u && eng->idx_fp8) ? ((size_t)(c.index_head_dim / 32u) * sizeof(float)) : 0u;
    l.per_layer_b = 2u * l.tok_kv_b + 2u * l.tok_sc_b + l.tok_idx_b + l.tok_idxs_b;
    l.total_b     = (size_t)eng->num_attn_layers * l.per_layer_b;
    return l;
}

bool is_exact_replay_hit_ready(const M5Engine* eng,
                               const M5Engine::M5SlotSnapLink& rlink,
                               uint32_t sess,
                               int32_t tok_last,
                               uint32_t start_pos) {
    if (!eng || !rlink.snap || !m5_exact_replay_enabled()) return false;
    if (g_m5_debug_layers.load(std::memory_order_relaxed)) return false;
    if (eng->is_slot_steered(sess, /*for_prefill=*/true)) return false;
    const M5StateSnapshot* snap = rlink.snap;
    if (snap->content_gen != rlink.content_gen || rlink.pos != start_pos) return false;
    const M5Step1ReplayCache& s1 = snap->step1;
    return s1.valid && s1.pos == start_pos && s1.token == tok_last && s1.d_final_hidden != nullptr;
}

bool run_exact_replay_hit(M5Engine* eng,
                          M5StateSnapshot* snap,
                          uint32_t sess,
                          int32_t tok_last,
                          uint32_t start_pos,
                          bool compute_next_token,
                          const M5SamplingParams* sampling,
                          int32_t* next_token_out) {
    if (!eng || !snap) return false;
    const M5ModelConfig& c = eng->cfg;
    cudaStream_t st = eng->stream;
    if (!m5_ensure_snapshot_ptr_tables(eng)) return false;
    if (!m5_kv_ensure_session_mapped(eng, sess, start_pos + 1u, st)) return false;
    if (!m5_gdp_ensure_slot_mapped(eng, sess, st)) return false;

    M5Step1ReplayCache& s1 = snap->step1;
    const M5Step1KvLayout kvl = compute_step1_kv_layout(eng);
    if (eng->num_attn_layers > 0u && kvl.total_b > 0u) {
        if (!s1.d_kv_slice || !eng->d_kv_k_ptrs) return false;
        const int32_t* page_table = eng->d_page_tables + (size_t)sess * eng->max_pages_per_seq;
        k_m5_kv_step1_copy<false><<<eng->num_attn_layers, 256u, 0, st>>>(
            eng->d_kv_k_ptrs, eng->d_kv_v_ptrs, eng->d_kv_ks_ptrs, eng->d_kv_vs_ptrs,
            eng->d_kv_idx_ptrs, eng->d_kv_idxs_ptrs,
            page_table, start_pos, M5_KV_PAGE_TOKENS,
            s1.d_kv_slice, kvl.tok_kv_b, kvl.tok_sc_b, kvl.tok_idx_b, kvl.tok_idxs_b, kvl.per_layer_b);
    }
    if (snap->gdp_total_bytes > 0u) {
        if (!s1.d_post_gdp_bytes) return false;
        m5_launch_gdp_snapshot_scatter(eng, sess, s1.d_post_gdp_bytes,
                                       snap->conv_bytes_per_layer, snap->ssm_bytes_per_layer, st);
    }

    eng->sess_pos[sess] = start_pos + 1u;
    eng->observe_slot_suffix_span(sess, start_pos, &tok_last, 1u);

    __nv_bfloat16* d_slot_h = eng->d_slot_hidden + (size_t)sess * c.hidden_size;
    cudaMemcpyAsync(d_slot_h, s1.d_final_hidden,
                    (size_t)c.hidden_size * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, st);
    if (eng->mtp && m5_mtp_is_ready(eng->mtp)) {
        cudaMemcpyAsync(eng->d_token_ids, &tok_last, sizeof(int32_t), cudaMemcpyHostToDevice, st);
        if (!m5_mtp_ingest_prefill_chunk(eng, eng->mtp, sess, start_pos,
                                         eng->d_token_ids, d_slot_h, 1u)) {
            return false;
        }
    }

    eng->exact_replay_hits.fetch_add(1ull, std::memory_order_relaxed);

    if (compute_next_token) {
        M5SamplingParams sp = sampling ? *sampling : M5SamplingParams{};
        const bool sess_masked = (sess < eng->h_vocab_mask_active.size() && eng->h_vocab_mask_active[sess] != 0u);
        const bool is_pure_greedy =
            (sp.temperature <= 0.0f || sp.top_k == 1u) && (sp.presence_penalty == 0.0f);
        if (is_pure_greedy && s1.has_greedy && !sess_masked) {
            if (sp.presence_reset && eng->d_seen_mask && eng->seen_mask_words > 0u) {
                cudaMemsetAsync(eng->d_seen_mask + (size_t)sess * eng->seen_mask_words, 0,
                                eng->seen_mask_words * sizeof(uint32_t), st);
            }
            if (sess < eng->slot_last_logits_stale.size()) eng->slot_last_logits_stale[sess] = 1u;
            if (cudaStreamSynchronize(st) != cudaSuccess) return false;
            const int32_t tok = s1.greedy_token;
            eng->observe_slot_suffix_cur(sess, start_pos + 1u, tok);
            if (next_token_out) *next_token_out = tok;
            eng->exact_replay_greedy_skips.fetch_add(1ull, std::memory_order_relaxed);
            return true;
        }

        const bool use_stoch_replay =
            !sess_masked &&
            m5_has_exact_stoch_screen(eng) &&
            sparkles::sm121::lm_head_exact_stoch::can_use_exact_stoch_or_topk_screen(
                sp.temperature, sp.min_p, sp.top_k,
                /*need_logprobs=*/false, /*echo=*/false, /*has_logit_bias=*/false,
                /*has_penalties=*/(sp.presence_penalty != 0.0f), sp.top_p);
        if (use_stoch_replay) {
            if (sp.presence_reset && eng->d_seen_mask && eng->seen_mask_words > 0u) {
                cudaMemsetAsync(eng->d_seen_mask + (size_t)sess * eng->seen_mask_words, 0,
                                eng->seen_mask_words * sizeof(uint32_t), st);
            }
            M5LmHeadQ2State* q2s = eng->q2_lm_head;
            q2s->h_stoch_params[0] = to_stoch_params(sp);
            cudaMemcpyAsync(q2s->d_stoch_params, q2s->h_stoch_params,
                            sizeof(sparkles::sm121::lm_head_exact_stoch::StochSampleParams),
                            cudaMemcpyHostToDevice, st);
            cudaMemcpyAsync(eng->d_slot_ids, &sess, sizeof(uint32_t), cudaMemcpyHostToDevice, st);
            if (enqueue_lm_head_exact_stoch_sample(eng, d_slot_h, 1u, st)) {
                M5SamplingParams sp_no_reset = sp;
                sp_no_reset.presence_reset = false;
                int32_t tok = 0;
                if (!resolve_exact_stoch_sample_outputs(eng, d_slot_h, 1u, &sp_no_reset, &sess, &tok, st)) {
                    return false;
                }
                if (sess < eng->slot_last_logits_stale.size()) eng->slot_last_logits_stale[sess] = 1u;
                eng->observe_slot_suffix_cur(sess, start_pos + 1u, tok);
                if (next_token_out) *next_token_out = tok;
                return true;
            }
        }

        launch_lm_head_fp32(d_slot_h, eng->lm_head, eng->d_logits, 1u, st);
        cudaMemcpyAsync(eng->d_last_logits + (size_t)sess * c.vocab_size, eng->d_logits,
                        c.vocab_size * sizeof(float), cudaMemcpyDeviceToDevice, st);
        if (sess < eng->slot_last_logits_stale.size()) eng->slot_last_logits_stale[sess] = 0u;
        cudaMemcpyAsync(eng->d_sampling, &sp, sizeof(M5SamplingParams), cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(eng->d_slot_ids, &sess, sizeof(uint32_t), cudaMemcpyHostToDevice, st);
        if (sess_masked && eng->d_vocab_masks && eng->d_vocab_mask_active) {
            launch_apply_vocab_bitmask(eng->d_logits, eng->d_vocab_masks, eng->d_vocab_mask_active,
                                       eng->d_slot_ids, 1u, c.vocab_size, eng->vocab_mask_words, st);
        }
        launch_sample_tokens(eng->d_logits, 1u, c.vocab_size, eng->d_sampling, eng->d_out_tokens, st,
                             eng->d_seen_mask, eng->d_slot_ids, eng->seen_mask_words);
        int32_t tok = 0;
        cudaMemcpyAsync(&tok, eng->d_out_tokens, sizeof(int32_t), cudaMemcpyDeviceToHost, st);
        if (cudaStreamSynchronize(st) != cudaSuccess) return false;
        if (is_pure_greedy && !s1.has_greedy && !sess_masked) {
            s1.greedy_token = tok;
            s1.has_greedy   = true;
        }
        eng->observe_slot_suffix_cur(sess, start_pos + 1u, tok);
        if (next_token_out) *next_token_out = tok;
    } else {
        if (cudaStreamSynchronize(st) != cudaSuccess) return false;
    }
    return true;
}

inline uint32_t m5_exact_replay_min_pos() {
    static const uint32_t min_pos = []() -> uint32_t {
        if (const char* env = std::getenv("SPARKLES_M5_EXACT_REPLAY_MIN_POS")) {
            if (env[0] != '\0') return (uint32_t)std::strtoul(env, nullptr, 0);
        }
        return 128u;
    }();
    return min_pos;
}

void record_exact_replay_step1(M5Engine* eng,
                               const M5Engine::M5SlotSnapLink& slink,
                               uint32_t sess,
                               int32_t tok_last,
                               uint32_t start_pos,
                               bool has_greedy,
                               int32_t greedy_token) {
    if (!eng || !slink.snap || !m5_exact_replay_enabled()) return;
    if (start_pos < m5_exact_replay_min_pos()) return;
    M5StateSnapshot* snap = slink.snap;
    if (snap->content_gen != slink.content_gen || slink.pos != start_pos) return;
    if (!m5_ensure_snapshot_ptr_tables(eng)) return;

    const M5ModelConfig& c = eng->cfg;
    cudaStream_t st = eng->stream;
    M5Step1ReplayCache& s1 = snap->step1;
    const M5Step1KvLayout kvl = compute_step1_kv_layout(eng);

    if (snap->gdp_total_bytes > 0u && s1.post_gdp_bytes != snap->gdp_total_bytes) {
        if (s1.d_post_gdp_bytes) { cudaFree(s1.d_post_gdp_bytes); s1.d_post_gdp_bytes = nullptr; }
        s1.post_gdp_bytes = 0u;
        if (cudaMalloc(reinterpret_cast<void**>(&s1.d_post_gdp_bytes), snap->gdp_total_bytes) != cudaSuccess) {
            s1.d_post_gdp_bytes = nullptr;
            return;
        }
        s1.post_gdp_bytes = snap->gdp_total_bytes;
    }
    if (kvl.total_b > 0u && s1.kv_slice_bytes != kvl.total_b) {
        if (s1.d_kv_slice) { cudaFree(s1.d_kv_slice); s1.d_kv_slice = nullptr; }
        s1.kv_slice_bytes = 0u;
        if (cudaMalloc(reinterpret_cast<void**>(&s1.d_kv_slice), kvl.total_b) != cudaSuccess) {
            s1.d_kv_slice = nullptr;
            return;
        }
        s1.kv_slice_bytes = kvl.total_b;
    }
    if (s1.hidden_size != c.hidden_size) {
        if (s1.d_final_hidden) { cudaFree(s1.d_final_hidden); s1.d_final_hidden = nullptr; }
        s1.hidden_size = 0u;
        if (cudaMalloc(reinterpret_cast<void**>(&s1.d_final_hidden),
                       (size_t)c.hidden_size * sizeof(__nv_bfloat16)) != cudaSuccess) {
            s1.d_final_hidden = nullptr;
            return;
        }
        s1.hidden_size = c.hidden_size;
    }

    if (eng->num_attn_layers > 0u && kvl.total_b > 0u && eng->d_kv_k_ptrs) {
        const int32_t* page_table = eng->d_page_tables + (size_t)sess * eng->max_pages_per_seq;
        k_m5_kv_step1_copy<true><<<eng->num_attn_layers, 256u, 0, st>>>(
            eng->d_kv_k_ptrs, eng->d_kv_v_ptrs, eng->d_kv_ks_ptrs, eng->d_kv_vs_ptrs,
            eng->d_kv_idx_ptrs, eng->d_kv_idxs_ptrs,
            page_table, start_pos, M5_KV_PAGE_TOKENS,
            s1.d_kv_slice, kvl.tok_kv_b, kvl.tok_sc_b, kvl.tok_idx_b, kvl.tok_idxs_b, kvl.per_layer_b);
    }
    if (snap->gdp_total_bytes > 0u) {
        m5_launch_gdp_snapshot_gather(eng, sess, s1.d_post_gdp_bytes,
                                      snap->conv_bytes_per_layer, snap->ssm_bytes_per_layer, st);
    }
    cudaMemcpyAsync(s1.d_final_hidden, eng->d_slot_hidden + (size_t)sess * c.hidden_size,
                    (size_t)c.hidden_size * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, st);
    if (cudaStreamSynchronize(st) != cudaSuccess) return;

    s1.token        = tok_last;
    s1.pos          = start_pos;
    s1.has_greedy   = has_greedy;
    s1.greedy_token = greedy_token;
    s1.valid        = true;
    eng->exact_replay_captures.fetch_add(1ull, std::memory_order_relaxed);
}

} /* anonymous namespace */

bool m5_engine_copy_kv_page(M5Engine* eng, int32_t dst_page, int32_t src_page) {
    if (!eng || dst_page < 0 || src_page < 0 ||
        (uint32_t)dst_page >= eng->kv_pool_pages || (uint32_t)src_page >= eng->kv_pool_pages) {
        return false;
    }
    const uint32_t need_pages = (uint32_t)std::max(dst_page, src_page) + 1u;
    if (!m5_kv_ensure_pages_mapped(eng, need_pages, eng->stream)) {
        return false;
    }
    const size_t data_b      = kv_pg_data_b(eng->cfg, eng->kv_fp8);
    const size_t scale_b     = eng->kv_fp8 ? (size_t)M5_KV_PAGE_TOKENS * (eng->cfg.head_dim / 32u) * sizeof(float) : 0u;
    const size_t idx_b       = (eng->cfg.index_topk > 0u)
                                   ? (size_t)M5_KV_PAGE_TOKENS * eng->cfg.index_head_dim * (eng->idx_fp8 ? 1u : 2u)
                                   : 0u;
    const size_t idx_scale_b = (eng->cfg.index_topk > 0u && eng->idx_fp8)
                                   ? (size_t)M5_KV_PAGE_TOKENS * (eng->cfg.index_head_dim / 32u) * sizeof(float)
                                   : 0u;

    if (eng->num_attn_layers > 0u && m5_ensure_snapshot_ptr_tables(eng) && eng->d_kv_k_ptrs) {
        k_m5_copy_kv_page_all_layers<<<eng->num_attn_layers, 256u, 0, eng->stream>>>(
            eng->d_kv_k_ptrs, eng->d_kv_v_ptrs, eng->d_kv_ks_ptrs, eng->d_kv_vs_ptrs,
            eng->d_kv_idx_ptrs, eng->d_kv_idxs_ptrs,
            (uint32_t)dst_page, (uint32_t)src_page,
            data_b, scale_b, idx_b, idx_scale_b);
        return true;
    }

    for (uint32_t a = 0u; a < eng->num_attn_layers; ++a) {
        cudaMemcpyAsync(static_cast<uint8_t*>(eng->k_pools[a]) + (size_t)dst_page * data_b,
                        static_cast<const uint8_t*>(eng->k_pools[a]) + (size_t)src_page * data_b,
                        data_b, cudaMemcpyDeviceToDevice, eng->stream);
        cudaMemcpyAsync(static_cast<uint8_t*>(eng->v_pools[a]) + (size_t)dst_page * data_b,
                        static_cast<const uint8_t*>(eng->v_pools[a]) + (size_t)src_page * data_b,
                        data_b, cudaMemcpyDeviceToDevice, eng->stream);
        if (scale_b > 0u) {
            cudaMemcpyAsync(reinterpret_cast<uint8_t*>(eng->k_scale_pools[a]) + (size_t)dst_page * scale_b,
                            reinterpret_cast<const uint8_t*>(eng->k_scale_pools[a]) + (size_t)src_page * scale_b,
                            scale_b, cudaMemcpyDeviceToDevice, eng->stream);
            cudaMemcpyAsync(reinterpret_cast<uint8_t*>(eng->v_scale_pools[a]) + (size_t)dst_page * scale_b,
                            reinterpret_cast<const uint8_t*>(eng->v_scale_pools[a]) + (size_t)src_page * scale_b,
                            scale_b, cudaMemcpyDeviceToDevice, eng->stream);
        }
        if (idx_b > 0u) {
            cudaMemcpyAsync(static_cast<uint8_t*>(eng->idx_k_pools[a]) + (size_t)dst_page * idx_b,
                            static_cast<const uint8_t*>(eng->idx_k_pools[a]) + (size_t)src_page * idx_b,
                            idx_b, cudaMemcpyDeviceToDevice, eng->stream);
        }
        if (idx_scale_b > 0u) {
            cudaMemcpyAsync(reinterpret_cast<uint8_t*>(eng->idx_k_scale_pools[a]) + (size_t)dst_page * idx_scale_b,
                            reinterpret_cast<const uint8_t*>(eng->idx_k_scale_pools[a]) + (size_t)src_page * idx_scale_b,
                            idx_scale_b, cudaMemcpyDeviceToDevice, eng->stream);
        }
    }
    return true;
}

void m5_engine_suffix_reset_slot(M5Engine* eng, uint32_t sess) {
    if (eng && sess < eng->opts.max_batch) eng->reset_slot_suffix_state(sess);
}
void m5_engine_suffix_observe_slot(M5Engine* eng, uint32_t sess, int start_pos, const int32_t* tokens, uint32_t n) {
    if (eng && sess < eng->opts.max_batch && start_pos >= 0) {
        eng->observe_slot_suffix_span(sess, (uint32_t)start_pos, tokens, n);
    }
}
bool m5_engine_suffix_batch_has_match(const M5Engine* eng, uint32_t B, const uint32_t* slot_ids) {
    if (!eng || !eng->suffix_runtime_enabled() || !slot_ids) return false;
    for (uint32_t i = 0u; i < B; ++i) {
        if (slot_ids[i] < eng->opts.max_batch &&
            eng->lookup_slot_suffix(slot_ids[i], nullptr, 0, 3, true).count >= 3) {
            return true;
        }
    }
    return false;
}

/* ============================================================================
 * Prefill, Verify & Batched Decode Execution
 * ============================================================================ */

bool m5_engine_prefill_chunk_multimodal(M5Engine* eng,
                                        uint32_t sess,
                                        const int32_t* tokens,
                                        uint32_t T,
                                        const sparkles::ImageSpanPayload* images,
                                        uint32_t num_images,
                                        uint32_t prompt_tok_offset,
                                        bool compute_next_token,
                                        const M5SamplingParams* sampling,
                                        int32_t* next_token_out,
                                        bool init_spec_slot0) {
    (void)init_spec_slot0;
    if (!eng || sess >= eng->opts.max_batch || !tokens || T == 0u || T > eng->max_work_tokens) return false;
    const uint32_t start_pos = eng->sess_pos[sess];
    if (start_pos + T > eng->opts.max_ctx) return false;

    const M5Engine::M5SlotSnapLink saved_link =
        (sess < eng->sess_last_saved_snap.size()) ? eng->sess_last_saved_snap[sess] : M5Engine::M5SlotSnapLink{};
    const M5Engine::M5SlotSnapLink restored_link =
        (sess < eng->sess_restored_snap.size()) ? eng->sess_restored_snap[sess] : M5Engine::M5SlotSnapLink{};
    eng->clear_slot_snap_links(sess);

    /* Wave 19C: Exact-Direct N-1 -> N Step-1 Replay Fast Path (100% bit-exact lossless) */
    if (T == 1u && num_images == 0u &&
        is_exact_replay_hit_ready(eng, restored_link, sess, tokens[0], start_pos)) {
        return run_exact_replay_hit(eng, restored_link.snap, sess, tokens[0], start_pos,
                                    compute_next_token, sampling, next_token_out);
    }

    const M5ModelConfig& c = eng->cfg;
    cudaStream_t st = eng->stream;
    if (!m5_kv_ensure_session_mapped(eng, sess, start_pos + T, st)) return false;
    if (!m5_gdp_ensure_slot_mapped(eng, sess, st)) return false;

    const bool dbg_layers = g_m5_debug_layers.load(std::memory_order_relaxed) && compute_next_token;
    const bool steer_prefill = eng->sync_slot_steering_async(1u, &sess, /*for_prefill=*/true);

    /* Stage 3B-3: Dispatch pre-warmed B=1 Fork-Join decode CUDA Graph on T == 1 replay / N-1 -> N tails
     * (100% bit-exact lossless; cuts cold & novel-tail T=1 from ~50-150 ms eager down to ~11-15 ms). */
    const bool sess_masked_t1 = (sess < eng->h_vocab_mask_active.size() && eng->h_vocab_mask_active[sess] != 0u);
    if (T == 1u && start_pos > 0u && compute_next_token && num_images == 0u &&
        !dbg_layers && !steer_prefill && !sess_masked_t1 && eng->opts.use_cuda_graph) {
        M5SamplingParams sp_orig = sampling ? *sampling : M5SamplingParams{};
        M5SamplingParams sp_exec = sp_orig;
        if (sp_exec.presence_reset && sp_exec.presence_penalty == 0.0f) {
            if (eng->d_seen_mask && eng->seen_mask_words > 0u) {
                cudaMemsetAsync(eng->d_seen_mask + (size_t)sess * eng->seen_mask_words, 0,
                                eng->seen_mask_words * sizeof(uint32_t), st);
            }
            sp_exec.presence_reset = false;
        }
        int32_t tok = 0;
        if (!m5_engine_decode_slots(eng, 1u, &sess, tokens, &sp_exec, &tok)) {
            return false;
        }
        eng->prefill_tok_ring.mark_all_idle();
        if (next_token_out) *next_token_out = tok;
        const bool captured_greedy =
            (sp_orig.temperature <= 0.0f || sp_orig.top_k == 1u) && (sp_orig.presence_penalty == 0.0f);
        if (saved_link.snap != nullptr) {
            record_exact_replay_step1(eng, saved_link, sess, tokens[0], start_pos,
                                      captured_greedy, tok);
        }
        return true;
    }

    const bool has_mtp_prefill = (eng->mtp && m5_mtp_is_ready(eng->mtp));
    const bool tail_last_only = (!has_mtp_prefill && !dbg_layers);

    if (!eng->prefill_tok_ring.stage_tokens_async(tokens, T, eng->d_token_ids, st)) return false;

    const bool ran_graphed = (num_images == 0u && !dbg_layers && !steer_prefill) &&
                             try_run_prefill_chunk_graphed(eng, sess, start_pos, T, tail_last_only);
    if (!ran_graphed) {
        launch_embed_to_wide_streams(eng->embed_tokens, eng->d_token_ids, eng->d_streams,
                                     T, c.wide_streams, c.hidden_size, c.residual_in_fp32, st);

        if (num_images > 0u && images && eng->vision && m5_vision_is_ready(eng->vision)) {
            for (uint32_t im = 0u; im < num_images; ++im) {
                const uint32_t img_start = images[im].meta.tok_offset;
                const uint32_t img_len   = images[im].meta.tok_len;
                if (img_len == 0u) continue;
                const uint32_t gh = images[im].meta.grid_h;
                const uint32_t gw = images[im].meta.grid_w;
                /* Account for [IMG_BREAK] / [IMG_END] delimiters emitted after each row. */
                const uint32_t span_len = (gh > 0u && gw > 0u)
                    ? std::max(img_len, gh * (gw + 1u))
                    : img_len;
                const uint32_t img_end = img_start + span_len;
                const uint32_t chunk_end = prompt_tok_offset + T;
                if (img_end <= prompt_tok_offset || img_start >= chunk_end) continue;

                __nv_bfloat16* d_vis_buf = eng->d_x_norm;
                __nv_bfloat16* d_vis_tmp = nullptr;
                if (img_len > eng->max_work_tokens) {
                    if (cudaMalloc(&d_vis_tmp, (size_t)img_len * c.hidden_size * sizeof(__nv_bfloat16)) != cudaSuccess) {
                        return false;
                    }
                    d_vis_buf = d_vis_tmp;
                }

                uint32_t encoded_toks = 0u;
                if (m5_vision_encode_to_gpu(eng->vision, images[im], d_vis_buf,
                                            &encoded_toks, st) && encoded_toks > 0u) {
                    const uint32_t max_vis = std::min(encoded_toks, img_len);
                    /* Compute starting vision-token index if this chunk starts mid-image. */
                    uint32_t vis_idx = 0u;
                    if (prompt_tok_offset > img_start && gw > 0u) {
                        const uint32_t rel = prompt_tok_offset - img_start;
                        const uint32_t row_stride = gw + 1u;
                        vis_idx = (rel / row_stride) * gw + std::min(rel % row_stride, gw);
                    }
                    const uint32_t t_begin = (img_start > prompt_tok_offset) ? (img_start - prompt_tok_offset) : 0u;
                    const uint32_t t_end   = std::min(T, img_end - prompt_tok_offset);

                    /* Scatter only into [IMG] token runs so [IMG_BREAK] / [IMG_END] stay intact. */
                    uint32_t t = t_begin;
                    while (t < t_end && vis_idx < max_vis) {
                        if (tokens[t] != c.image_token_id) {
                            ++t;
                            continue;
                        }
                        const uint32_t run_start = t;
                        uint32_t run_len = 0u;
                        while (t < t_end && vis_idx + run_len < max_vis && tokens[t] == c.image_token_id) {
                            ++t;
                            ++run_len;
                        }
                        launch_scatter_vision_to_streams(
                            d_vis_buf + (size_t)vis_idx * c.hidden_size,
                            eng->d_streams, run_start, run_len,
                            c.wide_streams, c.hidden_size, c.residual_in_fp32, st);
                        vis_idx += run_len;
                    }
                }
                if (d_vis_tmp) {
                    cudaStreamSynchronize(st);
                    eng->prefill_tok_ring.mark_all_idle();
                    cudaFree(d_vis_tmp);
                }
            }
        }

        run_single_slot_layers(eng, sess, start_pos, T, dbg_layers, steer_prefill,
                               /*tail_last_only=*/tail_last_only);
    }
    eng->sess_pos[sess] = start_pos + T;
    eng->observe_slot_suffix_span(sess, start_pos, tokens, T);

    const __nv_bfloat16* d_last_h = eng->d_final_hidden + (size_t)(T - 1u) * c.hidden_size;
    cudaMemcpyAsync(eng->d_slot_hidden + (size_t)sess * c.hidden_size, d_last_h,
                    c.hidden_size * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, st);
    if (eng->mtp && m5_mtp_is_ready(eng->mtp)) {
        if (!m5_mtp_ingest_prefill_chunk(eng, eng->mtp, sess, start_pos,
                                         eng->d_token_ids, eng->d_final_hidden, T)) {
            return false;
        }
    }

    int32_t captured_tok = 0;
    bool    captured_greedy = false;
    if (compute_next_token) {
        const bool sess_masked = (sess < eng->h_vocab_mask_active.size() && eng->h_vocab_mask_active[sess] != 0u);
        launch_lm_head_fp32(d_last_h, eng->lm_head, eng->d_logits, 1u, st);
        cudaMemcpyAsync(eng->d_last_logits + (size_t)sess * c.vocab_size, eng->d_logits,
                        c.vocab_size * sizeof(float), cudaMemcpyDeviceToDevice, st);
        if (sess < eng->slot_last_logits_stale.size()) eng->slot_last_logits_stale[sess] = 0u;
        M5SamplingParams sp = sampling ? *sampling : M5SamplingParams{};
        cudaMemcpyAsync(eng->d_sampling, &sp, sizeof(M5SamplingParams), cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(eng->d_slot_ids, &sess, sizeof(uint32_t), cudaMemcpyHostToDevice, st);
        if (sess_masked && eng->d_vocab_masks && eng->d_vocab_mask_active) {
            launch_apply_vocab_bitmask(eng->d_logits, eng->d_vocab_masks, eng->d_vocab_mask_active,
                                       eng->d_slot_ids, 1u, c.vocab_size, eng->vocab_mask_words, st);
        }
        launch_sample_tokens(eng->d_logits, 1u, c.vocab_size, eng->d_sampling, eng->d_out_tokens, st,
                             eng->d_seen_mask, eng->d_slot_ids, eng->seen_mask_words);
        int32_t tok = 0;
        cudaMemcpyAsync(&tok, eng->d_out_tokens, sizeof(int32_t), cudaMemcpyDeviceToHost, st);
        cudaStreamSynchronize(st);
        eng->prefill_tok_ring.mark_all_idle();
        eng->observe_slot_suffix_cur(sess, start_pos + T, tok);
        if (next_token_out) *next_token_out = tok;
        captured_tok    = tok;
        captured_greedy = !sess_masked && (sp.temperature <= 0.0f || sp.top_k == 1u) && (sp.presence_penalty == 0.0f);
    }

    if (T == 1u && num_images == 0u && !steer_prefill && !dbg_layers && saved_link.snap != nullptr) {
        record_exact_replay_step1(eng, saved_link, sess, tokens[0], start_pos,
                                  captured_greedy, captured_tok);
    }
    return true;
}

bool m5_engine_prefill_chunk(M5Engine* eng, uint32_t sess, const int32_t* tokens, uint32_t T,
                             bool compute_next_token, const M5SamplingParams* sampling,
                             int32_t* next_token_out, bool init_spec_slot0) {
    return m5_engine_prefill_chunk_multimodal(eng, sess, tokens, T, nullptr, 0u, 0u,
                                              compute_next_token, sampling, next_token_out, init_spec_slot0);
}

/* Exact FP32 target-token log-softmax kernel (1 block/row, 256 threads, zero local/stack spill).
 * Uses vectorized float4 loads when row is 16-byte aligned and writes qNaN when target < 0. */
__global__ void __launch_bounds__(256) k_m5_rows_target_logprob_fp32(
    const float* __restrict__ logits,
    const int32_t* __restrict__ targets,
    float* __restrict__ out_lp,
    uint32_t rows,
    uint32_t vocab)
{
    const uint32_t r = blockIdx.x;
    if (r >= rows) return;
    const int32_t tgt = targets[r];
    if (tgt < 0 || (uint32_t)tgt >= vocab) {
        if (threadIdx.x == 0u) out_lp[r] = __int_as_float(0x7fc00000);
        return;
    }

    const float* row = logits + (size_t)r * (size_t)vocab;
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t warp = tid >> 5;

    float local_max = -INFINITY;
    const uint32_t v4 = vocab >> 2;
    const bool aligned4 = (((uintptr_t)row & 15u) == 0u);
    if (aligned4) {
        const float4* row4 = reinterpret_cast<const float4*>(row);
        for (uint32_t i = tid; i < v4; i += 256u) {
            const float4 v = row4[i];
            local_max = fmaxf(local_max, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
        }
        for (uint32_t i = (v4 << 2) + tid; i < vocab; i += 256u) {
            local_max = fmaxf(local_max, row[i]);
        }
    } else {
        for (uint32_t i = tid; i < vocab; i += 256u) {
            local_max = fmaxf(local_max, row[i]);
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xFFFFFFFFu, local_max, off));
    }

    __shared__ float smem_max[8];
    __shared__ float smem_sum[8];
    if (lane == 0u) smem_max[warp] = local_max;
    __syncthreads();

    if (warp == 0u) {
        float wmax = (lane < 8u) ? smem_max[lane] : -INFINITY;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            wmax = fmaxf(wmax, __shfl_xor_sync(0xFFFFFFFFu, wmax, off));
        }
        if (lane == 0u) smem_max[0] = wmax;
    }
    __syncthreads();
    const float row_max = smem_max[0];

    float local_sum = 0.0f;
    if (aligned4) {
        const float4* row4 = reinterpret_cast<const float4*>(row);
        for (uint32_t i = tid; i < v4; i += 256u) {
            const float4 v = row4[i];
            local_sum += expf(v.x - row_max) + expf(v.y - row_max) +
                         expf(v.z - row_max) + expf(v.w - row_max);
        }
        for (uint32_t i = (v4 << 2) + tid; i < vocab; i += 256u) {
            local_sum += expf(row[i] - row_max);
        }
    } else {
        for (uint32_t i = tid; i < vocab; i += 256u) {
            local_sum += expf(row[i] - row_max);
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_sum += __shfl_xor_sync(0xFFFFFFFFu, local_sum, off);
    }

    if (lane == 0u) smem_sum[warp] = local_sum;
    __syncthreads();

    if (warp == 0u) {
        float wsum = (lane < 8u) ? smem_sum[lane] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            wsum += __shfl_xor_sync(0xFFFFFFFFu, wsum, off);
        }
        if (lane == 0u) {
            const float tgt_logit = row[(uint32_t)tgt];
            out_lp[r] = (tgt_logit - row_max) - logf(wsum);
        }
    }
}

bool m5_engine_prefill_chunk_logprobs(M5Engine* eng,
                                      uint32_t sess,
                                      const int32_t* tokens,
                                      uint32_t T,
                                      const int32_t* target_next_tokens,
                                      float* out_logprobs,
                                      bool compute_next_token,
                                      const M5SamplingParams* sampling,
                                      int32_t* next_token_out,
                                      float* out_next_token_logprob) {
    if (!eng || sess >= eng->opts.max_batch || !tokens || T == 0u || T > eng->max_work_tokens) return false;
    eng->clear_slot_snap_links(sess);
    const uint32_t start_pos = eng->sess_pos[sess];
    if (start_pos + T > eng->opts.max_ctx) return false;

    const M5ModelConfig& c = eng->cfg;
    cudaStream_t st = eng->stream;
    if (!m5_kv_ensure_session_mapped(eng, sess, start_pos + T, st)) return false;
    if (!m5_gdp_ensure_slot_mapped(eng, sess, st)) return false;

    const bool dbg_layers = g_m5_debug_layers.load(std::memory_order_relaxed) && compute_next_token;
    const bool steer_prefill = eng->sync_slot_steering_async(1u, &sess, /*for_prefill=*/true);
    if (!eng->prefill_tok_ring.stage_tokens_async(tokens, T, eng->d_token_ids, st)) return false;
    if (!((!dbg_layers && !steer_prefill) &&
          try_run_prefill_chunk_graphed(eng, sess, start_pos, T, /*tail_last_only=*/false))) {
        launch_embed_to_wide_streams(eng->embed_tokens, eng->d_token_ids, eng->d_streams,
                                     T, c.wide_streams, c.hidden_size, c.residual_in_fp32, st);
        run_single_slot_layers(eng, sess, start_pos, T, dbg_layers, steer_prefill);
    }
    eng->sess_pos[sess] = start_pos + T;
    eng->observe_slot_suffix_span(sess, start_pos, tokens, T);

    const __nv_bfloat16* d_last_h = eng->d_final_hidden + (size_t)(T - 1u) * c.hidden_size;
    cudaMemcpyAsync(eng->d_slot_hidden + (size_t)sess * c.hidden_size, d_last_h,
                    c.hidden_size * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, st);

    /* Micro-batch LM head + exact FP32 target log-softmax into existing d_logits arena
     * (capacity = max_batch * 8 rows, strictly disjoint from d_final_hidden, zero extra VRAM). */
    const uint32_t logits_cap = std::max(1u, eng->opts.max_batch * 8u);
    float* d_lp_buf = reinterpret_cast<float*>(eng->d_out_tokens);
    const float qnan = std::numeric_limits<float>::quiet_NaN();

    for (uint32_t r0 = 0u; r0 < T; r0 += logits_cap) {
        const uint32_t mb = std::min(logits_cap, T - r0);
        const bool is_last_tile = (r0 + mb == T);
        bool any_target = false;
        if (target_next_tokens && out_logprobs) {
            for (uint32_t j = 0u; j < mb; ++j) {
                if (target_next_tokens[r0 + j] >= 0) {
                    any_target = true;
                    break;
                }
            }
        }

        if (!any_target) {
            if (out_logprobs) {
                for (uint32_t j = 0u; j < mb; ++j) out_logprobs[r0 + j] = qnan;
            }
            if (is_last_tile && compute_next_token) {
                launch_lm_head_fp32(d_last_h, eng->lm_head, eng->d_logits, 1u, st);
                cudaMemcpyAsync(eng->d_last_logits + (size_t)sess * c.vocab_size, eng->d_logits,
                                c.vocab_size * sizeof(float), cudaMemcpyDeviceToDevice, st);
                if (sess < eng->slot_last_logits_stale.size()) eng->slot_last_logits_stale[sess] = 0u;
                M5SamplingParams sp = sampling ? *sampling : M5SamplingParams{};
                cudaMemcpyAsync(eng->d_sampling, &sp, sizeof(M5SamplingParams), cudaMemcpyHostToDevice, st);
                cudaMemcpyAsync(eng->d_slot_ids, &sess, sizeof(uint32_t), cudaMemcpyHostToDevice, st);
                if (sess < eng->h_vocab_mask_active.size() && eng->h_vocab_mask_active[sess] &&
                    eng->d_vocab_masks && eng->d_vocab_mask_active) {
                    launch_apply_vocab_bitmask(eng->d_logits, eng->d_vocab_masks, eng->d_vocab_mask_active,
                                               eng->d_slot_ids, 1u, c.vocab_size, eng->vocab_mask_words, st);
                }
                launch_sample_tokens(eng->d_logits, 1u, c.vocab_size, eng->d_sampling, eng->d_out_tokens, st,
                                     eng->d_seen_mask, eng->d_slot_ids, eng->seen_mask_words);
                int32_t tok = 0;
                float next_lp = qnan;
                if (out_next_token_logprob) {
                    k_m5_rows_target_logprob_fp32<<<1u, 256u, 0, st>>>(
                        eng->d_logits, eng->d_out_tokens, d_lp_buf + 1u, 1u, c.vocab_size);
                    cudaMemcpyAsync(&next_lp, d_lp_buf + 1u, sizeof(float), cudaMemcpyDeviceToHost, st);
                }
                cudaMemcpyAsync(&tok, eng->d_out_tokens, sizeof(int32_t), cudaMemcpyDeviceToHost, st);
                if (cudaStreamSynchronize(st) != cudaSuccess) return false;
                if (next_token_out) *next_token_out = tok;
                if (out_next_token_logprob) *out_next_token_logprob = next_lp;
            }
            continue;
        }

        launch_lm_head_fp32(eng->d_final_hidden + (size_t)r0 * c.hidden_size,
                            eng->lm_head, eng->d_logits, mb, st);
        cudaMemcpyAsync(eng->d_token_ids, target_next_tokens + r0,
                        (size_t)mb * sizeof(int32_t), cudaMemcpyHostToDevice, st);
        k_m5_rows_target_logprob_fp32<<<mb, 256u, 0, st>>>(
            eng->d_logits, eng->d_token_ids, d_lp_buf, mb, c.vocab_size);
        cudaMemcpyAsync(out_logprobs + r0, d_lp_buf, (size_t)mb * sizeof(float),
                        cudaMemcpyDeviceToHost, st);
        if (cudaStreamSynchronize(st) != cudaSuccess) return false;
        eng->prefill_tok_ring.mark_all_idle();

        if (is_last_tile && compute_next_token) {
            float* d_last_row = eng->d_logits + (size_t)(mb - 1u) * c.vocab_size;
            cudaMemcpyAsync(eng->d_last_logits + (size_t)sess * c.vocab_size, d_last_row,
                            c.vocab_size * sizeof(float), cudaMemcpyDeviceToDevice, st);
            if (sess < eng->slot_last_logits_stale.size()) eng->slot_last_logits_stale[sess] = 0u;
            M5SamplingParams sp = sampling ? *sampling : M5SamplingParams{};
            cudaMemcpyAsync(eng->d_sampling, &sp, sizeof(M5SamplingParams), cudaMemcpyHostToDevice, st);
            cudaMemcpyAsync(eng->d_slot_ids, &sess, sizeof(uint32_t), cudaMemcpyHostToDevice, st);
            if (sess < eng->h_vocab_mask_active.size() && eng->h_vocab_mask_active[sess] &&
                eng->d_vocab_masks && eng->d_vocab_mask_active) {
                launch_apply_vocab_bitmask(d_last_row, eng->d_vocab_masks, eng->d_vocab_mask_active,
                                           eng->d_slot_ids, 1u, c.vocab_size, eng->vocab_mask_words, st);
            }
            launch_sample_tokens(d_last_row, 1u, c.vocab_size, eng->d_sampling, eng->d_out_tokens, st,
                                 eng->d_seen_mask, eng->d_slot_ids, eng->seen_mask_words);
            int32_t tok = 0;
            float next_lp = qnan;
            if (out_next_token_logprob) {
                k_m5_rows_target_logprob_fp32<<<1u, 256u, 0, st>>>(
                    d_last_row, eng->d_out_tokens, d_lp_buf + 1u, 1u, c.vocab_size);
                cudaMemcpyAsync(&next_lp, d_lp_buf + 1u, sizeof(float), cudaMemcpyDeviceToHost, st);
            }
            cudaMemcpyAsync(&tok, eng->d_out_tokens, sizeof(int32_t), cudaMemcpyDeviceToHost, st);
            if (cudaStreamSynchronize(st) != cudaSuccess) return false;
            if (next_token_out) *next_token_out = tok;
            if (out_next_token_logprob) *out_next_token_logprob = next_lp;
        }
    }

    return cudaGetLastError() == cudaSuccess;
}

namespace {

/* True ragged super-batch prefill across `n_items >= 2` text-only distinct-slot items whose
 * total token count fits in `eng->max_work_tokens`. Streams all dense projections, Shortcut MoE
 * (512 MXFP4 experts), wide residual ops, and LM head ONCE per layer while preserving 100%
 * isolated per-slot GDP recurrent states and paged KV caches. */
bool run_ragged_prefill_superbatch(M5Engine* eng,
                                   uint32_t n_items,
                                   const M5RaggedChunkItem* items,
                                   int32_t* next_tokens_out) {
    const M5ModelConfig& c = eng->cfg;
    const uint32_t H = c.hidden_size;
    const uint32_t R = c.wide_streams;
    const uint32_t q_dim = c.num_attention_heads * c.head_dim;
    const uint32_t gdp_in_dim  = c.gdp_in_proj_dim();
    const uint32_t gdp_val_dim = c.gdp_value_dim();
    const size_t conv_stride = (size_t)c.gdp_conv_dim() * (c.gdp_conv_kernel - 1u);
    const size_t ssm_stride  = (size_t)c.gdp_num_heads * c.gdp_key_head_dim * c.gdp_head_dim;
    cudaStream_t st = eng->stream;

    std::vector<uint32_t> offsets(n_items, 0u);
    std::vector<uint32_t> start_pos(n_items, 0u);
    uint32_t T_total = 0u;
    bool any_sparse = false;
    uint32_t sparse_q_beg = UINT32_MAX;
    uint32_t sparse_q_end = 0u;
    for (uint32_t i = 0u; i < n_items; ++i) {
        const uint32_t s = items[i].sess;
        const uint32_t L = items[i].tok_len;
        if (s >= eng->opts.max_batch || !items[i].tokens || L == 0u) return false;
        const uint32_t sp = eng->sess_pos[s];
        if (sp + L > eng->opts.max_ctx) return false;
        if (!m5_kv_ensure_session_mapped(eng, s, sp + L, st)) return false;
        if (!m5_gdp_ensure_slot_mapped(eng, s, st)) return false;
        offsets[i]   = T_total;
        start_pos[i] = sp;
        T_total     += L;
        if (c.index_topk > 0u && sp + L > c.index_topk) {
            any_sparse = true;
            const uint32_t row_off    = (sp < c.index_topk) ? (c.index_topk - sp) : 0u;
            const uint32_t item_q_beg = offsets[i] + row_off;
            const uint32_t item_q_end = offsets[i] + L;
            if (item_q_beg < sparse_q_beg) sparse_q_beg = item_q_beg;
            if (item_q_end > sparse_q_end) sparse_q_end = item_q_end;
        }
    }
    const uint32_t sparse_q_len = any_sparse ? (sparse_q_end - sparse_q_beg) : 0u;
    if (T_total == 0u || T_total > eng->max_work_tokens) return false;

    std::vector<int32_t> h_toks(T_total, 0);
    std::vector<uint32_t> item_slots(n_items, 0u);
    for (uint32_t i = 0u; i < n_items; ++i) {
        item_slots[i] = items[i].sess;
        std::memcpy(h_toks.data() + offsets[i], items[i].tokens,
                    (size_t)items[i].tok_len * sizeof(int32_t));
    }
    const bool steer_prefill = eng->sync_slot_steering_async(n_items, item_slots.data(), /*for_prefill=*/true);
    const bool steer_on = steer_prefill && eng->d_ragged_tok_slots && eng->d_steer_bank && eng->d_slot_steering;
    if (steer_on) {
        std::vector<uint32_t> h_tok_slots(T_total, 0u);
        for (uint32_t i = 0u; i < n_items; ++i) {
            std::fill_n(h_tok_slots.data() + offsets[i], items[i].tok_len, items[i].sess);
        }
        cudaMemcpyAsync(eng->d_ragged_tok_slots, h_tok_slots.data(),
                        (size_t)T_total * sizeof(uint32_t), cudaMemcpyHostToDevice, st);
    }
    cudaMemcpyAsync(eng->d_token_ids, h_toks.data(), (size_t)T_total * sizeof(int32_t),
                    cudaMemcpyHostToDevice, st);
    launch_embed_to_wide_streams(eng->embed_tokens, eng->d_token_ids, eng->d_streams,
                                 T_total, R, H, c.residual_in_fp32, st);

    bool routed_in_ready = false;
    bool x_norm_ready    = false;
    bool final_h_ready   = false;
    bool tail_compacted  = false;
    const size_t row_bf16_b = (size_t)T_total * H * sizeof(__nv_bfloat16);
    const bool has_mtp = (eng->mtp && m5_mtp_is_ready(eng->mtp));
    const bool do_tail_skip = !has_mtp && m5_l43_tail_skip_enabled() &&
                              (T_total > n_items) && (c.num_hidden_layers >= 1u) &&
                              (eng->layers[c.num_hidden_layers - 1u].type == M5_LAYER_MLP);
    const size_t stream_tok_bytes = (size_t)R * H * (c.residual_in_fp32 ? sizeof(float) : sizeof(__nv_bfloat16));
    auto compact_tail_streams = [&]() {
        uint8_t* s_bytes = reinterpret_cast<uint8_t*>(eng->d_streams);
        for (uint32_t i = 0u; i < n_items; ++i) {
            const uint32_t src_row = offsets[i] + items[i].tok_len - 1u;
            if (src_row != i) {
                cudaMemcpyAsync(s_bytes + (size_t)i * stream_tok_bytes,
                                s_bytes + (size_t)src_row * stream_tok_bytes,
                                stream_tok_bytes, cudaMemcpyDeviceToDevice, st);
            }
        }
        if (steer_on) {
            cudaMemcpyAsync(eng->d_ragged_tok_slots, item_slots.data(),
                            (size_t)n_items * sizeof(uint32_t), cudaMemcpyHostToDevice, st);
        }
    };
    const uint32_t dense_1t_mask = m5_prefill_1term_dense_mask();
    M5PrefillNvfp41TermScope nvfp4_1t_scope(false);

    for (uint32_t l = 0u; l < c.num_hidden_layers; ++l) {
        const M5LayerWeights& lw = eng->layers[l];
        const bool is_moe = (lw.type == M5_LAYER_SHORTCUT_MOE_ATTN || lw.type == M5_LAYER_SHORTCUT_MOE_GDP);
        const bool interior_1t = m5_prefill_is_interior_1term_layer(l, c.num_hidden_layers);
        nvfp4_1t_scope.set(false);
        nvfp4_1t_scope.set_moe(m5_prefill_is_interior_moe_1term_layer(l, c.num_hidden_layers));

        if (do_tail_skip && (l + 1u == c.num_hidden_layers) && (lw.type == M5_LAYER_MLP)) {
            nvfp4_1t_scope.set(false);
            if (!tail_compacted) {
                compact_tail_streams();
                if (x_norm_ready) {
                    for (uint32_t i = 0u; i < n_items; ++i) {
                        const uint32_t src_row = offsets[i] + items[i].tok_len - 1u;
                        if (src_row != i) {
                            cudaMemcpyAsync(eng->d_x_norm + (size_t)i * H,
                                            eng->d_x_norm + (size_t)src_row * H,
                                            (size_t)H * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, st);
                        }
                    }
                }
                tail_compacted = true;
            }
            if (!x_norm_ready) {
                launch_wide_read_rmsnorm(eng->d_streams, lw.read_logit, lw.input_ln_w,
                                         eng->d_x_norm, n_items, R, H, c.rms_norm_eps, c.residual_in_fp32, st);
            }
            x_norm_ready = false;

            launch_linear_bf16_relu2(eng->d_x_norm, lw.mlp_up_proj, eng->d_moe_mid,
                                     n_items, c.activation_clamp_value, st);
            launch_linear_bf16(eng->d_moe_mid, lw.mlp_down_proj, eng->d_mixer_out, n_items, false, st);

            const bool steer_attn = steer_on && l < 64u && ((eng->h_steer_bank.union_attn_mask >> l) & 1ULL);
            const bool steer_ffn  = steer_on && l < 64u && ((eng->h_steer_bank.union_ffn_mask >> l) & 1ULL);
            const M5FusedWideReadPlan post_plan = make_post_layer_read_plan(eng, l, /*allow_fuse=*/(!steer_attn && !steer_ffn));
            bool done_a = false, done_b = false;
            run_wide_write_with_plan(eng, eng->d_mixer_out, lw.write_logit, lw.retention_logit,
                                     n_items, post_plan, done_a, done_b, st);
            apply_fused_read_flags(post_plan, done_a, done_b, routed_in_ready, x_norm_ready, final_h_ready);
            if (steer_attn) {
                launch_m5_svec_steer(eng->d_streams, eng->d_ragged_tok_slots, 0u, eng->steer_slot_cap,
                                     eng->d_slot_steering, eng->d_steer_bank,
                                     l, /*is_attn=*/true, n_items, R, H, c.residual_in_fp32, st);
            }
            if (steer_ffn) {
                launch_m5_svec_steer(eng->d_streams, eng->d_ragged_tok_slots, 0u, eng->steer_slot_cap,
                                     eng->d_slot_steering, eng->d_steer_bank,
                                     l, /*is_attn=*/false, n_items, R, H, c.residual_in_fp32, st);
            }
            if (!final_h_ready) {
                launch_wide_read_rmsnorm(eng->d_streams, eng->residual_readout_logit, eng->final_norm_w,
                                         eng->d_final_hidden, n_items, R, H, c.rms_norm_eps, c.residual_in_fp32, st);
                final_h_ready = true;
            }
            continue;
        }

        if (is_moe) {
            if (!routed_in_ready) {
                launch_wide_read_rmsnorm(eng->d_streams, lw.shortcut_read_logit, lw.shortcut_input_ln_w,
                                         eng->d_moe_routed_in, T_total, R, H, c.rms_norm_eps, c.residual_in_fp32, st);
            }
            routed_in_ready = false;
        }
        if (!x_norm_ready) {
            launch_wide_read_rmsnorm(eng->d_streams, lw.read_logit, lw.input_ln_w,
                                     eng->d_x_norm, T_total, R, H, c.rms_norm_eps, c.residual_in_fp32, st);
        }
        x_norm_ready = false;

        if (lw.type == M5_LAYER_GDP || lw.type == M5_LAYER_SHORTCUT_MOE_GDP) {
            const uint32_t g = lw.gdp_idx;
            nvfp4_1t_scope.set(interior_1t && ((dense_1t_mask & 8u) != 0u));
            launch_linear_bf16(eng->d_x_norm, lw.gdp_in_proj, eng->d_mixer_proj, T_total, false, st);
            nvfp4_1t_scope.set(false);
            for (uint32_t i = 0u; i < n_items; ++i) {
                const uint32_t s = items[i].sess;
                const uint32_t L = items[i].tok_len;
                const uint32_t off = offsets[i];
                launch_gdp_prefill(
                    eng->d_mixer_proj + (size_t)off * gdp_in_dim,
                    lw.gdp_conv_w, lw.gdp_A_log, lw.gdp_dt_bias, lw.gdp_norm_w,
                    eng->gdp_conv_states[g] + (size_t)s * conv_stride,
                    eng->gdp_ssm_states[g]  + (size_t)s * ssm_stride,
                    eng->d_mixer_tmp + (size_t)off * gdp_val_dim, L,
                    c.gdp_num_heads, c.gdp_key_head_dim, c.gdp_head_dim,
                    c.gdp_conv_kernel, c.gdp_num_householder,
                    c.gdp_norm_eps, c.gdp_has_g_clamp, c.gdp_g_clamp_value, st);
            }
            if (do_tail_skip && (lw.type == M5_LAYER_GDP) && (l + 2u == c.num_hidden_layers)) {
                for (uint32_t i = 0u; i < n_items; ++i) {
                    const uint32_t src_row = offsets[i] + items[i].tok_len - 1u;
                    if (src_row != i) {
                        cudaMemcpyAsync(eng->d_mixer_tmp + (size_t)i * gdp_val_dim,
                                        eng->d_mixer_tmp + (size_t)src_row * gdp_val_dim,
                                        (size_t)gdp_val_dim * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, st);
                    }
                }
                compact_tail_streams();
                tail_compacted = true;
                launch_linear_bf16(eng->d_mixer_tmp, lw.gdp_out_proj, eng->d_mixer_out, n_items, false, st);

                const bool steer_attn = steer_on && l < 64u && ((eng->h_steer_bank.union_attn_mask >> l) & 1ULL);
                const bool steer_ffn  = steer_on && l < 64u && ((eng->h_steer_bank.union_ffn_mask >> l) & 1ULL);
                const M5FusedWideReadPlan post_plan = make_post_layer_read_plan(eng, l, /*allow_fuse=*/(!steer_attn && !steer_ffn));
                bool done_a = false, done_b = false;
                run_wide_write_with_plan(eng, eng->d_mixer_out, lw.write_logit, lw.retention_logit,
                                         n_items, post_plan, done_a, done_b, st);
                apply_fused_read_flags(post_plan, done_a, done_b, routed_in_ready, x_norm_ready, final_h_ready);
                if (steer_attn) {
                    launch_m5_svec_steer(eng->d_streams, eng->d_ragged_tok_slots, 0u, eng->steer_slot_cap,
                                         eng->d_slot_steering, eng->d_steer_bank,
                                         l, /*is_attn=*/true, n_items, R, H, c.residual_in_fp32, st);
                }
                if (steer_ffn) {
                    launch_m5_svec_steer(eng->d_streams, eng->d_ragged_tok_slots, 0u, eng->steer_slot_cap,
                                         eng->d_slot_steering, eng->d_steer_bank,
                                         l, /*is_attn=*/false, n_items, R, H, c.residual_in_fp32, st);
                }
                continue;
            }
            nvfp4_1t_scope.set(interior_1t && ((dense_1t_mask & 4u) != 0u));
            launch_linear_bf16(eng->d_mixer_tmp, lw.gdp_out_proj, eng->d_mixer_out, T_total, false, st);
            nvfp4_1t_scope.set(false);
        } else if (lw.type == M5_LAYER_FULL_ATTN || lw.type == M5_LAYER_SHORTCUT_MOE_ATTN) {
            const uint32_t a = lw.attn_idx;
            if (lw.fused_qkv) {
                launch_linear_bf16(eng->d_x_norm, lw.qkv_proj, eng->d_mixer_proj, T_total, false, st);
                launch_split_qkv(eng->d_mixer_proj, eng->d_q_buf, eng->d_k_buf, eng->d_v_buf,
                                 T_total, q_dim, c.head_dim, st);
            } else {
                launch_linear_bf16(eng->d_x_norm, lw.q_proj, eng->d_q_buf, T_total, false, st);
                launch_linear_bf16(eng->d_x_norm, lw.k_proj, eng->d_k_buf, T_total, false, st);
                launch_linear_bf16(eng->d_x_norm, lw.v_proj, eng->d_v_buf, T_total, false, st);
            }

            const bool use_sdsa = (c.index_topk > 0u && lw.has_indexer);
            if (use_sdsa) {
                run_attn_indexer_proj(eng, lw, eng->d_x_norm, T_total, st,
                                      /*k_only=*/!any_sparse,
                                      any_sparse ? sparse_q_beg : 0u,
                                      any_sparse ? sparse_q_len : 0u);
            }

            const uint32_t idx_q_stride = (lw.idx_multi_head ? lw.idx_n_heads : 1u) * c.index_head_dim;
            const float attn_scale = 1.0f / std::sqrt((float)c.head_dim);

            /* Strictly phase-disjoint 3-pass attention over the ragged super-batch:
             *   Pass 1: KV + indexer-K writes for ALL items (consumes d_k_buf/d_v_buf/d_idx_k
             *           before Branch A2 d_sdsa_scores aliases [attn_keep_end..)).
             *   Pass 2: SDSA Top-K selection for ALL sparse items into per-item disjoint slices
             *           of d_sdsa_topk/d_sdsa_counts (in [0..attn_keep_end)), keeping d_sdsa_scores
             *           disjoint from Branch A1a d_mixer_tmp.
             *   Pass 3: NoPE MQA prefill for ALL items reading d_q_buf/d_sdsa_topk/d_sdsa_counts
             *           and writing d_mixer_tmp. */
            for (uint32_t i = 0u; i < n_items; ++i) {
                const uint32_t s = items[i].sess;
                const uint32_t L = items[i].tok_len;
                const uint32_t off = offsets[i];
                const uint32_t sp  = start_pos[i];
                const int32_t* page_table = eng->d_page_tables + (size_t)s * eng->max_pages_per_seq;

                launch_kv_write_prefill_ex(
                    eng->d_k_buf + (size_t)off * c.head_dim,
                    eng->d_v_buf + (size_t)off * c.head_dim,
                    use_sdsa ? (eng->d_idx_k + (size_t)off * c.index_head_dim) : nullptr,
                    eng->k_pools[a], eng->v_pools[a],
                    eng->kv_fp8 ? eng->k_scale_pools[a] : nullptr,
                    eng->kv_fp8 ? eng->v_scale_pools[a] : nullptr,
                    use_sdsa ? eng->idx_k_pools[a] : nullptr,
                    (use_sdsa && eng->idx_fp8) ? eng->idx_k_scale_pools[a] : nullptr,
                    page_table, sp, L,
                    M5_KV_PAGE_TOKENS, c.head_dim, c.index_head_dim, eng->kv_fp8, eng->idx_fp8, st);
            }

            if (use_sdsa && any_sparse) {
                constexpr size_t kSdsaBudgetBytes = 256ull * 1024ull * 1024ull;
                const size_t alloc_stride = ((size_t)eng->opts.max_ctx + 3u) & ~size_t(3u);
                const size_t alloc_row_b  = alloc_stride * sizeof(float);
                const uint32_t budget_rows = (alloc_row_b > 0u)
                    ? static_cast<uint32_t>(std::min<size_t>((size_t)eng->max_work_tokens, kSdsaBudgetBytes / alloc_row_b))
                    : eng->max_work_tokens;
                const uint32_t alloc_rows = std::min<uint32_t>(
                    eng->max_work_tokens,
                    std::max<uint32_t>(std::max<uint32_t>(64u, eng->opts.max_batch), budget_rows));
                const size_t cap_floats = (size_t)alloc_rows * alloc_stride;
                uint32_t env_max_rows = 0u;
                if (const char* env = std::getenv("SPARKLES_M5_SDSA_SCORE_MAX_ROWS")) {
                    if (env[0] != '\0') {
                        const unsigned long v = std::strtoul(env, nullptr, 10);
                        if (v > 0ul) env_max_rows = (uint32_t)v;
                    }
                }

                for (uint32_t i = 0u; i < n_items; ++i) {
                    const uint32_t s   = items[i].sess;
                    const uint32_t L   = items[i].tok_len;
                    const uint32_t off = offsets[i];
                    const uint32_t sp  = start_pos[i];
                    if (sp + L <= c.index_topk) continue;

                    const int32_t* page_table = eng->d_page_tables + (size_t)s * eng->max_pages_per_seq;
                    const uint32_t row_off    = (sp < c.index_topk) ? (c.index_topk - sp) : 0u;
                    const uint32_t L_sparse   = L - row_off;
                    const uint32_t q_rel      = (off + row_off) - sparse_q_beg;
                    const size_t step_stride  = ((size_t)(sp + L) + 3u) & ~size_t(3u);
                    uint32_t sub_cap = (step_stride > 0u)
                        ? static_cast<uint32_t>(std::min<size_t>((size_t)eng->max_work_tokens, cap_floats / step_stride))
                        : eng->max_work_tokens;
                    if (sub_cap >= 16u) sub_cap &= ~15u;
                    if (sub_cap == 0u)  sub_cap = 1u;
                    if (env_max_rows > 0u && env_max_rows < sub_cap) sub_cap = env_max_rows;

                    for (uint32_t sub_off = 0u; sub_off < L_sparse; sub_off += sub_cap) {
                        const uint32_t sub_T = std::min(sub_cap, L_sparse - sub_off);
                        launch_sdsa_select_topk_ex(
                            eng->d_idx_q + (size_t)(q_rel + sub_off) * idx_q_stride,
                            eng->idx_k_pools[a],
                            eng->idx_fp8 ? eng->idx_k_scale_pools[a] : nullptr,
                            page_table, sp + row_off + sub_off, sub_T,
                            M5_KV_PAGE_TOKENS, c.index_head_dim, c.index_topk,
                            eng->d_sdsa_scores,
                            eng->d_sdsa_topk + (size_t)(off + row_off + sub_off) * c.index_topk,
                            eng->d_sdsa_counts + off + row_off + sub_off,
                            eng->idx_fp8, st,
                            lw.idx_multi_head ? (eng->d_idx_w + (size_t)(q_rel + sub_off) * lw.idx_n_heads) : nullptr,
                            lw.idx_n_heads);
                    }
                }
            }

            for (uint32_t i = 0u; i < n_items; ++i) {
                const uint32_t s   = items[i].sess;
                const uint32_t L   = items[i].tok_len;
                const uint32_t off = offsets[i];
                const uint32_t sp  = start_pos[i];
                const int32_t* page_table = eng->d_page_tables + (size_t)s * eng->max_pages_per_seq;
                const bool item_sparse    = use_sdsa && (sp + L > c.index_topk);

                launch_nope_mqa_prefill(
                    eng->d_q_buf + (size_t)off * q_dim,
                    eng->k_pools[a], eng->v_pools[a],
                    eng->kv_fp8 ? eng->k_scale_pools[a] : nullptr,
                    eng->kv_fp8 ? eng->v_scale_pools[a] : nullptr,
                    page_table,
                    item_sparse ? (eng->d_sdsa_topk + (size_t)off * c.index_topk) : nullptr,
                    item_sparse ? (eng->d_sdsa_counts + off) : nullptr,
                    eng->d_mixer_tmp + (size_t)off * q_dim, sp, L,
                    c.num_attention_heads, c.head_dim,
                    M5_KV_PAGE_TOKENS, c.index_topk,
                    attn_scale, eng->kv_fp8, st);
            }
            launch_linear_bf16(eng->d_mixer_tmp, lw.o_proj, eng->d_mixer_out, T_total, false, st);
        } else if (lw.type == M5_LAYER_MLP) {
            nvfp4_1t_scope.set(interior_1t && ((dense_1t_mask & 2u) != 0u));
            launch_linear_bf16_relu2(eng->d_x_norm, lw.mlp_up_proj, eng->d_moe_mid,
                                     T_total, c.activation_clamp_value, st);
            nvfp4_1t_scope.set(interior_1t && ((dense_1t_mask & 1u) != 0u));
            launch_linear_bf16(eng->d_moe_mid, lw.mlp_down_proj, eng->d_mixer_out, T_total, false, st);
            nvfp4_1t_scope.set(false);
        }

        const bool steer_attn = steer_on && l < 64u && ((eng->h_steer_bank.union_attn_mask >> l) & 1ULL);
        const bool steer_ffn  = steer_on && l < 64u && ((eng->h_steer_bank.union_ffn_mask >> l) & 1ULL);

        if (is_moe) {
            bool shared_in_ready = false;
            if (!steer_attn && m5_fused_out_safe(eng->d_moe_shared_in, row_bf16_b, eng->d_mixer_out, row_bf16_b, true)) {
                launch_wide_write_and_read_rmsnorm(
                    eng->d_streams, eng->d_mixer_out,
                    lw.write_logit, lw.retention_logit, c.wide_max_forget,
                    lw.moe_read_logit, lw.pre_moe_ln_w, eng->d_moe_shared_in,
                    nullptr, nullptr, nullptr,
                    T_total, R, H, c.rms_norm_eps, c.residual_in_fp32, st);
                shared_in_ready = true;
            } else {
                launch_wide_write(eng->d_streams, eng->d_mixer_out,
                                  lw.write_logit, lw.retention_logit, c.wide_max_forget,
                                  T_total, R, H, c.residual_in_fp32, st);
                if (steer_attn) {
                    launch_m5_svec_steer(eng->d_streams, eng->d_ragged_tok_slots, 0u, eng->steer_slot_cap,
                                         eng->d_slot_steering, eng->d_steer_bank,
                                         l, /*is_attn=*/true, T_total, R, H, c.residual_in_fp32, st);
                }
            }
            const M5FusedWideReadPlan post_plan = make_post_layer_read_plan(eng, l, /*allow_fuse=*/!steer_ffn);
            bool done_a = false, done_b = false;
            run_shortcut_moe(eng, lw, T_total, st, false, shared_in_ready, &post_plan, &done_a, &done_b, interior_1t);
            nvfp4_1t_scope.set(false);
            apply_fused_read_flags(post_plan, done_a, done_b, routed_in_ready, x_norm_ready, final_h_ready);
            if (steer_ffn) {
                launch_m5_svec_steer(eng->d_streams, eng->d_ragged_tok_slots, 0u, eng->steer_slot_cap,
                                     eng->d_slot_steering, eng->d_steer_bank,
                                     l, /*is_attn=*/false, T_total, R, H, c.residual_in_fp32, st);
            }
        } else {
            const M5FusedWideReadPlan post_plan = make_post_layer_read_plan(eng, l, /*allow_fuse=*/(!steer_attn && !steer_ffn));
            bool done_a = false, done_b = false;
            run_wide_write_with_plan(eng, eng->d_mixer_out, lw.write_logit, lw.retention_logit,
                                     T_total, post_plan, done_a, done_b, st);
            apply_fused_read_flags(post_plan, done_a, done_b, routed_in_ready, x_norm_ready, final_h_ready);
            if (steer_attn) {
                launch_m5_svec_steer(eng->d_streams, eng->d_ragged_tok_slots, 0u, eng->steer_slot_cap,
                                     eng->d_slot_steering, eng->d_steer_bank,
                                     l, /*is_attn=*/true, T_total, R, H, c.residual_in_fp32, st);
            }
            if (steer_ffn) {
                launch_m5_svec_steer(eng->d_streams, eng->d_ragged_tok_slots, 0u, eng->steer_slot_cap,
                                     eng->d_slot_steering, eng->d_steer_bank,
                                     l, /*is_attn=*/false, T_total, R, H, c.residual_in_fp32, st);
            }
        }
    }

    if (!final_h_ready) {
        launch_wide_read_rmsnorm(eng->d_streams, eng->residual_readout_logit, eng->final_norm_w,
                                 eng->d_final_hidden, T_total, R, H, c.rms_norm_eps, c.residual_in_fp32, st);
    }

    std::vector<uint32_t>         comp_slots;
    std::vector<M5SamplingParams> comp_sp;
    std::vector<uint32_t>         comp_item_idx;
    comp_slots.reserve(n_items);
    comp_sp.reserve(n_items);
    comp_item_idx.reserve(n_items);

    for (uint32_t i = 0u; i < n_items; ++i) {
        const uint32_t s = items[i].sess;
        const uint32_t L = items[i].tok_len;
        eng->sess_pos[s] = start_pos[i] + L;
        eng->observe_slot_suffix_span(s, start_pos[i], items[i].tokens, L);

        const uint32_t final_row = tail_compacted ? i : (offsets[i] + L - 1u);
        const __nv_bfloat16* d_last_h = eng->d_final_hidden + (size_t)final_row * H;
        cudaMemcpyAsync(eng->d_slot_hidden + (size_t)s * H, d_last_h,
                        (size_t)H * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, st);
        if (has_mtp) {
            if (!m5_mtp_ingest_prefill_chunk(eng, eng->mtp, s, start_pos[i],
                                             eng->d_token_ids + offsets[i],
                                             eng->d_final_hidden + (size_t)offsets[i] * H, L)) {
                return false;
            }
        }
        if (items[i].compute_next_token) {
            comp_slots.push_back(s);
            comp_sp.push_back(items[i].sampling);
            comp_item_idx.push_back(i);
        } else if (next_tokens_out) {
            next_tokens_out[i] = 0;
        }
    }

    const uint32_t B_comp = (uint32_t)comp_slots.size();
    if (B_comp > 0u) {
        /* Gather completing-slot hidden vectors into persistent d_moe_routed_in (outside
         * d_phase_arena, strictly disjoint from Track C d_logits and safe after MTP ingest). */
        for (uint32_t b = 0u; b < B_comp; ++b) {
            const uint32_t s = comp_slots[b];
            cudaMemcpyAsync(eng->d_moe_routed_in + (size_t)b * H,
                            eng->d_slot_hidden + (size_t)s * H,
                            (size_t)H * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, st);
        }
        launch_lm_head_fp32(eng->d_moe_routed_in, eng->lm_head, eng->d_logits, B_comp, st);
        cudaMemcpyAsync(eng->d_slot_ids, comp_slots.data(), B_comp * sizeof(uint32_t), cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(eng->d_sampling, comp_sp.data(), B_comp * sizeof(M5SamplingParams), cudaMemcpyHostToDevice, st);
        launch_scatter_slot_logits(eng->d_logits, eng->d_last_logits, eng->d_slot_ids, B_comp, c.vocab_size, st);
        bool ragged_any_mask = false;
        for (uint32_t s : comp_slots) {
            if (s < eng->slot_last_logits_stale.size()) eng->slot_last_logits_stale[s] = 0u;
            if (s < eng->h_vocab_mask_active.size() && eng->h_vocab_mask_active[s]) ragged_any_mask = true;
        }
        if (ragged_any_mask && eng->d_vocab_masks && eng->d_vocab_mask_active) {
            launch_apply_vocab_bitmask(eng->d_logits, eng->d_vocab_masks, eng->d_vocab_mask_active,
                                       eng->d_slot_ids, B_comp, c.vocab_size, eng->vocab_mask_words, st);
        }
        launch_sample_tokens(eng->d_logits, B_comp, c.vocab_size, eng->d_sampling, eng->d_out_tokens, st,
                             eng->d_seen_mask, eng->d_slot_ids, eng->seen_mask_words);
        std::vector<int32_t> h_out(B_comp, 0);
        cudaMemcpyAsync(h_out.data(), eng->d_out_tokens, B_comp * sizeof(int32_t), cudaMemcpyDeviceToHost, st);
        if (cudaStreamSynchronize(st) != cudaSuccess) return false;
        if (next_tokens_out) {
            for (uint32_t b = 0u; b < B_comp; ++b) {
                next_tokens_out[comp_item_idx[b]] = h_out[b];
            }
        }
        for (uint32_t b = 0u; b < B_comp; ++b) {
            const uint32_t s = comp_slots[b];
            eng->observe_slot_suffix_cur(s, eng->sess_pos[s], h_out[b]);
        }
    }
    return true;
}

} /* anonymous namespace */

bool m5_engine_prefill_ragged(M5Engine* eng, uint32_t n_items, const M5RaggedChunkItem* items,
                              int32_t* next_tokens_out) {
    if (!eng || !items) return false;
    if (n_items == 0u) return true;

    const bool debug_on = g_m5_debug_layers.load(std::memory_order_relaxed);
    std::vector<uint8_t> slot_seen(eng->opts.max_batch, 0u);

    auto item_is_exact_hit = [&](const M5RaggedChunkItem& it) -> bool {
        if (debug_on || it.num_images != 0u || it.tok_len != 1u || !it.tokens ||
            it.sess >= eng->opts.max_batch || it.sess >= eng->sess_restored_snap.size()) {
            return false;
        }
        return is_exact_replay_hit_ready(eng, eng->sess_restored_snap[it.sess],
                                         it.sess, it.tokens[0], eng->sess_pos[it.sess]);
    };

    uint32_t i = 0u;
    while (i < n_items) {
        /* Wave 19C: Serve T==1 exact-direct replay hits immediately without entering superbatch. */
        if (item_is_exact_hit(items[i])) {
            const uint32_t s = items[i].sess;
            const uint32_t sp = eng->sess_pos[s];
            M5StateSnapshot* snap = eng->sess_restored_snap[s].snap;
            eng->clear_slot_snap_links(s);
            int32_t tok = 0;
            if (!run_exact_replay_hit(eng, snap, s, items[i].tokens[0], sp,
                                      items[i].compute_next_token, &items[i].sampling,
                                      items[i].compute_next_token ? &tok : nullptr)) {
                return false;
            }
            if (next_tokens_out) next_tokens_out[i] = tok;
            ++i;
            continue;
        }

        /* Pack the longest contiguous run of text-only distinct-slot items fitting in max_work_tokens. */
        const bool can_start = !debug_on && (items[i].num_images == 0u) &&
                               (items[i].sess < eng->opts.max_batch) &&
                               (items[i].tok_len > 0u) &&
                               (items[i].tok_len <= eng->max_work_tokens);
        if (can_start) {
            std::fill(slot_seen.begin(), slot_seen.end(), 0u);
            uint32_t run_end = i;
            uint32_t sum_tok = 0u;
            while (run_end < n_items) {
                const M5RaggedChunkItem& it = items[run_end];
                if (it.num_images != 0u || it.sess >= eng->opts.max_batch || it.tok_len == 0u) break;
                if (run_end > i && item_is_exact_hit(it)) break;
                if (slot_seen[it.sess]) break;
                if (sum_tok + it.tok_len > eng->max_work_tokens) break;
                slot_seen[it.sess] = 1u;
                sum_tok += it.tok_len;
                ++run_end;
            }
            const uint32_t run_len = run_end - i;
            if (run_len >= 2u) {
                /* Snapshot any T==1 post-snapshot links before superbatch mutates slot state. */
                struct PendingRec {
                    uint32_t                 rel_idx;
                    uint32_t                 sess;
                    uint32_t                 start_pos;
                    int32_t                  tok_last;
                    M5Engine::M5SlotSnapLink slink;
                };
                std::vector<PendingRec> pending_recs;
                for (uint32_t k = 0u; k < run_len; ++k) {
                    const M5RaggedChunkItem& it = items[i + k];
                    const uint32_t s = it.sess;
                    if (it.tok_len == 1u && it.tokens && !eng->is_slot_steered(s, /*for_prefill=*/true) &&
                        s < eng->sess_last_saved_snap.size() && eng->sess_last_saved_snap[s].snap != nullptr) {
                        pending_recs.push_back(PendingRec{
                            k, s, eng->sess_pos[s], it.tokens[0], eng->sess_last_saved_snap[s]
                        });
                    }
                    eng->clear_slot_snap_links(s);
                }

                std::vector<int32_t> local_toks;
                int32_t* run_out = next_tokens_out ? (next_tokens_out + i) : nullptr;
                if (!run_out && !pending_recs.empty()) {
                    local_toks.assign(run_len, 0);
                    run_out = local_toks.data();
                }

                if (!run_ragged_prefill_superbatch(eng, run_len, items + i, run_out)) {
                    return false;
                }

                for (const PendingRec& pr : pending_recs) {
                    const M5RaggedChunkItem& it = items[i + pr.rel_idx];
                    const bool is_greedy = it.compute_next_token &&
                                           (it.sampling.temperature <= 0.0f || it.sampling.top_k == 1u) &&
                                           (it.sampling.presence_penalty == 0.0f);
                    const int32_t gtok = (is_greedy && run_out) ? run_out[pr.rel_idx] : 0;
                    record_exact_replay_step1(eng, pr.slink, pr.sess, pr.tok_last, pr.start_pos,
                                              is_greedy, gtok);
                }
                i = run_end;
                continue;
            }
        }

        int32_t tok = 0;
        if (!m5_engine_prefill_chunk_multimodal(
                eng, items[i].sess, items[i].tokens, items[i].tok_len,
                items[i].images, items[i].num_images, items[i].prompt_tok_offset,
                items[i].compute_next_token, &items[i].sampling,
                items[i].compute_next_token ? &tok : nullptr, items[i].init_spec)) {
            return false;
        }
        if (next_tokens_out) next_tokens_out[i] = tok;
        ++i;
    }
    return true;
}

bool m5_engine_forward_verify_batch(M5Engine* eng, uint32_t B, const uint32_t* slot_ids,
                                    const int32_t* tokens, uint32_t K,
                                    float* d_logits_out, __nv_bfloat16* d_hidden_out,
                                    const int32_t* d_tokens_in) {
    const uint32_t k_cap = (B == 1u) ? M5DecodeGraphCache::MAX_VERIFY_K : M5DecodeGraphCache::MAX_VERIFY_BATCH_K;
    if (!eng || B == 0u || B > M5DecodeGraphCache::MAX_VERIFY_B || B > eng->opts.max_batch ||
        !slot_ids || (!tokens && !d_tokens_in) || K < 2u || K > k_cap) {
        return false;
    }
    const uint32_t T = B * K;
    if (T > eng->max_work_tokens || T > eng->opts.max_batch * 8u || T > M5DecodeGraphCache::MAX_VERIFY_T) return false;

    const M5ModelConfig& c = eng->cfg;
    cudaStream_t st = eng->stream;
    uint32_t start_pos[M5DecodeGraphCache::MAX_VERIFY_B]{};
    uint32_t max_end_pos = 0u;
    for (uint32_t b = 0u; b < B; ++b) {
        const uint32_t s = slot_ids[b];
        if (s >= eng->opts.max_batch) return false;
        eng->clear_slot_snap_links(s);
        start_pos[b] = eng->sess_pos[s];
        if (start_pos[b] + K > eng->opts.max_ctx) return false;
        if (!m5_kv_ensure_session_mapped(eng, s, start_pos[b] + K, st)) return false;
        if (!m5_gdp_ensure_slot_mapped(eng, s, st)) return false;
        if (start_pos[b] + K > max_end_pos) max_end_pos = start_pos[b] + K;
    }

    if (!ensure_decode_graph_resources(eng) ||
        !eng->decode_graphs.d_verify_meta ||
        !eng->decode_graphs.h_verify_meta) {
        return false;
    }
    M5MtpGdpCkptDesc ckpt{};
    if (!eng->mtp || !m5_mtp_is_ready(eng->mtp) || !m5_mtp_get_gdp_ckpt_desc(eng->mtp, ckpt)) {
        return false;
    }
    const uint32_t ckpt_shift = M5DecodeGraphCache::verify_ckpt_shift(B, K);
    const uint32_t need_slots = ((K - 2u) >> ckpt_shift) + 1u;
    const uint32_t step_cap   = (B == 1u) ? ckpt.max_steps : ckpt.base_steps;
    const bool need_deep      = (B == 1u) && (need_slots > ckpt.base_steps);
    if (eng->num_gdp_layers > 0u &&
        (B > ckpt.max_batch || need_slots > step_cap || !ckpt.d_ssm_ckpts ||
         (need_deep && (!ckpt.d_deep_ssm_ckpts || (ckpt.conv_elems > 0u && !ckpt.d_deep_conv_ckpts))))) {
        return false;
    }
    if (eng->num_gdp_layers > 0u && !m5_mtp_ensure_gdp_ckpt_mapped(eng, eng->mtp, B, need_slots + 1u)) {
        return false;
    }

    M5DecodeGraphCache& gc = eng->decode_graphs;
    if (d_tokens_in) {
        cudaMemcpyAsync(eng->d_token_ids, d_tokens_in, T * sizeof(int32_t),
                        cudaMemcpyDeviceToDevice, st);
    } else if (gc.h_verify_toks) {
        std::memcpy(gc.h_verify_toks, tokens, T * sizeof(int32_t));
        cudaMemcpyAsync(eng->d_token_ids, gc.h_verify_toks, T * sizeof(int32_t),
                        cudaMemcpyHostToDevice, st);
    } else {
        cudaMemcpyAsync(eng->d_token_ids, tokens, T * sizeof(int32_t),
                        cudaMemcpyHostToDevice, st);
    }

    for (uint32_t b = 0u; b < B; ++b) {
        const uint32_t s  = slot_ids[b];
        const uint32_t sp = start_pos[b];
        gc.h_verify_meta[3u * M5DecodeGraphCache::MAX_VERIFY_T + b] = s;
        for (uint32_t k = 0u; k < K; ++k) {
            const uint32_t idx = b * K + k;
            gc.h_verify_meta[idx]                                      = s;
            gc.h_verify_meta[M5DecodeGraphCache::MAX_VERIFY_T + idx]   = sp + k;
            gc.h_verify_meta[2u * M5DecodeGraphCache::MAX_VERIFY_T + idx] = sp + k + 1u;
        }
    }
    cudaMemcpyAsync(gc.d_verify_meta, gc.h_verify_meta,
                    M5DecodeGraphCache::VERIFY_META_WORDS * sizeof(uint32_t),
                    cudaMemcpyHostToDevice, st);

    eng->sync_slot_steering_async(B, slot_ids, /*for_prefill=*/false);

    const bool need_sparse = engine_has_sdsa_layers(eng) && (max_end_pos > c.index_topk);
    const bool debug_on    = g_m5_debug_layers.load(std::memory_order_relaxed);
    const bool can_graph   = eng->opts.use_cuda_graph && !debug_on;

    bool use_stoch_verify = (d_logits_out != nullptr) &&
                            m5_has_exact_stoch_screen(eng) &&
                            (T <= eng->q2_lm_head->stoch_max_T) &&
                            !debug_on &&
                            (g_tl_stoch_verify.eng == eng) &&
                            (g_tl_stoch_verify.params != nullptr) &&
                            (g_tl_stoch_verify.n_slots == B);
    if (use_stoch_verify) {
        for (uint32_t b = 0u; b < B; ++b) {
            const M5SamplingParams& sp = g_tl_stoch_verify.params[b];
            if (sp.presence_reset ||
                !sparkles::sm121::lm_head_exact_stoch::can_use_exact_stoch_or_topk_screen(
                    sp.temperature, sp.min_p, sp.top_k,
                    /*need_logprobs=*/false, /*echo=*/false, /*has_logit_bias=*/false,
                    /*has_penalties=*/(sp.presence_penalty != 0.0f), sp.top_p)) {
                use_stoch_verify = false;
                break;
            }
        }
    }

    if (use_stoch_verify) {
        M5LmHeadQ2State* q2s = eng->q2_lm_head;
        for (uint32_t b = 0u; b < B; ++b) {
            const M5SamplingParams& sp = g_tl_stoch_verify.params[b];
            for (uint32_t k = 0u; k < K; ++k) {
                auto ssp = to_stoch_params(sp);
                ssp.counter = sp.counter + k;
                q2s->h_stoch_params[b * K + k] = ssp;
            }
        }
        cudaMemcpyAsync(q2s->d_stoch_params, q2s->h_stoch_params,
                        (size_t)T * sizeof(sparkles::sm121::lm_head_exact_stoch::StochSampleParams),
                        cudaMemcpyHostToDevice, st);
        if (can_graph && ensure_verify_graph(eng, B, K, need_sparse, M5LmHeadMode::kExactStoch)) {
            const int mode = need_sparse ? 1 : 0;
            if (cudaGraphLaunch(q2s->verify_stoch[mode][B][K].exec, st) != cudaSuccess) {
                return false;
            }
        } else {
            enqueue_verify_step_batch(eng, B, K, need_sparse, ckpt, st,
                                      nullptr, nullptr, nullptr, M5LmHeadMode::kExactStoch);
        }
        if (!resolve_exact_stoch_verify_logits(eng, eng->d_final_hidden, T, eng->d_logits, st)) {
            return false;
        }
    } else if (can_graph && ensure_verify_graph(eng, B, K, need_sparse, M5LmHeadMode::kExactFull)) {
        const int mode = need_sparse ? 1 : 0;
        if (cudaGraphLaunch(gc.verify[mode][B][K].exec, st) != cudaSuccess) {
            return false;
        }
    } else {
        enqueue_verify_step_batch(eng, B, K, need_sparse, ckpt, st,
                                  nullptr, nullptr, nullptr, M5LmHeadMode::kExactFull);
    }

    for (uint32_t b = 0u; b < B; ++b) {
        eng->sess_pos[slot_ids[b]] = start_pos[b] + K;
    }

    if (d_hidden_out && d_hidden_out != eng->d_final_hidden) {
        cudaMemcpyAsync(d_hidden_out, eng->d_final_hidden,
                        (size_t)T * c.hidden_size * sizeof(__nv_bfloat16),
                        cudaMemcpyDeviceToDevice, st);
    }
    if (d_logits_out && d_logits_out != eng->d_logits) {
        cudaMemcpyAsync(d_logits_out, eng->d_logits,
                        (size_t)T * c.vocab_size * sizeof(float),
                        cudaMemcpyDeviceToDevice, st);
    }
    return true;
}

bool m5_engine_forward_verify_slot(M5Engine* eng, uint32_t sess, const int32_t* tokens, uint32_t K,
                                   float* d_logits_out, __nv_bfloat16* d_hidden_out,
                                   const int32_t* d_tokens_in) {
    if (!eng || sess >= eng->opts.max_batch || (!tokens && !d_tokens_in) ||
        K == 0u || K > eng->max_work_tokens) {
        return false;
    }
    if (K >= 2u && K <= M5DecodeGraphCache::MAX_VERIFY_K &&
        eng->mtp && m5_mtp_is_ready(eng->mtp) &&
        !g_m5_debug_layers.load(std::memory_order_relaxed)) {
        return m5_engine_forward_verify_batch(eng, 1u, &sess, tokens, K,
                                              d_logits_out, d_hidden_out, d_tokens_in);
    }

    /* Eager fallback (K == 1, K > 4, or debug mode) */
    eng->clear_slot_snap_links(sess);
    const uint32_t start_pos = eng->sess_pos[sess];
    if (start_pos + K > eng->opts.max_ctx) return false;

    const M5ModelConfig& c = eng->cfg;
    cudaStream_t st = eng->stream;
    if (!m5_kv_ensure_session_mapped(eng, sess, start_pos + K, st)) return false;
    if (!m5_gdp_ensure_slot_mapped(eng, sess, st)) return false;

    const bool steer_verify = eng->sync_slot_steering_async(1u, &sess, /*for_prefill=*/false);
    if (d_tokens_in) {
        cudaMemcpyAsync(eng->d_token_ids, d_tokens_in, K * sizeof(int32_t), cudaMemcpyDeviceToDevice, st);
    } else {
        cudaMemcpyAsync(eng->d_token_ids, tokens, K * sizeof(int32_t), cudaMemcpyHostToDevice, st);
    }
    if (eng->mtp && eng->num_gdp_layers > 0u && !m5_mtp_ensure_gdp_ckpt_mapped(eng, eng->mtp, 1u, K)) {
        return false;
    }
    const bool armed_ckpt = (eng->mtp && eng->num_gdp_layers > 0u)
                                ? m5_mtp_arm_verify_checkpoints(eng->mtp, K)
                                : false;
    launch_embed_to_wide_streams(eng->embed_tokens, eng->d_token_ids, eng->d_streams,
                                 K, c.wide_streams, c.hidden_size, c.residual_in_fp32, st);
    run_single_slot_layers(eng, sess, start_pos, K, false, steer_verify);
    if (armed_ckpt) {
        m5_gdp_disarm_verify_checkpoints();
    }
    eng->sess_pos[sess] = start_pos + K;

    if (d_hidden_out && d_hidden_out != eng->d_final_hidden) {
        cudaMemcpyAsync(d_hidden_out, eng->d_final_hidden,
                        (size_t)K * c.hidden_size * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, st);
    }
    if (d_logits_out) {
        launch_lm_head_fp32(eng->d_final_hidden, eng->lm_head, d_logits_out, K, st);
    }
    return true;
}

bool m5_engine_forward_verify_batch_q2(M5Engine* eng, uint32_t B, const uint32_t* slot_ids,
                                       const int32_t* tokens, uint32_t K,
                                       int32_t* h_out_tokens, __nv_bfloat16* d_hidden_out,
                                       const int32_t* d_tokens_in) {
    const int bj_idx = (B == 1u) ? M5DecodeGraphCache::bigjump_k_index(K) : -1;
    const uint32_t k_cap = (B == 1u) ? M5DecodeGraphCache::MAX_VERIFY_K : M5DecodeGraphCache::MAX_VERIFY_BATCH_K;
    if (!eng || !eng->q2_lm_head || !eng->q2_lm_head->ready ||
        B == 0u || B > M5DecodeGraphCache::MAX_VERIFY_B || B > eng->opts.max_batch ||
        !slot_ids || (!tokens && !d_tokens_in) ||
        (bj_idx < 0 && (K < 2u || K > k_cap))) {
        return false;
    }
    const uint32_t T = B * K;
    if (T > eng->max_work_tokens ||
        T > M5DecodeGraphCache::MAX_VERIFY_T || T > eng->q2_lm_head->max_T) {
        return false;
    }

    const M5ModelConfig& c = eng->cfg;
    cudaStream_t st = eng->stream;
    uint32_t start_pos[M5DecodeGraphCache::MAX_VERIFY_B]{};
    uint32_t max_end_pos = 0u;
    for (uint32_t b = 0u; b < B; ++b) {
        const uint32_t s = slot_ids[b];
        if (s >= eng->opts.max_batch) return false;
        eng->clear_slot_snap_links(s);
        start_pos[b] = eng->sess_pos[s];
        if (start_pos[b] + K > eng->opts.max_ctx) return false;
        if (!m5_kv_ensure_session_mapped(eng, s, start_pos[b] + K, st)) return false;
        if (!m5_gdp_ensure_slot_mapped(eng, s, st)) return false;
        if (start_pos[b] + K > max_end_pos) max_end_pos = start_pos[b] + K;
    }

    if (!ensure_decode_graph_resources(eng) ||
        !eng->decode_graphs.d_verify_meta ||
        !eng->decode_graphs.h_verify_meta) {
        return false;
    }
    M5MtpGdpCkptDesc ckpt{};
    if (!eng->mtp || !m5_mtp_is_ready(eng->mtp) || !m5_mtp_get_gdp_ckpt_desc(eng->mtp, ckpt)) {
        return false;
    }
    const uint32_t ckpt_shift = M5DecodeGraphCache::verify_ckpt_shift(B, K);
    const uint32_t need_slots = ((K - 2u) >> ckpt_shift) + 1u;
    const uint32_t step_cap   = (B == 1u) ? ckpt.max_steps : ckpt.base_steps;
    const bool need_deep      = (B == 1u) && (need_slots > ckpt.base_steps);
    if (eng->num_gdp_layers > 0u &&
        (B > ckpt.max_batch || need_slots > step_cap || !ckpt.d_ssm_ckpts ||
         (need_deep && (!ckpt.d_deep_ssm_ckpts || (ckpt.conv_elems > 0u && !ckpt.d_deep_conv_ckpts))))) {
        return false;
    }
    if (eng->num_gdp_layers > 0u && !m5_mtp_ensure_gdp_ckpt_mapped(eng, eng->mtp, B, need_slots + 1u)) {
        return false;
    }

    M5DecodeGraphCache& gc = eng->decode_graphs;
    if (d_tokens_in) {
        cudaMemcpyAsync(eng->d_token_ids, d_tokens_in, T * sizeof(int32_t),
                        cudaMemcpyDeviceToDevice, st);
    } else if (gc.h_verify_toks) {
        std::memcpy(gc.h_verify_toks, tokens, T * sizeof(int32_t));
        cudaMemcpyAsync(eng->d_token_ids, gc.h_verify_toks, T * sizeof(int32_t),
                        cudaMemcpyHostToDevice, st);
    } else {
        cudaMemcpyAsync(eng->d_token_ids, tokens, T * sizeof(int32_t),
                        cudaMemcpyHostToDevice, st);
    }

    for (uint32_t b = 0u; b < B; ++b) {
        const uint32_t s  = slot_ids[b];
        const uint32_t sp = start_pos[b];
        gc.h_verify_meta[3u * M5DecodeGraphCache::MAX_VERIFY_T + b] = s;
        for (uint32_t k = 0u; k < K; ++k) {
            const uint32_t idx = b * K + k;
            gc.h_verify_meta[idx]                                         = s;
            gc.h_verify_meta[M5DecodeGraphCache::MAX_VERIFY_T + idx]      = sp + k;
            gc.h_verify_meta[2u * M5DecodeGraphCache::MAX_VERIFY_T + idx] = sp + k + 1u;
        }
    }
    cudaMemcpyAsync(gc.d_verify_meta, gc.h_verify_meta,
                    M5DecodeGraphCache::VERIFY_META_WORDS * sizeof(uint32_t),
                    cudaMemcpyHostToDevice, st);

    eng->sync_slot_steering_async(B, slot_ids, /*for_prefill=*/false);

    const bool need_sparse = engine_has_sdsa_layers(eng) && (max_end_pos > c.index_topk);
    const bool debug_on    = g_m5_debug_layers.load(std::memory_order_relaxed);
    const bool can_graph   = eng->opts.use_cuda_graph && !debug_on;

    if (can_graph && ensure_verify_graph(eng, B, K, need_sparse, M5LmHeadMode::kQ2Greedy)) {
        const int mode = need_sparse ? 1 : 0;
        cudaGraphExec_t exec = (bj_idx >= 0) ? gc.verify_q2_bigjump[mode][bj_idx].exec
                                             : gc.verify_q2[mode][B][K].exec;
        if (cudaGraphLaunch(exec, st) != cudaSuccess) {
            return false;
        }
    } else {
        enqueue_verify_step_batch(eng, B, K, need_sparse, ckpt, st,
                                  nullptr, nullptr, nullptr, M5LmHeadMode::kQ2Greedy);
    }

    for (uint32_t b = 0u; b < B; ++b) {
        const uint32_t s = slot_ids[b];
        eng->sess_pos[s] = start_pos[b] + K;
        if (s < eng->slot_last_logits_stale.size()) eng->slot_last_logits_stale[s] = 1u;
    }

    if (d_hidden_out && d_hidden_out != eng->d_final_hidden) {
        cudaMemcpyAsync(d_hidden_out, eng->d_final_hidden,
                        (size_t)T * c.hidden_size * sizeof(__nv_bfloat16),
                        cudaMemcpyDeviceToDevice, st);
    }
    if (!h_out_tokens) {
        return cudaStreamSynchronize(st) == cudaSuccess;
    }
    return resolve_q2_greedy_outputs(eng, eng->d_final_hidden, T, h_out_tokens, st);
}

bool m5_engine_forward_verify_slot_q2(M5Engine* eng, uint32_t sess, const int32_t* tokens, uint32_t K,
                                      int32_t* h_out_tokens, __nv_bfloat16* d_hidden_out,
                                      const int32_t* d_tokens_in) {
    if (!eng || !eng->q2_lm_head || !eng->q2_lm_head->ready ||
        sess >= eng->opts.max_batch || (!tokens && !d_tokens_in) ||
        K == 0u || K > eng->max_work_tokens || K > eng->q2_lm_head->max_T) {
        return false;
    }
    const bool is_graph_k = (K >= 2u && K <= M5DecodeGraphCache::MAX_VERIFY_K) ||
                            (M5DecodeGraphCache::bigjump_k_index(K) >= 0);
    if (is_graph_k &&
        eng->mtp && m5_mtp_is_ready(eng->mtp) &&
        !g_m5_debug_layers.load(std::memory_order_relaxed)) {
        return m5_engine_forward_verify_batch_q2(eng, 1u, &sess, tokens, K,
                                                 h_out_tokens, d_hidden_out, d_tokens_in);
    }

    /* Eager fallback (K == 1 or debug mode) */
    eng->clear_slot_snap_links(sess);
    const uint32_t start_pos = eng->sess_pos[sess];
    if (start_pos + K > eng->opts.max_ctx) return false;

    const M5ModelConfig& c = eng->cfg;
    cudaStream_t st = eng->stream;
    if (!m5_kv_ensure_session_mapped(eng, sess, start_pos + K, st)) return false;
    if (!m5_gdp_ensure_slot_mapped(eng, sess, st)) return false;

    const bool steer_verify = eng->sync_slot_steering_async(1u, &sess, /*for_prefill=*/false);
    if (d_tokens_in) {
        cudaMemcpyAsync(eng->d_token_ids, d_tokens_in, K * sizeof(int32_t), cudaMemcpyDeviceToDevice, st);
    } else {
        cudaMemcpyAsync(eng->d_token_ids, tokens, K * sizeof(int32_t), cudaMemcpyHostToDevice, st);
    }
    if (eng->mtp && eng->num_gdp_layers > 0u && !m5_mtp_ensure_gdp_ckpt_mapped(eng, eng->mtp, 1u, K)) {
        return false;
    }
    const bool armed_ckpt = (eng->mtp && eng->num_gdp_layers > 0u)
                                ? m5_mtp_arm_verify_checkpoints(eng->mtp, K)
                                : false;
    launch_embed_to_wide_streams(eng->embed_tokens, eng->d_token_ids, eng->d_streams,
                                 K, c.wide_streams, c.hidden_size, c.residual_in_fp32, st);
    run_single_slot_layers(eng, sess, start_pos, K, false, steer_verify);
    if (armed_ckpt) {
        m5_gdp_disarm_verify_checkpoints();
    }
    eng->sess_pos[sess] = start_pos + K;
    if (sess < eng->slot_last_logits_stale.size()) eng->slot_last_logits_stale[sess] = 1u;

    if (d_hidden_out && d_hidden_out != eng->d_final_hidden) {
        cudaMemcpyAsync(d_hidden_out, eng->d_final_hidden,
                        (size_t)K * c.hidden_size * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, st);
    }
    if (!h_out_tokens) {
        return cudaStreamSynchronize(st) == cudaSuccess;
    }
    if (!enqueue_lm_head_q2_greedy(eng, eng->d_final_hidden, K, st)) return false;
    return resolve_q2_greedy_outputs(eng, eng->d_final_hidden, K, h_out_tokens, st);
}

bool m5_engine_decode_slots(M5Engine* eng, uint32_t B, const uint32_t* slot_ids,
                            const int32_t* input_tokens, const M5SamplingParams* sampling_params,
                            int32_t* next_tokens_out) {
    if (!eng || B == 0u || B > eng->opts.max_batch || !slot_ids || !input_tokens || !next_tokens_out) return false;
    const M5ModelConfig& c = eng->cfg;
    cudaStream_t st = eng->stream;

    const bool has_pinned = ensure_decode_graph_resources(eng);
    std::vector<uint32_t>         fb_pos, fb_seqlen;
    std::vector<M5SamplingParams> fb_sp;
    int32_t*          h_tok  = nullptr;
    uint32_t*         h_slot = nullptr;
    uint32_t*         h_pos  = nullptr;
    uint32_t*         h_seq  = nullptr;
    M5SamplingParams* h_sp   = nullptr;
    int32_t*          h_out  = nullptr;

    if (has_pinned) {
        M5DecodeGraphCache& gc = eng->decode_graphs;
        h_tok  = gc.h_token_ids;
        h_slot = gc.h_slot_ids;
        h_pos  = gc.h_positions;
        h_seq  = gc.h_seq_lens;
        h_sp   = gc.h_sampling;
        h_out  = gc.h_out_tokens;
    } else {
        fb_pos.resize(B);
        fb_seqlen.resize(B);
        fb_sp.resize(B);
        h_pos = fb_pos.data();
        h_seq = fb_seqlen.data();
        h_sp  = fb_sp.data();
    }

    uint32_t max_seqlen = 0u;
    const bool debug_on = g_m5_debug_layers.load(std::memory_order_relaxed);
    bool batch_has_vocab_mask = false;
    if (eng->active_vocab_mask_cnt > 0u) {
        for (uint32_t b = 0u; b < B; ++b) {
            const uint32_t s = slot_ids[b];
            if (s < eng->h_vocab_mask_active.size() && eng->h_vocab_mask_active[s]) {
                batch_has_vocab_mask = true;
                break;
            }
        }
    }
    bool use_q2_decode = !batch_has_vocab_mask &&
                         m5_engine_has_lm_head_q2(eng) &&
                         (B <= eng->q2_lm_head->max_T) &&
                         !debug_on;
    bool use_stoch_decode = !batch_has_vocab_mask &&
                            m5_has_exact_stoch_screen(eng) &&
                            (B <= eng->q2_lm_head->max_T) &&
                            !debug_on;
    for (uint32_t b = 0u; b < B; ++b) {
        const uint32_t s = slot_ids[b];
        if (s >= eng->opts.max_batch) return false;
        eng->clear_slot_snap_links(s);
        const uint32_t pos = eng->sess_pos[s];
        const uint32_t seq = pos + 1u;
        if (pos >= eng->opts.max_ctx) return false;
        if (!m5_kv_ensure_session_mapped(eng, s, seq, st)) return false;
        if (!m5_gdp_ensure_slot_mapped(eng, s, st)) return false;
        if (has_pinned) {
            h_tok[b]  = input_tokens[b];
            h_slot[b] = s;
        }
        h_pos[b] = pos;
        h_seq[b] = seq;
        h_sp[b]  = sampling_params ? sampling_params[b] : M5SamplingParams{};
        if (use_q2_decode) {
            if (h_sp[b].presence_reset ||
                !sparkles::sm121::lm_head_q2::can_use_q2_greedy_screen(
                    h_sp[b].temperature,
                    /*need_logprobs=*/false,
                    /*echo=*/false,
                    /*has_logit_bias=*/false,
                    /*has_penalties=*/(h_sp[b].presence_penalty != 0.0f))) {
                use_q2_decode = false;
            }
        }
        if (use_stoch_decode) {
            if (h_sp[b].presence_reset ||
                !sparkles::sm121::lm_head_exact_stoch::can_use_exact_stoch_or_topk_screen(
                    h_sp[b].temperature,
                    h_sp[b].min_p,
                    h_sp[b].top_k,
                    /*need_logprobs=*/false,
                    /*echo=*/false,
                    /*has_logit_bias=*/false,
                    /*has_penalties=*/(h_sp[b].presence_penalty != 0.0f),
                    h_sp[b].top_p)) {
                use_stoch_decode = false;
            }
        }
        if (seq > max_seqlen) max_seqlen = seq;
    }
    if (use_q2_decode) use_stoch_decode = false;

    const bool need_sparse = engine_has_sdsa_layers(eng) && (max_seqlen > c.index_topk);
    const bool can_graph   = !batch_has_vocab_mask && eng->opts.use_cuda_graph && !debug_on && (B <= M5DecodeGraphCache::MAX_GRAPH_B);

    /* Stage 3B-1: Bucket B in [9..32] into pre-warmed {12, 16, 24, 32} CUDA Graphs using
     * isolated scratch pad slots [max_batch .. max_batch + pad - 1] so padded lanes NEVER
     * touch live slot KV caches, GDP states, seen masks, or hidden/logit buffers! */
    uint32_t exec_B = B;
    if (can_graph && has_pinned && eng->vmm.pad_slot_ready && B > 8u && B <= 32u) {
        const uint32_t bk = m5_decode_graph_bucket(B, eng->opts.max_batch);
        const uint32_t pad_n = (bk > B) ? (bk - B) : 0u;
        const bool lm_cap_ok =
            (!use_q2_decode || bk <= eng->q2_lm_head->max_T) &&
            (!use_stoch_decode || bk <= eng->q2_lm_head->stoch_max_T);
        if (pad_n > 0u && pad_n <= eng->vmm.pad_slot_count &&
            bk <= eng->decode_graphs.pinned_cap && lm_cap_ok) {
            bool pad_ok = true;
            for (uint32_t p = 0u; p < pad_n; ++p) {
                const uint32_t ps = eng->vmm.pad_slot_base + p;
                if (!m5_gdp_ensure_slot_mapped(eng, ps, st)) {
                    pad_ok = false;
                    break;
                }
                const uint32_t lane = B + p;
                h_tok[lane]  = 0;
                h_slot[lane] = ps;
                h_pos[lane]  = 0u;
                h_seq[lane]  = 1u;
                h_sp[lane]   = h_sp[0];
                h_sp[lane].presence_reset = false;
            }
            if (pad_ok) exec_B = bk;
        }
    }

    cudaMemcpyAsync(eng->d_token_ids, has_pinned ? h_tok  : input_tokens, exec_B * sizeof(int32_t),          cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(eng->d_slot_ids,  has_pinned ? h_slot : slot_ids,     exec_B * sizeof(uint32_t),         cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(eng->d_positions, h_pos,                              exec_B * sizeof(uint32_t),         cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(eng->d_seq_lens,  h_seq,                              exec_B * sizeof(uint32_t),         cudaMemcpyHostToDevice, st);
    if (use_stoch_decode) {
        M5LmHeadQ2State* q2s = eng->q2_lm_head;
        for (uint32_t b = 0u; b < exec_B; ++b) {
            q2s->h_stoch_params[b] = to_stoch_params(h_sp[b]);
        }
        cudaMemcpyAsync(q2s->d_stoch_params, q2s->h_stoch_params,
                        (size_t)exec_B * sizeof(sparkles::sm121::lm_head_exact_stoch::StochSampleParams),
                        cudaMemcpyHostToDevice, st);
    } else if (!use_q2_decode) {
        cudaMemcpyAsync(eng->d_sampling, h_sp,                            exec_B * sizeof(M5SamplingParams), cudaMemcpyHostToDevice, st);
    }

    if (eng->mtp && m5_mtp_is_ready(eng->mtp)) {
        if (!m5_mtp_ingest_ar_decode_slots(eng, eng->mtp, B, slot_ids, h_pos, input_tokens)) {
            return false;
        }
    }

    eng->sync_slot_steering_async(B, slot_ids, /*for_prefill=*/false);

    if (use_q2_decode) {
        if (can_graph && ensure_decode_graph(eng, exec_B, need_sparse, M5LmHeadMode::kQ2Greedy)) {
            const int mode = need_sparse ? 1 : 0;
            if (cudaGraphLaunch(eng->decode_graphs.decode_q2[mode][exec_B].exec, st) != cudaSuccess) {
                return false;
            }
        } else {
            enqueue_decode_step(eng, B, need_sparse, st, nullptr, nullptr, nullptr, M5LmHeadMode::kQ2Greedy);
        }
    } else if (use_stoch_decode) {
        if (can_graph && ensure_decode_graph(eng, exec_B, need_sparse, M5LmHeadMode::kExactStoch)) {
            const int mode = need_sparse ? 1 : 0;
            if (cudaGraphLaunch(eng->q2_lm_head->decode_stoch[mode][exec_B].exec, st) != cudaSuccess) {
                return false;
            }
        } else {
            enqueue_decode_step(eng, B, need_sparse, st, nullptr, nullptr, nullptr, M5LmHeadMode::kExactStoch);
        }
    } else if (can_graph && ensure_decode_graph(eng, exec_B, need_sparse, M5LmHeadMode::kExactFull)) {
        const int mode = need_sparse ? 1 : 0;
        if (cudaGraphLaunch(eng->decode_graphs.decode[mode][exec_B].exec, st) != cudaSuccess) {
            return false;
        }
    } else {
        enqueue_decode_step(eng, B, need_sparse, st, nullptr, nullptr, nullptr, M5LmHeadMode::kExactFull, batch_has_vocab_mask);
    }

    for (uint32_t b = 0u; b < B; ++b) {
        const uint32_t s = slot_ids[b];
        eng->sess_pos[s] = h_seq[b];
        if (s < eng->slot_last_logits_stale.size()) {
            eng->slot_last_logits_stale[s] = (use_q2_decode || use_stoch_decode) ? 1u : 0u;
        }
    }

    if (use_q2_decode) {
        if (!resolve_q2_greedy_outputs(eng, eng->d_final_hidden, B, next_tokens_out, st)) {
            return false;
        }
    } else if (use_stoch_decode) {
        if (!resolve_exact_stoch_sample_outputs(eng, eng->d_final_hidden, B, h_sp, slot_ids, next_tokens_out, st)) {
            return false;
        }
    } else {
        cudaMemcpyAsync(has_pinned ? h_out : next_tokens_out, eng->d_out_tokens, B * sizeof(int32_t), cudaMemcpyDeviceToHost, st);
        if (cudaStreamSynchronize(st) != cudaSuccess) return false;
        if (has_pinned) {
            std::memcpy(next_tokens_out, h_out, B * sizeof(int32_t));
        }
    }

    if (eng->mtp && m5_mtp_is_ready(eng->mtp)) {
        m5_mtp_note_ar_decode_slots(eng->mtp, B, slot_ids, h_seq);
    }
    for (uint32_t b = 0u; b < B; ++b) {
        const uint32_t s = slot_ids[b];
        const uint32_t pre_p = (h_seq[b] > 0u) ? (h_seq[b] - 1u) : 0u;
        eng->observe_slot_suffix_cur(s, pre_p, input_tokens[b]);
        eng->observe_slot_suffix_emitted(s, pre_p, &next_tokens_out[b], 1u);
    }
    return true;
}

bool m5_engine_spec_step_slot0_ex(M5Engine* eng, int32_t cur_tok, uint32_t max_emit, bool allow_mtp,
                                  int32_t* out_tokens, uint32_t* out_count,
                                  uint64_t* out_drafted, uint64_t* out_accepted,
                                  const M5SamplingParams* sampling,
                                  bool ignore_eos) {
    if (!eng || !eng->mtp || !m5_mtp_is_ready(eng->mtp)) return false;
    eng->clear_slot_snap_links(0u);
    if (!m5_gdp_ensure_slot_mapped(eng, 0u, eng->stream)) return false;
    M5StochVerifyScope stoch_scope(eng, sampling, sampling ? 1u : 0u);
    return m5_mtp_run_spec_step_slot0(eng, eng->mtp, cur_tok, max_emit, allow_mtp,
                                      out_tokens, out_count, out_drafted, out_accepted,
                                      sampling, ignore_eos);
}

bool m5_engine_spec_step_slot0(M5Engine* eng, int32_t cur_tok, uint32_t max_emit, bool allow_mtp,
                               int32_t* out_tokens, uint32_t* out_count,
                               uint64_t* out_drafted, uint64_t* out_accepted,
                               const M5SamplingParams* sampling) {
    return m5_engine_spec_step_slot0_ex(eng, cur_tok, max_emit, allow_mtp,
                                        out_tokens, out_count, out_drafted, out_accepted,
                                        sampling, false);
}

bool m5_engine_spec_step_batch_ex(M5Engine* eng, uint32_t B, const uint32_t* slot_ids,
                                  const int32_t* input_tokens, const uint32_t* max_emit_per_slot,
                                  uint32_t req_kd, int32_t* out_tokens_stride8, uint32_t* out_counts,
                                  uint64_t* out_drafted, uint64_t* out_accepted, uint32_t* out_used_kd,
                                  const M5SamplingParams* sampling_params,
                                  const uint8_t* ignore_eos_mask) {
    if (!eng || !eng->mtp || !m5_mtp_is_ready(eng->mtp)) return false;
    if (slot_ids) {
        for (uint32_t b = 0u; b < B; ++b) {
            eng->clear_slot_snap_links(slot_ids[b]);
            if (!m5_gdp_ensure_slot_mapped(eng, slot_ids[b], eng->stream)) return false;
        }
    }
    M5StochVerifyScope stoch_scope(eng, sampling_params, sampling_params ? B : 0u);
    return m5_mtp_run_spec_step_batch(eng, eng->mtp, B, slot_ids, input_tokens, max_emit_per_slot,
                                      req_kd, out_tokens_stride8, out_counts,
                                      out_drafted, out_accepted, out_used_kd,
                                      sampling_params, ignore_eos_mask);
}

bool m5_engine_spec_step_batch(M5Engine* eng, uint32_t B, const uint32_t* slot_ids,
                               const int32_t* input_tokens, const uint32_t* max_emit_per_slot,
                               uint32_t req_kd, int32_t* out_tokens_stride8, uint32_t* out_counts,
                               uint64_t* out_drafted, uint64_t* out_accepted, uint32_t* out_used_kd,
                               const M5SamplingParams* sampling_params) {
    return m5_engine_spec_step_batch_ex(eng, B, slot_ids, input_tokens, max_emit_per_slot,
                                        req_kd, out_tokens_stride8, out_counts,
                                        out_drafted, out_accepted, out_used_kd,
                                        sampling_params, nullptr);
}

bool m5_engine_get_last_logits(M5Engine* eng, uint32_t sess, float* host_out_vocab) {
    if (!eng || sess >= eng->opts.max_batch || !host_out_vocab) return false;
    if (sess < eng->slot_last_logits_stale.size() && eng->slot_last_logits_stale[sess]) {
        const __nv_bfloat16* d_sh = eng->d_slot_hidden + (size_t)sess * eng->cfg.hidden_size;
        float* d_ll = eng->d_last_logits + (size_t)sess * eng->cfg.vocab_size;
        launch_lm_head_fp32(d_sh, eng->lm_head, d_ll, 1u, eng->stream);
        eng->slot_last_logits_stale[sess] = 0u;
    }
    cudaStreamSynchronize(eng->stream);
    return cudaMemcpy(host_out_vocab, eng->d_last_logits + (size_t)sess * eng->cfg.vocab_size,
                      eng->cfg.vocab_size * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess;
}

bool m5_engine_get_logits_fp32(M5Engine* eng, uint32_t sess, float* host_out_vocab) {
    return m5_engine_get_last_logits(eng, sess, host_out_vocab);
}

void m5_engine_set_debug_layers(M5Engine* eng, bool enabled) {
    (void)eng;
    g_m5_debug_layers.store(enabled, std::memory_order_relaxed);
}

bool m5_engine_eval_logits(M5Engine* eng,
                           const int32_t* tokens,
                           uint32_t T,
                           const uint32_t* eval_positions,
                           uint32_t num_eval,
                           float* out_logits_host,
                           int32_t* out_next_token,
                           bool dump_layer_debug) {
    if (!eng || !tokens || T == 0u || T > eng->opts.max_ctx) return false;
    if (num_eval > 0u && (!eval_positions || !out_logits_host)) return false;
    for (uint32_t ei = 0u; ei < num_eval; ++ei) {
        if (eval_positions[ei] >= T) {
            std::fprintf(stderr, "[m5_engine] eval_position[%u]=%u out of range (T=%u)\n",
                         ei, eval_positions[ei], T);
            return false;
        }
    }

    const M5ModelConfig& c = eng->cfg;
    cudaStream_t st = eng->stream;
    m5_engine_reset_session(eng, 0u);
    if (!m5_kv_ensure_session_mapped(eng, 0u, T, st)) return false;
    if (!m5_gdp_ensure_slot_mapped(eng, 0u, st)) return false;

    const uint32_t chunk_cap = std::min(eng->opts.prefill_chunk, eng->max_work_tokens);
    if (chunk_cap == 0u) return false;

    const uint32_t slot0 = 0u;
    const bool steer_prefill = eng->sync_slot_steering_async(1u, &slot0, /*for_prefill=*/true);

    uint32_t offset = 0u;
    while (offset < T) {
        const uint32_t chunk = std::min(T - offset, chunk_cap);
        if (!eng->prefill_tok_ring.stage_tokens_async(tokens + offset, chunk, eng->d_token_ids, st)) {
            return false;
        }

        const bool is_last_chunk = (offset + chunk == T);
        const bool dbg_this = (dump_layer_debug || g_m5_debug_layers.load(std::memory_order_relaxed)) && is_last_chunk;
        const bool has_mtp_eval = (eng->mtp && m5_mtp_is_ready(eng->mtp));
        bool need_non_last_eval = false;
        for (uint32_t ei = 0u; ei < num_eval; ++ei) {
            const uint32_t ep = eval_positions[ei];
            if (ep >= offset && ep + 1u < offset + chunk) {
                need_non_last_eval = true;
                break;
            }
        }
        const bool tail_last_only = (!has_mtp_eval && !dbg_this && !need_non_last_eval);
        if (!((!dbg_this && !steer_prefill) &&
              try_run_prefill_chunk_graphed(eng, 0u, offset, chunk, tail_last_only))) {
            launch_embed_to_wide_streams(eng->embed_tokens, eng->d_token_ids, eng->d_streams,
                                         chunk, c.wide_streams, c.hidden_size, c.residual_in_fp32, st);
            run_single_slot_layers(eng, 0u, offset, chunk, dbg_this, steer_prefill,
                                   /*tail_last_only=*/tail_last_only);
        }
        eng->sess_pos[0] = offset + chunk;
        if (eng->mtp && m5_mtp_is_ready(eng->mtp)) {
            if (!m5_mtp_ingest_prefill_chunk(eng, eng->mtp, 0u, offset,
                                             eng->d_token_ids, eng->d_final_hidden, chunk)) {
                return false;
            }
        }

        for (uint32_t ei = 0u; ei < num_eval; ++ei) {
            const uint32_t ep = eval_positions[ei];
            if (ep >= offset && ep < offset + chunk) {
                const __nv_bfloat16* hp = eng->d_final_hidden + (size_t)(ep - offset) * c.hidden_size;
                launch_lm_head_fp32(hp, eng->lm_head, eng->d_logits, 1u, st);
                if (cudaMemcpyAsync(out_logits_host + (size_t)ei * c.vocab_size,
                                    eng->d_logits,
                                    (size_t)c.vocab_size * sizeof(float),
                                    cudaMemcpyDeviceToHost, st) != cudaSuccess) {
                    return false;
                }
                if (cudaStreamSynchronize(st) != cudaSuccess) return false;
            }
        }

        if (is_last_chunk) {
            const __nv_bfloat16* d_last_h = eng->d_final_hidden + (size_t)(chunk - 1u) * c.hidden_size;
            cudaMemcpyAsync(eng->d_slot_hidden, d_last_h,
                            (size_t)c.hidden_size * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, st);
            if (out_next_token) {
                launch_lm_head_fp32(d_last_h, eng->lm_head, eng->d_logits, 1u, st);
                cudaMemcpyAsync(eng->d_last_logits, eng->d_logits,
                                (size_t)c.vocab_size * sizeof(float), cudaMemcpyDeviceToDevice, st);
                if (!eng->slot_last_logits_stale.empty()) eng->slot_last_logits_stale[0] = 0u;
                M5SamplingParams greedy_sp{};
                greedy_sp.temperature = 0.0f;
                greedy_sp.top_p = 1.0f;
                greedy_sp.min_p = 0.0f;
                greedy_sp.top_k = 0u;
                const uint32_t slot0 = 0u;
                cudaMemcpyAsync(eng->d_sampling, &greedy_sp, sizeof(M5SamplingParams), cudaMemcpyHostToDevice, st);
                cudaMemcpyAsync(eng->d_slot_ids, &slot0, sizeof(uint32_t), cudaMemcpyHostToDevice, st);
                launch_sample_tokens(eng->d_logits, 1u, c.vocab_size, eng->d_sampling, eng->d_out_tokens, st,
                                     eng->d_seen_mask, eng->d_slot_ids, eng->seen_mask_words);
                int32_t tok = 0;
                if (cudaMemcpyAsync(&tok, eng->d_out_tokens, sizeof(int32_t), cudaMemcpyDeviceToHost, st) != cudaSuccess) {
                    return false;
                }
                if (cudaStreamSynchronize(st) != cudaSuccess) return false;
                eng->prefill_tok_ring.mark_all_idle();
                *out_next_token = tok;
            }
        }
        offset += chunk;
    }
    return true;
}

/* ============================================================================
 * Runtime .svec Activation Steering C API (Zero Overhead When Unloaded)
 * ============================================================================ */

bool m5_engine_has_steering(const M5Engine* eng) {
    return eng && eng->steer_bank_ready && eng->h_steer_bank.num_vecs > 0u;
}

uint32_t m5_engine_num_steering_vectors(const M5Engine* eng) {
    return (eng && eng->steer_bank_ready) ? eng->h_steer_bank.num_vecs : 0u;
}

const std::vector<sparkles::SteeringVectorInfo>& m5_engine_steering_vectors(const M5Engine* eng) {
    static const std::vector<sparkles::SteeringVectorInfo> empty;
    return eng ? eng->steer_vec_infos : empty;
}

bool m5_engine_load_steering_vec(M5Engine* eng, const char* svec_path, std::string* err) {
    auto fail = [&](const std::string& msg) -> bool {
        if (err) *err = msg;
        return false;
    };
    if (!eng || !svec_path || !svec_path[0]) return fail("Invalid engine or .svec path");
    if (eng->h_steer_bank.num_vecs >= M5_STEER_MAX_VECS) {
        return fail("Maximum preloaded .svec vectors reached (" + std::to_string(M5_STEER_MAX_VECS) + ")");
    }

    sparkles::SvecFile sf{};
    std::string lerr;
    if (!sparkles::load_svec_file(svec_path, sf, &lerr)) {
        return fail(lerr);
    }
    if (!m5_validate_svec_for_config(sf.header, eng->cfg, &lerr)) {
        return fail("Steering vector '" + sf.name + "': " + lerr);
    }
    for (const auto& ex : eng->steer_vec_infos) {
        if (ex.name == sf.name) {
            return fail("Duplicate steering vector name '" + sf.name + "'");
        }
    }

    if (eng->stream) {
        if (cudaStreamSynchronize(eng->stream) != cudaSuccess) {
            return fail("cudaStreamSynchronize failed before loading .svec");
        }
    }

    if (eng->steer_slot_cap == 0u) {
        eng->steer_slot_cap = std::max<uint32_t>(eng->opts.max_batch, M5DecodeGraphCache::MAX_GRAPH_B);
        const M5SlotSteeringDev inactive{-1, 0.0f, 0.0f, 0u, {0u, 0u, 0u}};
        eng->h_slot_steer_decode.assign(eng->steer_slot_cap, inactive);
        eng->h_slot_steer_prefill.assign(eng->steer_slot_cap, inactive);
    }

    if (!eng->d_steer_bank) {
        eng->d_steer_bank = eng->alloc_gpu<M5SteerBank>(1u);
        if (!eng->d_steer_bank) return fail("OOM allocating M5SteerBank");
    }
    if (!eng->d_slot_steering) {
        eng->d_slot_steering = eng->alloc_gpu<M5SlotSteeringDev>(eng->steer_slot_cap);
        if (!eng->d_slot_steering) return fail("OOM allocating d_slot_steering");
    }
    if (!eng->d_ragged_tok_slots && eng->max_work_tokens > 0u) {
        eng->d_ragged_tok_slots = eng->alloc_gpu<uint32_t>(eng->max_work_tokens);
        if (!eng->d_ragged_tok_slots) return fail("OOM allocating d_ragged_tok_slots");
    }
    if (!eng->h_slot_steer_ring) {
        const size_t ring_bytes = (size_t)M5_STEER_PIN_RING * eng->steer_slot_cap * sizeof(M5SlotSteeringDev);
        if (cudaMallocHost(reinterpret_cast<void**>(&eng->h_slot_steer_ring), ring_bytes) != cudaSuccess) {
            return fail("OOM allocating pinned h_slot_steer_ring");
        }
        for (uint32_t r = 0u; r < M5_STEER_PIN_RING; ++r) {
            std::memcpy(eng->h_slot_steer_ring + (size_t)r * eng->steer_slot_cap,
                        eng->h_slot_steer_decode.data(),
                        (size_t)eng->steer_slot_cap * sizeof(M5SlotSteeringDev));
        }
        if (cudaMemcpy(eng->d_slot_steering, eng->h_slot_steer_ring,
                       (size_t)eng->steer_slot_cap * sizeof(M5SlotSteeringDev),
                       cudaMemcpyHostToDevice) != cudaSuccess) {
            return fail("Failed to initialize d_slot_steering");
        }
    }

    __nv_bfloat16* d_ffn  = nullptr;
    __nv_bfloat16* d_attn = nullptr;
    if (!sf.ffn_bf16.empty()) {
        d_ffn = eng->alloc_gpu<__nv_bfloat16>(sf.ffn_bf16.size());
        if (!d_ffn) return fail("OOM allocating .svec FFN payload");
        if (cudaMemcpy(d_ffn, sf.ffn_bf16.data(),
                       sf.ffn_bf16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) != cudaSuccess) {
            return fail("Failed to upload .svec FFN payload");
        }
    }
    if (!sf.attn_bf16.empty()) {
        d_attn = eng->alloc_gpu<__nv_bfloat16>(sf.attn_bf16.size());
        if (!d_attn) return fail("OOM allocating .svec Attn payload");
        if (cudaMemcpy(d_attn, sf.attn_bf16.data(),
                       sf.attn_bf16.size() * sizeof(uint16_t), cudaMemcpyHostToDevice) != cudaSuccess) {
            return fail("Failed to upload .svec Attn payload");
        }
    }

    const bool     was_ready      = eng->steer_bank_ready;
    const uint64_t prev_ffn_mask  = eng->h_steer_bank.union_ffn_mask;
    const uint64_t prev_attn_mask = eng->h_steer_bank.union_attn_mask;

    const uint32_t vid = eng->h_steer_bank.num_vecs;
    M5SteerVecDesc& vd = eng->h_steer_bank.vecs[vid];
    vd.ffn_data        = d_ffn;
    vd.attn_data       = d_attn;
    vd.ffn_layer_mask  = sf.header.ffn_layer_mask;
    vd.attn_layer_mask = sf.header.attn_layer_mask;
    vd.rank            = sf.header.rank;
    vd.pad             = 0u;

    eng->h_steer_bank.union_ffn_mask  |= sf.header.ffn_layer_mask;
    eng->h_steer_bank.union_attn_mask |= sf.header.attn_layer_mask;
    eng->h_steer_bank.num_vecs         = vid + 1u;
    if (cudaMemcpy(eng->d_steer_bank, &eng->h_steer_bank, sizeof(M5SteerBank),
                   cudaMemcpyHostToDevice) != cudaSuccess) {
        return fail("Failed to upload M5SteerBank");
    }

    sparkles::SteeringVectorInfo info{};
    info.id              = static_cast<int32_t>(vid);
    info.name            = sf.name;
    info.num_layers      = sf.header.num_layers;
    info.hidden_size     = sf.header.hidden_size;
    info.rank            = sf.header.rank;
    info.ffn_layer_mask  = sf.header.ffn_layer_mask;
    info.attn_layer_mask = sf.header.attn_layer_mask;
    info.orthonormalized = (sf.header.flags & sparkles::SVEC_FLAG_ORTHONORMALIZED) != 0u;
    eng->steer_vec_infos.push_back(std::move(info));

    eng->steer_bank_ready = true;
    eng->slot_steer_dirty = true;
    if (!was_ready || eng->h_steer_bank.union_ffn_mask != prev_ffn_mask ||
        eng->h_steer_bank.union_attn_mask != prev_attn_mask) {
        eng->decode_graphs.invalidate_graphs();
    }

    std::fprintf(stderr,
                 "[m5_engine] Loaded .svec '%s' (id=%u, num_layers=%u, hidden_size=%u, rank=%u, ffn_mask=0x%llx, attn_mask=0x%llx)\n",
                 sf.name.c_str(), vid, sf.header.num_layers, sf.header.hidden_size, sf.header.rank,
                 (unsigned long long)sf.header.ffn_layer_mask,
                 (unsigned long long)sf.header.attn_layer_mask);
    return true;
}

void m5_engine_set_slot_steering(M5Engine* eng,
                                 uint32_t sess,
                                 int32_t vector_id,
                                 float proj_scale,
                                 float add_scale,
                                 bool active,
                                 bool prefill_active) {
    if (!eng || sess >= eng->steer_slot_cap) return;
    const M5SlotSteeringDev dec{vector_id, proj_scale, add_scale, static_cast<uint8_t>(active ? 1u : 0u), {0u, 0u, 0u}};
    const M5SlotSteeringDev pre{vector_id, proj_scale, add_scale, static_cast<uint8_t>((active && prefill_active) ? 1u : 0u), {0u, 0u, 0u}};
    const M5SlotSteeringDev& od = eng->h_slot_steer_decode[sess];
    const M5SlotSteeringDev& op = eng->h_slot_steer_prefill[sess];
    if (od.vector_id != dec.vector_id || od.proj_scale != dec.proj_scale ||
        od.add_scale != dec.add_scale || od.active != dec.active ||
        op.vector_id != pre.vector_id || op.proj_scale != pre.proj_scale ||
        op.add_scale != pre.add_scale || op.active != pre.active) {
        eng->h_slot_steer_decode[sess]  = dec;
        eng->h_slot_steer_prefill[sess] = pre;
        eng->slot_steer_dirty = true;
        eng->clear_slot_snap_links(sess);
    }
}
