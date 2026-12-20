/*
 * Forward Execution Runtime for Muse-Glimmer-1.5-30B (`--arch glimmer`).
 *
 * Implements the exact MuseGlimmerForConditionalGeneration text-trunk forward pass:
 *   1. MuseGlimmerTextNormedEmbedding (weightless RMSNorm, eps=1e-5)
 *   2. 52 layers (3:1 SWA RoPE theta=500k W=2048 : Full NoPE):
 *      - CenteredRMSNorm (1 + w, eps=1e-5)
 *      - Q, K, V, Gate projections + Weightless QK-Norm (Q *= 3.87) + RoPE/NoPE
 *      - Demand-paged Full KV & per-session SWA Ring KV + Online-Softmax GQA + * sigmoid(Gate)
 *      - O projection + CenteredRMSNorm (1 + w, post_norm_eps=1e-8) + residual add
 *      - CenteredRMSNorm (1 + w, eps=1e-5) + SwiGLU MLP + CenteredRMSNorm (1 + w, 1e-8) + residual add
 *   3. StandardRMSNorm (w, NOT 1 + w, eps=1e-5) + LM Head (FP32)
 *   4. logits = logits * output_multiplier; softcap * tanh(logits / softcap)
 */

#include "glimmer_engine.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

using namespace sparkles::glimmer;

namespace {

std::atomic<bool> g_glimmer_debug_layers{false};

inline float bf16_bits_to_f32(uint16_t u) {
    const uint32_t bits = ((uint32_t)u) << 16;
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(float));
    return f;
}

void debug_print_bf16_stats(cudaStream_t st, int layer_idx, const char* tag,
                            const __nv_bfloat16* d_buf, uint32_t T, uint32_t H) {
    if (!d_buf || T == 0u || H == 0u) return;
    std::vector<uint16_t> row(H, 0u);
    if (cudaStreamSynchronize(st) != cudaSuccess) return;
    if (cudaMemcpy(row.data(), d_buf + (size_t)(T - 1u) * H,
                   (size_t)H * sizeof(uint16_t), cudaMemcpyDeviceToHost) != cudaSuccess) {
        return;
    }
    double sq = 0.0;
    double max_abs = 0.0;
    for (uint32_t i = 0u; i < H; ++i) {
        const double v = (double)bf16_bits_to_f32(row[i]);
        sq += v * v;
        const double av = std::fabs(v);
        if (av > max_abs) max_abs = av;
    }
    const float h0 = (H > 0u) ? bf16_bits_to_f32(row[0]) : 0.0f;
    const float h1 = (H > 1u) ? bf16_bits_to_f32(row[1]) : 0.0f;
    const float h2 = (H > 2u) ? bf16_bits_to_f32(row[2]) : 0.0f;
    const float h3 = (H > 3u) ? bf16_bits_to_f32(row[3]) : 0.0f;
    std::fprintf(stderr,
                 "[GLIMMER DBG L=%2d %-20s] l2=%.4f rms=%.5f max_abs=%.4f head4=[%.4f, %.4f, %.4f, %.4f]\n",
                 layer_idx, tag, std::sqrt(sq), std::sqrt(sq / (double)H), max_abs,
                 h0, h1, h2, h3);
}

/* Tiled NVFP4 -> BF16 dequant + cuBLAS BF16 Tensor Core prefill GEMM (M > 4).
 * Bounds scratch strictly to eng->dequant_scratch_elems (<= 256 MiB) while matching
 * exact W4A16 NVFP4 dequant math. */
bool linear_nvfp4_cublas_tiled(GlimmerEngine* eng,
                               const __nv_bfloat16* X,
                               const GlimmerLinearWeight& W,
                               void* Y_raw,
                               cudaDataType_t out_dtype,
                               size_t out_elem_bytes,
                               uint32_t M,
                               cudaStream_t stream) {
    if (!eng->d_dequant_scratch || eng->dequant_scratch_elems < (size_t)W.cols) {
        return false;
    }
    const uint8_t* w_pk = static_cast<const uint8_t*>(W.data);
    const uint8_t* w_sc = W.scale;
    const size_t half_k = (size_t)(W.cols >> 1);
    const size_t blk_k  = (size_t)(W.cols >> 4);

    uint32_t max_rows = (uint32_t)std::min<size_t>(W.rows, eng->dequant_scratch_elems / (size_t)W.cols);
    if (max_rows == 0u) return false;
    if (max_rows < W.rows && max_rows >= 16u) {
        max_rows &= ~15u; /* Keep Y + row0 32B/64B aligned for Tensor Core epilogue */
    }

    const float alpha = 1.0f;
    const float beta  = 0.0f;
    uint8_t* y_bytes  = static_cast<uint8_t*>(Y_raw);

    for (uint32_t row0 = 0u; row0 < W.rows; row0 += max_rows) {
        const uint32_t n_tile = std::min(max_rows, W.rows - row0);
        const uint8_t* pk_tile = w_pk + (size_t)row0 * half_k;
        const uint8_t* sc_tile = w_sc + (size_t)row0 * blk_k;
        const float*   s2_tile = W.scale_f32 ? (W.scale_f32 + row0) : nullptr;

        launch_dequant_nvfp4_to_bf16(
            pk_tile, sc_tile, W.scale2, s2_tile,
            eng->d_dequant_scratch, n_tile, W.cols, stream);

        const cublasStatus_t st = cublasGemmEx(
            eng->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
            (int)n_tile, (int)M, (int)W.cols,
            &alpha,
            eng->d_dequant_scratch, CUDA_R_16BF, (int)W.cols,
            X,                      CUDA_R_16BF, (int)W.cols,
            &beta,
            y_bytes + (size_t)row0 * out_elem_bytes, out_dtype, (int)W.rows,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (st != CUBLAS_STATUS_SUCCESS) return false;
    }
    return true;
}

/* Linear projection: Y[M, N] = X[M, K] @ W[N, K]^T (BF16 -> BF16).
 * Dispatch order for NVFP4:
 *   - M <= 16: High-SOL LDG.256 NVFP4 GEMV (M=1..4) / 1-pass HMMA.16816 W4A16 TC GEMM (M=5..16)
 *              (1x weight read, exact W4A16 arithmetic matching AR decode, 0 cuBLAS, CUDA-graph safe)
 *   - M >  16 && K % 128 == 0 && N % 128 == 0 && use_tma_prefill:
 *       Native SM121 2-Term NVFP4 Early-TMA OMMA.SF.16864 Dense Prefill (zero BF16 weight dequant!)
 *   - Fallback: tiled NVFP4 -> BF16 dequant + cuBLAS BF16 Tensor Core GEMM. */
bool linear_forward_bf16(GlimmerEngine* eng,
                         const __nv_bfloat16* X,
                         const GlimmerLinearWeight& W,
                         __nv_bfloat16* Y,
                         uint32_t M,
                         cudaStream_t st,
                         uint32_t pdl_flags = 0u) {
    if (M == 0u || W.rows == 0u || W.cols == 0u) return true;
    if (W.format == GLIMMER_WEIGHT_NVFP4) {
        if (M <= 16u) {
            launch_nvfp4_gemv_bf16(
                X, static_cast<const uint8_t*>(W.data), W.scale,
                W.scale2, W.scale_f32, Y, M, W.rows, W.cols, st, pdl_flags);
            return true;
        }
        if (eng->tma_prefill_ready && eng->opts.use_tma_prefill &&
            (W.cols & 127u) == 0u && (W.rows & 127u) == 0u) {
            if (launch_nvfp4_dense_prefill_2term_bf16(
                    X, static_cast<const uint8_t*>(W.data), W.scale,
                    W.scale2, W.scale_f32, Y,
                    eng->d_nvfp4_act_scratch, eng->d_wsf_T_scratch, eng->d_tma_bm_done,
                    M, W.rows, W.cols, /*discard_x_l2=*/true, /*enable_pdl=*/true, st)) {
                return true;
            }
        }
        return linear_nvfp4_cublas_tiled(eng, X, W, Y, CUDA_R_16BF, sizeof(__nv_bfloat16), M, st);
    }
    if (W.format != GLIMMER_WEIGHT_BF16) return false;
    const __nv_bfloat16* w_ptr = static_cast<const __nv_bfloat16*>(W.data);
    if (M <= 16u) {
        launch_bf16_gemv_bf16(X, w_ptr, Y, M, W.rows, W.cols, st, pdl_flags);
        return true;
    }
    const float alpha = 1.0f;
    const float beta  = 0.0f;
    const cublasStatus_t cst = cublasGemmEx(
        eng->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        (int)W.rows, (int)M, (int)W.cols,
        &alpha,
        w_ptr, CUDA_R_16BF, (int)W.cols,
        X,     CUDA_R_16BF, (int)W.cols,
        &beta,
        Y,     CUDA_R_16BF, (int)W.rows,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    return cst == CUBLAS_STATUS_SUCCESS;
}

/* Linear projection: Y[M, N] = X[M, K] @ W[N, K]^T (BF16 -> FP32, used for exact LM head). */
bool linear_forward_f32(GlimmerEngine* eng,
                        const __nv_bfloat16* X,
                        const GlimmerLinearWeight& W,
                        float* Y,
                        uint32_t M,
                        cudaStream_t st,
                        uint32_t pdl_flags = 0u) {
    if (M == 0u || W.rows == 0u || W.cols == 0u) return true;
    if (W.format == GLIMMER_WEIGHT_NVFP4) {
        if (M <= 16u) {
            launch_nvfp4_gemv_f32(
                X, static_cast<const uint8_t*>(W.data), W.scale,
                W.scale2, W.scale_f32, Y, M, W.rows, W.cols, st, pdl_flags);
            return true;
        }
        return linear_nvfp4_cublas_tiled(eng, X, W, Y, CUDA_R_32F, sizeof(float), M, st);
    }
    if (W.format != GLIMMER_WEIGHT_BF16) return false;
    const __nv_bfloat16* w_ptr = static_cast<const __nv_bfloat16*>(W.data);
    if (M <= 16u) {
        launch_bf16_gemv_f32(X, w_ptr, Y, M, W.rows, W.cols, st, pdl_flags);
        return true;
    }
    const float alpha = 1.0f;
    const float beta  = 0.0f;
    const cublasStatus_t cst = cublasGemmEx(
        eng->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        (int)W.rows, (int)M, (int)W.cols,
        &alpha,
        w_ptr, CUDA_R_16BF, (int)W.cols,
        X,     CUDA_R_16BF, (int)W.cols,
        &beta,
        Y,     CUDA_R_32F,  (int)W.rows,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    return cst == CUBLAS_STATUS_SUCCESS;
}

uint32_t choose_decode_splits(uint32_t max_len, uint32_t B) {
    if (max_len < 256u || B >= 8u) return 1u;
    if (max_len >= 4096u && B == 1u) return 16u;
    if (max_len >= 1024u && B <= 2u) return 8u;
    return 4u;
}

template <typename T>
bool alloc_engine_scratch(GlimmerEngine* eng, T*& ptr, size_t count, bool zero_init = false) {
    ptr = nullptr;
    if (count == 0u) return true;
    const size_t bytes = count * sizeof(T);
    void* raw = nullptr;
    if (cudaMalloc(&raw, bytes) != cudaSuccess || !raw) {
        std::fprintf(stderr, "[glimmer_engine] cudaMalloc(%zu bytes) failed\n", bytes);
        return false;
    }
    if (zero_init && cudaMemset(raw, 0, bytes) != cudaSuccess) {
        (void)cudaFree(raw);
        return false;
    }
    eng->owned_gpu_allocs.push_back(raw);
    eng->gpu_scratch_bytes += bytes;
    ptr = static_cast<T*>(raw);
    return true;
}

void invalidate_decode_graphs(GlimmerEngine* eng) {
    if (!eng) return;
    if (eng->stream) (void)cudaStreamSynchronize(eng->stream);
    for (int mode = 0; mode < 2; ++mode) {
        for (uint32_t b = 0u; b <= GlimmerDecodeGraphCache::MAX_GRAPH_B; ++b) {
            auto& sl = eng->decode_graphs.decode[mode][b];
            if (sl.exec)  { (void)cudaGraphExecDestroy(sl.exec); sl.exec = nullptr; }
            if (sl.graph) { (void)cudaGraphDestroy(sl.graph);    sl.graph = nullptr; }
            sl.failed = false;
        }
    }
    for (uint32_t w = 0u; w <= GlimmerDecodeGraphCache::MAX_GRAPH_B; ++w) {
        auto& sl = eng->decode_graphs.verify_q2[w];
        if (sl.exec)  { (void)cudaGraphExecDestroy(sl.exec); sl.exec = nullptr; }
        if (sl.graph) { (void)cudaGraphDestroy(sl.graph);    sl.graph = nullptr; }
        sl.failed = false;
    }
}

void record_session_tokens(GlimmerEngine* eng, uint32_t sess, uint32_t start_pos,
                           const int32_t* tokens, uint32_t n) {
    if (!eng || !tokens || n == 0u || sess >= eng->suffix_indices.size()) return;
    eng->suffix_indices[sess].append(static_cast<int>(start_pos), tokens, n);
    if (sess < eng->h_session_tokens.size()) {
        auto& hist = eng->h_session_tokens[sess];
        if (start_pos <= hist.size()) {
            hist.resize(start_pos);
            hist.insert(hist.end(), tokens, tokens + n);
        } else {
            hist.clear();
        }
    }
}

GlimmerDFlash2TargetRef build_dflash2_target_ref(const GlimmerEngine* eng) {
    GlimmerDFlash2TargetRef ref{};
    ref.embed_format            = eng->embed_format;
    ref.d_embed_bf16            = eng->d_embed_tokens;
    ref.d_embed_nvfp4_w         = eng->d_embed_nvfp4_w;
    ref.d_embed_nvfp4_s         = eng->d_embed_nvfp4_s;
    ref.embed_nvfp4_s2          = eng->embed_nvfp4_s2;
    ref.lm_head                 = eng->lm_head;
    ref.output_multiplier       = eng->cfg.output_multiplier;
    ref.final_logit_softcapping = eng->cfg.final_logit_softcapping;
    ref.vocab_size              = eng->cfg.vocab_size;
    return ref;
}

void commit_deferred_swa_kv(GlimmerEngine* eng,
                            uint32_t sess,
                            uint32_t start_pos,
                            uint32_t row_offset,
                            uint32_t n_emit,
                            uint32_t swa_layer_stride,
                            cudaStream_t st) {
    if (!eng || eng->num_swa_layers == 0u || eng->cfg.sliding_window == 0u || n_emit == 0u) return;
    if (!eng->d_df2_spec_swa_k || !eng->d_df2_spec_swa_v) return;
    __nv_bfloat16* swa_k = static_cast<__nv_bfloat16*>(eng->swa_k_slab.data());
    __nv_bfloat16* swa_v = static_cast<__nv_bfloat16*>(eng->swa_v_slab.data());
    launch_swa_kv_commit_all_layers(
        eng->d_df2_spec_swa_k, eng->d_df2_spec_swa_v,
        swa_k, swa_v,
        sess, eng->num_swa_layers,
        start_pos, row_offset, n_emit,
        swa_layer_stride,
        eng->cfg.sliding_window,
        eng->cfg.num_key_value_heads, eng->cfg.head_dim, st);
}

/* Execute the 52-layer text trunk on d_tok_in[0..M-1] (or d_tok_override), leaving post-final-layer
 * hidden states in eng->d_x[0..M-1, H]. CUDA-Graph-capture-safe when (!is_prefill || is_verify_graph)
 * && !debug_layers. */
bool forward_trunk(GlimmerEngine* eng,
                   uint32_t M,
                   bool is_prefill,
                   uint32_t sess_prefill,
                   uint32_t start_pos,
                   uint32_t decode_max_pos,
                   bool debug_layers,
                   cudaStream_t st,
                   bool fixed_graph_splits = false,
                   __nv_bfloat16* d_capture_taps = nullptr,
                   uint32_t tap_row_skip = 0u,
                   __nv_bfloat16* d_defer_swa_k = nullptr,
                   __nv_bfloat16* d_defer_swa_v = nullptr,
                   uint32_t defer_swa_layer_stride = 0u,
                   uint32_t verify_batch_B = 0u,
                   const uint32_t* h_verify_slots = nullptr,
                   const uint32_t* h_verify_start_pos = nullptr,
                   bool skip_embed = false,
                   bool is_verify_graph = false,
                   const int32_t* d_tok_override = nullptr) {
    const GlimmerModelConfig& cfg = eng->cfg;
    const uint32_t H      = cfg.hidden_size;
    const uint32_t I      = cfg.intermediate_size;
    const uint32_t Hq     = cfg.num_attention_heads;
    const uint32_t Hkv    = cfg.num_key_value_heads;
    const uint32_t D      = cfg.head_dim;
    const uint32_t V      = cfg.vocab_size;
    const uint32_t Q_dim  = cfg.q_dim();
    const uint32_t KV_dim = cfg.kv_dim();
    const bool is_verify_batch = is_prefill && (verify_batch_B > 0u);
    const uint32_t verify_W    = is_verify_batch ? (M / verify_batch_B) : M;

    /* Enable SM121 PDL chaining on aligned decode & verify-graph steps (zero overhead, overlaps
     * norm/SwiGLU with GEMV/TC-GEMM weight LDGs). */
    const bool pdl_decode_ok = (!is_prefill) && (!is_verify_graph) && (!debug_layers) && (M <= 8u) &&
                               ((H & 63u) == 0u) && ((I & 63u) == 0u) && ((Q_dim & 63u) == 0u);
    const bool pdl_verify_ok = is_verify_graph && (!debug_layers) && (M <= 16u) &&
                               (eng->opts.weight_format == GLIMMER_WEIGHT_NVFP4) &&
                               ((H & 255u) == 0u) && ((I & 255u) == 0u) && ((Q_dim & 255u) == 0u);
    const bool use_decode_pdl = pdl_decode_ok || pdl_verify_ok;

    /* 1. Normed embedding (weightless RMSNorm, eps = rms_norm_eps) */
    const int32_t* d_tok_src = d_tok_override ? d_tok_override : eng->d_tok_in;
    if (!skip_embed) {
        const uint32_t emb_pdl = use_decode_pdl ? 2u : 0u;
        if (eng->embed_format == GLIMMER_WEIGHT_NVFP4) {
            launch_embed_normed_nvfp4(eng->d_embed_nvfp4_w, eng->d_embed_nvfp4_s, eng->embed_nvfp4_s2,
                                      d_tok_src, eng->d_x, M, H, V, cfg.rms_norm_eps, st, emb_pdl);
        } else {
            launch_embed_normed(eng->d_embed_tokens, d_tok_src, eng->d_x,
                                M, H, V, cfg.rms_norm_eps, st, emb_pdl);
        }
    }
    if (debug_layers) {
        debug_print_bf16_stats(st, -1, "embed_normed", eng->d_x, M, H);
    }

    __nv_bfloat16* full_k    = static_cast<__nv_bfloat16*>(eng->full_k_slab.data());
    __nv_bfloat16* full_v    = static_cast<__nv_bfloat16*>(eng->full_v_slab.data());
    uint8_t*       full_k_u8 = static_cast<uint8_t*>(eng->full_k_slab.data());
    uint8_t*       full_v_u8 = static_cast<uint8_t*>(eng->full_v_slab.data());
    __nv_bfloat16* swa_k     = static_cast<__nv_bfloat16*>(eng->swa_k_slab.data());
    __nv_bfloat16* swa_v     = static_cast<__nv_bfloat16*>(eng->swa_v_slab.data());

    const int32_t* pt_prefill = eng->d_page_tables + (size_t)sess_prefill * eng->max_pages_per_seq;
    uint32_t full_splits = 1u;
    uint32_t swa_splits  = 1u;
    if (is_verify_graph && D == 128u) {
        /* Fixed Split-KV grid for B=1 W<=16 verify graph: saturates all 48 SMs on GB10 at any ctx len. */
        full_splits = (M >= 8u) ? 2u : 4u;
        swa_splits  = (M >= 8u) ? 2u : 4u;
    } else if (!is_prefill && D == 128u) {
        if (fixed_graph_splits) {
            /* Fixed Split-KV grid dimensions so captured decode graphs work at any ctx len (0..1M)
             * with lazy_graph_captures == 0! */
            full_splits = (M == 1u) ? 8u : ((M <= 2u) ? 4u : 1u);
            swa_splits  = (M == 1u) ? 4u : ((M <= 2u) ? 2u : 1u);
        } else {
            full_splits = choose_decode_splits(decode_max_pos + 1u, M);
            swa_splits  = choose_decode_splits(std::min(decode_max_pos + 1u, cfg.sliding_window), M);
        }
    }

    const bool kv_nvfp4 = eng->opts.kv_nvfp4 && (D == 128u);
    bool prev_signaled_pdl = use_decode_pdl && !skip_embed;

    /* 2. Transformer layers */
    for (uint32_t l = 0u; l < cfg.num_hidden_layers; ++l) {
        const GlimmerLayerWeights& lw = eng->layers[l];

        /* 2a. Pre-attention CenteredRMSNorm (1 + w, rms_norm_eps) */
        const uint32_t pre_attn_pdl = use_decode_pdl ? (prev_signaled_pdl ? 3u : 2u) : 0u;
        launch_rmsnorm_bf16(eng->d_x, lw.input_layernorm, eng->d_x_norm,
                            M, H, cfg.rms_norm_eps, /*centered_weight=*/true, st,
                            pre_attn_pdl);

        /* 2b. Stacked Q, K, V, Gate projection */
        if (!linear_forward_bf16(eng, eng->d_x_norm, lw.qkvg_proj, eng->d_qkvg, M, st,
                                 use_decode_pdl ? 1u : 0u)) {
            return false;
        }

        /* 2c. Fused split + weightless QK-Norm (Q *= qk_scale_factor) + RoPE/NoPE */
        const uint32_t* split_pos_dev = is_verify_graph
            ? eng->d_verify_pos
            : ((is_prefill && !is_verify_batch) ? nullptr : eng->d_pos_in);
        launch_split_qkvg_qknorm_rope(
            eng->d_qkvg, eng->d_q, eng->d_k, eng->d_v, eng->d_g,
            split_pos_dev,
            (is_verify_batch || is_verify_graph) ? 0u : start_pos,
            lw.d_inv_freq_f64,
            M, Hq, Hkv, D,
            cfg.rms_norm_eps, cfg.qk_scale_factor, st);

        /* 2d. KV Cache Write + Attention + Fused * sigmoid(Gate) */
        if (lw.layer_type == GLIMMER_LAYER_FULL_ATTN) {
            if (is_verify_graph) {
                if (kv_nvfp4) {
                    launch_full_kv_write_decode_nvfp4(
                        eng->d_k, eng->d_v, full_k_u8, full_v_u8,
                        eng->d_page_tables, eng->d_verify_slots, eng->d_verify_pos,
                        lw.kind_layer_idx, eng->num_full_layers,
                        M, eng->max_pages_per_seq, GLIMMER_KV_PAGE_TOKENS, Hkv, D, st);
                    launch_attn_decode_full_nvfp4(
                        eng->d_q, eng->d_g, full_k_u8, full_v_u8,
                        eng->d_page_tables, eng->d_verify_slots, eng->d_verify_pos, eng->d_attn_out,
                        eng->d_split_o, eng->d_split_m, eng->d_split_l, full_splits,
                        lw.kind_layer_idx, eng->num_full_layers,
                        M, eng->max_pages_per_seq, GLIMMER_KV_PAGE_TOKENS, Hq, Hkv, D, st);
                } else {
                    launch_full_kv_write_decode(
                        eng->d_k, eng->d_v, full_k, full_v,
                        eng->d_page_tables, eng->d_verify_slots, eng->d_verify_pos,
                        lw.kind_layer_idx, eng->num_full_layers,
                        M, eng->max_pages_per_seq, GLIMMER_KV_PAGE_TOKENS, Hkv, D, st);
                    launch_attn_decode_full(
                        eng->d_q, eng->d_g, full_k, full_v,
                        eng->d_page_tables, eng->d_verify_slots, eng->d_verify_pos, eng->d_attn_out,
                        eng->d_split_o, eng->d_split_m, eng->d_split_l, full_splits,
                        lw.kind_layer_idx, eng->num_full_layers,
                        M, eng->max_pages_per_seq, GLIMMER_KV_PAGE_TOKENS, Hq, Hkv, D, st);
                }
            } else if (is_verify_batch) {
                for (uint32_t b = 0u; b < verify_batch_B; ++b) {
                    const uint32_t s_b   = h_verify_slots[b];
                    const uint32_t pos_b = h_verify_start_pos[b];
                    const int32_t* pt_b  = eng->d_page_tables + (size_t)s_b * eng->max_pages_per_seq;
                    const size_t   r0    = (size_t)b * verify_W;
                    const __nv_bfloat16* q_b = eng->d_q + r0 * Q_dim;
                    const __nv_bfloat16* k_b = eng->d_k + r0 * KV_dim;
                    const __nv_bfloat16* v_b = eng->d_v + r0 * KV_dim;
                    const __nv_bfloat16* g_b = eng->d_g + r0 * Q_dim;
                    __nv_bfloat16*       o_b = eng->d_attn_out + r0 * Q_dim;
                    if (kv_nvfp4) {
                        launch_full_kv_write_prefill_nvfp4(
                            k_b, v_b, full_k_u8, full_v_u8, pt_b,
                            lw.kind_layer_idx, eng->num_full_layers,
                            pos_b, verify_W, GLIMMER_KV_PAGE_TOKENS, Hkv, D, st);
                        launch_attn_prefill_full_nvfp4(
                            q_b, g_b, full_k_u8, full_v_u8, pt_b, o_b,
                            lw.kind_layer_idx, eng->num_full_layers,
                            pos_b, verify_W, GLIMMER_KV_PAGE_TOKENS, Hq, Hkv, D, st);
                    } else {
                        launch_full_kv_write_prefill(
                            k_b, v_b, full_k, full_v, pt_b,
                            lw.kind_layer_idx, eng->num_full_layers,
                            pos_b, verify_W, GLIMMER_KV_PAGE_TOKENS, Hkv, D, st);
                        launch_attn_prefill_full(
                            q_b, g_b, full_k, full_v, pt_b, o_b,
                            lw.kind_layer_idx, eng->num_full_layers,
                            pos_b, verify_W, GLIMMER_KV_PAGE_TOKENS, Hq, Hkv, D, st);
                    }
                }
            } else if (is_prefill) {
                if (kv_nvfp4) {
                    launch_full_kv_write_prefill_nvfp4(
                        eng->d_k, eng->d_v, full_k_u8, full_v_u8, pt_prefill,
                        lw.kind_layer_idx, eng->num_full_layers,
                        start_pos, M, GLIMMER_KV_PAGE_TOKENS, Hkv, D, st);
                    launch_attn_prefill_full_nvfp4(
                        eng->d_q, eng->d_g, full_k_u8, full_v_u8, pt_prefill, eng->d_attn_out,
                        lw.kind_layer_idx, eng->num_full_layers,
                        start_pos, M, GLIMMER_KV_PAGE_TOKENS, Hq, Hkv, D, st);
                } else {
                    launch_full_kv_write_prefill(
                        eng->d_k, eng->d_v, full_k, full_v, pt_prefill,
                        lw.kind_layer_idx, eng->num_full_layers,
                        start_pos, M, GLIMMER_KV_PAGE_TOKENS, Hkv, D, st);
                    launch_attn_prefill_full(
                        eng->d_q, eng->d_g, full_k, full_v, pt_prefill, eng->d_attn_out,
                        lw.kind_layer_idx, eng->num_full_layers,
                        start_pos, M, GLIMMER_KV_PAGE_TOKENS, Hq, Hkv, D, st);
                }
            } else {
                if (kv_nvfp4) {
                    launch_full_kv_write_decode_nvfp4(
                        eng->d_k, eng->d_v, full_k_u8, full_v_u8,
                        eng->d_page_tables, eng->d_slot_in, eng->d_pos_in,
                        lw.kind_layer_idx, eng->num_full_layers,
                        M, eng->max_pages_per_seq, GLIMMER_KV_PAGE_TOKENS, Hkv, D, st);
                    launch_attn_decode_full_nvfp4(
                        eng->d_q, eng->d_g, full_k_u8, full_v_u8,
                        eng->d_page_tables, eng->d_slot_in, eng->d_pos_in, eng->d_attn_out,
                        eng->d_split_o, eng->d_split_m, eng->d_split_l, full_splits,
                        lw.kind_layer_idx, eng->num_full_layers,
                        M, eng->max_pages_per_seq, GLIMMER_KV_PAGE_TOKENS, Hq, Hkv, D, st);
                } else {
                    launch_full_kv_write_decode(
                        eng->d_k, eng->d_v, full_k, full_v,
                        eng->d_page_tables, eng->d_slot_in, eng->d_pos_in,
                        lw.kind_layer_idx, eng->num_full_layers,
                        M, eng->max_pages_per_seq, GLIMMER_KV_PAGE_TOKENS, Hkv, D, st);
                    launch_attn_decode_full(
                        eng->d_q, eng->d_g, full_k, full_v,
                        eng->d_page_tables, eng->d_slot_in, eng->d_pos_in, eng->d_attn_out,
                        eng->d_split_o, eng->d_split_m, eng->d_split_l, full_splits,
                        lw.kind_layer_idx, eng->num_full_layers,
                        M, eng->max_pages_per_seq, GLIMMER_KV_PAGE_TOKENS, Hq, Hkv, D, st);
                }
            }
        } else {
            if (is_verify_graph) {
                launch_attn_verify_swa_device(
                    eng->d_q, eng->d_g, eng->d_k, eng->d_v, swa_k, swa_v,
                    eng->d_verify_pos0, eng->d_attn_out,
                    eng->d_split_o, eng->d_split_m, eng->d_split_l, swa_splits,
                    /*sess=*/0u, lw.kind_layer_idx, eng->num_swa_layers,
                    M, cfg.sliding_window, Hq, Hkv, D, st);
                if (d_defer_swa_k && d_defer_swa_v) {
                    const size_t copy_bytes = (size_t)M * KV_dim * sizeof(__nv_bfloat16);
                    if (cudaMemcpyAsync(d_defer_swa_k + (size_t)lw.kind_layer_idx * defer_swa_layer_stride,
                                        eng->d_k, copy_bytes, cudaMemcpyDeviceToDevice, st) != cudaSuccess ||
                        cudaMemcpyAsync(d_defer_swa_v + (size_t)lw.kind_layer_idx * defer_swa_layer_stride,
                                        eng->d_v, copy_bytes, cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
                        return false;
                    }
                }
            } else if (is_verify_batch) {
                for (uint32_t b = 0u; b < verify_batch_B; ++b) {
                    const uint32_t s_b   = h_verify_slots[b];
                    const uint32_t pos_b = h_verify_start_pos[b];
                    const size_t   r0    = (size_t)b * verify_W;
                    launch_attn_prefill_swa(
                        eng->d_q + r0 * Q_dim, eng->d_g + r0 * Q_dim,
                        eng->d_k + r0 * KV_dim, eng->d_v + r0 * KV_dim,
                        swa_k, swa_v, eng->d_attn_out + r0 * Q_dim,
                        s_b, lw.kind_layer_idx, eng->num_swa_layers,
                        pos_b, verify_W, cfg.sliding_window, Hq, Hkv, D, st);
                }
                if (d_defer_swa_k && d_defer_swa_v) {
                    const size_t copy_bytes = (size_t)M * KV_dim * sizeof(__nv_bfloat16);
                    if (cudaMemcpyAsync(d_defer_swa_k + (size_t)lw.kind_layer_idx * defer_swa_layer_stride,
                                        eng->d_k, copy_bytes, cudaMemcpyDeviceToDevice, st) != cudaSuccess ||
                        cudaMemcpyAsync(d_defer_swa_v + (size_t)lw.kind_layer_idx * defer_swa_layer_stride,
                                        eng->d_v, copy_bytes, cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
                        return false;
                    }
                }
            } else if (is_prefill) {
                /* Run SWA prefill BEFORE overwriting ring so any chunk T > W is 100% exact! */
                launch_attn_prefill_swa(
                    eng->d_q, eng->d_g, eng->d_k, eng->d_v, swa_k, swa_v, eng->d_attn_out,
                    sess_prefill, lw.kind_layer_idx, eng->num_swa_layers,
                    start_pos, M, cfg.sliding_window, Hq, Hkv, D, st);
                if (d_defer_swa_k && d_defer_swa_v) {
                    const size_t copy_bytes = (size_t)M * KV_dim * sizeof(__nv_bfloat16);
                    if (cudaMemcpyAsync(d_defer_swa_k + (size_t)lw.kind_layer_idx * defer_swa_layer_stride,
                                        eng->d_k, copy_bytes, cudaMemcpyDeviceToDevice, st) != cudaSuccess ||
                        cudaMemcpyAsync(d_defer_swa_v + (size_t)lw.kind_layer_idx * defer_swa_layer_stride,
                                        eng->d_v, copy_bytes, cudaMemcpyDeviceToDevice, st) != cudaSuccess) {
                        return false;
                    }
                } else {
                    launch_swa_kv_write_prefill(
                        eng->d_k, eng->d_v, swa_k, swa_v,
                        sess_prefill, lw.kind_layer_idx, eng->num_swa_layers,
                        start_pos, M, cfg.sliding_window, Hkv, D, st);
                }
            } else {
                launch_swa_kv_write_decode(
                    eng->d_k, eng->d_v, swa_k, swa_v,
                    eng->d_slot_in, eng->d_pos_in,
                    lw.kind_layer_idx, eng->num_swa_layers,
                    M, cfg.sliding_window, Hkv, D, st);
                launch_attn_decode_swa(
                    eng->d_q, eng->d_g, swa_k, swa_v,
                    eng->d_slot_in, eng->d_pos_in, eng->d_attn_out,
                    eng->d_split_o, eng->d_split_m, eng->d_split_l, swa_splits,
                    lw.kind_layer_idx, eng->num_swa_layers,
                    M, cfg.sliding_window, Hq, Hkv, D, st);
            }
        }

        /* 2e. Output projection + Post-Attention CenteredRMSNorm (1+w, 1e-8) + Residual Add */
        if (!linear_forward_bf16(eng, eng->d_attn_out, lw.o_proj, eng->d_sub_out, M, st,
                                 use_decode_pdl ? 2u : 0u)) {
            return false;
        }
        launch_centered_rmsnorm_residual_add_bf16(
            eng->d_x, eng->d_sub_out, lw.post_attention_layernorm,
            M, H, cfg.post_norm_eps, st, use_decode_pdl ? 3u : 0u);

        if (debug_layers) {
            debug_print_bf16_stats(st, (int)l,
                (lw.layer_type == GLIMMER_LAYER_FULL_ATTN) ? "after_full_attn" : "after_swa_attn",
                eng->d_x, M, H);
        }

        /* 2f. Pre-FFN CenteredRMSNorm (1 + w, rms_norm_eps) */
        launch_rmsnorm_bf16(eng->d_x, lw.pre_feedforward_layernorm, eng->d_x_norm,
                            M, H, cfg.rms_norm_eps, /*centered_weight=*/true, st,
                            use_decode_pdl ? 3u : 0u);

        /* 2g. Stacked Gate+Up projection + SwiGLU + Down projection */
        if (!linear_forward_bf16(eng, eng->d_x_norm, lw.gate_up_proj, eng->d_mlp_gate_up, M, st,
                                 use_decode_pdl ? 3u : 0u)) {
            return false;
        }
        launch_swiglu_split_bf16(eng->d_mlp_gate_up, eng->d_mlp_act, M, I, st,
                                 use_decode_pdl ? 3u : 0u);
        if (!linear_forward_bf16(eng, eng->d_mlp_act, lw.down_proj, eng->d_sub_out, M, st,
                                 use_decode_pdl ? 3u : 0u)) {
            return false;
        }

        /* 2h. Post-FFN CenteredRMSNorm (1 + w, post_norm_eps) + Residual Add */
        const bool has_tap = (d_capture_taps != nullptr &&
                              l < GlimmerEngine::kDf2MaxTargetLayers &&
                              eng->df2_layer_to_tap[l] >= 0 &&
                              M > tap_row_skip);
        const bool signal_next_pdl = use_decode_pdl && (l + 1u < cfg.num_hidden_layers) && !has_tap;
        const uint32_t post_ffn_pdl = use_decode_pdl ? (signal_next_pdl ? 3u : 1u) : 0u;
        launch_centered_rmsnorm_residual_add_bf16(
            eng->d_x, eng->d_sub_out, lw.post_feedforward_layernorm,
            M, H, cfg.post_norm_eps, st, post_ffn_pdl);
        prev_signaled_pdl = signal_next_pdl;

        if (has_tap) {
            const int32_t tap_slot = eng->df2_layer_to_tap[l];
            GlimmerDFlash2Model::capture_target_layer_tap(
                eng->d_x + (size_t)tap_row_skip * H,
                d_capture_taps,
                M - tap_row_skip,
                H,
                eng->dflash2->config().num_taps(),
                (uint32_t)tap_slot,
                st);
        }

        if (debug_layers) {
            debug_print_bf16_stats(st, (int)l, "after_mlp", eng->d_x, M, H);
        }
    }

    return true;
}

/* Compute final StandardRMSNorm (w, NOT 1+w) + LM head + output_multiplier + softcap
 * for M contiguous hidden vectors src_x[M, H] -> dst_logits[M, V]. */
bool compute_logits_from_hidden(GlimmerEngine* eng,
                                const __nv_bfloat16* src_x,
                                float* dst_logits,
                                uint32_t M,
                                bool debug_final,
                                cudaStream_t st) {
    const GlimmerModelConfig& cfg = eng->cfg;

    launch_rmsnorm_bf16(src_x, eng->d_final_norm, eng->d_x_norm,
                        M, cfg.hidden_size, cfg.rms_norm_eps, /*centered_weight=*/false, st);
    if (debug_final) {
        debug_print_bf16_stats(st, (int)cfg.num_hidden_layers, "final_norm",
                               eng->d_x_norm, M, cfg.hidden_size);
    }
    if (!linear_forward_f32(eng, eng->d_x_norm, eng->lm_head, dst_logits, M, st)) {
        return false;
    }
    launch_logit_scale_softcap(dst_logits, M, cfg.vocab_size,
                               cfg.output_multiplier, cfg.final_logit_softcapping, st);
    return true;
}

bool run_lm_head_q2_greedy(GlimmerEngine* eng, uint32_t B, cudaStream_t st) {
    const GlimmerModelConfig& cfg = eng->cfg;
    if (eng->lm_head.format == GLIMMER_WEIGHT_BF16) {
        return launch_lm_head_q2_greedy_bf16(
            eng->d_q2_codes, eng->d_q2_meta,
            static_cast<const __nv_bfloat16*>(eng->lm_head.data),
            eng->d_x_norm, B, cfg.vocab_size, cfg.hidden_size,
            eng->d_q2_ws, eng->q2_ws_bytes,
            eng->q2_max_T, GlimmerEngine::kQ2MaxCandidates,
            cfg.output_multiplier, cfg.final_logit_softcapping,
            eng->d_sample_out, eng->d_q2_fallback_flags, st);
    }
    return launch_lm_head_q2_greedy_nvfp4(
        eng->d_q2_codes, eng->d_q2_meta,
        static_cast<const uint8_t*>(eng->lm_head.data),
        eng->lm_head.scale, eng->lm_head.scale2, eng->lm_head.scale_f32,
        eng->d_x_norm, B, cfg.vocab_size, cfg.hidden_size,
        eng->d_q2_ws, eng->q2_ws_bytes,
        eng->q2_max_T, GlimmerEngine::kQ2MaxCandidates,
        cfg.output_multiplier, cfg.final_logit_softcapping,
        eng->d_sample_out, eng->d_q2_fallback_flags, st);
}

/* Exact 2-Stage Q2 Greedy DFlash-2 Verification across B sessions x W=(K_eff+1) rows:
 *   - Eliminates full BF16 dequant + [M, V] FP32 logit traffic during greedy verification.
 *   - Checks fallback_flags[row] lazily along each session's acceptance prefix and re-runs
 *     exact M=1 linear_forward_f32 + softcap + argmax whenever fallback_flags != 0 so
 *     greedy verification remains 100% bit-exact (0.0000 NLL loss). */
bool verify_greedy_q2_dflash2(GlimmerEngine* eng,
                              uint32_t B,
                              uint32_t K_eff,
                              const int32_t* h_drafts_packed,
                              const uint32_t* slot_ids,
                              const uint8_t* ignore_eos_mask,
                              bool single_ignore_eos,
                              GlimmerDFlash2VerifyResult* h_results,
                              bool skip_lm_head_run = false) {
    const uint32_t W = K_eff + 1u;
    const uint32_t M = B * W;
    const GlimmerModelConfig& cfg = eng->cfg;
    const size_t H = cfg.hidden_size;
    const size_t V = cfg.vocab_size;

    if (!skip_lm_head_run) {
        launch_rmsnorm_bf16(eng->d_x, eng->d_final_norm, eng->d_x_norm,
                            M, (uint32_t)H, cfg.rms_norm_eps, /*centered_weight=*/false, eng->stream);
        if (!run_lm_head_q2_greedy(eng, M, eng->stream)) {
            return false;
        }
    }

    int32_t h_argmax[32]{};
    if (M > 32u || eng->h_q2_fallback_flags.size() < M) return false;
    if (cudaMemcpyAsync(h_argmax, eng->d_sample_out, (size_t)M * sizeof(int32_t),
                        cudaMemcpyDeviceToHost, eng->stream) != cudaSuccess ||
        cudaMemcpyAsync(eng->h_q2_fallback_flags.data(), eng->d_q2_fallback_flags,
                        (size_t)M * sizeof(uint32_t),
                        cudaMemcpyDeviceToHost, eng->stream) != cudaSuccess ||
        cudaStreamSynchronize(eng->stream) != cudaSuccess) {
        return false;
    }

    auto exact_argmax_row = [&](uint32_t row, uint32_t slot, int32_t& out_tok) -> bool {
        eng->q2_fallback_count.fetch_add(1ull, std::memory_order_relaxed);
        if (!linear_forward_f32(eng, eng->d_x_norm + (size_t)row * H, eng->lm_head,
                                eng->d_logits_tmp, 1u, eng->stream)) {
            return false;
        }
        launch_logit_scale_softcap(eng->d_logits_tmp, 1u, (uint32_t)V,
                                   cfg.output_multiplier, cfg.final_logit_softcapping, eng->stream);
        const GlimmerSamplingParams greedy{};
        if (cudaMemcpyAsync(eng->d_sample_params, &greedy, sizeof(GlimmerSamplingParams),
                            cudaMemcpyHostToDevice, eng->stream) != cudaSuccess ||
            cudaMemcpyAsync(eng->d_slot_in, &slot, sizeof(uint32_t),
                            cudaMemcpyHostToDevice, eng->stream) != cudaSuccess) {
            return false;
        }
        launch_sample_tokens(eng->d_logits_tmp, 1u, (uint32_t)V,
                             eng->d_sample_params, eng->d_sample_out,
                             /*d_seen_masks=*/nullptr, eng->d_slot_in, eng->mask_words, eng->stream);
        if (cudaMemcpyAsync(&out_tok, eng->d_sample_out, sizeof(int32_t),
                            cudaMemcpyDeviceToHost, eng->stream) != cudaSuccess ||
            cudaStreamSynchronize(eng->stream) != cudaSuccess) {
            return false;
        }
        return true;
    };

    for (uint32_t b = 0u; b < B; ++b) {
        const bool ign = ignore_eos_mask ? (ignore_eos_mask[b] != 0u) : single_ignore_eos;
        auto is_eos = [&](int32_t tok) -> bool {
            if (ign) return false;
            for (int32_t eid : cfg.eos_token_ids) {
                if (eid == tok) return true;
            }
            return false;
        };

        GlimmerDFlash2VerifyResult res{};
        uint32_t n_acc = 0u;
        int32_t  bonus = 0;
        const uint32_t slot = slot_ids ? slot_ids[b] : 0u;

        for (uint32_t s = 0u; s <= K_eff; ++s) {
            const uint32_t row = b * W + s;
            int32_t tok_s = h_argmax[row];
            if (eng->h_q2_fallback_flags[row] != 0u) {
                if (!exact_argmax_row(row, slot, tok_s)) return false;
            }
            if (s < K_eff) {
                const int32_t dtok = h_drafts_packed[(size_t)b * K_eff + s];
                if (tok_s != dtok || is_eos(dtok)) {
                    bonus = tok_s;
                    break;
                }
                res.emitted_tokens[n_acc] = dtok;
                ++n_acc;
            } else {
                bonus = tok_s;
            }
        }
        res.n_accepted            = n_acc;
        res.bonus_token           = bonus;
        res.emitted_tokens[n_acc] = bonus;
        res.hit_eos               = is_eos(bonus) ? 1u : 0u;
        h_results[b]              = res;
    }
    return true;
}

/* Enqueue one complete CUDA-Graph-capture-safe decode step for B active slots on stream st. */
bool enqueue_decode_step(GlimmerEngine* eng, uint32_t B, bool use_q2, cudaStream_t st) {
    const GlimmerModelConfig& cfg = eng->cfg;
    __nv_bfloat16* d_taps = (eng->dflash2_loaded() && B <= eng->df2_max_tap_rows) ? eng->d_df2_taps : nullptr;
    if (!forward_trunk(eng, B, /*is_prefill=*/false, 0u, 0u, 0u, /*debug_layers=*/false,
                       st, /*fixed_graph_splits=*/true, d_taps)) {
        return false;
    }
    launch_rmsnorm_bf16(eng->d_x, eng->d_final_norm, eng->d_x_norm,
                        B, cfg.hidden_size, cfg.rms_norm_eps, /*centered_weight=*/false, st);
    if (use_q2) {
        return run_lm_head_q2_greedy(eng, B, st);
    }
    if (!linear_forward_f32(eng, eng->d_x_norm, eng->lm_head, eng->d_logits_tmp, B, st)) {
        return false;
    }
    launch_logit_scale_softcap(eng->d_logits_tmp, B, cfg.vocab_size,
                               cfg.output_multiplier, cfg.final_logit_softcapping, st);
    launch_scatter_slot_logits(eng->d_logits_tmp, eng->d_logits, eng->d_slot_in,
                               B, cfg.vocab_size, st);
    launch_sample_tokens(eng->d_logits_tmp, B, cfg.vocab_size,
                         eng->d_sample_params, eng->d_sample_out,
                         eng->d_seen_masks, eng->d_slot_in, eng->mask_words, st);
    return true;
}

bool ensure_decode_graph_stream(GlimmerEngine* eng) {
    if (eng->decode_graphs.capture_stream) return true;
    return cudaStreamCreateWithFlags(&eng->decode_graphs.capture_stream,
                                     cudaStreamNonBlocking) == cudaSuccess;
}

bool ensure_decode_graph(GlimmerEngine* eng, uint32_t B, bool use_q2) {
    if (!eng || !eng->opts.use_cuda_graph || B == 0u || B > GlimmerDecodeGraphCache::MAX_GRAPH_B) {
        return false;
    }
    const int mode = use_q2 ? 1 : 0;
    GlimmerDecodeGraphSlot& slot = eng->decode_graphs.decode[mode][B];
    if (slot.exec)   return true;
    if (slot.failed) return false;

    if (!ensure_decode_graph_stream(eng)) {
        slot.failed = true;
        return false;
    }

    cudaStream_t cap_st = eng->decode_graphs.capture_stream;
    if (eng->cublas) {
        (void)cublasSetStream(eng->cublas, cap_st);
    }
    if (cudaStreamBeginCapture(cap_st, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        if (eng->cublas) (void)cublasSetStream(eng->cublas, eng->stream);
        cudaGetLastError();
        slot.failed = true;
        return false;
    }

    const bool enq_ok = enqueue_decode_step(eng, B, use_q2, cap_st);
    const cudaError_t ce = cudaStreamEndCapture(cap_st, &slot.graph);
    if (eng->cublas) {
        (void)cublasSetStream(eng->cublas, eng->stream);
    }
    if (!enq_ok || ce != cudaSuccess || !slot.graph) {
        if (slot.graph) { (void)cudaGraphDestroy(slot.graph); slot.graph = nullptr; }
        cudaGetLastError();
        slot.failed = true;
        std::fprintf(stderr,
                     "[glimmer_engine] Decode CUDA Graph capture failed for B=%u (%s); using eager fallback\n",
                     B, use_q2 ? "q2_greedy" : "full_lm_head");
        return false;
    }

    const cudaError_t ie = cudaGraphInstantiate(&slot.exec, slot.graph, 0);
    if (ie != cudaSuccess || !slot.exec) {
        (void)cudaGraphDestroy(slot.graph);
        slot.graph  = nullptr;
        slot.exec   = nullptr;
        cudaGetLastError();
        slot.failed = true;
        std::fprintf(stderr,
                     "[glimmer_engine] Decode CUDA Graph instantiate failed for B=%u (%s); using eager fallback\n",
                     B, use_q2 ? "q2_greedy" : "full_lm_head");
        return false;
    }

    if (eng->stream) {
        (void)cudaGraphUpload(slot.exec, eng->stream);
    }
    if (!eng->decode_graphs.in_warmup) {
        eng->lazy_graph_captures.fetch_add(1ull, std::memory_order_relaxed);
    }
    return true;
}

/* Enqueue one complete device-parameterized CUDA-Graph-capture-safe B=1 greedy Q2 target verify
 * step for W tokens (d_verify_toks[0..W-1] at *d_verify_pos0 + [0..W-1]) on stream st. */
bool enqueue_verify_step_slot0_q2(GlimmerEngine* eng, uint32_t W, cudaStream_t st) {
    const GlimmerModelConfig& cfg = eng->cfg;
    const uint32_t swa_layer_stride = eng->df2_max_verify_rows * cfg.kv_dim();
    __nv_bfloat16* d_taps = (eng->dflash2_loaded() && W <= eng->df2_max_tap_rows) ? eng->d_df2_taps : nullptr;

    launch_fill_verify_positions(eng->d_verify_pos0, eng->d_verify_pos, W, st);
    if (!forward_trunk(eng, W, /*is_prefill=*/false, /*sess_prefill=*/0u, 0u, 0u,
                       /*debug_layers=*/false, st, /*fixed_graph_splits=*/true,
                       d_taps, /*tap_row_skip=*/0u,
                       eng->d_df2_spec_swa_k, eng->d_df2_spec_swa_v, swa_layer_stride,
                       /*verify_batch_B=*/0u, nullptr, nullptr,
                       /*skip_embed=*/false, /*is_verify_graph=*/true,
                       eng->d_verify_toks)) {
        return false;
    }
    launch_rmsnorm_bf16(eng->d_x, eng->d_final_norm, eng->d_x_norm,
                        W, cfg.hidden_size, cfg.rms_norm_eps, /*centered_weight=*/false, st);
    return run_lm_head_q2_greedy(eng, W, st);
}

bool ensure_verify_graph(GlimmerEngine* eng, uint32_t W) {
    if (!eng || !eng->opts.use_cuda_graph || !eng->q2_ready ||
        W < 2u || W > GlimmerDecodeGraphCache::MAX_GRAPH_B ||
        W > eng->q2_max_T || W > eng->max_M ||
        !eng->d_verify_pos0 || !eng->d_verify_toks || !eng->d_verify_slots || !eng->d_verify_pos) {
        return false;
    }
    if (eng->num_swa_layers > 0u && (!eng->d_df2_spec_swa_k || !eng->d_df2_spec_swa_v || W > eng->df2_max_verify_rows)) {
        return false;
    }
    GlimmerDecodeGraphSlot& slot = eng->decode_graphs.verify_q2[W];
    if (slot.exec)   return true;
    if (slot.failed) return false;

    if (!ensure_decode_graph_stream(eng)) {
        slot.failed = true;
        return false;
    }

    cudaStream_t cap_st = eng->decode_graphs.capture_stream;
    if (eng->cublas) {
        (void)cublasSetStream(eng->cublas, cap_st);
    }
    if (cudaStreamBeginCapture(cap_st, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        if (eng->cublas) (void)cublasSetStream(eng->cublas, eng->stream);
        cudaGetLastError();
        slot.failed = true;
        return false;
    }

    const bool enq_ok = enqueue_verify_step_slot0_q2(eng, W, cap_st);
    const cudaError_t ce = cudaStreamEndCapture(cap_st, &slot.graph);
    if (eng->cublas) {
        (void)cublasSetStream(eng->cublas, eng->stream);
    }
    if (!enq_ok || ce != cudaSuccess || !slot.graph) {
        if (slot.graph) { (void)cudaGraphDestroy(slot.graph); slot.graph = nullptr; }
        cudaGetLastError();
        slot.failed = true;
        std::fprintf(stderr,
                     "[glimmer_engine] Verify CUDA Graph capture failed for W=%u; using eager fallback\n",
                     W);
        return false;
    }

    const cudaError_t ie = cudaGraphInstantiate(&slot.exec, slot.graph, 0);
    if (ie != cudaSuccess || !slot.exec) {
        (void)cudaGraphDestroy(slot.graph);
        slot.graph  = nullptr;
        slot.exec   = nullptr;
        cudaGetLastError();
        slot.failed = true;
        std::fprintf(stderr,
                     "[glimmer_engine] Verify CUDA Graph instantiate failed for W=%u; using eager fallback\n",
                     W);
        return false;
    }

    if (eng->stream) {
        (void)cudaGraphUpload(slot.exec, eng->stream);
    }
    if (!eng->decode_graphs.in_warmup) {
        eng->lazy_graph_captures.fetch_add(1ull, std::memory_order_relaxed);
    }
    return true;
}

uint32_t default_verify_graph_w(const GlimmerEngine* eng) {
    if (!eng || !eng->dflash2_loaded() || eng->df2_draft_len == 0u) return 0u;
    const uint32_t w = std::min({
        eng->df2_draft_len + 1u,
        eng->df2_max_verify_rows,
        eng->q2_max_T,
        eng->max_M,
        GlimmerDecodeGraphCache::MAX_GRAPH_B});
    return (w >= 2u) ? w : 0u;
}

} /* anonymous namespace */

bool glimmer_engine_warmup_serving_graphs(GlimmerEngine* eng, double* out_warmup_ms) {
    if (out_warmup_ms) *out_warmup_ms = 0.0;
    if (!eng) return false;

    const auto t0 = std::chrono::steady_clock::now();

    /* Configure 100 KiB SMEM carveout on k_nvfp4_gemm_tc_m16 once (outside graph capture)
     * so M=9..16 verify GEMMs achieve 4-5 CTAs/SM occupancy on SM121. */
    configure_nvfp4_tc_m16_carveout();

    /* Warm native SM121 2-term NVFP4 Early-TMA prefill kernel SMEM opt-in & TMA runtime on
     * pure scratch tensors (never touches session KV state) so first live prefill pays 0 setup. */
    if (eng->tma_prefill_ready && eng->opts.use_tma_prefill && eng->max_M >= 16u &&
        !eng->layers.empty() && eng->d_x_norm && eng->d_qkvg) {
        const GlimmerLayerWeights& l0 = eng->layers[0];
        if (l0.qkvg_proj.format == GLIMMER_WEIGHT_NVFP4 &&
            (l0.qkvg_proj.cols & 127u) == 0u && (l0.qkvg_proj.rows & 127u) == 0u) {
            (void)cudaMemsetAsync(eng->d_x_norm, 0,
                                  (size_t)16u * eng->cfg.hidden_size * sizeof(__nv_bfloat16),
                                  eng->stream);
            (void)launch_nvfp4_dense_prefill_2term_bf16(
                eng->d_x_norm, static_cast<const uint8_t*>(l0.qkvg_proj.data), l0.qkvg_proj.scale,
                l0.qkvg_proj.scale2, l0.qkvg_proj.scale_f32, eng->d_qkvg,
                eng->d_nvfp4_act_scratch, eng->d_wsf_T_scratch, eng->d_tma_bm_done,
                16u, l0.qkvg_proj.rows, l0.qkvg_proj.cols, /*discard_x_l2=*/true, /*enable_pdl=*/true,
                eng->stream);
        }
    }

    bool ok = true;
    if (eng->opts.use_cuda_graph) {
        if (!ensure_decode_graph_stream(eng)) return false;

        /* Ensure dummy warmup KV page(s) are physically backed before graph capture/upload. */
        if (eng->num_full_layers > 0u && eng->kv_pool_pages > 0u) {
            if (!eng->ensure_full_pages_mapped(1u, eng->stream)) return false;
        }
        if (eng->num_swa_layers > 0u && eng->cfg.sliding_window > 0u) {
            if (!eng->ensure_swa_slot_mapped(0u, eng->stream)) return false;
        }

        const uint32_t max_b = eng->opts.max_batch;
        if (eng->d_tok_in)        (void)cudaMemsetAsync(eng->d_tok_in,        0, (size_t)max_b * sizeof(int32_t),               eng->stream);
        if (eng->d_slot_in)       (void)cudaMemsetAsync(eng->d_slot_in,       0, (size_t)max_b * sizeof(uint32_t),              eng->stream);
        if (eng->d_pos_in)        (void)cudaMemsetAsync(eng->d_pos_in,        0, (size_t)max_b * sizeof(uint32_t),              eng->stream);
        if (eng->d_sample_params) (void)cudaMemsetAsync(eng->d_sample_params, 0, (size_t)max_b * sizeof(GlimmerSamplingParams), eng->stream);
        if (eng->d_q2_fallback_flags && eng->q2_max_T > 0u) {
            (void)cudaMemsetAsync(eng->d_q2_fallback_flags, 0, (size_t)eng->q2_max_T * sizeof(uint32_t), eng->stream);
        }
        if (eng->d_verify_pos0)  (void)cudaMemsetAsync(eng->d_verify_pos0,  0, sizeof(uint32_t), eng->stream);
        if (eng->d_verify_toks)  (void)cudaMemsetAsync(eng->d_verify_toks,  0, (size_t)GlimmerDecodeGraphCache::MAX_GRAPH_B * sizeof(int32_t),  eng->stream);
        if (eng->d_verify_slots) (void)cudaMemsetAsync(eng->d_verify_slots, 0, (size_t)GlimmerDecodeGraphCache::MAX_GRAPH_B * sizeof(uint32_t), eng->stream);
        if (eng->d_verify_pos)   (void)cudaMemsetAsync(eng->d_verify_pos,   0, (size_t)GlimmerDecodeGraphCache::MAX_GRAPH_B * sizeof(uint32_t), eng->stream);
        (void)cudaStreamSynchronize(eng->stream);

        struct WarmupGuard {
            GlimmerEngine* e;
            explicit WarmupGuard(GlimmerEngine* eng_) : e(eng_) { e->decode_graphs.in_warmup = true; }
            ~WarmupGuard() { e->decode_graphs.in_warmup = false; }
        } guard(eng);

        const uint32_t cap_b = std::min(max_b, GlimmerDecodeGraphCache::MAX_GRAPH_B);
        for (uint32_t b = 1u; b <= cap_b; ++b) {
            if (!ensure_decode_graph(eng, b, /*use_q2=*/false)) ok = false;
            if (eng->q2_ready && b <= eng->q2_max_T) {
                if (!ensure_decode_graph(eng, b, /*use_q2=*/true)) ok = false;
            }
        }
        const uint32_t verify_w = default_verify_graph_w(eng);
        if (eng->q2_ready && verify_w >= 2u) {
            if (!ensure_verify_graph(eng, verify_w)) ok = false;
        }
    }

    (void)cudaStreamSynchronize(eng->stream);
    eng->lazy_graph_captures.store(0ull, std::memory_order_relaxed);
    if (out_warmup_ms) {
        *out_warmup_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t0).count();
    }
    return ok;
}

uint64_t glimmer_engine_lazy_graph_captures(const GlimmerEngine* eng) {
    return eng ? eng->lazy_graph_captures.load(std::memory_order_relaxed) : 0ull;
}

void glimmer_engine_set_debug_layers(GlimmerEngine* eng, bool enabled) {
    (void)eng;
    g_glimmer_debug_layers.store(enabled, std::memory_order_release);
}

bool glimmer_engine_get_logits_fp32(GlimmerEngine* eng, uint32_t sess, float* host_out_vocab) {
    if (!eng || !host_out_vocab || sess >= eng->opts.max_batch) return false;
    const size_t V = eng->cfg.vocab_size;
    if (cudaStreamSynchronize(eng->stream) != cudaSuccess) return false;
    return cudaMemcpy(host_out_vocab, eng->d_logits + (size_t)sess * V,
                      V * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess;
}

bool glimmer_engine_encode_image(GlimmerEngine* eng,
                                 const sparkles::ImageSpanPayload& payload,
                                 void* d_out_bf16,
                                 uint32_t* out_num_tokens,
                                 std::string* err) {
    if (!eng || !eng->vision || !glimmer_vision_is_ready(eng->vision)) {
        if (err) *err = "glimmer_engine_encode_image: vision encoder is not enabled";
        return false;
    }
    return glimmer_vision_encode_to_gpu(eng->vision, payload, d_out_bf16, out_num_tokens, eng->stream, err);
}

bool glimmer_engine_prefill_chunk_multimodal(GlimmerEngine* eng,
                                             uint32_t sess,
                                             const int32_t* tokens,
                                             uint32_t T,
                                             const sparkles::ImageSpanPayload* images,
                                             uint32_t num_images,
                                             uint32_t prompt_tok_offset,
                                             bool compute_next_token,
                                             const GlimmerSamplingParams* sampling,
                                             int32_t* next_token_out) {
    if (!eng || sess >= eng->opts.max_batch || !tokens || T == 0u || T > eng->max_M) {
        return false;
    }
    const uint32_t start_pos = eng->h_session_pos[sess];
    if (start_pos + T > eng->opts.max_ctx) return false;
    if (!eng->ensure_session_kv_mapped(sess, start_pos + T, eng->stream)) return false;

    const GlimmerModelConfig& cfg = eng->cfg;
    const uint32_t H = cfg.hidden_size;
    const uint32_t V = cfg.vocab_size;

    bool has_overlapping_images = false;
    const uint32_t chunk_end = prompt_tok_offset + T;
    if (num_images > 0u && images != nullptr) {
        for (uint32_t im = 0u; im < num_images; ++im) {
            const uint32_t img_start = images[im].meta.tok_offset;
            const uint32_t img_len   = images[im].meta.tok_len;
            if (img_len == 0u) continue;
            if (img_start + img_len > prompt_tok_offset && img_start < chunk_end) {
                has_overlapping_images = true;
                break;
            }
        }
    }

    bool skip_trunk_embed = false;
    if (has_overlapping_images) {
        if (!eng->vision || !glimmer_vision_is_ready(eng->vision)) {
            std::fprintf(stderr, "[glimmer_engine] multimodal prefill requested without loaded vision encoder\n");
            return false;
        }

        /* Exact modeling_muse_glimmer.py semantics: multimodal placeholder positions embed
         * token 0 initially and are replaced by perception_emb_norm visual embeddings before layer 0. */
        std::vector<int32_t> h_embed_toks(T);
        for (uint32_t t = 0u; t < T; ++t) {
            const int32_t tid = tokens[t];
            h_embed_toks[t] = (tid == cfg.image_token_id || tid == cfg.video_token_id) ? 0 : tid;
        }
        if (cudaMemcpyAsync(eng->d_tok_in, h_embed_toks.data(), (size_t)T * sizeof(int32_t),
                            cudaMemcpyHostToDevice, eng->stream) != cudaSuccess) {
            return false;
        }
        if (eng->embed_format == GLIMMER_WEIGHT_NVFP4) {
            launch_embed_normed_nvfp4(eng->d_embed_nvfp4_w, eng->d_embed_nvfp4_s, eng->embed_nvfp4_s2,
                                      eng->d_tok_in, eng->d_x, T, H, V, cfg.rms_norm_eps, eng->stream, 0u);
        } else {
            launch_embed_normed(eng->d_embed_tokens, eng->d_tok_in, eng->d_x,
                                T, H, V, cfg.rms_norm_eps, eng->stream, 0u);
        }

        for (uint32_t im = 0u; im < num_images; ++im) {
            const uint32_t img_start = images[im].meta.tok_offset;
            const uint32_t img_len   = images[im].meta.tok_len;
            if (img_len == 0u) continue;
            const uint32_t img_end = img_start + img_len;
            if (img_end <= prompt_tok_offset || img_start >= chunk_end) continue;

            __nv_bfloat16* d_vis_buf = eng->d_x_norm;
            __nv_bfloat16* d_vis_tmp = nullptr;
            if (img_len > eng->max_M) {
                if (cudaMalloc(&d_vis_tmp, (size_t)img_len * H * sizeof(__nv_bfloat16)) != cudaSuccess) {
                    std::fprintf(stderr, "[glimmer_engine] cudaMalloc failed for vision span (%u tokens)\n", img_len);
                    return false;
                }
                d_vis_buf = d_vis_tmp;
            }

            uint32_t encoded_toks = 0u;
            std::string vis_err;
            bool ok_img = glimmer_engine_encode_image(eng, images[im], d_vis_buf, &encoded_toks, &vis_err) &&
                          encoded_toks > 0u;
            if (!ok_img) {
                std::fprintf(stderr, "[glimmer_engine] vision encode failed: %s\n", vis_err.c_str());
            } else {
                const uint32_t max_vis  = std::min(encoded_toks, img_len);
                const uint32_t ov_start = std::max(img_start, prompt_tok_offset);
                const uint32_t ov_end   = std::min(img_end, chunk_end);
                const uint32_t t_begin  = ov_start - prompt_tok_offset;
                const uint32_t t_end    = ov_end   - prompt_tok_offset;
                uint32_t       vis_idx  = ov_start - img_start;

                uint32_t t = t_begin;
                while (t < t_end && vis_idx < max_vis) {
                    if (tokens[t] != cfg.image_token_id) {
                        ++t;
                        continue;
                    }
                    const uint32_t run_start = t;
                    uint32_t run_len = 0u;
                    while (t < t_end && vis_idx + run_len < max_vis && tokens[t] == cfg.image_token_id) {
                        ++t;
                        ++run_len;
                    }
                    if (run_len > 0u) {
                        const size_t copy_bytes = (size_t)run_len * H * sizeof(__nv_bfloat16);
                        if (cudaMemcpyAsync(eng->d_x + (size_t)run_start * H,
                                            d_vis_buf + (size_t)vis_idx * H,
                                            copy_bytes,
                                            cudaMemcpyDeviceToDevice,
                                            eng->stream) != cudaSuccess) {
                            ok_img = false;
                            break;
                        }
                        vis_idx += run_len;
                    }
                }
            }

            if (d_vis_tmp) {
                (void)cudaStreamSynchronize(eng->stream);
                (void)cudaFree(d_vis_tmp);
            }
            if (!ok_img) return false;
        }
        skip_trunk_embed = true;
    } else {
        if (cudaMemcpyAsync(eng->d_tok_in, tokens, (size_t)T * sizeof(int32_t),
                            cudaMemcpyHostToDevice, eng->stream) != cudaSuccess) {
            return false;
        }
    }

    const bool dbg = g_glimmer_debug_layers.load(std::memory_order_acquire);
    bool record_df2 = false;
    uint32_t tap_skip = 0u;
    if (eng->dflash2_loaded()) {
        if (start_pos == 0u) {
            eng->dflash2->reset_session(sess, eng->stream);
            eng->dflash2_ctx_pos[sess]    = 0u;
            eng->dflash2_slot_valid[sess] = 1u;
        }
        record_df2 = (eng->dflash2_slot_valid[sess] != 0u) && (eng->dflash2_ctx_pos[sess] == start_pos);
        if (record_df2 && T > eng->df2_max_tap_rows) {
            tap_skip = T - eng->df2_max_tap_rows;
        }
    }
    if (!forward_trunk(eng, T, /*is_prefill=*/true, sess, start_pos, 0u, dbg, eng->stream,
                       /*fixed_graph_splits=*/false,
                       record_df2 ? eng->d_df2_taps : nullptr, tap_skip,
                       /*d_defer_swa_k=*/nullptr, /*d_defer_swa_v=*/nullptr, 0u,
                       /*verify_batch_B=*/0u, nullptr, nullptr, skip_trunk_embed)) {
        return false;
    }
    eng->h_session_pos[sess] = start_pos + T;
    record_session_tokens(eng, sess, start_pos, tokens, T);
    if (eng->dflash2_loaded()) {
        if (record_df2) {
            if (!eng->dflash2->commit_target_taps(
                    sess, eng->d_df2_taps, T - tap_skip,
                    (int64_t)(start_pos + tap_skip), eng->stream)) {
                return false;
            }
            eng->dflash2_ctx_pos[sess] = start_pos + T;
        } else {
            eng->dflash2_slot_valid[sess] = 0u;
        }
    }

    if (compute_next_token) {
        float* slot_logits = eng->d_logits + (size_t)sess * V;
        if (!compute_logits_from_hidden(eng, eng->d_x + (size_t)(T - 1u) * H, slot_logits, 1u, dbg, eng->stream)) {
            return false;
        }
        const GlimmerSamplingParams sp = sampling ? *sampling : GlimmerSamplingParams{};
        if (cudaMemcpyAsync(eng->d_sample_params, &sp, sizeof(GlimmerSamplingParams),
                            cudaMemcpyHostToDevice, eng->stream) != cudaSuccess ||
            cudaMemcpyAsync(eng->d_slot_in, &sess, sizeof(uint32_t),
                            cudaMemcpyHostToDevice, eng->stream) != cudaSuccess) {
            return false;
        }
        launch_sample_tokens(slot_logits, 1u, V,
                             eng->d_sample_params, eng->d_sample_out,
                             eng->d_seen_masks, eng->d_slot_in, eng->mask_words, eng->stream);
        int32_t chosen = 0;
        if (cudaMemcpyAsync(&chosen, eng->d_sample_out, sizeof(int32_t),
                            cudaMemcpyDeviceToHost, eng->stream) != cudaSuccess ||
            cudaStreamSynchronize(eng->stream) != cudaSuccess) {
            return false;
        }
        if (next_token_out) *next_token_out = chosen;
    }
    return true;
}

bool glimmer_engine_prefill_chunk(GlimmerEngine* eng,
                                  uint32_t sess,
                                  const int32_t* tokens,
                                  uint32_t T,
                                  bool compute_next_token,
                                  const GlimmerSamplingParams* sampling,
                                  int32_t* next_token_out) {
    return glimmer_engine_prefill_chunk_multimodal(
        eng, sess, tokens, T, nullptr, 0u, 0u,
        compute_next_token, sampling, next_token_out);
}

bool glimmer_engine_prefill_chunk_logprobs(GlimmerEngine* eng,
                                           uint32_t sess,
                                           const int32_t* tokens,
                                           uint32_t T,
                                           const int32_t* target_next_tokens,
                                           float* out_logprobs,
                                           bool compute_next_token,
                                           const GlimmerSamplingParams* sampling,
                                           int32_t* next_token_out,
                                           float* out_next_token_logprob) {
    if (!eng || sess >= eng->opts.max_batch || !tokens || T == 0u || T > eng->max_M) {
        return false;
    }
    const uint32_t start_pos = eng->h_session_pos[sess];
    if (start_pos + T > eng->opts.max_ctx) return false;
    if (!eng->ensure_session_kv_mapped(sess, start_pos + T, eng->stream)) return false;

    if (cudaMemcpyAsync(eng->d_tok_in, tokens, (size_t)T * sizeof(int32_t),
                        cudaMemcpyHostToDevice, eng->stream) != cudaSuccess) {
        return false;
    }

    const bool dbg = g_glimmer_debug_layers.load(std::memory_order_acquire);
    bool record_df2 = false;
    uint32_t tap_skip = 0u;
    if (eng->dflash2_loaded()) {
        if (start_pos == 0u) {
            eng->dflash2->reset_session(sess, eng->stream);
            eng->dflash2_ctx_pos[sess]    = 0u;
            eng->dflash2_slot_valid[sess] = 1u;
        }
        record_df2 = (eng->dflash2_slot_valid[sess] != 0u) && (eng->dflash2_ctx_pos[sess] == start_pos);
        if (record_df2 && T > eng->df2_max_tap_rows) {
            tap_skip = T - eng->df2_max_tap_rows;
        }
    }
    if (!forward_trunk(eng, T, /*is_prefill=*/true, sess, start_pos, 0u, dbg, eng->stream,
                       /*fixed_graph_splits=*/false,
                       record_df2 ? eng->d_df2_taps : nullptr, tap_skip)) {
        return false;
    }
    eng->h_session_pos[sess] = start_pos + T;
    record_session_tokens(eng, sess, start_pos, tokens, T);
    if (eng->dflash2_loaded()) {
        if (record_df2) {
            if (!eng->dflash2->commit_target_taps(
                    sess, eng->d_df2_taps, T - tap_skip,
                    (int64_t)(start_pos + tap_skip), eng->stream)) {
                return false;
            }
            eng->dflash2_ctx_pos[sess] = start_pos + T;
        } else {
            eng->dflash2_slot_valid[sess] = 0u;
        }
    }

    const size_t H = eng->cfg.hidden_size;
    const size_t V = eng->cfg.vocab_size;

    if (target_next_tokens && out_logprobs) {
        for (uint32_t i = 0u; i < T; ++i) {
            out_logprobs[i] = 0.0f;
            const int32_t tgt = target_next_tokens[i];
            if (tgt < 0 || (uint32_t)tgt >= V) continue;
            float* row_logits = eng->d_logits_tmp;
            if (!compute_logits_from_hidden(eng, eng->d_x + (size_t)i * H, row_logits, 1u, false, eng->stream)) {
                return false;
            }
            if (cudaMemcpyAsync(eng->d_lp_targets, &tgt, sizeof(int32_t),
                                cudaMemcpyHostToDevice, eng->stream) != cudaSuccess) {
                return false;
            }
            launch_compute_target_logprobs(row_logits, eng->d_lp_targets, eng->d_lp_out,
                                           1u, (uint32_t)V, eng->stream);
            if (cudaMemcpyAsync(&out_logprobs[i], eng->d_lp_out, sizeof(float),
                                cudaMemcpyDeviceToHost, eng->stream) != cudaSuccess) {
                return false;
            }
        }
    }

    if (compute_next_token) {
        float* slot_logits = eng->d_logits + (size_t)sess * V;
        if (!compute_logits_from_hidden(eng, eng->d_x + (size_t)(T - 1u) * H, slot_logits, 1u, dbg, eng->stream)) {
            return false;
        }
        const GlimmerSamplingParams sp = sampling ? *sampling : GlimmerSamplingParams{};
        if (cudaMemcpyAsync(eng->d_sample_params, &sp, sizeof(GlimmerSamplingParams),
                            cudaMemcpyHostToDevice, eng->stream) != cudaSuccess ||
            cudaMemcpyAsync(eng->d_slot_in, &sess, sizeof(uint32_t),
                            cudaMemcpyHostToDevice, eng->stream) != cudaSuccess) {
            return false;
        }
        launch_sample_tokens(slot_logits, 1u, (uint32_t)V,
                             eng->d_sample_params, eng->d_sample_out,
                             eng->d_seen_masks, eng->d_slot_in, eng->mask_words, eng->stream);
        int32_t chosen = 0;
        if (cudaMemcpyAsync(&chosen, eng->d_sample_out, sizeof(int32_t),
                            cudaMemcpyDeviceToHost, eng->stream) != cudaSuccess ||
            cudaStreamSynchronize(eng->stream) != cudaSuccess) {
            return false;
        }
        if (next_token_out) *next_token_out = chosen;

        if (out_next_token_logprob) {
            launch_compute_target_logprobs(slot_logits, eng->d_sample_out, eng->d_lp_out,
                                           1u, (uint32_t)V, eng->stream);
            if (cudaMemcpyAsync(out_next_token_logprob, eng->d_lp_out, sizeof(float),
                                cudaMemcpyDeviceToHost, eng->stream) != cudaSuccess ||
                cudaStreamSynchronize(eng->stream) != cudaSuccess) {
                return false;
            }
        }
    } else {
        if (cudaStreamSynchronize(eng->stream) != cudaSuccess) return false;
    }
    return true;
}

bool glimmer_engine_decode_slots(GlimmerEngine* eng,
                                 uint32_t B,
                                 const uint32_t* slot_ids,
                                 const int32_t* input_tokens,
                                 const GlimmerSamplingParams* sampling_params,
                                 int32_t* next_tokens_out) {
    if (!eng || B == 0u || B > eng->opts.max_batch || !slot_ids || !input_tokens || !next_tokens_out) {
        return false;
    }

    const bool dbg = g_glimmer_debug_layers.load(std::memory_order_acquire);
    uint32_t max_pos = 0u;
    bool use_q2 = eng->q2_ready && (B <= eng->q2_max_T) && !dbg;

    for (uint32_t b = 0u; b < B; ++b) {
        const uint32_t s = slot_ids[b];
        if (s >= eng->opts.max_batch) return false;
        const uint32_t pos = eng->h_session_pos[s];
        if (pos >= eng->opts.max_ctx) return false;
        if (!eng->ensure_session_kv_mapped(s, pos + 1u, eng->stream)) return false;
        eng->h_decode_pos[b] = pos;
        if (pos > max_pos) max_pos = pos;

        const GlimmerSamplingParams sp = sampling_params ? sampling_params[b] : GlimmerSamplingParams{};
        eng->h_decode_sp[b] = sp;
        if (use_q2) {
            const bool has_penalties = (sp.presence_penalty != 0.0f) || sp.presence_reset;
            if (!glimmer_can_use_q2_greedy_screen(sp.temperature,
                                                  /*need_logprobs=*/false,
                                                  /*echo=*/false,
                                                  /*has_logit_bias=*/false,
                                                  has_penalties)) {
                use_q2 = false;
            }
        }
    }

    if (cudaMemcpyAsync(eng->d_tok_in,  input_tokens,        (size_t)B * sizeof(int32_t),  cudaMemcpyHostToDevice, eng->stream) != cudaSuccess ||
        cudaMemcpyAsync(eng->d_slot_in, slot_ids,            (size_t)B * sizeof(uint32_t), cudaMemcpyHostToDevice, eng->stream) != cudaSuccess ||
        cudaMemcpyAsync(eng->d_pos_in,  eng->h_decode_pos.data(), (size_t)B * sizeof(uint32_t), cudaMemcpyHostToDevice, eng->stream) != cudaSuccess) {
        return false;
    }
    if (!use_q2) {
        if (cudaMemcpyAsync(eng->d_sample_params, eng->h_decode_sp.data(),
                            (size_t)B * sizeof(GlimmerSamplingParams),
                            cudaMemcpyHostToDevice, eng->stream) != cudaSuccess) {
            return false;
        }
    }

    const size_t V = eng->cfg.vocab_size;
    const size_t H = eng->cfg.hidden_size;

    const bool use_graph = eng->opts.use_cuda_graph && !dbg &&
                           (B <= GlimmerDecodeGraphCache::MAX_GRAPH_B) &&
                           ensure_decode_graph(eng, B, use_q2);

    if (use_graph) {
        const int mode = use_q2 ? 1 : 0;
        if (cudaGraphLaunch(eng->decode_graphs.decode[mode][B].exec, eng->stream) != cudaSuccess) {
            return false;
        }
    } else {
        __nv_bfloat16* d_taps = (eng->dflash2_loaded() && B <= eng->df2_max_tap_rows) ? eng->d_df2_taps : nullptr;
        if (!forward_trunk(eng, B, /*is_prefill=*/false, 0u, 0u, max_pos, dbg, eng->stream, false, d_taps)) {
            return false;
        }
        launch_rmsnorm_bf16(eng->d_x, eng->d_final_norm, eng->d_x_norm,
                            B, (uint32_t)H, eng->cfg.rms_norm_eps, /*centered_weight=*/false, eng->stream);
        if (dbg) {
            debug_print_bf16_stats(eng->stream, (int)eng->cfg.num_hidden_layers, "final_norm",
                                   eng->d_x_norm, B, (uint32_t)H);
        }
        if (use_q2) {
            if (!run_lm_head_q2_greedy(eng, B, eng->stream)) return false;
        } else {
            if (!linear_forward_f32(eng, eng->d_x_norm, eng->lm_head, eng->d_logits_tmp, B, eng->stream)) {
                return false;
            }
            launch_logit_scale_softcap(eng->d_logits_tmp, B, (uint32_t)V,
                                       eng->cfg.output_multiplier, eng->cfg.final_logit_softcapping,
                                       eng->stream);
            launch_scatter_slot_logits(eng->d_logits_tmp, eng->d_logits, eng->d_slot_in,
                                       B, (uint32_t)V, eng->stream);
            launch_sample_tokens(eng->d_logits_tmp, B, (uint32_t)V,
                                 eng->d_sample_params, eng->d_sample_out,
                                 eng->d_seen_masks, eng->d_slot_in, eng->mask_words, eng->stream);
        }
    }

    for (uint32_t b = 0u; b < B; ++b) {
        eng->h_session_pos[slot_ids[b]] = eng->h_decode_pos[b] + 1u;
        record_session_tokens(eng, slot_ids[b], eng->h_decode_pos[b], &input_tokens[b], 1u);
    }

    if (cudaMemcpyAsync(next_tokens_out, eng->d_sample_out, (size_t)B * sizeof(int32_t),
                        cudaMemcpyDeviceToHost, eng->stream) != cudaSuccess) {
        return false;
    }
    if (use_q2) {
        if (cudaMemcpyAsync(eng->h_q2_fallback_flags.data(), eng->d_q2_fallback_flags,
                            (size_t)B * sizeof(uint32_t),
                            cudaMemcpyDeviceToHost, eng->stream) != cudaSuccess) {
            return false;
        }
    }
    if (cudaStreamSynchronize(eng->stream) != cudaSuccess) {
        return false;
    }

    /* Strict Q2 fallback check: re-run exact full lm_head for any token whose fallback_flags != 0
     * so greedy output remains 100% bit-exact (0.0000 NLL loss). */
    if (use_q2) {
        for (uint32_t b = 0u; b < B; ++b) {
            if (eng->h_q2_fallback_flags[b] == 0u) continue;
            eng->q2_fallback_count.fetch_add(1ull, std::memory_order_relaxed);
            if (!linear_forward_f32(eng, eng->d_x_norm + (size_t)b * H, eng->lm_head,
                                    eng->d_logits_tmp, 1u, eng->stream)) {
                return false;
            }
            launch_logit_scale_softcap(eng->d_logits_tmp, 1u, (uint32_t)V,
                                       eng->cfg.output_multiplier, eng->cfg.final_logit_softcapping,
                                       eng->stream);
            const GlimmerSamplingParams greedy{};
            const uint32_t slot = slot_ids[b];
            if (cudaMemcpyAsync(eng->d_sample_params, &greedy, sizeof(GlimmerSamplingParams),
                                cudaMemcpyHostToDevice, eng->stream) != cudaSuccess ||
                cudaMemcpyAsync(eng->d_slot_in, &slot, sizeof(uint32_t),
                                cudaMemcpyHostToDevice, eng->stream) != cudaSuccess) {
                return false;
            }
            launch_sample_tokens(eng->d_logits_tmp, 1u, (uint32_t)V,
                                 eng->d_sample_params, eng->d_sample_out,
                                 eng->d_seen_masks, eng->d_slot_in, eng->mask_words, eng->stream);
            if (cudaMemcpyAsync(&next_tokens_out[b], eng->d_sample_out, sizeof(int32_t),
                                cudaMemcpyDeviceToHost, eng->stream) != cudaSuccess ||
                cudaStreamSynchronize(eng->stream) != cudaSuccess) {
                return false;
            }
        }
    }

    if (eng->dflash2_loaded() && B <= eng->df2_max_tap_rows) {
        const size_t tap_cols = (size_t)eng->dflash2->config().num_taps() * H;
        for (uint32_t b = 0u; b < B; ++b) {
            const uint32_t s   = slot_ids[b];
            const uint32_t pos = eng->h_decode_pos[b];
            if (eng->dflash2_slot_valid[s] != 0u && eng->dflash2_ctx_pos[s] == pos) {
                if (!eng->dflash2->commit_target_taps(
                        s, eng->d_df2_taps + (size_t)b * tap_cols, 1u, (int64_t)pos, eng->stream)) {
                    return false;
                }
                eng->dflash2_ctx_pos[s] = pos + 1u;
            } else {
                eng->dflash2_slot_valid[s] = 0u;
            }
        }
    }

    return true;
}

bool glimmer_engine_eval_logits(GlimmerEngine* eng,
                                const int32_t* tokens,
                                uint32_t T,
                                const uint32_t* eval_positions,
                                uint32_t num_eval,
                                float* out_logits_host,
                                int32_t* out_next_token,
                                bool dump_layer_debug) {
    if (!eng || !tokens || T == 0u || T > eng->opts.max_ctx) return false;
    if (num_eval > 0u && (!eval_positions || !out_logits_host)) return false;
    for (uint32_t e = 0u; e < num_eval; ++e) {
        if (eval_positions[e] >= T) return false;
    }

    glimmer_engine_reset_session(eng, 0u);
    if (eng->dflash2_loaded()) {
        eng->dflash2_ctx_pos[0]    = 0u;
        eng->dflash2_slot_valid[0] = 0u;
    }
    const uint32_t chunk_cap = std::max(1u, std::min(eng->opts.prefill_chunk, eng->max_M));
    const size_t H = eng->cfg.hidden_size;
    const size_t V = eng->cfg.vocab_size;

    uint32_t offset = 0u;
    while (offset < T) {
        const uint32_t chunk   = std::min(T - offset, chunk_cap);
        const bool     is_last = (offset + chunk == T);
        if (!eng->ensure_session_kv_mapped(0u, offset + chunk, eng->stream)) return false;
        if (cudaMemcpyAsync(eng->d_tok_in, tokens + offset, (size_t)chunk * sizeof(int32_t),
                            cudaMemcpyHostToDevice, eng->stream) != cudaSuccess) {
            return false;
        }
        if (!forward_trunk(eng, chunk, /*is_prefill=*/true, 0u, offset, 0u,
                           dump_layer_debug && is_last, eng->stream)) {
            return false;
        }
        eng->h_session_pos[0] = offset + chunk;

        for (uint32_t e = 0u; e < num_eval; ++e) {
            const uint32_t p = eval_positions[e];
            if (p >= offset && p < offset + chunk) {
                const uint32_t local_idx = p - offset;
                float* row_logits = eng->d_logits_tmp;
                if (!compute_logits_from_hidden(eng, eng->d_x + (size_t)local_idx * H,
                                                row_logits, 1u, false, eng->stream)) {
                    return false;
                }
                if (cudaMemcpyAsync(out_logits_host + (size_t)e * V, row_logits,
                                    V * sizeof(float), cudaMemcpyDeviceToHost, eng->stream) != cudaSuccess ||
                    cudaStreamSynchronize(eng->stream) != cudaSuccess) {
                    return false;
                }
            }
        }

        if (is_last && out_next_token) {
            float* slot0_logits = eng->d_logits;
            if (!compute_logits_from_hidden(eng, eng->d_x + (size_t)(chunk - 1u) * H,
                                            slot0_logits, 1u, dump_layer_debug, eng->stream)) {
                return false;
            }
            const GlimmerSamplingParams greedy{};
            const uint32_t slot0 = 0u;
            if (cudaMemcpyAsync(eng->d_sample_params, &greedy, sizeof(GlimmerSamplingParams),
                                cudaMemcpyHostToDevice, eng->stream) != cudaSuccess ||
                cudaMemcpyAsync(eng->d_slot_in, &slot0, sizeof(uint32_t),
                                cudaMemcpyHostToDevice, eng->stream) != cudaSuccess) {
                return false;
            }
            launch_sample_tokens(slot0_logits, 1u, (uint32_t)V,
                                 eng->d_sample_params, eng->d_sample_out,
                                 eng->d_seen_masks, eng->d_slot_in, eng->mask_words, eng->stream);
            if (cudaMemcpyAsync(out_next_token, eng->d_sample_out, sizeof(int32_t),
                                cudaMemcpyDeviceToHost, eng->stream) != cudaSuccess ||
                cudaStreamSynchronize(eng->stream) != cudaSuccess) {
                return false;
            }
        }
        offset += chunk;
    }

    return cudaStreamSynchronize(eng->stream) == cudaSuccess;
}

/* ============================================================================
 * DFlash-2 Speculative Decoding Lifecycle, Snapshots & Execution
 * ============================================================================ */

bool glimmer_engine_load_dflash2(GlimmerEngine* eng,
                                 const char* model_dir,
                                 double* out_load_s) {
    if (out_load_s) *out_load_s = 0.0;
    if (!eng) return false;
    if (!eng->opts.enable_dflash2) return true;

    const bool explicit_dir = !eng->opts.dflash2_dir.empty();
    const std::string draft_dir = explicit_dir
        ? eng->opts.dflash2_dir
        : glimmer_discover_dflash2_dir(model_dir ? model_dir : "");
    if (draft_dir.empty()) {
        return true; /* No sibling assistant checkpoint found; continue in AR mode */
    }

    if (eng->cfg.num_hidden_layers > GlimmerEngine::kDf2MaxTargetLayers) {
        std::fprintf(stderr,
                     "[glimmer_dflash2] target num_hidden_layers (%u) exceeds tap map cap (%u)\n",
                     eng->cfg.num_hidden_layers, GlimmerEngine::kDf2MaxTargetLayers);
        return !explicit_dir;
    }
    if (eng->max_M < 2u) {
        std::fprintf(stderr, "[glimmer_dflash2] max_M (%u) too small for speculative verification\n", eng->max_M);
        return !explicit_dir;
    }

    const auto t0 = std::chrono::steady_clock::now();
    auto df2 = std::make_unique<GlimmerDFlash2Model>();
    std::string err;
    const uint32_t df2_max_b = std::max(1u, eng->opts.max_batch);
    if (!df2->load(draft_dir, err, df2_max_b, eng->opts.max_ctx, eng->stream, eng->cublas)) {
        std::fprintf(stderr, "[glimmer_dflash2] failed loading '%s': %s\n", draft_dir.c_str(), err.c_str());
        return !explicit_dir;
    }

    const GlimmerDFlash2Config& dcfg = df2->config();
    if (dcfg.hidden_size != eng->cfg.hidden_size || dcfg.vocab_size != eng->cfg.vocab_size) {
        std::fprintf(stderr,
                     "[glimmer_dflash2] target mismatch: drafter H=%u V=%u vs target H=%u V=%u\n",
                     dcfg.hidden_size, dcfg.vocab_size, eng->cfg.hidden_size, eng->cfg.vocab_size);
        return !explicit_dir;
    }

    int32_t layer_map[GlimmerEngine::kDf2MaxTargetLayers];
    for (uint32_t i = 0u; i < GlimmerEngine::kDf2MaxTargetLayers; ++i) layer_map[i] = -1;
    for (uint32_t s = 0u; s < dcfg.num_taps(); ++s) {
        const uint32_t lid = dcfg.target_layer_ids[s];
        if (lid >= eng->cfg.num_hidden_layers || lid >= GlimmerEngine::kDf2MaxTargetLayers) {
            std::fprintf(stderr, "[glimmer_dflash2] invalid target_layer_id=%u (L=%u)\n",
                         lid, eng->cfg.num_hidden_layers);
            return !explicit_dir;
        }
        layer_map[lid] = static_cast<int32_t>(s);
    }

    uint32_t eff_k = dcfg.num_draft();
    if (eng->opts.dflash2_draft_len > 0u) {
        eff_k = std::min(eff_k, eng->opts.dflash2_draft_len);
    }
    if (eff_k + 1u > eng->max_M) {
        eff_k = eng->max_M - 1u;
    }
    if (eff_k == 0u) {
        std::fprintf(stderr, "[glimmer_dflash2] effective draft length is 0\n");
        return !explicit_dir;
    }

    /* Cap batched block-spec concurrency so verify buffer stays compact (<= 64 rows = 51.7 MiB FP32 logits). */
    uint32_t batch_cap = std::min(eng->opts.max_batch, 8u);
    while (batch_cap > 1u && batch_cap * 2u > eng->max_M) {
        --batch_cap;
    }

    const uint32_t max_verify_rows = std::min(eng->max_M, std::max(eff_k + 1u, batch_cap * 8u));
    const uint32_t max_tap_rows    = std::min(eng->max_M,
        std::max({max_verify_rows, eng->opts.max_batch, std::min(eng->max_M, df2->ring_slots())}));

    const size_t H        = eng->cfg.hidden_size;
    const size_t V        = eng->cfg.vocab_size;
    const size_t KV_dim   = eng->cfg.kv_dim();
    const size_t tap_cols = (size_t)dcfg.num_taps() * H;

    if (!alloc_engine_scratch(eng, eng->d_df2_taps, (size_t)max_tap_rows * tap_cols) ||
        !alloc_engine_scratch(eng, eng->d_df2_verify_logits, (size_t)max_verify_rows * V) ||
        !alloc_engine_scratch(eng, eng->d_df2_packed_dists, (size_t)std::max(1u, batch_cap) * 8u)) {
        return false;
    }
    if (eng->num_swa_layers > 0u) {
        const size_t swa_elems = (size_t)eng->num_swa_layers * max_verify_rows * KV_dim;
        if (!alloc_engine_scratch(eng, eng->d_df2_spec_swa_k, swa_elems) ||
            !alloc_engine_scratch(eng, eng->d_df2_spec_swa_v, swa_elems)) {
            return false;
        }
    }

    invalidate_decode_graphs(eng);

    for (uint32_t i = 0u; i < GlimmerEngine::kDf2MaxTargetLayers; ++i) {
        eng->df2_layer_to_tap[i] = layer_map[i];
    }
    eng->df2_draft_len       = eff_k;
    eng->df2_batch_cap       = batch_cap;
    eng->df2_max_tap_rows    = max_tap_rows;
    eng->df2_max_verify_rows = max_verify_rows;
    eng->dflash2_ctx_pos.assign(eng->opts.max_batch, 0u);
    eng->dflash2_slot_valid.assign(eng->opts.max_batch, 1u);
    eng->dflash2 = std::move(df2);

    const double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    if (out_load_s) *out_load_s = load_s;

    std::fprintf(stderr,
                 "[glimmer_dflash2] loaded %s (fmt=%s, layers=%u, block=%u, K=%u, taps=%u, "
                 "batch_cap=%u, ring=%u, %.2f GiB GPU) in %.2fs\n",
                 draft_dir.c_str(),
                 dcfg.is_nvfp4 ? "nvfp4" : "bf16",
                 dcfg.num_hidden_layers, dcfg.block_size, eff_k, dcfg.num_taps(),
                 batch_cap, eng->dflash2->ring_slots(),
                 (double)eng->dflash2->gpu_total_bytes() / (1024.0 * 1024.0 * 1024.0),
                 load_s);
    return true;
}

void glimmer_engine_unload_dflash2(GlimmerEngine* eng) {
    if (!eng) return;
    if (eng->stream) (void)cudaStreamSynchronize(eng->stream);
    if (eng->dflash2) {
        eng->dflash2->unload();
        eng->dflash2.reset();
    }
    eng->df2_draft_len  = 0u;
    eng->df2_batch_cap  = 0u;
    eng->dflash2_ctx_pos.clear();
    eng->dflash2_slot_valid.clear();
}

bool glimmer_engine_has_dflash2(const GlimmerEngine* eng) {
    return eng && eng->dflash2_loaded();
}

bool glimmer_engine_has_dflash2_nvfp4(const GlimmerEngine* eng) {
    return eng && eng->dflash2_loaded() && eng->dflash2->config().is_nvfp4;
}

uint32_t glimmer_engine_dflash2_draft_len(const GlimmerEngine* eng) {
    return (eng && eng->dflash2_loaded()) ? eng->df2_draft_len : 0u;
}

uint32_t glimmer_engine_dflash2_block_size(const GlimmerEngine* eng) {
    return (eng && eng->dflash2_loaded()) ? eng->dflash2->config().block_size : 0u;
}

bool glimmer_engine_has_batch_dflash2(const GlimmerEngine* eng) {
    return eng && eng->dflash2_loaded() && eng->df2_batch_cap > 0u;
}

uint32_t glimmer_engine_batch_dflash2_cap(const GlimmerEngine* eng) {
    return (eng && eng->dflash2_loaded()) ? eng->df2_batch_cap : 0u;
}

bool glimmer_engine_dflash2_slot_valid(const GlimmerEngine* eng, uint32_t sess) {
    if (!eng || !eng->dflash2_loaded() || sess >= eng->opts.max_batch) return false;
    if (sess >= eng->dflash2_slot_valid.size() || sess >= eng->dflash2_ctx_pos.size()) return false;
    return eng->dflash2_slot_valid[sess] != 0u && eng->dflash2_ctx_pos[sess] == eng->h_session_pos[sess];
}

void glimmer_engine_dflash2_reset_session(GlimmerEngine* eng, uint32_t sess) {
    if (!eng || !eng->dflash2_loaded() || sess >= eng->opts.max_batch) return;
    eng->dflash2->reset_session(sess, eng->stream);
    if (sess < eng->dflash2_ctx_pos.size())    eng->dflash2_ctx_pos[sess]    = 0u;
    if (sess < eng->dflash2_slot_valid.size()) eng->dflash2_slot_valid[sess] = 1u;
}

size_t glimmer_engine_dflash2_snapshot_bytes(const GlimmerEngine* eng) {
    if (!eng || !eng->dflash2_loaded()) return 0u;
    return eng->dflash2->session_kv_ring_bytes();
}

bool glimmer_engine_dflash2_alloc_snapshot_ext(GlimmerEngine* eng, GlimmerStateSnapshot* snap) {
    if (!eng || !snap) return false;
    snap->has_dflash2    = false;
    snap->df2_pos        = 0u;
    snap->df2_ring_bytes = 0u;
    snap->d_df2_kv_ring  = nullptr;
    if (!eng->dflash2_loaded() || eng->df2_snap_allocs >= GlimmerEngine::kDf2MaxSnapshots) {
        return true;
    }
    const size_t bytes = eng->dflash2->session_kv_ring_bytes();
    if (bytes == 0u) return true;
    void* buf = nullptr;
    if (cudaMalloc(&buf, bytes) != cudaSuccess || !buf) {
        return true; /* Graceful degrade: snapshot still works without DFlash-2 state */
    }
    snap->d_df2_kv_ring  = buf;
    snap->df2_ring_bytes = bytes;
    eng->df2_snap_allocs += 1u;
    return true;
}

void glimmer_engine_dflash2_free_snapshot_ext(GlimmerEngine* eng, GlimmerStateSnapshot* snap) {
    if (!snap) return;
    if (snap->d_df2_kv_ring) {
        (void)cudaFree(snap->d_df2_kv_ring);
        snap->d_df2_kv_ring  = nullptr;
        snap->df2_ring_bytes = 0u;
        if (eng && eng->df2_snap_allocs > 0u) {
            eng->df2_snap_allocs -= 1u;
        }
    }
    snap->has_dflash2 = false;
    snap->df2_pos     = 0u;
}

bool glimmer_engine_dflash2_save_snapshot_ext(GlimmerEngine* eng,
                                              uint32_t sess,
                                              GlimmerStateSnapshot* snap) {
    if (!eng || !snap || sess >= eng->opts.max_batch) return false;
    snap->has_dflash2 = false;
    snap->df2_pos     = 0u;
    if (!eng->dflash2_loaded() || !snap->d_df2_kv_ring) return true;
    if (!glimmer_engine_dflash2_slot_valid(eng, sess)) return true;

    const uint32_t pos = eng->dflash2_ctx_pos[sess];
    if (pos == 0u) {
        snap->has_dflash2 = true;
        snap->df2_pos     = 0u;
        return true;
    }
    if (!eng->dflash2->copy_session_kv_ring_to(sess, snap->d_df2_kv_ring, eng->stream)) {
        return false;
    }
    snap->has_dflash2 = true;
    snap->df2_pos     = pos;
    return true;
}

bool glimmer_engine_dflash2_restore_snapshot_ext(GlimmerEngine* eng,
                                                 uint32_t sess,
                                                 const GlimmerStateSnapshot* snap,
                                                 uint32_t restored_pos) {
    if (!eng || sess >= eng->opts.max_batch) return false;
    if (!eng->dflash2_loaded()) return true;

    if (restored_pos == 0u) {
        eng->dflash2->reset_session(sess, eng->stream);
        eng->dflash2_ctx_pos[sess]    = 0u;
        eng->dflash2_slot_valid[sess] = 1u;
        return true;
    }

    const uint32_t ring = eng->dflash2->ring_slots();
    const bool exact_or_unwrapped_trim =
        snap && snap->has_dflash2 && snap->d_df2_kv_ring &&
        (restored_pos <= snap->df2_pos) &&
        (restored_pos == snap->df2_pos || snap->df2_pos <= ring);

    if (exact_or_unwrapped_trim) {
        if (!eng->dflash2->copy_session_kv_ring_from(sess, snap->d_df2_kv_ring, eng->stream)) {
            eng->dflash2_slot_valid[sess] = 0u;
            eng->dflash2_ctx_pos[sess]    = 0u;
            return false;
        }
        eng->dflash2_ctx_pos[sess]    = restored_pos;
        eng->dflash2_slot_valid[sess] = 1u;
        return true;
    }

    eng->dflash2->reset_session(sess, eng->stream);
    eng->dflash2_ctx_pos[sess]    = 0u;
    eng->dflash2_slot_valid[sess] = 0u;
    return true;
}

bool glimmer_engine_snapshot_has_dflash2(const GlimmerStateSnapshot* snap) {
    return snap ? snap->has_dflash2 : false;
}

bool glimmer_engine_use_suffix(const GlimmerEngine* eng) {
    return eng ? eng->opts.use_suffix : false;
}

void glimmer_engine_set_use_suffix(GlimmerEngine* eng, bool enabled) {
    if (eng) eng->opts.use_suffix = enabled;
}

uint64_t glimmer_engine_suffix_hits(const GlimmerEngine* eng) {
    return eng ? eng->suffix_hits.load(std::memory_order_relaxed) : 0ull;
}

uint64_t glimmer_engine_suffix_accepted(const GlimmerEngine* eng) {
    return eng ? eng->suffix_accepted.load(std::memory_order_relaxed) : 0ull;
}

void glimmer_engine_suffix_reset_slot(GlimmerEngine* eng, uint32_t sess) {
    if (!eng || sess >= eng->suffix_indices.size()) return;
    eng->suffix_indices[sess].reset();
    if (sess < eng->h_session_tokens.size()) eng->h_session_tokens[sess].clear();
}

void glimmer_engine_suffix_observe_slot(GlimmerEngine* eng, uint32_t sess,
                                        int start_pos, const int32_t* tokens, uint32_t n) {
    if (!eng || !tokens || n == 0u || start_pos < 0) return;
    record_session_tokens(eng, sess, static_cast<uint32_t>(start_pos), tokens, n);
}

bool glimmer_engine_suffix_batch_has_match(const GlimmerEngine* eng,
                                           uint32_t B, const uint32_t* slot_ids) {
    if (!eng || !eng->opts.use_suffix || !slot_ids) return false;
    for (uint32_t i = 0u; i < B; ++i) {
        const uint32_t s = slot_ids[i];
        if (s < eng->suffix_indices.size()) {
            const sparkles::SuffixMatch sm = eng->suffix_indices[s].lookup(6);
            if ((sm.count >= 6 && sm.match_len >= 4) || (sm.match_len >= 6 && sm.count >= 2)) {
                return true;
            }
        }
    }
    return false;
}

bool glimmer_engine_spec_step_slot0(GlimmerEngine* eng,
                                    int32_t cur_tok,
                                    uint32_t max_emit,
                                    bool allow_block_spec,
                                    std::vector<int32_t>& emitted_out,
                                    uint64_t* out_drafted,
                                    uint64_t* out_accepted,
                                    const GlimmerSamplingParams* sampling,
                                    bool ignore_eos,
                                    GlimmerSpecTiming* out_timing) {
    emitted_out.clear();
    if (out_drafted)  *out_drafted  = 0ull;
    if (out_accepted) *out_accepted = 0ull;
    if (out_timing)   *out_timing   = GlimmerSpecTiming{};
    if (!eng || max_emit == 0u) return false;

    const uint32_t pos0 = eng->h_session_pos[0];
    if (pos0 >= eng->opts.max_ctx) return false;

    const bool can_df2 =
        allow_block_spec &&
        glimmer_engine_dflash2_slot_valid(eng, 0u) &&
        (eng->df2_draft_len > 0u) &&
        (eng->df2_max_verify_rows >= 2u) &&
        (max_emit >= 2u) &&
        (pos0 + 2u <= eng->opts.max_ctx);

    if (!can_df2) {
        const uint32_t slot0 = 0u;
        int32_t out_tok = 0;
        if (!glimmer_engine_decode_slots(eng, 1u, &slot0, &cur_tok, sampling, &out_tok)) {
            return false;
        }
        emitted_out.push_back(out_tok);
        return true;
    }

    const uint32_t max_k_emit = max_emit - 1u;
    const uint32_t max_k_ctx  = eng->opts.max_ctx - pos0 - 1u;
    const uint32_t max_k_buf  = eng->df2_max_verify_rows - 1u;
    const uint32_t K_eff      = std::min({eng->df2_draft_len, max_k_emit, max_k_ctx, max_k_buf});

    if (sampling != nullptr && sampling->presence_reset && eng->d_seen_masks && eng->mask_words > 0u) {
        if (cudaMemsetAsync(eng->d_seen_masks, 0,
                            (size_t)eng->mask_words * sizeof(uint32_t), eng->stream) != cudaSuccess) {
            return false;
        }
    }

    /* Record committed cur_tok at pos0 in SuffixIndex before probing */
    record_session_tokens(eng, 0u, pos0, &cur_tok, 1u);

    const GlimmerSamplingParams sp_check = sampling ? *sampling : GlimmerSamplingParams{};
    const bool has_penalties = (sp_check.presence_penalty != 0.0f) || sp_check.presence_reset;
    const bool is_greedy_no_pen = glimmer_can_use_q2_greedy_screen(
        sp_check.temperature,
        /*need_logprobs=*/false,
        /*echo=*/false,
        /*has_logit_bias=*/false,
        has_penalties);

    /* 1. Hybrid Draft: probe CPU SuffixIndex first (~0.02 ms); on a strong match (>=6 tokens with
     *    match_len>=4, or high-confidence match_len>=6), skip DFlash-2 draft completely! */
    const auto t_draft0 = out_timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    int32_t  h_drafts[GLIMMER_DFLASH2_MAX_DRAFT]{};
    uint32_t K_run       = K_eff;
    bool     used_suffix = false;

    if (eng->opts.use_suffix && is_greedy_no_pen && !eng->suffix_indices.empty()) {
        const sparkles::SuffixMatch sm = eng->suffix_indices[0].lookup(static_cast<int>(K_eff));
        const bool strong_match = (sm.count >= 6 && sm.match_len >= 4) ||
                                  (sm.match_len >= 6 && sm.count >= 2);
        if (strong_match) {
            K_run = std::min(static_cast<uint32_t>(sm.count), K_eff);
            for (uint32_t i = 0u; i < K_run; ++i) {
                h_drafts[i] = sm.tokens[i];
            }
            used_suffix = true;
        }
    }

    if (!used_suffix) {
        const GlimmerDFlash2TargetRef tref = build_dflash2_target_ref(eng);
        if (!eng->dflash2->draft_block(
                /*sess=*/0u, cur_tok, (int64_t)pos0,
                /*d_new_taps=*/nullptr, /*num_new_taps=*/0u, /*taps_start_pos=*/0,
                tref, sampling,
                eng->d_seen_masks, eng->mask_words,
                h_drafts, /*h_out_draft_probs=*/nullptr,
                /*out_num_draft=*/nullptr, /*d_out_dists=*/nullptr,
                eng->stream)) {
            return false;
        }
    }
    if (out_timing) {
        out_timing->draft_ms    = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_draft0).count();
        out_timing->used_suffix = used_suffix;
    }

    const uint32_t W = K_run + 1u;
    const bool use_q2_verify = eng->q2_ready && (W <= eng->q2_max_T) && is_greedy_no_pen;

    const uint32_t W_graph = default_verify_graph_w(eng);
    const bool use_verify_graph =
        use_q2_verify &&
        eng->opts.use_cuda_graph &&
        (W_graph >= W) &&
        (pos0 + W_graph <= eng->opts.max_ctx) &&
        ensure_verify_graph(eng, W_graph);

    const uint32_t map_end_pos = use_verify_graph ? (pos0 + W_graph) : (pos0 + W);
    if (!eng->ensure_session_kv_mapped(0u, map_end_pos, eng->stream)) return false;

    /* 2. Single target verification forward pass on W = K_run + 1 tokens [cur_tok, draft_0..K_run-1].
     *    On greedy Q2 verify, replays the pre-captured device-parameterized CUDA Graph (1 launch!). */
    const auto t_ver0 = out_timing ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    int32_t h_ver_toks[GLIMMER_DFLASH2_MAX_BLOCK]{};
    h_ver_toks[0] = cur_tok;
    for (uint32_t i = 0u; i < K_run; ++i) {
        h_ver_toks[1u + i] = h_drafts[i];
    }

    const uint32_t swa_layer_stride = eng->df2_max_verify_rows * eng->cfg.kv_dim();
    if (use_verify_graph) {
        for (uint32_t i = W; i < W_graph; ++i) {
            h_ver_toks[i] = cur_tok;
        }
        if (cudaMemcpyAsync(eng->d_verify_toks, h_ver_toks, (size_t)W_graph * sizeof(int32_t),
                            cudaMemcpyHostToDevice, eng->stream) != cudaSuccess ||
            cudaMemcpyAsync(eng->d_verify_pos0, &pos0, sizeof(uint32_t),
                            cudaMemcpyHostToDevice, eng->stream) != cudaSuccess ||
            cudaGraphLaunch(eng->decode_graphs.verify_q2[W_graph].exec, eng->stream) != cudaSuccess) {
            return false;
        }
    } else {
        if (cudaMemcpyAsync(eng->d_tok_in, h_ver_toks, (size_t)W * sizeof(int32_t),
                            cudaMemcpyHostToDevice, eng->stream) != cudaSuccess) {
            return false;
        }
        if (!forward_trunk(eng, W, /*is_prefill=*/true, /*sess_prefill=*/0u, pos0, 0u,
                           /*debug_layers=*/false, eng->stream, /*fixed_graph_splits=*/false,
                           eng->d_df2_taps, /*tap_row_skip=*/0u,
                           eng->d_df2_spec_swa_k, eng->d_df2_spec_swa_v, swa_layer_stride)) {
            return false;
        }
    }

    /* 3. Lossless GPU verification:
     *    - Fast exact 2-Stage Q2 Greedy lm_head when greedy & no penalties (already executed inside
     *      verify_q2 graph when use_verify_graph is true!)
     *    - Full exact lm_head + Leviathan rejection/residual sampling when stochastic or penalties active. */
    const uint32_t slot0 = 0u;
    GlimmerDFlash2VerifyResult vres{};
    if (use_q2_verify) {
        if (!verify_greedy_q2_dflash2(eng, /*B=*/1u, K_run, h_drafts, &slot0,
                                      /*ignore_eos_mask=*/nullptr, ignore_eos, &vres,
                                      /*skip_lm_head_run=*/use_verify_graph)) {
            return false;
        }
    } else {
        if (!compute_logits_from_hidden(eng, eng->d_x, eng->d_df2_verify_logits, W, false, eng->stream)) {
            return false;
        }

        const int32_t  dummy_eos = -1;
        const int32_t* eos_ptr   = (ignore_eos || eng->cfg.eos_token_ids.empty())
                                       ? &dummy_eos
                                       : eng->cfg.eos_token_ids.data();
        const uint32_t num_eos   = ignore_eos ? 0u : (uint32_t)eng->cfg.eos_token_ids.size();

        if (!eng->dflash2->verify_and_accept(
                /*B=*/1u, K_run, eng->d_df2_verify_logits, h_drafts,
                /*d_draft_dists=*/nullptr, sampling,
                eng->d_seen_masks, &slot0, eng->mask_words,
                eos_ptr, num_eos, &vres, eng->stream)) {
            return false;
        }
    }

    /* 4. Commit ONLY the accepted n_emit = n_accepted + 1 tokens to SWA KV & DFlash-2 context ring */
    const uint32_t n_emit = std::min(vres.n_accepted + 1u, W);
    commit_deferred_swa_kv(eng, 0u, pos0, /*row_offset=*/0u, n_emit, swa_layer_stride, eng->stream);

    if (!eng->dflash2->commit_target_taps(0u, eng->d_df2_taps, n_emit, (int64_t)pos0, eng->stream)) {
        return false;
    }

    /* Keep slot-0 last logits synchronized when full logits were computed */
    if (!use_q2_verify) {
        const size_t V = eng->cfg.vocab_size;
        (void)cudaMemcpyAsync(eng->d_logits,
                              eng->d_df2_verify_logits + (size_t)(n_emit - 1u) * V,
                              V * sizeof(float), cudaMemcpyDeviceToDevice, eng->stream);
    }

    if (vres.n_accepted > 0u) {
        record_session_tokens(eng, 0u, pos0 + 1u, vres.emitted_tokens, vres.n_accepted);
    }
    if (used_suffix) {
        eng->suffix_hits.fetch_add(1ull, std::memory_order_relaxed);
        eng->suffix_accepted.fetch_add((uint64_t)vres.n_accepted, std::memory_order_relaxed);
    }

    eng->h_session_pos[0]      = pos0 + n_emit;
    eng->dflash2_ctx_pos[0]    = pos0 + n_emit;
    eng->dflash2_slot_valid[0] = 1u;

    if (out_timing) {
        (void)cudaStreamSynchronize(eng->stream);
        out_timing->verify_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_ver0).count();
    }

    emitted_out.resize(n_emit);
    for (uint32_t i = 0u; i < n_emit; ++i) {
        emitted_out[i] = vres.emitted_tokens[i];
    }
    if (out_drafted)  *out_drafted  = K_run;
    if (out_accepted) *out_accepted = vres.n_accepted;
    return true;
}

bool glimmer_engine_spec_step_batch(GlimmerEngine* eng,
                                    uint32_t B,
                                    const uint32_t* slot_ids,
                                    const int32_t* input_tokens,
                                    const uint32_t* max_emit_per_slot,
                                    bool allow_block_spec,
                                    int32_t* out_tokens_stride8,
                                    uint32_t* out_counts,
                                    uint64_t* out_drafted,
                                    uint64_t* out_accepted,
                                    bool* out_ran_block_verify,
                                    const GlimmerSamplingParams* sampling_params,
                                    const uint8_t* ignore_eos_mask) {
    if (out_drafted)          *out_drafted          = 0ull;
    if (out_accepted)         *out_accepted         = 0ull;
    if (out_ran_block_verify) *out_ran_block_verify = false;
    if (!eng || B == 0u || B > eng->opts.max_batch ||
        !slot_ids || !input_tokens || !out_tokens_stride8 || !out_counts) {
        return false;
    }

    uint32_t K_eff = 0u;
    bool can_batch = allow_block_spec && eng->dflash2_loaded() &&
                     (B <= eng->df2_batch_cap) && (eng->df2_draft_len > 0u) &&
                     (eng->df2_max_verify_rows >= B * 2u);
    std::vector<uint32_t> h_start_pos(B, 0u);
    std::vector<int64_t>  h_prefix_lens(B, 0);

    if (can_batch) {
        K_eff = std::min({eng->df2_draft_len, 7u, (eng->df2_max_verify_rows / B) - 1u});
        for (uint32_t b = 0u; b < B; ++b) {
            const uint32_t s = slot_ids[b];
            if (s >= eng->opts.max_batch) return false;
            const uint32_t pos = eng->h_session_pos[s];
            if (pos >= eng->opts.max_ctx) return false;
            h_start_pos[b]   = pos;
            h_prefix_lens[b] = (int64_t)pos;

            if (!glimmer_engine_dflash2_slot_valid(eng, s)) {
                can_batch = false;
                break;
            }
            const uint32_t rem_ctx  = eng->opts.max_ctx - pos;
            const uint32_t rem_emit = max_emit_per_slot ? max_emit_per_slot[b] : 8u;
            const uint32_t cap_emit = std::min({rem_ctx, rem_emit, 8u});
            if (cap_emit < 2u) {
                can_batch = false;
                break;
            }
            K_eff = std::min(K_eff, cap_emit - 1u);
        }
        if (K_eff == 0u) can_batch = false;
    }

    if (!can_batch) {
        std::vector<int32_t> tmp_out(B, 0);
        if (!glimmer_engine_decode_slots(eng, B, slot_ids, input_tokens, sampling_params, tmp_out.data())) {
            return false;
        }
        for (uint32_t b = 0u; b < B; ++b) {
            out_tokens_stride8[(size_t)b * 8u] = tmp_out[b];
            out_counts[b]                      = 1u;
        }
        return true;
    }

    const uint32_t W = K_eff + 1u;
    const uint32_t M = B * W;
    for (uint32_t b = 0u; b < B; ++b) {
        if (!eng->ensure_session_kv_mapped(slot_ids[b], h_start_pos[b] + W, eng->stream)) {
            return false;
        }
        if (sampling_params != nullptr && sampling_params[b].presence_reset &&
            eng->d_seen_masks && eng->mask_words > 0u) {
            if (cudaMemsetAsync(eng->d_seen_masks + (size_t)slot_ids[b] * eng->mask_words,
                                0, (size_t)eng->mask_words * sizeof(uint32_t), eng->stream) != cudaSuccess) {
                return false;
            }
        }
    }

    /* 1. Batched DFlash-2 draft pass across all B active slots */
    const uint32_t full_num_draft = eng->dflash2->config().num_draft();
    std::vector<int32_t> h_drafts_full((size_t)B * full_num_draft, 0);
    const GlimmerDFlash2TargetRef tref = build_dflash2_target_ref(eng);
    if (!eng->dflash2->draft_block_batch(
            B, slot_ids, input_tokens, h_prefix_lens.data(), tref,
            sampling_params, eng->d_seen_masks, eng->mask_words,
            h_drafts_full.data(), /*h_out_draft_probs=*/nullptr,
            /*d_out_dists=*/nullptr, eng->stream)) {
        return false;
    }

    /* Pack draft tokens [B, K_eff], verify inputs [B, W], and verify positions [B, W] */
    std::vector<int32_t>  h_drafts_packed((size_t)B * K_eff, 0);
    std::vector<int32_t>  h_ver_toks(M, 0);
    std::vector<uint32_t> h_ver_pos(M, 0u);
    for (uint32_t b = 0u; b < B; ++b) {
        h_ver_toks[(size_t)b * W] = input_tokens[b];
        h_ver_pos[(size_t)b * W]  = h_start_pos[b];
        for (uint32_t s = 0u; s < K_eff; ++s) {
            const int32_t dt = h_drafts_full[(size_t)b * full_num_draft + s];
            h_drafts_packed[(size_t)b * K_eff + s] = dt;
            h_ver_toks[(size_t)b * W + 1u + s]     = dt;
            h_ver_pos[(size_t)b * W + 1u + s]      = h_start_pos[b] + 1u + s;
        }
    }

    if (cudaMemcpyAsync(eng->d_tok_in, h_ver_toks.data(), (size_t)M * sizeof(int32_t),
                        cudaMemcpyHostToDevice, eng->stream) != cudaSuccess ||
        cudaMemcpyAsync(eng->d_pos_in, h_ver_pos.data(), (size_t)M * sizeof(uint32_t),
                        cudaMemcpyHostToDevice, eng->stream) != cudaSuccess) {
        return false;
    }

    const GlimmerDFlash2DraftDist* d_dists_for_verify = eng->dflash2->draft_dists_dev();
    if (B > 1u && K_eff < full_num_draft && eng->d_df2_packed_dists && d_dists_for_verify) {
        const size_t dst_pitch = (size_t)K_eff * sizeof(GlimmerDFlash2DraftDist);
        const size_t src_pitch = (size_t)full_num_draft * sizeof(GlimmerDFlash2DraftDist);
        if (cudaMemcpy2DAsync(eng->d_df2_packed_dists, dst_pitch,
                              d_dists_for_verify, src_pitch,
                              dst_pitch, B, cudaMemcpyDeviceToDevice, eng->stream) != cudaSuccess) {
            return false;
        }
        d_dists_for_verify = eng->d_df2_packed_dists;
    }

    /* 2. Single batched target forward pass across all M = B * W tokens (1x dense weight read!) */
    const uint32_t swa_layer_stride = eng->df2_max_verify_rows * eng->cfg.kv_dim();
    if (!forward_trunk(eng, M, /*is_prefill=*/true, /*sess_prefill=*/slot_ids[0], 0u, 0u,
                       /*debug_layers=*/false, eng->stream, /*fixed_graph_splits=*/false,
                       eng->d_df2_taps, /*tap_row_skip=*/0u,
                       eng->d_df2_spec_swa_k, eng->d_df2_spec_swa_v, swa_layer_stride,
                       /*verify_batch_B=*/B, slot_ids, h_start_pos.data())) {
        return false;
    }

    bool use_q2_batch = eng->q2_ready && (M <= eng->q2_max_T);
    if (use_q2_batch && sampling_params != nullptr) {
        for (uint32_t b = 0u; b < B; ++b) {
            const bool has_pen = (sampling_params[b].presence_penalty != 0.0f) || sampling_params[b].presence_reset;
            if (!glimmer_can_use_q2_greedy_screen(sampling_params[b].temperature,
                                                  /*need_logprobs=*/false,
                                                  /*echo=*/false,
                                                  /*has_logit_bias=*/false,
                                                  has_pen)) {
                use_q2_batch = false;
                break;
            }
        }
    }

    /* 3. Lossless GPU verification across all B slots */
    std::vector<GlimmerDFlash2VerifyResult> h_results(B);
    const size_t V = eng->cfg.vocab_size;

    if (use_q2_batch) {
        if (!verify_greedy_q2_dflash2(eng, B, K_eff, h_drafts_packed.data(), slot_ids,
                                      ignore_eos_mask, /*single_ignore_eos=*/false, h_results.data())) {
            return false;
        }
    } else {
        if (!compute_logits_from_hidden(eng, eng->d_x, eng->d_df2_verify_logits, M, false, eng->stream)) {
            return false;
        }

        bool any_ignore_eos = false;
        bool all_ignore_eos = (ignore_eos_mask != nullptr);
        if (ignore_eos_mask != nullptr) {
            for (uint32_t b = 0u; b < B; ++b) {
                if (ignore_eos_mask[b] != 0u) any_ignore_eos = true;
                else                          all_ignore_eos = false;
            }
        }

        const int32_t dummy_eos = -1;
        if (!any_ignore_eos || all_ignore_eos) {
            const int32_t* eos_ptr = (all_ignore_eos || eng->cfg.eos_token_ids.empty())
                                         ? &dummy_eos
                                         : eng->cfg.eos_token_ids.data();
            const uint32_t num_eos = all_ignore_eos ? 0u : (uint32_t)eng->cfg.eos_token_ids.size();
            if (!eng->dflash2->verify_and_accept(
                    B, K_eff, eng->d_df2_verify_logits, h_drafts_packed.data(),
                    d_dists_for_verify, sampling_params,
                    eng->d_seen_masks, slot_ids, eng->mask_words,
                    eos_ptr, num_eos, h_results.data(), eng->stream)) {
                return false;
            }
        } else {
            /* Mixed ignore_eos batch: verify each slot slice with its own EOS policy */
            for (uint32_t b = 0u; b < B; ++b) {
                const bool ign = (ignore_eos_mask[b] != 0u);
                const int32_t* eos_ptr = (ign || eng->cfg.eos_token_ids.empty())
                                             ? &dummy_eos
                                             : eng->cfg.eos_token_ids.data();
                const uint32_t num_eos = ign ? 0u : (uint32_t)eng->cfg.eos_token_ids.size();
                if (!eng->dflash2->verify_and_accept(
                        1u, K_eff,
                        eng->d_df2_verify_logits + (size_t)b * W * V,
                        h_drafts_packed.data() + (size_t)b * K_eff,
                        d_dists_for_verify ? (d_dists_for_verify + (size_t)b * K_eff) : nullptr,
                        sampling_params ? &sampling_params[b] : nullptr,
                        eng->d_seen_masks, &slot_ids[b], eng->mask_words,
                        eos_ptr, num_eos, &h_results[b], eng->stream)) {
                    return false;
                }
            }
        }
    }

    /* 4. Commit accepted SWA KV + DFlash-2 context taps per slot & emit results */
    const size_t tap_cols = (size_t)eng->dflash2->config().num_taps() * eng->cfg.hidden_size;
    uint64_t total_drafted  = 0ull;
    uint64_t total_accepted = 0ull;

    for (uint32_t b = 0u; b < B; ++b) {
        const uint32_t s      = slot_ids[b];
        const uint32_t n_emit = std::min(h_results[b].n_accepted + 1u, W);

        commit_deferred_swa_kv(eng, s, h_start_pos[b], b * W, n_emit, swa_layer_stride, eng->stream);
        if (!eng->dflash2->commit_target_taps(
                s, eng->d_df2_taps + (size_t)(b * W) * tap_cols,
                n_emit, (int64_t)h_start_pos[b], eng->stream)) {
            return false;
        }

        if (!use_q2_batch) {
            (void)cudaMemcpyAsync(eng->d_logits + (size_t)s * V,
                                  eng->d_df2_verify_logits + (size_t)(b * W + n_emit - 1u) * V,
                                  V * sizeof(float), cudaMemcpyDeviceToDevice, eng->stream);
        }

        eng->h_session_pos[s]      = h_start_pos[b] + n_emit;
        eng->dflash2_ctx_pos[s]    = h_start_pos[b] + n_emit;
        eng->dflash2_slot_valid[s] = 1u;

        record_session_tokens(eng, s, h_start_pos[b], &input_tokens[b], 1u);
        if (h_results[b].n_accepted > 0u) {
            record_session_tokens(eng, s, h_start_pos[b] + 1u,
                                  h_results[b].emitted_tokens, h_results[b].n_accepted);
        }

        out_counts[b] = n_emit;
        for (uint32_t k = 0u; k < n_emit; ++k) {
            out_tokens_stride8[(size_t)b * 8u + k] = h_results[b].emitted_tokens[k];
        }
        total_drafted  += K_eff;
        total_accepted += h_results[b].n_accepted;
    }

    if (out_drafted)          *out_drafted          = total_drafted;
    if (out_accepted)         *out_accepted         = total_accepted;
    if (out_ran_block_verify) *out_ran_block_verify = true;
    return true;
}
