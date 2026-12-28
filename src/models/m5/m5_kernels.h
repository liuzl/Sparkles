#pragma once
/*
 * Pure Host Kernel Launcher Declarations for Mistral 5 (Nano & Flash — NemotronShortcut).
 *
 * ZERO __device__ / __global__ definitions in this header so host-only TUs
 * (m5_engine.cu, m5_mtp.cu, test_m5_parity.cu) can invoke specialized SM121
 * kernels across modular translation units without -rdc=true.
 */

#include "m5_config.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace sparkles {
namespace m5 {

/* Default deterministic seed for Wave 23A block-16 Randomized Hadamard Transform (WHT-16 / DENSEW4R1). */
constexpr uint32_t M5_WHT16_DEFAULT_SEED = 0x9E3779B9u;

/* Descriptor for a linear projection matrix supporting BF16, MXFP8, MXFP4, NVFP4, or FP8 (tensor/channel/block-128). */
struct M5LinearWeight {
    M5WeightFormat format    = M5_WEIGHT_BF16;
    uint32_t       rows      = 0u;
    uint32_t       cols      = 0u;
    const void*    data      = nullptr; /* BF16 [rows, cols], E4M3 [rows, cols], or packed E2M1 [rows, cols/2] */
    const uint8_t* scale     = nullptr; /* UE8M0 [rows, cols/32] (MXFP8/MXFP4) or E4M3 [rows, cols/16] (NVFP4) */
    const float*   scale_f32 = nullptr; /* FP32 [rows] (FP8_CHANNEL) or [ceil(rows/128), ceil(cols/128)] (FP8_BLOCK128) */
    float          scale2    = 1.0f;    /* Per-tensor FP32 scale for NVFP4 (scale_2) or FP8_TENSOR */
    /* Wave 20.1: Optional dual-resident MXFP8 companion used ONLY on compute-bound prefill (T >= 64, K % 128 == 0)
     * so bandwidth-bound decode/verify (T < 64) runs pure NVFP4 with 0 MB/step bandwidth tax while prefill &
     * prompt-logprob fidelity retain full MXFP8 precision on sensitive stem/tail Dense MLPs and gdp_out_proj. */
    const void*    prefill_mxfp8_data  = nullptr; /* Optional E4M3 [rows, cols] for T >= 64 prefill */
    const uint8_t* prefill_mxfp8_scale = nullptr; /* Optional UE8M0 [rows, cols/32] for T >= 64 prefill */
    /* Wave 23A: Block-16 Randomized Hadamard Transform (WHT-16 / DENSEW4R1) for NVFP4 weights:
     * when wht16_rht is true, W is quantized as W_rot = W * diag(s) * (1/4 H_16) along K (cols % 16 == 0)
     * and NVFP4 linear kernels fuse X_rot = X * diag(s) * (1/4 H_16) online with zero extra launches. */
    bool           wht16_rht  = false;
    uint32_t       wht16_seed = 0u;
};

/* Descriptor for stacked 512-expert routed weights [E, out, in]. */
struct M5ExpertWeights {
    M5WeightFormat format         = M5_WEIGHT_BF16;
    uint32_t       n_experts      = M5_N_EXP;
    uint32_t       latent_dim     = 0u;
    uint32_t       inter_dim      = 0u;
    const void*    up_data        = nullptr; /* [E, inter, latent] or packed [E, inter, latent/2] */
    const uint8_t* up_scale       = nullptr; /* [E, inter, latent/blk] (MXFP8/MXFP4/NVFP4) */
    const float*   up_scale_f32   = nullptr; /* [E, inter] (FP8_CHANNEL) or [E, ceil(inter/128), ceil(latent/128)] (FP8_BLOCK128) */
    const float*   up_scale2      = nullptr; /* [E] (NVFP4 scale_2 or FP8_TENSOR per-expert scale) or nullptr (1.0f) */
    const void*    down_data      = nullptr; /* [E, latent, inter] or packed [E, latent, inter/2] (or [E, inter, latent/2] if down_col_major) */
    const uint8_t* down_scale     = nullptr; /* [E, latent, inter/blk] (or [E, inter/32, latent] if down_col_major) */
    const float*   down_scale_f32 = nullptr; /* [E, latent] or [E, ceil(latent/128), ceil(inter/128)] */
    const float*   down_scale2    = nullptr; /* [E] or nullptr */
    bool           down_col_major = false;   /* True when MXFP4 down_data/down_scale are neuron-major (w2_col/s2_col) */
};

/* ============================================================================
 * 1. Core Kernels (kernels_core.cu)
 *    - Embedding gather -> Wide Residual streams (R=3)
 *    - Wide Residual read + fused RMSNorm
 *    - Wide Residual write with optional learned retention discount
 *    - Final Wide Residual readout + RMSNorm
 *    - Plain RMSNorm & Plain Residual Add (for MTP block)
 *    - Generic BF16 / MXFP8 / MXFP4 / NVFP4 GEMV (decode/verify) & GEMM (prefill)
 *    - Clamped Squared-ReLU activation
 *    - LM Head + Sampler (greedy argmax, temperature/top-k/top-p/min-p/presence)
 * ============================================================================ */

void launch_embed_to_wide_streams(
    const __nv_bfloat16* embed_table,
    const int32_t* token_ids,
    void* streams_out,      /* [T, R, H] in FP32 if residual_fp32 else BF16 */
    uint32_t T, uint32_t R, uint32_t H,
    bool residual_fp32,
    cudaStream_t stream);

/* Inject pre-encoded vision embeddings at placeholder positions inside wide streams. */
void launch_scatter_vision_to_streams(
    const __nv_bfloat16* vision_embeds, /* [N_vis, H] */
    void* streams,                      /* [T, R, H] */
    uint32_t dst_tok_offset,
    uint32_t n_vis, uint32_t R, uint32_t H,
    bool residual_fp32,
    cudaStream_t stream);

/* Fused Wide Residual Read + RMSNorm:
 *   x = sum_{k=0}^{R-1} sigmoid(read_logit[k]) * streams[t, k, :]
 *   out = RMSNorm(x, norm_w, eps) -> BF16 */
void launch_wide_read_rmsnorm(
    const void* streams,           /* [T, R, H] FP32 or BF16 */
    const float* read_logit,       /* [R] FP32 */
    const __nv_bfloat16* norm_w,   /* [H] BF16 */
    __nv_bfloat16* out,            /* [T, H] BF16 */
    uint32_t T, uint32_t R, uint32_t H,
    float eps, bool residual_fp32,
    cudaStream_t stream);

/* Wide Residual Write (in-place update of streams[T, R, H]):
 *   gamma_k = has_retention ? (1 - max_forget * sigmoid(-retention_logit[k])) : 1
 *   streams[t, k, :] = gamma_k * streams[t, k, :] + (2 * sigmoid(write_logit[k])) * update[t, :] */
void launch_wide_write(
    void* streams,                 /* [T, R, H] FP32 or BF16 */
    const __nv_bfloat16* update,   /* [T, H] BF16 */
    const float* write_logit,      /* [R] FP32 */
    const float* retention_logit,  /* [R] FP32 or nullptr */
    float max_forget,
    uint32_t T, uint32_t R, uint32_t H,
    bool residual_fp32,
    cudaStream_t stream);

/* Fused Layer-Boundary Wide Residual Write + 1 or 2 immediate Wide Read + RMSNorm(s):
 *   Updates streams[t, 0..R-1, :] in place and immediately computes out_a (and optional out_b)
 *   from the newly updated BF16 streams in registers/SMEM — eliminating 72-144 MiB DRAM re-reads
 *   per boundary on 4096t prefill and 1-2 kernel launches per boundary on decode/verify.
 *   0-ULP bit-exact to separate launch_wide_write* + launch_wide_read_rmsnorm(s)! */
void launch_wide_write_and_read_rmsnorm(
    void* streams,                       /* [T, R, H] FP32 or BF16 */
    const __nv_bfloat16* update,         /* [T, H] BF16 */
    const float* write_logit,            /* [R] FP32 */
    const float* retention_logit,        /* [R] FP32 or nullptr */
    float max_forget,
    const float* read_logit_a,           /* [R] FP32 */
    const __nv_bfloat16* norm_w_a,       /* [H] BF16 */
    __nv_bfloat16* out_a,                /* [T, H] BF16 */
    const float* read_logit_b,           /* [R] FP32 or nullptr */
    const __nv_bfloat16* norm_w_b,       /* [H] BF16 or nullptr */
    __nv_bfloat16* out_b,                /* [T, H] BF16 or nullptr */
    uint32_t T, uint32_t R, uint32_t H,
    float eps, bool residual_fp32,
    cudaStream_t stream);

void launch_wide_write_add_and_read_rmsnorm(
    void* streams,                       /* [T, R, H] FP32 or BF16 */
    const __nv_bfloat16* update_a,       /* [T, H] BF16 */
    const __nv_bfloat16* update_b,       /* [T, H] BF16 */
    const float* write_logit,            /* [R] FP32 */
    const float* retention_logit,        /* [R] FP32 or nullptr */
    float max_forget,
    const float* read_logit_a,           /* [R] FP32 */
    const __nv_bfloat16* norm_w_a,       /* [H] BF16 */
    __nv_bfloat16* out_a,                /* [T, H] BF16 */
    const float* read_logit_b,           /* [R] FP32 or nullptr */
    const __nv_bfloat16* norm_w_b,       /* [H] BF16 or nullptr */
    __nv_bfloat16* out_b,                /* [T, H] BF16 or nullptr */
    uint32_t T, uint32_t R, uint32_t H,
    float eps, bool residual_fp32,
    cudaStream_t stream);

void launch_wide_write_add_f32_and_read_rmsnorm(
    void* streams,                       /* [T, R, H] FP32 or BF16 */
    const __nv_bfloat16* update_bf16,    /* [T, H] BF16 */
    const float* update_f32,             /* [T, H] FP32 */
    const float* write_logit,            /* [R] FP32 */
    const float* retention_logit,        /* [R] FP32 or nullptr */
    float max_forget,
    const float* read_logit_a,           /* [R] FP32 */
    const __nv_bfloat16* norm_w_a,       /* [H] BF16 */
    __nv_bfloat16* out_a,                /* [T, H] BF16 */
    const float* read_logit_b,           /* [R] FP32 or nullptr */
    const __nv_bfloat16* norm_w_b,       /* [H] BF16 or nullptr */
    __nv_bfloat16* out_b,                /* [T, H] BF16 or nullptr */
    uint32_t T, uint32_t R, uint32_t H,
    float eps, bool residual_fp32,
    cudaStream_t stream);

/* Plain RMSNorm (BF16 -> BF16), used for fc2_norm, shortcut_post_norm, MTP norms. */
void launch_rmsnorm_bf16(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    __nv_bfloat16* out,
    uint32_t T, uint32_t D, float eps,
    cudaStream_t stream);

/* Plain LayerNorm (BF16 -> BF16) with weight and optional bias (used for DSA Indexer q_input_norm & k_norm). */
void launch_layernorm_bf16(
    const __nv_bfloat16* x,
    const __nv_bfloat16* w,
    const __nv_bfloat16* b,
    __nv_bfloat16* out,
    uint32_t T, uint32_t D, float eps,
    cudaStream_t stream);

/* Wave 20B: Fused LayerNorm -> MXFP8 Block-32 Quant -> SM121 TMA QMMA.SF.16832 GEMM (0-ULP bit-exact).
 * Eliminates the 24 MiB BF16 d_idx_q_in L2-evicting round-trip for DSA idx_q_proj during prefill (T >= 64). */
void launch_layernorm_linear_bf16(
    const __nv_bfloat16* x,
    const __nv_bfloat16* ln_w,
    const __nv_bfloat16* ln_b,
    const M5LinearWeight& W,
    __nv_bfloat16* y,
    __nv_bfloat16* d_ln_fallback_buf,
    uint32_t T, float eps,
    cudaStream_t stream);

/* Plain Residual Add: dst[t, i] += src[t, i] (BF16) */
void launch_add_bf16(
    __nv_bfloat16* dst,
    const __nv_bfloat16* src,
    uint32_t N,
    cudaStream_t stream);

/* Concat two RMSNorm'd tensors into [T, 2*H] for MTP eh_proj:
 *   out[t, 0..H-1]   = RMSNorm(e[t], enorm_w)
 *   out[t, H..2H-1]  = RMSNorm(h[t], hnorm_w) */
void launch_mtp_enorm_hnorm_concat(
    const __nv_bfloat16* e_in,
    const __nv_bfloat16* h_in,
    const __nv_bfloat16* enorm_w,
    const __nv_bfloat16* hnorm_w,
    __nv_bfloat16* out_2h,
    uint32_t T, uint32_t H, float eps,
    cudaStream_t stream);

/* Clamped Squared-ReLU in-place on BF16 [T, D]:
 *   x = relu(clamp * tanh(x / clamp))^2 (or relu(x)^2 if clamp <= 0). */
void launch_clamped_relu2_inplace(
    __nv_bfloat16* x,
    uint32_t N,
    float clamp_val,
    cudaStream_t stream);

/* Linear projection supporting BF16 / MXFP8 / MXFP4 / NVFP4 weights:
 *   Y[T, rows] = X[T, cols] @ W[rows, cols]^T (optional add_to_out). */
void launch_linear_bf16(
    const __nv_bfloat16* X,
    const M5LinearWeight& W,
    __nv_bfloat16* Y,
    uint32_t T,
    bool accumulate,
    cudaStream_t stream);

/* Fused Linear + Clamped Squared-ReLU projection (accumulate=false, BF16 out):
 *   Y[T, rows] = clamped_relu2(bf16(X[T, cols] @ W[rows, cols]^T), relu2_clamp)
 * Fuses clamped ReLU^2 directly into the linear epilogue for T <= 63 (all decode T=1..32
 * and verify T=2..32 CUDA Graphs, plus eager T < 8 and NVFP4 T <= 63) AND directly into the
 * SM121 MXFP8 / NVFP4 Early-TMA prefill epilogues for T >= 64 (when relu2_clamp > 0),
 * eliminating 32 kernel launches + 32 intermediate BF16 round-trips per step on Mistral 5 Nano
 * while preserving 0-ULP bit-exact BF16 rounding semantics. */
void launch_linear_bf16_relu2(
    const __nv_bfloat16* X,
    const M5LinearWeight& W,
    __nv_bfloat16* Y,
    uint32_t T,
    float relu2_clamp,
    cudaStream_t stream);

/* SM121 Tensor Core prefill linear dispatcher (kernels_prefill.cu).
 * When relu2_clamp > 0.0f and accumulate == false, fuses Clamped ReLU^2 directly into
 * MXFP8 / NVFP4 Early-TMA epilogues (0-ULP bit-exact to linear -> BF16 -> launch_clamped_relu2_inplace)
 * and cleanly falls back to launch_clamped_relu2_inplace on non-TMA formats/paths. */
bool try_launch_linear_bf16_prefill_tc(
    const __nv_bfloat16* X,
    const M5LinearWeight& W,
    __nv_bfloat16* Y,
    uint32_t T,
    bool accumulate,
    cudaStream_t stream,
    float relu2_clamp = 0.0f);

/* Thread-local prefill hint enabling 1-term NVFP4 OMMA.SF.16864 on interior layers
 * (kept false on sensitive outer layers L0-L1 / L43, decode/verify, and when
 * SPARKLES_M5_PREFILL_1TERM disables dense 1-term). */
void m5_prefill_set_nvfp4_1term_scope(bool allow);
void m5_prefill_set_moe_1term_scope(bool allow);

/* Prefill-only MXFP4 routed experts launcher with optional fused FP32->BF16 + fc2_norm
 * (0-ULP bit-exact to k_m5_f32_to_bf16_vec + launch_rmsnorm_bf16). */
bool try_launch_m5_routed_experts_mxfp4_prefill_tc_ex(
    const __nv_bfloat16* x_latent,
    const M5ExpertWeights& experts,
    const int32_t* topk_ids,
    const float* topk_weights,
    __nv_bfloat16* out_latent,
    __nv_bfloat16* mid_scratch,
    float* acc_scratch,
    uint32_t T, uint32_t top_k,
    float clamp_val,
    const __nv_bfloat16* fc2_norm_w,
    float fc2_norm_eps,
    cudaStream_t stream);

/* Fused dual-weight BF16 projection sharing one x_in read (DSA indexer wk + weights_proj):
 *   Y_k[T, W_k.rows] = X[T, cols] @ W_k^T
 *   Y_w[T, W_w.rows] = X[T, cols] @ W_w^T
 * 0-ULP bit-exact to two launch_linear_bf16 calls on T = 1..4; HMMA.16816 on T = 5..32. */
void launch_idx_wk_w_bf16(
    const __nv_bfloat16* X,
    const M5LinearWeight& W_k,
    const M5LinearWeight& W_w,
    __nv_bfloat16* Y_k,
    __nv_bfloat16* Y_w,
    uint32_t T,
    cudaStream_t stream);

/* Quantize BF16 weight matrix [rows, cols] -> NVFP4 block-16 on GPU during model load.
 * When wht16_rht is true (cols % 16 == 0), fuses block-16 WHT-16 (W * diag(s) * (1/4 H_16))
 * in FP32 registers directly before MSE-optimal NVFP4 quantization (zero extra VRAM/BF16 rounding). */
void launch_quantize_bf16_to_nvfp4(
    const __nv_bfloat16* src,
    uint8_t* dst_packed,   /* [rows, cols/2] */
    uint8_t* dst_scale,    /* [rows, cols/16] E4M3 */
    float* dst_scale2,     /* [1] FP32 global scale_2 */
    uint32_t rows, uint32_t cols,
    cudaStream_t stream,
    bool wht16_rht = false,
    uint32_t wht16_seed = 0u);

/* Dequantize single 2D FP8 / MXFP8 matrix [src_rows, src_cols] -> BF16 (optionally transposed
 * into [src_cols, src_rows]) for streaming low-peak-RAM FP8/MXFP8 -> NVFP4 quantization. */
void launch_dequant_fp8_to_bf16(
    const uint8_t* src_e4m3,
    M5WeightFormat fmt,
    const uint8_t* scale_u8,   /* MXFP8 UE8M0 [src_rows, src_cols/32] */
    const float* scale_f32,    /* FP8_CHANNEL [src_rows] or FP8_BLOCK128 [ceil(src_rows/128), ceil(src_cols/128)] */
    float scale_tensor,        /* FP8_TENSOR scalar scale */
    __nv_bfloat16* dst_bf16,
    uint32_t src_rows, uint32_t src_cols,
    bool transpose,
    cudaStream_t stream);

/* Transpose 2D BF16 matrix [src_rows, src_cols] -> [src_cols, src_rows] on GPU. */
void launch_transpose_bf16(
    const __nv_bfloat16* src,
    __nv_bfloat16* dst,
    uint32_t src_rows, uint32_t src_cols,
    cudaStream_t stream);

/* LM head projection: hidden [B, H] -> logits [B, V] FP32 */
void launch_lm_head_fp32(
    const __nv_bfloat16* hidden,
    const M5LinearWeight& lm_head,
    float* logits_fp32,
    uint32_t B,
    cudaStream_t stream);

/* Fused greedy argmax / full stochastic sampler (temperature, top_k, top_p, min_p, presence_penalty)
 * on [B, V] FP32 logits. Optional d_seen_masks has layout [max_batch, mask_words] (1 bit per token). */
void launch_sample_tokens(
    const float* logits_fp32,
    uint32_t B, uint32_t V,
    const M5SamplingParams* d_params,
    int32_t* d_out_tokens,
    cudaStream_t stream,
    uint32_t* d_seen_masks = nullptr,
    const uint32_t* d_slot_ids = nullptr,
    uint32_t mask_words = 0u);

/* Exact filtered probability distribution p[V] (temperature + presence_penalty + top_k + min_p + top_p). */
void launch_compute_filtered_probs(
    const float* logits_fp32,
    uint32_t V,
    const M5SamplingParams* d_param,
    const uint32_t* d_seen_mask,
    float* d_probs_out,
    cudaStream_t stream);

/* Exact inverse-CDF categorical sample from unnormalized/normalized probs[V]. */
void launch_sample_from_probs(
    const float* probs_fp32,
    uint32_t V,
    uint64_t seed, uint64_t counter, uint32_t salt,
    uint32_t* d_seen_mask,
    int32_t* d_out_tok,
    cudaStream_t stream);

/* Lossless speculative rejection residual: res[i] = max(0, p[i] - q[i]), out_sum[0] = sum(res). */
void launch_spec_residual_probs(
    const float* p_probs,
    const float* q_probs,
    uint32_t V,
    float* d_res_probs,
    float* d_res_sum,
    cudaStream_t stream);

/* Mark a single emitted token ID in a slot's seen bitmask [mask_words]. */
void launch_mark_seen_token(
    uint32_t* d_seen_mask,
    uint32_t V,
    int32_t tok_id,
    cudaStream_t stream);

/* Apply per-slot allowed-token vocab bitmasks in-place on [B, V] FP32 logits before sampling.
 * For each batch row b in [0, B), slot = d_slot_ids ? d_slot_ids[b] : b:
 * if d_mask_active[slot] != 0, sets logits[b*V + v] = -INFINITY wherever bit v of
 * d_vocab_masks[slot * mask_words] is 0. Zero DRAM work on inactive slots. */
void launch_apply_vocab_bitmask(
    float* d_logits_fp32,
    const uint32_t* d_vocab_masks,
    const uint8_t* d_mask_active,
    const uint32_t* d_slot_ids,
    uint32_t B, uint32_t V, uint32_t mask_words,
    cudaStream_t stream);

/* ============================================================================
 * 2. Gated DeltaProduct (GDP) Kernels (kernels_gdp.cu)
 *    - 3 Householder updates per token
 *    - Causal depthwise conv1d (k=4) + SiLU on packed [V(3x), K(3x), Q(1x)]
 *    - L2 normalization on Q and K (rsqrt(sum + 1e-6))
 *    - Softplus log-decay: -exp(A_log) * softplus(a + dt_bias) (optional clamp)
 *    - 3-step delta recurrence on FP32 state [slot, H_v, D_k=128, D_v=64]
 *    - Mamba2-style RMSNormGated: RMSNorm_group(out * silu(gate)) * norm_w
 * ============================================================================ */

/* Single-slot sequential prefill for T tokens on one GDP layer (updates conv & ssm state). */
void launch_gdp_prefill(
    const __nv_bfloat16* proj_all,  /* [T, in_proj_dim] packed [gate, V(3), K(3), Q, beta(3), a] */
    const __nv_bfloat16* conv_w,    /* [conv_dim, conv_k] */
    const float* A_log,             /* [n_heads] */
    const float* dt_bias,           /* [n_heads] */
    const __nv_bfloat16* norm_w,    /* [value_dim] */
    __nv_bfloat16* conv_state,      /* [conv_dim, conv_k - 1] in/out */
    float* ssm_state,               /* [n_heads, key_head_dim, head_dim] FP32 in/out */
    __nv_bfloat16* out_normed,      /* [T, value_dim] -> feed to out_proj */
    uint32_t T,
    uint32_t n_heads, uint32_t key_head_dim, uint32_t head_dim,
    uint32_t conv_k, uint32_t num_householder,
    float norm_eps, bool has_g_clamp, float g_clamp_val,
    cudaStream_t stream);

/* Batched decode/verify step for B active slots (K_step tokens per slot, K_step >= 1).
 * For K_step == 1 (standard decode), updates conv_state[slot] & ssm_state[slot] in place.
 * For K_step > 1 (MTP verify), advances step-by-step and snapshots intermediate states
 * if snapshot_ssm_states != nullptr so rejected draft tokens roll back cleanly. */
void launch_gdp_decode_batch(
    const __nv_bfloat16* proj_all,  /* [B * K_step, in_proj_dim] */
    const __nv_bfloat16* conv_w,    /* [conv_dim, conv_k] */
    const float* A_log,             /* [n_heads] */
    const float* dt_bias,           /* [n_heads] */
    const __nv_bfloat16* norm_w,    /* [value_dim] */
    __nv_bfloat16* conv_state_pool, /* [max_batch, conv_dim, conv_k - 1] */
    float* ssm_state_pool,          /* [max_batch, n_heads, key_head_dim, head_dim] */
    const uint32_t* d_slot_ids,     /* [B] */
    __nv_bfloat16* out_normed,      /* [B * K_step, value_dim] */
    uint32_t B, uint32_t K_step,
    uint32_t n_heads, uint32_t key_head_dim, uint32_t head_dim,
    uint32_t conv_k, uint32_t num_householder,
    float norm_eps, bool has_g_clamp, float g_clamp_val,
    cudaStream_t stream);

/* ============================================================================
 * 3. NoPE MQA + SDSA Paged Attention Kernels (kernels_attn.cu)
 *    - Write K/V (single KV head, D=256) into paged KV pool (BF16 or FP8-G32)
 *    - Write 128-dim SDSA indexer K into paged indexer pool
 *    - SDSA Top-K selection (exact dot-product scores + Top-K <= 2048 indices)
 *    - Causal prefill FlashAttention-2 (dense or SDSA Top-K sparse)
 *    - Batched paged decode attention (dense or SDSA Top-K sparse)
 * ============================================================================ */

/* Write T tokens of K, V (and optional SDSA indexer K) into paged KV pool for one slot. */
void launch_kv_write_prefill(
    const __nv_bfloat16* k_in,        /* [T, head_dim] */
    const __nv_bfloat16* v_in,        /* [T, head_dim] */
    const __nv_bfloat16* idx_k_in,    /* [T, index_dim] or nullptr */
    void* k_cache_pool,               /* [num_pages, page_tokens, head_dim] BF16 or FP8 */
    void* v_cache_pool,               /* [num_pages, page_tokens, head_dim] BF16 or FP8 */
    float* k_scale_pool,              /* [num_pages, page_tokens, head_dim/32] if kv_fp8 else nullptr */
    float* v_scale_pool,              /* [num_pages, page_tokens, head_dim/32] if kv_fp8 else nullptr */
    __nv_bfloat16* idx_k_pool,        /* [num_pages, page_tokens, index_dim] or nullptr */
    const int32_t* page_table,        /* [max_pages_per_seq] */
    uint32_t start_pos, uint32_t T,
    uint32_t page_tokens, uint32_t head_dim, uint32_t index_dim,
    bool kv_fp8,
    cudaStream_t stream);

/* Batched write for B slots at per-slot positions pos[b] (decode / verify). */
void launch_kv_write_decode_batch(
    const __nv_bfloat16* k_in,        /* [B, head_dim] */
    const __nv_bfloat16* v_in,        /* [B, head_dim] */
    const __nv_bfloat16* idx_k_in,    /* [B, index_dim] or nullptr */
    void* k_cache_pool,
    void* v_cache_pool,
    float* k_scale_pool,
    float* v_scale_pool,
    __nv_bfloat16* idx_k_pool,
    const int32_t* page_tables,       /* [max_batch, max_pages_per_seq] */
    const uint32_t* d_slot_ids,       /* [B] */
    const uint32_t* d_positions,      /* [B] */
    uint32_t B, uint32_t max_pages_per_seq,
    uint32_t page_tokens, uint32_t head_dim, uint32_t index_dim,
    bool kv_fp8,
    cudaStream_t stream);

/* Compute SDSA / multi-head DSA indexer Top-K key positions for T query rows of one slot.
 * Single-head (index_n_heads == 1, idx_w == nullptr): score(t,s) = q[t] . k[s].
 * Multi-head DSA (idx_w != nullptr): score(t,s) = sum_h max(q[t,h] . k[s], 0) * w[t,h] * scale.
 * If ctx_len <= top_k, writes -1 sentinel so attention takes the fast dense path. */
void launch_sdsa_select_topk(
    const __nv_bfloat16* idx_q,       /* [T, index_n_heads * index_dim] */
    const __nv_bfloat16* idx_k_pool,  /* [num_pages, page_tokens, index_dim] */
    const int32_t* page_table,        /* [max_pages_per_seq] */
    uint32_t start_pos, uint32_t T,
    uint32_t page_tokens, uint32_t index_dim, uint32_t top_k,
    float* d_score_scratch,           /* [T, max_ctx] FP32 scratch */
    int32_t* d_topk_indices,          /* [T, top_k] int32 output key positions */
    int32_t* d_valid_counts,          /* [T] int32 valid selected counts */
    cudaStream_t stream,
    const __nv_bfloat16* idx_w = nullptr, /* [T, index_n_heads] or nullptr */
    uint32_t index_n_heads = 1u);

/* Causal NoPE MQA Prefill Attention (supports both dense & SDSA Top-K sparse, BF16 & FP8-G32 KV). */
void launch_nope_mqa_prefill(
    const __nv_bfloat16* q_in,        /* [T, n_heads, head_dim] */
    const void* k_cache_pool,
    const void* v_cache_pool,
    const float* k_scale_pool,
    const float* v_scale_pool,
    const int32_t* page_table,
    const int32_t* d_topk_indices,    /* [T, top_k] or nullptr for dense */
    const int32_t* d_valid_counts,    /* [T] or nullptr for dense */
    __nv_bfloat16* out,               /* [T, n_heads, head_dim] */
    uint32_t start_pos, uint32_t T,
    uint32_t n_heads, uint32_t head_dim,
    uint32_t page_tokens, uint32_t top_k,
    float scale, bool kv_fp8,
    cudaStream_t stream);

/* Batched NoPE MQA Paged Decode Attention for B slots (supports dense & SDSA Top-K sparse). */
void launch_nope_mqa_decode_batch(
    const __nv_bfloat16* q_in,        /* [B, n_heads, head_dim] */
    const void* k_cache_pool,
    const void* v_cache_pool,
    const float* k_scale_pool,
    const float* v_scale_pool,
    const int32_t* page_tables,       /* [max_batch, max_pages_per_seq] */
    const uint32_t* d_slot_ids,       /* [B] */
    const uint32_t* d_seq_lens,       /* [B] inclusive (pos + 1) */
    const int32_t* d_topk_indices,    /* [B, top_k] or nullptr for dense */
    const int32_t* d_valid_counts,    /* [B] or nullptr for dense */
    __nv_bfloat16* out,               /* [B, n_heads, head_dim] */
    uint32_t B, uint32_t max_pages_per_seq,
    uint32_t n_heads, uint32_t head_dim,
    uint32_t page_tokens, uint32_t top_k,
    float scale, bool kv_fp8,
    cudaStream_t stream);

/* ============================================================================
 * 4. Shortcut Latent MoE Kernels (kernels_moe.cu)
 *    - FP32 Router (gate @ x^T -> normalized sigmoid + score/logit bias -> top-10 * 3.16)
 *    - Routed experts in latent space (BF16 / MXFP8 / MXFP4 / NVFP4, ungated clamped ReLU²)
 *    - FP32 top-k sum -> BF16 -> fc2_norm -> fc2_latent_proj + shared_experts
 * ============================================================================ */

/* FP32 MoE Router:
 *   logits = x_routed @ gate_w^T  (FP32)
 *   if LOGIT bias space: topk(logits + bias), w = sigmoid(logits[topk])
 *   if SCORE bias space: scores = sigmoid(logits), topk(scores + bias), w = scores[topk]
 *   w = (w / (sum(w) + 1e-20)) * routed_scale
 *   Sorts top-k by expert id ascending for deterministic FP32 accumulation. */
void launch_m5_moe_router(
    const __nv_bfloat16* x_routed,   /* [T, H] */
    const __nv_bfloat16* gate_w,     /* [E, H] (BF16 or FP32 via gate_w_fp32) */
    const float* gate_w_fp32,        /* [E, H] FP32 or nullptr */
    const float* e_score_bias,       /* [E] FP32 or nullptr */
    int32_t* topk_ids,               /* [T, top_k] */
    float* topk_weights,             /* [T, top_k] */
    uint32_t T, uint32_t H, uint32_t E, uint32_t top_k,
    float routed_scale,
    M5RouterBiasSpace bias_space,
    cudaStream_t stream);

/* Run routed Latent MoE experts for T tokens:
 *   For each token t and route r in 0..top_k-1:
 *     up  = x_latent[t] @ W_up[e]^T
 *     act = clamped_relu2(up, clamp_val) * topk_weights[t, r]
 *     out_latent[t] += act @ W_down[e]^T   (FP32 accumulation -> BF16) */
void launch_m5_routed_experts(
    const __nv_bfloat16* x_latent,   /* [T, latent_dim] */
    const M5ExpertWeights& experts,
    const int32_t* topk_ids,         /* [T, top_k] */
    const float* topk_weights,       /* [T, top_k] */
    __nv_bfloat16* out_latent,       /* [T, latent_dim] */
    __nv_bfloat16* mid_scratch,      /* [T * top_k, inter_dim] */
    float* acc_scratch,              /* [T, latent_dim] FP32 */
    uint32_t T, uint32_t top_k,
    float clamp_val,
    cudaStream_t stream);

/* Load-time / test-time transpose of MXFP4 MoE FC2 weights & UE8M0 scales:
 *   Row-major src_w [E, latent_dim, inter_dim/2], src_s [E, latent_dim, inter_dim/32]
 *   -> Neuron-major dst_w [E, inter_dim, latent_dim/2] (byte b = low nibble d=2b, high nibble d=2b+1),
 *                   dst_s [E, inter_dim/32, latent_dim].
 * Identical byte counts (0 B extra permanent VRAM). Requires latent_dim % 64 == 0 && inter_dim % 64 == 0. */
void launch_m5_transpose_mxfp4_down_to_col(
    const uint8_t* src_w,
    const uint8_t* src_s,
    uint8_t* dst_w,
    uint8_t* dst_s,
    uint32_t n_experts,
    uint32_t latent_dim,
    uint32_t inter_dim,
    cudaStream_t stream);

} /* namespace m5 */
} /* namespace sparkles */
