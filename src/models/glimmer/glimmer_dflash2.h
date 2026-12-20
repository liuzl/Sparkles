#pragma once
/*
 * Self-Contained DFlash-2 Speculative Drafter for Muse-Glimmer-1.5-30B on SM121 (GB10).
 *
 * Implements Meta's official 5-layer DFlash-2 assistant checkpoint
 * (`Muse-Glimmer-1.5-30B-NVFP4-assistant` / `Muse-Glimmer-1.5-30B-assistant`,
 *  `DFlash2DraftModel`, `block_size = 16`, `is_causal = false`, `W4A16_NVFP4` + `BF16`):
 *   - 5-tap target feature fusion (`target_layer_ids = [1, 13, 25, 37, 49]` -> `fc` -> `hidden_norm`)
 *   - Per-session sliding-window context KV ring (`sliding_window = 2048`, 8 KV heads x 128)
 *   - Raw un-normed target `embed_tokens` lookup (`[anchor, mask_token_id, ..., mask_token_id]`)
 *   - Dynamic two-tap grouped causal convolutions (`attention_conv` & `mlp_conv`, `g = 16`, `k = 2`)
 *   - Bidirectional block-16 sliding-window 4:1 GQA attention (`q_norm`, `k_norm`, NeoX RoPE)
 *   - Shared target `lm_head` top-16 unary scoring (`output_multiplier` + `final_logit_softcapping`)
 *   - Rank-256 bilinear `candidate_selector` walk (greedy & lossless Leviathan stochastic shaping)
 *   - Lossless greedy & Leviathan rejection/residual verification for `B = 1` and batched `B >= 2`
 *
 * Pure host header (ZERO __device__ / __global__ code) so glimmer_engine.cu and
 * plain C++17 adapters include it without ptxas overhead.
 */

#include "core/sparkles_types.h"
#include "glimmer_config.h"
#include "glimmer_kernels.h"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace sparkles {
namespace glimmer {

static constexpr uint32_t GLIMMER_DFLASH2_MAX_BLOCK  = 16u;
static constexpr uint32_t GLIMMER_DFLASH2_MAX_DRAFT  = 15u; /* block_size - 1 */
static constexpr uint32_t GLIMMER_DFLASH2_MAX_TAPS   = 8u;
static constexpr uint32_t GLIMMER_DFLASH2_MAX_TOPK   = 32u;
static constexpr uint32_t GLIMMER_DFLASH2_MAX_LAYERS = 8u;
static constexpr uint32_t GLIMMER_DFLASH2_MAX_RANK   = 512u;
static constexpr uint32_t GLIMMER_DFLASH2_MAX_EOS    = 4u;

/* ============================================================================
 * 1. Configuration (`<draft_dir>/config.json`)
 * ============================================================================ */

struct GlimmerDFlash2Config {
    uint32_t hidden_size             = 6656u;
    uint32_t intermediate_size       = 19968u;
    uint32_t num_hidden_layers       = 5u;
    uint32_t num_attention_heads     = 32u;
    uint32_t num_key_value_heads     = 8u;
    uint32_t head_dim                = 128u;
    uint32_t vocab_size              = 202048u;
    uint32_t num_target_layers       = 52u;
    uint32_t sliding_window          = 2048u;
    bool     use_sliding_window      = true;
    bool     is_causal               = false; /* Bidirectional within draft block */
    float    rms_norm_eps            = 1.0e-5f;
    float    rope_theta              = 500000.0f;

    /* `dflash_config` block */
    uint32_t block_size              = 16u;
    int32_t  mask_token_id           = 201818;
    uint32_t conv_kernel_size        = 2u;
    uint32_t conv_group_size         = 16u;
    uint32_t selector_rank           = 256u;
    uint32_t selector_top_k          = 16u;
    bool     shift_label             = false;
    std::vector<uint32_t> target_layer_ids = {1u, 13u, 25u, 37u, 49u};

    /* Optional target-logit post-processing overrides (defaults match Muse-Glimmer-1.5-30B) */
    float    output_multiplier       = GLIMMER_DEFAULT_OUTPUT_MULTIPLIER;
    float    final_logit_softcapping = GLIMMER_DEFAULT_FINAL_LOGIT_SOFTCAPPING;
    bool     has_output_multiplier   = false;
    bool     has_logit_softcapping   = false;

    /* Quantization metadata */
    bool     is_nvfp4                = false;
    uint32_t quant_group_size        = 16u;

    /* Special tokens */
    int32_t              bos_token_id = GLIMMER_DEFAULT_BOS_ID;
    int32_t              pad_token_id = GLIMMER_DEFAULT_PAD_ID;
    std::vector<int32_t> eos_token_ids = {GLIMMER_DEFAULT_EOS_ID, GLIMMER_DEFAULT_EOT_ID};

    /* Derived helpers */
    uint32_t num_taps()        const { return static_cast<uint32_t>(target_layer_ids.size()); }
    uint32_t num_draft()       const { return (block_size > 1u) ? (block_size - 1u) : 0u; }
    uint32_t q_dim()           const { return num_attention_heads * head_dim; }
    uint32_t kv_dim()          const { return num_key_value_heads * head_dim; }
    uint32_t gqa_ratio() const {
        return (num_key_value_heads > 0u) ? (num_attention_heads / num_key_value_heads) : 1u;
    }
    uint32_t conv_num_groups() const {
        return (conv_group_size > 0u) ? (hidden_size / conv_group_size) : 0u;
    }
    uint32_t conv_proj_out()   const { return 2u * conv_kernel_size * conv_num_groups(); }
    uint32_t ring_slots(uint32_t max_ctx) const {
        if (use_sliding_window && sliding_window > 0u) return sliding_window;
        return (max_ctx > block_size) ? max_ctx : block_size;
    }
};

/* Parse `<draft_dir>/config.json` into GlimmerDFlash2Config (pure host C++17). */
bool glimmer_dflash2_load_config_json(const std::string& draft_dir_or_file,
                                      GlimmerDFlash2Config& out_cfg,
                                      std::string& err);

/* ============================================================================
 * 2. Shared Target Embedding / LM Head View & Speculative Exchange Structures
 * ============================================================================ */

/* Non-owning view into the target GlimmerEngine's resident GPU embedding table and lm_head.
 * DFlash-2 performs a RAW un-normed lookup into `embed_tokens` (WITHOUT MuseGlimmerRMSNorm)
 * and shares `lm_head` with target `output_multiplier` and `final_logit_softcapping`. */
struct GlimmerDFlash2TargetRef {
    GlimmerWeightFormat  embed_format            = GLIMMER_WEIGHT_BF16;
    const __nv_bfloat16* d_embed_bf16            = nullptr; /* BF16 [V, H] when embed_format == BF16 */
    const uint8_t*       d_embed_nvfp4_w         = nullptr; /* U8 [V, H/2] when embed_format == NVFP4 */
    const uint8_t*       d_embed_nvfp4_s         = nullptr; /* F8_E4M3 [V, H/16] when embed_format == NVFP4 */
    float                embed_nvfp4_s2          = 1.0f;    /* F32 scalar weight_scale_2 */

    GlimmerLinearWeight  lm_head{};                         /* [V, H] BF16 or ModelOpt NVFP4 */
    float                output_multiplier       = GLIMMER_DEFAULT_OUTPUT_MULTIPLIER;
    float                final_logit_softcapping = GLIMMER_DEFAULT_FINAL_LOGIT_SOFTCAPPING;
    uint32_t             vocab_size              = GLIMMER_DEFAULT_VOCAB_SIZE;
};

/* Exact compact Top-Kd (Kd <= 32) draft proposal distribution for one draft slot.
 * When `k_eff == 0`, target verification treats the proposal as exact greedy point-mass
 * q(x) = 1[x == chosen_tok]. */
struct GlimmerDFlash2DraftDist {
    int32_t  cand_id[GLIMMER_DFLASH2_MAX_TOPK];
    float    cand_prob[GLIMMER_DFLASH2_MAX_TOPK];
    uint32_t k_eff;
    int32_t  chosen_tok;
    float    chosen_prob;
    uint32_t _pad;
};

/* Per-session lossless verification output (`n_accepted` in [0..num_draft], plus 1 bonus token). */
struct GlimmerDFlash2VerifyResult {
    uint32_t n_accepted = 0u;                                    /* Accepted drafts in [0..num_draft] */
    int32_t  bonus_token = 0;                                    /* Target bonus/correction token */
    int32_t  emitted_tokens[GLIMMER_DFLASH2_MAX_BLOCK] = {};     /* [0..n_accepted-1]=drafts, [n_accepted]=bonus */
    uint32_t hit_eos = 0u;                                       /* 1 if bonus_token is in eos_ids */
};

/* ============================================================================
 * 3. GlimmerDFlash2Model — Self-Contained SM121 Drafter + Lossless Verifier
 * ============================================================================ */

class GlimmerDFlash2Model {
public:
    GlimmerDFlash2Model();
    ~GlimmerDFlash2Model();

    GlimmerDFlash2Model(const GlimmerDFlash2Model&)            = delete;
    GlimmerDFlash2Model& operator=(const GlimmerDFlash2Model&) = delete;

    /* Load DFlash-2 checkpoint (`config.json` + `model.safetensors`) onto GPU using
     * GlimmerSafetensorsReader with POSIX_FADV_DONTNEED / MADV_DONTNEED page-cache hygiene.
     * If `stream` or `cublas` is nullptr, creates internal handles owned by this instance. */
    bool load(const std::string& draft_dir,
              std::string& err,
              uint32_t max_batch = 1u,
              uint32_t max_ctx = 2048u,
              cudaStream_t stream = nullptr,
              cublasHandle_t cublas = nullptr);

    void unload();

    bool is_loaded() const;
    const GlimmerDFlash2Config& config() const;
    uint32_t max_batch() const;
    uint32_t ring_slots() const;
    size_t   gpu_weight_bytes() const;
    size_t   gpu_total_bytes() const;
    size_t   session_kv_ring_bytes() const;

    /* Reset per-session or all KV ring buffers. */
    void reset_session(uint32_t sess, cudaStream_t stream = nullptr);
    void reset_all(cudaStream_t stream = nullptr);

    /* Snapshot helpers: copy a single session's sliding-window KV ring to/from a caller GPU buffer. */
    bool copy_session_kv_ring_to(uint32_t sess, void* dst_gpu, cudaStream_t stream = nullptr) const;
    bool copy_session_kv_ring_from(uint32_t sess, const void* src_gpu, cudaStream_t stream = nullptr);

    /* Pack target layer hidden state `d_layer_x [num_rows, H]` (BF16) into tap slot `tap_slot`
     * of `d_taps [num_rows, num_taps * H]` (BF16). Intended to be called immediately after
     * target decoder layer `l` finishes for `l in target_layer_ids`. */
    static void capture_target_layer_tap(const __nv_bfloat16* d_layer_x,
                                         __nv_bfloat16* d_taps,
                                         uint32_t num_rows,
                                         uint32_t hidden_size,
                                         uint32_t num_taps,
                                         uint32_t tap_slot,
                                         cudaStream_t stream);

    /* Project captured target hidden states `d_taps [num_rows, num_taps * H]` (BF16) through
     * `fc` -> `hidden_norm` -> per-layer `kv_proj` -> `k_norm` + RoPE and store into session's
     * sliding-window KV ring starting at `start_pos`. */
    bool commit_target_taps(uint32_t sess,
                            const __nv_bfloat16* d_taps,
                            uint32_t num_rows,
                            int64_t start_pos,
                            cudaStream_t stream = nullptr);

    /* Single-session (`B = 1`) parallel DFlash-2 draft pass:
     *   - Optionally commits `d_new_taps` (`num_new_taps` rows at `taps_start_pos`) first.
     *   - Runs the 5-layer bidirectional block-16 drafter conditioned on the session KV ring
     *     and raw un-normed target `embed_tokens` for `[anchor_token, mask, ..., mask]`.
     *   - Scores top-16 unary candidates with shared target `lm_head` (`output_multiplier` +
     *     `final_logit_softcapping`) and runs the rank-256 bilinear `candidate_selector` walk.
     *   - Produces `block_size - 1` (`15`) draft tokens (`h_out_draft_tokens`) and draft
     *     probabilities (`h_out_draft_probs`, optional) in either greedy or lossless Leviathan
     *     sampled mode (controlled by `sampling`).
     *   - Always updates internal device `draft_dists_dev()` and optionally copies them to
     *     caller-supplied `d_out_dists`. */
    bool draft_block(uint32_t sess,
                     int32_t anchor_token,
                     int64_t prefix_len,
                     const __nv_bfloat16* d_new_taps,
                     uint32_t num_new_taps,
                     int64_t taps_start_pos,
                     const GlimmerDFlash2TargetRef& target,
                     const GlimmerSamplingParams* sampling,
                     const uint32_t* d_seen_mask,
                     uint32_t mask_words,
                     int32_t* h_out_draft_tokens,
                     float* h_out_draft_probs = nullptr,
                     uint32_t* out_num_draft = nullptr,
                     GlimmerDFlash2DraftDist* d_out_dists = nullptr,
                     cudaStream_t stream = nullptr);

    /* Batched (`B >= 1`) parallel DFlash-2 draft pass across `slot_ids[0..B-1]`.
     * Writes `B * num_draft` tokens into `h_out_draft_tokens` (`[b * num_draft + s]`) and
     * optional probabilities into `h_out_draft_probs`. */
    bool draft_block_batch(uint32_t B,
                           const uint32_t* h_slot_ids,
                           const int32_t* h_anchor_tokens,
                           const int64_t* h_prefix_lens,
                           const GlimmerDFlash2TargetRef& target,
                           const GlimmerSamplingParams* h_sampling,
                           const uint32_t* d_seen_masks,
                           uint32_t mask_words,
                           int32_t* h_out_draft_tokens,
                           float* h_out_draft_probs = nullptr,
                           GlimmerDFlash2DraftDist* d_out_dists = nullptr,
                           cudaStream_t stream = nullptr);

    /* Lossless verification and acceptance against target post-softcap FP32 logits for
     * `B = 1` or batched `B >= 2`:
     *   - `d_target_logits`: `[B * (num_draft + 1), vocab_size]` FP32, session-major
     *     (`row = b * (num_draft + 1) + step`, `step in [0..num_draft]`).
     *   - `h_draft_tokens`: `[B * num_draft]` host draft token IDs (`[b * num_draft + s]`).
     *   - `d_draft_dists`: optional `[B * num_draft]` device distributions (if nullptr, uses
     *     internal `draft_dists_dev()` when `sampling` is stochastic, or point-mass greedy).
     *   - `h_sampling`: `[B]` per-session SamplingParams (nullptr => greedy for all sessions).
     *   - `d_seen_masks` / `h_slot_ids` / `mask_words`: optional presence-penalty bitmasks
     *     updated in-place ONLY for committed tokens (`emitted_tokens[0..n_accepted]`).
     *   - `eos_ids` / `num_eos`: stops accepting drafts before EOS so EOS is emitted as the
     *     final bonus token (nullptr => uses config `eos_token_ids`). */
    bool verify_and_accept(uint32_t B,
                           uint32_t num_draft,
                           const float* d_target_logits,
                           const int32_t* h_draft_tokens,
                           const GlimmerDFlash2DraftDist* d_draft_dists,
                           const GlimmerSamplingParams* h_sampling,
                           uint32_t* d_seen_masks,
                           const uint32_t* h_slot_ids,
                           uint32_t mask_words,
                           const int32_t* eos_ids,
                           uint32_t num_eos,
                           GlimmerDFlash2VerifyResult* h_results,
                           cudaStream_t stream = nullptr);

    /* Zero-host-sync device-only verification launcher (writes directly into `d_results[B]`). */
    bool verify_and_accept_device(uint32_t B,
                                  uint32_t num_draft,
                                  const float* d_target_logits,
                                  const int32_t* d_draft_tokens,
                                  const GlimmerDFlash2DraftDist* d_draft_dists,
                                  const GlimmerSamplingParams* d_sampling,
                                  uint32_t* d_seen_masks,
                                  const uint32_t* d_slot_ids,
                                  uint32_t mask_words,
                                  const int32_t* d_eos_ids,
                                  uint32_t num_eos,
                                  GlimmerDFlash2VerifyResult* d_results,
                                  cudaStream_t stream = nullptr);

    /* Device pointer accessors for zero-copy engine integration */
    const int32_t*                 draft_tokens_dev() const; /* [max_batch * num_draft] */
    const float*                   draft_probs_dev()  const; /* [max_batch * num_draft] */
    const GlimmerDFlash2DraftDist* draft_dists_dev()  const; /* [max_batch * num_draft] */

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} /* namespace glimmer */
} /* namespace sparkles */
