#pragma once
/*
 * Bespoke SM121 Configuration & C Engine API for Muse-Glimmer-1.5-30B
 * (`meta-models/Muse-Glimmer-1.5-30B`, `--arch glimmer`).
 *
 * Pure host header (zero __device__/__global__ code) so both CUDA TUs and plain
 * C++17 serving/tokenizer adapters compile cleanly.
 */

#include "core/sparkles_types.h"

#include <stddef.h>
#include <stdint.h>
#include <string>
#include <utility>
#include <vector>

/* ============================================================================
 * Compile-Time Default Specifications for Muse-Glimmer-1.5-30B
 * ============================================================================ */

static constexpr uint32_t GLIMMER_DEFAULT_HIDDEN_SIZE             = 6656u;
static constexpr uint32_t GLIMMER_DEFAULT_INTERMEDIATE_SIZE       = 19968u;
static constexpr uint32_t GLIMMER_DEFAULT_NUM_LAYERS              = 52u;
static constexpr uint32_t GLIMMER_DEFAULT_NUM_ATTN_HEADS          = 32u;
static constexpr uint32_t GLIMMER_DEFAULT_NUM_KV_HEADS            = 2u;
static constexpr uint32_t GLIMMER_DEFAULT_HEAD_DIM                = 128u;
static constexpr uint32_t GLIMMER_DEFAULT_VOCAB_SIZE              = 202048u;
static constexpr uint32_t GLIMMER_DEFAULT_MAX_POS_EMBEDDINGS      = 1048576u;
static constexpr uint32_t GLIMMER_DEFAULT_SLIDING_WINDOW          = 2048u;
static constexpr uint32_t GLIMMER_KV_PAGE_TOKENS                  = 16u;

static constexpr float    GLIMMER_DEFAULT_ROPE_THETA              = 500000.0f;
static constexpr float    GLIMMER_DEFAULT_RMS_NORM_EPS            = 1.0e-5f;
static constexpr float    GLIMMER_DEFAULT_POST_NORM_EPS           = 1.0e-8f;
static constexpr float    GLIMMER_DEFAULT_QK_SCALE_FACTOR         = 3.87f;
static constexpr float    GLIMMER_DEFAULT_OUTPUT_MULTIPLIER       = 0.19611613513818404f;
static constexpr float    GLIMMER_DEFAULT_FINAL_LOGIT_SOFTCAPPING = 20.0f;

static constexpr int32_t  GLIMMER_DEFAULT_BOS_ID                  = 200000;
static constexpr int32_t  GLIMMER_DEFAULT_EOS_ID                  = 200001;
static constexpr int32_t  GLIMMER_DEFAULT_EOM_ID                  = 200007;
static constexpr int32_t  GLIMMER_DEFAULT_EOT_ID                  = 200008;
static constexpr int32_t  GLIMMER_DEFAULT_PAD_ID                  = 200018;
static constexpr int32_t  GLIMMER_DEFAULT_VIDEO_TOKEN_ID          = 200091;
static constexpr int32_t  GLIMMER_DEFAULT_IMAGE_TOKEN_ID          = 200092;

using GlimmerSamplingParams  = sparkles::SamplingParams;
using GlimmerRaggedChunkItem = sparkles::RaggedChunkItem;

enum GlimmerLayerType : uint8_t {
    GLIMMER_LAYER_SLIDING_ATTN = 0u, /* "sliding_attention" (RoPE theta=500000, W=2048) */
    GLIMMER_LAYER_FULL_ATTN    = 1u  /* "full_attention"    (NoPE: rope_theta=0.0)      */
};

enum GlimmerWeightFormat : uint8_t {
    GLIMMER_WEIGHT_BF16  = 0u, /* Native BF16 [rows, cols] */
    GLIMMER_WEIGHT_FP8   = 1u, /* Reserved: FP8 E4M3 quantization */
    GLIMMER_WEIGHT_NVFP4 = 2u  /* Native ModelOpt NVFP4 block-16 (E2M1 + E4M3 + scale_2) */
};

struct GlimmerModelConfig {
    /* Text trunk dimensions (parsed dynamically from config.json `text_config` or root) */
    uint32_t hidden_size             = GLIMMER_DEFAULT_HIDDEN_SIZE;
    uint32_t intermediate_size       = GLIMMER_DEFAULT_INTERMEDIATE_SIZE;
    uint32_t num_hidden_layers       = GLIMMER_DEFAULT_NUM_LAYERS;
    uint32_t num_attention_heads     = GLIMMER_DEFAULT_NUM_ATTN_HEADS;
    uint32_t num_key_value_heads     = GLIMMER_DEFAULT_NUM_KV_HEADS;
    uint32_t head_dim                = GLIMMER_DEFAULT_HEAD_DIM;
    uint32_t vocab_size              = GLIMMER_DEFAULT_VOCAB_SIZE;
    uint32_t max_position_embeddings = GLIMMER_DEFAULT_MAX_POS_EMBEDDINGS;
    uint32_t sliding_window          = GLIMMER_DEFAULT_SLIDING_WINDOW;
    bool     tie_word_embeddings     = false;

    /* Normalization, QK scaling, and logit scaling / softcap */
    float    rms_norm_eps            = GLIMMER_DEFAULT_RMS_NORM_EPS;
    float    post_norm_eps           = GLIMMER_DEFAULT_POST_NORM_EPS;
    float    qk_scale_factor         = GLIMMER_DEFAULT_QK_SCALE_FACTOR;
    float    output_multiplier       = GLIMMER_DEFAULT_OUTPUT_MULTIPLIER;
    float    final_logit_softcapping = GLIMMER_DEFAULT_FINAL_LOGIT_SOFTCAPPING;
    float    default_rope_theta      = GLIMMER_DEFAULT_ROPE_THETA;

    /* Special token IDs */
    int32_t              bos_token_id   = GLIMMER_DEFAULT_BOS_ID;
    int32_t              eos_token_id   = GLIMMER_DEFAULT_EOS_ID;
    int32_t              eom_token_id   = GLIMMER_DEFAULT_EOM_ID;
    int32_t              eot_token_id   = GLIMMER_DEFAULT_EOT_ID;
    int32_t              pad_token_id   = GLIMMER_DEFAULT_PAD_ID;
    int32_t              video_token_id = GLIMMER_DEFAULT_VIDEO_TOKEN_ID;
    int32_t              image_token_id = GLIMMER_DEFAULT_IMAGE_TOKEN_ID;
    std::vector<int32_t> eos_token_ids  = {GLIMMER_DEFAULT_EOS_ID, GLIMMER_DEFAULT_EOT_ID};

    /* Per-layer attention schedule (length == num_hidden_layers) */
    std::vector<GlimmerLayerType> layer_types;
    std::vector<float>            layer_rope_theta; /* 0.0f => NoPE */

    /* Vision / Multimodal config metadata (parsed for config.json validation; Phase 3 encoder) */
    bool     has_vision_config       = false;
    uint32_t vision_hidden_size      = 0u;
    uint32_t vision_intermediate_size = 0u;
    uint32_t vision_num_layers       = 0u;
    uint32_t vision_num_heads        = 0u;
    uint32_t vision_patch_size       = 0u;
    uint32_t vision_image_size       = 0u;
    uint32_t vision_out_hidden_size  = 6144u;
    uint32_t projector_hidden_size   = 4096u;
    uint32_t vision_spatial_merge    = 2u;

    /* Derived helpers */
    uint32_t q_dim() const  { return num_attention_heads * head_dim; }
    uint32_t kv_dim() const { return num_key_value_heads * head_dim; }
    uint32_t gqa_ratio() const {
        return (num_key_value_heads > 0u) ? (num_attention_heads / num_key_value_heads) : 1u;
    }
    uint32_t num_full_attn_layers() const {
        uint32_t n = 0u;
        for (GlimmerLayerType t : layer_types) {
            if (t == GLIMMER_LAYER_FULL_ATTN) ++n;
        }
        return n;
    }
    uint32_t num_swa_layers() const {
        uint32_t n = 0u;
        for (GlimmerLayerType t : layer_types) {
            if (t == GLIMMER_LAYER_SLIDING_ATTN) ++n;
        }
        return n;
    }
};

struct GlimmerRuntimeOptions {
    uint32_t            max_batch        = 1u;
    uint32_t            max_ctx          = 16384u;
    uint32_t            prefill_chunk    = 512u;
    bool                paged_kv         = true;
    uint32_t            kv_pool_pages    = 0u;
    bool                use_cuda_graph   = true;
    bool                use_tma_prefill  = true;  /* Native SM121 2-term NVFP4 Early-TMA prefill */
    bool                use_lm_head_q2   = true;  /* Exact 2-stage Q2 greedy lm_head screening */
    bool                kv_nvfp4         = false; /* QAD unit-scale NVFP4 KV cache (13 full NoPE layers) */
    bool                enable_vision    = true;  /* Auto-load vision tower when checkpoint has vision weights */
    std::string         dflash2_dir;              /* Optional path to DFlash-2 assistant checkpoint */
    bool                enable_dflash2   = true;  /* Auto-discover sibling <model_dir>-assistant when empty */
    uint32_t            dflash2_draft_len = 0u;   /* 0 = use drafter block_size - 1 (15) */
    bool                use_suffix       = true;  /* Hybrid CPU SuffixIndex speculative boost (default ON with DFlash-2) */
    GlimmerWeightFormat weight_format    = GLIMMER_WEIGHT_BF16;
};

/* Populate default 3:1 sliding/full layer_types & layer_rope_theta for a config. */
void glimmer_fill_default_layer_schedule(GlimmerModelConfig& cfg);

/* Parse config.json (MuseGlimmerForConditionalGeneration or text-only MuseGlimmer)
 * plus optional generation_config.json into GlimmerModelConfig. Pure host C++17. */
bool glimmer_load_config_json(const std::string& model_dir_or_file,
                              GlimmerModelConfig& out_cfg,
                              std::string& err);

/* Probe whether a directory or config.json belongs to Muse-Glimmer. */
bool glimmer_is_model_dir(const std::string& model_path);

/* Auto-discover sibling `<model_dir>-assistant` DFlash-2 checkpoint directory (pure host C++17). */
std::string glimmer_discover_dflash2_dir(const std::string& model_dir);

const char* glimmer_layer_type_name(GlimmerLayerType t);
const char* glimmer_weight_format_name(GlimmerWeightFormat fmt);

struct GlimmerEngine;
struct GlimmerStateSnapshot;
struct GlimmerVisionConfig;

/* ============================================================================
 * C Engine API (implemented in glimmer_loader.cu / glimmer_engine.cu)
 * ============================================================================ */

GlimmerEngine* glimmer_engine_create(const char* model_dir,
                                     const GlimmerRuntimeOptions* opts,
                                     double* out_load_s);
void           glimmer_engine_free(GlimmerEngine* eng);

/* Queries & telemetry */
const GlimmerModelConfig* glimmer_engine_config(const GlimmerEngine* eng);
double                    glimmer_engine_gpu_allocated_gb(const GlimmerEngine* eng);
uint32_t                  glimmer_engine_max_batch(const GlimmerEngine* eng);
uint32_t                  glimmer_engine_max_ctx(const GlimmerEngine* eng);
uint32_t                  glimmer_engine_prefill_chunk_cap(const GlimmerEngine* eng);
bool                      glimmer_engine_is_paged_kv(const GlimmerEngine* eng);
uint32_t                  glimmer_engine_kv_pool_pages(const GlimmerEngine* eng);
uint32_t                  glimmer_engine_max_pages_per_seq(const GlimmerEngine* eng);
bool                      glimmer_engine_vmm_active(const GlimmerEngine* eng);
size_t                    glimmer_engine_vmm_reserved_bytes(const GlimmerEngine* eng);
size_t                    glimmer_engine_vmm_mapped_bytes(const GlimmerEngine* eng);
GlimmerWeightFormat       glimmer_engine_weight_format(const GlimmerEngine* eng);
bool                      glimmer_engine_is_kv_nvfp4(const GlimmerEngine* eng);
bool                      glimmer_engine_use_tma_prefill(const GlimmerEngine* eng);
bool                      glimmer_engine_use_lm_head_q2(const GlimmerEngine* eng);
uint64_t                  glimmer_engine_q2_fallback_count(const GlimmerEngine* eng);
bool                      glimmer_engine_warmup_serving_graphs(GlimmerEngine* eng, double* out_warmup_ms);
uint64_t                  glimmer_engine_lazy_graph_captures(const GlimmerEngine* eng);

/* Stream & session management */
void     glimmer_engine_sync_stream(GlimmerEngine* eng);
void     glimmer_engine_reset_session(GlimmerEngine* eng, uint32_t sess);
uint32_t glimmer_engine_session_pos(const GlimmerEngine* eng, uint32_t sess);
bool     glimmer_engine_set_session_pages(GlimmerEngine* eng, uint32_t sess,
                                          const int32_t* pages, uint32_t num_pages);
bool     glimmer_engine_copy_kv_page(GlimmerEngine* eng, int32_t dst_page, int32_t src_page);

/* SWA ring state snapshots (for exact prefix-cache restore) */
GlimmerStateSnapshot* glimmer_engine_alloc_snapshot(GlimmerEngine* eng);
void                  glimmer_engine_free_snapshot(GlimmerStateSnapshot* snap);
size_t                glimmer_engine_snapshot_bytes(const GlimmerEngine* eng);
bool                  glimmer_engine_save_snapshot(GlimmerEngine* eng, uint32_t sess,
                                                   GlimmerStateSnapshot* snap);
bool                  glimmer_engine_restore_snapshot(GlimmerEngine* eng, uint32_t sess,
                                                      const GlimmerStateSnapshot* snap,
                                                      uint32_t restored_pos);

/* Persistent disk prefix-cache checkpoint serialization (--kv-disk-dir) */
uint64_t glimmer_engine_snapshot_fingerprint(const GlimmerEngine* eng);
bool     glimmer_engine_serialize_checkpoint(GlimmerEngine* eng,
                                             const GlimmerStateSnapshot* snap,
                                             const int32_t* pages,
                                             uint32_t num_pages,
                                             uint32_t token_len,
                                             std::vector<uint8_t>& out_payload);
bool     glimmer_engine_deserialize_checkpoint(GlimmerEngine* eng,
                                               const uint8_t* payload,
                                               size_t payload_bytes,
                                               GlimmerStateSnapshot* dst_snap,
                                               const int32_t* dst_pages,
                                               uint32_t num_pages,
                                               uint32_t expected_token_len);

/* Multimodal vision lifecycle, queries & execution */
bool                       glimmer_engine_has_vision(const GlimmerEngine* eng);
const GlimmerVisionConfig* glimmer_engine_vision_config(const GlimmerEngine* eng);
const char*                glimmer_engine_vision_quant_mode(const GlimmerEngine* eng);
double                     glimmer_engine_vision_gpu_gb(const GlimmerEngine* eng);
double                     glimmer_engine_vision_last_encode_ms(const GlimmerEngine* eng);
void                       glimmer_engine_vision_cache_stats(const GlimmerEngine* eng,
                                                             uint64_t* out_hits,
                                                             uint64_t* out_misses,
                                                             uint64_t* out_evictions,
                                                             size_t* out_entries,
                                                             size_t* out_bytes);
bool                       glimmer_engine_encode_image(GlimmerEngine* eng,
                                                       const sparkles::ImageSpanPayload& payload,
                                                       void* d_out_bf16,
                                                       uint32_t* out_num_tokens = nullptr,
                                                       std::string* err = nullptr);

/* Execution */
bool glimmer_engine_prefill_chunk(GlimmerEngine* eng,
                                  uint32_t sess,
                                  const int32_t* tokens,
                                  uint32_t T,
                                  bool compute_next_token,
                                  const GlimmerSamplingParams* sampling,
                                  int32_t* next_token_out);

bool glimmer_engine_prefill_chunk_multimodal(GlimmerEngine* eng,
                                             uint32_t sess,
                                             const int32_t* tokens,
                                             uint32_t T,
                                             const sparkles::ImageSpanPayload* images,
                                             uint32_t num_images,
                                             uint32_t prompt_tok_offset,
                                             bool compute_next_token,
                                             const GlimmerSamplingParams* sampling,
                                             int32_t* next_token_out);

bool glimmer_engine_prefill_chunk_logprobs(GlimmerEngine* eng,
                                           uint32_t sess,
                                           const int32_t* tokens,
                                           uint32_t T,
                                           const int32_t* target_next_tokens,
                                           float* out_logprobs,
                                           bool compute_next_token,
                                           const GlimmerSamplingParams* sampling,
                                           int32_t* next_token_out,
                                           float* out_next_token_logprob = nullptr);

bool glimmer_engine_decode_slots(GlimmerEngine* eng,
                                 uint32_t B,
                                 const uint32_t* slot_ids,
                                 const int32_t* input_tokens,
                                 const GlimmerSamplingParams* sampling_params,
                                 int32_t* next_tokens_out);

/* DFlash-2 speculative decoding lifecycle, telemetry, snapshot hooks & execution */
struct GlimmerSpecTiming {
    double draft_ms    = 0.0;
    double verify_ms   = 0.0;
    bool   used_suffix = false;
};

/* Hybrid CPU SuffixIndex speculative boost controls & telemetry */
bool     glimmer_engine_use_suffix(const GlimmerEngine* eng);
void     glimmer_engine_set_use_suffix(GlimmerEngine* eng, bool enabled);
uint64_t glimmer_engine_suffix_hits(const GlimmerEngine* eng);
uint64_t glimmer_engine_suffix_accepted(const GlimmerEngine* eng);
void     glimmer_engine_suffix_reset_slot(GlimmerEngine* eng, uint32_t sess);
void     glimmer_engine_suffix_observe_slot(GlimmerEngine* eng, uint32_t sess,
                                            int start_pos, const int32_t* tokens, uint32_t n);
bool     glimmer_engine_suffix_batch_has_match(const GlimmerEngine* eng,
                                               uint32_t B, const uint32_t* slot_ids);

bool     glimmer_engine_load_dflash2(GlimmerEngine* eng,
                                     const char* model_dir,
                                     double* out_load_s = nullptr);
void     glimmer_engine_unload_dflash2(GlimmerEngine* eng);
bool     glimmer_engine_has_dflash2(const GlimmerEngine* eng);
bool     glimmer_engine_has_dflash2_nvfp4(const GlimmerEngine* eng);
uint32_t glimmer_engine_dflash2_draft_len(const GlimmerEngine* eng);
uint32_t glimmer_engine_dflash2_block_size(const GlimmerEngine* eng);
bool     glimmer_engine_has_batch_dflash2(const GlimmerEngine* eng);
uint32_t glimmer_engine_batch_dflash2_cap(const GlimmerEngine* eng);
bool     glimmer_engine_dflash2_slot_valid(const GlimmerEngine* eng, uint32_t sess);
void     glimmer_engine_dflash2_reset_session(GlimmerEngine* eng, uint32_t sess);

size_t   glimmer_engine_dflash2_snapshot_bytes(const GlimmerEngine* eng);
bool     glimmer_engine_dflash2_alloc_snapshot_ext(GlimmerEngine* eng, GlimmerStateSnapshot* snap);
void     glimmer_engine_dflash2_free_snapshot_ext(GlimmerEngine* eng, GlimmerStateSnapshot* snap);
bool     glimmer_engine_dflash2_save_snapshot_ext(GlimmerEngine* eng, uint32_t sess,
                                                  GlimmerStateSnapshot* snap);
bool     glimmer_engine_dflash2_restore_snapshot_ext(GlimmerEngine* eng, uint32_t sess,
                                                     const GlimmerStateSnapshot* snap,
                                                     uint32_t restored_pos);
bool     glimmer_engine_snapshot_has_dflash2(const GlimmerStateSnapshot* snap);

bool glimmer_engine_spec_step_slot0(GlimmerEngine* eng,
                                    int32_t cur_tok,
                                    uint32_t max_emit,
                                    bool allow_block_spec,
                                    std::vector<int32_t>& emitted_out,
                                    uint64_t* out_drafted = nullptr,
                                    uint64_t* out_accepted = nullptr,
                                    const GlimmerSamplingParams* sampling = nullptr,
                                    bool ignore_eos = false,
                                    GlimmerSpecTiming* out_timing = nullptr);

bool glimmer_engine_spec_step_batch(GlimmerEngine* eng,
                                    uint32_t B,
                                    const uint32_t* slot_ids,
                                    const int32_t* input_tokens,
                                    const uint32_t* max_emit_per_slot,
                                    bool allow_block_spec,
                                    int32_t* out_tokens_stride8,
                                    uint32_t* out_counts,
                                    uint64_t* out_drafted = nullptr,
                                    uint64_t* out_accepted = nullptr,
                                    bool* out_ran_block_verify = nullptr,
                                    const GlimmerSamplingParams* sampling_params = nullptr,
                                    const uint8_t* ignore_eos_mask = nullptr);

/* Diagnostics / parity hooks */
struct GlimmerLogprobStep {
    uint32_t                                step           = 0u;
    int32_t                                 chosen_id      = 0;
    double                                  chosen_logprob = 0.0;
    std::vector<std::pair<int32_t, double>> top_k;
};

bool glimmer_engine_get_logits_fp32(GlimmerEngine* eng, uint32_t sess, float* host_out_vocab);
void glimmer_engine_set_debug_layers(GlimmerEngine* eng, bool enabled);

/* Diagnostic / oracle verification: prefill tokens[0..T-1] on slot 0 and dump FP32 logits
 * [num_eval, vocab_size] at eval_positions[0..num_eval-1], optionally emitting per-layer
 * hidden-state L2 / RMS / max-abs / head4 stats for layer-probe parity debugging. */
bool glimmer_engine_eval_logits(GlimmerEngine* eng,
                                const int32_t* tokens,
                                uint32_t T,
                                const uint32_t* eval_positions,
                                uint32_t num_eval,
                                float* out_logits_host,
                                int32_t* out_next_token,
                                bool dump_layer_debug);
