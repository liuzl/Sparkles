#pragma once
/*
 * Bespoke SM121 Configuration & C Engine API for thinkingmachines/Inkling-2-Mini.
 */

#include "core/sparkles_types.h"

#include <stddef.h>
#include <stdint.h>
#include <string>
#include <vector>

/* Compile-time exact Inkling-2-Mini dimensions */
static constexpr uint32_t INK2_H              = 2304u;
static constexpr uint32_t INK2_I              = 1152u;
static constexpr uint32_t INK2_W13_ROWS       = 2304u; /* 2 * 1152 interleaved [gate_i, up_i] */
static constexpr uint32_t INK2_HQ             = 24u;
static constexpr uint32_t INK2_HKV            = 8u;
static constexpr uint32_t INK2_GQA            = 3u;    /* 24 / 8 */
static constexpr uint32_t INK2_D              = 128u;
static constexpr uint32_t INK2_Q_DIM          = 3072u; /* 24 * 128 */
static constexpr uint32_t INK2_KV_DIM         = 1024u; /* 8 * 128 */
static constexpr uint32_t INK2_D_REL          = 16u;
static constexpr uint32_t INK2_REL_DIM        = 384u;  /* 24 * 16 */
static constexpr uint32_t INK2_REL_EXTENT     = 1024u;
static constexpr uint32_t INK2_SWA_WINDOW     = 1024u;
static constexpr uint32_t INK2_CONV_K         = 4u;
static constexpr uint32_t INK2_CONV_STATE_LEN = 3u;    /* K - 1 previous frames */
static constexpr uint32_t INK2_N_EXP          = 128u;
static constexpr uint32_t INK2_TOP_K          = 8u;
static constexpr uint32_t INK2_GATE_RANK      = 64u;
static constexpr uint32_t INK2_N_PHYS         = 24u;
static constexpr uint32_t INK2_LOOP_START     = 6u;
static constexpr uint32_t INK2_LOOP_END       = 18u;
static constexpr uint32_t INK2_LOOP_LEN       = 12u;
static constexpr uint32_t INK2_LOOP_PASSES    = 3u;
static constexpr uint32_t INK2_N_LOGICAL      = 48u;   /* 6 + 3*12 + 6 */
static constexpr uint32_t INK2_N_FULL_LOGICAL = 8u;    /* L5, L11x3, L17x3, L23 */
static constexpr uint32_t INK2_N_SWA_LOGICAL  = 40u;   /* remaining 40 logical layers */
static constexpr uint32_t INK2_NVFP4_LAYERS   = 20u;   /* L0..19 NVFP4 experts */
static constexpr uint32_t INK2_MXFP8_START    = 20u;   /* L20..23 MXFP8 experts */
static constexpr uint32_t INK2_VOCAB_EMBED    = 201024u;
static constexpr uint32_t INK2_VOCAB_UNPADDED = 200058u;
static constexpr int32_t  INK2_EOS_ID         = 200006;
static constexpr int32_t  INK2_PAD_ID         = 199999;
static constexpr uint32_t INK2_KV_PAGE_TOKENS = 16u;
static constexpr uint32_t INK2_MAX_BLOCKS     = 5u;    /* up to 4 finalized + 1 partial */

static constexpr float INK2_RMS_EPS           = 1.0e-6f;
static constexpr float INK2_QK_CLIP_THRESH    = 22.627416997969522f; /* 16 * sqrt(2) */
static constexpr float INK2_REL_CLIP_THRESH   = 8.0f;
static constexpr float INK2_LOG_SCALE_FLOOR   = 8192.0f;
static constexpr float INK2_LOG_SCALE_ALPHA   = 0.1f;
static constexpr float INK2_GATE_SOFTCAP      = 4.0f;
static constexpr float INK2_UP_SOFTCAP        = 25.0f;
static constexpr float INK2_LOGIT_SOFTCAP     = 30.0f;
static constexpr float INK2_ROUTE_SCALE       = 8.0f;
static constexpr float INK2_INV_SQRT_D        = 0.08838834764831845f;  /* 1/sqrt(128) */
static constexpr float INK2_INV_SQRT_H        = 0.020833333333333332f; /* 1/sqrt(2304) = 1/48 */
static constexpr float INK2_INV_SQRT_5        = 0.4472135954999579f;   /* 1/sqrt(5) */
static constexpr float INK2_INV_3             = 0.3333333333333333f;   /* 1/sqrt(9) */

using Inkling2SamplingParams  = sparkles::SamplingParams;
using Inkling2RaggedChunkItem = sparkles::RaggedChunkItem;

enum Inkling2DenseMode : uint8_t {
    INK2_DENSE_BF16       = 0u, /* Native BF16 dense attn + BF16 LM head (default) */
    INK2_DENSE_FP8        = 1u, /* On-load per-row FP8 E4M3 attn + FP8 E4M3 LM head */
    INK2_DENSE_NVFP4_ATTN = 2u, /* On-load NVFP4 blk-16 UE4M3 attn + FP8 E4M3 LM head */
    INK2_DENSE_INT8       = 3u  /* On-load symmetric blk-128 INT8 attn + blk-128 INT8 LM head */
};

enum Inkling2DSparkQuant : uint8_t {
    INK2_DSPARK_BF16  = 0u,
    INK2_DSPARK_FP8   = 1u,
    INK2_DSPARK_NVFP4 = 2u
};

enum Inkling2DraftVocabMode : uint8_t {
    INK2_DRAFT_VOCAB_AUTO  = 0u, /* Permuted ASCII+special shortlist (103343) + automatic per-slot OOV escalation */
    INK2_DRAFT_VOCAB_ASCII = 1u, /* Explicit alias for permuted ASCII+special shortlist (103343) + OOV escalation */
    INK2_DRAFT_VOCAB_65536 = 2u, /* 65536 permuted shortlist + automatic per-slot OOV escalation to full 200058 */
    INK2_DRAFT_VOCAB_32768 = 3u, /* 32768 permuted shortlist + automatic per-slot OOV escalation to full 200058 */
    INK2_DRAFT_VOCAB_FULL  = 4u  /* Always full unpadded 200058 (bypasses gating) */
};

struct Inkling2RuntimeOptions {
    uint32_t                 max_batch         = 1u;
    uint32_t                 max_ctx           = 16384u;
    uint32_t                 prefill_chunk     = 1024u;
    bool                     paged_kv          = false;
    uint32_t                 kv_pool_pages     = 0u;
    bool                     use_cuda_graph    = true;
    bool                     kv_fp8            = false; /* Phase 0B default BF16 for exact parity */
    Inkling2DenseMode        dense_mode        = INK2_DENSE_BF16;
    bool                     use_dspark        = false;
    Inkling2DSparkQuant      dspark_quant      = INK2_DSPARK_FP8;
    Inkling2DraftVocabMode   draft_vocab_mode  = INK2_DRAFT_VOCAB_AUTO;
    uint32_t                 draft_vocab_limit = 0u;    /* 0 = use dspark_ascii_vocab_limit(dspark) */
    bool                     draft_vocab_auto  = true;
    bool                     use_suffix        = true;
    bool                     enable_vision     = false; /* true by default in server backend; false in standalone CLI */
    bool                     vision_fp8        = false; /* opt-in sensitivity-protected FP8 ViT (L8..22 + proj_in) */
    std::vector<std::string> steering_vec_paths; /* Up to 8 preloaded .svec files (num_layers=48, H=2304) */
};

struct Inkling2Engine;
struct Inkling2StateSnapshot;

/* Lifecycle */
Inkling2Engine* inkling2_engine_create(const char* model_dir,
                                       const Inkling2RuntimeOptions* opts,
                                       double* out_load_s);
void            inkling2_engine_free(Inkling2Engine* eng);

/* Queries & telemetry */
double   inkling2_engine_gpu_allocated_gb(const Inkling2Engine* eng);
bool     inkling2_engine_vmm_active(const Inkling2Engine* eng);
uint64_t inkling2_engine_vmm_reserved_bytes(const Inkling2Engine* eng);
uint64_t inkling2_engine_vmm_mapped_bytes(const Inkling2Engine* eng);
void     inkling2_engine_vmm_stats(const Inkling2Engine* eng,
                                   bool* out_active,
                                   uint64_t* out_reserved_bytes,
                                   uint64_t* out_mapped_bytes);
bool     inkling2_engine_leviathan_dspark_enabled(const Inkling2Engine* eng);
uint32_t inkling2_engine_max_batch(const Inkling2Engine* eng);
uint32_t inkling2_engine_max_ctx(const Inkling2Engine* eng);
uint32_t inkling2_engine_prefill_chunk_cap(const Inkling2Engine* eng);
bool     inkling2_engine_is_paged_kv(const Inkling2Engine* eng);
uint32_t inkling2_engine_kv_pool_pages(const Inkling2Engine* eng);
uint32_t inkling2_engine_max_pages_per_seq(const Inkling2Engine* eng);
bool                inkling2_engine_is_kv_fp8(const Inkling2Engine* eng);
Inkling2DenseMode   inkling2_engine_dense_mode(const Inkling2Engine* eng);
const char*         inkling2_dense_mode_name(Inkling2DenseMode mode);
bool                inkling2_engine_q2_lm_head_enabled(const Inkling2Engine* eng);
uint64_t            inkling2_engine_q2_lm_head_fallbacks(const Inkling2Engine* eng);
bool                inkling2_engine_has_dspark(const Inkling2Engine* eng);
bool                inkling2_engine_use_suffix(const Inkling2Engine* eng);
void                inkling2_engine_set_use_suffix(Inkling2Engine* eng, bool enabled);
Inkling2DSparkQuant    inkling2_engine_dspark_quant(const Inkling2Engine* eng);
bool                   inkling2_engine_dspark_kv_fp8(const Inkling2Engine* eng);
const char*            inkling2_dspark_quant_name(Inkling2DSparkQuant q);
Inkling2DraftVocabMode inkling2_engine_draft_vocab_mode(const Inkling2Engine* eng);
const char*            inkling2_draft_vocab_mode_name(Inkling2DraftVocabMode mode);
uint32_t               inkling2_engine_draft_vocab_base_limit(const Inkling2Engine* eng);
uint32_t               inkling2_engine_draft_vocab_active_limit(const Inkling2Engine* eng);
uint64_t               inkling2_engine_draft_vocab_escalations(const Inkling2Engine* eng);
bool                   inkling2_engine_has_vision(const Inkling2Engine* eng);
bool                   inkling2_engine_vision_is_fp8(const Inkling2Engine* eng);
size_t                 inkling2_engine_vision_vram_bytes(const Inkling2Engine* eng);
bool                inkling2_engine_dspark_slot0_valid(const Inkling2Engine* eng);
bool                inkling2_engine_dspark_slot_valid(const Inkling2Engine* eng, uint32_t sess);
bool                inkling2_engine_warmup_serving_graphs(Inkling2Engine* eng, double* out_warmup_ms);
uint64_t            inkling2_engine_lazy_graph_captures(const Inkling2Engine* eng);
void                inkling2_engine_suffix_reset_slot(Inkling2Engine* eng, uint32_t sess);
void                inkling2_engine_suffix_observe_slot(Inkling2Engine* eng, uint32_t sess,
                                                      int start_pos, const int32_t* tokens, uint32_t n);
bool                inkling2_engine_suffix_batch_has_match(const Inkling2Engine* eng,
                                                           uint32_t B, const uint32_t* slot_ids);
uint64_t            inkling2_engine_slot0_suffix_cycles(const Inkling2Engine* eng);
uint64_t            inkling2_engine_slot0_chained16_cycles(const Inkling2Engine* eng);

/* Stream & session management */
void     inkling2_engine_sync_stream(Inkling2Engine* eng);
void     inkling2_engine_reset_session(Inkling2Engine* eng, uint32_t sess);
uint32_t inkling2_engine_session_pos(const Inkling2Engine* eng, uint32_t sess);
bool     inkling2_engine_set_session_pages(Inkling2Engine* eng, uint32_t sess,
                                           const int32_t* pages, uint32_t num_pages);
bool     inkling2_engine_copy_kv_page(Inkling2Engine* eng, int32_t dst_page, int32_t src_page);

/* State snapshots (sconv + sliding-window KV for exact prefix-cache restore) */
Inkling2StateSnapshot* inkling2_engine_alloc_snapshot(Inkling2Engine* eng);
void                   inkling2_engine_free_snapshot(Inkling2StateSnapshot* snap);
size_t                 inkling2_engine_snapshot_bytes(const Inkling2Engine* eng);
bool                   inkling2_engine_save_snapshot(Inkling2Engine* eng, uint32_t sess,
                                                     Inkling2StateSnapshot* snap);
bool                   inkling2_engine_restore_snapshot(Inkling2Engine* eng, uint32_t sess,
                                                        const Inkling2StateSnapshot* snap,
                                                        uint32_t restored_pos);
bool                   inkling2_snapshot_has_dspark(const Inkling2StateSnapshot* snap);
uint64_t               inkling2_engine_snapshot_fingerprint(const Inkling2Engine* eng);
bool                   inkling2_engine_serialize_checkpoint(Inkling2Engine* eng,
                                                            const Inkling2StateSnapshot* snap,
                                                            const int32_t* pages,
                                                            uint32_t num_pages,
                                                            uint32_t token_len,
                                                            std::vector<uint8_t>& out_payload);
bool                   inkling2_engine_deserialize_checkpoint(Inkling2Engine* eng,
                                                              const uint8_t* payload,
                                                              size_t payload_bytes,
                                                              Inkling2StateSnapshot* dst_snap,
                                                              const int32_t* dst_pages,
                                                              uint32_t num_pages,
                                                              uint32_t expected_token_len);

/* Execution */
bool inkling2_engine_prefill_chunk(Inkling2Engine* eng,
                                   uint32_t sess,
                                   const int32_t* tokens,
                                   uint32_t T,
                                   bool compute_next_token,
                                   const Inkling2SamplingParams* sampling,
                                   int32_t* next_token_out);

bool inkling2_engine_prefill_chunk_ex(Inkling2Engine* eng,
                                      uint32_t sess,
                                      const int32_t* tokens,
                                      uint32_t T,
                                      bool compute_next_token,
                                      const Inkling2SamplingParams* sampling,
                                      int32_t* next_token_out,
                                      bool init_spec_slot0);

bool inkling2_engine_prefill_chunk_multimodal(Inkling2Engine* eng,
                                              uint32_t sess,
                                              const int32_t* tokens,
                                              uint32_t T,
                                              const sparkles::ImageSpanPayload* images,
                                              uint32_t num_images,
                                              uint32_t prompt_tok_offset,
                                              bool compute_next_token,
                                              const Inkling2SamplingParams* sampling,
                                              int32_t* next_token_out,
                                              bool init_spec_slot0);

bool inkling2_engine_prefill_chunk_logprobs(Inkling2Engine* eng,
                                            uint32_t sess,
                                            const int32_t* tokens,
                                            uint32_t T,
                                            const int32_t* target_next_tokens,
                                            float* out_logprobs,
                                            bool compute_next_token,
                                            const Inkling2SamplingParams* sampling,
                                            int32_t* next_token_out,
                                            float* out_next_token_logprob = nullptr);

bool inkling2_engine_prefill_ragged(Inkling2Engine* eng,
                                    uint32_t n_items,
                                    const Inkling2RaggedChunkItem* items,
                                    int32_t* next_tokens_out);

bool inkling2_engine_decode_slots(Inkling2Engine* eng,
                                  uint32_t B,
                                  const uint32_t* slot_ids,
                                  const int32_t* input_tokens,
                                  const Inkling2SamplingParams* sampling_params,
                                  int32_t* next_tokens_out);

/* Transactional Lossless Slot-0 Speculative Decode (SuffixIndex K_ver=16/8, Chained-16 DSpark, M=8 DSpark).
 * Emits 1..min(16, max_emit) tokens into out_tokens_16 and updates *out_count. */
bool inkling2_engine_spec_step_slot0(Inkling2Engine* eng,
                                     int32_t cur_tok,
                                     uint32_t max_emit,
                                     int32_t* out_tokens_16,
                                     uint32_t* out_count,
                                     uint64_t* out_drafted,
                                     uint64_t* out_accepted,
                                     const Inkling2SamplingParams* sampling,
                                     double* out_draft_ms = nullptr,
                                     double* out_verify_ms = nullptr,
                                     bool allow_block_spec = true,
                                     bool ignore_eos = false);

/* Transactional Lossless Multi-Slot Batched DSpark + SuffixIndex (BLOCK_SPEC, B = 1..max_batch).
 * Single-wave B <= 16 x K_ver=8 and single-wave 17 <= B <= 32 x K_ver=4 with on-device greedy accept. */
bool inkling2_engine_spec_step_batch(Inkling2Engine* eng,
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
                                     const Inkling2SamplingParams* sampling_params,
                                     const uint8_t* ignore_eos_mask = nullptr);

/* Adaptive batched speculation (B >= 8) state inspection & deterministic testing controls */
float inkling2_engine_batch_spec_ema_emit(const Inkling2Engine* eng);
void  inkling2_engine_set_batch_spec_adaptive_state(Inkling2Engine* eng, float ema_emit, uint32_t probe_ctr);

/* Runtime .svec activation steering (num_layers=48, H=2304) */
const std::vector<sparkles::SteeringVectorInfo>& inkling2_engine_steering_vectors(const Inkling2Engine* eng);
bool inkling2_engine_load_steering_vec(Inkling2Engine* eng, const char* svec_path, std::string* err = nullptr);
void inkling2_engine_set_slot_steering(Inkling2Engine* eng,
                                       uint32_t sess,
                                       int32_t vector_id,
                                       float proj_scale,
                                       float add_scale,
                                       bool active,
                                       bool prefill_active = false);

/* Diagnostic / oracle verification: prefill tokens[0..T-1] on slot 0 and dump FP32 logits
 * [num_eval, 200058] at eval_positions[0..num_eval-1], optionally dumping 48-layer checkpoints. */
bool inkling2_engine_eval_logits(Inkling2Engine* eng,
                                 const int32_t* tokens,
                                 uint32_t T,
                                 const uint32_t* eval_positions,
                                 uint32_t num_eval,
                                 float* out_logits_host,
                                 int32_t* out_next_token,
                                 bool dump_layer_debug);
