#pragma once
/*
 * Clean-room MIT Q4-DSpark-16 / Q4-DSpark-24 Block-Parallel Speculative Drafter for Qwen4-35B-A3B
 * on NVIDIA DGX Spark GB10 (sm_121a, CUDA 13.5).
 *
 * Pure host header (ZERO __device__ / __global__ code) so host/engine TUs
 * compile without ptxas overhead.
 *
 * Supports:
 *   - Parameterized block_size <= 24 (gamma = block_size - 1 <= 23; DSpark-16 -> 15, DSpark-24 -> 23)
 *   - Parameterized draft_vocab_size <= 98304 (32K & 98K via compact lm_head + sub_ids/d2t)
 *   - 5-tap target conditioning + optional 4-stream HC conditioning (fc + fc_hc4 -> hidden_norm)
 *   - 5-layer Qwen3-style transformer with dynamic grouped attention_conv & mlp_conv
 *   - Static KV ring (sliding_window=2048) + attention sink pins (photon_sink_pins) + rollback/reset
 *   - WideEngram-56 gated 3/4/5/6-gram conditioning (8 tables in FP8 E4M3 per-row scale)
 *   - Rank-256 bilinear candidate selector (sel_hidden_proj, sel_pred_cb, sel_succ_cb)
 *   - Single CUDA Graph capture for zero-host-sync single-pass block drafting
 *   - Multi-session (up to 8) & weight-shared batched B=2..8 causal block drafting
 */

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <stddef.h>
#include <vector>

#include "qwen4_config.h"

namespace qwen4 {

static constexpr uint32_t DSPARK16_MAX_BLOCK       = 24u;
static constexpr uint32_t DSPARK16_MAX_DRAFT       = 23u;     /* block_size - 1 */
static constexpr uint32_t DSPARK16_MAX_DRAFT_VOCAB = 98304u;  /* supports 32K and 98K vocabularies */
static constexpr uint32_t DSPARK16_MAX_TAPS        = 8u;
static constexpr uint32_t DSPARK16_MAX_LAYERS      = 8u;
static constexpr uint32_t DSPARK16_MAX_TOPK        = 32u;
static constexpr uint32_t DSPARK16_MAX_SEL_RANK    = 512u;
static constexpr uint32_t DSPARK16_ENGRAM_TABLES   = 8u;      /* e3_0, e3_1, e4_0, e4_1, e5_0, e5_1, e6_0, e6_1 */
static constexpr uint32_t DSPARK16_ENGRAM_MAX_ORD  = 6u;      /* up to 6-gram history */
static constexpr uint32_t DSPARK16_HC_STREAMS      = 4u;      /* Qwen4 4-stream hyper-connection */
static constexpr uint32_t DSPARK16_MAX_BATCH       = 8u;      /* max concurrent sessions / batch size B<=8 */
static constexpr uint32_t DSPARK16_MAX_SINK_PINS   = 64u;     /* max pinned attention sink tokens (e.g. 32) */

enum DSpark16QuantMode : uint32_t {
    DSPARK16_QUANT_NVFP4_FP8 = 0u, /* Default: FP8 attn/down/fc/engram + NVFP4 gate_up & 32K lm_head (~1.35 GiB, ~1.27 ms/rd) */
    DSPARK16_QUANT_FP8       = 1u, /* FP8_ROW dense projections & lm_head + FP8 WideEngram */
    DSPARK16_QUANT_BF16      = 2u  /* Exact BF16 reference precision */
};

struct DSpark16Config {
    uint32_t hidden_size         = 2048u;
    uint32_t intermediate_size   = 6144u;
    uint32_t num_layers          = 5u;
    uint32_t num_attention_heads = 16u;
    uint32_t num_kv_heads        = 2u;
    uint32_t head_dim            = 128u;
    uint32_t vocab_size          = 248320u;
    uint32_t draft_vocab_size    = 32768u;
    uint32_t block_size          = 16u;
    uint32_t sliding_window      = 2048u;
    bool     is_causal           = true;
    bool     use_conv            = true;
    float    rms_norm_eps        = 1e-6f;
    float    rope_theta          = 10000000.0f;

    int32_t  mask_token_id       = 248077;
    uint32_t conv_kernel_size    = 2u;
    uint32_t conv_group_size     = 16u;
    uint32_t selector_rank       = 256u;
    uint32_t selector_top_k      = 16u;
    bool     use_hproj_mod       = true;

    bool     has_fc_hc4          = false;
    bool     hc4_enabled         = false; /* Default OFF: raw L39 R_cur degrades live acceptance; opt-in via SPARKLES_DSPARK16_HC4=1 */
    bool     has_engram          = false;
    bool     engram_enabled      = true;
    uint32_t engram_slots        = 524288u;
    uint32_t engram_slots_56     = 524288u;
    uint32_t engram_gate_dim     = 64u;
    uint32_t engram_order        = 6u;

    /* Raw 1-based hidden_states capture IDs from config.json (e.g. [20, 24, 28, 32, 36])
     * and resolved 0-based Qwen4 transformer layer IDs (e.g. [19, 23, 27, 31, 35]). */
    std::vector<uint32_t> target_capture_layer_ids;
    std::vector<uint32_t> target_layer_ids;

    /* Configurable 64-bit multiplicative-XOR hash parameters for WideEngram-56 tables [0..7]. */
    uint64_t engram_hash_seed[DSPARK16_ENGRAM_TABLES] = {
        0x13198A2E03707344ULL, 0xA4093822299F31D0ULL,
        0x082EFA98EC4E6C89ULL, 0x452821E638D01377ULL,
        0xBE5466CF34E90C6CULL, 0xC0AC29B7C97C50DDULL,
        0x3F84D5B5B5470917ULL, 0x9216D5D98979FB1BULL
    };
    uint64_t engram_hash_mult[DSPARK16_ENGRAM_TABLES][DSPARK16_ENGRAM_MAX_ORD] = {
        {0x9E3779B97F4A7C15ULL, 0xBF58476D1CE4E5B9ULL, 0x94D049BB133111EBULL, 0xD1B54A32D192ED03ULL, 0x6A09E667F3BCC909ULL, 0xBB67AE8584CAA73BULL},
        {0x517CC1B727220A95ULL, 0x2545F4914F6CDD1DULL, 0xC6A4A7935BD1E995ULL, 0x165667B19E3779F9ULL, 0x3C6EF372FE94F82BULL, 0xA54FF53A5F1D36F1ULL},
        {0x9E3779B97F4A7C15ULL, 0xBF58476D1CE4E5B9ULL, 0x94D049BB133111EBULL, 0xD1B54A32D192ED03ULL, 0x6A09E667F3BCC909ULL, 0xBB67AE8584CAA73BULL},
        {0x517CC1B727220A95ULL, 0x2545F4914F6CDD1DULL, 0xC6A4A7935BD1E995ULL, 0x165667B19E3779F9ULL, 0x3C6EF372FE94F82BULL, 0xA54FF53A5F1D36F1ULL},
        {0x9E3779B97F4A7C15ULL, 0xBF58476D1CE4E5B9ULL, 0x94D049BB133111EBULL, 0xD1B54A32D192ED03ULL, 0x6A09E667F3BCC909ULL, 0xBB67AE8584CAA73BULL},
        {0x517CC1B727220A95ULL, 0x2545F4914F6CDD1DULL, 0xC6A4A7935BD1E995ULL, 0x165667B19E3779F9ULL, 0x3C6EF372FE94F82BULL, 0xA54FF53A5F1D36F1ULL},
        {0x9E3779B97F4A7C15ULL, 0xBF58476D1CE4E5B9ULL, 0x94D049BB133111EBULL, 0xD1B54A32D192ED03ULL, 0x6A09E667F3BCC909ULL, 0xBB67AE8584CAA73BULL},
        {0x517CC1B727220A95ULL, 0x2545F4914F6CDD1DULL, 0xC6A4A7935BD1E995ULL, 0x165667B19E3779F9ULL, 0x3C6EF372FE94F82BULL, 0xA54FF53A5F1D36F1ULL}
    };

    /* Appended fields (preserving ABI layout of all prior fields for existing callers). */
    uint32_t sink_pins           = 0u;    /* Attention sink pins at pos [0..sink_pins-1] when ctx > sliding_window */
    uint32_t chain2_stem         = 0u;    /* Optional metadata (v20_chain2_stem) */
    uint32_t max_sessions        = 1u;    /* Active KV/token session ring slots in [1..DSPARK16_MAX_BATCH] */

    uint32_t num_taps()        const { return (uint32_t)target_layer_ids.size(); }
    uint32_t num_draft()       const { return block_size > 1u ? block_size - 1u : 0u; }
    uint32_t q_dim()           const { return num_attention_heads * head_dim; }
    uint32_t kv_dim()          const { return num_kv_heads * head_dim; }
    uint32_t conv_num_groups() const { return conv_group_size > 0u ? (hidden_size / conv_group_size) : 0u; }
    uint32_t conv_proj_out()   const { return 2u * conv_kernel_size * conv_num_groups(); }
    uint32_t ring_slots(uint32_t max_ctx) const {
        const uint32_t target = (sliding_window > 0u) ? sliding_window
                              : ((max_ctx > block_size) ? max_ctx : block_size);
        uint32_t n = 256u;
        while (n < target && n < (1u << 20)) n <<= 1;
        return n;
    }
};

struct DSpark16DeviceParams {
    int32_t  block_ids[DSPARK16_MAX_BLOCK];                          /* [anchor, mask, ..., mask] */
    int64_t  prefix_len;                                             /* KV & token-history length before anchor */
    int32_t  draft_tokens[DSPARK16_MAX_DRAFT];                       /* target-vocab drafted tokens [0..gamma-1] */
    int32_t  draft_sub_ids[DSPARK16_MAX_DRAFT];                      /* compact draft-vocab IDs [0..gamma-1] */
    float    slot_prob[DSPARK16_MAX_DRAFT];                          /* per-slot selector top-1 softmax prob */
    int32_t  topk_tokens[DSPARK16_MAX_DRAFT * DSPARK16_MAX_TOPK];    /* target-vocab top-K cands per slot */
    float    topk_scores[DSPARK16_MAX_DRAFT * DSPARK16_MAX_TOPK];    /* selector-adjusted top-K scores per slot */
    int32_t  draft_count;                                            /* gamma = block_size - 1 */
    uint32_t recommended_kd;                                         /* adaptive verify width in [1..gamma] */
    float    slot0_prob;                                             /* slot-0 top-1 softmax prob */
    uint32_t engram_active;                                          /* 1 = apply WideEngram-56, 0 = bypass */
};

struct DSpark16BatchParams {
    uint32_t B;                                                      /* active batch size in [1..DSPARK16_MAX_BATCH] */
    uint32_t block_size;                                             /* active causal block width per session in [2..cfg.block_size] */
    int32_t  block_ids[DSPARK16_MAX_BATCH * DSPARK16_MAX_BLOCK];     /* [B, block_size]: [anchor, mask...] */
    int64_t  prefix_len[DSPARK16_MAX_BATCH];                         /* per-session KV & token-history prefix length */
    uint32_t session_ids[DSPARK16_MAX_BATCH];                        /* logical session slot [0..max_sessions-1] per batch row */
    int32_t  draft_tokens[DSPARK16_MAX_BATCH * DSPARK16_MAX_DRAFT];  /* [B, DSPARK16_MAX_DRAFT] target-vocab drafted tokens */
    int32_t  draft_sub_ids[DSPARK16_MAX_BATCH * DSPARK16_MAX_DRAFT]; /* [B, DSPARK16_MAX_DRAFT] compact draft-vocab IDs */
    float    slot_prob[DSPARK16_MAX_BATCH * DSPARK16_MAX_DRAFT];     /* [B, DSPARK16_MAX_DRAFT] selector top-1 probs */
    uint32_t recommended_kd[DSPARK16_MAX_BATCH];                     /* per-session adaptive verify width in [1..gamma_eff] */
    float    slot0_prob[DSPARK16_MAX_BATCH];                         /* per-session slot-0 top-1 softmax prob */
    uint32_t engram_active;                                          /* 1 = apply WideEngram-56, 0 = bypass */
};

struct DSpark16Model;
using DSpark16State = DSpark16Model;

/* Load Q4-DSpark-16 checkpoint from <dir_path> (config.json + model.safetensors) onto GPU.
 * target_embed must point to the shared Qwen4 BF16 token embedding table [vocab_size, hidden_size] on GPU. */
DSpark16Model* dspark16_load(
    const char* dir_path,
    DSpark16QuantMode quant_mode,
    bool use_cuda_graph,
    uint32_t max_ctx,
    const WeightTensor& target_embed,
    cudaStream_t stream,
    uint64_t* out_gpu_bytes = nullptr,
    bool enable_engram = true);

void dspark16_free(DSpark16Model* st);

/* Reset KV ring, token history ring, and device parameters to position 0. */
void dspark16_reset(DSpark16Model* st, cudaStream_t stream);

/* Rewind logical KV / token history prefix length to new_prefix_len (deterministic rollback). */
void dspark16_rollback(DSpark16Model* st, int64_t new_prefix_len, cudaStream_t stream);

const DSpark16Config& dspark16_config(const DSpark16Model* st);
uint64_t              dspark16_gpu_bytes(const DSpark16Model* st);
void                  dspark16_set_engram_enabled(DSpark16Model* st, bool enabled, cudaStream_t stream);
void                  dspark16_set_hc4_enabled(DSpark16Model* st, bool enabled);

/* Commit target hidden-state taps [rows, num_taps * hidden] BF16 + optional 4-stream HC [rows, 4 * hidden] BF16
 * + optional committed target token IDs [rows] int32 into KV ring & WideEngram history ring at start_pos. */
bool dspark16_commit_taps(
    DSpark16Model* st,
    const __nv_bfloat16* d_taps,
    const __nv_bfloat16* d_hc4,
    const int32_t* d_tokens,
    uint32_t rows,
    int64_t start_pos,
    cudaStream_t stream);

/* Populate d_params with [anchor_token, mask...] and prefix_len, then execute dspark16_step_graph. */
bool dspark16_draft_block(
    DSpark16Model* st,
    int32_t anchor_token,
    int64_t prefix_len,
    cudaStream_t stream);

/* Execute the single-pass block_size draft forward pass (uses captured CUDA Graph when enabled; zero host sync!). */
bool dspark16_step_graph(DSpark16Model* st, cudaStream_t stream);

/* Device pointer accessors & host readback helpers. */
const int32_t*              dspark16_draft_tokens_dev(const DSpark16Model* st);
const DSpark16DeviceParams* dspark16_params_dev(const DSpark16Model* st);
const uint32_t*             dspark16_recommended_kd_dev(const DSpark16Model* st);
bool dspark16_copy_drafts_to_host(
    DSpark16Model* st,
    int32_t* h_draft_tokens,
    float* h_slot_probs,
    uint32_t count,
    cudaStream_t stream);
bool dspark16_read_params(
    DSpark16Model* st,
    DSpark16DeviceParams* h_out,
    cudaStream_t stream);
bool dspark16_read_params_pinned(
    DSpark16Model* st,
    DSpark16DeviceParams* h_out,
    cudaStream_t stream);
/* Fast 4-byte pinned D2H readback of recommended_kd (avoids copying full 6.4 KB DSpark16DeviceParams). */
uint32_t dspark16_read_recommended_kd(
    DSpark16Model* st,
    cudaStream_t stream);

/* Launch captured single-pass draft CUDA Graph directly when d_params was already populated on GPU. */
bool dspark16_launch_draft_only(DSpark16Model* st, cudaStream_t stream);

/* Query whether single-slot draft CUDA Graph is ready for zero-sync 1-round-ahead overlap. */
bool dspark16_overlap_ready(const DSpark16Model* st);

/* Fused host-known tap commit + next-round draft_block (zero host sync between commit & draft). */
bool dspark16_commit_taps_and_draft_block(
    DSpark16Model* st,
    const __nv_bfloat16* d_taps,
    const __nv_bfloat16* d_hc4,
    const int32_t* d_tokens,
    uint32_t rows,
    int64_t start_pos,
    int32_t next_anchor,
    cudaStream_t stream);

/* Zero-sync device-driven 1-round-ahead tap commit + optional next-round draft_block!
 * Reads n_acc = min(max_rows - 1, *d_n_acc) and pos0 = *d_pos0 on GPU, commits (n_acc + 1) rows
 * of d_taps/d_hc4/d_vtoks into KV & token rings using fused multi-layer kernels, and when
 * launch_draft is true, populates d_params with next_anchor = d_ver_argmax[n_acc] and
 * prefix_len = pos0 + n_acc + 1 and executes draft_block in the SAME captured CUDA Graph! */
bool dspark16_commit_taps_from_dev_and_draft(
    DSpark16Model* st,
    const __nv_bfloat16* d_taps,
    const __nv_bfloat16* d_hc4,
    const int32_t* d_vtoks,
    const int32_t* d_ver_argmax,
    const uint32_t* d_n_acc,
    const uint32_t* d_pos0,
    uint32_t max_rows,
    bool launch_draft,
    cudaStream_t stream);

/* Diagnostic / parity readback helpers (BF16 final pred_h [gamma, E] and unary top-K). */
bool dspark16_copy_pred_h_to_host(DSpark16Model* st, __nv_bfloat16* h_out, cudaStream_t stream);
bool dspark16_copy_unary_topk_to_host(
    DSpark16Model* st,
    int32_t* h_sub_ids,
    float* h_logits,
    cudaStream_t stream);

/* Multi-session & weight-shared batched B=2..8 drafting API (purely additive; B=1 pays 0 extra VRAM). */
bool dspark16_enable_batch(
    DSpark16Model* st,
    uint32_t max_sessions,
    cudaStream_t stream);

void dspark16_reset_session(
    DSpark16Model* st,
    uint32_t session_id,
    cudaStream_t stream);

void dspark16_rollback_session(
    DSpark16Model* st,
    uint32_t session_id,
    int64_t new_prefix_len,
    cudaStream_t stream);

bool dspark16_commit_taps_session(
    DSpark16Model* st,
    uint32_t session_id,
    const __nv_bfloat16* d_taps,
    const __nv_bfloat16* d_hc4,
    const int32_t* d_tokens,
    uint32_t rows,
    int64_t start_pos,
    cudaStream_t stream);

/* Weight-shared batched causal block draft for B in [1..max_sessions] sessions with block width
 * batch_block_size in [2..cfg.block_size] (0 => cfg.block_size).
 * Because Q4-DSpark attention & grouped conv are strictly causal, slots [0..batch_block_size-2]
 * match single-slot drafting identically while sharing all backbone + lm_head weight reads across B! */
bool dspark16_draft_batch(
    DSpark16Model* st,
    uint32_t B,
    const uint32_t* h_session_ids,
    const int32_t* h_anchor_tokens,
    const int64_t* h_prefix_lens,
    uint32_t batch_block_size,
    cudaStream_t stream);

bool dspark16_read_batch_params(
    DSpark16Model* st,
    DSpark16BatchParams* h_out,
    cudaStream_t stream);

const DSpark16BatchParams* dspark16_batch_params_dev(const DSpark16Model* st);

} /* namespace qwen4 */
