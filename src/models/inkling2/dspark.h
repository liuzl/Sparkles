#pragma once
/*
 * DSpark Block-8 RNN Speculative Drafter for thinkingmachines/Inkling-2-Mini
 * on NVIDIA DGX Spark (GB10, sm_121a, CUDA 13.5).
 *
 * Pure host header (ZERO __device__ / __global__ code) so inkling2_engine.cu
 * compiles cleanly without extra ptxas overhead.
 *
 * Implements the verified Inkling-2-Mini DSpark (`rnn_hidden`) drafter:
 *   - DFlare 4-tap softmax fusion (`fuse_weight [4, 4]`) + plain-w RMSNorm
 *   - 3-layer Block-8 bidirectional draft transformer (layers 0,2 local W=1024;
 *     layer 1 full context; GQA 24/8, D=128, NeoX RoPE theta=1e6, SwiGLU I=9216)
 *   - 1-gate Markov RNN head (`markov_rank=256`) with load-time FP32 folded
 *     unembed (`F = U @ hidden_out.weight`, `d = U @ hidden_out.bias`)
 *   - Supports exact BF16, on-load FP8_ROW, and on-load NVFP4 drafter modes
 *   - Full CUDA Graph capture for 7-token `draft_block()` cycles
 */

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <stdint.h>
#include <stddef.h>

namespace inkling2 {

static constexpr uint32_t DSPARK_BLOCK_SIZE         = 8u;
static constexpr uint32_t DSPARK_NUM_DRAFT          = 7u;  /* block_size - 1 */
static constexpr uint32_t DSPARK_MAX_DRAFT          = DSPARK_NUM_DRAFT;
static constexpr uint32_t DSPARK_NUM_TAPS           = 4u;  /* target_layer_ids = [5, 23, 41, 48] */
static constexpr uint32_t DSPARK_NUM_LAYERS         = 3u;
static constexpr uint32_t DSPARK_MAX_COMMIT_STRIDE  = 16u; /* max tap_stride / accept_len for K_ver <= 16 */
static constexpr uint32_t DSPARK_CHAINED_BLOCK_SIZE = 16u; /* anchor + 15 chained draft tokens */
static constexpr uint32_t DSPARK_CHAINED_NUM_DRAFT  = 15u; /* 7 (block 1) + 8 (block 2) */
static constexpr uint32_t DSPARK_SPECIAL_TAIL_START = 199998u; /* 60 special/control tokens [199998..200057] */
static constexpr uint32_t DSPARK_LEVIATHAN_MAX_K    = 20u; /* Compact Top-Kd support for lossless Leviathan verify */

/* Cached runtime env controls for lossless per-slot Leviathan sampled DSpark shaping:
 *   SPARKLES_DSPARK_LEVIATHAN_SHAPE (1=shaped Top-Kd stochastic Leviathan [default ON], 0=opt-out greedy)
 *   SPARKLES_DSPARK_DRAFT_TAU       (slot-0 temperature multiplier on target temp, default 1.0)
 *   SPARKLES_DSPARK_SLOT_TAU_SLOPE  (per-slot additive multiplier delta across slots 0..K-1, default 0.02)
 *   SPARKLES_DSPARK_DRAFT_TOPK      (explicit cap K_d in [1..20], 0=auto min(target_top_k, 16) or 16)
 *   SPARKLES_DSPARK_DRAFT_PRESENCE  (1=apply target presence_penalty to draft candidates, default 1) */
struct DSparkLeviathanEnvConfig {
    bool     enabled        = true;
    float    draft_tau      = 1.0f;
    float    slot_tau_slope = 0.02f;
    uint32_t draft_topk     = 0u;
    bool     apply_presence = true;
};

bool                     dspark_leviathan_shape_enabled();
DSparkLeviathanEnvConfig dspark_get_leviathan_env_config();

/* Exact compact Top-Kd (Kd <= 20) draft proposal distribution for one draft slot (176 B/slot).
 * ABI-identical to Ink2DraftDist; when k_eff == 0, target verification uses greedy point-mass q(x) = 1[x == dtok]. */
struct DSparkDraftDist {
    int32_t  cand_id[DSPARK_LEVIATHAN_MAX_K];
    float    cand_prob[DSPARK_LEVIATHAN_MAX_K];
    uint32_t k_eff;
    int32_t  chosen_tok;
    float    chosen_prob;
    uint32_t _pad;
};
static_assert(sizeof(DSparkDraftDist) == 176u, "DSparkDraftDist ABI must be 176 bytes/slot");

/* Per-slot stochastic draft-shaping control read by sampled draft kernels & CUDA Graphs. */
struct DSparkDraftSampleCfg {
    uint32_t        active;
    float           target_temp;
    float           target_top_p;
    float           target_min_p;
    uint32_t        target_top_k;
    uint64_t        seed;
    uint64_t        counter;
    float           draft_tau;
    float           slot_tau_slope;
    uint32_t        draft_topk;
    float           presence_penalty;
    uint32_t        presence_slot;
    uint32_t        presence_words;
    uint32_t        apply_presence;
    const uint32_t* d_presence_bits;
};

enum DSparkQuantMode : uint32_t {
    DSPARK_QUANT_BF16  = 0u,
    DSPARK_QUANT_FP8   = 1u,
    DSPARK_QUANT_NVFP4 = 2u
};

struct DSparkConfig {
    uint32_t hidden_size         = 2304u;
    uint32_t intermediate_size   = 9216u;
    uint32_t num_layers          = 3u;
    uint32_t num_attention_heads = 24u;
    uint32_t num_kv_heads        = 8u;
    uint32_t head_dim            = 128u;
    uint32_t vocab_size          = 201024u;
    uint32_t unpadded_vocab_size = 200058u;
    uint32_t sliding_window_size = 1024u;
    uint32_t block_size          = 8u;
    uint32_t markov_rank         = 256u;
    float    rms_norm_eps        = 1e-6f;
    float    rope_theta          = 1000000.0f;
    float    final_logit_softcap = 30.0f;
    uint32_t target_layer_ids[DSPARK_NUM_TAPS]  = {5u, 23u, 41u, 48u};
    uint8_t  is_local_layer[DSPARK_NUM_LAYERS]  = {1u, 0u, 1u};

    uint32_t num_draft() const { return block_size > 1u ? block_size - 1u : 0u; }
    uint32_t q_dim()     const { return num_attention_heads * head_dim; }
    uint32_t kv_dim()    const { return num_kv_heads * head_dim; }
};

/* Fixed-address device control block read by the captured CUDA Graph. */
struct DSparkDeviceParams {
    int32_t  anchor_token;                /* anchor token ID (slot 0) */
    int32_t  pos;                         /* committed context length C before anchor */
    int32_t  draft_out[DSPARK_NUM_DRAFT]; /* drafted token IDs y_1..y_7 */
    int32_t  _pad0;
    uint64_t rng_seed;                    /* seed for stochastic sampling mode */
    float    temperature;                 /* <= 0 => greedy argmax; > 0 => stochastic */
    float    top_p;                       /* (0, 1] nucleus threshold */
    int32_t  top_k;                       /* <= 0 => disabled */
    int32_t  _pad1;
};

/* Optional diagnostic outputs for eager parity inspection (all nullable). */
struct DSparkDebugOutputs {
    __nv_bfloat16* d_layer_out[DSPARK_NUM_LAYERS] = {nullptr, nullptr, nullptr}; /* [8, H] each */
    __nv_bfloat16* d_final_h    = nullptr; /* [8, H] BF16 */
    float*         d_rnn_s      = nullptr; /* [7, markov_rank] FP32 */
    float*         d_rnn_l      = nullptr; /* [7, markov_rank] FP32 */
    float*         d_base_b     = nullptr; /* [7, V] FP32 (B[i] + d, pre-softcap) */
    float*         d_logits     = nullptr; /* [7, V] FP32 (post softcap) */
};

struct DSparkState;

/* Load DSpark checkpoint from <model_dir> (config.json + mtp.safetensors).
 *
 * Borrowed non-owning device pointers from the target Inkling-2-Mini engine:
 *   - d_target_embed      : [vocab_size, hidden_size] BF16 (model.llm.embed.weight)
 *   - d_target_embed_norm : [hidden_size] BF16             (model.llm.embed_norm.weight)
 *   - d_target_unembed    : [unpadded_vocab_size, hidden_size] BF16 (model.llm.unembed.weight[:200058])
 *
 * Folds F = U @ hidden_out.weight and d = U @ hidden_out.bias in exact FP32 on load,
 * optionally quantizes drafter projections + U_draft + F_draft to FP8 or NVFP4,
 * and captures the full 7-token draft_block() CUDA Graph when use_cuda_graph is true.
 */
DSparkState* dspark_load(
    const char* model_dir,
    DSparkQuantMode quant_mode,
    bool use_cuda_graph,
    uint32_t max_ctx,
    const __nv_bfloat16* d_target_embed,
    const __nv_bfloat16* d_target_embed_norm,
    const __nv_bfloat16* d_target_unembed,
    cublasHandle_t cublas,
    cudaStream_t stream,
    uint64_t* out_gpu_bytes = nullptr);

/* Extended single-slot loader with opt-in Layer-1 Group-32 FP8 E4M3 KV cache (`kv_fp8`). */
DSparkState* dspark_load_ex(
    const char* model_dir,
    DSparkQuantMode quant_mode,
    bool use_cuda_graph,
    uint32_t max_ctx,
    const __nv_bfloat16* d_target_embed,
    const __nv_bfloat16* d_target_embed_norm,
    const __nv_bfloat16* d_target_unembed,
    cublasHandle_t cublas,
    cudaStream_t stream,
    uint64_t* out_gpu_bytes,
    bool kv_fp8);

void dspark_free(DSparkState* st);

/* Reset context length and f_rnn state for a fresh sequence. */
void dspark_reset(DSparkState* st, cudaStream_t stream);

const DSparkConfig& dspark_config(const DSparkState* st);
DSparkQuantMode     dspark_quant_mode(const DSparkState* st);
uint64_t            dspark_gpu_bytes(const DSparkState* st);
bool                dspark_is_kv_fp8(const DSparkState* st);

/* Dynamic zero-extra-graph single-band vocabulary shortlist API:
 * At load time, DSpark permutes its output head rows (U_draft, F_draft, d_draft) into a
 * deterministic bijection `rank -> orig_tok_id` built from `<model_dir>/tokenizer.json`:
 *   - Ranks [0 .. 60)                     : all 60 special/control tokens [199998..200057]
 *   - Ranks [60 .. ascii_vocab_limit)     : all ASCII/space/newline/tab tokens sorted by
 *                                           Len3+Interleaved priority (103,343 total on Inkling-2-Mini)
 *   - Ranks [ascii_vocab_limit .. V)      : non-ASCII tokens in original ID order
 * Setting `v_limit` restricts DSpark unembed & Markov argmax to the single contiguous prefix
 * [0, v_limit) via a fixed-address device scalar read inside captured CUDA Graphs (ZERO re-capture,
 * ZERO extra VRAM), while always outputting original token IDs.
 * Default v_limit = unpadded_vocab_size (200058, 100% bit-exact with unpermuted full-vocab). */
uint32_t*       dspark_vocab_limit_device_ptr(DSparkState* st);
bool            dspark_set_vocab_limit(DSparkState* st, uint32_t v_limit, cudaStream_t stream);
uint32_t        dspark_get_vocab_limit(const DSparkState* st);
uint32_t        dspark_ascii_vocab_limit(const DSparkState* st);
uint32_t        dspark_tok_to_rank(const DSparkState* st, int32_t tok_id);
const uint32_t* dspark_tok_to_rank_table(const DSparkState* st);
bool            dspark_has_vocab_perm(const DSparkState* st);

/* Project & append `count` committed target tokens starting at `start_pos` into
 * DSpark's context KV caches (local ring W=1024 on layers 0 & 2; full cache on layer 1)
 * and update fixed-address `d_f_rnn` from the last committed token (count - 1).
 *
 * d_taps[0..3] each point to `[count, hidden_size]` BF16 hidden states tapped at
 * target_layer_ids = {5, 23, 41, 48}.
 * If d_debug_c_out != nullptr, writes DFlare fused outputs `[4, count, hidden_size]` BF16.
 */
bool dspark_commit_context_tokens(
    DSparkState* st,
    const __nv_bfloat16* const d_taps[DSPARK_NUM_TAPS],
    uint32_t count,
    int32_t start_pos,
    cudaStream_t stream,
    __nv_bfloat16* d_debug_c_out = nullptr);

/* Packed overload where d_taps_packed has layout `[count, 4, hidden_size]` BF16. */
bool dspark_commit_context_tokens_packed(
    DSparkState* st,
    const __nv_bfloat16* d_taps_packed,
    uint32_t count,
    int32_t start_pos,
    cudaStream_t stream,
    __nv_bfloat16* d_debug_c_out = nullptr);

/* Run full 7-token greedy DSpark draft cycle for `anchor_token` at context length `pos`.
 * Uses the captured CUDA Graph when enabled; writes 7 drafted tokens to `dspark_draft_out_dev(st)`. */
bool dspark_draft_block(
    DSparkState* st,
    int32_t anchor_token,
    int32_t pos,
    cudaStream_t stream);

/* Variable-depth B=1 greedy DSpark draft cycle for `num_draft` in [1..7].
 * Runs the Block-8 draft transformer + `num_draft`-row unembed + `num_draft` Markov RNN steps
 * (100% bit-exact prefix match with `dspark_draft_block`!), using dedicated per-K CUDA Graphs. */
bool dspark_draft_block_k(
    DSparkState* st,
    int32_t anchor_token,
    int32_t pos,
    uint32_t num_draft,
    cudaStream_t stream);

/* Zero-host-sync CUDA-Graphed draft launch when `d_params` (anchor_token, pos) and `d_f_rnn`
 * were already populated on GPU by the target engine's verify/commit kernel. */
bool dspark_draft_block_device(
    DSparkState* st,
    cudaStream_t stream);

/* Variable-depth (`num_draft` in [1..7]) zero-host-sync device-params overload. */
bool dspark_draft_block_k_device(
    DSparkState* st,
    uint32_t num_draft,
    cudaStream_t stream);

/* Eagerly warm & capture B=1 CUDA Graphs for the given `K_draft` ladder (each in [1..7]),
 * eliminating lazy graph captures during live serving. Resets slot-0 draft scratch when done. */
bool dspark_warmup_b1_graphs(
    DSparkState* st,
    const uint32_t* k_draft_list,
    uint32_t num_k,
    bool include_sampled,
    cudaStream_t stream);

/* Eager draft cycle with optional intermediate tensor dumps for mathematical parity testing. */
bool dspark_draft_block_debug(
    DSparkState* st,
    int32_t anchor_token,
    int32_t pos,
    const DSparkDebugOutputs& dbg,
    cudaStream_t stream);

/* Stochastic (`temperature > 0`) 7-token draft cycle with optional draft probability output [7] FP32
 * and optional full post-softcap draft logits output [7, unpadded_vocab_size] FP32. */
bool dspark_draft_block_stochastic(
    DSparkState* st,
    int32_t anchor_token,
    int32_t pos,
    float temperature,
    float top_p,
    int32_t top_k,
    uint64_t rng_seed,
    float* d_draft_probs_out,
    cudaStream_t stream,
    float* d_draft_logits_out = nullptr);

/* Fixed-address device pointer accessors for zero-sync GPU integration & CUDA Graph wiring. */
DSparkDeviceParams* dspark_params_dev(DSparkState* st);
int32_t*            dspark_anchor_dev(DSparkState* st);
int32_t*            dspark_pos_dev(DSparkState* st);
__nv_bfloat16*      dspark_f_rnn_dev(DSparkState* st);
const int32_t*      dspark_draft_out_dev(const DSparkState* st);

/* Async copy of drafted 7 token IDs to host memory (caller synchronizes stream if needed). */
bool dspark_copy_drafts_to_host(
    DSparkState* st,
    int32_t host_out[DSPARK_NUM_DRAFT],
    cudaStream_t stream);

/* ============================================================================
 * Multi-Slot Batched DSpark API (100% additive; preserves all single-slot APIs)
 * ============================================================================ */

/* Load DSpark with per-slot context KV caches & RNN states for up to `max_slots`
 * concurrent sequences (e.g. 16 or 32). Slot 0 remains 100% compatible with all
 * single-slot APIs above. */
DSparkState* dspark_load_batched(
    const char* model_dir,
    DSparkQuantMode quant_mode,
    bool use_cuda_graph,
    uint32_t max_ctx,
    uint32_t max_slots,
    const __nv_bfloat16* d_target_embed,
    const __nv_bfloat16* d_target_embed_norm,
    const __nv_bfloat16* d_target_unembed,
    cublasHandle_t cublas,
    cudaStream_t stream,
    uint64_t* out_gpu_bytes = nullptr);

/* Extended multi-slot loader with opt-in Layer-1 Group-32 FP8 E4M3 KV cache (`kv_fp8`).
 * Layers 0 & 2 (local W=1024 rings) remain BF16; Layer 1 (full context) uses Group-32 FP8 + FP16 scales. */
DSparkState* dspark_load_batched_ex(
    const char* model_dir,
    DSparkQuantMode quant_mode,
    bool use_cuda_graph,
    uint32_t max_ctx,
    uint32_t max_slots,
    const __nv_bfloat16* d_target_embed,
    const __nv_bfloat16* d_target_embed_norm,
    const __nv_bfloat16* d_target_unembed,
    cublasHandle_t cublas,
    cudaStream_t stream,
    uint64_t* out_gpu_bytes,
    bool kv_fp8);

uint32_t dspark_max_slots(const DSparkState* st);

/* Reset a single slot's context length and f_rnn state. */
void dspark_reset_slot(DSparkState* st, uint32_t slot, cudaStream_t stream);

/* Per-slot context commit (e.g. after prefill on any slot in 0..max_slots-1). */
bool dspark_commit_context_tokens_slot(
    DSparkState* st,
    uint32_t slot,
    const __nv_bfloat16* const d_taps[DSPARK_NUM_TAPS],
    uint32_t count,
    int32_t start_pos,
    cudaStream_t stream,
    __nv_bfloat16* d_debug_c_out = nullptr);

bool dspark_commit_context_tokens_packed_slot(
    DSparkState* st,
    uint32_t slot,
    const __nv_bfloat16* d_taps_packed,
    uint32_t count,
    int32_t start_pos,
    cudaStream_t stream,
    __nv_bfloat16* d_debug_c_out = nullptr);

/* Batched multi-slot commit after M = B * 8 target verify:
 *   - `d_packed_taps_batch`: `[B, 8, 4, H]` BF16 (stride 8 tokens per slot)
 *   - `slot_ids`, `accept_lens` (each in 1..8), `start_positions`: host arrays of length B
 *     (staged asynchronously via pinned memory). */
bool dspark_commit_context_batch(
    DSparkState* st,
    uint32_t B,
    const uint32_t* slot_ids,
    const __nv_bfloat16* d_packed_taps_batch,
    const uint32_t* accept_lens,
    const int32_t* start_positions,
    cudaStream_t stream);

/* Zero-host-sync device-metadata overload of dspark_commit_context_batch. */
bool dspark_commit_context_batch_device(
    DSparkState* st,
    uint32_t B,
    const uint32_t* d_slot_ids,
    const __nv_bfloat16* d_packed_taps_batch,
    const uint32_t* d_accept_lens,
    const int32_t* d_start_positions,
    cudaStream_t stream);

/* Batched multi-slot 7-token greedy draft across B concurrent slots in ONE pass:
 *   - Writes 8-token block `[anchor_tokens[b], y_1..y_7]` to
 *     `d_out_draft_tokens_stride8[b * 8 .. b * 8 + 7]` (ready for M = B * 8 verify)
 *   - Also mirrors `y_1..y_7` into `d_params[slot_ids[b]].draft_out`.
 *   - `slot_ids`, `anchor_tokens`, `start_positions`: host arrays of length B. */
bool dspark_draft_block_batch(
    DSparkState* st,
    uint32_t B,
    const uint32_t* slot_ids,
    const int32_t* anchor_tokens,
    const int32_t* start_positions,
    int32_t* d_out_draft_tokens_stride8,
    cudaStream_t stream);

/* Zero-host-sync device-metadata overload of dspark_draft_block_batch. */
bool dspark_draft_block_batch_device(
    DSparkState* st,
    uint32_t B,
    const uint32_t* d_slot_ids,
    const int32_t* d_anchor_tokens,
    const int32_t* d_start_positions,
    int32_t* d_out_draft_tokens_stride8,
    cudaStream_t stream);

/* Variable-K (`1 <= num_draft <= 7`, e.g. num_draft=3 for K_ver=4) batched multi-slot greedy draft:
 *   - Runs the 3-layer Block-8 draft transformer + `num_draft`-token unembed + `num_draft` Markov RNN steps
 *     (exact 100% token prefix match to num_draft=7 across BF16/FP8/NVFP4!).
 *   - Writes `num_draft + 1` tokens `[anchor_tokens[b], y_1..y_{num_draft}]` into stride-8 slots
 *     `d_out_draft_tokens_stride8[b * 8 .. b * 8 + num_draft]`.
 *   - Mirrors `y_1..y_{num_draft}` into `d_params[slot_ids[b]].draft_out[0..num_draft-1]`.
 *   - Supports B up to st->max_slots (including B = 32 with zero-sync DSparkBatchMeta32 staging). */
bool dspark_draft_block_batch_k(
    DSparkState* st,
    uint32_t B,
    uint32_t num_draft,
    const uint32_t* slot_ids,
    const int32_t* anchor_tokens,
    const int32_t* start_positions,
    int32_t* d_out_draft_tokens_stride8,
    cudaStream_t stream);

/* Zero-host-sync device-metadata overload of dspark_draft_block_batch_k. */
bool dspark_draft_block_batch_k_device(
    DSparkState* st,
    uint32_t B,
    uint32_t num_draft,
    const uint32_t* d_slot_ids,
    const int32_t* d_anchor_tokens,
    const int32_t* d_start_positions,
    int32_t* d_out_draft_tokens_stride8,
    cudaStream_t stream);

/* Variable-stride batched commit for `K_ver = tap_stride` (`1 <= tap_stride <= 16`, e.g. 4, 8, or 16):
 *   - `d_packed_taps_batch`: `[B, tap_stride, 4, H]` BF16
 *   - `accept_lens[b]` in `0..tap_stride` (e.g. 1..16 when K_ver=16). */
bool dspark_commit_context_batch_k(
    DSparkState* st,
    uint32_t B,
    uint32_t tap_stride,
    const uint32_t* slot_ids,
    const __nv_bfloat16* d_packed_taps_batch,
    const uint32_t* accept_lens,
    const int32_t* start_positions,
    cudaStream_t stream);

/* Zero-host-sync device-metadata overload of dspark_commit_context_batch_k. */
bool dspark_commit_context_batch_k_device(
    DSparkState* st,
    uint32_t B,
    uint32_t tap_stride,
    const uint32_t* d_slot_ids,
    const __nv_bfloat16* d_packed_taps_batch,
    const uint32_t* d_accept_lens,
    const int32_t* d_start_positions,
    cudaStream_t stream);

/* Prefix-cache snapshot support (works with host or device buffers via cudaMemcpyDefault).
 * Dynamic pos-sized API stores ONLY valid rows [0, min(pos, kv_slots)) per layer plus f_rnn
 * and DSparkDeviceParams, avoiding full max_ctx allocation and VMM over-mapping. */
size_t dspark_snapshot_bytes_for_pos(const DSparkState* st, uint32_t pos);

bool dspark_save_slot_snapshot_pos(
    const DSparkState* st,
    uint32_t slot,
    uint32_t pos,
    void* dst_buf,
    cudaStream_t stream);

bool dspark_restore_slot_snapshot_pos(
    DSparkState* st,
    uint32_t slot,
    uint32_t saved_pos,
    const void* src_buf,
    int32_t restored_pos,
    cudaStream_t stream);

/* Legacy full-max_ctx snapshot API (delegates to *_pos with pos = max_ctx). */
size_t dspark_snapshot_bytes(const DSparkState* st);

bool dspark_save_slot_snapshot(
    const DSparkState* st,
    uint32_t slot,
    void* dst_buf,
    cudaStream_t stream);

bool dspark_restore_slot_snapshot(
    DSparkState* st,
    uint32_t slot,
    const void* src_buf,
    int32_t restored_pos,
    cudaStream_t stream);

/* Per-slot device pointer accessors. */
DSparkDeviceParams* dspark_slot_params_dev(DSparkState* st, uint32_t slot);
__nv_bfloat16*      dspark_slot_f_rnn_dev(DSparkState* st, uint32_t slot);

/* ============================================================================
 * Chained 2-Step DSpark API (K_ver = 16: anchor + 15 draft tokens, 100% additive)
 * ============================================================================
 * Block 1 produces [anchor, d0..d6] (100% bit-exact identical to dspark_draft_block).
 * Block 2 produces [d7..d14] WITHOUT mutating committed context KV caches.
 * Output buffer `dspark_chained16_out_dev(st)` holds 16 INT32s: [anchor, d0..d14].
 * `dspark_draft_out_dev(st)` also remains populated with Block 1's [d0..d6]. */

bool dspark_draft_block_chained16(
    DSparkState* st,
    int32_t anchor_token,
    int32_t pos,
    cudaStream_t stream);

/* Zero-host-sync CUDA-Graphed Chained-16 launch when `d_params` (anchor_token, pos)
 * and `d_f_rnn` were already populated on GPU by the target engine. */
bool dspark_draft_block_chained16_device(
    DSparkState* st,
    cudaStream_t stream);

/* Fixed-address [16] INT32 device output: [anchor, d0..d14]. */
const int32_t* dspark_chained16_out_dev(const DSparkState* st);

/* Async copy of 16 tokens [anchor, d0..d14] to host memory. */
bool dspark_copy_chained16_to_host(
    DSparkState* st,
    int32_t host_out[DSPARK_CHAINED_BLOCK_SIZE],
    cudaStream_t stream);

/* ============================================================================
 * Zero-`-lcuda` CUDA VMM Demand-Paged Layer-1 KV Control & Diagnostics
 * ============================================================================
 * Layer-1 full-context KV reserves a fixed virtual address range upfront so
 * captured CUDA Graphs never recapture, while physically backing and zeroing
 * only 2/4 MiB chunks touched up to `(slot, pos_end)`. Lock-free O(1) fast path. */

bool dspark_ensure_kv_mapped(
    DSparkState* st,
    uint32_t slot,
    uint32_t pos_end,
    cudaStream_t stream);

void dspark_vmm_stats(
    const DSparkState* st,
    bool* out_active,
    uint64_t* out_reserved_bytes,
    uint64_t* out_mapped_bytes);

/* ============================================================================
 * Lossless Leviathan Per-Slot Sampled DSpark API (B=1 & Batched B=2..32)
 * ============================================================================
 * - Device buffer `dspark_draft_dists_dev(st)` has layout `[max_slots, DSPARK_MAX_DRAFT]`
 *   with stride `DSPARK_MAX_DRAFT` (176 B/slot, ABI-identical to Ink2DraftDist).
 * - Heterogeneous per-slot: greedy slots (active==0, temp<=0, or top_k==1) stay exact
 *   argmax with `k_eff == 0`; stochastic slots sample from exact calibrated Top-Kd q_j
 *   (respecting active `d_v_limit` shortlist & mapping back to original vocab IDs) and
 *   feed `chosen_tok` into the next Markov RNN step.
 * - When all slots are greedy or SPARKLES_DSPARK_LEVIATHAN_SHAPE=0, routes directly to
 *   the greedy CUDA Graph with 0.0% overhead. */

const DSparkDraftDist* dspark_draft_dists_dev(const DSparkState* st);

bool dspark_draft_sampled(
    DSparkState* st,
    int32_t anchor_token,
    int32_t pos,
    const DSparkDraftSampleCfg* cfg,
    cudaStream_t stream);

/* Variable-depth (`num_draft` in [1..7]) B=1 Lossless Leviathan sampled DSpark draft cycle
 * (100% bit-exact prefix match with `dspark_draft_sampled` for both tokens & DSparkDraftDist!). */
bool dspark_draft_sampled_k(
    DSparkState* st,
    int32_t anchor_token,
    int32_t pos,
    uint32_t num_draft,
    const DSparkDraftSampleCfg* cfg,
    cudaStream_t stream);

bool dspark_draft_batch_k_sampled(
    DSparkState* st,
    uint32_t B,
    uint32_t num_draft,
    const uint32_t* slot_ids,
    const int32_t* anchor_tokens,
    const int32_t* start_positions,
    const DSparkDraftSampleCfg* sample_cfgs,
    int32_t* d_out_draft_tokens_stride8,
    cudaStream_t stream);

/* Device-metadata overload for external CUDA Graph capture (B=1..max_slots, K=1..7). */
bool dspark_draft_batch_k_sampled_device(
    DSparkState* st,
    uint32_t B,
    uint32_t num_draft,
    const uint32_t* d_slot_ids,
    const int32_t* d_anchor_tokens,
    const int32_t* d_start_positions,
    const DSparkDraftSampleCfg* d_sample_cfgs,
    int32_t* d_out_draft_tokens_stride8,
    cudaStream_t stream);

} /* namespace inkling2 */
