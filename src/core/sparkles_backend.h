#pragma once
/*
 * Coarse-Grained Per-Step Backend Boundary for Sparkles Serving Engine.
 *
 * Architectural invariant (ds4-style bespoke kernel philosophy):
 *   - Methods on SparklesBackend are invoked at most ONCE per scheduler tick
 *     (prefill wave, decode batch, speculative step, or prefix-cache snapshot).
 *   - NEVER place per-layer, per-op, or tensor-descriptor virtual calls inside
 *     a model's forward pass. Every backend owns 100% of its compile-time
 *     specialized SM121 CUDA kernels, memory layout, CUDA 13.5 SWITCH graphs,
 *     and speculative drafters.
 */

#include "core/sparkles_types.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace sparkles {

/* Opaque handle for a backend's per-slot recurrent/hybrid/speculative state snapshot.
 * Backends without recurrent state (pure paged-KV Transformers) set
 * caps().uses_state_snapshots = false and may ignore snapshot pointers. */
using BackendSnapshot = void*;

enum class BatchSpecMode : uint8_t {
    BLOCK_SPEC = 0, /* Multi-token block/suffix drafter (e.g. DFlash2 + SuffixIndex, up to 16 tok/slot) */
    MTP1       = 1  /* 1-step Multi-Token Prediction (1..4 tok/slot) */
};

struct BatchSpecResult {
    static constexpr uint32_t MAX_EMIT_PER_SLOT = 16u;

    /* Caller-allocated buffers: out_tokens_stride8[B * MAX_EMIT_PER_SLOT], out_counts[B].
     * Field name retained for source compatibility; per-slot stride is MAX_EMIT_PER_SLOT (16). */
    int32_t*  out_tokens_stride8 = nullptr;
    uint32_t* out_counts         = nullptr;
    uint64_t  drafted            = 0ull;
    uint64_t  accepted           = 0ull;
    bool      ran_block_verify   = false;
    uint32_t  req_kd             = 0u; /* Input: 0 = backend default batch_mtp_depth, 1..batch_mtp_depth when caps.mtp_adaptive */
    uint32_t  used_kd            = 0u; /* Output (optional): actual MTP draft depth executed by backend */
};

struct BackendCapabilities {
    std::string          model_arch;              /* e.g. "qwen4", "inkling2" */
    std::string          default_model_name;      /* e.g. "Qwen4-35B-A3B" */
    uint32_t             max_batch          = 1u;
    uint32_t             max_ctx            = 4096u;
    uint32_t             vocab_size         = 0u;
    uint32_t             prefill_chunk_cap  = 0u; /* 0 = unlimited */
    bool                 paged_kv           = false;
    uint32_t             kv_page_tokens     = 16u;
    uint32_t             kv_pool_pages      = 0u;
    uint32_t             max_pages_per_seq  = 0u;
    bool                 uses_state_snapshots = false; /* Hybrid recurrent state (GDN/PLE/Mamba/etc.) */
    std::vector<int32_t> eos_token_ids;

    /* Speculative decoding capability hints for SparklesScheduler */
    bool                 has_speculation      = false; /* Single-user slot-0 speculative fast path */
    bool                 has_block_spec       = false; /* Block/parallel drafter (e.g. DFlash2) */
    bool                 has_batch_block_spec = false;
    uint32_t             batch_block_spec_cap = 0u;
    uint32_t             max_block_spec_emit  = BatchSpecResult::MAX_EMIT_PER_SLOT;
    bool                 has_mtp              = false; /* Built-in MTP drafter */
    bool                 has_batch_mtp        = false;
    uint32_t             batch_mtp_cap        = 0u;
    uint32_t             batch_mtp_depth      = 0u;    /* Draft depth kd in [1..3] for Batched MTP */
    bool                 mtp_adaptive         = false; /* Dynamic per-step Batched MTP depth kd in [1..batch_mtp_depth] */
    bool                 has_suffix_spec      = false; /* Per-slot CPU SuffixIndex n-gram drafter */

    /* Multimodal / vision capability hints */
    bool                 has_vision           = false;
    int32_t              image_token_id       = -1;
    uint32_t             vision_spatial_merge = 2u;

    /* Teacher-forced prompt logprobs & single-slot decode logprob capability */
    bool                 has_prompt_logprobs  = false;

    /* Recommended default sampling hints (applied only when omitted by caller) */
    float                default_min_p        = 0.0f;

    bool is_eos_token(int32_t tok) const {
        for (int32_t id : eos_token_ids) {
            if (tok == id) return true;
        }
        return false;
    }
};

class SparklesBackend {
public:
    virtual ~SparklesBackend() = default;

    /* ---- 1. Static / Runtime Capabilities & Telemetry ---- */
    virtual const BackendCapabilities& caps() const = 0;
    virtual double gpu_allocated_gb() const = 0;
    virtual std::vector<HealthField> extra_health_fields() const { return {}; }

    /* ---- 2. Lifecycle, CUDA Graph Warmup & Stream Sync ---- */
    virtual bool warmup_serving_graphs(double* out_warmup_ms = nullptr) {
        if (out_warmup_ms) *out_warmup_ms = 0.0;
        return true;
    }
    virtual uint64_t lazy_graph_captures() const { return 0ull; }
    virtual void sync_stream() = 0;

    /* ---- 3. Slot & Paged-KV Management ---- */
    virtual void     reset_session(uint32_t sess) = 0;
    virtual uint32_t session_pos(uint32_t sess) const = 0;
    virtual bool     set_session_pages(uint32_t sess, const int32_t* pages, uint32_t num_pages) = 0;
    virtual bool     copy_kv_page(int32_t dst_page, int32_t src_page) = 0;

    /* ---- 4. Opaque Hybrid / Recurrent State Snapshots ----
     * Pure paged-KV models (uses_state_snapshots == false) need only update
     * session_pos(sess) = restored_pos in restore_snapshot(). */
    virtual BackendSnapshot alloc_snapshot() { return nullptr; }
    virtual void            free_snapshot(BackendSnapshot snap) { (void)snap; }
    virtual size_t          snapshot_bytes() const { return 0u; }
    virtual bool            save_snapshot(uint32_t sess, BackendSnapshot snap) {
        (void)sess; (void)snap; return true;
    }
    virtual bool            restore_snapshot(uint32_t sess, BackendSnapshot snap, uint32_t restored_pos) {
        (void)sess; (void)snap; (void)restored_pos; return false;
    }
    virtual bool            snapshot_has_mtp(BackendSnapshot snap) const { (void)snap; return false; }
    virtual bool            snapshot_has_block_spec(BackendSnapshot snap) const { (void)snap; return false; }

    /* ---- 4b. Optional Disk Persistence Serialization Hooks (--kv-disk-dir) ----
     * Backends supporting persistent disk prefix/KV caching override these methods
     * to provide a 64-bit model/config fingerprint and serialize/deserialize a
     * complete checkpoint (recurrent/speculative snapshot + paged KV pages). */
    virtual uint64_t snapshot_fingerprint() const { return 0ull; }
    virtual bool     serialize_checkpoint(BackendSnapshot snap,
                                          const int32_t* pages,
                                          uint32_t num_pages,
                                          uint32_t token_len,
                                          std::vector<uint8_t>& out_payload) {
        (void)snap; (void)pages; (void)num_pages; (void)token_len; (void)out_payload;
        return false;
    }
    virtual bool     deserialize_checkpoint(const uint8_t* payload,
                                            size_t payload_bytes,
                                            BackendSnapshot dst_snap,
                                            const int32_t* dst_pages,
                                            uint32_t num_pages,
                                            uint32_t expected_token_len) {
        (void)payload; (void)payload_bytes; (void)dst_snap;
        (void)dst_pages; (void)num_pages; (void)expected_token_len;
        return false;
    }

    /* ---- 4c. Optional Multimodal / Vision Input Preparation ---- */
    virtual bool prepare_image(const uint8_t* raw_bytes,
                               size_t len,
                               ImageSpanPayload& out,
                               std::string& err) const {
        (void)raw_bytes; (void)len; (void)out;
        err = "this model backend does not support image inputs";
        return false;
    }

    /* ---- 5. Coarse-Grained Execution Entrypoints (<= 1 call per scheduler tick) ---- */
    virtual bool prefill_chunk(uint32_t sess,
                               const int32_t* tokens,
                               uint32_t T,
                               bool compute_next_token,
                               const SamplingParams* sampling,
                               int32_t* next_token_out,
                               bool init_spec_slot0 = false) = 0;

    /* Optional chunked teacher-forced prompt logprob hook:
     * Prefills `tokens[0..T-1]` into `sess` (identical KV/recurrent state update to prefill_chunk)
     * and computes exact natural log-probabilities for each position i in [0..T-1] whose
     * `target_next_tokens[i] >= 0`, writing results to `out_logprobs[i]`.
     * If `compute_next_token` is true, also samples `next_token_out` from position T-1
     * and (if `out_next_token_logprob != nullptr`) writes exact log P(*next_token_out | prompt).
     * Default returns false (unsupported). */
    virtual bool prefill_chunk_logprobs(uint32_t sess,
                                        const int32_t* tokens,
                                        uint32_t T,
                                        const int32_t* target_next_tokens,
                                        float* out_logprobs,
                                        bool compute_next_token,
                                        const SamplingParams* sampling,
                                        int32_t* next_token_out,
                                        float* out_next_token_logprob = nullptr) {
        (void)sess; (void)tokens; (void)T; (void)target_next_tokens; (void)out_logprobs;
        (void)compute_next_token; (void)sampling; (void)next_token_out; (void)out_next_token_logprob;
        return false;
    }

    /* Optional single-slot decode step returning exact log P(*next_token_out | context). */
    virtual bool decode_slot_logprob(uint32_t sess,
                                     int32_t input_token,
                                     const SamplingParams* sampling,
                                     int32_t* next_token_out,
                                     float* out_next_token_logprob) {
        const int32_t no_target = -1;
        float dummy_lp = 0.0f;
        return prefill_chunk_logprobs(sess, &input_token, 1u, &no_target, &dummy_lp,
                                      true, sampling, next_token_out, out_next_token_logprob);
    }

    virtual bool prefill_chunk_multimodal(uint32_t sess,
                                          const int32_t* tokens,
                                          uint32_t T,
                                          const ImageSpanPayload* images,
                                          uint32_t num_images,
                                          uint32_t prompt_tok_offset,
                                          bool compute_next_token,
                                          const SamplingParams* sampling,
                                          int32_t* next_token_out,
                                          bool init_spec_slot0 = false) {
        if (num_images == 0u || images == nullptr) {
            return prefill_chunk(sess, tokens, T, compute_next_token, sampling,
                                 next_token_out, init_spec_slot0);
        }
        (void)prompt_tok_offset;
        return false;
    }

    virtual bool prefill_ragged_chunks(uint32_t n_items,
                                       const RaggedChunkItem* items,
                                       int32_t* next_tokens_out) {
        /* Default sequential fallback for backends that have not yet implemented a fused ragged wave. */
        for (uint32_t i = 0u; i < n_items; ++i) {
            int32_t tok = 0;
            const bool has_imgs = (items[i].num_images > 0u && items[i].images != nullptr);
            const bool ok = has_imgs
                ? prefill_chunk_multimodal(items[i].sess, items[i].tokens, items[i].tok_len,
                                           items[i].images, items[i].num_images, items[i].prompt_tok_offset,
                                           items[i].compute_next_token, &items[i].sampling,
                                           items[i].compute_next_token ? &tok : nullptr,
                                           items[i].init_spec)
                : prefill_chunk(items[i].sess, items[i].tokens, items[i].tok_len,
                                items[i].compute_next_token, &items[i].sampling,
                                items[i].compute_next_token ? &tok : nullptr,
                                items[i].init_spec);
            if (!ok) {
                return false;
            }
            if (next_tokens_out) next_tokens_out[i] = tok;
        }
        return true;
    }

    virtual bool decode_batch(uint32_t B,
                              const uint32_t* slot_ids,
                              const int32_t* input_tokens,
                              const SamplingParams* sampling_params,
                              int32_t* next_tokens_out) = 0;

    /* ---- 6. Optional Speculative Decoding & Suffix-Spec Hooks ---- */
    virtual uint32_t mtp_slot_pos(uint32_t sess) const { (void)sess; return 0u; }
    virtual bool     block_spec_slot_valid(uint32_t sess) const { (void)sess; return false; }

    virtual bool spec_step_slot0(int32_t cur_tok,
                                 uint32_t max_emit,
                                 bool allow_mtp,
                                 bool allow_block_spec,
                                 std::vector<int32_t>& emitted_out,
                                 uint64_t* out_drafted = nullptr,
                                 uint64_t* out_accepted = nullptr,
                                 const SamplingParams* sampling = nullptr) {
        (void)cur_tok; (void)max_emit; (void)allow_mtp; (void)allow_block_spec;
        (void)emitted_out; (void)out_drafted; (void)out_accepted; (void)sampling;
        return false;
    }

    /* Backwards-compatible extended speculative step hooks carrying per-request ignore_eos.
     * Existing backends that only override spec_step_slot0 / spec_step_batch continue to
     * compile and run unchanged via the default forwarding implementations below; backends
     * supporting transactional EOS truncation override these to honor ignore_eos cleanly. */
    virtual bool spec_step_slot0_ex(int32_t cur_tok,
                                    uint32_t max_emit,
                                    bool allow_mtp,
                                    bool allow_block_spec,
                                    std::vector<int32_t>& emitted_out,
                                    uint64_t* out_drafted = nullptr,
                                    uint64_t* out_accepted = nullptr,
                                    const SamplingParams* sampling = nullptr,
                                    bool ignore_eos = false) {
        (void)ignore_eos;
        return spec_step_slot0(cur_tok, max_emit, allow_mtp, allow_block_spec,
                               emitted_out, out_drafted, out_accepted, sampling);
    }

    virtual bool spec_step_batch(BatchSpecMode mode,
                                 uint32_t B,
                                 const uint32_t* slot_ids,
                                 const int32_t* input_tokens,
                                 const uint32_t* max_emit_per_slot,
                                 bool allow_block_spec,
                                 BatchSpecResult& result,
                                 const SamplingParams* sampling_params = nullptr) {
        (void)mode; (void)B; (void)slot_ids; (void)input_tokens;
        (void)max_emit_per_slot; (void)allow_block_spec; (void)result; (void)sampling_params;
        return false;
    }

    virtual bool spec_step_batch_ex(BatchSpecMode mode,
                                    uint32_t B,
                                    const uint32_t* slot_ids,
                                    const int32_t* input_tokens,
                                    const uint32_t* max_emit_per_slot,
                                    bool allow_block_spec,
                                    BatchSpecResult& result,
                                    const SamplingParams* sampling_params = nullptr,
                                    const uint8_t* ignore_eos_mask = nullptr) {
        (void)ignore_eos_mask;
        return spec_step_batch(mode, B, slot_ids, input_tokens, max_emit_per_slot,
                               allow_block_spec, result, sampling_params);
    }

    virtual void suffix_reset_slot(uint32_t sess) { (void)sess; }
    virtual void suffix_observe_slot(uint32_t sess, int start_pos, const int32_t* tokens, uint32_t n) {
        (void)sess; (void)start_pos; (void)tokens; (void)n;
    }
    virtual bool suffix_batch_has_match(uint32_t B, const uint32_t* slot_ids) const {
        (void)B; (void)slot_ids; return false;
    }

    /* ---- 7. Optional Runtime Activation Steering (.svec) ---- */
    virtual const std::vector<SteeringVectorInfo>& steering_vectors() const {
        static const std::vector<SteeringVectorInfo> empty;
        return empty;
    }
    virtual int32_t find_steering_vector(const std::string& name) const {
        for (const auto& v : steering_vectors()) {
            if (v.name == name) return v.id;
        }
        return -1;
    }
    virtual void set_slot_steering(uint32_t sess,
                                   int32_t vector_id,
                                   float proj_scale,
                                   float add_scale,
                                   bool active,
                                   bool prefill_active = false) {
        (void)sess; (void)vector_id; (void)proj_scale; (void)add_scale;
        (void)active; (void)prefill_active;
    }
};

} /* namespace sparkles */
