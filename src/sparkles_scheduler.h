#pragma once
/*
 * Sparkles Continuous Batching Scheduler, Paged KV Block Pool, and
 * Hybrid-State / Paged-KV Prefix / Radix Cache (Model-Agnostic Serving Shell).
 *
 * Operates behind the coarse-grained per-step SparklesBackend interface:
 *   1. Dynamic slot lifecycle (0..max_batch-1) with warm IDLE state retention.
 *   2. Paged KV block pool (kv_page_tokens per page) with zero-copy refcounted
 *      sharing and partial-tail copy-on-write.
 *   3. Prefix / Radix Cache synchronizing KV pages + optional opaque backend
 *      recurrent/speculative state snapshots (e.g., GDN/PLE/MTP/DFlash2 on Qwen4,
 *      or pure KV-only checkpoints on standard Transformer/MoE backends),
 *      with LRU eviction, bounded pruned Radix Tree, exact token-ID matching,
 *      canonical boundary-validated rendered-byte & visible-transcript matching.
 *   4. Unified 3-tier reuse- & staleness-aware slot affinity routing:
 *        - score > 0: longest live reusable prefix in an IDLE slot (0 ms restore!)
 *        - score == 0: FREE slot (lowest index first -> slot 0 spec affinity)
 *        - score < 0: stale IDLE (>1 hr, oldest first), else shortest live prefix
 *   5. Two-speed adaptive prefill quantum + decode-priority round-robin + ragged wave.
 *   6. Automatic single-user and batched speculative fast paths when advertised by
 *      BackendCapabilities, with clean fallback to batched decode.
 */

#include "core/sparkles_backend.h"

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace sparkles {

class JsonSchemaGrammar;
class VocabTrieIndex;

struct SchedulerConfig {
    std::function<bool(bool)> auxiliary_step; // called on GPU owner, after one generation tick
    std::function<bool()> auxiliary_pending; // lock-free, no GPU calls
    uint32_t mixed_prefill_quantum       = 256u;  /* Prefill slice when active_decodes > 0 && backlog < 1024 */
    uint32_t concurrent_prefill_quantum  = 4096u; /* Prefill slice when active_decodes > 0 && backlog >= 1024 */
    uint32_t solo_prefill_quantum        = 4096u; /* Prefill slice when active_decodes == 0 */
    uint32_t max_prefix_checkpoints      = 16u;   /* Bounded GPU Hybrid Checkpoint pool (0 disables) */
    uint32_t periodic_checkpoint_stride  = 8192u; /* Save periodic checkpoints on very long prompts */
    uint32_t max_waiting_requests        = 256u;  /* Bounded admission queue (0 = unlimited) */
    double   stale_idle_sec              = 3600.0;/* Evict idle slots older than 1 hr first */
    double   uma_evict_min_free_gib      = -1.0;  /* <0 = auto (20 GiB on >=64 GiB hosts / env); 0 = disabled */
    uint32_t idle_vmm_trim_drop_pages    = 2048u; /* Min KV high-water drop before idle VMM trim */
    uint32_t protected_prefix_max_tokens = 8192u; /* 2Q: short non-periodic system/turn prefix threshold */
    double   protected_prefix_fraction   = 0.5;   /* 2Q: protected-hit tier cap as fraction of max_prefix_checkpoints */
    uint32_t srpt_max_skip_waves         = 16u;   /* SRPT: bounded anti-starvation skip-wave threshold (0 disables aging) */
    int32_t  think_open_id               = -1;    /* Model-agnostic special token IDs for steering phase gating */
    int32_t  think_close_id              = -1;
    int32_t  tool_call_open_id           = -1;
    int32_t  tool_call_close_id          = -1;
    std::string kv_disk_dir;                      /* Empty = disabled; directory for persistent .skv checkpoints */
    uint64_t kv_disk_max_gb              = 32ull; /* Max disk budget in GiB when kv_disk_dir is set */
    uint64_t kv_disk_max_bytes           = 0ull;  /* Optional exact byte cap override (0 => kv_disk_max_gb * 1 GiB) */
    uint32_t kv_disk_min_tokens          = 512u;  /* Min checkpoint tokens eligible for disk spill/override */
    bool     pin_pcores                  = true;  /* Pin GPU dispatch worker thread to dedicated P-core on heterogeneous CPUs */
};

struct EventWakeup {
    std::atomic<bool> pending{false};
    int               event_fd = -1;

    void signal();
    void ack();
};

enum class FinishCode : uint8_t {
    NONE = 0,
    STOP,
    LENGTH,
    CANCELLED,
    ERROR,
    OVERLOADED
};

struct FastTokenEvent {
    static constexpr uint8_t FLAG_IS_TOKEN    = 1u << 0;
    static constexpr uint8_t FLAG_FINISHED    = 1u << 1;
    static constexpr uint8_t FLAG_ERROR       = 1u << 2;
    static constexpr uint8_t FLAG_VISIBLE_HIT = 1u << 3;

    int32_t    token_id          = 0;
    uint32_t   prompt_tokens     = 0u;
    uint32_t   cached_tokens     = 0u;
    uint32_t   completion_tokens = 0u;
    uint32_t   reasoning_tokens  = 0u;
    uint8_t    flags             = 0u;
    FinishCode finish_code       = FinishCode::NONE;
};

struct TokenEvent {
    int32_t     token_id           = 0;
    bool        is_token           = false;
    bool        finished           = false;
    bool        error              = false;
    std::string finish_reason;     /* "stop", "length", "cancelled", "error", "overloaded" */
    std::string error_message;
    uint32_t    prompt_tokens      = 0u;
    uint32_t    cached_tokens      = 0u;
    uint32_t    completion_tokens  = 0u;
    uint32_t    reasoning_tokens   = 0u;
    bool        visible_prefix_hit = false;
    float       token_logprob      = 0.0f;
    bool        has_logprob        = false;
};

struct KeyBoundary {
    uint32_t key_byte_offset = 0u; /* Exact offset in rendered_bytes / visible_bytes */
    uint32_t token_offset    = 0u; /* Exact offset in prompt_tokens (preserves per-segment allow_special) */
};

/* Callback to tokenize a new UTF-8 byte suffix for uniform raw completions (same allow_special as cold path). */
using SuffixTokenizeFn = std::function<std::vector<int32_t>(const std::string& suffix_utf8)>;

/* Callback to build canonical visible transcript key for a completed turn (excluding <think>...</think>). */
using VisibleTranscriptFn = std::function<std::string(const std::vector<int32_t>& generated_tokens,
                                                      bool stopped_on_eos)>;

struct RequestSpec {
    std::vector<int32_t>     prompt_tokens;
    std::string              rendered_bytes;      /* Canonical P/D-framed key (chat) or raw UTF-8 (completions) */
    std::string              visible_bytes;       /* Canonical P/D-framed visible key (chat only) */
    std::vector<uint32_t>    turn_checkpoints;    /* Exact token offsets of turn anchors (<|im_start|>user/asst) */
    std::vector<uint32_t>    turn_byte_offsets;   /* Matching rendered_bytes offsets for turn_checkpoints */
    std::vector<uint32_t>    turn_vis_offsets;    /* Matching visible_bytes offsets for turn_checkpoints */
    std::vector<KeyBoundary>      rendered_boundaries; /* Safe protocol boundaries in rendered_bytes (chat) */
    std::vector<KeyBoundary>      visible_boundaries;  /* Safe protocol boundaries in visible_bytes (chat) */
    std::vector<ImageSpanPayload> images;              /* Multimodal image spans aligned with prompt_tokens */

    uint32_t                 max_tokens = 256u;
    uint32_t                 thinking_budget_tokens = 0u; /* 0 = unlimited; >0 force-closes </think> at budget */
    SamplingParams           sampling{};
    SteeringParams           steering{};
    bool                     start_in_think = false;
    bool                     allow_think_before_grammar = true;
    bool                     ignore_eos = false;
    bool                     return_prompt_logprobs = false;
    bool                     return_gen_logprobs    = false;

    /* Optional token-level constrained decoding grammar & cached vocab byte-trie (nullptr => unconstrained). */
    std::shared_ptr<const JsonSchemaGrammar> grammar;
    std::shared_ptr<const VocabTrieIndex>    vocab_trie;

    /* Optional callbacks for uniform raw suffix tokenization & post-turn visible-key construction */
    SuffixTokenizeFn         tokenize_suffix;
    VisibleTranscriptFn      build_visible_completion;

    /* Optional coalesced eventfd wakeup for dedicated Async SSE I/O worker thread (lock-free SPSC path). */
    std::shared_ptr<EventWakeup> wakeup;
};

struct RequestHandle {
    static constexpr uint32_t SPSC_CAP            = 256u;
    static constexpr uint32_t SPSC_MASK           = SPSC_CAP - 1u;
    static constexpr size_t   MAX_OVERFLOW_EVENTS = 4096u;

    uint64_t id = 0;

    std::mutex              mu;
    std::condition_variable cv;
    std::deque<TokenEvent>  events;
    std::atomic<bool>       cancelled{false};
    std::atomic<bool>       completed_by_client{false}; /* True when cancelled due to client-side stop sequence match */
    std::atomic<bool>       done{false};
    std::atomic<bool>       rejected{false}; /* True ONLY when submit() synchronously rejected admission */

    /* Lock-free SPSC ring + coalesced wakeup used when RequestSpec::wakeup is provided (SSE streaming) */
    std::shared_ptr<EventWakeup>      wakeup;
    alignas(64) std::atomic<uint32_t> ring_write{0u};
    alignas(64) std::atomic<uint32_t> ring_read{0u};
    std::atomic<bool>                 overflow_nonempty{false};
    std::unique_ptr<FastTokenEvent[]> ring_buf;
    std::string                       last_error_message;

    uint32_t prompt_tokens     = 0u;
    uint32_t cached_tokens     = 0u;
    uint32_t completion_tokens = 0u;
    uint32_t reasoning_tokens  = 0u;
    bool     visible_hit       = false;
    std::vector<float> prompt_logprobs; /* Populated before first token/finish when return_prompt_logprobs */

    /* Blocks until next TokenEvent arrives; returns false only if done & queue empty. */
    bool pop_event(TokenEvent& out);

    /* Timed wait: returns true if an event was popped, false if done&empty OR timed out (check timed_out). */
    bool pop_event_for(TokenEvent& out, uint32_t timeout_ms, bool& timed_out);

    /* Non-blocking lock-free SPSC pop for Async SSE I/O worker thread. */
    bool try_pop_fast_event(FastTokenEvent& out, std::string* out_err_msg = nullptr);

    /* Non-blocking cancel request (e.g. client disconnected). */
    void cancel();

    /* Non-blocking cancel triggered by a matched stop sequence (normal completion). */
    void complete_on_stop();
};

/* Per-slot live telemetry snapshot (populated in update_stats_snapshot() under stats_mu).
 * state: 0=free, 1=prefill, 2=decode, 3=warm (idle). Only non-free slots are included. */
struct SlotSnapshot {
    int      slot_id          = 0;
    int      state            = 0;
    uint64_t request_id       = 0;
    int      prompt_tokens    = 0;
    int      prefill_done     = 0;
    int      cached_tokens    = 0;
    int      generated_tokens = 0;
    int      max_tokens       = 0;
    int      kv_pages         = 0;
    double   elapsed_ms       = 0.0;
    double   ttft_ms          = 0.0;
    double   decode_tok_s     = 0.0;
};

struct SchedulerStats {
    uint32_t active_slots         = 0u;
    uint32_t decoding_slots       = 0u;
    uint32_t prefilling_slots     = 0u;
    uint32_t idle_warm_slots      = 0u;
    uint32_t waiting_requests     = 0u;
    uint32_t kv_pages_total               = 0u;
    uint32_t kv_pages_used                = 0u;
    uint32_t kv_pages_high_water          = 0u;
    uint32_t prefix_checkpoints           = 0u;
    uint32_t protected_prefix_checkpoints = 0u;
    uint64_t uma_evictions                = 0ull;
    uint64_t vmm_trim_calls               = 0ull;
    uint64_t total_requests           = 0u;
    uint64_t requests_completed_total = 0u;
    uint64_t prefix_cache_hits        = 0u;
    uint64_t visible_cache_hits   = 0u;
    uint64_t slot_affinity_hits   = 0u;
    uint64_t total_cached_tokens  = 0u;
    uint64_t total_prefill_tokens = 0u;
    uint64_t total_decode_tokens  = 0u;
    uint64_t spec_dflash2_steps      = 0u;
    uint64_t spec_solo_mtp_steps     = 0u;
    uint64_t spec_suffix_steps       = 0u;
    uint64_t spec_batch_mtp_steps    = 0u;
    uint64_t spec_batch_mtp_k1_steps = 0ull;
    uint64_t spec_batch_mtp_k2_steps = 0ull;
    uint64_t spec_batch_mtp_k3_steps = 0ull;
    uint64_t spec_drafted_tokens     = 0u;
    uint64_t spec_accepted_tokens = 0u;
    uint64_t prefix_coalesce_hits = 0u;
    uint64_t mixed_piggyback_waves         = 0u;
    uint64_t mixed_piggyback_decode_tokens = 0u;
    bool     kv_disk_enabled               = false;
    uint32_t kv_disk_entries               = 0u;
    double   kv_disk_used_mb               = 0.0;
    uint64_t kv_disk_hits                  = 0u;
    uint64_t kv_disk_spills                = 0u;
    double   kv_disk_restore_ms_last       = 0.0;
    /* Per-slot live telemetry for all non-free slots (prefill/decode/warm); <= max_batch entries. */
    std::vector<SlotSnapshot> slots;
};

class SparklesScheduler {
public:
    explicit SparklesScheduler(SparklesBackend* backend, const SchedulerConfig& cfg = SchedulerConfig{});
    explicit SparklesScheduler(std::unique_ptr<SparklesBackend> backend, const SchedulerConfig& cfg = SchedulerConfig{});
    ~SparklesScheduler();

    SparklesScheduler(const SparklesScheduler&) = delete;
    SparklesScheduler& operator=(const SparklesScheduler&) = delete;

    /* Start / stop the dedicated GPU worker thread. */
    void wake_auxiliary();
    void start();
    void stop();

    /* Submit a new inference request; thread-safe, non-blocking.
     * Returns an immediately finished error/overloaded handle if stopped or queue full. */
    std::shared_ptr<RequestHandle> submit(RequestSpec spec);

    /* Deterministic single-step driver for synchronous unit/parity tests (when worker thread not started). */
    bool step_once();
    bool has_pending_work();

    /* Clear all warm idle slots and prefix cache entries (used between isolated test cases). */
    void clear_caches();

    /* Block until all currently queued async disk spill jobs finish writing cleanly. */
    void flush_disk_cache();

    SchedulerStats stats(bool include_slots = true);
    const SparklesBackend* backend() const { return backend_; }

private:
    struct Impl;
    std::unique_ptr<SparklesBackend> owned_backend_;
    SparklesBackend* backend_ = nullptr;
    std::unique_ptr<Impl> impl_;
};

} /* namespace sparkles */
