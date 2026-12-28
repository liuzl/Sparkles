/*
 * Sparkles Continuous Batching Scheduler, Paged KV Block Pool, and
 * Hybrid-State / Paged-KV Prefix / Radix Cache (Model-Agnostic Serving Shell).
 */

#include "sparkles_scheduler.h"
#include "core/json_schema_grammar.h"
#include "core/kv_disk_store.h"
#include "core/sparkles_cpu_affinity.h"

#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <algorithm>
#include <array>
#include <limits>
#include <map>
#include <tuple>
#include <unordered_map>
#include <utility>

namespace sparkles {

static constexpr uint32_t MAX_RADIX_PAGE_TOKENS = 64u;

static bool ckpt_nminus1_chat_enabled() {
    static int cached = -1;
    if (cached < 0) {
        const char* v = getenv("SPARKLES_CKPT_NMINUS1_CHAT");
        cached = (v && strcmp(v, "0") == 0) ? 0 : 1;
    }
    return cached != 0;
}

/* Minimum total prompt length for chat N-1 immediate-replay checkpointing.
 * Default 192u covers short(256) warm replay while keeping single-turn tiny prompts
 * (< 192t) free of extra prefill splits and 1-token tail launches. */
static uint32_t ckpt_nminus1_chat_min_tokens() {
    static uint32_t cached = 0u;
    if (cached == 0u) {
        uint32_t v_out = 192u;
        if (const char* v = getenv("SPARKLES_CKPT_NMINUS1_CHAT_MIN_TOKENS")) {
            if (*v) {
                unsigned long parsed = strtoul(v, nullptr, 10);
                if (parsed >= 64ul && parsed <= 1048576ul) v_out = (uint32_t)parsed;
            }
        }
        cached = v_out;
    }
    return cached;
}

static uint32_t parse_concurrent_prefill_quantum_env(uint32_t default_val) {
    const uint32_t fallback = std::max(16u, default_val);
    const char* v = getenv("SPARKLES_CONCURRENT_PREFILL_QUANTUM");
    if (!v || !*v) return fallback;
    while (*v == ' ' || *v == '\t') ++v;
    if (*v == '\0' || *v == '-') return fallback;
    errno = 0;
    char* end = nullptr;
    unsigned long long parsed = strtoull(v, &end, 10);
    if (end == v || errno == ERANGE) return fallback;
    while (*end == ' ' || *end == '\t') ++end;
    if (*end != '\0') return fallback;
    if (parsed < 16ull) return 16u;
    if (parsed > (unsigned long long)std::numeric_limits<uint32_t>::max()) {
        return std::numeric_limits<uint32_t>::max();
    }
    return (uint32_t)parsed;
}

static uint64_t read_proc_meminfo_field_bytes(const char* field_prefix) {
    FILE* f = fopen("/proc/meminfo", "r");
    if (!f) return 0ull;
    const size_t plen = strlen(field_prefix);
    char line[256];
    uint64_t bytes = 0ull;
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, field_prefix, plen) == 0) {
            const char* p = line + plen;
            while (*p == ' ' || *p == '\t') ++p;
            unsigned long long kb = strtoull(p, nullptr, 10);
            bytes = (uint64_t)kb * 1024ull;
            break;
        }
    }
    fclose(f);
    return bytes;
}

static uint64_t read_mem_available_bytes() {
    return read_proc_meminfo_field_bytes("MemAvailable:");
}

static uint64_t read_mem_total_bytes() {
    return read_proc_meminfo_field_bytes("MemTotal:");
}

static uint64_t resolve_uma_evict_min_free_bytes(double cfg_gib) {
    double gib = cfg_gib;
    if (gib < 0.0) {
        if (const char* v = getenv("SPARKLES_UMA_EVICT_MIN_FREE_GIB")) {
            if (*v) {
                char* end = nullptr;
                const double parsed = strtod(v, &end);
                if (end != v && parsed >= 0.0) {
                    gib = parsed;
                }
            }
        }
    }
    if (gib < 0.0) {
        const uint64_t total_b = read_mem_total_bytes();
        /* Default 20 GiB watermark on large UMA hosts (>= 64 GiB, e.g. 120 GiB GB10);
         * disabled on small hosts unless explicitly configured. */
        gib = (total_b >= (64ull << 30)) ? 20.0 : 0.0;
    }
    if (gib <= 0.0) return 0ull;
    const double bytes_d = gib * (double)(1024ull * 1024ull * 1024ull);
    if (bytes_d >= (double)std::numeric_limits<uint64_t>::max()) {
        return std::numeric_limits<uint64_t>::max();
    }
    return (uint64_t)bytes_d;
}

static uint32_t parse_srpt_fifo_band_env() {
    static constexpr uint32_t DEFAULT_BAND = 4096u;
    const char* v = getenv("SPARKLES_SRPT_FIFO_BAND");
    if (!v || !*v) return DEFAULT_BAND;
    while (*v == ' ' || *v == '\t') ++v;
    if (*v == '\0' || *v == '-') return DEFAULT_BAND;
    errno = 0;
    char* end = nullptr;
    unsigned long long parsed = strtoull(v, &end, 10);
    if (end == v || errno == ERANGE) return DEFAULT_BAND;
    while (*end == ' ' || *end == '\t') ++end;
    if (*end != '\0') return DEFAULT_BAND;
    if (parsed > (unsigned long long)std::numeric_limits<uint32_t>::max()) {
        return std::numeric_limits<uint32_t>::max();
    }
    return (uint32_t)parsed;
}

static FinishCode finish_reason_to_code(const std::string& reason) {
    if (reason == "stop")       return FinishCode::STOP;
    if (reason == "length")     return FinishCode::LENGTH;
    if (reason == "cancelled")  return FinishCode::CANCELLED;
    if (reason == "error")      return FinishCode::ERROR;
    if (reason == "overloaded") return FinishCode::OVERLOADED;
    return FinishCode::NONE;
}

static FinishCode finish_reason_cstr_to_code(const char* reason) {
    if (!reason || !*reason) return FinishCode::NONE;
    if (strcmp(reason, "stop") == 0)       return FinishCode::STOP;
    if (strcmp(reason, "length") == 0)     return FinishCode::LENGTH;
    if (strcmp(reason, "cancelled") == 0)  return FinishCode::CANCELLED;
    if (strcmp(reason, "error") == 0)      return FinishCode::ERROR;
    if (strcmp(reason, "overloaded") == 0) return FinishCode::OVERLOADED;
    return FinishCode::NONE;
}

void EventWakeup::signal() {
    if (event_fd < 0) return;
    if (!pending.exchange(true, std::memory_order_seq_cst)) {
        const uint64_t one = 1ull;
        ssize_t r;
        do {
            r = ::write(event_fd, &one, sizeof(one));
        } while (r < 0 && errno == EINTR);
    }
}

void EventWakeup::ack() {
    if (event_fd >= 0) {
        uint64_t val = 0ull;
        ssize_t r;
        do {
            r = ::read(event_fd, &val, sizeof(val));
        } while (r < 0 && errno == EINTR);
    }
    pending.store(false, std::memory_order_seq_cst);
}

static double mono_sec() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

bool RequestHandle::pop_event(TokenEvent& out) {
    std::unique_lock<std::mutex> lk(mu);
    cv.wait(lk, [&]() { return !events.empty() || done.load(std::memory_order_acquire); });
    if (events.empty()) return false;
    out = std::move(events.front());
    events.pop_front();
    return true;
}

bool RequestHandle::pop_event_for(TokenEvent& out, uint32_t timeout_ms, bool& timed_out) {
    timed_out = false;
    std::unique_lock<std::mutex> lk(mu);
    const bool ready = cv.wait_for(lk, std::chrono::milliseconds(timeout_ms), [&]() {
        return !events.empty() || done.load(std::memory_order_acquire);
    });
    if (!events.empty()) {
        out = std::move(events.front());
        events.pop_front();
        return true;
    }
    if (!ready && !done.load(std::memory_order_acquire)) {
        timed_out = true;
    }
    return false;
}

bool RequestHandle::try_pop_fast_event(FastTokenEvent& out, std::string* out_err_msg) {
    if (ring_buf) {
        const uint32_t r = ring_read.load(std::memory_order_relaxed);
        const uint32_t w = ring_write.load(std::memory_order_acquire);
        if (r != w) {
            out = ring_buf[r & SPSC_MASK];
            ring_read.store(r + 1u, std::memory_order_release);
            if ((out.flags & FastTokenEvent::FLAG_ERROR) && out_err_msg) {
                std::lock_guard<std::mutex> lk(mu);
                *out_err_msg = last_error_message;
            }
            return true;
        }
    }
    if (overflow_nonempty.load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lk(mu);
        if (!events.empty()) {
            TokenEvent ev = std::move(events.front());
            events.pop_front();
            if (events.empty()) {
                overflow_nonempty.store(false, std::memory_order_release);
            }
            out = FastTokenEvent{};
            out.token_id          = ev.token_id;
            out.prompt_tokens     = ev.prompt_tokens;
            out.cached_tokens     = ev.cached_tokens;
            out.completion_tokens = ev.completion_tokens;
            out.reasoning_tokens  = ev.reasoning_tokens;
            out.flags = (ev.is_token ? FastTokenEvent::FLAG_IS_TOKEN : 0u) |
                        (ev.finished ? FastTokenEvent::FLAG_FINISHED : 0u) |
                        (ev.error ? FastTokenEvent::FLAG_ERROR : 0u) |
                        (ev.visible_prefix_hit ? FastTokenEvent::FLAG_VISIBLE_HIT : 0u);
            out.finish_code = finish_reason_to_code(ev.finish_reason);
            if (out_err_msg && !ev.error_message.empty()) {
                *out_err_msg = std::move(ev.error_message);
            }
            return true;
        }
        overflow_nonempty.store(false, std::memory_order_release);
    }
    return false;
}

void RequestHandle::cancel() {
    cancelled.store(true, std::memory_order_release);
}

void RequestHandle::complete_on_stop() {
    completed_by_client.store(true, std::memory_order_release);
    cancelled.store(true, std::memory_order_release);
}

namespace {

enum class SlotState {
    FREE = 0,
    IDLE,
    PREFILLING,
    DECODING
};

/* Paged KV Physical Block Pool with refcounting, min-heap lowest-page-ID-first
 * allocation, exact high_water() tracking, & LRU eviction callback.
 * Min-heap allocation compacts live pages downward so trailing VMM chunks can be
 * physically unmapped via VmmSlab::trim_above() once long-context requests finish. */
struct KvPagePool {
    uint32_t              total_pages = 0u;
    uint32_t              used_pages  = 0u;
    uint32_t              high_water_ = 0u;
    std::vector<uint32_t> ref_count;
    std::vector<int32_t>  free_heap; /* Min-heap (std::greater<int32_t>) */

    void init(uint32_t n_pages) {
        total_pages = n_pages;
        used_pages  = 0u;
        high_water_ = 0u;
        ref_count.assign(n_pages, 0u);
        free_heap.resize(n_pages);
        /* Sorted ascending [0, 1, ..., n_pages-1] is already a valid min-heap! */
        for (uint32_t i = 0u; i < n_pages; ++i) {
            free_heap[i] = (int32_t)i;
        }
    }

    int32_t alloc_one(const std::function<bool()>& evict_fn) {
        while (free_heap.empty()) {
            if (!evict_fn || !evict_fn()) return -1;
        }
        std::pop_heap(free_heap.begin(), free_heap.end(), std::greater<int32_t>{});
        const int32_t p = free_heap.back();
        free_heap.pop_back();
        ref_count[(size_t)p] = 1u;
        ++used_pages;
        if ((uint32_t)p + 1u > high_water_) {
            high_water_ = (uint32_t)p + 1u;
        }
        return p;
    }

    void retain(int32_t p) {
        if (p < 0 || (uint32_t)p >= total_pages) return;
        if (ref_count[(size_t)p] == 0u) {
            ++used_pages;
            if ((uint32_t)p + 1u > high_water_) {
                high_water_ = (uint32_t)p + 1u;
            }
        }
        ++ref_count[(size_t)p];
    }

    void release(int32_t p) {
        if (p < 0 || (uint32_t)p >= total_pages) return;
        if (ref_count[(size_t)p] == 0u) return;
        if (--ref_count[(size_t)p] == 0u) {
            --used_pages;
            free_heap.push_back(p);
            std::push_heap(free_heap.begin(), free_heap.end(), std::greater<int32_t>{});
            while (high_water_ > 0u && ref_count[(size_t)(high_water_ - 1u)] == 0u) {
                --high_water_;
            }
        }
    }

    uint32_t refs(int32_t p) const {
        if (p < 0 || (uint32_t)p >= total_pages) return 0u;
        return ref_count[(size_t)p];
    }

    uint32_t high_water() const { return high_water_; }
    uint32_t highest_allocated_page_plus_one() const { return high_water_; }
};

struct CheckpointEntry {
    uint64_t                   id = 0ull;
    BackendSnapshot            snap = nullptr;
    uint32_t                   token_len = 0u;
    std::vector<int32_t>       tokens;
    std::vector<int32_t>       pages; /* All retained in KvPagePool */
    std::string                rendered_bytes;
    std::string                visible_bytes;
    std::vector<ImageSpanMeta> images; /* Multimodal image spans in [0..token_len) */
    uint64_t                   last_used_tick = 0ull;
    uint64_t                   hit_count      = 0ull; /* 2Q: reuse frequency (>= 1 => protected hot tier) */
    bool                       is_periodic    = false;/* 2Q: mid-prefill periodic checkpoint (probation tier) */
    SteeringParams::PrefillCacheKey steer_key{}; /* Isolates steered prefill checkpoints (decode_only=false) */
};

static inline void mix_media_u64(uint64_t& h, uint64_t v) {
    h ^= v;
    h *= 1099511628211ULL;
}

static inline bool image_span_meta_equal(const ImageSpanMeta& a, const ImageSpanMeta& b) {
    return a.tok_offset   == b.tok_offset &&
           a.tok_len      == b.tok_len &&
           a.grid_t       == b.grid_t &&
           a.grid_h       == b.grid_h &&
           a.grid_w       == b.grid_w &&
           a.content_hash == b.content_hash;
}

static uint64_t page_media_hash(const std::vector<ImageSpanMeta>& imgs,
                                uint32_t tok0, uint32_t page_tokens) {
    if (imgs.empty()) return 0ull;
    const uint32_t tok1 = tok0 + page_tokens;
    uint64_t h = 0ull;
    for (const auto& m : imgs) {
        const uint32_t span_end = m.tok_offset + m.tok_len;
        if (m.tok_offset < tok1 && span_end > tok0) {
            if (h == 0ull) h = 14695981039346656037ULL;
            mix_media_u64(h, m.content_hash);
            mix_media_u64(h, ((uint64_t)m.tok_offset << 32u) | (uint64_t)m.tok_len);
            mix_media_u64(h, ((uint64_t)m.grid_t << 32u) | (uint64_t)m.grid_h);
            mix_media_u64(h, (uint64_t)m.grid_w);
        }
    }
    if (h == 0ull) return 0ull;
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    return (h == 0ull) ? 1ull : h;
}

static uint64_t page_media_hash(const std::vector<ImageSpanPayload>& imgs,
                                uint32_t tok0, uint32_t page_tokens) {
    if (imgs.empty()) return 0ull;
    const uint32_t tok1 = tok0 + page_tokens;
    uint64_t h = 0ull;
    for (const auto& p : imgs) {
        const ImageSpanMeta& m = p.meta;
        const uint32_t span_end = m.tok_offset + m.tok_len;
        if (m.tok_offset < tok1 && span_end > tok0) {
            if (h == 0ull) h = 14695981039346656037ULL;
            mix_media_u64(h, m.content_hash);
            mix_media_u64(h, ((uint64_t)m.tok_offset << 32u) | (uint64_t)m.tok_len);
            mix_media_u64(h, ((uint64_t)m.grid_t << 32u) | (uint64_t)m.grid_h);
            mix_media_u64(h, (uint64_t)m.grid_w);
        }
    }
    if (h == 0ull) return 0ull;
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    return (h == 0ull) ? 1ull : h;
}

static bool media_prefix_equal(const std::vector<ImageSpanMeta>& a,
                               const std::vector<ImageSpanMeta>& b,
                               uint32_t prefix_len) {
    size_t ia = 0u, ib = 0u;
    while (true) {
        while (ia < a.size() && a[ia].tok_offset >= prefix_len) ++ia;
        while (ib < b.size() && b[ib].tok_offset >= prefix_len) ++ib;
        if (ia >= a.size() && ib >= b.size()) return true;
        if (ia >= a.size() || ib >= b.size()) return false;
        if (a[ia].tok_offset + a[ia].tok_len > prefix_len) return false;
        if (b[ib].tok_offset + b[ib].tok_len > prefix_len) return false;
        if (!image_span_meta_equal(a[ia], b[ib])) return false;
        ++ia;
        ++ib;
    }
}

static bool media_prefix_equal(const std::vector<ImageSpanPayload>& a,
                               const std::vector<ImageSpanMeta>& b,
                               uint32_t prefix_len) {
    size_t ia = 0u, ib = 0u;
    while (true) {
        while (ia < a.size() && a[ia].meta.tok_offset >= prefix_len) ++ia;
        while (ib < b.size() && b[ib].tok_offset >= prefix_len) ++ib;
        if (ia >= a.size() && ib >= b.size()) return true;
        if (ia >= a.size() || ib >= b.size()) return false;
        if (a[ia].meta.tok_offset + a[ia].meta.tok_len > prefix_len) return false;
        if (b[ib].tok_offset + b[ib].tok_len > prefix_len) return false;
        if (!image_span_meta_equal(a[ia].meta, b[ib])) return false;
        ++ia;
        ++ib;
    }
}

static uint32_t snap_prefix_before_image(const std::vector<ImageSpanPayload>& imgs, uint32_t pos) {
    for (const auto& img : imgs) {
        const uint32_t s = img.meta.tok_offset;
        const uint32_t e = s + img.meta.tok_len;
        if (pos > s && pos < e) {
            return s;
        }
    }
    return pos;
}

static bool cuts_inside_image(const std::vector<ImageSpanMeta>& imgs, uint32_t pos) {
    for (const auto& m : imgs) {
        if (pos > m.tok_offset && pos < m.tok_offset + m.tok_len) return true;
    }
    return false;
}

static uint32_t snap_pos_past_image(const std::vector<ImageSpanPayload>& imgs, uint32_t pos) {
    bool moved = true;
    while (moved) {
        moved = false;
        for (const auto& img : imgs) {
            const uint32_t s = img.meta.tok_offset;
            const uint32_t e = s + img.meta.tok_len;
            if (pos > s && pos < e) {
                pos = e;
                moved = true;
            }
        }
    }
    return pos;
}

struct PageKey {
    uint32_t len        = 0u;
    uint64_t media_hash = 0ull;
    std::array<int32_t, MAX_RADIX_PAGE_TOKENS> tok{};

    static PageKey from_slice(const int32_t* ptr, uint32_t n, uint64_t mhash = 0ull) {
        PageKey k{};
        k.len        = std::min(n, MAX_RADIX_PAGE_TOKENS);
        k.media_hash = mhash;
        if (k.len > 0u) {
            memcpy(k.tok.data(), ptr, (size_t)k.len * sizeof(int32_t));
        }
        return k;
    }

    bool operator==(const PageKey& o) const {
        return len == o.len &&
               media_hash == o.media_hash &&
               (len == 0u || memcmp(tok.data(), o.tok.data(), (size_t)len * sizeof(int32_t)) == 0);
    }
};

struct PageKeyHash {
    size_t operator()(const PageKey& k) const noexcept {
        uint64_t h = 14695981039346656037ULL ^ (uint64_t)k.len;
        if (k.media_hash != 0ull) {
            h ^= k.media_hash;
            h *= 1099511628211ULL;
        }
        for (uint32_t i = 0u; i < k.len; ++i) {
            h ^= (uint64_t)(uint32_t)k.tok[i];
            h *= 1099511628211ULL;
        }
        return (size_t)h;
    }
};

/* Radix tree node covering one full 16-token KV page (enables O(L/16) exact prefix lookup).
 * Uses an explicit iterative destructor so deep 1M-token paths (~65,536 pages) never overflow the thread stack. */
struct RadixNode {
    int32_t  page_id = -1;
    uint64_t checkpoint_id = 0ull; /* Non-zero if a CheckpointEntry ends at this exact page boundary */
    uint64_t last_used_tick = 0ull;
    std::unordered_map<PageKey, std::unique_ptr<RadixNode>, PageKeyHash> children;

    ~RadixNode() {
        if (children.empty()) return;
        std::vector<std::unique_ptr<RadixNode>> stack;
        stack.reserve(children.size());
        for (auto& kv : children) {
            if (kv.second) stack.push_back(std::move(kv.second));
        }
        children.clear();
        while (!stack.empty()) {
            std::unique_ptr<RadixNode> cur = std::move(stack.back());
            stack.pop_back();
            for (auto& kv : cur->children) {
                if (kv.second) stack.push_back(std::move(kv.second));
            }
            cur->children.clear();
        }
    }
};

struct ReuseProbeResult {
    uint32_t             cached_tokens  = 0u;
    uint32_t             suffix_tok_off = 0u; /* Token offset in req.prompt_tokens where suffix starts */
    bool                 is_visible_hit = false;
    bool                 is_byte_hit    = false;
    std::vector<int32_t> suffix_tokens; /* Only populated if is_byte_hit || is_visible_hit */
};

static bool find_boundary_token_offset(
    const std::vector<KeyBoundary>& boundaries, size_t key_byte_len, uint32_t& out_tok_off)
{
    for (const KeyBoundary& b : boundaries) {
        if ((size_t)b.key_byte_offset == key_byte_len) {
            out_tok_off = b.token_offset;
            return true;
        }
    }
    return false;
}

/* Unified reuse probe used identically for BOTH slot affinity routing AND cache lookup!
 * Preserves exact prompt semantics, multimodal image span collision freedom, and
 * per-segment allow_special anti-injection rules. */
static ReuseProbeResult probe_reuse_candidate(
    const RequestSpec& req,
    const std::vector<int32_t>& cand_tokens,
    const std::string& cand_rendered,
    const std::string& cand_visible,
    const std::vector<ImageSpanMeta>& cand_images,
    bool compute_suffix_tokens)
{
    ReuseProbeResult best{};
    const uint32_t L = (uint32_t)cand_tokens.size();
    if (L == 0u) return best;

    /* 1. Exact token-ID prefix match (requires L < prompt_tokens.size() so >= 1 token runs,
     *    never cuts mid-image, and requires identical multimodal image spans in [0..L)). */
    const uint32_t snapped_L = req.images.empty() ? L : snap_prefix_before_image(req.images, L);
    if (snapped_L == L &&
        L < req.prompt_tokens.size() &&
        memcmp(cand_tokens.data(), req.prompt_tokens.data(), (size_t)L * sizeof(int32_t)) == 0 &&
        media_prefix_equal(req.images, cand_images, L)) {
        best.cached_tokens  = L;
        best.suffix_tok_off = L;
        best.is_visible_hit = false;
        best.is_byte_hit    = false;
        return best;
    }

    /* 2. Rendered-byte prefix match (chat prompts ONLY):
     *    Requires an exact recorded protocol boundary in canonical P/D-framed rendered_bytes
     *    and slices req.prompt_tokens directly (zero re-tokenization, preserves per-segment
     *    allow_special=false!). Raw completions use exact token-ID prefix matching (step 1)
     *    so BPE boundary merges (e.g. "hell"+"o" vs "hello") can never change prompt semantics. */
    if (!cand_rendered.empty() && !req.rendered_bytes.empty() && !req.rendered_boundaries.empty() &&
        cand_rendered.size() < req.rendered_bytes.size() &&
        req.rendered_bytes.compare(0, cand_rendered.size(), cand_rendered) == 0) {
        uint32_t tok_off = 0u;
        if (find_boundary_token_offset(req.rendered_boundaries, cand_rendered.size(), tok_off) &&
            tok_off < req.prompt_tokens.size() &&
            snap_prefix_before_image(req.images, tok_off) == tok_off) {
            best.cached_tokens  = L;
            best.suffix_tok_off = tok_off;
            best.is_byte_hit    = true;
            best.is_visible_hit = false;
            if (compute_suffix_tokens) {
                best.suffix_tokens.assign(req.prompt_tokens.begin() + (ptrdiff_t)tok_off,
                                          req.prompt_tokens.end());
            }
            return best;
        }
    }

    /* 3. Visible-transcript prefix match (<think>-stripped continuations):
     *    Requires canonical P/D-framed visible_bytes matching up to an explicit recorded
     *    protocol boundary (e.g., strictly before <|im_end|> of a completed assistant turn
     *    whose historical reasoning was omitted). Slices exact suffix tokens from
     *    req.prompt_tokens so user-data allow_special=false is NEVER bypassed! */
    if (!cand_visible.empty() && !req.visible_bytes.empty() && !req.visible_boundaries.empty() &&
        cand_visible.size() < req.visible_bytes.size() &&
        req.visible_bytes.compare(0, cand_visible.size(), cand_visible) == 0) {
        uint32_t tok_off = 0u;
        if (find_boundary_token_offset(req.visible_boundaries, cand_visible.size(), tok_off) &&
            tok_off < req.prompt_tokens.size() &&
            snap_prefix_before_image(req.images, tok_off) == tok_off) {
            best.cached_tokens  = L;
            best.suffix_tok_off = tok_off;
            best.is_byte_hit    = true;
            best.is_visible_hit = true;
            if (compute_suffix_tokens) {
                best.suffix_tokens.assign(req.prompt_tokens.begin() + (ptrdiff_t)tok_off,
                                          req.prompt_tokens.end());
            }
            return best;
        }
    }

    return best;
}

static uint64_t hash_token_prefix(const std::vector<int32_t>& toks, size_t max_n) {
    const size_t n = std::min(toks.size(), max_n);
    if (n == 0u) return 0ull;
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0u; i < n; ++i) {
        h ^= (uint64_t)(uint32_t)toks[i];
        h *= 1099511628211ULL;
    }
    return (h == 0ull) ? 1ull : h;
}

struct ActiveRequest {
    uint64_t                       id = 0ull;
    RequestSpec                    spec;
    std::shared_ptr<RequestHandle> handle;

    /* Prefix-aware coalescing metadata + FIFO starvation guard */
    uint64_t                       prefix_hash       = 0ull; /* First 16 tokens (1 KV page) */
    uint64_t                       domain_hash       = 0ull; /* First 64 tokens (4 KV pages) */
    uint32_t                       bypass_count      = 0u;
    double                         enqueue_ts        = 0.0;
    double                         first_token_ts    = 0.0; /* mono_sec() when first decode token emitted */
    bool                           has_first_token   = false;

    /* Resolved effective token sequence (may differ from spec.prompt_tokens on byte/visible suffix hit) */
    std::vector<int32_t>           effective_tokens;
    std::vector<ImageSpanPayload>  images;                /* Full effective_tokens coordinates [0..effective_tokens.size()) */
    std::vector<ImageSpanPayload>  suffix_prefill_images; /* Uncached suffix spans shifted by -cached_tokens for backend M-RoPE */
    uint32_t                       prefill_offset    = 0u;
    uint32_t                       cached_tokens     = 0u;
    bool                           visible_hit       = false;
    uint32_t                       next_ckpt_idx       = 0u;
    uint32_t                       next_periodic_pos   = 0u;
    uint32_t                       prefill_skip_waves  = 0u; /* SRPT anti-starvation counter */

    int32_t                        cur_token         = 0;
    uint32_t                       generated_count   = 0u;
    std::vector<int32_t>           generated_tokens;
    SamplingParams                 sampling{};
    bool                           in_tool_call         = false;
    bool                           in_think             = false;
    uint32_t                       think_tokens_emitted = 0u;
    std::unique_ptr<ConstrainedDecodeSession> constrained_session;
};

struct Slot {
    uint32_t              slot_id = 0u;
    SlotState             state   = SlotState::FREE;
    std::unique_ptr<ActiveRequest> req;

    /* Live resident state in this physical slot (valid in PREFILLING, DECODING, and warm IDLE!) */
    uint32_t              pos = 0u;
    std::vector<int32_t>  pages;          /* Physical KV pages currently mapped to this slot */
    std::vector<int32_t>       live_tokens;    /* Exact tokens evaluated into this slot [0..pos-1] */
    std::string                live_rendered;  /* Exact rendered UTF-8 bytes up to pos (if available) */
    std::string                live_visible;   /* Visible transcript UTF-8 bytes up to pos (if available) */
    std::vector<ImageSpanMeta> live_images;    /* Multimodal image spans evaluated into this slot */
    double                last_active_ts = 0.0;
    uint64_t              prefix_hash         = 0ull;
    uint64_t              domain_hash         = 0ull;
    uint64_t              last_prompt_ckpt_id = 0ull;
    SteeringParams::PrefillCacheKey live_steer_key{};

    /* Speculative drafter state validity & persistent page-table commit state */
    bool                  mtp_valid        = false;
    bool                  df_valid         = false;
    bool                  page_table_dirty = false;
};

/* Compact POD adaptive Batched MTP depth controller (kd in {1..3}, zero heap allocations).
 * Tracks conditional step-survival EMAs (s1, c2, c3) from out_cnt histograms and online
 * per-batch-bucket wall-clock cycle latency EMAs L_hat[bucket][k] seeded by Track 16B GB10
 * prior ratios, choosing argmax_k (E[tok(k)] / L_hat[bucket][k]) with 2% hysteresis and
 * periodic / domain-shift upward exploration probes. */
struct BatchMtpAdaptiveState {
    static constexpr uint32_t MAX_KD            = 3u;
    static constexpr uint32_t NUM_BUCKETS       = 2u;
    static constexpr float    BETA              = 0.20f;
    static constexpr float    BETA_PROBE        = 0.35f;
    static constexpr float    BETA_CENSOR       = 0.12f;
    static constexpr float    BETA_BASE         = 0.0625f; /* ~16-cycle baseline EMA for s1 shift detection */
    static constexpr float    GAMMA             = 0.25f;
    static constexpr float    HYSTERESIS        = 1.02f;
    static constexpr float    S1_JUMP_THRESH    = 0.08f;
    static constexpr uint32_t PROBE_PERIOD_MIN  = 16u;
    static constexpr uint32_t PROBE_PERIOD_MAX  = 32u;
    static constexpr uint32_t PROBE_PERIOD_STEP = 8u;
    static constexpr uint32_t STALE_C2_CYCLES   = 4u;
    static constexpr uint32_t STALE_C3_CYCLES   = 4u;
    static constexpr float    C2_FLOOR_K        = 0.75f;
    static constexpr float    C3_FLOOR_K        = 0.78f;
    static constexpr float    PROBE_JUMP3_S1    = 0.75f;
    static constexpr uint32_t MAX_TRACKED_REQS  = 64u;

    /* Calibrated v1.7.0 GB10 prior latency ratios L(B, k) / L(B, 1)
     * (maintaining R[3]/R[2] < 1.155 so Cycle 0 probes k=3):
     *   bucket 0 (B <= 12): {1.00, 1.00, 1.19, 1.37}
     *   bucket 1 (B >  12): {1.00, 1.00, 1.18, 1.36} */
    static constexpr float R_PRIOR[NUM_BUCKETS][MAX_KD + 1u] = {
        {1.0f, 1.00f, 1.19f, 1.37f},
        {1.0f, 1.00f, 1.18f, 1.36f}
    };

    struct WaveInfo {
        bool big_b_jump       = false;
        bool high_turnover    = false;
        bool reset_bucket_lat = false;
    };

    struct Decision {
        uint32_t eff_kd      = 1u;
        uint32_t next_cur_k  = 1u;
        bool     is_probe    = false;
        bool     used_warmup = false;
    };

    /* Survival probability EMAs (optimistic initialization so wave 1 probes cleanly) */
    float    s1      = 0.78f; /* P(acc >= 1) */
    float    s1_base = 0.78f; /* Slow baseline of s1 for domain-shift jump detection */
    float    c2      = 0.72f; /* P(acc >= 2 | acc >= 1) */
    float    c3      = 0.65f; /* P(acc >= 3 | acc >= 2) */

    /* Online per-(bucket, k) wall-clock cycle latency EMAs (seconds once visited; prior ratios before) */
    float    L_hat[NUM_BUCKETS][MAX_KD + 1u] = {
        {1.0f, 1.00f, 1.19f, 1.37f},
        {1.0f, 1.00f, 1.18f, 1.36f}
    };
    bool     L_visited[NUM_BUCKETS][MAX_KD + 1u] = {
        {false, false, false, false},
        {false, false, false, false}
    };
    uint32_t bucket_last_B[NUM_BUCKETS] = {0u, 0u};

    /* Steady-state depth & exploration probe counters */
    uint32_t cur_k              = 0u; /* 0 = uninitialized */
    uint32_t cycles_since_probe = 0u;
    uint32_t probe_period       = PROBE_PERIOD_MIN;
    uint32_t cycles_since_c2    = 0u;
    uint32_t cycles_since_c3    = 0u;
    uint32_t warmup_cycles_left = 0u;

    /* Previous wave membership for B-change / >50% request-turnover detection */
    uint32_t prev_B             = 0u;
    uint32_t prev_tracked_n     = 0u;
    uint64_t prev_req_ids[MAX_TRACKED_REQS] = {};

    static uint32_t bucket_for_B(uint32_t B) {
        return (B <= 12u) ? 0u : 1u;
    }

    void reset_bucket_latency(uint32_t bucket) {
        if (bucket >= NUM_BUCKETS) return;
        for (uint32_t k = 0u; k <= MAX_KD; ++k) {
            L_hat[bucket][k]     = R_PRIOR[bucket][k];
            L_visited[bucket][k] = false;
        }
    }

    void reset() {
        s1      = 0.78f;
        s1_base = 0.78f;
        c2      = 0.72f;
        c3      = 0.65f;
        for (uint32_t b = 0u; b < NUM_BUCKETS; ++b) {
            reset_bucket_latency(b);
            bucket_last_B[b] = 0u;
        }
        cur_k              = 0u;
        cycles_since_probe = 0u;
        probe_period       = PROBE_PERIOD_MIN;
        cycles_since_c2    = 0u;
        cycles_since_c3    = 0u;
        warmup_cycles_left = 0u;
        prev_B             = 0u;
        prev_tracked_n     = 0u;
        for (uint32_t i = 0u; i < MAX_TRACKED_REQS; ++i) {
            prev_req_ids[i] = 0ull;
        }
    }

    WaveInfo inspect_wave(uint32_t B, const uint64_t* req_ids, uint32_t n_req_ids) const {
        WaveInfo wi{};
        const uint32_t bucket = bucket_for_B(B);
        const uint32_t pb_bkt = bucket_last_B[bucket];
        if (pb_bkt != 0u) {
            const uint32_t diff_bkt = (B > pb_bkt) ? (B - pb_bkt) : (pb_bkt - B);
            if (diff_bkt >= std::max<uint32_t>(2u, pb_bkt / 4u)) {
                wi.reset_bucket_lat = true;
            }
        }
        if (prev_B != 0u) {
            const uint32_t diff = (B > prev_B) ? (B - prev_B) : (prev_B - B);
            if (diff >= std::max<uint32_t>(2u, prev_B / 4u)) {
                wi.big_b_jump = true;
            }
            const uint32_t cur_n = std::min<uint32_t>(n_req_ids, MAX_TRACKED_REQS);
            uint32_t shared = 0u;
            for (uint32_t i = 0u; i < cur_n; ++i) {
                const uint64_t rid = req_ids[i];
                for (uint32_t j = 0u; j < prev_tracked_n; ++j) {
                    if (prev_req_ids[j] == rid) {
                        ++shared;
                        break;
                    }
                }
            }
            const uint32_t denom = std::max(cur_n, prev_tracked_n);
            if (denom > 0u && shared * 2u < denom) {
                wi.high_turnover    = true;
                wi.reset_bucket_lat = true;
            }
        }
        return wi;
    }

    Decision choose_kd(uint32_t B, uint32_t max_kd, uint32_t ctx_kd_cap, const WaveInfo& wi) const {
        Decision d{};
        const uint32_t lim = std::min<uint32_t>(std::min<uint32_t>(max_kd, MAX_KD), ctx_kd_cap);
        if (lim <= 1u) {
            d.eff_kd     = lim;
            d.next_cur_k = lim;
            return d;
        }
        if (wi.big_b_jump || wi.high_turnover || warmup_cycles_left > 0u) {
            const uint32_t wk = std::min<uint32_t>(2u, lim);
            d.eff_kd      = wk;
            d.next_cur_k  = wk;
            d.used_warmup = true;
            return d;
        }

        const uint32_t bucket = bucket_for_B(B);
        const float e1 = 1.0f + s1;
        const float e2 = e1 + s1 * c2;
        const float e3 = e2 + s1 * c2 * c3;
        const float E[MAX_KD + 1u] = {0.0f, e1, e2, e3};

        float score[MAX_KD + 1u] = {0.0f, 0.0f, 0.0f, 0.0f};
        uint32_t best_k = 1u;
        for (uint32_t k = 1u; k <= lim; ++k) {
            const float lat = (!wi.reset_bucket_lat && L_hat[bucket][k] > 1e-6f)
                ? L_hat[bucket][k]
                : R_PRIOR[bucket][k];
            score[k] = E[k] / lat;
            if (score[k] > score[best_k]) {
                best_k = k;
            }
        }

        uint32_t chosen_k = best_k;
        if (cur_k >= 1u && cur_k <= lim) {
            if (best_k != cur_k && score[best_k] <= HYSTERESIS * score[cur_k]) {
                chosen_k = cur_k;
            }
        }

        d.next_cur_k = chosen_k;
        d.eff_kd     = chosen_k;

        if (chosen_k < lim) {
            const bool periodic_probe = (cycles_since_probe >= probe_period);
            const bool jump_probe     = (s1 >= s1_base + S1_JUMP_THRESH);
            if (periodic_probe || jump_probe) {
                d.eff_kd = (chosen_k == 1u && lim >= 3u && s1 >= PROBE_JUMP3_S1)
                    ? 3u
                    : std::min<uint32_t>(lim, chosen_k + 1u);
                d.is_probe = true;
            }
        }
        return d;
    }

    void observe(uint32_t B,
                 uint32_t max_kd,
                 uint32_t ctx_kd_cap,
                 uint32_t k_used,
                 const uint32_t* out_cnt,
                 double dt_sec,
                 const uint64_t* req_ids,
                 uint32_t n_req_ids,
                 const WaveInfo& wi,
                 const Decision& dec) {
        const uint32_t bucket = bucket_for_B(B);
        const uint32_t lim    = std::min<uint32_t>(std::min<uint32_t>(max_kd, MAX_KD), ctx_kd_cap);

        if (wi.reset_bucket_lat) {
            reset_bucket_latency(bucket);
        }
        if (wi.high_turnover) {
            s1      = 0.5f * s1 + 0.5f * 0.78f;
            s1_base = s1;
            c2      = 0.5f * c2 + 0.5f * 0.72f;
            c3      = 0.5f * c3 + 0.5f * 0.65f;
        }
        if (wi.big_b_jump || wi.high_turnover) {
            warmup_cycles_left = 2u;
            cycles_since_probe = 0u;
            probe_period       = PROBE_PERIOD_MIN;
        }

        bucket_last_B[bucket] = B;
        prev_B = B;
        prev_tracked_n = std::min<uint32_t>(n_req_ids, MAX_TRACKED_REQS);
        for (uint32_t i = 0u; i < prev_tracked_n; ++i) {
            prev_req_ids[i] = req_ids[i];
        }

        const uint32_t prev_cur_k = cur_k;
        cur_k = dec.next_cur_k;
        if (prev_cur_k > 0u && cur_k > prev_cur_k) {
            probe_period = PROBE_PERIOD_MIN;
        } else if (dec.is_probe && !wi.big_b_jump && !wi.high_turnover) {
            probe_period = std::min<uint32_t>(PROBE_PERIOD_MAX, probe_period + PROBE_PERIOD_STEP);
        }
        if (dec.used_warmup) {
            if (warmup_cycles_left > 0u) --warmup_cycles_left;
            cycles_since_probe = 0u;
        } else if (dec.is_probe || cur_k >= lim) {
            cycles_since_probe = 0u;
        } else {
            ++cycles_since_probe;
        }

        const uint32_t k_obs = std::min<uint32_t>(k_used, MAX_KD);
        if (B == 0u || k_obs == 0u || !out_cnt) return;

        uint32_t hits1 = 0u, hits2 = 0u, hits3 = 0u;
        for (uint32_t i = 0u; i < B; ++i) {
            const uint32_t a = (out_cnt[i] > 0u) ? (out_cnt[i] - 1u) : 0u;
            if (a >= 1u) ++hits1;
            if (a >= 2u) ++hits2;
            if (a >= 3u) ++hits3;
        }

        const float p1_obs = (float)hits1 / (float)B;
        s1      = (1.0f - BETA) * s1 + BETA * p1_obs;
        s1_base = (1.0f - BETA_BASE) * s1_base + BETA_BASE * p1_obs;

        const float b_c = dec.is_probe ? BETA_PROBE : BETA;

        if (k_obs >= 2u) {
            if (hits1 > 0u) {
                const float p2_obs = (float)hits2 / (float)hits1;
                c2 = (1.0f - b_c) * c2 + b_c * p2_obs;
                cycles_since_c2 = 0u;
            }
        } else {
            if (++cycles_since_c2 >= STALE_C2_CYCLES) {
                const float c2_floor = std::min(0.95f, C2_FLOOR_K * s1);
                if (c2 < c2_floor) {
                    c2 += BETA_CENSOR * (c2_floor - c2);
                }
            }
        }

        if (k_obs >= 3u) {
            if (hits2 > 0u) {
                const float p3_obs = (float)hits3 / (float)hits2;
                c3 = (1.0f - b_c) * c3 + b_c * p3_obs;
                cycles_since_c3 = 0u;
            }
        } else {
            if (++cycles_since_c3 >= STALE_C3_CYCLES) {
                const float c3_floor = std::min(0.95f, C3_FLOOR_K * c2);
                if (c3 < c3_floor) {
                    c3 += BETA_CENSOR * (c3_floor - c3);
                }
            }
        }

        const float dt_f = (dt_sec > 1e-6) ? (float)dt_sec : 1e-6f;
        if (!L_visited[bucket][k_obs]) {
            L_hat[bucket][k_obs]     = dt_f;
            L_visited[bucket][k_obs] = true;
        } else {
            L_hat[bucket][k_obs] = (1.0f - GAMMA) * L_hat[bucket][k_obs] + GAMMA * dt_f;
        }
        for (uint32_t kp = 1u; kp <= MAX_KD; ++kp) {
            if (!L_visited[bucket][kp]) {
                L_hat[bucket][kp] = L_hat[bucket][k_obs] * (R_PRIOR[bucket][kp] / R_PRIOR[bucket][k_obs]);
            }
        }
    }
};

} /* anonymous namespace */

struct SparklesScheduler::Impl {
    SparklesBackend*    backend = nullptr;
    BackendCapabilities caps{};
    SchedulerConfig     cfg{};
    uint32_t            max_batch         = 1u;
    uint32_t            max_ctx           = 4096u;
    uint32_t            page_tokens       = 16u;
    uint32_t            max_pages_per_seq = 0u;
    bool                paged_kv          = false;

    KvPagePool      page_pool;
    RadixNode       radix_root;
    std::map<std::tuple<int32_t, int32_t, int32_t>, std::unique_ptr<RadixNode>> steered_radix_roots;
    std::vector<std::shared_ptr<CheckpointEntry>> checkpoints;
    std::vector<BackendSnapshot> free_snapshots;
    uint32_t        allocated_snapshots = 0u;
    uint64_t        lru_tick = 1ull;
    uint64_t        next_ckpt_id = 1ull;

    /* UMA-pressure eviction & idle VMM trim state */
    uint32_t        concurrent_prefill_q = 1024u;
    uint64_t        uma_evict_min_free_bytes = 0ull;
    double          last_uma_check_ts = 0.0;
    uint32_t        peak_high_water_since_trim = 0u;

    /* Model-agnostic disk-persisted prefix/KV cache (--kv-disk-dir) */
    KvDiskStore       disk_store;
    std::atomic<bool> shutdown_flushed{false};

    std::vector<Slot> slots;
    uint32_t          rr_prefill_cursor = 0u;
    int32_t           last_prefill_slot = -1;
    uint32_t          prefill_leader_streak = 0u;
    bool              decoupled_spec_turn = false;
    uint32_t          srpt_fifo_band = 4096u;

    /* Thread-safe submission queue & worker thread */
    std::mutex              q_mu;
    std::condition_variable q_cv;
    std::deque<std::unique_ptr<ActiveRequest>> waiting;
    uint64_t                next_req_id = 1ull;
    bool                    accepting   = true;
    std::atomic<bool>       running{false};
    std::atomic<bool>       stop_flag{false};
    std::thread             worker;
    PcoreTopology           pcore_topo{};

    /* Reusable scratch buffers for hot decode loop (zero per-step heap allocs) */
    std::vector<uint32_t>            scratch_active_slots;
    std::vector<uint32_t>            scratch_ready_slots;
    std::vector<uint32_t>            scratch_slot_ids;
    std::vector<int32_t>             scratch_in_toks;
    std::vector<uint32_t>            scratch_max_emits;
    std::vector<SamplingParams>      scratch_sp_arr;
    std::vector<int32_t>             scratch_out_toks;
    std::vector<int32_t>             scratch_out_toks_8x;
    std::vector<uint32_t>            scratch_out_cnt;
    std::vector<uint8_t>             scratch_ignore_eos;
    std::vector<uint32_t>            deferred_ckpt_slots;
    std::vector<uint8_t>             slot_has_active_mask;
    std::vector<uint32_t>            scratch_vocab_mask;

    /* Online adaptive Batched MTP depth controller (active only when caps.mtp_adaptive) */
    BatchMtpAdaptiveState            mtp_adaptive{};

    /* Stats */
    std::mutex            stats_mu;
    SchedulerStats        stats{};
    std::atomic<uint64_t> requests_completed_total{0ull};

    Impl(SparklesBackend* b, const SchedulerConfig& c)
        : backend(b), caps(b->caps()), cfg(c)
    {
        max_batch         = caps.max_batch;
        max_ctx           = caps.max_ctx;
        paged_kv          = caps.paged_kv;
        page_tokens       = (caps.kv_page_tokens > 0u) ? caps.kv_page_tokens : 16u;
        max_pages_per_seq = caps.max_pages_per_seq;
        srpt_fifo_band    = parse_srpt_fifo_band_env();
        concurrent_prefill_q     = parse_concurrent_prefill_quantum_env(cfg.concurrent_prefill_quantum);
        uma_evict_min_free_bytes = resolve_uma_evict_min_free_bytes(cfg.uma_evict_min_free_gib);
        slots.resize(max_batch);
        slot_has_active_mask.assign(max_batch, 0u);
        for (uint32_t s = 0u; s < max_batch; ++s) {
            slots[s].slot_id = s;
            slots[s].state   = SlotState::FREE;
        }
        if (paged_kv) {
            page_pool.init(caps.kv_pool_pages);
            /* Lazy prefix snapshot allocation: allocate snapshots on first save_prefix_checkpoint()
             * (up to cfg.max_prefix_checkpoints) instead of eagerly at boot! */
            if (!cfg.kv_disk_dir.empty()) {
                const uint64_t fp = backend->snapshot_fingerprint();
                if (fp != 0ull) {
                    const uint64_t max_bytes = (cfg.kv_disk_max_bytes > 0ull)
                        ? cfg.kv_disk_max_bytes
                        : (std::max<uint64_t>(1ull, cfg.kv_disk_max_gb) * 1024ull * 1024ull * 1024ull);
                    if (disk_store.open(cfg.kv_disk_dir, max_bytes, fp)) {
                        const KvDiskStats ds = disk_store.stats();
                        fprintf(stderr,
                                "[sparkles_scheduler] KV disk cache ready at %s "
                                "(budget=%.2f GB, indexed=%u entries, used=%.1f MB, fp=0x%016llx)\n",
                                cfg.kv_disk_dir.c_str(),
                                (double)max_bytes / (1024.0 * 1024.0 * 1024.0),
                                ds.entries,
                                (double)ds.used_bytes / (1024.0 * 1024.0),
                                (unsigned long long)fp);
                    }
                }
            }
        }
        if (cfg.pin_pcores) {
            pcore_topo = detect_pcores();
        }
        update_stats_snapshot();
    }

    ~Impl() {
        flush_to_disk_on_shutdown();
        clear_all_caches_unlocked();
        free_unused_snapshots();
    }

    /* Lazily acquire a reusable or freshly allocated backend state snapshot up to
     * cfg.max_prefix_checkpoints (evicting a cached checkpoint if the cap is reached). */
    BackendSnapshot acquire_snapshot(uint64_t exclude_ckpt_id, bool allow_disk_spill = true) {
        if (!caps.uses_state_snapshots || cfg.max_prefix_checkpoints == 0u) return nullptr;
        if (!free_snapshots.empty()) {
            BackendSnapshot snap = free_snapshots.back();
            free_snapshots.pop_back();
            return snap;
        }
        if (allocated_snapshots < cfg.max_prefix_checkpoints) {
            BackendSnapshot snap = backend->alloc_snapshot();
            if (snap) {
                ++allocated_snapshots;
                return snap;
            }
        }
        if (!evict_one_checkpoint(exclude_ckpt_id, allow_disk_spill)) return nullptr;
        if (free_snapshots.empty()) return nullptr;
        BackendSnapshot snap = free_snapshots.back();
        free_snapshots.pop_back();
        return snap;
    }

    bool free_unused_snapshots() {
        if (!caps.uses_state_snapshots || free_snapshots.empty()) return false;
        for (BackendSnapshot snap : free_snapshots) {
            backend->free_snapshot(snap);
            if (allocated_snapshots > 0u) --allocated_snapshots;
        }
        free_snapshots.clear();
        return true;
    }

    void invoke_vmm_trim() {
        if (!paged_kv) return;
        const uint32_t hw = page_pool.high_water();
        (void)backend->trim_kv_vmm(hw);
        peak_high_water_since_trim = hw;
        std::lock_guard<std::mutex> lk(stats_mu);
        stats.vmm_trim_calls += 1ull;
    }

    /* Rate-limited (>= 250 ms) Linux UMA memory pressure check + idle VMM trim.
     * Under UMA pressure (MemAvailable < watermark), evicts idle warm slots & LRU
     * prefix checkpoints, releases unused snapshot buffers, and trims trailing KV VMM. */
    void maybe_reclaim_uma_and_trim(int32_t exclude_slot = -1, bool check_idle_trim = false) {
        if (!paged_kv) return;
        const uint32_t cur_hw = page_pool.high_water();
        if (cur_hw > peak_high_water_since_trim) {
            peak_high_water_since_trim = cur_hw;
        }

        bool trimmed_now = false;
        if (uma_evict_min_free_bytes > 0ull) {
            const double now = mono_sec();
            if (last_uma_check_ts == 0.0 || (now - last_uma_check_ts) >= 0.25) {
                last_uma_check_ts = now;
                uint64_t avail = read_mem_available_bytes();
                if (avail > 0ull && avail < uma_evict_min_free_bytes) {
                    uint64_t evict_cnt = 0ull;
                    const size_t max_rounds = (size_t)max_batch + (size_t)cfg.max_prefix_checkpoints + 2u;
                    for (size_t round = 0u; round < max_rounds && avail > 0ull && avail < uma_evict_min_free_bytes; ++round) {
                        bool reclaimed = false;
                        if (evict_one_idle_slot(exclude_slot)) {
                            ++evict_cnt;
                            reclaimed = true;
                        }
                        if (evict_one_checkpoint(0ull, /*allow_disk_spill=*/true)) {
                            ++evict_cnt;
                            reclaimed = true;
                        }
                        if (free_unused_snapshots()) {
                            reclaimed = true;
                        }
                        if (!reclaimed) break;
                        invoke_vmm_trim();
                        trimmed_now = true;
                        avail = read_mem_available_bytes();
                    }
                    if (evict_cnt > 0ull) {
                        std::lock_guard<std::mutex> lk(stats_mu);
                        stats.uma_evictions += evict_cnt;
                    }
                }
            }
        }

        if (check_idle_trim && !trimmed_now) {
            bool any_active = false;
            for (const Slot& sl : slots) {
                if (sl.state == SlotState::PREFILLING || sl.state == SlotState::DECODING) {
                    any_active = true;
                    break;
                }
            }
            const uint32_t hw_now = page_pool.high_water();
            if (!any_active && cfg.idle_vmm_trim_drop_pages > 0u &&
                peak_high_water_since_trim >= hw_now + cfg.idle_vmm_trim_drop_pages) {
                invoke_vmm_trim();
            }
        }
    }

    void notify_handle_wakeup(EventWakeup* w, EventWakeup** deferred_wake) {
        if (!w) return;
        if (deferred_wake) {
            if (*deferred_wake == nullptr) {
                *deferred_wake = w;
            } else if (*deferred_wake != w) {
                w->signal();
            }
        } else {
            w->signal();
        }
    }

    void push_fast_event(const std::shared_ptr<RequestHandle>& h,
                         const FastTokenEvent& fe,
                         const char* finish_reason_cstr = nullptr,
                         const char* error_msg_cstr = nullptr,
                         EventWakeup** deferred_wake = nullptr) {
        const bool is_fin = (fe.flags & FastTokenEvent::FLAG_FINISHED) != 0u;
        if (h->wakeup && h->ring_buf) {
            if ((fe.flags & FastTokenEvent::FLAG_ERROR) && error_msg_cstr && *error_msg_cstr) {
                std::lock_guard<std::mutex> lk(h->mu);
                h->last_error_message = error_msg_cstr;
            }
            if (!h->overflow_nonempty.load(std::memory_order_acquire)) {
                const uint32_t w = h->ring_write.load(std::memory_order_relaxed);
                const uint32_t r = h->ring_read.load(std::memory_order_acquire);
                if ((w - r) < RequestHandle::SPSC_CAP) {
                    h->ring_buf[w & RequestHandle::SPSC_MASK] = fe;
                    h->ring_write.store(w + 1u, std::memory_order_release);
                    if (is_fin) h->done.store(true, std::memory_order_release);
                    notify_handle_wakeup(h->wakeup.get(), deferred_wake);
                    return;
                }
            }
            /* Overflow backpressure path (only hit if client socket stalls for > 256 tokens) */
            {
                std::lock_guard<std::mutex> lk(h->mu);
                if (is_fin) h->done.store(true, std::memory_order_release);
                if (h->events.size() >= RequestHandle::MAX_OVERFLOW_EVENTS) {
                    h->cancelled.store(true, std::memory_order_release);
                    if (is_fin) {
                        TokenEvent ev{};
                        ev.finished          = true;
                        ev.error             = (fe.flags & FastTokenEvent::FLAG_ERROR) != 0u;
                        ev.finish_reason     = finish_reason_cstr ? finish_reason_cstr : "";
                        ev.error_message     = error_msg_cstr ? error_msg_cstr : "";
                        ev.prompt_tokens     = fe.prompt_tokens;
                        ev.cached_tokens     = fe.cached_tokens;
                        ev.completion_tokens = fe.completion_tokens;
                        ev.reasoning_tokens  = fe.reasoning_tokens;
                        ev.visible_prefix_hit = (fe.flags & FastTokenEvent::FLAG_VISIBLE_HIT) != 0u;
                        h->events.push_back(std::move(ev));
                        h->overflow_nonempty.store(true, std::memory_order_release);
                    }
                } else {
                    TokenEvent ev{};
                    ev.token_id           = fe.token_id;
                    ev.is_token           = (fe.flags & FastTokenEvent::FLAG_IS_TOKEN) != 0u;
                    ev.finished           = is_fin;
                    ev.error              = (fe.flags & FastTokenEvent::FLAG_ERROR) != 0u;
                    ev.finish_reason      = finish_reason_cstr ? finish_reason_cstr : "";
                    ev.error_message      = error_msg_cstr ? error_msg_cstr : "";
                    ev.prompt_tokens      = fe.prompt_tokens;
                    ev.cached_tokens      = fe.cached_tokens;
                    ev.completion_tokens  = fe.completion_tokens;
                    ev.reasoning_tokens   = fe.reasoning_tokens;
                    ev.visible_prefix_hit = (fe.flags & FastTokenEvent::FLAG_VISIBLE_HIT) != 0u;
                    h->events.push_back(std::move(ev));
                    h->overflow_nonempty.store(true, std::memory_order_release);
                }
            }
            notify_handle_wakeup(h->wakeup.get(), deferred_wake);
            return;
        }

        TokenEvent ev{};
        ev.token_id           = fe.token_id;
        ev.is_token           = (fe.flags & FastTokenEvent::FLAG_IS_TOKEN) != 0u;
        ev.finished           = is_fin;
        ev.error              = (fe.flags & FastTokenEvent::FLAG_ERROR) != 0u;
        ev.finish_reason      = finish_reason_cstr ? finish_reason_cstr : "";
        ev.error_message      = error_msg_cstr ? error_msg_cstr : "";
        ev.prompt_tokens      = fe.prompt_tokens;
        ev.cached_tokens      = fe.cached_tokens;
        ev.completion_tokens  = fe.completion_tokens;
        ev.reasoning_tokens   = fe.reasoning_tokens;
        ev.visible_prefix_hit = (fe.flags & FastTokenEvent::FLAG_VISIBLE_HIT) != 0u;
        push_event(h, std::move(ev));
    }

    void push_event(const std::shared_ptr<RequestHandle>& h, TokenEvent ev,
                    EventWakeup** deferred_wake = nullptr) {
        if (h->wakeup && h->ring_buf) {
            FastTokenEvent fe{};
            fe.token_id          = ev.token_id;
            fe.prompt_tokens     = ev.prompt_tokens;
            fe.cached_tokens     = ev.cached_tokens;
            fe.completion_tokens = ev.completion_tokens;
            fe.reasoning_tokens  = ev.reasoning_tokens;
            fe.flags = (ev.is_token ? FastTokenEvent::FLAG_IS_TOKEN : 0u) |
                       (ev.finished ? FastTokenEvent::FLAG_FINISHED : 0u) |
                       (ev.error ? FastTokenEvent::FLAG_ERROR : 0u) |
                       (ev.visible_prefix_hit ? FastTokenEvent::FLAG_VISIBLE_HIT : 0u);
            fe.finish_code = finish_reason_to_code(ev.finish_reason);
            push_fast_event(h, fe,
                            ev.finish_reason.empty() ? nullptr : ev.finish_reason.c_str(),
                            ev.error_message.empty() ? nullptr : ev.error_message.c_str(),
                            deferred_wake);
            return;
        }
        {
            std::lock_guard<std::mutex> lk(h->mu);
            if (ev.finished) {
                h->done.store(true, std::memory_order_release);
            }
            h->events.push_back(std::move(ev));
        }
        h->cv.notify_one();
    }

    RadixNode* radix_root_for(const SteeringParams::PrefillCacheKey& sk, bool create) {
        if (!sk.is_steered()) return &radix_root;
        const auto k = std::make_tuple(sk.vector_id, sk.q_proj, sk.q_add);
        auto it = steered_radix_roots.find(k);
        if (it != steered_radix_roots.end()) return it->second.get();
        if (!create) return nullptr;
        auto node = std::make_unique<RadixNode>();
        RadixNode* ptr = node.get();
        steered_radix_roots.emplace(k, std::move(node));
        return ptr;
    }

    const RadixNode* radix_root_for_const(const SteeringParams::PrefillCacheKey& sk) const {
        if (!sk.is_steered()) return &radix_root;
        const auto k = std::make_tuple(sk.vector_id, sk.q_proj, sk.q_add);
        auto it = steered_radix_roots.find(k);
        return (it != steered_radix_roots.end()) ? it->second.get() : nullptr;
    }

    void observe_phase_token(ActiveRequest& ar, int32_t tok) const {
        if (cfg.tool_call_open_id  >= 0 && tok == cfg.tool_call_open_id)  ar.in_tool_call = true;
        if (cfg.tool_call_close_id >= 0 && tok == cfg.tool_call_close_id) ar.in_tool_call = false;
        if (cfg.think_open_id      >= 0 && tok == cfg.think_open_id)      ar.in_think     = true;
        if (cfg.think_close_id     >= 0 && tok == cfg.think_close_id)     ar.in_think     = false;
    }

    bool thinking_budget_active(const ActiveRequest& ar) const {
        return cfg.think_close_id >= 0 &&
               ar.spec.thinking_budget_tokens > 0u &&
               ar.in_think;
    }

    uint32_t thinking_tokens_remaining(const ActiveRequest& ar) const {
        if (!thinking_budget_active(ar)) return std::numeric_limits<uint32_t>::max();
        return (ar.think_tokens_emitted < ar.spec.thinking_budget_tokens)
            ? (ar.spec.thinking_budget_tokens - ar.think_tokens_emitted)
            : 0u;
    }

    /* When a speculative verification step ran in <think> phase (Top-12), scan accepted tokens
     * for the first occurrence of cfg.think_close_id before EOS or max_tokens. Returns the
     * inclusive truncated length (k + 1) when </think> appears strictly before the end of the
     * accepted span (k + 1 < cnt), or cnt if no truncation is needed. */
    uint32_t find_think_close_trunc_len(const ActiveRequest& ar,
                                        const int32_t* toks,
                                        uint32_t cnt) const {
        if (cfg.think_close_id < 0 || cnt <= 1u) return cnt;
        bool cur_in_think = ar.in_think;
        for (uint32_t k = 0u; k < cnt; ++k) {
            const int32_t tok = toks[k];
            if (!ar.spec.ignore_eos && caps.is_eos_token(tok)) return cnt;
            if (ar.generated_count + k + 1u >= ar.spec.max_tokens) return cnt;
            if (cfg.think_open_id >= 0 && tok == cfg.think_open_id) {
                cur_in_think = true;
            } else if (cur_in_think && tok == cfg.think_close_id) {
                return k + 1u;
            }
        }
        return cnt;
    }

    /* Finalize a generated token before recording into generated_tokens / cur_token / client events.
     * When allow_override is true (token has NOT been fed into the backend KV cache yet) and the
     * thinking budget is exhausted, replaces non-EOS tokens with cfg.think_close_id so BOTH the
     * client stream and the next forward pass (via ar.cur_token) see </think> with 100% KV parity. */
    int32_t finalize_emitted_token(ActiveRequest& ar, int32_t tok, bool allow_override) const {
        const bool is_eos = !ar.spec.ignore_eos && caps.is_eos_token(tok);
        if (allow_override && thinking_budget_active(ar) && !is_eos &&
            ar.think_tokens_emitted >= ar.spec.thinking_budget_tokens) {
            tok = cfg.think_close_id;
        }
        const bool was_in_think = ar.in_think;
        observe_phase_token(ar, tok);
        if (was_in_think && ar.in_think && !is_eos &&
            ar.think_tokens_emitted < std::numeric_limits<uint32_t>::max()) {
            ar.think_tokens_emitted += 1u;
        }
        if (ar.constrained_session) {
            ar.constrained_session->advance(tok);
        }
        return tok;
    }

    void apply_slot_vocab_mask(const Slot& sl, bool will_sample) {
        if (!caps.has_vocab_mask) return;
        const bool need = will_sample && sl.req && sl.req->constrained_session &&
                          sl.req->constrained_session->needs_mask();
        if (!need) {
            if (sl.slot_id < slot_has_active_mask.size() && slot_has_active_mask[sl.slot_id]) {
                backend->set_slot_vocab_mask(sl.slot_id, nullptr, 0u);
                slot_has_active_mask[sl.slot_id] = 0u;
            }
            return;
        }
        const uint32_t nwords = (caps.vocab_size + 31u) / 32u;
        if (scratch_vocab_mask.size() != nwords) scratch_vocab_mask.resize(nwords);
        sl.req->constrained_session->fill_allowed_mask(scratch_vocab_mask.data(), nwords);
        backend->set_slot_vocab_mask(sl.slot_id, scratch_vocab_mask.data(), nwords);
        if (sl.slot_id < slot_has_active_mask.size()) slot_has_active_mask[sl.slot_id] = 1u;
    }

    void apply_slot_steering(const Slot& sl) {
        if (backend->steering_vectors().empty()) return;
        if (!sl.req) {
            backend->set_slot_steering(sl.slot_id, -1, 0.0f, 0.0f, false, false);
            return;
        }
        const ActiveRequest& ar = *sl.req;
        const SteeringParams& st = ar.spec.steering;
        bool active = st.is_enabled();
        if (active && st.tool_safe  && ar.in_tool_call) active = false;
        if (active && st.think_safe && ar.in_think)     active = false;
        const bool prefill_active = active && (sl.state == SlotState::DECODING || !st.decode_only);
        backend->set_slot_steering(sl.slot_id, st.vector_id, st.proj_scale, st.add_scale,
                                   active, prefill_active);
    }

    /* Release all physical KV pages held by a slot and mark it FREE */
    void clear_slot(Slot& sl) {
        if (paged_kv) {
            for (int32_t p : sl.pages) page_pool.release(p);
        }
        sl.pages.clear();
        sl.live_tokens.clear();
        sl.live_rendered.clear();
        sl.live_visible.clear();
        sl.live_images.clear();
        sl.pos              = 0u;
        sl.prefix_hash         = 0ull;
        sl.domain_hash         = 0ull;
        sl.last_prompt_ckpt_id = 0ull;
        sl.live_steer_key      = SteeringParams::PrefillCacheKey{};
        sl.mtp_valid        = false;
        sl.df_valid         = false;
        sl.page_table_dirty = false;
        sl.req.reset();
        sl.state     = SlotState::FREE;
        if (!backend->steering_vectors().empty()) {
            backend->set_slot_steering(sl.slot_id, -1, 0.0f, 0.0f, false, false);
        }
        if (caps.has_vocab_mask && sl.slot_id < slot_has_active_mask.size() && slot_has_active_mask[sl.slot_id]) {
            backend->set_slot_vocab_mask(sl.slot_id, nullptr, 0u);
            slot_has_active_mask[sl.slot_id] = 0u;
        }
    }

    /* Prune evicted checkpoint from the Radix Tree iteratively in O(depth) time and O(1) call-stack space,
     * deleting all empty dead branches cleanly even for 1M+ token contexts (~65,536 pages). */
    void prune_radix_path(RadixNode* root, const std::vector<int32_t>& toks,
                          const std::vector<ImageSpanMeta>& imgs,
                          uint32_t full_pages, uint64_t ckpt_id) {
        if (!root) return;
        std::vector<std::pair<RadixNode*, PageKey>> trail;
        trail.reserve(full_pages);
        RadixNode* cur = root;
        for (uint32_t pg = 0u; pg < full_pages; ++pg) {
            const uint64_t mhash = page_media_hash(imgs, pg * page_tokens, page_tokens);
            PageKey key = PageKey::from_slice(toks.data() + (size_t)pg * page_tokens, page_tokens, mhash);
            auto it = cur->children.find(key);
            if (it == cur->children.end()) {
                return;
            }
            trail.emplace_back(cur, key);
            cur = it->second.get();
        }
        if (cur && cur->checkpoint_id == ckpt_id) {
            cur->checkpoint_id = 0ull;
        }
        for (size_t idx = trail.size(); idx > 0u; --idx) {
            RadixNode* parent = trail[idx - 1u].first;
            const PageKey& key = trail[idx - 1u].second;
            auto it = parent->children.find(key);
            if (it == parent->children.end()) break;
            RadixNode* child = it->second.get();
            if (child && child->checkpoint_id == 0ull && child->children.empty()) {
                parent->children.erase(it);
            } else {
                break;
            }
        }
    }

    /* 2Q / Frequency-Weighted Pinned Shared System-Prefix Cache tier classification:
     *   Tier 2 (Protected-Hot):  hit_count >= 1 (proven reused shared prefix)
     *   Tier 1 (Protected-Warm): !is_periodic && token_len <= protected_prefix_max_tokens (short system/turn prefix)
     *   Tier 0 (Probation):      transient single-use periodic checkpoints or long unhit checkpoints */
    int checkpoint_tier(const CheckpointEntry& cp) const {
        if (cp.hit_count >= 1ull) return 2;
        if (!cp.is_periodic && cp.token_len <= cfg.protected_prefix_max_tokens) return 1;
        return 0;
    }

    /* Serialize a RAM CheckpointEntry (D2H) and hand off to KvDiskStore's async spill thread. */
    bool spill_checkpoint_to_disk(const CheckpointEntry& cp, bool blocking, uint64_t* out_payload_bytes = nullptr) {
        if (!disk_store.enabled() || cp.token_len < cfg.kv_disk_min_tokens || cp.pages.empty()) return false;
        if (caps.uses_state_snapshots && !cp.snap) return false;

        const uint64_t ph = skv_hash_tokens(cp.tokens);
        const uint64_t rh = skv_hash_bytes(cp.rendered_bytes.data(), cp.rendered_bytes.size());
        const uint64_t vh = skv_hash_bytes(cp.visible_bytes.data(), cp.visible_bytes.size());
        const uint64_t mh = skv_hash_images(cp.images);
        const std::string hex_key = skv_make_hex_key(
            disk_store.model_fingerprint(), cp.steer_key, cp.token_len, ph, rh, vh, mh);
        if (disk_store.has_entry_or_pending(hex_key)) return true;
        if (!blocking && !disk_store.can_accept_spill()) return false;

        std::vector<uint8_t> payload;
        if (!backend->serialize_checkpoint(
                cp.snap, cp.pages.data(), (uint32_t)cp.pages.size(), cp.token_len, payload) ||
            payload.empty()) {
            return false;
        }
        if (out_payload_bytes) *out_payload_bytes = (uint64_t)payload.size();

        KvDiskSpillJob job{};
        job.hex_key        = hex_key;
        job.tokens         = cp.tokens;
        job.rendered_bytes = cp.rendered_bytes;
        job.visible_bytes  = cp.visible_bytes;
        job.images         = cp.images;
        job.steer_key      = cp.steer_key;
        job.flags          = (backend->snapshot_has_mtp(cp.snap) ? SKV_FLAG_HAS_MTP : 0u) |
                             (backend->snapshot_has_block_spec(cp.snap) ? SKV_FLAG_HAS_BLOCK : 0u) |
                             (cp.is_periodic ? SKV_FLAG_IS_PERIODIC : 0u) |
                             (!cp.images.empty() ? SKV_FLAG_HAS_MEDIA : 0u);
        job.hit_count      = (uint32_t)std::min<uint64_t>(cp.hit_count, UINT32_MAX);
        job.payload        = std::move(payload);
        return disk_store.enqueue_spill(std::move(job), blocking);
    }

    /* Evict one checkpoint using 2Q / frequency-weighted protected-tier policy (skipping exclude_ckpt_id if pinned!).
     * Transient single-use periodic checkpoints (Tier 0) ALWAYS evict each other before touching hot shared
     * system prefixes (Tier 2) or short turn anchors (Tier 1), while bounding Tier 2 to protected_prefix_fraction
     * when the cache contains no transient probation entries. */
    bool evict_one_checkpoint(uint64_t exclude_ckpt_id = 0ull, bool allow_disk_spill = true) {
        if (checkpoints.empty()) return false;
        const size_t N = checkpoints.size();
        const uint32_t cap_slots = std::max<uint32_t>(1u, cfg.max_prefix_checkpoints);
        const double frac = std::max(0.0, std::min(1.0, cfg.protected_prefix_fraction));
        const uint32_t protected_cap = std::max<uint32_t>(
            1u, std::min<uint32_t>(cap_slots, (uint32_t)(frac * (double)cap_slots)));

        size_t lru_t0 = N, lru_t1 = N, lru_t2 = N;
        uint32_t total_t2 = 0u;
        for (size_t i = 0; i < N; ++i) {
            const int tier = checkpoint_tier(*checkpoints[i]);
            if (tier == 2) ++total_t2;
            if (exclude_ckpt_id != 0ull && checkpoints[i]->id == exclude_ckpt_id) continue;
            size_t& dst = (tier == 0) ? lru_t0 : ((tier == 1) ? lru_t1 : lru_t2);
            if (dst == N || checkpoints[i]->last_used_tick < checkpoints[dst]->last_used_tick) {
                dst = i;
            }
        }

        size_t best_i = N;
        if (lru_t0 != N) {
            best_i = lru_t0;
        } else if (total_t2 > protected_cap && lru_t2 != N) {
            best_i = lru_t2;
        } else if (lru_t1 != N) {
            best_i = lru_t1;
        } else if (lru_t2 != N) {
            best_i = lru_t2;
        }
        if (best_i == N) return false;

        std::shared_ptr<CheckpointEntry> entry = std::move(checkpoints[best_i]);
        checkpoints.erase(checkpoints.begin() + (ptrdiff_t)best_i);
        if ((entry->token_len % page_tokens) == 0u && entry->token_len > 0u && page_tokens <= MAX_RADIX_PAGE_TOKENS) {
            if (RadixNode* root = radix_root_for(entry->steer_key, false)) {
                prune_radix_path(root, entry->tokens, entry->images, entry->token_len / page_tokens, entry->id);
            }
        }
        if (allow_disk_spill && disk_store.enabled() &&
            entry->token_len >= cfg.kv_disk_min_tokens &&
            (!caps.uses_state_snapshots || entry->snap != nullptr)) {
            spill_checkpoint_to_disk(*entry, /*blocking=*/false);
        }
        for (int32_t p : entry->pages) page_pool.release(p);
        if (caps.uses_state_snapshots && entry->snap) {
            free_snapshots.push_back(entry->snap);
            entry->snap = nullptr;
        }
        return true;
    }

    /* Evict one IDLE warm slot (stale > 1 hr oldest first, else shortest live prefix) */
    bool evict_one_idle_slot(int32_t exclude_slot = -1) {
        const double now = mono_sec();
        int32_t stale_victim = -1;
        double  oldest_stale_ts = std::numeric_limits<double>::max();
        int32_t fresh_victim = -1;
        uint32_t shortest_pos = std::numeric_limits<uint32_t>::max();

        for (uint32_t s = 0u; s < max_batch; ++s) {
            if ((int32_t)s == exclude_slot) continue;
            const Slot& sl = slots[s];
            if (sl.state != SlotState::IDLE) continue;
            const double age = now - sl.last_active_ts;
            if (age > cfg.stale_idle_sec) {
                if (sl.last_active_ts < oldest_stale_ts) {
                    oldest_stale_ts = sl.last_active_ts;
                    stale_victim = (int32_t)s;
                }
            } else {
                if (sl.pos < shortest_pos) {
                    shortest_pos = sl.pos;
                    fresh_victim = (int32_t)s;
                }
            }
        }
        const int32_t victim = (stale_victim >= 0) ? stale_victim : fresh_victim;
        if (victim < 0) return false;
        clear_slot(slots[(size_t)victim]);
        return true;
    }

    /* Evict least-recently-used pages from prefix cache first, then idle slots */
    bool evict_for_kv_page(int32_t exclude_slot) {
        if (evict_one_checkpoint()) return true;
        if (evict_one_idle_slot(exclude_slot)) return true;
        return false;
    }

    /* Reserve writable KV pages covering [0 .. needed_tokens - 1] WITHOUT uploading page tables yet.
     * Tracks persistent sl.page_table_dirty so a failed upload never loses dirtiness on fallback! */
    bool reserve_slot_pages(Slot& sl, uint32_t needed_tokens) {
        if (!paged_kv) return true;
        const uint32_t need_pages = (needed_tokens + page_tokens - 1u) / page_tokens;
        if (need_pages > max_pages_per_seq) return false;
        if (need_pages > sl.pages.size() + 64u) {
            maybe_reclaim_uma_and_trim((int32_t)sl.slot_id, /*check_idle_trim=*/false);
        }

        auto evict_cb = [&]() -> bool { return evict_for_kv_page((int32_t)sl.slot_id); };

        /* Copy-on-write partial tail page if shared with a cached checkpoint before writing into it!
         * With paged MTP-1 KV, MTP position (sl.pos - 1) sits in page (sl.pos - 1) / page_tokens, so
         * even when sl.pos is page-aligned (sl.pos % page_tokens == 0), MTP has not yet written slot
         * (page_tokens - 1) of that last shared page — CoW it before writing MTP[sl.pos - 1]! */
        const bool need_cow_tail =
            !sl.pages.empty() &&
            (((sl.pos % page_tokens) != 0u) || (caps.has_mtp && sl.pos > 0u));
        if (need_cow_tail) {
            const uint32_t tail_idx = ((sl.pos % page_tokens) != 0u)
                ? (sl.pos / page_tokens)
                : ((sl.pos - 1u) / page_tokens);
            if (tail_idx < sl.pages.size() && page_pool.refs(sl.pages[tail_idx]) > 1u) {
                const int32_t old_p = sl.pages[tail_idx];
                /* Evict until either a free page exists OR old_p becomes exclusively owned (refs == 1) */
                while (page_pool.refs(old_p) > 1u && page_pool.used_pages >= page_pool.total_pages) {
                    if (!evict_cb()) break;
                }
                if (page_pool.refs(old_p) > 1u) {
                    int32_t new_p = page_pool.alloc_one(evict_cb);
                    if (new_p < 0) return false;
                    if (!backend->copy_kv_page(new_p, old_p)) {
                        backend->sync_stream();
                        page_pool.release(new_p);
                        return false;
                    }
                    page_pool.release(old_p);
                    sl.pages[tail_idx]  = new_p;
                    sl.page_table_dirty = true;
                }
            }
        }

        while (sl.pages.size() < need_pages) {
            int32_t p = page_pool.alloc_one(evict_cb);
            if (p < 0) return false;
            sl.pages.push_back(p);
            sl.page_table_dirty = true;
        }
        if (page_pool.high_water() > peak_high_water_since_trim) {
            peak_high_water_since_trim = page_pool.high_water();
        }
        return true;
    }

    /* Upload dirty page table to GPU; clears page_table_dirty ONLY upon success. */
    bool upload_slot_pages(Slot& sl) {
        if (!paged_kv || !sl.page_table_dirty) return true;
        if (!backend->set_session_pages(sl.slot_id, sl.pages.data(), (uint32_t)sl.pages.size())) {
            backend->sync_stream();
            return false;
        }
        sl.page_table_dirty = false;
        return true;
    }

    /* Reserve AND upload slot page table to GPU (used on single-slot prefill / spec path) */
    bool ensure_slot_pages(Slot& sl, uint32_t needed_tokens) {
        if (!paged_kv) return true;
        if (!reserve_slot_pages(sl, needed_tokens)) return false;
        return upload_slot_pages(sl);
    }

    void register_radix_checkpoint(const std::shared_ptr<CheckpointEntry>& entry) {
        if (!entry || (entry->token_len % page_tokens) != 0u || entry->token_len == 0u ||
            page_tokens > MAX_RADIX_PAGE_TOKENS) {
            return;
        }
        RadixNode* cur = radix_root_for(entry->steer_key, true);
        const uint32_t full_pages = entry->token_len / page_tokens;
        for (uint32_t pg = 0u; pg < full_pages && pg < entry->pages.size(); ++pg) {
            const uint64_t mhash = page_media_hash(entry->images, pg * page_tokens, page_tokens);
            PageKey key = PageKey::from_slice(entry->tokens.data() + (size_t)pg * page_tokens, page_tokens, mhash);
            auto it = cur->children.find(key);
            if (it == cur->children.end()) {
                auto node = std::make_unique<RadixNode>();
                node->page_id = entry->pages[pg];
                node->last_used_tick = entry->last_used_tick;
                it = cur->children.emplace(key, std::move(node)).first;
            } else {
                it->second->last_used_tick = entry->last_used_tick;
            }
            cur = it->second.get();
        }
        cur->checkpoint_id = entry->id;
    }

    /* Restore a verified checkpoint from KvDiskStore into freshly allocated GPU KV pages + snapshot,
     * registering it in the RAM Radix cache so future requests hit RAM directly. */
    std::shared_ptr<CheckpointEntry> restore_disk_checkpoint_to_ram(
        const std::string& hex_key, uint64_t exclude_ckpt_id)
    {
        if (!disk_store.enabled() || !paged_kv || cfg.max_prefix_checkpoints == 0u) return nullptr;
        const double t0 = mono_sec();

        std::vector<uint8_t> payload;
        KvDiskEntryMeta meta{};
        if (!disk_store.load_verified_payload(hex_key, payload, meta)) {
            return nullptr;
        }
        if (meta.token_count == 0u || meta.token_count >= max_ctx || meta.tokens.size() != meta.token_count) {
            disk_store.purge_corrupt_entry(hex_key);
            return nullptr;
        }
        const uint32_t n_pages = (meta.token_count + page_tokens - 1u) / page_tokens;
        if (n_pages == 0u || n_pages > max_pages_per_seq || n_pages > page_pool.total_pages) {
            return nullptr;
        }

        BackendSnapshot dst_snap = nullptr;
        if (caps.uses_state_snapshots) {
            dst_snap = acquire_snapshot(exclude_ckpt_id, /*allow_disk_spill=*/true);
            if (!dst_snap) return nullptr;
        } else if (checkpoints.size() >= cfg.max_prefix_checkpoints) {
            if (!evict_one_checkpoint(exclude_ckpt_id, true)) return nullptr;
        }

        std::vector<int32_t> dst_pages;
        dst_pages.reserve(n_pages);
        auto evict_cb = [&]() -> bool {
            if (evict_one_checkpoint(exclude_ckpt_id, true)) return true;
            return evict_one_idle_slot(-1);
        };
        for (uint32_t i = 0u; i < n_pages; ++i) {
            const int32_t p = page_pool.alloc_one(evict_cb);
            if (p < 0) {
                for (int32_t rp : dst_pages) page_pool.release(rp);
                if (caps.uses_state_snapshots && dst_snap) free_snapshots.push_back(dst_snap);
                return nullptr;
            }
            dst_pages.push_back(p);
        }

        if (!backend->deserialize_checkpoint(
                payload.data(), payload.size(), dst_snap,
                dst_pages.data(), n_pages, meta.token_count)) {
            backend->sync_stream();
            for (int32_t rp : dst_pages) page_pool.release(rp);
            if (caps.uses_state_snapshots && dst_snap) free_snapshots.push_back(dst_snap);
            disk_store.purge_corrupt_entry(hex_key);
            return nullptr;
        }

        auto entry = std::make_shared<CheckpointEntry>();
        entry->id             = next_ckpt_id++;
        entry->snap           = dst_snap;
        entry->token_len      = meta.token_count;
        entry->tokens         = std::move(meta.tokens);
        entry->pages          = std::move(dst_pages);
        entry->rendered_bytes = std::move(meta.rendered_bytes);
        entry->visible_bytes  = std::move(meta.visible_bytes);
        entry->images         = std::move(meta.images);
        entry->last_used_tick = ++lru_tick;
        entry->hit_count      = 1ull;
        entry->is_periodic    = meta.is_periodic();
        entry->steer_key      = meta.steer_key;

        register_radix_checkpoint(entry);
        checkpoints.push_back(entry);

        const double restore_ms = (mono_sec() - t0) * 1000.0;
        disk_store.record_restore_hit(hex_key, restore_ms);
        return entry;
    }

    /* Insert a Hybrid Checkpoint for slot's current exact state [0..sl.pos-1].
     * Returns the saved or deduplicated checkpoint ID (0 if not cached). */
    uint64_t save_prefix_checkpoint(const Slot& sl,
                                    const std::string& rendered_bytes,
                                    const std::string& visible_bytes,
                                    uint64_t exclude_ckpt_id = 0ull,
                                    bool is_periodic = false,
                                    bool promote_on_dedup = false)
    {
        if (!paged_kv || cfg.max_prefix_checkpoints == 0u || sl.pos == 0u) return 0ull;
        if (sl.live_tokens.size() != sl.pos) return 0ull;
        if (cuts_inside_image(sl.live_images, sl.pos)) return 0ull;

        /* Deduplicate if exact same token sequence, steering cache key, & media spans are already cached */
        for (auto& cp : checkpoints) {
            if (cp->steer_key == sl.live_steer_key && cp->token_len == sl.pos &&
                memcmp(cp->tokens.data(), sl.live_tokens.data(), (size_t)sl.pos * sizeof(int32_t)) == 0 &&
                media_prefix_equal(cp->images, sl.live_images, sl.pos)) {
                if (promote_on_dedup) cp->hit_count += 1ull;
                cp->last_used_tick = ++lru_tick;
                if (!is_periodic) cp->is_periodic = false;
                if (!rendered_bytes.empty() && cp->rendered_bytes.empty()) cp->rendered_bytes = rendered_bytes;
                if (!visible_bytes.empty()  && cp->visible_bytes.empty())  cp->visible_bytes  = visible_bytes;
                return cp->id;
            }
        }

        /* Lazily acquire a Hybrid Snapshot slot (evicting via 2Q policy if pool full, never evicting exclude_ckpt_id!) */
        BackendSnapshot snap = nullptr;
        if (caps.uses_state_snapshots) {
            snap = acquire_snapshot(exclude_ckpt_id, /*allow_disk_spill=*/true);
            if (!snap) return 0ull;

            if (!backend->save_snapshot(sl.slot_id, snap)) {
                backend->sync_stream();
                free_snapshots.push_back(snap);
                return 0ull;
            }
        } else {
            if (checkpoints.size() >= cfg.max_prefix_checkpoints) {
                if (!evict_one_checkpoint(exclude_ckpt_id)) return 0ull;
            }
        }

        const uint32_t n_pages = (sl.pos + page_tokens - 1u) / page_tokens;
        auto entry = std::make_shared<CheckpointEntry>();
        const uint64_t saved_id = next_ckpt_id++;
        entry->id             = saved_id;
        entry->snap           = snap;
        entry->token_len      = sl.pos;
        entry->tokens         = sl.live_tokens;
        entry->pages.assign(sl.pages.begin(), sl.pages.begin() + (ptrdiff_t)std::min<size_t>(n_pages, sl.pages.size()));
        for (int32_t p : entry->pages) page_pool.retain(p);
        entry->rendered_bytes = rendered_bytes;
        entry->visible_bytes  = visible_bytes;
        entry->images         = sl.live_images;
        entry->last_used_tick = ++lru_tick;
        entry->hit_count      = 0ull;
        entry->is_periodic    = is_periodic;
        entry->steer_key      = sl.live_steer_key;

        /* Also index full pages in the exact Radix Tree for fast lookup */
        register_radix_checkpoint(entry);

        checkpoints.push_back(std::move(entry));
        return saved_id;
    }

    /* Probe HybridPrefixCache (+ KvDiskStore fallback/override) for the best matching checkpoint for req */
    std::shared_ptr<CheckpointEntry> find_best_checkpoint(
        const RequestSpec& req, ReuseProbeResult& out_res, uint32_t live_slot_cached_tokens = 0u)
    {
        out_res = ReuseProbeResult{};
        if (!paged_kv || (checkpoints.empty() && !disk_store.enabled())) return nullptr;

        std::shared_ptr<CheckpointEntry> best_cp;
        ReuseProbeResult best_probe{};

        const auto req_sk = req.steering.prefill_cache_key();

        /* Fast exact Radix Tree walk first to locate the deepest exact page-aligned checkpoint */
        uint64_t radix_best_id = 0ull;
        if (!checkpoints.empty() && req.prompt_tokens.size() > page_tokens && page_tokens <= MAX_RADIX_PAGE_TOKENS) {
            RadixNode* cur = radix_root_for(req_sk, false);
            const uint32_t max_full = (uint32_t)((req.prompt_tokens.size() - 1u) / page_tokens);
            for (uint32_t pg = 0u; cur != nullptr && pg < max_full; ++pg) {
                const uint64_t mhash = page_media_hash(req.images, pg * page_tokens, page_tokens);
                PageKey key = PageKey::from_slice(req.prompt_tokens.data() + (size_t)pg * page_tokens, page_tokens, mhash);
                auto it = cur->children.find(key);
                if (it == cur->children.end()) break;
                cur = it->second.get();
                const uint32_t end_tok = (pg + 1u) * page_tokens;
                if (cur->checkpoint_id != 0ull &&
                    (req.images.empty() || snap_prefix_before_image(req.images, end_tok) == end_tok)) {
                    radix_best_id = cur->checkpoint_id;
                }
            }
        }
        if (radix_best_id != 0ull) {
            for (auto& cp : checkpoints) {
                if (cp->id == radix_best_id && cp->steer_key == req_sk &&
                    cp->token_len < req.prompt_tokens.size() &&
                    media_prefix_equal(req.images, cp->images, cp->token_len)) {
                    best_cp = cp;
                    best_probe.cached_tokens  = cp->token_len;
                    best_probe.suffix_tok_off = cp->token_len;
                    best_probe.is_byte_hit    = false;
                    best_probe.is_visible_hit = false;
                    break;
                }
            }
        }

        /* Also scan bounded checkpoint pool for exact non-16-aligned turn anchors,
         * rendered-byte prefix matches, and visible-transcript (<think>-stripped) matches! */
        for (auto& cp : checkpoints) {
            if (cp->steer_key != req_sk) continue;
            if (cp->token_len <= best_probe.cached_tokens && !best_probe.is_visible_hit) {
                continue;
            }
            ReuseProbeResult r = probe_reuse_candidate(
                req, cp->tokens, cp->rendered_bytes, cp->visible_bytes, cp->images, false);
            if (r.cached_tokens == 0u) continue;
            const bool strictly_better =
                (r.cached_tokens > best_probe.cached_tokens) ||
                (r.cached_tokens == best_probe.cached_tokens && !r.is_visible_hit && best_probe.is_visible_hit);
            if (strictly_better) {
                best_cp    = cp;
                best_probe = r;
            }
        }

        /* Disk-persisted prefix cache lookup: restore when RAM has no match OR disk has a
         * strictly longer match than RAM/live-slot by >= kv_disk_min_tokens (default 512). */
        bool restored_from_disk = false;
        if (disk_store.enabled() && cfg.max_prefix_checkpoints > 0u) {
            const uint32_t ram_best_tokens = std::max(best_probe.cached_tokens, live_slot_cached_tokens);
            struct DiskCand {
                std::string      hex_key;
                ReuseProbeResult probe{};
                uint32_t         hit_count = 0u;
            };
            std::vector<DiskCand> cands;
            disk_store.for_each_matching([&](const KvDiskEntryMeta& e) {
                if (e.steer_key != req_sk) return;
                if (ram_best_tokens > 0u && e.token_count < ram_best_tokens + cfg.kv_disk_min_tokens) return;
                ReuseProbeResult r = probe_reuse_candidate(
                    req, e.tokens, e.rendered_bytes, e.visible_bytes, e.images, false);
                if (r.cached_tokens == 0u) return;
                if (ram_best_tokens > 0u && r.cached_tokens < ram_best_tokens + cfg.kv_disk_min_tokens) return;
                cands.push_back(DiskCand{e.hex_key, r, e.hit_count});
            });
            if (!cands.empty()) {
                std::sort(cands.begin(), cands.end(), [](const DiskCand& a, const DiskCand& b) {
                    if (a.probe.cached_tokens != b.probe.cached_tokens) {
                        return a.probe.cached_tokens > b.probe.cached_tokens;
                    }
                    if (a.probe.is_visible_hit != b.probe.is_visible_hit) {
                        return !a.probe.is_visible_hit;
                    }
                    return a.hit_count > b.hit_count;
                });
                const uint64_t fallback_id = best_cp ? best_cp->id : 0ull;
                for (const DiskCand& dc : cands) {
                    auto restored = restore_disk_checkpoint_to_ram(dc.hex_key, fallback_id);
                    if (restored) {
                        best_cp            = std::move(restored);
                        best_probe         = dc.probe;
                        restored_from_disk = true;
                        break;
                    }
                }
            }
        }

        if (!best_cp) return nullptr;

        /* Re-run probe with suffix extraction if it was a byte/visible hit */
        if (best_probe.is_byte_hit || best_probe.is_visible_hit) {
            out_res = probe_reuse_candidate(
                req, best_cp->tokens, best_cp->rendered_bytes, best_cp->visible_bytes, best_cp->images, true);
            if (out_res.cached_tokens == 0u) return nullptr;
        } else {
            out_res = best_probe;
        }
        if (!restored_from_disk) {
            best_cp->hit_count += 1ull;
        }
        best_cp->last_used_tick = ++lru_tick;
        return best_cp;
    }

    /* Unified 3-tier Reuse- & Staleness-Aware Slot Affinity Routing */
    int32_t select_slot_for_request(const RequestSpec& req, ReuseProbeResult& out_slot_hit) {
        out_slot_hit = ReuseProbeResult{};
        const double now = mono_sec();

        /* Prompt-logprob requests MUST perform a cold full-prompt teacher-forced prefill from pos 0
         * (zero prefix-cache or live-slot reuse), so skip Tier 1 prefix probing & slot-0 spec affinity. */
        if (!req.return_prompt_logprobs) {
            /* Tier 1 (score > 0): IDLE slot with longest live reusable prefix (0 ms restore!) */
            const auto req_sk = req.steering.prefill_cache_key();
            int32_t best_hit_slot = -1;
            ReuseProbeResult best_hit{};
            for (uint32_t s = 0u; s < max_batch; ++s) {
                const Slot& sl = slots[s];
                if (sl.state != SlotState::IDLE || sl.pos == 0u) continue;
                if (sl.live_steer_key != req_sk) continue;
                ReuseProbeResult r = probe_reuse_candidate(
                    req, sl.live_tokens, sl.live_rendered, sl.live_visible, sl.live_images, false);
                if (r.cached_tokens == 0u) continue;
                const bool better =
                    (r.cached_tokens > best_hit.cached_tokens) ||
                    (r.cached_tokens == best_hit.cached_tokens && !r.is_visible_hit && best_hit.is_visible_hit);
                if (better) {
                    best_hit_slot = (int32_t)s;
                    best_hit = r;
                }
            }
            if (best_hit_slot >= 0) {
                const Slot& sl = slots[(size_t)best_hit_slot];
                if (best_hit.is_byte_hit || best_hit.is_visible_hit) {
                    out_slot_hit = probe_reuse_candidate(
                        req, sl.live_tokens, sl.live_rendered, sl.live_visible, sl.live_images, true);
                    if (out_slot_hit.cached_tokens > 0u) return best_hit_slot;
                } else {
                    out_slot_hit = best_hit;
                    return best_hit_slot;
                }
            }

            /* Speculative Slot-0 affinity: when no other request is active and no live
             * prefix hit matched above, prefer reusing an IDLE slot 0 (which will be cleanly archived
             * into the prefix cache before reset) over a FREE slot 1..max_batch-1 so solo requests
             * consistently get NVFP4 DFlash2 + SWITCH / MTP-1 / SuffixIndex! */
            if (!req.return_gen_logprobs && caps.has_speculation && slots[0].state == SlotState::IDLE) {
                bool any_active = false;
                for (uint32_t s = 0u; s < max_batch; ++s) {
                    if (slots[s].state == SlotState::PREFILLING || slots[s].state == SlotState::DECODING) {
                        any_active = true;
                        break;
                    }
                }
                if (!any_active) {
                    return 0;
                }
            }
        }

        /* Tier 2 (score == 0): FREE slot (lowest index first -> slot 0 speculative affinity!) */
        for (uint32_t s = 0u; s < max_batch; ++s) {
            if (slots[s].state == SlotState::FREE) {
                return (int32_t)s;
            }
        }

        /* Tier 3 (score < 0): Evict stale IDLE (> 1 hr, oldest first), else shortest live prefix */
        int32_t stale_victim = -1;
        double  oldest_stale_ts = std::numeric_limits<double>::max();
        int32_t fresh_victim = -1;
        uint32_t shortest_pos = std::numeric_limits<uint32_t>::max();
        for (uint32_t s = 0u; s < max_batch; ++s) {
            const Slot& sl = slots[s];
            if (sl.state != SlotState::IDLE) continue;
            const double age = now - sl.last_active_ts;
            if (age > cfg.stale_idle_sec) {
                if (sl.last_active_ts < oldest_stale_ts) {
                    oldest_stale_ts = sl.last_active_ts;
                    stale_victim = (int32_t)s;
                }
            } else if (sl.pos < shortest_pos) {
                shortest_pos = sl.pos;
                fresh_victim = (int32_t)s;
            }
        }
        return (stale_victim >= 0) ? stale_victim : fresh_victim;
    }

    /* Fast O(depth) radix prefix page match counter for prefix-aware batch coalescing */
    uint32_t count_radix_prefix_pages(const std::vector<int32_t>& toks,
                                      const std::vector<ImageSpanPayload>& imgs,
                                      const SteeringParams::PrefillCacheKey& sk) const {
        if (!paged_kv || toks.size() <= page_tokens || page_tokens > MAX_RADIX_PAGE_TOKENS) return 0u;
        const RadixNode* cur = radix_root_for_const(sk);
        if (!cur) return 0u;
        const uint32_t max_full = (uint32_t)((toks.size() - 1u) / page_tokens);
        uint32_t matched = 0u;
        for (uint32_t pg = 0u; pg < max_full; ++pg) {
            const uint64_t mhash = page_media_hash(imgs, pg * page_tokens, page_tokens);
            PageKey key = PageKey::from_slice(toks.data() + (size_t)pg * page_tokens, page_tokens, mhash);
            auto it = cur->children.find(key);
            if (it == cur->children.end()) break;
            cur = it->second.get();
            ++matched;
        }
        return matched;
    }

    void admit_waiting_requests() {
        constexpr size_t   COALESCE_WINDOW  = 8u;
        constexpr uint32_t MAX_FIFO_BYPASS  = 4u;
        constexpr double   FIFO_MAX_AGE_SEC = 0.25;

        while (true) {
            std::unique_ptr<ActiveRequest> ar;
            ReuseProbeResult probe{};
            int32_t slot_idx = -1;
            bool coalesced_pick = false;
            {
                std::unique_lock<std::mutex> lk(q_mu);
                /* Drop cancelled requests at queue head before occupying any slot */
                while (!waiting.empty() && waiting.front()->handle->cancelled.load(std::memory_order_acquire)) {
                    auto canc = std::move(waiting.front());
                    waiting.pop_front();
                    lk.unlock();
                    TokenEvent ev{};
                    ev.finished = true;
                    ev.finish_reason = "cancelled";
                    push_event(canc->handle, std::move(ev));
                    lk.lock();
                }
                if (waiting.empty()) break;

                /* Quick capacity check: do we have at least one FREE or IDLE slot? */
                bool has_slot = false;
                for (uint32_t s = 0u; s < max_batch; ++s) {
                    if (slots[s].state == SlotState::FREE || slots[s].state == SlotState::IDLE) {
                        has_slot = true;
                        break;
                    }
                }
                if (!has_slot) break;

                const double now = mono_sec();
                size_t pick_idx = 0u;
                const ActiveRequest& head = *waiting.front();
                const bool force_fifo = (waiting.size() == 1u) ||
                                        (head.bypass_count >= MAX_FIFO_BYPASS) ||
                                        ((now - head.enqueue_ts) >= FIFO_MAX_AGE_SEC);

                if (force_fifo) {
                    slot_idx = select_slot_for_request(head.spec, probe);
                    pick_idx = 0u;
                } else {
                    /* Light prefix-aware batch coalescing over bounded lookahead window:
                     * favors live IDLE slot hits, hot radix-prefix hits, and active-wave
                     * shared prompt domains (reducing MoE expert unions) while bounding
                     * FIFO bypasses to MAX_FIFO_BYPASS. */
                    const size_t win = std::min(waiting.size(), COALESCE_WINDOW);
                    int64_t best_score = std::numeric_limits<int64_t>::min();
                    int32_t best_slot  = -1;
                    ReuseProbeResult best_probe{};
                    size_t best_i = 0u;

                    for (size_t i = 0u; i < win; ++i) {
                        const ActiveRequest& cand = *waiting[i];
                        if (cand.handle->cancelled.load(std::memory_order_acquire)) continue;
                        ReuseProbeResult rp{};
                        const int32_t s_cand = select_slot_for_request(cand.spec, rp);
                        if (s_cand < 0) continue;

                        int64_t score = -(int64_t)i * 64; /* FIFO tie-breaker */
                        uint32_t est_cached = 0u;
                        if (rp.cached_tokens > 0u) {
                            est_cached = rp.cached_tokens;
                            score += 100000 + (int64_t)std::min<uint32_t>(rp.cached_tokens, 65536u);
                        } else if (paged_kv && !checkpoints.empty()) {
                            const uint32_t rpages = count_radix_prefix_pages(
                                cand.spec.prompt_tokens, cand.spec.images,
                                cand.spec.steering.prefill_cache_key());
                            if (rpages > 0u) {
                                est_cached = rpages * page_tokens;
                                score += 50000 + (int64_t)std::min<uint32_t>(est_cached, 32768u);
                            }
                        }
                        /* SRPT preference on remaining uncached prompt length (tie-broken by arrival order) */
                        const uint32_t cand_len = (uint32_t)cand.spec.prompt_tokens.size();
                        const uint32_t est_rem  = (cand_len > est_cached) ? (cand_len - est_cached) : 0u;
                        score -= (int64_t)(std::min<uint32_t>(est_rem, 65536u) / 64u);
                        /* Coalesce with active PREFILLING / DECODING wave sharing prompt prefix/domain */
                        bool dom_match = false, pfx_match = false;
                        for (uint32_t s = 0u; s < max_batch; ++s) {
                            const Slot& sl = slots[s];
                            if (sl.state != SlotState::PREFILLING && sl.state != SlotState::DECODING) continue;
                            if (cand.domain_hash != 0ull && sl.domain_hash == cand.domain_hash) dom_match = true;
                            if (cand.prefix_hash != 0ull && sl.prefix_hash == cand.prefix_hash) pfx_match = true;
                        }
                        if (dom_match)      score += 4000;
                        else if (pfx_match) score += 1000;

                        if (score > best_score) {
                            best_score = score;
                            best_slot  = s_cand;
                            best_probe = std::move(rp);
                            best_i     = i;
                        }
                    }
                    if (best_slot < 0) break;
                    slot_idx = best_slot;
                    probe    = std::move(best_probe);
                    pick_idx = best_i;
                    if (pick_idx > 0u) {
                        coalesced_pick = true;
                        for (size_t i = 0u; i < pick_idx; ++i) {
                            waiting[i]->bypass_count += 1u;
                        }
                    }
                }

                if (slot_idx < 0) break;
                ar = std::move(waiting[pick_idx]);
                waiting.erase(waiting.begin() + (ptrdiff_t)pick_idx);
            }
            if (coalesced_pick) {
                std::lock_guard<std::mutex> lk(stats_mu);
                stats.prefix_coalesce_hits += 1u;
            }
            admit_into_slot(slots[(size_t)slot_idx], std::move(ar), probe);
        }
    }

    void admit_into_slot(Slot& sl, std::unique_ptr<ActiveRequest> ar, const ReuseProbeResult& slot_hit) {
        const RequestSpec& sp = ar->spec;
        if (sp.prompt_tokens.empty()) {
            TokenEvent ev{};
            ev.finished = true;
            ev.error = true;
            ev.finish_reason = "error";
            push_event(ar->handle, std::move(ev));
            return;
        }

        /* Check if HybridPrefixCache (or KvDiskStore) has an even longer hit than the slot_hit.
         * Bypass prefix cache AND live-slot reuse completely when prompt logprobs are requested
         * so every prompt token [1..P-1] is scored from a clean cold prefill starting at pos 0. */
        ReuseProbeResult cp_hit{};
        std::shared_ptr<CheckpointEntry> best_cp = sp.return_prompt_logprobs
            ? nullptr
            : find_best_checkpoint(sp, cp_hit, slot_hit.cached_tokens);

        /* Under speculative serving (greedy OR lossless stochastic DFlash2 / Batched MTP-1), restoring a tiny
         * prefix checkpoint (< 64 tokens, e.g. the 13-token default chat header) that lacks
         * preserved speculative KV state saves < 4 ms of prefill while sacrificing 1.3-3x decode
         * throughput. Skip tiny non-speculative checkpoints when speculation can run instead. */
        const bool need_df_spec = caps.has_block_spec && !sp.return_prompt_logprobs && !sp.return_gen_logprobs;
        const bool need_mtp_spec = caps.has_mtp && !sp.return_prompt_logprobs && !sp.return_gen_logprobs &&
                                   (sl.slot_id == 0u || caps.has_batch_mtp);
        const bool cp_has_spec = best_cp && (!caps.uses_state_snapshots || best_cp->snap != nullptr) &&
                                 ((need_df_spec && backend->snapshot_has_block_spec(best_cp->snap)) ||
                                  (!need_df_spec && need_mtp_spec && backend->snapshot_has_mtp(best_cp->snap)));
        if ((need_df_spec || need_mtp_spec) && best_cp && cp_hit.cached_tokens < 64u && !cp_has_spec) {
            best_cp.reset();
            cp_hit = ReuseProbeResult{};
        }

        const bool use_slot_live =
            !sp.return_prompt_logprobs &&
            (sl.state == SlotState::IDLE) &&
            (slot_hit.cached_tokens > 0u) &&
            (slot_hit.cached_tokens >= cp_hit.cached_tokens);

        auto build_rebased_suffix_images = [&](const ReuseProbeResult& hit) {
            ar->images.clear();
            for (const auto& img : sp.images) {
                if (img.meta.tok_offset >= hit.suffix_tok_off) {
                    ImageSpanPayload adj = img;
                    adj.meta.tok_offset = (img.meta.tok_offset - hit.suffix_tok_off) + hit.cached_tokens;
                    ar->images.push_back(std::move(adj));
                }
            }
        };

        if (use_slot_live) {
            /* Zero-copy, zero-restore in-slot live hit! */
            ar->cached_tokens = slot_hit.cached_tokens;
            ar->visible_hit   = slot_hit.is_visible_hit;
            if (slot_hit.is_byte_hit || slot_hit.is_visible_hit) {
                ar->effective_tokens = sl.live_tokens;
                ar->effective_tokens.insert(ar->effective_tokens.end(),
                                            slot_hit.suffix_tokens.begin(), slot_hit.suffix_tokens.end());
                build_rebased_suffix_images(slot_hit);
            } else {
                ar->effective_tokens = sp.prompt_tokens;
                ar->images           = sp.images;
            }
            ar->prefill_offset = slot_hit.cached_tokens;
            /* Live slot state already resides at sl.pos == cached_tokens!
             * Preserve speculative state whenever MTP KV and/or block-spec tap ring stay strictly synced. */
            const bool mtp_synced = sl.mtp_valid && caps.has_mtp && sl.pos > 0u &&
                                    (backend->mtp_slot_pos(sl.slot_id) == sl.pos - 1u);
            const bool df_synced  = sl.df_valid && caps.has_block_spec &&
                                    backend->block_spec_slot_valid(sl.slot_id);
            sl.mtp_valid = mtp_synced;
            sl.df_valid  = df_synced;
            {
                std::lock_guard<std::mutex> lk(stats_mu);
                stats.slot_affinity_hits += 1u;
                stats.prefix_cache_hits  += 1u;
                if (ar->visible_hit) stats.visible_cache_hits += 1u;
                stats.total_cached_tokens += ar->cached_tokens;
            }
        } else {
            /* Archive departing IDLE slot into prefix cache before clearing it.
             * Pin best_cp->id so archiving can NEVER evict the checkpoint we are about to restore! */
            const uint64_t pinned_cp_id = best_cp ? best_cp->id : 0ull;
            if (sl.state == SlotState::IDLE && sl.pos >= page_tokens) {
                save_prefix_checkpoint(sl, sl.live_rendered, sl.live_visible, pinned_cp_id);
            }
            clear_slot(sl);

            const bool cp_ready = best_cp != nullptr &&
                                  (!caps.uses_state_snapshots || best_cp->snap != nullptr) &&
                                  cp_hit.cached_tokens > 0u;
            if (cp_ready) {
                /* Restore Checkpoint (shared KV pages + optional recurrent/speculative snapshot) into sl! */
                ar->cached_tokens = cp_hit.cached_tokens;
                ar->visible_hit   = cp_hit.is_visible_hit;
                if (cp_hit.is_byte_hit || cp_hit.is_visible_hit) {
                    ar->effective_tokens = best_cp->tokens;
                    ar->effective_tokens.insert(ar->effective_tokens.end(),
                                                cp_hit.suffix_tokens.begin(), cp_hit.suffix_tokens.end());
                    build_rebased_suffix_images(cp_hit);
                } else {
                    ar->effective_tokens = sp.prompt_tokens;
                    ar->images           = sp.images;
                }
                ar->prefill_offset = cp_hit.cached_tokens;

                sl.pages = best_cp->pages;
                for (int32_t p : sl.pages) page_pool.retain(p);
                sl.live_tokens   = best_cp->tokens;
                sl.live_rendered = best_cp->rendered_bytes;
                sl.live_visible  = best_cp->visible_bytes;
                sl.live_images   = best_cp->images;
                sl.pos           = best_cp->token_len;

                bool ok = backend->set_session_pages(sl.slot_id, sl.pages.data(), (uint32_t)sl.pages.size()) &&
                          backend->restore_snapshot(sl.slot_id, best_cp->snap, best_cp->token_len);
                backend->sync_stream();
                if (!ok) {
                    /* Fallback to cold prefill on error */
                    clear_slot(sl);
                    backend->reset_session(sl.slot_id);
                    ar->effective_tokens = sp.prompt_tokens;
                    ar->images           = sp.images;
                    ar->cached_tokens    = 0u;
                    ar->prefill_offset   = 0u;
                    ar->visible_hit      = false;
                    sl.mtp_valid = caps.has_mtp && (sl.slot_id == 0u || caps.has_batch_mtp);
                    sl.df_valid  = caps.has_block_spec;
                } else {
                    sl.mtp_valid = caps.has_mtp &&
                                   backend->snapshot_has_mtp(best_cp->snap) &&
                                   (sl.slot_id == 0u || caps.has_batch_mtp) &&
                                   (sl.pos > 0u) &&
                                   (backend->mtp_slot_pos(sl.slot_id) == sl.pos - 1u);
                    sl.df_valid  = caps.has_block_spec &&
                                   backend->snapshot_has_block_spec(best_cp->snap) &&
                                   backend->block_spec_slot_valid(sl.slot_id);
                    std::lock_guard<std::mutex> lk(stats_mu);
                    stats.prefix_cache_hits   += 1u;
                    if (ar->visible_hit) stats.visible_cache_hits += 1u;
                    stats.total_cached_tokens += ar->cached_tokens;
                }
            } else {
                /* Cold prefill */
                backend->reset_session(sl.slot_id);
                ar->effective_tokens = sp.prompt_tokens;
                ar->images           = sp.images;
                ar->cached_tokens    = 0u;
                ar->prefill_offset   = 0u;
                ar->visible_hit      = false;
                sl.mtp_valid = caps.has_mtp && (sl.slot_id == 0u || caps.has_batch_mtp);
                sl.df_valid  = caps.has_block_spec;
                if (caps.has_suffix_spec) {
                    backend->suffix_reset_slot(sl.slot_id);
                }
            }
        }

        /* Build uncached suffix-relative image spans ONCE after cached_tokens is finalized.
         * Keeps ar->images in full effective_tokens coordinates for live_images / checkpointing /
         * snap_pos_past_image, while backend multimodal prefill receives prompt_tok_offset = 0 on
         * the first uncached suffix chunk (anchoring M-RoPE to cur_pos + session_mrope_delta!). */
        ar->suffix_prefill_images.clear();
        for (const auto& img : ar->images) {
            if (img.meta.tok_offset >= ar->cached_tokens) {
                ImageSpanPayload rel = img;
                rel.meta.tok_offset -= ar->cached_tokens;
                ar->suffix_prefill_images.push_back(std::move(rel));
            }
        }

        /* Enforce max_ctx guard */
        if (ar->effective_tokens.size() >= max_ctx) {
            clear_slot(sl);
            TokenEvent ev{};
            ev.finished = true;
            ev.error = true;
            ev.finish_reason = "error";
            push_event(ar->handle, std::move(ev));
            return;
        }

        ar->sampling                = sp.sampling;
        ar->sampling.presence_reset = true;
        ar->in_tool_call = false;
        ar->in_think     = sp.start_in_think;
        if (sp.return_prompt_logprobs || sp.return_gen_logprobs) {
            sl.mtp_valid = false;
            sl.df_valid  = false;
        }
        if (sp.return_prompt_logprobs) {
            ar->handle->prompt_logprobs.assign(ar->effective_tokens.size(),
                                               std::numeric_limits<float>::quiet_NaN());
        }
        ar->handle->prompt_tokens = (uint32_t)ar->effective_tokens.size();
        ar->handle->cached_tokens = ar->cached_tokens;
        ar->handle->visible_hit   = ar->visible_hit;

        /* Advance turn_checkpoints cursor past already-cached prefix */
        ar->next_ckpt_idx = 0u;
        while (ar->next_ckpt_idx < sp.turn_checkpoints.size() &&
               sp.turn_checkpoints[ar->next_ckpt_idx] <= ar->prefill_offset) {
            ++ar->next_ckpt_idx;
        }
        ar->next_periodic_pos = (cfg.periodic_checkpoint_stride > 0u)
            ? ((ar->prefill_offset / cfg.periodic_checkpoint_stride) + 1u) * cfg.periodic_checkpoint_stride
            : 0u;

        sl.prefix_hash         = ar->prefix_hash;
        sl.domain_hash         = ar->domain_hash;
        sl.last_prompt_ckpt_id = 0ull;
        sl.live_steer_key      = sp.steering.prefill_cache_key();
        sl.req            = std::move(ar);
        sl.state          = SlotState::PREFILLING;
        sl.last_active_ts = mono_sec();
        apply_slot_steering(sl);

        {
            std::lock_guard<std::mutex> lk(stats_mu);
            stats.total_requests += 1u;
        }
    }

    void flush_deferred_checkpoints() {
        if (deferred_ckpt_slots.empty()) return;
        const size_t n = deferred_ckpt_slots.size();
        const size_t keep = (cfg.max_prefix_checkpoints > 0u)
                            ? std::min<size_t>(n, (size_t)cfg.max_prefix_checkpoints)
                            : 0u;
        const size_t start = n - keep;
        for (size_t i = start; i < n; ++i) {
            const Slot& sl = slots[deferred_ckpt_slots[i]];
            if (sl.state == SlotState::IDLE && sl.pos >= page_tokens) {
                save_prefix_checkpoint(sl, sl.live_rendered, sl.live_visible, sl.last_prompt_ckpt_id);
            }
        }
        deferred_ckpt_slots.clear();
        maybe_reclaim_uma_and_trim(-1, /*check_idle_trim=*/true);
    }

    void finish_slot_request(Slot& sl, const char* finish_reason, bool keep_warm_idle,
                             bool defer_checkpoint = false, EventWakeup** deferred_wake = nullptr) {
        if (!sl.req) {
            clear_slot(sl);
            return;
        }
        ActiveRequest& ar = *sl.req;
        const bool stopped_on_eos = (strcmp(finish_reason, "stop") == 0);

        /* Update slot's rendered/visible transcript keys for future turn N+1 reuse!
         * Always recompute fresh so stale keys from earlier turns are never retained. */
        sl.live_rendered.clear();
        sl.live_visible.clear();
        if (keep_warm_idle && sl.pos > 0u) {
            if (ar.spec.build_visible_completion) {
                /* Pass only tokens actually evaluated into sl.live_tokens:
                 * - stopped_on_eos: trailing EOS was NOT evaluated (callback stops at EOS).
                 * - !stopped_on_eos: last generated token was NOT evaluated yet. */
                std::vector<int32_t> eval_gen;
                if (stopped_on_eos) {
                    eval_gen = ar.generated_tokens;
                } else if (ar.generated_tokens.size() > 1u) {
                    eval_gen.assign(ar.generated_tokens.begin(), ar.generated_tokens.end() - 1);
                }
                std::string vis_comp = ar.spec.build_visible_completion(eval_gen, stopped_on_eos);
                if (!vis_comp.empty()) {
                    sl.live_visible = std::move(vis_comp);
                }
            }
            if (!ar.visible_hit && !ar.spec.rendered_bytes.empty() && sl.pos == ar.effective_tokens.size()) {
                sl.live_rendered = ar.spec.rendered_bytes;
            }
        }

        const bool is_err = (strcmp(finish_reason, "error") == 0);
        const bool is_completed =
            (strcmp(finish_reason, "stop") == 0) ||
            (strcmp(finish_reason, "length") == 0) ||
            (strcmp(finish_reason, "cancelled") == 0 &&
             ar.handle->completed_by_client.load(std::memory_order_acquire));
        if (is_completed) {
            requests_completed_total.fetch_add(1ull, std::memory_order_relaxed);
        }
        FastTokenEvent done_fe{};
        done_fe.flags = FastTokenEvent::FLAG_FINISHED |
                        (is_err ? FastTokenEvent::FLAG_ERROR : 0u) |
                        (ar.visible_hit ? FastTokenEvent::FLAG_VISIBLE_HIT : 0u);
        done_fe.finish_code       = finish_reason_cstr_to_code(finish_reason);
        done_fe.prompt_tokens     = (uint32_t)ar.effective_tokens.size();
        done_fe.cached_tokens     = ar.cached_tokens;
        done_fe.completion_tokens = ar.generated_count;
        done_fe.reasoning_tokens  = std::min(ar.think_tokens_emitted, ar.generated_count);
        ar.handle->completion_tokens = ar.generated_count;
        ar.handle->reasoning_tokens  = done_fe.reasoning_tokens;
        push_fast_event(ar.handle, done_fe, finish_reason,
                        is_err ? "Inference execution or KV allocation failed" : nullptr,
                        deferred_wake);

        /* If steered decode tokens were written past the prompt boundary, isolate the post-turn
         * live slot & checkpoint key so unsteered follow-ups never inherit steered decode states! */
        if (keep_warm_idle && ar.spec.steering.is_enabled() &&
            sl.pos > ar.effective_tokens.size()) {
            SteeringParams tmp_st = ar.spec.steering;
            tmp_st.decode_only = false;
            sl.live_steer_key = tmp_st.prefill_cache_key();
        }

        sl.req.reset();
        sl.last_active_ts = mono_sec();
        if (!backend->steering_vectors().empty()) {
            backend->set_slot_steering(sl.slot_id, -1, 0.0f, 0.0f, false, false);
        }
        if (caps.has_vocab_mask && sl.slot_id < slot_has_active_mask.size() && slot_has_active_mask[sl.slot_id]) {
            backend->set_slot_vocab_mask(sl.slot_id, nullptr, 0u);
            slot_has_active_mask[sl.slot_id] = 0u;
        }
        if (keep_warm_idle && sl.pos > 0u) {
            sl.state = SlotState::IDLE;
            /* Archive completed turn checkpoint when paged KV prefix cache is active */
            if (paged_kv && cfg.max_prefix_checkpoints > 0u && sl.pos >= page_tokens) {
                if (defer_checkpoint) {
                    deferred_ckpt_slots.push_back(sl.slot_id);
                } else {
                    save_prefix_checkpoint(sl, sl.live_rendered, sl.live_visible, sl.last_prompt_ckpt_id);
                }
            }
        } else {
            clear_slot(sl);
        }
        if (!defer_checkpoint) {
            maybe_reclaim_uma_and_trim(-1, /*check_idle_trim=*/true);
        }
    }

    void plan_slot_prefill_chunk(const Slot& sl, uint32_t max_chunk,
                                 uint32_t& out_chunk, uint32_t& out_ckpt_type, uint32_t& out_ckpt_idx) const
    {
        const ActiveRequest& ar = *sl.req;
        const uint32_t total_len = (uint32_t)ar.effective_tokens.size();
        const uint32_t remaining = (total_len > ar.prefill_offset) ? (total_len - ar.prefill_offset) : 0u;
        uint32_t chunk = std::min(remaining, max_chunk);
        uint32_t save_ckpt_type = 0u; /* 0 = none, 1 = turn anchor, 2 = periodic stride, 3 = pre-tail prompt end */
        uint32_t ckpt_idx_hit   = 0u;

        if (paged_kv && cfg.max_prefix_checkpoints > 0u && !ar.visible_hit &&
            !ar.spec.return_prompt_logprobs && chunk > 0u) {
            /* 1. Turn-boundary anchor (<|im_start|>user / assistant) */
            if (ar.next_ckpt_idx < ar.spec.turn_checkpoints.size()) {
                const uint32_t anchor = ar.spec.turn_checkpoints[ar.next_ckpt_idx];
                if (anchor > ar.prefill_offset && anchor < total_len && anchor <= ar.prefill_offset + chunk) {
                    chunk = anchor - ar.prefill_offset;
                    save_ckpt_type = 1u;
                    ckpt_idx_hit = ar.next_ckpt_idx;
                }
            }
            /* 2. Periodic long-prompt checkpoint (never scheduled mid-image) */
            if (save_ckpt_type == 0u && ar.next_periodic_pos > ar.prefill_offset) {
                const uint32_t ppos = ar.images.empty()
                    ? ar.next_periodic_pos
                    : snap_pos_past_image(ar.images, ar.next_periodic_pos);
                if (ppos > ar.prefill_offset && ppos < total_len && ppos <= ar.prefill_offset + chunk) {
                    chunk = ppos - ar.prefill_offset;
                    save_ckpt_type = 2u;
                }
            }
            /* 3. Prompt-end replay checkpoint (raw completions & single-/multi-turn chat, never mid-image):
             *   - Long raw completions (>= 1024 tokens): exact N-1 checkpoint with NO +48u cliff after
             *     periodic/chunk boundaries (fires whenever pre_tail > ar.prefill_offset, e.g.
             *     8,225 -> 8,224) so immediate replay re-prefills 1 token instead of 33..48 tokens.
             *   - Short raw completions (128..1023 tokens, turn_checkpoints & rendered_bytes both empty):
             *     16-aligned pre-tail keeping both sides >= 48 tokens on the Tensor-Core prefill path
             *     (preserves FP8 sparse / BF16 GDN / disk-store parity).
             *   - Single-turn & multi-turn chat prompts (non-empty turn_checkpoints OR rendered_bytes,
             *     N >= ckpt_nminus1_chat_min_tokens() = 192, SPARKLES_CKPT_NMINUS1_CHAT=1):
             *     exact N-1 checkpoint so short(256) 1-message and multi-turn chat warm replay
             *     re-prefill 1 token instead of 256 while tiny chat prompts (< 192t) stay unsplit. */
            if (save_ckpt_type == 0u) {
                const bool is_raw = ar.spec.turn_checkpoints.empty() && ar.spec.rendered_bytes.empty();
                if (is_raw && total_len >= 128u) {
                    const bool exact_nminus1 = (total_len >= 1024u);
                    uint32_t pre_tail = exact_nminus1
                        ? (total_len - 1u)
                        : (((total_len - 48u) / page_tokens) * page_tokens);
                    if (!ar.images.empty()) {
                        pre_tail = snap_pos_past_image(ar.images, pre_tail);
                    }
                    const uint32_t min_delta = exact_nminus1 ? 1u : 48u;
                    if (pre_tail >= ar.prefill_offset + min_delta && pre_tail < total_len &&
                        pre_tail <= ar.prefill_offset + chunk && pre_tail >= page_tokens) {
                        chunk = pre_tail - ar.prefill_offset;
                        save_ckpt_type = 3u;
                    }
                } else if (!is_raw && ckpt_nminus1_chat_enabled() &&
                           total_len >= ckpt_nminus1_chat_min_tokens()) {
                    uint32_t pre_tail = total_len - 1u;
                    if (!ar.images.empty()) {
                        pre_tail = snap_pos_past_image(ar.images, pre_tail);
                    }
                    if (pre_tail > ar.prefill_offset && pre_tail < total_len &&
                        pre_tail <= ar.prefill_offset + chunk && pre_tail >= page_tokens) {
                        chunk = pre_tail - ar.prefill_offset;
                        save_ckpt_type = 3u;
                    }
                }
            }
        }

        out_chunk     = chunk;
        out_ckpt_type = save_ckpt_type;
        out_ckpt_idx  = ckpt_idx_hit;
    }

    void complete_slot_prefill_chunk(Slot& sl, uint32_t chunk, uint32_t save_ckpt_type,
                                     uint32_t ckpt_idx_hit, bool is_last, int32_t first_tok, double now,
                                     float first_tok_lp = 0.0f, bool has_first_tok_lp = false)
    {
        ActiveRequest& ar = *sl.req;
        const uint32_t total_len = (uint32_t)ar.effective_tokens.size();

        /* Advance slot tracking (including any multimodal image spans overlapping this chunk) */
        if (!ar.images.empty()) {
            const uint32_t chunk_start = ar.prefill_offset;
            const uint32_t chunk_end   = chunk_start + chunk;
            for (const auto& img : ar.images) {
                const uint32_t s = img.meta.tok_offset;
                const uint32_t e = s + img.meta.tok_len;
                if (s < chunk_end && e > chunk_start) {
                    bool already = false;
                    for (const auto& ex : sl.live_images) {
                        if (image_span_meta_equal(ex, img.meta)) {
                            already = true;
                            break;
                        }
                    }
                    if (!already) {
                        sl.live_images.push_back(img.meta);
                    }
                }
            }
        }
        sl.live_tokens.insert(sl.live_tokens.end(),
                              ar.effective_tokens.begin() + (ptrdiff_t)ar.prefill_offset,
                              ar.effective_tokens.begin() + (ptrdiff_t)(ar.prefill_offset + chunk));
        sl.pos += chunk;
        ar.prefill_offset += chunk;
        sl.last_active_ts = now;

        {
            std::lock_guard<std::mutex> lk(stats_mu);
            stats.total_prefill_tokens += chunk;
        }

        /* Save Hybrid Prefix Checkpoint if we landed on a turn anchor or periodic boundary */
        if (save_ckpt_type == 1u) {
            std::string rb, vb;
            if (ckpt_idx_hit < ar.spec.turn_byte_offsets.size() &&
                ar.spec.turn_byte_offsets[ckpt_idx_hit] <= ar.spec.rendered_bytes.size()) {
                rb = ar.spec.rendered_bytes.substr(0, ar.spec.turn_byte_offsets[ckpt_idx_hit]);
            }
            if (ckpt_idx_hit < ar.spec.turn_vis_offsets.size() &&
                ar.spec.turn_vis_offsets[ckpt_idx_hit] <= ar.spec.visible_bytes.size()) {
                vb = ar.spec.visible_bytes.substr(0, ar.spec.turn_vis_offsets[ckpt_idx_hit]);
            }
            sl.last_prompt_ckpt_id = save_prefix_checkpoint(
                sl, rb, vb, 0ull, false, true /* promote shared turn anchor on concurrent dedup */);
            ar.next_ckpt_idx = ckpt_idx_hit + 1u;
        } else if (save_ckpt_type == 2u) {
            save_prefix_checkpoint(sl, "", "", 0ull, true /* is_periodic -> 2Q probation tier */);
        } else if (save_ckpt_type == 3u) {
            if (!ar.spec.turn_checkpoints.empty()) {
                /* Chat prompt-end N-1 replay checkpoint: place in 2Q Tier-0 Probation until an
                 * immediate replay hits it (promoting to Tier-2 Protected-Hot), and pin the
                 * prompt's earlier turn anchor via exclude_ckpt_id so saving N-1 NEVER evicts
                 * shared multi-turn system prefixes. Pin the new N-1 ID on the slot so post-decode
                 * finish_slot_request archiving does not cannibalize it before replay arrives. */
                const uint64_t saved_id = save_prefix_checkpoint(
                    sl, "", "", sl.last_prompt_ckpt_id, true /* is_periodic -> 2Q probation tier */);
                if (saved_id != 0ull) sl.last_prompt_ckpt_id = saved_id;
            } else {
                /* Pre-tail prompt-end checkpoint for raw/token-ID completions: pin its ID on the slot
                 * so post-decode finish_slot_request archiving never cannibalizes a long (>8K)
                 * prompt-end checkpoint before an immediate replay arrives. */
                sl.last_prompt_ckpt_id = save_prefix_checkpoint(
                    sl, "", "", 0ull, false /* prompt-end checkpoint */);
            }
        }

        /* Always advance next_periodic_pos past sl.pos so periodic checkpointing never stalls
         * after a large image straddling a checkpoint stride or a turn-anchor checkpoint. */
        if (cfg.periodic_checkpoint_stride > 0u && ar.next_periodic_pos > 0u) {
            while (ar.next_periodic_pos <= sl.pos) {
                if (ar.next_periodic_pos > std::numeric_limits<uint32_t>::max() - cfg.periodic_checkpoint_stride) {
                    ar.next_periodic_pos = 0u;
                    break;
                }
                ar.next_periodic_pos += cfg.periodic_checkpoint_stride;
            }
        }

        if (!is_last) return;
        ar.sampling.presence_reset = false;

        /* Prefill finished! Observe full prompt in per-slot SuffixIndex when suffix-spec active */
        if (caps.has_suffix_spec) {
            backend->suffix_reset_slot(sl.slot_id);
            backend->suffix_observe_slot(sl.slot_id, 0, sl.live_tokens.data(), (uint32_t)sl.live_tokens.size());
        }

        if (ar.spec.max_tokens == 0u) {
            finish_slot_request(sl, "length", true);
            return;
        }

        /* Emit first generated token (note: first_tok has NOT been fed back into model yet!) */
        ar.generated_count = 1u;
        if (!ar.has_first_token) {
            ar.has_first_token = true;
            ar.first_token_ts  = now;
        }
        const int32_t orig_first_tok = first_tok;
        const int32_t tok = finalize_emitted_token(ar, first_tok, true);
        ar.generated_tokens.push_back(tok);
        ar.cur_token = tok;

        const bool is_eos = !ar.spec.ignore_eos && caps.is_eos_token(tok);

        if (!is_eos) {
            TokenEvent ev{};
            ev.token_id           = tok;
            ev.is_token           = true;
            ev.prompt_tokens      = total_len;
            ev.cached_tokens      = ar.cached_tokens;
            ev.completion_tokens  = 1u;
            ev.reasoning_tokens   = std::min(ar.think_tokens_emitted, ar.generated_count);
            ev.visible_prefix_hit = ar.visible_hit;
            ev.token_logprob      = first_tok_lp;
            ev.has_logprob        = has_first_tok_lp && (tok == orig_first_tok);
            push_event(ar.handle, std::move(ev));
        }

        if (is_eos) {
            finish_slot_request(sl, "stop", true);
        } else if (ar.generated_count >= ar.spec.max_tokens || sl.pos >= max_ctx) {
            finish_slot_request(sl, "length", true);
        } else {
            sl.state = SlotState::DECODING;
            apply_slot_steering(sl);
            if (caps.has_suffix_spec) {
                backend->suffix_observe_slot(sl.slot_id, (int)sl.pos, &tok, 1u);
            }
        }
    }

    /* Adaptive Two-Tier Prefill Quantum (Solo TC Chunk vs Concurrent Prefill Chunk):
     * - solo (active_decodes == 0): full-throughput TC prefill chunk (solo_prefill_quantum, e.g. 8192)
     * - mixed with substantial backlog (>= 1024 rem): bounded concurrent_prefill_quantum (default 4096,
     *   overridable via --concurrent-prefill-quantum, SPARKLES_CONCURRENT_PREFILL_QUANTUM, or explicit
     *   --mixed-prefill-quantum) so throughput-oriented concurrent workloads avoid wall-time regression
     *   while latency-sensitive deployments can tune down (e.g. 1024) to bound active-decoder ITL p99.
     * - mixed with tiny suffix (< 1024 rem): low-latency mixed_prefill_quantum (default 256)
     *   piggybacked directly with active decoders. */
    uint32_t compute_prefill_budget(uint32_t active_decodes, uint64_t total_prefill_rem) const {
        const uint32_t mixed_q      = std::max(cfg.mixed_prefill_quantum, 16u);
        const uint32_t concurrent_q = std::max(concurrent_prefill_q, 16u);
        const uint32_t solo_q       = std::max(cfg.solo_prefill_quantum, mixed_q);
        uint32_t raw_budget = solo_q;
        if (active_decodes > 0u) {
            if (total_prefill_rem >= 1024ull) {
                raw_budget = std::min(solo_q, std::max(mixed_q, concurrent_q));
            } else {
                raw_budget = std::min(solo_q, mixed_q);
            }
        }
        const uint32_t engine_cap = caps.prefill_chunk_cap;
        return (engine_cap > 0u) ? std::min(raw_budget, engine_cap) : raw_budget;
    }

    /* Check whether active DECODING slots can execute a lossless speculative decode step
     * (Fast Path A slot0 spec, Fast Path A1.5 batched block/suffix spec, or Fast Path A2 batched MTP). */
    bool can_run_decoupled_spec_decode(uint32_t n_decoding) const {
        if (n_decoding == 0u || !caps.has_speculation) return false;
        if (n_decoding == 1u) {
            if (slots[0].state == SlotState::DECODING && slots[0].req &&
                !slots[0].req->handle->cancelled.load(std::memory_order_acquire)) {
                const Slot& sl = slots[0];
                const ActiveRequest& ar = *sl.req;
                const bool can_spec = !ar.constrained_session && (sl.mtp_valid || sl.df_valid || caps.has_suffix_spec);
                if (can_spec && ar.generated_count < ar.spec.max_tokens && sl.pos + 1u < max_ctx &&
                    thinking_tokens_remaining(ar) >= 2u) {
                    return true;
                }
            }
            if (caps.has_batch_block_spec && caps.batch_block_spec_cap >= 1u) {
                for (uint32_t s = 0u; s < max_batch; ++s) {
                    const Slot& sl = slots[s];
                    if (sl.state != SlotState::DECODING || !sl.req ||
                        sl.req->handle->cancelled.load(std::memory_order_acquire)) {
                        continue;
                    }
                    const ActiveRequest& ar = *sl.req;
                    if (!ar.constrained_session && sl.pos + 2u <= max_ctx &&
                        ar.generated_count + 2u <= ar.spec.max_tokens &&
                        thinking_tokens_remaining(ar) >= 2u) {
                        const bool df_ok = caps.has_block_spec && sl.df_valid &&
                                           backend->block_spec_slot_valid(sl.slot_id);
                        const bool sf_ok = !df_ok && caps.has_suffix_spec &&
                                           (!caps.has_batch_mtp || backend->suffix_batch_has_match(1u, &sl.slot_id));
                        if (df_ok || sf_ok) return true;
                    }
                }
            }
            return false;
        }
        if (caps.has_batch_block_spec && n_decoding <= caps.batch_block_spec_cap) {
            bool all_ok = true;
            bool all_df = caps.has_block_spec;
            bool any_multi = false;
            const uint32_t batch_think_guard = std::max<uint32_t>(
                BatchSpecResult::MAX_EMIT_PER_SLOT, caps.max_block_spec_emit);
            uint32_t sids[32]{};
            uint32_t n_sids = 0u;
            for (uint32_t s = 0u; s < max_batch; ++s) {
                const Slot& sl = slots[s];
                if (sl.state != SlotState::DECODING || !sl.req ||
                    sl.req->handle->cancelled.load(std::memory_order_acquire)) {
                    continue;
                }
                const ActiveRequest& ar = *sl.req;
                if (n_sids < 32u) sids[n_sids++] = sl.slot_id;
                if (ar.constrained_session || sl.pos + 2u > max_ctx ||
                    ar.generated_count >= ar.spec.max_tokens ||
                    thinking_tokens_remaining(ar) < batch_think_guard) {
                    all_ok = false;
                    break;
                }
                if (ar.spec.max_tokens - ar.generated_count >= 2u) any_multi = true;
                if (all_df && (!sl.df_valid || !backend->block_spec_slot_valid(sl.slot_id))) {
                    all_df = false;
                }
            }
            const bool sf_only = !all_df && caps.has_suffix_spec && n_sids > 0u &&
                                 (!caps.has_batch_mtp || backend->suffix_batch_has_match(n_sids, sids));
            if (all_ok && any_multi && n_sids > 0u && (all_df || sf_only)) return true;
        }
        if (caps.has_batch_mtp && n_decoding <= caps.batch_mtp_cap) {
            const uint32_t max_kd = std::max<uint32_t>(1u, caps.batch_mtp_depth);
            const bool use_adaptive = caps.mtp_adaptive && (max_kd > 1u);
            bool all_mtp = true;
            uint32_t live_cnt = 0u;
            for (uint32_t s = 0u; s < max_batch; ++s) {
                const Slot& sl = slots[s];
                if (sl.state != SlotState::DECODING || !sl.req ||
                    sl.req->handle->cancelled.load(std::memory_order_acquire)) {
                    continue;
                }
                ++live_cnt;
                const ActiveRequest& ar = *sl.req;
                const uint32_t headroom = (sl.pos + 1u < max_ctx) ? (max_ctx - sl.pos - 1u) : 0u;
                if (ar.constrained_session || !sl.mtp_valid || sl.pos == 0u || headroom == 0u ||
                    (!use_adaptive && headroom < max_kd) ||
                    ar.generated_count >= ar.spec.max_tokens ||
                    thinking_tokens_remaining(ar) < max_kd + 1u ||
                    backend->mtp_slot_pos(sl.slot_id) != sl.pos - 1u) {
                    all_mtp = false;
                    break;
                }
            }
            if (all_mtp && live_cnt >= 2u) return true;
        }
        return false;
    }

    /* Run ONE chunked prefill slice for slot sl (with adaptive solo vs backlog-aware mixed quantum) */
    bool run_prefill_slice(Slot& sl, uint32_t active_decodes) {
        if (!sl.req || sl.state != SlotState::PREFILLING) return false;
        ActiveRequest& ar = *sl.req;

        if (ar.handle->cancelled.load(std::memory_order_acquire)) {
            finish_slot_request(sl, "cancelled", false);
            return true;
        }

        const uint32_t total_len = (uint32_t)ar.effective_tokens.size();
        const uint32_t remaining = total_len - ar.prefill_offset;
        if (remaining == 0u) {
            finish_slot_request(sl, "error", false);
            return true;
        }

        const uint32_t quantum = compute_prefill_budget(active_decodes, (uint64_t)remaining);
        uint32_t chunk = 0u, save_ckpt_type = 0u, ckpt_idx_hit = 0u;
        plan_slot_prefill_chunk(sl, quantum, chunk, save_ckpt_type, ckpt_idx_hit);

        const bool is_last = (ar.prefill_offset + chunk == total_len);
        const bool compute_first = is_last && (ar.spec.max_tokens > 0u);

        if (!ensure_slot_pages(sl, sl.pos + chunk)) {
            finish_slot_request(sl, "error", false);
            return true;
        }

        const bool init_spec = !ar.constrained_session && (sl.mtp_valid || sl.df_valid);
        if (!init_spec) {
            sl.mtp_valid = false;
            sl.df_valid  = false;
        }
        int32_t first_tok = 0;
        float   first_tok_lp = 0.0f;
        bool    has_first_tok_lp = false;
        SamplingParams sp_step = ar.sampling;
        if (compute_first) ar.sampling.counter += 1ull;
        apply_slot_steering(sl);
        apply_slot_vocab_mask(sl, compute_first);
        /* Prompt prefill & /v1/completions prompt logprobs MUST always stay Top-8 (in_think=false). */
        backend->set_decode_think_phase(false, -1);

        const bool use_logprob_prefill =
            ar.spec.return_prompt_logprobs ||
            (is_last && compute_first && ar.spec.return_gen_logprobs);

        bool ok = false;
        if (use_logprob_prefill) {
            if (!caps.has_prompt_logprobs) {
                finish_slot_request(sl, "error", false);
                return true;
            }
            std::vector<int32_t> target_next(chunk, -1);
            std::vector<float>   chunk_lps(chunk, std::numeric_limits<float>::quiet_NaN());
            if (ar.spec.return_prompt_logprobs) {
                for (uint32_t i = 0u; i < chunk; ++i) {
                    const uint32_t next_idx = ar.prefill_offset + i + 1u;
                    if (next_idx < total_len) {
                        target_next[i] = ar.effective_tokens[next_idx];
                    }
                }
            }
            has_first_tok_lp = compute_first && ar.spec.return_gen_logprobs;
            ok = backend->prefill_chunk_logprobs(
                sl.slot_id,
                ar.effective_tokens.data() + ar.prefill_offset,
                chunk,
                target_next.data(),
                chunk_lps.data(),
                compute_first,
                &sp_step,
                compute_first ? &first_tok : nullptr,
                has_first_tok_lp ? &first_tok_lp : nullptr);
            if (ok && ar.spec.return_prompt_logprobs) {
                for (uint32_t i = 0u; i < chunk; ++i) {
                    const uint32_t next_idx = ar.prefill_offset + i + 1u;
                    if (next_idx < total_len && next_idx < ar.handle->prompt_logprobs.size()) {
                        ar.handle->prompt_logprobs[next_idx] = chunk_lps[i];
                    }
                }
            }
        } else {
            const uint32_t suffix_poff = ar.prefill_offset - ar.cached_tokens;
            ok = !ar.suffix_prefill_images.empty()
                ? backend->prefill_chunk_multimodal(
                      sl.slot_id,
                      ar.effective_tokens.data() + ar.prefill_offset,
                      chunk,
                      ar.suffix_prefill_images.data(),
                      (uint32_t)ar.suffix_prefill_images.size(),
                      suffix_poff,
                      compute_first, &sp_step,
                      compute_first ? &first_tok : nullptr,
                      init_spec)
                : backend->prefill_chunk(
                      sl.slot_id,
                      ar.effective_tokens.data() + ar.prefill_offset,
                      chunk, compute_first, &sp_step,
                      compute_first ? &first_tok : nullptr,
                      init_spec);
        }

        if (!ok) {
            backend->sync_stream();
            finish_slot_request(sl, "error", false);
            return true;
        }

        complete_slot_prefill_chunk(sl, chunk, save_ckpt_type, ckpt_idx_hit, is_last, first_tok, mono_sec(),
                                    first_tok_lp, has_first_tok_lp);
        return true;
    }

    /* Order prefill candidates for ragged & mixed prefill+decode waves:
     *   1. Starved slots first (prefill_skip_waves >= srpt_max_skip_waves), ordered by
     *      (skip_waves DESC, rem ASC, arrival id ASC) — strict weak ordering, zero UB.
     *   2. Non-starved slots:
     *      - band == 0 (SPARKLES_SRPT_FIFO_BAND=0): strict SRPT (rem ASC, arrival id ASC).
     *      - band > 0 (band = min(srpt_fifo_band, budget)): iterative two-pass selection:
     *          Pass 1: find min_rem = min(rem_i) across unplaced non-starved candidates.
     *          Pass 2: among all unplaced candidates with rem_i < min_rem + band,
     *                  pick the earliest-arriving request (lowest ActiveRequest::id).
     *        Eliminates near-equal-length Staggered C4 straggler inversions (including across
     *        4096-token boundaries such as 4100 vs 3900) with zero bucket-boundary artifacts
     *        and zero non-transitive std::sort UB, while preserving immediate SRPT preemption
     *        whenever a genuinely shorter prompt arrives (rem_short + band <= rem_long). */
    void order_prefill_candidates(std::vector<uint32_t>& cand_slots, uint32_t budget) const {
        if (cand_slots.size() <= 1u) return;

        const uint32_t max_skip = cfg.srpt_max_skip_waves;
        const uint32_t band     = (srpt_fifo_band > 0u) ? std::min(srpt_fifo_band, budget) : 0u;

        std::vector<uint32_t> starved;
        std::vector<uint32_t> normal;
        starved.reserve(cand_slots.size());
        normal.reserve(cand_slots.size());

        for (uint32_t s : cand_slots) {
            const ActiveRequest& ar = *slots[s].req;
            if (max_skip > 0u && ar.prefill_skip_waves >= max_skip) {
                starved.push_back(s);
            } else {
                normal.push_back(s);
            }
        }

        if (starved.size() > 1u) {
            std::sort(starved.begin(), starved.end(), [&](uint32_t a, uint32_t b) {
                const ActiveRequest& ra = *slots[a].req;
                const ActiveRequest& rb = *slots[b].req;
                if (ra.prefill_skip_waves != rb.prefill_skip_waves) {
                    return ra.prefill_skip_waves > rb.prefill_skip_waves;
                }
                const uint32_t rem_a = (uint32_t)ra.effective_tokens.size() - ra.prefill_offset;
                const uint32_t rem_b = (uint32_t)rb.effective_tokens.size() - rb.prefill_offset;
                if (rem_a != rem_b) return rem_a < rem_b;
                return ra.id < rb.id;
            });
        }

        cand_slots.clear();
        cand_slots.insert(cand_slots.end(), starved.begin(), starved.end());

        if (normal.size() <= 1u) {
            cand_slots.insert(cand_slots.end(), normal.begin(), normal.end());
            return;
        }

        if (band == 0u) {
            std::sort(normal.begin(), normal.end(), [&](uint32_t a, uint32_t b) {
                const ActiveRequest& ra = *slots[a].req;
                const ActiveRequest& rb = *slots[b].req;
                const uint32_t rem_a = (uint32_t)ra.effective_tokens.size() - ra.prefill_offset;
                const uint32_t rem_b = (uint32_t)rb.effective_tokens.size() - rb.prefill_offset;
                if (rem_a != rem_b) return rem_a < rem_b;
                return ra.id < rb.id;
            });
            cand_slots.insert(cand_slots.end(), normal.begin(), normal.end());
            return;
        }

        const size_t M = normal.size();
        std::vector<uint32_t> n_rem(M, 0u);
        std::vector<uint64_t> n_id(M, 0ull);
        std::vector<uint8_t>  used(M, 0u);
        for (size_t i = 0u; i < M; ++i) {
            const ActiveRequest& ar = *slots[normal[i]].req;
            n_rem[i] = (uint32_t)ar.effective_tokens.size() - ar.prefill_offset;
            n_id[i]  = ar.id;
        }

        for (size_t picked = 0u; picked < M; ++picked) {
            uint32_t min_rem = std::numeric_limits<uint32_t>::max();
            for (size_t i = 0u; i < M; ++i) {
                if (!used[i] && n_rem[i] < min_rem) {
                    min_rem = n_rem[i];
                }
            }
            const uint64_t threshold = (uint64_t)min_rem + (uint64_t)band;
            size_t   best_i  = M;
            uint64_t best_id = std::numeric_limits<uint64_t>::max();
            for (size_t i = 0u; i < M; ++i) {
                if (used[i]) continue;
                if ((uint64_t)n_rem[i] < threshold) {
                    if (best_i == M || n_id[i] < best_id) {
                        best_i  = i;
                        best_id = n_id[i];
                    }
                }
            }
            used[best_i] = 1u;
            cand_slots.push_back(normal[best_i]);
        }
    }

    /* SRPT (Shortest-Remaining-Prefill-First) Ragged Multi-Request Chunked Prefill Wave (Exp 9-B3):
     * Prioritizes shortest remaining prefills (e.g. Turn-2 tool continuations and nearest-to-completion
     * long sessions) with bounded anti-starvation aging (srpt_max_skip_waves), while still packing
     * multiple slots into one ragged super-batch up to budget so GPU utilization stays at 100%! */
    bool run_prefill_ragged_wave(uint32_t active_decodes) {
        std::vector<uint32_t> cand_slots;
        cand_slots.reserve(max_batch);
        for (uint32_t s = 0u; s < max_batch; ++s) {
            Slot& sl = slots[s];
            if (sl.state != SlotState::PREFILLING) continue;
            if (!sl.req || sl.req->handle->cancelled.load(std::memory_order_acquire)) {
                finish_slot_request(sl, "cancelled", false);
                continue;
            }
            const uint32_t total_len = (uint32_t)sl.req->effective_tokens.size();
            if (sl.req->prefill_offset >= total_len) {
                finish_slot_request(sl, "error", false);
                continue;
            }
            cand_slots.push_back(s);
        }
        if (cand_slots.empty()) return false;
        if (cand_slots.size() == 1u) {
            slots[cand_slots[0]].req->prefill_skip_waves = 0u;
            rr_prefill_cursor = (cand_slots[0] + 1u) % max_batch;
            return run_prefill_slice(slots[cand_slots[0]], active_decodes);
        }

        uint64_t total_prefill_rem = 0ull;
        for (uint32_t s : cand_slots) {
            const ActiveRequest& ar = *slots[s].req;
            total_prefill_rem += (uint64_t)((uint32_t)ar.effective_tokens.size() - ar.prefill_offset);
        }
        const uint32_t budget = compute_prefill_budget(active_decodes, total_prefill_rem);
        const uint32_t max_wave_seqs = std::max(1u, (budget >= 64u) ? (budget / 32u) : (budget / 16u));

        /* Order candidates: starved slots first, then two-pass SRPT with equal-length FIFO band. */
        const uint32_t max_skip = cfg.srpt_max_skip_waves;
        order_prefill_candidates(cand_slots, budget);

        const size_t K = cand_slots.size();
        std::vector<uint32_t> rem(K, 0u);
        std::vector<bool>     is_starved(K, false);
        for (size_t i = 0u; i < K; ++i) {
            const ActiveRequest& ar = *slots[cand_slots[i]].req;
            rem[i] = (uint32_t)ar.effective_tokens.size() - ar.prefill_offset;
            is_starved[i] = (max_skip > 0u) && (ar.prefill_skip_waves >= max_skip);
        }

        /* Greedy SRPT + anti-starvation token budget allocation across sorted candidates */
        std::vector<uint32_t> alloc(K, 0u);
        uint32_t rem_budget = budget;
        uint32_t active_in_wave = 0u;
        const uint32_t raw_starve_cap = std::max<uint32_t>(16u, budget / 4u);
        const uint32_t starve_cap = (raw_starve_cap >= 32u) ? (raw_starve_cap & ~31u) : raw_starve_cap;

        /* Pass 1: Assign bounded progress slice to starved slots (leaving room for short turns in same wave),
         * then pack non-starved slots greedily in strict SRPT order up to budget & max_wave_seqs.
         * Account for checkpoint boundary snaps upfront via plan_slot_prefill_chunk(): only redistribute
         * unused snap budget to later slots when the snapped slice underfills <50% of the wave budget so
         * an already TC-saturated leader (>= budget/2) is never HoL-delayed by speculative chunks of later
         * long streams (which hurt Staggered C4 intermediate TTFT by +104..184 ms with zero wall gain). */
        std::vector<bool> hit_ckpt(K, false);
        for (size_t i = 0u; i < K && rem_budget > 0u && active_in_wave < max_wave_seqs; ++i) {
            const uint32_t cap_i = is_starved[i] ? std::min(rem[i], starve_cap) : rem[i];
            uint32_t take = std::min(cap_i, rem_budget);
            if (take < rem[i] && (active_in_wave > 0u || take >= 32u)) {
                take &= ~31u;
            }
            if (take > 0u) {
                uint32_t planned = 0u, ckpt_t = 0u, ckpt_idx = 0u;
                plan_slot_prefill_chunk(slots[cand_slots[i]], take, planned, ckpt_t, ckpt_idx);
                if (planned > 0u) {
                    alloc[i]    = planned;
                    hit_ckpt[i] = (ckpt_t != 0u);
                    const uint32_t charge = (ckpt_t != 0u && planned >= (budget >> 1)) ? take : planned;
                    rem_budget -= charge;
                    ++active_in_wave;
                }
            }
        }
        /* Pass 2: If leftover budget remains (e.g. all short turns fit), top up starved slots that
         * did not snap to a checkpoint boundary so 100% of GPU prefill budget is utilized. */
        if (rem_budget > 0u) {
            for (size_t i = 0u; i < K && rem_budget > 0u; ++i) {
                if (alloc[i] == 0u || hit_ckpt[i]) continue;
                const uint32_t avail = rem[i] - alloc[i];
                if (avail == 0u) continue;
                uint32_t extra = std::min(avail, rem_budget);
                if (alloc[i] + extra < rem[i]) {
                    extra &= ~31u;
                }
                if (extra > 0u) {
                    uint32_t planned = 0u, ckpt_t = 0u, ckpt_idx = 0u;
                    plan_slot_prefill_chunk(slots[cand_slots[i]], alloc[i] + extra, planned, ckpt_t, ckpt_idx);
                    if (planned > alloc[i]) {
                        rem_budget -= (planned - alloc[i]);
                        alloc[i]    = planned;
                        if (ckpt_t != 0u) hit_ckpt[i] = true;
                    }
                }
            }
        }

        struct WaveEntry {
            uint32_t slot_idx  = 0u;
            uint32_t chunk     = 0u;
            uint32_t ckpt_type = 0u;
            uint32_t ckpt_idx  = 0u;
            bool     is_last   = false;
            bool     comp_tok  = false;
        };
        std::vector<WaveEntry> wave;
        wave.reserve(active_in_wave);

        /* Phase 1: Snap checkpoint boundaries, update SRPT aging counters & reserve KV pages */
        for (size_t i = 0u; i < K; ++i) {
            Slot& sl = slots[cand_slots[i]];
            ActiveRequest& ar = *sl.req;
            if (alloc[i] == 0u) {
                ar.prefill_skip_waves += 1u;
                continue;
            }
            WaveEntry we{};
            we.slot_idx = cand_slots[i];
            plan_slot_prefill_chunk(sl, alloc[i], we.chunk, we.ckpt_type, we.ckpt_idx);
            if (we.chunk == 0u) {
                ar.prefill_skip_waves += 1u;
                continue;
            }
            if (!reserve_slot_pages(sl, sl.pos + we.chunk)) {
                finish_slot_request(sl, "error", false);
                continue;
            }
            ar.prefill_skip_waves = 0u;
            const uint32_t total_len = (uint32_t)ar.effective_tokens.size();
            we.is_last  = (ar.prefill_offset + we.chunk == total_len);
            we.comp_tok = we.is_last && (ar.spec.max_tokens > 0u);
            wave.push_back(we);
        }
        if (wave.empty()) return true;
        rr_prefill_cursor = (wave.back().slot_idx + 1u) % max_batch;

        /* Phase 2: Upload dirty page tables, build ragged items & execute single super-batch */
        for (const WaveEntry& we : wave) {
            if (!upload_slot_pages(slots[we.slot_idx])) {
                backend->sync_stream();
                for (const WaveEntry& wf : wave) {
                    finish_slot_request(slots[wf.slot_idx], "error", false);
                }
                return true;
            }
        }

        const uint32_t W = (uint32_t)wave.size();
        std::vector<RaggedChunkItem> items(W);
        std::vector<int32_t> first_toks(W, 0);
        for (uint32_t i = 0u; i < W; ++i) {
            const WaveEntry& we = wave[i];
            Slot& sl = slots[we.slot_idx];
            ActiveRequest& ar = *sl.req;
            const bool init_spec = !ar.constrained_session && (sl.mtp_valid || sl.df_valid);
            if (!init_spec) {
                sl.mtp_valid = false;
                sl.df_valid  = false;
            }
            items[i].sess               = sl.slot_id;
            items[i].tokens             = ar.effective_tokens.data() + ar.prefill_offset;
            items[i].tok_len            = we.chunk;
            items[i].compute_next_token = we.comp_tok;
            items[i].sampling           = ar.sampling;
            items[i].init_spec          = init_spec;
            items[i].images             = ar.suffix_prefill_images.empty() ? nullptr : ar.suffix_prefill_images.data();
            items[i].num_images         = (uint32_t)ar.suffix_prefill_images.size();
            items[i].prompt_tok_offset  = ar.suffix_prefill_images.empty() ? 0u : (ar.prefill_offset - ar.cached_tokens);
            if (we.comp_tok) ar.sampling.counter += 1ull;
            apply_slot_steering(sl);
            apply_slot_vocab_mask(sl, we.comp_tok);
        }

        backend->set_decode_think_phase(false, -1);
        if (!backend->prefill_ragged_chunks(W, items.data(), first_toks.data())) {
            backend->sync_stream();
            for (const WaveEntry& we : wave) {
                finish_slot_request(slots[we.slot_idx], "error", false);
            }
            return true;
        }

        const double now = mono_sec();
        for (uint32_t i = 0u; i < W; ++i) {
            const WaveEntry& we = wave[i];
            complete_slot_prefill_chunk(slots[we.slot_idx], we.chunk, we.ckpt_type, we.ckpt_idx,
                                        we.is_last, first_toks[i], now);
        }
        return true;
    }

    /* Sarathi-style Mixed Prefill + Decode Piggybacking Wave (Sprint 15 Track 15B):
     * Packs BOTH PREFILLING slot chunks (length L_i >= 1) AND active DECODING slot single-token
     * rows (length 1) into ONE backend->prefill_ragged_chunks() super-batch so all dense/MoE/LM-head
     * weights stream from LPDDR5X ONCE per tick instead of twice! Preserves exact greedy/stochastic
     * sampling, per-slot steering (decode_only isolation), SuffixIndex observation, and MTP/DFlash2 sync. */
    bool run_mixed_prefill_decode_wave(bool any_waiting) {
        std::vector<uint32_t> prefill_cands;
        std::vector<uint32_t> decode_cands;
        prefill_cands.reserve(max_batch);
        decode_cands.reserve(max_batch);

        for (uint32_t s = 0u; s < max_batch; ++s) {
            Slot& sl = slots[s];
            if (sl.state == SlotState::PREFILLING) {
                if (!sl.req || sl.req->handle->cancelled.load(std::memory_order_acquire)) {
                    finish_slot_request(sl, "cancelled", false);
                    continue;
                }
                const uint32_t total_len = (uint32_t)sl.req->effective_tokens.size();
                if (sl.req->prefill_offset >= total_len) {
                    finish_slot_request(sl, "error", false);
                    continue;
                }
                prefill_cands.push_back(s);
            } else if (sl.state == SlotState::DECODING) {
                if (!sl.req || sl.req->handle->cancelled.load(std::memory_order_acquire)) {
                    finish_slot_request(sl, "cancelled", false);
                    continue;
                }
                decode_cands.push_back(s);
            }
        }

        if (prefill_cands.empty() && decode_cands.empty()) return true;
        if (prefill_cands.empty()) return run_decode_step(false, any_waiting);
        if (decode_cands.empty())  return run_prefill_ragged_wave(0u);

        const uint32_t B_dec = (uint32_t)decode_cands.size();
        /* Guard extreme small-cap configs (T_cap <= B_dec): fall back cleanly to separate passes. */
        if (caps.prefill_chunk_cap > 0u && caps.prefill_chunk_cap <= B_dec) {
            bool did = run_decode_step(true, any_waiting);
            admit_waiting_requests();
            did = run_prefill_ragged_wave(B_dec) || did;
            return did;
        }

        uint64_t total_prefill_rem = 0ull;
        for (uint32_t s : prefill_cands) {
            const ActiveRequest& ar = *slots[s].req;
            total_prefill_rem += (uint64_t)((uint32_t)ar.effective_tokens.size() - ar.prefill_offset);
        }
        /* Sarathi-style total wave token budget (T_prefill + B_dec <= total_budget):
         * Uses full TC prefill chunks (up to 4096, capped by engine prefill_chunk_cap) while
         * total_prefill_rem >= 1024 and reserves tiny mixed quanta only when < 1024. */
        uint32_t total_budget = compute_prefill_budget(B_dec, total_prefill_rem);
        if (caps.prefill_chunk_cap > 0u) {
            total_budget = std::min(total_budget, caps.prefill_chunk_cap);
        }
        uint32_t budget = (total_budget > B_dec) ? (total_budget - B_dec) : 0u;
        if (budget == 0u) {
            bool did = run_decode_step(true, any_waiting);
            admit_waiting_requests();
            did = run_prefill_ragged_wave(B_dec) || did;
            return did;
        }

        const uint32_t max_wave_seqs = std::max(1u, (budget >= 64u) ? (budget / 32u) : (budget / 16u));

        /* Order prefill candidates: starved slots first, then two-pass SRPT with equal-length FIFO band. */
        const uint32_t max_skip = cfg.srpt_max_skip_waves;
        order_prefill_candidates(prefill_cands, budget);

        const size_t K = prefill_cands.size();
        std::vector<uint32_t> rem(K, 0u);
        std::vector<bool>     is_starved(K, false);
        for (size_t i = 0u; i < K; ++i) {
            const ActiveRequest& ar = *slots[prefill_cands[i]].req;
            rem[i] = (uint32_t)ar.effective_tokens.size() - ar.prefill_offset;
            is_starved[i] = (max_skip > 0u) && (ar.prefill_skip_waves >= max_skip);
        }

        std::vector<uint32_t> alloc(K, 0u);
        std::vector<bool>     hit_ckpt(K, false);
        uint32_t rem_budget = budget;
        uint32_t active_in_wave = 0u;
        const uint32_t raw_starve_cap = std::max<uint32_t>(16u, budget / 4u);
        const uint32_t starve_cap = (raw_starve_cap >= 32u) ? (raw_starve_cap & ~31u) : raw_starve_cap;

        for (size_t i = 0u; i < K && rem_budget > 0u && active_in_wave < max_wave_seqs; ++i) {
            const uint32_t cap_i = is_starved[i] ? std::min(rem[i], starve_cap) : rem[i];
            uint32_t take = std::min(cap_i, rem_budget);
            if (take < rem[i] && (active_in_wave > 0u || take >= 32u)) {
                take &= ~31u;
            }
            if (take > 0u) {
                uint32_t planned = 0u, ckpt_t = 0u, ckpt_idx = 0u;
                plan_slot_prefill_chunk(slots[prefill_cands[i]], take, planned, ckpt_t, ckpt_idx);
                if (planned > 0u) {
                    alloc[i]    = planned;
                    hit_ckpt[i] = (ckpt_t != 0u);
                    const uint32_t charge = (ckpt_t != 0u && planned >= (budget >> 1)) ? take : planned;
                    rem_budget -= charge;
                    ++active_in_wave;
                }
            }
        }
        if (rem_budget > 0u) {
            for (size_t i = 0u; i < K && rem_budget > 0u; ++i) {
                if (alloc[i] == 0u || hit_ckpt[i]) continue;
                const uint32_t avail = rem[i] - alloc[i];
                if (avail == 0u) continue;
                uint32_t extra = std::min(avail, rem_budget);
                if (alloc[i] + extra < rem[i]) {
                    extra &= ~31u;
                }
                if (extra > 0u) {
                    uint32_t planned = 0u, ckpt_t = 0u, ckpt_idx = 0u;
                    plan_slot_prefill_chunk(slots[prefill_cands[i]], alloc[i] + extra, planned, ckpt_t, ckpt_idx);
                    if (planned > alloc[i]) {
                        rem_budget -= (planned - alloc[i]);
                        alloc[i]    = planned;
                        if (ckpt_t != 0u) hit_ckpt[i] = true;
                    }
                }
            }
        }

        struct WaveEntry {
            uint32_t slot_idx  = 0u;
            uint32_t chunk     = 0u;
            uint32_t ckpt_type = 0u;
            uint32_t ckpt_idx  = 0u;
            bool     is_last   = false;
            bool     comp_tok  = false;
        };
        std::vector<WaveEntry> pref_wave;
        pref_wave.reserve(active_in_wave);

        /* Phase 1a: Plan prefill chunks, update SRPT aging, and reserve KV pages */
        for (size_t i = 0u; i < K; ++i) {
            Slot& sl = slots[prefill_cands[i]];
            ActiveRequest& ar = *sl.req;
            if (alloc[i] == 0u) {
                ar.prefill_skip_waves += 1u;
                continue;
            }
            WaveEntry we{};
            we.slot_idx = prefill_cands[i];
            plan_slot_prefill_chunk(sl, alloc[i], we.chunk, we.ckpt_type, we.ckpt_idx);
            if (we.chunk == 0u) {
                ar.prefill_skip_waves += 1u;
                continue;
            }
            if (!reserve_slot_pages(sl, sl.pos + we.chunk)) {
                finish_slot_request(sl, "error", false);
                continue;
            }
            ar.prefill_skip_waves = 0u;
            const uint32_t total_len = (uint32_t)ar.effective_tokens.size();
            we.is_last  = (ar.prefill_offset + we.chunk == total_len);
            we.comp_tok = we.is_last && (ar.spec.max_tokens > 0u);
            pref_wave.push_back(we);
        }

        /* Phase 1b: Reserve KV pages for piggybacked decode slots (failing only slots that cannot fit) */
        std::vector<uint32_t> dec_wave;
        dec_wave.reserve(decode_cands.size());
        for (uint32_t s : decode_cands) {
            Slot& sl = slots[s];
            if (!reserve_slot_pages(sl, sl.pos + 1u)) {
                finish_slot_request(sl, "error", false);
                continue;
            }
            dec_wave.push_back(s);
        }

        if (pref_wave.empty() && dec_wave.empty()) return true;
        if (pref_wave.empty()) return run_decode_step(false, any_waiting);
        rr_prefill_cursor = (pref_wave.back().slot_idx + 1u) % max_batch;

        /* Phase 2: Upload dirty page tables for both prefill and decode slots */
        for (const WaveEntry& we : pref_wave) {
            if (!upload_slot_pages(slots[we.slot_idx])) {
                backend->sync_stream();
                for (const WaveEntry& wf : pref_wave) finish_slot_request(slots[wf.slot_idx], "error", false);
                for (uint32_t ds : dec_wave)          finish_slot_request(slots[ds], "error", false);
                return true;
            }
        }
        for (uint32_t ds : dec_wave) {
            if (!upload_slot_pages(slots[ds])) {
                backend->sync_stream();
                for (const WaveEntry& wf : pref_wave) finish_slot_request(slots[wf.slot_idx], "error", false);
                for (uint32_t ds2 : dec_wave)         finish_slot_request(slots[ds2], "error", false);
                return true;
            }
        }

        const uint32_t W_pref = (uint32_t)pref_wave.size();
        const uint32_t W_dec  = (uint32_t)dec_wave.size();
        const uint32_t W_tot  = W_pref + W_dec;

        std::vector<RaggedChunkItem> items(W_tot);
        std::vector<int32_t> dec_in_toks(W_dec, 0);
        std::vector<int32_t> out_toks(W_tot, 0);

        for (uint32_t i = 0u; i < W_pref; ++i) {
            const WaveEntry& we = pref_wave[i];
            Slot& sl = slots[we.slot_idx];
            ActiveRequest& ar = *sl.req;
            const bool init_spec = !ar.constrained_session && (sl.mtp_valid || sl.df_valid);
            if (!init_spec) {
                sl.mtp_valid = false;
                sl.df_valid  = false;
            }
            items[i].sess               = sl.slot_id;
            items[i].tokens             = ar.effective_tokens.data() + ar.prefill_offset;
            items[i].tok_len            = we.chunk;
            items[i].compute_next_token = we.comp_tok;
            items[i].sampling           = ar.sampling;
            items[i].init_spec          = init_spec;
            items[i].images             = ar.suffix_prefill_images.empty() ? nullptr : ar.suffix_prefill_images.data();
            items[i].num_images         = (uint32_t)ar.suffix_prefill_images.size();
            items[i].prompt_tok_offset  = ar.suffix_prefill_images.empty() ? 0u : (ar.prefill_offset - ar.cached_tokens);
            if (we.comp_tok) ar.sampling.counter += 1ull;
            apply_slot_steering(sl);
            apply_slot_vocab_mask(sl, we.comp_tok);
        }

        for (uint32_t j = 0u; j < W_dec; ++j) {
            Slot& sl = slots[dec_wave[j]];
            ActiveRequest& ar = *sl.req;
            dec_in_toks[j] = ar.cur_token;
            const bool init_spec = !ar.constrained_session && (sl.mtp_valid || sl.df_valid);
            if (!init_spec) {
                sl.mtp_valid = false;
                sl.df_valid  = false;
            }
            RaggedChunkItem& it = items[W_pref + j];
            it.sess               = sl.slot_id;
            it.tokens             = &dec_in_toks[j];
            it.tok_len            = 1u;
            it.compute_next_token = true;
            it.sampling           = ar.sampling;
            it.init_spec          = init_spec;
            ar.sampling.counter  += 1ull;
            apply_slot_steering(sl);
            apply_slot_vocab_mask(sl, true);
        }

        backend->set_decode_think_phase(false, -1);
        if (!backend->prefill_ragged_chunks(W_tot, items.data(), out_toks.data())) {
            backend->sync_stream();
            for (const WaveEntry& we : pref_wave) finish_slot_request(slots[we.slot_idx], "error", false);
            for (uint32_t ds : dec_wave)          finish_slot_request(slots[ds], "error", false);
            return true;
        }

        const double now = mono_sec();

        /* Phase 3a: Complete prefill chunks (may save prefix checkpoints or transition to DECODING) */
        for (uint32_t i = 0u; i < W_pref; ++i) {
            const WaveEntry& we = pref_wave[i];
            complete_slot_prefill_chunk(slots[we.slot_idx], we.chunk, we.ckpt_type, we.ckpt_idx,
                                        we.is_last, out_toks[i], now);
        }

        /* Phase 3b: Complete piggybacked decode slots (exact parity with Fast Path B) */
        if (W_dec > 0u) {
            {
                std::lock_guard<std::mutex> lk(stats_mu);
                stats.total_decode_tokens           += W_dec;
                stats.mixed_piggyback_waves         += 1u;
                stats.mixed_piggyback_decode_tokens += W_dec;
            }

            EventWakeup* batch_wake = nullptr;
            for (uint32_t j = 0u; j < W_dec; ++j) {
                Slot& sl = slots[dec_wave[j]];
                ActiveRequest& ar = *sl.req;
                sl.live_tokens.push_back(dec_in_toks[j]);
                sl.pos = backend->session_pos(sl.slot_id);
                if (sl.mtp_valid) {
                    sl.mtp_valid = caps.has_mtp && (sl.slot_id == 0u || caps.has_batch_mtp) &&
                                   (sl.pos > 0u) && (backend->mtp_slot_pos(sl.slot_id) == sl.pos - 1u);
                }
                if (sl.df_valid) {
                    sl.df_valid = caps.has_block_spec && backend->block_spec_slot_valid(sl.slot_id);
                }
                sl.last_active_ts = now;

                const int32_t nt = finalize_emitted_token(ar, out_toks[W_pref + j], true);
                ar.generated_count += 1u;
                ar.generated_tokens.push_back(nt);
                ar.cur_token = nt;

                const bool is_eos = !ar.spec.ignore_eos && caps.is_eos_token(nt);
                if (!is_eos) {
                    if (caps.has_suffix_spec) {
                        backend->suffix_observe_slot(sl.slot_id, (int)sl.pos, &nt, 1u);
                    }
                    FastTokenEvent fe{};
                    fe.token_id          = nt;
                    fe.flags             = FastTokenEvent::FLAG_IS_TOKEN |
                                           (ar.visible_hit ? FastTokenEvent::FLAG_VISIBLE_HIT : 0u);
                    fe.prompt_tokens     = (uint32_t)ar.effective_tokens.size();
                    fe.cached_tokens     = ar.cached_tokens;
                    fe.completion_tokens = ar.generated_count;
                    fe.reasoning_tokens  = std::min(ar.think_tokens_emitted, ar.generated_count);
                    push_fast_event(ar.handle, fe, nullptr, nullptr, &batch_wake);
                }

                if (is_eos) {
                    finish_slot_request(sl, "stop", true, true, &batch_wake);
                } else if (ar.generated_count >= ar.spec.max_tokens || sl.pos >= max_ctx) {
                    finish_slot_request(sl, "length", true, true, &batch_wake);
                }
            }
            if (batch_wake) batch_wake->signal();
            flush_deferred_checkpoints();
        }
        return true;
    }

    /* Run ONE decode step across all active DECODING slots */
    bool run_decode_step(bool any_prefilling, bool any_waiting, bool allow_slot0_spec = false) {
        auto& active_slots = scratch_active_slots;
        active_slots.clear();
        if (active_slots.capacity() < max_batch) active_slots.reserve(max_batch);

        for (uint32_t s = 0u; s < max_batch; ++s) {
            Slot& sl = slots[s];
            if (sl.state != SlotState::DECODING) continue;
            if (!sl.req || sl.req->handle->cancelled.load(std::memory_order_acquire)) {
                finish_slot_request(sl, "cancelled", false);
                continue;
            }
            active_slots.push_back(s);
        }
        if (active_slots.empty()) return false;

        const uint32_t B = (uint32_t)active_slots.size();

        /* Isolated logprob decode path: any slot requesting per-token generation logprobs runs
         * single-slot decode_slot_logprob (never speculatively drafted or batched). */
        int32_t lp_decode_slot = -1;
        for (uint32_t s : active_slots) {
            if (slots[s].req && slots[s].req->spec.return_gen_logprobs) {
                lp_decode_slot = (int32_t)s;
                break;
            }
        }
        if (lp_decode_slot >= 0) {
            Slot& sl = slots[(size_t)lp_decode_slot];
            ActiveRequest& ar = *sl.req;
            if (!caps.has_prompt_logprobs || !ensure_slot_pages(sl, sl.pos + 1u)) {
                finish_slot_request(sl, "error", false);
                return true;
            }
            const int32_t in_tok = ar.cur_token;
            SamplingParams sp_step = ar.sampling;
            ar.sampling.counter += 1ull;
            sl.mtp_valid = false;
            sl.df_valid  = false;
            apply_slot_steering(sl);
            apply_slot_vocab_mask(sl, true);
            /* Logprob evaluation stays strictly Top-8 (0.0000 Fidelity impact). */
            backend->set_decode_think_phase(false, -1);

            int32_t nt = 0;
            float   lp = 0.0f;
            if (!backend->decode_slot_logprob(sl.slot_id, in_tok, &sp_step, &nt, &lp)) {
                backend->sync_stream();
                finish_slot_request(sl, "error", false);
                return true;
            }
            const double now = mono_sec();
            {
                std::lock_guard<std::mutex> lk(stats_mu);
                stats.total_decode_tokens += 1u;
            }
            sl.live_tokens.push_back(in_tok);
            sl.pos = backend->session_pos(sl.slot_id);
            sl.last_active_ts = now;

            const int32_t orig_nt = nt;
            nt = finalize_emitted_token(ar, nt, true);
            ar.generated_count += 1u;
            ar.generated_tokens.push_back(nt);
            ar.cur_token = nt;

            const bool is_eos = !ar.spec.ignore_eos && caps.is_eos_token(nt);
            if (!is_eos) {
                TokenEvent ev{};
                ev.token_id           = nt;
                ev.is_token           = true;
                ev.prompt_tokens      = (uint32_t)ar.effective_tokens.size();
                ev.cached_tokens      = ar.cached_tokens;
                ev.completion_tokens  = ar.generated_count;
                ev.reasoning_tokens   = std::min(ar.think_tokens_emitted, ar.generated_count);
                ev.visible_prefix_hit = ar.visible_hit;
                ev.token_logprob      = lp;
                ev.has_logprob        = (nt == orig_nt);
                push_event(ar.handle, std::move(ev));
            }
            if (is_eos) {
                finish_slot_request(sl, "stop", true);
            } else if (ar.generated_count >= ar.spec.max_tokens || sl.pos >= max_ctx) {
                finish_slot_request(sl, "length", true);
            }
            return true;
        }

        /* Fast Path A: Single-user lossless speculative decode on slot 0 (MTP / block spec / SuffixIndex).
         * Supports BOTH greedy (T <= 0) AND exact stochastic rejection sampling (T > 0)! */
        if (B == 1u && active_slots[0] == 0u &&
            ((!any_prefilling && !any_waiting) || allow_slot0_spec) &&
            caps.has_speculation) {
            Slot& sl = slots[0];
            ActiveRequest& ar = *sl.req;
            const bool can_spec = !ar.constrained_session && (sl.mtp_valid || sl.df_valid || caps.has_suffix_spec);
            const uint32_t think_rem = thinking_tokens_remaining(ar);
            if (can_spec && ar.generated_count < ar.spec.max_tokens && sl.pos + 1u < max_ctx &&
                think_rem >= 2u) {
                const uint32_t rem_emit = std::min(ar.spec.max_tokens - ar.generated_count, think_rem);
                /* Ensure lookahead KV pages for up to max_block_spec_emit / 3-step chained DFlash2 / suffix burst (<=24) tokens */
                const uint32_t lookahead = std::min(max_ctx, sl.pos + std::max(24u, caps.max_block_spec_emit));
                if (ensure_slot_pages(sl, lookahead)) {
                    const uint32_t pos_before = sl.pos;
                    std::vector<int32_t> emitted;
                    uint64_t step_drafted = 0ull, step_accepted = 0ull;
                    const uint32_t s0 = 0u;
                    const bool used_block_spec  = (sl.df_valid && caps.has_block_spec);
                    const bool used_suffix_spec = (!used_block_spec && caps.has_suffix_spec &&
                                                   backend->suffix_batch_has_match(1u, &s0));
                    const bool ran_df           = used_block_spec || used_suffix_spec;
                    const bool used_solo_mtp    = (!ran_df && sl.mtp_valid && caps.has_mtp);
                    apply_slot_steering(sl);
                    const bool trunc_at_think_close = backend->needs_think_phase_truncation();
                    const bool step_in_think = ar.in_think;
                    const int32_t spec_stop_tok =
                        (trunc_at_think_close && step_in_think && cfg.think_close_id >= 0)
                            ? cfg.think_close_id
                            : -1;
                    backend->set_decode_think_phase(step_in_think, spec_stop_tok);
                    if (!backend->spec_step_slot0_ex(
                            ar.cur_token, rem_emit, sl.mtp_valid, sl.df_valid, emitted,
                            &step_drafted, &step_accepted, &ar.sampling, ar.spec.ignore_eos)) {
                        backend->sync_stream();
                        finish_slot_request(sl, "error", false);
                        return true;
                    }
                    /* If this step ran in <think> phase on a backend that switches compute/routing
                     * across </think> and the backend emitted past </think>, transactionally rewind
                     * & truncate inclusively at </think> so the next cycle runs with 100% KV parity. */
                    if (trunc_at_think_close && step_in_think && emitted.size() > 1u) {
                        const uint32_t trunc_len = find_think_close_trunc_len(
                            ar, emitted.data(), (uint32_t)emitted.size());
                        if (trunc_len < emitted.size() &&
                            backend->rewind_slot_to_pos(0u, pos_before + trunc_len)) {
                            const uint64_t dropped = (uint64_t)(emitted.size() - trunc_len);
                            emitted.resize(trunc_len);
                            step_accepted = (step_accepted > dropped) ? (step_accepted - dropped) : 0ull;
                        }
                    }
                    const uint32_t new_pos = backend->session_pos(0u);
                    if (ran_df) {
                        sl.mtp_valid = sl.mtp_valid && caps.has_batch_mtp &&
                                       (new_pos > 0u) && (backend->mtp_slot_pos(0u) == new_pos - 1u);
                    }
                    const uint32_t consumed = (new_pos > pos_before) ? (new_pos - pos_before) : 0u;
                    /* Record exact consumed input tokens [cur_token, emitted[0..consumed-2]] into live_tokens */
                    if (consumed >= 1u) {
                        sl.live_tokens.push_back(ar.cur_token);
                        for (uint32_t i = 0u; i + 1u < consumed && i < emitted.size(); ++i) {
                            sl.live_tokens.push_back(emitted[i]);
                        }
                    }
                    sl.pos = new_pos;
                    sl.last_active_ts = mono_sec();

                    {
                        std::lock_guard<std::mutex> lk(stats_mu);
                        stats.total_decode_tokens += emitted.size();
                        if (used_block_spec) {
                            stats.spec_dflash2_steps += 1u;
                        } else if (step_drafted > 0ull) {
                            if (used_suffix_spec) {
                                stats.spec_suffix_steps += 1u;
                            } else if (used_solo_mtp) {
                                stats.spec_solo_mtp_steps += 1u;
                            }
                        }
                        stats.spec_drafted_tokens  += step_drafted;
                        stats.spec_accepted_tokens += step_accepted;
                    }

                    EventWakeup* batch_wake = nullptr;
                    for (size_t i = 0; i < emitted.size(); ++i) {
                        const bool is_last_emitted = (i + 1 == emitted.size());
                        const int32_t tok = finalize_emitted_token(ar, emitted[i], is_last_emitted);
                        ar.sampling.counter += 1ull;
                        ar.generated_count += 1u;
                        ar.generated_tokens.push_back(tok);
                        ar.cur_token = tok;
                        const bool is_eos = !ar.spec.ignore_eos && caps.is_eos_token(tok);
                        if (!is_eos) {
                            FastTokenEvent fe{};
                            fe.token_id          = tok;
                            fe.flags             = FastTokenEvent::FLAG_IS_TOKEN |
                                                   (ar.visible_hit ? FastTokenEvent::FLAG_VISIBLE_HIT : 0u);
                            fe.prompt_tokens     = (uint32_t)ar.effective_tokens.size();
                            fe.cached_tokens     = ar.cached_tokens;
                            fe.completion_tokens = ar.generated_count;
                            fe.reasoning_tokens  = std::min(ar.think_tokens_emitted, ar.generated_count);
                            push_fast_event(ar.handle, fe, nullptr, nullptr, &batch_wake);
                        }
                        if (is_eos) {
                            /* Keep warm only if EOS was the last emitted token of the verified block. */
                            const bool exact_eos_end = (i + 1 == emitted.size());
                            finish_slot_request(sl, "stop", exact_eos_end, true, &batch_wake);
                            if (batch_wake) batch_wake->signal();
                            flush_deferred_checkpoints();
                            return true;
                        }
                        if (ar.generated_count >= ar.spec.max_tokens) {
                            const bool exact_end = (i + 1 == emitted.size());
                            finish_slot_request(sl, "length", exact_end, true, &batch_wake);
                            if (batch_wake) batch_wake->signal();
                            flush_deferred_checkpoints();
                            return true;
                        }
                    }
                    /* Check context limit ONLY AFTER emitting all verified outputs from this block! */
                    if (sl.pos >= max_ctx) {
                        finish_slot_request(sl, "length", true, true, &batch_wake);
                    }
                    if (batch_wake) batch_wake->signal();
                    flush_deferred_checkpoints();
                    return true;
                }
            }
        }

        /* Fast Path A1.5: Lossless Batched Block Speculation (+ per-slot SuffixIndex) across arbitrary
         * active slot_ids[0..B-1] (Exp 7-A3 + Exp 9-B1 + Exp 10-A1). Supports B in [1..batch_block_spec_cap]
         * (including arbitrary non-zero slot B=1 drain from B=8->4->1!) and pure greedy, pure stochastic,
         * AND mixed greedy (T=0) + stochastic (T>0) waves via exact GPU rejection sampling! */
        if (caps.has_batch_block_spec && B >= 1u && B <= caps.batch_block_spec_cap) {
            bool all_slots_ok   = true;
            bool all_df_ok      = caps.has_block_spec;
            bool any_multi_emit = false;
            const uint32_t min_think_rem_req = (B == 1u)
                ? 2u
                : std::max<uint32_t>(BatchSpecResult::MAX_EMIT_PER_SLOT, caps.max_block_spec_emit);
            for (uint32_t i = 0u; i < B; ++i) {
                const Slot& sl = slots[active_slots[i]];
                const ActiveRequest& ar = *sl.req;
                const uint32_t think_rem = thinking_tokens_remaining(ar);
                if (ar.constrained_session || sl.pos + 2u > max_ctx ||
                    ar.generated_count >= ar.spec.max_tokens ||
                    think_rem < min_think_rem_req) {
                    all_slots_ok = false;
                    break;
                }
                if (std::min(ar.spec.max_tokens - ar.generated_count, think_rem) >= 2u) {
                    any_multi_emit = true;
                }
                if (all_df_ok && (!sl.df_valid || !backend->block_spec_slot_valid(sl.slot_id))) {
                    all_df_ok = false;
                }
            }
            const bool use_batch_sf_only =
                !all_df_ok && caps.has_suffix_spec &&
                (!caps.has_batch_mtp || backend->suffix_batch_has_match(B, active_slots.data()));
            if (all_slots_ok && any_multi_emit && (all_df_ok || use_batch_sf_only)) {
                bool pages_ok = true;
                for (uint32_t i = 0u; i < B; ++i) {
                    const uint32_t lookahead = std::min(max_ctx, slots[active_slots[i]].pos + BatchSpecResult::MAX_EMIT_PER_SLOT);
                    if (!reserve_slot_pages(slots[active_slots[i]], lookahead)) {
                        pages_ok = false;
                        break;
                    }
                }
                if (pages_ok) {
                    for (uint32_t i = 0u; i < B; ++i) {
                        if (!upload_slot_pages(slots[active_slots[i]])) {
                            backend->sync_stream();
                            for (uint32_t j = 0u; j < B; ++j) {
                                finish_slot_request(slots[active_slots[j]], "error", false);
                            }
                            return true;
                        }
                    }

                    auto& slot_ids        = scratch_slot_ids;
                    auto& in_toks         = scratch_in_toks;
                    auto& max_emits       = scratch_max_emits;
                    auto& sp_arr          = scratch_sp_arr;
                    auto& out_toks_8x     = scratch_out_toks_8x;
                    auto& out_cnt         = scratch_out_cnt;
                    auto& ignore_eos_mask = scratch_ignore_eos;
                    slot_ids.resize(B);
                    in_toks.resize(B);
                    max_emits.resize(B);
                    sp_arr.resize(B);
                    ignore_eos_mask.resize(B);
                    out_toks_8x.assign((size_t)B * BatchSpecResult::MAX_EMIT_PER_SLOT, 0);
                    out_cnt.assign(B, 0u);
                    bool all_in_think = true;
                    for (uint32_t i = 0u; i < B; ++i) {
                        Slot& sl = slots[active_slots[i]];
                        ActiveRequest& ar = *sl.req;
                        slot_ids[i]        = sl.slot_id;
                        in_toks[i]         = ar.cur_token;
                        max_emits[i]       = std::min(ar.spec.max_tokens - ar.generated_count,
                                                      thinking_tokens_remaining(ar));
                        sp_arr[i]          = ar.sampling;
                        ignore_eos_mask[i] = ar.spec.ignore_eos ? 1u : 0u;
                        if (!ar.in_think) all_in_think = false;
                        apply_slot_steering(sl);
                    }
                    const bool trunc_at_think_close = backend->needs_think_phase_truncation();
                    const int32_t spec_stop_tok =
                        (trunc_at_think_close && all_in_think && cfg.think_close_id >= 0)
                            ? cfg.think_close_id
                            : -1;
                    backend->set_decode_think_phase(all_in_think, spec_stop_tok);

                    BatchSpecResult sres{};
                    sres.out_tokens_stride8 = out_toks_8x.data();
                    sres.out_counts         = out_cnt.data();
                    if (!backend->spec_step_batch_ex(
                            BatchSpecMode::BLOCK_SPEC, B, slot_ids.data(), in_toks.data(),
                            max_emits.data(), all_df_ok, sres, sp_arr.data(), ignore_eos_mask.data())) {
                        backend->sync_stream();
                        for (uint32_t i = 0u; i < B; ++i) {
                            finish_slot_request(slots[active_slots[i]], "error", false);
                        }
                        return true;
                    }

                    if (trunc_at_think_close && all_in_think && cfg.think_close_id >= 0) {
                        for (uint32_t i = 0u; i < B; ++i) {
                            Slot& sl = slots[active_slots[i]];
                            ActiveRequest& ar = *sl.req;
                            if (out_cnt[i] > 1u) {
                                const int32_t* row_toks = &out_toks_8x[(size_t)i * BatchSpecResult::MAX_EMIT_PER_SLOT];
                                const uint32_t trunc_len = find_think_close_trunc_len(ar, row_toks, out_cnt[i]);
                                if (trunc_len < out_cnt[i] &&
                                    backend->rewind_slot_to_pos(sl.slot_id, sl.pos + trunc_len)) {
                                    const uint64_t dropped = (uint64_t)(out_cnt[i] - trunc_len);
                                    out_cnt[i] = trunc_len;
                                    sres.accepted = (sres.accepted > dropped) ? (sres.accepted - dropped) : 0ull;
                                }
                            }
                        }
                    }

                    const double now = mono_sec();
                    uint64_t total_emitted = 0ull;
                    for (uint32_t i = 0u; i < B; ++i) total_emitted += out_cnt[i];
                    {
                        std::lock_guard<std::mutex> lk(stats_mu);
                        stats.total_decode_tokens += total_emitted;
                        if (sres.ran_block_verify) {
                            if (all_df_ok) {
                                stats.spec_dflash2_steps += 1u;
                            } else {
                                stats.spec_suffix_steps  += 1u;
                            }
                            stats.spec_drafted_tokens   += sres.drafted;
                            stats.spec_accepted_tokens  += sres.accepted;
                        }
                    }

                    EventWakeup* batch_wake = nullptr;
                    for (uint32_t i = 0u; i < B; ++i) {
                        Slot& sl = slots[active_slots[i]];
                        ActiveRequest& ar = *sl.req;
                        const uint32_t cnt = out_cnt[i];
                        if (cnt >= 1u) {
                            sl.live_tokens.push_back(in_toks[i]);
                            for (uint32_t k = 0u; k + 1u < cnt; ++k) {
                                sl.live_tokens.push_back(out_toks_8x[(size_t)i * BatchSpecResult::MAX_EMIT_PER_SLOT + k]);
                            }
                        }
                        sl.pos = backend->session_pos(sl.slot_id);
                        if (sres.ran_block_verify) {
                            sl.mtp_valid = sl.mtp_valid && caps.has_batch_mtp &&
                                           (sl.pos > 0u) && (backend->mtp_slot_pos(sl.slot_id) == sl.pos - 1u);
                        } else {
                            if (!caps.has_batch_mtp) sl.mtp_valid = false;
                            else if (sl.mtp_valid) sl.mtp_valid = (sl.pos > 0u) && (backend->mtp_slot_pos(sl.slot_id) == sl.pos - 1u);
                            if (sl.df_valid && caps.has_block_spec) {
                                sl.df_valid = backend->block_spec_slot_valid(sl.slot_id);
                            }
                        }
                        sl.last_active_ts = now;

                        bool finished_req = false;
                        for (uint32_t k = 0u; k < cnt; ++k) {
                            const bool is_last_emitted = (k + 1u == cnt);
                            const int32_t tok = finalize_emitted_token(
                                ar, out_toks_8x[(size_t)i * BatchSpecResult::MAX_EMIT_PER_SLOT + k], is_last_emitted);
                            ar.sampling.counter += 1ull;
                            ar.generated_count += 1u;
                            ar.generated_tokens.push_back(tok);
                            ar.cur_token = tok;
                            const bool is_eos = !ar.spec.ignore_eos && caps.is_eos_token(tok);
                            if (!is_eos) {
                                FastTokenEvent fe{};
                                fe.token_id          = tok;
                                fe.flags             = FastTokenEvent::FLAG_IS_TOKEN |
                                                       (ar.visible_hit ? FastTokenEvent::FLAG_VISIBLE_HIT : 0u);
                                fe.prompt_tokens     = (uint32_t)ar.effective_tokens.size();
                                fe.cached_tokens     = ar.cached_tokens;
                                fe.completion_tokens = ar.generated_count;
                                fe.reasoning_tokens  = std::min(ar.think_tokens_emitted, ar.generated_count);
                                push_fast_event(ar.handle, fe, nullptr, nullptr, &batch_wake);
                            }
                            if (is_eos) {
                                const bool exact_eos_end = (k + 1u == cnt);
                                finish_slot_request(sl, "stop", exact_eos_end, true, &batch_wake);
                                finished_req = true;
                                break;
                            }
                            if (ar.generated_count >= ar.spec.max_tokens) {
                                const bool exact_end = (k + 1u == cnt);
                                finish_slot_request(sl, "length", exact_end, true, &batch_wake);
                                finished_req = true;
                                break;
                            }
                        }
                        if (!finished_req && sl.pos >= max_ctx) {
                            finish_slot_request(sl, "length", true, true, &batch_wake);
                        }
                    }
                    if (batch_wake) batch_wake->signal();
                    flush_deferred_checkpoints();
                    return true;
                }
            }
        }

        /* Fast Path A2: Lossless Batched MTP-K (K = caps.batch_mtp_depth in 1..3, or online adaptive
         * kd in 1..min(batch_mtp_depth, min_ctx_headroom) when caps.mtp_adaptive) across arbitrary active
         * slot_ids[0..B-1]. Supports pure greedy, pure stochastic, AND mixed greedy (T=0) + stochastic (T>0)
         * waves with warm synchronized MTP state via exact GPU rejection sampling! */
        if (caps.has_batch_mtp && B >= 2u && B <= caps.batch_mtp_cap) {
            const uint32_t max_kd       = std::max<uint32_t>(1u, caps.batch_mtp_depth);
            const bool     use_adaptive = caps.mtp_adaptive && (max_kd > 1u);
            uint32_t       min_ctx_headroom = max_kd;
            bool           all_mtp_ok   = true;
            for (uint32_t i = 0u; i < B; ++i) {
                const Slot& sl = slots[active_slots[i]];
                const ActiveRequest& ar = *sl.req;
                const uint32_t headroom = (sl.pos + 1u < max_ctx) ? (max_ctx - sl.pos - 1u) : 0u;
                if (headroom < min_ctx_headroom) min_ctx_headroom = headroom;
                if (ar.constrained_session || !sl.mtp_valid || sl.pos == 0u || headroom == 0u ||
                    (!use_adaptive && headroom < max_kd) ||
                    ar.generated_count >= ar.spec.max_tokens ||
                    thinking_tokens_remaining(ar) < max_kd + 1u ||
                    backend->mtp_slot_pos(sl.slot_id) != sl.pos - 1u) {
                    all_mtp_ok = false;
                    break;
                }
            }
            if (all_mtp_ok) {
                uint64_t req_ids_stack[BatchMtpAdaptiveState::MAX_TRACKED_REQS];
                uint32_t n_req_ids = 0u;
                BatchMtpAdaptiveState::WaveInfo wi{};
                BatchMtpAdaptiveState::Decision dec{};
                uint32_t eff_kd = max_kd;
                if (use_adaptive) {
                    n_req_ids = std::min<uint32_t>(B, BatchMtpAdaptiveState::MAX_TRACKED_REQS);
                    for (uint32_t i = 0u; i < n_req_ids; ++i) {
                        req_ids_stack[i] = slots[active_slots[i]].req->id;
                    }
                    wi     = mtp_adaptive.inspect_wave(B, req_ids_stack, n_req_ids);
                    dec    = mtp_adaptive.choose_kd(B, max_kd, min_ctx_headroom, wi);
                    eff_kd = std::min(dec.eff_kd, min_ctx_headroom);
                }

                bool pages_ok = true;
                for (uint32_t i = 0u; i < B; ++i) {
                    if (!reserve_slot_pages(slots[active_slots[i]], slots[active_slots[i]].pos + eff_kd + 1u)) {
                        pages_ok = false;
                        break;
                    }
                }
                if (pages_ok) {
                    for (uint32_t i = 0u; i < B; ++i) {
                        if (!upload_slot_pages(slots[active_slots[i]])) {
                            backend->sync_stream();
                            for (uint32_t j = 0u; j < B; ++j) {
                                finish_slot_request(slots[active_slots[j]], "error", false);
                            }
                            return true;
                        }
                    }

                    auto& slot_ids        = scratch_slot_ids;
                    auto& in_toks         = scratch_in_toks;
                    auto& sp_arr          = scratch_sp_arr;
                    auto& out_toks_8x     = scratch_out_toks_8x;
                    auto& out_cnt         = scratch_out_cnt;
                    auto& ignore_eos_mask = scratch_ignore_eos;
                    slot_ids.resize(B);
                    in_toks.resize(B);
                    sp_arr.resize(B);
                    ignore_eos_mask.resize(B);
                    out_toks_8x.assign((size_t)B * BatchSpecResult::MAX_EMIT_PER_SLOT, 0);
                    out_cnt.assign(B, 0u);
                    bool all_in_think = true;
                    for (uint32_t i = 0u; i < B; ++i) {
                        Slot& sl = slots[active_slots[i]];
                        slot_ids[i]        = sl.slot_id;
                        in_toks[i]         = sl.req->cur_token;
                        sp_arr[i]          = sl.req->sampling;
                        ignore_eos_mask[i] = sl.req->spec.ignore_eos ? 1u : 0u;
                        if (!sl.req->in_think) all_in_think = false;
                        apply_slot_steering(sl);
                    }
                    const bool trunc_at_think_close = backend->needs_think_phase_truncation();
                    const int32_t spec_stop_tok =
                        (trunc_at_think_close && all_in_think && cfg.think_close_id >= 0)
                            ? cfg.think_close_id
                            : -1;
                    backend->set_decode_think_phase(all_in_think, spec_stop_tok);

                    BatchSpecResult sres{};
                    sres.out_tokens_stride8 = out_toks_8x.data();
                    sres.out_counts         = out_cnt.data();
                    sres.req_kd             = caps.mtp_adaptive ? eff_kd : 0u;
                    const double t_mtp0 = use_adaptive ? mono_sec() : 0.0;
                    if (!backend->spec_step_batch_ex(
                            BatchSpecMode::MTP1, B, slot_ids.data(), in_toks.data(),
                            nullptr, false, sres, sp_arr.data(), ignore_eos_mask.data())) {
                        backend->sync_stream();
                        for (uint32_t i = 0u; i < B; ++i) {
                            finish_slot_request(slots[active_slots[i]], "error", false);
                        }
                        return true;
                    }

                    if (trunc_at_think_close && all_in_think && cfg.think_close_id >= 0) {
                        for (uint32_t i = 0u; i < B; ++i) {
                            Slot& sl = slots[active_slots[i]];
                            ActiveRequest& ar = *sl.req;
                            if (out_cnt[i] > 1u) {
                                const int32_t* row_toks = &out_toks_8x[(size_t)i * BatchSpecResult::MAX_EMIT_PER_SLOT];
                                const uint32_t trunc_len = find_think_close_trunc_len(ar, row_toks, out_cnt[i]);
                                if (trunc_len < out_cnt[i] &&
                                    backend->rewind_slot_to_pos(sl.slot_id, sl.pos + trunc_len)) {
                                    const uint64_t dropped = (uint64_t)(out_cnt[i] - trunc_len);
                                    out_cnt[i] = trunc_len;
                                    sres.accepted = (sres.accepted > dropped) ? (sres.accepted - dropped) : 0ull;
                                }
                            }
                        }
                    }

                    const double now = mono_sec();
                    const uint32_t k_used = (sres.used_kd >= 1u) ? sres.used_kd : eff_kd;
                    if (use_adaptive) {
                        mtp_adaptive.observe(B, max_kd, min_ctx_headroom, k_used, out_cnt.data(),
                                             now - t_mtp0, req_ids_stack, n_req_ids, wi, dec);
                    }
                    uint64_t total_emitted = 0ull;
                    for (uint32_t i = 0u; i < B; ++i) total_emitted += out_cnt[i];
                    {
                        std::lock_guard<std::mutex> lk(stats_mu);
                        stats.total_decode_tokens  += total_emitted;
                        stats.spec_batch_mtp_steps += 1u;
                        if (k_used == 1u)      stats.spec_batch_mtp_k1_steps += 1ull;
                        else if (k_used == 2u) stats.spec_batch_mtp_k2_steps += 1ull;
                        else if (k_used >= 3u) stats.spec_batch_mtp_k3_steps += 1ull;
                        stats.spec_drafted_tokens  += sres.drafted;
                        stats.spec_accepted_tokens += sres.accepted;
                    }

                    EventWakeup* batch_wake = nullptr;
                    for (uint32_t i = 0u; i < B; ++i) {
                        Slot& sl = slots[active_slots[i]];
                        ActiveRequest& ar = *sl.req;
                        const uint32_t cnt = out_cnt[i];
                        const int32_t* row_toks = &out_toks_8x[(size_t)i * BatchSpecResult::MAX_EMIT_PER_SLOT];
                        /* Record exact consumed input tokens into sl.live_tokens:
                         * - Always in_toks[i] (evaluated at pos0)
                         * - Plus row_toks[0 .. cnt-2] when cnt >= 2 (evaluated at pos0+1..pos0+cnt-1 and accepted!) */
                        sl.live_tokens.push_back(in_toks[i]);
                        for (uint32_t k = 0u; k + 1u < cnt; ++k) {
                            sl.live_tokens.push_back(row_toks[k]);
                        }
                        sl.pos = backend->session_pos(sl.slot_id);
                        if (sl.df_valid && caps.has_block_spec) {
                            sl.df_valid = backend->block_spec_slot_valid(sl.slot_id);
                        }
                        sl.last_active_ts = now;

                        bool finished_req = false;
                        for (uint32_t k = 0u; k < cnt; ++k) {
                            const bool is_last_emitted = (k + 1u == cnt);
                            const int32_t tok = finalize_emitted_token(ar, row_toks[k], is_last_emitted);
                            ar.sampling.counter += 1ull;
                            ar.generated_count += 1u;
                            ar.generated_tokens.push_back(tok);
                            ar.cur_token = tok;
                            const bool is_eos = !ar.spec.ignore_eos && caps.is_eos_token(tok);
                            if (!is_eos) {
                                if (caps.has_suffix_spec) {
                                    backend->suffix_observe_slot(sl.slot_id, (int)(sl.pos - (cnt - 1u - k)), &tok, 1u);
                                }
                                FastTokenEvent fe{};
                                fe.token_id          = tok;
                                fe.flags             = FastTokenEvent::FLAG_IS_TOKEN |
                                                       (ar.visible_hit ? FastTokenEvent::FLAG_VISIBLE_HIT : 0u);
                                fe.prompt_tokens     = (uint32_t)ar.effective_tokens.size();
                                fe.cached_tokens     = ar.cached_tokens;
                                fe.completion_tokens = ar.generated_count;
                                fe.reasoning_tokens  = std::min(ar.think_tokens_emitted, ar.generated_count);
                                push_fast_event(ar.handle, fe, nullptr, nullptr, &batch_wake);
                            }
                            if (is_eos) {
                                const bool exact_eos_end = (k + 1u == cnt);
                                finish_slot_request(sl, "stop", exact_eos_end, true, &batch_wake);
                                finished_req = true;
                                break;
                            }
                            if (ar.generated_count >= ar.spec.max_tokens) {
                                const bool exact_end = (k + 1u == cnt);
                                finish_slot_request(sl, "length", exact_end, true, &batch_wake);
                                finished_req = true;
                                break;
                            }
                        }
                        if (!finished_req && sl.pos >= max_ctx) {
                            finish_slot_request(sl, "length", true, true, &batch_wake);
                        }
                    }
                    if (batch_wake) batch_wake->signal();
                    flush_deferred_checkpoints();
                    return true;
                }
            }
        }

        /* Fast Path B: Dynamic-Slot CUDA-Graph Batched Decode (B = 1..max_batch).
         * Two-phase commit:
         *   Phase 1: Reserve KV pages for all slots (failing ONLY slots that cannot fit,
         *            without mutating surviving requests' RNG counters or uploading page tables).
         *   Phase 2: Upload dirty page tables, commit RNG counters, and run batched decode. */
        auto& ready_slots = scratch_ready_slots;
        ready_slots.clear();
        if (ready_slots.capacity() < B) ready_slots.reserve(B);

        for (uint32_t i = 0u; i < B; ++i) {
            Slot& sl = slots[active_slots[i]];
            if (!reserve_slot_pages(sl, sl.pos + 1u)) {
                finish_slot_request(sl, "error", false);
                continue;
            }
            ready_slots.push_back(active_slots[i]);
        }
        if (ready_slots.empty()) return true;

        const uint32_t B_run = (uint32_t)ready_slots.size();
        auto& slot_ids = scratch_slot_ids;
        auto& in_toks  = scratch_in_toks;
        auto& sp_arr   = scratch_sp_arr;
        auto& out_toks = scratch_out_toks;
        slot_ids.resize(B_run);
        in_toks.resize(B_run);
        sp_arr.resize(B_run);
        out_toks.assign(B_run, 0);

        for (uint32_t i = 0u; i < B_run; ++i) {
            Slot& sl = slots[ready_slots[i]];
            if (!upload_slot_pages(sl)) {
                backend->sync_stream();
                for (uint32_t j = 0u; j < B_run; ++j) {
                    finish_slot_request(slots[ready_slots[j]], "error", false);
                }
                return true;
            }
        }

        bool all_in_think = true;
        for (uint32_t i = 0u; i < B_run; ++i) {
            Slot& sl = slots[ready_slots[i]];
            ActiveRequest& ar = *sl.req;
            slot_ids[i] = sl.slot_id;
            in_toks[i]  = ar.cur_token;
            sp_arr[i]   = ar.sampling;
            ar.sampling.counter += 1ull;
            /* When batched MTP is not active, Fast Path B does not maintain MTP KV caches.
             * When batched MTP IS active, decode_batch advances warm MTP caches in lockstep.
             * Similarly, when block-spec (DFlash2) IS active, decode_batch records per-slot taps! */
            if (!caps.has_batch_mtp) {
                sl.mtp_valid = false;
            }
            if (!caps.has_block_spec) {
                sl.df_valid = false;
            }
            if (!ar.in_think) all_in_think = false;
            apply_slot_steering(sl);
            apply_slot_vocab_mask(sl, true);
        }
        backend->set_decode_think_phase(all_in_think, -1);

        if (!backend->decode_batch(B_run, slot_ids.data(), in_toks.data(), sp_arr.data(), out_toks.data())) {
            backend->sync_stream();
            for (uint32_t i = 0u; i < B_run; ++i) {
                finish_slot_request(slots[ready_slots[i]], "error", false);
            }
            return true;
        }

        const double now = mono_sec();
        {
            std::lock_guard<std::mutex> lk(stats_mu);
            stats.total_decode_tokens += B_run;
        }

        EventWakeup* batch_wake = nullptr;
        for (uint32_t i = 0u; i < B_run; ++i) {
            Slot& sl = slots[ready_slots[i]];
            ActiveRequest& ar = *sl.req;
            /* in_toks[i] was just evaluated into slot sl! */
            sl.live_tokens.push_back(in_toks[i]);
            sl.pos = backend->session_pos(sl.slot_id);
            if (sl.mtp_valid && caps.has_batch_mtp) {
                sl.mtp_valid = (sl.pos > 0u) && (backend->mtp_slot_pos(sl.slot_id) == sl.pos - 1u);
            }
            if (sl.df_valid && caps.has_block_spec) {
                sl.df_valid = backend->block_spec_slot_valid(sl.slot_id);
            }
            sl.last_active_ts = now;

            const int32_t nt = finalize_emitted_token(ar, out_toks[i], true);
            ar.generated_count += 1u;
            ar.generated_tokens.push_back(nt);
            ar.cur_token = nt;

            const bool is_eos = !ar.spec.ignore_eos && caps.is_eos_token(nt);
            if (!is_eos) {
                if (caps.has_suffix_spec) {
                    backend->suffix_observe_slot(sl.slot_id, (int)sl.pos, &nt, 1u);
                }
                FastTokenEvent fe{};
                fe.token_id          = nt;
                fe.flags             = FastTokenEvent::FLAG_IS_TOKEN |
                                       (ar.visible_hit ? FastTokenEvent::FLAG_VISIBLE_HIT : 0u);
                fe.prompt_tokens     = (uint32_t)ar.effective_tokens.size();
                fe.cached_tokens     = ar.cached_tokens;
                fe.completion_tokens = ar.generated_count;
                fe.reasoning_tokens  = std::min(ar.think_tokens_emitted, ar.generated_count);
                push_fast_event(ar.handle, fe, nullptr, nullptr, &batch_wake);
            }

            if (is_eos) {
                finish_slot_request(sl, "stop", true, true, &batch_wake);
            } else if (ar.generated_count >= ar.spec.max_tokens || sl.pos >= max_ctx) {
                finish_slot_request(sl, "length", true, true, &batch_wake);
            }
        }
        if (batch_wake) batch_wake->signal();
        flush_deferred_checkpoints();
        return true;
    }

    bool step_once_unlocked() {
        const bool generated = generation_step();
        if (cfg.auxiliary_step && !stop_flag.load()) {
            // Never hold q_mu across auxiliary CUDA work.
            const bool auxiliary = cfg.auxiliary_step(generated);
            return generated || auxiliary;
        }
        return generated;
    }

    bool generation_step() {
        /* 1. Admit any waiting requests into available/best-affinity slots */
        admit_waiting_requests();

        uint32_t n_decoding   = 0u;
        uint32_t n_prefilling = 0u;
        int32_t  lp_prefill_slot = -1;
        bool     any_lp_decode   = false;
        uint64_t total_prefill_rem = 0ull;
        for (uint32_t s = 0u; s < max_batch; ++s) {
            const Slot& sl = slots[s];
            if (sl.state == SlotState::DECODING) {
                ++n_decoding;
                if (sl.req && sl.req->spec.return_gen_logprobs) any_lp_decode = true;
            }
            if (sl.state == SlotState::PREFILLING) {
                ++n_prefilling;
                if (sl.req) {
                    const uint32_t tot = (uint32_t)sl.req->effective_tokens.size();
                    if (tot > sl.req->prefill_offset) {
                        total_prefill_rem += (uint64_t)(tot - sl.req->prefill_offset);
                    }
                    if (lp_prefill_slot < 0 &&
                        (sl.req->spec.return_prompt_logprobs || sl.req->spec.return_gen_logprobs)) {
                        lp_prefill_slot = (int32_t)s;
                    }
                }
            }
        }
        bool any_waiting = false;
        {
            std::lock_guard<std::mutex> lk(q_mu);
            any_waiting = !waiting.empty();
        }

        if (n_decoding == 0u && n_prefilling == 0u) return false;

        bool did_work = false;

        /* 2. Logprob isolation: prompt/gen-logprob prefills NEVER join ragged superbatches or
         *    mixed piggyback waves; run one isolated chunk via run_prefill_slice(). */
        if (lp_prefill_slot >= 0) {
            if (n_decoding > 0u) {
                did_work = run_decode_step(true, any_waiting) || did_work;
                admit_waiting_requests();
            }
            did_work = run_prefill_slice(slots[(size_t)lp_prefill_slot], n_decoding) || did_work;
        } else if (n_decoding > 0u && n_prefilling > 0u) {
            if (any_lp_decode) {
                did_work = run_decode_step(true, any_waiting) || did_work;
                admit_waiting_requests();
                did_work = run_prefill_ragged_wave(n_decoding) || did_work;
            } else if (total_prefill_rem >= 2048ull && can_run_decoupled_spec_decode(n_decoding)) {
                /* Decoupled Batched Spec Tick + Full SRPT Prefill Wave:
                 * Alternate one SRPT prefill chunk (up to 4096 tokens) with one full batched
                 * speculative decode step (emitting 2..4+ tokens per active decoder) instead of
                 * trapping active decoders in 1-token AR Sarathi piggybacking across long prefills. */
                if (decoupled_spec_turn) {
                    did_work = run_decode_step(true, any_waiting, /*allow_slot0_spec=*/true) || did_work;
                    admit_waiting_requests();
                    decoupled_spec_turn = false;
                } else {
                    did_work = run_prefill_ragged_wave(n_decoding) || did_work;
                    admit_waiting_requests();
                    decoupled_spec_turn = true;
                }
            } else {
                did_work = run_mixed_prefill_decode_wave(any_waiting) || did_work;
                admit_waiting_requests();
                decoupled_spec_turn = false;
            }
        } else if (n_decoding > 0u) {
            did_work = run_decode_step(false, any_waiting) || did_work;
            admit_waiting_requests();
            last_prefill_slot = -1;
            prefill_leader_streak = 0u;
            decoupled_spec_turn = false;
        } else if (n_prefilling > 0u) {
            did_work = run_prefill_ragged_wave(0u) || did_work;
            decoupled_spec_turn = true;
        }

        if (did_work) {
            bool any_active_now = false;
            for (const Slot& sl : slots) {
                if (sl.state == SlotState::PREFILLING || sl.state == SlotState::DECODING) {
                    any_active_now = true;
                    break;
                }
            }
            if (!any_active_now) {
                maybe_reclaim_uma_and_trim(-1, /*check_idle_trim=*/true);
            }
        }
        update_stats_snapshot();
        return did_work;
    }

    void update_stats_snapshot() {
        uint32_t dec = 0u, pref = 0u, idle = 0u;
        const double now = mono_sec();
        /* Build per-slot telemetry outside stats_mu into a thread-local scratch vector
         * (zero steady-state allocations, race-free even if flush_disk_cache/clear_caches
         * is invoked from another thread), then swap into stats.slots under stats_mu. */
        thread_local std::vector<SlotSnapshot> slot_scratch;
        slot_scratch.clear();
        for (const Slot& sl : slots) {
            if (sl.state == SlotState::DECODING)        ++dec;
            else if (sl.state == SlotState::PREFILLING) ++pref;
            else if (sl.state == SlotState::IDLE)       ++idle;
            if (sl.state == SlotState::FREE) continue;
            SlotSnapshot snap{};
            snap.slot_id  = (int)sl.slot_id;
            snap.state    = (sl.state == SlotState::PREFILLING) ? 1 :
                            (sl.state == SlotState::DECODING)   ? 2 :
                            (sl.state == SlotState::IDLE)       ? 3 : 0;
            snap.kv_pages = (int)sl.pages.size();
            if (sl.req) {
                const ActiveRequest& ar = *sl.req;
                snap.request_id       = ar.id;
                snap.prompt_tokens    = (int)ar.effective_tokens.size();
                snap.prefill_done     = (int)ar.prefill_offset;
                snap.cached_tokens    = (int)ar.cached_tokens;
                snap.generated_tokens = (int)ar.generated_count;
                snap.max_tokens       = (int)ar.spec.max_tokens;
                const double elapsed_sec = now - ar.enqueue_ts;
                snap.elapsed_ms = elapsed_sec * 1000.0;
                if (ar.has_first_token) {
                    snap.ttft_ms = (ar.first_token_ts - ar.enqueue_ts) * 1000.0;
                    if (ar.generated_count > 1u) {
                        snap.decode_tok_s = (double)(ar.generated_count - 1u) /
                                            std::max(0.001, now - ar.first_token_ts);
                    }
                }
            }
            slot_scratch.push_back(snap);
        }
        uint32_t prot_ckpts = 0u;
        for (const auto& cp : checkpoints) {
            if (checkpoint_tier(*cp) >= 1) ++prot_ckpts;
        }
        std::lock_guard<std::mutex> lk(stats_mu);
        stats.active_slots                 = dec + pref;
        stats.decoding_slots               = dec;
        stats.prefilling_slots             = pref;
        stats.idle_warm_slots              = idle;
        stats.kv_pages_total               = page_pool.total_pages;
        stats.kv_pages_used                = page_pool.used_pages;
        stats.kv_pages_high_water          = page_pool.high_water();
        stats.prefix_checkpoints           = (uint32_t)checkpoints.size();
        stats.protected_prefix_checkpoints = prot_ckpts;
        stats.slots.swap(slot_scratch);
    }

    bool has_work_unlocked() {
        for (const Slot& sl : slots) {
            if (sl.state == SlotState::PREFILLING || sl.state == SlotState::DECODING) return true;
        }
        std::lock_guard<std::mutex> lk(q_mu);
        return !waiting.empty() || (cfg.auxiliary_pending && cfg.auxiliary_pending());
    }

    void worker_loop() {
        /* Pin dedicated GPU scheduler/dispatch thread to a dedicated P-core (pcores[0])
         * on heterogeneous CPUs (e.g., GB10 Cortex-X925) so CUDA graph launches and
         * D2H cycle syncs never drift onto slower E-cores or contend with HTTP/disk I/O. */
        if (cfg.pin_pcores && pcore_topo.heterogeneous && !pcore_topo.pcores.empty()) {
            pin_current_thread_to_single_cpu(pcore_topo.pcores[0]);
        }
        while (!stop_flag.load(std::memory_order_acquire)) {
            if (!step_once_unlocked()) {
                std::unique_lock<std::mutex> lk(q_mu);
                q_cv.wait_for(lk, std::chrono::milliseconds(5), [&]() {
                    return stop_flag.load(std::memory_order_acquire) || !waiting.empty() ||
                           (cfg.auxiliary_pending && cfg.auxiliary_pending());
                });
                /* Adaptive sub-millisecond idle-burst coalescing: when waking from idle on
                 * a multi-slot server, wait 0.8ms to detect concurrent bursts; if >= 2 requests
                 * are arriving, coalesce in 0.5ms steps (up to 3.5ms or max_batch) so concurrent
                 * waves enter ragged prefill and lockstep batched decode together! */
                if (!stop_flag.load(std::memory_order_acquire) && !waiting.empty() &&
                    max_batch > 1u && waiting.size() < max_batch) {
                    const size_t n0 = waiting.size();
                    q_cv.wait_for(lk, std::chrono::microseconds(800), [&]() {
                        return stop_flag.load(std::memory_order_acquire) || waiting.size() >= max_batch;
                    });
                    if (!stop_flag.load(std::memory_order_acquire) &&
                        waiting.size() > n0 && waiting.size() < max_batch) {
                        const double deadline = mono_sec() + 0.0030;
                        while (!stop_flag.load(std::memory_order_acquire) &&
                               waiting.size() < max_batch && mono_sec() < deadline) {
                            const size_t prev_n = waiting.size();
                            q_cv.wait_for(lk, std::chrono::microseconds(500), [&]() {
                                return stop_flag.load(std::memory_order_acquire) || waiting.size() >= max_batch;
                            });
                            if (waiting.size() == prev_n) break;
                        }
                    }
                }
            }
        }
        /* Drain/cancel any remaining active or waiting requests on shutdown */
        for (Slot& sl : slots) {
            if (sl.state == SlotState::PREFILLING || sl.state == SlotState::DECODING) {
                finish_slot_request(sl, "cancelled", false);
            }
        }
        std::lock_guard<std::mutex> lk(q_mu);
        while (!waiting.empty()) {
            auto ar = std::move(waiting.front());
            waiting.pop_front();
            TokenEvent ev{};
            ev.finished = true;
            ev.finish_reason = "cancelled";
            push_event(ar->handle, std::move(ev));
        }
    }

    void flush_to_disk_on_shutdown() {
        if (shutdown_flushed.exchange(true, std::memory_order_acq_rel)) return;
        if (!disk_store.enabled()) return;

        /* Archive any warm IDLE slots with valuable prefixes into RAM checkpoints first */
        if (paged_kv && cfg.max_prefix_checkpoints > 0u) {
            for (const Slot& sl : slots) {
                if (sl.state == SlotState::IDLE && sl.pos >= cfg.kv_disk_min_tokens) {
                    save_prefix_checkpoint(sl, sl.live_rendered, sl.live_visible);
                }
            }
        }

        /* Collect valuable checkpoints and flush top entries up to a fast shutdown budget */
        std::vector<std::shared_ptr<CheckpointEntry>> cands;
        cands.reserve(checkpoints.size());
        for (const auto& cp : checkpoints) {
            if (cp->token_len >= cfg.kv_disk_min_tokens &&
                (!caps.uses_state_snapshots || cp->snap != nullptr)) {
                cands.push_back(cp);
            }
        }
        std::sort(cands.begin(), cands.end(), [](const std::shared_ptr<CheckpointEntry>& a,
                                                 const std::shared_ptr<CheckpointEntry>& b) {
            const int ha = (a->hit_count > 0ull) ? 1 : 0;
            const int hb = (b->hit_count > 0ull) ? 1 : 0;
            if (ha != hb) return ha > hb;
            if (a->token_len != b->token_len) return a->token_len > b->token_len;
            if (a->is_periodic != b->is_periodic) return !a->is_periodic;
            return a->last_used_tick > b->last_used_tick;
        });

        constexpr size_t   MAX_SHUTDOWN_FLUSH       = 8u;
        constexpr uint64_t SHUTDOWN_FLUSH_BUDGET_B  = 4ull * 1024ull * 1024ull * 1024ull; /* 4 GiB */
        size_t   flushed_cnt   = 0u;
        uint64_t flushed_bytes = 0ull;
        for (const auto& cp : cands) {
            if (flushed_cnt >= MAX_SHUTDOWN_FLUSH) break;
            if (flushed_cnt >= 2u && flushed_bytes >= SHUTDOWN_FLUSH_BUDGET_B) break;
            uint64_t pb = 0ull;
            if (spill_checkpoint_to_disk(*cp, /*blocking=*/true, &pb)) {
                ++flushed_cnt;
                flushed_bytes += pb;
            }
        }
        disk_store.flush_and_stop();
        update_stats_snapshot();
    }

    void clear_all_caches_unlocked() {
        for (Slot& sl : slots) {
            if (sl.state == SlotState::IDLE || sl.state == SlotState::FREE) {
                clear_slot(sl);
            }
        }
        while (evict_one_checkpoint(0ull, false)) {}
        free_unused_snapshots();
        radix_root.children.clear();
        radix_root.checkpoint_id = 0ull;
        steered_radix_roots.clear();
        mtp_adaptive.reset();
        decoupled_spec_turn = false;
        invoke_vmm_trim();
        update_stats_snapshot();
    }
};

SparklesScheduler::SparklesScheduler(SparklesBackend* backend, const SchedulerConfig& cfg)
    : backend_(backend), impl_(std::make_unique<Impl>(backend, cfg))
{}

SparklesScheduler::SparklesScheduler(std::unique_ptr<SparklesBackend> backend, const SchedulerConfig& cfg)
    : owned_backend_(std::move(backend)),
      backend_(owned_backend_.get()),
      impl_(std::make_unique<Impl>(backend_, cfg))
{}

SparklesScheduler::~SparklesScheduler() {
    stop();
    impl_.reset();
    owned_backend_.reset();
}

void SparklesScheduler::wake_auxiliary() {
    std::lock_guard<std::mutex> lk(impl_->q_mu);
    impl_->q_cv.notify_one();
}

void SparklesScheduler::start() {
    if (impl_->running.exchange(true)) return;
    {
        std::lock_guard<std::mutex> lk(impl_->q_mu);
        impl_->accepting = true;
    }
    impl_->stop_flag.store(false, std::memory_order_release);
    impl_->worker = std::thread([this]() { impl_->worker_loop(); });
}

void SparklesScheduler::stop() {
    {
        std::lock_guard<std::mutex> lk(impl_->q_mu);
        impl_->accepting = false;
    }
    impl_->stop_flag.store(true, std::memory_order_release);
    impl_->q_cv.notify_all();
    if (impl_->worker.joinable()) impl_->worker.join();
    impl_->running.store(false, std::memory_order_release);

    /* Guarantee zero stranded requests even if stop() is called without worker_loop active */
    for (Slot& sl : impl_->slots) {
        if (sl.state == SlotState::PREFILLING || sl.state == SlotState::DECODING) {
            impl_->finish_slot_request(sl, "cancelled", false);
        }
    }
    std::deque<std::unique_ptr<ActiveRequest>> leftover;
    {
        std::lock_guard<std::mutex> lk(impl_->q_mu);
        leftover.swap(impl_->waiting);
    }
    while (!leftover.empty()) {
        auto ar = std::move(leftover.front());
        leftover.pop_front();
        TokenEvent ev{};
        ev.finished      = true;
        ev.finish_reason = "cancelled";
        impl_->push_event(ar->handle, std::move(ev));
    }

    /* Flush top warm/protected checkpoints to --kv-disk-dir and drain async spill thread */
    impl_->flush_to_disk_on_shutdown();
}

std::shared_ptr<RequestHandle> SparklesScheduler::submit(RequestSpec spec) {
    auto handle = std::make_shared<RequestHandle>();
    {
        std::lock_guard<std::mutex> lk(impl_->q_mu);
        handle->id = impl_->next_req_id++;
        if (!impl_->accepting) {
            handle->rejected.store(true, std::memory_order_release);
            TokenEvent ev{};
            ev.finished      = true;
            ev.error         = true;
            ev.finish_reason = "error";
            ev.error_message = "Server is shutting down";
            impl_->push_event(handle, std::move(ev));
            return handle;
        }
        if (impl_->cfg.max_waiting_requests > 0u &&
            impl_->waiting.size() >= impl_->cfg.max_waiting_requests) {
            handle->rejected.store(true, std::memory_order_release);
            TokenEvent ev{};
            ev.finished      = true;
            ev.error         = true;
            ev.finish_reason = "overloaded";
            ev.error_message = "Server request queue is full";
            impl_->push_event(handle, std::move(ev));
            return handle;
        }
        if (spec.wakeup) {
            handle->wakeup   = spec.wakeup;
            handle->ring_buf = std::make_unique<FastTokenEvent[]>(RequestHandle::SPSC_CAP);
        }
        auto ar = std::make_unique<ActiveRequest>();
        ar->id          = handle->id;
        ar->prefix_hash = hash_token_prefix(spec.prompt_tokens, impl_->page_tokens);
        ar->domain_hash = hash_token_prefix(spec.prompt_tokens, impl_->page_tokens * 4u);
        if (!spec.images.empty()) {
            const uint64_t pmh = page_media_hash(spec.images, 0u, impl_->page_tokens);
            const uint64_t dmh = page_media_hash(spec.images, 0u, impl_->page_tokens * 4u);
            if (pmh != 0ull) {
                mix_media_u64(ar->prefix_hash, pmh);
                if (ar->prefix_hash == 0ull) ar->prefix_hash = 1ull;
            }
            if (dmh != 0ull) {
                mix_media_u64(ar->domain_hash, dmh);
                if (ar->domain_hash == 0ull) ar->domain_hash = 1ull;
            }
        }
        ar->enqueue_ts  = mono_sec();
        if (spec.grammar && spec.vocab_trie) {
            ar->constrained_session = std::make_unique<ConstrainedDecodeSession>(
                spec.grammar,
                spec.vocab_trie,
                impl_->caps.eos_token_ids,
                impl_->cfg.think_open_id,
                impl_->cfg.think_close_id,
                spec.start_in_think,
                !spec.allow_think_before_grammar);
        }
        ar->spec        = std::move(spec);
        ar->handle      = handle;
        impl_->waiting.push_back(std::move(ar));
    }
    impl_->q_cv.notify_one();
    return handle;
}

bool SparklesScheduler::step_once() {
    return impl_->step_once_unlocked();
}

bool SparklesScheduler::has_pending_work() {
    return impl_->has_work_unlocked();
}

void SparklesScheduler::clear_caches() {
    impl_->clear_all_caches_unlocked();
}

void SparklesScheduler::flush_disk_cache() {
    impl_->disk_store.flush_pending();
    impl_->update_stats_snapshot();
}

SchedulerStats SparklesScheduler::stats(bool include_slots) {
    SchedulerStats out{};
    {
        std::lock_guard<std::mutex> lk(impl_->stats_mu);
        if (include_slots) {
            out = impl_->stats;
        } else {
            const SchedulerStats& src = impl_->stats;
            out.active_slots                 = src.active_slots;
            out.decoding_slots               = src.decoding_slots;
            out.prefilling_slots             = src.prefilling_slots;
            out.idle_warm_slots              = src.idle_warm_slots;
            out.kv_pages_total               = src.kv_pages_total;
            out.kv_pages_used                = src.kv_pages_used;
            out.kv_pages_high_water          = src.kv_pages_high_water;
            out.prefix_checkpoints           = src.prefix_checkpoints;
            out.protected_prefix_checkpoints = src.protected_prefix_checkpoints;
            out.uma_evictions                = src.uma_evictions;
            out.vmm_trim_calls               = src.vmm_trim_calls;
            out.prefix_cache_hits            = src.prefix_cache_hits;
            out.visible_cache_hits           = src.visible_cache_hits;
            out.slot_affinity_hits           = src.slot_affinity_hits;
            out.prefix_coalesce_hits         = src.prefix_coalesce_hits;
            out.total_cached_tokens          = src.total_cached_tokens;
            out.total_requests               = src.total_requests;
            out.total_prefill_tokens         = src.total_prefill_tokens;
            out.total_decode_tokens          = src.total_decode_tokens;
            out.spec_dflash2_steps           = src.spec_dflash2_steps;
            out.spec_solo_mtp_steps          = src.spec_solo_mtp_steps;
            out.spec_suffix_steps            = src.spec_suffix_steps;
            out.spec_batch_mtp_steps         = src.spec_batch_mtp_steps;
            out.spec_batch_mtp_k1_steps      = src.spec_batch_mtp_k1_steps;
            out.spec_batch_mtp_k2_steps      = src.spec_batch_mtp_k2_steps;
            out.spec_batch_mtp_k3_steps      = src.spec_batch_mtp_k3_steps;
            out.spec_drafted_tokens          = src.spec_drafted_tokens;
            out.spec_accepted_tokens         = src.spec_accepted_tokens;
            out.mixed_piggyback_waves        = src.mixed_piggyback_waves;
            out.mixed_piggyback_decode_tokens = src.mixed_piggyback_decode_tokens;
        }
    }
    out.requests_completed_total = impl_->requests_completed_total.load(std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lk(impl_->q_mu);
        out.waiting_requests = (uint32_t)impl_->waiting.size();
    }
    const KvDiskStats ds = impl_->disk_store.stats();
    out.kv_disk_enabled         = ds.enabled;
    out.kv_disk_entries         = ds.entries;
    out.kv_disk_used_mb         = (double)ds.used_bytes / (1024.0 * 1024.0);
    out.kv_disk_hits            = ds.hits;
    out.kv_disk_spills          = ds.spills;
    out.kv_disk_restore_ms_last = ds.restore_ms_last;
    return out;
}

} /* namespace sparkles */
