/*
 * Self-contained C++17 Qwen4 Tiktoken BPE Tokenizer, Qwen4ChatEncoder,
 * and Streaming UTF-8 / <think> / Stop-Sequence Decoder.
 */

#include "qwen4_bpe.h"
#include "qwen4_unicode_tables.h"
#include "sparkles_json.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <fstream>
#include <functional>
#include <limits>
#include <mutex>
#include <queue>
#include <sstream>
#include <thread>

namespace sparkles {
namespace {

static constexpr uint32_t NUM_RESERVED_SPECIAL = 276u;
static constexpr uint32_t RANK_INF             = 0xFFFFFFFFu;

static std::atomic<uint64_t> g_qwen4_tok_gen_counter{1ull};

static inline uint64_t hash_sv64(const void* data, size_t len) noexcept {
    const uint8_t* p = (const uint8_t*)data;
    uint64_t h = 14695981039346656037ULL ^ (uint64_t)len;
    size_t i = 0u;
    while (i + 8u <= len) {
        uint64_t w = 0ull;
        memcpy(&w, p + i, 8u);
        h ^= w;
        h *= 0x9e3779b185ebca87ULL;
        h ^= h >> 33;
        i += 8u;
    }
    if (i < len) {
        uint64_t tail = 0ull;
        memcpy(&tail, p + i, len - i);
        h ^= tail;
        h *= 0x9e3779b185ebca87ULL;
        h ^= h >> 33;
    }
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    return h ? h : 1ULL;
}

/* Per-thread L2-resident BPE piece memoization cache (4096 x 128B = 512 KiB per thread).
 * Tagged with monotonic cache_gen_id_ so multiple Qwen4Tokenizer instances or reloads never collide. */
struct alignas(64) BpePieceCacheEntry {
    uint64_t gen_id  = 0ull;
    uint64_t hash64  = 0ull;
    uint8_t  key_len = 0u;
    uint8_t  n_toks  = 0u;
    char     key[46]{};
    int32_t  toks[16]{};
};

struct BpePieceCache {
    static constexpr size_t NUM_SLOTS = 4096u;
    static constexpr size_t MASK      = NUM_SLOTS - 1u;
    static constexpr size_t MAX_KEY   = 46u;
    static constexpr size_t MAX_TOKS  = 16u;
    std::array<BpePieceCacheEntry, NUM_SLOTS> slots{};
};

static inline BpePieceCache& tls_bpe_cache() {
    thread_local std::unique_ptr<BpePieceCache> cache;
    if (!cache) cache = std::make_unique<BpePieceCache>();
    return *cache;
}

static inline bool qwen4_parallel_bpe_enabled() noexcept {
    const char* env = getenv("SPARKLES_QWEN4_PARALLEL_BPE");
    if (!env || env[0] == '\0') return true;
    return !(strcmp(env, "0") == 0 || strcmp(env, "false") == 0 ||
             strcmp(env, "FALSE") == 0 || strcmp(env, "off") == 0 ||
             strcmp(env, "OFF") == 0);
}

class Qwen4BpeThreadPool {
public:
    static Qwen4BpeThreadPool& instance() {
        static Qwen4BpeThreadPool pool;
        return pool;
    }

    uint32_t num_lanes() const noexcept { return num_lanes_; }

    /* Execute fn(lane_idx) for lane_idx in [0, n_tasks). Caller runs lane 0; persistent
     * worker threads run lanes [1, n_tasks). If another request concurrently owns the pool,
     * executes inline on the caller thread without blocking or spawning extra threads. */
    void run_parallel(uint32_t n_tasks, const std::function<void(uint32_t)>& fn) {
        if (n_tasks <= 1u || num_lanes_ <= 1u) {
            for (uint32_t i = 0u; i < n_tasks; ++i) fn(i);
            return;
        }
        if (busy_.exchange(true, std::memory_order_acquire)) {
            for (uint32_t i = 0u; i < n_tasks; ++i) fn(i);
            return;
        }
        ensure_workers_started();

        const uint32_t active_workers = std::min<uint32_t>(n_tasks - 1u, (uint32_t)workers_.size());
        if (active_workers == 0u) {
            for (uint32_t i = 0u; i < n_tasks; ++i) fn(i);
            busy_.store(false, std::memory_order_release);
            return;
        }

        task_fn_ = &fn;
        n_tasks_ = n_tasks;
        next_task_.store(0u, std::memory_order_relaxed);
        remaining_.store(active_workers, std::memory_order_release);

        /* Wake ONLY the active_workers slots, each on its own uncontended cache-line mutex. */
        for (uint32_t w = 0u; w < active_workers; ++w) {
            {
                std::lock_guard<std::mutex> lk(slots_[w].mu);
                ++slots_[w].epoch;
            }
            slots_[w].cv.notify_one();
        }

        /* Caller thread participates in dynamic work-stealing alongside active workers
         * so fast Cortex-X925 cores absorb extra chunks if an A725 or busy core lags. */
        for (;;) {
            const uint32_t ti = next_task_.fetch_add(1u, std::memory_order_relaxed);
            if (ti >= n_tasks) break;
            fn(ti);
        }

        /* Brief spin before sleeping on done_cv_ for low wake latency. */
        int spin = 0;
        while (remaining_.load(std::memory_order_acquire) != 0u) {
            if (++spin < 2000) {
                std::this_thread::yield();
            } else {
                std::unique_lock<std::mutex> lk(done_mu_);
                done_cv_.wait(lk, [&]() { return remaining_.load(std::memory_order_acquire) == 0u; });
                break;
            }
        }

        task_fn_ = nullptr;
        busy_.store(false, std::memory_order_release);
    }

private:
    static constexpr uint32_t MAX_WORKERS = 7u;

    struct alignas(64) WorkerSlot {
        std::mutex              mu;
        std::condition_variable cv;
        uint64_t                epoch = 0ull;
        bool                    stop  = false;
    };

    Qwen4BpeThreadPool() {
        const uint32_t hw = std::thread::hardware_concurrency();
        num_lanes_ = std::min<uint32_t>(MAX_WORKERS + 1u, std::max<uint32_t>(1u, hw));
    }

    ~Qwen4BpeThreadPool() {
        if (started_.load(std::memory_order_acquire)) {
            for (size_t w = 0u; w < workers_.size(); ++w) {
                {
                    std::lock_guard<std::mutex> lk(slots_[w].mu);
                    slots_[w].stop = true;
                }
                slots_[w].cv.notify_one();
            }
            for (std::thread& t : workers_) {
                if (t.joinable()) t.join();
            }
        }
    }

    void ensure_workers_started() {
        if (started_.load(std::memory_order_acquire)) return;
        std::lock_guard<std::mutex> lk(init_mu_);
        if (started_.load(std::memory_order_relaxed)) return;
        const uint32_t n_workers = (num_lanes_ > 1u) ? (num_lanes_ - 1u) : 0u;
        workers_.reserve(n_workers);
        for (uint32_t w = 0u; w < n_workers; ++w) {
            workers_.emplace_back([this, w]() { worker_loop(w); });
        }
        started_.store(true, std::memory_order_release);
    }

    void worker_loop(uint32_t w) {
        uint64_t seen_epoch = 0ull;
        WorkerSlot& slot = slots_[w];
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(slot.mu);
                slot.cv.wait(lk, [&]() { return slot.stop || slot.epoch != seen_epoch; });
                if (slot.stop) return;
                seen_epoch = slot.epoch;
            }
            const std::function<void(uint32_t)>* fn = task_fn_;
            const uint32_t n_tasks = n_tasks_;
            for (;;) {
                const uint32_t ti = next_task_.fetch_add(1u, std::memory_order_relaxed);
                if (ti >= n_tasks) break;
                (*fn)(ti);
            }
            if (remaining_.fetch_sub(1u, std::memory_order_acq_rel) == 1u) {
                std::lock_guard<std::mutex> dlk(done_mu_);
                done_cv_.notify_one();
            }
        }
    }

    uint32_t                             num_lanes_ = 1u;
    std::atomic<bool>                    busy_{false};
    std::atomic<bool>                    started_{false};
    std::mutex                           init_mu_;
    std::array<WorkerSlot, MAX_WORKERS>  slots_;
    std::mutex                           done_mu_;
    std::condition_variable              done_cv_;
    std::atomic<uint32_t>                next_task_{0u};
    std::atomic<uint32_t>                remaining_{0u};
    const std::function<void(uint32_t)>* task_fn_ = nullptr;
    uint32_t                             n_tasks_ = 0u;
    std::vector<std::thread>             workers_;
};

static bool base64_decode(const char* s, size_t len, std::string& out) {
    static const int8_t T[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
        52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-2,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
        15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
        41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1
    };
    out.clear();
    out.reserve((len * 3) / 4);
    uint32_t val = 0u;
    int valb = -8;
    for (size_t i = 0; i < len; ++i) {
        int8_t d = T[(uint8_t)s[i]];
        if (d == -2) break;
        if (d < 0) return false;
        val = (val << 6) | (uint32_t)d;
        valb += 6;
        if (valb >= 0) {
            out.push_back((char)((val >> valb) & 0xFFu));
            valb -= 8;
        }
    }
    return true;
}

/* Decode one UTF-8 scalar value at s[pos]; returns byte length (1..4), or 1 on invalid byte */
static inline size_t decode_utf8(const char* s, size_t n, size_t pos, uint32_t& cp) {
    const uint8_t b0 = (uint8_t)s[pos];
    if (b0 < 0x80u) {
        cp = b0;
        return 1u;
    }
    if ((b0 & 0xE0u) == 0xC0u && pos + 1u < n) {
        const uint8_t b1 = (uint8_t)s[pos + 1u];
        if ((b1 & 0xC0u) == 0x80u) {
            uint32_t c = ((uint32_t)(b0 & 0x1Fu) << 6) | (uint32_t)(b1 & 0x3Fu);
            if (c >= 0x80u) { cp = c; return 2u; }
        }
    } else if ((b0 & 0xF0u) == 0xE0u && pos + 2u < n) {
        const uint8_t b1 = (uint8_t)s[pos + 1u];
        const uint8_t b2 = (uint8_t)s[pos + 2u];
        if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u) {
            uint32_t c = ((uint32_t)(b0 & 0x0Fu) << 12) | ((uint32_t)(b1 & 0x3Fu) << 6) | (uint32_t)(b2 & 0x3Fu);
            if (c >= 0x800u && !(c >= 0xD800u && c <= 0xDFFFu)) { cp = c; return 3u; }
        }
    } else if ((b0 & 0xF8u) == 0xF0u && pos + 3u < n) {
        const uint8_t b1 = (uint8_t)s[pos + 1u];
        const uint8_t b2 = (uint8_t)s[pos + 2u];
        const uint8_t b3 = (uint8_t)s[pos + 3u];
        if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u && (b3 & 0xC0u) == 0x80u) {
            uint32_t c = ((uint32_t)(b0 & 0x07u) << 18) | ((uint32_t)(b1 & 0x3Fu) << 12)
                       | ((uint32_t)(b2 & 0x3Fu) << 6)  | (uint32_t)(b3 & 0x3Fu);
            if (c >= 0x10000u && c <= 0x10FFFFu) { cp = c; return 4u; }
        }
    }
    cp = 0xFFFDu;
    return 1u;
}

static inline char ascii_lower(char c) {
    return (c >= 'A' && c <= 'Z') ? (char)(c + ('a' - 'A')) : c;
}

static inline bool is_punct_class(uint32_t cp) {
    return !is_unicode_S(cp) && !is_unicode_L(cp) && !is_unicode_M(cp) && !is_unicode_N(cp);
}

/* Exact matcher for Qwen4 pat_str:
 *   (?i:'s|'t|'re|'ve|'m|'ll|'d)
 *   |[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+
 *   |\p{N}
 *   | ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
 *   |\s*[\r\n]+
 *   |\s+(?!\S)
 *   |\s+
 */
static size_t next_pretoken(const char* s, size_t n, size_t pos) {
    if (pos >= n) return n;

    /* Branch 1: (?i:'s|'t|'re|'ve|'m|'ll|'d) */
    if (s[pos] == '\'' && pos + 1u < n) {
        const char c1 = ascii_lower(s[pos + 1u]);
        if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') {
            return pos + 2u;
        }
        if (pos + 2u < n) {
            const char c2 = ascii_lower(s[pos + 2u]);
            if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
                return pos + 3u;
            }
        }
    }

    uint32_t cp0 = 0u;
    const size_t len0 = decode_utf8(s, n, pos, cp0);
    const bool l0 = is_unicode_L(cp0);
    const bool m0 = !l0 && is_unicode_M(cp0);
    const bool n0 = !l0 && !m0 && is_unicode_N(cp0);

    /* Branch 2: [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+ */
    if (l0 || m0) {
        size_t p = pos + len0;
        while (p < n) {
            uint32_t cp = 0u;
            size_t l = decode_utf8(s, n, p, cp);
            if (!is_unicode_L(cp) && !is_unicode_M(cp)) break;
            p += l;
        }
        return p;
    }
    if (cp0 != '\r' && cp0 != '\n' && !n0 && pos + len0 < n) {
        uint32_t cp1 = 0u;
        const size_t len1 = decode_utf8(s, n, pos + len0, cp1);
        if (is_unicode_L(cp1) || is_unicode_M(cp1)) {
            size_t p = pos + len0 + len1;
            while (p < n) {
                uint32_t cp = 0u;
                size_t l = decode_utf8(s, n, p, cp);
                if (!is_unicode_L(cp) && !is_unicode_M(cp)) break;
                p += l;
            }
            return p;
        }
    }

    /* Branch 3: \p{N} */
    if (n0) {
        return pos + len0;
    }

    /* Branch 4:  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]* */
    const bool s0 = is_unicode_S(cp0);
    if (!s0) {
        /* cp0 is not S, L, M, N => punct class */
        size_t p = pos + len0;
        while (p < n) {
            uint32_t cp = 0u;
            size_t l = decode_utf8(s, n, p, cp);
            if (!is_punct_class(cp)) break;
            p += l;
        }
        while (p < n && (s[p] == '\r' || s[p] == '\n')) ++p;
        return p;
    }
    if (cp0 == ' ' && pos + 1u < n) {
        uint32_t cp1 = 0u;
        const size_t len1 = decode_utf8(s, n, pos + 1u, cp1);
        if (is_punct_class(cp1)) {
            size_t p = pos + 1u + len1;
            while (p < n) {
                uint32_t cp = 0u;
                size_t l = decode_utf8(s, n, p, cp);
                if (!is_punct_class(cp)) break;
                p += l;
            }
            while (p < n && (s[p] == '\r' || s[p] == '\n')) ++p;
            return p;
        }
    }

    /* Branches 5, 6, 7 all start with \s (s0 == true) */
    size_t ws_end = pos + len0;
    size_t last_nl_end = (cp0 == '\r' || cp0 == '\n') ? ws_end : 0u;
    size_t prev_ws_start = pos;
    while (ws_end < n) {
        uint32_t cp = 0u;
        size_t l = decode_utf8(s, n, ws_end, cp);
        if (!is_unicode_S(cp)) break;
        prev_ws_start = ws_end;
        ws_end += l;
        if (cp == '\r' || cp == '\n') last_nl_end = ws_end;
    }

    /* Branch 5: \s*[\r\n]+ */
    if (last_nl_end > pos) {
        return last_nl_end;
    }

    /* Branch 6: \s+(?!\S) */
    if (ws_end == n) {
        return ws_end;
    }
    if (prev_ws_start > pos) {
        return prev_ws_start;
    }

    /* Branch 7: \s+ */
    return ws_end;
}

/* Proven regex-invariant '\n' split predicate for Qwen4's exact 7-branch pre-tokenizer:
 *   When s[pos - 1] == '\n' and s[pos..] begins with 0..64 ASCII horizontal spaces/tabs
 *   (' ' / '\t') immediately followed by a non-whitespace codepoint (!is_unicode_S(cp),
 *   either ASCII 0x21..0x7E or non-ASCII UTF-8 with !is_unicode_S(cp)):
 *   - decode_utf8(s, N, p) for any p < pos is identical for N = pos and N = n because
 *     s[pos - 1] == 0x0A is never a UTF-8 lead or continuation byte.
 *   - Branch 1 (contractions): contains no '\n', cannot reach or cross pos.
 *   - Branch 2 ([^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+): explicitly excludes '\n' in prefix and body.
 *   - Branch 3 (\p{N}): single numeric codepoint, cannot match '\n'.
 *   - Branch 4 ( ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*): cannot start at pos - 1 ('\n' is \s, != ' ');
 *     if started < pos - 1 and consumes '\n' at pos - 1, its trailing [\r\n]* loop stops at
 *     pos because s[pos] is ' ', '\t', or non-whitespace (never '\r' or '\n').
 *   - Branches 5/6/7 (\s*[\r\n]+ | \s+(?!\S) | \s+): if a whitespace run from p < pos stops
 *     before pos - 1, ws_end <= pos - 1 < pos <= n (identical for N = pos and N = n); if it
 *     reaches pos - 1 ('\n'), it sets last_nl_end = pos and scans at most horizontal ' '/' \t'
 *     until the non-whitespace codepoint at k, leaving last_nl_end == pos so Branch 5 returns
 *     pos identically under both N = pos and N = n.
 *   Thus sequential scanning from 0 MUST land on pos, and scanning [pos, n) from 0 is exact. */
static inline bool is_proven_nl_split(const char* s, size_t n, size_t pos) noexcept {
    if (pos == 0u || pos >= n || s[pos - 1u] != '\n') return false;
    size_t k = pos;
    const size_t lim = std::min(n, pos + 64u);
    while (k < lim && (s[k] == ' ' || s[k] == '\t')) ++k;
    if (k >= n) return false;
    const unsigned char c = (unsigned char)s[k];
    if (c < 0x80u) {
        return c >= 0x21u && c <= 0x7Eu;
    }
    uint32_t cp = 0u;
    (void)decode_utf8(s, n, k, cp);
    return !is_unicode_S(cp);
}

static inline bool is_ascii_alpha(unsigned char c) noexcept {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
}

/* Proven regex-invariant single-line split predicate for Qwen4's exact 7-branch pre-tokenizer
 * (enables zero-alloc parallel pre-tokenization + BPE even on minified single-line JSON!):
 *   1. s[pos - 1] is an ASCII digit ('0'..'9'): Branch 3 (\p{N}) always emits each digit as a
 *      standalone 1-byte token ending at pos, and Branches 1/2/4/5/6/7 all exclude \p{N}.
 *   2. s[pos - 1] is an ASCII letter ('A'..'Z'/'a'..'z') AND s[pos] is an ASCII non-letter
 *      (< 0x80 && !alpha): Branch 1 contractions require an ASCII letter at pos; Branch 2
 *      stops at pos because ASCII non-letter is neither \p{L} nor \p{M}; Branches 3/4/5/6/7
 *      cannot contain s[pos - 1].
 *   In both cases s[pos - 1] < 0x80 guarantees decode_utf8(s, N, p) for p < pos is identical
 *   for N = pos and N = n. */
static inline bool is_proven_inline_split(const char* s, size_t n, size_t pos) noexcept {
    if (pos == 0u || pos >= n) return false;
    const unsigned char prev = (unsigned char)s[pos - 1u];
    if (prev >= '0' && prev <= '9') return true;
    if (is_ascii_alpha(prev)) {
        const unsigned char curr = (unsigned char)s[pos];
        if (curr < 0x80u && !is_ascii_alpha(curr)) return true;
    }
    return false;
}

static std::string parse_json_unescape(const std::string& raw) {
    std::string out;
    out.reserve(raw.size());
    for (size_t i = 0; i < raw.size(); ++i) {
        if (raw[i] == '\\' && i + 1 < raw.size()) {
            char c = raw[++i];
            if (c == 'n') out.push_back('\n');
            else if (c == 'r') out.push_back('\r');
            else if (c == 't') out.push_back('\t');
            else if (c == '\\') out.push_back('\\');
            else if (c == '"') out.push_back('"');
            else if (c == '/') out.push_back('/');
            else out.push_back(c);
        } else {
            out.push_back(raw[i]);
        }
    }
    return out;
}

/* Parse added_tokens_decoder from tokenizer_config.json: maps token_id -> content string */
static void parse_added_tokens_config(const std::string& path,
                                      std::unordered_map<int32_t, std::string>& out_map)
{
    std::ifstream f(path);
    if (!f) return;
    std::stringstream ss;
    ss << f.rdbuf();
    std::string text = ss.str();

    size_t pos = text.find("\"added_tokens_decoder\"");
    if (pos == std::string::npos) return;
    size_t brace = text.find('{', pos);
    if (brace == std::string::npos) return;

    int depth = 0;
    size_t end_obj = brace;
    bool in_str = false;
    for (size_t i = brace; i < text.size(); ++i) {
        char c = text[i];
        if (in_str) {
            if (c == '\\' && i + 1 < text.size()) { ++i; continue; }
            if (c == '"') in_str = false;
        } else {
            if (c == '"') in_str = true;
            else if (c == '{') ++depth;
            else if (c == '}') {
                if (--depth == 0) { end_obj = i; break; }
            }
        }
    }

    size_t p = brace + 1;
    while (p < end_obj) {
        size_t q1 = text.find('"', p);
        if (q1 == std::string::npos || q1 >= end_obj) break;
        size_t q2 = text.find('"', q1 + 1);
        if (q2 == std::string::npos || q2 >= end_obj) break;
        std::string key = text.substr(q1 + 1, q2 - q1 - 1);
        char* endp = nullptr;
        long tid = strtol(key.c_str(), &endp, 10);
        size_t sub_open = text.find('{', q2);
        if (sub_open == std::string::npos || sub_open >= end_obj) break;
        size_t sub_close = text.find('}', sub_open);
        if (sub_close == std::string::npos || sub_close > end_obj) break;

        if (endp != key.c_str() && *endp == '\0' && tid >= 0) {
            size_t ck = text.find("\"content\"", sub_open);
            if (ck != std::string::npos && ck < sub_close) {
                size_t col = text.find(':', ck + 9);
                size_t cq1 = (col != std::string::npos) ? text.find('"', col) : std::string::npos;
                if (cq1 != std::string::npos && cq1 < sub_close) {
                    size_t cq2 = cq1 + 1;
                    while (cq2 < sub_close) {
                        if (text[cq2] == '\\' && cq2 + 1 < sub_close) { cq2 += 2; continue; }
                        if (text[cq2] == '"') break;
                        ++cq2;
                    }
                    if (cq2 < sub_close) {
                        out_map[(int32_t)tid] = parse_json_unescape(text.substr(cq1 + 1, cq2 - cq1 - 1));
                    }
                }
            }
        }
        p = sub_close + 1;
    }
}

static std::string trim_whitespace(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && (s[a] == ' ' || s[a] == '\t' || s[a] == '\n' || s[a] == '\r')) ++a;
    size_t b = s.size();
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\n' || s[b - 1] == '\r')) --b;
    return s.substr(a, b - a);
}

} /* anonymous namespace */

bool Qwen4Tokenizer::load(const std::string& tokenizer_dir) {
    loaded_ = false;
    cache_gen_id_ = 0ull;
    decoder_.clear();
    vocab_arena_.clear();
    hash_table_.clear();
    for (int i = 0; i < 256; ++i) {
        specials_by_first_[i].clear();
        has_special_first_[i] = 0u;
    }

    const std::string model_file  = tokenizer_dir + "/tiktoken.model";
    const std::string config_file = tokenizer_dir + "/tokenizer_config.json";

    std::ifstream mf(model_file, std::ios::binary);
    if (!mf) {
        fprintf(stderr, "Qwen4Tokenizer: cannot open %s\n", model_file.c_str());
        return false;
    }

    std::vector<std::pair<std::string, int32_t>> base_entries;
    base_entries.reserve(250000);

    std::string line;
    std::string decoded;
    int32_t max_base_id = -1;
    while (std::getline(mf, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        size_t sp = line.find(' ');
        if (sp == std::string::npos) continue;
        if (!base64_decode(line.data(), sp, decoded)) {
            fprintf(stderr, "Qwen4Tokenizer: invalid base64 in %s\n", model_file.c_str());
            return false;
        }
        int32_t rank = (int32_t)strtol(line.c_str() + sp + 1, nullptr, 10);
        if (rank < 0) continue;
        if (rank > max_base_id) max_base_id = rank;
        base_entries.emplace_back(decoded, rank);
    }

    num_base_tokens_ = (uint32_t)(max_base_id + 1);
    const uint32_t total_vocab = num_base_tokens_ + NUM_RESERVED_SPECIAL;
    decoder_.resize(total_vocab);

    /* Size flat open-addressing hash table to ~50% load factor (power of 2) */
    uint32_t cap = 1u;
    while (cap < base_entries.size() * 2u) cap <<= 1;
    hash_table_.assign(cap, HashSlot{});
    hash_mask_ = cap - 1u;
    vocab_arena_.reserve(base_entries.size() * 8u);

    for (const auto& kv : base_entries) {
        const std::string& tok = kv.first;
        const int32_t id = kv.second;
        decoder_[(size_t)id] = tok;

        const uint32_t off = (uint32_t)vocab_arena_.size();
        vocab_arena_.insert(vocab_arena_.end(), tok.begin(), tok.end());
        const uint64_t h = hash_sv64(tok.data(), tok.size());
        uint32_t idx = (uint32_t)h & hash_mask_;
        while (hash_table_[idx].id >= 0) {
            idx = (idx + 1u) & hash_mask_;
        }
        hash_table_[idx].hash   = h;
        hash_table_[idx].offset = off;
        hash_table_[idx].len    = (uint16_t)tok.size();
        hash_table_[idx].id     = id;
    }

    /* Populate special/reserved slots [num_base_tokens_ .. total_vocab - 1] */
    std::unordered_map<int32_t, std::string> known_specials;
    parse_added_tokens_config(config_file, known_specials);

    for (uint32_t tid = num_base_tokens_; tid < total_vocab; ++tid) {
        auto it = known_specials.find((int32_t)tid);
        std::string text = (it != known_specials.end())
                           ? it->second
                           : ("<|reserved_token_" + std::to_string(tid) + "|>");
        decoder_[tid] = text;
        if (!text.empty()) {
            const uint8_t fb = (uint8_t)text[0];
            specials_by_first_[fb].push_back(SpecialEntry{text, (int32_t)tid});
            has_special_first_[fb] = 1u;
        }
        if (text == "<|im_end|>")    { eos_id_ = (int32_t)tid; im_end_id_ = (int32_t)tid; }
        if (text == "<|endoftext|>") { pad_id_ = (int32_t)tid; }
        if (text == "<|im_start|>")  { im_start_id_ = (int32_t)tid; }
        if (text == "<think>")          { think_open_id_ = (int32_t)tid; }
        if (text == "</think>")         { think_close_id_ = (int32_t)tid; }
        if (text == "<tool_call>")      { tool_call_open_id_ = (int32_t)tid; }
        if (text == "</tool_call>")     { tool_call_close_id_ = (int32_t)tid; }
        if (text == "<|vision_start|>") { vision_start_id_ = (int32_t)tid; }
        if (text == "<|vision_end|>")   { vision_end_id_ = (int32_t)tid; }
        if (text == "<|image_pad|>")    { image_pad_id_ = (int32_t)tid; }
    }

    /* Sort each bucket longest-first so longest special token matches first */
    for (int i = 0; i < 256; ++i) {
        auto& vec = specials_by_first_[i];
        std::sort(vec.begin(), vec.end(), [](const SpecialEntry& a, const SpecialEntry& b) {
            return a.text.size() > b.text.size();
        });
    }

    cache_gen_id_ = g_qwen4_tok_gen_counter.fetch_add(1ull, std::memory_order_relaxed);
    loaded_ = true;
    return true;
}

int32_t Qwen4Tokenizer::lookup_piece(std::string_view sv) const {
    if (hash_table_.empty() || sv.size() > 65535u) return -1;
    const uint64_t h = hash_sv64(sv.data(), sv.size());
    uint32_t idx = (uint32_t)h & hash_mask_;
    while (true) {
        const HashSlot& sl = hash_table_[idx];
        if (sl.id < 0) return -1;
        if (sl.hash == h && sl.len == sv.size() &&
            memcmp(vocab_arena_.data() + sl.offset, sv.data(), sv.size()) == 0) {
            return sl.id;
        }
        idx = (idx + 1u) & hash_mask_;
    }
}

void Qwen4Tokenizer::bpe_merge_piece(std::string_view piece, std::vector<int32_t>& out) const {
    if (piece.empty()) return;

    /* O(1) fast path: whole pretoken is directly in vocab */
    int32_t direct = lookup_piece(piece);
    if (direct >= 0) {
        out.push_back(direct);
        return;
    }

    const size_t n = piece.size();
    if (n == 1u) return;

    if (n <= 64u) {
        /* Zero-allocation stack-resident L1-friendly linear scan for pieces <= 64 bytes */
        struct Part {
            uint32_t pos;
            uint32_t rank;
        };
        Part parts[65];
        size_t num_parts = n + 1u;
        auto pair_rank = [&](size_t i) -> uint32_t {
            if (i + 2u >= num_parts) return RANK_INF;
            const int32_t r = lookup_piece(piece.substr(parts[i].pos, parts[i + 2u].pos - parts[i].pos));
            return (r >= 0) ? (uint32_t)r : RANK_INF;
        };
        for (size_t i = 0u; i <= n; ++i) {
            parts[i].pos  = (uint32_t)i;
            parts[i].rank = RANK_INF;
        }
        for (size_t i = 0u; i + 1u < n; ++i) {
            const int32_t r = lookup_piece(piece.substr(i, 2u));
            parts[i].rank = (r >= 0) ? (uint32_t)r : RANK_INF;
        }
        while (num_parts > 2u) {
            uint32_t min_rank = RANK_INF;
            size_t   min_idx  = 0u;
            const size_t lim  = num_parts - 2u;
            for (size_t i = 0u; i < lim; ++i) {
                if (parts[i].rank < min_rank) {
                    min_rank = parts[i].rank;
                    min_idx  = i;
                }
            }
            if (min_rank == RANK_INF) break;
            const size_t tail = num_parts - (min_idx + 2u);
            if (tail > 0u) {
                memmove(&parts[min_idx + 1u], &parts[min_idx + 2u], tail * sizeof(Part));
            }
            --num_parts;
            parts[min_idx].rank = pair_rank(min_idx);
            if (min_idx > 0u) parts[min_idx - 1u].rank = pair_rank(min_idx - 1u);
        }
        for (size_t i = 0u; i + 1u < num_parts; ++i) {
            const int32_t id = lookup_piece(piece.substr(parts[i].pos, parts[i + 1u].pos - parts[i].pos));
            if (id >= 0) out.push_back(id);
        }
        return;
    }

    /* O(n log n) doubly-linked list + versioned min-heap for long pieces (prevents quadratic DoS) */
    std::vector<uint32_t> pos(n), len(n), ver(n, 0u);
    std::vector<int32_t>  prev(n), next(n);
    std::vector<uint8_t>  alive(n, 1u);
    for (size_t i = 0; i < n; ++i) {
        pos[i]  = (uint32_t)i;
        len[i]  = 1u;
        prev[i] = (i == 0u) ? -1 : (int32_t)(i - 1u);
        next[i] = (i + 1u < n) ? (int32_t)(i + 1u) : -1;
    }

    struct MergeCand {
        uint32_t rank;
        uint32_t left;
        uint32_t ver_l;
        uint32_t ver_r;
        bool operator>(const MergeCand& o) const {
            if (rank != o.rank) return rank > o.rank;
            return left > o.left; /* leftmost tie-break matches tiktoken */
        }
    };
    std::priority_queue<MergeCand, std::vector<MergeCand>, std::greater<MergeCand>> pq;

    auto push_pair = [&](int32_t l) {
        if (l < 0 || !alive[(size_t)l]) return;
        const int32_t r = next[(size_t)l];
        if (r < 0 || !alive[(size_t)r]) return;
        const int32_t rk = lookup_piece(piece.substr(pos[(size_t)l], len[(size_t)l] + len[(size_t)r]));
        if (rk >= 0) {
            pq.push(MergeCand{(uint32_t)rk, (uint32_t)l, ver[(size_t)l], ver[(size_t)r]});
        }
    };

    for (size_t i = 0; i + 1u < n; ++i) push_pair((int32_t)i);

    while (!pq.empty()) {
        const MergeCand c = pq.top();
        pq.pop();
        const size_t l = c.left;
        if (!alive[l] || ver[l] != c.ver_l) continue;
        const int32_t ri = next[l];
        if (ri < 0) continue;
        const size_t r = (size_t)ri;
        if (!alive[r] || ver[r] != c.ver_r) continue;

        /* Merge r into l */
        len[l] += len[r];
        ver[l] += 1u;
        alive[r] = 0u;
        const int32_t rn = next[r];
        next[l] = rn;
        if (rn >= 0) prev[(size_t)rn] = (int32_t)l;

        push_pair(prev[l]);
        push_pair((int32_t)l);
    }

    for (int32_t i = 0; i >= 0; i = next[(size_t)i]) {
        if (!alive[(size_t)i]) continue;
        int32_t id = lookup_piece(piece.substr(pos[(size_t)i], len[(size_t)i]));
        if (id >= 0) out.push_back(id);
    }
}

void Qwen4Tokenizer::bpe_merge_piece_cached(std::string_view piece, std::vector<int32_t>& out) const {
    if (piece.empty()) return;
    if (piece.size() > BpePieceCache::MAX_KEY) {
        bpe_merge_piece(piece, out);
        return;
    }
    BpePieceCache& cache = tls_bpe_cache();
    const uint64_t h = hash_sv64(piece.data(), piece.size());
    BpePieceCacheEntry& e = cache.slots[(size_t)(h & BpePieceCache::MASK)];
    if (e.gen_id == cache_gen_id_ && e.hash64 == h && e.key_len == (uint8_t)piece.size() &&
        memcmp(e.key, piece.data(), piece.size()) == 0) {
        out.insert(out.end(), e.toks, e.toks + e.n_toks);
        return;
    }

    const size_t before = out.size();
    bpe_merge_piece(piece, out);
    const size_t emitted = out.size() - before;
    if (emitted > 0u && emitted <= BpePieceCache::MAX_TOKS) {
        e.gen_id  = cache_gen_id_;
        e.hash64  = h;
        e.key_len = (uint8_t)piece.size();
        e.n_toks  = (uint8_t)emitted;
        memcpy(e.key, piece.data(), piece.size());
        memcpy(e.toks, out.data() + before, emitted * sizeof(int32_t));
    }
}

bool Qwen4Tokenizer::encode_ordinary_bounded_impl(std::string_view text, size_t max_tokens,
                                                  bool allow_parallel, bool use_cache,
                                                  std::vector<int32_t>& out) const {
    const char*  base = text.data();
    const size_t len  = text.size();
    if (len == 0u) return true;
    if (max_tokens > 0u && out.size() >= max_tokens) {
        out.resize(max_tokens);
        return false;
    }

    constexpr size_t kParallelMinBytes = 8192u;
    auto& pool = Qwen4BpeThreadPool::instance();
    const uint32_t lanes = pool.num_lanes();

    const bool do_parallel =
        allow_parallel &&
        lanes > 1u &&
        len >= kParallelMinBytes &&
        (max_tokens == 0u || (max_tokens - out.size()) >= 1024u) &&
        qwen4_parallel_bpe_enabled();

    if (!do_parallel) {
        size_t pos = 0u;
        while (pos < len) {
            if (max_tokens > 0u && out.size() >= max_tokens) return false;
            size_t end = next_pretoken(base, len, pos);
            if (end <= pos) end = pos + 1u;
            const std::string_view piece(base + pos, end - pos);
            if (use_cache) bpe_merge_piece_cached(piece, out);
            else           bpe_merge_piece(piece, out);
            if (max_tokens > 0u && out.size() > max_tokens) {
                out.resize(max_tokens);
                return false;
            }
            pos = end;
        }
        return true;
    }

    /* Path A: Find proven regex-invariant split boundaries ('\n' first, then inline ASCII
     * digit / letter->non-letter boundaries for single-line minified JSON) so all worker
     * threads run BOTH pre-tokenization AND BPE encoding in parallel with zero piece-list alloc!
     * Scale worker/chunk count with span size: 2 chunks at 8 KiB (1 worker wakeup), up to 4
     * at 32 KiB, and up to 4x lanes dynamic chunks at >= 64 KiB for big.LITTLE load balancing. */
    const uint32_t want_chunks = (len >= 65536u)
        ? std::min<uint32_t>(lanes * 4u, (uint32_t)(len / 4096u))
        : std::min<uint32_t>(lanes, std::max<uint32_t>(2u, (uint32_t)(len / 8192u)));
    std::vector<size_t> cuts;
    cuts.reserve(want_chunks + 1u);
    cuts.push_back(0u);

    if (want_chunks >= 2u) {
        const bool has_nl = (memchr(base, '\n', len) != nullptr);
        const size_t stride = len / want_chunks;
        for (uint32_t c = 1u; c < want_chunks; ++c) {
            const size_t target = (size_t)c * stride;
            const size_t lo_lim = cuts.back() + 512u;
            const size_t hi_lim = (len > 512u) ? (len - 512u) : 0u;
            if (target <= lo_lim || target >= hi_lim) continue;

            const size_t max_rad = std::min<size_t>(stride / 2u, 65536u);
            size_t found = 0u;
            if (has_nl) {
                for (size_t d = 0u; d <= max_rad; ++d) {
                    if (target + d < hi_lim && is_proven_nl_split(base, len, target + d)) {
                        found = target + d;
                        break;
                    }
                    if (d > 0u && target >= lo_lim + d && is_proven_nl_split(base, len, target - d)) {
                        found = target - d;
                        break;
                    }
                }
            }
            if (found == 0u) {
                const size_t inline_rad = std::min<size_t>(max_rad, 4096u);
                for (size_t d = 0u; d <= inline_rad; ++d) {
                    if (target + d < hi_lim && is_proven_inline_split(base, len, target + d)) {
                        found = target + d;
                        break;
                    }
                    if (d > 0u && target >= lo_lim + d && is_proven_inline_split(base, len, target - d)) {
                        found = target - d;
                        break;
                    }
                }
            }
            if (found > cuts.back()) {
                cuts.push_back(found);
            }
        }
    }
    cuts.push_back(len);

    const uint32_t n_chunks = (uint32_t)(cuts.size() - 1u);
    if (n_chunks >= 2u) {
        std::vector<std::vector<int32_t>> chunk_outs(n_chunks);
        pool.run_parallel(n_chunks, [&](uint32_t ci) {
            const size_t beg  = cuts[ci];
            const size_t clen = cuts[ci + 1u] - beg;
            const char*  cptr = base + beg;
            /* Accumulate into stack-local vector to eliminate cache-line false sharing on chunk_outs[ci]. */
            std::vector<int32_t> local_dst;
            local_dst.reserve(clen / 3u + 64u);
            size_t pos = 0u;
            while (pos < clen) {
                size_t end = next_pretoken(cptr, clen, pos);
                if (end <= pos) end = pos + 1u;
                const std::string_view piece(cptr + pos, end - pos);
                if (use_cache) bpe_merge_piece_cached(piece, local_dst);
                else           bpe_merge_piece(piece, local_dst);
                pos = end;
            }
            chunk_outs[ci] = std::move(local_dst);
        });

        size_t total_add = 0u;
        for (const auto& v : chunk_outs) total_add += v.size();
        if (max_tokens == 0u || out.size() + total_add <= max_tokens) {
            out.reserve(out.size() + total_add);
            for (const auto& v : chunk_outs) {
                out.insert(out.end(), v.begin(), v.end());
            }
            return true;
        }
        for (const auto& v : chunk_outs) {
            const size_t rem = max_tokens - out.size();
            if (v.size() <= rem) {
                out.insert(out.end(), v.begin(), v.end());
            } else {
                out.insert(out.end(), v.begin(), v.begin() + (ptrdiff_t)rem);
                return false;
            }
        }
        return false;
    }

    /* Path B: Single-line / no-newline large span (e.g. minified JSON or continuous CJK):
     * linear pre-tokenization (100% regex-exact) + parallel BPE piece encoding! */
    std::vector<std::string_view> pieces;
    pieces.reserve(len / 4u + 64u);
    {
        size_t pos = 0u;
        while (pos < len) {
            size_t end = next_pretoken(base, len, pos);
            if (end <= pos) end = pos + 1u;
            pieces.emplace_back(base + pos, end - pos);
            pos = end;
        }
    }
    const size_t n_pieces = pieces.size();
    if (n_pieces < 512u) {
        for (const std::string_view piece : pieces) {
            if (max_tokens > 0u && out.size() >= max_tokens) return false;
            if (use_cache) bpe_merge_piece_cached(piece, out);
            else           bpe_merge_piece(piece, out);
            if (max_tokens > 0u && out.size() > max_tokens) {
                out.resize(max_tokens);
                return false;
            }
        }
        return true;
    }

    const uint32_t n_tasks = std::min<uint32_t>(lanes * 2u, (uint32_t)(n_pieces / 256u));
    std::vector<std::vector<int32_t>> task_outs(n_tasks);
    pool.run_parallel(n_tasks, [&](uint32_t ti) {
        const size_t p_beg = (n_pieces * (size_t)ti) / (size_t)n_tasks;
        const size_t p_end = (n_pieces * (size_t)(ti + 1u)) / (size_t)n_tasks;
        std::vector<int32_t> local_dst;
        local_dst.reserve((p_end - p_beg) + 64u);
        for (size_t pi = p_beg; pi < p_end; ++pi) {
            if (use_cache) bpe_merge_piece_cached(pieces[pi], local_dst);
            else           bpe_merge_piece(pieces[pi], local_dst);
        }
        task_outs[ti] = std::move(local_dst);
    });

    size_t total_add = 0u;
    for (const auto& v : task_outs) total_add += v.size();
    if (max_tokens == 0u || out.size() + total_add <= max_tokens) {
        out.reserve(out.size() + total_add);
        for (const auto& v : task_outs) {
            out.insert(out.end(), v.begin(), v.end());
        }
        return true;
    }
    for (const auto& v : task_outs) {
        const size_t rem = max_tokens - out.size();
        if (v.size() <= rem) {
            out.insert(out.end(), v.begin(), v.end());
        } else {
            out.insert(out.end(), v.begin(), v.begin() + (ptrdiff_t)rem);
            return false;
        }
    }
    return false;
}

bool Qwen4Tokenizer::encode_bounded_impl(std::string_view text, bool allow_special, size_t max_tokens,
                                         bool allow_parallel, bool use_cache,
                                         std::vector<int32_t>& out) const {
    if (!loaded_ || text.empty()) return true;
    if (!allow_special) {
        return encode_ordinary_bounded_impl(text, max_tokens, allow_parallel, use_cache, out);
    }

    size_t start = 0u;
    size_t p = 0u;
    const size_t n = text.size();
    const char* raw = text.data();
    while (p < n) {
        if (!has_special_first_[(uint8_t)raw[p]]) {
            ++p;
            continue;
        }
        const auto& bucket = specials_by_first_[(uint8_t)raw[p]];
        int32_t matched_id = -1;
        size_t  matched_len = 0u;
        for (const auto& se : bucket) {
            if (p + se.text.size() <= n &&
                memcmp(raw + p, se.text.data(), se.text.size()) == 0) {
                matched_id  = se.id;
                matched_len = se.text.size();
                break;
            }
        }
        if (matched_id >= 0) {
            if (p > start) {
                if (!encode_ordinary_bounded_impl(text.substr(start, p - start), max_tokens,
                                                  allow_parallel, use_cache, out)) {
                    return false;
                }
            }
            if (max_tokens > 0u && out.size() >= max_tokens) {
                out.resize(max_tokens);
                return false;
            }
            out.push_back(matched_id);
            p += matched_len;
            start = p;
        } else {
            ++p;
        }
    }
    if (start < n) {
        if (!encode_ordinary_bounded_impl(text.substr(start, n - start), max_tokens,
                                          allow_parallel, use_cache, out)) {
            return false;
        }
    }
    return true;
}

bool Qwen4Tokenizer::encode_bounded(std::string_view text, bool allow_special, size_t max_tokens,
                                    std::vector<int32_t>& out) const {
    return encode_bounded_impl(text, allow_special, max_tokens,
                               /*allow_parallel=*/true, /*use_cache=*/true, out);
}

bool Qwen4Tokenizer::encode_bounded_single_thread(std::string_view text, bool allow_special,
                                                  size_t max_tokens,
                                                  std::vector<int32_t>& out) const {
    return encode_bounded_impl(text, allow_special, max_tokens,
                               /*allow_parallel=*/false, /*use_cache=*/false, out);
}

std::vector<int32_t> Qwen4Tokenizer::encode(std::string_view text, bool allow_special) const {
    std::vector<int32_t> out;
    if (!loaded_ || text.empty()) return out;
    out.reserve(text.size() / 3u + 8u);
    encode_bounded(text, allow_special, 0u, out);
    return out;
}

std::vector<int32_t> Qwen4Tokenizer::encode_single_thread(std::string_view text, bool allow_special) const {
    std::vector<int32_t> out;
    if (!loaded_ || text.empty()) return out;
    out.reserve(text.size() / 3u + 8u);
    encode_bounded_single_thread(text, allow_special, 0u, out);
    return out;
}

std::string Qwen4Tokenizer::decode_token_bytes(int32_t token_id) const {
    if (token_id < 0 || (size_t)token_id >= decoder_.size()) return "";
    return decoder_[(size_t)token_id];
}

bool Qwen4Tokenizer::is_special_token(int32_t token_id) const {
    return token_id >= (int32_t)num_base_tokens_ && (size_t)token_id < decoder_.size();
}

std::string Qwen4Tokenizer::decode(const std::vector<int32_t>& token_ids, bool skip_special) const {
    std::string out;
    out.reserve(token_ids.size() * 4u);
    for (int32_t id : token_ids) {
        if (id < 0 || (size_t)id >= decoder_.size()) continue;
        if (skip_special && is_special_token(id)) continue;
        out += decoder_[(size_t)id];
    }
    return out;
}

static inline void append_canonical_seg(std::string& dst, bool allow_sp, std::string_view text) {
    dst.push_back('\x01');
    dst.push_back(allow_sp ? 'P' : 'D');
    char len_buf[32];
    int n = snprintf(len_buf, sizeof(len_buf), "%zu:", text.size());
    if (n > 0) dst.append(len_buf, (size_t)n);
    dst.append(text.data(), text.size());
}

RenderedChat Qwen4Tokenizer::apply_chat_template(
    const std::vector<ChatMessage>& messages,
    const ChatTemplateOptions& opts,
    size_t max_tokens) const
{
    RenderedChat res{};

    /* Resolve reasoning_effort matching Qwen4ChatEncoder.THINKING_MAPPING */
    std::string effort = opts.reasoning_effort;
    if (opts.enable_thinking == 0) {
        effort = "off";
    } else if (effort.empty()) {
        effort = "high";
    }
    const bool thinking_off = (effort == "off");

    auto emit_seg = [&](const std::string& text, bool allow_sp, bool always_frame = false) -> bool {
        if (!text.empty()) {
            if (!encode_bounded(text, allow_sp, max_tokens, res.token_ids)) {
                res.truncated_by_limit = true;
                return false;
            }
        }
        if (!text.empty() || always_frame) {
            append_canonical_seg(res.rendered_bytes, allow_sp, text);
            append_canonical_seg(res.visible_bytes,  allow_sp, text);
        }
        return true;
    };

    auto record_turn_anchor = [&]() {
        const uint32_t tok_off = (uint32_t)res.token_ids.size();
        const uint32_t ren_off = (uint32_t)res.rendered_bytes.size();
        const uint32_t vis_off = (uint32_t)res.visible_bytes.size();
        res.turn_token_offsets.push_back(tok_off);
        res.turn_byte_offsets.push_back(ren_off);
        res.turn_vis_offsets.push_back(vis_off);
        res.rendered_boundaries.push_back(ProtocolBoundary{ren_off, tok_off});
        res.visible_boundaries.push_back(ProtocolBoundary{vis_off, tok_off});
    };

    /* Reorder consecutive role=="tool" runs to match preceding assistant's tool_calls[].id
     * order (exact parity with encoding_qwen4.py:_reorder_tool_results). */
    std::vector<const ChatMessage*> ordered_msgs;
    ordered_msgs.reserve(messages.size());
    {
        std::unordered_map<std::string, size_t> id_index;
        size_t i = 0u, n = messages.size();
        while (i < n) {
            const ChatMessage& m = messages[i];
            if (m.role == "assistant") {
                id_index.clear();
                for (size_t pos = 0u; pos < m.tool_calls.size(); ++pos) {
                    const std::string& cid = m.tool_calls[pos].id;
                    if (!cid.empty() && id_index.find(cid) == id_index.end()) {
                        id_index[cid] = pos + 1u;
                    }
                }
                ordered_msgs.push_back(&m);
                ++i;
                continue;
            }
            if (m.role != "tool") {
                ordered_msgs.push_back(&m);
                ++i;
                continue;
            }
            struct ToolRunItem {
                size_t pos;
                size_t off;
                const ChatMessage* msg;
            };
            std::vector<ToolRunItem> run;
            bool unresolved = false;
            size_t off = 0u;
            while (i < n && messages[i].role == "tool") {
                const ChatMessage& tm = messages[i];
                auto it = tm.tool_call_id.empty() ? id_index.end() : id_index.find(tm.tool_call_id);
                if (it == id_index.end()) {
                    unresolved = true;
                    run.push_back(ToolRunItem{0u, off, &tm});
                } else {
                    run.push_back(ToolRunItem{it->second, off, &tm});
                }
                ++off;
                ++i;
            }
            if (!unresolved) {
                std::stable_sort(run.begin(), run.end(), [](const ToolRunItem& a, const ToolRunItem& b) {
                    if (a.pos != b.pos) return a.pos < b.pos;
                    return a.off < b.off;
                });
            }
            for (const auto& item : run) ordered_msgs.push_back(item.msg);
        }
    }

    /* 1. Leading Qwen4 system turn with reasoning effort instruction (+ optional # Tools block) */
    if (!emit_seg("<|im_start|>system\n", true)) return res;
    if (!emit_seg("Reasoning effort is set to " + effort + ".", false)) return res;
    if (!opts.tools_json.empty()) {
        if (!emit_seg("\n\n", true)) return res;
        if (!emit_seg(
                "# Tools\n\n"
                "You may call one or more functions to assist with the user query.\n\n"
                "You are provided with function signatures within <tools></tools> XML tags:\n"
                "<tools>\n",
                true)) return res;
        for (const auto& tj : opts.tools_json) {
            if (!emit_seg(tj, false)) return res;
            if (!emit_seg("\n", true)) return res;
        }
        if (!emit_seg("</tools>\n\nIf you choose to call a function, use exactly this format:\n", true)) return res;
        if (!emit_seg("<tool_call>\n", true)) return res;
        if (!emit_seg(
                "<function={function-name}>\n"
                "<parameter={parameter-name}>\n"
                "{parameter-value}\n"
                "</parameter>\n"
                "</function>\n",
                false)) return res;
        if (!emit_seg("</tool_call>", true)) return res;
    }
    if (!emit_seg("<|im_end|>\n", true)) return res;
    record_turn_anchor();

    /* Find last user turn index for preserve_thinking == false */
    int last_user = -1;
    if (!opts.preserve_thinking) {
        for (int i = (int)ordered_msgs.size() - 1; i >= 0; --i) {
            if (ordered_msgs[(size_t)i]->role == "user") {
                last_user = i;
                break;
            }
        }
    }

    auto emit_msg_content = [&](const ChatMessage& m) -> bool {
        if (m.parts.empty()) {
            return emit_seg(m.content, false, true);
        }
        for (const auto& part : m.parts) {
            if (part.kind == ChatContentPart::Kind::TEXT) {
                if (!emit_seg(part.text, false, true)) return false;
            } else if (part.kind == ChatContentPart::Kind::IMAGE) {
                const size_t img_toks = 2u + (size_t)part.image.meta.tok_len;
                if (max_tokens > 0u && res.token_ids.size() + img_toks > max_tokens) {
                    res.truncated_by_limit = true;
                    return false;
                }
                res.token_ids.push_back(vision_start_id_);
                ImageSpanPayload span = part.image;
                span.meta.tok_offset = (uint32_t)res.token_ids.size();
                if (span.meta.tok_len > 0u) {
                    res.token_ids.insert(res.token_ids.end(), span.meta.tok_len, image_pad_id_);
                }
                res.token_ids.push_back(vision_end_id_);
                char mbuf[96];
                const int mn = snprintf(mbuf, sizeof(mbuf), "\x01I%u:%016llx:%ux%ux%u",
                                        span.meta.tok_len,
                                        (unsigned long long)span.meta.content_hash,
                                        span.meta.grid_t,
                                        span.meta.grid_h,
                                        span.meta.grid_w);
                if (mn > 0) {
                    res.rendered_bytes.append(mbuf, (size_t)mn);
                    res.visible_bytes.append(mbuf, (size_t)mn);
                }
                res.images.push_back(std::move(span));
            }
        }
        return true;
    };

    /* 2. Render each conversation message with strict anti-injection (data uses allow_special=false).
     * Canonical P/D length framing guarantees protocol delimiters can NEVER collide with user data,
     * and explicit historical reasoning is preserved in visible_bytes so it is never silently ignored. */
    for (size_t i = 0; i < ordered_msgs.size(); ++i) {
        const ChatMessage& m = *ordered_msgs[i];
        std::string role = (m.role == "developer") ? "system" : m.role;
        if (role == "system" || role == "user") {
            if (!emit_seg("<|im_start|>" + role + "\n", true)) return res;
            if (!emit_msg_content(m)) return res;
            if (!emit_seg("<|im_end|>\n", true)) return res;
            record_turn_anchor();
        } else if (role == "tool") {
            if (!emit_seg("<|im_start|>tool\n", true)) return res;
            if (!emit_msg_content(m)) return res;
            if (!emit_seg("\n<|im_end|>\n", true)) return res;
            record_turn_anchor();
        } else if (role == "assistant") {
            std::string trimmed_raw_reasoning = m.has_reasoning ? trim_whitespace(m.reasoning_content) : std::string();
            const bool keep_reasoning = opts.preserve_thinking || ((int)i >= last_user);
            const bool stripped_nonempty_reasoning = !keep_reasoning && !trimmed_raw_reasoning.empty();
            std::string reasoning = keep_reasoning ? trimmed_raw_reasoning : std::string();
            std::string content = trim_whitespace(m.content);
            if (!emit_seg("<|im_start|>assistant\n", true)) return res;
            if (!emit_seg("<think>", true)) return res;
            /* Distinguish omitted reasoning (D0:) from preserve_thinking=false intentionally
             * stripping non-empty historical reasoning (tag 'S' in visible_bytes) so stripped
             * history NEVER restores cached hidden reasoning state! */
            if (stripped_nonempty_reasoning) {
                append_canonical_seg(res.rendered_bytes, false, "");
                res.visible_bytes += "\x01S0:";
            } else {
                if (!emit_seg(reasoning, false, true)) return res;
            }
            if (!emit_seg("</think>", true)) return res;
            if (!emit_seg(content, false, true)) return res;
            for (const auto& tc : m.tool_calls) {
                std::string body;
                if (!tc.raw_xml_override.empty()) {
                    body = tc.raw_xml_override;
                } else {
                    body = "<function=" + tc.name + ">\n";
                    for (const auto& kv : tc.arguments) {
                        body += "<parameter=" + kv.first + ">\n" + kv.second + "\n</parameter>\n";
                    }
                    body += "</function>\n";
                }
                if (!emit_seg("<tool_call>\n", true)) return res;
                if (!emit_seg(body, false)) return res;
                if (!emit_seg("</tool_call>", true)) return res;
            }
            if (!stripped_nonempty_reasoning) {
                /* Record exact protocol boundary strictly BEFORE <|im_end|> so Turn N+1
                 * matches build_completed_turn_visible_key() and keeps exact suffix token_ids! */
                res.visible_boundaries.push_back(ProtocolBoundary{
                    (uint32_t)res.visible_bytes.size(),
                    (uint32_t)res.token_ids.size()
                });
            }
            if (!emit_seg("<|im_end|>", true)) return res;
            if (!emit_seg("\n", true)) return res;
            record_turn_anchor();
        }
    }

    /* 3. Generation prompt */
    if (opts.add_generation_prompt) {
        if (!emit_seg("<|im_start|>assistant\n", true)) return res;
        res.visible_prefix_before_gen = res.visible_bytes;
        if (!emit_seg("<think>", true)) return res;
        if (thinking_off) {
            if (!emit_seg("</think>", true)) return res;
            res.thinking_prefilled_open = false;
        } else {
            res.thinking_prefilled_open = true;
        }
    }

    return res;
}

enum class ParamCloseStatus {
    NONE = 0,
    NEED_MORE,
    CONFIRMED
};

struct ParamCloseMatch {
    ParamCloseStatus status    = ParamCloseStatus::NONE;
    size_t           pos       = std::string::npos;
    size_t           close_len = 0u;
};

/* Bounded lookahead after "\n</parameter>" / "\r\n</parameter>" (or bare "</parameter>" at
 * parameter start): at most 48 ASCII whitespace bytes + 12 bytes for "</tool_call>" = <=60B
 * trailing lookahead window so streaming stays bounded and deterministic across chunk splits. */
static constexpr size_t PARAM_CLOSE_MAX_WS_LOOKAHEAD = 48u;

static inline bool is_ascii_ws(char c) {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n';
}

static ParamCloseMatch find_param_close(const std::string& buf, bool at_param_start, bool is_eof) {
    static constexpr std::string_view kSuccParam = "<parameter=";
    static constexpr std::string_view kSuccFunc  = "</function>";
    static constexpr std::string_view kSuccTool  = "</tool_call>";

    auto starts_with = [](std::string_view sv, std::string_view pfx) -> bool {
        return sv.size() >= pfx.size() && sv.compare(0u, pfx.size(), pfx) == 0;
    };
    auto is_strict_prefix_of = [](std::string_view sv, std::string_view pfx) -> bool {
        return sv.size() < pfx.size() && pfx.compare(0u, sv.size(), sv) == 0;
    };

    size_t search_from = 0u;
    while (search_from < buf.size()) {
        size_t pos  = std::string::npos;
        size_t clen = 0u;

        /* Only allow bare "</parameter>" at offset 0 when NO parameter bytes have been emitted yet
         * (i.e. genuinely empty parameter `<parameter=k>\n</parameter>`), never after streaming chunks! */
        if (search_from == 0u && at_param_start && buf.compare(0u, 12u, "</parameter>") == 0) {
            pos  = 0u;
            clen = 12u;
        } else {
            const size_t p_crlf = buf.find("\r\n</parameter>", search_from);
            const size_t p_lf   = buf.find("\n</parameter>", search_from);
            if (p_crlf != std::string::npos && (p_lf == std::string::npos || p_crlf <= p_lf)) {
                pos  = p_crlf;
                clen = 14u;
            } else if (p_lf != std::string::npos) {
                pos  = p_lf;
                clen = 13u;
            } else {
                break;
            }
        }

        const size_t after = pos + clen;
        size_t ws_end = after;
        while (ws_end < buf.size() && is_ascii_ws(buf[ws_end])) {
            ++ws_end;
        }
        const size_t ws_len = ws_end - after;
        const std::string_view rem(buf.data() + ws_end, buf.size() - ws_end);

        if (ws_len <= PARAM_CLOSE_MAX_WS_LOOKAHEAD) {
            if (starts_with(rem, kSuccParam) || starts_with(rem, kSuccFunc) ||
                starts_with(rem, kSuccTool)  || (is_eof && rem.empty())) {
                return ParamCloseMatch{ParamCloseStatus::CONFIRMED, pos, clen};
            }
            if (!is_eof &&
                (rem.empty() ||
                 is_strict_prefix_of(rem, kSuccParam) ||
                 is_strict_prefix_of(rem, kSuccFunc)  ||
                 is_strict_prefix_of(rem, kSuccTool))) {
                return ParamCloseMatch{ParamCloseStatus::NEED_MORE, pos, clen};
            }
        }

        /* Confirmed literal payload text: continue scanning past this candidate. */
        search_from = pos + clen;
    }

    return ParamCloseMatch{ParamCloseStatus::NONE, std::string::npos, 0u};
}

std::string Qwen4Tokenizer::build_completed_turn_visible_key(
    const std::string& visible_prefix_before_gen,
    const std::vector<int32_t>& generated_tokens,
    bool thinking_prefilled_open) const
{
    if (visible_prefix_before_gen.empty()) return "";
    /* Extract visible content and optional <tool_call>...</tool_call> blocks after </think>,
     * stopping strictly BEFORE <|im_end|> so turn N+1 evaluates <|im_end|>\n cleanly!
     * Mirror StreamTextDecoder's parameter-value awareness so literal <think>, </think>,
     * <tool_call>, </tool_call>, <|im_start|>, or \n</parameter> inside a parameter payload
     * never corrupts in_think or prematurely closes/invalidates the prefix-cache key. */
    enum VkTcState {
        VK_WAIT_FUNC = 0,
        VK_WAIT_PARAM,
        VK_IN_PARAM_VAL,
        VK_WAIT_CLOSE
    };

    bool in_think = thinking_prefilled_open;
    bool in_tc = false;
    bool saw_tc = false;
    VkTcState vk_state = VK_WAIT_FUNC;
    bool vk_param_at_start = false;
    std::string vk_buf;
    std::string lead_body;
    std::string cur_tc_body;
    std::vector<std::string> tc_bodies;

    auto skip_vk_ws = [&]() {
        size_t i = 0u;
        while (i < vk_buf.size() && is_ascii_ws(vk_buf[i])) ++i;
        if (i > 0u) vk_buf.erase(0u, i);
    };

    auto advance_vk = [&]() -> bool {
        while (true) {
            if (vk_state == VK_WAIT_FUNC) {
                skip_vk_ws();
                static constexpr std::string_view kFuncPfx = "<function=";
                if (vk_buf.size() < kFuncPfx.size()) {
                    return kFuncPfx.compare(0u, vk_buf.size(), vk_buf) == 0;
                }
                if (vk_buf.compare(0u, kFuncPfx.size(), kFuncPfx) != 0) return false;
                const size_t gt = vk_buf.find('>', kFuncPfx.size());
                if (gt == std::string::npos) {
                    return vk_buf.find('\n', kFuncPfx.size()) == std::string::npos &&
                           vk_buf.find('\r', kFuncPfx.size()) == std::string::npos;
                }
                if (gt + 1u == vk_buf.size()) return true;
                size_t gt_len = 0u;
                if (vk_buf[gt + 1u] == '\n') {
                    gt_len = 2u;
                } else if (vk_buf[gt + 1u] == '\r') {
                    if (gt + 2u == vk_buf.size()) return true;
                    if (vk_buf[gt + 2u] == '\n') gt_len = 3u;
                }
                if (gt_len == 0u) return false;
                const std::string raw_fn = vk_buf.substr(kFuncPfx.size(), gt - kFuncPfx.size());
                if (raw_fn.find('\n') != std::string::npos || raw_fn.find('\r') != std::string::npos ||
                    raw_fn.find('<') != std::string::npos || trim_whitespace(raw_fn).empty()) {
                    return false;
                }
                vk_buf.erase(0u, gt + gt_len);
                vk_state = VK_WAIT_PARAM;
                continue;
            }

            if (vk_state == VK_WAIT_PARAM) {
                skip_vk_ws();
                static constexpr std::string_view kParamPfx = "<parameter=";
                static constexpr std::string_view kFuncEnd  = "</function>";
                if (vk_buf.size() >= kFuncEnd.size() &&
                    vk_buf.compare(0u, kFuncEnd.size(), kFuncEnd) == 0) {
                    vk_buf.erase(0u, kFuncEnd.size());
                    vk_state = VK_WAIT_CLOSE;
                    continue;
                }
                if (vk_buf.size() < kParamPfx.size()) {
                    const bool p_ok = (kParamPfx.compare(0u, vk_buf.size(), vk_buf) == 0);
                    const size_t flen = std::min(vk_buf.size(), kFuncEnd.size());
                    const bool f_ok = (kFuncEnd.compare(0u, flen, vk_buf, 0u, flen) == 0);
                    return p_ok || f_ok;
                }
                if (vk_buf.compare(0u, kParamPfx.size(), kParamPfx) != 0) return false;
                const size_t gt = vk_buf.find('>', kParamPfx.size());
                if (gt == std::string::npos) {
                    return vk_buf.find('\n', kParamPfx.size()) == std::string::npos &&
                           vk_buf.find('\r', kParamPfx.size()) == std::string::npos;
                }
                if (gt + 1u == vk_buf.size()) return true;
                size_t gt_len = 0u;
                if (vk_buf[gt + 1u] == '\n') {
                    gt_len = 2u;
                } else if (vk_buf[gt + 1u] == '\r') {
                    if (gt + 2u == vk_buf.size()) return true;
                    if (vk_buf[gt + 2u] == '\n') gt_len = 3u;
                }
                if (gt_len == 0u) return false;
                const std::string raw_key = vk_buf.substr(kParamPfx.size(), gt - kParamPfx.size());
                if (raw_key.find('\n') != std::string::npos || raw_key.find('\r') != std::string::npos ||
                    raw_key.find('<') != std::string::npos || trim_whitespace(raw_key).empty()) {
                    return false;
                }
                vk_buf.erase(0u, gt + gt_len);
                vk_param_at_start = true;
                vk_state = VK_IN_PARAM_VAL;
                continue;
            }

            if (vk_state == VK_IN_PARAM_VAL) {
                const ParamCloseMatch m = find_param_close(vk_buf, vk_param_at_start, /*is_eof=*/false);
                if (m.status == ParamCloseStatus::CONFIRMED) {
                    vk_buf.erase(0u, m.pos + m.close_len);
                    vk_param_at_start = false;
                    vk_state = VK_WAIT_PARAM;
                    continue;
                }
                if (m.status == ParamCloseStatus::NEED_MORE) {
                    if (m.pos > 0u) {
                        vk_buf.erase(0u, m.pos);
                        vk_param_at_start = false;
                    }
                    return true;
                }
                constexpr size_t HOLD = 14u;
                if (vk_buf.size() > HOLD) {
                    vk_buf.erase(0u, vk_buf.size() - HOLD);
                    vk_param_at_start = false;
                }
                return true;
            }

            /* VK_WAIT_CLOSE: only optional whitespace is permitted before </tool_call>. */
            skip_vk_ws();
            return vk_buf.empty();
        }
    };

    for (int32_t tid : generated_tokens) {
        if (tid == im_end_id_ || tid == pad_id_) break;
        if (in_tc) {
            if (vk_state == VK_IN_PARAM_VAL) {
                /* Inside an open parameter value: all non-EOS tokens (including literal
                 * <think>, </think>, <tool_call>, </tool_call>, <|im_start|>) are payload text. */
                const std::string piece = decode_token_bytes(tid);
                cur_tc_body += piece;
                vk_buf += piece;
                if (!advance_vk()) return "";
                continue;
            }
            if (tid == think_open_id_ || tid == think_close_id_ || tid == tool_call_open_id_) {
                return "";
            }
            if (tid == tool_call_close_id_) {
                if (vk_state != VK_WAIT_CLOSE || !trim_whitespace(vk_buf).empty()) {
                    return "";
                }
                in_tc = false;
                vk_buf.clear();
                /* Strip single leading \r\n or \n matching P:"<tool_call>\n" + D:body */
                if (cur_tc_body.size() >= 2u && cur_tc_body[0] == '\r' && cur_tc_body[1] == '\n') {
                    cur_tc_body.erase(0, 2u);
                } else if (!cur_tc_body.empty() && cur_tc_body[0] == '\n') {
                    cur_tc_body.erase(0, 1u);
                } else {
                    return "";
                }
                tc_bodies.push_back(std::move(cur_tc_body));
                cur_tc_body.clear();
                continue;
            }
            if (is_special_token(tid)) return "";
            const std::string piece = decode_token_bytes(tid);
            cur_tc_body += piece;
            vk_buf += piece;
            if (!advance_vk()) return "";
            continue;
        }
        if (tid == think_open_id_)  { in_think = true;  continue; }
        if (tid == think_close_id_) { in_think = false; continue; }
        if (in_think) continue;
        if (tid == tool_call_open_id_) {
            in_tc = true;
            saw_tc = true;
            vk_state = VK_WAIT_FUNC;
            vk_param_at_start = false;
            vk_buf.clear();
            cur_tc_body.clear();
            continue;
        }
        if (tid == tool_call_close_id_) {
            return "";
        }
        if (saw_tc) {
            /* Unexpected trailing text after </tool_call> (ignore pure whitespace only if none) */
            std::string piece = decode_token_bytes(tid);
            if (!trim_whitespace(piece).empty()) return "";
        } else {
            lead_body += decode_token_bytes(tid);
        }
    }
    /* If <think> or <tool_call> was never closed (e.g., hit max_tokens), refuse to key */
    if (in_think || in_tc) return "";

    std::string trimmed = trim_whitespace(lead_body);
    std::string out = visible_prefix_before_gen;
    append_canonical_seg(out, true,  "<think>");
    append_canonical_seg(out, false, "");
    append_canonical_seg(out, true,  "</think>");
    append_canonical_seg(out, false, trimmed);
    for (const auto& body : tc_bodies) {
        append_canonical_seg(out, true,  "<tool_call>\n");
        append_canonical_seg(out, false, body);
        append_canonical_seg(out, true,  "</tool_call>");
    }
    return out;
}

/* ============================================================================
 * StreamTextDecoder: Strict RFC 3629 UTF-8 + <think> + Qwen4 Streaming Partial
 * JSON Tool-Call Deltas + Stop Sequences
 * ============================================================================ */

StreamTextDecoder::StreamTextDecoder(const Qwen4Tokenizer* tok,
                                     bool start_in_think,
                                     std::vector<std::string> stop_seqs,
                                     bool skip_special_in_text,
                                     bool split_think,
                                     bool parse_tool_calls,
                                     ToolParamSchemaMap tool_param_types,
                                     uint64_t call_id_seed,
                                     ToolPolicy tool_policy)
    : tok_(tok), in_think_(split_think ? start_in_think : false),
      skip_special_(skip_special_in_text), split_think_(split_think),
      parse_tool_calls_(parse_tool_calls),
      tool_param_types_(std::move(tool_param_types)),
      call_id_seed_(call_id_seed),
      tool_policy_(std::move(tool_policy)),
      stop_seqs_(std::move(stop_seqs))
{
    for (const auto& s : stop_seqs_) {
        if (s.size() > max_stop_len_) max_stop_len_ = s.size();
    }
}

/* Strictly validate RFC 3629 UTF-8 from buf:
 * - Complete valid 1..4-byte sequences are moved to the returned string.
 * - Valid incomplete multi-byte prefix at the tail is held in buf when !flush_all,
 *   or replaced with U+FFFD when flush_all is true.
 * - Any invalid lead/continuation/overlong/surrogate byte is immediately replaced with U+FFFD. */
std::string StreamTextDecoder::extract_valid_utf8(std::string& buf, bool flush_all) {
    std::string out;
    out.reserve(buf.size());
    const size_t n = buf.size();
    size_t i = 0u;
    while (i < n) {
        const uint8_t b0 = (uint8_t)buf[i];
        if (b0 < 0x80u) {
            out.push_back((char)b0);
            ++i;
            continue;
        }
        if (b0 >= 0xC2u && b0 <= 0xDFu) {
            if (i + 1u >= n) {
                if (!flush_all) break;
                out += "\xEF\xBF\xBD";
                i = n;
                break;
            }
            const uint8_t b1 = (uint8_t)buf[i + 1u];
            if ((b1 & 0xC0u) == 0x80u) {
                out.append(buf, i, 2u);
                i += 2u;
            } else {
                out += "\xEF\xBF\xBD";
                ++i;
            }
            continue;
        }
        if (b0 >= 0xE0u && b0 <= 0xEFu) {
            if (i + 1u >= n) {
                if (!flush_all) break;
                out += "\xEF\xBF\xBD";
                i = n;
                break;
            }
            const uint8_t b1 = (uint8_t)buf[i + 1u];
            const bool b1_ok = (b0 == 0xE0u) ? (b1 >= 0xA0u && b1 <= 0xBFu)
                             : (b0 == 0xEDu) ? (b1 >= 0x80u && b1 <= 0x9Fu)
                                             : ((b1 & 0xC0u) == 0x80u);
            if (!b1_ok) {
                out += "\xEF\xBF\xBD";
                ++i;
                continue;
            }
            if (i + 2u >= n) {
                if (!flush_all) break;
                out += "\xEF\xBF\xBD";
                i = n;
                break;
            }
            const uint8_t b2 = (uint8_t)buf[i + 2u];
            if ((b2 & 0xC0u) == 0x80u) {
                out.append(buf, i, 3u);
                i += 3u;
            } else {
                out += "\xEF\xBF\xBD";
                ++i;
            }
            continue;
        }
        if (b0 >= 0xF0u && b0 <= 0xF4u) {
            if (i + 1u >= n) {
                if (!flush_all) break;
                out += "\xEF\xBF\xBD";
                i = n;
                break;
            }
            const uint8_t b1 = (uint8_t)buf[i + 1u];
            const bool b1_ok = (b0 == 0xF0u) ? (b1 >= 0x90u && b1 <= 0xBFu)
                             : (b0 == 0xF4u) ? (b1 >= 0x80u && b1 <= 0x8Fu)
                                             : ((b1 & 0xC0u) == 0x80u);
            if (!b1_ok) {
                out += "\xEF\xBF\xBD";
                ++i;
                continue;
            }
            if (i + 2u >= n) {
                if (!flush_all) break;
                out += "\xEF\xBF\xBD";
                i = n;
                break;
            }
            const uint8_t b2 = (uint8_t)buf[i + 2u];
            if ((b2 & 0xC0u) != 0x80u) {
                out += "\xEF\xBF\xBD";
                ++i;
                continue;
            }
            if (i + 3u >= n) {
                if (!flush_all) break;
                out += "\xEF\xBF\xBD";
                i = n;
                break;
            }
            const uint8_t b3 = (uint8_t)buf[i + 3u];
            if ((b3 & 0xC0u) == 0x80u) {
                out.append(buf, i, 4u);
                i += 4u;
            } else {
                out += "\xEF\xBF\xBD";
                ++i;
            }
            continue;
        }
        /* Invalid lead byte (0x80..0xC1 or 0xF5..0xFF) */
        out += "\xEF\xBF\xBD";
        ++i;
    }
    buf.erase(0, i);
    return out;
}

bool StreamTextDecoder::check_and_flush_buffer(std::string& buf, std::string& out, bool flush_all) {
    if (buf.empty()) return false;
    if (!stop_seqs_.empty()) {
        size_t earliest = std::string::npos;
        for (const auto& st : stop_seqs_) {
            if (st.empty()) continue;
            size_t p = buf.find(st);
            if (p != std::string::npos && p < earliest) earliest = p;
        }
        if (earliest != std::string::npos) {
            out += buf.substr(0, earliest);
            buf.clear();
            return true;
        }
        if (!flush_all && max_stop_len_ > 1u) {
            const size_t hold = max_stop_len_ - 1u;
            if (buf.size() > hold) {
                size_t emit_n = buf.size() - hold;
                /* Do not split a UTF-8 codepoint at emit_n */
                while (emit_n > 0 && (((uint8_t)buf[emit_n] & 0xC0u) == 0x80u)) --emit_n;
                if (emit_n > 0) {
                    out += buf.substr(0, emit_n);
                    buf.erase(0, emit_n);
                }
            }
            return false;
        }
    }
    out += buf;
    buf.clear();
    return false;
}

std::string StreamTextDecoder::lookup_param_type(const std::string& fn, const std::string& key) const {
    auto fit = tool_param_types_.find(fn);
    if (fit == tool_param_types_.end()) return "";
    auto kit = fit->second.find(key);
    if (kit == fit->second.end()) return "";
    return kit->second;
}

std::string StreamTextDecoder::decode_typed_param_json(const std::string& raw, const std::string& schema_type) {
    if (schema_type == "string") return json_escape(raw);
    if (schema_type == "boolean") {
        /* The model often writes Python literals here; these are not valid JSON, so map them before parsing. */
        const size_t b = raw.find_first_not_of(" \t\r\n");
        const size_t e = raw.find_last_not_of(" \t\r\n");
        const std::string lit = (b == std::string::npos) ? "" : raw.substr(b, e - b + 1u);
        if (lit == "True")  return "true";
        if (lit == "False") return "false";
    }
    JsonValue jv;
    if (!JsonParser::parse(raw, jv)) return json_escape(raw);
    if (schema_type == "integer") {
        if (jv.type == JsonValue::NUMBER) {
            if (jv.has_int64) return std::to_string(jv.ival);
            if (jv.has_uint64) return std::to_string(jv.uval);
            if (std::isfinite(jv.nval) && std::floor(jv.nval) == jv.nval &&
                jv.nval >= -9007199254740992.0 && jv.nval <= 9007199254740992.0) {
                return std::to_string((int64_t)jv.nval);
            }
        }
        return json_escape(raw);
    }
    if (schema_type == "number")  return (jv.type == JsonValue::NUMBER) ? jv.to_json(false) : json_escape(raw);
    if (schema_type == "boolean") return (jv.type == JsonValue::BOOL)   ? jv.to_json(false) : json_escape(raw);
    if (schema_type == "object")  return (jv.type == JsonValue::OBJECT) ? jv.to_json(false) : json_escape(raw);
    if (schema_type == "array")   return (jv.type == JsonValue::ARRAY)  ? jv.to_json(false) : json_escape(raw);
    if (schema_type == "null")    return (jv.type == JsonValue::NUL)    ? "null" : json_escape(raw);
    return jv.to_json(false);
}

void StreamTextDecoder::advance_tool_parser(Delta& d, bool closing_tag, bool is_eof) {
    auto emit_arg_delta = [&](const std::string& frag) {
        if (frag.empty()) return;
        tc_cur_args_json_ += frag;
        if (!d.tool_call_deltas.empty() && !d.tool_call_deltas.back().is_open &&
            d.tool_call_deltas.back().index == tc_cur_index_) {
            d.tool_call_deltas.back().arguments_delta += frag;
        } else {
            d.tool_call_deltas.push_back(ToolCallDelta{tc_cur_index_, "", "", frag, false});
        }
    };

    auto skip_newlines = [&]() {
        size_t i = 0u;
        while (i < tc_buf_.size() &&
               (tc_buf_[i] == '\r' || tc_buf_[i] == '\n' || tc_buf_[i] == ' ' || tc_buf_[i] == '\t')) {
            ++i;
        }
        if (i > 0u) tc_buf_.erase(0, i);
    };

    while (true) {
        if (tc_state_ == TC_WAIT_FUNC) {
            skip_newlines();
            const std::string prefix = "<function=";
            if (tc_buf_.size() < prefix.size()) {
                if (prefix.compare(0, tc_buf_.size(), tc_buf_) != 0) {
                    tc_error_ = "Malformed tool call: expected '<function='";
                    tc_state_ = TC_WAIT_CLOSE;
                }
                break;
            }
            if (tc_buf_.compare(0, prefix.size(), prefix) != 0) {
                tc_error_ = "Malformed tool call: expected '<function='";
                tc_state_ = TC_WAIT_CLOSE;
                break;
            }
            size_t gt = tc_buf_.find('>', prefix.size());
            if (gt == std::string::npos) {
                if (tc_buf_.find('\n', prefix.size()) != std::string::npos ||
                    tc_buf_.find('\r', prefix.size()) != std::string::npos) {
                    tc_error_ = "Malformed tool call: unterminated '<function=' header";
                    tc_state_ = TC_WAIT_CLOSE;
                }
                break;
            }
            if (gt + 1u == tc_buf_.size()) break; /* Wait for trailing '\n' or "\r\n" */
            size_t gt_len = 0u;
            if (tc_buf_[gt + 1u] == '\n') {
                gt_len = 2u;
            } else if (tc_buf_[gt + 1u] == '\r') {
                if (gt + 2u == tc_buf_.size()) break;
                if (tc_buf_[gt + 2u] == '\n') gt_len = 3u;
            }
            if (gt_len == 0u) {
                tc_error_ = "Malformed tool call: expected newline after '<function=...>'";
                tc_state_ = TC_WAIT_CLOSE;
                break;
            }
            std::string raw_fn = tc_buf_.substr(prefix.size(), gt - prefix.size());
            if (raw_fn.find('\n') != std::string::npos || raw_fn.find('\r') != std::string::npos ||
                raw_fn.find('<') != std::string::npos) {
                tc_error_ = "Malformed tool call: invalid characters in function name";
                tc_state_ = TC_WAIT_CLOSE;
                break;
            }
            tc_cur_name_ = trim_whitespace(raw_fn);
            tc_buf_.erase(0, gt + gt_len);
            if (tc_cur_name_.empty()) {
                tc_error_ = "Model emitted empty tool function name";
                tc_state_ = TC_WAIT_CLOSE;
                break;
            }
            /* Enforce tool_choice policy BEFORE emitting any opening delta! */
            if (tool_policy_.mode == ToolChoiceMode::NAMED && tc_cur_name_ != tool_policy_.required_name) {
                tc_error_ = "Model attempted disallowed tool '" + tc_cur_name_ +
                            "' (required '" + tool_policy_.required_name + "')";
                tc_state_ = TC_WAIT_CLOSE;
                break;
            }
            if (!tool_policy_.allowed_names.empty() &&
                tool_policy_.allowed_names.find(tc_cur_name_) == tool_policy_.allowed_names.end()) {
                tc_error_ = "Model attempted unknown or disallowed tool '" + tc_cur_name_ + "'";
                tc_state_ = TC_WAIT_CLOSE;
                break;
            }
            tc_cur_index_ = tc_next_index_++;
            tc_cur_id_ = "call_" + std::to_string(call_id_seed_) + "_" + std::to_string(tc_cur_index_);
            tc_param_count_ = 0u;
            tc_opened_ = true;
            tc_closed_ = false;
            tc_cur_args_json_.clear();
            d.tool_call_deltas.push_back(ToolCallDelta{tc_cur_index_, tc_cur_id_, tc_cur_name_, "", true});
            tc_state_ = TC_WAIT_PARAM;
            continue;
        }

        if (tc_state_ == TC_WAIT_PARAM) {
            skip_newlines();
            const std::string p_pfx = "<parameter=";
            const std::string f_end = "</function>";
            if (tc_buf_.size() >= f_end.size() && tc_buf_.compare(0, f_end.size(), f_end) == 0) {
                tc_buf_.erase(0, f_end.size());
                emit_arg_delta(tc_param_count_ == 0u ? "{}" : "}");
                tc_closed_ = true;
                tc_state_ = TC_WAIT_CLOSE;
                break;
            }
            if (tc_buf_.size() < p_pfx.size()) {
                if (p_pfx.compare(0, tc_buf_.size(), tc_buf_) != 0 &&
                    f_end.compare(0, std::min(tc_buf_.size(), f_end.size()), tc_buf_, 0, std::min(tc_buf_.size(), f_end.size())) != 0) {
                    tc_error_ = "Malformed tool call: expected '<parameter=' or '</function>'";
                    tc_state_ = TC_WAIT_CLOSE;
                }
                break;
            }
            if (tc_buf_.compare(0, p_pfx.size(), p_pfx) != 0) {
                tc_error_ = "Malformed tool call: expected '<parameter=' or '</function>'";
                tc_state_ = TC_WAIT_CLOSE;
                break;
            }
            size_t gt = tc_buf_.find('>', p_pfx.size());
            if (gt == std::string::npos) {
                if (tc_buf_.find('\n', p_pfx.size()) != std::string::npos ||
                    tc_buf_.find('\r', p_pfx.size()) != std::string::npos) {
                    tc_error_ = "Malformed tool call: unterminated '<parameter=' header";
                    tc_state_ = TC_WAIT_CLOSE;
                }
                break;
            }
            if (gt + 1u == tc_buf_.size()) break;
            size_t gt_len = 0u;
            if (tc_buf_[gt + 1u] == '\n') {
                gt_len = 2u;
            } else if (tc_buf_[gt + 1u] == '\r') {
                if (gt + 2u == tc_buf_.size()) break;
                if (tc_buf_[gt + 2u] == '\n') gt_len = 3u;
            }
            if (gt_len == 0u) {
                tc_error_ = "Malformed tool call: expected newline after '<parameter=...>'";
                tc_state_ = TC_WAIT_CLOSE;
                break;
            }
            std::string raw_key = tc_buf_.substr(p_pfx.size(), gt - p_pfx.size());
            if (raw_key.find('\n') != std::string::npos || raw_key.find('\r') != std::string::npos ||
                raw_key.find('<') != std::string::npos) {
                tc_error_ = "Malformed tool call: invalid characters in parameter name";
                tc_state_ = TC_WAIT_CLOSE;
                break;
            }
            tc_cur_key_ = trim_whitespace(raw_key);
            tc_buf_.erase(0, gt + gt_len);
            if (tc_cur_key_.empty()) {
                tc_error_ = "Model emitted empty tool parameter name";
                tc_state_ = TC_WAIT_CLOSE;
                break;
            }
            tc_cur_param_type_ = lookup_param_type(tc_cur_name_, tc_cur_key_);

            std::string key_frag = (tc_param_count_ == 0u ? "{" : ",") + json_escape(tc_cur_key_) + ":";
            ++tc_param_count_;
            if (tc_cur_param_type_ == "string") {
                key_frag.push_back('"');
                emit_arg_delta(key_frag);
                tc_param_at_start_ = true;
                tc_state_ = TC_STREAM_STRING_VAL;
            } else {
                emit_arg_delta(key_frag);
                tc_param_at_start_ = true;
                tc_state_ = TC_BUFFER_TYPED_VAL;
            }
            continue;
        }

        if (tc_state_ == TC_STREAM_STRING_VAL) {
            const ParamCloseMatch m = find_param_close(tc_buf_, tc_param_at_start_, is_eof || closing_tag);
            if (m.status == ParamCloseStatus::CONFIRMED) {
                emit_arg_delta(json_escape_inner(std::string_view(tc_buf_.data(), m.pos)) + "\"");
                tc_buf_.erase(0u, m.pos + m.close_len);
                tc_param_at_start_ = false;
                tc_state_ = TC_WAIT_PARAM;
                continue;
            }
            if (m.status == ParamCloseStatus::NEED_MORE) {
                /* Everything strictly before the held candidate close is guaranteed literal payload. */
                if (!closing_tag && !is_eof && m.pos > 0u) {
                    size_t emit_n = m.pos;
                    while (emit_n > 0u && (((uint8_t)tc_buf_[emit_n] & 0xC0u) == 0x80u)) --emit_n;
                    if (emit_n > 0u) {
                        emit_arg_delta(json_escape_inner(std::string_view(tc_buf_.data(), emit_n)));
                        tc_buf_.erase(0u, emit_n);
                        tc_param_at_start_ = false;
                    }
                }
                break;
            }
            /* Stream all bytes safely ahead of the 14-byte "\r\n</parameter>" holdback window! */
            constexpr size_t HOLD = 14u;
            if (!closing_tag && !is_eof && tc_buf_.size() > HOLD) {
                size_t emit_n = tc_buf_.size() - HOLD;
                while (emit_n > 0u && (((uint8_t)tc_buf_[emit_n] & 0xC0u) == 0x80u)) --emit_n;
                if (emit_n > 0u) {
                    emit_arg_delta(json_escape_inner(std::string_view(tc_buf_.data(), emit_n)));
                    tc_buf_.erase(0u, emit_n);
                    tc_param_at_start_ = false;
                }
            }
            break;
        }

        if (tc_state_ == TC_BUFFER_TYPED_VAL) {
            const ParamCloseMatch m = find_param_close(tc_buf_, tc_param_at_start_, is_eof || closing_tag);
            if (m.status == ParamCloseStatus::CONFIRMED) {
                std::string raw_val = tc_buf_.substr(0u, m.pos);
                tc_buf_.erase(0u, m.pos + m.close_len);
                emit_arg_delta(decode_typed_param_json(raw_val, tc_cur_param_type_));
                tc_param_at_start_ = false;
                tc_state_ = TC_WAIT_PARAM;
                continue;
            }
            break;
        }

        break;
    }

    if (closing_tag) {
        /* Require a fully closed <function=...>...</function> call with no trailing garbage
         * and valid JSON arguments; NEVER synthesize valid-looking JSON for incomplete calls! */
        if (tc_error_.empty()) {
            if (!tc_opened_ || !tc_closed_) {
                tc_error_ = "Malformed or incomplete tool call before </tool_call>";
            } else if (!trim_whitespace(tc_buf_).empty()) {
                tc_error_ = "Unexpected trailing content after </function> before </tool_call>";
            } else {
                JsonValue check_jv;
                if (!JsonParser::parse(tc_cur_args_json_, check_jv) || !check_jv.is_object()) {
                    tc_error_ = "Assembled tool call arguments are not a valid JSON object";
                } else {
                    std::string body = tc_raw_body_;
                    if (body.size() >= 2u && body[0] == '\r' && body[1] == '\n') body.erase(0, 2u);
                    else if (!body.empty() && body[0] == '\n') body.erase(0, 1u);
                    completed_calls_.push_back(CompletedToolCall{
                        tc_cur_index_, tc_cur_id_, tc_cur_name_, tc_cur_args_json_, std::move(body)
                    });
                }
            }
        }
        tc_state_ = TC_OUTSIDE;
        tc_buf_.clear();
        tc_raw_body_.clear();
        tc_opened_ = false;
        tc_closed_ = false;
    }
}

StreamTextDecoder::Delta StreamTextDecoder::push_token(int32_t token_id) {
    Delta d{};
    if (!tok_) return d;

    /* Inside an open XML parameter value, treat every non-EOS token — including literal
     * <think>, </think>, <tool_call>, </tool_call>, <|im_start|>, etc. — as raw parameter
     * payload bytes rather than aborting, toggling in_think_, or prematurely closing the call.
     * Only true EOS (<|im_end|> / <|endoftext|>) or a confirmed </parameter> -> </function> ->
     * </tool_call> sequence exits the tool call. */
    if (parse_tool_calls_ && in_param_value()) {
        if (token_id == tok_->eos_id() || token_id == tok_->im_end_id() || token_id == tok_->pad_id()) {
            tc_error_ = "Unexpected EOS token inside an open tool call";
            return d;
        }
        utf8_buf_ += tok_->decode_token_bytes(token_id);
        std::string valid_str = extract_valid_utf8(utf8_buf_, false);
        if (valid_str.empty()) return d;
        tc_buf_ += valid_str;
        tc_raw_body_ += valid_str;
        advance_tool_parser(d, /*closing_tag=*/false, /*is_eof=*/false);
        return d;
    }

    if (split_think_) {
        if (token_id == tok_->think_open_id()) {
            if (parse_tool_calls_ && tc_state_ != TC_OUTSIDE) {
                tc_error_ = "Unexpected <think> token inside an open tool call";
                return d;
            }
            if (!utf8_buf_.empty()) {
                (in_think_ ? pending_reasoning_ : pending_content_) += extract_valid_utf8(utf8_buf_, true);
            }
            in_think_ = true;
            return d;
        }
        if (token_id == tok_->think_close_id()) {
            if (parse_tool_calls_ && tc_state_ != TC_OUTSIDE) {
                tc_error_ = "Unexpected </think> token inside an open tool call";
                return d;
            }
            if (!utf8_buf_.empty()) {
                pending_reasoning_ += extract_valid_utf8(utf8_buf_, true);
            }
            d.reasoning += pending_reasoning_;
            pending_reasoning_.clear();
            in_think_ = false;
            return d;
        }
    }

    if (parse_tool_calls_ && !(split_think_ && in_think_)) {
        if (token_id == tok_->tool_call_open_id()) {
            if (tc_state_ != TC_OUTSIDE) {
                tc_error_ = "Nested <tool_call> inside an unclosed tool call";
                return d;
            }
            if (!utf8_buf_.empty()) {
                pending_content_ += extract_valid_utf8(utf8_buf_, true);
            }
            if (!pending_content_.empty()) {
                d.hit_stop = check_and_flush_buffer(pending_content_, d.content, true);
                if (d.hit_stop) return d;
            }
            tc_state_ = TC_WAIT_FUNC;
            tc_buf_.clear();
            tc_raw_body_.clear();
            tc_opened_ = false;
            tc_closed_ = false;
            return d;
        }
        if (token_id == tok_->tool_call_close_id()) {
            if (tc_state_ == TC_OUTSIDE) {
                tc_error_ = "Unexpected </tool_call> without matching <tool_call>";
                return d;
            }
            if (!utf8_buf_.empty()) {
                std::string tail = extract_valid_utf8(utf8_buf_, true);
                tc_buf_ += tail;
                tc_raw_body_ += tail;
            }
            advance_tool_parser(d, true);
            return d;
        }
    }

    if (parse_tool_calls_ && tc_state_ != TC_OUTSIDE && tok_->is_special_token(token_id)) {
        tc_error_ = "Unexpected special token inside an open tool call";
        return d;
    }

    if (skip_special_ && tok_->is_special_token(token_id)) {
        return d;
    }

    utf8_buf_ += tok_->decode_token_bytes(token_id);
    std::string valid_str = extract_valid_utf8(utf8_buf_, false);
    if (valid_str.empty()) return d;

    if (parse_tool_calls_ && tc_state_ != TC_OUTSIDE) {
        tc_buf_ += valid_str;
        tc_raw_body_ += valid_str;
        advance_tool_parser(d, false);
        return d;
    }

    if (split_think_ && in_think_) {
        pending_reasoning_ += valid_str;
        size_t tc = pending_reasoning_.find("</think>");
        if (tc != std::string::npos) {
            std::string before = pending_reasoning_.substr(0, tc);
            std::string after  = pending_reasoning_.substr(tc + 8u);
            pending_reasoning_.clear();
            d.reasoning += before;
            in_think_ = false;
            pending_content_ += after;
            d.hit_stop = check_and_flush_buffer(pending_content_, d.content, false);
        } else {
            /* Hold up to 7 bytes for literal "</think>" boundary */
            if (pending_reasoning_.size() > 7u) {
                size_t emit_n = pending_reasoning_.size() - 7u;
                while (emit_n > 0 && (((uint8_t)pending_reasoning_[emit_n] & 0xC0u) == 0x80u)) --emit_n;
                if (emit_n > 0) {
                    d.reasoning += pending_reasoning_.substr(0, emit_n);
                    pending_reasoning_.erase(0, emit_n);
                }
            }
        }
    } else {
        pending_content_ += valid_str;
        d.hit_stop = check_and_flush_buffer(pending_content_, d.content, false);
    }
    return d;
}

StreamTextDecoder::Delta StreamTextDecoder::finish() {
    Delta d{};
    if (!utf8_buf_.empty()) {
        std::string tail = extract_valid_utf8(utf8_buf_, true);
        if (parse_tool_calls_ && tc_state_ != TC_OUTSIDE) {
            tc_buf_ += tail;
            tc_raw_body_ += tail;
        } else {
            ((split_think_ && in_think_) ? pending_reasoning_ : pending_content_) += tail;
        }
    }
    if (parse_tool_calls_ && tc_state_ != TC_OUTSIDE) {
        advance_tool_parser(d, /*closing_tag=*/false, /*is_eof=*/true);
        /* Generation ended before </tool_call>: fail explicitly rather than emitting a half-closed call! */
        if (tc_error_.empty()) {
            tc_error_ = "Generation ended inside an incomplete tool call";
        }
        tc_state_ = TC_OUTSIDE;
        tc_buf_.clear();
        tc_raw_body_.clear();
        tc_opened_ = false;
        tc_closed_ = false;
    }
    if (!pending_reasoning_.empty()) {
        d.reasoning += pending_reasoning_;
        pending_reasoning_.clear();
    }
    if (!pending_content_.empty()) {
        d.hit_stop = check_and_flush_buffer(pending_content_, d.content, true);
    }
    return d;
}

std::string Qwen4Tokenizer::summary_info() const {
    char buf[160];
    snprintf(buf, sizeof(buf), "vocab=%u, eos=%d, think=%d/%d, tool_call=%d/%d",
             vocab_size(), eos_id(),
             think_open_id(), think_close_id(),
             tool_call_open_id(), tool_call_close_id());
    return std::string(buf);
}

void Qwen4Tokenizer::annotate_jinja_render(RenderedChat& rendered) const {
    rendered.thinking_prefilled_open =
        (!rendered.token_ids.empty() && rendered.token_ids.back() == think_open_id_);
    for (size_t i = 1u; i < rendered.token_ids.size(); ++i) {
        if (rendered.token_ids[i] == im_start_id_) {
            rendered.turn_token_offsets.push_back((uint32_t)i);
        }
    }
}

std::unique_ptr<SparklesStreamDecoder> Qwen4Tokenizer::create_stream_decoder(
    const StreamDecoderOptions& opts) const
{
    return std::make_unique<StreamTextDecoder>(
        this,
        opts.start_in_think,
        opts.stop_seqs,
        opts.skip_special_in_text,
        opts.split_think,
        opts.parse_tool_calls,
        opts.tool_param_types,
        opts.call_id_seed,
        opts.tool_policy);
}

} /* namespace sparkles */
