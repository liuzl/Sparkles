/*
 * Sparkles Serving Engine — Lightweight OpenAI-Compatible HTTP/1.1 & SSE Server
 * for bespoke SM121 CUDA model backends on NVIDIA DGX Spark (GB10, sm_121a).
 *
 * Zero heavy external dependencies (pure POSIX sockets + bounded C++17 worker pool).
 * Model-agnostic outer serving shell operating strictly through SparklesBackend,
 * SparklesTokenizer, and BackendRegistry (--arch <auto|qwen4|...>).
 *
 * Endpoints:
 *   - GET  /health
 *   - GET  /v1/models
 *   - POST /v1/chat/completions  (streaming SSE + non-streaming, reasoning separation,
 *                                 stop sequences, GPU radix sampling, cached_tokens)
 *   - POST /v1/completions       (streaming SSE + non-streaming, raw non-chat decode)
 *   - POST /v1/messages          (Anthropic Messages API: streaming SSE + non-streaming,
 *                                 thinking blocks, tool_use/tool_result, cache_read_input_tokens)
 *   - POST /v1/responses         (OpenAI Responses API: streaming SSE + non-streaming,
 *                                 function calling, previous_response_id continuations)
 *   - POST /tokenize             (vLLM-compatible pure-CPU tokenization for raw prompt or chat messages)
 */

#include "core/json_schema_grammar.h"
#include "core/sparkles_backend.h"
#include "core/sparkles_cpu_affinity.h"
#include "core/sparkles_image.h"
#include "core/sparkles_registry.h"
#include "core/sparkles_tokenizer.h"
#include "sparkles_jinja.h"
#include "sparkles_json.h"
#include "sparkles_protocol_adapters.h"
#include "cli/osc7577.h"
#include "sparkles_scheduler.h"
#include "clef_lane.h"
#if SPARKLES_ENABLE_CLEF
#include "models/qwen4/qwen4_backend.h"
#endif

#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/epoll.h>
#include <sys/eventfd.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <deque>
#include <fstream>
#include <limits>
#include <list>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#ifndef SPARKLES_VERSION_STR
#define SPARKLES_VERSION_STR "dev"
#endif
#ifndef SPARKLES_COMMIT_STR
#define SPARKLES_COMMIT_STR "unknown"
#endif
#ifndef SPARKLES_CUDA_VERSION_STR
#define SPARKLES_CUDA_VERSION_STR "unknown"
#endif

using namespace sparkles;

namespace {

static std::atomic<bool> g_shutdown{false};
static std::atomic<int>  g_shutdown_signal{0};
static std::atomic<uint64_t> g_cmpl_counter{1ull};

static void signal_handler(int sig) {
    int expected = 0;
    g_shutdown_signal.compare_exchange_strong(expected, sig, std::memory_order_acq_rel);
    g_shutdown.store(true, std::memory_order_release);
}

/* RAII guard for OSC 7577 Program Resume Protocol on TTY-attached server runs.
 * Strictly no-op when neither stdout nor stderr is a TTY or OSC7577_TOKEN is
 * unset/empty. Preserves the resume record across SIGTERM/SIGHUP/crash per
 * OSC 7577 spec, and clears it on user Ctrl-C (SIGINT) or early startup error. */
class Osc7577ServerGuard {
public:
    Osc7577ServerGuard() {
        int tty_fd = isatty(STDOUT_FILENO) ? STDOUT_FILENO
                   : (isatty(STDERR_FILENO) ? STDERR_FILENO : -1);
        osc7577_session_init(&sess_, tty_fd, /*strip_env=*/true);
        const char* rep = getenv(OSC7577_ENV_REPORTED);
        if (rep && rep[0] == '1') {
            inherited_ = true;
            if (sess_.active) {
                sess_.reported = true;
            }
        }
        unsetenv(OSC7577_ENV_REPORTED);
    }

    ~Osc7577ServerGuard() {
        if (!clean_shutdown_ && !serving_ && sess_.reported) {
            (void)osc7577_session_clear(&sess_);
        }
        osc7577_session_destroy(&sess_);
    }

    void on_listening(int argc, char** argv) {
        serving_ = true;
        if (!sess_.active || inherited_ || argc < 1 || !argv) {
            return;
        }
        char exe_buf[4096];
        if (osc7577_resolve_exe(argv[0], exe_buf, sizeof(exe_buf)) != OSC7577_OK) {
            return;
        }
        if (argc > OSC7577_MAX_ARGV) {
            return;
        }
        const char* resume_argv[OSC7577_MAX_ARGV];
        resume_argv[0] = exe_buf;
        for (int i = 1; i < argc; ++i) {
            resume_argv[i] = argv[i];
        }
        char cwd_buf[4096];
        const char* cwd = getcwd(cwd_buf, sizeof(cwd_buf));
        (void)osc7577_session_report(&sess_, resume_argv, argc, cwd);
    }

    void on_shutdown(int sig) {
        clean_shutdown_ = true;
        /* Per OSC 7577 spec: emit clear=1 on user-initiated SIGINT (Ctrl-C),
         * and MUST NOT emit clear=1 on SIGTERM / SIGHUP (terminal/OS ending). */
        if (sig == SIGINT) {
            (void)osc7577_session_clear(&sess_);
        }
    }

private:
    Osc7577Session sess_{};
    bool inherited_{false};
    bool serving_{false};
    bool clean_shutdown_{false};
};

static int64_t unix_timestamp() {
    return (int64_t)time(nullptr);
}

static double mono_sec_now() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

/* Bounded thread-safe replay cache mapping tool_call_id -> exact generated XML body
 * (bounded by BOTH entry count and total memory bytes, verified against function name +
 * canonical arguments JSON, and budget-checked BEFORE copying into a request!). */
class ToolReplayCache {
public:
    explicit ToolReplayCache(size_t max_entries = 4096u,
                             size_t max_total_bytes = 16u * 1024u * 1024u,
                             size_t max_entry_bytes = 1u * 1024u * 1024u)
        : max_entries_(max_entries),
          max_total_bytes_(max_total_bytes),
          max_entry_bytes_(max_entry_bytes) {}

    void put(const std::string& call_id, const std::string& name,
             const std::string& canonical_args_json, const std::string& raw_xml_body) {
        if (call_id.empty() || raw_xml_body.empty()) return;
        const size_t ebytes = call_id.size() + name.size() + canonical_args_json.size() + raw_xml_body.size();
        if (ebytes > max_entry_bytes_ || ebytes > max_total_bytes_) return;

        std::lock_guard<std::mutex> lk(mu_);
        auto it = map_.find(call_id);
        if (it != map_.end()) {
            total_bytes_ -= it->second.bytes;
            order_.erase(it->second.order_it);
            map_.erase(it);
        }
        while ((order_.size() >= max_entries_ || total_bytes_ + ebytes > max_total_bytes_) && !order_.empty()) {
            auto oit = map_.find(order_.front());
            if (oit != map_.end()) {
                total_bytes_ -= oit->second.bytes;
                map_.erase(oit);
            }
            order_.pop_front();
        }
        order_.push_back(call_id);
        auto oit = std::prev(order_.end());
        map_.emplace(call_id, Entry{name, canonical_args_json, raw_xml_body, ebytes, oit});
        total_bytes_ += ebytes;
    }

    /* Check remaining request byte budget BEFORE copying raw XML out of the cache.
     * Sets budget_exceeded=true if the matching entry would exceed remaining_bytes. */
    bool lookup_bounded(const std::string& call_id, const std::string& name,
                        const std::string& canonical_args_json,
                        size_t remaining_bytes,
                        std::string& out_xml,
                        bool& budget_exceeded) const {
        budget_exceeded = false;
        out_xml.clear();
        if (call_id.empty()) return false;
        std::lock_guard<std::mutex> lk(mu_);
        auto it = map_.find(call_id);
        if (it == map_.end()) return false;
        if (it->second.name != name || it->second.canonical_args_json != canonical_args_json) return false;
        if (it->second.raw_xml_body.size() > remaining_bytes) {
            budget_exceeded = true;
            return false;
        }
        out_xml = it->second.raw_xml_body;
        return true;
    }

private:
    struct Entry {
        std::string name;
        std::string canonical_args_json;
        std::string raw_xml_body;
        size_t      bytes = 0u;
        std::list<std::string>::iterator order_it;
    };
    size_t max_entries_;
    size_t max_total_bytes_;
    size_t max_entry_bytes_;
    size_t total_bytes_ = 0u;
    mutable std::mutex mu_;
    std::list<std::string> order_;
    std::unordered_map<std::string, Entry> map_;
};

class AsyncSseWorker;

struct ServerContext {
    joint::Lane* decisions = nullptr;
    SparklesBackend*                 backend             = nullptr;
    SparklesScheduler*               scheduler           = nullptr;
    SparklesTokenizer*               tokenizer           = nullptr;
    ToolReplayCache*                 tool_cache          = nullptr;
    proto::ResponseContinuationStore* resp_store         = nullptr;
    AsyncSseWorker*                  sse_worker          = nullptr;
    const JinjaTemplate*             jinja_tpl           = nullptr;
    bool                             use_jinja           = false;
    bool                             qwen4_card_defaults = false;
    std::string                      model_name;
    std::string                      pcore_affinity      = "homogeneous";
    int64_t                          created_ts          = 0;
    SteeringParams                   default_steering{};
    struct SteeringAlias {
        std::string alias;
        std::string vector_name;
        float       proj_scale  = 0.0f;
        float       add_scale   = 0.0f;
        bool        decode_only = false;
    };
    std::vector<SteeringAlias>       steering_aliases;
    /* Runtime identity / telemetry metadata (Wave 1B monitoring CLI) */
    std::string                      host;
    int                              port        = 0;
    int                              pid         = 0;
    std::string                      session_id;
    int                              max_queue   = 256;
};

static void append_json_escaped(std::string& out, std::string_view s) {
    out.push_back('"');
    size_t start = 0u;
    for (size_t i = 0u; i < s.size(); ++i) {
        const unsigned char c = (unsigned char)s[i];
        if (c >= 0x20u && c != '"' && c != '\\') continue;
        if (i > start) out.append(s.data() + start, i - start);
        switch (c) {
            case '"':  out.append("\\\"", 2u); break;
            case '\\': out.append("\\\\", 2u); break;
            case '\b': out.append("\\b", 2u);  break;
            case '\f': out.append("\\f", 2u);  break;
            case '\n': out.append("\\n", 2u);  break;
            case '\r': out.append("\\r", 2u);  break;
            case '\t': out.append("\\t", 2u);  break;
            default: {
                char buf[8];
                snprintf(buf, sizeof(buf), "\\u%04x", (unsigned)c);
                out.append(buf, 6u);
                break;
            }
        }
        start = i + 1u;
    }
    if (start < s.size()) out.append(s.data() + start, s.size() - start);
    out.push_back('"');
}

static void append_u32(std::string& out, uint32_t v) {
    char buf[16];
    const int n = snprintf(buf, sizeof(buf), "%u", v);
    if (n > 0) out.append(buf, (size_t)n);
}

static std::string sanitize_utf8_for_json(std::string_view raw) {
    std::string out;
    out.reserve(raw.size());
    const size_t n = raw.size();
    size_t i = 0u;
    while (i < n) {
        const unsigned char c = (unsigned char)raw[i];
        if (c < 0x80u) {
            out.push_back((char)c);
            ++i;
        } else if ((c & 0xE0u) == 0xC0u && i + 1u < n) {
            const unsigned char c1 = (unsigned char)raw[i + 1u];
            if ((c1 & 0xC0u) == 0x80u && c >= 0xC2u) {
                out.append(raw.data() + i, 2u);
                i += 2u;
            } else {
                out.append("\xEF\xBF\xBD", 3u);
                ++i;
            }
        } else if ((c & 0xF0u) == 0xE0u && i + 2u < n) {
            const unsigned char c1 = (unsigned char)raw[i + 1u];
            const unsigned char c2 = (unsigned char)raw[i + 2u];
            const bool valid = ((c1 & 0xC0u) == 0x80u) && ((c2 & 0xC0u) == 0x80u) &&
                               !(c == 0xE0u && c1 < 0xA0u) &&
                               !(c == 0xEDu && c1 >= 0xA0u);
            if (valid) {
                out.append(raw.data() + i, 3u);
                i += 3u;
            } else {
                out.append("\xEF\xBF\xBD", 3u);
                ++i;
            }
        } else if ((c & 0xF8u) == 0xF0u && i + 3u < n) {
            const unsigned char c1 = (unsigned char)raw[i + 1u];
            const unsigned char c2 = (unsigned char)raw[i + 2u];
            const unsigned char c3 = (unsigned char)raw[i + 3u];
            const bool valid = ((c1 & 0xC0u) == 0x80u) && ((c2 & 0xC0u) == 0x80u) &&
                               ((c3 & 0xC0u) == 0x80u) &&
                               !(c == 0xF0u && c1 < 0x90u) &&
                               !(c == 0xF4u && c1 >= 0x90u) &&
                               (c <= 0xF4u);
            if (valid) {
                out.append(raw.data() + i, 4u);
                i += 4u;
            } else {
                out.append("\xEF\xBF\xBD", 3u);
                ++i;
            }
        } else {
            out.append("\xEF\xBF\xBD", 3u);
            ++i;
        }
    }
    return out;
}

static size_t utf8_codepoint_len(std::string_view s) {
    size_t cnt = 0u;
    for (unsigned char c : s) {
        if ((c & 0xC0u) != 0x80u) ++cnt;
    }
    return cnt;
}

static void append_json_logprob_or_null(std::string& out, float lp) {
    if (!std::isfinite(lp)) {
        out.append("null", 4u);
        return;
    }
    if (lp == 0.0f) lp = 0.0f; /* normalize -0.0f -> 0.0f */
    char buf[32];
    const int n = snprintf(buf, sizeof(buf), "%.7g", (double)lp);
    if (n > 0) out.append(buf, (size_t)n);
    else       out.append("0", 1u);
}

static void append_usage_json(std::string& out, uint32_t prompt_toks, uint32_t comp_toks,
                              uint32_t cached_toks, uint32_t reasoning_toks = 0u,
                              bool include_completion_details = false) {
    const uint32_t clamped_reasoning = std::min(reasoning_toks, comp_toks);
    out.append("{\"prompt_tokens\":");
    append_u32(out, prompt_toks);
    out.append(",\"completion_tokens\":");
    append_u32(out, comp_toks);
    out.append(",\"total_tokens\":");
    append_u32(out, prompt_toks + comp_toks);
    out.append(",\"prompt_tokens_details\":{\"cached_tokens\":");
    append_u32(out, cached_toks);
    out.append("}");
    if (include_completion_details) {
        out.append(",\"completion_tokens_details\":{\"reasoning_tokens\":");
        append_u32(out, clamped_reasoning);
        out.append("}");
    }
    out.append("}");
}

static const char* finish_code_to_str(FinishCode c) {
    switch (c) {
        case FinishCode::STOP:       return "stop";
        case FinishCode::LENGTH:     return "length";
        case FinishCode::CANCELLED:  return "cancelled";
        case FinishCode::ERROR:      return "error";
        case FinishCode::OVERLOADED: return "overloaded";
        default:                     return "stop";
    }
}

static constexpr const char SSE_HTTP_HEADERS[] =
    "HTTP/1.1 200 OK\r\n"
    "Content-Type: text/event-stream\r\n"
    "Cache-Control: no-cache\r\n"
    "X-Accel-Buffering: no\r\n"
    "Access-Control-Allow-Origin: *\r\n"
    "Connection: close\r\n\r\n";

enum class SseProtocol : uint8_t {
    OPENAI_CHAT = 0,
    OPENAI_COMPLETIONS,
    ANTHROPIC_MESSAGES,
    OPENAI_RESPONSES,
    GEMINI_GENERATE
};

struct SseConnection {
    static constexpr size_t MAX_OUT_BUF_BYTES       = 256u * 1024u;
    static constexpr double WRITE_STALL_TIMEOUT_SEC = 15.0;

    int                                fd = -1;
    SseProtocol                        proto = SseProtocol::OPENAI_CHAT;
    std::shared_ptr<RequestHandle>         handle;
    std::unique_ptr<SparklesStreamDecoder> decoder;
    ToolReplayCache*                   tool_cache = nullptr;
    ToolChoiceMode                     req_tool_mode = ToolChoiceMode::NONE;

    /* Pre-formatted static chunk prefix (eliminates per-token ostringstream & json_escape!) */
    std::string                        chunk_prefix;
    proto::AnthropicSseState           anthropic{};
    proto::ResponsesSseState           responses{};
    proto::GeminiSseState              gemini{};
    uint32_t                           prompt_toks    = 0u;
    uint32_t                           cached_toks    = 0u;
    uint32_t                           comp_toks      = 0u;
    uint32_t                           reasoning_toks = 0u;
    std::string                        finish_reason = "stop";
    bool                               had_error = false;
    std::string                        err_msg = "Generation failed";

    bool                               stream_finished = false;
    bool                               epoll_out_armed = false;
    double                             last_write_ok_ts = 0.0;
    std::string                        out_buf;
    size_t                             out_off = 0u;

    size_t pending_bytes() const {
        return (out_buf.size() > out_off) ? (out_buf.size() - out_off) : 0u;
    }
};

/* Dedicated epoll + eventfd Async SSE Formatting & Socket-Write Worker Thread:
 * Offloads StreamTextDecoder detokenization, SSE JSON serialization, and non-blocking
 * TCP send() syscalls off the HTTP worker pool & GPU scheduler loop with coalesced
 * wakeups, bounded per-connection write backpressure, and instant disconnect cleanup. */
class AsyncSseWorker {
public:
    explicit AsyncSseWorker(std::vector<int> pin_cpus = {})
        : pin_cpus_(std::move(pin_cpus))
    {
        epoll_fd_ = epoll_create1(EPOLL_CLOEXEC);
        wakeup_   = std::make_shared<EventWakeup>();
        wakeup_->event_fd = eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
        if (epoll_fd_ >= 0 && wakeup_->event_fd >= 0) {
            struct epoll_event ev{};
            ev.events  = EPOLLIN;
            ev.data.fd = wakeup_->event_fd;
            epoll_ctl(epoll_fd_, EPOLL_CTL_ADD, wakeup_->event_fd, &ev);
        }
        worker_ = std::thread([this]() { worker_main(); });
    }

    ~AsyncSseWorker() {
        begin_shutdown();
        join();
    }

    std::shared_ptr<EventWakeup> wakeup() const { return wakeup_; }

    /* Transfer exclusive ownership of conn->fd to the async SSE I/O thread.
     * Returns false ONLY if server is shutting down (caller retains ownership and closes fd). */
    bool adopt(std::unique_ptr<SseConnection>& conn) {
        if (!conn || conn->fd < 0 || epoll_fd_ < 0 || wakeup_->event_fd < 0) return false;
        {
            std::lock_guard<std::mutex> lk(pending_mu_);
            if (stopping_.load(std::memory_order_acquire) || g_shutdown.load(std::memory_order_acquire)) return false;
            pending_add_.push_back(std::move(conn));
            has_pending_add_.store(true, std::memory_order_release);
        }
        wakeup_->signal();
        return true;
    }

    void begin_shutdown() {
        {
            std::lock_guard<std::mutex> lk(pending_mu_);
            stopping_.store(true, std::memory_order_release);
        }
        if (wakeup_) wakeup_->signal();
    }

    void join() {
        if (worker_.joinable()) worker_.join();
        if (wakeup_ && wakeup_->event_fd >= 0) {
            close(wakeup_->event_fd);
            wakeup_->event_fd = -1;
        }
        if (epoll_fd_ >= 0) {
            close(epoll_fd_);
            epoll_fd_ = -1;
        }
    }

private:
    static void append_chat_delta(SseConnection& c, const StreamDelta& d) {
        if (!d.reasoning.empty() || !d.content.empty()) {
            c.out_buf.append(c.chunk_prefix);
            bool first_f = true;
            if (!d.reasoning.empty()) {
                c.out_buf.append("\"reasoning_content\":");
                append_json_escaped(c.out_buf, d.reasoning);
                first_f = false;
            }
            if (!d.content.empty()) {
                if (!first_f) c.out_buf.push_back(',');
                c.out_buf.append("\"content\":");
                append_json_escaped(c.out_buf, d.content);
            }
            c.out_buf.append("},\"finish_reason\":null}]}\n\n");
        }
        for (const auto& tcd : d.tool_call_deltas) {
            c.out_buf.append(c.chunk_prefix);
            c.out_buf.append("\"tool_calls\":[{\"index\":");
            append_u32(c.out_buf, tcd.index);
            if (tcd.is_open) {
                c.out_buf.append(",\"id\":");
                append_json_escaped(c.out_buf, tcd.id);
                c.out_buf.append(",\"type\":\"function\",\"function\":{\"name\":");
                append_json_escaped(c.out_buf, tcd.name);
                c.out_buf.append(",\"arguments\":");
                append_json_escaped(c.out_buf, tcd.arguments_delta);
                c.out_buf.push_back('}');
            } else {
                c.out_buf.append(",\"function\":{\"arguments\":");
                append_json_escaped(c.out_buf, tcd.arguments_delta);
                c.out_buf.push_back('}');
            }
            c.out_buf.append("}]},\"finish_reason\":null}]}\n\n");
        }
    }

    static void append_completion_text(SseConnection& c, const std::string& txt) {
        if (txt.empty()) return;
        c.out_buf.append(c.chunk_prefix);
        append_json_escaped(c.out_buf, txt);
        c.out_buf.append(",\"finish_reason\":null}]}\n\n");
    }

    static void append_protocol_delta(SseConnection& c, const StreamDelta& d) {
        switch (c.proto) {
            case SseProtocol::OPENAI_CHAT:
                append_chat_delta(c, d);
                break;
            case SseProtocol::OPENAI_COMPLETIONS:
                append_completion_text(c, d.content);
                break;
            case SseProtocol::ANTHROPIC_MESSAGES:
                c.anthropic.emit_delta(c.out_buf, d, c.prompt_toks, c.cached_toks);
                break;
            case SseProtocol::OPENAI_RESPONSES:
                c.responses.emit_delta(c.out_buf, d);
                break;
            case SseProtocol::GEMINI_GENERATE:
                c.gemini.emit_delta(c.out_buf, d);
                break;
        }
    }

    static bool is_chat_like(SseProtocol p) {
        return p != SseProtocol::OPENAI_COMPLETIONS;
    }

    static void finalize_connection(SseConnection& c) {
        if (c.stream_finished) return;
        c.stream_finished = true;
        if (is_chat_like(c.proto)) {
            if (!c.had_error) {
                if ((c.req_tool_mode == ToolChoiceMode::REQUIRED || c.req_tool_mode == ToolChoiceMode::NAMED) &&
                    !c.decoder->has_tool_calls()) {
                    c.had_error = true;
                    c.err_msg = "Model did not produce a required tool call";
                } else if (c.tool_cache) {
                    for (const auto& cc : c.decoder->completed_tool_calls()) {
                        c.tool_cache->put(cc.id, cc.name, cc.arguments_json, cc.raw_xml_body);
                    }
                }
            }
            if (c.proto == SseProtocol::OPENAI_CHAT) {
                if (!c.had_error && c.decoder->has_tool_calls() && c.finish_reason == "stop") {
                    c.finish_reason = "tool_calls";
                }
                if (c.had_error) {
                    c.out_buf.append("data: {\"error\":{\"message\":");
                    append_json_escaped(c.out_buf, c.err_msg);
                    c.out_buf.append(",\"type\":\"server_error\"}}\n\n");
                } else {
                    c.out_buf.append(c.chunk_prefix);
                    c.out_buf.append("},\"finish_reason\":");
                    append_json_escaped(c.out_buf, c.finish_reason);
                    c.out_buf.append("}],\"usage\":");
                    append_usage_json(c.out_buf, c.prompt_toks, c.comp_toks, c.cached_toks,
                                      c.reasoning_toks, /*include_completion_details=*/true);
                    c.out_buf.append("}\n\ndata: [DONE]\n\n");
                }
            } else if (c.proto == SseProtocol::ANTHROPIC_MESSAGES) {
                c.anthropic.emit_finalize(
                    c.out_buf, c.finish_reason, c.decoder->has_tool_calls(),
                    c.had_error, c.err_msg, c.prompt_toks, c.comp_toks, c.cached_toks);
            } else if (c.proto == SseProtocol::OPENAI_RESPONSES) {
                c.responses.emit_finalize(
                    c.out_buf, c.decoder->completed_tool_calls(), c.finish_reason,
                    c.had_error, c.err_msg, c.prompt_toks, c.comp_toks, c.cached_toks,
                    c.reasoning_toks);
            } else if (c.proto == SseProtocol::GEMINI_GENERATE) {
                c.gemini.emit_finalize(
                    c.out_buf, c.decoder->completed_tool_calls(), c.finish_reason,
                    c.had_error, c.err_msg, c.prompt_toks, c.comp_toks, c.cached_toks,
                    c.reasoning_toks);
            }
        } else {
            if (c.had_error) {
                c.out_buf.append("data: {\"error\":{\"message\":");
                append_json_escaped(c.out_buf, c.err_msg);
                c.out_buf.append(",\"type\":\"server_error\"}}\n\n");
            } else {
                c.out_buf.append(c.chunk_prefix);
                c.out_buf.append("\"\",\"finish_reason\":");
                append_json_escaped(c.out_buf, c.finish_reason);
                c.out_buf.append("}],\"usage\":");
                append_usage_json(c.out_buf, c.prompt_toks, c.comp_toks, c.cached_toks);
                c.out_buf.append("}\n\ndata: [DONE]\n\n");
            }
        }
    }

    void set_epoll_out(SseConnection& c, bool want_out) {
        if (want_out == c.epoll_out_armed || c.fd < 0 || epoll_fd_ < 0) return;
        struct epoll_event ev{};
        ev.events  = (want_out ? EPOLLOUT : 0u) | EPOLLRDHUP | EPOLLERR | EPOLLHUP;
        ev.data.fd = c.fd;
        if (epoll_ctl(epoll_fd_, EPOLL_CTL_MOD, c.fd, &ev) == 0) {
            c.epoll_out_armed = want_out;
        }
    }

    void close_conn_fd(SseConnection& c, bool cancel_handle) {
        if (cancel_handle && c.handle) {
            c.handle->cancel();
        }
        if (c.fd >= 0) {
            if (epoll_fd_ >= 0) {
                epoll_ctl(epoll_fd_, EPOLL_CTL_DEL, c.fd, nullptr);
            }
            close(c.fd);
            c.fd = -1;
        }
    }

    bool try_flush(SseConnection& c, double now) {
        while (c.out_off < c.out_buf.size()) {
            const ssize_t n = ::send(
                c.fd,
                c.out_buf.data() + c.out_off,
                c.out_buf.size() - c.out_off,
                MSG_DONTWAIT | MSG_NOSIGNAL);
            if (n > 0) {
                c.out_off += (size_t)n;
                c.last_write_ok_ts = now;
                continue;
            }
            if (n < 0 && errno == EINTR) continue;
            if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
                if ((now - c.last_write_ok_ts) > SseConnection::WRITE_STALL_TIMEOUT_SEC) {
                    return false;
                }
                set_epoll_out(c, true);
                if (c.out_off >= 32768u && c.out_off * 2u >= c.out_buf.size()) {
                    c.out_buf.erase(0u, c.out_off);
                    c.out_off = 0u;
                }
                return true;
            }
            return false; /* EPIPE / ECONNRESET / peer closed */
        }
        c.out_buf.clear();
        c.out_off = 0u;
        set_epoll_out(c, false);
        return true;
    }

    /* Drains ready tokens from SPSC ring, formats SSE JSON chunks, and flushes non-blocking.
     * Returns true to keep connection alive, false when connection is complete or disconnected. */
    bool drive_connection(SseConnection& c, double now) {
        while (true) {
            bool hit_backpressure = false;
            while (!c.stream_finished) {
                if (c.pending_bytes() >= SseConnection::MAX_OUT_BUF_BYTES) {
                    hit_backpressure = true;
                    break;
                }
                FastTokenEvent fe{};
                std::string emsg;
                if (!c.handle->try_pop_fast_event(fe, &emsg)) {
                    if (c.handle->done.load(std::memory_order_acquire)) {
                        if (!c.handle->try_pop_fast_event(fe, &emsg)) {
                            auto tail = c.decoder->finish();
                            if (is_chat_like(c.proto)) {
                                if (c.decoder->has_tool_error()) {
                                    c.had_error = true;
                                    c.err_msg = c.decoder->tool_error();
                                } else {
                                    append_protocol_delta(c, tail);
                                }
                            } else {
                                append_completion_text(c, tail.content);
                            }
                            finalize_connection(c);
                            break;
                        }
                    } else {
                        break;
                    }
                }
                if (fe.prompt_tokens > 0u) c.prompt_toks = fe.prompt_tokens;
                c.cached_toks = fe.cached_tokens;

                if (fe.flags & FastTokenEvent::FLAG_IS_TOKEN) {
                    c.comp_toks      = fe.completion_tokens;
                    c.reasoning_toks = std::min(fe.reasoning_tokens, c.comp_toks);
                    auto d = c.decoder->push_token(fe.token_id);
                    if (is_chat_like(c.proto)) {
                        if (c.decoder->has_tool_error()) {
                            c.had_error = true;
                            c.err_msg = c.decoder->tool_error();
                            c.handle->cancel();
                            finalize_connection(c);
                            break;
                        }
                        append_protocol_delta(c, d);
                    } else {
                        append_completion_text(c, d.content);
                    }
                    if (d.hit_stop) {
                        c.finish_reason = "stop";
                        c.handle->complete_on_stop();
                        finalize_connection(c);
                        break;
                    }
                }
                if (fe.flags & FastTokenEvent::FLAG_FINISHED) {
                    c.comp_toks      = fe.completion_tokens;
                    c.reasoning_toks = std::min(fe.reasoning_tokens, c.comp_toks);
                    c.had_error = (fe.flags & FastTokenEvent::FLAG_ERROR) != 0u;
                    if (!emsg.empty()) c.err_msg = std::move(emsg);
                    c.finish_reason = finish_code_to_str(fe.finish_code);
                    if (!c.had_error) {
                        auto tail = c.decoder->finish();
                        if (is_chat_like(c.proto)) {
                            if (c.decoder->has_tool_error()) {
                                c.had_error = true;
                                c.err_msg = c.decoder->tool_error();
                            } else {
                                append_protocol_delta(c, tail);
                            }
                        } else {
                            append_completion_text(c, tail.content);
                        }
                    }
                    finalize_connection(c);
                    break;
                }
            }

            if (c.pending_bytes() > 0u) {
                if (!try_flush(c, now)) {
                    close_conn_fd(c, !c.stream_finished);
                    return false;
                }
            }

            if (c.stream_finished) {
                if (c.pending_bytes() == 0u) {
                    close_conn_fd(c, false);
                    return false;
                }
                return true; /* Waiting for EPOLLOUT to flush final bytes */
            }
            if (c.pending_bytes() > 0u) {
                return true; /* Socket write buffer full; wait for EPOLLOUT */
            }
            if (hit_backpressure) continue;
            return true;
        }
    }

    void adopt_pending(double now) {
        if (!has_pending_add_.load(std::memory_order_acquire)) return;
        std::deque<std::unique_ptr<SseConnection>> incoming;
        {
            std::lock_guard<std::mutex> lk(pending_mu_);
            incoming.swap(pending_add_);
            has_pending_add_.store(false, std::memory_order_release);
        }
        while (!incoming.empty()) {
            auto c = std::move(incoming.front());
            incoming.pop_front();
            if (!c || c->fd < 0) continue;

            int flags = fcntl(c->fd, F_GETFL, 0);
            if (flags >= 0) fcntl(c->fd, F_SETFL, flags | O_NONBLOCK);
            c->last_write_ok_ts = now;

            struct epoll_event ev{};
            ev.events  = EPOLLRDHUP | EPOLLERR | EPOLLHUP;
            ev.data.fd = c->fd;
            if (epoll_ctl(epoll_fd_, EPOLL_CTL_ADD, c->fd, &ev) != 0) {
                close_conn_fd(*c, true);
                continue;
            }
            if (drive_connection(*c, now)) {
                conns_.push_back(std::move(c));
            }
        }
    }

    void erase_conn_at(size_t idx) {
        if (idx + 1u < conns_.size()) {
            conns_[idx] = std::move(conns_.back());
        }
        conns_.pop_back();
    }

    void worker_main() {
        if (!pin_cpus_.empty()) {
            pin_current_thread_to_cpus(pin_cpus_);
        }
        conns_.reserve(64u);
        struct epoll_event events[64];
        while (!stopping_.load(std::memory_order_acquire) &&
               !g_shutdown.load(std::memory_order_acquire)) {
            if (wakeup_) wakeup_->ack();

            const double now = mono_sec_now();
            adopt_pending(now);

            for (size_t i = 0u; i < conns_.size(); ) {
                if (!drive_connection(*conns_[i], now)) {
                    erase_conn_at(i);
                } else {
                    ++i;
                }
            }

            if (stopping_.load(std::memory_order_acquire) ||
                g_shutdown.load(std::memory_order_acquire)) break;
            const int timeout_ms = conns_.empty() ? 100 : 50;
            const int n = (epoll_fd_ >= 0) ? epoll_wait(epoll_fd_, events, 64, timeout_ms) : 0;
            if (n < 0) {
                if (errno == EINTR) continue;
                break;
            }
            if (n == 0) continue;

            const double ev_now = mono_sec_now();
            for (int i = 0; i < n; ++i) {
                const int fd = events[i].data.fd;
                if (wakeup_ && fd == wakeup_->event_fd) continue;
                for (size_t ci = 0u; ci < conns_.size(); ++ci) {
                    if (conns_[ci]->fd != fd) continue;
                    SseConnection& c = *conns_[ci];
                    if (events[i].events & (EPOLLRDHUP | EPOLLERR | EPOLLHUP)) {
                        close_conn_fd(c, !c.stream_finished);
                        erase_conn_at(ci);
                    } else if (events[i].events & EPOLLOUT) {
                        if (!drive_connection(c, ev_now)) {
                            erase_conn_at(ci);
                        }
                    }
                    break;
                }
            }
        }

        /* Clean shutdown teardown: cancel & close every active and pending SSE connection */
        for (auto& c : conns_) {
            close_conn_fd(*c, true);
        }
        conns_.clear();
        std::deque<std::unique_ptr<SseConnection>> leftover;
        {
            std::lock_guard<std::mutex> lk(pending_mu_);
            leftover.swap(pending_add_);
            has_pending_add_.store(false, std::memory_order_release);
        }
        while (!leftover.empty()) {
            close_conn_fd(*leftover.front(), true);
            leftover.pop_front();
        }
    }

    int                                        epoll_fd_ = -1;
    std::shared_ptr<EventWakeup>               wakeup_;
    std::mutex                                 pending_mu_;
    std::atomic<bool>                          stopping_{false};
    std::atomic<bool>                          has_pending_add_{false};
    std::deque<std::unique_ptr<SseConnection>> pending_add_;
    std::vector<std::unique_ptr<SseConnection>> conns_;
    std::vector<int>                           pin_cpus_;
    std::thread                                worker_;
};

static bool send_all(int fd, const char* data, size_t len) {
    size_t sent = 0u;
    while (sent < len) {
        if (g_shutdown.load(std::memory_order_acquire)) return false;
        ssize_t n = send(fd, data + sent, len - sent, MSG_NOSIGNAL);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (n == 0) return false;
        sent += (size_t)n;
    }
    return true;
}

static bool send_str(int fd, const std::string& s) {
    return send_all(fd, s.data(), s.size());
}

static void send_json_response(int fd, int status_code, const char* status_text,
                               const std::string& body,
                               const char* extra_headers = nullptr) {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << status_code << " " << status_text << "\r\n"
        << "Content-Type: application/json\r\n"
        << "Access-Control-Allow-Origin: *\r\n";
    if (extra_headers && extra_headers[0] != '\0') {
        oss << extra_headers;
    }
    oss << "Content-Length: " << body.size() << "\r\n"
        << "Connection: close\r\n\r\n"
        << body;
    send_str(fd, oss.str());
}

static void send_error(int fd, int status_code, const char* status_text,
                       const std::string& msg, const char* err_type = "invalid_request_error",
                       const char* extra_headers = nullptr) {
    std::string body = "{\"error\":{\"message\":" + json_escape(msg) +
                       ",\"type\":" + json_escape(err_type) + "}}";
    send_json_response(fd, status_code, status_text, body, extra_headers);
}

/* Non-blocking check for a client that has closed its connection. A timed-out client sends only FIN,
 * the same signal as shutdown(SHUT_WR), so half-closing the write side also cancels the request. */
static bool is_client_disconnected(int fd) {
    struct pollfd pfd{};
    pfd.fd = fd;
    pfd.events = POLLRDHUP;
    int pr = poll(&pfd, 1, 0);
    if (pr < 0) return errno != EINTR;
    return pr > 0;
}

struct HttpRequest {
    size_t timeout_ms=5000;
    std::string media_type;
    joint::Clock::time_point started=joint::Clock::now();
    std::string method;
    std::string path;
    std::string query;
    std::string body;
};

enum class HttpReadStatus {
    OK = 0,
    BAD_REQUEST,
    PAYLOAD_TOO_LARGE,
    IO_ERROR
};

static std::string to_lower_ascii(std::string s) {
    for (char& c : s) {
        if (c >= 'A' && c <= 'Z') c = (char)(c + ('a' - 'A'));
    }
    return s;
}

static std::string trim_ows(std::string_view s) {
    size_t a = 0u, b = s.size();
    while (a < b && (s[a] == ' ' || s[a] == '\t')) ++a;
    while (b > a && (s[b - 1u] == ' ' || s[b - 1u] == '\t')) --b;
    return std::string(s.substr(a, b - a));
}

static bool parse_decimal_size(std::string_view s, size_t max_val, size_t& out) {
    std::string t = trim_ows(s);
    if (t.empty()) return false;
    size_t acc = 0u;
    for (char c : t) {
        if (c < '0' || c > '9') return false;
        const size_t d = (size_t)(c - '0');
        if (d > max_val || acc > (max_val - d) / 10u) return false;
        acc = acc * 10u + d;
    }
    out = acc;
    return true;
}

static bool parse_hex_size(std::string_view s, size_t max_val, size_t& out) {
    /* Strip optional ;chunk-extension */
    size_t semi = s.find(';');
    if (semi != std::string_view::npos) s = s.substr(0, semi);
    std::string t = trim_ows(s);
    if (t.empty()) return false;
    size_t acc = 0u;
    for (char c : t) {
        size_t d = 0u;
        if (c >= '0' && c <= '9') d = (size_t)(c - '0');
        else if (c >= 'a' && c <= 'f') d = (size_t)(c - 'a' + 10);
        else if (c >= 'A' && c <= 'F') d = (size_t)(c - 'A' + 10);
        else return false;
        if (d > max_val || acc > (max_val - d) / 16u) return false;
        acc = acc * 16u + d;
    }
    out = acc;
    return true;
}

static ssize_t recv_with_deadline(int fd, char* buf, size_t cap, double deadline) {
    while (true) {
        if (g_shutdown.load(std::memory_order_acquire)) return -1;
        const double rem = deadline - mono_sec_now();
        if (rem <= 0.0) return -1;
        const int wait_ms = std::max(1, std::min(1000, (int)(rem * 1000.0)));
        struct pollfd pfd{};
        pfd.fd = fd;
        pfd.events = POLLIN;
        int pr = poll(&pfd, 1, wait_ms);
        if (pr < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        if (pr == 0) continue;
        ssize_t n = recv(fd, buf, cap, 0);
        if (n < 0 && errno == EINTR) continue;
        return n;
    }
}

static HttpReadStatus read_http_request(int fd, HttpRequest& req) {
    constexpr size_t MAX_HEADER_BYTES = 1u << 20;  /* 1 MB */
    constexpr size_t MAX_BODY_BYTES   = 32u << 20; /* 32 MB */
    const double deadline = mono_sec_now() + 30.0; /* 30s total request read deadline */

    std::string buf;
    buf.reserve(4096);
    char tmp[4096];

    size_t hdr_end = std::string::npos;
    while (hdr_end == std::string::npos) {
        if (buf.size() > MAX_HEADER_BYTES) return HttpReadStatus::BAD_REQUEST;
        ssize_t n = recv_with_deadline(fd, tmp, sizeof(tmp), deadline);
        if (n <= 0) return HttpReadStatus::IO_ERROR;
        buf.append(tmp, (size_t)n);
        hdr_end = buf.find("\r\n\r\n");
    }

    const std::string header_block = buf.substr(0, hdr_end);
    std::string body_part = buf.substr(hdr_end + 4u);

    std::istringstream hs(header_block);
    std::string req_line;
    if (!std::getline(hs, req_line)) return HttpReadStatus::BAD_REQUEST;
    if (!req_line.empty() && req_line.back() == '\r') req_line.pop_back();

    {
        std::istringstream rl(req_line);
        std::string version, extra;
        if (!(rl >> req.method >> req.path >> version) || (rl >> extra)) {
            return HttpReadStatus::BAD_REQUEST;
        }
        size_t q = req.path.find('?');
        if (q != std::string::npos) {
            req.query = req.path.substr(q + 1u);
            req.path.resize(q);
        }
    }

    const size_t body_limit = req.path == "/v1/systemone" ? joint::body_limit : MAX_BODY_BYTES;
    bool   has_timeout = false;
    bool   has_cl = false;
    size_t content_length = 0u;
    bool   has_te = false;
    bool   chunked = false;
    bool   expect_100 = false;
    std::string hline;
    while (std::getline(hs, hline)) {
        if (!hline.empty() && hline.back() == '\r') hline.pop_back();
        if (hline.empty()) continue;
        size_t col = hline.find(':');
        if (col == std::string::npos || col == 0u) return HttpReadStatus::BAD_REQUEST;
        std::string k = to_lower_ascii(hline.substr(0, col));
        std::string v = trim_ows(std::string_view(hline).substr(col + 1u));
        if (req.path=="/v1/systemone" && k=="x-timeout-ms") {
            size_t timeout = 0;
            if (!parse_decimal_size(v, 60000, timeout) || !timeout ||
                (has_timeout && req.timeout_ms != timeout))
                return HttpReadStatus::BAD_REQUEST;
            req.timeout_ms = timeout;
            has_timeout = true;
        } else if (req.path=="/v1/systemone" && k=="content-type") {
            auto type = to_lower_ascii(trim_ows(v.substr(0, v.find(';'))));
            if (type.empty() || (!req.media_type.empty() && type != req.media_type))
                return HttpReadStatus::BAD_REQUEST;
            req.media_type = std::move(type);
        } else if (k == "content-length") {
            size_t cl_val = 0u;
            if (!parse_decimal_size(v, std::numeric_limits<size_t>::max(), cl_val)) {
                return HttpReadStatus::BAD_REQUEST;
            }
            if (has_cl && cl_val != content_length) {
                return HttpReadStatus::BAD_REQUEST; /* Conflicting duplicate Content-Length */
            }
            has_cl = true;
            content_length = cl_val;
        } else if (k == "transfer-encoding") {
            has_te = true;
            std::string lv = to_lower_ascii(v);
            if (lv == "chunked") {
                chunked = true;
            } else {
                return HttpReadStatus::BAD_REQUEST; /* Unsupported Transfer-Encoding */
            }
        } else if (k == "expect" && to_lower_ascii(v).find("100-continue") != std::string::npos) {
            expect_100 = true;
        }
    }

    /* RFC 9112: reject conflicting Content-Length + Transfer-Encoding */
    if (has_te && has_cl) return HttpReadStatus::BAD_REQUEST;
    if (!chunked && content_length > body_limit) return HttpReadStatus::PAYLOAD_TOO_LARGE;

    if (expect_100) {
        if (!send_str(fd, "HTTP/1.1 100 Continue\r\n\r\n")) return HttpReadStatus::IO_ERROR;
    }

    if (chunked) {
        std::string raw = std::move(body_part);
        req.body.clear();
        size_t p = 0u;
        constexpr size_t MAX_CHUNK_LINE = 1024u;
        while (true) {
            size_t crlf = raw.find("\r\n", p);
            while (crlf == std::string::npos) {
                if (raw.size() - p > MAX_CHUNK_LINE) return HttpReadStatus::BAD_REQUEST;
                ssize_t n = recv_with_deadline(fd, tmp, sizeof(tmp), deadline);
                if (n <= 0) return HttpReadStatus::IO_ERROR;
                raw.append(tmp, (size_t)n);
                crlf = raw.find("\r\n", p);
            }
            size_t chunk_sz = 0u;
            const size_t rem_cap = body_limit - req.body.size();
            if (!parse_hex_size(std::string_view(raw).substr(p, crlf - p), rem_cap, chunk_sz)) {
                /* Distinguish overflow vs malformed hex cleanly */
                size_t any_sz = 0u;
                if (parse_hex_size(std::string_view(raw).substr(p, crlf - p),
                                   std::numeric_limits<size_t>::max(), any_sz)) {
                    return HttpReadStatus::PAYLOAD_TOO_LARGE;
                }
                return HttpReadStatus::BAD_REQUEST;
            }
            p = crlf + 2u;
            if (chunk_sz == 0u) {
                /* Consume optional trailer headers terminating in empty CRLF line (bounded to 64 KB total) */
                constexpr size_t MAX_TRAILER_BYTES = 65536u;
                size_t total_trailer_bytes = 0u;
                while (true) {
                    size_t tcrlf = raw.find("\r\n", p);
                    while (tcrlf == std::string::npos) {
                        if (raw.size() - p > MAX_TRAILER_BYTES - total_trailer_bytes) {
                            return HttpReadStatus::BAD_REQUEST;
                        }
                        ssize_t n = recv_with_deadline(fd, tmp, sizeof(tmp), deadline);
                        if (n <= 0) return HttpReadStatus::IO_ERROR;
                        raw.append(tmp, (size_t)n);
                        tcrlf = raw.find("\r\n", p);
                    }
                    const size_t line_bytes = (tcrlf - p) + 2u;
                    if (line_bytes > MAX_TRAILER_BYTES - total_trailer_bytes) {
                        return HttpReadStatus::BAD_REQUEST;
                    }
                    total_trailer_bytes += line_bytes;
                    if (tcrlf == p) {
                        p = tcrlf + 2u;
                        break;
                    }
                    p = tcrlf + 2u;
                }
                break;
            }
            /* Subtraction-based check (cannot overflow size_t!) */
            while (raw.size() - p < chunk_sz || raw.size() - p - chunk_sz < 2u) {
                ssize_t n = recv_with_deadline(fd, tmp, sizeof(tmp), deadline);
                if (n <= 0) return HttpReadStatus::IO_ERROR;
                raw.append(tmp, (size_t)n);
            }
            if (raw[p + chunk_sz] != '\r' || raw[p + chunk_sz + 1u] != '\n') {
                return HttpReadStatus::BAD_REQUEST; /* Missing chunk data CRLF terminator */
            }
            req.body.append(raw, p, chunk_sz);
            p += chunk_sz + 2u;
            /* Compact consumed prefix to bound raw buffer memory */
            if (p > 65536u) {
                raw.erase(0, p);
                p = 0u;
            }
        }
    } else {
        while (body_part.size() < content_length) {
            const size_t want = std::min(sizeof(tmp), content_length - body_part.size());
            ssize_t n = recv_with_deadline(fd, tmp, want, deadline);
            if (n <= 0) return HttpReadStatus::IO_ERROR;
            body_part.append(tmp, (size_t)n);
        }
        if (body_part.size() > content_length) body_part.resize(content_length);
        req.body = std::move(body_part);
    }
    return HttpReadStatus::OK;
}

static bool extract_message_content(const JsonValue* v,
                                    const SparklesBackend* backend,
                                    size_t& image_count,
                                    std::string& out_text,
                                    std::vector<ChatContentPart>& out_parts,
                                    bool& out_has_image,
                                    std::string& err,
                                    bool allow_images = true) {
    out_text.clear();
    out_parts.clear();
    out_has_image = false;
    if (!v || v->is_null()) return true;
    if (v->is_string()) { out_text = v->sval; return true; }
    if (v->is_array()) {
        std::vector<ChatContentPart> parts;
        bool has_img = false;
        auto push_text_part = [&](const std::string& s) {
            out_text += s;
            if (!parts.empty() && parts.back().kind == ChatContentPart::Kind::TEXT) {
                parts.back().text += s;
            } else {
                ChatContentPart p{};
                p.kind = ChatContentPart::Kind::TEXT;
                p.text = s;
                parts.push_back(std::move(p));
            }
        };
        for (const auto& item : v->arr) {
            if (item.is_string()) {
                push_text_part(item.sval);
            } else if (item.is_object()) {
                std::string t = item.str_or("type");
                if (t == "text" || t == "input_text") {
                    const JsonValue* tv = item.get("text");
                    if (!tv || !tv->is_string()) { err = "content part 'text' must be a string"; return false; }
                    push_text_part(tv->sval);
                } else if (t == "image_url" || t == "image") {
                    if (!allow_images) {
                        err = "Image content parts are not supported in assistant messages";
                        return false;
                    }
                    std::string url;
                    if (!proto::extract_image_url_field(item, t == "image", url, err)) {
                        return false;
                    }
                    ImageSpanPayload payload{};
                    if (!proto::prepare_image_from_data_uri(url, backend, image_count, payload, err)) {
                        return false;
                    }
                    ChatContentPart p{};
                    p.kind  = ChatContentPart::Kind::IMAGE;
                    p.image = std::move(payload);
                    parts.push_back(std::move(p));
                    has_img = true;
                } else {
                    err = "unsupported message content part type '" + t + "'";
                    return false;
                }
            } else {
                err = "invalid message content array element";
                return false;
            }
        }
        if (has_img) {
            out_parts = std::move(parts);
            out_has_image = true;
        }
        return true;
    }
    err = "message 'content' must be a string, array, or null";
    return false;
}

static bool parse_stop_sequences(const JsonValue& root, std::vector<std::string>& out, std::string& err) {
    out.clear();
    const JsonValue* st = root.get("stop");
    if (!st || st->is_null()) return true;
    if (st->is_string()) {
        if (!st->sval.empty()) out.push_back(st->sval);
        return true;
    }
    if (st->is_array()) {
        if (st->arr.size() > 16u) { err = "'stop' supports at most 16 sequences"; return false; }
        for (const auto& it : st->arr) {
            if (!it.is_string()) { err = "each entry in 'stop' must be a string"; return false; }
            if (!it.sval.empty()) out.push_back(it.sval);
        }
        return true;
    }
    err = "'stop' must be a string or array of strings";
    return false;
}

static bool parse_sampling_params(const JsonValue& root, SamplingParams& sp, std::string& err,
                                  proto::SamplingPresenceFlags* out_flags = nullptr) {
    sp = SamplingParams{};
    proto::SamplingPresenceFlags flags{};

    if (const JsonValue* tv = root.get("temperature")) {
        if (!tv->is_null()) {
            double v = 0.0;
            if (!tv->try_double(v) || tv->cmp_decimal_uint(0ull) < 0 || tv->cmp_decimal_uint(100ull) > 0) {
                err = "'temperature' must be a finite number in [0, 100]";
                return false;
            }
            const float fv = (float)v;
            if (tv->cmp_decimal_uint(0ull) > 0 && !(fv > 0.0f)) {
                err = "'temperature' is too small to represent as positive float32";
                return false;
            }
            sp.temperature = fv;
            flags.has_temperature = true;
        }
    }
    if (const JsonValue* pv = root.get("top_p")) {
        if (!pv->is_null()) {
            double v = 1.0;
            if (!pv->try_double(v) || pv->cmp_decimal_uint(0ull) <= 0 || pv->cmp_decimal_uint(1ull) > 0) {
                err = "'top_p' must be a finite number in (0, 1]";
                return false;
            }
            const float fv = (float)v;
            if (!(fv > 0.0f)) {
                err = "'top_p' is too small to represent as positive float32";
                return false;
            }
            if (pv->cmp_decimal_uint(1ull) < 0 && !(fv < 1.0f)) {
                err = "'top_p' rounds to 1.0 in float32 and would silently disable cutoff";
                return false;
            }
            sp.top_p = fv;
            flags.has_top_p = true;
        }
    }
    if (const JsonValue* mv = root.get("min_p")) {
        if (!mv->is_null()) {
            double v = 0.0;
            if (!mv->try_double(v) || mv->cmp_decimal_uint(0ull) < 0 || mv->cmp_decimal_uint(1ull) >= 0) {
                err = "'min_p' must be a finite number in [0, 1)";
                return false;
            }
            const float fv = (float)v;
            if (mv->cmp_decimal_uint(0ull) > 0 && !(fv > 0.0f)) {
                err = "'min_p' is too small to represent as positive float32";
                return false;
            }
            if (!(fv < 1.0f)) {
                err = "'min_p' rounds to 1.0 in float32 and cannot represent a valid cutoff";
                return false;
            }
            sp.min_p = fv;
            flags.has_min_p = true;
        }
    }
    if (const JsonValue* kv = root.get("top_k")) {
        if (!kv->is_null()) {
            int64_t v = 0;
            if (!kv->try_int64(v) || v < 0 || v > (int64_t)std::numeric_limits<uint32_t>::max()) {
                err = "'top_k' must be a non-negative 32-bit integer";
                return false;
            }
            sp.top_k = (uint32_t)v;
            flags.has_top_k = true;
        }
    }
    if (!proto::parse_presence_penalty(root, sp.presence_penalty, flags.has_presence_penalty, err)) {
        return false;
    }
    if (const JsonValue* sv = root.get("seed")) {
        if (!sv->is_null()) {
            uint64_t uv = 0ull;
            int64_t  iv = 0;
            if (sv->try_uint64(uv)) {
                sp.seed = uv;
            } else if (sv->try_int64(iv)) {
                sp.seed = (uint64_t)iv;
            } else {
                err = "'seed' must be a 64-bit integer";
                return false;
            }
        } else {
            sp.seed = 42ull ^ (g_cmpl_counter.load(std::memory_order_relaxed) * 0x9E3779B97F4A7C15ULL);
        }
    } else {
        sp.seed = 42ull ^ (g_cmpl_counter.load(std::memory_order_relaxed) * 0x9E3779B97F4A7C15ULL);
    }
    sp.counter = 0ull;
    if (out_flags) *out_flags = flags;
    return true;
}

static bool parse_max_tokens_field(const JsonValue& root, const char* key, bool& found,
                                   uint32_t max_ctx, uint32_t& out, std::string& err) {
    found = false;
    const JsonValue* v = root.get(key);
    if (!v || v->is_null()) return true;
    int64_t iv = 0;
    if (!v->try_int64(iv) || iv < 0) {
        err = std::string("'") + key + "' must be a non-negative integer";
        return false;
    }
    found = true;
    out = (uint32_t)std::min<int64_t>(iv, (int64_t)max_ctx);
    return true;
}

static bool parse_steering_params(const JsonValue& root, const ServerContext& ctx,
                                  SteeringParams& out, std::string& err) {
    out = ctx.default_steering;
    const std::string req_model = root.str_or("model", "");
    if (!req_model.empty()) {
        for (const auto& sa : ctx.steering_aliases) {
            if (req_model == sa.alias) {
                const int32_t vid = ctx.backend->find_steering_vector(sa.vector_name);
                if (vid < 0) {
                    err = "Steering alias '" + sa.alias + "' references unknown vector '" + sa.vector_name + "'";
                    return false;
                }
                out.vector_id   = vid;
                out.proj_scale  = sa.proj_scale;
                out.add_scale   = sa.add_scale;
                out.decode_only = sa.decode_only;
                break;
            }
        }
    }
    const JsonValue* sv = root.get("steering");
    if (!sv) {
        if (const JsonValue* eb = root.get("extra_body")) {
            if (eb->is_object()) {
                sv = eb->get("steering");
            }
        }
    }
    if (!sv || sv->is_null()) return true;
    if (!sv->is_object()) {
        err = "Field 'steering' must be a JSON object";
        return false;
    }

    bool vector_explicit_null = false;
    if (const JsonValue* vv = sv->get("vector")) {
        if (vv->is_null()) {
            out.vector_id  = -1;
            out.proj_scale = 0.0f;
            out.add_scale  = 0.0f;
            vector_explicit_null = true;
        } else if (vv->is_string()) {
            const int32_t vid = ctx.backend->find_steering_vector(vv->sval);
            if (vid < 0) {
                err = "Unknown steering vector '" + vv->sval + "'";
                return false;
            }
            out.vector_id = vid;
        } else {
            err = "'steering.vector' must be a string or null";
            return false;
        }
    } else if (out.vector_id < 0 && !ctx.backend->steering_vectors().empty()) {
        out.vector_id = 0;
    }

    if (const JsonValue* pv = sv->get("proj_scale")) {
        if (!pv->is_null()) {
            double v = 0.0;
            if (!pv->try_double(v) || !std::isfinite(v) || v < -8.0 || v > 8.0) {
                err = "'steering.proj_scale' must be a finite number in [-8, 8]";
                return false;
            }
            out.proj_scale = (float)v;
        }
    }

    if (const JsonValue* av = sv->get("add_scale")) {
        if (!av->is_null()) {
            double v = 0.0;
            if (!av->try_double(v) || !std::isfinite(v) || v < -64.0 || v > 64.0) {
                err = "'steering.add_scale' must be a finite number in [-64, 64]";
                return false;
            }
            out.add_scale = (float)v;
        }
    }

    if (const JsonValue* tv = sv->get("tool_safe")) {
        if (!tv->is_null()) {
            if (!tv->is_bool()) {
                err = "'steering.tool_safe' must be a boolean";
                return false;
            }
            out.tool_safe = tv->bval;
        }
    }

    if (const JsonValue* thv = sv->get("think_safe")) {
        if (!thv->is_null()) {
            if (!thv->is_bool()) {
                err = "'steering.think_safe' must be a boolean";
                return false;
            }
            out.think_safe = thv->bval;
        }
    }

    if (const JsonValue* dv = sv->get("decode_only")) {
        if (!dv->is_null()) {
            if (!dv->is_bool()) {
                err = "'steering.decode_only' must be a boolean";
                return false;
            }
            out.decode_only = dv->bval;
        }
    }

    if (!vector_explicit_null && out.vector_id < 0 && (out.proj_scale != 0.0f || out.add_scale != 0.0f)) {
        err = "No steering vectors are loaded on this server";
        return false;
    }
    return true;
}

static std::string build_usage_json(uint32_t prompt_toks, uint32_t comp_toks,
                                    uint32_t cached_toks, uint32_t reasoning_toks = 0u) {
    const uint32_t clamped_reasoning = std::min(reasoning_toks, comp_toks);
    std::ostringstream oss;
    oss << "{\"prompt_tokens\":" << prompt_toks
        << ",\"completion_tokens\":" << comp_toks
        << ",\"total_tokens\":" << (prompt_toks + comp_toks)
        << ",\"prompt_tokens_details\":{\"cached_tokens\":" << cached_toks << "}"
        << ",\"completion_tokens_details\":{\"reasoning_tokens\":" << clamped_reasoning << "}}";
    return oss.str();
}

/* ------------------------------------------------------------------------- */
/* Runtime Session Registry (Wave 1B): atomic session file for CLI discovery  */
/* ------------------------------------------------------------------------- */

static std::string resolve_session_dir(bool* out_is_tmp_fallback = nullptr) {
    if (out_is_tmp_fallback) *out_is_tmp_fallback = false;
    const char* sparkles_run = getenv("SPARKLES_RUN_DIR");
    if (sparkles_run && *sparkles_run) return std::string(sparkles_run);
    const char* xdg = getenv("XDG_RUNTIME_DIR");
    if (xdg && *xdg) return std::string(xdg) + "/sparkles/sessions";
    if (out_is_tmp_fallback) *out_is_tmp_fallback = true;
    return "/tmp/sparkles-sessions-" + std::to_string((long long)geteuid());
}

static bool validate_session_dir(const std::string& path, bool is_tmp_fallback) {
    struct stat st{};
    if (lstat(path.c_str(), &st) != 0) {
        fprintf(stderr, "[sparkles_server] Warning: lstat(%s) failed: %s\n",
                path.c_str(), strerror(errno));
        return false;
    }
    if (!S_ISDIR(st.st_mode)) {
        fprintf(stderr, "[sparkles_server] Warning: session dir %s is not a real directory\n",
                path.c_str());
        return false;
    }
    if (is_tmp_fallback) {
        if (st.st_uid != geteuid()) {
            fprintf(stderr, "[sparkles_server] Warning: fallback session dir %s not owned by current user\n",
                    path.c_str());
            return false;
        }
        if ((st.st_mode & 0777) != 0700) {
            if (chmod(path.c_str(), 0700) != 0 || lstat(path.c_str(), &st) != 0 ||
                !S_ISDIR(st.st_mode) || st.st_uid != geteuid() || (st.st_mode & 0777) != 0700) {
                fprintf(stderr, "[sparkles_server] Warning: fallback session dir %s does not have mode 0700\n",
                        path.c_str());
                return false;
            }
        }
    }
    return true;
}

static void mkdir_recursive(const std::string& path, mode_t mode) {
    if (path.empty()) return;
    std::string cur;
    cur.reserve(path.size());
    for (size_t i = 0u; i < path.size(); ++i) {
        cur.push_back(path[i]);
        if (path[i] == '/' || i + 1u == path.size()) {
            if (cur.empty() || cur == "/") continue;
            if (mkdir(cur.c_str(), mode) != 0 && errno != EEXIST) {
                fprintf(stderr, "[sparkles_server] Warning: mkdir(%s) failed: %s\n",
                        cur.c_str(), strerror(errno));
                return;
            }
        }
    }
}

/* Read /proc/self/stat field 22 (starttime, in clock ticks since boot) so monitoring
 * clients can detect PID reuse. Must skip past the LAST ')' in comm (field 2), which
 * may itself contain spaces or parentheses. */
static uint64_t read_proc_self_starttime() {
    FILE* f = fopen("/proc/self/stat", "r");
    if (!f) return 0ull;
    char buf[4096];
    size_t n = fread(buf, 1u, sizeof(buf) - 1u, f);
    fclose(f);
    if (n == 0u) return 0ull;
    buf[n] = '\0';
    char* rparen = strrchr(buf, ')');
    if (!rparen) return 0ull;
    /* Fields after ')': state(3) ppid(4) ... starttime(22) => 20th token after ')' */
    char* p = rparen + 1;
    int field = 3;
    while (*p && field <= 22) {
        while (*p == ' ') ++p;
        if (!*p) break;
        if (field == 22) {
            return (uint64_t)strtoull(p, nullptr, 10);
        }
        while (*p && *p != ' ') ++p;
        ++field;
    }
    return 0ull;
}

static std::string generate_session_id(int pid, int port) {
    struct timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    const unsigned long long mix =
        ((unsigned long long)unix_timestamp() * 1000000ull) ^
        ((unsigned long long)ts.tv_sec * 1000000000ull + (unsigned long long)ts.tv_nsec);
    char buf[64];
    snprintf(buf, sizeof(buf), "sp_%d_%d_%llx", pid, port, mix);
    return std::string(buf);
}

/* RAII guard: unlinks the session file on destruction (clean shutdown / SIGINT/SIGTERM). */
class SessionFileGuard {
public:
    SessionFileGuard() = default;
    explicit SessionFileGuard(std::string path) : path_(std::move(path)) {}
    ~SessionFileGuard() { reset(); }
    SessionFileGuard(const SessionFileGuard&) = delete;
    SessionFileGuard& operator=(const SessionFileGuard&) = delete;
    SessionFileGuard(SessionFileGuard&& o) noexcept : path_(std::move(o.path_)) { o.path_.clear(); }
    SessionFileGuard& operator=(SessionFileGuard&& o) noexcept {
        if (this != &o) { reset(); path_ = std::move(o.path_); o.path_.clear(); }
        return *this;
    }
    void reset() {
        if (!path_.empty()) {
            unlink(path_.c_str());
            path_.clear();
        }
    }
    const std::string& path() const { return path_; }
private:
    std::string path_;
};

/* Atomically write <dir>/session-<pid>-<port>.json via unique O_EXCL|O_NOFOLLOW temp + rename(), mode 0600. */
static std::string write_session_file(const std::string& dir, const ServerContext& ctx,
                                      const std::string& arch, uint64_t starttime) {
    char fname[128];
    snprintf(fname, sizeof(fname), "session-%d-%d.json", ctx.pid, ctx.port);
    const std::string final_path = dir + "/" + fname;

    std::ostringstream oss;
    oss << "{\"session_id\":" << json_escape(ctx.session_id)
        << ",\"pid\":" << ctx.pid
        << ",\"starttime\":" << starttime
        << ",\"host\":" << json_escape(ctx.host)
        << ",\"port\":" << ctx.port
        << ",\"model\":" << json_escape(ctx.model_name)
        << ",\"arch\":" << json_escape(arch)
        << ",\"started_at\":" << ctx.created_ts
        << "}";

    std::string tmp_path;
    int fd = -1;
    struct timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    const unsigned long long stamp =
        (unsigned long long)ts.tv_sec * 1000000000ull + (unsigned long long)ts.tv_nsec;
    for (int attempt = 0; attempt < 8; ++attempt) {
        char tmpname[160];
        snprintf(tmpname, sizeof(tmpname), ".tmp.%d.%d.%llx.%d",
                 ctx.pid, ctx.port, stamp, attempt);
        tmp_path = dir + "/" + tmpname;
        fd = open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0600);
        if (fd >= 0) break;
        if (errno != EEXIST) break;
    }
    if (fd < 0) {
        fprintf(stderr, "[sparkles_server] Warning: cannot write session file %s: %s\n",
                tmp_path.c_str(), strerror(errno));
        return "";
    }
    const std::string body = oss.str();
    size_t written = 0;
    while (written < body.size()) {
        ssize_t wr = write(fd, body.data() + written, body.size() - written);
        if (wr < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (wr == 0) break;
        written += (size_t)wr;
    }
    close(fd);
    if (written != body.size()) {
        fprintf(stderr, "[sparkles_server] Warning: short write on session file %s\n",
                tmp_path.c_str());
        unlink(tmp_path.c_str());
        return "";
    }
    if (rename(tmp_path.c_str(), final_path.c_str()) != 0) {
        fprintf(stderr, "[sparkles_server] Warning: rename(%s) failed: %s\n",
                final_path.c_str(), strerror(errno));
        unlink(tmp_path.c_str());
        return "";
    }
    return final_path;
}

/* ------------------------------------------------------------------------- */
/* Telemetry JSON builder (shared by GET /health and GET /stats)             */
/* ------------------------------------------------------------------------- */

static const char* slot_state_name(int state) {
    switch (state) {
        case 1:  return "prefill";
        case 2:  return "decode";
        case 3:  return "warm";
        default: return "free";
    }
}

static std::string build_telemetry_json(const ServerContext& ctx, bool include_slots) {
    const BackendCapabilities& caps = ctx.backend->caps();
    SchedulerStats st = ctx.scheduler->stats(include_slots);
    std::ostringstream oss;
    oss << "{"
        << "\"status\":\"ok\","
        << "\"version\":" << json_escape(SPARKLES_VERSION_STR) << ","
        << "\"model\":" << json_escape(ctx.model_name) << ","
        << "\"model_arch\":" << json_escape(caps.model_arch) << ","
        << "\"max_batch\":" << caps.max_batch << ","
        << "\"max_ctx\":" << caps.max_ctx << ","
        << "\"paged_kv\":" << (caps.paged_kv ? "true" : "false") << ","
        << "\"has_vision\":" << (caps.has_vision ? "true" : "false") << ","
        << "\"kv_page_tokens\":" << caps.kv_page_tokens << ","
        << "\"clef_ready\":" << (ctx.decisions && ctx.decisions->healthy() ? "true":"false") << ","
        << "\"clef_vision\":" << (ctx.decisions && ctx.decisions->vision() ? "true":"false") << ","
        << "\"webp_available\":" << (sparkles::detail::webp_decoder().info &&
                                    sparkles::detail::webp_decoder().decode ? "true":"false") << ","
        << "\"clef_max_tokens\":" << (ctx.decisions ? joint::context : 0) << ","
        << "\"clef_residency\":" << json_escape(ctx.decisions ? ctx.decisions->residency() : "disabled") << ","
        << "\"clef_pending\":" << (ctx.decisions ? ctx.decisions->pending():0) << ","
        << "\"active_slots\":" << st.active_slots << ","
        << "\"decoding_slots\":" << st.decoding_slots << ","
        << "\"prefilling_slots\":" << st.prefilling_slots << ","
        << "\"idle_warm_slots\":" << st.idle_warm_slots << ","
        << "\"waiting_requests\":" << st.waiting_requests << ","
        << "\"kv_pages_used\":" << st.kv_pages_used << ","
        << "\"kv_pages_total\":" << st.kv_pages_total << ","
        << "\"prefix_checkpoints\":" << st.prefix_checkpoints << ","
        << "\"protected_prefix_checkpoints\":" << st.protected_prefix_checkpoints << ","
        << "\"prefix_cache_hits\":" << st.prefix_cache_hits << ","
        << "\"visible_cache_hits\":" << st.visible_cache_hits << ","
        << "\"slot_affinity_hits\":" << st.slot_affinity_hits << ","
        << "\"total_cached_tokens\":" << st.total_cached_tokens << ","
        << "\"total_requests\":" << st.total_requests << ","
        << "\"requests_completed_total\":" << st.requests_completed_total << ","
        << "\"total_prefill_tokens\":" << st.total_prefill_tokens << ","
        << "\"total_decode_tokens\":" << st.total_decode_tokens << ","
        << "\"spec_dflash2_steps\":" << st.spec_dflash2_steps << ","
        << "\"spec_solo_mtp_steps\":" << st.spec_solo_mtp_steps << ","
        << "\"spec_suffix_steps\":" << st.spec_suffix_steps << ","
        << "\"spec_batch_mtp_steps\":" << st.spec_batch_mtp_steps << ","
        << "\"spec_batch_mtp_k1_steps\":" << st.spec_batch_mtp_k1_steps << ","
        << "\"spec_batch_mtp_k2_steps\":" << st.spec_batch_mtp_k2_steps << ","
        << "\"spec_batch_mtp_k3_steps\":" << st.spec_batch_mtp_k3_steps << ","
        << "\"spec_drafted_tokens\":" << st.spec_drafted_tokens << ","
        << "\"spec_accepted_tokens\":" << st.spec_accepted_tokens << ","
        << "\"prefix_coalesce_hits\":" << st.prefix_coalesce_hits << ","
        << "\"mixed_piggyback_waves\":" << st.mixed_piggyback_waves << ","
        << "\"mixed_piggyback_decode_tokens\":" << st.mixed_piggyback_decode_tokens << ","
        << "\"kv_disk_enabled\":" << (st.kv_disk_enabled ? "true" : "false") << ","
        << "\"kv_disk_entries\":" << st.kv_disk_entries << ","
        << "\"kv_disk_used_mb\":" << st.kv_disk_used_mb << ","
        << "\"kv_disk_hits\":" << st.kv_disk_hits << ","
        << "\"kv_disk_spills\":" << st.kv_disk_spills << ","
        << "\"kv_disk_restore_ms_last\":" << st.kv_disk_restore_ms_last << ","
        << "\"pid\":" << ctx.pid << ","
        << "\"host\":" << json_escape(ctx.host) << ","
        << "\"port\":" << ctx.port << ","
        << "\"uptime_sec\":" << (unix_timestamp() - ctx.created_ts) << ","
        << "\"session_id\":" << json_escape(ctx.session_id) << ","
        << "\"max_queue\":" << ctx.max_queue << ",";
    for (const HealthField& hf : ctx.backend->extra_health_fields()) {
        oss << json_escape(hf.key) << ":";
        switch (hf.kind) {
            case HealthField::Kind::BOOL:   oss << (hf.bval ? "true" : "false"); break;
            case HealthField::Kind::UINT64: oss << hf.uval; break;
            case HealthField::Kind::DOUBLE: oss << hf.dval; break;
            case HealthField::Kind::STRING: oss << json_escape(hf.sval); break;
        }
        oss << ",";
    }
    oss << "\"steering_vectors\":[";
    const auto& svecs = ctx.backend->steering_vectors();
    for (size_t i = 0u; i < svecs.size(); ++i) {
        if (i > 0u) oss << ",";
        oss << json_escape(svecs[i].name);
    }
    oss << "],"
        << "\"qwen4_card_defaults\":" << (ctx.qwen4_card_defaults ? "true" : "false") << ","
        << "\"chat_template_mode\":"
        << json_escape(ctx.use_jinja ? "jinja" : ctx.tokenizer->native_chat_mode_name()) << ","
        << "\"pcore_affinity\":" << json_escape(ctx.pcore_affinity) << ","
        << "\"gpu_allocated_gb\":" << ctx.backend->gpu_allocated_gb();
    if (include_slots) {
        struct timespec wall_ts{};
        clock_gettime(CLOCK_REALTIME, &wall_ts);
        const int64_t epoch_ms = (int64_t)wall_ts.tv_sec * 1000ll +
                                 (int64_t)(wall_ts.tv_nsec / 1000000l);
        oss << ",\"timestamp_ms\":" << epoch_ms
            << ",\"slots\":[";
        for (size_t i = 0u; i < st.slots.size(); ++i) {
            const SlotSnapshot& ss = st.slots[i];
            if (i > 0u) oss << ",";
            oss << "{\"slot_id\":" << ss.slot_id
                << ",\"state\":" << ss.state
                << ",\"state_name\":" << json_escape(slot_state_name(ss.state))
                << ",\"request_id\":" << ss.request_id
                << ",\"prompt_tokens\":" << ss.prompt_tokens
                << ",\"prefill_done\":" << ss.prefill_done
                << ",\"cached_tokens\":" << ss.cached_tokens
                << ",\"generated_tokens\":" << ss.generated_tokens
                << ",\"max_tokens\":" << ss.max_tokens
                << ",\"kv_pages\":" << ss.kv_pages
                << ",\"elapsed_ms\":" << ss.elapsed_ms
                << ",\"ttft_ms\":" << ss.ttft_ms
                << ",\"decode_tok_s\":" << ss.decode_tok_s
                << "}";
        }
        oss << "]";
    }
    oss << "}";
    return oss.str();
}

static void handle_health(int fd, const ServerContext& ctx) {
    send_json_response(fd, 200, "OK", build_telemetry_json(ctx, /*include_slots=*/false));
}

static void handle_stats(int fd, const ServerContext& ctx) {
    send_json_response(fd, 200, "OK", build_telemetry_json(ctx, /*include_slots=*/true));
}

static void handle_models(int fd, const ServerContext& ctx) {
    std::ostringstream oss;
    oss << "{\"object\":\"list\",\"data\":[{\"id\":" << json_escape(ctx.model_name)
        << ",\"object\":\"model\",\"created\":" << ctx.created_ts
        << ",\"owned_by\":\"sparkles\"}";
    if (ctx.decisions) {
        for (const char* id : {joint::model, joint::workers_model})
            oss << ",{\"id\":" << json_escape(id) << ",\"object\":\"model\",\"owned_by\":\"sparkles\"}";
    }
    for (const auto& sa : ctx.steering_aliases) {
        if (sa.alias.empty() || sa.alias == ctx.model_name) continue;
        oss << ",{\"id\":" << json_escape(sa.alias)
            << ",\"object\":\"model\",\"created\":" << ctx.created_ts
            << ",\"owned_by\":\"sparkles\"}";
    }
    oss << "]}";
    send_json_response(fd, 200, "OK", oss.str());
}

static bool has_nonempty_field(const JsonValue& obj, const char* key) {
    const JsonValue* v = obj.get(key);
    if (!v || v->is_null()) return false;
    if (v->is_array() && v->arr.empty()) return false;
    if (v->is_string() && v->sval.empty()) return false;
    return true;
}

static std::string infer_schema_type(const JsonValue* schema) {
    if (!schema || !schema->is_object()) return "";
    if (const JsonValue* tv = schema->get("type")) {
        if (tv->is_string()) {
            std::string s = tv->sval;
            for (char& c : s) if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
            return s;
        }
        if (tv->is_array()) {
            for (const auto& item : tv->arr) {
                if (item.is_string() && item.sval != "null") {
                    std::string s = item.sval;
                    for (char& c : s) if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
                    return s;
                }
            }
            return "null";
        }
    }
    for (const char* ukey : {"anyOf", "oneOf"}) {
        if (const JsonValue* uv = schema->get(ukey)) {
            if (uv->is_array()) {
                for (const auto& ch : uv->arr) {
                    std::string t = infer_schema_type(&ch);
                    if (!t.empty() && t != "null") return t;
                }
            }
        }
    }
    if (schema->get("properties")) return "object";
    if (schema->get("items")) return "array";
    if (const JsonValue* ev = schema->get("enum")) {
        if (ev->is_array()) {
            bool any = false, all_str = true, all_bool = true, all_int = true, all_num = true;
            for (const auto& item : ev->arr) {
                if (item.is_null()) continue;
                any = true;
                if (!item.is_string()) all_str = false;
                if (!item.is_bool()) all_bool = false;
                if (!(item.is_number() && (item.has_int64 || item.has_uint64))) all_int = false;
                if (!item.is_number()) all_num = false;
            }
            if (!any) return "null";
            if (all_str) return "string";
            if (all_bool) return "boolean";
            if (all_int) return "integer";
            if (all_num) return "number";
        }
    }
    return "";
}

struct ParsedTools {
    std::vector<JsonValue>   normalized_tools;
    std::vector<std::string> tools_json;
    ToolParamSchemaMap       param_types;
    ToolPolicy               policy;
    bool                     parse_tool_calls = false;
};

static bool parse_tools_and_choice(const JsonValue& body, ParsedTools& out, std::string& err) {
    if (has_nonempty_field(body, "functions") || has_nonempty_field(body, "function_call")) {
        err = "Legacy 'functions'/'function_call' are not supported; use OpenAI 'tools' and 'tool_choice'";
        return false;
    }

    std::vector<JsonValue> all_tools;
    if (const JsonValue* tv = body.get("tools")) {
        if (!tv->is_null()) {
            if (!tv->is_array()) {
                err = "'tools' must be an array";
                return false;
            }
            for (const auto& item : tv->arr) {
                if (!item.is_object()) {
                    err = "Each entry in 'tools' must be an object";
                    return false;
                }
                JsonValue norm;
                const JsonValue* fn_v = nullptr;
                const JsonValue* type_v = item.get("type");
                if (type_v && !type_v->is_null()) {
                    if (!type_v->is_string() || type_v->sval != "function") {
                        err = "Only tool type 'function' is supported";
                        return false;
                    }
                    fn_v = item.get("function");
                    if (!fn_v || !fn_v->is_object()) {
                        err = "Each function tool must have an object 'function' field";
                        return false;
                    }
                    norm = item;
                } else if (const JsonValue* fv = item.get("function")) {
                    if (!fv->is_object()) {
                        err = "Tool 'function' field must be an object";
                        return false;
                    }
                    fn_v = fv;
                    JsonValue tstr; tstr.type = JsonValue::STRING; tstr.sval = "function";
                    norm.set("type", std::move(tstr));
                    norm.set("function", *fv);
                } else {
                    fn_v = &item;
                    JsonValue tstr; tstr.type = JsonValue::STRING; tstr.sval = "function";
                    norm.set("type", std::move(tstr));
                    norm.set("function", item);
                }

                const JsonValue* name_v = fn_v->get("name");
                if (!name_v || !name_v->is_string() || name_v->sval.empty()) {
                    err = "Each tool function must have a non-empty string 'name'";
                    return false;
                }
                all_tools.push_back(std::move(norm));
            }
        }
    }

    std::string choice_mode = "auto";
    std::string forced_fn_name;
    if (const JsonValue* tc = body.get("tool_choice")) {
        if (!tc->is_null()) {
            if (tc->is_string()) {
                if (tc->sval != "auto" && tc->sval != "none" && tc->sval != "required") {
                    err = "'tool_choice' string must be 'auto', 'none', or 'required'";
                    return false;
                }
                choice_mode = tc->sval;
            } else if (tc->is_object()) {
                const JsonValue* ct = tc->get("type");
                const JsonValue* cf = tc->get("function");
                if (!ct || !ct->is_string() || ct->sval != "function" || !cf || !cf->is_object()) {
                    err = "'tool_choice' object must have type='function' and object 'function'";
                    return false;
                }
                const JsonValue* cn = cf->get("name");
                if (!cn || !cn->is_string() || cn->sval.empty()) {
                    err = "'tool_choice.function.name' must be a non-empty string";
                    return false;
                }
                choice_mode = "named";
                forced_fn_name = cn->sval;
            } else {
                err = "'tool_choice' must be a string or function selector object";
                return false;
            }
        }
    }

    if (choice_mode == "none") {
        out.parse_tool_calls = false;
        return true;
    }
    if (choice_mode == "required" && all_tools.empty()) {
        err = "'tool_choice' is 'required' but no 'tools' were provided";
        return false;
    }
    if (choice_mode == "named") {
        std::vector<JsonValue> filtered;
        for (const auto& t : all_tools) {
            const JsonValue* fn = t.get("function");
            const JsonValue* nm = fn ? fn->get("name") : nullptr;
            if (nm && nm->is_string() && nm->sval == forced_fn_name) {
                filtered.push_back(t);
            }
        }
        if (filtered.empty()) {
            err = "'tool_choice' references unknown function '" + forced_fn_name + "'";
            return false;
        }
        all_tools = std::move(filtered);
    }

    out.normalized_tools = std::move(all_tools);
    out.tools_json.reserve(out.normalized_tools.size());
    for (const auto& t : out.normalized_tools) {
        out.tools_json.push_back(t.to_json(true));
        const JsonValue* fn = t.get("function");
        const JsonValue* nm = fn ? fn->get("name") : nullptr;
        const JsonValue* params = fn ? fn->get("parameters") : nullptr;
        const JsonValue* props = (params && params->is_object()) ? params->get("properties") : nullptr;
        if (nm && nm->is_string()) {
            out.policy.allowed_names.insert(nm->sval);
            if (props && props->is_object()) {
                auto& pmap = out.param_types[nm->sval];
                for (const auto& kv : props->obj) {
                    std::string stype = infer_schema_type(&kv.second);
                    if (!stype.empty()) pmap[kv.first] = std::move(stype);
                }
            }
        }
    }
    out.parse_tool_calls = !out.normalized_tools.empty();
    if (!out.parse_tool_calls) {
        out.policy.mode = ToolChoiceMode::NONE;
    } else if (choice_mode == "required") {
        out.policy.mode = ToolChoiceMode::REQUIRED;
    } else if (choice_mode == "named") {
        out.policy.mode = ToolChoiceMode::NAMED;
        out.policy.required_name = forced_fn_name;
    } else {
        out.policy.mode = ToolChoiceMode::AUTO;
    }
    return true;
}

static bool serialize_json_bounded(const JsonValue& v, bool python_spacing, size_t max_bytes,
                                   std::string& out, int depth = 0) {
    if (depth > 64) return false;
    auto push_sv = [&](std::string_view sv) -> bool {
        if (sv.size() > max_bytes || out.size() + sv.size() > max_bytes) return false;
        out.append(sv.data(), sv.size());
        return true;
    };
    auto push_escaped = [&](std::string_view sv) -> bool {
        if (!push_sv("\"")) return false;
        size_t chunk_start = 0u;
        for (size_t i = 0u; i < sv.size(); ++i) {
            unsigned char c = (unsigned char)sv[i];
            if (c >= 0x20u && c != '"' && c != '\\') continue;
            if (i > chunk_start && !push_sv(sv.substr(chunk_start, i - chunk_start))) return false;
            switch (c) {
                case '"':  if (!push_sv("\\\"")) return false; break;
                case '\\': if (!push_sv("\\\\")) return false; break;
                case '\b': if (!push_sv("\\b"))  return false; break;
                case '\f': if (!push_sv("\\f"))  return false; break;
                case '\n': if (!push_sv("\\n"))  return false; break;
                case '\r': if (!push_sv("\\r"))  return false; break;
                case '\t': if (!push_sv("\\t"))  return false; break;
                default: {
                    char buf[8];
                    snprintf(buf, sizeof(buf), "\\u%04x", (unsigned)c);
                    if (!push_sv(buf)) return false;
                    break;
                }
            }
            chunk_start = i + 1u;
        }
        if (chunk_start < sv.size() && !push_sv(sv.substr(chunk_start))) return false;
        return push_sv("\"");
    };

    const char* item_sep = python_spacing ? ", " : ",";
    const char* kv_sep   = python_spacing ? ": " : ":";
    switch (v.type) {
        case JsonValue::NUL:  return push_sv("null");
        case JsonValue::BOOL: return push_sv(v.bval ? "true" : "false");
        case JsonValue::NUMBER: {
            if (v.has_int64)  return push_sv(std::to_string(v.ival));
            if (v.has_uint64) return push_sv(std::to_string(v.uval));
            if (!v.num_raw.empty()) return push_sv(v.num_raw);
            if (!std::isfinite(v.nval)) return push_sv("null");
            char buf[64];
            snprintf(buf, sizeof(buf), "%.17g", v.nval);
            return push_sv(buf);
        }
        case JsonValue::STRING:
            return push_escaped(v.sval);
        case JsonValue::ARRAY:
            if (!push_sv("[")) return false;
            for (size_t i = 0u; i < v.arr.size(); ++i) {
                if (i > 0u && !push_sv(item_sep)) return false;
                if (!serialize_json_bounded(v.arr[i], python_spacing, max_bytes, out, depth + 1)) return false;
            }
            return push_sv("]");
        case JsonValue::OBJECT: {
            if (!push_sv("{")) return false;
            bool first = true;
            if (!v.obj_keys.empty()) {
                for (const auto& k : v.obj_keys) {
                    auto it = v.obj.find(k);
                    if (it == v.obj.end()) continue;
                    if (!first && !push_sv(item_sep)) return false;
                    first = false;
                    if (!push_escaped(k) || !push_sv(kv_sep)) return false;
                    if (!serialize_json_bounded(it->second, python_spacing, max_bytes, out, depth + 1)) return false;
                }
            } else {
                for (const auto& kv : v.obj) {
                    if (!first && !push_sv(item_sep)) return false;
                    first = false;
                    if (!push_escaped(kv.first) || !push_sv(kv_sep)) return false;
                    if (!serialize_json_bounded(kv.second, python_spacing, max_bytes, out, depth + 1)) return false;
                }
            }
            return push_sv("}");
        }
    }
    return push_sv("null");
}

static bool parse_assistant_tool_calls(const JsonValue* tcv,
                                       const ToolReplayCache* replay_cache,
                                       std::vector<ChatToolCall>& out,
                                       size_t& total_text_bytes,
                                       size_t max_prompt_bytes,
                                       std::string& err,
                                       bool preserve_json_strings = false) {
    if (!tcv || tcv->is_null()) return true;
    if (!tcv->is_array()) {
        err = "'tool_calls' must be an array";
        return false;
    }
    for (const auto& item : tcv->arr) {
        if (!item.is_object()) {
            err = "Each entry in 'tool_calls' must be an object";
            return false;
        }
        ChatToolCall tc{};
        const std::string* id_ptr = nullptr;
        if (const JsonValue* idv = item.get("id")) {
            if (!idv->is_null()) {
                if (!idv->is_string()) { err = "'tool_calls[].id' must be a string"; return false; }
                id_ptr = &idv->sval;
            }
        }
        const JsonValue* fn_obj = item.get("function");
        const JsonValue* name_v = nullptr;
        const JsonValue* args_v = nullptr;
        if (fn_obj && !fn_obj->is_null()) {
            if (!fn_obj->is_object()) { err = "'tool_calls[].function' must be an object"; return false; }
            name_v = fn_obj->get("name");
            args_v = fn_obj->get("arguments");
        } else {
            name_v = item.get("name");
            args_v = item.get("arguments");
        }
        if (!name_v || !name_v->is_string() || name_v->sval.empty()) {
            err = "Each tool call must have a non-empty string function 'name'";
            return false;
        }
        const size_t id_len = id_ptr ? id_ptr->size() : 0u;
        const size_t name_len = name_v->sval.size();
        const size_t avail_hdr = max_prompt_bytes - total_text_bytes;
        if (id_len > avail_hdr || name_len > avail_hdr - id_len) {
            err = "Prompt byte length exceeds context limit";
            return false;
        }
        if (id_ptr) tc.id = *id_ptr;
        tc.name = name_v->sval;
        total_text_bytes += name_len + id_len;

        /* Avoid copying *args_v when it is already a JSON object; bound JSON string parsing before allocating */
        JsonValue parsed_args_obj;
        parsed_args_obj.type = JsonValue::OBJECT;
        const JsonValue* args_ptr = &parsed_args_obj;
        if (args_v && !args_v->is_null()) {
            if (args_v->is_string()) {
                const std::string& raw_s = args_v->sval;
                size_t a = 0; while (a < raw_s.size() && (unsigned char)raw_s[a] <= ' ') ++a;
                size_t b = raw_s.size(); while (b > a && (unsigned char)raw_s[b - 1] <= ' ') --b;
                if (b > a) {
                    if (b - a > max_prompt_bytes - total_text_bytes) {
                        err = "Prompt byte length exceeds context limit";
                        return false;
                    }
                    std::string perr;
                    if (!JsonParser::parse(std::string_view(raw_s.data() + a, b - a), parsed_args_obj, &perr) ||
                        !parsed_args_obj.is_object()) {
                        err = "Tool call 'arguments' string must be a valid JSON object";
                        return false;
                    }
                }
            } else if (args_v->is_object()) {
                args_ptr = args_v;
            } else {
                err = "Tool call 'arguments' must be a JSON object or JSON object string";
                return false;
            }
        }

        auto append_arg = [&](const std::string& k, const JsonValue& v) -> bool {
            if (k.size() > max_prompt_bytes - total_text_bytes) {
                err = "Prompt byte length exceeds context limit";
                return false;
            }
            const size_t val_budget = (max_prompt_bytes - total_text_bytes) - k.size();
            std::string val_s;
            if (v.is_string() && !preserve_json_strings) {
                if (v.sval.size() > val_budget) {
                    err = "Prompt byte length exceeds context limit";
                    return false;
                }
                val_s = v.sval;
            } else {
                if (!serialize_json_bounded(v, true, val_budget, val_s)) {
                    err = "Prompt byte length exceeds context limit";
                    return false;
                }
            }
            total_text_bytes += k.size() + val_s.size();
            tc.arguments.emplace_back(k, std::move(val_s));
            return true;
        };

        const auto& keys = args_ptr->obj_keys;
        if (!keys.empty()) {
            for (const auto& k : keys) {
                auto it = args_ptr->obj.find(k);
                if (it == args_ptr->obj.end()) continue;
                if (!append_arg(k, it->second)) return false;
            }
        } else {
            for (const auto& kv : args_ptr->obj) {
                if (!append_arg(kv.first, kv.second)) return false;
            }
        }

        if (replay_cache && !tc.id.empty()) {
            const size_t remaining = max_prompt_bytes - total_text_bytes;
            std::string canon_json;
            if (serialize_json_bounded(*args_ptr, false, std::min<size_t>(max_prompt_bytes, 1u * 1024u * 1024u), canon_json)) {
                bool exceeded = false;
                std::string raw_xml;
                if (replay_cache->lookup_bounded(tc.id, tc.name, canon_json, remaining, raw_xml, exceeded)) {
                    total_text_bytes += raw_xml.size();
                    tc.raw_xml_override = std::move(raw_xml);
                } else if (exceeded) {
                    err = "Prompt byte length exceeds context limit";
                    return false;
                }
            }
        }
        out.push_back(std::move(tc));
    }
    return true;
}

static bool render_via_jinja(const ServerContext& ctx,
                             const JsonValue& msgs_v,
                             const ParsedTools& ptools,
                             const ChatTemplateOptions& topts,
                             const JsonValue* ctk,
                             uint32_t max_ctx,
                             RenderedChat& out,
                             std::string& err) {
    JinjaDict globals;

    /* Build messages list for Jinja, parsing OpenAI JSON-string tool_calls[].function.arguments into dicts */
    std::vector<JinjaVal> jmsgs;
    jmsgs.reserve(msgs_v.arr.size());
    for (const auto& mv : msgs_v.arr) {
        JinjaVal jm = JinjaVal::from_json(mv);
        if (jm.kind == JinjaVal::DICT && jm.dval) {
            if (JinjaVal* tcs = jm.dval->find_mut("tool_calls")) {
                if (tcs->kind == JinjaVal::LIST && tcs->lval) {
                    for (auto& tc : *tcs->lval) {
                        if (tc.kind != JinjaVal::DICT || !tc.dval) continue;
                        JinjaVal* fn = tc.dval->find_mut("function");
                        JinjaVal* av = (fn && fn->kind == JinjaVal::DICT && fn->dval)
                                           ? fn->dval->find_mut("arguments")
                                           : tc.dval->find_mut("arguments");
                        if (av && av->kind == JinjaVal::STR) {
                            JsonValue parsed;
                            std::string s = av->sval;
                            size_t a = 0; while (a < s.size() && (unsigned char)s[a] <= ' ') ++a;
                            size_t b = s.size(); while (b > a && (unsigned char)s[b - 1] <= ' ') --b;
                            if (b == a) {
                                *av = JinjaVal::make_dict();
                            } else if (JsonParser::parse(s.substr(a, b - a), parsed) && parsed.is_object()) {
                                *av = JinjaVal::from_json(parsed);
                            }
                        }
                    }
                }
            }
        }
        jmsgs.push_back(std::move(jm));
    }
    globals.set("messages", JinjaVal::make_list(std::move(jmsgs)));

    if (!ptools.normalized_tools.empty()) {
        std::vector<JinjaVal> jtools;
        jtools.reserve(ptools.normalized_tools.size());
        for (const auto& t : ptools.normalized_tools) jtools.push_back(JinjaVal::from_json(t));
        globals.set("tools", JinjaVal::make_list(std::move(jtools)));
    } else {
        globals.set("tools", JinjaVal::make_none());
    }

    globals.set("add_generation_prompt", JinjaVal::make_bool(topts.add_generation_prompt));
    if (topts.enable_thinking < 0) globals.set("enable_thinking", JinjaVal::make_none());
    else globals.set("enable_thinking", JinjaVal::make_bool(topts.enable_thinking != 0));
    if (topts.reasoning_effort.empty()) globals.set("reasoning_effort", JinjaVal::make_none());
    else globals.set("reasoning_effort", JinjaVal::make_str(topts.reasoning_effort));
    globals.set("preserve_thinking", JinjaVal::make_bool(topts.preserve_thinking));

    if (ctk && ctk->is_object()) {
        for (const auto& k : ctk->obj_keys) {
            if (k == "enable_thinking" || k == "reasoning_effort" || k == "preserve_thinking" ||
                k == "messages" || k == "tools" || k == "add_generation_prompt") continue;
            auto it = ctk->obj.find(k);
            if (it != ctk->obj.end()) globals.set(k, JinjaVal::from_json(it->second));
        }
    }

    std::vector<JinjaSegment> segs;
    if (!ctx.jinja_tpl->render_segments(globals, segs, &err)) {
        return false;
    }
    /* Tokenize each segment with its exact allow_special provenance (template scaffolding = true,
     * request data such as messages/tool results/tool schemas = false) to preserve anti-injection!
     * max_ctx == 0 disables the token-count cap (used by count_tokens, bounded by HTTP/prompt byte limits). */
    const size_t token_limit = (max_ctx > 0u) ? ((size_t)max_ctx - 1u) : 0u;
    for (const auto& seg : segs) {
        if (seg.text.empty()) continue;
        if (!ctx.tokenizer->encode_bounded(seg.text, seg.allow_special, token_limit, out.token_ids)) {
            out.truncated_by_limit = true;
            return true;
        }
    }

    /* Let the model's tokenizer adapter annotate open reasoning tags & turn boundaries */
    ctx.tokenizer->annotate_jinja_render(out);
    return true;
}

using ReleaseFdFn = std::function<void(int)>;

/* Shared CPU-only chat message/tool/thinking parser & template renderer used by both
 * POST /v1/chat/completions and POST /tokenize (messages mode).
 * token_limit_ctx == 0 disables the max_ctx token-count cap (bounded by max_prompt_bytes). */
static bool parse_and_render_chat_messages(const JsonValue& body,
                                           const ServerContext& ctx,
                                           size_t max_prompt_bytes,
                                           uint32_t token_limit_ctx,
                                           bool allow_add_generation_prompt,
                                           ParsedTools& ptools,
                                           RenderedChat& rendered,
                                           std::string& err,
                                           uint32_t* out_thinking_budget_tokens = nullptr,
                                           std::shared_ptr<const JsonSchemaGrammar>* out_grammar = nullptr,
                                           bool* out_allow_think_before_grammar = nullptr) {
    if (out_thinking_budget_tokens) *out_thinking_budget_tokens = 0u;
    if (out_grammar) out_grammar->reset();
    if (out_allow_think_before_grammar) *out_allow_think_before_grammar = true;
    if (!parse_tools_and_choice(body, ptools, err)) {
        return false;
    }

    const JsonValue* msgs_v = body.get("messages");
    if (!msgs_v || !msgs_v->is_array() || msgs_v->arr.empty()) {
        err = "Field 'messages' must be a non-empty array";
        return false;
    }

    size_t total_text_bytes = 0u;
    for (const auto& tj : ptools.tools_json) total_text_bytes += tj.size();
    if (total_text_bytes > max_prompt_bytes) {
        err = "Tool definitions byte length exceeds context limit";
        return false;
    }

    std::vector<ChatMessage> messages;
    messages.reserve(msgs_v->arr.size());
    size_t req_image_count = 0u;
    bool any_image = false;
    for (const auto& mv : msgs_v->arr) {
        if (!mv.is_object()) {
            err = "Each message must be an object";
            return false;
        }
        const JsonValue* rv_role = mv.get("role");
        if (!rv_role || !rv_role->is_string()) {
            err = "Each message must have a string 'role'";
            return false;
        }
        const std::string& role = rv_role->sval;
        if (role == "function" || has_nonempty_field(mv, "function_call")) {
            err = "Legacy 'function'/'function_call' messages are not supported; use role='tool' and 'tool_calls'";
            return false;
        }
        if (role != "system" && role != "developer" && role != "user" &&
            role != "assistant" && role != "tool") {
            err = "Unsupported message role: '" + role + "'";
            return false;
        }
        if (role != "assistant" && has_nonempty_field(mv, "tool_calls")) {
            err = "'tool_calls' is only valid on assistant messages";
            return false;
        }
        if (role != "tool" && has_nonempty_field(mv, "tool_call_id")) {
            err = "'tool_call_id' is only valid on tool messages";
            return false;
        }

        ChatMessage m;
        m.role = role;
        bool msg_has_image = false;
        if (!extract_message_content(mv.get("content"), ctx.backend, req_image_count,
                                     m.content, m.parts, msg_has_image, err,
                                     role != "assistant")) {
            return false;
        }
        if (msg_has_image && role == "assistant") {
            err = "Image content parts are not supported in assistant messages";
            return false;
        }
        if (msg_has_image) any_image = true;
        if (role == "tool") {
            if (const JsonValue* cid = mv.get("tool_call_id")) {
                if (!cid->is_null()) {
                    if (!cid->is_string()) { err = "'tool_call_id' must be a string"; return false; }
                    m.tool_call_id = cid->sval;
                }
            }
        }
        if (role == "assistant") {
            /* Mistral V15 [ARGS] replays JSON objects; preserve JSON string quoting on
             * ToolReplayCache misses so string values like "123", "true", "false", "null",
             * "3.14", "{}", "[]" are never unquoted into JSON primitives/containers. */
            const bool preserve_json_strings = (ctx.backend->caps().model_arch == "m5");
            if (!parse_assistant_tool_calls(mv.get("tool_calls"), ctx.tool_cache, m.tool_calls,
                                            total_text_bytes, max_prompt_bytes, err,
                                            preserve_json_strings)) {
                return false;
            }
        }
        if (const JsonValue* rv = mv.get("reasoning_content")) {
            if (!rv->is_null()) {
                if (!rv->is_string()) { err = "'reasoning_content' must be a string"; return false; }
                m.reasoning_content = rv->sval;
                m.has_reasoning = true;
            }
        } else if (const JsonValue* rv2 = mv.get("reasoning")) {
            if (!rv2->is_null()) {
                if (!rv2->is_string()) { err = "'reasoning' must be a string"; return false; }
                m.reasoning_content = rv2->sval;
                m.has_reasoning = true;
            }
        }
        total_text_bytes += m.content.size() + m.reasoning_content.size() + m.tool_call_id.size();
        if (total_text_bytes > max_prompt_bytes) {
            err = "Prompt byte length exceeds context limit";
            return false;
        }
        messages.push_back(std::move(m));
    }

    ChatTemplateOptions topts{};
    topts.tools_json = ptools.tools_json;
    auto valid_effort = [&](const std::string& e) -> bool {
        return ctx.tokenizer->is_valid_reasoning_effort(e);
    };
    const std::string valid_efforts_msg = std::string("must be one of: ") + ctx.tokenizer->valid_reasoning_efforts_desc();
    const JsonValue* ctk = body.get("chat_template_kwargs");
    if (ctk) {
        if (!ctk->is_null()) {
            if (!ctk->is_object()) {
                err = "'chat_template_kwargs' must be an object";
                return false;
            }
            if (const JsonValue* et2 = ctk->get("enable_thinking")) {
                if (!et2->is_null()) {
                    if (!et2->is_bool()) {
                        err = "'chat_template_kwargs.enable_thinking' must be a boolean";
                        return false;
                    }
                    topts.enable_thinking = et2->bval ? 1 : 0;
                }
            }
            if (const JsonValue* re2 = ctk->get("reasoning_effort")) {
                if (!re2->is_null()) {
                    if (!re2->is_string()) {
                        err = "'chat_template_kwargs.reasoning_effort' must be a string";
                        return false;
                    }
                    if (!valid_effort(re2->sval)) {
                        err = "'chat_template_kwargs.reasoning_effort' " + valid_efforts_msg;
                        return false;
                    }
                    topts.reasoning_effort = re2->sval;
                }
            }
            if (const JsonValue* pt2 = ctk->get("preserve_thinking")) {
                if (!pt2->is_null()) {
                    if (!pt2->is_bool()) {
                        err = "'chat_template_kwargs.preserve_thinking' must be a boolean";
                        return false;
                    }
                    topts.preserve_thinking = pt2->bval;
                }
            }
            if (allow_add_generation_prompt) {
                if (const JsonValue* agp2 = ctk->get("add_generation_prompt")) {
                    if (!agp2->is_null()) {
                        if (!agp2->is_bool()) {
                            err = "'chat_template_kwargs.add_generation_prompt' must be a boolean";
                            return false;
                        }
                        topts.add_generation_prompt = agp2->bval;
                    }
                }
            }
        }
    }
    if (const JsonValue* et = body.get("enable_thinking")) {
        if (!et->is_null()) {
            if (!et->is_bool()) {
                err = "'enable_thinking' must be a boolean";
                return false;
            }
            topts.enable_thinking = et->bval ? 1 : 0;
        }
    }
    if (const JsonValue* re = body.get("reasoning_effort")) {
        if (!re->is_null()) {
            if (!re->is_string()) {
                err = "'reasoning_effort' must be a string";
                return false;
            }
            if (!valid_effort(re->sval)) {
                err = "'reasoning_effort' " + valid_efforts_msg;
                return false;
            }
            topts.reasoning_effort = re->sval;
        }
    }
    int thinking_obj_enable = -1;
    uint32_t thinking_budget_tokens = 0u;
    if (const JsonValue* thv = body.get("thinking")) {
        if (!thv->is_null()) {
            if (!thv->is_object()) {
                err = "'thinking' must be a JSON object";
                return false;
            }
            const JsonValue* tv = thv->get("type");
            if (!tv || !tv->is_string()) {
                err = "'thinking.type' must be a string";
                return false;
            }
            if (tv->sval == "enabled" || tv->sval == "adaptive") {
                thinking_obj_enable = 1;
                if (const JsonValue* bv = thv->get("budget_tokens")) {
                    if (!bv->is_null()) {
                        int64_t bval = 0;
                        if (!bv->try_int64(bval) || bval <= 0) {
                            err = "'thinking.budget_tokens' must be a positive integer";
                            return false;
                        }
                        const int64_t cap = (token_limit_ctx > 0u)
                            ? (int64_t)token_limit_ctx
                            : (int64_t)std::numeric_limits<uint32_t>::max();
                        thinking_budget_tokens = (uint32_t)std::min<int64_t>(bval, cap);
                    }
                }
            } else if (tv->sval == "disabled") {
                thinking_obj_enable = 0;
                if (const JsonValue* bv = thv->get("budget_tokens")) {
                    if (!bv->is_null()) {
                        err = "'thinking.budget_tokens' cannot be set when 'thinking.type' is 'disabled'";
                        return false;
                    }
                }
            } else {
                err = "'thinking.type' must be 'enabled', 'adaptive', or 'disabled'";
                return false;
            }
        }
    }
    if (thinking_obj_enable != -1) {
        if (topts.enable_thinking != -1 && topts.enable_thinking != thinking_obj_enable) {
            err = "Conflicting 'thinking' and 'enable_thinking' settings";
            return false;
        }
        topts.enable_thinking = thinking_obj_enable;
    }
    if (out_thinking_budget_tokens) *out_thinking_budget_tokens = thinking_budget_tokens;
    const bool effort_is_off = (topts.reasoning_effort == "off" || topts.reasoning_effort == "none");
    if ((topts.enable_thinking == 0 && !topts.reasoning_effort.empty() && !effort_is_off) ||
        (topts.enable_thinking == 1 && effort_is_off)) {
        err = (thinking_obj_enable != -1)
            ? "Conflicting 'thinking' and 'reasoning_effort' settings"
            : "Conflicting 'enable_thinking' and 'reasoning_effort' settings";
        return false;
    }
    if (const JsonValue* pt = body.get("preserve_thinking")) {
        if (!pt->is_null()) {
            if (!pt->is_bool()) {
                err = "'preserve_thinking' must be a boolean";
                return false;
            }
            topts.preserve_thinking = pt->bval;
        }
    }
    if (allow_add_generation_prompt) {
        if (const JsonValue* agp = body.get("add_generation_prompt")) {
            if (!agp->is_null()) {
                if (!agp->is_bool()) {
                    err = "'add_generation_prompt' must be a boolean";
                    return false;
                }
                topts.add_generation_prompt = agp->bval;
            }
        }
    }

    const bool explicit_disable_think = (topts.enable_thinking == 0 || effort_is_off);
    if (out_allow_think_before_grammar) *out_allow_think_before_grammar = !explicit_disable_think;

    std::shared_ptr<const JsonSchemaGrammar> compiled_grammar;
    if (const JsonValue* rf_v = body.get("response_format")) {
        if (!parse_and_compile_response_format(
                rf_v, /*flat_responses_api=*/false,
                compiled_grammar, topts.response_format_json_schema, err)) {
            return false;
        }
    }
    if (out_grammar) *out_grammar = std::move(compiled_grammar);

    /* Bounded tokenization via Jinja template (when active and text-only) or native model chat encoder */
    rendered = RenderedChat{};
    if (ctx.use_jinja && ctx.jinja_tpl && !any_image) {
        std::string rerr;
        if (!render_via_jinja(ctx, *msgs_v, ptools, topts, ctk, token_limit_ctx, rendered, rerr)) {
            err = "Chat template error: " + rerr;
            return false;
        }
    } else {
        const size_t token_limit = (token_limit_ctx > 0u) ? ((size_t)token_limit_ctx - 1u) : 0u;
        rendered = ctx.tokenizer->apply_chat_template(messages, topts, token_limit);
    }
    return true;
}

static void handle_chat_completions(int fd, const HttpRequest& req, const ServerContext& ctx,
                                    const ReleaseFdFn& release_fd, bool& fd_transferred) {
    JsonValue body;
    std::string jerr;
    if (!JsonParser::parse(req.body, body, &jerr) || !body.is_object()) {
        send_error(fd, 400, "Bad Request", "Invalid JSON body: " + jerr);
        return;
    }

    if (ctx.decisions && joint::is_model(body.str_or("model","")))
        return send_error(fd,400,"Bad Request","Clef only supports /v1/systemone");

    const uint32_t max_ctx = ctx.backend->caps().max_ctx;
    const size_t max_prompt_bytes = (size_t)max_ctx * 16u;
    ParsedTools ptools{};
    RenderedChat rendered{};
    std::string chat_err;
    uint32_t thinking_budget_tokens = 0u;
    std::shared_ptr<const JsonSchemaGrammar> compiled_grammar;
    bool allow_think_before_grammar = true;
    if (!parse_and_render_chat_messages(body, ctx, max_prompt_bytes, max_ctx,
                                        /*allow_add_generation_prompt=*/false,
                                        ptools, rendered, chat_err,
                                        &thinking_budget_tokens,
                                        &compiled_grammar,
                                        &allow_think_before_grammar)) {
        send_error(fd, 400, "Bad Request", chat_err);
        return;
    }
    if (compiled_grammar && !ctx.backend->caps().has_vocab_mask) {
        send_error(fd, 400, "Bad Request",
                   "Token-level structured outputs ('response_format') are not supported by backend '" +
                   ctx.backend->caps().model_arch + "'");
        return;
    }
    if (rendered.truncated_by_limit || rendered.token_ids.size() >= max_ctx) {
        send_error(fd, 400, "Bad Request", "Prompt exceeds max_ctx");
        return;
    }
    if (rendered.token_ids.empty()) {
        send_error(fd, 400, "Bad Request", "Empty tokenized prompt");
        return;
    }

    std::string perr;
    /* No max_tokens/max_completion_tokens: generate until EOS or the context limit (OpenAI semantics).
     * The old 512 default silently truncated Open WebUI / Codex answers. Pages are allocated on
     * demand, so this reserves nothing. */
    uint32_t max_tokens = max_ctx;
    bool has_mt = false;
    if (!parse_max_tokens_field(body, "max_tokens", has_mt, max_ctx, max_tokens, perr)) {
        send_error(fd, 400, "Bad Request", perr);
        return;
    }
    if (!has_mt) {
        bool has_mct = false;
        if (!parse_max_tokens_field(body, "max_completion_tokens", has_mct, max_ctx, max_tokens, perr)) {
            send_error(fd, 400, "Bad Request", perr);
            return;
        }
    }
    max_tokens = std::min(max_tokens, max_ctx);

    SamplingParams sp{};
    proto::SamplingPresenceFlags sp_flags{};
    if (!parse_sampling_params(body, sp, perr, &sp_flags)) {
        send_error(fd, 400, "Bad Request", perr);
        return;
    }
    bool use_card_defaults = false;
    if (!proto::parse_sampling_preset_flag(body, ctx.qwen4_card_defaults, use_card_defaults, perr)) {
        send_error(fd, 400, "Bad Request", perr);
        return;
    }
    if (use_card_defaults) {
        proto::apply_qwen4_card_defaults(sp, sp_flags, rendered.thinking_prefilled_open);
    } else if (ctx.backend) {
        proto::apply_backend_sampling_defaults(sp, sp_flags, ctx.backend->caps().default_min_p);
    }

    std::vector<std::string> stop_seqs;
    if (!parse_stop_sequences(body, stop_seqs, perr)) {
        send_error(fd, 400, "Bad Request", perr);
        return;
    }

    SteeringParams steer_p{};
    if (!parse_steering_params(body, ctx, steer_p, perr)) {
        send_error(fd, 400, "Bad Request", perr);
        return;
    }

    const bool stream = body.bool_or("stream", false);
    const std::string req_model = body.str_or("model", ctx.model_name);

    RequestSpec spec{};
    spec.prompt_tokens     = rendered.token_ids;
    spec.rendered_bytes    = rendered.rendered_bytes;
    spec.visible_bytes     = rendered.visible_bytes;
    spec.turn_checkpoints  = rendered.turn_token_offsets;
    spec.turn_byte_offsets = rendered.turn_byte_offsets;
    spec.turn_vis_offsets  = rendered.turn_vis_offsets;
    spec.rendered_boundaries.reserve(rendered.rendered_boundaries.size());
    for (const auto& b : rendered.rendered_boundaries) {
        spec.rendered_boundaries.push_back(KeyBoundary{b.key_byte_offset, b.token_offset});
    }
    spec.visible_boundaries.reserve(rendered.visible_boundaries.size());
    for (const auto& b : rendered.visible_boundaries) {
        spec.visible_boundaries.push_back(KeyBoundary{b.key_byte_offset, b.token_offset});
    }
    spec.images            = std::move(rendered.images);
    spec.max_tokens             = max_tokens;
    spec.thinking_budget_tokens = thinking_budget_tokens;
    spec.sampling               = sp;
    spec.steering               = steer_p;
    spec.start_in_think         = rendered.thinking_prefilled_open;
    spec.ignore_eos             = body.bool_or("ignore_eos", false);
    if (compiled_grammar) {
        spec.grammar                    = std::move(compiled_grammar);
        spec.vocab_trie                 = VocabTrieIndex::get_or_build(*ctx.tokenizer);
        spec.allow_think_before_grammar = allow_think_before_grammar;
    }

    const SparklesTokenizer* tok = ctx.tokenizer;
    const std::string vis_pre_gen = rendered.visible_prefix_before_gen;
    const bool think_open = rendered.thinking_prefilled_open;
    spec.build_visible_completion = [tok, vis_pre_gen, think_open](
        const std::vector<int32_t>& gen_toks, bool) -> std::string {
        return tok->build_completed_turn_visible_key(vis_pre_gen, gen_toks, think_open);
    };
    if (stream && ctx.sse_worker) {
        spec.wakeup = ctx.sse_worker->wakeup();
    }

    auto handle = ctx.scheduler->submit(std::move(spec));

    /* Check synchronous admission rejection (overloaded / shutting down) via dedicated flag
     * so a fast 1-token successful generation is NEVER consumed or discarded here! */
    if (handle->rejected.load(std::memory_order_acquire)) {
        TokenEvent imm{};
        std::string msg = "Server unavailable";
        if (handle->pop_event(imm) && !imm.error_message.empty()) msg = imm.error_message;
        send_error(fd, 503, "Service Unavailable", msg, "server_error");
        return;
    }

    const uint64_t req_seq = g_cmpl_counter.fetch_add(1ull);
    const std::string cmpl_id = "chatcmpl-" + std::to_string(req_seq);
    const int64_t created = unix_timestamp();
    const ToolChoiceMode req_tool_mode = ptools.policy.mode;

    StreamDecoderOptions dopts{};
    dopts.start_in_think       = rendered.thinking_prefilled_open;
    dopts.stop_seqs            = stop_seqs;
    dopts.skip_special_in_text = true;
    dopts.split_think          = true;
    dopts.parse_tool_calls     = ptools.parse_tool_calls;
    dopts.tool_param_types     = std::move(ptools.param_types);
    dopts.call_id_seed         = req_seq;
    dopts.tool_policy          = std::move(ptools.policy);

    if (stream && ctx.sse_worker) {
        auto conn = std::make_unique<SseConnection>();
        conn->fd            = fd;
        conn->proto         = SseProtocol::OPENAI_CHAT;
        conn->handle        = std::move(handle);
        conn->decoder       = tok->create_stream_decoder(dopts);
        conn->tool_cache    = ctx.tool_cache;
        conn->req_tool_mode = req_tool_mode;
        conn->prompt_toks   = (uint32_t)rendered.token_ids.size();

        conn->chunk_prefix.reserve(cmpl_id.size() + req_model.size() + 128u);
        conn->chunk_prefix.append("data: {\"id\":");
        append_json_escaped(conn->chunk_prefix, cmpl_id);
        conn->chunk_prefix.append(",\"object\":\"chat.completion.chunk\",\"created\":");
        conn->chunk_prefix.append(std::to_string(created));
        conn->chunk_prefix.append(",\"model\":");
        append_json_escaped(conn->chunk_prefix, req_model);
        conn->chunk_prefix.append(",\"choices\":[{\"index\":0,\"delta\":{");

        conn->out_buf.reserve(4096u);
        conn->out_buf.append(SSE_HTTP_HEADERS);
        /* Initial role chunk */
        conn->out_buf.append(conn->chunk_prefix);
        conn->out_buf.append("\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n");

        /* Atomically detach FD from HttpWorkerPool active set BEFORE handing ownership to AsyncSseWorker */
        if (release_fd) release_fd(fd);
        if (ctx.sse_worker->adopt(conn)) {
            fd_transferred = true;
        } else {
            /* Server shutting down during handoff: cancel handle & let caller close fd */
            if (conn && conn->handle) conn->handle->cancel();
            fd_transferred = false;
        }
        return;
    }

    std::unique_ptr<SparklesStreamDecoder> decoder_ptr = tok->create_stream_decoder(dopts);
    SparklesStreamDecoder& decoder = *decoder_ptr;

    auto record_completed_tools = [&]() {
        if (!ctx.tool_cache) return;
        for (const auto& cc : decoder.completed_tool_calls()) {
            ctx.tool_cache->put(cc.id, cc.name, cc.arguments_json, cc.raw_xml_body);
        }
    };

    /* Non-streaming chat completion */
    std::string full_reasoning;
    std::string full_content;
    uint32_t prompt_toks    = (uint32_t)rendered.token_ids.size();
    uint32_t cached_toks    = 0u;
    uint32_t comp_toks      = 0u;
    uint32_t reasoning_toks = 0u;
    std::string finish_reason = "stop";
    bool had_error = false;
    bool client_alive = true;
    std::string err_msg = "Generation failed";

    while (true) {
        TokenEvent ev{};
        bool timed_out = false;
        const bool got_event = handle->pop_event_for(ev, 200u, timed_out);
        if (!got_event && !timed_out) break;
        /* Check on every event: a steadily decoding request never reaches the timeout. */
        if (g_shutdown.load(std::memory_order_acquire) || is_client_disconnected(fd)) {
            client_alive = false;
            handle->cancel();
            break;
        }
        if (!got_event) continue;
        if (ev.prompt_tokens > 0u) prompt_toks = ev.prompt_tokens;
        cached_toks = ev.cached_tokens;
        if (ev.is_token) {
            comp_toks      = ev.completion_tokens;
            reasoning_toks = std::min(ev.reasoning_tokens, comp_toks);
            auto d = decoder.push_token(ev.token_id);
            if (decoder.has_tool_error()) {
                had_error = true;
                finish_reason = "tool_error";
                err_msg = decoder.tool_error();
                handle->cancel();
                break;
            }
            full_reasoning += d.reasoning;
            full_content   += d.content;
            if (d.hit_stop) {
                finish_reason = "stop";
                handle->complete_on_stop();
                break;
            }
        }
        if (ev.finished) {
            comp_toks      = ev.completion_tokens;
            reasoning_toks = std::min(ev.reasoning_tokens, comp_toks);
            had_error = ev.error;
            if (!ev.error_message.empty()) err_msg = ev.error_message;
            finish_reason = ev.finish_reason.empty() ? "stop" : ev.finish_reason;
            if (!had_error) {
                auto tail = decoder.finish();
                if (decoder.has_tool_error()) {
                    had_error = true;
                    finish_reason = "tool_error";
                    err_msg = decoder.tool_error();
                } else {
                    full_reasoning += tail.reasoning;
                    full_content   += tail.content;
                }
            }
            break;
        }
    }

    if (!client_alive) return;
    if (!had_error &&
        (req_tool_mode == ToolChoiceMode::REQUIRED || req_tool_mode == ToolChoiceMode::NAMED) &&
        !decoder.has_tool_calls()) {
        had_error = true;
        finish_reason = "tool_error";
        err_msg = "Model did not produce a required tool call";
    }
    if (had_error) {
        const bool overloaded = (finish_reason == "overloaded");
        const bool tool_err   = (finish_reason == "tool_error");
        send_error(fd, overloaded ? 503 : (tool_err ? 502 : 500),
                   overloaded ? "Service Unavailable" : (tool_err ? "Bad Gateway" : "Internal Server Error"),
                   err_msg, tool_err ? "tool_call_error" : "server_error");
        return;
    }

    record_completed_tools();
    const auto& ccalls = decoder.completed_tool_calls();
    if (!ccalls.empty() && finish_reason == "stop") {
        finish_reason = "tool_calls";
    }

    std::ostringstream oss;
    oss << "{\"id\":" << json_escape(cmpl_id)
        << ",\"object\":\"chat.completion\",\"created\":" << created
        << ",\"model\":" << json_escape(req_model)
        << ",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",";
    if (full_content.empty() && !ccalls.empty()) {
        oss << "\"content\":null";
    } else {
        oss << "\"content\":" << json_escape(full_content);
    }
    if (!full_reasoning.empty()) {
        oss << ",\"reasoning_content\":" << json_escape(full_reasoning);
    }
    if (!ccalls.empty()) {
        oss << ",\"tool_calls\":[";
        for (size_t i = 0u; i < ccalls.size(); ++i) {
            if (i > 0u) oss << ",";
            oss << "{\"id\":" << json_escape(ccalls[i].id)
                << ",\"type\":\"function\""
                << ",\"function\":{\"name\":" << json_escape(ccalls[i].name)
                << ",\"arguments\":" << json_escape(ccalls[i].arguments_json) << "}}";
        }
        oss << "]";
    }
    oss << "},\"finish_reason\":" << json_escape(finish_reason) << "}]"
        << ",\"usage\":" << build_usage_json(prompt_toks, comp_toks, cached_toks, reasoning_toks)
        << "}";
    send_json_response(fd, 200, "OK", oss.str());
}

static void handle_completions(int fd, const HttpRequest& req, const ServerContext& ctx,
                               const ReleaseFdFn& release_fd, bool& fd_transferred) {
    JsonValue body;
    std::string jerr;
    if (!JsonParser::parse(req.body, body, &jerr) || !body.is_object()) {
        send_error(fd, 400, "Bad Request", "Invalid JSON body: " + jerr);
        return;
    }
    if (ctx.decisions && joint::is_model(body.str_or("model","")))
        return send_error(fd,400,"Bad Request","Clef only supports /v1/systemone");

    const JsonValue* pv = body.get("prompt");
    if (!pv || pv->is_null()) {
        send_error(fd, 400, "Bad Request", "Missing 'prompt' field");
        return;
    }

    bool add_special_tokens = true;
    if (const JsonValue* asv = body.get("add_special_tokens")) {
        if (!asv->is_null()) {
            if (!asv->is_bool()) {
                send_error(fd, 400, "Bad Request", "Field 'add_special_tokens' must be a boolean");
                return;
            }
            add_special_tokens = asv->bval;
        }
    }

    const uint32_t max_ctx = ctx.backend->caps().max_ctx;
    const uint32_t vocab_sz = ctx.tokenizer->vocab_size();
    RequestSpec spec{};
    std::string prompt_str;
    if (pv->is_string()) {
        prompt_str = pv->sval;
        if (prompt_str.size() > (size_t)max_ctx * 16u) {
            send_error(fd, 400, "Bad Request", "Prompt byte length exceeds context limit");
            return;
        }
        std::string_view encode_sv = prompt_str;
        /* Mistral 5 (Tekken V15) raw-string /v1/completions parity with vLLM / SparkChonk:
         * prepend BOS <s> unless add_special_tokens=false or prompt is empty; consume a
         * single leading literal "<s>" when present to avoid double-BOS. */
        if (add_special_tokens && !prompt_str.empty() && ctx.backend->caps().model_arch == "m5") {
            const std::vector<int32_t> bos_toks = ctx.tokenizer->encode("<s>", true);
            if (bos_toks.size() == 1u && ctx.tokenizer->is_special_token(bos_toks[0])) {
                if (max_ctx <= 1u) {
                    send_error(fd, 400, "Bad Request", "Prompt exceeds max_ctx");
                    return;
                }
                spec.prompt_tokens.push_back(bos_toks[0]);
                if (encode_sv.size() >= 3u && std::memcmp(encode_sv.data(), "<s>", 3u) == 0) {
                    encode_sv.remove_prefix(3u);
                }
            }
        }
        if (!encode_sv.empty() &&
            !ctx.tokenizer->encode_bounded(encode_sv, false, (size_t)max_ctx - 1u, spec.prompt_tokens)) {
            send_error(fd, 400, "Bad Request", "Prompt exceeds max_ctx");
            return;
        }
        /* Raw completions use exact token-ID prefix matching (never raw byte-suffix splitting)
         * so BPE boundary merges across prefix/suffix edges can never alter prompt tokenization. */
    } else if (pv->is_array()) {
        if (pv->arr.size() >= max_ctx) {
            send_error(fd, 400, "Bad Request", "Prompt exceeds max_ctx");
            return;
        }
        spec.prompt_tokens.reserve(pv->arr.size());
        for (const auto& item : pv->arr) {
            int64_t tid = -1;
            if (!item.try_int64(tid) || tid < 0 || tid >= (int64_t)vocab_sz) {
                send_error(fd, 400, "Bad Request", "Each token ID in 'prompt' must be an integer in [0, vocab_size)");
                return;
            }
            spec.prompt_tokens.push_back((int32_t)tid);
        }
    } else {
        send_error(fd, 400, "Bad Request", "'prompt' must be a string or token ID array");
        return;
    }

    if (spec.prompt_tokens.empty()) {
        send_error(fd, 400, "Bad Request", "Empty prompt");
        return;
    }
    if (spec.prompt_tokens.size() >= max_ctx) {
        send_error(fd, 400, "Bad Request", "Prompt exceeds max_ctx");
        return;
    }

    std::string perr;
    uint32_t max_tokens = 128u;
    bool has_mt = false;
    if (!parse_max_tokens_field(body, "max_tokens", has_mt, max_ctx, max_tokens, perr)) {
        send_error(fd, 400, "Bad Request", perr);
        return;
    }
    spec.max_tokens = std::min(max_tokens, max_ctx);

    if (!parse_sampling_params(body, spec.sampling, perr)) {
        send_error(fd, 400, "Bad Request", perr);
        return;
    }

    std::vector<std::string> stop_seqs;
    if (!parse_stop_sequences(body, stop_seqs, perr)) {
        send_error(fd, 400, "Bad Request", perr);
        return;
    }

    if (!parse_steering_params(body, ctx, spec.steering, perr)) {
        send_error(fd, 400, "Bad Request", perr);
        return;
    }

    spec.ignore_eos = body.bool_or("ignore_eos", false);
    const bool stream = body.bool_or("stream", false);
    const bool echo   = body.bool_or("echo", false);
    const std::string req_model = body.str_or("model", ctx.model_name);

    int32_t req_logprobs = -1;
    if (const JsonValue* lv = body.get("logprobs")) {
        if (!lv->is_null()) {
            int64_t iv = -1;
            if (!lv->try_int64(iv) || iv < 0 || iv > 5) {
                send_error(fd, 400, "Bad Request", "Field 'logprobs' must be null or an integer in [0, 5]");
                return;
            }
            req_logprobs = (int32_t)iv;
        }
    }

    int32_t req_prompt_logprobs = -1;
    if (const JsonValue* plv = body.get("prompt_logprobs")) {
        if (!plv->is_null()) {
            int64_t iv = -1;
            if (!plv->try_int64(iv) || iv < 0 || iv > 5) {
                send_error(fd, 400, "Bad Request", "Field 'prompt_logprobs' must be null or an integer in [0, 5]");
                return;
            }
            req_prompt_logprobs = (int32_t)iv;
        }
    }

    const bool want_logprobs        = (req_logprobs >= 0);
    const bool want_prompt_lp_field = (req_prompt_logprobs >= 0);
    const bool need_prompt_logprobs = (want_logprobs && echo) || want_prompt_lp_field;
    const bool need_gen_logprobs    = want_logprobs && (spec.max_tokens > 0u);

    if ((want_logprobs || want_prompt_lp_field) && !ctx.backend->caps().has_prompt_logprobs) {
        send_error(fd, 501, "Not Implemented", "Prompt/token logprobs are not supported by this model backend");
        return;
    }
    if (stream && (want_logprobs || want_prompt_lp_field)) {
        send_error(fd, 400, "Bad Request", "Streaming with logprobs/prompt_logprobs is not supported on /v1/completions");
        return;
    }

    spec.return_prompt_logprobs = need_prompt_logprobs;
    spec.return_gen_logprobs    = need_gen_logprobs;

    std::vector<int32_t> prompt_tokens_copy;
    if (want_logprobs || want_prompt_lp_field || (echo && pv->is_array())) {
        prompt_tokens_copy = spec.prompt_tokens;
        if (echo && pv->is_array()) {
            prompt_str = sanitize_utf8_for_json(ctx.tokenizer->decode(prompt_tokens_copy, false));
        }
    }

    const uint32_t init_prompt_toks = (uint32_t)spec.prompt_tokens.size();
    if (stream && ctx.sse_worker) {
        spec.wakeup = ctx.sse_worker->wakeup();
    }
    auto handle = ctx.scheduler->submit(std::move(spec));

    if (handle->rejected.load(std::memory_order_acquire)) {
        TokenEvent imm{};
        std::string msg = "Server unavailable";
        if (handle->pop_event(imm) && !imm.error_message.empty()) msg = imm.error_message;
        send_error(fd, 503, "Service Unavailable", msg, "server_error");
        return;
    }

    const std::string cmpl_id = "cmpl-" + std::to_string(g_cmpl_counter.fetch_add(1ull));
    const int64_t created = unix_timestamp();

    /* Explicit non-chat decoding mode: split_think=false so reasoning tags & text are NEVER dropped! */
    StreamDecoderOptions raw_dopts{};
    raw_dopts.start_in_think       = false;
    raw_dopts.stop_seqs            = stop_seqs;
    raw_dopts.skip_special_in_text = false;
    raw_dopts.split_think          = false;
    raw_dopts.parse_tool_calls     = false;

    if (stream && ctx.sse_worker) {
        auto conn = std::make_unique<SseConnection>();
        conn->fd          = fd;
        conn->proto       = SseProtocol::OPENAI_COMPLETIONS;
        conn->handle      = std::move(handle);
        conn->decoder     = ctx.tokenizer->create_stream_decoder(raw_dopts);
        conn->prompt_toks = init_prompt_toks;

        conn->chunk_prefix.reserve(cmpl_id.size() + req_model.size() + 128u);
        conn->chunk_prefix.append("data: {\"id\":");
        append_json_escaped(conn->chunk_prefix, cmpl_id);
        conn->chunk_prefix.append(",\"object\":\"text_completion\",\"created\":");
        conn->chunk_prefix.append(std::to_string(created));
        conn->chunk_prefix.append(",\"model\":");
        append_json_escaped(conn->chunk_prefix, req_model);
        conn->chunk_prefix.append(",\"choices\":[{\"index\":0,\"text\":");

        conn->out_buf.reserve(4096u);
        conn->out_buf.append(SSE_HTTP_HEADERS);
        if (echo && !prompt_str.empty()) {
            conn->out_buf.append(conn->chunk_prefix);
            append_json_escaped(conn->out_buf, prompt_str);
            conn->out_buf.append(",\"finish_reason\":null}]}\n\n");
        }

        if (release_fd) release_fd(fd);
        if (ctx.sse_worker->adopt(conn)) {
            fd_transferred = true;
        } else {
            if (conn && conn->handle) conn->handle->cancel();
            fd_transferred = false;
        }
        return;
    }

    std::unique_ptr<SparklesStreamDecoder> decoder_ptr = ctx.tokenizer->create_stream_decoder(raw_dopts);
    SparklesStreamDecoder& decoder = *decoder_ptr;

    std::string full_text = echo ? prompt_str : "";
    std::vector<int32_t> gen_tokens;
    std::vector<float>   gen_logprobs;
    if (want_logprobs) {
        gen_tokens.reserve(std::min<uint32_t>(max_tokens, 1024u));
        gen_logprobs.reserve(std::min<uint32_t>(max_tokens, 1024u));
    }
    uint32_t prompt_toks = init_prompt_toks;
    uint32_t cached_toks = 0u;
    uint32_t comp_toks   = 0u;
    std::string finish_reason = "stop";
    bool had_error = false;
    bool client_alive = true;
    std::string err_msg = "Generation failed";

    while (true) {
        TokenEvent ev{};
        bool timed_out = false;
        const bool got_event = handle->pop_event_for(ev, 200u, timed_out);
        if (!got_event && !timed_out) break;
        /* Check on every event: a steadily decoding request never reaches the timeout. */
        if (g_shutdown.load(std::memory_order_acquire) || is_client_disconnected(fd)) {
            client_alive = false;
            handle->cancel();
            break;
        }
        if (!got_event) continue;
        if (ev.prompt_tokens > 0u) prompt_toks = ev.prompt_tokens;
        cached_toks = ev.cached_tokens;
        if (ev.is_token) {
            comp_toks = ev.completion_tokens;
            if (want_logprobs) {
                gen_tokens.push_back(ev.token_id);
                gen_logprobs.push_back(ev.has_logprob ? ev.token_logprob : std::numeric_limits<float>::quiet_NaN());
            }
            auto d = decoder.push_token(ev.token_id);
            full_text += d.content;
            if (d.hit_stop) { finish_reason = "stop"; handle->complete_on_stop(); break; }
        }
        if (ev.finished) {
            comp_toks = ev.completion_tokens;
            had_error = ev.error;
            if (!ev.error_message.empty()) err_msg = ev.error_message;
            finish_reason = ev.finish_reason.empty() ? "stop" : ev.finish_reason;
            if (!had_error) {
                auto tail = decoder.finish();
                full_text += tail.content;
            }
            break;
        }
    }

    if (!client_alive) return;
    if (had_error) {
        const bool overloaded = (finish_reason == "overloaded");
        send_error(fd, overloaded ? 503 : 500,
                   overloaded ? "Service Unavailable" : "Internal Server Error",
                   err_msg, "server_error");
        return;
    }

    std::string out;
    const size_t lp_est = (want_logprobs ? (prompt_tokens_copy.size() + gen_tokens.size()) * 48u : 0u) +
                          (want_prompt_lp_field ? prompt_tokens_copy.size() * 32u : 0u);
    out.reserve(256u + full_text.size() + lp_est);
    out.append("{\"id\":");
    append_json_escaped(out, cmpl_id);
    out.append(",\"object\":\"text_completion\",\"created\":");
    out.append(std::to_string(created));
    out.append(",\"model\":");
    append_json_escaped(out, req_model);
    out.append(",\"choices\":[{\"index\":0,\"text\":");
    append_json_escaped(out, full_text);

    if (want_logprobs) {
        const size_t n_prompt = echo ? prompt_tokens_copy.size() : 0u;
        const size_t n_gen    = gen_tokens.size();
        const size_t n_tot    = n_prompt + n_gen;
        std::vector<std::string> tok_strs;
        std::vector<float>       tok_lps;
        std::vector<size_t>      tok_offsets;
        tok_strs.reserve(n_tot);
        tok_lps.reserve(n_tot);
        tok_offsets.reserve(n_tot);

        size_t char_off = 0u;
        for (size_t i = 0u; i < n_prompt; ++i) {
            std::string s = sanitize_utf8_for_json(ctx.tokenizer->decode_token_bytes(prompt_tokens_copy[i]));
            tok_offsets.push_back(char_off);
            char_off += utf8_codepoint_len(s);
            tok_strs.push_back(std::move(s));
            const float lp = (i < handle->prompt_logprobs.size())
                ? handle->prompt_logprobs[i]
                : std::numeric_limits<float>::quiet_NaN();
            tok_lps.push_back(lp);
        }
        for (size_t i = 0u; i < n_gen; ++i) {
            std::string s = sanitize_utf8_for_json(ctx.tokenizer->decode_token_bytes(gen_tokens[i]));
            tok_offsets.push_back(char_off);
            char_off += utf8_codepoint_len(s);
            tok_strs.push_back(std::move(s));
            tok_lps.push_back(gen_logprobs[i]);
        }

        out.append(",\"logprobs\":{\"tokens\":[");
        for (size_t i = 0u; i < n_tot; ++i) {
            if (i > 0u) out.push_back(',');
            append_json_escaped(out, tok_strs[i]);
        }
        out.append("],\"token_logprobs\":[");
        for (size_t i = 0u; i < n_tot; ++i) {
            if (i > 0u) out.push_back(',');
            append_json_logprob_or_null(out, tok_lps[i]);
        }
        out.append("],\"top_logprobs\":[");
        for (size_t i = 0u; i < n_tot; ++i) {
            if (i > 0u) out.push_back(',');
            if (!std::isfinite(tok_lps[i])) {
                out.append("null", 4u);
            } else if (req_logprobs == 0) {
                out.append("{}", 2u);
            } else {
                out.push_back('{');
                append_json_escaped(out, tok_strs[i]);
                out.push_back(':');
                append_json_logprob_or_null(out, tok_lps[i]);
                out.push_back('}');
            }
        }
        out.append("],\"text_offset\":[");
        for (size_t i = 0u; i < n_tot; ++i) {
            if (i > 0u) out.push_back(',');
            out.append(std::to_string(tok_offsets[i]));
        }
        out.append("]}");
    }

    if (want_prompt_lp_field) {
        const size_t n_prompt = prompt_tokens_copy.size();
        out.append(",\"prompt_logprobs\":[");
        char idbuf[16];
        for (size_t i = 0u; i < n_prompt; ++i) {
            if (i > 0u) out.push_back(',');
            const float lp = (i < handle->prompt_logprobs.size())
                ? handle->prompt_logprobs[i]
                : std::numeric_limits<float>::quiet_NaN();
            if (!std::isfinite(lp)) {
                out.append("null", 4u);
            } else {
                out.append("{\"");
                const int n = snprintf(idbuf, sizeof(idbuf), "%d", prompt_tokens_copy[i]);
                if (n > 0) out.append(idbuf, (size_t)n);
                out.append("\":{\"logprob\":");
                append_json_logprob_or_null(out, lp);
                out.append("}}");
            }
        }
        out.push_back(']');
    }

    out.append(",\"finish_reason\":");
    append_json_escaped(out, finish_reason);
    out.append("}],\"usage\":");
    append_usage_json(out, prompt_toks, comp_toks, cached_toks);
    out.push_back('}');
    send_json_response(fd, 200, "OK", out);
}

static void send_anthropic_error(int fd, int code, const char* status,
                                 const std::string& msg,
                                 const std::string& err_type = "invalid_request_error") {
    send_json_response(fd, code, status, proto::format_anthropic_error_json(err_type, msg));
}

static proto::ToolReplayLookupFn make_tool_replay_lookup(const ToolReplayCache* cache) {
    return [cache](const std::string& call_id, const std::string& name,
                   const std::string& canon_args, size_t remaining,
                   std::string& out_xml, bool& exceeded) -> bool {
        if (!cache) return false;
        return cache->lookup_bounded(call_id, name, canon_args, remaining, out_xml, exceeded);
    };
}

static void send_gemini_error(int fd, int code, const char* status_text,
                              const std::string& msg,
                              const std::string& g_status = "INVALID_ARGUMENT") {
    send_json_response(fd, code, status_text, proto::format_gemini_error_json(code, g_status, msg));
}

static void handle_gemini_count_tokens(int fd, const HttpRequest& req, const ServerContext& ctx) {
    if (proto::gemini_has_forbidden_query_key(req.query)) {
        send_gemini_error(fd, 400, "Bad Request",
                          "API keys in query parameters are rejected; use X-Goog-Api-Key header",
                          "INVALID_ARGUMENT");
        return;
    }
    JsonValue body;
    std::string jerr;
    if (!JsonParser::parse(req.body, body, &jerr) || !body.is_object()) {
        send_gemini_error(fd, 400, "Bad Request", "Invalid JSON body: " + jerr);
        return;
    }
    const uint32_t max_ctx = ctx.backend->caps().max_ctx;
    proto::GeminiParsedRequest greq{};
    std::string perr;
    if (!proto::parse_gemini_generate_request(
            body, ctx.model_name, max_ctx, /*stream=*/false,
            make_tool_replay_lookup(ctx.tool_cache), greq, perr, ctx.backend)) {
        send_gemini_error(fd, 400, "Bad Request", perr);
        return;
    }
    ParsedTools ptools{};
    ptools.normalized_tools = std::move(greq.normalized_tools);
    ptools.tools_json       = std::move(greq.tools_json);
    ptools.param_types      = std::move(greq.param_types);
    ptools.policy           = std::move(greq.policy);
    ptools.parse_tool_calls = greq.parse_tool_calls;

    RenderedChat rendered{};
    if (ctx.use_jinja && ctx.jinja_tpl && !greq.has_images) {
        std::string rerr;
        if (!render_via_jinja(ctx, greq.jinja_msgs, ptools, greq.topts, nullptr, 0u, rendered, rerr)) {
            send_gemini_error(fd, 400, "Bad Request", "Chat template error: " + rerr);
            return;
        }
    } else {
        rendered = ctx.tokenizer->apply_chat_template(greq.messages, greq.topts, 0u);
    }
    if (rendered.truncated_by_limit) {
        send_gemini_error(fd, 400, "Bad Request", "Prompt exceeds token counting limit");
        return;
    }
    send_json_response(fd, 200, "OK", "{\"totalTokens\":" + std::to_string(rendered.token_ids.size()) + "}");
}

static void handle_gemini_generate_content(int fd, const HttpRequest& req, const ServerContext& ctx,
                                           bool stream, const ReleaseFdFn& release_fd,
                                           bool& fd_transferred) {
    if (proto::gemini_has_forbidden_query_key(req.query)) {
        send_gemini_error(fd, 400, "Bad Request",
                          "API keys in query parameters are rejected; use X-Goog-Api-Key header",
                          "INVALID_ARGUMENT");
        return;
    }
    JsonValue body;
    std::string jerr;
    if (!JsonParser::parse(req.body, body, &jerr) || !body.is_object()) {
        send_gemini_error(fd, 400, "Bad Request", "Invalid JSON body: " + jerr);
        return;
    }

    const uint32_t max_ctx = ctx.backend->caps().max_ctx;
    proto::GeminiParsedRequest greq{};
    std::string perr;
    if (!proto::parse_gemini_generate_request(
            body, ctx.model_name, max_ctx, stream,
            make_tool_replay_lookup(ctx.tool_cache), greq, perr, ctx.backend)) {
        send_gemini_error(fd, 400, "Bad Request", perr);
        return;
    }
    if (greq.grammar && !ctx.backend->caps().has_vocab_mask) {
        send_gemini_error(fd, 400, "Bad Request",
                          "Structured outputs ('responseSchema') are not supported by backend '" +
                          ctx.backend->caps().model_arch + "'");
        return;
    }

    SamplingParams sp{};
    proto::SamplingPresenceFlags sp_flags{};
    if (greq.has_temperature) {
        sp.temperature = greq.temperature;
        sp_flags.has_temperature = true;
    }
    if (greq.has_top_p) {
        sp.top_p = greq.top_p;
        sp_flags.has_top_p = true;
    }
    if (greq.has_presence_penalty) {
        sp.presence_penalty = greq.presence_penalty;
        sp_flags.has_presence_penalty = true;
    }

    ParsedTools ptools{};
    ptools.normalized_tools = std::move(greq.normalized_tools);
    ptools.tools_json       = std::move(greq.tools_json);
    ptools.param_types      = std::move(greq.param_types);
    ptools.policy           = std::move(greq.policy);
    ptools.parse_tool_calls = greq.parse_tool_calls;

    RenderedChat rendered{};
    if (ctx.use_jinja && ctx.jinja_tpl && !greq.has_images) {
        std::string rerr;
        if (!render_via_jinja(ctx, greq.jinja_msgs, ptools, greq.topts, nullptr, max_ctx, rendered, rerr)) {
            send_gemini_error(fd, 400, "Bad Request", "Chat template error: " + rerr);
            return;
        }
    } else {
        rendered = ctx.tokenizer->apply_chat_template(greq.messages, greq.topts, (size_t)max_ctx - 1u);
    }
    if (rendered.truncated_by_limit || rendered.token_ids.size() >= max_ctx) {
        send_gemini_error(fd, 400, "Bad Request", "Prompt exceeds max_ctx");
        return;
    }
    if (rendered.token_ids.empty()) {
        send_gemini_error(fd, 400, "Bad Request", "Empty tokenized prompt");
        return;
    }

    if (!ctx.backend || ctx.backend->caps().model_arch == "qwen4") {
        proto::apply_qwen4_card_defaults(sp, sp_flags, rendered.thinking_prefilled_open);
    } else {
        proto::apply_backend_sampling_defaults(sp, sp_flags, ctx.backend->caps().default_min_p);
    }

    RequestSpec spec{};
    spec.prompt_tokens     = rendered.token_ids;
    spec.rendered_bytes    = rendered.rendered_bytes;
    spec.visible_bytes     = rendered.visible_bytes;
    spec.turn_checkpoints  = rendered.turn_token_offsets;
    spec.turn_byte_offsets = rendered.turn_byte_offsets;
    spec.turn_vis_offsets  = rendered.turn_vis_offsets;
    spec.rendered_boundaries.reserve(rendered.rendered_boundaries.size());
    for (const auto& b : rendered.rendered_boundaries) {
        spec.rendered_boundaries.push_back(KeyBoundary{b.key_byte_offset, b.token_offset});
    }
    spec.visible_boundaries.reserve(rendered.visible_boundaries.size());
    for (const auto& b : rendered.visible_boundaries) {
        spec.visible_boundaries.push_back(KeyBoundary{b.key_byte_offset, b.token_offset});
    }
    spec.images                 = std::move(rendered.images);
    spec.max_tokens             = greq.max_tokens;
    spec.thinking_budget_tokens = greq.thinking_budget_tokens;
    spec.sampling               = sp;
    spec.start_in_think         = rendered.thinking_prefilled_open;
    if (greq.grammar) {
        spec.grammar                    = std::move(greq.grammar);
        spec.vocab_trie                 = VocabTrieIndex::get_or_build(*ctx.tokenizer);
        spec.allow_think_before_grammar = rendered.thinking_prefilled_open;
    }

    const SparklesTokenizer* tok = ctx.tokenizer;
    const std::string vis_pre_gen = rendered.visible_prefix_before_gen;
    const bool think_open = rendered.thinking_prefilled_open;
    spec.build_visible_completion = [tok, vis_pre_gen, think_open](
        const std::vector<int32_t>& gen_toks, bool) -> std::string {
        return tok->build_completed_turn_visible_key(vis_pre_gen, gen_toks, think_open);
    };
    if (stream && ctx.sse_worker) {
        spec.wakeup = ctx.sse_worker->wakeup();
    }

    auto handle = ctx.scheduler->submit(std::move(spec));
    if (handle->rejected.load(std::memory_order_acquire)) {
        TokenEvent imm{};
        std::string msg = "Server unavailable";
        if (handle->pop_event(imm) && !imm.error_message.empty()) msg = imm.error_message;
        send_gemini_error(fd, 503, "Service Unavailable", msg, "UNAVAILABLE");
        return;
    }

    const uint64_t req_seq = g_cmpl_counter.fetch_add(1ull);
    const ToolChoiceMode req_tool_mode = ptools.policy.mode;

    StreamDecoderOptions dopts{};
    dopts.start_in_think       = rendered.thinking_prefilled_open;
    dopts.stop_seqs            = std::move(greq.stop_seqs);
    dopts.skip_special_in_text = true;
    dopts.split_think          = true;
    dopts.parse_tool_calls     = ptools.parse_tool_calls;
    dopts.tool_param_types     = std::move(ptools.param_types);
    dopts.call_id_seed         = req_seq;
    dopts.tool_policy          = std::move(ptools.policy);

    if (stream && ctx.sse_worker) {
        auto conn = std::make_unique<SseConnection>();
        conn->fd            = fd;
        conn->proto         = SseProtocol::GEMINI_GENERATE;
        conn->handle        = std::move(handle);
        conn->decoder       = tok->create_stream_decoder(dopts);
        conn->tool_cache    = ctx.tool_cache;
        conn->req_tool_mode = req_tool_mode;
        conn->prompt_toks   = (uint32_t)rendered.token_ids.size();

        conn->out_buf.reserve(4096u);
        conn->out_buf.append(SSE_HTTP_HEADERS);

        if (release_fd) release_fd(fd);
        if (ctx.sse_worker->adopt(conn)) {
            fd_transferred = true;
        } else {
            if (conn && conn->handle) conn->handle->cancel();
            fd_transferred = false;
        }
        return;
    }

    std::unique_ptr<SparklesStreamDecoder> decoder_ptr = tok->create_stream_decoder(dopts);
    SparklesStreamDecoder& decoder = *decoder_ptr;

    std::string full_reasoning;
    std::string full_content;
    uint32_t prompt_toks = (uint32_t)rendered.token_ids.size();
    uint32_t cached_toks = 0u;
    uint32_t comp_toks   = 0u;
    uint32_t reasoning_toks = 0u;
    std::string finish_reason = "stop";
    bool hit_stop_seq = false;
    bool had_error = false;
    bool client_alive = true;
    std::string err_msg = "Generation failed";

    while (true) {
        TokenEvent ev{};
        bool timed_out = false;
        const bool got_event = handle->pop_event_for(ev, 200u, timed_out);
        if (!got_event && !timed_out) break;
        if (g_shutdown.load(std::memory_order_acquire) || is_client_disconnected(fd)) {
            client_alive = false;
            handle->cancel();
            break;
        }
        if (!got_event) continue;
        if (ev.prompt_tokens > 0u) prompt_toks = ev.prompt_tokens;
        cached_toks = ev.cached_tokens;
        if (ev.is_token) {
            comp_toks = ev.completion_tokens;
            reasoning_toks = std::min(ev.reasoning_tokens, comp_toks);
            auto d = decoder.push_token(ev.token_id);
            if (decoder.has_tool_error()) {
                had_error = true;
                finish_reason = "tool_error";
                err_msg = decoder.tool_error();
                handle->cancel();
                break;
            }
            full_reasoning += d.reasoning;
            full_content   += d.content;
            if (d.hit_stop) {
                hit_stop_seq = true;
                finish_reason = "stop";
                handle->complete_on_stop();
                break;
            }
        }
        if (ev.finished) {
            comp_toks = ev.completion_tokens;
            reasoning_toks = std::min(ev.reasoning_tokens, comp_toks);
            had_error = ev.error;
            if (!ev.error_message.empty()) err_msg = ev.error_message;
            finish_reason = ev.finish_reason.empty() ? "stop" : ev.finish_reason;
            if (!had_error) {
                auto tail = decoder.finish();
                if (decoder.has_tool_error()) {
                    had_error = true;
                    finish_reason = "tool_error";
                    err_msg = decoder.tool_error();
                } else {
                    full_reasoning += tail.reasoning;
                    full_content   += tail.content;
                }
            }
            break;
        }
    }

    if (!client_alive) return;
    if (!had_error &&
        (req_tool_mode == ToolChoiceMode::REQUIRED || req_tool_mode == ToolChoiceMode::NAMED) &&
        !decoder.has_tool_calls()) {
        had_error = true;
        finish_reason = "tool_error";
        err_msg = "Model did not produce a required tool call";
    }
    if (had_error) {
        const bool overloaded = (finish_reason == "overloaded");
        const bool tool_err   = (finish_reason == "tool_error");
        send_gemini_error(fd, overloaded ? 503 : (tool_err ? 502 : 500),
                          overloaded ? "Service Unavailable" : (tool_err ? "Bad Gateway" : "Internal Server Error"),
                          err_msg, overloaded ? "UNAVAILABLE" : "INTERNAL");
        return;
    }

    if (ctx.tool_cache) {
        for (const auto& cc : decoder.completed_tool_calls()) {
            ctx.tool_cache->put(cc.id, cc.name, cc.arguments_json, cc.raw_xml_body);
        }
    }

    std::string resp_json = proto::format_gemini_generate_response(
        full_reasoning, full_content, decoder.completed_tool_calls(),
        finish_reason, hit_stop_seq, prompt_toks, comp_toks, cached_toks, reasoning_toks);
    send_json_response(fd, 200, "OK", resp_json);
}

/* POST /v1/messages/count_tokens — Anthropic token counting (used by Claude Code for /context and
 * auto-compact estimates). Renders the request exactly like /v1/messages and returns the prompt length;
 * no inference. count_tokens bodies carry no max_tokens, so a placeholder is injected for the parser. */
static void handle_anthropic_count_tokens(int fd, const HttpRequest& req, const ServerContext& ctx) {
    JsonValue body;
    std::string jerr;
    if (!JsonParser::parse(req.body, body, &jerr) || !body.is_object()) {
        send_anthropic_error(fd, 400, "Bad Request", "Invalid JSON body: " + jerr);
        return;
    }
    if (ctx.decisions && joint::is_model(body.str_or("model","")))
        return send_anthropic_error(fd,400,"Bad Request","Clef only supports /v1/systemone");
    const JsonValue* mtv = body.get("max_tokens");
    if (!mtv || mtv->is_null()) {
        JsonValue one;
        one.type = JsonValue::NUMBER;
        one.has_int64 = true;
        one.ival = 1;
        one.nval = 1.0;
        one.num_raw = "1";
        body.set("max_tokens", std::move(one));
    }
    const uint32_t max_ctx = ctx.backend->caps().max_ctx;
    proto::AnthropicParsedRequest areq{};
    std::string perr;
    if (!proto::parse_anthropic_messages_request(
            body, ctx.model_name, max_ctx, ctx.qwen4_card_defaults,
            make_tool_replay_lookup(ctx.tool_cache), areq, perr, ctx.backend)) {
        send_anthropic_error(fd, 400, "Bad Request", perr);
        return;
    }
    ParsedTools ptools{};
    ptools.normalized_tools = std::move(areq.normalized_tools);
    ptools.tools_json       = std::move(areq.tools_json);
    ptools.param_types      = std::move(areq.param_types);
    ptools.policy           = std::move(areq.policy);
    ptools.parse_tool_calls = areq.parse_tool_calls;
    RenderedChat rendered{};
    if (ctx.use_jinja && ctx.jinja_tpl && !areq.has_images) {
        std::string rerr;
        if (!render_via_jinja(ctx, areq.jinja_msgs, ptools, areq.topts, nullptr, 0u, rendered, rerr)) {
            send_anthropic_error(fd, 400, "Bad Request", "Chat template error: " + rerr);
            return;
        }
    } else {
        rendered = ctx.tokenizer->apply_chat_template(areq.messages, areq.topts, 0u);
    }
    if (rendered.truncated_by_limit) {
        send_anthropic_error(fd, 400, "Bad Request", "Prompt exceeds token counting limit");
        return;
    }
    send_json_response(fd, 200, "OK", "{\"input_tokens\":" + std::to_string(rendered.token_ids.size()) + "}");
}

static void handle_anthropic_messages(int fd, const HttpRequest& req, const ServerContext& ctx,
                                      const ReleaseFdFn& release_fd, bool& fd_transferred) {
    JsonValue body;
    std::string jerr;
    if (!JsonParser::parse(req.body, body, &jerr) || !body.is_object()) {
        send_anthropic_error(fd, 400, "Bad Request", "Invalid JSON body: " + jerr);
        return;
    }
    if (ctx.decisions && joint::is_model(body.str_or("model","")))
        return send_anthropic_error(fd,400,"Bad Request","Clef only supports /v1/systemone");

    const uint32_t max_ctx = ctx.backend->caps().max_ctx;
    proto::AnthropicParsedRequest areq{};
    std::string perr;
    if (!proto::parse_anthropic_messages_request(
            body, ctx.model_name, max_ctx, ctx.qwen4_card_defaults,
            make_tool_replay_lookup(ctx.tool_cache), areq, perr, ctx.backend)) {
        send_anthropic_error(fd, 400, "Bad Request", perr);
        return;
    }

    SamplingParams sp{};
    proto::SamplingPresenceFlags sp_flags{};
    if (!parse_sampling_params(body, sp, perr, &sp_flags)) {
        send_anthropic_error(fd, 400, "Bad Request", perr);
        return;
    }

    SteeringParams steer_p{};
    if (!parse_steering_params(body, ctx, steer_p, perr)) {
        send_anthropic_error(fd, 400, "Bad Request", perr);
        return;
    }

    ParsedTools ptools{};
    ptools.normalized_tools = std::move(areq.normalized_tools);
    ptools.tools_json       = std::move(areq.tools_json);
    ptools.param_types      = std::move(areq.param_types);
    ptools.policy           = std::move(areq.policy);
    ptools.parse_tool_calls = areq.parse_tool_calls;

    RenderedChat rendered{};
    if (ctx.use_jinja && ctx.jinja_tpl && !areq.has_images) {
        std::string rerr;
        if (!render_via_jinja(ctx, areq.jinja_msgs, ptools, areq.topts, nullptr, max_ctx, rendered, rerr)) {
            send_anthropic_error(fd, 400, "Bad Request", "Chat template error: " + rerr);
            return;
        }
    } else {
        rendered = ctx.tokenizer->apply_chat_template(areq.messages, areq.topts, (size_t)max_ctx - 1u);
    }
    if (rendered.truncated_by_limit || rendered.token_ids.size() >= max_ctx) {
        send_anthropic_error(fd, 400, "Bad Request", "Prompt exceeds max_ctx");
        return;
    }
    if (rendered.token_ids.empty()) {
        send_anthropic_error(fd, 400, "Bad Request", "Empty tokenized prompt");
        return;
    }

    if (areq.use_card_defaults) {
        proto::apply_qwen4_card_defaults(sp, sp_flags, rendered.thinking_prefilled_open);
    } else if (ctx.backend) {
        proto::apply_backend_sampling_defaults(sp, sp_flags, ctx.backend->caps().default_min_p);
    }

    RequestSpec spec{};
    spec.prompt_tokens     = rendered.token_ids;
    spec.rendered_bytes    = rendered.rendered_bytes;
    spec.visible_bytes     = rendered.visible_bytes;
    spec.turn_checkpoints  = rendered.turn_token_offsets;
    spec.turn_byte_offsets = rendered.turn_byte_offsets;
    spec.turn_vis_offsets  = rendered.turn_vis_offsets;
    spec.rendered_boundaries.reserve(rendered.rendered_boundaries.size());
    for (const auto& b : rendered.rendered_boundaries) {
        spec.rendered_boundaries.push_back(KeyBoundary{b.key_byte_offset, b.token_offset});
    }
    spec.visible_boundaries.reserve(rendered.visible_boundaries.size());
    for (const auto& b : rendered.visible_boundaries) {
        spec.visible_boundaries.push_back(KeyBoundary{b.key_byte_offset, b.token_offset});
    }
    spec.images            = std::move(rendered.images);
    spec.max_tokens             = areq.max_tokens;
    spec.thinking_budget_tokens = areq.thinking_budget_tokens;
    spec.sampling               = sp;
    spec.steering               = steer_p;
    spec.start_in_think         = rendered.thinking_prefilled_open;
    spec.ignore_eos             = areq.ignore_eos;

    const SparklesTokenizer* tok = ctx.tokenizer;
    const std::string vis_pre_gen = rendered.visible_prefix_before_gen;
    const bool think_open = rendered.thinking_prefilled_open;
    spec.build_visible_completion = [tok, vis_pre_gen, think_open](
        const std::vector<int32_t>& gen_toks, bool) -> std::string {
        return tok->build_completed_turn_visible_key(vis_pre_gen, gen_toks, think_open);
    };
    if (areq.stream && ctx.sse_worker) {
        spec.wakeup = ctx.sse_worker->wakeup();
    }

    auto handle = ctx.scheduler->submit(std::move(spec));
    if (handle->rejected.load(std::memory_order_acquire)) {
        TokenEvent imm{};
        std::string msg = "Server unavailable";
        if (handle->pop_event(imm) && !imm.error_message.empty()) msg = imm.error_message;
        send_anthropic_error(fd, 503, "Service Unavailable", msg, "overloaded_error");
        return;
    }

    const uint64_t req_seq = g_cmpl_counter.fetch_add(1ull);
    const std::string msg_id = "msg_" + std::to_string(req_seq);
    const ToolChoiceMode req_tool_mode = ptools.policy.mode;

    StreamDecoderOptions dopts{};
    dopts.start_in_think       = rendered.thinking_prefilled_open;
    dopts.stop_seqs            = std::move(areq.stop_seqs);
    dopts.skip_special_in_text = true;
    dopts.split_think          = true;
    dopts.parse_tool_calls     = ptools.parse_tool_calls;
    dopts.tool_param_types     = std::move(ptools.param_types);
    dopts.call_id_seed         = req_seq;
    dopts.tool_policy          = std::move(ptools.policy);

    if (areq.stream && ctx.sse_worker) {
        auto conn = std::make_unique<SseConnection>();
        conn->fd              = fd;
        conn->proto           = SseProtocol::ANTHROPIC_MESSAGES;
        conn->handle          = std::move(handle);
        conn->decoder         = tok->create_stream_decoder(dopts);
        conn->tool_cache      = ctx.tool_cache;
        conn->req_tool_mode   = req_tool_mode;
        conn->prompt_toks     = (uint32_t)rendered.token_ids.size();
        conn->anthropic.msg_id = msg_id;
        conn->anthropic.model  = areq.model;

        conn->out_buf.reserve(4096u);
        conn->out_buf.append(SSE_HTTP_HEADERS);

        if (release_fd) release_fd(fd);
        if (ctx.sse_worker->adopt(conn)) {
            fd_transferred = true;
        } else {
            if (conn && conn->handle) conn->handle->cancel();
            fd_transferred = false;
        }
        return;
    }

    std::unique_ptr<SparklesStreamDecoder> decoder_ptr = tok->create_stream_decoder(dopts);
    SparklesStreamDecoder& decoder = *decoder_ptr;

    std::string full_reasoning;
    std::string full_content;
    uint32_t prompt_toks = (uint32_t)rendered.token_ids.size();
    uint32_t cached_toks = 0u;
    uint32_t comp_toks   = 0u;
    std::string finish_reason = "stop";
    bool hit_stop_seq = false;
    bool had_error = false;
    bool client_alive = true;
    std::string err_msg = "Generation failed";

    while (true) {
        TokenEvent ev{};
        bool timed_out = false;
        const bool got_event = handle->pop_event_for(ev, 200u, timed_out);
        if (!got_event && !timed_out) break;
        /* Check on every event: a steadily decoding request never reaches the timeout. */
        if (g_shutdown.load(std::memory_order_acquire) || is_client_disconnected(fd)) {
            client_alive = false;
            handle->cancel();
            break;
        }
        if (!got_event) continue;
        if (ev.prompt_tokens > 0u) prompt_toks = ev.prompt_tokens;
        cached_toks = ev.cached_tokens;
        if (ev.is_token) {
            comp_toks = ev.completion_tokens;
            auto d = decoder.push_token(ev.token_id);
            if (decoder.has_tool_error()) {
                had_error = true;
                finish_reason = "tool_error";
                err_msg = decoder.tool_error();
                handle->cancel();
                break;
            }
            full_reasoning += d.reasoning;
            full_content   += d.content;
            if (d.hit_stop) {
                hit_stop_seq = true;
                finish_reason = "stop";
                handle->complete_on_stop();
                break;
            }
        }
        if (ev.finished) {
            comp_toks = ev.completion_tokens;
            had_error = ev.error;
            if (!ev.error_message.empty()) err_msg = ev.error_message;
            finish_reason = ev.finish_reason.empty() ? "stop" : ev.finish_reason;
            if (!had_error) {
                auto tail = decoder.finish();
                if (decoder.has_tool_error()) {
                    had_error = true;
                    finish_reason = "tool_error";
                    err_msg = decoder.tool_error();
                } else {
                    full_reasoning += tail.reasoning;
                    full_content   += tail.content;
                }
            }
            break;
        }
    }

    if (!client_alive) return;
    if (!had_error &&
        (req_tool_mode == ToolChoiceMode::REQUIRED || req_tool_mode == ToolChoiceMode::NAMED) &&
        !decoder.has_tool_calls()) {
        had_error = true;
        finish_reason = "tool_error";
        err_msg = "Model did not produce a required tool call";
    }
    if (had_error) {
        const bool overloaded = (finish_reason == "overloaded");
        const bool tool_err   = (finish_reason == "tool_error");
        send_anthropic_error(fd, overloaded ? 503 : (tool_err ? 502 : 500),
                             overloaded ? "Service Unavailable" : (tool_err ? "Bad Gateway" : "Internal Server Error"),
                             err_msg, overloaded ? "overloaded_error" : "api_error");
        return;
    }

    if (ctx.tool_cache) {
        for (const auto& cc : decoder.completed_tool_calls()) {
            ctx.tool_cache->put(cc.id, cc.name, cc.arguments_json, cc.raw_xml_body);
        }
    }

    std::string resp_json = proto::format_anthropic_message_response(
        msg_id, areq.model, full_reasoning, full_content,
        decoder.completed_tool_calls(), finish_reason, hit_stop_seq,
        prompt_toks, comp_toks, cached_toks);
    send_json_response(fd, 200, "OK", resp_json);
}

static void handle_openai_responses(int fd, const HttpRequest& req, const ServerContext& ctx,
                                    const ReleaseFdFn& release_fd, bool& fd_transferred) {
    JsonValue body;
    std::string jerr;
    if (!JsonParser::parse(req.body, body, &jerr) || !body.is_object()) {
        send_error(fd, 400, "Bad Request", "Invalid JSON body: " + jerr);
        return;
    }
    if (ctx.decisions && joint::is_model(body.str_or("model","")))
        return send_error(fd,400,"Bad Request","Clef only supports /v1/systemone");

    const uint32_t max_ctx = ctx.backend->caps().max_ctx;
    proto::ResponsesParsedRequest rreq{};
    std::string perr;
    if (!proto::parse_openai_responses_request(
            body, ctx.model_name, max_ctx, ctx.qwen4_card_defaults,
            ctx.tokenizer, ctx.resp_store, make_tool_replay_lookup(ctx.tool_cache),
            rreq, perr, ctx.backend)) {
        send_error(fd, 400, "Bad Request", perr);
        return;
    }
    if (rreq.grammar && !ctx.backend->caps().has_vocab_mask) {
        send_error(fd, 400, "Bad Request",
                   "Token-level structured outputs ('text.format') are not supported by backend '" +
                   ctx.backend->caps().model_arch + "'");
        return;
    }

    SamplingParams sp{};
    proto::SamplingPresenceFlags sp_flags{};
    if (!parse_sampling_params(body, sp, perr, &sp_flags)) {
        send_error(fd, 400, "Bad Request", perr);
        return;
    }

    SteeringParams steer_p{};
    if (!parse_steering_params(body, ctx, steer_p, perr)) {
        send_error(fd, 400, "Bad Request", perr);
        return;
    }

    ParsedTools ptools{};
    ptools.normalized_tools = std::move(rreq.normalized_tools);
    ptools.tools_json       = std::move(rreq.tools_json);
    ptools.param_types      = std::move(rreq.param_types);
    ptools.policy           = std::move(rreq.policy);
    ptools.parse_tool_calls = rreq.parse_tool_calls;

    RenderedChat rendered{};
    if (ctx.use_jinja && ctx.jinja_tpl && !rreq.has_images) {
        std::string rerr;
        if (!render_via_jinja(ctx, rreq.jinja_msgs, ptools, rreq.topts, nullptr, max_ctx, rendered, rerr)) {
            send_error(fd, 400, "Bad Request", "Chat template error: " + rerr);
            return;
        }
    } else {
        rendered = ctx.tokenizer->apply_chat_template(rreq.messages, rreq.topts, (size_t)max_ctx - 1u);
    }
    if (rendered.truncated_by_limit || rendered.token_ids.size() >= max_ctx) {
        send_error(fd, 400, "Bad Request", "Prompt exceeds max_ctx");
        return;
    }
    if (rendered.token_ids.empty()) {
        send_error(fd, 400, "Bad Request", "Empty tokenized prompt");
        return;
    }

    if (rreq.use_card_defaults) {
        proto::apply_qwen4_card_defaults(sp, sp_flags, rendered.thinking_prefilled_open);
    } else if (ctx.backend) {
        proto::apply_backend_sampling_defaults(sp, sp_flags, ctx.backend->caps().default_min_p);
    }

    RequestSpec spec{};
    spec.prompt_tokens     = rendered.token_ids;
    spec.rendered_bytes    = rendered.rendered_bytes;
    spec.visible_bytes     = rendered.visible_bytes;
    spec.turn_checkpoints  = rendered.turn_token_offsets;
    spec.turn_byte_offsets = rendered.turn_byte_offsets;
    spec.turn_vis_offsets  = rendered.turn_vis_offsets;
    spec.rendered_boundaries.reserve(rendered.rendered_boundaries.size());
    for (const auto& b : rendered.rendered_boundaries) {
        spec.rendered_boundaries.push_back(KeyBoundary{b.key_byte_offset, b.token_offset});
    }
    spec.visible_boundaries.reserve(rendered.visible_boundaries.size());
    for (const auto& b : rendered.visible_boundaries) {
        spec.visible_boundaries.push_back(KeyBoundary{b.key_byte_offset, b.token_offset});
    }
    spec.images            = std::move(rendered.images);
    spec.max_tokens             = rreq.max_output_tokens;
    spec.thinking_budget_tokens = rreq.thinking_budget_tokens;
    spec.sampling               = sp;
    spec.steering               = steer_p;
    spec.start_in_think         = rendered.thinking_prefilled_open;
    spec.ignore_eos             = rreq.ignore_eos;
    if (rreq.grammar) {
        spec.grammar                    = std::move(rreq.grammar);
        spec.vocab_trie                 = VocabTrieIndex::get_or_build(*ctx.tokenizer);
        spec.allow_think_before_grammar = rreq.allow_think_before_grammar;
    }

    const SparklesTokenizer* tok = ctx.tokenizer;
    const std::string vis_pre_gen = rendered.visible_prefix_before_gen;
    const bool think_open = rendered.thinking_prefilled_open;
    spec.build_visible_completion = [tok, vis_pre_gen, think_open](
        const std::vector<int32_t>& gen_toks, bool) -> std::string {
        return tok->build_completed_turn_visible_key(vis_pre_gen, gen_toks, think_open);
    };
    if (rreq.stream && ctx.sse_worker) {
        spec.wakeup = ctx.sse_worker->wakeup();
    }

    auto handle = ctx.scheduler->submit(std::move(spec));
    if (handle->rejected.load(std::memory_order_acquire)) {
        TokenEvent imm{};
        std::string msg = "Server unavailable";
        if (handle->pop_event(imm) && !imm.error_message.empty()) msg = imm.error_message;
        send_error(fd, 503, "Service Unavailable", msg, "server_error");
        return;
    }

    const uint64_t req_seq = g_cmpl_counter.fetch_add(1ull);
    const std::string resp_id = "resp_" + std::to_string(req_seq);
    const int64_t created_at = unix_timestamp();
    const ToolChoiceMode req_tool_mode = ptools.policy.mode;

    StreamDecoderOptions dopts{};
    dopts.start_in_think       = rendered.thinking_prefilled_open;
    dopts.stop_seqs            = std::move(rreq.stop_seqs);
    dopts.skip_special_in_text = true;
    dopts.split_think          = true;
    dopts.parse_tool_calls     = ptools.parse_tool_calls;
    dopts.tool_param_types     = std::move(ptools.param_types);
    dopts.call_id_seed         = req_seq;
    dopts.tool_policy          = std::move(ptools.policy);

    if (rreq.stream && ctx.sse_worker) {
        auto conn = std::make_unique<SseConnection>();
        conn->fd                             = fd;
        conn->proto                          = SseProtocol::OPENAI_RESPONSES;
        conn->handle                         = std::move(handle);
        conn->decoder                        = tok->create_stream_decoder(dopts);
        conn->tool_cache                     = ctx.tool_cache;
        conn->req_tool_mode                  = req_tool_mode;
        conn->prompt_toks                    = (uint32_t)rendered.token_ids.size();
        conn->responses.resp_id              = resp_id;
        conn->responses.model                = rreq.model;
        conn->responses.created_at           = created_at;
        conn->responses.previous_response_id = rreq.previous_response_id;
        conn->responses.store                = rreq.store;
        conn->responses.instructions         = std::move(rreq.instructions);
        conn->responses.base_messages        = std::move(rreq.messages);
        conn->responses.base_jinja_msgs      = std::move(rreq.jinja_msgs.arr);
        conn->responses.cont_store           = ctx.resp_store;

        conn->out_buf.reserve(4096u);
        conn->out_buf.append(SSE_HTTP_HEADERS);
        conn->responses.ensure_created(conn->out_buf);

        if (release_fd) release_fd(fd);
        if (ctx.sse_worker->adopt(conn)) {
            fd_transferred = true;
        } else {
            if (conn && conn->handle) conn->handle->cancel();
            fd_transferred = false;
        }
        return;
    }

    std::unique_ptr<SparklesStreamDecoder> decoder_ptr = tok->create_stream_decoder(dopts);
    SparklesStreamDecoder& decoder = *decoder_ptr;

    std::string full_reasoning;
    std::string full_content;
    uint32_t prompt_toks    = (uint32_t)rendered.token_ids.size();
    uint32_t cached_toks    = 0u;
    uint32_t comp_toks      = 0u;
    uint32_t reasoning_toks = 0u;
    std::string finish_reason = "stop";
    bool had_error = false;
    bool client_alive = true;
    std::string err_msg = "Generation failed";

    while (true) {
        TokenEvent ev{};
        bool timed_out = false;
        const bool got_event = handle->pop_event_for(ev, 200u, timed_out);
        if (!got_event && !timed_out) break;
        /* Check on every event: a steadily decoding request never reaches the timeout. */
        if (g_shutdown.load(std::memory_order_acquire) || is_client_disconnected(fd)) {
            client_alive = false;
            handle->cancel();
            break;
        }
        if (!got_event) continue;
        if (ev.prompt_tokens > 0u) prompt_toks = ev.prompt_tokens;
        cached_toks = ev.cached_tokens;
        if (ev.is_token) {
            comp_toks      = ev.completion_tokens;
            reasoning_toks = std::min(ev.reasoning_tokens, comp_toks);
            auto d = decoder.push_token(ev.token_id);
            if (decoder.has_tool_error()) {
                had_error = true;
                finish_reason = "tool_error";
                err_msg = decoder.tool_error();
                handle->cancel();
                break;
            }
            full_reasoning += d.reasoning;
            full_content   += d.content;
            if (d.hit_stop) {
                finish_reason = "stop";
                handle->complete_on_stop();
                break;
            }
        }
        if (ev.finished) {
            comp_toks      = ev.completion_tokens;
            reasoning_toks = std::min(ev.reasoning_tokens, comp_toks);
            had_error = ev.error;
            if (!ev.error_message.empty()) err_msg = ev.error_message;
            finish_reason = ev.finish_reason.empty() ? "stop" : ev.finish_reason;
            if (!had_error) {
                auto tail = decoder.finish();
                if (decoder.has_tool_error()) {
                    had_error = true;
                    finish_reason = "tool_error";
                    err_msg = decoder.tool_error();
                } else {
                    full_reasoning += tail.reasoning;
                    full_content   += tail.content;
                }
            }
            break;
        }
    }

    if (!client_alive) return;
    if (!had_error &&
        (req_tool_mode == ToolChoiceMode::REQUIRED || req_tool_mode == ToolChoiceMode::NAMED) &&
        !decoder.has_tool_calls()) {
        had_error = true;
        finish_reason = "tool_error";
        err_msg = "Model did not produce a required tool call";
    }
    if (had_error) {
        const bool overloaded = (finish_reason == "overloaded");
        const bool tool_err   = (finish_reason == "tool_error");
        send_error(fd, overloaded ? 503 : (tool_err ? 502 : 500),
                   overloaded ? "Service Unavailable" : (tool_err ? "Bad Gateway" : "Internal Server Error"),
                   err_msg, tool_err ? "tool_call_error" : "server_error");
        return;
    }

    const auto& ccalls = decoder.completed_tool_calls();
    if (ctx.tool_cache) {
        for (const auto& cc : ccalls) {
            ctx.tool_cache->put(cc.id, cc.name, cc.arguments_json, cc.raw_xml_body);
        }
    }
    if (rreq.store && ctx.resp_store) {
        ctx.resp_store->put(proto::build_stored_response_history(
            resp_id, rreq.model, rreq.instructions, rreq.messages, rreq.jinja_msgs.arr,
            full_reasoning, full_content, ccalls));
    }

    std::string resp_json = proto::format_openai_responses_response(
        resp_id, rreq.model, created_at, rreq.previous_response_id,
        full_reasoning, full_content, ccalls, finish_reason, false,
        prompt_toks, comp_toks, cached_toks, reasoning_toks);
    send_json_response(fd, 200, "OK", resp_json);
}

static void handle_decision(int fd, const HttpRequest& req, const ServerContext& ctx) try {
    if (!ctx.decisions) return send_error(fd,404,"Not Found","Clef disabled");
    if (req.media_type!="application/json") return send_error(fd,415,"Unsupported Media Type","JSON required");
    if (!ctx.decisions->healthy()) return send_error(fd,503,"Service Unavailable","Clef unavailable");
    auto end=req.started+std::chrono::milliseconds(req.timeout_ms);
    joint::Task job;
    try {
        job=ctx.decisions->submit(req.body,end);
    } catch(const joint::TooLarge&) {
        return send_error(fd,413,"Payload Too Large","Decision text exceeds 1 MiB");
    } catch(const std::invalid_argument&) {
        return send_error(fd,400,"Bad Request","Invalid Clef request or token limit");
    }
    if (!job) {
        if (joint::Clock::now() >= end) return send_error(fd,504,"Gateway Timeout","Decision expired");
        if (!ctx.decisions->healthy()) return send_error(fd,503,"Service Unavailable","Clef unavailable");
        return send_error(fd,429,"Too Many Requests","Decision queue full");
    }
    auto result=job->done.get_future();
    ctx.scheduler->wake_auxiliary();
    while (result.wait_until(std::min(end,joint::Clock::now()+std::chrono::milliseconds(10)))!=std::future_status::ready) {
        if (g_shutdown.load() || is_client_disconnected(fd)) { job->cancelled=true; return; }
        if (job->expired()) {
            job->cancelled=true;
            return send_error(fd,504,"Gateway Timeout","Decision expired");
        }
    }
    int code=result.get();
    if (code==504 || job->expired()) return send_error(fd,504,"Gateway Timeout","Decision expired");
    if (code!=200) return send_error(fd,503,"Service Unavailable","Decision failed");
    send_json_response(fd,200,"OK",job->response());
} catch (const std::exception&) {
    send_error(fd,503,"Service Unavailable","Decision processing failed");
}

/* POST /tokenize — vLLM & local-ai-registry compatible pure-CPU tokenization endpoint.
 * Never acquires the GPU scheduler lock or touches GPU state; safe to run concurrently
 * alongside active decode/prefill batches across all Sparkles backends. */
static void handle_tokenize(int fd, const HttpRequest& req, const ServerContext& ctx) {
    JsonValue body;
    std::string jerr;
    if (!JsonParser::parse(req.body, body, &jerr) || !body.is_object()) {
        send_error(fd, 400, "Bad Request", "Invalid JSON body: " + jerr);
        return;
    }

    if (const JsonValue* mv = body.get("model")) {
        if (!mv->is_null() && !mv->is_string()) {
            send_error(fd, 400, "Bad Request", "Field 'model' must be a string");
            return;
        }
    }

    if (ctx.decisions && joint::is_model(body.str_or("model", ""))) {
        send_error(fd, 400, "Bad Request", "Clef only supports /v1/systemone");
        return;
    }

    bool add_special_tokens = true;
    if (const JsonValue* asv = body.get("add_special_tokens")) {
        if (!asv->is_null()) {
            if (!asv->is_bool()) {
                send_error(fd, 400, "Bad Request", "Field 'add_special_tokens' must be a boolean");
                return;
            }
            add_special_tokens = asv->bval;
        }
    }

    const JsonValue* prompt_v = body.get("prompt");
    const JsonValue* msgs_v   = body.get("messages");
    const bool has_prompt     = (prompt_v != nullptr && !prompt_v->is_null());
    const bool has_messages   = (msgs_v != nullptr && !msgs_v->is_null());
    if (!has_prompt && !has_messages) {
        send_error(fd, 400, "Bad Request", "Request must specify either 'prompt' or 'messages'");
        return;
    }
    if (has_prompt && has_messages) {
        send_error(fd, 400, "Bad Request", "Request cannot specify both 'prompt' and 'messages'");
        return;
    }

    const uint32_t max_ctx = ctx.backend->caps().max_ctx;
    constexpr size_t MAX_TOKENIZE_BYTES = 32u << 20; /* Matches HTTP MAX_BODY_BYTES */
    std::vector<int32_t> tokens;

    if (has_prompt) {
        if (!prompt_v->is_string()) {
            send_error(fd, 400, "Bad Request", "Field 'prompt' must be a string");
            return;
        }
        const std::string& prompt_str = prompt_v->sval;
        if (prompt_str.size() > MAX_TOKENIZE_BYTES) {
            send_error(fd, 400, "Bad Request", "Prompt byte length exceeds 32 MB limit");
            return;
        }
        if (!prompt_str.empty()) {
            if (!ctx.tokenizer->encode_bounded(prompt_str, add_special_tokens, 0u, tokens)) {
                send_error(fd, 500, "Internal Server Error", "Tokenizer failed to encode prompt", "server_error");
                return;
            }
        }
    } else {
        ParsedTools ptools{};
        RenderedChat rendered{};
        std::string perr;
        const size_t max_prompt_bytes = std::max<size_t>((size_t)max_ctx * 16u, MAX_TOKENIZE_BYTES);
        if (!parse_and_render_chat_messages(body, ctx, max_prompt_bytes, /*token_limit_ctx=*/0u,
                                            /*allow_add_generation_prompt=*/true,
                                            ptools, rendered, perr)) {
            send_error(fd, 400, "Bad Request", perr);
            return;
        }
        if (rendered.truncated_by_limit) {
            send_error(fd, 400, "Bad Request", "Prompt exceeds tokenization limit");
            return;
        }
        tokens = std::move(rendered.token_ids);
    }

    std::string out;
    out.reserve(64u + tokens.size() * 7u);
    out.append("{\"tokens\":[");
    char nbuf[16];
    for (size_t i = 0u; i < tokens.size(); ++i) {
        if (i > 0u) out.push_back(',');
        const int n = snprintf(nbuf, sizeof(nbuf), "%d", tokens[i]);
        if (n > 0) out.append(nbuf, (size_t)n);
    }
    out.append("],\"count\":");
    out.append(std::to_string(tokens.size()));
    out.append(",\"max_model_len\":");
    append_u32(out, max_ctx);
    out.push_back('}');
    send_json_response(fd, 200, "OK", out);
}

static bool handle_client(int client_fd, const ServerContext* ctx, const ReleaseFdFn& release_fd) {
    bool fd_transferred = false;
    int one = 1;
    setsockopt(client_fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    struct timeval tv{};
    tv.tv_sec  = 15;
    tv.tv_usec = 0;
    setsockopt(client_fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(client_fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

    HttpRequest req{};
    HttpReadStatus st = read_http_request(client_fd, req);
    if (st == HttpReadStatus::BAD_REQUEST) {
        send_error(client_fd, 400, "Bad Request", "Malformed HTTP request");
        return false;
    }
    if (st == HttpReadStatus::PAYLOAD_TOO_LARGE) {
        send_error(client_fd, 413, "Payload Too Large", req.path == "/v1/systemone" ? "Request body exceeds 2 MiB limit" : "Request body exceeds 32 MB limit");
        return false;
    }
    if (st != HttpReadStatus::OK) {
        return false;
    }

    if (req.method == "OPTIONS") {
        send_str(client_fd,
            "HTTP/1.1 204 No Content\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
            "Access-Control-Allow-Headers: Content-Type, Authorization, x-api-key, X-Goog-Api-Key, anthropic-version, anthropic-beta, X-Timeout-Ms\r\n"
            "Connection: close\r\n\r\n");
    } else if (req.method == "GET" && (req.path == "/health" || req.path == "/healthz")) {
        handle_health(client_fd, *ctx);
    } else if (req.method == "GET" && (req.path == "/stats" || req.path == "/v1/stats")) {
        handle_stats(client_fd, *ctx);
    } else if (req.method == "GET" && req.path == "/v1/models") {
        handle_models(client_fd, *ctx);
    } else if (req.method == "POST" && req.path == "/v1/chat/completions") {
        handle_chat_completions(client_fd, req, *ctx, release_fd, fd_transferred);
    } else if (req.method == "POST" && req.path == "/v1/systemone") {
        handle_decision(client_fd,req,*ctx);
    } else if (req.method == "POST" && req.path == "/v1/completions") {
        handle_completions(client_fd, req, *ctx, release_fd, fd_transferred);
    } else if (req.method == "POST" && req.path == "/v1/messages/count_tokens") {
        handle_anthropic_count_tokens(client_fd, req, *ctx);
    } else if (req.method == "POST" && req.path == "/v1/messages") {
        handle_anthropic_messages(client_fd, req, *ctx, release_fd, fd_transferred);
    } else if (req.method == "POST" && req.path == "/v1/responses") {
        handle_openai_responses(client_fd, req, *ctx, release_fd, fd_transferred);
    } else if (req.method == "POST" && [&]() -> bool {
        std::string g_model, g_method;
        if (!proto::match_gemini_model_route(req.path, g_model, g_method)) return false;
        if (g_method == "countTokens") {
            handle_gemini_count_tokens(client_fd, req, *ctx);
        } else if (g_method == "streamGenerateContent") {
            handle_gemini_generate_content(client_fd, req, *ctx, /*stream=*/true, release_fd, fd_transferred);
        } else {
            handle_gemini_generate_content(client_fd, req, *ctx, /*stream=*/false, release_fd, fd_transferred);
        }
        return true;
    }()) {
        /* handled by Gemini route */
    } else if (req.path == "/tokenize") {
        if (req.method == "POST") {
            handle_tokenize(client_fd, req, *ctx);
        } else {
            send_error(client_fd, 405, "Method Not Allowed",
                       "Method " + req.method + " not allowed for /tokenize; use POST",
                       "invalid_request_error", "Allow: POST, OPTIONS\r\n");
        }
    } else {
        send_error(client_fd, 404, "Not Found", "Unknown endpoint: " + req.method + " " + req.path);
    }
    return fd_transferred;
}

/* Bounded fixed-size HTTP worker pool with atomic queue->active tracking & clean joinable shutdown */
class HttpWorkerPool {
public:
    HttpWorkerPool(uint32_t num_workers, size_t max_queue, const ServerContext* ctx,
                   std::vector<int> pin_cpus = {})
        : max_queue_(max_queue), ctx_(ctx), pin_cpus_(std::move(pin_cpus))
    {
        workers_.reserve(num_workers);
        for (uint32_t i = 0u; i < num_workers; ++i) {
            workers_.emplace_back([this]() { worker_main(); });
        }
    }

    ~HttpWorkerPool() {
        shutdown_and_join();
    }

    bool enqueue(int client_fd) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (stopping_ || queue_.size() >= max_queue_) return false;
            queue_.push_back(client_fd);
        }
        cv_.notify_one();
        return true;
    }

    void begin_shutdown() {
        std::deque<int> queued;
        {
            std::lock_guard<std::mutex> lk(mu_);
            stopping_ = true;
            queued.swap(queue_);
            /* Non-blocking shutdown() under mu_ guarantees every FD is still open & owned by us */
            for (int fd : active_fds_) {
                ::shutdown(fd, SHUT_RDWR);
            }
        }
        cv_.notify_all();
        while (!queued.empty()) {
            int fd = queued.front();
            queued.pop_front();
            send_error(fd, 503, "Service Unavailable", "Server is shutting down", "server_error");
            close(fd);
        }
    }

    void join_all() {
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
        workers_.clear();
    }

    void shutdown_and_join() {
        begin_shutdown();
        join_all();
    }

private:
    void worker_main() {
        if (!pin_cpus_.empty()) {
            pin_current_thread_to_cpus(pin_cpus_);
        }
        while (true) {
            int fd = -1;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&]() { return stopping_ || !queue_.empty(); });
                if (stopping_ && queue_.empty()) return;
                fd = queue_.front();
                queue_.pop_front();
                /* Atomic transition queue_ -> active_fds_ under single mu_ (zero shutdown sweep gap!) */
                active_fds_.insert(fd);
            }
            auto release_fd = [this](int rfd) {
                std::lock_guard<std::mutex> lk(mu_);
                active_fds_.erase(rfd);
            };
            const bool transferred = handle_client(fd, ctx_, release_fd);
            if (!transferred) {
                {
                    /* Erase BEFORE close(fd) so an old worker can never erase a newly reused FD! */
                    std::lock_guard<std::mutex> lk(mu_);
                    active_fds_.erase(fd);
                }
                close(fd);
            }
        }
    }

    size_t                   max_queue_ = 128u;
    const ServerContext*     ctx_       = nullptr;
    std::vector<int>         pin_cpus_;
    std::mutex               mu_;
    std::condition_variable  cv_;
    std::deque<int>          queue_;
    bool                     stopping_  = false;
    std::unordered_set<int>  active_fds_;
    std::vector<std::thread> workers_;
};

static void print_usage(const char* prog) {
    const auto& reg = BackendRegistry::instance();
    fprintf(stderr,
        "Usage: %s --model <path> [--arch <auto|%s>] [options]\n"
        "Serving Options:\n"
        "  --arch <name>                Model backend architecture: auto, %s (default: auto)\n"
        "  --model <path>               Path to model checkpoint file/dir (required)\n"
        "  --host <ip>                  Bind address (default: 127.0.0.1)\n"
        "  --port <port>                TCP listen port (default: 8000)\n"
        "  --model-name <name>          Served model ID for /v1/models (default: backend default)\n"
        "  --tokenizer-dir <dir>        Tokenizer directory (default: backend default)\n"
        "  --chat-template <arg>        Jinja .jinja file path, 'auto', 'native', or backend alias (default: auto)\n"
        "  --max-batch <B>              Max concurrent decode slots 1..32 (default: 32)\n"
        "  --max-ctx <N>                Max context length per request (default: 1048576)\n"
        "  --prefill-quantum <N>        Mixed-mode chunked prefill quantum when decodes active (default: 256; alias --mixed-prefill-quantum)\n"
        "  --concurrent-prefill-quantum <N> Prefill chunk cap when decodes active & backlog >= 1024 (default: 4096)\n"
        "  --prefill-chunk <N>          Solo-mode full-throughput / ragged prefill chunk (default: min(max_ctx, backend default))\n"
        "  --kv-pages <N>               Physical KV pool pages (0 = smart memory-aware auto)\n"
        "  --prefix-cache-slots <N>     Bounded GPU prefix checkpoints (default: 16, 0 = disable)\n"
        "  --kv-disk-dir <dir>          Directory for persistent disk prefix/KV cache (default: off)\n"
        "  --kv-disk-max-gb <GB>        Max disk budget in GiB for --kv-disk-dir (default: 32)\n"
        "  --max-queue <N>              Max waiting inference requests (default: 256)\n"
        "  --no-paged-kv                Disable paged KV pool (use static contiguous KV)\n"
        "  --no-graph                   Disable CUDA Graph capture\n"
        "  --no-pin-pcores              Disable automatic P-core CPU affinity pinning on heterogeneous CPUs\n"
        "  --qwen4-card-defaults        Default omitted sampling params to Qwen4 model card (Think vs Non-think)\n"
        "  --steering-vec <path>        Preload .svec activation steering vector (repeatable, up to 8)\n"
        "  --steering-proj <float>      Server default directional projection scale (default: 0.0)\n"
        "  --steering-add <float>       Server default additive steering scale (default: 0.0)\n"
        "  --steering-tool-safe / --no-steering-tool-safe    Auto-pause inside <tool_call> (default: ON)\n"
        "  --steering-decode-only / --no-steering-decode-only Steer decode/verify only (default: ON)\n"
        "  --steering-alias <alias:vec:proj:add[:decode_only]>  Expose model alias with preset steering\n"
        "  -V, --version                Print version, git commit, and CUDA toolchain info and exit\n"
        "  -h, --help                   Show this help message and exit\n",
        prog, reg.available_arches_csv().c_str(), reg.available_arches_csv().c_str());
    for (const auto& f : reg.all()) {
        f->print_options_help(stderr);
    }
}

static void print_version() {
    const auto& reg = BackendRegistry::instance();
    printf("sparkles_server %s (commit %s, cuda %s, arches: %s)\n",
           SPARKLES_VERSION_STR,
           SPARKLES_COMMIT_STR,
           SPARKLES_CUDA_VERSION_STR,
           reg.available_arches_csv().c_str());
}

} /* anonymous namespace */

int main(int argc, char** argv) {
    Osc7577ServerGuard osc_guard;
    register_builtin_backends();

    std::string arch_arg = "auto";
    std::string chat_template_arg = "auto";
    std::string host = "127.0.0.1";
    int         port = 8000;
    std::string model_name;

    CommonLoadOptions common{};
    common.max_batch      = 32u;
    common.max_ctx        = 1048576u;
    common.prefill_chunk  = 4096u;
    common.paged_kv       = true;
    common.kv_pool_pages  = 0u;
    common.use_cuda_graph = true;

    SchedulerConfig scfg{};
    scfg.mixed_prefill_quantum      = 256u;
    scfg.concurrent_prefill_quantum = 4096u;
    scfg.solo_prefill_quantum       = 4096u;
    scfg.periodic_checkpoint_stride = 8192u;
    scfg.max_prefix_checkpoints     = 16u;
    scfg.max_waiting_requests       = 256u;
    bool prefill_chunk_explicit     = false;
    bool concurrent_quantum_explicit = false;
    bool qwen4_card_defaults        = false;
    bool no_pin_pcores              = false;

    SteeringParams default_steering{};
    std::vector<ServerContext::SteeringAlias> steering_aliases;
    default_steering.vector_id   = -1;
    default_steering.proj_scale  = 0.0f;
    default_steering.add_scale   = 0.0f;
    default_steering.tool_safe   = true;
    default_steering.think_safe  = false;
    default_steering.decode_only = true;

    std::vector<std::string> backend_args;
    for (int i = 1; i < argc; ++i) {
        const char* a = argv[i];
        auto need = [&](const char* flag) -> const char* {
            if (i + 1 >= argc) {
                fprintf(stderr, "Missing argument for %s\n", flag);
                exit(1);
            }
            return argv[++i];
        };
        if (strcmp(a, "--arch") == 0) {
            arch_arg = need(a);
        } else if (strcmp(a, "--model") == 0) {
            common.model_path = need(a);
        } else if (strcmp(a, "--tokenizer-dir") == 0) {
            common.tokenizer_dir = need(a);
        } else if (strcmp(a, "--chat-template") == 0) {
            chat_template_arg = need(a);
        } else if (strcmp(a, "--host") == 0) {
            host = need(a);
        } else if (strcmp(a, "--port") == 0) {
            port = atoi(need(a));
        } else if (strcmp(a, "--model-name") == 0) {
            model_name = need(a);
        } else if (strcmp(a, "--max-batch") == 0) {
            common.max_batch = std::max(1u, std::min(32u, (uint32_t)strtoul(need(a), nullptr, 10)));
        } else if (strcmp(a, "--max-ctx") == 0) {
            common.max_ctx = (uint32_t)strtoul(need(a), nullptr, 10);
        } else if (strcmp(a, "--prefill-quantum") == 0 || strcmp(a, "--mixed-prefill-quantum") == 0) {
            scfg.mixed_prefill_quantum = std::max(16u, (uint32_t)strtoul(need(a), nullptr, 10));
            if (!concurrent_quantum_explicit) {
                scfg.concurrent_prefill_quantum = scfg.mixed_prefill_quantum;
            }
        } else if (strcmp(a, "--concurrent-prefill-quantum") == 0) {
            scfg.concurrent_prefill_quantum = std::max(16u, (uint32_t)strtoul(need(a), nullptr, 10));
            concurrent_quantum_explicit = true;
        } else if (strcmp(a, "--prefill-chunk") == 0) {
            common.prefill_chunk = std::max(64u, (uint32_t)strtoul(need(a), nullptr, 10));
            prefill_chunk_explicit = true;
            scfg.solo_prefill_quantum = common.prefill_chunk;
            scfg.periodic_checkpoint_stride = std::max(8192u, common.prefill_chunk);
        } else if (strcmp(a, "--kv-pages") == 0) {
            common.kv_pool_pages = (uint32_t)strtoul(need(a), nullptr, 10);
        } else if (strcmp(a, "--prefix-cache-slots") == 0) {
            scfg.max_prefix_checkpoints = (uint32_t)strtoul(need(a), nullptr, 10);
        } else if (strcmp(a, "--kv-disk-dir") == 0) {
            scfg.kv_disk_dir = need(a);
        } else if (strcmp(a, "--kv-disk-max-gb") == 0) {
            scfg.kv_disk_max_gb = std::max<uint64_t>(1ull, (uint64_t)strtoull(need(a), nullptr, 10));
        } else if (strcmp(a, "--max-queue") == 0) {
            scfg.max_waiting_requests = (uint32_t)strtoul(need(a), nullptr, 10);
        } else if (strcmp(a, "--no-paged-kv") == 0) {
            common.paged_kv = false;
        } else if (strcmp(a, "--no-graph") == 0) {
            common.use_cuda_graph = false;
        } else if (strcmp(a, "--no-pin-pcores") == 0) {
            no_pin_pcores = true;
        } else if (strcmp(a, "--qwen4-card-defaults") == 0) {
            qwen4_card_defaults = true;
        } else if (strcmp(a, "--steering-vec") == 0) {
            if (common.steering_vec_paths.size() >= 8u) {
                fprintf(stderr, "Error: at most 8 --steering-vec files may be preloaded\n");
                return 1;
            }
            common.steering_vec_paths.emplace_back(need(a));
        } else if (strcmp(a, "--steering-proj") == 0) {
            default_steering.proj_scale = strtof(need(a), nullptr);
        } else if (strcmp(a, "--steering-add") == 0) {
            default_steering.add_scale = strtof(need(a), nullptr);
        } else if (strcmp(a, "--steering-tool-safe") == 0) {
            default_steering.tool_safe = true;
        } else if (strcmp(a, "--no-steering-tool-safe") == 0) {
            default_steering.tool_safe = false;
        } else if (strcmp(a, "--steering-decode-only") == 0) {
            default_steering.decode_only = true;
        } else if (strcmp(a, "--no-steering-decode-only") == 0) {
            default_steering.decode_only = false;
        } else if (strcmp(a, "--steering-alias") == 0) {
            std::string spec = need(a);
            std::vector<std::string> parts;
            size_t pos = 0;
            while (true) {
                size_t next = spec.find(':', pos);
                if (next == std::string::npos) {
                    parts.push_back(spec.substr(pos));
                    break;
                }
                parts.push_back(spec.substr(pos, next - pos));
                pos = next + 1;
            }
            if (parts.size() < 4 || parts.size() > 5 || parts[0].empty() || parts[1].empty()) {
                fprintf(stderr, "Error: --steering-alias requires <alias>:<vec>:<proj_scale>:<add_scale>[:decode_only]\n");
                return 1;
            }
            ServerContext::SteeringAlias sa{};
            sa.alias       = parts[0];
            sa.vector_name = parts[1];
            sa.proj_scale  = strtof(parts[2].c_str(), nullptr);
            sa.add_scale   = strtof(parts[3].c_str(), nullptr);
            sa.decode_only = (parts.size() == 5) ? (atoi(parts[4].c_str()) != 0) : false;
            steering_aliases.push_back(std::move(sa));
        } else if (strcmp(a, "-V") == 0 || strcmp(a, "--version") == 0) {
            print_version();
            return 0;
        } else if (strcmp(a, "-h") == 0 || strcmp(a, "--help") == 0) {
            print_usage(argv[0]);
            return 0;
        } else {
            backend_args.emplace_back(a);
        }
    }

    std::string reg_err;
    const BackendFactory* factory = BackendRegistry::instance().resolve(arch_arg, common.model_path, reg_err);
    if (!factory) {
        fprintf(stderr, "Error: %s\n", reg_err.c_str());
        print_usage(argv[0]);
        return 1;
    }

    if (!prefill_chunk_explicit) {
        const uint32_t def_chunk = std::max<uint32_t>(64u, factory->default_solo_prefill_chunk());
        common.prefill_chunk = std::min<uint32_t>(std::max<uint32_t>(64u, common.max_ctx), def_chunk);
        scfg.solo_prefill_quantum = common.prefill_chunk;
        scfg.periodic_checkpoint_stride = std::max<uint32_t>(8192u, common.prefill_chunk);
    }

    std::string opt_err;
    if (!factory->validate_options(backend_args, opt_err)) {
        fprintf(stderr, "%s\n", opt_err.c_str());
        print_usage(argv[0]);
        return 1;
    }

    if (common.model_path.empty()) {
        fprintf(stderr, "Error: --model is required\n");
        print_usage(argv[0]);
        return 1;
    }
    if (model_name.empty()) {
        model_name = factory->default_model_name();
    }
    if (common.tokenizer_dir.empty()) {
        common.tokenizer_dir = factory->default_tokenizer_dir(common, backend_args);
    }

    signal(SIGINT, signal_handler);
    signal(SIGTERM, signal_handler);
    signal(SIGPIPE, SIG_IGN);

    fprintf(stderr, "[sparkles_server] Loading tokenizer (arch=%s) from %s...\n",
            factory->arch_name(), common.tokenizer_dir.c_str());
    std::string tok_err;
    std::unique_ptr<SparklesTokenizer> tokenizer = factory->create_tokenizer(common.tokenizer_dir, tok_err);
    if (!tokenizer) {
        fprintf(stderr, "[sparkles_server] %s\n", tok_err.c_str());
        return 1;
    }
    fprintf(stderr, "[sparkles_server] Tokenizer ready (%s)\n", tokenizer->summary_info().c_str());

    JinjaTemplate jinja_tpl;
    bool use_jinja = false;
    const bool force_native_chat =
        (chat_template_arg == "native") ||
        (chat_template_arg == tokenizer->native_chat_template_alias());
    if (!force_native_chat) {
        std::string tpl_src;
        if (chat_template_arg == "auto") {
            /* Auto-load chat_template from tokenizer_config.json if present */
            std::ifstream cf(common.tokenizer_dir + "/tokenizer_config.json");
            if (cf.is_open()) {
                std::ostringstream css; css << cf.rdbuf();
                JsonValue cfg_j;
                if (JsonParser::parse(css.str(), cfg_j) && cfg_j.is_object()) {
                    const JsonValue* ct = cfg_j.get("chat_template");
                    if (ct && ct->is_string() && !ct->sval.empty()) {
                        tpl_src = ct->sval;
                    }
                }
            }
        } else {
            std::ifstream tf(chat_template_arg);
            if (!tf.is_open()) {
                fprintf(stderr, "[sparkles_server] Failed to open --chat-template file: %s\n",
                        chat_template_arg.c_str());
                return 1;
            }
            std::ostringstream tss; tss << tf.rdbuf();
            tpl_src = tss.str();
        }
        if (!tpl_src.empty()) {
            std::string cerr;
            if (!jinja_tpl.compile(tpl_src, &cerr)) {
                fprintf(stderr, "[sparkles_server] Failed to compile Jinja chat template: %s\n", cerr.c_str());
                return 1;
            }
            use_jinja = true;
            fprintf(stderr, "[sparkles_server] Loaded Jinja chat template (%zu bytes, source=%s)\n",
                    tpl_src.size(), chat_template_arg.c_str());
        }
    }

    double load_s = 0.0;
    std::string load_err;
    std::unique_ptr<SparklesBackend> backend = factory->create_backend(common, backend_args, &load_s, load_err);
    if (!backend) {
        fprintf(stderr, "[sparkles_server] %s\n", load_err.c_str());
        return 1;
    }
    if (!prefill_chunk_explicit && backend->caps().default_solo_prefill_chunk >= 64u) {
        uint32_t solo_q = std::min<uint32_t>(common.prefill_chunk, backend->caps().default_solo_prefill_chunk);
        if (backend->caps().prefill_chunk_cap > 0u) {
            solo_q = std::min<uint32_t>(solo_q, backend->caps().prefill_chunk_cap);
        }
        scfg.solo_prefill_quantum = std::max<uint32_t>(64u, solo_q);
        scfg.periodic_checkpoint_stride = std::max<uint32_t>(8192u, scfg.solo_prefill_quantum);
    }
    double warmup_ms = 0.0;
    if (common.use_cuda_graph) {
        if (!backend->warmup_serving_graphs(&warmup_ms)) {
            fprintf(stderr, "[sparkles_server] Warning: serving graph pre-capture failed; continuing with lazy capture\n");
        }
    }
    fprintf(stderr, "[sparkles_server] Model loaded in %.2f s (arch=%s, graph warmup: %.1f ms, GPU allocated: %.2f GB, kv_pages=%u)\n",
            load_s, backend->caps().model_arch.c_str(), warmup_ms,
            backend->gpu_allocated_gb(), backend->caps().kv_pool_pages);

    scfg.think_open_id      = tokenizer->think_open_id();
    scfg.think_close_id     = tokenizer->think_close_id();
    scfg.tool_call_open_id  = tokenizer->tool_call_open_id();
    scfg.tool_call_close_id = tokenizer->tool_call_close_id();
    scfg.pin_pcores         = !no_pin_pcores;

    const PcoreTopology    pcore_topo  = no_pin_pcores ? PcoreTopology{} : detect_pcores();
    const std::vector<int> http_pcores = http_pcores_for(pcore_topo);
    std::string pcore_affinity_str = "homogeneous";
    if (no_pin_pcores) {
        pcore_affinity_str = "disabled";
        fprintf(stderr, "[sparkles_server] P-core affinity: disabled (--no-pin-pcores)\n");
    } else if (pcore_topo.heterogeneous && !pcore_topo.pcores.empty()) {
        pcore_affinity_str = pcore_topo.summary() +
            " (scheduler=cpu" + std::to_string(pcore_topo.pcores[0]) +
            ", http=cpus " + format_cpu_list(http_pcores) + ")";
        fprintf(stderr, "[sparkles_server] P-core affinity: %s\n", pcore_affinity_str.c_str());
    } else {
        fprintf(stderr, "[sparkles_server] P-core affinity: homogeneous (unpinned)\n");
    }

    if (!backend->steering_vectors().empty() &&
        (default_steering.proj_scale != 0.0f || default_steering.add_scale != 0.0f)) {
        default_steering.vector_id = 0;
    }

    std::unique_ptr<joint::Lane> decisions;
    // Yield only between GPU steps and outside the admission lock. Both
    // schedulers contend with the same cold loader for unified memory.
    size_t restore_yield_ms = 0;
    auto yield_to_restore = [&](bool generated) {
        if (generated && restore_yield_ms && decisions && decisions->restoring())
            std::this_thread::sleep_for(std::chrono::milliseconds(restore_yield_ms));
    };
    if (const char* mode=getenv("SPARKLES_CLEF")) {
#if SPARKLES_ENABLE_CLEF
        const char* dir=getenv("SPARKLES_CLEF_DIR");
        const char* opt=getenv("SPARKLES_CLEF_IDLE");
        if ((opt && strcmp(opt,"0") && strcmp(opt,"1")) ||
            std::any_of(steering_aliases.begin(),steering_aliases.end(),
                        [](const auto& a){ return joint::is_model(a.alias); })) {
            fprintf(stderr,"Invalid SPARKLES_CLEF_IDLE or conflicting Clef alias\n");
            return 1;
        }
        if (backend->caps().model_arch!="qwen4" ||
            joint::is_model(model_name) || (strcmp(mode,"disk") && strcmp(mode,"shared"))) {
            fprintf(stderr,"Clef requires Qwen4 and SPARKLES_CLEF=disk or shared\n");
            return 1;
        }
        size_t release_seconds = 0;
        if (const char* limit = getenv("SPARKLES_CLEF_RELEASE_SECONDS")) {
            if (!parse_decimal_size(limit, 86400, release_seconds) ||
                (release_seconds && strcmp(mode, "shared"))) {
                fprintf(stderr, "SPARKLES_CLEF_RELEASE_SECONDS needs 0..86400; release requires shared mode\n");
                return 1;
            }
        }
        const char* bg = getenv("SPARKLES_CLEF_ASYNC_RESTORE");
        const bool background = bg && !strcmp(bg, "1");
        if (const char* value = getenv("SPARKLES_CLEF_RESTORE_YIELD_MS")) {
            if (!parse_decimal_size(value, 100, restore_yield_ms) || (restore_yield_ms && !background)) {
                fprintf(stderr, "Clef restore yield requires async restore and 0..100 ms\n");
                return 1;
            }
        }
        size_t min_gib = 32; // GB10: ~24 GiB measured plus staging and KV headroom
        const char* min_env = getenv("SPARKLES_CLEF_MIN_AVAILABLE_GIB");
        if ((bg && !background && strcmp(bg, "0")) || (background && !release_seconds) ||
            (min_env && (!parse_decimal_size(min_env, 4096, min_gib) || min_gib < 32))) {
            fprintf(stderr, "Invalid Clef restore settings: async=0|1 (1 requires idle release), minimum=32..4096 GiB\n");
            return 1;
        }
        auto head = joint::load_head(dir && *dir ? dir : ".", !strcmp(mode,"disk") ? nullptr : backend.get());
        if (!head) return 1;
        auto admit = [min_gib] {
            std::ifstream input("/proc/meminfo");
            std::string line;
            while (std::getline(input, line)) {
                unsigned long long kb = 0;
                if (std::sscanf(line.c_str(), "MemAvailable: %llu kB", &kb) == 1)
                    return kb >= (uint64_t(min_gib) << 20);
            }
            return false;
        };
        decisions=std::make_unique<joint::Lane>(std::move(head), std::chrono::seconds(release_seconds),
                                                background, admit, http_pcores);
        // Force lazy head weights and kernel setup before advertising readiness.
        if (!decisions->warmup()) {
            fprintf(stderr,"Clef semantic warmup failed\n");
            return 1;
        }
        const bool idle_only=!opt || !strcmp(opt,"1");
        scfg.auxiliary_step=[&,idle_only](bool chat){
            const bool progress = decisions->tick(chat,idle_only);
            yield_to_restore(chat);
            return progress;
        };
        scfg.auxiliary_pending=[&](){ return decisions->runnable(); };
#else
        fprintf(stderr,"SPARKLES_CLEF=%s requires a Qwen4 build\n",mode);
        return 1;
#endif
    }
    auto scheduler = std::make_unique<SparklesScheduler>(backend.get(), scfg);
    scheduler->start();

    ToolReplayCache tool_cache(4096u);
    proto::ResponseContinuationStore resp_store(512u);
    AsyncSseWorker  sse_worker(http_pcores);

    ServerContext ctx{};
    ctx.backend             = backend.get();
    ctx.decisions           = decisions.get();
    ctx.scheduler           = scheduler.get();
    ctx.tokenizer           = tokenizer.get();
    ctx.tool_cache          = &tool_cache;
    ctx.resp_store          = &resp_store;
    ctx.sse_worker          = &sse_worker;
    ctx.jinja_tpl           = use_jinja ? &jinja_tpl : nullptr;
    ctx.use_jinja           = use_jinja;
    ctx.qwen4_card_defaults = qwen4_card_defaults;
    ctx.model_name          = model_name;
    ctx.pcore_affinity      = pcore_affinity_str;
    ctx.created_ts          = unix_timestamp();
    ctx.default_steering    = default_steering;
    ctx.steering_aliases    = std::move(steering_aliases);
    for (const auto& sa : ctx.steering_aliases) {
        if (ctx.backend->find_steering_vector(sa.vector_name) < 0) {
            fprintf(stderr, "[sparkles_server] Warning: --steering-alias '%s' references unloaded vector '%s'\n",
                    sa.alias.c_str(), sa.vector_name.c_str());
        }
    }
    ctx.host                = host;
    ctx.port                = port;
    ctx.pid                 = (int)getpid();
    ctx.session_id          = generate_session_id(ctx.pid, port);
    ctx.max_queue           = (int)scfg.max_waiting_requests;

    int listen_fd = socket(AF_INET, SOCK_STREAM, 0);
    if (listen_fd < 0) {
        perror("socket");
        sse_worker.begin_shutdown();
        scheduler->stop();
        sse_worker.join();
        scheduler.reset();
        decisions.reset();
        backend.reset();
        return 1;
    }
    int opt = 1;
    setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port   = htons((uint16_t)port);
    if (inet_pton(AF_INET, host.c_str(), &addr.sin_addr) <= 0) {
        fprintf(stderr, "[sparkles_server] Invalid bind host: %s\n", host.c_str());
        close(listen_fd);
        sse_worker.begin_shutdown();
        scheduler->stop();
        sse_worker.join();
        scheduler.reset();
        decisions.reset();
        backend.reset();
        return 1;
    }
    if (bind(listen_fd, (sockaddr*)&addr, sizeof(addr)) < 0) {
        perror("bind");
        close(listen_fd);
        sse_worker.begin_shutdown();
        scheduler->stop();
        sse_worker.join();
        scheduler.reset();
        decisions.reset();
        backend.reset();
        return 1;
    }
    if (listen(listen_fd, 128) < 0) {
        perror("listen");
        close(listen_fd);
        sse_worker.begin_shutdown();
        scheduler->stop();
        sse_worker.join();
        scheduler.reset();
        decisions.reset();
        backend.reset();
        return 1;
    }
    {
        if (port == 0) {
            struct sockaddr_in bound{};
            socklen_t blen = sizeof(bound);
            if (getsockname(listen_fd, (struct sockaddr*)&bound, &blen) == 0) {
                port     = (int)ntohs(bound.sin_port);
                ctx.port = port;
            }
        }
        int lflags = fcntl(listen_fd, F_GETFL, 0);
        if (lflags >= 0) fcntl(listen_fd, F_SETFL, lflags | O_NONBLOCK);
    }

    /* Atomic runtime session registration (Wave 1B): write session file for CLI discovery.
     * SessionFileGuard unlinks it on clean shutdown (RAII, runs when main() returns). */
    SessionFileGuard session_guard;
    {
        bool is_tmp_fallback = false;
        const std::string session_dir = resolve_session_dir(&is_tmp_fallback);
        mkdir_recursive(session_dir, 0700);
        if (validate_session_dir(session_dir, is_tmp_fallback)) {
            const uint64_t starttime = read_proc_self_starttime();
            const std::string session_path = write_session_file(
                session_dir, ctx, backend->caps().model_arch, starttime);
            if (!session_path.empty()) {
                session_guard = SessionFileGuard(session_path);
                fprintf(stderr, "[sparkles_server] Session registered: %s (id=%s)\n",
                        session_path.c_str(), ctx.session_id.c_str());
            }
        }
    }

    const uint32_t num_workers = std::max(16u, std::min(64u, backend->caps().max_batch * 4u));
    HttpWorkerPool pool(num_workers, 128u, &ctx, http_pcores);

    /* Pin accept loop (main thread) to HTTP P-cores AFTER all child threads (including
     * unpinned --kv-disk-dir spill thread & dedicated scheduler P-core) are spawned. */
    if (!http_pcores.empty()) {
        pin_current_thread_to_cpus(http_pcores);
    }

    fprintf(stderr, "[sparkles_server] Listening on http://%s:%d (session=%s, workers=%u, async_sse=1, mixed_quantum=%u, concurrent_quantum=%u, solo_chunk=%u, prefix_ckpts=%u)\n",
            host.c_str(), port, ctx.session_id.c_str(), num_workers, scfg.mixed_prefill_quantum, scfg.concurrent_prefill_quantum, scfg.solo_prefill_quantum, scfg.max_prefix_checkpoints);
    fflush(stderr);

    osc_guard.on_listening(argc, argv);

    while (!g_shutdown.load(std::memory_order_acquire)) {
        struct pollfd pfd{};
        pfd.fd     = listen_fd;
        pfd.events = POLLIN;
        int pr = poll(&pfd, 1, 100);
        if (pr <= 0) continue;

        while (!g_shutdown.load(std::memory_order_acquire)) {
            sockaddr_in cli_addr{};
            socklen_t cli_len = sizeof(cli_addr);
            int cli_fd = accept(listen_fd, (sockaddr*)&cli_addr, &cli_len);
            if (cli_fd < 0) {
                if (errno == EAGAIN || errno == EWOULDBLOCK) break;
                if (errno == EINTR) continue;
                break;
            }
            if (!pool.enqueue(cli_fd)) {
                send_error(cli_fd, 503, "Service Unavailable", "Server connection queue is full", "server_error");
                close(cli_fd);
            }
        }
    }

    /* Ordered, leak-free teardown:
     * 1. Stop accepting new TCP connections
     * 2. Unblock HTTP workers & AsyncSseWorker and stop scheduler
     * 3. Join ALL HTTP worker threads and AsyncSseWorker unconditionally
     * 4. Destroy scheduler (frees prefix snapshots via backend) BEFORE destroying backend! */
    fprintf(stderr, "\n[sparkles_server] Shutting down cleanly...\n");
    osc_guard.on_shutdown(g_shutdown_signal.load(std::memory_order_acquire));
    session_guard.reset();
    close(listen_fd);
    pool.begin_shutdown();
    sse_worker.begin_shutdown();
    scheduler->stop();
    pool.join_all();
    sse_worker.join();
    scheduler.reset();
    decisions.reset();
    backend.reset();
    fprintf(stderr, "[sparkles_server] Stopped.\n");
    return 0;
}
