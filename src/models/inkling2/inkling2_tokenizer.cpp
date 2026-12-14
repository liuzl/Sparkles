/*
 * Self-contained C++17 Inkling-2-Mini o200k Tiktoken BPE Tokenizer,
 * Inkling-2 Chat Protocol Renderer, and Streaming UTF-8 / Thinking / JSON Tool Decoder.
 */

#include "inkling2_tokenizer.h"
#include "inkling2_unicode_tables.h"
#include "sparkles_json.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>

namespace sparkles {
namespace {

using namespace inkling2_unicode;

static constexpr uint32_t RANK_INF = 0xFFFFFFFFu;

static inline uint64_t fnv1a_64(const void* data, size_t len) {
    const uint8_t* p = (const uint8_t*)data;
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; ++i) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h ? h : 1ULL;
}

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
    out.reserve((len * 3u) / 4u);
    uint32_t val = 0u;
    int valb = -8;
    for (size_t i = 0u; i < len; ++i) {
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

static inline size_t decode_utf8(const char* s, size_t n, size_t pos, uint32_t& cp) {
    const uint8_t b0 = (uint8_t)s[pos];
    if (b0 < 0x80u) { cp = b0; return 1u; }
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

static inline size_t match_contraction(const char* s, size_t n, size_t pos) {
    if (pos + 1u >= n || s[pos] != '\'') return pos;
    const char c1 = ascii_lower(s[pos + 1u]);
    if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return pos + 2u;
    if (pos + 2u < n) {
        const char c2 = ascii_lower(s[pos + 2u]);
        if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
            return pos + 3u;
        }
    }
    return pos;
}

/* Match ULMOM* LLMOM+ starting at `start`; returns end > start if matched, else 0. */
static size_t match_ulmom_star_llmom_plus(const char* s, size_t n, size_t start) {
    size_t p = start;
    size_t last_llmom_end = 0u;
    while (p < n) {
        uint32_t cp = 0u;
        size_t l = decode_utf8(s, n, p, cp);
        if (!is_ULMOM(cp)) break;
        if (is_LLMOM(cp)) last_llmom_end = p + l;
        p += l;
    }
    size_t llmom_start = p;
    while (p < n) {
        uint32_t cp = 0u;
        size_t l = decode_utf8(s, n, p, cp);
        if (!is_LLMOM(cp)) break;
        p += l;
    }
    if (p > llmom_start) return match_contraction(s, n, p);
    if (last_llmom_end > start) return match_contraction(s, n, last_llmom_end);
    return 0u;
}

/* Match ULMOM+ LLMOM* starting at `start`; returns end > start if matched, else 0. */
static size_t match_ulmom_plus_llmom_star(const char* s, size_t n, size_t start) {
    size_t p = start;
    while (p < n) {
        uint32_t cp = 0u;
        size_t l = decode_utf8(s, n, p, cp);
        if (!is_ULMOM(cp)) break;
        p += l;
    }
    if (p == start) return 0u;
    while (p < n) {
        uint32_t cp = 0u;
        size_t l = decode_utf8(s, n, p, cp);
        if (!is_LLMOM(cp)) break;
        p += l;
    }
    return match_contraction(s, n, p);
}

/* Exact matcher for o200k regex in Inkling-2-Mini tokenizer.json:
 *   1) [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?
 *   2) [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?
 *   3) \p{N}{1,3}
 *   4)  ?[^\s\p{L}\p{N}]+[\r\n/]*
 *   5) \s*[\r\n]+
 *   6) \s+(?!\S)
 *   7) \s+
 */
static size_t next_pretoken(const char* s, size_t n, size_t pos) {
    if (pos >= n) return n;

    uint32_t cp0 = 0u;
    const size_t len0 = decode_utf8(s, n, pos, cp0);
    const bool l0 = is_L(cp0);
    const bool n0 = !l0 && is_N(cp0);
    const bool opt_prefix_ok = (cp0 != '\r' && cp0 != '\n' && !l0 && !n0);

    /* Branch 1 */
    if (opt_prefix_ok && pos + len0 < n) {
        size_t e = match_ulmom_star_llmom_plus(s, n, pos + len0);
        if (e > 0u) return e;
    }
    {
        size_t e = match_ulmom_star_llmom_plus(s, n, pos);
        if (e > 0u) return e;
    }

    /* Branch 2 */
    if (opt_prefix_ok && pos + len0 < n) {
        size_t e = match_ulmom_plus_llmom_star(s, n, pos + len0);
        if (e > 0u) return e;
    }
    {
        size_t e = match_ulmom_plus_llmom_star(s, n, pos);
        if (e > 0u) return e;
    }

    /* Branch 3: \p{N}{1,3} */
    if (n0) {
        size_t p = pos + len0;
        int cnt = 1;
        while (p < n && cnt < 3) {
            uint32_t cp = 0u;
            size_t l = decode_utf8(s, n, p, cp);
            if (!is_N(cp)) break;
            p += l;
            ++cnt;
        }
        return p;
    }

    /* Branch 4:  ?[^\s\p{L}\p{N}]+[\r\n/]* */
    auto is_b4_char = [](uint32_t cp) { return !is_WS(cp) && !is_L(cp) && !is_N(cp); };
    if (is_b4_char(cp0)) {
        size_t p = pos + len0;
        while (p < n) {
            uint32_t cp = 0u;
            size_t l = decode_utf8(s, n, p, cp);
            if (!is_b4_char(cp)) break;
            p += l;
        }
        while (p < n && (s[p] == '\r' || s[p] == '\n' || s[p] == '/')) ++p;
        return p;
    }
    if (cp0 == ' ' && pos + 1u < n) {
        uint32_t cp1 = 0u;
        size_t len1 = decode_utf8(s, n, pos + 1u, cp1);
        if (is_b4_char(cp1)) {
            size_t p = pos + 1u + len1;
            while (p < n) {
                uint32_t cp = 0u;
                size_t l = decode_utf8(s, n, p, cp);
                if (!is_b4_char(cp)) break;
                p += l;
            }
            while (p < n && (s[p] == '\r' || s[p] == '\n' || s[p] == '/')) ++p;
            return p;
        }
    }

    /* Branches 5, 6, 7: whitespace */
    if (is_WS(cp0)) {
        size_t ws_end = pos + len0;
        size_t last_nl_end = (cp0 == '\r' || cp0 == '\n') ? ws_end : 0u;
        size_t prev_ws_start = pos;
        while (ws_end < n) {
            uint32_t cp = 0u;
            size_t l = decode_utf8(s, n, ws_end, cp);
            if (!is_WS(cp)) break;
            prev_ws_start = ws_end;
            ws_end += l;
            if (cp == '\r' || cp == '\n') last_nl_end = ws_end;
        }
        if (last_nl_end > pos) return last_nl_end;   /* Branch 5: \s*[\r\n]+ */
        if (ws_end == n) return ws_end;              /* Branch 6: \s+(?!\S) at EOF */
        if (prev_ws_start > pos) return prev_ws_start; /* Branch 6: leave last ws before \S */
        return ws_end;                               /* Branch 7: \s+ */
    }

    return pos + len0;
}

static bool resolve_effort_string(const ChatTemplateOptions& opts, std::string& out_num) {
    std::string key = opts.reasoning_effort;
    if (key.empty()) {
        if (opts.enable_thinking == 0) {
            out_num = "0";
            return true;
        }
        out_num = "0.9";
        return true;
    }
    /* Trim whitespace */
    size_t a = 0u, b = key.size();
    while (a < b && (key[a] == ' ' || key[a] == '\t' || key[a] == '\r' || key[a] == '\n')) ++a;
    while (b > a && (key[b - 1u] == ' ' || key[b - 1u] == '\t' || key[b - 1u] == '\r' || key[b - 1u] == '\n')) --b;
    key = key.substr(a, b - a);

    if (key == "none" || key == "off") { out_num = "0"; return true; }
    if (key == "minimal")              { out_num = "0.1"; return true; }
    if (key == "low")                  { out_num = "0.2"; return true; }
    if (key == "medium")               { out_num = "0.7"; return true; }
    if (key == "high")                 { out_num = "0.9"; return true; }
    if (key == "xhigh" || key == "max"){ out_num = "0.99"; return true; }

    /* Numeric float in [0.0, 0.99] */
    char* endptr = nullptr;
    double v = std::strtod(key.c_str(), &endptr);
    if (endptr && *endptr == '\0' && std::isfinite(v) && v >= 0.0 && v <= 0.99) {
        if (v == 0.0) { out_num = "0"; return true; }
        char buf[64];
        std::snprintf(buf, sizeof(buf), "%.6g", v);
        out_num = buf;
        return true;
    }
    return false;
}

/* Compact sorted-key JSON serialization matching Jinja tojson(sort_keys=true, separators=(",", ":")) */
static void dump_canonical_json(const JsonValue& v, std::string& out) {
    switch (v.type) {
        case JsonValue::NUL:
            out += "null";
            return;
        case JsonValue::BOOL:
            out += v.bval ? "true" : "false";
            return;
        case JsonValue::NUMBER:
            if (v.has_int64) out += std::to_string(v.ival);
            else if (v.has_uint64) out += std::to_string(v.uval);
            else if (!v.num_raw.empty()) out += v.num_raw;
            else {
                char buf[64];
                std::snprintf(buf, sizeof(buf), "%.17g", v.nval);
                out += buf;
            }
            return;
        case JsonValue::STRING:
            out += json_escape(v.sval);
            return;
        case JsonValue::ARRAY:
            out.push_back('[');
            for (size_t i = 0u; i < v.arr.size(); ++i) {
                if (i > 0u) out.push_back(',');
                dump_canonical_json(v.arr[i], out);
            }
            out.push_back(']');
            return;
        case JsonValue::OBJECT: {
            out.push_back('{');
            bool first = true;
            for (const auto& kv : v.obj) {
                if (!first) out.push_back(',');
                first = false;
                out += json_escape(kv.first);
                out.push_back(':');
                dump_canonical_json(kv.second, out);
            }
            out.push_back('}');
            return;
        }
    }
}

/* Extract complete valid UTF-8 prefix from pending byte buffer (leaving incomplete tail in pending). */
static std::string extract_valid_utf8(std::string& pending, bool flush_incomplete) {
    std::string out;
    size_t i = 0u;
    const size_t n = pending.size();
    while (i < n) {
        const uint8_t b0 = (uint8_t)pending[i];
        if (b0 < 0x80u) {
            out.push_back((char)b0);
            ++i;
            continue;
        }
        size_t need = 0u;
        if ((b0 & 0xE0u) == 0xC0u) need = 2u;
        else if ((b0 & 0xF0u) == 0xE0u) need = 3u;
        else if ((b0 & 0xF8u) == 0xF0u) need = 4u;
        else {
            out += "\xEF\xBF\xBD";
            ++i;
            continue;
        }
        if (i + need > n) {
            if (flush_incomplete) {
                out += "\xEF\xBF\xBD";
                i = n;
            }
            break;
        }
        uint32_t cp = 0u;
        size_t consumed = decode_utf8(pending.data(), n, i, cp);
        if (consumed == need && cp != 0xFFFDu) {
            out.append(pending.data() + i, need);
            i += need;
        } else {
            out += "\xEF\xBF\xBD";
            ++i;
        }
    }
    pending.erase(0u, i);
    return out;
}

class Inkling2StreamDecoder final : public SparklesStreamDecoder {
public:
    Inkling2StreamDecoder(const Inkling2Tokenizer* tok, const StreamDecoderOptions& opts)
        : tok_(tok), opts_(opts) {}

    StreamDelta push_token(int32_t token_id) override {
        StreamDelta d;
        if (stopped_) return d;

        /* Handle Inkling-2 structural channel tokens */
        if (token_id == Inkling2Tokenizer::EOS_ID) {
            stopped_ = true;
            return d;
        }
        if (token_id == Inkling2Tokenizer::MSG_MODEL_ID) {
            flush_active_channel(d, true);
            mode_ = Mode::HEADER;
            header_buf_.clear();
            return d;
        }
        if (token_id == Inkling2Tokenizer::CONTENT_THINK_ID) {
            mode_ = opts_.split_think ? Mode::THINK : Mode::TEXT;
            return d;
        }
        if (token_id == Inkling2Tokenizer::CONTENT_TEXT_ID ||
            token_id == Inkling2Tokenizer::CONTENT_ERR_ID ||
            token_id == Inkling2Tokenizer::CONTENT_TOOL_TEXT) {
            mode_ = Mode::TEXT;
            return d;
        }
        if (token_id == Inkling2Tokenizer::CONTENT_TOOL_JSON) {
            if (opts_.parse_tool_calls) {
                mode_ = Mode::TOOL_JSON;
                tool_json_buf_.clear();
            } else {
                mode_ = Mode::TEXT;
            }
            return d;
        }
        if (token_id == Inkling2Tokenizer::END_MESSAGE_ID) {
            if (mode_ == Mode::TOOL_JSON) {
                finalize_tool_json(d);
            } else {
                flush_active_channel(d, true);
            }
            mode_ = Mode::IDLE;
            return d;
        }

        if (opts_.skip_special_in_text && tok_->is_special_token(token_id)) {
            return d;
        }

        const std::string bytes = tok_->decode_token_bytes(token_id);
        if (bytes.empty()) return d;

        if (mode_ == Mode::HEADER) {
            /* Recipient/tool name between <|message_model|> and <|content_*|>; ignore in text */
            header_buf_ += bytes;
            return d;
        }
        if (mode_ == Mode::TOOL_JSON) {
            tool_json_buf_ += bytes;
            return d;
        }
        /* Default / TEXT / THINK */
        if (mode_ == Mode::IDLE) {
            /* Fallback if model emits raw text without framing */
            mode_ = Mode::TEXT;
        }
        if (mode_ == Mode::THINK) {
            pending_think_ += bytes;
            d.reasoning += extract_valid_utf8(pending_think_, false);
        } else {
            pending_text_ += bytes;
            std::string piece = extract_valid_utf8(pending_text_, false);
            apply_stop_filter(piece, d);
        }
        return d;
    }

    StreamDelta finish() override {
        StreamDelta d;
        if (mode_ == Mode::TOOL_JSON && !tool_json_buf_.empty()) {
            finalize_tool_json(d);
        }
        flush_active_channel(d, true);
        if (!stop_hold_.empty() && !stopped_) {
            d.content += stop_hold_;
            stop_hold_.clear();
        }
        return d;
    }

    bool has_tool_calls() const override { return !completed_calls_.empty(); }
    bool has_tool_error() const override { return !tc_error_.empty(); }
    const std::string& tool_error() const override { return tc_error_; }
    const std::vector<CompletedToolCall>& completed_tool_calls() const override { return completed_calls_; }

private:
    enum class Mode { IDLE, HEADER, THINK, TEXT, TOOL_JSON };

    void flush_active_channel(StreamDelta& d, bool flush_incomplete) {
        if (!pending_think_.empty()) {
            d.reasoning += extract_valid_utf8(pending_think_, flush_incomplete);
        }
        if (!pending_text_.empty()) {
            std::string piece = extract_valid_utf8(pending_text_, flush_incomplete);
            apply_stop_filter(piece, d);
        }
    }

    void apply_stop_filter(const std::string& piece, StreamDelta& d) {
        if (opts_.stop_seqs.empty()) {
            d.content += piece;
            return;
        }
        stop_hold_ += piece;
        for (const auto& s : opts_.stop_seqs) {
            if (s.empty()) continue;
            size_t pos = stop_hold_.find(s);
            if (pos != std::string::npos) {
                d.content.append(stop_hold_, 0u, pos);
                stop_hold_.clear();
                stopped_ = true;
                d.hit_stop = true;
                return;
            }
        }
        size_t max_keep = 0u;
        for (const auto& s : opts_.stop_seqs) {
            if (s.size() > 1u && s.size() - 1u > max_keep) max_keep = s.size() - 1u;
        }
        if (stop_hold_.size() > max_keep) {
            size_t emit_n = stop_hold_.size() - max_keep;
            d.content.append(stop_hold_, 0u, emit_n);
            stop_hold_.erase(0u, emit_n);
        }
    }

    void finalize_tool_json(StreamDelta& d) {
        JsonValue root;
        std::string perr;
        if (!JsonParser::parse(tool_json_buf_, root, &perr) || !root.is_object()) {
            tc_error_ = "Invalid Inkling-2 tool JSON: " + perr;
            tool_json_buf_.clear();
            return;
        }
        const JsonValue* name_v = root.get("name");
        const JsonValue* args_v = root.get("args");
        if (!name_v || name_v->type != JsonValue::STRING) {
            tc_error_ = "Missing string 'name' in Inkling-2 tool call";
            tool_json_buf_.clear();
            return;
        }
        std::string fname = name_v->sval;
        std::string args_json = "{}";
        if (args_v && args_v->is_object()) {
            args_json.clear();
            dump_canonical_json(*args_v, args_json);
        } else if (args_v && args_v->type == JsonValue::STRING) {
            args_json = args_v->sval;
        }

        uint32_t idx = (uint32_t)completed_calls_.size();
        char id_buf[64];
        std::snprintf(id_buf, sizeof(id_buf), "call_%08llx_%u",
                      (unsigned long long)(opts_.call_id_seed ^ ((uint64_t)idx * 0x9E3779B97F4A7C15ULL)),
                      idx);

        ToolCallDelta open_d;
        open_d.index = idx;
        open_d.id = id_buf;
        open_d.name = fname;
        open_d.arguments_delta = args_json;
        open_d.is_open = true;
        d.tool_call_deltas.push_back(std::move(open_d));

        CompletedToolCall c;
        c.index = idx;
        c.id = id_buf;
        c.name = fname;
        c.arguments_json = args_json;
        c.raw_xml_body = tool_json_buf_;
        completed_calls_.push_back(std::move(c));
        tool_json_buf_.clear();
    }

    const Inkling2Tokenizer* tok_ = nullptr;
    StreamDecoderOptions     opts_;
    Mode                     mode_ = Mode::IDLE;
    bool                     stopped_ = false;
    std::string              header_buf_;
    std::string              pending_think_;
    std::string              pending_text_;
    std::string              stop_hold_;
    std::string              tool_json_buf_;
    std::string              tc_error_;
    std::vector<CompletedToolCall> completed_calls_;
};

} /* anonymous namespace */

bool Inkling2Tokenizer::load(const std::string& tokenizer_dir) {
    loaded_ = false;
    vocab_arena_.clear();
    hash_table_.clear();
    decoder_.clear();
    for (int i = 0; i < 256; ++i) specials_by_first_[i].clear();

    std::string model_path = tokenizer_dir + "/tiktoken/tokenizer.model";
    std::ifstream ifs(model_path, std::ios::binary);
    if (!ifs) {
        model_path = tokenizer_dir + "/tokenizer.model";
        ifs.open(model_path, std::ios::binary);
    }
    if (!ifs) {
        std::fprintf(stderr, "Inkling2Tokenizer: cannot open %s/tiktoken/tokenizer.model\n",
                     tokenizer_dir.c_str());
        return false;
    }

    decoder_.resize((size_t)UNPADDED_VOCAB);
    vocab_arena_.reserve(2u * 1024u * 1024u);

    std::vector<uint32_t> off_vec;
    std::vector<uint16_t> len_vec;
    std::vector<int32_t>  id_vec;
    off_vec.reserve((size_t)NUM_BASE_TOKENS);
    len_vec.reserve((size_t)NUM_BASE_TOKENS);
    id_vec.reserve((size_t)NUM_BASE_TOKENS);

    std::string line, raw;
    uint32_t loaded_cnt = 0u;
    while (std::getline(ifs, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        size_t sp = line.find(' ');
        if (sp == std::string::npos) continue;
        int32_t rank = (int32_t)std::strtol(line.c_str() + sp + 1u, nullptr, 10);
        if (rank < 0 || rank >= UNPADDED_VOCAB) continue;
        if (!base64_decode(line.data(), sp, raw)) continue;

        decoder_[(size_t)rank] = raw;
        ++loaded_cnt;

        if (rank < NUM_BASE_TOKENS) {
            uint32_t off = (uint32_t)vocab_arena_.size();
            vocab_arena_.insert(vocab_arena_.end(), raw.begin(), raw.end());
            off_vec.push_back(off);
            len_vec.push_back((uint16_t)raw.size());
            id_vec.push_back(rank);
        } else {
            if (!raw.empty()) {
                SpecialEntry se;
                se.text = raw;
                se.id = rank;
                specials_by_first_[(uint8_t)raw[0]].push_back(std::move(se));
            }
        }
    }

    if (loaded_cnt < (uint32_t)NUM_BASE_TOKENS) {
        std::fprintf(stderr, "Inkling2Tokenizer: incomplete vocab (%u entries)\n", loaded_cnt);
        return false;
    }

    /* Sort special entries longest-first per leading byte */
    for (int i = 0; i < 256; ++i) {
        auto& v = specials_by_first_[i];
        std::sort(v.begin(), v.end(), [](const SpecialEntry& a, const SpecialEntry& b) {
            return a.text.size() > b.text.size();
        });
    }

    /* Build power-of-2 open-addressing hash table (load factor < 0.5) */
    uint32_t cap = 1u;
    while (cap < off_vec.size() * 2u) cap <<= 1u;
    hash_table_.assign(cap, HashSlot{});
    hash_mask_ = cap - 1u;

    for (size_t i = 0u; i < off_vec.size(); ++i) {
        uint64_t h = fnv1a_64(vocab_arena_.data() + off_vec[i], len_vec[i]);
        uint32_t slot = (uint32_t)h & hash_mask_;
        while (hash_table_[slot].id >= 0) {
            slot = (slot + 1u) & hash_mask_;
        }
        hash_table_[slot] = HashSlot{h, off_vec[i], len_vec[i], id_vec[i]};
    }

    loaded_ = true;
    return true;
}

std::string Inkling2Tokenizer::summary_info() const {
    char buf[160];
    std::snprintf(buf, sizeof(buf), "vocab=%u (base=%d + %d special), eos=%d, pad=%d",
                  vocab_size(), NUM_BASE_TOKENS, UNPADDED_VOCAB - NUM_BASE_TOKENS, EOS_ID, PAD_ID);
    return buf;
}

bool Inkling2Tokenizer::is_valid_reasoning_effort(const std::string& effort) const {
    ChatTemplateOptions opts;
    opts.reasoning_effort = effort;
    std::string dummy;
    return resolve_effort_string(opts, dummy);
}

int32_t Inkling2Tokenizer::lookup_piece(std::string_view sv) const {
    if (sv.empty() || hash_table_.empty()) return -1;
    const uint64_t h = fnv1a_64(sv.data(), sv.size());
    uint32_t slot = (uint32_t)h & hash_mask_;
    while (true) {
        const HashSlot& s = hash_table_[slot];
        if (s.id < 0) return -1;
        if (s.hash == h && s.len == sv.size() &&
            std::memcmp(vocab_arena_.data() + s.offset, sv.data(), sv.size()) == 0) {
            return s.id;
        }
        slot = (slot + 1u) & hash_mask_;
    }
}

void Inkling2Tokenizer::bpe_merge_piece(std::string_view piece, std::vector<int32_t>& out) const {
    const size_t n = piece.size();
    if (n == 0u) return;
    int32_t direct = lookup_piece(piece);
    if (direct >= 0) {
        out.push_back(direct);
        return;
    }
    if (n == 1u) return;

    /* Standard Tiktoken byte-pair merge loop */
    struct Part { uint32_t start; uint32_t rank; };
    std::vector<Part> parts;
    parts.reserve(n + 1u);
    for (size_t i = 0u; i < n; ++i) {
        parts.push_back(Part{(uint32_t)i, RANK_INF});
    }
    parts.push_back(Part{(uint32_t)n, RANK_INF});

    auto get_rank = [&](size_t idx) -> uint32_t {
        if (idx + 2u >= parts.size()) return RANK_INF;
        std::string_view sv(piece.data() + parts[idx].start,
                            parts[idx + 2u].start - parts[idx].start);
        int32_t id = lookup_piece(sv);
        return id >= 0 ? (uint32_t)id : RANK_INF;
    };

    for (size_t i = 0u; i + 2u < parts.size(); ++i) {
        parts[i].rank = get_rank(i);
    }

    while (parts.size() > 2u) {
        uint32_t best_rank = RANK_INF;
        size_t best_idx = 0u;
        for (size_t i = 0u; i + 2u < parts.size(); ++i) {
            if (parts[i].rank < best_rank) {
                best_rank = parts[i].rank;
                best_idx = i;
            }
        }
        if (best_rank == RANK_INF) break;
        parts.erase(parts.begin() + (ptrdiff_t)(best_idx + 1u));
        parts[best_idx].rank = get_rank(best_idx);
        if (best_idx > 0u) {
            parts[best_idx - 1u].rank = get_rank(best_idx - 1u);
        }
    }

    for (size_t i = 0u; i + 1u < parts.size(); ++i) {
        std::string_view sv(piece.data() + parts[i].start,
                            parts[i + 1u].start - parts[i].start);
        int32_t id = lookup_piece(sv);
        if (id >= 0) out.push_back(id);
    }
}

bool Inkling2Tokenizer::encode_ordinary_bounded(std::string_view text, size_t max_tokens,
                                                std::vector<int32_t>& out) const {
    const char* s = text.data();
    const size_t n = text.size();
    size_t pos = 0u;
    while (pos < n) {
        size_t next = next_pretoken(s, n, pos);
        if (next <= pos) next = pos + 1u;
        bpe_merge_piece(std::string_view(s + pos, next - pos), out);
        if (max_tokens > 0u && out.size() > max_tokens) return false;
        pos = next;
    }
    return true;
}

bool Inkling2Tokenizer::encode_bounded(std::string_view text, bool allow_special, size_t max_tokens,
                                       std::vector<int32_t>& out) const {
    if (!loaded_) return false;
    if (!allow_special) {
        return encode_ordinary_bounded(text, max_tokens, out);
    }
    const char* s = text.data();
    const size_t n = text.size();
    size_t seg_start = 0u;
    size_t i = 0u;
    while (i < n) {
        const auto& bucket = specials_by_first_[(uint8_t)s[i]];
        int32_t matched_id = -1;
        size_t matched_len = 0u;
        for (const auto& se : bucket) {
            if (i + se.text.size() <= n && std::memcmp(s + i, se.text.data(), se.text.size()) == 0) {
                matched_id = se.id;
                matched_len = se.text.size();
                break;
            }
        }
        if (matched_id >= 0) {
            if (i > seg_start) {
                if (!encode_ordinary_bounded(std::string_view(s + seg_start, i - seg_start), max_tokens, out)) {
                    return false;
                }
            }
            out.push_back(matched_id);
            if (max_tokens > 0u && out.size() > max_tokens) return false;
            i += matched_len;
            seg_start = i;
        } else {
            ++i;
        }
    }
    if (seg_start < n) {
        if (!encode_ordinary_bounded(std::string_view(s + seg_start, n - seg_start), max_tokens, out)) {
            return false;
        }
    }
    return true;
}

std::vector<int32_t> Inkling2Tokenizer::encode(std::string_view text, bool allow_special) const {
    std::vector<int32_t> out;
    out.reserve(text.size() / 3u + 8u);
    encode_bounded(text, allow_special, 0u, out);
    return out;
}

std::string Inkling2Tokenizer::decode_token_bytes(int32_t token_id) const {
    if (token_id < 0 || (size_t)token_id >= decoder_.size()) return {};
    return decoder_[(size_t)token_id];
}

std::string Inkling2Tokenizer::decode(const std::vector<int32_t>& token_ids, bool skip_special) const {
    std::string out;
    for (int32_t id : token_ids) {
        if (skip_special && is_special_token(id)) continue;
        if (id >= 0 && (size_t)id < decoder_.size()) {
            out += decoder_[(size_t)id];
        }
    }
    return out;
}

bool Inkling2Tokenizer::is_special_token(int32_t token_id) const {
    return token_id >= NUM_BASE_TOKENS && token_id < UNPADDED_VOCAB;
}

RenderedChat Inkling2Tokenizer::apply_chat_template(const std::vector<ChatMessage>& messages,
                                                    const ChatTemplateOptions& opts,
                                                    size_t max_tokens) const {
    RenderedChat rc;
    if (!loaded_) return rc;

    auto append_proto = [&](std::string_view s, bool include_in_vis = true) -> bool {
        rc.rendered_bytes.push_back('P');
        rc.rendered_bytes.append(s.data(), s.size());
        rc.rendered_bytes.push_back('\0');
        if (include_in_vis) {
            rc.visible_bytes.push_back('P');
            rc.visible_bytes.append(s.data(), s.size());
            rc.visible_bytes.push_back('\0');
        }
        if (!encode_bounded(s, /*allow_special=*/true, max_tokens, rc.token_ids)) {
            rc.truncated_by_limit = true;
            return false;
        }
        rc.rendered_boundaries.push_back({(uint32_t)rc.rendered_bytes.size(), (uint32_t)rc.token_ids.size()});
        if (include_in_vis) {
            rc.visible_boundaries.push_back({(uint32_t)rc.visible_bytes.size(), (uint32_t)rc.token_ids.size()});
        }
        return true;
    };

    auto append_data = [&](std::string_view s, bool include_in_vis = true) -> bool {
        rc.rendered_bytes.push_back('D');
        rc.rendered_bytes.append(s.data(), s.size());
        rc.rendered_bytes.push_back('\0');
        if (include_in_vis) {
            rc.visible_bytes.push_back('D');
            rc.visible_bytes.append(s.data(), s.size());
            rc.visible_bytes.push_back('\0');
        }
        if (!encode_bounded(s, /*allow_special=*/false, max_tokens, rc.token_ids)) {
            rc.truncated_by_limit = true;
            return false;
        }
        rc.rendered_boundaries.push_back({(uint32_t)rc.rendered_bytes.size(), (uint32_t)rc.token_ids.size()});
        if (include_in_vis) {
            rc.visible_boundaries.push_back({(uint32_t)rc.visible_bytes.size(), (uint32_t)rc.token_ids.size()});
        }
        return true;
    };

    auto emit_thinking_effort = [&]() -> bool {
        std::string num = "0.9";
        resolve_effort_string(opts, num);
        std::string s = "<|message_system|><|content_text|>Thinking effort level: " + num + "<|end_message|>";
        return append_proto(s);
    };

    /* 1. Tool declarations */
    if (!opts.tools_json.empty()) {
        std::string arr = "[";
        for (size_t i = 0u; i < opts.tools_json.size(); ++i) {
            if (i > 0u) arr.push_back(',');
            JsonValue parsed;
            std::string err;
            if (JsonParser::parse(opts.tools_json[i], parsed, &err) && parsed.is_object()) {
                const JsonValue* fn = parsed.get("function");
                const JsonValue& fobj = (fn && fn->is_object()) ? *fn : parsed;
                JsonValue spec;
                spec.type = JsonValue::OBJECT;
                auto make_str = [](const std::string& s) {
                    JsonValue v; v.type = JsonValue::STRING; v.sval = s; return v;
                };
                auto make_obj = []() {
                    JsonValue v; v.type = JsonValue::OBJECT; return v;
                };
                const JsonValue* desc = fobj.get("description");
                spec.obj["description"] = (desc && desc->type == JsonValue::STRING) ? *desc : make_str("");
                const JsonValue* nm = fobj.get("name");
                spec.obj["name"] = (nm && nm->type == JsonValue::STRING) ? *nm : make_str("");
                const JsonValue* params = fobj.get("parameters");
                spec.obj["parameters"] = (params && params->is_object()) ? *params : make_obj();
                const JsonValue* tp = parsed.get("type");
                spec.obj["type"] = (tp && tp->type == JsonValue::STRING) ? *tp : make_str("function");
                dump_canonical_json(spec, arr);
            } else {
                arr += opts.tools_json[i];
            }
        }
        arr.push_back(']');
        if (!append_proto("<|message_system|>tool_declare<|content_xml|>")) return rc;
        if (!append_data(arr)) return rc;
        if (!append_proto("<|end_message|>")) return rc;
    }

    bool effort_emitted = false;
    for (size_t mi = 0u; mi < messages.size(); ++mi) {
        const ChatMessage& m = messages[mi];
        std::string role = (m.role == "developer") ? "system" : m.role;
        if (!effort_emitted && role != "system") {
            if (!emit_thinking_effort()) return rc;
            effort_emitted = true;
        }

        rc.turn_token_offsets.push_back((uint32_t)rc.token_ids.size());
        rc.turn_byte_offsets.push_back((uint32_t)rc.rendered_bytes.size());
        rc.turn_vis_offsets.push_back((uint32_t)rc.visible_bytes.size());

        std::string rtok = "<|message_user|>";
        if (role == "assistant") rtok = "<|message_model|>";
        else if (role == "system") rtok = "<|message_system|>";
        else if (role == "tool") rtok = "<|message_tool|>";

        std::string tool_name_suffix;
        if (role == "tool" && !m.tool_call_id.empty()) {
            for (const auto& prev : messages) {
                if (prev.role == "assistant") {
                    for (const auto& tc : prev.tool_calls) {
                        if (tc.id == m.tool_call_id && !tc.name.empty()) {
                            tool_name_suffix = tc.name;
                        }
                    }
                }
            }
        }

        if (role == "assistant" && m.has_reasoning && !m.reasoning_content.empty()) {
            if (!append_proto(rtok + "<|content_thinking|>", false)) return rc;
            if (!append_data(m.reasoning_content, false)) return rc;
            if (!append_proto("<|end_message|>", false)) return rc;
        }

        if (!m.parts.empty()) {
            for (const auto& part : m.parts) {
                if (part.kind == ChatContentPart::Kind::TEXT) {
                    if (!append_proto(rtok)) return rc;
                    if (!tool_name_suffix.empty()) {
                        if (!append_data(tool_name_suffix)) return rc;
                    }
                    if (!append_proto("<|content_text|>")) return rc;
                    if (!part.text.empty()) {
                        if (!append_data(part.text)) return rc;
                    }
                    if (!append_proto("<|end_message|>")) return rc;
                } else if (part.kind == ChatContentPart::Kind::IMAGE) {
                    const size_t img_toks = (size_t)part.image.meta.tok_len;
                    /* Pre-check budget before emitting role header + <|content_image|> + N_vis + <|end_message|> */
                    if (max_tokens > 0u && rc.token_ids.size() + img_toks + 3u > max_tokens) {
                        rc.truncated_by_limit = true;
                        return rc;
                    }
                    if (!append_proto(rtok)) return rc;
                    if (!tool_name_suffix.empty()) {
                        if (!append_data(tool_name_suffix)) return rc;
                    }
                    if (!append_proto("<|content_image|>")) return rc;
                    if (max_tokens > 0u && rc.token_ids.size() + img_toks + 1u > max_tokens) {
                        rc.truncated_by_limit = true;
                        return rc;
                    }
                    ImageSpanPayload span = part.image;
                    span.meta.tok_offset = (uint32_t)rc.token_ids.size();
                    if (span.meta.tok_len > 0u) {
                        rc.token_ids.insert(rc.token_ids.end(), span.meta.tok_len, IMAGE_PLACEHOLDER_ID);
                    }
                    char mbuf[96];
                    const int mn = std::snprintf(
                        mbuf, sizeof(mbuf), "I%u:%016llx:%ux%ux%u",
                        span.meta.tok_len,
                        (unsigned long long)span.meta.content_hash,
                        span.meta.grid_t,
                        span.meta.grid_h,
                        span.meta.grid_w);
                    if (mn > 0) {
                        rc.rendered_bytes.append(mbuf, (size_t)mn);
                        rc.rendered_bytes.push_back('\0');
                        rc.visible_bytes.append(mbuf, (size_t)mn);
                        rc.visible_bytes.push_back('\0');
                        rc.rendered_boundaries.push_back({(uint32_t)rc.rendered_bytes.size(), (uint32_t)rc.token_ids.size()});
                        rc.visible_boundaries.push_back({(uint32_t)rc.visible_bytes.size(), (uint32_t)rc.token_ids.size()});
                    }
                    rc.images.push_back(std::move(span));
                    if (!append_proto("<|end_message|>")) return rc;
                }
            }
        } else {
            const bool has_text = !m.content.empty() || !(role == "assistant" && (!m.tool_calls.empty() || m.has_reasoning));
            if (has_text) {
                if (!append_proto(rtok)) return rc;
                if (!tool_name_suffix.empty()) {
                    if (!append_data(tool_name_suffix)) return rc;
                }
                if (!append_proto("<|content_text|>")) return rc;
                if (!m.content.empty()) {
                    if (!append_data(m.content)) return rc;
                }
                if (!append_proto("<|end_message|>")) return rc;
            }
        }

        if (role == "assistant" && !m.tool_calls.empty()) {
            for (const auto& tc : m.tool_calls) {
                if (!append_proto("<|message_model|>")) return rc;
                if (!append_data(tc.name)) return rc;
                if (!append_proto("<|content_invoke_tool_json|>")) return rc;
                std::string body;
                if (!tc.raw_xml_override.empty()) {
                    body = tc.raw_xml_override;
                } else {
                    body = "{\"name\":" + json_escape(tc.name) + ",\"args\":{";
                    std::map<std::string, std::string> sorted_args;
                    for (const auto& kv : tc.arguments) sorted_args[kv.first] = kv.second;
                    bool first = true;
                    for (const auto& kv : sorted_args) {
                        if (!first) body.push_back(',');
                        first = false;
                        body += json_escape(kv.first) + ":" + kv.second;
                    }
                    body += "}}";
                }
                if (!append_data(body)) return rc;
                if (!append_proto("<|end_message|>")) return rc;
            }
        }

        if (role == "assistant") {
            if (!append_proto("<|content_model_end_sampling|>")) return rc;
        }
    }

    if (!effort_emitted) {
        if (!emit_thinking_effort()) return rc;
    }

    rc.visible_prefix_before_gen = rc.visible_bytes;
    rc.thinking_prefilled_open = false;
    return rc;
}

void Inkling2Tokenizer::annotate_jinja_render(RenderedChat& rendered) const {
    rendered.thinking_prefilled_open = false;
    rendered.turn_token_offsets.clear();
    for (size_t i = 0u; i < rendered.token_ids.size(); ++i) {
        int32_t id = rendered.token_ids[i];
        if (id == MSG_USER_ID || id == MSG_MODEL_ID || id == MSG_SYSTEM_ID || id == MSG_TOOL_ID) {
            rendered.turn_token_offsets.push_back((uint32_t)i);
        }
    }
}

std::string Inkling2Tokenizer::build_completed_turn_visible_key(const std::string& visible_prefix_before_gen,
                                                                const std::vector<int32_t>& generated_tokens,
                                                                bool /*thinking_prefilled_open*/) const {
    /* Strip <|message_model|><|content_thinking|>...<|end_message|> blocks for multi-turn cache hits */
    std::string key = visible_prefix_before_gen;
    bool in_think = false;
    std::string pending_data;
    auto flush_data = [&]() {
        if (!pending_data.empty()) {
            key.push_back('D');
            key += pending_data;
            key.push_back('\0');
            pending_data.clear();
        }
    };
    for (size_t i = 0u; i < generated_tokens.size(); ++i) {
        int32_t id = generated_tokens[i];
        if (id == EOS_ID) break;
        if (id == MSG_MODEL_ID && i + 1u < generated_tokens.size() && generated_tokens[i + 1u] == CONTENT_THINK_ID) {
            flush_data();
            in_think = true;
            ++i;
            continue;
        }
        if (in_think) {
            if (id == END_MESSAGE_ID) in_think = false;
            continue;
        }
        if (is_special_token(id)) {
            flush_data();
            key.push_back('P');
            key += decode_token_bytes(id);
            key.push_back('\0');
        } else {
            pending_data += decode_token_bytes(id);
        }
    }
    flush_data();
    key.push_back('P');
    key += "<|content_model_end_sampling|>";
    key.push_back('\0');
    return key;
}

std::unique_ptr<SparklesStreamDecoder> Inkling2Tokenizer::create_stream_decoder(
    const StreamDecoderOptions& opts) const {
    return std::make_unique<Inkling2StreamDecoder>(this, opts);
}

} /* namespace sparkles */
