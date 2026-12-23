/*
 * Pure C++17 Tekken n4-v6 (262,144 vocab) BPE Tokenizer, Mistral v15 Chat
 * Template Renderer, and Streaming Reasoning / Tool-Call Decoder.
 *
 * Uses a linear O(N) streaming JSON scanner (no 128K node limit) so full
 * 262,144-entry tekken.json and tokenizer.json files load in ~100 ms.
 */

#include "m5_tokenizer.h"
#include "m5_unicode_tables.h"
#include "sparkles_json.h"

#include <sys/stat.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <climits>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <mutex>
#include <sstream>
#include <thread>

namespace sparkles {
namespace {

bool is_reg_file(const std::string& p) {
    struct stat st{};
    return ::stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode);
}

bool slurp_file(const std::string& p, std::string& out) {
    std::ifstream f(p, std::ios::in | std::ios::binary);
    if (!f) return false;
    f.seekg(0, std::ios::end);
    const std::streamoff sz = f.tellg();
    if (sz < 0) return false;
    f.seekg(0, std::ios::beg);
    out.resize((size_t)sz);
    if (sz > 0) f.read(&out[0], sz);
    return f.good() || f.eof();
}

/* Minimal RFC 4648 base64 decoder for Tekken token_bytes */
bool base64_decode(std::string_view in, std::string& out) {
    static const int8_t kDec[256] = {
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
    out.reserve((in.size() * 3u) / 4u + 1u);
    uint32_t buf = 0u;
    int bits = 0;
    for (unsigned char c : in) {
        if (c == ' ' || c == '\r' || c == '\n' || c == '\t') continue;
        const int8_t v = kDec[c];
        if (v == -2) break;
        if (v < 0) return false;
        buf = (buf << 6) | (uint32_t)v;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back((char)((buf >> bits) & 0xFFu));
        }
    }
    return true;
}

/* Linear streaming JSON cursor (handles > 1M tokens without building a full DOM). */
struct JsonCursor {
    std::string_view s;
    size_t           p = 0u;

    void ws() {
        while (p < s.size()) {
            const char c = s[p];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') ++p;
            else break;
        }
    }

    bool consume(char c) {
        ws();
        if (p < s.size() && s[p] == c) { ++p; return true; }
        return false;
    }

    bool parse_string(std::string& out) {
        ws();
        if (p >= s.size() || s[p] != '"') return false;
        ++p;
        out.clear();
        while (p < s.size()) {
            const char c = s[p++];
            if (c == '"') return true;
            if (c == '\\') {
                if (p >= s.size()) return false;
                const char e = s[p++];
                switch (e) {
                    case '"':  out.push_back('"');  break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/');  break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'u': {
                        if (p + 4u > s.size()) return false;
                        uint32_t cp = 0u;
                        for (int i = 0; i < 4; ++i) {
                            const char h = s[p++];
                            cp <<= 4;
                            if (h >= '0' && h <= '9') cp |= (uint32_t)(h - '0');
                            else if (h >= 'a' && h <= 'f') cp |= (uint32_t)(h - 'a' + 10);
                            else if (h >= 'A' && h <= 'F') cp |= (uint32_t)(h - 'A' + 10);
                            else return false;
                        }
                        /* Surrogate pair handling */
                        if (cp >= 0xD800u && cp <= 0xDBFFu && p + 6u <= s.size() &&
                            s[p] == '\\' && s[p + 1u] == 'u') {
                            uint32_t lo = 0u;
                            bool ok = true;
                            for (int i = 0; i < 4; ++i) {
                                const char h = s[p + 2u + (size_t)i];
                                lo <<= 4;
                                if (h >= '0' && h <= '9') lo |= (uint32_t)(h - '0');
                                else if (h >= 'a' && h <= 'f') lo |= (uint32_t)(h - 'a' + 10);
                                else if (h >= 'A' && h <= 'F') lo |= (uint32_t)(h - 'A' + 10);
                                else ok = false;
                            }
                            if (ok && lo >= 0xDC00u && lo <= 0xDFFFu) {
                                p += 6u;
                                cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                            }
                        }
                        if (cp < 0x80u) {
                            out.push_back((char)cp);
                        } else if (cp < 0x800u) {
                            out.push_back((char)(0xC0u | (cp >> 6)));
                            out.push_back((char)(0x80u | (cp & 0x3Fu)));
                        } else if (cp < 0x10000u) {
                            out.push_back((char)(0xE0u | (cp >> 12)));
                            out.push_back((char)(0x80u | ((cp >> 6) & 0x3Fu)));
                            out.push_back((char)(0x80u | (cp & 0x3Fu)));
                        } else {
                            out.push_back((char)(0xF0u | (cp >> 18)));
                            out.push_back((char)(0x80u | ((cp >> 12) & 0x3Fu)));
                            out.push_back((char)(0x80u | ((cp >> 6) & 0x3Fu)));
                            out.push_back((char)(0x80u | (cp & 0x3Fu)));
                        }
                        break;
                    }
                    default: out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    bool parse_int(int64_t& out) {
        ws();
        if (p >= s.size()) return false;
        bool neg = false;
        if (s[p] == '-') { neg = true; ++p; }
        if (p >= s.size() || s[p] < '0' || s[p] > '9') return false;
        uint64_t v = 0ull;
        while (p < s.size() && s[p] >= '0' && s[p] <= '9') {
            v = v * 10ull + (uint64_t)(s[p++] - '0');
        }
        out = neg ? -(int64_t)v : (int64_t)v;
        return true;
    }

    bool parse_bool(bool& out) {
        ws();
        if (p + 4u <= s.size() && s.substr(p, 4u) == "true") {
            p += 4u;
            out = true;
            return true;
        }
        if (p + 5u <= s.size() && s.substr(p, 5u) == "false") {
            p += 5u;
            out = false;
            return true;
        }
        return false;
    }

    bool consume_null() {
        ws();
        if (p + 4u <= s.size() && s.substr(p, 4u) == "null") {
            p += 4u;
            return true;
        }
        return false;
    }

    bool skip_value() {
        ws();
        if (p >= s.size()) return false;
        const char c = s[p];
        if (c == '"') {
            std::string dummy;
            return parse_string(dummy);
        }
        if (c == '{' || c == '[') {
            const char close = (c == '{') ? '}' : ']';
            int depth = 0;
            bool in_str = false;
            while (p < s.size()) {
                const char ch = s[p++];
                if (in_str) {
                    if (ch == '\\' && p < s.size()) { ++p; continue; }
                    if (ch == '"') in_str = false;
                } else {
                    if (ch == '"') in_str = true;
                    else if (ch == '{' || ch == '[') ++depth;
                    else if (ch == '}' || ch == ']') {
                        --depth;
                        if (depth == 0) return ch == close;
                    }
                }
            }
            return false;
        }
        while (p < s.size()) {
            const char ch = s[p];
            if (ch == ',' || ch == '}' || ch == ']' || ch == ' ' || ch == '\t' || ch == '\r' || ch == '\n') break;
            ++p;
        }
        return true;
    }
};

/* GPT-2 / HF ByteLevel unicode -> raw byte decoder (for tokenizer.json fallback). */
std::string decode_gpt2_bytelevel(std::string_view token) {
    static bool init = false;
    static int  cp_to_byte[512];
    if (!init) {
        for (int i = 0; i < 512; ++i) cp_to_byte[i] = -1;
        bool direct[256]{};
        for (int b = '!'; b <= '~'; ++b) direct[b] = true;
        for (int b = 0xA1; b <= 0xAC; ++b) direct[b] = true;
        for (int b = 0xAE; b <= 0xFF; ++b) direct[b] = true;
        int extra = 0;
        for (int b = 0; b < 256; ++b) {
            if (direct[b]) cp_to_byte[b] = b;
            else           cp_to_byte[256 + extra++] = b;
        }
        init = true;
    }
    std::string out;
    out.reserve(token.size());
    size_t i = 0u;
    while (i < token.size()) {
        const uint8_t b0 = (uint8_t)token[i];
        uint32_t cp = 0u;
        size_t len = 1u;
        if (b0 < 0x80u) {
            cp = b0;
        } else if ((b0 & 0xE0u) == 0xC0u && i + 1u < token.size()) {
            cp = ((uint32_t)(b0 & 0x1Fu) << 6) | ((uint32_t)token[i + 1u] & 0x3Fu);
            len = 2u;
        } else {
            out.push_back((char)b0);
            ++i;
            continue;
        }
        if (cp < 512u && cp_to_byte[cp] >= 0) {
            out.push_back((char)cp_to_byte[cp]);
        } else {
            out.append(token.data() + i, len);
        }
        i += len;
    }
    return out;
}

/* Frame a canonical P/D key segment for anti-injection prefix caching. */
void append_framed_segment(std::string& dst, char tag, std::string_view payload) {
    dst.push_back(tag);
    dst += std::to_string(payload.size());
    dst.push_back(':');
    dst.append(payload.data(), payload.size());
    dst.push_back(';');
}

/* Format a raw cached/override [ARGS] payload for Mistral V15 tool-call replay.
 * - If raw_override is already valid RFC 8259 JSON (e.g. from ToolReplayCache), preserve it
 *   verbatim to keep exact token-level KV prefix-cache alignment.
 * - If raw_override is malformed / truncated / non-JSON (or contains unescaped control chars),
 *   safely quote it as an RFC 8259 JSON string with ensure_ascii=False. */
std::string format_m5_tool_args_override_json(std::string_view raw_override) {
    JsonValue parsed;
    if (JsonParser::parse(raw_override, parsed)) {
        return std::string(raw_override);
    }
    return json_escape(raw_override);
}

/* Format one [AVAILABLE_TOOLS] entry: preserve valid JSON specs untouched, and safely quote
 * malformed non-JSON entries so the surrounding JSON array stays syntactically valid. */
std::string format_m5_tool_spec_json(std::string_view raw_spec) {
    JsonValue parsed;
    if (JsonParser::parse(raw_spec, parsed)) {
        return std::string(raw_spec);
    }
    return json_escape(raw_spec);
}

/* ============================================================================
 * Exact Tekken n4-v6 (_NEMOTRON4_PATTERN / _LOBSTENIZER_V4_REGEX) Pre-Tokenizer
 *
 * Official M5 Tekken n4-v6 pattern:
 *   1) [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+
 *   2) [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*
 *   3) \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}   (right-grouped 3-digit runs)
 *   4)  ?[^\s\p{L}\p{N}]+[\r\n/]*
 *   5) \s*[\r\n]+
 *   6) \s+(?!\S)
 *   7) \s+
 *
 * When a loaded tekken.json specifies a classic Tekken/o200k pattern instead
 * (contraction suffix `(?i:'s|...)` or left-grouped `\p{N}{1,3}` without the
 * right-grouping lookahead), the flags automatically adapt branches 1-3.
 * ============================================================================ */

inline size_t decode_utf8_cp(const char* s, size_t n, size_t pos, uint32_t& cp) {
    const uint8_t b0 = (uint8_t)s[pos];
    if (b0 < 0x80u) { cp = b0; return 1u; }
    if ((b0 & 0xE0u) == 0xC0u && pos + 1u < n) {
        const uint8_t b1 = (uint8_t)s[pos + 1u];
        if ((b1 & 0xC0u) == 0x80u) {
            const uint32_t c = ((uint32_t)(b0 & 0x1Fu) << 6) | (uint32_t)(b1 & 0x3Fu);
            if (c >= 0x80u) { cp = c; return 2u; }
        }
    } else if ((b0 & 0xF0u) == 0xE0u && pos + 2u < n) {
        const uint8_t b1 = (uint8_t)s[pos + 1u];
        const uint8_t b2 = (uint8_t)s[pos + 2u];
        if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u) {
            const uint32_t c = ((uint32_t)(b0 & 0x0Fu) << 12) | ((uint32_t)(b1 & 0x3Fu) << 6)
                             | (uint32_t)(b2 & 0x3Fu);
            if (c >= 0x800u && !(c >= 0xD800u && c <= 0xDFFFu)) { cp = c; return 3u; }
        }
    } else if ((b0 & 0xF8u) == 0xF0u && pos + 3u < n) {
        const uint8_t b1 = (uint8_t)s[pos + 1u];
        const uint8_t b2 = (uint8_t)s[pos + 2u];
        const uint8_t b3 = (uint8_t)s[pos + 3u];
        if ((b1 & 0xC0u) == 0x80u && (b2 & 0xC0u) == 0x80u && (b3 & 0xC0u) == 0x80u) {
            const uint32_t c = ((uint32_t)(b0 & 0x07u) << 18) | ((uint32_t)(b1 & 0x3Fu) << 12)
                             | ((uint32_t)(b2 & 0x3Fu) << 6)  | (uint32_t)(b3 & 0x3Fu);
            if (c >= 0x10000u && c <= 0x10FFFFu) { cp = c; return 4u; }
        }
    }
    cp = 0xFFFDu;
    return 1u;
}

inline char ascii_lower_ch(char c) {
    return (c >= 'A' && c <= 'Z') ? (char)(c + ('a' - 'A')) : c;
}

inline size_t match_optional_contraction(const char* s, size_t n, size_t pos, bool enabled) {
    if (!enabled || pos + 1u >= n || s[pos] != '\'') return pos;
    const char c1 = ascii_lower_ch(s[pos + 1u]);
    if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return pos + 2u;
    if (pos + 2u < n) {
        const char c2 = ascii_lower_ch(s[pos + 2u]);
        if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
            return pos + 3u;
        }
    }
    return pos;
}

size_t match_ulmom_star_llmom_plus(const char* s, size_t n, size_t start, bool allow_contractions) {
    using namespace m5_unicode;
    size_t p = start;
    size_t last_llmom_end = 0u;
    while (p < n) {
        uint32_t cp = 0u;
        const size_t l = decode_utf8_cp(s, n, p, cp);
        if (!is_ULMOM(cp)) break;
        if (is_LLMOM(cp)) last_llmom_end = p + l;
        p += l;
    }
    const size_t llmom_start = p;
    while (p < n) {
        uint32_t cp = 0u;
        const size_t l = decode_utf8_cp(s, n, p, cp);
        if (!is_LLMOM(cp)) break;
        p += l;
    }
    if (p > llmom_start) return match_optional_contraction(s, n, p, allow_contractions);
    if (last_llmom_end > start) return match_optional_contraction(s, n, last_llmom_end, allow_contractions);
    return 0u;
}

size_t match_ulmom_plus_llmom_star(const char* s, size_t n, size_t start, bool allow_contractions) {
    using namespace m5_unicode;
    size_t p = start;
    while (p < n) {
        uint32_t cp = 0u;
        const size_t l = decode_utf8_cp(s, n, p, cp);
        if (!is_ULMOM(cp)) break;
        p += l;
    }
    if (p == start) return 0u;
    while (p < n) {
        uint32_t cp = 0u;
        const size_t l = decode_utf8_cp(s, n, p, cp);
        if (!is_LLMOM(cp)) break;
        p += l;
    }
    return match_optional_contraction(s, n, p, allow_contractions);
}

size_t next_pretoken(const char* s, size_t n, size_t pos,
                     bool right_group_digits, bool allow_contractions) {
    using namespace m5_unicode;
    if (pos >= n) return n;

    uint32_t cp0 = 0u;
    const size_t len0 = decode_utf8_cp(s, n, pos, cp0);
    const bool l0 = is_L(cp0);
    const bool n0 = !l0 && is_N(cp0);
    const bool opt_prefix_ok = (cp0 != '\r' && cp0 != '\n' && !l0 && !n0);

    /* Branch 1: [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+ */
    if (opt_prefix_ok && pos + len0 < n) {
        const size_t e = match_ulmom_star_llmom_plus(s, n, pos + len0, allow_contractions);
        if (e > 0u) return e;
    }
    {
        const size_t e = match_ulmom_star_llmom_plus(s, n, pos, allow_contractions);
        if (e > 0u) return e;
    }

    /* Branch 2: [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]* */
    if (opt_prefix_ok && pos + len0 < n) {
        const size_t e = match_ulmom_plus_llmom_star(s, n, pos + len0, allow_contractions);
        if (e > 0u) return e;
    }
    {
        const size_t e = match_ulmom_plus_llmom_star(s, n, pos, allow_contractions);
        if (e > 0u) return e;
    }

    /* Branch 3:
     *   n4-v6 right-grouped: \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}
     *   classic left-grouped: \p{N}{1,3}
     */
    if (n0) {
        if (!right_group_digits) {
            size_t p = pos + len0;
            int cnt = 1;
            while (p < n && cnt < 3) {
                uint32_t cp = 0u;
                const size_t l = decode_utf8_cp(s, n, p, cp);
                if (!is_N(cp)) break;
                p += l;
                ++cnt;
            }
            return p;
        }
        /* Count full consecutive \p{N} run D and record ends of first 1, 2, 3 codepoints. */
        size_t ends[3] = {pos + len0, pos + len0, pos + len0};
        size_t p = pos + len0;
        size_t d = 1u;
        while (p < n) {
            uint32_t cp = 0u;
            const size_t l = decode_utf8_cp(s, n, p, cp);
            if (!is_N(cp)) break;
            p += l;
            if (d < 3u) ends[d] = p;
            ++d;
        }
        const size_t take = ((d - 1u) % 3u) + 1u;
        return ends[take - 1u];
    }

    /* Branch 4:  ?[^\s\p{L}\p{N}]+[\r\n/]* */
    auto is_b4_char = [](uint32_t cp) { return !is_WS(cp) && !is_L(cp) && !is_N(cp); };
    if (is_b4_char(cp0)) {
        size_t p = pos + len0;
        while (p < n) {
            uint32_t cp = 0u;
            const size_t l = decode_utf8_cp(s, n, p, cp);
            if (!is_b4_char(cp)) break;
            p += l;
        }
        while (p < n && (s[p] == '\r' || s[p] == '\n' || s[p] == '/')) ++p;
        return p;
    }
    if (cp0 == ' ' && pos + 1u < n) {
        uint32_t cp1 = 0u;
        const size_t len1 = decode_utf8_cp(s, n, pos + 1u, cp1);
        if (is_b4_char(cp1)) {
            size_t p = pos + 1u + len1;
            while (p < n) {
                uint32_t cp = 0u;
                const size_t l = decode_utf8_cp(s, n, p, cp);
                if (!is_b4_char(cp)) break;
                p += l;
            }
            while (p < n && (s[p] == '\r' || s[p] == '\n' || s[p] == '/')) ++p;
            return p;
        }
    }

    /* Branches 5, 6, 7: \s*[\r\n]+ | \s+(?!\S) | \s+ */
    if (is_WS(cp0)) {
        size_t ws_end = pos + len0;
        size_t last_nl_end = (cp0 == '\r' || cp0 == '\n') ? ws_end : 0u;
        size_t prev_ws_start = pos;
        while (ws_end < n) {
            uint32_t cp = 0u;
            const size_t l = decode_utf8_cp(s, n, ws_end, cp);
            if (!is_WS(cp)) break;
            prev_ws_start = ws_end;
            ws_end += l;
            if (cp == '\r' || cp == '\n') last_nl_end = ws_end;
        }
        if (last_nl_end > pos) return last_nl_end;
        if (ws_end == n) return ws_end;
        if (prev_ws_start > pos) return prev_ws_start;
        return ws_end;
    }

    return pos + len0;
}

void detect_pattern_flags(const std::string& pat, bool& right_group_digits, bool& allow_contractions) {
    if (pat.empty()) {
        /* Default: official M5 Tekken n4-v6 (_NEMOTRON4_PATTERN) */
        right_group_digits = true;
        allow_contractions = false;
        return;
    }
    right_group_digits = (pat.find("(?=(?:\\p{N}{3})") != std::string::npos) ||
                         (pat.find("(?=(?:\\\\p{N}{3})") != std::string::npos);
    allow_contractions = (pat.find("(?i:'s") != std::string::npos) ||
                         (pat.find("'s|'t") != std::string::npos);
}

/* ============================================================================
 * M5 Streaming UTF-8 / [THINK] / [TOOL_CALLS] Decoder
 * ============================================================================ */

/* Lightweight incremental JSON string/escape/brace-depth tracker for guarding
 * literal control tokens ([THINK], [/THINK], [TOOL_CALLS], [ARGS], etc.) inside
 * open JSON string arguments without O(N^2) rescanning. */
struct M5JsonScanState {
    bool    in_string   = false;
    bool    esc         = false;
    int32_t brace_depth = 0;

    void reset() {
        in_string   = false;
        esc         = false;
        brace_depth = 0;
    }

    void feed(std::string_view bytes) {
        for (char c : bytes) {
            if (in_string) {
                if (esc) {
                    esc = false;
                } else if (c == '\\') {
                    esc = true;
                } else if (c == '"') {
                    in_string = false;
                }
            } else {
                if (c == '"') {
                    in_string = true;
                } else if (c == '{') {
                    ++brace_depth;
                } else if (c == '}' && brace_depth > 0) {
                    --brace_depth;
                }
            }
        }
    }

    bool inside_object_string() const {
        return in_string && brace_depth > 0;
    }
};

class M5StreamDecoder final : public SparklesStreamDecoder {
public:
    M5StreamDecoder(const M5Tokenizer* tok, const StreamDecoderOptions& opts)
        : tok_(tok), opts_(opts), in_think_(opts.start_in_think) {}

    StreamDelta push_token(int32_t token_id) override {
        StreamDelta d{};
        if (hit_stop_) {
            d.hit_stop = true;
            return d;
        }

        /* While inside an unclosed JSON string within an open JSON object argument,
         * treat non-EOS structural/control tokens (e.g. literal [THINK], [/THINK],
         * [TOOL_CALLS], [ARGS], [CALL_ID] inside code/test payloads — note Tekken v15
         * may mark [THINK]/[/THINK] with is_control=false) as literal JSON string text
         * instead of prematurely finalizing or splitting the tool call. */
        const bool is_structural_tok =
            tok_->is_control_token(token_id) ||
            token_id == tok_->id_begin_think ||
            token_id == tok_->id_end_think   ||
            token_id == tok_->id_tool_calls  ||
            token_id == tok_->id_args        ||
            token_id == tok_->id_call_id;
        if (in_open_json_string() && is_structural_tok &&
            token_id != tok_->id_eos && token_id != tok_->id_bos && token_id != tok_->id_pad) {
            const std::string lit = json_escape_inner(tok_->decode_token_bytes(token_id));
            tool_raw_buf_ += lit;
            if (tool_stage_ == ToolStage::ARGS) {
                tool_args_buf_ += lit;
                args_json_scan_.feed(lit);
            } else {
                tool_name_buf_ += lit;
                name_json_scan_.feed(lit);
            }
            return d;
        }

        /* Handle native [THINK] / [/THINK] control tokens */
        if (opts_.split_think) {
            if (token_id == tok_->id_begin_think) {
                flush_utf8_into_active(d, false);
                if (in_tool_calls_) {
                    if (has_pending_tool_call()) {
                        finalize_tool_calls(d);
                    }
                    in_tool_calls_ = false;
                    reset_tool_buffers();
                    if (hit_stop_) {
                        return d;
                    }
                }
                in_think_ = true;
                return d;
            }
            if (token_id == tok_->id_end_think) {
                flush_utf8_into_active(d, false);
                in_think_ = false;
                return d;
            }
        }

        /* Handle native [TOOL_CALLS] control token (only outside [THINK]...[/THINK]) */
        if (opts_.parse_tool_calls && !in_think_ && token_id == tok_->id_tool_calls) {
            flush_utf8_into_active(d, false);
            if (in_tool_calls_ && has_pending_tool_call()) {
                finalize_tool_calls(d);
                if (hit_stop_) {
                    in_tool_calls_ = false;
                    reset_tool_buffers();
                    return d;
                }
            }
            in_tool_calls_ = true;
            reset_tool_buffers();
            if (!opts_.skip_special_in_text) {
                tool_raw_buf_ += tok_->decode_token_bytes(token_id);
            }
            return d;
        }

        if (tok_->is_control_token(token_id)) {
            if (in_tool_calls_ && token_id == tok_->id_args) {
                if (!opts_.skip_special_in_text) {
                    tool_raw_buf_ += tok_->decode_token_bytes(token_id);
                }
                if (tool_stage_ != ToolStage::ARGS) {
                    tool_stage_ = ToolStage::ARGS;
                }
                return d;
            }
            if (in_tool_calls_ && token_id == tok_->id_call_id) {
                if (!opts_.skip_special_in_text) {
                    tool_raw_buf_ += tok_->decode_token_bytes(token_id);
                }
                if (tool_stage_ == ToolStage::NAME) {
                    tool_stage_ = ToolStage::CALL_ID;
                }
                return d;
            }
            if (opts_.skip_special_in_text) {
                return d;
            }
        }

        const std::string bytes = tok_->decode_token_bytes(token_id);
        if (in_tool_calls_) {
            tool_raw_buf_ += bytes;
            if (tool_stage_ == ToolStage::ARGS) {
                tool_args_buf_ += bytes;
                args_json_scan_.feed(bytes);
            } else if (tool_stage_ == ToolStage::CALL_ID) {
                tool_call_id_buf_ += bytes;
            } else {
                tool_name_buf_ += bytes;
                name_json_scan_.feed(bytes);
            }
            return d;
        }

        utf8_pending_ += bytes;
        flush_utf8_into_active(d, false);
        check_stops(d);
        return d;
    }

    StreamDelta finish() override {
        StreamDelta d{};
        flush_utf8_into_active(d, true);
        if (in_tool_calls_ && has_pending_tool_call()) {
            finalize_tool_calls(d);
        }
        in_tool_calls_ = false;
        reset_tool_buffers();
        return d;
    }

    bool has_tool_calls() const override { return !completed_calls_.empty(); }
    bool has_tool_error() const override { return !tool_error_.empty(); }
    const std::string& tool_error() const override { return tool_error_; }
    const std::vector<CompletedToolCall>& completed_tool_calls() const override {
        return completed_calls_;
    }

private:
    void flush_utf8_into_active(StreamDelta& d, bool force_eof) {
        if (utf8_pending_.empty()) return;
        std::string ready;
        size_t i = 0u;
        const size_t n = utf8_pending_.size();
        while (i < n) {
            const size_t slen = utf8_valid_seq_len(utf8_pending_, i);
            if (slen > 0u) {
                ready.append(utf8_pending_.data() + i, slen);
                i += slen;
            } else {
                const uint8_t b0 = (uint8_t)utf8_pending_[i];
                size_t expected = 1u;
                if (b0 >= 0xC2u && b0 <= 0xDFu) expected = 2u;
                else if (b0 >= 0xE0u && b0 <= 0xEFu) expected = 3u;
                else if (b0 >= 0xF0u && b0 <= 0xF4u) expected = 4u;
                if (!force_eof && expected > 1u && i + expected > n) {
                    break; /* Wait for more bytes */
                }
                ready += "\xEF\xBF\xBD";
                ++i;
            }
        }
        utf8_pending_.erase(0u, i);
        if (!ready.empty()) {
            if (in_think_) d.reasoning += ready;
            else           d.content   += ready;
        }
    }

    void check_stops(StreamDelta& d) {
        if (opts_.stop_seqs.empty() || d.content.empty()) return;
        acc_content_ += d.content;
        for (const auto& st : opts_.stop_seqs) {
            if (st.empty()) continue;
            const size_t pos = acc_content_.find(st);
            if (pos != std::string::npos) {
                const size_t excess = acc_content_.size() - pos;
                if (excess <= d.content.size()) {
                    d.content.resize(d.content.size() - excess);
                } else {
                    d.content.clear();
                }
                hit_stop_  = true;
                d.hit_stop = true;
                break;
            }
        }
    }

    enum class ToolStage : uint8_t {
        NAME = 0,
        CALL_ID,
        ARGS
    };

    bool has_pending_tool_call() const {
        return !tool_name_buf_.empty() || !tool_call_id_buf_.empty() ||
               !tool_args_buf_.empty() || !tool_raw_buf_.empty() ||
               tool_stage_ != ToolStage::NAME;
    }

    bool in_open_json_string() const {
        if (!in_tool_calls_) return false;
        if (tool_stage_ == ToolStage::ARGS) return args_json_scan_.inside_object_string();
        if (tool_stage_ == ToolStage::NAME) return name_json_scan_.inside_object_string();
        return false;
    }

    void reset_tool_buffers() {
        tool_stage_ = ToolStage::NAME;
        tool_name_buf_.clear();
        tool_call_id_buf_.clear();
        tool_args_buf_.clear();
        tool_raw_buf_.clear();
        args_json_scan_.reset();
        name_json_scan_.reset();
    }

    void emit_fallback_content(StreamDelta& d, std::string_view raw) {
        if (raw.empty()) return;
        utf8_pending_.append(raw.data(), raw.size());
        const bool saved_think = in_think_;
        in_think_ = false;
        flush_utf8_into_active(d, /*force_eof=*/true);
        in_think_ = saved_think;
        check_stops(d);
    }

    std::string make_call_id(uint32_t index) const {
        return "call_" + std::to_string(opts_.call_id_seed) + "_" + std::to_string(index);
    }

    void finalize_tool_calls(StreamDelta& d) {
        /* Support BOTH Mistral v13+ `[TOOL_CALLS]name[ARGS]{...}` format (tracked via real
         * id_args/id_call_id control tokens so literal "[ARGS]" in payloads never collides)
         * AND legacy JSON array `[...]`. Every emitted tool call MUST have a non-empty name
         * and arguments that parse as a valid RFC 8259 JSON object; invalid or non-object
         * payloads gracefully fall back to plain assistant content. */
        if (tool_stage_ == ToolStage::ARGS) {
            JsonValue parsed_args;
            if (!tool_name_buf_.empty() &&
                JsonParser::parse(tool_args_buf_, parsed_args) &&
                parsed_args.is_object()) {
                CompletedToolCall tc{};
                tc.index = (uint32_t)completed_calls_.size();
                tc.name  = tool_name_buf_;
                if (!tool_call_id_buf_.empty()) {
                    tc.id = tool_call_id_buf_;
                } else {
                    tc.id = make_call_id(tc.index);
                }
                tc.arguments_json = parsed_args.to_json(/*python_spacing=*/false);
                /* Replay cache stores ONLY the raw [ARGS] payload so apply_chat_template does not
                 * duplicate `name[ARGS]` on Turn N+1 replay. */
                tc.raw_xml_body = tool_args_buf_;

                ToolCallDelta td{};
                td.index           = tc.index;
                td.id              = tc.id;
                td.name            = tc.name;
                td.arguments_delta = tc.arguments_json;
                td.is_open         = true;
                d.tool_call_deltas.push_back(std::move(td));
                completed_calls_.push_back(std::move(tc));
            } else {
                emit_fallback_content(d, tool_raw_buf_);
            }
            reset_tool_buffers();
            return;
        }

        /* JSON array format: [{"name": "...", "arguments": {...}}] */
        JsonValue arr;
        std::string jerr;
        if (tool_stage_ == ToolStage::NAME &&
            JsonParser::parse(tool_name_buf_, arr, &jerr) && arr.is_array()) {
            size_t emitted = 0u;
            std::string invalid_items_fallback;
            for (const auto& item : arr.arr) {
                bool valid_item = false;
                std::string tc_name;
                std::string tc_id;
                std::string args_json;
                std::string raw_body;
                if (item.is_object()) {
                    const JsonValue* nv = item.get("name");
                    const JsonValue* av = item.get("arguments");
                    if (nv && nv->is_string() && !nv->sval.empty()) {
                        tc_name = nv->sval;
                        if (const JsonValue* iv = item.get("id"); iv && iv->is_string() && !iv->sval.empty()) {
                            tc_id = iv->sval;
                        }
                        if (!av) {
                            args_json  = "{}";
                            raw_body   = "{}";
                            valid_item = true;
                        } else if (av->is_object()) {
                            args_json  = av->to_json(/*python_spacing=*/false);
                            raw_body   = args_json;
                            valid_item = true;
                        } else if (av->is_string()) {
                            JsonValue parsed_av;
                            if (JsonParser::parse(av->sval, parsed_av) && parsed_av.is_object()) {
                                args_json  = parsed_av.to_json(/*python_spacing=*/false);
                                raw_body   = av->sval;
                                valid_item = true;
                            }
                        }
                    }
                }
                if (valid_item) {
                    CompletedToolCall tc{};
                    tc.index          = (uint32_t)completed_calls_.size();
                    tc.id             = tc_id.empty() ? make_call_id(tc.index) : tc_id;
                    tc.name           = std::move(tc_name);
                    tc.arguments_json = std::move(args_json);
                    tc.raw_xml_body   = std::move(raw_body);

                    ToolCallDelta td{};
                    td.index           = tc.index;
                    td.id              = tc.id;
                    td.name            = tc.name;
                    td.arguments_delta = tc.arguments_json;
                    td.is_open         = true;
                    d.tool_call_deltas.push_back(std::move(td));
                    completed_calls_.push_back(std::move(tc));
                    ++emitted;
                } else {
                    invalid_items_fallback += item.to_json(/*python_spacing=*/false);
                }
            }
            if (emitted == 0u) {
                emit_fallback_content(d, tool_raw_buf_);
            } else if (!invalid_items_fallback.empty()) {
                emit_fallback_content(d, invalid_items_fallback);
            }
        } else {
            emit_fallback_content(d, tool_raw_buf_);
        }
        reset_tool_buffers();
    }

    const M5Tokenizer*              tok_ = nullptr;
    StreamDecoderOptions            opts_{};
    bool                            in_think_      = false;
    bool                            in_tool_calls_ = false;
    bool                            hit_stop_      = false;
    ToolStage                       tool_stage_    = ToolStage::NAME;
    std::string                     utf8_pending_;
    std::string                     acc_content_;
    std::string                     tool_name_buf_;
    std::string                     tool_call_id_buf_;
    std::string                     tool_args_buf_;
    std::string                     tool_raw_buf_;
    std::string                     tool_error_;
    M5JsonScanState                 args_json_scan_{};
    M5JsonScanState                 name_json_scan_{};
    std::vector<CompletedToolCall>  completed_calls_;
};

/* ============================================================================
 * Fast BPE Hashing, Per-Thread L2-Resident Memoization, & Parallel Thread Pool
 * ============================================================================ */

std::atomic<uint64_t> g_m5_tok_gen_counter{1ull};

inline uint64_t hash_sv64(const char* data, size_t len) noexcept {
    uint64_t h = 14695981039346656037ull ^ (uint64_t)len;
    size_t i = 0u;
    while (i + 8u <= len) {
        uint64_t w = 0ull;
        std::memcpy(&w, data + i, 8u);
        h ^= w;
        h *= 0x9e3779b185ebca87ull;
        h ^= h >> 33;
        i += 8u;
    }
    if (i < len) {
        uint64_t tail = 0ull;
        std::memcpy(&tail, data + i, len - i);
        h ^= tail;
        h *= 0x9e3779b185ebca87ull;
        h ^= h >> 33;
    }
    h *= 0xff51afd7ed558ccdull;
    h ^= h >> 33;
    return h;
}

inline uint32_t hash_sv32(const char* data, size_t len) noexcept {
    const uint64_t h = hash_sv64(data, len);
    const uint32_t h32 = (uint32_t)(h ^ (h >> 32));
    return h32 ? h32 : 1u;
}

/* Exactly 128 bytes per slot (2 cache lines): 4096 slots = 512 KiB per worker thread
 * (fits cleanly inside each Cortex-X925 core's private L2 cache with zero contention). */
struct alignas(64) BpePieceCacheEntry {
    uint64_t gen_id  = 0ull;
    uint64_t hash64  = 0ull;
    uint8_t  key_len = 0u;
    uint8_t  n_toks  = 0u;
    char     key[46]{};
    int32_t  toks[16]{};
};

struct BpePieceCache {
    static constexpr size_t NUM_SLOTS  = 4096u;
    static constexpr size_t MASK       = NUM_SLOTS - 1u;
    static constexpr size_t MAX_KEY    = 46u;
    static constexpr size_t MAX_TOKS   = 16u;
    std::array<BpePieceCacheEntry, NUM_SLOTS> slots{};
};

inline BpePieceCache& tls_bpe_cache() {
    thread_local std::unique_ptr<BpePieceCache> cache;
    if (!cache) cache = std::make_unique<BpePieceCache>();
    return *cache;
}

/* Proven regex-safe split predicate for _NEMOTRON4_PATTERN & classic Tekken/o200k:
 * When text[pos - 1] == '\n' and text[pos] is an ASCII graphic non-slash byte
 * ([0x21..0x7E] \ {'/'}), NO match from any of the 7 pre-tokenizer branches starting
 * before pos can cross pos, and '\n' can never serve as an optional prefix for a match
 * starting at pos - 1. Guaranteed 100% bit-exact boundary. */
inline bool is_proven_nl_split(const char* s, size_t pos) noexcept {
    if (s[pos - 1u] != '\n') return false;
    const unsigned char c = (unsigned char)s[pos];
    return c >= 0x21u && c <= 0x7Eu && c != '/';
}

inline bool m5_parallel_bpe_enabled() noexcept {
    const char* env = std::getenv("SPARKLES_M5_PARALLEL_BPE");
    if (!env || env[0] == '\0') return true;
    return !(std::strcmp(env, "0") == 0 || std::strcmp(env, "false") == 0 ||
             std::strcmp(env, "FALSE") == 0 || std::strcmp(env, "off") == 0 ||
             std::strcmp(env, "OFF") == 0);
}

class BpeThreadPool {
public:
    static BpeThreadPool& instance() {
        static BpeThreadPool pool;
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
        {
            std::lock_guard<std::mutex> lk(mu_);
            task_fn_     = &fn;
            n_tasks_     = n_tasks;
            remaining_.store(active_workers, std::memory_order_relaxed);
            ++epoch_;
        }
        cv_.notify_all();

        /* Caller thread runs lane 0 (plus any overflow if n_tasks > workers_.size() + 1). */
        fn(0u);
        for (uint32_t t = active_workers + 1u; t < n_tasks; ++t) {
            fn(t);
        }

        /* Brief spin before sleeping on done_cv_ for sub-50us wake latency on GB10. */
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
    BpeThreadPool() {
        const uint32_t hw = std::thread::hardware_concurrency();
        num_lanes_ = std::min<uint32_t>(8u, std::max<uint32_t>(1u, hw));
    }

    ~BpeThreadPool() {
        if (started_.load(std::memory_order_acquire)) {
            {
                std::lock_guard<std::mutex> lk(mu_);
                stop_ = true;
                ++epoch_;
            }
            cv_.notify_all();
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
            const uint32_t lane = w + 1u;
            workers_.emplace_back([this, lane]() { worker_loop(lane); });
        }
        started_.store(true, std::memory_order_release);
    }

    void worker_loop(uint32_t lane) {
        uint64_t seen_epoch = 0ull;
        for (;;) {
            const std::function<void(uint32_t)>* fn = nullptr;
            uint32_t n_tasks = 0u;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&]() { return stop_ || epoch_ != seen_epoch; });
                if (stop_) return;
                seen_epoch = epoch_;
                fn         = task_fn_;
                n_tasks    = n_tasks_;
            }
            if (fn && lane < n_tasks) {
                (*fn)(lane);
                if (remaining_.fetch_sub(1u, std::memory_order_acq_rel) == 1u) {
                    std::lock_guard<std::mutex> dlk(done_mu_);
                    done_cv_.notify_one();
                }
            }
        }
    }

    uint32_t                               num_lanes_ = 1u;
    std::atomic<bool>                      busy_{false};
    std::atomic<bool>                      started_{false};
    std::mutex                             init_mu_;
    std::mutex                             mu_;
    std::condition_variable                cv_;
    std::mutex                             done_mu_;
    std::condition_variable                done_cv_;
    std::atomic<uint32_t>                  remaining_{0u};
    uint64_t                               epoch_     = 0ull;
    bool                                   stop_      = false;
    const std::function<void(uint32_t)>*   task_fn_   = nullptr;
    uint32_t                               n_tasks_   = 0u;
    std::vector<std::thread>               workers_;
};

} /* anonymous namespace */

/* Normalize a single tool-call argument value for Mistral V15 [ARGS] JSON replay.
 * - Exact RFC 8259 JSON values without leading/trailing whitespace (already-quoted JSON
 *   string literals such as "\"123\""/"\"true\""/"\"{}\"", objects, arrays, numbers,
 *   booleans, null) are canonicalized with Python json.dumps(..., ensure_ascii=False)
 *   spacing (", " / ": "), full control-character escaping (\b,\f,\n,\r,\t,\u00xx), and
 *   unescaped non-ASCII UTF-8.
 * - Whitespace-padded strings (e.g. " 123 ", "\ntrue\n", " {} ") are never trimmed or
 *   coerced into JSON primitives; they stay safely JSON-quoted via json_escape().
 * - Malformed, truncated, or bare unquoted non-JSON strings are safely quoted via
 *   json_escape() so [ARGS] never emits broken unescaped JSON. */
std::string format_m5_tool_arg_value_json(std::string_view raw_val) {
    auto is_json_ws = [](unsigned char c) {
        return c == ' ' || c == '\t' || c == '\r' || c == '\n';
    };
    if (!raw_val.empty() &&
        !is_json_ws((unsigned char)raw_val.front()) &&
        !is_json_ws((unsigned char)raw_val.back())) {
        JsonValue parsed;
        if (JsonParser::parse(raw_val, parsed)) {
            return parsed.to_json(/*python_spacing=*/true);
        }
    }
    return json_escape(raw_val);
}

std::string format_m5_tool_arg_value_json(std::string_view raw_val, bool force_string) {
    if (force_string) {
        return json_escape(raw_val);
    }
    return format_m5_tool_arg_value_json(raw_val);
}

/* ============================================================================
 * M5Tokenizer Implementation
 * ============================================================================ */

void M5Tokenizer::register_special_token(const std::string& str, int32_t id, bool is_control) {
    if (str.empty() || id < 0) return;
    if ((uint32_t)id >= id_to_bytes_.size()) {
        id_to_bytes_.resize((size_t)id + 1u);
        is_control_flag_.resize((size_t)id + 1u, 0u);
    }
    id_to_bytes_[(size_t)id]     = str;
    is_control_flag_[(size_t)id] = is_control ? 1u : 0u;
    special_map_[str]            = id;

    if (str == "<unk>")               id_unk            = id;
    else if (str == "<s>")            id_bos            = id;
    else if (str == "</s>")           id_eos            = id;
    else if (str == "[INST]")         id_begin_inst     = id;
    else if (str == "[/INST]")        id_end_inst       = id;
    else if (str == "[TOOL_CALLS]")   id_tool_calls     = id;
    else if (str == "[AVAILABLE_TOOLS]")  id_begin_tools = id;
    else if (str == "[/AVAILABLE_TOOLS]") id_end_tools   = id;
    else if (str == "[TOOL_RESULTS]")     id_begin_tool_res = id;
    else if (str == "[/TOOL_RESULTS]")    id_end_tool_res   = id;
    else if (str == "[IMG]")          id_img            = id;
    else if (str == "<pad>")          id_pad            = id;
    else if (str == "[IMG_BREAK]")    id_img_break      = id;
    else if (str == "[IMG_END]")      id_img_end        = id;
    else if (str == "[SYSTEM_PROMPT]")    id_begin_system = id;
    else if (str == "[/SYSTEM_PROMPT]")   id_end_system   = id;
    else if (str == "[THINK]")        id_begin_think    = id;
    else if (str == "[/THINK]")       id_end_think      = id;
    else if (str == "[ARGS]")         id_args           = id;
    else if (str == "[CALL_ID]")      id_call_id        = id;
    else if (str == "[MODEL_SETTINGS]")   id_begin_settings = id;
    else if (str == "[/MODEL_SETTINGS]")  id_end_settings   = id;
}

bool M5Tokenizer::load_tekken_json(const std::string& path) {
    std::string raw;
    if (!slurp_file(path, raw)) return false;

    id_to_bytes_.clear();
    is_control_flag_.clear();
    bytes_to_rank_.clear();
    special_map_.clear();
    for (int i = 0; i < 256; ++i) byte_token_id_[i] = -1;

    num_special_tokens_ = 1000u;
    pattern_.clear();
    right_group_digits_ = true;
    allow_contractions_ = false;
    default_reasoning_effort_.clear();
    reasoning_effort_accepts_none_ = false;
    has_model_settings_json_schema_ = false;
    allowed_reasoning_efforts_.clear();
    uint32_t default_vocab_size = 0u;
    std::vector<uint8_t> has_explicit_special;

    JsonCursor cur{raw, 0u};
    if (!cur.consume('{')) return false;
    while (cur.p < cur.s.size()) {
        cur.ws();
        if (cur.consume('}')) break;
        std::string key;
        if (!cur.parse_string(key) || !cur.consume(':')) return false;

        if (key == "config") {
            if (!cur.consume('{')) return false;
            while (cur.p < cur.s.size()) {
                cur.ws();
                if (cur.consume('}')) break;
                std::string ck;
                if (!cur.parse_string(ck) || !cur.consume(':')) return false;
                if (ck == "default_num_special_tokens") {
                    int64_t v = 1000;
                    if (!cur.parse_int(v)) return false;
                    num_special_tokens_ = (uint32_t)v;
                } else if (ck == "default_vocab_size") {
                    int64_t v = 0;
                    if (!cur.parse_int(v)) return false;
                    default_vocab_size = (uint32_t)v;
                } else if (ck == "pattern") {
                    if (!cur.parse_string(pattern_)) return false;
                    detect_pattern_flags(pattern_, right_group_digits_, allow_contractions_);
                } else {
                    if (!cur.skip_value()) return false;
                }
                cur.consume(',');
            }
        } else if (key == "special_tokens") {
            if (!cur.consume('[')) return false;
            while (cur.p < cur.s.size()) {
                cur.ws();
                if (cur.consume(']')) break;
                if (!cur.consume('{')) return false;
                int64_t rank = -1;
                std::string tstr;
                bool is_control = true; /* Tekken default: control unless explicitly false */
                while (cur.p < cur.s.size()) {
                    cur.ws();
                    if (cur.consume('}')) break;
                    std::string sk;
                    if (!cur.parse_string(sk) || !cur.consume(':')) return false;
                    if (sk == "rank") {
                        if (!cur.parse_int(rank)) return false;
                    } else if (sk == "token_str") {
                        if (!cur.parse_string(tstr)) return false;
                    } else if (sk == "is_control") {
                        if (!cur.parse_bool(is_control)) return false;
                    } else {
                        if (!cur.skip_value()) return false;
                    }
                    cur.consume(',');
                }
                if (rank >= 0 && !tstr.empty()) {
                    register_special_token(tstr, (int32_t)rank, is_control);
                    if ((size_t)rank >= has_explicit_special.size()) {
                        has_explicit_special.resize((size_t)rank + 1u, 0u);
                    }
                    has_explicit_special[(size_t)rank] = 1u;
                }
                cur.consume(',');
            }
        } else if (key == "model_settings_builder") {
            if (!cur.consume_null()) {
                if (!cur.consume('{')) return false;
                while (cur.p < cur.s.size()) {
                    cur.ws();
                    if (cur.consume('}')) break;
                    std::string mk;
                    if (!cur.parse_string(mk) || !cur.consume(':')) return false;
                    if (mk == "reasoning_effort") {
                        if (!cur.consume_null()) {
                            if (!cur.consume('{')) return false;
                            while (cur.p < cur.s.size()) {
                                cur.ws();
                                if (cur.consume('}')) break;
                                std::string rk;
                                if (!cur.parse_string(rk) || !cur.consume(':')) return false;
                                if (rk == "accepts_none") {
                                    if (!cur.parse_bool(reasoning_effort_accepts_none_)) return false;
                                } else if (rk == "default") {
                                    if (cur.consume_null()) {
                                        default_reasoning_effort_.clear();
                                    } else {
                                        if (!cur.parse_string(default_reasoning_effort_)) return false;
                                    }
                                } else if (rk == "values") {
                                    if (!cur.consume('[')) return false;
                                    allowed_reasoning_efforts_.clear();
                                    while (cur.p < cur.s.size()) {
                                        cur.ws();
                                        if (cur.consume(']')) break;
                                        std::string ev;
                                        if (!cur.parse_string(ev)) return false;
                                        allowed_reasoning_efforts_.push_back(std::move(ev));
                                        cur.consume(',');
                                    }
                                } else {
                                    if (!cur.skip_value()) return false;
                                }
                                cur.consume(',');
                            }
                        }
                    } else if (mk == "json_schema") {
                        if (!cur.consume_null()) {
                            if (!cur.skip_value()) return false;
                            has_model_settings_json_schema_ = true;
                        }
                    } else {
                        if (!cur.skip_value()) return false;
                    }
                    cur.consume(',');
                }
            }
        } else if (key == "vocab") {
            if (!cur.consume('[')) return false;
            while (cur.p < cur.s.size()) {
                cur.ws();
                if (cur.consume(']')) break;
                if (!cur.consume('{')) return false;
                int64_t rank = -1;
                std::string b64;
                while (cur.p < cur.s.size()) {
                    cur.ws();
                    if (cur.consume('}')) break;
                    std::string vk;
                    if (!cur.parse_string(vk) || !cur.consume(':')) return false;
                    if (vk == "rank") {
                        if (!cur.parse_int(rank)) return false;
                    } else if (vk == "token_bytes") {
                        if (!cur.parse_string(b64)) return false;
                    } else {
                        if (!cur.skip_value()) return false;
                    }
                    cur.consume(',');
                }
                if (rank >= 0) {
                    const uint32_t tid = num_special_tokens_ + (uint32_t)rank;
                    if (default_vocab_size == 0u || tid < default_vocab_size) {
                        std::string decoded;
                        if (base64_decode(b64, decoded)) {
                            if (tid >= id_to_bytes_.size()) {
                                id_to_bytes_.resize((size_t)tid + 1u);
                                is_control_flag_.resize((size_t)tid + 1u, 0u);
                            }
                            id_to_bytes_[tid] = decoded;
                            if (bytes_to_rank_.find(decoded) == bytes_to_rank_.end()) {
                                bytes_to_rank_[decoded] = (uint32_t)rank;
                            }
                            if (decoded.size() == 1u && byte_token_id_[(uint8_t)decoded[0]] < 0) {
                                byte_token_id_[(uint8_t)decoded[0]] = (int32_t)tid;
                            }
                        }
                    }
                }
                cur.consume(',');
            }
        } else {
            if (!cur.skip_value()) return false;
        }
        cur.consume(',');
    }

    vocab_size_ = (default_vocab_size > 0u) ? default_vocab_size : (uint32_t)id_to_bytes_.size();
    if (id_to_bytes_.size() < vocab_size_) {
        id_to_bytes_.resize(vocab_size_);
        is_control_flag_.resize(vocab_size_, 0u);
    }
    /* Unnamed reserved special slots [0 .. num_special_tokens_ - 1] default to is_control = true. */
    const uint32_t n_sp = std::min(num_special_tokens_, vocab_size_);
    for (uint32_t i = 0u; i < n_sp; ++i) {
        if (i >= has_explicit_special.size() || !has_explicit_special[i]) {
            is_control_flag_[i] = 1u;
        }
    }
    special_sorted_.assign(special_map_.begin(), special_map_.end());
    std::sort(special_sorted_.begin(), special_sorted_.end(),
              [](const auto& a, const auto& b) {
                  if (a.first.size() != b.first.size()) return a.first.size() > b.first.size();
                  return a.first < b.first;
              });

    is_tekken_ = true;
    loaded_    = (vocab_size_ > 0u);
    if (loaded_) build_fast_tables();
    return loaded_;
}

bool M5Tokenizer::load_hf_tokenizer_json(const std::string& path) {
    std::string raw;
    if (!slurp_file(path, raw)) return false;

    id_to_bytes_.clear();
    is_control_flag_.clear();
    bytes_to_rank_.clear();
    special_map_.clear();
    for (int i = 0; i < 256; ++i) byte_token_id_[i] = -1;
    num_special_tokens_ = 0u;
    pattern_.clear();
    right_group_digits_ = true;
    allow_contractions_ = false;
    default_reasoning_effort_.clear();
    reasoning_effort_accepts_none_ = false;
    has_model_settings_json_schema_ = false;
    allowed_reasoning_efforts_.clear();

    JsonCursor cur{raw, 0u};
    if (!cur.consume('{')) return false;
    while (cur.p < cur.s.size()) {
        cur.ws();
        if (cur.consume('}')) break;
        std::string key;
        if (!cur.parse_string(key) || !cur.consume(':')) return false;

        if (key == "added_tokens") {
            if (!cur.consume('[')) return false;
            while (cur.p < cur.s.size()) {
                cur.ws();
                if (cur.consume(']')) break;
                if (!cur.consume('{')) return false;
                int64_t tid = -1;
                std::string content;
                bool is_sp = false;
                while (cur.p < cur.s.size()) {
                    cur.ws();
                    if (cur.consume('}')) break;
                    std::string ak;
                    if (!cur.parse_string(ak) || !cur.consume(':')) return false;
                    if (ak == "id") {
                        if (!cur.parse_int(tid)) return false;
                    } else if (ak == "content") {
                        if (!cur.parse_string(content)) return false;
                    } else if (ak == "special") {
                        if (!cur.parse_bool(is_sp)) return false;
                    } else {
                        if (!cur.skip_value()) return false;
                    }
                    cur.consume(',');
                }
                if (tid >= 0 && !content.empty()) {
                    if (is_sp) {
                        register_special_token(content, (int32_t)tid, /*is_control=*/true);
                    } else if (content == "[THINK]" || content == "[/THINK]") {
                        register_special_token(content, (int32_t)tid, /*is_control=*/false);
                    }
                }
                cur.consume(',');
            }
        } else if (key == "model") {
            if (!cur.consume('{')) return false;
            while (cur.p < cur.s.size()) {
                cur.ws();
                if (cur.consume('}')) break;
                std::string mk;
                if (!cur.parse_string(mk) || !cur.consume(':')) return false;
                if (mk == "vocab") {
                    if (!cur.consume('{')) return false;
                    while (cur.p < cur.s.size()) {
                        cur.ws();
                        if (cur.consume('}')) break;
                        std::string tok;
                        int64_t tid = -1;
                        if (!cur.parse_string(tok) || !cur.consume(':') || !cur.parse_int(tid)) return false;
                        if (tid >= 0) {
                            if ((size_t)tid >= id_to_bytes_.size()) {
                                id_to_bytes_.resize((size_t)tid + 1u);
                                is_control_flag_.resize((size_t)tid + 1u, 0u);
                            }
                            if (id_to_bytes_[(size_t)tid].empty()) {
                                const std::string decoded = decode_gpt2_bytelevel(tok);
                                id_to_bytes_[(size_t)tid] = decoded;
                                if (bytes_to_rank_.find(decoded) == bytes_to_rank_.end()) {
                                    bytes_to_rank_[decoded] = (uint32_t)tid;
                                }
                                if (decoded.size() == 1u && byte_token_id_[(uint8_t)decoded[0]] < 0) {
                                    byte_token_id_[(uint8_t)decoded[0]] = (int32_t)tid;
                                }
                            }
                        }
                        cur.consume(',');
                    }
                } else {
                    if (!cur.skip_value()) return false;
                }
                cur.consume(',');
            }
        } else {
            if (!cur.skip_value()) return false;
        }
        cur.consume(',');
    }

    vocab_size_ = (uint32_t)id_to_bytes_.size();
    /* Isolate special tokens from the BPE merge table regardless of JSON key order in
     * tokenizer.json ("model" before "added_tokens"), so encode(..., allow_special=false)
     * can never emit a control/special token ID for literal user/tool text. */
    if (!special_map_.empty()) {
        std::unordered_set<uint32_t> special_ids;
        special_ids.reserve(special_map_.size());
        for (const auto& kv : special_map_) {
            if (kv.second >= 0) special_ids.insert((uint32_t)kv.second);
        }
        for (auto it = bytes_to_rank_.begin(); it != bytes_to_rank_.end(); ) {
            if (special_map_.find(it->first) != special_map_.end() ||
                special_ids.find(it->second) != special_ids.end()) {
                it = bytes_to_rank_.erase(it);
            } else {
                ++it;
            }
        }
        for (int b = 0; b < 256; ++b) {
            if (byte_token_id_[b] >= 0 && special_ids.count((uint32_t)byte_token_id_[b])) {
                byte_token_id_[b] = -1;
            }
        }
    }
    special_sorted_.assign(special_map_.begin(), special_map_.end());
    std::sort(special_sorted_.begin(), special_sorted_.end(),
              [](const auto& a, const auto& b) {
                  if (a.first.size() != b.first.size()) return a.first.size() > b.first.size();
                  return a.first < b.first;
              });
    is_tekken_ = false;
    loaded_    = (vocab_size_ > 0u);
    if (loaded_) build_fast_tables();
    return loaded_;
}

bool M5Tokenizer::load(const std::string& tokenizer_dir) {
    /* Accept either a direct file path or a directory containing tekken.json / tokenizer.json. */
    if (is_reg_file(tokenizer_dir)) {
        if (tokenizer_dir.find("tekken") != std::string::npos) {
            return load_tekken_json(tokenizer_dir);
        }
        return load_hf_tokenizer_json(tokenizer_dir);
    }
    const std::string tekken_path = tokenizer_dir + "/tekken.json";
    if (is_reg_file(tekken_path)) {
        return load_tekken_json(tekken_path);
    }
    const std::string hf_path = tokenizer_dir + "/tokenizer.json";
    if (is_reg_file(hf_path)) {
        return load_hf_tokenizer_json(hf_path);
    }
    return false;
}

std::string M5Tokenizer::summary_info() const {
    return std::string(is_tekken_ ? "tekken_n4_v6" : "hf_bpe_n4_v6") +
           " vocab=" + std::to_string(vocab_size_) +
           ", bos=" + std::to_string(id_bos) +
           ", eos=" + std::to_string(id_eos) +
           ", think=[" + std::to_string(id_begin_think) + "," + std::to_string(id_end_think) + "]" +
           ", img=" + std::to_string(id_img);
}

void M5Tokenizer::build_fast_tables() {
    cache_gen_id_ = g_m5_tok_gen_counter.fetch_add(1ull, std::memory_order_relaxed);
    std::memset(special_first_byte_, 0, sizeof(special_first_byte_));
    for (const auto& sp : special_sorted_) {
        if (!sp.first.empty()) {
            special_first_byte_[(uint8_t)sp.first[0]] = 1u;
        }
    }

    flat_rank_slots_.clear();
    flat_key_arena_.clear();
    flat_rank_mask_ = 0u;
    if (bytes_to_rank_.empty()) return;

    size_t cap = 1024u;
    while (cap < bytes_to_rank_.size() * 2u) cap <<= 1;
    flat_rank_slots_.assign(cap, FlatRankSlot{0u, 0u, 0u, 0u});
    flat_rank_mask_ = (uint32_t)(cap - 1u);

    size_t arena_bytes = 0u;
    for (const auto& kv : bytes_to_rank_) {
        arena_bytes += kv.first.size();
    }
    flat_key_arena_.reserve(arena_bytes);

    for (const auto& kv : bytes_to_rank_) {
        if (kv.first.empty()) continue;
        const uint32_t off = (uint32_t)flat_key_arena_.size();
        const uint32_t len = (uint32_t)kv.first.size();
        flat_key_arena_.append(kv.first.data(), kv.first.size());
        const uint32_t h32 = hash_sv32(kv.first.data(), kv.first.size());
        uint32_t slot = h32 & flat_rank_mask_;
        while (flat_rank_slots_[slot].key_len != 0u) {
            slot = (slot + 1u) & flat_rank_mask_;
        }
        flat_rank_slots_[slot] = FlatRankSlot{off, len, kv.second, h32};
    }
}

bool M5Tokenizer::lookup_rank_sv(std::string_view sv, uint32_t& out_rank) const noexcept {
    if (sv.empty() || flat_rank_slots_.empty()) return false;
    const uint32_t h32  = hash_sv32(sv.data(), sv.size());
    const uint32_t len  = (uint32_t)sv.size();
    const char*    arena = flat_key_arena_.data();
    uint32_t slot = h32 & flat_rank_mask_;
    for (;;) {
        const FlatRankSlot& s = flat_rank_slots_[slot];
        if (s.key_len == 0u) return false;
        if (s.hash32 == h32 && s.key_len == len &&
            std::memcmp(arena + s.key_off, sv.data(), len) == 0) {
            out_rank = s.rank;
            return true;
        }
        slot = (slot + 1u) & flat_rank_mask_;
    }
}

void M5Tokenizer::encode_bpe_chunk(std::string_view chunk, std::vector<int32_t>& out) const {
    if (chunk.empty()) return;

    /* Fast path: exact match in vocabulary (zero allocation!) */
    uint32_t exact_rank = 0u;
    if (lookup_rank_sv(chunk, exact_rank)) {
        out.push_back((int32_t)(num_special_tokens_ + exact_rank));
        return;
    }
    if (chunk.size() == 1u) {
        const unsigned char b = (unsigned char)chunk[0];
        out.push_back(byte_token_id_[b] >= 0 ? byte_token_id_[b] : id_unk);
        return;
    }

    /* Incremental lowest-rank adjacent pair BPE merge (Tiktoken/Tekken exact algorithm):
     * caches adjacent pair ranks and updates only the 2 newly formed neighbors after
     * each merge, using zero-allocation stack storage for chunks <= 128 bytes. */
    const size_t n = chunk.size();
    constexpr size_t kStackMax = 128u;
    uint32_t stack_parts[kStackMax + 1u];
    uint32_t stack_ranks[kStackMax];
    std::vector<uint32_t> heap_parts;
    std::vector<uint32_t> heap_ranks;

    uint32_t* parts = stack_parts;
    uint32_t* ranks = stack_ranks;
    if (n > kStackMax) {
        heap_parts.resize(n + 1u);
        heap_ranks.resize(n);
        parts = heap_parts.data();
        ranks = heap_ranks.data();
    }

    for (size_t i = 0u; i <= n; ++i) parts[i] = (uint32_t)i;
    size_t m = n; /* current number of pieces (parts has m + 1 entries) */

    auto pair_rank_at = [&](size_t idx) -> uint32_t {
        uint32_t r = UINT32_MAX;
        if (lookup_rank_sv(std::string_view(chunk.data() + parts[idx], parts[idx + 2u] - parts[idx]), r)) {
            return r;
        }
        return UINT32_MAX;
    };

    for (size_t i = 0u; i + 1u < m; ++i) {
        ranks[i] = pair_rank_at(i);
    }

    while (m > 1u) {
        uint32_t best_rank = UINT32_MAX;
        size_t   best_idx  = SIZE_MAX;
        for (size_t i = 0u; i + 1u < m; ++i) {
            if (ranks[i] < best_rank) {
                best_rank = ranks[i];
                best_idx  = i;
            }
        }
        if (best_idx == SIZE_MAX) break;

        /* Merge pieces best_idx and best_idx + 1 */
        const size_t parts_tail = m - (best_idx + 1u);
        std::memmove(parts + best_idx + 1u, parts + best_idx + 2u, parts_tail * sizeof(uint32_t));
        if (best_idx + 2u < m) {
            const size_t ranks_tail = (m - 1u) - (best_idx + 1u);
            std::memmove(ranks + best_idx, ranks + best_idx + 1u, ranks_tail * sizeof(uint32_t));
        }
        --m;

        if (best_idx > 0u) {
            ranks[best_idx - 1u] = pair_rank_at(best_idx - 1u);
        }
        if (best_idx + 1u < m) {
            ranks[best_idx] = pair_rank_at(best_idx);
        }
    }

    for (size_t i = 0u; i < m; ++i) {
        const std::string_view piece(chunk.data() + parts[i], parts[i + 1u] - parts[i]);
        uint32_t r = 0u;
        if (lookup_rank_sv(piece, r)) {
            out.push_back((int32_t)(num_special_tokens_ + r));
        } else {
            for (unsigned char b : piece) {
                out.push_back(byte_token_id_[b] >= 0 ? byte_token_id_[b] : id_unk);
            }
        }
    }
}

void M5Tokenizer::encode_bpe_chunk_cached(std::string_view chunk, std::vector<int32_t>& out) const {
    if (chunk.empty()) return;
    if (chunk.size() > BpePieceCache::MAX_KEY) {
        encode_bpe_chunk(chunk, out);
        return;
    }
    BpePieceCache& cache = tls_bpe_cache();
    const uint64_t h = hash_sv64(chunk.data(), chunk.size());
    BpePieceCacheEntry& e = cache.slots[(size_t)(h & BpePieceCache::MASK)];
    if (e.gen_id == cache_gen_id_ && e.hash64 == h && e.key_len == (uint8_t)chunk.size() &&
        std::memcmp(e.key, chunk.data(), chunk.size()) == 0) {
        out.insert(out.end(), e.toks, e.toks + e.n_toks);
        return;
    }

    const size_t before = out.size();
    encode_bpe_chunk(chunk, out);
    const size_t emitted = out.size() - before;
    if (emitted > 0u && emitted <= BpePieceCache::MAX_TOKS) {
        e.gen_id  = cache_gen_id_;
        e.hash64  = h;
        e.key_len = (uint8_t)chunk.size();
        e.n_toks  = (uint8_t)emitted;
        std::memcpy(e.key, chunk.data(), chunk.size());
        std::memcpy(e.toks, out.data() + before, emitted * sizeof(int32_t));
    }
}

std::vector<std::string_view> M5Tokenizer::pretokenize(std::string_view text) const {
    std::vector<std::string_view> pieces;
    size_t pos = 0u;
    const size_t n = text.size();
    while (pos < n) {
        size_t end = next_pretoken(text.data(), n, pos, right_group_digits_, allow_contractions_);
        if (end <= pos) end = pos + 1u;
        pieces.push_back(text.substr(pos, end - pos));
        pos = end;
    }
    return pieces;
}

bool M5Tokenizer::encode_plain_span_impl(std::string_view span, size_t max_tokens,
                                         bool allow_parallel, bool use_cache,
                                         std::vector<int32_t>& out) const {
    const char*  base = span.data();
    const size_t len  = span.size();
    if (len == 0u) return true;

    constexpr size_t kParallelMinBytes = 8192u;
    auto& pool = BpeThreadPool::instance();
    const uint32_t lanes = pool.num_lanes();

    const bool do_parallel =
        allow_parallel &&
        lanes > 1u &&
        len >= kParallelMinBytes &&
        (max_tokens == 0u || max_tokens >= 1024u) &&
        m5_parallel_bpe_enabled();

    if (!do_parallel) {
        size_t pos = 0u;
        while (pos < len) {
            if (max_tokens > 0u && out.size() >= max_tokens) return false;
            size_t end = next_pretoken(base, len, pos, right_group_digits_, allow_contractions_);
            if (end <= pos) end = pos + 1u;
            const std::string_view piece(base + pos, end - pos);
            if (use_cache) encode_bpe_chunk_cached(piece, out);
            else           encode_bpe_chunk(piece, out);
            if (max_tokens > 0u && out.size() > max_tokens) {
                out.resize(max_tokens);
                return false;
            }
            pos = end;
        }
        return true;
    }

    /* Path A: Find proven regex-invariant '\n' split boundaries so all worker threads
     * run BOTH pre-tokenization AND BPE encoding in parallel with zero piece-list alloc! */
    const uint32_t want_chunks = std::min<uint32_t>(lanes, (uint32_t)(len / 2048u));
    std::vector<size_t> cuts;
    cuts.reserve(want_chunks + 1u);
    cuts.push_back(0u);

    if (want_chunks >= 2u) {
        const size_t stride = len / want_chunks;
        for (uint32_t c = 1u; c < want_chunks; ++c) {
            const size_t target = (size_t)c * stride;
            const size_t lo_lim = cuts.back() + 512u;
            const size_t hi_lim = (len > 512u) ? (len - 512u) : 0u;
            if (target <= lo_lim || target >= hi_lim) continue;

            /* Search outward from target (up to +/- stride/2) for a proven-safe '\n' cut. */
            const size_t max_rad = std::min<size_t>(stride / 2u, 65536u);
            size_t found = 0u;
            for (size_t d = 0u; d <= max_rad; ++d) {
                if (target + d < hi_lim && is_proven_nl_split(base, target + d)) {
                    found = target + d;
                    break;
                }
                if (d > 0u && target >= d + lo_lim && is_proven_nl_split(base, target - d)) {
                    found = target - d;
                    break;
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
            auto& dst = chunk_outs[ci];
            dst.reserve(clen / 3u + 64u);
            size_t pos = 0u;
            while (pos < clen) {
                size_t end = next_pretoken(cptr, clen, pos, right_group_digits_, allow_contractions_);
                if (end <= pos) end = pos + 1u;
                const std::string_view piece(cptr + pos, end - pos);
                if (use_cache) encode_bpe_chunk_cached(piece, dst);
                else           encode_bpe_chunk(piece, dst);
                pos = end;
            }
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
                out.insert(out.end(), v.begin(), v.begin() + (std::ptrdiff_t)rem);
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
            size_t end = next_pretoken(base, len, pos, right_group_digits_, allow_contractions_);
            if (end <= pos) end = pos + 1u;
            pieces.emplace_back(base + pos, end - pos);
            pos = end;
        }
    }
    const size_t n_pieces = pieces.size();
    if (n_pieces < 512u) {
        for (const std::string_view piece : pieces) {
            if (max_tokens > 0u && out.size() >= max_tokens) return false;
            if (use_cache) encode_bpe_chunk_cached(piece, out);
            else           encode_bpe_chunk(piece, out);
            if (max_tokens > 0u && out.size() > max_tokens) {
                out.resize(max_tokens);
                return false;
            }
        }
        return true;
    }

    const uint32_t n_tasks = std::min<uint32_t>(lanes, (uint32_t)(n_pieces / 256u));
    std::vector<std::vector<int32_t>> task_outs(n_tasks);
    pool.run_parallel(n_tasks, [&](uint32_t ti) {
        const size_t p_beg = (n_pieces * (size_t)ti) / (size_t)n_tasks;
        const size_t p_end = (n_pieces * (size_t)(ti + 1u)) / (size_t)n_tasks;
        auto& dst = task_outs[ti];
        dst.reserve((p_end - p_beg) + 64u);
        for (size_t pi = p_beg; pi < p_end; ++pi) {
            if (use_cache) encode_bpe_chunk_cached(pieces[pi], dst);
            else           encode_bpe_chunk(pieces[pi], dst);
        }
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
            out.insert(out.end(), v.begin(), v.begin() + (std::ptrdiff_t)rem);
            return false;
        }
    }
    return false;
}

bool M5Tokenizer::encode_bounded_impl(std::string_view text, bool allow_special,
                                      size_t max_tokens, bool allow_parallel,
                                      bool use_cache, std::vector<int32_t>& out) const {
    if (!loaded_) return false;
    const size_t n = text.size();
    if (n == 0u) return true;

    if (!allow_special || special_sorted_.empty()) {
        return encode_plain_span_impl(text, max_tokens, allow_parallel, use_cache, out);
    }

    /* Split cleanly around special tokens (longest-first greedy match) using a 256-byte
     * first-byte filter so regex boundaries (\s+(?!\S), number grouping, etc.) match
     * tiktoken / mistral_common at full speed. */
    size_t i = 0u;
    size_t span_start = 0u;
    const char* raw = text.data();
    while (i < n) {
        if (!special_first_byte_[(uint8_t)raw[i]]) {
            ++i;
            continue;
        }
        int32_t sp_id  = -1;
        size_t  sp_len = 0u;
        for (const auto& sp : special_sorted_) {
            if (sp.first.size() <= n - i &&
                std::memcmp(raw + i, sp.first.data(), sp.first.size()) == 0) {
                sp_id  = sp.second;
                sp_len = sp.first.size();
                break;
            }
        }
        if (sp_len > 0u) {
            if (i > span_start &&
                !encode_plain_span_impl(text.substr(span_start, i - span_start),
                                        max_tokens, allow_parallel, use_cache, out)) {
                return false;
            }
            if (max_tokens > 0u && out.size() >= max_tokens) return false;
            out.push_back(sp_id);
            i += sp_len;
            span_start = i;
        } else {
            ++i;
        }
    }
    if (n > span_start &&
        !encode_plain_span_impl(text.substr(span_start, n - span_start),
                                max_tokens, allow_parallel, use_cache, out)) {
        return false;
    }
    return true;
}

bool M5Tokenizer::encode_bounded(std::string_view text, bool allow_special,
                                 size_t max_tokens, std::vector<int32_t>& out) const {
    return encode_bounded_impl(text, allow_special, max_tokens,
                               /*allow_parallel=*/true, /*use_cache=*/true, out);
}

std::vector<int32_t> M5Tokenizer::encode(std::string_view text, bool allow_special) const {
    std::vector<int32_t> ids;
    encode_bounded(text, allow_special, 0u, ids);
    return ids;
}

std::vector<int32_t> M5Tokenizer::encode_single_thread(std::string_view text, bool allow_special) const {
    std::vector<int32_t> ids;
    encode_bounded_impl(text, allow_special, 0u,
                        /*allow_parallel=*/false, /*use_cache=*/false, ids);
    return ids;
}

bool M5Tokenizer::encode_completion_bounded(std::string_view text, bool add_bos,
                                            size_t max_tokens, std::vector<int32_t>& out) const {
    if (!loaded_) return false;
    if (text.empty()) return true;
    std::string_view payload = text;
    if (add_bos && id_bos >= 0) {
        if (out.empty() || out.front() != id_bos) {
            if (max_tokens > 0u && out.size() >= max_tokens) return false;
            out.push_back(id_bos);
        }
        if (payload.size() >= 3u && std::memcmp(payload.data(), "<s>", 3u) == 0) {
            payload.remove_prefix(3u);
        }
        if (payload.empty()) return true;
    }
    return encode_bounded(payload, /*allow_special=*/false, max_tokens, out);
}

std::string M5Tokenizer::decode_token_bytes(int32_t token_id) const {
    if (token_id < 0 || (uint32_t)token_id >= id_to_bytes_.size()) return {};
    return id_to_bytes_[(size_t)token_id];
}

std::string M5Tokenizer::decode(const std::vector<int32_t>& token_ids, bool skip_special) const {
    std::string out;
    for (int32_t id : token_ids) {
        if (skip_special && is_control_token(id)) continue;
        out += decode_token_bytes(id);
    }
    return out;
}

bool M5Tokenizer::is_control_token(int32_t token_id) const {
    if (token_id < 0 || (uint32_t)token_id >= is_control_flag_.size()) return false;
    return is_control_flag_[(size_t)token_id] != 0u;
}

bool M5Tokenizer::is_special_token(int32_t token_id) const {
    return is_control_token(token_id);
}

RenderedChat M5Tokenizer::apply_chat_template(const std::vector<ChatMessage>& messages,
                                              const ChatTemplateOptions& opts,
                                              size_t max_tokens) const {
    RenderedChat rc{};
    if (!loaded_) return rc;

    auto emit_proto = [&](int32_t tid, std::string_view tag_text) -> bool {
        if (max_tokens > 0u && rc.token_ids.size() >= max_tokens) {
            rc.truncated_by_limit = true;
            return false;
        }
        rc.token_ids.push_back(tid);
        append_framed_segment(rc.rendered_bytes, 'P', tag_text);
        append_framed_segment(rc.visible_bytes,  'P', tag_text);
        rc.rendered_boundaries.push_back({(uint32_t)rc.rendered_bytes.size(), (uint32_t)rc.token_ids.size()});
        rc.visible_boundaries.push_back({(uint32_t)rc.visible_bytes.size(),   (uint32_t)rc.token_ids.size()});
        return true;
    };

    auto emit_data = [&](std::string_view text, bool in_visible) -> bool {
        if (text.empty()) return true;
        if (!encode_bounded(text, /*allow_special=*/false, max_tokens, rc.token_ids)) {
            rc.truncated_by_limit = true;
            return false;
        }
        append_framed_segment(rc.rendered_bytes, 'D', text);
        if (in_visible) {
            append_framed_segment(rc.visible_bytes, 'D', text);
        }
        rc.rendered_boundaries.push_back({(uint32_t)rc.rendered_bytes.size(), (uint32_t)rc.token_ids.size()});
        rc.visible_boundaries.push_back({(uint32_t)rc.visible_bytes.size(),   (uint32_t)rc.token_ids.size()});
        return true;
    };

    /* Resolve Mistral V15 [MODEL_SETTINGS] reasoning_effort via tekken.json model_settings_builder.
     * Official mistral-common V15 behavior:
     *   - ModelSettings.none() omits [MODEL_SETTINGS] completely.
     *   - When reasoning_effort is unset (enable_thinking == -1 with accepts_none == true, or
     *     enable_thinking == 1 with empty reasoning_effort), resolve to parsed default (e.g. "high").
     *   - When thinking is disabled (enable_thinking == 0, or reasoning_effort == "off"/"none"),
     *     emit "none" only if "none" is an allowed enum value in tekken.json; otherwise omit [MODEL_SETTINGS]. */
    auto allows_none_value = [&]() {
        return std::find(allowed_reasoning_efforts_.begin(),
                         allowed_reasoning_efforts_.end(),
                         "none") != allowed_reasoning_efforts_.end();
    };
    std::string resolved_effort;
    if (opts.enable_thinking == 0 || opts.reasoning_effort == "off" || opts.reasoning_effort == "none") {
        if (allows_none_value()) {
            resolved_effort = "none";
        }
    } else if (!opts.reasoning_effort.empty()) {
        resolved_effort = opts.reasoning_effort;
    } else if (opts.enable_thinking == 1) {
        resolved_effort = default_reasoning_effort_;
    } else if (reasoning_effort_accepts_none_ && !default_reasoning_effort_.empty()) {
        resolved_effort = default_reasoning_effort_;
    }

    /* BOS */
    if (!emit_proto(id_bos, "<s>")) return rc;

    /* Render conversation turns in exact Mistral V15 order:
     *   <s> [SYSTEM_PROMPT]...[/SYSTEM_PROMPT]
     *       [AVAILABLE_TOOLS]...[/AVAILABLE_TOOLS] [MODEL_SETTINGS]...[/MODEL_SETTINGS]
     *       [INST]...[/INST] ...
     * Tools and model settings attach directly before the first [INST] (UserMessagePosition.first). */
    bool emitted_tools_and_settings = false;
    for (size_t mi = 0u; mi < messages.size(); ++mi) {
        const ChatMessage& m = messages[mi];
        /* Never record a bare 1-token <s> (BOS) prefix checkpoint at mi == 0; only emit
         * meaningful turn/system boundaries after [SYSTEM_PROMPT]/[/INST]/</s>/[/TOOL_RESULTS]. */
        if (rc.token_ids.size() > 1u) {
            rc.turn_token_offsets.push_back((uint32_t)rc.token_ids.size());
            rc.turn_byte_offsets.push_back((uint32_t)rc.rendered_bytes.size());
            rc.turn_vis_offsets.push_back((uint32_t)rc.visible_bytes.size());
        }

        if (m.role == "system" || m.role == "developer") {
            if (!emit_proto(id_begin_system, "[SYSTEM_PROMPT]")) return rc;
            if (!emit_data(m.content, true)) return rc;
            if (!emit_proto(id_end_system, "[/SYSTEM_PROMPT]")) return rc;
        } else if (m.role == "user") {
            if (!emitted_tools_and_settings) {
                emitted_tools_and_settings = true;
                if (!opts.tools_json.empty()) {
                    std::string tools_arr = "[";
                    for (size_t i = 0u; i < opts.tools_json.size(); ++i) {
                        if (i > 0u) tools_arr += ", ";
                        tools_arr += format_m5_tool_spec_json(opts.tools_json[i]);
                    }
                    tools_arr += "]";
                    if (!emit_proto(id_begin_tools, "[AVAILABLE_TOOLS]")) return rc;
                    if (!emit_data(tools_arr, true)) return rc;
                    if (!emit_proto(id_end_tools, "[/AVAILABLE_TOOLS]")) return rc;
                }
                const bool emit_json_schema =
                    has_model_settings_json_schema_ && !opts.response_format_json_schema.empty();
                if (!resolved_effort.empty() || emit_json_schema) {
                    /* Match official mistral-common Python json.dumps(..., ensure_ascii=False) exact spacing:
                     *   {"reasoning_effort": "..."}
                     *   {"json_schema": {...}}
                     *   {"reasoning_effort": "...", "json_schema": {...}} */
                    std::string settings = "{";
                    bool first_setting = true;
                    if (!resolved_effort.empty()) {
                        settings += "\"reasoning_effort\": " + json_escape(resolved_effort);
                        first_setting = false;
                    }
                    if (emit_json_schema) {
                        if (!first_setting) settings += ", ";
                        JsonValue parsed_schema;
                        std::string schema_payload;
                        if (JsonParser::parse(opts.response_format_json_schema, parsed_schema)) {
                            schema_payload = parsed_schema.to_json(/*python_spacing=*/true);
                        } else {
                            schema_payload = opts.response_format_json_schema;
                        }
                        settings += "\"json_schema\": " + schema_payload;
                    }
                    settings += "}";
                    if (!emit_proto(id_begin_settings, "[MODEL_SETTINGS]")) return rc;
                    if (!emit_data(settings, true)) return rc;
                    if (!emit_proto(id_end_settings, "[/MODEL_SETTINGS]")) return rc;
                }
            }
            if (!emit_proto(id_begin_inst, "[INST]")) return rc;
            if (!m.parts.empty()) {
                for (const auto& part : m.parts) {
                    if (part.kind == ChatContentPart::Kind::IMAGE) {
                        ImageSpanPayload span = part.image;
                        span.meta.tok_offset  = (uint32_t)rc.token_ids.size();
                        const uint32_t n_rows = (span.meta.grid_h > 0u) ? span.meta.grid_h : 1u;
                        const uint32_t n_cols = (span.meta.grid_w > 0u) ? span.meta.grid_w : span.meta.tok_len;
                        for (uint32_t r = 0u; r < n_rows; ++r) {
                            for (uint32_t c = 0u; c < n_cols; ++c) {
                                if (!emit_proto(id_img, "[IMG]")) return rc;
                            }
                            if (r + 1u < n_rows) {
                                if (!emit_proto(id_img_break, "[IMG_BREAK]")) return rc;
                            } else {
                                if (!emit_proto(id_img_end, "[IMG_END]")) return rc;
                            }
                        }
                        rc.images.push_back(std::move(span));
                    } else {
                        if (!emit_data(part.text, true)) return rc;
                    }
                }
            } else {
                if (!emit_data(m.content, true)) return rc;
            }
            if (!emit_proto(id_end_inst, "[/INST]")) return rc;
        } else if (m.role == "assistant") {
            const bool has_nonempty_reasoning = m.has_reasoning && !m.reasoning_content.empty();
            if (opts.preserve_thinking && has_nonempty_reasoning) {
                if (!emit_proto(id_begin_think, "[THINK]")) return rc;
                if (!emit_data(m.reasoning_content, /*in_visible=*/true)) return rc;
                if (!emit_proto(id_end_think, "[/THINK]")) return rc;
            } else if (!opts.preserve_thinking && has_nonempty_reasoning) {
                /* Mark stripped historical reasoning in visible_bytes so preserve_thinking=false
                 * never aliases a cached hidden-reasoning Turn-1 KV state. */
                append_framed_segment(rc.visible_bytes, 'S', "");
                rc.visible_boundaries.push_back({(uint32_t)rc.visible_bytes.size(), (uint32_t)rc.token_ids.size()});
            }
            if (!m.content.empty()) {
                if (!emit_data(m.content, true)) return rc;
            } else if (!m.parts.empty()) {
                for (const auto& part : m.parts) {
                    if (part.kind == ChatContentPart::Kind::TEXT && !part.text.empty()) {
                        if (!emit_data(part.text, true)) return rc;
                    }
                }
            }
            /* Mistral V13/V15 tool calls omit deprecated [CALL_ID]: [TOOL_CALLS]name[ARGS]{...} */
            for (const auto& tc : m.tool_calls) {
                if (!emit_proto(id_tool_calls, "[TOOL_CALLS]")) return rc;
                if (!emit_data(tc.name, true)) return rc;
                if (!emit_proto(id_args, "[ARGS]")) return rc;
                if (!tc.raw_xml_override.empty()) {
                    const std::string args_payload = format_m5_tool_args_override_json(tc.raw_xml_override);
                    if (!emit_data(args_payload, true)) return rc;
                } else {
                    std::string args_json = "{";
                    for (size_t ai = 0u; ai < tc.arguments.size(); ++ai) {
                        if (ai > 0u) args_json += ", ";
                        args_json += json_escape(tc.arguments[ai].first) + ": " +
                                     format_m5_tool_arg_value_json(tc.arguments[ai].second);
                    }
                    args_json += "}";
                    if (!emit_data(args_json, true)) return rc;
                }
            }
            if (!emit_proto(id_eos, "</s>")) return rc;
        } else if (m.role == "tool") {
            /* Mistral V13/V15 tool results omit deprecated [CALL_ID]: [TOOL_RESULTS]content[/TOOL_RESULTS] */
            if (!emit_proto(id_begin_tool_res, "[TOOL_RESULTS]")) return rc;
            if (!emit_data(m.content, true)) return rc;
            if (!emit_proto(id_end_tool_res, "[/TOOL_RESULTS]")) return rc;
        }
    }

    rc.visible_prefix_before_gen = rc.visible_bytes;

    /* When thinking is explicitly disabled (enable_thinking == 0 or reasoning_effort == "off"/"none")
     * and the checkpoint's model_settings_builder does not define an explicit "none" effort enum value
     * (e.g. NemoChonk-Nano: values=["low","high","max"]), omitting [MODEL_SETTINGS] alone still leaves
     * the model emitting [THINK]... on generation. Prefilling an empty closed [THINK][/THINK] block
     * after [/INST] cleanly suppresses reasoning while leaving default/low/high/max prompts untouched.
     * Append to token_ids & rendered_bytes ONLY (never visible_bytes) so multi-turn visible-key
     * prefix-cache matching stays 100% aligned with completed assistant turns. */
    const bool explicit_disable_think =
        (opts.enable_thinking == 0 || opts.reasoning_effort == "off" || opts.reasoning_effort == "none");
    if (opts.add_generation_prompt && explicit_disable_think && resolved_effort.empty() &&
        !messages.empty() && messages.back().role != "assistant") {
        auto emit_think_ctrl = [&](int32_t tok_id, const char* label) -> bool {
            if (max_tokens > 0u && rc.token_ids.size() >= max_tokens) {
                rc.truncated_by_limit = true;
                return false;
            }
            rc.token_ids.push_back(tok_id);
            append_framed_segment(rc.rendered_bytes, 'P', label);
            rc.rendered_boundaries.push_back({(uint32_t)rc.rendered_bytes.size(), (uint32_t)rc.token_ids.size()});
            return true;
        };
        if (!emit_think_ctrl(id_begin_think, "[THINK]")) return rc;
        if (!emit_think_ctrl(id_end_think, "[/THINK]")) return rc;
    }

    /* Mistral V15 does NOT pre-append an open [THINK] (ID 34) after [/INST]; the model emits it itself. */
    rc.thinking_prefilled_open = false;

    return rc;
}

void M5Tokenizer::annotate_jinja_render(RenderedChat& rendered) const {
    bool in_think = false;
    rendered.turn_token_offsets.clear();
    for (uint32_t i = 0u; i < (uint32_t)rendered.token_ids.size(); ++i) {
        const int32_t t = rendered.token_ids[i];
        if (i > 1u && (t == id_begin_inst || t == id_begin_system || t == id_begin_tool_res)) {
            rendered.turn_token_offsets.push_back(i);
        }
        if (t == id_begin_think) in_think = true;
        else if (t == id_end_think) in_think = false;
    }
    rendered.thinking_prefilled_open = in_think;
}

std::string M5Tokenizer::build_completed_turn_visible_key(
    const std::string& visible_prefix_before_gen,
    const std::vector<int32_t>& generated_tokens,
    bool thinking_prefilled_open) const {
    std::string out = visible_prefix_before_gen;
    bool in_think = thinking_prefilled_open;
    bool in_tc = false;
    bool in_args = false;
    M5JsonScanState args_scan{};
    M5JsonScanState name_scan{};
    std::string visible_text;
    auto flush_visible = [&]() {
        if (!visible_text.empty()) {
            append_framed_segment(out, 'D', visible_text);
            visible_text.clear();
        }
    };
    auto in_open_json_str = [&]() -> bool {
        if (in_think || !in_tc) return false;
        return in_args ? args_scan.inside_object_string() : name_scan.inside_object_string();
    };
    for (int32_t tid : generated_tokens) {
        if (tid == id_eos) { break; }
        const bool is_structural_tok =
            is_control_token(tid) ||
            tid == id_begin_think ||
            tid == id_end_think   ||
            tid == id_tool_calls  ||
            tid == id_args        ||
            tid == id_call_id;
        if (in_open_json_str() && is_structural_tok &&
            tid != id_bos && tid != id_pad) {
            const std::string lit = json_escape_inner(decode_token_bytes(tid));
            visible_text += lit;
            (in_args ? args_scan : name_scan).feed(lit);
            continue;
        }
        if (tid == id_begin_think) {
            in_think = true;
            in_tc = false;
            in_args = false;
            args_scan.reset();
            name_scan.reset();
            continue;
        }
        if (tid == id_end_think) { in_think = false; continue; }
        if (!in_think && tid == id_tool_calls) {
            flush_visible();
            append_framed_segment(out, 'P', "[TOOL_CALLS]");
            in_tc = true;
            in_args = false;
            args_scan.reset();
            name_scan.reset();
            continue;
        }
        if (!in_think && tid == id_args) {
            flush_visible();
            append_framed_segment(out, 'P', "[ARGS]");
            if (in_tc) {
                in_args = true;
                args_scan.reset();
            }
            continue;
        }
        if (!in_think && !is_special_token(tid)) {
            const std::string piece = decode_token_bytes(tid);
            visible_text += piece;
            if (in_tc) {
                (in_args ? args_scan : name_scan).feed(piece);
            }
        }
    }
    flush_visible();
    append_framed_segment(out, 'P', "</s>");
    return out;
}

std::unique_ptr<SparklesStreamDecoder> M5Tokenizer::create_stream_decoder(
    const StreamDecoderOptions& opts) const {
    return std::make_unique<M5StreamDecoder>(this, opts);
}

} /* namespace sparkles */
