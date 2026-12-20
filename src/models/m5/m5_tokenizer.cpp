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
#include <climits>
#include <cstring>
#include <fstream>
#include <sstream>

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

/* Normalize a single tool-call argument value for Mistral V15 [ARGS] JSON replay.
 * - Valid RFC 8259 JSON values (objects, arrays, numbers, booleans, null, or already-quoted
 *   JSON string literals) are canonicalized with Python json.dumps(..., ensure_ascii=False)
 *   spacing (", " / ": "), full control-character escaping (\b,\f,\n,\r,\t,\u00xx), and
 *   unescaped non-ASCII UTF-8.
 * - Malformed, truncated, or bare unquoted non-JSON strings (including raw string values
 *   populated by OpenAI/Anthropic protocol adapters) are safely quoted via json_escape()
 *   so [ARGS] never emits broken unescaped JSON. */
std::string format_m5_tool_arg_value_json(std::string_view raw_val) {
    JsonValue parsed;
    if (JsonParser::parse(raw_val, parsed)) {
        return parsed.to_json(/*python_spacing=*/true);
    }
    return json_escape(raw_val);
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
            } else if (tool_stage_ == ToolStage::CALL_ID) {
                tool_call_id_buf_ += bytes;
            } else {
                tool_name_buf_ += bytes;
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

    void reset_tool_buffers() {
        tool_stage_ = ToolStage::NAME;
        tool_name_buf_.clear();
        tool_call_id_buf_.clear();
        tool_args_buf_.clear();
        tool_raw_buf_.clear();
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
    std::vector<CompletedToolCall>  completed_calls_;
};

} /* anonymous namespace */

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

void M5Tokenizer::encode_bpe_chunk(std::string_view chunk, std::vector<int32_t>& out) const {
    if (chunk.empty()) return;

    /* Fast path: exact match in vocabulary */
    {
        auto it = bytes_to_rank_.find(std::string(chunk));
        if (it != bytes_to_rank_.end()) {
            out.push_back((int32_t)(num_special_tokens_ + it->second));
            return;
        }
    }

    /* Standard lowest-rank adjacent pair BPE merge (Tiktoken/Tekken exact algorithm). */
    std::vector<size_t> parts;
    parts.reserve(chunk.size() + 1u);
    for (size_t i = 0u; i <= chunk.size(); ++i) parts.push_back(i);

    std::string pair_buf;
    while (parts.size() > 2u) {
        uint32_t best_rank = UINT32_MAX;
        size_t   best_idx  = SIZE_MAX;
        for (size_t i = 0u; i + 2u < parts.size(); ++i) {
            pair_buf.assign(chunk.data() + parts[i], parts[i + 2u] - parts[i]);
            auto it = bytes_to_rank_.find(pair_buf);
            if (it != bytes_to_rank_.end() && it->second < best_rank) {
                best_rank = it->second;
                best_idx  = i;
            }
        }
        if (best_idx == SIZE_MAX) break;
        parts.erase(parts.begin() + (std::ptrdiff_t)(best_idx + 1u));
    }

    for (size_t i = 0u; i + 1u < parts.size(); ++i) {
        pair_buf.assign(chunk.data() + parts[i], parts[i + 1u] - parts[i]);
        auto it = bytes_to_rank_.find(pair_buf);
        if (it != bytes_to_rank_.end()) {
            out.push_back((int32_t)(num_special_tokens_ + it->second));
        } else {
            for (unsigned char b : pair_buf) {
                out.push_back(byte_token_id_[b] >= 0 ? byte_token_id_[b] : id_unk);
            }
        }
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

bool M5Tokenizer::encode_bounded(std::string_view text, bool allow_special,
                                 size_t max_tokens, std::vector<int32_t>& out) const {
    if (!loaded_) return false;
    const size_t n = text.size();
    size_t i = 0u;

    auto encode_plain_span = [&](size_t span_begin, size_t span_end) -> bool {
        const char* base = text.data() + span_begin;
        const size_t len = span_end - span_begin;
        size_t pos = 0u;
        while (pos < len) {
            if (max_tokens > 0u && out.size() >= max_tokens) return false;
            size_t end = next_pretoken(base, len, pos, right_group_digits_, allow_contractions_);
            if (end <= pos) end = pos + 1u;
            encode_bpe_chunk(std::string_view(base + pos, end - pos), out);
            if (max_tokens > 0u && out.size() > max_tokens) {
                out.resize(max_tokens);
                return false;
            }
            pos = end;
        }
        return true;
    };

    if (!allow_special || special_sorted_.empty()) {
        return encode_plain_span(0u, n);
    }

    /* Split cleanly around special tokens (longest-first greedy match) so regex
     * boundaries (\s+(?!\S), number grouping, etc.) match tiktoken / mistral_common. */
    size_t span_start = 0u;
    while (i < n) {
        int32_t sp_id  = -1;
        size_t  sp_len = 0u;
        for (const auto& sp : special_sorted_) {
            if (sp.first.size() <= n - i &&
                std::memcmp(text.data() + i, sp.first.data(), sp.first.size()) == 0) {
                sp_id  = sp.second;
                sp_len = sp.first.size();
                break;
            }
        }
        if (sp_len > 0u) {
            if (i > span_start && !encode_plain_span(span_start, i)) return false;
            if (max_tokens > 0u && out.size() >= max_tokens) return false;
            out.push_back(sp_id);
            i += sp_len;
            span_start = i;
        } else {
            ++i;
        }
    }
    if (n > span_start && !encode_plain_span(span_start, n)) return false;
    return true;
}

std::vector<int32_t> M5Tokenizer::encode(std::string_view text, bool allow_special) const {
    std::vector<int32_t> ids;
    encode_bounded(text, allow_special, 0u, ids);
    return ids;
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
                if (!resolved_effort.empty()) {
                    /* Match Python json.dumps(..., ensure_ascii=False) exact spacing: {"reasoning_effort": "..."} */
                    std::string settings = "{\"reasoning_effort\": " + json_escape(resolved_effort) + "}";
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
    std::string visible_text;
    auto flush_visible = [&]() {
        if (!visible_text.empty()) {
            append_framed_segment(out, 'D', visible_text);
            visible_text.clear();
        }
    };
    for (int32_t tid : generated_tokens) {
        if (tid == id_begin_think) { in_think = true; continue; }
        if (tid == id_end_think)   { in_think = false; continue; }
        if (tid == id_eos)         { break; }
        if (!in_think && tid == id_tool_calls) {
            flush_visible();
            append_framed_segment(out, 'P', "[TOOL_CALLS]");
            continue;
        }
        if (!in_think && tid == id_args) {
            flush_visible();
            append_framed_segment(out, 'P', "[ARGS]");
            continue;
        }
        if (!in_think && !is_special_token(tid)) {
            visible_text += decode_token_bytes(tid);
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
