/*
 * Pure C++17 ByteLevel BPE Tokenizer (o200k Unicode 16.0 pre-tokenizer,
 * 202,048 vocab), Muse-Glimmer-1.5 Chat Protocol Renderer, and Multi-Recipient
 * Streaming Reasoning / ATEM Tool-Call Decoder.
 *
 * Uses a linear O(N) streaming JSON cursor (no DOM node limit) so the full
 * 200K-vocab + 440K-merge + 2K-special tokenizer.json loads quickly on CPU.
 */

#include "glimmer_tokenizer.h"
#include "glimmer_unicode_tables.h"
#include "sparkles_json.h"

#include <sys/stat.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <unordered_set>

namespace sparkles {
namespace {

using namespace glimmer_unicode;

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

inline uint64_t fnv1a_64(const void* data, size_t len) {
    const uint8_t* p = (const uint8_t*)data;
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0u; i < len; ++i) {
        h ^= (uint64_t)p[i];
        h *= 1099511628211ULL;
    }
    return h ? h : 1ULL;
}

inline uint64_t mix_pair_hash(uint64_t key) {
    key ^= key >> 33;
    key *= 0xff51afd7ed558ccdULL;
    key ^= key >> 33;
    key *= 0xc4ceb9fe1a85ec53ULL;
    key ^= key >> 33;
    return key;
}

/* Linear streaming JSON cursor (handles > 1M entries without building a DOM). */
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

    char peek() {
        ws();
        return (p < s.size()) ? s[p] : '\0';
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

/* GPT-2 / HF ByteLevel unicode -> raw byte decoder. */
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

/* ============================================================================
 * Exact Muse-Glimmer o200k Unicode 16.0 Pre-Tokenizer
 *
 * Pattern from tokenizer.json:
 *   1) [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?
 *   2) [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?
 *   3) \p{N}{1,3}
 *   4)  ?[^\s\p{L}\p{N}]+[\r\n/]*
 *   5) \s*[\r\n]+
 *   6) \s+(?!\S)
 *   7) \s+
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

/* Matches (?i:'s|'t|'re|'ve|'m|'ll|'d), including Unicode simple case-fold U+017F (ſ) -> 's'. */
inline size_t match_optional_contraction(const char* s, size_t n, size_t pos) {
    if (pos + 1u >= n || s[pos] != '\'') return pos;
    const uint8_t b1 = (uint8_t)s[pos + 1u];
    if (b1 < 0x80u) {
        const char c1 = ascii_lower_ch((char)b1);
        if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return pos + 2u;
        if (pos + 2u < n) {
            const char c2 = ascii_lower_ch(s[pos + 2u]);
            if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
                return pos + 3u;
            }
        }
    } else if (pos + 2u < n && b1 == 0xC5u && (uint8_t)s[pos + 2u] == 0xBFu) {
        /* U+017F LATIN SMALL LETTER LONG S folds to 's' under (?i:...) */
        return pos + 3u;
    }
    return pos;
}

size_t match_ulmom_star_llmom_plus(const char* s, size_t n, size_t start) {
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
    if (p > llmom_start) return match_optional_contraction(s, n, p);
    if (last_llmom_end > start) return match_optional_contraction(s, n, last_llmom_end);
    return 0u;
}

size_t match_ulmom_plus_llmom_star(const char* s, size_t n, size_t start) {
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
    return match_optional_contraction(s, n, p);
}

size_t next_pretoken(const char* s, size_t n, size_t pos) {
    if (pos >= n) return n;

    uint32_t cp0 = 0u;
    const size_t len0 = decode_utf8_cp(s, n, pos, cp0);
    const bool l0 = is_L(cp0);
    const bool n0 = !l0 && is_N(cp0);
    const bool opt_prefix_ok = (cp0 != '\r' && cp0 != '\n' && !l0 && !n0);

    /* Branch 1 */
    if (opt_prefix_ok && pos + len0 < n) {
        const size_t e = match_ulmom_star_llmom_plus(s, n, pos + len0);
        if (e > 0u) return e;
    }
    {
        const size_t e = match_ulmom_star_llmom_plus(s, n, pos);
        if (e > 0u) return e;
    }

    /* Branch 2 */
    if (opt_prefix_ok && pos + len0 < n) {
        const size_t e = match_ulmom_plus_llmom_star(s, n, pos + len0);
        if (e > 0u) return e;
    }
    {
        const size_t e = match_ulmom_plus_llmom_star(s, n, pos);
        if (e > 0u) return e;
    }

    /* Branch 3: \p{N}{1,3} */
    if (n0) {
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

/* ============================================================================
 * Chat Template Helpers (Exact parity with Muse-Glimmer chat_template.jinja)
 * ============================================================================ */

void append_framed_segment(std::string& dst, char tag, std::string_view payload) {
    dst.push_back(tag);
    dst += std::to_string(payload.size());
    dst.push_back(':');
    dst.append(payload.data(), payload.size());
    dst.push_back(';');
}

std::string replace_all(std::string_view src, std::string_view from, std::string_view to) {
    if (from.empty()) return std::string(src);
    std::string out;
    out.reserve(src.size());
    size_t pos = 0u;
    while (pos < src.size()) {
        const size_t f = src.find(from, pos);
        if (f == std::string_view::npos) {
            out.append(src.data() + pos, src.size() - pos);
            break;
        }
        out.append(src.data() + pos, f - pos);
        out.append(to.data(), to.size());
        pos = f + from.size();
    }
    return out;
}

std::string glimmer_esc(std::string_view s) {
    std::string out = replace_all(s, "<|", "< |");
    out = replace_all(out, "<image>", "< image>");
    out = replace_all(out, "<video>", "< video>");
    return out;
}

std::string glimmer_esc_header(std::string_view s) {
    std::string out = glimmer_esc(s);
    for (char& c : out) {
        if (c == '\r' || c == '\n') c = ' ';
    }
    return out;
}

std::string glimmer_esc_attr(std::string_view s) {
    std::string h = glimmer_esc_header(s);
    std::string out;
    out.reserve(h.size() + 8u);
    for (char c : h) {
        switch (c) {
            case '&':  out += "&amp;";  break;
            case '"':  out += "&quot;"; break;
            case '\'': out += "&#39;";  break;
            case '<':  out += "&lt;";   break;
            case '>':  out += "&gt;";   break;
            default:   out.push_back(c); break;
        }
    }
    return out;
}

std::string unescape_xml_attr(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    size_t i = 0u;
    const size_t n = s.size();
    while (i < n) {
        if (s[i] == '&') {
            if (s.compare(i, 4u, "&lt;") == 0)       { out.push_back('<');  i += 4u; continue; }
            if (s.compare(i, 4u, "&gt;") == 0)       { out.push_back('>');  i += 4u; continue; }
            if (s.compare(i, 6u, "&quot;") == 0)     { out.push_back('"');  i += 6u; continue; }
            if (s.compare(i, 5u, "&#39;") == 0)      { out.push_back('\''); i += 5u; continue; }
            if (s.compare(i, 6u, "&apos;") == 0)     { out.push_back('\''); i += 6u; continue; }
            if (s.compare(i, 5u, "&amp;") == 0)      { out.push_back('&');  i += 5u; continue; }
        }
        out.push_back(s[i++]);
    }
    return out;
}

std::string replace_reasoning_effort_terms(std::string_view s) {
    std::string out = replace_all(s, "Reasoning effort", "Reasoning strength");
    out = replace_all(out, "Reasoning Effort", "Reasoning Strength");
    out = replace_all(out, "reasoning effort", "reasoning strength");
    out = replace_all(out, "REASONING EFFORT", "REASONING STRENGTH");
    return out;
}

bool contains_ascii_ci(std::string_view haystack, std::string_view needle_lower) {
    if (needle_lower.empty()) return true;
    if (haystack.size() < needle_lower.size()) return false;
    const size_t limit = haystack.size() - needle_lower.size();
    for (size_t i = 0u; i <= limit; ++i) {
        bool ok = true;
        for (size_t j = 0u; j < needle_lower.size(); ++j) {
            if (ascii_lower_ch(haystack[i + j]) != needle_lower[j]) {
                ok = false;
                break;
            }
        }
        if (ok) return true;
    }
    return false;
}

std::string trim_ascii_ws(std::string_view s) {
    size_t a = 0u;
    size_t b = s.size();
    while (a < b && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) ++a;
    while (b > a && (s[b - 1u] == ' ' || s[b - 1u] == '\t' || s[b - 1u] == '\r' || s[b - 1u] == '\n')) --b;
    return std::string(s.substr(a, b - a));
}

/* Format one function schema line matching chat_template.jinja fn_line(). */
std::string render_fn_line(const std::string& name, const JsonValue& fn, bool deferred) {
    const std::string desc_raw = fn.str_or("description", "");
    if (deferred) {
        const std::string desc = desc_raw + " [deferred: use tool_search to load full schema]";
        return "\n{\"name\": " + glimmer_esc(json_escape(name)) +
               ", \"description\": " + glimmer_esc(json_escape(desc)) +
               ", \"defer_loading\": true}";
    }
    std::string p_str;
    const JsonValue* pv = fn.get("parameters");
    if (!pv || !pv->is_object() || pv->obj.empty()) {
        p_str = "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}";
    } else if (!pv->get("additionalProperties")) {
        p_str = pv->to_json(/*python_spacing=*/true);
        if (!p_str.empty() && p_str.back() == '}') {
            p_str.pop_back();
            p_str += ", \"additionalProperties\": false}";
        }
    } else {
        p_str = pv->to_json(/*python_spacing=*/true);
    }
    return "\n{\"name\": " + glimmer_esc(json_escape(name)) +
           ", \"description\": " + glimmer_esc(json_escape(desc_raw)) +
           ", \"parameters\": " + glimmer_esc(p_str) + "}";
}

std::string render_tool_defs(const std::vector<JsonValue>& tools) {
    std::string out;
    out += "In this environment you have access to a set of tools you can use to answer the user's question.\n\n";
    out += "You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n";
    out += "<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n";
    out += "<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n";
    out += "</atem:invoke>\n</atem:function_calls>\n\n";
    out += "String and scalar parameters should be specified as is, while lists and objects should use JSON format. "
           "Note that spaces for string values are not stripped. The output is not expected to be valid XML and is "
           "parsed with regular expressions.\n";
    out += "Here are the functions available in JSONSchema format:\n";

    std::string td_meta;
    std::string td_fns;
    bool td_loose = false;

    for (const auto& tool : tools) {
        if (!tool.is_object()) continue;
        if (tool.str_or("type", "") == "namespace") {
            const bool ns_deferred = tool.bool_or("defer_loading", false);
            std::string ns_desc = tool.str_or("description", "");
            const std::string ns_name = tool.str_or("name", "");
            const JsonValue* members_v = tool.get("tools");
            const std::vector<JsonValue> empty_arr;
            const auto& members = (members_v && members_v->is_array()) ? members_v->arr : empty_arr;

            bool flags_t = false;
            bool flags_f = false;
            for (const auto& m : members) {
                const JsonValue* mfn_p = m.get("function");
                const JsonValue& mfn = (mfn_p && mfn_p->is_object()) ? *mfn_p : m;
                const JsonValue* dv = mfn.get("defer_loading");
                const bool is_explicit_false = (dv && dv->is_bool() && !dv->bval);
                flags_t = flags_t || !is_explicit_false;
                flags_f = flags_f || is_explicit_false;
            }
            if (ns_deferred) {
                ns_desc = (!ns_desc.empty() ? (ns_desc + " ") : "") +
                          "[deferred: use tool_search to discover functions]";
            }
            td_meta += "\n{\"name\": " + glimmer_esc(json_escape(ns_name)) +
                       ", \"description\": " + glimmer_esc(json_escape(ns_desc)) +
                       (ns_deferred ? ", \"has_deferred_functions\": true}" : "}");
            for (const auto& m : members) {
                const JsonValue* mfn_p = m.get("function");
                const JsonValue& mfn = (mfn_p && mfn_p->is_object()) ? *mfn_p : m;
                const JsonValue* dv = mfn.get("defer_loading");
                const bool is_explicit_false = (dv && dv->is_bool() && !dv->bval);
                const bool is_explicit_true  = (dv && dv->is_bool() && dv->bval);
                const bool eager = flags_t && flags_f && is_explicit_false;
                if (!ns_deferred || eager) {
                    const bool fn_deferred = ns_deferred ? (!eager) : is_explicit_true;
                    td_fns += render_fn_line(ns_name + "." + mfn.str_or("name", ""), mfn, fn_deferred);
                }
            }
        } else {
            const JsonValue* fn_p = tool.get("function");
            const JsonValue& fn = (fn_p && fn_p->is_object()) ? *fn_p : tool;
            if (!td_loose) {
                td_meta += "\n{\"name\": \"\", \"description\": \"\"}";
                td_loose = true;
            }
            const bool fn_deferred = fn.bool_or("defer_loading", false);
            td_fns += render_fn_line(fn.str_or("name", ""), fn, fn_deferred);
        }
    }

    out += "// Tool metadata" + td_meta + "\n// Function schemas" + td_fns;
    out += "\n\n";
    out += "Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call "
           "as its own message (one tool call per message) in consecutive messages, as shown below:\n";
    out += "(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather "
           "than `example_tool_name_1.example_function_name_1`)\n\n";
    out += "to=example_tool_name_1.example_function_name_1\n\n";
    out += "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n";
    out += "<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n";
    out += "</atem:invoke>\n</atem:function_calls>\n\n";
    out += "to=example_tool_name_2.example_function_name_2\n\n";
    out += "<atem:function_calls>\n<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n";
    out += "<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\n"
           "that can span\n\"multiple\" lines\n</atem:parameter>\n";
    out += "<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n";
    out += "</atem:invoke>\n</atem:function_calls>\n\n";
    out += "Tool Use Constraints:\n";
    out += "You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them "
           "across separate messages in the same assistant turn, one per message.";
    return out;
}

std::string render_valid_recipients(const std::vector<JsonValue>& tools) {
    std::string out;
    std::vector<std::string> recipients;
    out += "Use the appropriate recipient for each message:\n\n";
    recipients.push_back("\"self\"");
    out += "- \"self\": private reasoning and tool planning.\n";
    recipients.push_back("\"commentary\"");
    out += "- \"commentary\": user-visible intermediate updates while the assistant will continue working, "
           "including messages sent to the user before or between tool calls.\n";

    if (!tools.empty()) {
        bool have_first = false;
        std::vector<std::string> names;
        for (const auto& tool : tools) {
            if (!tool.is_object()) continue;
            if (tool.str_or("type", "") == "namespace") {
                names.push_back(tool.str_or("name", "") + ".*");
            } else if (!have_first) {
                const JsonValue* fn_p = tool.get("function");
                const JsonValue& fn = (fn_p && fn_p->is_object()) ? *fn_p : tool;
                have_first = true;
                names.push_back("[func_name] (e.g., " + fn.str_or("name", "") + ")");
            }
        }
        /* UTF-8 byte order matches Unicode code-point order. */
        std::sort(names.begin(), names.end());
        names.erase(std::unique(names.begin(), names.end()), names.end());
        for (const auto& nm : names) {
            recipients.push_back("\"" + glimmer_esc_header(nm) + "\"");
        }
        out += "- \"tool\" or \"[tool name]\": the name of the tool to call.\n";
    }

    recipients.push_back("\"user\"");
    out += "- \"user\": messages that end the assistant turn, such as a completed response or clarification "
           "question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n";
    out += "\n# Valid recipients: ";
    for (size_t i = 0u; i < recipients.size(); ++i) {
        if (i > 0u) out += ", ";
        out += recipients[i];
    }
    out += ".";
    return out;
}

std::string render_atem_call(const ChatToolCall& tc) {
    std::string out = "<atem:function_calls>\n<atem:invoke name=\"";
    out += glimmer_esc_attr(tc.name);
    out += "\">\n";
    for (const auto& kv : tc.arguments) {
        out += "<atem:parameter name=\"";
        out += glimmer_esc_attr(kv.first);
        out += "\">";
        out += glimmer_esc(kv.second);
        out += "</atem:parameter>\n";
    }
    out += "</atem:invoke>\n</atem:function_calls>";
    return out;
}

/* ============================================================================
 * Glimmer Multi-Recipient Streaming UTF-8 / Reasoning / ATEM Tool Decoder
 * ============================================================================ */

std::string extract_valid_utf8(std::string& pending, bool force_eof) {
    std::string ready;
    size_t i = 0u;
    const size_t n = pending.size();
    while (i < n) {
        const size_t slen = utf8_valid_seq_len(pending, i);
        if (slen > 0u) {
            ready.append(pending.data() + i, slen);
            i += slen;
        } else {
            const uint8_t b0 = (uint8_t)pending[i];
            size_t expected = 1u;
            if (b0 >= 0xC2u && b0 <= 0xDFu) expected = 2u;
            else if (b0 >= 0xE0u && b0 <= 0xEFu) expected = 3u;
            else if (b0 >= 0xF0u && b0 <= 0xF4u) expected = 4u;
            if (!force_eof && expected > 1u && i + expected > n) {
                break;
            }
            ready += "\xEF\xBF\xBD";
            ++i;
        }
    }
    pending.erase(0u, i);
    return ready;
}

bool has_outer_ws(std::string_view s) {
    if (s.empty()) return false;
    auto is_ws = [](char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n'; };
    return is_ws(s.front()) || is_ws(s.back());
}

std::string decode_typed_atem_param_json(const std::string& raw, const std::string& schema_type) {
    if (schema_type == "string") return json_escape(raw);

    if (schema_type == "boolean") {
        const std::string lit = trim_ascii_ws(raw);
        if (lit == "True" || lit == "true")   return "true";
        if (lit == "False" || lit == "false") return "false";
        return json_escape(raw);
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
    if (schema_type == "number") return (jv.type == JsonValue::NUMBER) ? jv.to_json(false) : json_escape(raw);
    if (schema_type == "object") return (jv.type == JsonValue::OBJECT) ? jv.to_json(false) : json_escape(raw);
    if (schema_type == "array")  return (jv.type == JsonValue::ARRAY)  ? jv.to_json(false) : json_escape(raw);
    if (schema_type == "null")   return (jv.type == JsonValue::NUL)    ? "null" : json_escape(raw);

    /* Untyped fallback: preserve string values verbatim (including outer whitespace and literal quotes);
     * parse JSON objects/arrays and unpadded boolean/null/numeric scalars. */
    if (jv.type == JsonValue::OBJECT || jv.type == JsonValue::ARRAY) {
        return jv.to_json(false);
    }
    if (!has_outer_ws(raw) &&
        (jv.type == JsonValue::BOOL || jv.type == JsonValue::NUL || jv.type == JsonValue::NUMBER)) {
        return jv.to_json(false);
    }
    return json_escape(raw);
}

/* Parse recipient name from header string like " to=self", "assistant to=user", " to=get_weather". */
std::string parse_recipient_from_header(std::string_view hdr) {
    const size_t pos = hdr.find("to=");
    if (pos == std::string_view::npos) return {};
    return trim_ascii_ws(hdr.substr(pos + 3u));
}

/* Check whether an initial buffered prefix could still become a Glimmer recipient header
 * (` to=...`, `to=...`, or `assistant to=...`) before `<|message|>` arrives. */
bool is_plausible_initial_header(std::string_view buf) {
    if (buf.size() > 160u) return false;
    for (char c : buf) {
        if (c == '\r' || c == '\n') return false;
    }
    size_t i = 0u;
    while (i < buf.size() && buf[i] == ' ') ++i;
    std::string_view rest = buf.substr(i);
    if (rest.empty()) return true;

    auto is_prefix_or_starts = [](std::string_view text, std::string_view pfx) {
        if (text.size() <= pfx.size()) return pfx.compare(0u, text.size(), text) == 0;
        return text.compare(0u, pfx.size(), pfx) == 0;
    };
    return is_prefix_or_starts(rest, "to=") || is_prefix_or_starts(rest, "assistant to=");
}

class GlimmerStreamDecoder final : public SparklesStreamDecoder {
public:
    GlimmerStreamDecoder(const GlimmerTokenizer* tok, const StreamDecoderOptions& opts)
        : tok_(tok), opts_(opts) {
        for (const auto& s : opts_.stop_seqs) {
            if (s.size() > max_stop_len_) max_stop_len_ = s.size();
        }
        if (opts_.start_in_think && opts_.split_think) {
            state_ = State::THINK;
        }
    }

    StreamDelta push_token(int32_t token_id) override {
        StreamDelta d{};
        if (stopped_) {
            d.hit_stop = hit_stop_;
            return d;
        }

        /* End of turn / end of text */
        if (token_id == tok_->id_eot || token_id == tok_->id_eos) {
            close_current_segment(d, /*flush_stop_hold=*/true);
            stopped_ = true;
            return d;
        }

        /* Start of new assistant sub-message */
        if (token_id == tok_->id_start) {
            close_current_segment(d, /*flush_stop_hold=*/true);
            state_ = State::HEADER;
            header_buf_.clear();
            return d;
        }

        /* End of header -> begin message body */
        if (token_id == tok_->id_message) {
            if (state_ == State::HEADER || state_ == State::INITIAL_DETECT) {
                enter_recipient_body(parse_recipient_from_header(header_buf_));
                header_buf_.clear();
            }
            return d;
        }

        /* End of sub-message (e.g., end of to=self, to=commentary, or to=<tool>) */
        if (token_id == tok_->id_eom) {
            close_current_segment(d, /*flush_stop_hold=*/true);
            state_ = State::AWAIT_START;
            header_buf_.clear();
            return d;
        }

        if (opts_.skip_special_in_text && tok_->is_special_token(token_id)) {
            return d;
        }

        const std::string bytes = tok_->decode_token_bytes(token_id);
        if (bytes.empty()) return d;

        if (state_ == State::AWAIT_START) {
            /* Graceful fallback if a new sub-message starts without <|start|> */
            state_ = State::INITIAL_DETECT;
            header_buf_.clear();
        }

        if (state_ == State::INITIAL_DETECT) {
            header_buf_ += bytes;
            if (!is_plausible_initial_header(header_buf_)) {
                /* Prompt already prefilled `<|start|>assistant to=user<|message|>` or raw text. */
                state_ = State::CONTENT;
                utf8_pending_ += header_buf_;
                header_buf_.clear();
                flush_utf8_content(d, /*force_eof=*/false);
            }
            return d;
        }

        if (state_ == State::HEADER) {
            header_buf_ += bytes;
            return d;
        }

        if (state_ == State::TOOL_BODY) {
            tool_buf_ += bytes;
            return d;
        }

        if (state_ == State::THINK) {
            utf8_pending_ += bytes;
            d.reasoning += extract_valid_utf8(utf8_pending_, /*force_eof=*/false);
            return d;
        }

        /* State::CONTENT */
        utf8_pending_ += bytes;
        flush_utf8_content(d, /*force_eof=*/false);
        return d;
    }

    StreamDelta finish() override {
        StreamDelta d{};
        if (stopped_) {
            d.hit_stop = hit_stop_;
            return d;
        }
        if (state_ == State::INITIAL_DETECT && !header_buf_.empty()) {
            state_ = State::CONTENT;
            utf8_pending_ += header_buf_;
            header_buf_.clear();
        }
        close_current_segment(d, /*flush_stop_hold=*/true);
        return d;
    }

    bool has_tool_calls() const override { return !completed_calls_.empty(); }
    bool has_tool_error() const override { return !tool_error_.empty(); }
    const std::string& tool_error() const override { return tool_error_; }
    const std::vector<CompletedToolCall>& completed_tool_calls() const override {
        return completed_calls_;
    }

private:
    enum class State : uint8_t {
        INITIAL_DETECT = 0,
        AWAIT_START,
        HEADER,
        THINK,
        CONTENT,
        TOOL_BODY
    };

    void enter_recipient_body(const std::string& recipient) {
        current_recipient_ = recipient;
        if (recipient == "self") {
            state_ = opts_.split_think ? State::THINK : State::CONTENT;
        } else if (recipient.empty() || recipient == "user" || recipient == "commentary") {
            state_ = State::CONTENT;
        } else {
            if (opts_.parse_tool_calls) {
                state_ = State::TOOL_BODY;
                tool_buf_.clear();
            } else {
                state_ = State::CONTENT;
            }
        }
    }

    void close_current_segment(StreamDelta& d, bool flush_stop_hold) {
        if (state_ == State::THINK) {
            if (!utf8_pending_.empty()) {
                d.reasoning += extract_valid_utf8(utf8_pending_, /*force_eof=*/true);
            }
        } else if (state_ == State::CONTENT) {
            flush_utf8_content(d, /*force_eof=*/true);
            if (flush_stop_hold && !stop_hold_.empty() && !hit_stop_) {
                d.content += stop_hold_;
                stop_hold_.clear();
            }
        } else if (state_ == State::TOOL_BODY) {
            if (!tool_buf_.empty()) {
                finalize_atem_tool_calls(d);
                tool_buf_.clear();
            }
        }
    }

    void flush_utf8_content(StreamDelta& d, bool force_eof) {
        if (utf8_pending_.empty()) return;
        const std::string piece = extract_valid_utf8(utf8_pending_, force_eof);
        if (piece.empty()) return;
        apply_stop_filter(piece, d);
    }

    void apply_stop_filter(const std::string& piece, StreamDelta& d) {
        if (opts_.stop_seqs.empty()) {
            d.content += piece;
            return;
        }
        stop_hold_ += piece;
        size_t best_pos = std::string::npos;
        for (const auto& s : opts_.stop_seqs) {
            if (s.empty()) continue;
            const size_t pos = stop_hold_.find(s);
            if (pos != std::string::npos && (best_pos == std::string::npos || pos < best_pos)) {
                best_pos = pos;
            }
        }
        if (best_pos != std::string::npos) {
            d.content.append(stop_hold_, 0u, best_pos);
            stop_hold_.clear();
            hit_stop_ = true;
            stopped_  = true;
            d.hit_stop = true;
            return;
        }
        const size_t keep = (max_stop_len_ > 1u) ? (max_stop_len_ - 1u) : 0u;
        if (stop_hold_.size() > keep) {
            size_t emit_n = stop_hold_.size() - keep;
            /* Never split a multi-byte UTF-8 sequence at emit_n */
            while (emit_n > 0u && (((uint8_t)stop_hold_[emit_n] & 0xC0u) == 0x80u)) --emit_n;
            if (emit_n > 0u) {
                d.content.append(stop_hold_, 0u, emit_n);
                stop_hold_.erase(0u, emit_n);
            }
        }
    }

    std::string lookup_param_type(const std::string& fn, const std::string& key) const {
        auto fit = opts_.tool_param_types.find(fn);
        if (fit == opts_.tool_param_types.end()) return {};
        auto kit = fit->second.find(key);
        if (kit == fit->second.end()) return {};
        return kit->second;
    }

    /* Extract attribute value `name="..."` or `name='...'` from an ATEM open tag. */
    static bool extract_name_attr(std::string_view tag_attrs, std::string& out_name) {
        const size_t np = tag_attrs.find("name=");
        if (np == std::string_view::npos) return false;
        size_t p = np + 5u;
        while (p < tag_attrs.size() && (tag_attrs[p] == ' ' || tag_attrs[p] == '\t')) ++p;
        if (p >= tag_attrs.size()) return false;
        const char q = tag_attrs[p];
        if (q == '"' || q == '\'') {
            ++p;
            const size_t endq = tag_attrs.find(q, p);
            if (endq == std::string_view::npos) return false;
            out_name = unescape_xml_attr(tag_attrs.substr(p, endq - p));
            return true;
        }
        size_t endp = p;
        while (endp < tag_attrs.size() && tag_attrs[endp] != ' ' && tag_attrs[endp] != '\t' &&
               tag_attrs[endp] != '>' && tag_attrs[endp] != '/') {
            ++endp;
        }
        out_name = unescape_xml_attr(tag_attrs.substr(p, endp - p));
        return !out_name.empty();
    }

    void finalize_atem_tool_calls(StreamDelta& d) {
        const std::string& body = tool_buf_;
        const std::string_view inv_open = "<atem:invoke";
        const std::string_view inv_close = "</atem:invoke>";
        const std::string_view par_open = "<atem:parameter";
        const std::string_view par_close = "</atem:parameter>";

        size_t pos = 0u;
        bool found_any = false;

        while (pos < body.size()) {
            const size_t io = body.find(inv_open, pos);
            if (io == std::string::npos) break;
            const size_t io_gt = body.find('>', io + inv_open.size());
            if (io_gt == std::string::npos) {
                tool_error_ = "Malformed ATEM tool call: unclosed <atem:invoke> tag";
                return;
            }
            std::string fn_name;
            const std::string_view attrs(body.data() + io + inv_open.size(), io_gt - (io + inv_open.size()));
            if (!extract_name_attr(attrs, fn_name) || fn_name.empty()) {
                tool_error_ = "Malformed ATEM tool call: missing name attribute in <atem:invoke>";
                return;
            }

            const bool self_closing = (io_gt > io && body[io_gt - 1u] == '/');
            size_t inv_body_start = io_gt + 1u;
            size_t inv_body_end = inv_body_start;
            size_t next_pos = inv_body_start;
            if (!self_closing) {
                const size_t ic = body.find(inv_close, inv_body_start);
                if (ic == std::string::npos) {
                    tool_error_ = "Malformed ATEM tool call: missing </atem:invoke>";
                    return;
                }
                inv_body_end = ic;
                next_pos = ic + inv_close.size();
            }

            found_any = true;

            /* Enforce tool_policy before emitting delta */
            if (opts_.tool_policy.mode == ToolChoiceMode::NAMED &&
                fn_name != opts_.tool_policy.required_name) {
                tool_error_ = "Model attempted disallowed tool '" + fn_name +
                              "' (required '" + opts_.tool_policy.required_name + "')";
                return;
            }
            if (!opts_.tool_policy.allowed_names.empty() &&
                opts_.tool_policy.allowed_names.find(fn_name) == opts_.tool_policy.allowed_names.end()) {
                tool_error_ = "Model attempted unknown or disallowed tool '" + fn_name + "'";
                return;
            }

            /* Parse <atem:parameter name="...">VALUE</atem:parameter> entries */
            std::string args_json = "{";
            bool first_param = true;
            size_t pp = inv_body_start;
            while (pp < inv_body_end) {
                const size_t po = body.find(par_open, pp);
                if (po == std::string::npos || po >= inv_body_end) break;
                const size_t po_gt = body.find('>', po + par_open.size());
                if (po_gt == std::string::npos || po_gt >= inv_body_end) {
                    tool_error_ = "Malformed ATEM tool call: unclosed <atem:parameter> tag";
                    return;
                }
                std::string pname;
                const std::string_view pattrs(body.data() + po + par_open.size(), po_gt - (po + par_open.size()));
                if (!extract_name_attr(pattrs, pname)) {
                    tool_error_ = "Malformed ATEM tool call: missing name attribute in <atem:parameter>";
                    return;
                }
                std::string pval;
                if (body[po_gt - 1u] == '/') {
                    pp = po_gt + 1u;
                } else {
                    const size_t pc = body.find(par_close, po_gt + 1u);
                    if (pc == std::string::npos || pc > inv_body_end) {
                        tool_error_ = "Malformed ATEM tool call: missing </atem:parameter>";
                        return;
                    }
                    pval.assign(body.data() + po_gt + 1u, pc - (po_gt + 1u));
                    pp = pc + par_close.size();
                }

                if (!first_param) args_json.push_back(',');
                first_param = false;
                args_json += json_escape(pname);
                args_json.push_back(':');
                args_json += decode_typed_atem_param_json(pval, lookup_param_type(fn_name, pname));
            }
            args_json.push_back('}');

            const uint32_t idx = (uint32_t)completed_calls_.size();
            char id_buf[64];
            std::snprintf(id_buf, sizeof(id_buf), "call_%08llx_%u",
                          (unsigned long long)(opts_.call_id_seed ^ ((uint64_t)idx * 0x9E3779B97F4A7C15ULL)),
                          idx);

            CompletedToolCall c{};
            c.index          = idx;
            c.id             = id_buf;
            c.name           = fn_name;
            c.arguments_json = args_json;
            c.raw_xml_body   = body;

            ToolCallDelta td{};
            td.index           = idx;
            td.id              = c.id;
            td.name            = c.name;
            td.arguments_delta = args_json;
            td.is_open         = true;
            d.tool_call_deltas.push_back(std::move(td));
            completed_calls_.push_back(std::move(c));

            pos = next_pos;
        }

        if (!found_any) {
            tool_error_ = "Malformed ATEM tool call: no <atem:invoke> block found";
        }
    }

    const GlimmerTokenizer*        tok_ = nullptr;
    StreamDecoderOptions           opts_{};
    State                          state_ = State::INITIAL_DETECT;
    bool                           stopped_ = false;
    bool                           hit_stop_ = false;
    size_t                         max_stop_len_ = 0u;
    std::string                    current_recipient_;
    std::string                    header_buf_;
    std::string                    utf8_pending_;
    std::string                    stop_hold_;
    std::string                    tool_buf_;
    std::string                    tool_error_;
    std::vector<CompletedToolCall> completed_calls_;
};

} /* anonymous namespace */

/* ============================================================================
 * GlimmerTokenizer Implementation
 * ============================================================================ */

void GlimmerTokenizer::register_special_token(const std::string& str, int32_t id, bool is_special) {
    if (str.empty() || id < 0) return;
    if ((size_t)id >= id_to_bytes_.size()) {
        id_to_bytes_.resize((size_t)id + 1u);
        is_special_flag_.resize((size_t)id + 1u, 0u);
    }
    id_to_bytes_[(size_t)id]     = str;
    is_special_flag_[(size_t)id] = is_special ? 1u : 0u;
    special_map_[str]            = id;

    if (str == "<|begin_of_text|>")           id_bos         = id;
    else if (str == "<|end_of_text|>")        id_eos         = id;
    else if (str == "<|eom|>")                id_eom         = id;
    else if (str == "<|eot|>")                id_eot         = id;
    else if (str == "<|finetune_right_pad|>") id_pad         = id;
    else if (str == "<|start|>")              id_start       = id;
    else if (str == "<|message|>")            id_message     = id;
    else if (str == "<|image_start|>")        id_image_start = id;
    else if (str == "<|image_end|>")          id_image_end   = id;
    else if (str == "<|vid_start|>")          id_vid_start   = id;
    else if (str == "<|vid_end|>")            id_vid_end     = id;
    else if (str == "<|vid_frame_separator|>") id_vid_sep    = id;
    else if (str == "<|image|>")              id_image       = id;
    else if (str == "<|video|>")              id_video       = id;
    else if (str == "<|patch|>")              id_patch       = id;
}

void GlimmerTokenizer::build_special_trie() {
    std::memset(special_first_byte_, 0, sizeof(special_first_byte_));
    special_trie_.clear();
    special_trie_.push_back(TrieNode{});

    for (const auto& kv : special_map_) {
        const std::string& s = kv.first;
        const int32_t id = kv.second;
        if (s.empty()) continue;
        special_first_byte_[(uint8_t)s[0]] = true;
        uint32_t cur = 0u;
        for (unsigned char b : s) {
            uint32_t next = 0u;
            for (const auto& edge : special_trie_[cur].children) {
                if (edge.first == b) { next = edge.second; break; }
            }
            if (next == 0u) {
                next = (uint32_t)special_trie_.size();
                special_trie_[cur].children.emplace_back((uint8_t)b, next);
                special_trie_.push_back(TrieNode{});
            }
            cur = next;
        }
        special_trie_[cur].token_id = id;
    }
}

size_t GlimmerTokenizer::match_special_at(std::string_view text, size_t pos, int32_t& out_id) const {
    if (pos >= text.size() || !special_first_byte_[(uint8_t)text[pos]] || special_trie_.empty()) {
        return 0u;
    }
    uint32_t cur = 0u;
    size_t best_len = 0u;
    int32_t best_id = -1;
    const size_t n = text.size();
    for (size_t i = pos; i < n; ++i) {
        const uint8_t b = (uint8_t)text[i];
        uint32_t next = 0u;
        for (const auto& edge : special_trie_[cur].children) {
            if (edge.first == b) { next = edge.second; break; }
        }
        if (next == 0u) break;
        cur = next;
        if (special_trie_[cur].token_id >= 0) {
            best_len = (i - pos) + 1u;
            best_id  = special_trie_[cur].token_id;
        }
    }
    if (best_len > 0u) {
        out_id = best_id;
    }
    return best_len;
}

bool GlimmerTokenizer::load_tokenizer_json(const std::string& path) {
    std::string raw;
    if (!slurp_file(path, raw)) return false;

    loaded_        = false;
    ignore_merges_ = false;
    vocab_size_    = 0u;
    base_vocab_sz_ = 0u;
    merge_count_   = 0u;
    id_to_bytes_.clear();
    is_special_flag_.clear();
    vocab_arena_.clear();
    piece_hash_.clear();
    piece_mask_ = 0u;
    merge_hash_.clear();
    merge_mask_ = 0u;
    special_map_.clear();
    special_trie_.clear();
    for (int i = 0; i < 256; ++i) byte_token_id_[i] = -1;

    std::vector<std::pair<std::string, int32_t>> raw_vocab;
    std::vector<std::pair<std::string, std::string>> raw_merges;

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
                    register_special_token(content, (int32_t)tid, is_sp);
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
                if (mk == "ignore_merges") {
                    if (!cur.parse_bool(ignore_merges_)) return false;
                } else if (mk == "vocab") {
                    if (!cur.consume('{')) return false;
                    raw_vocab.reserve(200000u);
                    while (cur.p < cur.s.size()) {
                        cur.ws();
                        if (cur.consume('}')) break;
                        std::string tok;
                        int64_t tid = -1;
                        if (!cur.parse_string(tok) || !cur.consume(':') || !cur.parse_int(tid)) return false;
                        if (tid >= 0) {
                            raw_vocab.emplace_back(decode_gpt2_bytelevel(tok), (int32_t)tid);
                        }
                        cur.consume(',');
                    }
                } else if (mk == "merges") {
                    if (!cur.consume('[')) return false;
                    raw_merges.reserve(450000u);
                    while (cur.p < cur.s.size()) {
                        cur.ws();
                        if (cur.consume(']')) break;
                        const char ch = cur.peek();
                        if (ch == '[') {
                            if (!cur.consume('[')) return false;
                            std::string a, b;
                            if (!cur.parse_string(a) || !cur.consume(',') ||
                                !cur.parse_string(b) || !cur.consume(']')) {
                                return false;
                            }
                            raw_merges.emplace_back(decode_gpt2_bytelevel(a), decode_gpt2_bytelevel(b));
                        } else if (ch == '"') {
                            std::string pair_s;
                            if (!cur.parse_string(pair_s)) return false;
                            const size_t sp = pair_s.find(' ');
                            if (sp != std::string::npos) {
                                raw_merges.emplace_back(
                                    decode_gpt2_bytelevel(std::string_view(pair_s.data(), sp)),
                                    decode_gpt2_bytelevel(std::string_view(pair_s.data() + sp + 1u,
                                                                           pair_s.size() - sp - 1u)));
                            }
                        } else {
                            return false;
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

    /* Populate id_to_bytes_ for base vocab without overwriting special tokens. */
    std::unordered_set<int32_t> special_ids;
    special_ids.reserve(special_map_.size() * 2u + 1u);
    for (const auto& kv : special_map_) special_ids.insert(kv.second);

    size_t max_id = id_to_bytes_.size();
    for (const auto& kv : raw_vocab) {
        if ((size_t)kv.second + 1u > max_id) max_id = (size_t)kv.second + 1u;
    }
    if (id_to_bytes_.size() < max_id) {
        id_to_bytes_.resize(max_id);
        is_special_flag_.resize(max_id, 0u);
    }

    /* Build base piece arena & power-of-2 open-addressing hash table (load factor < 0.5). */
    std::vector<uint32_t> off_vec;
    std::vector<uint32_t> len_vec;
    std::vector<int32_t>  id_vec;
    off_vec.reserve(raw_vocab.size());
    len_vec.reserve(raw_vocab.size());
    id_vec.reserve(raw_vocab.size());
    vocab_arena_.reserve(raw_vocab.size() * 8u);

    for (const auto& kv : raw_vocab) {
        const std::string& bytes = kv.first;
        const int32_t tid = kv.second;
        if (special_ids.count(tid)) continue;
        if (id_to_bytes_[(size_t)tid].empty()) {
            id_to_bytes_[(size_t)tid] = bytes;
        }
        if (bytes.size() == 1u && byte_token_id_[(uint8_t)bytes[0]] < 0) {
            byte_token_id_[(uint8_t)bytes[0]] = tid;
        }
        if (special_map_.find(bytes) != special_map_.end()) continue;
        const uint32_t off = (uint32_t)vocab_arena_.size();
        vocab_arena_.insert(vocab_arena_.end(), bytes.begin(), bytes.end());
        off_vec.push_back(off);
        len_vec.push_back((uint32_t)bytes.size());
        id_vec.push_back(tid);
    }

    uint32_t pcap = 16u;
    while (pcap < off_vec.size() * 2u + 4u) pcap <<= 1u;
    piece_hash_.assign(pcap, PieceSlot{});
    piece_mask_ = pcap - 1u;

    for (size_t i = 0u; i < off_vec.size(); ++i) {
        const uint64_t h = fnv1a_64(vocab_arena_.data() + off_vec[i], len_vec[i]);
        uint32_t slot = (uint32_t)h & piece_mask_;
        while (piece_hash_[slot].id >= 0) {
            if (piece_hash_[slot].hash == h && piece_hash_[slot].len == len_vec[i] &&
                std::memcmp(vocab_arena_.data() + piece_hash_[slot].offset,
                            vocab_arena_.data() + off_vec[i], len_vec[i]) == 0) {
                break;
            }
            slot = (slot + 1u) & piece_mask_;
        }
        if (piece_hash_[slot].id < 0) {
            piece_hash_[slot] = PieceSlot{h, off_vec[i], len_vec[i], id_vec[i]};
            ++base_vocab_sz_;
        }
    }

    /* Build pair merge hash table (load factor < 0.5). */
    if (!raw_merges.empty()) {
        uint32_t mcap = 16u;
        while (mcap < raw_merges.size() * 2u + 4u) mcap <<= 1u;
        merge_hash_.assign(mcap, MergeSlot{});
        merge_mask_ = mcap - 1u;

        std::string ab;
        for (size_t r = 0u; r < raw_merges.size(); ++r) {
            const std::string& a = raw_merges[r].first;
            const std::string& b = raw_merges[r].second;
            const int32_t id_a = lookup_base_piece(a);
            const int32_t id_b = lookup_base_piece(b);
            if (id_a < 0 || id_b < 0) continue;
            ab.assign(a);
            ab.append(b);
            const int32_t id_ab = lookup_base_piece(ab);
            if (id_ab < 0) continue;

            const uint64_t key = ((uint64_t)(uint32_t)id_a << 32) | (uint32_t)id_b;
            uint32_t slot = (uint32_t)mix_pair_hash(key) & merge_mask_;
            while (merge_hash_[slot].merged_id >= 0) {
                if (merge_hash_[slot].key == key) break;
                slot = (slot + 1u) & merge_mask_;
            }
            if (merge_hash_[slot].merged_id < 0) {
                merge_hash_[slot] = MergeSlot{key, (uint32_t)r, id_ab};
                ++merge_count_;
            }
        }
    }

    build_special_trie();

    vocab_size_ = (uint32_t)id_to_bytes_.size();
    loaded_     = (vocab_size_ > 0u && base_vocab_sz_ > 0u);
    return loaded_;
}

bool GlimmerTokenizer::load(const std::string& tokenizer_dir) {
    if (is_reg_file(tokenizer_dir)) {
        return load_tokenizer_json(tokenizer_dir);
    }
    const std::string hf_path = tokenizer_dir + "/tokenizer.json";
    if (is_reg_file(hf_path)) {
        return load_tokenizer_json(hf_path);
    }
    return false;
}

std::string GlimmerTokenizer::summary_info() const {
    return "glimmer_bpe vocab=" + std::to_string(vocab_size_) +
           " (base=" + std::to_string(base_vocab_sz_) +
           ", merges=" + std::to_string(merge_count_) +
           ", special=" + std::to_string(special_map_.size()) + ")" +
           ", bos=" + std::to_string(id_bos) +
           ", eos=" + std::to_string(id_eos) +
           ", eot=" + std::to_string(id_eot) +
           ", eom=" + std::to_string(id_eom);
}

int32_t GlimmerTokenizer::lookup_base_piece(std::string_view sv) const {
    if (sv.empty() || piece_hash_.empty()) return -1;
    const uint64_t h = fnv1a_64(sv.data(), sv.size());
    uint32_t slot = (uint32_t)h & piece_mask_;
    while (true) {
        const PieceSlot& s = piece_hash_[slot];
        if (s.id < 0) return -1;
        if (s.hash == h && s.len == sv.size() &&
            std::memcmp(vocab_arena_.data() + s.offset, sv.data(), sv.size()) == 0) {
            return s.id;
        }
        slot = (slot + 1u) & piece_mask_;
    }
}

bool GlimmerTokenizer::lookup_merge(int32_t a, int32_t b, uint32_t& rank, int32_t& merged_id) const {
    if (merge_hash_.empty()) return false;
    const uint64_t key = ((uint64_t)(uint32_t)a << 32) | (uint32_t)b;
    uint32_t slot = (uint32_t)mix_pair_hash(key) & merge_mask_;
    while (true) {
        const MergeSlot& s = merge_hash_[slot];
        if (s.merged_id < 0) return false;
        if (s.key == key) {
            rank = s.rank;
            merged_id = s.merged_id;
            return true;
        }
        slot = (slot + 1u) & merge_mask_;
    }
}

void GlimmerTokenizer::encode_bpe_chunk(std::string_view chunk, std::vector<int32_t>& out) const {
    if (chunk.empty()) return;

    /* Fast path when model.ignore_merges == true (matches HF tokenizers BPE Word::ignore_merges). */
    if (ignore_merges_) {
        const int32_t direct = lookup_base_piece(chunk);
        if (direct >= 0) {
            out.push_back(direct);
            return;
        }
    }

    if (chunk.size() == 1u) {
        const int32_t bid = byte_token_id_[(uint8_t)chunk[0]];
        if (bid >= 0) out.push_back(bid);
        return;
    }

    std::vector<int32_t> ids;
    ids.reserve(chunk.size());
    for (unsigned char b : chunk) {
        const int32_t bid = byte_token_id_[b];
        if (bid >= 0) ids.push_back(bid);
    }

    /* HF BPE iterative lowest-rank pair merge (merges all non-overlapping occurrences left-to-right). */
    while (ids.size() > 1u) {
        uint32_t best_rank = UINT32_MAX;
        int32_t  best_a    = -1;
        int32_t  best_b    = -1;
        int32_t  best_m    = -1;

        for (size_t i = 0u; i + 1u < ids.size(); ++i) {
            uint32_t r = UINT32_MAX;
            int32_t  m = -1;
            if (lookup_merge(ids[i], ids[i + 1u], r, m) && r < best_rank) {
                best_rank = r;
                best_a    = ids[i];
                best_b    = ids[i + 1u];
                best_m    = m;
            }
        }
        if (best_m < 0) break;

        size_t w = 0u;
        size_t i = 0u;
        const size_t n = ids.size();
        while (i < n) {
            if (i + 1u < n && ids[i] == best_a && ids[i + 1u] == best_b) {
                ids[w++] = best_m;
                i += 2u;
            } else {
                ids[w++] = ids[i++];
            }
        }
        ids.resize(w);
    }

    out.insert(out.end(), ids.begin(), ids.end());
}

std::vector<std::string_view> GlimmerTokenizer::pretokenize(std::string_view text) const {
    std::vector<std::string_view> pieces;
    size_t pos = 0u;
    const size_t n = text.size();
    while (pos < n) {
        size_t end = next_pretoken(text.data(), n, pos);
        if (end <= pos) end = pos + 1u;
        pieces.push_back(text.substr(pos, end - pos));
        pos = end;
    }
    return pieces;
}

bool GlimmerTokenizer::encode_bounded(std::string_view text, bool allow_special,
                                      size_t max_tokens, std::vector<int32_t>& out) const {
    if (!loaded_) return false;
    const size_t n = text.size();

    auto encode_plain_span = [&](size_t span_begin, size_t span_end) -> bool {
        const char* base = text.data() + span_begin;
        const size_t len = span_end - span_begin;
        size_t pos = 0u;
        while (pos < len) {
            if (max_tokens > 0u && out.size() >= max_tokens) return false;
            size_t end = next_pretoken(base, len, pos);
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

    if (!allow_special || special_map_.empty()) {
        return encode_plain_span(0u, n);
    }

    size_t span_start = 0u;
    size_t i = 0u;
    while (i < n) {
        int32_t sp_id = -1;
        const size_t sp_len = match_special_at(text, i, sp_id);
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

std::vector<int32_t> GlimmerTokenizer::encode(std::string_view text, bool allow_special) const {
    std::vector<int32_t> ids;
    ids.reserve(text.size() / 3u + 8u);
    encode_bounded(text, allow_special, 0u, ids);
    return ids;
}

std::string GlimmerTokenizer::decode_token_bytes(int32_t token_id) const {
    if (token_id < 0 || (uint32_t)token_id >= id_to_bytes_.size()) return {};
    return id_to_bytes_[(size_t)token_id];
}

std::string GlimmerTokenizer::decode(const std::vector<int32_t>& token_ids, bool skip_special) const {
    std::string out;
    for (int32_t id : token_ids) {
        if (skip_special && is_special_token(id)) continue;
        out += decode_token_bytes(id);
    }
    return out;
}

bool GlimmerTokenizer::is_special_token(int32_t token_id) const {
    if (token_id < 0 || (uint32_t)token_id >= is_special_flag_.size()) return false;
    return is_special_flag_[(size_t)token_id] != 0u;
}

RenderedChat GlimmerTokenizer::apply_chat_template(const std::vector<ChatMessage>& messages,
                                                   const ChatTemplateOptions& opts,
                                                   size_t max_tokens) const {
    RenderedChat rc{};
    if (!loaded_) return rc;

    auto emit_proto = [&](int32_t tid, std::string_view tag_text, bool in_visible = true) -> bool {
        if (max_tokens > 0u && rc.token_ids.size() >= max_tokens) {
            rc.truncated_by_limit = true;
            return false;
        }
        rc.token_ids.push_back(tid);
        append_framed_segment(rc.rendered_bytes, 'P', tag_text);
        rc.rendered_boundaries.push_back({(uint32_t)rc.rendered_bytes.size(), (uint32_t)rc.token_ids.size()});
        if (in_visible) {
            append_framed_segment(rc.visible_bytes, 'P', tag_text);
            rc.visible_boundaries.push_back({(uint32_t)rc.visible_bytes.size(), (uint32_t)rc.token_ids.size()});
        }
        return true;
    };

    auto emit_data = [&](std::string_view text, bool in_visible = true) -> bool {
        if (text.empty()) return true;
        if (!encode_bounded(text, /*allow_special=*/false, max_tokens, rc.token_ids)) {
            rc.truncated_by_limit = true;
            return false;
        }
        append_framed_segment(rc.rendered_bytes, 'D', text);
        rc.rendered_boundaries.push_back({(uint32_t)rc.rendered_bytes.size(), (uint32_t)rc.token_ids.size()});
        if (in_visible) {
            append_framed_segment(rc.visible_bytes, 'D', text);
            rc.visible_boundaries.push_back({(uint32_t)rc.visible_bytes.size(), (uint32_t)rc.token_ids.size()});
        }
        return true;
    };

    auto emit_image_part = [&](const ImageSpanPayload& img_in, bool in_visible) -> bool {
        const uint32_t n_toks = (img_in.meta.tok_len > 0u) ? img_in.meta.tok_len : 1u;
        if (max_tokens > 0u && rc.token_ids.size() + n_toks + 2u > max_tokens) {
            rc.truncated_by_limit = true;
            return false;
        }
        if (!emit_proto(id_image_start, "<|image_start|>", in_visible)) return false;
        ImageSpanPayload span = img_in;
        span.meta.tok_offset = (uint32_t)rc.token_ids.size();
        span.meta.tok_len    = n_toks;
        for (uint32_t k = 0u; k < n_toks; ++k) {
            rc.token_ids.push_back(id_patch);
        }
        char mbuf[96];
        const int mn = std::snprintf(
            mbuf, sizeof(mbuf), "I%u:%016llx:%ux%ux%u",
            n_toks,
            (unsigned long long)span.meta.content_hash,
            span.meta.grid_t,
            span.meta.grid_h,
            span.meta.grid_w);
        if (mn > 0) {
            const std::string_view sv(mbuf, (size_t)mn);
            append_framed_segment(rc.rendered_bytes, 'P', sv);
            rc.rendered_boundaries.push_back({(uint32_t)rc.rendered_bytes.size(), (uint32_t)rc.token_ids.size()});
            if (in_visible) {
                append_framed_segment(rc.visible_bytes, 'P', sv);
                rc.visible_boundaries.push_back({(uint32_t)rc.visible_bytes.size(), (uint32_t)rc.token_ids.size()});
            }
        }
        rc.images.push_back(std::move(span));
        if (!emit_proto(id_image_end, "<|image_end|>", in_visible)) return false;
        return true;
    };

    /* Render a message's content parts (either multimodal parts or plain text) with esc(). */
    auto emit_message_content = [&](const ChatMessage& m, bool in_visible) -> bool {
        if (!m.parts.empty()) {
            for (const auto& part : m.parts) {
                if (part.kind == ChatContentPart::Kind::IMAGE) {
                    if (!emit_image_part(part.image, in_visible)) return false;
                } else {
                    const std::string esc_txt = glimmer_esc(part.text);
                    if (!emit_data(esc_txt, in_visible)) return false;
                }
            }
            return true;
        }
        const std::string esc_txt = glimmer_esc(m.content);
        return emit_data(esc_txt, in_visible);
    };

    auto message_has_body = [](const ChatMessage& m) -> bool {
        if (!m.parts.empty()) {
            for (const auto& p : m.parts) {
                if (p.kind == ChatContentPart::Kind::IMAGE) return true;
                if (!p.text.empty()) return true;
            }
            return false;
        }
        return !m.content.empty();
    };

    /* Resolve reasoning strength (low=8, medium=32, high=256, xhigh=512; default xhigh=512).
     * If thinking is explicitly disabled (enable_thinking == 0 or reasoning_effort == "off"/"none"),
     * default strength to "low" (8) and prefill `<|start|>assistant to=user<|message|>` on gen prompt. */
    const bool explicit_disable_think =
        (opts.enable_thinking == 0 || opts.reasoning_effort == "off" || opts.reasoning_effort == "none");
    int reasoning_strength = 512;
    if (opts.reasoning_effort == "low") {
        reasoning_strength = 8;
    } else if (opts.reasoning_effort == "medium") {
        reasoning_strength = 32;
    } else if (opts.reasoning_effort == "high") {
        reasoning_strength = 256;
    } else if (opts.reasoning_effort == "xhigh") {
        reasoning_strength = 512;
    } else if (explicit_disable_think) {
        reasoning_strength = 8;
    }

    /* Parse tool definitions JSON once */
    std::vector<JsonValue> parsed_tools;
    parsed_tools.reserve(opts.tools_json.size());
    for (const auto& tj : opts.tools_json) {
        JsonValue v;
        if (JsonParser::parse(tj, v) && v.is_object()) {
            parsed_tools.push_back(std::move(v));
        }
    }

    /* 1. BOS token */
    if (!emit_proto(id_bos, "<|begin_of_text|>")) return rc;

    /* 2. System message block */
    size_t rest_start = 0u;
    std::string user_instructions;
    if (!messages.empty() && (messages[0].role == "system" || messages[0].role == "developer")) {
        rest_start = 1u;
        if (!messages[0].parts.empty()) {
            for (const auto& p : messages[0].parts) {
                if (p.kind == ChatContentPart::Kind::TEXT) {
                    user_instructions += glimmer_esc(p.text);
                }
            }
        } else {
            user_instructions = glimmer_esc(messages[0].content);
        }
        user_instructions = replace_reasoning_effort_terms(user_instructions);
    }

    std::vector<std::string> sys_parts;
    sys_parts.push_back("You are an open source large language model trained by Meta Superintelligence Labs");
    sys_parts.push_back("Knowledge cutoff: 2026-02-28.");
    if (!user_instructions.empty()) {
        sys_parts.push_back(user_instructions);
    }
    if (!parsed_tools.empty()) {
        sys_parts.push_back(trim_ascii_ws(render_tool_defs(parsed_tools)));
    }
    if (!contains_ascii_ci(user_instructions, "reasoning strength:")) {
        sys_parts.push_back("Reasoning strength: " + std::to_string(reasoning_strength) + ".");
    }
    sys_parts.push_back(trim_ascii_ws(render_valid_recipients(parsed_tools)));

    std::string sys_body;
    for (size_t i = 0u; i < sys_parts.size(); ++i) {
        if (i > 0u) sys_body += "\n\n";
        sys_body += sys_parts[i];
    }

    if (!emit_proto(id_start, "<|start|>")) return rc;
    if (!emit_data("system")) return rc;
    if (!emit_proto(id_message, "<|message|>")) return rc;
    if (!emit_data(sys_body)) return rc;
    if (!emit_proto(id_eot, "<|eot|>")) return rc;

    /* 3. Conversation turns */
    for (size_t mi = rest_start; mi < messages.size(); ++mi) {
        const ChatMessage& m = messages[mi];

        rc.turn_token_offsets.push_back((uint32_t)rc.token_ids.size());
        rc.turn_byte_offsets.push_back((uint32_t)rc.rendered_bytes.size());
        rc.turn_vis_offsets.push_back((uint32_t)rc.visible_bytes.size());

        const bool same_next_role = (mi + 1u < messages.size() && messages[mi + 1u].role == m.role);
        const int32_t end_tok = same_next_role ? id_eom : id_eot;
        const char*   end_str = same_next_role ? "<|eom|>" : "<|eot|>";

        if (m.role == "system" || m.role == "developer") {
            if (!emit_proto(id_start, "<|start|>")) return rc;
            if (!emit_data(m.role)) return rc;
            if (!emit_proto(id_message, "<|message|>")) return rc;
            if (!emit_message_content(m, true)) return rc;
            if (!emit_proto(id_eot, "<|eot|>")) return rc;
        } else if (m.role == "user") {
            if (!emit_proto(id_start, "<|start|>")) return rc;
            if (!emit_data("user")) return rc;
            if (!emit_proto(id_message, "<|message|>")) return rc;
            if (!emit_message_content(m, true)) return rc;
            if (!emit_proto(id_eot, "<|eot|>")) return rc;
        } else if (m.role == "tool") {
            std::string tname = m.tool_call_id;
            if (!m.tool_call_id.empty()) {
                for (const auto& prev : messages) {
                    for (const auto& tc : prev.tool_calls) {
                        if (!tc.id.empty() && tc.id == m.tool_call_id && !tc.name.empty()) {
                            tname = tc.name;
                        }
                    }
                }
            }
            if (tname.empty()) tname = "tool";

            if (!emit_proto(id_start, "<|start|>")) return rc;
            if (!emit_data("tool " + glimmer_esc_header(tname))) return rc;
            if (!emit_proto(id_message, "<|message|>")) return rc;
            if (m.parts.empty()) {
                /* Emit tool_output wrapper + content as a single contiguous data segment so BPE
                 * never sees an artificial boundary between "\n" and content or content and "\n". */
                const std::string payload = "<tool_output name=\"" + glimmer_esc_attr(tname) + "\">\n" +
                                            glimmer_esc(m.content) + "\n</tool_output>";
                if (!emit_data(payload)) return rc;
            } else {
                if (!emit_data("<tool_output name=\"" + glimmer_esc_attr(tname) + "\">\n")) return rc;
                if (!emit_message_content(m, true)) return rc;
                if (!emit_data("\n</tool_output>")) return rc;
            }
            if (!emit_proto(id_eot, "<|eot|>")) return rc;
        } else if (m.role == "assistant") {
            const bool emit_reasoning = opts.preserve_thinking && !m.reasoning_content.empty();
            if (emit_reasoning) {
                if (!emit_proto(id_start, "<|start|>", /*in_visible=*/false)) return rc;
                if (!emit_data("assistant to=self", /*in_visible=*/false)) return rc;
                if (!emit_proto(id_message, "<|message|>", /*in_visible=*/false)) return rc;
                if (!emit_data(glimmer_esc(m.reasoning_content), /*in_visible=*/false)) return rc;
                if (!emit_proto(id_eom, "<|eom|>", /*in_visible=*/false)) return rc;
            }

            const bool has_body = message_has_body(m);
            if (!m.tool_calls.empty()) {
                if (has_body) {
                    if (!emit_proto(id_start, "<|start|>")) return rc;
                    if (!emit_data("assistant to=commentary")) return rc;
                    if (!emit_proto(id_message, "<|message|>")) return rc;
                    if (!emit_message_content(m, true)) return rc;
                    if (!emit_proto(id_eom, "<|eom|>")) return rc;
                }
                for (size_t ti = 0u; ti < m.tool_calls.size(); ++ti) {
                    const ChatToolCall& tc = m.tool_calls[ti];
                    const bool last_tc = (ti + 1u == m.tool_calls.size());
                    if (!emit_proto(id_start, "<|start|>")) return rc;
                    if (!emit_data("assistant to=" + glimmer_esc_header(tc.name))) return rc;
                    if (!emit_proto(id_message, "<|message|>")) return rc;
                    const std::string body = !tc.raw_xml_override.empty()
                                                 ? tc.raw_xml_override
                                                 : render_atem_call(tc);
                    if (!emit_data(body)) return rc;
                    if (!emit_proto(last_tc ? end_tok : id_eom, last_tc ? end_str : "<|eom|>")) return rc;
                }
            } else if (has_body || !emit_reasoning) {
                if (!emit_proto(id_start, "<|start|>")) return rc;
                if (!emit_data("assistant to=user")) return rc;
                if (!emit_proto(id_message, "<|message|>")) return rc;
                if (!emit_message_content(m, true)) return rc;
                if (!emit_proto(id_eot, "<|eot|>")) return rc;
            }
        }
    }

    /* Capture visible prefix BEFORE assistant generation header so build_completed_turn_visible_key()
     * aligns byte-for-byte with Turn N+1's visible_bytes (regardless of whether Turn N emitted
     * to=self before to=user or prefilled to=user<|message|>). */
    rc.visible_prefix_before_gen = rc.visible_bytes;

    /* 4. Generation prompt */
    if (opts.add_generation_prompt) {
        if (explicit_disable_think && (messages.empty() || messages.back().role != "assistant")) {
            /* Prefill `<|start|>assistant to=user<|message|>` into token_ids & rendered_bytes only
             * so thinking (`to=self`) is bypassed while visible_bytes prefix matching remains intact. */
            if (!emit_proto(id_start, "<|start|>", /*in_visible=*/false)) return rc;
            if (!emit_data("assistant to=user", /*in_visible=*/false)) return rc;
            if (!emit_proto(id_message, "<|message|>", /*in_visible=*/false)) return rc;
        } else {
            if (!emit_proto(id_start, "<|start|>", /*in_visible=*/false)) return rc;
            if (!emit_data("assistant", /*in_visible=*/false)) return rc;
        }
    }

    rc.thinking_prefilled_open = false;
    return rc;
}

void GlimmerTokenizer::annotate_jinja_render(RenderedChat& rendered) const {
    rendered.turn_token_offsets.clear();
    rendered.thinking_prefilled_open = false;
    const auto& toks = rendered.token_ids;
    for (uint32_t i = 0u; i < (uint32_t)toks.size(); ++i) {
        if (i > 1u && toks[i] == id_start) {
            rendered.turn_token_offsets.push_back(i);
        }
    }
    /* Detect if template prefilled an open `<|start|>assistant to=self<|message|>` at the tail */
    int32_t last_start = -1;
    int32_t last_msg   = -1;
    int32_t last_end   = -1;
    for (int32_t i = 0; i < (int32_t)toks.size(); ++i) {
        if (toks[(size_t)i] == id_start) last_start = i;
        else if (toks[(size_t)i] == id_message) last_msg = i;
        else if (toks[(size_t)i] == id_eom || toks[(size_t)i] == id_eot) last_end = i;
    }
    if (last_start >= 0 && last_msg > last_start && last_end < last_start) {
        std::string hdr;
        for (int32_t i = last_start + 1; i < last_msg; ++i) {
            hdr += decode_token_bytes(toks[(size_t)i]);
        }
        if (parse_recipient_from_header(hdr) == "self") {
            rendered.thinking_prefilled_open = true;
        }
    }
}

std::string GlimmerTokenizer::build_completed_turn_visible_key(
    const std::string& visible_prefix_before_gen,
    const std::vector<int32_t>& generated_tokens,
    bool thinking_prefilled_open) const {
    std::string out = visible_prefix_before_gen;

    /* Parse generated tokens into Glimmer sub-messages, stripping `to=self` reasoning blocks so
     * Turn N+1 (which omits historical reasoning by default) achieves an exact visible prefix hit. */
    struct SubMsg {
        std::string header;
        std::string body;
        int32_t     end_tok = 0;
        bool        has_header = false;
    };

    std::vector<SubMsg> msgs;
    SubMsg cur{};
    bool reading_header = !thinking_prefilled_open;
    if (thinking_prefilled_open) {
        cur.header = "assistant to=self";
        cur.has_header = true;
    }

    auto push_current = [&](int32_t end_tok) {
        cur.end_tok = end_tok;
        if (!cur.has_header && !cur.header.empty()) {
            /* No <|message|> was seen: treat accumulated bytes as direct `to=user` body
             * (matches prefilled `<|start|>assistant to=user<|message|>` generation). */
            cur.body = cur.header + cur.body;
            cur.header = "assistant to=user";
            cur.has_header = true;
        }
        if (cur.has_header || !cur.body.empty()) {
            msgs.push_back(std::move(cur));
        }
        cur = SubMsg{};
    };

    bool is_first_segment = true;
    for (int32_t tid : generated_tokens) {
        if (tid == id_eos) {
            push_current(id_eot);
            break;
        }
        if (tid == id_eot) {
            push_current(id_eot);
            break;
        }
        if (tid == id_eom) {
            push_current(id_eom);
            is_first_segment = false;
            reading_header = true;
            continue;
        }
        if (tid == id_start) {
            if (cur.has_header || !cur.header.empty() || !cur.body.empty()) {
                push_current(id_eom);
            }
            is_first_segment = false;
            reading_header = true;
            cur = SubMsg{};
            continue;
        }
        if (tid == id_message) {
            if (reading_header) {
                std::string hdr = cur.header;
                if (is_first_segment && hdr.rfind("assistant", 0u) != 0u) {
                    hdr = "assistant" + hdr;
                }
                cur.header = std::move(hdr);
                cur.has_header = true;
                reading_header = false;
            }
            continue;
        }
        if (is_special_token(tid)) continue;

        const std::string b = decode_token_bytes(tid);
        if (reading_header) {
            cur.header += b;
        } else {
            cur.body += b;
        }
    }
    if (cur.has_header || !cur.header.empty() || !cur.body.empty()) {
        push_current(id_eot);
    }

    for (const auto& sm : msgs) {
        const std::string recip = parse_recipient_from_header(sm.header);
        if (recip == "self") continue;
        append_framed_segment(out, 'P', "<|start|>");
        append_framed_segment(out, 'D', sm.header.empty() ? "assistant to=user" : sm.header);
        append_framed_segment(out, 'P', "<|message|>");
        if (!sm.body.empty()) {
            append_framed_segment(out, 'D', sm.body);
        }
        append_framed_segment(out, 'P', sm.end_tok == id_eom ? "<|eom|>" : "<|eot|>");
    }
    return out;
}

std::unique_ptr<SparklesStreamDecoder> GlimmerTokenizer::create_stream_decoder(
    const StreamDecoderOptions& opts) const {
    return std::make_unique<GlimmerStreamDecoder>(this, opts);
}

} /* namespace sparkles */
