/*
 * Clean-room MIT, Zero-Dependency JSON Schema & json_object Constrained
 * Decoding Engine for Sparkles Serving Engine.
 */

#include "core/json_schema_grammar.h"
#include "core/sparkles_tokenizer.h"

#include <algorithm>
#include <cctype>
#include <cstring>
#include <limits>
#include <map>
#include <numeric>
#include <unordered_map>

namespace sparkles {

namespace {

static inline bool is_json_ws(uint8_t b) {
    return b == ' ' || b == '\t' || b == '\r' || b == '\n';
}

static inline bool is_hex_digit(uint8_t b, uint32_t& val) {
    if (b >= '0' && b <= '9') { val = (uint32_t)(b - '0'); return true; }
    if (b >= 'a' && b <= 'f') { val = (uint32_t)(b - 'a' + 10); return true; }
    if (b >= 'A' && b <= 'F') { val = (uint32_t)(b - 'A' + 10); return true; }
    return false;
}

static inline void mask256_set(uint64_t m[4], uint8_t b) {
    m[b >> 6] |= (1ull << (b & 63u));
}

static inline bool mask256_test(const uint64_t m[4], uint8_t b) {
    return ((m[b >> 6] >> (b & 63u)) & 1ull) != 0ull;
}

static inline void mask256_or(uint64_t dst[4], const uint64_t src[4]) {
    for (int i = 0; i < 4; ++i) dst[i] |= src[i];
}

static inline void mask256_set_range(uint64_t m[4], uint8_t lo, uint8_t hi) {
    for (uint32_t b = lo; b <= (uint32_t)hi; ++b) {
        mask256_set(m, (uint8_t)b);
    }
}

static inline void mask256_set_ws(uint64_t m[4]) {
    mask256_set(m, ' ');
    mask256_set(m, '\t');
    mask256_set(m, '\r');
    mask256_set(m, '\n');
}

static inline void append_utf8_cp(std::string& dst, uint32_t cp) {
    if (cp < 0x80u) {
        dst.push_back((char)cp);
    } else if (cp < 0x800u) {
        dst.push_back((char)(0xC0u | (cp >> 6)));
        dst.push_back((char)(0x80u | (cp & 0x3Fu)));
    } else if (cp < 0x10000u) {
        dst.push_back((char)(0xE0u | (cp >> 12)));
        dst.push_back((char)(0x80u | ((cp >> 6) & 0x3Fu)));
        dst.push_back((char)(0x80u | (cp & 0x3Fu)));
    } else {
        dst.push_back((char)(0xF0u | (cp >> 18)));
        dst.push_back((char)(0x80u | ((cp >> 12) & 0x3Fu)));
        dst.push_back((char)(0x80u | ((cp >> 6) & 0x3Fu)));
        dst.push_back((char)(0x80u | (cp & 0x3Fu)));
    }
}

/* ============================================================================
 * 1. Thompson Regex NFA Compiler
 * ============================================================================ */

struct NfaFrag {
    uint32_t start = 0u;
    uint32_t end   = 0u;
};

class RegexCompiler {
public:
    struct State {
        bool     is_byte   = false;
        uint32_t byte_next = 0u;
        uint64_t byte_mask[4]{};
        std::vector<uint32_t> eps;
    };

    std::vector<State> states;
    std::string_view   pat;
    size_t             pos = 0u;
    std::string        err;
    bool               ok  = true;

    explicit RegexCompiler(std::string_view p) : pat(p) {}

    bool fail(const std::string& msg) {
        if (ok) {
            err = msg;
            ok  = false;
        }
        return false;
    }

    uint32_t add_state() {
        if (states.size() >= RegexStateSet::MAX_STATES) {
            fail("regex pattern exceeds maximum NFA state limit (" +
                 std::to_string(RegexStateSet::MAX_STATES) + ")");
            return 0u;
        }
        uint32_t id = (uint32_t)states.size();
        states.emplace_back();
        return id;
    }

    NfaFrag make_byte_mask_frag(const uint64_t mask[4]) {
        uint32_t s = add_state();
        uint32_t e = add_state();
        if (!ok) return {};
        states[s].is_byte   = true;
        states[s].byte_next = e;
        std::memcpy(states[s].byte_mask, mask, sizeof(states[s].byte_mask));
        return {s, e};
    }

    NfaFrag make_single_byte_frag(uint8_t b) {
        uint64_t m[4]{};
        mask256_set(m, b);
        return make_byte_mask_frag(m);
    }

    NfaFrag make_empty_frag() {
        uint32_t s = add_state();
        return {s, s};
    }

    NfaFrag make_concat(NfaFrag a, NfaFrag b) {
        if (!ok) return {};
        states[a.end].eps.push_back(b.start);
        return {a.start, b.end};
    }

    NfaFrag make_alt(const std::vector<NfaFrag>& alts) {
        if (!ok) return {};
        if (alts.empty()) return make_empty_frag();
        if (alts.size() == 1u) return alts[0];
        uint32_t s = add_state();
        uint32_t e = add_state();
        if (!ok) return {};
        for (const auto& f : alts) {
            states[s].eps.push_back(f.start);
            states[f.end].eps.push_back(e);
        }
        return {s, e};
    }

    /* Fragment matching any valid 2-, 3-, or 4-byte RFC 3629 UTF-8 sequence. */
    NfaFrag make_multibyte_utf8_frag() {
        uint64_t cont[4]{};
        mask256_set_range(cont, 0x80u, 0xBFu);

        /* 2-byte: [C2-DF][80-BF] */
        uint64_t b2_0[4]{};
        mask256_set_range(b2_0, 0xC2u, 0xDFu);
        NfaFrag f2 = make_concat(make_byte_mask_frag(b2_0), make_byte_mask_frag(cont));

        /* 3-byte: E0 [A0-BF] [80-BF] | [E1-EC EE-EF] [80-BF] [80-BF] | ED [80-9F] [80-BF] */
        uint64_t b3_e0_1[4]{}; mask256_set_range(b3_e0_1, 0xA0u, 0xBFu);
        NfaFrag f3_e0 = make_concat(make_single_byte_frag(0xE0u),
                        make_concat(make_byte_mask_frag(b3_e0_1), make_byte_mask_frag(cont)));

        uint64_t b3_mid[4]{};
        mask256_set_range(b3_mid, 0xE1u, 0xECu);
        mask256_set_range(b3_mid, 0xEEu, 0xEFu);
        NfaFrag f3_mid = make_concat(make_byte_mask_frag(b3_mid),
                         make_concat(make_byte_mask_frag(cont), make_byte_mask_frag(cont)));

        uint64_t b3_ed_1[4]{}; mask256_set_range(b3_ed_1, 0x80u, 0x9Fu);
        NfaFrag f3_ed = make_concat(make_single_byte_frag(0xEDu),
                        make_concat(make_byte_mask_frag(b3_ed_1), make_byte_mask_frag(cont)));

        /* 4-byte: F0 [90-BF] cont cont | [F1-F3] cont cont cont | F4 [80-8F] cont cont */
        uint64_t b4_f0_1[4]{}; mask256_set_range(b4_f0_1, 0x90u, 0xBFu);
        NfaFrag f4_f0 = make_concat(make_single_byte_frag(0xF0u),
                        make_concat(make_byte_mask_frag(b4_f0_1),
                        make_concat(make_byte_mask_frag(cont), make_byte_mask_frag(cont))));

        uint64_t b4_mid[4]{}; mask256_set_range(b4_mid, 0xF1u, 0xF3u);
        NfaFrag f4_mid = make_concat(make_byte_mask_frag(b4_mid),
                         make_concat(make_byte_mask_frag(cont),
                         make_concat(make_byte_mask_frag(cont), make_byte_mask_frag(cont))));

        uint64_t b4_f4_1[4]{}; mask256_set_range(b4_f4_1, 0x80u, 0x8Fu);
        NfaFrag f4_f4 = make_concat(make_single_byte_frag(0xF4u),
                        make_concat(make_byte_mask_frag(b4_f4_1),
                        make_concat(make_byte_mask_frag(cont), make_byte_mask_frag(cont))));

        return make_alt({f2, f3_e0, f3_mid, f3_ed, f4_f0, f4_mid, f4_f4});
    }

    NfaFrag make_any_char_frag(bool include_newlines) {
        uint64_t ascii[4]{};
        mask256_set_range(ascii, 0x00u, 0x7Fu);
        if (!include_newlines) {
            ascii['\n' >> 6] &= ~(1ull << ('\n' & 63u));
            ascii['\r' >> 6] &= ~(1ull << ('\r' & 63u));
        }
        return make_alt({make_byte_mask_frag(ascii), make_multibyte_utf8_frag()});
    }

    NfaFrag make_star(NfaFrag a) {
        if (!ok) return {};
        uint32_t s = add_state();
        uint32_t e = add_state();
        if (!ok) return {};
        states[s].eps.push_back(a.start);
        states[s].eps.push_back(e);
        states[a.end].eps.push_back(a.start);
        states[a.end].eps.push_back(e);
        return {s, e};
    }

    NfaFrag make_plus(NfaFrag a) {
        if (!ok) return {};
        uint32_t s = add_state();
        uint32_t e = add_state();
        if (!ok) return {};
        states[s].eps.push_back(a.start);
        states[a.end].eps.push_back(a.start);
        states[a.end].eps.push_back(e);
        return {s, e};
    }

    NfaFrag make_opt(NfaFrag a) {
        if (!ok) return {};
        uint32_t s = add_state();
        uint32_t e = add_state();
        if (!ok) return {};
        states[s].eps.push_back(a.start);
        states[s].eps.push_back(e);
        states[a.end].eps.push_back(e);
        return {s, e};
    }

    /* Clone an NFA fragment reachable from a.start..a.end (used for {m,n} bounded repetition). */
    NfaFrag clone_frag(NfaFrag orig) {
        if (!ok) return {};
        std::vector<uint32_t> visited;
        std::unordered_map<uint32_t, uint32_t> remap;
        std::vector<uint32_t> stack = {orig.start};
        remap[orig.start] = 0u;
        while (!stack.empty()) {
            uint32_t u = stack.back();
            stack.pop_back();
            visited.push_back(u);
            const State& st = states[u];
            if (st.is_byte) {
                if (remap.find(st.byte_next) == remap.end()) {
                    remap[st.byte_next] = 0u;
                    stack.push_back(st.byte_next);
                }
            }
            for (uint32_t v : st.eps) {
                if (remap.find(v) == remap.end()) {
                    remap[v] = 0u;
                    stack.push_back(v);
                }
            }
        }
        if (remap.find(orig.end) == remap.end()) {
            remap[orig.end] = 0u;
            visited.push_back(orig.end);
        }
        for (uint32_t u : visited) {
            uint32_t nu = add_state();
            if (!ok) return {};
            remap[u] = nu;
        }
        for (uint32_t u : visited) {
            uint32_t nu = remap[u];
            /* Copy by value before referencing states[nu] since states won't resize here. */
            const State src = states[u];
            states[nu].is_byte = src.is_byte;
            if (src.is_byte) {
                states[nu].byte_next = remap[src.byte_next];
                std::memcpy(states[nu].byte_mask, src.byte_mask, sizeof(src.byte_mask));
            }
            states[nu].eps.reserve(src.eps.size());
            for (uint32_t v : src.eps) {
                states[nu].eps.push_back(remap[v]);
            }
        }
        return {remap[orig.start], remap[orig.end]};
    }

    static void fill_shorthand_class(char ch, uint64_t m[4], bool& includes_multibyte) {
        switch (ch) {
            case 'd': mask256_set_range(m, '0', '9'); break;
            case 'D':
                mask256_set_range(m, 0x00u, 0x7Fu);
                for (uint8_t c = '0'; c <= '9'; ++c) m[c >> 6] &= ~(1ull << (c & 63u));
                includes_multibyte = true;
                break;
            case 'w':
                mask256_set_range(m, '0', '9');
                mask256_set_range(m, 'A', 'Z');
                mask256_set_range(m, 'a', 'z');
                mask256_set(m, '_');
                break;
            case 'W':
                mask256_set_range(m, 0x00u, 0x7Fu);
                for (uint8_t c = '0'; c <= '9'; ++c) m[c >> 6] &= ~(1ull << (c & 63u));
                for (uint8_t c = 'A'; c <= 'Z'; ++c) m[c >> 6] &= ~(1ull << (c & 63u));
                for (uint8_t c = 'a'; c <= 'z'; ++c) m[c >> 6] &= ~(1ull << (c & 63u));
                m['_' >> 6] &= ~(1ull << ('_' & 63u));
                includes_multibyte = true;
                break;
            case 's':
                mask256_set(m, ' ');
                mask256_set(m, '\t');
                mask256_set(m, '\n');
                mask256_set(m, '\r');
                mask256_set(m, '\f');
                mask256_set(m, '\v');
                break;
            case 'S':
                mask256_set_range(m, 0x00u, 0x7Fu);
                for (uint8_t c : {' ', '\t', '\n', '\r', '\f', '\v'}) {
                    m[c >> 6] &= ~(1ull << (c & 63u));
                }
                includes_multibyte = true;
                break;
            default: break;
        }
    }

    bool parse_escape_char(bool in_class, uint8_t& out_byte, bool& is_shorthand, char& shorthand_ch) {
        is_shorthand = false;
        if (pos >= pat.size()) return fail("regex has trailing unescaped '\\'");
        char c = pat[pos++];
        if (c >= '1' && c <= '9') {
            return fail("unsupported regex construct: backreference '\\" + std::string(1, c) + "'");
        }
        if (c == 'k' || c == 'b' || c == 'B' || c == 'p' || c == 'P' ||
            c == 'A' || c == 'Z' || c == 'z' || c == 'G') {
            return fail("unsupported regex escape '\\" + std::string(1, c) + "'");
        }
        if (c == 'd' || c == 'D' || c == 'w' || c == 'W' || c == 's' || c == 'S') {
            is_shorthand = true;
            shorthand_ch = c;
            return true;
        }
        switch (c) {
            case 'n': out_byte = '\n'; return true;
            case 'r': out_byte = '\r'; return true;
            case 't': out_byte = '\t'; return true;
            case 'f': out_byte = '\f'; return true;
            case 'v': out_byte = '\v'; return true;
            case '0': out_byte = '\0'; return true;
            case 'x': {
                if (pos + 2u > pat.size()) return fail("truncated \\x escape in regex");
                uint32_t h1 = 0u, h2 = 0u;
                if (!is_hex_digit((uint8_t)pat[pos], h1) || !is_hex_digit((uint8_t)pat[pos + 1u], h2)) {
                    return fail("invalid \\x hex escape in regex");
                }
                pos += 2u;
                uint32_t v = (h1 << 4) | h2;
                if (v >= 0x80u) return fail("non-ASCII \\x escape is not supported in regex");
                out_byte = (uint8_t)v;
                return true;
            }
            default:
                if (!in_class && std::isalpha((unsigned char)c)) {
                    return fail("unsupported regex escape '\\" + std::string(1, c) + "'");
                }
                out_byte = (uint8_t)c;
                return true;
        }
    }

    NfaFrag parse_char_class() {
        ++pos; /* consume '[' */
        if (pos >= pat.size()) { fail("unterminated character class '[' in regex"); return {}; }
        bool negate = false;
        if (pat[pos] == '^') { negate = true; ++pos; }

        uint64_t ascii_mask[4]{};
        bool includes_multibyte = false;
        std::vector<std::string> extra_utf8;
        bool first = true;
        bool closed = false;

        while (pos < pat.size()) {
            if (pat[pos] == ']' && !first) {
                ++pos;
                closed = true;
                break;
            }
            first = false;

            bool is_sh = false;
            char sh_ch = 0;
            uint8_t b1 = 0u;
            std::string mb1;
            if (pat[pos] == '\\') {
                ++pos;
                if (!parse_escape_char(true, b1, is_sh, sh_ch)) return {};
                if (is_sh) {
                    if (negate && (sh_ch == 'D' || sh_ch == 'W' || sh_ch == 'S')) {
                        fail("negated shorthand inside negated char class is not supported");
                        return {};
                    }
                    fill_shorthand_class(sh_ch, ascii_mask, includes_multibyte);
                    continue;
                }
            } else if ((uint8_t)pat[pos] < 0x80u) {
                b1 = (uint8_t)pat[pos++];
            } else {
                size_t slen = utf8_valid_seq_len(pat, pos);
                if (slen == 0u) { fail("invalid UTF-8 inside regex character class"); return {}; }
                if (negate) { fail("non-ASCII characters inside negated regex character class are not supported"); return {}; }
                mb1.assign(pat.data() + pos, slen);
                pos += slen;
                extra_utf8.push_back(std::move(mb1));
                continue;
            }

            /* Check range a-z */
            if (pos + 1u < pat.size() && pat[pos] == '-' && pat[pos + 1u] != ']') {
                ++pos; /* consume '-' */
                bool is_sh2 = false;
                char sh_ch2 = 0;
                uint8_t b2 = 0u;
                if (pat[pos] == '\\') {
                    ++pos;
                    if (!parse_escape_char(true, b2, is_sh2, sh_ch2)) return {};
                    if (is_sh2) { fail("cannot use shorthand class as range endpoint in regex"); return {}; }
                } else if ((uint8_t)pat[pos] < 0x80u) {
                    b2 = (uint8_t)pat[pos++];
                } else {
                    fail("non-ASCII range endpoint in regex character class is not supported");
                    return {};
                }
                if (b1 > b2) { fail("invalid character range in regex (start > end)"); return {}; }
                mask256_set_range(ascii_mask, b1, b2);
            } else {
                mask256_set(ascii_mask, b1);
            }
        }

        if (!closed) { fail("unterminated character class '[' in regex"); return {}; }

        if (negate) {
            uint64_t inv[4]{};
            mask256_set_range(inv, 0x00u, 0x7Fu);
            inv[0] &= ~ascii_mask[0];
            inv[1] &= ~ascii_mask[1];
            std::vector<NfaFrag> parts;
            if (inv[0] || inv[1]) parts.push_back(make_byte_mask_frag(inv));
            if (!includes_multibyte) parts.push_back(make_multibyte_utf8_frag());
            if (parts.empty()) { fail("empty negated character class in regex"); return {}; }
            return make_alt(parts);
        }

        std::vector<NfaFrag> parts;
        if (ascii_mask[0] || ascii_mask[1] || ascii_mask[2] || ascii_mask[3]) {
            parts.push_back(make_byte_mask_frag(ascii_mask));
        }
        if (includes_multibyte) {
            parts.push_back(make_multibyte_utf8_frag());
        } else {
            for (const auto& s : extra_utf8) {
                NfaFrag f = make_single_byte_frag((uint8_t)s[0]);
                for (size_t k = 1u; k < s.size(); ++k) {
                    f = make_concat(f, make_single_byte_frag((uint8_t)s[k]));
                }
                parts.push_back(f);
            }
        }
        if (parts.empty()) { fail("empty character class '[]' in regex"); return {}; }
        return make_alt(parts);
    }

    NfaFrag parse_atom() {
        if (!ok || pos >= pat.size()) return make_empty_frag();
        char c = pat[pos];
        if (c == '(') {
            ++pos;
            if (pos < pat.size() && pat[pos] == '?') {
                if (pos + 1u < pat.size() && pat[pos + 1u] == ':') {
                    pos += 2u; /* non-capturing (?:...) */
                } else {
                    fail("unsupported regex group construct '(?...' (lookarounds/flags/named groups are not supported)");
                    return {};
                }
            }
            NfaFrag inner = parse_expr(false);
            if (!ok) return {};
            if (pos >= pat.size() || pat[pos] != ')') {
                fail("unbalanced '(' in regex");
                return {};
            }
            ++pos;
            return inner;
        }
        if (c == '[') {
            return parse_char_class();
        }
        if (c == '.') {
            ++pos;
            return make_any_char_frag(false);
        }
        if (c == '\\') {
            ++pos;
            uint8_t b = 0u;
            bool is_sh = false;
            char sh_ch = 0;
            if (!parse_escape_char(false, b, is_sh, sh_ch)) return {};
            if (is_sh) {
                uint64_t m[4]{};
                bool mb = false;
                fill_shorthand_class(sh_ch, m, mb);
                if (mb) return make_alt({make_byte_mask_frag(m), make_multibyte_utf8_frag()});
                return make_byte_mask_frag(m);
            }
            return make_single_byte_frag(b);
        }
        if (c == '^' || c == '$') {
            fail("mid-pattern anchor '" + std::string(1, c) + "' is not supported in regex");
            return {};
        }
        if (c == '*' || c == '+' || c == '?' || c == '{') {
            fail("unexpected quantifier '" + std::string(1, c) + "' with no preceding atom in regex");
            return {};
        }
        if ((uint8_t)c < 0x80u) {
            ++pos;
            return make_single_byte_frag((uint8_t)c);
        }
        size_t slen = utf8_valid_seq_len(pat, pos);
        if (slen == 0u) { fail("invalid UTF-8 sequence in regex pattern"); return {}; }
        NfaFrag f = make_single_byte_frag((uint8_t)pat[pos]);
        for (size_t k = 1u; k < slen; ++k) {
            f = make_concat(f, make_single_byte_frag((uint8_t)pat[pos + k]));
        }
        pos += slen;
        return f;
    }

    NfaFrag parse_quantified() {
        NfaFrag atom = parse_atom();
        if (!ok) return {};
        if (pos >= pat.size()) return atom;

        char q = pat[pos];
        if (q == '*' || q == '+' || q == '?') {
            ++pos;
            if (pos < pat.size() && pat[pos] == '?') ++pos; /* accept lazy suffix */
            if (pos < pat.size() && (pat[pos] == '*' || pat[pos] == '+' || pat[pos] == '?' || pat[pos] == '{')) {
                fail("chained quantifiers are not supported in regex");
                return {};
            }
            if (q == '*') return make_star(atom);
            if (q == '+') return make_plus(atom);
            return make_opt(atom);
        }
        if (q == '{') {
            size_t save = pos;
            ++pos;
            uint32_t m = 0u;
            bool has_m = false;
            while (pos < pat.size() && pat[pos] >= '0' && pat[pos] <= '9') {
                has_m = true;
                m = m * 10u + (uint32_t)(pat[pos++] - '0');
                if (m > 256u) { fail("regex quantifier repetition bound exceeds 256"); return {}; }
            }
            if (!has_m) {
                pos = save;
                fail("invalid '{...}' quantifier in regex");
                return {};
            }
            bool has_comma = false;
            bool has_n = false;
            uint32_t n = m;
            if (pos < pat.size() && pat[pos] == ',') {
                has_comma = true;
                ++pos;
                n = 0u;
                while (pos < pat.size() && pat[pos] >= '0' && pat[pos] <= '9') {
                    has_n = true;
                    n = n * 10u + (uint32_t)(pat[pos++] - '0');
                    if (n > 256u) { fail("regex quantifier repetition bound exceeds 256"); return {}; }
                }
            }
            if (pos >= pat.size() || pat[pos] != '}') {
                fail("unterminated '{...}' quantifier in regex");
                return {};
            }
            ++pos;
            if (pos < pat.size() && pat[pos] == '?') ++pos; /* lazy suffix */
            if (pos < pat.size() && (pat[pos] == '*' || pat[pos] == '+' || pat[pos] == '?' || pat[pos] == '{')) {
                fail("chained quantifiers are not supported in regex");
                return {};
            }
            if (has_comma && has_n && n < m) {
                fail("invalid regex quantifier {m,n} with m > n");
                return {};
            }

            NfaFrag res = make_empty_frag();
            bool has_res = false;
            auto append_frag = [&](NfaFrag f) {
                if (!ok) return;
                if (!has_res) { res = f; has_res = true; }
                else          { res = make_concat(res, f); }
            };
            for (uint32_t i = 0u; i < m; ++i) {
                append_frag((i == 0u && !has_comma && m == 1u) ? atom : clone_frag(atom));
            }
            if (has_comma && !has_n) {
                append_frag(make_star(clone_frag(atom)));
            } else if (has_comma && has_n) {
                for (uint32_t i = m; i < n; ++i) {
                    append_frag(make_opt(clone_frag(atom)));
                }
            }
            return res;
        }
        return atom;
    }

    NfaFrag parse_branch(bool top_level, bool anchored_default) {
        bool anchor_start = anchored_default;
        bool anchor_end   = anchored_default;
        if (top_level && pos < pat.size() && pat[pos] == '^') {
            anchor_start = true;
            ++pos;
        }

        NfaFrag seq = make_empty_frag();
        bool has_seq = false;
        while (ok && pos < pat.size() && pat[pos] != '|' && pat[pos] != ')') {
            if (top_level && pat[pos] == '$') {
                size_t next_p = pos + 1u;
                if (next_p == pat.size() || pat[next_p] == '|') {
                    anchor_end = true;
                    ++pos;
                    break;
                }
                fail("mid-pattern '$' anchor is not supported in regex");
                return {};
            }
            NfaFrag qf = parse_quantified();
            if (!ok) return {};
            if (!has_seq) { seq = qf; has_seq = true; }
            else          { seq = make_concat(seq, qf); }
        }
        if (!ok) return {};

        if (!anchor_start) {
            NfaFrag any_star = make_star(make_any_char_frag(true));
            seq = has_seq ? make_concat(any_star, seq) : any_star;
            has_seq = true;
        }
        if (!anchor_end) {
            NfaFrag any_star = make_star(make_any_char_frag(true));
            seq = has_seq ? make_concat(seq, any_star) : any_star;
        }
        return seq;
    }

    NfaFrag parse_expr(bool top_level, bool anchored_default = true) {
        std::vector<NfaFrag> alts;
        alts.push_back(parse_branch(top_level, anchored_default));
        while (ok && pos < pat.size() && pat[pos] == '|') {
            ++pos;
            alts.push_back(parse_branch(top_level, anchored_default));
        }
        return make_alt(alts);
    }
};

} /* anonymous namespace */

bool RegexNfa::compile(std::string_view pattern, bool anchored, RegexNfa& out, std::string& err) {
    RegexCompiler rc(pattern);
    NfaFrag frag = rc.parse_expr(/*top_level=*/true, /*anchored_default=*/anchored);
    if (!rc.ok) {
        err = rc.err;
        return false;
    }
    if (rc.pos != pattern.size()) {
        err = "unexpected ')' or trailing characters in regex";
        return false;
    }
    const uint32_t N = (uint32_t)rc.states.size();
    if (N == 0u || N > RegexStateSet::MAX_STATES) {
        err = "regex NFA state count out of bounds";
        return false;
    }

    out = RegexNfa{};
    out.states_.resize(N);
    for (uint32_t i = 0u; i < N; ++i) {
        out.states_[i].is_byte   = rc.states[i].is_byte;
        out.states_[i].byte_next = rc.states[i].byte_next;
        std::memcpy(out.states_[i].byte_mask, rc.states[i].byte_mask, sizeof(out.states_[i].byte_mask));
        out.states_[i].eps       = std::move(rc.states[i].eps);
    }
    out.accept_state_ = frag.end;

    /* Compute reverse reachability from accept_state_ -> live_ mask */
    std::vector<std::vector<uint32_t>> rev(N);
    for (uint32_t i = 0u; i < N; ++i) {
        if (out.states_[i].is_byte) rev[out.states_[i].byte_next].push_back(i);
        for (uint32_t v : out.states_[i].eps) rev[v].push_back(i);
    }
    out.live_ = RegexStateSet{};
    {
        std::vector<uint32_t> q = {out.accept_state_};
        out.live_.set(out.accept_state_);
        while (!q.empty()) {
            uint32_t u = q.back();
            q.pop_back();
            for (uint32_t p : rev[u]) {
                if (!out.live_.test(p)) {
                    out.live_.set(p);
                    q.push_back(p);
                }
            }
        }
    }

    /* Precompute epsilon-closure per state intersected with live_ */
    out.eclose_.assign(N, RegexStateSet{});
    std::vector<uint32_t> stk;
    stk.reserve(N);
    for (uint32_t s = 0u; s < N; ++s) {
        RegexStateSet vis{};
        stk.clear();
        stk.push_back(s);
        vis.set(s);
        while (!stk.empty()) {
            uint32_t u = stk.back();
            stk.pop_back();
            for (uint32_t v : out.states_[u].eps) {
                if (!vis.test(v)) {
                    vis.set(v);
                    stk.push_back(v);
                }
            }
        }
        for (uint32_t w = 0u; w < RegexStateSet::WORDS; ++w) {
            out.eclose_[s].bits[w] = vis.bits[w] & out.live_.bits[w];
        }
    }

    out.start_ = out.eclose_[frag.start];
    if (out.start_.empty()) {
        err = "regex pattern is unsatisfiable (matches no strings)";
        return false;
    }

    /* Check if any state transitions on any simple JSON escape byte */
    static constexpr uint8_t kSimpleEscBytes[8] = {'"', '\\', '/', '\b', '\f', '\n', '\r', '\t'};
    out.has_simple_escape_byte_ = false;
    for (uint32_t s = 0u; s < N; ++s) {
        if (!out.states_[s].is_byte) continue;
        for (uint8_t eb : kSimpleEscBytes) {
            if (mask256_test(out.states_[s].byte_mask, eb)) {
                out.has_simple_escape_byte_ = true;
                break;
            }
        }
        if (out.has_simple_escape_byte_) break;
    }
    return true;
}

RegexStateSet RegexNfa::step_byte(const RegexStateSet& st, uint8_t b) const {
    RegexStateSet out{};
    const uint32_t N = (uint32_t)states_.size();
    const uint32_t nwords = (N + 63u) >> 6;
    for (uint32_t w = 0u; w < nwords; ++w) {
        uint64_t bits = st.bits[w];
        while (bits != 0ull) {
            uint32_t tz = (uint32_t)__builtin_ctzll(bits);
            uint32_t s = (w << 6) | tz;
            bits &= (bits - 1ull);
            const State& sn = states_[s];
            if (sn.is_byte && mask256_test(sn.byte_mask, b)) {
                out.or_with(eclose_[sn.byte_next]);
            }
        }
    }
    return out;
}

RegexStateSet RegexNfa::step_bytes(const RegexStateSet& st, std::string_view bytes) const {
    RegexStateSet cur = st;
    for (unsigned char c : bytes) {
        cur = step_byte(cur, (uint8_t)c);
        if (cur.empty()) break;
    }
    return cur;
}

bool RegexNfa::allows_any_simple_escape(const RegexStateSet& st) const {
    if (!has_simple_escape_byte_) return false;
    static constexpr uint8_t kSimpleEscBytes[8] = {'"', '\\', '/', '\b', '\f', '\n', '\r', '\t'};
    uint64_t m[4]{};
    allowed_bytes_mask(st, m);
    for (uint8_t eb : kSimpleEscBytes) {
        if (mask256_test(m, eb)) return true;
    }
    return false;
}

void RegexNfa::allowed_bytes_mask(const RegexStateSet& st, uint64_t out_mask[4]) const {
    out_mask[0] = out_mask[1] = out_mask[2] = out_mask[3] = 0ull;
    const uint32_t N = (uint32_t)states_.size();
    const uint32_t nwords = (N + 63u) >> 6;
    for (uint32_t w = 0u; w < nwords; ++w) {
        uint64_t bits = st.bits[w];
        while (bits != 0ull) {
            uint32_t tz = (uint32_t)__builtin_ctzll(bits);
            uint32_t s = (w << 6) | tz;
            bits &= (bits - 1ull);
            const State& sn = states_[s];
            if (sn.is_byte && !eclose_[sn.byte_next].empty()) {
                mask256_or(out_mask, sn.byte_mask);
            }
        }
    }
}

/* ============================================================================
 * 2. JSON Schema Compiler
 * ============================================================================ */

namespace {

static const char* format_regex_pattern(std::string_view fmt) {
    if (fmt == "date") {
        return "^[0-9]{4}-(0[1-9]|1[0-2])-(0[1-9]|[12][0-9]|3[01])$";
    }
    if (fmt == "time") {
        return "^([01][0-9]|2[0-3]):[0-5][0-9]:[0-5][0-9](\\.[0-9]+)?([Zz]|[+-]([01][0-9]|2[0-3]):[0-5][0-9])$";
    }
    if (fmt == "date-time") {
        return "^[0-9]{4}-(0[1-9]|1[0-2])-(0[1-9]|[12][0-9]|3[01])[Tt]([01][0-9]|2[0-3]):[0-5][0-9]:[0-5][0-9](\\.[0-9]+)?([Zz]|[+-]([01][0-9]|2[0-3]):[0-5][0-9])$";
    }
    if (fmt == "uuid") {
        return "^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$";
    }
    if (fmt == "email") {
        return "^[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+@[A-Za-z0-9-]+(\\.[A-Za-z0-9-]+)+$";
    }
    return nullptr;
}

static bool is_valid_schema_type_name(std::string_view t) {
    return t == "object" || t == "array" || t == "string" ||
           t == "integer" || t == "number" || t == "boolean" || t == "null";
}

static bool json_value_matches_type(const JsonValue& v, std::string_view t) {
    if (t == "null")    return v.is_null();
    if (t == "boolean") return v.is_bool();
    if (t == "string")  return v.is_string();
    if (t == "array")   return v.is_array();
    if (t == "object")  return v.is_object();
    if (t == "number")  return v.is_number();
    if (t == "integer") {
        if (!v.is_number()) return false;
        if (v.has_int64 || v.has_uint64) return true;
        return std::isfinite(v.nval) && std::floor(v.nval) == v.nval;
    }
    return false;
}

static std::string unescape_json_pointer_token(std::string_view tok) {
    std::string out;
    out.reserve(tok.size());
    for (size_t i = 0u; i < tok.size(); ++i) {
        if (tok[i] == '~' && i + 1u < tok.size()) {
            if (tok[i + 1u] == '1') { out.push_back('/'); ++i; continue; }
            if (tok[i + 1u] == '0') { out.push_back('~'); ++i; continue; }
        }
        out.push_back(tok[i]);
    }
    return out;
}

static const JsonValue* resolve_local_ref(const JsonValue& root, std::string_view ref, std::string& err) {
    if (ref.empty() || ref[0] != '#') {
        err = "external $ref is not supported: '" + std::string(ref) + "'";
        return nullptr;
    }
    if (ref == "#") return &root;
    if (ref.size() < 2u || ref[1] != '/') {
        err = "invalid local $ref JSON pointer: '" + std::string(ref) + "'";
        return nullptr;
    }
    const JsonValue* cur = &root;
    size_t pos = 2u;
    while (pos <= ref.size()) {
        size_t slash = ref.find('/', pos);
        std::string_view seg = (slash == std::string_view::npos)
            ? ref.substr(pos)
            : ref.substr(pos, slash - pos);
        std::string key = unescape_json_pointer_token(seg);
        if (cur->is_object()) {
            cur = cur->get(key);
            if (!cur) {
                err = "unresolved local $ref: '" + std::string(ref) + "'";
                return nullptr;
            }
        } else if (cur->is_array()) {
            char* ep = nullptr;
            unsigned long idx = std::strtoul(key.c_str(), &ep, 10);
            if (!ep || *ep != '\0' || idx >= cur->arr.size()) {
                err = "unresolved array index in local $ref: '" + std::string(ref) + "'";
                return nullptr;
            }
            cur = &cur->arr[idx];
        } else {
            err = "cannot traverse non-container in local $ref: '" + std::string(ref) + "'";
            return nullptr;
        }
        if (slash == std::string_view::npos) break;
        pos = slash + 1u;
    }
    return cur;
}

static bool merge_all_of_schemas(const JsonValue& root, const JsonValue& schema,
                                 JsonValue& merged_out, std::string& err, int depth = 0) {
    if (depth > 32) { err = "allOf / $ref nesting exceeds maximum depth"; return false; }
    if (schema.is_bool()) {
        if (!schema.bval) { err = "schema 'false' in allOf is unsatisfiable"; return false; }
        merged_out = JsonValue{};
        merged_out.type = JsonValue::OBJECT;
        return true;
    }
    if (!schema.is_object()) {
        err = "schema must be an object or boolean";
        return false;
    }

    /* Resolve $ref if present alongside or inside allOf */
    if (const JsonValue* rv = schema.get("$ref")) {
        if (!rv->is_string()) { err = "'$ref' must be a string"; return false; }
        const JsonValue* target = resolve_local_ref(root, rv->sval, err);
        if (!target) return false;
        if (schema.obj.size() == 1u) {
            return merge_all_of_schemas(root, *target, merged_out, err, depth + 1);
        }
        /* $ref with sibling keywords: merge target and siblings */
        JsonValue base;
        if (!merge_all_of_schemas(root, *target, base, err, depth + 1)) return false;
        JsonValue sib = schema;
        sib.obj.erase("$ref");
        sib.obj_keys.erase(std::remove(sib.obj_keys.begin(), sib.obj_keys.end(), "$ref"), sib.obj_keys.end());
        JsonValue comb;
        comb.type = JsonValue::OBJECT;
        JsonValue arr;
        arr.type = JsonValue::ARRAY;
        arr.arr.push_back(std::move(base));
        arr.arr.push_back(std::move(sib));
        comb.set("allOf", std::move(arr));
        return merge_all_of_schemas(root, comb, merged_out, err, depth + 1);
    }

    const JsonValue* aov = schema.get("allOf");
    if (!aov) {
        merged_out = schema;
        return true;
    }
    if (!aov->is_array() || aov->arr.empty()) {
        err = "'allOf' must be a non-empty array of schemas";
        return false;
    }

    JsonValue acc = schema;
    acc.obj.erase("allOf");
    acc.obj_keys.erase(std::remove(acc.obj_keys.begin(), acc.obj_keys.end(), "allOf"), acc.obj_keys.end());

    for (const auto& item : aov->arr) {
        JsonValue sub;
        if (!merge_all_of_schemas(root, item, sub, err, depth + 1)) return false;
        if (!sub.is_object()) continue;

        /* Merge type */
        if (const JsonValue* st = sub.get("type")) {
            if (const JsonValue* at = acc.get("type")) {
                if (at->is_string() && st->is_string()) {
                    if (at->sval != st->sval) {
                        err = "conflicting 'type' constraints in 'allOf'";
                        return false;
                    }
                } else {
                    err = "unsupported complex 'type' intersection in 'allOf'";
                    return false;
                }
            } else {
                acc.set("type", *st);
            }
        }
        /* Merge properties */
        if (const JsonValue* sp = sub.get("properties")) {
            if (!sp->is_object()) { err = "'properties' must be an object"; return false; }
            JsonValue* ap = nullptr;
            if (acc.obj.find("properties") == acc.obj.end()) {
                JsonValue empty_obj;
                empty_obj.type = JsonValue::OBJECT;
                acc.set("properties", std::move(empty_obj));
            }
            ap = &acc.obj["properties"];
            for (const auto& k : sp->obj_keys) {
                auto it = sp->obj.find(k);
                if (it == sp->obj.end()) continue;
                if (ap->obj.find(k) == ap->obj.end()) {
                    ap->set(k, it->second);
                } else {
                    JsonValue comb;
                    comb.type = JsonValue::OBJECT;
                    JsonValue arr;
                    arr.type = JsonValue::ARRAY;
                    arr.arr.push_back(ap->obj[k]);
                    arr.arr.push_back(it->second);
                    comb.set("allOf", std::move(arr));
                    JsonValue mprop;
                    if (!merge_all_of_schemas(root, comb, mprop, err, depth + 1)) return false;
                    ap->obj[k] = std::move(mprop);
                }
            }
        }
        /* Merge required */
        if (const JsonValue* sr = sub.get("required")) {
            if (!sr->is_array()) { err = "'required' must be an array"; return false; }
            if (acc.obj.find("required") == acc.obj.end()) {
                JsonValue empty_arr;
                empty_arr.type = JsonValue::ARRAY;
                acc.set("required", std::move(empty_arr));
            }
            JsonValue& ar = acc.obj["required"];
            for (const auto& rv : sr->arr) {
                if (!rv.is_string()) { err = "'required' entries must be strings"; return false; }
                bool dup = false;
                for (const auto& ex : ar.arr) {
                    if (ex.is_string() && ex.sval == rv.sval) { dup = true; break; }
                }
                if (!dup) ar.arr.push_back(rv);
            }
        }
        /* Merge additionalProperties (false overrides true) */
        if (const JsonValue* sap = sub.get("additionalProperties")) {
            if (const JsonValue* aap = acc.get("additionalProperties")) {
                if (aap->is_bool() && !aap->bval) {
                    /* keep false */
                } else if (sap->is_bool() && !sap->bval) {
                    acc.set("additionalProperties", *sap);
                } else if (sap->is_object()) {
                    acc.set("additionalProperties", *sap);
                }
            } else {
                acc.set("additionalProperties", *sap);
            }
        }
        /* Copy remaining keywords if not conflicting */
        for (const auto& k : sub.obj_keys) {
            if (k == "type" || k == "properties" || k == "required" || k == "additionalProperties" ||
                k == "$defs" || k == "definitions" || k == "title" || k == "description" ||
                k == "$schema" || k == "$id" || k == "default" || k == "examples") {
                continue;
            }
            auto it = sub.obj.find(k);
            if (it == sub.obj.end()) continue;
            if (acc.obj.find(k) == acc.obj.end()) {
                acc.set(k, it->second);
            } else if (k == "minLength" || k == "minItems") {
                int64_t a = 0, b = 0;
                if (acc.obj[k].try_int64(a) && it->second.try_int64(b) && b > a) {
                    acc.obj[k] = it->second;
                }
            } else if (k == "maxLength" || k == "maxItems") {
                int64_t a = 0, b = 0;
                if (acc.obj[k].try_int64(a) && it->second.try_int64(b) && b < a) {
                    acc.obj[k] = it->second;
                }
            }
        }
    }
    merged_out = std::move(acc);
    return true;
}

} /* anonymous namespace */

struct SchemaCompiler {
    const JsonValue&                     root;
    std::vector<JsonSchemaGrammar::SchemaNode> nodes;
    std::vector<JsonSchemaGrammar::ObjectSpec> objects;
    std::vector<JsonSchemaGrammar::ArraySpec>  arrays;
    std::vector<JsonSchemaGrammar::StringSpec> strings;
    std::vector<std::string>             literals;
    std::vector<RegexNfa>                regexes;
    uint32_t                             any_node = 0u;
    std::unordered_map<std::string, uint32_t> ref_nodes;
    std::unordered_set<std::string>      resolving_direct_refs;
    std::string                          err;

    explicit SchemaCompiler(const JsonValue& r) : root(r) {
        any_node = alloc_node(JsonSchemaGrammar::NodeKind::ANY);
    }

    uint32_t alloc_node(JsonSchemaGrammar::NodeKind kind, uint32_t spec_idx = 0u) {
        uint32_t id = (uint32_t)nodes.size();
        JsonSchemaGrammar::SchemaNode n{};
        n.kind     = kind;
        n.spec_idx = spec_idx;
        nodes.push_back(std::move(n));
        return id;
    }

    bool compile_const_value(const JsonValue& v, uint32_t& out_id, int depth) {
        if (depth > 32) { err = "const/enum nesting too deep"; return false; }
        switch (v.type) {
            case JsonValue::NUL:
                out_id = alloc_node(JsonSchemaGrammar::NodeKind::NULL_VAL);
                return true;
            case JsonValue::BOOL: {
                uint32_t li = (uint32_t)literals.size();
                literals.push_back(v.bval ? "true" : "false");
                out_id = alloc_node(JsonSchemaGrammar::NodeKind::LITERAL_VAL, li);
                return true;
            }
            case JsonValue::NUMBER: {
                uint32_t li = (uint32_t)literals.size();
                literals.push_back(v.to_json(false));
                out_id = alloc_node(JsonSchemaGrammar::NodeKind::LITERAL_VAL, li);
                return true;
            }
            case JsonValue::STRING: {
                uint32_t li = (uint32_t)literals.size();
                literals.push_back(json_escape(v.sval));
                out_id = alloc_node(JsonSchemaGrammar::NodeKind::LITERAL_VAL, li);
                return true;
            }
            case JsonValue::ARRAY: {
                JsonSchemaGrammar::ArraySpec as{};
                as.has_items = false;
                as.min_items = (uint32_t)v.arr.size();
                as.max_items = (int32_t)v.arr.size();
                as.prefix_items.reserve(v.arr.size());
                for (const auto& elem : v.arr) {
                    uint32_t eid = 0u;
                    if (!compile_const_value(elem, eid, depth + 1)) return false;
                    as.prefix_items.push_back(eid);
                }
                uint32_t si = (uint32_t)arrays.size();
                arrays.push_back(std::move(as));
                out_id = alloc_node(JsonSchemaGrammar::NodeKind::ARRAY_VAL, si);
                return true;
            }
            case JsonValue::OBJECT: {
                JsonSchemaGrammar::ObjectSpec os{};
                os.allow_additional = false;
                const auto& keys = v.obj_keys;
                for (const auto& k : keys) {
                    auto it = v.obj.find(k);
                    if (it == v.obj.end()) continue;
                    uint32_t vid = 0u;
                    if (!compile_const_value(it->second, vid, depth + 1)) return false;
                    size_t idx = os.props.size();
                    os.props.push_back({k, json_escape(k), vid, true});
                    if (idx < 64u) os.req_mask_lo |= (1ull << idx);
                    else {
                        if (os.req_extra.size() <= idx - 64u) os.req_extra.resize(idx - 63u, 0u);
                        os.req_extra[idx - 64u] = 1u;
                    }
                }
                uint32_t si = (uint32_t)objects.size();
                objects.push_back(std::move(os));
                out_id = alloc_node(JsonSchemaGrammar::NodeKind::OBJECT_VAL, si);
                return true;
            }
        }
        err = "unknown JSON value type in const/enum";
        return false;
    }

    bool compile_typed(const JsonValue& s, std::string_view type_name, uint32_t target_id, int depth) {
        if (type_name == "null") {
            nodes[target_id].kind = JsonSchemaGrammar::NodeKind::NULL_VAL;
            return true;
        }
        if (type_name == "boolean") {
            nodes[target_id].kind = JsonSchemaGrammar::NodeKind::BOOL_VAL;
            return true;
        }
        if (type_name == "integer") {
            nodes[target_id].kind = JsonSchemaGrammar::NodeKind::INTEGER_VAL;
            return true;
        }
        if (type_name == "number") {
            nodes[target_id].kind = JsonSchemaGrammar::NodeKind::NUMBER_VAL;
            return true;
        }
        if (type_name == "string") {
            JsonSchemaGrammar::StringSpec ss{};
            if (const JsonValue* mlv = s.get("minLength")) {
                int64_t iv = 0;
                if (!mlv->try_int64(iv) || iv < 0 || iv > 1000000) {
                    err = "'minLength' must be a non-negative integer";
                    return false;
                }
                ss.min_len = (uint32_t)iv;
            }
            if (const JsonValue* xlv = s.get("maxLength")) {
                int64_t iv = 0;
                if (!xlv->try_int64(iv) || iv < 0 || iv > 1000000) {
                    err = "'maxLength' must be a non-negative integer";
                    return false;
                }
                ss.max_len = (int32_t)iv;
            }
            if (ss.max_len >= 0 && ss.min_len > (uint32_t)ss.max_len) {
                err = "'minLength' cannot exceed 'maxLength'";
                return false;
            }
            if (const JsonValue* pv = s.get("pattern")) {
                if (!pv->is_string()) { err = "'pattern' must be a string"; return false; }
                RegexNfa nfa;
                if (!RegexNfa::compile(pv->sval, /*anchored=*/false, nfa, err)) {
                    err = "unsupported or invalid 'pattern': " + err;
                    return false;
                }
                ss.regex_id = (int32_t)regexes.size();
                regexes.push_back(std::move(nfa));
            }
            if (const JsonValue* fv = s.get("format")) {
                if (!fv->is_string()) { err = "'format' must be a string"; return false; }
                if (const char* fpat = format_regex_pattern(fv->sval)) {
                    RegexNfa nfa;
                    if (!RegexNfa::compile(fpat, /*anchored=*/true, nfa, err)) {
                        err = "internal format compile error: " + err;
                        return false;
                    }
                    ss.format_regex_id = (int32_t)regexes.size();
                    regexes.push_back(std::move(nfa));
                }
            }
            uint32_t si = (uint32_t)strings.size();
            strings.push_back(std::move(ss));
            nodes[target_id].kind     = JsonSchemaGrammar::NodeKind::STRING_VAL;
            nodes[target_id].spec_idx = si;
            return true;
        }
        if (type_name == "object") {
            JsonSchemaGrammar::ObjectSpec os{};
            os.allow_additional = true;
            os.additional_node  = any_node;

            if (const JsonValue* apv = s.get("additionalProperties")) {
                if (apv->is_bool()) {
                    os.allow_additional = apv->bval;
                    os.additional_node  = any_node;
                } else if (apv->is_object()) {
                    os.allow_additional = true;
                    uint32_t aid = 0u;
                    if (!compile_schema(*apv, aid, depth + 1)) return false;
                    os.additional_node = aid;
                } else {
                    err = "'additionalProperties' must be a boolean or schema object";
                    return false;
                }
            }

            std::unordered_map<std::string, size_t> key_to_idx;
            if (const JsonValue* props_v = s.get("properties")) {
                if (!props_v->is_object()) { err = "'properties' must be an object"; return false; }
                for (const auto& k : props_v->obj_keys) {
                    auto it = props_v->obj.find(k);
                    if (it == props_v->obj.end()) continue;
                    uint32_t pid = 0u;
                    if (!compile_schema(it->second, pid, depth + 1)) return false;
                    key_to_idx[k] = os.props.size();
                    os.props.push_back({k, json_escape(k), pid, false});
                }
            }

            if (const JsonValue* req_v = s.get("required")) {
                if (!req_v->is_array()) { err = "'required' must be an array of strings"; return false; }
                for (const auto& rv : req_v->arr) {
                    if (!rv.is_string()) { err = "each entry in 'required' must be a string"; return false; }
                    auto it = key_to_idx.find(rv.sval);
                    size_t idx = 0u;
                    if (it == key_to_idx.end()) {
                        if (!os.allow_additional) {
                            err = "required property '" + rv.sval +
                                  "' is not in 'properties' while 'additionalProperties' is false";
                            return false;
                        }
                        idx = os.props.size();
                        key_to_idx[rv.sval] = idx;
                        os.props.push_back({rv.sval, json_escape(rv.sval), os.additional_node, true});
                    } else {
                        idx = it->second;
                        os.props[idx].required = true;
                    }
                    if (idx < 64u) {
                        os.req_mask_lo |= (1ull << idx);
                    } else {
                        if (os.req_extra.size() <= idx - 64u) os.req_extra.resize(idx - 63u, 0u);
                        os.req_extra[idx - 64u] = 1u;
                    }
                }
            }

            uint32_t si = (uint32_t)objects.size();
            objects.push_back(std::move(os));
            nodes[target_id].kind     = JsonSchemaGrammar::NodeKind::OBJECT_VAL;
            nodes[target_id].spec_idx = si;
            return true;
        }
        if (type_name == "array") {
            JsonSchemaGrammar::ArraySpec as{};
            as.has_items  = true;
            as.items_node = any_node;

            if (const JsonValue* piv = s.get("prefixItems")) {
                if (!piv->is_array()) { err = "'prefixItems' must be an array of schemas"; return false; }
                for (const auto& elem : piv->arr) {
                    uint32_t eid = 0u;
                    if (!compile_schema(elem, eid, depth + 1)) return false;
                    as.prefix_items.push_back(eid);
                }
            }
            if (const JsonValue* iv = s.get("items")) {
                if (iv->is_bool()) {
                    as.has_items  = iv->bval;
                    as.items_node = any_node;
                } else if (iv->is_object()) {
                    uint32_t iid = 0u;
                    if (!compile_schema(*iv, iid, depth + 1)) return false;
                    as.has_items  = true;
                    as.items_node = iid;
                } else if (iv->is_array()) {
                    /* Draft-7 tuple validation syntax: items: [schema0, schema1, ...] */
                    for (const auto& elem : iv->arr) {
                        uint32_t eid = 0u;
                        if (!compile_schema(elem, eid, depth + 1)) return false;
                        as.prefix_items.push_back(eid);
                    }
                    if (const JsonValue* aiv = s.get("additionalItems")) {
                        if (aiv->is_bool()) {
                            as.has_items = aiv->bval;
                        } else if (aiv->is_object()) {
                            uint32_t aid = 0u;
                            if (!compile_schema(*aiv, aid, depth + 1)) return false;
                            as.has_items  = true;
                            as.items_node = aid;
                        } else {
                            err = "'additionalItems' must be a boolean or schema object";
                            return false;
                        }
                    }
                } else {
                    err = "'items' must be a schema object, boolean, or array";
                    return false;
                }
            }
            if (const JsonValue* mnv = s.get("minItems")) {
                int64_t mv = 0;
                if (!mnv->try_int64(mv) || mv < 0 || mv > 1000000) {
                    err = "'minItems' must be a non-negative integer";
                    return false;
                }
                as.min_items = (uint32_t)mv;
            }
            if (const JsonValue* mxv = s.get("maxItems")) {
                int64_t mv = 0;
                if (!mxv->try_int64(mv) || mv < 0 || mv > 1000000) {
                    err = "'maxItems' must be a non-negative integer";
                    return false;
                }
                as.max_items = (int32_t)mv;
            }
            if (!as.has_items) {
                int32_t cap = (int32_t)as.prefix_items.size();
                if (as.max_items < 0 || cap < as.max_items) as.max_items = cap;
            }
            if (as.max_items >= 0 && as.min_items > (uint32_t)as.max_items) {
                err = "'minItems' cannot exceed effective 'maxItems'";
                return false;
            }
            uint32_t si = (uint32_t)arrays.size();
            arrays.push_back(std::move(as));
            nodes[target_id].kind     = JsonSchemaGrammar::NodeKind::ARRAY_VAL;
            nodes[target_id].spec_idx = si;
            return true;
        }
        err = "unsupported JSON Schema type '" + std::string(type_name) + "'";
        return false;
    }

    bool compile_schema(const JsonValue& raw_s, uint32_t& out_id, int depth) {
        if (depth > 64) {
            err = "schema nesting exceeds maximum depth";
            return false;
        }
        if (raw_s.is_bool()) {
            if (!raw_s.bval) {
                err = "schema 'false' is unsatisfiable";
                return false;
            }
            out_id = any_node;
            return true;
        }
        if (!raw_s.is_object()) {
            err = "JSON Schema must be an object or boolean";
            return false;
        }

        /* Handle pure local $ref with memoization so recursive/cyclic schemas never hang or OOM */
        if (const JsonValue* rv = raw_s.get("$ref")) {
            if (!rv->is_string()) { err = "'$ref' must be a string"; return false; }
            const std::string& ref_str = rv->sval;
            if (raw_s.obj.size() == 1u) {
                auto it = ref_nodes.find(ref_str);
                if (it != ref_nodes.end()) {
                    if (resolving_direct_refs.count(ref_str) != 0u) {
                        err = "direct cyclic $ref with no intervening structure: '" + ref_str + "'";
                        return false;
                    }
                    out_id = it->second;
                    return true;
                }
                const JsonValue* target = resolve_local_ref(root, ref_str, err);
                if (!target) return false;
                uint32_t placeholder = alloc_node(JsonSchemaGrammar::NodeKind::ANY);
                ref_nodes[ref_str] = placeholder;
                resolving_direct_refs.insert(ref_str);
                bool ok = compile_schema_into(*target, placeholder, depth + 1, /*clear_direct_ref=*/&ref_str);
                resolving_direct_refs.erase(ref_str);
                if (!ok) return false;
                out_id = placeholder;
                return true;
            }
        }

        uint32_t nid = alloc_node(JsonSchemaGrammar::NodeKind::ANY);
        if (!compile_schema_into(raw_s, nid, depth, nullptr)) return false;
        out_id = nid;
        return true;
    }

    bool compile_schema_into(const JsonValue& raw_s, uint32_t target_id, int depth,
                             const std::string* active_ref) {
        if (raw_s.is_bool()) {
            if (!raw_s.bval) { err = "schema 'false' is unsatisfiable"; return false; }
            nodes[target_id].kind = JsonSchemaGrammar::NodeKind::ANY;
            return true;
        }
        if (!raw_s.is_object()) {
            err = "JSON Schema must be an object or boolean";
            return false;
        }

        /* Merge allOf / sibling-$ref if present */
        JsonValue merged_storage;
        const JsonValue* sp = &raw_s;
        if (raw_s.get("allOf") != nullptr ||
            (raw_s.get("$ref") != nullptr && raw_s.obj.size() > 1u)) {
            if (!merge_all_of_schemas(root, raw_s, merged_storage, err, depth)) return false;
            sp = &merged_storage;
        } else if (raw_s.get("$ref") != nullptr) {
            /* Direct $ref pointing to another $ref */
            uint32_t rid = 0u;
            if (!compile_schema(raw_s, rid, depth + 1)) return false;
            nodes[target_id] = nodes[rid];
            return true;
        }
        const JsonValue& s = *sp;

        /* Reject explicitly unsupported schema keywords rather than silently ignoring */
        if (s.get("not") != nullptr) {
            err = "unsupported JSON Schema keyword 'not'";
            return false;
        }
        if (s.get("patternProperties") != nullptr) {
            err = "unsupported JSON Schema keyword 'patternProperties'";
            return false;
        }
        if (s.get("if") != nullptr || s.get("then") != nullptr || s.get("else") != nullptr) {
            err = "unsupported conditional JSON Schema keywords 'if'/'then'/'else'";
            return false;
        }

        /* Once we have an intervening structural keyword (not another direct $ref), clear direct-cycle guard */
        if (active_ref) {
            resolving_direct_refs.erase(*active_ref);
        }

        /* 1. const */
        if (const JsonValue* cv = s.get("const")) {
            uint32_t cid = 0u;
            if (!compile_const_value(*cv, cid, depth + 1)) return false;
            nodes[target_id] = nodes[cid];
            return true;
        }

        /* 2. enum */
        if (const JsonValue* ev = s.get("enum")) {
            if (!ev->is_array() || ev->arr.empty()) {
                err = "'enum' must be a non-empty array";
                return false;
            }
            /* Optional type filter if 'type' is also specified */
            std::vector<std::string> allowed_types;
            if (const JsonValue* tv = s.get("type")) {
                if (tv->is_string()) {
                    if (!is_valid_schema_type_name(tv->sval)) {
                        err = "invalid JSON Schema type '" + tv->sval + "'";
                        return false;
                    }
                    allowed_types.push_back(tv->sval);
                } else if (tv->is_array() && !tv->arr.empty()) {
                    for (const auto& te : tv->arr) {
                        if (!te.is_string() || !is_valid_schema_type_name(te.sval)) {
                            err = "invalid entry in JSON Schema 'type' array";
                            return false;
                        }
                        allowed_types.push_back(te.sval);
                    }
                } else {
                    err = "'type' must be a string or non-empty array of type strings";
                    return false;
                }
            }
            std::vector<uint32_t> kids;
            for (const auto& item : ev->arr) {
                if (!allowed_types.empty()) {
                    bool matches = false;
                    for (const auto& tn : allowed_types) {
                        if (json_value_matches_type(item, tn)) { matches = true; break; }
                    }
                    if (!matches) continue;
                }
                uint32_t kid = 0u;
                if (!compile_const_value(item, kid, depth + 1)) return false;
                kids.push_back(kid);
            }
            if (kids.empty()) {
                err = "'enum' has no values matching 'type'";
                return false;
            }
            if (kids.size() == 1u) {
                nodes[target_id] = nodes[kids[0]];
            } else {
                nodes[target_id].kind     = JsonSchemaGrammar::NodeKind::ANY_OF;
                nodes[target_id].children = std::move(kids);
            }
            return true;
        }

        /* 3. anyOf / oneOf */
        const JsonValue* any_v = s.get("anyOf");
        const JsonValue* one_v = s.get("oneOf");
        if (any_v && one_v) {
            err = "simultaneous 'anyOf' and 'oneOf' on the same schema node is not supported";
            return false;
        }
        if (any_v || one_v) {
            const JsonValue* uv = any_v ? any_v : one_v;
            const char* kw = any_v ? "anyOf" : "oneOf";
            if (!uv->is_array() || uv->arr.empty()) {
                err = std::string("'") + kw + "' must be a non-empty array";
                return false;
            }
            std::vector<uint32_t> kids;
            for (const auto& alt : uv->arr) {
                if (alt.is_bool() && !alt.bval) continue; /* prune unsatisfiable false branch */
                uint32_t kid = 0u;
                if (!compile_schema(alt, kid, depth + 1)) return false;
                kids.push_back(kid);
            }
            if (kids.empty()) {
                err = std::string("'") + kw + "' has no satisfiable branches";
                return false;
            }
            if (kids.size() == 1u) {
                nodes[target_id] = nodes[kids[0]];
            } else {
                nodes[target_id].kind = any_v
                    ? JsonSchemaGrammar::NodeKind::ANY_OF
                    : JsonSchemaGrammar::NodeKind::ONE_OF;
                nodes[target_id].children = std::move(kids);
            }
            return true;
        }

        /* 4. Explicit 'type' (string or array of strings) */
        if (const JsonValue* tv = s.get("type")) {
            if (tv->is_string()) {
                if (!is_valid_schema_type_name(tv->sval)) {
                    err = "invalid JSON Schema type '" + tv->sval + "'";
                    return false;
                }
                return compile_typed(s, tv->sval, target_id, depth);
            }
            if (tv->is_array()) {
                if (tv->arr.empty()) {
                    err = "'type' array must be non-empty";
                    return false;
                }
                std::vector<uint32_t> kids;
                std::unordered_set<std::string> seen_t;
                for (const auto& te : tv->arr) {
                    if (!te.is_string() || !is_valid_schema_type_name(te.sval)) {
                        err = "invalid entry in JSON Schema 'type' array";
                        return false;
                    }
                    if (!seen_t.insert(te.sval).second) continue;
                    uint32_t kid = alloc_node(JsonSchemaGrammar::NodeKind::ANY);
                    if (!compile_typed(s, te.sval, kid, depth + 1)) return false;
                    kids.push_back(kid);
                }
                if (kids.size() == 1u) {
                    nodes[target_id] = nodes[kids[0]];
                } else {
                    nodes[target_id].kind     = JsonSchemaGrammar::NodeKind::ANY_OF;
                    nodes[target_id].children = std::move(kids);
                }
                return true;
            }
            err = "'type' must be a string or array of strings";
            return false;
        }

        /* 5. Infer type when omitted from structural keywords */
        if (s.get("properties") || s.get("required") || s.get("additionalProperties")) {
            return compile_typed(s, "object", target_id, depth);
        }
        if (s.get("items") || s.get("prefixItems") || s.get("minItems") || s.get("maxItems")) {
            return compile_typed(s, "array", target_id, depth);
        }
        if (s.get("minLength") || s.get("maxLength") || s.get("pattern") || s.get("format")) {
            return compile_typed(s, "string", target_id, depth);
        }

        /* 6. Empty/unconstrained schema `{}` -> ANY JSON value */
        nodes[target_id].kind = JsonSchemaGrammar::NodeKind::ANY;
        return true;
    }
};

std::shared_ptr<const JsonSchemaGrammar> JsonSchemaGrammar::compile(
    const JsonValue& schema, std::string& err)
{
    SchemaCompiler sc(schema);
    uint32_t root_id = 0u;
    if (!sc.compile_schema(schema, root_id, 0)) {
        err = sc.err;
        return nullptr;
    }
    auto g = std::make_shared<JsonSchemaGrammar>();
    g->root_node_ = root_id;
    g->any_node_  = sc.any_node;
    g->nodes_     = std::move(sc.nodes);
    g->objects_   = std::move(sc.objects);
    g->arrays_    = std::move(sc.arrays);
    g->strings_   = std::move(sc.strings);
    g->literals_  = std::move(sc.literals);
    g->regexes_   = std::move(sc.regexes);
    return g;
}

std::shared_ptr<const JsonSchemaGrammar> JsonSchemaGrammar::compile_json_object(std::string& err) {
    JsonValue s;
    s.type = JsonValue::OBJECT;
    JsonValue tv;
    tv.type = JsonValue::STRING;
    tv.sval = "object";
    s.set("type", std::move(tv));
    return compile(s, err);
}

/* ============================================================================
 * 3. Incremental Byte-Level Parser State Machine
 * ============================================================================ */

namespace {

enum FrameKind : uint8_t {
    FK_NULL = 0,
    FK_BOOL,
    FK_INTEGER,
    FK_NUMBER,
    FK_STRING,
    FK_OBJECT,
    FK_ARRAY,
    FK_LITERAL,
    FK_ANY,
    FK_ONE_OF_MARKER
};

/* Phases for FK_STRING (and FK_OBJECT key string) */
enum StrPhase : uint8_t {
    STR_OPEN_QUOTE = 0,
    STR_BODY,
    STR_UTF8_CONT,
    STR_ESCAPE,
    STR_UHEX1,
    STR_UHEX2,
    STR_UHEX3,
    STR_UHEX4,
    STR_SURR_BS,
    STR_SURR_U,
    STR_SURR_H1,
    STR_SURR_H2,
    STR_SURR_H3,
    STR_SURR_H4
};

enum Utf8ContClass : uint8_t {
    UTF8_ANY = 0, /* 80..BF */
    UTF8_E0  = 1, /* A0..BF */
    UTF8_ED  = 2, /* 80..9F */
    UTF8_F0  = 3, /* 90..BF */
    UTF8_F4  = 4  /* 80..8F */
};

static inline bool utf8_cont_valid(uint8_t b, uint8_t cls) {
    switch (cls) {
        case UTF8_ANY: return b >= 0x80u && b <= 0xBFu;
        case UTF8_E0:  return b >= 0xA0u && b <= 0xBFu;
        case UTF8_ED:  return b >= 0x80u && b <= 0x9Fu;
        case UTF8_F0:  return b >= 0x90u && b <= 0xBFu;
        case UTF8_F4:  return b >= 0x80u && b <= 0x8Fu;
        default:       return false;
    }
}

static inline bool utf8_lead_classify(uint8_t b, uint8_t& rem_out, uint8_t& cls_out) {
    if (b >= 0xC2u && b <= 0xDFu) { rem_out = 1u; cls_out = UTF8_ANY; return true; }
    if (b == 0xE0u)               { rem_out = 2u; cls_out = UTF8_E0;  return true; }
    if ((b >= 0xE1u && b <= 0xECu) || (b >= 0xEEu && b <= 0xEFu)) {
        rem_out = 2u; cls_out = UTF8_ANY; return true;
    }
    if (b == 0xEDu)               { rem_out = 2u; cls_out = UTF8_ED;  return true; }
    if (b == 0xF0u)               { rem_out = 3u; cls_out = UTF8_F0;  return true; }
    if (b >= 0xF1u && b <= 0xF3u) { rem_out = 3u; cls_out = UTF8_ANY; return true; }
    if (b == 0xF4u)               { rem_out = 3u; cls_out = UTF8_F4;  return true; }
    return false;
}

/* Phases for FK_INTEGER / FK_NUMBER */
enum NumPhase : uint8_t {
    NUM_START = 0,
    NUM_AFTER_SIGN,
    NUM_ZERO,
    NUM_INT,
    NUM_DOT,
    NUM_FRAC,
    NUM_EXP_SIGN,
    NUM_EXP_NEED_DIGIT,
    NUM_EXP_DIGITS
};

static inline bool num_phase_accepting(uint8_t ph) {
    return ph == NUM_ZERO || ph == NUM_INT || ph == NUM_FRAC || ph == NUM_EXP_DIGITS;
}

/* Phases for FK_OBJECT */
enum ObjPhase : uint8_t {
    OBJ_OPEN_BRACE = 0,
    OBJ_FIRST_KEY_OR_CLOSE,
    OBJ_AFTER_COMMA_WS,
    OBJ_KEY_KNOWN,
    /* Additional-properties arbitrary key string sub-phases */
    OBJ_KEY_ANY_BODY,
    OBJ_KEY_ANY_UTF8_CONT,
    OBJ_KEY_ANY_ESCAPE,
    OBJ_KEY_ANY_UHEX1,
    OBJ_KEY_ANY_UHEX2,
    OBJ_KEY_ANY_UHEX3,
    OBJ_KEY_ANY_UHEX4,
    OBJ_KEY_ANY_SURR_BS,
    OBJ_KEY_ANY_SURR_U,
    OBJ_KEY_ANY_SURR_H1,
    OBJ_KEY_ANY_SURR_H2,
    OBJ_KEY_ANY_SURR_H3,
    OBJ_KEY_ANY_SURR_H4,
    OBJ_AFTER_KEY_WS,
    OBJ_AFTER_COLON_WS,
    OBJ_AFTER_VALUE_WS
};

/* Phases for FK_ARRAY */
enum ArrPhase : uint8_t {
    ARR_OPEN_BRACKET = 0,
    ARR_FIRST_ELEM_OR_CLOSE,
    ARR_AFTER_ELEM_WS,
    ARR_AFTER_COMMA_WS
};

static inline bool obj_all_required_seen(const JsonSchemaGrammar::ObjectSpec& spec,
                                         const JsonSchemaGrammar::Frame& f) {
    if ((f.mask0 & spec.req_mask_lo) != spec.req_mask_lo) return false;
    if (!spec.req_extra.empty()) {
        if (!f.ext) return false;
        for (size_t i = 0u; i < spec.req_extra.size(); ++i) {
            if (spec.req_extra[i] && (i >= f.ext->seen_extra.size() || !f.ext->seen_extra[i])) {
                return false;
            }
        }
    }
    return true;
}

static inline bool obj_has_unused_prop(const JsonSchemaGrammar::ObjectSpec& spec,
                                       const JsonSchemaGrammar::Frame& f) {
    const size_t np = spec.props.size();
    const size_t lo_n = std::min<size_t>(np, 64u);
    if (lo_n > 0u) {
        const uint64_t all_lo = (lo_n == 64u) ? ~0ull : ((1ull << lo_n) - 1ull);
        if ((f.mask0 & all_lo) != all_lo) return true;
    }
    if (np > 64u) {
        const size_t hi_n = np - 64u;
        if (!f.ext) return true;
        for (size_t i = 0u; i < hi_n; ++i) {
            if (i >= f.ext->seen_extra.size() || !f.ext->seen_extra[i]) return true;
        }
    }
    return false;
}

static inline bool obj_prop_is_seen(const JsonSchemaGrammar::Frame& f, size_t idx) {
    if (idx < 64u) return ((f.mask0 >> idx) & 1ull) != 0ull;
    size_t ei = idx - 64u;
    return f.ext && ei < f.ext->seen_extra.size() && f.ext->seen_extra[ei] != 0u;
}

static inline void obj_mark_prop_seen(JsonSchemaGrammar::Frame& f, size_t idx, size_t total_props) {
    if (idx < 64u) {
        f.mask0 |= (1ull << idx);
    } else {
        auto ne = f.ext ? std::make_shared<JsonSchemaGrammar::FrameExt>(*f.ext)
                        : std::make_shared<JsonSchemaGrammar::FrameExt>();
        if (ne->seen_extra.size() < total_props - 64u) {
            ne->seen_extra.resize(total_props - 64u, 0u);
        }
        ne->seen_extra[idx - 64u] = 1u;
        f.ext = std::move(ne);
    }
}

static inline void obj_init_cand_masks(const JsonSchemaGrammar::ObjectSpec& spec,
                                       JsonSchemaGrammar::Frame& f) {
    const size_t np = spec.props.size();
    const size_t lo_n = std::min<size_t>(np, 64u);
    const uint64_t all_lo = (lo_n == 0u) ? 0ull : ((lo_n == 64u) ? ~0ull : ((1ull << lo_n) - 1ull));
    f.mask1 = all_lo & ~f.mask0;
    if (np > 64u) {
        const size_t hi_n = np - 64u;
        auto ne = f.ext ? std::make_shared<JsonSchemaGrammar::FrameExt>(*f.ext)
                        : std::make_shared<JsonSchemaGrammar::FrameExt>();
        ne->cand_extra.assign(hi_n, 1u);
        for (size_t i = 0u; i < hi_n && i < ne->seen_extra.size(); ++i) {
            if (ne->seen_extra[i]) ne->cand_extra[i] = 0u;
        }
        f.ext = std::move(ne);
    }
}

static inline bool obj_key_used_any(const JsonSchemaGrammar::ObjectSpec& spec,
                                    const JsonSchemaGrammar::Frame& f,
                                    const std::string& key,
                                    int32_t& matched_prop_idx) {
    matched_prop_idx = -1;
    for (size_t i = 0u; i < spec.props.size(); ++i) {
        if (spec.props[i].key == key) {
            matched_prop_idx = (int32_t)i;
            return obj_prop_is_seen(f, i);
        }
    }
    return f.ext && f.ext->used_extra_keys.count(key) != 0u;
}

static inline uint32_t count_container_depth(const JsonSchemaGrammar::Branch& br) {
    uint32_t d = 0u;
    for (const auto& f : br.stack) {
        if (f.kind == FK_OBJECT || f.kind == FK_ARRAY) ++d;
    }
    return d;
}

} /* anonymous namespace */

bool JsonSchemaGrammar::FrameExt::operator==(const FrameExt& o) const {
    return has_regex == o.has_regex &&
           has_format == o.has_format &&
           (!has_regex || regex_state == o.regex_state) &&
           (!has_format || format_state == o.format_state) &&
           seen_extra == o.seen_extra &&
           cand_extra == o.cand_extra &&
           used_extra_keys == o.used_extra_keys &&
           cur_key_buf == o.cur_key_buf &&
           utf8_acc_len == o.utf8_acc_len &&
           std::memcmp(utf8_acc, o.utf8_acc, utf8_acc_len) == 0;
}

bool JsonSchemaGrammar::Frame::operator==(const Frame& o) const {
    if (node_id != o.node_id || kind != o.kind || phase != o.phase ||
        sub != o.sub || count != o.count || aux != o.aux ||
        mask0 != o.mask0 || mask1 != o.mask1) {
        return false;
    }
    if (ext == o.ext) return true;
    if (!ext || !o.ext) return false;
    return *ext == *o.ext;
}

bool JsonSchemaGrammar::Branch::operator==(const Branch& o) const {
    return root_started == o.root_started &&
           root_done == o.root_done &&
           ws_run == o.ws_run &&
           stack == o.stack;
}

void JsonSchemaGrammar::push_node_branches(Branch base, uint32_t node_id, std::vector<Branch>& out) const {
    if (out.size() >= MAX_BRANCHES) return;
    if (base.stack.size() >= MAX_NESTING_DEPTH * 2u + 8u) return;

    const SchemaNode& n = nodes_[node_id];
    switch (n.kind) {
        case NodeKind::ANY_OF:
            for (uint32_t child : n.children) {
                if (out.size() >= MAX_BRANCHES) break;
                push_node_branches(base, child, out);
            }
            return;
        case NodeKind::ONE_OF:
            for (uint32_t ai = 0u; ai < (uint32_t)n.children.size(); ++ai) {
                if (out.size() >= MAX_BRANCHES) break;
                Branch b2 = base;
                Frame mk{};
                mk.node_id = node_id;
                mk.kind    = FK_ONE_OF_MARKER;
                mk.aux     = ai;
                b2.stack.push_back(std::move(mk));
                push_node_branches(std::move(b2), n.children[ai], out);
            }
            return;
        case NodeKind::ANY: {
            Frame f{};
            f.node_id = node_id;
            f.kind    = FK_ANY;
            base.stack.push_back(std::move(f));
            out.push_back(std::move(base));
            return;
        }
        case NodeKind::NULL_VAL: {
            Frame f{};
            f.node_id = node_id;
            f.kind    = FK_NULL;
            base.stack.push_back(std::move(f));
            out.push_back(std::move(base));
            return;
        }
        case NodeKind::BOOL_VAL: {
            Frame f{};
            f.node_id = node_id;
            f.kind    = FK_BOOL;
            base.stack.push_back(std::move(f));
            out.push_back(std::move(base));
            return;
        }
        case NodeKind::INTEGER_VAL: {
            Frame f{};
            f.node_id = node_id;
            f.kind    = FK_INTEGER;
            f.phase   = NUM_START;
            base.stack.push_back(std::move(f));
            out.push_back(std::move(base));
            return;
        }
        case NodeKind::NUMBER_VAL: {
            Frame f{};
            f.node_id = node_id;
            f.kind    = FK_NUMBER;
            f.phase   = NUM_START;
            base.stack.push_back(std::move(f));
            out.push_back(std::move(base));
            return;
        }
        case NodeKind::STRING_VAL: {
            Frame f{};
            f.node_id = node_id;
            f.kind    = FK_STRING;
            f.phase   = STR_OPEN_QUOTE;
            base.stack.push_back(std::move(f));
            out.push_back(std::move(base));
            return;
        }
        case NodeKind::OBJECT_VAL: {
            if (count_container_depth(base) >= MAX_NESTING_DEPTH) return;
            Frame f{};
            f.node_id = node_id;
            f.kind    = FK_OBJECT;
            f.phase   = OBJ_OPEN_BRACE;
            base.stack.push_back(std::move(f));
            out.push_back(std::move(base));
            return;
        }
        case NodeKind::ARRAY_VAL: {
            if (count_container_depth(base) >= MAX_NESTING_DEPTH) return;
            Frame f{};
            f.node_id = node_id;
            f.kind    = FK_ARRAY;
            f.phase   = ARR_OPEN_BRACKET;
            base.stack.push_back(std::move(f));
            out.push_back(std::move(base));
            return;
        }
        case NodeKind::LITERAL_VAL: {
            Frame f{};
            f.node_id = node_id;
            f.kind    = FK_LITERAL;
            f.sub     = 0u;
            base.stack.push_back(std::move(f));
            out.push_back(std::move(base));
            return;
        }
    }
}

void JsonSchemaGrammar::pop_completed_value(Branch br, std::vector<Branch>& out) const {
    if (br.stack.empty()) return;
    br.stack.pop_back();
    br.ws_run = 0u;

    /* Pop any transparent ONE_OF markers: tag them by keeping marker phase=1 until
     * apply_one_of_filter runs at the end of the byte step! */
    while (!br.stack.empty() && br.stack.back().kind == FK_ONE_OF_MARKER) {
        if (br.stack.back().phase == 0u) {
            /* Mark as just-completed (phase=1) so apply_one_of_filter can check exclusivity! */
            br.stack.back().phase = 1u;
            out.push_back(std::move(br));
            return;
        }
        br.stack.pop_back();
    }

    if (br.stack.empty()) {
        br.root_done = true;
        out.push_back(std::move(br));
        return;
    }

    Frame& parent = br.stack.back();
    if (parent.kind == FK_OBJECT) {
        parent.phase = OBJ_AFTER_VALUE_WS;
        out.push_back(std::move(br));
    } else if (parent.kind == FK_ARRAY) {
        parent.count += 1u;
        parent.phase  = ARR_AFTER_ELEM_WS;
        out.push_back(std::move(br));
    }
}

void JsonSchemaGrammar::apply_one_of_filter(std::vector<Branch>& branches) const {
    /* Iteratively resolve any branches sitting on a completed FK_ONE_OF_MARKER (phase == 1).
     * For the same (one_of_node_id, parent_stack_below_marker), if > 1 distinct alternatives
     * completed simultaneously, discard all of them (exclusive oneOf violation!). */
    bool any_marker = true;
    while (any_marker && !branches.empty()) {
        any_marker = false;
        for (const auto& br : branches) {
            if (!br.stack.empty() && br.stack.back().kind == FK_ONE_OF_MARKER &&
                br.stack.back().phase == 1u) {
                any_marker = true;
                break;
            }
        }
        if (!any_marker) break;

        std::vector<Branch> next;
        next.reserve(branches.size());
        std::vector<uint8_t> consumed(branches.size(), 0u);

        for (size_t i = 0u; i < branches.size(); ++i) {
            if (consumed[i]) continue;
            const Branch& bi = branches[i];
            if (bi.stack.empty() || bi.stack.back().kind != FK_ONE_OF_MARKER ||
                bi.stack.back().phase != 1u) {
                next.push_back(bi);
                consumed[i] = 1u;
                continue;
            }
            const uint32_t oof_node = bi.stack.back().node_id;
            std::unordered_set<uint32_t> alts;
            alts.insert(bi.stack.back().aux);
            std::vector<size_t> group = {i};
            consumed[i] = 1u;

            for (size_t j = i + 1u; j < branches.size(); ++j) {
                if (consumed[j]) continue;
                const Branch& bj = branches[j];
                if (bj.stack.size() != bi.stack.size()) continue;
                if (bj.stack.back().kind != FK_ONE_OF_MARKER ||
                    bj.stack.back().phase != 1u ||
                    bj.stack.back().node_id != oof_node) {
                    continue;
                }
                bool same_parent = (bj.root_started == bi.root_started && bj.root_done == bi.root_done);
                for (size_t k = 0u; same_parent && k + 1u < bi.stack.size(); ++k) {
                    if (!(bj.stack[k] == bi.stack[k])) same_parent = false;
                }
                if (same_parent) {
                    alts.insert(bj.stack.back().aux);
                    group.push_back(j);
                    consumed[j] = 1u;
                }
            }

            if (alts.size() == 1u) {
                /* Exactly one alternative of this oneOf matched -> pop the marker! */
                Branch promoted = branches[group[0]];
                pop_completed_value(std::move(promoted), next);
            }
            /* If alts.size() > 1: multiple oneOf alternatives matched -> reject all! */
        }
        branches = std::move(next);
    }
}

void JsonSchemaGrammar::dedup_branches(std::vector<Branch>& branches) const {
    if (branches.size() <= 1u) return;
    std::vector<Branch> uniq;
    uniq.reserve(branches.size());
    for (auto& br : branches) {
        bool dup = false;
        for (const auto& ex : uniq) {
            if (ex == br) { dup = true; break; }
        }
        if (!dup) {
            uniq.push_back(std::move(br));
            if (uniq.size() >= MAX_BRANCHES) break;
        }
    }
    branches = std::move(uniq);
}

JsonSchemaGrammar::ParserState JsonSchemaGrammar::initial_state() const {
    ParserState st{};
    Branch root_br{};
    root_br.root_started = false;
    root_br.root_done    = false;
    push_node_branches(std::move(root_br), root_node_, st.branches);
    dedup_branches(st.branches);
    return st;
}

bool JsonSchemaGrammar::advance_branch_byte(const Branch& in, uint8_t b, std::vector<Branch>& out) const {
    if (out.size() >= MAX_BRANCHES) return false;

    /* Trailing whitespace after root value finished */
    if (in.root_done) {
        if (is_json_ws(b) && in.ws_run < MAX_WS_RUN) {
            Branch br = in;
            br.ws_run += 1u;
            out.push_back(std::move(br));
            return true;
        }
        return false;
    }

    if (in.stack.empty()) return false;

    /* Optional leading whitespace before root value starts */
    if (!in.root_started && is_json_ws(b)) {
        if (in.ws_run < MAX_WS_RUN) {
            Branch br = in;
            br.ws_run += 1u;
            out.push_back(std::move(br));
            return true;
        }
        return false;
    }

    Branch br = in;
    br.root_started = true;
    Frame& f = br.stack.back();

    switch (f.kind) {
        case FK_ANY: {
            /* Dispatch to concrete JSON value kind based on first byte */
            br.ws_run = 0u;
            if (b == '{') {
                if (count_container_depth(br) >= MAX_NESTING_DEPTH) return false;
                f.kind  = FK_OBJECT;
                f.node_id = any_node_;
                f.phase = OBJ_FIRST_KEY_OR_CLOSE;
                f.mask0 = 0ull;
                f.mask1 = 0ull;
                f.ext.reset();
                out.push_back(std::move(br));
                return true;
            }
            if (b == '[') {
                if (count_container_depth(br) >= MAX_NESTING_DEPTH) return false;
                f.kind  = FK_ARRAY;
                f.node_id = any_node_;
                f.phase = ARR_FIRST_ELEM_OR_CLOSE;
                f.count = 0u;
                f.ext.reset();
                out.push_back(std::move(br));
                return true;
            }
            if (b == '"') {
                f.kind  = FK_STRING;
                f.node_id = any_node_;
                f.phase = STR_BODY;
                f.count = 0u;
                f.ext.reset();
                out.push_back(std::move(br));
                return true;
            }
            if (b == 't' || b == 'f') {
                f.kind  = FK_BOOL;
                f.phase = (b == 't') ? 1u : 2u; /* 1=true, 2=false */
                f.sub   = 1u;
                out.push_back(std::move(br));
                return true;
            }
            if (b == 'n') {
                f.kind = FK_NULL;
                f.sub  = 1u;
                out.push_back(std::move(br));
                return true;
            }
            if (b == '-' || (b >= '0' && b <= '9')) {
                f.kind = FK_NUMBER;
                f.phase = (b == '-') ? NUM_AFTER_SIGN : ((b == '0') ? NUM_ZERO : NUM_INT);
                out.push_back(std::move(br));
                return true;
            }
            return false;
        }

        case FK_NULL: {
            static constexpr char kNull[4] = {'n', 'u', 'l', 'l'};
            if (f.sub < 4u && b == (uint8_t)kNull[f.sub]) {
                f.sub += 1u;
                if (f.sub == 4u) {
                    pop_completed_value(std::move(br), out);
                } else {
                    out.push_back(std::move(br));
                }
                return true;
            }
            return false;
        }

        case FK_BOOL: {
            if (f.phase == 0u) {
                if (b == 't') { f.phase = 1u; f.sub = 1u; out.push_back(std::move(br)); return true; }
                if (b == 'f') { f.phase = 2u; f.sub = 1u; out.push_back(std::move(br)); return true; }
                return false;
            }
            const char* word = (f.phase == 1u) ? "true" : "false";
            const uint16_t len = (f.phase == 1u) ? 4u : 5u;
            if (f.sub < len && b == (uint8_t)word[f.sub]) {
                f.sub += 1u;
                if (f.sub == len) {
                    pop_completed_value(std::move(br), out);
                } else {
                    out.push_back(std::move(br));
                }
                return true;
            }
            return false;
        }

        case FK_LITERAL: {
            const std::string& lit = literals_[nodes_[f.node_id].spec_idx];
            if (f.sub < lit.size() && b == (uint8_t)lit[f.sub]) {
                f.sub += 1u;
                if (f.sub == lit.size()) {
                    pop_completed_value(std::move(br), out);
                } else {
                    out.push_back(std::move(br));
                }
                return true;
            }
            return false;
        }

        case FK_INTEGER:
        case FK_NUMBER: {
            const bool allow_float = (f.kind == FK_NUMBER);
            switch (f.phase) {
                case NUM_START:
                    if (b == '-') { f.phase = NUM_AFTER_SIGN; out.push_back(std::move(br)); return true; }
                    if (b == '0') { f.phase = NUM_ZERO;       out.push_back(std::move(br)); return true; }
                    if (b >= '1' && b <= '9') { f.phase = NUM_INT; out.push_back(std::move(br)); return true; }
                    return false;
                case NUM_AFTER_SIGN:
                    if (b == '0') { f.phase = NUM_ZERO; out.push_back(std::move(br)); return true; }
                    if (b >= '1' && b <= '9') { f.phase = NUM_INT; out.push_back(std::move(br)); return true; }
                    return false;
                case NUM_ZERO:
                    if (allow_float && b == '.') { f.phase = NUM_DOT; out.push_back(std::move(br)); return true; }
                    if (allow_float && (b == 'e' || b == 'E')) { f.phase = NUM_EXP_SIGN; out.push_back(std::move(br)); return true; }
                    break; /* fall through to pop + forward delimiter */
                case NUM_INT:
                    if (b >= '0' && b <= '9') { out.push_back(std::move(br)); return true; }
                    if (allow_float && b == '.') { f.phase = NUM_DOT; out.push_back(std::move(br)); return true; }
                    if (allow_float && (b == 'e' || b == 'E')) { f.phase = NUM_EXP_SIGN; out.push_back(std::move(br)); return true; }
                    break;
                case NUM_DOT:
                    if (b >= '0' && b <= '9') { f.phase = NUM_FRAC; out.push_back(std::move(br)); return true; }
                    return false;
                case NUM_FRAC:
                    if (b >= '0' && b <= '9') { out.push_back(std::move(br)); return true; }
                    if (b == 'e' || b == 'E') { f.phase = NUM_EXP_SIGN; out.push_back(std::move(br)); return true; }
                    break;
                case NUM_EXP_SIGN:
                    if (b == '+' || b == '-') { f.phase = NUM_EXP_NEED_DIGIT; out.push_back(std::move(br)); return true; }
                    if (b >= '0' && b <= '9') { f.phase = NUM_EXP_DIGITS;     out.push_back(std::move(br)); return true; }
                    return false;
                case NUM_EXP_NEED_DIGIT:
                    if (b >= '0' && b <= '9') { f.phase = NUM_EXP_DIGITS; out.push_back(std::move(br)); return true; }
                    return false;
                case NUM_EXP_DIGITS:
                    if (b >= '0' && b <= '9') { out.push_back(std::move(br)); return true; }
                    break;
                default:
                    return false;
            }
            /* Number is in an accepting phase and `b` is not a number continuation -> pop & forward `b` */
            if (!num_phase_accepting(f.phase)) return false;
            std::vector<Branch> popped;
            pop_completed_value(std::move(br), popped);
            apply_one_of_filter(popped);
            bool any_ok = false;
            for (const auto& pbr : popped) {
                if (advance_branch_byte(pbr, b, out)) any_ok = true;
            }
            return any_ok;
        }

        case FK_STRING: {
            const bool is_any_str = (nodes_[f.node_id].kind == NodeKind::ANY);
            static const StringSpec kDefaultStrSpec{};
            const StringSpec& spec = is_any_str ? kDefaultStrSpec : strings_[nodes_[f.node_id].spec_idx];
            const bool has_re  = (spec.regex_id >= 0);
            const bool has_fmt = (spec.format_regex_id >= 0);

            auto step_nfas = [&](uint8_t decoded_b, std::shared_ptr<FrameExt>& ne) -> bool {
                if (has_re) {
                    ne->regex_state = regexes_[(size_t)spec.regex_id].step_byte(ne->regex_state, decoded_b);
                    if (ne->regex_state.empty()) return false;
                }
                if (has_fmt) {
                    ne->format_state = regexes_[(size_t)spec.format_regex_id].step_byte(ne->format_state, decoded_b);
                    if (ne->format_state.empty()) return false;
                }
                return true;
            };

            switch (f.phase) {
                case STR_OPEN_QUOTE: {
                    if (b != '"') return false;
                    f.phase = STR_BODY;
                    f.count = 0u;
                    if (has_re || has_fmt) {
                        auto ne = std::make_shared<FrameExt>();
                        if (has_re)  { ne->has_regex  = true; ne->regex_state  = regexes_[(size_t)spec.regex_id].start_states(); }
                        if (has_fmt) { ne->has_format = true; ne->format_state = regexes_[(size_t)spec.format_regex_id].start_states(); }
                        f.ext = std::move(ne);
                    }
                    out.push_back(std::move(br));
                    return true;
                }

                case STR_BODY: {
                    if (b == '"') {
                        if (f.count < spec.min_len) return false;
                        if (has_re && (!f.ext || !regexes_[(size_t)spec.regex_id].is_accepting(f.ext->regex_state))) {
                            return false;
                        }
                        if (has_fmt && (!f.ext || !regexes_[(size_t)spec.format_regex_id].is_accepting(f.ext->format_state))) {
                            return false;
                        }
                        pop_completed_value(std::move(br), out);
                        return true;
                    }
                    if (spec.max_len >= 0 && f.count >= (uint32_t)spec.max_len) return false;
                    if (b == '\\') {
                        if (has_re && (!f.ext || !regexes_[(size_t)spec.regex_id].allows_any_simple_escape(f.ext->regex_state))) {
                            return false;
                        }
                        if (has_fmt && (!f.ext || !regexes_[(size_t)spec.format_regex_id].allows_any_simple_escape(f.ext->format_state))) {
                            return false;
                        }
                        f.phase = STR_ESCAPE;
                        out.push_back(std::move(br));
                        return true;
                    }
                    if (b < 0x20u) return false;
                    if (b < 0x80u) {
                        if (has_re || has_fmt) {
                            auto ne = std::make_shared<FrameExt>(*f.ext);
                            if (!step_nfas(b, ne)) return false;
                            f.ext = std::move(ne);
                        }
                        f.count += 1u;
                        out.push_back(std::move(br));
                        return true;
                    }
                    uint8_t rem = 0u, cls = 0u;
                    if (!utf8_lead_classify(b, rem, cls)) return false;
                    if (has_re || has_fmt) {
                        auto ne = std::make_shared<FrameExt>(*f.ext);
                        if (!step_nfas(b, ne)) return false;
                        f.ext = std::move(ne);
                    }
                    f.phase = STR_UTF8_CONT;
                    f.sub   = (uint16_t)(rem | ((uint16_t)cls << 8));
                    out.push_back(std::move(br));
                    return true;
                }

                case STR_UTF8_CONT: {
                    uint8_t rem = (uint8_t)(f.sub & 0xFFu);
                    uint8_t cls = (uint8_t)(f.sub >> 8);
                    if (!utf8_cont_valid(b, cls)) return false;
                    if (has_re || has_fmt) {
                        auto ne = std::make_shared<FrameExt>(*f.ext);
                        if (!step_nfas(b, ne)) return false;
                        f.ext = std::move(ne);
                    }
                    rem -= 1u;
                    if (rem == 0u) {
                        f.count += 1u;
                        f.phase  = STR_BODY;
                        f.sub    = 0u;
                    } else {
                        f.sub = (uint16_t)(rem | ((uint16_t)UTF8_ANY << 8));
                    }
                    out.push_back(std::move(br));
                    return true;
                }

                case STR_ESCAPE: {
                    uint8_t decoded = 0u;
                    bool simple = true;
                    switch (b) {
                        case '"':  decoded = '"';  break;
                        case '\\': decoded = '\\'; break;
                        case '/':  decoded = '/';  break;
                        case 'b':  decoded = '\b'; break;
                        case 'f':  decoded = '\f'; break;
                        case 'n':  decoded = '\n'; break;
                        case 'r':  decoded = '\r'; break;
                        case 't':  decoded = '\t'; break;
                        case 'u':
                            simple = false;
                            if (has_re || has_fmt) return false;
                            f.phase = STR_UHEX1;
                            f.aux   = 0u;
                            out.push_back(std::move(br));
                            return true;
                        default:
                            return false;
                    }
                    if (simple) {
                        if (has_re || has_fmt) {
                            auto ne = std::make_shared<FrameExt>(*f.ext);
                            if (!step_nfas(decoded, ne)) return false;
                            f.ext = std::move(ne);
                        }
                        f.count += 1u;
                        f.phase  = STR_BODY;
                        out.push_back(std::move(br));
                        return true;
                    }
                    return false;
                }

                case STR_UHEX1:
                case STR_UHEX2:
                case STR_UHEX3:
                case STR_UHEX4: {
                    uint32_t hv = 0u;
                    if (!is_hex_digit(b, hv)) return false;
                    f.aux = (f.aux << 4) | hv;
                    if (f.phase < STR_UHEX4) {
                        f.phase += 1u;
                        out.push_back(std::move(br));
                        return true;
                    }
                    const uint32_t u1 = f.aux & 0xFFFFu;
                    if (u1 >= 0xDC00u && u1 <= 0xDFFFu) return false; /* lone low surrogate */
                    if (u1 >= 0xD800u && u1 <= 0xDBFFu) {
                        f.phase = STR_SURR_BS;
                    } else {
                        f.count += 1u;
                        f.phase  = STR_BODY;
                    }
                    f.aux = 0u;
                    out.push_back(std::move(br));
                    return true;
                }

                case STR_SURR_BS:
                    if (b != '\\') return false;
                    f.phase = STR_SURR_U;
                    out.push_back(std::move(br));
                    return true;
                case STR_SURR_U:
                    if (b != 'u') return false;
                    f.phase = STR_SURR_H1;
                    out.push_back(std::move(br));
                    return true;
                case STR_SURR_H1:
                    if (b != 'd' && b != 'D') return false;
                    f.phase = STR_SURR_H2;
                    out.push_back(std::move(br));
                    return true;
                case STR_SURR_H2:
                    if (!((b >= 'c' && b <= 'f') || (b >= 'C' && b <= 'F'))) return false;
                    f.phase = STR_SURR_H3;
                    out.push_back(std::move(br));
                    return true;
                case STR_SURR_H3: {
                    uint32_t hv = 0u;
                    if (!is_hex_digit(b, hv)) return false;
                    f.phase = STR_SURR_H4;
                    out.push_back(std::move(br));
                    return true;
                }
                case STR_SURR_H4: {
                    uint32_t hv = 0u;
                    if (!is_hex_digit(b, hv)) return false;
                    f.count += 1u;
                    f.phase  = STR_BODY;
                    out.push_back(std::move(br));
                    return true;
                }
                default:
                    return false;
            }
        }

        case FK_OBJECT: {
            const bool is_any_obj = (nodes_[f.node_id].kind == NodeKind::ANY);
            static const ObjectSpec kDefaultObjSpec = []() {
                ObjectSpec os{};
                os.allow_additional = true;
                os.additional_node  = 0u;
                return os;
            }();
            const ObjectSpec& spec = is_any_obj ? kDefaultObjSpec : objects_[nodes_[f.node_id].spec_idx];
            const uint32_t add_node = is_any_obj ? any_node_ : spec.additional_node;

            switch (f.phase) {
                case OBJ_OPEN_BRACE:
                    if (b != '{') return false;
                    f.phase = OBJ_FIRST_KEY_OR_CLOSE;
                    br.ws_run = 0u;
                    out.push_back(std::move(br));
                    return true;

                case OBJ_FIRST_KEY_OR_CLOSE:
                case OBJ_AFTER_COMMA_WS: {
                    if (is_json_ws(b)) {
                        if (br.ws_run < MAX_WS_RUN) {
                            br.ws_run += 1u;
                            out.push_back(std::move(br));
                            return true;
                        }
                        return false;
                    }
                    br.ws_run = 0u;
                    if (f.phase == OBJ_FIRST_KEY_OR_CLOSE && b == '}') {
                        if (!obj_all_required_seen(spec, f)) return false;
                        pop_completed_value(std::move(br), out);
                        return true;
                    }
                    if (b != '"') return false;
                    if (!spec.allow_additional) {
                        if (!obj_has_unused_prop(spec, f)) return false;
                        obj_init_cand_masks(spec, f);
                        f.count = 1u; /* already matched leading '"' at index 0 of escaped_key */
                        f.phase = OBJ_KEY_KNOWN;
                        out.push_back(std::move(br));
                        return true;
                    } else {
                        auto ne = f.ext ? std::make_shared<FrameExt>(*f.ext)
                                        : std::make_shared<FrameExt>();
                        ne->cur_key_buf.clear();
                        f.ext   = std::move(ne);
                        f.phase = OBJ_KEY_ANY_BODY;
                        out.push_back(std::move(br));
                        return true;
                    }
                }

                case OBJ_KEY_KNOWN: {
                    const uint32_t kpos = f.count;
                    uint64_t next_lo = 0ull;
                    int32_t  finished_idx = -1;
                    bool     any_alive = false;

                    uint64_t m = f.mask1;
                    while (m != 0ull) {
                        uint32_t i = (uint32_t)__builtin_ctzll(m);
                        m &= (m - 1ull);
                        const std::string& ek = spec.props[i].escaped_key;
                        if (kpos < ek.size() && (uint8_t)ek[kpos] == b) {
                            if (kpos + 1u == ek.size()) {
                                finished_idx = (int32_t)i;
                            } else {
                                next_lo |= (1ull << i);
                            }
                            any_alive = true;
                        }
                    }

                    std::shared_ptr<FrameExt> next_ext;
                    if (spec.props.size() > 64u && f.ext) {
                        const size_t hi_n = spec.props.size() - 64u;
                        for (size_t hi = 0u; hi < hi_n && hi < f.ext->cand_extra.size(); ++hi) {
                            if (!f.ext->cand_extra[hi]) continue;
                            const std::string& ek = spec.props[64u + hi].escaped_key;
                            if (kpos < ek.size() && (uint8_t)ek[kpos] == b) {
                                if (kpos + 1u == ek.size()) {
                                    finished_idx = (int32_t)(64u + hi);
                                } else {
                                    if (!next_ext) {
                                        next_ext = std::make_shared<FrameExt>(*f.ext);
                                        next_ext->cand_extra.assign(hi_n, 0u);
                                    }
                                    next_ext->cand_extra[hi] = 1u;
                                }
                                any_alive = true;
                            }
                        }
                    }

                    if (!any_alive) return false;
                    if (finished_idx >= 0) {
                        /* Closed quote of exact property key (unique since no JSON string literal
                         * is a proper prefix of another JSON string literal). */
                        obj_mark_prop_seen(f, (size_t)finished_idx, spec.props.size());
                        f.aux   = (uint32_t)finished_idx;
                        f.mask1 = 0ull;
                        f.count = 0u;
                        f.phase = OBJ_AFTER_KEY_WS;
                        br.ws_run = 0u;
                        out.push_back(std::move(br));
                        return true;
                    }
                    f.mask1 = next_lo;
                    if (next_ext) {
                        f.ext = std::move(next_ext);
                    } else if (spec.props.size() > 64u && f.ext && !f.ext->cand_extra.empty()) {
                        auto ne = std::make_shared<FrameExt>(*f.ext);
                        ne->cand_extra.assign(spec.props.size() - 64u, 0u);
                        f.ext = std::move(ne);
                    }
                    f.count = kpos + 1u;
                    out.push_back(std::move(br));
                    return true;
                }

                /* Arbitrary RFC 8259 string key when allow_additional == true */
                case OBJ_KEY_ANY_BODY: {
                    if (b == '"') {
                        int32_t matched_idx = -1;
                        if (obj_key_used_any(spec, f, f.ext->cur_key_buf, matched_idx)) {
                            return false; /* duplicate key forbidden! */
                        }
                        if (matched_idx >= 0) {
                            obj_mark_prop_seen(f, (size_t)matched_idx, spec.props.size());
                            f.aux = (uint32_t)matched_idx;
                        } else {
                            auto ne = std::make_shared<FrameExt>(*f.ext);
                            ne->used_extra_keys.insert(ne->cur_key_buf);
                            ne->cur_key_buf.clear();
                            f.ext = std::move(ne);
                            f.aux = UINT32_MAX;
                        }
                        if (matched_idx >= 0 && f.ext && !f.ext->cur_key_buf.empty()) {
                            auto ne = std::make_shared<FrameExt>(*f.ext);
                            ne->cur_key_buf.clear();
                            f.ext = std::move(ne);
                        }
                        f.phase = OBJ_AFTER_KEY_WS;
                        br.ws_run = 0u;
                        out.push_back(std::move(br));
                        return true;
                    }
                    if (b == '\\') {
                        f.phase = OBJ_KEY_ANY_ESCAPE;
                        out.push_back(std::move(br));
                        return true;
                    }
                    if (b < 0x20u) return false;
                    if (b < 0x80u) {
                        auto ne = std::make_shared<FrameExt>(*f.ext);
                        ne->cur_key_buf.push_back((char)b);
                        f.ext = std::move(ne);
                        out.push_back(std::move(br));
                        return true;
                    }
                    uint8_t rem = 0u, cls = 0u;
                    if (!utf8_lead_classify(b, rem, cls)) return false;
                    auto ne = std::make_shared<FrameExt>(*f.ext);
                    ne->cur_key_buf.push_back((char)b);
                    f.ext   = std::move(ne);
                    f.phase = OBJ_KEY_ANY_UTF8_CONT;
                    f.sub   = (uint16_t)(rem | ((uint16_t)cls << 8));
                    out.push_back(std::move(br));
                    return true;
                }

                case OBJ_KEY_ANY_UTF8_CONT: {
                    uint8_t rem = (uint8_t)(f.sub & 0xFFu);
                    uint8_t cls = (uint8_t)(f.sub >> 8);
                    if (!utf8_cont_valid(b, cls)) return false;
                    auto ne = std::make_shared<FrameExt>(*f.ext);
                    ne->cur_key_buf.push_back((char)b);
                    f.ext = std::move(ne);
                    rem -= 1u;
                    if (rem == 0u) {
                        f.phase = OBJ_KEY_ANY_BODY;
                        f.sub   = 0u;
                    } else {
                        f.sub = (uint16_t)(rem | ((uint16_t)UTF8_ANY << 8));
                    }
                    out.push_back(std::move(br));
                    return true;
                }

                case OBJ_KEY_ANY_ESCAPE: {
                    uint8_t dec = 0u;
                    switch (b) {
                        case '"':  dec = '"';  break;
                        case '\\': dec = '\\'; break;
                        case '/':  dec = '/';  break;
                        case 'b':  dec = '\b'; break;
                        case 'f':  dec = '\f'; break;
                        case 'n':  dec = '\n'; break;
                        case 'r':  dec = '\r'; break;
                        case 't':  dec = '\t'; break;
                        case 'u':
                            f.phase = OBJ_KEY_ANY_UHEX1;
                            f.aux   = 0u;
                            out.push_back(std::move(br));
                            return true;
                        default:
                            return false;
                    }
                    auto ne = std::make_shared<FrameExt>(*f.ext);
                    ne->cur_key_buf.push_back((char)dec);
                    f.ext   = std::move(ne);
                    f.phase = OBJ_KEY_ANY_BODY;
                    out.push_back(std::move(br));
                    return true;
                }

                case OBJ_KEY_ANY_UHEX1:
                case OBJ_KEY_ANY_UHEX2:
                case OBJ_KEY_ANY_UHEX3:
                case OBJ_KEY_ANY_UHEX4: {
                    uint32_t hv = 0u;
                    if (!is_hex_digit(b, hv)) return false;
                    f.aux = (f.aux << 4) | hv;
                    if (f.phase < OBJ_KEY_ANY_UHEX4) {
                        f.phase += 1u;
                        out.push_back(std::move(br));
                        return true;
                    }
                    uint32_t u1 = f.aux & 0xFFFFu;
                    if (u1 >= 0xDC00u && u1 <= 0xDFFFu) return false;
                    if (u1 >= 0xD800u && u1 <= 0xDBFFu) {
                        f.sub   = (uint16_t)u1;
                        f.aux   = 0u;
                        f.phase = OBJ_KEY_ANY_SURR_BS;
                    } else {
                        auto ne = std::make_shared<FrameExt>(*f.ext);
                        append_utf8_cp(ne->cur_key_buf, u1);
                        f.ext   = std::move(ne);
                        f.aux   = 0u;
                        f.phase = OBJ_KEY_ANY_BODY;
                    }
                    out.push_back(std::move(br));
                    return true;
                }

                case OBJ_KEY_ANY_SURR_BS:
                    if (b != '\\') return false;
                    f.phase = OBJ_KEY_ANY_SURR_U;
                    out.push_back(std::move(br));
                    return true;
                case OBJ_KEY_ANY_SURR_U:
                    if (b != 'u') return false;
                    f.phase = OBJ_KEY_ANY_SURR_H1;
                    f.aux   = 0u;
                    out.push_back(std::move(br));
                    return true;
                case OBJ_KEY_ANY_SURR_H1: {
                    if (b != 'd' && b != 'D') return false;
                    f.aux   = 0xDu;
                    f.phase = OBJ_KEY_ANY_SURR_H2;
                    out.push_back(std::move(br));
                    return true;
                }
                case OBJ_KEY_ANY_SURR_H2: {
                    uint32_t hv = 0u;
                    if (!is_hex_digit(b, hv) || hv < 0xCu) return false;
                    f.aux   = (f.aux << 4) | hv;
                    f.phase = OBJ_KEY_ANY_SURR_H3;
                    out.push_back(std::move(br));
                    return true;
                }
                case OBJ_KEY_ANY_SURR_H3: {
                    uint32_t hv = 0u;
                    if (!is_hex_digit(b, hv)) return false;
                    f.aux   = (f.aux << 4) | hv;
                    f.phase = OBJ_KEY_ANY_SURR_H4;
                    out.push_back(std::move(br));
                    return true;
                }
                case OBJ_KEY_ANY_SURR_H4: {
                    uint32_t hv = 0u;
                    if (!is_hex_digit(b, hv)) return false;
                    uint32_t u2 = (f.aux << 4) | hv;
                    uint32_t u1 = f.sub;
                    uint32_t cp = 0x10000u + (((u1 - 0xD800u) << 10) | (u2 - 0xDC00u));
                    auto ne = std::make_shared<FrameExt>(*f.ext);
                    append_utf8_cp(ne->cur_key_buf, cp);
                    f.ext   = std::move(ne);
                    f.sub   = 0u;
                    f.aux   = 0u;
                    f.phase = OBJ_KEY_ANY_BODY;
                    out.push_back(std::move(br));
                    return true;
                }

                case OBJ_AFTER_KEY_WS: {
                    if (is_json_ws(b)) {
                        if (br.ws_run < MAX_WS_RUN) {
                            br.ws_run += 1u;
                            out.push_back(std::move(br));
                            return true;
                        }
                        return false;
                    }
                    if (b != ':') return false;
                    f.phase   = OBJ_AFTER_COLON_WS;
                    br.ws_run = 0u;
                    out.push_back(std::move(br));
                    return true;
                }

                case OBJ_AFTER_COLON_WS: {
                    if (is_json_ws(b)) {
                        if (br.ws_run < MAX_WS_RUN) {
                            br.ws_run += 1u;
                            out.push_back(std::move(br));
                            return true;
                        }
                        return false;
                    }
                    br.ws_run = 0u;
                    const uint32_t val_node = (f.aux == UINT32_MAX || f.aux >= spec.props.size())
                        ? add_node
                        : spec.props[f.aux].schema_node;
                    std::vector<Branch> expanded;
                    push_node_branches(std::move(br), val_node, expanded);
                    bool any_ok = false;
                    for (const auto& eb : expanded) {
                        if (advance_branch_byte(eb, b, out)) any_ok = true;
                    }
                    return any_ok;
                }

                case OBJ_AFTER_VALUE_WS: {
                    if (is_json_ws(b)) {
                        if (br.ws_run < MAX_WS_RUN) {
                            br.ws_run += 1u;
                            out.push_back(std::move(br));
                            return true;
                        }
                        return false;
                    }
                    br.ws_run = 0u;
                    if (b == '}') {
                        if (!obj_all_required_seen(spec, f)) return false;
                        pop_completed_value(std::move(br), out);
                        return true;
                    }
                    if (b == ',') {
                        if (!spec.allow_additional && !obj_has_unused_prop(spec, f)) {
                            return false; /* all allowed keys already emitted -> no trailing comma! */
                        }
                        f.phase = OBJ_AFTER_COMMA_WS;
                        out.push_back(std::move(br));
                        return true;
                    }
                    return false;
                }

                default:
                    return false;
            }
        }

        case FK_ARRAY: {
            const bool is_any_arr = (nodes_[f.node_id].kind == NodeKind::ANY);
            static const ArraySpec kDefaultArrSpec = []() {
                ArraySpec as{};
                as.has_items  = true;
                as.items_node = 0u;
                as.min_items  = 0u;
                as.max_items  = -1;
                return as;
            }();
            const ArraySpec& spec = is_any_arr ? kDefaultArrSpec : arrays_[nodes_[f.node_id].spec_idx];
            const uint32_t items_node = is_any_arr ? any_node_ : spec.items_node;

            auto can_add_elem = [&](uint32_t cnt) -> bool {
                if (spec.max_items >= 0 && cnt >= (uint32_t)spec.max_items) return false;
                if (!spec.has_items && cnt >= (uint32_t)spec.prefix_items.size()) return false;
                return true;
            };
            auto elem_node_for = [&](uint32_t idx) -> uint32_t {
                return (idx < spec.prefix_items.size()) ? spec.prefix_items[idx] : items_node;
            };

            switch (f.phase) {
                case ARR_OPEN_BRACKET:
                    if (b != '[') return false;
                    f.phase   = ARR_FIRST_ELEM_OR_CLOSE;
                    f.count   = 0u;
                    br.ws_run = 0u;
                    out.push_back(std::move(br));
                    return true;

                case ARR_FIRST_ELEM_OR_CLOSE: {
                    if (is_json_ws(b)) {
                        if (br.ws_run < MAX_WS_RUN) {
                            br.ws_run += 1u;
                            out.push_back(std::move(br));
                            return true;
                        }
                        return false;
                    }
                    br.ws_run = 0u;
                    if (b == ']') {
                        if (spec.min_items > 0u) return false;
                        pop_completed_value(std::move(br), out);
                        return true;
                    }
                    if (!can_add_elem(0u)) return false;
                    uint32_t en = elem_node_for(0u);
                    std::vector<Branch> expanded;
                    push_node_branches(std::move(br), en, expanded);
                    bool any_ok = false;
                    for (const auto& eb : expanded) {
                        if (advance_branch_byte(eb, b, out)) any_ok = true;
                    }
                    return any_ok;
                }

                case ARR_AFTER_ELEM_WS: {
                    if (is_json_ws(b)) {
                        if (br.ws_run < MAX_WS_RUN) {
                            br.ws_run += 1u;
                            out.push_back(std::move(br));
                            return true;
                        }
                        return false;
                    }
                    br.ws_run = 0u;
                    if (b == ']') {
                        if (f.count < spec.min_items) return false;
                        pop_completed_value(std::move(br), out);
                        return true;
                    }
                    if (b == ',') {
                        if (!can_add_elem(f.count)) return false;
                        f.phase = ARR_AFTER_COMMA_WS;
                        out.push_back(std::move(br));
                        return true;
                    }
                    return false;
                }

                case ARR_AFTER_COMMA_WS: {
                    if (is_json_ws(b)) {
                        if (br.ws_run < MAX_WS_RUN) {
                            br.ws_run += 1u;
                            out.push_back(std::move(br));
                            return true;
                        }
                        return false;
                    }
                    br.ws_run = 0u;
                    uint32_t en = elem_node_for(f.count);
                    std::vector<Branch> expanded;
                    push_node_branches(std::move(br), en, expanded);
                    bool any_ok = false;
                    for (const auto& eb : expanded) {
                        if (advance_branch_byte(eb, b, out)) any_ok = true;
                    }
                    return any_ok;
                }

                default:
                    return false;
            }
        }

        default:
            return false;
    }
}

bool JsonSchemaGrammar::advance_byte(ParserState& st, uint8_t b) const {
    if (st.branches.empty()) return false;
    std::vector<Branch> next;
    next.reserve(st.branches.size() + 2u);
    for (const auto& br : st.branches) {
        advance_branch_byte(br, b, next);
    }
    apply_one_of_filter(next);
    dedup_branches(next);
    st.branches = std::move(next);
    return !st.branches.empty();
}

bool JsonSchemaGrammar::advance_bytes(ParserState& st, std::string_view bytes) const {
    for (unsigned char c : bytes) {
        if (!advance_byte(st, (uint8_t)c)) return false;
    }
    return !st.branches.empty();
}

bool JsonSchemaGrammar::is_accepting(const ParserState& st) const {
    /* A branch accepts at EOF if:
     *   1. root_done == true, OR
     *   2. stack has a top-level accepting number (with only ONE_OF markers beneath it),
     *      respecting oneOf exclusivity when checked across branches! */
    std::vector<Branch> eof_candidates;
    for (const auto& br : st.branches) {
        if (br.root_done) {
            eof_candidates.push_back(br);
            continue;
        }
        if (!br.stack.empty()) {
            const Frame& top = br.stack.back();
            if ((top.kind == FK_INTEGER || top.kind == FK_NUMBER) && num_phase_accepting(top.phase)) {
                bool only_markers_below = true;
                for (size_t k = 0u; k + 1u < br.stack.size(); ++k) {
                    if (br.stack[k].kind != FK_ONE_OF_MARKER) { only_markers_below = false; break; }
                }
                if (only_markers_below) {
                    pop_completed_value(br, eof_candidates);
                }
            }
        }
    }
    apply_one_of_filter(eof_candidates);
    for (const auto& br : eof_candidates) {
        if (br.root_done) return true;
    }
    return false;
}

bool JsonSchemaGrammar::is_definitively_complete(const ParserState& st) const {
    if (st.branches.empty()) return false;
    for (const auto& br : st.branches) {
        if (!br.root_done) return false;
    }
    return true;
}

bool JsonSchemaGrammar::is_unbounded_plain_string(const ParserState& st) const {
    if (st.branches.size() != 1u) return false;
    const Branch& br = st.branches[0];
    if (br.root_done || br.stack.empty()) return false;
    const Frame& f = br.stack.back();
    /* Arbitrary keys accept the same body bytes; duplicates are only rejected at the closing quote. */
    if (f.kind == FK_OBJECT && f.phase == OBJ_KEY_ANY_BODY) return true;
    if (f.kind != FK_STRING || f.phase != STR_BODY) return false;
    if (nodes_[f.node_id].kind == NodeKind::ANY) return true;
    const StringSpec& spec = strings_[nodes_[f.node_id].spec_idx];
    return spec.max_len < 0 && spec.regex_id < 0 && spec.format_regex_id < 0;
}

void JsonSchemaGrammar::allowed_next_bytes_hint(const ParserState& st, uint64_t out_mask[4]) const {
    out_mask[0] = out_mask[1] = out_mask[2] = out_mask[3] = 0ull;

    std::function<void(uint32_t, int)> add_node_first_bytes = [&](uint32_t nid, int depth) {
        if (depth > 16) {
            /* Conservative fallback: allow all value-start bytes */
            mask256_set(out_mask, '{'); mask256_set(out_mask, '['); mask256_set(out_mask, '"');
            mask256_set(out_mask, 't'); mask256_set(out_mask, 'f'); mask256_set(out_mask, 'n');
            mask256_set(out_mask, '-'); mask256_set_range(out_mask, '0', '9');
            return;
        }
        const SchemaNode& n = nodes_[nid];
        switch (n.kind) {
            case NodeKind::ANY:
                mask256_set(out_mask, '{'); mask256_set(out_mask, '['); mask256_set(out_mask, '"');
                mask256_set(out_mask, 't'); mask256_set(out_mask, 'f'); mask256_set(out_mask, 'n');
                mask256_set(out_mask, '-'); mask256_set_range(out_mask, '0', '9');
                break;
            case NodeKind::NULL_VAL:    mask256_set(out_mask, 'n'); break;
            case NodeKind::BOOL_VAL:    mask256_set(out_mask, 't'); mask256_set(out_mask, 'f'); break;
            case NodeKind::INTEGER_VAL:
            case NodeKind::NUMBER_VAL:  mask256_set(out_mask, '-'); mask256_set_range(out_mask, '0', '9'); break;
            case NodeKind::STRING_VAL:  mask256_set(out_mask, '"'); break;
            case NodeKind::OBJECT_VAL:  mask256_set(out_mask, '{'); break;
            case NodeKind::ARRAY_VAL:   mask256_set(out_mask, '['); break;
            case NodeKind::LITERAL_VAL:
                if (!literals_[n.spec_idx].empty()) {
                    mask256_set(out_mask, (uint8_t)literals_[n.spec_idx][0]);
                }
                break;
            case NodeKind::ANY_OF:
            case NodeKind::ONE_OF:
                for (uint32_t c : n.children) add_node_first_bytes(c, depth + 1);
                break;
        }
    };

    auto add_parent_delim = [&](const Branch& br) {
        mask256_set_ws(out_mask);
        for (int k = (int)br.stack.size() - 2; k >= 0; --k) {
            const Frame& pf = br.stack[(size_t)k];
            if (pf.kind == FK_ONE_OF_MARKER) continue;
            if (pf.kind == FK_OBJECT) { mask256_set(out_mask, ','); mask256_set(out_mask, '}'); }
            else if (pf.kind == FK_ARRAY) { mask256_set(out_mask, ','); mask256_set(out_mask, ']'); }
            return;
        }
    };

    for (const auto& br : st.branches) {
        if (br.root_done) {
            if (br.ws_run < MAX_WS_RUN) mask256_set_ws(out_mask);
            continue;
        }
        if (br.stack.empty()) continue;
        if (!br.root_started && br.ws_run < MAX_WS_RUN) mask256_set_ws(out_mask);

        const Frame& f = br.stack.back();
        switch (f.kind) {
            case FK_ANY:
                add_node_first_bytes(any_node_, 0);
                break;
            case FK_NULL: {
                static constexpr char kNull[4] = {'n', 'u', 'l', 'l'};
                if (f.sub < 4u) mask256_set(out_mask, (uint8_t)kNull[f.sub]);
                break;
            }
            case FK_BOOL:
                if (f.phase == 0u) {
                    mask256_set(out_mask, 't');
                    mask256_set(out_mask, 'f');
                } else {
                    const char* w = (f.phase == 1u) ? "true" : "false";
                    if (f.sub < std::strlen(w)) mask256_set(out_mask, (uint8_t)w[f.sub]);
                }
                break;
            case FK_LITERAL: {
                const std::string& lit = literals_[nodes_[f.node_id].spec_idx];
                if (f.sub < lit.size()) mask256_set(out_mask, (uint8_t)lit[f.sub]);
                break;
            }
            case FK_INTEGER:
            case FK_NUMBER: {
                const bool flt = (f.kind == FK_NUMBER);
                switch (f.phase) {
                    case NUM_START: mask256_set(out_mask, '-'); mask256_set_range(out_mask, '0', '9'); break;
                    case NUM_AFTER_SIGN: mask256_set_range(out_mask, '0', '9'); break;
                    case NUM_ZERO:
                        if (flt) { mask256_set(out_mask, '.'); mask256_set(out_mask, 'e'); mask256_set(out_mask, 'E'); }
                        add_parent_delim(br);
                        break;
                    case NUM_INT:
                        mask256_set_range(out_mask, '0', '9');
                        if (flt) { mask256_set(out_mask, '.'); mask256_set(out_mask, 'e'); mask256_set(out_mask, 'E'); }
                        add_parent_delim(br);
                        break;
                    case NUM_DOT:
                    case NUM_EXP_NEED_DIGIT:
                        mask256_set_range(out_mask, '0', '9');
                        break;
                    case NUM_FRAC:
                        mask256_set_range(out_mask, '0', '9');
                        mask256_set(out_mask, 'e'); mask256_set(out_mask, 'E');
                        add_parent_delim(br);
                        break;
                    case NUM_EXP_SIGN:
                        mask256_set(out_mask, '+'); mask256_set(out_mask, '-');
                        mask256_set_range(out_mask, '0', '9');
                        break;
                    case NUM_EXP_DIGITS:
                        mask256_set_range(out_mask, '0', '9');
                        add_parent_delim(br);
                        break;
                    default: break;
                }
                break;
            }
            case FK_STRING: {
                const bool is_any_str = (nodes_[f.node_id].kind == NodeKind::ANY);
                static const StringSpec kDefaultStrSpec{};
                const StringSpec& spec = is_any_str ? kDefaultStrSpec : strings_[nodes_[f.node_id].spec_idx];
                switch (f.phase) {
                    case STR_OPEN_QUOTE: mask256_set(out_mask, '"'); break;
                    case STR_BODY: {
                        if (f.count >= spec.min_len) mask256_set(out_mask, '"');
                        if (spec.max_len < 0 || f.count < (uint32_t)spec.max_len) {
                            if (spec.regex_id >= 0 || spec.format_regex_id >= 0) {
                                uint64_t rm[4] = {~0ull, ~0ull, ~0ull, ~0ull};
                                if (spec.regex_id >= 0 && f.ext) {
                                    uint64_t t[4]{};
                                    regexes_[(size_t)spec.regex_id].allowed_bytes_mask(f.ext->regex_state, t);
                                    for (int i = 0; i < 4; ++i) rm[i] &= t[i];
                                }
                                if (spec.format_regex_id >= 0 && f.ext) {
                                    uint64_t t[4]{};
                                    regexes_[(size_t)spec.format_regex_id].allowed_bytes_mask(f.ext->format_state, t);
                                    for (int i = 0; i < 4; ++i) rm[i] &= t[i];
                                }
                                /* Mask out unescaped control bytes < 0x20 and quote/backslash, then add backslash if simple escape allowed */
                                rm[0] &= ~0xFFFFFFFFull;
                                rm['"' >> 6] &= ~(1ull << ('"' & 63u));
                                rm['\\' >> 6] &= ~(1ull << ('\\' & 63u));
                                mask256_or(out_mask, rm);
                                bool esc_ok = true;
                                if (spec.regex_id >= 0 && (!f.ext || !regexes_[(size_t)spec.regex_id].allows_any_simple_escape(f.ext->regex_state))) esc_ok = false;
                                if (spec.format_regex_id >= 0 && (!f.ext || !regexes_[(size_t)spec.format_regex_id].allows_any_simple_escape(f.ext->format_state))) esc_ok = false;
                                if (esc_ok) mask256_set(out_mask, '\\');
                            } else {
                                mask256_set_range(out_mask, 0x20u, 0x7Fu);
                                mask256_set_range(out_mask, 0xC2u, 0xF4u);
                            }
                        }
                        break;
                    }
                    case STR_UTF8_CONT: {
                        uint8_t cls = (uint8_t)(f.sub >> 8);
                        if (cls == UTF8_E0)      mask256_set_range(out_mask, 0xA0u, 0xBFu);
                        else if (cls == UTF8_ED) mask256_set_range(out_mask, 0x80u, 0x9Fu);
                        else if (cls == UTF8_F0) mask256_set_range(out_mask, 0x90u, 0xBFu);
                        else if (cls == UTF8_F4) mask256_set_range(out_mask, 0x80u, 0x8Fu);
                        else                     mask256_set_range(out_mask, 0x80u, 0xBFu);
                        break;
                    }
                    case STR_ESCAPE:
                        for (uint8_t c : {'"', '\\', '/', 'b', 'f', 'n', 'r', 't'}) mask256_set(out_mask, c);
                        if (spec.regex_id < 0 && spec.format_regex_id < 0) mask256_set(out_mask, 'u');
                        break;
                    case STR_UHEX1: case STR_UHEX2: case STR_UHEX3: case STR_UHEX4:
                    case STR_SURR_H3: case STR_SURR_H4:
                        mask256_set_range(out_mask, '0', '9');
                        mask256_set_range(out_mask, 'a', 'f');
                        mask256_set_range(out_mask, 'A', 'F');
                        break;
                    case STR_SURR_BS: mask256_set(out_mask, '\\'); break;
                    case STR_SURR_U:  mask256_set(out_mask, 'u'); break;
                    case STR_SURR_H1: mask256_set(out_mask, 'd'); mask256_set(out_mask, 'D'); break;
                    case STR_SURR_H2:
                        mask256_set_range(out_mask, 'c', 'f');
                        mask256_set_range(out_mask, 'C', 'F');
                        break;
                    default: break;
                }
                break;
            }
            case FK_OBJECT: {
                const bool is_any_obj = (nodes_[f.node_id].kind == NodeKind::ANY);
                static const ObjectSpec kDefaultObjSpec = []() {
                    ObjectSpec os{}; os.allow_additional = true; os.additional_node = 0u; return os;
                }();
                const ObjectSpec& spec = is_any_obj ? kDefaultObjSpec : objects_[nodes_[f.node_id].spec_idx];
                const uint32_t add_node = is_any_obj ? any_node_ : spec.additional_node;
                switch (f.phase) {
                    case OBJ_OPEN_BRACE: mask256_set(out_mask, '{'); break;
                    case OBJ_FIRST_KEY_OR_CLOSE:
                        if (br.ws_run < MAX_WS_RUN) mask256_set_ws(out_mask);
                        if (obj_all_required_seen(spec, f)) mask256_set(out_mask, '}');
                        if (spec.allow_additional || obj_has_unused_prop(spec, f)) mask256_set(out_mask, '"');
                        break;
                    case OBJ_AFTER_COMMA_WS:
                        if (br.ws_run < MAX_WS_RUN) mask256_set_ws(out_mask);
                        mask256_set(out_mask, '"');
                        break;
                    case OBJ_KEY_KNOWN: {
                        const uint32_t kpos = f.count;
                        uint64_t m = f.mask1;
                        while (m != 0ull) {
                            uint32_t i = (uint32_t)__builtin_ctzll(m);
                            m &= (m - 1ull);
                            if (kpos < spec.props[i].escaped_key.size()) {
                                mask256_set(out_mask, (uint8_t)spec.props[i].escaped_key[kpos]);
                            }
                        }
                        if (spec.props.size() > 64u && f.ext) {
                            for (size_t hi = 0u; hi < f.ext->cand_extra.size() && 64u + hi < spec.props.size(); ++hi) {
                                if (f.ext->cand_extra[hi] && kpos < spec.props[64u + hi].escaped_key.size()) {
                                    mask256_set(out_mask, (uint8_t)spec.props[64u + hi].escaped_key[kpos]);
                                }
                            }
                        }
                        break;
                    }
                    case OBJ_KEY_ANY_BODY:
                        mask256_set_range(out_mask, 0x20u, 0x7Fu);
                        mask256_set_range(out_mask, 0xC2u, 0xF4u);
                        break;
                    case OBJ_KEY_ANY_UTF8_CONT:
                        mask256_set_range(out_mask, 0x80u, 0xBFu);
                        break;
                    case OBJ_KEY_ANY_ESCAPE:
                        for (uint8_t c : {'"', '\\', '/', 'b', 'f', 'n', 'r', 't', 'u'}) mask256_set(out_mask, c);
                        break;
                    case OBJ_KEY_ANY_UHEX1: case OBJ_KEY_ANY_UHEX2: case OBJ_KEY_ANY_UHEX3: case OBJ_KEY_ANY_UHEX4:
                    case OBJ_KEY_ANY_SURR_H3: case OBJ_KEY_ANY_SURR_H4:
                        mask256_set_range(out_mask, '0', '9');
                        mask256_set_range(out_mask, 'a', 'f');
                        mask256_set_range(out_mask, 'A', 'F');
                        break;
                    case OBJ_KEY_ANY_SURR_BS: mask256_set(out_mask, '\\'); break;
                    case OBJ_KEY_ANY_SURR_U:  mask256_set(out_mask, 'u'); break;
                    case OBJ_KEY_ANY_SURR_H1: mask256_set(out_mask, 'd'); mask256_set(out_mask, 'D'); break;
                    case OBJ_KEY_ANY_SURR_H2:
                        mask256_set_range(out_mask, 'c', 'f');
                        mask256_set_range(out_mask, 'C', 'F');
                        break;
                    case OBJ_AFTER_KEY_WS:
                        if (br.ws_run < MAX_WS_RUN) mask256_set_ws(out_mask);
                        mask256_set(out_mask, ':');
                        break;
                    case OBJ_AFTER_COLON_WS: {
                        if (br.ws_run < MAX_WS_RUN) mask256_set_ws(out_mask);
                        const uint32_t vn = (f.aux == UINT32_MAX || f.aux >= spec.props.size())
                            ? add_node : spec.props[f.aux].schema_node;
                        add_node_first_bytes(vn, 0);
                        break;
                    }
                    case OBJ_AFTER_VALUE_WS:
                        if (br.ws_run < MAX_WS_RUN) mask256_set_ws(out_mask);
                        if (obj_all_required_seen(spec, f)) mask256_set(out_mask, '}');
                        if (spec.allow_additional || obj_has_unused_prop(spec, f)) mask256_set(out_mask, ',');
                        break;
                    default: break;
                }
                break;
            }
            case FK_ARRAY: {
                const bool is_any_arr = (nodes_[f.node_id].kind == NodeKind::ANY);
                static const ArraySpec kDefaultArrSpec = []() {
                    ArraySpec as{}; as.has_items = true; as.items_node = 0u; return as;
                }();
                const ArraySpec& spec = is_any_arr ? kDefaultArrSpec : arrays_[nodes_[f.node_id].spec_idx];
                const uint32_t items_node = is_any_arr ? any_node_ : spec.items_node;
                auto can_add = [&](uint32_t cnt) -> bool {
                    if (spec.max_items >= 0 && cnt >= (uint32_t)spec.max_items) return false;
                    if (!spec.has_items && cnt >= (uint32_t)spec.prefix_items.size()) return false;
                    return true;
                };
                switch (f.phase) {
                    case ARR_OPEN_BRACKET: mask256_set(out_mask, '['); break;
                    case ARR_FIRST_ELEM_OR_CLOSE:
                        if (br.ws_run < MAX_WS_RUN) mask256_set_ws(out_mask);
                        if (spec.min_items == 0u) mask256_set(out_mask, ']');
                        if (can_add(0u)) {
                            add_node_first_bytes(spec.prefix_items.empty() ? items_node : spec.prefix_items[0], 0);
                        }
                        break;
                    case ARR_AFTER_ELEM_WS:
                        if (br.ws_run < MAX_WS_RUN) mask256_set_ws(out_mask);
                        if (f.count >= spec.min_items) mask256_set(out_mask, ']');
                        if (can_add(f.count)) mask256_set(out_mask, ',');
                        break;
                    case ARR_AFTER_COMMA_WS:
                        if (br.ws_run < MAX_WS_RUN) mask256_set_ws(out_mask);
                        add_node_first_bytes(f.count < spec.prefix_items.size() ? spec.prefix_items[f.count] : items_node, 0);
                        break;
                    default: break;
                }
                break;
            }
            default: break;
        }
    }
}

/* ============================================================================
 * 4. Compressed Byte-Trie VocabIndex
 * ============================================================================ */

bool VocabTrieIndex::is_plain_json_string_utf8(std::string_view s) {
    if (s.empty()) return false;
    size_t i = 0u;
    const size_t n = s.size();
    while (i < n) {
        const uint8_t b = (uint8_t)s[i];
        if (b < 0x20u || b == '"' || b == '\\') return false;
        if (b < 0x80u) {
            ++i;
        } else {
            const size_t slen = utf8_valid_seq_len(s, i);
            if (slen == 0u) return false;
            i += slen;
        }
    }
    return true;
}

static inline bool is_plain_ascii_edge(std::string_view s) {
    for (unsigned char c : s) {
        if (c < 0x20u || c >= 0x80u || c == '"' || c == '\\') return false;
    }
    return true;
}

std::shared_ptr<const VocabTrieIndex> VocabTrieIndex::build(
    uint32_t vocab_size,
    const DecodeTokenFn& decode_token_bytes,
    const IsSpecialFn& is_special_token)
{
    auto idx = std::make_shared<VocabTrieIndex>();
    idx->vocab_size_ = vocab_size;
    const uint32_t nwords = (vocab_size + 31u) / 32u;
    idx->plain_string_mask_.assign(nwords, 0u);
    idx->tok_bytes_off_.assign(vocab_size, 0u);
    idx->tok_bytes_len_.assign(vocab_size, 0u);
    idx->tok_is_special_.assign(vocab_size, 0u);

    struct Entry {
        std::string bytes;
        int32_t     id    = 0;
        uint8_t     plain = 0u;
    };
    std::vector<Entry> entries;
    entries.reserve(vocab_size);
    idx->tok_bytes_arena_.reserve((size_t)vocab_size * 6u);

    for (uint32_t id = 0u; id < vocab_size; ++id) {
        const bool sp = is_special_token((int32_t)id);
        idx->tok_is_special_[id] = sp ? 1u : 0u;
        if (sp) continue;
        std::string bytes = decode_token_bytes((int32_t)id);
        if (bytes.empty()) continue;

        idx->tok_bytes_off_[id] = (uint32_t)idx->tok_bytes_arena_.size();
        idx->tok_bytes_len_[id] = (uint32_t)bytes.size();
        idx->tok_bytes_arena_.append(bytes);

        const bool plain = is_plain_json_string_utf8(bytes);
        if (plain) {
            idx->plain_string_mask_[id >> 5] |= (1u << (id & 31u));
        }
        entries.push_back({std::move(bytes), (int32_t)id, plain ? (uint8_t)1u : (uint8_t)0u});
    }

    std::sort(entries.begin(), entries.end(), [](const Entry& a, const Entry& b) {
        if (a.bytes != b.bytes) return a.bytes < b.bytes;
        return a.id < b.id;
    });

    /* Build compressed Radix Trie over sorted entries.
     * Because entries are sorted lexicographically, all tokens in any node's subtree
     * form a single contiguous range [sub_tok_begin, sub_tok_end) in leaf_tokens_! */
    idx->leaf_tokens_.reserve(entries.size());
    idx->nodes_.reserve(entries.size() * 2u + 1u);

    struct BuildNode {
        uint32_t edge_off      = 0u;
        uint32_t edge_len      = 0u;
        uint32_t tok_begin     = 0u;
        uint32_t tok_end       = 0u;
        uint32_t sub_tok_begin = 0u;
        uint32_t sub_tok_end   = 0u;
        uint8_t  has_non_plain      = 0u;
        uint8_t  suffix_plain_ascii = 1u;
        std::vector<std::pair<uint8_t, uint32_t>> children;
    };
    std::vector<BuildNode> bnodes;
    bnodes.reserve(entries.size() * 2u + 1u);

    std::function<uint32_t(size_t, size_t, size_t)> build_rec =
        [&](size_t lo, size_t hi, size_t prefix_len) -> uint32_t {
            const uint32_t me = (uint32_t)bnodes.size();
            bnodes.emplace_back();
            bnodes[me].sub_tok_begin = (uint32_t)idx->leaf_tokens_.size();

            /* Compute longest common prefix across entries[lo..hi) starting at prefix_len
             * (for root prefix_len == 0 && lo==0 && hi==entries.size(), edge_len is 0). */
            size_t lcp = prefix_len;
            if (me != 0u) {
                const std::string& first = entries[lo].bytes;
                const std::string& last  = entries[hi - 1u].bytes;
                const size_t max_l = std::min(first.size(), last.size());
                while (lcp < max_l && first[lcp] == last[lcp]) ++lcp;
                bnodes[me].edge_off = (uint32_t)idx->edge_bytes_.size();
                bnodes[me].edge_len = (uint32_t)(lcp - prefix_len);
                idx->edge_bytes_.append(first.data() + prefix_len, lcp - prefix_len);
                if (!is_plain_ascii_edge(std::string_view(first.data() + prefix_len, lcp - prefix_len))) {
                    bnodes[me].suffix_plain_ascii = 0u;
                }
            }

            /* Direct leaf tokens whose length == lcp (they appear first in [lo, hi)) */
            size_t cur = lo;
            bnodes[me].tok_begin = (uint32_t)idx->leaf_tokens_.size();
            while (cur < hi && entries[cur].bytes.size() == lcp) {
                idx->leaf_tokens_.push_back(entries[cur].id);
                if (!entries[cur].plain) bnodes[me].has_non_plain = 1u;
                ++cur;
            }
            bnodes[me].tok_end = (uint32_t)idx->leaf_tokens_.size();

            /* Group remaining entries[cur..hi) by byte at index `lcp` */
            std::vector<std::pair<uint8_t, uint32_t>> kids;
            while (cur < hi) {
                const uint8_t fb = (uint8_t)entries[cur].bytes[lcp];
                size_t grp_end = cur + 1u;
                while (grp_end < hi && (uint8_t)entries[grp_end].bytes[lcp] == fb) ++grp_end;
                uint32_t cid = build_rec(cur, grp_end, lcp);
                kids.push_back({fb, cid});
                cur = grp_end;
            }

            bnodes[me].sub_tok_end = (uint32_t)idx->leaf_tokens_.size();
            for (const auto& kv : kids) {
                if (bnodes[kv.second].has_non_plain)      bnodes[me].has_non_plain = 1u;
                if (!bnodes[kv.second].suffix_plain_ascii) bnodes[me].suffix_plain_ascii = 0u;
            }
            bnodes[me].children = std::move(kids);
            return me;
        };

    if (!entries.empty()) {
        build_rec(0u, entries.size(), 0u);
    } else {
        bnodes.emplace_back();
    }

    /* Flatten BuildNode -> compact TrieNode + contiguous child arrays */
    idx->nodes_.resize(bnodes.size());
    size_t total_edges = 0u;
    for (const auto& bn : bnodes) total_edges += bn.children.size();
    idx->child_first_byte_.reserve(total_edges);
    idx->child_node_idx_.reserve(total_edges);

    for (size_t i = 0u; i < bnodes.size(); ++i) {
        const auto& bn = bnodes[i];
        TrieNode& tn = idx->nodes_[i];
        tn.edge_off           = bn.edge_off;
        tn.edge_len           = bn.edge_len;
        tn.tok_begin          = bn.tok_begin;
        tn.tok_end            = bn.tok_end;
        tn.sub_tok_begin      = bn.sub_tok_begin;
        tn.sub_tok_end        = bn.sub_tok_end;
        tn.has_non_plain      = bn.has_non_plain;
        tn.suffix_plain_ascii = bn.suffix_plain_ascii;
        tn.child_begin        = (uint32_t)idx->child_first_byte_.size();
        for (const auto& kv : bn.children) {
            idx->child_first_byte_.push_back(kv.first);
            idx->child_node_idx_.push_back(kv.second);
        }
        tn.child_end = (uint32_t)idx->child_first_byte_.size();
    }
    return idx;
}

std::shared_ptr<const VocabTrieIndex> VocabTrieIndex::get_or_build(const SparklesTokenizer& tok) {
    std::lock_guard<std::mutex> lk(tok.vocab_trie_cache_mutex());
    auto& slot = tok.vocab_trie_cache_slot();
    if (slot) {
        return std::static_pointer_cast<const VocabTrieIndex>(slot);
    }
    auto built = VocabTrieIndex::build(
        tok.vocab_size(),
        [&tok](int32_t id) { return tok.decode_token_bytes(id); },
        [&tok](int32_t id) { return tok.is_special_token(id); });
    slot = built;
    return built;
}

std::string_view VocabTrieIndex::token_bytes(int32_t token_id) const {
    if (token_id < 0 || (uint32_t)token_id >= vocab_size_) return {};
    const uint32_t len = tok_bytes_len_[(size_t)token_id];
    if (len == 0u) return {};
    return std::string_view(tok_bytes_arena_.data() + tok_bytes_off_[(size_t)token_id], len);
}

bool VocabTrieIndex::is_special(int32_t token_id) const {
    if (token_id < 0 || (uint32_t)token_id >= vocab_size_) return true;
    return tok_is_special_[(size_t)token_id] != 0u;
}

void VocabTrieIndex::dfs_node(uint32_t node_idx,
                              const JsonSchemaGrammar& grammar,
                              const JsonSchemaGrammar::ParserState& parent_state,
                              bool skip_plain_only_subtrees,
                              uint32_t* out_mask) const
{
    const TrieNode& tn = nodes_[node_idx];

    /* Subtree shortcut: if parent_state is in an unbounded plain string body and this entire
     * subtree's edges are pure printable ASCII excluding '"' and '\\', EVERY token in the
     * subtree is guaranteed valid without advancing byte-by-byte! */
    if (tn.suffix_plain_ascii && grammar.is_unbounded_plain_string(parent_state)) {
        for (uint32_t ti = tn.sub_tok_begin; ti < tn.sub_tok_end; ++ti) {
            const uint32_t id = (uint32_t)leaf_tokens_[ti];
            out_mask[id >> 5] |= (1u << (id & 31u));
        }
        return;
    }

    JsonSchemaGrammar::ParserState cur = parent_state;
    if (tn.edge_len > 0u) {
        const std::string_view edge(edge_bytes_.data() + tn.edge_off, tn.edge_len);
        if (!grammar.advance_bytes(cur, edge)) return;
    }

    for (uint32_t ti = tn.tok_begin; ti < tn.tok_end; ++ti) {
        const uint32_t id = (uint32_t)leaf_tokens_[ti];
        out_mask[id >> 5] |= (1u << (id & 31u));
    }

    if (tn.child_begin == tn.child_end) return;

    uint64_t next_bytes[4]{};
    grammar.allowed_next_bytes_hint(cur, next_bytes);
    if ((next_bytes[0] | next_bytes[1] | next_bytes[2] | next_bytes[3]) == 0ull) return;

    for (uint32_t ci = tn.child_begin; ci < tn.child_end; ++ci) {
        const uint8_t fb = child_first_byte_[ci];
        if (!mask256_test(next_bytes, fb)) continue;
        const uint32_t cnode = child_node_idx_[ci];
        if (skip_plain_only_subtrees && !nodes_[cnode].has_non_plain) continue;
        dfs_node(cnode, grammar, cur, skip_plain_only_subtrees, out_mask);
    }
}

void VocabTrieIndex::compute_mask(const JsonSchemaGrammar& grammar,
                                  const JsonSchemaGrammar::ParserState& state,
                                  uint32_t* out_mask,
                                  uint32_t num_words) const
{
    if (!out_mask || num_words == 0u) return;
    std::memset(out_mask, 0, (size_t)num_words * sizeof(uint32_t));
    if (state.is_dead() || nodes_.empty()) return;

    const bool plain_fast = grammar.is_unbounded_plain_string(state);
    if (plain_fast) {
        const uint32_t copy_w = std::min<uint32_t>(num_words, (uint32_t)plain_string_mask_.size());
        std::memcpy(out_mask, plain_string_mask_.data(), (size_t)copy_w * sizeof(uint32_t));
        /* Only traverse branches that contain at least one non-plain token (e.g., ", \, partial UTF-8). */
        const TrieNode& root = nodes_[0];
        uint64_t next_bytes[4]{};
        grammar.allowed_next_bytes_hint(state, next_bytes);
        for (uint32_t ci = root.child_begin; ci < root.child_end; ++ci) {
            const uint8_t fb = child_first_byte_[ci];
            if (!mask256_test(next_bytes, fb)) continue;
            const uint32_t cnode = child_node_idx_[ci];
            if (!nodes_[cnode].has_non_plain) continue;
            dfs_node(cnode, grammar, state, /*skip_plain_only_subtrees=*/true, out_mask);
        }
        return;
    }

    const TrieNode& root = nodes_[0];
    uint64_t next_bytes[4]{};
    grammar.allowed_next_bytes_hint(state, next_bytes);
    for (uint32_t ci = root.child_begin; ci < root.child_end; ++ci) {
        const uint8_t fb = child_first_byte_[ci];
        if (!mask256_test(next_bytes, fb)) continue;
        dfs_node(child_node_idx_[ci], grammar, state, /*skip_plain_only_subtrees=*/false, out_mask);
    }
}

void VocabTrieIndex::compute_mask_bruteforce(const JsonSchemaGrammar& grammar,
                                             const JsonSchemaGrammar::ParserState& state,
                                             uint32_t* out_mask,
                                             uint32_t num_words) const
{
    if (!out_mask || num_words == 0u) return;
    std::memset(out_mask, 0, (size_t)num_words * sizeof(uint32_t));
    if (state.is_dead()) return;

    for (uint32_t id = 0u; id < vocab_size_; ++id) {
        if (tok_is_special_[id]) continue;
        const uint32_t len = tok_bytes_len_[id];
        if (len == 0u) continue;
        std::string_view sv(tok_bytes_arena_.data() + tok_bytes_off_[id], len);
        JsonSchemaGrammar::ParserState st = state;
        if (grammar.advance_bytes(st, sv)) {
            if ((id >> 5) < num_words) {
                out_mask[id >> 5] |= (1u << (id & 31u));
            }
        }
    }
}

/* ============================================================================
 * 5. Thinking-Aware Constrained Decoding Session
 * ============================================================================ */

ConstrainedDecodeSession::ConstrainedDecodeSession(
    std::shared_ptr<const JsonSchemaGrammar> grammar,
    std::shared_ptr<const VocabTrieIndex> vocab_trie,
    std::vector<int32_t> eos_token_ids,
    int32_t think_open_id,
    int32_t think_close_id,
    bool thinking_prefilled_open,
    bool thinking_disabled)
    : grammar_(std::move(grammar)),
      vocab_trie_(std::move(vocab_trie)),
      eos_token_ids_(std::move(eos_token_ids)),
      think_open_id_(think_open_id),
      think_close_id_(think_close_id)
{
    state_ = grammar_ ? grammar_->initial_state() : JsonSchemaGrammar::ParserState{};
    if (thinking_prefilled_open) {
        phase_ = Phase::IN_THINK;
    } else if (!thinking_disabled && think_open_id_ >= 0 && think_close_id_ >= 0) {
        phase_ = Phase::THINK_MAY_OPEN;
    } else {
        phase_ = Phase::JSON_BODY;
    }
}

bool ConstrainedDecodeSession::is_eos(int32_t token_id) const {
    for (int32_t e : eos_token_ids_) {
        if (token_id == e) return true;
    }
    return false;
}

void ConstrainedDecodeSession::set_eos_bits(uint32_t* mask_words, uint32_t num_words) const {
    for (int32_t e : eos_token_ids_) {
        if (e >= 0 && ((uint32_t)e >> 5) < num_words) {
            mask_words[(uint32_t)e >> 5] |= (1u << ((uint32_t)e & 31u));
        }
    }
}

void ConstrainedDecodeSession::fill_allowed_mask(uint32_t* mask_words, uint32_t num_words) const {
    if (!mask_words || num_words == 0u) return;

    if (phase_ == Phase::IN_THINK || phase_ == Phase::DONE) {
        std::memset(mask_words, 0xFF, (size_t)num_words * sizeof(uint32_t));
        return;
    }

    if (phase_ == Phase::EXPECT_EOS) {
        std::memset(mask_words, 0, (size_t)num_words * sizeof(uint32_t));
        set_eos_bits(mask_words, num_words);
        return;
    }

    /* THINK_MAY_OPEN or JSON_BODY */
    if (grammar_ && vocab_trie_) {
        vocab_trie_->compute_mask(*grammar_, state_, mask_words, num_words);
    } else {
        std::memset(mask_words, 0, (size_t)num_words * sizeof(uint32_t));
    }

    if (phase_ == Phase::THINK_MAY_OPEN) {
        if (think_open_id_ >= 0 && ((uint32_t)think_open_id_ >> 5) < num_words) {
            mask_words[(uint32_t)think_open_id_ >> 5] |= (1u << ((uint32_t)think_open_id_ & 31u));
        }
    } else if (phase_ == Phase::JSON_BODY) {
        if (grammar_ && grammar_->is_accepting(state_)) {
            set_eos_bits(mask_words, num_words);
        }
    }

    /* Completeness safety guard: NEVER return an all-zero mask! */
    uint32_t any_bit = 0u;
    for (uint32_t w = 0u; w < num_words; ++w) any_bit |= mask_words[w];
    if (any_bit == 0u) {
        set_eos_bits(mask_words, num_words);
    }
}

void ConstrainedDecodeSession::advance(int32_t token_id) {
    if (phase_ == Phase::DONE) return;
    if (is_eos(token_id)) {
        phase_ = Phase::DONE;
        return;
    }

    if (phase_ == Phase::THINK_MAY_OPEN) {
        if (think_open_id_ >= 0 && token_id == think_open_id_) {
            phase_ = Phase::IN_THINK;
            return;
        }
        /* Non-thinking token emitted at step 0 -> lock into JSON mode */
        phase_ = Phase::JSON_BODY;
        /* fall through to advance JSON parser with this token */
    } else if (phase_ == Phase::IN_THINK) {
        if (think_close_id_ >= 0 && token_id == think_close_id_) {
            phase_ = Phase::JSON_BODY;
        }
        return;
    } else if (phase_ == Phase::EXPECT_EOS) {
        return;
    }

    /* JSON_BODY */
    if (!grammar_ || !vocab_trie_) return;
    if (vocab_trie_->is_special(token_id)) return;
    std::string_view bytes = vocab_trie_->token_bytes(token_id);
    if (!bytes.empty()) {
        grammar_->advance_bytes(state_, bytes);
        if (grammar_->is_definitively_complete(state_)) {
            phase_ = Phase::EXPECT_EOS;
        }
    }
}

/* ============================================================================
 * 6. Shared HTTP Request Validation Helper
 * ============================================================================ */

bool parse_and_compile_response_format(
    const JsonValue* fmt_v,
    bool flat_responses_api,
    std::shared_ptr<const JsonSchemaGrammar>& out_grammar,
    std::string& out_schema_json,
    std::string& err)
{
    out_grammar.reset();
    out_schema_json.clear();
    if (!fmt_v || fmt_v->is_null()) return true;

    const char* field_name = flat_responses_api ? "'text.format'" : "'response_format'";
    if (!fmt_v->is_object()) {
        err = std::string(field_name) + " must be a JSON object";
        return false;
    }

    const JsonValue* tv = fmt_v->get("type");
    if (!tv || !tv->is_string()) {
        err = std::string(field_name) + ".type must be a string ('text', 'json_object', or 'json_schema')";
        return false;
    }

    if (tv->sval == "text") {
        return true;
    }

    if (tv->sval == "json_object") {
        std::string cerr;
        auto g = JsonSchemaGrammar::compile_json_object(cerr);
        if (!g) {
            err = "Failed to compile json_object grammar: " + cerr;
            return false;
        }
        out_grammar = std::move(g);
        out_schema_json = "{\"type\": \"object\"}";
        return true;
    }

    if (tv->sval == "json_schema") {
        const JsonValue* spec_obj = nullptr;
        std::string prefix;
        if (flat_responses_api) {
            spec_obj = fmt_v;
            prefix   = "text.format";
        } else {
            const JsonValue* jsv = fmt_v->get("json_schema");
            if (!jsv || !jsv->is_object()) {
                err = "'response_format.json_schema' must be a JSON object";
                return false;
            }
            spec_obj = jsv;
            prefix   = "response_format.json_schema";
        }

        const JsonValue* name_v = spec_obj->get("name");
        if (!name_v || !name_v->is_string() || name_v->sval.empty()) {
            err = "'" + prefix + ".name' must be a non-empty string";
            return false;
        }
        if (const JsonValue* strict_v = spec_obj->get("strict")) {
            if (!strict_v->is_null() && !strict_v->is_bool()) {
                err = "'" + prefix + ".strict' must be a boolean";
                return false;
            }
        }
        if (const JsonValue* desc_v = spec_obj->get("description")) {
            if (!desc_v->is_null() && !desc_v->is_string()) {
                err = "'" + prefix + ".description' must be a string";
                return false;
            }
        }
        const JsonValue* schema_v = spec_obj->get("schema");
        if (!schema_v || !schema_v->is_object()) {
            err = "'" + prefix + ".schema' must be a JSON object";
            return false;
        }

        std::string cerr;
        auto g = JsonSchemaGrammar::compile(*schema_v, cerr);
        if (!g) {
            err = "Invalid or unsupported JSON Schema in '" + prefix + ".schema': " + cerr;
            return false;
        }
        out_grammar     = std::move(g);
        out_schema_json = schema_v->to_json(/*python_spacing=*/true);
        return true;
    }

    err = "Unsupported " + std::string(field_name) + ".type: '" + tv->sval +
          "' (expected 'text', 'json_object', or 'json_schema')";
    return false;
}

} /* namespace sparkles */
