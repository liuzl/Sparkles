#pragma once
/*
 * Minimal, self-contained C++17 JSON parser & serializer for Sparkles Serving Engine.
 * Supports strict RFC 8259 JSON: objects, arrays, valid UTF-8 strings (rejecting
 * lone UTF-16 surrogates & invalid UTF-8), exact int64/uint64/finite-double numbers,
 * booleans, and null. Zero external dependencies.
 */

#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <errno.h>
#include <cmath>
#include <limits>
#include <map>
#include <string>
#include <string_view>
#include <vector>

namespace sparkles {

/* Validate one RFC 3629 UTF-8 sequence starting at s[i].
 * Returns sequence length (1..4) if valid, or 0 if invalid. */
static inline size_t utf8_valid_seq_len(std::string_view s, size_t i) {
    const size_t n = s.size();
    if (i >= n) return 0u;
    const uint8_t b0 = (uint8_t)s[i];
    if (b0 < 0x80u) return 1u;
    if (b0 >= 0xC2u && b0 <= 0xDFu) {
        if (i + 1u >= n) return 0u;
        const uint8_t b1 = (uint8_t)s[i + 1u];
        return ((b1 & 0xC0u) == 0x80u) ? 2u : 0u;
    }
    if (b0 >= 0xE0u && b0 <= 0xEFu) {
        if (i + 2u >= n) return 0u;
        const uint8_t b1 = (uint8_t)s[i + 1u];
        const uint8_t b2 = (uint8_t)s[i + 2u];
        if ((b2 & 0xC0u) != 0x80u) return 0u;
        if (b0 == 0xE0u) return (b1 >= 0xA0u && b1 <= 0xBFu) ? 3u : 0u;
        if (b0 == 0xEDu) return (b1 >= 0x80u && b1 <= 0x9Fu) ? 3u : 0u; /* rejects UTF-16 surrogates */
        return ((b1 & 0xC0u) == 0x80u) ? 3u : 0u;
    }
    if (b0 >= 0xF0u && b0 <= 0xF4u) {
        if (i + 3u >= n) return 0u;
        const uint8_t b1 = (uint8_t)s[i + 1u];
        const uint8_t b2 = (uint8_t)s[i + 2u];
        const uint8_t b3 = (uint8_t)s[i + 3u];
        if ((b2 & 0xC0u) != 0x80u || (b3 & 0xC0u) != 0x80u) return 0u;
        if (b0 == 0xF0u) return (b1 >= 0x90u && b1 <= 0xBFu) ? 4u : 0u;
        if (b0 == 0xF4u) return (b1 >= 0x80u && b1 <= 0x8Fu) ? 4u : 0u;
        return ((b1 & 0xC0u) == 0x80u) ? 4u : 0u;
    }
    return 0u;
}

struct JsonValue {
    enum Type {
        NUL = 0,
        BOOL,
        NUMBER,
        STRING,
        ARRAY,
        OBJECT
    };

    Type     type       = NUL;
    bool     bval       = false;
    double   nval       = 0.0;
    bool     has_int64  = false;
    int64_t  ival       = 0;
    bool     has_uint64 = false;
    uint64_t uval       = 0ull;
    std::string num_raw;
    std::string sval;
    std::vector<JsonValue> arr;
    std::map<std::string, JsonValue> obj;
    std::vector<std::string> obj_keys; /* Preserves JSON insertion order */

    void set(const std::string& k, JsonValue v) {
        type = OBJECT;
        if (obj.find(k) == obj.end()) obj_keys.push_back(k);
        obj[k] = std::move(v);
    }

    std::string to_json(bool python_spacing = false) const;

    bool is_null()   const { return type == NUL; }
    bool is_bool()   const { return type == BOOL; }
    bool is_number() const { return type == NUMBER; }
    bool is_string() const { return type == STRING; }
    bool is_array()  const { return type == ARRAY; }
    bool is_object() const { return type == OBJECT; }

    const JsonValue* get(const std::string& k) const {
        if (type != OBJECT) return nullptr;
        auto it = obj.find(k);
        return (it != obj.end()) ? &it->second : nullptr;
    }

    bool try_int64(int64_t& out) const {
        if (type != NUMBER) return false;
        if (has_int64) { out = ival; return true; }
        return false;
    }

    bool try_uint64(uint64_t& out) const {
        if (type != NUMBER) return false;
        if (has_uint64) { out = uval; return true; }
        return false;
    }

    bool try_double(double& out) const {
        if (type != NUMBER || !std::isfinite(nval)) return false;
        out = nval;
        return true;
    }

    /* Exact decimal comparison of a JSON NUMBER literal against a non-negative integer rhs
     * without float64 rounding or underflow (e.g. distinguishes 1e-400 > 0, -1e-400 < 0,
     * 0.99999999999999999 < 1, and 1.00000000000000001 > 1).
     * Returns -1 if exact value < rhs, 0 if equal, +1 if > rhs. */
    int cmp_decimal_uint(uint64_t rhs) const {
        const std::string& s = num_raw;
        size_t i = 0u;
        const size_t n = s.size();
        bool neg = false;
        if (i < n && s[i] == '-') { neg = true; ++i; }

        std::string digits;
        digits.reserve(n);
        size_t frac_len = 0u;
        while (i < n && s[i] >= '0' && s[i] <= '9') { digits.push_back(s[i++]); }
        if (i < n && s[i] == '.') {
            ++i;
            while (i < n && s[i] >= '0' && s[i] <= '9') { digits.push_back(s[i++]); ++frac_len; }
        }
        int64_t exp10 = 0;
        if (i < n && (s[i] == 'e' || s[i] == 'E')) {
            ++i;
            bool exp_neg = false;
            if (i < n && (s[i] == '+' || s[i] == '-')) { exp_neg = (s[i] == '-'); ++i; }
            int64_t emag = 0;
            constexpr int64_t EXP_CLAMP = 1000000000LL;
            while (i < n && s[i] >= '0' && s[i] <= '9') {
                if (emag < EXP_CLAMP) emag = emag * 10 + (int64_t)(s[i] - '0');
                ++i;
            }
            exp10 = exp_neg ? -emag : emag;
        }

        size_t first_nz = 0u;
        while (first_nz < digits.size() && digits[first_nz] == '0') ++first_nz;
        if (first_nz == digits.size()) {
            /* Exact mathematical zero (including -0.0) */
            return (rhs == 0ull) ? 0 : -1;
        }
        size_t last_nz = digits.size();
        while (last_nz > first_nz && digits[last_nz - 1u] == '0') --last_nz;

        const size_t trimmed_trailing = digits.size() - last_nz;
        std::string norm = digits.substr(first_nz, last_nz - first_nz);
        const int64_t scale = exp10 - (int64_t)frac_len + (int64_t)trimmed_trailing;
        const int64_t msd_pos = (int64_t)norm.size() - 1 + scale;

        if (rhs == 0ull) return neg ? -1 : 1;
        if (neg) return -1;

        std::string rstr = std::to_string(rhs);
        size_t r_last = rstr.size();
        while (r_last > 0u && rstr[r_last - 1u] == '0') --r_last;
        const int64_t r_msd_pos = (int64_t)rstr.size() - 1;
        std::string rnorm = rstr.substr(0u, r_last);

        if (msd_pos < r_msd_pos) return -1;
        if (msd_pos > r_msd_pos) return 1;
        if (norm < rnorm) return -1;
        if (norm > rnorm) return 1;
        return 0;
    }

    std::string str_or(const std::string& k, const std::string& def = "") const {
        const JsonValue* v = get(k);
        return (v && v->is_string()) ? v->sval : def;
    }

    bool bool_or(const std::string& k, bool def = false) const {
        const JsonValue* v = get(k);
        return (v && v->is_bool()) ? v->bval : def;
    }

    double num_or(const std::string& k, double def = 0.0) const {
        const JsonValue* v = get(k);
        double out = def;
        return (v && v->try_double(out)) ? out : def;
    }

    int64_t int_or(const std::string& k, int64_t def = 0) const {
        const JsonValue* v = get(k);
        int64_t out = def;
        return (v && v->try_int64(out)) ? out : def;
    }
};

class JsonParser {
public:
    static bool parse(std::string_view src, JsonValue& out, std::string* err = nullptr, bool strict_keys = false) {
        JsonParser p(src);
        p.strict_keys_ = strict_keys;
        p.skip_ws();
        if (!p.parse_value(out, 0)) {
            if (err) *err = p.err_;
            return false;
        }
        p.skip_ws();
        if (p.pos_ != p.src_.size()) {
            if (err) *err = "trailing characters after JSON value";
            return false;
        }
        return true;
    }

private:
    bool strict_keys_ = false;
    explicit JsonParser(std::string_view s) : src_(s) {}

    void skip_ws() {
        while (pos_ < src_.size()) {
            char c = src_[pos_];
            if (c == ' ' || c == '\t' || c == '\r' || c == '\n') ++pos_;
            else break;
        }
    }

    bool parse_hex4(uint32_t& out) {
        if (pos_ + 4u > src_.size()) { err_ = "truncated \\u escape"; return false; }
        uint32_t v = 0u;
        for (int i = 0; i < 4; ++i) {
            char c = src_[pos_++];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= (uint32_t)(c - '0');
            else if (c >= 'a' && c <= 'f') v |= (uint32_t)(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= (uint32_t)(c - 'A' + 10);
            else { err_ = "invalid hex digit in \\u escape"; return false; }
        }
        out = v;
        return true;
    }

    static void append_utf8(std::string& dst, uint32_t cp) {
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

    bool parse_string(std::string& out) {
        if (pos_ >= src_.size() || src_[pos_] != '"') { err_ = "expected '\"'"; return false; }
        ++pos_;
        out.clear();
        while (pos_ < src_.size()) {
            const unsigned char c = (unsigned char)src_[pos_];
            if (c == '"') { ++pos_; return true; }
            if (c < 0x20u) { err_ = "unescaped control char in string"; return false; }
            if (c != '\\') {
                if (c < 0x80u) {
                    out.push_back((char)c);
                    ++pos_;
                } else {
                    const size_t slen = utf8_valid_seq_len(src_, pos_);
                    if (slen == 0u) { err_ = "invalid UTF-8 sequence in string"; return false; }
                    out.append(src_.data() + pos_, slen);
                    pos_ += slen;
                }
                continue;
            }
            ++pos_;
            if (pos_ >= src_.size()) { err_ = "truncated escape"; return false; }
            char e = src_[pos_++];
            switch (e) {
                case '"':  out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/':  out.push_back('/'); break;
                case 'b':  out.push_back('\b'); break;
                case 'f':  out.push_back('\f'); break;
                case 'n':  out.push_back('\n'); break;
                case 'r':  out.push_back('\r'); break;
                case 't':  out.push_back('\t'); break;
                case 'u': {
                    uint32_t u1 = 0u;
                    if (!parse_hex4(u1)) return false;
                    if (u1 >= 0xDC00u && u1 <= 0xDFFFu) {
                        err_ = "lone UTF-16 low surrogate in string";
                        return false;
                    }
                    if (u1 >= 0xD800u && u1 <= 0xDBFFu) {
                        if (pos_ + 2u > src_.size() || src_[pos_] != '\\' || src_[pos_ + 1u] != 'u') {
                            err_ = "lone UTF-16 high surrogate in string";
                            return false;
                        }
                        pos_ += 2u;
                        uint32_t u2 = 0u;
                        if (!parse_hex4(u2)) return false;
                        if (u2 < 0xDC00u || u2 > 0xDFFFu) {
                            err_ = "invalid UTF-16 surrogate pair in string";
                            return false;
                        }
                        uint32_t cp = 0x10000u + (((u1 - 0xD800u) << 10) | (u2 - 0xDC00u));
                        append_utf8(out, cp);
                    } else {
                        append_utf8(out, u1);
                    }
                    break;
                }
                default:
                    err_ = "invalid escape character";
                    return false;
            }
        }
        err_ = "unterminated string";
        return false;
    }

    bool parse_number(JsonValue& out) {
        const size_t start = pos_;
        bool neg = false;
        if (src_[pos_] == '-') { neg = true; ++pos_; }
        if (pos_ >= src_.size() || src_[pos_] < '0' || src_[pos_] > '9') {
            err_ = "invalid number";
            return false;
        }
        if (src_[pos_] == '0') {
            ++pos_;
            if (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') {
                err_ = "leading zero in number";
                return false;
            }
        } else {
            while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') ++pos_;
        }
        bool is_float = false;
        if (pos_ < src_.size() && src_[pos_] == '.') {
            is_float = true;
            ++pos_;
            if (pos_ >= src_.size() || src_[pos_] < '0' || src_[pos_] > '9') {
                err_ = "missing fractional digits in number";
                return false;
            }
            while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') ++pos_;
        }
        if (pos_ < src_.size() && (src_[pos_] == 'e' || src_[pos_] == 'E')) {
            is_float = true;
            ++pos_;
            if (pos_ < src_.size() && (src_[pos_] == '+' || src_[pos_] == '-')) ++pos_;
            if (pos_ >= src_.size() || src_[pos_] < '0' || src_[pos_] > '9') {
                err_ = "missing exponent digits in number";
                return false;
            }
            while (pos_ < src_.size() && src_[pos_] >= '0' && src_[pos_] <= '9') ++pos_;
        }

        std::string num_s(src_.substr(start, pos_ - start));
        errno = 0;
        char* endp = nullptr;
        double dv = strtod(num_s.c_str(), &endp);
        if (!endp || *endp != '\0' || !std::isfinite(dv)) {
            err_ = "number out of finite range";
            return false;
        }

        out = JsonValue{};
        out.type = JsonValue::NUMBER;
        out.nval = dv;
        out.num_raw = num_s;
        if (!is_float) {
            errno = 0;
            char* iend = nullptr;
            long long iv = strtoll(num_s.c_str(), &iend, 10);
            if (errno != ERANGE && iend && *iend == '\0') {
                out.has_int64 = true;
                out.ival = (int64_t)iv;
            }
            if (!neg) {
                errno = 0;
                char* uend = nullptr;
                unsigned long long uv = strtoull(num_s.c_str(), &uend, 10);
                if (errno != ERANGE && uend && *uend == '\0') {
                    out.has_uint64 = true;
                    out.uval = (uint64_t)uv;
                }
            }
        }
        return true;
    }

    bool parse_value(JsonValue& out, int depth) {
        if (depth > 64) { err_ = "JSON nesting too deep"; return false; }
        if (++node_count_ > MAX_JSON_NODES) { err_ = "JSON exceeds maximum node limit"; return false; }
        skip_ws();
        if (pos_ >= src_.size()) { err_ = "unexpected EOF"; return false; }
        char c = src_[pos_];
        if (c == '"') {
            out.type = JsonValue::STRING;
            return parse_string(out.sval);
        }
        if (c == '{') {
            ++pos_;
            out.type = JsonValue::OBJECT;
            out.obj.clear();
            out.obj_keys.clear();
            skip_ws();
            if (pos_ < src_.size() && src_[pos_] == '}') { ++pos_; return true; }
            while (pos_ < src_.size()) {
                skip_ws();
                std::string k;
                if (!parse_string(k)) return false;
                skip_ws();
                if (pos_ >= src_.size() || src_[pos_] != ':') { err_ = "expected ':'"; return false; }
                ++pos_;
                JsonValue v;
                if (!parse_value(v, depth + 1)) return false;
                if (out.obj.find(k) == out.obj.end()) out.obj_keys.push_back(k);
                else if (strict_keys_) { err_="duplicate key"; return false; }
                out.obj[std::move(k)] = std::move(v);
                skip_ws();
                if (pos_ < src_.size() && src_[pos_] == ',') { ++pos_; continue; }
                if (pos_ < src_.size() && src_[pos_] == '}') { ++pos_; return true; }
                err_ = "expected ',' or '}'";
                return false;
            }
            err_ = "unterminated object";
            return false;
        }
        if (c == '[') {
            ++pos_;
            out.type = JsonValue::ARRAY;
            out.arr.clear();
            skip_ws();
            if (pos_ < src_.size() && src_[pos_] == ']') { ++pos_; return true; }
            while (pos_ < src_.size()) {
                JsonValue v;
                if (!parse_value(v, depth + 1)) return false;
                out.arr.push_back(std::move(v));
                skip_ws();
                if (pos_ < src_.size() && src_[pos_] == ',') { ++pos_; continue; }
                if (pos_ < src_.size() && src_[pos_] == ']') { ++pos_; return true; }
                err_ = "expected ',' or ']'";
                return false;
            }
            err_ = "unterminated array";
            return false;
        }
        if (c == 't' && src_.substr(pos_, 4) == "true") {
            pos_ += 4;
            out.type = JsonValue::BOOL;
            out.bval = true;
            return true;
        }
        if (c == 'f' && src_.substr(pos_, 5) == "false") {
            pos_ += 5;
            out.type = JsonValue::BOOL;
            out.bval = false;
            return true;
        }
        if (c == 'n' && src_.substr(pos_, 4) == "null") {
            pos_ += 4;
            out.type = JsonValue::NUL;
            return true;
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            return parse_number(out);
        }
        err_ = "unexpected character";
        return false;
    }

    static constexpr size_t MAX_JSON_NODES = 1100000u;
    std::string_view src_;
    size_t           pos_        = 0u;
    size_t           node_count_ = 0u;
    std::string      err_;
};

/* Escape UTF-8 string content for inside a JSON string literal (no outer quotes),
 * defensively replacing any invalid UTF-8 bytes with U+FFFD. */
static inline std::string json_escape_inner(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 4u);
    const size_t n = s.size();
    size_t i = 0u;
    while (i < n) {
        const unsigned char c = (unsigned char)s[i];
        switch (c) {
            case '"':  out += "\\\""; ++i; break;
            case '\\': out += "\\\\"; ++i; break;
            case '\b': out += "\\b";  ++i; break;
            case '\f': out += "\\f";  ++i; break;
            case '\n': out += "\\n";  ++i; break;
            case '\r': out += "\\r";  ++i; break;
            case '\t': out += "\\t";  ++i; break;
            default:
                if (c < 0x20u) {
                    char buf[8];
                    snprintf(buf, sizeof(buf), "\\u%04x", (unsigned)c);
                    out += buf;
                    ++i;
                } else if (c < 0x80u) {
                    out.push_back((char)c);
                    ++i;
                } else {
                    const size_t slen = utf8_valid_seq_len(s, i);
                    if (slen > 0u) {
                        out.append(s.data() + i, slen);
                        i += slen;
                    } else {
                        out += "\xEF\xBF\xBD"; /* U+FFFD replacement */
                        ++i;
                    }
                }
                break;
        }
    }
    return out;
}

/* Escape a UTF-8 string into a valid RFC 8259 JSON string literal,
 * defensively replacing any invalid UTF-8 bytes with U+FFFD. */
static inline std::string json_escape(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 8u);
    out.push_back('"');
    out += json_escape_inner(s);
    out.push_back('"');
    return out;
}

inline std::string JsonValue::to_json(bool python_spacing) const {
    const char* item_sep = python_spacing ? ", " : ",";
    const char* kv_sep   = python_spacing ? ": " : ":";
    switch (type) {
        case NUL:  return "null";
        case BOOL: return bval ? "true" : "false";
        case NUMBER: {
            if (has_int64)  return std::to_string(ival);
            if (has_uint64) return std::to_string(uval);
            if (!num_raw.empty()) return num_raw;
            char buf[64];
            snprintf(buf, sizeof(buf), "%.17g", nval);
            return std::string(buf);
        }
        case STRING:
            return json_escape(sval);
        case ARRAY: {
            std::string out = "[";
            for (size_t i = 0u; i < arr.size(); ++i) {
                if (i > 0u) out += item_sep;
                out += arr[i].to_json(python_spacing);
            }
            out.push_back(']');
            return out;
        }
        case OBJECT: {
            std::string out = "{";
            if (!obj_keys.empty()) {
                bool first = true;
                for (const auto& k : obj_keys) {
                    auto it = obj.find(k);
                    if (it == obj.end()) continue;
                    if (!first) out += item_sep;
                    first = false;
                    out += json_escape(k);
                    out += kv_sep;
                    out += it->second.to_json(python_spacing);
                }
            } else {
                bool first = true;
                for (const auto& kv : obj) {
                    if (!first) out += item_sep;
                    first = false;
                    out += json_escape(kv.first);
                    out += kv_sep;
                    out += kv.second.to_json(python_spacing);
                }
            }
            out.push_back('}');
            return out;
        }
    }
    return "null";
}

} /* namespace sparkles */
