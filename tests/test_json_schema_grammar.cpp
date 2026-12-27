/*
 * Exhaustive CPU Unit Tests, Brute-Force vs Compressed Byte-Trie Equivalence Tests,
 * and Latency Benchmark for Sparkles Clean-Room JSON Schema Grammar Engine.
 *
 * Run under both Release (-O3) and ASan+UBSan+LSan (-fsanitize=address,undefined).
 * Optional real 262K M5 Tekken vocab test/benchmark via env SPARKLES_TEST_M5_TOK_DIR
 * (zero hardcoded local paths!).
 */

#include "core/json_schema_grammar.h"
#include "m5_tokenizer.h"

#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

using namespace sparkles;

static int g_failures = 0;

#define CHECK(cond, msg) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, (msg)); \
        ++g_failures; \
        return; \
    } \
} while (0)

static std::shared_ptr<const JsonSchemaGrammar> must_compile(const char* schema_json) {
    JsonValue v;
    std::string perr;
    if (!JsonParser::parse(schema_json, v, &perr)) {
        std::fprintf(stderr, "[FAIL] test schema JSON parse error: %s\n", perr.c_str());
        ++g_failures;
        return nullptr;
    }
    std::string cerr;
    auto g = JsonSchemaGrammar::compile(v, cerr);
    if (!g) {
        std::fprintf(stderr, "[FAIL] expected schema to compile, got error: %s\n  schema=%s\n",
                     cerr.c_str(), schema_json);
        ++g_failures;
        return nullptr;
    }
    return g;
}

static bool grammar_matches(const JsonSchemaGrammar& g, std::string_view input) {
    auto st = g.initial_state();
    if (!g.advance_bytes(st, input)) return false;
    return g.is_accepting(st);
}

static bool must_reject_schema(const char* schema_json, std::string* out_err = nullptr) {
    JsonValue v;
    std::string perr;
    if (!JsonParser::parse(schema_json, v, &perr)) {
        std::fprintf(stderr, "[FAIL] invalid test JSON: %s\n", perr.c_str());
        ++g_failures;
        return false;
    }
    std::string cerr;
    auto g = JsonSchemaGrammar::compile(v, cerr);
    if (g != nullptr) {
        std::fprintf(stderr, "[FAIL] expected schema to be REJECTED, but it compiled!\n  schema=%s\n",
                     schema_json);
        ++g_failures;
        return false;
    }
    if (cerr.empty()) {
        std::fprintf(stderr, "[FAIL] rejected schema returned empty error message\n");
        ++g_failures;
        return false;
    }
    if (out_err) *out_err = cerr;
    return true;
}

/* ============================================================================
 * 1. Primitives, Numbers, Strings, Escapes, UTF-8, Length, Format, Pattern
 * ============================================================================ */

static void test_primitives_and_numbers() {
    /* integer */
    {
        auto g = must_compile(R"({"type":"integer"})");
        CHECK(g != nullptr, "compile integer");
        CHECK(grammar_matches(*g, "0"), "int 0");
        CHECK(grammar_matches(*g, "-0"), "int -0");
        CHECK(grammar_matches(*g, "42"), "int 42");
        CHECK(grammar_matches(*g, "-1234567890"), "int neg");
        CHECK(grammar_matches(*g, "  99 \n"), "int with ws");
        CHECK(!grammar_matches(*g, "01"), "reject leading zero");
        CHECK(!grammar_matches(*g, "-01"), "reject neg leading zero");
        CHECK(!grammar_matches(*g, "3.14"), "reject float as integer");
        CHECK(!grammar_matches(*g, "1e5"), "reject exp as integer");
        CHECK(!grammar_matches(*g, "-"), "reject bare minus");
        CHECK(!grammar_matches(*g, "+1"), "reject leading plus");
        CHECK(!grammar_matches(*g, "\"1\""), "reject string as integer");
    }

    /* number */
    {
        auto g = must_compile(R"({"type":"number"})");
        CHECK(g != nullptr, "compile number");
        CHECK(grammar_matches(*g, "0"), "num 0");
        CHECK(grammar_matches(*g, "0.0"), "num 0.0");
        CHECK(grammar_matches(*g, "-3.14159"), "num neg float");
        CHECK(grammar_matches(*g, "1e10"), "num exp");
        CHECK(grammar_matches(*g, "2.5E-3"), "num float exp");
        CHECK(grammar_matches(*g, "-0.5e+2"), "num neg float exp");
        CHECK(!grammar_matches(*g, "1."), "reject trailing dot");
        CHECK(!grammar_matches(*g, ".5"), "reject leading dot");
        CHECK(!grammar_matches(*g, "1e"), "reject empty exp");
        CHECK(!grammar_matches(*g, "1e+"), "reject sign-only exp");
        CHECK(!grammar_matches(*g, "01.5"), "reject leading zero float");
        CHECK(!grammar_matches(*g, "NaN"), "reject NaN");
    }

    /* boolean & null & type array */
    {
        auto gb = must_compile(R"({"type":"boolean"})");
        CHECK(gb && grammar_matches(*gb, "true") && grammar_matches(*gb, "false"), "bool");
        CHECK(!grammar_matches(*gb, "True") && !grammar_matches(*gb, "1") && !grammar_matches(*gb, "null"), "bool reject");

        auto gn = must_compile(R"({"type":"null"})");
        CHECK(gn && grammar_matches(*gn, "null") && !grammar_matches(*gn, "false"), "null");

        auto gsn = must_compile(R"({"type":["string","null"]})");
        CHECK(gsn && grammar_matches(*gsn, "\"hello\"") && grammar_matches(*gsn, "null"), "nullable string");
        CHECK(!grammar_matches(*gsn, "123") && !grammar_matches(*gsn, "true"), "nullable string reject");
    }

    std::printf("[PASS] test_primitives_and_numbers\n");
}

static void test_strings_utf8_length_format_pattern() {
    /* RFC 8259 string escapes + UTF-8 + surrogate pairs + control char rejection */
    {
        auto g = must_compile(R"({"type":"string"})");
        CHECK(g != nullptr, "compile string");
        CHECK(grammar_matches(*g, R"("")"), "empty string");
        CHECK(grammar_matches(*g, R"("hello \"world\" \\ \/ \b\f\n\r\t \u0041 \uD83D\uDE00")"), "all escapes + surrogate pair");
        CHECK(grammar_matches(*g, "\"caf\xC3\xA9 \xE2\x82\xAC \xF0\x9F\x98\x80\""), "2/3/4-byte valid UTF-8");
        CHECK(!grammar_matches(*g, std::string("\"a\x01""b\"")), "reject unescaped control 0x01");
        CHECK(!grammar_matches(*g, std::string("\"a\nb\"")), "reject unescaped newline");
        CHECK(!grammar_matches(*g, std::string("\"a\tb\"")), "reject unescaped tab");
        CHECK(!grammar_matches(*g, R"("\x41")"), "reject invalid escape \\x");
        CHECK(!grammar_matches(*g, R"("\u123")"), "reject short \\u");
        CHECK(!grammar_matches(*g, R"("\uD83D")"), "reject lone high surrogate");
        CHECK(!grammar_matches(*g, R"("\uDE00")"), "reject lone low surrogate");
        CHECK(!grammar_matches(*g, R"("\uD83D\u0041")"), "reject high surrogate + non-low");
        CHECK(!grammar_matches(*g, std::string("\"\xC0\xAF\"")), "reject overlong UTF-8");
        CHECK(!grammar_matches(*g, std::string("\"\xED\xA0\x80\"")), "reject UTF-8 encoded surrogate");
        CHECK(!grammar_matches(*g, std::string("\"\xF5\x80\x80\x80\"")), "reject >U+10FFFF UTF-8");
        CHECK(!grammar_matches(*g, std::string("\"\x80\"")), "reject stray continuation byte");
    }

    /* minLength / maxLength (Unicode codepoint counts) */
    {
        auto g = must_compile(R"({"type":"string","minLength":2,"maxLength":4})");
        CHECK(g != nullptr, "compile min/maxLength");
        CHECK(!grammar_matches(*g, R"("a")"), "too short");
        CHECK(grammar_matches(*g, R"("ab")"), "min exact");
        CHECK(grammar_matches(*g, R"("abcd")"), "max exact");
        CHECK(!grammar_matches(*g, R"("abcde")"), "too long");
        /* 2 multi-byte UTF-8 chars ("é€") = 2 codepoints (5 UTF-8 bytes) -> valid! */
        CHECK(grammar_matches(*g, "\"\xC3\xA9\xE2\x82\xAC\""), "multibyte codepoint count 2");
        /* 1 emoji = 1 codepoint -> too short for minLength=2 */
        CHECK(!grammar_matches(*g, "\"\xF0\x9F\x98\x80\""), "1 emoji < minLength 2");
        /* Surrogate pair \uD83D\uDE00 = 1 codepoint; two of them = 2 codepoints */
        CHECK(!grammar_matches(*g, R"("\uD83D\uDE00")"), "1 surrogate pair < 2");
        CHECK(grammar_matches(*g, R"("\uD83D\uDE00\uD83D\uDE00")"), "2 surrogate pairs == 2");
    }

    /* format: date, time, date-time, uuid, email */
    {
        auto gd = must_compile(R"({"type":"string","format":"date"})");
        CHECK(gd && grammar_matches(*gd, R"("2026-12-22")") && !grammar_matches(*gd, R"("2026-13-01")") &&
              !grammar_matches(*gd, R"("2026-1-1")"), "format date");

        auto gt = must_compile(R"({"type":"string","format":"time"})");
        CHECK(gt && grammar_matches(*gt, R"("14:30:00Z")") && grammar_matches(*gt, R"("23:59:59.123+02:00")") &&
              !grammar_matches(*gt, R"("25:00:00Z")"), "format time");

        auto gdt = must_compile(R"({"type":"string","format":"date-time"})");
        CHECK(gdt && grammar_matches(*gdt, R"("2026-12-22T20:15:30Z")") &&
              grammar_matches(*gdt, R"("2026-12-22t08:00:00.5-05:00")") &&
              !grammar_matches(*gdt, R"("2026-12-22 20:15:30Z")"), "format date-time");

        auto gu = must_compile(R"({"type":"string","format":"uuid"})");
        CHECK(gu && grammar_matches(*gu, R"("550e8400-e29b-41d4-a716-446655440000")") &&
              !grammar_matches(*gu, R"("550e8400-e29b-41d4-a716-44665544000g")"), "format uuid");

        auto ge = must_compile(R"({"type":"string","format":"email"})");
        CHECK(ge && grammar_matches(*ge, R"("alice.bob+1@example.co.uk")") &&
              !grammar_matches(*ge, R"("not-an-email")") &&
              !grammar_matches(*ge, R"("a@localhost")"), "format email");
    }

    /* pattern (anchored & unanchored) */
    {
        auto gp1 = must_compile(R"({"type":"string","pattern":"^[A-Z]{2}-[0-9]{3,4}$"})");
        CHECK(gp1 && grammar_matches(*gp1, R"("US-123")") && grammar_matches(*gp1, R"("EU-9876")") &&
              !grammar_matches(*gp1, R"("us-123")") && !grammar_matches(*gp1, R"("US-12")") &&
              !grammar_matches(*gp1, R"("US-12345")"), "anchored pattern");

        /* Unanchored pattern per JSON Schema ECMA-262 */
        auto gp2 = must_compile(R"({"type":"string","pattern":"foo\\d+"})");
        CHECK(gp2 && grammar_matches(*gp2, R"("hello foo42 world")") &&
              grammar_matches(*gp2, R"("line1\nfoo7")") &&
              !grammar_matches(*gp2, R"("hello bar42")"), "unanchored pattern");
    }

    std::printf("[PASS] test_strings_utf8_length_format_pattern\n");
}

/* ============================================================================
 * 2. Objects, Arrays, Enums, Const, anyOf, oneOf, $ref, Cycles, json_object
 * ============================================================================ */

static void test_objects_arrays_combinators_refs() {
    /* Object: required, any key order, duplicate-key rejection, additionalProperties: false */
    {
        auto g = must_compile(R"({
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "age":  {"type": "integer"},
                "nick": {"type": "string"}
            },
            "required": ["name", "age"],
            "additionalProperties": false
        })");
        CHECK(g != nullptr, "compile object");
        CHECK(grammar_matches(*g, R"({"name":"Alice","age":30})"), "obj canonical order");
        CHECK(grammar_matches(*g, R"({ "age" : 30 , "name" : "Alice" })"), "obj reversed order + ws");
        CHECK(grammar_matches(*g, R"({"age":30,"nick":"Al","name":"Alice"})"), "obj with optional");
        CHECK(!grammar_matches(*g, R"({"name":"Alice"})"), "reject missing required key");
        CHECK(!grammar_matches(*g, R"({"name":"Alice","age":30,"extra":1})"), "reject additionalProperties");
        CHECK(!grammar_matches(*g, R"({"name":"Alice","name":"Bob","age":30})"), "reject duplicate key");
        CHECK(!grammar_matches(*g, R"({"name":"Alice","age":30,"nick":"Al",})"), "reject trailing comma");
    }

    /* Object: additionalProperties sub-schema + required key + duplicate rejection */
    {
        auto g = must_compile(R"({
            "type": "object",
            "properties": {"id": {"type": "string"}},
            "required": ["id"],
            "additionalProperties": {"type": "integer"}
        })");
        CHECK(g != nullptr, "compile additionalProperties sub-schema");
        CHECK(grammar_matches(*g, R"({"id":"x","a":1,"b":-2})"), "valid extra ints");
        CHECK(!grammar_matches(*g, R"({"id":"x","a":"str"})"), "reject wrong extra type");
        CHECK(!grammar_matches(*g, R"({"id":"x","a":1,"a":2})"), "reject duplicate extra key");
        CHECK(!grammar_matches(*g, R"({"a":1})"), "reject missing required id");
    }

    /* Arrays: items, prefixItems, items: false, minItems, maxItems */
    {
        auto g = must_compile(R"({
            "type": "array",
            "items": {"type": "integer"},
            "minItems": 1,
            "maxItems": 3
        })");
        CHECK(g != nullptr, "compile bounded array");
        CHECK(!grammar_matches(*g, "[]"), "reject empty < minItems");
        CHECK(grammar_matches(*g, "[1]"), "len 1");
        CHECK(grammar_matches(*g, "[1, 2, 3]"), "len 3");
        CHECK(!grammar_matches(*g, "[1,2,3,4]"), "reject > maxItems");
        CHECK(!grammar_matches(*g, "[1, \"two\"]"), "reject wrong item type");

        auto gtup = must_compile(R"({
            "type": "array",
            "prefixItems": [{"type": "string"}, {"type": "integer"}],
            "items": false,
            "minItems": 2
        })");
        CHECK(gtup != nullptr, "compile tuple array");
        CHECK(grammar_matches(*gtup, R"(["ok", 42])"), "valid tuple");
        CHECK(!grammar_matches(*gtup, R"(["ok"])"), "reject short tuple");
        CHECK(!grammar_matches(*gtup, R"(["ok", 42, true])"), "reject extra tuple elem");
        CHECK(!grammar_matches(*gtup, R"([42, "ok"])"), "reject swapped tuple types");
    }

    /* Enum & const (strings, overlapping prefix numbers [1, 10], bool, null, objects) */
    {
        auto ge = must_compile(R"({"enum": ["red", "green", 1, 10, true, null, {"k": [1, 2]}]})");
        CHECK(ge != nullptr, "compile mixed enum");
        CHECK(grammar_matches(*ge, R"("red")"), "enum str");
        CHECK(grammar_matches(*ge, "1"), "enum 1");
        CHECK(grammar_matches(*ge, "10"), "enum 10");
        CHECK(!grammar_matches(*ge, "100"), "reject 100");
        CHECK(grammar_matches(*ge, "true"), "enum true");
        CHECK(grammar_matches(*ge, "null"), "enum null");
        CHECK(grammar_matches(*ge, R"({ "k" : [ 1 , 2 ] })"), "enum object with flexible ws");
        CHECK(!grammar_matches(*ge, R"("blue")"), "reject non-enum");
        CHECK(!grammar_matches(*ge, R"({"k":[1,3]})"), "reject wrong enum obj");

        auto gc = must_compile(R"({"const": "fixed"})");
        CHECK(gc && grammar_matches(*gc, R"("fixed")") && !grammar_matches(*gc, R"("other")"), "const");
    }

    /* anyOf & oneOf (discriminated union + overlapping oneOf exclusivity!) */
    {
        auto gd = must_compile(R"({
            "anyOf": [
                {
                    "type": "object",
                    "properties": {"kind": {"const": "circle"}, "r": {"type": "number"}},
                    "required": ["kind", "r"],
                    "additionalProperties": false
                },
                {
                    "type": "object",
                    "properties": {"kind": {"const": "rect"}, "w": {"type": "number"}, "h": {"type": "number"}},
                    "required": ["kind", "w", "h"],
                    "additionalProperties": false
                }
            ]
        })");
        CHECK(gd != nullptr, "compile discriminated union");
        CHECK(grammar_matches(*gd, R"({"kind":"circle","r":2.5})"), "circle");
        CHECK(grammar_matches(*gd, R"({"kind":"rect","w":3,"h":4})"), "rect");
        CHECK(!grammar_matches(*gd, R"({"kind":"circle","w":3})"), "reject mismatched fields");

        /* Overlapping oneOf: integer vs number -> 5 matches BOTH (rejected!), 5.5 matches ONLY number (accepted!) */
        auto go = must_compile(R"({"oneOf": [{"type": "integer"}, {"type": "number"}]})");
        CHECK(go != nullptr, "compile overlapping oneOf");
        CHECK(!grammar_matches(*go, "5"), "oneOf must reject value matching both integer and number");
        CHECK(grammar_matches(*go, "5.5"), "oneOf must accept value matching only number");
    }

    /* Local $ref + recursive tree schema with bounded depth */
    {
        auto gr = must_compile(R"({
            "$defs": {
                "Node": {
                    "type": "object",
                    "properties": {
                        "val": {"type": "integer"},
                        "next": {"anyOf": [{"$ref": "#/$defs/Node"}, {"type": "null"}]}
                    },
                    "required": ["val", "next"],
                    "additionalProperties": false
                }
            },
            "$ref": "#/$defs/Node"
        })");
        CHECK(gr != nullptr, "compile recursive $ref");
        CHECK(grammar_matches(*gr, R"({"val":1,"next":{"val":2,"next":{"val":3,"next":null}}})"), "recursive linked list");
        CHECK(!grammar_matches(*gr, R"({"val":1,"next":{"val":"bad","next":null}})"), "reject bad nested $ref");
    }

    /* Generic json_object */
    {
        std::string err;
        auto go = JsonSchemaGrammar::compile_json_object(err);
        CHECK(go != nullptr, "compile json_object");
        CHECK(grammar_matches(*go, R"({})"), "empty obj");
        CHECK(grammar_matches(*go, R"({"a":1,"b":[true,null,{"c":"hi"}]})"), "nested json_object");
        CHECK(!grammar_matches(*go, R"([1,2,3])"), "json_object rejects top-level array");
        CHECK(!grammar_matches(*go, R"("hello")"), "json_object rejects top-level string");
        CHECK(!grammar_matches(*go, R"({"a":1,"a":2})"), "json_object rejects duplicate keys");
    }

    std::printf("[PASS] test_objects_arrays_combinators_refs\n");
}

/* ============================================================================
 * 3. Invalid & Unsupported Schema Rejection (HTTP 400 Contract)
 * ============================================================================ */

static void test_invalid_schema_rejection() {
    std::string err;
    CHECK(must_reject_schema(R"({"$ref":"https://example.com/schema.json"})", &err), "external http $ref");
    CHECK(must_reject_schema(R"({"$ref":"other.json#/a"})", &err), "external relative $ref");
    CHECK(must_reject_schema(R"({"$ref":"#/$defs/DoesNotExist"})", &err), "unresolved local $ref");
    CHECK(must_reject_schema(R"({"$ref":"#"})", &err), "direct self-cycle $ref");
    CHECK(must_reject_schema(R"({"type":"float"})", &err), "invalid type name");
    CHECK(must_reject_schema(R"({"type":[]})", &err), "empty type array");
    CHECK(must_reject_schema(R"({"type":"string","minLength":5,"maxLength":2})", &err), "minLength > maxLength");
    CHECK(must_reject_schema(R"({"type":"array","minItems":3,"maxItems":1})", &err), "minItems > maxItems");
    CHECK(must_reject_schema(R"({"type":"object","properties":{"a":{"type":"string"}},"required":["b"],"additionalProperties":false})", &err),
          "required missing with additionalProperties:false");
    CHECK(must_reject_schema(R"({"enum":[]})", &err), "empty enum");
    CHECK(must_reject_schema(R"(false)", &err), "boolean false schema");
    CHECK(must_reject_schema(R"({"not":{"type":"string"}})", &err), "unsupported not keyword");

    /* Unsupported regex features MUST fail cleanly (never silently ignored!) */
    CHECK(must_reject_schema(R"({"type":"string","pattern":"(?=abc)a"})", &err), "reject lookahead");
    CHECK(must_reject_schema(R"({"type":"string","pattern":"(?!abc)a"})", &err), "reject neg lookahead");
    CHECK(must_reject_schema(R"({"type":"string","pattern":"(?<=a)b"})", &err), "reject lookbehind");
    CHECK(must_reject_schema(R"({"type":"string","pattern":"(a)\\1"})", &err), "reject backreference");
    CHECK(must_reject_schema(R"({"type":"string","pattern":"\\bword\\b"})", &err), "reject word boundary");
    CHECK(must_reject_schema(R"({"type":"string","pattern":"[z-a]"})", &err), "reject reversed range");
    CHECK(must_reject_schema(R"({"type":"string","pattern":"a{5,2}"})", &err), "reject invalid {5,2}");
    CHECK(must_reject_schema(R"({"type":"string","pattern":"(unclosed"})", &err), "reject unclosed paren");

    /* HTTP response_format / text.format validation helper */
    {
        auto check_rf = [](const char* json_s, bool flat, bool expect_ok, bool expect_grammar) {
            JsonValue v;
            std::string pe;
            assert(JsonParser::parse(json_s, v, &pe));
            std::shared_ptr<const JsonSchemaGrammar> g;
            std::string sj, err;
            bool ok = parse_and_compile_response_format(&v, flat, g, sj, err);
            if (ok != expect_ok || (ok && ((g != nullptr) != expect_grammar))) {
                std::fprintf(stderr, "[FAIL] check_rf(%s, flat=%d): ok=%d exp=%d err=%s\n",
                             json_s, (int)flat, (int)ok, (int)expect_ok, err.c_str());
                ++g_failures;
            }
        };
        check_rf(R"({"type":"text"})", false, true, false);
        check_rf(R"({"type":"json_object"})", false, true, true);
        check_rf(R"({"type":"json_schema","json_schema":{"name":"ok","schema":{"type":"object"},"strict":true}})", false, true, true);
        check_rf(R"({"type":"json_schema","name":"ok","schema":{"type":"object"},"strict":true})", true, true, true);
        check_rf(R"({"type":"unknown"})", false, false, false);
        check_rf(R"({"type":"json_schema","json_schema":{"schema":{"type":"object"}}})", false, false, false); /* missing name */
        check_rf(R"({"type":"json_schema","json_schema":{"name":"ok"}})", false, false, false); /* missing schema */
        check_rf(R"({"type":"json_schema","json_schema":{"name":"ok","schema":{"$ref":"http://bad"}}})", false, false, false);
        check_rf(R"({"type":"json_schema","name":"ok","schema":{"type":"object"},"strict":"yes"})", true, false, false);
    }

    std::printf("[PASS] test_invalid_schema_rejection\n");
}

/* ============================================================================
 * 4. Brute-Force vs Compressed Byte-Trie VocabIndex Exact Equivalence
 * ============================================================================ */

static void assert_trie_matches_bruteforce(const VocabTrieIndex& idx,
                                           const JsonSchemaGrammar& g,
                                           const JsonSchemaGrammar::ParserState& st,
                                           const char* label)
{
    const uint32_t nw = idx.mask_words();
    std::vector<uint32_t> m_trie(nw, 0u);
    std::vector<uint32_t> m_brute(nw, 0u);
    idx.compute_mask(g, st, m_trie.data(), nw);
    idx.compute_mask_bruteforce(g, st, m_brute.data(), nw);
    if (m_trie != m_brute) {
        for (uint32_t id = 0u; id < idx.vocab_size(); ++id) {
            bool bt = ((m_trie[id >> 5] >> (id & 31u)) & 1u) != 0u;
            bool bb = ((m_brute[id >> 5] >> (id & 31u)) & 1u) != 0u;
            if (bt != bb) {
                std::string_view sv = idx.token_bytes((int32_t)id);
                std::fprintf(stderr,
                    "[FAIL] Trie != BruteForce at '%s': tok_id=%u bytes='%.*s' trie=%d brute=%d\n",
                    label, id, (int)sv.size(), sv.data(), (int)bt, (int)bb);
                ++g_failures;
                return;
            }
        }
    }
}

static void test_vocab_trie_exact_equivalence_and_sessions() {
    /* Adversarial synthetic vocabulary covering:
     *   - Special tokens (0..4)
     *   - Single ASCII bytes, multi-byte JSON punctuation tokens, whitespace tokens
     *   - Complete 2/3/4-byte UTF-8, partial UTF-8 lead/continuation bytes, invalid UTF-8 bytes
     *   - Control chars, escapes, closing-quote+comma/brace tokens, duplicate token strings */
    std::vector<std::string> vocab;
    std::vector<bool> special;
    auto add_tok = [&](std::string s, bool is_sp = false) -> int32_t {
        int32_t id = (int32_t)vocab.size();
        vocab.push_back(std::move(s));
        special.push_back(is_sp);
        return id;
    };

    const int32_t ID_BOS        = add_tok("<s>", true);
    const int32_t ID_EOS        = add_tok("</s>", true);
    const int32_t ID_THINK_OPEN = add_tok("[THINK]", true);
    const int32_t ID_THINK_END  = add_tok("[/THINK]", true);
    (void)ID_BOS;

    /* All single bytes 0x00..0xFF */
    for (int b = 0; b < 256; ++b) {
        add_tok(std::string(1, (char)b), false);
    }
    /* Multi-byte JSON & prose BPE tokens (including duplicates, escapes, partial UTF-8, valid UTF-8) */
    const std::vector<std::string> extras = {
        "{", "}", "{\n", "}\n", "}\n\n", "  ", "\n  \"", "\": ", "\": \"", "\",", "\"}", "\",\n",
        "\"name\"", "\"name\": ", "\"age\"", "\"age\": ", "\"date\"", "\"tags\"",
        "\"Alice\"", "Alice", "hello", " world", "42", "42,", "42}", "-10", "01",
        "true", "false", "null", "2026-12-22", "2026-", "12-22\"", "red\"", "green\"",
        "\\n", "\\\"", "\\\\", "\\u0041", "\\uD83D", "\\uDE00", "\\x",
        "caf\xC3\xA9", "\xE2\x82\xAC", "\xF0\x9F\x98\x80",
        "\xC3", "\xE2\x82", "\xF0\x9F", "\xA9", "\xED\xA0\x80",
        "Here is the JSON:", "```json\n", "hello\"world", "foo\nbar",
        "Alice" /* intentional duplicate byte string! */
    };
    for (const auto& e : extras) add_tok(e, false);

    auto trie = VocabTrieIndex::build(
        (uint32_t)vocab.size(),
        [&](int32_t id) { return vocab[(size_t)id]; },
        [&](int32_t id) { return special[(size_t)id]; });
    CHECK(trie != nullptr && trie->num_indexed_tokens() > 256u, "build synthetic trie");

    /* Arbitrary keys use the plain-string fast path but still reject duplicates at the quote. */
    {
        std::string err;
        auto any = JsonSchemaGrammar::compile_json_object(err);
        for (const char* p : {"{\"", "{\"na", "{\"name", "{\"\xC3", "{\"caf\xC3\xA9", "{\"a\\", "{\"name\": 1, \"",
                              "{\"name\": 1, \"name", "{\"x\": [{\"name\": \"Al", "{\"x\": [{\"name\": 1, \"name"}) {
            auto st = any->initial_state();
            CHECK(any->advance_bytes(st, p), p);
            assert_trie_matches_bruteforce(*trie, *any, st, p);
        }
    }

    auto g = must_compile(R"({
        "type": "object",
        "properties": {
            "name": {"type": "string", "minLength": 1},
            "age":  {"type": "integer"},
            "date": {"type": "string", "format": "date"},
            "color": {"enum": ["red", "green"]},
            "tags": {"type": "array", "items": {"type": "string"}, "maxItems": 2}
        },
        "required": ["name", "age"],
        "additionalProperties": false
    })");
    CHECK(g != nullptr, "compile complex test schema");

    /* Verify exact trie == brute-force at EVERY step along a full JSON trajectory! */
    const std::vector<std::pair<const char*, std::string>> prefixes = {
        {"start", ""},
        {"after_ws", "  \n"},
        {"after_open", "{"},
        {"mid_key", "{\"na"},
        {"after_key", "{\"name\""},
        {"after_colon", "{\"name\": "},
        {"in_plain_string_start", "{\"name\": \""},
        {"in_plain_string_mid", "{\"name\": \"Alice"},
        {"in_plain_string_utf8_lead", "{\"name\": \"caf\xC3"},
        {"in_plain_string_esc", "{\"name\": \"hi\\"},
        {"after_name_val", "{\"name\": \"Alice\""},
        {"after_comma", "{\"name\": \"Alice\", "},
        {"before_int", "{\"name\": \"Alice\", \"age\": "},
        {"mid_int", "{\"name\": \"Alice\", \"age\": 4"},
        {"after_req", "{\"name\": \"Alice\", \"age\": 42"},
        {"after_date_open", "{\"name\": \"Alice\", \"age\": 42, \"date\": \""},
        {"mid_date", "{\"name\": \"Alice\", \"age\": 42, \"date\": \"2026-12-"},
        {"before_enum", "{\"name\": \"Alice\", \"age\": 42, \"color\": "},
        {"before_arr", "{\"name\": \"Alice\", \"age\": 42, \"tags\": ["},
        {"complete_obj", "{\"name\": \"Alice\", \"age\": 42}"},
    };
    for (const auto& p : prefixes) {
        auto st = g->initial_state();
        CHECK(g->advance_bytes(st, p.second), p.first);
        assert_trie_matches_bruteforce(*trie, *g, st, p.first);
    }

    /* Thinking-Aware ConstrainedDecodeSession tests */
    auto bit_set = [](const std::vector<uint32_t>& m, int32_t id) -> bool {
        return ((m[(size_t)id >> 5] >> (id & 31)) & 1u) != 0u;
    };
    const int32_t ID_LBRACE = 4 + (int32_t)'{';
    const int32_t ID_PROSE  = (int32_t)vocab.size() - 4; /* "Here is the JSON:" */

    /* Path A: M5 mode (!prefilled), model emits [THINK] -> prose -> [/THINK] -> JSON -> EOS */
    {
        ConstrainedDecodeSession sess(g, trie, {ID_EOS}, ID_THINK_OPEN, ID_THINK_END,
                                      /*thinking_prefilled_open=*/false, /*thinking_disabled=*/false);
        CHECK(sess.phase() == ConstrainedDecodeSession::Phase::THINK_MAY_OPEN, "M5 starts THINK_MAY_OPEN");
        CHECK(sess.needs_mask(), "THINK_MAY_OPEN needs mask");
        std::vector<uint32_t> mask(trie->mask_words(), 0u);
        sess.fill_allowed_mask(mask.data(), trie->mask_words());
        CHECK(bit_set(mask, ID_THINK_OPEN), "step 0 allows [THINK]");
        CHECK(bit_set(mask, ID_LBRACE), "step 0 allows '{'");
        CHECK(!bit_set(mask, ID_PROSE), "step 0 forbids prose");
        CHECK(!bit_set(mask, ID_EOS), "step 0 forbids EOS");

        sess.advance(ID_THINK_OPEN);
        CHECK(sess.phase() == ConstrainedDecodeSession::Phase::IN_THINK, "entered IN_THINK");
        CHECK(!sess.needs_mask(), "IN_THINK needs NO mask (zero overhead!)");
        sess.advance(ID_PROSE);
        CHECK(sess.phase() == ConstrainedDecodeSession::Phase::IN_THINK, "stays IN_THINK on prose");

        sess.advance(ID_THINK_END);
        CHECK(sess.phase() == ConstrainedDecodeSession::Phase::JSON_BODY, "exited to JSON_BODY");
        CHECK(sess.needs_mask(), "JSON_BODY needs mask");
        sess.fill_allowed_mask(mask.data(), trie->mask_words());
        CHECK(!bit_set(mask, ID_THINK_OPEN), "JSON_BODY forbids [THINK]");
        CHECK(!bit_set(mask, ID_PROSE), "JSON_BODY forbids prose");
        CHECK(bit_set(mask, ID_LBRACE), "JSON_BODY allows '{'");

        /* Feed valid JSON byte-by-byte through single-byte tokens (offset 4) */
        const std::string valid_json = "\n{\"name\":\"Alice\",\"age\":30}";
        for (unsigned char ch : valid_json) {
            int32_t tid = 4 + (int32_t)ch;
            sess.fill_allowed_mask(mask.data(), trie->mask_words());
            CHECK(bit_set(mask, tid), "each byte of valid JSON must be allowed");
            sess.advance(tid);
        }
        CHECK(sess.phase() == ConstrainedDecodeSession::Phase::EXPECT_EOS, "completed JSON -> EXPECT_EOS");
        sess.fill_allowed_mask(mask.data(), trie->mask_words());
        uint32_t pop = 0u;
        for (uint32_t w : mask) pop += (uint32_t)__builtin_popcount(w);
        CHECK(pop == 1u && bit_set(mask, ID_EOS), "EXPECT_EOS allows ONLY EOS");
        sess.advance(ID_EOS);
        CHECK(sess.phase() == ConstrainedDecodeSession::Phase::DONE, "EOS -> DONE");
    }

    /* Path B: M5 mode (!prefilled), model skips thinking and emits '{' directly at step 0 */
    {
        ConstrainedDecodeSession sess(g, trie, {ID_EOS}, ID_THINK_OPEN, ID_THINK_END, false, false);
        sess.advance(ID_LBRACE);
        CHECK(sess.phase() == ConstrainedDecodeSession::Phase::JSON_BODY, "direct '{' locks into JSON_BODY");
        std::vector<uint32_t> mask(trie->mask_words(), 0u);
        sess.fill_allowed_mask(mask.data(), trie->mask_words());
        CHECK(!bit_set(mask, ID_THINK_OPEN), "[THINK] forbidden after locking into JSON_BODY");
    }

    /* Path C: Qwen4 mode (thinking_prefilled_open == true) */
    {
        ConstrainedDecodeSession sess(g, trie, {ID_EOS}, ID_THINK_OPEN, ID_THINK_END,
                                      /*thinking_prefilled_open=*/true, /*thinking_disabled=*/false);
        CHECK(sess.phase() == ConstrainedDecodeSession::Phase::IN_THINK, "Qwen4 prefilled starts IN_THINK");
        CHECK(!sess.needs_mask(), "Qwen4 prefilled IN_THINK skips mask");
        sess.advance(ID_THINK_END);
        CHECK(sess.phase() == ConstrainedDecodeSession::Phase::JSON_BODY, "Qwen4 </think> enters JSON_BODY");
    }

    /* Path D: thinking_disabled == true */
    {
        ConstrainedDecodeSession sess(g, trie, {ID_EOS}, ID_THINK_OPEN, ID_THINK_END, false, true);
        CHECK(sess.phase() == ConstrainedDecodeSession::Phase::JSON_BODY, "thinking_disabled starts JSON_BODY");
        std::vector<uint32_t> mask(trie->mask_words(), 0u);
        sess.fill_allowed_mask(mask.data(), trie->mask_words());
        CHECK(!bit_set(mask, ID_THINK_OPEN), "thinking_disabled forbids [THINK]");
    }

    std::printf("[PASS] test_vocab_trie_exact_equivalence_and_sessions\n");
}

/* ============================================================================
 * 5. Optional Real 262K M5 Tekken Vocab Exact Equivalence & Latency Benchmark
 *    (Activated via env SPARKLES_TEST_M5_TOK_DIR — zero hardcoded local paths!)
 * ============================================================================ */

static void test_optional_real_m5_vocab() {
    const char* dir = std::getenv("SPARKLES_TEST_M5_TOK_DIR");
    if (!dir || dir[0] == '\0') {
        std::printf("[SKIP] test_optional_real_m5_vocab (set SPARKLES_TEST_M5_TOK_DIR to benchmark 262K Tekken)\n");
        return;
    }

    M5Tokenizer tok;
    CHECK(tok.load(dir), "load M5Tokenizer from SPARKLES_TEST_M5_TOK_DIR");
    CHECK(tok.has_model_settings_json_schema(), "real tekken.json exposes model_settings_builder.json_schema");

    auto t0 = std::chrono::steady_clock::now();
    auto trie = VocabTrieIndex::get_or_build(tok);
    auto t1 = std::chrono::steady_clock::now();
    double build_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    CHECK(trie != nullptr && trie->vocab_size() == tok.vocab_size(), "build 262K VocabTrieIndex");
    std::printf("  [INFO] 262K VocabTrieIndex built in %.1f ms (nodes=%u, indexed_tokens=%u)\n",
                build_ms, trie->num_nodes(), trie->num_indexed_tokens());

    auto g = must_compile(R"({
        "type": "object",
        "properties": {
            "title": {"type": "string"},
            "score": {"type": "integer"},
            "status": {"enum": ["pending", "complete", "failed"]},
            "created": {"type": "string", "format": "date"},
            "tags": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 5}
        },
        "required": ["title", "score", "status"],
        "additionalProperties": false
    })");
    CHECK(g != nullptr, "compile 262K benchmark schema");

    const std::vector<std::pair<const char*, std::string>> states = {
        {"start", ""},
        {"after_open", "{"},
        {"after_colon_str", "{\"title\": "},
        {"in_plain_str", "{\"title\": \"Hello "},
        {"after_str", "{\"title\": \"Hello\""},
        {"before_int", "{\"title\": \"Hello\", \"score\": "},
        {"mid_int", "{\"title\": \"Hello\", \"score\": 9"},
        {"before_enum", "{\"title\": \"Hello\", \"score\": 95, \"status\": "},
        {"mid_date", "{\"title\": \"Hello\", \"score\": 95, \"status\": \"complete\", \"created\": \"2026-"},
        {"in_arr", "{\"title\": \"Hello\", \"score\": 95, \"status\": \"complete\", \"tags\": [\"a\", \""},
    };

    std::vector<uint32_t> mask(trie->mask_words(), 0u);
    double total_ms = 0.0;
    for (const auto& sp : states) {
        auto st = g->initial_state();
        CHECK(g->advance_bytes(st, sp.second), sp.first);

        /* Exact bit-for-bit parity against 262K brute-force! */
        assert_trie_matches_bruteforce(*trie, *g, st, sp.first);

        /* Warm + timed 10x median/mean */
        trie->compute_mask(*g, st, mask.data(), trie->mask_words());
        auto s0 = std::chrono::steady_clock::now();
        constexpr int ITERS = 10;
        for (int i = 0; i < ITERS; ++i) {
            trie->compute_mask(*g, st, mask.data(), trie->mask_words());
        }
        auto s1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(s1 - s0).count() / ITERS;
        total_ms += ms;
        uint32_t allowed = 0u;
        for (uint32_t w : mask) allowed += (uint32_t)__builtin_popcount(w);
        std::printf("  [BENCH 262K] %-16s: %.3f ms/step (allowed=%u / %u)\n",
                    sp.first, ms, allowed, trie->vocab_size());
    }
    std::printf("  [BENCH 262K] mean across %zu states: %.3f ms/step\n",
                states.size(), total_ms / (double)states.size());
    std::printf("[PASS] test_optional_real_m5_vocab\n");
}

int main() {
    std::printf("=== Sparkles JSON Schema Grammar Engine Unit Tests ===\n");
    test_primitives_and_numbers();
    test_strings_utf8_length_format_pattern();
    test_objects_arrays_combinators_refs();
    test_invalid_schema_rejection();
    test_vocab_trie_exact_equivalence_and_sessions();
    test_optional_real_m5_vocab();
    if (g_failures > 0) {
        std::fprintf(stderr, "=== FAILED (%d failures) ===\n", g_failures);
        return 1;
    }
    std::printf("=== ALL JSON SCHEMA GRAMMAR TESTS PASSED ===\n");
    return 0;
}
