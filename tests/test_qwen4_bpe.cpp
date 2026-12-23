/*
 * CPU-only host unit test suite for Qwen4 Tiktoken BPE Tokenizer, XML Tool-Call
 * Streaming Decoder (StreamTextDecoder), and Prefix-Cache Visible-Key Builder.
 *
 * Strictly zero CUDA / GPU dependencies: compiles with pure g++ (-Isrc -Isrc/core -Isrc/models/qwen4).
 */

#include "qwen4_bpe.h"
#include "sparkles_json.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <string_view>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace {

#define CHECK(cond, msg)                                                                  \
    do {                                                                                  \
        if (!(cond)) {                                                                    \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));        \
            return 1;                                                                     \
        }                                                                                 \
    } while (0)

bool write_text(const std::string& path, const std::string& body) {
    std::ofstream f(path, std::ios::binary);
    if (!f) return false;
    f.write(body.data(), (std::streamsize)body.size());
    return (bool)f;
}

std::string b64_encode(const std::string& in) {
    static const char* kTab = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((in.size() + 2u) / 3u) * 4u);
    size_t i = 0u;
    while (i < in.size()) {
        uint32_t v = ((uint32_t)(uint8_t)in[i++]) << 16;
        const bool has1 = (i < in.size());
        if (has1) v |= ((uint32_t)(uint8_t)in[i++]) << 8;
        const bool has2 = (i < in.size());
        if (has2) v |= ((uint32_t)(uint8_t)in[i++]);
        out.push_back(kTab[(v >> 18) & 63u]);
        out.push_back(kTab[(v >> 12) & 63u]);
        out.push_back(has1 ? kTab[(v >> 6) & 63u] : '=');
        out.push_back(has2 ? kTab[v & 63u] : '=');
    }
    return out;
}

/* Build a minimal self-contained synthetic Qwen4 tokenizer directory:
 * - Ranks 0..255: all 256 single-byte tokens (enables 1-byte-at-a-time streaming tests!)
 * - Ranks 256..: optional multi-byte BPE vocabulary entries for multi-token chunking tests
 * - Reserved special slots: <|endoftext|>, <|im_start|>, <|im_end|>, <think>, </think>,
 *   <tool_call>, </tool_call>, <|vision_start|>, <|vision_end|>, <|image_pad|>. */
bool build_synthetic_qwen4_tokenizer(const std::string& dir,
                                     const std::vector<std::string>& extra_pieces,
                                     sparkles::Qwen4Tokenizer& tok) {
    ::mkdir(dir.c_str(), 0755);

    std::string model_txt;
    int32_t rank = 0;
    for (int b = 0; b < 256; ++b) {
        std::string s(1u, (char)b);
        model_txt += b64_encode(s) + " " + std::to_string(rank++) + "\n";
    }
    for (const auto& p : extra_pieces) {
        model_txt += b64_encode(p) + " " + std::to_string(rank++) + "\n";
    }
    if (!write_text(dir + "/tiktoken.model", model_txt)) return false;

    const int32_t sp_base = rank;
    const std::vector<std::pair<int32_t, std::string>> specials = {
        {sp_base + 0,  "<|endoftext|>"},
        {sp_base + 1,  "<|im_start|>"},
        {sp_base + 2,  "<|im_end|>"},
        {sp_base + 9,  "<|vision_start|>"},
        {sp_base + 10, "<|vision_end|>"},
        {sp_base + 12, "<|image_pad|>"},
        {sp_base + 14, "<tool_call>"},
        {sp_base + 15, "</tool_call>"},
        {sp_base + 24, "<think>"},
        {sp_base + 25, "</think>"},
    };
    std::string cfg = "{\"added_tokens_decoder\":{\n";
    for (size_t i = 0u; i < specials.size(); ++i) {
        if (i > 0u) cfg += ",\n";
        cfg += "  \"" + std::to_string(specials[i].first) + "\":{\"content\":\"" + specials[i].second + "\"}";
    }
    cfg += "\n}}\n";
    if (!write_text(dir + "/tokenizer_config.json", cfg)) return false;

    return tok.load(dir);
}

/* Encode arbitrary text as strictly 1-byte tokens, EXCEPT optional explicit special tokens
 * spliced in by the caller. */
void append_byte_tokens(std::vector<int32_t>& out, std::string_view text) {
    for (unsigned char c : text) {
        out.push_back((int32_t)c);
    }
}

struct RunOut {
    std::string reasoning;
    std::string content;
    std::unordered_map<uint32_t, std::string> streamed_names;
    std::unordered_map<uint32_t, std::string> streamed_args;
    std::unordered_map<uint32_t, uint32_t>    delta_chunks;
    std::vector<sparkles::CompletedToolCall>  calls;
    bool        has_error = false;
    std::string error;
};

RunOut run_stream(const sparkles::Qwen4Tokenizer& tok,
                  const std::vector<int32_t>& toks,
                  bool start_in_think,
                  const sparkles::ToolParamSchemaMap& schemas,
                  uint64_t seed = 42ull,
                  bool stop_at_im_end = true) {
    sparkles::StreamTextDecoder dec(&tok, start_in_think, {}, /*skip_special=*/true,
                                    /*split_think=*/true, /*parse_tool_calls=*/true,
                                    schemas, seed);
    RunOut out{};
    for (int32_t tid : toks) {
        if (stop_at_im_end && tid == tok.im_end_id()) break;
        auto d = dec.push_token(tid);
        out.reasoning += d.reasoning;
        out.content   += d.content;
        for (const auto& tcd : d.tool_call_deltas) {
            if (tcd.is_open) out.streamed_names[tcd.index] = tcd.name;
            if (!tcd.arguments_delta.empty()) {
                out.streamed_args[tcd.index] += tcd.arguments_delta;
                out.delta_chunks[tcd.index]++;
            }
        }
        if (dec.has_tool_error()) break;
    }
    if (!dec.has_tool_error()) {
        auto tail = dec.finish();
        out.reasoning += tail.reasoning;
        out.content   += tail.content;
        for (const auto& tcd : tail.tool_call_deltas) {
            if (tcd.is_open) out.streamed_names[tcd.index] = tcd.name;
            if (!tcd.arguments_delta.empty()) {
                out.streamed_args[tcd.index] += tcd.arguments_delta;
                out.delta_chunks[tcd.index]++;
            }
        }
    }
    out.calls     = dec.completed_tool_calls();
    out.has_error = dec.has_tool_error();
    out.error     = dec.tool_error();
    return out;
}

/* Test 1: Literal control tokens (<think>, </think>, <tool_call>, </tool_call>, <|im_start|>)
 * AND literal \n</parameter> inside write_file payloads — both 1-byte streaming and multi-token
 * BPE chunking, plus typed/untyped parameter path and multi-tool turn. */
int test_qwen4_literal_control_tags_and_param_close_lookahead(const std::string& tmp_dir) {
    sparkles::Qwen4Tokenizer tok;
    const std::vector<std::string> multi_pieces = {
        "function", "parameter", "write_file", "content", "path", "ping",
        "</parameter>", "</function>", "\n</parameter>\n", "\r\n</parameter>\r\n",
        "next line of code", "reasoning", "parser", "test_case"
    };
    CHECK(build_synthetic_qwen4_tokenizer(tmp_dir + "/q4_tok_1", multi_pieces, tok),
          "build synthetic Qwen4 tokenizer");

    const std::string expected_content =
        "// parser test fixture\n"
        "const char* a = \"<think>internal thought</think>\";\n"
        "const char* b = \"<tool_call>\\n</tool_call>\";\n"
        "const char* c = \"<|im_start|>assistant\";\n"
        "line before fake close\n"
        "</parameter>\n"
        "next line of code\r\n"
        "</parameter>\r\n"
        "crlf line after fake close\n"
        "</parameter>\n"
        "</parameter>\n"
        "final line after double fake close";

    /* Full generation with REAL special token IDs emitted INSIDE <parameter=content>! */
    const std::string full_gen_str =
        "Thinking through write_file."
        "</think>"
        "<tool_call>\n"
        "<function=write_file>\n"
        "<parameter=path>\n"
        "tests/parser_fixture.cpp\n"
        "</parameter>\n"
        "<parameter=content>\n" +
        expected_content +
        "\n</parameter>\n"
        "</function>\n"
        "</tool_call>"
        "<tool_call>\n"
        "<function=ping>\n"
        "</function>\n"
        "</tool_call>"
        "<|im_end|>";

    /* Sequence A: multi-token BPE encoding (with allow_special=true so <think>, </think>,
     * <tool_call>, </tool_call>, <|im_start|> are emitted as actual special token IDs!). */
    const std::vector<int32_t> multi_toks = tok.encode(full_gen_str, /*allow_special=*/true);

    /* Verify the test actually exercises special token IDs inside the parameter payload! */
    int cnt_think_open = 0, cnt_think_close = 0, cnt_tc_open = 0, cnt_tc_close = 0, cnt_im_start = 0;
    for (int32_t tid : multi_toks) {
        if (tid == tok.think_open_id())      ++cnt_think_open;
        if (tid == tok.think_close_id())     ++cnt_think_close;
        if (tid == tok.tool_call_open_id())  ++cnt_tc_open;
        if (tid == tok.tool_call_close_id()) ++cnt_tc_close;
        if (tid == tok.im_start_id())        ++cnt_im_start;
    }
    CHECK(cnt_think_open == 1 && cnt_think_close == 2 &&
          cnt_tc_open == 3 && cnt_tc_close == 3 && cnt_im_start == 1,
          "expected real special token IDs embedded inside write_file payload");

    /* Sequence B: 1-byte-at-a-time streaming for all non-special bytes + exact same special token IDs! */
    std::vector<int32_t> byte_toks;
    for (int32_t tid : multi_toks) {
        if (tok.is_special_token(tid)) {
            byte_toks.push_back(tid);
        } else {
            append_byte_tokens(byte_toks, tok.decode_token_bytes(tid));
        }
    }

    sparkles::ToolParamSchemaMap schemas;
    schemas["write_file"]["path"]    = "string";
    schemas["write_file"]["content"] = "string";

    const sparkles::ToolParamSchemaMap empty_schemas; /* Exercises TC_BUFFER_TYPED_VAL path */

    for (int mode = 0; mode < 3; ++mode) {
        const auto& seq = (mode == 0) ? multi_toks : byte_toks;
        const auto& sch = (mode == 2) ? empty_schemas : schemas;
        const RunOut r = run_stream(tok, seq, /*start_in_think=*/true, sch, 100ull + (uint64_t)mode);
        CHECK(!r.has_error, ("unexpected tool_error: " + r.error).c_str());
        CHECK(r.reasoning == "Thinking through write_file.", "reasoning mismatch");
        CHECK(r.content.empty(), "expected empty plain content");
        CHECK(r.calls.size() == 2u, "expected exactly 2 completed tool calls");
        CHECK(r.calls[0].name == "write_file" && r.calls[1].name == "ping", "tool names mismatch");
        if (mode < 2) {
            CHECK(r.delta_chunks.at(0u) >= 4u, "expected incremental streaming JSON deltas for write_file");
        }

        sparkles::JsonValue j0, j1;
        std::string jerr;
        CHECK(sparkles::JsonParser::parse(r.calls[0].arguments_json, j0, &jerr) && j0.is_object(),
              "write_file completed arguments_json must be valid JSON object");
        CHECK(sparkles::JsonParser::parse(r.streamed_args.at(0u), j0, &jerr) && j0.is_object(),
              "write_file streamed arguments must be valid JSON object");
        CHECK(j0.str_or("path") == "tests/parser_fixture.cpp", "path param mismatch");
        CHECK(j0.str_or("content") == expected_content, "write_file content payload mismatch");

        CHECK(sparkles::JsonParser::parse(r.calls[1].arguments_json, j1, &jerr) &&
              j1.is_object() && j1.obj.empty(),
              "ping zero-arg call mismatch");
    }

    /* Prefix-cache visible-key parity on the exact same turn (both multi-token & 1-byte token streams)! */
    std::vector<sparkles::ChatMessage> t1_msgs;
    {
        sparkles::ChatMessage u{};
        u.role = "user";
        u.content = "Write parser_fixture.cpp and ping.";
        t1_msgs.push_back(u);
    }
    sparkles::ChatTemplateOptions copts{};
    copts.tools_json.push_back(R"({"type":"function","function":{"name":"write_file"}})");
    const sparkles::RenderedChat r1 = tok.apply_chat_template(t1_msgs, copts);

    const std::string vk_multi = tok.build_completed_turn_visible_key(
        r1.visible_prefix_before_gen, multi_toks, r1.thinking_prefilled_open);
    const std::string vk_byte  = tok.build_completed_turn_visible_key(
        r1.visible_prefix_before_gen, byte_toks, r1.thinking_prefilled_open);
    CHECK(!vk_multi.empty(), "build_completed_turn_visible_key returned empty on hardened write_file turn");
    CHECK(vk_multi == vk_byte, "visible key must be identical between multi-token and 1-byte token streams");

    const RunOut r_ref = run_stream(tok, multi_toks, /*start_in_think=*/true, schemas, 777ull);
    std::vector<sparkles::ChatMessage> t2_msgs = t1_msgs;
    {
        sparkles::ChatMessage am{};
        am.role = "assistant";
        for (const auto& cc : r_ref.calls) {
            sparkles::ChatToolCall tc{};
            tc.id               = cc.id;
            tc.name             = cc.name;
            tc.raw_xml_override = cc.raw_xml_body;
            am.tool_calls.push_back(std::move(tc));
        }
        t2_msgs.push_back(std::move(am));
        sparkles::ChatMessage tm{};
        tm.role         = "tool";
        tm.tool_call_id = r_ref.calls[0].id;
        tm.content      = "ok";
        t2_msgs.push_back(std::move(tm));
    }
    const sparkles::RenderedChat r2 = tok.apply_chat_template(t2_msgs, copts);
    CHECK(r2.visible_bytes.size() >= vk_multi.size() &&
          r2.visible_bytes.compare(0u, vk_multi.size(), vk_multi) == 0,
          "Turn 2 visible_bytes must start with Turn 1 build_completed_turn_visible_key byte-for-byte");

    std::printf("[PASS] Qwen4 literal control tags + \\n</parameter> lookahead (bulk, 1-byte, typed, visible-key parity)\n");
    return 0;
}

/* Test 2: Streaming lookahead boundary edge cases (empty param, value literally equal to
 * "</parameter>", >48B whitespace bounded lookahead, UTF-8 multi-byte chars across holdback,
 * and malformed \n</parameter>\n</tool_call> missing </function>). */
int test_qwen4_param_close_boundary_edge_cases(const std::string& tmp_dir) {
    sparkles::Qwen4Tokenizer tok;
    CHECK(build_synthetic_qwen4_tokenizer(tmp_dir + "/q4_tok_2", {}, tok),
          "build byte-only Qwen4 tokenizer");

    sparkles::ToolParamSchemaMap schemas;
    schemas["write_file"]["a"] = "string";
    schemas["write_file"]["b"] = "string";

    /* 2a. Empty parameter <parameter=a>\n</parameter> streamed 1 byte at a time */
    {
        const std::string s =
            "<tool_call>\n<function=write_file>\n"
            "<parameter=a>\n</parameter>\n"
            "<parameter=b>\nhello 世界 🚀\n</parameter>\n"
            "</function>\n</tool_call>";
        const auto toks = tok.encode(s, true);
        const RunOut r = run_stream(tok, toks, false, schemas, 201ull);
        CHECK(!r.has_error && r.calls.size() == 1u, "empty param + UTF-8 param failed");
        sparkles::JsonValue jv;
        CHECK(sparkles::JsonParser::parse(r.calls[0].arguments_json, jv) && jv.is_object(),
              "empty param JSON parse failed");
        CHECK(jv.str_or("a") == "" && jv.str_or("b") == "hello 世界 🚀",
              "empty param or UTF-8 value mismatch");
    }

    /* 2b. Parameter whose ENTIRE value is literally "</parameter>" streamed 1 byte at a time */
    {
        const std::string s =
            "<tool_call>\n<function=write_file>\n"
            "<parameter=a>\n</parameter>\n</parameter>\n"
            "</function>\n</tool_call>";
        const auto toks = tok.encode(s, true);
        const RunOut r = run_stream(tok, toks, false, schemas, 202ull);
        CHECK(!r.has_error && r.calls.size() == 1u, "value == '</parameter>' failed");
        sparkles::JsonValue jv;
        CHECK(sparkles::JsonParser::parse(r.calls[0].arguments_json, jv) && jv.is_object(),
              "value == '</parameter>' JSON parse failed");
        CHECK(jv.str_or("a") == "</parameter>", "expected literal '</parameter>' value");
    }

    /* 2c. Bounded whitespace lookahead (>48 spaces after literal \n</parameter>) flushes
     * without stalling and still closes cleanly on the real \n</parameter>\n</function>. */
    {
        const std::string big_ws(60u, ' ');
        const std::string payload = "prefix\n</parameter>" + big_ws + "tail";
        const std::string s =
            "<tool_call>\n<function=write_file>\n"
            "<parameter=a>\n" + payload + "\n</parameter>\n"
            "</function>\n</tool_call>";
        const auto toks = tok.encode(s, true);
        const RunOut r = run_stream(tok, toks, false, schemas, 203ull);
        CHECK(!r.has_error && r.calls.size() == 1u, "bounded ws lookahead failed");
        sparkles::JsonValue jv;
        CHECK(sparkles::JsonParser::parse(r.calls[0].arguments_json, jv) && jv.is_object(),
              "bounded ws lookahead JSON parse failed");
        CHECK(jv.str_or("a") == payload, "bounded ws lookahead payload mismatch");
    }

    /* 2d. Malformed \n</parameter>\n</tool_call> (missing </function>) MUST fail closed! */
    {
        const std::string s =
            "<tool_call>\n<function=write_file>\n"
            "<parameter=a>\nabc\n</parameter>\n</tool_call>";
        const auto toks = tok.encode(s, true);
        const RunOut r = run_stream(tok, toks, false, schemas, 204ull);
        CHECK(r.has_error && r.calls.empty(),
              "missing </function> between </parameter> and </tool_call> must error");
    }

    std::printf("[PASS] Qwen4 param-close lookahead boundary edge cases\n");
    return 0;
}

/* Test 3: Genuine malformed XML OUTSIDE parameter values & true EOS inside open parameters
 * still fail closed cleanly (both StreamTextDecoder and build_completed_turn_visible_key). */
int test_qwen4_malformed_outside_param_still_errors(const std::string& tmp_dir) {
    sparkles::Qwen4Tokenizer tok;
    CHECK(build_synthetic_qwen4_tokenizer(tmp_dir + "/q4_tok_3", {}, tok),
          "build Qwen4 tokenizer for negative tests");

    sparkles::ToolParamSchemaMap schemas;
    schemas["write_file"]["path"]    = "string";
    schemas["write_file"]["content"] = "string";

    const std::vector<std::pair<const char*, std::string>> must_error_cases = {
        {"<think> in TC_WAIT_PARAM",
         "<tool_call>\n<function=ping>\n<think>bad</think>\n</function>\n</tool_call>"},
        {"</think> in TC_WAIT_FUNC",
         "<tool_call>\n</think><function=ping>\n</function>\n</tool_call>"},
        {"nested <tool_call> in TC_WAIT_PARAM",
         "<tool_call>\n<function=ping>\n<tool_call>\n<function=ping>\n</function>\n</tool_call>"},
        {"stray </tool_call> outside tool call",
         "hello</tool_call>"},
        {"trailing text after </function>",
         "<tool_call>\n<function=ping>\n</function>\nextra\n</tool_call>"},
        {"malformed <function=...>junk header",
         "<tool_call>\n<function=ping>junk\n</function>\n</tool_call>"},
        {"special token in TC_WAIT_CLOSE",
         "<tool_call>\n<function=ping>\n</function><|im_start|></tool_call>"},
        {"unclosed parameter hitting finish()",
         "<tool_call>\n<function=write_file>\n<parameter=path>\nabc\n</tool_call>"},
        {"missing newline before </parameter> hitting finish()",
         "<tool_call>\n<function=write_file>\n<parameter=content>\n0123456789abcdefghij</parameter>\n</function>\n</tool_call>"},
        {"true EOS (<|im_end|>) inside open parameter value",
         "<tool_call>\n<function=write_file>\n<parameter=content>\nunterminated<|im_end|>"},
        {"true EOS (<|endoftext|>) inside open parameter value",
         "<tool_call>\n<function=write_file>\n<parameter=content>\nunterminated<|endoftext|>"},
    };

    sparkles::ChatMessage u{};
    u.role = "user";
    u.content = "Check";
    const auto r1 = tok.apply_chat_template({u}, sparkles::ChatTemplateOptions{});

    for (size_t i = 0u; i < must_error_cases.size(); ++i) {
        const char* label = must_error_cases[i].first;
        const auto toks = tok.encode(must_error_cases[i].second, true);
        const RunOut r = run_stream(tok, toks, /*start_in_think=*/false, schemas,
                                    300ull + (uint64_t)i, /*stop_at_im_end=*/false);
        CHECK(r.has_error && r.calls.empty(),
              (std::string("StreamTextDecoder must fail closed on: ") + label).c_str());

        const std::string vk = tok.build_completed_turn_visible_key(
            r1.visible_prefix_before_gen, toks, /*thinking_prefilled_open=*/false);
        CHECK(vk.empty(),
              (std::string("build_completed_turn_visible_key must return empty on: ") + label).c_str());
    }

    std::printf("[PASS] Qwen4 malformed XML & EOS fail-closed invariants (%zu cases)\n",
                must_error_cases.size());
    return 0;
}

/* Test 4: Parallel BPE (Path A newline-split + Path B single-line) 100% bit-exact parity,
 * edge-case pre-tokenizer boundaries, max_tokens truncation parity, env toggle, TLS cache
 * isolation, and 16-thread concurrent encode_bounded stress test. */
int test_qwen4_parallel_bpe_parity_and_stress(const std::string& tmp_dir) {
    const std::vector<std::string> merges = {
        "th", "he", "the", " the", "in", "ng", "ing", "er", "re", "on", "at", "en",
        "es", "or", "te", "ti", "al", "an", "de", "co", "ro", "st", "li", "ri",
        " function", " return", " const", " uint32", " value", " cache", " token",
        "'s", "'t", "'re", "'ve", "'m", "'ll", "'d", "'S", "'T", "'LL",
        "    ", "\t\t", "\r\n", "\n\n", "\n\n\n", "...", "///", "---", "!!!",
        "café", "日本", "語", "テスト", "🚀", "🔥", "⚡",
        "{\"id\":", ",\"text\":\"", "\",\"flag\":true}"
    };

    sparkles::Qwen4Tokenizer tok;
    CHECK(build_synthetic_qwen4_tokenizer(tmp_dir + "/q4_par_tok_1", merges, tok),
          "build synthetic Qwen4 parallel tokenizer");

    /* Adversarial multi-line block covering every Qwen4 pre-tokenizer branch & boundary:
     * contractions at line start ('s/'t/'re/'ve/'m/'ll/'d, uppercase), CRLF, \n\n\n,
     * blank whitespace lines (\n    \n), space/tab indentation (including >64 spaces),
     * leading punct/digits/CJK/emoji/combining marks/Unicode whitespace/invalid UTF-8. */
    const std::string deep_indent(72u, ' ');
    const std::string adv_block =
        "The quick brown fox jumps over 1234567890 lazy dogs! don't can't we're I've they'll\n"
        "'s leading contraction lower\n"
        "'t leading contraction t\r\n"
        "'re leading contraction re\n"
        "'ve leading contraction ve\n"
        "'m leading contraction m\n"
        "'ll leading contraction ll\n"
        "'d leading contraction d\n"
        "'S 'T 'RE 'VE 'M 'LL 'D uppercase contractions\n"
        "...leading punctuation line\n"
        "///triple slash comment\r\n"
        "---dashed separator\n"
        "!!!bangs\n"
        ";semicolon;\n\n\n"
        "    \n"
        "    indented four spaces with const uint32_t value = cache_token(42);\n"
        "\t\tindented two tabs with return function;\n" +
        deep_indent + "deeply indented >64 spaces line\n"
        "0123456789 leading digits line\n"
        "日本語テスト漢字カタカナひらがな leading CJK line\n"
        "🚀🔥⚡👨‍👩‍👧‍👦 leading emoji line\n"
        "\xCC\x81" "combining acute accent at line start\n"
        "\xC2\xA0" "NBSP after newline\n"
        "\xE3\x80\x80" "ideographic space after newline\n"
        "  \xC2\xA0\n"
        "trailing spaces before newline   \n"
        "InvalidUTF8:\x80\xFE\xFF\xC0\xAF end.\r\n"
        "\x80invalid_byte_at_line_start\n";

    /* 32 KiB+ and 256 KiB+ multi-line corpora */
    std::string multi_32k;
    multi_32k.reserve(40u * 1024u);
    while (multi_32k.size() < 36u * 1024u) {
        multi_32k += adv_block;
    }

    std::string multi_256k;
    multi_256k.reserve(270u * 1024u);
    while (multi_256k.size() < 262144u) {
        multi_256k += adv_block;
    }

    /* Multi-line corpus with special tokens interspersed across large (>12 KiB) ordinary spans */
    std::string multi_special;
    multi_special.reserve(96u * 1024u);
    for (int i = 0; i < 6; ++i) {
        multi_special += "<|im_start|>user\n";
        for (int j = 0; j < 18; ++j) multi_special += adv_block;
        multi_special += "<|im_end|>\n<|im_start|>assistant\n<think>\n";
        for (int j = 0; j < 4; ++j) multi_special += adv_block;
        multi_special += "</think><tool_call>\n<function=ping>\n</function>\n</tool_call><|im_end|>\n";
    }

    /* Single-line minified JSON (> 48 KiB, ZERO newlines -> forces Path B) */
    std::string single_json;
    single_json.reserve(64u * 1024u);
    single_json.push_back('[');
    for (int i = 0; i < 420; ++i) {
        if (i > 0) single_json.push_back(',');
        single_json += "{\"id\":" + std::to_string(i * 12345 + 67) +
                       ",\"text\":\"the quick café 日本語 🚀 don't can't we're function return const value "
                       "1234567890 ... /// ---\",\"flag\":true}";
    }
    single_json.push_back(']');
    CHECK(single_json.size() > 48u * 1024u && single_json.find('\n') == std::string::npos,
          "single_json must be >48 KiB with zero newlines");

    /* Single-line minified JSON with interspersed special tokens */
    std::string single_json_special =
        "<|im_start|>user" + single_json + "<tool_call>" + single_json.substr(0, 16384u) + "</tool_call><|im_end|>";

    /* Pure non-ASCII CJK/emoji single-line corpus (> 36 KiB, zero newlines, zero digits,
     * zero ASCII letters -> guaranteed to bypass Path A and exercise Path B directly!) */
    std::string pure_cjk_pathb;
    pure_cjk_pathb.reserve(40u * 1024u);
    const std::string cjk_unit = "日本語テスト漢字カタカナひらがな🚀🔥⚡中文自然语言处理模型加速";
    while (pure_cjk_pathb.size() < 36u * 1024u) {
        pure_cjk_pathb += cjk_unit;
    }

    /* Single-line adversarial ASCII contractions, digits, combining marks, and UTF-8 */
    std::string single_adv_inline;
    single_adv_inline.reserve(40u * 1024u);
    const std::string inline_unit =
        "don't can't we're I've they'll don'r a9's 0123456789 foo   bar cafe\xCC\x81 's't're've'm'll'd ";
    while (single_adv_inline.size() < 36u * 1024u) {
        single_adv_inline += inline_unit;
    }

    /* Pure indented multi-line code (every single line begins with 4 spaces -> exercises lookahead Path A) */
    std::string all_indented;
    all_indented.reserve(40u * 1024u);
    for (int i = 0; i < 600; ++i) {
        all_indented += "    const uint32_t value_" + std::to_string(i) +
                        " = compute_cache_token(idx + " + std::to_string(i) + "); // café 日本語\n";
    }

    auto verify_exact_all = [&](const sparkles::Qwen4Tokenizer& t, std::string_view s,
                                bool allow_sp, const char* label, bool full_caps = true) -> bool {
        const auto ref = t.encode_single_thread(s, allow_sp);
        const auto par_cold = t.encode(s, allow_sp);
        const auto par_warm = t.encode(s, allow_sp);
        if (ref != par_cold || ref != par_warm) {
            std::fprintf(stderr, "[FAIL] %s mismatch: ref=%zu cold=%zu warm=%zu\n",
                         label, ref.size(), par_cold.size(), par_warm.size());
            return false;
        }

        /* Verify exact max_tokens truncation parity across boundary cases */
        std::vector<size_t> caps;
        if (full_caps) {
            caps = {
                1u, 17u, 1023u, 1024u, 1111u,
                ref.size() / 2u,
                (ref.size() > 1u) ? (ref.size() - 1u) : 1u,
                ref.size(),
                ref.size() + 1u
            };
        } else {
            caps = {
                1111u,
                ref.size() / 2u,
                (ref.size() > 1u) ? (ref.size() - 1u) : 1u,
                ref.size()
            };
        }
        for (size_t cap : caps) {
            std::vector<int32_t> ref_out, par_out;
            const bool ref_ok = t.encode_bounded_single_thread(s, allow_sp, cap, ref_out);
            const bool par_ok = t.encode_bounded(s, allow_sp, cap, par_out);
            if (ref_ok != par_ok || ref_out != par_out) {
                std::fprintf(stderr, "[FAIL] %s max_tokens=%zu mismatch: ref_ok=%d(%zu) par_ok=%d(%zu)\n",
                             label, cap, (int)ref_ok, ref_out.size(), (int)par_ok, par_out.size());
                return false;
            }
            const bool expect_ok = (ref.size() <= cap);
            if (par_ok != expect_ok) {
                std::fprintf(stderr, "[FAIL] %s max_tokens=%zu unexpected ok=%d expect=%d\n",
                             label, cap, (int)par_ok, (int)expect_ok);
                return false;
            }
            const size_t expect_len = std::min(ref.size(), cap);
            if (par_out.size() != expect_len || !std::equal(par_out.begin(), par_out.end(), ref.begin())) {
                std::fprintf(stderr, "[FAIL] %s max_tokens=%zu prefix mismatch: got=%zu expect=%zu\n",
                             label, cap, par_out.size(), expect_len);
                return false;
            }
        }

        /* Also verify pre-populated `out` vector (e.g., multi-segment chat template) */
        if (full_caps && ref.size() > 1500u) {
            const std::vector<int32_t> prefix = {1, 2, 3, 4, 5};
            for (size_t cap : {prefix.size(), prefix.size() + 1200u, prefix.size() + ref.size() - 1u,
                               prefix.size() + ref.size()}) {
                std::vector<int32_t> ref_out = prefix;
                std::vector<int32_t> par_out = prefix;
                const bool ref_ok = t.encode_bounded_single_thread(s, allow_sp, cap, ref_out);
                const bool par_ok = t.encode_bounded(s, allow_sp, cap, par_out);
                if (ref_ok != par_ok || ref_out != par_out) {
                    std::fprintf(stderr, "[FAIL] %s pre-populated cap=%zu mismatch\n", label, cap);
                    return false;
                }
            }
        }
        return true;
    };

    CHECK(verify_exact_all(tok, multi_32k, false, "multi_32k ordinary"), "multi_32k ordinary failed");
    CHECK(verify_exact_all(tok, multi_256k, false, "multi_256k ordinary", /*full_caps=*/false), "multi_256k ordinary failed");
    CHECK(verify_exact_all(tok, multi_special, true, "multi_special allow_special=true"), "multi_special true failed");
    CHECK(verify_exact_all(tok, multi_special, false, "multi_special allow_special=false"), "multi_special false failed");
    CHECK(verify_exact_all(tok, single_json, false, "single_json inline Path A"), "single_json failed");
    CHECK(verify_exact_all(tok, single_json_special, true, "single_json_special"), "single_json_special failed");
    CHECK(verify_exact_all(tok, single_adv_inline, false, "single_adv_inline contractions/digits"), "single_adv_inline failed");
    CHECK(verify_exact_all(tok, pure_cjk_pathb, false, "pure_cjk Path B"), "pure_cjk Path B failed");
    CHECK(verify_exact_all(tok, all_indented, false, "all_indented Path A"), "all_indented failed");

    /* Boundary check right around special tokens with max_tokens */
    {
        const auto full = tok.encode_single_thread(multi_special, true);
        size_t sp_idx = 0u;
        for (size_t i = 0u; i < full.size(); ++i) {
            if (i > 1200u && tok.is_special_token(full[i])) {
                sp_idx = i;
                break;
            }
        }
        CHECK(sp_idx > 1200u, "expected special token after index 1200");
        for (size_t cap : {sp_idx - 1u, sp_idx, sp_idx + 1u, sp_idx + 2u}) {
            std::vector<int32_t> ref_out, par_out;
            const bool rok = tok.encode_bounded_single_thread(multi_special, true, cap, ref_out);
            const bool pok = tok.encode_bounded(multi_special, true, cap, par_out);
            CHECK(rok == pok && ref_out == par_out && par_out.size() == cap,
                  "max_tokens boundary around special token mismatch");
        }
    }

    /* Verify SPARKLES_QWEN4_PARALLEL_BPE=0 vs 1 toggle produces bit-exact output */
    {
        const char* prev_env = std::getenv("SPARKLES_QWEN4_PARALLEL_BPE");
        const std::string saved = prev_env ? std::string(prev_env) : std::string();
        const bool had_prev = (prev_env != nullptr);

        ::setenv("SPARKLES_QWEN4_PARALLEL_BPE", "0", 1);
        const auto env0_ml = tok.encode(multi_32k, false);
        const auto env0_sl = tok.encode(single_json, false);
        const auto env0_sp = tok.encode(multi_special, true);

        ::setenv("SPARKLES_QWEN4_PARALLEL_BPE", "1", 1);
        const auto env1_ml = tok.encode(multi_32k, false);
        const auto env1_sl = tok.encode(single_json, false);
        const auto env1_sp = tok.encode(multi_special, true);

        if (had_prev) ::setenv("SPARKLES_QWEN4_PARALLEL_BPE", saved.c_str(), 1);
        else          ::unsetenv("SPARKLES_QWEN4_PARALLEL_BPE");

        CHECK(env0_ml == env1_ml && env0_sl == env1_sl && env0_sp == env1_sp,
              "SPARKLES_QWEN4_PARALLEL_BPE=0 vs 1 parity mismatch");
    }

    /* Cache-isolation check: second tokenizer with reversed merge ranks must NEVER reuse tok's TLS cache! */
    {
        std::vector<std::string> rev_merges(merges.rbegin(), merges.rend());
        sparkles::Qwen4Tokenizer tok2;
        CHECK(build_synthetic_qwen4_tokenizer(tmp_dir + "/q4_par_tok_2", rev_merges, tok2),
              "build synthetic reversed Qwen4 tokenizer");
        CHECK(verify_exact_all(tok2, multi_32k, false, "tok2 cache isolation multi_32k"),
              "TLS cache isolation failed on multi_32k");
        CHECK(verify_exact_all(tok2, single_json, false, "tok2 cache isolation single_json"),
              "TLS cache isolation failed on single_json");
    }

    /* 16-thread concurrent encode_bounded stress test (exercises busy_ inline fallback + zero deadlocks/races) */
    {
        const auto ref_ml = tok.encode_single_thread(multi_32k, false);
        const auto ref_sl = tok.encode_single_thread(single_json, false);
        const auto ref_sp = tok.encode_single_thread(multi_special, true);
        const size_t cap_ml = ref_ml.size() / 2u;
        std::vector<int32_t> ref_cap_ml;
        const bool ref_cap_ok = tok.encode_bounded_single_thread(multi_32k, false, cap_ml, ref_cap_ml);
        CHECK(!ref_cap_ok && ref_cap_ml.size() == cap_ml, "ref_cap_ml setup failed");

        constexpr int kThreads = 16;
        std::vector<int> errs(kThreads, 0);
        std::vector<std::thread> threads;
        threads.reserve(kThreads);
        for (int ti = 0; ti < kThreads; ++ti) {
            threads.emplace_back([&, ti]() {
                for (int r = 0; r < 6; ++r) {
                    std::vector<int32_t> out_ml, out_sl, out_sp, out_cap;
                    if (!tok.encode_bounded(multi_32k, false, 0u, out_ml) || out_ml != ref_ml) {
                        errs[ti] = 1;
                        return;
                    }
                    if (!tok.encode_bounded(single_json, false, 0u, out_sl) || out_sl != ref_sl) {
                        errs[ti] = 2;
                        return;
                    }
                    if (!tok.encode_bounded(multi_special, true, 0u, out_sp) || out_sp != ref_sp) {
                        errs[ti] = 3;
                        return;
                    }
                    if (tok.encode_bounded(multi_32k, false, cap_ml, out_cap) != ref_cap_ok ||
                        out_cap != ref_cap_ml) {
                        errs[ti] = 4;
                        return;
                    }
                }
            });
        }
        for (auto& th : threads) th.join();
        for (int ti = 0; ti < kThreads; ++ti) {
            CHECK(errs[ti] == 0, "16-thread concurrent encode_bounded stress test failed");
        }
    }

    /* Optional real-vocab parity & benchmark when QWEN4_TOKENIZER_DIR is provided in env */
    const char* env_tok_dir = std::getenv("QWEN4_TOKENIZER_DIR");
    if (env_tok_dir && env_tok_dir[0] != '\0') {
        struct stat st{};
        const std::string dir(env_tok_dir);
        if (::stat((dir + "/tiktoken.model").c_str(), &st) == 0 && S_ISREG(st.st_mode)) {
            sparkles::Qwen4Tokenizer real_tok;
            CHECK(real_tok.load(dir), "load real Qwen4 tiktoken.model from QWEN4_TOKENIZER_DIR");
            CHECK(verify_exact_all(real_tok, multi_32k, false, "real Qwen4 multi_32k"),
                  "real Qwen4 multi_32k parity failed");
            CHECK(verify_exact_all(real_tok, multi_special, true, "real Qwen4 multi_special"),
                  "real Qwen4 multi_special parity failed");
            CHECK(verify_exact_all(real_tok, single_json, false, "real Qwen4 single_json"),
                  "real Qwen4 single_json parity failed");
            CHECK(verify_exact_all(real_tok, single_adv_inline, false, "real Qwen4 single_adv_inline"),
                  "real Qwen4 single_adv_inline parity failed");
            CHECK(verify_exact_all(real_tok, pure_cjk_pathb, false, "real Qwen4 pure_cjk Path B"),
                  "real Qwen4 pure_cjk Path B parity failed");
            CHECK(verify_exact_all(real_tok, all_indented, false, "real Qwen4 all_indented"),
                  "real Qwen4 all_indented parity failed");

            /* Benchmark 8K / 32K / 128K / 262K multi-line code + 128K minified JSON */
            const std::string code_unit =
                "namespace sparkles {\n"
                "static inline float compute_attention_score(const float* q, const float* k, int d) {\n"
                "    float acc = 0.0f; // don't overflow, we're accumulating FP32 dot product\n"
                "    for (int i = 0; i < d; ++i) acc += q[i] * k[i]; // café 日本語 🚀 1234567890\n"
                "    return acc * 0.0883883476f;\n"
                "}\n"
                "} /* namespace sparkles */\n\n";

            auto make_code_bytes = [&](size_t target_bytes) -> std::string {
                std::string s;
                s.reserve(target_bytes + code_unit.size() + 64u);
                size_t idx = 0u;
                while (s.size() < target_bytes) {
                    s += "// Block " + std::to_string(idx++) + "\n" + code_unit;
                }
                return s;
            };

            auto make_json_bytes = [&](size_t target_bytes) -> std::string {
                std::string s;
                s.reserve(target_bytes + 256u);
                s.push_back('[');
                size_t idx = 0u;
                while (s.size() < target_bytes) {
                    if (idx > 0u) s.push_back(',');
                    s += "{\"id\":" + std::to_string(idx * 1009u + 7u) +
                         ",\"name\":\"kernel_layer_" + std::to_string(idx) +
                         "\",\"desc\":\"The quick brown fox jumps over 1234567890 lazy dogs! café 日本語 🚀\","
                         "\"ok\":true}";
                    ++idx;
                }
                s.push_back(']');
                return s;
            };

            const std::vector<std::pair<const char*, std::string>> benches = {
                {"multiline_8K",    make_code_bytes(8192u)},
                {"multiline_32K",   make_code_bytes(32768u)},
                {"multiline_128K",  make_code_bytes(131072u)},
                {"multiline_262K",  make_code_bytes(262144u)},
                {"json_128K_pathB", make_json_bytes(131072u)},
            };

            const char* prev_env = std::getenv("SPARKLES_QWEN4_PARALLEL_BPE");
            const std::string saved = prev_env ? std::string(prev_env) : std::string();
            const bool had_prev = (prev_env != nullptr);

            for (const auto& b : benches) {
                const std::string& payload = b.second;
                const auto ref_ids = real_tok.encode_single_thread(payload, false);

                /* Measure SPARKLES_QWEN4_PARALLEL_BPE=0 (median of 5 runs after 1 warmup) */
                ::setenv("SPARKLES_QWEN4_PARALLEL_BPE", "0", 1);
                std::vector<int32_t> ids0 = real_tok.encode(payload, false);
                CHECK(ids0 == ref_ids, "real Qwen4 bench env=0 parity mismatch");
                std::vector<double> t0_ms;
                for (int r = 0; r < 5; ++r) {
                    const auto a = std::chrono::steady_clock::now();
                    ids0 = real_tok.encode(payload, false);
                    const auto c = std::chrono::steady_clock::now();
                    t0_ms.push_back(std::chrono::duration<double, std::milli>(c - a).count());
                }
                std::sort(t0_ms.begin(), t0_ms.end());
                const double med0 = t0_ms[t0_ms.size() / 2u];

                /* Measure SPARKLES_QWEN4_PARALLEL_BPE=1 (median of 5 runs after 1 warmup) */
                ::setenv("SPARKLES_QWEN4_PARALLEL_BPE", "1", 1);
                std::vector<int32_t> ids1 = real_tok.encode(payload, false);
                CHECK(ids1 == ref_ids, "real Qwen4 bench env=1 parity mismatch");
                std::vector<double> t1_ms;
                for (int r = 0; r < 5; ++r) {
                    const auto a = std::chrono::steady_clock::now();
                    ids1 = real_tok.encode(payload, false);
                    const auto c = std::chrono::steady_clock::now();
                    t1_ms.push_back(std::chrono::duration<double, std::milli>(c - a).count());
                }
                std::sort(t1_ms.begin(), t1_ms.end());
                const double med1 = t1_ms[t1_ms.size() / 2u];

                /* Also measure pure uncached single-thread reference */
                std::vector<double> tref_ms;
                for (int r = 0; r < 3; ++r) {
                    const auto a = std::chrono::steady_clock::now();
                    const auto ids_ref = real_tok.encode_single_thread(payload, false);
                    const auto c = std::chrono::steady_clock::now();
                    (void)ids_ref;
                    tref_ms.push_back(std::chrono::duration<double, std::milli>(c - a).count());
                }
                std::sort(tref_ms.begin(), tref_ms.end());
                const double med_ref = tref_ms[tref_ms.size() / 2u];

                const double mb = (double)payload.size() / (1024.0 * 1024.0);
                std::printf("[BENCH] %-15s bytes=%7zu toks=%6zu | uncached=%.2f ms | env=0: %.2f ms (%6.1f MB/s) | env=1: %.2f ms (%6.1f MB/s) | speedup(0->1)=%.2fx (uncached->1=%.2fx)\n",
                            b.first, payload.size(), ref_ids.size(),
                            med_ref,
                            med0, mb / (med0 / 1000.0),
                            med1, mb / (med1 / 1000.0),
                            med0 / std::max(med1, 1e-6),
                            med_ref / std::max(med1, 1e-6));
            }

            if (had_prev) ::setenv("SPARKLES_QWEN4_PARALLEL_BPE", saved.c_str(), 1);
            else          ::unsetenv("SPARKLES_QWEN4_PARALLEL_BPE");
        }
    }

    std::printf("[PASS] Qwen4 parallel BPE (Path A + Path B, max_tokens, TLS cache isolation, 16-thread stress)\n");
    return 0;
}

} /* anonymous namespace */

int main() {
    char tmpl[] = "/tmp/sparkles_qwen4_bpe_test_XXXXXX";
    char* tmp_c = ::mkdtemp(tmpl);
    CHECK(tmp_c != nullptr, "mkdtemp failed");
    const std::string tmp_dir(tmp_c);

    int rc = 0;
    if (rc == 0 && test_qwen4_literal_control_tags_and_param_close_lookahead(tmp_dir) != 0) rc = 1;
    if (rc == 0 && test_qwen4_param_close_boundary_edge_cases(tmp_dir) != 0)                rc = 1;
    if (rc == 0 && test_qwen4_malformed_outside_param_still_errors(tmp_dir) != 0)           rc = 1;
    if (rc == 0 && test_qwen4_parallel_bpe_parity_and_stress(tmp_dir) != 0)                 rc = 1;

    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
    if (rc != 0) return rc;

    std::printf("ALL QWEN4 BPE HOST TESTS PASSED.\n");
    return 0;
}
