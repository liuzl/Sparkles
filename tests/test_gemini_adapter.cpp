/*
 * Pure-CPU unit tests for the Google Gemini protocol adapter in sparkles_protocol_adapters.h.
 * Mirrors the synthetic contract cases in inference-lab/suites/gemini-api-v1/cases.jsonl.
 *
 * Build & run (macOS / Linux, zero CUDA required):
 *   c++ -std=c++17 -Wall -Wextra -Isrc tests/test_gemini_adapter.cpp src/core/json_schema_grammar.cpp -o /tmp/test_gemini_adapter && /tmp/test_gemini_adapter
 */

#include "sparkles_protocol_adapters.h"

#include <cassert>
#include <cstdio>
#include <string>

using namespace sparkles;

static proto::ToolReplayLookupFn no_replay() {
    return [](const std::string&, const std::string&, const std::string&,
              size_t, std::string&, bool&) { return false; };
}

static void test_route_and_query_key_guards() {
    std::string model, method;
    assert(proto::match_gemini_model_route("/v1beta/models/gemini-4-hydrogen:streamGenerateContent", model, method));
    assert(model == "gemini-4-hydrogen");
    assert(method == "streamGenerateContent");

    assert(proto::match_gemini_model_route("/v1beta/models/gemini-3.8-flash:generateContent", model, method));
    assert(model == "gemini-3.8-flash");
    assert(method == "generateContent");

    assert(proto::match_gemini_model_route("/v1beta/models/gemini-4-hydrogen:countTokens", model, method));
    assert(method == "countTokens");

    assert(!proto::match_gemini_model_route("/v1beta/models/a/b:generateContent", model, method));
    assert(!proto::match_gemini_model_route("/v1beta/models/:generateContent", model, method));
    assert(!proto::match_gemini_model_route("/v1beta/models/gemini-4:interactions", model, method));
    assert(!proto::match_gemini_model_route("/v1/messages", model, method));

    assert(proto::gemini_has_forbidden_query_key("key=test-key"));
    assert(proto::gemini_has_forbidden_query_key("alt=sse&KEY=test-key"));
    assert(proto::gemini_has_forbidden_query_key("api_key=test-key"));
    assert(!proto::gemini_has_forbidden_query_key("alt=sse"));
    assert(!proto::gemini_has_forbidden_query_key(""));
}

static void test_schema_normalization_and_tools() {
    JsonValue body;
    std::string jerr, perr;
    const char* raw = R"({
      "contents": [{"role": "user", "parts": [{"text": "Lookup item 42"}]}],
      "tools": [{"functionDeclarations": [{
        "name": "lookup_item",
        "description": "Lookup synthetic item",
        "parameters": {
          "type": "OBJECT",
          "properties": {
            "id": {"type": "INTEGER"},
            "verbose": {"type": "BOOLEAN"},
            "tags": {"type": "ARRAY", "items": {"type": "STRING"}}
          },
          "required": ["id"]
        }
      }]}]
    })";
    assert(JsonParser::parse(raw, body, &jerr));

    proto::GeminiParsedRequest req{};
    assert(proto::parse_gemini_generate_request(body, "qwen4-35b-a3b", 8192, false, no_replay(), req, perr));
    assert(req.parse_tool_calls);
    assert(req.normalized_tools.size() == 1u);
    const JsonValue* params = req.normalized_tools[0].get("function")->get("parameters");
    assert(params->get("type")->sval == "object");
    assert(params->get("properties")->get("id")->get("type")->sval == "integer");
    assert(params->get("properties")->get("verbose")->get("type")->sval == "boolean");
    assert(params->get("properties")->get("tags")->get("type")->sval == "array");
    assert(params->get("properties")->get("tags")->get("items")->get("type")->sval == "string");
    assert(req.param_types["lookup_item"]["id"] == "integer");
}

static void test_fifo_missing_id_and_mixed_turn_order() {
    JsonValue body;
    std::string jerr, perr;
    const char* raw = R"({
      "contents": [
        {"role": "user", "parts": [{"text": "Check alpha then beta"}]},
        {"role": "model", "parts": [
          {"thought": true, "text": "Internal thought", "thoughtSignature": "sig-1"},
          {"functionCall": {"name": "get_status", "args": {"target": "alpha"}}},
          {"functionCall": {"name": "get_status", "args": {"target": "beta"}}}
        ]},
        {"role": "user", "parts": [
          {"text": "Note after tool"},
          {"functionResponse": {"name": "get_status", "response": {"target": "alpha"}}},
          {"functionResponse": {"name": "get_status", "response": {"target": "beta"}}}
        ]}
      ]
    })";
    assert(JsonParser::parse(raw, body, &jerr));

    proto::GeminiParsedRequest req{};
    assert(proto::parse_gemini_generate_request(body, "qwen4-35b-a3b", 8192, false, no_replay(), req, perr));
    assert(req.messages.size() == 5u);
    assert(req.messages[0].role == "user");
    assert(req.messages[1].role == "assistant");
    assert(req.messages[1].content.empty());
    assert(req.messages[1].has_reasoning && req.messages[1].reasoning_content == "Internal thought");
    assert(req.messages[1].tool_calls.size() == 2u);
    const std::string id1 = req.messages[1].tool_calls[0].id;
    const std::string id2 = req.messages[1].tool_calls[1].id;
    assert(id1 != id2);
    /* tool messages emitted FIRST, then user text note */
    assert(req.messages[2].role == "tool" && req.messages[2].tool_call_id == id1);
    assert(req.messages[3].role == "tool" && req.messages[3].tool_call_id == id2);
    assert(req.messages[4].role == "user" && req.messages[4].content == "Note after tool");
}

static void test_missing_role_and_legacy_function_role() {
    JsonValue body;
    std::string jerr, perr;
    const char* raw = R"({
      "contents": [
        {"parts": [{"text": "Hello without role"}]},
        {"role": "model", "parts": [{"functionCall": {"name": "ping", "args": {}}}]},
        {"role": "function", "parts": [{"functionResponse": {"name": "ping", "response": {"ok": true}}}]}
      ]
    })";
    assert(JsonParser::parse(raw, body, &jerr));

    proto::GeminiParsedRequest req{};
    assert(proto::parse_gemini_generate_request(body, "qwen4-35b-a3b", 8192, false, no_replay(), req, perr));
    assert(req.messages.size() == 3u);
    assert(req.messages[0].role == "user");
    assert(req.messages[2].role == "tool");

    /* agy 1.6.x sends functionResponse inside role="model" turns. */
    JsonValue model_fr;
    assert(JsonParser::parse(R"({
      "contents": [
        {"role": "user", "parts": [{"text": "Run check"}]},
        {"role": "model", "parts": [{"functionCall": {"id": "call_7", "name": "run_command", "args": {"CommandLine": "echo OK"}}}]},
        {"role": "model", "parts": [{"functionResponse": {"id": "call_7", "name": "run_command", "response": {"output": "OK"}}}]}
      ]
    })", model_fr, &jerr));
    assert(proto::parse_gemini_generate_request(model_fr, "qwen4-35b-a3b", 8192, false, no_replay(), req, perr));
    assert(req.messages.size() == 3u);
    assert(req.messages[2].role == "tool");
    assert(req.messages[2].tool_call_id == "call_7");
    assert(req.messages[2].content.find("OK") != std::string::npos);
}

static void test_thinking_config_and_usage_no_double_count() {
    JsonValue body;
    std::string jerr, perr;
    const char* raw = R"({
      "contents": [{"role": "user", "parts": [{"text": "Hi"}]}],
      "generationConfig": {"thinkingConfig": {"thinkingBudget": 0}}
    })";
    assert(JsonParser::parse(raw, body, &jerr));
    proto::GeminiParsedRequest req{};
    assert(proto::parse_gemini_generate_request(body, "qwen4-35b-a3b", 8192, false, no_replay(), req, perr));
    assert(!req.topts.enable_thinking);
    assert(req.thinking_budget_tokens == 0u);

    CompletedToolCall cc{};
    cc.id = "call_1";
    cc.name = "ping";
    cc.arguments_json = R"({"host":"a"})";
    std::string resp = proto::format_gemini_generate_response(
        "think", "answer", {cc}, "stop", false, 100u, 30u, 20u, 10u);
    JsonValue parsed;
    assert(JsonParser::parse(resp, parsed, &jerr));
    assert(parsed.get("candidates")->arr[0].get("finishReason")->sval == "STOP");
    const JsonValue* usage = parsed.get("usageMetadata");
    assert(usage->get("promptTokenCount")->ival == 100);
    assert(usage->get("candidatesTokenCount")->ival == 20); /* 30 - 10, never double-counted */
    assert(usage->get("thoughtsTokenCount")->ival == 10);
    assert(usage->get("cachedContentTokenCount")->ival == 20);
    assert(usage->get("totalTokenCount")->ival == 130);
}

static void test_sse_stream_and_error_cases() {
    proto::GeminiSseState st{};
    std::string sse;
    StreamDelta d1{};
    d1.reasoning = "Let me check.";
    st.emit_delta(sse, d1);
    StreamDelta d2{};
    d2.content = "Done.";
    st.emit_delta(sse, d2);
    CompletedToolCall cc{};
    cc.id = "call_9";
    cc.name = "read_demo";
    cc.arguments_json = R"({"path":"/tmp/demo"})";
    st.emit_finalize(sse, {cc}, "stop", false, "", 50u, 15u, 0u, 5u);
    assert(sse.find("\"thought\":true") != std::string::npos);
    assert(sse.find("\"functionCall\"") != std::string::npos);
    assert(sse.find("\"finishReason\":\"STOP\"") != std::string::npos);
    assert(sse.find("\"totalTokenCount\":65") != std::string::npos);

    JsonValue bad_body;
    std::string jerr, perr;
    assert(JsonParser::parse(R"({"contents":[]})", bad_body, &jerr));
    proto::GeminiParsedRequest req{};
    assert(!proto::parse_gemini_generate_request(bad_body, "qwen4-35b-a3b", 8192, false, no_replay(), req, perr));

    JsonValue bad_mime;
    assert(JsonParser::parse(
        R"({"contents":[{"role":"user","parts":[{"inlineData":{"mimeType":"application/x-unknown","data":"AAAA"}}]}]})",
        bad_mime, &jerr));
    assert(!proto::parse_gemini_generate_request(bad_mime, "qwen4-35b-a3b", 8192, false, no_replay(), req, perr));
    assert(perr.find("Unsupported inlineData mimeType") != std::string::npos);

    JsonValue json_only;
    assert(JsonParser::parse(
        R"({"contents":[{"role":"user","parts":[{"text":"Return JSON"}]}],"generationConfig":{"responseMimeType":"application/json"}})",
        json_only, &jerr));
    assert(proto::parse_gemini_generate_request(json_only, "qwen4-35b-a3b", 8192, false, no_replay(), req, perr));
    assert(req.grammar != nullptr);

    /* Explicit presencePenalty is preserved; omitted fields get Qwen4 recommended defaults. */
    JsonValue pp_body;
    assert(JsonParser::parse(
        R"({"contents":[{"role":"user","parts":[{"text":"Hi"}]}],"generationConfig":{"temperature":0,"presencePenalty":0.5}})",
        pp_body, &jerr));
    assert(proto::parse_gemini_generate_request(pp_body, "qwen4-35b-a3b", 8192, false, no_replay(), req, perr));
    assert(req.has_temperature && req.temperature == 0.0f);
    assert(req.has_presence_penalty && req.presence_penalty == 0.5f);

    SamplingParams sp_def{};
    proto::SamplingPresenceFlags flags_def{};
    proto::apply_qwen4_card_defaults(sp_def, flags_def, /*thinking_enabled=*/false);
    assert(sp_def.temperature == 0.7f && sp_def.presence_penalty == 1.5f);
    SamplingParams sp_think{};
    proto::SamplingPresenceFlags flags_think{};
    proto::apply_qwen4_card_defaults(sp_think, flags_think, /*thinking_enabled=*/true);
    assert(sp_think.temperature == 1.0f && sp_think.top_p == 0.95f && sp_think.top_k == 20u);
}

int main() {
    test_route_and_query_key_guards();
    test_schema_normalization_and_tools();
    test_fifo_missing_id_and_mixed_turn_order();
    test_missing_role_and_legacy_function_role();
    test_thinking_config_and_usage_no_double_count();
    test_sse_stream_and_error_cases();
    std::puts("test_gemini_adapter: ALL PASSED");
    return 0;
}
