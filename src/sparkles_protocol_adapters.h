#pragma once
/*
 * Model-Agnostic Protocol Adapters for Sparkles Serving Engine (-Isrc only; ZERO model includes!).
 *
 * Implements:
 *   1. Qwen4 Model-Card sampling preset helper & presence_penalty validation.
 *   2. Bounded thread-safe ResponseContinuationStore for OpenAI /v1/responses previous_response_id.
 *   3. Anthropic POST /v1/messages request adapter, non-streaming JSON serializer,
 *      Anthropic error formatter, and incremental SSE state machine.
 *   4. OpenAI POST /v1/responses request adapter, non-streaming JSON serializer,
 *      and incremental SSE state machine.
 */

#include "core/json_schema_grammar.h"
#include "core/sparkles_backend.h"
#include "core/sparkles_image.h"
#include "core/sparkles_tokenizer.h"
#include "core/sparkles_types.h"
#include "sparkles_json.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <limits>
#include <list>
#include <mutex>
#include <sstream>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace sparkles {
namespace proto {

/* Callback to look up cached raw tool-call XML body for exact multi-turn prefix-cache replay.
 * Returns true if found (setting out_xml), sets budget_exceeded if entry exceeds remaining_bytes. */
using ToolReplayLookupFn = std::function<bool(const std::string& call_id,
                                              const std::string& name,
                                              const std::string& canonical_args_json,
                                              size_t remaining_bytes,
                                              std::string& out_xml,
                                              bool& budget_exceeded)>;

/* Safe multimodal request limits (raw base64 strings are NEVER counted against total_text_bytes). */
static constexpr size_t MAX_IMAGES_PER_REQUEST  = 16u;
static constexpr size_t MAX_IMAGE_DECODED_BYTES = 24u * 1024u * 1024u; /* 24 MB */

static inline bool extract_image_url_field(const JsonValue& item,
                                           bool allow_bare_url,
                                           std::string& out_url,
                                           std::string& err) {
    out_url.clear();
    const JsonValue* iu = item.get("image_url");
    if (iu && !iu->is_null()) {
        if (iu->is_string()) {
            out_url = iu->sval;
            return true;
        }
        if (iu->is_object()) {
            const JsonValue* uv = iu->get("url");
            if (uv && uv->is_string()) {
                out_url = uv->sval;
                return true;
            }
            err = "'image_url.url' must be a string";
            return false;
        }
        err = "'image_url' must be a string or an object with a string 'url'";
        return false;
    }
    if (allow_bare_url) {
        const JsonValue* uv = item.get("url");
        if (uv && uv->is_string()) {
            out_url = uv->sval;
            return true;
        }
    }
    err = allow_bare_url
        ? "Image content part requires 'image_url' or 'url'"
        : "Image content part requires 'image_url'";
    return false;
}

static inline bool prepare_image_from_data_uri(const std::string& uri,
                                               const SparklesBackend* backend,
                                               size_t& image_count,
                                               ImageSpanPayload& out_payload,
                                               std::string& err) {
    if (!backend || !backend->caps().has_vision) {
        err = "This model does not support image inputs";
        return false;
    }
    if (image_count >= MAX_IMAGES_PER_REQUEST) {
        err = "Request exceeds maximum of 16 images";
        return false;
    }
    std::vector<uint8_t> raw;
    std::string mime;
    if (!sparkles::parse_image_data_uri(uri, raw, mime, MAX_IMAGE_DECODED_BYTES, err)) {
        return false;
    }
    if (!backend->prepare_image(raw.data(), raw.size(), out_payload, err)) {
        return false;
    }
    ++image_count;
    return true;
}

static inline bool prepare_image_from_base64(const std::string& b64_data,
                                             const std::string& media_type,
                                             const SparklesBackend* backend,
                                             size_t& image_count,
                                             ImageSpanPayload& out_payload,
                                             std::string& err) {
    if (!backend || !backend->caps().has_vision) {
        err = "This model does not support image inputs";
        return false;
    }
    if (image_count >= MAX_IMAGES_PER_REQUEST) {
        err = "Request exceeds maximum of 16 images";
        return false;
    }
    std::string lower_mt;
    lower_mt.reserve(media_type.size());
    for (char c : media_type) {
        lower_mt.push_back((c >= 'A' && c <= 'Z') ? (char)(c - 'A' + 'a') : c);
    }
    if (lower_mt.size() <= 6u || lower_mt.compare(0u, 6u, "image/") != 0) {
        err = "Unsupported image media_type (expected image/*)";
        return false;
    }
    std::vector<uint8_t> raw;
    if (!sparkles::decode_base64(b64_data, raw, MAX_IMAGE_DECODED_BYTES, err)) {
        return false;
    }
    if (raw.empty()) {
        err = "Empty base64 image data";
        return false;
    }
    if (!backend->prepare_image(raw.data(), raw.size(), out_payload, err)) {
        return false;
    }
    ++image_count;
    return true;
}

/* ============================================================================
 * 1. JSON & Sampling Preset Helpers
 * ============================================================================ */

static inline void append_json_str(std::string& out, std::string_view s) {
    out += json_escape(s);
}

static inline void append_u32(std::string& out, uint32_t v) {
    char buf[16];
    const int n = snprintf(buf, sizeof(buf), "%u", v);
    if (n > 0) out.append(buf, (size_t)n);
}

static inline void append_i64(std::string& out, int64_t v) {
    char buf[32];
    const int n = snprintf(buf, sizeof(buf), "%lld", (long long)v);
    if (n > 0) out.append(buf, (size_t)n);
}

static inline JsonValue make_jstr(const std::string& s) {
    JsonValue v;
    v.type = JsonValue::STRING;
    v.sval = s;
    return v;
}

static inline std::string infer_param_schema_type(const JsonValue* schema) {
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
                    std::string t = infer_param_schema_type(&ch);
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

struct SamplingPresenceFlags {
    bool has_temperature      = false;
    bool has_top_p            = false;
    bool has_min_p            = false;
    bool has_top_k            = false;
    bool has_presence_penalty = false;
};

/* Apply Qwen4 official model-card defaults ONLY to omitted sampling parameters:
 *   Thinking:     temp=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0
 *   Non-thinking: temp=0.7, top_p=0.80, top_k=20, min_p=0.0, presence_penalty=1.5 */
static inline void apply_qwen4_card_defaults(SamplingParams& sp,
                                             const SamplingPresenceFlags& flags,
                                             bool thinking_enabled) {
    if (thinking_enabled) {
        if (!flags.has_temperature)      sp.temperature      = 1.0f;
        if (!flags.has_top_p)            sp.top_p            = 0.95f;
        if (!flags.has_top_k)            sp.top_k            = 20u;
        if (!flags.has_min_p)            sp.min_p            = 0.0f;
        if (!flags.has_presence_penalty) sp.presence_penalty = 0.0f;
    } else {
        if (!flags.has_temperature)      sp.temperature      = 0.7f;
        if (!flags.has_top_p)            sp.top_p            = 0.8f;
        if (!flags.has_top_k)            sp.top_k            = 20u;
        if (!flags.has_min_p)            sp.min_p            = 0.0f;
        if (!flags.has_presence_penalty) sp.presence_penalty = 1.5f;
    }
}

/* Apply backend-recommended default sampling hints ONLY to omitted parameters
 * (e.g. Mistral 5 production default min_p = 0.005 when caller omits min_p). */
static inline void apply_backend_sampling_defaults(SamplingParams& sp,
                                                   const SamplingPresenceFlags& flags,
                                                   float backend_default_min_p) {
    if (!flags.has_min_p && backend_default_min_p > 0.0f && backend_default_min_p < 1.0f) {
        sp.min_p = backend_default_min_p;
    }
}

static inline bool parse_sampling_preset_flag(const JsonValue& body,
                                              bool server_card_defaults,
                                              bool& use_card_defaults,
                                              std::string& err) {
    use_card_defaults = server_card_defaults;
    const JsonValue* pv = body.get("sampling_preset");
    if (!pv || pv->is_null()) return true;
    if (!pv->is_string()) {
        err = "'sampling_preset' must be a string";
        return false;
    }
    if (pv->sval == "qwen4_card" || pv->sval == "qwen4_model_card" || pv->sval == "qwen4") {
        use_card_defaults = true;
        return true;
    }
    if (pv->sval == "default" || pv->sval == "none") {
        use_card_defaults = false;
        return true;
    }
    err = "'sampling_preset' must be 'default', 'none', or 'qwen4_card'";
    return false;
}

static inline bool parse_presence_penalty(const JsonValue& root,
                                          float& out_val,
                                          bool& was_set,
                                          std::string& err) {
    was_set = false;
    out_val = 0.0f;
    const JsonValue* pv = root.get("presence_penalty");
    if (!pv || pv->is_null()) return true;
    double v = 0.0;
    if (!pv->try_double(v) || !std::isfinite(v) || v < -2.0 || v > 2.0) {
        err = "'presence_penalty' must be a finite number in [-2.0, 2.0]";
        return false;
    }
    out_val = (float)v;
    was_set = true;
    return true;
}

/* Convert a ChatToolCall + JSON args object into an OpenAI-format JSON tool_call object for Jinja. */
static inline JsonValue make_jinja_tool_call(const std::string& id,
                                             const std::string& name,
                                             const JsonValue& args_obj) {
    JsonValue tc;
    tc.type = JsonValue::OBJECT;
    if (!id.empty()) tc.set("id", make_jstr(id));
    tc.set("type", make_jstr("function"));
    JsonValue fn;
    fn.type = JsonValue::OBJECT;
    fn.set("name", make_jstr(name));
    fn.set("arguments", args_obj.is_object() ? args_obj : JsonValue{});
    if (!args_obj.is_object()) {
        JsonValue empty_obj;
        empty_obj.type = JsonValue::OBJECT;
        fn.set("arguments", std::move(empty_obj));
    }
    tc.set("function", std::move(fn));
    return tc;
}

static inline JsonValue make_jinja_message(const ChatMessage& m,
                                           const std::vector<JsonValue>* tool_calls_json = nullptr) {
    JsonValue obj;
    obj.type = JsonValue::OBJECT;
    obj.set("role", make_jstr(m.role));
    obj.set("content", make_jstr(m.content));
    if (m.has_reasoning) {
        obj.set("reasoning_content", make_jstr(m.reasoning_content));
    }
    if (!m.tool_call_id.empty()) {
        obj.set("tool_call_id", make_jstr(m.tool_call_id));
    }
    if (tool_calls_json && !tool_calls_json->empty()) {
        JsonValue arr;
        arr.type = JsonValue::ARRAY;
        arr.arr  = *tool_calls_json;
        obj.set("tool_calls", std::move(arr));
    }
    return obj;
}

/* Populate ChatToolCall arguments & replay-cache override from a JSON object (bounded by max_prompt_bytes). */
static inline bool populate_chat_tool_call_from_obj(const std::string& id,
                                                    const std::string& name,
                                                    const JsonValue& args_obj,
                                                    const ToolReplayLookupFn& replay_lookup,
                                                    size_t& total_text_bytes,
                                                    size_t max_prompt_bytes,
                                                    ChatToolCall& out_tc,
                                                    std::string& err) {
    if (name.empty()) {
        err = "Tool call must have a non-empty 'name'";
        return false;
    }
    if (id.size() + name.size() > max_prompt_bytes - total_text_bytes) {
        err = "Prompt byte length exceeds context limit";
        return false;
    }
    out_tc = ChatToolCall{};
    out_tc.id = id;
    out_tc.name = name;
    total_text_bytes += id.size() + name.size();

    auto append_arg = [&](const std::string& k, const JsonValue& v) -> bool {
        if (k.size() > max_prompt_bytes - total_text_bytes) {
            err = "Prompt byte length exceeds context limit";
            return false;
        }
        std::string val_s = v.is_string() ? v.sval : v.to_json(true);
        if (k.size() + val_s.size() > max_prompt_bytes - total_text_bytes) {
            err = "Prompt byte length exceeds context limit";
            return false;
        }
        total_text_bytes += k.size() + val_s.size();
        out_tc.arguments.emplace_back(k, std::move(val_s));
        return true;
    };

    if (args_obj.is_object()) {
        if (!args_obj.obj_keys.empty()) {
            for (const auto& k : args_obj.obj_keys) {
                auto it = args_obj.obj.find(k);
                if (it == args_obj.obj.end()) continue;
                if (!append_arg(k, it->second)) return false;
            }
        } else {
            for (const auto& kv : args_obj.obj) {
                if (!append_arg(kv.first, kv.second)) return false;
            }
        }
    }

    if (replay_lookup && !out_tc.id.empty()) {
        const size_t remaining = max_prompt_bytes - total_text_bytes;
        const std::string canon = args_obj.is_object() ? args_obj.to_json(false) : "{}";
        bool exceeded = false;
        std::string raw_xml;
        if (replay_lookup(out_tc.id, out_tc.name, canon, remaining, raw_xml, exceeded)) {
            total_text_bytes += raw_xml.size();
            out_tc.raw_xml_override = std::move(raw_xml);
        } else if (exceeded) {
            err = "Prompt byte length exceeds context limit";
            return false;
        }
    }
    return true;
}

/* ============================================================================
 * 2. Bounded In-Memory Continuation Store for OpenAI /v1/responses
 * ============================================================================ */

struct StoredResponseHistory {
    std::string              response_id;
    std::string              model;
    std::string              instructions;
    std::vector<ChatMessage> messages;
    std::vector<JsonValue>   jinja_messages;
};

class ResponseContinuationStore {
public:
    explicit ResponseContinuationStore(size_t max_entries = 512u,
                                       size_t max_total_bytes = 32u * 1024u * 1024u,
                                       size_t max_entry_bytes = 4u * 1024u * 1024u)
        : max_entries_(max_entries),
          max_total_bytes_(max_total_bytes),
          max_entry_bytes_(max_entry_bytes) {}

    void put(StoredResponseHistory item) {
        if (item.response_id.empty()) return;
        const size_t ebytes = estimate_bytes(item);
        if (ebytes > max_entry_bytes_ || ebytes > max_total_bytes_) return;

        std::lock_guard<std::mutex> lk(mu_);
        const std::string id = item.response_id;
        auto it = map_.find(id);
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
        order_.push_back(id);
        auto oit = std::prev(order_.end());
        map_.emplace(id, Entry{std::move(item), ebytes, oit});
        total_bytes_ += ebytes;
    }

    bool get(const std::string& response_id, StoredResponseHistory& out) const {
        if (response_id.empty()) return false;
        std::lock_guard<std::mutex> lk(mu_);
        auto it = map_.find(response_id);
        if (it == map_.end()) return false;
        out = it->second.data;
        return true;
    }

private:
    static size_t estimate_bytes(const StoredResponseHistory& h) {
        size_t b = h.response_id.size() + h.model.size() + h.instructions.size() + 256u;
        size_t img_bytes = 0u;
        for (const auto& m : h.messages) {
            b += m.role.size() + m.content.size() + m.reasoning_content.size() + m.tool_call_id.size() + 64u;
            for (const auto& tc : m.tool_calls) {
                b += tc.id.size() + tc.name.size() + tc.raw_xml_override.size() + 32u;
                for (const auto& kv : tc.arguments) b += kv.first.size() + kv.second.size();
            }
            for (const auto& p : m.parts) {
                b += p.text.size() + 64u;
                if (p.kind == ChatContentPart::Kind::IMAGE) {
                    const uint64_t grid_patches =
                        (uint64_t)p.image.meta.grid_t *
                        (uint64_t)p.image.meta.grid_h *
                        (uint64_t)p.image.meta.grid_w;
                    const uint64_t patch_bytes = (grid_patches > 0ull)
                        ? (grid_patches * 1536ull * sizeof(float))
                        : ((uint64_t)p.image.meta.tok_len * 24576ull);
                    const uint64_t per_img = patch_bytes + sizeof(ImageSpanPayload);
                    if (per_img > std::numeric_limits<size_t>::max() - img_bytes) {
                        return std::numeric_limits<size_t>::max();
                    }
                    img_bytes += (size_t)per_img;
                }
            }
        }
        if (b > std::numeric_limits<size_t>::max() / 2u) {
            return std::numeric_limits<size_t>::max();
        }
        const size_t text_total = b * 2u; /* conservative accounting including jinja_messages mirror */
        if (img_bytes > std::numeric_limits<size_t>::max() - text_total) {
            return std::numeric_limits<size_t>::max();
        }
        return text_total + img_bytes;
    }

    struct Entry {
        StoredResponseHistory            data;
        size_t                           bytes = 0u;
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

/* ============================================================================
 * 3. Anthropic POST /v1/messages Adapter
 * ============================================================================ */

static inline std::string format_anthropic_error_json(const std::string& err_type,
                                                      const std::string& message) {
    std::string out;
    out.reserve(message.size() + err_type.size() + 48u);
    out += "{\"type\":\"error\",\"error\":{\"type\":";
    append_json_str(out, err_type);
    out += ",\"message\":";
    append_json_str(out, message);
    out += "}}";
    return out;
}

static inline const char* anthropic_stop_reason(const std::string& finish_reason,
                                                bool has_tool_calls,
                                                bool hit_stop_seq) {
    if (has_tool_calls && finish_reason == "stop") return "tool_use";
    if (hit_stop_seq) return "stop_sequence";
    if (finish_reason == "length") return "max_tokens";
    return "end_turn";
}

struct AnthropicParsedRequest {
    std::string              model;
    uint32_t                 max_tokens = 1024u;
    std::vector<ChatMessage> messages;
    JsonValue                jinja_msgs;
    std::vector<JsonValue>   normalized_tools;
    std::vector<std::string> tools_json;
    ToolParamSchemaMap       param_types;
    ToolPolicy               policy;
    bool                     parse_tool_calls = false;
    ChatTemplateOptions      topts{};
    uint32_t                 thinking_budget_tokens = 0u;
    std::vector<std::string> stop_seqs;
    bool                     stream = false;
    bool                     ignore_eos = false;
    bool                     use_card_defaults = false;
    bool                     has_images = false;
};

static inline bool parse_anthropic_tools_and_choice(const JsonValue& body,
                                                    AnthropicParsedRequest& out,
                                                    std::string& err) {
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
                const JsonValue* name_v = nullptr;
                const JsonValue* desc_v = nullptr;
                const JsonValue* schema_v = nullptr;

                if (const JsonValue* fn_v = item.get("function")) {
                    if (!fn_v->is_object()) {
                        err = "Tool 'function' field must be an object";
                        return false;
                    }
                    name_v   = fn_v->get("name");
                    desc_v   = fn_v->get("description");
                    schema_v = fn_v->get("parameters");
                } else {
                    name_v   = item.get("name");
                    desc_v   = item.get("description");
                    schema_v = item.get("input_schema");
                    if (!schema_v) schema_v = item.get("parameters");
                }
                if (!name_v || !name_v->is_string() || name_v->sval.empty()) {
                    err = "Each tool must have a non-empty string 'name'";
                    return false;
                }
                JsonValue fn;
                fn.type = JsonValue::OBJECT;
                fn.set("name", make_jstr(name_v->sval));
                if (desc_v && desc_v->is_string()) {
                    fn.set("description", make_jstr(desc_v->sval));
                }
                if (schema_v && schema_v->is_object()) {
                    fn.set("parameters", *schema_v);
                } else {
                    JsonValue empty_schema;
                    empty_schema.type = JsonValue::OBJECT;
                    empty_schema.set("type", make_jstr("object"));
                    JsonValue empty_props;
                    empty_props.type = JsonValue::OBJECT;
                    empty_schema.set("properties", std::move(empty_props));
                    fn.set("parameters", std::move(empty_schema));
                }
                JsonValue norm;
                norm.type = JsonValue::OBJECT;
                norm.set("type", make_jstr("function"));
                norm.set("function", std::move(fn));
                all_tools.push_back(std::move(norm));
            }
        }
    }

    std::string choice_mode = "auto";
    std::string forced_name;
    if (const JsonValue* tc = body.get("tool_choice")) {
        if (!tc->is_null()) {
            if (tc->is_string()) {
                if (tc->sval == "auto" || tc->sval == "none") {
                    choice_mode = tc->sval;
                } else if (tc->sval == "any" || tc->sval == "required") {
                    choice_mode = "required";
                } else {
                    err = "'tool_choice' string must be 'auto', 'any', or 'none'";
                    return false;
                }
            } else if (tc->is_object()) {
                const JsonValue* ct = tc->get("type");
                if (!ct || !ct->is_string()) {
                    err = "'tool_choice.type' must be a string";
                    return false;
                }
                if (ct->sval == "auto") {
                    choice_mode = "auto";
                } else if (ct->sval == "none") {
                    choice_mode = "none";
                } else if (ct->sval == "any") {
                    choice_mode = "required";
                } else if (ct->sval == "tool") {
                    const JsonValue* cn = tc->get("name");
                    if (!cn || !cn->is_string() || cn->sval.empty()) {
                        err = "'tool_choice.name' must be a non-empty string when type='tool'";
                        return false;
                    }
                    choice_mode = "named";
                    forced_name = cn->sval;
                } else {
                    err = "'tool_choice.type' must be 'auto', 'any', 'none', or 'tool'";
                    return false;
                }
            } else {
                err = "'tool_choice' must be an object or string";
                return false;
            }
        }
    }

    if (choice_mode == "none") {
        out.parse_tool_calls = false;
        out.policy.mode = ToolChoiceMode::NONE;
        return true;
    }
    if (choice_mode == "required" && all_tools.empty()) {
        err = "'tool_choice' is 'any' but no 'tools' were provided";
        return false;
    }
    if (choice_mode == "named") {
        std::vector<JsonValue> filtered;
        for (const auto& t : all_tools) {
            const JsonValue* fn = t.get("function");
            const JsonValue* nm = fn ? fn->get("name") : nullptr;
            if (nm && nm->is_string() && nm->sval == forced_name) filtered.push_back(t);
        }
        if (filtered.empty()) {
            err = "'tool_choice' references unknown tool '" + forced_name + "'";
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
                    std::string st = infer_param_schema_type(&kv.second);
                    if (!st.empty()) pmap[kv.first] = std::move(st);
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
        out.policy.required_name = forced_name;
    } else {
        out.policy.mode = ToolChoiceMode::AUTO;
    }
    return true;
}

static inline bool parse_anthropic_messages_request(const JsonValue& body,
                                                    const std::string& default_model,
                                                    uint32_t max_ctx,
                                                    bool server_card_defaults,
                                                    const ToolReplayLookupFn& replay_lookup,
                                                    AnthropicParsedRequest& out,
                                                    std::string& err,
                                                    const SparklesBackend* backend = nullptr) {
    out = AnthropicParsedRequest{};
    out.jinja_msgs.type = JsonValue::ARRAY;
    out.model = body.str_or("model", default_model);
    if (out.model.empty()) out.model = default_model;

    /* max_tokens is required in Anthropic Messages API */
    const JsonValue* mtv = body.get("max_tokens");
    if (!mtv || mtv->is_null()) {
        err = "Missing required field 'max_tokens'";
        return false;
    }
    int64_t mt_i64 = 0;
    if (!mtv->try_int64(mt_i64) || mt_i64 <= 0) {
        err = "'max_tokens' must be a positive integer";
        return false;
    }
    out.max_tokens = (uint32_t)std::min<int64_t>(mt_i64, (int64_t)max_ctx);

    if (const JsonValue* mv = body.get("metadata")) {
        if (!mv->is_null() && !mv->is_object()) {
            err = "'metadata' must be a JSON object";
            return false;
        }
    }

    if (!parse_sampling_preset_flag(body, server_card_defaults, out.use_card_defaults, err)) {
        return false;
    }

    if (!parse_anthropic_tools_and_choice(body, out, err)) {
        return false;
    }

    const size_t max_prompt_bytes = (size_t)max_ctx * 16u;
    size_t total_text_bytes = 0u;
    size_t image_count = 0u;
    for (const auto& tj : out.tools_json) total_text_bytes += tj.size();
    if (total_text_bytes > max_prompt_bytes) {
        err = "Tool definitions byte length exceeds context limit";
        return false;
    }

    auto parse_anthropic_image_block = [&](const JsonValue& blk, ImageSpanPayload& out_payload) -> bool {
        const JsonValue* src = blk.get("source");
        if (!src || !src->is_object()) {
            err = "'image' block requires object 'source'";
            return false;
        }
        const JsonValue* st = src->get("type");
        if (!st || !st->is_string() || st->sval != "base64") {
            err = "Only base64 image sources (source.type='base64') are supported";
            return false;
        }
        const JsonValue* mt = src->get("media_type");
        if (!mt || !mt->is_string() || mt->sval.empty()) {
            err = "'image.source.media_type' must be a non-empty string";
            return false;
        }
        const JsonValue* dv = src->get("data");
        if (!dv || !dv->is_string() || dv->sval.empty()) {
            err = "'image.source.data' must be a non-empty base64 string";
            return false;
        }
        return prepare_image_from_base64(dv->sval, mt->sval, backend, image_count, out_payload, err);
    };


    /* Anthropic 'document' blocks (Claude Code Read on a PDF, user attachments).
     * Plain-text / content sources are inlined; binary sources (base64 PDF, url,
     * file) cannot be read by this model, so they become a placeholder telling the
     * model to extract the text with a tool instead of failing the whole request. */
    auto anthropic_document_to_text = [&](const JsonValue& blk) -> std::string {
        std::string title = blk.str_or("title");
        const JsonValue* src = blk.get("source");
        std::string st = (src && src->is_object()) ? src->str_or("type") : std::string();
        std::string doc_body;
        bool have_body = false;
        if (st == "text") {
            const JsonValue* dv = src->get("data");
            if (dv && dv->is_string()) { doc_body = dv->sval; have_body = true; }
        } else if (st == "content") {
            const JsonValue* cv = src->get("content");
            if (cv && cv->is_string()) { doc_body = cv->sval; have_body = true; }
            else if (cv && cv->is_array()) {
                for (const auto& c : cv->arr) {
                    if (!c.is_object() || c.str_or("type") != "text") continue;
                    const JsonValue* t = c.get("text");
                    if (!t || !t->is_string()) continue;
                    if (!doc_body.empty() && !t->sval.empty()) doc_body += "\n";
                    doc_body += t->sval;
                    have_body = true;
                }
            }
        }
        if (have_body) return title.empty() ? doc_body : ("[Document: " + title + "]\n" + doc_body);
        std::string mt = (src && src->is_object()) ? src->str_or("media_type") : std::string();
        std::string desc = title.empty() ? std::string("document") : ("document \"" + title + "\"");
        if (!mt.empty()) desc += " (" + mt + ")";
        return "[" + desc + " omitted: this model cannot read PDF or binary documents directly. "
               "Extract its text with a tool instead, e.g. `pdftotext -layout <file> -`.]";
    };

    /* Optional system prompt (string or array of text blocks) */
    if (const JsonValue* sysv = body.get("system")) {
        if (!sysv->is_null()) {
            std::string sys_text;
            if (sysv->is_string()) {
                sys_text = sysv->sval;
            } else if (sysv->is_array()) {
                for (const auto& blk : sysv->arr) {
                    if (!blk.is_object()) {
                        err = "'system' array elements must be objects";
                        return false;
                    }
                    const std::string bt = blk.str_or("type");
                    if (bt != "text") {
                        err = "Unsupported 'system' block type: '" + bt + "'";
                        return false;
                    }
                    const JsonValue* tv = blk.get("text");
                    if (!tv || !tv->is_string()) {
                        err = "'system' text block requires string 'text'";
                        return false;
                    }
                    if (!sys_text.empty() && !tv->sval.empty()) sys_text += "\n\n";
                    sys_text += tv->sval;
                }
            } else {
                err = "'system' must be a string or array of text blocks";
                return false;
            }
            if (!sys_text.empty()) {
                if (sys_text.size() > max_prompt_bytes - total_text_bytes) {
                    err = "Prompt byte length exceeds context limit";
                    return false;
                }
                total_text_bytes += sys_text.size();
                ChatMessage sm{};
                sm.role = "system";
                sm.content = std::move(sys_text);
                out.jinja_msgs.arr.push_back(make_jinja_message(sm));
                out.messages.push_back(std::move(sm));
            }
        }
    }

    /* Required non-empty messages array */
    const JsonValue* msgs_v = body.get("messages");
    if (!msgs_v || !msgs_v->is_array() || msgs_v->arr.empty()) {
        err = "Field 'messages' must be a non-empty array";
        return false;
    }

    for (const auto& mv : msgs_v->arr) {
        if (!mv.is_object()) {
            err = "Each entry in 'messages' must be an object";
            return false;
        }
        const JsonValue* role_v = mv.get("role");
        /* Claude Code (>= 2.1.3xx) appends `role: system` entries (e.g. the environment block) inside
         * `messages`. Accept them (and `developer`) as in-conversation system turns, rendered exactly like
         * the OpenAI path renders a mid-conversation system message. Text blocks only. */
        if (role_v && role_v->is_string() && (role_v->sval == "system" || role_v->sval == "developer")) {
            const JsonValue* cv = mv.get("content");
            std::string sys_text;
            if (cv && cv->is_string()) {
                sys_text = cv->sval;
            } else if (cv && cv->is_array()) {
                for (const auto& blk : cv->arr) {
                    if (!blk.is_object() || blk.str_or("type") != "text") {
                        err = "In-conversation system messages support only text blocks";
                        return false;
                    }
                    const JsonValue* tv = blk.get("text");
                    if (!tv || !tv->is_string()) {
                        err = "System text block requires string 'text'";
                        return false;
                    }
                    if (!sys_text.empty() && !tv->sval.empty()) sys_text += "\n\n";
                    sys_text += tv->sval;
                }
            } else if (cv && !cv->is_null()) {
                err = "System message 'content' must be a string or array of text blocks";
                return false;
            }
            if (sys_text.empty()) continue;
            if (sys_text.size() > max_prompt_bytes - total_text_bytes) {
                err = "Prompt byte length exceeds context limit";
                return false;
            }
            total_text_bytes += sys_text.size();
            ChatMessage sm{};
            sm.role = "system";
            sm.content = std::move(sys_text);
            out.jinja_msgs.arr.push_back(make_jinja_message(sm));
            out.messages.push_back(std::move(sm));
            continue;
        }
        if (!role_v || !role_v->is_string() || (role_v->sval != "user" && role_v->sval != "assistant")) {
            err = "Each message 'role' must be 'user', 'assistant' or 'system'";
            return false;
        }
        const std::string& role = role_v->sval;
        const JsonValue* content_v = mv.get("content");
        if (!content_v || content_v->is_null()) {
            err = "Each message must have a 'content' field";
            return false;
        }

        if (content_v->is_string()) {
            if (content_v->sval.size() > max_prompt_bytes - total_text_bytes) {
                err = "Prompt byte length exceeds context limit";
                return false;
            }
            total_text_bytes += content_v->sval.size();
            ChatMessage cm{};
            cm.role = role;
            cm.content = content_v->sval;
            out.jinja_msgs.arr.push_back(make_jinja_message(cm));
            out.messages.push_back(std::move(cm));
            continue;
        }

        if (!content_v->is_array()) {
            err = "Message 'content' must be a string or array of content blocks";
            return false;
        }

        if (role == "assistant") {
            ChatMessage cm{};
            cm.role = "assistant";
            std::vector<JsonValue> jinja_tcs;
            for (const auto& blk : content_v->arr) {
                if (!blk.is_object()) {
                    err = "Content block must be an object";
                    return false;
                }
                const std::string bt = blk.str_or("type");
                if (bt == "text") {
                    const JsonValue* tv = blk.get("text");
                    if (!tv || !tv->is_string()) {
                        err = "'text' content block requires string 'text'";
                        return false;
                    }
                    if (tv->sval.size() > max_prompt_bytes - total_text_bytes) {
                        err = "Prompt byte length exceeds context limit";
                        return false;
                    }
                    total_text_bytes += tv->sval.size();
                    cm.content += tv->sval;
                } else if (bt == "thinking") {
                    const JsonValue* thv = blk.get("thinking");
                    if (!thv || !thv->is_string()) {
                        err = "'thinking' content block requires string 'thinking'";
                        return false;
                    }
                    if (thv->sval.size() > max_prompt_bytes - total_text_bytes) {
                        err = "Prompt byte length exceeds context limit";
                        return false;
                    }
                    total_text_bytes += thv->sval.size();
                    cm.reasoning_content += thv->sval;
                    cm.has_reasoning = true;
                } else if (bt == "redacted_thinking") {
                    /* Safely ignore opaque redacted_thinking blocks */
                } else if (bt == "tool_use") {
                    const JsonValue* idv = blk.get("id");
                    const JsonValue* nmv = blk.get("name");
                    const JsonValue* inv = blk.get("input");
                    if (!idv || !idv->is_string() || idv->sval.empty()) {
                        err = "'tool_use' block requires non-empty string 'id'";
                        return false;
                    }
                    if (!nmv || !nmv->is_string() || nmv->sval.empty()) {
                        err = "'tool_use' block requires non-empty string 'name'";
                        return false;
                    }
                    JsonValue empty_obj;
                    empty_obj.type = JsonValue::OBJECT;
                    const JsonValue* args_obj = &empty_obj;
                    if (inv && !inv->is_null()) {
                        if (!inv->is_object()) {
                            err = "'tool_use.input' must be a JSON object";
                            return false;
                        }
                        args_obj = inv;
                    }
                    ChatToolCall tc{};
                    if (!populate_chat_tool_call_from_obj(idv->sval, nmv->sval, *args_obj, replay_lookup,
                                                          total_text_bytes, max_prompt_bytes, tc, err)) {
                        return false;
                    }
                    jinja_tcs.push_back(make_jinja_tool_call(tc.id, tc.name, *args_obj));
                    cm.tool_calls.push_back(std::move(tc));
                } else {
                    err = "Unsupported assistant content block type: '" + bt + "'";
                    return false;
                }
            }
            out.jinja_msgs.arr.push_back(make_jinja_message(cm, &jinja_tcs));
            out.messages.push_back(std::move(cm));
        } else {
            /* User message: may contain tool_result, text, and/or image blocks */
            std::vector<ChatMessage> tool_msgs;
            std::string user_text;
            std::vector<ChatContentPart> user_parts;
            bool user_has_image = false;
            for (const auto& blk : content_v->arr) {
                if (!blk.is_object()) {
                    err = "Content block must be an object";
                    return false;
                }
                const std::string bt = blk.str_or("type");
                if (bt == "text") {
                    const JsonValue* tv = blk.get("text");
                    if (!tv || !tv->is_string()) {
                        err = "'text' content block requires string 'text'";
                        return false;
                    }
                    if (tv->sval.size() > max_prompt_bytes - total_text_bytes) {
                        err = "Prompt byte length exceeds context limit";
                        return false;
                    }
                    total_text_bytes += tv->sval.size();
                    if (!user_text.empty() && !tv->sval.empty()) user_text += "\n";
                    user_text += tv->sval;
                    if (!user_parts.empty() && user_parts.back().kind == ChatContentPart::Kind::TEXT) {
                        if (!user_parts.back().text.empty() && !tv->sval.empty()) user_parts.back().text += "\n";
                        user_parts.back().text += tv->sval;
                    } else {
                        ChatContentPart p{};
                        p.kind = ChatContentPart::Kind::TEXT;
                        p.text = tv->sval;
                        user_parts.push_back(std::move(p));
                    }
                } else if (bt == "image") {
                    ImageSpanPayload payload{};
                    if (!parse_anthropic_image_block(blk, payload)) return false;
                    ChatContentPart p{};
                    p.kind  = ChatContentPart::Kind::IMAGE;
                    p.image = std::move(payload);
                    user_parts.push_back(std::move(p));
                    user_has_image = true;
                    out.has_images = true;
                } else if (bt == "document") {
                    std::string dt = anthropic_document_to_text(blk);
                    if (dt.size() > max_prompt_bytes - total_text_bytes) {
                        err = "Prompt byte length exceeds context limit";
                        return false;
                    }
                    total_text_bytes += dt.size();
                    if (!user_text.empty() && !dt.empty()) user_text += "\n";
                    user_text += dt;
                    if (!user_parts.empty() && user_parts.back().kind == ChatContentPart::Kind::TEXT) {
                        if (!user_parts.back().text.empty() && !dt.empty()) user_parts.back().text += "\n";
                        user_parts.back().text += dt;
                    } else {
                        ChatContentPart p{};
                        p.kind = ChatContentPart::Kind::TEXT;
                        p.text = std::move(dt);
                        user_parts.push_back(std::move(p));
                    }
                } else if (bt == "tool_result") {
                    const JsonValue* tid = blk.get("tool_use_id");
                    if (!tid || !tid->is_string() || tid->sval.empty()) {
                        err = "'tool_result' block requires non-empty string 'tool_use_id'";
                        return false;
                    }
                    std::string res_text;
                    std::vector<ChatContentPart> tr_parts;
                    bool tr_has_image = false;
                    if (const JsonValue* rc = blk.get("content")) {
                        if (rc->is_string()) {
                            res_text = rc->sval;
                        } else if (rc->is_array()) {
                            for (const auto& sub : rc->arr) {
                                if (sub.is_object() && sub.str_or("type") == "text") {
                                    const JsonValue* stv = sub.get("text");
                                    if (!stv || !stv->is_string()) {
                                        err = "'tool_result' text part requires string 'text'";
                                        return false;
                                    }
                                    if (!res_text.empty() && !stv->sval.empty()) res_text += "\n";
                                    res_text += stv->sval;
                                    if (!tr_parts.empty() && tr_parts.back().kind == ChatContentPart::Kind::TEXT) {
                                        if (!tr_parts.back().text.empty() && !stv->sval.empty()) tr_parts.back().text += "\n";
                                        tr_parts.back().text += stv->sval;
                                    } else {
                                        ChatContentPart p{};
                                        p.kind = ChatContentPart::Kind::TEXT;
                                        p.text = stv->sval;
                                        tr_parts.push_back(std::move(p));
                                    }
                                } else if (sub.is_object() && sub.str_or("type") == "image") {
                                    ImageSpanPayload payload{};
                                    if (!parse_anthropic_image_block(sub, payload)) return false;
                                    ChatContentPart p{};
                                    p.kind  = ChatContentPart::Kind::IMAGE;
                                    p.image = std::move(payload);
                                    tr_parts.push_back(std::move(p));
                                    tr_has_image   = true;
                                    out.has_images = true;
                                } else if (sub.is_object() && sub.str_or("type") == "document") {
                                    std::string dt = anthropic_document_to_text(sub);
                                    if (!res_text.empty() && !dt.empty()) res_text += "\n";
                                    res_text += dt;
                                    if (!tr_parts.empty() && tr_parts.back().kind == ChatContentPart::Kind::TEXT) {
                                        if (!tr_parts.back().text.empty() && !dt.empty()) tr_parts.back().text += "\n";
                                        tr_parts.back().text += dt;
                                    } else {
                                        ChatContentPart p{};
                                        p.kind = ChatContentPart::Kind::TEXT;
                                        p.text = std::move(dt);
                                        tr_parts.push_back(std::move(p));
                                    }
                                } else if (sub.is_string()) {
                                    res_text += sub.sval;
                                    if (!tr_parts.empty() && tr_parts.back().kind == ChatContentPart::Kind::TEXT) {
                                        tr_parts.back().text += sub.sval;
                                    } else {
                                        ChatContentPart p{};
                                        p.kind = ChatContentPart::Kind::TEXT;
                                        p.text = sub.sval;
                                        tr_parts.push_back(std::move(p));
                                    }
                                } else {
                                    err = "Unsupported block inside 'tool_result.content'";
                                    return false;
                                }
                            }
                        } else if (!rc->is_null()) {
                            res_text = rc->to_json(false);
                        }
                    }
                    if (blk.bool_or("is_error", false)) {
                        if (!res_text.empty()) {
                            res_text = "Error: " + res_text;
                        }
                        if (tr_has_image) {
                            if (!tr_parts.empty() && tr_parts[0].kind == ChatContentPart::Kind::TEXT) {
                                tr_parts[0].text = "Error: " + tr_parts[0].text;
                            } else {
                                ChatContentPart ep{};
                                ep.kind = ChatContentPart::Kind::TEXT;
                                ep.text = "Error: ";
                                tr_parts.insert(tr_parts.begin(), std::move(ep));
                            }
                        }
                    }
                    if (tid->sval.size() + res_text.size() > max_prompt_bytes - total_text_bytes) {
                        err = "Prompt byte length exceeds context limit";
                        return false;
                    }
                    total_text_bytes += tid->sval.size() + res_text.size();
                    ChatMessage tm{};
                    tm.role = "tool";
                    tm.tool_call_id = tid->sval;
                    tm.content = std::move(res_text);
                    if (tr_has_image) tm.parts = std::move(tr_parts);
                    tool_msgs.push_back(std::move(tm));
                } else {
                    err = "Unsupported user content block type: '" + bt + "'";
                    return false;
                }
            }
            for (auto& tm : tool_msgs) {
                out.jinja_msgs.arr.push_back(make_jinja_message(tm));
                out.messages.push_back(std::move(tm));
            }
            if (!user_text.empty() || user_has_image || tool_msgs.empty()) {
                ChatMessage um{};
                um.role = "user";
                um.content = std::move(user_text);
                if (user_has_image) um.parts = std::move(user_parts);
                out.jinja_msgs.arr.push_back(make_jinja_message(um));
                out.messages.push_back(std::move(um));
            }
        }
    }

    /* Thinking configuration: {type: "enabled", budget_tokens?: N} | {type: "adaptive"} | {type: "disabled"} */
    out.topts.tools_json = out.tools_json;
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
                out.topts.enable_thinking = 1;
                if (const JsonValue* bv = thv->get("budget_tokens")) {
                    if (!bv->is_null()) {
                        int64_t bval = 0;
                        if (!bv->try_int64(bval) || bval <= 0) {
                            err = "'thinking.budget_tokens' must be a positive integer";
                            return false;
                        }
                        out.thinking_budget_tokens = (uint32_t)std::min<int64_t>(bval, (int64_t)max_ctx);
                    }
                }
            } else if (tv->sval == "disabled") {
                out.topts.enable_thinking = 0;
                out.thinking_budget_tokens = 0u;
            } else {
                err = "'thinking.type' must be 'enabled', 'adaptive', or 'disabled'";
                return false;
            }
        }
    }

    /* stop_sequences */
    if (const JsonValue* ss = body.get("stop_sequences")) {
        if (!ss->is_null()) {
            if (!ss->is_array()) {
                err = "'stop_sequences' must be an array of strings";
                return false;
            }
            if (ss->arr.size() > 16u) {
                err = "'stop_sequences' supports at most 16 sequences";
                return false;
            }
            for (const auto& s : ss->arr) {
                if (!s.is_string()) {
                    err = "Each entry in 'stop_sequences' must be a string";
                    return false;
                }
                if (!s.sval.empty()) out.stop_seqs.push_back(s.sval);
            }
        }
    }

    if (const JsonValue* stv = body.get("stream")) {
        if (!stv->is_null()) {
            if (!stv->is_bool()) { err = "'stream' must be a boolean"; return false; }
            out.stream = stv->bval;
        }
    }
    out.ignore_eos = body.bool_or("ignore_eos", false);
    return true;
}

static inline std::string format_anthropic_message_response(
    const std::string& msg_id,
    const std::string& model,
    const std::string& full_reasoning,
    const std::string& full_content,
    const std::vector<CompletedToolCall>& ccalls,
    const std::string& finish_reason,
    bool hit_stop_seq,
    uint32_t prompt_toks,
    uint32_t comp_toks,
    uint32_t cached_toks)
{
    std::string out;
    out.reserve(full_reasoning.size() + full_content.size() + 512u);
    out += "{\"id\":";
    append_json_str(out, msg_id);
    out += ",\"type\":\"message\",\"role\":\"assistant\",\"model\":";
    append_json_str(out, model);
    out += ",\"content\":[";

    bool first = true;
    if (!full_reasoning.empty()) {
        out += "{\"type\":\"thinking\",\"thinking\":";
        append_json_str(out, full_reasoning);
        out += ",\"signature\":";
        append_json_str(out, msg_id);
        out += "}";
        first = false;
    }
    if (!full_content.empty() || (full_reasoning.empty() && ccalls.empty())) {
        if (!first) out.push_back(',');
        out += "{\"type\":\"text\",\"text\":";
        append_json_str(out, full_content);
        out += "}";
        first = false;
    }
    for (const auto& cc : ccalls) {
        if (!first) out.push_back(',');
        first = false;
        out += "{\"type\":\"tool_use\",\"id\":";
        append_json_str(out, cc.id);
        out += ",\"name\":";
        append_json_str(out, cc.name);
        out += ",\"input\":";
        JsonValue parsed_in;
        if (!cc.arguments_json.empty() && JsonParser::parse(cc.arguments_json, parsed_in) && parsed_in.is_object()) {
            out += parsed_in.to_json(false);
        } else {
            out += "{}";
        }
        out += "}";
    }

    out += "],\"stop_reason\":";
    append_json_str(out, anthropic_stop_reason(finish_reason, !ccalls.empty(), hit_stop_seq));
    out += ",\"stop_sequence\":null,\"usage\":{\"input_tokens\":";
    append_u32(out, prompt_toks);
    out += ",\"output_tokens\":";
    append_u32(out, comp_toks);
    out += ",\"cache_creation_input_tokens\":0,\"cache_read_input_tokens\":";
    append_u32(out, cached_toks);
    out += "}}";
    return out;
}

struct AnthropicSseState {
    enum class OpenBlock : uint8_t { NONE = 0, THINKING, TEXT, TOOL };

    std::string msg_id;
    std::string model;
    bool        started = false;
    OpenBlock   open_block = OpenBlock::NONE;
    uint32_t    block_index = 0u;
    uint32_t    active_tool_idx = 0u;
    bool        hit_stop_seq = false;

    static void append_sse(std::string& out, const char* ev_name, const std::string& payload) {
        out += "event: ";
        out += ev_name;
        out += "\ndata: ";
        out += payload;
        out += "\n\n";
    }

    void ensure_started(std::string& out, uint32_t prompt_toks, uint32_t cached_toks) {
        if (started) return;
        started = true;
        std::string p;
        p.reserve(msg_id.size() + model.size() + 256u);
        p += "{\"type\":\"message_start\",\"message\":{\"id\":";
        append_json_str(p, msg_id);
        p += ",\"type\":\"message\",\"role\":\"assistant\",\"model\":";
        append_json_str(p, model);
        p += ",\"content\":[],\"stop_reason\":null,\"stop_sequence\":null,\"usage\":{\"input_tokens\":";
        append_u32(p, prompt_toks);
        p += ",\"output_tokens\":0,\"cache_creation_input_tokens\":0,\"cache_read_input_tokens\":";
        append_u32(p, cached_toks);
        p += "}}}";
        append_sse(out, "message_start", p);
    }

    void close_open_block(std::string& out) {
        if (open_block == OpenBlock::NONE) return;
        if (open_block == OpenBlock::THINKING) {
            std::string sig;
            sig += "{\"type\":\"content_block_delta\",\"index\":";
            append_u32(sig, block_index);
            sig += ",\"delta\":{\"type\":\"signature_delta\",\"signature\":";
            append_json_str(sig, msg_id);
            sig += "}}";
            append_sse(out, "content_block_delta", sig);
        }
        std::string stop;
        stop += "{\"type\":\"content_block_stop\",\"index\":";
        append_u32(stop, block_index);
        stop += "}";
        append_sse(out, "content_block_stop", stop);
        open_block = OpenBlock::NONE;
        block_index += 1u;
    }

    void emit_delta(std::string& out, const StreamDelta& d, uint32_t prompt_toks, uint32_t cached_toks) {
        if (d.hit_stop) hit_stop_seq = true;
        if (d.reasoning.empty() && d.content.empty() && d.tool_call_deltas.empty()) return;
        ensure_started(out, prompt_toks, cached_toks);

        if (!d.reasoning.empty()) {
            if (open_block != OpenBlock::THINKING) {
                close_open_block(out);
                std::string st;
                st += "{\"type\":\"content_block_start\",\"index\":";
                append_u32(st, block_index);
                st += ",\"content_block\":{\"type\":\"thinking\",\"thinking\":\"\",\"signature\":\"\"}}";
                append_sse(out, "content_block_start", st);
                open_block = OpenBlock::THINKING;
            }
            std::string dt;
            dt.reserve(d.reasoning.size() + 96u);
            dt += "{\"type\":\"content_block_delta\",\"index\":";
            append_u32(dt, block_index);
            dt += ",\"delta\":{\"type\":\"thinking_delta\",\"thinking\":";
            append_json_str(dt, d.reasoning);
            dt += "}}";
            append_sse(out, "content_block_delta", dt);
        }

        if (!d.content.empty()) {
            if (open_block != OpenBlock::TEXT) {
                close_open_block(out);
                std::string st;
                st += "{\"type\":\"content_block_start\",\"index\":";
                append_u32(st, block_index);
                st += ",\"content_block\":{\"type\":\"text\",\"text\":\"\"}}";
                append_sse(out, "content_block_start", st);
                open_block = OpenBlock::TEXT;
            }
            std::string dt;
            dt.reserve(d.content.size() + 96u);
            dt += "{\"type\":\"content_block_delta\",\"index\":";
            append_u32(dt, block_index);
            dt += ",\"delta\":{\"type\":\"text_delta\",\"text\":";
            append_json_str(dt, d.content);
            dt += "}}";
            append_sse(out, "content_block_delta", dt);
        }

        for (const auto& tcd : d.tool_call_deltas) {
            if (tcd.is_open || open_block != OpenBlock::TOOL || tcd.index != active_tool_idx) {
                close_open_block(out);
                std::string st;
                st += "{\"type\":\"content_block_start\",\"index\":";
                append_u32(st, block_index);
                st += ",\"content_block\":{\"type\":\"tool_use\",\"id\":";
                append_json_str(st, tcd.id);
                st += ",\"name\":";
                append_json_str(st, tcd.name);
                st += ",\"input\":{}}}";
                append_sse(out, "content_block_start", st);
                open_block = OpenBlock::TOOL;
                active_tool_idx = tcd.index;
            }
            if (!tcd.arguments_delta.empty()) {
                std::string dt;
                dt.reserve(tcd.arguments_delta.size() + 96u);
                dt += "{\"type\":\"content_block_delta\",\"index\":";
                append_u32(dt, block_index);
                dt += ",\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":";
                append_json_str(dt, tcd.arguments_delta);
                dt += "}}";
                append_sse(out, "content_block_delta", dt);
            }
        }
    }

    void emit_finalize(std::string& out,
                       const std::string& finish_reason,
                       bool has_tool_calls,
                       bool had_error,
                       const std::string& err_msg,
                       uint32_t prompt_toks,
                       uint32_t comp_toks,
                       uint32_t cached_toks) {
        if (had_error) {
            close_open_block(out);
            append_sse(out, "error", format_anthropic_error_json("api_error", err_msg));
            return;
        }
        ensure_started(out, prompt_toks, cached_toks);
        close_open_block(out);

        std::string md;
        md += "{\"type\":\"message_delta\",\"delta\":{\"stop_reason\":";
        append_json_str(md, anthropic_stop_reason(finish_reason, has_tool_calls, hit_stop_seq));
        md += ",\"stop_sequence\":null},\"usage\":{\"output_tokens\":";
        append_u32(md, comp_toks);
        md += "}}";
        append_sse(out, "message_delta", md);
        append_sse(out, "message_stop", "{\"type\":\"message_stop\"}");
    }
};

/* ============================================================================
 * 4. OpenAI POST /v1/responses Adapter
 * ============================================================================ */

struct ResponsesParsedRequest {
    std::string              model;
    std::string              instructions;
    std::string              previous_response_id;
    bool                     store = true;
    uint32_t                 max_output_tokens = 0u; /* Defaulted to max_ctx by parse_openai_responses_request */
    std::vector<ChatMessage> messages;
    JsonValue                jinja_msgs;
    std::vector<JsonValue>   normalized_tools;
    std::vector<std::string> tools_json;
    ToolParamSchemaMap       param_types;
    ToolPolicy               policy;
    bool                     parse_tool_calls = false;
    ChatTemplateOptions      topts{};
    uint32_t                 thinking_budget_tokens = 0u;
    std::shared_ptr<const JsonSchemaGrammar> grammar;
    bool                     allow_think_before_grammar = true;
    std::vector<std::string> stop_seqs;
    bool                     stream = false;
    bool                     ignore_eos = false;
    bool                     use_card_defaults = false;
    bool                     has_images = false;
};

static inline bool extract_responses_item_content(const JsonValue* cv,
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
    if (!cv || cv->is_null()) return true;
    if (cv->is_string()) { out_text = cv->sval; return true; }
    if (cv->is_array()) {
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
        for (const auto& part : cv->arr) {
            if (part.is_string()) {
                push_text_part(part.sval);
            } else if (part.is_object()) {
                const std::string pt = part.str_or("type");
                if (pt == "input_text" || pt == "output_text" || pt == "text" || pt == "summary_text") {
                    const JsonValue* tv = part.get("text");
                    if (!tv || !tv->is_string()) {
                        err = "Responses content part '" + pt + "' requires string 'text'";
                        return false;
                    }
                    push_text_part(tv->sval);
                } else if (pt == "input_image" || pt == "image_url" || pt == "image") {
                    if (!allow_images) {
                        err = "Image content parts are not supported in assistant messages";
                        return false;
                    }
                    std::string url;
                    if (!extract_image_url_field(part, pt != "image_url", url, err)) {
                        return false;
                    }
                    ImageSpanPayload payload{};
                    if (!prepare_image_from_data_uri(url, backend, image_count, payload, err)) {
                        return false;
                    }
                    ChatContentPart p{};
                    p.kind  = ChatContentPart::Kind::IMAGE;
                    p.image = std::move(payload);
                    parts.push_back(std::move(p));
                    has_img = true;
                } else {
                    err = "Unsupported Responses content part type: '" + pt + "'";
                    return false;
                }
            } else {
                err = "Invalid element in message 'content' array";
                return false;
            }
        }
        if (has_img) {
            out_parts = std::move(parts);
            out_has_image = true;
        }
        return true;
    }
    err = "Message 'content' must be a string or array";
    return false;
}

static inline bool parse_responses_tools_and_choice(const JsonValue& body,
                                                    ResponsesParsedRequest& out,
                                                    std::string& err) {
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
                const JsonValue* type_v = item.get("type");
                if (type_v && !type_v->is_null()) {
                    /* Codex CLI sends `namespace` groups (MCP servers / connector apps) and hosted
                     * web_search tools alongside its function tools. Skip them instead of rejecting
                     * the whole request (they are not executable here anyway). */
                    if (type_v->is_string() && (type_v->sval == "namespace" || type_v->sval == "web_search" ||
                                                type_v->sval == "web_search_preview")) {
                        continue;
                    }
                    if (!type_v->is_string() || type_v->sval != "function") {
                        err = "Only Responses tool type 'function' is supported";
                        return false;
                    }
                }
                const JsonValue* fn_src = item.get("function");
                const JsonValue* src = (fn_src && fn_src->is_object()) ? fn_src : &item;
                const JsonValue* name_v = src->get("name");
                if (!name_v || !name_v->is_string() || name_v->sval.empty()) {
                    err = "Each function tool must have a non-empty string 'name'";
                    return false;
                }
                JsonValue fn;
                fn.type = JsonValue::OBJECT;
                fn.set("name", make_jstr(name_v->sval));
                if (const JsonValue* dv = src->get("description")) {
                    if (dv->is_string()) fn.set("description", make_jstr(dv->sval));
                }
                if (const JsonValue* pv = src->get("parameters")) {
                    if (pv->is_object()) fn.set("parameters", *pv);
                }
                JsonValue norm;
                norm.type = JsonValue::OBJECT;
                norm.set("type", make_jstr("function"));
                norm.set("function", std::move(fn));
                all_tools.push_back(std::move(norm));
            }
        }
    }

    std::string choice_mode = "auto";
    std::string forced_name;
    if (const JsonValue* tc = body.get("tool_choice")) {
        if (!tc->is_null()) {
            if (tc->is_string()) {
                if (tc->sval != "auto" && tc->sval != "none" && tc->sval != "required") {
                    err = "'tool_choice' must be 'auto', 'none', or 'required'";
                    return false;
                }
                choice_mode = tc->sval;
            } else if (tc->is_object()) {
                const JsonValue* ct = tc->get("type");
                if (!ct || !ct->is_string() || ct->sval != "function") {
                    err = "'tool_choice' object must have type='function'";
                    return false;
                }
                const JsonValue* nm = tc->get("name");
                if (!nm) {
                    const JsonValue* cf = tc->get("function");
                    if (cf && cf->is_object()) nm = cf->get("name");
                }
                if (!nm || !nm->is_string() || nm->sval.empty()) {
                    err = "'tool_choice' function selector requires non-empty 'name'";
                    return false;
                }
                choice_mode = "named";
                forced_name = nm->sval;
            } else {
                err = "'tool_choice' must be a string or object";
                return false;
            }
        }
    }

    if (choice_mode == "none") {
        out.parse_tool_calls = false;
        out.policy.mode = ToolChoiceMode::NONE;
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
            if (nm && nm->is_string() && nm->sval == forced_name) filtered.push_back(t);
        }
        if (filtered.empty()) {
            err = "'tool_choice' references unknown function '" + forced_name + "'";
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
                    std::string st = infer_param_schema_type(&kv.second);
                    if (!st.empty()) pmap[kv.first] = std::move(st);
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
        out.policy.required_name = forced_name;
    } else {
        out.policy.mode = ToolChoiceMode::AUTO;
    }
    return true;
}

static inline bool parse_openai_responses_request(const JsonValue& body,
                                                  const std::string& default_model,
                                                  uint32_t max_ctx,
                                                  bool server_card_defaults,
                                                  const SparklesTokenizer* tokenizer,
                                                  const ResponseContinuationStore* cont_store,
                                                  const ToolReplayLookupFn& replay_lookup,
                                                  ResponsesParsedRequest& out,
                                                  std::string& err,
                                                  const SparklesBackend* backend = nullptr) {
    out = ResponsesParsedRequest{};
    out.jinja_msgs.type = JsonValue::ARRAY;
    out.model = body.str_or("model", default_model);
    if (out.model.empty()) out.model = default_model;

    if (!parse_sampling_preset_flag(body, server_card_defaults, out.use_card_defaults, err)) {
        return false;
    }

    if (!parse_responses_tools_and_choice(body, out, err)) {
        return false;
    }

    const size_t max_prompt_bytes = (size_t)max_ctx * 16u;
    size_t total_text_bytes = 0u;
    size_t image_count = 0u;
    for (const auto& tj : out.tools_json) {
        if (tj.size() > max_prompt_bytes - total_text_bytes) {
            err = "Tool definitions byte length exceeds context limit";
            return false;
        }
        total_text_bytes += tj.size();
    }

    /* Optional previous_response_id continuation */
    if (const JsonValue* prv = body.get("previous_response_id")) {
        if (!prv->is_null()) {
            if (!prv->is_string() || prv->sval.empty()) {
                err = "'previous_response_id' must be a non-empty string";
                return false;
            }
            out.previous_response_id = prv->sval;
            StoredResponseHistory prev{};
            if (!cont_store || !cont_store->get(out.previous_response_id, prev)) {
                err = "Unknown 'previous_response_id': '" + out.previous_response_id + "'";
                return false;
            }
            out.instructions = prev.instructions;
            out.messages = std::move(prev.messages);
            out.jinja_msgs.arr = std::move(prev.jinja_messages);
            for (const auto& m : out.messages) {
                const size_t parts_sz[3] = {
                    m.content.size(), m.reasoning_content.size(), m.tool_call_id.size()
                };
                for (size_t sz : parts_sz) {
                    if (sz > max_prompt_bytes - total_text_bytes) {
                        err = "Prompt byte length exceeds context limit";
                        return false;
                    }
                    total_text_bytes += sz;
                }
                for (const auto& p : m.parts) {
                    if (p.kind == ChatContentPart::Kind::IMAGE) {
                        ++image_count;
                        out.has_images = true;
                    }
                }
            }
            if (total_text_bytes > max_prompt_bytes) {
                err = "Prompt byte length exceeds context limit";
                return false;
            }
        }
    }

    /* Optional instructions (system message) */
    if (const JsonValue* instv = body.get("instructions")) {
        if (!instv->is_null()) {
            if (!instv->is_string()) {
                err = "'instructions' must be a string";
                return false;
            }
            out.instructions = instv->sval;
            if (!out.instructions.empty()) {
                if (out.instructions.size() > max_prompt_bytes - total_text_bytes) {
                    err = "Prompt byte length exceeds context limit";
                    return false;
                }
                total_text_bytes += out.instructions.size();
                ChatMessage sm{};
                sm.role = "system";
                sm.content = out.instructions;
                JsonValue jsm = make_jinja_message(sm);
                if (!out.messages.empty() && out.messages[0].role == "system") {
                    for (const auto& p : out.messages[0].parts) {
                        if (p.kind == ChatContentPart::Kind::IMAGE && image_count > 0u) {
                            --image_count;
                        }
                    }
                    out.messages[0] = std::move(sm);
                    if (!out.jinja_msgs.arr.empty()) out.jinja_msgs.arr[0] = std::move(jsm);
                    out.has_images = (image_count > 0u);
                } else {
                    out.messages.insert(out.messages.begin(), std::move(sm));
                    out.jinja_msgs.arr.insert(out.jinja_msgs.arr.begin(), std::move(jsm));
                }
            }
        }
    }

    /* Input (string or array of items) */
    const JsonValue* inv = body.get("input");
    if (!inv || inv->is_null()) {
        if (out.messages.empty()) {
            err = "Missing required field 'input'";
            return false;
        }
    } else if (inv->is_string()) {
        if (inv->sval.size() > max_prompt_bytes - total_text_bytes) {
            err = "Prompt byte length exceeds context limit";
            return false;
        }
        total_text_bytes += inv->sval.size();
        ChatMessage um{};
        um.role = "user";
        um.content = inv->sval;
        out.jinja_msgs.arr.push_back(make_jinja_message(um));
        out.messages.push_back(std::move(um));
    } else if (inv->is_array()) {
        for (const auto& item : inv->arr) {
            if (!item.is_object()) {
                err = "Each entry in 'input' must be an object";
                return false;
            }
            const std::string itype = item.str_or("type");
            if (itype == "function_call") {
                const JsonValue* cid = item.get("call_id");
                if (!cid) cid = item.get("id");
                const JsonValue* nm = item.get("name");
                const JsonValue* av = item.get("arguments");
                if (!nm || !nm->is_string() || nm->sval.empty()) {
                    err = "'function_call' item requires non-empty string 'name'";
                    return false;
                }
                const std::string call_id = (cid && cid->is_string()) ? cid->sval : "";
                JsonValue args_obj;
                args_obj.type = JsonValue::OBJECT;
                if (av && !av->is_null()) {
                    if (av->is_string()) {
                        std::string s = av->sval;
                        size_t a = 0; while (a < s.size() && (unsigned char)s[a] <= ' ') ++a;
                        size_t b = s.size(); while (b > a && (unsigned char)s[b - 1] <= ' ') --b;
                        if (b > a) {
                            std::string perr;
                            if (!JsonParser::parse(std::string_view(s.data() + a, b - a), args_obj, &perr) ||
                                !args_obj.is_object()) {
                                err = "'function_call.arguments' must be a valid JSON object string";
                                return false;
                            }
                        }
                    } else if (av->is_object()) {
                        args_obj = *av;
                    } else {
                        err = "'function_call.arguments' must be a string or object";
                        return false;
                    }
                }
                ChatToolCall tc{};
                if (!populate_chat_tool_call_from_obj(call_id, nm->sval, args_obj, replay_lookup,
                                                      total_text_bytes, max_prompt_bytes, tc, err)) {
                    return false;
                }
                JsonValue jtc = make_jinja_tool_call(tc.id, tc.name, args_obj);
                if (!out.messages.empty() && out.messages.back().role == "assistant") {
                    out.messages.back().tool_calls.push_back(std::move(tc));
                    JsonValue& jm = out.jinja_msgs.arr.back();
                    auto jt_it = jm.obj.find("tool_calls");
                    if (jt_it != jm.obj.end() && jt_it->second.is_array()) {
                        jt_it->second.arr.push_back(std::move(jtc));
                    } else {
                        JsonValue arr;
                        arr.type = JsonValue::ARRAY;
                        arr.arr.push_back(std::move(jtc));
                        jm.set("tool_calls", std::move(arr));
                    }
                } else {
                    ChatMessage am{};
                    am.role = "assistant";
                    am.tool_calls.push_back(std::move(tc));
                    std::vector<JsonValue> jtcs;
                    jtcs.push_back(std::move(jtc));
                    out.jinja_msgs.arr.push_back(make_jinja_message(am, &jtcs));
                    out.messages.push_back(std::move(am));
                }
            } else if (itype == "function_call_output") {
                const JsonValue* cid = item.get("call_id");
                if (!cid || !cid->is_string() || cid->sval.empty()) {
                    err = "'function_call_output' item requires non-empty string 'call_id'";
                    return false;
                }
                std::string out_text;
                if (const JsonValue* ov = item.get("output")) {
                    if (ov->is_string()) out_text = ov->sval;
                    else if (!ov->is_null()) out_text = ov->to_json(false);
                }
                if (cid->sval.size() + out_text.size() > max_prompt_bytes - total_text_bytes) {
                    err = "Prompt byte length exceeds context limit";
                    return false;
                }
                total_text_bytes += cid->sval.size() + out_text.size();
                ChatMessage tm{};
                tm.role = "tool";
                tm.tool_call_id = cid->sval;
                tm.content = std::move(out_text);
                out.jinja_msgs.arr.push_back(make_jinja_message(tm));
                out.messages.push_back(std::move(tm));
            } else if (itype == "reasoning") {
                /* Safely accept replayed reasoning items */
                std::string rtxt;
                if (const JsonValue* sv = item.get("summary")) {
                    if (sv->is_array()) {
                        for (const auto& sp : sv->arr) {
                            if (sp.is_object()) {
                                const JsonValue* tv = sp.get("text");
                                if (tv && tv->is_string()) rtxt += tv->sval;
                            }
                        }
                    }
                }
                if (!rtxt.empty()) {
                    if (rtxt.size() > max_prompt_bytes - total_text_bytes) {
                        err = "Prompt byte length exceeds context limit";
                        return false;
                    }
                    total_text_bytes += rtxt.size();
                    ChatMessage am{};
                    am.role = "assistant";
                    am.reasoning_content = std::move(rtxt);
                    am.has_reasoning = true;
                    out.jinja_msgs.arr.push_back(make_jinja_message(am));
                    out.messages.push_back(std::move(am));
                }
            } else if (itype.empty() || itype == "message") {
                const JsonValue* rv = item.get("role");
                if (!rv || !rv->is_string()) {
                    err = "Message item in 'input' requires string 'role'";
                    return false;
                }
                const std::string& role = rv->sval;
                if (role != "system" && role != "developer" && role != "user" && role != "assistant") {
                    err = "Unsupported message role in 'input': '" + role + "'";
                    return false;
                }
                std::string text;
                std::vector<ChatContentPart> parts;
                bool msg_has_image = false;
                if (!extract_responses_item_content(item.get("content"), backend, image_count,
                                                    text, parts, msg_has_image, err,
                                                    role != "assistant")) {
                    return false;
                }
                if (msg_has_image && role == "assistant") {
                    err = "Image content parts are not supported in assistant messages";
                    return false;
                }
                if (msg_has_image) out.has_images = true;
                if (text.size() > max_prompt_bytes - total_text_bytes) {
                    err = "Prompt byte length exceeds context limit";
                    return false;
                }
                total_text_bytes += text.size();
                if (role == "assistant" && !out.messages.empty() &&
                    out.messages.back().role == "assistant" &&
                    out.messages.back().content.empty() &&
                    out.messages.back().tool_calls.empty() &&
                    out.messages.back().has_reasoning) {
                    out.messages.back().content = text;
                    out.jinja_msgs.arr.back().set("content", make_jstr(text));
                } else {
                    ChatMessage cm{};
                    cm.role = role;
                    cm.content = std::move(text);
                    if (msg_has_image) cm.parts = std::move(parts);
                    out.jinja_msgs.arr.push_back(make_jinja_message(cm));
                    out.messages.push_back(std::move(cm));
                }
            } else {
                err = "Unsupported 'input' item type: '" + itype + "'";
                return false;
            }
        }
    } else {
        err = "'input' must be a string or array of items";
        return false;
    }

    if (out.messages.empty()) {
        err = "Empty 'input' conversation";
        return false;
    }

    /* max_output_tokens (or fallback max_tokens); absent => until EOS / context limit (was 512, which
     * made Codex CLI fail with `incomplete: max_output_tokens` on longer turns) */
    uint32_t mot = max_ctx;
    const JsonValue* motv = body.get("max_output_tokens");
    if (!motv || motv->is_null()) motv = body.get("max_tokens");
    if (motv && !motv->is_null()) {
        int64_t iv = 0;
        if (!motv->try_int64(iv) || iv < 0) {
            err = "'max_output_tokens' must be a non-negative integer";
            return false;
        }
        mot = (uint32_t)std::min<int64_t>(iv, (int64_t)max_ctx);
    }
    out.max_output_tokens = mot;

    /* reasoning: { effort: "none" | "off" | "low" | "medium" | "high" | "xhigh", budget_tokens?: N } */
    out.topts.tools_json = out.tools_json;
    if (const JsonValue* rv = body.get("reasoning")) {
        if (!rv->is_null()) {
            if (!rv->is_object()) {
                err = "'reasoning' must be a JSON object";
                return false;
            }
            if (const JsonValue* ev = rv->get("effort")) {
                if (!ev->is_null()) {
                    if (!ev->is_string()) {
                        err = "'reasoning.effort' must be a string";
                        return false;
                    }
                    if (ev->sval == "none" || ev->sval == "off") {
                        out.topts.enable_thinking = 0;
                        out.topts.reasoning_effort.clear();
                    } else if (ev->sval == "low" || ev->sval == "medium" ||
                               ev->sval == "high" || ev->sval == "xhigh") {
                        out.topts.enable_thinking = 1;
                        if (tokenizer && tokenizer->is_valid_reasoning_effort(ev->sval)) {
                            out.topts.reasoning_effort = ev->sval;
                        }
                    } else {
                        err = "'reasoning.effort' must be 'none', 'off', 'low', 'medium', 'high', or 'xhigh'";
                        return false;
                    }
                }
            }
            if (const JsonValue* bv = rv->get("budget_tokens")) {
                if (!bv->is_null()) {
                    int64_t bval = 0;
                    if (!bv->try_int64(bval) || bval <= 0) {
                        err = "'reasoning.budget_tokens' must be a positive integer";
                        return false;
                    }
                    if (out.topts.enable_thinking == 0) {
                        err = "Conflicting 'reasoning.effort' and 'reasoning.budget_tokens' settings";
                        return false;
                    }
                    out.topts.enable_thinking = 1;
                    out.thinking_budget_tokens = (uint32_t)std::min<int64_t>(bval, (int64_t)max_ctx);
                }
            }
        }
    }

    out.allow_think_before_grammar = (out.topts.enable_thinking != 0);

    /* Optional structured outputs: text.format = { type: "text" | "json_object" | "json_schema", ... } */
    if (const JsonValue* text_v = body.get("text")) {
        if (!text_v->is_null()) {
            if (!text_v->is_object()) {
                err = "'text' must be a JSON object";
                return false;
            }
            if (const JsonValue* fmt_v = text_v->get("format")) {
                if (!parse_and_compile_response_format(
                        fmt_v, /*flat_responses_api=*/true,
                        out.grammar, out.topts.response_format_json_schema, err)) {
                    return false;
                }
            }
        }
    }

    if (const JsonValue* sv = body.get("store")) {
        if (!sv->is_null()) {
            if (!sv->is_bool()) { err = "'store' must be a boolean"; return false; }
            out.store = sv->bval;
        }
    }
    if (const JsonValue* stv = body.get("stream")) {
        if (!stv->is_null()) {
            if (!stv->is_bool()) { err = "'stream' must be a boolean"; return false; }
            out.stream = stv->bval;
        }
    }
    if (const JsonValue* st = body.get("stop")) {
        if (!st->is_null()) {
            if (st->is_string()) {
                if (!st->sval.empty()) out.stop_seqs.push_back(st->sval);
            } else if (st->is_array()) {
                if (st->arr.size() > 16u) { err = "'stop' supports at most 16 sequences"; return false; }
                for (const auto& s : st->arr) {
                    if (!s.is_string()) { err = "each entry in 'stop' must be a string"; return false; }
                    if (!s.sval.empty()) out.stop_seqs.push_back(s.sval);
                }
            } else {
                err = "'stop' must be a string or array of strings";
                return false;
            }
        }
    }
    out.ignore_eos = body.bool_or("ignore_eos", false);
    return true;
}

static inline StoredResponseHistory build_stored_response_history(
    const std::string& resp_id,
    const std::string& model,
    const std::string& instructions,
    const std::vector<ChatMessage>& base_messages,
    const std::vector<JsonValue>& base_jinja_msgs,
    const std::string& full_reasoning,
    const std::string& full_content,
    const std::vector<CompletedToolCall>& ccalls)
{
    StoredResponseHistory h{};
    h.response_id    = resp_id;
    h.model          = model;
    h.instructions   = instructions;
    h.messages       = base_messages;
    h.jinja_messages = base_jinja_msgs;

    ChatMessage am{};
    am.role = "assistant";
    am.content = full_content;
    if (!full_reasoning.empty()) {
        am.reasoning_content = full_reasoning;
        am.has_reasoning = true;
    }
    std::vector<JsonValue> jinja_tcs;
    for (const auto& cc : ccalls) {
        ChatToolCall tc{};
        tc.id = cc.id;
        tc.name = cc.name;
        tc.raw_xml_override = cc.raw_xml_body;
        JsonValue args_obj;
        args_obj.type = JsonValue::OBJECT;
        if (!cc.arguments_json.empty() && JsonParser::parse(cc.arguments_json, args_obj) && args_obj.is_object()) {
            for (const auto& k : args_obj.obj_keys) {
                auto it = args_obj.obj.find(k);
                if (it == args_obj.obj.end()) continue;
                tc.arguments.emplace_back(k, it->second.is_string() ? it->second.sval : it->second.to_json(true));
            }
        }
        jinja_tcs.push_back(make_jinja_tool_call(tc.id, tc.name, args_obj));
        am.tool_calls.push_back(std::move(tc));
    }
    h.jinja_messages.push_back(make_jinja_message(am, &jinja_tcs));
    h.messages.push_back(std::move(am));
    return h;
}

static inline const char* responses_status_str(const std::string& finish_reason, bool had_error) {
    if (had_error) return "failed";
    if (finish_reason == "length") return "incomplete";
    return "completed";
}

static inline void append_responses_usage(std::string& out,
                                          uint32_t prompt_toks,
                                          uint32_t comp_toks,
                                          uint32_t cached_toks,
                                          uint32_t reasoning_toks = 0u) {
    const uint32_t clamped_reasoning = std::min(reasoning_toks, comp_toks);
    out += "{\"input_tokens\":";
    append_u32(out, prompt_toks);
    out += ",\"input_tokens_details\":{\"cached_tokens\":";
    append_u32(out, cached_toks);
    out += "},\"output_tokens\":";
    append_u32(out, comp_toks);
    out += ",\"output_tokens_details\":{\"reasoning_tokens\":";
    append_u32(out, clamped_reasoning);
    out += "},\"total_tokens\":";
    append_u32(out, prompt_toks + comp_toks);
    out += "}";
}

static inline std::string format_openai_responses_response(
    const std::string& resp_id,
    const std::string& model,
    int64_t created_at,
    const std::string& previous_response_id,
    const std::string& full_reasoning,
    const std::string& full_content,
    const std::vector<CompletedToolCall>& ccalls,
    const std::string& finish_reason,
    bool had_error,
    uint32_t prompt_toks,
    uint32_t comp_toks,
    uint32_t cached_toks,
    uint32_t reasoning_toks = 0u)
{
    const char* status = responses_status_str(finish_reason, had_error);
    const char* item_status = (finish_reason == "length" || had_error) ? "incomplete" : "completed";

    std::string out;
    out.reserve(full_reasoning.size() + full_content.size() + 768u);
    out += "{\"id\":";
    append_json_str(out, resp_id);
    out += ",\"object\":\"response\",\"created_at\":";
    append_i64(out, created_at);
    out += ",\"status\":";
    append_json_str(out, status);
    out += ",\"model\":";
    append_json_str(out, model);
    out += ",\"previous_response_id\":";
    if (previous_response_id.empty()) out += "null";
    else append_json_str(out, previous_response_id);
    if (finish_reason == "length" && !had_error) {
        out += ",\"incomplete_details\":{\"reason\":\"max_output_tokens\"}";
    }
    out += ",\"output\":[";

    bool first = true;
    if (!full_reasoning.empty()) {
        out += "{\"id\":";
        append_json_str(out, "rs_" + resp_id);
        out += ",\"type\":\"reasoning\",\"status\":";
        append_json_str(out, item_status);
        out += ",\"summary\":[{\"type\":\"summary_text\",\"text\":";
        append_json_str(out, full_reasoning);
        out += "}]}";
        first = false;
    }
    if (!full_content.empty() || ccalls.empty()) {
        if (!first) out.push_back(',');
        first = false;
        out += "{\"id\":";
        append_json_str(out, "msg_" + resp_id);
        out += ",\"type\":\"message\",\"status\":";
        append_json_str(out, item_status);
        out += ",\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":";
        append_json_str(out, full_content);
        out += ",\"annotations\":[]}]}";
    }
    for (size_t i = 0u; i < ccalls.size(); ++i) {
        const auto& cc = ccalls[i];
        if (!first) out.push_back(',');
        first = false;
        out += "{\"id\":";
        append_json_str(out, "fc_" + resp_id + "_" + std::to_string(i));
        out += ",\"type\":\"function_call\",\"status\":";
        append_json_str(out, item_status);
        out += ",\"call_id\":";
        append_json_str(out, cc.id);
        out += ",\"name\":";
        append_json_str(out, cc.name);
        out += ",\"arguments\":";
        append_json_str(out, cc.arguments_json.empty() ? "{}" : cc.arguments_json);
        out += "}";
    }
    out += "],\"output_text\":";
    append_json_str(out, full_content);
    out += ",\"usage\":";
    append_responses_usage(out, prompt_toks, comp_toks, cached_toks, reasoning_toks);
    out += "}";
    return out;
}

struct ResponsesSseState {
    std::string resp_id;
    std::string model;
    int64_t     created_at = 0;
    std::string previous_response_id;
    bool        store = true;
    std::string instructions;
    std::vector<ChatMessage> base_messages;
    std::vector<JsonValue>   base_jinja_msgs;
    ResponseContinuationStore* cont_store = nullptr;

    uint32_t    seq_num = 0u;
    bool        created_emitted = false;
    uint32_t    next_output_index = 0u;

    bool        reasoning_open = false;
    bool        reasoning_emitted = false;
    uint32_t    reasoning_index = 0u;
    std::string reasoning_text;

    bool        msg_open = false;
    bool        msg_emitted = false;
    uint32_t    msg_index = 0u;
    std::string msg_text;

    bool        fc_open = false;
    uint32_t    fc_output_index = 0u;
    uint32_t    fc_tool_idx = 0u;
    std::string fc_item_id;
    std::string fc_call_id;
    std::string fc_name;
    std::string fc_args;

    void append_event(std::string& out, const char* ev_name, const std::string& json_without_closing_brace) {
        out += "event: ";
        out += ev_name;
        out += "\ndata: ";
        out += json_without_closing_brace;
        out += ",\"sequence_number\":";
        append_u32(out, seq_num++);
        out += "}\n\n";
    }

    void ensure_created(std::string& out) {
        if (created_emitted) return;
        created_emitted = true;
        std::string p;
        p.reserve(resp_id.size() + model.size() + 256u);
        p += "{\"type\":\"response.created\",\"response\":{\"id\":";
        append_json_str(p, resp_id);
        p += ",\"object\":\"response\",\"created_at\":";
        append_i64(p, created_at);
        p += ",\"status\":\"in_progress\",\"model\":";
        append_json_str(p, model);
        p += ",\"previous_response_id\":";
        if (previous_response_id.empty()) p += "null";
        else append_json_str(p, previous_response_id);
        p += ",\"output\":[]}";
        append_event(out, "response.created", p);
    }

    void close_reasoning(std::string& out, const char* item_status) {
        if (!reasoning_open) return;
        reasoning_open = false;
        const std::string rid = "rs_" + resp_id;
        {
            std::string p;
            p += "{\"type\":\"response.reasoning_summary_text.done\",\"item_id\":";
            append_json_str(p, rid);
            p += ",\"output_index\":";
            append_u32(p, reasoning_index);
            p += ",\"summary_index\":0,\"text\":";
            append_json_str(p, reasoning_text);
            append_event(out, "response.reasoning_summary_text.done", p);
        }
        {
            std::string p;
            p += "{\"type\":\"response.reasoning_summary_part.done\",\"item_id\":";
            append_json_str(p, rid);
            p += ",\"output_index\":";
            append_u32(p, reasoning_index);
            p += ",\"summary_index\":0,\"part\":{\"type\":\"summary_text\",\"text\":";
            append_json_str(p, reasoning_text);
            p += "}";
            append_event(out, "response.reasoning_summary_part.done", p);
        }
        {
            std::string p;
            p += "{\"type\":\"response.output_item.done\",\"output_index\":";
            append_u32(p, reasoning_index);
            p += ",\"item\":{\"id\":";
            append_json_str(p, rid);
            p += ",\"type\":\"reasoning\",\"status\":";
            append_json_str(p, item_status);
            p += ",\"summary\":[{\"type\":\"summary_text\",\"text\":";
            append_json_str(p, reasoning_text);
            p += "}]}";
            append_event(out, "response.output_item.done", p);
        }
    }

    void close_message(std::string& out, const char* item_status) {
        if (!msg_open) return;
        msg_open = false;
        const std::string mid = "msg_" + resp_id;
        {
            std::string p;
            p += "{\"type\":\"response.output_text.done\",\"item_id\":";
            append_json_str(p, mid);
            p += ",\"output_index\":";
            append_u32(p, msg_index);
            p += ",\"content_index\":0,\"text\":";
            append_json_str(p, msg_text);
            append_event(out, "response.output_text.done", p);
        }
        {
            std::string p;
            p += "{\"type\":\"response.content_part.done\",\"item_id\":";
            append_json_str(p, mid);
            p += ",\"output_index\":";
            append_u32(p, msg_index);
            p += ",\"content_index\":0,\"part\":{\"type\":\"output_text\",\"text\":";
            append_json_str(p, msg_text);
            p += ",\"annotations\":[]}";
            append_event(out, "response.content_part.done", p);
        }
        {
            std::string p;
            p += "{\"type\":\"response.output_item.done\",\"output_index\":";
            append_u32(p, msg_index);
            p += ",\"item\":{\"id\":";
            append_json_str(p, mid);
            p += ",\"type\":\"message\",\"status\":";
            append_json_str(p, item_status);
            p += ",\"role\":\"assistant\",\"content\":[{\"type\":\"output_text\",\"text\":";
            append_json_str(p, msg_text);
            p += ",\"annotations\":[]}]}";
            append_event(out, "response.output_item.done", p);
        }
    }

    void close_fc(std::string& out, const char* item_status) {
        if (!fc_open) return;
        fc_open = false;
        const std::string final_args = fc_args.empty() ? "{}" : fc_args;
        {
            std::string p;
            p += "{\"type\":\"response.function_call_arguments.done\",\"item_id\":";
            append_json_str(p, fc_item_id);
            p += ",\"output_index\":";
            append_u32(p, fc_output_index);
            p += ",\"name\":";
            append_json_str(p, fc_name);
            p += ",\"arguments\":";
            append_json_str(p, final_args);
            append_event(out, "response.function_call_arguments.done", p);
        }
        {
            std::string p;
            p += "{\"type\":\"response.output_item.done\",\"output_index\":";
            append_u32(p, fc_output_index);
            p += ",\"item\":{\"id\":";
            append_json_str(p, fc_item_id);
            p += ",\"type\":\"function_call\",\"status\":";
            append_json_str(p, item_status);
            p += ",\"call_id\":";
            append_json_str(p, fc_call_id);
            p += ",\"name\":";
            append_json_str(p, fc_name);
            p += ",\"arguments\":";
            append_json_str(p, final_args);
            p += "}";
            append_event(out, "response.output_item.done", p);
        }
    }

    void emit_delta(std::string& out, const StreamDelta& d) {
        if (d.reasoning.empty() && d.content.empty() && d.tool_call_deltas.empty()) return;
        ensure_created(out);

        if (!d.reasoning.empty()) {
            if (!reasoning_open) {
                close_message(out, "completed");
                close_fc(out, "completed");
                reasoning_index = next_output_index++;
                reasoning_open = true;
                reasoning_emitted = true;
                const std::string rid = "rs_" + resp_id;
                {
                    std::string p;
                    p += "{\"type\":\"response.output_item.added\",\"output_index\":";
                    append_u32(p, reasoning_index);
                    p += ",\"item\":{\"id\":";
                    append_json_str(p, rid);
                    p += ",\"type\":\"reasoning\",\"status\":\"in_progress\",\"summary\":[]}";
                    append_event(out, "response.output_item.added", p);
                }
                {
                    std::string p;
                    p += "{\"type\":\"response.reasoning_summary_part.added\",\"item_id\":";
                    append_json_str(p, rid);
                    p += ",\"output_index\":";
                    append_u32(p, reasoning_index);
                    p += ",\"summary_index\":0,\"part\":{\"type\":\"summary_text\",\"text\":\"\"}";
                    append_event(out, "response.reasoning_summary_part.added", p);
                }
            }
            reasoning_text += d.reasoning;
            std::string p;
            p.reserve(d.reasoning.size() + 128u);
            p += "{\"type\":\"response.reasoning_summary_text.delta\",\"item_id\":";
            append_json_str(p, "rs_" + resp_id);
            p += ",\"output_index\":";
            append_u32(p, reasoning_index);
            p += ",\"summary_index\":0,\"delta\":";
            append_json_str(p, d.reasoning);
            append_event(out, "response.reasoning_summary_text.delta", p);
        }

        if (!d.content.empty()) {
            if (!msg_open) {
                close_reasoning(out, "completed");
                close_fc(out, "completed");
                msg_index = next_output_index++;
                msg_open = true;
                msg_emitted = true;
                const std::string mid = "msg_" + resp_id;
                {
                    std::string p;
                    p += "{\"type\":\"response.output_item.added\",\"output_index\":";
                    append_u32(p, msg_index);
                    p += ",\"item\":{\"id\":";
                    append_json_str(p, mid);
                    p += ",\"type\":\"message\",\"status\":\"in_progress\",\"role\":\"assistant\",\"content\":[]}";
                    append_event(out, "response.output_item.added", p);
                }
                {
                    std::string p;
                    p += "{\"type\":\"response.content_part.added\",\"item_id\":";
                    append_json_str(p, mid);
                    p += ",\"output_index\":";
                    append_u32(p, msg_index);
                    p += ",\"content_index\":0,\"part\":{\"type\":\"output_text\",\"text\":\"\",\"annotations\":[]}";
                    append_event(out, "response.content_part.added", p);
                }
            }
            msg_text += d.content;
            std::string p;
            p.reserve(d.content.size() + 128u);
            p += "{\"type\":\"response.output_text.delta\",\"item_id\":";
            append_json_str(p, "msg_" + resp_id);
            p += ",\"output_index\":";
            append_u32(p, msg_index);
            p += ",\"content_index\":0,\"delta\":";
            append_json_str(p, d.content);
            append_event(out, "response.output_text.delta", p);
        }

        for (const auto& tcd : d.tool_call_deltas) {
            if (tcd.is_open || !fc_open || tcd.index != fc_tool_idx) {
                close_reasoning(out, "completed");
                close_message(out, "completed");
                close_fc(out, "completed");
                fc_open = true;
                fc_output_index = next_output_index++;
                fc_tool_idx = tcd.index;
                fc_item_id = "fc_" + resp_id + "_" + std::to_string(tcd.index);
                fc_call_id = tcd.id;
                fc_name    = tcd.name;
                fc_args.clear();
                std::string p;
                p += "{\"type\":\"response.output_item.added\",\"output_index\":";
                append_u32(p, fc_output_index);
                p += ",\"item\":{\"id\":";
                append_json_str(p, fc_item_id);
                p += ",\"type\":\"function_call\",\"status\":\"in_progress\",\"call_id\":";
                append_json_str(p, fc_call_id);
                p += ",\"name\":";
                append_json_str(p, fc_name);
                p += ",\"arguments\":\"\"}";
                append_event(out, "response.output_item.added", p);
            }
            if (!tcd.arguments_delta.empty()) {
                fc_args += tcd.arguments_delta;
                std::string p;
                p.reserve(tcd.arguments_delta.size() + 128u);
                p += "{\"type\":\"response.function_call_arguments.delta\",\"item_id\":";
                append_json_str(p, fc_item_id);
                p += ",\"output_index\":";
                append_u32(p, fc_output_index);
                p += ",\"delta\":";
                append_json_str(p, tcd.arguments_delta);
                append_event(out, "response.function_call_arguments.delta", p);
            }
        }
    }

    void emit_finalize(std::string& out,
                       const std::vector<CompletedToolCall>& ccalls,
                       const std::string& finish_reason,
                       bool had_error,
                       const std::string& err_msg,
                       uint32_t prompt_toks,
                       uint32_t comp_toks,
                       uint32_t cached_toks,
                       uint32_t reasoning_toks = 0u) {
        ensure_created(out);
        const char* item_status = (finish_reason == "length" || had_error) ? "incomplete" : "completed";
        close_reasoning(out, item_status);
        close_message(out, item_status);
        close_fc(out, item_status);

        if (store && !had_error && cont_store) {
            cont_store->put(build_stored_response_history(
                resp_id, model, instructions, base_messages, base_jinja_msgs,
                reasoning_text, msg_text, ccalls));
        }

        const char* ev_type = had_error ? "response.failed"
                              : (finish_reason == "length" ? "response.incomplete" : "response.completed");
        std::string resp_obj = format_openai_responses_response(
            resp_id, model, created_at, previous_response_id,
            reasoning_text, msg_text, ccalls, finish_reason, had_error,
            prompt_toks, comp_toks, cached_toks, reasoning_toks);

        std::string p;
        p.reserve(resp_obj.size() + 128u);
        p += "{\"type\":";
        append_json_str(p, ev_type);
        p += ",\"response\":";
        if (had_error && !resp_obj.empty() && resp_obj.back() == '}') {
            p.append(resp_obj.data(), resp_obj.size() - 1u);
            p += ",\"error\":{\"code\":\"server_error\",\"message\":";
            append_json_str(p, err_msg);
            p += "}}";
        } else {
            p += resp_obj;
        }
        append_event(out, ev_type, p);
    }
};

/* ============================================================================
 * 5. Google Gemini /v1beta/models/{model}:{method} Adapter
 *    Stateless subset: :generateContent, :streamGenerateContent, :countTokens
 * ============================================================================ */

static inline std::string format_gemini_error_json(int http_code,
                                                   const std::string& status,
                                                   const std::string& message) {
    std::string out;
    out.reserve(message.size() + status.size() + 64u);
    out += "{\"error\":{\"code\":";
    out += std::to_string(http_code);
    out += ",\"message\":";
    append_json_str(out, message);
    out += ",\"status\":";
    append_json_str(out, status);
    out += "}}";
    return out;
}

static inline const char* gemini_finish_reason(const std::string& finish_reason,
                                               bool /*hit_stop_seq*/) {
    if (finish_reason == "length") return "MAX_TOKENS";
    if (finish_reason == "content_filter" || finish_reason == "safety") return "SAFETY";
    /* In Gemini API, normal completion, stop sequences, and functionCall turns all use STOP. */
    return "STOP";
}

static inline bool match_gemini_model_route(std::string_view path,
                                            std::string& out_model,
                                            std::string& out_method) {
    static constexpr std::string_view kPrefix = "/v1beta/models/";
    if (path.size() <= kPrefix.size() || path.substr(0, kPrefix.size()) != kPrefix) {
        return false;
    }
    const std::string_view tail = path.substr(kPrefix.size());
    const size_t colon = tail.rfind(':');
    if (colon == std::string_view::npos || colon == 0u || colon + 1u >= tail.size()) {
        return false;
    }
    const std::string_view model = tail.substr(0, colon);
    const std::string_view method = tail.substr(colon + 1u);
    if (model.find('/') != std::string_view::npos) return false;
    if (method != "generateContent" &&
        method != "streamGenerateContent" &&
        method != "countTokens") {
        return false;
    }
    out_model.assign(model.data(), model.size());
    out_method.assign(method.data(), method.size());
    return true;
}

static inline bool gemini_query_has_param(std::string_view query, std::string_view target) {
    size_t pos = 0u;
    while (pos < query.size()) {
        const size_t amp = query.find('&', pos);
        const std::string_view pair = (amp == std::string_view::npos)
            ? query.substr(pos)
            : query.substr(pos, amp - pos);
        const size_t eq = pair.find('=');
        const std::string_view name = (eq == std::string_view::npos) ? pair : pair.substr(0, eq);
        if (name.size() == target.size()) {
            bool match = true;
            for (size_t i = 0u; i < name.size(); ++i) {
                char a = name[i];
                char b = target[i];
                if (a >= 'A' && a <= 'Z') a = (char)(a + ('a' - 'A'));
                if (b >= 'A' && b <= 'Z') b = (char)(b + ('a' - 'A'));
                if (a != b) { match = false; break; }
            }
            if (match) return true;
        }
        if (amp == std::string_view::npos) break;
        pos = amp + 1u;
    }
    return false;
}

static inline bool gemini_has_forbidden_query_key(std::string_view query) {
    return gemini_query_has_param(query, "key") ||
           gemini_query_has_param(query, "api_key");
}

static inline void normalize_gemini_schema(JsonValue& schema) {
    if (schema.is_array()) {
        for (auto& item : schema.arr) normalize_gemini_schema(item);
        return;
    }
    if (!schema.is_object()) return;

    if (JsonValue* tv = const_cast<JsonValue*>(schema.get("type"))) {
        if (tv->is_string()) {
            if (tv->sval == "OBJECT") tv->sval = "object";
            else if (tv->sval == "STRING") tv->sval = "string";
            else if (tv->sval == "ARRAY") tv->sval = "array";
            else if (tv->sval == "INTEGER") tv->sval = "integer";
            else if (tv->sval == "NUMBER") tv->sval = "number";
            else if (tv->sval == "BOOLEAN") tv->sval = "boolean";
            else if (tv->sval == "NULL") tv->sval = "null";
        } else if (tv->is_array()) {
            for (auto& entry : tv->arr) {
                if (!entry.is_string()) continue;
                if (entry.sval == "OBJECT") entry.sval = "object";
                else if (entry.sval == "STRING") entry.sval = "string";
                else if (entry.sval == "ARRAY") entry.sval = "array";
                else if (entry.sval == "INTEGER") entry.sval = "integer";
                else if (entry.sval == "NUMBER") entry.sval = "number";
                else if (entry.sval == "BOOLEAN") entry.sval = "boolean";
                else if (entry.sval == "NULL") entry.sval = "null";
            }
        }
    }

    for (auto& kv : schema.obj) {
        if (kv.first == "properties" || kv.first == "$defs" || kv.first == "definitions") {
            if (kv.second.is_object()) {
                for (auto& sub : kv.second.obj) normalize_gemini_schema(sub.second);
            }
        } else if (kv.first == "items" || kv.first == "additionalProperties" ||
                   kv.first == "anyOf" || kv.first == "oneOf" || kv.first == "allOf") {
            normalize_gemini_schema(kv.second);
        }
    }
}

struct GeminiParsedRequest {
    std::string                              model;
    uint32_t                                 max_tokens = 4096u;
    std::vector<ChatMessage>                 messages;
    JsonValue                                jinja_msgs;
    std::vector<JsonValue>                   normalized_tools;
    std::vector<std::string>                 tools_json;
    ToolParamSchemaMap                       param_types;
    ToolPolicy                               policy;
    bool                                     parse_tool_calls = false;
    ChatTemplateOptions                      topts{};
    uint32_t                                 thinking_budget_tokens = 0u;
    std::vector<std::string>                 stop_seqs;
    bool                                     stream = false;
    bool                                     has_temperature = false;
    float                                    temperature = 0.0f;
    bool                                     has_top_p = false;
    float                                    top_p = 1.0f;
    bool                                     has_presence_penalty = false;
    float                                    presence_penalty = 0.0f;
    bool                                     has_images = false;
    std::shared_ptr<const JsonSchemaGrammar> grammar;
};

static inline bool parse_gemini_tools(const JsonValue& body,
                                      GeminiParsedRequest& out,
                                      std::string& err) {
    const JsonValue* tv = body.get("tools");
    if (!tv || tv->is_null()) return true;
    if (!tv->is_array()) {
        err = "'tools' must be an array";
        return false;
    }

    for (const auto& entry : tv->arr) {
        if (!entry.is_object()) {
            err = "Each entry in 'tools' must be an object";
            return false;
        }
        const JsonValue* decls = entry.get("functionDeclarations");
        if (!decls || decls->is_null()) continue;
        if (!decls->is_array()) {
            err = "'tools[].functionDeclarations' must be an array";
            return false;
        }
        for (const auto& decl : decls->arr) {
            if (!decl.is_object()) {
                err = "Each entry in 'functionDeclarations' must be an object";
                return false;
            }
            const JsonValue* name_v = decl.get("name");
            if (!name_v || !name_v->is_string() || name_v->sval.empty()) {
                err = "Each functionDeclaration requires a non-empty string 'name'";
                return false;
            }
            const JsonValue* desc_v = decl.get("description");
            const JsonValue* raw_schema = decl.get("parametersJsonSchema");
            if (!raw_schema || raw_schema->is_null()) {
                raw_schema = decl.get("parameters");
            }

            JsonValue fn;
            fn.type = JsonValue::OBJECT;
            fn.set("name", make_jstr(name_v->sval));
            if (desc_v && desc_v->is_string()) {
                fn.set("description", make_jstr(desc_v->sval));
            }
            if (raw_schema && raw_schema->is_object()) {
                JsonValue norm_schema = *raw_schema;
                normalize_gemini_schema(norm_schema);
                fn.set("parameters", std::move(norm_schema));
            } else {
                JsonValue empty_schema;
                empty_schema.type = JsonValue::OBJECT;
                empty_schema.set("type", make_jstr("object"));
                fn.set("parameters", std::move(empty_schema));
            }

            JsonValue norm;
            norm.type = JsonValue::OBJECT;
            norm.set("type", make_jstr("function"));
            norm.set("function", std::move(fn));
            out.normalized_tools.push_back(std::move(norm));
        }
    }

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
                    std::string st = infer_param_schema_type(&kv.second);
                    if (!st.empty()) pmap[kv.first] = std::move(st);
                }
            }
        }
    }
    out.parse_tool_calls = !out.normalized_tools.empty();
    out.policy.mode = out.parse_tool_calls ? ToolChoiceMode::AUTO : ToolChoiceMode::NONE;
    out.topts.tools_json = out.tools_json;

    /* Optional toolConfig.functionCallingConfig.mode */
    if (const JsonValue* tc = body.get("toolConfig")) {
        if (tc->is_object()) {
            if (const JsonValue* fcc = tc->get("functionCallingConfig")) {
                if (fcc->is_object()) {
                    const std::string mode = fcc->str_or("mode", "");
                    if (mode == "NONE") {
                        out.parse_tool_calls = false;
                        out.policy.mode = ToolChoiceMode::NONE;
                    } else if (mode == "ANY" && out.parse_tool_calls) {
                        out.policy.mode = ToolChoiceMode::REQUIRED;
                        if (const JsonValue* allowed = fcc->get("allowedFunctionNames")) {
                            if (allowed->is_array() && allowed->arr.size() == 1u &&
                                allowed->arr[0].is_string() && !allowed->arr[0].sval.empty()) {
                                out.policy.mode = ToolChoiceMode::NAMED;
                                out.policy.required_name = allowed->arr[0].sval;
                            }
                        }
                    }
                }
            }
        }
    }
    return true;
}

static inline bool parse_gemini_generate_request(const JsonValue& body,
                                                 const std::string& default_model,
                                                 uint32_t max_ctx,
                                                 bool stream,
                                                 const ToolReplayLookupFn& replay_lookup,
                                                 GeminiParsedRequest& out,
                                                 std::string& err,
                                                 const SparklesBackend* backend = nullptr) {
    out = GeminiParsedRequest{};
    out.jinja_msgs.type = JsonValue::ARRAY;
    out.model = default_model;
    out.stream = stream;
    out.max_tokens = std::min<uint32_t>(4096u, max_ctx > 0u ? max_ctx : 4096u);

    if (!parse_gemini_tools(body, out, err)) {
        return false;
    }

    const size_t max_prompt_bytes = (size_t)std::max<uint32_t>(1u, max_ctx) * 16u;
    size_t total_text_bytes = 0u;
    size_t image_count = 0u;
    for (const auto& tj : out.tools_json) total_text_bytes += tj.size();
    if (total_text_bytes > max_prompt_bytes) {
        err = "Tool definitions byte length exceeds context limit";
        return false;
    }

    /* systemInstruction */
    if (const JsonValue* si = body.get("systemInstruction")) {
        if (!si->is_null()) {
            if (!si->is_object()) {
                err = "'systemInstruction' must be a JSON object";
                return false;
            }
            std::string sys_text;
            if (const JsonValue* parts = si->get("parts")) {
                if (!parts->is_array()) {
                    err = "'systemInstruction.parts' must be an array";
                    return false;
                }
                for (const auto& p : parts->arr) {
                    if (!p.is_object()) continue;
                    const JsonValue* tv = p.get("text");
                    if (tv && tv->is_string()) {
                        if (!sys_text.empty()) sys_text.push_back('\n');
                        sys_text += tv->sval;
                    }
                }
            }
            if (!sys_text.empty()) {
                total_text_bytes += sys_text.size();
                if (total_text_bytes > max_prompt_bytes) {
                    err = "Prompt byte length exceeds context limit";
                    return false;
                }
                ChatMessage sm{};
                sm.role = "system";
                sm.content = std::move(sys_text);
                out.jinja_msgs.arr.push_back(make_jinja_message(sm));
                out.messages.push_back(std::move(sm));
            }
        }
    }

    /* generationConfig */
    if (const JsonValue* gc = body.get("generationConfig")) {
        if (!gc->is_null()) {
            if (!gc->is_object()) {
                err = "'generationConfig' must be a JSON object";
                return false;
            }
            if (const JsonValue* mtv = gc->get("maxOutputTokens")) {
                if (!mtv->is_null()) {
                    int64_t mt_i64 = 0;
                    if (!mtv->try_int64(mt_i64) || mt_i64 <= 0) {
                        err = "'generationConfig.maxOutputTokens' must be a positive integer";
                        return false;
                    }
                    out.max_tokens = (uint32_t)std::min<int64_t>(mt_i64, (int64_t)std::max<uint32_t>(1u, max_ctx));
                }
            }
            if (const JsonValue* temp_v = gc->get("temperature")) {
                if (!temp_v->is_null()) {
                    double dv = 0.0;
                    if (!temp_v->try_double(dv) || !std::isfinite(dv) || dv < 0.0) {
                        err = "'generationConfig.temperature' must be a non-negative number";
                        return false;
                    }
                    out.has_temperature = true;
                    out.temperature = (float)dv;
                }
            }
            if (const JsonValue* tp_v = gc->get("topP")) {
                if (!tp_v->is_null()) {
                    double dv = 0.0;
                    if (!tp_v->try_double(dv) || !std::isfinite(dv) || dv <= 0.0 || dv > 1.0) {
                        err = "'generationConfig.topP' must be in (0, 1]";
                        return false;
                    }
                    out.has_top_p = true;
                    out.top_p = (float)dv;
                }
            }
            if (const JsonValue* pp_v = gc->get("presencePenalty")) {
                if (!pp_v->is_null()) {
                    double dv = 0.0;
                    if (!pp_v->try_double(dv) || !std::isfinite(dv) || dv < -2.0 || dv > 2.0) {
                        err = "'generationConfig.presencePenalty' must be in [-2, 2]";
                        return false;
                    }
                    out.has_presence_penalty = true;
                    out.presence_penalty = (float)dv;
                }
            }
            if (const JsonValue* ss_v = gc->get("stopSequences")) {
                if (!ss_v->is_null()) {
                    if (!ss_v->is_array()) {
                        err = "'generationConfig.stopSequences' must be an array";
                        return false;
                    }
                    for (const auto& s : ss_v->arr) {
                        if (!s.is_string() || s.sval.empty()) {
                            err = "'generationConfig.stopSequences' entries must be non-empty strings";
                            return false;
                        }
                        if (out.stop_seqs.size() < 16u) out.stop_seqs.push_back(s.sval);
                    }
                }
            }
            if (const JsonValue* tc_v = gc->get("thinkingConfig")) {
                if (!tc_v->is_null()) {
                    if (!tc_v->is_object()) {
                        err = "'generationConfig.thinkingConfig' must be an object";
                        return false;
                    }
                    bool budget_set = false;
                    int64_t budget_val = 0;
                    if (const JsonValue* bv = tc_v->get("thinkingBudget")) {
                        if (!bv->is_null()) {
                            if (!bv->try_int64(budget_val) || budget_val < -1) {
                                err = "'thinkingConfig.thinkingBudget' must be >= -1";
                                return false;
                            }
                            budget_set = true;
                        }
                    }
                    const JsonValue* inc_v = tc_v->get("includeThoughts");
                    const JsonValue* lvl_v = tc_v->get("thinkingLevel");
                    if (budget_set && budget_val == 0) {
                        out.topts.enable_thinking = false;
                        out.thinking_budget_tokens = 0u;
                    } else if (budget_set && budget_val > 0) {
                        out.topts.enable_thinking = true;
                        out.thinking_budget_tokens = (uint32_t)std::min<int64_t>(
                            budget_val, (int64_t)std::max<uint32_t>(1u, max_ctx));
                    } else if ((inc_v && inc_v->is_bool() && inc_v->bval) ||
                               (lvl_v && lvl_v->is_string() && !lvl_v->sval.empty())) {
                        out.topts.enable_thinking = true;
                    }
                }
            }
            const std::string mime = gc->str_or("responseMimeType", "");
            if (mime == "application/json") {
                const JsonValue* rs_v = gc->get("responseSchema");
                if (rs_v && !rs_v->is_null()) {
                    if (!rs_v->is_object()) {
                        err = "'generationConfig.responseSchema' must be an object";
                        return false;
                    }
                    JsonValue norm_rs = *rs_v;
                    normalize_gemini_schema(norm_rs);
                    JsonValue fmt_obj;
                    fmt_obj.type = JsonValue::OBJECT;
                    fmt_obj.set("type", make_jstr("json_schema"));
                    fmt_obj.set("name", make_jstr("gemini_response"));
                    fmt_obj.set("schema", std::move(norm_rs));
                    if (!parse_and_compile_response_format(
                            &fmt_obj, /*flat_responses_api=*/true,
                            out.grammar, out.topts.response_format_json_schema, err)) {
                        return false;
                    }
                } else {
                    JsonValue fmt_obj;
                    fmt_obj.type = JsonValue::OBJECT;
                    fmt_obj.set("type", make_jstr("json_object"));
                    if (!parse_and_compile_response_format(
                            &fmt_obj, /*flat_responses_api=*/true,
                            out.grammar, out.topts.response_format_json_schema, err)) {
                        return false;
                    }
                }
            }
        }
    }

    /* contents[] */
    const JsonValue* cv = body.get("contents");
    if (!cv || !cv->is_array() || cv->arr.empty()) {
        err = "'contents' must be a non-empty array";
        return false;
    }

    std::unordered_map<std::string, std::list<std::string>> pending_calls;
    uint32_t next_call_id = 1u;

    auto parse_function_response = [&](const JsonValue& fr, ChatMessage& out_tm) -> bool {
        if (!fr.is_object()) {
            err = "'functionResponse' part must be an object";
            return false;
        }
        const std::string fr_name = fr.str_or("name", "");
        if (fr_name.empty()) {
            err = "'functionResponse.name' must be a non-empty string";
            return false;
        }
        std::string fr_id = fr.str_or("id", "");
        if (fr_id.empty()) {
            auto it = pending_calls.find(fr_name);
            if (it != pending_calls.end() && !it->second.empty()) {
                fr_id = std::move(it->second.front());
                it->second.pop_front();
            } else {
                fr_id = "call_" + std::to_string(next_call_id++);
            }
        } else {
            auto it = pending_calls.find(fr_name);
            if (it != pending_calls.end()) {
                for (auto lit = it->second.begin(); lit != it->second.end(); ++lit) {
                    if (*lit == fr_id) {
                        it->second.erase(lit);
                        break;
                    }
                }
            }
        }
        std::string fr_json = "{}";
        if (const JsonValue* rv = fr.get("response")) {
            fr_json = rv->is_string() ? rv->sval : rv->to_json(false);
        }
        total_text_bytes += fr_json.size();
        if (total_text_bytes > max_prompt_bytes) {
            err = "Prompt byte length exceeds context limit";
            return false;
        }
        out_tm = ChatMessage{};
        out_tm.role = "tool";
        out_tm.tool_call_id = std::move(fr_id);
        out_tm.content = std::move(fr_json);
        return true;
    };

    for (const auto& turn : cv->arr) {
        if (!turn.is_object()) {
            err = "Each entry in 'contents' must be an object";
            return false;
        }
        /* Missing role defaults to "user"; legacy "function" maps to user/tool carrier. */
        std::string role = turn.str_or("role", "user");
        if (role.empty()) role = "user";
        if (role != "user" && role != "model" && role != "function") {
            err = "Unsupported role in 'contents': " + role;
            return false;
        }
        const JsonValue* parts = turn.get("parts");
        if (!parts || !parts->is_array()) {
            err = "Each entry in 'contents' requires an array 'parts'";
            return false;
        }

        if (role == "model") {
            std::string model_reasoning;
            bool has_model_reasoning = false;
            std::string model_text;
            std::vector<ChatToolCall> chat_calls;
            std::vector<JsonValue> jinja_calls;
            std::vector<ChatMessage> model_tool_msgs;

            for (const auto& p : parts->arr) {
                if (!p.is_object()) continue;
                /* Some clients (e.g. agy 1.6.x) send functionResponse under role="model". */
                if (const JsonValue* fr = p.get("functionResponse")) {
                    ChatMessage tm{};
                    if (!parse_function_response(*fr, tm)) return false;
                    model_tool_msgs.push_back(std::move(tm));
                    continue;
                }
                /* Preserve model thinking parts (matching Anthropic /v1/messages) to prevent
                 * multi-turn tool-loop amnesia; opaque thoughtSignature remains ignored. */
                const JsonValue* th = p.get("thought");
                if (th && th->is_bool() && th->bval) {
                    if (const JsonValue* tv = p.get("text")) {
                        if (tv->is_string()) {
                            total_text_bytes += tv->sval.size();
                            if (total_text_bytes > max_prompt_bytes) {
                                err = "Prompt byte length exceeds context limit";
                                return false;
                            }
                            model_reasoning += tv->sval;
                            has_model_reasoning = true;
                        }
                    }
                    continue;
                }

                if (const JsonValue* tv = p.get("text")) {
                    if (tv->is_string()) {
                        total_text_bytes += tv->sval.size();
                        if (total_text_bytes > max_prompt_bytes) {
                            err = "Prompt byte length exceeds context limit";
                            return false;
                        }
                        model_text += tv->sval;
                    }
                }
                if (const JsonValue* fc = p.get("functionCall")) {
                    if (!fc->is_object()) {
                        err = "'functionCall' part must be an object";
                        return false;
                    }
                    const std::string fc_name = fc->str_or("name", "");
                    if (fc_name.empty()) {
                        err = "'functionCall.name' must be a non-empty string";
                        return false;
                    }
                    std::string fc_id = fc->str_or("id", "");
                    if (fc_id.empty()) {
                        fc_id = "call_" + std::to_string(next_call_id++);
                    }
                    pending_calls[fc_name].push_back(fc_id);

                    JsonValue args_obj;
                    args_obj.type = JsonValue::OBJECT;
                    if (const JsonValue* av = fc->get("args")) {
                        if (av->is_object()) args_obj = *av;
                    }
                    ChatToolCall tc{};
                    if (!populate_chat_tool_call_from_obj(
                            fc_id, fc_name, args_obj, replay_lookup,
                            total_text_bytes, max_prompt_bytes, tc, err)) {
                        return false;
                    }
                    jinja_calls.push_back(make_jinja_tool_call(fc_id, fc_name, args_obj));
                    chat_calls.push_back(std::move(tc));
                }
            }

            if (!model_text.empty() || !chat_calls.empty() || has_model_reasoning) {
                ChatMessage mm{};
                mm.role = "assistant";
                mm.content = std::move(model_text);
                if (has_model_reasoning) {
                    mm.has_reasoning = true;
                    mm.reasoning_content = std::move(model_reasoning);
                }
                mm.tool_calls = std::move(chat_calls);
                out.jinja_msgs.arr.push_back(make_jinja_message(mm, &jinja_calls));
                out.messages.push_back(std::move(mm));
            }
            for (auto& tm : model_tool_msgs) {
                out.jinja_msgs.arr.push_back(make_jinja_message(tm));
                out.messages.push_back(std::move(tm));
            }
        } else {
            /* user or legacy function: emit functionResponse tool messages FIRST, then user text/images. */
            std::vector<ChatMessage> tool_msgs;
            std::string user_text;
            std::vector<ChatContentPart> user_parts;
            bool user_has_image = false;

            for (const auto& p : parts->arr) {
                if (!p.is_object()) continue;
                if (const JsonValue* fr = p.get("functionResponse")) {
                    ChatMessage tm{};
                    if (!parse_function_response(*fr, tm)) return false;
                    tool_msgs.push_back(std::move(tm));
                } else if (const JsonValue* tv = p.get("text")) {
                    if (tv->is_string()) {
                        total_text_bytes += tv->sval.size();
                        if (total_text_bytes > max_prompt_bytes) {
                            err = "Prompt byte length exceeds context limit";
                            return false;
                        }
                        if (!user_text.empty()) user_text.push_back('\n');
                        user_text += tv->sval;
                        ChatContentPart cp{};
                        cp.kind = ChatContentPart::Kind::TEXT;
                        cp.text = tv->sval;
                        user_parts.push_back(std::move(cp));
                    }
                } else if (const JsonValue* idata = p.get("inlineData")) {
                    if (!idata->is_object()) {
                        err = "'inlineData' part must be an object";
                        return false;
                    }
                    const std::string mime = idata->str_or("mimeType", "");
                    const std::string data = idata->str_or("data", "");
                    if (mime.empty() || data.empty()) {
                        err = "'inlineData' requires non-empty 'mimeType' and 'data'";
                        return false;
                    }
                    /* Reject unsupported MIME types explicitly before image decode. */
                    if (mime != "image/png" && mime != "image/jpeg" &&
                        mime != "image/jpg" && mime != "image/webp" &&
                        mime != "image/gif" && mime != "image/bmp") {
                        err = "Unsupported inlineData mimeType: " + mime;
                        return false;
                    }
                    ImageSpanPayload payload{};
                    if (!prepare_image_from_base64(data, mime, backend, image_count, payload, err)) {
                        return false;
                    }
                    ChatContentPart cp{};
                    cp.kind  = ChatContentPart::Kind::IMAGE;
                    cp.image = std::move(payload);
                    user_parts.push_back(std::move(cp));
                    user_has_image = true;
                    out.has_images = true;
                }
            }

            for (auto& tm : tool_msgs) {
                out.jinja_msgs.arr.push_back(make_jinja_message(tm));
                out.messages.push_back(std::move(tm));
            }
            if (!user_text.empty() || user_has_image) {
                ChatMessage um{};
                um.role = "user";
                um.content = std::move(user_text);
                if (user_has_image) um.parts = std::move(user_parts);
                out.jinja_msgs.arr.push_back(make_jinja_message(um));
                out.messages.push_back(std::move(um));
            }
        }
    }

    if (out.messages.empty()) {
        err = "'contents' produced no messages";
        return false;
    }
    return true;
}

static inline void append_gemini_usage_metadata(std::string& out,
                                                uint32_t prompt_toks,
                                                uint32_t comp_toks,
                                                uint32_t cached_toks,
                                                uint32_t reasoning_toks) {
    /* Never double-count thinking tokens if comp_toks already includes reasoning_toks. */
    const uint32_t eff_thoughts = std::min(reasoning_toks, comp_toks);
    const uint32_t eff_candidates = comp_toks - eff_thoughts;
    const uint32_t total_toks = prompt_toks + eff_candidates + eff_thoughts;
    out += "{\"promptTokenCount\":";
    append_u32(out, prompt_toks);
    out += ",\"candidatesTokenCount\":";
    append_u32(out, eff_candidates);
    if (eff_thoughts > 0u) {
        out += ",\"thoughtsTokenCount\":";
        append_u32(out, eff_thoughts);
    }
    if (cached_toks > 0u) {
        out += ",\"cachedContentTokenCount\":";
        append_u32(out, cached_toks);
    }
    out += ",\"totalTokenCount\":";
    append_u32(out, total_toks);
    out += "}";
}

static inline void append_gemini_function_call_part(std::string& out,
                                                    const CompletedToolCall& cc) {
    out += "{\"functionCall\":{\"id\":";
    append_json_str(out, cc.id);
    out += ",\"name\":";
    append_json_str(out, cc.name);
    out += ",\"args\":";
    JsonValue parsed_args;
    if (!cc.arguments_json.empty() &&
        JsonParser::parse(cc.arguments_json, parsed_args) &&
        parsed_args.is_object()) {
        out += parsed_args.to_json(false);
    } else {
        out += "{}";
    }
    out += "}}";
}

static inline std::string format_gemini_generate_response(
    const std::string& full_reasoning,
    const std::string& full_content,
    const std::vector<CompletedToolCall>& ccalls,
    const std::string& finish_reason,
    bool hit_stop_seq,
    uint32_t prompt_toks,
    uint32_t comp_toks,
    uint32_t cached_toks,
    uint32_t reasoning_toks = 0u) {
    std::string out;
    out.reserve(full_reasoning.size() + full_content.size() + 384u);
    out += "{\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[";
    bool first = true;
    if (!full_reasoning.empty()) {
        out += "{\"thought\":true,\"text\":";
        append_json_str(out, full_reasoning);
        out += "}";
        first = false;
    }
    if (!full_content.empty() || (full_reasoning.empty() && ccalls.empty())) {
        if (!first) out.push_back(',');
        out += "{\"text\":";
        append_json_str(out, full_content);
        out += "}";
        first = false;
    }
    for (const auto& cc : ccalls) {
        if (!first) out.push_back(',');
        first = false;
        append_gemini_function_call_part(out, cc);
    }
    out += "]},\"finishReason\":";
    append_json_str(out, gemini_finish_reason(finish_reason, hit_stop_seq));
    out += "}],\"usageMetadata\":";
    append_gemini_usage_metadata(out, prompt_toks, comp_toks, cached_toks, reasoning_toks);
    out += "}";
    return out;
}

struct GeminiSseState {
    bool hit_stop_seq = false;

    void emit_delta(std::string& out, const StreamDelta& d) {
        if (d.hit_stop) hit_stop_seq = true;
        if (!d.reasoning.empty()) {
            out += "data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"thought\":true,\"text\":";
            append_json_str(out, d.reasoning);
            out += "}]}}]}\n\n";
        }
        if (!d.content.empty()) {
            out += "data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":";
            append_json_str(out, d.content);
            out += "}]}}]}\n\n";
        }
    }

    void emit_finalize(std::string& out,
                       const std::vector<CompletedToolCall>& ccalls,
                       const std::string& finish_reason,
                       bool had_error,
                       const std::string& err_msg,
                       uint32_t prompt_toks,
                       uint32_t comp_toks,
                       uint32_t cached_toks,
                       uint32_t reasoning_toks = 0u) {
        if (had_error) {
            out += "data: ";
            out += format_gemini_error_json(500, "INTERNAL", err_msg);
            out += "\n\n";
            return;
        }
        out += "data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[";
        for (size_t i = 0u; i < ccalls.size(); ++i) {
            if (i > 0u) out.push_back(',');
            append_gemini_function_call_part(out, ccalls[i]);
        }
        out += "]},\"finishReason\":";
        append_json_str(out, gemini_finish_reason(finish_reason, hit_stop_seq));
        out += "}],\"usageMetadata\":";
        append_gemini_usage_metadata(out, prompt_toks, comp_toks, cached_toks, reasoning_toks);
        out += "}\n\n";
    }
};

} /* namespace proto */
} /* namespace sparkles */
