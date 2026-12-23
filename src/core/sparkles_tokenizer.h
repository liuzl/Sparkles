#pragma once
/*
 * Model-Agnostic Tokenizer, Chat Template Protocol, and Streaming Decoder
 * Interfaces for Sparkles Serving Engine.
 *
 * Keeps sparkles_server.cpp completely free of model-specific tokenizers,
 * special-token IDs (<|im_start|>, <|im_end|>, <think>, tool tags), and
 * chat/tool wire dialects, while preserving 100% of each model's bespoke
 * anti-injection chat rendering, visible-transcript prefix keying, and
 * streaming reasoning / tool-call parsing.
 */

#include "core/sparkles_types.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace sparkles {

struct ChatToolCall {
    std::string id;
    std::string name;
    std::vector<std::pair<std::string, std::string>> arguments; /* ordered (key, rendered_text) */
    std::string raw_xml_override; /* Optional verified raw body from replay cache */
};

struct ChatContentPart {
    enum class Kind : uint8_t {
        TEXT  = 0,
        IMAGE = 1
    };
    Kind             kind = Kind::TEXT;
    std::string      text;
    ImageSpanPayload image;
};

struct ChatMessage {
    std::string role;              /* "system", "developer", "user", "assistant", "tool" */
    std::string content;
    std::string reasoning_content; /* Optional historical reasoning */
    bool        has_reasoning = false;
    std::vector<ChatToolCall>    tool_calls;
    std::string                  tool_call_id;
    std::vector<ChatContentPart> parts; /* Non-empty for multimodal content-array messages */
};

struct ChatTemplateOptions {
    bool        add_generation_prompt = true;
    int         enable_thinking       = -1;   /* -1 = unset (default), 0 = false, 1 = true */
    std::string reasoning_effort;             /* e.g. "", "xhigh", "high", "low", "off" */
    bool        preserve_thinking     = true;
    std::vector<std::string> tools_json;      /* Normalized tool specs serialized as JSON */
    std::string response_format_json_schema;  /* Canonical JSON schema string for structured outputs, empty for text */
};

struct ProtocolBoundary {
    uint32_t key_byte_offset = 0u; /* Exact offset in rendered_bytes / visible_bytes */
    uint32_t token_offset    = 0u; /* Exact offset in token_ids (preserves per-segment allow_special!) */
};

struct RenderedChat {
    std::vector<int32_t>          token_ids;
    std::string                   rendered_bytes;            /* Canonical P/D-framed structural key (exact) */
    std::string                   visible_bytes;             /* Canonical P/D-framed visible key (<think>-aware) */
    std::string                   visible_prefix_before_gen; /* Canonical visible key up to assistant generation start */
    std::vector<uint32_t>         turn_token_offsets;        /* Exact token offsets at turn boundaries */
    std::vector<uint32_t>         turn_byte_offsets;         /* Exact rendered_bytes offsets at turn boundaries */
    std::vector<uint32_t>         turn_vis_offsets;          /* Exact visible_bytes offsets at turn boundaries */
    std::vector<ProtocolBoundary> rendered_boundaries;       /* Safe protocol boundaries in rendered_bytes */
    std::vector<ProtocolBoundary> visible_boundaries;        /* Safe protocol boundaries in visible_bytes */
    bool                          thinking_prefilled_open = false;
    bool                          truncated_by_limit      = false;
    std::vector<ImageSpanPayload> images;                    /* Image spans aligned with token_ids */
};

/* Map: function_name -> (parameter_name -> JSON Schema type string: "string", "integer", etc.) */
using ToolParamSchemaMap = std::unordered_map<std::string, std::unordered_map<std::string, std::string>>;

struct ToolCallDelta {
    uint32_t    index = 0u;
    std::string id;              /* Non-empty only on opening delta */
    std::string name;            /* Non-empty only on opening delta */
    std::string arguments_delta; /* Incremental JSON fragment */
    bool        is_open = false; /* True on opening chunk */
};

struct CompletedToolCall {
    uint32_t    index = 0u;
    std::string id;
    std::string name;
    std::string arguments_json;
    std::string raw_xml_body;    /* Exact model-native tool-call body for replay cache */
};

enum class ToolChoiceMode {
    NONE = 0,
    AUTO,
    REQUIRED,
    NAMED
};

struct ToolPolicy {
    ToolChoiceMode                  mode = ToolChoiceMode::NONE;
    std::unordered_set<std::string> allowed_names;
    std::string                     required_name;
};

struct StreamDelta {
    std::string                reasoning;
    std::string                content;
    std::vector<ToolCallDelta> tool_call_deltas;
    bool                       hit_stop = false;
};

struct StreamDecoderOptions {
    bool                     start_in_think       = false;
    std::vector<std::string> stop_seqs;
    bool                     skip_special_in_text = true;
    bool                     split_think          = true;
    bool                     parse_tool_calls     = false;
    ToolParamSchemaMap       tool_param_types;
    uint64_t                 call_id_seed         = 0ull;
    ToolPolicy               tool_policy;
};

class SparklesStreamDecoder {
public:
    virtual ~SparklesStreamDecoder() = default;

    /* Push one generated token ID; emits strictly valid UTF-8 deltas and incremental tool-call deltas. */
    virtual StreamDelta push_token(int32_t token_id) = 0;

    /* Flush any buffered text at end of generation (replaces incomplete UTF-8 tails with U+FFFD). */
    virtual StreamDelta finish() = 0;

    virtual bool has_tool_calls() const = 0;
    virtual bool has_tool_error() const = 0;
    virtual const std::string& tool_error() const = 0;
    virtual const std::vector<CompletedToolCall>& completed_tool_calls() const = 0;
};

class SparklesTokenizer {
public:
    virtual ~SparklesTokenizer() = default;

    virtual bool load(const std::string& tokenizer_dir) = 0;
    virtual bool is_loaded() const = 0;

    virtual uint32_t vocab_size() const = 0;
    virtual int32_t  eos_id() const = 0;
    virtual int32_t  think_open_id() const { return -1; }
    virtual int32_t  think_close_id() const { return -1; }
    virtual int32_t  tool_call_open_id() const { return -1; }
    virtual int32_t  tool_call_close_id() const { return -1; }

    /* Human-readable startup log summary, e.g. "vocab=248320, eos=248046, ..." */
    virtual std::string summary_info() const = 0;

    /* Native chat template identifier for --chat-template <alias> and /health chat_template_mode */
    virtual const char* native_chat_template_alias() const { return "native"; }
    virtual const char* native_chat_mode_name() const { return "native"; }

    /* Model-specific reasoning_effort validation (default accepts standard OpenAI levels) */
    virtual bool is_valid_reasoning_effort(const std::string& effort) const {
        return effort.empty() || effort == "off" || effort == "low" ||
               effort == "medium" || effort == "high" || effort == "xhigh";
    }
    virtual const char* valid_reasoning_efforts_desc() const {
        return "off, low, medium, high, xhigh";
    }

    /* Encode UTF-8 text to token IDs with per-segment special-token control. */
    virtual std::vector<int32_t> encode(std::string_view text, bool allow_special = true) const = 0;
    virtual bool encode_bounded(std::string_view text, bool allow_special, size_t max_tokens,
                                std::vector<int32_t>& out) const = 0;

    /* Decode token ID(s) back to raw UTF-8 bytes */
    virtual std::string decode_token_bytes(int32_t token_id) const = 0;
    virtual std::string decode(const std::vector<int32_t>& token_ids, bool skip_special = false) const = 0;
    virtual bool        is_special_token(int32_t token_id) const = 0;

    /* Native chat protocol renderer (anti-injection + prefix-cache turn boundaries) */
    virtual RenderedChat apply_chat_template(const std::vector<ChatMessage>& messages,
                                             const ChatTemplateOptions& opts = ChatTemplateOptions{},
                                             size_t max_tokens = 0u) const = 0;

    /* Post-process a Jinja-rendered token sequence to detect open reasoning state
     * and turn-boundary checkpoint offsets in a model-specific way. */
    virtual void annotate_jinja_render(RenderedChat& rendered) const { (void)rendered; }

    /* Build canonical visible transcript key for a completed assistant turn
     * (e.g. stripping <think>...</think> so multi-turn follow-ups hit prefix cache). */
    virtual std::string build_completed_turn_visible_key(const std::string& visible_prefix_before_gen,
                                                         const std::vector<int32_t>& generated_tokens,
                                                         bool thinking_prefilled_open) const {
        (void)visible_prefix_before_gen; (void)generated_tokens; (void)thinking_prefilled_open;
        return {};
    }

    /* Factory for the model's streaming UTF-8 / reasoning / tool-call / stop-sequence decoder. */
    virtual std::unique_ptr<SparklesStreamDecoder> create_stream_decoder(
        const StreamDecoderOptions& opts) const = 0;

    /* Thread-safe lazy cache slot for compressed VocabTrieIndex (populated by json_schema_grammar).
     * Zero memory / link overhead for standalone engine binaries that never use constrained decoding. */
    std::mutex& vocab_trie_cache_mutex() const { return vocab_trie_mu_; }
    std::shared_ptr<const void>& vocab_trie_cache_slot() const { return vocab_trie_cache_; }

private:
    mutable std::mutex                  vocab_trie_mu_;
    mutable std::shared_ptr<const void> vocab_trie_cache_;
};

} /* namespace sparkles */
