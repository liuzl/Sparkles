#pragma once
/*
 * Pure C++17 Tekken n4-v6 (262,144 vocab) BPE Tokenizer, Mistral v15 Chat
 * Template Renderer, and Streaming Reasoning / Tool-Call Decoder for
 * Mistral 5 Nano & Mistral 5 Flash.
 *
 * Supports loading BOTH:
 *   1. Native Mistral tekken.json (config + special_tokens + base64 vocab + model_settings_builder)
 *   2. HuggingFace tokenizer.json (added_tokens + byte-level BPE vocab/merges)
 */

#include "core/sparkles_tokenizer.h"

#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace sparkles {

class M5Tokenizer final : public SparklesTokenizer {
public:
    /* Standard Tekken v15 special-token defaults (overridden from tekken.json / tokenizer.json). */
    int32_t id_unk             = 0;
    int32_t id_bos             = 1;
    int32_t id_eos             = 2;
    int32_t id_begin_inst      = 3;
    int32_t id_end_inst        = 4;
    int32_t id_begin_tools     = 5;
    int32_t id_end_tools       = 6;
    int32_t id_begin_tool_res  = 7;
    int32_t id_end_tool_res    = 8;
    int32_t id_tool_calls      = 9;
    int32_t id_img             = 10;
    int32_t id_pad             = 11;
    int32_t id_img_break       = 12;
    int32_t id_img_end         = 13;
    int32_t id_begin_system    = 17;
    int32_t id_end_system      = 18;
    int32_t id_args            = 32;
    int32_t id_call_id         = 33;
    int32_t id_begin_think     = 34;
    int32_t id_end_think       = 35;
    int32_t id_begin_settings  = 36;
    int32_t id_end_settings    = 37;

    M5Tokenizer() = default;

    bool load(const std::string& tokenizer_dir) override;
    bool is_loaded() const override { return loaded_; }

    uint32_t vocab_size() const override { return vocab_size_; }
    int32_t  eos_id() const override { return id_eos; }
    int32_t  think_open_id() const override { return id_begin_think; }
    int32_t  think_close_id() const override { return id_end_think; }
    int32_t  tool_call_open_id() const override { return id_tool_calls; }
    int32_t  tool_call_close_id() const override { return id_eos; }

    std::string summary_info() const override;

    const char* native_chat_template_alias() const override { return "mistral_v15"; }
    const char* native_chat_mode_name() const override { return "mistral_v15_native"; }

    bool is_valid_reasoning_effort(const std::string& effort) const override {
        return effort.empty() || effort == "off" || effort == "none" ||
               effort == "low" || effort == "medium" || effort == "high" || effort == "max";
    }
    const char* valid_reasoning_efforts_desc() const override {
        return "off, none, low, medium, high, max";
    }

    std::vector<int32_t> encode(std::string_view text, bool allow_special = true) const override;
    bool encode_bounded(std::string_view text, bool allow_special, size_t max_tokens,
                        std::vector<int32_t>& out) const override;

    /* Pure single-threaded unmemoized reference encoder (exposed for bit-exact parity tests). */
    std::vector<int32_t> encode_single_thread(std::string_view text, bool allow_special = true) const;

    /* Encode a raw completion prompt string with Mistral/Tekken V15 BOS parity.
     * When add_bos == true and text is non-empty, prepends a single id_bos (<s>)
     * (consuming one leading literal "<s>" if already present to prevent double-BOS)
     * and encodes the payload with allow_special=false, enforcing max_tokens inclusively.
     * When add_bos == false, delegates directly to encode_bounded(text, false, ...). */
    bool encode_completion_bounded(std::string_view text, bool add_bos,
                                   size_t max_tokens, std::vector<int32_t>& out) const;

    /* Exact Tekken n4-v6 (_NEMOTRON4_PATTERN) / Tiktoken pre-tokenizer splitter (exposed for tests). */
    std::vector<std::string_view> pretokenize(std::string_view text) const;
    const std::string& pattern() const { return pattern_; }
    bool right_group_digits() const { return right_group_digits_; }
    bool allow_contractions() const { return allow_contractions_; }

    /* Model settings builder defaults parsed from tekken.json (Mistral v15). */
    const std::string& default_reasoning_effort() const { return default_reasoning_effort_; }
    bool reasoning_effort_accepts_none() const { return reasoning_effort_accepts_none_; }
    bool has_model_settings_json_schema() const { return has_model_settings_json_schema_; }
    const std::vector<std::string>& allowed_reasoning_efforts() const { return allowed_reasoning_efforts_; }

    std::string decode_token_bytes(int32_t token_id) const override;
    std::string decode(const std::vector<int32_t>& token_ids, bool skip_special = false) const override;
    bool        is_special_token(int32_t token_id) const override;
    bool        is_control_token(int32_t token_id) const;

    RenderedChat apply_chat_template(const std::vector<ChatMessage>& messages,
                                     const ChatTemplateOptions& opts = ChatTemplateOptions{},
                                     size_t max_tokens = 0u) const override;

    void annotate_jinja_render(RenderedChat& rendered) const override;

    std::string build_completed_turn_visible_key(const std::string& visible_prefix_before_gen,
                                                 const std::vector<int32_t>& generated_tokens,
                                                 bool thinking_prefilled_open) const override;

    std::unique_ptr<SparklesStreamDecoder> create_stream_decoder(
        const StreamDecoderOptions& opts) const override;

private:
    struct FlatRankSlot {
        uint32_t key_off;
        uint32_t key_len;
        uint32_t rank;
        uint32_t hash32;
    };

    bool load_tekken_json(const std::string& path);
    bool load_hf_tokenizer_json(const std::string& path);
    void register_special_token(const std::string& str, int32_t id, bool is_control = true);
    void build_fast_tables();
    bool lookup_rank_sv(std::string_view sv, uint32_t& out_rank) const noexcept;
    void encode_bpe_chunk(std::string_view chunk, std::vector<int32_t>& out) const;
    void encode_bpe_chunk_cached(std::string_view chunk, std::vector<int32_t>& out) const;
    bool encode_bounded_impl(std::string_view text, bool allow_special, size_t max_tokens,
                             bool allow_parallel, bool use_cache, std::vector<int32_t>& out) const;
    bool encode_plain_span_impl(std::string_view span, size_t max_tokens,
                                bool allow_parallel, bool use_cache, std::vector<int32_t>& out) const;

    bool     loaded_                        = false;
    bool     is_tekken_                     = false;
    bool     right_group_digits_            = true;  /* Default: M5 Tekken n4-v6 (_NEMOTRON4_PATTERN) */
    bool     allow_contractions_            = false; /* Default: M5 Tekken n4-v6 has no (?i:'s|...) suffix */
    bool     reasoning_effort_accepts_none_ = false; /* From tekken.json model_settings_builder.reasoning_effort */
    bool     has_model_settings_json_schema_ = false; /* From tekken.json model_settings_builder.json_schema */
    uint32_t vocab_size_                    = 0u;
    uint32_t num_special_tokens_            = 1000u; /* Tekken reserves [0..999] for special tokens */
    uint64_t cache_gen_id_                  = 0ull;
    std::string              pattern_;
    std::string              default_reasoning_effort_;
    std::vector<std::string> allowed_reasoning_efforts_;

    /* id -> raw bytes */
    std::vector<std::string> id_to_bytes_;
    std::vector<uint8_t>     is_control_flag_; /* 1 = control token skipped by decode(..., skip_special=true) */

    /* Tekken BPE: raw byte sequence -> BPE rank (token_id = rank + num_special_tokens_) */
    std::unordered_map<std::string, uint32_t> bytes_to_rank_;
    std::vector<FlatRankSlot>                 flat_rank_slots_;
    std::string                               flat_key_arena_;
    uint32_t                                  flat_rank_mask_ = 0u;
    int32_t byte_token_id_[256]{};

    /* Special tokens sorted longest-first for greedy matching when allow_special == true */
    std::vector<std::pair<std::string, int32_t>> special_sorted_;
    std::unordered_map<std::string, int32_t>     special_map_;
    uint8_t                                      special_first_byte_[256]{};
};

/* Normalize a single tool-call argument value for Mistral V15 [ARGS] JSON replay.
 * Exact RFC 8259 JSON values without leading/trailing whitespace (JSON-quoted strings
 * such as "\"123\""/"\"true\""/"\"{}\"", numbers, booleans, null, objects, arrays) are
 * canonicalized with Python spacing (ensure_ascii=False). Bare unquoted strings,
 * whitespace-padded primitive-looking strings (e.g. " 123 ", " true "), and malformed
 * inputs are safely JSON-quoted via json_escape(). */
std::string format_m5_tool_arg_value_json(std::string_view raw_val);

/* Type-safe overload when caller knows the OpenAI/Anthropic value is string-typed:
 * force_string == true unconditionally JSON-quotes raw_val (guarding primitive-looking
 * strings like "123", "true", "false", "null", "3.14", "{}", "[]"). */
std::string format_m5_tool_arg_value_json(std::string_view raw_val, bool force_string);

} /* namespace sparkles */
