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

    /* Exact Tekken n4-v6 (_NEMOTRON4_PATTERN) / Tiktoken pre-tokenizer splitter (exposed for tests). */
    std::vector<std::string_view> pretokenize(std::string_view text) const;
    const std::string& pattern() const { return pattern_; }
    bool right_group_digits() const { return right_group_digits_; }
    bool allow_contractions() const { return allow_contractions_; }

    /* Model settings builder defaults parsed from tekken.json (Mistral v15). */
    const std::string& default_reasoning_effort() const { return default_reasoning_effort_; }
    bool reasoning_effort_accepts_none() const { return reasoning_effort_accepts_none_; }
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
    bool load_tekken_json(const std::string& path);
    bool load_hf_tokenizer_json(const std::string& path);
    void register_special_token(const std::string& str, int32_t id, bool is_control = true);
    void encode_bpe_chunk(std::string_view chunk, std::vector<int32_t>& out) const;

    bool     loaded_                        = false;
    bool     is_tekken_                     = false;
    bool     right_group_digits_            = true;  /* Default: M5 Tekken n4-v6 (_NEMOTRON4_PATTERN) */
    bool     allow_contractions_            = false; /* Default: M5 Tekken n4-v6 has no (?i:'s|...) suffix */
    bool     reasoning_effort_accepts_none_ = false; /* From tekken.json model_settings_builder.reasoning_effort */
    uint32_t vocab_size_                    = 0u;
    uint32_t num_special_tokens_            = 1000u; /* Tekken reserves [0..999] for special tokens */
    std::string              pattern_;
    std::string              default_reasoning_effort_;
    std::vector<std::string> allowed_reasoning_efforts_;

    /* id -> raw bytes */
    std::vector<std::string> id_to_bytes_;
    std::vector<uint8_t>     is_control_flag_; /* 1 = control token skipped by decode(..., skip_special=true) */

    /* Tekken BPE: raw byte sequence -> BPE rank (token_id = rank + num_special_tokens_) */
    std::unordered_map<std::string, uint32_t> bytes_to_rank_;
    int32_t byte_token_id_[256]{};

    /* Special tokens sorted longest-first for greedy matching when allow_special == true */
    std::vector<std::pair<std::string, int32_t>> special_sorted_;
    std::unordered_map<std::string, int32_t>     special_map_;
};

} /* namespace sparkles */
