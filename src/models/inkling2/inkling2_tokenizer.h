#pragma once
/*
 * Self-contained C++17 Inkling-2-Mini o200k Tiktoken BPE Tokenizer,
 * Inkling-2 Chat Protocol Renderer, and Streaming UTF-8 / Thinking / JSON Tool Decoder.
 *
 * Implements sparkles::SparklesTokenizer and sparkles::SparklesStreamDecoder.
 * Loads <model_dir>/tiktoken/tokenizer.model (200,058 tokens:
 *   0..199997 base BPE + 199998..200057 special tokens, EOS=200006).
 */

#include "core/sparkles_tokenizer.h"

#include <stdint.h>
#include <stddef.h>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace sparkles {

class Inkling2Tokenizer final : public SparklesTokenizer {
public:
    Inkling2Tokenizer() = default;

    bool load(const std::string& tokenizer_dir) override;
    bool is_loaded() const override { return loaded_; }

    uint32_t vocab_size() const override { return (uint32_t)decoder_.size(); }
    int32_t  eos_id() const override { return EOS_ID; }

    std::string summary_info() const override;
    const char* native_chat_template_alias() const override { return "inkling2"; }
    const char* native_chat_mode_name() const override { return "inkling2_native"; }

    bool is_valid_reasoning_effort(const std::string& effort) const override;
    const char* valid_reasoning_efforts_desc() const override {
        return "none, off, minimal, low, medium, high, xhigh, max, or float in [0.0, 0.99]";
    }

    std::vector<int32_t> encode(std::string_view text, bool allow_special = true) const override;
    bool encode_bounded(std::string_view text, bool allow_special, size_t max_tokens,
                        std::vector<int32_t>& out) const override;

    std::string decode_token_bytes(int32_t token_id) const override;
    std::string decode(const std::vector<int32_t>& token_ids, bool skip_special = false) const override;
    bool        is_special_token(int32_t token_id) const override;

    RenderedChat apply_chat_template(const std::vector<ChatMessage>& messages,
                                     const ChatTemplateOptions& opts = ChatTemplateOptions{},
                                     size_t max_tokens = 0u) const override;

    void annotate_jinja_render(RenderedChat& rendered) const override;

    std::string build_completed_turn_visible_key(const std::string& visible_prefix_before_gen,
                                                 const std::vector<int32_t>& generated_tokens,
                                                 bool thinking_prefilled_open) const override;

    std::unique_ptr<SparklesStreamDecoder> create_stream_decoder(
        const StreamDecoderOptions& opts) const override;

    static constexpr int32_t PAD_ID            = 199999;
    static constexpr int32_t MSG_USER_ID       = 200000;
    static constexpr int32_t MSG_MODEL_ID      = 200001;
    static constexpr int32_t MSG_SYSTEM_ID     = 200002;
    static constexpr int32_t MSG_TOOL_ID       = 200003;
    static constexpr int32_t CONTENT_TEXT_ID   = 200004;
    static constexpr int32_t CONTENT_IMAGE_ID  = 200005;
    static constexpr int32_t EOS_ID            = 200006; /* <|content_model_end_sampling|> */
    static constexpr int32_t CONTENT_THINK_ID  = 200008;
    static constexpr int32_t END_MESSAGE_ID    = 200010;
    static constexpr int32_t CONTENT_ERR_ID    = 200022;
    static constexpr int32_t CONTENT_XML_ID    = 200024;
    static constexpr int32_t BOS_ID            = 200028;
    static constexpr int32_t CONTENT_TOOL_JSON    = 200049;
    static constexpr int32_t IMAGE_PLACEHOLDER_ID = 200054; /* <|unused_200054|> */
    static constexpr int32_t CONTENT_TOOL_TEXT    = 200057;
    static constexpr int32_t NUM_BASE_TOKENS   = 199998;
    static constexpr int32_t UNPADDED_VOCAB    = 200058;

private:
    bool encode_ordinary_bounded(std::string_view text, size_t max_tokens, std::vector<int32_t>& out) const;
    void bpe_merge_piece(std::string_view piece, std::vector<int32_t>& out) const;
    int32_t lookup_piece(std::string_view sv) const;

    bool loaded_ = false;
    std::vector<uint8_t> vocab_arena_;
    struct HashSlot {
        uint64_t hash   = 0ull;
        uint32_t offset = 0u;
        uint16_t len    = 0u;
        int32_t  id     = -1;
    };
    std::vector<HashSlot>    hash_table_;
    uint32_t                 hash_mask_ = 0u;
    std::vector<std::string> decoder_;

    struct SpecialEntry {
        std::string text;
        int32_t     id = 0;
    };
    std::vector<SpecialEntry> specials_by_first_[256];
};

} /* namespace sparkles */
