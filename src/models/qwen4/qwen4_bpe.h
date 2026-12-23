#pragma once
/*
 * Self-contained, zero-dependency C++17 Qwen4 Tiktoken BPE Tokenizer,
 * Qwen4 Chat Protocol Encoder, and Streaming UTF-8 / <think> / <tool_call> Decoder.
 *
 * Implements sparkles::SparklesTokenizer and sparkles::SparklesStreamDecoder.
 * Matches HF Qwen/Qwen4-35B-A3B:
 *   - tiktoken.model (248,044 BPE ranks)
 *   - tokenizer_config.json (276 special/reserved slots -> 248,320 vocab)
 *   - tokenization_qwen4.py + encoding_qwen4.py chat protocol
 */

#include "core/sparkles_tokenizer.h"

#include <stdint.h>
#include <stddef.h>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

namespace sparkles {

class Qwen4Tokenizer : public SparklesTokenizer {
public:
    Qwen4Tokenizer() = default;

    /* Load tiktoken.model + tokenizer_config.json from tokenizer_dir */
    bool load(const std::string& tokenizer_dir) override;
    bool is_loaded() const override { return loaded_; }

    uint32_t vocab_size() const override { return (uint32_t)decoder_.size(); }
    int32_t  eos_id() const override { return eos_id_; }
    int32_t  pad_id() const { return pad_id_; }
    int32_t  im_start_id() const { return im_start_id_; }
    int32_t  im_end_id() const { return im_end_id_; }
    int32_t  think_open_id() const override { return think_open_id_; }
    int32_t  think_close_id() const override { return think_close_id_; }
    int32_t  tool_call_open_id() const override { return tool_call_open_id_; }
    int32_t  tool_call_close_id() const override { return tool_call_close_id_; }
    int32_t  vision_start_id() const { return vision_start_id_; }
    int32_t  vision_end_id() const { return vision_end_id_; }
    int32_t  image_pad_id() const { return image_pad_id_; }

    std::string summary_info() const override;
    const char* native_chat_template_alias() const override { return "qwen4"; }
    const char* native_chat_mode_name() const override { return "qwen4_native"; }
    bool        is_valid_reasoning_effort(const std::string& effort) const override {
        return effort.empty() || effort == "off" || effort == "low" ||
               effort == "high" || effort == "xhigh";
    }
    const char* valid_reasoning_efforts_desc() const override {
        return "off, low, high, xhigh";
    }

    /* Encode UTF-8 text to token IDs.
     * allow_special == false matches tiktoken disallowed_special=() (anti-injection for data).
     * allow_special == true  matches tiktoken allowed_special="all" (protocol scaffolding). */
    std::vector<int32_t> encode(std::string_view text, bool allow_special = true) const override;

    /* Bounded encode: appends into out, returning false immediately if out.size() exceeds max_tokens. */
    bool encode_bounded(std::string_view text, bool allow_special, size_t max_tokens,
                        std::vector<int32_t>& out) const override;

    /* Pure single-threaded unmemoized reference encoders (exposed for bit-exact parity tests). */
    std::vector<int32_t> encode_single_thread(std::string_view text, bool allow_special = true) const;
    bool encode_bounded_single_thread(std::string_view text, bool allow_special, size_t max_tokens,
                                      std::vector<int32_t>& out) const;

    /* Decode token ID(s) back to raw UTF-8 bytes */
    std::string decode_token_bytes(int32_t token_id) const override;
    std::string decode(const std::vector<int32_t>& token_ids, bool skip_special = false) const override;
    bool        is_special_token(int32_t token_id) const override;

    /* Render & tokenize OpenAI chat messages following exact Qwen4ChatEncoder protocol.
     * If max_tokens > 0 and token count exceeds max_tokens, stops early with truncated_by_limit=true. */
    RenderedChat apply_chat_template(const std::vector<ChatMessage>& messages,
                                     const ChatTemplateOptions& opts = ChatTemplateOptions{},
                                     size_t max_tokens = 0u) const override;

    void annotate_jinja_render(RenderedChat& rendered) const override;

    /* Build canonical visible transcript key for a completed assistant turn (strips <think>...</think>,
     * trims outer whitespace matching Qwen4ChatEncoder, stops strictly before <|im_end|>). */
    std::string build_completed_turn_visible_key(const std::string& visible_prefix_before_gen,
                                                 const std::vector<int32_t>& generated_tokens,
                                                 bool thinking_prefilled_open) const override;

    std::unique_ptr<SparklesStreamDecoder> create_stream_decoder(
        const StreamDecoderOptions& opts) const override;

private:
    bool encode_bounded_impl(std::string_view text, bool allow_special, size_t max_tokens,
                             bool allow_parallel, bool use_cache, std::vector<int32_t>& out) const;
    bool encode_ordinary_bounded_impl(std::string_view text, size_t max_tokens,
                                      bool allow_parallel, bool use_cache,
                                      std::vector<int32_t>& out) const;
    void bpe_merge_piece(std::string_view piece, std::vector<int32_t>& out) const;
    void bpe_merge_piece_cached(std::string_view piece, std::vector<int32_t>& out) const;
    int32_t lookup_piece(std::string_view sv) const;

    bool loaded_ = false;
    uint32_t num_base_tokens_ = 0u;
    uint64_t cache_gen_id_    = 0ull;
    int32_t eos_id_         = 248046;
    int32_t pad_id_         = 248044;
    int32_t im_start_id_    = 248045;
    int32_t im_end_id_      = 248046;
    int32_t think_open_id_      = 248068;
    int32_t think_close_id_     = 248069;
    int32_t tool_call_open_id_  = 248058;
    int32_t tool_call_close_id_ = 248059;
    int32_t vision_start_id_    = 248053;
    int32_t vision_end_id_      = 248054;
    int32_t image_pad_id_       = 248056;

    /* Compact flat hash table for zero-alloc O(1) string_view BPE lookup in C++17 */
    std::vector<uint8_t>  vocab_arena_;
    struct HashSlot {
        uint64_t hash   = 0ull;
        uint32_t offset = 0u;
        uint16_t len    = 0u;
        int32_t  id     = -1;
    };
    std::vector<HashSlot> hash_table_;
    uint32_t              hash_mask_ = 0u;
    std::vector<std::string> decoder_;

    struct SpecialEntry {
        std::string text;
        int32_t     id = 0;
    };
    std::vector<SpecialEntry> specials_by_first_[256];
    uint8_t                   has_special_first_[256]{};
};

/* Streaming UTF-8 + <think>...</think> + Qwen4 <tool_call> Partial JSON + Stop-Sequence processor */
class StreamTextDecoder : public SparklesStreamDecoder {
public:
    using Delta = StreamDelta;

    StreamTextDecoder(const Qwen4Tokenizer* tok,
                      bool start_in_think,
                      std::vector<std::string> stop_seqs,
                      bool skip_special_in_text = true,
                      bool split_think = true,
                      bool parse_tool_calls = false,
                      ToolParamSchemaMap tool_param_types = {},
                      uint64_t call_id_seed = 0ull,
                      ToolPolicy tool_policy = {});

    /* Push one generated token ID; emits strictly valid UTF-8 deltas and incremental JSON tool-call deltas. */
    Delta push_token(int32_t token_id) override;

    /* Flush any buffered text at end of generation (replaces incomplete UTF-8 tails with U+FFFD). */
    Delta finish() override;

    bool has_tool_calls() const override { return !completed_calls_.empty(); }
    bool has_tool_error() const override { return !tc_error_.empty(); }
    const std::string& tool_error() const override { return tc_error_; }
    const std::vector<CompletedToolCall>& completed_tool_calls() const override { return completed_calls_; }

private:
    enum TcState {
        TC_OUTSIDE = 0,
        TC_WAIT_FUNC,
        TC_WAIT_PARAM,
        TC_STREAM_STRING_VAL,
        TC_BUFFER_TYPED_VAL,
        TC_WAIT_CLOSE
    };

    const Qwen4Tokenizer*    tok_ = nullptr;
    bool                     in_think_ = false;
    bool                     skip_special_ = true;
    bool                     split_think_ = true;
    bool                     parse_tool_calls_ = false;
    ToolParamSchemaMap       tool_param_types_;
    uint64_t                 call_id_seed_ = 0ull;
    ToolPolicy               tool_policy_;
    std::vector<std::string> stop_seqs_;
    size_t                   max_stop_len_ = 0;

    std::string              utf8_buf_;
    std::string              pending_reasoning_;
    std::string              pending_content_;

    TcState                  tc_state_ = TC_OUTSIDE;
    uint32_t                 tc_next_index_ = 0u;
    uint32_t                 tc_cur_index_ = 0u;
    std::string              tc_cur_id_;
    std::string              tc_cur_name_;
    std::string              tc_cur_key_;
    std::string              tc_cur_param_type_;
    uint32_t                 tc_param_count_ = 0u;
    bool                     tc_opened_ = false;
    bool                     tc_closed_ = false;
    bool                     tc_param_at_start_ = false;
    std::string              tc_buf_;
    std::string              tc_raw_body_;
    std::string              tc_cur_args_json_;
    std::string              tc_error_;
    std::vector<CompletedToolCall> completed_calls_;

    bool in_param_value() const {
        return tc_state_ == TC_STREAM_STRING_VAL || tc_state_ == TC_BUFFER_TYPED_VAL;
    }

    static std::string extract_valid_utf8(std::string& buf, bool flush_all);
    bool check_and_flush_buffer(std::string& buf, std::string& out, bool flush_all);
    void advance_tool_parser(Delta& d, bool closing_tag, bool is_eof = false);
    std::string lookup_param_type(const std::string& fn, const std::string& key) const;
    static std::string decode_typed_param_json(const std::string& raw, const std::string& schema_type);
};

} /* namespace sparkles */
