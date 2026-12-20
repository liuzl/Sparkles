#pragma once
/*
 * Pure C++17 ByteLevel BPE Tokenizer (o200k Unicode 16.0 pre-tokenizer,
 * 202,048 vocab = 200,000 base BPE + 2,048 added special tokens),
 * Muse-Glimmer-1.5 Chat Protocol Renderer, and Multi-Recipient Streaming
 * Reasoning / ATEM Tool-Call Decoder.
 *
 * Implements sparkles::SparklesTokenizer and sparkles::SparklesStreamDecoder.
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

class GlimmerTokenizer final : public SparklesTokenizer {
public:
    /* Standard Muse-Glimmer-1.5 special-token IDs (overridden from tokenizer.json if present). */
    int32_t id_bos         = 200000;
    int32_t id_eos         = 200001;
    int32_t id_eom         = 200007;
    int32_t id_eot         = 200008;
    int32_t id_pad         = 200018;
    int32_t id_start       = 200022;
    int32_t id_message     = 200023;
    int32_t id_image_start = 200080;
    int32_t id_image_end   = 200081;
    int32_t id_vid_start   = 200082;
    int32_t id_vid_end     = 200083;
    int32_t id_vid_sep     = 200087;
    int32_t id_image       = 200090;
    int32_t id_video       = 200091;
    int32_t id_patch       = 200092;

    GlimmerTokenizer() = default;

    bool load(const std::string& tokenizer_dir) override;
    bool is_loaded() const override { return loaded_; }

    uint32_t vocab_size() const override { return vocab_size_; }
    int32_t  eos_id() const override { return id_eos; }
    int32_t  eot_id() const { return id_eot; }
    int32_t  bos_id() const { return id_bos; }
    int32_t  eom_id() const { return id_eom; }

    std::string summary_info() const override;

    const char* native_chat_template_alias() const override { return "muse_glimmer"; }
    const char* native_chat_mode_name() const override { return "muse_glimmer_native"; }

    bool is_valid_reasoning_effort(const std::string& effort) const override {
        return effort.empty() || effort == "off" || effort == "none" ||
               effort == "low" || effort == "medium" || effort == "high" || effort == "xhigh";
    }
    const char* valid_reasoning_efforts_desc() const override {
        return "off, none, low, medium, high, xhigh";
    }

    /* Encode UTF-8 text to token IDs with per-segment special-token control.
     * Note: Does NOT auto-prepend BOS; apply_chat_template() explicitly emits id_bos. */
    std::vector<int32_t> encode(std::string_view text, bool allow_special = true) const override;
    bool encode_bounded(std::string_view text, bool allow_special, size_t max_tokens,
                        std::vector<int32_t>& out) const override;

    /* Exact Muse-Glimmer o200k Unicode 16.0 pre-tokenizer splitter (exposed for unit tests). */
    std::vector<std::string_view> pretokenize(std::string_view text) const;

    std::string decode_token_bytes(int32_t token_id) const override;
    std::string decode(const std::vector<int32_t>& token_ids, bool skip_special = false) const override;
    bool        is_special_token(int32_t token_id) const override;

    /* Native Muse-Glimmer chat template renderer matching chat_template.jinja:
     *   - Neutralizes `<|`, `<image>`, `<video>` in caller-supplied text via esc().
     *   - Maps reasoning_effort: low=8, medium=32, high=256, xhigh=512 (default xhigh=512).
     *   - When thinking is explicitly disabled (enable_thinking == 0, or reasoning_effort
     *     is "off"/"none"): uses Reasoning strength: 8 (low) unless an explicit valid
     *     level was set, and when add_generation_prompt == true prefills
     *     `<|start|>assistant to=user<|message|>` so generation starts directly in the
     *     visible user-facing response channel (bypassing `to=self` reasoning).
     */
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
    struct PieceSlot {
        uint64_t hash   = 0ull;
        uint32_t offset = 0u;
        uint32_t len    = 0u;
        int32_t  id     = -1;
    };

    struct MergeSlot {
        uint64_t key       = 0ull; /* ((uint64_t)(uint32_t)a << 32) | (uint32_t)b */
        uint32_t rank      = 0u;
        int32_t  merged_id = -1;
    };

    struct TrieNode {
        int32_t  token_id = -1;
        std::vector<std::pair<uint8_t, uint32_t>> children;
    };

    bool    load_tokenizer_json(const std::string& path);
    void    register_special_token(const std::string& str, int32_t id, bool is_special);
    void    build_special_trie();
    int32_t lookup_base_piece(std::string_view sv) const;
    bool    lookup_merge(int32_t a, int32_t b, uint32_t& rank, int32_t& merged_id) const;
    void    encode_bpe_chunk(std::string_view chunk, std::vector<int32_t>& out) const;
    size_t  match_special_at(std::string_view text, size_t pos, int32_t& out_id) const;

    bool     loaded_        = false;
    bool     ignore_merges_ = false;
    uint32_t vocab_size_    = 0u;
    uint32_t base_vocab_sz_ = 0u;
    uint32_t merge_count_   = 0u;

    std::vector<std::string> id_to_bytes_;
    std::vector<uint8_t>     is_special_flag_;

    /* Base BPE vocab: raw bytes -> token_id (special tokens strictly excluded) */
    std::vector<uint8_t>   vocab_arena_;
    std::vector<PieceSlot> piece_hash_;
    uint32_t               piece_mask_ = 0u;
    int32_t                byte_token_id_[256]{};

    /* Pair merge table: (id_a, id_b) -> (rank, merged_id) */
    std::vector<MergeSlot> merge_hash_;
    uint32_t               merge_mask_ = 0u;

    /* Special tokens: fast leading-byte filter + byte trie for longest-first matching */
    std::unordered_map<std::string, int32_t> special_map_;
    bool                                     special_first_byte_[256]{};
    std::vector<TrieNode>                    special_trie_;
};

} /* namespace sparkles */
