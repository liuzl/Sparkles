#pragma once
/*
 * Clean-room MIT, Zero-Dependency JSON Schema & json_object Constrained
 * Decoding Engine for Sparkles Serving Engine.
 *
 * Components:
 *   1. RegexNfa          — Thompson NFA compiler/matcher for JSON Schema
 *                          `pattern` & `format` (date, date-time, time, uuid, email).
 *                          Rejects unsupported constructs (lookarounds, backrefs, etc.)
 *                          with descriptive compile errors (never silently ignored).
 *   2. JsonSchemaGrammar — Compiles RFC 8259 / OpenAI Structured Outputs / Draft-7
 *                          JSON Schema (and generic json_object) into a compact IR
 *                          and drives a byte-level incremental parser state machine.
 *   3. VocabTrieIndex    — Compressed byte-trie (radix trie) over any SparklesTokenizer's
 *                          non-special vocabulary, computing packed allowed-token bitmasks
 *                          with sub-millisecond pruning on 262K-token vocabularies.
 *   4. ConstrainedDecodeSession — Thinking-aware per-request session supporting
 *                          reasoning models ([THINK]/[/THINK], <think>/</think>) with
 *                          zero mask overhead during unconstrained thinking and clean
 *                          EOS-only termination once the root JSON value completes.
 */

#include "sparkles_json.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace sparkles {

class SparklesTokenizer;

/* ============================================================================
 * 1. Thompson Regex NFA (Up to 512 states, zero per-step heap allocations)
 * ============================================================================ */

struct RegexStateSet {
    static constexpr uint32_t MAX_STATES = 512u;
    static constexpr uint32_t WORDS      = MAX_STATES / 64u;

    std::array<uint64_t, WORDS> bits{};

    bool empty() const {
        uint64_t acc = 0ull;
        for (uint64_t w : bits) acc |= w;
        return acc == 0ull;
    }

    bool test(uint32_t s) const {
        return (s < MAX_STATES) && (((bits[s >> 6] >> (s & 63u)) & 1ull) != 0ull);
    }

    void set(uint32_t s) {
        if (s < MAX_STATES) bits[s >> 6] |= (1ull << (s & 63u));
    }

    void or_with(const RegexStateSet& other) {
        for (uint32_t i = 0u; i < WORDS; ++i) bits[i] |= other.bits[i];
    }

    bool operator==(const RegexStateSet& o) const { return bits == o.bits; }
    bool operator!=(const RegexStateSet& o) const { return bits != o.bits; }
};

class RegexNfa {
public:
    static bool compile(std::string_view pattern, bool anchored, RegexNfa& out, std::string& err);

    const RegexStateSet& start_states() const { return start_; }
    bool is_accepting(const RegexStateSet& st) const { return st.test(accept_state_); }

    /* Advance NFA state set by a single raw UTF-8 byte of decoded string content. */
    RegexStateSet step_byte(const RegexStateSet& st, uint8_t b) const;

    /* Advance NFA state set by a UTF-8 byte sequence of decoded string content. */
    RegexStateSet step_bytes(const RegexStateSet& st, std::string_view bytes) const;

    /* Check whether at least one single-byte JSON escape (\", \\, \/, \b, \f, \n, \r, \t)
     * can legally advance the NFA from `st`. */
    bool allows_any_simple_escape(const RegexStateSet& st) const;

    /* Fill 256-bit bitmap of decoded bytes `b` that yield a non-empty next state. */
    void allowed_bytes_mask(const RegexStateSet& st, uint64_t out_mask[4]) const;

    uint32_t num_states() const { return (uint32_t)states_.size(); }

private:
    struct State {
        bool     is_byte   = false;
        uint32_t byte_next = 0u;
        uint64_t byte_mask[4]{}; /* 256-bit accepted byte set when is_byte == true */
        std::vector<uint32_t> eps;
    };

    std::vector<State>         states_;
    std::vector<RegexStateSet> eclose_;      /* eclose_[s] intersected with live_ */
    RegexStateSet              live_;
    RegexStateSet              start_;
    uint32_t                   accept_state_ = 0u;
    bool                       has_simple_escape_byte_ = false;
};

/* ============================================================================
 * 2. Compiled JSON Schema Grammar & Byte-Level Incremental Parser State
 * ============================================================================ */

class JsonSchemaGrammar {
public:
    static constexpr uint32_t MAX_NESTING_DEPTH = 32u;
    static constexpr uint32_t MAX_BRANCHES      = 64u;
    static constexpr uint16_t MAX_WS_RUN        = 128u;

    struct PropSpec {
        std::string key;
        std::string escaped_key; /* json_escape(key), e.g. "\"name\"" */
        uint32_t    schema_node = 0u;
        bool        required    = false;
    };

    struct ObjectSpec {
        std::vector<PropSpec> props;
        uint64_t              req_mask_lo       = 0ull; /* required mask for props[0..63] */
        std::vector<uint8_t>  req_extra;                /* required flags for props[64..] */
        bool                  allow_additional  = true;
        uint32_t              additional_node   = 0u;   /* schema node for additionalProperties */
    };

    struct ArraySpec {
        std::vector<uint32_t> prefix_items;
        bool                  has_items  = true;
        uint32_t              items_node = 0u;
        uint32_t              min_items  = 0u;
        int32_t               max_items  = -1; /* -1 = unlimited */
    };

    struct StringSpec {
        uint32_t min_len         = 0u;
        int32_t  max_len         = -1; /* -1 = unlimited */
        int32_t  regex_id        = -1; /* pattern regex NFA index */
        int32_t  format_regex_id = -1; /* format regex NFA index */
    };

    enum class NodeKind : uint8_t {
        ANY = 0,
        NULL_VAL,
        BOOL_VAL,
        INTEGER_VAL,
        NUMBER_VAL,
        STRING_VAL,
        OBJECT_VAL,
        ARRAY_VAL,
        LITERAL_VAL,
        ANY_OF,
        ONE_OF
    };

    struct SchemaNode {
        NodeKind              kind = NodeKind::ANY;
        uint32_t              spec_idx = 0u; /* index into objects_/arrays_/strings_/literals_ */
        std::vector<uint32_t> children;      /* for ANY_OF / ONE_OF */
    };

    /* Copy-on-write extension for frames needing >64 props, additionalProperties keys, or RegexState. */
    struct FrameExt {
        /* For STRING_VAL with regex/format */
        RegexStateSet regex_state{};
        RegexStateSet format_state{};
        bool          has_regex  = false;
        bool          has_format = false;
        /* For OBJECT_VAL with >64 props or allow_additional == true */
        std::vector<uint8_t>            seen_extra;
        std::vector<uint8_t>            cand_extra;
        std::unordered_set<std::string> used_extra_keys;
        std::string                     cur_key_buf;
        /* UTF-8 accumulator for multi-byte chars inside regex-constrained strings */
        char                            utf8_acc[4]{};
        uint8_t                         utf8_acc_len = 0u;

        bool operator==(const FrameExt& o) const;
    };

    struct Frame {
        uint32_t node_id = 0u;
        uint8_t  kind    = 0u;  /* active frame kind */
        uint8_t  phase   = 0u;  /* phase within kind */
        uint16_t sub     = 0u;  /* small phase data (lit_pos, utf8_rem/class, etc.) */
        uint32_t count   = 0u;  /* char_count / elem_count / key_byte_pos */
        uint32_t aux     = 0u;  /* active_prop_idx / u16_acc / one_of_id */
        uint64_t mask0   = 0ull;/* seen_props_mask (low 64) */
        uint64_t mask1   = 0ull;/* cand_props_mask (low 64) */
        std::shared_ptr<const FrameExt> ext;

        bool operator==(const Frame& o) const;
    };

    struct Branch {
        std::vector<Frame> stack;
        bool               root_started = false;
        bool               root_done    = false;
        uint16_t           ws_run       = 0u;

        bool operator==(const Branch& o) const;
    };

    struct ParserState {
        std::vector<Branch> branches;

        bool is_dead() const { return branches.empty(); }
    };

    /* Compile a JSON Schema object/boolean into an immutable JsonSchemaGrammar.
     * Returns nullptr and populates `err` on invalid or unsupported schemas. */
    static std::shared_ptr<const JsonSchemaGrammar> compile(
        const JsonValue& schema, std::string& err);

    /* Compile generic RFC 8259 JSON object (`{"type": "object"}`) grammar. */
    static std::shared_ptr<const JsonSchemaGrammar> compile_json_object(std::string& err);

    /* Initial parser state before any JSON bytes have been emitted. */
    ParserState initial_state() const;

    /* Advance parser state by one UTF-8 byte; returns false iff state becomes dead. */
    bool advance_byte(ParserState& st, uint8_t b) const;

    /* Advance parser state by a UTF-8 byte sequence; returns false iff state becomes dead. */
    bool advance_bytes(ParserState& st, std::string_view bytes) const;

    /* True iff the current state is a valid complete JSON value (EOS is legal now). */
    bool is_accepting(const ParserState& st) const;

    /* True iff the root JSON value is definitively complete and cannot legally accept
     * any further value bytes (only trailing whitespace or EOS remain). */
    bool is_definitively_complete(const ParserState& st) const;

    /* True iff the parser is unambiguously in a single unbounded, regex-free JSON string
     * or arbitrary object key body at UTF-8 boundary 0 — enables O(1) plain-string bitmask fast-path in VocabTrieIndex. */
    bool is_unbounded_plain_string(const ParserState& st) const;

    /* Compute 256-bit mask of bytes `b` for which advance_byte(st, b) could possibly succeed
     * (conservative superset used to prune dead trie branches at depth 1). */
    void allowed_next_bytes_hint(const ParserState& st, uint64_t out_mask[4]) const;

    uint32_t root_node() const { return root_node_; }
    uint32_t num_nodes() const { return (uint32_t)nodes_.size(); }

private:
    bool advance_branch_byte(const Branch& in, uint8_t b, std::vector<Branch>& out) const;
    void push_node_branches(Branch base, uint32_t node_id, std::vector<Branch>& out) const;
    void pop_completed_value(Branch br, std::vector<Branch>& out) const;
    void apply_one_of_filter(std::vector<Branch>& branches) const;
    void dedup_branches(std::vector<Branch>& branches) const;

    uint32_t                 root_node_ = 0u;
    uint32_t                 any_node_  = 0u;
    std::vector<SchemaNode>  nodes_;
    std::vector<ObjectSpec>  objects_;
    std::vector<ArraySpec>   arrays_;
    std::vector<StringSpec>  strings_;
    std::vector<std::string> literals_;
    std::vector<RegexNfa>    regexes_;
};

/* ============================================================================
 * 3. Compressed Byte-Trie VocabIndex (Built once per SparklesTokenizer)
 * ============================================================================ */

class VocabTrieIndex {
public:
    using DecodeTokenFn  = std::function<std::string(int32_t)>;
    using IsSpecialFn    = std::function<bool(int32_t)>;

    /* Build compressed byte-trie index over non-special tokens [0, vocab_size). */
    static std::shared_ptr<const VocabTrieIndex> build(
        uint32_t vocab_size,
        const DecodeTokenFn& decode_token_bytes,
        const IsSpecialFn& is_special_token);

    uint32_t vocab_size() const { return vocab_size_; }
    uint32_t mask_words() const { return (vocab_size_ + 31u) / 32u; }
    uint32_t num_nodes() const { return (uint32_t)nodes_.size(); }
    uint32_t num_indexed_tokens() const { return (uint32_t)leaf_tokens_.size(); }

    /* Compute packed allowed-token bitmask `out_mask[0..num_words-1]` via pruned byte-trie DFS.
     * Bit v == 1 iff non-special token v legally advances `state` in `grammar`.
     * Does NOT set special tokens (EOS / think_open); caller sets those separately. */
    void compute_mask(const JsonSchemaGrammar& grammar,
                      const JsonSchemaGrammar::ParserState& state,
                      uint32_t* out_mask,
                      uint32_t num_words) const;

    /* Brute-force reference mask computation (for exact parity testing only!). */
    void compute_mask_bruteforce(const JsonSchemaGrammar& grammar,
                                 const JsonSchemaGrammar::ParserState& state,
                                 uint32_t* out_mask,
                                 uint32_t num_words) const;

    /* Direct lookup of cached raw UTF-8 bytes for non-special token ID (empty for special/invalid). */
    std::string_view token_bytes(int32_t token_id) const;
    bool is_special(int32_t token_id) const;

    static bool is_plain_json_string_utf8(std::string_view s);

    /* Thread-safe lazy VocabTrieIndex lookup/build cached on any SparklesTokenizer. */
    static std::shared_ptr<const VocabTrieIndex> get_or_build(const SparklesTokenizer& tok);

private:
    struct TrieNode {
        uint32_t edge_off      = 0u;
        uint32_t edge_len      = 0u;
        uint32_t tok_begin     = 0u; /* direct tokens ending at this node */
        uint32_t tok_end       = 0u;
        uint32_t sub_tok_begin = 0u; /* contiguous range of ALL tokens in subtree */
        uint32_t sub_tok_end   = 0u;
        uint32_t child_begin   = 0u;
        uint32_t child_end     = 0u;
        uint8_t  has_non_plain       = 0u; /* subtree contains a token not in plain_string_mask_ */
        uint8_t  suffix_plain_ascii  = 0u; /* edge + entire subtree is pure ASCII [0x20..0x7F] \ {'"', '\\'} */
    };

    void dfs_node(uint32_t node_idx,
                  const JsonSchemaGrammar& grammar,
                  const JsonSchemaGrammar::ParserState& parent_state,
                  bool skip_plain_only_subtrees,
                  uint32_t* out_mask) const;

    uint32_t                 vocab_size_ = 0u;
    std::vector<TrieNode>    nodes_;
    std::string              edge_bytes_;
    std::vector<int32_t>     leaf_tokens_;
    std::vector<uint8_t>     child_first_byte_;
    std::vector<uint32_t>    child_node_idx_;
    std::vector<uint32_t>    plain_string_mask_; /* bit v = 1 iff token v is valid complete UTF-8 without ", \, <0x20 */

    /* Flat token-id -> bytes lookup for O(1) session.advance(token_id) */
    std::string              tok_bytes_arena_;
    std::vector<uint32_t>    tok_bytes_off_;
    std::vector<uint32_t>    tok_bytes_len_;
    std::vector<uint8_t>     tok_is_special_;
};

/* ============================================================================
 * 4. Thinking-Aware Constrained Decoding Session
 * ============================================================================ */

class ConstrainedDecodeSession {
public:
    enum class Phase : uint8_t {
        THINK_MAY_OPEN = 0, /* Step 0: allow think_open OR valid JSON start */
        IN_THINK,           /* Unconstrained thinking until think_close */
        JSON_BODY,          /* Enforcing JsonSchemaGrammar */
        EXPECT_EOS,         /* Root JSON complete -> allow ONLY EOS */
        DONE                /* EOS emitted */
    };

    ConstrainedDecodeSession(std::shared_ptr<const JsonSchemaGrammar> grammar,
                             std::shared_ptr<const VocabTrieIndex> vocab_trie,
                             std::vector<int32_t> eos_token_ids,
                             int32_t think_open_id,
                             int32_t think_close_id,
                             bool thinking_prefilled_open,
                             bool thinking_disabled);

    Phase phase() const { return phase_; }

    /* True iff logits MUST be masked on the upcoming sampling step.
     * False during IN_THINK and DONE -> zero CPU/GPU masking overhead! */
    bool needs_mask() const {
        return phase_ == Phase::THINK_MAY_OPEN ||
               phase_ == Phase::JSON_BODY ||
               phase_ == Phase::EXPECT_EOS;
    }

    /* Populate packed bitmask `mask_words[0..num_words-1]` for the current step.
     * Guaranteed NEVER to return an all-zero mask (falls back to EOS if needed). */
    void fill_allowed_mask(uint32_t* mask_words, uint32_t num_words) const;

    /* Advance session state after emitting `token_id`. */
    void advance(int32_t token_id);

    const JsonSchemaGrammar::ParserState& parser_state() const { return state_; }

private:
    bool is_eos(int32_t token_id) const;
    void set_eos_bits(uint32_t* mask_words, uint32_t num_words) const;

    std::shared_ptr<const JsonSchemaGrammar> grammar_;
    std::shared_ptr<const VocabTrieIndex>    vocab_trie_;
    std::vector<int32_t>                     eos_token_ids_;
    int32_t                                  think_open_id_  = -1;
    int32_t                                  think_close_id_ = -1;
    Phase                                    phase_          = Phase::JSON_BODY;
    JsonSchemaGrammar::ParserState           state_;
};

/* ============================================================================
 * 5. Shared HTTP Request Validation Helper (Chat Completions & Responses API)
 * ============================================================================ */

/* Parse & validate OpenAI `response_format` (Chat Completions) or `text.format`
 * (Responses API, flat_responses_api=true).
 * - If absent, null, or `{"type":"text"}`: leaves `out_grammar` null, `out_schema_json` empty, returns true.
 * - If `{"type":"json_object"}` or `{"type":"json_schema", ...}`: validates required fields,
 *   compiles `JsonSchemaGrammar`, populates `out_grammar` and Python-spaced `out_schema_json`, returns true.
 * - On any malformed or unsupported schema/format: populates `err` and returns false (HTTP 400). */
bool parse_and_compile_response_format(
    const JsonValue* fmt_v,
    bool flat_responses_api,
    std::shared_ptr<const JsonSchemaGrammar>& out_grammar,
    std::string& out_schema_json,
    std::string& err);

} /* namespace sparkles */
