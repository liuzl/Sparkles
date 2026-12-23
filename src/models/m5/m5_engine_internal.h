#pragma once
/*
 * Internal CUDA Engine Structures & Weight-Loading Helpers shared between
 * m5_engine.cu (Wave 1) and m5_mtp.cu (Wave 2).
 */

#include "m5_config.h"
#include "m5_kernels.h"
#include "m5_mtp.h"
#include "m5_safetensors.h"
#include "m5_vision.h"
#include "core/suffix_draft.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

struct M5ConsensusSuffixMatch {
    static constexpr int MAX_TOKENS = 32;
    int32_t tokens[MAX_TOKENS] = {};
    int     count              = 0; /* consensus-approved continuation tokens */
    int     raw_count          = 0; /* total available continuation tokens */
    int     match_len          = 0; /* longest matched suffix length (2 or 3..64) */
    int     n_ties             = 0; /* number of tied longest matches */
};

/* Zero-VRAM CPU 2-gram + 3-gram consensus SuffixIndex tailored for hybrid MTP-7:
 *   - Distinguishes unanimous structural/verbatim spans (e.g. JSON keys, repeated code)
 *     from diverging variable fields (changing numbers/identifiers) via tie consensus.
 *   - Supports read-only virtual-tail lookup (hist_ || extra[0..n_extra-1]) in <0.01 ms
 *     for Tier-1 MTP-3 + ConsensusSuffix tail extension without mutating history.
 *   - Lazy hash-table allocation (0 bytes for idle slots) + O(1) duplicate suppression. */
class M5ConsensusSuffix {
public:
    static constexpr int MAX_MATCH   = 64;
    static constexpr int BUCKETS     = 65536;
    static constexpr int MAX_PROBE   = 64;
    static constexpr int MAX_TIES    = 16;
    static constexpr int DEFAULT_CAP = 131072;

    explicit M5ConsensusSuffix(int cap_tokens = DEFAULT_CAP)
        : cap_tokens_(std::max(cap_tokens, 64)) {}

    void reset() noexcept {
        hist_.clear();
        prev3_.clear();
        prev2_.clear();
        prev1_.clear();
        origin_pos_ = 0;
        next_pos_   = 0u;
        last_tok_   = -1;
        has_repeat_ = false;
        if (!head3_.empty()) bump_gen();
    }

    void append(int start_pos, const int32_t* tokens, size_t n) {
        if (n == 0u || tokens == nullptr || start_pos < 0) return;
        ensure_tables();
        if (hist_.empty()) {
            origin_pos_ = start_pos;
        }
        const int rel = start_pos - origin_pos_;
        if (rel < 0 || rel > static_cast<int>(hist_.size())) {
            hist_.clear();
            prev3_.clear();
            prev2_.clear();
            prev1_.clear();
            origin_pos_ = start_pos;
            bump_gen();
        } else if (rel < static_cast<int>(hist_.size())) {
            hist_.resize(static_cast<size_t>(rel));
            rebuild_index();
        }

        const size_t old_n = hist_.size();
        hist_.reserve(old_n + n);
        prev3_.reserve(old_n + n);
        prev2_.reserve(old_n + n);
        prev1_.reserve(old_n + n);
        for (size_t i = 0u; i < n; ++i) {
            const int idx = static_cast<int>(hist_.size());
            hist_.push_back(tokens[i]);
            prev3_.push_back(-1);
            prev2_.push_back(-1);
            prev1_.push_back(-1);
            index_pos(idx);
        }

        if (static_cast<int>(hist_.size()) > cap_tokens_) {
            const int keep = cap_tokens_ / 2;
            const int drop = static_cast<int>(hist_.size()) - keep;
            hist_.erase(hist_.begin(), hist_.begin() + drop);
            origin_pos_ += drop;
            rebuild_index();
        }
        next_pos_ = static_cast<uint32_t>(start_pos) + static_cast<uint32_t>(n);
        last_tok_ = tokens[n - 1u];
    }

    void observe_span(uint32_t start_pos, const int32_t* tokens, uint32_t n) {
        if (n == 0u || tokens == nullptr) return;
        if (start_pos + n <= next_pos_) {
            /* Already observed up to next_pos_; suppress duplicate append/rebuild! */
            return;
        }
        if (start_pos < next_pos_) {
            const uint32_t skip = next_pos_ - start_pos;
            tokens    += skip;
            n         -= skip;
            start_pos  = next_pos_;
        }
        append(static_cast<int>(start_pos), tokens, static_cast<size_t>(n));
    }

    void observe_cur(uint32_t base_pos, int32_t cur_tok) {
        if (next_pos_ != base_pos + 1u || last_tok_ != cur_tok) {
            append(static_cast<int>(base_pos), &cur_tok, 1u);
        }
    }

    void observe_emitted(uint32_t base_pos, const int32_t* emitted, uint32_t emit_cnt) {
        if (emit_cnt == 0u || emitted == nullptr) return;
        append(static_cast<int>(base_pos + 1u), emitted, static_cast<size_t>(emit_cnt));
    }

    M5ConsensusSuffixMatch lookup_with_extra(const int32_t* extra, int n_extra,
                                             int max_tokens, bool allow_2gram = true,
                                             int32_t min_normal_tok = 0) const noexcept {
        M5ConsensusSuffixMatch out{};
        if (max_tokens <= 0 || head3_.empty() || !has_repeat_) return out;
        const int hlen = static_cast<int>(hist_.size());
        const int elen = (extra != nullptr && n_extra > 0) ? n_extra : 0;
        const int qlen = hlen + elen;
        if (hlen < 3 || qlen < 3) return out;

        auto qget = [&](int i) noexcept -> int32_t {
            return (i < hlen) ? hist_[static_cast<size_t>(i)] : extra[i - hlen];
        };

        const int32_t t0 = qget(qlen - 1);
        const int32_t t1 = qget(qlen - 2);
        const int max_p  = (elen == 0) ? (hlen - 2) : (hlen - 1);
        if (max_p < 1) return out;

        std::array<int, MAX_TIES> ties{};
        int n_ties  = 0;
        int best_ml = 0;

        /* 1. Longest 3+-gram match */
        if (qlen >= 4 && max_p >= 2) {
            const int32_t  t2 = qget(qlen - 3);
            const uint32_t h3 = hash3(t2, t1, t0) & static_cast<uint32_t>(BUCKETS - 1);
            if (head3_gen_[h3] == gen_) {
                int probed = 0;
                for (int p = head3_[h3]; p >= 2 && probed < MAX_PROBE;
                     p = prev3_[static_cast<size_t>(p)], ++probed) {
                    if (p > max_p) continue;
                    if (hist_[static_cast<size_t>(p)] != t0 ||
                        hist_[static_cast<size_t>(p - 1)] != t1 ||
                        hist_[static_cast<size_t>(p - 2)] != t2) {
                        continue;
                    }
                    const int max_back = std::min({MAX_MATCH, p + 1, qlen});
                    int ml = 3;
                    while (ml < max_back &&
                           hist_[static_cast<size_t>(p - ml)] == qget(qlen - 1 - ml)) {
                        ++ml;
                    }
                    if (ml > best_ml) {
                        best_ml = ml;
                        ties[0] = p;
                        n_ties  = 1;
                    } else if (ml == best_ml && n_ties < MAX_TIES) {
                        ties[static_cast<size_t>(n_ties++)] = p;
                    }
                }
            }
        }

        /* 2. High-multiplicity 2-gram fallback (catches repeating structured separators after novel values) */
        if (best_ml < 3 && allow_2gram) {
            const uint32_t h2 = hash2(t1, t0) & static_cast<uint32_t>(BUCKETS - 1);
            if (head2_gen_[h2] == gen_) {
                int probed = 0;
                for (int p = head2_[h2]; p >= 1 && probed < MAX_PROBE;
                     p = prev2_[static_cast<size_t>(p)], ++probed) {
                    if (p > max_p) continue;
                    if (hist_[static_cast<size_t>(p)] != t0 ||
                        hist_[static_cast<size_t>(p - 1)] != t1) {
                        continue;
                    }
                    if (n_ties < MAX_TIES) {
                        ties[static_cast<size_t>(n_ties++)] = p;
                    } else {
                        break;
                    }
                }
                if (n_ties >= 3) {
                    best_ml = 2;
                } else {
                    n_ties = 0;
                }
            }
        }

        /* 3. 100%-unanimous 1-gram structural anchor (ONLY when >= 4 recent occurrences all agree 100%!) */
        if (best_ml < 2 && allow_2gram) {
            const uint32_t h1 = hash1(t0) & static_cast<uint32_t>(BUCKETS - 1);
            if (head1_gen_[h1] == gen_) {
                int probed = 0;
                for (int p = head1_[h1]; p >= 0 && probed < MAX_PROBE;
                     p = prev1_[static_cast<size_t>(p)], ++probed) {
                    if (p > max_p) continue;
                    if (hist_[static_cast<size_t>(p)] != t0) continue;
                    if (n_ties < MAX_TIES) {
                        ties[static_cast<size_t>(n_ties++)] = p;
                    } else {
                        break;
                    }
                }
                if (n_ties >= 4) {
                    best_ml = 1;
                } else {
                    n_ties = 0;
                }
            }
        }

        if (best_ml < 1 || n_ties == 0) return out;

        const int cap = std::min(max_tokens, M5ConsensusSuffixMatch::MAX_TOKENS);
        out.match_len = best_ml;
        out.n_ties    = n_ties;

        std::array<int, MAX_TIES> active = ties;
        int  n_active     = n_ties;
        bool consensus_ok = true;
        for (int k = 0; k < cap && n_active > 0; ++k) {
            std::array<int32_t, MAX_TIES> vals{};
            std::array<int, MAX_TIES>     freqs{};
            int uniq         = 0;
            int valid_active = 0;
            for (int i = 0; i < n_active; ++i) {
                const int at = active[static_cast<size_t>(i)] + 1 + k;
                if (at >= hlen) continue;
                const int32_t tok = hist_[static_cast<size_t>(at)];
                if (tok < 0) continue;
                ++valid_active;
                int found = -1;
                for (int u = 0; u < uniq; ++u) {
                    if (vals[static_cast<size_t>(u)] == tok) {
                        found = u;
                        break;
                    }
                }
                if (found >= 0) {
                    ++freqs[static_cast<size_t>(found)];
                } else {
                    vals[static_cast<size_t>(uniq)]  = tok;
                    freqs[static_cast<size_t>(uniq)] = 1;
                    ++uniq;
                }
            }
            if (uniq == 0 || valid_active == 0) break;
            int best_u = 0;
            for (int u = 1; u < uniq; ++u) {
                if (freqs[static_cast<size_t>(u)] > freqs[static_cast<size_t>(best_u)]) {
                    best_u = u;
                }
            }
            const int32_t pick      = vals[static_cast<size_t>(best_u)];
            const int     best_freq = freqs[static_cast<size_t>(best_u)];
            out.tokens[k]           = pick;
            out.raw_count           = k + 1;

            if (consensus_ok) {
                bool step_ok = false;
                if (pick < min_normal_tok) {
                    /* Never cross Tekken special/control token boundaries ([/INST], [THINK], </s>, etc.) */
                    step_ok = false;
                } else if (best_ml == 1) {
                    step_ok = (valid_active >= 4 && best_freq == valid_active);
                } else if (best_ml == 2) {
                    step_ok = (valid_active >= 3 && best_freq * 10 >= valid_active * 9);
                } else if (valid_active >= 2) {
                    step_ok = (best_ml >= 4) ? (best_freq * 4 >= valid_active * 3)
                                             : (best_freq * 5 >= valid_active * 4);
                } else {
                    /* Single prior occurrence: require strong verbatim match (>= 12 tokens) to reject
                     * short prompt echoes inside [THINK] that diverge right after the echoed phrase! */
                    step_ok = (best_ml >= 12);
                }
                if (step_ok) {
                    out.count = k + 1;
                } else {
                    consensus_ok = false;
                }
            }

            int next_active = 0;
            for (int i = 0; i < n_active; ++i) {
                const int p  = active[static_cast<size_t>(i)];
                const int at = p + 1 + k;
                if (at < hlen && hist_[static_cast<size_t>(at)] == pick) {
                    active[static_cast<size_t>(next_active++)] = p;
                }
            }
            n_active = next_active;
        }
        return out;
    }

    size_t size() const noexcept { return hist_.size(); }
    bool   has_repeat() const noexcept { return has_repeat_; }

private:
    static constexpr uint32_t hash3(int32_t a, int32_t b, int32_t c) noexcept {
        uint64_t x = static_cast<uint64_t>(static_cast<uint32_t>(a)) * 0x9e3779b185ebca87ull;
        x ^= static_cast<uint64_t>(static_cast<uint32_t>(b)) * 0xc2b2ae3d27d4eb4full;
        x ^= static_cast<uint64_t>(static_cast<uint32_t>(c)) * 0x165667b19e3779f9ull;
        x ^= x >> 33;
        x *= 0xff51afd7ed558ccdull;
        x ^= x >> 33;
        return static_cast<uint32_t>(x);
    }

    static constexpr uint32_t hash2(int32_t a, int32_t b) noexcept {
        uint64_t x = static_cast<uint64_t>(static_cast<uint32_t>(a)) * 0x9e3779b185ebca87ull;
        x ^= static_cast<uint64_t>(static_cast<uint32_t>(b)) * 0xc2b2ae3d27d4eb4full;
        x ^= x >> 33;
        x *= 0xff51afd7ed558ccdull;
        x ^= x >> 33;
        return static_cast<uint32_t>(x);
    }

    static constexpr uint32_t hash1(int32_t a) noexcept {
        uint64_t x = static_cast<uint64_t>(static_cast<uint32_t>(a)) * 0x9e3779b185ebca87ull;
        x ^= x >> 33;
        x *= 0xff51afd7ed558ccdull;
        x ^= x >> 33;
        return static_cast<uint32_t>(x);
    }

    void ensure_tables() {
        if (head3_.empty()) {
            head3_.assign(static_cast<size_t>(BUCKETS), -1);
            head3_gen_.assign(static_cast<size_t>(BUCKETS), 0u);
            head2_.assign(static_cast<size_t>(BUCKETS), -1);
            head2_gen_.assign(static_cast<size_t>(BUCKETS), 0u);
            head1_.assign(static_cast<size_t>(BUCKETS), -1);
            head1_gen_.assign(static_cast<size_t>(BUCKETS), 0u);
            gen_ = 1u;
        }
    }

    void bump_gen() noexcept {
        ++gen_;
        if (gen_ == 0u) {
            std::fill(head3_gen_.begin(), head3_gen_.end(), 0u);
            std::fill(head2_gen_.begin(), head2_gen_.end(), 0u);
            std::fill(head1_gen_.begin(), head1_gen_.end(), 0u);
            gen_ = 1u;
        }
    }

    void index_pos(int idx) noexcept {
        if (idx >= 0) {
            const uint32_t h1 = hash1(hist_[static_cast<size_t>(idx)]) & static_cast<uint32_t>(BUCKETS - 1);
            prev1_[static_cast<size_t>(idx)] = (head1_gen_[h1] == gen_) ? head1_[h1] : -1;
            head1_[h1]     = idx;
            head1_gen_[h1] = gen_;
        }
        if (idx >= 1) {
            const uint32_t h2 =
                hash2(hist_[static_cast<size_t>(idx - 1)], hist_[static_cast<size_t>(idx)]) &
                static_cast<uint32_t>(BUCKETS - 1);
            const int prev_h2 = (head2_gen_[h2] == gen_) ? head2_[h2] : -1;
            prev2_[static_cast<size_t>(idx)] = prev_h2;
            head2_[h2]     = idx;
            head2_gen_[h2] = gen_;
            if (!has_repeat_ && prev_h2 >= 1 &&
                hist_[static_cast<size_t>(prev_h2)] == hist_[static_cast<size_t>(idx)] &&
                hist_[static_cast<size_t>(prev_h2 - 1)] == hist_[static_cast<size_t>(idx - 1)]) {
                has_repeat_ = true;
            }
        }
        if (idx >= 2) {
            const uint32_t h3 =
                hash3(hist_[static_cast<size_t>(idx - 2)],
                      hist_[static_cast<size_t>(idx - 1)],
                      hist_[static_cast<size_t>(idx)]) &
                static_cast<uint32_t>(BUCKETS - 1);
            prev3_[static_cast<size_t>(idx)] = (head3_gen_[h3] == gen_) ? head3_[h3] : -1;
            head3_[h3]     = idx;
            head3_gen_[h3] = gen_;
        }
    }

    void rebuild_index() noexcept {
        bump_gen();
        has_repeat_ = false;
        prev3_.assign(hist_.size(), -1);
        prev2_.assign(hist_.size(), -1);
        prev1_.assign(hist_.size(), -1);
        const int n = static_cast<int>(hist_.size());
        for (int i = 0; i < n; ++i) index_pos(i);
    }

    int                   cap_tokens_ = DEFAULT_CAP;
    int                   origin_pos_ = 0;
    uint32_t              next_pos_   = 0u;
    int32_t               last_tok_   = -1;
    uint16_t              gen_        = 1u;
    bool                  has_repeat_ = false;
    std::vector<int32_t>  hist_;
    std::vector<int32_t>  prev3_;
    std::vector<int32_t>  prev2_;
    std::vector<int32_t>  prev1_;
    std::vector<int32_t>  head3_;
    std::vector<uint16_t> head3_gen_;
    std::vector<int32_t>  head2_;
    std::vector<uint16_t> head2_gen_;
    std::vector<int32_t>  head1_;
    std::vector<uint16_t> head1_gen_;
};

struct M5LayerWeights {
    M5LayerType type     = M5_LAYER_GDP;
    uint32_t    attn_idx = UINT32_MAX;
    uint32_t    gdp_idx  = UINT32_MAX;
    uint32_t    moe_idx  = UINT32_MAX;

    /* Wide Residual R=3 connection around the primary mixer/MLP */
    const float*         read_logit       = nullptr; /* [R] FP32 */
    const float*         write_logit      = nullptr; /* [R] FP32 */
    const float*         retention_logit  = nullptr; /* [R] FP32 or nullptr */
    const __nv_bfloat16* input_ln_w       = nullptr; /* [H] BF16 */

    /* GDP (linear_attention / shortcut_moe_gdp) */
    sparkles::m5::M5LinearWeight gdp_in_proj{};
    const __nv_bfloat16*         gdp_conv_w  = nullptr; /* [conv_dim, conv_k] */
    const float*                 gdp_A_log   = nullptr; /* [n_heads] */
    const float*                 gdp_dt_bias = nullptr; /* [n_heads] */
    const __nv_bfloat16*         gdp_norm_w  = nullptr; /* [value_dim] */
    sparkles::m5::M5LinearWeight gdp_out_proj{};

    /* Attention (full_attention / shortcut_moe_attn) */
    bool                         fused_qkv = false;
    sparkles::m5::M5LinearWeight qkv_proj{};
    sparkles::m5::M5LinearWeight q_proj{};
    sparkles::m5::M5LinearWeight k_proj{};
    sparkles::m5::M5LinearWeight v_proj{};
    sparkles::m5::M5LinearWeight o_proj{};
    bool                         has_indexer = false;
    bool                         idx_multi_head = false;
    uint32_t                     idx_n_heads    = 1u;
    const __nv_bfloat16*         idx_q_norm_w   = nullptr; /* [H] LayerNorm weight (DSA) */
    const __nv_bfloat16*         idx_q_norm_b   = nullptr; /* [H] LayerNorm bias   (DSA) */
    sparkles::m5::M5LinearWeight idx_q_proj{};             /* [idx_n_heads * idx_dim, H] */
    sparkles::m5::M5LinearWeight idx_k_proj{};             /* [idx_dim, H] */
    const __nv_bfloat16*         idx_k_norm_w   = nullptr; /* [idx_dim] LayerNorm weight (DSA) */
    const __nv_bfloat16*         idx_k_norm_b   = nullptr; /* [idx_dim] LayerNorm bias   (DSA) */
    sparkles::m5::M5LinearWeight idx_w_proj{};             /* [idx_n_heads, H] (DSA) */

    /* Dense MLP (mlp) */
    sparkles::m5::M5LinearWeight mlp_up_proj{};
    sparkles::m5::M5LinearWeight mlp_down_proj{};

    /* Shortcut Latent MoE (shortcut_moe_attn / shortcut_moe_gdp) */
    const float*                  shortcut_read_logit  = nullptr; /* [R] FP32 */
    const __nv_bfloat16*          shortcut_input_ln_w  = nullptr; /* [H] BF16 */
    const __nv_bfloat16*          pre_moe_ln_w         = nullptr; /* [H] BF16 */
    const float*                  moe_read_logit       = nullptr; /* [R] FP32 */
    const float*                  moe_write_logit      = nullptr; /* [R] FP32 */
    const float*                  moe_retention_logit  = nullptr; /* [R] FP32 or nullptr */
    const __nv_bfloat16*          gate_w_bf16          = nullptr; /* [E, H] */
    const float*                  gate_w_fp32          = nullptr; /* [E, H] or nullptr */
    const float*                  e_score_bias         = nullptr; /* [E] FP32 or nullptr */
    sparkles::m5::M5LinearWeight  fc1_latent_proj{};
    sparkles::m5::M5ExpertWeights experts{};
    const __nv_bfloat16*          fc2_norm_w           = nullptr; /* [latent_dim] or nullptr */
    sparkles::m5::M5LinearWeight  fc2_latent_proj{};
    sparkles::m5::M5LinearWeight  shared_up_proj{};
    sparkles::m5::M5LinearWeight  shared_down_proj{};
    const __nv_bfloat16*          shortcut_post_norm_w = nullptr; /* [H] or nullptr */
};

struct M5Engine;

struct M5Step1ReplayCache {
    bool           valid            = false;
    int32_t        token            = 0;
    uint32_t       pos              = 0u;
    bool           has_greedy       = false;
    int32_t        greedy_token     = 0;
    /* Lazily allocated on first T==1 post-snapshot capture; freed in m5_engine_free_snapshot. */
    uint8_t*       d_post_gdp_bytes = nullptr;
    size_t         post_gdp_bytes   = 0u;
    uint8_t*       d_kv_slice       = nullptr;
    size_t         kv_slice_bytes   = 0u;
    __nv_bfloat16* d_final_hidden   = nullptr;
    uint32_t       hidden_size      = 0u;
};

struct M5StateSnapshot {
    M5Engine*             owner_eng            = nullptr;
    uint64_t              content_gen          = 0ull;
    uint32_t              num_gdp_layers       = 0u;
    size_t                conv_bytes_per_layer = 0u;
    size_t                ssm_bytes_per_layer  = 0u;
    size_t                gdp_total_bytes      = 0u;
    /* Contiguous device allocation for 1-launch GPU gather/scatter (replaces pageable vector). */
    uint8_t*              d_gdp_bytes          = nullptr;
    bool                  has_mtp              = false;
    std::vector<uint8_t>  mtp_bytes;
    /* Track 7A: contiguous MTP KV + DSA indexer history for lossless prefix-cache hits */
    uint32_t              mtp_kv_start         = UINT32_MAX;
    uint32_t              mtp_kv_end           = 0u;
    std::vector<uint8_t>  mtp_kv_bytes;
    /* Wave 19C: exact-direct N-1 -> N step-1 leaf-hidden / greedy-token replay cache */
    M5Step1ReplayCache    step1{};
};

struct M5DecodeGraphSlot {
    cudaGraph_t     graph  = nullptr;
    cudaGraphExec_t exec   = nullptr;
    bool            failed = false;
};

struct M5DecodeGraphCache {
    static constexpr uint32_t MAX_GRAPH_B        = 64u;
    static constexpr uint32_t MAX_VERIFY_B       = 8u;
    static constexpr uint32_t MAX_VERIFY_K       = 8u; /* B==1 MTP: K in [2..8] (kd=1..7) */
    static constexpr uint32_t MAX_VERIFY_BATCH_K = 4u; /* B>=2: K in [2..4] (kd=1..3) */
    static constexpr uint32_t MAX_VERIFY_T       = 32u; /* max(1 * 32, 8 * 4) = 32 */
    static constexpr uint32_t NUM_BIGJUMP_K      = 2u; /* Wave 21A: [0]=K=16, [1]=K=32 (B==1 Q2 greedy) */
    static constexpr uint32_t VERIFY_META_WORDS  = 3u * MAX_VERIFY_T + MAX_VERIFY_B; /* 104 */
    static constexpr int bigjump_k_index(uint32_t K) noexcept {
        return (K == 16u) ? 0 : ((K == 32u) ? 1 : -1);
    }
    static constexpr uint32_t verify_ckpt_shift(uint32_t B, uint32_t K) noexcept {
        return (B == 1u && K == 32u) ? 2u : ((B == 1u && K == 16u) ? 1u : 0u);
    }
    /* [0] = dense (ctx <= index_topk or !sdsa), [1] = sparse (sdsa & ctx > index_topk) */
    M5DecodeGraphSlot decode[2][MAX_GRAPH_B + 1u]{};
    M5DecodeGraphSlot decode_q2[2][MAX_GRAPH_B + 1u]{};
    /* Dynamic-slot Fork-Join MTP verify graphs: B==1 K in [2..8], B in [2..8] K in [2..4] */
    M5DecodeGraphSlot verify[2][MAX_VERIFY_B + 1u][MAX_VERIFY_K + 1u]{};
    M5DecodeGraphSlot verify_q2[2][MAX_VERIFY_B + 1u][MAX_VERIFY_K + 1u]{};
    /* Wave 21A: Pre-warmed B==1 linear Q2-greedy suffix big-jump verify graphs (K in {16, 32}) */
    M5DecodeGraphSlot verify_q2_bigjump[2][NUM_BIGJUMP_K]{};
    cudaStream_t      capture_stream = nullptr;
    cudaStream_t      moe_stream     = nullptr;
    cudaEvent_t       ev_fork        = nullptr;
    cudaEvent_t       ev_join        = nullptr;
    bool              in_warmup      = false;

    /* Persistent pinned host staging buffers for zero-alloc H2D / D2H step metadata */
    uint32_t          pinned_cap     = 0u;
    int32_t*          h_token_ids    = nullptr;
    uint32_t*         h_slot_ids     = nullptr;
    uint32_t*         h_positions    = nullptr;
    uint32_t*         h_seq_lens     = nullptr;
    M5SamplingParams* h_sampling     = nullptr;
    int32_t*          h_out_tokens   = nullptr;

    /* Persistent device + pinned host metadata for B==1 K=2..8 and B=2..8 K=2..4 verify graphs:
     * layout [0..31]=slot_ids (per token), [32..63]=positions, [64..95]=seq_lens,
     * [96..103]=uniq_slot_ids (1 per batch slot for batched GDP recurrence). */
    uint32_t*         d_verify_meta  = nullptr;
    uint32_t*         h_verify_meta  = nullptr;
    int32_t*          h_verify_toks  = nullptr;

    M5DecodeGraphCache() = default;
    M5DecodeGraphCache(const M5DecodeGraphCache&) = delete;
    M5DecodeGraphCache& operator=(const M5DecodeGraphCache&) = delete;

    void invalidate_graphs() {
        for (int m = 0; m < 2; ++m) {
            for (uint32_t b = 0u; b <= MAX_GRAPH_B; ++b) {
                if (decode[m][b].exec)     { cudaGraphExecDestroy(decode[m][b].exec);     decode[m][b].exec     = nullptr; }
                if (decode[m][b].graph)    { cudaGraphDestroy(decode[m][b].graph);        decode[m][b].graph    = nullptr; }
                decode[m][b].failed = false;
                if (decode_q2[m][b].exec)  { cudaGraphExecDestroy(decode_q2[m][b].exec);  decode_q2[m][b].exec  = nullptr; }
                if (decode_q2[m][b].graph) { cudaGraphDestroy(decode_q2[m][b].graph);     decode_q2[m][b].graph = nullptr; }
                decode_q2[m][b].failed = false;
            }
            for (uint32_t b = 0u; b <= MAX_VERIFY_B; ++b) {
                for (uint32_t k = 0u; k <= MAX_VERIFY_K; ++k) {
                    if (verify[m][b][k].exec)     { cudaGraphExecDestroy(verify[m][b][k].exec);     verify[m][b][k].exec     = nullptr; }
                    if (verify[m][b][k].graph)    { cudaGraphDestroy(verify[m][b][k].graph);        verify[m][b][k].graph    = nullptr; }
                    verify[m][b][k].failed = false;
                    if (verify_q2[m][b][k].exec)  { cudaGraphExecDestroy(verify_q2[m][b][k].exec);  verify_q2[m][b][k].exec  = nullptr; }
                    if (verify_q2[m][b][k].graph) { cudaGraphDestroy(verify_q2[m][b][k].graph);     verify_q2[m][b][k].graph = nullptr; }
                    verify_q2[m][b][k].failed = false;
                }
            }
            for (uint32_t bj = 0u; bj < NUM_BIGJUMP_K; ++bj) {
                if (verify_q2_bigjump[m][bj].exec)  { cudaGraphExecDestroy(verify_q2_bigjump[m][bj].exec);  verify_q2_bigjump[m][bj].exec  = nullptr; }
                if (verify_q2_bigjump[m][bj].graph) { cudaGraphDestroy(verify_q2_bigjump[m][bj].graph);     verify_q2_bigjump[m][bj].graph = nullptr; }
                verify_q2_bigjump[m][bj].failed = false;
            }
        }
    }

    void destroy() {
        invalidate_graphs();
        if (ev_join)        { cudaEventDestroy(ev_join);         ev_join        = nullptr; }
        if (ev_fork)        { cudaEventDestroy(ev_fork);         ev_fork        = nullptr; }
        if (moe_stream)     { cudaStreamDestroy(moe_stream);     moe_stream     = nullptr; }
        if (capture_stream) { cudaStreamDestroy(capture_stream); capture_stream = nullptr; }
        if (d_verify_meta)  { cudaFree(d_verify_meta);           d_verify_meta  = nullptr; }
        if (h_verify_meta)  { cudaFreeHost(h_verify_meta);       h_verify_meta  = nullptr; }
        if (h_verify_toks)  { cudaFreeHost(h_verify_toks);       h_verify_toks  = nullptr; }
        if (h_token_ids)    { cudaFreeHost(h_token_ids);         h_token_ids    = nullptr; }
        if (h_slot_ids)     { cudaFreeHost(h_slot_ids);          h_slot_ids     = nullptr; }
        if (h_positions)    { cudaFreeHost(h_positions);         h_positions    = nullptr; }
        if (h_seq_lens)     { cudaFreeHost(h_seq_lens);          h_seq_lens     = nullptr; }
        if (h_sampling)     { cudaFreeHost(h_sampling);          h_sampling     = nullptr; }
        if (h_out_tokens)   { cudaFreeHost(h_out_tokens);        h_out_tokens   = nullptr; }
        pinned_cap = 0u;
    }

    ~M5DecodeGraphCache() { destroy(); }
};

/* Runtime .svec activation steering device descriptors (CUDA-Graph safe) */
static constexpr uint32_t M5_STEER_MAX_VECS = sparkles::SVEC_MAX_VECTORS;
static constexpr uint32_t M5_STEER_PIN_RING = 8u;

struct alignas(16) M5SlotSteeringDev {
    int32_t vector_id;   /* -1 = inactive, 0..M5_STEER_MAX_VECS-1 */
    float   proj_scale;  /* directional projection scale (0.0f disables) */
    float   add_scale;   /* additive steering scale (0.0f disables) */
    uint8_t active;      /* 1 = active, 0 = paused/inactive */
    uint8_t pad[3];
};

struct M5SteerVecDesc {
    const __nv_bfloat16* ffn_data;        /* [popcount(ffn_layer_mask),  rank, H] BF16 */
    const __nv_bfloat16* attn_data;       /* [popcount(attn_layer_mask), rank, H] BF16 */
    uint64_t             ffn_layer_mask;  /* bit l => merged layer l in [0..num_hidden_layers-1] */
    uint64_t             attn_layer_mask; /* bit l => merged layer l in [0..num_hidden_layers-1] */
    uint32_t             rank;            /* 1..SVEC_MAX_RANK */
    uint32_t             pad;
};

struct M5SteerBank {
    uint32_t       num_vecs;
    uint32_t       pad;
    uint64_t       union_ffn_mask;
    uint64_t       union_attn_mask;
    M5SteerVecDesc vecs[M5_STEER_MAX_VECS];
};

struct M5LmHeadQ2State;

struct M5Engine {
    M5ModelConfig    cfg{};
    M5RuntimeOptions opts{};
    cudaStream_t     stream = nullptr;
    std::string      model_dir;

    /* GPU memory accounting (supports NVLink P2P multi-GPU expert sharding for 422B Flash) */
    struct GpuAlloc {
        int   dev = 0;
        void* ptr = nullptr;
    };
    std::vector<int>      peer_gpus;
    std::vector<GpuAlloc> gpu_allocs;
    size_t                gpu_bytes = 0u;

    /* Embeddings, final norm & LM head */
    const __nv_bfloat16*         embed_tokens           = nullptr; /* [V, H] */
    const float*                 residual_readout_logit = nullptr; /* [R] */
    const __nv_bfloat16*         final_norm_w           = nullptr; /* [H] */
    sparkles::m5::M5LinearWeight lm_head{};
    M5WeightFormat               expert_format          = M5_WEIGHT_BF16;

    /* Layers */
    std::vector<M5LayerWeights>  layers;
    uint32_t                     num_attn_layers = 0u;
    uint32_t                     num_gdp_layers  = 0u;
    uint32_t                     num_moe_layers  = 0u;

    /* Paged KV cache pools (one per attention layer) */
    uint32_t                     kv_pool_pages     = 0u;
    uint32_t                     max_pages_per_seq = 0u;
    bool                         kv_fp8            = false;
    bool                         idx_fp8           = false;
    std::vector<void*>           k_pools;           /* [num_attn_layers] */
    std::vector<void*>           v_pools;           /* [num_attn_layers] */
    std::vector<float*>          k_scale_pools;     /* [num_attn_layers] if kv_fp8 */
    std::vector<float*>          v_scale_pools;     /* [num_attn_layers] if kv_fp8 */
    std::vector<void*>           idx_k_pools;       /* [num_attn_layers] BF16 or FP8-E4M3 if index_topk > 0 */
    std::vector<float*>          idx_k_scale_pools; /* [num_attn_layers] G32 FP32 scales if idx_fp8 */

    int32_t*                     d_page_tables = nullptr; /* [max_batch, max_pages_per_seq] */
    std::vector<int32_t>         h_page_tables;

    /* Recurrent GDP state pools (one per GDP layer) */
    std::vector<__nv_bfloat16*>  gdp_conv_states; /* [num_gdp][max_batch, conv_dim, conv_k-1] */
    std::vector<float*>          gdp_ssm_states;  /* [num_gdp][max_batch, n_heads, D_k, D_v] */

    /* Per-slot session state */
    std::vector<uint32_t>               sess_pos;
    std::vector<sparkles::SuffixIndex>  suffix_indices;
    std::vector<M5ConsensusSuffix>      consensus_suffix;

    inline bool suffix_runtime_enabled() const noexcept {
        if (!opts.use_suffix) return false;
        static const bool env_disabled = []() {
            const char* v = std::getenv("SPARKLES_M5_NO_SUFFIX");
            return (v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0);
        }();
        return !env_disabled;
    }

    inline M5ConsensusSuffix* get_slot_suffix(uint32_t sess) {
        if (sess >= opts.max_batch) return nullptr;
        if (consensus_suffix.size() < opts.max_batch) {
            consensus_suffix.resize(opts.max_batch);
        }
        return &consensus_suffix[sess];
    }

    inline const M5ConsensusSuffix* get_slot_suffix_const(uint32_t sess) const noexcept {
        if (sess >= consensus_suffix.size()) return nullptr;
        return &consensus_suffix[sess];
    }

    inline void reset_slot_suffix_state(uint32_t sess) {
        if (sess < suffix_indices.size()) suffix_indices[sess].reset();
        if (sess < consensus_suffix.size()) consensus_suffix[sess].reset();
    }

    inline void observe_slot_suffix_span(uint32_t sess, uint32_t start_pos,
                                         const int32_t* tokens, uint32_t n) {
        if (!suffix_runtime_enabled() || !tokens || n == 0u) return;
        if (M5ConsensusSuffix* cs = get_slot_suffix(sess)) {
            cs->observe_span(start_pos, tokens, n);
        }
    }

    inline void observe_slot_suffix_cur(uint32_t sess, uint32_t base_pos, int32_t cur_tok) {
        if (!suffix_runtime_enabled()) return;
        if (M5ConsensusSuffix* cs = get_slot_suffix(sess)) {
            cs->observe_cur(base_pos, cur_tok);
        }
    }

    inline void observe_slot_suffix_emitted(uint32_t sess, uint32_t base_pos,
                                            const int32_t* emitted, uint32_t emit_cnt) {
        if (!suffix_runtime_enabled() || !emitted || emit_cnt == 0u) return;
        if (M5ConsensusSuffix* cs = get_slot_suffix(sess)) {
            cs->observe_emitted(base_pos, emitted, emit_cnt);
        }
    }

    inline M5ConsensusSuffixMatch lookup_slot_suffix(uint32_t sess,
                                                     const int32_t* extra = nullptr,
                                                     int n_extra = 0,
                                                     int max_tokens = 7,
                                                     bool allow_2gram = true) const noexcept {
        const M5ConsensusSuffix* cs = get_slot_suffix_const(sess);
        if (!cs) return M5ConsensusSuffixMatch{};
        const int32_t min_norm = (cfg.vocab_size > 1000u) ? 1000 : 0;
        return cs->lookup_with_extra(extra, n_extra, max_tokens, allow_2gram, min_norm);
    }

    inline size_t slot_suffix_size(uint32_t sess) const noexcept {
        const M5ConsensusSuffix* cs = get_slot_suffix_const(sess);
        return cs ? cs->size() : 0u;
    }

    inline bool slot_suffix_has_repeat(uint32_t sess) const noexcept {
        const M5ConsensusSuffix* cs = get_slot_suffix_const(sess);
        return cs ? cs->has_repeat() : false;
    }

    /* Scratch buffers sized for max(prefill_chunk, max_batch * 8) tokens */
    uint32_t       max_work_tokens  = 0u;
    size_t         d_streams_bytes  = 0u;
    void*          d_streams        = nullptr; /* [max_T, R, H] FP32 or BF16 */
    __nv_bfloat16* d_x_norm         = nullptr; /* [max_T, H] */
    __nv_bfloat16* d_mixer_proj     = nullptr; /* [max_T, max(gdp_in_proj, qkv_dim)] */
    __nv_bfloat16* d_mixer_tmp      = nullptr; /* [max_T, max(gdp_val, HQ*D)] */
    __nv_bfloat16* d_mixer_out      = nullptr; /* [max_T, H] */
    __nv_bfloat16* d_q_buf          = nullptr; /* [max_T, HQ * D] */
    __nv_bfloat16* d_k_buf          = nullptr; /* [max_T, D] */
    __nv_bfloat16* d_v_buf          = nullptr; /* [max_T, D] */
    __nv_bfloat16* d_idx_q_in       = nullptr; /* [max_T, H] LayerNorm scratch for DSA indexer */
    __nv_bfloat16* d_idx_q          = nullptr; /* [max_T, idx_n_heads * idx_dim] */
    __nv_bfloat16* d_idx_k          = nullptr; /* [max_T, idx_dim] */
    __nv_bfloat16* d_idx_w          = nullptr; /* [max_T, idx_n_heads] */
    float*         d_sdsa_scores    = nullptr; /* [max_T, max_ctx] if SDSA */
    int32_t*       d_sdsa_topk      = nullptr; /* [max_T, top_k] if SDSA */
    int32_t*       d_sdsa_counts    = nullptr; /* [max_T] if SDSA */
    __nv_bfloat16* d_moe_routed_in  = nullptr; /* [max_T, H] */
    __nv_bfloat16* d_moe_shared_in  = nullptr; /* [max_T, H] */
    __nv_bfloat16* d_shared_mid     = nullptr; /* [max_T, shared_inter] Track A (strictly disjoint from Track B) */
    __nv_bfloat16* d_shared_out     = nullptr; /* [max_T, H] BF16 view of d_shared_out_f32 (Track A) */
    float*         d_shared_out_f32 = nullptr; /* [max_T, H] FP32 Track A (0-ULP shared_down output) */
    __nv_bfloat16* d_moe_latent_in  = nullptr; /* [max_T, latent_dim] */
    __nv_bfloat16* d_moe_latent_out = nullptr; /* [max_T, latent_dim] */
    __nv_bfloat16* d_moe_mid        = nullptr; /* [max_T * top_k, max(moe_I, shared_I, dense_I)] */
    float*         d_moe_acc        = nullptr; /* [max_T, latent_dim] */
    __nv_bfloat16* d_moe_out        = nullptr; /* [max_T, H] */
    int32_t*       d_topk_ids       = nullptr; /* [max_T, top_k] */
    float*         d_topk_w         = nullptr; /* [max_T, top_k] */
    __nv_bfloat16* d_final_hidden   = nullptr; /* [max_T, H] */
    __nv_bfloat16* d_slot_hidden    = nullptr; /* [max_batch, H] last accepted hidden per slot */
    float*         d_logits         = nullptr; /* [max_batch * 8, V] */
    float*         d_last_logits    = nullptr; /* [max_batch, V] */
    int32_t*       d_token_ids      = nullptr; /* [max_T] */
    uint32_t*      d_slot_ids       = nullptr; /* [max_batch] */
    uint32_t*      d_positions      = nullptr; /* [max_batch] */
    uint32_t*      d_seq_lens       = nullptr; /* [max_batch] */
    M5SamplingParams* d_sampling    = nullptr; /* [max_batch] */
    int32_t*       d_out_tokens     = nullptr; /* [max_batch * 8] */
    uint32_t*      d_seen_mask      = nullptr; /* [max_batch, seen_mask_words] for presence_penalty */
    uint32_t       seen_mask_words  = 0u;      /* (vocab_size + 31) / 32 */

    /* Lazily allocated ONLY on first constrained-decoding mask upload (0 B VRAM on normal serving). */
    uint32_t*            d_vocab_masks         = nullptr; /* [max_batch, vocab_mask_words] */
    uint8_t*             d_vocab_mask_active   = nullptr; /* [max_batch] */
    uint32_t             vocab_mask_words      = 0u;
    std::vector<uint8_t> h_vocab_mask_active;             /* [max_batch] */
    uint32_t             active_vocab_mask_cnt = 0u;

    /* Wave 2 & Wave 3 optional modules + Sprint 3 Full-Step Decode CUDA Graphs */
    M5MtpModule*          mtp    = nullptr;
    M5VisionModule*       vision = nullptr;
    M5DecodeGraphCache    decode_graphs{};
    std::atomic<uint64_t> lazy_graph_captures{0ull};

    /* Wave 16C: Shared Exact 2-Stage Q2 Greedy Target lm_head (owned by m5_engine.cu) */
    M5LmHeadQ2State*      q2_lm_head = nullptr;
    std::vector<uint8_t>  slot_last_logits_stale; /* 1 => refresh d_last_logits from d_slot_hidden on demand */
    std::atomic<uint64_t> q2_calls{0ull};
    std::atomic<uint64_t> q2_fallbacks{0ull};

    /* Wave 19C: Device pointer tables for 1-launch GPU snapshot gather/scatter & KV page/slice ops */
    uint8_t** d_gdp_conv_ptrs = nullptr; /* [num_gdp_layers] */
    uint8_t** d_gdp_ssm_ptrs  = nullptr; /* [num_gdp_layers] */
    uint8_t** d_kv_k_ptrs     = nullptr; /* [num_attn_layers] */
    uint8_t** d_kv_v_ptrs     = nullptr; /* [num_attn_layers] */
    uint8_t** d_kv_ks_ptrs    = nullptr; /* [num_attn_layers] if kv_fp8 */
    uint8_t** d_kv_vs_ptrs    = nullptr; /* [num_attn_layers] if kv_fp8 */
    uint8_t** d_kv_idx_ptrs   = nullptr; /* [num_attn_layers] if index_topk > 0 */
    uint8_t** d_kv_idxs_ptrs  = nullptr; /* [num_attn_layers] if index_topk > 0 && idx_fp8 */

    /* Wave 19C: Per-slot exact-direct step-1 replay cache links & live snapshot registry */
    struct M5SlotSnapLink {
        M5StateSnapshot* snap        = nullptr;
        uint64_t         content_gen = 0ull;
        uint32_t         pos         = 0u;
    };
    std::vector<M5SlotSnapLink>   sess_last_saved_snap;
    std::vector<M5SlotSnapLink>   sess_restored_snap;
    std::vector<M5StateSnapshot*> live_snapshots;
    uint64_t                      next_snap_content_gen = 1ull;
    std::atomic<uint64_t>         exact_replay_hits{0ull};
    std::atomic<uint64_t>         exact_replay_greedy_skips{0ull};
    std::atomic<uint64_t>         exact_replay_captures{0ull};

    inline void clear_slot_snap_links(uint32_t sess) noexcept {
        if (sess < sess_last_saved_snap.size()) sess_last_saved_snap[sess] = M5SlotSnapLink{};
        if (sess < sess_restored_snap.size())   sess_restored_snap[sess]   = M5SlotSnapLink{};
    }

    inline void clear_snap_links_for(const M5StateSnapshot* snap) noexcept {
        if (!snap) return;
        for (M5SlotSnapLink& lk : sess_last_saved_snap) {
            if (lk.snap == snap) lk = M5SlotSnapLink{};
        }
        for (M5SlotSnapLink& lk : sess_restored_snap) {
            if (lk.snap == snap) lk = M5SlotSnapLink{};
        }
    }

    /* Runtime .svec activation steering (zero overhead when unloaded) */
    M5SteerBank                               h_steer_bank{};
    M5SteerBank*                              d_steer_bank          = nullptr;
    M5SlotSteeringDev*                        d_slot_steering       = nullptr; /* [steer_slot_cap] */
    M5SlotSteeringDev*                        h_slot_steer_ring     = nullptr; /* pinned [M5_STEER_PIN_RING * steer_slot_cap] */
    uint32_t*                                 d_ragged_tok_slots    = nullptr; /* [max_work_tokens] */
    uint32_t                                  steer_slot_cap        = 0u;
    uint32_t                                  steer_pin_ring_idx    = 0u;
    std::vector<M5SlotSteeringDev>            h_slot_steer_decode;
    std::vector<M5SlotSteeringDev>            h_slot_steer_prefill;
    std::vector<sparkles::SteeringVectorInfo> steer_vec_infos;
    bool                                      steer_bank_ready      = false;
    bool                                      slot_steer_dirty      = false;
    bool                                      slot_steer_is_prefill = false;

    bool is_slot_steered(uint32_t sess, bool for_prefill) const {
        if (!steer_bank_ready || sess >= steer_slot_cap) return false;
        const M5SlotSteeringDev& c = for_prefill ? h_slot_steer_prefill[sess] : h_slot_steer_decode[sess];
        return c.active != 0u && c.vector_id >= 0 && (c.proj_scale != 0.0f || c.add_scale != 0.0f);
    }

    bool sync_slot_steering_async(uint32_t n_slots, const uint32_t* slots, bool for_prefill) {
        if (!steer_bank_ready || !d_slot_steering || !h_slot_steer_ring ||
            steer_slot_cap == 0u || n_slots == 0u) {
            return false;
        }
        bool any_active = false;
        for (uint32_t i = 0u; i < n_slots; ++i) {
            const uint32_t s = slots ? slots[i] : 0u;
            if (is_slot_steered(s, for_prefill)) {
                any_active = true;
                break;
            }
        }
        if (for_prefill) {
            if (!any_active) return false;
            if (slot_steer_dirty || !slot_steer_is_prefill) {
                steer_pin_ring_idx = (steer_pin_ring_idx + 1u) % M5_STEER_PIN_RING;
                M5SlotSteeringDev* dst_pin = h_slot_steer_ring + (size_t)steer_pin_ring_idx * steer_slot_cap;
                std::memcpy(dst_pin, h_slot_steer_prefill.data(),
                            (size_t)steer_slot_cap * sizeof(M5SlotSteeringDev));
                cudaMemcpyAsync(d_slot_steering, dst_pin,
                                (size_t)steer_slot_cap * sizeof(M5SlotSteeringDev),
                                cudaMemcpyHostToDevice, stream);
                slot_steer_dirty      = false;
                slot_steer_is_prefill = true;
            }
            return true;
        }
        /* Decode / verify: ALWAYS sync when dirty or switching from prefill mode so baked-in
         * CUDA Graph steering nodes see updated active=0 when a slot disables steering. */
        if (slot_steer_dirty || slot_steer_is_prefill) {
            steer_pin_ring_idx = (steer_pin_ring_idx + 1u) % M5_STEER_PIN_RING;
            M5SlotSteeringDev* dst_pin = h_slot_steer_ring + (size_t)steer_pin_ring_idx * steer_slot_cap;
            std::memcpy(dst_pin, h_slot_steer_decode.data(),
                        (size_t)steer_slot_cap * sizeof(M5SlotSteeringDev));
            cudaMemcpyAsync(d_slot_steering, dst_pin,
                            (size_t)steer_slot_cap * sizeof(M5SlotSteeringDev),
                            cudaMemcpyHostToDevice, stream);
            slot_steer_dirty      = false;
            slot_steer_is_prefill = false;
        }
        return any_active;
    }

    /* Helper allocators tracked in gpu_allocs (device 0 default, or peer GPU via NVLink P2P) */
    template <typename T>
    T* alloc_gpu_on_device(size_t count, int dev) {
        if (count == 0u) return nullptr;
        void* p = nullptr;
        const size_t bytes = count * sizeof(T);
        if (dev != 0) cudaSetDevice(dev);
        const cudaError_t err = cudaMalloc(&p, bytes);
        if (dev != 0) cudaSetDevice(0);
        if (err != cudaSuccess) return nullptr;
        gpu_allocs.push_back(GpuAlloc{dev, p});
        gpu_bytes += bytes;
        return static_cast<T*>(p);
    }

    template <typename T>
    T* alloc_gpu(size_t count) {
        return alloc_gpu_on_device<T>(count, 0);
    }

    /* Pick GPU with enough free VRAM for a large expert layer (prefers GPU 0 while headroom allows,
     * spills cleanly to NVLink P2P peer GPUs when running 422B M5 Flash across 2x B200). */
    int pick_expert_device(size_t need_bytes, size_t gpu0_reserve_bytes = (size_t)24ull << 30) {
        if (peer_gpus.size() <= 1u) return 0;
        size_t free0 = 0u, total0 = 0u;
        cudaSetDevice(0);
        if (cudaMemGetInfo(&free0, &total0) == cudaSuccess && free0 >= need_bytes + gpu0_reserve_bytes) {
            return 0;
        }
        int best_dev = 0;
        size_t best_free = 0u;
        for (int dev : peer_gpus) {
            cudaSetDevice(dev);
            size_t f = 0u, tot = 0u;
            if (cudaMemGetInfo(&f, &tot) == cudaSuccess) {
                const size_t usable = (dev == 0 && f > gpu0_reserve_bytes) ? (f - gpu0_reserve_bytes) : f;
                if (usable > best_free) {
                    best_free = usable;
                    best_dev  = dev;
                }
            }
        }
        cudaSetDevice(0);
        return best_dev;
    }

    bool upload_f32(const sparkles::m5::M5SafetensorsReader& r,
                    const sparkles::m5::StTensorInfo* info,
                    const float*& dst_ptr);
    bool upload_bf16(const sparkles::m5::M5SafetensorsReader& r,
                     const sparkles::m5::StTensorInfo* info,
                     const __nv_bfloat16*& dst_ptr);
    bool load_linear(const sparkles::m5::M5SafetensorsReader& r,
                     const std::string& prefix,
                     uint32_t expected_rows, uint32_t expected_cols,
                     bool allow_nvfp4_quant,
                     sparkles::m5::M5LinearWeight& out,
                     bool allow_tier2_mxfp8 = false,
                     bool dual_prefill_mxfp8 = false);
    bool load_experts(const sparkles::m5::M5SafetensorsReader& r,
                      const std::string& moe_prefix,
                      uint32_t n_exp, uint32_t latent_dim, uint32_t inter_dim,
                      sparkles::m5::M5ExpertWeights& out);
};

/* Internal forward pass helpers exposed for Wave 2 MTP verification (1..8 slots x K tokens).
 * When d_tokens_in != nullptr, reads the B*K token IDs (slot-major [b*K + k]) directly from GPU
 * memory via async D2D copy (enabling zero-sync Draft Graph -> Verify Graph pipelining). */
bool m5_engine_forward_verify_slot(M5Engine* eng,
                                   uint32_t sess,
                                   const int32_t* tokens,
                                   uint32_t K,
                                   float* d_logits_out,        /* [K, V] FP32 */
                                   __nv_bfloat16* d_hidden_out,/* [K, H] BF16 */
                                   const int32_t* d_tokens_in = nullptr);

bool m5_engine_forward_verify_batch(M5Engine* eng,
                                    uint32_t B,
                                    const uint32_t* slot_ids,   /* [B] distinct slots */
                                    const int32_t* tokens,      /* [B * K] host or nullptr if d_tokens_in */
                                    uint32_t K,                 /* tokens per slot: [2..8] for B==1, [2..4] for B>=2 */
                                    float* d_logits_out,        /* [B * K, V] FP32 */
                                    __nv_bfloat16* d_hidden_out,/* [B * K, H] BF16 */
                                    const int32_t* d_tokens_in = nullptr);

/* Wave 16C: Exact 2-stage Q2 greedy target lm_head lifecycle, bypass gate, and verify helpers
 * (implemented in m5_engine.cu using shared src/core/lm_head_q2.cuh). */
bool m5_engine_init_lm_head_q2(M5Engine* eng);
void m5_engine_destroy_lm_head_q2(M5Engine* eng);

/* Wave 17A: Read-only view of eng->q2_lm_head warp-coalesced 16-row tile tables
 * for zero-extra-VRAM split 196K/65K Q2 MTP draft head reuse. */
struct M5Q2LmHeadView {
    const uint32_t* codes = nullptr; /* [ceil(V/16) * 16, H / 16] warp-tiled, 32B aligned */
    const __half2*  meta  = nullptr; /* [ceil(V/16) * 16, H / 32] warp-tiled, 32B aligned */
    uint32_t        V     = 0u;
    uint32_t        H     = 0u;
};
bool m5_engine_get_q2_lm_head_view(const M5Engine* eng, M5Q2LmHeadView* out);
bool m5_engine_can_use_q2_greedy(const M5Engine* eng,
                                 float temperature,
                                 bool need_logprobs,
                                 bool echo,
                                 bool has_logit_bias = false,
                                 bool has_penalties = false);
bool m5_engine_forward_verify_slot_q2(M5Engine* eng,
                                      uint32_t sess,
                                      const int32_t* tokens,
                                      uint32_t K,
                                      int32_t* h_out_tokens,      /* [K] host exact greedy argmax */
                                      __nv_bfloat16* d_hidden_out,/* [K, H] BF16 */
                                      const int32_t* d_tokens_in = nullptr);
bool m5_engine_forward_verify_batch_q2(M5Engine* eng,
                                       uint32_t B,
                                       const uint32_t* slot_ids,   /* [B] distinct slots */
                                       const int32_t* tokens,      /* [B * K] host or nullptr if d_tokens_in */
                                       uint32_t K,                 /* tokens per slot: [2..8] for B==1, [2..4] for B>=2 */
                                       int32_t* h_out_tokens,      /* [B * K] host exact greedy argmax */
                                       __nv_bfloat16* d_hidden_out,/* [B * K, H] BF16 */
                                       const int32_t* d_tokens_in = nullptr);

/* Ensure decode/verify/MTP CUDA Graph streams, events, and pinned staging buffers are initialized. */
bool m5_engine_ensure_graph_resources(M5Engine* eng);

/* Wave 18: Default-ON ReLU^2 activation-sparse neuron-major (w2_col) MXFP4 FC2 toggle.
 * Set SPARKLES_M5_SPARSE_FC2=0 to keep original row-major down_data/down_scale for A/B comparison. */
inline bool m5_sparse_fc2_enabled() {
    const char* env = std::getenv("SPARKLES_M5_SPARSE_FC2");
    if (!env || env[0] == '\0') return true;
    return !(std::strcmp(env, "0") == 0 || std::strcmp(env, "false") == 0 ||
             std::strcmp(env, "FALSE") == 0 || std::strcmp(env, "off") == 0 ||
             std::strcmp(env, "OFF") == 0);
}

/* Wave 19C: Default-ON Exact-Direct N-1 -> N Step-1 Leaf-Hidden / Greedy-Token Replay Cache toggle.
 * Set SPARKLES_M5_EXACT_REPLAY=0 for clean A/B benchmarking and bit-exact parity verification. */
inline bool m5_exact_replay_enabled() {
    const char* env = std::getenv("SPARKLES_M5_EXACT_REPLAY");
    if (!env || env[0] == '\0') return true;
    return !(std::strcmp(env, "0") == 0 || std::strcmp(env, "false") == 0 ||
             std::strcmp(env, "FALSE") == 0 || std::strcmp(env, "off") == 0 ||
             std::strcmp(env, "OFF") == 0);
}

/* Wave 21A: Default-ON Pre-Warmed B==1 K in {16, 32} Linear Q2-Greedy Suffix Big-Jump toggle.
 * Set SPARKLES_M5_SUFFIX_BIGJUMP=0 to disable big-jump (cap suffix at K<=8) for clean A/B. */
inline bool m5_suffix_bigjump_enabled() {
    const char* env = std::getenv("SPARKLES_M5_SUFFIX_BIGJUMP");
    if (!env || env[0] == '\0') return true;
    return !(std::strcmp(env, "0") == 0 || std::strcmp(env, "false") == 0 ||
             std::strcmp(env, "FALSE") == 0 || std::strcmp(env, "off") == 0 ||
             std::strcmp(env, "OFF") == 0);
}

inline uint32_t m5_suffix_bigjump_max_k() {
    if (!m5_suffix_bigjump_enabled()) return 0u;
    const char* env = std::getenv("SPARKLES_M5_SUFFIX_BIGJUMP_MAX_K");
    if (!env || env[0] == '\0') return M5_SUFFIX_BIGJUMP_MAX_K;
    const unsigned long v = std::strtoul(env, nullptr, 10);
    if (v >= 32ul) return 32u;
    if (v >= 16ul) return 16u;
    return 0u;
}

/* Wave 19C: Coalesced 1-launch GPU GDP snapshot gather/scatter & pointer-table init (in m5_loader.cu). */
bool m5_ensure_snapshot_ptr_tables(M5Engine* eng);
void m5_launch_gdp_snapshot_gather(M5Engine* eng, uint32_t sess, uint8_t* d_dst_gdp,
                                   size_t conv_b, size_t ssm_b, cudaStream_t stream);
void m5_launch_gdp_snapshot_scatter(M5Engine* eng, uint32_t sess, const uint8_t* d_src_gdp,
                                    size_t conv_b, size_t ssm_b, cudaStream_t stream);

/* Zero-lcuda VmmSlab demand-paged KV helpers (implemented in m5_loader.cu). */
bool     m5_vmm_ensure_kv_pages_mapped(M5Engine* eng, uint32_t min_pages, cudaStream_t zero_stream);
bool     m5_vmm_ensure_session_kv_mapped(M5Engine* eng, uint32_t sess, uint32_t end_pos, cudaStream_t zero_stream);
bool     m5_vmm_is_active(const M5Engine* eng);
uint64_t m5_vmm_reserved_bytes(const M5Engine* eng);
uint64_t m5_vmm_mapped_bytes(const M5Engine* eng);

/* Extended Group-32 FP8 DSA Lightning Indexer & Multi-CTA Top-K launchers (implemented in kernels_attn.cu). */
namespace sparkles {
namespace m5 {

void launch_kv_write_prefill_ex(
    const __nv_bfloat16* k_in,
    const __nv_bfloat16* v_in,
    const __nv_bfloat16* idx_k_in,
    void* k_cache_pool,
    void* v_cache_pool,
    float* k_scale_pool,
    float* v_scale_pool,
    void* idx_k_pool,
    float* idx_k_scale_pool,
    const int32_t* page_table,
    uint32_t start_pos, uint32_t T,
    uint32_t page_tokens, uint32_t head_dim, uint32_t index_dim,
    bool kv_fp8, bool idx_fp8,
    cudaStream_t stream);

void launch_kv_write_decode_batch_ex(
    const __nv_bfloat16* k_in,
    const __nv_bfloat16* v_in,
    const __nv_bfloat16* idx_k_in,
    void* k_cache_pool,
    void* v_cache_pool,
    float* k_scale_pool,
    float* v_scale_pool,
    void* idx_k_pool,
    float* idx_k_scale_pool,
    const int32_t* page_tables,
    const uint32_t* d_slot_ids,
    const uint32_t* d_positions,
    uint32_t B, uint32_t max_pages_per_seq,
    uint32_t page_tokens, uint32_t head_dim, uint32_t index_dim,
    bool kv_fp8, bool idx_fp8,
    cudaStream_t stream);

void launch_sdsa_select_topk_ex(
    const __nv_bfloat16* idx_q,
    const void* idx_k_pool,
    const float* idx_k_scale_pool,
    const int32_t* page_table,
    uint32_t start_pos, uint32_t T,
    uint32_t page_tokens, uint32_t index_dim, uint32_t top_k,
    float* d_score_scratch,
    int32_t* d_topk_indices,
    int32_t* d_valid_counts,
    bool idx_fp8,
    cudaStream_t stream,
    const __nv_bfloat16* idx_w = nullptr,
    uint32_t index_n_heads = 1u);

void launch_sdsa_select_topk_decode_batch_ex(
    const __nv_bfloat16* idx_q,
    const void* idx_k_pool,
    const float* idx_k_scale_pool,
    const __nv_bfloat16* idx_w,
    const int32_t* page_tables,
    const uint32_t* d_slot_ids,
    const uint32_t* d_seq_lens,
    uint32_t B, uint32_t max_pages_per_seq, uint32_t max_ctx,
    uint32_t page_tokens, uint32_t index_n_heads, uint32_t index_dim, uint32_t top_k,
    float* d_score_scratch,
    int32_t* d_topk_indices,
    int32_t* d_valid_counts,
    bool idx_fp8,
    cudaStream_t stream);

/* Wave 20A: Grouped-slot FP8 DSA verify scorer (loads each paged FP8 idx_k tile ONCE per slot b
 * and scores all K in 2..8 verify query rows in HMMA.16816 registers; 100% lossless Top-K). */
void launch_sdsa_select_topk_verify_grouped_ex(
    const __nv_bfloat16* idx_q,
    const void* idx_k_pool,
    const float* idx_k_scale_pool,
    const __nv_bfloat16* idx_w,
    const int32_t* page_tables,
    const uint32_t* d_slot_ids,
    const uint32_t* d_seq_lens,
    uint32_t B_slots, uint32_t K, uint32_t max_pages_per_seq, uint32_t max_ctx,
    uint32_t page_tokens, uint32_t index_n_heads, uint32_t index_dim, uint32_t top_k,
    float* d_score_scratch,
    int32_t* d_topk_indices,
    int32_t* d_valid_counts,
    bool idx_fp8,
    cudaStream_t stream);

/* Fused dual-input Wide-Residual Write: streams[r] = g_r * streams[r] + w_r * (update_a + update_b).
 * Eliminates accumulate=true RMW on d_moe_out and enables Track A Shared-Expert Fork-Join overlap. */
void launch_wide_write_add(
    void* streams,
    const __nv_bfloat16* update_a,
    const __nv_bfloat16* update_b,
    const float* write_logit,
    const float* retention_logit,
    float max_forget,
    uint32_t T, uint32_t R, uint32_t H,
    bool residual_fp32,
    cudaStream_t stream);

/* Exact FP32-output dense linear projection (0-ULP match to launch_linear_bf16 pre-BF16-round
 * for BF16/MXFP8/FP8 weights when T < 8 or capturing CUDA Graph). Returns false if caller
 * should fall back to BF16 launch_linear_bf16 (e.g. NVFP4/MXFP4 dense or prefill TC). */
bool try_launch_linear_fp32_out(
    const __nv_bfloat16* X,
    const M5LinearWeight& W,
    float* Y_f32,
    uint32_t T,
    cudaStream_t stream);

/* Fused 0-ULP dual-input Wide-Residual Write combining BF16 routed output + FP32 shared output:
 *   u = bf16(update_f32 + bf16_to_f32(update_bf16))
 *   streams[r] = g_r * streams[r] + w_r * u
 * 0-ULP bit-exact to shared_down_proj(..., accumulate=true, out=d_moe_out) + launch_wide_write! */
void launch_wide_write_add_f32(
    void* streams,
    const __nv_bfloat16* update_bf16,
    const float* update_f32,
    const float* write_logit,
    const float* retention_logit,
    float max_forget,
    uint32_t T, uint32_t R, uint32_t H,
    bool residual_fp32,
    cudaStream_t stream);

} /* namespace m5 */
} /* namespace sparkles */
