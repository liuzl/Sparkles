/*
 * Wave 2: Native Single-Block MTP Speculative Draft Head for Mistral 5
 * (Nano & Flash — NemotronShortcut).
 *
 * Implements:
 *   - Single shared MTP block reused across speculative depths d = 1..7 (B==1) / 1..3 (B>=2)
 *   - Both Shortcut MoE-Attn (default) and plain MoE-Attn (moe_shortcut_disable_mtp)
 *   - Own per-slot KV cache for the single MTP attention layer + prefix-cache snapshot
 *   - Transactional lossless verification & exact GDP/KV rollback for slot-0 and batch
 *   - Optional CPU SuffixIndex n-gram draft integration & adaptive depth scheduling
 */

#include "core/vmm_slab.h"
#include "m5_common.cuh"
#include "m5_engine_internal.h"

#include <cuda_fp8.h>

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

using namespace sparkles::m5;

struct M5MtpModule {
    bool     ready            = false;
    uint32_t max_depth           = 3u;
    uint32_t allocated_max_depth = 3u;
    bool     adaptive            = true;
    bool     disable_shortcut = false;
    bool     kv_fp8           = false;
    bool     idx_fp8          = false;
    uint32_t max_batch        = 1u;
    uint32_t max_ctx          = 4096u;
    uint32_t hidden_size      = 0u;
    uint32_t num_heads        = 0u;
    uint32_t head_dim         = 0u;
    uint32_t vocab_size       = 0u;
    int32_t  eos_token_id     = -1;
    float    rms_eps          = M5_RMS_EPS;
    float    act_clamp        = M5_ACT_CLAMP_DEFAULT;

    struct GpuAlloc {
        int    dev   = 0;
        void*  ptr   = nullptr;
        size_t bytes = 0u;
    };
    std::vector<GpuAlloc> gpu_allocs;
    size_t                gpu_bytes    = 0u;
    M5WeightFormat        dense_format = M5_WEIGHT_BF16;
    cudaStream_t          stream       = nullptr;

    /* MTP weights (single shared block reused for depth 1..7) */
    const __nv_bfloat16* enorm_w             = nullptr; /* [H] */
    const __nv_bfloat16* hnorm_w             = nullptr; /* [H] */
    M5LinearWeight       eh_proj{};                     /* [H, 2*H] */
    const __nv_bfloat16* input_ln_w          = nullptr; /* [H] */
    bool                 fused_qkv           = false;
    M5LinearWeight       qkv_proj{};
    M5LinearWeight       q_proj{};
    M5LinearWeight       k_proj{};
    M5LinearWeight       v_proj{};
    M5LinearWeight       o_proj{};
    /* Optional 4-head DSA / single-head SDSA Lightning Indexer */
    bool                 has_indexer         = false;
    bool                 idx_multi_head      = false;
    uint32_t             idx_n_heads         = 1u;
    uint32_t             idx_head_dim        = M5_SDSA_INDEX_DIM;
    uint32_t             idx_topk            = 0u;
    float                idx_norm_eps        = 1.0e-6f;
    const __nv_bfloat16* idx_q_norm_w        = nullptr; /* [H] LayerNorm weight */
    const __nv_bfloat16* idx_q_norm_b        = nullptr; /* [H] LayerNorm bias */
    M5LinearWeight       idx_q_proj{};                  /* [idx_n_heads * idx_head_dim, H] */
    M5LinearWeight       idx_k_proj{};                  /* [idx_head_dim, H] */
    const __nv_bfloat16* idx_k_norm_w        = nullptr; /* [idx_head_dim] LayerNorm weight */
    const __nv_bfloat16* idx_k_norm_b        = nullptr; /* [idx_head_dim] LayerNorm bias */
    M5LinearWeight       idx_w_proj{};                  /* [idx_n_heads, H] */
    const __nv_bfloat16* shortcut_input_ln_w = nullptr; /* [H] */
    const __nv_bfloat16* pre_moe_ln_w        = nullptr; /* [H] */
    const __nv_bfloat16* gate_w_bf16         = nullptr;
    const float*         gate_w_fp32         = nullptr;
    const float*         e_score_bias        = nullptr;
    M5LinearWeight       fc1_latent_proj{};
    M5ExpertWeights      experts{};
    const __nv_bfloat16* fc2_norm_w          = nullptr;
    M5LinearWeight       fc2_latent_proj{};
    M5LinearWeight       shared_up_proj{};
    M5LinearWeight       shared_down_proj{};
    const __nv_bfloat16* shortcut_post_norm_w = nullptr;
    const __nv_bfloat16* final_ln_w          = nullptr; /* [H] */

    /* Demand-paged VmmSlab KV + DSA Indexer caches (BF16 or Group-32 FP8 E4M3 + FP32 scale).
     * Indexed by dynamic free-lane pool [0..max_batch-1] and 0-based relative pos (pos - kv_start)
     * so idle slots and prefill prefixes consume 0 physical UMA bytes! */
    sparkles::VmmSlab     k_slab;
    sparkles::VmmSlab     v_slab;
    sparkles::VmmSlab     k_scale_slab;
    sparkles::VmmSlab     v_scale_slab;
    sparkles::VmmSlab     idx_k_slab;
    sparkles::VmmSlab     idx_k_scale_slab;
    void*                 k_cache       = nullptr; /* [max_batch, max_ctx, D] BF16 or E4M3 */
    void*                 v_cache       = nullptr; /* [max_batch, max_ctx, D] BF16 or E4M3 */
    float*                k_scale_cache = nullptr; /* [max_batch, max_ctx, D/32] FP32 if kv_fp8 */
    float*                v_scale_cache = nullptr; /* [max_batch, max_ctx, D/32] FP32 if kv_fp8 */
    void*                 idx_k_cache   = nullptr; /* [max_batch, max_ctx, idx_D] BF16 or E4M3 */
    float*                idx_k_scale   = nullptr; /* [max_batch, max_ctx, idx_D/32] FP32 if idx_fp8 */
    __nv_bfloat16*        slot_hidden   = nullptr; /* [max_batch, H] latest accepted hidden */
    std::vector<uint32_t> slot_pos;                /* [max_batch] */
    std::vector<uint32_t> slot_kv_start;           /* [max_batch] first populated MTP KV pos */
    std::vector<uint32_t> slot_kv_end;             /* [max_batch] exclusive end of valid MTP KV [start..end) */
    std::vector<int32_t>  slot_to_lane;            /* [max_batch] active VMM lane or -1 */
    std::vector<uint8_t>  lane_in_use;             /* [max_batch] lane occupancy bitmap */
    std::vector<float>    acc_num_ema;             /* [max_batch] EMA of base n_acc (depth-invariant MLE numerator) */
    std::vector<float>    acc_den_ema;             /* [max_batch] EMA of base trials (MLE denominator) */
    std::vector<float>    b1_d5_num_ema;           /* [max_batch] B==1 marginal d in {3,4} acceptance numerator */
    std::vector<float>    b1_d5_den_ema;           /* [max_batch] B==1 marginal d in {3,4} trials denominator */
    std::vector<float>    b1_d7_num_ema;           /* [max_batch] B==1 marginal d in {5,6} acceptance numerator */
    std::vector<float>    b1_d7_den_ema;           /* [max_batch] B==1 marginal d in {5,6} trials denominator */
    std::vector<uint32_t> b1_spec_rounds;          /* [max_batch] completed B==1 spec rounds (warmup gate) */
    std::vector<uint32_t> b1_low_streak;           /* [max_batch] consecutive n_acc<=1 rounds for burst drop */
    std::vector<uint32_t> b1_d5_cooldown;          /* [max_batch] rounds holding kd<=3 after d5 miss/burst */
    std::vector<uint32_t> b1_d5_backoff;           /* [max_batch] exponential backoff (6->12->24) for k=5 probes */
    std::vector<uint32_t> b1_d7_cooldown;          /* [max_batch] rounds holding kd<=5 after d7 miss/burst */
    std::vector<uint32_t> b1_d7_backoff;           /* [max_batch] exponential backoff (6->12->24) for k=7 probes */
    std::vector<uint32_t> b1_stepdown_cap;         /* [max_batch] 1-round cap on k=7 hard miss */
    /* Wave 16B: Decoupled per-slot EMAs & cooldowns for Tier-0 Suffix bypass & Tier-1 MTP-3+Suffix tail */
    std::vector<float>    b1_suf_num_ema;          /* [max_batch] Tier-0 Suffix acceptance numerator */
    std::vector<float>    b1_suf_den_ema;          /* [max_batch] Tier-0 Suffix acceptance denominator */
    std::vector<uint32_t> b1_suf_cooldown;         /* [max_batch] cooldown rounds after weak Tier-0 probe */
    std::vector<uint32_t> b1_suf_backoff;          /* [max_batch] exponential backoff (6->12->24) */
    std::vector<float>    b1_ext_num_ema;          /* [max_batch] Tier-1 MTP-3+Suffix tail acceptance numerator */
    std::vector<float>    b1_ext_den_ema;          /* [max_batch] Tier-1 MTP-3+Suffix tail acceptance denominator */
    std::vector<uint32_t> b1_ext_cooldown;         /* [max_batch] cooldown rounds after weak Tier-1 tail probe */
    std::vector<uint32_t> b1_ext_backoff;          /* [max_batch] exponential backoff (6->12->24) */
    /* Wave 21A: Decoupled per-slot EMA & cooldown for B==1 K in {16, 32} linear Suffix Big-Jump */
    std::vector<float>    b1_bj_num_ema;           /* [max_batch] Big-Jump acceptance numerator */
    std::vector<float>    b1_bj_den_ema;           /* [max_batch] Big-Jump acceptance denominator */
    std::vector<uint32_t> b1_bj_cooldown;          /* [max_batch] cooldown rounds after weak Big-Jump */
    std::vector<uint32_t> b1_bj_backoff;           /* [max_batch] exponential backoff (4->8->16->32) */
    std::atomic<uint64_t> depth_hist[M5_MTP_MAX_DEPTH + 1u]{}; /* telemetry: spec cycles by actual_kd */
    std::atomic<uint64_t> suf_b1_cycles{0ull};
    std::atomic<uint64_t> suf_b1_drafted{0ull};
    std::atomic<uint64_t> suf_b1_accepted{0ull};
    std::atomic<uint64_t> suf_bj16_cycles{0ull};
    std::atomic<uint64_t> suf_bj16_drafted{0ull};
    std::atomic<uint64_t> suf_bj16_accepted{0ull};
    std::atomic<uint64_t> suf_bj32_cycles{0ull};
    std::atomic<uint64_t> suf_bj32_drafted{0ull};
    std::atomic<uint64_t> suf_bj32_accepted{0ull};
    std::atomic<uint64_t> suf_ext_cycles{0ull};
    std::atomic<uint64_t> suf_ext_drafted{0ull};
    std::atomic<uint64_t> suf_ext_accepted{0ull};
    std::atomic<uint64_t> suf_batch_cycles{0ull};
    std::atomic<uint64_t> suf_batch_drafted{0ull};
    std::atomic<uint64_t> suf_batch_accepted{0ull};
    /* Optional Wave 17A diagnostic counters (printed only when SPARKLES_M5_MTP_Q2_STATS=1) */
    std::atomic<uint64_t> q2d_cycles{0ull};
    std::atomic<uint64_t> q2d_d0_acc{0ull};
    std::atomic<uint64_t> q2d_d0_rare_draft{0ull};
    std::atomic<uint64_t> q2d_d0_rare_acc{0ull};
    std::atomic<uint64_t> q2d_d0_rare_tgt{0ull};
    std::atomic<uint64_t> q2d_tot_draft{0ull};
    std::atomic<uint64_t> q2d_tot_acc{0ull};
    uint32_t              ar_probe_cnt = 0u;       /* periodic kd=1 re-probe counter when B>=5 AR gate triggers */
    /* Wave 22B: M5-native per-slot conditional survival EMAs & per-(sparse,B,kd) latency EMAs */
    std::vector<float>    batch_s1_num;            /* [max_batch] P(acc >= 1) numerator */
    std::vector<float>    batch_s1_den;            /* [max_batch] P(acc >= 1) denominator */
    std::vector<float>    batch_c2_num;            /* [max_batch] P(acc >= 2 | acc >= 1) numerator */
    std::vector<float>    batch_c2_den;            /* [max_batch] P(acc >= 2 | acc >= 1) denominator */
    std::vector<float>    batch_c3_num;            /* [max_batch] P(acc >= 3 | acc >= 2) numerator */
    std::vector<float>    batch_c3_den;            /* [max_batch] P(acc >= 3 | acc >= 2) denominator */
    float                 batch_lat_ms[2][9][4]{}; /* [0=dense,1=sparse][B=0..8][kd=1..3] */
    uint32_t              batch_lat_n[2][9][4]{};
    uint32_t              batch_probe_cd[2][9]{};  /* cooldown rounds between kd+1 probes */

    /* Scratch buffers for 1-token MTP draft steps */
    __nv_bfloat16* d_tok_emb    = nullptr; /* [H] (fallback path only) */
    __nv_bfloat16* d_eh_2h      = nullptr; /* [2*H] */
    __nv_bfloat16* d_h          = nullptr; /* [H] */
    __nv_bfloat16* d_h_out      = nullptr; /* [H] */
    __nv_bfloat16* d_h_alt      = nullptr; /* [H] ping-pong hidden buffer for zero-copy multi-depth draft */
    __nv_bfloat16* d_x_norm     = nullptr; /* [H] */
    __nv_bfloat16* d_qkv_buf    = nullptr; /* [(HQ+2)*D] */
    __nv_bfloat16* d_q          = nullptr; /* [HQ*D] */
    __nv_bfloat16* d_k          = nullptr; /* [D] */
    __nv_bfloat16* d_v          = nullptr; /* [D] */
    __nv_bfloat16* d_idx_q_in   = nullptr; /* [H] LayerNorm scratch for DSA indexer */
    __nv_bfloat16* d_idx_q      = nullptr; /* [idx_n_heads * idx_head_dim] */
    __nv_bfloat16* d_idx_k      = nullptr; /* [idx_head_dim] */
    __nv_bfloat16* d_idx_w      = nullptr; /* [idx_n_heads] */
    float*         d_idx_scores = nullptr; /* [max_ctx] */
    int32_t*       d_idx_topk   = nullptr; /* [idx_topk] */
    int32_t*       d_idx_valid  = nullptr; /* [1] */
    __nv_bfloat16* d_attn_tmp   = nullptr; /* [HQ*D] */
    __nv_bfloat16* d_attn_out   = nullptr; /* [H] */
    __nv_bfloat16* d_routed_in  = nullptr; /* [H] */
    __nv_bfloat16* d_shared_in  = nullptr; /* [H] */
    __nv_bfloat16* d_lat_in     = nullptr; /* [latent] */
    __nv_bfloat16* d_lat_out    = nullptr; /* [latent] */
    __nv_bfloat16* d_moe_mid    = nullptr; /* [max(top_k*moe_I, shared_I)] */
    float*         d_moe_acc    = nullptr; /* [latent] */
    __nv_bfloat16* d_moe_out    = nullptr; /* [H] */
    int32_t*       d_topk_ids   = nullptr; /* [top_k] */
    float*         d_topk_w     = nullptr; /* [top_k] */
    float*         d_draft_logits = nullptr; /* [V] */
    int32_t*          d_tok_scalar    = nullptr; /* [1] */
    int32_t*          d_draft_seq     = nullptr; /* [8] device token sequence [cur_tok, draft_1..kd] */
    M5SamplingParams* d_greedy_sp     = nullptr; /* [8] pre-initialized greedy params for draft & verify */
    M5SamplingParams* d_stoch_sp      = nullptr; /* [1] */
    M5SamplingParams* d_draft_sps     = nullptr; /* [8] per-depth sampling params for zero-sync draft loop */
    int32_t*          d_verify_toks   = nullptr; /* [8] */
    float*            d_draft_probs   = nullptr; /* [max(max_batch_spec*4, 8), V] for lossless stochastic rejection sampling */
    float*            d_target_probs  = nullptr; /* [V] */
    float*            d_res_probs     = nullptr; /* [V] */
    float*            d_res_sum       = nullptr; /* [1] */
    uint32_t*         d_draft_seen    = nullptr; /* [seen_mask_words] */

    /* In-GPU per-(batch_slot, step, layer) GDP verify checkpoint buffers (zero CPU D2H/H2D rollback,
     * VmmSlab demand-paged so boot & c1..c4 pay 0 extra physical UMA until higher B is used!) */
    static constexpr uint32_t MAX_BATCH_SPEC = 8u;
    uint32_t          max_batch_spec      = 1u;
    uint32_t          num_gdp_layers      = 0u;
    uint32_t          gdp_ckpt_max_batch  = 0u;
    uint32_t          gdp_ckpt_base_steps = 0u; /* steps 0..base_steps-1 (<=3) across all B slots */
    uint32_t          gdp_ckpt_max_steps  = 0u; /* total steps for B==1 (<=7) */
    uint32_t          gdp_ssm_elems       = 0u;
    uint32_t          gdp_conv_elems      = 0u;
    sparkles::VmmSlab gdp_ssm_ckpt_slab;
    sparkles::VmmSlab gdp_conv_ckpt_slab;
    sparkles::VmmSlab gdp_deep_ssm_ckpt_slab;
    sparkles::VmmSlab gdp_deep_conv_ckpt_slab;
    float*            d_gdp_ssm_ckpts       = nullptr; /* [max_batch_spec, base_steps, num_gdp_layers, ssm_elems] */
    __nv_bfloat16*    d_gdp_conv_ckpts      = nullptr; /* [max_batch_spec, base_steps, num_gdp_layers, conv_elems] */
    float*            d_gdp_deep_ssm_ckpts  = nullptr; /* [1, max_steps - base_steps, num_gdp_layers, ssm_elems] */
    __nv_bfloat16*    d_gdp_deep_conv_ckpts = nullptr; /* [1, max_steps - base_steps, num_gdp_layers, conv_elems] */
    float**           d_gdp_ssm_ptrs        = nullptr; /* [num_gdp_layers] -> eng->gdp_ssm_states[g] */
    __nv_bfloat16**   d_gdp_conv_ptrs       = nullptr; /* [num_gdp_layers] -> eng->gdp_conv_states[g] */

    /* Greedy & Stochastic Fork-Join MTP draft CUDA Graphs ([0]=dense, [1]=sparse; kd = 1..7) + pinned staging */
    static constexpr uint32_t STOCH_GRID     = 32u;
    static constexpr uint32_t STOCH_CAND_CAP = 2048u;
    __nv_bfloat16*    d_h_seed             = nullptr; /* [H] per-step seed hidden for graph draft d=0 */
    uint32_t*         d_mtp_meta           = nullptr; /* [4] {lane, base_rel_pos, 0, 0} */
    uint32_t*         h_mtp_meta           = nullptr; /* pinned host [4] */
    int32_t*          h_draft_seq          = nullptr; /* pinned host [8] */
    int32_t*          h_verify_toks        = nullptr; /* pinned host [8] */
    M5SamplingParams* h_draft_sps          = nullptr; /* pinned host [8] */
    float*            d_target_probs_batch = nullptr; /* [max_batch_spec, 4, V] unnormalized/normalized target weights */
    float*            d_blk_max            = nullptr; /* [max_batch_spec * 4, 32] */
    int32_t*          d_blk_argmax         = nullptr; /* [max_batch_spec * 4, 32] */
    float*            d_blk_sum            = nullptr; /* [max_batch_spec * 4, 32] */
    float*            d_draft_invZ         = nullptr; /* [max_batch_spec * 4] */
    int32_t*          d_draft_argmax       = nullptr; /* [max_batch_spec * 4] */
    float*            d_target_invZ        = nullptr; /* [max_batch_spec * 4] */
    int32_t*          d_target_argmax      = nullptr; /* [max_batch_spec * 4] */
    float*            d_res_blk_sum        = nullptr; /* [max_batch_spec, 32] */
    int32_t*          d_stoch_out          = nullptr; /* [max(max_batch_spec*8, 16)] {n_acc, out_tok[0..kd], ...} */
    int32_t*          h_stoch_out          = nullptr; /* pinned host [max_batch_spec, 8] */
    /* Stage 3B-2: Exact GPU top_p / top_k candidate + 32-bin exponent-histogram scratch (~0.52 MiB total). */
    float*            d_stoch_cand_v       = nullptr; /* [stoch_rows, STOCH_CAND_CAP] */
    int32_t*          d_stoch_cand_i       = nullptr; /* [stoch_rows, STOCH_CAND_CAP] */
    uint32_t*         d_stoch_cand_cnt     = nullptr; /* [stoch_rows] */
    uint32_t*         d_stoch_cand_cnt2    = nullptr; /* [stoch_rows] */
    uint32_t*         d_stoch_bin_cnt      = nullptr; /* [stoch_rows, 32] */
    float*            d_stoch_bin_sum      = nullptr; /* [stoch_rows, 32] */
    uint32_t*         d_stoch_row_ovf      = nullptr; /* [stoch_rows] */

    /* Track 8C / 9A / Wave 22B: Batched B=2..8 MTP draft/verify/rollback/refresh metadata & CUDA Graphs.
     * Pre-draft {meta, slot_ids, draft_toks} and post-verify {rb_meta, acc_row_idx, mark_pairs, ref_pack}
     * are packed into single contiguous buffers (1 H2D DMA pre-draft, 1 H2D DMA post-verify). */
    uint32_t*         d_batch_pre_pack     = nullptr; /* [7 * MAX_BATCH_SPEC]: {meta(2), slot_ids(1), draft_toks(4)} */
    uint32_t*         h_batch_pre_pack     = nullptr; /* pinned host */
    uint32_t*         d_batch_meta         = nullptr; /* alias -> d_batch_pre_pack + 0 */
    uint32_t*         h_batch_meta         = nullptr; /* alias -> h_batch_pre_pack + 0 */
    uint32_t*         d_batch_slot_ids     = nullptr; /* alias -> d_batch_pre_pack + 2*MB */
    uint32_t*         h_batch_slot_ids     = nullptr; /* alias -> h_batch_pre_pack + 2*MB */
    int32_t*          d_batch_draft_toks   = nullptr; /* alias -> d_batch_pre_pack + 3*MB */
    int32_t*          h_batch_draft_toks   = nullptr; /* alias -> h_batch_pre_pack + 3*MB */
    int32_t*          d_batch_verify_seq   = nullptr; /* [4 * MAX_BATCH_SPEC] slot-major [b*K + k] */
    int32_t*          h_batch_verify_seq   = nullptr; /* pinned host */
    int32_t*          d_batch_verify_toks  = nullptr; /* [4 * MAX_BATCH_SPEC] */
    int32_t*          h_batch_verify_toks  = nullptr; /* pinned host */
    M5SamplingParams* d_batch_draft_sps    = nullptr; /* [4 * MAX_BATCH_SPEC] depth-major [d*B + b] */
    M5SamplingParams* h_batch_draft_sps    = nullptr; /* pinned host */
    M5SamplingParams* d_batch_verify_sps   = nullptr; /* [MAX_BATCH_SPEC] */
    M5SamplingParams* h_batch_verify_sps   = nullptr; /* pinned host */
    uint32_t*         d_batch_max_acc      = nullptr; /* [MAX_BATCH_SPEC] */
    uint32_t*         h_batch_max_acc      = nullptr; /* pinned host */
    uint32_t*         d_commit_pack        = nullptr; /* [28 * MAX_BATCH_SPEC]: {rb(3), acc_row(1), mark(8), ref(16)} */
    uint32_t*         h_commit_pack        = nullptr; /* pinned host */
    uint32_t*         d_rb_meta            = nullptr; /* alias -> d_commit_pack + 0 */
    uint32_t*         h_rb_meta            = nullptr; /* alias -> h_commit_pack + 0 */
    uint32_t*         d_acc_row_idx        = nullptr; /* alias -> d_commit_pack + 3*MB */
    uint32_t*         h_acc_row_idx        = nullptr; /* alias -> h_commit_pack + 3*MB */
    uint32_t*         d_mark_pairs         = nullptr; /* alias -> d_commit_pack + 4*MB */
    uint32_t*         h_mark_pairs         = nullptr; /* alias -> h_commit_pack + 4*MB */
    uint32_t*         d_ref_pack           = nullptr; /* alias -> d_commit_pack + 12*MB */
    uint32_t*         h_ref_pack           = nullptr; /* alias -> h_commit_pack + 12*MB */
    int32_t*          d_ref_toks           = nullptr; /* alias -> d_ref_pack + 0 */
    uint32_t*         d_ref_h_idx          = nullptr; /* alias -> d_ref_pack + 4*MB */
    uint32_t*         d_ref_lanes          = nullptr; /* alias -> d_ref_pack + 8*MB */
    uint32_t*         d_ref_rel_pos        = nullptr; /* alias -> d_ref_pack + 12*MB */
    int32_t*          h_ref_toks           = nullptr; /* alias -> h_ref_pack + 0 */
    uint32_t*         h_ref_h_idx          = nullptr; /* alias -> h_ref_pack + 4*MB */
    uint32_t*         h_ref_lanes          = nullptr; /* alias -> h_ref_pack + 8*MB */
    uint32_t*         h_ref_rel_pos        = nullptr; /* alias -> h_ref_pack + 12*MB */

    /* Track 7A: persistent AR-decode batched MTP KV ingest metadata ([max_batch]) */
    int32_t*          d_ar_toks            = nullptr;
    uint32_t*         d_ar_slots           = nullptr;
    uint32_t*         d_ar_lanes           = nullptr;
    uint32_t*         d_ar_rel_pos         = nullptr;
    int32_t*          h_ar_toks            = nullptr; /* pinned host */
    uint32_t*         h_ar_slots           = nullptr; /* pinned host */
    uint32_t*         h_ar_lanes           = nullptr; /* pinned host */
    uint32_t*         h_ar_rel_pos         = nullptr; /* pinned host */
    M5DecodeGraphSlot draft_graphs[2][M5_MTP_MAX_DEPTH + 1u]{};       /* [0]=dense, [1]=sparse; kd in [1..7] */
    M5DecodeGraphSlot stoch_draft_graphs[2][M5_MTP_MAX_DEPTH + 1u]{}; /* [0]=dense, [1]=sparse; kd in [1..7] */
    M5DecodeGraphSlot batch_draft_graphs[2][MAX_BATCH_SPEC + 1u][4]{};
    M5DecodeGraphSlot batch_stoch_draft_graphs[2][MAX_BATCH_SPEC + 1u][4]{};

    /* Wave 10 Track 10A: Dedicated 64K NVFP4 Tekken draft lm_head (+113.2 MiB VRAM;
     * target eng->lm_head stays 100% untouched for mathematically lossless verification)
     * + tiny partial argmax scratch for fused greedy online argmax (T=1 & B=2..8). */
    static constexpr uint32_t NVFP4_ARGMAX_MAX_PARTS = 576u;
    bool              has_nvfp4_draft_lm   = false;
    M5LinearWeight    draft_lm_nvfp4{};
    float*            d_nvfp4_part_val     = nullptr; /* [max_batch_spec * NVFP4_ARGMAX_MAX_PARTS] */
    int32_t*          d_nvfp4_part_idx     = nullptr; /* [max_batch_spec * NVFP4_ARGMAX_MAX_PARTS] */

    /* Wave 11 Track 11C: On-GPU NVFP4 MTP-Layer Dense Body metadata */
    bool              has_nvfp4_body       = false;
    uint32_t          nvfp4_body_mask      = 0u;

    /* Wave 11 Track 11C: Zero-Bloat Copy-on-Write / Delta Host-RAM MTP KV Prefix Checkpoints.
     * Periodic checkpoints along an append-only prefix [0..p0], [0..p1], ..., [0..p15] share
     * immutable 4096-token host chunks via std::shared_ptr instead of re-copying the full
     * 1.09 GiB history at 1M context (~18.2 GiB -> ~1.14 GiB host RSS, ~10x faster saves!). */
    struct MtpKvChunk {
        uint32_t             n_toks = 0u;
        std::vector<uint8_t> bytes;
    };
    struct MtpKvCowHandle {
        uint32_t                                       kv_start = UINT32_MAX;
        uint32_t                                       kv_end   = 0u;
        std::vector<std::shared_ptr<const MtpKvChunk>> chunks;
    };
    struct MtpSlotCowState {
        uint32_t                                       kv_start = UINT32_MAX;
        int32_t                                        lane     = -1;
        std::vector<std::shared_ptr<const MtpKvChunk>> full_chunks;
    };
    struct MtpKvCowManifest {
        uint32_t magic;
        uint32_t version;
        uint64_t epoch;
        uint64_t handle_id;
        uint32_t kv_start;
        uint32_t kv_end;
    };
    struct MtpKvCowStore {
        static constexpr uint32_t CHUNK_TOKS = 4096u;
        static constexpr uint32_t MAGIC      = 0x4F43544Du; /* "MTCO" */
        static constexpr uint32_t VERSION    = 1u;

        std::mutex                                    mu;
        uint64_t                                      epoch          = 0ull;
        uint64_t                                      next_handle_id = 1ull;
        std::unordered_map<uint64_t, MtpKvCowHandle>  handles;
        std::vector<MtpSlotCowState>                  slot_state;
    };
    mutable MtpKvCowStore kv_cow;

    template <typename T>
    T* alloc_gpu_on_device(size_t count, int dev) {
        if (count == 0u) return nullptr;
        void* p = nullptr;
        const size_t bytes = count * sizeof(T);
        if (dev != 0) cudaSetDevice(dev);
        const cudaError_t err = cudaMalloc(&p, bytes);
        if (dev != 0) cudaSetDevice(0);
        if (err != cudaSuccess) return nullptr;
        gpu_allocs.push_back(GpuAlloc{dev, p, bytes});
        gpu_bytes += bytes;
        return static_cast<T*>(p);
    }

    template <typename T>
    T* alloc_gpu(size_t count) {
        return alloc_gpu_on_device<T>(count, 0);
    }

    void free_gpu_if_owned(const void* ptr) {
        if (!ptr) return;
        for (size_t i = 0u; i < gpu_allocs.size(); ++i) {
            if (gpu_allocs[i].ptr == ptr) {
                if (gpu_allocs[i].dev != 0) cudaSetDevice(gpu_allocs[i].dev);
                cudaFree(gpu_allocs[i].ptr);
                if (gpu_allocs[i].dev != 0) cudaSetDevice(0);
                if (gpu_bytes >= gpu_allocs[i].bytes) gpu_bytes -= gpu_allocs[i].bytes;
                gpu_allocs[i] = gpu_allocs.back();
                gpu_allocs.pop_back();
                return;
            }
        }
    }

    size_t vmm_mapped_bytes() const {
        return k_slab.mapped() + v_slab.mapped() +
               k_scale_slab.mapped() + v_scale_slab.mapped() +
               idx_k_slab.mapped() + idx_k_scale_slab.mapped() +
               gdp_ssm_ckpt_slab.mapped() + gdp_conv_ckpt_slab.mapped() +
               gdp_deep_ssm_ckpt_slab.mapped() + gdp_deep_conv_ckpt_slab.mapped();
    }
};

/* ============================================================================
 * Wave 10 Track 10A: Dedicated 64K NVFP4 Tekken Draft lm_head Quantizer &
 * Fused 256-bit SM121 NVFP4 GEMV + Online Argmax (T=1 & Batched B=2..8)
 *
 * All kernels are `static __global__` inside m5_mtp.cu (0 CALL.REL, STACK:0 LOCAL:0).
 * Target `eng->lm_head` is never modified: verification stays 100% lossless!
 * ============================================================================ */

static __device__ __forceinline__ uint32_t mtp_ld_evict_first_u32(const void* ptr, uint64_t l2_pol) {
    uint32_t v;
#if SPARKLES_HAS_L2_CACHE_HINT
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;"
                 : "=r"(v) : "l"(ptr), "l"(l2_pol));
#else
    (void)l2_pol;
    asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];"
                 : "=r"(v) : "l"(ptr));
#endif
    return v;
}

static __device__ __forceinline__ uint16_t mtp_ld_evict_first_u16(const void* ptr, uint64_t l2_pol) {
    unsigned short v;
#if SPARKLES_HAS_L2_CACHE_HINT
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.u16 %0, [%1], %2;"
                 : "=h"(v) : "l"(ptr), "l"(l2_pol));
#else
    (void)l2_pol;
    asm volatile("ld.global.nc.L1::no_allocate.u16 %0, [%1];"
                 : "=h"(v) : "l"(ptr));
#endif
    return (uint16_t)v;
}

static __device__ __forceinline__ uint4 mtp_ld_nc_128b(const void* ptr) {
    uint4 v;
    asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
}

static __device__ __forceinline__ uint8_t mtp_pdl_ld_u8(const void* ptr) {
    uint32_t v;
    asm volatile("ld.global.u8 %0, [%1];" : "=r"(v) : "l"(ptr));
    return (uint8_t)v;
}

static __device__ __forceinline__ void mtp_atomic_max_f32_nonneg(float* addr, float val) {
    unsigned int* uaddr = reinterpret_cast<unsigned int*>(addr);
    unsigned int old = *uaddr;
    const unsigned int desired = __float_as_uint(val);
    while (desired > old) {
        const unsigned int prev = atomicCAS(uaddr, old, desired);
        if (prev == old) break;
        old = prev;
    }
}

static __global__ void __launch_bounds__(256) mtp_nvfp4_amax_mxfp8_kernel(
    const uint8_t* __restrict__ src_e4m3,
    const uint8_t* __restrict__ src_scale,
    uint32_t rows, uint32_t cols,
    float* __restrict__ out_amax)
{
    __shared__ float s_max[8];
    const uint32_t n_blk32   = cols >> 5;
    const uint64_t total_b32 = (uint64_t)rows * n_blk32;
    const uint64_t stride    = (uint64_t)gridDim.x * 256ull;
    const bool aligned16     = (((uintptr_t)src_e4m3 & 15u) == 0u);
    const uint4* src_u4      = reinterpret_cast<const uint4*>(src_e4m3);

    float local_max = 0.0f;
    for (uint64_t bid = (uint64_t)blockIdx.x * 256ull + threadIdx.x; bid < total_b32; bid += stride) {
        const float sc = ue8m0_to_f32(src_scale[bid]);
        float bmax = 0.0f;
        if (aligned16) {
            const uint4 lo = src_u4[bid * 2ull];
            const uint4 hi = src_u4[bid * 2ull + 1ull];
            auto acc_u32 = [&](uint32_t q4) {
                const float4 f = e4m3x4_to_f32x4(q4);
                bmax = fmaxf(bmax, fmaxf(fmaxf(fabsf(f.x), fabsf(f.y)), fmaxf(fabsf(f.z), fabsf(f.w))));
            };
            acc_u32(lo.x); acc_u32(lo.y); acc_u32(lo.z); acc_u32(lo.w);
            acc_u32(hi.x); acc_u32(hi.y); acc_u32(hi.z); acc_u32(hi.w);
        } else {
            const uint64_t base = bid << 5;
            #pragma unroll
            for (uint32_t i = 0u; i < 32u; ++i) {
                bmax = fmaxf(bmax, fabsf(m5_e4m3_to_f32(src_e4m3[base + i])));
            }
        }
        local_max = fmaxf(local_max, bmax * sc);
    }

    local_max = warp_max(local_max);
    if ((threadIdx.x & 31u) == 0u) s_max[threadIdx.x >> 5] = local_max;
    __syncthreads();
    if (threadIdx.x == 0u) {
        float m = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) m = fmaxf(m, s_max[w]);
        mtp_atomic_max_f32_nonneg(out_amax, m);
    }
}

static __global__ void __launch_bounds__(256) mtp_nvfp4_amax_bf16_kernel(
    const __nv_bfloat16* __restrict__ src_bf16,
    uint32_t rows, uint32_t cols,
    float* __restrict__ out_amax)
{
    __shared__ float s_max[8];
    const uint32_t n_blk16   = cols >> 4;
    const uint32_t total_b16 = rows * n_blk16;
    const uint32_t stride    = gridDim.x * 256u;
    const bool aligned16     = (((uintptr_t)src_bf16 & 15u) == 0u);
    const uint4* sv          = reinterpret_cast<const uint4*>(src_bf16);

    float local_max = 0.0f;
    for (uint32_t bid = blockIdx.x * 256u + threadIdx.x; bid < total_b16; bid += stride) {
        if (aligned16) {
            const uint4 a = sv[(uint64_t)bid * 2ull];
            const uint4 b = sv[(uint64_t)bid * 2ull + 1ull];
            float m = fmaxf(fabsf(bf16x2_lo_f32(a.x)), fabsf(bf16x2_hi_f32(a.x)));
            m = fmaxf(m, fmaxf(fabsf(bf16x2_lo_f32(a.y)), fabsf(bf16x2_hi_f32(a.y))));
            m = fmaxf(m, fmaxf(fabsf(bf16x2_lo_f32(a.z)), fabsf(bf16x2_hi_f32(a.z))));
            m = fmaxf(m, fmaxf(fabsf(bf16x2_lo_f32(a.w)), fabsf(bf16x2_hi_f32(a.w))));
            m = fmaxf(m, fmaxf(fabsf(bf16x2_lo_f32(b.x)), fabsf(bf16x2_hi_f32(b.x))));
            m = fmaxf(m, fmaxf(fabsf(bf16x2_lo_f32(b.y)), fabsf(bf16x2_hi_f32(b.y))));
            m = fmaxf(m, fmaxf(fabsf(bf16x2_lo_f32(b.z)), fabsf(bf16x2_hi_f32(b.z))));
            m = fmaxf(m, fmaxf(fabsf(bf16x2_lo_f32(b.w)), fabsf(bf16x2_hi_f32(b.w))));
            local_max = fmaxf(local_max, m);
        } else {
            const uint64_t base = (uint64_t)bid << 4;
            #pragma unroll
            for (uint32_t i = 0u; i < 16u; ++i) {
                local_max = fmaxf(local_max, fabsf(__bfloat162float(src_bf16[base + i])));
            }
        }
    }
    local_max = warp_max(local_max);
    if ((threadIdx.x & 31u) == 0u) s_max[threadIdx.x >> 5] = local_max;
    __syncthreads();
    if (threadIdx.x == 0u) {
        float m = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) m = fmaxf(m, s_max[w]);
        mtp_atomic_max_f32_nonneg(out_amax, m);
    }
}

static __global__ void mtp_nvfp4_finalize_scale2_kernel(float* __restrict__ d_scale2) {
    if (threadIdx.x == 0u && blockIdx.x == 0u) {
        const float amax = *d_scale2;
        /* NVFP4 global scale_2 maps tensor amax into E4M3(448) * E2M1(6) = 2688 */
        *d_scale2 = (amax > 0.0f) ? (amax * (1.0f / (448.0f * 6.0f))) : 1.0f;
    }
}

static __device__ __forceinline__ uint32_t mtp_nvfp4_pack4_f32(const float4& fv, float mul) {
    const uint32_t n0 = (uint32_t)(m5_f32_to_e2m1(fv.x * mul) & 0x0Fu);
    const uint32_t n1 = (uint32_t)(m5_f32_to_e2m1(fv.y * mul) & 0x0Fu);
    const uint32_t n2 = (uint32_t)(m5_f32_to_e2m1(fv.z * mul) & 0x0Fu);
    const uint32_t n3 = (uint32_t)(m5_f32_to_e2m1(fv.w * mul) & 0x0Fu);
    return n0 | (n1 << 4) | (n2 << 8) | (n3 << 12);
}

static __device__ __forceinline__ uint2 mtp_nvfp4_quant_blk16_f32(
    const float4& f0, const float4& f1, const float4& f2, const float4& f3,
    float pre_scale, float inv_6s2, float scale2, uint8_t& out_e4)
{
    float bmax = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f0.z), fabsf(f0.w)));
    bmax = fmaxf(bmax, fmaxf(fmaxf(fabsf(f1.x), fabsf(f1.y)), fmaxf(fabsf(f1.z), fabsf(f1.w))));
    bmax = fmaxf(bmax, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f2.z), fabsf(f2.w))));
    bmax = fmaxf(bmax, fmaxf(fmaxf(fabsf(f3.x), fabsf(f3.y)), fmaxf(fabsf(f3.z), fabsf(f3.w))));
    bmax *= pre_scale;
    const uint8_t e4 = dev_float_to_e4m3_rn(bmax * inv_6s2);
    out_e4 = e4;
    const float eff_s = m5_e4m3_to_f32(e4) * scale2;
    const float mul   = (eff_s > 0.0f) ? (pre_scale * fast_rcp_f32(eff_s)) : 0.0f;
    const uint32_t p0 = mtp_nvfp4_pack4_f32(f0, mul) | (mtp_nvfp4_pack4_f32(f1, mul) << 16);
    const uint32_t p1 = mtp_nvfp4_pack4_f32(f2, mul) | (mtp_nvfp4_pack4_f32(f3, mul) << 16);
    return make_uint2(p0, p1);
}

/* 1 thread = 1 MXFP8 block-32 -> 2 NVFP4 block-16s (16 packed bytes + 2 E4M3 scale bytes). */
static __global__ void __launch_bounds__(256) mtp_nvfp4_quant_mxfp8_kernel(
    const uint8_t* __restrict__ src_e4m3,
    const uint8_t* __restrict__ src_scale,
    uint8_t* __restrict__ dst_packed,
    uint8_t* __restrict__ dst_scale,
    const float* __restrict__ d_scale2,
    uint32_t rows, uint32_t cols)
{
    const uint32_t n_blk32   = cols >> 5;
    const uint64_t total_b32 = (uint64_t)rows * n_blk32;
    const uint64_t bid       = (uint64_t)blockIdx.x * 256ull + threadIdx.x;
    if (bid >= total_b32) return;

    const float scale2   = *d_scale2;
    const float inv_6s2  = (scale2 > 0.0f) ? fast_rcp_f32(6.0f * scale2) : 0.0f;
    const float mxfp8_sc = ue8m0_to_f32(src_scale[bid]);

    uint4 lo, hi;
    if (((uintptr_t)src_e4m3 & 15u) == 0u) {
        const uint4* src_u4 = reinterpret_cast<const uint4*>(src_e4m3);
        lo = src_u4[bid * 2ull];
        hi = src_u4[bid * 2ull + 1ull];
    } else {
        const uint8_t* sp = src_e4m3 + (bid << 5);
        auto ld_u32 = [](const uint8_t* p) -> uint32_t {
            return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
                   ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
        };
        lo = make_uint4(ld_u32(sp + 0u),  ld_u32(sp + 4u),  ld_u32(sp + 8u),  ld_u32(sp + 12u));
        hi = make_uint4(ld_u32(sp + 16u), ld_u32(sp + 20u), ld_u32(sp + 24u), ld_u32(sp + 28u));
    }

    uint8_t e4_lo = 0u, e4_hi = 0u;
    const uint2 p_lo = mtp_nvfp4_quant_blk16_f32(
        e4m3x4_to_f32x4(lo.x), e4m3x4_to_f32x4(lo.y),
        e4m3x4_to_f32x4(lo.z), e4m3x4_to_f32x4(lo.w),
        mxfp8_sc, inv_6s2, scale2, e4_lo);
    const uint2 p_hi = mtp_nvfp4_quant_blk16_f32(
        e4m3x4_to_f32x4(hi.x), e4m3x4_to_f32x4(hi.y),
        e4m3x4_to_f32x4(hi.z), e4m3x4_to_f32x4(hi.w),
        mxfp8_sc, inv_6s2, scale2, e4_hi);

    if (((uintptr_t)dst_packed & 15u) == 0u) {
        reinterpret_cast<uint4*>(dst_packed)[bid] = make_uint4(p_lo.x, p_lo.y, p_hi.x, p_hi.y);
    } else {
        uint8_t* dp = dst_packed + (bid << 4);
        const uint32_t ws[4] = {p_lo.x, p_lo.y, p_hi.x, p_hi.y};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            dp[j * 4 + 0] = (uint8_t)(ws[j] & 0xFFu);
            dp[j * 4 + 1] = (uint8_t)((ws[j] >> 8) & 0xFFu);
            dp[j * 4 + 2] = (uint8_t)((ws[j] >> 16) & 0xFFu);
            dp[j * 4 + 3] = (uint8_t)((ws[j] >> 24) & 0xFFu);
        }
    }
    dst_scale[bid * 2ull]      = e4_lo;
    dst_scale[bid * 2ull + 1u] = e4_hi;
}

/* 1 thread = 1 NVFP4 block-16 from BF16 source (8 packed bytes + 1 E4M3 scale byte). */
static __global__ void __launch_bounds__(256) mtp_nvfp4_quant_bf16_kernel(
    const __nv_bfloat16* __restrict__ src_bf16,
    uint8_t* __restrict__ dst_packed,
    uint8_t* __restrict__ dst_scale,
    const float* __restrict__ d_scale2,
    uint32_t rows, uint32_t cols)
{
    const uint32_t n_blk16   = cols >> 4;
    const uint64_t total_b16 = (uint64_t)rows * n_blk16;
    const uint64_t bid       = (uint64_t)blockIdx.x * 256ull + threadIdx.x;
    if (bid >= total_b16) return;

    const float scale2  = *d_scale2;
    const float inv_6s2 = (scale2 > 0.0f) ? fast_rcp_f32(6.0f * scale2) : 0.0f;

    float4 f0, f1, f2, f3;
    if (((uintptr_t)src_bf16 & 15u) == 0u) {
        const uint4* sv = reinterpret_cast<const uint4*>(src_bf16);
        const uint4 a = sv[bid * 2ull];
        const uint4 b = sv[bid * 2ull + 1ull];
        f0 = make_float4(bf16x2_lo_f32(a.x), bf16x2_hi_f32(a.x), bf16x2_lo_f32(a.y), bf16x2_hi_f32(a.y));
        f1 = make_float4(bf16x2_lo_f32(a.z), bf16x2_hi_f32(a.z), bf16x2_lo_f32(a.w), bf16x2_hi_f32(a.w));
        f2 = make_float4(bf16x2_lo_f32(b.x), bf16x2_hi_f32(b.x), bf16x2_lo_f32(b.y), bf16x2_hi_f32(b.y));
        f3 = make_float4(bf16x2_lo_f32(b.z), bf16x2_hi_f32(b.z), bf16x2_lo_f32(b.w), bf16x2_hi_f32(b.w));
    } else {
        const __nv_bfloat16* sp = src_bf16 + (bid << 4);
        f0 = make_float4(__bfloat162float(sp[0]),  __bfloat162float(sp[1]),  __bfloat162float(sp[2]),  __bfloat162float(sp[3]));
        f1 = make_float4(__bfloat162float(sp[4]),  __bfloat162float(sp[5]),  __bfloat162float(sp[6]),  __bfloat162float(sp[7]));
        f2 = make_float4(__bfloat162float(sp[8]),  __bfloat162float(sp[9]),  __bfloat162float(sp[10]), __bfloat162float(sp[11]));
        f3 = make_float4(__bfloat162float(sp[12]), __bfloat162float(sp[13]), __bfloat162float(sp[14]), __bfloat162float(sp[15]));
    }

    uint8_t e4 = 0u;
    const uint2 packed = mtp_nvfp4_quant_blk16_f32(f0, f1, f2, f3, 1.0f, inv_6s2, scale2, e4);
    if (((uintptr_t)dst_packed & 7u) == 0u) {
        reinterpret_cast<uint2*>(dst_packed)[bid] = packed;
    } else {
        uint8_t* dp = dst_packed + (bid << 3);
        dp[0] = (uint8_t)(packed.x & 0xFFu);
        dp[1] = (uint8_t)((packed.x >> 8) & 0xFFu);
        dp[2] = (uint8_t)((packed.x >> 16) & 0xFFu);
        dp[3] = (uint8_t)((packed.x >> 24) & 0xFFu);
        dp[4] = (uint8_t)(packed.y & 0xFFu);
        dp[5] = (uint8_t)((packed.y >> 8) & 0xFFu);
        dp[6] = (uint8_t)((packed.y >> 16) & 0xFFu);
        dp[7] = (uint8_t)((packed.y >> 24) & 0xFFu);
    }
    dst_scale[bid] = e4;
}

/* Wave 15D: 0-ULP bit-exact fused Clamped Squared-ReLU epilogue for MTP NVFP4 shared_up_proj
 * (matches kernels_core.cu::m5_dev_clamped_relu2_epilogue bit-for-bit). */
static __device__ __forceinline__ float mtp_dev_clamped_relu2_epilogue(
    float x, float clamp_val, float inv_clamp)
{
    if (!(x > 0.0f)) return 0.0f;
    float v = x;
    if (clamp_val > 0.0f) {
        const float arg = x * inv_clamp;
        if (clamp_val == 16.0f) {
            float t;
            asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(arg));
            v = __bfloat162float(__float2bfloat16_rn(clamp_val * t));
        } else {
            v = __bfloat162float(__float2bfloat16_rn(clamp_val * tanhf(arg)));
        }
    }
    return v * v;
}

static __device__ __forceinline__ uint32_t mtp_prmt_b32(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t out;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(out) : "r"(a), "r"(b), "r"(sel));
    return out;
}

static __device__ __forceinline__ void mtp_transpose_4x4_lanes(
    uint32_t& p0, uint32_t& p1, uint32_t& p2, uint32_t& p3, uint32_t t)
{
    const bool s1 = (t & 1u) != 0u;
    const uint32_t ex0 = __shfl_xor_sync(0xFFFFFFFFu, s1 ? p0 : p1, 1);
    const uint32_t ex1 = __shfl_xor_sync(0xFFFFFFFFu, s1 ? p2 : p3, 1);
    if (s1) { p0 = ex0; p2 = ex1; } else { p1 = ex0; p3 = ex1; }

    const bool s2 = (t & 2u) != 0u;
    const uint32_t ex2 = __shfl_xor_sync(0xFFFFFFFFu, s2 ? p0 : p2, 2);
    const uint32_t ex3 = __shfl_xor_sync(0xFFFFFFFFu, s2 ? p1 : p3, 2);
    if (s2) { p0 = ex2; p1 = ex3; } else { p2 = ex2; p3 = ex3; }
}

static __device__ __forceinline__ void mtp_repack_nvfp4_u4_to_4p(
    const uint4& w, uint32_t t,
    uint32_t& p0, uint32_t& p1, uint32_t& p2, uint32_t& p3)
{
    const uint32_t lo01 = mtp_prmt_b32(w.x, w.y, 0x5140u);
    const uint32_t lo23 = mtp_prmt_b32(w.x, w.y, 0x7362u);
    const uint32_t hi01 = mtp_prmt_b32(w.z, w.w, 0x5140u);
    const uint32_t hi23 = mtp_prmt_b32(w.z, w.w, 0x7362u);
    p0 = mtp_prmt_b32(lo01, hi01, 0x5410u);
    p1 = mtp_prmt_b32(lo01, hi01, 0x7632u);
    p2 = mtp_prmt_b32(lo23, hi23, 0x5410u);
    p3 = mtp_prmt_b32(lo23, hi23, 0x7632u);
    mtp_transpose_4x4_lanes(p0, p1, p2, p3, t);
}

static __device__ __forceinline__ void mtp_e2m1x4_scaled_to_bf16x2x2(
    uint32_t q16, uint32_t sc_bf16x2, uint32_t& lo, uint32_t& hi)
{
    asm("{\n\t"
        ".reg .b8 b0, b1;\n\t"
        ".reg .b32 t1, v0, v1;\n\t"
        "shr.u32 t1, %2, 8;\n\t"
        "cvt.u8.u32 b0, %2;\n\t"
        "cvt.u8.u32 b1, t1;\n\t"
        "cvt.rn.bf16x2.e2m1x2 v0, b0;\n\t"
        "cvt.rn.bf16x2.e2m1x2 v1, b1;\n\t"
        "mul.bf16x2 %0, v0, %3;\n\t"
        "mul.bf16x2 %1, v1, %3;\n\t"
        "}" : "=r"(lo), "=r"(hi) : "r"(q16), "r"(sc_bf16x2));
}

static __device__ __forceinline__ uint32_t mtp_swiz_x256(uint32_t row, uint32_t c32) {
    return c32 ^ (row & 7u);
}

static __device__ __forceinline__ void mtp_ldmatrix_x2(
    uint32_t& r0, uint32_t& r1, const void* ptr)
{
    const uint32_t s = (uint32_t)__cvta_generic_to_shared(ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(s));
}

static __device__ __forceinline__ float mtp_bf16_dot16_f32_unpacked(
    uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3,
    uint32_t w4, uint32_t w5, uint32_t w6, uint32_t w7,
    const uint4& xa, const uint4& xb)
{
    float d = bf16x2_lo_f32(w0) * bf16x2_lo_f32(xa.x);
    d = fmaf(bf16x2_hi_f32(w0), bf16x2_hi_f32(xa.x), d);
    d = fmaf(bf16x2_lo_f32(w1), bf16x2_lo_f32(xa.y), d);
    d = fmaf(bf16x2_hi_f32(w1), bf16x2_hi_f32(xa.y), d);
    d = fmaf(bf16x2_lo_f32(w2), bf16x2_lo_f32(xa.z), d);
    d = fmaf(bf16x2_hi_f32(w2), bf16x2_hi_f32(xa.z), d);
    d = fmaf(bf16x2_lo_f32(w3), bf16x2_lo_f32(xa.w), d);
    d = fmaf(bf16x2_hi_f32(w3), bf16x2_hi_f32(xa.w), d);
    d = fmaf(bf16x2_lo_f32(w4), bf16x2_lo_f32(xb.x), d);
    d = fmaf(bf16x2_hi_f32(w4), bf16x2_hi_f32(xb.x), d);
    d = fmaf(bf16x2_lo_f32(w5), bf16x2_lo_f32(xb.y), d);
    d = fmaf(bf16x2_hi_f32(w5), bf16x2_hi_f32(xb.y), d);
    d = fmaf(bf16x2_lo_f32(w6), bf16x2_lo_f32(xb.z), d);
    d = fmaf(bf16x2_hi_f32(w6), bf16x2_hi_f32(xb.z), d);
    d = fmaf(bf16x2_lo_f32(w7), bf16x2_lo_f32(xb.w), d);
    d = fmaf(bf16x2_hi_f32(w7), bf16x2_hi_f32(xb.w), d);
    return d;
}

static __device__ __forceinline__ void mtp_fp4_blk16_2row_f32(
    uint32_t qa0, uint32_t qb0, uint32_t qa1, uint32_t qb1,
    const uint4& xa, const uint4& xb, float& d0, float& d1)
{
    const float x0  = bf16x2_lo_f32(xa.x), x1  = bf16x2_hi_f32(xa.x);
    const float x2  = bf16x2_lo_f32(xa.y), x3  = bf16x2_hi_f32(xa.y);
    const float x4  = bf16x2_lo_f32(xa.z), x5  = bf16x2_hi_f32(xa.z);
    const float x6  = bf16x2_lo_f32(xa.w), x7  = bf16x2_hi_f32(xa.w);
    const float x8  = bf16x2_lo_f32(xb.x), x9  = bf16x2_hi_f32(xb.x);
    const float x10 = bf16x2_lo_f32(xb.y), x11 = bf16x2_hi_f32(xb.y);
    const float x12 = bf16x2_lo_f32(xb.z), x13 = bf16x2_hi_f32(xb.z);
    const float x14 = bf16x2_lo_f32(xb.w), x15 = bf16x2_hi_f32(xb.w);
    uint32_t u0, u1, u2, u3;
    e2m1x8_to_bf16x2x4_sm121(qa0, u0, u1, u2, u3);
    float s0 = bf16x2_lo_f32(u0) * x0;
    s0 = fmaf(bf16x2_hi_f32(u0), x1, s0);
    s0 = fmaf(bf16x2_lo_f32(u1), x2, s0);
    s0 = fmaf(bf16x2_hi_f32(u1), x3, s0);
    s0 = fmaf(bf16x2_lo_f32(u2), x4, s0);
    s0 = fmaf(bf16x2_hi_f32(u2), x5, s0);
    s0 = fmaf(bf16x2_lo_f32(u3), x6, s0);
    s0 = fmaf(bf16x2_hi_f32(u3), x7, s0);
    e2m1x8_to_bf16x2x4_sm121(qb0, u0, u1, u2, u3);
    s0 = fmaf(bf16x2_lo_f32(u0), x8,  s0);
    s0 = fmaf(bf16x2_hi_f32(u0), x9,  s0);
    s0 = fmaf(bf16x2_lo_f32(u1), x10, s0);
    s0 = fmaf(bf16x2_hi_f32(u1), x11, s0);
    s0 = fmaf(bf16x2_lo_f32(u2), x12, s0);
    s0 = fmaf(bf16x2_hi_f32(u2), x13, s0);
    s0 = fmaf(bf16x2_lo_f32(u3), x14, s0);
    s0 = fmaf(bf16x2_hi_f32(u3), x15, s0);
    d0 = s0;

    e2m1x8_to_bf16x2x4_sm121(qa1, u0, u1, u2, u3);
    float s1 = bf16x2_lo_f32(u0) * x0;
    s1 = fmaf(bf16x2_hi_f32(u0), x1, s1);
    s1 = fmaf(bf16x2_lo_f32(u1), x2, s1);
    s1 = fmaf(bf16x2_hi_f32(u1), x3, s1);
    s1 = fmaf(bf16x2_lo_f32(u2), x4, s1);
    s1 = fmaf(bf16x2_hi_f32(u2), x5, s1);
    s1 = fmaf(bf16x2_lo_f32(u3), x6, s1);
    s1 = fmaf(bf16x2_hi_f32(u3), x7, s1);
    e2m1x8_to_bf16x2x4_sm121(qb1, u0, u1, u2, u3);
    s1 = fmaf(bf16x2_lo_f32(u0), x8,  s1);
    s1 = fmaf(bf16x2_hi_f32(u0), x9,  s1);
    s1 = fmaf(bf16x2_lo_f32(u1), x10, s1);
    s1 = fmaf(bf16x2_hi_f32(u1), x11, s1);
    s1 = fmaf(bf16x2_lo_f32(u2), x12, s1);
    s1 = fmaf(bf16x2_hi_f32(u2), x13, s1);
    s1 = fmaf(bf16x2_lo_f32(u3), x14, s1);
    s1 = fmaf(bf16x2_hi_f32(u3), x15, s1);
    d1 = s1;
}

static __device__ __forceinline__ float mtp_fp4_blk16_1row_f32(
    uint32_t qa, uint32_t qb, const uint4& xa, const uint4& xb)
{
    uint32_t u0, u1, u2, u3;
    e2m1x8_to_bf16x2x4_sm121(qa, u0, u1, u2, u3);
    float s = bf16x2_lo_f32(u0) * bf16x2_lo_f32(xa.x);
    s = fmaf(bf16x2_hi_f32(u0), bf16x2_hi_f32(xa.x), s);
    s = fmaf(bf16x2_lo_f32(u1), bf16x2_lo_f32(xa.y), s);
    s = fmaf(bf16x2_hi_f32(u1), bf16x2_hi_f32(xa.y), s);
    s = fmaf(bf16x2_lo_f32(u2), bf16x2_lo_f32(xa.z), s);
    s = fmaf(bf16x2_hi_f32(u2), bf16x2_hi_f32(xa.z), s);
    s = fmaf(bf16x2_lo_f32(u3), bf16x2_lo_f32(xa.w), s);
    s = fmaf(bf16x2_hi_f32(u3), bf16x2_hi_f32(xa.w), s);
    e2m1x8_to_bf16x2x4_sm121(qb, u0, u1, u2, u3);
    s = fmaf(bf16x2_lo_f32(u0), bf16x2_lo_f32(xb.x), s);
    s = fmaf(bf16x2_hi_f32(u0), bf16x2_hi_f32(xb.x), s);
    s = fmaf(bf16x2_lo_f32(u1), bf16x2_lo_f32(xb.y), s);
    s = fmaf(bf16x2_hi_f32(u1), bf16x2_hi_f32(xb.y), s);
    s = fmaf(bf16x2_lo_f32(u2), bf16x2_lo_f32(xb.z), s);
    s = fmaf(bf16x2_hi_f32(u2), bf16x2_hi_f32(xb.z), s);
    s = fmaf(bf16x2_lo_f32(u3), bf16x2_lo_f32(xb.w), s);
    s = fmaf(bf16x2_hi_f32(u3), bf16x2_hi_f32(xb.w), s);
    return s;
}

/* SM121 T=1 256-bit NVFP4 64K Draft lm_head (Wave 15D high-occupancy 1-row/half-warp + swizzled SMEM):
 *   - 256 threads (8 warps = 16 half-warps), 1 row per half-warp = 16 rows/CTA/iter
 *   - Low register footprint (<=48 regs -> 4 CTAs/SM = 32 warps/SM = 100% SM121 warp occupancy!),
 *     eliminating the 3-CTA/SM occupancy cap and row-tail wave skew on 65,536 rows (grid=384 = 2x192).
 *   - Stages BF16 X ONCE into bank-conflict-free swizzled SMEM s_xb[512] (8 KiB unioned with s_arg).
 *   - Exact FP32 FMA inside each 16-elem NVFP4 block (0 acceptance drift) + 2-stage W/scale prefetch.
 *   - Caller guarantees (cols & 63)==0, 32B-aligned W_packed, 4B-aligned W_scale, 16B-aligned X. */
template <bool FUSED_ARGMAX, bool USE_SMEM_X>
static __global__ void __launch_bounds__(256, 4) mtp_nvfp4_lmhead_t1_fast_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W_packed,
    const uint8_t* __restrict__ W_scale,
    float scale2,
    float* __restrict__ out_logits,
    float* __restrict__ d_part_val,
    int32_t* __restrict__ d_part_idx,
    uint32_t rows, uint32_t cols)
{
    union SmemUnion {
        uint4 s_xb[USE_SMEM_X ? 512 : 1];
        struct {
            float   val[16];
            int32_t idx[16];
        } arg;
    };
    __shared__ __align__(16) SmemUnion smem;

    const uint32_t hw         = threadIdx.x >> 4;  /* 0..15 half-warps per CTA */
    const uint32_t lane_g     = threadIdx.x & 15u; /* 0..15 lanes per half-warp */
    const uint32_t hw_mask    = ((threadIdx.x & 16u) == 0u) ? 0x0000FFFFu : 0xFFFF0000u;
    const uint32_t half_cols  = cols >> 1;
    const uint32_t n_blk16    = cols >> 4;
    const uint32_t n_blk64    = cols >> 6;
    const uint64_t l2_pol     = l2_evict_first_policy();
    const uint4*   xv         = reinterpret_cast<const uint4*>(X);

    const uint32_t r_first    = blockIdx.x * 16u + hw;
    const uint32_t row_stride = gridDim.x * 16u;

    /* Pre-ACQBULK cold 256-bit weight + packed scale prefetch for (r_first, lane_g). */
    uint4    wa{}, wb{};
    uint32_t sc_u = 0u;
    if (r_first < rows && lane_g < n_blk64) {
        m5_ld_evict_first_256b(W_packed + (uint64_t)r_first * half_cols + (lane_g << 5), l2_pol, wa, wb);
        sc_u = mtp_ld_evict_first_u32(W_scale + (uint64_t)r_first * n_blk16 + (lane_g << 2), l2_pol);
    }

    m5_pdl_wait_fenced((uint32_t)(cols == 0xFFFFFFFFu));

    if constexpr (USE_SMEM_X) {
        const uint32_t n_u4 = cols >> 3;
        for (uint32_t i = threadIdx.x; i < n_u4; i += 256u) {
            const uint32_t b64 = i >> 3;
            const uint32_t j8  = i & 7u;
            smem.s_xb[(b64 << 3) | (j8 ^ (b64 & 7u))] = m5_pdl_ld_u4(xv + i);
        }
        __syncthreads();
    }

    float   best_v = -INFINITY;
    int32_t best_i = INT32_MAX;

    for (uint32_t r = r_first; r < rows; r += row_stride) {
        const uint8_t* w_row = W_packed + (uint64_t)r * half_cols;
        const uint8_t* s_row = W_scale  + (uint64_t)r * n_blk16;
        const uint32_t r_nxt = r + row_stride;

        float acc = 0.0f;
        for (uint32_t blk = lane_g; blk < n_blk64; blk += 16u) {
            const uint4    cwa = wa, cwb = wb;
            const uint32_t csc = sc_u;

            const uint32_t blk_nxt = blk + 16u;
            if (blk_nxt < n_blk64) {
                m5_ld_evict_first_256b(w_row + (blk_nxt << 5), l2_pol, wa, wb);
                sc_u = mtp_ld_evict_first_u32(s_row + (blk_nxt << 2), l2_pol);
            } else if (r_nxt < rows) {
                m5_ld_evict_first_256b(W_packed + (uint64_t)r_nxt * half_cols + (lane_g << 5), l2_pol, wa, wb);
                sc_u = mtp_ld_evict_first_u32(W_scale + (uint64_t)r_nxt * n_blk16 + (lane_g << 2), l2_pol);
            }

            if constexpr (USE_SMEM_X) {
                const uint32_t base = blk << 3;
                const uint32_t sw   = blk & 7u;
                const float2 sc_lo = fp8x2_to_f32x2((uint16_t)(csc & 0xFFFFu));
                acc = fmaf(mtp_fp4_blk16_1row_f32(cwa.x, cwa.y, smem.s_xb[base | (0u ^ sw)], smem.s_xb[base | (1u ^ sw)]), sc_lo.x, acc);
                acc = fmaf(mtp_fp4_blk16_1row_f32(cwa.z, cwa.w, smem.s_xb[base | (2u ^ sw)], smem.s_xb[base | (3u ^ sw)]), sc_lo.y, acc);
                const float2 sc_hi = fp8x2_to_f32x2((uint16_t)(csc >> 16));
                acc = fmaf(mtp_fp4_blk16_1row_f32(cwb.x, cwb.y, smem.s_xb[base | (4u ^ sw)], smem.s_xb[base | (5u ^ sw)]), sc_hi.x, acc);
                acc = fmaf(mtp_fp4_blk16_1row_f32(cwb.z, cwb.w, smem.s_xb[base | (6u ^ sw)], smem.s_xb[base | (7u ^ sw)]), sc_hi.y, acc);
            } else {
                const uint4* xb = xv + (blk << 3);
                const float2 sc_lo = fp8x2_to_f32x2((uint16_t)(csc & 0xFFFFu));
                acc = fmaf(mtp_fp4_blk16_1row_f32(cwa.x, cwa.y, m5_pdl_ld_u4(xb + 0), m5_pdl_ld_u4(xb + 1)), sc_lo.x, acc);
                acc = fmaf(mtp_fp4_blk16_1row_f32(cwa.z, cwa.w, m5_pdl_ld_u4(xb + 2), m5_pdl_ld_u4(xb + 3)), sc_lo.y, acc);
                const float2 sc_hi = fp8x2_to_f32x2((uint16_t)(csc >> 16));
                acc = fmaf(mtp_fp4_blk16_1row_f32(cwb.x, cwb.y, m5_pdl_ld_u4(xb + 4), m5_pdl_ld_u4(xb + 5)), sc_hi.x, acc);
                acc = fmaf(mtp_fp4_blk16_1row_f32(cwb.z, cwb.w, m5_pdl_ld_u4(xb + 6), m5_pdl_ld_u4(xb + 7)), sc_hi.y, acc);
            }
        }

        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            acc += __shfl_xor_sync(hw_mask, acc, off);
        }
        if (lane_g == 0u) {
            const float v = acc * scale2;
            if constexpr (FUSED_ARGMAX) {
                if (v > best_v || (v == best_v && (int32_t)r < best_i)) {
                    best_v = v;
                    best_i = (int32_t)r;
                }
            } else {
                out_logits[r] = v;
            }
        }
    }

    m5_pdl_launch_dependents();

    if constexpr (FUSED_ARGMAX) {
        if constexpr (USE_SMEM_X) {
            __syncthreads();
        }
        if (lane_g == 0u) {
            smem.arg.val[hw] = best_v;
            smem.arg.idx[hw] = best_i;
        }
        __syncthreads();
        if (threadIdx.x < 32u) {
            float   v = (threadIdx.x < 16u) ? smem.arg.val[threadIdx.x] : -INFINITY;
            int32_t i = (threadIdx.x < 16u) ? smem.arg.idx[threadIdx.x] : INT32_MAX;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                const float   ov = __shfl_xor_sync(0xFFFFFFFFu, v, off);
                const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, i, off);
                if (ov > v || (ov == v && oi < i)) { v = ov; i = oi; }
            }
            if (threadIdx.x == 0u) {
                d_part_val[blockIdx.x] = v;
                d_part_idx[blockIdx.x] = i;
            }
        }
    }
}

/* Wave 15D: SM121 Batched B=2..8 256-bit NVFP4 64K Draft lm_head via Swizzled BF16 SMEM + Exact FP32 FMA:
 *   - 256 threads (16 half-warps = 16 rows/CTA/iter), wave-exact grid (144 CTAs for B<=4, 192 CTAs for B<=8).
 *   - Stages ALL B*cols BF16 activations ONCE into bank-conflict-free swizzled SMEM s_xb[B_MAX][384]
 *     (24 KiB for B_MAX=4 -> 3 CTAs/SM; 48 KiB exact for B_MAX=8 -> 2 CTAs/SM, unioned with s_arg)
 *     -> ONE __syncthreads() for all 65,536 rows!
 *   - Unpacks each 16-elem NVFP4 block ONCE into 8 BF16x2 regs and reuses across all B tokens via
 *     exact FP32 FMA + outer block-scale accumulation (zero HMMA repack/shfl/ldmatrix, 0 acceptance drift!).
 *   - Caller guarantees B in [2..B_MAX], cols<=3072, (cols & 63)==0, 32B-aligned W_packed, 4B-aligned W_scale, 16B-aligned X. */
template <uint32_t B_MAX, bool FUSED_ARGMAX>
static __global__ void __launch_bounds__(256, (B_MAX <= 4u ? 3 : 2)) mtp_nvfp4_lmhead_bf16_batch_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W_packed,
    const uint8_t* __restrict__ W_scale,
    float scale2,
    float* __restrict__ out_logits,
    float* __restrict__ d_part_val,
    int32_t* __restrict__ d_part_idx,
    uint32_t B, uint32_t rows, uint32_t cols)
{
    constexpr uint32_t X_U4 = 384u; /* 24 KiB for B_MAX=4, 48 KiB exact for B_MAX=8 (full K<=3072) */
    union SmemUnion {
        uint4 s_xb[B_MAX][X_U4];
        struct {
            float   val[16][B_MAX];
            int32_t idx[16][B_MAX];
        } arg;
    };
    __shared__ __align__(16) SmemUnion smem;

    const uint32_t tid        = threadIdx.x;
    const uint32_t warp_id    = tid >> 5;
    const uint32_t lane       = tid & 31u;
    const uint32_t hw         = tid >> 4;   /* 0..15 half-warps per CTA */
    const uint32_t lane_g     = tid & 15u;  /* 0..15 lanes per half-warp */
    const uint32_t hw_mask    = ((tid & 16u) == 0u) ? 0x0000FFFFu : 0xFFFF0000u;
    const uint32_t half_cols  = cols >> 1;
    const uint32_t n_blk16    = cols >> 4;
    const uint32_t n_blk64    = cols >> 6;
    const uint32_t vec_cols   = cols >> 3;
    const uint64_t l2_pol     = l2_evict_first_policy();
    const uint4*   xv         = reinterpret_cast<const uint4*>(X);

    const uint32_t r_first    = blockIdx.x * 16u + hw;
    const uint32_t row_stride = gridDim.x * 16u;

    /* Pre-ACQBULK cold 256-bit weight + 32-bit scale prefetch for (r_first, lane_g). */
    uint4    wa{}, wb{};
    uint32_t sc_u = 0u;
    if (r_first < rows && lane_g < n_blk64) {
        m5_ld_evict_first_256b(W_packed + (uint64_t)r_first * half_cols + (lane_g << 5), l2_pol, wa, wb);
        sc_u = mtp_ld_evict_first_u32(W_scale + (uint64_t)r_first * n_blk16 + (lane_g << 2), l2_pol);
    }

    m5_pdl_wait_fenced((uint32_t)(cols == 0xFFFFFFFFu));

    /* Stage ALL B*cols BF16 into swizzled bank-conflict-free SMEM ONCE (1 __syncthreads() for all 65K rows!). */
    const uint32_t total_u4 = B * vec_cols;
    for (uint32_t idx = tid; idx < total_u4; idx += 256u) {
        const uint32_t b   = idx / vec_cols;
        const uint32_t c   = idx - b * vec_cols;
        const uint32_t b64 = c >> 3;
        const uint32_t j8  = c & 7u;
        smem.s_xb[b][(b64 << 3) | (j8 ^ (b64 & 7u))] = m5_pdl_ld_u4(xv + (uint64_t)b * vec_cols + c);
    }
    __syncthreads();

    float   best_v[B_MAX];
    int32_t best_i[B_MAX];
    if constexpr (FUSED_ARGMAX) {
        #pragma unroll
        for (uint32_t b = 0u; b < B_MAX; ++b) {
            best_v[b] = -INFINITY;
            best_i[b] = INT32_MAX;
        }
    }

    auto proc_sub16 = [&](uint32_t qa, uint32_t qb, float sc, uint32_t base, uint32_t sw, uint32_t ja, uint32_t jb,
                          float (&acc)[B_MAX]) {
        uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
        e2m1x8_to_bf16x2x4_sm121(qa, w0, w1, w2, w3);
        e2m1x8_to_bf16x2x4_sm121(qb, w4, w5, w6, w7);
        const uint32_t ia = base | (ja ^ sw);
        const uint32_t ib = base | (jb ^ sw);
        #pragma unroll
        for (uint32_t b = 0u; b < B_MAX; ++b) {
            if (b < B) {
                const float d = mtp_bf16_dot16_f32_unpacked(w0, w1, w2, w3, w4, w5, w6, w7,
                                                            smem.s_xb[b][ia], smem.s_xb[b][ib]);
                acc[b] = fmaf(d, sc, acc[b]);
            }
        }
    };

    for (uint32_t r = r_first; r < rows; r += row_stride) {
        const uint8_t* w_row = W_packed + (uint64_t)r * half_cols;
        const uint8_t* s_row = W_scale  + (uint64_t)r * n_blk16;
        const uint32_t r_nxt = r + row_stride;

        float acc[B_MAX];
        #pragma unroll
        for (uint32_t b = 0u; b < B_MAX; ++b) acc[b] = 0.0f;

        for (uint32_t blk = lane_g; blk < n_blk64; blk += 16u) {
            const uint4    cwa = wa, cwb = wb;
            const uint32_t csc = sc_u;

            const uint32_t blk_nxt = blk + 16u;
            if (blk_nxt < n_blk64) {
                m5_ld_evict_first_256b(w_row + (blk_nxt << 5), l2_pol, wa, wb);
                sc_u = mtp_ld_evict_first_u32(s_row + (blk_nxt << 2), l2_pol);
            } else if (r_nxt < rows) {
                m5_ld_evict_first_256b(W_packed + (uint64_t)r_nxt * half_cols + (lane_g << 5), l2_pol, wa, wb);
                sc_u = mtp_ld_evict_first_u32(W_scale + (uint64_t)r_nxt * n_blk16 + (lane_g << 2), l2_pol);
            }

            const float2 sc_lo = fp8x2_to_f32x2((uint16_t)(csc & 0xFFFFu));
            const float2 sc_hi = fp8x2_to_f32x2((uint16_t)(csc >> 16));
            const uint32_t base = blk << 3;
            const uint32_t sw   = blk & 7u;
            proc_sub16(cwa.x, cwa.y, sc_lo.x, base, sw, 0u, 1u, acc);
            proc_sub16(cwa.z, cwa.w, sc_lo.y, base, sw, 2u, 3u, acc);
            proc_sub16(cwb.x, cwb.y, sc_hi.x, base, sw, 4u, 5u, acc);
            proc_sub16(cwb.z, cwb.w, sc_hi.y, base, sw, 6u, 7u, acc);
        }

        #pragma unroll
        for (uint32_t b = 0u; b < B_MAX; ++b) {
            if (b < B) {
                float v = acc[b];
                #pragma unroll
                for (int off = 8; off > 0; off >>= 1) {
                    v += __shfl_xor_sync(hw_mask, v, off);
                }
                if (lane_g == 0u) {
                    v *= scale2;
                    if constexpr (FUSED_ARGMAX) {
                        if (v > best_v[b] || (v == best_v[b] && (int32_t)r < best_i[b])) {
                            best_v[b] = v;
                            best_i[b] = (int32_t)r;
                        }
                    } else {
                        out_logits[(uint64_t)b * rows + r] = v;
                    }
                }
            }
        }
    }

    m5_pdl_launch_dependents();

    if constexpr (FUSED_ARGMAX) {
        __syncthreads(); /* ensure all threads finished reading smem.s_xb before writing smem.arg */
        if (lane_g == 0u) {
            #pragma unroll
            for (uint32_t b = 0u; b < B_MAX; ++b) {
                smem.arg.val[hw][b] = best_v[b];
                smem.arg.idx[hw][b] = best_i[b];
            }
        }
        __syncthreads();
        if (warp_id < B) {
            float   v = (lane < 16u) ? smem.arg.val[lane][warp_id] : -INFINITY;
            int32_t i = (lane < 16u) ? smem.arg.idx[lane][warp_id] : INT32_MAX;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                const float   ov = __shfl_xor_sync(0xFFFFFFFFu, v, off);
                const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, i, off);
                if (ov > v || (ov == v && oi < i)) { v = ov; i = oi; }
            }
            if (lane == 0u) {
                d_part_val[(uint64_t)warp_id * gridDim.x + blockIdx.x] = v;
                d_part_idx[(uint64_t)warp_id * gridDim.x + blockIdx.x] = i;
            }
        }
    }
}

/* Wave 15D: SM121 Batched B=5..8 256-bit NVFP4 64K Draft lm_head via ONE-SHOT FULL-X SMEM HMMA K256:
 *   - Stages ALL B*cols BF16 activations ONCE into swizzled static SMEM s_x[12][8][32] (48 KiB EXACT,
 *     unioned with s_arg -> 2 CTAs/SM = 96 KiB <= 100 KiB SM121 SMEM, ZERO dynamic SMEM!).
 *   - ONE SINGLE __syncthreads() for ALL 65,536 rows (eliminates 48x cp.async + 48x __syncthreads()!).
 *   - Full 2-stage 256-bit W + 128-bit S software pipelining across BOTH ki AND bm0 row-tiles, with
 *     pre-ACQBULK cold prefetch overlapped with final_ln tail.
 *   - Caller guarantees B in [2..8], cols<=3072, (cols & 255)==0, 32B-aligned W_packed, 16B-aligned W_scale, 16B-aligned X. */
template <bool FUSED_ARGMAX>
static __global__ void __launch_bounds__(256, 2) mtp_nvfp4_lmhead_hmma_batch_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W_packed,
    const uint8_t* __restrict__ W_scale,
    float scale2,
    float* __restrict__ out_logits,
    float* __restrict__ d_part_val,
    int32_t* __restrict__ d_part_idx,
    uint32_t B, uint32_t rows, uint32_t cols)
{
    union SmemUnion {
        uint4 s_x[12][8][32]; /* 49,152 B exact (cols <= 3072 = 12 * 256) */
        struct {
            float   val[8][8];
            int32_t idx[8][8];
        } arg;
    };
    __shared__ __align__(16) SmemUnion smem;

    const uint32_t tid       = threadIdx.x;
    const uint32_t warp_id   = tid >> 5;
    const uint32_t lane      = tid & 31u;
    const uint32_t g         = lane >> 2;  /* 0..7 */
    const uint32_t t         = lane & 3u;  /* 0..3 */
    const uint32_t half_cols = cols >> 1;
    const uint32_t n_blk16   = cols >> 4;
    const uint32_t n_k256    = cols >> 8;
    const uint32_t vec_cols  = cols >> 3;
    const uint64_t l2_pol    = l2_evict_first_policy();
    const uint4*   xv        = reinterpret_cast<const uint4*>(X);

    const uint32_t bm_first  = blockIdx.x * 128u;
    const uint32_t bm_stride = gridDim.x * 128u;
    const uint32_t x_tok     = tid >> 5;   /* 0..7 */
    const uint32_t x_u4      = tid & 31u;  /* 0..31 -> 256 BF16 elems */
    const bool     vx        = (x_tok < B);

    const uint32_t ldm_tok_x2   = lane & 7u;
    const uint32_t ldm_c32_half = (lane >> 3) & 1u;

    /* Pre-ACQBULK cold 256-bit W + 128-bit S prefetch for (bm_first, ki=0). */
    uint4 w0a{}, w0b{}, w1a{}, w1b{};
    uint4 s0_cur{}, s1_cur{};
    if (bm_first < rows && n_k256 > 0u) {
        const uint32_t gr0 = bm_first + warp_id * 16u + g;
        const uint32_t gr1 = gr0 + 8u;
        if (gr0 < rows) {
            m5_ld_evict_first_256b(W_packed + (uint64_t)gr0 * half_cols + (t << 5), l2_pol, w0a, w0b);
            s0_cur = m5_ld_evict_first_128b(reinterpret_cast<const uint4*>(W_scale + (uint64_t)gr0 * n_blk16), l2_pol);
        }
        if (gr1 < rows) {
            m5_ld_evict_first_256b(W_packed + (uint64_t)gr1 * half_cols + (t << 5), l2_pol, w1a, w1b);
            s1_cur = m5_ld_evict_first_128b(reinterpret_cast<const uint4*>(W_scale + (uint64_t)gr1 * n_blk16), l2_pol);
        }
    }

    m5_pdl_wait_fenced((uint32_t)(cols == 0xFFFFFFFFu));

    /* Stage ALL B*cols BF16 activations ONCE into swizzled SMEM (1 __syncthreads() for all 65K rows!). */
    const uint32_t swiz_u4 = mtp_swiz_x256(x_tok, x_u4);
    for (uint32_t ki = 0u; ki < n_k256; ++ki) {
        smem.s_x[ki][x_tok][swiz_u4] = vx
            ? m5_pdl_ld_u4(xv + (uint64_t)x_tok * vec_cols + (ki << 5) + x_u4)
            : make_uint4(0u, 0u, 0u, 0u);
    }
    __syncthreads();

    float   best_va = -INFINITY, best_vb = -INFINITY;
    int32_t best_ia = INT32_MAX, best_ib = INT32_MAX;

    for (uint32_t bm0 = bm_first; bm0 < rows; bm0 += bm_stride) {
        const uint32_t gr0    = bm0 + warp_id * 16u + g;
        const uint32_t gr1    = gr0 + 8u;
        const bool     v0     = (gr0 < rows);
        const bool     v1     = (gr1 < rows);
        const uint32_t bm_nxt = bm0 + bm_stride;

        const uint8_t* w0_base   = v0 ? (W_packed + (uint64_t)gr0 * half_cols + (t << 5)) : W_packed;
        const uint8_t* w1_base   = v1 ? (W_packed + (uint64_t)gr1 * half_cols + (t << 5)) : W_packed;
        const uint4*   s0_row128 = reinterpret_cast<const uint4*>(v0 ? (W_scale + (uint64_t)gr0 * n_blk16) : W_scale);
        const uint4*   s1_row128 = reinterpret_cast<const uint4*>(v1 ? (W_scale + (uint64_t)gr1 * n_blk16) : W_scale);

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

        auto run_mma_kslice = [&](uint32_t ki, uint32_t ks, uint32_t q0_16, uint32_t q1_16,
                                  uint32_t sc0, uint32_t sc1) {
            uint32_t a0, a1, a2, a3, b0, b1;
            mtp_e2m1x4_scaled_to_bf16x2x2(q0_16, sc0, a0, a2);
            mtp_e2m1x4_scaled_to_bf16x2x2(q1_16, sc1, a1, a3);
            const uint32_t c32_x = ks * 2u + ldm_c32_half;
            mtp_ldmatrix_x2(b0, b1, &smem.s_x[ki][ldm_tok_x2][mtp_swiz_x256(ldm_tok_x2, c32_x)]);
            mma_m16n8k16_bf16_f32(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        };

        for (uint32_t ki = 0u; ki < n_k256; ++ki) {
            const uint4 s0_tile = s0_cur;
            const uint4 s1_tile = s1_cur;

            /* First half (w0a/w1a): k-slices (0,1), (4,5), (8,9), (12,13) */
            {
                uint32_t p0[4], p1[4];
                mtp_repack_nvfp4_u4_to_4p(w0a, t, p0[0], p0[1], p0[2], p0[3]);
                mtp_repack_nvfp4_u4_to_4p(w1a, t, p1[0], p1[1], p1[2], p1[3]);
                uint32_t sc0_e, sc0_o, sc1_e, sc1_o;
                e4m3x2_to_bf16x2_pair_sm121((uint16_t)(s0_tile.x & 0xFFFFu), sc0_e, sc0_o);
                e4m3x2_to_bf16x2_pair_sm121((uint16_t)(s1_tile.x & 0xFFFFu), sc1_e, sc1_o);
                run_mma_kslice(ki, 0u,  p0[0],       p1[0],       sc0_e, sc1_e);
                run_mma_kslice(ki, 1u,  p0[0] >> 16, p1[0] >> 16, sc0_o, sc1_o);
                e4m3x2_to_bf16x2_pair_sm121((uint16_t)(s0_tile.y & 0xFFFFu), sc0_e, sc0_o);
                e4m3x2_to_bf16x2_pair_sm121((uint16_t)(s1_tile.y & 0xFFFFu), sc1_e, sc1_o);
                run_mma_kslice(ki, 4u,  p0[1],       p1[1],       sc0_e, sc1_e);
                run_mma_kslice(ki, 5u,  p0[1] >> 16, p1[1] >> 16, sc0_o, sc1_o);
                e4m3x2_to_bf16x2_pair_sm121((uint16_t)(s0_tile.z & 0xFFFFu), sc0_e, sc0_o);
                e4m3x2_to_bf16x2_pair_sm121((uint16_t)(s1_tile.z & 0xFFFFu), sc1_e, sc1_o);
                run_mma_kslice(ki, 8u,  p0[2],       p1[2],       sc0_e, sc1_e);
                run_mma_kslice(ki, 9u,  p0[2] >> 16, p1[2] >> 16, sc0_o, sc1_o);
                e4m3x2_to_bf16x2_pair_sm121((uint16_t)(s0_tile.w & 0xFFFFu), sc0_e, sc0_o);
                e4m3x2_to_bf16x2_pair_sm121((uint16_t)(s1_tile.w & 0xFFFFu), sc1_e, sc1_o);
                run_mma_kslice(ki, 12u, p0[3],       p1[3],       sc0_e, sc1_e);
                run_mma_kslice(ki, 13u, p0[3] >> 16, p1[3] >> 16, sc0_o, sc1_o);
            }

            /* Repack second half (w0b/w1b) freeing w0a..w1b, then pipeline next K-tile OR next bm_nxt's ki=0! */
            uint32_t p0[4], p1[4];
            mtp_repack_nvfp4_u4_to_4p(w0b, t, p0[0], p0[1], p0[2], p0[3]);
            mtp_repack_nvfp4_u4_to_4p(w1b, t, p1[0], p1[1], p1[2], p1[3]);

            if (ki + 1u < n_k256) {
                const uint64_t w_off = (uint64_t)(ki + 1u) << 7;
                if (v0) {
                    m5_ld_evict_first_256b(w0_base + w_off, l2_pol, w0a, w0b);
                    s0_cur = m5_ld_evict_first_128b(s0_row128 + (ki + 1u), l2_pol);
                }
                if (v1) {
                    m5_ld_evict_first_256b(w1_base + w_off, l2_pol, w1a, w1b);
                    s1_cur = m5_ld_evict_first_128b(s1_row128 + (ki + 1u), l2_pol);
                }
            } else if (bm_nxt < rows) {
                const uint32_t nr0 = bm_nxt + warp_id * 16u + g;
                const uint32_t nr1 = nr0 + 8u;
                if (nr0 < rows) {
                    m5_ld_evict_first_256b(W_packed + (uint64_t)nr0 * half_cols + (t << 5), l2_pol, w0a, w0b);
                    s0_cur = m5_ld_evict_first_128b(reinterpret_cast<const uint4*>(W_scale + (uint64_t)nr0 * n_blk16), l2_pol);
                }
                if (nr1 < rows) {
                    m5_ld_evict_first_256b(W_packed + (uint64_t)nr1 * half_cols + (t << 5), l2_pol, w1a, w1b);
                    s1_cur = m5_ld_evict_first_128b(reinterpret_cast<const uint4*>(W_scale + (uint64_t)nr1 * n_blk16), l2_pol);
                }
            }

            /* Second half (w0b/w1b): k-slices (2,3), (6,7), (10,11), (14,15) overlapping next W DRAM loads! */
            {
                uint32_t sc0_e, sc0_o, sc1_e, sc1_o;
                e4m3x2_to_bf16x2_pair_sm121((uint16_t)(s0_tile.x >> 16), sc0_e, sc0_o);
                e4m3x2_to_bf16x2_pair_sm121((uint16_t)(s1_tile.x >> 16), sc1_e, sc1_o);
                run_mma_kslice(ki, 2u,  p0[0],       p1[0],       sc0_e, sc1_e);
                run_mma_kslice(ki, 3u,  p0[0] >> 16, p1[0] >> 16, sc0_o, sc1_o);
                e4m3x2_to_bf16x2_pair_sm121((uint16_t)(s0_tile.y >> 16), sc0_e, sc0_o);
                e4m3x2_to_bf16x2_pair_sm121((uint16_t)(s1_tile.y >> 16), sc1_e, sc1_o);
                run_mma_kslice(ki, 6u,  p0[1],       p1[1],       sc0_e, sc1_e);
                run_mma_kslice(ki, 7u,  p0[1] >> 16, p1[1] >> 16, sc0_o, sc1_o);
                e4m3x2_to_bf16x2_pair_sm121((uint16_t)(s0_tile.z >> 16), sc0_e, sc0_o);
                e4m3x2_to_bf16x2_pair_sm121((uint16_t)(s1_tile.z >> 16), sc1_e, sc1_o);
                run_mma_kslice(ki, 10u, p0[2],       p1[2],       sc0_e, sc1_e);
                run_mma_kslice(ki, 11u, p0[2] >> 16, p1[2] >> 16, sc0_o, sc1_o);
                e4m3x2_to_bf16x2_pair_sm121((uint16_t)(s0_tile.w >> 16), sc0_e, sc0_o);
                e4m3x2_to_bf16x2_pair_sm121((uint16_t)(s1_tile.w >> 16), sc1_e, sc1_o);
                run_mma_kslice(ki, 14u, p0[3],       p1[3],       sc0_e, sc1_e);
                run_mma_kslice(ki, 15u, p0[3] >> 16, p1[3] >> 16, sc0_o, sc1_o);
            }
        }

        d0 *= scale2;
        d1 *= scale2;
        d2 *= scale2;
        d3 *= scale2;

        if constexpr (!FUSED_ARGMAX) {
            const uint32_t ta = t << 1;
            const uint32_t tb = ta + 1u;
            if (v0) {
                if (ta < B) out_logits[(uint64_t)ta * rows + gr0] = d0;
                if (tb < B) out_logits[(uint64_t)tb * rows + gr0] = d1;
            }
            if (v1) {
                if (ta < B) out_logits[(uint64_t)ta * rows + gr1] = d2;
                if (tb < B) out_logits[(uint64_t)tb * rows + gr1] = d3;
            }
        } else {
            if (v0 && (d0 > best_va || (d0 == best_va && (int32_t)gr0 < best_ia))) { best_va = d0; best_ia = (int32_t)gr0; }
            if (v1 && (d2 > best_va || (d2 == best_va && (int32_t)gr1 < best_ia))) { best_va = d2; best_ia = (int32_t)gr1; }
            if (v0 && (d1 > best_vb || (d1 == best_vb && (int32_t)gr0 < best_ib))) { best_vb = d1; best_ib = (int32_t)gr0; }
            if (v1 && (d3 > best_vb || (d3 == best_vb && (int32_t)gr1 < best_ib))) { best_vb = d3; best_ib = (int32_t)gr1; }
        }
    }

    m5_pdl_launch_dependents();

    if constexpr (FUSED_ARGMAX) {
        float   va = best_va;
        int32_t ia = best_ia;
        float   vb = best_vb;
        int32_t ib = best_ib;

        #pragma unroll
        for (int off = 16; off >= 4; off >>= 1) {
            const float   ova = __shfl_xor_sync(0xFFFFFFFFu, va, off);
            const int32_t oia = __shfl_xor_sync(0xFFFFFFFFu, ia, off);
            if (ova > va || (ova == va && oia < ia)) { va = ova; ia = oia; }
            const float   ovb = __shfl_xor_sync(0xFFFFFFFFu, vb, off);
            const int32_t oib = __shfl_xor_sync(0xFFFFFFFFu, ib, off);
            if (ovb > vb || (ovb == vb && oib < ib)) { vb = ovb; ib = oib; }
        }
        __syncthreads();
        if (g == 0u) {
            smem.arg.val[warp_id][t << 1]        = va;
            smem.arg.idx[warp_id][t << 1]        = ia;
            smem.arg.val[warp_id][(t << 1) + 1u] = vb;
            smem.arg.idx[warp_id][(t << 1) + 1u] = ib;
        }
        __syncthreads();
        if (warp_id < B) {
            float   v = (lane < 8u) ? smem.arg.val[lane][warp_id] : -INFINITY;
            int32_t i = (lane < 8u) ? smem.arg.idx[lane][warp_id] : INT32_MAX;
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float   ov = __shfl_xor_sync(0xFFFFFFFFu, v, off);
                const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, i, off);
                if (ov > v || (ov == v && oi < i)) { v = ov; i = oi; }
            }
            if (lane == 0u) {
                d_part_val[(uint64_t)warp_id * gridDim.x + blockIdx.x] = v;
                d_part_idx[(uint64_t)warp_id * gridDim.x + blockIdx.x] = i;
            }
        }
    }
}

/* General NVFP4 lm_head fallback for any cols % 32 == 0, arbitrary rows >= 1, B in 1..MAX_BATCH_SPEC. */
template <bool FUSED_ARGMAX>
static __global__ void __launch_bounds__(256) mtp_nvfp4_lmhead_gen_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W_packed,
    const uint8_t* __restrict__ W_scale,
    float scale2,
    float* __restrict__ out_logits,
    float* __restrict__ d_part_val,
    int32_t* __restrict__ d_part_idx,
    uint32_t B, uint32_t rows, uint32_t cols)
{
    __shared__ float   s_val[16][M5MtpModule::MAX_BATCH_SPEC];
    __shared__ int32_t s_idx[16][M5MtpModule::MAX_BATCH_SPEC];

    const uint32_t warp_id   = threadIdx.x >> 5;
    const uint32_t lane      = threadIdx.x & 31u;
    const uint32_t hw        = threadIdx.x >> 4;
    const uint32_t lane_g    = threadIdx.x & 15u;
    const uint32_t hw_mask   = ((threadIdx.x & 16u) == 0u) ? 0x0000FFFFu : 0xFFFF0000u;
    const uint32_t half_cols = cols >> 1;
    const uint32_t n_blk16   = cols >> 4;
    const uint32_t n_blk32   = cols >> 5;
    const uint64_t l2_pol    = l2_evict_first_policy();
    const bool aligned16     = ((((uintptr_t)X | (uintptr_t)W_packed) & 15u) == 0u) &&
                               (((uintptr_t)W_scale & 1u) == 0u);

    if constexpr (FUSED_ARGMAX) {
        if (lane_g == 0u) {
            for (uint32_t k = 0u; k < B; ++k) {
                s_val[hw][k] = -INFINITY;
                s_idx[hw][k] = INT32_MAX;
            }
        }
    }

    m5_pdl_wait();

    const uint32_t row_stride = gridDim.x * 16u;
    for (uint32_t r = blockIdx.x * 16u + hw; r < rows; r += row_stride) {
        const uint8_t* w_row = W_packed + (uint64_t)r * half_cols;
        const uint8_t* s_row = W_scale  + (uint64_t)r * n_blk16;

        for (uint32_t k = 0u; k < B; ++k) {
            float acc = 0.0f;
            if (aligned16) {
                const uint4* wv = reinterpret_cast<const uint4*>(w_row);
                const uint4* xv = reinterpret_cast<const uint4*>(X + (uint64_t)k * cols);
                for (uint32_t b32 = lane_g; b32 < n_blk32; b32 += 16u) {
                    const uint4 w = m5_ld_evict_first_128b(wv + b32, l2_pol);
                    const uint16_t sc2 = mtp_ld_evict_first_u16(s_row + (b32 << 1), l2_pol);
                    const float2 sc = fp8x2_to_f32x2(sc2);
                    const uint4* xb = xv + (b32 << 2);
                    float d0 = m5_e2m1x8_bf16x8_fma(0.0f, w.x, m5_pdl_ld_u4(xb + 0));
                    d0       = m5_e2m1x8_bf16x8_fma(d0,   w.y, m5_pdl_ld_u4(xb + 1));
                    acc      = fmaf(d0, sc.x, acc);
                    float d1 = m5_e2m1x8_bf16x8_fma(0.0f, w.z, m5_pdl_ld_u4(xb + 2));
                    d1       = m5_e2m1x8_bf16x8_fma(d1,   w.w, m5_pdl_ld_u4(xb + 3));
                    acc      = fmaf(d1, sc.y, acc);
                }
            } else {
                const __nv_bfloat16* x_row = X + (uint64_t)k * cols;
                for (uint32_t hi = lane_g; hi < half_cols; hi += 16u) {
                    const float sc = m5_e4m3_to_f32(s_row[hi >> 3]);
                    const float2 w2 = m5_fp4x2_to_f32x2(w_row[hi]);
                    const uint32_t c = hi << 1;
                    const float x0 = __bfloat162float(m5_pdl_ld_bf16(x_row + c));
                    const float x1 = __bfloat162float(m5_pdl_ld_bf16(x_row + c + 1u));
                    acc = fmaf(fmaf(x0, w2.x, x1 * w2.y), sc, acc);
                }
            }
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                acc += __shfl_xor_sync(hw_mask, acc, off);
            }
            if (lane_g == 0u) {
                const float v = acc * scale2;
                if constexpr (FUSED_ARGMAX) {
                    const float   bv = s_val[hw][k];
                    const int32_t bi = s_idx[hw][k];
                    if (v > bv || (v == bv && (int32_t)r < bi)) {
                        s_val[hw][k] = v;
                        s_idx[hw][k] = (int32_t)r;
                    }
                } else {
                    out_logits[(uint64_t)k * rows + r] = v;
                }
            }
        }
    }

    m5_pdl_launch_dependents();

    if constexpr (FUSED_ARGMAX) {
        __syncthreads();
        if (warp_id < B) {
            float   v = (lane < 16u) ? s_val[lane][warp_id] : -INFINITY;
            int32_t i = (lane < 16u) ? s_idx[lane][warp_id] : INT32_MAX;
            #pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                const float   ov = __shfl_xor_sync(0xFFFFFFFFu, v, off);
                const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, i, off);
                if (ov > v || (ov == v && oi < i)) { v = ov; i = oi; }
            }
            if (lane == 0u) {
                d_part_val[(uint64_t)warp_id * gridDim.x + blockIdx.x] = v;
                d_part_idx[(uint64_t)warp_id * gridDim.x + blockIdx.x] = i;
            }
        }
    }
}

/* 1-CTA-per-slot final argmax reduction over [B, num_parts] CTA partials -> d_out_tokens[B]. */
static __global__ void __launch_bounds__(256) mtp_nvfp4_argmax_final_kernel(
    const float* __restrict__ d_part_val,
    const int32_t* __restrict__ d_part_idx,
    uint32_t num_parts,
    int32_t* __restrict__ d_out_tokens)
{
    __shared__ float   s_val[8];
    __shared__ int32_t s_idx[8];

    const uint32_t b       = blockIdx.x;
    const uint32_t tid     = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane    = tid & 31u;

    const float*   pv = d_part_val + (uint64_t)b * num_parts;
    const int32_t* pi = d_part_idx + (uint64_t)b * num_parts;

    m5_pdl_wait();

    float   best_v = -INFINITY;
    int32_t best_i = INT32_MAX;
    for (uint32_t p = tid; p < num_parts; p += 256u) {
        const float   v = m5_pdl_ld_f32(pv + p);
        const int32_t i = m5_pdl_ld_i32(pi + p);
        if (v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float   ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    if (lane == 0u) {
        s_val[warp_id] = best_v;
        s_idx[warp_id] = best_i;
    }
    __syncthreads();

    m5_pdl_launch_dependents();

    if (warp_id == 0u) {
        float   v = (lane < 8u) ? s_val[lane] : -INFINITY;
        int32_t i = (lane < 8u) ? s_idx[lane] : INT32_MAX;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float   ov = __shfl_xor_sync(0xFFFFFFFFu, v, off);
            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, i, off);
            if (ov > v || (ov == v && oi < i)) { v = ov; i = oi; }
        }
        if (lane == 0u) {
            d_out_tokens[b] = (i == INT32_MAX) ? 0 : i;
        }
    }
}

/* ============================================================================
 * Wave 17 Track 17A: Split 196K / 65K Zero-Spill Fused Online-Argmax Q2 Draft
 * Kernels (T=1 & Batched B=2..8) reusing eng->q2_lm_head directly (0 extra VRAM!).
 *
 * Reads the exact warp-coalesced 16-row tile layout (codes + meta) built by
 * src/core/lm_head_q2.cuh with ZERO approx_logits DRAM writes and ZERO separate
 * activation-prep kernel launch. All kernels are static __global__ inside
 * m5_mtp.cu (0 CALL.REL, STACK:0 LOCAL:0, CUDA-Graph & PDL safe).
 * ============================================================================ */

static __device__ __forceinline__ uint16_t mtp_pdl_ld_u16(const void* ptr) {
    unsigned short v;
    asm volatile("ld.global.u16 %0, [%1];" : "=h"(v) : "l"(ptr));
    return (uint16_t)v;
}

static __device__ __forceinline__ float mtp_pdl_ld_bf16_f32(const __nv_bfloat16* ptr) {
    const uint16_t bits = mtp_pdl_ld_u16(ptr);
    return __uint_as_float((uint32_t)bits << 16);
}

static __device__ __forceinline__ void mtp_q2_unpack_meta_h2(
    uint32_t meta_u32, uint32_t& scale_h2, uint32_t& min_h2)
{
    asm("prmt.b32 %0, %2, %2, 0x1010;\n\t"
        "prmt.b32 %1, %2, %2, 0x3232;"
        : "=r"(scale_h2), "=r"(min_h2) : "r"(meta_u32));
}

template <int SHIFT_PAIR>
static __device__ __forceinline__ uint32_t mtp_q2_extract_q_h2(uint32_t c) {
    constexpr uint32_t mask  = 0x00030003u << (SHIFT_PAIR * 2);
    constexpr uint32_t magic = 0x64006400u; /* half2(1024.0h, 1024.0h) */
    uint32_t raw;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(raw) : "r"(c), "n"(mask), "n"(magic));
    uint32_t q_h2;
    if constexpr (SHIFT_PAIR == 0) {
        constexpr uint32_t neg_1024 = 0xE400E400u;
        asm("add.rn.f16x2 %0, %1, %2;" : "=r"(q_h2) : "r"(raw), "r"(neg_1024));
    } else if constexpr (SHIFT_PAIR == 1) {
        constexpr uint32_t inv_s = 0x34003400u;
        constexpr uint32_t neg_b = 0xDC00DC00u;
        asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(q_h2) : "r"(raw), "r"(inv_s), "r"(neg_b));
    } else if constexpr (SHIFT_PAIR == 2) {
        constexpr uint32_t inv_s = 0x2C002C00u;
        constexpr uint32_t neg_b = 0xD400D400u;
        asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(q_h2) : "r"(raw), "r"(inv_s), "r"(neg_b));
    } else {
        constexpr uint32_t inv_s = 0x24002400u;
        constexpr uint32_t neg_b = 0xCC00CC00u;
        asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(q_h2) : "r"(raw), "r"(inv_s), "r"(neg_b));
    }
    return q_h2;
}

template <int SHIFT_PAIR>
static __device__ __forceinline__ uint32_t mtp_q2_extract_w_h2(
    uint32_t c, uint32_t scale_h2, uint32_t min_h2)
{
    const uint32_t q_h2 = mtp_q2_extract_q_h2<SHIFT_PAIR>(c);
    uint32_t w_h2;
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(w_h2) : "r"(q_h2), "r"(scale_h2), "r"(min_h2));
    return w_h2;
}

static __device__ __forceinline__ uint32_t mtp_q2_hfma2_u32(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t d;
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

static __device__ __forceinline__ float mtp_q2_half2_sum_f32(uint32_t h2_u32) {
    const __half2 h = *reinterpret_cast<const __half2*>(&h2_u32);
    const float2 f = __half22float2(h);
    return f.x + f.y;
}

static __device__ __forceinline__ float2 mtp_q2_f16x2_to_f32x2(uint32_t u) {
    const __half2 h = *reinterpret_cast<const __half2*>(&u);
    return __half22float2(h);
}

static __device__ __forceinline__ uint2 mtp_q2_bf16x4_scaled_to_fp16x4(uint2 bf4, float inv_sc) {
    const __half2 h01 = __halves2half2(
        __float2half_rn(bf16x2_lo_f32(bf4.x) * inv_sc),
        __float2half_rn(bf16x2_hi_f32(bf4.x) * inv_sc));
    const __half2 h23 = __halves2half2(
        __float2half_rn(bf16x2_lo_f32(bf4.y) * inv_sc),
        __float2half_rn(bf16x2_hi_f32(bf4.y) * inv_sc));
    uint2 out;
    out.x = *reinterpret_cast<const uint32_t*>(&h01);
    out.y = *reinterpret_cast<const uint32_t*>(&h23);
    return out;
}

static __device__ __forceinline__ bool mtp_q2_better(float va, int32_t ia, float vb, int32_t ib) {
    return (va > vb) || (va == vb && ia < ib);
}

static __device__ __forceinline__ void mtp_q2_top2_insert(
    float& v1, int32_t& i1, float& v2, int32_t& i2, float v, int32_t i)
{
    if (i == INT32_MAX || isnan(v)) return;
    if (mtp_q2_better(v, i, v1, i1)) {
        v2 = v1; i2 = i1;
        v1 = v;  i1 = i;
    } else if (i != i1 && mtp_q2_better(v, i, v2, i2)) {
        v2 = v;  i2 = i;
    }
}

/* T == 1 Fused Online-Argmax Q2 Draft Kernel (zero approx_logits DRAM writes, fused SMEM prep):
 * - 128 threads (4 warps/CTA); dynamic SMEM holds rescaled FP16 x[H] + x_blk_sum[H/32].
 * - Streams warp-coalesced 1024B codes (LDG.256) + 512B meta (LDG.128) with 0 __syncthreads() in loop.
 * - Supports any V_draft <= V and any H multiple of 128 (both K_TILE=256 and K_TAIL=128). */
template <bool TOP2_OUT>
static __global__ void __launch_bounds__(128) mtp_q2_draft_argmax_t1_kernel(
    const uint32_t* __restrict__ codes,
    const __half2* __restrict__ meta,
    const __nv_bfloat16* __restrict__ X,
    float* __restrict__ d_part_val,
    int32_t* __restrict__ d_part_idx,
    uint32_t V_draft,
    uint32_t H)
{
    extern __shared__ uint8_t dyn_smem[];
    __half* s_x_h   = reinterpret_cast<__half*>(dyn_smem);
    uint4*  s_x_u4  = reinterpret_cast<uint4*>(dyn_smem);
    float*  s_x_sum = reinterpret_cast<float*>(dyn_smem + (H * sizeof(__half)));

    __shared__ float   s_red_f[8];
    __shared__ int32_t s_red_i[8];

    const uint32_t tid      = threadIdx.x;
    const uint32_t warp     = tid >> 5;
    const uint32_t lane     = tid & 31u;
    const uint32_t g        = lane >> 2; /* 0..7 */
    const uint32_t t        = lane & 3u; /* 0..3 */
    const uint32_t n_blocks = H >> 5;
    const uint32_t num_rt   = (V_draft + 15u) >> 4;

    m5_pdl_wait();

    /* Fused Pass 1: find max(|X|) across H using PDL-coherent loads. */
    float local_max = 0.0f;
    if (((uintptr_t)X & 15u) == 0u) {
        const uint4* xv = reinterpret_cast<const uint4*>(X);
        const uint32_t n_u4 = H >> 3;
        for (uint32_t i = tid; i < n_u4; i += 128u) {
            const uint4 v = m5_pdl_ld_u4(xv + i);
            float m = fmaxf(fabsf(bf16x2_lo_f32(v.x)), fabsf(bf16x2_hi_f32(v.x)));
            m = fmaxf(m, fmaxf(fabsf(bf16x2_lo_f32(v.y)), fabsf(bf16x2_hi_f32(v.y))));
            m = fmaxf(m, fmaxf(fabsf(bf16x2_lo_f32(v.z)), fabsf(bf16x2_hi_f32(v.z))));
            m = fmaxf(m, fmaxf(fabsf(bf16x2_lo_f32(v.w)), fabsf(bf16x2_hi_f32(v.w))));
            local_max = fmaxf(local_max, m);
        }
    } else {
        for (uint32_t k = tid; k < H; k += 128u) {
            local_max = fmaxf(local_max, fabsf(mtp_pdl_ld_bf16_f32(X + k)));
        }
    }
    local_max = warp_max(local_max);
    if (lane == 0u) s_red_f[warp] = local_max;
    __syncthreads();

    const float tok_max = fmaxf(fmaxf(s_red_f[0], s_red_f[1]), fmaxf(s_red_f[2], s_red_f[3]));
    const float x_scale = (tok_max > 0.0f) ? (tok_max * (1.0f / 16.0f)) : 1.0f;
    const float inv_sc  = (tok_max > 0.0f) ? (16.0f * fast_rcp_f32(tok_max)) : 0.0f;

    /* Fused Pass 2: stage rescaled FP16 x[H] + block-32 sums into SMEM once. */
    for (uint32_t b = warp; b < n_blocks; b += 4u) {
        const uint32_t k  = (b << 5) + lane;
        const __half   xh = __float2half_rn(mtp_pdl_ld_bf16_f32(X + k) * inv_sc);
        s_x_h[k] = xh;
        const float s = warp_sum(__half2float(xh));
        if (lane == 0u) s_x_sum[b] = s;
    }
    __syncthreads();

    const uint64_t l2_pol   = l2_evict_first_policy();
    const uint32_t rt_step  = gridDim.x * 4u;
    const uint32_t* meta_u32 = reinterpret_cast<const uint32_t*>(meta);

    float   best_v1 = -FLT_MAX;
    int32_t best_i1 = INT32_MAX;
    float   best_v2 = -FLT_MAX;
    int32_t best_i2 = INT32_MAX;

    auto dot_u32_pair_h2 = [](uint32_t c0, uint32_t c1, const uint4& x0, const uint4& x1,
                              uint32_t& a0_lo, uint32_t& a0_hi, uint32_t& a1_lo, uint32_t& a1_hi) {
        a0_lo = mtp_q2_hfma2_u32(mtp_q2_extract_q_h2<0>(c0), x0.x, a0_lo);
        a0_hi = mtp_q2_hfma2_u32(mtp_q2_extract_q_h2<1>(c0), x0.y, a0_hi);
        a1_lo = mtp_q2_hfma2_u32(mtp_q2_extract_q_h2<0>(c1), x0.x, a1_lo);
        a1_hi = mtp_q2_hfma2_u32(mtp_q2_extract_q_h2<1>(c1), x0.y, a1_hi);

        a0_lo = mtp_q2_hfma2_u32(mtp_q2_extract_q_h2<2>(c0), x0.z, a0_lo);
        a0_hi = mtp_q2_hfma2_u32(mtp_q2_extract_q_h2<3>(c0), x0.w, a0_hi);
        a1_lo = mtp_q2_hfma2_u32(mtp_q2_extract_q_h2<2>(c1), x0.z, a1_lo);
        a1_hi = mtp_q2_hfma2_u32(mtp_q2_extract_q_h2<3>(c1), x0.w, a1_hi);

        const uint32_t c0h = c0 >> 8;
        const uint32_t c1h = c1 >> 8;
        a0_lo = mtp_q2_hfma2_u32(mtp_q2_extract_q_h2<0>(c0h), x1.x, a0_lo);
        a0_hi = mtp_q2_hfma2_u32(mtp_q2_extract_q_h2<1>(c0h), x1.y, a0_hi);
        a1_lo = mtp_q2_hfma2_u32(mtp_q2_extract_q_h2<0>(c1h), x1.x, a1_lo);
        a1_hi = mtp_q2_hfma2_u32(mtp_q2_extract_q_h2<1>(c1h), x1.y, a1_hi);

        a0_lo = mtp_q2_hfma2_u32(mtp_q2_extract_q_h2<2>(c0h), x1.z, a0_lo);
        a0_hi = mtp_q2_hfma2_u32(mtp_q2_extract_q_h2<3>(c0h), x1.w, a0_hi);
        a1_lo = mtp_q2_hfma2_u32(mtp_q2_extract_q_h2<2>(c1h), x1.z, a1_lo);
        a1_hi = mtp_q2_hfma2_u32(mtp_q2_extract_q_h2<3>(c1h), x1.w, a1_hi);
    };

    for (uint32_t rt = blockIdx.x * 4u + warp; rt < num_rt; rt += rt_step) {
        const uint32_t r0 = (rt << 4) + g;
        const uint32_t r1 = r0 + 8u;

        const uint32_t* tile_codes = codes    + (uint64_t)rt * (uint64_t)H;
        const uint32_t* tile_meta  = meta_u32 + (uint64_t)rt * (uint64_t)(H >> 1);

        float acc0 = 0.0f;
        float acc1 = 0.0f;

        uint32_t k0 = 0u;
        for (; k0 + 256u <= H; k0 += 256u) {
            uint4 c0, c1;
            ld_evict_first_256b_u8(tile_codes + k0 + (lane << 3), l2_pol, c0, c1);
            const uint4 m01 = ld_evict_first_u4(tile_meta + (k0 >> 1) + (lane << 2), l2_pol);

            const uint32_t k_lane = k0 + (t << 6);
            const uint32_t x4_off = k_lane >> 3;
            const uint32_t b_off  = k_lane >> 5;

            {
                uint32_t a0_lo = 0u, a0_hi = 0u, a1_lo = 0u, a1_hi = 0u;
                dot_u32_pair_h2(c0.x, c1.x, s_x_u4[x4_off + 0u], s_x_u4[x4_off + 1u], a0_lo, a0_hi, a1_lo, a1_hi);
                dot_u32_pair_h2(c0.y, c1.y, s_x_u4[x4_off + 2u], s_x_u4[x4_off + 3u], a0_lo, a0_hi, a1_lo, a1_hi);
                const float  sx0 = s_x_sum[b_off + 0u];
                const float2 sm0 = mtp_q2_f16x2_to_f32x2(m01.x);
                const float2 sm1 = mtp_q2_f16x2_to_f32x2(m01.z);
                acc0 = fmaf(sm0.x, mtp_q2_half2_sum_f32(a0_lo) + mtp_q2_half2_sum_f32(a0_hi), fmaf(sm0.y, sx0, acc0));
                acc1 = fmaf(sm1.x, mtp_q2_half2_sum_f32(a1_lo) + mtp_q2_half2_sum_f32(a1_hi), fmaf(sm1.y, sx0, acc1));
            }
            {
                uint32_t a0_lo = 0u, a0_hi = 0u, a1_lo = 0u, a1_hi = 0u;
                dot_u32_pair_h2(c0.z, c1.z, s_x_u4[x4_off + 4u], s_x_u4[x4_off + 5u], a0_lo, a0_hi, a1_lo, a1_hi);
                dot_u32_pair_h2(c0.w, c1.w, s_x_u4[x4_off + 6u], s_x_u4[x4_off + 7u], a0_lo, a0_hi, a1_lo, a1_hi);
                const float  sx1 = s_x_sum[b_off + 1u];
                const float2 sm0 = mtp_q2_f16x2_to_f32x2(m01.y);
                const float2 sm1 = mtp_q2_f16x2_to_f32x2(m01.w);
                acc0 = fmaf(sm0.x, mtp_q2_half2_sum_f32(a0_lo) + mtp_q2_half2_sum_f32(a0_hi), fmaf(sm0.y, sx1, acc0));
                acc1 = fmaf(sm1.x, mtp_q2_half2_sum_f32(a1_lo) + mtp_q2_half2_sum_f32(a1_hi), fmaf(sm1.y, sx1, acc1));
            }
        }

        if (k0 < H) {
            const uint4 c01 = ld_evict_first_u4(tile_codes + k0 + (lane << 2), l2_pol);
            const uint2 m01 = ld_evict_first_u2(tile_meta + (k0 >> 1) + (lane << 1), l2_pol);
            const uint32_t k_lane = k0 + (t << 5);
            const uint32_t x4_off = k_lane >> 3;
            const uint32_t b_off  = k_lane >> 5;

            uint32_t a0_lo = 0u, a0_hi = 0u, a1_lo = 0u, a1_hi = 0u;
            dot_u32_pair_h2(c01.x, c01.z, s_x_u4[x4_off + 0u], s_x_u4[x4_off + 1u], a0_lo, a0_hi, a1_lo, a1_hi);
            dot_u32_pair_h2(c01.y, c01.w, s_x_u4[x4_off + 2u], s_x_u4[x4_off + 3u], a0_lo, a0_hi, a1_lo, a1_hi);
            const float  sx  = s_x_sum[b_off];
            const float2 sm0 = mtp_q2_f16x2_to_f32x2(m01.x);
            const float2 sm1 = mtp_q2_f16x2_to_f32x2(m01.y);
            acc0 = fmaf(sm0.x, mtp_q2_half2_sum_f32(a0_lo) + mtp_q2_half2_sum_f32(a0_hi), fmaf(sm0.y, sx, acc0));
            acc1 = fmaf(sm1.x, mtp_q2_half2_sum_f32(a1_lo) + mtp_q2_half2_sum_f32(a1_hi), fmaf(sm1.y, sx, acc1));
        }

        acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
        acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1);
        acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
        acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1);

        if (t == 0u) {
            if (r0 < V_draft && !isnan(acc0)) {
                if constexpr (TOP2_OUT) {
                    mtp_q2_top2_insert(best_v1, best_i1, best_v2, best_i2, acc0, (int32_t)r0);
                } else if (mtp_q2_better(acc0, (int32_t)r0, best_v1, best_i1)) {
                    best_v1 = acc0;
                    best_i1 = (int32_t)r0;
                }
            }
            if (r1 < V_draft && !isnan(acc1)) {
                if constexpr (TOP2_OUT) {
                    mtp_q2_top2_insert(best_v1, best_i1, best_v2, best_i2, acc1, (int32_t)r1);
                } else if (mtp_q2_better(acc1, (int32_t)r1, best_v1, best_i1)) {
                    best_v1 = acc1;
                    best_i1 = (int32_t)r1;
                }
            }
        }
    }

    m5_pdl_launch_dependents();

    /* Reduce across g = 0..7 (keeping t fixed; lane 0 has warp result). */
    #pragma unroll
    for (int off = 16; off >= 4; off >>= 1) {
        const float   ov1 = __shfl_xor_sync(0xffffffffu, best_v1, off);
        const int32_t oi1 = __shfl_xor_sync(0xffffffffu, best_i1, off);
        if constexpr (TOP2_OUT) {
            const float   ov2 = __shfl_xor_sync(0xffffffffu, best_v2, off);
            const int32_t oi2 = __shfl_xor_sync(0xffffffffu, best_i2, off);
            mtp_q2_top2_insert(best_v1, best_i1, best_v2, best_i2, ov1, oi1);
            mtp_q2_top2_insert(best_v1, best_i1, best_v2, best_i2, ov2, oi2);
        } else if (mtp_q2_better(ov1, oi1, best_v1, best_i1)) {
            best_v1 = ov1;
            best_i1 = oi1;
        }
    }

    if (lane == 0u) {
        s_red_f[warp] = best_v1;
        s_red_i[warp] = best_i1;
        if constexpr (TOP2_OUT) {
            s_red_f[4u + warp] = best_v2;
            s_red_i[4u + warp] = best_i2;
        }
    }
    __syncthreads();

    if (tid == 0u) {
        float   fv1 = -FLT_MAX, fv2 = -FLT_MAX;
        int32_t fi1 = INT32_MAX, fi2 = INT32_MAX;
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            if constexpr (TOP2_OUT) {
                mtp_q2_top2_insert(fv1, fi1, fv2, fi2, s_red_f[w],      s_red_i[w]);
                mtp_q2_top2_insert(fv1, fi1, fv2, fi2, s_red_f[4 + w],  s_red_i[4 + w]);
            } else if (mtp_q2_better(s_red_f[w], s_red_i[w], fv1, fi1)) {
                fv1 = s_red_f[w];
                fi1 = s_red_i[w];
            }
        }
        if constexpr (TOP2_OUT) {
            d_part_val[blockIdx.x * 2u + 0u] = (fi1 != INT32_MAX) ? (fv1 * x_scale) : -FLT_MAX;
            d_part_idx[blockIdx.x * 2u + 0u] = fi1;
            d_part_val[blockIdx.x * 2u + 1u] = (fi2 != INT32_MAX) ? (fv2 * x_scale) : -FLT_MAX;
            d_part_idx[blockIdx.x * 2u + 1u] = fi2;
        } else {
            d_part_val[blockIdx.x] = (fi1 != INT32_MAX) ? (fv1 * x_scale) : -FLT_MAX;
            d_part_idx[blockIdx.x] = fi1;
        }
    }
}

/* Batched (B = 2..8, H <= 3072) Fused Online-Argmax SM121 HMMA.16816 Q2 Draft Kernel:
 * - Stages ALL [B, H] rescaled FP16 activations ONCE into bank-conflict-free swizzled SMEM
 *   (24 KiB for B_MAX=4 -> 3 CTAs/SM; 48 KiB exact for B_MAX=8 -> 2 CTAs/SM), then executes
 *   the ENTIRE V_draft loop with ZERO __syncthreads() and ZERO approx_logits DRAM writes!
 * - 256 threads (8 warps/CTA); supports K_TILE=256 and K_TAIL=128 (H % 256 == 128). */
template <uint32_t B_MAX, bool TOP2_OUT>
static __global__ void __launch_bounds__(256, (B_MAX <= 4u ? 3 : 2)) mtp_q2_draft_argmax_tc_batch_kernel(
    const uint32_t* __restrict__ codes,
    const __half2* __restrict__ meta,
    const __nv_bfloat16* __restrict__ X,
    float* __restrict__ d_part_val,
    int32_t* __restrict__ d_part_idx,
    uint32_t B,
    uint32_t V_draft,
    uint32_t H)
{
    constexpr uint32_t N_WARPS = 8u;
    constexpr uint32_t X_Q4    = 768u; /* 3072 FP16 = 768 uint2 = 6 KiB/slot (24 KiB / 48 KiB exact) */
    union SmemUnion {
        uint2 s_x[B_MAX][X_Q4];
        struct {
            float   val[N_WARPS][B_MAX];
            int32_t idx[N_WARPS][B_MAX];
            float   val2[N_WARPS][B_MAX];
            int32_t idx2[N_WARPS][B_MAX];
        } red;
        struct {
            float wmax[B_MAX];
        } prep;
    };
    __shared__ __align__(16) SmemUnion smem;

    const uint32_t tid      = threadIdx.x;
    const uint32_t warp     = tid >> 5; /* 0..7 */
    const uint32_t lane     = tid & 31u;
    const uint32_t g        = lane >> 2; /* 0..7 */
    const uint32_t t        = lane & 3u; /* 0..3 */
    const uint32_t h_q4     = H >> 2;
    const uint32_t h_main_q4 = (H & ~255u) >> 2;
    const uint32_t num_rt   = (V_draft + 15u) >> 4;
    const uint32_t* meta_u32 = reinterpret_cast<const uint32_t*>(meta);
    const uint64_t  l2_pol   = l2_evict_first_policy();
    const uint32_t  rt_step  = gridDim.x * N_WARPS;
    const uint32_t  rt_first = blockIdx.x * N_WARPS + warp;

    /* Wave 22B: Pre-ACQBULK prefetch of immutable Q2 (rt_first, k0=0) overlaps upstream
     * mtp_add_rmsnorm_u4_batch_kernel tail AND Pass-1/2 SMEM staging! */
    uint4 pref_c0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 pref_c1 = make_uint4(0u, 0u, 0u, 0u);
    uint4 pref_m01 = make_uint4(0u, 0u, 0u, 0u);
    if (rt_first < num_rt && 256u <= H) {
        const uint32_t* tc0 = codes    + (uint64_t)rt_first * (uint64_t)H;
        const uint32_t* tm0 = meta_u32 + (uint64_t)rt_first * (uint64_t)(H >> 1);
        ld_evict_first_256b_u8(tc0 + (lane << 3), l2_pol, pref_c0, pref_c1);
        pref_m01 = ld_evict_first_u4(tm0 + (lane << 2), l2_pol);
    }

    m5_pdl_wait();

    /* Pass 1: 1 warp per active token b in [0..B-1] finds max(|X[b]|). */
    if (warp < B) {
        const __nv_bfloat16* x_row = X + (uint64_t)warp * H;
        float lmax = 0.0f;
        if (((uintptr_t)x_row & 15u) == 0u) {
            const uint4* xv = reinterpret_cast<const uint4*>(x_row);
            const uint32_t n_u4 = H >> 3;
            for (uint32_t i = lane; i < n_u4; i += 32u) {
                const uint4 v = m5_pdl_ld_u4(xv + i);
                float m = fmaxf(fabsf(bf16x2_lo_f32(v.x)), fabsf(bf16x2_hi_f32(v.x)));
                m = fmaxf(m, fmaxf(fabsf(bf16x2_lo_f32(v.y)), fabsf(bf16x2_hi_f32(v.y))));
                m = fmaxf(m, fmaxf(fabsf(bf16x2_lo_f32(v.z)), fabsf(bf16x2_hi_f32(v.z))));
                m = fmaxf(m, fmaxf(fabsf(bf16x2_lo_f32(v.w)), fabsf(bf16x2_hi_f32(v.w))));
                lmax = fmaxf(lmax, m);
            }
        } else {
            for (uint32_t k = lane; k < H; k += 32u) {
                lmax = fmaxf(lmax, fabsf(mtp_pdl_ld_bf16_f32(x_row + k)));
            }
        }
        lmax = warp_max(lmax);
        if (lane == 0u) smem.prep.wmax[warp] = lmax;
    }
    __syncthreads();

    float inv_sc_arr[B_MAX];
    #pragma unroll
    for (uint32_t b = 0u; b < B_MAX; ++b) {
        if (b < B) {
            const float tmax = smem.prep.wmax[b];
            inv_sc_arr[b] = (tmax > 0.0f) ? (16.0f * fast_rcp_f32(tmax)) : 0.0f;
        } else {
            inv_sc_arr[b] = 0.0f;
        }
    }
    const uint32_t t0 = (t << 1);
    const uint32_t t1 = t0 + 1u;
    const float sc0 = (t0 < B) ? ((smem.prep.wmax[t0] > 0.0f) ? (smem.prep.wmax[t0] * (1.0f / 16.0f)) : 1.0f) : 1.0f;
    const float sc1 = (t1 < B) ? ((smem.prep.wmax[t1] > 0.0f) ? (smem.prep.wmax[t1] * (1.0f / 16.0f)) : 1.0f) : 1.0f;
    __syncthreads();

    /* Pass 2: stage all [B, H] rescaled FP16 into bank-conflict-free swizzled SMEM once. */
    for (uint32_t b = 0u; b < B; ++b) {
        const uint2* x_u2 = reinterpret_cast<const uint2*>(X + (uint64_t)b * H);
        const float  inv_s = inv_sc_arr[b];
        const uint32_t b_sw = (b & 3u) << 2;
        for (uint32_t q = tid; q < h_q4; q += 256u) {
            const uint2 h4 = mtp_q2_bf16x4_scaled_to_fp16x4(m5_pdl_ld_u2(x_u2 + q), inv_s);
            uint32_t dst;
            if (q < h_main_q4) {
                const uint32_t q0 = q & ~63u;
                const uint32_t c  = q & 63u;
                dst = q0 + (c ^ b_sw ^ (c >> 4));
            } else {
                const uint32_t q0 = q & ~31u;
                const uint32_t c  = q & 31u;
                dst = q0 + (c ^ b_sw ^ (c >> 3));
            }
            smem.s_x[b][dst] = h4;
        }
    }
    __syncthreads();

    const bool      g_valid  = (g < B);
    const uint32_t  g_sw     = (g & 3u) << 2;

    float   best0_v1 = -FLT_MAX, best1_v1 = -FLT_MAX;
    int32_t best0_i1 = INT32_MAX, best1_i1 = INT32_MAX;
    float   best0_v2 = -FLT_MAX, best1_v2 = -FLT_MAX;
    int32_t best0_i2 = INT32_MAX, best1_i2 = INT32_MAX;

    for (uint32_t rt = rt_first; rt < num_rt; rt += rt_step) {
        const uint32_t r0     = (rt << 4) + g;
        const uint32_t r1     = r0 + 8u;
        const bool     valid0 = (r0 < V_draft);
        const bool     valid1 = (r1 < V_draft);

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

        const uint32_t* tile_codes = codes    + (uint64_t)rt * (uint64_t)H;
        const uint32_t* tile_meta  = meta_u32 + (uint64_t)rt * (uint64_t)(H >> 1);
        const uint32_t  rt_next    = rt + rt_step;

        uint32_t k0 = 0u;
        for (; k0 + 256u <= H; k0 += 256u) {
            const uint4 c0  = pref_c0;
            const uint4 c1  = pref_c1;
            const uint4 m01 = pref_m01;
            const uint32_t q0 = k0 >> 2;

            auto run_u32_4steps = [&](uint32_t w0_u32, uint32_t w1_u32,
                                      uint32_t sc0_h2, uint32_t mn0_h2, uint32_t sc1_h2, uint32_t mn1_h2,
                                      uint32_t s_base) {
                {
                    const uint32_t a0 = mtp_q2_extract_w_h2<0>(w0_u32, sc0_h2, mn0_h2);
                    const uint32_t a2 = mtp_q2_extract_w_h2<1>(w0_u32, sc0_h2, mn0_h2);
                    const uint32_t a1 = mtp_q2_extract_w_h2<0>(w1_u32, sc1_h2, mn1_h2);
                    const uint32_t a3 = mtp_q2_extract_w_h2<1>(w1_u32, sc1_h2, mn1_h2);
                    const uint32_t cs = ((t << 4) + s_base) ^ g_sw ^ t;
                    const uint2    xv = g_valid ? smem.s_x[g][q0 + cs] : make_uint2(0u, 0u);
                    mma_m16n8k16_f16_f32(d0, d1, d2, d3, a0, a1, a2, a3, xv.x, xv.y);
                }
                {
                    const uint32_t a0 = mtp_q2_extract_w_h2<2>(w0_u32, sc0_h2, mn0_h2);
                    const uint32_t a2 = mtp_q2_extract_w_h2<3>(w0_u32, sc0_h2, mn0_h2);
                    const uint32_t a1 = mtp_q2_extract_w_h2<2>(w1_u32, sc1_h2, mn1_h2);
                    const uint32_t a3 = mtp_q2_extract_w_h2<3>(w1_u32, sc1_h2, mn1_h2);
                    const uint32_t cs = ((t << 4) + s_base + 1u) ^ g_sw ^ t;
                    const uint2    xv = g_valid ? smem.s_x[g][q0 + cs] : make_uint2(0u, 0u);
                    mma_m16n8k16_f16_f32(d0, d1, d2, d3, a0, a1, a2, a3, xv.x, xv.y);
                }
                const uint32_t w0_hi = w0_u32 >> 8;
                const uint32_t w1_hi = w1_u32 >> 8;
                {
                    const uint32_t a0 = mtp_q2_extract_w_h2<0>(w0_hi, sc0_h2, mn0_h2);
                    const uint32_t a2 = mtp_q2_extract_w_h2<1>(w0_hi, sc0_h2, mn0_h2);
                    const uint32_t a1 = mtp_q2_extract_w_h2<0>(w1_hi, sc1_h2, mn1_h2);
                    const uint32_t a3 = mtp_q2_extract_w_h2<1>(w1_hi, sc1_h2, mn1_h2);
                    const uint32_t cs = ((t << 4) + s_base + 2u) ^ g_sw ^ t;
                    const uint2    xv = g_valid ? smem.s_x[g][q0 + cs] : make_uint2(0u, 0u);
                    mma_m16n8k16_f16_f32(d0, d1, d2, d3, a0, a1, a2, a3, xv.x, xv.y);
                }
                {
                    const uint32_t a0 = mtp_q2_extract_w_h2<2>(w0_hi, sc0_h2, mn0_h2);
                    const uint32_t a2 = mtp_q2_extract_w_h2<3>(w0_hi, sc0_h2, mn0_h2);
                    const uint32_t a1 = mtp_q2_extract_w_h2<2>(w1_hi, sc1_h2, mn1_h2);
                    const uint32_t a3 = mtp_q2_extract_w_h2<3>(w1_hi, sc1_h2, mn1_h2);
                    const uint32_t cs = ((t << 4) + s_base + 3u) ^ g_sw ^ t;
                    const uint2    xv = g_valid ? smem.s_x[g][q0 + cs] : make_uint2(0u, 0u);
                    mma_m16n8k16_f16_f32(d0, d1, d2, d3, a0, a1, a2, a3, xv.x, xv.y);
                }
            };

            uint32_t sc0a, mn0a, sc1a, mn1a;
            mtp_q2_unpack_meta_h2(m01.x, sc0a, mn0a);
            mtp_q2_unpack_meta_h2(m01.z, sc1a, mn1a);
            run_u32_4steps(c0.x, c1.x, sc0a, mn0a, sc1a, mn1a, 0u);
            run_u32_4steps(c0.y, c1.y, sc0a, mn0a, sc1a, mn1a, 4u);

            /* 2-stage register software prefetch overlapped with second half (8 HMMAs) */
            if (k0 + 512u <= H) {
                ld_evict_first_256b_u8(tile_codes + (k0 + 256u) + (lane << 3), l2_pol, pref_c0, pref_c1);
                pref_m01 = ld_evict_first_u4(tile_meta + ((k0 + 256u) >> 1) + (lane << 2), l2_pol);
            } else if (k0 + 256u == H && rt_next < num_rt) {
                const uint32_t* tc_n = codes    + (uint64_t)rt_next * (uint64_t)H;
                const uint32_t* tm_n = meta_u32 + (uint64_t)rt_next * (uint64_t)(H >> 1);
                ld_evict_first_256b_u8(tc_n + (lane << 3), l2_pol, pref_c0, pref_c1);
                pref_m01 = ld_evict_first_u4(tm_n + (lane << 2), l2_pol);
            }

            uint32_t sc0b, mn0b, sc1b, mn1b;
            mtp_q2_unpack_meta_h2(m01.y, sc0b, mn0b);
            mtp_q2_unpack_meta_h2(m01.w, sc1b, mn1b);
            run_u32_4steps(c0.z, c1.z, sc0b, mn0b, sc1b, mn1b, 8u);
            run_u32_4steps(c0.w, c1.w, sc0b, mn0b, sc1b, mn1b, 12u);
        }

        if (k0 < H) {
            const uint4 c01 = ld_evict_first_u4(tile_codes + k0 + (lane << 2), l2_pol);
            const uint2 m01 = ld_evict_first_u2(tile_meta + (k0 >> 1) + (lane << 1), l2_pol);
            const uint32_t q0 = k0 >> 2;
            uint32_t sc0_h2, mn0_h2, sc1_h2, mn1_h2;
            mtp_q2_unpack_meta_h2(m01.x, sc0_h2, mn0_h2);
            mtp_q2_unpack_meta_h2(m01.y, sc1_h2, mn1_h2);

            auto run_tail_u32 = [&](uint32_t w0_u32, uint32_t w1_u32, uint32_t s_base) {
                {
                    const uint32_t a0 = mtp_q2_extract_w_h2<0>(w0_u32, sc0_h2, mn0_h2);
                    const uint32_t a2 = mtp_q2_extract_w_h2<1>(w0_u32, sc0_h2, mn0_h2);
                    const uint32_t a1 = mtp_q2_extract_w_h2<0>(w1_u32, sc1_h2, mn1_h2);
                    const uint32_t a3 = mtp_q2_extract_w_h2<1>(w1_u32, sc1_h2, mn1_h2);
                    const uint32_t cs = ((t << 3) + s_base) ^ g_sw ^ t;
                    const uint2    xv = g_valid ? smem.s_x[g][q0 + cs] : make_uint2(0u, 0u);
                    mma_m16n8k16_f16_f32(d0, d1, d2, d3, a0, a1, a2, a3, xv.x, xv.y);
                }
                {
                    const uint32_t a0 = mtp_q2_extract_w_h2<2>(w0_u32, sc0_h2, mn0_h2);
                    const uint32_t a2 = mtp_q2_extract_w_h2<3>(w0_u32, sc0_h2, mn0_h2);
                    const uint32_t a1 = mtp_q2_extract_w_h2<2>(w1_u32, sc1_h2, mn1_h2);
                    const uint32_t a3 = mtp_q2_extract_w_h2<3>(w1_u32, sc1_h2, mn1_h2);
                    const uint32_t cs = ((t << 3) + s_base + 1u) ^ g_sw ^ t;
                    const uint2    xv = g_valid ? smem.s_x[g][q0 + cs] : make_uint2(0u, 0u);
                    mma_m16n8k16_f16_f32(d0, d1, d2, d3, a0, a1, a2, a3, xv.x, xv.y);
                }
                const uint32_t w0_hi = w0_u32 >> 8;
                const uint32_t w1_hi = w1_u32 >> 8;
                {
                    const uint32_t a0 = mtp_q2_extract_w_h2<0>(w0_hi, sc0_h2, mn0_h2);
                    const uint32_t a2 = mtp_q2_extract_w_h2<1>(w0_hi, sc0_h2, mn0_h2);
                    const uint32_t a1 = mtp_q2_extract_w_h2<0>(w1_hi, sc1_h2, mn1_h2);
                    const uint32_t a3 = mtp_q2_extract_w_h2<1>(w1_hi, sc1_h2, mn1_h2);
                    const uint32_t cs = ((t << 3) + s_base + 2u) ^ g_sw ^ t;
                    const uint2    xv = g_valid ? smem.s_x[g][q0 + cs] : make_uint2(0u, 0u);
                    mma_m16n8k16_f16_f32(d0, d1, d2, d3, a0, a1, a2, a3, xv.x, xv.y);
                }
                {
                    const uint32_t a0 = mtp_q2_extract_w_h2<2>(w0_hi, sc0_h2, mn0_h2);
                    const uint32_t a2 = mtp_q2_extract_w_h2<3>(w0_hi, sc0_h2, mn0_h2);
                    const uint32_t a1 = mtp_q2_extract_w_h2<2>(w1_hi, sc1_h2, mn1_h2);
                    const uint32_t a3 = mtp_q2_extract_w_h2<3>(w1_hi, sc1_h2, mn1_h2);
                    const uint32_t cs = ((t << 3) + s_base + 3u) ^ g_sw ^ t;
                    const uint2    xv = g_valid ? smem.s_x[g][q0 + cs] : make_uint2(0u, 0u);
                    mma_m16n8k16_f16_f32(d0, d1, d2, d3, a0, a1, a2, a3, xv.x, xv.y);
                }
            };

            run_tail_u32(c01.x, c01.z, 0u);
            if (256u <= H && rt_next < num_rt) {
                const uint32_t* tc_n = codes    + (uint64_t)rt_next * (uint64_t)H;
                const uint32_t* tm_n = meta_u32 + (uint64_t)rt_next * (uint64_t)(H >> 1);
                ld_evict_first_256b_u8(tc_n + (lane << 3), l2_pol, pref_c0, pref_c1);
                pref_m01 = ld_evict_first_u4(tm_n + (lane << 2), l2_pol);
            }
            run_tail_u32(c01.y, c01.w, 4u);
        }

        if (valid0) {
            if (t0 < B && !isnan(d0)) {
                if constexpr (TOP2_OUT) mtp_q2_top2_insert(best0_v1, best0_i1, best0_v2, best0_i2, d0, (int32_t)r0);
                else if (mtp_q2_better(d0, (int32_t)r0, best0_v1, best0_i1)) { best0_v1 = d0; best0_i1 = (int32_t)r0; }
            }
            if (t1 < B && !isnan(d1)) {
                if constexpr (TOP2_OUT) mtp_q2_top2_insert(best1_v1, best1_i1, best1_v2, best1_i2, d1, (int32_t)r0);
                else if (mtp_q2_better(d1, (int32_t)r0, best1_v1, best1_i1)) { best1_v1 = d1; best1_i1 = (int32_t)r0; }
            }
        }
        if (valid1) {
            if (t0 < B && !isnan(d2)) {
                if constexpr (TOP2_OUT) mtp_q2_top2_insert(best0_v1, best0_i1, best0_v2, best0_i2, d2, (int32_t)r1);
                else if (mtp_q2_better(d2, (int32_t)r1, best0_v1, best0_i1)) { best0_v1 = d2; best0_i1 = (int32_t)r1; }
            }
            if (t1 < B && !isnan(d3)) {
                if constexpr (TOP2_OUT) mtp_q2_top2_insert(best1_v1, best1_i1, best1_v2, best1_i2, d3, (int32_t)r1);
                else if (mtp_q2_better(d3, (int32_t)r1, best1_v1, best1_i1)) { best1_v1 = d3; best1_i1 = (int32_t)r1; }
            }
        }
    }

    m5_pdl_launch_dependents();

    /* Reduce per-token argmax across g = 0..7 (keeping t fixed). */
    #pragma unroll
    for (int off = 16; off >= 4; off >>= 1) {
        const float   ov0 = __shfl_xor_sync(0xffffffffu, best0_v1, off);
        const int32_t oi0 = __shfl_xor_sync(0xffffffffu, best0_i1, off);
        const float   ov1 = __shfl_xor_sync(0xffffffffu, best1_v1, off);
        const int32_t oi1 = __shfl_xor_sync(0xffffffffu, best1_i1, off);
        if constexpr (TOP2_OUT) {
            const float   ov0b = __shfl_xor_sync(0xffffffffu, best0_v2, off);
            const int32_t oi0b = __shfl_xor_sync(0xffffffffu, best0_i2, off);
            const float   ov1b = __shfl_xor_sync(0xffffffffu, best1_v2, off);
            const int32_t oi1b = __shfl_xor_sync(0xffffffffu, best1_i2, off);
            mtp_q2_top2_insert(best0_v1, best0_i1, best0_v2, best0_i2, ov0,  oi0);
            mtp_q2_top2_insert(best0_v1, best0_i1, best0_v2, best0_i2, ov0b, oi0b);
            mtp_q2_top2_insert(best1_v1, best1_i1, best1_v2, best1_i2, ov1,  oi1);
            mtp_q2_top2_insert(best1_v1, best1_i1, best1_v2, best1_i2, ov1b, oi1b);
        } else {
            if (mtp_q2_better(ov0, oi0, best0_v1, best0_i1)) { best0_v1 = ov0; best0_i1 = oi0; }
            if (mtp_q2_better(ov1, oi1, best1_v1, best1_i1)) { best1_v1 = ov1; best1_i1 = oi1; }
        }
    }

    __syncthreads(); /* Protect SMEM union transition s_x -> red */
    if (g == 0u) {
        if (t0 < B) {
            smem.red.val[warp][t0] = (best0_i1 != INT32_MAX) ? (best0_v1 * sc0) : -FLT_MAX;
            smem.red.idx[warp][t0] = best0_i1;
            if constexpr (TOP2_OUT) {
                smem.red.val2[warp][t0] = (best0_i2 != INT32_MAX) ? (best0_v2 * sc0) : -FLT_MAX;
                smem.red.idx2[warp][t0] = best0_i2;
            }
        }
        if (t1 < B) {
            smem.red.val[warp][t1] = (best1_i1 != INT32_MAX) ? (best1_v1 * sc1) : -FLT_MAX;
            smem.red.idx[warp][t1] = best1_i1;
            if constexpr (TOP2_OUT) {
                smem.red.val2[warp][t1] = (best1_i2 != INT32_MAX) ? (best1_v2 * sc1) : -FLT_MAX;
                smem.red.idx2[warp][t1] = best1_i2;
            }
        }
    }
    __syncthreads();

    if (tid < B) {
        float   fv1 = -FLT_MAX, fv2 = -FLT_MAX;
        int32_t fi1 = INT32_MAX, fi2 = INT32_MAX;
        #pragma unroll
        for (uint32_t w = 0u; w < N_WARPS; ++w) {
            if constexpr (TOP2_OUT) {
                mtp_q2_top2_insert(fv1, fi1, fv2, fi2, smem.red.val[w][tid],  smem.red.idx[w][tid]);
                mtp_q2_top2_insert(fv1, fi1, fv2, fi2, smem.red.val2[w][tid], smem.red.idx2[w][tid]);
            } else if (mtp_q2_better(smem.red.val[w][tid], smem.red.idx[w][tid], fv1, fi1)) {
                fv1 = smem.red.val[w][tid];
                fi1 = smem.red.idx[w][tid];
            }
        }
        const uint32_t stride_parts = TOP2_OUT ? (gridDim.x * 2u) : gridDim.x;
        if constexpr (TOP2_OUT) {
            d_part_val[(uint64_t)tid * stride_parts + blockIdx.x * 2u + 0u] = fv1;
            d_part_idx[(uint64_t)tid * stride_parts + blockIdx.x * 2u + 0u] = fi1;
            d_part_val[(uint64_t)tid * stride_parts + blockIdx.x * 2u + 1u] = fv2;
            d_part_idx[(uint64_t)tid * stride_parts + blockIdx.x * 2u + 1u] = fi2;
        } else {
            d_part_val[(uint64_t)tid * stride_parts + blockIdx.x] = fv1;
            d_part_idx[(uint64_t)tid * stride_parts + blockIdx.x] = fi1;
        }
    }
}

/* General Batched (B = 2..8, arbitrary H multiple of 128 including H > 3072) streaming HMMA Q2 Draft Kernel. */
template <bool TOP2_OUT>
static __global__ void __launch_bounds__(128) mtp_q2_draft_argmax_tc_stream_kernel(
    const uint32_t* __restrict__ codes,
    const __half2* __restrict__ meta,
    const __nv_bfloat16* __restrict__ X,
    float* __restrict__ d_part_val,
    int32_t* __restrict__ d_part_idx,
    uint32_t B,
    uint32_t V_draft,
    uint32_t H)
{
    constexpr uint32_t M_MAX = 8u;
    constexpr uint32_t K_Q4  = 64u;
    __shared__ union {
        uint2 x[M_MAX][K_Q4];
        struct {
            float   val[4][M_MAX];
            int32_t idx[4][M_MAX];
            float   val2[4][M_MAX];
            int32_t idx2[4][M_MAX];
        } red;
    } smem;
    __shared__ float s_inv_sc[M_MAX];
    __shared__ float s_x_scale[M_MAX];

    const uint32_t tid      = threadIdx.x;
    const uint32_t warp     = tid >> 5;
    const uint32_t lane     = tid & 31u;
    const uint32_t g        = lane >> 2;
    const uint32_t t        = lane & 3u;
    const uint32_t h_q4     = H >> 2;
    const uint32_t num_rt   = (V_draft + 15u) >> 4;

    m5_pdl_wait();

    for (uint32_t b = warp; b < B; b += 4u) {
        const __nv_bfloat16* x_row = X + (uint64_t)b * H;
        float lmax = 0.0f;
        for (uint32_t k = lane; k < H; k += 32u) {
            lmax = fmaxf(lmax, fabsf(mtp_pdl_ld_bf16_f32(x_row + k)));
        }
        lmax = warp_max(lmax);
        if (lane == 0u) {
            s_inv_sc[b]  = (lmax > 0.0f) ? (16.0f * fast_rcp_f32(lmax)) : 0.0f;
            s_x_scale[b] = (lmax > 0.0f) ? (lmax * (1.0f / 16.0f)) : 1.0f;
        }
    }
    __syncthreads();

    const uint32_t t0 = (t << 1);
    const uint32_t t1 = t0 + 1u;
    const float sc0 = (t0 < B) ? s_x_scale[t0] : 1.0f;
    const float sc1 = (t1 < B) ? s_x_scale[t1] : 1.0f;

    const uint2*    x_q4_g   = reinterpret_cast<const uint2*>(X);
    const uint32_t* meta_u32 = reinterpret_cast<const uint32_t*>(meta);
    const uint64_t  l2_pol   = l2_evict_first_policy();
    const uint32_t  rt_step  = gridDim.x * 4u;

    float   best0_v1 = -FLT_MAX, best1_v1 = -FLT_MAX;
    int32_t best0_i1 = INT32_MAX, best1_i1 = INT32_MAX;
    float   best0_v2 = -FLT_MAX, best1_v2 = -FLT_MAX;
    int32_t best0_i2 = INT32_MAX, best1_i2 = INT32_MAX;

    for (uint32_t rt_base = blockIdx.x * 4u; rt_base < num_rt; rt_base += rt_step) {
        const uint32_t rt         = rt_base + warp;
        const bool     has_rt     = (rt < num_rt);
        const uint32_t rt_clamped = has_rt ? rt : 0u;
        const uint32_t r0         = (rt << 4) + g;
        const uint32_t r1         = r0 + 8u;
        const bool     valid0     = (r0 < V_draft);
        const bool     valid1     = (r1 < V_draft);

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        const uint32_t* tile_codes = codes    + (uint64_t)rt_clamped * (uint64_t)H;
        const uint32_t* tile_meta  = meta_u32 + (uint64_t)rt_clamped * (uint64_t)(H >> 1);

        uint32_t k0 = 0u;
        for (; k0 + 256u <= H; k0 += 256u) {
            uint4 c0 = make_uint4(0u, 0u, 0u, 0u), c1 = make_uint4(0u, 0u, 0u, 0u);
            uint4 m01 = make_uint4(0u, 0u, 0u, 0u);
            if (has_rt) {
                ld_evict_first_256b_u8(tile_codes + k0 + (lane << 3), l2_pol, c0, c1);
                m01 = ld_evict_first_u4(tile_meta + (k0 >> 1) + (lane << 2), l2_pol);
            }
            const uint32_t q0 = k0 >> 2;
            #pragma unroll
            for (uint32_t idx = tid; idx < M_MAX * K_Q4; idx += 128u) {
                const uint32_t tok = idx >> 6;
                const uint32_t c   = idx & 63u;
                const uint32_t cs  = c ^ ((tok & 3u) << 2) ^ (c >> 4);
                if (tok < B) {
                    smem.x[tok][cs] = mtp_q2_bf16x4_scaled_to_fp16x4(
                        m5_pdl_ld_u2(x_q4_g + (uint64_t)tok * h_q4 + q0 + c), s_inv_sc[tok]);
                } else {
                    smem.x[tok][cs] = make_uint2(0u, 0u);
                }
            }
            __syncthreads();

            auto run_u32_4steps = [&](uint32_t w0_u32, uint32_t w1_u32,
                                      uint32_t sc0_h2, uint32_t mn0_h2, uint32_t sc1_h2, uint32_t mn1_h2,
                                      uint32_t s_base) {
                {
                    const uint32_t a0 = mtp_q2_extract_w_h2<0>(w0_u32, sc0_h2, mn0_h2);
                    const uint32_t a2 = mtp_q2_extract_w_h2<1>(w0_u32, sc0_h2, mn0_h2);
                    const uint32_t a1 = mtp_q2_extract_w_h2<0>(w1_u32, sc1_h2, mn1_h2);
                    const uint32_t a3 = mtp_q2_extract_w_h2<1>(w1_u32, sc1_h2, mn1_h2);
                    const uint32_t cs = ((t << 4) + s_base) ^ ((g & 3u) << 2) ^ t;
                    const uint2    xv = smem.x[g][cs];
                    mma_m16n8k16_f16_f32(d0, d1, d2, d3, a0, a1, a2, a3, xv.x, xv.y);
                }
                {
                    const uint32_t a0 = mtp_q2_extract_w_h2<2>(w0_u32, sc0_h2, mn0_h2);
                    const uint32_t a2 = mtp_q2_extract_w_h2<3>(w0_u32, sc0_h2, mn0_h2);
                    const uint32_t a1 = mtp_q2_extract_w_h2<2>(w1_u32, sc1_h2, mn1_h2);
                    const uint32_t a3 = mtp_q2_extract_w_h2<3>(w1_u32, sc1_h2, mn1_h2);
                    const uint32_t cs = ((t << 4) + s_base + 1u) ^ ((g & 3u) << 2) ^ t;
                    const uint2    xv = smem.x[g][cs];
                    mma_m16n8k16_f16_f32(d0, d1, d2, d3, a0, a1, a2, a3, xv.x, xv.y);
                }
                const uint32_t w0_hi = w0_u32 >> 8;
                const uint32_t w1_hi = w1_u32 >> 8;
                {
                    const uint32_t a0 = mtp_q2_extract_w_h2<0>(w0_hi, sc0_h2, mn0_h2);
                    const uint32_t a2 = mtp_q2_extract_w_h2<1>(w0_hi, sc0_h2, mn0_h2);
                    const uint32_t a1 = mtp_q2_extract_w_h2<0>(w1_hi, sc1_h2, mn1_h2);
                    const uint32_t a3 = mtp_q2_extract_w_h2<1>(w1_hi, sc1_h2, mn1_h2);
                    const uint32_t cs = ((t << 4) + s_base + 2u) ^ ((g & 3u) << 2) ^ t;
                    const uint2    xv = smem.x[g][cs];
                    mma_m16n8k16_f16_f32(d0, d1, d2, d3, a0, a1, a2, a3, xv.x, xv.y);
                }
                {
                    const uint32_t a0 = mtp_q2_extract_w_h2<2>(w0_hi, sc0_h2, mn0_h2);
                    const uint32_t a2 = mtp_q2_extract_w_h2<3>(w0_hi, sc0_h2, mn0_h2);
                    const uint32_t a1 = mtp_q2_extract_w_h2<2>(w1_hi, sc1_h2, mn1_h2);
                    const uint32_t a3 = mtp_q2_extract_w_h2<3>(w1_hi, sc1_h2, mn1_h2);
                    const uint32_t cs = ((t << 4) + s_base + 3u) ^ ((g & 3u) << 2) ^ t;
                    const uint2    xv = smem.x[g][cs];
                    mma_m16n8k16_f16_f32(d0, d1, d2, d3, a0, a1, a2, a3, xv.x, xv.y);
                }
            };

            uint32_t sc0a, mn0a, sc1a, mn1a;
            mtp_q2_unpack_meta_h2(m01.x, sc0a, mn0a);
            mtp_q2_unpack_meta_h2(m01.z, sc1a, mn1a);
            run_u32_4steps(c0.x, c1.x, sc0a, mn0a, sc1a, mn1a, 0u);
            run_u32_4steps(c0.y, c1.y, sc0a, mn0a, sc1a, mn1a, 4u);

            uint32_t sc0b, mn0b, sc1b, mn1b;
            mtp_q2_unpack_meta_h2(m01.y, sc0b, mn0b);
            mtp_q2_unpack_meta_h2(m01.w, sc1b, mn1b);
            run_u32_4steps(c0.z, c1.z, sc0b, mn0b, sc1b, mn1b, 8u);
            run_u32_4steps(c0.w, c1.w, sc0b, mn0b, sc1b, mn1b, 12u);
            __syncthreads();
        }

        if (k0 < H) {
            uint4 c01 = make_uint4(0u, 0u, 0u, 0u);
            uint2 m01 = make_uint2(0u, 0u);
            if (has_rt) {
                c01 = ld_evict_first_u4(tile_codes + k0 + (lane << 2), l2_pol);
                m01 = ld_evict_first_u2(tile_meta + (k0 >> 1) + (lane << 1), l2_pol);
            }
            const uint32_t q0 = k0 >> 2;
            #pragma unroll
            for (uint32_t idx = tid; idx < M_MAX * 32u; idx += 128u) {
                const uint32_t tok = idx >> 5;
                const uint32_t c   = idx & 31u;
                const uint32_t cs  = c ^ ((tok & 3u) << 2) ^ (c >> 3);
                if (tok < B) {
                    smem.x[tok][cs] = mtp_q2_bf16x4_scaled_to_fp16x4(
                        m5_pdl_ld_u2(x_q4_g + (uint64_t)tok * h_q4 + q0 + c), s_inv_sc[tok]);
                } else {
                    smem.x[tok][cs] = make_uint2(0u, 0u);
                }
            }
            __syncthreads();

            uint32_t sc0_h2, mn0_h2, sc1_h2, mn1_h2;
            mtp_q2_unpack_meta_h2(m01.x, sc0_h2, mn0_h2);
            mtp_q2_unpack_meta_h2(m01.y, sc1_h2, mn1_h2);
            auto run_tail_u32 = [&](uint32_t w0_u32, uint32_t w1_u32, uint32_t s_base) {
                {
                    const uint32_t a0 = mtp_q2_extract_w_h2<0>(w0_u32, sc0_h2, mn0_h2);
                    const uint32_t a2 = mtp_q2_extract_w_h2<1>(w0_u32, sc0_h2, mn0_h2);
                    const uint32_t a1 = mtp_q2_extract_w_h2<0>(w1_u32, sc1_h2, mn1_h2);
                    const uint32_t a3 = mtp_q2_extract_w_h2<1>(w1_u32, sc1_h2, mn1_h2);
                    const uint32_t cs = ((t << 3) + s_base) ^ ((g & 3u) << 2) ^ t;
                    const uint2    xv = smem.x[g][cs];
                    mma_m16n8k16_f16_f32(d0, d1, d2, d3, a0, a1, a2, a3, xv.x, xv.y);
                }
                {
                    const uint32_t a0 = mtp_q2_extract_w_h2<2>(w0_u32, sc0_h2, mn0_h2);
                    const uint32_t a2 = mtp_q2_extract_w_h2<3>(w0_u32, sc0_h2, mn0_h2);
                    const uint32_t a1 = mtp_q2_extract_w_h2<2>(w1_u32, sc1_h2, mn1_h2);
                    const uint32_t a3 = mtp_q2_extract_w_h2<3>(w1_u32, sc1_h2, mn1_h2);
                    const uint32_t cs = ((t << 3) + s_base + 1u) ^ ((g & 3u) << 2) ^ t;
                    const uint2    xv = smem.x[g][cs];
                    mma_m16n8k16_f16_f32(d0, d1, d2, d3, a0, a1, a2, a3, xv.x, xv.y);
                }
                const uint32_t w0_hi = w0_u32 >> 8;
                const uint32_t w1_hi = w1_u32 >> 8;
                {
                    const uint32_t a0 = mtp_q2_extract_w_h2<0>(w0_hi, sc0_h2, mn0_h2);
                    const uint32_t a2 = mtp_q2_extract_w_h2<1>(w0_hi, sc0_h2, mn0_h2);
                    const uint32_t a1 = mtp_q2_extract_w_h2<0>(w1_hi, sc1_h2, mn1_h2);
                    const uint32_t a3 = mtp_q2_extract_w_h2<1>(w1_hi, sc1_h2, mn1_h2);
                    const uint32_t cs = ((t << 3) + s_base + 2u) ^ ((g & 3u) << 2) ^ t;
                    const uint2    xv = smem.x[g][cs];
                    mma_m16n8k16_f16_f32(d0, d1, d2, d3, a0, a1, a2, a3, xv.x, xv.y);
                }
                {
                    const uint32_t a0 = mtp_q2_extract_w_h2<2>(w0_hi, sc0_h2, mn0_h2);
                    const uint32_t a2 = mtp_q2_extract_w_h2<3>(w0_hi, sc0_h2, mn0_h2);
                    const uint32_t a1 = mtp_q2_extract_w_h2<2>(w1_hi, sc1_h2, mn1_h2);
                    const uint32_t a3 = mtp_q2_extract_w_h2<3>(w1_hi, sc1_h2, mn1_h2);
                    const uint32_t cs = ((t << 3) + s_base + 3u) ^ ((g & 3u) << 2) ^ t;
                    const uint2    xv = smem.x[g][cs];
                    mma_m16n8k16_f16_f32(d0, d1, d2, d3, a0, a1, a2, a3, xv.x, xv.y);
                }
            };
            run_tail_u32(c01.x, c01.z, 0u);
            run_tail_u32(c01.y, c01.w, 4u);
            __syncthreads();
        }

        if (valid0) {
            if (t0 < B && !isnan(d0)) {
                if constexpr (TOP2_OUT) mtp_q2_top2_insert(best0_v1, best0_i1, best0_v2, best0_i2, d0, (int32_t)r0);
                else if (mtp_q2_better(d0, (int32_t)r0, best0_v1, best0_i1)) { best0_v1 = d0; best0_i1 = (int32_t)r0; }
            }
            if (t1 < B && !isnan(d1)) {
                if constexpr (TOP2_OUT) mtp_q2_top2_insert(best1_v1, best1_i1, best1_v2, best1_i2, d1, (int32_t)r0);
                else if (mtp_q2_better(d1, (int32_t)r0, best1_v1, best1_i1)) { best1_v1 = d1; best1_i1 = (int32_t)r0; }
            }
        }
        if (valid1) {
            if (t0 < B && !isnan(d2)) {
                if constexpr (TOP2_OUT) mtp_q2_top2_insert(best0_v1, best0_i1, best0_v2, best0_i2, d2, (int32_t)r1);
                else if (mtp_q2_better(d2, (int32_t)r1, best0_v1, best0_i1)) { best0_v1 = d2; best0_i1 = (int32_t)r1; }
            }
            if (t1 < B && !isnan(d3)) {
                if constexpr (TOP2_OUT) mtp_q2_top2_insert(best1_v1, best1_i1, best1_v2, best1_i2, d3, (int32_t)r1);
                else if (mtp_q2_better(d3, (int32_t)r1, best1_v1, best1_i1)) { best1_v1 = d3; best1_i1 = (int32_t)r1; }
            }
        }
    }

    m5_pdl_launch_dependents();

    #pragma unroll
    for (int off = 16; off >= 4; off >>= 1) {
        const float   ov0 = __shfl_xor_sync(0xffffffffu, best0_v1, off);
        const int32_t oi0 = __shfl_xor_sync(0xffffffffu, best0_i1, off);
        const float   ov1 = __shfl_xor_sync(0xffffffffu, best1_v1, off);
        const int32_t oi1 = __shfl_xor_sync(0xffffffffu, best1_i1, off);
        if constexpr (TOP2_OUT) {
            const float   ov0b = __shfl_xor_sync(0xffffffffu, best0_v2, off);
            const int32_t oi0b = __shfl_xor_sync(0xffffffffu, best0_i2, off);
            const float   ov1b = __shfl_xor_sync(0xffffffffu, best1_v2, off);
            const int32_t oi1b = __shfl_xor_sync(0xffffffffu, best1_i2, off);
            mtp_q2_top2_insert(best0_v1, best0_i1, best0_v2, best0_i2, ov0,  oi0);
            mtp_q2_top2_insert(best0_v1, best0_i1, best0_v2, best0_i2, ov0b, oi0b);
            mtp_q2_top2_insert(best1_v1, best1_i1, best1_v2, best1_i2, ov1,  oi1);
            mtp_q2_top2_insert(best1_v1, best1_i1, best1_v2, best1_i2, ov1b, oi1b);
        } else {
            if (mtp_q2_better(ov0, oi0, best0_v1, best0_i1)) { best0_v1 = ov0; best0_i1 = oi0; }
            if (mtp_q2_better(ov1, oi1, best1_v1, best1_i1)) { best1_v1 = ov1; best1_i1 = oi1; }
        }
    }

    __syncthreads();
    if (g == 0u) {
        if (t0 < B) {
            smem.red.val[warp][t0] = (best0_i1 != INT32_MAX) ? (best0_v1 * sc0) : -FLT_MAX;
            smem.red.idx[warp][t0] = best0_i1;
            if constexpr (TOP2_OUT) {
                smem.red.val2[warp][t0] = (best0_i2 != INT32_MAX) ? (best0_v2 * sc0) : -FLT_MAX;
                smem.red.idx2[warp][t0] = best0_i2;
            }
        }
        if (t1 < B) {
            smem.red.val[warp][t1] = (best1_i1 != INT32_MAX) ? (best1_v1 * sc1) : -FLT_MAX;
            smem.red.idx[warp][t1] = best1_i1;
            if constexpr (TOP2_OUT) {
                smem.red.val2[warp][t1] = (best1_i2 != INT32_MAX) ? (best1_v2 * sc1) : -FLT_MAX;
                smem.red.idx2[warp][t1] = best1_i2;
            }
        }
    }
    __syncthreads();

    if (tid < B) {
        float   fv1 = -FLT_MAX, fv2 = -FLT_MAX;
        int32_t fi1 = INT32_MAX, fi2 = INT32_MAX;
        #pragma unroll
        for (uint32_t w = 0u; w < 4u; ++w) {
            if constexpr (TOP2_OUT) {
                mtp_q2_top2_insert(fv1, fi1, fv2, fi2, smem.red.val[w][tid],  smem.red.idx[w][tid]);
                mtp_q2_top2_insert(fv1, fi1, fv2, fi2, smem.red.val2[w][tid], smem.red.idx2[w][tid]);
            } else if (mtp_q2_better(smem.red.val[w][tid], smem.red.idx[w][tid], fv1, fi1)) {
                fv1 = smem.red.val[w][tid];
                fi1 = smem.red.idx[w][tid];
            }
        }
        const uint32_t stride_parts = TOP2_OUT ? (gridDim.x * 2u) : gridDim.x;
        if constexpr (TOP2_OUT) {
            d_part_val[(uint64_t)tid * stride_parts + blockIdx.x * 2u + 0u] = fv1;
            d_part_idx[(uint64_t)tid * stride_parts + blockIdx.x * 2u + 0u] = fi1;
            d_part_val[(uint64_t)tid * stride_parts + blockIdx.x * 2u + 1u] = fv2;
            d_part_idx[(uint64_t)tid * stride_parts + blockIdx.x * 2u + 1u] = fi2;
        } else {
            d_part_val[(uint64_t)tid * stride_parts + blockIdx.x] = fv1;
            d_part_idx[(uint64_t)tid * stride_parts + blockIdx.x] = fi1;
        }
    }
}

/* Wave 22B: Multi-CTA Split-K Exact Top-64 MXFP8/BF16 Rescore for Q2 MTP Draft Head.
 * Replaces 1-CTA-per-slot (4-8 CTAs, 61-122 us) with 3 PDL-chained micro-kernels saturating
 * up to 48 SMs (~15-20 us across B=1..8, 100% bit-exact, zero extra dynamic VRAM):
 *   1. mtp_q2_topk_select_kernel<<<B, 256>>> (~2 us): exact O(1) 32-bin histogram Top-64 selector.
 *   2. mtp_q2_topk_rescore_split_kernel<<<(R_SPLITS, B), 256>>> (~12-16 us): stages X[b] in SMEM,
 *      rescores K_TOP rows in parallel using SM121 native e4m3x4_to_bf16x2x2_sm121 FMA.
 *   3. mtp_q2_rescore_finalize_kernel<<<B, 32>>> (~1.5 us): exact tie-breaking reduction across splits. */
static constexpr uint32_t MTP_Q2_RESCORE_MAX_SPLITS = 8u;
static constexpr uint32_t MTP_Q2_RESCORE_K_TOP      = 64u;
static __device__ int32_t  g_mtp_q2_top_ids[M5MtpModule::MAX_BATCH_SPEC][MTP_Q2_RESCORE_K_TOP];
static __device__ uint32_t g_mtp_q2_ntop[M5MtpModule::MAX_BATCH_SPEC];
static __device__ float    g_mtp_q2_rescore_val[M5MtpModule::MAX_BATCH_SPEC][MTP_Q2_RESCORE_MAX_SPLITS];
static __device__ int32_t  g_mtp_q2_rescore_idx[M5MtpModule::MAX_BATCH_SPEC][MTP_Q2_RESCORE_MAX_SPLITS];

template <uint32_t K_TOP = MTP_Q2_RESCORE_K_TOP>
static __global__ void __launch_bounds__(256) mtp_q2_topk_select_kernel(
    const float* __restrict__ d_part_val,
    const int32_t* __restrict__ d_part_idx,
    uint32_t num_parts,
    uint32_t V_limit)
{
    constexpr uint32_t MAX_P = 576u;
    __shared__ float    s_val[MAX_P];
    __shared__ int32_t  s_idx[MAX_P];
    __shared__ uint32_t s_hist[32];
    __shared__ float    s_wval[8];
    __shared__ uint32_t s_cutoff_bin;
    __shared__ uint32_t s_ntop;

    const uint32_t b       = blockIdx.x;
    const uint32_t tid     = threadIdx.x;
    const uint32_t warp    = tid >> 5;
    const uint32_t lane    = tid & 31u;
    const uint32_t n_parts = (num_parts < MAX_P) ? num_parts : MAX_P;

    const float*   pv = d_part_val + (uint64_t)b * num_parts;
    const int32_t* pi = d_part_idx + (uint64_t)b * num_parts;

    m5_pdl_wait();

    float lmax = -FLT_MAX;
    for (uint32_t p = tid; p < n_parts; p += 256u) {
        const float   v = m5_pdl_ld_f32(pv + p);
        const int32_t i = m5_pdl_ld_i32(pi + p);
        if (i >= 0 && (uint32_t)i < V_limit && isfinite(v)) {
            s_val[p] = v;
            s_idx[p] = i;
            lmax = fmaxf(lmax, v);
        } else {
            s_val[p] = -FLT_MAX;
            s_idx[p] = INT32_MAX;
        }
    }
    if (tid < 32u) s_hist[tid] = 0u;
    lmax = warp_max(lmax);
    if (lane == 0u) s_wval[warp] = lmax;
    __syncthreads();

    if (tid == 0u) {
        float m = -FLT_MAX;
        #pragma unroll
        for (int w = 0; w < 8; ++w) m = fmaxf(m, s_wval[w]);
        s_wval[0] = m;
        s_ntop    = 0u;
    }
    __syncthreads();
    const float q2_max = s_wval[0];

    if (isfinite(q2_max)) {
        for (uint32_t p = tid; p < n_parts; p += 256u) {
            if (s_idx[p] != INT32_MAX) {
                const float diff = fmaxf(0.0f, q2_max - s_val[p]);
                const int   bi   = __float2int_rd(diff * 4.0f);
                const uint32_t bin = (bi < 0) ? 0u : ((bi >= 31) ? 31u : (uint32_t)bi);
                atomicAdd(&s_hist[bin], 1u);
            }
        }
    }
    __syncthreads();

    if (tid == 0u) {
        uint32_t cum = 0u;
        uint32_t cut = 32u;
        for (uint32_t bi = 0u; bi < 32u; ++bi) {
            if (cum + s_hist[bi] > K_TOP) {
                cut = bi;
                break;
            }
            cum += s_hist[bi];
        }
        s_cutoff_bin = cut;
    }
    __syncthreads();

    const uint32_t cut_bin = s_cutoff_bin;
    if (isfinite(q2_max)) {
        for (uint32_t p = tid; p < n_parts; p += 256u) {
            if (s_idx[p] != INT32_MAX) {
                const float diff = fmaxf(0.0f, q2_max - s_val[p]);
                const int   bi   = __float2int_rd(diff * 4.0f);
                const uint32_t bin = (bi < 0) ? 0u : ((bi >= 31) ? 31u : (uint32_t)bi);
                if (bin < cut_bin) {
                    const uint32_t dst = atomicAdd(&s_ntop, 1u);
                    if (dst < K_TOP) g_mtp_q2_top_ids[b][dst] = s_idx[p];
                }
            }
        }
    }
    __syncthreads();

    if (isfinite(q2_max) && cut_bin < 32u && s_ntop < K_TOP) {
        for (uint32_t p = tid; p < n_parts; p += 256u) {
            if (s_idx[p] != INT32_MAX) {
                const float diff = fmaxf(0.0f, q2_max - s_val[p]);
                const int   bi   = __float2int_rd(diff * 4.0f);
                const uint32_t bin = (bi < 0) ? 0u : ((bi >= 31) ? 31u : (uint32_t)bi);
                if (bin == cut_bin) {
                    const uint32_t dst = atomicAdd(&s_ntop, 1u);
                    if (dst < K_TOP) g_mtp_q2_top_ids[b][dst] = s_idx[p];
                }
            }
        }
    }
    __syncthreads();

    m5_pdl_launch_dependents();
    if (tid == 0u) {
        g_mtp_q2_ntop[b] = (s_ntop < K_TOP) ? s_ntop : K_TOP;
    }
}

template <bool IS_MXFP8, bool USE_SMEM_X>
static __global__ void __launch_bounds__(256) mtp_q2_topk_rescore_split_kernel(
    const __nv_bfloat16* __restrict__ X,
    const void* __restrict__ W_data,
    const uint8_t* __restrict__ W_scale,
    uint32_t H,
    uint32_t r_splits,
    int32_t* __restrict__ d_out_tokens)
{
    __shared__ __align__(16) uint4 s_x[USE_SMEM_X ? 512 : 1]; /* up to H=4096 BF16 = 8 KiB */
    __shared__ float   s_wval[8];
    __shared__ int32_t s_wpos[8];

    const uint32_t split = blockIdx.x;
    const uint32_t b     = blockIdx.y;
    const uint32_t tid   = threadIdx.x;
    const uint32_t warp  = tid >> 5;
    const uint32_t lane  = tid & 31u;

    const __nv_bfloat16* x_row = X + (uint64_t)b * H;
    if constexpr (USE_SMEM_X) {
        /* Pre-ACQBULK load of X[b] (already produced before Q2 argmax, overlaps topk_select!). */
        const uint32_t n_u4 = H >> 3;
        const uint4*   xv   = reinterpret_cast<const uint4*>(x_row);
        for (uint32_t i = tid; i < n_u4; i += 256u) {
            s_x[i] = mtp_ld_nc_128b(xv + i);
        }
    }

    m5_pdl_wait();
    if constexpr (USE_SMEM_X) __syncthreads();

    const uint32_t n_top   = m5_pdl_ld_u32(&g_mtp_q2_ntop[b]);
    const uint64_t l2_pol  = l2_evict_first_policy();
    const uint32_t stride_c = r_splits * 8u;

    float   best_v = -FLT_MAX;
    int32_t best_i = INT32_MAX;

    for (uint32_t ci = split * 8u + warp; ci < n_top; ci += stride_c) {
        const int32_t row = m5_pdl_ld_i32(&g_mtp_q2_top_ids[b][ci]);
        float acc = 0.0f;
        if constexpr (IS_MXFP8) {
            const uint32_t n_blk32 = H >> 5;
            const uint8_t* wp = reinterpret_cast<const uint8_t*>(W_data) + (uint64_t)row * H;
            const uint8_t* sp = W_scale + (uint64_t)row * n_blk32;
            const uint4*   xp = reinterpret_cast<const uint4*>(x_row);
            for (uint32_t blk = lane; blk < n_blk32; blk += 32u) {
                uint4 wa, wb;
                ld_evict_first_256b_u8(wp + (blk << 5), l2_pol, wa, wb);
                const float sc = ue8m0_to_f32(sp[blk]);
                const uint32_t xbase = blk << 2;
                uint4 x0, x1, x2, x3;
                if constexpr (USE_SMEM_X) {
                    x0 = s_x[xbase + 0u];
                    x1 = s_x[xbase + 1u];
                    x2 = s_x[xbase + 2u];
                    x3 = s_x[xbase + 3u];
                } else {
                    x0 = mtp_ld_nc_128b(xp + xbase + 0u);
                    x1 = mtp_ld_nc_128b(xp + xbase + 1u);
                    x2 = mtp_ld_nc_128b(xp + xbase + 2u);
                    x3 = mtp_ld_nc_128b(xp + xbase + 3u);
                }
                float d = 0.0f;
                d = m5_e4m3x16_bf16x16_fma(d, wa, x0, x1);
                d = m5_e4m3x16_bf16x16_fma(d, wb, x2, x3);
                acc = fmaf(d, sc, acc);
            }
        } else {
            const uint4* wp = reinterpret_cast<const uint4*>(
                reinterpret_cast<const __nv_bfloat16*>(W_data) + (uint64_t)row * H);
            const uint4* xp = reinterpret_cast<const uint4*>(x_row);
            const uint32_t n_u4 = H >> 3;
            for (uint32_t i = lane; i < n_u4; i += 32u) {
                const uint4 wv = ld_evict_first_u4(wp + i, l2_pol);
                const uint4 xv = USE_SMEM_X ? s_x[i] : mtp_ld_nc_128b(xp + i);
                acc = fmaf(bf16x2_lo_f32(wv.x), bf16x2_lo_f32(xv.x), acc);
                acc = fmaf(bf16x2_hi_f32(wv.x), bf16x2_hi_f32(xv.x), acc);
                acc = fmaf(bf16x2_lo_f32(wv.y), bf16x2_lo_f32(xv.y), acc);
                acc = fmaf(bf16x2_hi_f32(wv.y), bf16x2_hi_f32(xv.y), acc);
                acc = fmaf(bf16x2_lo_f32(wv.z), bf16x2_lo_f32(xv.z), acc);
                acc = fmaf(bf16x2_hi_f32(wv.z), bf16x2_hi_f32(xv.z), acc);
                acc = fmaf(bf16x2_lo_f32(wv.w), bf16x2_lo_f32(xv.w), acc);
                acc = fmaf(bf16x2_hi_f32(wv.w), bf16x2_hi_f32(xv.w), acc);
            }
        }
        acc = warp_sum(acc);
        if (lane == 0u && !isnan(acc) && mtp_q2_better(acc, row, best_v, best_i)) {
            best_v = acc;
            best_i = row;
        }
    }

    if (lane == 0u) {
        s_wval[warp] = best_v;
        s_wpos[warp] = best_i;
    }
    __syncthreads();

    m5_pdl_launch_dependents();

    if (warp == 0u) {
        float   v = (lane < 8u) ? s_wval[lane] : -FLT_MAX;
        int32_t i = (lane < 8u) ? s_wpos[lane] : INT32_MAX;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float   ov = __shfl_xor_sync(0xffffffffu, v, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, i, off);
            if (mtp_q2_better(ov, oi, v, i)) { v = ov; i = oi; }
        }
        if (lane == 0u) {
            if (r_splits <= 1u) {
                d_out_tokens[b] = (i == INT32_MAX) ? 0 : i;
            } else {
                g_mtp_q2_rescore_val[b][split] = v;
                g_mtp_q2_rescore_idx[b][split] = i;
            }
        }
    }
}

static __global__ void __launch_bounds__(32) mtp_q2_rescore_finalize_kernel(
    uint32_t r_splits,
    int32_t* __restrict__ d_out_tokens)
{
    const uint32_t b    = blockIdx.x;
    const uint32_t lane = threadIdx.x;
    m5_pdl_wait();
    float   v = (lane < r_splits) ? m5_pdl_ld_f32(&g_mtp_q2_rescore_val[b][lane]) : -FLT_MAX;
    int32_t i = (lane < r_splits) ? m5_pdl_ld_i32(&g_mtp_q2_rescore_idx[b][lane]) : INT32_MAX;
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        const float   ov = __shfl_xor_sync(0xffffffffu, v, off);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, i, off);
        if (mtp_q2_better(ov, oi, v, i)) { v = ov; i = oi; }
    }
    m5_pdl_launch_dependents();
    if (lane == 0u) {
        d_out_tokens[b] = (i == INT32_MAX) ? 0 : i;
    }
}

/* Wave 22B: Ultra-fast BF16 DSA indexer projections eliminating k_linear_bf16_tm stalls:
 *   - mtp_idx_w_proj_bf16_kernel: dim3(rows, B) x 256 threads (~2 us vs 26 us + 280 us MoE stall!).
 *   - mtp_idx_k_proj_bf16_kernel<B_MAX>: dim3((rows+1)/2) x 64 threads, stages X[0..B-1] in SMEM
 *     and streams W[128, 3072] ONCE across all B tokens (~4 us vs 21 us in draft & KV refresh!). */
static __global__ void __launch_bounds__(256) mtp_idx_w_proj_bf16_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    __nv_bfloat16* __restrict__ Y,
    uint32_t rows, uint32_t cols)
{
    const uint32_t r     = blockIdx.x;
    const uint32_t b     = blockIdx.y;
    const uint32_t tid   = threadIdx.x;
    const uint32_t tid2  = tid + 256u;
    const uint32_t vec_h = cols >> 3; /* <= 512 (384 for H=3072) */

    const uint4* wv = reinterpret_cast<const uint4*>(W + (uint64_t)r * cols);
    const uint4 w0 = (tid  < vec_h) ? mtp_ld_nc_128b(wv + tid)  : make_uint4(0u, 0u, 0u, 0u);
    const uint4 w1 = (tid2 < vec_h) ? mtp_ld_nc_128b(wv + tid2) : make_uint4(0u, 0u, 0u, 0u);

    m5_pdl_wait();

    const uint4* xv = reinterpret_cast<const uint4*>(X + (uint64_t)b * cols);
    float acc = 0.0f;
    auto dot_u4 = [](const uint4& a, const uint4& c, float s) -> float {
        s = fmaf(bf16x2_lo_f32(a.x), bf16x2_lo_f32(c.x), s);
        s = fmaf(bf16x2_hi_f32(a.x), bf16x2_hi_f32(c.x), s);
        s = fmaf(bf16x2_lo_f32(a.y), bf16x2_lo_f32(c.y), s);
        s = fmaf(bf16x2_hi_f32(a.y), bf16x2_hi_f32(c.y), s);
        s = fmaf(bf16x2_lo_f32(a.z), bf16x2_lo_f32(c.z), s);
        s = fmaf(bf16x2_hi_f32(a.z), bf16x2_hi_f32(c.z), s);
        s = fmaf(bf16x2_lo_f32(a.w), bf16x2_lo_f32(c.w), s);
        s = fmaf(bf16x2_hi_f32(a.w), bf16x2_hi_f32(c.w), s);
        return s;
    };
    if (tid  < vec_h) acc = dot_u4(w0, m5_pdl_ld_u4(xv + tid),  acc);
    if (tid2 < vec_h) acc = dot_u4(w1, m5_pdl_ld_u4(xv + tid2), acc);

    acc = warp_sum(acc);
    __shared__ float s_red[8];
    if ((tid & 31u) == 0u) s_red[tid >> 5] = acc;
    __syncthreads();

    m5_pdl_launch_dependents();
    if (tid == 0u) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_red[w];
        Y[(uint64_t)b * rows + r] = __float2bfloat16_rn(tot);
    }
}

template <uint32_t B_MAX>
static __global__ void __launch_bounds__(64, (B_MAX <= 4u ? 4 : 2)) mtp_idx_k_proj_bf16_kernel(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ W,
    __nv_bfloat16* __restrict__ Y,
    uint32_t B, uint32_t rows, uint32_t cols)
{
    __shared__ __align__(16) uint4 s_x[B_MAX][384]; /* up to H=3072 BF16 (6 KiB/slot) */

    const uint32_t tid   = threadIdx.x; /* 0..63 */
    const uint32_t warp  = tid >> 5;    /* 0..1 */
    const uint32_t lane  = tid & 31u;
    const uint32_t r     = blockIdx.x * 2u + warp;
    const uint32_t vec_h = cols >> 3;

    m5_pdl_wait();

    for (uint32_t b = 0u; b < B; ++b) {
        const uint4* xv = reinterpret_cast<const uint4*>(X + (uint64_t)b * cols);
        for (uint32_t i = tid; i < vec_h; i += 64u) {
            s_x[b][i] = m5_pdl_ld_u4(xv + i);
        }
    }
    __syncthreads();

    if (r < rows) {
        const uint4*   wv     = reinterpret_cast<const uint4*>(W + (uint64_t)r * cols);
        const uint64_t l2_pol = l2_evict_first_policy();
        float acc[B_MAX];
        #pragma unroll
        for (uint32_t b = 0u; b < B_MAX; ++b) acc[b] = 0.0f;

        for (uint32_t i = lane; i < vec_h; i += 32u) {
            const uint4 w4 = ld_evict_first_u4(wv + i, l2_pol);
            const float w0 = bf16x2_lo_f32(w4.x), w1 = bf16x2_hi_f32(w4.x);
            const float w2 = bf16x2_lo_f32(w4.y), w3 = bf16x2_hi_f32(w4.y);
            const float w4f = bf16x2_lo_f32(w4.z), w5 = bf16x2_hi_f32(w4.z);
            const float w6 = bf16x2_lo_f32(w4.w), w7 = bf16x2_hi_f32(w4.w);
            #pragma unroll
            for (uint32_t b = 0u; b < B_MAX; ++b) {
                if (b < B) {
                    const uint4 x4 = s_x[b][i];
                    float s = acc[b];
                    s = fmaf(w0,  bf16x2_lo_f32(x4.x), s);
                    s = fmaf(w1,  bf16x2_hi_f32(x4.x), s);
                    s = fmaf(w2,  bf16x2_lo_f32(x4.y), s);
                    s = fmaf(w3,  bf16x2_hi_f32(x4.y), s);
                    s = fmaf(w4f, bf16x2_lo_f32(x4.z), s);
                    s = fmaf(w5,  bf16x2_hi_f32(x4.z), s);
                    s = fmaf(w6,  bf16x2_lo_f32(x4.w), s);
                    s = fmaf(w7,  bf16x2_hi_f32(x4.w), s);
                    acc[b] = s;
                }
            }
        }
        m5_pdl_launch_dependents();
        #pragma unroll
        for (uint32_t b = 0u; b < B_MAX; ++b) {
            if (b < B) {
                const float tot = warp_sum(acc[b]);
                if (lane == 0u) Y[(uint64_t)b * rows + r] = __float2bfloat16_rn(tot);
            }
        }
    } else {
        m5_pdl_launch_dependents();
    }
}

/* ============================================================================
 * Wave 11 Track 11C: Fast SM121 256-bit NVFP4 MTP-Layer Dense Body Kernels
 *   - T == 1: 128 threads (8 half-warps = 16 rows/CTA -> 192..288 CTAs across
 *     48 GB10 SMs), 256-bit LDG.E.NA.ENL2.256 + 32-bit E4M3 scale loads,
 *     exact BF16 output with optional accumulate=true for shared_down_proj.
 *   - B in [2..8]: 64 threads (2 warps = 32 rows/CTA -> 96..144 CTAs across
 *     48 GB10 SMs), 256-bit W loads + double-buffered cp.async.ca.16 SMEM +
 *     SM121 BF16 HMMA m16n8k16 with optional accumulate=true.
 *   - All kernels are `static __global__` inside m5_mtp.cu (0 CALL.REL, STACK:0 LOCAL:0).
 * ============================================================================ */

template <bool ACCUMULATE, bool FUSE_RELU2 = false, bool USE_SMEM_X = true>
static __global__ void __launch_bounds__(128, 4) mtp_nvfp4_linear_t1_bf16_kernel(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W_packed,
    const uint8_t* __restrict__ W_scale,
    float scale2,
    __nv_bfloat16* __restrict__ Y,
    uint32_t rows, uint32_t cols,
    float relu2_clamp = 0.0f)
{
    __shared__ __align__(16) uint4 s_xb[USE_SMEM_X ? 768 : 1];

    const uint32_t hw         = threadIdx.x >> 4;  /* 0..7 half-warps per CTA (16 rows/CTA) */
    const uint32_t lane_g     = threadIdx.x & 15u; /* 0..15 lanes per half-warp */
    const uint32_t hw_mask    = ((threadIdx.x & 16u) == 0u) ? 0x0000FFFFu : 0xFFFF0000u;
    const uint32_t r0_first   = (blockIdx.x * 8u + hw) * 2u;
    const uint32_t row_stride = gridDim.x * 16u;

    const uint32_t half_cols = cols >> 1;
    const uint32_t n_blk16   = cols >> 4;
    const uint32_t n_blk64   = cols >> 6;
    const uint64_t l2_pol    = l2_evict_first_policy();
    const uint4*   xv        = reinterpret_cast<const uint4*>(X);

    /* Pre-ACQBULK cold 256-bit weight + packed scale prefetch for (r0_first, lane_g). */
    uint4    w0a{}, w0b{}, w1a{}, w1b{};
    uint32_t sc0_u = 0u, sc1_u = 0u;
    if (r0_first < rows && lane_g < n_blk64) {
        const uint8_t* w0_p = W_packed + (uint64_t)r0_first * half_cols + (lane_g << 5);
        const uint8_t* s0_p = W_scale  + (uint64_t)r0_first * n_blk16   + (lane_g << 2);
        m5_ld_evict_first_256b(w0_p, l2_pol, w0a, w0b);
        m5_ld_evict_first_256b(w0_p + half_cols, l2_pol, w1a, w1b);
        sc0_u = mtp_ld_evict_first_u32(s0_p, l2_pol);
        sc1_u = mtp_ld_evict_first_u32(s0_p + n_blk16, l2_pol);
    }

    m5_pdl_wait_fenced((uint32_t)(cols == 0xFFFFFFFFu));

    if constexpr (USE_SMEM_X) {
        const uint32_t n_u4 = cols >> 3;
        for (uint32_t i = threadIdx.x; i < n_u4; i += 128u) {
            const uint32_t b64 = i >> 3;
            const uint32_t j8  = i & 7u;
            s_xb[(b64 << 3) | (j8 ^ (b64 & 7u))] = m5_pdl_ld_u4(xv + i);
        }
        __syncthreads();
    }

    const float inv_c = (FUSE_RELU2 && relu2_clamp > 0.0f) ? fast_rcp_f32(relu2_clamp) : 0.0f;

    for (uint32_t r0 = r0_first; r0 < rows; r0 += row_stride) {
        const uint8_t* w0_row = W_packed + (uint64_t)r0 * half_cols;
        const uint8_t* s0_row = W_scale  + (uint64_t)r0 * n_blk16;
        const uint32_t r0_nxt = r0 + row_stride;

        float acc0 = 0.0f;
        float acc1 = 0.0f;
        for (uint32_t blk = lane_g; blk < n_blk64; blk += 16u) {
            const uint4    cw0a = w0a, cw0b = w0b, cw1a = w1a, cw1b = w1b;
            const uint32_t csc0 = sc0_u, csc1 = sc1_u;
            const uint32_t blk_nxt = blk + 16u;
            if (blk_nxt < n_blk64) {
                const uint8_t* w0_p = w0_row + (blk_nxt << 5);
                const uint8_t* s0_p = s0_row + (blk_nxt << 2);
                m5_ld_evict_first_256b(w0_p, l2_pol, w0a, w0b);
                m5_ld_evict_first_256b(w0_p + half_cols, l2_pol, w1a, w1b);
                sc0_u = mtp_ld_evict_first_u32(s0_p, l2_pol);
                sc1_u = mtp_ld_evict_first_u32(s0_p + n_blk16, l2_pol);
            } else if (r0_nxt < rows) {
                const uint8_t* w0_p = W_packed + (uint64_t)r0_nxt * half_cols + (lane_g << 5);
                const uint8_t* s0_p = W_scale  + (uint64_t)r0_nxt * n_blk16   + (lane_g << 2);
                m5_ld_evict_first_256b(w0_p, l2_pol, w0a, w0b);
                m5_ld_evict_first_256b(w0_p + half_cols, l2_pol, w1a, w1b);
                sc0_u = mtp_ld_evict_first_u32(s0_p, l2_pol);
                sc1_u = mtp_ld_evict_first_u32(s0_p + n_blk16, l2_pol);
            }

            const float2 sc0_lo = fp8x2_to_f32x2((uint16_t)(csc0 & 0xFFFFu));
            const float2 sc1_lo = fp8x2_to_f32x2((uint16_t)(csc1 & 0xFFFFu));
            const float2 sc0_hi = fp8x2_to_f32x2((uint16_t)(csc0 >> 16));
            const float2 sc1_hi = fp8x2_to_f32x2((uint16_t)(csc1 >> 16));
            float d0, d1;
            if constexpr (USE_SMEM_X) {
                const uint32_t base = blk << 3;
                const uint32_t sw   = blk & 7u;
                mtp_fp4_blk16_2row_f32(cw0a.x, cw0a.y, cw1a.x, cw1a.y, s_xb[base | (0u ^ sw)], s_xb[base | (1u ^ sw)], d0, d1);
                acc0 = fmaf(d0, sc0_lo.x, acc0); acc1 = fmaf(d1, sc1_lo.x, acc1);
                mtp_fp4_blk16_2row_f32(cw0a.z, cw0a.w, cw1a.z, cw1a.w, s_xb[base | (2u ^ sw)], s_xb[base | (3u ^ sw)], d0, d1);
                acc0 = fmaf(d0, sc0_lo.y, acc0); acc1 = fmaf(d1, sc1_lo.y, acc1);
                mtp_fp4_blk16_2row_f32(cw0b.x, cw0b.y, cw1b.x, cw1b.y, s_xb[base | (4u ^ sw)], s_xb[base | (5u ^ sw)], d0, d1);
                acc0 = fmaf(d0, sc0_hi.x, acc0); acc1 = fmaf(d1, sc1_hi.x, acc1);
                mtp_fp4_blk16_2row_f32(cw0b.z, cw0b.w, cw1b.z, cw1b.w, s_xb[base | (6u ^ sw)], s_xb[base | (7u ^ sw)], d0, d1);
                acc0 = fmaf(d0, sc0_hi.y, acc0); acc1 = fmaf(d1, sc1_hi.y, acc1);
            } else {
                const uint4* xb = xv + (blk << 3);
                mtp_fp4_blk16_2row_f32(cw0a.x, cw0a.y, cw1a.x, cw1a.y, m5_pdl_ld_u4(xb + 0), m5_pdl_ld_u4(xb + 1), d0, d1);
                acc0 = fmaf(d0, sc0_lo.x, acc0); acc1 = fmaf(d1, sc1_lo.x, acc1);
                mtp_fp4_blk16_2row_f32(cw0a.z, cw0a.w, cw1a.z, cw1a.w, m5_pdl_ld_u4(xb + 2), m5_pdl_ld_u4(xb + 3), d0, d1);
                acc0 = fmaf(d0, sc0_lo.y, acc0); acc1 = fmaf(d1, sc1_lo.y, acc1);
                mtp_fp4_blk16_2row_f32(cw0b.x, cw0b.y, cw1b.x, cw1b.y, m5_pdl_ld_u4(xb + 4), m5_pdl_ld_u4(xb + 5), d0, d1);
                acc0 = fmaf(d0, sc0_hi.x, acc0); acc1 = fmaf(d1, sc1_hi.x, acc1);
                mtp_fp4_blk16_2row_f32(cw0b.z, cw0b.w, cw1b.z, cw1b.w, m5_pdl_ld_u4(xb + 6), m5_pdl_ld_u4(xb + 7), d0, d1);
                acc0 = fmaf(d0, sc0_hi.y, acc0); acc1 = fmaf(d1, sc1_hi.y, acc1);
            }
        }

        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            acc0 += __shfl_xor_sync(hw_mask, acc0, off);
            acc1 += __shfl_xor_sync(hw_mask, acc1, off);
        }
        if (lane_g == 0u) {
            float v0 = acc0 * scale2;
            float v1 = acc1 * scale2;
            if constexpr (ACCUMULATE) {
                v0 += __bfloat162float(m5_pdl_ld_bf16(Y + r0));
                v1 += __bfloat162float(m5_pdl_ld_bf16(Y + r0 + 1u));
            }
            if constexpr (FUSE_RELU2) {
                v0 = mtp_dev_clamped_relu2_epilogue(__bfloat162float(__float2bfloat16_rn(v0)), relu2_clamp, inv_c);
                v1 = mtp_dev_clamped_relu2_epilogue(__bfloat162float(__float2bfloat16_rn(v1)), relu2_clamp, inv_c);
            }
            Y[r0]      = __float2bfloat16_rn(v0);
            Y[r0 + 1u] = __float2bfloat16_rn(v1);
        }
    }

    m5_pdl_launch_dependents();
}

namespace {

__device__ __forceinline__ float mtp_fast_rcp_f32(float x) {
    float r;
    asm("rcp.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    r = fmaf(fmaf(-x, r, 1.0f), r, r);
    return r;
}

__device__ __forceinline__ float mtp_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float mtp_warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

__device__ __forceinline__ uint8_t mtp_f32_to_e4m3_rn(float v) {
    v = fminf(fmaxf(v, -448.0f), 448.0f);
    uint8_t c = (uint8_t)__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3);
    if ((c & 0x7Fu) == 0x7Fu) c = (uint8_t)((c & 0x80u) | 0x7Eu);
    return c;
}

/* Convert positive power-of-2 (or general positive) FP32 scale to OCP UE8M0 byte.
 * Exact bit-for-bit `(float_bits(s) >> 23) & 0xFF` for power-of-2 qscale_weight. */
__device__ __forceinline__ uint8_t mtp_f32_to_ue8m0_exact(float s) {
    const uint32_t bits = __float_as_uint(s);
    if ((bits & 0x80000000u) != 0u || (bits & 0x7FFFFFFFu) == 0u) return 255u;
    const uint32_t exp = (bits >> 23) & 0xFFu;
    if (exp == 255u) return 255u;
    if (exp == 0u)   return 0u;
    const uint32_t man = bits & 0x007FFFFFu;
    uint32_t e = exp + ((man >= 0x00400000u) ? 1u : 0u);
    if (e > 254u) e = 254u;
    return (uint8_t)e;
}

/* Exact reciprocal 1 / ue8m0_to_f32(e8m0) via exponent bit flip (0 divisions, 0 CALL.REL). */
__device__ __forceinline__ float mtp_ue8m0_inv_f32(uint8_t e8m0) {
    if (e8m0 == 255u) return 0.0f;
    if (e8m0 == 0u)   return 1.7014118346046923e+38f; /* 2^+127 */
    if (e8m0 == 254u) return 5.877471754111438e-39f;  /* 2^-127 */
    return __uint_as_float((uint32_t)(254u - e8m0) << 23);
}

/* Quantize BF16 [rows, cols] -> MXFP8 E4M3 [rows, cols] + UE8M0 [rows, cols/32].
 * 1 warp (32 lanes) = 1 MXFP8 block of 32 elements.
 * scale_mode: 0 = dynamic block-32 amax, 1 = per-block32 F32 qscale_weight,
 *             2 = per-row F32 qscale_weight, 3 = per-tensor F32 qscale_weight,
 *             4 = per-block32 U8 UE8M0. */
__global__ void mtp_quantize_bf16_to_mxfp8_kernel(
    const __nv_bfloat16* __restrict__ src_bf16,
    const float* __restrict__ qscale_f32,
    const uint8_t* __restrict__ qscale_u8,
    uint8_t* __restrict__ dst_e4m3,
    uint8_t* __restrict__ dst_scale,
    uint32_t rows, uint32_t n_blocks,
    uint32_t scale_mode)
{
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t row     = blockIdx.y;
    const uint32_t blk     = blockIdx.x * 4u + warp_id;
    if (row >= rows || blk >= n_blocks) return;

    const uint64_t bid  = (uint64_t)row * n_blocks + blk;
    const uint64_t base = bid << 5;
    const float w = __bfloat162float(src_bf16[base + lane]);

    uint8_t e8m0 = 255u;
    if (scale_mode == 0u) {
        const float amax = mtp_warp_max(fabsf(w));
        if (amax > 0.0f) {
            const float need = amax * (1.0f / 448.0f);
            const uint32_t bits = __float_as_uint(fmaxf(need, 1.1754943508222875e-38f));
            uint32_t e = (bits >> 23) & 0xFFu;
            if ((bits & 0x007FFFFFu) != 0u && e < 254u) ++e;
            if (e > 254u) e = 254u;
            e8m0 = (uint8_t)e;
        }
    } else if (scale_mode == 1u) {
        e8m0 = mtp_f32_to_ue8m0_exact(qscale_f32[bid]);
    } else if (scale_mode == 2u) {
        e8m0 = mtp_f32_to_ue8m0_exact(qscale_f32[row]);
    } else if (scale_mode == 3u) {
        e8m0 = mtp_f32_to_ue8m0_exact(qscale_f32[0]);
    } else {
        e8m0 = qscale_u8[bid];
    }

    const float inv_s = mtp_ue8m0_inv_f32(e8m0);
    dst_e4m3[base + lane] = mtp_f32_to_e4m3_rn(w * inv_s);
    if (lane == 0u) dst_scale[bid] = e8m0;
}

/* ============================================================================
 * 1. Contiguous BF16 / Group-32 FP8 KV & DSA Indexer Key Cache Write
 * ============================================================================ */

__device__ __forceinline__ void mtp_write_kv_vec(
    const __nv_bfloat16* __restrict__ src,
    void* __restrict__ dst_pool,
    float* __restrict__ scale_pool,
    uint64_t slot_elem_offset,
    uint64_t slot_scale_offset,
    uint32_t dim,
    bool is_fp8)
{
    if (!is_fp8) {
        __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(dst_pool) + slot_elem_offset;
        if (((dim & 7u) == 0u) && ((((uintptr_t)src | (uintptr_t)dst) & 15u) == 0u)) {
            const uint32_t vdim = dim >> 3;
            const uint4* sv = reinterpret_cast<const uint4*>(src);
            uint4*       dv = reinterpret_cast<uint4*>(dst);
            for (uint32_t i = threadIdx.x; i < vdim; i += blockDim.x) {
                dv[i] = m5_pdl_ld_u4(sv + i);
            }
        } else {
            for (uint32_t d = threadIdx.x; d < dim; d += blockDim.x) {
                dst[d] = m5_pdl_ld_bf16(src + d);
            }
        }
    } else {
        /* Group-32 FP8 E4M3 quantization: 1 warp per 32 dims (matches kernels_attn.cu::write_kv_vec) */
        uint8_t* dst = reinterpret_cast<uint8_t*>(dst_pool) + slot_elem_offset;
        float*   sc  = scale_pool + slot_scale_offset;
        const uint32_t lane     = threadIdx.x & 31u;
        const uint32_t warp     = threadIdx.x >> 5;
        const uint32_t n_groups = dim >> 5;
        const uint32_t n_warps  = blockDim.x >> 5;
        for (uint32_t g = warp; g < n_groups; g += n_warps) {
            const uint32_t d     = (g << 5) + lane;
            const float    v     = __bfloat162float(m5_pdl_ld_bf16(src + d));
            const float    amax  = warp_max(fabsf(v));
            const float    s     = (amax > 0.0f) ? (amax * (1.0f / 448.0f)) : 1.0f;
            const float    inv_s = (amax > 0.0f) ? (448.0f * fast_rcp_f32(amax)) : 1.0f;
            if (lane == 0u) sc[g] = s;
            dst[d] = dev_float_to_e4m3_rn(v * inv_s);
        }
    }
}

/* Single-CTA (256 threads) graph-safe KV + optional DSA Indexer K write at (lane, base_rel_pos + depth_off).
 * Supports BF16 or Group-32 FP8 E4M3 + FP32 scale for both KV and Indexer K. */
__global__ void __launch_bounds__(256) mtp_kv_write_devpos_kernel(
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ v_in,
    const __nv_bfloat16* __restrict__ idx_k_in,
    void* __restrict__ k_cache,
    void* __restrict__ v_cache,
    float* __restrict__ k_scale_cache,
    float* __restrict__ v_scale_cache,
    void* __restrict__ idx_k_cache,
    float* __restrict__ idx_k_scale,
    const uint32_t* __restrict__ d_mtp_meta,
    uint32_t depth_off, uint32_t max_ctx, uint32_t D, uint32_t idx_dim,
    bool kv_fp8, bool idx_fp8)
{
    const uint32_t lane_id = d_mtp_meta[0];
    const uint32_t rel_pos = d_mtp_meta[1] + depth_off;
    if (rel_pos >= max_ctx) return;

    const uint64_t slot_idx  = (uint64_t)lane_id * max_ctx + rel_pos;
    const uint64_t elem_off  = slot_idx * D;
    const uint64_t scale_off = slot_idx * (D >> 5);

    m5_pdl_wait();

    mtp_write_kv_vec(k_in, k_cache, k_scale_cache, elem_off, scale_off, D, kv_fp8);
    m5_pdl_launch_dependents();
    mtp_write_kv_vec(v_in, v_cache, v_scale_cache, elem_off, scale_off, D, kv_fp8);

    if (idx_k_in != nullptr && idx_k_cache != nullptr && idx_dim > 0u) {
        const uint64_t idx_elem_off  = slot_idx * idx_dim;
        const uint64_t idx_scale_off = slot_idx * (idx_dim >> 5);
        mtp_write_kv_vec(idx_k_in, idx_k_cache, idx_k_scale, idx_elem_off, idx_scale_off, idx_dim, idx_fp8);
    }
}

/* Track 7A: Batched (M CTAs x 256 threads) MTP KV + optional DSA Indexer K cache write.
 * Uses the exact same mtp_write_kv_vec helper as mtp_kv_write_devpos_kernel so prefill history,
 * true-trunk verify refresh, and AR decode produce bit-identical BF16 KV & Group-32 FP8 idx_k. */
__global__ void __launch_bounds__(256) mtp_kv_write_batch_kernel(
    const __nv_bfloat16* __restrict__ k_base,
    uint32_t k_stride,
    const __nv_bfloat16* __restrict__ v_base,
    uint32_t v_stride,
    const __nv_bfloat16* __restrict__ idx_k_base,
    void* __restrict__ k_cache,
    void* __restrict__ v_cache,
    float* __restrict__ k_scale_cache,
    float* __restrict__ v_scale_cache,
    void* __restrict__ idx_k_cache,
    float* __restrict__ idx_k_scale,
    const uint32_t* __restrict__ d_lanes,
    const uint32_t* __restrict__ d_rel_pos,
    uint32_t fixed_lane,
    uint32_t base_rel_pos,
    uint32_t M,
    uint32_t max_ctx,
    uint32_t D,
    uint32_t idx_dim,
    bool kv_fp8,
    bool idx_fp8)
{
    const uint32_t m = blockIdx.x;
    if (m >= M) return;

    const uint32_t lane_id = (d_lanes != nullptr) ? d_lanes[m] : fixed_lane;
    const uint32_t rel_pos = (d_rel_pos != nullptr) ? d_rel_pos[m] : (base_rel_pos + m);
    if (rel_pos >= max_ctx) return;

    const uint64_t slot_idx  = (uint64_t)lane_id * max_ctx + rel_pos;
    const uint64_t elem_off  = slot_idx * D;
    const uint64_t scale_off = slot_idx * (D >> 5);

    m5_pdl_wait();

    mtp_write_kv_vec(k_base + (size_t)m * k_stride, k_cache, k_scale_cache, elem_off, scale_off, D, kv_fp8);
    m5_pdl_launch_dependents();
    mtp_write_kv_vec(v_base + (size_t)m * v_stride, v_cache, v_scale_cache, elem_off, scale_off, D, kv_fp8);

    if (idx_k_base != nullptr && idx_k_cache != nullptr && idx_dim > 0u) {
        const uint64_t idx_elem_off  = slot_idx * idx_dim;
        const uint64_t idx_scale_off = slot_idx * (idx_dim >> 5);
        mtp_write_kv_vec(idx_k_base + (size_t)m * idx_dim, idx_k_cache, idx_k_scale,
                         idx_elem_off, idx_scale_off, idx_dim, idx_fp8);
    }
}

/* ============================================================================
 * 2. Native Group-32 FP8 DSA Lightning Indexer Scoring & Multi-CTA Exact
 *    3-Pass Radix Top-K (11+11+10 bits) on Contiguous MTP VmmSlab Cache
 * ============================================================================ */

__device__ __forceinline__ uint32_t mtp_sdsa_float_to_key(float v) {
    const uint32_t bits = __float_as_uint(v);
    return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

struct MtpSdsaTopkMeta {
    uint32_t bin0;
    uint32_t bin1;
    uint32_t n_gt0;
    uint32_t rem0;
    uint32_t n_gt1;
    uint32_t rem1;
    uint32_t kth_key;
    uint32_t base_gt2;
    uint32_t base_eq;
    uint32_t eq_total;
    uint32_t out_cnt;
    uint32_t gt2_cnt;
    uint32_t eq_cnt;
};

/* Wave 11 Track 11C: Deterministic ascending-index tie-overflow scan (256 threads = 8 warps),
 * matching Wave 9D-2's sdsa_emit_eq_lowest_index_cta in kernels_attn.cu.
 * Selects the exact `eq_need` lowest-index positions in [0, ctx_len) with
 * mtp_sdsa_float_to_key(scores[i]) == kth_key. Caller MUST invoke uniformly across
 * all 256 threads of one CTA; `s_warp_cnt` has >= 8 entries. */
__device__ __forceinline__ void mtp_sdsa_emit_eq_lowest_index_cta(
    const float* __restrict__ scores,
    uint32_t ctx_len,
    uint32_t kth_key,
    uint32_t eq_need,
    int32_t* __restrict__ dst_eq,
    uint32_t* __restrict__ s_warp_cnt)
{
    const uint32_t tid     = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane    = tid & 31u;
    const uint32_t lt_mask = (1u << lane) - 1u;

    uint32_t emitted = 0u;
    for (uint32_t tile_base = 0u; tile_base < ctx_len && emitted < eq_need; tile_base += 256u) {
        const uint32_t idx   = tile_base + tid;
        const bool     match = (idx < ctx_len) && (mtp_sdsa_float_to_key(m5_pdl_ld_f32(scores + idx)) == kth_key);
        const uint32_t bmask = __ballot_sync(0xFFFFFFFFu, match);
        if (lane == 0u) {
            s_warp_cnt[warp_id] = (uint32_t)__popc(bmask);
        }
        __syncthreads();

        uint32_t warp_off   = 0u;
        uint32_t tile_total = 0u;
        #pragma unroll
        for (uint32_t w = 0u; w < 8u; ++w) {
            const uint32_t c = s_warp_cnt[w];
            if (w < warp_id) warp_off += c;
            tile_total += c;
        }
        if (match) {
            const uint32_t lane_off = (uint32_t)__popc(bmask & lt_mask);
            const uint32_t rank     = emitted + warp_off + lane_off;
            if (rank < eq_need) {
                dst_eq[rank] = (int32_t)idx;
            }
        }
        emitted += tile_total;
        __syncthreads();
    }
}

static __device__ uint32_t        g_mtp_sdsa_hist[2048];
static __device__ MtpSdsaTopkMeta g_mtp_sdsa_meta;
static __device__ uint32_t        g_mtp_sdsa_hist_batch[M5MtpModule::MAX_BATCH_SPEC][2048];
static __device__ MtpSdsaTopkMeta g_mtp_sdsa_meta_batch[M5MtpModule::MAX_BATCH_SPEC];

/* Fast Graph-Safe Contiguous Group-32 FP8 DSA Indexer Scoring (D=128, H_idx<=8):
 *   - 128 threads/CTA = 4 warps, 8 lanes per key (1 uint4 = 16 E4M3), 16 contiguous keys/CTA iter
 *   - Native SM121 cvt.rn.bf16x2.e4m3x2 unpack ONCE per key, reused across all 4/8 heads
 *   - Zero page-table indirection, fused Pass-0 11-bit (2048-bin) histogram into g_mtp_sdsa_hist! */
__global__ void __launch_bounds__(128) mtp_dsa_score_fp8_d128_devpos_kernel(
    const __nv_bfloat16* __restrict__ idx_q,
    const void* __restrict__ idx_k_cache,
    const float* __restrict__ idx_k_scale,
    const __nv_bfloat16* __restrict__ idx_w,
    const uint32_t* __restrict__ d_mtp_meta,
    uint32_t depth_off, uint32_t max_ctx,
    uint32_t idx_n_heads, uint32_t top_k,
    float* __restrict__ d_scores,
    int32_t* __restrict__ d_valid_count)
{
    const uint32_t lane_id = d_mtp_meta[0];
    const uint32_t rel_pos = d_mtp_meta[1] + depth_off;
    if (rel_pos >= max_ctx) return;
    const uint32_t ctx_len = rel_pos + 1u;
    if (ctx_len <= top_k) {
        m5_pdl_wait();
        if (blockIdx.x == 0u && threadIdx.x == 0u) d_valid_count[0] = -1;
        m5_pdl_launch_dependents();
        return;
    }

    __shared__ __align__(16) uint4 s_q_lo[8][8];
    __shared__ __align__(16) uint4 s_q_hi[8][8];
    __shared__ float               s_w[8];
    __shared__ uint32_t            s_hist[2048];

    const uint32_t tid      = threadIdx.x;
    const bool     has_w    = (idx_w != nullptr || idx_n_heads > 1u);
    const float    w_scale  = rsqrtf(128.0f * (float)idx_n_heads);
    const uint32_t q_u4_row = idx_n_heads * 16u;

    /* Zero 2048-bin SMEM histogram BEFORE ACQBULK so it overlaps idx_w/kv_write tail! */
    for (uint32_t i = tid; i < 2048u; i += 128u) {
        s_hist[i] = 0u;
    }
    m5_pdl_wait();

    if (tid < q_u4_row) {
        const uint32_t h    = tid >> 4;
        const uint32_t u    = tid & 15u;
        const uint32_t s    = u >> 1;
        const uint32_t half = u & 1u;
        const uint4* qv = reinterpret_cast<const uint4*>(idx_q);
        const uint4  q4 = m5_pdl_ld_u4(qv + tid);
        if (half == 0u) s_q_lo[h][s] = q4;
        else            s_q_hi[h][s] = q4;
    }
    if (tid < idx_n_heads) {
        s_w[tid] = (idx_w != nullptr) ? (__bfloat162float(m5_pdl_ld_bf16(idx_w + tid)) * w_scale) : 1.0f;
    }
    __syncthreads();

    const uint32_t warp_id  = tid >> 5;
    const uint32_t lane     = tid & 31u;
    const uint32_t off      = (warp_id << 2) + (lane >> 3); /* 0..15 */
    const uint32_t s        = lane & 7u;                    /* 0..7 */
    const uint32_t g32      = s >> 1;                       /* 0..3 */
    const uint32_t n_chunks = (ctx_len + 15u) >> 4;

    const uint64_t slot_base = (uint64_t)lane_id * max_ctx;
    const uint4*   k_pool_u4 = reinterpret_cast<const uint4*>(idx_k_cache);

    for (uint32_t ch = blockIdx.x; ch < n_chunks; ch += gridDim.x) {
        const uint32_t key_pos = (ch << 4) + off;
        const bool     valid   = (key_pos < ctx_len);

        uint4 k16  = make_uint4(0u, 0u, 0u, 0u);
        float k_sc = 0.0f;
        if (valid) {
            const uint64_t slot_idx = slot_base + key_pos;
            k16  = m5_pdl_ld_u4(k_pool_u4 + slot_idx * 8ull + s);
            k_sc = m5_pdl_ld_f32(idx_k_scale + slot_idx * 4ull + g32);
        }

        uint32_t kb0, kb1, kb2, kb3, kb4, kb5, kb6, kb7;
        e4m3x4_to_bf16x2x2_sm121(k16.x, kb0, kb1);
        e4m3x4_to_bf16x2x2_sm121(k16.y, kb2, kb3);
        e4m3x4_to_bf16x2x2_sm121(k16.z, kb4, kb5);
        e4m3x4_to_bf16x2x2_sm121(k16.w, kb6, kb7);
        const uint4 k_lo4 = make_uint4(kb0, kb1, kb2, kb3);
        const uint4 k_hi4 = make_uint4(kb4, kb5, kb6, kb7);

        float total = 0.0f;
        for (uint32_t h = 0u; h < idx_n_heads; ++h) {
            const uint4 ql = s_q_lo[h][s];
            const uint4 qh = s_q_hi[h][s];
            float dot = m5_bf16x8_fma_f32(0.0f, ql, k_lo4);
            dot       = m5_bf16x8_fma_f32(dot,  qh, k_hi4);
            dot      *= k_sc;
            dot      += __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
            dot      += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
            dot      += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
            if (has_w) {
                total = fmaf(fmaxf(dot, 0.0f), s_w[h], total);
            } else {
                total = dot;
            }
        }

        if (valid && (lane & 7u) == 0u) {
            d_scores[key_pos] = total;
            atomicAdd(&s_hist[mtp_sdsa_float_to_key(total) >> 21], 1u);
        }
    }

    __syncthreads();
    m5_pdl_launch_dependents();
    for (uint32_t i = tid; i < 2048u; i += 128u) {
        const uint32_t c = s_hist[i];
        if (c != 0u) atomicAdd(&g_mtp_sdsa_hist[i], c);
    }
}

/* General Graph-Safe Contiguous DSA Indexer Scoring (BF16 or arbitrary-dim FP8) + fused Pass-0 hist. */
template <bool IDX_FP8>
__global__ void __launch_bounds__(128) mtp_dsa_score_general_devpos_kernel(
    const __nv_bfloat16* __restrict__ idx_q,
    const void* __restrict__ idx_k_cache,
    const float* __restrict__ idx_k_scale,
    const __nv_bfloat16* __restrict__ idx_w,
    const uint32_t* __restrict__ d_mtp_meta,
    uint32_t depth_off, uint32_t max_ctx,
    uint32_t idx_n_heads, uint32_t idx_dim, uint32_t top_k,
    float* __restrict__ d_scores,
    int32_t* __restrict__ d_valid_count)
{
    const uint32_t lane_id = d_mtp_meta[0];
    const uint32_t rel_pos = d_mtp_meta[1] + depth_off;
    if (rel_pos >= max_ctx) return;
    const uint32_t ctx_len = rel_pos + 1u;
    if (ctx_len <= top_k) {
        m5_pdl_wait();
        if (blockIdx.x == 0u && threadIdx.x == 0u) d_valid_count[0] = -1;
        m5_pdl_launch_dependents();
        return;
    }

    __shared__ uint32_t s_hist[2048];
    for (uint32_t i = threadIdx.x; i < 2048u; i += 128u) {
        s_hist[i] = 0u;
    }
    m5_pdl_wait();
    __syncthreads();

    const uint32_t warp_id    = threadIdx.x >> 5;
    const uint32_t lane       = threadIdx.x & 31u;
    const uint32_t key_stride = gridDim.x * 4u;
    const uint32_t vdim       = idx_dim >> 2;
    const float    w_scale    = rsqrtf((float)idx_dim * (float)idx_n_heads);
    const uint64_t slot_base  = (uint64_t)lane_id * max_ctx;

    for (uint32_t key_base = blockIdx.x * 4u; key_base < ctx_len; key_base += key_stride) {
        const uint32_t key_pos = key_base + warp_id;
        if (key_pos < ctx_len) {
            const uint64_t slot_idx = slot_base + key_pos;
            float final_sc = 0.0f;
            if constexpr (!IDX_FP8) {
                const __nv_bfloat16* k_row = reinterpret_cast<const __nv_bfloat16*>(idx_k_cache) + slot_idx * idx_dim;
                const bool vec4_ok = ((idx_dim & 3u) == 0u) && ((((uintptr_t)idx_q | (uintptr_t)k_row) & 7u) == 0u);
                if (idx_w == nullptr && idx_n_heads <= 1u) {
                    float dot = 0.0f;
                    if (vec4_ok) {
                        const uint2* qv = reinterpret_cast<const uint2*>(idx_q);
                        const uint2* kv = reinterpret_cast<const uint2*>(k_row);
                        for (uint32_t vi = lane; vi < vdim; vi += 32u) {
                            dot = m5_bf16x4_fma_f32(dot, m5_pdl_ld_u2(qv + vi), m5_pdl_ld_u2(kv + vi));
                        }
                    } else {
                        for (uint32_t d = lane; d < idx_dim; d += 32u) {
                            dot = fmaf(__bfloat162float(m5_pdl_ld_bf16(idx_q + d)), __bfloat162float(m5_pdl_ld_bf16(k_row + d)), dot);
                        }
                    }
                    final_sc = warp_sum(dot);
                } else {
                    float total = 0.0f;
                    if (vec4_ok && vdim <= 32u) {
                        const uint2* kv = reinterpret_cast<const uint2*>(k_row);
                        const uint2  k2 = (lane < vdim) ? m5_pdl_ld_u2(kv + lane) : make_uint2(0u, 0u);
                        for (uint32_t h = 0u; h < idx_n_heads; ++h) {
                            const uint2* qv = reinterpret_cast<const uint2*>(idx_q + (uint64_t)h * idx_dim);
                            float dot = (lane < vdim) ? m5_bf16x4_fma_f32(0.0f, m5_pdl_ld_u2(qv + lane), k2) : 0.0f;
                            dot = warp_sum(dot);
                            if (lane == 0u) {
                                const float gate = __bfloat162float(m5_pdl_ld_bf16(idx_w + h)) * w_scale;
                                total = fmaf(fmaxf(dot, 0.0f), gate, total);
                            }
                        }
                    } else {
                        for (uint32_t h = 0u; h < idx_n_heads; ++h) {
                            const __nv_bfloat16* q_row = idx_q + (uint64_t)h * idx_dim;
                            float dot = 0.0f;
                            for (uint32_t d = lane; d < idx_dim; d += 32u) {
                                dot = fmaf(__bfloat162float(m5_pdl_ld_bf16(q_row + d)), __bfloat162float(m5_pdl_ld_bf16(k_row + d)), dot);
                            }
                            dot = warp_sum(dot);
                            if (lane == 0u) {
                                const float gate = __bfloat162float(m5_pdl_ld_bf16(idx_w + h)) * w_scale;
                                total = fmaf(fmaxf(dot, 0.0f), gate, total);
                            }
                        }
                    }
                    final_sc = total;
                }
            } else {
                const uint8_t* k_row = reinterpret_cast<const uint8_t*>(idx_k_cache) + slot_idx * idx_dim;
                const float*   k_scp = idx_k_scale + slot_idx * (idx_dim >> 5);
                if (idx_w == nullptr && idx_n_heads <= 1u) {
                    float dot = 0.0f;
                    for (uint32_t d = lane; d < idx_dim; d += 32u) {
                        const float kv = m5_e4m3_to_f32(mtp_pdl_ld_u8(k_row + d)) * m5_pdl_ld_f32(k_scp + (d >> 5));
                        dot = fmaf(__bfloat162float(m5_pdl_ld_bf16(idx_q + d)), kv, dot);
                    }
                    final_sc = warp_sum(dot);
                } else {
                    float total = 0.0f;
                    if (idx_dim == 32u) {
                        const float kv = m5_e4m3_to_f32(mtp_pdl_ld_u8(k_row + lane)) * m5_pdl_ld_f32(k_scp);
                        for (uint32_t h = 0u; h < idx_n_heads; ++h) {
                            const __nv_bfloat16* q_row = idx_q + (uint64_t)h * 32ull;
                            float dot = warp_sum(__bfloat162float(m5_pdl_ld_bf16(q_row + lane)) * kv);
                            if (lane == 0u) {
                                const float gate = __bfloat162float(m5_pdl_ld_bf16(idx_w + h)) * w_scale;
                                total = fmaf(fmaxf(dot, 0.0f), gate, total);
                            }
                        }
                    } else {
                        for (uint32_t h = 0u; h < idx_n_heads; ++h) {
                            const __nv_bfloat16* q_row = idx_q + (uint64_t)h * idx_dim;
                            float dot = 0.0f;
                            for (uint32_t d = lane; d < idx_dim; d += 32u) {
                                const float kv = m5_e4m3_to_f32(mtp_pdl_ld_u8(k_row + d)) * m5_pdl_ld_f32(k_scp + (d >> 5));
                                dot = fmaf(__bfloat162float(m5_pdl_ld_bf16(q_row + d)), kv, dot);
                            }
                            dot = warp_sum(dot);
                            if (lane == 0u) {
                                const float gate = __bfloat162float(m5_pdl_ld_bf16(idx_w + h)) * w_scale;
                                total = fmaf(fmaxf(dot, 0.0f), gate, total);
                            }
                        }
                    }
                    final_sc = total;
                }
            }
            if (lane == 0u) {
                d_scores[key_pos] = final_sc;
                atomicAdd(&s_hist[mtp_sdsa_float_to_key(final_sc) >> 21], 1u);
            }
        }
    }

    __syncthreads();
    m5_pdl_launch_dependents();
    for (uint32_t i = threadIdx.x; i < 2048u; i += 128u) {
        const uint32_t c = s_hist[i];
        if (c != 0u) atomicAdd(&g_mtp_sdsa_hist[i], c);
    }
}

/* Multi-CTA Exact 3-Pass Radix Top-K (11+11+10 bits = 32-bit exact FP32 order, 0 spills, Graph-safe). */
template <int PASS>
__global__ void __launch_bounds__(256) mtp_dsa_topk_find_bin_kernel(
    const uint32_t* __restrict__ d_mtp_meta,
    uint32_t depth_off, uint32_t max_ctx, uint32_t top_k,
    int32_t* __restrict__ d_valid_count)
{
    const uint32_t rel_pos = d_mtp_meta[1] + depth_off;
    if (rel_pos >= max_ctx) return;
    const uint32_t ctx_len = rel_pos + 1u;
    if (ctx_len <= top_k) {
        if constexpr (PASS == 0) {
            if (threadIdx.x == 0u) d_valid_count[0] = -1;
        }
        return;
    }

    constexpr uint32_t NBINS = (PASS < 2) ? 2048u : 1024u;
    constexpr uint32_t K_PER = NBINS >> 8;

    __shared__ uint32_t s_hist[NBINS];
    __shared__ uint32_t s_gsum[256];

    const uint32_t tid = threadIdx.x;
    m5_pdl_wait();
    for (uint32_t i = tid; i < NBINS; i += 256u) {
        s_hist[i]           = m5_pdl_ld_u32(&g_mtp_sdsa_hist[i]);
        g_mtp_sdsa_hist[i]  = 0u;
    }
    __syncthreads();

    const uint32_t base = (255u - tid) * K_PER;
    uint32_t sum = 0u;
    #pragma unroll
    for (uint32_t k = 0u; k < K_PER; ++k) {
        sum += s_hist[base + k];
    }
    s_gsum[tid] = sum;
    __syncthreads();

    m5_pdl_launch_dependents();

    if (tid == 0u) {
        MtpSdsaTopkMeta& meta = g_mtp_sdsa_meta;
        const uint32_t rem_in = (PASS == 0) ? top_k : ((PASS == 1) ? m5_pdl_ld_u32(&meta.rem0) : m5_pdl_ld_u32(&meta.rem1));
        uint32_t gt    = 0u;
        uint32_t win_t = 255u;
        for (uint32_t i = 0u; i < 256u; ++i) {
            const uint32_t c = s_gsum[i];
            if (gt + c >= rem_in) { win_t = i; break; }
            gt += c;
        }
        const uint32_t wbase = (255u - win_t) * K_PER;
        uint32_t win_bin = wbase;
        for (int k = (int)K_PER - 1; k >= 0; --k) {
            const uint32_t c = s_hist[wbase + (uint32_t)k];
            if (gt + c >= rem_in) { win_bin = wbase + (uint32_t)k; break; }
            gt += c;
        }
        if constexpr (PASS == 0) {
            meta.bin0    = win_bin;
            meta.n_gt0   = gt;
            meta.rem0    = rem_in - gt;
            meta.out_cnt = 0u;
        } else if constexpr (PASS == 1) {
            meta.bin1  = win_bin;
            meta.n_gt1 = gt;
            meta.rem1  = rem_in - gt;
        } else {
            meta.kth_key  = (meta.bin0 << 21) | (meta.bin1 << 10) | win_bin;
            meta.base_gt2 = meta.n_gt0 + meta.n_gt1;
            meta.base_eq  = meta.base_gt2 + gt;
            meta.eq_total = s_hist[win_bin];
            meta.gt2_cnt  = 0u;
            meta.eq_cnt   = 0u;
        }
    }
}

template <int PASS>
__global__ void __launch_bounds__(256) mtp_dsa_topk_pass_emit_kernel(
    const float* __restrict__ d_scores,
    const uint32_t* __restrict__ d_mtp_meta,
    uint32_t depth_off, uint32_t max_ctx, uint32_t top_k,
    int32_t* __restrict__ d_topk_indices)
{
    const uint32_t rel_pos = d_mtp_meta[1] + depth_off;
    if (rel_pos >= max_ctx) return;
    const uint32_t ctx_len = rel_pos + 1u;
    if (ctx_len <= top_k) return;

    constexpr uint32_t NBINS = (PASS == 1) ? 2048u : 1024u;
    __shared__ uint32_t s_hist[NBINS];

    const uint32_t tid = threadIdx.x;
    for (uint32_t i = tid; i < NBINS; i += 256u) {
        s_hist[i] = 0u;
    }
    m5_pdl_wait();
    __syncthreads();

    const uint32_t bin0 = m5_pdl_ld_u32(&g_mtp_sdsa_meta.bin0);
    const uint32_t bin1 = m5_pdl_ld_u32(&g_mtp_sdsa_meta.bin1);

    auto handle_elem = [&](uint32_t i, float val) {
        const uint32_t key = mtp_sdsa_float_to_key(val);
        const uint32_t b0  = key >> 21;
        if constexpr (PASS == 1) {
            if (b0 > bin0) {
                const uint32_t pos = atomicAdd(&g_mtp_sdsa_meta.out_cnt, 1u);
                if (pos < top_k) d_topk_indices[pos] = (int32_t)i;
            } else if (b0 == bin0) {
                atomicAdd(&s_hist[(key >> 10) & 0x7FFu], 1u);
            }
        } else {
            if (b0 == bin0) {
                const uint32_t b1 = (key >> 10) & 0x7FFu;
                if (b1 > bin1) {
                    const uint32_t pos = atomicAdd(&g_mtp_sdsa_meta.out_cnt, 1u);
                    if (pos < top_k) d_topk_indices[pos] = (int32_t)i;
                } else if (b1 == bin1) {
                    atomicAdd(&s_hist[key & 0x3FFu], 1u);
                }
            }
        }
    };

    const uint32_t gtid   = blockIdx.x * 256u + tid;
    const uint32_t stride = gridDim.x * 256u;
    const bool vec4_ok    = ((((uintptr_t)d_scores) & 15u) == 0u);
    if (vec4_ok) {
        const uint32_t n4 = ctx_len >> 2;
        const float4*  sv = reinterpret_cast<const float4*>(d_scores);
        for (uint32_t i4 = gtid; i4 < n4; i4 += stride) {
            const float4   v    = m5_pdl_ld_f4(sv + i4);
            const uint32_t base = i4 << 2;
            handle_elem(base + 0u, v.x);
            handle_elem(base + 1u, v.y);
            handle_elem(base + 2u, v.z);
            handle_elem(base + 3u, v.w);
        }
        const uint32_t tail_base = n4 << 2;
        if (gtid < (ctx_len - tail_base)) {
            const uint32_t idx = tail_base + gtid;
            handle_elem(idx, m5_pdl_ld_f32(d_scores + idx));
        }
    } else {
        for (uint32_t i = gtid; i < ctx_len; i += stride) {
            handle_elem(i, m5_pdl_ld_f32(d_scores + i));
        }
    }
    __syncthreads();

    m5_pdl_launch_dependents();

    for (uint32_t i = tid; i < NBINS; i += 256u) {
        const uint32_t c = s_hist[i];
        if (c != 0u) atomicAdd(&g_mtp_sdsa_hist[i], c);
    }
}

__global__ void __launch_bounds__(256) mtp_dsa_topk_emit_final_kernel(
    const float* __restrict__ d_scores,
    const uint32_t* __restrict__ d_mtp_meta,
    uint32_t depth_off, uint32_t max_ctx, uint32_t top_k,
    int32_t* __restrict__ d_topk_indices,
    int32_t* __restrict__ d_valid_count)
{
    const uint32_t rel_pos = d_mtp_meta[1] + depth_off;
    if (rel_pos >= max_ctx) return;
    const uint32_t ctx_len = rel_pos + 1u;
    if (ctx_len <= top_k) return;

    m5_pdl_wait();

    const uint32_t kth_key     = m5_pdl_ld_u32(&g_mtp_sdsa_meta.kth_key);
    const uint32_t prefix22    = kth_key >> 10;
    const uint32_t base_gt2    = m5_pdl_ld_u32(&g_mtp_sdsa_meta.base_gt2);
    const uint32_t base_eq     = m5_pdl_ld_u32(&g_mtp_sdsa_meta.base_eq);
    const uint32_t eq_need     = top_k - base_eq;
    const bool     eq_overflow = (m5_pdl_ld_u32(&g_mtp_sdsa_meta.eq_total) > eq_need);

    const uint32_t gtid   = blockIdx.x * 256u + threadIdx.x;
    const uint32_t stride = gridDim.x * 256u;
    const bool vec4_ok    = ((((uintptr_t)d_scores) & 15u) == 0u);

    if (!eq_overflow) {
        auto handle_elem = [&](uint32_t i, float val) {
            const uint32_t key = mtp_sdsa_float_to_key(val);
            if ((key >> 10) == prefix22) {
                if (key > kth_key) {
                    const uint32_t pos = base_gt2 + atomicAdd(&g_mtp_sdsa_meta.gt2_cnt, 1u);
                    if (pos < base_eq) d_topk_indices[pos] = (int32_t)i;
                } else if (key == kth_key) {
                    const uint32_t pos = base_eq + atomicAdd(&g_mtp_sdsa_meta.eq_cnt, 1u);
                    if (pos < top_k) d_topk_indices[pos] = (int32_t)i;
                }
            }
        };
        if (vec4_ok) {
            const uint32_t n4 = ctx_len >> 2;
            const float4*  sv = reinterpret_cast<const float4*>(d_scores);
            for (uint32_t i4 = gtid; i4 < n4; i4 += stride) {
                const float4   v    = m5_pdl_ld_f4(sv + i4);
                const uint32_t base = i4 << 2;
                handle_elem(base + 0u, v.x);
                handle_elem(base + 1u, v.y);
                handle_elem(base + 2u, v.z);
                handle_elem(base + 3u, v.w);
            }
            const uint32_t tail_base = n4 << 2;
            if (gtid < (ctx_len - tail_base)) {
                const uint32_t idx = tail_base + gtid;
                handle_elem(idx, m5_pdl_ld_f32(d_scores + idx));
            }
        } else {
            for (uint32_t i = gtid; i < ctx_len; i += stride) {
                handle_elem(i, m5_pdl_ld_f32(d_scores + i));
            }
        }
    } else {
        /* Deterministic ascending-index tie-overflow emission (Wave 11 Track 11C):
         *   1) All CTAs emit strictly-greater keys into [base_gt2, base_eq).
         *   2) CTA 0 deterministically selects the `eq_need` lowest-index ties into
         *      the disjoint slice [base_eq, top_k) with zero host sync / graph-safe. */
        if (base_eq > base_gt2) {
            auto handle_gt2 = [&](uint32_t i, float val) {
                const uint32_t key = mtp_sdsa_float_to_key(val);
                if ((key >> 10) == prefix22 && key > kth_key) {
                    const uint32_t pos = base_gt2 + atomicAdd(&g_mtp_sdsa_meta.gt2_cnt, 1u);
                    if (pos < base_eq) d_topk_indices[pos] = (int32_t)i;
                }
            };
            if (vec4_ok) {
                const uint32_t n4 = ctx_len >> 2;
                const float4*  sv = reinterpret_cast<const float4*>(d_scores);
                for (uint32_t i4 = gtid; i4 < n4; i4 += stride) {
                    const float4   v    = m5_pdl_ld_f4(sv + i4);
                    const uint32_t base = i4 << 2;
                    handle_gt2(base + 0u, v.x);
                    handle_gt2(base + 1u, v.y);
                    handle_gt2(base + 2u, v.z);
                    handle_gt2(base + 3u, v.w);
                }
                const uint32_t tail_base = n4 << 2;
                if (gtid < (ctx_len - tail_base)) {
                    const uint32_t idx = tail_base + gtid;
                    handle_gt2(idx, m5_pdl_ld_f32(d_scores + idx));
                }
            } else {
                for (uint32_t i = gtid; i < ctx_len; i += stride) {
                    handle_gt2(i, m5_pdl_ld_f32(d_scores + i));
                }
            }
        }
        __shared__ uint32_t s_warp_cnt[8];
        if (blockIdx.x == 0u) {
            mtp_sdsa_emit_eq_lowest_index_cta(
                d_scores, ctx_len, kth_key, eq_need, d_topk_indices + base_eq, s_warp_cnt);
        }
    }

    m5_pdl_launch_dependents();

    if (blockIdx.x == 0u && threadIdx.x == 0u) {
        d_valid_count[0] = (int32_t)top_k;
    }
}

/* Track 8C / Wave 15D: Batched (B = 2..8) Graph-Safe KV Write with strided K/V support
 * (eliminates split_qkv_batch_kernel via zero-copy slices inside d_qkv_buf!). */
__global__ void __launch_bounds__(256) mtp_kv_write_devpos_batch_kernel(
    const __nv_bfloat16* __restrict__ k_in,
    uint32_t k_stride,
    const __nv_bfloat16* __restrict__ v_in,
    uint32_t v_stride,
    const __nv_bfloat16* __restrict__ idx_k_in,
    void* __restrict__ k_cache,
    void* __restrict__ v_cache,
    float* __restrict__ k_scale_cache,
    float* __restrict__ v_scale_cache,
    void* __restrict__ idx_k_cache,
    float* __restrict__ idx_k_scale,
    const uint32_t* __restrict__ d_batch_meta,
    uint32_t B, uint32_t depth_off, uint32_t max_ctx, uint32_t D, uint32_t idx_dim,
    bool kv_fp8, bool idx_fp8)
{
    const uint32_t b = blockIdx.x;
    if (b >= B) return;
    const uint32_t lane_id = d_batch_meta[b];
    const uint32_t rel_pos = d_batch_meta[M5MtpModule::MAX_BATCH_SPEC + b] + depth_off;
    if (rel_pos >= max_ctx) return;

    const uint64_t slot_idx  = (uint64_t)lane_id * max_ctx + rel_pos;
    const uint64_t elem_off  = slot_idx * D;
    const uint64_t scale_off = slot_idx * (D >> 5);

    m5_pdl_wait();

    mtp_write_kv_vec(k_in + (size_t)b * k_stride, k_cache, k_scale_cache, elem_off, scale_off, D, kv_fp8);
    m5_pdl_launch_dependents();
    mtp_write_kv_vec(v_in + (size_t)b * v_stride, v_cache, v_scale_cache, elem_off, scale_off, D, kv_fp8);

    if (idx_k_in != nullptr && idx_k_cache != nullptr && idx_dim > 0u) {
        const uint64_t idx_elem_off  = slot_idx * idx_dim;
        const uint64_t idx_scale_off = slot_idx * (idx_dim >> 5);
        mtp_write_kv_vec(idx_k_in + (size_t)b * idx_dim, idx_k_cache, idx_k_scale,
                         idx_elem_off, idx_scale_off, idx_dim, idx_fp8);
    }
}

__global__ void __launch_bounds__(128) mtp_dsa_score_fp8_d128_batch_kernel(
    const __nv_bfloat16* __restrict__ idx_q,
    const void* __restrict__ idx_k_cache,
    const float* __restrict__ idx_k_scale,
    const __nv_bfloat16* __restrict__ idx_w,
    const uint32_t* __restrict__ d_batch_meta,
    uint32_t B, uint32_t depth_off, uint32_t max_ctx,
    uint32_t idx_n_heads, uint32_t top_k,
    float* __restrict__ d_scores,
    int32_t* __restrict__ d_valid_counts)
{
    const uint32_t b = blockIdx.y;
    if (b >= B) return;
    const uint32_t lane_id = d_batch_meta[b];
    const uint32_t rel_pos = d_batch_meta[M5MtpModule::MAX_BATCH_SPEC + b] + depth_off;
    if (rel_pos >= max_ctx) return;
    const uint32_t ctx_len = rel_pos + 1u;
    if (ctx_len <= top_k) {
        m5_pdl_wait();
        if (blockIdx.x == 0u && threadIdx.x == 0u) d_valid_counts[b] = -1;
        m5_pdl_launch_dependents();
        return;
    }

    __shared__ __align__(16) uint4 s_q_lo[8][8];
    __shared__ __align__(16) uint4 s_q_hi[8][8];
    __shared__ float               s_w[8];
    __shared__ uint32_t            s_hist[2048];

    const uint32_t tid      = threadIdx.x;
    const bool     has_w    = (idx_w != nullptr || idx_n_heads > 1u);
    const float    w_scale  = rsqrtf(128.0f * (float)idx_n_heads);
    const uint32_t q_u4_row = idx_n_heads * 16u;
    const __nv_bfloat16* q_row = idx_q + (size_t)b * idx_n_heads * 128u;
    const __nv_bfloat16* w_row = (idx_w != nullptr) ? (idx_w + (size_t)b * idx_n_heads) : nullptr;
    float* scores_row = d_scores + (size_t)b * max_ctx;

    for (uint32_t i = tid; i < 2048u; i += 128u) {
        s_hist[i] = 0u;
    }
    m5_pdl_wait();

    if (tid < q_u4_row) {
        const uint32_t h    = tid >> 4;
        const uint32_t u    = tid & 15u;
        const uint32_t s    = u >> 1;
        const uint32_t half = u & 1u;
        const uint4* qv = reinterpret_cast<const uint4*>(q_row);
        const uint4  q4 = m5_pdl_ld_u4(qv + tid);
        if (half == 0u) s_q_lo[h][s] = q4;
        else            s_q_hi[h][s] = q4;
    }
    if (tid < idx_n_heads) {
        s_w[tid] = (w_row != nullptr) ? (__bfloat162float(m5_pdl_ld_bf16(w_row + tid)) * w_scale) : 1.0f;
    }
    __syncthreads();

    const uint32_t warp_id  = tid >> 5;
    const uint32_t lane     = tid & 31u;
    const uint32_t off      = (warp_id << 2) + (lane >> 3);
    const uint32_t s        = lane & 7u;
    const uint32_t g32      = s >> 1;
    const uint32_t n_chunks = (ctx_len + 15u) >> 4;

    const uint64_t slot_base = (uint64_t)lane_id * max_ctx;
    const uint4*   k_pool_u4 = reinterpret_cast<const uint4*>(idx_k_cache);

    for (uint32_t ch = blockIdx.x; ch < n_chunks; ch += gridDim.x) {
        const uint32_t key_pos = (ch << 4) + off;
        const bool     valid   = (key_pos < ctx_len);

        uint4 k16  = make_uint4(0u, 0u, 0u, 0u);
        float k_sc = 0.0f;
        if (valid) {
            const uint64_t slot_idx = slot_base + key_pos;
            k16  = m5_pdl_ld_u4(k_pool_u4 + slot_idx * 8ull + s);
            k_sc = m5_pdl_ld_f32(idx_k_scale + slot_idx * 4ull + g32);
        }

        uint32_t kb0, kb1, kb2, kb3, kb4, kb5, kb6, kb7;
        e4m3x4_to_bf16x2x2_sm121(k16.x, kb0, kb1);
        e4m3x4_to_bf16x2x2_sm121(k16.y, kb2, kb3);
        e4m3x4_to_bf16x2x2_sm121(k16.z, kb4, kb5);
        e4m3x4_to_bf16x2x2_sm121(k16.w, kb6, kb7);
        const uint4 k_lo4 = make_uint4(kb0, kb1, kb2, kb3);
        const uint4 k_hi4 = make_uint4(kb4, kb5, kb6, kb7);

        float total = 0.0f;
        for (uint32_t h = 0u; h < idx_n_heads; ++h) {
            const uint4 ql = s_q_lo[h][s];
            const uint4 qh = s_q_hi[h][s];
            float dot = m5_bf16x8_fma_f32(0.0f, ql, k_lo4);
            dot       = m5_bf16x8_fma_f32(dot,  qh, k_hi4);
            dot      *= k_sc;
            dot      += __shfl_xor_sync(0xFFFFFFFFu, dot, 4);
            dot      += __shfl_xor_sync(0xFFFFFFFFu, dot, 2);
            dot      += __shfl_xor_sync(0xFFFFFFFFu, dot, 1);
            if (has_w) {
                total = fmaf(fmaxf(dot, 0.0f), s_w[h], total);
            } else {
                total = dot;
            }
        }

        if (valid && (lane & 7u) == 0u) {
            scores_row[key_pos] = total;
            atomicAdd(&s_hist[mtp_sdsa_float_to_key(total) >> 21], 1u);
        }
    }

    __syncthreads();
    m5_pdl_launch_dependents();
    for (uint32_t i = tid; i < 2048u; i += 128u) {
        const uint32_t c = s_hist[i];
        if (c != 0u) atomicAdd(&g_mtp_sdsa_hist_batch[b][i], c);
    }
}

template <bool IDX_FP8>
__global__ void __launch_bounds__(128) mtp_dsa_score_general_batch_kernel(
    const __nv_bfloat16* __restrict__ idx_q,
    const void* __restrict__ idx_k_cache,
    const float* __restrict__ idx_k_scale,
    const __nv_bfloat16* __restrict__ idx_w,
    const uint32_t* __restrict__ d_batch_meta,
    uint32_t B, uint32_t depth_off, uint32_t max_ctx,
    uint32_t idx_n_heads, uint32_t idx_dim, uint32_t top_k,
    float* __restrict__ d_scores,
    int32_t* __restrict__ d_valid_counts)
{
    const uint32_t b = blockIdx.y;
    if (b >= B) return;
    const uint32_t lane_id = d_batch_meta[b];
    const uint32_t rel_pos = d_batch_meta[M5MtpModule::MAX_BATCH_SPEC + b] + depth_off;
    if (rel_pos >= max_ctx) return;
    const uint32_t ctx_len = rel_pos + 1u;
    if (ctx_len <= top_k) {
        m5_pdl_wait();
        if (blockIdx.x == 0u && threadIdx.x == 0u) d_valid_counts[b] = -1;
        m5_pdl_launch_dependents();
        return;
    }

    __shared__ uint32_t s_hist[2048];
    for (uint32_t i = threadIdx.x; i < 2048u; i += 128u) {
        s_hist[i] = 0u;
    }
    m5_pdl_wait();
    __syncthreads();

    const __nv_bfloat16* q_b = idx_q + (size_t)b * idx_n_heads * idx_dim;
    const __nv_bfloat16* w_b = (idx_w != nullptr) ? (idx_w + (size_t)b * idx_n_heads) : nullptr;
    float* scores_row = d_scores + (size_t)b * max_ctx;

    const uint32_t warp_id    = threadIdx.x >> 5;
    const uint32_t lane       = threadIdx.x & 31u;
    const uint32_t key_stride = gridDim.x * 4u;
    const float    w_scale    = rsqrtf((float)idx_dim * (float)idx_n_heads);
    const uint64_t slot_base  = (uint64_t)lane_id * max_ctx;

    for (uint32_t key_base = blockIdx.x * 4u; key_base < ctx_len; key_base += key_stride) {
        const uint32_t key_pos = key_base + warp_id;
        if (key_pos < ctx_len) {
            const uint64_t slot_idx = slot_base + key_pos;
            float final_sc = 0.0f;
            if constexpr (!IDX_FP8) {
                const __nv_bfloat16* k_row = reinterpret_cast<const __nv_bfloat16*>(idx_k_cache) + slot_idx * idx_dim;
                if (w_b == nullptr && idx_n_heads <= 1u) {
                    float dot = 0.0f;
                    for (uint32_t d = lane; d < idx_dim; d += 32u) {
                        dot = fmaf(__bfloat162float(m5_pdl_ld_bf16(q_b + d)), __bfloat162float(m5_pdl_ld_bf16(k_row + d)), dot);
                    }
                    final_sc = warp_sum(dot);
                } else {
                    float total = 0.0f;
                    for (uint32_t h = 0u; h < idx_n_heads; ++h) {
                        const __nv_bfloat16* q_row = q_b + (uint64_t)h * idx_dim;
                        float dot = 0.0f;
                        for (uint32_t d = lane; d < idx_dim; d += 32u) {
                            dot = fmaf(__bfloat162float(m5_pdl_ld_bf16(q_row + d)), __bfloat162float(m5_pdl_ld_bf16(k_row + d)), dot);
                        }
                        dot = warp_sum(dot);
                        if (lane == 0u) {
                            const float gate = __bfloat162float(m5_pdl_ld_bf16(w_b + h)) * w_scale;
                            total = fmaf(fmaxf(dot, 0.0f), gate, total);
                        }
                    }
                    final_sc = total;
                }
            } else {
                const uint8_t* k_row = reinterpret_cast<const uint8_t*>(idx_k_cache) + slot_idx * idx_dim;
                const float*   k_scp = idx_k_scale + slot_idx * (idx_dim >> 5);
                if (w_b == nullptr && idx_n_heads <= 1u) {
                    float dot = 0.0f;
                    for (uint32_t d = lane; d < idx_dim; d += 32u) {
                        const float kv = m5_e4m3_to_f32(mtp_pdl_ld_u8(k_row + d)) * m5_pdl_ld_f32(k_scp + (d >> 5));
                        dot = fmaf(__bfloat162float(m5_pdl_ld_bf16(q_b + d)), kv, dot);
                    }
                    final_sc = warp_sum(dot);
                } else {
                    float total = 0.0f;
                    for (uint32_t h = 0u; h < idx_n_heads; ++h) {
                        const __nv_bfloat16* q_row = q_b + (uint64_t)h * idx_dim;
                        float dot = 0.0f;
                        for (uint32_t d = lane; d < idx_dim; d += 32u) {
                            const float kv = m5_e4m3_to_f32(mtp_pdl_ld_u8(k_row + d)) * m5_pdl_ld_f32(k_scp + (d >> 5));
                            dot = fmaf(__bfloat162float(m5_pdl_ld_bf16(q_row + d)), kv, dot);
                        }
                        dot = warp_sum(dot);
                        if (lane == 0u) {
                            const float gate = __bfloat162float(m5_pdl_ld_bf16(w_b + h)) * w_scale;
                            total = fmaf(fmaxf(dot, 0.0f), gate, total);
                        }
                    }
                    final_sc = total;
                }
            }
            if (lane == 0u) {
                scores_row[key_pos] = final_sc;
                atomicAdd(&s_hist[mtp_sdsa_float_to_key(final_sc) >> 21], 1u);
            }
        }
    }

    __syncthreads();
    m5_pdl_launch_dependents();
    for (uint32_t i = threadIdx.x; i < 2048u; i += 128u) {
        const uint32_t c = s_hist[i];
        if (c != 0u) atomicAdd(&g_mtp_sdsa_hist_batch[b][i], c);
    }
}

template <int PASS>
__global__ void __launch_bounds__(256) mtp_dsa_topk_find_bin_batch_kernel(
    const uint32_t* __restrict__ d_batch_meta,
    uint32_t B, uint32_t depth_off, uint32_t max_ctx, uint32_t top_k,
    int32_t* __restrict__ d_valid_counts)
{
    const uint32_t b = blockIdx.x;
    if (b >= B) return;
    const uint32_t rel_pos = d_batch_meta[M5MtpModule::MAX_BATCH_SPEC + b] + depth_off;
    if (rel_pos >= max_ctx) return;
    const uint32_t ctx_len = rel_pos + 1u;
    if (ctx_len <= top_k) {
        if constexpr (PASS == 0) {
            if (threadIdx.x == 0u) d_valid_counts[b] = -1;
        }
        return;
    }

    constexpr uint32_t NBINS = (PASS < 2) ? 2048u : 1024u;
    constexpr uint32_t K_PER = NBINS >> 8;

    __shared__ uint32_t s_hist[NBINS];
    __shared__ uint32_t s_gsum[256];

    const uint32_t tid = threadIdx.x;
    m5_pdl_wait();
    for (uint32_t i = tid; i < NBINS; i += 256u) {
        s_hist[i]                      = m5_pdl_ld_u32(&g_mtp_sdsa_hist_batch[b][i]);
        g_mtp_sdsa_hist_batch[b][i]    = 0u;
    }
    __syncthreads();

    const uint32_t base = (255u - tid) * K_PER;
    uint32_t sum = 0u;
    #pragma unroll
    for (uint32_t k = 0u; k < K_PER; ++k) {
        sum += s_hist[base + k];
    }
    s_gsum[tid] = sum;
    __syncthreads();

    m5_pdl_launch_dependents();

    if (tid == 0u) {
        MtpSdsaTopkMeta& meta = g_mtp_sdsa_meta_batch[b];
        const uint32_t rem_in = (PASS == 0) ? top_k : ((PASS == 1) ? m5_pdl_ld_u32(&meta.rem0) : m5_pdl_ld_u32(&meta.rem1));
        uint32_t gt    = 0u;
        uint32_t win_t = 255u;
        for (uint32_t i = 0u; i < 256u; ++i) {
            const uint32_t c = s_gsum[i];
            if (gt + c >= rem_in) { win_t = i; break; }
            gt += c;
        }
        const uint32_t wbase = (255u - win_t) * K_PER;
        uint32_t win_bin = wbase;
        for (int k = (int)K_PER - 1; k >= 0; --k) {
            const uint32_t c = s_hist[wbase + (uint32_t)k];
            if (gt + c >= rem_in) { win_bin = wbase + (uint32_t)k; break; }
            gt += c;
        }
        if constexpr (PASS == 0) {
            meta.bin0    = win_bin;
            meta.n_gt0   = gt;
            meta.rem0    = rem_in - gt;
            meta.out_cnt = 0u;
        } else if constexpr (PASS == 1) {
            meta.bin1  = win_bin;
            meta.n_gt1 = gt;
            meta.rem1  = rem_in - gt;
        } else {
            meta.kth_key  = (meta.bin0 << 21) | (meta.bin1 << 10) | win_bin;
            meta.base_gt2 = meta.n_gt0 + meta.n_gt1;
            meta.base_eq  = meta.base_gt2 + gt;
            meta.eq_total = s_hist[win_bin];
            meta.gt2_cnt  = 0u;
            meta.eq_cnt   = 0u;
        }
    }
}

template <int PASS>
__global__ void __launch_bounds__(256) mtp_dsa_topk_pass_emit_batch_kernel(
    const float* __restrict__ d_scores,
    const uint32_t* __restrict__ d_batch_meta,
    uint32_t B, uint32_t depth_off, uint32_t max_ctx, uint32_t top_k,
    int32_t* __restrict__ d_topk_indices)
{
    const uint32_t b = blockIdx.y;
    if (b >= B) return;
    const uint32_t rel_pos = d_batch_meta[M5MtpModule::MAX_BATCH_SPEC + b] + depth_off;
    if (rel_pos >= max_ctx) return;
    const uint32_t ctx_len = rel_pos + 1u;
    if (ctx_len <= top_k) return;

    constexpr uint32_t NBINS = (PASS == 1) ? 2048u : 1024u;
    __shared__ uint32_t s_hist[NBINS];

    const uint32_t tid = threadIdx.x;
    for (uint32_t i = tid; i < NBINS; i += 256u) {
        s_hist[i] = 0u;
    }
    m5_pdl_wait();
    __syncthreads();

    const uint32_t bin0 = m5_pdl_ld_u32(&g_mtp_sdsa_meta_batch[b].bin0);
    const uint32_t bin1 = m5_pdl_ld_u32(&g_mtp_sdsa_meta_batch[b].bin1);
    const float*   scores_row = d_scores + (size_t)b * max_ctx;
    int32_t*       topk_row   = d_topk_indices + (size_t)b * top_k;

    auto handle_elem = [&](uint32_t i, float val) {
        const uint32_t key = mtp_sdsa_float_to_key(val);
        const uint32_t b0  = key >> 21;
        if constexpr (PASS == 1) {
            if (b0 > bin0) {
                const uint32_t pos = atomicAdd(&g_mtp_sdsa_meta_batch[b].out_cnt, 1u);
                if (pos < top_k) topk_row[pos] = (int32_t)i;
            } else if (b0 == bin0) {
                atomicAdd(&s_hist[(key >> 10) & 0x7FFu], 1u);
            }
        } else {
            if (b0 == bin0) {
                const uint32_t b1 = (key >> 10) & 0x7FFu;
                if (b1 > bin1) {
                    const uint32_t pos = atomicAdd(&g_mtp_sdsa_meta_batch[b].out_cnt, 1u);
                    if (pos < top_k) topk_row[pos] = (int32_t)i;
                } else if (b1 == bin1) {
                    atomicAdd(&s_hist[key & 0x3FFu], 1u);
                }
            }
        }
    };

    const uint32_t gtid   = blockIdx.x * 256u + tid;
    const uint32_t stride = gridDim.x * 256u;
    const bool vec4_ok    = ((((uintptr_t)scores_row) & 15u) == 0u);
    if (vec4_ok) {
        const uint32_t n4 = ctx_len >> 2;
        const float4*  sv = reinterpret_cast<const float4*>(scores_row);
        for (uint32_t i4 = gtid; i4 < n4; i4 += stride) {
            const float4   v    = m5_pdl_ld_f4(sv + i4);
            const uint32_t base = i4 << 2;
            handle_elem(base + 0u, v.x);
            handle_elem(base + 1u, v.y);
            handle_elem(base + 2u, v.z);
            handle_elem(base + 3u, v.w);
        }
        const uint32_t tail_base = n4 << 2;
        if (gtid < (ctx_len - tail_base)) {
            const uint32_t idx = tail_base + gtid;
            handle_elem(idx, m5_pdl_ld_f32(scores_row + idx));
        }
    } else {
        for (uint32_t i = gtid; i < ctx_len; i += stride) {
            handle_elem(i, m5_pdl_ld_f32(scores_row + i));
        }
    }
    __syncthreads();

    m5_pdl_launch_dependents();

    for (uint32_t i = tid; i < NBINS; i += 256u) {
        const uint32_t c = s_hist[i];
        if (c != 0u) atomicAdd(&g_mtp_sdsa_hist_batch[b][i], c);
    }
}

__global__ void __launch_bounds__(256) mtp_dsa_topk_emit_final_batch_kernel(
    const float* __restrict__ d_scores,
    const uint32_t* __restrict__ d_batch_meta,
    uint32_t B, uint32_t depth_off, uint32_t max_ctx, uint32_t top_k,
    int32_t* __restrict__ d_topk_indices,
    int32_t* __restrict__ d_valid_counts)
{
    const uint32_t b = blockIdx.y;
    if (b >= B) return;
    const uint32_t rel_pos = d_batch_meta[M5MtpModule::MAX_BATCH_SPEC + b] + depth_off;
    if (rel_pos >= max_ctx) return;
    const uint32_t ctx_len = rel_pos + 1u;
    if (ctx_len <= top_k) return;

    m5_pdl_wait();

    const uint32_t kth_key     = m5_pdl_ld_u32(&g_mtp_sdsa_meta_batch[b].kth_key);
    const uint32_t prefix22    = kth_key >> 10;
    const uint32_t base_gt2    = m5_pdl_ld_u32(&g_mtp_sdsa_meta_batch[b].base_gt2);
    const uint32_t base_eq     = m5_pdl_ld_u32(&g_mtp_sdsa_meta_batch[b].base_eq);
    const uint32_t eq_need     = top_k - base_eq;
    const bool     eq_overflow = (m5_pdl_ld_u32(&g_mtp_sdsa_meta_batch[b].eq_total) > eq_need);
    const float*   scores_row  = d_scores + (size_t)b * max_ctx;
    int32_t*       topk_row    = d_topk_indices + (size_t)b * top_k;

    const uint32_t gtid   = blockIdx.x * 256u + threadIdx.x;
    const uint32_t stride = gridDim.x * 256u;
    const bool vec4_ok    = ((((uintptr_t)scores_row) & 15u) == 0u);

    if (!eq_overflow) {
        auto handle_elem = [&](uint32_t i, float val) {
            const uint32_t key = mtp_sdsa_float_to_key(val);
            if ((key >> 10) == prefix22) {
                if (key > kth_key) {
                    const uint32_t pos = base_gt2 + atomicAdd(&g_mtp_sdsa_meta_batch[b].gt2_cnt, 1u);
                    if (pos < base_eq) topk_row[pos] = (int32_t)i;
                } else if (key == kth_key) {
                    const uint32_t pos = base_eq + atomicAdd(&g_mtp_sdsa_meta_batch[b].eq_cnt, 1u);
                    if (pos < top_k) topk_row[pos] = (int32_t)i;
                }
            }
        };
        if (vec4_ok) {
            const uint32_t n4 = ctx_len >> 2;
            const float4*  sv = reinterpret_cast<const float4*>(scores_row);
            for (uint32_t i4 = gtid; i4 < n4; i4 += stride) {
                const float4   v    = m5_pdl_ld_f4(sv + i4);
                const uint32_t base = i4 << 2;
                handle_elem(base + 0u, v.x);
                handle_elem(base + 1u, v.y);
                handle_elem(base + 2u, v.z);
                handle_elem(base + 3u, v.w);
            }
            const uint32_t tail_base = n4 << 2;
            if (gtid < (ctx_len - tail_base)) {
                const uint32_t idx = tail_base + gtid;
                handle_elem(idx, m5_pdl_ld_f32(scores_row + idx));
            }
        } else {
            for (uint32_t i = gtid; i < ctx_len; i += stride) {
                handle_elem(i, m5_pdl_ld_f32(scores_row + i));
            }
        }
    } else {
        /* Deterministic ascending-index tie-overflow emission (Wave 11 Track 11C). */
        if (base_eq > base_gt2) {
            auto handle_gt2 = [&](uint32_t i, float val) {
                const uint32_t key = mtp_sdsa_float_to_key(val);
                if ((key >> 10) == prefix22 && key > kth_key) {
                    const uint32_t pos = base_gt2 + atomicAdd(&g_mtp_sdsa_meta_batch[b].gt2_cnt, 1u);
                    if (pos < base_eq) topk_row[pos] = (int32_t)i;
                }
            };
            if (vec4_ok) {
                const uint32_t n4 = ctx_len >> 2;
                const float4*  sv = reinterpret_cast<const float4*>(scores_row);
                for (uint32_t i4 = gtid; i4 < n4; i4 += stride) {
                    const float4   v    = m5_pdl_ld_f4(sv + i4);
                    const uint32_t base = i4 << 2;
                    handle_gt2(base + 0u, v.x);
                    handle_gt2(base + 1u, v.y);
                    handle_gt2(base + 2u, v.z);
                    handle_gt2(base + 3u, v.w);
                }
                const uint32_t tail_base = n4 << 2;
                if (gtid < (ctx_len - tail_base)) {
                    const uint32_t idx = tail_base + gtid;
                    handle_gt2(idx, m5_pdl_ld_f32(scores_row + idx));
                }
            } else {
                for (uint32_t i = gtid; i < ctx_len; i += stride) {
                    handle_gt2(i, m5_pdl_ld_f32(scores_row + i));
                }
            }
        }
        __shared__ uint32_t s_warp_cnt[8];
        if (blockIdx.x == 0u) {
            mtp_sdsa_emit_eq_lowest_index_cta(
                scores_row, ctx_len, kth_key, eq_need, topk_row + base_eq, s_warp_cnt);
        }
    }

    m5_pdl_launch_dependents();

    if (blockIdx.x == 0u && threadIdx.x == 0u) {
        d_valid_counts[b] = (int32_t)top_k;
    }
}

/* Pass-0 score histogram helper for standalone MTP Top-K verification (single & batched). */
__global__ void __launch_bounds__(256) mtp_dsa_topk_hist0_from_scores_kernel(
    const float* __restrict__ d_scores,
    const uint32_t* __restrict__ d_meta,
    uint32_t B, uint32_t depth_off, uint32_t max_ctx, uint32_t top_k)
{
    const uint32_t b = blockIdx.y;
    if (b >= B) return;
    const uint32_t rel_pos = (B == 1u)
        ? (d_meta[1] + depth_off)
        : (d_meta[M5MtpModule::MAX_BATCH_SPEC + b] + depth_off);
    if (rel_pos >= max_ctx) return;
    const uint32_t ctx_len = rel_pos + 1u;
    if (ctx_len <= top_k) return;

    __shared__ uint32_t s_hist[2048];
    const uint32_t tid = threadIdx.x;
    for (uint32_t i = tid; i < 2048u; i += 256u) s_hist[i] = 0u;
    m5_pdl_wait();
    __syncthreads();

    const float* scores_row = d_scores + (size_t)b * max_ctx;
    const uint32_t gtid     = blockIdx.x * 256u + tid;
    const uint32_t stride   = gridDim.x * 256u;
    for (uint32_t i = gtid; i < ctx_len; i += stride) {
        atomicAdd(&s_hist[mtp_sdsa_float_to_key(m5_pdl_ld_f32(scores_row + i)) >> 21], 1u);
    }
    __syncthreads();

    m5_pdl_launch_dependents();

    uint32_t* dst = (B == 1u) ? g_mtp_sdsa_hist : g_mtp_sdsa_hist_batch[b];
    for (uint32_t i = tid; i < 2048u; i += 256u) {
        const uint32_t c = s_hist[i];
        if (c != 0u) atomicAdd(&dst[i], c);
    }
}

/* ============================================================================
 * 3. 16-Head MQA KV-Sharing Split-K Attention for MTP Draft (D=256, BF16 & FP8)
 *    + General Fallback (D != 256, e.g. synthetic D=32)
 *    - 100% CUDA-Graph-safe via device d_mtp_meta = {lane, base_rel_pos, 0, 0}.
 *    - Mirrors Sprint 5D's k_nope_mqa_decode_splitk_d256: 16 warps (512 threads)
 *      per CTA share ONE cooperative SMEM K/V tile (16x less KV bandwidth!),
 *      with dynamic Split-K across 48 SMs when n_keys > 128 and 0-overhead
 *      direct writeback when n_keys <= 128.
 * ============================================================================ */

static constexpr uint32_t MTP_ATTN_MAX_HEADS          = 32u;
static constexpr uint32_t MTP_ATTN_MAX_SLOTS          = 96u;
static constexpr uint32_t MTP_ATTN_DIRECT_THRESH      = 128u;
static constexpr uint32_t MTP_ATTN_MIN_KEYS_PER_SPLIT = 32u;

static __device__ __forceinline__ float mtp_fast_exp2f(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

static __device__ float g_mtp_split_o[MTP_ATTN_MAX_SLOTS * 16u * 256u];
static __device__ float g_mtp_split_m[MTP_ATTN_MAX_SLOTS * 16u];
static __device__ float g_mtp_split_l[MTP_ATTN_MAX_SLOTS * 16u];

template <bool KV_FP8>
__global__ void __launch_bounds__(512) mtp_mqa_decode_splitk_d256_kernel(
    const __nv_bfloat16* __restrict__ q_in,
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    const float* __restrict__ k_scale_cache,
    const float* __restrict__ v_scale_cache,
    const uint32_t* __restrict__ d_mtp_meta,
    const int32_t* __restrict__ d_topk_indices,
    const int32_t* __restrict__ d_valid_count,
    __nv_bfloat16* __restrict__ out,
    uint32_t depth_off, uint32_t max_ctx,
    uint32_t n_heads, uint32_t top_k,
    uint32_t num_splits,
    float scale)
{
    constexpr uint32_t BLOCK_N = 16u;

    const uint32_t lane_id = d_mtp_meta[0];
    const uint32_t rel_pos = d_mtp_meta[1] + depth_off;
    if (rel_pos >= max_ctx) return;

    const uint32_t split_id = blockIdx.x;
    const uint32_t hg       = blockIdx.y;

    m5_pdl_wait();

    const uint32_t ctx_len    = rel_pos + 1u;
    const int32_t  valid_cnt  = (d_topk_indices != nullptr && d_valid_count != nullptr)
                                    ? m5_pdl_ld_i32(d_valid_count)
                                    : 0;
    const bool     use_sparse = (d_topk_indices != nullptr && d_valid_count != nullptr &&
                                 valid_cnt > 0 && ctx_len > top_k);
    const uint32_t n_keys     = use_sparse ? (uint32_t)valid_cnt : ctx_len;

    const bool direct_mode = (num_splits <= 1u || n_keys <= MTP_ATTN_DIRECT_THRESH);
    uint32_t k_beg = 0u;
    uint32_t k_end = n_keys;
    if (direct_mode) {
        if (split_id > 0u) return;
    } else {
        const uint32_t active_splits = min(
            num_splits,
            (n_keys + MTP_ATTN_MIN_KEYS_PER_SPLIT - 1u) / MTP_ATTN_MIN_KEYS_PER_SPLIT);
        if (split_id >= active_splits) return;
        const uint32_t chunk = (n_keys + active_splits - 1u) / active_splits;
        k_beg = split_id * chunk;
        k_end = (k_beg + chunk < n_keys) ? (k_beg + chunk) : n_keys;
    }

    const uint32_t tid     = threadIdx.x; /* 0..511 */
    const uint32_t warp_id = tid >> 5;    /* 0..15 */
    const uint32_t lane    = tid & 31u;   /* 0..31 */
    const uint32_t h       = hg * 16u + warp_id;

    float q_reg[8];
    float o_acc[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        q_reg[i] = 0.0f;
        o_acc[i] = 0.0f;
    }

    if (h < n_heads) {
        const uint4 q4 = m5_pdl_ld_u4(reinterpret_cast<const uint4*>(q_in + (uint64_t)h * 256ull) + lane);
        q_reg[0] = bf16x2_lo_f32(q4.x);
        q_reg[1] = bf16x2_hi_f32(q4.x);
        q_reg[2] = bf16x2_lo_f32(q4.y);
        q_reg[3] = bf16x2_hi_f32(q4.y);
        q_reg[4] = bf16x2_lo_f32(q4.z);
        q_reg[5] = bf16x2_hi_f32(q4.z);
        q_reg[6] = bf16x2_lo_f32(q4.w);
        q_reg[7] = bf16x2_hi_f32(q4.w);
    }

    float m_run = -FLT_MAX;
    float l_run = 0.0f;
    const uint64_t slot_base = (uint64_t)lane_id * max_ctx;

    if constexpr (KV_FP8) {
        __shared__ __align__(16) uint4 s_k_q[BLOCK_N][16];
        __shared__ __align__(16) uint4 s_v_q[BLOCK_N][16];
        __shared__ float               s_k_sc[BLOCK_N][8];
        __shared__ float               s_v_sc[BLOCK_N][8];
        __shared__ uint8_t             s_valid[BLOCK_N];

        const bool     is_v   = (tid >= 256u);
        const uint32_t lt     = tid & 255u;
        const uint32_t load_r = lt >> 4;  /* 0..15 */
        const uint32_t load_c = lt & 15u; /* 0..15 */
        const uint32_t g32    = lane >> 2;

        const uint4* k_pool_u4 = reinterpret_cast<const uint4*>(k_cache);
        const uint4* v_pool_u4 = reinterpret_cast<const uint4*>(v_cache);

        for (uint32_t j0 = k_beg; j0 < k_end; j0 += BLOCK_N) {
            const uint32_t j = j0 + load_r;
            bool valid_row = false;
            uint64_t slot_idx = 0ull;
            if (j < k_end) {
                const int32_t key_pos = use_sparse ? m5_pdl_ld_i32(d_topk_indices + j) : (int32_t)j;
                if (key_pos >= 0 && (uint32_t)key_pos < ctx_len) {
                    valid_row = true;
                    slot_idx  = slot_base + (uint32_t)key_pos;
                }
            }
            if (!is_v && load_c == 0u) s_valid[load_r] = valid_row ? 1u : 0u;

            if (valid_row) {
                if (!is_v) {
                    s_k_q[load_r][load_c] = m5_pdl_ld_u4(k_pool_u4 + slot_idx * 16ull + load_c);
                    if ((load_c & 1u) == 0u) {
                        s_k_sc[load_r][load_c >> 1] = m5_pdl_ld_f32(k_scale_cache + slot_idx * 8ull + (load_c >> 1));
                    }
                } else {
                    s_v_q[load_r][load_c] = m5_pdl_ld_u4(v_pool_u4 + slot_idx * 16ull + load_c);
                    if ((load_c & 1u) == 0u) {
                        s_v_sc[load_r][load_c >> 1] = m5_pdl_ld_f32(v_scale_cache + slot_idx * 8ull + (load_c >> 1));
                    }
                }
            } else {
                const uint4 z = make_uint4(0u, 0u, 0u, 0u);
                if (!is_v) {
                    s_k_q[load_r][load_c] = z;
                    if ((load_c & 1u) == 0u) s_k_sc[load_r][load_c >> 1] = 0.0f;
                } else {
                    s_v_q[load_r][load_c] = z;
                    if ((load_c & 1u) == 0u) s_v_sc[load_r][load_c >> 1] = 0.0f;
                }
            }
            __syncthreads();

            if (h < n_heads) {
                #pragma unroll 4
                for (uint32_t k = 0u; k < BLOCK_N; ++k) {
                    if (s_valid[k]) {
                        const float ksc = s_k_sc[k][g32];
                        const uint2 kq2 = reinterpret_cast<const uint2*>(s_k_q[k])[lane];
                        uint32_t k01, k23, k45, k67;
                        e4m3x4_to_bf16x2x2_sm121(kq2.x, k01, k23);
                        e4m3x4_to_bf16x2x2_sm121(kq2.y, k45, k67);
                        float d8 = q_reg[0] * (bf16x2_lo_f32(k01) * ksc);
                        d8 = fmaf(q_reg[1], bf16x2_hi_f32(k01) * ksc, d8);
                        d8 = fmaf(q_reg[2], bf16x2_lo_f32(k23) * ksc, d8);
                        d8 = fmaf(q_reg[3], bf16x2_hi_f32(k23) * ksc, d8);
                        d8 = fmaf(q_reg[4], bf16x2_lo_f32(k45) * ksc, d8);
                        d8 = fmaf(q_reg[5], bf16x2_hi_f32(k45) * ksc, d8);
                        d8 = fmaf(q_reg[6], bf16x2_lo_f32(k67) * ksc, d8);
                        d8 = fmaf(q_reg[7], bf16x2_hi_f32(k67) * ksc, d8);
                        const float score = warp_sum(d8) * scale;
                        const float m_new = fmaxf(m_run, score);
                        const float alpha = (m_run > -FLT_MAX * 0.5f) ? expf(m_run - m_new) : 0.0f;
                        const float p     = expf(score - m_new);
                        l_run = l_run * alpha + p;
                        const float vsc = s_v_sc[k][g32];
                        const uint2 vq2 = reinterpret_cast<const uint2*>(s_v_q[k])[lane];
                        uint32_t v01, v23, v45, v67;
                        e4m3x4_to_bf16x2x2_sm121(vq2.x, v01, v23);
                        e4m3x4_to_bf16x2x2_sm121(vq2.y, v45, v67);
                        o_acc[0] = o_acc[0] * alpha + p * (bf16x2_lo_f32(v01) * vsc);
                        o_acc[1] = o_acc[1] * alpha + p * (bf16x2_hi_f32(v01) * vsc);
                        o_acc[2] = o_acc[2] * alpha + p * (bf16x2_lo_f32(v23) * vsc);
                        o_acc[3] = o_acc[3] * alpha + p * (bf16x2_hi_f32(v23) * vsc);
                        o_acc[4] = o_acc[4] * alpha + p * (bf16x2_lo_f32(v45) * vsc);
                        o_acc[5] = o_acc[5] * alpha + p * (bf16x2_hi_f32(v45) * vsc);
                        o_acc[6] = o_acc[6] * alpha + p * (bf16x2_lo_f32(v67) * vsc);
                        o_acc[7] = o_acc[7] * alpha + p * (bf16x2_hi_f32(v67) * vsc);
                        m_run = m_new;
                    }
                }
            }
            __syncthreads();
        }
    } else {
        __shared__ __align__(16) uint4 s_k[BLOCK_N][32];
        __shared__ __align__(16) uint4 s_v[BLOCK_N][32];
        __shared__ uint8_t             s_valid[BLOCK_N];

        const uint32_t load_r = tid >> 5;  /* 0..15 */
        const uint32_t load_c = tid & 31u; /* 0..31 */

        const uint4* k_pool_u4 = reinterpret_cast<const uint4*>(k_cache);
        const uint4* v_pool_u4 = reinterpret_cast<const uint4*>(v_cache);

        for (uint32_t j0 = k_beg; j0 < k_end; j0 += BLOCK_N) {
            const uint32_t j = j0 + load_r;
            bool valid_row = false;
            uint64_t slot_idx = 0ull;
            if (j < k_end) {
                const int32_t key_pos = use_sparse ? m5_pdl_ld_i32(d_topk_indices + j) : (int32_t)j;
                if (key_pos >= 0 && (uint32_t)key_pos < ctx_len) {
                    valid_row = true;
                    slot_idx  = slot_base + (uint32_t)key_pos;
                }
            }
            if (load_c == 0u) s_valid[load_r] = valid_row ? 1u : 0u;

            if (valid_row) {
                s_k[load_r][load_c] = m5_pdl_ld_u4(k_pool_u4 + slot_idx * 32ull + load_c);
                s_v[load_r][load_c] = m5_pdl_ld_u4(v_pool_u4 + slot_idx * 32ull + load_c);
            } else {
                const uint4 z = make_uint4(0u, 0u, 0u, 0u);
                s_k[load_r][load_c] = z;
                s_v[load_r][load_c] = z;
            }
            __syncthreads();

            if (h < n_heads) {
                #pragma unroll
                for (uint32_t jb = 0u; jb < BLOCK_N; jb += 8u) {
                    float sc[8];
                    float sub_max = -FLT_MAX;
                    #pragma unroll
                    for (uint32_t k = 0u; k < 8u; ++k) {
                        if (s_valid[jb + k]) {
                            const uint4 k4 = s_k[jb + k][lane];
                            float dot = fmaf(q_reg[0], bf16x2_lo_f32(k4.x),
                                        fmaf(q_reg[1], bf16x2_hi_f32(k4.x),
                                        fmaf(q_reg[2], bf16x2_lo_f32(k4.y),
                                        fmaf(q_reg[3], bf16x2_hi_f32(k4.y),
                                        fmaf(q_reg[4], bf16x2_lo_f32(k4.z),
                                        fmaf(q_reg[5], bf16x2_hi_f32(k4.z),
                                        fmaf(q_reg[6], bf16x2_lo_f32(k4.w),
                                             q_reg[7] * bf16x2_hi_f32(k4.w))))))));
                            dot     = warp_sum(dot) * scale;
                            sc[k]   = dot;
                            sub_max = fmaxf(sub_max, dot);
                        } else {
                            sc[k] = -FLT_MAX;
                        }
                    }
                    if (sub_max > -FLT_MAX * 0.5f) {
                        const float m_new = fmaxf(m_run, sub_max);
                        const float alpha = (m_run > -FLT_MAX * 0.5f) ? expf(m_run - m_new) : 0.0f;
                        l_run *= alpha;
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) o_acc[i] *= alpha;

                        #pragma unroll
                        for (uint32_t k = 0u; k < 8u; ++k) {
                            if (s_valid[jb + k]) {
                                const float p  = expf(sc[k] - m_new);
                                l_run         += p;
                                const uint4 v4 = s_v[jb + k][lane];
                                o_acc[0] = fmaf(p, bf16x2_lo_f32(v4.x), o_acc[0]);
                                o_acc[1] = fmaf(p, bf16x2_hi_f32(v4.x), o_acc[1]);
                                o_acc[2] = fmaf(p, bf16x2_lo_f32(v4.y), o_acc[2]);
                                o_acc[3] = fmaf(p, bf16x2_hi_f32(v4.y), o_acc[3]);
                                o_acc[4] = fmaf(p, bf16x2_lo_f32(v4.z), o_acc[4]);
                                o_acc[5] = fmaf(p, bf16x2_hi_f32(v4.z), o_acc[5]);
                                o_acc[6] = fmaf(p, bf16x2_lo_f32(v4.w), o_acc[6]);
                                o_acc[7] = fmaf(p, bf16x2_hi_f32(v4.w), o_acc[7]);
                            }
                        }
                        m_run = m_new;
                    }
                }
            }
            __syncthreads();
        }
    }

    m5_pdl_launch_dependents();

    if (h < n_heads) {
        if (direct_mode) {
            const float inv_l = (l_run > 0.0f) ? fast_rcp_f32(l_run) : 0.0f;
            const uint2 lo = pack_bf16x4(make_float4(
                o_acc[0] * inv_l, o_acc[1] * inv_l, o_acc[2] * inv_l, o_acc[3] * inv_l));
            const uint2 hi = pack_bf16x4(make_float4(
                o_acc[4] * inv_l, o_acc[5] * inv_l, o_acc[6] * inv_l, o_acc[7] * inv_l));
            reinterpret_cast<uint4*>(out + (uint64_t)h * 256ull)[lane] =
                make_uint4(lo.x, lo.y, hi.x, hi.y);
        } else {
            const uint64_t sb = ((uint64_t)hg * num_splits + split_id) * 16ull + warp_id;
            float4* o_dst = reinterpret_cast<float4*>(g_mtp_split_o + sb * 256ull);
            o_dst[lane * 2u + 0u] = make_float4(o_acc[0], o_acc[1], o_acc[2], o_acc[3]);
            o_dst[lane * 2u + 1u] = make_float4(o_acc[4], o_acc[5], o_acc[6], o_acc[7]);
            if (lane == 0u) {
                g_mtp_split_m[sb] = m_run;
                g_mtp_split_l[sb] = l_run;
            }
        }
    }
}

__global__ void __launch_bounds__(256) mtp_mqa_decode_reduce_d256_kernel(
    const uint32_t* __restrict__ d_mtp_meta,
    const int32_t* __restrict__ d_topk_indices,
    const int32_t* __restrict__ d_valid_count,
    __nv_bfloat16* __restrict__ out,
    uint32_t depth_off, uint32_t max_ctx,
    uint32_t n_heads, uint32_t top_k,
    uint32_t num_splits)
{
    const uint32_t rel_pos = d_mtp_meta[1] + depth_off;
    if (rel_pos >= max_ctx) return;

    const uint32_t h = blockIdx.x;
    if (h >= n_heads) return;

    m5_pdl_wait();

    const uint32_t ctx_len    = rel_pos + 1u;
    const int32_t  valid_cnt  = (d_topk_indices != nullptr && d_valid_count != nullptr)
                                    ? m5_pdl_ld_i32(d_valid_count)
                                    : 0;
    const bool     use_sparse = (d_topk_indices != nullptr && d_valid_count != nullptr &&
                                 valid_cnt > 0 && ctx_len > top_k);
    const uint32_t n_keys     = use_sparse ? (uint32_t)valid_cnt : ctx_len;
    if (n_keys <= MTP_ATTN_DIRECT_THRESH) return;

    const uint32_t active_splits = min(
        num_splits,
        (n_keys + MTP_ATTN_MIN_KEYS_PER_SPLIT - 1u) / MTP_ATTN_MIN_KEYS_PER_SPLIT);
    const uint32_t hg        = h >> 4;
    const uint32_t h_local   = h & 15u;
    const uint32_t base_slot = hg * num_splits;

    __shared__ float s_m[MTP_ATTN_MAX_SLOTS];
    __shared__ float s_l[MTP_ATTN_MAX_SLOTS];

    const uint32_t d = threadIdx.x;
    if (d < active_splits) {
        const uint64_t sb = (uint64_t)(base_slot + d) * 16ull + h_local;
        s_m[d] = m5_pdl_ld_f32(&g_mtp_split_m[sb]);
        s_l[d] = m5_pdl_ld_f32(&g_mtp_split_l[sb]);
    }
    __syncthreads();

    float m_max = -FLT_MAX;
    for (uint32_t s = 0u; s < active_splits; ++s) {
        m_max = fmaxf(m_max, s_m[s]);
    }

    float l_tot = 0.0f;
    float o_tot = 0.0f;
    if (m_max > -FLT_MAX * 0.5f) {
        for (uint32_t s = 0u; s < active_splits; ++s) {
            const float ms = s_m[s];
            const float ls = s_l[s];
            if (ms > -FLT_MAX * 0.5f && ls > 0.0f) {
                const float alpha = expf(ms - m_max);
                l_tot += ls * alpha;
                const uint64_t sb = (uint64_t)(base_slot + s) * 16ull + h_local;
                o_tot = fmaf(alpha, m5_pdl_ld_f32(&g_mtp_split_o[sb * 256ull + d]), o_tot);
            }
        }
    }

    const float inv_l = (l_tot > 0.0f) ? fast_rcp_f32(l_tot) : 0.0f;
    m5_pdl_launch_dependents();
    out[(uint64_t)h * 256ull + d] = __float2bfloat16_rn(o_tot * inv_l);
}

/* General Graph-Safe MTP MQA attention fallback for arbitrary head_dim != 256 (BF16 or FP8 KV). */
__global__ void __launch_bounds__(128) mtp_attn_general_devpos_kernel(
    const __nv_bfloat16* __restrict__ q_in,
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    const float* __restrict__ k_scale_cache,
    const float* __restrict__ v_scale_cache,
    const uint32_t* __restrict__ d_mtp_meta,
    const int32_t* __restrict__ d_topk_indices,
    const int32_t* __restrict__ d_valid_count,
    __nv_bfloat16* __restrict__ out,
    uint32_t depth_off, uint32_t max_ctx,
    uint32_t D, uint32_t top_k, float scale, bool kv_fp8)
{
    const uint32_t lane_id = d_mtp_meta[0];
    const uint32_t rel_pos = d_mtp_meta[1] + depth_off;
    if (rel_pos >= max_ctx) return;

    const uint32_t h   = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const __nv_bfloat16* q_row = q_in + (uint64_t)h * D;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float m_max = -FLT_MAX;
    float l_sum = 0.0f;
    __shared__ float smem[4];

    m5_pdl_wait();

    const uint32_t ctx_len    = rel_pos + 1u;
    const int32_t  valid_cnt  = (d_topk_indices != nullptr && d_valid_count != nullptr)
                                    ? m5_pdl_ld_i32(d_valid_count)
                                    : 0;
    const bool     use_sparse = (d_topk_indices != nullptr && d_valid_count != nullptr &&
                                 valid_cnt > 0 && ctx_len > top_k);
    const uint32_t n_keys     = use_sparse ? (uint32_t)valid_cnt : ctx_len;
    const uint64_t slot_base  = (uint64_t)lane_id * max_ctx;

    auto load_v = [&](uint64_t sidx, uint32_t d) -> float {
        if (!kv_fp8) {
            return __bfloat162float(m5_pdl_ld_bf16(reinterpret_cast<const __nv_bfloat16*>(v_cache) + sidx * D + d));
        }
        const float sc = m5_pdl_ld_f32(v_scale_cache + sidx * (D >> 5) + (d >> 5));
        return m5_e4m3_to_f32(mtp_pdl_ld_u8(reinterpret_cast<const uint8_t*>(v_cache) + sidx * D + d)) * sc;
    };

    for (uint32_t j = 0u; j < n_keys; ++j) {
        const int32_t key_pos = use_sparse ? m5_pdl_ld_i32(d_topk_indices + j) : (int32_t)j;
        if (key_pos < 0 || (uint32_t)key_pos >= ctx_len) continue;
        const uint64_t slot_idx = slot_base + (uint32_t)key_pos;

        float dot = 0.0f;
        for (uint32_t d = tid; d < D; d += 128u) {
            float kv_k = 0.0f;
            if (!kv_fp8) {
                kv_k = __bfloat162float(m5_pdl_ld_bf16(reinterpret_cast<const __nv_bfloat16*>(k_cache) + slot_idx * D + d));
            } else {
                const float sc = m5_pdl_ld_f32(k_scale_cache + slot_idx * (D >> 5) + (d >> 5));
                kv_k = m5_e4m3_to_f32(mtp_pdl_ld_u8(reinterpret_cast<const uint8_t*>(k_cache) + slot_idx * D + d)) * sc;
            }
            dot = fmaf(__bfloat162float(m5_pdl_ld_bf16(q_row + d)), kv_k, dot);
        }
        dot = warp_sum(dot);
        if ((tid & 31u) == 0u) smem[tid >> 5] = dot;
        __syncthreads();
        const float score = (smem[0] + smem[1] + smem[2] + smem[3]) * scale;
        __syncthreads();

        const float m_new = fmaxf(m_max, score);
        const float alpha = (l_sum > 0.0f) ? expf(m_max - m_new) : 0.0f;
        const float p     = expf(score - m_new);
        l_sum = l_sum * alpha + p;
        m_max = m_new;

        if (tid < D)         acc0 = fmaf(p, load_v(slot_idx, tid),         acc0 * alpha);
        if (tid + 128u < D)  acc1 = fmaf(p, load_v(slot_idx, tid + 128u),  acc1 * alpha);
        if (tid + 256u < D)  acc2 = fmaf(p, load_v(slot_idx, tid + 256u),  acc2 * alpha);
        if (tid + 384u < D)  acc3 = fmaf(p, load_v(slot_idx, tid + 384u),  acc3 * alpha);
    }

    const float inv_l = (l_sum > 0.0f) ? fast_rcp_f32(l_sum) : 0.0f;
    m5_pdl_launch_dependents();
    __nv_bfloat16* o_row = out + (uint64_t)h * D;
    if (tid < D)        o_row[tid]        = __float2bfloat16_rn(acc0 * inv_l);
    if (tid + 128u < D) o_row[tid + 128u] = __float2bfloat16_rn(acc1 * inv_l);
    if (tid + 256u < D) o_row[tid + 256u] = __float2bfloat16_rn(acc2 * inv_l);
    if (tid + 384u < D) o_row[tid + 384u] = __float2bfloat16_rn(acc3 * inv_l);
}

/* Track 8C: Batched (B = 2..4) 16-Head MQA KV-Sharing Split-K Attention (D=256) + Reduce + General Fallback */
template <bool KV_FP8>
__global__ void __launch_bounds__(512) mtp_mqa_decode_splitk_d256_batch_kernel(
    const __nv_bfloat16* __restrict__ q_in,
    uint32_t q_stride,
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    const float* __restrict__ k_scale_cache,
    const float* __restrict__ v_scale_cache,
    const uint32_t* __restrict__ d_batch_meta,
    const int32_t* __restrict__ d_topk_indices,
    const int32_t* __restrict__ d_valid_counts,
    __nv_bfloat16* __restrict__ out,
    uint32_t B, uint32_t depth_off, uint32_t max_ctx,
    uint32_t n_heads, uint32_t top_k,
    uint32_t num_splits, uint32_t num_hgroups,
    float scale)
{
    constexpr uint32_t BLOCK_N = 16u;

    const uint32_t split_id = blockIdx.x;
    const uint32_t b        = blockIdx.y;
    const uint32_t hg       = blockIdx.z;
    if (b >= B) return;

    const uint32_t lane_id = d_batch_meta[b];
    const uint32_t rel_pos = d_batch_meta[M5MtpModule::MAX_BATCH_SPEC + b] + depth_off;
    if (rel_pos >= max_ctx) return;

    m5_pdl_wait();

    const uint32_t ctx_len    = rel_pos + 1u;
    const int32_t  valid_cnt  = (d_topk_indices != nullptr && d_valid_counts != nullptr)
                                    ? m5_pdl_ld_i32(d_valid_counts + b)
                                    : 0;
    const bool     use_sparse = (d_topk_indices != nullptr && d_valid_counts != nullptr &&
                                 valid_cnt > 0 && ctx_len > top_k);
    const uint32_t n_keys     = use_sparse ? (uint32_t)valid_cnt : ctx_len;
    const int32_t* topk_row   = use_sparse ? (d_topk_indices + (size_t)b * top_k) : nullptr;

    const bool direct_mode = (num_splits <= 1u || n_keys <= MTP_ATTN_DIRECT_THRESH);
    uint32_t k_beg = 0u;
    uint32_t k_end = n_keys;
    if (direct_mode) {
        if (split_id > 0u) return;
    } else {
        const uint32_t active_splits = min(
            num_splits,
            (n_keys + MTP_ATTN_MIN_KEYS_PER_SPLIT - 1u) / MTP_ATTN_MIN_KEYS_PER_SPLIT);
        if (split_id >= active_splits) return;
        const uint32_t chunk = (n_keys + active_splits - 1u) / active_splits;
        k_beg = split_id * chunk;
        k_end = (k_beg + chunk < n_keys) ? (k_beg + chunk) : n_keys;
    }

    const uint32_t tid     = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane    = tid & 31u;
    const uint32_t h       = hg * 16u + warp_id;
    const uint64_t q_off   = (uint64_t)b * q_stride;
    const uint64_t out_off = (uint64_t)b * n_heads * 256ull;

    float q_reg[8];
    float o_acc[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        q_reg[i] = 0.0f;
        o_acc[i] = 0.0f;
    }

    if (h < n_heads) {
        const uint4 q4 = m5_pdl_ld_u4(reinterpret_cast<const uint4*>(q_in + q_off + (uint64_t)h * 256ull) + lane);
        q_reg[0] = bf16x2_lo_f32(q4.x);
        q_reg[1] = bf16x2_hi_f32(q4.x);
        q_reg[2] = bf16x2_lo_f32(q4.y);
        q_reg[3] = bf16x2_hi_f32(q4.y);
        q_reg[4] = bf16x2_lo_f32(q4.z);
        q_reg[5] = bf16x2_hi_f32(q4.z);
        q_reg[6] = bf16x2_lo_f32(q4.w);
        q_reg[7] = bf16x2_hi_f32(q4.w);
    }

    constexpr float LOG2E = 1.4426950408889634074f;
    constexpr float LN2   = 0.6931471805599453094f;
    const float     sc_l2e = scale * LOG2E;
    float m_run = -FLT_MAX;
    float l_run = 0.0f;
    const uint64_t slot_base = (uint64_t)lane_id * max_ctx;

    if constexpr (KV_FP8) {
        __shared__ __align__(16) uint4 s_k_q[BLOCK_N][16];
        __shared__ __align__(16) uint4 s_v_q[BLOCK_N][16];
        __shared__ float               s_k_sc[BLOCK_N][8];
        __shared__ float               s_v_sc[BLOCK_N][8];
        __shared__ uint8_t             s_valid[BLOCK_N];

        const bool     is_v   = (tid >= 256u);
        const uint32_t lt     = tid & 255u;
        const uint32_t load_r = lt >> 4;
        const uint32_t load_c = lt & 15u;
        const uint32_t g32    = lane >> 2;

        const uint4* k_pool_u4 = reinterpret_cast<const uint4*>(k_cache);
        const uint4* v_pool_u4 = reinterpret_cast<const uint4*>(v_cache);

        for (uint32_t j0 = k_beg; j0 < k_end; j0 += BLOCK_N) {
            const uint32_t j = j0 + load_r;
            bool valid_row = false;
            uint64_t slot_idx = 0ull;
            if (j < k_end) {
                const int32_t key_pos = use_sparse ? m5_pdl_ld_i32(topk_row + j) : (int32_t)j;
                if (key_pos >= 0 && (uint32_t)key_pos < ctx_len) {
                    valid_row = true;
                    slot_idx  = slot_base + (uint32_t)key_pos;
                }
            }
            if (!is_v && load_c == 0u) s_valid[load_r] = valid_row ? 1u : 0u;

            if (valid_row) {
                if (!is_v) {
                    s_k_q[load_r][load_c] = m5_pdl_ld_u4(k_pool_u4 + slot_idx * 16ull + load_c);
                    if ((load_c & 1u) == 0u) s_k_sc[load_r][load_c >> 1] = m5_pdl_ld_f32(k_scale_cache + slot_idx * 8ull + (load_c >> 1));
                } else {
                    s_v_q[load_r][load_c] = m5_pdl_ld_u4(v_pool_u4 + slot_idx * 16ull + load_c);
                    if ((load_c & 1u) == 0u) s_v_sc[load_r][load_c >> 1] = m5_pdl_ld_f32(v_scale_cache + slot_idx * 8ull + (load_c >> 1));
                }
            } else {
                const uint4 z = make_uint4(0u, 0u, 0u, 0u);
                if (!is_v) {
                    s_k_q[load_r][load_c] = z;
                    if ((load_c & 1u) == 0u) s_k_sc[load_r][load_c >> 1] = 0.0f;
                } else {
                    s_v_q[load_r][load_c] = z;
                    if ((load_c & 1u) == 0u) s_v_sc[load_r][load_c >> 1] = 0.0f;
                }
            }
            __syncthreads();

            if (h < n_heads) {
                #pragma unroll
                for (uint32_t jb = 0u; jb < BLOCK_N; jb += 8u) {
                    float sc[8];
                    float sub_max = -FLT_MAX;
                    #pragma unroll
                    for (uint32_t k = 0u; k < 8u; ++k) {
                        if (s_valid[jb + k]) {
                            const float ksc = s_k_sc[jb + k][g32];
                            const uint2 kq2 = reinterpret_cast<const uint2*>(s_k_q[jb + k])[lane];
                            uint32_t k01, k23, k45, k67;
                            e4m3x4_to_bf16x2x2_sm121(kq2.x, k01, k23);
                            e4m3x4_to_bf16x2x2_sm121(kq2.y, k45, k67);
                            float d8 = q_reg[0] * bf16x2_lo_f32(k01);
                            d8 = fmaf(q_reg[1], bf16x2_hi_f32(k01), d8);
                            d8 = fmaf(q_reg[2], bf16x2_lo_f32(k23), d8);
                            d8 = fmaf(q_reg[3], bf16x2_hi_f32(k23), d8);
                            d8 = fmaf(q_reg[4], bf16x2_lo_f32(k45), d8);
                            d8 = fmaf(q_reg[5], bf16x2_hi_f32(k45), d8);
                            d8 = fmaf(q_reg[6], bf16x2_lo_f32(k67), d8);
                            d8 = fmaf(q_reg[7], bf16x2_hi_f32(k67), d8);
                            const float score = warp_sum(d8 * ksc) * sc_l2e;
                            sc[k]   = score;
                            sub_max = fmaxf(sub_max, score);
                        } else {
                            sc[k] = -FLT_MAX;
                        }
                    }
                    if (sub_max > -FLT_MAX * 0.5f) {
                        const float m_new = fmaxf(m_run, sub_max);
                        const float alpha = (m_run > -FLT_MAX * 0.5f) ? mtp_fast_exp2f(m_run - m_new) : 0.0f;
                        l_run *= alpha;
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) o_acc[i] *= alpha;
                        #pragma unroll
                        for (uint32_t k = 0u; k < 8u; ++k) {
                            if (s_valid[jb + k]) {
                                const float p   = mtp_fast_exp2f(sc[k] - m_new);
                                l_run          += p;
                                const float pv  = p * s_v_sc[jb + k][g32];
                                const uint2 vq2 = reinterpret_cast<const uint2*>(s_v_q[jb + k])[lane];
                                uint32_t v01, v23, v45, v67;
                                e4m3x4_to_bf16x2x2_sm121(vq2.x, v01, v23);
                                e4m3x4_to_bf16x2x2_sm121(vq2.y, v45, v67);
                                o_acc[0] = fmaf(pv, bf16x2_lo_f32(v01), o_acc[0]);
                                o_acc[1] = fmaf(pv, bf16x2_hi_f32(v01), o_acc[1]);
                                o_acc[2] = fmaf(pv, bf16x2_lo_f32(v23), o_acc[2]);
                                o_acc[3] = fmaf(pv, bf16x2_hi_f32(v23), o_acc[3]);
                                o_acc[4] = fmaf(pv, bf16x2_lo_f32(v45), o_acc[4]);
                                o_acc[5] = fmaf(pv, bf16x2_hi_f32(v45), o_acc[5]);
                                o_acc[6] = fmaf(pv, bf16x2_lo_f32(v67), o_acc[6]);
                                o_acc[7] = fmaf(pv, bf16x2_hi_f32(v67), o_acc[7]);
                            }
                        }
                        m_run = m_new;
                    }
                }
            }
            __syncthreads();
        }
    } else {
        __shared__ __align__(16) uint4 s_k[BLOCK_N][32];
        __shared__ __align__(16) uint4 s_v[BLOCK_N][32];
        __shared__ uint8_t             s_valid[BLOCK_N];

        const uint32_t load_r = tid >> 5;
        const uint32_t load_c = tid & 31u;

        const uint4* k_pool_u4 = reinterpret_cast<const uint4*>(k_cache);
        const uint4* v_pool_u4 = reinterpret_cast<const uint4*>(v_cache);

        for (uint32_t j0 = k_beg; j0 < k_end; j0 += BLOCK_N) {
            const uint32_t j = j0 + load_r;
            bool valid_row = false;
            uint64_t slot_idx = 0ull;
            if (j < k_end) {
                const int32_t key_pos = use_sparse ? m5_pdl_ld_i32(topk_row + j) : (int32_t)j;
                if (key_pos >= 0 && (uint32_t)key_pos < ctx_len) {
                    valid_row = true;
                    slot_idx  = slot_base + (uint32_t)key_pos;
                }
            }
            if (load_c == 0u) s_valid[load_r] = valid_row ? 1u : 0u;

            if (valid_row) {
                s_k[load_r][load_c] = m5_pdl_ld_u4(k_pool_u4 + slot_idx * 32ull + load_c);
                s_v[load_r][load_c] = m5_pdl_ld_u4(v_pool_u4 + slot_idx * 32ull + load_c);
            } else {
                const uint4 z = make_uint4(0u, 0u, 0u, 0u);
                s_k[load_r][load_c] = z;
                s_v[load_r][load_c] = z;
            }
            __syncthreads();

            if (h < n_heads) {
                #pragma unroll
                for (uint32_t jb = 0u; jb < BLOCK_N; jb += 8u) {
                    float sc[8];
                    float sub_max = -FLT_MAX;
                    #pragma unroll
                    for (uint32_t k = 0u; k < 8u; ++k) {
                        if (s_valid[jb + k]) {
                            const uint4 k4 = s_k[jb + k][lane];
                            float dot = fmaf(q_reg[0], bf16x2_lo_f32(k4.x),
                                        fmaf(q_reg[1], bf16x2_hi_f32(k4.x),
                                        fmaf(q_reg[2], bf16x2_lo_f32(k4.y),
                                        fmaf(q_reg[3], bf16x2_hi_f32(k4.y),
                                        fmaf(q_reg[4], bf16x2_lo_f32(k4.z),
                                        fmaf(q_reg[5], bf16x2_hi_f32(k4.z),
                                        fmaf(q_reg[6], bf16x2_lo_f32(k4.w),
                                             q_reg[7] * bf16x2_hi_f32(k4.w))))))));
                            dot     = warp_sum(dot) * sc_l2e;
                            sc[k]   = dot;
                            sub_max = fmaxf(sub_max, dot);
                        } else {
                            sc[k] = -FLT_MAX;
                        }
                    }
                    if (sub_max > -FLT_MAX * 0.5f) {
                        const float m_new = fmaxf(m_run, sub_max);
                        const float alpha = (m_run > -FLT_MAX * 0.5f) ? mtp_fast_exp2f(m_run - m_new) : 0.0f;
                        l_run *= alpha;
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) o_acc[i] *= alpha;

                        #pragma unroll
                        for (uint32_t k = 0u; k < 8u; ++k) {
                            if (s_valid[jb + k]) {
                                const float p  = mtp_fast_exp2f(sc[k] - m_new);
                                l_run         += p;
                                const uint4 v4 = s_v[jb + k][lane];
                                o_acc[0] = fmaf(p, bf16x2_lo_f32(v4.x), o_acc[0]);
                                o_acc[1] = fmaf(p, bf16x2_hi_f32(v4.x), o_acc[1]);
                                o_acc[2] = fmaf(p, bf16x2_lo_f32(v4.y), o_acc[2]);
                                o_acc[3] = fmaf(p, bf16x2_hi_f32(v4.y), o_acc[3]);
                                o_acc[4] = fmaf(p, bf16x2_lo_f32(v4.z), o_acc[4]);
                                o_acc[5] = fmaf(p, bf16x2_hi_f32(v4.z), o_acc[5]);
                                o_acc[6] = fmaf(p, bf16x2_lo_f32(v4.w), o_acc[6]);
                                o_acc[7] = fmaf(p, bf16x2_hi_f32(v4.w), o_acc[7]);
                            }
                        }
                        m_run = m_new;
                    }
                }
            }
            __syncthreads();
        }
    }

    m5_pdl_launch_dependents();

    if (h < n_heads) {
        if (direct_mode) {
            const float inv_l = (l_run > 0.0f) ? fast_rcp_f32(l_run) : 0.0f;
            const uint2 lo = pack_bf16x4(make_float4(
                o_acc[0] * inv_l, o_acc[1] * inv_l, o_acc[2] * inv_l, o_acc[3] * inv_l));
            const uint2 hi = pack_bf16x4(make_float4(
                o_acc[4] * inv_l, o_acc[5] * inv_l, o_acc[6] * inv_l, o_acc[7] * inv_l));
            reinterpret_cast<uint4*>(out + out_off + (uint64_t)h * 256ull)[lane] =
                make_uint4(lo.x, lo.y, hi.x, hi.y);
        } else {
            const uint64_t sb = (((uint64_t)b * num_hgroups + hg) * num_splits + split_id) * 16ull + warp_id;
            float4* o_dst = reinterpret_cast<float4*>(g_mtp_split_o + sb * 256ull);
            o_dst[lane * 2u + 0u] = make_float4(o_acc[0], o_acc[1], o_acc[2], o_acc[3]);
            o_dst[lane * 2u + 1u] = make_float4(o_acc[4], o_acc[5], o_acc[6], o_acc[7]);
            if (lane == 0u) {
                g_mtp_split_m[sb] = (m_run > -FLT_MAX * 0.5f) ? (m_run * LN2) : -FLT_MAX;
                g_mtp_split_l[sb] = l_run;
            }
        }
    }
}

__global__ void __launch_bounds__(256) mtp_mqa_decode_reduce_d256_batch_kernel(
    const uint32_t* __restrict__ d_batch_meta,
    const int32_t* __restrict__ d_topk_indices,
    const int32_t* __restrict__ d_valid_counts,
    __nv_bfloat16* __restrict__ out,
    uint32_t B, uint32_t depth_off, uint32_t max_ctx,
    uint32_t n_heads, uint32_t top_k,
    uint32_t num_splits, uint32_t num_hgroups)
{
    const uint32_t h = blockIdx.x;
    const uint32_t b = blockIdx.y;
    if (h >= n_heads || b >= B) return;

    const uint32_t rel_pos = d_batch_meta[M5MtpModule::MAX_BATCH_SPEC + b] + depth_off;
    if (rel_pos >= max_ctx) return;

    m5_pdl_wait();

    const uint32_t ctx_len    = rel_pos + 1u;
    const int32_t  valid_cnt  = (d_topk_indices != nullptr && d_valid_counts != nullptr)
                                    ? m5_pdl_ld_i32(d_valid_counts + b)
                                    : 0;
    const bool     use_sparse = (d_topk_indices != nullptr && d_valid_counts != nullptr &&
                                 valid_cnt > 0 && ctx_len > top_k);
    const uint32_t n_keys     = use_sparse ? (uint32_t)valid_cnt : ctx_len;
    if (n_keys <= MTP_ATTN_DIRECT_THRESH) return;

    const uint32_t active_splits = min(
        num_splits,
        (n_keys + MTP_ATTN_MIN_KEYS_PER_SPLIT - 1u) / MTP_ATTN_MIN_KEYS_PER_SPLIT);
    const uint32_t hg        = h >> 4;
    const uint32_t h_local   = h & 15u;
    const uint32_t base_slot = (b * num_hgroups + hg) * num_splits;

    __shared__ float s_m[MTP_ATTN_MAX_SLOTS];
    __shared__ float s_l[MTP_ATTN_MAX_SLOTS];

    const uint32_t d = threadIdx.x;
    if (d < active_splits) {
        const uint64_t sb = (uint64_t)(base_slot + d) * 16ull + h_local;
        s_m[d] = m5_pdl_ld_f32(&g_mtp_split_m[sb]);
        s_l[d] = m5_pdl_ld_f32(&g_mtp_split_l[sb]);
    }
    __syncthreads();

    float m_max = -FLT_MAX;
    for (uint32_t s = 0u; s < active_splits; ++s) {
        m_max = fmaxf(m_max, s_m[s]);
    }

    float l_tot = 0.0f;
    float o_tot = 0.0f;
    if (m_max > -FLT_MAX * 0.5f) {
        for (uint32_t s = 0u; s < active_splits; ++s) {
            const float ms = s_m[s];
            const float ls = s_l[s];
            if (ms > -FLT_MAX * 0.5f && ls > 0.0f) {
                const float alpha = expf(ms - m_max);
                l_tot += ls * alpha;
                const uint64_t sb = (uint64_t)(base_slot + s) * 16ull + h_local;
                o_tot = fmaf(alpha, m5_pdl_ld_f32(&g_mtp_split_o[sb * 256ull + d]), o_tot);
            }
        }
    }

    const float inv_l = (l_tot > 0.0f) ? fast_rcp_f32(l_tot) : 0.0f;
    m5_pdl_launch_dependents();
    out[((uint64_t)b * n_heads + h) * 256ull + d] = __float2bfloat16_rn(o_tot * inv_l);
}

__global__ void __launch_bounds__(128) mtp_attn_general_devpos_batch_kernel(
    const __nv_bfloat16* __restrict__ q_in,
    uint32_t q_stride,
    const void* __restrict__ k_cache,
    const void* __restrict__ v_cache,
    const float* __restrict__ k_scale_cache,
    const float* __restrict__ v_scale_cache,
    const uint32_t* __restrict__ d_batch_meta,
    const int32_t* __restrict__ d_topk_indices,
    const int32_t* __restrict__ d_valid_counts,
    __nv_bfloat16* __restrict__ out,
    uint32_t B, uint32_t depth_off, uint32_t max_ctx,
    uint32_t n_heads, uint32_t D, uint32_t top_k, float scale, bool kv_fp8)
{
    const uint32_t h = blockIdx.x;
    const uint32_t b = blockIdx.y;
    if (h >= n_heads || b >= B) return;

    const uint32_t lane_id = d_batch_meta[b];
    const uint32_t rel_pos = d_batch_meta[M5MtpModule::MAX_BATCH_SPEC + b] + depth_off;
    if (rel_pos >= max_ctx) return;

    const uint32_t tid = threadIdx.x;
    const __nv_bfloat16* q_row = q_in + (uint64_t)b * q_stride + (uint64_t)h * D;

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float m_max = -FLT_MAX;
    float l_sum = 0.0f;
    __shared__ float smem[4];

    m5_pdl_wait();

    const uint32_t ctx_len    = rel_pos + 1u;
    const int32_t  valid_cnt  = (d_topk_indices != nullptr && d_valid_counts != nullptr)
                                    ? m5_pdl_ld_i32(d_valid_counts + b)
                                    : 0;
    const bool     use_sparse = (d_topk_indices != nullptr && d_valid_counts != nullptr &&
                                 valid_cnt > 0 && ctx_len > top_k);
    const uint32_t n_keys     = use_sparse ? (uint32_t)valid_cnt : ctx_len;
    const int32_t* topk_row   = use_sparse ? (d_topk_indices + (size_t)b * top_k) : nullptr;
    const uint64_t slot_base  = (uint64_t)lane_id * max_ctx;

    auto load_v = [&](uint64_t sidx, uint32_t d) -> float {
        if (!kv_fp8) {
            return __bfloat162float(m5_pdl_ld_bf16(reinterpret_cast<const __nv_bfloat16*>(v_cache) + sidx * D + d));
        }
        const float sc = m5_pdl_ld_f32(v_scale_cache + sidx * (D >> 5) + (d >> 5));
        return m5_e4m3_to_f32(mtp_pdl_ld_u8(reinterpret_cast<const uint8_t*>(v_cache) + sidx * D + d)) * sc;
    };

    for (uint32_t j = 0u; j < n_keys; ++j) {
        const int32_t key_pos = use_sparse ? m5_pdl_ld_i32(topk_row + j) : (int32_t)j;
        if (key_pos < 0 || (uint32_t)key_pos >= ctx_len) continue;
        const uint64_t slot_idx = slot_base + (uint32_t)key_pos;

        float dot = 0.0f;
        for (uint32_t d = tid; d < D; d += 128u) {
            float kv_k = 0.0f;
            if (!kv_fp8) {
                kv_k = __bfloat162float(m5_pdl_ld_bf16(reinterpret_cast<const __nv_bfloat16*>(k_cache) + slot_idx * D + d));
            } else {
                const float sc = m5_pdl_ld_f32(k_scale_cache + slot_idx * (D >> 5) + (d >> 5));
                kv_k = m5_e4m3_to_f32(mtp_pdl_ld_u8(reinterpret_cast<const uint8_t*>(k_cache) + slot_idx * D + d)) * sc;
            }
            dot = fmaf(__bfloat162float(m5_pdl_ld_bf16(q_row + d)), kv_k, dot);
        }
        dot = warp_sum(dot);
        if ((tid & 31u) == 0u) smem[tid >> 5] = dot;
        __syncthreads();
        const float score = (smem[0] + smem[1] + smem[2] + smem[3]) * scale;
        __syncthreads();

        const float m_new = fmaxf(m_max, score);
        const float alpha = (l_sum > 0.0f) ? expf(m_max - m_new) : 0.0f;
        const float p     = expf(score - m_new);
        l_sum = l_sum * alpha + p;
        m_max = m_new;

        if (tid < D)        acc0 = fmaf(p, load_v(slot_idx, tid),        acc0 * alpha);
        if (tid + 128u < D) acc1 = fmaf(p, load_v(slot_idx, tid + 128u), acc1 * alpha);
        if (tid + 256u < D) acc2 = fmaf(p, load_v(slot_idx, tid + 256u), acc2 * alpha);
        if (tid + 384u < D) acc3 = fmaf(p, load_v(slot_idx, tid + 384u), acc3 * alpha);
    }

    const float inv_l = (l_sum > 0.0f) ? fast_rcp_f32(l_sum) : 0.0f;
    m5_pdl_launch_dependents();
    __nv_bfloat16* o_row = out + ((uint64_t)b * n_heads + h) * D;
    if (tid < D)        o_row[tid]        = __float2bfloat16_rn(acc0 * inv_l);
    if (tid + 128u < D) o_row[tid + 128u] = __float2bfloat16_rn(acc1 * inv_l);
    if (tid + 256u < D) o_row[tid + 256u] = __float2bfloat16_rn(acc2 * inv_l);
    if (tid + 384u < D) o_row[tid + 384u] = __float2bfloat16_rn(acc3 * inv_l);
}

/* Fused 1-CTA (256 threads) device-pointer embed gather + enorm(e) || hnorm(h) concat
 * for H <= 4096 (H % 8 == 0, 16B aligned). Eliminates d_tok_emb round-trip and saves 1 launch/step.
 * Zero register spills (named uint4 regs, zero local memory). */
__global__ void __launch_bounds__(256) mtp_embed_enorm_hnorm_concat_u4_kernel(
    const __nv_bfloat16* __restrict__ table,
    const int32_t* __restrict__ d_tok_ptr,
    const __nv_bfloat16* __restrict__ h_in,
    const __nv_bfloat16* __restrict__ enorm_w,
    const __nv_bfloat16* __restrict__ hnorm_w,
    __nv_bfloat16* __restrict__ out_2h,
    uint32_t H, uint32_t V, float eps)
{
    const uint32_t tid   = threadIdx.x;
    const uint32_t tid2  = tid + 256u;
    const uint32_t vec_h = H >> 3; /* <= 512 (384 for H=3072) */

    /* Pre-ACQBULK prefetch of immutable enorm_w / hnorm_w (overlaps previous argmax/sample tail!). */
    const uint4* ew_src = reinterpret_cast<const uint4*>(enorm_w);
    const uint4* hw_src = reinterpret_cast<const uint4*>(hnorm_w);
    const uint4 ew0 = (tid  < vec_h) ? mtp_ld_nc_128b(ew_src + tid)  : make_uint4(0u, 0u, 0u, 0u);
    const uint4 hw0 = (tid  < vec_h) ? mtp_ld_nc_128b(hw_src + tid)  : make_uint4(0u, 0u, 0u, 0u);
    const uint4 ew1 = (tid2 < vec_h) ? mtp_ld_nc_128b(ew_src + tid2) : make_uint4(0u, 0u, 0u, 0u);
    const uint4 hw1 = (tid2 < vec_h) ? mtp_ld_nc_128b(hw_src + tid2) : make_uint4(0u, 0u, 0u, 0u);

    m5_pdl_wait_fenced((uint32_t)(H == 0xFFFFFFFFu));

    const int32_t  tok   = m5_pdl_ld_i32(d_tok_ptr);
    const bool     valid = (tok >= 0 && (uint32_t)tok < V);

    const uint4* e_src = valid ? reinterpret_cast<const uint4*>(table + (size_t)tok * H) : nullptr;
    const uint4* h_src = reinterpret_cast<const uint4*>(h_in);

    uint4 e0 = make_uint4(0u, 0u, 0u, 0u), e1 = make_uint4(0u, 0u, 0u, 0u);
    uint4 h0 = make_uint4(0u, 0u, 0u, 0u), h1 = make_uint4(0u, 0u, 0u, 0u);
    float sq_e = 0.0f, sq_h = 0.0f;

    auto acc_sq_u4 = [](const uint4& v, float acc) -> float {
        float x0 = bf16x2_lo_f32(v.x), x1 = bf16x2_hi_f32(v.x);
        float x2 = bf16x2_lo_f32(v.y), x3 = bf16x2_hi_f32(v.y);
        float x4 = bf16x2_lo_f32(v.z), x5 = bf16x2_hi_f32(v.z);
        float x6 = bf16x2_lo_f32(v.w), x7 = bf16x2_hi_f32(v.w);
        acc = fmaf(x0, x0, acc); acc = fmaf(x1, x1, acc);
        acc = fmaf(x2, x2, acc); acc = fmaf(x3, x3, acc);
        acc = fmaf(x4, x4, acc); acc = fmaf(x5, x5, acc);
        acc = fmaf(x6, x6, acc); acc = fmaf(x7, x7, acc);
        return acc;
    };

    if (tid < vec_h) {
        if (valid) e0 = e_src[tid];
        h0 = m5_pdl_ld_u4(h_src + tid);
        sq_e = acc_sq_u4(e0, sq_e);
        sq_h = acc_sq_u4(h0, sq_h);
    }
    if (tid2 < vec_h) {
        if (valid) e1 = e_src[tid2];
        h1 = m5_pdl_ld_u4(h_src + tid2);
        sq_e = acc_sq_u4(e1, sq_e);
        sq_h = acc_sq_u4(h1, sq_h);
    }

    sq_e = warp_sum(sq_e);
    sq_h = warp_sum(sq_h);
    __shared__ float s_e[8];
    __shared__ float s_h[8];
    if ((tid & 31u) == 0u) {
        s_e[tid >> 5] = sq_e;
        s_h[tid >> 5] = sq_h;
    }
    __syncthreads();

    float tot_e = 0.0f, tot_h = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        tot_e += s_e[w];
        tot_h += s_h[w];
    }
    const float inv_H = fast_rcp_f32((float)H);
    const float inv_e = rsqrtf(tot_e * inv_H + eps);
    const float inv_h = rsqrtf(tot_h * inv_H + eps);

    m5_pdl_launch_dependents();

    uint4* dst = reinterpret_cast<uint4*>(out_2h);

    auto scale_pack_u4 = [](const uint4& x, const uint4& w, float inv) -> uint4 {
        const uint2 lo = pack_bf16x4(make_float4(
            bf16x2_lo_f32(x.x) * inv * bf16x2_lo_f32(w.x),
            bf16x2_hi_f32(x.x) * inv * bf16x2_hi_f32(w.x),
            bf16x2_lo_f32(x.y) * inv * bf16x2_lo_f32(w.y),
            bf16x2_hi_f32(x.y) * inv * bf16x2_hi_f32(w.y)));
        const uint2 hi = pack_bf16x4(make_float4(
            bf16x2_lo_f32(x.z) * inv * bf16x2_lo_f32(w.z),
            bf16x2_hi_f32(x.z) * inv * bf16x2_hi_f32(w.z),
            bf16x2_lo_f32(x.w) * inv * bf16x2_lo_f32(w.w),
            bf16x2_hi_f32(x.w) * inv * bf16x2_hi_f32(w.w)));
        return make_uint4(lo.x, lo.y, hi.x, hi.y);
    };

    if (tid < vec_h) {
        dst[tid]         = scale_pack_u4(e0, ew0, inv_e);
        dst[vec_h + tid] = scale_pack_u4(h0, hw0, inv_h);
    }
    if (tid2 < vec_h) {
        dst[tid2]         = scale_pack_u4(e1, ew1, inv_e);
        dst[vec_h + tid2] = scale_pack_u4(h1, hw1, inv_h);
    }
}

/* Track 7A: Batched (M CTAs x 256 threads) 1-pass uint4 embed + enorm(e) || hnorm(h) concat
 * for H <= 4096 (H % 8 == 0, 16B aligned). Handles:
 *   - Contiguous prefill chunk with cross-chunk d_prev_h carry (m==0 -> d_prev_h, m>0 -> d_h_arr[m-1])
 *   - Contiguous prefill / verify refresh without carry (d_h_arr[m])
 *   - Scattered multi-slot AR decode (d_h_arr[d_h_slot_ids[m]])
 * Zero spills, zero local memory, zero CALL.REL. */
__global__ void __launch_bounds__(256) mtp_history_embed_enorm_hnorm_concat_u4_kernel(
    const __nv_bfloat16* __restrict__ table,
    const int32_t* __restrict__ d_tokens,
    uint32_t tok_offset,
    const __nv_bfloat16* __restrict__ d_prev_h,
    const __nv_bfloat16* __restrict__ d_h_arr,
    const uint32_t* __restrict__ d_h_slot_ids,
    const __nv_bfloat16* __restrict__ enorm_w,
    const __nv_bfloat16* __restrict__ hnorm_w,
    __nv_bfloat16* __restrict__ out_2h,
    uint32_t M, uint32_t H, uint32_t V, float eps)
{
    const uint32_t m = blockIdx.x;
    if (m >= M) return;

    const uint32_t tid   = threadIdx.x;
    const uint32_t tid2  = tid + 256u;
    const uint32_t vec_h = H >> 3; /* <= 512 */

    /* Pre-ACQBULK prefetch of immutable enorm_w / hnorm_w. */
    const uint4* ew_src = reinterpret_cast<const uint4*>(enorm_w);
    const uint4* hw_src = reinterpret_cast<const uint4*>(hnorm_w);
    const uint4 ew0 = (tid  < vec_h) ? mtp_ld_nc_128b(ew_src + tid)  : make_uint4(0u, 0u, 0u, 0u);
    const uint4 hw0 = (tid  < vec_h) ? mtp_ld_nc_128b(hw_src + tid)  : make_uint4(0u, 0u, 0u, 0u);
    const uint4 ew1 = (tid2 < vec_h) ? mtp_ld_nc_128b(ew_src + tid2) : make_uint4(0u, 0u, 0u, 0u);
    const uint4 hw1 = (tid2 < vec_h) ? mtp_ld_nc_128b(hw_src + tid2) : make_uint4(0u, 0u, 0u, 0u);

    m5_pdl_wait_fenced((uint32_t)(H == 0xFFFFFFFFu));

    const int32_t  tok   = m5_pdl_ld_i32(d_tokens + m + tok_offset);
    const bool     valid = (tok >= 0 && (uint32_t)tok < V);

    const __nv_bfloat16* h_in = nullptr;
    if (d_h_slot_ids != nullptr) {
        h_in = d_h_arr + (size_t)m5_pdl_ld_u32(d_h_slot_ids + m) * H;
    } else if (d_prev_h != nullptr) {
        h_in = (m == 0u) ? d_prev_h : (d_h_arr + (size_t)(m - 1u) * H);
    } else {
        h_in = d_h_arr + (size_t)m * H;
    }

    const uint4* e_src = valid ? reinterpret_cast<const uint4*>(table + (size_t)tok * H) : nullptr;
    const uint4* h_src = reinterpret_cast<const uint4*>(h_in);

    uint4 e0 = make_uint4(0u, 0u, 0u, 0u), e1 = make_uint4(0u, 0u, 0u, 0u);
    uint4 h0 = make_uint4(0u, 0u, 0u, 0u), h1 = make_uint4(0u, 0u, 0u, 0u);
    float sq_e = 0.0f, sq_h = 0.0f;

    auto acc_sq_u4 = [](const uint4& v, float acc) -> float {
        const float x0 = bf16x2_lo_f32(v.x), x1 = bf16x2_hi_f32(v.x);
        const float x2 = bf16x2_lo_f32(v.y), x3 = bf16x2_hi_f32(v.y);
        const float x4 = bf16x2_lo_f32(v.z), x5 = bf16x2_hi_f32(v.z);
        const float x6 = bf16x2_lo_f32(v.w), x7 = bf16x2_hi_f32(v.w);
        acc = fmaf(x0, x0, acc); acc = fmaf(x1, x1, acc);
        acc = fmaf(x2, x2, acc); acc = fmaf(x3, x3, acc);
        acc = fmaf(x4, x4, acc); acc = fmaf(x5, x5, acc);
        acc = fmaf(x6, x6, acc); acc = fmaf(x7, x7, acc);
        return acc;
    };

    if (tid < vec_h) {
        if (valid) e0 = e_src[tid];
        h0 = m5_pdl_ld_u4(h_src + tid);
        sq_e = acc_sq_u4(e0, sq_e);
        sq_h = acc_sq_u4(h0, sq_h);
    }
    if (tid2 < vec_h) {
        if (valid) e1 = e_src[tid2];
        h1 = m5_pdl_ld_u4(h_src + tid2);
        sq_e = acc_sq_u4(e1, sq_e);
        sq_h = acc_sq_u4(h1, sq_h);
    }

    sq_e = warp_sum(sq_e);
    sq_h = warp_sum(sq_h);
    __shared__ float s_e[8];
    __shared__ float s_h[8];
    if ((tid & 31u) == 0u) {
        s_e[tid >> 5] = sq_e;
        s_h[tid >> 5] = sq_h;
    }
    __syncthreads();

    float tot_e = 0.0f, tot_h = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        tot_e += s_e[w];
        tot_h += s_h[w];
    }
    const float inv_H = fast_rcp_f32((float)H);
    const float inv_e = rsqrtf(tot_e * inv_H + eps);
    const float inv_h = rsqrtf(tot_h * inv_H + eps);

    m5_pdl_launch_dependents();

    uint4* dst = reinterpret_cast<uint4*>(out_2h + (size_t)m * (2u * H));

    auto scale_pack_u4 = [](const uint4& x, const uint4& w, float inv) -> uint4 {
        const uint2 lo = pack_bf16x4(make_float4(
            bf16x2_lo_f32(x.x) * inv * bf16x2_lo_f32(w.x),
            bf16x2_hi_f32(x.x) * inv * bf16x2_hi_f32(w.x),
            bf16x2_lo_f32(x.y) * inv * bf16x2_lo_f32(w.y),
            bf16x2_hi_f32(x.y) * inv * bf16x2_hi_f32(w.y)));
        const uint2 hi = pack_bf16x4(make_float4(
            bf16x2_lo_f32(x.z) * inv * bf16x2_lo_f32(w.z),
            bf16x2_hi_f32(x.z) * inv * bf16x2_hi_f32(w.z),
            bf16x2_lo_f32(x.w) * inv * bf16x2_lo_f32(w.w),
            bf16x2_hi_f32(x.w) * inv * bf16x2_hi_f32(w.w)));
        return make_uint4(lo.x, lo.y, hi.x, hi.y);
    };

    if (tid < vec_h) {
        dst[tid]         = scale_pack_u4(e0, ew0, inv_e);
        dst[vec_h + tid] = scale_pack_u4(h0, hw0, inv_h);
    }
    if (tid2 < vec_h) {
        dst[tid2]         = scale_pack_u4(e1, ew1, inv_e);
        dst[vec_h + tid2] = scale_pack_u4(h1, hw1, inv_h);
    }
}

/* General 2-pass fallback for arbitrary H (e.g. H > 4096 on 422B Flash or unaligned). */
__global__ void __launch_bounds__(256) mtp_history_embed_enorm_hnorm_concat_general_kernel(
    const __nv_bfloat16* __restrict__ table,
    const int32_t* __restrict__ d_tokens,
    uint32_t tok_offset,
    const __nv_bfloat16* __restrict__ d_prev_h,
    const __nv_bfloat16* __restrict__ d_h_arr,
    const uint32_t* __restrict__ d_h_slot_ids,
    const __nv_bfloat16* __restrict__ enorm_w,
    const __nv_bfloat16* __restrict__ hnorm_w,
    __nv_bfloat16* __restrict__ out_2h,
    uint32_t M, uint32_t H, uint32_t V, float eps)
{
    const uint32_t m = blockIdx.x;
    if (m >= M) return;

    m5_pdl_wait();

    const uint32_t tid   = threadIdx.x;
    const int32_t  tok   = m5_pdl_ld_i32(d_tokens + m + tok_offset);
    const bool     valid = (tok >= 0 && (uint32_t)tok < V);

    const __nv_bfloat16* e_in = valid ? (table + (size_t)tok * H) : nullptr;
    const __nv_bfloat16* h_in = nullptr;
    if (d_h_slot_ids != nullptr) {
        h_in = d_h_arr + (size_t)m5_pdl_ld_u32(d_h_slot_ids + m) * H;
    } else if (d_prev_h != nullptr) {
        h_in = (m == 0u) ? d_prev_h : (d_h_arr + (size_t)(m - 1u) * H);
    } else {
        h_in = d_h_arr + (size_t)m * H;
    }

    float sq_e = 0.0f, sq_h = 0.0f;
    for (uint32_t i = tid; i < H; i += 256u) {
        const float ev = valid ? __bfloat162float(e_in[i]) : 0.0f;
        const float hv = __bfloat162float(m5_pdl_ld_bf16(h_in + i));
        sq_e = fmaf(ev, ev, sq_e);
        sq_h = fmaf(hv, hv, sq_h);
    }
    sq_e = warp_sum(sq_e);
    sq_h = warp_sum(sq_h);
    __shared__ float s_e[8];
    __shared__ float s_h[8];
    if ((tid & 31u) == 0u) {
        s_e[tid >> 5] = sq_e;
        s_h[tid >> 5] = sq_h;
    }
    __syncthreads();

    float tot_e = 0.0f, tot_h = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        tot_e += s_e[w];
        tot_h += s_h[w];
    }
    const float inv_H = fast_rcp_f32((float)H);
    const float inv_e = rsqrtf(tot_e * inv_H + eps);
    const float inv_h = rsqrtf(tot_h * inv_H + eps);

    m5_pdl_launch_dependents();

    __nv_bfloat16* dst = out_2h + (size_t)m * (2u * H);
    for (uint32_t i = tid; i < H; i += 256u) {
        const float ev = valid ? __bfloat162float(e_in[i]) : 0.0f;
        const float hv = __bfloat162float(m5_pdl_ld_bf16(h_in + i));
        dst[i]     = __float2bfloat16_rn(ev * inv_e * __bfloat162float(enorm_w[i]));
        dst[H + i] = __float2bfloat16_rn(hv * inv_h * __bfloat162float(hnorm_w[i]));
    }
}

/* Wave 15D: Fused Dual RMSNorm (B CTAs x 256 threads) sharing ONE read of d_h and ONE inv_rms:
 *   out_a = RMSNorm(x, w_a, eps)   [shortcut_input_ln -> d_routed_in]
 *   out_b = RMSNorm(x, w_b, eps)   [input_ln -> d_x_norm]
 * Replaces two launch_rmsnorm_bf16 calls (and eliminates the 11-20 us post-fork input_ln stall on attn_st). */
__global__ void __launch_bounds__(256) mtp_dual_rmsnorm_u4_kernel(
    const __nv_bfloat16* __restrict__ x_in,
    const __nv_bfloat16* __restrict__ w_a,
    const __nv_bfloat16* __restrict__ w_b,
    __nv_bfloat16* __restrict__ out_a,
    __nv_bfloat16* __restrict__ out_b,
    uint32_t B, uint32_t H, float eps)
{
    const uint32_t b = blockIdx.x;
    if (b >= B) return;
    const uint32_t tid   = threadIdx.x;
    const uint32_t tid2  = tid + 256u;
    const uint32_t vec_h = H >> 3; /* <= 512 */
    const uint4*   xv    = reinterpret_cast<const uint4*>(x_in + (size_t)b * H);
    const uint4*   wav   = reinterpret_cast<const uint4*>(w_a);
    const uint4*   wbv   = reinterpret_cast<const uint4*>(w_b);

    /* Pre-ACQBULK prefetch of both immutable norm weights (overlaps eh_proj tail!). */
    const uint4 wa0 = (tid  < vec_h) ? mtp_ld_nc_128b(wav + tid)  : make_uint4(0u, 0u, 0u, 0u);
    const uint4 wb0 = (tid  < vec_h) ? mtp_ld_nc_128b(wbv + tid)  : make_uint4(0u, 0u, 0u, 0u);
    const uint4 wa1 = (tid2 < vec_h) ? mtp_ld_nc_128b(wav + tid2) : make_uint4(0u, 0u, 0u, 0u);
    const uint4 wb1 = (tid2 < vec_h) ? mtp_ld_nc_128b(wbv + tid2) : make_uint4(0u, 0u, 0u, 0u);

    m5_pdl_wait_fenced((uint32_t)(H == 0xFFFFFFFFu));

    auto acc_sq_u4 = [](const uint4& v, float acc) -> float {
        const float x0 = bf16x2_lo_f32(v.x), x1 = bf16x2_hi_f32(v.x);
        const float x2 = bf16x2_lo_f32(v.y), x3 = bf16x2_hi_f32(v.y);
        const float x4 = bf16x2_lo_f32(v.z), x5 = bf16x2_hi_f32(v.z);
        const float x6 = bf16x2_lo_f32(v.w), x7 = bf16x2_hi_f32(v.w);
        acc = fmaf(x0, x0, acc); acc = fmaf(x1, x1, acc);
        acc = fmaf(x2, x2, acc); acc = fmaf(x3, x3, acc);
        acc = fmaf(x4, x4, acc); acc = fmaf(x5, x5, acc);
        acc = fmaf(x6, x6, acc); acc = fmaf(x7, x7, acc);
        return acc;
    };

    uint4 x0 = make_uint4(0u, 0u, 0u, 0u), x1 = make_uint4(0u, 0u, 0u, 0u);
    float sq = 0.0f;
    if (tid < vec_h)  { x0 = m5_pdl_ld_u4(xv + tid);  sq = acc_sq_u4(x0, sq); }
    if (tid2 < vec_h) { x1 = m5_pdl_ld_u4(xv + tid2); sq = acc_sq_u4(x1, sq); }

    sq = warp_sum(sq);
    __shared__ float s_red[8];
    if ((tid & 31u) == 0u) s_red[tid >> 5] = sq;
    __syncthreads();

    float tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) tot += s_red[w];
    const float inv = rsqrtf(tot * fast_rcp_f32((float)H) + eps);

    m5_pdl_launch_dependents();

    uint4* da = reinterpret_cast<uint4*>(out_a + (size_t)b * H);
    uint4* db = reinterpret_cast<uint4*>(out_b + (size_t)b * H);

    auto norm_pack_u4 = [](const uint4& x, const uint4& w, float inv_rms) -> uint4 {
        const uint2 lo = pack_bf16x4(make_float4(
            bf16x2_lo_f32(x.x) * inv_rms * bf16x2_lo_f32(w.x),
            bf16x2_hi_f32(x.x) * inv_rms * bf16x2_hi_f32(w.x),
            bf16x2_lo_f32(x.y) * inv_rms * bf16x2_lo_f32(w.y),
            bf16x2_hi_f32(x.y) * inv_rms * bf16x2_hi_f32(w.y)));
        const uint2 hi = pack_bf16x4(make_float4(
            bf16x2_lo_f32(x.z) * inv_rms * bf16x2_lo_f32(w.z),
            bf16x2_hi_f32(x.z) * inv_rms * bf16x2_hi_f32(w.z),
            bf16x2_lo_f32(x.w) * inv_rms * bf16x2_lo_f32(w.w),
            bf16x2_hi_f32(x.w) * inv_rms * bf16x2_hi_f32(w.w)));
        return make_uint4(lo.x, lo.y, hi.x, hi.y);
    };

    if (tid < vec_h) {
        da[tid] = norm_pack_u4(x0, wa0, inv);
        db[tid] = norm_pack_u4(x0, wb0, inv);
    }
    if (tid2 < vec_h) {
        da[tid2] = norm_pack_u4(x1, wa1, inv);
        db[tid2] = norm_pack_u4(x1, wb1, inv);
    }
}

/* Fused 1-CTA (256 threads) residual combine + final RMSNorm:
 *   h_new = bf16(h + moe_out), out = RMSNorm(h_new, norm_w, eps).
 * Replaces 2 launches (add_bf16 + rmsnorm) with 1 launch and 0 intermediate writes. */
__global__ void __launch_bounds__(256) mtp_add_rmsnorm_u4_kernel(
    const __nv_bfloat16* __restrict__ h_in,
    const __nv_bfloat16* __restrict__ moe_out,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out,
    uint32_t H, float eps)
{
    const uint32_t tid   = threadIdx.x;
    const uint32_t tid2  = tid + 256u;
    const uint32_t vec_h = H >> 3; /* <= 512 */
    const uint4*   hv    = reinterpret_cast<const uint4*>(h_in);
    const uint4*   mv    = reinterpret_cast<const uint4*>(moe_out);
    const uint4*   wv    = reinterpret_cast<const uint4*>(norm_w);

    /* Pre-ACQBULK prefetch of immutable final_ln_w (overlaps shared_down_proj tail!). */
    const uint4 w0 = (tid  < vec_h) ? mtp_ld_nc_128b(wv + tid)  : make_uint4(0u, 0u, 0u, 0u);
    const uint4 w1 = (tid2 < vec_h) ? mtp_ld_nc_128b(wv + tid2) : make_uint4(0u, 0u, 0u, 0u);

    m5_pdl_wait_fenced((uint32_t)(H == 0xFFFFFFFFu));

    auto combine_u4 = [](const uint4& h, const uint4& m, float& sq_acc) -> uint4 {
        auto add2_pair = [&](uint32_t hp, uint32_t mp) -> uint32_t {
            const __nv_bfloat16 r0 = __float2bfloat16_rn(bf16x2_lo_f32(hp) + bf16x2_lo_f32(mp));
            const __nv_bfloat16 r1 = __float2bfloat16_rn(bf16x2_hi_f32(hp) + bf16x2_hi_f32(mp));
            const float f0 = __bfloat162float(r0);
            const float f1 = __bfloat162float(r1);
            sq_acc = fmaf(f0, f0, fmaf(f1, f1, sq_acc));
            return (uint32_t)__bfloat16_as_ushort(r0) | ((uint32_t)__bfloat16_as_ushort(r1) << 16);
        };
        return make_uint4(
            add2_pair(h.x, m.x),
            add2_pair(h.y, m.y),
            add2_pair(h.z, m.z),
            add2_pair(h.w, m.w));
    };

    uint4 r0 = make_uint4(0u, 0u, 0u, 0u), r1 = make_uint4(0u, 0u, 0u, 0u);
    float sq = 0.0f;
    if (tid < vec_h) {
        r0 = combine_u4(m5_pdl_ld_u4(hv + tid), m5_pdl_ld_u4(mv + tid), sq);
    }
    if (tid2 < vec_h) {
        r1 = combine_u4(m5_pdl_ld_u4(hv + tid2), m5_pdl_ld_u4(mv + tid2), sq);
    }

    sq = warp_sum(sq);
    __shared__ float s_red[8];
    if ((tid & 31u) == 0u) s_red[tid >> 5] = sq;
    __syncthreads();

    float tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) tot += s_red[w];
    const float inv = rsqrtf(tot * fast_rcp_f32((float)H) + eps);

    m5_pdl_launch_dependents();

    uint4* dst = reinterpret_cast<uint4*>(out);

    auto norm_pack_u4 = [](const uint4& x, const uint4& w, float inv_rms) -> uint4 {
        const uint2 lo = pack_bf16x4(make_float4(
            bf16x2_lo_f32(x.x) * inv_rms * bf16x2_lo_f32(w.x),
            bf16x2_hi_f32(x.x) * inv_rms * bf16x2_hi_f32(w.x),
            bf16x2_lo_f32(x.y) * inv_rms * bf16x2_lo_f32(w.y),
            bf16x2_hi_f32(x.y) * inv_rms * bf16x2_hi_f32(w.y)));
        const uint2 hi = pack_bf16x4(make_float4(
            bf16x2_lo_f32(x.z) * inv_rms * bf16x2_lo_f32(w.z),
            bf16x2_hi_f32(x.z) * inv_rms * bf16x2_hi_f32(w.z),
            bf16x2_lo_f32(x.w) * inv_rms * bf16x2_lo_f32(w.w),
            bf16x2_hi_f32(x.w) * inv_rms * bf16x2_hi_f32(w.w)));
        return make_uint4(lo.x, lo.y, hi.x, hi.y);
    };

    if (tid < vec_h)  dst[tid]  = norm_pack_u4(r0, w0, inv);
    if (tid2 < vec_h) dst[tid2] = norm_pack_u4(r1, w1, inv);
}

/* Batched (B CTAs x 256 threads) fused residual combine + final RMSNorm for H <= 4096 (16B aligned). */
__global__ void __launch_bounds__(256) mtp_add_rmsnorm_u4_batch_kernel(
    const __nv_bfloat16* __restrict__ h_in,
    const __nv_bfloat16* __restrict__ moe_out,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out,
    uint32_t B, uint32_t H, float eps)
{
    const uint32_t b = blockIdx.x;
    if (b >= B) return;
    const uint32_t tid   = threadIdx.x;
    const uint32_t tid2  = tid + 256u;
    const uint32_t vec_h = H >> 3;
    const uint4*   hv    = reinterpret_cast<const uint4*>(h_in + (size_t)b * H);
    const uint4*   mv    = reinterpret_cast<const uint4*>(moe_out + (size_t)b * H);
    const uint4*   wv    = reinterpret_cast<const uint4*>(norm_w);

    const uint4 w0 = (tid  < vec_h) ? mtp_ld_nc_128b(wv + tid)  : make_uint4(0u, 0u, 0u, 0u);
    const uint4 w1 = (tid2 < vec_h) ? mtp_ld_nc_128b(wv + tid2) : make_uint4(0u, 0u, 0u, 0u);

    m5_pdl_wait_fenced((uint32_t)(H == 0xFFFFFFFFu));

    auto combine_u4 = [](const uint4& h, const uint4& m, float& sq_acc) -> uint4 {
        auto add2_pair = [&](uint32_t hp, uint32_t mp) -> uint32_t {
            const __nv_bfloat16 r0 = __float2bfloat16_rn(bf16x2_lo_f32(hp) + bf16x2_lo_f32(mp));
            const __nv_bfloat16 r1 = __float2bfloat16_rn(bf16x2_hi_f32(hp) + bf16x2_hi_f32(mp));
            const float f0 = __bfloat162float(r0);
            const float f1 = __bfloat162float(r1);
            sq_acc = fmaf(f0, f0, fmaf(f1, f1, sq_acc));
            return (uint32_t)__bfloat16_as_ushort(r0) | ((uint32_t)__bfloat16_as_ushort(r1) << 16);
        };
        return make_uint4(
            add2_pair(h.x, m.x), add2_pair(h.y, m.y),
            add2_pair(h.z, m.z), add2_pair(h.w, m.w));
    };

    uint4 r0 = make_uint4(0u, 0u, 0u, 0u), r1 = make_uint4(0u, 0u, 0u, 0u);
    float sq = 0.0f;
    if (tid < vec_h) r0 = combine_u4(m5_pdl_ld_u4(hv + tid), m5_pdl_ld_u4(mv + tid), sq);
    if (tid2 < vec_h) r1 = combine_u4(m5_pdl_ld_u4(hv + tid2), m5_pdl_ld_u4(mv + tid2), sq);

    sq = warp_sum(sq);
    __shared__ float s_red[8];
    if ((tid & 31u) == 0u) s_red[tid >> 5] = sq;
    __syncthreads();

    float tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) tot += s_red[w];
    const float inv = rsqrtf(tot * fast_rcp_f32((float)H) + eps);

    m5_pdl_launch_dependents();

    uint4* dst = reinterpret_cast<uint4*>(out + (size_t)b * H);

    auto norm_pack_u4 = [](const uint4& x, const uint4& w, float inv_rms) -> uint4 {
        const uint2 lo = pack_bf16x4(make_float4(
            bf16x2_lo_f32(x.x) * inv_rms * bf16x2_lo_f32(w.x),
            bf16x2_hi_f32(x.x) * inv_rms * bf16x2_hi_f32(w.x),
            bf16x2_lo_f32(x.y) * inv_rms * bf16x2_lo_f32(w.y),
            bf16x2_hi_f32(x.y) * inv_rms * bf16x2_hi_f32(w.y)));
        const uint2 hi = pack_bf16x4(make_float4(
            bf16x2_lo_f32(x.z) * inv_rms * bf16x2_lo_f32(w.z),
            bf16x2_hi_f32(x.z) * inv_rms * bf16x2_hi_f32(w.z),
            bf16x2_lo_f32(x.w) * inv_rms * bf16x2_lo_f32(w.w),
            bf16x2_hi_f32(x.w) * inv_rms * bf16x2_hi_f32(w.w)));
        return make_uint4(lo.x, lo.y, hi.x, hi.y);
    };

    if (tid < vec_h)  dst[tid]  = norm_pack_u4(r0, w0, inv);
    if (tid2 < vec_h) dst[tid2] = norm_pack_u4(r1, w1, inv);
}

/* Fused 1-CTA (256 threads) in-place residual add + RMSNorm:
 *   h_io = bf16(h_io + delta), out = RMSNorm(h_io, norm_w, eps).
 * Replaces launch_add_bf16 + launch_rmsnorm_bf16 with 1 launch & 1 pass over h_io. */
__global__ void __launch_bounds__(256) mtp_add_rmsnorm_inplace_u4_kernel(
    __nv_bfloat16* __restrict__ h_io,
    const __nv_bfloat16* __restrict__ delta,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out,
    uint32_t H, float eps)
{
    const uint32_t tid   = threadIdx.x;
    const uint32_t tid2  = tid + 256u;
    const uint32_t vec_h = H >> 3;
    uint4*         hv    = reinterpret_cast<uint4*>(h_io);
    const uint4*   dv    = reinterpret_cast<const uint4*>(delta);
    const uint4*   wv    = reinterpret_cast<const uint4*>(norm_w);

    const uint4 w0 = (tid  < vec_h) ? mtp_ld_nc_128b(wv + tid)  : make_uint4(0u, 0u, 0u, 0u);
    const uint4 w1 = (tid2 < vec_h) ? mtp_ld_nc_128b(wv + tid2) : make_uint4(0u, 0u, 0u, 0u);

    m5_pdl_wait_fenced((uint32_t)(H == 0xFFFFFFFFu));

    auto combine_u4 = [](const uint4& h, const uint4& d, float& sq_acc) -> uint4 {
        auto add2_pair = [&](uint32_t hp, uint32_t dp) -> uint32_t {
            const __nv_bfloat16 r0 = __float2bfloat16_rn(bf16x2_lo_f32(hp) + bf16x2_lo_f32(dp));
            const __nv_bfloat16 r1 = __float2bfloat16_rn(bf16x2_hi_f32(hp) + bf16x2_hi_f32(dp));
            const float f0 = __bfloat162float(r0);
            const float f1 = __bfloat162float(r1);
            sq_acc = fmaf(f0, f0, fmaf(f1, f1, sq_acc));
            return (uint32_t)__bfloat16_as_ushort(r0) | ((uint32_t)__bfloat16_as_ushort(r1) << 16);
        };
        return make_uint4(
            add2_pair(h.x, d.x), add2_pair(h.y, d.y),
            add2_pair(h.z, d.z), add2_pair(h.w, d.w));
    };

    uint4 r0 = make_uint4(0u, 0u, 0u, 0u), r1 = make_uint4(0u, 0u, 0u, 0u);
    float sq = 0.0f;
    if (tid < vec_h) {
        r0 = combine_u4(m5_pdl_ld_u4(hv + tid), m5_pdl_ld_u4(dv + tid), sq);
        hv[tid] = r0;
    }
    if (tid2 < vec_h) {
        r1 = combine_u4(m5_pdl_ld_u4(hv + tid2), m5_pdl_ld_u4(dv + tid2), sq);
        hv[tid2] = r1;
    }

    sq = warp_sum(sq);
    __shared__ float s_red[8];
    if ((tid & 31u) == 0u) s_red[tid >> 5] = sq;
    __syncthreads();

    float tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) tot += s_red[w];
    const float inv = rsqrtf(tot * fast_rcp_f32((float)H) + eps);

    m5_pdl_launch_dependents();

    uint4* dst = reinterpret_cast<uint4*>(out);

    auto norm_pack_u4 = [](const uint4& x, const uint4& w, float inv_rms) -> uint4 {
        const uint2 lo = pack_bf16x4(make_float4(
            bf16x2_lo_f32(x.x) * inv_rms * bf16x2_lo_f32(w.x),
            bf16x2_hi_f32(x.x) * inv_rms * bf16x2_hi_f32(w.x),
            bf16x2_lo_f32(x.y) * inv_rms * bf16x2_lo_f32(w.y),
            bf16x2_hi_f32(x.y) * inv_rms * bf16x2_hi_f32(w.y)));
        const uint2 hi = pack_bf16x4(make_float4(
            bf16x2_lo_f32(x.z) * inv_rms * bf16x2_lo_f32(w.z),
            bf16x2_hi_f32(x.z) * inv_rms * bf16x2_hi_f32(w.z),
            bf16x2_lo_f32(x.w) * inv_rms * bf16x2_lo_f32(w.w),
            bf16x2_hi_f32(x.w) * inv_rms * bf16x2_hi_f32(w.w)));
        return make_uint4(lo.x, lo.y, hi.x, hi.y);
    };

    if (tid < vec_h)  dst[tid]  = norm_pack_u4(r0, w0, inv);
    if (tid2 < vec_h) dst[tid2] = norm_pack_u4(r1, w1, inv);
}

/* Batched (B CTAs x 256 threads) fused in-place residual add + RMSNorm. */
__global__ void __launch_bounds__(256) mtp_add_rmsnorm_inplace_u4_batch_kernel(
    __nv_bfloat16* __restrict__ h_io,
    const __nv_bfloat16* __restrict__ delta,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out,
    uint32_t B, uint32_t H, float eps)
{
    const uint32_t b = blockIdx.x;
    if (b >= B) return;
    const uint32_t tid   = threadIdx.x;
    const uint32_t tid2  = tid + 256u;
    const uint32_t vec_h = H >> 3;
    uint4*         hv    = reinterpret_cast<uint4*>(h_io + (size_t)b * H);
    const uint4*   dv    = reinterpret_cast<const uint4*>(delta + (size_t)b * H);
    const uint4*   wv    = reinterpret_cast<const uint4*>(norm_w);

    const uint4 w0 = (tid  < vec_h) ? mtp_ld_nc_128b(wv + tid)  : make_uint4(0u, 0u, 0u, 0u);
    const uint4 w1 = (tid2 < vec_h) ? mtp_ld_nc_128b(wv + tid2) : make_uint4(0u, 0u, 0u, 0u);

    m5_pdl_wait_fenced((uint32_t)(H == 0xFFFFFFFFu));

    auto combine_u4 = [](const uint4& h, const uint4& d, float& sq_acc) -> uint4 {
        auto add2_pair = [&](uint32_t hp, uint32_t dp) -> uint32_t {
            const __nv_bfloat16 r0 = __float2bfloat16_rn(bf16x2_lo_f32(hp) + bf16x2_lo_f32(dp));
            const __nv_bfloat16 r1 = __float2bfloat16_rn(bf16x2_hi_f32(hp) + bf16x2_hi_f32(dp));
            const float f0 = __bfloat162float(r0);
            const float f1 = __bfloat162float(r1);
            sq_acc = fmaf(f0, f0, fmaf(f1, f1, sq_acc));
            return (uint32_t)__bfloat16_as_ushort(r0) | ((uint32_t)__bfloat16_as_ushort(r1) << 16);
        };
        return make_uint4(
            add2_pair(h.x, d.x), add2_pair(h.y, d.y),
            add2_pair(h.z, d.z), add2_pair(h.w, d.w));
    };

    uint4 r0 = make_uint4(0u, 0u, 0u, 0u), r1 = make_uint4(0u, 0u, 0u, 0u);
    float sq = 0.0f;
    if (tid < vec_h) {
        r0 = combine_u4(m5_pdl_ld_u4(hv + tid), m5_pdl_ld_u4(dv + tid), sq);
        hv[tid] = r0;
    }
    if (tid2 < vec_h) {
        r1 = combine_u4(m5_pdl_ld_u4(hv + tid2), m5_pdl_ld_u4(dv + tid2), sq);
        hv[tid2] = r1;
    }

    sq = warp_sum(sq);
    __shared__ float s_red[8];
    if ((tid & 31u) == 0u) s_red[tid >> 5] = sq;
    __syncthreads();

    float tot = 0.0f;
    #pragma unroll
    for (int w = 0; w < 8; ++w) tot += s_red[w];
    const float inv = rsqrtf(tot * fast_rcp_f32((float)H) + eps);

    m5_pdl_launch_dependents();

    uint4* dst = reinterpret_cast<uint4*>(out + (size_t)b * H);

    auto norm_pack_u4 = [](const uint4& x, const uint4& w, float inv_rms) -> uint4 {
        const uint2 lo = pack_bf16x4(make_float4(
            bf16x2_lo_f32(x.x) * inv_rms * bf16x2_lo_f32(w.x),
            bf16x2_hi_f32(x.x) * inv_rms * bf16x2_hi_f32(w.x),
            bf16x2_lo_f32(x.y) * inv_rms * bf16x2_lo_f32(w.y),
            bf16x2_hi_f32(x.y) * inv_rms * bf16x2_hi_f32(w.y)));
        const uint2 hi = pack_bf16x4(make_float4(
            bf16x2_lo_f32(x.z) * inv_rms * bf16x2_lo_f32(w.z),
            bf16x2_hi_f32(x.z) * inv_rms * bf16x2_hi_f32(w.z),
            bf16x2_lo_f32(x.w) * inv_rms * bf16x2_lo_f32(w.w),
            bf16x2_hi_f32(x.w) * inv_rms * bf16x2_hi_f32(w.w)));
        return make_uint4(lo.x, lo.y, hi.x, hi.y);
    };

    if (tid < vec_h)  dst[tid]  = norm_pack_u4(r0, w0, inv);
    if (tid2 < vec_h) dst[tid2] = norm_pack_u4(r1, w1, inv);
}

__global__ void __launch_bounds__(256) split_qkv_batch_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    __nv_bfloat16* __restrict__ q,
    __nv_bfloat16* __restrict__ k,
    __nv_bfloat16* __restrict__ v,
    uint32_t B, uint32_t q_dim, uint32_t kv_dim)
{
    const uint32_t b = blockIdx.y;
    if (b >= B) return;
    const uint32_t total = q_dim + 2u * kv_dim;
    const __nv_bfloat16* src = qkv + (size_t)b * total;
    __nv_bfloat16* dq = q + (size_t)b * q_dim;
    __nv_bfloat16* dk = k + (size_t)b * kv_dim;
    __nv_bfloat16* dv = v + (size_t)b * kv_dim;
    m5_pdl_wait();
    if (((q_dim & 7u) == 0u) && ((kv_dim & 7u) == 0u) &&
        ((((uintptr_t)src | (uintptr_t)dq | (uintptr_t)dk | (uintptr_t)dv) & 15u) == 0u)) {
        const uint32_t qv = q_dim >> 3;
        const uint32_t kv = kv_dim >> 3;
        const uint32_t vi = blockIdx.x * blockDim.x + threadIdx.x;
        if (vi >= qv + 2u * kv) return;
        const uint4 val = m5_pdl_ld_u4(reinterpret_cast<const uint4*>(src) + vi);
        m5_pdl_launch_dependents();
        if (vi < qv)            reinterpret_cast<uint4*>(dq)[vi] = val;
        else if (vi < qv + kv)  reinterpret_cast<uint4*>(dk)[vi - qv] = val;
        else                    reinterpret_cast<uint4*>(dv)[vi - qv - kv] = val;
        return;
    }
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const __nv_bfloat16 sval = m5_pdl_ld_bf16(src + i);
    m5_pdl_launch_dependents();
    if (i < q_dim)                 dq[i] = sval;
    else if (i < q_dim + kv_dim)   dk[i - q_dim] = sval;
    else                           dv[i - q_dim - kv_dim] = sval;
}

/* Transpose depth-major draft tokens [K, B] -> slot-major verify tokens [B, K] in 1 warp. */
__global__ void __launch_bounds__(32) mtp_transpose_draft_to_verify_kernel(
    const int32_t* __restrict__ d_draft_depth_major, /* [K, B] */
    int32_t* __restrict__ d_verify_slot_major,       /* [B, K] */
    uint32_t B, uint32_t K)
{
    m5_pdl_wait();
    const uint32_t total = B * K;
    for (uint32_t idx = threadIdx.x; idx < total; idx += blockDim.x) {
        const uint32_t b = idx / K;
        const uint32_t k = idx - b * K;
        d_verify_slot_major[idx] = m5_pdl_ld_i32(d_draft_depth_major + k * B + b);
    }
    m5_pdl_launch_dependents();
}

/* Device-pointer embedding gather fallback (when H > 4096 or unaligned). */
__global__ void gather_embed_from_ptr_kernel(
    const __nv_bfloat16* __restrict__ table,
    const int32_t* __restrict__ d_tok_ptr,
    __nv_bfloat16* __restrict__ out,
    uint32_t H, uint32_t V)
{
    m5_pdl_wait();
    const int32_t tok_id = m5_pdl_ld_i32(d_tok_ptr);
    const bool valid = (tok_id >= 0 && (uint32_t)tok_id < V);
    if (((H & 7u) == 0u) && ((((uintptr_t)table | (uintptr_t)out) & 15u) == 0u)) {
        const uint32_t vec_h = H >> 3;
        const uint32_t vi = blockIdx.x * blockDim.x + threadIdx.x;
        if (vi >= vec_h) return;
        uint4* dst = reinterpret_cast<uint4*>(out);
        uint4 val = make_uint4(0u, 0u, 0u, 0u);
        if (valid) {
            const uint4* src = reinterpret_cast<const uint4*>(table + (size_t)tok_id * H);
            val = src[vi];
        }
        m5_pdl_launch_dependents();
        dst[vi] = val;
        return;
    }
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < H) {
        const __nv_bfloat16 val = valid ? table[(size_t)tok_id * H + i] : __float2bfloat16_rn(0.0f);
        m5_pdl_launch_dependents();
        out[i] = val;
    }
}

__global__ void split_qkv_one_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    __nv_bfloat16* __restrict__ q,
    __nv_bfloat16* __restrict__ k,
    __nv_bfloat16* __restrict__ v,
    uint32_t q_dim, uint32_t kv_dim)
{
    const uint32_t total = q_dim + 2u * kv_dim;
    m5_pdl_wait();
    if (((q_dim & 7u) == 0u) && ((kv_dim & 7u) == 0u) &&
        ((((uintptr_t)qkv | (uintptr_t)q | (uintptr_t)k | (uintptr_t)v) & 15u) == 0u)) {
        const uint32_t qv = q_dim >> 3;
        const uint32_t kv = kv_dim >> 3;
        const uint32_t vi = blockIdx.x * blockDim.x + threadIdx.x;
        if (vi >= qv + 2u * kv) return;
        const uint4 val = m5_pdl_ld_u4(reinterpret_cast<const uint4*>(qkv) + vi);
        m5_pdl_launch_dependents();
        if (vi < qv)            reinterpret_cast<uint4*>(q)[vi] = val;
        else if (vi < qv + kv)  reinterpret_cast<uint4*>(k)[vi - qv] = val;
        else                    reinterpret_cast<uint4*>(v)[vi - qv - kv] = val;
        return;
    }
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const __nv_bfloat16 sval = m5_pdl_ld_bf16(qkv + i);
    m5_pdl_launch_dependents();
    if (i < q_dim)                 q[i] = sval;
    else if (i < q_dim + kv_dim)   k[i - q_dim] = sval;
    else                           v[i - q_dim - kv_dim] = sval;
}

/* SM121 128-bit & 256-bit streaming stores with L1::no_allocate + L2::evict_first so GDP rollback
 * and logits scatter stream 8-220 MiB without thrashing the 24 MiB L2 cache before the next draft. */
__device__ __forceinline__ void mtp_st_evict_first_128b(void* ptr, uint4 v, uint64_t l2_pol) {
#if SPARKLES_HAS_L2_CACHE_HINT
    asm volatile("st.global.L1::no_allocate.L2::cache_hint.v4.u32 [%0], {%1, %2, %3, %4}, %5;"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w), "l"(l2_pol) : "memory");
#else
    (void)l2_pol;
    asm volatile("st.global.L1::no_allocate.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(ptr), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
#endif
}

__device__ __forceinline__ void mtp_st_evict_first_256b(void* ptr, uint4 lo, uint4 hi, uint64_t l2_pol) {
#if SPARKLES_HAS_L2_CACHE_HINT && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    asm volatile("st.global.L1::no_allocate.L2::cache_hint.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8}, %9;"
                 :: "l"(ptr), "r"(lo.x), "r"(lo.y), "r"(lo.z), "r"(lo.w),
                    "r"(hi.x), "r"(hi.y), "r"(hi.z), "r"(hi.w), "l"(l2_pol) : "memory");
#else
    uint4* dst4 = reinterpret_cast<uint4*>(ptr);
    mtp_st_evict_first_128b(dst4,     lo, l2_pol);
    mtp_st_evict_first_128b(dst4 + 1, hi, l2_pol);
#endif
}

/* Fused 1-warp seen-mask update for up to 8 emitted tokens on a single slot (0 H2D copy). */
__global__ void __launch_bounds__(32) mtp_mark_seen_8_kernel(
    uint32_t* __restrict__ slot_mask,
    uint32_t V,
    uint32_t count,
    int32_t t0, int32_t t1, int32_t t2, int32_t t3,
    int32_t t4, int32_t t5, int32_t t6, int32_t t7)
{
    if (threadIdx.x != 0u) return;
    const int32_t toks[8] = {t0, t1, t2, t3, t4, t5, t6, t7};
    const uint32_t n = (count < 8u) ? count : 8u;
    for (uint32_t i = 0u; i < n; ++i) {
        const int32_t tok = toks[i];
        if (tok >= 0 && (uint32_t)tok < V) {
            slot_mask[(uint32_t)tok >> 5] |= (1u << ((uint32_t)tok & 31u));
        }
    }
}

/* Fused single-launch in-GPU batched rollback of ALL GDP layers' FP32 SSM + BF16 Conv states
 * for slot `sess` from checkpoint `ckpt_idx`. Uses SM121 L2::evict_first streaming loads & stores
 * so restoring 30+ MiB does not thrash the 24 MiB L2 cache before the next draft! */
__global__ void __launch_bounds__(256) mtp_restore_gdp_fused_kernel(
    const float* __restrict__ d_ssm_ckpts,
    float* const* __restrict__ d_ssm_ptrs,
    const __nv_bfloat16* __restrict__ d_conv_ckpts,
    __nv_bfloat16* const* __restrict__ d_conv_ptrs,
    uint32_t num_layers,
    uint32_t sess,
    uint32_t ckpt_idx,
    uint32_t ssm_elems,
    uint32_t conv_elems,
    uint32_t ssm_ctas)
{
    const uint32_t g = blockIdx.y;
    if (g >= num_layers) return;

    const uint64_t l2_pol = l2_evict_first_policy();
    if (blockIdx.x < ssm_ctas) {
        if (d_ssm_ckpts == nullptr || d_ssm_ptrs == nullptr || ssm_elems == 0u) return;
        const float* src = d_ssm_ckpts + ((uint64_t)ckpt_idx * num_layers + g) * ssm_elems;
        float*       dst = d_ssm_ptrs[g] + (uint64_t)sess * ssm_elems;
        if (((ssm_elems & 7u) == 0u) && ((((uintptr_t)src | (uintptr_t)dst) & 31u) == 0u)) {
            const uint32_t n8  = ssm_elems >> 3;
            const uint4*   s4  = reinterpret_cast<const uint4*>(src);
            uint4*         d4  = reinterpret_cast<uint4*>(dst);
            const uint32_t str = ssm_ctas * 256u;
            uint32_t i = blockIdx.x * 256u + threadIdx.x;
            for (; i + 3u * str < n8; i += 4u * str) {
                uint4 lo0, hi0, lo1, hi1, lo2, hi2, lo3, hi3;
                m5_ld_evict_first_256b(s4 + (size_t)(i + 0u * str) * 2u, l2_pol, lo0, hi0);
                m5_ld_evict_first_256b(s4 + (size_t)(i + 1u * str) * 2u, l2_pol, lo1, hi1);
                m5_ld_evict_first_256b(s4 + (size_t)(i + 2u * str) * 2u, l2_pol, lo2, hi2);
                m5_ld_evict_first_256b(s4 + (size_t)(i + 3u * str) * 2u, l2_pol, lo3, hi3);
                mtp_st_evict_first_256b(d4 + (size_t)(i + 0u * str) * 2u, lo0, hi0, l2_pol);
                mtp_st_evict_first_256b(d4 + (size_t)(i + 1u * str) * 2u, lo1, hi1, l2_pol);
                mtp_st_evict_first_256b(d4 + (size_t)(i + 2u * str) * 2u, lo2, hi2, l2_pol);
                mtp_st_evict_first_256b(d4 + (size_t)(i + 3u * str) * 2u, lo3, hi3, l2_pol);
            }
            for (; i < n8; i += str) {
                uint4 lo, hi;
                m5_ld_evict_first_256b(s4 + (size_t)i * 2u, l2_pol, lo, hi);
                mtp_st_evict_first_256b(d4 + (size_t)i * 2u, lo, hi, l2_pol);
            }
        } else if (((ssm_elems & 3u) == 0u) && ((((uintptr_t)src | (uintptr_t)dst) & 15u) == 0u)) {
            const uint32_t n4  = ssm_elems >> 2;
            const uint4*   s4  = reinterpret_cast<const uint4*>(src);
            uint4*         d4  = reinterpret_cast<uint4*>(dst);
            const uint32_t str = ssm_ctas * 256u;
            for (uint32_t i = blockIdx.x * 256u + threadIdx.x; i < n4; i += str) {
                mtp_st_evict_first_128b(d4 + i, m5_ld_evict_first_128b(s4 + i, l2_pol), l2_pol);
            }
        } else {
            const uint32_t str = ssm_ctas * 256u;
            for (uint32_t i = blockIdx.x * 256u + threadIdx.x; i < ssm_elems; i += str) {
                dst[i] = src[i];
            }
        }
    } else {
        if (d_conv_ckpts == nullptr || d_conv_ptrs == nullptr || conv_elems == 0u) return;
        const uint32_t c_bx   = blockIdx.x - ssm_ctas;
        const uint32_t c_ctas = gridDim.x - ssm_ctas;
        const __nv_bfloat16* src = d_conv_ckpts + ((uint64_t)ckpt_idx * num_layers + g) * conv_elems;
        __nv_bfloat16*       dst = d_conv_ptrs[g] + (uint64_t)sess * conv_elems;
        if (((conv_elems & 15u) == 0u) && ((((uintptr_t)src | (uintptr_t)dst) & 31u) == 0u)) {
            const uint32_t n16 = conv_elems >> 4;
            const uint4*   s4  = reinterpret_cast<const uint4*>(src);
            uint4*         d4  = reinterpret_cast<uint4*>(dst);
            const uint32_t str = c_ctas * 256u;
            for (uint32_t i = c_bx * 256u + threadIdx.x; i < n16; i += str) {
                uint4 lo, hi;
                m5_ld_evict_first_256b(s4 + (size_t)i * 2u, l2_pol, lo, hi);
                mtp_st_evict_first_256b(d4 + (size_t)i * 2u, lo, hi, l2_pol);
            }
        } else if (((conv_elems & 7u) == 0u) && ((((uintptr_t)src | (uintptr_t)dst) & 15u) == 0u)) {
            const uint32_t n8  = conv_elems >> 3;
            const uint4*   s8  = reinterpret_cast<const uint4*>(src);
            uint4*         d8  = reinterpret_cast<uint4*>(dst);
            const uint32_t str = c_ctas * 256u;
            for (uint32_t i = c_bx * 256u + threadIdx.x; i < n8; i += str) {
                mtp_st_evict_first_128b(d8 + i, m5_ld_evict_first_128b(s8 + i, l2_pol), l2_pol);
            }
        } else {
            const uint32_t str = c_ctas * 256u;
            for (uint32_t i = c_bx * 256u + threadIdx.x; i < conv_elems; i += str) {
                dst[i] = src[i];
            }
        }
    }
}

void mtp_restore_gdp_checkpoint(M5MtpModule* mtp, uint32_t sess, uint32_t ckpt_idx, cudaStream_t st) {
    if (!mtp || mtp->num_gdp_layers == 0u || ckpt_idx >= mtp->gdp_ckpt_max_steps) return;
    const bool use_deep = (ckpt_idx >= mtp->gdp_ckpt_base_steps);
    const float* ssm_src_base = use_deep ? mtp->d_gdp_deep_ssm_ckpts : mtp->d_gdp_ssm_ckpts;
    const __nv_bfloat16* conv_src_base = use_deep ? mtp->d_gdp_deep_conv_ckpts : mtp->d_gdp_conv_ckpts;
    const uint32_t local_idx = use_deep ? (ckpt_idx - mtp->gdp_ckpt_base_steps) : ckpt_idx;
    const bool do_ssm  = (ssm_src_base && mtp->d_gdp_ssm_ptrs && mtp->gdp_ssm_elems > 0u);
    const bool do_conv = (conv_src_base && mtp->d_gdp_conv_ptrs && mtp->gdp_conv_elems > 0u);
    if (!do_ssm && !do_conv) return;
    const uint32_t ssm_ctas  = do_ssm  ? std::max(1u, std::min((mtp->gdp_ssm_elems  + 2047u) / 2048u, 16u)) : 0u;
    const uint32_t conv_ctas = do_conv ? std::max(1u, std::min((mtp->gdp_conv_elems + 4095u) / 4096u, 2u))  : 0u;
    mtp_restore_gdp_fused_kernel<<<dim3(ssm_ctas + conv_ctas, mtp->num_gdp_layers), 256u, 0, st>>>(
        do_ssm  ? ssm_src_base  : nullptr,
        do_ssm  ? mtp->d_gdp_ssm_ptrs   : nullptr,
        do_conv ? conv_src_base : nullptr,
        do_conv ? mtp->d_gdp_conv_ptrs  : nullptr,
        mtp->num_gdp_layers, sess, local_idx,
        mtp->gdp_ssm_elems, mtp->gdp_conv_elems, ssm_ctas);
}

/* Batched single-launch in-GPU rollback of ALL rejected slots' GDP SSM + Conv states.
 * d_rb_meta layout: [rb * 3 + 0] = sess, [rb * 3 + 1] = batch_slot_b, [rb * 3 + 2] = ckpt_idx. */
__global__ void __launch_bounds__(256) mtp_restore_gdp_batch_fused_kernel(
    const float* __restrict__ d_ssm_ckpts,
    float* const* __restrict__ d_ssm_ptrs,
    const __nv_bfloat16* __restrict__ d_conv_ckpts,
    __nv_bfloat16* const* __restrict__ d_conv_ptrs,
    const uint32_t* __restrict__ d_rb_meta,
    uint32_t n_rb,
    uint32_t num_layers,
    uint32_t max_steps,
    uint32_t ssm_elems,
    uint32_t conv_elems,
    uint32_t ssm_ctas)
{
    const uint32_t g  = blockIdx.y;
    const uint32_t rb = blockIdx.z;
    if (g >= num_layers || rb >= n_rb) return;

    const uint32_t sess     = d_rb_meta[rb * 3u + 0u];
    const uint32_t batch_b  = d_rb_meta[rb * 3u + 1u];
    const uint32_t ckpt_idx = d_rb_meta[rb * 3u + 2u];
    const uint64_t l2_pol   = l2_evict_first_policy();

    if (blockIdx.x < ssm_ctas) {
        if (d_ssm_ckpts == nullptr || d_ssm_ptrs == nullptr || ssm_elems == 0u) return;
        const uint64_t off = (((uint64_t)batch_b * max_steps + ckpt_idx) * num_layers + g) * ssm_elems;
        const float* src = d_ssm_ckpts + off;
        float*       dst = d_ssm_ptrs[g] + (uint64_t)sess * ssm_elems;
        if (((ssm_elems & 7u) == 0u) && ((((uintptr_t)src | (uintptr_t)dst) & 31u) == 0u)) {
            const uint32_t n8  = ssm_elems >> 3;
            const uint4*   s4  = reinterpret_cast<const uint4*>(src);
            uint4*         d4  = reinterpret_cast<uint4*>(dst);
            const uint32_t str = ssm_ctas * 256u;
            uint32_t i = blockIdx.x * 256u + threadIdx.x;
            for (; i + 3u * str < n8; i += 4u * str) {
                uint4 lo0, hi0, lo1, hi1, lo2, hi2, lo3, hi3;
                m5_ld_evict_first_256b(s4 + (size_t)(i + 0u * str) * 2u, l2_pol, lo0, hi0);
                m5_ld_evict_first_256b(s4 + (size_t)(i + 1u * str) * 2u, l2_pol, lo1, hi1);
                m5_ld_evict_first_256b(s4 + (size_t)(i + 2u * str) * 2u, l2_pol, lo2, hi2);
                m5_ld_evict_first_256b(s4 + (size_t)(i + 3u * str) * 2u, l2_pol, lo3, hi3);
                mtp_st_evict_first_256b(d4 + (size_t)(i + 0u * str) * 2u, lo0, hi0, l2_pol);
                mtp_st_evict_first_256b(d4 + (size_t)(i + 1u * str) * 2u, lo1, hi1, l2_pol);
                mtp_st_evict_first_256b(d4 + (size_t)(i + 2u * str) * 2u, lo2, hi2, l2_pol);
                mtp_st_evict_first_256b(d4 + (size_t)(i + 3u * str) * 2u, lo3, hi3, l2_pol);
            }
            for (; i < n8; i += str) {
                uint4 lo, hi;
                m5_ld_evict_first_256b(s4 + (size_t)i * 2u, l2_pol, lo, hi);
                mtp_st_evict_first_256b(d4 + (size_t)i * 2u, lo, hi, l2_pol);
            }
        } else if (((ssm_elems & 3u) == 0u) && ((((uintptr_t)src | (uintptr_t)dst) & 15u) == 0u)) {
            const uint32_t n4  = ssm_elems >> 2;
            const uint4*   s4  = reinterpret_cast<const uint4*>(src);
            uint4*         d4  = reinterpret_cast<uint4*>(dst);
            const uint32_t str = ssm_ctas * 256u;
            for (uint32_t i = blockIdx.x * 256u + threadIdx.x; i < n4; i += str) {
                mtp_st_evict_first_128b(d4 + i, m5_ld_evict_first_128b(s4 + i, l2_pol), l2_pol);
            }
        } else {
            const uint32_t str = ssm_ctas * 256u;
            for (uint32_t i = blockIdx.x * 256u + threadIdx.x; i < ssm_elems; i += str) {
                dst[i] = src[i];
            }
        }
    } else {
        if (d_conv_ckpts == nullptr || d_conv_ptrs == nullptr || conv_elems == 0u) return;
        const uint32_t c_bx   = blockIdx.x - ssm_ctas;
        const uint32_t c_ctas = gridDim.x - ssm_ctas;
        const uint64_t off = (((uint64_t)batch_b * max_steps + ckpt_idx) * num_layers + g) * conv_elems;
        const __nv_bfloat16* src = d_conv_ckpts + off;
        __nv_bfloat16*       dst = d_conv_ptrs[g] + (uint64_t)sess * conv_elems;
        if (((conv_elems & 15u) == 0u) && ((((uintptr_t)src | (uintptr_t)dst) & 31u) == 0u)) {
            const uint32_t n16 = conv_elems >> 4;
            const uint4*   s4  = reinterpret_cast<const uint4*>(src);
            uint4*         d4  = reinterpret_cast<uint4*>(dst);
            const uint32_t str = c_ctas * 256u;
            for (uint32_t i = c_bx * 256u + threadIdx.x; i < n16; i += str) {
                uint4 lo, hi;
                m5_ld_evict_first_256b(s4 + (size_t)i * 2u, l2_pol, lo, hi);
                mtp_st_evict_first_256b(d4 + (size_t)i * 2u, lo, hi, l2_pol);
            }
        } else if (((conv_elems & 7u) == 0u) && ((((uintptr_t)src | (uintptr_t)dst) & 15u) == 0u)) {
            const uint32_t n8  = conv_elems >> 3;
            const uint4*   s8  = reinterpret_cast<const uint4*>(src);
            uint4*         d8  = reinterpret_cast<uint4*>(dst);
            const uint32_t str = c_ctas * 256u;
            for (uint32_t i = c_bx * 256u + threadIdx.x; i < n8; i += str) {
                mtp_st_evict_first_128b(d8 + i, m5_ld_evict_first_128b(s8 + i, l2_pol), l2_pol);
            }
        } else {
            const uint32_t str = c_ctas * 256u;
            for (uint32_t i = c_bx * 256u + threadIdx.x; i < conv_elems; i += str) {
                dst[i] = src[i];
            }
        }
    }
}

void mtp_restore_gdp_checkpoints_batch(M5MtpModule* mtp, uint32_t n_rb, cudaStream_t st) {
    if (!mtp || mtp->num_gdp_layers == 0u || n_rb == 0u || !mtp->d_rb_meta) return;
    const bool do_ssm  = (mtp->d_gdp_ssm_ckpts && mtp->d_gdp_ssm_ptrs && mtp->gdp_ssm_elems > 0u);
    const bool do_conv = (mtp->d_gdp_conv_ckpts && mtp->d_gdp_conv_ptrs && mtp->gdp_conv_elems > 0u);
    if (!do_ssm && !do_conv) return;
    const uint32_t ssm_ctas  = do_ssm  ? std::max(1u, std::min((mtp->gdp_ssm_elems  + 4095u) / 4096u, 16u)) : 0u;
    const uint32_t conv_ctas = do_conv ? std::max(1u, std::min((mtp->gdp_conv_elems + 4095u) / 4096u, 2u)) : 0u;
    mtp_restore_gdp_batch_fused_kernel<<<dim3(ssm_ctas + conv_ctas, mtp->num_gdp_layers, n_rb), 256u, 0, st>>>(
        do_ssm  ? mtp->d_gdp_ssm_ckpts  : nullptr,
        do_ssm  ? mtp->d_gdp_ssm_ptrs   : nullptr,
        do_conv ? mtp->d_gdp_conv_ckpts : nullptr,
        do_conv ? mtp->d_gdp_conv_ptrs  : nullptr,
        mtp->d_rb_meta, n_rb, mtp->num_gdp_layers, mtp->gdp_ckpt_base_steps,
        mtp->gdp_ssm_elems, mtp->gdp_conv_elems, ssm_ctas);
}

/* Single-launch batched scatter of final accepted hidden rows into BOTH eng->d_slot_hidden & mtp->slot_hidden,
 * fused with optional batched seen-mask updates (eliminates mtp_mark_seen_batch_kernel launch!). */
__global__ void __launch_bounds__(256) mtp_scatter_accepted_hidden_kernel(
    const __nv_bfloat16* __restrict__ d_v_hidden,
    __nv_bfloat16* __restrict__ d_eng_slot_hidden,
    __nv_bfloat16* __restrict__ d_mtp_slot_hidden,
    const uint32_t* __restrict__ d_slot_ids,
    const uint32_t* __restrict__ d_row_idx,
    uint32_t B, uint32_t H,
    uint32_t* __restrict__ d_seen_masks = nullptr,
    uint32_t mask_words = 0u,
    uint32_t V = 0u,
    const uint32_t* __restrict__ d_mark_pairs = nullptr,
    uint32_t n_mark = 0u)
{
    const uint32_t b = blockIdx.y;
    if (b >= B) return;
    if (blockIdx.x == 0u && b == 0u && d_seen_masks != nullptr && d_mark_pairs != nullptr && n_mark > 0u) {
        for (uint32_t i = threadIdx.x; i < n_mark; i += blockDim.x) {
            const uint32_t slot = d_mark_pairs[i * 2u + 0u];
            const uint32_t tok  = d_mark_pairs[i * 2u + 1u];
            if (tok < V) {
                atomicOr(&d_seen_masks[(size_t)slot * mask_words + (tok >> 5)], 1u << (tok & 31u));
            }
        }
    }
    const uint32_t slot = d_slot_ids[b];
    const uint32_t row  = d_row_idx[b];
    const __nv_bfloat16* src = d_v_hidden + (size_t)row * H;
    __nv_bfloat16* dst_e     = d_eng_slot_hidden + (size_t)slot * H;
    __nv_bfloat16* dst_m     = d_mtp_slot_hidden + (size_t)slot * H;
    const uint32_t tid    = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    if (((H & 7u) == 0u) && ((((uintptr_t)src | (uintptr_t)dst_e | (uintptr_t)dst_m) & 15u) == 0u)) {
        const uint32_t vdim = H >> 3;
        const uint4* sv = reinterpret_cast<const uint4*>(src);
        uint4*       de = reinterpret_cast<uint4*>(dst_e);
        uint4*       dm = reinterpret_cast<uint4*>(dst_m);
        for (uint32_t i = tid; i < vdim; i += stride) {
            const uint4 val = sv[i];
            de[i] = val;
            dm[i] = val;
        }
    } else {
        for (uint32_t i = tid; i < H; i += stride) {
            const __nv_bfloat16 val = src[i];
            dst_e[i] = val;
            dst_m[i] = val;
        }
    }
}

/* Single-launch batched scatter of final accepted logits rows into eng->d_last_logits.
 * Uses SM121 256-bit L1::no_allocate + L2::evict_first streaming so copying B * 1 MiB
 * does not evict hot MTP weights from the 24 MiB L2 cache before the next draft round. */
__global__ void __launch_bounds__(256) mtp_scatter_accepted_logits_kernel(
    const float* __restrict__ d_v_logits,
    float* __restrict__ d_last_logits,
    const uint32_t* __restrict__ d_slot_ids,
    const uint32_t* __restrict__ d_row_idx,
    uint32_t B, uint32_t V)
{
    const uint32_t b = blockIdx.y;
    if (b >= B) return;
    const uint32_t slot = d_slot_ids[b];
    const uint32_t row  = d_row_idx[b];
    const float* src = d_v_logits + (size_t)row * V;
    float*       dst = d_last_logits + (size_t)slot * V;
    const uint32_t tid    = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    const uint64_t l2_pol = l2_evict_first_policy();
    if (((V & 7u) == 0u) && ((((uintptr_t)src | (uintptr_t)dst) & 31u) == 0u)) {
        const uint32_t v8 = V >> 3;
        const uint4* sv = reinterpret_cast<const uint4*>(src);
        uint4*       dv = reinterpret_cast<uint4*>(dst);
        for (uint32_t i = tid; i < v8; i += stride) {
            uint4 lo, hi;
            m5_ld_evict_first_256b(sv + (size_t)i * 2u, l2_pol, lo, hi);
            mtp_st_evict_first_256b(dv + (size_t)i * 2u, lo, hi, l2_pol);
        }
    } else if (((V & 3u) == 0u) && ((((uintptr_t)src | (uintptr_t)dst) & 15u) == 0u)) {
        const uint32_t vdim = V >> 2;
        const uint4* sv = reinterpret_cast<const uint4*>(src);
        uint4*       dv = reinterpret_cast<uint4*>(dst);
        for (uint32_t i = tid; i < vdim; i += stride) {
            mtp_st_evict_first_128b(dv + i, m5_ld_evict_first_128b(sv + i, l2_pol), l2_pol);
        }
    } else {
        for (uint32_t i = tid; i < V; i += stride) dst[i] = src[i];
    }
}

static constexpr uint32_t M5_MTP_TEKKEN_DRAFT_VOCAB    = 65536u;
static constexpr uint32_t M5_MTP_Q2_DRAFT_D0_VOCAB_DEF = 196608u;
static constexpr uint32_t M5_MTP_Q2_DRAFT_D1_VOCAB_DEF = 65536u;

static inline float host_philox_u01(uint64_t seed, uint64_t counter, uint32_t salt) {
    uint64_t x = seed ^ (counter * 0x9E3779B97F4A7C15ull) ^ ((uint64_t)salt * 0xBF58476D1CE4E5B9ull);
    x ^= x >> 30; x *= 0xBF58476D1CE4E5B9ull;
    x ^= x >> 27; x *= 0x94D049BB133111EBull;
    x ^= x >> 31;
    return (float)((x >> 40) & 0xFFFFFFu) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ float mtp_dev_philox_u01(uint64_t seed, uint64_t counter, uint32_t salt) {
    uint64_t x = seed ^ (counter * 0x9E3779B97F4A7C15ull) ^ ((uint64_t)salt * 0xBF58476D1CE4E5B9ull);
    x ^= x >> 30; x *= 0xBF58476D1CE4E5B9ull;
    x ^= x >> 27; x *= 0x94D049BB133111EBull;
    x ^= x >> 31;
    return (float)((x >> 40) & 0xFFFFFFu) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ bool mtp_sp_needs_topkp_filter(
    const M5SamplingParams& sp, uint32_t V_full)
{
    if (sp.temperature <= 0.0f || sp.top_k == 1u) return false;
    const bool use_topk = (sp.top_k > 1u && sp.top_k < V_full);
    const bool use_topp = (sp.top_p > 0.0f && sp.top_p < 1.0f);
    return use_topk || use_topp;
}

__device__ __forceinline__ uint32_t mtp_w_to_exp_bin(float w) {
    /* bin 0: w >= 1.0f; bin k (1..30): w in [2^-k, 2^{-(k-1)}); bin 31: 0 < w < 2^-30 */
    if (w >= 1.0f) return 0u;
    const uint32_t exp_bits = (__float_as_uint(w) >> 23) & 0xFFu;
    const uint32_t k = (exp_bits < 127u) ? (127u - exp_bits) : 0u;
    return (k < 31u) ? k : 31u;
}

__device__ __forceinline__ uint32_t mtp_initial_collect_bin(const M5SamplingParams& sp) {
    /* min_p > 0: collect all lv >= thr_minp (bins 0..31); min_p == 0: collect bins 0..11 (w >= 2^-11). */
    return (sp.min_p > 0.0f) ? 31u : 11u;
}

/* Multi-CTA (32 blocks x R rows) vectorized float4 max + argmax per row.
 * Zero CALL.REL, zero spills, works for any V >= 1 (including small synthetic vocabs).
 * Also zeroes per-row candidate/histogram/overflow scratch in block 0 (zero extra memset launches). */
__global__ void __launch_bounds__(256) mtp_row_max_p1_kernel(
    const float* __restrict__ logits,
    uint32_t V, uint32_t row_stride,
    float* __restrict__ d_blk_max,
    int32_t* __restrict__ d_blk_argmax,
    uint32_t* __restrict__ d_cand_cnt,
    uint32_t* __restrict__ d_cand_cnt2,
    uint32_t* __restrict__ d_bin_cnt,
    float* __restrict__ d_bin_sum,
    uint32_t* __restrict__ d_row_ovf)
{
    const uint32_t b = blockIdx.x; /* 0..31 */
    const uint32_t r = blockIdx.y; /* 0..R-1 */
    const uint32_t tid = threadIdx.x;

    const uint32_t chunk = (V + 31u) >> 5;
    const uint32_t beg   = b * chunk;
    const uint32_t end   = (beg + chunk < V) ? (beg + chunk) : V;

    const float* row = logits + (size_t)r * row_stride;
    float   best_v = -FLT_MAX;
    int32_t best_i = (int32_t)V;

    m5_pdl_wait();

    if (b == 0u && d_cand_cnt != nullptr) {
        if (tid == 0u) {
            d_cand_cnt[r]  = 0u;
            d_cand_cnt2[r] = 0u;
            d_row_ovf[r]   = 0u;
        }
        if (tid < 32u) {
            d_bin_cnt[r * 32u + tid] = 0u;
            d_bin_sum[r * 32u + tid] = 0.0f;
        }
    }

    const bool vec_ok = (((uintptr_t)row & 15u) == 0u) && ((beg & 3u) == 0u);
    if (vec_ok && end >= beg + 4u) {
        const uint32_t end4 = beg + ((end - beg) & ~3u);
        const float4* row4  = reinterpret_cast<const float4*>(row);
        for (uint32_t i4 = (beg >> 2) + tid; i4 < (end4 >> 2); i4 += 256u) {
            const float4 f = m5_pdl_ld_f4(row4 + i4);
            const uint32_t base = i4 << 2;
            if (f.x > best_v || (f.x == best_v && (int32_t)(base + 0u) < best_i)) { best_v = f.x; best_i = (int32_t)(base + 0u); }
            if (f.y > best_v || (f.y == best_v && (int32_t)(base + 1u) < best_i)) { best_v = f.y; best_i = (int32_t)(base + 1u); }
            if (f.z > best_v || (f.z == best_v && (int32_t)(base + 2u) < best_i)) { best_v = f.z; best_i = (int32_t)(base + 2u); }
            if (f.w > best_v || (f.w == best_v && (int32_t)(base + 3u) < best_i)) { best_v = f.w; best_i = (int32_t)(base + 3u); }
        }
        for (uint32_t i = end4 + tid; i < end; i += 256u) {
            const float v = m5_pdl_ld_f32(row + i);
            if (v > best_v || (v == best_v && (int32_t)i < best_i)) { best_v = v; best_i = (int32_t)i; }
        }
    } else {
        for (uint32_t i = beg + tid; i < end; i += 256u) {
            const float v = m5_pdl_ld_f32(row + i);
            if (v > best_v || (v == best_v && (int32_t)i < best_i)) { best_v = v; best_i = (int32_t)i; }
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float   ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }

    __shared__ float   s_val[8];
    __shared__ int32_t s_idx[8];
    if ((tid & 31u) == 0u) {
        s_val[tid >> 5] = best_v;
        s_idx[tid >> 5] = best_i;
    }
    __syncthreads();

    m5_pdl_launch_dependents();

    if (tid == 0u) {
        float   mv = s_val[0];
        int32_t mi = s_idx[0];
        for (uint32_t w = 1u; w < 8u; ++w) {
            if (s_val[w] > mv || (s_val[w] == mv && s_idx[w] < mi)) {
                mv = s_val[w];
                mi = s_idx[w];
            }
        }
        d_blk_max[r * 32u + b]    = mv;
        d_blk_argmax[r * 32u + b] = mi;
    }
}

/* Multi-CTA (32 blocks x R rows) min_p / temperature filtered unnormalized exp weights + block sums.
 * When top_p < 1.0 or top_k > 1 is active, zeroes probs_out in-pass, builds exact 32-bin exponent
 * histogram, and stages initial candidates (zero extra global reads in common case!). */
__global__ void __launch_bounds__(256) mtp_minp_exp_sum_p2_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ d_blk_max,
    const M5SamplingParams* __restrict__ d_sp,
    uint32_t V, uint32_t V_full, uint32_t in_stride, uint32_t out_stride,
    float* __restrict__ probs_out,
    float* __restrict__ d_blk_sum,
    float* __restrict__ d_cand_v,
    int32_t* __restrict__ d_cand_i,
    uint32_t* __restrict__ d_cand_cnt,
    uint32_t* __restrict__ d_bin_cnt,
    float* __restrict__ d_bin_sum)
{
    const uint32_t b   = blockIdx.x;
    const uint32_t r   = blockIdx.y;
    const uint32_t tid = threadIdx.x;

    __shared__ float    s_max;
    __shared__ float    s_wsum[8];
    __shared__ uint32_t s_bin_cnt[32];
    __shared__ float    s_bin_sum[32];
    __shared__ uint32_t s_blk_ncand;

    m5_pdl_wait();

    if (tid < 32u) {
        float mv = mtp_warp_max(m5_pdl_ld_f32(d_blk_max + r * 32u + tid));
        if (tid == 0u) {
            s_max = mv;
            s_blk_ncand = 0u;
        }
        s_bin_cnt[tid] = 0u;
        s_bin_sum[tid] = 0.0f;
    }
    __syncthreads();

    const M5SamplingParams sp = d_sp[0];
    const float max_logit = s_max;
    const float inv_t     = (sp.temperature > 0.0f) ? mtp_fast_rcp_f32(sp.temperature) : 0.0f;
    const float thr_minp  = (sp.min_p > 0.0f)
        ? (max_logit + sp.temperature * logf(fminf(sp.min_p, 1.0f)))
        : -FLT_MAX;
    const bool use_filter = (d_cand_v != nullptr) && mtp_sp_needs_topkp_filter(sp, V_full);

    const uint32_t chunk = (V + 31u) >> 5;
    const uint32_t beg   = b * chunk;
    const uint32_t end   = (beg + chunk < V) ? (beg + chunk) : V;

    const float* row = logits + (size_t)r * in_stride;
    float*       dst = probs_out + (size_t)r * out_stride;

    float local_sum = 0.0f;
    const bool vec_ok = ((((uintptr_t)row | (uintptr_t)dst) & 15u) == 0u) && ((beg & 3u) == 0u);
    if (!use_filter) {
        if (vec_ok && end >= beg + 4u) {
            const uint32_t end4 = beg + ((end - beg) & ~3u);
            const float4* row4  = reinterpret_cast<const float4*>(row);
            float4*       dst4  = reinterpret_cast<float4*>(dst);
            for (uint32_t i4 = (beg >> 2) + tid; i4 < (end4 >> 2); i4 += 256u) {
                const float4 f = m5_pdl_ld_f4(row4 + i4);
                float4 o;
                o.x = (f.x >= thr_minp) ? __expf((f.x - max_logit) * inv_t) : 0.0f;
                o.y = (f.y >= thr_minp) ? __expf((f.y - max_logit) * inv_t) : 0.0f;
                o.z = (f.z >= thr_minp) ? __expf((f.z - max_logit) * inv_t) : 0.0f;
                o.w = (f.w >= thr_minp) ? __expf((f.w - max_logit) * inv_t) : 0.0f;
                dst4[i4] = o;
                local_sum += (o.x + o.y) + (o.z + o.w);
            }
            for (uint32_t i = end4 + tid; i < end; i += 256u) {
                const float lv = m5_pdl_ld_f32(row + i);
                const float w  = (lv >= thr_minp) ? __expf((lv - max_logit) * inv_t) : 0.0f;
                dst[i] = w;
                local_sum += w;
            }
        } else {
            for (uint32_t i = beg + tid; i < end; i += 256u) {
                const float lv = m5_pdl_ld_f32(row + i);
                const float w  = (lv >= thr_minp) ? __expf((lv - max_logit) * inv_t) : 0.0f;
                dst[i] = w;
                local_sum += w;
            }
        }
    } else {
        const uint32_t k_init = mtp_initial_collect_bin(sp);
        float*   cand_v_row = d_cand_v + (size_t)r * M5MtpModule::STOCH_CAND_CAP;
        int32_t* cand_i_row = d_cand_i + (size_t)r * M5MtpModule::STOCH_CAND_CAP;
        auto process_elem = [&](uint32_t i, float lv) {
            if (lv >= thr_minp) {
                const float w = __expf((lv - max_logit) * inv_t);
                if (w > 0.0f) {
                    local_sum += w;
                    const uint32_t bin = mtp_w_to_exp_bin(w);
                    atomicAdd(&s_bin_cnt[bin], 1u);
                    atomicAdd(&s_bin_sum[bin], w);
                    if (bin <= k_init) {
                        const uint32_t lpos = atomicAdd(&s_blk_ncand, 1u);
                        if (lpos <= M5MtpModule::STOCH_CAND_CAP) {
                            const uint32_t gpos = atomicAdd(d_cand_cnt + r, 1u);
                            if (gpos < M5MtpModule::STOCH_CAND_CAP) {
                                cand_v_row[gpos] = lv;
                                cand_i_row[gpos] = (int32_t)i;
                            }
                        }
                    }
                }
            }
        };
        if (vec_ok && end >= beg + 4u) {
            const uint32_t end4 = beg + ((end - beg) & ~3u);
            const float4* row4  = reinterpret_cast<const float4*>(row);
            float4*       dst4  = reinterpret_cast<float4*>(dst);
            const float4  zero4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (uint32_t i4 = (beg >> 2) + tid; i4 < (end4 >> 2); i4 += 256u) {
                const float4 f = m5_pdl_ld_f4(row4 + i4);
                dst4[i4] = zero4;
                const uint32_t base = i4 << 2;
                process_elem(base + 0u, f.x);
                process_elem(base + 1u, f.y);
                process_elem(base + 2u, f.z);
                process_elem(base + 3u, f.w);
            }
            for (uint32_t i = end4 + tid; i < end; i += 256u) {
                const float lv = m5_pdl_ld_f32(row + i);
                dst[i] = 0.0f;
                process_elem(i, lv);
            }
        } else {
            for (uint32_t i = beg + tid; i < end; i += 256u) {
                const float lv = m5_pdl_ld_f32(row + i);
                dst[i] = 0.0f;
                process_elem(i, lv);
            }
        }
    }

    local_sum = mtp_warp_sum(local_sum);
    if ((tid & 31u) == 0u) s_wsum[tid >> 5] = local_sum;
    __syncthreads();

    if (use_filter && tid < 32u) {
        const uint32_t bc = s_bin_cnt[tid];
        if (bc > 0u) {
            atomicAdd(d_bin_cnt + r * 32u + tid, bc);
            atomicAdd(d_bin_sum + r * 32u + tid, s_bin_sum[tid]);
        }
    }

    m5_pdl_launch_dependents();

    if (tid == 0u) {
        float tot = 0.0f;
        for (uint32_t w = 0u; w < 8u; ++w) tot += s_wsum[w];
        d_blk_sum[r * 32u + b] = tot;
    }
}

/* Single-CTA (256 threads) exact inverse-CDF categorical sampler over unnormalized probs_row[V]
 * using precomputed 32-block partial sums. Scans ONLY the winning 1/32nd slice (<= 16 floats/thread!). */
__device__ __forceinline__ int32_t mtp_sample_from_blk_sums_cta(
    const float* __restrict__ probs_row,
    const float* __restrict__ blk_sums,
    uint32_t V,
    float u01,
    int32_t fallback_argmax,
    float* s_bpref,     /* [32] */
    float* s_part,      /* [256] */
    float* s_pref,      /* [256] */
    float* s_total,     /* [1] */
    float* s_win_end,   /* [1] */
    uint32_t* s_win,    /* [1] */
    int32_t* s_chosen)  /* [1] */
{
    const uint32_t tid = threadIdx.x;
    if (tid == 0u) {
        float acc = 0.0f;
        uint32_t last_nz = 0u;
        for (uint32_t b = 0u; b < 32u; ++b) {
            s_bpref[b] = acc;
            const float bs = fmaxf(m5_pdl_ld_f32(blk_sums + b), 0.0f);
            if (bs > 0.0f) last_nz = b;
            acc += bs;
        }
        s_total[0] = acc;
        uint32_t win = last_nz;
        if (acc > 0.0f) {
            const float tgt = u01 * acc;
            for (uint32_t b = 0u; b < 32u; ++b) {
                const float bs = fmaxf(m5_pdl_ld_f32(blk_sums + b), 0.0f);
                if (bs > 0.0f && s_bpref[b] + bs > tgt) {
                    win = b;
                    break;
                }
            }
        }
        s_win[0]    = win;
        s_chosen[0] = -1;
    }
    __syncthreads();

    const float total = s_total[0];
    if (total <= 0.0f) {
        return fallback_argmax;
    }

    const uint32_t win_b = s_win[0];
    const uint32_t chunk = (V + 31u) >> 5;
    const uint32_t b_beg = win_b * chunk;
    const uint32_t b_end = (b_beg + chunk < V) ? (b_beg + chunk) : V;
    const uint32_t b_len = (b_end > b_beg) ? (b_end - b_beg) : 0u;

    const uint32_t sub   = (b_len + 255u) >> 8;
    const uint32_t t_beg = b_beg + tid * sub;
    const uint32_t t_end = (t_beg + sub < b_end) ? (t_beg + sub) : b_end;

    float local_s = 0.0f;
    for (uint32_t i = t_beg; i < t_end; ++i) {
        local_s += fmaxf(m5_pdl_ld_f32(probs_row + i), 0.0f);
    }
    s_part[tid] = local_s;
    __syncthreads();

    if (tid == 0u) {
        float acc = s_bpref[win_b];
        for (uint32_t t = 0u; t < 256u; ++t) {
            s_pref[t] = acc;
            acc += s_part[t];
        }
        s_win_end[0] = acc;
    }
    __syncthreads();

    const float target = u01 * total;
    const float my_lo  = s_pref[tid];
    const float my_hi  = (tid + 1u < 256u) ? s_pref[tid + 1u] : s_win_end[0];
    if (t_beg < t_end && local_s > 0.0f && target >= my_lo &&
        (target < my_hi || tid == 255u)) {
        float c = my_lo;
        int32_t pick = -1;
        for (uint32_t i = t_beg; i < t_end; ++i) {
            const float p = fmaxf(m5_pdl_ld_f32(probs_row + i), 0.0f);
            if (p <= 0.0f) continue;
            c += p;
            pick = (int32_t)i;
            if (c >= target) break;
        }
        if (pick >= 0) atomicCAS(s_chosen, -1, pick);
    }
    __syncthreads();

    int32_t tok = s_chosen[0];
    if (tok < 0) {
        if (tid == 0u) {
            int32_t fb = fallback_argmax;
            for (int32_t i = (int32_t)b_end - 1; i >= (int32_t)b_beg; --i) {
                if (m5_pdl_ld_f32(probs_row + i) > 0.0f) { fb = i; break; }
            }
            s_chosen[0] = fb;
        }
        __syncthreads();
        tok = s_chosen[0];
    }
    return tok;
}

/* Draft step stochastic sample: records invZ + argmax and samples draft token into d_out_tok. */
__global__ void __launch_bounds__(256) mtp_stoch_draft_sample_kernel(
    const float* __restrict__ probs_row,
    const float* __restrict__ d_blk_max,
    const int32_t* __restrict__ d_blk_argmax,
    const float* __restrict__ d_blk_sum,
    const M5SamplingParams* __restrict__ d_sp,
    uint32_t V_draft, uint32_t salt,
    int32_t* __restrict__ d_out_tok,
    float* __restrict__ d_out_invZ,
    int32_t* __restrict__ d_out_argmax)
{
    __shared__ float    s_bpref[32];
    __shared__ float    s_part[256];
    __shared__ float    s_pref[256];
    __shared__ float    s_total;
    __shared__ float    s_win_end;
    __shared__ uint32_t s_win;
    __shared__ int32_t  s_chosen;
    __shared__ int32_t  s_argmax;

    const uint32_t tid = threadIdx.x;
    m5_pdl_wait();
    if (tid < 32u) {
        float   mv = m5_pdl_ld_f32(d_blk_max + tid);
        int32_t mi = m5_pdl_ld_i32(d_blk_argmax + tid);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float   ov = __shfl_xor_sync(0xFFFFFFFFu, mv, off);
            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, mi, off);
            if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
        }
        if (tid == 0u) s_argmax = (mi < (int32_t)V_draft) ? mi : 0;
    }
    __syncthreads();

    const M5SamplingParams sp = d_sp[0];
    const float u01 = mtp_dev_philox_u01(sp.seed, sp.counter, salt);
    const int32_t tok = mtp_sample_from_blk_sums_cta(
        probs_row, d_blk_sum, V_draft, u01, s_argmax,
        s_bpref, s_part, s_pref, &s_total, &s_win_end, &s_win, &s_chosen);

    m5_pdl_launch_dependents();

    if (tid == 0u) {
        *d_out_tok    = tok;
        *d_out_invZ   = (s_total > 0.0f) ? mtp_fast_rcp_f32(s_total) : 0.0f;
        *d_out_argmax = s_argmax;
    }
}

/* Single-warp Leviathan et al. exact acceptance check across all d = 0..actual_kd-1 on GPU.
 * If any target verify row overflowed STOCH_CAND_CAP (d_row_ovf[k] != 0), writes sentinel -1
 * to d_stoch_out[0] so the 1-sync host path falls back cleanly to exact launch_compute_filtered_probs. */
__global__ void __launch_bounds__(32) mtp_leviathan_accept_kernel(
    uint32_t actual_kd, uint32_t V, uint32_t V_draft,
    const int32_t* __restrict__ d_draft_seq,
    const float* __restrict__ d_target_probs_batch,
    const float* __restrict__ d_draft_probs,
    const float* __restrict__ d_blk_max,
    const int32_t* __restrict__ d_blk_argmax,
    const float* __restrict__ d_blk_sum,
    const float* __restrict__ d_draft_invZ,
    const int32_t* __restrict__ d_draft_argmax,
    const M5SamplingParams* __restrict__ d_sp,
    const uint32_t* __restrict__ d_row_ovf,
    float* __restrict__ d_target_invZ,
    int32_t* __restrict__ d_target_argmax,
    int32_t* __restrict__ d_stoch_out)
{
    const uint32_t lane = threadIdx.x;
    const uint32_t K    = actual_kd + 1u;

    bool any_ovf = false;
    for (uint32_t k = 0u; k < K; ++k) {
        const float z = mtp_warp_sum(d_blk_sum[k * 32u + lane]);
        float   mv = d_blk_max[k * 32u + lane];
        int32_t mi = d_blk_argmax[k * 32u + lane];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float   ov = __shfl_xor_sync(0xFFFFFFFFu, mv, off);
            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, mi, off);
            if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
        }
        if (lane == 0u) {
            d_target_invZ[k]   = (z > 0.0f) ? mtp_fast_rcp_f32(z) : 0.0f;
            d_target_argmax[k] = (mi < (int32_t)V) ? mi : 0;
            if (d_row_ovf != nullptr && d_row_ovf[k] != 0u) any_ovf = true;
        }
    }

    if (lane == 0u) {
        if (any_ovf) {
            d_stoch_out[0] = -1;
            return;
        }
        const M5SamplingParams sp = d_sp[0];
        uint32_t n_acc = 0u;
        for (uint32_t d = 0u; d < actual_kd; ++d) {
            const int32_t xd = d_draft_seq[1u + d];
            const float inv_zp = d_target_invZ[d];
            const float inv_zq = d_draft_invZ[d];
            float p_x = 0.0f;
            if (inv_zp > 0.0f) {
                if (xd >= 0 && (uint32_t)xd < V) {
                    p_x = d_target_probs_batch[(size_t)d * V + (uint32_t)xd] * inv_zp;
                }
            } else {
                p_x = (xd == d_target_argmax[d]) ? 1.0f : 0.0f;
            }
            float q_x = 0.0f;
            if (inv_zq > 0.0f) {
                if (xd >= 0 && (uint32_t)xd < V_draft) {
                    q_x = d_draft_probs[(size_t)d * V + (uint32_t)xd] * inv_zq;
                }
            } else {
                q_x = (xd == d_draft_argmax[d]) ? 1.0f : 0.0f;
            }

            const float accept_prob = (q_x <= 0.0f)
                ? ((p_x > 0.0f) ? 1.0f : 0.0f)
                : fminf(1.0f, p_x * mtp_fast_rcp_f32(q_x));
            const float u = mtp_dev_philox_u01(sp.seed, sp.counter + d, 0xACCE0000u + d);
            if (u < accept_prob) {
                d_stoch_out[1u + n_acc] = xd;
                ++n_acc;
            } else {
                break;
            }
        }
        d_stoch_out[0] = (int32_t)n_acc;
    }
}

/* Multi-CTA (32 blocks) normalized residual max(0, p_d - q_d) for the first rejected step.
 * Early-exits in ~1 us when all drafts were accepted (n_acc == actual_kd) or overflow sentinel (<0). */
__global__ void __launch_bounds__(256) mtp_leviathan_residual_p1_kernel(
    uint32_t actual_kd, uint32_t V, uint32_t V_draft,
    const int32_t* __restrict__ d_stoch_out,
    const float* __restrict__ d_target_probs_batch,
    const float* __restrict__ d_draft_probs,
    const float* __restrict__ d_target_invZ,
    const float* __restrict__ d_draft_invZ,
    const int32_t* __restrict__ d_target_argmax,
    const int32_t* __restrict__ d_draft_argmax,
    float* __restrict__ d_res_probs,
    float* __restrict__ d_res_blk_sum)
{
    const int32_t n_acc_i = d_stoch_out[0];
    if (n_acc_i < 0 || (uint32_t)n_acc_i >= actual_kd) return;
    const uint32_t n_acc = (uint32_t)n_acc_i;

    const uint32_t b   = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t chunk = (V + 31u) >> 5;
    const uint32_t beg   = b * chunk;
    const uint32_t end   = (beg + chunk < V) ? (beg + chunk) : V;

    const float* p_row = d_target_probs_batch + (size_t)n_acc * V;
    const float* q_row = d_draft_probs        + (size_t)n_acc * V;
    const float  inv_zp = d_target_invZ[n_acc];
    const float  inv_zq = d_draft_invZ[n_acc];
    const int32_t p_am  = d_target_argmax[n_acc];
    const int32_t q_am  = d_draft_argmax[n_acc];

    float local_sum = 0.0f;
    const bool vec_ok =
        (inv_zp > 0.0f && inv_zq > 0.0f) &&
        ((((uintptr_t)p_row | (uintptr_t)q_row | (uintptr_t)d_res_probs) & 15u) == 0u) &&
        ((beg & 3u) == 0u) && ((V_draft & 3u) == 0u);
    if (vec_ok && end >= beg + 4u) {
        const uint32_t end4 = beg + ((end - beg) & ~3u);
        const float4* p4    = reinterpret_cast<const float4*>(p_row);
        const float4* q4    = reinterpret_cast<const float4*>(q_row);
        float4*       r4    = reinterpret_cast<float4*>(d_res_probs);
        const uint32_t vd4  = V_draft >> 2;
        for (uint32_t i4 = (beg >> 2) + tid; i4 < (end4 >> 2); i4 += 256u) {
            const float4 pv = p4[i4];
            float4 rv;
            if (i4 < vd4) {
                const float4 qv = q4[i4];
                rv.x = fmaxf(0.0f, pv.x * inv_zp - qv.x * inv_zq);
                rv.y = fmaxf(0.0f, pv.y * inv_zp - qv.y * inv_zq);
                rv.z = fmaxf(0.0f, pv.z * inv_zp - qv.z * inv_zq);
                rv.w = fmaxf(0.0f, pv.w * inv_zp - qv.w * inv_zq);
            } else {
                rv.x = fmaxf(0.0f, pv.x * inv_zp);
                rv.y = fmaxf(0.0f, pv.y * inv_zp);
                rv.z = fmaxf(0.0f, pv.z * inv_zp);
                rv.w = fmaxf(0.0f, pv.w * inv_zp);
            }
            r4[i4] = rv;
            local_sum += (rv.x + rv.y) + (rv.z + rv.w);
        }
        for (uint32_t i = end4 + tid; i < end; i += 256u) {
            const float p = p_row[i] * inv_zp;
            const float q = (i < V_draft) ? (q_row[i] * inv_zq) : 0.0f;
            const float r = fmaxf(0.0f, p - q);
            d_res_probs[i] = r;
            local_sum += r;
        }
    } else {
        for (uint32_t i = beg + tid; i < end; i += 256u) {
            const float p = (inv_zp > 0.0f) ? (p_row[i] * inv_zp) : (((int32_t)i == p_am) ? 1.0f : 0.0f);
            const float q = (inv_zq > 0.0f)
                ? ((i < V_draft) ? (q_row[i] * inv_zq) : 0.0f)
                : (((int32_t)i == q_am) ? 1.0f : 0.0f);
            const float r = fmaxf(0.0f, p - q);
            d_res_probs[i] = r;
            local_sum += r;
        }
    }

    local_sum = mtp_warp_sum(local_sum);
    __shared__ float s_wsum[8];
    if ((tid & 31u) == 0u) s_wsum[tid >> 5] = local_sum;
    __syncthreads();
    if (tid == 0u) {
        float tot = 0.0f;
        for (uint32_t w = 0u; w < 8u; ++w) tot += s_wsum[w];
        d_res_blk_sum[b] = tot;
    }
}

/* Single-CTA (256 threads) final token sample (corrected residual on rejection, or target bonus on
 * full accept) + seen-mask update for all emitted tokens. */
__global__ void __launch_bounds__(256) mtp_leviathan_sample_final_kernel(
    uint32_t actual_kd, uint32_t V,
    const float* __restrict__ d_target_probs_batch,
    const float* __restrict__ d_res_probs,
    const float* __restrict__ d_blk_sum,
    const float* __restrict__ d_res_blk_sum,
    const int32_t* __restrict__ d_target_argmax,
    const M5SamplingParams* __restrict__ d_sp,
    uint32_t* __restrict__ slot_mask,
    int32_t* __restrict__ d_stoch_out)
{
    __shared__ float    s_bpref[32];
    __shared__ float    s_part[256];
    __shared__ float    s_pref[256];
    __shared__ float    s_total;
    __shared__ float    s_win_end;
    __shared__ uint32_t s_win;
    __shared__ int32_t  s_chosen;
    __shared__ float    s_res_tot;

    const uint32_t tid     = threadIdx.x;
    const int32_t  n_acc_i = d_stoch_out[0];
    if (n_acc_i < 0) return;
    const uint32_t n_acc   = (uint32_t)n_acc_i;
    const M5SamplingParams sp = d_sp[0];

    bool use_residual = false;
    if (n_acc < actual_kd) {
        if (tid < 32u) {
            const float rt = mtp_warp_sum(d_res_blk_sum[tid]);
            if (tid == 0u) s_res_tot = rt;
        }
        __syncthreads();
        use_residual = (s_res_tot > 1e-12f);
    }

    const float* probs_src = use_residual
        ? d_res_probs
        : (d_target_probs_batch + (size_t)n_acc * V);
    const float* blks_src  = use_residual
        ? d_res_blk_sum
        : (d_blk_sum + (size_t)n_acc * 32u);
    const uint32_t salt    = (n_acc < actual_kd)
        ? (0x2E510000u + n_acc)
        : (0xB0405000u + actual_kd);
    const float u01 = mtp_dev_philox_u01(sp.seed, sp.counter + n_acc, salt);
    const int32_t final_tok = mtp_sample_from_blk_sums_cta(
        probs_src, blks_src, V, u01, d_target_argmax[n_acc],
        s_bpref, s_part, s_pref, &s_total, &s_win_end, &s_win, &s_chosen);

    if (tid == 0u) {
        d_stoch_out[1u + n_acc] = final_tok;
        if (slot_mask != nullptr) {
            const uint32_t total_emit = n_acc + 1u;
            for (uint32_t i = 0u; i < total_emit; ++i) {
                const int32_t tok = d_stoch_out[1u + i];
                if (tok >= 0 && (uint32_t)tok < V) {
                    slot_mask[(uint32_t)tok >> 5] |= (1u << ((uint32_t)tok & 31u));
                }
            }
        }
    }
}

/* Track 8C / Stage 3B-2: Batched (B = 2..8) All-in-GPU Lossless Leviathan Stochastic + Mixed Greedy/Stochastic Kernels.
 * Supports per-slot heterogeneous (temperature, min_p, top_p, top_k, seed, counter) AND mixed greedy (T<=0 or top_k==1)
 * + stochastic (T>0) slots in ONE CUDA Graph with ZERO fallback! */
__global__ void __launch_bounds__(256) mtp_minp_exp_sum_p2_batch_draft_kernel(
    const float* __restrict__ logits,        /* [B, vd] */
    const float* __restrict__ d_blk_max,     /* [B, 32] */
    const M5SamplingParams* __restrict__ d_sps, /* [B] for current depth d */
    uint32_t B, uint32_t depth_d, uint32_t vd, uint32_t V_full,
    float* __restrict__ d_draft_probs,       /* [B, 4, V_full] */
    float* __restrict__ d_blk_sum,           /* [B, 32] */
    float* __restrict__ d_cand_v,            /* [B, STOCH_CAND_CAP] */
    int32_t* __restrict__ d_cand_i,          /* [B, STOCH_CAND_CAP] */
    uint32_t* __restrict__ d_cand_cnt,       /* [B] */
    uint32_t* __restrict__ d_bin_cnt,        /* [B, 32] */
    float* __restrict__ d_bin_sum)           /* [B, 32] */
{
    const uint32_t blk = blockIdx.x;
    const uint32_t b   = blockIdx.y;
    if (b >= B) return;
    const uint32_t tid = threadIdx.x;

    const M5SamplingParams sp = d_sps[b];
    const bool is_greedy_slot = (sp.temperature <= 0.0f || sp.top_k == 1u);

    const uint32_t chunk = (vd + 31u) >> 5;
    const uint32_t beg   = blk * chunk;
    const uint32_t end   = (beg + chunk < vd) ? (beg + chunk) : vd;
    float* dst = d_draft_probs + ((size_t)b * 4u + depth_d) * V_full;

    m5_pdl_wait();

    if (is_greedy_slot) {
        for (uint32_t i = beg + tid; i < end; i += 256u) dst[i] = 0.0f;
        if (tid == 0u) d_blk_sum[b * 32u + blk] = 0.0f;
        m5_pdl_launch_dependents();
        return;
    }

    __shared__ float    s_max;
    __shared__ float    s_wsum[8];
    __shared__ uint32_t s_bin_cnt[32];
    __shared__ float    s_bin_sum[32];
    __shared__ uint32_t s_blk_ncand;
    if (tid < 32u) {
        const float mv = mtp_warp_max(m5_pdl_ld_f32(d_blk_max + b * 32u + tid));
        if (tid == 0u) {
            s_max = mv;
            s_blk_ncand = 0u;
        }
        s_bin_cnt[tid] = 0u;
        s_bin_sum[tid] = 0.0f;
    }
    __syncthreads();

    const float max_logit = s_max;
    const float inv_t     = mtp_fast_rcp_f32(sp.temperature);
    const float thr_minp  = (sp.min_p > 0.0f)
        ? (max_logit + sp.temperature * logf(fminf(sp.min_p, 1.0f)))
        : -FLT_MAX;
    const bool use_filter = (d_cand_v != nullptr) && mtp_sp_needs_topkp_filter(sp, V_full);

    const float* row = logits + (size_t)b * vd;
    float local_sum = 0.0f;
    const bool vec_ok = ((((uintptr_t)row | (uintptr_t)dst) & 15u) == 0u) && ((beg & 3u) == 0u);
    if (!use_filter) {
        if (vec_ok && end >= beg + 4u) {
            const uint32_t end4 = beg + ((end - beg) & ~3u);
            const float4* row4  = reinterpret_cast<const float4*>(row);
            float4*       dst4  = reinterpret_cast<float4*>(dst);
            for (uint32_t i4 = (beg >> 2) + tid; i4 < (end4 >> 2); i4 += 256u) {
                const float4 f = m5_pdl_ld_f4(row4 + i4);
                float4 o;
                o.x = (f.x >= thr_minp) ? __expf((f.x - max_logit) * inv_t) : 0.0f;
                o.y = (f.y >= thr_minp) ? __expf((f.y - max_logit) * inv_t) : 0.0f;
                o.z = (f.z >= thr_minp) ? __expf((f.z - max_logit) * inv_t) : 0.0f;
                o.w = (f.w >= thr_minp) ? __expf((f.w - max_logit) * inv_t) : 0.0f;
                dst4[i4] = o;
                local_sum += (o.x + o.y) + (o.z + o.w);
            }
            for (uint32_t i = end4 + tid; i < end; i += 256u) {
                const float lv = m5_pdl_ld_f32(row + i);
                const float w  = (lv >= thr_minp) ? __expf((lv - max_logit) * inv_t) : 0.0f;
                dst[i] = w;
                local_sum += w;
            }
        } else {
            for (uint32_t i = beg + tid; i < end; i += 256u) {
                const float lv = m5_pdl_ld_f32(row + i);
                const float w  = (lv >= thr_minp) ? __expf((lv - max_logit) * inv_t) : 0.0f;
                dst[i] = w;
                local_sum += w;
            }
        }
    } else {
        const uint32_t k_init = mtp_initial_collect_bin(sp);
        float*   cand_v_row = d_cand_v + (size_t)b * M5MtpModule::STOCH_CAND_CAP;
        int32_t* cand_i_row = d_cand_i + (size_t)b * M5MtpModule::STOCH_CAND_CAP;
        auto process_elem = [&](uint32_t i, float lv) {
            if (lv >= thr_minp) {
                const float w = __expf((lv - max_logit) * inv_t);
                if (w > 0.0f) {
                    local_sum += w;
                    const uint32_t bin = mtp_w_to_exp_bin(w);
                    atomicAdd(&s_bin_cnt[bin], 1u);
                    atomicAdd(&s_bin_sum[bin], w);
                    if (bin <= k_init) {
                        const uint32_t lpos = atomicAdd(&s_blk_ncand, 1u);
                        if (lpos <= M5MtpModule::STOCH_CAND_CAP) {
                            const uint32_t gpos = atomicAdd(d_cand_cnt + b, 1u);
                            if (gpos < M5MtpModule::STOCH_CAND_CAP) {
                                cand_v_row[gpos] = lv;
                                cand_i_row[gpos] = (int32_t)i;
                            }
                        }
                    }
                }
            }
        };
        if (vec_ok && end >= beg + 4u) {
            const uint32_t end4 = beg + ((end - beg) & ~3u);
            const float4* row4  = reinterpret_cast<const float4*>(row);
            float4*       dst4  = reinterpret_cast<float4*>(dst);
            const float4  zero4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (uint32_t i4 = (beg >> 2) + tid; i4 < (end4 >> 2); i4 += 256u) {
                const float4 f = m5_pdl_ld_f4(row4 + i4);
                dst4[i4] = zero4;
                const uint32_t base = i4 << 2;
                process_elem(base + 0u, f.x);
                process_elem(base + 1u, f.y);
                process_elem(base + 2u, f.z);
                process_elem(base + 3u, f.w);
            }
            for (uint32_t i = end4 + tid; i < end; i += 256u) {
                const float lv = m5_pdl_ld_f32(row + i);
                dst[i] = 0.0f;
                process_elem(i, lv);
            }
        } else {
            for (uint32_t i = beg + tid; i < end; i += 256u) {
                const float lv = m5_pdl_ld_f32(row + i);
                dst[i] = 0.0f;
                process_elem(i, lv);
            }
        }
    }

    local_sum = mtp_warp_sum(local_sum);
    if ((tid & 31u) == 0u) s_wsum[tid >> 5] = local_sum;
    __syncthreads();
    if (use_filter && tid < 32u) {
        const uint32_t bc = s_bin_cnt[tid];
        if (bc > 0u) {
            atomicAdd(d_bin_cnt + b * 32u + tid, bc);
            atomicAdd(d_bin_sum + b * 32u + tid, s_bin_sum[tid]);
        }
    }
    m5_pdl_launch_dependents();
    if (tid == 0u) {
        float tot = 0.0f;
        for (uint32_t w = 0u; w < 8u; ++w) tot += s_wsum[w];
        d_blk_sum[b * 32u + blk] = tot;
    }
}

__global__ void __launch_bounds__(256) mtp_stoch_draft_sample_batch_kernel(
    const float* __restrict__ d_draft_probs, /* [B, 4, V_full] */
    const float* __restrict__ d_blk_max,     /* [B, 32] */
    const int32_t* __restrict__ d_blk_argmax,/* [B, 32] */
    const float* __restrict__ d_blk_sum,     /* [B, 32] */
    const M5SamplingParams* __restrict__ d_sps, /* [B] for current depth d */
    uint32_t B, uint32_t depth_d, uint32_t vd, uint32_t V_full, uint32_t salt,
    int32_t* __restrict__ d_out_toks,        /* [B] destination for depth d+1 */
    float* __restrict__ d_draft_invZ,        /* [B, 4] */
    int32_t* __restrict__ d_draft_argmax)    /* [B, 4] */
{
    const uint32_t b = blockIdx.x;
    if (b >= B) return;

    __shared__ float    s_bpref[32];
    __shared__ float    s_part[256];
    __shared__ float    s_pref[256];
    __shared__ float    s_total;
    __shared__ float    s_win_end;
    __shared__ uint32_t s_win;
    __shared__ int32_t  s_chosen;
    __shared__ int32_t  s_argmax;

    const uint32_t tid = threadIdx.x;
    m5_pdl_wait();
    if (tid < 32u) {
        float   mv = m5_pdl_ld_f32(d_blk_max + b * 32u + tid);
        int32_t mi = m5_pdl_ld_i32(d_blk_argmax + b * 32u + tid);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float   ov = __shfl_xor_sync(0xFFFFFFFFu, mv, off);
            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, mi, off);
            if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
        }
        if (tid == 0u) s_argmax = (mi < (int32_t)vd) ? mi : 0;
    }
    __syncthreads();

    const M5SamplingParams sp = d_sps[b];
    const float u01 = mtp_dev_philox_u01(sp.seed, sp.counter, salt);
    const float* probs_row = d_draft_probs + ((size_t)b * 4u + depth_d) * V_full;
    const int32_t tok = mtp_sample_from_blk_sums_cta(
        probs_row, d_blk_sum + b * 32u, vd, u01, s_argmax,
        s_bpref, s_part, s_pref, &s_total, &s_win_end, &s_win, &s_chosen);

    m5_pdl_launch_dependents();

    if (tid == 0u) {
        d_out_toks[b]                = tok;
        d_draft_invZ[b * 4u + depth_d]   = (s_total > 0.0f) ? mtp_fast_rcp_f32(s_total) : 0.0f;
        d_draft_argmax[b * 4u + depth_d] = s_argmax;
    }
}

__global__ void __launch_bounds__(256) mtp_minp_exp_sum_p2_batch_verify_kernel(
    const float* __restrict__ logits,            /* [B * K, V] */
    const float* __restrict__ d_blk_max,         /* [B * K, 32] */
    const M5SamplingParams* __restrict__ d_verify_sps, /* [B] */
    uint32_t B, uint32_t K, uint32_t V,
    float* __restrict__ d_target_probs_batch,    /* [B, 4, V] */
    float* __restrict__ d_blk_sum,               /* [B * K, 32] */
    float* __restrict__ d_cand_v,                /* [B * K, STOCH_CAND_CAP] */
    int32_t* __restrict__ d_cand_i,              /* [B * K, STOCH_CAND_CAP] */
    uint32_t* __restrict__ d_cand_cnt,           /* [B * K] */
    uint32_t* __restrict__ d_bin_cnt,            /* [B * K, 32] */
    float* __restrict__ d_bin_sum)               /* [B * K, 32] */
{
    const uint32_t blk = blockIdx.x;
    const uint32_t r   = blockIdx.y; /* 0 .. B*K - 1 */
    if (r >= B * K) return;
    const uint32_t b   = r / K;
    const uint32_t k   = r - b * K;
    const uint32_t tid = threadIdx.x;

    const M5SamplingParams sp = d_verify_sps[b];
    const bool is_greedy_slot = (sp.temperature <= 0.0f || sp.top_k == 1u);

    const uint32_t chunk = (V + 31u) >> 5;
    const uint32_t beg   = blk * chunk;
    const uint32_t end   = (beg + chunk < V) ? (beg + chunk) : V;
    float* dst = d_target_probs_batch + ((size_t)b * 4u + k) * V;

    m5_pdl_wait();

    if (is_greedy_slot) {
        for (uint32_t i = beg + tid; i < end; i += 256u) dst[i] = 0.0f;
        if (tid == 0u) d_blk_sum[r * 32u + blk] = 0.0f;
        m5_pdl_launch_dependents();
        return;
    }

    __shared__ float    s_max;
    __shared__ float    s_wsum[8];
    __shared__ uint32_t s_bin_cnt[32];
    __shared__ float    s_bin_sum[32];
    __shared__ uint32_t s_blk_ncand;
    if (tid < 32u) {
        const float mv = mtp_warp_max(m5_pdl_ld_f32(d_blk_max + r * 32u + tid));
        if (tid == 0u) {
            s_max = mv;
            s_blk_ncand = 0u;
        }
        s_bin_cnt[tid] = 0u;
        s_bin_sum[tid] = 0.0f;
    }
    __syncthreads();

    const float max_logit = s_max;
    const float inv_t     = mtp_fast_rcp_f32(sp.temperature);
    const float thr_minp  = (sp.min_p > 0.0f)
        ? (max_logit + sp.temperature * logf(fminf(sp.min_p, 1.0f)))
        : -FLT_MAX;
    const bool use_filter = (d_cand_v != nullptr) && mtp_sp_needs_topkp_filter(sp, V);

    const float* row = logits + (size_t)r * V;
    float local_sum = 0.0f;
    const bool vec_ok = ((((uintptr_t)row | (uintptr_t)dst) & 15u) == 0u) && ((beg & 3u) == 0u);
    if (!use_filter) {
        if (vec_ok && end >= beg + 4u) {
            const uint32_t end4 = beg + ((end - beg) & ~3u);
            const float4* row4  = reinterpret_cast<const float4*>(row);
            float4*       dst4  = reinterpret_cast<float4*>(dst);
            for (uint32_t i4 = (beg >> 2) + tid; i4 < (end4 >> 2); i4 += 256u) {
                const float4 f = m5_pdl_ld_f4(row4 + i4);
                float4 o;
                o.x = (f.x >= thr_minp) ? __expf((f.x - max_logit) * inv_t) : 0.0f;
                o.y = (f.y >= thr_minp) ? __expf((f.y - max_logit) * inv_t) : 0.0f;
                o.z = (f.z >= thr_minp) ? __expf((f.z - max_logit) * inv_t) : 0.0f;
                o.w = (f.w >= thr_minp) ? __expf((f.w - max_logit) * inv_t) : 0.0f;
                dst4[i4] = o;
                local_sum += (o.x + o.y) + (o.z + o.w);
            }
            for (uint32_t i = end4 + tid; i < end; i += 256u) {
                const float lv = m5_pdl_ld_f32(row + i);
                const float w  = (lv >= thr_minp) ? __expf((lv - max_logit) * inv_t) : 0.0f;
                dst[i] = w;
                local_sum += w;
            }
        } else {
            for (uint32_t i = beg + tid; i < end; i += 256u) {
                const float lv = m5_pdl_ld_f32(row + i);
                const float w  = (lv >= thr_minp) ? __expf((lv - max_logit) * inv_t) : 0.0f;
                dst[i] = w;
                local_sum += w;
            }
        }
    } else {
        const uint32_t k_init = mtp_initial_collect_bin(sp);
        float*   cand_v_row = d_cand_v + (size_t)r * M5MtpModule::STOCH_CAND_CAP;
        int32_t* cand_i_row = d_cand_i + (size_t)r * M5MtpModule::STOCH_CAND_CAP;
        auto process_elem = [&](uint32_t i, float lv) {
            if (lv >= thr_minp) {
                const float w = __expf((lv - max_logit) * inv_t);
                if (w > 0.0f) {
                    local_sum += w;
                    const uint32_t bin = mtp_w_to_exp_bin(w);
                    atomicAdd(&s_bin_cnt[bin], 1u);
                    atomicAdd(&s_bin_sum[bin], w);
                    if (bin <= k_init) {
                        const uint32_t lpos = atomicAdd(&s_blk_ncand, 1u);
                        if (lpos <= M5MtpModule::STOCH_CAND_CAP) {
                            const uint32_t gpos = atomicAdd(d_cand_cnt + r, 1u);
                            if (gpos < M5MtpModule::STOCH_CAND_CAP) {
                                cand_v_row[gpos] = lv;
                                cand_i_row[gpos] = (int32_t)i;
                            }
                        }
                    }
                }
            }
        };
        if (vec_ok && end >= beg + 4u) {
            const uint32_t end4 = beg + ((end - beg) & ~3u);
            const float4* row4  = reinterpret_cast<const float4*>(row);
            float4*       dst4  = reinterpret_cast<float4*>(dst);
            const float4  zero4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            for (uint32_t i4 = (beg >> 2) + tid; i4 < (end4 >> 2); i4 += 256u) {
                const float4 f = m5_pdl_ld_f4(row4 + i4);
                dst4[i4] = zero4;
                const uint32_t base = i4 << 2;
                process_elem(base + 0u, f.x);
                process_elem(base + 1u, f.y);
                process_elem(base + 2u, f.z);
                process_elem(base + 3u, f.w);
            }
            for (uint32_t i = end4 + tid; i < end; i += 256u) {
                const float lv = m5_pdl_ld_f32(row + i);
                dst[i] = 0.0f;
                process_elem(i, lv);
            }
        } else {
            for (uint32_t i = beg + tid; i < end; i += 256u) {
                const float lv = m5_pdl_ld_f32(row + i);
                dst[i] = 0.0f;
                process_elem(i, lv);
            }
        }
    }

    local_sum = mtp_warp_sum(local_sum);
    if ((tid & 31u) == 0u) s_wsum[tid >> 5] = local_sum;
    __syncthreads();
    if (use_filter && tid < 32u) {
        const uint32_t bc = s_bin_cnt[tid];
        if (bc > 0u) {
            atomicAdd(d_bin_cnt + r * 32u + tid, bc);
            atomicAdd(d_bin_sum + r * 32u + tid, s_bin_sum[tid]);
        }
    }
    m5_pdl_launch_dependents();
    if (tid == 0u) {
        float tot = 0.0f;
        for (uint32_t w = 0u; w < 8u; ++w) tot += s_wsum[w];
        d_blk_sum[r * 32u + blk] = tot;
    }
}

/* Stage 3B-2 Pass 2b: Exact 32-bin adaptive threshold re-collection for top_p / top_k.
 *   MODE == 0: B=1 draft or B=1 verify (sp = d_sps[0], logits stride = in_stride)
 *   MODE == 1: Batch draft             (r = b, sp = d_sps[r], logits stride = V)
 *   MODE == 2: Batch verify            (r = b*K + k, sp = d_sps[r/K], logits stride = V)
 * Early-exits in ~0.3 us whenever Pass 2's initial candidate collection already succeeded
 * (99.99% of min_p > 0 steps and 95%+ of min_p == 0 steps). On rare threshold miss with
 * exact bucket count n_star <= STOCH_CAND_CAP, re-collects across 32 CTAs into d_cand_cnt2.
 * On genuine overflow (n_star > STOCH_CAND_CAP, e.g. flat T=50.0), sets d_row_ovf[r] = 1. */
template <int MODE>
__global__ void __launch_bounds__(256) mtp_topp_recollect_p2b_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ d_blk_max,
    const float* __restrict__ d_blk_sum,
    const M5SamplingParams* __restrict__ d_sps,
    uint32_t R_total, uint32_t K_or_stride, uint32_t V, uint32_t V_full,
    float* __restrict__ d_cand_v,
    int32_t* __restrict__ d_cand_i,
    const uint32_t* __restrict__ d_cand_cnt,
    uint32_t* __restrict__ d_cand_cnt2,
    const uint32_t* __restrict__ d_bin_cnt,
    const float* __restrict__ d_bin_sum,
    uint32_t* __restrict__ d_row_ovf)
{
    const uint32_t blk = blockIdx.x;
    const uint32_t r   = blockIdx.y;
    if (r >= R_total) return;
    const uint32_t tid = threadIdx.x;

    m5_pdl_wait();

    const uint32_t sp_idx = (MODE == 0) ? 0u : ((MODE == 1) ? r : (r / K_or_stride));
    const M5SamplingParams sp = d_sps[sp_idx];
    if (!mtp_sp_needs_topkp_filter(sp, V_full)) {
        m5_pdl_launch_dependents();
        return;
    }

    __shared__ uint32_t s_bc[32];
    __shared__ float    s_bs[32];
    __shared__ float    s_max;
    __shared__ float    s_zall;
    __shared__ uint32_t s_action; /* 0 = skip, 1 = recollect, 2 = overflow */
    __shared__ uint32_t s_kstar;

    if (tid < 32u) {
        const float max_v = mtp_warp_max(m5_pdl_ld_f32(d_blk_max + r * 32u + tid));
        const float z_all = mtp_warp_sum(m5_pdl_ld_f32(d_blk_sum + r * 32u + tid));
        s_bc[tid] = m5_pdl_ld_u32(d_bin_cnt + r * 32u + tid);
        s_bs[tid] = m5_pdl_ld_f32(d_bin_sum + r * 32u + tid);
        if (tid == 0u) {
            s_max  = max_v;
            s_zall = z_all;
        }
    }
    __syncthreads();

    if (tid == 0u) {
        const float    z_all  = s_zall;
        const uint32_t cnt0   = m5_pdl_ld_u32(d_cand_cnt + r);
        const uint32_t k_init = mtp_initial_collect_bin(sp);
        if (!(z_all > 0.0f)) {
            s_action = 0u;
            s_kstar  = 0u;
        } else {
            const bool use_topk = (sp.top_k > 1u && sp.top_k < V);
            const bool use_topp = (sp.top_p > 0.0f && sp.top_p < 1.0f);
            const float target_safe = use_topp
                ? fminf(sp.top_p * z_all * (1.0f + 1.0e-5f), z_all)
                : 0.0f;

            uint32_t cum_c  = 0u;
            float    cum_s  = 0.0f;
            uint32_t k_star = 31u;
            uint32_t n_star = 0u;
            for (uint32_t k = 0u; k < 32u; ++k) {
                cum_c += s_bc[k];
                cum_s += s_bs[k];
                const bool ok_k = !use_topk || (cum_c >= sp.top_k);
                const bool ok_p = !use_topp || use_topk || (cum_s >= target_safe);
                if (ok_k && ok_p) {
                    k_star = k;
                    n_star = cum_c;
                    break;
                }
            }
            if (n_star == 0u) n_star = cum_c;

            if (cnt0 <= M5MtpModule::STOCH_CAND_CAP && k_star <= k_init) {
                s_action = 0u;
                s_kstar  = k_init;
            } else if (n_star <= M5MtpModule::STOCH_CAND_CAP) {
                s_action = 1u;
                s_kstar  = k_star;
            } else {
                s_action = 2u;
                s_kstar  = k_star;
                if (blk == 0u) d_row_ovf[r] = 1u;
            }
        }
    }
    __syncthreads();

    if (s_action != 1u) {
        m5_pdl_launch_dependents();
        return;
    }

    const float    max_logit = s_max;
    const float    inv_t     = mtp_fast_rcp_f32(sp.temperature);
    const float    thr_minp  = (sp.min_p > 0.0f)
        ? (max_logit + sp.temperature * logf(fminf(sp.min_p, 1.0f)))
        : -FLT_MAX;
    const uint32_t k_star    = s_kstar;
    const uint32_t in_stride = (MODE == 0) ? K_or_stride : V;
    const uint32_t chunk     = (V + 31u) >> 5;
    const uint32_t beg       = blk * chunk;
    const uint32_t end       = (beg + chunk < V) ? (beg + chunk) : V;

    const float* row = logits + (size_t)r * in_stride;
    float*   cand_v_row = d_cand_v + (size_t)r * M5MtpModule::STOCH_CAND_CAP;
    int32_t* cand_i_row = d_cand_i + (size_t)r * M5MtpModule::STOCH_CAND_CAP;

    auto collect_elem = [&](uint32_t i, float lv) {
        if (lv >= thr_minp) {
            const float w = __expf((lv - max_logit) * inv_t);
            if (w > 0.0f && mtp_w_to_exp_bin(w) <= k_star) {
                const uint32_t gpos = atomicAdd(d_cand_cnt2 + r, 1u);
                if (gpos < M5MtpModule::STOCH_CAND_CAP) {
                    cand_v_row[gpos] = lv;
                    cand_i_row[gpos] = (int32_t)i;
                }
            }
        }
    };

    const bool vec_ok = (((uintptr_t)row & 15u) == 0u) && ((beg & 3u) == 0u);
    if (vec_ok && end >= beg + 4u) {
        const uint32_t end4 = beg + ((end - beg) & ~3u);
        const float4* row4  = reinterpret_cast<const float4*>(row);
        for (uint32_t i4 = (beg >> 2) + tid; i4 < (end4 >> 2); i4 += 256u) {
            const float4 f = m5_pdl_ld_f4(row4 + i4);
            const uint32_t base = i4 << 2;
            collect_elem(base + 0u, f.x);
            collect_elem(base + 1u, f.y);
            collect_elem(base + 2u, f.z);
            collect_elem(base + 3u, f.w);
        }
        for (uint32_t i = end4 + tid; i < end; i += 256u) {
            collect_elem(i, m5_pdl_ld_f32(row + i));
        }
    } else {
        for (uint32_t i = beg + tid; i < end; i += 256u) {
            collect_elem(i, m5_pdl_ld_f32(row + i));
        }
    }

    m5_pdl_launch_dependents();
}

/* Stage 3B-2 Pass 3: Single-CTA-per-row (256 threads) exact SMEM bitonic sort + exact top_k & top_p
 * nucleus cutoff + normalized sparse scatter into probs_out + exact d_blk_sum update.
 *   MODE == 0: B=1 draft or B=1 verify (dst = probs_out + r * out_stride_or_depth)
 *   MODE == 1: Batch draft             (dst = probs_out + (r * 4 + depth_d) * V_full)
 *   MODE == 2: Batch verify            (dst = probs_out + ((r/K) * 4 + (r%K)) * V_full)
 * Matches k_compute_filtered_probs tie-breaking & cutoff semantics to 0.000000 KL!
 * On genuine overflow:
 *   IS_DRAFT == true:  writes a valid normalized draft distribution into dst + d_blk_sum so
 *                      Leviathan rejection sampling stays 100% mathematically lossless!
 *   IS_DRAFT == false: marks d_row_ovf[r] = 1 so Leviathan accept emits sentinel -1 for exact fallback. */
template <int MODE, bool IS_DRAFT>
__global__ void __launch_bounds__(256) mtp_topp_filter_p3_kernel(
    const float* __restrict__ d_blk_max,
    const int32_t* __restrict__ d_blk_argmax,
    const M5SamplingParams* __restrict__ d_sps,
    uint32_t R_total, uint32_t param_a, uint32_t V, uint32_t V_full,
    const float* __restrict__ d_cand_v,
    const int32_t* __restrict__ d_cand_i,
    const uint32_t* __restrict__ d_cand_cnt,
    const uint32_t* __restrict__ d_cand_cnt2,
    const uint32_t* __restrict__ d_bin_cnt,
    float* __restrict__ probs_out,
    float* __restrict__ d_blk_sum,
    uint32_t* __restrict__ d_row_ovf)
{
    const uint32_t r = blockIdx.x;
    if (r >= R_total) return;
    const uint32_t tid = threadIdx.x;

    m5_pdl_wait();

    const uint32_t sp_idx = (MODE == 0) ? 0u : ((MODE == 1) ? r : (r / param_a));
    const M5SamplingParams sp = d_sps[sp_idx];
    if (!mtp_sp_needs_topkp_filter(sp, V_full)) {
        m5_pdl_launch_dependents();
        return;
    }

    float* dst = nullptr;
    if (MODE == 0) {
        dst = probs_out + (size_t)r * param_a;
    } else if (MODE == 1) {
        dst = probs_out + ((size_t)r * 4u + param_a) * V_full;
    } else {
        const uint32_t b = r / param_a;
        const uint32_t k = r - b * param_a;
        dst = probs_out + ((size_t)b * 4u + k) * V_full;
    }

    __shared__ float    s_v[M5MtpModule::STOCH_CAND_CAP];
    __shared__ int32_t  s_i[M5MtpModule::STOCH_CAND_CAP];
    __shared__ float    s_w[M5MtpModule::STOCH_CAND_CAP];
    __shared__ float    s_bsum[32];
    __shared__ float    s_wsum[8];
    __shared__ float    s_max;
    __shared__ float    s_zall;
    __shared__ float    s_invz;
    __shared__ int32_t  s_argmax;
    __shared__ uint32_t s_nc;
    __shared__ uint32_t s_tot_pos;
    __shared__ uint32_t s_nfin;
    __shared__ uint32_t s_ovf;

    if (tid < 32u) {
        float   mv = m5_pdl_ld_f32(d_blk_max + r * 32u + tid);
        int32_t mi = m5_pdl_ld_i32(d_blk_argmax + r * 32u + tid);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float   ov = __shfl_xor_sync(0xFFFFFFFFu, mv, off);
            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, mi, off);
            if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
        }
        const float z_all = mtp_warp_sum(m5_pdl_ld_f32(d_blk_sum + r * 32u + tid));
        uint32_t tot_p    = m5_pdl_ld_u32(d_bin_cnt + r * 32u + tid);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            tot_p += __shfl_xor_sync(0xFFFFFFFFu, tot_p, off);
        }
        s_bsum[tid] = 0.0f;
        if (tid == 0u) {
            s_max     = mv;
            s_argmax  = (mi < (int32_t)V) ? mi : 0;
            s_zall    = z_all;
            s_tot_pos = tot_p;
            uint32_t ovf = m5_pdl_ld_u32(d_row_ovf + r);
            const uint32_t c1 = m5_pdl_ld_u32(d_cand_cnt + r);
            const uint32_t c2 = m5_pdl_ld_u32(d_cand_cnt2 + r);
            const uint32_t nc = (c2 > 0u) ? c2 : c1;
            if (nc > M5MtpModule::STOCH_CAND_CAP) ovf = 1u;
            s_nc   = nc;
            s_ovf  = ovf;
            s_nfin = 0u;
            s_invz = 0.0f;
        }
    }
    __syncthreads();

    const uint32_t chunk = ((V + 31u) >> 5) > 0u ? ((V + 31u) >> 5) : 1u;
    const float    inv_t = mtp_fast_rcp_f32(sp.temperature);
    const float*   cand_v_row = d_cand_v + (size_t)r * M5MtpModule::STOCH_CAND_CAP;
    const int32_t* cand_i_row = d_cand_i + (size_t)r * M5MtpModule::STOCH_CAND_CAP;

    /* Degenerate Z==0 or 0 positive candidates -> 1-hot argmax (matches k_compute_filtered_probs). */
    if (s_ovf == 0u && (!(s_zall > 0.0f) || s_nc == 0u)) {
        if (tid == 0u) {
            const int32_t am = s_argmax;
            dst[am] = 1.0f;
            s_bsum[(uint32_t)am / chunk] = 1.0f;
        }
        __syncthreads();
        if (tid < 32u) d_blk_sum[r * 32u + tid] = s_bsum[tid];
        m5_pdl_launch_dependents();
        return;
    }

    if (s_ovf == 0u) {
        const uint32_t nc = s_nc;
        uint32_t np2 = 1u;
        while (np2 < nc) np2 <<= 1;

        for (uint32_t idx = tid; idx < np2; idx += 256u) {
            if (idx < nc) {
                s_v[idx] = m5_pdl_ld_f32(cand_v_row + idx);
                s_i[idx] = m5_pdl_ld_i32(cand_i_row + idx);
            } else {
                s_v[idx] = -FLT_MAX;
                s_i[idx] = (int32_t)V;
            }
        }
        __syncthreads();

        /* Parallel bitonic sort by (v DESC, i ASC) — exact match to kernels_core.cu! */
        for (uint32_t k = 2u; k <= np2; k <<= 1) {
            for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
                for (uint32_t idx = tid; idx < np2; idx += 256u) {
                    const uint32_t ixj = idx ^ j;
                    if (ixj > idx) {
                        const bool asc = ((idx & k) == 0u);
                        const float   va = s_v[idx];
                        const int32_t ia = s_i[idx];
                        const float   vb = s_v[ixj];
                        const int32_t ib = s_i[ixj];
                        const bool b_better = (vb > va) || (vb == va && ib < ia);
                        if (asc ? b_better : !b_better) {
                            s_v[idx] = vb; s_i[idx] = ib;
                            s_v[ixj] = va; s_i[ixj] = ia;
                        }
                    }
                }
                __syncthreads();
            }
        }

        /* Compute exact unnormalized exp weights in parallel across all 256 threads. */
        const float max_logit = s_max;
        for (uint32_t m = tid; m < nc; m += 256u) {
            s_w[m] = __expf((s_v[m] - max_logit) * inv_t);
        }
        __syncthreads();

        if (tid == 0u) {
            const bool use_topk = (sp.top_k > 1u && sp.top_k < V);
            const bool use_topp = (sp.top_p > 0.0f && sp.top_p < 1.0f);
            const bool all_minp_collected = (nc == s_tot_pos);

            uint32_t n_eff = nc;
            bool ovf_check = false;
            if (use_topk) {
                if (sp.top_k < nc) {
                    n_eff = sp.top_k;
                } else if (sp.top_k > nc && !all_minp_collected) {
                    ovf_check = true;
                }
            }

            uint32_t n_fin = n_eff;
            double   Z_fin = 0.0;
            if (!ovf_check) {
                if (use_topp) {
                    double Z_cand = 0.0;
                    for (uint32_t m = 0u; m < n_eff; ++m) Z_cand += (double)s_w[m];
                    const bool have_full_sbase = use_topk || all_minp_collected;
                    const double Z_base = have_full_sbase ? Z_cand : (double)s_zall;
                    const double target = (double)sp.top_p * Z_base;
                    if (!have_full_sbase && Z_cand < target) {
                        ovf_check = true;
                    } else {
                        double acc = 0.0;
                        uint32_t cut = n_eff - 1u;
                        for (uint32_t m = 0u; m < n_eff; ++m) {
                            acc += (double)s_w[m];
                            if (acc >= target) { cut = m; break; }
                        }
                        const float thr_p = fminf(s_v[cut], max_logit);
                        while (cut + 1u < n_eff && s_v[cut + 1u] >= thr_p) {
                            ++cut;
                        }
                        n_fin = cut + 1u;
                        for (uint32_t m = 0u; m < n_fin; ++m) Z_fin += (double)s_w[m];
                    }
                } else {
                    for (uint32_t m = 0u; m < n_fin; ++m) Z_fin += (double)s_w[m];
                }
            }

            if (ovf_check) {
                s_ovf = 1u;
            } else {
                s_nfin = n_fin;
                s_invz = (Z_fin > 0.0) ? mtp_fast_rcp_f32((float)Z_fin) : 0.0f;
            }
        }
        __syncthreads();
    }

    if (s_ovf != 0u) {
        if (!IS_DRAFT) {
            if (tid == 0u) d_row_ovf[r] = 1u;
            m5_pdl_launch_dependents();
            return;
        }
        /* Draft overflow (e.g. pathological T=50.0 uniform logits inside CUDA Graph):
         * emit a valid normalized distribution over the distinct collected candidates (or 1-hot argmax)
         * so Leviathan rejection sampling remains 100% lossless (0.000000 KL)! */
        const uint32_t n_fb = (s_nc < M5MtpModule::STOCH_CAND_CAP) ? s_nc : M5MtpModule::STOCH_CAND_CAP;
        const float max_logit = s_max;
        float local_z = 0.0f;
        for (uint32_t m = tid; m < n_fb; m += 256u) {
            const float lv = m5_pdl_ld_f32(cand_v_row + m);
            const float w  = __expf((lv - max_logit) * inv_t);
            s_w[m] = w;
            s_i[m] = m5_pdl_ld_i32(cand_i_row + m);
            local_z += w;
        }
        local_z = mtp_warp_sum(local_z);
        if ((tid & 31u) == 0u) s_wsum[tid >> 5] = local_z;
        __syncthreads();
        if (tid == 0u) {
            float z_tot = 0.0f;
            for (uint32_t w = 0u; w < 8u; ++w) z_tot += s_wsum[w];
            s_invz = (z_tot > 0.0f) ? mtp_fast_rcp_f32(z_tot) : 0.0f;
        }
        __syncthreads();
        if (n_fb > 0u && s_invz > 0.0f) {
            const float invz = s_invz;
            for (uint32_t m = tid; m < n_fb; m += 256u) {
                const float   p = s_w[m] * invz;
                const int32_t i = s_i[m];
                if (i >= 0 && (uint32_t)i < V) {
                    dst[i] = p;
                    atomicAdd(&s_bsum[(uint32_t)i / chunk], p);
                }
            }
        } else if (tid == 0u) {
            const int32_t am = s_argmax;
            dst[am] = 1.0f;
            s_bsum[(uint32_t)am / chunk] = 1.0f;
        }
        __syncthreads();
        if (tid < 32u) d_blk_sum[r * 32u + tid] = s_bsum[tid];
        m5_pdl_launch_dependents();
        return;
    }

    /* Exact sparse scatter of normalized nucleus probabilities + exact d_blk_sum update! */
    if (s_invz > 0.0f) {
        const float    invz = s_invz;
        const uint32_t nfin = s_nfin;
        for (uint32_t m = tid; m < nfin; m += 256u) {
            const float   p = s_w[m] * invz;
            const int32_t i = s_i[m];
            dst[i] = p;
            atomicAdd(&s_bsum[(uint32_t)i / chunk], p);
        }
    } else if (tid == 0u) {
        const int32_t am = s_argmax;
        dst[am] = 1.0f;
        s_bsum[(uint32_t)am / chunk] = 1.0f;
    }
    __syncthreads();
    if (tid < 32u) d_blk_sum[r * 32u + tid] = s_bsum[tid];
    m5_pdl_launch_dependents();
}

__global__ void __launch_bounds__(32) mtp_leviathan_accept_batch_kernel(
    uint32_t B, uint32_t actual_kd, uint32_t V, uint32_t V_draft,
    const uint32_t* __restrict__ d_max_acc,           /* [B] */
    const int32_t* __restrict__ d_verify_seq,         /* [B, K] */
    const float* __restrict__ d_target_probs_batch,   /* [B, 4, V] */
    const float* __restrict__ d_draft_probs,          /* [B, 4, V] */
    const float* __restrict__ d_blk_max,              /* [B * K, 32] */
    const int32_t* __restrict__ d_blk_argmax,         /* [B * K, 32] */
    const float* __restrict__ d_blk_sum,              /* [B * K, 32] */
    const float* __restrict__ d_draft_invZ,           /* [B, 4] */
    const int32_t* __restrict__ d_draft_argmax,       /* [B, 4] */
    const M5SamplingParams* __restrict__ d_verify_sps,/* [B] */
    const uint32_t* __restrict__ d_row_ovf,           /* [B * K] or nullptr */
    float* __restrict__ d_target_invZ,                /* [B, 4] */
    int32_t* __restrict__ d_target_argmax,            /* [B, 4] */
    int32_t* __restrict__ d_stoch_out)                /* [B, 8] */
{
    const uint32_t b = blockIdx.x;
    if (b >= B) return;
    const uint32_t lane      = threadIdx.x;
    const uint32_t K         = actual_kd + 1u;
    const uint32_t max_acc_b = min(d_max_acc[b], actual_kd);

    bool any_ovf = false;
    for (uint32_t k = 0u; k < K; ++k) {
        const uint32_t r = b * K + k;
        const float z = mtp_warp_sum(d_blk_sum[r * 32u + lane]);
        float   mv = d_blk_max[r * 32u + lane];
        int32_t mi = d_blk_argmax[r * 32u + lane];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float   ov = __shfl_xor_sync(0xFFFFFFFFu, mv, off);
            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, mi, off);
            if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
        }
        if (lane == 0u) {
            d_target_invZ[b * 4u + k]   = (z > 0.0f) ? mtp_fast_rcp_f32(z) : 0.0f;
            d_target_argmax[b * 4u + k] = (mi < (int32_t)V) ? mi : 0;
            if (k <= max_acc_b && d_row_ovf != nullptr && d_row_ovf[r] != 0u) {
                any_ovf = true;
            }
        }
    }

    if (lane == 0u) {
        int32_t* out_b = d_stoch_out + b * 8u;
        if (any_ovf) {
            out_b[0] = -1;
            return;
        }
        const M5SamplingParams sp = d_verify_sps[b];
        uint32_t n_acc = 0u;
        for (uint32_t d = 0u; d < max_acc_b; ++d) {
            const int32_t xd = d_verify_seq[b * K + 1u + d];
            const float inv_zp = d_target_invZ[b * 4u + d];
            const float inv_zq = d_draft_invZ[b * 4u + d];
            float p_x = 0.0f;
            if (inv_zp > 0.0f) {
                if (xd >= 0 && (uint32_t)xd < V) {
                    p_x = d_target_probs_batch[((size_t)b * 4u + d) * V + (uint32_t)xd] * inv_zp;
                }
            } else {
                p_x = (xd == d_target_argmax[b * 4u + d]) ? 1.0f : 0.0f;
            }
            float q_x = 0.0f;
            if (inv_zq > 0.0f) {
                if (xd >= 0 && (uint32_t)xd < V_draft) {
                    q_x = d_draft_probs[((size_t)b * 4u + d) * V + (uint32_t)xd] * inv_zq;
                }
            } else {
                q_x = (xd == d_draft_argmax[b * 4u + d]) ? 1.0f : 0.0f;
            }

            const float accept_prob = (q_x <= 0.0f)
                ? ((p_x > 0.0f) ? 1.0f : 0.0f)
                : fminf(1.0f, p_x * mtp_fast_rcp_f32(q_x));
            const float u = mtp_dev_philox_u01(sp.seed, sp.counter + d, 0xACCE0000u + d);
            if (u < accept_prob) {
                out_b[1u + n_acc] = xd;
                ++n_acc;
            } else {
                break;
            }
        }
        out_b[0] = (int32_t)n_acc;
    }
}

__global__ void __launch_bounds__(256) mtp_leviathan_residual_p1_batch_kernel(
    uint32_t B, uint32_t actual_kd, uint32_t V, uint32_t V_draft,
    const uint32_t* __restrict__ d_max_acc,         /* [B] */
    const int32_t* __restrict__ d_stoch_out,        /* [B, 8] */
    const float* __restrict__ d_target_probs_batch, /* [B, 4, V] */
    const float* __restrict__ d_draft_probs,        /* [B, 4, V] */
    const float* __restrict__ d_target_invZ,        /* [B, 4] */
    const float* __restrict__ d_draft_invZ,         /* [B, 4] */
    const int32_t* __restrict__ d_target_argmax,    /* [B, 4] */
    const int32_t* __restrict__ d_draft_argmax,     /* [B, 4] */
    float* __restrict__ d_res_probs,                /* [B, V] */
    float* __restrict__ d_res_blk_sum)              /* [B, 32] */
{
    const uint32_t blk = blockIdx.x;
    const uint32_t b   = blockIdx.y;
    if (b >= B) return;

    const uint32_t max_acc_b = min(d_max_acc[b], actual_kd);
    const int32_t  n_acc_i   = d_stoch_out[b * 8u];
    if (n_acc_i < 0 || (uint32_t)n_acc_i >= max_acc_b) return;
    const uint32_t n_acc     = (uint32_t)n_acc_i;

    const uint32_t tid   = threadIdx.x;
    const uint32_t chunk = (V + 31u) >> 5;
    const uint32_t beg   = blk * chunk;
    const uint32_t end   = (beg + chunk < V) ? (beg + chunk) : V;

    const float* p_row  = d_target_probs_batch + ((size_t)b * 4u + n_acc) * V;
    const float* q_row  = d_draft_probs        + ((size_t)b * 4u + n_acc) * V;
    float*       r_row  = d_res_probs          + (size_t)b * V;
    const float  inv_zp = d_target_invZ[b * 4u + n_acc];
    const float  inv_zq = d_draft_invZ[b * 4u + n_acc];
    const int32_t p_am  = d_target_argmax[b * 4u + n_acc];
    const int32_t q_am  = d_draft_argmax[b * 4u + n_acc];

    float local_sum = 0.0f;
    const bool vec_ok =
        (inv_zp > 0.0f && inv_zq > 0.0f) &&
        ((((uintptr_t)p_row | (uintptr_t)q_row | (uintptr_t)r_row) & 15u) == 0u) &&
        ((beg & 3u) == 0u) && ((V_draft & 3u) == 0u);
    if (vec_ok && end >= beg + 4u) {
        const uint32_t end4 = beg + ((end - beg) & ~3u);
        const float4* p4    = reinterpret_cast<const float4*>(p_row);
        const float4* q4    = reinterpret_cast<const float4*>(q_row);
        float4*       r4    = reinterpret_cast<float4*>(r_row);
        const uint32_t vd4  = V_draft >> 2;
        for (uint32_t i4 = (beg >> 2) + tid; i4 < (end4 >> 2); i4 += 256u) {
            const float4 pv = p4[i4];
            float4 rv;
            if (i4 < vd4) {
                const float4 qv = q4[i4];
                rv.x = fmaxf(0.0f, pv.x * inv_zp - qv.x * inv_zq);
                rv.y = fmaxf(0.0f, pv.y * inv_zp - qv.y * inv_zq);
                rv.z = fmaxf(0.0f, pv.z * inv_zp - qv.z * inv_zq);
                rv.w = fmaxf(0.0f, pv.w * inv_zp - qv.w * inv_zq);
            } else {
                rv.x = fmaxf(0.0f, pv.x * inv_zp);
                rv.y = fmaxf(0.0f, pv.y * inv_zp);
                rv.z = fmaxf(0.0f, pv.z * inv_zp);
                rv.w = fmaxf(0.0f, pv.w * inv_zp);
            }
            r4[i4] = rv;
            local_sum += (rv.x + rv.y) + (rv.z + rv.w);
        }
        for (uint32_t i = end4 + tid; i < end; i += 256u) {
            const float p = p_row[i] * inv_zp;
            const float q = (i < V_draft) ? (q_row[i] * inv_zq) : 0.0f;
            const float r = fmaxf(0.0f, p - q);
            r_row[i] = r;
            local_sum += r;
        }
    } else {
        for (uint32_t i = beg + tid; i < end; i += 256u) {
            const float p = (inv_zp > 0.0f) ? (p_row[i] * inv_zp) : (((int32_t)i == p_am) ? 1.0f : 0.0f);
            const float q = (inv_zq > 0.0f)
                ? ((i < V_draft) ? (q_row[i] * inv_zq) : 0.0f)
                : (((int32_t)i == q_am) ? 1.0f : 0.0f);
            const float r = fmaxf(0.0f, p - q);
            r_row[i] = r;
            local_sum += r;
        }
    }

    local_sum = mtp_warp_sum(local_sum);
    __shared__ float s_wsum[8];
    if ((tid & 31u) == 0u) s_wsum[tid >> 5] = local_sum;
    __syncthreads();
    if (tid == 0u) {
        float tot = 0.0f;
        for (uint32_t w = 0u; w < 8u; ++w) tot += s_wsum[w];
        d_res_blk_sum[b * 32u + blk] = tot;
    }
}

__global__ void __launch_bounds__(256) mtp_leviathan_sample_final_batch_kernel(
    uint32_t B, uint32_t actual_kd, uint32_t V,
    const uint32_t* __restrict__ d_max_acc,           /* [B] */
    const float* __restrict__ d_target_probs_batch,   /* [B, 4, V] */
    const float* __restrict__ d_res_probs,            /* [B, V] */
    const float* __restrict__ d_blk_sum,              /* [B * K, 32] */
    const float* __restrict__ d_res_blk_sum,          /* [B, 32] */
    const int32_t* __restrict__ d_target_argmax,      /* [B, 4] */
    const M5SamplingParams* __restrict__ d_verify_sps,/* [B] */
    uint32_t* __restrict__ d_seen_masks,              /* [max_batch, mask_words] or nullptr */
    const uint32_t* __restrict__ d_slot_ids,          /* [B] */
    uint32_t mask_words,
    int32_t* __restrict__ d_stoch_out)                /* [B, 8] */
{
    const uint32_t b = blockIdx.x;
    if (b >= B) return;

    __shared__ float    s_bpref[32];
    __shared__ float    s_part[256];
    __shared__ float    s_pref[256];
    __shared__ float    s_total;
    __shared__ float    s_win_end;
    __shared__ uint32_t s_win;
    __shared__ int32_t  s_chosen;
    __shared__ float    s_res_tot;

    const uint32_t tid       = threadIdx.x;
    const uint32_t K         = actual_kd + 1u;
    const uint32_t max_acc_b = min(d_max_acc[b], actual_kd);
    int32_t* out_b           = d_stoch_out + b * 8u;
    const int32_t  n_acc_i   = out_b[0];
    if (n_acc_i < 0) return;
    const uint32_t n_acc     = (uint32_t)n_acc_i;
    const M5SamplingParams sp = d_verify_sps[b];

    bool use_residual = false;
    if (n_acc < max_acc_b) {
        if (tid < 32u) {
            const float rt = mtp_warp_sum(d_res_blk_sum[b * 32u + tid]);
            if (tid == 0u) s_res_tot = rt;
        }
        __syncthreads();
        use_residual = (s_res_tot > 1e-12f);
    }

    const float* probs_src = use_residual
        ? (d_res_probs + (size_t)b * V)
        : (d_target_probs_batch + ((size_t)b * 4u + n_acc) * V);
    const float* blks_src  = use_residual
        ? (d_res_blk_sum + (size_t)b * 32u)
        : (d_blk_sum + (size_t)(b * K + n_acc) * 32u);
    const uint32_t salt    = (n_acc < max_acc_b)
        ? (0x2E510000u + n_acc)
        : (0xB0405000u + max_acc_b);
    const float u01 = mtp_dev_philox_u01(sp.seed, sp.counter + n_acc, salt);
    const int32_t final_tok = mtp_sample_from_blk_sums_cta(
        probs_src, blks_src, V, u01, d_target_argmax[b * 4u + n_acc],
        s_bpref, s_part, s_pref, &s_total, &s_win_end, &s_win, &s_chosen);

    if (tid == 0u) {
        out_b[1u + n_acc] = final_tok;
        if (d_seen_masks != nullptr && d_slot_ids != nullptr && mask_words > 0u) {
            uint32_t* slot_mask = d_seen_masks + (size_t)d_slot_ids[b] * mask_words;
            const uint32_t total_emit = n_acc + 1u;
            for (uint32_t i = 0u; i < total_emit; ++i) {
                const int32_t tok = out_b[1u + i];
                if (tok >= 0 && (uint32_t)tok < V) {
                    slot_mask[(uint32_t)tok >> 5] |= (1u << ((uint32_t)tok & 31u));
                }
            }
        }
    }
}

/* ============================================================================
 * 4. VmmSlab Demand-Paging & Dynamic Free-Lane Pool Helpers
 * ============================================================================ */

bool mtp_vmm_demand_mode_enabled() {
    const char* env = std::getenv("SPARKLES_M5_VMM_DEMAND");
    if (env != nullptr && env[0] != '\0') {
        return std::strcmp(env, "0") != 0;
    }
    return true;
}

bool mtp_nvfp4_lmhead_enabled() {
    const char* env = std::getenv("SPARKLES_M5_MTP_NVFP4_LMHEAD");
    if (env != nullptr && env[0] != '\0') {
        return std::strcmp(env, "0") != 0;
    }
    return true;
}

bool mtp_batch_adaptive_enabled() {
    const char* env = std::getenv("SPARKLES_M5_BATCH_ADAPTIVE");
    if (env != nullptr && env[0] != '\0') {
        return std::strcmp(env, "0") != 0;
    }
    return true;
}

float mtp_batch_cost_ratio_prior(uint32_t sp, uint32_t B, uint32_t k) {
    /* Measured GB10 Mistral-5-Nano T(sp, B, k) / T(sp, B, 1) hardware tile-cliff ratios
     * at T = B*(1+k) in {4, 8, 16, 24/32} (immune to GPU clock/thermal drift!). */
    static constexpr float kDenseRatio[9][4] = {
        {0.0f, 1.00f, 1.00f, 1.00f},
        {0.0f, 1.00f, 1.00f, 1.00f},
        {0.0f, 1.00f, 1.33f, 1.54f}, /* B=2: T=4 -> T=6 (M=8) -> T=8 */
        {0.0f, 1.00f, 1.28f, 1.43f}, /* B=3: T=6 -> T=9 (M=16) -> T=12 */
        {0.0f, 1.00f, 1.24f, 1.37f}, /* B=4: T=8 -> T=12 (M=16) -> T=16 */
        {0.0f, 1.00f, 1.23f, 1.41f}, /* B=5 */
        {0.0f, 1.00f, 1.27f, 1.48f}, /* B=6 */
        {0.0f, 1.00f, 1.33f, 1.52f}, /* B=7 */
        {0.0f, 1.00f, 1.39f, 1.57f}, /* B=8: T=16 -> T=24 (M=24/32) -> T=32 */
    };
    static constexpr float kSparseRatio[9][4] = {
        {0.0f, 1.00f, 1.00f, 1.00f},
        {0.0f, 1.00f, 1.00f, 1.00f},
        {0.0f, 1.00f, 1.30f, 1.51f}, /* B=2 sparse */
        {0.0f, 1.00f, 1.31f, 1.47f}, /* B=3 sparse */
        {0.0f, 1.00f, 1.21f, 1.42f}, /* B=4 sparse */
        {0.0f, 1.00f, 1.24f, 1.45f}, /* B=5 sparse */
        {0.0f, 1.00f, 1.28f, 1.48f}, /* B=6 sparse */
        {0.0f, 1.00f, 1.32f, 1.52f}, /* B=7 sparse */
        {0.0f, 1.00f, 1.36f, 1.56f}, /* B=8 sparse */
    };
    if (B > 8u || k == 0u || k > 3u) return 1.0f;
    return (sp != 0u) ? kSparseRatio[B][k] : kDenseRatio[B][k];
}

void mtp_init_batch_lat_priors(M5MtpModule* mtp) {
    if (!mtp) return;
    /* Measured GB10 Mistral-5-Nano per-(sparse, B, kd) round latencies (ms), reflecting
     * trunk-verify MMA/MoE tile cliffs at T = B*(1+kd) in {4, 8, 16, 24/32}. */
    static constexpr float kDensePriors[9][4] = {
        {0.0f,  0.0f,  0.0f,  0.0f},
        {0.0f,  0.0f,  0.0f,  0.0f},
        {0.0f, 21.5f, 28.5f, 33.1f}, /* B=2: T=4 vs 6 vs 8 */
        {0.0f, 27.0f, 34.5f, 38.5f}, /* B=3: T=6 vs 9 vs 12 */
        {0.0f, 30.0f, 37.3f, 41.1f}, /* B=4: T=8 vs 12 vs 16 */
        {0.0f, 34.0f, 41.5f, 48.0f}, /* B=5: T=10 vs 15 vs 20 */
        {0.0f, 36.5f, 46.5f, 54.0f}, /* B=6: T=12 vs 18 vs 24 */
        {0.0f, 39.5f, 52.5f, 60.0f}, /* B=7: T=14 vs 21 vs 28 */
        {0.0f, 42.0f, 58.5f, 66.0f}, /* B=8: T=16 vs 24 vs 32 */
    };
    static constexpr float kSparsePriors[9][4] = {
        {0.0f,  0.0f,  0.0f,  0.0f},
        {0.0f,  0.0f,  0.0f,  0.0f},
        {0.0f, 24.4f, 31.8f, 36.9f}, /* B=2 sparse */
        {0.0f, 29.0f, 38.1f, 42.7f}, /* B=3 sparse */
        {0.0f, 36.4f, 43.8f, 51.6f}, /* B=4 sparse */
        {0.0f, 40.0f, 48.5f, 57.0f}, /* B=5 sparse */
        {0.0f, 43.5f, 53.5f, 63.0f}, /* B=6 sparse */
        {0.0f, 47.0f, 59.5f, 70.0f}, /* B=7 sparse */
        {0.0f, 50.5f, 66.0f, 76.5f}, /* B=8 sparse */
    };
    for (uint32_t b = 0u; b <= 8u; ++b) {
        mtp->batch_probe_cd[0][b] = 8u;
        mtp->batch_probe_cd[1][b] = 8u;
        for (uint32_t k = 0u; k < 4u; ++k) {
            mtp->batch_lat_ms[0][b][k] = kDensePriors[b][k];
            mtp->batch_lat_ms[1][b][k] = kSparsePriors[b][k];
            mtp->batch_lat_n[0][b][k]  = 0u;
            mtp->batch_lat_n[1][b][k]  = 0u;
        }
    }
}

/* Wave 17A: Split 196K / 65K Q2 MTP Draft Head runtime toggles (default ON when eng->q2_lm_head is active).
 * Set SPARKLES_M5_MTP_Q2_DRAFT=0 to disable for clean A/B ablation against NVFP4 / exact 64K draft head. */
bool mtp_q2_draft_enabled() {
    const char* env = std::getenv("SPARKLES_M5_MTP_Q2_DRAFT");
    if (env != nullptr && env[0] != '\0') {
        return std::strcmp(env, "0") != 0;
    }
    return true;
}

uint32_t mtp_q2_draft_d0_vocab() {
    if (const char* env = std::getenv("SPARKLES_M5_MTP_Q2_DRAFT_D0_VOCAB")) {
        if (env[0] != '\0') {
            char* endp = nullptr;
            const unsigned long v = std::strtoul(env, &endp, 0);
            if (endp != env && v >= 1024ul) return (uint32_t)v;
        }
    }
    return M5_MTP_Q2_DRAFT_D0_VOCAB_DEF;
}

uint32_t mtp_q2_draft_d1_vocab() {
    if (const char* env = std::getenv("SPARKLES_M5_MTP_Q2_DRAFT_D1_VOCAB")) {
        if (env[0] != '\0') {
            char* endp = nullptr;
            const unsigned long v = std::strtoul(env, &endp, 0);
            if (endp != env && v >= 1024ul) return (uint32_t)v;
        }
    }
    return M5_MTP_Q2_DRAFT_D1_VOCAB_DEF;
}

/* Exact top-64 rescore mode: 2 = all depths (default), 1 = d==0 only, 0 = pure Q2 argmax. */
int mtp_q2_draft_rescore_mode() {
    if (const char* env = std::getenv("SPARKLES_M5_MTP_Q2_DRAFT_RESCORE")) {
        if (env[0] != '\0') return std::atoi(env);
    }
    if (const char* env = std::getenv("SPARKLES_M5_MTP_Q2_DRAFT_RESCORE_D0")) {
        if (env[0] != '\0') return (std::strcmp(env, "0") != 0) ? 1 : 0;
    }
    return 2;
}

bool mtp_q2_stats_enabled() {
    static const bool en = []() {
        const char* env = std::getenv("SPARKLES_M5_MTP_Q2_STATS");
        return (env != nullptr && env[0] != '\0' && std::strcmp(env, "0") != 0);
    }();
    return en;
}

void mtp_q2_stats_flush(M5MtpModule* mtp, const char* tag) {
    if (!mtp || !mtp_q2_stats_enabled()) return;
    const uint64_t cyc = mtp->q2d_cycles.exchange(0ull, std::memory_order_relaxed);
    const uint64_t d0a = mtp->q2d_d0_acc.exchange(0ull, std::memory_order_relaxed);
    const uint64_t d0rd = mtp->q2d_d0_rare_draft.exchange(0ull, std::memory_order_relaxed);
    const uint64_t d0ra = mtp->q2d_d0_rare_acc.exchange(0ull, std::memory_order_relaxed);
    const uint64_t d0rt = mtp->q2d_d0_rare_tgt.exchange(0ull, std::memory_order_relaxed);
    const uint64_t td  = mtp->q2d_tot_draft.exchange(0ull, std::memory_order_relaxed);
    const uint64_t ta  = mtp->q2d_tot_acc.exchange(0ull, std::memory_order_relaxed);
    if (cyc == 0ull) return;
    std::fprintf(stderr,
                 "[m5_mtp_q2_stats:%s] cyc=%llu d0_acc=%llu/%llu (%.2f%%) rare>=64K: tgt=%llu draft=%llu hit=%llu | tot_acc=%llu/%llu (%.2f%%) | mtp_gpu=%.4f GiB nvfp4_lm=%d\n",
                 tag,
                 (unsigned long long)cyc,
                 (unsigned long long)d0a, (unsigned long long)cyc,
                 100.0 * (double)d0a / (double)cyc,
                 (unsigned long long)d0rt, (unsigned long long)d0rd, (unsigned long long)d0ra,
                 (unsigned long long)ta, (unsigned long long)td,
                 (td > 0ull) ? (100.0 * (double)ta / (double)td) : 0.0,
                 m5_mtp_gpu_allocated_gb(mtp),
                 mtp->has_nvfp4_draft_lm ? 1 : 0);
}

/* Wave 11 Track 11C: On-GPU NVFP4 quantization of MTP's 1-layer dense body weights.
 * Bitmask layout (SPARKLES_M5_MTP_NVFP4_BODY_MASK):
 *   bit 0 (0x01): shared_up_proj + shared_down_proj
 *   bit 1 (0x02): o_proj
 *   bit 2 (0x04): qkv_proj (or separate q_proj/k_proj/v_proj)
 *   bit 3 (0x08): eh_proj
 *   bit 4 (0x10): fc1_latent_proj + fc2_latent_proj
 *   bit 5 (0x20): idx_q_proj
 * Default ON (0x0F = shared_up/down + o_proj + qkv_proj + eh_proj; target trunk 100% untouched!). */
constexpr uint32_t MTP_NVFP4_BIT_SHARED = 1u << 0;
constexpr uint32_t MTP_NVFP4_BIT_OPROJ  = 1u << 1;
constexpr uint32_t MTP_NVFP4_BIT_QKV    = 1u << 2;
constexpr uint32_t MTP_NVFP4_BIT_EH     = 1u << 3;
constexpr uint32_t MTP_NVFP4_BIT_LATENT = 1u << 4;
constexpr uint32_t MTP_NVFP4_BIT_IDXQ   = 1u << 5;
constexpr uint32_t MTP_NVFP4_DEFAULT_MASK =
    MTP_NVFP4_BIT_SHARED | MTP_NVFP4_BIT_OPROJ | MTP_NVFP4_BIT_QKV | MTP_NVFP4_BIT_EH;

uint32_t mtp_nvfp4_body_mask_cfg() {
    if (const char* env = std::getenv("SPARKLES_M5_MTP_NVFP4_BODY")) {
        if (env[0] != '\0' && std::strcmp(env, "0") == 0) return 0u;
    }
    if (const char* menv = std::getenv("SPARKLES_M5_MTP_NVFP4_BODY_MASK")) {
        if (menv[0] != '\0') {
            char* endp = nullptr;
            const unsigned long v = std::strtoul(menv, &endp, 0);
            if (endp != menv) return (uint32_t)(v & 0x3Fu);
        }
    }
    return MTP_NVFP4_DEFAULT_MASK;
}

void mtp_launch_linear_bf16(
    const __nv_bfloat16* X,
    const M5LinearWeight& W,
    __nv_bfloat16* Y,
    uint32_t T,
    bool accumulate,
    cudaStream_t st)
{
    if (T == 0u || W.rows == 0u || W.cols == 0u) return;
    if (T == 1u && W.format == M5_WEIGHT_NVFP4 && W.data != nullptr && W.scale != nullptr) {
        const uint8_t* w_packed = reinterpret_cast<const uint8_t*>(W.data);
        const bool fast_64 =
            ((W.cols & 63u) == 0u) &&
            ((W.rows & 1u) == 0u) &&
            ((((uintptr_t)w_packed & 31u) == 0u)) &&
            ((((uintptr_t)W.scale  & 3u)  == 0u)) &&
            ((((uintptr_t)X        & 15u) == 0u));
        if (fast_64) {
            const uint32_t grid_x = std::min<uint32_t>(288u, (W.rows + 15u) / 16u);
            if (W.cols <= 6144u) {
                if (accumulate) {
                    m5_launch_pdl(mtp_nvfp4_linear_t1_bf16_kernel<true, false, true>, dim3(grid_x), dim3(128u), 0, st,
                        X, w_packed, W.scale, W.scale2, Y, W.rows, W.cols, 0.0f);
                } else {
                    m5_launch_pdl(mtp_nvfp4_linear_t1_bf16_kernel<false, false, true>, dim3(grid_x), dim3(128u), 0, st,
                        X, w_packed, W.scale, W.scale2, Y, W.rows, W.cols, 0.0f);
                }
            } else {
                if (accumulate) {
                    m5_launch_pdl(mtp_nvfp4_linear_t1_bf16_kernel<true, false, false>, dim3(grid_x), dim3(128u), 0, st,
                        X, w_packed, W.scale, W.scale2, Y, W.rows, W.cols, 0.0f);
                } else {
                    m5_launch_pdl(mtp_nvfp4_linear_t1_bf16_kernel<false, false, false>, dim3(grid_x), dim3(128u), 0, st,
                        X, w_packed, W.scale, W.scale2, Y, W.rows, W.cols, 0.0f);
                }
            }
            return;
        }
    }
    /* T >= 2 delegates directly to Wave 14B k_linear_nvfp4_tm_smem (T=2..4) & k_linear_nvfp4_hmma_k256 (T>=5)! */
    launch_linear_bf16(X, W, Y, T, accumulate, st);
}

/* Wave 15D: Fused Linear + Clamped Squared-ReLU for MTP shared_up_proj (0-ULP bit-exact,
 * eliminates launch_clamped_relu2_inplace + BF16 round-trip on BOTH NVFP4 & MXFP8/BF16 paths!). */
void mtp_launch_linear_bf16_relu2(
    const __nv_bfloat16* X,
    const M5LinearWeight& W,
    __nv_bfloat16* Y,
    uint32_t T,
    float relu2_clamp,
    cudaStream_t st)
{
    if (T == 0u || W.rows == 0u || W.cols == 0u) return;
    if (T == 1u && W.format == M5_WEIGHT_NVFP4 && W.data != nullptr && W.scale != nullptr) {
        const uint8_t* w_packed = reinterpret_cast<const uint8_t*>(W.data);
        const bool fast_64 =
            ((W.cols & 63u) == 0u) &&
            ((W.rows & 1u) == 0u) &&
            ((((uintptr_t)w_packed & 31u) == 0u)) &&
            ((((uintptr_t)W.scale  & 3u)  == 0u)) &&
            ((((uintptr_t)X        & 15u) == 0u));
        if (fast_64) {
            const uint32_t grid_x = std::min<uint32_t>(288u, (W.rows + 15u) / 16u);
            if (W.cols <= 6144u) {
                m5_launch_pdl(mtp_nvfp4_linear_t1_bf16_kernel<false, true, true>, dim3(grid_x), dim3(128u), 0, st,
                    X, w_packed, W.scale, W.scale2, Y, W.rows, W.cols, relu2_clamp);
            } else {
                m5_launch_pdl(mtp_nvfp4_linear_t1_bf16_kernel<false, true, false>, dim3(grid_x), dim3(128u), 0, st,
                    X, w_packed, W.scale, W.scale2, Y, W.rows, W.cols, relu2_clamp);
            }
            return;
        }
    }
    launch_linear_bf16_relu2(X, W, Y, T, relu2_clamp, st);
}

void mtp_launch_idx_w_proj_bf16(
    const __nv_bfloat16* X,
    const M5LinearWeight& W,
    __nv_bfloat16* Y,
    uint32_t B,
    cudaStream_t st)
{
    if (B == 0u || W.rows == 0u || W.cols == 0u) return;
    if (W.format == M5_WEIGHT_BF16 && W.data != nullptr &&
        W.cols <= 4096u && ((W.cols & 7u) == 0u) &&
        ((((uintptr_t)X | (uintptr_t)W.data) & 15u) == 0u)) {
        m5_launch_pdl(mtp_idx_w_proj_bf16_kernel, dim3(W.rows, B), dim3(256u), 0, st,
            X, reinterpret_cast<const __nv_bfloat16*>(W.data), Y, W.rows, W.cols);
        return;
    }
    mtp_launch_linear_bf16(X, W, Y, B, false, st);
}

void mtp_launch_idx_k_proj_bf16(
    const __nv_bfloat16* X,
    const M5LinearWeight& W,
    __nv_bfloat16* Y,
    uint32_t B,
    cudaStream_t st)
{
    if (B == 0u || W.rows == 0u || W.cols == 0u) return;
    if (W.format == M5_WEIGHT_BF16 && W.data != nullptr &&
        B <= 8u && W.cols <= 3072u && ((W.cols & 7u) == 0u) &&
        ((((uintptr_t)X | (uintptr_t)W.data) & 15u) == 0u)) {
        const uint32_t gx = (W.rows + 1u) >> 1;
        const __nv_bfloat16* w_ptr = reinterpret_cast<const __nv_bfloat16*>(W.data);
        if (B == 1u) {
            m5_launch_pdl(mtp_idx_k_proj_bf16_kernel<1u>, dim3(gx), dim3(64u), 0, st,
                X, w_ptr, Y, 1u, W.rows, W.cols);
        } else if (B <= 4u) {
            m5_launch_pdl(mtp_idx_k_proj_bf16_kernel<4u>, dim3(gx), dim3(64u), 0, st,
                X, w_ptr, Y, B, W.rows, W.cols);
        } else {
            m5_launch_pdl(mtp_idx_k_proj_bf16_kernel<8u>, dim3(gx), dim3(64u), 0, st,
                X, w_ptr, Y, B, W.rows, W.cols);
        }
        return;
    }
    mtp_launch_linear_bf16(X, W, Y, B, false, st);
}

static std::atomic<uint64_t> g_mtp_cow_epoch_seq{1ull};

void mtp_cow_invalidate_slot(const M5MtpModule* mtp, uint32_t sess) {
    if (!mtp) return;
    std::lock_guard<std::mutex> lk(mtp->kv_cow.mu);
    if (sess < mtp->kv_cow.slot_state.size()) {
        M5MtpModule::MtpSlotCowState& st = mtp->kv_cow.slot_state[sess];
        st.kv_start = UINT32_MAX;
        st.lane     = -1;
        st.full_chunks.clear();
    }
}

void mtp_cow_truncate_slot(const M5MtpModule* mtp, uint32_t sess, uint32_t valid_rel_len) {
    if (!mtp) return;
    std::lock_guard<std::mutex> lk(mtp->kv_cow.mu);
    if (sess < mtp->kv_cow.slot_state.size()) {
        M5MtpModule::MtpSlotCowState& st = mtp->kv_cow.slot_state[sess];
        const size_t keep_chunks = (size_t)(valid_rel_len / M5MtpModule::MtpKvCowStore::CHUNK_TOKS);
        if (st.full_chunks.size() > keep_chunks) {
            st.full_chunks.resize(keep_chunks);
        }
        if (keep_chunks == 0u && valid_rel_len == 0u) {
            st.kv_start = UINT32_MAX;
            st.lane     = -1;
        }
    }
}

void mtp_cow_release_manifest_if_owned(const M5MtpModule* mtp, const void* bytes, size_t nbytes) {
    if (!mtp || !bytes || nbytes != sizeof(M5MtpModule::MtpKvCowManifest)) return;
    M5MtpModule::MtpKvCowManifest m{};
    std::memcpy(&m, bytes, sizeof(m));
    if (m.magic != M5MtpModule::MtpKvCowStore::MAGIC ||
        m.version != M5MtpModule::MtpKvCowStore::VERSION ||
        m.epoch != mtp->kv_cow.epoch) {
        return;
    }
    std::lock_guard<std::mutex> lk(mtp->kv_cow.mu);
    mtp->kv_cow.handles.erase(m.handle_id);
}

void mtp_cow_enqueue_chunk_d2h(const M5MtpModule* mtp, uint32_t lane,
                               uint32_t rel_off, uint32_t n_toks,
                               uint8_t* dst, cudaStream_t st) {
    const uint64_t gpu_base   = (uint64_t)lane * mtp->max_ctx + rel_off;
    const size_t   kv_elem_b  = mtp->kv_fp8 ? 1u : 2u;
    const size_t   kv_b       = (size_t)n_toks * mtp->head_dim * kv_elem_b;
    const size_t   kv_sc_b    = mtp->kv_fp8 ? ((size_t)n_toks * (mtp->head_dim >> 5) * sizeof(float)) : 0u;
    const bool     has_idx    = (mtp->has_indexer && mtp->idx_k_cache != nullptr);
    const size_t   idx_elem_b = mtp->idx_fp8 ? 1u : 2u;
    const size_t   idx_b      = has_idx ? ((size_t)n_toks * mtp->idx_head_dim * idx_elem_b) : 0u;
    const size_t   idx_sc_b   = (has_idx && mtp->idx_fp8)
                                    ? ((size_t)n_toks * (mtp->idx_head_dim >> 5) * sizeof(float))
                                    : 0u;

    cudaMemcpyAsync(dst, static_cast<const uint8_t*>(mtp->k_cache) + gpu_base * mtp->head_dim * kv_elem_b,
                    kv_b, cudaMemcpyDeviceToHost, st);
    dst += kv_b;
    cudaMemcpyAsync(dst, static_cast<const uint8_t*>(mtp->v_cache) + gpu_base * mtp->head_dim * kv_elem_b,
                    kv_b, cudaMemcpyDeviceToHost, st);
    dst += kv_b;
    if (kv_sc_b > 0u) {
        cudaMemcpyAsync(dst, reinterpret_cast<const uint8_t*>(mtp->k_scale_cache + gpu_base * (mtp->head_dim >> 5)),
                        kv_sc_b, cudaMemcpyDeviceToHost, st);
        dst += kv_sc_b;
        cudaMemcpyAsync(dst, reinterpret_cast<const uint8_t*>(mtp->v_scale_cache + gpu_base * (mtp->head_dim >> 5)),
                        kv_sc_b, cudaMemcpyDeviceToHost, st);
        dst += kv_sc_b;
    }
    if (idx_b > 0u) {
        cudaMemcpyAsync(dst, static_cast<const uint8_t*>(mtp->idx_k_cache) + gpu_base * mtp->idx_head_dim * idx_elem_b,
                        idx_b, cudaMemcpyDeviceToHost, st);
        dst += idx_b;
    }
    if (idx_sc_b > 0u) {
        cudaMemcpyAsync(dst, reinterpret_cast<const uint8_t*>(mtp->idx_k_scale + gpu_base * (mtp->idx_head_dim >> 5)),
                        idx_sc_b, cudaMemcpyDeviceToHost, st);
    }
}

void mtp_cow_enqueue_chunk_h2d(M5MtpModule* mtp, uint32_t lane,
                               uint32_t rel_off, uint32_t n_toks,
                               const uint8_t* src, cudaStream_t st) {
    const uint64_t gpu_base   = (uint64_t)lane * mtp->max_ctx + rel_off;
    const size_t   kv_elem_b  = mtp->kv_fp8 ? 1u : 2u;
    const size_t   kv_b       = (size_t)n_toks * mtp->head_dim * kv_elem_b;
    const size_t   kv_sc_b    = mtp->kv_fp8 ? ((size_t)n_toks * (mtp->head_dim >> 5) * sizeof(float)) : 0u;
    const bool     has_idx    = (mtp->has_indexer && mtp->idx_k_cache != nullptr);
    const size_t   idx_elem_b = mtp->idx_fp8 ? 1u : 2u;
    const size_t   idx_b      = has_idx ? ((size_t)n_toks * mtp->idx_head_dim * idx_elem_b) : 0u;
    const size_t   idx_sc_b   = (has_idx && mtp->idx_fp8)
                                    ? ((size_t)n_toks * (mtp->idx_head_dim >> 5) * sizeof(float))
                                    : 0u;

    cudaMemcpyAsync(static_cast<uint8_t*>(mtp->k_cache) + gpu_base * mtp->head_dim * kv_elem_b,
                    src, kv_b, cudaMemcpyHostToDevice, st);
    src += kv_b;
    cudaMemcpyAsync(static_cast<uint8_t*>(mtp->v_cache) + gpu_base * mtp->head_dim * kv_elem_b,
                    src, kv_b, cudaMemcpyHostToDevice, st);
    src += kv_b;
    if (kv_sc_b > 0u) {
        cudaMemcpyAsync(reinterpret_cast<uint8_t*>(mtp->k_scale_cache + gpu_base * (mtp->head_dim >> 5)),
                        src, kv_sc_b, cudaMemcpyHostToDevice, st);
        src += kv_sc_b;
        cudaMemcpyAsync(reinterpret_cast<uint8_t*>(mtp->v_scale_cache + gpu_base * (mtp->head_dim >> 5)),
                        src, kv_sc_b, cudaMemcpyHostToDevice, st);
        src += kv_sc_b;
    }
    if (idx_b > 0u) {
        cudaMemcpyAsync(static_cast<uint8_t*>(mtp->idx_k_cache) + gpu_base * mtp->idx_head_dim * idx_elem_b,
                        src, idx_b, cudaMemcpyHostToDevice, st);
        src += idx_b;
    }
    if (idx_sc_b > 0u) {
        cudaMemcpyAsync(reinterpret_cast<uint8_t*>(mtp->idx_k_scale + gpu_base * (mtp->idx_head_dim >> 5)),
                        src, idx_sc_b, cudaMemcpyHostToDevice, st);
    }
}

size_t mtp_vmm_chunk_for_bytes(size_t bytes) {
    if (bytes >= (256ULL << 20)) return (4ULL << 20);
    if (bytes >= (2ULL << 20))   return (2ULL << 20);
    return (4ULL << 20);
}

void mtp_release_slot_lane(M5MtpModule* mtp, uint32_t sess) {
    if (!mtp || sess >= mtp->slot_to_lane.size()) return;
    const int32_t lane = mtp->slot_to_lane[sess];
    if (lane >= 0 && (size_t)lane < mtp->lane_in_use.size()) {
        mtp->lane_in_use[(size_t)lane] = 0u;
    }
    mtp->slot_to_lane[sess] = -1;
    mtp_cow_invalidate_slot(mtp, sess);
}

uint32_t mtp_acquire_slot_lane(M5MtpModule* mtp, uint32_t sess) {
    if (!mtp || sess >= mtp->slot_to_lane.size()) return 0u;
    if (mtp->slot_to_lane[sess] >= 0) return (uint32_t)mtp->slot_to_lane[sess];
    for (uint32_t l = 0u; l < mtp->max_batch; ++l) {
        if (!mtp->lane_in_use[l]) {
            mtp->lane_in_use[l]     = 1u;
            mtp->slot_to_lane[sess] = (int32_t)l;
            return l;
        }
    }
    const uint32_t fallback = sess % mtp->max_batch;
    mtp->slot_to_lane[sess] = (int32_t)fallback;
    return fallback;
}

bool mtp_ensure_lane_mapped(M5MtpModule* mtp, uint32_t lane, uint32_t end_rel_pos, cudaStream_t st) {
    if (!mtp || end_rel_pos == 0u) return true;
    const uint32_t clamped  = std::min(end_rel_pos, mtp->max_ctx);
    const size_t   base_tok = (size_t)lane * mtp->max_ctx;
    const size_t   kv_bpt   = (size_t)mtp->head_dim * (mtp->kv_fp8 ? 1u : 2u);
    if (!mtp->k_slab.ensure_range_mapped(base_tok * kv_bpt, (size_t)clamped * kv_bpt, st) ||
        !mtp->v_slab.ensure_range_mapped(base_tok * kv_bpt, (size_t)clamped * kv_bpt, st)) {
        return false;
    }
    if (mtp->kv_fp8) {
        const size_t sc_bpt = (size_t)(mtp->head_dim >> 5) * sizeof(float);
        if (!mtp->k_scale_slab.ensure_range_mapped(base_tok * sc_bpt, (size_t)clamped * sc_bpt, st) ||
            !mtp->v_scale_slab.ensure_range_mapped(base_tok * sc_bpt, (size_t)clamped * sc_bpt, st)) {
            return false;
        }
    }
    if (mtp->has_indexer && mtp->idx_k_cache != nullptr) {
        const size_t idx_bpt = (size_t)mtp->idx_head_dim * (mtp->idx_fp8 ? 1u : 2u);
        if (!mtp->idx_k_slab.ensure_range_mapped(base_tok * idx_bpt, (size_t)clamped * idx_bpt, st)) {
            return false;
        }
        if (mtp->idx_fp8) {
            const size_t idx_sc_bpt = (size_t)(mtp->idx_head_dim >> 5) * sizeof(float);
            if (!mtp->idx_k_scale_slab.ensure_range_mapped(base_tok * idx_sc_bpt, (size_t)clamped * idx_sc_bpt, st)) {
                return false;
            }
        }
    }
    return true;
}

/* Zero-copy KV-only weight slice from fused qkv_proj (rows [q_dim .. q_dim + 2*D - 1]).
 * Eliminates 9x wasted Q-projection FLOPs & weight reads during mtp_history prefill & refresh! */
bool mtp_make_kv_weight_slice(const M5MtpModule* mtp, M5LinearWeight& out_kv) {
    if (!mtp || !mtp->fused_qkv || !mtp->qkv_proj.data) return false;
    const uint32_t q_dim   = mtp->num_heads * mtp->head_dim;
    const uint32_t kv_rows = 2u * mtp->head_dim;
    const uint32_t cols    = mtp->hidden_size;
    if (mtp->qkv_proj.rows < q_dim + kv_rows || mtp->qkv_proj.cols != cols) return false;

    const M5LinearWeight& qkv = mtp->qkv_proj;
    if (qkv.format == M5_WEIGHT_NVFP4 && ((cols % 32u) == 0u) && qkv.scale != nullptr) {
        out_kv       = qkv;
        out_kv.rows  = kv_rows;
        out_kv.data  = static_cast<const uint8_t*>(qkv.data) + (size_t)q_dim * (cols >> 1);
        out_kv.scale = qkv.scale + (size_t)q_dim * (cols >> 4);
        return true;
    }
    if (qkv.format == M5_WEIGHT_MXFP8 && ((cols % 32u) == 0u) && qkv.scale != nullptr) {
        out_kv       = qkv;
        out_kv.rows  = kv_rows;
        out_kv.data  = static_cast<const uint8_t*>(qkv.data) + (size_t)q_dim * cols;
        out_kv.scale = qkv.scale + (size_t)q_dim * (cols >> 5);
        return true;
    }
    if (qkv.format == M5_WEIGHT_BF16) {
        out_kv      = qkv;
        out_kv.rows = kv_rows;
        out_kv.data = static_cast<const __nv_bfloat16*>(qkv.data) + (size_t)q_dim * cols;
        return true;
    }
    if (qkv.format == M5_WEIGHT_FP8_TENSOR) {
        out_kv      = qkv;
        out_kv.rows = kv_rows;
        out_kv.data = static_cast<const uint8_t*>(qkv.data) + (size_t)q_dim * cols;
        return true;
    }
    if (qkv.format == M5_WEIGHT_FP8_CHANNEL && qkv.scale_f32 != nullptr) {
        out_kv           = qkv;
        out_kv.rows      = kv_rows;
        out_kv.data      = static_cast<const uint8_t*>(qkv.data) + (size_t)q_dim * cols;
        out_kv.scale_f32 = qkv.scale_f32 + q_dim;
        return true;
    }
    if (qkv.format == M5_WEIGHT_FP8_BLOCK128 && qkv.scale_f32 != nullptr && ((q_dim % 128u) == 0u)) {
        out_kv           = qkv;
        out_kv.rows      = kv_rows;
        out_kv.data      = static_cast<const uint8_t*>(qkv.data) + (size_t)q_dim * cols;
        out_kv.scale_f32 = qkv.scale_f32 + (size_t)(q_dim / 128u) * ((cols + 127u) / 128u);
        return true;
    }
    return false;
}

size_t mtp_kv_bytes_per_token(const M5MtpModule* mtp) {
    if (!mtp) return 0u;
    size_t b = 2u * (size_t)mtp->head_dim * (mtp->kv_fp8 ? 1u : 2u);
    if (mtp->kv_fp8) {
        b += 2u * (size_t)(mtp->head_dim >> 5) * sizeof(float);
    }
    if (mtp->has_indexer && mtp->idx_k_cache != nullptr) {
        b += (size_t)mtp->idx_head_dim * (mtp->idx_fp8 ? 1u : 2u);
        if (mtp->idx_fp8) {
            b += (size_t)(mtp->idx_head_dim >> 5) * sizeof(float);
        }
    }
    return b;
}

/* Track 7A: Lightweight batched projection-only MTP KV + DSA indexer population:
 *   (tok, h) -> enorm(emb(tok)) || hnorm(h) -> eh_proj -> input_ln -> kv_proj + idx_k (+ k_norm) -> KV write.
 * Reuses eng->d_streams and eng->d_moe_routed_in (both strictly dead after trunk layers / before AR decode)
 * so ZERO extra GPU scratch memory is allocated. */
void mtp_project_and_write_kv_batch(
    M5Engine* eng,
    M5MtpModule* mtp,
    uint32_t M,
    const int32_t* d_tokens,
    uint32_t tok_offset,
    const __nv_bfloat16* d_prev_h,
    const __nv_bfloat16* d_h_arr,
    const uint32_t* d_h_slot_ids,
    const uint32_t* d_lanes,
    const uint32_t* d_rel_pos,
    uint32_t fixed_lane,
    uint32_t base_rel_pos,
    cudaStream_t st)
{
    if (!eng || !mtp || !mtp->ready || M == 0u || !d_tokens || !d_h_arr) return;

    const M5ModelConfig& c = eng->cfg;
    const uint32_t H       = mtp->hidden_size;
    const uint32_t D       = mtp->head_dim;
    const uint32_t q_dim   = mtp->num_heads * D;
    const bool sdsa_enabled = (mtp->idx_topk > 0u && c.index_topk > 0u && !eng->opts.disable_sdsa);
    const bool use_indexer  = (sdsa_enabled && mtp->has_indexer && mtp->idx_k_cache != nullptr);

    M5LinearWeight kv_slice{};
    const bool use_kv_slice = mtp_make_kv_weight_slice(mtp, kv_slice);
    const uint32_t kv_out_cols = use_kv_slice
        ? (2u * D)
        : (mtp->fused_qkv ? (q_dim + 2u * D) : (2u * D));

    auto align256 = [](size_t n) -> size_t { return (n + 255u) & ~size_t(255u); };

    const size_t per_tok_a = (size_t)(2u * H) * sizeof(__nv_bfloat16);
    const size_t per_tok_b = (size_t)(H + kv_out_cols + (use_indexer ? mtp->idx_head_dim : 0u)) * sizeof(__nv_bfloat16);
    const size_t per_tok   = std::max(per_tok_a, per_tok_b);

    uint32_t max_tile = 0u;
    if (eng->d_streams && eng->d_moe_routed_in && eng->d_streams_bytes > 768u && per_tok > 0u) {
        const size_t fit = (eng->d_streams_bytes - 768u) / per_tok;
        max_tile = (uint32_t)std::min<size_t>(fit, eng->max_work_tokens);
    }
    const bool use_engine_scratch = (max_tile >= 1u);
    const uint32_t tile_cap       = use_engine_scratch ? max_tile : 1u;

    uint32_t t0 = 0u;
    uint32_t eff_tile_cap = tile_cap;
    /* For non-graph MXFP8 verify-refresh / AR-ingest (8 <= M <= 21), avoid launch_linear_bf16's
     * T>=8 eager dequant+cuBLAS fallback (~396 us) by staying in native HMMA/SMEM tiles (~128-285 us). */
    if (mtp->eh_proj.format == M5_WEIGHT_MXFP8 && M >= 8u && M <= 21u) {
        if (M == 8u) {
            eff_tile_cap = std::min(eff_tile_cap, 4u);
        } else {
            eff_tile_cap = std::min(eff_tile_cap, 7u);
        }
    }
    while (t0 < M) {
        const uint32_t cur = std::min(M - t0, eff_tile_cap);

        __nv_bfloat16* d_eh_2h  = nullptr;
        __nv_bfloat16* d_h_buf  = nullptr;
        __nv_bfloat16* d_x_norm = nullptr;
        __nv_bfloat16* d_kv_buf = nullptr;
        __nv_bfloat16* d_idx_k  = nullptr;

        if (use_engine_scratch) {
            uint8_t* s_base = static_cast<uint8_t*>(eng->d_streams);
            d_eh_2h  = reinterpret_cast<__nv_bfloat16*>(s_base);
            d_h_buf  = eng->d_moe_routed_in;
            size_t off = 0u;
            d_x_norm = reinterpret_cast<__nv_bfloat16*>(s_base + off);
            off = align256(off + (size_t)cur * H * sizeof(__nv_bfloat16));
            d_kv_buf = reinterpret_cast<__nv_bfloat16*>(s_base + off);
            off = align256(off + (size_t)cur * kv_out_cols * sizeof(__nv_bfloat16));
            d_idx_k  = use_indexer ? reinterpret_cast<__nv_bfloat16*>(s_base + off) : nullptr;
        } else {
            d_eh_2h  = mtp->d_eh_2h;
            d_h_buf  = mtp->d_h;
            d_x_norm = mtp->d_x_norm;
            d_kv_buf = mtp->d_qkv_buf;
            d_idx_k  = use_indexer ? mtp->d_idx_k : nullptr;
        }

        const __nv_bfloat16* tile_prev_h  = (t0 == 0u) ? d_prev_h : nullptr;
        const __nv_bfloat16* tile_h_arr   = d_h_arr;
        const uint32_t*      tile_h_slots = d_h_slot_ids ? (d_h_slot_ids + t0) : nullptr;
        if (t0 > 0u && d_h_slot_ids == nullptr) {
            const size_t h_off = (d_prev_h != nullptr) ? (size_t)(t0 - 1u) : (size_t)t0;
            tile_h_arr = d_h_arr + h_off * H;
        }

        const bool fast_u4 =
            ((H & 7u) == 0u) && (H <= 4096u) &&
            ((((uintptr_t)eng->embed_tokens | (uintptr_t)tile_h_arr |
               (uintptr_t)mtp->enorm_w | (uintptr_t)mtp->hnorm_w |
               (uintptr_t)d_eh_2h | (tile_prev_h ? (uintptr_t)tile_prev_h : 0u)) & 15u) == 0u);
        if (fast_u4) {
            m5_launch_pdl(mtp_history_embed_enorm_hnorm_concat_u4_kernel, dim3(cur), dim3(256u), 0, st,
                eng->embed_tokens, d_tokens + t0, tok_offset,
                tile_prev_h, tile_h_arr, tile_h_slots,
                mtp->enorm_w, mtp->hnorm_w, d_eh_2h,
                cur, H, mtp->vocab_size, mtp->rms_eps);
        } else {
            m5_launch_pdl(mtp_history_embed_enorm_hnorm_concat_general_kernel, dim3(cur), dim3(256u), 0, st,
                eng->embed_tokens, d_tokens + t0, tok_offset,
                tile_prev_h, tile_h_arr, tile_h_slots,
                mtp->enorm_w, mtp->hnorm_w, d_eh_2h,
                cur, H, mtp->vocab_size, mtp->rms_eps);
        }

        mtp_launch_linear_bf16(d_eh_2h, mtp->eh_proj, d_h_buf, cur, false, st);
        launch_rmsnorm_bf16(d_h_buf, mtp->input_ln_w, d_x_norm, cur, H, mtp->rms_eps, st);

        const __nv_bfloat16* k_base   = nullptr;
        const __nv_bfloat16* v_base   = nullptr;
        uint32_t             k_stride = D;
        uint32_t             v_stride = D;
        if (use_kv_slice) {
            mtp_launch_linear_bf16(d_x_norm, kv_slice, d_kv_buf, cur, false, st);
            k_base   = d_kv_buf;
            v_base   = d_kv_buf + D;
            k_stride = 2u * D;
            v_stride = 2u * D;
        } else if (mtp->fused_qkv) {
            mtp_launch_linear_bf16(d_x_norm, mtp->qkv_proj, d_kv_buf, cur, false, st);
            k_base   = d_kv_buf + q_dim;
            v_base   = d_kv_buf + q_dim + D;
            k_stride = q_dim + 2u * D;
            v_stride = q_dim + 2u * D;
        } else {
            __nv_bfloat16* d_k_tmp = d_kv_buf;
            __nv_bfloat16* d_v_tmp = d_kv_buf + (size_t)cur * D;
            mtp_launch_linear_bf16(d_x_norm, mtp->k_proj, d_k_tmp, cur, false, st);
            mtp_launch_linear_bf16(d_x_norm, mtp->v_proj, d_v_tmp, cur, false, st);
            k_base   = d_k_tmp;
            v_base   = d_v_tmp;
            k_stride = D;
            v_stride = D;
        }

        if (use_indexer) {
            mtp_launch_idx_k_proj_bf16(d_x_norm, mtp->idx_k_proj, d_idx_k, cur, st);
            if (mtp->idx_multi_head && mtp->idx_k_norm_w) {
                launch_layernorm_bf16(d_idx_k, mtp->idx_k_norm_w, mtp->idx_k_norm_b,
                                      d_idx_k, cur, mtp->idx_head_dim, mtp->idx_norm_eps, st);
            }
        }

        m5_launch_pdl(mtp_kv_write_batch_kernel, dim3(cur), dim3(256u), 0, st,
            k_base, k_stride, v_base, v_stride,
            use_indexer ? d_idx_k : nullptr,
            mtp->k_cache, mtp->v_cache,
            mtp->kv_fp8 ? mtp->k_scale_cache : nullptr,
            mtp->kv_fp8 ? mtp->v_scale_cache : nullptr,
            use_indexer ? mtp->idx_k_cache : nullptr,
            (use_indexer && mtp->idx_fp8) ? mtp->idx_k_scale : nullptr,
            d_lanes   ? (d_lanes + t0)   : nullptr,
            d_rel_pos ? (d_rel_pos + t0) : nullptr,
            fixed_lane, base_rel_pos + t0,
            cur, mtp->max_ctx, D, mtp->idx_head_dim,
            mtp->kv_fp8, mtp->idx_fp8);

        t0 += cur;
    }
}

/* ============================================================================
 * 5. Unified Single-Step MTP Forward (Dense & Sparse DSA, BF16 & FP8 KV/Idx,
 *    16-Head MQA Split-K, Fused QKV, Fork-Join Routed + Shared MoE Overlap)
 * ============================================================================ */

void enqueue_mtp_single_step_logits(
    M5MtpModule* mtp, M5Engine* eng,
    const int32_t* d_tok_in, const __nv_bfloat16* d_h_in,
    __nv_bfloat16* d_h_out, uint32_t depth_off, uint32_t v_draft,
    bool sparse_mode, bool allow_fork,
    cudaStream_t st, cudaStream_t moe_st,
    cudaEvent_t ev_fork, cudaEvent_t ev_join,
    int32_t* d_greedy_out_tok = nullptr)
{
    const M5ModelConfig& c = eng->cfg;
    const uint32_t H     = mtp->hidden_size;
    const uint32_t D     = mtp->head_dim;
    const uint32_t q_dim = mtp->num_heads * D;
    const bool sdsa_enabled = (mtp->idx_topk > 0u && c.index_topk > 0u && !eng->opts.disable_sdsa);
    const bool use_indexer  = (sdsa_enabled && mtp->has_indexer && mtp->idx_k_cache != nullptr);
    const bool do_sparse    = (sparse_mode && use_indexer);
    const bool do_fork      = allow_fork && !mtp->disable_shortcut &&
                              (moe_st != nullptr) && (ev_fork != nullptr) && (ev_join != nullptr);
    const float attn_scale  = 1.0f / std::sqrt((float)D);

    /* 1. Fused embed(*d_tok_in) + enorm(e) || hnorm(h_in) -> eh_proj */
    const bool fused_emb_ok =
        ((H & 7u) == 0u) && (H <= 4096u) &&
        ((((uintptr_t)eng->embed_tokens | (uintptr_t)d_h_in |
           (uintptr_t)mtp->enorm_w | (uintptr_t)mtp->hnorm_w | (uintptr_t)mtp->d_eh_2h) & 15u) == 0u);
    if (fused_emb_ok) {
        m5_launch_pdl(mtp_embed_enorm_hnorm_concat_u4_kernel, dim3(1u), dim3(256u), 0, st,
            eng->embed_tokens, d_tok_in, d_h_in, mtp->enorm_w, mtp->hnorm_w,
            mtp->d_eh_2h, H, mtp->vocab_size, mtp->rms_eps);
    } else {
        const bool emb_u4 = ((H & 7u) == 0u) &&
                            ((((uintptr_t)eng->embed_tokens | (uintptr_t)mtp->d_tok_emb) & 15u) == 0u);
        const uint32_t emb_threads = emb_u4 ? (H >> 3) : H;
        m5_launch_pdl(gather_embed_from_ptr_kernel, dim3((emb_threads + 255u) / 256u), dim3(256u), 0, st,
            eng->embed_tokens, d_tok_in, mtp->d_tok_emb, H, mtp->vocab_size);
        launch_mtp_enorm_hnorm_concat(mtp->d_tok_emb, d_h_in, mtp->enorm_w, mtp->hnorm_w,
                                      mtp->d_eh_2h, 1u, H, mtp->rms_eps, st);
    }
    mtp_launch_linear_bf16(mtp->d_eh_2h, mtp->eh_proj, mtp->d_h, 1u, false, st);

    /* 2. Shortcut MoE pre-attention norm (+ fused input_ln dual RMSNorm!) + Fork Routed MoE onto moe_st */
    bool input_ln_done = false;
    if (!mtp->disable_shortcut) {
        const bool dual_ln_ok =
            ((H & 7u) == 0u) && (H <= 4096u) &&
            ((((uintptr_t)mtp->d_h | (uintptr_t)mtp->shortcut_input_ln_w | (uintptr_t)mtp->input_ln_w |
               (uintptr_t)mtp->d_routed_in | (uintptr_t)mtp->d_x_norm) & 15u) == 0u);
        if (dual_ln_ok) {
            m5_launch_pdl(mtp_dual_rmsnorm_u4_kernel, dim3(1u), dim3(256u), 0, st,
                mtp->d_h, mtp->shortcut_input_ln_w, mtp->input_ln_w,
                mtp->d_routed_in, mtp->d_x_norm, 1u, H, mtp->rms_eps);
            input_ln_done = true;
        } else {
            launch_rmsnorm_bf16(mtp->d_h, mtp->shortcut_input_ln_w, mtp->d_routed_in, 1u, H, mtp->rms_eps, st);
        }
        if (do_fork) {
            cudaEventRecord(ev_fork, st);
            cudaStreamWaitEvent(moe_st, ev_fork, 0);
            launch_m5_moe_router(mtp->d_routed_in, mtp->gate_w_bf16, mtp->gate_w_fp32, mtp->e_score_bias,
                                 mtp->d_topk_ids, mtp->d_topk_w, 1u, H,
                                 c.n_routed_experts, c.num_experts_per_tok,
                                 c.routed_scaling_factor, c.router_bias_space, moe_st);
            mtp_launch_linear_bf16(mtp->d_routed_in, mtp->fc1_latent_proj, mtp->d_lat_in, 1u, false, moe_st);
            launch_m5_routed_experts(mtp->d_lat_in, mtp->experts, mtp->d_topk_ids, mtp->d_topk_w,
                                     mtp->d_lat_out, mtp->d_moe_mid, mtp->d_moe_acc,
                                     1u, c.num_experts_per_tok, mtp->act_clamp, moe_st);
            if (c.moe_use_norm_before_up && mtp->fc2_norm_w) {
                launch_rmsnorm_bf16(mtp->d_lat_out, mtp->fc2_norm_w, mtp->d_lat_out,
                                    1u, c.moe_latent_size, mtp->rms_eps, moe_st);
            }
            mtp_launch_linear_bf16(mtp->d_lat_out, mtp->fc2_latent_proj, mtp->d_moe_out, 1u, false, moe_st);
        }
    }

    /* 3. Single-layer NoPE MQA Attention (+ Group-32 FP8/BF16 KV & DSA Lightning Indexer) */
    if (!input_ln_done) {
        launch_rmsnorm_bf16(mtp->d_h, mtp->input_ln_w, mtp->d_x_norm, 1u, H, mtp->rms_eps, st);
    }
    /* Wave 22B: Schedule tiny idx_w_proj immediately after input_ln/ev_fork (while moe_st runs router),
     * preventing scheduling stalls behind k_m5_expert_up later in the sparse attention path! */
    if (do_sparse && mtp->idx_multi_head) {
        mtp_launch_idx_w_proj_bf16(mtp->d_x_norm, mtp->idx_w_proj, mtp->d_idx_w, 1u, st);
    }

    const __nv_bfloat16* q_ptr = mtp->d_q;
    const __nv_bfloat16* k_ptr = mtp->d_k;
    const __nv_bfloat16* v_ptr = mtp->d_v;
    if (mtp->fused_qkv) {
        mtp_launch_linear_bf16(mtp->d_x_norm, mtp->qkv_proj, mtp->d_qkv_buf, 1u, false, st);
        if (((q_dim & 7u) == 0u) && ((D & 7u) == 0u) && ((((uintptr_t)mtp->d_qkv_buf) & 15u) == 0u)) {
            /* Zero-copy 16B-aligned slices directly inside d_qkv_buf (0 split kernel launch!) */
            q_ptr = mtp->d_qkv_buf;
            k_ptr = mtp->d_qkv_buf + q_dim;
            v_ptr = mtp->d_qkv_buf + q_dim + D;
        } else {
            const uint32_t qkv_items = q_dim + 2u * D;
            m5_launch_pdl(split_qkv_one_kernel, dim3((qkv_items + 255u) / 256u), dim3(256u), 0, st,
                mtp->d_qkv_buf, mtp->d_q, mtp->d_k, mtp->d_v, q_dim, D);
        }
    } else {
        mtp_launch_linear_bf16(mtp->d_x_norm, mtp->q_proj, mtp->d_q, 1u, false, st);
        mtp_launch_linear_bf16(mtp->d_x_norm, mtp->k_proj, mtp->d_k, 1u, false, st);
        mtp_launch_linear_bf16(mtp->d_x_norm, mtp->v_proj, mtp->d_v, 1u, false, st);
    }

    if (use_indexer) {
        mtp_launch_idx_k_proj_bf16(mtp->d_x_norm, mtp->idx_k_proj, mtp->d_idx_k, 1u, st);
        if (mtp->idx_multi_head && mtp->idx_k_norm_w) {
            launch_layernorm_bf16(mtp->d_idx_k, mtp->idx_k_norm_w, mtp->idx_k_norm_b,
                                  mtp->d_idx_k, 1u, mtp->idx_head_dim, mtp->idx_norm_eps, st);
        }
    }

    /* 3a. Write K, V (+ optional idx_k) into VmmSlab cache at (lane, base_rel_pos + depth_off) */
    m5_launch_pdl(mtp_kv_write_devpos_kernel, dim3(1u), dim3(256u), 0, st,
        k_ptr, v_ptr, use_indexer ? mtp->d_idx_k : nullptr,
        mtp->k_cache, mtp->v_cache,
        mtp->kv_fp8 ? mtp->k_scale_cache : nullptr,
        mtp->kv_fp8 ? mtp->v_scale_cache : nullptr,
        use_indexer ? mtp->idx_k_cache : nullptr,
        (use_indexer && mtp->idx_fp8) ? mtp->idx_k_scale : nullptr,
        mtp->d_mtp_meta, depth_off, mtp->max_ctx, D, mtp->idx_head_dim,
        mtp->kv_fp8, mtp->idx_fp8);

    /* 3b. Optional Sparse DSA Lightning Indexer Scoring + Multi-CTA 3-Pass Exact Radix Top-K */
    if (do_sparse) {
        const __nv_bfloat16* q_in_idx = mtp->d_x_norm;
        if (mtp->idx_multi_head && mtp->idx_q_norm_w) {
            launch_layernorm_bf16(mtp->d_x_norm, mtp->idx_q_norm_w, mtp->idx_q_norm_b,
                                  mtp->d_idx_q_in, 1u, H, mtp->idx_norm_eps, st);
            q_in_idx = mtp->d_idx_q_in;
        }
        mtp_launch_linear_bf16(q_in_idx, mtp->idx_q_proj, mtp->d_idx_q, 1u, false, st);

        const uint32_t nh = (mtp->idx_n_heads > 0u) ? mtp->idx_n_heads : 1u;
        const bool fast_fp8_d128 =
            mtp->idx_fp8 && (mtp->idx_k_scale != nullptr) &&
            (mtp->idx_head_dim == 128u) && (nh <= 8u) &&
            ((((uintptr_t)mtp->d_idx_q | (uintptr_t)mtp->idx_k_cache) & 15u) == 0u);
        if (fast_fp8_d128) {
            const uint32_t max_chunks = (mtp->max_ctx + 15u) >> 4;
            const uint32_t score_gx   = std::max(1u, std::min(max_chunks, 256u));
            m5_launch_pdl(mtp_dsa_score_fp8_d128_devpos_kernel, dim3(score_gx), dim3(128u), 0, st,
                mtp->d_idx_q, mtp->idx_k_cache, mtp->idx_k_scale,
                mtp->idx_multi_head ? mtp->d_idx_w : nullptr,
                mtp->d_mtp_meta, depth_off, mtp->max_ctx,
                nh, mtp->idx_topk, mtp->d_idx_scores, mtp->d_idx_valid);
        } else {
            const uint32_t max_tiles = (mtp->max_ctx + 3u) >> 2;
            const uint32_t score_gx  = std::max(1u, std::min(max_tiles, 256u));
            if (mtp->idx_fp8 && mtp->idx_k_scale != nullptr) {
                m5_launch_pdl(mtp_dsa_score_general_devpos_kernel<true>, dim3(score_gx), dim3(128u), 0, st,
                    mtp->d_idx_q, mtp->idx_k_cache, mtp->idx_k_scale,
                    mtp->idx_multi_head ? mtp->d_idx_w : nullptr,
                    mtp->d_mtp_meta, depth_off, mtp->max_ctx,
                    nh, mtp->idx_head_dim, mtp->idx_topk, mtp->d_idx_scores, mtp->d_idx_valid);
            } else {
                m5_launch_pdl(mtp_dsa_score_general_devpos_kernel<false>, dim3(score_gx), dim3(128u), 0, st,
                    mtp->d_idx_q, mtp->idx_k_cache, nullptr,
                    mtp->idx_multi_head ? mtp->d_idx_w : nullptr,
                    mtp->d_mtp_meta, depth_off, mtp->max_ctx,
                    nh, mtp->idx_head_dim, mtp->idx_topk, mtp->d_idx_scores, mtp->d_idx_valid);
            }
        }

        const uint32_t topk_gx = std::max(1u, std::min((mtp->max_ctx + 1023u) >> 10, 48u));
        m5_launch_pdl(mtp_dsa_topk_find_bin_kernel<0>, dim3(1u), dim3(256u), 0, st,
            mtp->d_mtp_meta, depth_off, mtp->max_ctx, mtp->idx_topk, mtp->d_idx_valid);
        m5_launch_pdl(mtp_dsa_topk_pass_emit_kernel<1>, dim3(topk_gx), dim3(256u), 0, st,
            mtp->d_idx_scores, mtp->d_mtp_meta, depth_off, mtp->max_ctx, mtp->idx_topk, mtp->d_idx_topk);
        m5_launch_pdl(mtp_dsa_topk_find_bin_kernel<1>, dim3(1u), dim3(256u), 0, st,
            mtp->d_mtp_meta, depth_off, mtp->max_ctx, mtp->idx_topk, mtp->d_idx_valid);
        m5_launch_pdl(mtp_dsa_topk_pass_emit_kernel<2>, dim3(topk_gx), dim3(256u), 0, st,
            mtp->d_idx_scores, mtp->d_mtp_meta, depth_off, mtp->max_ctx, mtp->idx_topk, mtp->d_idx_topk);
        m5_launch_pdl(mtp_dsa_topk_find_bin_kernel<2>, dim3(1u), dim3(256u), 0, st,
            mtp->d_mtp_meta, depth_off, mtp->max_ctx, mtp->idx_topk, mtp->d_idx_valid);
        m5_launch_pdl(mtp_dsa_topk_emit_final_kernel, dim3(topk_gx), dim3(256u), 0, st,
            mtp->d_idx_scores, mtp->d_mtp_meta, depth_off, mtp->max_ctx, mtp->idx_topk,
            mtp->d_idx_topk, mtp->d_idx_valid);
    }

    /* 3c. 16-Head MQA KV-Sharing Split-K Attention (D=256 fast path) or General Fallback */
    const bool fast_splitk_d256 =
        (D == 256u) && (mtp->num_heads <= MTP_ATTN_MAX_HEADS) &&
        ((((uintptr_t)q_ptr | (uintptr_t)mtp->d_attn_tmp |
           (uintptr_t)mtp->k_cache | (uintptr_t)mtp->v_cache) & 15u) == 0u);
    if (fast_splitk_d256) {
        const uint32_t num_hgroups = (mtp->num_heads + 15u) >> 4;
        const uint32_t num_splits  = std::min<uint32_t>(16u, std::max(1u, MTP_ATTN_MAX_SLOTS / num_hgroups));
        const dim3 grid(num_splits, num_hgroups);
        if (mtp->kv_fp8) {
            m5_launch_pdl(mtp_mqa_decode_splitk_d256_kernel<true>, grid, dim3(512u), 0, st,
                q_ptr, mtp->k_cache, mtp->v_cache, mtp->k_scale_cache, mtp->v_scale_cache,
                mtp->d_mtp_meta,
                do_sparse ? mtp->d_idx_topk  : nullptr,
                do_sparse ? mtp->d_idx_valid : nullptr,
                mtp->d_attn_tmp, depth_off, mtp->max_ctx,
                mtp->num_heads, mtp->idx_topk, num_splits, attn_scale);
        } else {
            m5_launch_pdl(mtp_mqa_decode_splitk_d256_kernel<false>, grid, dim3(512u), 0, st,
                q_ptr, mtp->k_cache, mtp->v_cache, nullptr, nullptr,
                mtp->d_mtp_meta,
                do_sparse ? mtp->d_idx_topk  : nullptr,
                do_sparse ? mtp->d_idx_valid : nullptr,
                mtp->d_attn_tmp, depth_off, mtp->max_ctx,
                mtp->num_heads, mtp->idx_topk, num_splits, attn_scale);
        }
        if (num_splits > 1u) {
            m5_launch_pdl(mtp_mqa_decode_reduce_d256_kernel, dim3(mtp->num_heads), dim3(256u), 0, st,
                mtp->d_mtp_meta,
                do_sparse ? mtp->d_idx_topk  : nullptr,
                do_sparse ? mtp->d_idx_valid : nullptr,
                mtp->d_attn_tmp, depth_off, mtp->max_ctx,
                mtp->num_heads, mtp->idx_topk, num_splits);
        }
    } else {
        m5_launch_pdl(mtp_attn_general_devpos_kernel, dim3(mtp->num_heads), dim3(128u), 0, st,
            q_ptr, mtp->k_cache, mtp->v_cache,
            mtp->kv_fp8 ? mtp->k_scale_cache : nullptr,
            mtp->kv_fp8 ? mtp->v_scale_cache : nullptr,
            mtp->d_mtp_meta,
            do_sparse ? mtp->d_idx_topk  : nullptr,
            do_sparse ? mtp->d_idx_valid : nullptr,
            mtp->d_attn_tmp, depth_off, mtp->max_ctx,
            D, mtp->idx_topk, attn_scale, mtp->kv_fp8);
    }

    mtp_launch_linear_bf16(mtp->d_attn_tmp, mtp->o_proj, mtp->d_attn_out, 1u, false, st);

    /* 4. Fused in-place residual add + Pre-MoE norm, then Join Routed MoE + Shared Experts
     *    (run AFTER ev_join to avoid LPDDR5X bandwidth contention and preserve exact FP32 acc). */
    const bool fused_pre_moe_ok =
        ((H & 7u) == 0u) && (H <= 4096u) &&
        ((((uintptr_t)mtp->d_h | (uintptr_t)mtp->d_attn_out |
           (uintptr_t)mtp->pre_moe_ln_w | (uintptr_t)mtp->d_shared_in) & 15u) == 0u);
    if (fused_pre_moe_ok) {
        m5_launch_pdl(mtp_add_rmsnorm_inplace_u4_kernel, dim3(1u), dim3(256u), 0, st,
            mtp->d_h, mtp->d_attn_out, mtp->pre_moe_ln_w, mtp->d_shared_in, H, mtp->rms_eps);
    } else {
        launch_add_bf16(mtp->d_h, mtp->d_attn_out, H, st);
        launch_rmsnorm_bf16(mtp->d_h, mtp->pre_moe_ln_w, mtp->d_shared_in, 1u, H, mtp->rms_eps, st);
    }

    if (do_fork) {
        cudaEventRecord(ev_join, moe_st);
        cudaStreamWaitEvent(st, ev_join, 0);
    } else {
        const __nv_bfloat16* routed_in = mtp->disable_shortcut ? mtp->d_shared_in : mtp->d_routed_in;
        launch_m5_moe_router(routed_in, mtp->gate_w_bf16, mtp->gate_w_fp32, mtp->e_score_bias,
                             mtp->d_topk_ids, mtp->d_topk_w, 1u, H,
                             c.n_routed_experts, c.num_experts_per_tok,
                             c.routed_scaling_factor, c.router_bias_space, st);
        mtp_launch_linear_bf16(routed_in, mtp->fc1_latent_proj, mtp->d_lat_in, 1u, false, st);
        launch_m5_routed_experts(mtp->d_lat_in, mtp->experts, mtp->d_topk_ids, mtp->d_topk_w,
                                 mtp->d_lat_out, mtp->d_moe_mid, mtp->d_moe_acc,
                                 1u, c.num_experts_per_tok, mtp->act_clamp, st);
        if (c.moe_use_norm_before_up && mtp->fc2_norm_w) {
            launch_rmsnorm_bf16(mtp->d_lat_out, mtp->fc2_norm_w, mtp->d_lat_out,
                                1u, c.moe_latent_size, mtp->rms_eps, st);
        }
        mtp_launch_linear_bf16(mtp->d_lat_out, mtp->fc2_latent_proj, mtp->d_moe_out, 1u, false, st);
    }

    mtp_launch_linear_bf16_relu2(mtp->d_shared_in, mtp->shared_up_proj, mtp->d_moe_mid, 1u, mtp->act_clamp, st);
    mtp_launch_linear_bf16(mtp->d_moe_mid, mtp->shared_down_proj, mtp->d_moe_out, 1u, /*accumulate=*/true, st);

    const bool fused_final_ok =
        !(c.moe_shortcut_post_norm && mtp->shortcut_post_norm_w) &&
        ((H & 7u) == 0u) && (H <= 4096u) &&
        ((((uintptr_t)mtp->d_h | (uintptr_t)mtp->d_moe_out |
           (uintptr_t)mtp->final_ln_w | (uintptr_t)d_h_out) & 15u) == 0u);
    if (fused_final_ok) {
        m5_launch_pdl(mtp_add_rmsnorm_u4_kernel, dim3(1u), dim3(256u), 0, st,
            mtp->d_h, mtp->d_moe_out, mtp->final_ln_w, d_h_out, H, mtp->rms_eps);
    } else {
        if (c.moe_shortcut_post_norm && mtp->shortcut_post_norm_w) {
            launch_rmsnorm_bf16(mtp->d_moe_out, mtp->shortcut_post_norm_w, mtp->d_moe_out, 1u, H, mtp->rms_eps, st);
        }
        launch_add_bf16(mtp->d_h, mtp->d_moe_out, H, st);
        launch_rmsnorm_bf16(mtp->d_h, mtp->final_ln_w, d_h_out, 1u, H, mtp->rms_eps, st);
    }

    /* 5. Shared LM head:
     *    Wave 17A: For greedy drafting when eng->q2_lm_head is ready, reuse the resident Q2 table
     *    directly with zero extra VRAM (split V_draft: 196K on d==0 for 3x rare-token coverage,
     *    65K on d>=1 for -33% DRAM traffic vs NVFP4 64K) via fused online-argmax kernel!
     *    Stochastic (T > 0) or --no-lm-head-q2 fallback uses exact 64K shortlist (or optional NVFP4). */
    const uint32_t vd = std::min(v_draft, eng->lm_head.rows);
    M5Q2LmHeadView q2_view{};
    const bool use_q2_draft = (d_greedy_out_tok != nullptr) &&
                              mtp_q2_draft_enabled() &&
                              m5_engine_get_q2_lm_head_view(eng, &q2_view) &&
                              (q2_view.H == H) &&
                              (mtp->d_nvfp4_part_val != nullptr) &&
                              (mtp->d_nvfp4_part_idx != nullptr);
    if (use_q2_draft) {
        const uint32_t v_q2_cap = (depth_off == 0u) ? mtp_q2_draft_d0_vocab() : mtp_q2_draft_d1_vocab();
        const uint32_t v_q2     = std::min(q2_view.V, v_q2_cap);
        const int rmode = mtp_q2_draft_rescore_mode();
        const M5LinearWeight* rescore_w =
            (rmode >= 2 || (rmode == 1 && depth_off == 0u)) ? &eng->lm_head : nullptr;
        m5_mtp_launch_q2_draft_argmax(
            d_h_out, q2_view.codes, q2_view.meta, v_q2, q2_view.H,
            mtp->d_nvfp4_part_val, mtp->d_nvfp4_part_idx, M5MtpModule::NVFP4_ARGMAX_MAX_PARTS,
            d_greedy_out_tok, 1u, rescore_w, st);
    } else if (mtp->has_nvfp4_draft_lm && vd == mtp->draft_lm_nvfp4.rows) {
        if (d_greedy_out_tok != nullptr && mtp->d_nvfp4_part_val && mtp->d_nvfp4_part_idx) {
            m5_mtp_launch_nvfp4_lmhead_argmax(
                d_h_out, mtp->draft_lm_nvfp4,
                mtp->d_nvfp4_part_val, mtp->d_nvfp4_part_idx, M5MtpModule::NVFP4_ARGMAX_MAX_PARTS,
                d_greedy_out_tok, 1u, st);
        } else {
            m5_mtp_launch_nvfp4_lmhead_logits(
                d_h_out, mtp->draft_lm_nvfp4, mtp->d_draft_logits, 1u, st);
            if (d_greedy_out_tok != nullptr) {
                launch_sample_tokens(mtp->d_draft_logits, 1u, vd, mtp->d_greedy_sp, d_greedy_out_tok, st);
            }
        }
    } else {
        M5LinearWeight lm_draft = eng->lm_head;
        lm_draft.rows = vd;
        launch_lm_head_fp32(d_h_out, lm_draft, mtp->d_draft_logits, 1u, st);
        if (d_greedy_out_tok != nullptr) {
            launch_sample_tokens(mtp->d_draft_logits, 1u, vd, mtp->d_greedy_sp, d_greedy_out_tok, st);
        }
    }
}

/* Enqueue ALL kd in [1..7] repeated MTP draft steps inside ONE CUDA Graph.
 * Supports BOTH dense (sparse_mode=0) & sparse DSA (sparse_mode=1), and BOTH greedy & stochastic! */
void enqueue_mtp_draft_graph_body(M5MtpModule* mtp, M5Engine* eng, uint32_t kd, uint32_t v_draft,
                                  bool sparse_mode, bool stochastic,
                                  cudaStream_t st, cudaStream_t moe_st,
                                  cudaEvent_t ev_fork, cudaEvent_t ev_join) {
    const uint32_t vd = std::min(v_draft, eng->lm_head.rows);
    for (uint32_t d = 0u; d < kd; ++d) {
        const int32_t* d_tok_in = mtp->d_draft_seq + d;
        const __nv_bfloat16* d_h_in = (d == 0u)
            ? mtp->d_h_seed
            : (((d & 1u) == 1u) ? mtp->d_h_out : mtp->d_h_alt);
        __nv_bfloat16* d_h_out = ((d & 1u) == 0u) ? mtp->d_h_out : mtp->d_h_alt;

        enqueue_mtp_single_step_logits(
            mtp, eng, d_tok_in, d_h_in, d_h_out, d, v_draft,
            sparse_mode, /*allow_fork=*/true, st, moe_st, ev_fork, ev_join,
            stochastic ? nullptr : (mtp->d_draft_seq + 1u + d));

        if (stochastic) {
            float* q_row = mtp->d_draft_probs + (size_t)d * mtp->vocab_size;
            m5_launch_pdl(mtp_row_max_p1_kernel, dim3(M5MtpModule::STOCH_GRID, 1u), dim3(256u), 0, st,
                mtp->d_draft_logits, vd, vd, mtp->d_blk_max, mtp->d_blk_argmax,
                mtp->d_stoch_cand_cnt, mtp->d_stoch_cand_cnt2,
                mtp->d_stoch_bin_cnt, mtp->d_stoch_bin_sum, mtp->d_stoch_row_ovf);
            m5_launch_pdl(mtp_minp_exp_sum_p2_kernel, dim3(M5MtpModule::STOCH_GRID, 1u), dim3(256u), 0, st,
                mtp->d_draft_logits, mtp->d_blk_max, mtp->d_draft_sps + d,
                vd, mtp->vocab_size, vd, mtp->vocab_size, q_row, mtp->d_blk_sum,
                mtp->d_stoch_cand_v, mtp->d_stoch_cand_i, mtp->d_stoch_cand_cnt,
                mtp->d_stoch_bin_cnt, mtp->d_stoch_bin_sum);
            m5_launch_pdl(mtp_topp_recollect_p2b_kernel<0>, dim3(M5MtpModule::STOCH_GRID, 1u), dim3(256u), 0, st,
                mtp->d_draft_logits, mtp->d_blk_max, mtp->d_blk_sum, mtp->d_draft_sps + d,
                1u, vd, vd, mtp->vocab_size,
                mtp->d_stoch_cand_v, mtp->d_stoch_cand_i,
                mtp->d_stoch_cand_cnt, mtp->d_stoch_cand_cnt2,
                mtp->d_stoch_bin_cnt, mtp->d_stoch_bin_sum, mtp->d_stoch_row_ovf);
            m5_launch_pdl(mtp_topp_filter_p3_kernel<0, true>, dim3(1u), dim3(256u), 0, st,
                mtp->d_blk_max, mtp->d_blk_argmax, mtp->d_draft_sps + d,
                1u, mtp->vocab_size, vd, mtp->vocab_size,
                mtp->d_stoch_cand_v, mtp->d_stoch_cand_i,
                mtp->d_stoch_cand_cnt, mtp->d_stoch_cand_cnt2, mtp->d_stoch_bin_cnt,
                q_row, mtp->d_blk_sum, mtp->d_stoch_row_ovf);
            m5_launch_pdl(mtp_stoch_draft_sample_kernel, dim3(1u), dim3(256u), 0, st,
                q_row, mtp->d_blk_max, mtp->d_blk_argmax, mtp->d_blk_sum,
                mtp->d_draft_sps + d, vd, 0x51A7u + d,
                mtp->d_draft_seq + 1u + d, mtp->d_draft_invZ + d, mtp->d_draft_argmax + d);
        }
    }
}

static inline uint32_t m5_mtp_snap_b1_kd(const M5MtpModule* mtp, uint32_t kd) {
    if (!mtp || kd == 0u) return 0u;
    kd = std::min(kd, std::min(mtp->max_depth, M5_MTP_MAX_DEPTH));
    while (kd > 0u && !m5_mtp_is_b1_graph_kd(mtp, kd)) --kd;
    return kd;
}

bool ensure_mtp_draft_graph(M5Engine* eng, M5MtpModule* mtp, uint32_t kd, bool sparse_mode, bool stochastic) {
    if (!eng || !mtp || !mtp->ready || !eng->opts.use_cuda_graph ||
        kd == 0u || kd > M5_MTP_MAX_DEPTH) {
        return false;
    }
    const int m = sparse_mode ? 1 : 0;
    M5DecodeGraphSlot& slot = stochastic ? mtp->stoch_draft_graphs[m][kd] : mtp->draft_graphs[m][kd];
    if (slot.exec)   return true;
    if (slot.failed) return false;

    if (!mtp->d_h_seed || !mtp->d_mtp_meta || !mtp->h_mtp_meta || !mtp->h_draft_seq ||
        !m5_engine_ensure_graph_resources(eng)) {
        slot.failed = true;
        return false;
    }
    if (stochastic && (!mtp->d_draft_probs || !mtp->d_blk_max || !mtp->d_blk_argmax ||
                       !mtp->d_blk_sum || !mtp->d_draft_invZ || !mtp->d_draft_argmax ||
                       !mtp->h_draft_sps || !mtp->d_stoch_cand_v || !mtp->d_stoch_cand_i ||
                       !mtp->d_stoch_cand_cnt || !mtp->d_stoch_cand_cnt2 ||
                       !mtp->d_stoch_bin_cnt || !mtp->d_stoch_bin_sum || !mtp->d_stoch_row_ovf)) {
        slot.failed = true;
        return false;
    }

    const uint32_t V = mtp->vocab_size;
    const uint32_t V_draft = (V > M5_MTP_TEKKEN_DRAFT_VOCAB) ? M5_MTP_TEKKEN_DRAFT_VOCAB : V;

    cudaStream_t cap_st = eng->decode_graphs.capture_stream;
    if (cudaStreamBeginCapture(cap_st, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        cudaGetLastError();
        slot.failed = true;
        return false;
    }

    enqueue_mtp_draft_graph_body(mtp, eng, kd, V_draft, sparse_mode, stochastic, cap_st,
                                 eng->decode_graphs.moe_stream,
                                 eng->decode_graphs.ev_fork,
                                 eng->decode_graphs.ev_join);

    const cudaError_t ce = cudaStreamEndCapture(cap_st, &slot.graph);
    if (ce != cudaSuccess || !slot.graph) {
        if (slot.graph) { cudaGraphDestroy(slot.graph); slot.graph = nullptr; }
        cudaGetLastError();
        slot.failed = true;
        std::fprintf(stderr, "[m5_mtp] %s %s Draft CUDA Graph capture failed for kd=%u; using eager fallback\n",
                     sparse_mode ? "Sparse" : "Dense", stochastic ? "Stochastic" : "Greedy", kd);
        return false;
    }

    const cudaError_t ie = cudaGraphInstantiate(&slot.exec, slot.graph, 0);
    if (ie != cudaSuccess || !slot.exec) {
        cudaGraphDestroy(slot.graph);
        slot.graph  = nullptr;
        slot.exec   = nullptr;
        cudaGetLastError();
        slot.failed = true;
        std::fprintf(stderr, "[m5_mtp] %s %s Draft CUDA Graph instantiate failed for kd=%u; using eager fallback\n",
                     sparse_mode ? "Sparse" : "Dense", stochastic ? "Stochastic" : "Greedy", kd);
        return false;
    }

    if (eng->stream) {
        (void)cudaGraphUpload(slot.exec, eng->stream);
    }
    if (!eng->decode_graphs.in_warmup) {
        eng->lazy_graph_captures.fetch_add(1ull, std::memory_order_relaxed);
        std::fprintf(stderr, "[m5_mtp] LAZY B1 draft graph capture: kd=%u sparse=%d stoch=%d\n",
                     kd, sparse_mode ? 1 : 0, stochastic ? 1 : 0);
    }
    return true;
}

/* ============================================================================
 * 5b. Track 8C: Batched (B = 2..4) Fork-Join MTP-3 Draft CUDA Graphs &
 *     Transactional Multi-Slot Speculative Verify / Rollback / Refresh
 * ============================================================================ */

void enqueue_mtp_batch_step_logits(
    M5MtpModule* mtp, M5Engine* eng, uint32_t B,
    const int32_t* d_tok_in, const __nv_bfloat16* d_h_in,
    const uint32_t* d_h_slot_ids,
    __nv_bfloat16* d_h_out, uint32_t depth_off, uint32_t v_draft,
    bool sparse_mode, bool allow_fork,
    cudaStream_t st, cudaStream_t moe_st,
    cudaEvent_t ev_fork, cudaEvent_t ev_join,
    int32_t* d_greedy_out_toks = nullptr)
{
    const M5ModelConfig& c = eng->cfg;
    const uint32_t H     = mtp->hidden_size;
    const uint32_t D     = mtp->head_dim;
    const uint32_t q_dim = mtp->num_heads * D;
    const bool sdsa_enabled = (mtp->idx_topk > 0u && c.index_topk > 0u && !eng->opts.disable_sdsa);
    const bool use_indexer  = (sdsa_enabled && mtp->has_indexer && mtp->idx_k_cache != nullptr);
    const bool do_sparse    = (sparse_mode && use_indexer);
    const bool do_fork      = allow_fork && !mtp->disable_shortcut &&
                              (moe_st != nullptr) && (ev_fork != nullptr) && (ev_join != nullptr);
    const float attn_scale  = 1.0f / std::sqrt((float)D);

    /* 1. Fused batched embed + enorm(e) || hnorm(h) -> eh_proj (T = B) */
    const bool fast_u4 =
        ((H & 7u) == 0u) && (H <= 4096u) &&
        ((((uintptr_t)eng->embed_tokens | (uintptr_t)d_h_in |
           (uintptr_t)mtp->enorm_w | (uintptr_t)mtp->hnorm_w | (uintptr_t)mtp->d_eh_2h) & 15u) == 0u);
    if (fast_u4) {
        m5_launch_pdl(mtp_history_embed_enorm_hnorm_concat_u4_kernel, dim3(B), dim3(256u), 0, st,
            eng->embed_tokens, d_tok_in, 0u,
            nullptr, d_h_in, d_h_slot_ids,
            mtp->enorm_w, mtp->hnorm_w, mtp->d_eh_2h,
            B, H, mtp->vocab_size, mtp->rms_eps);
    } else {
        m5_launch_pdl(mtp_history_embed_enorm_hnorm_concat_general_kernel, dim3(B), dim3(256u), 0, st,
            eng->embed_tokens, d_tok_in, 0u,
            nullptr, d_h_in, d_h_slot_ids,
            mtp->enorm_w, mtp->hnorm_w, mtp->d_eh_2h,
            B, H, mtp->vocab_size, mtp->rms_eps);
    }
    mtp_launch_linear_bf16(mtp->d_eh_2h, mtp->eh_proj, mtp->d_h, B, false, st);

    /* 2. Shortcut MoE pre-attention norm (+ fused input_ln dual RMSNorm!) + Fork Routed MoE onto moe_st (T = B) */
    bool input_ln_done = false;
    if (!mtp->disable_shortcut) {
        const bool dual_ln_ok =
            ((H & 7u) == 0u) && (H <= 4096u) &&
            ((((uintptr_t)mtp->d_h | (uintptr_t)mtp->shortcut_input_ln_w | (uintptr_t)mtp->input_ln_w |
               (uintptr_t)mtp->d_routed_in | (uintptr_t)mtp->d_x_norm) & 15u) == 0u);
        if (dual_ln_ok) {
            m5_launch_pdl(mtp_dual_rmsnorm_u4_kernel, dim3(B), dim3(256u), 0, st,
                mtp->d_h, mtp->shortcut_input_ln_w, mtp->input_ln_w,
                mtp->d_routed_in, mtp->d_x_norm, B, H, mtp->rms_eps);
            input_ln_done = true;
        } else {
            launch_rmsnorm_bf16(mtp->d_h, mtp->shortcut_input_ln_w, mtp->d_routed_in, B, H, mtp->rms_eps, st);
        }
        if (do_fork) {
            cudaEventRecord(ev_fork, st);
            cudaStreamWaitEvent(moe_st, ev_fork, 0);
            launch_m5_moe_router(mtp->d_routed_in, mtp->gate_w_bf16, mtp->gate_w_fp32, mtp->e_score_bias,
                                 mtp->d_topk_ids, mtp->d_topk_w, B, H,
                                 c.n_routed_experts, c.num_experts_per_tok,
                                 c.routed_scaling_factor, c.router_bias_space, moe_st);
            mtp_launch_linear_bf16(mtp->d_routed_in, mtp->fc1_latent_proj, mtp->d_lat_in, B, false, moe_st);
            launch_m5_routed_experts(mtp->d_lat_in, mtp->experts, mtp->d_topk_ids, mtp->d_topk_w,
                                     mtp->d_lat_out, mtp->d_moe_mid, mtp->d_moe_acc,
                                     B, c.num_experts_per_tok, mtp->act_clamp, moe_st);
            if (c.moe_use_norm_before_up && mtp->fc2_norm_w) {
                launch_rmsnorm_bf16(mtp->d_lat_out, mtp->fc2_norm_w, mtp->d_lat_out,
                                    B, c.moe_latent_size, mtp->rms_eps, moe_st);
            }
            mtp_launch_linear_bf16(mtp->d_lat_out, mtp->fc2_latent_proj, mtp->d_moe_out, B, false, moe_st);
        }
    }

    /* 3. Batched NoPE MQA Attention (+ Group-32 FP8/BF16 KV & DSA Lightning Indexer) */
    if (!input_ln_done) {
        launch_rmsnorm_bf16(mtp->d_h, mtp->input_ln_w, mtp->d_x_norm, B, H, mtp->rms_eps, st);
    }
    /* Wave 22B: In sparse mode, run ALL lightweight DSA indexer projections (idx_w, idx_k + norm,
     * idx_q_norm + idx_q) BEFORE qkv_proj while moe_st runs router + fc1_latent (before k_m5_expert_up
     * saturates all 48 SMs!), shaving ~60-80 us off the sparse attention critical path! */
    if (do_sparse) {
        if (mtp->idx_multi_head) {
            mtp_launch_idx_w_proj_bf16(mtp->d_x_norm, mtp->idx_w_proj, mtp->d_idx_w, B, st);
        }
        mtp_launch_idx_k_proj_bf16(mtp->d_x_norm, mtp->idx_k_proj, mtp->d_idx_k, B, st);
        if (mtp->idx_multi_head && mtp->idx_k_norm_w) {
            launch_layernorm_bf16(mtp->d_idx_k, mtp->idx_k_norm_w, mtp->idx_k_norm_b,
                                  mtp->d_idx_k, B, mtp->idx_head_dim, mtp->idx_norm_eps, st);
        }
        const __nv_bfloat16* q_in_idx = mtp->d_x_norm;
        if (mtp->idx_multi_head && mtp->idx_q_norm_w) {
            launch_layernorm_bf16(mtp->d_x_norm, mtp->idx_q_norm_w, mtp->idx_q_norm_b,
                                  mtp->d_idx_q_in, B, H, mtp->idx_norm_eps, st);
            q_in_idx = mtp->d_idx_q_in;
        }
        mtp_launch_linear_bf16(q_in_idx, mtp->idx_q_proj, mtp->d_idx_q, B, false, st);
    }

    const __nv_bfloat16* q_ptr    = mtp->d_q;
    const __nv_bfloat16* k_ptr    = mtp->d_k;
    const __nv_bfloat16* v_ptr    = mtp->d_v;
    uint32_t             q_stride = q_dim;
    uint32_t             k_stride = D;
    uint32_t             v_stride = D;
    if (mtp->fused_qkv) {
        mtp_launch_linear_bf16(mtp->d_x_norm, mtp->qkv_proj, mtp->d_qkv_buf, B, false, st);
        const uint32_t qkv_stride = q_dim + 2u * D;
        if (((q_dim & 7u) == 0u) && ((D & 7u) == 0u) && ((((uintptr_t)mtp->d_qkv_buf) & 15u) == 0u)) {
            /* Wave 15D: Zero-copy 16B-aligned strided slices directly inside d_qkv_buf (0 split kernel launch!) */
            q_ptr    = mtp->d_qkv_buf;
            k_ptr    = mtp->d_qkv_buf + q_dim;
            v_ptr    = mtp->d_qkv_buf + q_dim + D;
            q_stride = qkv_stride;
            k_stride = qkv_stride;
            v_stride = qkv_stride;
        } else {
            const bool u4_ok = ((q_dim & 7u) == 0u) && ((D & 7u) == 0u) &&
                ((((uintptr_t)mtp->d_qkv_buf | (uintptr_t)mtp->d_q |
                   (uintptr_t)mtp->d_k | (uintptr_t)mtp->d_v) & 15u) == 0u);
            const uint32_t items = u4_ok ? (qkv_stride >> 3) : qkv_stride;
            m5_launch_pdl(split_qkv_batch_kernel, dim3((items + 255u) / 256u, B), dim3(256u), 0, st,
                mtp->d_qkv_buf, mtp->d_q, mtp->d_k, mtp->d_v, B, q_dim, D);
        }
    } else {
        mtp_launch_linear_bf16(mtp->d_x_norm, mtp->q_proj, mtp->d_q, B, false, st);
        mtp_launch_linear_bf16(mtp->d_x_norm, mtp->k_proj, mtp->d_k, B, false, st);
        mtp_launch_linear_bf16(mtp->d_x_norm, mtp->v_proj, mtp->d_v, B, false, st);
    }

    if (use_indexer && !do_sparse) {
        mtp_launch_idx_k_proj_bf16(mtp->d_x_norm, mtp->idx_k_proj, mtp->d_idx_k, B, st);
        if (mtp->idx_multi_head && mtp->idx_k_norm_w) {
            launch_layernorm_bf16(mtp->d_idx_k, mtp->idx_k_norm_w, mtp->idx_k_norm_b,
                                  mtp->d_idx_k, B, mtp->idx_head_dim, mtp->idx_norm_eps, st);
        }
    }

    /* 3a. Batched KV + optional DSA Indexer K write at (lane[b], base_rel_pos[b] + depth_off) */
    m5_launch_pdl(mtp_kv_write_devpos_batch_kernel, dim3(B), dim3(256u), 0, st,
        k_ptr, k_stride, v_ptr, v_stride, use_indexer ? mtp->d_idx_k : nullptr,
        mtp->k_cache, mtp->v_cache,
        mtp->kv_fp8 ? mtp->k_scale_cache : nullptr,
        mtp->kv_fp8 ? mtp->v_scale_cache : nullptr,
        use_indexer ? mtp->idx_k_cache : nullptr,
        (use_indexer && mtp->idx_fp8) ? mtp->idx_k_scale : nullptr,
        mtp->d_batch_meta, B, depth_off, mtp->max_ctx, D, mtp->idx_head_dim,
        mtp->kv_fp8, mtp->idx_fp8);

    /* 3b. Optional Batched Sparse DSA Lightning Indexer Scoring + Exact 3-Pass Radix Top-K */
    if (do_sparse) {

        const uint32_t nh = (mtp->idx_n_heads > 0u) ? mtp->idx_n_heads : 1u;
        const bool fast_fp8_d128 =
            mtp->idx_fp8 && (mtp->idx_k_scale != nullptr) &&
            (mtp->idx_head_dim == 128u) && (nh <= 8u) &&
            ((((uintptr_t)mtp->d_idx_q | (uintptr_t)mtp->idx_k_cache) & 15u) == 0u);
        if (fast_fp8_d128) {
            const uint32_t max_chunks = (mtp->max_ctx + 15u) >> 4;
            const uint32_t score_gx   = std::max(1u, std::min(max_chunks, std::max(48u, (256u + B - 1u) / B)));
            m5_launch_pdl(mtp_dsa_score_fp8_d128_batch_kernel, dim3(score_gx, B), dim3(128u), 0, st,
                mtp->d_idx_q, mtp->idx_k_cache, mtp->idx_k_scale,
                mtp->idx_multi_head ? mtp->d_idx_w : nullptr,
                mtp->d_batch_meta, B, depth_off, mtp->max_ctx,
                nh, mtp->idx_topk, mtp->d_idx_scores, mtp->d_idx_valid);
        } else {
            const uint32_t max_tiles = (mtp->max_ctx + 3u) >> 2;
            const uint32_t score_gx  = std::max(1u, std::min(max_tiles, 256u));
            if (mtp->idx_fp8 && mtp->idx_k_scale != nullptr) {
                m5_launch_pdl(mtp_dsa_score_general_batch_kernel<true>, dim3(score_gx, B), dim3(128u), 0, st,
                    mtp->d_idx_q, mtp->idx_k_cache, mtp->idx_k_scale,
                    mtp->idx_multi_head ? mtp->d_idx_w : nullptr,
                    mtp->d_batch_meta, B, depth_off, mtp->max_ctx,
                    nh, mtp->idx_head_dim, mtp->idx_topk, mtp->d_idx_scores, mtp->d_idx_valid);
            } else {
                m5_launch_pdl(mtp_dsa_score_general_batch_kernel<false>, dim3(score_gx, B), dim3(128u), 0, st,
                    mtp->d_idx_q, mtp->idx_k_cache, nullptr,
                    mtp->idx_multi_head ? mtp->d_idx_w : nullptr,
                    mtp->d_batch_meta, B, depth_off, mtp->max_ctx,
                    nh, mtp->idx_head_dim, mtp->idx_topk, mtp->d_idx_scores, mtp->d_idx_valid);
            }
        }

        const uint32_t max_ctas_by_ctx = std::max(1u, (mtp->max_ctx + 1023u) >> 10);
        const uint32_t topk_gx         = std::min(max_ctas_by_ctx, (48u + B - 1u) / B);
        const dim3     topk_grid(topk_gx, B);
        m5_launch_pdl(mtp_dsa_topk_find_bin_batch_kernel<0>, dim3(B), dim3(256u), 0, st,
            mtp->d_batch_meta, B, depth_off, mtp->max_ctx, mtp->idx_topk, mtp->d_idx_valid);
        m5_launch_pdl(mtp_dsa_topk_pass_emit_batch_kernel<1>, topk_grid, dim3(256u), 0, st,
            mtp->d_idx_scores, mtp->d_batch_meta, B, depth_off, mtp->max_ctx, mtp->idx_topk, mtp->d_idx_topk);
        m5_launch_pdl(mtp_dsa_topk_find_bin_batch_kernel<1>, dim3(B), dim3(256u), 0, st,
            mtp->d_batch_meta, B, depth_off, mtp->max_ctx, mtp->idx_topk, mtp->d_idx_valid);
        m5_launch_pdl(mtp_dsa_topk_pass_emit_batch_kernel<2>, topk_grid, dim3(256u), 0, st,
            mtp->d_idx_scores, mtp->d_batch_meta, B, depth_off, mtp->max_ctx, mtp->idx_topk, mtp->d_idx_topk);
        m5_launch_pdl(mtp_dsa_topk_find_bin_batch_kernel<2>, dim3(B), dim3(256u), 0, st,
            mtp->d_batch_meta, B, depth_off, mtp->max_ctx, mtp->idx_topk, mtp->d_idx_valid);
        m5_launch_pdl(mtp_dsa_topk_emit_final_batch_kernel, topk_grid, dim3(256u), 0, st,
            mtp->d_idx_scores, mtp->d_batch_meta, B, depth_off, mtp->max_ctx, mtp->idx_topk,
            mtp->d_idx_topk, mtp->d_idx_valid);
    }

    /* 3c. Batched 16-Head MQA Split-K Attention (D=256 fast path) or General Fallback */
    const bool fast_splitk_d256 =
        (D == 256u) && (mtp->num_heads <= MTP_ATTN_MAX_HEADS) && ((q_stride & 7u) == 0u) &&
        ((((uintptr_t)q_ptr | (uintptr_t)mtp->d_attn_tmp |
           (uintptr_t)mtp->k_cache | (uintptr_t)mtp->v_cache) & 15u) == 0u);
    if (fast_splitk_d256) {
        const uint32_t num_hgroups = (mtp->num_heads + 15u) >> 4;
        const uint32_t base_ctas   = B * num_hgroups;
        const uint32_t raw_splits  = (base_ctas < MTP_ATTN_MAX_SLOTS) ? (MTP_ATTN_MAX_SLOTS / base_ctas) : 1u;
        const uint32_t num_splits  = std::min<uint32_t>(raw_splits, 32u);
        const dim3 grid(num_splits, B, num_hgroups);
        if (mtp->kv_fp8) {
            m5_launch_pdl(mtp_mqa_decode_splitk_d256_batch_kernel<true>, grid, dim3(512u), 0, st,
                q_ptr, q_stride, mtp->k_cache, mtp->v_cache, mtp->k_scale_cache, mtp->v_scale_cache,
                mtp->d_batch_meta,
                do_sparse ? mtp->d_idx_topk  : nullptr,
                do_sparse ? mtp->d_idx_valid : nullptr,
                mtp->d_attn_tmp, B, depth_off, mtp->max_ctx,
                mtp->num_heads, mtp->idx_topk, num_splits, num_hgroups, attn_scale);
        } else {
            m5_launch_pdl(mtp_mqa_decode_splitk_d256_batch_kernel<false>, grid, dim3(512u), 0, st,
                q_ptr, q_stride, mtp->k_cache, mtp->v_cache, nullptr, nullptr,
                mtp->d_batch_meta,
                do_sparse ? mtp->d_idx_topk  : nullptr,
                do_sparse ? mtp->d_idx_valid : nullptr,
                mtp->d_attn_tmp, B, depth_off, mtp->max_ctx,
                mtp->num_heads, mtp->idx_topk, num_splits, num_hgroups, attn_scale);
        }
        if (num_splits > 1u) {
            m5_launch_pdl(mtp_mqa_decode_reduce_d256_batch_kernel, dim3(mtp->num_heads, B), dim3(256u), 0, st,
                mtp->d_batch_meta,
                do_sparse ? mtp->d_idx_topk  : nullptr,
                do_sparse ? mtp->d_idx_valid : nullptr,
                mtp->d_attn_tmp, B, depth_off, mtp->max_ctx,
                mtp->num_heads, mtp->idx_topk, num_splits, num_hgroups);
        }
    } else {
        m5_launch_pdl(mtp_attn_general_devpos_batch_kernel, dim3(mtp->num_heads, B), dim3(128u), 0, st,
            q_ptr, q_stride, mtp->k_cache, mtp->v_cache,
            mtp->kv_fp8 ? mtp->k_scale_cache : nullptr,
            mtp->kv_fp8 ? mtp->v_scale_cache : nullptr,
            mtp->d_batch_meta,
            do_sparse ? mtp->d_idx_topk  : nullptr,
            do_sparse ? mtp->d_idx_valid : nullptr,
            mtp->d_attn_tmp, B, depth_off, mtp->max_ctx,
            mtp->num_heads, D, mtp->idx_topk, attn_scale, mtp->kv_fp8);
    }

    mtp_launch_linear_bf16(mtp->d_attn_tmp, mtp->o_proj, mtp->d_attn_out, B, false, st);

    /* 4. Fused in-place residual add + Pre-MoE norm, then Join Routed MoE + Shared Experts (T = B) */
    const bool fused_pre_moe_ok =
        ((H & 7u) == 0u) && (H <= 4096u) &&
        ((((uintptr_t)mtp->d_h | (uintptr_t)mtp->d_attn_out |
           (uintptr_t)mtp->pre_moe_ln_w | (uintptr_t)mtp->d_shared_in) & 15u) == 0u);
    if (fused_pre_moe_ok) {
        m5_launch_pdl(mtp_add_rmsnorm_inplace_u4_batch_kernel, dim3(B), dim3(256u), 0, st,
            mtp->d_h, mtp->d_attn_out, mtp->pre_moe_ln_w, mtp->d_shared_in, B, H, mtp->rms_eps);
    } else {
        launch_add_bf16(mtp->d_h, mtp->d_attn_out, B * H, st);
        launch_rmsnorm_bf16(mtp->d_h, mtp->pre_moe_ln_w, mtp->d_shared_in, B, H, mtp->rms_eps, st);
    }

    if (do_fork) {
        cudaEventRecord(ev_join, moe_st);
        cudaStreamWaitEvent(st, ev_join, 0);
    } else {
        const __nv_bfloat16* routed_in = mtp->disable_shortcut ? mtp->d_shared_in : mtp->d_routed_in;
        launch_m5_moe_router(routed_in, mtp->gate_w_bf16, mtp->gate_w_fp32, mtp->e_score_bias,
                             mtp->d_topk_ids, mtp->d_topk_w, B, H,
                             c.n_routed_experts, c.num_experts_per_tok,
                             c.routed_scaling_factor, c.router_bias_space, st);
        mtp_launch_linear_bf16(routed_in, mtp->fc1_latent_proj, mtp->d_lat_in, B, false, st);
        launch_m5_routed_experts(mtp->d_lat_in, mtp->experts, mtp->d_topk_ids, mtp->d_topk_w,
                                 mtp->d_lat_out, mtp->d_moe_mid, mtp->d_moe_acc,
                                 B, c.num_experts_per_tok, mtp->act_clamp, st);
        if (c.moe_use_norm_before_up && mtp->fc2_norm_w) {
            launch_rmsnorm_bf16(mtp->d_lat_out, mtp->fc2_norm_w, mtp->d_lat_out,
                                B, c.moe_latent_size, mtp->rms_eps, st);
        }
        mtp_launch_linear_bf16(mtp->d_lat_out, mtp->fc2_latent_proj, mtp->d_moe_out, B, false, st);
    }

    mtp_launch_linear_bf16_relu2(mtp->d_shared_in, mtp->shared_up_proj, mtp->d_moe_mid, B, mtp->act_clamp, st);
    mtp_launch_linear_bf16(mtp->d_moe_mid, mtp->shared_down_proj, mtp->d_moe_out, B, /*accumulate=*/true, st);

    const bool fused_final_ok =
        !(c.moe_shortcut_post_norm && mtp->shortcut_post_norm_w) &&
        ((H & 7u) == 0u) && (H <= 4096u) &&
        ((((uintptr_t)mtp->d_h | (uintptr_t)mtp->d_moe_out |
           (uintptr_t)mtp->final_ln_w | (uintptr_t)d_h_out) & 15u) == 0u);
    if (fused_final_ok) {
        m5_launch_pdl(mtp_add_rmsnorm_u4_batch_kernel, dim3(B), dim3(256u), 0, st,
            mtp->d_h, mtp->d_moe_out, mtp->final_ln_w, d_h_out, B, H, mtp->rms_eps);
    } else {
        if (c.moe_shortcut_post_norm && mtp->shortcut_post_norm_w) {
            launch_rmsnorm_bf16(mtp->d_moe_out, mtp->shortcut_post_norm_w, mtp->d_moe_out, B, H, mtp->rms_eps, st);
        }
        launch_add_bf16(mtp->d_h, mtp->d_moe_out, B * H, st);
        launch_rmsnorm_bf16(mtp->d_h, mtp->final_ln_w, d_h_out, B, H, mtp->rms_eps, st);
    }

    /* 5. Shared LM head:
     *    Wave 17A: For batched greedy drafting when eng->q2_lm_head is ready, reuse resident Q2
     *    table ONCE across all B slots via SM121 HMMA.16816 + fused online argmax (split 196K on
     *    d==0 / 65K on d>=1, zero extra VRAM). Stochastic or --no-lm-head-q2 uses exact 64K shortlist. */
    const uint32_t vd = std::min(v_draft, eng->lm_head.rows);
    M5Q2LmHeadView q2_view{};
    const bool use_q2_draft = (d_greedy_out_toks != nullptr) &&
                              mtp_q2_draft_enabled() &&
                              m5_engine_get_q2_lm_head_view(eng, &q2_view) &&
                              (q2_view.H == H) &&
                              (mtp->d_nvfp4_part_val != nullptr) &&
                              (mtp->d_nvfp4_part_idx != nullptr);
    if (use_q2_draft) {
        const uint32_t v_q2_cap = (depth_off == 0u) ? mtp_q2_draft_d0_vocab() : mtp_q2_draft_d1_vocab();
        const uint32_t v_q2     = std::min(q2_view.V, v_q2_cap);
        const int rmode = mtp_q2_draft_rescore_mode();
        const M5LinearWeight* rescore_w =
            (rmode >= 2 || (rmode == 1 && depth_off == 0u)) ? &eng->lm_head : nullptr;
        m5_mtp_launch_q2_draft_argmax(
            d_h_out, q2_view.codes, q2_view.meta, v_q2, q2_view.H,
            mtp->d_nvfp4_part_val, mtp->d_nvfp4_part_idx, M5MtpModule::NVFP4_ARGMAX_MAX_PARTS,
            d_greedy_out_toks, B, rescore_w, st);
    } else if (mtp->has_nvfp4_draft_lm && vd == mtp->draft_lm_nvfp4.rows) {
        if (d_greedy_out_toks != nullptr && mtp->d_nvfp4_part_val && mtp->d_nvfp4_part_idx) {
            m5_mtp_launch_nvfp4_lmhead_argmax(
                d_h_out, mtp->draft_lm_nvfp4,
                mtp->d_nvfp4_part_val, mtp->d_nvfp4_part_idx, M5MtpModule::NVFP4_ARGMAX_MAX_PARTS,
                d_greedy_out_toks, B, st);
        } else {
            m5_mtp_launch_nvfp4_lmhead_logits(
                d_h_out, mtp->draft_lm_nvfp4, mtp->d_draft_logits, B, st);
            if (d_greedy_out_toks != nullptr) {
                launch_sample_tokens(mtp->d_draft_logits, B, vd, mtp->d_greedy_sp, d_greedy_out_toks, st);
            }
        }
    } else {
        M5LinearWeight lm_draft = eng->lm_head;
        lm_draft.rows = vd;
        launch_lm_head_fp32(d_h_out, lm_draft, mtp->d_draft_logits, B, st);
        if (d_greedy_out_toks != nullptr) {
            launch_sample_tokens(mtp->d_draft_logits, B, vd, mtp->d_greedy_sp, d_greedy_out_toks, st);
        }
    }
}

void enqueue_mtp_batch_draft_graph_body(M5MtpModule* mtp, M5Engine* eng,
                                        uint32_t B, uint32_t kd, uint32_t v_draft,
                                        bool sparse_mode, bool stochastic,
                                        cudaStream_t st, cudaStream_t moe_st,
                                        cudaEvent_t ev_fork, cudaEvent_t ev_join) {
    const uint32_t vd = std::min(v_draft, eng->lm_head.rows);
    for (uint32_t d = 0u; d < kd; ++d) {
        const int32_t* d_tok_in = mtp->d_batch_draft_toks + d * B;
        const __nv_bfloat16* d_h_in = (d == 0u)
            ? mtp->slot_hidden
            : (((d & 1u) == 1u) ? mtp->d_h_out : mtp->d_h_alt);
        const uint32_t* d_h_slots = (d == 0u) ? mtp->d_batch_slot_ids : nullptr;
        __nv_bfloat16* d_h_out = ((d & 1u) == 0u) ? mtp->d_h_out : mtp->d_h_alt;

        enqueue_mtp_batch_step_logits(
            mtp, eng, B, d_tok_in, d_h_in, d_h_slots, d_h_out, d, v_draft,
            sparse_mode, /*allow_fork=*/true, st, moe_st, ev_fork, ev_join,
            stochastic ? nullptr : (mtp->d_batch_draft_toks + (d + 1u) * B));

        if (stochastic) {
            const M5SamplingParams* d_sp_d = mtp->d_batch_draft_sps + d * B;
            m5_launch_pdl(mtp_row_max_p1_kernel, dim3(M5MtpModule::STOCH_GRID, B), dim3(256u), 0, st,
                mtp->d_draft_logits, vd, vd, mtp->d_blk_max, mtp->d_blk_argmax,
                mtp->d_stoch_cand_cnt, mtp->d_stoch_cand_cnt2,
                mtp->d_stoch_bin_cnt, mtp->d_stoch_bin_sum, mtp->d_stoch_row_ovf);
            m5_launch_pdl(mtp_minp_exp_sum_p2_batch_draft_kernel, dim3(M5MtpModule::STOCH_GRID, B), dim3(256u), 0, st,
                mtp->d_draft_logits, mtp->d_blk_max, d_sp_d,
                B, d, vd, mtp->vocab_size, mtp->d_draft_probs, mtp->d_blk_sum,
                mtp->d_stoch_cand_v, mtp->d_stoch_cand_i, mtp->d_stoch_cand_cnt,
                mtp->d_stoch_bin_cnt, mtp->d_stoch_bin_sum);
            m5_launch_pdl(mtp_topp_recollect_p2b_kernel<1>, dim3(M5MtpModule::STOCH_GRID, B), dim3(256u), 0, st,
                mtp->d_draft_logits, mtp->d_blk_max, mtp->d_blk_sum, d_sp_d,
                B, vd, vd, mtp->vocab_size,
                mtp->d_stoch_cand_v, mtp->d_stoch_cand_i,
                mtp->d_stoch_cand_cnt, mtp->d_stoch_cand_cnt2,
                mtp->d_stoch_bin_cnt, mtp->d_stoch_bin_sum, mtp->d_stoch_row_ovf);
            m5_launch_pdl(mtp_topp_filter_p3_kernel<1, true>, dim3(B), dim3(256u), 0, st,
                mtp->d_blk_max, mtp->d_blk_argmax, d_sp_d,
                B, d, vd, mtp->vocab_size,
                mtp->d_stoch_cand_v, mtp->d_stoch_cand_i,
                mtp->d_stoch_cand_cnt, mtp->d_stoch_cand_cnt2, mtp->d_stoch_bin_cnt,
                mtp->d_draft_probs, mtp->d_blk_sum, mtp->d_stoch_row_ovf);
            m5_launch_pdl(mtp_stoch_draft_sample_batch_kernel, dim3(B), dim3(256u), 0, st,
                mtp->d_draft_probs, mtp->d_blk_max, mtp->d_blk_argmax, mtp->d_blk_sum,
                d_sp_d, B, d, vd, mtp->vocab_size, 0x51A7u + d,
                mtp->d_batch_draft_toks + (d + 1u) * B,
                mtp->d_draft_invZ, mtp->d_draft_argmax);
        }
    }
    m5_launch_pdl(mtp_transpose_draft_to_verify_kernel, dim3(1u), dim3(32u), 0, st,
        mtp->d_batch_draft_toks, mtp->d_batch_verify_seq, B, 1u + kd);
}

bool ensure_mtp_batch_draft_graph(M5Engine* eng, M5MtpModule* mtp,
                                  uint32_t B, uint32_t kd, bool sparse_mode, bool stochastic) {
    if (!eng || !mtp || !mtp->ready || !eng->opts.use_cuda_graph ||
        B < 2u || B > mtp->max_batch_spec || kd == 0u || kd > 3u) {
        return false;
    }
    const int m = sparse_mode ? 1 : 0;
    M5DecodeGraphSlot& slot = stochastic
        ? mtp->batch_stoch_draft_graphs[m][B][kd]
        : mtp->batch_draft_graphs[m][B][kd];
    if (slot.exec)   return true;
    if (slot.failed) return false;

    if (!mtp->d_batch_meta || !mtp->h_batch_meta || !mtp->d_batch_slot_ids || !mtp->h_batch_slot_ids ||
        !mtp->d_batch_draft_toks || !mtp->d_batch_verify_seq || !mtp->h_batch_verify_seq ||
        !m5_engine_ensure_graph_resources(eng)) {
        slot.failed = true;
        return false;
    }
    if (stochastic && (!mtp->d_draft_probs || !mtp->d_blk_max || !mtp->d_blk_argmax ||
                       !mtp->d_blk_sum || !mtp->d_draft_invZ || !mtp->d_draft_argmax ||
                       !mtp->d_batch_draft_sps || !mtp->h_batch_draft_sps ||
                       !mtp->d_stoch_cand_v || !mtp->d_stoch_cand_i ||
                       !mtp->d_stoch_cand_cnt || !mtp->d_stoch_cand_cnt2 ||
                       !mtp->d_stoch_bin_cnt || !mtp->d_stoch_bin_sum || !mtp->d_stoch_row_ovf)) {
        slot.failed = true;
        return false;
    }

    const uint32_t V       = mtp->vocab_size;
    const uint32_t V_draft = (V > M5_MTP_TEKKEN_DRAFT_VOCAB) ? M5_MTP_TEKKEN_DRAFT_VOCAB : V;

    cudaStream_t cap_st = eng->decode_graphs.capture_stream;
    if (cudaStreamBeginCapture(cap_st, cudaStreamCaptureModeThreadLocal) != cudaSuccess) {
        cudaGetLastError();
        slot.failed = true;
        return false;
    }

    enqueue_mtp_batch_draft_graph_body(mtp, eng, B, kd, V_draft, sparse_mode, stochastic, cap_st,
                                       eng->decode_graphs.moe_stream,
                                       eng->decode_graphs.ev_fork,
                                       eng->decode_graphs.ev_join);

    const cudaError_t ce = cudaStreamEndCapture(cap_st, &slot.graph);
    if (ce != cudaSuccess || !slot.graph) {
        if (slot.graph) { cudaGraphDestroy(slot.graph); slot.graph = nullptr; }
        cudaGetLastError();
        slot.failed = true;
        std::fprintf(stderr, "[m5_mtp] Batched B=%u %s %s Draft CUDA Graph capture failed for kd=%u; using eager fallback\n",
                     B, sparse_mode ? "Sparse" : "Dense", stochastic ? "Stochastic" : "Greedy", kd);
        return false;
    }

    const cudaError_t ie = cudaGraphInstantiate(&slot.exec, slot.graph, 0);
    if (ie != cudaSuccess || !slot.exec) {
        cudaGraphDestroy(slot.graph);
        slot.graph  = nullptr;
        slot.exec   = nullptr;
        cudaGetLastError();
        slot.failed = true;
        std::fprintf(stderr, "[m5_mtp] Batched B=%u %s %s Draft CUDA Graph instantiate failed for kd=%u; using eager fallback\n",
                     B, sparse_mode ? "Sparse" : "Dense", stochastic ? "Stochastic" : "Greedy", kd);
        return false;
    }

    if (eng->stream) {
        (void)cudaGraphUpload(slot.exec, eng->stream);
    }
    if (!eng->decode_graphs.in_warmup) {
        eng->lazy_graph_captures.fetch_add(1ull, std::memory_order_relaxed);
        std::fprintf(stderr, "[m5_mtp] LAZY batch draft graph capture: B=%u kd=%u sparse=%d stoch=%d\n",
                     B, kd, sparse_mode ? 1 : 0, stochastic ? 1 : 0);
    }
    return true;
}

/* Transactional Batched (B = 2..8) MTP-1..3 Speculative Step:
 *   1. Batched Fork-Join MTP draft (reading MTP weights ONCE across all B slots)
 *   2. Batched Fork-Join Trunk verify (reading all 53 GiB trunk weights ONCE across T = B * K <= 32 tokens!)
 *   3. Exact per-slot greedy OR lossless Leviathan stochastic/mixed acceptance (with max_emit clamping)
 *   4. Single-launch 256-bit streaming batched in-GPU GDP checkpoint rollback for any slot with n_acc[b] < kd
 *   5. Single-pass batched true-trunk mtp_history KV & DSA indexer refresh
 *   6. Single-launch batched scatter of accepted slot_hidden & last_logits */
bool run_batch_spec_transactional(M5Engine* eng, M5MtpModule* mtp,
                                  uint32_t B, const uint32_t* slot_ids,
                                  const int32_t* input_tokens, const uint32_t* max_emit_per_slot,
                                  uint32_t req_kd, int32_t* out_tokens_stride8, uint32_t* out_counts,
                                  uint64_t* out_drafted, uint64_t* out_accepted, uint32_t* out_used_kd,
                                  const M5SamplingParams* sampling_params,
                                  const uint8_t* ignore_eos_mask) {
    auto fallback_ar = [&]() -> bool {
        std::vector<int32_t> ar_toks(B, 0);
        if (!m5_engine_decode_slots(eng, B, slot_ids, input_tokens, sampling_params, ar_toks.data())) {
            return false;
        }
        for (uint32_t b = 0u; b < B; ++b) {
            out_tokens_stride8[(size_t)b * 8u] = ar_toks[b];
            out_counts[b] = 1u;
        }
        if (out_drafted)  *out_drafted  = 0ull;
        if (out_accepted) *out_accepted = 0ull;
        if (out_used_kd)  *out_used_kd  = 1u;
        return true;
    };

    if (B < 2u || B > mtp->max_batch_spec ||
        !mtp->d_batch_pre_pack || !mtp->h_batch_pre_pack ||
        !mtp->d_batch_meta || !mtp->h_batch_meta ||
        !mtp->d_batch_slot_ids || !mtp->h_batch_slot_ids ||
        !mtp->d_batch_draft_toks || !mtp->h_batch_draft_toks ||
        !mtp->d_batch_verify_seq || !mtp->h_batch_verify_seq ||
        !mtp->d_batch_verify_toks || !mtp->h_batch_verify_toks ||
        !mtp->d_batch_draft_sps || !mtp->h_batch_draft_sps ||
        !mtp->d_commit_pack || !mtp->h_commit_pack ||
        !mtp->d_rb_meta || !mtp->h_rb_meta ||
        !mtp->d_ref_toks || !mtp->h_ref_toks ||
        !mtp->d_ref_h_idx || !mtp->h_ref_h_idx ||
        !mtp->d_ref_lanes || !mtp->h_ref_lanes ||
        !mtp->d_ref_rel_pos || !mtp->h_ref_rel_pos ||
        !mtp->d_acc_row_idx || !mtp->h_acc_row_idx) {
        return fallback_ar();
    }

    const auto t_round_start = std::chrono::steady_clock::now();

    /* Validate distinct, synchronized slots with valid pre_pos > 0 */
    uint32_t pre_pos[M5MtpModule::MAX_BATCH_SPEC]{};
    const uint32_t b_max_kd = m5_mtp_max_kd_for_batch(mtp, B);
    if (b_max_kd == 0u) return fallback_ar();

    const bool sdsa_enabled = (mtp->idx_topk > 0u && eng->cfg.index_topk > 0u && !eng->opts.disable_sdsa);
    const bool use_indexer  = (sdsa_enabled && mtp->has_indexer && mtp->idx_k_cache != nullptr);

    uint32_t max_base_rel_est = 0u;
    for (uint32_t b = 0u; b < B; ++b) {
        const uint32_t s = slot_ids[b];
        if (s >= eng->opts.max_batch) return false;
        for (uint32_t j = 0u; j < b; ++j) {
            if (slot_ids[j] == s) return fallback_ar();
        }
        pre_pos[b] = eng->sess_pos[s];
        if (pre_pos[b] == 0u || mtp->slot_pos[s] != pre_pos[b] || pre_pos[b] >= eng->opts.max_ctx) {
            return fallback_ar();
        }
        const uint32_t mtp_bp = pre_pos[b] - 1u;
        const uint32_t ks = mtp->slot_kv_start[s];
        if (ks != UINT32_MAX && ks <= mtp_bp && mtp->slot_kv_end[s] == mtp_bp && mtp->slot_to_lane[s] >= 0) {
            const uint32_t rel = mtp_bp - ks;
            if (rel > max_base_rel_est) max_base_rel_est = rel;
        }
    }
    const uint32_t sp_bucket = (use_indexer && (max_base_rel_est + 1u > mtp->idx_topk)) ? 1u : 0u;

    /* Wave 22B: M5-Native Hardware-Cliff-Aware Batched Adaptive kd Controller.
     * In server mode (max_emit_per_slot == nullptr) or req_kd == 0 when adaptive is ON,
     * maximizes exact expected batch tok/ms using per-slot conditional survival EMAs
     * (s1, c2, c3) and online GB10 per-(sparse, B, kd) wall-clock latency EMAs.
     * Explicit test callers (max_emit_per_slot != nullptr && req_kd > 0) or --no-mtp-adaptive
     * honor req_kd verbatim. */
    uint32_t kd = (req_kd > 0u) ? std::min(req_kd, b_max_kd) : b_max_kd;
    const bool use_m5_batch_adaptive =
        mtp->adaptive && (b_max_kd > 1u) && mtp_batch_adaptive_enabled() &&
        (req_kd == 0u || max_emit_per_slot == nullptr);
    if (use_m5_batch_adaptive) {
        float s1_arr[M5MtpModule::MAX_BATCH_SPEC]{};
        float c2_arr[M5MtpModule::MAX_BATCH_SPEC]{};
        float c3_arr[M5MtpModule::MAX_BATCH_SPEC]{};
        float s1_sum = 0.0f, c2_sum = 0.0f;
        for (uint32_t b = 0u; b < B; ++b) {
            const uint32_t s = slot_ids[b];
            const float s1 = (s < mtp->batch_s1_den.size() && mtp->batch_s1_den[s] > 1e-4f)
                                 ? (mtp->batch_s1_num[s] / mtp->batch_s1_den[s]) : 0.65f;
            const float c2 = (s < mtp->batch_c2_den.size() && mtp->batch_c2_den[s] > 1e-4f)
                                 ? (mtp->batch_c2_num[s] / mtp->batch_c2_den[s]) : 0.44f;
            const float c3 = (s < mtp->batch_c3_den.size() && mtp->batch_c3_den[s] > 1e-4f)
                                 ? (mtp->batch_c3_num[s] / mtp->batch_c3_den[s]) : 0.35f;
            s1_arr[b] = s1;
            c2_arr[b] = c2;
            c3_arr[b] = c3;
            s1_sum += s1;
            c2_sum += c2;
        }
        const float s1_mean = s1_sum / (float)B;
        const float c2_mean = c2_sum / (float)B;

        if (B >= 5u && s1_mean < 0.22f) {
            if ((++mtp->ar_probe_cnt & 7u) != 0u) {
                return fallback_ar();
            }
            kd = 1u;
        } else {
            uint32_t best_k    = 1u;
            float    best_rate = -1.0f;
            const float lat1 = std::max(mtp->batch_lat_ms[sp_bucket][B][1], 1.0f);
            const bool  has_lat1 = (mtp->batch_lat_n[sp_bucket][B][1] >= 4u);
            auto eff_cost_ratio = [&](uint32_t k) -> float {
                if (k <= 1u) return 1.0f;
                const float r_prior = mtp_batch_cost_ratio_prior(sp_bucket, B, k);
                if (has_lat1 && mtp->batch_lat_n[sp_bucket][B][k] >= 4u) {
                    const float r_meas = mtp->batch_lat_ms[sp_bucket][B][k] / lat1;
                    return std::min(std::max(r_meas, r_prior * 0.94f), r_prior * 1.15f);
                }
                return r_prior;
            };
            for (uint32_t k = 1u; k <= b_max_kd; ++k) {
                float e_toks = 0.0f;
                for (uint32_t b = 0u; b < B; ++b) {
                    const float s1 = s1_arr[b];
                    const float c2 = c2_arr[b];
                    const float c3 = c3_arr[b];
                    float eb = 1.0f + s1;
                    if (k >= 2u) eb += s1 * c2;
                    if (k >= 3u) eb += s1 * c2 * c3;
                    e_toks += eb;
                }
                const float rate = e_toks / eff_cost_ratio(k);
                const float req_margin = (k > best_k) ? 1.03f : 1.0f;
                if (best_rate < 0.0f || rate > best_rate * req_margin) {
                    best_rate = rate;
                    best_k    = k;
                }
            }
            /* Upper-bound-gated upward probe: ONLY probes kd+1 when even optimistic recursive
             * continuation (c2 <= 0.85*s1, c3 <= 0.85*c2) can beat the physical M=8/16/32 cliff! */
            uint32_t& cd = mtp->batch_probe_cd[sp_bucket][B];
            if (best_k < b_max_kd) {
                bool can_beat_cliff = false;
                if (best_k == 1u) {
                    const float c2_ub = 0.85f * s1_mean;
                    const float gain_ub = (1.0f + s1_mean + s1_mean * c2_ub) / (1.0f + s1_mean);
                    can_beat_cliff = (s1_mean >= 0.82f) && (gain_ub > eff_cost_ratio(2u) * 1.03f);
                } else {
                    const float c3_ub = 0.85f * c2_mean;
                    const float e2 = 1.0f + s1_mean * (1.0f + c2_mean);
                    const float e3_ub = e2 + s1_mean * c2_mean * c3_ub;
                    can_beat_cliff = (s1_mean >= 0.86f && c2_mean >= 0.78f) &&
                                     ((e3_ub / e2) > (eff_cost_ratio(3u) / eff_cost_ratio(2u)) * 1.03f);
                }
                if (can_beat_cliff) {
                    if (cd == 0u) {
                        best_k = best_k + 1u;
                        cd     = 24u;
                    } else {
                        --cd;
                    }
                } else if (cd > 0u) {
                    --cd;
                }
            }
            kd = std::min(best_k, b_max_kd);
        }
    }

    /* Clamp kd to per-slot context headroom and allocated KV pages */
    for (uint32_t b = 0u; b < B; ++b) {
        const uint32_t s = slot_ids[b];
        const uint32_t ctx_rem = (pre_pos[b] + 1u < eng->opts.max_ctx)
                                     ? (eng->opts.max_ctx - pre_pos[b] - 1u)
                                     : 0u;
        kd = std::min(kd, ctx_rem);

        /* Ensure paged KV table has valid allocated pages up to pre_pos[b] + kd */
        if (eng->opts.paged_kv && kd > 0u) {
            const int32_t* pt = eng->h_page_tables.data() + (size_t)s * eng->max_pages_per_seq;
            while (kd > 0u) {
                const uint32_t end_pg = (pre_pos[b] + kd) / M5_KV_PAGE_TOKENS;
                if (end_pg < eng->max_pages_per_seq && pt[end_pg] >= 0) break;
                --kd;
            }
        }
    }

    uint32_t max_acc_slot[M5MtpModule::MAX_BATCH_SPEC]{};
    uint32_t max_needed_kd = 0u;
    for (uint32_t b = 0u; b < B; ++b) {
        const uint32_t me = max_emit_per_slot ? max_emit_per_slot[b] : (1u + kd);
        if (me == 0u) return false;
        max_acc_slot[b] = std::min(kd, me - 1u);
        if (max_acc_slot[b] > max_needed_kd) max_needed_kd = max_acc_slot[b];
    }
    kd = std::min(kd, max_needed_kd);
    if (kd == 0u) return fallback_ar();
    for (uint32_t b = 0u; b < B; ++b) {
        if (max_acc_slot[b] > kd) max_acc_slot[b] = kd;
    }

    cudaStream_t st = eng->stream;
    const uint32_t H = mtp->hidden_size;
    const uint32_t V = mtp->vocab_size;
    const uint32_t V_draft = (V > M5_MTP_TEKKEN_DRAFT_VOCAB) ? M5_MTP_TEKKEN_DRAFT_VOCAB : V;

    /* Prepare MTP KV VmmSlab lanes and relative base positions */
    uint32_t draft_lanes[M5MtpModule::MAX_BATCH_SPEC]{};
    uint32_t draft_base_rel[M5MtpModule::MAX_BATCH_SPEC]{};
    uint32_t draft_mtp_base_pos[M5MtpModule::MAX_BATCH_SPEC]{};
    uint32_t max_rel_len = 0u;

    for (uint32_t b = 0u; b < B; ++b) {
        const uint32_t s = slot_ids[b];
        const uint32_t mtp_bp = pre_pos[b] - 1u;
        draft_mtp_base_pos[b] = mtp_bp;

        uint32_t eff_kv_start = mtp->slot_kv_start[s];
        const bool kv_contig =
            (eff_kv_start != UINT32_MAX) &&
            (eff_kv_start <= mtp_bp) &&
            (mtp->slot_kv_end[s] == mtp_bp) &&
            (mtp->slot_to_lane[s] >= 0);
        if (!kv_contig) {
            eff_kv_start = mtp_bp;
            mtp->slot_kv_start[s] = eff_kv_start;
            mtp->slot_kv_end[s]   = eff_kv_start;
            mtp_cow_invalidate_slot(mtp, s);
        }
        const uint32_t base_rel = mtp_bp - eff_kv_start;
        mtp_cow_truncate_slot(mtp, s, base_rel);
        draft_base_rel[b] = base_rel;
        if (base_rel + kd > mtp->max_ctx) {
            kd = (base_rel < mtp->max_ctx) ? (mtp->max_ctx - base_rel) : 0u;
        }
    }
    if (kd == 0u) return fallback_ar();
    for (uint32_t b = 0u; b < B; ++b) {
        if (max_acc_slot[b] > kd) max_acc_slot[b] = kd;
        const uint32_t s = slot_ids[b];
        draft_lanes[b] = mtp_acquire_slot_lane(mtp, s);
        const uint32_t map_end = std::min(draft_base_rel[b] + kd + 1u, mtp->max_ctx);
        if (!mtp_ensure_lane_mapped(mtp, draft_lanes[b], map_end, st)) {
            return false;
        }
        const uint32_t rl = draft_base_rel[b] + kd;
        if (rl > max_rel_len) max_rel_len = rl;
    }

    /* Classify sampling params across all B slots */
    M5SamplingParams sp_arr[M5MtpModule::MAX_BATCH_SPEC]{};
    bool all_greedy_no_pres  = true;
    bool all_fast_stoch_ok   = true;
    for (uint32_t b = 0u; b < B; ++b) {
        sp_arr[b] = sampling_params ? sampling_params[b] : M5SamplingParams{};
        const uint32_t s = slot_ids[b];
        if (eng->d_seen_mask && eng->seen_mask_words > 0u && sp_arr[b].presence_reset) {
            cudaMemsetAsync(eng->d_seen_mask + (size_t)s * eng->seen_mask_words, 0,
                            eng->seen_mask_words * sizeof(uint32_t), st);
        }
        const bool is_g = (sp_arr[b].temperature <= 0.0f || sp_arr[b].top_k == 1u);
        if (!is_g || sp_arr[b].presence_penalty != 0.0f) {
            all_greedy_no_pres = false;
        }
        const bool fast_s = (sp_arr[b].presence_penalty == 0.0f);
        if (!fast_s) {
            all_fast_stoch_ok = false;
        }
    }
    const bool has_fast_stoch_bufs =
        (mtp->d_target_probs_batch != nullptr) && (mtp->d_draft_probs != nullptr) &&
        (mtp->d_blk_max != nullptr) && (mtp->d_blk_argmax != nullptr) &&
        (mtp->d_blk_sum != nullptr) && (mtp->d_stoch_out != nullptr) &&
        (mtp->h_stoch_out != nullptr) && (mtp->d_batch_draft_sps != nullptr) &&
        (mtp->h_batch_draft_sps != nullptr) && (mtp->d_batch_verify_sps != nullptr) &&
        (mtp->h_batch_verify_sps != nullptr) && (mtp->d_batch_max_acc != nullptr) &&
        (mtp->h_batch_max_acc != nullptr) &&
        (mtp->d_stoch_cand_v != nullptr) && (mtp->d_stoch_cand_i != nullptr) &&
        (mtp->d_stoch_cand_cnt != nullptr) && (mtp->d_stoch_cand_cnt2 != nullptr) &&
        (mtp->d_stoch_bin_cnt != nullptr) && (mtp->d_stoch_bin_sum != nullptr) &&
        (mtp->d_stoch_row_ovf != nullptr);
    const bool use_fast_batch_stoch = !all_greedy_no_pres && all_fast_stoch_ok && has_fast_stoch_bufs;

    const bool use_sparse_draft = (use_indexer && (max_rel_len > mtp->idx_topk));

    /* Wave 22B: Upload ALL pre-draft metadata (lanes, rel_pos, slot_ids, initial tokens) in ONE H2D DMA! */
    for (uint32_t b = 0u; b < M5MtpModule::MAX_BATCH_SPEC; ++b) {
        mtp->h_batch_meta[b]                               = (b < B) ? draft_lanes[b]    : 0u;
        mtp->h_batch_meta[M5MtpModule::MAX_BATCH_SPEC + b] = (b < B) ? draft_base_rel[b] : 0u;
    }
    for (uint32_t b = 0u; b < B; ++b) {
        mtp->h_batch_slot_ids[b]   = slot_ids[b];
        mtp->h_batch_draft_toks[b] = input_tokens[b];
    }
    cudaMemcpyAsync(mtp->d_batch_pre_pack, mtp->h_batch_pre_pack,
                    (size_t)(3u * M5MtpModule::MAX_BATCH_SPEC + B) * sizeof(uint32_t),
                    cudaMemcpyHostToDevice, st);

    const uint32_t actual_kd = kd;
    const uint32_t K         = 1u + actual_kd;
    const bool graph_ok = eng->opts.use_cuda_graph && (actual_kd >= 1u && actual_kd <= 3u);

    /* 0. Wave 16B Tier-2: Zero-VRAM Batched ConsensusSuffix bypass (all B slots hit -> skip batched MTP draft!) */
    const bool suffix_enabled = eng->suffix_runtime_enabled();
    if (suffix_enabled) {
        for (uint32_t b = 0u; b < B; ++b) {
            eng->observe_slot_suffix_cur(slot_ids[b], pre_pos[b], input_tokens[b]);
        }
    }
    bool used_batch_suffix = false;
    if (suffix_enabled && all_greedy_no_pres &&
        mtp->d_ar_toks && mtp->d_ar_slots && mtp->d_ar_lanes && mtp->d_ar_rel_pos) {
        M5ConsensusSuffixMatch sm[M5MtpModule::MAX_BATCH_SPEC]{};
        bool all_hit = true;
        for (uint32_t b = 0u; b < B; ++b) {
            const uint32_t need = max_acc_slot[b];
            if (need == 0u) continue;
            sm[b] = eng->lookup_slot_suffix(slot_ids[b], nullptr, 0, (int)need, /*allow_2gram=*/(need > 1u));
            if (sm[b].count < (int)need || (need == 1u && sm[b].match_len < 4 && sm[b].n_ties < 2)) {
                all_hit = false;
                break;
            }
        }
        if (all_hit) {
            for (uint32_t b = 0u; b < B; ++b) {
                int32_t* dst = mtp->h_batch_verify_seq + (size_t)b * K;
                dst[0] = input_tokens[b];
                for (uint32_t d = 0u; d < actual_kd; ++d) {
                    dst[1u + d] = (d < (uint32_t)sm[b].count) ? sm[b].tokens[d] : input_tokens[b];
                }
            }
            cudaMemcpyAsync(mtp->d_batch_verify_seq, mtp->h_batch_verify_seq,
                            (size_t)(B * K) * sizeof(int32_t), cudaMemcpyHostToDevice, st);
            used_batch_suffix = true;
        }
    }

    /* 1. Batched MTP Draft (kd steps, reading MTP weights ONCE across all B slots!) */
    if (used_batch_suffix) {
        /* Skipped batched MTP draft graph (~3.8-5.0 ms saved); verify_seq already staged on GPU! */
    } else if (all_greedy_no_pres && graph_ok &&
               ensure_mtp_batch_draft_graph(eng, mtp, B, actual_kd, use_sparse_draft, false)) {
        const int gm = use_sparse_draft ? 1 : 0;
        if (cudaGraphLaunch(mtp->batch_draft_graphs[gm][B][actual_kd].exec, st) != cudaSuccess) {
            return false;
        }
        /* Pipeline async D2H of verify_seq [B * K] with Trunk Verify Graph (ZERO mid-cycle sync!) */
        cudaMemcpyAsync(mtp->h_batch_verify_seq, mtp->d_batch_verify_seq,
                        (size_t)(B * K) * sizeof(int32_t), cudaMemcpyDeviceToHost, st);
    } else if (use_fast_batch_stoch && graph_ok &&
               ensure_mtp_batch_draft_graph(eng, mtp, B, actual_kd, use_sparse_draft, true)) {
        const int gm = use_sparse_draft ? 1 : 0;
        for (uint32_t d = 0u; d < actual_kd; ++d) {
            for (uint32_t b = 0u; b < B; ++b) {
                M5SamplingParams spd = sp_arr[b];
                spd.presence_reset = false;
                spd.counter        = sp_arr[b].counter + d;
                mtp->h_batch_draft_sps[d * B + b] = spd;
            }
        }
        cudaMemcpyAsync(mtp->d_batch_draft_sps, mtp->h_batch_draft_sps,
                        (size_t)(actual_kd * B) * sizeof(M5SamplingParams), cudaMemcpyHostToDevice, st);
        if (cudaGraphLaunch(mtp->batch_stoch_draft_graphs[gm][B][actual_kd].exec, st) != cudaSuccess) {
            return false;
        }
    } else {
        /* Eager batched draft (--no-cuda-graph or top_k / top_p / presence_penalty):
         * Still reads MTP weights ONCE per depth across all B slots! */
        uint32_t* draft_masks[M5MtpModule::MAX_BATCH_SPEC]{};
        for (uint32_t b = 0u; b < B; ++b) {
            const uint32_t s = slot_ids[b];
            if (eng->d_seen_mask && eng->seen_mask_words > 0u &&
                mtp->d_draft_seen && sp_arr[b].presence_penalty != 0.0f) {
                draft_masks[b] = mtp->d_draft_seen + (size_t)b * eng->seen_mask_words;
                cudaMemcpyAsync(draft_masks[b], eng->d_seen_mask + (size_t)s * eng->seen_mask_words,
                                eng->seen_mask_words * sizeof(uint32_t), cudaMemcpyDeviceToDevice, st);
            }
        }
        for (uint32_t d = 0u; d < actual_kd; ++d) {
            for (uint32_t b = 0u; b < B; ++b) {
                M5SamplingParams spd = sp_arr[b];
                spd.presence_reset = false;
                spd.counter        = sp_arr[b].counter + d;
                mtp->h_batch_draft_sps[d * B + b] = spd;
            }
        }
        cudaMemcpyAsync(mtp->d_batch_draft_sps, mtp->h_batch_draft_sps,
                        (size_t)(actual_kd * B) * sizeof(M5SamplingParams), cudaMemcpyHostToDevice, st);

        for (uint32_t d = 0u; d < actual_kd; ++d) {
            const int32_t* d_tok_in = mtp->d_batch_draft_toks + d * B;
            const __nv_bfloat16* d_h_in = (d == 0u)
                ? mtp->slot_hidden
                : (((d & 1u) == 1u) ? mtp->d_h_out : mtp->d_h_alt);
            const uint32_t* d_h_slots = (d == 0u) ? mtp->d_batch_slot_ids : nullptr;
            __nv_bfloat16* d_h_out = ((d & 1u) == 0u) ? mtp->d_h_out : mtp->d_h_alt;

            enqueue_mtp_batch_step_logits(
                mtp, eng, B, d_tok_in, d_h_in, d_h_slots, d_h_out, d, V_draft,
                use_sparse_draft, /*allow_fork=*/false, st, nullptr, nullptr, nullptr,
                all_greedy_no_pres ? (mtp->d_batch_draft_toks + (d + 1u) * B) : nullptr);

            if (all_greedy_no_pres) {
                /* Fused NVFP4 online argmax (or fallback launch_sample_tokens) already emitted draft tokens. */
            } else if (use_fast_batch_stoch) {
                const M5SamplingParams* d_sp_d = mtp->d_batch_draft_sps + d * B;
                m5_launch_pdl(mtp_row_max_p1_kernel, dim3(M5MtpModule::STOCH_GRID, B), dim3(256u), 0, st,
                    mtp->d_draft_logits, V_draft, V_draft, mtp->d_blk_max, mtp->d_blk_argmax,
                    mtp->d_stoch_cand_cnt, mtp->d_stoch_cand_cnt2,
                    mtp->d_stoch_bin_cnt, mtp->d_stoch_bin_sum, mtp->d_stoch_row_ovf);
                m5_launch_pdl(mtp_minp_exp_sum_p2_batch_draft_kernel, dim3(M5MtpModule::STOCH_GRID, B), dim3(256u), 0, st,
                    mtp->d_draft_logits, mtp->d_blk_max, d_sp_d,
                    B, d, V_draft, V, mtp->d_draft_probs, mtp->d_blk_sum,
                    mtp->d_stoch_cand_v, mtp->d_stoch_cand_i, mtp->d_stoch_cand_cnt,
                    mtp->d_stoch_bin_cnt, mtp->d_stoch_bin_sum);
                m5_launch_pdl(mtp_topp_recollect_p2b_kernel<1>, dim3(M5MtpModule::STOCH_GRID, B), dim3(256u), 0, st,
                    mtp->d_draft_logits, mtp->d_blk_max, mtp->d_blk_sum, d_sp_d,
                    B, V_draft, V_draft, V,
                    mtp->d_stoch_cand_v, mtp->d_stoch_cand_i,
                    mtp->d_stoch_cand_cnt, mtp->d_stoch_cand_cnt2,
                    mtp->d_stoch_bin_cnt, mtp->d_stoch_bin_sum, mtp->d_stoch_row_ovf);
                m5_launch_pdl(mtp_topp_filter_p3_kernel<1, true>, dim3(B), dim3(256u), 0, st,
                    mtp->d_blk_max, mtp->d_blk_argmax, d_sp_d,
                    B, d, V_draft, V,
                    mtp->d_stoch_cand_v, mtp->d_stoch_cand_i,
                    mtp->d_stoch_cand_cnt, mtp->d_stoch_cand_cnt2, mtp->d_stoch_bin_cnt,
                    mtp->d_draft_probs, mtp->d_blk_sum, mtp->d_stoch_row_ovf);
                m5_launch_pdl(mtp_stoch_draft_sample_batch_kernel, dim3(B), dim3(256u), 0, st,
                    mtp->d_draft_probs, mtp->d_blk_max, mtp->d_blk_argmax, mtp->d_blk_sum,
                    d_sp_d, B, d, V_draft, V, 0x51A7u + d,
                    mtp->d_batch_draft_toks + (d + 1u) * B,
                    mtp->d_draft_invZ, mtp->d_draft_argmax);
            } else {
                for (uint32_t b = 0u; b < B; ++b) {
                    const bool is_g = (sp_arr[b].temperature <= 0.0f || sp_arr[b].top_k == 1u);
                    const float* d_row_logits = mtp->d_draft_logits + (size_t)b * V_draft;
                    int32_t* d_dst_tok = mtp->d_batch_draft_toks + (d + 1u) * B + b;
                    if (is_g) {
                        launch_sample_tokens(d_row_logits, 1u, V_draft,
                                             mtp->d_batch_draft_sps + d * B + b, d_dst_tok, st,
                                             draft_masks[b], nullptr,
                                             draft_masks[b] ? eng->seen_mask_words : 0u);
                    } else {
                        float* q_row = mtp->d_draft_probs + ((size_t)b * 4u + d) * V;
                        if (V_draft < V) {
                            cudaMemsetAsync(q_row + V_draft, 0, (size_t)(V - V_draft) * sizeof(float), st);
                        }
                        launch_compute_filtered_probs(d_row_logits, V_draft,
                                                      mtp->d_batch_draft_sps + d * B + b,
                                                      draft_masks[b], q_row, st);
                        launch_sample_from_probs(q_row, V_draft, sp_arr[b].seed, sp_arr[b].counter + d,
                                                 0x51A7u + d, draft_masks[b], d_dst_tok, st);
                    }
                }
            }
        }
        m5_launch_pdl(mtp_transpose_draft_to_verify_kernel, dim3(1u), dim3(32u), 0, st,
            mtp->d_batch_draft_toks, mtp->d_batch_verify_seq, B, K);
        if (!use_fast_batch_stoch) {
            cudaMemcpyAsync(mtp->h_batch_verify_seq, mtp->d_batch_verify_seq,
                            (size_t)(B * K) * sizeof(int32_t), cudaMemcpyDeviceToHost, st);
        }
    }

    /* 2. Batched Trunk Verify (T = B * K tokens in ONE Fork-Join CUDA Graph pass!) */
    bool use_q2_verify = all_greedy_no_pres && m5_engine_has_lm_head_q2(eng);
    if (use_q2_verify) {
        for (uint32_t b = 0u; b < B; ++b) {
            if (!m5_engine_can_use_q2_greedy(eng, sp_arr[b].temperature,
                                             /*need_logprobs=*/false,
                                             /*echo=*/false,
                                             /*has_logit_bias=*/false,
                                             /*has_penalties=*/(sp_arr[b].presence_penalty != 0.0f))) {
                use_q2_verify = false;
                break;
            }
        }
    }
    float*         d_v_logits = eng->d_logits;
    __nv_bfloat16* d_v_hidden = eng->d_final_hidden;
    if (use_q2_verify) {
        if (!m5_engine_forward_verify_batch_q2(eng, B, slot_ids, nullptr, K,
                                               mtp->h_batch_verify_toks, d_v_hidden,
                                               mtp->d_batch_verify_seq)) {
            return false;
        }
    } else if (!m5_engine_forward_verify_batch(eng, B, slot_ids, nullptr, K,
                                               d_v_logits, d_v_hidden, mtp->d_batch_verify_seq)) {
        return false;
    }

    /* 3. Exact Per-Slot Acceptance (Greedy, Fast All-in-GPU Leviathan/Mixed, or General Fallback) */
    uint32_t n_acc[M5MtpModule::MAX_BATCH_SPEC]{};
    bool     eos_truncated[M5MtpModule::MAX_BATCH_SPEC]{};
    uint32_t eos_trunc_idx[M5MtpModule::MAX_BATCH_SPEC]{};
    uint32_t n_mark_fused = 0u;
    const int32_t eos_id = mtp->eos_token_id;
    if (all_greedy_no_pres) {
        if (!use_q2_verify) {
            launch_sample_tokens(d_v_logits, B * K, V, mtp->d_greedy_sp, mtp->d_batch_verify_toks, st);
            cudaMemcpyAsync(mtp->h_batch_verify_toks, mtp->d_batch_verify_toks,
                            (size_t)(B * K) * sizeof(int32_t), cudaMemcpyDeviceToHost, st);
            cudaStreamSynchronize(st);
        }

        for (uint32_t b = 0u; b < B; ++b) {
            const int32_t* h_seq = mtp->h_batch_verify_seq  + (size_t)b * K;
            const int32_t* h_tgt = mtp->h_batch_verify_toks + (size_t)b * K;
            int32_t*       out_b = out_tokens_stride8 + (size_t)b * 8u;
            uint32_t       cnt   = 0u;
            uint32_t       acc   = 0u;
            const uint32_t lim   = max_acc_slot[b];
            for (uint32_t d = 0u; d < lim; ++d) {
                if (h_tgt[d] == h_seq[1u + d]) {
                    out_b[cnt++] = h_seq[1u + d];
                    ++acc;
                } else {
                    out_b[cnt++] = h_tgt[d];
                    break;
                }
            }
            if (acc == lim) {
                out_b[cnt++] = h_tgt[lim];
            }
            /* Transactional EOS truncation: when !ignore_eos and an accepted draft token
             * j (0 <= j < acc) equals the model's real eos_token_id, truncate strictly at j
             * and roll back GDP/KV/sess_pos/slot_hidden/MTP state to pre-EOS ckpt_idx = j
             * so scheduler sees exact_eos_end == true and preserves the warm slot & prefix cache! */
            const bool slot_ignore_eos = (ignore_eos_mask != nullptr && ignore_eos_mask[b] != 0u);
            if (!slot_ignore_eos && eos_id >= 0) {
                for (uint32_t k = 0u; k < acc; ++k) {
                    if (out_b[k] == eos_id) {
                        eos_truncated[b] = true;
                        eos_trunc_idx[b] = k;
                        acc = k;
                        cnt = k + 1u;
                        break;
                    }
                }
            }
            n_acc[b]      = acc;
            out_counts[b] = cnt;
            if (eng->d_seen_mask && eng->seen_mask_words > 0u) {
                if (mtp->d_mark_pairs && mtp->h_mark_pairs) {
                    for (uint32_t i = 0u; i < cnt; ++i) {
                        if (out_b[i] >= 0 && (uint32_t)out_b[i] < V) {
                            mtp->h_mark_pairs[n_mark_fused * 2u + 0u] = slot_ids[b];
                            mtp->h_mark_pairs[n_mark_fused * 2u + 1u] = (uint32_t)out_b[i];
                            ++n_mark_fused;
                        }
                    }
                } else {
                    uint32_t* slot_mask = eng->d_seen_mask + (size_t)slot_ids[b] * eng->seen_mask_words;
                    for (uint32_t i = 0u; i < cnt; ++i) {
                        launch_mark_seen_token(slot_mask, V, out_b[i], st);
                    }
                }
            }
        }
    } else {
        auto run_host_verify_slot = [&](uint32_t b) {
            const uint32_t s = slot_ids[b];
            uint32_t* slot_mask = (eng->d_seen_mask && eng->seen_mask_words > 0u)
                ? (eng->d_seen_mask + (size_t)s * eng->seen_mask_words)
                : nullptr;
            const M5SamplingParams sp_in = sp_arr[b];
            const bool is_g = (sp_in.temperature <= 0.0f || sp_in.top_k == 1u);
            const int32_t* h_seq = mtp->h_batch_verify_seq + (size_t)b * K;
            int32_t*       out_b = out_tokens_stride8 + (size_t)b * 8u;
            const uint32_t lim   = max_acc_slot[b];
            const bool slot_ignore_eos = (ignore_eos_mask != nullptr && ignore_eos_mask[b] != 0u);
            uint32_t cnt = 0u;
            uint32_t acc = 0u;

            M5SamplingParams sp_step = sp_in;
            sp_step.presence_reset = false;
            bool rejected = false;
            if (is_g) {
                cudaMemcpyAsync(mtp->d_stoch_sp, &sp_step, sizeof(M5SamplingParams), cudaMemcpyHostToDevice, st);
                for (uint32_t d = 0u; d < lim; ++d) {
                    launch_sample_tokens(d_v_logits + ((size_t)b * K + d) * V, 1u, V, mtp->d_stoch_sp,
                                         mtp->d_tok_scalar, st, slot_mask, nullptr,
                                         slot_mask ? eng->seen_mask_words : 0u);
                    int32_t tgt = 0;
                    cudaMemcpyAsync(&tgt, mtp->d_tok_scalar, sizeof(int32_t), cudaMemcpyDeviceToHost, st);
                    cudaStreamSynchronize(st);
                    if (tgt == h_seq[1u + d]) {
                        out_b[cnt++] = tgt;
                        if (!slot_ignore_eos && eos_id >= 0 && tgt == eos_id) {
                            eos_truncated[b] = true;
                            eos_trunc_idx[b] = d;
                            rejected = true;
                            break;
                        }
                        ++acc;
                    } else {
                        out_b[cnt++] = tgt;
                        rejected = true;
                        break;
                    }
                }
                if (!rejected) {
                    launch_sample_tokens(d_v_logits + ((size_t)b * K + lim) * V, 1u, V, mtp->d_stoch_sp,
                                         mtp->d_tok_scalar, st, slot_mask, nullptr,
                                         slot_mask ? eng->seen_mask_words : 0u);
                    int32_t bonus = 0;
                    cudaMemcpyAsync(&bonus, mtp->d_tok_scalar, sizeof(int32_t), cudaMemcpyDeviceToHost, st);
                    cudaStreamSynchronize(st);
                    out_b[cnt++] = bonus;
                }
            } else {
                for (uint32_t d = 0u; d < lim; ++d) {
                    sp_step.counter = sp_in.counter + d;
                    cudaMemcpyAsync(mtp->d_stoch_sp, &sp_step, sizeof(M5SamplingParams), cudaMemcpyHostToDevice, st);
                    launch_compute_filtered_probs(d_v_logits + ((size_t)b * K + d) * V, V,
                                                  mtp->d_stoch_sp, slot_mask, mtp->d_target_probs, st);
                    const int32_t xd = h_seq[1u + d];
                    const float* q_row = mtp->d_draft_probs + ((size_t)b * 4u + d) * V;
                    float p_x = 0.0f, q_x = 0.0f;
                    if (xd >= 0 && (uint32_t)xd < V) {
                        cudaMemcpyAsync(&p_x, mtp->d_target_probs + xd, sizeof(float), cudaMemcpyDeviceToHost, st);
                        cudaMemcpyAsync(&q_x, q_row + xd, sizeof(float), cudaMemcpyDeviceToHost, st);
                    }
                    cudaStreamSynchronize(st);
                    const float accept_prob = (q_x <= 0.0f) ? (p_x > 0.0f ? 1.0f : 0.0f)
                                                            : std::min(1.0f, p_x / q_x);
                    const float u = host_philox_u01(sp_in.seed, sp_in.counter + d, 0xACCE0000u + d);
                    if (u < accept_prob) {
                        out_b[cnt++] = xd;
                        if (slot_mask) launch_mark_seen_token(slot_mask, V, xd, st);
                        if (!slot_ignore_eos && eos_id >= 0 && xd == eos_id) {
                            eos_truncated[b] = true;
                            eos_trunc_idx[b] = d;
                            rejected = true;
                            break;
                        }
                        ++acc;
                    } else {
                        launch_spec_residual_probs(mtp->d_target_probs, q_row, V,
                                                   mtp->d_res_probs, mtp->d_res_sum, st);
                        float res_sum = 0.0f;
                        cudaMemcpyAsync(&res_sum, mtp->d_res_sum, sizeof(float), cudaMemcpyDeviceToHost, st);
                        cudaStreamSynchronize(st);
                        const float* sample_src = (res_sum > 1e-12f) ? mtp->d_res_probs : mtp->d_target_probs;
                        launch_sample_from_probs(sample_src, V, sp_in.seed, sp_in.counter + d,
                                                 0x2E510000u + d, slot_mask, mtp->d_tok_scalar, st);
                        int32_t corr = 0;
                        cudaMemcpyAsync(&corr, mtp->d_tok_scalar, sizeof(int32_t), cudaMemcpyDeviceToHost, st);
                        cudaStreamSynchronize(st);
                        out_b[cnt++] = corr;
                        rejected = true;
                        break;
                    }
                }
                if (!rejected) {
                    sp_step.counter = sp_in.counter + lim;
                    cudaMemcpyAsync(mtp->d_stoch_sp, &sp_step, sizeof(M5SamplingParams), cudaMemcpyHostToDevice, st);
                    launch_compute_filtered_probs(d_v_logits + ((size_t)b * K + lim) * V, V,
                                                  mtp->d_stoch_sp, slot_mask, mtp->d_target_probs, st);
                    launch_sample_from_probs(mtp->d_target_probs, V, sp_in.seed, sp_in.counter + lim,
                                             0xB0405000u + lim, slot_mask, mtp->d_tok_scalar, st);
                    int32_t bonus = 0;
                    cudaMemcpyAsync(&bonus, mtp->d_tok_scalar, sizeof(int32_t), cudaMemcpyDeviceToHost, st);
                    cudaStreamSynchronize(st);
                    out_b[cnt++] = bonus;
                }
            }
            n_acc[b]      = acc;
            out_counts[b] = cnt;
        };

        if (use_fast_batch_stoch) {
            for (uint32_t b = 0u; b < B; ++b) {
                mtp->h_batch_verify_sps[b]                = sp_arr[b];
                mtp->h_batch_verify_sps[b].presence_reset = false;
                mtp->h_batch_max_acc[b]                   = max_acc_slot[b];
            }
            cudaMemcpyAsync(mtp->d_batch_verify_sps, mtp->h_batch_verify_sps,
                            B * sizeof(M5SamplingParams), cudaMemcpyHostToDevice, st);
            cudaMemcpyAsync(mtp->d_batch_max_acc, mtp->h_batch_max_acc,
                            B * sizeof(uint32_t), cudaMemcpyHostToDevice, st);

            m5_launch_pdl(mtp_row_max_p1_kernel, dim3(M5MtpModule::STOCH_GRID, B * K), dim3(256u), 0, st,
                d_v_logits, V, V, mtp->d_blk_max, mtp->d_blk_argmax,
                mtp->d_stoch_cand_cnt, mtp->d_stoch_cand_cnt2,
                mtp->d_stoch_bin_cnt, mtp->d_stoch_bin_sum, mtp->d_stoch_row_ovf);
            m5_launch_pdl(mtp_minp_exp_sum_p2_batch_verify_kernel, dim3(M5MtpModule::STOCH_GRID, B * K), dim3(256u), 0, st,
                d_v_logits, mtp->d_blk_max, mtp->d_batch_verify_sps,
                B, K, V, mtp->d_target_probs_batch, mtp->d_blk_sum,
                mtp->d_stoch_cand_v, mtp->d_stoch_cand_i, mtp->d_stoch_cand_cnt,
                mtp->d_stoch_bin_cnt, mtp->d_stoch_bin_sum);
            m5_launch_pdl(mtp_topp_recollect_p2b_kernel<2>, dim3(M5MtpModule::STOCH_GRID, B * K), dim3(256u), 0, st,
                d_v_logits, mtp->d_blk_max, mtp->d_blk_sum, mtp->d_batch_verify_sps,
                B * K, K, V, V,
                mtp->d_stoch_cand_v, mtp->d_stoch_cand_i,
                mtp->d_stoch_cand_cnt, mtp->d_stoch_cand_cnt2,
                mtp->d_stoch_bin_cnt, mtp->d_stoch_bin_sum, mtp->d_stoch_row_ovf);
            m5_launch_pdl(mtp_topp_filter_p3_kernel<2, false>, dim3(B * K), dim3(256u), 0, st,
                mtp->d_blk_max, mtp->d_blk_argmax, mtp->d_batch_verify_sps,
                B * K, K, V, V,
                mtp->d_stoch_cand_v, mtp->d_stoch_cand_i,
                mtp->d_stoch_cand_cnt, mtp->d_stoch_cand_cnt2, mtp->d_stoch_bin_cnt,
                mtp->d_target_probs_batch, mtp->d_blk_sum, mtp->d_stoch_row_ovf);
            mtp_leviathan_accept_batch_kernel<<<B, 32u, 0, st>>>(
                B, actual_kd, V, V_draft, mtp->d_batch_max_acc, mtp->d_batch_verify_seq,
                mtp->d_target_probs_batch, mtp->d_draft_probs,
                mtp->d_blk_max, mtp->d_blk_argmax, mtp->d_blk_sum,
                mtp->d_draft_invZ, mtp->d_draft_argmax, mtp->d_batch_verify_sps,
                mtp->d_stoch_row_ovf,
                mtp->d_target_invZ, mtp->d_target_argmax, mtp->d_stoch_out);
            mtp_leviathan_residual_p1_batch_kernel<<<dim3(M5MtpModule::STOCH_GRID, B), 256u, 0, st>>>(
                B, actual_kd, V, V_draft, mtp->d_batch_max_acc, mtp->d_stoch_out,
                mtp->d_target_probs_batch, mtp->d_draft_probs,
                mtp->d_target_invZ, mtp->d_draft_invZ,
                mtp->d_target_argmax, mtp->d_draft_argmax,
                mtp->d_res_probs, mtp->d_res_blk_sum);
            mtp_leviathan_sample_final_batch_kernel<<<B, 256u, 0, st>>>(
                B, actual_kd, V, mtp->d_batch_max_acc,
                mtp->d_target_probs_batch, mtp->d_res_probs,
                mtp->d_blk_sum, mtp->d_res_blk_sum, mtp->d_target_argmax,
                mtp->d_batch_verify_sps, eng->d_seen_mask, mtp->d_batch_slot_ids,
                eng->seen_mask_words, mtp->d_stoch_out);

            cudaMemcpyAsync(mtp->h_stoch_out, mtp->d_stoch_out,
                            (size_t)(B * 8u) * sizeof(int32_t), cudaMemcpyDeviceToHost, st);
            cudaStreamSynchronize(st);

            bool any_slot_ovf = false;
            for (uint32_t b = 0u; b < B; ++b) {
                if (mtp->h_stoch_out[(size_t)b * 8u] < 0) { any_slot_ovf = true; break; }
            }
            if (any_slot_ovf) {
                cudaMemcpyAsync(mtp->h_batch_verify_seq, mtp->d_batch_verify_seq,
                                (size_t)(B * K) * sizeof(int32_t), cudaMemcpyDeviceToHost, st);
                cudaStreamSynchronize(st);
            }

            for (uint32_t b = 0u; b < B; ++b) {
                const int32_t* src_b = mtp->h_stoch_out + (size_t)b * 8u;
                if (src_b[0] < 0) {
                    /* Pathological flat-distribution overflow (> STOCH_CAND_CAP nucleus): exact fallback! */
                    run_host_verify_slot(b);
                    continue;
                }
                int32_t*       out_b = out_tokens_stride8 + (size_t)b * 8u;
                const uint32_t acc   = (uint32_t)std::min<int32_t>(std::max<int32_t>(src_b[0], 0),
                                                                   (int32_t)max_acc_slot[b]);
                const uint32_t cnt   = acc + 1u;
                for (uint32_t i = 0u; i < cnt; ++i) {
                    out_b[i] = src_b[1u + i];
                }
                uint32_t eff_acc = acc;
                uint32_t eff_cnt = cnt;
                const bool slot_ignore_eos = (ignore_eos_mask != nullptr && ignore_eos_mask[b] != 0u);
                if (!slot_ignore_eos && eos_id >= 0) {
                    for (uint32_t k = 0u; k < eff_acc; ++k) {
                        if (out_b[k] == eos_id) {
                            eos_truncated[b] = true;
                            eos_trunc_idx[b] = k;
                            eff_acc = k;
                            eff_cnt = k + 1u;
                            break;
                        }
                    }
                }
                n_acc[b]      = eff_acc;
                out_counts[b] = eff_cnt;
            }
        } else {
            /* General lossless per-slot acceptance (presence_penalty != 0 or missing fast buffers) */
            cudaStreamSynchronize(st); /* h_batch_verify_seq is ready */
            for (uint32_t b = 0u; b < B; ++b) {
                run_host_verify_slot(b);
            }
        }
    }

    const auto t_after_verify = std::chrono::steady_clock::now();

    uint64_t total_d = 0ull, total_a = 0ull;
    for (uint32_t b = 0u; b < B; ++b) {
        const uint32_t s   = slot_ids[b];
        const uint32_t lim = max_acc_slot[b];
        const int32_t* out_b = out_tokens_stride8 + (size_t)b * 8u;
        if (suffix_enabled) {
            eng->observe_slot_suffix_emitted(s, pre_pos[b], out_b, out_counts[b]);
        }
        uint32_t eff_acc = n_acc[b];
        if (eos_truncated[b]) {
            const uint32_t eval_d = std::min(eos_trunc_idx[b] + 1u, lim);
            total_d += eval_d;
            total_a += eval_d;
            eff_acc  = eval_d;
            if (!used_batch_suffix && eval_d > 0u) {
                mtp->acc_num_ema[s] = 0.75f * mtp->acc_num_ema[s] + 0.25f * (float)eval_d;
                mtp->acc_den_ema[s] = 0.75f * mtp->acc_den_ema[s] + 0.25f * (float)eval_d;
            }
        } else {
            total_d += lim;
            total_a += n_acc[b];
            if (!used_batch_suffix && lim > 0u) {
                const float trials = (float)std::min(n_acc[b] + 1u, lim);
                mtp->acc_num_ema[s] = 0.75f * mtp->acc_num_ema[s] + 0.25f * (float)n_acc[b];
                mtp->acc_den_ema[s] = 0.75f * mtp->acc_den_ema[s] + 0.25f * trials;
            }
        }
        /* Wave 23B: Warm-seed solo-tail B==1 round counter from batched rounds so staggered
         * B=4 -> B=1 handoff immediately unlocks adaptive deep kd=5/7 without 10-round warmup! */
        if (!used_batch_suffix && s < mtp->b1_spec_rounds.size()) {
            mtp->b1_spec_rounds[s] += 1u;
        }
        /* Wave 22B: Update exact per-slot conditional survival EMAs (s1, c2, c3). */
        if (!used_batch_suffix && s < mtp->batch_s1_den.size()) {
            if (lim >= 1u) {
                mtp->batch_s1_num[s] = 0.80f * mtp->batch_s1_num[s] + 0.20f * ((eff_acc >= 1u) ? 1.0f : 0.0f);
                mtp->batch_s1_den[s] = 0.80f * mtp->batch_s1_den[s] + 0.20f;
            }
            if (lim >= 2u && eff_acc >= 1u) {
                mtp->batch_c2_num[s] = 0.80f * mtp->batch_c2_num[s] + 0.20f * ((eff_acc >= 2u) ? 1.0f : 0.0f);
                mtp->batch_c2_den[s] = 0.80f * mtp->batch_c2_den[s] + 0.20f;
            }
            if (lim >= 3u && eff_acc >= 2u) {
                mtp->batch_c3_num[s] = 0.80f * mtp->batch_c3_num[s] + 0.20f * ((eff_acc >= 3u) ? 1.0f : 0.0f);
                mtp->batch_c3_den[s] = 0.80f * mtp->batch_c3_den[s] + 0.20f;
            }
        }
    }
    if (used_batch_suffix) {
        mtp->suf_batch_cycles.fetch_add(1ull, std::memory_order_relaxed);
        mtp->suf_batch_drafted.fetch_add(total_d, std::memory_order_relaxed);
        mtp->suf_batch_accepted.fetch_add(total_a, std::memory_order_relaxed);
    }

    /* 4..6. Wave 22B: Pack ALL post-verify commit metadata ({rb_meta, acc_row_idx, mark_pairs, ref_pack})
     *       on host and upload in ONE single contiguous H2D DMA, then launch GDP rollback,
     *       true-trunk MTP KV refresh, and fused hidden-scatter + mark-seen! */
    uint32_t n_rb = 0u;
    for (uint32_t b = 0u; b < B; ++b) {
        const uint32_t s = slot_ids[b];
        if (n_acc[b] < actual_kd) {
            mtp->h_rb_meta[n_rb * 3u + 0u] = s;
            mtp->h_rb_meta[n_rb * 3u + 1u] = b;
            mtp->h_rb_meta[n_rb * 3u + 2u] = n_acc[b];
            ++n_rb;
        }
        eng->sess_pos[s] = pre_pos[b] + 1u + n_acc[b];
    }

    uint32_t M_ref = 0u;
    for (uint32_t b = 0u; b < B; ++b) {
        const uint32_t s = slot_ids[b];
        if (n_acc[b] > 0u) {
            const uint32_t ref_end_rel = draft_base_rel[b] + 1u + n_acc[b];
            if (ref_end_rel <= mtp->max_ctx &&
                mtp_ensure_lane_mapped(mtp, draft_lanes[b], ref_end_rel, st)) {
                const int32_t* out_b = out_tokens_stride8 + (size_t)b * 8u;
                for (uint32_t j = 0u; j < n_acc[b]; ++j) {
                    mtp->h_ref_toks[M_ref]    = out_b[j];
                    mtp->h_ref_h_idx[M_ref]   = b * K + j;
                    mtp->h_ref_lanes[M_ref]   = draft_lanes[b];
                    mtp->h_ref_rel_pos[M_ref] = draft_base_rel[b] + 1u + j;
                    ++M_ref;
                }
                mtp->slot_kv_end[s] = draft_mtp_base_pos[b] + 1u + n_acc[b];
            } else {
                mtp->slot_kv_start[s] = UINT32_MAX;
                mtp->slot_kv_end[s]   = 0u;
                mtp_release_slot_lane(mtp, s);
            }
        } else {
            mtp->slot_kv_end[s] = draft_mtp_base_pos[b] + 1u;
        }
    }

    for (uint32_t b = 0u; b < B; ++b) {
        mtp->h_acc_row_idx[b]      = b * K + n_acc[b];
        mtp->slot_pos[slot_ids[b]] = pre_pos[b] + 1u + n_acc[b];
    }

    /* Update online GB10 round latency EMA for (sparse, B, actual_kd) without adding any sync. */
    if (!used_batch_suffix && all_greedy_no_pres && actual_kd >= 1u && actual_kd <= 3u) {
        const uint32_t sp_act = use_sparse_draft ? 1u : 0u;
        const float dv_ms = std::chrono::duration<float, std::milli>(t_after_verify - t_round_start).count();
        const float est_commit_ms = 0.26f * (float)n_rb + 0.045f * (float)M_ref;
        const float tot_ms = dv_ms + est_commit_ms;
        if (tot_ms >= 5.0f && tot_ms <= 200.0f) {
            uint32_t& cnt = mtp->batch_lat_n[sp_act][B][actual_kd];
            const float alpha = (cnt < 4u) ? 0.25f : 0.12f;
            mtp->batch_lat_ms[sp_act][B][actual_kd] =
                (1.0f - alpha) * mtp->batch_lat_ms[sp_act][B][actual_kd] + alpha * tot_ms;
            if (cnt < 1000000u) ++cnt;
        }
    }

    /* Single contiguous H2D upload of {rb_meta, acc_row_idx, mark_pairs, ref_pack} */
    constexpr uint32_t MB = M5MtpModule::MAX_BATCH_SPEC;
    const size_t commit_words = (M_ref > 0u)
        ? (size_t)(28u * MB)
        : ((n_mark_fused > 0u) ? (size_t)(4u * MB + n_mark_fused * 2u) : (size_t)(4u * MB));
    cudaMemcpyAsync(mtp->d_commit_pack, mtp->h_commit_pack,
                    commit_words * sizeof(uint32_t), cudaMemcpyHostToDevice, st);

    if (n_rb > 0u && mtp->num_gdp_layers > 0u) {
        mtp_restore_gdp_checkpoints_batch(mtp, n_rb, st);
    }

    /* When used_batch_suffix skipped batched MTP draft d=0, ingest (slot_hidden[s], input_tokens[b])
     * at draft_base_rel[b] BEFORE step 6 overwrites slot_hidden so MTP KV stays 100% contiguous! */
    if (used_batch_suffix) {
        std::vector<int32_t>  fb_toks;
        std::vector<uint32_t> fb_slots, fb_lanes, fb_rels;
        int32_t*  h_t = mtp->h_ar_toks;
        uint32_t* h_s = mtp->h_ar_slots;
        uint32_t* h_l = mtp->h_ar_lanes;
        uint32_t* h_r = mtp->h_ar_rel_pos;
        const bool pinned_ar = (h_t && h_s && h_l && h_r);
        if (!pinned_ar) {
            fb_toks.resize(B); fb_slots.resize(B); fb_lanes.resize(B); fb_rels.resize(B);
            h_t = fb_toks.data(); h_s = fb_slots.data(); h_l = fb_lanes.data(); h_r = fb_rels.data();
        }
        uint32_t M0 = 0u;
        for (uint32_t b = 0u; b < B; ++b) {
            if (draft_base_rel[b] < mtp->max_ctx) {
                h_t[M0] = input_tokens[b];
                h_s[M0] = slot_ids[b];
                h_l[M0] = draft_lanes[b];
                h_r[M0] = draft_base_rel[b];
                ++M0;
            }
        }
        if (M0 > 0u) {
            cudaMemcpyAsync(mtp->d_ar_toks,    h_t, M0 * sizeof(int32_t),  cudaMemcpyHostToDevice, st);
            cudaMemcpyAsync(mtp->d_ar_slots,   h_s, M0 * sizeof(uint32_t), cudaMemcpyHostToDevice, st);
            cudaMemcpyAsync(mtp->d_ar_lanes,   h_l, M0 * sizeof(uint32_t), cudaMemcpyHostToDevice, st);
            cudaMemcpyAsync(mtp->d_ar_rel_pos, h_r, M0 * sizeof(uint32_t), cudaMemcpyHostToDevice, st);
            mtp_project_and_write_kv_batch(
                eng, mtp, M0,
                mtp->d_ar_toks, 0u,
                nullptr, mtp->slot_hidden, mtp->d_ar_slots,
                mtp->d_ar_lanes, mtp->d_ar_rel_pos,
                0u, 0u, st);
        }
    }
    if (M_ref > 0u) {
        mtp_project_and_write_kv_batch(
            eng, mtp, M_ref,
            mtp->d_ref_toks, 0u,
            nullptr, d_v_hidden, mtp->d_ref_h_idx,
            mtp->d_ref_lanes, mtp->d_ref_rel_pos,
            0u, 0u, st);
    }

    /* 6. Fused batched scatter of accepted hidden state + seen-mask update + optional last logits */
    {
        const uint32_t gx_h = std::max(1u, std::min<uint32_t>(((H + 7u) / 8u + 255u) / 256u, 32u));
        mtp_scatter_accepted_hidden_kernel<<<dim3(gx_h, B), 256u, 0, st>>>(
            d_v_hidden, eng->d_slot_hidden, mtp->slot_hidden,
            mtp->d_batch_slot_ids, mtp->d_acc_row_idx, B, H,
            (n_mark_fused > 0u) ? eng->d_seen_mask : nullptr,
            eng->seen_mask_words, V,
            (n_mark_fused > 0u) ? mtp->d_mark_pairs : nullptr,
            n_mark_fused);
        if (!use_q2_verify) {
            const uint32_t gx_v = std::max(1u, std::min<uint32_t>(((V + 7u) / 8u + 255u) / 256u, 128u));
            mtp_scatter_accepted_logits_kernel<<<dim3(gx_v, B), 256u, 0, st>>>(
                d_v_logits, eng->d_last_logits,
                mtp->d_batch_slot_ids, mtp->d_acc_row_idx, B, V);
            for (uint32_t b = 0u; b < B; ++b) {
                if (slot_ids[b] < eng->slot_last_logits_stale.size()) {
                    eng->slot_last_logits_stale[slot_ids[b]] = 0u;
                }
            }
        }
    }

    if (actual_kd <= M5_MTP_MAX_DEPTH) {
        mtp->depth_hist[actual_kd].fetch_add(1ull, std::memory_order_relaxed);
    }
    if (out_drafted)  *out_drafted  = total_d;
    if (out_accepted) *out_accepted = total_a;
    if (out_used_kd)  *out_used_kd  = actual_kd;
    return true;
}

/* Transactional single-slot speculative verify & commit (reused by both slot0 and batch).
 * Supports BOTH exact greedy acceptance AND lossless Leviathan et al. stochastic rejection
 * sampling (temperature, top_k, top_p, min_p, presence_penalty). */
bool run_slot_spec_transactional(M5Engine* eng, M5MtpModule* mtp,
                                 uint32_t sess, int32_t cur_tok,
                                 uint32_t max_emit, uint32_t req_kd, bool allow_mtp,
                                 int32_t* out_tokens, uint32_t& out_count,
                                 uint64_t& drafted_cnt, uint64_t& accepted_cnt,
                                 const M5SamplingParams* sampling,
                                 bool ignore_eos = false,
                                 uint32_t* out_used_kd = nullptr) {
    out_count = 0u;
    if (out_used_kd) *out_used_kd = 1u;
    if (max_emit == 0u || sess >= eng->opts.max_batch) return false;

    const M5SamplingParams sp_in = sampling ? *sampling : M5SamplingParams{};
    const bool is_greedy = (sp_in.temperature <= 0.0f || sp_in.top_k == 1u);
    if (max_emit == 1u) {
        int32_t tok = 0;
        if (!m5_engine_decode_slots(eng, 1u, &sess, &cur_tok, sampling, &tok)) return false;
        out_tokens[0] = tok;
        out_count = 1u;
        return true;
    }

    const uint32_t pre_pos = eng->sess_pos[sess];
    const bool suffix_enabled = eng->suffix_runtime_enabled();
    if (suffix_enabled) {
        eng->observe_slot_suffix_cur(sess, pre_pos, cur_tok);
    }
    const bool     is_nvfp4     = (eng->opts.dense_mode == M5_DENSE_NVFP4);
    const float    den_cur      = mtp->acc_den_ema[sess];
    const float    pb_cur       = (den_cur > 1e-4f) ? (mtp->acc_num_ema[sess] / den_cur) : 0.72f;
    const uint32_t max_d = std::min(mtp->max_depth, M5_MTP_MAX_DEPTH);
    uint32_t kd = (req_kd > 0u) ? std::min(req_kd, max_d) : max_d;
    if (mtp->adaptive && req_kd == 0u) {
        /* Wave 15D: Unified Post-Wave-14+15D Recalibrated B==1 Three-Stage Staged-Escalation
         * Adaptive Depth Controller (k in {1,2,3,5,7}):
         *   Tracks 3 independent unbiased marginal acceptance EMAs:
         *     - p_base (d in 0..2): gates entry out of base regime (k<=3)
         *     - p_d5   (d in 3..4): evaluated via k=5 probes first (strict prior < p5_gate
         *                           guarantees the controller never jumps blindly k=3 -> k=7)
         *     - p_d7   (d in 5..6): unlocked only when k=5 sustains p_d5 >= p5_gate
         *   Maximizes expected tok/ms using measured unified GB10 (Wave 14B + 15D)
         *   full-round cost ratios T_round(k)/T_round(3):
         *     - FP8:   T(1)=29.11ms (0.812x), T(2)=32.78ms (0.914x), T(3)=35.85ms,
         *              T(5)=43.43ms (1.212x), T(7)=48.29ms (1.347x)
         *     - NVFP4: T(1)=22.64ms (0.771x), T(2)=26.54ms (0.903x), T(3)=29.38ms,
         *              T(5)=37.10ms (1.263x), T(7)=42.86ms (1.459x)
         *   Conservative entry gates (pb_gate=0.940 FP8 / 0.965 NVFP4, 10-round warmup to clear
         *   short [THINK] prompt-echo bursts), failed-probe cooldown penalties (even when n_acc < 3!),
         *   and exponential-backoff cooldowns (6->12->24) guarantee zero regression vs fixed k=3 across
         *   math/json/code/prose while winning on low-p stochastic streams (k=1/2) AND sustained
         *   high-p code/structured/copy streams (k=5/7). */
        const float kDeepPriorP5 = is_nvfp4 ? 0.78f : 0.74f;
        const float kDeepPriorP7 = 0.74f;
        const float pb   = pb_cur;
        const float d5d  = mtp->b1_d5_den_ema[sess];
        const float p5   = (d5d > 1e-4f) ? (mtp->b1_d5_num_ema[sess] / d5d) : kDeepPriorP5;
        const float d7d  = mtp->b1_d7_den_ema[sess];
        const float p7   = (d7d > 1e-4f) ? (mtp->b1_d7_num_ema[sess] / d7d) : kDeepPriorP7;
        const bool in_warmup = (mtp->b1_spec_rounds[sess] < 10u);
        const bool cool5     = (mtp->b1_d5_cooldown[sess] > 0u);
        const bool cool7     = (mtp->b1_d7_cooldown[sess] > 0u);
        const float pb_k1    = 0.25f;
        const float pb_k2    = 0.36f;
        const float pb_gate  = is_nvfp4 ? 0.965f : 0.940f;
        const uint32_t base_cap = std::min(M5_MTP_BATCH_MAX_DEPTH, max_d);
        if (pb < pb_k1) {
            kd = 1u;
        } else if (pb < pb_k2) {
            kd = std::min(2u, max_d);
        } else if (in_warmup || cool5 || pb < pb_gate || max_d <= M5_MTP_BATCH_MAX_DEPTH) {
            kd = base_cap;
        } else {
            const float pb2  = pb * pb;
            const float pb3  = pb2 * pb;
            const float p5_2 = p5 * p5;
            const float e3   = 1.0f + pb + pb2 + pb3;
            const float e5   = e3 + pb3 * (p5 + p5_2);
            const float e7   = e5 + pb3 * p5_2 * (p7 + p7 * p7);
            const float kCost5  = is_nvfp4 ? 1.263f : 1.212f;
            const float kCost7  = is_nvfp4 ? 1.459f : 1.347f;
            const float p5_gate = is_nvfp4 ? 0.88f  : 0.84f;
            const float r3  = e3;
            const float r5  = (max_d >= 5u) ? (e5 / kCost5) : 0.0f;
            const float r7  = (max_d >= 7u && !cool7 && p5 >= p5_gate) ? (e7 / kCost7) : 0.0f;
            if (max_d >= 7u && r7 > r5 * 1.025f && r7 > r3 * 1.040f) {
                kd = 7u;
            } else if (max_d >= 5u && r5 > r3 * 1.030f) {
                kd = 5u;
            } else {
                kd = base_cap;
            }
        }
        if (kd > base_cap && mtp->b1_stepdown_cap[sess] < kd) {
            kd = mtp->b1_stepdown_cap[sess];
        }
    }
    const uint32_t eff_max_emit = std::min(max_emit, M5_MTP_MAX_DEPTH + 1u);
    uint32_t max_avail_kd = (req_kd > 0u) ? std::min(req_kd, max_d) : max_d;
    max_avail_kd = std::min(max_avail_kd, eff_max_emit - 1u);
    if (pre_pos + 1u + max_avail_kd > eng->opts.max_ctx) {
        max_avail_kd = (pre_pos + 1u < eng->opts.max_ctx) ? (eng->opts.max_ctx - pre_pos - 1u) : 0u;
    }
    if (eng->opts.paged_kv && max_avail_kd > 0u) {
        const int32_t* pt = eng->h_page_tables.data() + (size_t)sess * eng->max_pages_per_seq;
        while (max_avail_kd > 0u) {
            const uint32_t end_pg = (pre_pos + max_avail_kd) / M5_KV_PAGE_TOKENS;
            if (end_pg < eng->max_pages_per_seq && pt[end_pg] >= 0) break;
            --max_avail_kd;
        }
    }
    max_avail_kd = m5_mtp_snap_b1_kd(mtp, max_avail_kd);
    kd = m5_mtp_snap_b1_kd(mtp, std::min(kd, max_avail_kd));
    if (kd == 0u) {
        int32_t tok = 0;
        if (!m5_engine_decode_slots(eng, 1u, &sess, &cur_tok, sampling, &tok)) return false;
        out_tokens[0] = tok;
        out_count = 1u;
        return true;
    }

    cudaStream_t st = eng->stream;
    uint32_t* slot_mask = (eng->d_seen_mask && eng->seen_mask_words > 0u)
                              ? (eng->d_seen_mask + (size_t)sess * eng->seen_mask_words)
                              : nullptr;
    if (slot_mask && sp_in.presence_reset) {
        cudaMemsetAsync(slot_mask, 0, eng->seen_mask_words * sizeof(uint32_t), st);
    }

    /* 1. Generate draft tokens:
     *    - Tier 0 (Wave 16B + Wave 21A): Zero-VRAM ConsensusSuffix bypass (<0.02 ms CPU, skips MTP draft!)
     *      with pre-warmed B==1 K in {16, 32} linear Q2-greedy big-jump verify graphs on high-confidence spans
     *    - Tier 1 (Wave 16B): Native Adaptive MTP-1..7 (+ optional ConsensusSuffix tail extension) */
    int32_t verify_seq[M5_SUFFIX_BIGJUMP_MAX_K]{};
    verify_seq[0] = cur_tok;
    uint32_t actual_kd = 0u;
    const uint32_t V = mtp->vocab_size;
    const uint32_t V_draft = (V > M5_MTP_TEKKEN_DRAFT_VOCAB) ? M5_MTP_TEKKEN_DRAFT_VOCAB : V;

    bool used_suffix     = false;
    bool used_suffix_ext = false;
    bool used_bigjump    = false;
    auto geom_emit = [](float p, uint32_t depth) noexcept -> float {
        float acc = 1.0f, pw = 1.0f;
        for (uint32_t d = 0u; d < depth; ++d) {
            pw *= p;
            acc += pw;
        }
        return acc;
    };

    const bool can_q2_greedy_bj =
        is_greedy && (sp_in.presence_penalty == 0.0f) &&
        m5_engine_can_use_q2_greedy(eng, sp_in.temperature,
                                    /*need_logprobs=*/false,
                                    /*echo=*/false,
                                    /*has_logit_bias=*/false,
                                    /*has_penalties=*/false);
    uint32_t avail_bj_kd = 0u;
    if (suffix_enabled && allow_mtp && req_kd == 0u && can_q2_greedy_bj && max_emit >= 16u) {
        const uint32_t bj_cap_k = m5_suffix_bigjump_max_k();
        if (bj_cap_k >= 16u && eng->max_work_tokens >= 16u) {
            uint32_t lim_k = std::min({max_emit, bj_cap_k, eng->max_work_tokens, M5DecodeGraphCache::MAX_VERIFY_T});
            if (pre_pos + lim_k > eng->opts.max_ctx) {
                lim_k = (pre_pos < eng->opts.max_ctx) ? (eng->opts.max_ctx - pre_pos) : 0u;
            }
            if (eng->opts.paged_kv && lim_k >= 16u) {
                const int32_t* pt = eng->h_page_tables.data() + (size_t)sess * eng->max_pages_per_seq;
                while (lim_k >= 16u) {
                    const uint32_t end_pg = (pre_pos + lim_k - 1u) / M5_KV_PAGE_TOKENS;
                    if (end_pg < eng->max_pages_per_seq && pt[end_pg] >= 0) break;
                    lim_k = (lim_k > 32u) ? 32u : ((lim_k > 16u) ? 16u : 0u);
                }
            }
            if (lim_k >= 64u)      avail_bj_kd = 63u;
            else if (lim_k >= 32u) avail_bj_kd = 31u;
            else if (lim_k >= 16u) avail_bj_kd = 15u;
        }
    }

    if (suffix_enabled && !allow_mtp) {
        const auto m = eng->lookup_slot_suffix(sess, nullptr, 0, (int)kd, /*allow_2gram=*/false);
        if (m.raw_count > 0) {
            actual_kd = m5_mtp_snap_b1_kd(mtp, (uint32_t)std::min((int)kd, m.raw_count));
            for (uint32_t i = 0u; i < actual_kd; ++i) verify_seq[1u + i] = m.tokens[i];
            used_suffix = (actual_kd > 0u);
            if (used_suffix && !is_greedy && mtp->d_draft_probs) {
                cudaMemsetAsync(mtp->d_draft_probs, 0, (size_t)actual_kd * V * sizeof(float), st);
                const float one = 1.0f;
                for (uint32_t d = 0u; d < actual_kd; ++d) {
                    if (verify_seq[1u + d] >= 0 && (uint32_t)verify_seq[1u + d] < V) {
                        cudaMemcpyAsync(mtp->d_draft_probs + (size_t)d * V + verify_seq[1u + d],
                                        &one, sizeof(float), cudaMemcpyHostToDevice, st);
                    }
                }
            }
        }
    } else if (suffix_enabled && allow_mtp && is_greedy && sp_in.presence_penalty == 0.0f &&
               max_avail_kd >= 3u) {
        const uint32_t lookup_max = std::max(max_avail_kd, avail_bj_kd);
        const auto m = eng->lookup_slot_suffix(sess, nullptr, 0, (int)lookup_max, /*allow_2gram=*/true);
        const bool in_suf_cool = (mtp->b1_suf_cooldown[sess] > 0u);
        const bool allow_try   = (!in_suf_cool) || (m.match_len >= 14 && m.count >= 5) ||
                                 (m.n_ties >= 4 && m.count >= 3);
        if (allow_try && m.count >= 3) {
            const float sd  = mtp->b1_suf_den_ema[sess];
            const float p_s = (sd > 1e-4f) ? (mtp->b1_suf_num_ema[sess] / sd) : 0.82f;
            /* Compare Tier-0 verify-only tok/ms vs planned MTP full-round tok/ms (relative to T_mtp(3)=1.0) */
            const float t_mtp = (kd <= 1u) ? (is_nvfp4 ? 0.771f : 0.812f)
                              : (kd == 2u) ? (is_nvfp4 ? 0.903f : 0.914f)
                              : (kd <= 3u) ? 1.000f
                              : (kd <= 5u) ? (is_nvfp4 ? 1.263f : 1.212f)
                                           : (is_nvfp4 ? 1.459f : 1.347f);
            const float r_mtp = geom_emit(pb_cur, kd) / t_mtp;

            /* Wave 21A: High-confidence B==1 K in {16, 32} Linear Suffix Big-Jump selector.
             * Strictly gated on long verbatim / unanimous multi-tie spans (strict match_len floor
             * so short boilerplate never triggers K=16/32) + renewal-reward cooldown so free-form
             * prose/code NEVER pays big-jump mismatch penalties. */
            if (avail_bj_kd >= 15u && m.count >= 15) {
                const bool in_bj_cool = (mtp->b1_bj_cooldown[sess] > 0u);
                const bool allow_bj64 =
                    (avail_bj_kd >= 63u) && (m.match_len >= 20) && (m.count >= 56) && (m.raw_count >= 63) &&
                    (!in_bj_cool || (m.match_len >= 32 && m.count >= 63));
                const bool allow_bj32 =
                    (avail_bj_kd >= 31u) && (m.match_len >= 14) && (m.count >= 24) && (m.raw_count >= 31) &&
                    (!in_bj_cool || (m.match_len >= 24 && m.count >= 31));
                const bool allow_bj16 =
                    (m.count >= 15) &&
                    ((m.match_len >= 12) || (m.match_len >= 10 && m.n_ties >= 3)) &&
                    (!in_bj_cool || (m.match_len >= 20 && m.count >= 15));
                if (allow_bj64 || allow_bj32 || allow_bj16) {
                    const float bjd  = mtp->b1_bj_den_ema[sess];
                    const float p_bj = (bjd > 1e-4f) ? (mtp->b1_bj_num_ema[sess] / bjd) : 0.93f;
                    /* Relative verify costs vs T_mtp(3)=1.0 (conservative gating keeps high-accept precision):
                     *   K=8  (kd=7):  1.256
                     *   K=16 (kd=15): 1.98
                     *   K=32 (kd=31): 3.00
                     *   K=64 (kd=63): 4.25 */
                    const float t_suf7 = is_nvfp4 ? 1.256f : 1.181f;
                    const float t_bj16 = is_nvfp4 ? 1.98f  : 1.85f;
                    const float t_bj32 = is_nvfp4 ? 3.00f  : 2.75f;
                    const float t_bj64 = is_nvfp4 ? 4.25f  : 3.90f;
                    float p_eff_bj = p_bj;
                    if (m.match_len >= 24 && m.count >= 24) {
                        p_eff_bj = std::max(p_eff_bj, 0.985f);
                    } else if (m.match_len >= 16 || (m.match_len >= 10 && m.n_ties >= 3)) {
                        p_eff_bj = std::max(p_eff_bj, 0.965f);
                    } else if (m.match_len >= 14) {
                        p_eff_bj = std::max(p_eff_bj, 0.950f);
                    } else if (m.match_len >= 12) {
                        p_eff_bj = std::max(p_eff_bj, 0.935f);
                    }
                    const float r_ref7 = std::max(r_mtp, geom_emit(std::max(p_s, p_eff_bj), std::min(max_avail_kd, 7u)) / t_suf7);
                    const float r_16   = allow_bj16 ? (geom_emit(p_eff_bj, 15u) / t_bj16) : 0.0f;
                    /* For K=32 / K=64 when count < kd, bound consensus expectation cleanly. */
                    const uint32_t eff_c32 = (uint32_t)std::min(m.count, 31);
                    const float e_32 = (eff_c32 >= 31u)
                        ? geom_emit(p_eff_bj, 31u)
                        : (geom_emit(p_eff_bj, eff_c32) + std::pow(p_eff_bj, (float)eff_c32) * (geom_emit(0.75f, 31u - eff_c32) - 1.0f));
                    const float r_32 = allow_bj32 ? (e_32 / t_bj32) : 0.0f;
                    const uint32_t eff_c64 = (uint32_t)std::min(m.count, 63);
                    const float e_64 = (eff_c64 >= 63u)
                        ? geom_emit(p_eff_bj, 63u)
                        : (geom_emit(p_eff_bj, eff_c64) + std::pow(p_eff_bj, (float)eff_c64) * (geom_emit(0.75f, 63u - eff_c64) - 1.0f));
                    const float r_64 = allow_bj64 ? (e_64 / t_bj64) : 0.0f;
                    uint32_t pick_bj_kd = 0u;
                    if (allow_bj64 && r_64 > r_32 * 1.03f && r_64 > r_ref7 * 1.06f) {
                        pick_bj_kd = 63u;
                    } else if (allow_bj32 && r_32 > r_16 * 1.02f && r_32 > r_ref7 * 1.04f) {
                        pick_bj_kd = 31u;
                    } else if (allow_bj16 && r_16 > r_ref7 * 1.03f) {
                        pick_bj_kd = 15u;
                    }
                    if (pick_bj_kd >= 15u) {
                        actual_kd = pick_bj_kd;
                        for (uint32_t i = 0u; i < actual_kd; ++i) verify_seq[1u + i] = m.tokens[i];
                        used_suffix  = true;
                        used_bigjump = true;
                    }
                }
            }

            if (!used_suffix) {
                uint32_t suf_cap = max_avail_kd;
                /* Single-match (n_ties == 1): probe cheaply at kd=3 first until proven (p_s >= 0.85),
                 * avoiding wasted K=8 rounds on short prompt/sentence echoes while immediately bursting
                 * to kd=5/7 on round 2 of true verbatim copies (code edits, multi-turn refactors)! */
                if (m.n_ties == 1 && p_s < 0.85f) {
                    suf_cap = std::min(suf_cap, 3u);
                }
                const uint32_t suf_kd = m5_mtp_snap_b1_kd(mtp, std::min(suf_cap, (uint32_t)m.count));
                if (suf_kd >= 3u) {
                    const float t_suf = (suf_kd <= 3u) ? (is_nvfp4 ? 0.913f : 0.929f)
                                      : (suf_kd <= 5u) ? (is_nvfp4 ? 1.118f : 1.093f)
                                                       : (is_nvfp4 ? 1.256f : 1.181f);
                    /* Unanimous multi-tie structural templates (n_ties>=3) hit 96-100% exactness;
                     * floor p_eff at max(p_s, 0.95, pb_cur) so high-pb streams still skip MTP draft! */
                    float p_eff = p_s;
                    if (m.n_ties >= 3 && m.count >= (int)suf_kd) {
                        p_eff = std::max(std::max(p_s, 0.95f), pb_cur);
                    } else if (m.n_ties >= 2 && m.count >= (int)suf_kd) {
                        p_eff = std::max(p_s, 0.90f);
                    } else if (m.match_len >= 14) {
                        p_eff = std::max(p_s, 0.88f);
                    }
                    const float r_suf = geom_emit(p_eff, suf_kd) / t_suf;
                    if (r_suf > r_mtp) {
                        actual_kd = suf_kd;
                        for (uint32_t i = 0u; i < actual_kd; ++i) verify_seq[1u + i] = m.tokens[i];
                        used_suffix = true;
                    }
                }
            }
        }
    }

    bool draft_on_device_unsynced = false;
    bool used_fast_stoch_draft    = false;
    bool mtp_draft_ran            = false;
    uint32_t draft_lane           = 0u;
    uint32_t draft_base_rel_pos   = 0u;
    uint32_t draft_mtp_base_pos   = (pre_pos > 0u) ? (pre_pos - 1u) : 0u;
    const bool is_fast_gpu_stoch =
        !is_greedy &&
        (sp_in.presence_penalty == 0.0f) &&
        (mtp->d_target_probs_batch != nullptr) &&
        (mtp->d_blk_max != nullptr) &&
        (mtp->d_stoch_out != nullptr) &&
        (mtp->h_stoch_out != nullptr) &&
        (mtp->h_draft_sps != nullptr) &&
        (mtp->d_stoch_cand_v != nullptr) &&
        (mtp->d_stoch_cand_i != nullptr) &&
        (mtp->d_stoch_cand_cnt != nullptr) &&
        (mtp->d_stoch_cand_cnt2 != nullptr) &&
        (mtp->d_stoch_bin_cnt != nullptr) &&
        (mtp->d_stoch_bin_sum != nullptr) &&
        (mtp->d_stoch_row_ovf != nullptr);

    if (!used_suffix && allow_mtp) {
        const uint32_t H = mtp->hidden_size;
        const uint32_t mtp_base_pos = draft_mtp_base_pos;

        /* 0-based relative KV indexing + dynamic free-lane VmmSlab demand-paging.
         * Track 7A: MTP position p pairs (h_p, tok_{p+1}), so after prefill of L tokens
         * MTP KV holds [kv_start .. L-2] and draft d=0 writes at mtp_base_pos = L-1! */
        uint32_t eff_kv_start = mtp->slot_kv_start[sess];
        const bool kv_contiguous =
            (eff_kv_start != UINT32_MAX) &&
            (eff_kv_start <= mtp_base_pos) &&
            (mtp->slot_kv_end[sess] == mtp_base_pos) &&
            (mtp->slot_to_lane[sess] >= 0);
        if (!kv_contiguous) {
            eff_kv_start = mtp_base_pos;
            mtp->slot_kv_start[sess] = eff_kv_start;
            mtp->slot_kv_end[sess]   = eff_kv_start;
            mtp_cow_invalidate_slot(mtp, sess);
        }
        const uint32_t base_rel_pos = mtp_base_pos - eff_kv_start;
        mtp_cow_truncate_slot(mtp, sess, base_rel_pos);
        if (base_rel_pos + kd > mtp->max_ctx) {
            /* Guard against rel_pos overflow and keep kd in the pre-warmed graph set */
            kd = (base_rel_pos < mtp->max_ctx) ? (mtp->max_ctx - base_rel_pos) : 0u;
            kd = m5_mtp_snap_b1_kd(mtp, kd);
        }
        const uint32_t lane = mtp_acquire_slot_lane(mtp, sess);
        if (kd > 0u && !mtp_ensure_lane_mapped(mtp, lane, base_rel_pos + kd, st)) {
            return false;
        }
        draft_lane         = lane;
        draft_base_rel_pos = base_rel_pos;

        const bool sdsa_enabled = (mtp->idx_topk > 0u && eng->cfg.index_topk > 0u && !eng->opts.disable_sdsa);
        const bool use_indexer  = (sdsa_enabled && mtp->has_indexer && mtp->idx_k_cache != nullptr);
        const uint32_t max_rel_len = base_rel_pos + kd;
        const bool use_sparse_graph = (use_indexer && (max_rel_len > mtp->idx_topk));
        const bool graph_ok =
            eng->opts.use_cuda_graph &&
            (kd >= 1u && kd <= M5_MTP_MAX_DEPTH) &&
            (base_rel_pos + kd <= mtp->max_ctx);
        const bool can_greedy_graph = graph_ok && is_greedy && (sp_in.presence_penalty == 0.0f);
        const bool can_stoch_graph  = graph_ok && is_fast_gpu_stoch;

        if (can_greedy_graph && ensure_mtp_draft_graph(eng, mtp, kd, use_sparse_graph, false)) {
            const int gm = use_sparse_graph ? 1 : 0;
            mtp->h_draft_seq[0] = cur_tok;
            mtp->h_mtp_meta[0]  = lane;
            mtp->h_mtp_meta[1]  = base_rel_pos;
            mtp->h_mtp_meta[2]  = 0u;
            mtp->h_mtp_meta[3]  = 0u;
            cudaMemcpyAsync(mtp->d_draft_seq, mtp->h_draft_seq, sizeof(int32_t),
                            cudaMemcpyHostToDevice, st);
            cudaMemcpyAsync(mtp->d_mtp_meta, mtp->h_mtp_meta, 4u * sizeof(uint32_t),
                            cudaMemcpyHostToDevice, st);
            cudaMemcpyAsync(mtp->d_h_seed, mtp->slot_hidden + (size_t)sess * H,
                            (size_t)H * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, st);
            if (cudaGraphLaunch(mtp->draft_graphs[gm][kd].exec, st) != cudaSuccess) {
                return false;
            }
            /* Pipeline async D2H of drafted tokens with Verify Graph (ZERO mid-cycle host sync!). */
            cudaMemcpyAsync(mtp->h_draft_seq + 1u, mtp->d_draft_seq + 1u,
                            kd * sizeof(int32_t), cudaMemcpyDeviceToHost, st);
            actual_kd = kd;
            draft_on_device_unsynced = true;
        } else if (can_stoch_graph && ensure_mtp_draft_graph(eng, mtp, kd, use_sparse_graph, true)) {
            const int gm = use_sparse_graph ? 1 : 0;
            mtp->h_draft_seq[0] = cur_tok;
            mtp->h_mtp_meta[0]  = lane;
            mtp->h_mtp_meta[1]  = base_rel_pos;
            mtp->h_mtp_meta[2]  = 0u;
            mtp->h_mtp_meta[3]  = 0u;
            for (uint32_t d = 0u; d < kd; ++d) {
                mtp->h_draft_sps[d]                = sp_in;
                mtp->h_draft_sps[d].presence_reset = false;
                mtp->h_draft_sps[d].counter        = sp_in.counter + d;
            }
            cudaMemcpyAsync(mtp->d_draft_seq, mtp->h_draft_seq, sizeof(int32_t),
                            cudaMemcpyHostToDevice, st);
            cudaMemcpyAsync(mtp->d_mtp_meta, mtp->h_mtp_meta, 4u * sizeof(uint32_t),
                            cudaMemcpyHostToDevice, st);
            cudaMemcpyAsync(mtp->d_draft_sps, mtp->h_draft_sps, kd * sizeof(M5SamplingParams),
                            cudaMemcpyHostToDevice, st);
            cudaMemcpyAsync(mtp->d_h_seed, mtp->slot_hidden + (size_t)sess * H,
                            (size_t)H * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, st);
            if (cudaGraphLaunch(mtp->stoch_draft_graphs[gm][kd].exec, st) != cudaSuccess) {
                return false;
            }
            actual_kd = kd;
            draft_on_device_unsynced = true;
            used_fast_stoch_draft    = true;
        } else if (kd > 0u) {
            /* Eager path (--no-cuda-graph or top_k/top_p/presence_penalty): reuses unified Split-K + FP8 DSA! */
            uint32_t* draft_mask = nullptr;
            if (slot_mask && mtp->d_draft_seen && sp_in.presence_penalty != 0.0f) {
                draft_mask = mtp->d_draft_seen;
                cudaMemcpyAsync(draft_mask, slot_mask, eng->seen_mask_words * sizeof(uint32_t),
                                cudaMemcpyDeviceToDevice, st);
            }

            uint32_t meta_local[4] = {lane, base_rel_pos, 0u, 0u};
            cudaMemcpyAsync(mtp->d_mtp_meta, meta_local, 4u * sizeof(uint32_t), cudaMemcpyHostToDevice, st);
            cudaMemcpyAsync(mtp->d_draft_seq, &cur_tok, sizeof(int32_t), cudaMemcpyHostToDevice, st);
            const bool need_draft_sps = (!is_greedy) || (draft_mask != nullptr);
            if (need_draft_sps) {
                M5SamplingParams sp_arr[M5_MTP_MAX_DEPTH + 1u]{};
                for (uint32_t d = 0u; d < kd; ++d) {
                    sp_arr[d] = sp_in;
                    sp_arr[d].presence_reset = false;
                    sp_arr[d].counter = sp_in.counter + d;
                }
                cudaMemcpyAsync(mtp->d_draft_sps, sp_arr, kd * sizeof(M5SamplingParams), cudaMemcpyHostToDevice, st);
            }

            const __nv_bfloat16* h_cur = mtp->slot_hidden + (size_t)sess * H;
            for (uint32_t d = 0u; d < kd; ++d) {
                if (base_rel_pos + d >= mtp->max_ctx) break;
                __nv_bfloat16* h_next = ((d & 1u) == 0u) ? mtp->d_h_out : mtp->d_h_alt;
                const bool step_sparse = use_indexer && ((base_rel_pos + d + 1u) > mtp->idx_topk);
                int32_t* d_dst_tok = mtp->d_draft_seq + 1u + d;
                const bool fused_greedy_eager = is_greedy && !need_draft_sps;
                enqueue_mtp_single_step_logits(
                    mtp, eng, mtp->d_draft_seq + d, h_cur, h_next, d, V_draft,
                    step_sparse, /*allow_fork=*/false, st, nullptr, nullptr, nullptr,
                    fused_greedy_eager ? d_dst_tok : nullptr);

                if (fused_greedy_eager) {
                    /* Fused NVFP4 online argmax (or fallback launch_sample_tokens) already emitted d_dst_tok. */
                } else if (is_greedy) {
                    const M5SamplingParams* d_sp = need_draft_sps ? (mtp->d_draft_sps + d) : mtp->d_greedy_sp;
                    launch_sample_tokens(mtp->d_draft_logits, 1u, V_draft, d_sp, d_dst_tok, st,
                                         draft_mask, nullptr, draft_mask ? eng->seen_mask_words : 0u);
                } else if (is_fast_gpu_stoch) {
                    float* q_row = mtp->d_draft_probs + (size_t)d * V;
                    m5_launch_pdl(mtp_row_max_p1_kernel, dim3(M5MtpModule::STOCH_GRID, 1u), dim3(256u), 0, st,
                        mtp->d_draft_logits, V_draft, V_draft, mtp->d_blk_max, mtp->d_blk_argmax,
                        mtp->d_stoch_cand_cnt, mtp->d_stoch_cand_cnt2,
                        mtp->d_stoch_bin_cnt, mtp->d_stoch_bin_sum, mtp->d_stoch_row_ovf);
                    m5_launch_pdl(mtp_minp_exp_sum_p2_kernel, dim3(M5MtpModule::STOCH_GRID, 1u), dim3(256u), 0, st,
                        mtp->d_draft_logits, mtp->d_blk_max, mtp->d_draft_sps + d,
                        V_draft, V, V_draft, V, q_row, mtp->d_blk_sum,
                        mtp->d_stoch_cand_v, mtp->d_stoch_cand_i, mtp->d_stoch_cand_cnt,
                        mtp->d_stoch_bin_cnt, mtp->d_stoch_bin_sum);
                    m5_launch_pdl(mtp_topp_recollect_p2b_kernel<0>, dim3(M5MtpModule::STOCH_GRID, 1u), dim3(256u), 0, st,
                        mtp->d_draft_logits, mtp->d_blk_max, mtp->d_blk_sum, mtp->d_draft_sps + d,
                        1u, V_draft, V_draft, V,
                        mtp->d_stoch_cand_v, mtp->d_stoch_cand_i,
                        mtp->d_stoch_cand_cnt, mtp->d_stoch_cand_cnt2,
                        mtp->d_stoch_bin_cnt, mtp->d_stoch_bin_sum, mtp->d_stoch_row_ovf);
                    m5_launch_pdl(mtp_topp_filter_p3_kernel<0, true>, dim3(1u), dim3(256u), 0, st,
                        mtp->d_blk_max, mtp->d_blk_argmax, mtp->d_draft_sps + d,
                        1u, V, V_draft, V,
                        mtp->d_stoch_cand_v, mtp->d_stoch_cand_i,
                        mtp->d_stoch_cand_cnt, mtp->d_stoch_cand_cnt2, mtp->d_stoch_bin_cnt,
                        q_row, mtp->d_blk_sum, mtp->d_stoch_row_ovf);
                    m5_launch_pdl(mtp_stoch_draft_sample_kernel, dim3(1u), dim3(256u), 0, st,
                        q_row, mtp->d_blk_max, mtp->d_blk_argmax, mtp->d_blk_sum,
                        mtp->d_draft_sps + d, V_draft, 0x51A7u + d,
                        d_dst_tok, mtp->d_draft_invZ + d, mtp->d_draft_argmax + d);
                } else {
                    float* q_row = mtp->d_draft_probs + (size_t)d * V;
                    if (V_draft < V) {
                        /* Ensure q(x) == 0 for rare x >= V_draft so residual (p - q)_+ is 100% lossless! */
                        cudaMemsetAsync(q_row + V_draft, 0, (size_t)(V - V_draft) * sizeof(float), st);
                    }
                    launch_compute_filtered_probs(mtp->d_draft_logits, V_draft, mtp->d_draft_sps + d, draft_mask, q_row, st);
                    launch_sample_from_probs(q_row, V_draft, sp_in.seed, sp_in.counter + d, 0x51A7u + d,
                                             draft_mask, d_dst_tok, st);
                }

                actual_kd = d + 1u;
                h_cur = h_next;
            }

            if (actual_kd > 0u) {
                if (is_fast_gpu_stoch) {
                    used_fast_stoch_draft    = true;
                    draft_on_device_unsynced = true;
                } else {
                    cudaMemcpyAsync(verify_seq + 1u, mtp->d_draft_seq + 1u,
                                    actual_kd * sizeof(int32_t), cudaMemcpyDeviceToHost, st);
                    cudaStreamSynchronize(st);
                }
            }
        }
        mtp_draft_ran = (actual_kd > 0u);

        /* Wave 16B Tier-1: Hybrid MTP-3 + Zero-Cost ConsensusSuffix Tail-Extension (kd=3 -> kd=5 or kd=7)!
         * Crosses novel values/identifiers with MTP-3 (2.6 ms), then appends +2 or +4 unanimous structural/
         * verbatim tokens in <0.01 ms CPU (ZERO extra MTP draft steps, pre-warmed K=6/K=8 verify graph!). */
        if (suffix_enabled && mtp_draft_ran && draft_on_device_unsynced && !used_fast_stoch_draft &&
            is_greedy && sp_in.presence_penalty == 0.0f &&
            actual_kd == 3u && max_avail_kd >= 5u &&
            pb_cur >= 0.65f && mtp->b1_ext_cooldown[sess] == 0u &&
            mtp->h_draft_seq != nullptr && eng->slot_suffix_has_repeat(sess) &&
            eng->slot_suffix_size(sess) >= 16u) {
            if (cudaStreamSynchronize(st) == cudaSuccess) {
                const uint32_t max_add = max_avail_kd - 3u;
                const auto ext = eng->lookup_slot_suffix(
                    sess, mtp->h_draft_seq + 1u, 3, (int)max_add, /*allow_2gram=*/true);
                const bool ext_conf_ok = (ext.n_ties >= 2) || (ext.match_len >= 14);
                uint32_t cand_kd = 0u;
                if (ext_conf_ok && ext.count >= 4 && max_avail_kd >= 7u && m5_mtp_is_b1_graph_kd(mtp, 7u) &&
                    draft_base_rel_pos + 8u <= mtp->max_ctx) {
                    cand_kd = 7u;
                } else if (ext_conf_ok && ext.count >= 2 && max_avail_kd >= 5u && m5_mtp_is_b1_graph_kd(mtp, 5u) &&
                           draft_base_rel_pos + 6u <= mtp->max_ctx) {
                    cand_kd = 5u;
                }
                if (cand_kd >= 5u) {
                    const uint32_t add_n = cand_kd - 3u;
                    const float ed       = mtp->b1_ext_den_ema[sess];
                    const float p_ext    = (ed > 1e-4f) ? (mtp->b1_ext_num_ema[sess] / ed) : 0.88f;
                    const float p_eff    = (ext.n_ties >= 3) ? std::max(p_ext, 0.95f)
                                         : (ext.n_ties >= 2) ? std::max(p_ext, 0.90f)
                                                             : p_ext;
                    const float pb3      = pb_cur * pb_cur * pb_cur;
                    const float e3       = geom_emit(pb_cur, 3u);
                    const float e_add    = geom_emit(p_eff, add_n) - 1.0f;
                    const float e_tot    = e3 + pb3 * e_add;
                    const float t_ext    = (cand_kd == 7u)
                                               ? (is_nvfp4 ? 1.345f : 1.252f)
                                               : (is_nvfp4 ? 1.206f : 1.164f);
                    if (e_tot / t_ext > e3 * 1.015f) {
                        for (uint32_t j = 0u; j < add_n; ++j) {
                            mtp->h_draft_seq[4u + j] = ext.tokens[j];
                        }
                        cudaMemcpyAsync(mtp->d_draft_seq + 4u, mtp->h_draft_seq + 4u,
                                        add_n * sizeof(int32_t), cudaMemcpyHostToDevice, st);
                        actual_kd       = cand_kd;
                        used_suffix_ext = true;
                    }
                }
            }
        }
    }

    if (actual_kd == 0u) {
        int32_t tok = 0;
        if (!m5_engine_decode_slots(eng, 1u, &sess, &cur_tok, sampling, &tok)) return false;
        out_tokens[0] = tok;
        out_count = 1u;
        return true;
    }

    /* 2. Verify all K = 1 + actual_kd tokens in ONE main-model pass (Fork-Join CUDA Graph for K=2..8) */
    const uint32_t K = 1u + actual_kd;
    float*         d_v_logits = eng->d_logits;
    __nv_bfloat16* d_v_hidden = eng->d_final_hidden;
    const bool use_q2_verify =
        is_greedy && (sp_in.presence_penalty == 0.0f) &&
        m5_engine_can_use_q2_greedy(eng, sp_in.temperature,
                                    /*need_logprobs=*/false,
                                    /*echo=*/false,
                                    /*has_logit_bias=*/false,
                                    /*has_penalties=*/(sp_in.presence_penalty != 0.0f));
    int32_t target_toks_fb[M5_SUFFIX_BIGJUMP_MAX_K]{};
    int32_t* h_tgt = mtp->h_verify_toks ? mtp->h_verify_toks : target_toks_fb;
    const bool verify_ok = use_q2_verify
        ? m5_engine_forward_verify_slot_q2(
              eng, sess,
              draft_on_device_unsynced ? nullptr : verify_seq,
              K, h_tgt, d_v_hidden,
              draft_on_device_unsynced ? mtp->d_draft_seq : nullptr)
        : m5_engine_forward_verify_slot(
              eng, sess,
              draft_on_device_unsynced ? nullptr : verify_seq,
              K, d_v_logits, d_v_hidden,
              draft_on_device_unsynced ? mtp->d_draft_seq : nullptr);
    if (!verify_ok) return false;

    /* 3. Exact acceptance: greedy match OR lossless Leviathan stochastic rejection sampling */
    uint32_t n_acc = 0u;
    bool     eos_truncated = false;
    uint32_t eos_trunc_idx = 0u;
    const int32_t eos_id   = mtp->eos_token_id;
    if (is_greedy && sp_in.presence_penalty == 0.0f) {
        if (!use_q2_verify) {
            launch_sample_tokens(d_v_logits, K, V, mtp->d_greedy_sp, mtp->d_verify_toks, st);
            cudaMemcpyAsync(h_tgt, mtp->d_verify_toks, K * sizeof(int32_t), cudaMemcpyDeviceToHost, st);
            cudaStreamSynchronize(st);
        }
        if (draft_on_device_unsynced) {
            for (uint32_t d = 0u; d < actual_kd; ++d) {
                verify_seq[1u + d] = mtp->h_draft_seq[1u + d];
            }
        }

        for (uint32_t d = 0u; d < actual_kd; ++d) {
            if (h_tgt[d] == verify_seq[1u + d]) {
                out_tokens[out_count++] = verify_seq[1u + d];
                ++n_acc;
            } else {
                out_tokens[out_count++] = h_tgt[d]; /* Bonus corrected token */
                break;
            }
        }
        if (n_acc == actual_kd) {
            out_tokens[out_count++] = h_tgt[actual_kd];
        }
        if (mtp_q2_stats_enabled() && !used_suffix && actual_kd > 0u) {
            mtp->q2d_cycles.fetch_add(1ull, std::memory_order_relaxed);
            if (n_acc > 0u) mtp->q2d_d0_acc.fetch_add(1ull, std::memory_order_relaxed);
            if (h_tgt[0] >= (int32_t)M5_MTP_TEKKEN_DRAFT_VOCAB) {
                mtp->q2d_d0_rare_tgt.fetch_add(1ull, std::memory_order_relaxed);
            }
            if (verify_seq[1] >= (int32_t)M5_MTP_TEKKEN_DRAFT_VOCAB) {
                mtp->q2d_d0_rare_draft.fetch_add(1ull, std::memory_order_relaxed);
                if (h_tgt[0] == verify_seq[1]) {
                    mtp->q2d_d0_rare_acc.fetch_add(1ull, std::memory_order_relaxed);
                }
            }
            mtp->q2d_tot_draft.fetch_add((uint64_t)actual_kd, std::memory_order_relaxed);
            mtp->q2d_tot_acc.fetch_add((uint64_t)n_acc, std::memory_order_relaxed);
        }
    } else if (is_greedy) {
        /* Greedy with presence_penalty: evaluate sequentially so each emitted token updates slot_mask. */
        M5SamplingParams sp_step = sp_in;
        sp_step.presence_reset = false;
        cudaMemcpyAsync(mtp->d_stoch_sp, &sp_step, sizeof(M5SamplingParams), cudaMemcpyHostToDevice, st);
        bool rejected = false;
        for (uint32_t d = 0u; d < actual_kd; ++d) {
            launch_sample_tokens(d_v_logits + (size_t)d * V, 1u, V, mtp->d_stoch_sp,
                                 mtp->d_tok_scalar, st, slot_mask, nullptr,
                                 slot_mask ? eng->seen_mask_words : 0u);
            int32_t tgt = 0;
            cudaMemcpyAsync(&tgt, mtp->d_tok_scalar, sizeof(int32_t), cudaMemcpyDeviceToHost, st);
            cudaStreamSynchronize(st);
            if (tgt == verify_seq[1u + d]) {
                out_tokens[out_count++] = tgt;
                if (!ignore_eos && eos_id >= 0 && tgt == eos_id) {
                    eos_truncated = true;
                    eos_trunc_idx = d;
                    rejected = true;
                    break;
                }
                ++n_acc;
            } else {
                out_tokens[out_count++] = tgt;
                rejected = true;
                break;
            }
        }
        if (!rejected) {
            launch_sample_tokens(d_v_logits + (size_t)actual_kd * V, 1u, V, mtp->d_stoch_sp,
                                 mtp->d_tok_scalar, st, slot_mask, nullptr,
                                 slot_mask ? eng->seen_mask_words : 0u);
            int32_t bonus = 0;
            cudaMemcpyAsync(&bonus, mtp->d_tok_scalar, sizeof(int32_t), cudaMemcpyDeviceToHost, st);
            cudaStreamSynchronize(st);
            out_tokens[out_count++] = bonus;
        }
    } else {
        bool need_host_stoch_fallback = !(used_fast_stoch_draft && K <= (M5_MTP_MAX_DEPTH + 1u));
        if (!need_host_stoch_fallback) {
            /* Ultra-fast all-in-GPU multi-CTA single-sync lossless Leviathan et al. rejection sampling
             * supporting temperature > 0, optional min_p, exact top_p nucleus, & exact top_k (presence_penalty == 0). */
            m5_launch_pdl(mtp_row_max_p1_kernel, dim3(M5MtpModule::STOCH_GRID, K), dim3(256u), 0, st,
                d_v_logits, V, V, mtp->d_blk_max, mtp->d_blk_argmax,
                mtp->d_stoch_cand_cnt, mtp->d_stoch_cand_cnt2,
                mtp->d_stoch_bin_cnt, mtp->d_stoch_bin_sum, mtp->d_stoch_row_ovf);
            m5_launch_pdl(mtp_minp_exp_sum_p2_kernel, dim3(M5MtpModule::STOCH_GRID, K), dim3(256u), 0, st,
                d_v_logits, mtp->d_blk_max, mtp->d_draft_sps,
                V, V, V, V, mtp->d_target_probs_batch, mtp->d_blk_sum,
                mtp->d_stoch_cand_v, mtp->d_stoch_cand_i, mtp->d_stoch_cand_cnt,
                mtp->d_stoch_bin_cnt, mtp->d_stoch_bin_sum);
            m5_launch_pdl(mtp_topp_recollect_p2b_kernel<0>, dim3(M5MtpModule::STOCH_GRID, K), dim3(256u), 0, st,
                d_v_logits, mtp->d_blk_max, mtp->d_blk_sum, mtp->d_draft_sps,
                K, V, V, V,
                mtp->d_stoch_cand_v, mtp->d_stoch_cand_i,
                mtp->d_stoch_cand_cnt, mtp->d_stoch_cand_cnt2,
                mtp->d_stoch_bin_cnt, mtp->d_stoch_bin_sum, mtp->d_stoch_row_ovf);
            m5_launch_pdl(mtp_topp_filter_p3_kernel<0, false>, dim3(K), dim3(256u), 0, st,
                mtp->d_blk_max, mtp->d_blk_argmax, mtp->d_draft_sps,
                K, V, V, V,
                mtp->d_stoch_cand_v, mtp->d_stoch_cand_i,
                mtp->d_stoch_cand_cnt, mtp->d_stoch_cand_cnt2, mtp->d_stoch_bin_cnt,
                mtp->d_target_probs_batch, mtp->d_blk_sum, mtp->d_stoch_row_ovf);
            mtp_leviathan_accept_kernel<<<1u, 32u, 0, st>>>(
                actual_kd, V, V_draft, mtp->d_draft_seq,
                mtp->d_target_probs_batch, mtp->d_draft_probs,
                mtp->d_blk_max, mtp->d_blk_argmax, mtp->d_blk_sum,
                mtp->d_draft_invZ, mtp->d_draft_argmax, mtp->d_draft_sps,
                mtp->d_stoch_row_ovf,
                mtp->d_target_invZ, mtp->d_target_argmax, mtp->d_stoch_out);
            mtp_leviathan_residual_p1_kernel<<<M5MtpModule::STOCH_GRID, 256u, 0, st>>>(
                actual_kd, V, V_draft, mtp->d_stoch_out,
                mtp->d_target_probs_batch, mtp->d_draft_probs,
                mtp->d_target_invZ, mtp->d_draft_invZ,
                mtp->d_target_argmax, mtp->d_draft_argmax,
                mtp->d_res_probs, mtp->d_res_blk_sum);
            mtp_leviathan_sample_final_kernel<<<1u, 256u, 0, st>>>(
                actual_kd, V, mtp->d_target_probs_batch, mtp->d_res_probs,
                mtp->d_blk_sum, mtp->d_res_blk_sum, mtp->d_target_argmax,
                mtp->d_draft_sps, slot_mask, mtp->d_stoch_out);

            cudaMemcpyAsync(mtp->h_stoch_out, mtp->d_stoch_out, (size_t)(K + 1u) * sizeof(int32_t),
                            cudaMemcpyDeviceToHost, st);
            cudaStreamSynchronize(st);

            if (mtp->h_stoch_out[0] < 0) {
                /* Pathological flat-distribution overflow (> STOCH_CAND_CAP nucleus): exact fallback! */
                cudaMemcpyAsync(verify_seq + 1u, mtp->d_draft_seq + 1u,
                                actual_kd * sizeof(int32_t), cudaMemcpyDeviceToHost, st);
                cudaStreamSynchronize(st);
                need_host_stoch_fallback = true;
            } else {
                n_acc = (uint32_t)std::min<int32_t>(std::max<int32_t>(mtp->h_stoch_out[0], 0), (int32_t)actual_kd);
                const uint32_t emit_n = n_acc + 1u;
                for (uint32_t i = 0u; i < emit_n; ++i) {
                    out_tokens[out_count++] = mtp->h_stoch_out[1u + i];
                }
            }
        }
        if (need_host_stoch_fallback) {
            /* General lossless Leviathan et al. stochastic rejection sampling (presence_penalty, suffix, or overflow):
             * Accept x_d ~ q_d with prob min(1, p_d(x_d) / q_d(x_d)); on rejection sample from
             * residual norm(max(0, p_d - q_d)). Exact marginal == target distribution p_d! */
            M5SamplingParams sp_step = sp_in;
            sp_step.presence_reset = false;
            bool rejected = false;
            for (uint32_t d = 0u; d < actual_kd; ++d) {
                sp_step.counter = sp_in.counter + d;
                cudaMemcpyAsync(mtp->d_stoch_sp, &sp_step, sizeof(M5SamplingParams), cudaMemcpyHostToDevice, st);
                launch_compute_filtered_probs(d_v_logits + (size_t)d * V, V,
                                              mtp->d_stoch_sp, slot_mask, mtp->d_target_probs, st);
                const int32_t xd = verify_seq[1u + d];
                const float* q_row = mtp->d_draft_probs + (size_t)d * V;
                float p_x = 0.0f, q_x = 0.0f;
                if (xd >= 0 && (uint32_t)xd < V) {
                    cudaMemcpyAsync(&p_x, mtp->d_target_probs + xd, sizeof(float), cudaMemcpyDeviceToHost, st);
                    cudaMemcpyAsync(&q_x, q_row + xd, sizeof(float), cudaMemcpyDeviceToHost, st);
                }
                cudaStreamSynchronize(st);

                const float accept_prob = (q_x <= 0.0f) ? (p_x > 0.0f ? 1.0f : 0.0f)
                                                        : std::min(1.0f, p_x / q_x);
                const float u = host_philox_u01(sp_in.seed, sp_in.counter + d, 0xACCE0000u + d);
                if (u < accept_prob) {
                    out_tokens[out_count++] = xd;
                    if (slot_mask) launch_mark_seen_token(slot_mask, V, xd, st);
                    if (!ignore_eos && eos_id >= 0 && xd == eos_id) {
                        eos_truncated = true;
                        eos_trunc_idx = d;
                        rejected = true;
                        break;
                    }
                    ++n_acc;
                } else {
                    /* Sample from normalized residual max(0, p_d - q_d). */
                    launch_spec_residual_probs(mtp->d_target_probs, q_row, V,
                                               mtp->d_res_probs, mtp->d_res_sum, st);
                    float res_sum = 0.0f;
                    cudaMemcpyAsync(&res_sum, mtp->d_res_sum, sizeof(float), cudaMemcpyDeviceToHost, st);
                    cudaStreamSynchronize(st);
                    const float* sample_src = (res_sum > 1e-12f) ? mtp->d_res_probs : mtp->d_target_probs;
                    launch_sample_from_probs(sample_src, V, sp_in.seed, sp_in.counter + d, 0x2E510000u + d,
                                             slot_mask, mtp->d_tok_scalar, st);
                    int32_t corr = 0;
                    cudaMemcpyAsync(&corr, mtp->d_tok_scalar, sizeof(int32_t), cudaMemcpyDeviceToHost, st);
                    cudaStreamSynchronize(st);
                    out_tokens[out_count++] = corr;
                    rejected = true;
                    break;
                }
            }
            if (!rejected) {
                /* All drafts accepted -> sample bonus token from target p_{actual_kd}. */
                sp_step.counter = sp_in.counter + actual_kd;
                cudaMemcpyAsync(mtp->d_stoch_sp, &sp_step, sizeof(M5SamplingParams), cudaMemcpyHostToDevice, st);
                launch_compute_filtered_probs(d_v_logits + (size_t)actual_kd * V, V,
                                              mtp->d_stoch_sp, slot_mask, mtp->d_target_probs, st);
                launch_sample_from_probs(mtp->d_target_probs, V, sp_in.seed, sp_in.counter + actual_kd,
                                         0xB0405000u + actual_kd, slot_mask, mtp->d_tok_scalar, st);
                int32_t bonus = 0;
                cudaMemcpyAsync(&bonus, mtp->d_tok_scalar, sizeof(int32_t), cudaMemcpyDeviceToHost, st);
                cudaStreamSynchronize(st);
                out_tokens[out_count++] = bonus;
            }
        }
    }

    /* Unified transactional EOS truncation across greedy & Leviathan stochastic paths:
     * when !ignore_eos and an accepted draft token j (0 <= j < n_acc) equals eos_id,
     * truncate strictly at j so out_tokens[j] == eos_id is the FINAL emitted token and
     * GDP/KV/sess_pos/slot_hidden/MTP state roll back to pre-EOS ckpt_idx = j! */
    if (!ignore_eos && eos_id >= 0 && !eos_truncated) {
        for (uint32_t k = 0u; k < n_acc; ++k) {
            if (out_tokens[k] == eos_id) {
                eos_truncated = true;
                eos_trunc_idx = k;
                n_acc         = k;
                out_count     = k + 1u;
                break;
            }
        }
    }
    if (is_greedy && sp_in.presence_penalty == 0.0f && slot_mask && out_count > 0u) {
        if (out_count <= 8u) {
            mtp_mark_seen_8_kernel<<<1u, 32u, 0, st>>>(
                slot_mask, V, out_count,
                out_tokens[0],
                out_count > 1u ? out_tokens[1] : -1,
                out_count > 2u ? out_tokens[2] : -1,
                out_count > 3u ? out_tokens[3] : -1,
                out_count > 4u ? out_tokens[4] : -1,
                out_count > 5u ? out_tokens[5] : -1,
                out_count > 6u ? out_tokens[6] : -1,
                out_count > 7u ? out_tokens[7] : -1);
        } else {
            for (uint32_t i = 0u; i < out_count; ++i) {
                launch_mark_seen_token(slot_mask, V, out_tokens[i], st);
            }
        }
    }

    if (actual_kd <= M5_MTP_MAX_DEPTH) {
        mtp->depth_hist[actual_kd].fetch_add(1ull, std::memory_order_relaxed);
    }
    if (out_used_kd) *out_used_kd = actual_kd;
    if (suffix_enabled && out_count > 0u) {
        eng->observe_slot_suffix_emitted(sess, pre_pos, out_tokens, out_count);
    }

    /* Update unbiased Three-Stage MLE EMAs (base d in 0..2, d5 in 3..4, d7 in 5..6)
     * plus decoupled Tier-0 Suffix & Tier-1 Tail-Extension EMAs so Suffix rounds never
     * poison MTP depth estimators and vice versa! */
    const bool  upd_nvfp4    = (eng->opts.dense_mode == M5_DENSE_NVFP4);
    constexpr float kDeepPriorW = 1.20f;
    const float kDeepPriorP5 = upd_nvfp4 ? 0.78f : 0.74f;
    constexpr float kDeepPriorP7 = 0.74f;
    const float cool5_th     = upd_nvfp4 ? 0.76f : 0.72f;
    const float cool7_th     = upd_nvfp4 ? 0.76f : 0.72f;
    if (!used_suffix) {
        mtp->b1_spec_rounds[sess] += 1u;
        if (mtp->b1_bj_cooldown[sess] > 0u) {
            mtp->b1_bj_cooldown[sess] -= 1u;
            if (mtp->b1_bj_cooldown[sess] == 0u) {
                mtp->b1_bj_num_ema[sess] = 0.93f * 1.50f;
                mtp->b1_bj_den_ema[sess] = 1.50f;
            }
        }
        if (mtp->b1_suf_cooldown[sess] > 0u) {
            mtp->b1_suf_cooldown[sess] -= 1u;
            if (mtp->b1_suf_cooldown[sess] == 0u) {
                mtp->b1_suf_num_ema[sess] = 0.82f * 1.20f;
                mtp->b1_suf_den_ema[sess] = 1.20f;
            }
        }
        if (!used_suffix_ext && mtp->b1_ext_cooldown[sess] > 0u) {
            mtp->b1_ext_cooldown[sess] -= 1u;
            if (mtp->b1_ext_cooldown[sess] == 0u) {
                mtp->b1_ext_num_ema[sess] = 0.88f * 1.20f;
                mtp->b1_ext_den_ema[sess] = 1.20f;
            }
        }
        if (!used_suffix_ext && mtp->b1_d5_cooldown[sess] > 0u) {
            mtp->b1_d5_cooldown[sess] -= 1u;
            if (mtp->b1_d5_cooldown[sess] == 0u) {
                mtp->b1_d5_num_ema[sess] = kDeepPriorP5 * kDeepPriorW;
                mtp->b1_d5_den_ema[sess] = kDeepPriorW;
            }
        }
        if (!used_suffix_ext && mtp->b1_d7_cooldown[sess] > 0u) {
            mtp->b1_d7_cooldown[sess] -= 1u;
            if (mtp->b1_d7_cooldown[sess] == 0u) {
                mtp->b1_d7_num_ema[sess] = kDeepPriorP7 * kDeepPriorW;
                mtp->b1_d7_den_ema[sess] = kDeepPriorW;
            }
        }
        mtp->b1_stepdown_cap[sess] = M5_MTP_MAX_DEPTH;
    }

    if (used_suffix) {
        const uint32_t eval_d = eos_truncated ? std::min(eos_trunc_idx + 1u, actual_kd) : actual_kd;
        const uint32_t eval_a = eos_truncated ? eval_d : n_acc;
        drafted_cnt  += eval_d;
        accepted_cnt += eval_a;
        mtp->suf_b1_cycles.fetch_add(1ull, std::memory_order_relaxed);
        mtp->suf_b1_drafted.fetch_add(eval_d, std::memory_order_relaxed);
        mtp->suf_b1_accepted.fetch_add(eval_a, std::memory_order_relaxed);
        if (used_bigjump) {
            if (K == 32u) {
                mtp->suf_bj32_cycles.fetch_add(1ull, std::memory_order_relaxed);
                mtp->suf_bj32_drafted.fetch_add(eval_d, std::memory_order_relaxed);
                mtp->suf_bj32_accepted.fetch_add(eval_a, std::memory_order_relaxed);
            } else {
                mtp->suf_bj16_cycles.fetch_add(1ull, std::memory_order_relaxed);
                mtp->suf_bj16_drafted.fetch_add(eval_d, std::memory_order_relaxed);
                mtp->suf_bj16_accepted.fetch_add(eval_a, std::memory_order_relaxed);
            }
            if (eval_d > 0u) {
                const float tr = eos_truncated ? (float)eval_d : (float)std::min(eval_a + 1u, eval_d);
                mtp->b1_bj_num_ema[sess] = 0.70f * mtp->b1_bj_num_ema[sess] + 0.30f * (float)eval_a;
                mtp->b1_bj_den_ema[sess] = 0.70f * mtp->b1_bj_den_ema[sess] + 0.30f * tr;
                if (mtp->b1_bj_den_ema[sess] > 3.0f) {
                    const float sc = 3.0f / mtp->b1_bj_den_ema[sess];
                    mtp->b1_bj_num_ema[sess] *= sc;
                    mtp->b1_bj_den_ema[sess]  = 3.0f;
                }
                const uint32_t min_win = (K == 32u) ? 14u : 8u;
                const uint32_t strong_win = (K == 32u) ? 22u : 12u;
                if (!eos_truncated && eval_a < min_win) {
                    mtp->b1_bj_cooldown[sess] = mtp->b1_bj_backoff[sess];
                    mtp->b1_bj_backoff[sess]  = std::min(32u, mtp->b1_bj_backoff[sess] * 2u);
                } else if (eval_a >= strong_win) {
                    mtp->b1_bj_cooldown[sess] = 0u;
                    mtp->b1_bj_backoff[sess]  = 4u;
                }
            }
        } else if (eval_d > 0u) {
            if (mtp->b1_bj_cooldown[sess] > 0u) {
                mtp->b1_bj_cooldown[sess] -= 1u;
                if (mtp->b1_bj_cooldown[sess] == 0u) {
                    mtp->b1_bj_num_ema[sess] = 0.93f * 1.50f;
                    mtp->b1_bj_den_ema[sess] = 1.50f;
                }
            }
            const float tr = eos_truncated ? (float)eval_d : (float)std::min(eval_a + 1u, eval_d);
            mtp->b1_suf_num_ema[sess] = 0.70f * mtp->b1_suf_num_ema[sess] + 0.30f * (float)eval_a;
            mtp->b1_suf_den_ema[sess] = 0.70f * mtp->b1_suf_den_ema[sess] + 0.30f * tr;
            if (mtp->b1_suf_den_ema[sess] > 2.5f) {
                const float sc = 2.5f / mtp->b1_suf_den_ema[sess];
                mtp->b1_suf_num_ema[sess] *= sc;
                mtp->b1_suf_den_ema[sess]  = 2.5f;
            }
            if (!eos_truncated && eval_a <= 1u) {
                mtp->b1_suf_cooldown[sess] = mtp->b1_suf_backoff[sess];
                mtp->b1_suf_backoff[sess]  = std::min(24u, mtp->b1_suf_backoff[sess] * 2u);
            } else if (eval_a >= 3u) {
                mtp->b1_suf_cooldown[sess] = 0u;
                mtp->b1_suf_backoff[sess]  = 6u;
            }
        }
    } else if (used_suffix_ext) {
        const uint32_t eval_d = eos_truncated ? std::min(eos_trunc_idx + 1u, actual_kd) : actual_kd;
        const uint32_t eval_a = eos_truncated ? eval_d : n_acc;
        drafted_cnt  += eval_d;
        accepted_cnt += eval_a;
        /* Update base MTP EMA strictly from d in 0..2 */
        const uint32_t base_kd  = std::min(eval_d, M5_MTP_BATCH_MAX_DEPTH);
        const uint32_t base_acc = std::min(eval_a, base_kd);
        if (base_kd > 0u) {
            const float base_tr = eos_truncated ? (float)base_kd : (float)std::min(base_acc + 1u, base_kd);
            mtp->acc_num_ema[sess] = 0.75f * mtp->acc_num_ema[sess] + 0.25f * (float)base_acc;
            mtp->acc_den_ema[sess] = 0.75f * mtp->acc_den_ema[sess] + 0.25f * base_tr;
            if (mtp->acc_den_ema[sess] > 2.5f) {
                const float sc = 2.5f / mtp->acc_den_ema[sess];
                mtp->acc_num_ema[sess] *= sc;
                mtp->acc_den_ema[sess]  = 2.5f;
            }
        }
        const uint32_t ext_kd  = (eval_d > 3u) ? (eval_d - 3u) : 0u;
        const uint32_t ext_acc = (eval_a > 3u) ? (eval_a - 3u) : 0u;
        mtp->suf_ext_cycles.fetch_add(1ull, std::memory_order_relaxed);
        mtp->suf_ext_drafted.fetch_add(ext_kd, std::memory_order_relaxed);
        mtp->suf_ext_accepted.fetch_add(ext_acc, std::memory_order_relaxed);
        /* Update Tier-1 tail EMA only when MTP-3 passed all 3 base tokens to reach the tail */
        if (ext_kd > 0u && eval_a >= 3u) {
            const float ext_tr = eos_truncated ? (float)ext_kd : (float)std::min(ext_acc + 1u, ext_kd);
            mtp->b1_ext_num_ema[sess] = 0.65f * mtp->b1_ext_num_ema[sess] + 0.35f * (float)ext_acc;
            mtp->b1_ext_den_ema[sess] = 0.65f * mtp->b1_ext_den_ema[sess] + 0.35f * ext_tr;
            if (mtp->b1_ext_den_ema[sess] > 2.5f) {
                const float sc = 2.5f / mtp->b1_ext_den_ema[sess];
                mtp->b1_ext_num_ema[sess] *= sc;
                mtp->b1_ext_den_ema[sess]  = 2.5f;
            }
            if (!eos_truncated && ext_acc == 0u) {
                mtp->b1_ext_cooldown[sess] = mtp->b1_ext_backoff[sess];
                mtp->b1_ext_backoff[sess]  = std::min(24u, mtp->b1_ext_backoff[sess] * 2u);
            } else if (ext_acc >= 2u) {
                mtp->b1_ext_backoff[sess]  = 6u;
            }
        }
    } else if (eos_truncated) {
        const uint32_t eval_d = std::min(eos_trunc_idx + 1u, actual_kd);
        drafted_cnt  += eval_d;
        accepted_cnt += eval_d;
        if (eval_d > 0u) {
            const float base_eval = (float)std::min(eval_d, M5_MTP_BATCH_MAX_DEPTH);
            mtp->acc_num_ema[sess] = 0.75f * mtp->acc_num_ema[sess] + 0.25f * base_eval;
            mtp->acc_den_ema[sess] = 0.75f * mtp->acc_den_ema[sess] + 0.25f * base_eval;
            if (eval_d > M5_MTP_BATCH_MAX_DEPTH) {
                const float d5_eval = (float)std::min(eval_d - M5_MTP_BATCH_MAX_DEPTH, 2u);
                mtp->b1_d5_num_ema[sess] = 0.65f * mtp->b1_d5_num_ema[sess] + 0.35f * d5_eval;
                mtp->b1_d5_den_ema[sess] = 0.65f * mtp->b1_d5_den_ema[sess] + 0.35f * d5_eval;
            }
            if (eval_d > 5u) {
                const float d7_eval = (float)std::min(eval_d - 5u, 2u);
                mtp->b1_d7_num_ema[sess] = 0.65f * mtp->b1_d7_num_ema[sess] + 0.35f * d7_eval;
                mtp->b1_d7_den_ema[sess] = 0.65f * mtp->b1_d7_den_ema[sess] + 0.35f * d7_eval;
            }
        }
        mtp->b1_low_streak[sess] = 0u;
    } else {
        drafted_cnt  += actual_kd;
        accepted_cnt += n_acc;
        if (actual_kd > 0u) {
            const uint32_t base_kd  = std::min(actual_kd, M5_MTP_BATCH_MAX_DEPTH);
            const uint32_t base_acc = std::min(n_acc, base_kd);
            const float    base_tr  = (float)std::min(base_acc + 1u, base_kd);
            mtp->acc_num_ema[sess] = 0.75f * mtp->acc_num_ema[sess] + 0.25f * (float)base_acc;
            mtp->acc_den_ema[sess] = 0.75f * mtp->acc_den_ema[sess] + 0.25f * base_tr;
            if (mtp->acc_den_ema[sess] > 2.5f) {
                const float sc = 2.5f / mtp->acc_den_ema[sess];
                mtp->acc_num_ema[sess] *= sc;
                mtp->acc_den_ema[sess]  = 2.5f;
            }
            if (n_acc <= 1u) {
                mtp->b1_low_streak[sess] += 1u;
            } else if (n_acc >= 3u) {
                mtp->b1_low_streak[sess] = 0u;
            }
            if (actual_kd >= 5u && n_acc >= M5_MTP_BATCH_MAX_DEPTH) {
                const uint32_t d5_cap = std::min(actual_kd - M5_MTP_BATCH_MAX_DEPTH, 2u);
                const uint32_t d5_acc = std::min(n_acc - M5_MTP_BATCH_MAX_DEPTH, d5_cap);
                const float    d5_tr  = (float)std::min(d5_acc + 1u, d5_cap);
                mtp->b1_d5_num_ema[sess] = 0.65f * mtp->b1_d5_num_ema[sess] + 0.35f * (float)d5_acc;
                mtp->b1_d5_den_ema[sess] = 0.65f * mtp->b1_d5_den_ema[sess] + 0.35f * d5_tr;
                if (mtp->b1_d5_den_ema[sess] > 2.5f) {
                    const float sc = 2.5f / mtp->b1_d5_den_ema[sess];
                    mtp->b1_d5_num_ema[sess] *= sc;
                    mtp->b1_d5_den_ema[sess]  = 2.5f;
                }
                const float cur_p5 = (mtp->b1_d5_den_ema[sess] > 1e-4f)
                    ? (mtp->b1_d5_num_ema[sess] / mtp->b1_d5_den_ema[sess])
                    : 0.0f;
                if (cur_p5 < cool5_th) {
                    mtp->b1_d5_cooldown[sess] = mtp->b1_d5_backoff[sess];
                    mtp->b1_d5_backoff[sess]  = std::min(24u, mtp->b1_d5_backoff[sess] * 2u);
                } else if (d5_acc >= 2u) {
                    mtp->b1_d5_backoff[sess]  = 6u;
                }
            } else if (actual_kd >= 5u) {
                /* Failed deep probe (did not even pass depth 3): apply immediate cooldown so it never loops. */
                mtp->b1_d5_cooldown[sess] = mtp->b1_d5_backoff[sess];
                mtp->b1_d5_backoff[sess]  = std::min(24u, mtp->b1_d5_backoff[sess] * 2u);
            }
            if (actual_kd >= 7u && n_acc >= 5u) {
                const uint32_t d7_cap = std::min(actual_kd - 5u, 2u);
                const uint32_t d7_acc = std::min(n_acc - 5u, d7_cap);
                const float    d7_tr  = (float)std::min(d7_acc + 1u, d7_cap);
                mtp->b1_d7_num_ema[sess] = 0.65f * mtp->b1_d7_num_ema[sess] + 0.35f * (float)d7_acc;
                mtp->b1_d7_den_ema[sess] = 0.65f * mtp->b1_d7_den_ema[sess] + 0.35f * d7_tr;
                if (mtp->b1_d7_den_ema[sess] > 2.5f) {
                    const float sc = 2.5f / mtp->b1_d7_den_ema[sess];
                    mtp->b1_d7_num_ema[sess] *= sc;
                    mtp->b1_d7_den_ema[sess]  = 2.5f;
                }
                const float cur_p7 = (mtp->b1_d7_den_ema[sess] > 1e-4f)
                    ? (mtp->b1_d7_num_ema[sess] / mtp->b1_d7_den_ema[sess])
                    : 0.0f;
                if (cur_p7 < cool7_th) {
                    mtp->b1_d7_cooldown[sess] = mtp->b1_d7_backoff[sess];
                    mtp->b1_d7_backoff[sess]  = std::min(24u, mtp->b1_d7_backoff[sess] * 2u);
                } else if (d7_acc >= 2u) {
                    mtp->b1_d7_backoff[sess]  = 6u;
                }
            } else if (actual_kd >= 7u) {
                mtp->b1_d7_cooldown[sess] = mtp->b1_d7_backoff[sess];
                mtp->b1_d7_backoff[sess]  = std::min(24u, mtp->b1_d7_backoff[sess] * 2u);
            }
            if (actual_kd > M5_MTP_BATCH_MAX_DEPTH) {
                if (mtp->b1_low_streak[sess] >= 2u) {
                    /* Rejection burst while speculating deep -> immediately step down to k<=3. */
                    const float cur_p = (mtp->acc_den_ema[sess] > 1e-4f)
                        ? (mtp->acc_num_ema[sess] / mtp->acc_den_ema[sess])
                        : 0.5f;
                    if (cur_p > 0.68f) {
                        mtp->acc_num_ema[sess] = 0.68f * mtp->acc_den_ema[sess];
                    }
                    mtp->b1_d5_cooldown[sess] = 6u;
                    mtp->b1_d7_cooldown[sess] = 6u;
                    mtp->b1_low_streak[sess]  = 0u;
                } else if (actual_kd >= 7u && n_acc <= 1u) {
                    /* Immediate 1-round stepdown k=7 -> k=5 on hard miss while deep. */
                    mtp->b1_stepdown_cap[sess] = 5u;
                }
            }
        }
    }

    /* 4. Track 7A MTP KV refresh + exact slot_hidden update BEFORE any strided big-jump replay
     *    so d_v_hidden[0..n_acc] is 100% intact, followed by in-GPU GDP rollback (stride 1/2/4). */
    const uint32_t accepted_in_len = 1u + n_acc; /* [cur_tok, draft_1, ..., draft_{n_acc}] */
    const uint32_t H = mtp->hidden_size;
    if (mtp_draft_ran) {
        if (n_acc > 0u) {
            const uint32_t refresh_end_rel = draft_base_rel_pos + 1u + n_acc;
            if (refresh_end_rel <= mtp->max_ctx &&
                mtp_ensure_lane_mapped(mtp, draft_lane, refresh_end_rel, st)) {
                mtp_project_and_write_kv_batch(
                    eng, mtp, n_acc,
                    mtp->d_draft_seq + 1u, 0u,
                    nullptr, d_v_hidden, nullptr,
                    nullptr, nullptr,
                    draft_lane, draft_base_rel_pos + 1u, st);
                mtp->slot_kv_end[sess] = draft_mtp_base_pos + 1u + n_acc;
            } else {
                mtp->slot_kv_start[sess] = UINT32_MAX;
                mtp->slot_kv_end[sess]   = 0u;
                mtp_release_slot_lane(mtp, sess);
            }
        } else {
            mtp->slot_kv_end[sess] = draft_mtp_base_pos + 1u;
        }
    } else if (used_suffix && pre_pos > 0u) {
        const uint32_t s_start = mtp->slot_kv_start[sess];
        const bool s_contig =
            (s_start != UINT32_MAX) &&
            (s_start <= draft_mtp_base_pos) &&
            (mtp->slot_kv_end[sess] == draft_mtp_base_pos) &&
            (mtp->slot_to_lane[sess] >= 0);
        if (s_contig) {
            const uint32_t s_lane = (uint32_t)mtp->slot_to_lane[sess];
            const uint32_t rel0   = draft_mtp_base_pos - s_start;
            const uint32_t m_cnt  = 1u + n_acc;
            mtp_cow_truncate_slot(mtp, sess, rel0);
            if (rel0 + m_cnt <= mtp->max_ctx && mtp_ensure_lane_mapped(mtp, s_lane, rel0 + m_cnt, st)) {
                if (mtp->h_draft_seq) {
                    mtp->h_draft_seq[0] = cur_tok;
                    for (uint32_t j = 0u; j < n_acc; ++j) mtp->h_draft_seq[1u + j] = out_tokens[j];
                    cudaMemcpyAsync(mtp->d_draft_seq, mtp->h_draft_seq, m_cnt * sizeof(int32_t),
                                    cudaMemcpyHostToDevice, st);
                } else {
                    int32_t suf_toks[M5_SUFFIX_BIGJUMP_MAX_K]{};
                    suf_toks[0] = cur_tok;
                    for (uint32_t j = 0u; j < n_acc; ++j) suf_toks[1u + j] = out_tokens[j];
                    cudaMemcpy(mtp->d_draft_seq, suf_toks, m_cnt * sizeof(int32_t),
                               cudaMemcpyHostToDevice);
                }
                mtp_project_and_write_kv_batch(
                    eng, mtp, m_cnt,
                    mtp->d_draft_seq, 0u,
                    mtp->slot_hidden + (size_t)sess * H, d_v_hidden, nullptr,
                    nullptr, nullptr,
                    s_lane, rel0, st);
                mtp->slot_kv_end[sess] = draft_mtp_base_pos + m_cnt;
            } else {
                mtp->slot_kv_start[sess] = UINT32_MAX;
                mtp->slot_kv_end[sess]   = 0u;
                mtp_release_slot_lane(mtp, sess);
            }
        }
    }

    /* Update last accepted hidden state + last logits (exact from d_v_hidden[n_acc]) */
    const __nv_bfloat16* d_last_h = d_v_hidden + (size_t)(accepted_in_len - 1u) * H;
    cudaMemcpyAsync(eng->d_slot_hidden + (size_t)sess * H, d_last_h, H * sizeof(__nv_bfloat16),
                    cudaMemcpyDeviceToDevice, st);
    cudaMemcpyAsync(mtp->slot_hidden + (size_t)sess * H, d_last_h, H * sizeof(__nv_bfloat16),
                    cudaMemcpyDeviceToDevice, st);
    if (!use_q2_verify) {
        cudaMemcpyAsync(eng->d_last_logits + (size_t)sess * mtp->vocab_size,
                        d_v_logits + (size_t)n_acc * mtp->vocab_size,
                        mtp->vocab_size * sizeof(float), cudaMemcpyDeviceToDevice, st);
        if (sess < eng->slot_last_logits_stale.size()) {
            eng->slot_last_logits_stale[sess] = 0u;
        }
    }

    /* Zero-re-forward in-GPU GDP rollback (stride=1 for K<=8; stride=2/4 + <=1..3-tok sync-free catchup for K=16/32) */
    if (n_acc < actual_kd) {
        const uint32_t ckpt_shift = M5DecodeGraphCache::verify_ckpt_shift(1u, K);
        const uint32_t ckpt_slot  = n_acc >> ckpt_shift;
        const uint32_t base_t     = ckpt_slot << ckpt_shift;
        const uint32_t rem_r      = n_acc - base_t;
        if (mtp->num_gdp_layers > 0u) {
            mtp_restore_gdp_checkpoint(mtp, sess, ckpt_slot, st);
        }
        eng->sess_pos[sess] = pre_pos + base_t + 1u;
        if (rem_r > 0u) {
            if (!m5_engine_forward_verify_slot_q2(
                    eng, sess, verify_seq + base_t + 1u, rem_r, nullptr, nullptr, nullptr)) {
                return false;
            }
        }
    }
    mtp->slot_pos[sess] = pre_pos + accepted_in_len;
    return true;
}

const StTensorInfo* mtp_find_scale_tensor(const M5SafetensorsReader& r, const std::string& prefix) {
    static const char* kSuffixes[] = {
        ".weight_scale", ".qscale_weight", ".weight_scale_inv", "_scale", ".scale"
    };
    for (const char* suf : kSuffixes) {
        if (const StTensorInfo* t = r.find_lm(prefix + suf)) return t;
        if (const StTensorInfo* t = r.find_exact(prefix + suf)) return t;
    }
    return nullptr;
}

const StTensorInfo* mtp_find_scale2_tensor(const M5SafetensorsReader& r, const std::string& prefix) {
    static const char* kSuffixes[] = {
        ".weight_scale_2", "_scale_2", ".scale_2"
    };
    for (const char* suf : kSuffixes) {
        if (const StTensorInfo* t = r.find_lm(prefix + suf)) return t;
        if (const StTensorInfo* t = r.find_exact(prefix + suf)) return t;
    }
    return nullptr;
}

/* Load one of MTP's 8 quantizable dense projections:
 * When eng->opts.dense_mode == M5_DENSE_FP8 and weight is BF16/F16/F32 with cols % 32 == 0,
 * quantize on GPU to M5_WEIGHT_MXFP8 using exact power-of-2 F32 *.qscale_weight
 * (e8m0 = (float_bits(s) >> 23) & 0xFF, q = round_e4m3(clamp(W / s, -448, 448))).
 * Otherwise preserve checkpoint format via eng->load_linear(..., allow_nvfp4_quant=false). */
bool mtp_load_dense_linear(M5Engine* eng,
                           M5MtpModule* mtp,
                           const M5SafetensorsReader& r,
                           const std::string& prefix,
                           uint32_t expected_rows,
                           uint32_t expected_cols,
                           M5LinearWeight& out) {
    const StTensorInfo* w_info = r.find_lm(prefix + ".weight");
    if (!w_info) w_info = r.find_exact(prefix + ".weight");
    if (!w_info) return false;

    const bool can_quant_mxfp8 =
        (eng->opts.dense_mode == M5_DENSE_FP8) &&
        ((expected_cols % 32u) == 0u) &&
        (w_info->dtype == StDtype::BF16 || w_info->dtype == StDtype::F16 || w_info->dtype == StDtype::F32);

    if (!can_quant_mxfp8) {
        if (!eng->load_linear(r, prefix, expected_rows, expected_cols, false, out)) return false;
        if (out.format != M5_WEIGHT_BF16) mtp->dense_format = out.format;
        return true;
    }

    const size_t total_elems = (size_t)expected_rows * expected_cols;
    if (w_info->numel() != total_elems) return false;

    const uint32_t n_blocks     = expected_cols >> 5;
    const size_t   total_blocks = (size_t)expected_rows * n_blocks;

    __nv_bfloat16* d_bf16   = nullptr;
    float*         d_qs_f32 = nullptr;
    uint8_t*       d_qs_u8  = nullptr;

    auto cleanup_tmp = [&]() {
        if (d_bf16)   cudaFree(d_bf16);
        if (d_qs_f32) cudaFree(d_qs_f32);
        if (d_qs_u8)  cudaFree(d_qs_u8);
    };

    if (cudaMalloc(&d_bf16, total_elems * sizeof(__nv_bfloat16)) != cudaSuccess) {
        cleanup_tmp();
        return false;
    }
    if (w_info->dtype == StDtype::BF16) {
        if (cudaMemcpy(d_bf16, r.data_ptr(w_info), total_elems * sizeof(__nv_bfloat16),
                       cudaMemcpyHostToDevice) != cudaSuccess) {
            cleanup_tmp();
            return false;
        }
    } else {
        std::vector<uint16_t> h_bf16;
        if (!r.read_as_bf16_u16(w_info, h_bf16) || h_bf16.size() != total_elems ||
            cudaMemcpy(d_bf16, h_bf16.data(), total_elems * sizeof(uint16_t),
                       cudaMemcpyHostToDevice) != cudaSuccess) {
            cleanup_tmp();
            return false;
        }
    }

    const StTensorInfo* s_info = r.find_lm(prefix + ".qscale_weight");
    if (!s_info) s_info = r.find_exact(prefix + ".qscale_weight");

    uint32_t scale_mode = 0u; /* 0 = dynamic block-32 fallback */
    if (s_info != nullptr) {
        const size_t s_numel = s_info->numel();
        if (s_info->dtype == StDtype::U8 && s_numel == total_blocks) {
            scale_mode = 4u;
            if (cudaMalloc(&d_qs_u8, total_blocks) != cudaSuccess ||
                cudaMemcpy(d_qs_u8, r.data_ptr(s_info), total_blocks, cudaMemcpyHostToDevice) != cudaSuccess) {
                cleanup_tmp();
                return false;
            }
        } else if (s_numel == total_blocks || s_numel == (size_t)expected_rows || s_numel == 1u) {
            if (s_numel == total_blocks)             scale_mode = 1u;
            else if (s_numel == (size_t)expected_rows) scale_mode = 2u;
            else                                     scale_mode = 3u;

            if (cudaMalloc(&d_qs_f32, s_numel * sizeof(float)) != cudaSuccess) {
                cleanup_tmp();
                return false;
            }
            if (s_info->dtype == StDtype::F32) {
                if (cudaMemcpy(d_qs_f32, r.data_ptr(s_info), s_numel * sizeof(float),
                               cudaMemcpyHostToDevice) != cudaSuccess) {
                    cleanup_tmp();
                    return false;
                }
            } else {
                std::vector<float> h_sf;
                if (!r.read_as_f32(s_info, h_sf) || h_sf.size() != s_numel ||
                    cudaMemcpy(d_qs_f32, h_sf.data(), s_numel * sizeof(float),
                               cudaMemcpyHostToDevice) != cudaSuccess) {
                    cleanup_tmp();
                    return false;
                }
            }
        }
    }

    uint8_t* d_e4m3  = mtp->alloc_gpu<uint8_t>(total_elems);
    uint8_t* d_scale = mtp->alloc_gpu<uint8_t>(total_blocks);
    if (!d_e4m3 || !d_scale) {
        cleanup_tmp();
        return false;
    }

    const dim3 grid((n_blocks + 3u) / 4u, expected_rows);
    mtp_quantize_bf16_to_mxfp8_kernel<<<grid, 128u, 0, eng->stream>>>(
        d_bf16, d_qs_f32, d_qs_u8, d_e4m3, d_scale, expected_rows, n_blocks, scale_mode);
    const cudaError_t sync_err = cudaStreamSynchronize(eng->stream);
    cleanup_tmp();
    if (sync_err != cudaSuccess) return false;

    out = M5LinearWeight{};
    out.format = M5_WEIGHT_MXFP8;
    out.rows   = expected_rows;
    out.cols   = expected_cols;
    out.data   = d_e4m3;
    out.scale  = d_scale;
    mtp->dense_format = M5_WEIGHT_MXFP8;
    return true;
}

/* Load optional MTP DSA / SDSA Lightning Indexer tensors:
 *   Mistral-native (7 tensors):
 *     indexer.q_input_norm.{weight,bias} [H]
 *     indexer.k_norm.{weight,bias}       [D_idx]
 *     indexer.wq_b.weight (+qscale_weight) [H_idx * D_idx, H]  (MXFP8 in --dense-mode fp8)
 *     indexer.wk.weight                  [D_idx, H]            (BF16)
 *     indexer.weights_proj.weight        [H_idx, H]            (BF16)
 *   HF single-head SDSA fallback (2 tensors):
 *     indexer.q_proj.weight, indexer.k_proj.weight [D_idx, H]  (BF16)
 * Returns true if indexer was loaded cleanly OR omitted by checkpoint; false only on corrupt partial load. */
bool mtp_load_indexer(M5Engine* eng,
                      M5MtpModule* mtp,
                      const M5SafetensorsReader& r,
                      const std::string& attn_p) {
    const M5ModelConfig& c = eng->cfg;
    if (c.index_topk == 0u || eng->opts.disable_sdsa) {
        mtp->has_indexer = false;
        return true;
    }

    const uint32_t H = c.hidden_size;
    const std::string ip = attn_p + ".indexer";

    const StTensorInfo* wqb = r.find_lm(ip + ".wq_b.weight");
    const StTensorInfo* wk  = r.find_lm(ip + ".wk.weight");
    const StTensorInfo* wp  = r.find_lm(ip + ".weights_proj.weight");
    if (wqb && wk && wp) {
        uint32_t idx_dim   = c.index_head_dim;
        uint32_t idx_heads = c.index_num_heads;
        if (wk->shape.size() == 2u && wk->shape[0] > 0) idx_dim   = (uint32_t)wk->shape[0];
        if (wp->shape.size() == 2u && wp->shape[0] > 0) idx_heads = (uint32_t)wp->shape[0];
        if (idx_dim == 0u || idx_heads == 0u) return false;

        const StTensorInfo* qnw = r.find_lm(ip + ".q_input_norm.weight");
        const StTensorInfo* qnb = r.find_lm(ip + ".q_input_norm.bias");
        const StTensorInfo* knw = r.find_lm(ip + ".k_norm.weight");
        const StTensorInfo* knb = r.find_lm(ip + ".k_norm.bias");
        if (!qnw || !knw) return false;

        bool ok = eng->upload_bf16(r, qnw, mtp->idx_q_norm_w) &&
                  (!qnb || eng->upload_bf16(r, qnb, mtp->idx_q_norm_b)) &&
                  eng->upload_bf16(r, knw, mtp->idx_k_norm_w) &&
                  (!knb || eng->upload_bf16(r, knb, mtp->idx_k_norm_b)) &&
                  mtp_load_dense_linear(eng, mtp, r, ip + ".wq_b", idx_heads * idx_dim, H, mtp->idx_q_proj) &&
                  eng->load_linear(r, ip + ".wk", idx_dim, H, false, mtp->idx_k_proj) &&
                  eng->load_linear(r, ip + ".weights_proj", idx_heads, H, false, mtp->idx_w_proj);
        if (!ok) return false;

        mtp->has_indexer    = true;
        mtp->idx_multi_head = true;
        mtp->idx_n_heads    = idx_heads;
        mtp->idx_head_dim   = idx_dim;
        mtp->idx_topk       = c.index_topk;
        mtp->idx_norm_eps   = c.index_norm_eps;
        return true;
    }

    const StTensorInfo* qp = r.find_lm(ip + ".q_proj.weight");
    const StTensorInfo* kp = r.find_lm(ip + ".k_proj.weight");
    if (qp && kp) {
        uint32_t idx_dim = c.index_head_dim;
        if (kp->shape.size() == 2u && kp->shape[0] > 0) idx_dim = (uint32_t)kp->shape[0];
        if (idx_dim == 0u) return false;

        bool ok = eng->load_linear(r, ip + ".q_proj", idx_dim, H, false, mtp->idx_q_proj) &&
                  eng->load_linear(r, ip + ".k_proj", idx_dim, H, false, mtp->idx_k_proj);
        if (!ok) return false;

        mtp->has_indexer    = true;
        mtp->idx_multi_head = false;
        mtp->idx_n_heads    = 1u;
        mtp->idx_head_dim   = idx_dim;
        mtp->idx_topk       = c.index_topk;
        mtp->idx_norm_eps   = c.index_norm_eps;
        return true;
    }

    mtp->has_indexer = false;
    return true;
}

/* Fast offset-sorted, double-buffered pinned-staging loader for MTP's native per-expert packed FP4
 * routed experts (512 MXFP4 experts = 2,048 tensors, 1.594 GiB on Nano).
 * NEVER double-quantizes native MXFP4/NVFP4 experts. Falls back to eng->load_experts for
 * stacked or non-packed-FP4 synthetic checkpoints. */
bool mtp_load_experts_fast(M5Engine* eng,
                           M5MtpModule* mtp,
                           const M5SafetensorsReader& r,
                           const std::string& moe_prefix,
                           uint32_t n_exp,
                           uint32_t latent_dim,
                           uint32_t inter_dim,
                           M5ExpertWeights& out) {
    /* Stacked layout -> delegate directly to engine loader */
    if (r.find_lm(moe_prefix + ".experts.up_proj") ||
        r.find_lm(moe_prefix + ".experts.up_proj.weight")) {
        return eng->load_experts(r, moe_prefix, n_exp, latent_dim, inter_dim, out);
    }

    const bool has_hf_exp  = (r.find_lm(moe_prefix + ".experts.0.up_proj.weight") != nullptr);
    const bool has_mis_exp = !has_hf_exp && (r.find_lm(moe_prefix + ".experts.0.w1.weight") != nullptr);
    if (!has_hf_exp && !has_mis_exp) return false;

    const char* up_sfx = has_mis_exp ? ".w1" : ".up_proj";
    const char* dn_sfx = has_mis_exp ? ".w2" : ".down_proj";
    const StTensorInfo* pe0_up = r.find_lm(moe_prefix + ".experts.0" + up_sfx + ".weight");
    const size_t up_w_bytes = (size_t)inter_dim * (latent_dim / 2u);
    if (!pe0_up || pe0_up->dtype != StDtype::U8 || pe0_up->nbytes != up_w_bytes) {
        /* Non-packed-FP4 per-expert layout -> delegate to engine loader */
        return eng->load_experts(r, moe_prefix, n_exp, latent_dim, inter_dim, out);
    }

    const std::string ep0 = moe_prefix + ".experts.0";
    const StTensorInfo* s0_up  = mtp_find_scale_tensor(r, ep0 + up_sfx);
    const StTensorInfo* s2_up0 = mtp_find_scale2_tensor(r, ep0 + up_sfx);
    if (!s0_up || s0_up->dtype != StDtype::U8) return false;

    const bool is_nvfp4 = (s2_up0 != nullptr) ||
                          (s0_up->nbytes == (size_t)inter_dim * (latent_dim / 16u));
    const uint32_t blk = is_nvfp4 ? 16u : 32u;
    const size_t up_s_bytes = (size_t)inter_dim  * (latent_dim / blk);
    const size_t dn_w_bytes = (size_t)latent_dim * (inter_dim  / 2u);
    const size_t dn_s_bytes = (size_t)latent_dim * (inter_dim  / blk);
    const size_t est_bytes  = (size_t)n_exp * (up_w_bytes + up_s_bytes + dn_w_bytes + dn_s_bytes);
    const int exp_dev       = eng->pick_expert_device(est_bytes);

    uint8_t* d_up_pk = mtp->alloc_gpu_on_device<uint8_t>((size_t)n_exp * up_w_bytes, exp_dev);
    uint8_t* d_up_sc = mtp->alloc_gpu_on_device<uint8_t>((size_t)n_exp * up_s_bytes, exp_dev);
    uint8_t* d_dn_pk = mtp->alloc_gpu_on_device<uint8_t>((size_t)n_exp * dn_w_bytes, exp_dev);
    uint8_t* d_dn_sc = mtp->alloc_gpu_on_device<uint8_t>((size_t)n_exp * dn_s_bytes, exp_dev);
    if (!d_up_pk || !d_up_sc || !d_dn_pk || !d_dn_sc) return false;

    struct MtpCopyItem {
        uint32_t       shard_idx;
        size_t         file_off;
        const uint8_t* src;
        uint8_t*       dst;
        size_t         nbytes;
    };
    std::vector<MtpCopyItem> items;
    items.reserve((size_t)n_exp * 4u);

    std::vector<float> h_up_s2, h_dn_s2;
    if (is_nvfp4) {
        h_up_s2.assign(n_exp, 1.0f);
        h_dn_s2.assign(n_exp, 1.0f);
    }

    size_t max_item_bytes = 0u;
    size_t total_bytes    = 0u;
    for (uint32_t e = 0u; e < n_exp; ++e) {
        const std::string ep = moe_prefix + ".experts." + std::to_string(e);
        const StTensorInfo* uw = r.find_lm(ep + up_sfx + ".weight");
        const StTensorInfo* us = mtp_find_scale_tensor(r, ep + up_sfx);
        const StTensorInfo* dw = r.find_lm(ep + dn_sfx + ".weight");
        const StTensorInfo* ds = mtp_find_scale_tensor(r, ep + dn_sfx);
        if (!uw || !us || !dw || !ds ||
            uw->dtype != StDtype::U8 || us->dtype != StDtype::U8 ||
            dw->dtype != StDtype::U8 || ds->dtype != StDtype::U8 ||
            uw->nbytes != up_w_bytes || us->nbytes != up_s_bytes ||
            dw->nbytes != dn_w_bytes || ds->nbytes != dn_s_bytes) {
            return false;
        }
        items.push_back(MtpCopyItem{uw->shard_idx, uw->data_off, r.data_ptr(uw), d_up_pk + (size_t)e * up_w_bytes, up_w_bytes});
        items.push_back(MtpCopyItem{us->shard_idx, us->data_off, r.data_ptr(us), d_up_sc + (size_t)e * up_s_bytes, up_s_bytes});
        items.push_back(MtpCopyItem{dw->shard_idx, dw->data_off, r.data_ptr(dw), d_dn_pk + (size_t)e * dn_w_bytes, dn_w_bytes});
        items.push_back(MtpCopyItem{ds->shard_idx, ds->data_off, r.data_ptr(ds), d_dn_sc + (size_t)e * dn_s_bytes, dn_s_bytes});
        max_item_bytes = std::max(max_item_bytes, std::max(std::max(up_w_bytes, up_s_bytes), std::max(dn_w_bytes, dn_s_bytes)));
        total_bytes   += up_w_bytes + up_s_bytes + dn_w_bytes + dn_s_bytes;

        if (is_nvfp4) {
            std::vector<float> tmp;
            if (const StTensorInfo* s2 = mtp_find_scale2_tensor(r, ep + up_sfx)) {
                if (r.read_as_f32(s2, tmp) && !tmp.empty()) h_up_s2[e] = tmp[0];
            }
            if (const StTensorInfo* s2 = mtp_find_scale2_tensor(r, ep + dn_sfx)) {
                if (r.read_as_f32(s2, tmp) && !tmp.empty()) h_dn_s2[e] = tmp[0];
            }
        }
    }

    /* Sort all 4 * n_exp (2,048) transfers by (shard_idx, file_off) for sequential disk/mmap reads. */
    std::sort(items.begin(), items.end(), [](const MtpCopyItem& a, const MtpCopyItem& b) {
        if (a.shard_idx != b.shard_idx) return a.shard_idx < b.shard_idx;
        return a.file_off < b.file_off;
    });

    cudaStream_t st = eng->stream;
    const size_t stage_cap = std::max(max_item_bytes, std::min<size_t>(16ull << 20, total_bytes));
    uint8_t* h_stage[2] = {nullptr, nullptr};
    cudaEvent_t ev[2]   = {nullptr, nullptr};
    bool pinned_ok = (stage_cap > 0u) &&
                     (cudaHostAlloc(&h_stage[0], stage_cap, cudaHostAllocDefault) == cudaSuccess) &&
                     (cudaHostAlloc(&h_stage[1], stage_cap, cudaHostAllocDefault) == cudaSuccess) &&
                     (cudaEventCreateWithFlags(&ev[0], cudaEventDisableTiming) == cudaSuccess) &&
                     (cudaEventCreateWithFlags(&ev[1], cudaEventDisableTiming) == cudaSuccess);

    bool copy_ok = true;
    if (pinned_ok) {
        struct StageChunk {
            size_t   stage_off;
            uint8_t* dst;
            size_t   nbytes;
        };
        std::vector<StageChunk> chunks[2];
        bool in_flight[2] = {false, false};
        uint32_t cur = 0u;
        size_t used  = 0u;

        auto flush_buf = [&](uint32_t b) -> bool {
            for (const StageChunk& ch : chunks[b]) {
                if (cudaMemcpyAsync(ch.dst, h_stage[b] + ch.stage_off, ch.nbytes,
                                    cudaMemcpyDefault, st) != cudaSuccess) {
                    return false;
                }
            }
            if (!chunks[b].empty()) {
                if (cudaEventRecord(ev[b], st) != cudaSuccess) return false;
                in_flight[b] = true;
                chunks[b].clear();
            }
            return true;
        };

        for (const MtpCopyItem& it : items) {
            if (used + it.nbytes > stage_cap) {
                if (!flush_buf(cur)) { copy_ok = false; break; }
                cur ^= 1u;
                used = 0u;
                if (in_flight[cur]) {
                    if (cudaEventSynchronize(ev[cur]) != cudaSuccess) { copy_ok = false; break; }
                    in_flight[cur] = false;
                }
            }
            std::memcpy(h_stage[cur] + used, it.src, it.nbytes);
            if (!chunks[cur].empty() &&
                chunks[cur].back().dst + chunks[cur].back().nbytes == it.dst &&
                chunks[cur].back().stage_off + chunks[cur].back().nbytes == used) {
                chunks[cur].back().nbytes += it.nbytes;
            } else {
                chunks[cur].push_back(StageChunk{used, it.dst, it.nbytes});
            }
            used += it.nbytes;
        }
        if (copy_ok && !flush_buf(cur)) copy_ok = false;
        if (cudaStreamSynchronize(st) != cudaSuccess) copy_ok = false;
    } else {
        /* Fallback if host pinned allocation fails: still use offset-sorted async copies */
        for (const MtpCopyItem& it : items) {
            if (cudaMemcpyAsync(it.dst, it.src, it.nbytes, cudaMemcpyDefault, st) != cudaSuccess) {
                copy_ok = false;
                break;
            }
        }
        if (cudaStreamSynchronize(st) != cudaSuccess) copy_ok = false;
    }

    if (ev[0])      cudaEventDestroy(ev[0]);
    if (ev[1])      cudaEventDestroy(ev[1]);
    if (h_stage[0]) cudaFreeHost(h_stage[0]);
    if (h_stage[1]) cudaFreeHost(h_stage[1]);
    if (!copy_ok) return false;

    out = M5ExpertWeights{};
    out.format     = is_nvfp4 ? M5_WEIGHT_NVFP4 : M5_WEIGHT_MXFP4;
    out.n_experts  = n_exp;
    out.latent_dim = latent_dim;
    out.inter_dim  = inter_dim;
    out.up_data    = d_up_pk;
    out.up_scale   = d_up_sc;
    out.down_data  = d_dn_pk;
    out.down_scale = d_dn_sc;
    if (!is_nvfp4 && m5_sparse_fc2_enabled() &&
        (latent_dim & 63u) == 0u && (inter_dim & 63u) == 0u &&
        latent_dim > 0u && inter_dim > 0u) {
        uint8_t* d_dn_pk_col = mtp->alloc_gpu_on_device<uint8_t>((size_t)n_exp * dn_w_bytes, exp_dev);
        uint8_t* d_dn_sc_col = mtp->alloc_gpu_on_device<uint8_t>((size_t)n_exp * dn_s_bytes, exp_dev);
        if (d_dn_pk_col && d_dn_sc_col) {
            if (exp_dev != 0) cudaSetDevice(exp_dev);
            cudaStream_t tr_st = st;
            cudaStream_t peer_st = nullptr;
            if (exp_dev != 0 && cudaStreamCreateWithFlags(&peer_st, cudaStreamNonBlocking) == cudaSuccess) {
                tr_st = peer_st;
            }
            sparkles::m5::launch_m5_transpose_mxfp4_down_to_col(
                d_dn_pk, d_dn_sc, d_dn_pk_col, d_dn_sc_col,
                n_exp, latent_dim, inter_dim, tr_st);
            cudaStreamSynchronize(tr_st);
            if (peer_st) cudaStreamDestroy(peer_st);
            if (exp_dev != 0) cudaSetDevice(0);
            out.down_data      = d_dn_pk_col;
            out.down_scale     = d_dn_sc_col;
            out.down_col_major = true;
            mtp->free_gpu_if_owned(d_dn_pk);
            mtp->free_gpu_if_owned(d_dn_sc);
        } else {
            if (d_dn_pk_col) mtp->free_gpu_if_owned(d_dn_pk_col);
            if (d_dn_sc_col) mtp->free_gpu_if_owned(d_dn_sc_col);
        }
    }
    if (is_nvfp4) {
        float* d_us2 = mtp->alloc_gpu_on_device<float>(n_exp, exp_dev);
        float* d_ds2 = mtp->alloc_gpu_on_device<float>(n_exp, exp_dev);
        if (!d_us2 || !d_ds2 ||
            cudaMemcpy(d_us2, h_up_s2.data(), n_exp * sizeof(float), cudaMemcpyDefault) != cudaSuccess ||
            cudaMemcpy(d_ds2, h_dn_s2.data(), n_exp * sizeof(float), cudaMemcpyDefault) != cudaSuccess) {
            return false;
        }
        out.up_scale2   = d_us2;
        out.down_scale2 = d_ds2;
    }
    return true;
}

/* Load-time QKV weight fusion: merges separate wq [q_dim, H], wk [kv_dim, H], wv [kv_dim, H]
 * into ONE contiguous qkv_proj [q_dim + 2*kv_dim, H] when all 3 share MXFP8 or BF16 format.
 * Eliminates 2 under-occupied GEMV launches per draft step with zero extra VRAM. */
void mtp_try_fuse_qkv(M5MtpModule* mtp, cudaStream_t st) {
    if (!mtp || mtp->fused_qkv) return;
    const M5LinearWeight& q = mtp->q_proj;
    const M5LinearWeight& k = mtp->k_proj;
    const M5LinearWeight& v = mtp->v_proj;
    if (!q.data || !k.data || !v.data) return;
    if (q.format != k.format || q.format != v.format) return;
    if (q.cols != k.cols || q.cols != v.cols || q.cols == 0u) return;

    const uint32_t total_rows = q.rows + k.rows + v.rows;
    const uint32_t cols       = q.cols;

    if (q.format == M5_WEIGHT_MXFP8 && (cols % 32u) == 0u && q.scale && k.scale && v.scale) {
        const size_t q_db = (size_t)q.rows * cols;
        const size_t k_db = (size_t)k.rows * cols;
        const size_t v_db = (size_t)v.rows * cols;
        const uint32_t nblk = cols >> 5;
        const size_t q_sb = (size_t)q.rows * nblk;
        const size_t k_sb = (size_t)k.rows * nblk;
        const size_t v_sb = (size_t)v.rows * nblk;

        uint8_t* d_data  = mtp->alloc_gpu<uint8_t>((size_t)total_rows * cols);
        uint8_t* d_scale = mtp->alloc_gpu<uint8_t>((size_t)total_rows * nblk);
        if (!d_data || !d_scale) {
            mtp->free_gpu_if_owned(d_data);
            mtp->free_gpu_if_owned(d_scale);
            return;
        }
        bool ok =
            cudaMemcpyAsync(d_data,                 q.data,  q_db, cudaMemcpyDeviceToDevice, st) == cudaSuccess &&
            cudaMemcpyAsync(d_data + q_db,          k.data,  k_db, cudaMemcpyDeviceToDevice, st) == cudaSuccess &&
            cudaMemcpyAsync(d_data + q_db + k_db,   v.data,  v_db, cudaMemcpyDeviceToDevice, st) == cudaSuccess &&
            cudaMemcpyAsync(d_scale,                q.scale, q_sb, cudaMemcpyDeviceToDevice, st) == cudaSuccess &&
            cudaMemcpyAsync(d_scale + q_sb,         k.scale, k_sb, cudaMemcpyDeviceToDevice, st) == cudaSuccess &&
            cudaMemcpyAsync(d_scale + q_sb + k_sb,  v.scale, v_sb, cudaMemcpyDeviceToDevice, st) == cudaSuccess &&
            cudaStreamSynchronize(st) == cudaSuccess;
        if (!ok) {
            mtp->free_gpu_if_owned(d_data);
            mtp->free_gpu_if_owned(d_scale);
            return;
        }
        const void* old_qd = q.data;  const void* old_qs = q.scale;
        const void* old_kd = k.data;  const void* old_ks = k.scale;
        const void* old_vd = v.data;  const void* old_vs = v.scale;

        mtp->qkv_proj        = M5LinearWeight{};
        mtp->qkv_proj.format = M5_WEIGHT_MXFP8;
        mtp->qkv_proj.rows   = total_rows;
        mtp->qkv_proj.cols   = cols;
        mtp->qkv_proj.data   = d_data;
        mtp->qkv_proj.scale  = d_scale;
        mtp->q_proj          = M5LinearWeight{};
        mtp->k_proj          = M5LinearWeight{};
        mtp->v_proj          = M5LinearWeight{};
        mtp->fused_qkv       = true;

        mtp->free_gpu_if_owned(old_qd); mtp->free_gpu_if_owned(old_qs);
        mtp->free_gpu_if_owned(old_kd); mtp->free_gpu_if_owned(old_ks);
        mtp->free_gpu_if_owned(old_vd); mtp->free_gpu_if_owned(old_vs);
    } else if (q.format == M5_WEIGHT_BF16) {
        const size_t q_db = (size_t)q.rows * cols * sizeof(__nv_bfloat16);
        const size_t k_db = (size_t)k.rows * cols * sizeof(__nv_bfloat16);
        const size_t v_db = (size_t)v.rows * cols * sizeof(__nv_bfloat16);
        __nv_bfloat16* d_data = mtp->alloc_gpu<__nv_bfloat16>((size_t)total_rows * cols);
        if (!d_data) return;
        uint8_t* dst_b = reinterpret_cast<uint8_t*>(d_data);
        bool ok =
            cudaMemcpyAsync(dst_b,                q.data, q_db, cudaMemcpyDeviceToDevice, st) == cudaSuccess &&
            cudaMemcpyAsync(dst_b + q_db,         k.data, k_db, cudaMemcpyDeviceToDevice, st) == cudaSuccess &&
            cudaMemcpyAsync(dst_b + q_db + k_db,  v.data, v_db, cudaMemcpyDeviceToDevice, st) == cudaSuccess &&
            cudaStreamSynchronize(st) == cudaSuccess;
        if (!ok) {
            mtp->free_gpu_if_owned(d_data);
            return;
        }
        const void* old_qd = q.data;
        const void* old_kd = k.data;
        const void* old_vd = v.data;

        mtp->qkv_proj        = M5LinearWeight{};
        mtp->qkv_proj.format = M5_WEIGHT_BF16;
        mtp->qkv_proj.rows   = total_rows;
        mtp->qkv_proj.cols   = cols;
        mtp->qkv_proj.data   = d_data;
        mtp->q_proj          = M5LinearWeight{};
        mtp->k_proj          = M5LinearWeight{};
        mtp->v_proj          = M5LinearWeight{};
        mtp->fused_qkv       = true;

        mtp->free_gpu_if_owned(old_qd);
        mtp->free_gpu_if_owned(old_kd);
        mtp->free_gpu_if_owned(old_vd);
    }
}

bool mtp_read_file_slice(const std::string& path, size_t max_tail_bytes, std::string& out) {
    out.clear();
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) return false;
    if (std::fseek(f, 0, SEEK_END) != 0) {
        std::fclose(f);
        return false;
    }
    const long fsz = std::ftell(f);
    if (fsz <= 0) {
        std::fclose(f);
        return false;
    }
    size_t to_read = (size_t)fsz;
    long offset = 0;
    if (max_tail_bytes > 0u && to_read > max_tail_bytes) {
        offset = fsz - (long)max_tail_bytes;
        to_read = max_tail_bytes;
    }
    if (std::fseek(f, offset, SEEK_SET) != 0) {
        std::fclose(f);
        return false;
    }
    out.resize(to_read);
    const size_t nread = std::fread(&out[0], 1u, to_read, f);
    std::fclose(f);
    out.resize(nread);
    return !out.empty();
}

bool mtp_parse_json_int_field(const std::string& text, const char* key, int32_t& out) {
    const std::string needle = std::string("\"") + key + "\"";
    size_t pos = text.find(needle);
    while (pos != std::string::npos) {
        size_t i = pos + needle.size();
        while (i < text.size() && (text[i] == ' ' || text[i] == '\t' || text[i] == '\r' || text[i] == '\n')) ++i;
        if (i < text.size() && text[i] == ':') {
            ++i;
            while (i < text.size() && (text[i] == ' ' || text[i] == '\t' || text[i] == '\r' || text[i] == '\n')) ++i;
            if (i < text.size() && text[i] == '[') {
                ++i;
                while (i < text.size() && (text[i] == ' ' || text[i] == '\t' || text[i] == '\r' || text[i] == '\n')) ++i;
            }
            if (i < text.size() && ((text[i] >= '0' && text[i] <= '9') || text[i] == '-')) {
                char* endp = nullptr;
                const long v = std::strtol(text.c_str() + i, &endp, 10);
                if (endp != text.c_str() + i) {
                    out = (int32_t)v;
                    return true;
                }
            }
        }
        pos = text.find(needle, pos + needle.size());
    }
    return false;
}

int32_t mtp_resolve_eos_token_id(const char* model_dir, uint32_t vocab_size) {
    if (model_dir && *model_dir) {
        const std::string dir(model_dir);
        std::string txt;
        int32_t val = -1;

        /* 1. HF config.json / Mistral params.json explicit eos_token_id */
        if (mtp_read_file_slice(dir + "/config.json", 0u, txt) &&
            mtp_parse_json_int_field(txt, "eos_token_id", val) &&
            val >= 0 && (uint32_t)val < vocab_size) {
            return val;
        }
        if (mtp_read_file_slice(dir + "/params.json", 0u, txt) &&
            mtp_parse_json_int_field(txt, "eos_token_id", val) &&
            val >= 0 && (uint32_t)val < vocab_size) {
            return val;
        }

        /* 2. Mistral Tekken tekken.json special_tokens entry for "</s>" */
        auto probe_tekken = [&](const std::string& t) -> int32_t {
            const size_t st_pos = t.find("\"special_tokens\"");
            if (st_pos == std::string::npos) return -1;
            const size_t eos_pos = t.find("\"</s>\"", st_pos);
            if (eos_pos == std::string::npos) return -1;
            const size_t ob = t.rfind('{', eos_pos);
            const size_t cb = t.find('}', eos_pos);
            if (ob == std::string::npos || cb == std::string::npos || ob < st_pos || cb <= ob) return -1;
            int32_t rank = -1;
            if (mtp_parse_json_int_field(t.substr(ob, cb - ob + 1u), "rank", rank) &&
                rank >= 0 && (uint32_t)rank < vocab_size) {
                return rank;
            }
            return -1;
        };
        if (mtp_read_file_slice(dir + "/tekken.json", 512u * 1024u, txt)) {
            int32_t r = probe_tekken(txt);
            if (r >= 0) return r;
            if (txt.find("\"special_tokens\"") == std::string::npos &&
                mtp_read_file_slice(dir + "/tekken.json", 0u, txt)) {
                r = probe_tekken(txt);
                if (r >= 0) return r;
            }
        }

        /* 3. tokenizer_config.json explicit eos_token_id */
        if (mtp_read_file_slice(dir + "/tokenizer_config.json", 0u, txt) &&
            mtp_parse_json_int_field(txt, "eos_token_id", val) &&
            val >= 0 && (uint32_t)val < vocab_size) {
            return val;
        }
    }
    /* Canonical Tekken </s> = 2 fallback */
    return (vocab_size > 2u) ? 2 : -1;
}

} /* anonymous namespace */

/* ============================================================================
 * Public Wave 2 MTP Lifecycle & Speculative API
 * ============================================================================ */

M5MtpModule* m5_mtp_create_from_engine(M5Engine* eng,
                                       const char* model_dir,
                                       uint32_t max_depth,
                                       bool adaptive) {
    if (!eng || !model_dir || max_depth == 0u) return nullptr;

    M5SafetensorsReader reader;
    std::string err;
    if (!reader.open(model_dir, err)) return nullptr;

    /* Probe for MTP weights under HF (`mtp.layers.0.*`, `mtp.0.*`) or Mistral-native (`mtp_linear.*`, `mtp_layers.0.*`) */
    bool is_mistral_native = false;
    std::string mp = "mtp.layers.0";
    if (!reader.find_lm(mp + ".eh_proj.weight")) {
        mp = "mtp.0";
        if (!reader.find_lm(mp + ".eh_proj.weight")) {
            if (reader.find_lm("mtp_linear.weight") && reader.find_lm("mtp_layers.0.attention_norm.weight")) {
                is_mistral_native = true;
            } else {
                return nullptr; /* Checkpoint has no MTP weights */
            }
        }
    }

    M5MtpModule* mtp = new M5MtpModule();
    const M5ModelConfig& c = eng->cfg;
    mtp->max_depth           = std::min(max_depth, M5_MTP_MAX_DEPTH);
    mtp->allocated_max_depth = mtp->max_depth;
    mtp->adaptive            = adaptive;
    mtp->disable_shortcut = c.moe_shortcut_disable_mtp;
    mtp->max_batch        = eng->opts.max_batch;
    mtp->max_ctx          = eng->opts.max_ctx;
    mtp->hidden_size      = c.hidden_size;
    mtp->num_heads        = c.num_attention_heads;
    mtp->head_dim         = c.head_dim;
    mtp->vocab_size       = c.vocab_size;
    mtp->eos_token_id     = mtp_resolve_eos_token_id(model_dir, c.vocab_size);
    mtp->rms_eps          = c.rms_norm_eps;
    mtp->act_clamp        = c.activation_clamp_value;

    const uint32_t H = c.hidden_size;
    const uint32_t q_dim  = c.num_attention_heads * c.head_dim;
    const uint32_t kv_dim = c.num_key_value_heads * c.head_dim;

    bool ok = false;
    if (is_mistral_native) {
        const std::string bp     = "mtp_layers.0";
        const std::string attn_p = bp + ".attention";
        ok = eng->upload_bf16(reader, reader.find_lm("mtp_norm_e.weight"), mtp->enorm_w) &&
             eng->upload_bf16(reader, reader.find_lm("mtp_norm_h.weight"), mtp->hnorm_w) &&
             mtp_load_dense_linear(eng, mtp, reader, "mtp_linear", H, 2u * H, mtp->eh_proj) &&
             eng->upload_bf16(reader, reader.find_lm("mtp_norm.weight"), mtp->final_ln_w) &&
             eng->upload_bf16(reader, reader.find_lm(bp + ".attention_norm.weight"), mtp->input_ln_w);
        if (ok) {
            mtp->fused_qkv = false;
            ok = mtp_load_dense_linear(eng, mtp, reader, attn_p + ".wq", q_dim, H, mtp->q_proj) &&
                 mtp_load_dense_linear(eng, mtp, reader, attn_p + ".wk", kv_dim, H, mtp->k_proj) &&
                 mtp_load_dense_linear(eng, mtp, reader, attn_p + ".wv", kv_dim, H, mtp->v_proj) &&
                 mtp_load_dense_linear(eng, mtp, reader, attn_p + ".wo", H, q_dim, mtp->o_proj) &&
                 mtp_load_indexer(eng, mtp, reader, attn_p);
        }
        if (ok) {
            ok = eng->upload_bf16(reader, reader.find_lm(bp + ".ffn_norm.weight"), mtp->pre_moe_ln_w);
            if (!mtp->disable_shortcut) {
                if (!eng->upload_bf16(reader, reader.find_lm(bp + ".shortcut_moe_pre_norm.weight"),
                                      mtp->shortcut_input_ln_w)) {
                    mtp->disable_shortcut = true;
                }
            }
            const StTensorInfo* gw = reader.find_lm(bp + ".gate.weight");
            if (!gw) ok = false;
            else if (gw->dtype == StDtype::F32) ok = ok && eng->upload_f32(reader, gw, mtp->gate_w_fp32);
            else                                ok = ok && eng->upload_bf16(reader, gw, mtp->gate_w_bf16);
            if (const StTensorInfo* eb = reader.find_lm(bp + ".router_biases")) {
                eng->upload_f32(reader, eb, mtp->e_score_bias);
            }
            ok = ok &&
                 eng->load_linear(reader, bp + ".routed_expert_down_proj", c.moe_latent_size, H, false, mtp->fc1_latent_proj) &&
                 mtp_load_experts_fast(eng, mtp, reader, bp, c.n_routed_experts, c.moe_latent_size, c.moe_intermediate_size, mtp->experts) &&
                 eng->load_linear(reader, bp + ".routed_expert_up_proj", H, c.moe_latent_size, false, mtp->fc2_latent_proj) &&
                 mtp_load_dense_linear(eng, mtp, reader, bp + ".shared_experts.w1", c.shared_intermediate_size, H, mtp->shared_up_proj) &&
                 mtp_load_dense_linear(eng, mtp, reader, bp + ".shared_experts.w2", H, c.shared_intermediate_size, mtp->shared_down_proj);
            if (const StTensorInfo* f2n = reader.find_lm(bp + ".routed_expert_norm.weight")) {
                eng->upload_bf16(reader, f2n, mtp->fc2_norm_w);
            }
        }
    } else {
        /* Load HF MTP weights using engine helpers (allocations tracked in eng/mtp gpu_allocs) */
        const std::string bp = mp + ".block";
        const std::string attn_p = reader.find_lm(bp + ".mixer.o_proj.weight") ? (bp + ".mixer") : (bp + ".self_attn");
        const std::string moe_p  = bp + ".moe";

        ok = eng->upload_bf16(reader, reader.find_lm(mp + ".enorm.weight"), mtp->enorm_w) &&
             eng->upload_bf16(reader, reader.find_lm(mp + ".hnorm.weight"), mtp->hnorm_w) &&
             mtp_load_dense_linear(eng, mtp, reader, mp + ".eh_proj", H, 2u * H, mtp->eh_proj) &&
             eng->upload_bf16(reader, reader.find_lm(mp + ".final_layernorm.weight"), mtp->final_ln_w) &&
             eng->upload_bf16(reader, reader.find_lm(bp + ".input_layernorm.weight"), mtp->input_ln_w);

        if (ok) {
            if (reader.find_lm(attn_p + ".qkv_proj.weight")) {
                mtp->fused_qkv = true;
                ok = mtp_load_dense_linear(eng, mtp, reader, attn_p + ".qkv_proj", q_dim + 2u * kv_dim, H, mtp->qkv_proj);
            } else {
                mtp->fused_qkv = false;
                ok = mtp_load_dense_linear(eng, mtp, reader, attn_p + ".q_proj", q_dim, H, mtp->q_proj) &&
                     mtp_load_dense_linear(eng, mtp, reader, attn_p + ".k_proj", kv_dim, H, mtp->k_proj) &&
                     mtp_load_dense_linear(eng, mtp, reader, attn_p + ".v_proj", kv_dim, H, mtp->v_proj);
            }
            ok = ok &&
                 mtp_load_dense_linear(eng, mtp, reader, attn_p + ".o_proj", H, q_dim, mtp->o_proj) &&
                 mtp_load_indexer(eng, mtp, reader, attn_p);
        }

        if (ok) {
            const StTensorInfo* pmln = reader.find_lm(bp + ".pre_moe_layernorm.weight");
            if (!pmln) pmln = reader.find_lm(bp + ".post_attention_layernorm.weight");
            ok = eng->upload_bf16(reader, pmln, mtp->pre_moe_ln_w);
            if (!mtp->disable_shortcut) {
                if (!eng->upload_bf16(reader, reader.find_lm(bp + ".shortcut_input_layernorm.weight"),
                                      mtp->shortcut_input_ln_w)) {
                    mtp->shortcut_input_ln_w = mtp->input_ln_w;
                }
            }
            const StTensorInfo* gw = reader.find_lm(moe_p + ".gate.weight");
            if (!gw) ok = false;
            else if (gw->dtype == StDtype::F32) ok = ok && eng->upload_f32(reader, gw, mtp->gate_w_fp32);
            else                                ok = ok && eng->upload_bf16(reader, gw, mtp->gate_w_bf16);
            if (const StTensorInfo* eb = reader.find_lm(moe_p + ".gate.e_score_correction_bias")) {
                eng->upload_f32(reader, eb, mtp->e_score_bias);
            }
            ok = ok &&
                 eng->load_linear(reader, moe_p + ".fc1_latent_proj", c.moe_latent_size, H, false, mtp->fc1_latent_proj) &&
                 mtp_load_experts_fast(eng, mtp, reader, moe_p, c.n_routed_experts, c.moe_latent_size, c.moe_intermediate_size, mtp->experts) &&
                 eng->load_linear(reader, moe_p + ".fc2_latent_proj", H, c.moe_latent_size, false, mtp->fc2_latent_proj) &&
                 mtp_load_dense_linear(eng, mtp, reader, moe_p + ".shared_experts.up_proj", c.shared_intermediate_size, H, mtp->shared_up_proj) &&
                 mtp_load_dense_linear(eng, mtp, reader, moe_p + ".shared_experts.down_proj", H, c.shared_intermediate_size, mtp->shared_down_proj);
            if (const StTensorInfo* f2n = reader.find_lm(moe_p + ".fc2_norm.weight")) {
                eng->upload_bf16(reader, f2n, mtp->fc2_norm_w);
            }
            if (const StTensorInfo* spn = reader.find_lm(bp + ".shortcut_post_norm.weight")) {
                eng->upload_bf16(reader, spn, mtp->shortcut_post_norm_w);
            }
        }
    }

    if (!ok) {
        std::fprintf(stderr, "[m5_mtp] warning: incomplete MTP weights in %s, disabling MTP\n", model_dir);
        m5_mtp_destroy(mtp);
        return nullptr;
    }

    /* Fuse separate wq/wk/wv projections into ONE qkv_proj for zero-copy single-GEMV QKV! */
    mtp->stream = eng->stream;
    mtp_try_fuse_qkv(mtp, eng->stream);

    /* Wave 11 Track 11C: On-GPU NVFP4 quantization of MTP's 1-layer dense body weights.
     * Reuses the exact block-16 NVFP4 quantizer from Track 10A and frees the original
     * MXFP8/BF16 MTP dense allocations (net negative VRAM!), while target trunk weights
     * stay 100% untouched (mathematically 100% lossless target verification!). */
    const uint32_t body_mask_req = mtp_nvfp4_body_mask_cfg();
    if (body_mask_req != 0u) {
        auto free_eng_gpu_if_owned = [&](const void* ptr, size_t bytes_hint) {
            if (!eng || !ptr) return;
            for (size_t i = 0u; i < eng->gpu_allocs.size(); ++i) {
                if (eng->gpu_allocs[i].ptr == ptr) {
                    if (eng->gpu_allocs[i].dev != 0) cudaSetDevice(eng->gpu_allocs[i].dev);
                    cudaFree(eng->gpu_allocs[i].ptr);
                    if (eng->gpu_allocs[i].dev != 0) cudaSetDevice(0);
                    if (eng->gpu_bytes >= bytes_hint) eng->gpu_bytes -= bytes_hint;
                    eng->gpu_allocs[i] = eng->gpu_allocs.back();
                    eng->gpu_allocs.pop_back();
                    return;
                }
            }
        };
        float* d_body_s2 = mtp->alloc_gpu<float>(1u);
        auto quantize_inplace = [&](M5LinearWeight& w) -> bool {
            if (!d_body_s2 || w.rows == 0u || w.cols == 0u || (w.cols & 31u) != 0u || w.data == nullptr) {
                return false;
            }
            if (w.format != M5_WEIGHT_MXFP8 && w.format != M5_WEIGHT_BF16) return false;
            if (w.format == M5_WEIGHT_MXFP8 && w.scale == nullptr) return false;

            const size_t packed_b = (size_t)w.rows * (w.cols >> 1);
            const size_t scale_b  = (size_t)w.rows * (w.cols >> 4);
            uint8_t* d_packed = mtp->alloc_gpu<uint8_t>(packed_b);
            uint8_t* d_scale  = mtp->alloc_gpu<uint8_t>(scale_b);
            if (!d_packed || !d_scale) {
                mtp->free_gpu_if_owned(d_packed);
                mtp->free_gpu_if_owned(d_scale);
                return false;
            }
            float host_s2 = 1.0f;
            if (!m5_mtp_quantize_lmhead_nvfp4(w, w.rows, d_packed, d_scale, d_body_s2, &host_s2, eng->stream)) {
                mtp->free_gpu_if_owned(d_packed);
                mtp->free_gpu_if_owned(d_scale);
                return false;
            }
            const void*    old_data   = w.data;
            const uint8_t* old_scale  = w.scale;
            const size_t   old_data_b = (w.format == M5_WEIGHT_BF16)
                                            ? ((size_t)w.rows * w.cols * sizeof(__nv_bfloat16))
                                            : ((size_t)w.rows * w.cols);
            const size_t   old_sc_b   = (w.format == M5_WEIGHT_MXFP8)
                                            ? ((size_t)w.rows * (w.cols >> 5))
                                            : 0u;
            w.format    = M5_WEIGHT_NVFP4;
            w.data      = d_packed;
            w.scale     = d_scale;
            w.scale_f32 = nullptr;
            w.scale2    = host_s2;

            mtp->free_gpu_if_owned(old_data);
            mtp->free_gpu_if_owned(old_scale);
            free_eng_gpu_if_owned(old_data, old_data_b);
            if (old_scale) free_eng_gpu_if_owned(old_scale, old_sc_b);
            return true;
        };

        uint32_t applied_mask = 0u;
        if (body_mask_req & MTP_NVFP4_BIT_SHARED) {
            const bool u_ok = quantize_inplace(mtp->shared_up_proj);
            const bool d_ok = quantize_inplace(mtp->shared_down_proj);
            if (u_ok || d_ok) applied_mask |= MTP_NVFP4_BIT_SHARED;
        }
        if (body_mask_req & MTP_NVFP4_BIT_OPROJ) {
            if (quantize_inplace(mtp->o_proj)) applied_mask |= MTP_NVFP4_BIT_OPROJ;
        }
        if (body_mask_req & MTP_NVFP4_BIT_QKV) {
            if (mtp->fused_qkv) {
                if (quantize_inplace(mtp->qkv_proj)) applied_mask |= MTP_NVFP4_BIT_QKV;
            } else {
                const bool q_ok = quantize_inplace(mtp->q_proj);
                const bool k_ok = quantize_inplace(mtp->k_proj);
                const bool v_ok = quantize_inplace(mtp->v_proj);
                if (q_ok || k_ok || v_ok) applied_mask |= MTP_NVFP4_BIT_QKV;
            }
        }
        if (body_mask_req & MTP_NVFP4_BIT_EH) {
            if (quantize_inplace(mtp->eh_proj)) applied_mask |= MTP_NVFP4_BIT_EH;
        }
        if (body_mask_req & MTP_NVFP4_BIT_LATENT) {
            const bool f1_ok = quantize_inplace(mtp->fc1_latent_proj);
            const bool f2_ok = quantize_inplace(mtp->fc2_latent_proj);
            if (f1_ok || f2_ok) applied_mask |= MTP_NVFP4_BIT_LATENT;
        }
        if ((body_mask_req & MTP_NVFP4_BIT_IDXQ) && mtp->has_indexer) {
            if (quantize_inplace(mtp->idx_q_proj)) applied_mask |= MTP_NVFP4_BIT_IDXQ;
        }
        mtp->free_gpu_if_owned(d_body_s2);
        mtp->nvfp4_body_mask = applied_mask;
        mtp->has_nvfp4_body  = (applied_mask != 0u);
    }

    /* Mistral-5 params.json sets mtp.dsa.fp8_indexer=true, mtp.dsa.fp8_kv_cache=false:
     * keep MTP's single KV layer in exact BF16 (0 acceptance regression; only 2 MiB at 2048t
     * with VmmSlab demand-paging!) while using Group-32 FP8 for the 4-head DSA Lightning Indexer. */
    mtp->kv_fp8  = false;
    mtp->idx_fp8 = eng->idx_fp8 && mtp->has_indexer && ((mtp->idx_head_dim % 32u) == 0u);

    /* Reserve zero-lcuda VmmSlab demand-paged KV & DSA Indexer caches (0 physical UMA bytes at boot!) */
    const bool demand_lazy = mtp_vmm_demand_mode_enabled();
    int cur_dev = 0;
    (void)cudaGetDevice(&cur_dev);
    auto reserve_vmm = [&](sparkles::VmmSlab& slab, size_t total_bytes) -> bool {
        if (total_bytes == 0u) return true;
        const size_t chunk_b = mtp_vmm_chunk_for_bytes(total_bytes);
        const size_t init_b  = demand_lazy ? 0u : total_bytes;
        return slab.reserve(total_bytes, chunk_b, init_b, cur_dev);
    };

    const size_t total_toks  = (size_t)mtp->max_batch * mtp->max_ctx;
    const size_t kv_bytes    = total_toks * c.head_dim * (mtp->kv_fp8 ? 1u : 2u);
    const size_t kv_sc_bytes = mtp->kv_fp8 ? (total_toks * (c.head_dim >> 5) * sizeof(float)) : 0u;
    if (!reserve_vmm(mtp->k_slab, kv_bytes) ||
        !reserve_vmm(mtp->v_slab, kv_bytes) ||
        !reserve_vmm(mtp->k_scale_slab, kv_sc_bytes) ||
        !reserve_vmm(mtp->v_scale_slab, kv_sc_bytes)) {
        std::fprintf(stderr, "[m5_mtp] VmmSlab::reserve failed for MTP KV cache\n");
        m5_mtp_destroy(mtp);
        return nullptr;
    }
    mtp->k_cache       = mtp->k_slab.data();
    mtp->v_cache       = mtp->v_slab.data();
    mtp->k_scale_cache = static_cast<float*>(mtp->k_scale_slab.data());
    mtp->v_scale_cache = static_cast<float*>(mtp->v_scale_slab.data());

    /* Allocate MTP scratch buffers (sized for max_batch_spec = min(max_batch, 8) batched MTP) */
    uint32_t max_bs = std::min(mtp->max_batch, M5MtpModule::MAX_BATCH_SPEC);
    if (const char* env_bs = std::getenv("SPARKLES_M5_BATCH_MTP_MAX_B")) {
        if (env_bs[0] != '\0') {
            const int v = std::atoi(env_bs);
            if (v >= 1 && (uint32_t)v < max_bs) max_bs = (uint32_t)v;
        }
    }
    mtp->max_batch_spec = std::max(1u, max_bs);
    const uint32_t S    = mtp->max_batch_spec;

    const uint32_t max_mid = std::max(c.num_experts_per_tok * c.moe_intermediate_size, c.shared_intermediate_size);
    mtp->slot_hidden     = mtp->alloc_gpu<__nv_bfloat16>((size_t)mtp->max_batch * H);
    mtp->d_tok_emb       = mtp->alloc_gpu<__nv_bfloat16>(H);
    mtp->d_eh_2h         = mtp->alloc_gpu<__nv_bfloat16>((size_t)S * 2u * H);
    mtp->d_h             = mtp->alloc_gpu<__nv_bfloat16>((size_t)S * H);
    mtp->d_h_out         = mtp->alloc_gpu<__nv_bfloat16>((size_t)S * H);
    mtp->d_h_alt         = mtp->alloc_gpu<__nv_bfloat16>((size_t)S * H);
    mtp->d_x_norm        = mtp->alloc_gpu<__nv_bfloat16>((size_t)S * H);
    mtp->d_qkv_buf       = mtp->alloc_gpu<__nv_bfloat16>((size_t)S * (q_dim + 2u * kv_dim));
    mtp->d_q             = mtp->alloc_gpu<__nv_bfloat16>((size_t)S * q_dim);
    mtp->d_k             = mtp->alloc_gpu<__nv_bfloat16>((size_t)S * kv_dim);
    mtp->d_v             = mtp->alloc_gpu<__nv_bfloat16>((size_t)S * kv_dim);
    mtp->d_attn_tmp      = mtp->alloc_gpu<__nv_bfloat16>((size_t)S * q_dim);
    mtp->d_attn_out      = mtp->alloc_gpu<__nv_bfloat16>((size_t)S * H);
    mtp->d_routed_in     = mtp->alloc_gpu<__nv_bfloat16>((size_t)S * H);
    mtp->d_shared_in     = mtp->alloc_gpu<__nv_bfloat16>((size_t)S * H);
    mtp->d_lat_in        = mtp->alloc_gpu<__nv_bfloat16>((size_t)S * c.moe_latent_size);
    mtp->d_lat_out       = mtp->alloc_gpu<__nv_bfloat16>((size_t)S * c.moe_latent_size);
    mtp->d_moe_mid       = mtp->alloc_gpu<__nv_bfloat16>((size_t)S * max_mid);
    mtp->d_moe_acc       = mtp->alloc_gpu<float>((size_t)S * c.moe_latent_size);
    mtp->d_moe_out       = mtp->alloc_gpu<__nv_bfloat16>((size_t)S * H);
    mtp->d_topk_ids      = mtp->alloc_gpu<int32_t>((size_t)S * c.num_experts_per_tok);
    mtp->d_topk_w        = mtp->alloc_gpu<float>((size_t)S * c.num_experts_per_tok);
    mtp->d_draft_logits  = mtp->alloc_gpu<float>((size_t)S * c.vocab_size);
    mtp->d_tok_scalar    = mtp->alloc_gpu<int32_t>(1u);
    mtp->d_draft_seq     = mtp->alloc_gpu<int32_t>(M5_SUFFIX_BIGJUMP_MAX_K);
    const uint32_t greedy_sp_n     = std::max<uint32_t>(8u, S * 4u);
    const size_t   stoch_rows      = std::max<size_t>((size_t)S * 4u, (size_t)(M5_MTP_MAX_DEPTH + 1u));
    const size_t   stoch_out_elems = std::max<size_t>((size_t)S * 8u, 16u);
    mtp->d_greedy_sp     = mtp->alloc_gpu<M5SamplingParams>(greedy_sp_n);
    mtp->d_stoch_sp      = mtp->alloc_gpu<M5SamplingParams>(1u);
    mtp->d_draft_sps     = mtp->alloc_gpu<M5SamplingParams>(M5_MTP_MAX_DEPTH + 1u);
    mtp->d_verify_toks   = mtp->alloc_gpu<int32_t>(M5_SUFFIX_BIGJUMP_MAX_K);
    mtp->d_draft_probs   = mtp->alloc_gpu<float>(stoch_rows * c.vocab_size);
    mtp->d_target_probs  = mtp->alloc_gpu<float>(c.vocab_size);
    mtp->d_res_probs     = mtp->alloc_gpu<float>((size_t)S * c.vocab_size);
    mtp->d_res_sum       = mtp->alloc_gpu<float>(1u);
    const uint32_t seen_words = (c.vocab_size + 31u) / 32u;
    mtp->d_draft_seen    = mtp->alloc_gpu<uint32_t>((size_t)S * seen_words);
    mtp->d_h_seed             = mtp->alloc_gpu<__nv_bfloat16>(H);
    mtp->d_mtp_meta           = mtp->alloc_gpu<uint32_t>(4u);
    mtp->d_target_probs_batch = mtp->alloc_gpu<float>(stoch_rows * c.vocab_size);
    mtp->d_blk_max            = mtp->alloc_gpu<float>(stoch_rows * M5MtpModule::STOCH_GRID);
    mtp->d_blk_argmax         = mtp->alloc_gpu<int32_t>(stoch_rows * M5MtpModule::STOCH_GRID);
    mtp->d_blk_sum            = mtp->alloc_gpu<float>(stoch_rows * M5MtpModule::STOCH_GRID);
    mtp->d_draft_invZ         = mtp->alloc_gpu<float>(stoch_rows);
    mtp->d_draft_argmax       = mtp->alloc_gpu<int32_t>(stoch_rows);
    mtp->d_target_invZ        = mtp->alloc_gpu<float>(stoch_rows);
    mtp->d_target_argmax      = mtp->alloc_gpu<int32_t>(stoch_rows);
    mtp->d_res_blk_sum        = mtp->alloc_gpu<float>((size_t)S * M5MtpModule::STOCH_GRID);
    mtp->d_stoch_out          = mtp->alloc_gpu<int32_t>(stoch_out_elems);
    mtp->d_stoch_cand_v       = mtp->alloc_gpu<float>(stoch_rows * M5MtpModule::STOCH_CAND_CAP);
    mtp->d_stoch_cand_i       = mtp->alloc_gpu<int32_t>(stoch_rows * M5MtpModule::STOCH_CAND_CAP);
    mtp->d_stoch_cand_cnt     = mtp->alloc_gpu<uint32_t>(stoch_rows);
    mtp->d_stoch_cand_cnt2    = mtp->alloc_gpu<uint32_t>(stoch_rows);
    mtp->d_stoch_bin_cnt      = mtp->alloc_gpu<uint32_t>(stoch_rows * 32u);
    mtp->d_stoch_bin_sum      = mtp->alloc_gpu<float>(stoch_rows * 32u);
    mtp->d_stoch_row_ovf      = mtp->alloc_gpu<uint32_t>(stoch_rows);
    mtp->d_nvfp4_part_val     = mtp->alloc_gpu<float>((size_t)S * M5MtpModule::NVFP4_ARGMAX_MAX_PARTS);
    mtp->d_nvfp4_part_idx     = mtp->alloc_gpu<int32_t>((size_t)S * M5MtpModule::NVFP4_ARGMAX_MAX_PARTS);
    if (mtp->d_nvfp4_part_val) cudaMemset(mtp->d_nvfp4_part_val, 0, (size_t)S * M5MtpModule::NVFP4_ARGMAX_MAX_PARTS * sizeof(float));
    if (mtp->d_nvfp4_part_idx) cudaMemset(mtp->d_nvfp4_part_idx, 0, (size_t)S * M5MtpModule::NVFP4_ARGMAX_MAX_PARTS * sizeof(int32_t));

    /* Track 8C / Wave 22B: Packed batched MTP-3 metadata & staging buffers */
    constexpr uint32_t MB = M5MtpModule::MAX_BATCH_SPEC;
    mtp->d_batch_pre_pack    = mtp->alloc_gpu<uint32_t>(7u * MB);
    if (mtp->d_batch_pre_pack) {
        mtp->d_batch_meta       = mtp->d_batch_pre_pack + 0u * MB;
        mtp->d_batch_slot_ids   = mtp->d_batch_pre_pack + 2u * MB;
        mtp->d_batch_draft_toks = reinterpret_cast<int32_t*>(mtp->d_batch_pre_pack + 3u * MB);
    }
    mtp->d_batch_verify_seq  = mtp->alloc_gpu<int32_t>(4u * MB);
    mtp->d_batch_verify_toks = mtp->alloc_gpu<int32_t>(4u * MB);
    mtp->d_batch_draft_sps   = mtp->alloc_gpu<M5SamplingParams>(4u * MB);
    mtp->d_batch_verify_sps  = mtp->alloc_gpu<M5SamplingParams>(MB);
    mtp->d_batch_max_acc     = mtp->alloc_gpu<uint32_t>(MB);
    mtp->d_commit_pack       = mtp->alloc_gpu<uint32_t>(28u * MB);
    if (mtp->d_commit_pack) {
        mtp->d_rb_meta     = mtp->d_commit_pack + 0u * MB;
        mtp->d_acc_row_idx = mtp->d_commit_pack + 3u * MB;
        mtp->d_mark_pairs  = mtp->d_commit_pack + 4u * MB;
        mtp->d_ref_pack    = mtp->d_commit_pack + 12u * MB;
        mtp->d_ref_toks    = reinterpret_cast<int32_t*>(mtp->d_ref_pack + 0u * MB);
        mtp->d_ref_h_idx   = mtp->d_ref_pack + 4u * MB;
        mtp->d_ref_lanes   = mtp->d_ref_pack + 8u * MB;
        mtp->d_ref_rel_pos = mtp->d_ref_pack + 12u * MB;
    }

    auto alloc_pin_zero = [](auto*& ptr, size_t count) {
        using ElemT = std::remove_reference_t<decltype(*ptr)>;
        if (cudaMallocHost(&ptr, count * sizeof(ElemT)) != cudaSuccess) {
            cudaGetLastError();
            ptr = nullptr;
        } else {
            for (size_t i = 0u; i < count; ++i) ptr[i] = ElemT{};
        }
    };
    alloc_pin_zero(mtp->h_batch_pre_pack,    7u * MB);
    if (mtp->h_batch_pre_pack) {
        mtp->h_batch_meta       = mtp->h_batch_pre_pack + 0u * MB;
        mtp->h_batch_slot_ids   = mtp->h_batch_pre_pack + 2u * MB;
        mtp->h_batch_draft_toks = reinterpret_cast<int32_t*>(mtp->h_batch_pre_pack + 3u * MB);
    }
    alloc_pin_zero(mtp->h_batch_verify_seq,  4u * MB);
    alloc_pin_zero(mtp->h_batch_verify_toks, 4u * MB);
    alloc_pin_zero(mtp->h_batch_draft_sps,   4u * MB);
    alloc_pin_zero(mtp->h_batch_verify_sps,  MB);
    alloc_pin_zero(mtp->h_batch_max_acc,     MB);
    alloc_pin_zero(mtp->h_commit_pack,       28u * MB);
    if (mtp->h_commit_pack) {
        mtp->h_rb_meta     = mtp->h_commit_pack + 0u * MB;
        mtp->h_acc_row_idx = mtp->h_commit_pack + 3u * MB;
        mtp->h_mark_pairs  = mtp->h_commit_pack + 4u * MB;
        mtp->h_ref_pack    = mtp->h_commit_pack + 12u * MB;
        mtp->h_ref_toks    = reinterpret_cast<int32_t*>(mtp->h_ref_pack + 0u * MB);
        mtp->h_ref_h_idx   = mtp->h_ref_pack + 4u * MB;
        mtp->h_ref_lanes   = mtp->h_ref_pack + 8u * MB;
        mtp->h_ref_rel_pos = mtp->h_ref_pack + 12u * MB;
    }

    if (mtp->d_batch_pre_pack)    cudaMemset(mtp->d_batch_pre_pack,    0, 7u * MB * sizeof(uint32_t));
    if (mtp->d_batch_verify_seq)  cudaMemset(mtp->d_batch_verify_seq,  0, 4u * MB * sizeof(int32_t));
    if (mtp->d_batch_verify_toks) cudaMemset(mtp->d_batch_verify_toks, 0, 4u * MB * sizeof(int32_t));
    if (mtp->d_batch_max_acc)     cudaMemset(mtp->d_batch_max_acc,     0, MB * sizeof(uint32_t));
    if (mtp->d_commit_pack)       cudaMemset(mtp->d_commit_pack,       0, 28u * MB * sizeof(uint32_t));

    mtp->d_ar_toks            = mtp->alloc_gpu<int32_t>(mtp->max_batch);
    mtp->d_ar_slots           = mtp->alloc_gpu<uint32_t>(mtp->max_batch);
    mtp->d_ar_lanes           = mtp->alloc_gpu<uint32_t>(mtp->max_batch);
    mtp->d_ar_rel_pos         = mtp->alloc_gpu<uint32_t>(mtp->max_batch);
    if (cudaMallocHost(&mtp->h_ar_toks, (size_t)mtp->max_batch * sizeof(int32_t)) != cudaSuccess) {
        cudaGetLastError();
        mtp->h_ar_toks = nullptr;
    } else {
        std::memset(mtp->h_ar_toks, 0, (size_t)mtp->max_batch * sizeof(int32_t));
    }
    if (cudaMallocHost(&mtp->h_ar_slots, (size_t)mtp->max_batch * sizeof(uint32_t)) != cudaSuccess) {
        cudaGetLastError();
        mtp->h_ar_slots = nullptr;
    } else {
        std::memset(mtp->h_ar_slots, 0, (size_t)mtp->max_batch * sizeof(uint32_t));
    }
    if (cudaMallocHost(&mtp->h_ar_lanes, (size_t)mtp->max_batch * sizeof(uint32_t)) != cudaSuccess) {
        cudaGetLastError();
        mtp->h_ar_lanes = nullptr;
    } else {
        std::memset(mtp->h_ar_lanes, 0, (size_t)mtp->max_batch * sizeof(uint32_t));
    }
    if (cudaMallocHost(&mtp->h_ar_rel_pos, (size_t)mtp->max_batch * sizeof(uint32_t)) != cudaSuccess) {
        cudaGetLastError();
        mtp->h_ar_rel_pos = nullptr;
    } else {
        std::memset(mtp->h_ar_rel_pos, 0, (size_t)mtp->max_batch * sizeof(uint32_t));
    }
    if (mtp->d_ar_toks)    cudaMemset(mtp->d_ar_toks,    0, (size_t)mtp->max_batch * sizeof(int32_t));
    if (mtp->d_ar_slots)   cudaMemset(mtp->d_ar_slots,   0, (size_t)mtp->max_batch * sizeof(uint32_t));
    if (mtp->d_ar_lanes)   cudaMemset(mtp->d_ar_lanes,   0, (size_t)mtp->max_batch * sizeof(uint32_t));
    if (mtp->d_ar_rel_pos) cudaMemset(mtp->d_ar_rel_pos, 0, (size_t)mtp->max_batch * sizeof(uint32_t));
    if (cudaMallocHost(&mtp->h_mtp_meta, 4u * sizeof(uint32_t)) != cudaSuccess) {
        cudaGetLastError();
        mtp->h_mtp_meta = nullptr;
    } else {
        std::memset(mtp->h_mtp_meta, 0, 4u * sizeof(uint32_t));
    }
    if (cudaMallocHost(&mtp->h_draft_seq, M5_SUFFIX_BIGJUMP_MAX_K * sizeof(int32_t)) != cudaSuccess) {
        cudaGetLastError();
        mtp->h_draft_seq = nullptr;
    } else {
        std::memset(mtp->h_draft_seq, 0, M5_SUFFIX_BIGJUMP_MAX_K * sizeof(int32_t));
    }
    if (cudaMallocHost(&mtp->h_verify_toks, M5_SUFFIX_BIGJUMP_MAX_K * sizeof(int32_t)) != cudaSuccess) {
        cudaGetLastError();
        mtp->h_verify_toks = nullptr;
    } else {
        std::memset(mtp->h_verify_toks, 0, M5_SUFFIX_BIGJUMP_MAX_K * sizeof(int32_t));
    }
    if (cudaMallocHost(&mtp->h_draft_sps, (M5_MTP_MAX_DEPTH + 1u) * sizeof(M5SamplingParams)) != cudaSuccess) {
        cudaGetLastError();
        mtp->h_draft_sps = nullptr;
    } else {
        for (uint32_t i = 0u; i < (M5_MTP_MAX_DEPTH + 1u); ++i) mtp->h_draft_sps[i] = M5SamplingParams{};
    }
    if (cudaMallocHost(&mtp->h_stoch_out, stoch_out_elems * sizeof(int32_t)) != cudaSuccess) {
        cudaGetLastError();
        mtp->h_stoch_out = nullptr;
    } else {
        std::memset(mtp->h_stoch_out, 0, stoch_out_elems * sizeof(int32_t));
    }

    if (mtp->d_target_probs_batch) {
        cudaMemset(mtp->d_target_probs_batch, 0, stoch_rows * c.vocab_size * sizeof(float));
    }
    if (mtp->d_blk_max)       cudaMemset(mtp->d_blk_max,       0, stoch_rows * M5MtpModule::STOCH_GRID * sizeof(float));
    if (mtp->d_blk_argmax)    cudaMemset(mtp->d_blk_argmax,    0, stoch_rows * M5MtpModule::STOCH_GRID * sizeof(int32_t));
    if (mtp->d_blk_sum)       cudaMemset(mtp->d_blk_sum,       0, stoch_rows * M5MtpModule::STOCH_GRID * sizeof(float));
    if (mtp->d_draft_invZ)    cudaMemset(mtp->d_draft_invZ,    0, stoch_rows * sizeof(float));
    if (mtp->d_draft_argmax)  cudaMemset(mtp->d_draft_argmax,  0, stoch_rows * sizeof(int32_t));
    if (mtp->d_target_invZ)   cudaMemset(mtp->d_target_invZ,   0, stoch_rows * sizeof(float));
    if (mtp->d_target_argmax) cudaMemset(mtp->d_target_argmax, 0, stoch_rows * sizeof(int32_t));
    if (mtp->d_res_blk_sum)   cudaMemset(mtp->d_res_blk_sum,   0, (size_t)S * M5MtpModule::STOCH_GRID * sizeof(float));
    if (mtp->d_stoch_out)     cudaMemset(mtp->d_stoch_out,     0, stoch_out_elems * sizeof(int32_t));
    if (mtp->d_stoch_cand_cnt)  cudaMemset(mtp->d_stoch_cand_cnt,  0, stoch_rows * sizeof(uint32_t));
    if (mtp->d_stoch_cand_cnt2) cudaMemset(mtp->d_stoch_cand_cnt2, 0, stoch_rows * sizeof(uint32_t));
    if (mtp->d_stoch_bin_cnt)   cudaMemset(mtp->d_stoch_bin_cnt,   0, stoch_rows * 32u * sizeof(uint32_t));
    if (mtp->d_stoch_bin_sum)   cudaMemset(mtp->d_stoch_bin_sum,   0, stoch_rows * 32u * sizeof(float));
    if (mtp->d_stoch_row_ovf)   cudaMemset(mtp->d_stoch_row_ovf,   0, stoch_rows * sizeof(uint32_t));

    if (mtp->slot_hidden) {
        cudaMemset(mtp->slot_hidden, 0, (size_t)mtp->max_batch * H * sizeof(__nv_bfloat16));
    }
    if (mtp->d_h_alt) {
        cudaMemset(mtp->d_h_alt, 0, (size_t)S * H * sizeof(__nv_bfloat16));
    }
    if (mtp->d_h_seed) {
        cudaMemset(mtp->d_h_seed, 0, (size_t)H * sizeof(__nv_bfloat16));
    }
    if (mtp->d_mtp_meta) {
        cudaMemset(mtp->d_mtp_meta, 0, 4u * sizeof(uint32_t));
    }
    if (mtp->d_draft_seq) {
        cudaMemset(mtp->d_draft_seq, 0, M5_SUFFIX_BIGJUMP_MAX_K * sizeof(int32_t));
    }
    if (mtp->d_draft_probs) {
        cudaMemset(mtp->d_draft_probs, 0, stoch_rows * c.vocab_size * sizeof(float));
    }
    if (mtp->d_draft_seen) {
        cudaMemset(mtp->d_draft_seen, 0, (size_t)S * seen_words * sizeof(uint32_t));
    }

    /* Reserve demand-paged VmmSlab in-GPU per-(batch_slot, step, layer) GDP verify checkpoints:
     *   - Base slabs: [S, base_steps (<=3), num_gdp_layers, elems] for all B slots.
     *   - Deep slabs: [1, max_steps - base_steps (<=4), num_gdp_layers, elems] for B==1 slot 0 ONLY!
     * 0 physical UMA at boot; deep steps 3..6 are demand-paged ONLY when B==1 k>3 triggers! */
    mtp->num_gdp_layers      = eng->num_gdp_layers;
    mtp->gdp_ckpt_max_batch  = S;
    mtp->gdp_ckpt_base_steps = std::min(mtp->max_depth, M5_MTP_BATCH_MAX_DEPTH);
    mtp->gdp_ckpt_max_steps  = (mtp->max_depth > 0u)
        ? std::max(mtp->max_depth, M5_GDP_CKPT_MAX_SLOTS)
        : 0u;
    mtp->gdp_ssm_elems       = (uint32_t)((size_t)c.gdp_num_heads * c.gdp_key_head_dim * c.gdp_head_dim);
    mtp->gdp_conv_elems      = (uint32_t)((size_t)c.gdp_conv_dim() * (c.gdp_conv_kernel > 0u ? (c.gdp_conv_kernel - 1u) : 0u));
    if (mtp->num_gdp_layers > 0u && mtp->gdp_ckpt_base_steps > 0u) {
        const size_t ssm_ckpt_total = (size_t)S * mtp->gdp_ckpt_base_steps * mtp->num_gdp_layers * mtp->gdp_ssm_elems;
        if (!reserve_vmm(mtp->gdp_ssm_ckpt_slab, ssm_ckpt_total * sizeof(float))) {
            std::fprintf(stderr, "[m5_mtp] VmmSlab::reserve failed for GDP SSM verify checkpoints\n");
            m5_mtp_destroy(mtp);
            return nullptr;
        }
        mtp->d_gdp_ssm_ckpts = static_cast<float*>(mtp->gdp_ssm_ckpt_slab.data());
        mtp->d_gdp_ssm_ptrs  = mtp->alloc_gpu<float*>(mtp->num_gdp_layers);
        if (mtp->d_gdp_ssm_ptrs) {
            cudaMemcpy(mtp->d_gdp_ssm_ptrs, eng->gdp_ssm_states.data(),
                       mtp->num_gdp_layers * sizeof(float*), cudaMemcpyHostToDevice);
        }
        if (mtp->gdp_conv_elems > 0u) {
            const size_t conv_ckpt_total = (size_t)S * mtp->gdp_ckpt_base_steps * mtp->num_gdp_layers * mtp->gdp_conv_elems;
            if (!reserve_vmm(mtp->gdp_conv_ckpt_slab, conv_ckpt_total * sizeof(__nv_bfloat16))) {
                std::fprintf(stderr, "[m5_mtp] VmmSlab::reserve failed for GDP Conv verify checkpoints\n");
                m5_mtp_destroy(mtp);
                return nullptr;
            }
            mtp->d_gdp_conv_ckpts = static_cast<__nv_bfloat16*>(mtp->gdp_conv_ckpt_slab.data());
            mtp->d_gdp_conv_ptrs  = mtp->alloc_gpu<__nv_bfloat16*>(mtp->num_gdp_layers);
            if (mtp->d_gdp_conv_ptrs) {
                cudaMemcpy(mtp->d_gdp_conv_ptrs, eng->gdp_conv_states.data(),
                           mtp->num_gdp_layers * sizeof(__nv_bfloat16*), cudaMemcpyHostToDevice);
            }
        }
        if (mtp->gdp_ckpt_max_steps > mtp->gdp_ckpt_base_steps) {
            const uint32_t deep_steps = mtp->gdp_ckpt_max_steps - mtp->gdp_ckpt_base_steps;
            const size_t deep_ssm_total = (size_t)deep_steps * mtp->num_gdp_layers * mtp->gdp_ssm_elems;
            if (!reserve_vmm(mtp->gdp_deep_ssm_ckpt_slab, deep_ssm_total * sizeof(float))) {
                std::fprintf(stderr, "[m5_mtp] VmmSlab::reserve failed for deep B==1 GDP SSM verify checkpoints\n");
                m5_mtp_destroy(mtp);
                return nullptr;
            }
            mtp->d_gdp_deep_ssm_ckpts = static_cast<float*>(mtp->gdp_deep_ssm_ckpt_slab.data());
            if (mtp->gdp_conv_elems > 0u) {
                const size_t deep_conv_total = (size_t)deep_steps * mtp->num_gdp_layers * mtp->gdp_conv_elems;
                if (!reserve_vmm(mtp->gdp_deep_conv_ckpt_slab, deep_conv_total * sizeof(__nv_bfloat16))) {
                    std::fprintf(stderr, "[m5_mtp] VmmSlab::reserve failed for deep B==1 GDP Conv verify checkpoints\n");
                    m5_mtp_destroy(mtp);
                    return nullptr;
                }
                mtp->d_gdp_deep_conv_ckpts = static_cast<__nv_bfloat16*>(mtp->gdp_deep_conv_ckpt_slab.data());
            }
        }
    }

    if (mtp->has_indexer) {
        const size_t idx_bytes    = total_toks * mtp->idx_head_dim * (mtp->idx_fp8 ? 1u : 2u);
        const size_t idx_sc_bytes = mtp->idx_fp8 ? (total_toks * (mtp->idx_head_dim >> 5) * sizeof(float)) : 0u;
        if (!reserve_vmm(mtp->idx_k_slab, idx_bytes) ||
            !reserve_vmm(mtp->idx_k_scale_slab, idx_sc_bytes)) {
            std::fprintf(stderr, "[m5_mtp] VmmSlab::reserve failed for MTP DSA indexer cache\n");
            m5_mtp_destroy(mtp);
            return nullptr;
        }
        mtp->idx_k_cache  = mtp->idx_k_slab.data();
        mtp->idx_k_scale  = static_cast<float*>(mtp->idx_k_scale_slab.data());
        mtp->d_idx_q_in   = mtp->idx_multi_head ? mtp->alloc_gpu<__nv_bfloat16>((size_t)S * H) : nullptr;
        mtp->d_idx_q      = mtp->alloc_gpu<__nv_bfloat16>((size_t)S * mtp->idx_n_heads * mtp->idx_head_dim);
        mtp->d_idx_k      = mtp->alloc_gpu<__nv_bfloat16>((size_t)S * mtp->idx_head_dim);
        mtp->d_idx_w      = mtp->idx_multi_head ? mtp->alloc_gpu<__nv_bfloat16>((size_t)S * mtp->idx_n_heads) : nullptr;
        mtp->d_idx_scores = mtp->alloc_gpu<float>((size_t)S * mtp->max_ctx);
        mtp->d_idx_topk   = mtp->alloc_gpu<int32_t>((size_t)S * mtp->idx_topk);
        mtp->d_idx_valid  = mtp->alloc_gpu<int32_t>(S);
        if (mtp->d_idx_q_in)   cudaMemset(mtp->d_idx_q_in,   0, (size_t)S * H * sizeof(__nv_bfloat16));
        if (mtp->d_idx_q)      cudaMemset(mtp->d_idx_q,      0, (size_t)S * mtp->idx_n_heads * mtp->idx_head_dim * sizeof(__nv_bfloat16));
        if (mtp->d_idx_k)      cudaMemset(mtp->d_idx_k,      0, (size_t)S * mtp->idx_head_dim * sizeof(__nv_bfloat16));
        if (mtp->d_idx_w)      cudaMemset(mtp->d_idx_w,      0, (size_t)S * mtp->idx_n_heads * sizeof(__nv_bfloat16));
        if (mtp->d_idx_scores) cudaMemset(mtp->d_idx_scores, 0, (size_t)S * mtp->max_ctx * sizeof(float));
        if (mtp->d_idx_topk)   cudaMemset(mtp->d_idx_topk,   0, (size_t)S * mtp->idx_topk * sizeof(int32_t));
        if (mtp->d_idx_valid)  cudaMemset(mtp->d_idx_valid,  0, (size_t)S * sizeof(int32_t));
    }

    if (mtp->d_greedy_sp) {
        std::vector<M5SamplingParams> greedy_arr(greedy_sp_n);
        cudaMemcpy(mtp->d_greedy_sp, greedy_arr.data(),
                   greedy_sp_n * sizeof(M5SamplingParams), cudaMemcpyHostToDevice);
    }

    /* Wave 17A: Drop the redundant 113.2 MB (108.0 MiB) 64K NVFP4 draft lm_head allocation when
     * eng->q2_lm_head will be built and SPARKLES_M5_MTP_Q2_DRAFT != 0 (greedy MTP reuses eng->q2_lm_head
     * directly with split 196K/65K online argmax; stochastic uses exact eng->lm_head 64K shortlist).
     * When --no-lm-head-q2 or SPARKLES_M5_MTP_Q2_DRAFT=0, cleanly preserve optional NVFP4 draft head. */
    bool eng_will_have_q2 = eng->opts.use_lm_head_q2;
    if (const char* env_q2 = std::getenv("SPARKLES_M5_LM_HEAD_Q2")) {
        if (env_q2[0] != '\0' && std::strcmp(env_q2, "0") == 0) {
            eng_will_have_q2 = false;
        }
    }
    const bool q2_shape_ok =
        (eng->lm_head.data != nullptr) &&
        (c.vocab_size > 0u) &&
        (H >= 128u) && ((H & 127u) == 0u) &&
        ((eng->lm_head.format == M5_WEIGHT_MXFP8 && eng->lm_head.scale != nullptr) ||
         (eng->lm_head.format == M5_WEIGHT_BF16) ||
         (eng->lm_head.format == M5_WEIGHT_FP8_CHANNEL && eng->lm_head.scale_f32 != nullptr) ||
         (eng->lm_head.format == M5_WEIGHT_FP8_TENSOR));
    const bool skip_nvfp4_for_q2 = mtp_q2_draft_enabled() && eng_will_have_q2 && q2_shape_ok;

    const uint32_t v_draft_cfg = std::min(c.vocab_size, M5_MTP_TEKKEN_DRAFT_VOCAB);
    const bool want_nvfp4_lm = !skip_nvfp4_for_q2 &&
                               mtp_nvfp4_lmhead_enabled() &&
                               (v_draft_cfg >= M5_MTP_TEKKEN_DRAFT_VOCAB) &&
                               (eng->lm_head.rows >= v_draft_cfg) &&
                               (eng->lm_head.cols == H) &&
                               ((H & 31u) == 0u) &&
                               (eng->lm_head.data != nullptr) &&
                               (eng->lm_head.format == M5_WEIGHT_MXFP8 || eng->lm_head.format == M5_WEIGHT_BF16) &&
                               (eng->lm_head.format != M5_WEIGHT_MXFP8 || eng->lm_head.scale != nullptr);
    if (want_nvfp4_lm) {
        const size_t packed_bytes = (size_t)v_draft_cfg * (H >> 1);
        const size_t scale_bytes  = (size_t)v_draft_cfg * (H >> 4);
        uint8_t* d_packed = mtp->alloc_gpu<uint8_t>(packed_bytes);
        uint8_t* d_scale  = mtp->alloc_gpu<uint8_t>(scale_bytes);
        float*   d_s2     = mtp->alloc_gpu<float>(1u);
        if (d_packed && d_scale && d_s2) {
            float host_s2 = 1.0f;
            if (m5_mtp_quantize_lmhead_nvfp4(eng->lm_head, v_draft_cfg,
                                             d_packed, d_scale, d_s2, &host_s2,
                                             eng->stream)) {
                mtp->draft_lm_nvfp4.format    = M5_WEIGHT_NVFP4;
                mtp->draft_lm_nvfp4.rows      = v_draft_cfg;
                mtp->draft_lm_nvfp4.cols      = H;
                mtp->draft_lm_nvfp4.data      = d_packed;
                mtp->draft_lm_nvfp4.scale     = d_scale;
                mtp->draft_lm_nvfp4.scale_f32 = nullptr;
                mtp->draft_lm_nvfp4.scale2    = host_s2;
                mtp->has_nvfp4_draft_lm       = true;
            } else {
                mtp->free_gpu_if_owned(d_packed);
                mtp->free_gpu_if_owned(d_scale);
            }
            mtp->free_gpu_if_owned(d_s2);
        } else {
            mtp->free_gpu_if_owned(d_packed);
            mtp->free_gpu_if_owned(d_scale);
            mtp->free_gpu_if_owned(d_s2);
        }
    }
    mtp->slot_pos.assign(mtp->max_batch, 0u);
    mtp->slot_kv_start.assign(mtp->max_batch, UINT32_MAX);
    mtp->slot_kv_end.assign(mtp->max_batch, 0u);
    mtp->slot_to_lane.assign(mtp->max_batch, -1);
    mtp->lane_in_use.assign(mtp->max_batch, 0u);
    mtp->acc_num_ema.assign(mtp->max_batch, 0.72f);
    mtp->acc_den_ema.assign(mtp->max_batch, 1.0f);
    mtp->b1_d5_num_ema.assign(mtp->max_batch, 0.72f * 0.60f);
    mtp->b1_d5_den_ema.assign(mtp->max_batch, 0.60f);
    mtp->b1_d7_num_ema.assign(mtp->max_batch, 0.72f * 0.60f);
    mtp->b1_d7_den_ema.assign(mtp->max_batch, 0.60f);
    mtp->b1_spec_rounds.assign(mtp->max_batch, 0u);
    mtp->b1_low_streak.assign(mtp->max_batch, 0u);
    mtp->b1_d5_cooldown.assign(mtp->max_batch, 0u);
    mtp->b1_d5_backoff.assign(mtp->max_batch, 6u);
    mtp->b1_d7_cooldown.assign(mtp->max_batch, 0u);
    mtp->b1_d7_backoff.assign(mtp->max_batch, 6u);
    mtp->b1_stepdown_cap.assign(mtp->max_batch, M5_MTP_MAX_DEPTH);
    mtp->b1_suf_num_ema.assign(mtp->max_batch, 0.82f * 1.20f);
    mtp->b1_suf_den_ema.assign(mtp->max_batch, 1.20f);
    mtp->b1_suf_cooldown.assign(mtp->max_batch, 0u);
    mtp->b1_suf_backoff.assign(mtp->max_batch, 6u);
    mtp->b1_ext_num_ema.assign(mtp->max_batch, 0.88f * 1.20f);
    mtp->b1_ext_den_ema.assign(mtp->max_batch, 1.20f);
    mtp->b1_ext_cooldown.assign(mtp->max_batch, 0u);
    mtp->b1_ext_backoff.assign(mtp->max_batch, 6u);
    mtp->b1_bj_num_ema.assign(mtp->max_batch, 0.93f * 1.50f);
    mtp->b1_bj_den_ema.assign(mtp->max_batch, 1.50f);
    mtp->b1_bj_cooldown.assign(mtp->max_batch, 0u);
    mtp->b1_bj_backoff.assign(mtp->max_batch, 4u);
    mtp->batch_s1_num.assign(mtp->max_batch, 0.65f * 2.0f);
    mtp->batch_s1_den.assign(mtp->max_batch, 2.0f);
    mtp->batch_c2_num.assign(mtp->max_batch, 0.44f * 2.0f);
    mtp->batch_c2_den.assign(mtp->max_batch, 2.0f);
    mtp->batch_c3_num.assign(mtp->max_batch, 0.35f * 2.0f);
    mtp->batch_c3_den.assign(mtp->max_batch, 2.0f);
    mtp_init_batch_lat_priors(mtp);
    for (uint32_t i = 0u; i <= M5_MTP_MAX_DEPTH; ++i) {
        mtp->depth_hist[i].store(0ull, std::memory_order_relaxed);
    }
    {
        std::lock_guard<std::mutex> lk(mtp->kv_cow.mu);
        const uint64_t seq = g_mtp_cow_epoch_seq.fetch_add(1ull, std::memory_order_relaxed);
        mtp->kv_cow.epoch = (seq * 0x9E3779B97F4A7C15ull) ^ (uint64_t)(uintptr_t)mtp;
        if (mtp->kv_cow.epoch == 0ull) mtp->kv_cow.epoch = seq + 1ull;
        mtp->kv_cow.next_handle_id = 1ull;
        mtp->kv_cow.handles.clear();
        mtp->kv_cow.slot_state.assign(mtp->max_batch, M5MtpModule::MtpSlotCowState{});
    }
    const bool need_deep_slab = (mtp->gdp_ckpt_max_steps > mtp->gdp_ckpt_base_steps);
    const bool gdp_ckpt_ok = (mtp->num_gdp_layers == 0u) ||
                             (mtp->d_gdp_ssm_ckpts && mtp->d_gdp_ssm_ptrs &&
                              (mtp->gdp_conv_elems == 0u || (mtp->d_gdp_conv_ckpts && mtp->d_gdp_conv_ptrs)) &&
                              (!need_deep_slab || (mtp->d_gdp_deep_ssm_ckpts &&
                                                   (mtp->gdp_conv_elems == 0u || mtp->d_gdp_deep_conv_ckpts))));
    const bool kv_ok  = mtp->k_cache && mtp->v_cache &&
                        (!mtp->kv_fp8 || (mtp->k_scale_cache && mtp->v_scale_cache));
    const bool idx_ok = !mtp->has_indexer ||
                        (mtp->idx_k_cache && (!mtp->idx_fp8 || mtp->idx_k_scale) &&
                         mtp->d_idx_q && mtp->d_idx_k &&
                         mtp->d_idx_scores && mtp->d_idx_topk && mtp->d_idx_valid &&
                         (!mtp->idx_multi_head || (mtp->d_idx_q_in && mtp->d_idx_w)));
    mtp->ready = (kv_ok && mtp->d_h_alt && mtp->d_draft_seq &&
                  mtp->d_draft_sps && mtp->d_greedy_sp && gdp_ckpt_ok && idx_ok);
    return mtp;
}

void m5_mtp_destroy(M5MtpModule* mtp) {
    if (!mtp) return;
    mtp_q2_stats_flush(mtp, "destroy");
    if (const char* v = std::getenv("SPARKLES_M5_SUFFIX_STATS");
        v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0) {
        std::fprintf(stderr,
                     "[m5_suffix] tier0_b1=%llu (%llu/%llu) | bj16=%llu (%llu/%llu) | bj32=%llu (%llu/%llu) | tier1_ext=%llu (%llu/%llu) | tier2_batch=%llu (%llu/%llu)\n",
                     (unsigned long long)mtp->suf_b1_cycles.load(std::memory_order_relaxed),
                     (unsigned long long)mtp->suf_b1_accepted.load(std::memory_order_relaxed),
                     (unsigned long long)mtp->suf_b1_drafted.load(std::memory_order_relaxed),
                     (unsigned long long)mtp->suf_bj16_cycles.load(std::memory_order_relaxed),
                     (unsigned long long)mtp->suf_bj16_accepted.load(std::memory_order_relaxed),
                     (unsigned long long)mtp->suf_bj16_drafted.load(std::memory_order_relaxed),
                     (unsigned long long)mtp->suf_bj32_cycles.load(std::memory_order_relaxed),
                     (unsigned long long)mtp->suf_bj32_accepted.load(std::memory_order_relaxed),
                     (unsigned long long)mtp->suf_bj32_drafted.load(std::memory_order_relaxed),
                     (unsigned long long)mtp->suf_ext_cycles.load(std::memory_order_relaxed),
                     (unsigned long long)mtp->suf_ext_accepted.load(std::memory_order_relaxed),
                     (unsigned long long)mtp->suf_ext_drafted.load(std::memory_order_relaxed),
                     (unsigned long long)mtp->suf_batch_cycles.load(std::memory_order_relaxed),
                     (unsigned long long)mtp->suf_batch_accepted.load(std::memory_order_relaxed),
                     (unsigned long long)mtp->suf_batch_drafted.load(std::memory_order_relaxed));
    }
    for (int m = 0; m < 2; ++m) {
        for (uint32_t kd = 0u; kd <= M5_MTP_MAX_DEPTH; ++kd) {
            if (mtp->draft_graphs[m][kd].exec)  { cudaGraphExecDestroy(mtp->draft_graphs[m][kd].exec); mtp->draft_graphs[m][kd].exec  = nullptr; }
            if (mtp->draft_graphs[m][kd].graph) { cudaGraphDestroy(mtp->draft_graphs[m][kd].graph);    mtp->draft_graphs[m][kd].graph = nullptr; }
            mtp->draft_graphs[m][kd].failed = false;
            if (mtp->stoch_draft_graphs[m][kd].exec)  { cudaGraphExecDestroy(mtp->stoch_draft_graphs[m][kd].exec); mtp->stoch_draft_graphs[m][kd].exec  = nullptr; }
            if (mtp->stoch_draft_graphs[m][kd].graph) { cudaGraphDestroy(mtp->stoch_draft_graphs[m][kd].graph);    mtp->stoch_draft_graphs[m][kd].graph = nullptr; }
            mtp->stoch_draft_graphs[m][kd].failed = false;
        }
        for (uint32_t kd = 0u; kd < 4u; ++kd) {
            for (uint32_t b = 0u; b <= M5MtpModule::MAX_BATCH_SPEC; ++b) {
                if (mtp->batch_draft_graphs[m][b][kd].exec)  { cudaGraphExecDestroy(mtp->batch_draft_graphs[m][b][kd].exec); mtp->batch_draft_graphs[m][b][kd].exec  = nullptr; }
                if (mtp->batch_draft_graphs[m][b][kd].graph) { cudaGraphDestroy(mtp->batch_draft_graphs[m][b][kd].graph);    mtp->batch_draft_graphs[m][b][kd].graph = nullptr; }
                mtp->batch_draft_graphs[m][b][kd].failed = false;
                if (mtp->batch_stoch_draft_graphs[m][b][kd].exec)  { cudaGraphExecDestroy(mtp->batch_stoch_draft_graphs[m][b][kd].exec); mtp->batch_stoch_draft_graphs[m][b][kd].exec  = nullptr; }
                if (mtp->batch_stoch_draft_graphs[m][b][kd].graph) { cudaGraphDestroy(mtp->batch_stoch_draft_graphs[m][b][kd].graph);    mtp->batch_stoch_draft_graphs[m][b][kd].graph = nullptr; }
                mtp->batch_stoch_draft_graphs[m][b][kd].failed = false;
            }
        }
    }
    auto free_pin = [](auto*& ptr) {
        if (ptr) { cudaFreeHost(ptr); ptr = nullptr; }
    };
    free_pin(mtp->h_mtp_meta);
    free_pin(mtp->h_draft_seq);
    free_pin(mtp->h_verify_toks);
    free_pin(mtp->h_draft_sps);
    free_pin(mtp->h_stoch_out);
    free_pin(mtp->h_batch_pre_pack);
    mtp->h_batch_meta       = nullptr;
    mtp->h_batch_slot_ids   = nullptr;
    mtp->h_batch_draft_toks = nullptr;
    free_pin(mtp->h_batch_verify_seq);
    free_pin(mtp->h_batch_verify_toks);
    free_pin(mtp->h_batch_draft_sps);
    free_pin(mtp->h_batch_verify_sps);
    free_pin(mtp->h_batch_max_acc);
    free_pin(mtp->h_commit_pack);
    mtp->h_rb_meta     = nullptr;
    mtp->h_acc_row_idx = nullptr;
    mtp->h_mark_pairs  = nullptr;
    mtp->h_ref_pack    = nullptr;
    mtp->h_ref_toks    = nullptr;
    mtp->h_ref_h_idx   = nullptr;
    mtp->h_ref_lanes   = nullptr;
    mtp->h_ref_rel_pos = nullptr;
    free_pin(mtp->h_ar_toks);
    free_pin(mtp->h_ar_slots);
    free_pin(mtp->h_ar_lanes);
    free_pin(mtp->h_ar_rel_pos);
    for (const M5MtpModule::GpuAlloc& a : mtp->gpu_allocs) {
        if (!a.ptr) continue;
        if (a.dev != 0) cudaSetDevice(a.dev);
        cudaFree(a.ptr);
        if (a.dev != 0) cudaSetDevice(0);
    }
    mtp->gpu_allocs.clear();
    delete mtp;
}

bool m5_mtp_arm_verify_checkpoints(const M5MtpModule* mtp, uint32_t verify_K) {
    if (!mtp || !mtp->ready) return false;
    if (mtp->num_gdp_layers == 0u) return true;
    if (verify_K < 2u || (verify_K - 1u) > mtp->gdp_ckpt_base_steps) return false;
    if (!mtp->d_gdp_ssm_ckpts || (mtp->gdp_conv_elems > 0u && !mtp->d_gdp_conv_ckpts)) return false;
    m5_gdp_arm_verify_checkpoints(mtp->d_gdp_ssm_ckpts, mtp->d_gdp_conv_ckpts,
                                  mtp->num_gdp_layers, mtp->gdp_ckpt_base_steps,
                                  mtp->gdp_ssm_elems, mtp->gdp_conv_elems);
    return true;
}

bool m5_mtp_get_gdp_ckpt_desc(const M5MtpModule* mtp, M5MtpGdpCkptDesc& out) {
    out = M5MtpGdpCkptDesc{};
    if (!mtp || !mtp->ready) return false;
    out.d_ssm_ckpts       = mtp->d_gdp_ssm_ckpts;
    out.d_conv_ckpts      = mtp->d_gdp_conv_ckpts;
    out.d_deep_ssm_ckpts  = mtp->d_gdp_deep_ssm_ckpts;
    out.d_deep_conv_ckpts = mtp->d_gdp_deep_conv_ckpts;
    out.max_batch         = mtp->gdp_ckpt_max_batch;
    out.base_steps        = mtp->gdp_ckpt_base_steps;
    out.max_steps         = mtp->gdp_ckpt_max_steps;
    out.num_layers        = mtp->num_gdp_layers;
    out.ssm_elems         = mtp->gdp_ssm_elems;
    out.conv_elems        = mtp->gdp_conv_elems;
    return true;
}

bool m5_mtp_ensure_gdp_ckpt_mapped(M5Engine* eng, M5MtpModule* mtp, uint32_t B, uint32_t verify_K) {
    if (!eng || !mtp || !mtp->ready || mtp->num_gdp_layers == 0u ||
        mtp->gdp_ckpt_base_steps == 0u || B == 0u) {
        return true;
    }
    const uint32_t eff_b = std::min(B, mtp->gdp_ckpt_max_batch);
    cudaStream_t st = eng->stream;
    if (mtp->gdp_ssm_elems > 0u) {
        const size_t ssm_b = (size_t)eff_b * mtp->gdp_ckpt_base_steps * mtp->num_gdp_layers *
                             mtp->gdp_ssm_elems * sizeof(float);
        if (!mtp->gdp_ssm_ckpt_slab.ensure_mapped(ssm_b, st)) return false;
    }
    if (mtp->gdp_conv_elems > 0u) {
        const size_t conv_b = (size_t)eff_b * mtp->gdp_ckpt_base_steps * mtp->num_gdp_layers *
                              mtp->gdp_conv_elems * sizeof(__nv_bfloat16);
        if (!mtp->gdp_conv_ckpt_slab.ensure_mapped(conv_b, st)) return false;
    }
    if (B == 1u && verify_K > 1u + mtp->gdp_ckpt_base_steps &&
        mtp->gdp_ckpt_max_steps > mtp->gdp_ckpt_base_steps) {
        const uint32_t deep_need = std::min(verify_K - 1u, mtp->gdp_ckpt_max_steps) - mtp->gdp_ckpt_base_steps;
        if (mtp->gdp_ssm_elems > 0u) {
            const size_t deep_ssm_b = (size_t)deep_need * mtp->num_gdp_layers *
                                      mtp->gdp_ssm_elems * sizeof(float);
            if (!mtp->gdp_deep_ssm_ckpt_slab.ensure_mapped(deep_ssm_b, st)) return false;
        }
        if (mtp->gdp_conv_elems > 0u) {
            const size_t deep_conv_b = (size_t)deep_need * mtp->num_gdp_layers *
                                       mtp->gdp_conv_elems * sizeof(__nv_bfloat16);
            if (!mtp->gdp_deep_conv_ckpt_slab.ensure_mapped(deep_conv_b, st)) return false;
        }
    }
    return true;
}

uint32_t m5_mtp_max_batch_spec(const M5MtpModule* mtp) {
    return (mtp && mtp->ready) ? mtp->max_batch_spec : 0u;
}

uint32_t m5_mtp_max_kd_for_batch(const M5MtpModule* mtp, uint32_t B) {
    if (!mtp || !mtp->ready || B == 0u || B > mtp->max_batch_spec) return 0u;
    const uint32_t cap = (B == 1u) ? M5_MTP_MAX_DEPTH : M5_MTP_BATCH_MAX_DEPTH;
    return std::min(mtp->max_depth, cap);
}

bool m5_mtp_is_b1_graph_kd(const M5MtpModule* mtp, uint32_t kd) {
    if (!mtp || !mtp->ready || kd == 0u || kd > mtp->max_depth || kd > M5_MTP_MAX_DEPTH) return false;
    return (kd <= 3u) || (kd == 5u) || (kd == 7u) || (kd == mtp->max_depth);
}

bool m5_mtp_warmup_draft_graphs(M5Engine* eng, M5MtpModule* mtp) {
    if (!eng || !mtp || !mtp->ready) return false;
    if (!eng->opts.use_cuda_graph) return true;
    if (mtp->d_draft_seq) cudaMemsetAsync(mtp->d_draft_seq, 0, 8u * sizeof(int32_t), eng->stream);
    if (mtp->d_mtp_meta)  cudaMemsetAsync(mtp->d_mtp_meta,  0, 4u * sizeof(uint32_t), eng->stream);
    if (mtp->d_h_seed)    cudaMemsetAsync(mtp->d_h_seed,    0, (size_t)mtp->hidden_size * sizeof(__nv_bfloat16), eng->stream);
    if (mtp->d_draft_sps) {
        M5SamplingParams warm_sp[M5_MTP_MAX_DEPTH + 1u]{};
        for (uint32_t d = 0u; d < (M5_MTP_MAX_DEPTH + 1u); ++d) {
            warm_sp[d].temperature = 1.0f;
            warm_sp[d].min_p       = M5_DEFAULT_MIN_P;
            warm_sp[d].top_p       = 1.0f;
            warm_sp[d].top_k       = 0u;
        }
        cudaMemcpyAsync(mtp->d_draft_sps, warm_sp, (M5_MTP_MAX_DEPTH + 1u) * sizeof(M5SamplingParams),
                        cudaMemcpyHostToDevice, eng->stream);
    }
    constexpr uint32_t MB = M5MtpModule::MAX_BATCH_SPEC;
    if (mtp->d_batch_meta)       cudaMemsetAsync(mtp->d_batch_meta,       0, 2u * MB * sizeof(uint32_t), eng->stream);
    if (mtp->d_batch_slot_ids)   cudaMemsetAsync(mtp->d_batch_slot_ids,   0, MB * sizeof(uint32_t), eng->stream);
    if (mtp->d_batch_draft_toks) cudaMemsetAsync(mtp->d_batch_draft_toks, 0, 4u * MB * sizeof(int32_t), eng->stream);
    if (mtp->d_batch_draft_sps) {
        M5SamplingParams warm_bsp[4u * MB]{};
        for (uint32_t i = 0u; i < 4u * MB; ++i) {
            warm_bsp[i].temperature = 1.0f;
            warm_bsp[i].min_p       = M5_DEFAULT_MIN_P;
            warm_bsp[i].top_p       = 1.0f;
            warm_bsp[i].top_k       = 0u;
        }
        cudaMemcpyAsync(mtp->d_batch_draft_sps, warm_bsp, 4u * MB * sizeof(M5SamplingParams),
                        cudaMemcpyHostToDevice, eng->stream);
    }
    cudaStreamSynchronize(eng->stream);
    bool ok = true;
    const uint32_t max_kd = m5_mtp_max_kd_for_batch(mtp, 1u);
    const bool sdsa_enabled = (mtp->idx_topk > 0u && eng->cfg.index_topk > 0u && !eng->opts.disable_sdsa);
    const bool capture_sparse = (sdsa_enabled && mtp->has_indexer && mtp->idx_k_cache != nullptr &&
                                 mtp->max_ctx > mtp->idx_topk);
    for (uint32_t kd = 1u; kd <= max_kd; ++kd) {
        if (!m5_mtp_is_b1_graph_kd(mtp, kd)) continue;
        if (!ensure_mtp_draft_graph(eng, mtp, kd, false, false)) ok = false;
        if (!ensure_mtp_draft_graph(eng, mtp, kd, false, true))  ok = false;
        if (capture_sparse) {
            if (!ensure_mtp_draft_graph(eng, mtp, kd, true, false)) ok = false;
            if (!ensure_mtp_draft_graph(eng, mtp, kd, true, true))  ok = false;
        }
    }
    for (uint32_t b = 2u; b <= mtp->max_batch_spec; ++b) {
        const uint32_t b_max_kd = m5_mtp_max_kd_for_batch(mtp, b);
        for (uint32_t kd = 1u; kd <= b_max_kd; ++kd) {
            if (!ensure_mtp_batch_draft_graph(eng, mtp, b, kd, false, false)) ok = false;
            if (!ensure_mtp_batch_draft_graph(eng, mtp, b, kd, false, true))  ok = false;
            if (capture_sparse) {
                if (!ensure_mtp_batch_draft_graph(eng, mtp, b, kd, true, false)) ok = false;
                if (!ensure_mtp_batch_draft_graph(eng, mtp, b, kd, true, true))  ok = false;
            }
        }
    }
    return ok;
}

__nv_bfloat16* m5_mtp_slot_hidden_ptr(M5MtpModule* mtp) {
    return (mtp && mtp->ready) ? mtp->slot_hidden : nullptr;
}

void m5_mtp_note_ar_decode_slots(M5MtpModule* mtp, uint32_t B,
                                 const uint32_t* slot_ids,
                                 const uint32_t* new_positions) {
    if (!mtp || !mtp->ready || !slot_ids || !new_positions) return;
    for (uint32_t b = 0u; b < B; ++b) {
        const uint32_t s = slot_ids[b];
        if (s < mtp->max_batch) {
            const uint32_t np = new_positions[b];
            mtp->slot_pos[s] = np;
            /* Preserve MTP KV history if m5_mtp_ingest_ar_decode_slots populated up to np - 1;
             * otherwise safely invalidate so we never read stale/unwritten positions. */
            const bool synced = (np > 0u) &&
                                (mtp->slot_kv_start[s] != UINT32_MAX) &&
                                (mtp->slot_kv_end[s] == np - 1u) &&
                                (mtp->slot_to_lane[s] >= 0);
            if (!synced) {
                mtp->slot_kv_start[s] = UINT32_MAX;
                mtp->slot_kv_end[s]   = 0u;
                mtp_release_slot_lane(mtp, s);
            }
        }
    }
}

bool           m5_mtp_is_ready(const M5MtpModule* mtp)      { return mtp && mtp->ready; }
uint32_t       m5_mtp_depth(const M5MtpModule* mtp)         { return (mtp && mtp->ready) ? mtp->max_depth : 0u; }
void           m5_mtp_set_runtime_depth(M5MtpModule* mtp, uint32_t depth) {
    if (!mtp || !mtp->ready) return;
    mtp->max_depth = std::min(depth, mtp->allocated_max_depth);
}
bool           m5_mtp_is_adaptive(const M5MtpModule* mtp)   { return mtp && mtp->ready && mtp->adaptive; }
void           m5_mtp_get_depth_hist(const M5MtpModule* mtp, uint64_t out_hist[8]) {
    if (!out_hist) return;
    for (uint32_t i = 0u; i <= M5_MTP_MAX_DEPTH; ++i) {
        out_hist[i] = (mtp && mtp->ready) ? mtp->depth_hist[i].load(std::memory_order_relaxed) : 0ull;
    }
}
bool           m5_mtp_has_indexer(const M5MtpModule* mtp)   { return mtp && mtp->ready && mtp->has_indexer; }
bool           m5_mtp_has_nvfp4_draft_lmhead(const M5MtpModule* mtp) { return mtp && mtp->ready && mtp->has_nvfp4_draft_lm; }
bool           m5_mtp_has_nvfp4_body(const M5MtpModule* mtp) { return mtp && mtp->ready && mtp->has_nvfp4_body; }
uint32_t       m5_mtp_nvfp4_body_mask(const M5MtpModule* mtp) { return (mtp && mtp->ready) ? mtp->nvfp4_body_mask : 0u; }
size_t         m5_mtp_cow_host_bytes(const M5MtpModule* mtp) {
    if (!mtp) return 0u;
    std::lock_guard<std::mutex> lk(mtp->kv_cow.mu);
    std::unordered_set<const M5MtpModule::MtpKvChunk*> seen;
    size_t total = 0u;
    auto acc = [&](const std::shared_ptr<const M5MtpModule::MtpKvChunk>& ch) {
        if (ch && seen.insert(ch.get()).second) total += ch->bytes.size();
    };
    for (const auto& kv : mtp->kv_cow.handles) {
        for (const auto& ch : kv.second.chunks) acc(ch);
    }
    for (const auto& st : mtp->kv_cow.slot_state) {
        for (const auto& ch : st.full_chunks) acc(ch);
    }
    return total;
}
size_t         m5_mtp_cow_chunk_count(const M5MtpModule* mtp) {
    if (!mtp) return 0u;
    std::lock_guard<std::mutex> lk(mtp->kv_cow.mu);
    std::unordered_set<const M5MtpModule::MtpKvChunk*> seen;
    for (const auto& kv : mtp->kv_cow.handles) {
        for (const auto& ch : kv.second.chunks) {
            if (ch) seen.insert(ch.get());
        }
    }
    for (const auto& st : mtp->kv_cow.slot_state) {
        for (const auto& ch : st.full_chunks) {
            if (ch) seen.insert(ch.get());
        }
    }
    return seen.size();
}
size_t         m5_mtp_cow_handle_count(const M5MtpModule* mtp) {
    if (!mtp) return 0u;
    std::lock_guard<std::mutex> lk(mtp->kv_cow.mu);
    return mtp->kv_cow.handles.size();
}
M5WeightFormat m5_mtp_dense_format(const M5MtpModule* mtp)  { return mtp ? mtp->dense_format : M5_WEIGHT_BF16; }

bool m5_mtp_quantize_lmhead_nvfp4(const M5LinearWeight& src_lm,
                                  uint32_t draft_rows,
                                  uint8_t* d_dst_packed,
                                  uint8_t* d_dst_scale,
                                  float* d_tmp_scale2,
                                  float* out_host_scale2,
                                  cudaStream_t stream) {
    if (!d_dst_packed || !d_dst_scale || !d_tmp_scale2 || !out_host_scale2 ||
        draft_rows == 0u || src_lm.rows < draft_rows || src_lm.cols == 0u ||
        (src_lm.cols & 31u) != 0u || src_lm.data == nullptr) {
        return false;
    }
    if (src_lm.format != M5_WEIGHT_MXFP8 && src_lm.format != M5_WEIGHT_BF16) {
        return false;
    }
    if (src_lm.format == M5_WEIGHT_MXFP8 && src_lm.scale == nullptr) {
        return false;
    }

    if (cudaMemsetAsync(d_tmp_scale2, 0, sizeof(float), stream) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }

    if (src_lm.format == M5_WEIGHT_MXFP8) {
        const uint64_t total_b32 = (uint64_t)draft_rows * (src_lm.cols >> 5);
        const uint32_t amax_grid = (uint32_t)std::min<uint64_t>(256ull, (total_b32 + 255ull) / 256ull);
        mtp_nvfp4_amax_mxfp8_kernel<<<amax_grid, 256u, 0, stream>>>(
            reinterpret_cast<const uint8_t*>(src_lm.data), src_lm.scale,
            draft_rows, src_lm.cols, d_tmp_scale2);
        mtp_nvfp4_finalize_scale2_kernel<<<1u, 1u, 0, stream>>>(d_tmp_scale2);
        const uint32_t q_grid = (uint32_t)((total_b32 + 255ull) / 256ull);
        mtp_nvfp4_quant_mxfp8_kernel<<<q_grid, 256u, 0, stream>>>(
            reinterpret_cast<const uint8_t*>(src_lm.data), src_lm.scale,
            d_dst_packed, d_dst_scale, d_tmp_scale2, draft_rows, src_lm.cols);
    } else {
        const uint64_t total_b16 = (uint64_t)draft_rows * (src_lm.cols >> 4);
        const uint32_t amax_grid = (uint32_t)std::min<uint64_t>(256ull, (total_b16 + 255ull) / 256ull);
        mtp_nvfp4_amax_bf16_kernel<<<amax_grid, 256u, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(src_lm.data), draft_rows, src_lm.cols, d_tmp_scale2);
        mtp_nvfp4_finalize_scale2_kernel<<<1u, 1u, 0, stream>>>(d_tmp_scale2);
        const uint32_t q_grid = (uint32_t)((total_b16 + 255ull) / 256ull);
        mtp_nvfp4_quant_bf16_kernel<<<q_grid, 256u, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(src_lm.data),
            d_dst_packed, d_dst_scale, d_tmp_scale2, draft_rows, src_lm.cols);
    }

    float host_s2 = 1.0f;
    if (cudaMemcpyAsync(&host_s2, d_tmp_scale2, sizeof(float), cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
        cudaStreamSynchronize(stream) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    *out_host_scale2 = host_s2;
    return true;
}

void m5_mtp_launch_nvfp4_lmhead_logits(const __nv_bfloat16* d_hidden,
                                       const M5LinearWeight& nvfp4_lm,
                                       float* d_out_logits,
                                       uint32_t B,
                                       cudaStream_t stream) {
    if (!d_hidden || !d_out_logits || !nvfp4_lm.data || !nvfp4_lm.scale ||
        B == 0u || nvfp4_lm.rows == 0u || nvfp4_lm.cols == 0u) {
        return;
    }
    const uint8_t* w_packed = reinterpret_cast<const uint8_t*>(nvfp4_lm.data);
    const uint8_t* w_scale  = nvfp4_lm.scale;
    const uint32_t rows     = nvfp4_lm.rows;
    const uint32_t cols     = nvfp4_lm.cols;
    const float    scale2   = nvfp4_lm.scale2;

    const bool fast_64 = ((cols & 63u) == 0u) &&
                         ((((uintptr_t)w_packed & 31u) == 0u)) &&
                         ((((uintptr_t)w_scale  & 3u)  == 0u)) &&
                         ((((uintptr_t)d_hidden & 15u) == 0u));
    const bool fast_hmma = fast_64 && (cols <= 3072u) && ((cols & 255u) == 0u) && ((((uintptr_t)w_scale & 15u) == 0u));
    if (B == 1u && fast_64) {
        const uint32_t grid_x = std::min<uint32_t>(384u, (rows + 15u) / 16u);
        if (cols <= 4096u) {
            m5_launch_pdl(mtp_nvfp4_lmhead_t1_fast_kernel<false, true>, dim3(grid_x), dim3(256u), 0, stream,
                d_hidden, w_packed, w_scale, scale2, d_out_logits, nullptr, nullptr, rows, cols);
        } else {
            m5_launch_pdl(mtp_nvfp4_lmhead_t1_fast_kernel<false, false>, dim3(grid_x), dim3(256u), 0, stream,
                d_hidden, w_packed, w_scale, scale2, d_out_logits, nullptr, nullptr, rows, cols);
        }
        return;
    }
    if (B >= 2u && B <= 4u && fast_64 && cols <= 3072u) {
        const uint32_t grid_x = std::min<uint32_t>(144u, (rows + 15u) / 16u);
        m5_launch_pdl(mtp_nvfp4_lmhead_bf16_batch_kernel<4u, false>, dim3(grid_x), dim3(256u), 0, stream,
            d_hidden, w_packed, w_scale, scale2, d_out_logits, nullptr, nullptr, B, rows, cols);
        return;
    }
    if (B >= 5u && B <= 8u && fast_64 && cols <= 3072u) {
        const uint32_t grid_x = std::min<uint32_t>(192u, (rows + 15u) / 16u);
        m5_launch_pdl(mtp_nvfp4_lmhead_bf16_batch_kernel<8u, false>, dim3(grid_x), dim3(256u), 0, stream,
            d_hidden, w_packed, w_scale, scale2, d_out_logits, nullptr, nullptr, B, rows, cols);
        return;
    }
    if (B >= 2u && B <= M5MtpModule::MAX_BATCH_SPEC && fast_hmma) {
        const uint32_t grid_x = std::min<uint32_t>(192u, (rows + 127u) / 128u);
        m5_launch_pdl(mtp_nvfp4_lmhead_hmma_batch_kernel<false>, dim3(grid_x), dim3(256u), 0, stream,
            d_hidden, w_packed, w_scale, scale2, d_out_logits, nullptr, nullptr, B, rows, cols);
        return;
    }
    const uint32_t grid_x = std::min<uint32_t>(384u, (rows + 15u) / 16u);
    m5_launch_pdl(mtp_nvfp4_lmhead_gen_kernel<false>, dim3(grid_x), dim3(256u), 0, stream,
        d_hidden, w_packed, w_scale, scale2, d_out_logits, nullptr, nullptr, B, rows, cols);
}

void m5_mtp_launch_nvfp4_lmhead_argmax(const __nv_bfloat16* d_hidden,
                                       const M5LinearWeight& nvfp4_lm,
                                       float* d_part_val,
                                       int32_t* d_part_idx,
                                       uint32_t max_parts,
                                       int32_t* d_out_tokens,
                                       uint32_t B,
                                       cudaStream_t stream) {
    if (!d_hidden || !d_part_val || !d_part_idx || !d_out_tokens ||
        !nvfp4_lm.data || !nvfp4_lm.scale ||
        B == 0u || max_parts == 0u || nvfp4_lm.rows == 0u || nvfp4_lm.cols == 0u) {
        return;
    }
    const uint8_t* w_packed  = reinterpret_cast<const uint8_t*>(nvfp4_lm.data);
    const uint8_t* w_scale   = nvfp4_lm.scale;
    const uint32_t rows      = nvfp4_lm.rows;
    const uint32_t cols      = nvfp4_lm.cols;
    const float    scale2    = nvfp4_lm.scale2;
    const uint32_t part_cap  = std::min<uint32_t>(512u, max_parts);

    const bool fast_64 = ((cols & 63u) == 0u) &&
                         ((((uintptr_t)w_packed & 31u) == 0u)) &&
                         ((((uintptr_t)w_scale  & 3u)  == 0u)) &&
                         ((((uintptr_t)d_hidden & 15u) == 0u));
    const uint32_t hmma_grid = (rows + 127u) / 128u;
    const bool fast_hmma = fast_64 && (cols <= 3072u) && ((cols & 255u) == 0u) &&
                           ((((uintptr_t)w_scale & 15u) == 0u));
    uint32_t grid_x = 1u;
    if (B == 1u && fast_64) {
        grid_x = std::max<uint32_t>(1u, std::min<uint32_t>(std::min<uint32_t>(384u, part_cap), (rows + 15u) / 16u));
        if (cols <= 4096u) {
            m5_launch_pdl(mtp_nvfp4_lmhead_t1_fast_kernel<true, true>, dim3(grid_x), dim3(256u), 0, stream,
                d_hidden, w_packed, w_scale, scale2, nullptr, d_part_val, d_part_idx, rows, cols);
        } else {
            m5_launch_pdl(mtp_nvfp4_lmhead_t1_fast_kernel<true, false>, dim3(grid_x), dim3(256u), 0, stream,
                d_hidden, w_packed, w_scale, scale2, nullptr, d_part_val, d_part_idx, rows, cols);
        }
    } else if (B >= 2u && B <= 4u && fast_64 && cols <= 3072u) {
        grid_x = std::max<uint32_t>(1u, std::min<uint32_t>(std::min<uint32_t>(144u, part_cap), (rows + 15u) / 16u));
        m5_launch_pdl(mtp_nvfp4_lmhead_bf16_batch_kernel<4u, true>, dim3(grid_x), dim3(256u), 0, stream,
            d_hidden, w_packed, w_scale, scale2, nullptr, d_part_val, d_part_idx, B, rows, cols);
    } else if (B >= 5u && B <= 8u && fast_64 && cols <= 3072u) {
        grid_x = std::max<uint32_t>(1u, std::min<uint32_t>(std::min<uint32_t>(192u, part_cap), (rows + 15u) / 16u));
        m5_launch_pdl(mtp_nvfp4_lmhead_bf16_batch_kernel<8u, true>, dim3(grid_x), dim3(256u), 0, stream,
            d_hidden, w_packed, w_scale, scale2, nullptr, d_part_val, d_part_idx, B, rows, cols);
    } else if (B >= 2u && B <= M5MtpModule::MAX_BATCH_SPEC && fast_hmma) {
        grid_x = std::max<uint32_t>(1u, std::min<uint32_t>(std::min<uint32_t>(192u, part_cap), hmma_grid));
        m5_launch_pdl(mtp_nvfp4_lmhead_hmma_batch_kernel<true>, dim3(grid_x), dim3(256u), 0, stream,
            d_hidden, w_packed, w_scale, scale2, nullptr, d_part_val, d_part_idx, B, rows, cols);
    } else {
        grid_x = std::max<uint32_t>(1u, std::min<uint32_t>(part_cap, (rows + 15u) / 16u));
        m5_launch_pdl(mtp_nvfp4_lmhead_gen_kernel<true>, dim3(grid_x), dim3(256u), 0, stream,
            d_hidden, w_packed, w_scale, scale2, nullptr, d_part_val, d_part_idx, B, rows, cols);
    }
    m5_launch_pdl(mtp_nvfp4_argmax_final_kernel, dim3(B), dim3(256u), 0, stream,
        d_part_val, d_part_idx, grid_x, d_out_tokens);
}

void m5_mtp_launch_q2_draft_argmax(const __nv_bfloat16* d_hidden,
                                   const uint32_t* q2_codes,
                                   const void* q2_meta_half2,
                                   uint32_t V_draft,
                                   uint32_t H,
                                   float* d_part_val,
                                   int32_t* d_part_idx,
                                   uint32_t max_parts,
                                   int32_t* d_out_tokens,
                                   uint32_t B,
                                   const M5LinearWeight* exact_rescore_lm,
                                   cudaStream_t stream) {
    if (!d_hidden || !q2_codes || !q2_meta_half2 || !d_part_val || !d_part_idx || !d_out_tokens ||
        B == 0u || B > M5MtpModule::MAX_BATCH_SPEC || V_draft == 0u ||
        H < 128u || (H & 127u) != 0u || max_parts == 0u) {
        return;
    }
    const __half2* q2_meta = reinterpret_cast<const __half2*>(q2_meta_half2);
    const bool do_rescore = (exact_rescore_lm != nullptr) &&
                            (exact_rescore_lm->data != nullptr) &&
                            (exact_rescore_lm->rows >= V_draft) &&
                            (exact_rescore_lm->cols == H) &&
                            (((exact_rescore_lm->format == M5_WEIGHT_MXFP8) && (exact_rescore_lm->scale != nullptr)) ||
                             (exact_rescore_lm->format == M5_WEIGHT_BF16)) &&
                            (max_parts >= 2u);
    const uint32_t part_cap = std::min<uint32_t>(576u, max_parts);
    const uint32_t cta_cap  = do_rescore ? (part_cap >> 1) : part_cap;

    uint32_t grid_x = 1u;
    if (B == 1u) {
        const uint32_t row_ctas = (V_draft + 63u) / 64u;
        const uint32_t max_g    = std::min<uint32_t>(288u, cta_cap);
        grid_x = std::max<uint32_t>(1u, std::min<uint32_t>(max_g, row_ctas));
        const size_t smem_bytes = (size_t)H * sizeof(__half) + (size_t)(H >> 5) * sizeof(float);
        if (do_rescore) {
            m5_launch_pdl(mtp_q2_draft_argmax_t1_kernel<true>, dim3(grid_x), dim3(128u), smem_bytes, stream,
                q2_codes, q2_meta, d_hidden, d_part_val, d_part_idx, V_draft, H);
        } else {
            m5_launch_pdl(mtp_q2_draft_argmax_t1_kernel<false>, dim3(grid_x), dim3(128u), smem_bytes, stream,
                q2_codes, q2_meta, d_hidden, d_part_val, d_part_idx, V_draft, H);
        }
    } else if (B <= 4u && H <= 3072u) {
        const uint32_t row_ctas = (V_draft + 127u) / 128u;
        const uint32_t max_g    = std::min<uint32_t>(144u, cta_cap);
        grid_x = std::max<uint32_t>(1u, std::min<uint32_t>(max_g, row_ctas));
        if (do_rescore) {
            m5_launch_pdl(mtp_q2_draft_argmax_tc_batch_kernel<4u, true>, dim3(grid_x), dim3(256u), 0, stream,
                q2_codes, q2_meta, d_hidden, d_part_val, d_part_idx, B, V_draft, H);
        } else {
            m5_launch_pdl(mtp_q2_draft_argmax_tc_batch_kernel<4u, false>, dim3(grid_x), dim3(256u), 0, stream,
                q2_codes, q2_meta, d_hidden, d_part_val, d_part_idx, B, V_draft, H);
        }
    } else if (H <= 3072u) {
        const uint32_t row_ctas = (V_draft + 127u) / 128u;
        const uint32_t max_g    = std::min<uint32_t>(192u, cta_cap);
        grid_x = std::max<uint32_t>(1u, std::min<uint32_t>(max_g, row_ctas));
        if (do_rescore) {
            m5_launch_pdl(mtp_q2_draft_argmax_tc_batch_kernel<8u, true>, dim3(grid_x), dim3(256u), 0, stream,
                q2_codes, q2_meta, d_hidden, d_part_val, d_part_idx, B, V_draft, H);
        } else {
            m5_launch_pdl(mtp_q2_draft_argmax_tc_batch_kernel<8u, false>, dim3(grid_x), dim3(256u), 0, stream,
                q2_codes, q2_meta, d_hidden, d_part_val, d_part_idx, B, V_draft, H);
        }
    } else {
        const uint32_t row_ctas = (V_draft + 63u) / 64u;
        const uint32_t max_g    = std::min<uint32_t>(192u, cta_cap);
        grid_x = std::max<uint32_t>(1u, std::min<uint32_t>(max_g, row_ctas));
        if (do_rescore) {
            m5_launch_pdl(mtp_q2_draft_argmax_tc_stream_kernel<true>, dim3(grid_x), dim3(128u), 0, stream,
                q2_codes, q2_meta, d_hidden, d_part_val, d_part_idx, B, V_draft, H);
        } else {
            m5_launch_pdl(mtp_q2_draft_argmax_tc_stream_kernel<false>, dim3(grid_x), dim3(128u), 0, stream,
                q2_codes, q2_meta, d_hidden, d_part_val, d_part_idx, B, V_draft, H);
        }
    }

    const uint32_t num_parts = do_rescore ? (grid_x * 2u) : grid_x;
    if (do_rescore) {
        const uint32_t r_splits = std::min<uint32_t>(MTP_Q2_RESCORE_MAX_SPLITS, std::max<uint32_t>(1u, 48u / B));
        const bool smem_x_ok = (H <= 4096u) && ((H & 7u) == 0u) && ((((uintptr_t)d_hidden) & 15u) == 0u);
        m5_launch_pdl(mtp_q2_topk_select_kernel<MTP_Q2_RESCORE_K_TOP>, dim3(B), dim3(256u), 0, stream,
            d_part_val, d_part_idx, num_parts, V_draft);
        if (exact_rescore_lm->format == M5_WEIGHT_MXFP8) {
            if (smem_x_ok) {
                m5_launch_pdl(mtp_q2_topk_rescore_split_kernel<true, true>, dim3(r_splits, B), dim3(256u), 0, stream,
                    d_hidden, exact_rescore_lm->data, exact_rescore_lm->scale, H, r_splits, d_out_tokens);
            } else {
                m5_launch_pdl(mtp_q2_topk_rescore_split_kernel<true, false>, dim3(r_splits, B), dim3(256u), 0, stream,
                    d_hidden, exact_rescore_lm->data, exact_rescore_lm->scale, H, r_splits, d_out_tokens);
            }
        } else {
            if (smem_x_ok) {
                m5_launch_pdl(mtp_q2_topk_rescore_split_kernel<false, true>, dim3(r_splits, B), dim3(256u), 0, stream,
                    d_hidden, exact_rescore_lm->data, nullptr, H, r_splits, d_out_tokens);
            } else {
                m5_launch_pdl(mtp_q2_topk_rescore_split_kernel<false, false>, dim3(r_splits, B), dim3(256u), 0, stream,
                    d_hidden, exact_rescore_lm->data, nullptr, H, r_splits, d_out_tokens);
            }
        }
        if (r_splits > 1u) {
            m5_launch_pdl(mtp_q2_rescore_finalize_kernel, dim3(B), dim3(32u), 0, stream,
                r_splits, d_out_tokens);
        }
    } else {
        m5_launch_pdl(mtp_nvfp4_argmax_final_kernel, dim3(B), dim3(256u), 0, stream,
            d_part_val, d_part_idx, num_parts, d_out_tokens);
    }
}

void m5_mtp_launch_nvfp4_linear_bf16(const __nv_bfloat16* d_x,
                                     const M5LinearWeight& w_nvfp4,
                                     __nv_bfloat16* d_y,
                                     uint32_t B,
                                     bool accumulate,
                                     cudaStream_t stream) {
    mtp_launch_linear_bf16(d_x, w_nvfp4, d_y, B, accumulate, stream);
}

void m5_mtp_launch_dsa_topk_from_scores(const float* d_scores,
                                        const uint32_t* d_meta,
                                        uint32_t B,
                                        uint32_t depth_off,
                                        uint32_t max_ctx,
                                        uint32_t top_k,
                                        int32_t* d_topk_indices,
                                        int32_t* d_valid_counts,
                                        cudaStream_t stream) {
    if (!d_scores || !d_meta || !d_topk_indices || !d_valid_counts ||
        B == 0u || B > M5MtpModule::MAX_BATCH_SPEC || max_ctx == 0u || top_k == 0u) {
        return;
    }
    if (B == 1u) {
        const uint32_t topk_gx = std::max(1u, std::min((max_ctx + 1023u) >> 10, 48u));
        m5_launch_pdl(mtp_dsa_topk_hist0_from_scores_kernel, dim3(topk_gx, 1u), dim3(256u), 0, stream,
            d_scores, d_meta, 1u, depth_off, max_ctx, top_k);
        m5_launch_pdl(mtp_dsa_topk_find_bin_kernel<0>, dim3(1u), dim3(256u), 0, stream,
            d_meta, depth_off, max_ctx, top_k, d_valid_counts);
        m5_launch_pdl(mtp_dsa_topk_pass_emit_kernel<1>, dim3(topk_gx), dim3(256u), 0, stream,
            d_scores, d_meta, depth_off, max_ctx, top_k, d_topk_indices);
        m5_launch_pdl(mtp_dsa_topk_find_bin_kernel<1>, dim3(1u), dim3(256u), 0, stream,
            d_meta, depth_off, max_ctx, top_k, d_valid_counts);
        m5_launch_pdl(mtp_dsa_topk_pass_emit_kernel<2>, dim3(topk_gx), dim3(256u), 0, stream,
            d_scores, d_meta, depth_off, max_ctx, top_k, d_topk_indices);
        m5_launch_pdl(mtp_dsa_topk_find_bin_kernel<2>, dim3(1u), dim3(256u), 0, stream,
            d_meta, depth_off, max_ctx, top_k, d_valid_counts);
        m5_launch_pdl(mtp_dsa_topk_emit_final_kernel, dim3(topk_gx), dim3(256u), 0, stream,
            d_scores, d_meta, depth_off, max_ctx, top_k, d_topk_indices, d_valid_counts);
    } else {
        const uint32_t max_ctas_by_ctx = std::max(1u, (max_ctx + 1023u) >> 10);
        const uint32_t topk_gx         = std::min(max_ctas_by_ctx, (48u + B - 1u) / B);
        const dim3     topk_grid(topk_gx, B);
        m5_launch_pdl(mtp_dsa_topk_hist0_from_scores_kernel, topk_grid, dim3(256u), 0, stream,
            d_scores, d_meta, B, depth_off, max_ctx, top_k);
        m5_launch_pdl(mtp_dsa_topk_find_bin_batch_kernel<0>, dim3(B), dim3(256u), 0, stream,
            d_meta, B, depth_off, max_ctx, top_k, d_valid_counts);
        m5_launch_pdl(mtp_dsa_topk_pass_emit_batch_kernel<1>, topk_grid, dim3(256u), 0, stream,
            d_scores, d_meta, B, depth_off, max_ctx, top_k, d_topk_indices);
        m5_launch_pdl(mtp_dsa_topk_find_bin_batch_kernel<1>, dim3(B), dim3(256u), 0, stream,
            d_meta, B, depth_off, max_ctx, top_k, d_valid_counts);
        m5_launch_pdl(mtp_dsa_topk_pass_emit_batch_kernel<2>, topk_grid, dim3(256u), 0, stream,
            d_scores, d_meta, B, depth_off, max_ctx, top_k, d_topk_indices);
        m5_launch_pdl(mtp_dsa_topk_find_bin_batch_kernel<2>, dim3(B), dim3(256u), 0, stream,
            d_meta, B, depth_off, max_ctx, top_k, d_valid_counts);
        m5_launch_pdl(mtp_dsa_topk_emit_final_batch_kernel, topk_grid, dim3(256u), 0, stream,
            d_scores, d_meta, B, depth_off, max_ctx, top_k, d_topk_indices, d_valid_counts);
    }
}
void m5_mtp_launch_stoch_topp_filter_test(
    const float* d_logits,
    const M5SamplingParams* d_sps,
    uint32_t R, uint32_t K, uint32_t V, uint32_t V_full,
    int mode, bool is_draft,
    float* d_probs_out,
    float* d_blk_max, int32_t* d_blk_argmax, float* d_blk_sum,
    float* d_cand_v, int32_t* d_cand_i,
    uint32_t* d_cand_cnt, uint32_t* d_cand_cnt2,
    uint32_t* d_bin_cnt, float* d_bin_sum,
    uint32_t* d_row_ovf,
    cudaStream_t stream)
{
    if (!d_logits || !d_sps || !d_probs_out || R == 0u || V == 0u) return;
    m5_launch_pdl(mtp_row_max_p1_kernel, dim3(M5MtpModule::STOCH_GRID, R), dim3(256u), 0, stream,
        d_logits, V, V, d_blk_max, d_blk_argmax,
        d_cand_cnt, d_cand_cnt2, d_bin_cnt, d_bin_sum, d_row_ovf);
    if (mode == 0) {
        m5_launch_pdl(mtp_minp_exp_sum_p2_kernel, dim3(M5MtpModule::STOCH_GRID, R), dim3(256u), 0, stream,
            d_logits, d_blk_max, d_sps, V, V_full, V, V_full, d_probs_out, d_blk_sum,
            d_cand_v, d_cand_i, d_cand_cnt, d_bin_cnt, d_bin_sum);
        m5_launch_pdl(mtp_topp_recollect_p2b_kernel<0>, dim3(M5MtpModule::STOCH_GRID, R), dim3(256u), 0, stream,
            d_logits, d_blk_max, d_blk_sum, d_sps, R, V, V, V_full,
            d_cand_v, d_cand_i, d_cand_cnt, d_cand_cnt2, d_bin_cnt, d_bin_sum, d_row_ovf);
        if (is_draft) {
            m5_launch_pdl(mtp_topp_filter_p3_kernel<0, true>, dim3(R), dim3(256u), 0, stream,
                d_blk_max, d_blk_argmax, d_sps, R, V_full, V, V_full,
                d_cand_v, d_cand_i, d_cand_cnt, d_cand_cnt2, d_bin_cnt,
                d_probs_out, d_blk_sum, d_row_ovf);
        } else {
            m5_launch_pdl(mtp_topp_filter_p3_kernel<0, false>, dim3(R), dim3(256u), 0, stream,
                d_blk_max, d_blk_argmax, d_sps, R, V_full, V, V_full,
                d_cand_v, d_cand_i, d_cand_cnt, d_cand_cnt2, d_bin_cnt,
                d_probs_out, d_blk_sum, d_row_ovf);
        }
    } else if (mode == 1) {
        m5_launch_pdl(mtp_minp_exp_sum_p2_batch_draft_kernel, dim3(M5MtpModule::STOCH_GRID, R), dim3(256u), 0, stream,
            d_logits, d_blk_max, d_sps, R, K, V, V_full, d_probs_out, d_blk_sum,
            d_cand_v, d_cand_i, d_cand_cnt, d_bin_cnt, d_bin_sum);
        m5_launch_pdl(mtp_topp_recollect_p2b_kernel<1>, dim3(M5MtpModule::STOCH_GRID, R), dim3(256u), 0, stream,
            d_logits, d_blk_max, d_blk_sum, d_sps, R, V, V, V_full,
            d_cand_v, d_cand_i, d_cand_cnt, d_cand_cnt2, d_bin_cnt, d_bin_sum, d_row_ovf);
        m5_launch_pdl(mtp_topp_filter_p3_kernel<1, true>, dim3(R), dim3(256u), 0, stream,
            d_blk_max, d_blk_argmax, d_sps, R, K, V, V_full,
            d_cand_v, d_cand_i, d_cand_cnt, d_cand_cnt2, d_bin_cnt,
            d_probs_out, d_blk_sum, d_row_ovf);
    } else {
        const uint32_t B = (K > 0u) ? (R / K) : 0u;
        m5_launch_pdl(mtp_minp_exp_sum_p2_batch_verify_kernel, dim3(M5MtpModule::STOCH_GRID, R), dim3(256u), 0, stream,
            d_logits, d_blk_max, d_sps, B, K, V, d_probs_out, d_blk_sum,
            d_cand_v, d_cand_i, d_cand_cnt, d_bin_cnt, d_bin_sum);
        m5_launch_pdl(mtp_topp_recollect_p2b_kernel<2>, dim3(M5MtpModule::STOCH_GRID, R), dim3(256u), 0, stream,
            d_logits, d_blk_max, d_blk_sum, d_sps, R, K, V, V_full,
            d_cand_v, d_cand_i, d_cand_cnt, d_cand_cnt2, d_bin_cnt, d_bin_sum, d_row_ovf);
        m5_launch_pdl(mtp_topp_filter_p3_kernel<2, false>, dim3(R), dim3(256u), 0, stream,
            d_blk_max, d_blk_argmax, d_sps, R, K, V, V_full,
            d_cand_v, d_cand_i, d_cand_cnt, d_cand_cnt2, d_bin_cnt,
            d_probs_out, d_blk_sum, d_row_ovf);
    }
}

void m5_mtp_launch_leviathan_b1_test(
    uint32_t actual_kd, uint32_t V, uint32_t V_draft,
    const int32_t* d_draft_seq,
    const float* d_target_probs_batch, const float* d_draft_probs,
    const float* d_blk_max, const int32_t* d_blk_argmax, const float* d_blk_sum,
    const float* d_draft_invZ, const int32_t* d_draft_argmax,
    const M5SamplingParams* d_sp, const uint32_t* d_row_ovf,
    float* d_target_invZ, int32_t* d_target_argmax,
    float* d_res_probs, float* d_res_blk_sum,
    int32_t* d_stoch_out,
    cudaStream_t stream)
{
    mtp_leviathan_accept_kernel<<<1u, 32u, 0, stream>>>(
        actual_kd, V, V_draft, d_draft_seq,
        d_target_probs_batch, d_draft_probs,
        d_blk_max, d_blk_argmax, d_blk_sum,
        d_draft_invZ, d_draft_argmax, d_sp, d_row_ovf,
        d_target_invZ, d_target_argmax, d_stoch_out);
    mtp_leviathan_residual_p1_kernel<<<M5MtpModule::STOCH_GRID, 256u, 0, stream>>>(
        actual_kd, V, V_draft, d_stoch_out,
        d_target_probs_batch, d_draft_probs,
        d_target_invZ, d_draft_invZ, d_target_argmax, d_draft_argmax,
        d_res_probs, d_res_blk_sum);
    mtp_leviathan_sample_final_kernel<<<1u, 256u, 0, stream>>>(
        actual_kd, V, d_target_probs_batch, d_res_probs,
        d_blk_sum, d_res_blk_sum, d_target_argmax,
        d_sp, nullptr, d_stoch_out);
}

double         m5_mtp_gpu_allocated_gb(const M5MtpModule* mtp) {
    return mtp ? (double)(mtp->gpu_bytes + mtp->vmm_mapped_bytes()) / (1024.0 * 1024.0 * 1024.0) : 0.0;
}

void m5_mtp_reset_slot(M5MtpModule* mtp, uint32_t sess) {
    if (!mtp || sess >= mtp->max_batch) return;
    if (sess == 0u) mtp_q2_stats_flush(mtp, "case");
    mtp->slot_pos[sess]      = 0u;
    mtp->slot_kv_start[sess] = UINT32_MAX;
    mtp->slot_kv_end[sess]   = 0u;
    mtp->acc_num_ema[sess]      = 0.72f;
    mtp->acc_den_ema[sess]      = 1.0f;
    mtp->b1_d5_num_ema[sess]    = 0.72f * 0.60f;
    mtp->b1_d5_den_ema[sess]    = 0.60f;
    mtp->b1_d7_num_ema[sess]    = 0.72f * 0.60f;
    mtp->b1_d7_den_ema[sess]    = 0.60f;
    mtp->b1_spec_rounds[sess]   = 0u;
    mtp->b1_low_streak[sess]    = 0u;
    mtp->b1_d5_cooldown[sess]   = 0u;
    mtp->b1_d5_backoff[sess]    = 6u;
    mtp->b1_d7_cooldown[sess]   = 0u;
    mtp->b1_d7_backoff[sess]    = 6u;
    mtp->b1_stepdown_cap[sess]  = M5_MTP_MAX_DEPTH;
    if (sess == 0u) mtp->ar_probe_cnt = 0u;
    mtp->b1_suf_num_ema[sess]   = 0.82f * 1.20f;
    mtp->b1_suf_den_ema[sess]   = 1.20f;
    mtp->b1_suf_cooldown[sess]  = 0u;
    mtp->b1_suf_backoff[sess]   = 6u;
    mtp->b1_ext_num_ema[sess]   = 0.88f * 1.20f;
    mtp->b1_ext_den_ema[sess]   = 1.20f;
    mtp->b1_ext_cooldown[sess]  = 0u;
    mtp->b1_ext_backoff[sess]   = 6u;
    mtp->b1_bj_num_ema[sess]    = 0.93f * 1.50f;
    mtp->b1_bj_den_ema[sess]    = 1.50f;
    mtp->b1_bj_cooldown[sess]   = 0u;
    mtp->b1_bj_backoff[sess]    = 4u;
    mtp->batch_s1_num[sess]     = 0.65f * 2.0f;
    mtp->batch_s1_den[sess]     = 2.0f;
    mtp->batch_c2_num[sess]     = 0.44f * 2.0f;
    mtp->batch_c2_den[sess]     = 2.0f;
    mtp->batch_c3_num[sess]     = 0.35f * 2.0f;
    mtp->batch_c3_den[sess]     = 2.0f;
    mtp_release_slot_lane(mtp, sess);
    /* Never touch unmapped VmmSlab KV/indexer pages on reset: 0-based rel_pos guarantees
     * every position read in [0..rel_pos] is freshly written before attention reads it! */
    if (mtp->slot_hidden) {
        cudaMemsetAsync(mtp->slot_hidden + (size_t)sess * mtp->hidden_size, 0,
                        (size_t)mtp->hidden_size * sizeof(__nv_bfloat16), mtp->stream);
    }
}

uint32_t m5_mtp_slot_pos(const M5MtpModule* mtp, uint32_t sess) {
    if (!mtp || sess >= mtp->max_batch) return 0u;
    /* Scheduler contract: mtp_slot_pos(sess) == sess_pos(sess) - 1 when synchronized. */
    return (mtp->slot_pos[sess] > 0u) ? (mtp->slot_pos[sess] - 1u) : 0u;
}

size_t m5_mtp_snapshot_bytes(const M5MtpModule* mtp) {
    if (!mtp || !mtp->ready) return 0u;
    return (size_t)mtp->hidden_size * sizeof(__nv_bfloat16) + sizeof(uint32_t);
}

bool m5_mtp_save_slot_state(const M5MtpModule* mtp, uint32_t sess, void* dst_host_buf) {
    if (!mtp || !mtp->ready || sess >= mtp->max_batch || !dst_host_buf) return false;
    uint8_t* p = static_cast<uint8_t*>(dst_host_buf);
    const size_t hb = (size_t)mtp->hidden_size * sizeof(__nv_bfloat16);
    cudaMemcpyAsync(p, mtp->slot_hidden + (size_t)sess * mtp->hidden_size, hb,
                    cudaMemcpyDeviceToHost, mtp->stream);
    cudaStreamSynchronize(mtp->stream);
    std::memcpy(p + hb, &mtp->slot_pos[sess], sizeof(uint32_t));
    return true;
}

bool m5_mtp_restore_slot_state(M5MtpModule* mtp, uint32_t sess,
                               const void* src_host_buf, uint32_t restored_pos) {
    if (!mtp || !mtp->ready || sess >= mtp->max_batch || !src_host_buf) return false;
    const uint8_t* p = static_cast<const uint8_t*>(src_host_buf);
    const size_t hb = (size_t)mtp->hidden_size * sizeof(__nv_bfloat16);
    cudaMemcpyAsync(mtp->slot_hidden + (size_t)sess * mtp->hidden_size, p, hb,
                    cudaMemcpyHostToDevice, mtp->stream);
    cudaStreamSynchronize(mtp->stream);
    mtp->slot_pos[sess]         = restored_pos;
    mtp->slot_kv_start[sess]    = UINT32_MAX;
    mtp->slot_kv_end[sess]      = 0u;
    mtp->b1_d5_num_ema[sess]    = 0.72f * 0.60f;
    mtp->b1_d5_den_ema[sess]    = 0.60f;
    mtp->b1_d7_num_ema[sess]    = 0.72f * 0.60f;
    mtp->b1_d7_den_ema[sess]    = 0.60f;
    mtp->b1_spec_rounds[sess]   = 0u;
    mtp->b1_low_streak[sess]    = 0u;
    mtp->b1_d5_cooldown[sess]   = 0u;
    mtp->b1_d5_backoff[sess]    = 6u;
    mtp->b1_d7_cooldown[sess]   = 0u;
    mtp->b1_d7_backoff[sess]    = 6u;
    mtp->b1_stepdown_cap[sess]  = M5_MTP_MAX_DEPTH;
    if (sess == 0u) mtp->ar_probe_cnt = 0u;
    mtp->b1_suf_num_ema[sess]   = 0.82f * 1.20f;
    mtp->b1_suf_den_ema[sess]   = 1.20f;
    mtp->b1_suf_cooldown[sess]  = 0u;
    mtp->b1_suf_backoff[sess]   = 6u;
    mtp->b1_ext_num_ema[sess]   = 0.88f * 1.20f;
    mtp->b1_ext_den_ema[sess]   = 1.20f;
    mtp->b1_ext_cooldown[sess]  = 0u;
    mtp->b1_ext_backoff[sess]   = 6u;
    mtp->b1_bj_num_ema[sess]    = 0.93f * 1.50f;
    mtp->b1_bj_den_ema[sess]    = 1.50f;
    mtp->b1_bj_cooldown[sess]   = 0u;
    mtp->b1_bj_backoff[sess]    = 4u;
    mtp->batch_s1_num[sess]     = 0.65f * 2.0f;
    mtp->batch_s1_den[sess]     = 2.0f;
    mtp->batch_c2_num[sess]     = 0.44f * 2.0f;
    mtp->batch_c2_den[sess]     = 2.0f;
    mtp->batch_c3_num[sess]     = 0.35f * 2.0f;
    mtp->batch_c3_den[sess]     = 2.0f;
    mtp_release_slot_lane(mtp, sess);
    return true;
}

bool m5_mtp_save_slot_kv_history(const M5MtpModule* mtp, uint32_t sess,
                                 uint32_t& out_kv_start, uint32_t& out_kv_end,
                                 std::vector<uint8_t>& out_kv_bytes) {
    /* Release any previous CoW handle held by a recycled M5StateSnapshot BEFORE clearing! */
    if (mtp) {
        mtp_cow_release_manifest_if_owned(mtp, out_kv_bytes.data(), out_kv_bytes.size());
    }
    out_kv_start = UINT32_MAX;
    out_kv_end   = 0u;
    out_kv_bytes.clear();
    if (!mtp || !mtp->ready || sess >= mtp->max_batch) return false;

    const uint32_t ks   = mtp->slot_kv_start[sess];
    const uint32_t ke   = mtp->slot_kv_end[sess];
    const int32_t  lane = mtp->slot_to_lane[sess];
    if (ks == UINT32_MAX || ke <= ks || lane < 0) {
        if (out_kv_bytes.capacity() > (1u << 20)) out_kv_bytes.shrink_to_fit();
        return true;
    }

    const uint32_t kv_len = ke - ks;
    if (kv_len > mtp->max_ctx) return false;

    constexpr uint32_t CHUNK_TOKS = M5MtpModule::MtpKvCowStore::CHUNK_TOKS;
    const size_t   per_tok        = mtp_kv_bytes_per_token(mtp);
    const uint32_t n_full         = kv_len / CHUNK_TOKS;
    const uint32_t tail_toks      = kv_len % CHUNK_TOKS;
    const uint32_t total_chunks   = n_full + ((tail_toks > 0u) ? 1u : 0u);

    std::vector<std::shared_ptr<const M5MtpModule::MtpKvChunk>> chunks;
    chunks.reserve(total_chunks);

    /* 1. Reuse already-saved immutable full 4096-token prefix chunks via shared_ptr copy (0 D2H, 0 alloc!). */
    uint32_t reuse_n = 0u;
    {
        std::lock_guard<std::mutex> lk(mtp->kv_cow.mu);
        if (sess < mtp->kv_cow.slot_state.size()) {
            const M5MtpModule::MtpSlotCowState& ss = mtp->kv_cow.slot_state[sess];
            if (ss.kv_start == ks && ss.lane == lane) {
                reuse_n = std::min<uint32_t>(n_full, (uint32_t)ss.full_chunks.size());
                for (uint32_t c = 0u; c < reuse_n; ++c) {
                    chunks.push_back(ss.full_chunks[c]);
                }
            }
        }
    }

    /* 2. D2H-copy ONLY the newly appended full chunks [reuse_n .. n_full) and optional partial tail. */
    bool need_sync = false;
    for (uint32_t c = reuse_n; c < n_full; ++c) {
        auto ch = std::make_shared<M5MtpModule::MtpKvChunk>();
        ch->n_toks = CHUNK_TOKS;
        ch->bytes.resize((size_t)CHUNK_TOKS * per_tok);
        mtp_cow_enqueue_chunk_d2h(mtp, (uint32_t)lane, c * CHUNK_TOKS, CHUNK_TOKS, ch->bytes.data(), mtp->stream);
        chunks.push_back(std::move(ch));
        need_sync = true;
    }
    if (tail_toks > 0u) {
        auto ch = std::make_shared<M5MtpModule::MtpKvChunk>();
        ch->n_toks = tail_toks;
        ch->bytes.resize((size_t)tail_toks * per_tok);
        mtp_cow_enqueue_chunk_d2h(mtp, (uint32_t)lane, n_full * CHUNK_TOKS, tail_toks, ch->bytes.data(), mtp->stream);
        chunks.push_back(std::move(ch));
        need_sync = true;
    }

    if (need_sync && cudaStreamSynchronize(mtp->stream) != cudaSuccess) {
        out_kv_bytes.clear();
        return false;
    }

    /* 3. Register CoW handle & update slot_state full-chunk cache, returning a tiny 32-byte manifest. */
    M5MtpModule::MtpKvCowManifest manifest{};
    manifest.magic    = M5MtpModule::MtpKvCowStore::MAGIC;
    manifest.version  = M5MtpModule::MtpKvCowStore::VERSION;
    manifest.kv_start = ks;
    manifest.kv_end   = ke;
    {
        std::lock_guard<std::mutex> lk(mtp->kv_cow.mu);
        manifest.epoch     = mtp->kv_cow.epoch;
        manifest.handle_id = mtp->kv_cow.next_handle_id++;

        if (sess < mtp->kv_cow.slot_state.size()) {
            M5MtpModule::MtpSlotCowState& ss = mtp->kv_cow.slot_state[sess];
            ss.kv_start = ks;
            ss.lane     = lane;
            ss.full_chunks.clear();
            ss.full_chunks.reserve(n_full);
            for (uint32_t c = 0u; c < n_full; ++c) {
                ss.full_chunks.push_back(chunks[c]);
            }
        }

        M5MtpModule::MtpKvCowHandle h{};
        h.kv_start = ks;
        h.kv_end   = ke;
        h.chunks   = std::move(chunks);
        mtp->kv_cow.handles.emplace(manifest.handle_id, std::move(h));
    }

    out_kv_bytes.resize(sizeof(manifest));
    std::memcpy(out_kv_bytes.data(), &manifest, sizeof(manifest));
    if (out_kv_bytes.capacity() > (1u << 20)) out_kv_bytes.shrink_to_fit();
    out_kv_start = ks;
    out_kv_end   = ke;
    return true;
}

bool m5_mtp_restore_slot_kv_history(M5MtpModule* mtp, uint32_t sess,
                                    uint32_t kv_start, uint32_t kv_end,
                                    const void* kv_bytes, size_t kv_nbytes,
                                    uint32_t restored_pos) {
    if (!mtp || !mtp->ready || sess >= mtp->max_batch) return false;
    if (kv_start == UINT32_MAX || kv_end <= kv_start || !kv_bytes || kv_nbytes == 0u ||
        kv_end > restored_pos) {
        mtp->slot_kv_start[sess] = UINT32_MAX;
        mtp->slot_kv_end[sess]   = 0u;
        mtp_release_slot_lane(mtp, sess);
        return true;
    }

    const uint32_t kv_len  = kv_end - kv_start;
    const size_t   per_tok = mtp_kv_bytes_per_token(mtp);
    if (kv_len > mtp->max_ctx) {
        mtp->slot_kv_start[sess] = UINT32_MAX;
        mtp->slot_kv_end[sess]   = 0u;
        mtp_release_slot_lane(mtp, sess);
        return true;
    }

    /* Fast path: Wave 11 Track 11C CoW shared-chunk manifest (32 bytes). */
    if (kv_nbytes == sizeof(M5MtpModule::MtpKvCowManifest)) {
        M5MtpModule::MtpKvCowManifest m{};
        std::memcpy(&m, kv_bytes, sizeof(m));
        if (m.magic == M5MtpModule::MtpKvCowStore::MAGIC &&
            m.version == M5MtpModule::MtpKvCowStore::VERSION) {
            std::vector<std::shared_ptr<const M5MtpModule::MtpKvChunk>> chunks;
            bool found = false;
            {
                std::lock_guard<std::mutex> lk(mtp->kv_cow.mu);
                if (m.epoch == mtp->kv_cow.epoch && m.kv_start == kv_start && m.kv_end == kv_end) {
                    auto it = mtp->kv_cow.handles.find(m.handle_id);
                    if (it != mtp->kv_cow.handles.end() &&
                        it->second.kv_start == kv_start && it->second.kv_end == kv_end) {
                        chunks = it->second.chunks;
                        found  = true;
                    }
                }
            }
            if (!found) {
                /* Stale epoch (e.g. deserialized from disk after restart): safe fallback! */
                mtp->slot_kv_start[sess] = UINT32_MAX;
                mtp->slot_kv_end[sess]   = 0u;
                mtp_release_slot_lane(mtp, sess);
                return true;
            }
            uint32_t sum_toks = 0u;
            for (const auto& ch : chunks) {
                if (!ch || ch->n_toks == 0u || ch->bytes.size() != (size_t)ch->n_toks * per_tok) {
                    mtp->slot_kv_start[sess] = UINT32_MAX;
                    mtp->slot_kv_end[sess]   = 0u;
                    mtp_release_slot_lane(mtp, sess);
                    return true;
                }
                sum_toks += ch->n_toks;
            }
            if (sum_toks != kv_len) {
                mtp->slot_kv_start[sess] = UINT32_MAX;
                mtp->slot_kv_end[sess]   = 0u;
                mtp_release_slot_lane(mtp, sess);
                return true;
            }

            const uint32_t lane = mtp_acquire_slot_lane(mtp, sess);
            if (!mtp_ensure_lane_mapped(mtp, lane, kv_len, mtp->stream)) {
                mtp->slot_kv_start[sess] = UINT32_MAX;
                mtp->slot_kv_end[sess]   = 0u;
                mtp_release_slot_lane(mtp, sess);
                return false;
            }
            uint32_t rel_off = 0u;
            for (const auto& ch : chunks) {
                mtp_cow_enqueue_chunk_h2d(mtp, lane, rel_off, ch->n_toks, ch->bytes.data(), mtp->stream);
                rel_off += ch->n_toks;
            }
            if (cudaStreamSynchronize(mtp->stream) != cudaSuccess) {
                mtp->slot_kv_start[sess] = UINT32_MAX;
                mtp->slot_kv_end[sess]   = 0u;
                mtp_release_slot_lane(mtp, sess);
                return false;
            }

            /* Seed slot_state with the restored immutable full chunks so continuing after
             * a prefix-cache hit ALSO shares these prefix chunks on subsequent saves! */
            constexpr uint32_t CHUNK_TOKS = M5MtpModule::MtpKvCowStore::CHUNK_TOKS;
            {
                std::lock_guard<std::mutex> lk(mtp->kv_cow.mu);
                if (sess < mtp->kv_cow.slot_state.size()) {
                    M5MtpModule::MtpSlotCowState& ss = mtp->kv_cow.slot_state[sess];
                    ss.kv_start = kv_start;
                    ss.lane     = (int32_t)lane;
                    ss.full_chunks.clear();
                    for (const auto& ch : chunks) {
                        if (ch->n_toks == CHUNK_TOKS) ss.full_chunks.push_back(ch);
                        else break;
                    }
                }
            }
            mtp->slot_kv_start[sess] = kv_start;
            mtp->slot_kv_end[sess]   = kv_end;
            return true;
        }
    }

    /* Legacy raw contiguous byte blob fallback */
    if (kv_nbytes != (size_t)kv_len * per_tok) {
        mtp->slot_kv_start[sess] = UINT32_MAX;
        mtp->slot_kv_end[sess]   = 0u;
        mtp_release_slot_lane(mtp, sess);
        return true;
    }

    const uint32_t lane = mtp_acquire_slot_lane(mtp, sess);
    if (!mtp_ensure_lane_mapped(mtp, lane, kv_len, mtp->stream)) {
        mtp->slot_kv_start[sess] = UINT32_MAX;
        mtp->slot_kv_end[sess]   = 0u;
        mtp_release_slot_lane(mtp, sess);
        return false;
    }

    mtp_cow_invalidate_slot(mtp, sess);
    mtp_cow_enqueue_chunk_h2d(mtp, lane, 0u, kv_len, static_cast<const uint8_t*>(kv_bytes), mtp->stream);
    mtp->slot_kv_start[sess] = kv_start;
    mtp->slot_kv_end[sess]   = kv_end;
    return true;
}

void m5_mtp_update_slot_hidden(M5MtpModule* mtp, uint32_t sess, const void* d_hidden_bf16, uint32_t pos) {
    if (!mtp || !mtp->ready || sess >= mtp->max_batch || !d_hidden_bf16) return;
    cudaMemcpyAsync(mtp->slot_hidden + (size_t)sess * mtp->hidden_size, d_hidden_bf16,
                    (size_t)mtp->hidden_size * sizeof(__nv_bfloat16),
                    cudaMemcpyDeviceToDevice, mtp->stream);
    mtp->slot_pos[sess]      = pos;
    mtp->slot_kv_start[sess] = UINT32_MAX;
    mtp->slot_kv_end[sess]   = 0u;
    mtp_release_slot_lane(mtp, sess);
}

bool m5_mtp_ingest_prefill_chunk(M5Engine* eng, M5MtpModule* mtp, uint32_t sess,
                                 uint32_t start_pos, const int32_t* d_tokens,
                                 const __nv_bfloat16* d_final_hidden, uint32_t T) {
    if (!eng || !mtp || !mtp->ready || sess >= mtp->max_batch || !d_tokens || !d_final_hidden || T == 0u) {
        return false;
    }
    cudaStream_t st = eng->stream;
    const uint32_t H = mtp->hidden_size;

    /* Check if carried slot_hidden[sess] holds h_{start_pos - 1} for cross-chunk boundary pairing. */
    const bool     has_prev_h    = (start_pos > 0u) && (mtp->slot_pos[sess] == start_pos);
    const uint32_t M             = has_prev_h ? T : ((T > 1u) ? (T - 1u) : 0u);
    const uint32_t mtp_pos_start = has_prev_h ? (start_pos - 1u) : start_pos;

    if (M > 0u) {
        const bool kv_contig =
            (mtp->slot_kv_start[sess] != UINT32_MAX) &&
            (mtp->slot_kv_start[sess] <= mtp_pos_start) &&
            (mtp->slot_kv_end[sess] == mtp_pos_start) &&
            (mtp->slot_to_lane[sess] >= 0);
        if (!kv_contig) {
            mtp->slot_kv_start[sess] = mtp_pos_start;
            mtp->slot_kv_end[sess]   = mtp_pos_start;
            mtp_cow_invalidate_slot(mtp, sess);
        }
        const uint32_t rel_start = mtp_pos_start - mtp->slot_kv_start[sess];
        mtp_cow_truncate_slot(mtp, sess, rel_start);
        const uint32_t rel_end   = rel_start + M;
        const uint32_t lane      = mtp_acquire_slot_lane(mtp, sess);
        if (rel_end <= mtp->max_ctx && mtp_ensure_lane_mapped(mtp, lane, rel_end, st)) {
            mtp_project_and_write_kv_batch(
                eng, mtp, M,
                d_tokens, has_prev_h ? 0u : 1u,
                has_prev_h ? (mtp->slot_hidden + (size_t)sess * H) : nullptr,
                d_final_hidden, nullptr,
                nullptr, nullptr,
                lane, rel_start, st);
            mtp->slot_kv_end[sess] = mtp_pos_start + M;
        } else {
            mtp->slot_kv_start[sess] = UINT32_MAX;
            mtp->slot_kv_end[sess]   = 0u;
            mtp_release_slot_lane(mtp, sess);
        }
    } else if (start_pos == 0u) {
        /* 1-token cold prefill chunk: no MTP pair yet, carry h_0 for chunk 2 / first draft. */
        mtp->slot_kv_start[sess] = UINT32_MAX;
        mtp->slot_kv_end[sess]   = 0u;
        mtp_release_slot_lane(mtp, sess);
    }

    /* Carry h_{start_pos + T - 1} for next chunk boundary or first MTP draft d=0. */
    cudaMemcpyAsync(mtp->slot_hidden + (size_t)sess * H,
                    d_final_hidden + (size_t)(T - 1u) * H,
                    (size_t)H * sizeof(__nv_bfloat16),
                    cudaMemcpyDeviceToDevice, st);
    mtp->slot_pos[sess] = start_pos + T;
    return true;
}

bool m5_mtp_ingest_ar_decode_slots(M5Engine* eng, M5MtpModule* mtp, uint32_t B,
                                   const uint32_t* slot_ids,
                                   const uint32_t* pre_positions,
                                   const int32_t* input_tokens) {
    if (!eng || !mtp || !mtp->ready || B == 0u || !slot_ids || !pre_positions || !input_tokens) {
        return true;
    }
    if (!mtp->d_ar_toks || !mtp->d_ar_slots || !mtp->d_ar_lanes || !mtp->d_ar_rel_pos) {
        return true;
    }

    cudaStream_t st = eng->stream;
    std::vector<int32_t>  fb_toks;
    std::vector<uint32_t> fb_slots, fb_lanes, fb_rels;
    int32_t*  h_toks  = mtp->h_ar_toks;
    uint32_t* h_slots = mtp->h_ar_slots;
    uint32_t* h_lanes = mtp->h_ar_lanes;
    uint32_t* h_rels  = mtp->h_ar_rel_pos;
    const bool use_pinned = (h_toks && h_slots && h_lanes && h_rels);
    if (!use_pinned) {
        fb_toks.resize(B);
        fb_slots.resize(B);
        fb_lanes.resize(B);
        fb_rels.resize(B);
        h_toks  = fb_toks.data();
        h_slots = fb_slots.data();
        h_lanes = fb_lanes.data();
        h_rels  = fb_rels.data();
    }

    uint32_t M_act = 0u;
    for (uint32_t b = 0u; b < B; ++b) {
        const uint32_t s   = slot_ids[b];
        const uint32_t pos = pre_positions[b];
        if (s >= mtp->max_batch || pos == 0u || mtp->slot_pos[s] != pos) continue;

        const uint32_t mtp_pos = pos - 1u;
        const bool kv_contig =
            (mtp->slot_kv_start[s] != UINT32_MAX) &&
            (mtp->slot_kv_start[s] <= mtp_pos) &&
            (mtp->slot_kv_end[s] == mtp_pos) &&
            (mtp->slot_to_lane[s] >= 0);
        if (!kv_contig) {
            mtp->slot_kv_start[s] = mtp_pos;
            mtp->slot_kv_end[s]   = mtp_pos;
            mtp_cow_invalidate_slot(mtp, s);
        }
        const uint32_t rel_pos = mtp_pos - mtp->slot_kv_start[s];
        mtp_cow_truncate_slot(mtp, s, rel_pos);
        if (rel_pos >= mtp->max_ctx) {
            mtp->slot_kv_start[s] = UINT32_MAX;
            mtp->slot_kv_end[s]   = 0u;
            mtp_release_slot_lane(mtp, s);
            continue;
        }
        const uint32_t lane = mtp_acquire_slot_lane(mtp, s);
        if (!mtp_ensure_lane_mapped(mtp, lane, rel_pos + 1u, st)) {
            mtp->slot_kv_start[s] = UINT32_MAX;
            mtp->slot_kv_end[s]   = 0u;
            mtp_release_slot_lane(mtp, s);
            continue;
        }
        h_toks[M_act]  = input_tokens[b];
        h_slots[M_act] = s;
        h_lanes[M_act] = lane;
        h_rels[M_act]  = rel_pos;
        ++M_act;
        mtp->slot_kv_end[s] = mtp_pos + 1u;
    }

    if (M_act == 0u) return true;

    cudaMemcpyAsync(mtp->d_ar_toks,    h_toks,  M_act * sizeof(int32_t),  cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(mtp->d_ar_slots,   h_slots, M_act * sizeof(uint32_t), cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(mtp->d_ar_lanes,   h_lanes, M_act * sizeof(uint32_t), cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(mtp->d_ar_rel_pos, h_rels,  M_act * sizeof(uint32_t), cudaMemcpyHostToDevice, st);

    mtp_project_and_write_kv_batch(
        eng, mtp, M_act,
        mtp->d_ar_toks, 0u,
        nullptr, mtp->slot_hidden, mtp->d_ar_slots,
        mtp->d_ar_lanes, mtp->d_ar_rel_pos,
        0u, 0u, st);
    return true;
}

bool m5_mtp_run_spec_step_slot0(M5Engine* eng, M5MtpModule* mtp,
                                int32_t cur_tok, uint32_t max_emit, bool allow_mtp,
                                int32_t* out_tokens, uint32_t* out_count,
                                uint64_t* out_drafted, uint64_t* out_accepted,
                                const M5SamplingParams* sampling,
                                bool ignore_eos) {
    if (!eng || !mtp || !mtp->ready || !out_tokens || !out_count) return false;
    uint32_t cnt = 0u;
    uint64_t d = 0ull, a = 0ull;
    const bool ok = run_slot_spec_transactional(
        eng, mtp, 0u, cur_tok, max_emit, 0u, allow_mtp,
        out_tokens, cnt, d, a, sampling, ignore_eos);
    if (!ok) return false;
    *out_count = cnt;
    if (out_drafted)  *out_drafted  = d;
    if (out_accepted) *out_accepted = a;
    return true;
}

bool m5_mtp_run_spec_step_batch(M5Engine* eng, M5MtpModule* mtp,
                                uint32_t B, const uint32_t* slot_ids,
                                const int32_t* input_tokens, const uint32_t* max_emit_per_slot,
                                uint32_t req_kd, int32_t* out_tokens_stride8, uint32_t* out_counts,
                                uint64_t* out_drafted, uint64_t* out_accepted, uint32_t* out_used_kd,
                                const M5SamplingParams* sampling_params,
                                const uint8_t* ignore_eos_mask) {
    if (!eng || !mtp || !mtp->ready || B == 0u || !slot_ids || !input_tokens ||
        !out_tokens_stride8 || !out_counts) {
        return false;
    }

    /* Dynamic Runtime Serving Policy (Track 8C / 9A):
     *   - B == 1: Fork-Join Adaptive MTP-1..7 CUDA Graph (maximum single-user tok/s)
     *   - 2 <= B <= mtp->max_batch_spec (default 8): TRUE Batched Fork-Join MTP-1..3 CUDA Graph
     *     (reads MTP weights ONCE per depth across B slots and 53 GiB trunk weights ONCE across
     *      T = B * K <= 32 HMMA.16816 tokens, with batched in-GPU GDP rollback & true-trunk refresh!)
     *   - B > mtp->max_batch_spec (B >= 9): true batched B-slot Fork-Join AR decode CUDA Graph
     *     (keeps mtp->slot_hidden, mtp_history KV, and mtp->slot_pos synchronized so draining
     *      B >= 9 -> B <= 8 -> B == 1 seamlessly re-engages MTP with 0 lazy graph captures!). */
    if (B >= 2u && B <= mtp->max_batch_spec) {
        return run_batch_spec_transactional(
            eng, mtp, B, slot_ids, input_tokens, max_emit_per_slot, req_kd,
            out_tokens_stride8, out_counts, out_drafted, out_accepted, out_used_kd,
            sampling_params, ignore_eos_mask);
    }

    if (B > mtp->max_batch_spec) {
        std::vector<int32_t> ar_toks(B, 0);
        if (!m5_engine_decode_slots(eng, B, slot_ids, input_tokens, sampling_params, ar_toks.data())) {
            return false;
        }
        for (uint32_t b = 0u; b < B; ++b) {
            out_tokens_stride8[(size_t)b * 8u] = ar_toks[b];
            out_counts[b] = 1u;
        }
        if (out_drafted)  *out_drafted  = 0ull;
        if (out_accepted) *out_accepted = 0ull;
        if (out_used_kd)  *out_used_kd  = 1u;
        return true;
    }

    uint64_t total_d = 0ull, total_a = 0ull;
    uint32_t used_kd = 1u;
    const uint32_t default_max_emit = 1u + mtp->max_depth;
    for (uint32_t b = 0u; b < B; ++b) {
        uint32_t cnt = 0u;
        uint32_t slot_kd = 1u;
        const M5SamplingParams* sp = sampling_params ? &sampling_params[b] : nullptr;
        const uint32_t max_emit = max_emit_per_slot ? max_emit_per_slot[b] : default_max_emit;
        const bool slot_ignore_eos = (ignore_eos_mask != nullptr && ignore_eos_mask[b] != 0u);
        if (!run_slot_spec_transactional(
                eng, mtp, slot_ids[b], input_tokens[b], max_emit, req_kd, true,
                out_tokens_stride8 + (size_t)b * 8u, cnt, total_d, total_a, sp, slot_ignore_eos, &slot_kd)) {
            return false;
        }
        out_counts[b] = cnt;
        used_kd = slot_kd;
    }
    if (out_drafted)  *out_drafted  = total_d;
    if (out_accepted) *out_accepted = total_a;
    if (out_used_kd)  *out_used_kd  = used_kd;
    return true;
}

int32_t m5_mtp_engine_eos_token_id(const M5Engine* eng) {
    if (!eng) return -1;
    if (eng->mtp && eng->mtp->ready) return eng->mtp->eos_token_id;
    return mtp_resolve_eos_token_id(eng->model_dir.c_str(), eng->cfg.vocab_size);
}

bool m5_mtp_engine_spec_step_slot0(M5Engine* eng, int32_t cur_tok, uint32_t max_emit, bool allow_mtp,
                                   int32_t* out_tokens, uint32_t* out_count,
                                   uint64_t* out_drafted, uint64_t* out_accepted,
                                   const M5SamplingParams* sampling,
                                   bool ignore_eos) {
    if (!eng || !eng->mtp || !m5_mtp_is_ready(eng->mtp)) return false;
    return m5_mtp_run_spec_step_slot0(eng, eng->mtp, cur_tok, max_emit, allow_mtp,
                                      out_tokens, out_count, out_drafted, out_accepted,
                                      sampling, ignore_eos);
}

bool m5_mtp_engine_spec_step_batch(M5Engine* eng, uint32_t B, const uint32_t* slot_ids,
                                   const int32_t* input_tokens, const uint32_t* max_emit_per_slot,
                                   uint32_t req_kd, int32_t* out_tokens_stride8, uint32_t* out_counts,
                                   uint64_t* out_drafted, uint64_t* out_accepted, uint32_t* out_used_kd,
                                   const M5SamplingParams* sampling_params,
                                   const uint8_t* ignore_eos_mask) {
    if (!eng || !eng->mtp || !m5_mtp_is_ready(eng->mtp)) return false;
    return m5_mtp_run_spec_step_batch(eng, eng->mtp, B, slot_ids, input_tokens, max_emit_per_slot,
                                      req_kd, out_tokens_stride8, out_counts,
                                      out_drafted, out_accepted, out_used_kd,
                                      sampling_params, ignore_eos_mask);
}
