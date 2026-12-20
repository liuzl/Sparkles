#pragma once
/*
 * DFlash2 Block-8 Parallel Speculative Drafter + T<=8 Target Verify Helpers
 * for Qwen/Qwen4-35B-A3B on NVIDIA GB10 (sm_121a).
 *
 * Pure host header (ZERO __device__ / __global__ code) so qwen4_engine.cu
 * compiles without ptxas overhead.
 */

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <stdint.h>
#include <stddef.h>
#include <vector>
#include <string>

#include "qwen4_config.h"
#include "qwen4_kernels.h"

namespace qwen4 {

static constexpr uint32_t DFLASH2_MAX_BLOCK      = 8u;
static constexpr uint32_t DFLASH2_MAX_DRAFT      = 7u; /* block_size - 1 */
static constexpr uint32_t DFLASH2_MAX_TAPS       = 8u;
static constexpr uint32_t DFLASH2_MAX_TOPK       = 32u;
static constexpr uint32_t DFLASH2_MAX_BATCH      = 4u;
static constexpr uint32_t DFLASH2_MAX_TREE         = 24u; /* Max total rows in forked tree verify (anchor + 23 nodes, 3-step gamma=21) */
static constexpr uint32_t DFLASH2_MAX_CHAIN_DRAFT  = 21u; /* 3 x 7 chained draft tokens (Step-1 + Step-2 + Step-3) */
static constexpr uint32_t DFLASH2_MAX_BATCH_W      = 16u; /* Max verify width W=kd+1 for chained batched B=2..4 (kd<=14) & sampled c1 */
static constexpr uint32_t DFLASH2_MAX_BATCH_DRAFT  = 14u; /* 7 Step-1 + 7 chained Step-2 drafts for batched B=2..4 & sampled c1 */
static constexpr uint32_t DFLASH2_MAX_TREE_CANDS   = 51u; /* 16 Step-1 + 14 Step-2 + 14 Step-3 + 7 Branch B/B'/B'' (2-ckpt DFS order) */
static constexpr uint32_t DFLASH2_MAX_DRAFT_DISTS  = DFLASH2_MAX_TREE; /* >=24 per-slot Leviathan draft dist capacity (zero OOB) */
static constexpr uint32_t DFLASH2_DEFAULT_SHORTLIST = 65536u; /* L2-resident static BPE shortlist (16.8 MB 1-bit plane0 < 24 MiB L2) */
static constexpr uint32_t DFLASH2_MAX_SUPP          = 512u;   /* Per-sequence dynamic rare/CJK/code/needle supplement */
static constexpr uint32_t DFLASH2_SPECIAL_START     = 248044u;
static constexpr uint32_t DFLASH2_SPECIAL_END       = 248077u;
static constexpr uint32_t DFLASH2_LEVIATHAN_MAX_K   = 20u;    /* Compact Top-Kd support for lossless Leviathan residual verify */

/* Sparse 14-branch CUDA Conditional SWITCH bucket table covering T in [1..24] (fewer branches than 16!). */
static constexpr uint32_t DFLASH2_TREE_SWITCH_BRANCHES = 14u;
static constexpr uint32_t DFLASH2_TREE_SWITCH_T[DFLASH2_TREE_SWITCH_BRANCHES] = {
    1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 10u, 12u, 14u, 16u, 20u, 24u
};

#ifdef __CUDACC__
#define DF2_INLINE_HD static inline __host__ __device__
#else
#define DF2_INLINE_HD static inline
#endif

DF2_INLINE_HD uint32_t dflash2_tree_T_to_switch_branch(uint32_t T) {
    if (T <= 8u)  return (T > 0u) ? (T - 1u) : 0u; /* T=1..8   -> branches 0..7 */
    if (T <= 10u) return 8u;                       /* T=9..10  -> branch 8  (T=10) */
    if (T <= 12u) return 9u;                       /* T=11..12 -> branch 9  (T=12) */
    if (T <= 14u) return 10u;                      /* T=13..14 -> branch 10 (T=14) */
    if (T <= 16u) return 11u;                      /* T=15..16 -> branch 11 (T=16) */
    if (T <= 20u) return 12u;                      /* T=17..20 -> branch 12 (T=20) */
    return 13u;                                    /* T=21..24 -> branch 13 (T=24) */
}

DF2_INLINE_HD uint32_t dflash2_tree_switch_branch_to_T(uint32_t br) {
    if (br < 8u)   return br + 1u;
    if (br < 12u)  return 10u + ((br - 8u) << 1);
    if (br == 12u) return 20u;
    return DFLASH2_MAX_TREE;
}

/* Host-side calibrated GB10 batched B=2..4 round cost (ms) for kd in [0..14].
 * post24b=true reflects Sprint 24B lm_head_q2 (~0.85 ms flat across T=1..32);
 * post24b=false preserves legacy pre-24B pruned-FP8 cost curves for clean A/B. */
static inline float dflash2_batch_cost_ms(uint32_t B, uint32_t kd, bool gdn_bf16, bool post24b = true) {
    const uint32_t idx = (kd <= DFLASH2_MAX_BATCH_DRAFT) ? kd : DFLASH2_MAX_BATCH_DRAFT;
    if (post24b) {
        constexpr float kB2Bf16[DFLASH2_MAX_BATCH_DRAFT + 1u] = {
            13.40f, 16.80f, 18.50f, 20.40f, 22.10f, 23.70f, 25.10f, 26.40f,
            27.30f, 28.15f, 28.95f, 29.75f, 30.55f, 31.35f, 32.15f
        };
        constexpr float kB3Bf16[DFLASH2_MAX_BATCH_DRAFT + 1u] = {
            14.80f, 18.40f, 20.40f, 22.60f, 24.70f, 26.70f, 28.40f, 30.00f,
            31.30f, 32.55f, 33.80f, 35.05f, 36.30f, 37.55f, 38.80f
        };
        constexpr float kB4Bf16[DFLASH2_MAX_BATCH_DRAFT + 1u] = {
            16.20f, 20.10f, 22.30f, 25.10f, 27.60f, 29.90f, 31.90f, 33.80f,
            35.40f, 37.00f, 38.60f, 40.20f, 41.80f, 43.40f, 45.00f
        };
        constexpr float kB2Fp32[DFLASH2_MAX_BATCH_DRAFT + 1u] = {
            13.95f, 17.45f, 19.25f, 21.25f, 23.05f, 24.75f, 26.25f, 27.65f,
            28.60f, 29.50f, 30.35f, 31.20f, 32.05f, 32.90f, 33.75f
        };
        constexpr float kB3Fp32[DFLASH2_MAX_BATCH_DRAFT + 1u] = {
            15.55f, 19.35f, 21.50f, 23.85f, 26.10f, 28.25f, 30.10f, 31.85f,
            33.25f, 34.60f, 35.95f, 37.30f, 38.65f, 40.00f, 41.35f
        };
        constexpr float kB4Fp32[DFLASH2_MAX_BATCH_DRAFT + 1u] = {
            17.20f, 21.40f, 23.80f, 26.85f, 29.60f, 32.15f, 34.35f, 36.45f,
            38.20f, 39.95f, 41.70f, 43.45f, 45.20f, 46.95f, 48.70f
        };
        if (B <= 2u) return gdn_bf16 ? kB2Bf16[idx] : kB2Fp32[idx];
        if (B == 3u) return gdn_bf16 ? kB3Bf16[idx] : kB3Fp32[idx];
        return gdn_bf16 ? kB4Bf16[idx] : kB4Fp32[idx];
    }
    constexpr float kLegB2Bf16[DFLASH2_MAX_BATCH_DRAFT + 1u] = {
        14.50f, 19.60f, 21.80f, 24.80f, 27.60f, 30.20f, 32.60f, 34.90f,
        35.80f, 36.70f, 37.55f, 38.40f, 39.25f, 40.10f, 40.95f
    };
    constexpr float kLegB4Bf16[DFLASH2_MAX_BATCH_DRAFT + 1u] = {
        18.00f, 23.15f, 24.81f, 29.19f, 31.90f, 34.73f, 36.55f, 38.89f,
        40.20f, 41.50f, 42.80f, 44.10f, 45.40f, 46.70f, 48.00f
    };
    constexpr float kLegB2Fp32[DFLASH2_MAX_BATCH_DRAFT + 1u] = {
        15.10f, 20.40f, 22.70f, 25.80f, 28.70f, 31.40f, 33.90f, 36.30f,
        37.25f, 38.20f, 39.15f, 40.10f, 41.05f, 42.00f, 42.95f
    };
    constexpr float kLegB4Fp32[DFLASH2_MAX_BATCH_DRAFT + 1u] = {
        19.20f, 25.20f, 27.10f, 31.80f, 34.80f, 37.90f, 40.00f, 42.60f,
        44.00f, 45.40f, 46.80f, 48.20f, 49.60f, 51.00f, 52.40f
    };
    if (B <= 2u) return gdn_bf16 ? kLegB2Bf16[idx] : kLegB2Fp32[idx];
    return gdn_bf16 ? kLegB4Bf16[idx] : kLegB4Fp32[idx];
}

#undef DF2_INLINE_HD

/* Cached runtime env controls for lossless per-slot Leviathan sampled DFlash2 proposal shaping:
 *   SPARKLES_DF2_LEVIATHAN_SHAPE (1=shaped Top-Kd stochastic Leviathan [default ON], 0=opt-out greedy point-mass)
 *   SPARKLES_DF2_DRAFT_TAU       (slot-0 temperature multiplier on target temp, default 1.0)
 *   SPARKLES_DF2_SLOT_TAU_SLOPE  (per-slot additive multiplier delta across slots 0..K-1, default 0.02)
 *   SPARKLES_DF2_DRAFT_TOPK      (explicit cap K_d in [1..20], 0=auto min(target_top_k, 16) or 16)
 *   SPARKLES_DF2_DRAFT_PRESENCE  (1=apply target presence_penalty to draft candidates, default 1) */
struct DFlash2LeviathanEnvConfig {
    bool     enabled        = true;
    float    draft_tau      = 1.0f;
    float    slot_tau_slope = 0.02f;
    uint32_t draft_topk     = 0u;
    bool     apply_presence = true;
};

bool                      dflash2_leviathan_shape_enabled();
DFlash2LeviathanEnvConfig dflash2_get_leviathan_env_config();
bool                      dflash2_cost_model_post24b();    /* SPARKLES_DF2_COST_MODEL (1=post-24B Q2 [default], 0=legacy) */
bool                      dflash2_sampled_chain_enabled(); /* SPARKLES_DF2_SAMPLED_CHAIN (1=Step-2 sampled c1 [default], 0=off) */

/* Exact compact Top-Kd (Kd <= 20) draft proposal distribution for one draft slot (176 B/slot).
 * When k_eff == 0, target verification falls back to exact greedy point-mass q(x) = 1[x == dtok]. */
struct DFlash2DraftDist {
    int32_t  cand_id[DFLASH2_LEVIATHAN_MAX_K];
    float    cand_prob[DFLASH2_LEVIATHAN_MAX_K];
    uint32_t k_eff;
    int32_t  chosen_tok;
    float    chosen_prob;
    uint32_t _pad;
};

/* Device-resident per-session stochastic draft-shaping control read inside captured draft CUDA graphs. */
struct DFlash2DraftSampleCfg {
    uint32_t        active;
    float           target_temp;
    float           target_top_p;
    float           target_min_p;
    uint32_t        target_top_k;
    uint64_t        seed;
    uint64_t        counter;
    float           draft_tau;
    float           slot_tau_slope;
    uint32_t        draft_topk;
    float           presence_penalty;
    uint32_t        presence_slot;
    uint32_t        presence_words;
    uint32_t        apply_presence;
    const uint32_t* d_presence_bits;
    uint32_t        extra_pres_cnt;
    int32_t         extra_pres_tok[DFLASH2_MAX_BATCH_W];
};

/* Configure default draft shortlist vocab for newly loaded DFlash2 instances (0 = full 248K head). */
void     dflash2_set_default_shortlist_vocab(uint32_t vocab_limit);
uint32_t dflash2_get_default_shortlist_vocab();

struct DFlash2Config {
    uint32_t hidden_size         = 2048u;
    uint32_t intermediate_size   = 6144u;
    uint32_t num_layers          = 5u;
    uint32_t num_attention_heads = 16u;
    uint32_t num_kv_heads        = 2u;
    uint32_t head_dim            = 128u;
    uint32_t vocab_size          = 248320u;
    uint32_t sliding_window      = 2048u;
    bool     use_sliding_window  = true;
    bool     is_causal           = true;
    float    rms_norm_eps        = 1e-6f;
    float    rope_theta          = 10000000.0f;

    uint32_t block_size          = 8u;
    int32_t  mask_token_id       = 248077;
    uint32_t conv_kernel_size    = 2u;
    uint32_t conv_group_size     = 16u;
    uint32_t selector_rank       = 256u;
    uint32_t selector_top_k      = 16u;
    float    output_multiplier   = 1.0f;
    float    final_logit_softcap = 0.0f;
    bool     shift_label         = false;
    std::vector<uint32_t> target_layer_ids;

    uint32_t num_taps()        const { return (uint32_t)target_layer_ids.size(); }
    uint32_t num_draft()       const { return block_size > 1u ? block_size - 1u : 0u; }
    uint32_t q_dim()           const { return num_attention_heads * head_dim; }
    uint32_t kv_dim()          const { return num_kv_heads * head_dim; }
    uint32_t conv_num_groups() const { return conv_group_size > 0u ? (hidden_size / conv_group_size) : 0u; }
    uint32_t conv_proj_out()   const { return 2u * conv_kernel_size * conv_num_groups(); }
    uint32_t ring_slots(uint32_t max_ctx) const {
        if (use_sliding_window && sliding_window > 0u) return sliding_window;
        return max_ctx > block_size ? max_ctx : block_size;
    }
};

struct DFlash2DeviceParams {
    int32_t  block_ids[DFLASH2_MAX_BLOCK];     /* [anchor, mask, ..., mask] */
    int64_t  prefix_len;                       /* current KV length before anchor */
    int32_t  draft_tokens[DFLASH2_MAX_TREE];   /* output draft tokens [0..6] Step-1, [7..13] Step-2, [14..20] Step-3 */
    float    slot_prob[DFLASH2_MAX_TREE];      /* per-slot selector top-1 prob [0..20] */
    int32_t  draft_count;
    uint32_t recommended_kd;                   /* confidence-optimal linear verify width in [0..14] */
    float    slot0_prob;                       /* top-1 selector softmax probability on draft slot 0 */
    float    best_rate;                        /* expected tok/ms for recommended_kd */
    /* Multi-branch forked candidate tree (51 nodes in canonical 2-ckpt DFS order, sorted by joint prob in tree_order) */
    int32_t  tree_cand_tok[DFLASH2_MAX_TREE_CANDS];
    float    tree_cand_prob[DFLASH2_MAX_TREE_CANDS];
    int8_t   tree_cand_par[DFLASH2_MAX_TREE_CANDS]; /* parent cid in [-1..50] (-1 = root anchor) */
    uint8_t  tree_cand_dep[DFLASH2_MAX_TREE_CANDS]; /* depth from root in [1..21] */
    uint8_t  tree_order[DFLASH2_MAX_TREE_CANDS];    /* cid permutation sorted by descending joint prob */
    uint32_t tree_num_cands;                        /* valid entries in tree_cand_* (<= 51) */
    uint32_t tree_opt_T;                            /* unconstrained optimal tree verify T in [1..DFLASH2_MAX_TREE] */
    float    tree_opt_rate;
    uint32_t active_vocab;                          /* active Pass-1 vocab bound (shortlist or full 248K escalation) */
    /* Chained 2-Step & 3-Step Adaptive DFlash2 (kd = 8..21 inside 24-row sparse 14-branch SWITCH verify) */
    int32_t  chain_block_ids[DFLASH2_MAX_TREE];     /* [anchor, a1..a7, MASK*8] (Step-2) or [anchor, a1..a14, MASK*7] (Step-3) */
    uint32_t chain_allowed;                         /* 1 = allow Step-2 chaining (greedy tree or sampled linear), 0 = disabled */
    uint32_t chain_triggered;                       /* 1 = Step-2 ran this cycle, 0 = skipped */
    float    step1_chain_prob;                      /* Step-1 damped joint prob prod(0.95*p_i) */
    float    step1_raw_chain_prob;                  /* Step-1 undamped joint prob prod(p_i) */
    float    step1_min_slot_p;                      /* min_{i=0..6} Step-1 slot softmax prob */
    uint32_t chain3_allowed;                        /* 1 = greedy tree mode allows Step-3 chaining (gamma=21), 0 = Step-2 cap */
    uint32_t chain3_triggered;                      /* 1 = Step-3 ran this cycle, 0 = skipped */
    float    step2_chain_prob;                      /* Step-2 damped 7-slot joint prob prod(damp*p2_i) */
    float    step2_raw_chain_prob;                  /* Step-2 undamped 7-slot joint prob prod(p2_i) */
    float    step2_min_slot_p;                      /* min_{i=0..6} Step-2 slot softmax prob */
    uint64_t chain_trigger_count;                   /* cumulative Step-2 triggers (device counter) */
    uint64_t chain_eval_count;                      /* cumulative Step-1 evals with chain_allowed==1 */
    uint64_t chain3_trigger_count;                  /* cumulative Step-3 triggers (device counter) */
    uint64_t chain3_eval_count;                     /* cumulative Step-2 evals with chain3_allowed==1 */
};

struct DFlash2PolicyResult {
    uint32_t recommended_kd = 1u;
    float    slot0_prob     = 1.0f;
    float    best_rate      = 0.0f;
};

struct DFlash2VerifyState {
    int32_t  vtoks[DFLASH2_MAX_BATCH_W];       /* [0] = anchor, [1..kd] = drafts (kd <= 14 for sampled Step-2) */
    int32_t  ver_argmax[DFLASH2_MAX_BATCH_W];  /* [0..kd] = target verify argmax */
    uint32_t pos0;
    uint32_t kd;
    uint32_t n_acc;                            /* accepted drafts in [0..kd] */
    int32_t  bonus_tok;                        /* ver_argmax[n_acc] */
    int32_t  rope_delta;                       /* signed M-RoPE offset for target verify */
    uint32_t ignore_eos;                       /* 1 = do not truncate speculative acceptance on EOS */
};

/* Device-resident ping-pong state for 100% lossless lazy double-buffered GDN commit on c1 DFlash2
 * (linear + 37-node tree + CUDA 13.5 Conditional SWITCH/IF graphs; unified 16-row stride per bank). */
struct DFlash2LazyGdnState {
    uint32_t pending;                           /* 0 = clean, 1..DFLASH2_MAX_TREE = pending steps to commit */
    uint32_t bank;                              /* 0 or 1: ping-pong bank holding pending recovery */
    uint32_t is_tree;                           /* 0 = linear 0..pending-1, 1 = tree path[bank][0..pending-1] */
    uint32_t _pad;
    uint8_t  path[2][DFLASH2_MAX_TREE];         /* committed tree row indices per bank */
};

struct DFlash2SwitchInput {
    int32_t  anchor_token;
    uint32_t pos0;
    uint32_t kd_min;
    uint32_t kd_max;
    int32_t  rope_delta;
    uint32_t ignore_eos;
};

struct DFlash2TreeVerifyState {
    int32_t  vtoks[DFLASH2_MAX_TREE];
    int32_t  ver_argmax[DFLASH2_MAX_TREE];
    int8_t   parent[DFLASH2_MAX_TREE];                       /* parent row in [-1..row-1] */
    uint8_t  depth[DFLASH2_MAX_TREE];                        /* depth from pos0 in [0..15] */
    uint8_t  anc_row[DFLASH2_MAX_TREE][DFLASH2_MAX_TREE];    /* anc_row[row][d] = ancestor row at depth d */
    uint8_t  gdn_save_slot[DFLASH2_MAX_TREE];                /* 0..3 or 255 */
    int8_t   gdn_restore_slot[DFLASH2_MAX_TREE];             /* 0..3 or -1 */
    uint8_t  commit_rows[DFLASH2_MAX_TREE];                  /* winning accepted path row indices [0..n_acc] */
    int32_t  accepted_tokens[DFLASH2_MAX_TREE];              /* emitted tokens ver_argmax[commit_rows[0..n_acc]] */
    uint32_t pos0;
    uint32_t T_tot;                                          /* total verified rows in [1..DFLASH2_MAX_TREE] */
    uint32_t n_acc;                                          /* accepted draft tokens in [0..15] */
    int32_t  bonus_tok;                                      /* ver_argmax[commit_rows[n_acc]] */
    float    pred_exp_acc;                                   /* expected accepted draft tokens for online EWMA calibration */
    int32_t  rope_delta;                                     /* signed M-RoPE offset for target tree verify */
    uint32_t ignore_eos;                                     /* 1 = do not truncate speculative acceptance on EOS */
};

struct DFlash2TreeSwitchInput {
    int32_t  anchor_token;
    uint32_t pos0;
    uint32_t kd_max;                                         /* max tree depth (<= 7 for DFlash2, <= 15 for suffix burst) */
    uint32_t tree_T_min;                                     /* min total verify rows (1 or 2) */
    uint32_t tree_T_max;                                     /* max total verify rows (<= DFLASH2_MAX_TREE) */
    uint32_t suffix_kd;                                      /* 0 = DFlash2 tree, 1..15 = linear suffix burst */
    uint32_t gdn_state_bf16;                                 /* 1 = calibrated BF16-GDN cost curve, 0 = FP32-GDN */
    float    prob_cal;                                       /* online EWMA calibration multiplier (<=0 -> 1.0) */
    int32_t  suffix_toks[DFLASH2_MAX_TREE - 1u];             /* suffix burst draft tokens [0..suffix_kd-1] */
    int32_t  rope_delta;                                     /* signed M-RoPE offset for target tree verify */
    uint32_t ignore_eos;                                     /* 1 = do not truncate speculative acceptance on EOS */
};

struct DFlash2QsaTreeCommitArgs {
    void* const*        k_caches;      /* [num_qsa] */
    void* const*        v_caches;      /* [num_qsa] */
    float* const*       k_scales;      /* [num_qsa] */
    float* const*       v_scales;      /* [num_qsa] */
    uint8_t* const*     k_bscales;     /* [num_qsa] */
    uint8_t* const*     v_bscales;     /* [num_qsa] */
    float* const*       ik_caches;     /* [num_qsa] */
    void* const*        block_keys;    /* [num_qsa] */
    float* const*       block_scales;  /* [num_qsa] */
    const float* const* idx_k_norms;   /* [num_qsa] */
    const void*         tree_k;        /* [num_qsa, DFLASH2_MAX_TREE, Hkv, kv_row_bytes] */
    const void*         tree_v;
    const float*        tree_ks;       /* [num_qsa, DFLASH2_MAX_TREE, Hkv] */
    const float*        tree_vs;
    const uint8_t*      tree_kbs;      /* [num_qsa, DFLASH2_MAX_TREE, Hkv, D/16] */
    const uint8_t*      tree_vbs;
    const float*        tree_ik;       /* [num_qsa, DFLASH2_MAX_TREE, Di] */
    uint32_t            num_qsa;
    uint32_t            Hkv;
    uint32_t            D;
    uint32_t            Di;
    uint32_t            ratio;
    uint32_t            ik_ring_mask;
    int                 kv_mode;       /* 0=FP16, 1=FP8, 2=NVFP4 */
    bool                idx_fp8;
    float               rms_norm_eps;
    RopeArgs            rope;
    const int32_t*      page_table;    /* slot-0 physical page table when paged_kv, else nullptr */
};

struct DFlash2BatchParams {
    int32_t  block_ids[DFLASH2_MAX_BATCH * DFLASH2_MAX_BLOCK];        /* [B, 8]: s*8 + [anchor, mask..mask] */
    int64_t  prefix_len[DFLASH2_MAX_BATCH];                           /* [B] current KV length before anchor */
    int32_t  draft_tokens[DFLASH2_MAX_BATCH * DFLASH2_MAX_BATCH_W];   /* [B, 16]: s*16 + [0..6] Step-1, [7..13] Step-2 */
    float    slot_prob[DFLASH2_MAX_BATCH * DFLASH2_MAX_BATCH_W];      /* [B, 16]: selector top-1 prob per slot */
    uint32_t recommended_kd[DFLASH2_MAX_BATCH];                       /* [B] */
    float    slot0_prob[DFLASH2_MAX_BATCH];                           /* [B] */
    float    best_rate[DFLASH2_MAX_BATCH];                            /* [B] */
    uint32_t active_vocab;                                            /* active Pass-1 vocab bound for batch draft */
    /* Chained 2-Step Adaptive Batched DFlash2 (kd = 8..14 for CLI B=2..4) */
    int32_t  chain_block_ids[DFLASH2_MAX_BATCH * DFLASH2_MAX_BATCH_W];/* [B, 16]: s*16 + [anchor, a1..a7, MASK*8] */
    uint32_t chain_allowed;                                           /* 1 = allow batched Step-2, 0 = kd<=7 only */
    uint32_t chain_triggered;                                         /* 1 = batched Step-2 ran this cycle */
    uint64_t chain_trigger_count;
    uint64_t chain_eval_count;
};

struct DFlash2BatchVerifyState {
    int32_t  vtoks[DFLASH2_MAX_BATCH * DFLASH2_MAX_BATCH_W];          /* step-major: [d * B + s], d in [0..14] */
    int32_t  ver_argmax[DFLASH2_MAX_BATCH * DFLASH2_MAX_BATCH_W];     /* step-major: [d * B + s] */
    uint32_t pos0[DFLASH2_MAX_BATCH];
    uint32_t n_acc[DFLASH2_MAX_BATCH];
    int32_t  bonus_tok[DFLASH2_MAX_BATCH];
    uint32_t kd;
    uint32_t B;
    float    pred_exp_acc;                                            /* total expected accepted draft tokens across active sessions */
    int32_t  rope_delta[DFLASH2_MAX_BATCH];                           /* per-session signed M-RoPE offset */
    uint32_t ignore_eos_mask;                                         /* bit s set => slot s ignores EOS during spec accept */
};

struct DFlash2BatchSwitchInput {
    uint32_t B;
    uint32_t active_mask;                                             /* bit s set if session s is active */
    uint32_t kd_min;
    uint32_t kd_max;
    uint32_t use_dflash2;                                             /* 1 = read drafts/probs from d_batch_params, 0 = suffix only */
    uint32_t gdn_state_bf16;                                          /* 1 = calibrated BF16-GDN cost curve */
    float    prob_cal;                                                /* online EWMA calibration multiplier */
    uint32_t pos0[DFLASH2_MAX_BATCH];
    int32_t  anchor_toks[DFLASH2_MAX_BATCH];
    uint32_t has_suffix[DFLASH2_MAX_BATCH];
    uint32_t suffix_cnt[DFLASH2_MAX_BATCH];
    int32_t  suffix_toks[DFLASH2_MAX_BATCH][DFLASH2_MAX_BATCH_DRAFT];
    int32_t  rope_delta[DFLASH2_MAX_BATCH];
    uint32_t ignore_eos_mask;
};

struct DFlash2State;

/* Load DFlash2 checkpoint from <dir> (config.json + model.safetensors) onto GPU.
 * If quant_nvfp4 is true, quantizes all 5 layers' qkv/o/gate_up/down to NVFP4 (and fc/conv/selector to FP8_ROW).
 * Otherwise if quant_fp8 is true, quantizes all dense projections to FP8_ROW on GPU. */
DFlash2State* dflash2_load(
    const char* dir_path,
    bool quant_fp8,
    bool use_cuda_graph,
    uint32_t max_ctx,
    const WeightTensor& target_embed,
    const WeightTensor& target_lm_head,
    cublasHandle_t cublas,
    cudaStream_t stream,
    uint64_t* out_gpu_bytes = nullptr,
    const uint4* pruned_plane01 = nullptr,
    const float4* pruned_meta01 = nullptr,
    bool quant_nvfp4 = false,
    uint32_t max_batch = 1u);

void dflash2_free(DFlash2State* st);
void dflash2_reset(DFlash2State* st, cudaStream_t stream);
void dflash2_reset_session(DFlash2State* st, uint32_t sess, cudaStream_t stream);
void dflash2_clear_draft_dists_session(DFlash2State* st, uint32_t sess, cudaStream_t stream);
const DFlash2Config& dflash2_config(const DFlash2State* st);
uint32_t dflash2_shortlist_vocab(const DFlash2State* st);

/* Observe device-resident prompt/accepted tokens into session's 512-token dynamic supplement. */
void dflash2_observe_tokens_session(
    DFlash2State* st,
    uint32_t sess,
    const int32_t* d_tokens,
    uint32_t count,
    cudaStream_t stream);

/* Commit target hidden-state taps [rows, num_taps * hidden] BF16 into DFlash2 KV ring starting at start_pos. */
bool dflash2_commit_taps(
    DFlash2State* st,
    const __nv_bfloat16* d_taps,
    uint32_t rows,
    int64_t start_pos,
    cudaStream_t stream);

bool dflash2_commit_taps_session(
    DFlash2State* st,
    uint32_t sess,
    const __nv_bfloat16* d_taps,
    uint32_t rows,
    int64_t start_pos,
    cudaStream_t stream);

/* Batched B in [2, 4] DFlash2 draft pass (weight-shared SM121 TC + CUDA Graph).
 * When allow_chain is true, conditionally executes chained Step-2 on GPU via CUDA 13.5 IF graph. */
bool dflash2_propose_batch(
    DFlash2State* st,
    uint32_t B,
    const int32_t* h_anchor_tokens,
    const int64_t* h_prefix_lens,
    cudaStream_t stream,
    bool allow_chain = false);

/* Lossless Leviathan sampled batched B in [2, 4] DFlash2 draft pass.
 * Per-session heterogeneous: greedy sessions (or when SPARKLES_DF2_LEVIATHAN_SHAPE=0) stay point-mass (k_eff=0);
 * stochastic sessions sample from exact calibrated Top-Kd q_j and populate dflash2_batch_draft_dists_dev(st). */
bool dflash2_propose_batch_sampled(
    DFlash2State* st,
    uint32_t B,
    const int32_t* h_anchor_tokens,
    const int64_t* h_prefix_lens,
    const SamplingRowParams* h_sampling,
    const uint32_t* d_presence_bits,
    uint32_t presence_words,
    cudaStream_t stream,
    bool allow_chain = false);

const DFlash2DraftDist* dflash2_batch_draft_dists_dev(const DFlash2State* st);

void dflash2_get_batch_chain_stats(
    DFlash2State* st,
    uint64_t* out_triggers,
    uint64_t* out_evals,
    cudaStream_t stream);

bool dflash2_read_batch_drafts_and_policy(
    DFlash2State* st,
    uint32_t B,
    DFlash2BatchParams* h_out,
    cudaStream_t stream);

/* Batched CUDA-Graph-safe tap commit from step-major verify taps [B*(kd+1), num_taps*E] using d_bvst->n_acc[s]. */
bool dflash2_commit_taps_batch_from_vst(
    DFlash2State* st,
    const DFlash2BatchVerifyState* d_bvst,
    const __nv_bfloat16* d_taps_step_major,
    uint32_t B,
    uint32_t kd,
    cudaStream_t stream,
    bool prep_next_draft = false,
    bool allow_chain = false);

/* Launch captured B-session draft pass directly (when d_batch_params was already populated on GPU). */
bool dflash2_launch_draft_batch_only(DFlash2State* st, uint32_t B, cudaStream_t stream);

/* Query whether B-session batch draft CUDA Graph is ready for zero-sync 1-round-ahead overlap. */
bool dflash2_batch_overlap_ready(const DFlash2State* st, uint32_t B);

/* Zero-sync 1-round-ahead serving B=2..4 overlap helper: commits accepted taps from d_bvst,
 * populates next-round d_batch_params on GPU from d_bvst->ver_argmax[n_acc[s]*B+s], and immediately
 * launches captured batch_draft_graph_exec[B] asynchronously (ZERO host sync!). */
bool dflash2_commit_taps_batch_and_draft_async_from_vst(
    DFlash2State* st,
    const DFlash2BatchVerifyState* d_bvst,
    const __nv_bfloat16* d_taps_step_major,
    uint32_t B,
    uint32_t kd,
    cudaStream_t stream,
    bool allow_chain = false);

/* Non-SWITCH eager companion to launch_dflash2_batch_switch_select_prep (zero host sync between draft & verify). */
void launch_dflash2_batch_prep_eager(
    DFlash2BatchVerifyState* d_bvst,
    const DFlash2State* st,
    const DFlash2BatchSwitchInput* d_sw_in,
    cudaStream_t stream);

#if CUDART_VERSION >= 12080
/* Head kernel for batched B in [2,4] CUDA Conditional SWITCH verify graph (zero host sync between draft & verify!). */
void launch_dflash2_batch_switch_select_prep(
    cudaGraphConditionalHandle cond_handle,
    DFlash2BatchVerifyState* d_bvst,
    const DFlash2State* st,
    const DFlash2BatchSwitchInput* d_sw_in,
    cudaStream_t stream);
#endif

/* Run 5-layer DFlash2 draft pass (uses captured CUDA Graph when enabled).
 * Writes drafted tokens into dflash2_draft_tokens_dev(st) [0..num_draft-1].
 * When allow_chain is true and chained 2-step drafting is enabled, conditionally runs Step-2 on GPU. */
bool dflash2_propose(
    DFlash2State* st,
    int32_t anchor_token,
    int64_t prefix_len,
    cudaStream_t stream,
    bool allow_chain = false);

/* Lossless Leviathan sampled c1 DFlash2 draft pass (reuses captured draft CUDA Graph!).
 * When sampling is greedy or SPARKLES_DF2_LEVIATHAN_SHAPE=0, behaves identically to dflash2_propose (0% greedy overhead).
 * Otherwise samples per-slot from calibrated Top-Kd q_j and writes exact q_j into dflash2_draft_dists_dev(st). */
bool dflash2_propose_sampled(
    DFlash2State* st,
    int32_t anchor_token,
    int64_t prefix_len,
    const SamplingRowParams* sampling,
    const uint32_t* d_presence_bits,
    uint32_t presence_words,
    cudaStream_t stream,
    bool allow_chain = false);

/* Device pointer to c1 per-slot draft proposal distributions [DFLASH2_MAX_DRAFT_DISTS] (24 slots). */
const DFlash2DraftDist* dflash2_draft_dists_dev(const DFlash2State* st);

/* Query chained 2-step / 3-step DFlash2 enablement & cumulative GPU trigger counters. */
bool     dflash2_chain_enabled(const DFlash2State* st);
uint32_t dflash2_max_chain_steps(const DFlash2State* st);
void dflash2_get_chain_stats(
    DFlash2State* st,
    uint64_t* out_triggers,
    uint64_t* out_evals,
    cudaStream_t stream);
void dflash2_get_chain3_stats(
    DFlash2State* st,
    uint64_t* out_triggers,
    uint64_t* out_evals,
    cudaStream_t stream);
void dflash2_reset_chain_stats(DFlash2State* st, cudaStream_t stream);

/* Access device pointer to drafted tokens [DFLASH2_MAX_BLOCK] and host pinned readback helpers. */
const int32_t* dflash2_draft_tokens_dev(const DFlash2State* st);
bool dflash2_copy_drafts_to_host(DFlash2State* st, int32_t* host_out, uint32_t count, cudaStream_t stream);
uint32_t dflash2_read_recommended_kd(DFlash2State* st, cudaStream_t stream);
DFlash2PolicyResult dflash2_read_policy(DFlash2State* st, cudaStream_t stream);

/* Device-side graphed tap commit (n_acc+1 rows from d_vst) + next-round draft params setup (zero host sync!). */
bool dflash2_commit_taps_from_vst_and_prep(
    DFlash2State* st,
    const DFlash2VerifyState* d_vst,
    const __nv_bfloat16* d_taps,
    cudaStream_t stream);

/* Launch captured 5-layer draft pass directly (when d_params was already populated on GPU). */
bool dflash2_launch_draft_only(DFlash2State* st, cudaStream_t stream);

#if CUDART_VERSION >= 12080
/* Head kernel for CUDA Conditional SWITCH verify graph: clamps recommended_kd, populates d_vst & d_ctrl, sets switch handle. */
void launch_dflash2_switch_select_prep(
    cudaGraphConditionalHandle cond_handle,
    DFlash2VerifyState* d_vst,
    const DFlash2State* st,
    const DFlash2SwitchInput* d_sw_in,
    DecodeControl* d_ctrl,
    cudaStream_t stream);
#endif

/* ============================================================================
 * Target Engine Tap-Extraction & T<=8 Compact Verify/Rollback Kernels
 * ============================================================================ */

/* Contract Qwen4 4-stream HC state d_R [T, hc, E] (FP32) by mean over hc into BF16 taps [T, num_taps, E]. */
void launch_dflash2_hc_contract_to_tap(
    const void* d_R,
    __nv_bfloat16* d_taps,
    uint32_t T,
    uint32_t E,
    uint32_t hc,
    uint32_t num_taps,
    uint32_t tap_slot,
    cudaStream_t stream,
    bool r_is_bf16 = false);

/* Read-only verify PLE hash+gather for T <= 8 (does NOT mutate ple_prev). */
void launch_dflash2_ple_hash_gather_verify(
    bool is_fp8,
    uint64_t* d_row_ids,
    float* ple_emb,
    const int32_t* ple_prev,
    const void* ple_table,
    const __half* ple_scales,
    const int32_t* d_tokens,
    const int64_t* multipliers,
    const int64_t* head_offsets,
    const int64_t* head_vocabs,
    uint32_t T,
    uint32_t ngram_size,
    uint32_t heads_per_ngram,
    uint32_t n_heads,
    uint32_t row_dim,
    int32_t ple_eos_id,
    cudaStream_t stream);

/* Read-only verify PLE conv for T <= 8 (does NOT mutate ple_hist; saves normed into d_saved_normed). */
void launch_dflash2_ple_conv_verify(
    float* R_buf,
    const float* ple_gated,
    const float* ple_normed,
    const float* ple_hist,
    float* d_saved_normed,
    const float* conv1d_w,
    uint32_t T,
    uint32_t hc_dim,
    uint32_t conv_k,
    uint32_t dilation,
    cudaStream_t stream);

/* Read-only verify GDN conv1d+SiLU for T <= 8 (does NOT mutate lin_hist; saves raw qkv into d_saved_raw). */
void launch_dflash2_gdn_conv_silu_verify(
    float* qkv,
    const float* lin_hist,
    float* d_saved_raw,
    const float* conv1d_w,
    uint32_t T,
    uint32_t conv_dim,
    uint32_t conv_k,
    cudaStream_t stream);

/* On-GPU greedy accept evaluation for verify T = kd + 1 (kd in 1..7).
 * When eos0/eos1 >= 0, stops accepting BEFORE committing EOS into KV/GDN state so EOS is always
 * emitted as the final bonus token (preserving warm multi-turn / tool-call slots 100% of the time!). */
void launch_dflash2_eval_accept(
    DFlash2VerifyState* d_vst,
    uint32_t* d_n_acc,
    uint32_t kd,
    cudaStream_t stream,
    int32_t eos0 = -1,
    int32_t eos1 = -1);

/* Single-launch GDN rank-one state recovery for linear verify (default stride = DFLASH2_MAX_BLOCK = 8; pass DFLASH2_MAX_TREE for chained linear). */
bool launch_dflash2_gdn_commit_recovery(
    void* const* state_ptrs,
    const uint8_t* vhead_tiled,
    const float* rec_delta, /* [num_gdn_layers, rec_stride, Hv, D] */
    const float* rec_k,     /* [num_gdn_layers, rec_stride, Hk, D] */
    const float* rec_decay, /* [num_gdn_layers, rec_stride, Hv] */
    const uint32_t* d_n_acc,
    uint32_t num_gdn_layers,
    uint32_t Hk,
    uint32_t Hv,
    uint32_t Dl,
    cudaStream_t stream,
    bool state_bf16 = false,
    uint32_t rec_stride = DFLASH2_MAX_BLOCK);

/* Lossless lazy-commit-aware linear GDN scan for c1 DFlash2 verify (T<=8 or T=1 commit_inplace).
 * Commits any pending recovery from d_lazy_gdn->bank in FP32 registers before scanning into wr_bank = rd_bank ^ 1. */
bool launch_dflash2_gdn_scan_verify(
    float* d_lin_o,
    void* d_lin_state,
    const float* d_qkv,
    const float* d_ga,
    const float* d_gb,
    float* d_rec_delta_layer,        /* [2, DFLASH2_MAX_TREE, Hv, Dl] */
    float* d_rec_k_layer,            /* [2, DFLASH2_MAX_TREE, Hk, Dl] */
    float* d_rec_decay_layer,        /* [2, DFLASH2_MAX_TREE, Hv] */
    const DFlash2LazyGdnState* d_lazy_gdn,
    uint32_t T,
    uint32_t Hk,
    uint32_t Hv,
    uint32_t Dl,
    bool vhead_tiled,
    bool commit_inplace,
    cudaStream_t stream,
    bool state_bf16 = false);

/* 1-block 32-thread device-side lazy GDN pending markers & boundary flush launchers (CUDA-Graph safe). */
void launch_dflash2_mark_gdn_pending_linear(
    DFlash2LazyGdnState* d_lazy_gdn,
    const uint32_t* d_n_acc,
    cudaStream_t stream);

void launch_dflash2_mark_gdn_pending_tree(
    DFlash2LazyGdnState* d_lazy_gdn,
    const DFlash2TreeVerifyState* d_tvst,
    cudaStream_t stream);

void launch_dflash2_clear_gdn_pending(
    DFlash2LazyGdnState* d_lazy_gdn,
    cudaStream_t stream);

bool launch_dflash2_gdn_flush_pending(
    void* const* state_ptrs,
    const uint8_t* vhead_tiled,
    const float* rec_delta,          /* [num_gdn_layers, 2, DFLASH2_MAX_TREE, Hv, Dl] */
    const float* rec_k,              /* [num_gdn_layers, 2, DFLASH2_MAX_TREE, Hk, Dl] */
    const float* rec_decay,          /* [num_gdn_layers, 2, DFLASH2_MAX_TREE, Hv] */
    const DFlash2LazyGdnState* d_lazy_gdn,
    uint32_t num_gdn_layers,
    uint32_t Hk,
    uint32_t Hv,
    uint32_t Dl,
    cudaStream_t stream,
    bool state_bf16 = false);

/* Single-launch slide commit for GDN conv1d histories + PLE conv history + PLE prev tokens (n_commit = n_acc + 1). */
void launch_dflash2_commit_conv_ple(
    float** gdn_hist_ptrs,
    const float* gdn_saved_raw, /* [num_gdn_layers, gdn_saved_stride, conv_dim] */
    uint32_t num_gdn_layers,
    uint32_t conv_dim,
    uint32_t lin_conv_k,
    float* ple_hist,
    const float* ple_saved_normed, /* [gdn_saved_stride, hc_dim] */
    uint32_t hc_dim,
    uint32_t ple_hist_frames,
    int32_t* ple_prev,
    const int32_t* d_vtoks,
    uint32_t ple_ngram_size,
    const uint32_t* d_n_acc,
    cudaStream_t stream,
    uint32_t gdn_saved_stride = DFLASH2_MAX_BLOCK);

/* Set DecodeControl pos = pos0 from DFlash2VerifyState inside a CUDA Graph. */
void launch_dflash2_set_verify_ctrl(
    DecodeControl* ctrl,
    const DFlash2VerifyState* d_vst,
    cudaStream_t stream);

/* Populate DFlash2VerifyState on GPU directly from DFlash2 drafted tokens (zero host sync!). */
void launch_dflash2_prep_verify_from_draft(
    DFlash2VerifyState* d_vst,
    const int32_t* d_draft_tokens,
    int32_t anchor_token,
    uint32_t pos0,
    uint32_t kd,
    cudaStream_t stream,
    int32_t rope_delta = 0,
    uint32_t ignore_eos = 0u);

/* ============================================================================
 * Batched B in [2, 4] DFlash2/SuffixIndex Target Verify & Commit Launchers
 * Step-major layout: row = d * B + s for d in [0..kd], s in [0..B-1]
 * ============================================================================ */

void launch_batch_df_prep_verify_ctrls(
    BatchDecodeControl* d_bctrls,
    const DFlash2BatchVerifyState* d_bvst,
    uint32_t B,
    uint32_t kd,
    cudaStream_t stream);

void launch_batch_df_ple_hash_gather_verify(
    bool is_fp8,
    uint64_t* d_row_ids,
    float* ple_emb,
    const int32_t* ple_prev_all,
    const void* ple_table,
    const __half* ple_scales,
    const int32_t* d_vtoks,
    const int64_t* multipliers,
    const int64_t* head_offsets,
    const int64_t* head_vocabs,
    uint32_t B,
    uint32_t W,
    uint32_t ple_prev_stride,
    uint32_t ngram_size,
    uint32_t heads_per_ngram,
    uint32_t n_heads,
    uint32_t row_dim,
    int32_t ple_eos_id,
    cudaStream_t stream);

void launch_batch_df_ple_conv_verify(
    float* R_buf,
    const float* ple_gated,
    const float* ple_normed,
    const float* ple_hist_all,
    float* d_saved_normed,
    const float* conv1d_w,
    uint32_t B,
    uint32_t W,
    uint32_t hc_dim,
    uint64_t ple_hist_stride,
    cudaStream_t stream);

void launch_batch_df_gdn_conv_silu_verify(
    float* qkv,
    const float* lin_hist_all,
    float* d_saved_raw_layer,
    const float* conv1d_w,
    uint32_t B,
    uint32_t W,
    uint32_t conv_dim,
    uint64_t lin_hist_stride,
    cudaStream_t stream);

bool launch_batch_df_gdn_scan_verify(
    float* d_lin_o,
    const void* d_lin_state_all,
    const float* d_qkv,
    const float* d_ga,
    const float* d_gb,
    float* d_rec_delta_layer,
    float* d_rec_k_layer,
    float* d_rec_decay_layer,
    uint32_t B,
    uint32_t W,
    uint32_t Hk,
    uint32_t Hv,
    uint32_t Dl,
    bool vhead_tiled,
    uint64_t lin_state_stride,
    cudaStream_t stream,
    bool state_bf16 = false);

void launch_batch_df_eval_accept(
    DFlash2BatchVerifyState* d_bvst,
    uint32_t B,
    uint32_t kd,
    cudaStream_t stream,
    int32_t eos0 = -1,
    int32_t eos1 = -1);

bool launch_batch_df_gdn_commit_recovery(
    void* const* d_state_ptrs,
    const uint8_t* d_vhead_tiled,
    const float* d_rec_delta,
    const float* d_rec_k,
    const float* d_rec_decay,
    const uint32_t* d_n_acc,
    uint32_t B,
    uint32_t B_stride,
    uint32_t num_gdn_layers,
    uint32_t Hk,
    uint32_t Hv,
    uint32_t Dl,
    uint64_t lin_state_stride,
    cudaStream_t stream,
    bool state_bf16 = false);

void launch_batch_df_commit_conv_ple(
    float* const* d_gdn_hist_ptrs,
    const float* d_gdn_saved_raw,
    uint32_t num_gdn_layers,
    uint32_t conv_dim,
    uint32_t lin_conv_k,
    uint64_t lin_hist_stride,
    float* d_ple_hist_all,
    const float* d_ple_saved_normed,
    uint32_t hc_dim,
    uint32_t ple_hist_frames,
    uint64_t ple_hist_stride,
    int32_t* d_ple_prev_all,
    const int32_t* d_vtoks,
    uint32_t ple_ngram_size,
    uint64_t ple_prev_stride,
    const uint32_t* d_n_acc,
    uint32_t B,
    uint32_t B_stride,
    cudaStream_t stream);

/* ============================================================================
 * Lossless Multi-Branch / Forked Tree Verify & Commit Launchers (T <= 16)
 * ============================================================================ */

#if CUDART_VERSION >= 12080
void launch_dflash2_tree_switch_select_prep(
    cudaGraphConditionalHandle cond_handle,
    DFlash2TreeVerifyState* d_tvst,
    const DFlash2State* st,
    const DFlash2TreeSwitchInput* d_sw_in,
    DecodeControl* d_ctrl,
    BatchDecodeControl* d_bctrl,
    cudaStream_t stream);
#endif

void launch_dflash2_tree_prep_eager(
    DFlash2TreeVerifyState* d_tvst,
    const DFlash2State* st,
    const DFlash2TreeSwitchInput* d_sw_in,
    DecodeControl* d_ctrl,
    BatchDecodeControl* d_bctrl,
    cudaStream_t stream);

void launch_dflash2_tree_ple_hash_gather_verify(
    bool is_fp8,
    uint64_t* d_row_ids,
    float* ple_emb,
    const int32_t* ple_prev,
    const void* ple_table,
    const __half* ple_scales,
    const DFlash2TreeVerifyState* d_tvst,
    const int64_t* multipliers,
    const int64_t* head_offsets,
    const int64_t* head_vocabs,
    uint32_t T,
    uint32_t ngram_size,
    uint32_t heads_per_ngram,
    uint32_t n_heads,
    uint32_t row_dim,
    int32_t ple_eos_id,
    cudaStream_t stream);

void launch_dflash2_tree_ple_conv_verify(
    float* R_buf,
    const float* ple_gated,
    const float* ple_normed,
    const float* ple_hist,
    float* d_saved_normed,
    const float* conv1d_w,
    const DFlash2TreeVerifyState* d_tvst,
    uint32_t T,
    uint32_t hc_dim,
    cudaStream_t stream);

void launch_dflash2_tree_gdn_conv_silu_verify(
    float* qkv,
    const float* lin_hist,
    float* d_saved_raw,
    const float* conv1d_w,
    const DFlash2TreeVerifyState* d_tvst,
    uint32_t T,
    uint32_t conv_dim,
    cudaStream_t stream);

bool launch_dflash2_tree_gdn_scan_verify(
    float* d_lin_o,
    void* d_lin_state,
    const float* d_qkv,
    const float* d_ga,
    const float* d_gb,
    float* d_rec_delta_layer,
    float* d_rec_k_layer,
    float* d_rec_decay_layer,
    const DFlash2TreeVerifyState* d_tvst,
    uint32_t T,
    uint32_t Hk,
    uint32_t Hv,
    uint32_t Dl,
    bool vhead_tiled,
    cudaStream_t stream,
    bool state_bf16 = false,
    const DFlash2LazyGdnState* d_lazy_gdn = nullptr);

void launch_dflash2_tree_qsa_prep(
    int kv_mode,
    float* qout,
    float* gate,
    void* tree_k_layer,
    void* tree_v_layer,
    float* tree_ks_layer,
    float* tree_vs_layer,
    uint8_t* tree_kbs_layer,
    uint8_t* tree_vbs_layer,
    float* iqout,
    float* tree_ik_layer,
    const float* qg,
    const float* kp,
    const float* vp,
    const float* iqk,
    const float* gq,
    const float* gk,
    const float* giq,
    const DFlash2TreeVerifyState* d_tvst,
    uint32_t H,
    uint32_t Hkv,
    uint32_t D,
    uint32_t Hi,
    uint32_t Di,
    uint32_t T,
    float eps,
    RopeArgs rp,
    cudaStream_t stream);

void launch_dflash2_tree_qsa_patch_boundary_scores(
    bool idx_fp8,
    float* scores,
    const float* iq,
    const float* ik_cache,
    const float* tree_ik_layer,
    const float* idx_k_norm,
    const DFlash2TreeVerifyState* d_tvst,
    uint32_t score_stride,
    uint32_t T,
    uint32_t Hi,
    uint32_t Di,
    uint32_t ratio,
    uint32_t k_blocks,
    uint32_t ik_ring_mask,
    float eps,
    RopeArgs rp,
    cudaStream_t stream);

bool launch_dflash2_tree_qsa_attention(
    int kv_mode,
    float* out,
    float* partial,
    const float* q,
    const float* gate,
    const void* kc,
    const void* vc,
    const float* k_scale,
    const float* v_scale,
    const uint8_t* k_bscale,
    const uint8_t* v_bscale,
    const void* tree_k_layer,
    const void* tree_v_layer,
    const float* tree_ks_layer,
    const float* tree_vs_layer,
    const uint8_t* tree_kbs_layer,
    const uint8_t* tree_vbs_layer,
    const int32_t* sel,
    const uint32_t* n_sel,
    const uint32_t* is_sparse,
    const DFlash2TreeVerifyState* d_tvst,
    uint32_t H,
    uint32_t Hkv,
    uint32_t D,
    uint32_t T,
    uint32_t sel_stride,
    uint32_t splits,
    float scale,
    cudaStream_t stream,
    const int32_t* page_table = nullptr);

void launch_dflash2_tree_eval_accept(
    DFlash2TreeVerifyState* d_tvst,
    uint32_t* d_n_acc,
    uint32_t T,
    cudaStream_t stream,
    int32_t eos0 = -1,
    int32_t eos1 = -1);

bool launch_dflash2_tree_gdn_commit_recovery(
    void* const* state_ptrs,
    const uint8_t* vhead_tiled,
    const float* rec_delta,
    const float* rec_k,
    const float* rec_decay,
    const DFlash2TreeVerifyState* d_tvst,
    uint32_t num_gdn_layers,
    uint32_t Hk,
    uint32_t Hv,
    uint32_t Dl,
    cudaStream_t stream,
    bool state_bf16 = false);

void launch_dflash2_tree_commit_conv_ple(
    float** gdn_hist_ptrs,
    const float* gdn_saved_raw,
    uint32_t num_gdn_layers,
    uint32_t conv_dim,
    uint32_t lin_conv_k,
    float* ple_hist,
    const float* ple_saved_normed,
    uint32_t hc_dim,
    uint32_t ple_hist_frames,
    int32_t* ple_prev,
    const DFlash2TreeVerifyState* d_tvst,
    uint32_t ple_ngram_size,
    cudaStream_t stream);

void launch_dflash2_tree_qsa_commit_kv(
    const DFlash2QsaTreeCommitArgs& args,
    const DFlash2TreeVerifyState* d_tvst,
    cudaStream_t stream);

bool dflash2_commit_taps_tree_from_vst_and_prep(
    DFlash2State* st,
    const DFlash2TreeVerifyState* d_tvst,
    const __nv_bfloat16* d_taps,
    cudaStream_t stream);

/* ============================================================================
 * Lossless Leviathan Sampled Target Verify Kernel (c1 & Batched B=1..4, CUDA-Graph Safe)
 *   - 1-pass Top-20 fast path (top_k in [2..20] + greedy): 1 DRAM pass, exact FP64
 *     min(1, p_target(x_j) / q_j(x_j)) accept + exact inverse-CDF max(0, p - q) / Z residual.
 *   - Full-vocab radix fallback (top_k == 0 or top_k > 20): exact streaming 248K Gumbel-Max
 *     over max(0, p_target(v) - q_j(v)) with 2-word 64-bit register bloom filter and ZERO extra DRAM.
 *   - Point-mass fallback (d_draft_dists == nullptr, mask bit 0, k_eff == 0, or chosen_tok != dtok)
 *     and all-accept bonus row (d == spec_kd) match kernels_sampler.cu bit-for-bit.
 *   - Standard serialized launches only (NO PDL on SM121).
 * ============================================================================ */
bool launch_dflash2_verify_sampled(
    int32_t* d_out_tokens,
    const float* d_logits,
    const SamplingRowParams* d_params,
    const SamplingRowParams* h_params,
    const int32_t* d_vtoks,
    const DFlash2DraftDist* d_draft_dists,
    uint32_t spec_B,
    uint32_t spec_kd,
    RadixSamplerState* d_state,
    uint32_t B_rows,
    uint32_t vocab_size,
    cudaStream_t stream,
    const uint32_t* d_presence_bits = nullptr,
    uint32_t presence_words = 0u,
    uint32_t spec_row_base = 0u,
    uint32_t draft_dist_sess_mask = 0xFFFFFFFFu);

} /* namespace qwen4 */
