#pragma once
/*
 * Host-side CUDA kernel launcher declarations & shared POD control structs
 * for Qwen/Qwen4-35B-A3B on NVIDIA GB10 (sm_121a, CUDA 13.5).
 *
 * Pure host header (ZERO __device__ / __global__ code) so qwen4_engine.cu and
 * tests/test_engine_parity.cu compile without invoking ptxas, while the 5
 * modular kernel translation units (kernels_*.cu) compile in parallel with
 * full intra-TU inlining and zero cross-TU device linking (-rdc=false).
 */

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <math.h>

#include "q4gb10_format.h"

namespace qwen4 {

/* ============================================================================
 * Shared Control, State & Index POD Structs
 * ============================================================================ */

struct DecodeControl {
    int32_t  token_id;
    uint32_t pos;
    int32_t  rope_delta;
    uint32_t pad1;
};

static constexpr uint32_t MAX_BATCH_SESSIONS = 32u;
static constexpr uint32_t MAX_BATCH_MTP      = 32u;
static constexpr uint32_t MAX_MTP_DEPTH      = 3u;

struct BatchDecodeControl {
    int32_t  token_ids[MAX_BATCH_SESSIONS];
    uint32_t pos[MAX_BATCH_SESSIONS];
    uint32_t slot_ids[MAX_BATCH_SESSIONS];
    int32_t  rope_delta[MAX_BATCH_SESSIONS];
};

/* ============================================================================
 * Runtime Activation Steering (.svec) GPU Control & Bank Descriptors
 * ============================================================================ */

static constexpr uint32_t STEER_MAX_VECS = 8u;
static constexpr uint32_t STEER_MAX_RANK = 4u;

struct alignas(16) SlotSteerCfg {
    int32_t  vector_id;   /* -1 = inactive/unsteered, 0..STEER_MAX_VECS-1 */
    float    proj_scale;  /* s_proj (0.0f disables directional projection) */
    float    add_scale;   /* s_add  (0.0f disables additive steering) */
    uint32_t flags;       /* bit 0 = active_flag (1 = active, 0 = paused) */
};

struct DeviceSteerVecDesc {
    const __nv_bfloat16* ffn_data;        /* [popcount(ffn_layer_mask),  rank, hidden_size] */
    const __nv_bfloat16* attn_data;       /* [popcount(attn_layer_mask), rank, hidden_size] */
    uint64_t             ffn_layer_mask;
    uint64_t             attn_layer_mask;
    uint32_t             rank;            /* 1..4 */
    uint32_t             hidden_size;     /* E (2048 for Qwen4) */
};

struct DeviceSteerBank {
    uint32_t           num_vecs;
    uint32_t           pad;
    uint64_t           union_ffn_mask;
    uint64_t           union_attn_mask;
    DeviceSteerVecDesc vecs[STEER_MAX_VECS];
};

struct SteerLaunchCtx {
    const DeviceSteerBank* bank;       /* nullptr => zero-overhead unsteered path */
    const SlotSteerCfg*    slot_cfg;   /* device [max_batch] */
    const uint32_t*        slot_ids;   /* optional device slot_id array */
    uint32_t               slot_mod;   /* 0 => direct, >0 => t % slot_mod */
    uint32_t               fixed_slot; /* used when slot_ids == nullptr && slot_mod == 0 */
    uint32_t               layer;      /* layer index 0..63 */
    uint32_t               is_attn;    /* 0 = FFN hook, 1 = Attn hook */
};

struct RaggedPrefillSeq {
    uint32_t sess;          /* Session slot in [0, max_batch) */
    uint32_t tok_offset;    /* Start token index in packed [0, T_tot) buffers */
    uint32_t tok_len;       /* Token count for this sequence in current super-batch (> 0) */
    uint32_t pos0;          /* Sequence position before current super-batch */
    uint32_t wy_chunk_off;  /* Starting 32-token WY chunk offset */
    uint32_t wy_chunks;     /* (tok_len + 31) >> 5 */
    int32_t  rope_delta;    /* Signed M-RoPE offset for post-image turns (0 for text-only) */
    uint32_t pad0;
};

struct RaggedPrefillPlan {
    uint32_t         n_seqs;
    uint32_t         T_tot;
    uint32_t         total_wy_chunks;
    uint32_t         max_seq_wy_chunks;
    RaggedPrefillSeq seqs[MAX_BATCH_SESSIONS];
};

static constexpr uint32_t KV_PAGE_TOKENS = 16u;
static constexpr uint32_t KV_PAGE_SHIFT  = 4u;
static constexpr uint32_t KV_PAGE_MASK   = 15u;

struct SamplingRowParams {
    float    temperature;                     /* <= 0 => greedy argmax */
    float    top_p;                           /* (0, 1], >= 1.0 disables */
    float    min_p;                           /* [0, 1), <= 0.0 disables */
    uint32_t top_k;                           /* 0 disables, 1 => greedy */
    uint64_t seed;
    uint64_t counter;
    float    presence_penalty = 0.0f;         /* [-2.0, 2.0], 0.0 disables */
    uint32_t presence_slot    = 0xFFFFFFFFu;  /* Slot index into d_presence_bits [0..MAX_BATCH_SESSIONS-1] or UINT32_MAX */
};

struct PresenceTokenUpdate {
    uint32_t slot;
    int32_t  token;
};

struct RadixSamplerState {
    uint32_t           hist[MAX_BATCH_SESSIONS][256];
    unsigned long long mass[MAX_BATCH_SESSIONS][256];
    float              part_m[MAX_BATCH_SESSIONS][64];
    float              part_s[MAX_BATCH_SESSIONS][64];
    float              part_bv[MAX_BATCH_SESSIONS][64];
    int32_t            part_bi[MAX_BATCH_SESSIONS][64];
    double             part_fsum[MAX_BATCH_SESSIONS][64];
    uint32_t           part_other[MAX_BATCH_SESSIONS][64];
    uint32_t           prefix[MAX_BATCH_SESSIONS];
    int32_t            remaining[MAX_BATCH_SESSIONS];
    unsigned long long above[MAX_BATCH_SESSIONS];
    uint32_t           kth[MAX_BATCH_SESSIONS];
    uint32_t           thr_z[MAX_BATCH_SESSIONS];
    float              xmax[MAX_BATCH_SESSIONS];
    int32_t            argmax[MAX_BATCH_SESSIONS];
    int32_t            has_finite[MAX_BATCH_SESSIONS];
    float              sum[MAX_BATCH_SESSIONS];
    int32_t            nocut[MAX_BATCH_SESSIONS];
    int32_t            draft_accepted[MAX_BATCH_SESSIONS];
};

struct BatchMtpCycleInput {
    int32_t  cur_tok[MAX_BATCH_MTP];
    uint32_t pos0[MAX_BATCH_MTP];
    uint32_t prev_n_acc[MAX_BATCH_MTP];
    uint32_t has_pending_gdn_commit;
    uint32_t rec_parity;
    uint32_t ignore_eos_mask;
    uint32_t pad1;
};

struct ServingBatchMtpInput {
    int32_t  cur_tok[MAX_BATCH_MTP];
    uint32_t pos0[MAX_BATCH_MTP];
    uint32_t slot_ids[MAX_BATCH_MTP];
    int32_t  rope_delta[MAX_BATCH_MTP];
    uint32_t draft_vocab_limit;
    uint32_t ignore_eos_mask;
    int32_t  spec_stop_tok;
    uint32_t pad2;
};

struct BatchMtpCycleState {
    int32_t  vtoks[(MAX_MTP_DEPTH + 1u) * MAX_BATCH_MTP];      /* [0..B-1] = cur_tok, [d*B..(d+1)*B-1] = draft d */
    int32_t  ver_argmax[(MAX_MTP_DEPTH + 1u) * MAX_BATCH_MTP]; /* [d*B..(d+1)*B-1] = target[vtoks[d]] */
    uint32_t pos0[MAX_BATCH_MTP];                              /* starting trunk pos per session */
    uint32_t n_acc[MAX_BATCH_MTP];                             /* accepted draft count per session (0..kd) */
    uint32_t ignore_eos_mask;                                  /* bit s set => slot s ignores EOS during spec accept */
    int32_t  spec_stop_tok;                                    /* >= 0 => stop spec accept inclusively (e.g. </think>) */
};

struct MtpCycleInput {
    int32_t  cur_tok;
    uint32_t pos0;
    int32_t  rope_delta;
    uint32_t draft_vocab_limit;
    uint32_t ignore_eos;
    int32_t  spec_stop_tok;
};

struct MtpCycleState {
    int32_t  vtoks[4];      /* [0] = cur_tok, [1..kd] = GPU-written drafts */
    int32_t  ver_argmax[4]; /* [0..kd] = GPU-written target verify argmax */
    uint32_t pos0;          /* starting trunk pos for this cycle */
    uint32_t n_acc;         /* accepted draft count [0..kd] */
    int32_t  rope_delta;
    uint32_t ignore_eos;    /* 1 = do not truncate speculative acceptance on EOS */
    int32_t  spec_stop_tok; /* >= 0 => stop spec accept inclusively (e.g. </think>) */
};

struct RopeArgs {
    float    freq[32];
    uint32_t nrot;
};

static inline RopeArgs make_rope_args(uint32_t nrot, float theta) {
    RopeArgs r{};
    r.nrot = nrot;
    for (uint32_t i = 0; i < nrot / 2u && i < 32u; ++i) {
        r.freq[i] = powf(theta, -2.0f * (float)i / (float)nrot);
    }
    return r;
}

static constexpr uint32_t QSA_TOPK_MAX_CANDS = 3072u;

struct QsaTopkScratch {
    uint32_t hist[2048];
    uint32_t cand_key[QSA_TOPK_MAX_CANDS];
    int32_t  cand_idx[QSA_TOPK_MAX_CANDS];
    int32_t  chosen[1024];
    uint32_t gt_cnt;
    uint32_t eq_cnt;
    uint32_t done_ctas;
    uint32_t pad;
};

static constexpr uint32_t QSA_COARSE_G                  = 16u;    /* 16 fine blocks = 64 tokens per super-block */
static constexpr uint32_t QSA_COARSE_K                  = 512u;   /* Decode coarse top-512 super-blocks = 8,192 fine blocks (32K tok, 16x k=512) */
static constexpr uint32_t QSA_COARSE_K_PREFILL          = 512u;   /* Prefill top-512 super-blocks = 8,192 fine blocks (32K tok, 16x k=512) */
static constexpr uint32_t QSA_COARSE_SINK               = 32u;    /* First 32 super-blocks (2,048 tok) always kept */
static constexpr uint32_t QSA_COARSE_RECENT             = 32u;    /* Last 32 super-blocks (2,048 tok) always kept */
static constexpr uint32_t QSA_COARSE_MIN_BLOCKS         = QSA_COARSE_K * QSA_COARSE_G; /* 8,192 blocks = 32K */
static constexpr uint32_t QSA_COARSE_MIN_PREFILL_BLOCKS = (QSA_COARSE_K_PREFILL + 256u) * QSA_COARSE_G; /* 12,288 blocks = 48K */

struct QsaCoarseScratch {
    uint32_t hist[2048];
    uint32_t done_ctas;
    uint32_t out_cnt;
    uint32_t eq_used;
    uint32_t pad;
};

struct MaxPair {
    float   val;
    int32_t idx;
};

static constexpr uint32_t PRUNED_D         = 2048u;
static constexpr uint32_t PRUNED_B         = 12u;
static constexpr uint32_t PRUNED_MAXQ      = (1u << PRUNED_B) - 1u; /* 4095 */
static constexpr int32_t  PRUNED_HALF_DQ   = (int32_t)((PRUNED_D >> 1) * PRUNED_MAXQ); /* 4193280 */
static constexpr uint32_t PRUNED_PASS1_CTA = 192u;

struct PrunedHeadState {
    float    h_norm;
    float    h_hat_norm;
    float    h_err_eps;
    float    mu_dot_h;
    float    delta;
    float    thresh_raw;
    uint32_t surv2_count;
    uint32_t surv3_count;
    uint32_t surv4_count;
    uint32_t done_ctas;
    uint64_t best_packed;
    uint2    b_planes[PRUNED_B][32];
    float    cta_best_e[PRUNED_PASS1_CTA];
    uint32_t cta_best_r[PRUNED_PASS1_CTA];
};

/* ============================================================================
 * 1. kernels_decode.cu: Decode GEMV, Batched GEMV, Argmax, Pruned LM Head
 * ============================================================================ */

bool launch_gemv_basic(
    uint32_t dtype, uint32_t T,
    float* out, const void* w_data, const uint8_t* w_bscales, const float* w_scales,
    const float* x, uint32_t N, uint32_t K, uint32_t Kp, cudaStream_t stream);

bool launch_gemv_tuned(
    uint32_t dtype,
    float* out, const void* w_data, const uint8_t* w_bscales, const float* w_scales,
    const float* x, float* d_splitk_part, uint32_t* d_splitk_flags,
    uint32_t T, uint32_t N, uint32_t K, uint32_t Kp, cudaStream_t stream);

bool launch_qsa_fused_qkvi_t1(
    float* d_qg, float* d_kp, float* d_vp, float* d_iqk,
    const uint8_t* q_data, const uint8_t* q_bscales, const float* q_scales, uint32_t q_Kp,
    const uint8_t* k_data, const float* k_scales,
    const uint8_t* v_data, const float* v_scales,
    const __nv_bfloat16* i_data,
    const float* d_mixed,
    uint32_t Nq, uint32_t Nk, uint32_t Nv, uint32_t Ni, uint32_t K,
    cudaStream_t stream);

bool launch_gdn_fused_qkvzab_t1(
    bool z_is_nvfp4,
    float* d_qkv, float* d_z, float* d_ga, float* d_gb,
    const uint8_t* qkv_data, const float* qkv_scales,
    const uint8_t* z_data, const uint8_t* z_bscales, const float* z_scales, uint32_t z_Kp,
    const __nv_bfloat16* a_data, const __nv_bfloat16* b_data,
    const float* d_mixed,
    uint32_t Nqkv, uint32_t Nz, uint32_t Hv, uint32_t K,
    cudaStream_t stream);

bool launch_ple_fused_kv_t1(
    float* d_ple_key, float* d_ple_val,
    const __nv_bfloat16* key_data, const __nv_bfloat16* val_data,
    const float* d_ple_emb,
    uint32_t N_key, uint32_t N_val, uint32_t K,
    cudaStream_t stream);

bool launch_hc_down_act_inject_tc_batch(
    float* d_lo, float* d_inj,
    const uint8_t* down_data, const float* down_scales, const __nv_bfloat16* inj_w,
    const float* d_xn, float* d_splitk_part, uint32_t* d_splitk_flags,
    uint32_t T, uint32_t rank, uint32_t hc, uint32_t K, bool want_inject, cudaStream_t stream);

bool launch_hc_up_mix_fp8_tc_v8(
    float* d_mixed, const uint8_t* up_data, const float* up_scales,
    const float* d_lo, const float* d_xn,
    uint32_t T, uint32_t E, uint32_t rank, uint32_t hc, cudaStream_t stream);

bool launch_argmax(
    int32_t* d_dst, MaxPair* d_tmp, const float* d_logits,
    uint32_t vocab_size, uint32_t argmax_blocks, uint32_t T, cudaStream_t stream);

cudaError_t launch_pruned_build_index(
    float* d_pruned_mu, double* d_mu_f64,
    uint4* d_plane01, uint2* d_plane2, uint2* d_plane3,
    float4* d_meta01, float4* d_meta23, float2* d_r2_wn,
    const uint8_t* w_data, const float* w_scales,
    uint32_t V, cudaStream_t stream);

bool launch_pruned_lm_head_argmax(
    int32_t* d_argmax_out, PrunedHeadState* d_state,
    float* d_est2, float* d_est3,
    uint32_t* d_surv2, uint32_t* d_surv3, uint32_t* d_surv4,
    const uint4* d_plane01, const uint2* d_plane2, const uint2* d_plane3,
    const float4* d_meta01, const float4* d_meta23, const float2* d_r2_wn,
    const float* d_mu, const uint8_t* w_data, const float* w_scales,
    const float* d_h, uint32_t M, uint32_t V, uint32_t V_full, cudaStream_t stream,
    bool force_tc = false, const uint32_t* d_V_limit = nullptr);

/* Batched Speculative Decoding (B in [2, 8], MTP-1) CUDA-Graph-safe helpers (in kernels_decode.cu) */
void launch_batch_mtp_init_cycle(
    BatchMtpCycleState* st, BatchDecodeControl* bctrl_draft,
    const BatchMtpCycleInput* in, uint32_t B, cudaStream_t stream);

void launch_batch_mtp_prep_verify_ctrl(
    BatchDecodeControl* bctrl0, BatchDecodeControl* bctrl1,
    const BatchMtpCycleState* st, uint32_t B, cudaStream_t stream);

void launch_batch_mtp_ple_hash_gather_verify(
    int ple_fmt, float* d_ple_emb, int32_t* d_ple_prev_all, int32_t* d_snap_prev_all,
    const void* ngram_table, const void* ngram_scales,
    const int32_t* d_vtoks, const int64_t* d_multipliers, const int64_t* d_head_offsets,
    const int64_t* d_head_vocabs, uint32_t B, uint32_t ple_prev_stride,
    uint32_t ngram_size, uint32_t heads_per_ngram, uint32_t row_dim, int32_t ple_eos_id,
    cudaStream_t stream, const float* q4_lut = nullptr);

void launch_batch_mtp_ple_conv_verify(
    float* R_buf, const float* d_ple_gated, const float* d_ple_normed,
    float* d_ple_hist_all, float* d_snap_hist_all, const float* conv1d_w,
    uint32_t B, uint32_t hc_dim, uint32_t K, uint32_t dilation, uint64_t ple_hist_stride,
    cudaStream_t stream);

void launch_batch_mtp_gdn_conv_silu_verify(
    float* d_qkv, float* d_lin_hist_all, float* d_snap_hist_all, const float* conv1d_w,
    uint32_t B, uint32_t conv_dim, uint32_t K, uint64_t lin_hist_stride,
    cudaStream_t stream);

bool launch_batch_mtp_gdn_scan_verify(
    float* d_lin_o, void* d_lin_state_all,
    const float* d_qkv, const float* d_ga, const float* d_gb,
    float* d_rec_delta, float* d_rec_k, float* d_rec_decay,
    const BatchMtpCycleInput* d_in,
    uint64_t rec_delta_bank_stride, uint64_t rec_k_bank_stride, uint64_t rec_decay_bank_stride,
    uint32_t B, uint32_t Hk, uint32_t Hv, uint32_t Dl, bool vhead_tiled,
    uint64_t lin_state_stride, cudaStream_t stream, bool state_bf16 = false);

void launch_batch_mtp_eval_accept(
    BatchMtpCycleState* st, uint32_t B, cudaStream_t stream,
    int32_t eos0 = -1, int32_t eos1 = -1, uint32_t kd = 1u);

bool launch_batch_mtp_gdn_commit_recovery(
    void* const* d_state_ptrs, const uint8_t* d_vhead_tiled,
    const float* d_rec_delta, const float* d_rec_k, const float* d_rec_decay,
    const uint32_t* d_n_acc, uint32_t B, uint32_t B_stride,
    uint32_t num_gdn_layers, uint32_t Hk, uint32_t Hv, uint32_t Dl,
    uint64_t lin_state_stride, cudaStream_t stream, bool state_bf16 = false);

void launch_batch_mtp_commit_conv_ple_tail(
    float* const* d_lin_hist_ptrs, const float* d_batch_snap_hist,
    uint32_t num_gdn_layers, uint32_t lin_hist_elems,
    float* d_ple_hist_all, const float* d_batch_ple_snap_hist, uint32_t ple_hist_elems,
    int32_t* d_ple_prev_all, const int32_t* d_batch_ple_snap_prev, uint32_t ple_prev_elems,
    float* d_mtp_tail_R, const float* d_mtp_saved_R, uint32_t hc_dim,
    const uint32_t* d_n_acc, uint32_t B, uint32_t B_stride, cudaStream_t stream);

/* ============================================================================
 * 2. kernels_moe.cu: Router, Decode/Batch MoE, SM121 TC Prefill MoE, Reduce+HC
 * ============================================================================ */

bool launch_moe_shared_gate_up_swiglu(
    float* d_sh_mid, const float* d_mixed,
    uint32_t gate_dtype, const void* gate_data, const uint8_t* gate_bs, const float* gate_sc,
    uint32_t up_dtype,   const void* up_data,   const uint8_t* up_bs,   const float* up_sc,
    uint32_t T, uint32_t FF, uint32_t E, uint32_t sh_Ep, cudaStream_t stream);

void launch_moe_router_topk(
    int32_t* d_selected, float* d_weights, const float* d_router,
    uint32_t T, uint32_t NE, uint32_t NS, cudaStream_t stream);

void launch_moe_router_topk_ex(
    int32_t* d_selected, float* d_weights, const float* d_router,
    uint32_t T, uint32_t NE, uint32_t NS, int topk_norm_mode, cudaStream_t stream);

void launch_moe_router_bf16_topk_fused(
    int32_t* d_selected, float* d_weights, float* d_router, uint32_t* d_done,
    const __nv_bfloat16* router_w, const float* d_mixed,
    uint32_t T, uint32_t NE, uint32_t NS, uint32_t E, cudaStream_t stream);

void launch_moe_router_bf16_topk_fused_ex(
    int32_t* d_selected, float* d_weights, float* d_router, uint32_t* d_done,
    const __nv_bfloat16* router_w, const float* d_mixed,
    uint32_t T, uint32_t NE, uint32_t NS, uint32_t E, int topk_norm_mode, cudaStream_t stream);

bool launch_moe_pack_and_gate_up_batch(
    float* d_mid, const float* d_mixed,
    int32_t* d_active_exp, uint32_t* d_active_off, uint32_t* d_active_flats, uint32_t* d_n_active,
    const int32_t* d_selected,
    const uint8_t* gate_data, const uint8_t* gate_bs, const float* gate_sc,
    const uint8_t* up_data,   const uint8_t* up_bs,   const float* up_sc,
    uint32_t T, uint32_t NE, uint32_t NS, uint32_t FF, uint32_t E, uint32_t Ep,
    uint64_t g_eds, uint64_t g_ess, cudaStream_t stream);

bool launch_moe_gate_up_decode(
    float* d_mid, const float* d_mixed, const int32_t* d_selected,
    uint32_t gate_dtype, const void* gate_data, const uint8_t* gate_bs, const float* gate_sc,
    uint32_t up_dtype,   const void* up_data,   const uint8_t* up_bs,   const float* up_sc,
    uint32_t T, uint32_t NS, uint32_t FF, uint32_t E, uint32_t Ep,
    uint64_t g_eds, uint64_t g_ess, cudaStream_t stream);

bool launch_moe_down_reduce_hc_decode(
    float* R_buf, float* d_part, const float* d_mid, const float* d_sh_mid,
    const int32_t* d_selected,
    const int32_t* d_active_exp, const uint32_t* d_active_off, const uint32_t* d_active_flats, const uint32_t* d_n_active,
    const float* d_weights, const float* d_sh_gate_logit, const float* d_inj,
    uint32_t exp_dtype, const void* ed_data, const uint8_t* ed_bs, const float* ed_sc,
    uint32_t sh_dtype,  const void* sd_data, const uint8_t* sd_bs, const float* sd_sc,
    uint32_t T, uint32_t NE, uint32_t NS, uint32_t E, uint32_t FF, uint32_t FFp, uint32_t sh_FFp, uint32_t hc,
    uint64_t eds, uint64_t ess, bool use_batch_pack, cudaStream_t stream);

void launch_moe_build_lists(
    int32_t* d_lists, int32_t* d_counts, const int32_t* d_selected,
    uint32_t total_pairs, uint32_t NE, uint32_t T_cap, cudaStream_t stream,
    uint32_t* d_exp_meta = nullptr, uint32_t* d_exp_off = nullptr, uint32_t n_chunk = 0u);

bool launch_moe_prefill_nvfp4_tc(
    uint8_t* d_x_q, uint8_t* d_x_sf, float* d_x_gsc,
    float* d_mid_raw, float* d_part_raw, const float* d_mixed,
    const int32_t* d_lists, const int32_t* d_counts,
    const uint8_t* gate_data, const uint8_t* gate_bs, const float* gate_sc,
    const uint8_t* up_data,   const uint8_t* up_bs,   const float* up_sc,
    const uint8_t* down_data, const uint8_t* down_bs, const float* down_sc,
    uint32_t T, uint32_t NE, uint32_t NS, uint32_t FF, uint32_t E, uint32_t Ep, uint32_t FFp,
    uint32_t T_cap, uint64_t g_eds, uint64_t g_ess, uint64_t d_eds, uint64_t d_ess,
    cudaStream_t stream, bool x_nvfp4_ready = false,
    const float* d_router_w = nullptr, bool* out_part_reduced = nullptr,
    const uint32_t* d_exp_meta = nullptr, const uint32_t* d_exp_off = nullptr, uint32_t n_chunk = 0u);

bool launch_moe_prefill_w4a8_fp8_tc(
    uint8_t* d_x_fp8, float* d_x_sc,
    float* d_mid_raw, float* d_part_raw, const float* d_mixed,
    const int32_t* d_lists, const int32_t* d_counts,
    const uint8_t* gate_data, const uint8_t* gate_bs, const float* gate_sc,
    const uint8_t* up_data,   const uint8_t* up_bs,   const float* up_sc,
    const uint8_t* down_data, const uint8_t* down_bs, const float* down_sc,
    uint32_t T, uint32_t NE, uint32_t NS, uint32_t FF, uint32_t E, uint32_t Ep, uint32_t FFp,
    uint32_t T_cap, uint64_t g_eds, uint64_t g_ess, uint64_t d_eds, uint64_t d_ess,
    cudaStream_t stream, bool x_fp8_ready = false,
    const float* d_router_w = nullptr, bool* out_part_reduced = nullptr,
    const uint32_t* d_exp_meta = nullptr, const uint32_t* d_exp_off = nullptr, uint32_t n_chunk = 0u);

bool launch_moe_prefill_w4a16_bf16_tc(
    __nv_bfloat16* d_x_bf16,
    float* d_mid_raw, float* d_part_raw, const float* d_mixed,
    const int32_t* d_lists, const int32_t* d_counts,
    const uint8_t* gate_data, const uint8_t* gate_bs, const float* gate_sc,
    const uint8_t* up_data,   const uint8_t* up_bs,   const float* up_sc,
    const uint8_t* down_data, const uint8_t* down_bs, const float* down_sc,
    uint32_t T, uint32_t NE, uint32_t NS, uint32_t FF, uint32_t E, uint32_t Ep, uint32_t FFp,
    uint32_t T_cap, uint64_t g_eds, uint64_t g_ess, uint64_t d_eds, uint64_t d_ess,
    cudaStream_t stream, bool x_bf16_ready = false,
    const float* d_router_w = nullptr, bool* out_part_reduced = nullptr,
    const uint32_t* d_exp_meta = nullptr, const uint32_t* d_exp_off = nullptr, uint32_t n_chunk = 0u);

bool launch_moe_prefill_fp16_tc(
    __half* mid_f16, __half* part_f16, const __half* x_f16,
    const int32_t* d_lists, const int32_t* d_counts,
    const uint8_t* gate_data, const uint8_t* gate_bs, const float* gate_sc,
    const uint8_t* up_data,   const uint8_t* up_bs,   const float* up_sc,
    const uint8_t* down_data, const uint8_t* down_bs, const float* down_sc,
    uint32_t NE, uint32_t NS, uint32_t FF, uint32_t E, uint32_t Ep, uint32_t FFp,
    uint32_t T_cap, uint64_t g_eds, uint64_t g_ess, uint64_t d_eds, uint64_t d_ess,
    cudaStream_t stream);

bool launch_moe_prefill_grouped(
    float* d_mid, float* d_part, const float* d_mixed,
    const int32_t* d_lists, const int32_t* d_counts,
    uint32_t gate_dtype, const void* gate_data, const uint8_t* gate_bs, const float* gate_sc,
    const void* up_data,   const uint8_t* up_bs,   const float* up_sc,
    uint32_t down_dtype, const void* down_data, const uint8_t* down_bs, const float* down_sc,
    uint32_t NE, uint32_t NS, uint32_t FF, uint32_t E, uint32_t Ep, uint32_t FFp,
    uint32_t T_cap, uint64_t g_eds, uint64_t g_ess, uint64_t d_eds, uint64_t d_ess,
    cudaStream_t stream);

void launch_swiglu_mul(
    float* out, const float* gate, const float* up, uint64_t n, cudaStream_t stream);

void launch_swiglu_scale_quant_fp8(
    bool gate_bf16, bool up_bf16,
    uint8_t* dst_fp8, float* dst_x_scale,
    const void* gate_raw, const float* gate_w_scales,
    const void* up_raw, const float* up_w_scales,
    const float* in_x_scales, uint32_t T, uint32_t Tp, uint32_t FF, cudaStream_t stream);

void launch_moe_reduce_hc_prefill(
    void* R_buf, float* d_xn, uint8_t* d_x_fp8, float* d_lt_x_scale, float* d_inj,
    const void* d_part, const float* d_weights, const void* d_sh_out, const float* d_sh_gate_logit,
    const float* next_hc_norm, const __nv_bfloat16* next_hc_inject_w,
    uint32_t NS, uint32_t E, uint32_t hc, uint32_t T, uint32_t Tp_hc, float eps,
    bool use_tc_f16, bool fuse_next_hc, cudaStream_t stream,
    int sh_mode = 0, const float* sh_w_scales = nullptr, const float* sh_x_scales = nullptr,
    bool r_is_bf16 = false, uint32_t part_t0 = 0u, uint32_t part_T_total = 0u, uint32_t atomic_bias = 0u);

/* ============================================================================
 * 3. kernels_gdn_ple.cu: GDN Linear Attention & PLE N-gram Embeddings
 * ============================================================================ */

void launch_ple_bf16_to_fp8_rows(
    uint8_t* dst_fp8, __half* dst_scales, const __nv_bfloat16* src_bf16,
    uint64_t n_rows, uint32_t row_dim, cudaStream_t stream);

void launch_ple_hash_gather_decode(
    bool is_fp8, float* ple_emb, int32_t* ple_prev,
    const void* ple_table, const __half* ple_scales, const DecodeControl* ctrl,
    const int64_t* multipliers, const int64_t* head_offsets, const int64_t* head_vocabs,
    uint32_t ngram_size, uint32_t heads_per_ngram, uint32_t row_dim, int32_t ple_eos_id,
    cudaStream_t stream);

void launch_ple_hash_gather_batch(
    bool is_fp8, uint64_t* d_row_ids, float* ple_emb, int32_t* ple_prev,
    const void* ple_table, const __half* ple_scales, const int32_t* d_tokens,
    const int64_t* multipliers, const int64_t* head_offsets, const int64_t* head_vocabs,
    uint32_t T, uint32_t ngram_size, uint32_t heads_per_ngram, uint32_t n_heads,
    uint32_t row_dim, int32_t ple_eos_id,
    int32_t* s0, int32_t* s1, int32_t* s2, cudaStream_t stream);

void launch_ple_gate(
    float* ple_gated, float* ple_normed, const float* R_buf,
    const float* ple_key, const float* ple_val,
    const float* norm_key, const float* norm_query, const float* norm_conv,
    uint32_t E, uint32_t hc, uint32_t T, float eps, cudaStream_t stream);

void launch_ple_conv(
    float* R_buf, const float* ple_gated, const float* ple_normed, float* ple_hist,
    const float* conv1d_w, uint32_t T, uint32_t hc_dim, uint32_t conv_k, uint32_t dilation,
    float* h0, float* h1, float* h2, cudaStream_t stream);

bool launch_ple_gate_conv_fused_prefill(
    float* R_buf, float* ple_hist, float* scratch_scalars,
    const float* ple_key, const float* ple_val,
    const float* norm_key, const float* norm_query, const float* norm_conv,
    const float* conv1d_w, uint32_t E, uint32_t hc, uint32_t T,
    uint32_t conv_k, uint32_t dilation, float eps, cudaStream_t stream);

void launch_ple_hash_gather_batch_decode(
    bool is_fp8, float* ple_emb, int32_t* ple_prev,
    const void* ple_table, const __half* ple_scales, const BatchDecodeControl* bctrl,
    const int64_t* multipliers, const int64_t* head_offsets, const int64_t* head_vocabs,
    uint32_t B, uint32_t prev_stride, uint32_t ngram_size, uint32_t heads_per_ngram,
    uint32_t row_dim, int32_t ple_eos_id, cudaStream_t stream);

void launch_ple_conv_batch_decode(
    float* R_buf, const float* ple_gated, const float* ple_normed, float* ple_hist,
    const float* conv1d_w, uint32_t B, uint32_t hc_dim, uint32_t conv_k, uint32_t dilation,
    uint64_t hist_stride, cudaStream_t stream, const BatchDecodeControl* bctrl = nullptr);

void launch_ple_conv_ragged(
    float* R_buf, const float* ple_gated, const float* ple_normed, float* ple_hist_all,
    const float* conv1d_w, const RaggedPrefillPlan* d_plan, uint32_t n_seqs,
    uint32_t hc_dim, uint32_t conv_k, uint32_t dilation, uint64_t hist_stride, cudaStream_t stream);

void launch_gdn_ab_proj_bf16(
    float* d_ga, float* d_gb, const __nv_bfloat16* w_a, const __nv_bfloat16* w_b,
    const float* x, uint32_t T, uint32_t Hv, uint32_t E, cudaStream_t stream);

void launch_gdn_conv_silu_prefill_k4_scaled(
    bool raw_is_bf16, float* dst_qkv, const void* raw_qkv,
    const float* w_scales, const float* x_scales, float* lin_hist, const float* conv1d_w,
    uint32_t T, uint32_t conv_dim, cudaStream_t stream);

void launch_gdn_conv_silu_prep_f16_scaled(
    bool raw_is_bf16, __half* dst_qkv_f16, const void* raw_qkv,
    const float* w_scales, const float* x_scales, float* lin_hist, const float* conv1d_w,
    uint32_t T, uint32_t Hk, uint32_t Hv, cudaStream_t stream);

void launch_gdn_conv_silu_prep_f16_scaled_strip(
    bool raw_is_bf16, __half* dst_qkv_f16_strip, const void* raw_qkv_seq,
    const float* w_scales, const float* x_scales_seq, const float* lin_hist, const float* conv1d_w,
    uint32_t t_strip, uint32_t st_T, uint32_t Hk, uint32_t Hv, cudaStream_t stream);

void launch_gdn_conv_update_hist_k4_scaled_any(
    bool raw_is_bf16, float* lin_hist, const void* raw_qkv_seq,
    const float* w_scales, const float* x_scales_seq,
    uint32_t T_seq, uint32_t conv_dim, cudaStream_t stream);

void launch_gdn_conv_silu_prep_f16_scaled_ragged(
    bool raw_is_bf16, __half* dst_qkv_f16, const void* raw_qkv,
    const float* w_scales, const float* x_scales, float* lin_hist_all, const float* conv1d_w,
    const RaggedPrefillPlan* d_plan, uint32_t n_seqs, uint32_t max_seq_wy_chunks,
    uint32_t Hk, uint32_t Hv, uint64_t hist_stride, cudaStream_t stream);

void launch_gdn_conv_silu_prefill_k4_scaled_ragged(
    bool raw_is_bf16, float* dst_qkv, const void* raw_qkv,
    const float* w_scales, const float* x_scales, float* lin_hist_all, const float* conv1d_w,
    const RaggedPrefillPlan* d_plan, uint32_t n_seqs, uint32_t max_seq_wy_chunks,
    uint32_t conv_dim, uint64_t hist_stride, cudaStream_t stream);

void launch_gdn_conv_silu_prefill_k4(
    float* dst_qkv, const float* src_qkv, float* lin_hist, const float* conv1d_w,
    uint32_t T, uint32_t conv_dim, cudaStream_t stream);

void launch_gdn_conv_silu(
    float* qkv, float* lin_hist, const float* conv1d_w,
    uint32_t T, uint32_t conv_dim, uint32_t conv_k,
    float* ch0, float* ch1, float* ch2, cudaStream_t stream);

void launch_gdn_conv_silu_batch_decode(
    float* qkv, float* lin_hist, const float* conv1d_w,
    uint32_t B, uint32_t conv_dim, uint32_t conv_k, uint64_t hist_stride, cudaStream_t stream,
    const BatchDecodeControl* bctrl = nullptr);

void launch_gdn_conv_silu_prep_batch_decode(
    float* qkv, float* lin_hist, const float* conv1d_w,
    float* ga, float* gb, const float* neg_exp_A_log, const float* dt_bias,
    uint32_t B, uint32_t Hk, uint32_t Hv, uint32_t Dl, uint64_t hist_stride, cudaStream_t stream,
    const BatchDecodeControl* bctrl = nullptr);

void launch_gdn_prep(
    float* qkv, float* ga, float* gb,
    const float* neg_exp_A_log, const float* dt_bias,
    uint32_t T, uint32_t Hk, uint32_t Hv, uint32_t Dl,
    float* rec_k, float* rec_decay, cudaStream_t stream);

void launch_gdn_conv_silu_prep_decode(
    float* qkv, float* lin_hist, const float* conv1d_w,
    float* ga, float* gb, const float* neg_exp_A_log, const float* dt_bias,
    uint32_t T, uint32_t Hk, uint32_t Hv, uint32_t Dl,
    float* ch0, float* ch1, float* ch2, float* rec_k, float* rec_decay,
    cudaStream_t stream);

void launch_gdn_wy_tc(
    float* d_lin_o, float* lin_state, const float* qkv, const float* ga, const float* gb,
    float* d_gram, __half* d_W, __half* d_U0, __half* d_QK_dec, float* d_G,
    uint32_t wy_chunks, uint32_t T, uint32_t Hk, uint32_t Hv, bool vhead_tiled, cudaStream_t stream);

void launch_gdn_wy_tc_f16(
    __half* d_lin_o_f16, float* lin_state, const __half* qkv_f16,
    const float* ga_raw, const float* gb_raw, const float* neg_exp_A, const float* dt_bias,
    float* d_gram, __half* d_W, __half* d_U0, __half* d_QK_dec, float* d_G,
    uint32_t wy_chunks, uint32_t T, uint32_t Hk, uint32_t Hv, bool vhead_tiled, cudaStream_t stream);

void launch_gdn_wy_tc_f16_ragged(
    __half* d_lin_o_f16, float* lin_state_all, const __half* qkv_f16,
    const float* ga_raw, const float* gb_raw, const float* neg_exp_A, const float* dt_bias,
    float* d_gram, __half* d_W, __half* d_U0, __half* d_QK_dec, float* d_G,
    const RaggedPrefillPlan* d_plan, uint32_t s_start, uint32_t s_count, uint32_t c_start, uint32_t c_step,
    uint32_t Hk, uint32_t Hv, bool vhead_tiled, uint64_t state_stride, cudaStream_t stream);

bool launch_gdn_scan(
    float* d_lin_o, void* lin_state, const float* qkv, const float* ga, const float* gb,
    uint32_t T, uint32_t Hk, uint32_t Hv, uint32_t Dl, bool vhead_tiled,
    bool compact_verify, float* rec_delta, cudaStream_t stream, bool state_bf16 = false);

bool launch_gdn_scan_batch_decode(
    float* d_lin_o, void* lin_state, const float* qkv, const float* ga, const float* gb,
    uint32_t B, uint32_t Hk, uint32_t Hv, uint32_t Dl, bool vhead_tiled,
    uint64_t state_stride, cudaStream_t stream, const BatchDecodeControl* bctrl = nullptr,
    bool state_bf16 = false);

void launch_gdn_out_norm_gate_quant_prefill(
    bool z_is_bf16, uint8_t* dst_fp8, float* dst_x_scale,
    const void* lin_o, const void* z_raw, const float* z_w_scales, const float* norm_w,
    uint32_t T, uint32_t Tp, float eps, cudaStream_t stream,
    const float* z_x_scales = nullptr, bool o_is_f16 = false);

void launch_gdn_out_norm_gate_quant_nvfp4_prefill(
    bool z_is_bf16, uint8_t* dst_q, uint8_t* dst_sf,
    const void* lin_o, const void* z_raw, const float* z_w_scales, const float* norm_w,
    uint32_t T, uint32_t Tp128, float eps, float g_x, cudaStream_t stream,
    const float* z_x_scales = nullptr, bool o_is_f16 = false);

void launch_gdn_out_norm_gate_quant_nvfp4_prefill_strip(
    bool z_is_bf16, uint8_t* dst_q, uint8_t* dst_sf,
    const __half* lin_o_strip, const void* z_raw, const float* z_w_scales, const float* norm_w,
    uint32_t dst_t0, uint32_t st_T, float eps, float g_x, cudaStream_t stream,
    const float* z_x_scales = nullptr);

bool launch_gdn_out_norm_gate_quant_nvfp4_1term_strip(
    bool z_is_bf16,
    uint8_t* X_q_hi, uint2* X_sf_1t_T, float* X_scale2,
    const __half* lin_o_strip, const void* z_raw,
    const float* z_wscales, const float* z_xscales, const float* norm_w,
    uint32_t dst_t0, uint32_t st_T, uint32_t M_total, float eps, cudaStream_t stream);

bool launch_gdn_out_norm_gate_quant_nvfp4_1term(
    bool z_is_bf16, bool o_is_f16,
    uint8_t* X_q_hi, uint2* X_sf_1t_T, float* X_scale2,
    const void* lin_o, const void* z_raw,
    const float* z_wscales, const float* z_xscales, const float* norm_w,
    uint32_t T, float eps, cudaStream_t stream);

bool launch_gdn_out_norm_gate_quant_nvfp4_2term_v2_strip(
    bool z_is_bf16,
    uint8_t* X_q_hi, uint8_t* X_q_lo, uint4* X_sf_2t_T, float* X_scale2,
    const __half* lin_o_strip, const void* z_raw,
    const float* z_wscales, const float* z_xscales, const float* norm_w,
    uint32_t dst_t0, uint32_t st_T, uint32_t M_total, float eps, cudaStream_t stream);

bool launch_gdn_out_norm_gate_quant_nvfp4_2term_v2(
    bool z_is_bf16, bool o_is_f16,
    uint8_t* X_q_hi, uint8_t* X_q_lo, uint4* X_sf_2t_T, float* X_scale2,
    const void* lin_o, const void* z_raw,
    const float* z_wscales, const float* z_xscales, const float* norm_w,
    uint32_t T, float eps, cudaStream_t stream);

void launch_gdn_zero_pad_nvfp4_rows(
    uint8_t* dst_q, uint8_t* dst_sf, uint32_t T, uint32_t Tp128, cudaStream_t stream);

void launch_gdn_out_norm_gate_quant_fp8_prefill_strip(
    bool z_is_bf16, uint8_t* x_fp8, float* x_scales,
    const __half* lin_o_strip, const void* z_raw, const float* z_w_scales, const float* norm_w,
    uint32_t dst_t0, uint32_t st_T, float eps, cudaStream_t stream,
    const float* z_x_scales = nullptr);

void launch_gdn_zero_pad_fp8_rows(
    uint8_t* x_fp8, float* x_scales, uint32_t T, uint32_t Tp, cudaStream_t stream);

void launch_gdn_out_norm_gate(
    float* lin_o, const float* z, const float* norm_w,
    uint32_t Hv, uint32_t Dl, uint32_t T, float eps, cudaStream_t stream);

bool launch_gdn_commit_recovery(
    void* const* state_ptrs, const uint8_t* vhead_tiled,
    const float* rec_delta, const float* rec_k, const float* rec_decay,
    const uint32_t* d_n_acc, uint32_t num_gdn_layers, uint32_t Hk, uint32_t Hv, uint32_t Dl,
    cudaStream_t stream, bool state_bf16 = false);

void launch_mtp_commit_conv_ple_tail(
    float** gdn_hist_ptrs, float** gdn_snap_hist_ptrs, uint32_t num_gdn_layers, uint32_t lin_hist_elems,
    float* ple_hist, float** ple_snap_hist_ptrs, uint32_t ple_hist_elems,
    int32_t* ple_prev, int32_t** ple_snap_prev_ptrs, uint32_t ple_prev_elems,
    float* mtp_tail_R, const float* mtp_saved_R, uint32_t hc_dim,
    const uint32_t* d_n_acc, uint32_t kd, cudaStream_t stream);

/* ============================================================================
 * 4. kernels_qsa.cu: QSA Prep, Indexer, Decode Split-K & Flash-QSA Prefill
 * ============================================================================ */

void launch_qsa_attn_prep(
    bool kv_fp8, float* d_q, float* d_gate, void* k_cache, void* v_cache,
    float* k_scale, float* v_scale, float* d_iqn, float* ik_cache,
    const float* d_qg, const float* d_kp, const float* d_vp, const float* d_iqk,
    const float* q_norm, const float* k_norm, const float* idx_q_norm,
    uint32_t H, uint32_t Hkv, uint32_t D, uint32_t Hi, uint32_t Di,
    uint32_t pos0, uint32_t T, const DecodeControl* ctrl, float eps, RopeArgs rp,
    uint32_t ik_ring_mask, const uint32_t* d_valid_T, cudaStream_t stream,
    const int32_t* page_table = nullptr,
    bool kv_nvfp4 = false, uint8_t* k_bscale = nullptr, uint8_t* v_bscale = nullptr,
    const int32_t* d_pos3d = nullptr, int32_t rope_delta = 0);

void launch_qsa_attn_prep_prefill_f16(
    bool kv_fp8, bool qg_is_bf16,
    __half* d_q_f16, __half* d_gate_f16, void* k_cache, void* v_cache,
    float* k_scale, float* v_scale, float* d_iqn, float* ik_cache,
    const void* d_qg_raw, const float* q_w_scales, const float* q_x_scales,
    const float* d_kp, const float* d_vp, const float* d_iqk,
    const float* q_norm, const float* k_norm, const float* idx_q_norm,
    uint32_t H, uint32_t Hkv, uint32_t D, uint32_t Hi, uint32_t Di,
    uint32_t pos0, uint32_t T, float eps, RopeArgs rp, float q_scale,
    uint32_t ik_ring_mask, cudaStream_t stream, const int32_t* page_table = nullptr,
    bool kv_nvfp4 = false, uint8_t* k_bscale = nullptr, uint8_t* v_bscale = nullptr,
    const int32_t* d_pos3d = nullptr, int32_t rope_delta = 0);

void launch_qsa_block_key(
    bool idx_fp8, void* block_key, float* block_key_scale,
    const float* ik_cache, const float* idx_k_norm,
    uint32_t pos0, uint32_t T, const DecodeControl* ctrl,
    uint32_t ratio, uint32_t Di, float eps, RopeArgs rp,
    uint32_t ik_ring_mask, const uint32_t* d_valid_T, cudaStream_t stream,
    const int32_t* page_table = nullptr,
    const int32_t* d_bk_pos3d = nullptr, int32_t rope_delta = 0);

void launch_qsa_gather_paged_block_keys(
    bool idx_fp8, void* dst_bk, float* dst_bks,
    const void* src_bk, const float* src_bks,
    const int32_t* page_table, uint32_t n_blocks, uint32_t ratio, uint32_t Di,
    cudaStream_t stream);

void launch_qsa_coarse_key_update(
    uint8_t* coarse_key, float* coarse_scale,
    const uint8_t* block_key, const float* block_key_scale,
    uint32_t pos0, uint32_t T, const DecodeControl* ctrl,
    uint32_t ratio, uint32_t Di, const uint32_t* d_valid_T, cudaStream_t stream);

void launch_qsa_idx_coarse_score_select(
    int32_t* d_coarse_sel, float* d_coarse_scores,
    const float* d_iqn, const uint8_t* coarse_key, const float* coarse_scale,
    const DecodeControl* ctrl, uint32_t ratio, QsaCoarseScratch* d_coarse_scratch,
    cudaStream_t stream);

void launch_qsa_idx_score_ctrl(
    bool idx_fp8, float* d_idx_scores, const float* d_iqn,
    const void* block_key, const float* block_key_scale, const DecodeControl* ctrl,
    uint32_t score_blocks, uint32_t n_block_cap, uint32_t T,
    uint32_t Hi, uint32_t Di, uint32_t ratio, uint32_t k_blocks, cudaStream_t stream,
    QsaTopkScratch* d_topk_scratch = nullptr,
    const int32_t* page_table = nullptr,
    const int32_t* d_coarse_sel = nullptr);

void launch_qsa_idx_relu_sum_fp8(
    bool out_bf16, float* d_idx_scores, const void* d_lt_raw,
    const float* block_key_scale, const float* d_x_scale,
    uint32_t n_block_cap, uint32_t max_blocks, uint32_t max_blocks_p,
    uint32_t Hi, uint32_t pos_base, uint32_t st_T, uint32_t ratio, uint32_t k_blocks,
    cudaStream_t stream);

void launch_qsa_idx_relu_sum_f16(
    float* d_idx_scores, const __half* d_lt_raw,
    uint32_t n_block_cap, uint32_t max_blocks, uint32_t Hi,
    uint32_t pos_base, uint32_t st_T, uint32_t ratio, uint32_t k_blocks, cudaStream_t stream);

void launch_qsa_idx_score_batch(
    bool idx_fp8, float* d_idx_scores, const float* d_iqn_off,
    const void* block_key, const float* block_key_scale,
    uint32_t n_block_cap, uint32_t max_blocks, uint32_t st_T,
    uint32_t Hi, uint32_t Di, uint32_t pos_base, uint32_t ratio, uint32_t k_blocks,
    cudaStream_t stream, const int32_t* page_table = nullptr);

void launch_qsa_idx_select_expand(
    int32_t* d_sel_tokens, uint32_t* d_n_sel, uint32_t* d_is_sparse,
    const float* d_idx_scores, uint32_t n_block_cap, uint32_t k_blocks, uint32_t ratio,
    uint32_t pos_base, const DecodeControl* ctrl, uint32_t sel_stride, uint32_t T,
    cudaStream_t stream, QsaTopkScratch* d_topk_scratch = nullptr,
    const int32_t* d_coarse_sel = nullptr);

void launch_qsa_idx_select_blocks(
    int32_t* d_sel_blocks, uint32_t* d_is_sparse,
    const float* d_idx_scores, uint32_t n_block_cap, uint32_t k_blocks, uint32_t ratio,
    uint32_t pos_base, uint32_t T, cudaStream_t stream);

bool launch_qsa_idx_score_select_tiled_fp8_tc(
    int32_t* d_sel_blocks, uint32_t* d_is_sparse,
    const float* d_iqn, const uint8_t* block_key, const float* block_key_scale,
    void* d_scratch, uint64_t scratch_bytes,
    uint32_t T, uint32_t pos0, cudaStream_t stream,
    const int32_t* page_table = nullptr,
    const uint8_t* coarse_key = nullptr, const float* coarse_scale = nullptr);

void launch_qsa_group_union_blocks(
    int32_t* d_union_blk, uint8_t* d_union_mask, uint32_t* d_union_cnt,
    const int32_t* d_sel_blocks, const uint32_t* d_is_sparse,
    uint32_t T, uint32_t pos0, uint32_t k_blocks, uint32_t union_stride,
    cudaStream_t stream);

bool launch_qsa_attention_prefill_mq4(
    bool kv_fp8, __half* d_attn_o_f16,
    const __half* d_q_f16, const __half* d_gate_f16,
    const void* k_cache, const void* v_cache, const float* k_scale, const float* v_scale,
    const int32_t* d_union_blk, const uint8_t* d_union_mask, const uint32_t* d_union_cnt,
    uint32_t H, uint32_t Hkv, uint32_t pos0, uint32_t T, uint32_t union_stride,
    cudaStream_t stream, const int32_t* page_table = nullptr,
    bool kv_nvfp4 = false, const uint8_t* k_bscale = nullptr, const uint8_t* v_bscale = nullptr);

bool launch_qsa_attention_prefill_sparse_f16(
    bool kv_fp8, __half* d_attn_o_f16,
    const __half* d_q_f16, const __half* d_gate_f16,
    const void* k_cache, const void* v_cache, const float* k_scale, const float* v_scale,
    const int32_t* d_sel_blocks, uint32_t k_blocks,
    uint32_t H, uint32_t Hkv, uint32_t pos0, uint32_t t_off, uint32_t T_sparse,
    cudaStream_t stream, const int32_t* page_table = nullptr,
    bool kv_nvfp4 = false, const uint8_t* k_bscale = nullptr, const uint8_t* v_bscale = nullptr);

bool launch_qsa_attention_prefill_sparse_nvfp4_omma(
    __half* d_attn_o_f16,
    const __half* d_q_f16, const __half* d_gate_f16,
    const void* k_cache, const void* v_cache,
    const float* k_scale, const float* v_scale,
    const uint8_t* k_bscale, const uint8_t* v_bscale,
    const int32_t* d_sel_blocks,
    uint32_t k_blocks, uint32_t H, uint32_t Hkv, uint32_t D,
    uint32_t pos0, uint32_t t_off, uint32_t T_sparse,
    bool q_2term, cudaStream_t stream,
    const int32_t* page_table = nullptr);

bool launch_qsa_attention(
    bool kv_fp8, float* d_attn_o, float* d_attn_part,
    const float* d_q, const float* d_gate,
    const void* k_cache, const void* v_cache, const float* k_scale, const float* v_scale,
    const int32_t* d_sel_tokens, const uint32_t* d_n_sel, const uint32_t* d_is_sparse,
    uint32_t H, uint32_t Hkv, uint32_t D, uint32_t pos0, uint32_t T,
    const DecodeControl* ctrl, uint32_t sel_stride, uint32_t splits, float scale,
    cudaStream_t stream, const int32_t* page_table = nullptr,
    bool kv_nvfp4 = false, const uint8_t* k_bscale = nullptr, const uint8_t* v_bscale = nullptr);

void launch_qsa_attn_prep_batch_decode(
    bool kv_fp8, float* d_q, float* d_gate, void* k_cache, void* v_cache,
    float* k_scale, float* v_scale, float* d_iqn, float* ik_cache,
    const float* d_qg, const float* d_kp, const float* d_vp, const float* d_iqk,
    const float* q_norm, const float* k_norm, const float* idx_q_norm,
    uint32_t H, uint32_t Hkv, uint32_t D, uint32_t Hi, uint32_t Di,
    uint32_t B, const BatchDecodeControl* bctrl, float eps, RopeArgs rp,
    uint32_t ik_ring_mask, uint64_t kv_stride_b, uint64_t kv_scale_stride, uint64_t ik_stride,
    cudaStream_t stream, const int32_t* page_tables = nullptr, uint32_t page_table_stride = 0u,
    bool kv_nvfp4 = false, uint8_t* k_bscale = nullptr, uint8_t* v_bscale = nullptr, uint64_t kv_bscale_stride = 0ull);

void launch_qsa_block_key_batch_decode(
    bool idx_fp8, void* block_key, float* block_key_scale,
    const float* ik_cache, const float* idx_k_norm,
    uint32_t B, const BatchDecodeControl* bctrl, uint32_t ratio, uint32_t Di,
    float eps, RopeArgs rp, uint32_t ik_ring_mask,
    uint64_t bk_stride_b, uint64_t bk_scale_stride, uint64_t ik_stride, cudaStream_t stream,
    const int32_t* page_tables = nullptr, uint32_t page_table_stride = 0u);

void launch_qsa_idx_score_batch_decode(
    bool idx_fp8, float* d_idx_scores, const float* d_iqn,
    const void* block_key, const float* block_key_scale, const BatchDecodeControl* bctrl,
    uint32_t score_blocks, uint32_t B, uint32_t n_block_cap,
    uint32_t Hi, uint32_t Di, uint32_t ratio, uint32_t k_blocks,
    uint64_t bk_stride_b, uint64_t bk_scale_stride, cudaStream_t stream,
    const int32_t* page_tables = nullptr, uint32_t page_table_stride = 0u);

void launch_qsa_idx_select_expand_batch_decode(
    int32_t* d_sel_tokens, uint32_t* d_n_sel, uint32_t* d_is_sparse,
    const float* d_idx_scores, uint32_t B, uint32_t n_block_cap, uint32_t k_blocks, uint32_t ratio,
    const BatchDecodeControl* bctrl, uint32_t sel_stride, cudaStream_t stream);

bool launch_qsa_attention_batch_decode(
    bool kv_fp8, float* d_attn_o, float* d_attn_part,
    const float* d_q, const float* d_gate,
    const void* k_cache, const void* v_cache, const float* k_scale, const float* v_scale,
    const int32_t* d_sel_tokens, const uint32_t* d_n_sel, const uint32_t* d_is_sparse,
    uint32_t H, uint32_t Hkv, uint32_t D, uint32_t B, const BatchDecodeControl* bctrl,
    uint32_t sel_stride, uint32_t splits, float scale,
    uint64_t kv_stride_b, uint64_t kv_scale_stride, cudaStream_t stream,
    const int32_t* page_tables = nullptr, uint32_t page_table_stride = 0u,
    bool kv_nvfp4 = false, const uint8_t* k_bscale = nullptr, const uint8_t* v_bscale = nullptr, uint64_t kv_bscale_stride = 0ull);

/* Multi-Step K1-Shared QSA Verify for Batched MTP (B = 1..32, K1 in {2, 3, 4}, step-major layout):
 * - 1x prep + 1x block_key + 1x ik_cache score stream + exact union-bitmask + 1x KV cache attention stream. */
void launch_qsa_attn_prep_batch_verify_k1(
    bool kv_fp8, float* d_q, float* d_gate, void* k_cache, void* v_cache,
    float* k_scale, float* v_scale, float* d_iqn, float* ik_cache,
    const float* d_qg, const float* d_kp, const float* d_vp, const float* d_iqk,
    const float* q_norm, const float* k_norm, const float* idx_q_norm,
    uint32_t H, uint32_t Hkv, uint32_t D, uint32_t Hi, uint32_t Di,
    uint32_t B, uint32_t K1, const BatchDecodeControl* bctrl0, float eps, RopeArgs rp,
    uint32_t ik_ring_mask, uint64_t kv_stride_b, uint64_t kv_scale_stride, uint64_t ik_stride,
    cudaStream_t stream, const int32_t* page_tables = nullptr, uint32_t page_table_stride = 0u,
    bool kv_nvfp4 = false, uint8_t* k_bscale = nullptr, uint8_t* v_bscale = nullptr, uint64_t kv_bscale_stride = 0ull);

void launch_qsa_block_key_batch_verify_k1(
    bool idx_fp8, void* block_key, float* block_key_scale,
    const float* ik_cache, const float* idx_k_norm,
    uint32_t B, uint32_t K1, const BatchDecodeControl* bctrl0, uint32_t ratio, uint32_t Di,
    float eps, RopeArgs rp, uint32_t ik_ring_mask,
    uint64_t bk_stride_b, uint64_t bk_scale_stride, uint64_t ik_stride, cudaStream_t stream,
    const int32_t* page_tables = nullptr, uint32_t page_table_stride = 0u);

void launch_qsa_idx_score_select_union_batch_verify_k1(
    bool idx_fp8,
    uint32_t* d_union_packed, uint32_t* d_union_cnt,
    int32_t* d_sel_blocks, uint32_t* d_is_sparse,
    float* d_idx_scores, const float* d_iqn,
    const void* block_key, const float* block_key_scale,
    const BatchDecodeControl* bctrl0,
    uint32_t B, uint32_t K1, uint32_t idx_scores_T, uint32_t n_block_cap,
    uint32_t Hi, uint32_t Di, uint32_t ratio, uint32_t k_blocks, uint32_t union_stride,
    uint64_t bk_stride_b, uint64_t bk_scale_stride, cudaStream_t stream,
    const int32_t* page_tables = nullptr, uint32_t page_table_stride = 0u);

bool launch_qsa_attention_batch_verify_k1(
    bool kv_fp8, float* d_attn_o, float* d_attn_part,
    const float* d_q, const float* d_gate,
    const void* k_cache, const void* v_cache, const float* k_scale, const float* v_scale,
    const uint32_t* d_union_packed, const uint32_t* d_union_cnt,
    uint32_t H, uint32_t Hkv, uint32_t D, uint32_t B, uint32_t K1,
    const BatchDecodeControl* bctrl0, uint32_t ratio, uint32_t union_stride,
    uint32_t splits, float scale,
    uint64_t kv_stride_b, uint64_t kv_scale_stride, cudaStream_t stream,
    const int32_t* page_tables = nullptr, uint32_t page_table_stride = 0u,
    bool kv_nvfp4 = false, const uint8_t* k_bscale = nullptr, const uint8_t* v_bscale = nullptr, uint64_t kv_bscale_stride = 0ull);

/* Sprint 34B: Batched W*B & c1-Tree QSA Verify Fusion (1x block_key & 1x KV DRAM stream for W <= 8) */
void launch_qsa_idx_score_batch_verify(
    bool idx_fp8, float* d_idx_scores, const float* d_iqn,
    const void* block_key, const float* block_key_scale, const BatchDecodeControl* bctrl0,
    uint32_t score_blocks, uint32_t B, uint32_t W, uint32_t n_block_cap,
    uint32_t Hi, uint32_t Di, uint32_t ratio, uint32_t k_blocks,
    uint64_t bk_stride_b, uint64_t bk_scale_stride, cudaStream_t stream,
    const int32_t* page_tables = nullptr, uint32_t page_table_stride = 0u,
    bool tree_single_session = false);

void launch_qsa_idx_select_expand_batch_verify(
    int32_t* d_sel_tokens, uint32_t* d_n_sel, uint32_t* d_is_sparse,
    const float* d_idx_scores, uint32_t B, uint32_t W,
    uint32_t n_block_cap, uint32_t k_blocks, uint32_t ratio,
    const BatchDecodeControl* bctrl0, uint32_t sel_stride, cudaStream_t stream,
    bool tree_single_session = false);

void launch_qsa_idx_select_union_batch_verify(
    uint32_t* d_union_packed, uint32_t* d_union_cnt,
    int32_t* d_sel_blocks, uint32_t* d_is_sparse,
    const float* d_idx_scores,
    const BatchDecodeControl* bctrl0,
    uint32_t B, uint32_t W, uint32_t n_block_cap,
    uint32_t k_blocks, uint32_t ratio, uint32_t union_stride,
    cudaStream_t stream);

bool launch_qsa_attention_batch_verify(
    bool kv_fp8, float* d_attn_o, float* d_attn_part,
    const float* d_q, const float* d_gate,
    const void* k_cache, const void* v_cache, const float* k_scale, const float* v_scale,
    const uint32_t* d_union_packed, const uint32_t* d_union_cnt,
    uint32_t H, uint32_t Hkv, uint32_t D, uint32_t B, uint32_t W,
    const BatchDecodeControl* bctrl0, uint32_t ratio, uint32_t union_stride,
    uint32_t splits, float scale,
    uint64_t kv_stride_b, uint64_t kv_scale_stride, cudaStream_t stream,
    const int32_t* page_tables = nullptr, uint32_t page_table_stride = 0u,
    bool kv_nvfp4 = false, const uint8_t* k_bscale = nullptr, const uint8_t* v_bscale = nullptr, uint64_t kv_bscale_stride = 0ull);

/* ============================================================================
 * 5. kernels_prefill_hc.cu: HC, Prefill Quant/Epilogue, Embed, MTP, Utils
 * ============================================================================ */

void launch_mul_diag_scale(
    float* out, const float* x, const float* dscale, uint32_t T, uint32_t K, cudaStream_t stream);

void launch_f32_to_bf16(
    __nv_bfloat16* dst, const float* src, uint64_t n, cudaStream_t stream);

void launch_bf16_to_f32(
    float* dst, const __nv_bfloat16* src, uint64_t n, cudaStream_t stream);

void launch_gather_rows_to_f32(
    bool src_is_bf16, float* dst_f32, const void* src,
    const uint32_t* d_row_indices, uint32_t n_rows, uint32_t row_elems, cudaStream_t stream);

void launch_f32_to_f16_clamped(
    __half* dst, const float* src, uint64_t n, cudaStream_t stream);

void launch_gemm_skinny_bf16_prefill(
    float* out, const __nv_bfloat16* w, const float* x,
    uint32_t T, uint32_t N, uint32_t K, cudaStream_t stream);

void launch_dequant_fp8_to_bf16(
    __nv_bfloat16* dst, const uint8_t* w, const float* scales,
    uint32_t row0, uint32_t nr, uint32_t K, cudaStream_t stream);

void launch_dequant_nvfp4_to_bf16(
    __nv_bfloat16* dst, const uint8_t* w, const uint8_t* bs, const float* gsc,
    uint32_t row0, uint32_t nr, uint32_t K, uint32_t Kp, cudaStream_t stream);

void launch_quant_f32_to_fp8_pertoken(
    uint8_t* dst, float* dst_scale, const float* src,
    uint32_t T, uint32_t Tp, uint32_t K, cudaStream_t stream);

void launch_quant_f16_to_fp8_pertoken(
    uint8_t* dst, float* dst_scale, const __half* src,
    uint32_t T, uint32_t Tp, uint32_t K, cudaStream_t stream);

void launch_quant_fp8_to_nvfp4_swizzled(
    uint8_t* dst_q, uint8_t* dst_sf, const uint8_t* src_fp8, const float* src_x_scales,
    uint32_t T, uint32_t Tp128, uint32_t K, float g_x, cudaStream_t stream);

void launch_quant_f16_to_nvfp4_swizzled(
    uint8_t* dst_q, uint8_t* dst_sf, const __half* src_f16,
    uint32_t T, uint32_t Tp128, uint32_t K, float g_x, cudaStream_t stream);

void launch_dequant_nvfp4_to_fp8_perrow(
    uint8_t* dst, float* dst_row_scale, const uint8_t* w, const uint8_t* bs, const float* gsc,
    uint32_t row0, uint32_t nr, uint32_t K, uint32_t Kp, cudaStream_t stream);

void launch_quant_f32_to_nvfp4_pad(
    uint8_t* dst_q, uint8_t* dst_sf, float* d_amax_tmp, float* d_x_scale,
    const float* x_f32, uint32_t T, uint32_t Tp, uint32_t K, uint32_t Kp, cudaStream_t stream);

void launch_cublaslt_scale_epilogue(
    bool raw_is_bf16, bool w_per_row, bool x_per_tok,
    float* out, const void* raw, const float* w_scales, const float* x_scales,
    float extra_scale, uint32_t T, uint32_t nr, uint32_t ld_raw, uint32_t row0, uint32_t N,
    cudaStream_t stream);

void launch_embed_gather_hc(
    float* d_R, const __nv_bfloat16* embed_w, const int32_t* d_tokens, const DecodeControl* ctrl,
    uint32_t T, uint32_t E, uint32_t hc, uint32_t vocab_size, cudaStream_t stream);

void launch_embed_gather_hc_batch_ctrl(
    float* d_R, const __nv_bfloat16* embed_w, const BatchDecodeControl* bctrl,
    uint32_t B, uint32_t E, uint32_t hc, uint32_t vocab_size, cudaStream_t stream);

/* Overwrite d_R[row, 0..hc-1, 0..E-1] with BF16 vision embeddings (converted to FP32).
 * If d_dst_rows != nullptr, row = d_dst_rows[i]; otherwise row = dst_row_offset + i. */
void launch_scatter_vision_embed_hc(
    float* d_R, const __nv_bfloat16* d_vis_emb, const uint32_t* d_dst_rows,
    uint32_t n_rows, uint32_t dst_row_offset, uint32_t src_row_offset,
    uint32_t E, uint32_t hc, cudaStream_t stream);

void launch_hc_norm(
    float* d_xn, const float* R_in, const float* hc_norm,
    uint32_t E, uint32_t hc, uint32_t T, float eps, cudaStream_t stream,
    const SteerLaunchCtx* steer_ctx = nullptr, float* R_mut = nullptr);

void launch_hc_combine_and_norm(
    float* d_R, float* d_xn, const float* d_blk, const float* d_inj, const float* hc_norm,
    uint32_t E, uint32_t hc, uint32_t T, float eps, cudaStream_t stream,
    const SteerLaunchCtx* steer_ctx = nullptr);

void launch_steer_apply_hc(
    bool r_is_bf16, void* d_R,
    uint32_t E, uint32_t hc, uint32_t T,
    const SteerLaunchCtx& steer_ctx, cudaStream_t stream);

void launch_hc_norm_quant_inject_prefill(
    int blk_mode, bool store_bf16,
    void* d_R, float* d_xn, uint8_t* d_x_fp8, float* d_lt_x_scale, float* d_inj,
    const void* blk_ptr, const float* hc_norm, const __nv_bfloat16* inj_w,
    uint32_t T, uint32_t Tp, float eps, const float* blk_w_scales, cudaStream_t stream,
    bool r_is_bf16 = false, const float* blk_x_scales = nullptr);

void launch_hc_down_act_inject(
    float* d_lo, float* d_inj, const uint8_t* down_data, const float* down_scales,
    const __nv_bfloat16* inj_w, const float* d_xn,
    uint32_t T, uint32_t rank, uint32_t hc, uint32_t hc_dim, bool want_inject, cudaStream_t stream);

void launch_hc_lo_act(
    float* d_lo, uint64_t lo_n, uint32_t hc, cudaStream_t stream);

void launch_hc_down_scale_act_quant(
    bool out_bf16, uint8_t* dst_fp8, float* dst_scales,
    const void* raw_in, const float* w_scales, const float* x_scales,
    uint32_t T, uint32_t Tp, uint32_t rank, uint32_t hc, cudaStream_t stream);

void launch_hc_up_scale_mix(
    bool out_bf16, bool xn_is_fp8,
    float* d_mixed, const void* d_lt_raw, const float* up_scales, const float* lo_sc,
    const void* xn_or_fp8, const float* xn_scales,
    uint32_t E, uint32_t hc, uint32_t T, cudaStream_t stream);

void launch_hc_up_scale_mix_fused(
    bool out_bf16,
    const void* up_raw, const float* up_scales, const float* lo_sc,
    const uint8_t* xn_fp8, const float* xn_scales,
    uint8_t* dst_fp8, float* dst_fp8_sc,
    __nv_bfloat16* dst_bf16,
    uint8_t* dst_nvfp4_q, uint8_t* dst_nvfp4_sf, float* dst_nvfp4_gsc,
    const __nv_bfloat16* sh_gate_w, float* dst_sh_gate_logit,
    float* dst_mixed_f32,
    uint32_t T, uint32_t Tp, cudaStream_t stream);

bool launch_hc_up_mix_prefill_fp8_tc(
    const uint8_t* lo_fp8, const float* lo_sc,
    const uint8_t* up_w_data, const float* up_w_scales,
    const uint8_t* xn_fp8, const float* xn_scales,
    uint8_t* dst_fp8, float* dst_fp8_sc,
    __nv_bfloat16* dst_bf16,
    uint8_t* dst_nvfp4_q, uint8_t* dst_nvfp4_sf, float* dst_nvfp4_gsc,
    const __nv_bfloat16* sh_gate_w, float* dst_sh_gate_logit,
    float* dst_mixed_f32,
    __nv_bfloat16* tmp_bf16,
    uint32_t T, uint32_t Tp, uint32_t E, uint32_t rank, uint32_t hc, cudaStream_t stream);

bool launch_hc_up_mix_prefill_fp8_tc_v2(
    const uint8_t* lo_fp8, const float* lo_sc,
    const uint8_t* up_w_data, const float* up_w_scales,
    const uint8_t* xn_fp8, const float* xn_scales,
    uint8_t* dst_fp8, float* dst_fp8_sc,
    __nv_bfloat16* dst_bf16,
    uint8_t* dst_nvfp4_q, uint8_t* dst_nvfp4_sf, float* dst_nvfp4_gsc,
    const __nv_bfloat16* sh_gate_w, float* dst_sh_gate_logit,
    float* dst_mixed_f32,
    __nv_bfloat16* tmp_bf16,
    uint32_t T, uint32_t Tp, uint32_t E, uint32_t rank, uint32_t hc, cudaStream_t stream);

void launch_hc_mix_rows(
    float* d_mixed, const float* d_up, const float* d_xn,
    uint32_t E, uint32_t hc, uint32_t T, cudaStream_t stream);

void launch_hc_up_mix_fp8(
    float* d_mixed, const uint8_t* up_data, const float* up_scales,
    const float* d_lo, const float* d_xn,
    uint32_t T, uint32_t E, uint32_t rank, uint32_t hc, cudaStream_t stream);

void launch_hc_combine(
    float* R, const float* blk, const float* inj,
    uint32_t E, uint32_t hc, uint32_t T, cudaStream_t stream);

void launch_mtp_prep_norms(
    float* d_en, float* d_hn, const __nv_bfloat16* embed_w, const int32_t* d_tokens,
    const float* d_R_pre, const float* norm_emb, const float* norm_hid,
    uint32_t T, uint32_t E, uint32_t hc, uint32_t vocab_size, float eps, cudaStream_t stream,
    const __nv_bfloat16* d_vis_emb = nullptr, const int32_t* d_vis_row_map = nullptr);

void launch_mtp_combine_streams(
    float* d_mtp_R, const float* d_ep, const float* d_hp,
    uint32_t T, uint32_t E, uint32_t hc, cudaStream_t stream);

void launch_mtp_init_cycle(
    MtpCycleState* st, const MtpCycleInput* in, cudaStream_t stream);

void launch_mtp_set_draft_ctrl(
    DecodeControl* ctrl, const MtpCycleState* st, uint32_t d, cudaStream_t stream);

void launch_mtp_set_verify_ctrl(
    DecodeControl* ctrl, const MtpCycleState* st, cudaStream_t stream);

void launch_mtp_eval_accept(
    MtpCycleState* st, uint32_t* d_n_acc, uint32_t kd, cudaStream_t stream,
    int32_t eos0 = -1, int32_t eos1 = -1);

/* ============================================================================
 * 6. kernels_sampler.cu: Multi-CTA On-GPU Radix Top-K / Min-P / Top-P Sampler
 * ============================================================================ */

void launch_presence_set_tokens(
    uint32_t* d_presence_bits,
    uint32_t presence_words,
    uint32_t vocab_size,
    const PresenceTokenUpdate* d_updates,
    uint32_t n_updates,
    cudaStream_t stream);

bool launch_radix_sample_batch(
    int32_t* d_out_tokens,
    const float* d_logits,
    const SamplingRowParams* d_params,
    const SamplingRowParams* h_params,
    RadixSamplerState* d_state,
    uint32_t B, uint32_t vocab_size,
    cudaStream_t stream,
    const uint32_t* d_presence_bits = nullptr,
    uint32_t presence_words = 0u);

/* Lossless speculative verification sampler for B_rows <= MAX_BATCH_SESSIONS (32).
 * Supports heterogeneous greedy (T <= 0 or top_k == 1) and stochastic (T > 0) rows in
 * the same verify wave, with optional per-slot GPU presence_penalty bitset + in-step
 * speculative draft prefix tracking so multi-token DFlash2/MTP verification remains
 * 100% mathematically lossless even when presence_penalty != 0.0f:
 *   - Greedy rows emit exact argmax (identical to launch_radix_sample_batch).
 *   - Stochastic rows with draft token d >= 0 run exact rejection sampling u < p(d)
 *     against the exact post-(Top-K, Min-P, Top-P) filtered distribution p, and on rejection
 *     resample via Gumbel-Max from exact normalized residual p'(v) = p(v)/(1-p(d)) for v != d.
 *   - Stochastic rows with no draft token (d < 0, e.g. bonus row) sample directly from p.
 * Draft token source: d_explicit_drafts[r] if non-null, else (gr < spec_B*spec_kd ? d_vtoks[gr+spec_B] : -1). */
bool launch_radix_sample_spec_verify(
    int32_t* d_out_tokens,
    const float* d_logits,
    const SamplingRowParams* d_params,
    const SamplingRowParams* h_params,
    const int32_t* d_vtoks,
    uint32_t spec_B,
    uint32_t spec_kd,
    RadixSamplerState* d_state,
    uint32_t B_rows, uint32_t vocab_size,
    cudaStream_t stream,
    const int32_t* d_explicit_drafts = nullptr,
    const uint32_t* d_presence_bits = nullptr,
    uint32_t presence_words = 0u,
    uint32_t spec_row_base = 0u);

/* Sprint 39B: Compressed HC residual R (Block-16 Adaptive INT8/E3M4 or Block-32 INT8) */
void launch_hc_r_bf16_to_i8(
    int8_t* R_q, __half* R_sc, const __nv_bfloat16* R_bf16, uint32_t T, cudaStream_t stream);
void launch_hc_r_i8_to_bf16(
    __nv_bfloat16* R_bf16, const int8_t* R_q, const __half* R_sc, uint32_t T, cudaStream_t stream);
void launch_hc_r_f32_to_i8(
    int8_t* R_q, __half* R_sc, const float* R_f32, uint32_t T, cudaStream_t stream);
void launch_hc_r_i8_to_f32(
    float* R_f32, const int8_t* R_q, const __half* R_sc, uint32_t T, cudaStream_t stream);

bool launch_hc_mix_l2_fused_prefill_ri8(
    int8_t*              R_q,
    __half*              R_sc,
    float*               d_inj,
    const __nv_bfloat16* blk_bf16,
    const float*         blk_w_scales,
    const float*         blk_x_scales,
    const float*         hc_norm_gamma,
    const __nv_bfloat16* hc_inject_w,
    const uint8_t*       hc_down_w,
    const float*         hc_down_w_scales,
    const uint8_t*       hc_up_w,
    const float*         hc_up_w_scales,
    __nv_bfloat16*       dst_mixed_bf16,
    uint8_t*             dst_mixed_fp8,
    float*               dst_mixed_fp8_sc,
    const __nv_bfloat16* sh_gate_w,
    float*               dst_sh_gate_logit,
    void*                d_scratch,
    size_t               scratch_bytes,
    uint32_t             T,
    uint32_t             E,
    uint32_t             rank,
    uint32_t             hc,
    float                eps,
    cudaStream_t         stream,
    uint32_t             Tp = 0u);

bool launch_moe_hc_mix_l2_fused_prefill_ri8(
    int8_t*              R_q,
    __half*              R_sc,
    float*               d_inj,
    const void*          d_moe_out,
    bool                 moe_is_f32,
    const __nv_bfloat16* d_sh_out_bf16,
    const float*         d_sh_gate_logit,
    const float*         sh_w_scales,
    const float*         sh_x_scales,
    const float*         next_hc_norm,
    const __nv_bfloat16* next_hc_inject_w,
    const uint8_t*       next_hc_down_w,
    const float*         next_hc_down_sc,
    const uint8_t*       next_hc_up_w,
    const float*         next_hc_up_sc,
    __nv_bfloat16*       dst_mixed_bf16,
    uint8_t*             dst_mixed_fp8,
    float*               dst_mixed_fp8_sc,
    void*                d_scratch,
    size_t               scratch_bytes,
    uint32_t             T,
    uint32_t             E,
    uint32_t             rank,
    uint32_t             hc,
    float                eps,
    cudaStream_t         stream,
    uint32_t             Tp = 0u);

} /* namespace qwen4 */
