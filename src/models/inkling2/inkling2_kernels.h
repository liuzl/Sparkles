#pragma once
/*
 * Pure host kernel launcher declarations for the bespoke Inkling-2-Mini SM121 backend.
 */

#include "inkling2_config.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace sparkles {
namespace ink2 {

/* 1. Embedding + embed_norm: tokens[M] -> out[M, H] (BF16) */
void launch_embed_norm(const int32_t* d_tokens,
                       const __nv_bfloat16* d_embed,
                       const __nv_bfloat16* d_embed_norm_w,
                       __nv_bfloat16* d_out,
                       uint32_t M,
                       cudaStream_t stream);

/* 2. BlockAttentionResidual:
 *    block_states[num_blocks, M, H] (BF16) + partial[M, H] (FP32 or BF16) -> out[num_q, M, H] (FP32)
 *    If partial_is_fp32 == false, partial_bf16 is used instead of partial_f32. */
void launch_block_attn_res(const __nv_bfloat16* const* d_block_ptrs,
                           uint32_t num_blocks,
                           const float* d_partial_f32,
                           const __nv_bfloat16* d_partial_bf16,
                           const float* d_queries, /* [num_q, H] FP32 */
                           uint32_t num_q,
                           float* d_out,           /* [num_q, M, H] FP32 */
                           uint32_t M,
                           cudaStream_t stream);

/* Fused single-query BlockAttentionResidual + RMSNorm -> BF16 (eliminates d_attn_in/d_mlp_in write+read) */
void launch_block_attn_res_rmsnorm(const __nv_bfloat16* const* d_block_ptrs,
                                   uint32_t num_blocks,
                                   const float* d_partial_f32,
                                   const __nv_bfloat16* d_partial_bf16,
                                   const float* d_query,        /* [H] FP32 */
                                   const __nv_bfloat16* d_norm_w, /* [H] BF16 */
                                   __nv_bfloat16* d_out,        /* [M, H] BF16 */
                                   uint32_t M,
                                   cudaStream_t stream);

/* Fused 3-query BlockAttentionResidual + 3x RMSNorm for full layers (no messages) */
void launch_block_attn_res_3q_rmsnorm(const __nv_bfloat16* const* d_block_ptrs,
                                      uint32_t num_blocks,
                                      const __nv_bfloat16* d_partial_bf16,
                                      const float* d_queries,        /* [3, H] FP32 */
                                      const __nv_bfloat16* d_qw,
                                      const __nv_bfloat16* d_kw,
                                      const __nv_bfloat16* d_vw,
                                      __nv_bfloat16* d_q_out,
                                      __nv_bfloat16* d_k_out,
                                      __nv_bfloat16* d_v_out,
                                      uint32_t M,
                                      cudaStream_t stream);

/* 3. MessageGate:
 *    y = (1 - tanh(W_f @ z)) * h + tanh(W_g @ z) * m, where z = W_d @ cat(norm(h), norm(m)) */
void launch_message_gate_prep(const float* d_h,
                              const float* d_m,
                              __nv_bfloat16* d_cat_normed, /* [M, 2*H] BF16 */
                              uint32_t M,
                              cudaStream_t stream);

/* Fused MessageGate prep (RMSNorm [h; m]) + c.down ([64, 4608]) -> d_z [M, 64] FP32.
 * Eliminates d_cat_normed DRAM R/W and 1 kernel launch per call (48-SM Split-K TC for M <= 16). */
void launch_message_gate_fused(const float* d_h,
                               const float* d_m,
                               const __nv_bfloat16* d_w_down, /* [64, 4608] BF16 */
                               float* d_z,                    /* [M, 64] FP32 */
                               uint32_t M,
                               cudaStream_t stream);

void launch_message_gate_apply(const float* d_h,
                               const float* d_m,
                               const float* d_z,           /* [M, 64] FP32 */
                               const __nv_bfloat16* d_w_forget, /* [H, 64] BF16 */
                               const __nv_bfloat16* d_w_gain,   /* [H, 64] BF16 */
                               float* d_out,               /* [M, H] FP32 */
                               uint32_t M,
                               cudaStream_t stream);

/* Track 12D Fused Prefill MessageGate:
 *   - launch_message_gate_prep_down_prefill: single-pass RMSNorm([h; m]) + c.down ([64, 4608]) -> d_z [M, 64]
 *     (1 CTA owns all N=64 cols per BM tokens -> reads h & m ONCE from DRAM, zero d_cat_normed!)
 *   - launch_message_gate_apply_rmsnorm: Ozaki BF16-TC forget/gain apply + exact FP32 RMSNorm -> out_bf16 [M, H]
 *     (eliminates FP32 d_gate_out DRAM write + read completely!) */
void launch_message_gate_prep_down_prefill(const float* d_h,
                                           const float* d_m,
                                           const __nv_bfloat16* d_w_down, /* [64, 4608] BF16 */
                                           float* d_z,                    /* [M, 64] FP32 */
                                           uint32_t M,
                                           cudaStream_t stream);

void launch_message_gate_apply_rmsnorm(const float* d_h,
                                       const float* d_m,
                                       const float* d_z,                /* [M, 64] FP32 */
                                       const __nv_bfloat16* d_w_forget, /* [H, 64] BF16 */
                                       const __nv_bfloat16* d_w_gain,   /* [H, 64] BF16 */
                                       const __nv_bfloat16* d_rms_w,    /* [H] BF16 */
                                       __nv_bfloat16* d_out_bf16,       /* [M, H] BF16 */
                                       uint32_t M,
                                       cudaStream_t stream);

/* 4. RMSNorm: in[M, H] (FP32 or BF16) * w[H] (BF16) -> out[M, H] (BF16) */
void launch_rmsnorm_f32_to_bf16(const float* d_in,
                                const __nv_bfloat16* d_w,
                                __nv_bfloat16* d_out,
                                uint32_t M,
                                cudaStream_t stream);

void launch_rmsnorm_bf16_to_bf16(const __nv_bfloat16* d_in,
                                 const __nv_bfloat16* d_w,
                                 __nv_bfloat16* d_out,
                                 uint32_t M,
                                 cudaStream_t stream);

/* 5. Vectorized 2-row-per-warp 256-bit L2::evict_first BF16 GEMV & Fused Attention Projections */
void launch_bf16_gemv_bf16(const __nv_bfloat16* d_x,
                           const __nv_bfloat16* d_w,
                           __nv_bfloat16* d_y,
                           uint32_t M, uint32_t N, uint32_t K,
                           cudaStream_t stream);

void launch_bf16_gemv_f32(const __nv_bfloat16* d_x,
                          const __nv_bfloat16* d_w,
                          float* d_y,
                          uint32_t M, uint32_t N, uint32_t K,
                          cudaStream_t stream);

/* Direct zero-scratch small-batch (2 <= M <= 8) BF16 GEMM matching M=1 reduction order */
void launch_bf16_gemm_small_bf16(const __nv_bfloat16* d_x,
                                 const __nv_bfloat16* d_w,
                                 __nv_bfloat16* d_y,
                                 uint32_t M, uint32_t N, uint32_t K,
                                 cudaStream_t stream);

void launch_bf16_gemm_small_f32(const __nv_bfloat16* d_x,
                                const __nv_bfloat16* d_w,
                                float* d_y,
                                uint32_t M, uint32_t N, uint32_t K,
                                cudaStream_t stream);

/* Fused Q(3072)+R(384)+Gate(3072)+Sink(24,f32) [+ optional K(1024)+V(1024) when wk!=nullptr] for M==1 decode */
void launch_bf16_gemv_attn_fused(const __nv_bfloat16* d_x,
                                 const __nv_bfloat16* d_wq,
                                 const __nv_bfloat16* d_wr,
                                 const __nv_bfloat16* d_wgate,
                                 const __nv_bfloat16* d_wsink,
                                 const __nv_bfloat16* d_wk,
                                 const __nv_bfloat16* d_wv,
                                 __nv_bfloat16* d_q_out,
                                 __nv_bfloat16* d_r_out,
                                 __nv_bfloat16* d_gate_out,
                                 float* d_sink_out,
                                 __nv_bfloat16* d_k_out,
                                 __nv_bfloat16* d_v_out,
                                 cudaStream_t stream);

/* Fused K/V(1024, bf16) + dyn_sconv weight_proj(32, f32) for M==1 full-attention decode */
void launch_bf16_gemv_kv_dynw_fused(const __nv_bfloat16* d_x,
                                    const __nv_bfloat16* d_wkv,
                                    const __nv_bfloat16* d_wwp,
                                    __nv_bfloat16* d_kv_out,
                                    float* d_dynw_out,
                                    cudaStream_t stream);

/* 6. Static & Dynamic ShortConvolution (k=4):
 *    For prefill (single session, T tokens): updates d_state[3, C] in-place (unless write_state == false,
 *    used by transactional M=8 speculative verify which saves pre-conv inputs to d_save_in).
 *    For batched decode (B slots, 1 token each): updates d_state_base[slot_id * state_stride] in-place. */
void launch_static_sconv_prefill(const __nv_bfloat16* d_x,  /* [T, C] */
                                 const float* d_w,          /* [C, 4] FP32 (w[0]=t-3..w[3]=t) */
                                 float* d_state,            /* [3, C] FP32 (0=t-3, 1=t-2, 2=t-1) */
                                 __nv_bfloat16* d_out,      /* [T, C] */
                                 uint32_t T, uint32_t C,
                                 cudaStream_t stream,
                                 bool write_state = true,
                                 __nv_bfloat16* d_save_in = nullptr);

void launch_static_sconv_decode(const __nv_bfloat16* d_x,   /* [B, C] */
                                const float* d_w,           /* [C, 4] FP32 */
                                float* d_state_pool,        /* [max_batch, state_stride] */
                                uint32_t state_stride,
                                uint32_t state_offset,
                                const uint32_t* d_slot_ids, /* [B] */
                                __nv_bfloat16* d_out,       /* [B, C] */
                                uint32_t B, uint32_t C,
                                cudaStream_t stream);

void launch_dynamic_sconv_prefill(const __nv_bfloat16* d_x,    /* [T, 1024] */
                                  const float* d_dyn_w,        /* [T, 8, 4] FP32 (lag 0..3) */
                                  const __nv_bfloat16* d_stat_w, /* [4, 1024] BF16 (lag 0..3) */
                                  float* d_state,              /* [3, 1024] FP32 */
                                  __nv_bfloat16* d_out,        /* [T, 1024] */
                                  uint32_t T,
                                  cudaStream_t stream,
                                  bool write_state = true,
                                  __nv_bfloat16* d_save_in = nullptr);

void launch_dynamic_sconv_decode(const __nv_bfloat16* d_x,     /* [B, 1024] */
                                 const float* d_dyn_w,         /* [B, 8, 4] FP32 */
                                 const __nv_bfloat16* d_stat_w,/* [4, 1024] BF16 */
                                 float* d_state_pool,
                                 uint32_t state_stride,
                                 uint32_t state_offset,
                                 const uint32_t* d_slot_ids,
                                 __nv_bfloat16* d_out,         /* [B, 1024] */
                                 uint32_t B,
                                 cudaStream_t stream);

/* 7. Q / K / V / Rel post-projection norms & KV cache store */
void launch_q_rel_norm(const __nv_bfloat16* d_q_in,     /* [M, 24, 128] */
                       const __nv_bfloat16* d_q_scale,  /* [24, 128] */
                       __nv_bfloat16* d_q_out,          /* [M, 24, 128] */
                       const __nv_bfloat16* d_r_in,     /* [M, 24, 16] */
                       const __nv_bfloat16* d_r_scale,  /* [24, 16] */
                       __nv_bfloat16* d_r_out,          /* [M, 24, 16] */
                       const uint32_t* d_pos,           /* [M] */
                       bool is_full,
                       uint32_t M,
                       cudaStream_t stream);

/* Normalize K (L2Clip) and V (UnweightedRMSNorm) into scratch buffers (for race-free chunked SWA prefill) */
void launch_kv_norm_only(const __nv_bfloat16* d_k_in,  /* [M, 8, 128] */
                         const __nv_bfloat16* d_v_in,  /* [M, 8, 128] */
                         __nv_bfloat16* d_k_out,       /* [M, 8, 128] */
                         __nv_bfloat16* d_v_out,       /* [M, 8, 128] */
                         uint32_t M,
                         cudaStream_t stream);

/* Commit the last min(M, 1024) normalized tokens from scratch into sliding ring after prefill attention */
void launch_kv_ring_commit_sliding(const __nv_bfloat16* d_k_norm, /* [M, 8, 128] */
                                   const __nv_bfloat16* d_v_norm, /* [M, 8, 128] */
                                   __nv_bfloat16* d_ring_k,       /* [max_batch, 40, 1024, 8, 128] */
                                   __nv_bfloat16* d_ring_v,
                                   uint32_t swa_idx,
                                   uint32_t sess,
                                   uint32_t start_pos,
                                   uint32_t M,
                                   cudaStream_t stream);

/* Normalize K (L2Clip) and V (UnweightedRMSNorm) and write directly to sliding ring (decode, 1 tok/slot) */
void launch_kv_norm_store_sliding(const __nv_bfloat16* d_k_in,  /* [M, 8, 128] */
                                  const __nv_bfloat16* d_v_in,  /* [M, 8, 128] */
                                  __nv_bfloat16* d_ring_k,      /* [max_batch, 40, 1024, 8, 128] */
                                  __nv_bfloat16* d_ring_v,
                                  uint32_t swa_idx,
                                  const uint32_t* d_slot_ids,   /* [M] (or nullptr -> slot0) */
                                  const uint32_t* d_pos,        /* [M] */
                                  uint32_t M,
                                  cudaStream_t stream);

void launch_kv_norm_store_full(const __nv_bfloat16* d_k_in,     /* [M, 8, 128] */
                               const __nv_bfloat16* d_v_in,     /* [M, 8, 128] */
                               __nv_bfloat16* d_pool_k,         /* [num_pages, 8_full, 16, 8, 128] */
                               __nv_bfloat16* d_pool_v,
                               uint32_t full_idx,
                               const int32_t* d_page_tables,    /* [max_batch, max_pages_per_seq] */
                               uint32_t max_pages_per_seq,
                               const uint32_t* d_slot_ids,      /* [M] (or nullptr -> slot0) */
                               const uint32_t* d_pos,           /* [M] */
                               uint32_t M,
                               cudaStream_t stream);

/* 8. Relative logits: R[M, 24, 16] @ proj[16, 1024] -> rel_logits[M, 24, 1024] (BF16) */
void launch_rel_logits(const __nv_bfloat16* d_r,        /* [M, 24, 16] */
                       const __nv_bfloat16* d_proj,     /* [16, 1024] */
                       __nv_bfloat16* d_rel_logits,     /* [M, 24, 1024] */
                       uint32_t M,
                       cudaStream_t stream);

/* 9. Attention (Sliding W=1024 ring & Full paged KV) with RelBias + Per-Token Sink + Sigmoid Gate */
void launch_attn_sliding_prefill(const __nv_bfloat16* d_q,          /* [M, 24, 128] */
                                 const __nv_bfloat16* d_ring_k,     /* [max_batch, 40, 1024, 8, 128] */
                                 const __nv_bfloat16* d_ring_v,
                                 const __nv_bfloat16* d_chunk_k,    /* [M, 8, 128] normalized */
                                 const __nv_bfloat16* d_chunk_v,    /* [M, 8, 128] normalized */
                                 uint32_t swa_idx,
                                 uint32_t sess,
                                 uint32_t start_pos,
                                 const __nv_bfloat16* d_rel_logits, /* [M, 24, 1024] */
                                 const float* d_sinks,              /* [M, 24] */
                                 const __nv_bfloat16* d_gate,       /* [M, 3072] */
                                 __nv_bfloat16* d_out,              /* [M, 3072] (gated!) */
                                 uint32_t M,
                                 cudaStream_t stream);

void launch_attn_sliding(const __nv_bfloat16* d_q,          /* [M, 24, 128] */
                         const __nv_bfloat16* d_ring_k,     /* [max_batch, 40, 1024, 8, 128] */
                         const __nv_bfloat16* d_ring_v,
                         uint32_t swa_idx,
                         const __nv_bfloat16* d_rel_logits, /* [M, 24, 1024] */
                         const float* d_sinks,              /* [M, 24] */
                         const __nv_bfloat16* d_gate,       /* [M, 3072] */
                         const uint32_t* d_slot_ids,        /* [M] (or nullptr -> slot0) */
                         const uint32_t* d_pos,             /* [M] */
                         __nv_bfloat16* d_out,              /* [M, 3072] (gated!) */
                         uint32_t M,
                         cudaStream_t stream);

void launch_attn_full(const __nv_bfloat16* d_q,             /* [M, 24, 128] */
                      const __nv_bfloat16* d_pool_k,        /* [num_pages, 8_full, 16, 8, 128] */
                      const __nv_bfloat16* d_pool_v,
                      uint32_t full_idx,
                      const int32_t* d_page_tables,         /* [max_batch, max_pages_per_seq] */
                      uint32_t max_pages_per_seq,
                      const __nv_bfloat16* d_rel_logits,    /* [M, 24, 1024] */
                      const float* d_sinks,                 /* [M, 24] */
                      const __nv_bfloat16* d_gate,          /* [M, 3072] */
                      const uint32_t* d_slot_ids,           /* [M] (or nullptr -> slot0) */
                      const uint32_t* d_pos,                /* [M] */
                      __nv_bfloat16* d_out,                 /* [M, 3072] (gated!) */
                      uint32_t M,
                      cudaStream_t stream);

/* 10. Residual updates */
void launch_residual_add_bf16_to_f32(const __nv_bfloat16* d_a,
                                     const __nv_bfloat16* d_b,
                                     float* d_out,
                                     uint32_t n_elems,
                                     cudaStream_t stream);

void launch_bf16_to_f32(const __nv_bfloat16* d_in, float* d_out, uint32_t n_elems, cudaStream_t stream);

void launch_residual_add_f32_bf16_to_bf16(const float* d_res,
                                          const __nv_bfloat16* d_delta,
                                          __nv_bfloat16* d_out,
                                          uint32_t n_elems,
                                          cudaStream_t stream);

/* 11. MoE Router (parallel multi-CTA) + Native NVFP4 (L0..19) & MXFP8 (L20..23) Experts */
void launch_moe_router(const __nv_bfloat16* d_x,       /* [M, H] */
                       const __nv_bfloat16* d_w,       /* [128, H] */
                       const float* d_bias,            /* [128] */
                       float* d_router_scores,         /* [M, 128] scratch */
                       float* d_router_biased,         /* [M, 128] scratch */
                       int32_t* d_top_idx,             /* [M, 8] */
                       float* d_top_w,                 /* [M, 8] */
                       uint32_t M,
                       cudaStream_t stream);

void launch_moe_nvfp4(const __nv_bfloat16* d_x,        /* [M, H] */
                      const int32_t* d_top_idx,        /* [M, 8] */
                      const float* d_top_w,            /* [M, 8] */
                      const uint8_t* d_w13,            /* [128, 2304, 1152] */
                      const uint8_t* d_w13_scale,      /* [128, 2304, 144] F8_E4M3 */
                      const float* d_w13_factor,       /* [128] = amax / denom */
                      const uint8_t* d_w2,             /* [128, 2304, 576] */
                      const uint8_t* d_w2_scale,       /* [128, 2304, 72] F8_E4M3 */
                      const float* d_w2_factor,        /* [128] = amax / denom */
                      __nv_bfloat16* d_act_buf,        /* [M, 8, 1152] scratch */
                      __nv_bfloat16* d_out,            /* [M, H] */
                      uint32_t M,
                      cudaStream_t stream);

void launch_moe_mxfp8(const __nv_bfloat16* d_x,        /* [M, H] */
                      const int32_t* d_top_idx,        /* [M, 8] */
                      const float* d_top_w,            /* [M, 8] */
                      const uint8_t* d_w13,            /* [128, 2304, 2304] F8_E4M3 */
                      const uint8_t* d_w13_scale,      /* [128, 2304, 72] UE8M0 */
                      const uint8_t* d_w2,             /* [128, 2304, 1152] F8_E4M3 */
                      const uint8_t* d_w2_scale,       /* [128, 2304, 36] UE8M0 */
                      __nv_bfloat16* d_act_buf,        /* [M, 8, 1152] scratch */
                      __nv_bfloat16* d_out,            /* [M, H] */
                      uint32_t M,
                      cudaStream_t stream);

/* Release process-global MoE scratch workspace on engine teardown (zero leak under memcheck --leak-check full) */
void release_moe_scratch();

/* 12. Logit softcap (in-place FP32) + parallel 64-CTA greedy argmax */
void launch_logit_softcap(float* d_logits, uint32_t M, uint32_t V, cudaStream_t stream);

void launch_argmax_f32(const float* d_logits,
                       float* d_tmp_vals,   /* [M * 64] scratch */
                       int32_t* d_tmp_idxs, /* [M * 64] scratch */
                       int32_t* d_out_tok,
                       uint32_t M, uint32_t V, cudaStream_t stream);

/* 13. Copy a full-attention paged KV page (all 8 full logical layers, 16 tokens) */
void launch_copy_kv_page(__nv_bfloat16* d_pool_k,
                         __nv_bfloat16* d_pool_v,
                         int32_t dst_page,
                         int32_t src_page,
                         cudaStream_t stream);

/* 14. Transactional M=8 DSpark speculative verify/commit helpers (slot 0) */
void launch_prep_verify_m8_inputs(int32_t anchor_tok,
                                  const int32_t* d_draft_out,
                                  uint32_t start_pos,
                                  int32_t* d_tok_in,
                                  uint32_t* d_pos_in,
                                  uint32_t* d_slot_in,
                                  cudaStream_t stream);

/* Single-launch exact sconv prefix commit across all 48 logical layers for acc in 1..8 */
void launch_sconv_commit_prefix(float* d_sconv_slot0,
                                const __nv_bfloat16* d_verify_in,
                                uint32_t acc,
                                cudaStream_t stream);

/* Single-launch exact sliding-window KV ring commit across all 40 SWA layers for acc in 1..8 */
void launch_swa_verify_commit_all(const __nv_bfloat16* d_verify_k,
                                  const __nv_bfloat16* d_verify_v,
                                  __nv_bfloat16* d_ring_k,
                                  __nv_bfloat16* d_ring_v,
                                  uint32_t start_pos,
                                  uint32_t acc,
                                  cudaStream_t stream);

/* ============================================================================
 * 15. Per-Token-Head (D=128) Dynamic FP8 E4M3 KV Cache Kernels
 *     Full paged KV: data  [num_pages, 8_full, 16_page, 8_hkv, 128] (__nv_fp8_e4m3)
 *                    scale [num_pages, 8_full, 16_page, 8_hkv]      (float)
 *     Sliding ring:  data  [max_batch, 40_swa, 1024_win, 8_hkv, 128] (__nv_fp8_e4m3)
 *                    scale [max_batch, 40_swa, 1024_win, 8_hkv]      (float)
 * ============================================================================ */

/* Fuses K L2Clip + V UnweightedRMSNorm + per-(tok,head) FP8 quant + scale store to paged full KV */
void launch_kv_norm_store_full_fp8(const __nv_bfloat16* d_k_in,     /* [M, 8, 128] */
                                   const __nv_bfloat16* d_v_in,     /* [M, 8, 128] */
                                   __nv_fp8_e4m3* d_pool_k_fp8,     /* [num_pages, 8_full, 16, 8, 128] */
                                   __nv_fp8_e4m3* d_pool_v_fp8,
                                   float* d_pool_k_scale,           /* [num_pages, 8_full, 16, 8] */
                                   float* d_pool_v_scale,
                                   uint32_t full_idx,
                                   const int32_t* d_page_tables,    /* [max_batch, max_pages_per_seq] */
                                   uint32_t max_pages_per_seq,
                                   const uint32_t* d_slot_ids,      /* [M] (or nullptr -> slot0) */
                                   const uint32_t* d_pos,           /* [M] */
                                   uint32_t M,
                                   cudaStream_t stream);

/* Fuses K L2Clip + V UnweightedRMSNorm + per-(tok,head) FP8 quant + scale store to sliding ring */
void launch_kv_norm_store_sliding_fp8(const __nv_bfloat16* d_k_in,  /* [M, 8, 128] */
                                      const __nv_bfloat16* d_v_in,  /* [M, 8, 128] */
                                      __nv_fp8_e4m3* d_ring_k_fp8,  /* [max_batch, 40, 1024, 8, 128] */
                                      __nv_fp8_e4m3* d_ring_v_fp8,
                                      float* d_ring_k_scale,        /* [max_batch, 40, 1024, 8] */
                                      float* d_ring_v_scale,
                                      uint32_t swa_idx,
                                      const uint32_t* d_slot_ids,   /* [M] (or nullptr -> slot0) */
                                      const uint32_t* d_pos,        /* [M] */
                                      uint32_t M,
                                      cudaStream_t stream);

/* Quantize & commit last min(M, 1024) post-norm BF16 K/V scratch into FP8 sliding ring + scales */
void launch_kv_ring_commit_sliding_fp8(const __nv_bfloat16* d_k_norm, /* [M, 8, 128] */
                                       const __nv_bfloat16* d_v_norm, /* [M, 8, 128] */
                                       __nv_fp8_e4m3* d_ring_k_fp8,   /* [max_batch, 40, 1024, 8, 128] */
                                       __nv_fp8_e4m3* d_ring_v_fp8,
                                       float* d_ring_k_scale,         /* [max_batch, 40, 1024, 8] */
                                       float* d_ring_v_scale,
                                       uint32_t swa_idx,
                                       uint32_t sess,
                                       uint32_t start_pos,
                                       uint32_t M,
                                       cudaStream_t stream);

/* Full paged FP8 attention:
 *   - is_prefill=false (decode B >= 1): split-K (B<=4) / 16-qw (B>4) 128-bit FP8 KV loads
 *   - is_prefill=true (chunked prefill): exact-FP32 SMEM-tiled FlashAttention (24x KV reuse) */
void launch_attn_full_fp8(const __nv_bfloat16* d_q,             /* [M, 24, 128] */
                          const __nv_fp8_e4m3* d_pool_k_fp8,    /* [num_pages, 8_full, 16, 8, 128] */
                          const __nv_fp8_e4m3* d_pool_v_fp8,
                          const float* d_pool_k_scale,          /* [num_pages, 8_full, 16, 8] */
                          const float* d_pool_v_scale,
                          uint32_t full_idx,
                          const int32_t* d_page_tables,         /* [max_batch, max_pages_per_seq] */
                          uint32_t max_pages_per_seq,
                          const __nv_bfloat16* d_rel_logits,    /* [M, 24, 1024] */
                          const float* d_sinks,                 /* [M, 24] */
                          const __nv_bfloat16* d_gate,          /* [M, 3072] */
                          const uint32_t* d_slot_ids,           /* [M] (or nullptr -> slot0) */
                          const uint32_t* d_pos,                /* [M] */
                          __nv_bfloat16* d_out,                 /* [M, 3072] (gated!) */
                          uint32_t M,
                          bool is_prefill,
                          cudaStream_t stream);

/* Sliding-window decode FP8 attention (128-bit FP8 ring loads + rel_logits + sink + gate) */
void launch_attn_sliding_fp8(const __nv_bfloat16* d_q,          /* [M, 24, 128] */
                             const __nv_fp8_e4m3* d_ring_k_fp8, /* [max_batch, 40, 1024, 8, 128] */
                             const __nv_fp8_e4m3* d_ring_v_fp8,
                             const float* d_ring_k_scale,       /* [max_batch, 40, 1024, 8] */
                             const float* d_ring_v_scale,
                             uint32_t swa_idx,
                             const __nv_bfloat16* d_rel_logits, /* [M, 24, 1024] */
                             const float* d_sinks,              /* [M, 24] */
                             const __nv_bfloat16* d_gate,       /* [M, 3072] */
                             const uint32_t* d_slot_ids,        /* [M] (or nullptr -> slot0) */
                             const uint32_t* d_pos,             /* [M] */
                             __nv_bfloat16* d_out,              /* [M, 3072] (gated!) */
                             uint32_t M,
                             cudaStream_t stream);

/* Sliding-window chunked prefill FP8 attention:
 *   past (kp < start_pos) from FP8 ring + scales; current chunk (kp >= start_pos) from BF16 scratch */
void launch_attn_sliding_prefill_fp8(const __nv_bfloat16* d_q,          /* [M, 24, 128] */
                                     const __nv_fp8_e4m3* d_ring_k_fp8, /* [max_batch, 40, 1024, 8, 128] */
                                     const __nv_fp8_e4m3* d_ring_v_fp8,
                                     const float* d_ring_k_scale,       /* [max_batch, 40, 1024, 8] */
                                     const float* d_ring_v_scale,
                                     const __nv_bfloat16* d_chunk_k,    /* [M, 8, 128] normalized BF16 */
                                     const __nv_bfloat16* d_chunk_v,    /* [M, 8, 128] normalized BF16 */
                                     uint32_t swa_idx,
                                     uint32_t sess,
                                     uint32_t start_pos,
                                     const __nv_bfloat16* d_rel_logits, /* [M, 24, 1024] */
                                     const float* d_sinks,              /* [M, 24] */
                                     const __nv_bfloat16* d_gate,       /* [M, 3072] */
                                     __nv_bfloat16* d_out,              /* [M, 3072] (gated!) */
                                     uint32_t M,
                                     cudaStream_t stream);

/* Copy an FP8 full-attention paged KV page (data + scales across all 8 full layers, 16 tokens) */
void launch_copy_kv_page_fp8(__nv_fp8_e4m3* d_pool_k_fp8,
                             __nv_fp8_e4m3* d_pool_v_fp8,
                             float* d_pool_k_scale,
                             float* d_pool_v_scale,
                             int32_t dst_page,
                             int32_t src_page,
                             cudaStream_t stream);

/* ============================================================================
 * 16. Multi-Slot Batched Verify (B slots x K_ver=8 tokens = M = B*8) Kernels
 *     Token index m = b * 8 + k (0 <= b < B, 0 <= k < 8),
 *     slot = d_slot_ids[b], position = d_base_pos[b] + k.
 * ============================================================================ */

/* Zero-sync GPU input prep for B-slot x 8-token batched DSpark verify */
void launch_prep_verify_batch_inputs(const int32_t* d_anchor_toks, /* [B] */
                                     const int32_t* d_draft_out,   /* [B, 7] */
                                     const uint32_t* d_base_pos,   /* [B] */
                                     const uint32_t* d_batch_slots,/* [B] */
                                     int32_t* d_tok_in,            /* [B * 8] */
                                     uint32_t* d_pos_in,           /* [B * 8] */
                                     uint32_t* d_slot_in,          /* [B * 8] */
                                     uint32_t B,
                                     cudaStream_t stream);

/* Read-only static short-conv across B slots x 8 tokens (zero state mutation; saves pre-conv inputs) */
void launch_static_sconv_verify_batch(const __nv_bfloat16* d_x,    /* [B * 8, C] */
                                      const float* d_w,            /* [C, 4] FP32 */
                                      const float* d_state_pool,   /* [max_batch, state_stride] */
                                      uint32_t state_stride,
                                      uint32_t state_offset,
                                      const uint32_t* d_slot_ids,  /* [B] */
                                      __nv_bfloat16* d_out,        /* [B * 8, C] */
                                      __nv_bfloat16* d_save_in,    /* [B * 8, C] (optional) */
                                      uint32_t B, uint32_t C,
                                      cudaStream_t stream);

/* Read-only dynamic short-conv across B slots x 8 tokens (zero state mutation; saves pre-conv inputs) */
void launch_dynamic_sconv_verify_batch(const __nv_bfloat16* d_x,     /* [B * 8, 1024] */
                                       const float* d_dyn_w,         /* [B * 8, 8, 4] FP32 */
                                       const __nv_bfloat16* d_stat_w,/* [4, 1024] BF16 */
                                       const float* d_state_pool,    /* [max_batch, state_stride] */
                                       uint32_t state_stride,
                                       uint32_t state_offset,
                                       const uint32_t* d_slot_ids,   /* [B] */
                                       __nv_bfloat16* d_out,         /* [B * 8, 1024] */
                                       __nv_bfloat16* d_save_in,     /* [B * 8, 1024] (optional) */
                                       uint32_t B,
                                       cudaStream_t stream);

/* Unified read-only sconv verify across B slots x 8 tokens:
 *   dispatches to dynamic sconv when d_dyn_w != nullptr, otherwise static sconv. */
void launch_sconv_verify_batch(const __nv_bfloat16* d_x,           /* [B * 8, C] */
                               const float* d_static_w,            /* [C, 4] FP32 (static) or nullptr */
                               const float* d_dyn_w,               /* [B * 8, 8, 4] FP32 (dynamic) or nullptr */
                               const __nv_bfloat16* d_dyn_stat_w,  /* [4, 1024] BF16 (dynamic) or nullptr */
                               const float* d_state_pool,          /* [max_batch, state_stride] */
                               uint32_t state_stride,
                               uint32_t state_offset,
                               const uint32_t* d_slot_ids,         /* [B] */
                               __nv_bfloat16* d_out,               /* [B * 8, C] */
                               __nv_bfloat16* d_save_in,           /* [B * 8, C] (optional) */
                               uint32_t B, uint32_t C,
                               cudaStream_t stream);

/* Single-launch exact sconv prefix commit across all 48 logical layers and B slots.
 * Per-layer d_verify_in layout (stride vin_max_batch * 53248 BF16 per logical layer):
 *   K    at +0                       [vin_max_batch, 8, 1024]
 *   V    at +vin_max_batch * 8192    [vin_max_batch, 8, 1024]
 *   ATTN at +vin_max_batch * 16384   [vin_max_batch, 8, 2304]
 *   MLP  at +vin_max_batch * 34816   [vin_max_batch, 8, 2304]
 * (When vin_max_batch == 1, matches single-slot SCONV_VIN_* layout identically.) */
void launch_sconv_commit_prefix_batch(float* d_sconv_pool,             /* [max_batch, state_stride] */
                                      uint32_t state_stride,
                                      const __nv_bfloat16* d_verify_in,/* [48, vin_max_batch * 53248] */
                                      uint32_t vin_max_batch,
                                      const uint32_t* d_slot_ids,      /* [B] */
                                      const uint32_t* d_accept_lens,   /* [B], each in 1..8 */
                                      uint32_t B,
                                      cudaStream_t stream);

/* Causal-within-block-8 sliding-window verify attention across B slots (ZERO ring mutation) */
void launch_attn_sliding_verify_batch(const __nv_bfloat16* d_q,          /* [B * 8, 24, 128] */
                                      const __nv_bfloat16* d_ring_k,     /* [max_batch, 40, 1024, 8, 128] */
                                      const __nv_bfloat16* d_ring_v,
                                      const __nv_bfloat16* d_verify_k,   /* [B * 8, 8, 128] normalized BF16 */
                                      const __nv_bfloat16* d_verify_v,   /* [B * 8, 8, 128] normalized BF16 */
                                      uint32_t swa_idx,
                                      const uint32_t* d_slot_ids,        /* [B] */
                                      const uint32_t* d_base_pos,        /* [B] */
                                      const __nv_bfloat16* d_rel_logits, /* [B * 8, 24, 1024] */
                                      const float* d_sinks,              /* [B * 8, 24] */
                                      const __nv_bfloat16* d_gate,       /* [B * 8, 3072] */
                                      __nv_bfloat16* d_out,              /* [B * 8, 3072] (gated!) */
                                      uint32_t B,
                                      cudaStream_t stream);

void launch_attn_sliding_verify_batch_fp8(const __nv_bfloat16* d_q,          /* [B * 8, 24, 128] */
                                          const __nv_fp8_e4m3* d_ring_k_fp8, /* [max_batch, 40, 1024, 8, 128] */
                                          const __nv_fp8_e4m3* d_ring_v_fp8,
                                          const float* d_ring_k_scale,       /* [max_batch, 40, 1024, 8] */
                                          const float* d_ring_v_scale,
                                          const __nv_bfloat16* d_verify_k,   /* [B * 8, 8, 128] normalized BF16 */
                                          const __nv_bfloat16* d_verify_v,   /* [B * 8, 8, 128] normalized BF16 */
                                          uint32_t swa_idx,
                                          const uint32_t* d_slot_ids,        /* [B] */
                                          const uint32_t* d_base_pos,        /* [B] */
                                          const __nv_bfloat16* d_rel_logits, /* [B * 8, 24, 1024] */
                                          const float* d_sinks,              /* [B * 8, 24] */
                                          const __nv_bfloat16* d_gate,       /* [B * 8, 3072] */
                                          __nv_bfloat16* d_out,              /* [B * 8, 3072] (gated!) */
                                          uint32_t B,
                                          cudaStream_t stream);

/* Single-launch exact sliding-window KV ring commit across all 40 SWA layers and B slots.
 * d_verify_k / d_verify_v layout: [40_swa, verify_max_batch, 8, 8_hkv, 128_D] BF16. */
void launch_swa_verify_commit_batch(const __nv_bfloat16* d_verify_k,
                                    const __nv_bfloat16* d_verify_v,
                                    uint32_t verify_max_batch,
                                    __nv_bfloat16* d_ring_k,
                                    __nv_bfloat16* d_ring_v,
                                    const uint32_t* d_slot_ids,      /* [B] */
                                    const uint32_t* d_base_pos,      /* [B] */
                                    const uint32_t* d_accept_lens,   /* [B], each in 1..8 */
                                    uint32_t B,
                                    cudaStream_t stream);

void launch_swa_verify_commit_batch_fp8(const __nv_bfloat16* d_verify_k,
                                        const __nv_bfloat16* d_verify_v,
                                        uint32_t verify_max_batch,
                                        __nv_fp8_e4m3* d_ring_k_fp8,
                                        __nv_fp8_e4m3* d_ring_v_fp8,
                                        float* d_ring_k_scale,
                                        float* d_ring_v_scale,
                                        const uint32_t* d_slot_ids,      /* [B] */
                                        const uint32_t* d_base_pos,      /* [B] */
                                        const uint32_t* d_accept_lens,   /* [B], each in 1..8 */
                                        uint32_t B,
                                        cudaStream_t stream);

/* Causal full-attention verify across B slots x 8 tokens (24x SMEM KV reuse + Split-K for B<=12) */
void launch_attn_full_verify_batch(const __nv_bfloat16* d_q,             /* [B * 8, 24, 128] */
                                   const __nv_bfloat16* d_pool_k,        /* [num_pages, 8_full, 16, 8, 128] */
                                   const __nv_bfloat16* d_pool_v,
                                   uint32_t full_idx,
                                   const int32_t* d_page_tables,         /* [max_batch, max_pages_per_seq] */
                                   uint32_t max_pages_per_seq,
                                   const __nv_bfloat16* d_rel_logits,    /* [B * 8, 24, 1024] */
                                   const float* d_sinks,                 /* [B * 8, 24] */
                                   const __nv_bfloat16* d_gate,          /* [B * 8, 3072] */
                                   const uint32_t* d_slot_ids,           /* [B] */
                                   const uint32_t* d_base_pos,           /* [B] */
                                   __nv_bfloat16* d_out,                 /* [B * 8, 3072] (gated!) */
                                   uint32_t B,
                                   cudaStream_t stream);

void launch_attn_full_verify_batch_fp8(const __nv_bfloat16* d_q,             /* [B * 8, 24, 128] */
                                       const __nv_fp8_e4m3* d_pool_k_fp8,    /* [num_pages, 8_full, 16, 8, 128] */
                                       const __nv_fp8_e4m3* d_pool_v_fp8,
                                       const float* d_pool_k_scale,          /* [num_pages, 8_full, 16, 8] */
                                       const float* d_pool_v_scale,
                                       uint32_t full_idx,
                                       const int32_t* d_page_tables,         /* [max_batch, max_pages_per_seq] */
                                       uint32_t max_pages_per_seq,
                                       const __nv_bfloat16* d_rel_logits,    /* [B * 8, 24, 1024] */
                                       const float* d_sinks,                 /* [B * 8, 24] */
                                       const __nv_bfloat16* d_gate,          /* [B * 8, 3072] */
                                       const uint32_t* d_slot_ids,           /* [B] */
                                       const uint32_t* d_base_pos,           /* [B] */
                                       __nv_bfloat16* d_out,                 /* [B * 8, 3072] (gated!) */
                                       uint32_t B,
                                       cudaStream_t stream);

/* ============================================================================
 * 17. Group-32 (4 x __half scales per D=128) Dynamic FP8 E4M3 KV Cache Kernels
 *     Full paged KV: data  [num_pages, 8_full, 16_page, 8_hkv, 128] (__nv_fp8_e4m3)
 *                    scale [num_pages, 8_full, 16_page, 8_hkv, 4]   (__half)
 *     Sliding ring:  data  [max_batch, 40_swa, 1024_win, 8_hkv, 128] (__nv_fp8_e4m3)
 *                    scale [max_batch, 40_swa, 1024_win, 8_hkv, 4]   (__half)
 * ============================================================================ */

void launch_kv_norm_store_full_fp8_g32(const __nv_bfloat16* d_k_in,     /* [M, 8, 128] */
                                       const __nv_bfloat16* d_v_in,     /* [M, 8, 128] */
                                       __nv_fp8_e4m3* d_pool_k_fp8,     /* [num_pages, 8_full, 16, 8, 128] */
                                       __nv_fp8_e4m3* d_pool_v_fp8,
                                       __half* d_pool_k_scale,          /* [num_pages, 8_full, 16, 8, 4] */
                                       __half* d_pool_v_scale,
                                       uint32_t full_idx,
                                       const int32_t* d_page_tables,    /* [max_batch, max_pages_per_seq] */
                                       uint32_t max_pages_per_seq,
                                       const uint32_t* d_slot_ids,      /* [M] (or nullptr -> slot0) */
                                       const uint32_t* d_pos,           /* [M] */
                                       uint32_t M,
                                       cudaStream_t stream);

void launch_kv_norm_store_sliding_fp8_g32(const __nv_bfloat16* d_k_in,  /* [M, 8, 128] */
                                          const __nv_bfloat16* d_v_in,  /* [M, 8, 128] */
                                          __nv_fp8_e4m3* d_ring_k_fp8,  /* [max_batch, 40, 1024, 8, 128] */
                                          __nv_fp8_e4m3* d_ring_v_fp8,
                                          __half* d_ring_k_scale,       /* [max_batch, 40, 1024, 8, 4] */
                                          __half* d_ring_v_scale,
                                          uint32_t swa_idx,
                                          const uint32_t* d_slot_ids,   /* [M] (or nullptr -> slot0) */
                                          const uint32_t* d_pos,        /* [M] */
                                          uint32_t M,
                                          cudaStream_t stream);

void launch_kv_ring_commit_sliding_fp8_g32(const __nv_bfloat16* d_k_norm, /* [M, 8, 128] */
                                           const __nv_bfloat16* d_v_norm, /* [M, 8, 128] */
                                           __nv_fp8_e4m3* d_ring_k_fp8,   /* [max_batch, 40, 1024, 8, 128] */
                                           __nv_fp8_e4m3* d_ring_v_fp8,
                                           __half* d_ring_k_scale,        /* [max_batch, 40, 1024, 8, 4] */
                                           __half* d_ring_v_scale,
                                           uint32_t swa_idx,
                                           uint32_t sess,
                                           uint32_t start_pos,
                                           uint32_t M,
                                           cudaStream_t stream);

void launch_attn_full_fp8_g32(const __nv_bfloat16* d_q,             /* [M, 24, 128] */
                              const __nv_fp8_e4m3* d_pool_k_fp8,    /* [num_pages, 8_full, 16, 8, 128] */
                              const __nv_fp8_e4m3* d_pool_v_fp8,
                              const __half* d_pool_k_scale,         /* [num_pages, 8_full, 16, 8, 4] */
                              const __half* d_pool_v_scale,
                              uint32_t full_idx,
                              const int32_t* d_page_tables,         /* [max_batch, max_pages_per_seq] */
                              uint32_t max_pages_per_seq,
                              const __nv_bfloat16* d_rel_logits,    /* [M, 24, 1024] */
                              const float* d_sinks,                 /* [M, 24] */
                              const __nv_bfloat16* d_gate,          /* [M, 3072] */
                              const uint32_t* d_slot_ids,           /* [M] (or nullptr -> slot0) */
                              const uint32_t* d_pos,                /* [M] */
                              __nv_bfloat16* d_out,                 /* [M, 3072] (gated!) */
                              uint32_t M,
                              bool is_prefill,
                              cudaStream_t stream);

void launch_attn_sliding_fp8_g32(const __nv_bfloat16* d_q,          /* [M, 24, 128] */
                                 const __nv_fp8_e4m3* d_ring_k_fp8, /* [max_batch, 40, 1024, 8, 128] */
                                 const __nv_fp8_e4m3* d_ring_v_fp8,
                                 const __half* d_ring_k_scale,      /* [max_batch, 40, 1024, 8, 4] */
                                 const __half* d_ring_v_scale,
                                 uint32_t swa_idx,
                                 const __nv_bfloat16* d_rel_logits, /* [M, 24, 1024] */
                                 const float* d_sinks,              /* [M, 24] */
                                 const __nv_bfloat16* d_gate,       /* [M, 3072] */
                                 const uint32_t* d_slot_ids,        /* [M] (or nullptr -> slot0) */
                                 const uint32_t* d_pos,             /* [M] */
                                 __nv_bfloat16* d_out,              /* [M, 3072] (gated!) */
                                 uint32_t M,
                                 cudaStream_t stream);

void launch_attn_sliding_prefill_fp8_g32(const __nv_bfloat16* d_q,          /* [M, 24, 128] */
                                         const __nv_fp8_e4m3* d_ring_k_fp8, /* [max_batch, 40, 1024, 8, 128] */
                                         const __nv_fp8_e4m3* d_ring_v_fp8,
                                         const __half* d_ring_k_scale,      /* [max_batch, 40, 1024, 8, 4] */
                                         const __half* d_ring_v_scale,
                                         const __nv_bfloat16* d_chunk_k,    /* [M, 8, 128] normalized BF16 */
                                         const __nv_bfloat16* d_chunk_v,    /* [M, 8, 128] normalized BF16 */
                                         uint32_t swa_idx,
                                         uint32_t sess,
                                         uint32_t start_pos,
                                         const __nv_bfloat16* d_rel_logits, /* [M, 24, 1024] */
                                         const float* d_sinks,              /* [M, 24] */
                                         const __nv_bfloat16* d_gate,       /* [M, 3072] */
                                         __nv_bfloat16* d_out,              /* [M, 3072] (gated!) */
                                         uint32_t M,
                                         cudaStream_t stream);

void launch_attn_full_verify_batch_fp8_g32(const __nv_bfloat16* d_q,             /* [B * 8, 24, 128] */
                                           const __nv_fp8_e4m3* d_pool_k_fp8,    /* [num_pages, 8_full, 16, 8, 128] */
                                           const __nv_fp8_e4m3* d_pool_v_fp8,
                                           const __half* d_pool_k_scale,         /* [num_pages, 8_full, 16, 8, 4] */
                                           const __half* d_pool_v_scale,
                                           uint32_t full_idx,
                                           const int32_t* d_page_tables,         /* [max_batch, max_pages_per_seq] */
                                           uint32_t max_pages_per_seq,
                                           const __nv_bfloat16* d_rel_logits,    /* [B * 8, 24, 1024] */
                                           const float* d_sinks,                 /* [B * 8, 24] */
                                           const __nv_bfloat16* d_gate,          /* [B * 8, 3072] */
                                           const uint32_t* d_slot_ids,           /* [B] */
                                           const uint32_t* d_base_pos,           /* [B] */
                                           __nv_bfloat16* d_out,                 /* [B * 8, 3072] (gated!) */
                                           uint32_t B,
                                           cudaStream_t stream);

void launch_attn_sliding_verify_batch_fp8_g32(const __nv_bfloat16* d_q,          /* [B * 8, 24, 128] */
                                              const __nv_fp8_e4m3* d_ring_k_fp8, /* [max_batch, 40, 1024, 8, 128] */
                                              const __nv_fp8_e4m3* d_ring_v_fp8,
                                              const __half* d_ring_k_scale,      /* [max_batch, 40, 1024, 8, 4] */
                                              const __half* d_ring_v_scale,
                                              const __nv_bfloat16* d_verify_k,   /* [B * 8, 8, 128] normalized BF16 */
                                              const __nv_bfloat16* d_verify_v,   /* [B * 8, 8, 128] normalized BF16 */
                                              uint32_t swa_idx,
                                              const uint32_t* d_slot_ids,        /* [B] */
                                              const uint32_t* d_base_pos,        /* [B] */
                                              const __nv_bfloat16* d_rel_logits, /* [B * 8, 24, 1024] */
                                              const float* d_sinks,              /* [B * 8, 24] */
                                              const __nv_bfloat16* d_gate,       /* [B * 8, 3072] */
                                              __nv_bfloat16* d_out,              /* [B * 8, 3072] (gated!) */
                                              uint32_t B,
                                              cudaStream_t stream);

void launch_swa_verify_commit_batch_fp8_g32(const __nv_bfloat16* d_verify_k,
                                            const __nv_bfloat16* d_verify_v,
                                            uint32_t verify_max_batch,
                                            __nv_fp8_e4m3* d_ring_k_fp8,
                                            __nv_fp8_e4m3* d_ring_v_fp8,
                                            __half* d_ring_k_scale,
                                            __half* d_ring_v_scale,
                                            const uint32_t* d_slot_ids,          /* [B] */
                                            const uint32_t* d_base_pos,          /* [B] */
                                            const uint32_t* d_accept_lens,       /* [B], each in 1..8 */
                                            uint32_t B,
                                            cudaStream_t stream);

void launch_copy_kv_page_fp8_g32(__nv_fp8_e4m3* d_pool_k_fp8,
                                 __nv_fp8_e4m3* d_pool_v_fp8,
                                 __half* d_pool_k_scale,
                                 __half* d_pool_v_scale,
                                 int32_t dst_page,
                                 int32_t src_page,
                                 cudaStream_t stream);

/* ============================================================================
 * 18. Fused Ragged Multi-Session Prefill Kernels (M = sum_s seg_len[s], N_seg >= 1)
 *     Per-segment arrays [N_seg]: d_seg_slot, d_seg_start_m, d_seg_len, d_seg_start_pos
 *     Per-token arrays   [M]:     d_slot_ids, d_pos, d_tok_seg, d_tok_local_idx
 * ============================================================================ */

void launch_static_sconv_ragged(const __nv_bfloat16* d_x,       /* [M, C] */
                                const float* d_w,               /* [C, 4] FP32 */
                                float* d_state_pool,            /* [max_batch, state_stride] */
                                uint32_t state_stride,
                                uint32_t state_offset,
                                const uint32_t* d_seg_slot,     /* [N_seg] */
                                const uint32_t* d_seg_start_m,  /* [N_seg] */
                                const uint32_t* d_seg_len,      /* [N_seg] */
                                __nv_bfloat16* d_out,           /* [M, C] */
                                uint32_t N_seg, uint32_t C,
                                cudaStream_t stream);

void launch_dynamic_sconv_ragged(const __nv_bfloat16* d_x,      /* [M, 1024] */
                                 const float* d_dyn_w,          /* [M, 8, 4] FP32 */
                                 const __nv_bfloat16* d_stat_w, /* [4, 1024] BF16 */
                                 float* d_state_pool,           /* [max_batch, state_stride] */
                                 uint32_t state_stride,
                                 uint32_t state_offset,
                                 const uint32_t* d_seg_slot,    /* [N_seg] */
                                 const uint32_t* d_seg_start_m, /* [N_seg] */
                                 const uint32_t* d_seg_len,     /* [N_seg] */
                                 __nv_bfloat16* d_out,          /* [M, 1024] */
                                 uint32_t N_seg,
                                 cudaStream_t stream);

/* Unified ragged sconv wrapper: dispatches to dynamic when d_dyn_w != nullptr, else static. */
void launch_sconv_ragged(const __nv_bfloat16* d_x,              /* [M, C] */
                         const float* d_static_w,               /* [C, 4] FP32 (static) or nullptr */
                         const float* d_dyn_w,                  /* [M, 8, 4] FP32 (dynamic) or nullptr */
                         const __nv_bfloat16* d_dyn_stat_w,     /* [4, 1024] BF16 (dynamic) or nullptr */
                         float* d_state_pool,                   /* [max_batch, state_stride] */
                         uint32_t state_stride,
                         uint32_t state_offset,
                         const uint32_t* d_seg_slot,            /* [N_seg] */
                         const uint32_t* d_seg_start_m,         /* [N_seg] */
                         const uint32_t* d_seg_len,             /* [N_seg] */
                         __nv_bfloat16* d_out,                  /* [M, C] */
                         uint32_t N_seg, uint32_t C,
                         cudaStream_t stream);

/* Race-free ragged sliding ring commit across all M tokens (skips overwritten tokens if seg_len > 1024). */
void launch_kv_ring_commit_sliding_ragged(const __nv_bfloat16* d_k_norm,   /* [M, 8, 128] */
                                          const __nv_bfloat16* d_v_norm,   /* [M, 8, 128] */
                                          __nv_bfloat16* d_ring_k,         /* [max_batch, 40, 1024, 8, 128] */
                                          __nv_bfloat16* d_ring_v,
                                          uint32_t swa_idx,
                                          const uint32_t* d_slot_ids,      /* [M] */
                                          const uint32_t* d_pos,           /* [M] */
                                          const uint32_t* d_tok_seg,       /* [M] (optional) */
                                          const uint32_t* d_tok_local_idx, /* [M] (optional) */
                                          const uint32_t* d_seg_len,       /* [N_seg] (optional) */
                                          uint32_t M,
                                          cudaStream_t stream);

void launch_kv_ring_commit_sliding_ragged_fp8(const __nv_bfloat16* d_k_norm,   /* [M, 8, 128] */
                                              const __nv_bfloat16* d_v_norm,   /* [M, 8, 128] */
                                              __nv_fp8_e4m3* d_ring_k_fp8,     /* [max_batch, 40, 1024, 8, 128] */
                                              __nv_fp8_e4m3* d_ring_v_fp8,
                                              float* d_ring_k_scale,           /* [max_batch, 40, 1024, 8] */
                                              float* d_ring_v_scale,
                                              uint32_t swa_idx,
                                              const uint32_t* d_slot_ids,      /* [M] */
                                              const uint32_t* d_pos,           /* [M] */
                                              const uint32_t* d_tok_seg,       /* [M] (optional) */
                                              const uint32_t* d_tok_local_idx, /* [M] (optional) */
                                              const uint32_t* d_seg_len,       /* [N_seg] (optional) */
                                              uint32_t M,
                                              cudaStream_t stream);

void launch_kv_ring_commit_sliding_ragged_fp8_g32(const __nv_bfloat16* d_k_norm,   /* [M, 8, 128] */
                                                  const __nv_bfloat16* d_v_norm,   /* [M, 8, 128] */
                                                  __nv_fp8_e4m3* d_ring_k_fp8,     /* [max_batch, 40, 1024, 8, 128] */
                                                  __nv_fp8_e4m3* d_ring_v_fp8,
                                                  __half* d_ring_k_scale,          /* [max_batch, 40, 1024, 8, 4] */
                                                  __half* d_ring_v_scale,
                                                  uint32_t swa_idx,
                                                  const uint32_t* d_slot_ids,      /* [M] */
                                                  const uint32_t* d_pos,           /* [M] */
                                                  const uint32_t* d_tok_seg,       /* [M] (optional) */
                                                  const uint32_t* d_tok_local_idx, /* [M] (optional) */
                                                  const uint32_t* d_seg_len,       /* [N_seg] (optional) */
                                                  uint32_t M,
                                                  cudaStream_t stream);

/* Exact-FP32 SMEM-tiled ragged sliding-window prefill attention (BF16, FP8 g128, FP8 g32). */
void launch_attn_sliding_ragged(const __nv_bfloat16* d_q,          /* [M, 24, 128] */
                                const __nv_bfloat16* d_ring_k,     /* [max_batch, 40, 1024, 8, 128] */
                                const __nv_bfloat16* d_ring_v,
                                const __nv_bfloat16* d_chunk_k,    /* [M, 8, 128] normalized BF16 */
                                const __nv_bfloat16* d_chunk_v,    /* [M, 8, 128] normalized BF16 */
                                uint32_t swa_idx,
                                const uint32_t* d_seg_slot,        /* [N_seg] */
                                const uint32_t* d_seg_start_m,     /* [N_seg] */
                                const uint32_t* d_seg_len,         /* [N_seg] */
                                const uint32_t* d_seg_start_pos,   /* [N_seg] */
                                const __nv_bfloat16* d_rel_logits, /* [M, 24, 1024] */
                                const float* d_sinks,              /* [M, 24] */
                                const __nv_bfloat16* d_gate,       /* [M, 3072] */
                                __nv_bfloat16* d_out,              /* [M, 3072] (gated!) */
                                uint32_t N_seg,
                                uint32_t max_seg_len,
                                cudaStream_t stream);

void launch_attn_sliding_ragged_fp8(const __nv_bfloat16* d_q,          /* [M, 24, 128] */
                                    const __nv_fp8_e4m3* d_ring_k_fp8, /* [max_batch, 40, 1024, 8, 128] */
                                    const __nv_fp8_e4m3* d_ring_v_fp8,
                                    const float* d_ring_k_scale,       /* [max_batch, 40, 1024, 8] */
                                    const float* d_ring_v_scale,
                                    const __nv_bfloat16* d_chunk_k,    /* [M, 8, 128] normalized BF16 */
                                    const __nv_bfloat16* d_chunk_v,    /* [M, 8, 128] normalized BF16 */
                                    uint32_t swa_idx,
                                    const uint32_t* d_seg_slot,        /* [N_seg] */
                                    const uint32_t* d_seg_start_m,     /* [N_seg] */
                                    const uint32_t* d_seg_len,         /* [N_seg] */
                                    const uint32_t* d_seg_start_pos,   /* [N_seg] */
                                    const __nv_bfloat16* d_rel_logits, /* [M, 24, 1024] */
                                    const float* d_sinks,              /* [M, 24] */
                                    const __nv_bfloat16* d_gate,       /* [M, 3072] */
                                    __nv_bfloat16* d_out,              /* [M, 3072] (gated!) */
                                    uint32_t N_seg,
                                    uint32_t max_seg_len,
                                    cudaStream_t stream);

void launch_attn_sliding_ragged_fp8_g32(const __nv_bfloat16* d_q,          /* [M, 24, 128] */
                                        const __nv_fp8_e4m3* d_ring_k_fp8, /* [max_batch, 40, 1024, 8, 128] */
                                        const __nv_fp8_e4m3* d_ring_v_fp8,
                                        const __half* d_ring_k_scale,      /* [max_batch, 40, 1024, 8, 4] */
                                        const __half* d_ring_v_scale,
                                        const __nv_bfloat16* d_chunk_k,    /* [M, 8, 128] normalized BF16 */
                                        const __nv_bfloat16* d_chunk_v,    /* [M, 8, 128] normalized BF16 */
                                        uint32_t swa_idx,
                                        const uint32_t* d_seg_slot,        /* [N_seg] */
                                        const uint32_t* d_seg_start_m,     /* [N_seg] */
                                        const uint32_t* d_seg_len,         /* [N_seg] */
                                        const uint32_t* d_seg_start_pos,   /* [N_seg] */
                                        const __nv_bfloat16* d_rel_logits, /* [M, 24, 1024] */
                                        const float* d_sinks,              /* [M, 24] */
                                        const __nv_bfloat16* d_gate,       /* [M, 3072] */
                                        __nv_bfloat16* d_out,              /* [M, 3072] (gated!) */
                                        uint32_t N_seg,
                                        uint32_t max_seg_len,
                                        cudaStream_t stream);

/* Exact-FP32 SMEM-tiled ragged full paged prefill attention (BF16, FP8 g128, FP8 g32). */
void launch_attn_full_ragged(const __nv_bfloat16* d_q,             /* [M, 24, 128] */
                             const __nv_bfloat16* d_pool_k,        /* [num_pages, 8_full, 16, 8, 128] */
                             const __nv_bfloat16* d_pool_v,
                             uint32_t full_idx,
                             const int32_t* d_page_tables,         /* [max_batch, max_pages_per_seq] */
                             uint32_t max_pages_per_seq,
                             const uint32_t* d_seg_slot,           /* [N_seg] */
                             const uint32_t* d_seg_start_m,        /* [N_seg] */
                             const uint32_t* d_seg_len,            /* [N_seg] */
                             const uint32_t* d_seg_start_pos,      /* [N_seg] */
                             const __nv_bfloat16* d_rel_logits,    /* [M, 24, 1024] */
                             const float* d_sinks,                 /* [M, 24] */
                             const __nv_bfloat16* d_gate,          /* [M, 3072] */
                             __nv_bfloat16* d_out,                 /* [M, 3072] (gated!) */
                             uint32_t N_seg,
                             uint32_t max_seg_len,
                             cudaStream_t stream);

void launch_attn_full_ragged_fp8(const __nv_bfloat16* d_q,             /* [M, 24, 128] */
                                 const __nv_fp8_e4m3* d_pool_k_fp8,    /* [num_pages, 8_full, 16, 8, 128] */
                                 const __nv_fp8_e4m3* d_pool_v_fp8,
                                 const float* d_pool_k_scale,          /* [num_pages, 8_full, 16, 8] */
                                 const float* d_pool_v_scale,
                                 uint32_t full_idx,
                                 const int32_t* d_page_tables,         /* [max_batch, max_pages_per_seq] */
                                 uint32_t max_pages_per_seq,
                                 const uint32_t* d_seg_slot,           /* [N_seg] */
                                 const uint32_t* d_seg_start_m,        /* [N_seg] */
                                 const uint32_t* d_seg_len,            /* [N_seg] */
                                 const uint32_t* d_seg_start_pos,      /* [N_seg] */
                                 const __nv_bfloat16* d_rel_logits,    /* [M, 24, 1024] */
                                 const float* d_sinks,                 /* [M, 24] */
                                 const __nv_bfloat16* d_gate,          /* [M, 3072] */
                                 __nv_bfloat16* d_out,                 /* [M, 3072] (gated!) */
                                 uint32_t N_seg,
                                 uint32_t max_seg_len,
                                 cudaStream_t stream);

void launch_attn_full_ragged_fp8_g32(const __nv_bfloat16* d_q,             /* [M, 24, 128] */
                                     const __nv_fp8_e4m3* d_pool_k_fp8,    /* [num_pages, 8_full, 16, 8, 128] */
                                     const __nv_fp8_e4m3* d_pool_v_fp8,
                                     const __half* d_pool_k_scale,         /* [num_pages, 8_full, 16, 8, 4] */
                                     const __half* d_pool_v_scale,
                                     uint32_t full_idx,
                                     const int32_t* d_page_tables,         /* [max_batch, max_pages_per_seq] */
                                     uint32_t max_pages_per_seq,
                                     const uint32_t* d_seg_slot,           /* [N_seg] */
                                     const uint32_t* d_seg_start_m,        /* [N_seg] */
                                     const uint32_t* d_seg_len,            /* [N_seg] */
                                     const uint32_t* d_seg_start_pos,      /* [N_seg] */
                                     const __nv_bfloat16* d_rel_logits,    /* [M, 24, 1024] */
                                     const float* d_sinks,                 /* [M, 24] */
                                     const __nv_bfloat16* d_gate,          /* [M, 3072] */
                                     __nv_bfloat16* d_out,                 /* [M, 3072] (gated!) */
                                     uint32_t N_seg,
                                     uint32_t max_seg_len,
                                     cudaStream_t stream);

/* ============================================================================
 * 19. Single-Slot Variable-K (K_ver in 1..16) Speculative Verify & Commit Suite
 *     For SuffixIndex + Chained 2-Step DSpark M<=16 speculative verification on slot 0.
 * ============================================================================ */

/* Zero-sync GPU input prep for K_ver <= 16 contiguous verify tokens on slot 0 */
void launch_prep_verify_slot0_k(const int32_t* d_draft_tokens_k, /* [K_ver] */
                                const uint32_t* d_base_pos,      /* [1] */
                                int32_t* d_tok_in,               /* [K_ver] */
                                uint32_t* d_pos_in,              /* [K_ver] */
                                uint32_t* d_slot_in,             /* [K_ver] */
                                uint32_t K_ver,
                                cudaStream_t stream);

/* Unified read-only sconv across K_ver <= 16 contiguous tokens on slot 0 (zero state mutation).
 * Dispatches to dynamic sconv when d_dyn_w != nullptr, otherwise static sconv. */
void launch_sconv_verify_slot0_k(const __nv_bfloat16* d_x,           /* [K_ver, C] */
                                 const float* d_static_w,            /* [C, 4] FP32 (static) or nullptr */
                                 const float* d_dyn_w,               /* [K_ver, 8, 4] FP32 (dynamic) or nullptr */
                                 const __nv_bfloat16* d_dyn_stat_w,  /* [4, 1024] BF16 (dynamic) or nullptr */
                                 const float* d_state_slot0,         /* [48 * 19968] slot 0 sconv pool */
                                 uint32_t state_offset,
                                 __nv_bfloat16* d_out,               /* [K_ver, C] */
                                 __nv_bfloat16* d_save_in,           /* [K_ver, C] (optional) */
                                 uint32_t K_ver,
                                 uint32_t C,
                                 cudaStream_t stream);

/* Single-launch exact sconv prefix commit across all 48 logical layers for accept_len in 1..vin_k_cap.
 * Per-layer d_verify_in layout (stride vin_k_cap * 6656 BF16 per logical layer):
 *   K    at +0                    [vin_k_cap, 1024]
 *   V    at +vin_k_cap * 1024     [vin_k_cap, 1024]
 *   ATTN at +vin_k_cap * 2048     [vin_k_cap, 2304]
 *   MLP  at +vin_k_cap * 4352     [vin_k_cap, 2304] */
void launch_sconv_commit_prefix_slot0_k(float* d_sconv_slot0,             /* [48 * 19968] FP32 */
                                        const __nv_bfloat16* d_verify_in, /* [48, vin_k_cap * 6656] BF16 */
                                        uint32_t vin_k_cap,               /* e.g. 16 */
                                        const uint32_t* d_accept_len,     /* [1], value in 1..vin_k_cap */
                                        cudaStream_t stream);

/* Read-only causal sliding-window verify attention for K_ver <= 16 tokens on slot 0 (BF16 & FP8-g32) */
void launch_attn_sliding_verify_slot0_k(const __nv_bfloat16* d_q,          /* [K_ver, 24, 128] */
                                        const __nv_bfloat16* d_ring_k,     /* [max_batch, 40, 1024, 8, 128] */
                                        const __nv_bfloat16* d_ring_v,
                                        const __nv_bfloat16* d_verify_k,   /* [K_ver, 8, 128] normalized BF16 */
                                        const __nv_bfloat16* d_verify_v,   /* [K_ver, 8, 128] normalized BF16 */
                                        uint32_t swa_idx,
                                        const uint32_t* d_base_pos,        /* [1] */
                                        const __nv_bfloat16* d_rel_logits, /* [K_ver, 24, 1024] */
                                        const float* d_sinks,              /* [K_ver, 24] */
                                        const __nv_bfloat16* d_gate,       /* [K_ver, 3072] */
                                        __nv_bfloat16* d_out,              /* [K_ver, 3072] (gated!) */
                                        uint32_t K_ver,
                                        cudaStream_t stream);

void launch_attn_sliding_verify_slot0_k_fp8_g32(const __nv_bfloat16* d_q,          /* [K_ver, 24, 128] */
                                                const __nv_fp8_e4m3* d_ring_k_fp8, /* [max_batch, 40, 1024, 8, 128] */
                                                const __nv_fp8_e4m3* d_ring_v_fp8,
                                                const __half* d_ring_k_scale,      /* [max_batch, 40, 1024, 8, 4] */
                                                const __half* d_ring_v_scale,
                                                const __nv_bfloat16* d_verify_k,   /* [K_ver, 8, 128] normalized BF16 */
                                                const __nv_bfloat16* d_verify_v,   /* [K_ver, 8, 128] normalized BF16 */
                                                uint32_t swa_idx,
                                                const uint32_t* d_base_pos,        /* [1] */
                                                const __nv_bfloat16* d_rel_logits, /* [K_ver, 24, 1024] */
                                                const float* d_sinks,              /* [K_ver, 24] */
                                                const __nv_bfloat16* d_gate,       /* [K_ver, 3072] */
                                                __nv_bfloat16* d_out,              /* [K_ver, 3072] (gated!) */
                                                uint32_t K_ver,
                                                cudaStream_t stream);

/* Single-launch exact sliding-window KV ring commit across all 40 SWA layers for accept_len in 1..verify_k_cap.
 * d_verify_k / d_verify_v layout: [40_swa, verify_k_cap, 8_hkv, 128_D] BF16. */
void launch_swa_verify_commit_slot0_k(const __nv_bfloat16* d_verify_k,
                                      const __nv_bfloat16* d_verify_v,
                                      uint32_t verify_k_cap,
                                      __nv_bfloat16* d_ring_k,
                                      __nv_bfloat16* d_ring_v,
                                      const uint32_t* d_base_pos,    /* [1] */
                                      const uint32_t* d_accept_len,  /* [1], value in 1..verify_k_cap */
                                      cudaStream_t stream);

void launch_swa_verify_commit_slot0_k_fp8_g32(const __nv_bfloat16* d_verify_k,
                                              const __nv_bfloat16* d_verify_v,
                                              uint32_t verify_k_cap,
                                              __nv_fp8_e4m3* d_ring_k_fp8,
                                              __nv_fp8_e4m3* d_ring_v_fp8,
                                              __half* d_ring_k_scale,
                                              __half* d_ring_v_scale,
                                              const uint32_t* d_base_pos,    /* [1] */
                                              const uint32_t* d_accept_len,  /* [1], value in 1..verify_k_cap */
                                              cudaStream_t stream);

/* KV-shared GQA=3 SMEM TC Split-K full-attention verify for K_ver <= 16 tokens on slot 0 (BF16 & FP8-g32) */
void launch_attn_full_verify_slot0_k(const __nv_bfloat16* d_q,             /* [K_ver, 24, 128] */
                                     const __nv_bfloat16* d_pool_k,        /* [num_pages, 8_full, 16, 8, 128] */
                                     const __nv_bfloat16* d_pool_v,
                                     uint32_t full_idx,
                                     const int32_t* d_page_tables,         /* [max_batch, max_pages_per_seq] */
                                     uint32_t max_pages_per_seq,
                                     const __nv_bfloat16* d_rel_logits,    /* [K_ver, 24, 1024] */
                                     const float* d_sinks,                 /* [K_ver, 24] */
                                     const __nv_bfloat16* d_gate,          /* [K_ver, 3072] */
                                     const uint32_t* d_base_pos,           /* [1] */
                                     __nv_bfloat16* d_out,                 /* [K_ver, 3072] (gated!) */
                                     uint32_t K_ver,
                                     cudaStream_t stream);

void launch_attn_full_verify_slot0_k_fp8_g32(const __nv_bfloat16* d_q,             /* [K_ver, 24, 128] */
                                             const __nv_fp8_e4m3* d_pool_k_fp8,    /* [num_pages, 8_full, 16, 8, 128] */
                                             const __nv_fp8_e4m3* d_pool_v_fp8,
                                             const __half* d_pool_k_scale,         /* [num_pages, 8_full, 16, 8, 4] */
                                             const __half* d_pool_v_scale,
                                             uint32_t full_idx,
                                             const int32_t* d_page_tables,         /* [max_batch, max_pages_per_seq] */
                                             uint32_t max_pages_per_seq,
                                             const __nv_bfloat16* d_rel_logits,    /* [K_ver, 24, 1024] */
                                             const float* d_sinks,                 /* [K_ver, 24] */
                                             const __nv_bfloat16* d_gate,          /* [K_ver, 3072] */
                                             const uint32_t* d_base_pos,           /* [1] */
                                             __nv_bfloat16* d_out,                 /* [K_ver, 3072] (gated!) */
                                             uint32_t K_ver,
                                             cudaStream_t stream);

/* ============================================================================
 * 20. Parameterized Multi-Slot Batched Verify (B <= 32, K_ver in {4, 8},
 *     M = B * K_ver <= 128) & On-Device Greedy Speculative Acceptance
 *     Enables single-wave B=32 x K_ver=4 (M=128) verification & zero-host-sync
 *     verify -> accept -> sconv/SWA/DSpark commit chaining.
 * ============================================================================ */

/* Zero-sync GPU input prep packing k=0..K_ver-1 from stride-8 d_draft_out_stride8[b * 8 + k]
 * into compact M = B * K_ver rows (safe for in-place d_tok_in == d_draft_out_stride8 when M <= 256).
 * For k == 0, reads d_anchor_toks[b] when d_anchor_toks != nullptr, else d_draft_out_stride8[b * 8 + 0]. */
void launch_prep_verify_batch_inputs_k(const int32_t* d_anchor_toks,       /* [B] (optional; nullptr -> read stride8[b*8+0]) */
                                       const int32_t* d_draft_out_stride8, /* [B * 8] */
                                       const uint32_t* d_base_pos,         /* [B] */
                                       const uint32_t* d_batch_slots,      /* [B] (or nullptr -> slot0) */
                                       int32_t* d_tok_in,                  /* [B * K_ver] */
                                       uint32_t* d_pos_in,                 /* [B * K_ver] */
                                       uint32_t* d_slot_in,                /* [B * K_ver] */
                                       uint32_t B,
                                       uint32_t K_ver,
                                       cudaStream_t stream);

/* Unified read-only static/dynamic ShortConvolution across B <= 32 slots x K_ver in {4, 8} tokens
 * (zero state mutation; dispatches to dynamic sconv when d_dyn_w != nullptr, else static sconv).
 * Saves pre-conv inputs linearly to d_save_in[b * K_ver + k, c] when d_save_in != nullptr. */
void launch_sconv_verify_batch_k(const __nv_bfloat16* d_x,           /* [B * K_ver, C] */
                                 const float* d_static_w,            /* [C, 4] FP32 (static) or nullptr */
                                 const float* d_dyn_w,               /* [B * K_ver, 8, 4] FP32 (dynamic) or nullptr */
                                 const __nv_bfloat16* d_dyn_stat_w,  /* [4, 1024] BF16 (dynamic) or nullptr */
                                 const float* d_state_pool,          /* [max_batch, state_stride] */
                                 uint32_t state_stride,
                                 uint32_t state_offset,
                                 const uint32_t* d_slot_ids,         /* [B] (or nullptr -> slot0) */
                                 __nv_bfloat16* d_out,               /* [B * K_ver, C] */
                                 __nv_bfloat16* d_save_in,           /* [B * K_ver, C] (optional) */
                                 uint32_t B,
                                 uint32_t K_ver,
                                 uint32_t C,
                                 cudaStream_t stream);

/* Single-launch exact sconv prefix commit across all 48 logical layers and B <= 32 slots
 * for accept_lens[b] in 1..K_ver.
 * Per-layer d_verify_in layout (stride vin_max_rows * 6656 BF16 per logical layer, vin_max_rows >= B * K_ver;
 * matches existing d_sconv_verify_in with vin_max_rows = verify_wave_cap * 8, e.g. 128):
 *   K    at +0                     [vin_max_rows, 1024] (slot b at +b * K_ver * 1024)
 *   V    at +vin_max_rows * 1024   [vin_max_rows, 1024] (slot b at +b * K_ver * 1024)
 *   ATTN at +vin_max_rows * 2048   [vin_max_rows, 2304] (slot b at +b * K_ver * 2304)
 *   MLP  at +vin_max_rows * 4352   [vin_max_rows, 2304] (slot b at +b * K_ver * 2304) */
void launch_sconv_commit_prefix_batch_k(float* d_sconv_pool,             /* [max_batch, state_stride] */
                                        uint32_t state_stride,
                                        const __nv_bfloat16* d_verify_in,/* [48, vin_max_rows * 6656] BF16 */
                                        uint32_t vin_max_rows,           /* >= B * K_ver (e.g. verify_wave_cap * 8 = 128) */
                                        const uint32_t* d_slot_ids,      /* [B] (or nullptr -> slot0) */
                                        const uint32_t* d_accept_lens,   /* [B], each in 1..K_ver */
                                        uint32_t B,
                                        uint32_t K_ver,
                                        cudaStream_t stream);

/* Causal-within-block-K sliding-window verify attention across B <= 32 slots x K_ver in {4, 8} tokens
 * (SM121 BF16 Tensor-Core GQA=3 SMEM; ZERO ring mutation during verify; BF16 & FP8-g32 rings). */
void launch_attn_sliding_verify_batch_k(const __nv_bfloat16* d_q,          /* [B * K_ver, 24, 128] */
                                        const __nv_bfloat16* d_ring_k,     /* [max_batch, 40, 1024, 8, 128] */
                                        const __nv_bfloat16* d_ring_v,
                                        const __nv_bfloat16* d_verify_k,   /* [B * K_ver, 8, 128] normalized BF16 */
                                        const __nv_bfloat16* d_verify_v,   /* [B * K_ver, 8, 128] normalized BF16 */
                                        uint32_t swa_idx,
                                        const uint32_t* d_slot_ids,        /* [B] (or nullptr -> slot0) */
                                        const uint32_t* d_base_pos,        /* [B] */
                                        const __nv_bfloat16* d_rel_logits, /* [B * K_ver, 24, 1024] */
                                        const float* d_sinks,              /* [B * K_ver, 24] */
                                        const __nv_bfloat16* d_gate,       /* [B * K_ver, 3072] */
                                        __nv_bfloat16* d_out,              /* [B * K_ver, 3072] (gated!) */
                                        uint32_t B,
                                        uint32_t K_ver,
                                        cudaStream_t stream);

void launch_attn_sliding_verify_batch_k_fp8_g32(const __nv_bfloat16* d_q,          /* [B * K_ver, 24, 128] */
                                                const __nv_fp8_e4m3* d_ring_k_fp8, /* [max_batch, 40, 1024, 8, 128] */
                                                const __nv_fp8_e4m3* d_ring_v_fp8,
                                                const __half* d_ring_k_scale,      /* [max_batch, 40, 1024, 8, 4] */
                                                const __half* d_ring_v_scale,
                                                const __nv_bfloat16* d_verify_k,   /* [B * K_ver, 8, 128] normalized BF16 */
                                                const __nv_bfloat16* d_verify_v,   /* [B * K_ver, 8, 128] normalized BF16 */
                                                uint32_t swa_idx,
                                                const uint32_t* d_slot_ids,        /* [B] (or nullptr -> slot0) */
                                                const uint32_t* d_base_pos,        /* [B] */
                                                const __nv_bfloat16* d_rel_logits, /* [B * K_ver, 24, 1024] */
                                                const float* d_sinks,              /* [B * K_ver, 24] */
                                                const __nv_bfloat16* d_gate,       /* [B * K_ver, 3072] */
                                                __nv_bfloat16* d_out,              /* [B * K_ver, 3072] (gated!) */
                                                uint32_t B,
                                                uint32_t K_ver,
                                                cudaStream_t stream);

/* Single-launch exact sliding-window KV ring commit across all 40 SWA layers and B <= 32 slots
 * for accept_lens[b] in 1..K_ver (BF16 & FP8-g32 rings).
 * d_verify_k / d_verify_v layout: [40_swa, verify_max_rows, 8_hkv, 128_D] BF16
 * (verify_max_rows >= B * K_ver; matches existing d_swa_verify_k/v with verify_max_rows = verify_wave_cap * 8). */
void launch_swa_verify_commit_batch_k(const __nv_bfloat16* d_verify_k,
                                      const __nv_bfloat16* d_verify_v,
                                      uint32_t verify_max_rows,
                                      __nv_bfloat16* d_ring_k,
                                      __nv_bfloat16* d_ring_v,
                                      const uint32_t* d_slot_ids,      /* [B] (or nullptr -> slot0) */
                                      const uint32_t* d_base_pos,      /* [B] */
                                      const uint32_t* d_accept_lens,   /* [B], each in 1..K_ver */
                                      uint32_t B,
                                      uint32_t K_ver,
                                      cudaStream_t stream);

void launch_swa_verify_commit_batch_k_fp8_g32(const __nv_bfloat16* d_verify_k,
                                              const __nv_bfloat16* d_verify_v,
                                              uint32_t verify_max_rows,
                                              __nv_fp8_e4m3* d_ring_k_fp8,
                                              __nv_fp8_e4m3* d_ring_v_fp8,
                                              __half* d_ring_k_scale,
                                              __half* d_ring_v_scale,
                                              const uint32_t* d_slot_ids,      /* [B] (or nullptr -> slot0) */
                                              const uint32_t* d_base_pos,      /* [B] */
                                              const uint32_t* d_accept_lens,   /* [B], each in 1..K_ver */
                                              uint32_t B,
                                              uint32_t K_ver,
                                              cudaStream_t stream);

/* Causal full-attention verify across B <= 32 slots x K_ver in {4, 8} tokens
 * (22 KiB SMEM GQA=3 BF16 Tensor-Core; Split-K for B <= 12, direct fused output for B >= 13). */
void launch_attn_full_verify_batch_k(const __nv_bfloat16* d_q,             /* [B * K_ver, 24, 128] */
                                     const __nv_bfloat16* d_pool_k,        /* [num_pages, 8_full, 16, 8, 128] */
                                     const __nv_bfloat16* d_pool_v,
                                     uint32_t full_idx,
                                     const int32_t* d_page_tables,         /* [max_batch, max_pages_per_seq] */
                                     uint32_t max_pages_per_seq,
                                     const __nv_bfloat16* d_rel_logits,    /* [B * K_ver, 24, 1024] */
                                     const float* d_sinks,                 /* [B * K_ver, 24] */
                                     const __nv_bfloat16* d_gate,          /* [B * K_ver, 3072] */
                                     const uint32_t* d_slot_ids,           /* [B] (or nullptr -> slot0) */
                                     const uint32_t* d_base_pos,           /* [B] */
                                     __nv_bfloat16* d_out,                 /* [B * K_ver, 3072] (gated!) */
                                     uint32_t B,
                                     uint32_t K_ver,
                                     cudaStream_t stream);

void launch_attn_full_verify_batch_k_fp8_g32(const __nv_bfloat16* d_q,             /* [B * K_ver, 24, 128] */
                                             const __nv_fp8_e4m3* d_pool_k_fp8,    /* [num_pages, 8_full, 16, 8, 128] */
                                             const __nv_fp8_e4m3* d_pool_v_fp8,
                                             const __half* d_pool_k_scale,         /* [num_pages, 8_full, 16, 8, 4] */
                                             const __half* d_pool_v_scale,
                                             uint32_t full_idx,
                                             const int32_t* d_page_tables,         /* [max_batch, max_pages_per_seq] */
                                             uint32_t max_pages_per_seq,
                                             const __nv_bfloat16* d_rel_logits,    /* [B * K_ver, 24, 1024] */
                                             const float* d_sinks,                 /* [B * K_ver, 24] */
                                             const __nv_bfloat16* d_gate,          /* [B * K_ver, 3072] */
                                             const uint32_t* d_slot_ids,           /* [B] (or nullptr -> slot0) */
                                             const uint32_t* d_base_pos,           /* [B] */
                                             __nv_bfloat16* d_out,                 /* [B * K_ver, 3072] (gated!) */
                                             uint32_t B,
                                             uint32_t K_ver,
                                             cudaStream_t stream);

/* Zero-sync 1-CTA on-device greedy speculative acceptance kernel (B=1 K<=16 or B<=32 K in {4, 8}).
 * Emits 1..min(K_ver, max_emit[b]) tokens per slot, truncating right at eos_token_id when
 * eos_token_id >= 0 and slot b is not masked in ignore_eos_mask (so EOS is the final emitted
 * token and all state commits roll back cleanly to the exact pre-EOS position). */
void launch_spec_accept_greedy_k(const int32_t* d_draft_toks,      /* [B * draft_stride], row b has [anchor, d0..d_{K-2}] */
                                 uint32_t draft_stride,            /* 8 for batch, 16 for slot0 K<=16 */
                                 const int32_t* d_target_argmax,   /* [B * K_ver], row b has target argmax at pos+0..pos+K_ver-1 */
                                 const uint32_t* d_max_emit,       /* [B], max tokens allowed to emit per slot (<= K_ver) */
                                 int32_t* d_out_tokens,            /* [B * out_stride], emitted tokens per slot */
                                 uint32_t out_stride,              /* 8 for batch, 16 for slot0 */
                                 uint32_t* d_accept_lens,          /* [B], emitted count in [1..min(K_ver, max_emit[b])] */
                                 uint32_t* d_total_drafted_acc,    /* [2] optional: [0]=sum(checked_drafts), [1]=sum(accepted_drafts) */
                                 uint32_t B,
                                 uint32_t K_ver,
                                 cudaStream_t stream,
                                 int32_t eos_token_id = -1,
                                 uint32_t ignore_eos_mask = 0u);

/* ============================================================================
 * 21. Zero-D2H GPU Stochastic + Presence-Penalty Sampler, Mixed Batch
 *     Speculative Rejection, and Runtime .svec Activation Steering Kernels
 * ============================================================================ */

static constexpr uint32_t INK2_PRESENCE_WORDS  = (INK2_VOCAB_UNPADDED + 31u) / 32u; /* 6252 uint32_t words */
static constexpr uint32_t INK2_STEER_MAX_VECS  = 8u; /* matches sparkles::SVEC_MAX_VECTORS */
static constexpr uint32_t INK2_LEVIATHAN_MAX_K = 20u;

/* Exact compact Top-Kd (Kd <= 20) draft proposal distribution for lossless Leviathan rejection.
 * When k_eff == 0 (or d_draft_dists == nullptr), target verification uses the point-mass path. */
struct Ink2DraftDist {
    int32_t  cand_id[INK2_LEVIATHAN_MAX_K];
    float    cand_prob[INK2_LEVIATHAN_MAX_K];
    uint32_t k_eff;
    int32_t  chosen_tok;
    float    chosen_prob;
    uint32_t _pad;
};

/* Per-slot GPU sampling parameters (48-byte POD, CUDA-Graph safe) */
struct Ink2GpuSamplingParam {
    float    temperature;      /* <= 0.0f or top_k == 1 => exact greedy argmax */
    float    top_p;            /* (0, 1), >= 1.0f or <= 0.0f disables */
    float    min_p;            /* (0, 1), <= 0.0f or >= 1.0f disables */
    float    presence_penalty; /* 0.0f disables; subtracted once per seen token */
    uint32_t top_k;            /* 0 disables, 1 => greedy, >= 2 => exact top-K */
    uint32_t slot_id;          /* physical session slot indexing d_presence_bits */
    uint64_t seed;             /* Philox-4x32-10 key */
    uint64_t counter;          /* Philox-4x32-10 base counter */
    uint8_t  presence_reset;   /* non-zero => clear d_presence_bits[slot_id] before sampling */
    uint8_t  pad[7];
};

/* 21A. GPU Presence-Penalty Bitset Operations (6252 uint32_t words per slot) */
void launch_presence_clear_slots(uint32_t* d_presence_bits,
                                 uint32_t words_per_slot,
                                 const uint32_t* d_slot_ids,
                                 const uint8_t* d_reset_flags,
                                 uint32_t B,
                                 cudaStream_t stream);

void launch_presence_mark_tokens(uint32_t* d_presence_bits,
                                 uint32_t words_per_slot,
                                 const uint32_t* d_slot_ids,
                                 const int32_t* d_tokens,
                                 const uint32_t* d_counts,
                                 uint32_t tok_stride,
                                 uint32_t B,
                                 uint32_t vocab_size,
                                 cudaStream_t stream);

/* 21B. Zero-D2H GPU Unified Sampler (softcap + presence + greedy / top-k / min-p / top-p + Philox-4x32-10) */
void launch_sample_logits_gpu(const float* d_logits,               /* [B, V] */
                              const Ink2GpuSamplingParam* d_params,/* [B] */
                              uint32_t* d_presence_bits,           /* [max_batch * words_per_slot] or nullptr */
                              uint32_t words_per_slot,
                              int32_t* d_out_tokens,               /* [B] */
                              uint32_t B,
                              uint32_t V,
                              bool apply_softcap,
                              bool mark_presence,
                              cudaStream_t stream);

/* 21C. Zero-D2H GPU Mixed Speculative Acceptance & Rejection (B in [1..32], K_ver in [1..16]).
 * Supports heterogeneous greedy + stochastic rows, softcap, reply presence bitset + progressive
 * wave-accepted presence, Philox-4x32-10 (counter+2k accept, counter+2k+1 residual, counter+2*checked bonus),
 * optional exact lossless Leviathan rejection against compact Top-Kd draft distributions
 * (slot b, draft step s at d_draft_dists[(size_t)b * draft_dist_stride + s]),
 * and writes wave totals [0]=sum(checked), [1]=sum(accepted) matching launch_spec_accept_greedy_k.
 * Updates d_presence_bits[slot_id] ONLY for emitted tokens (never rejected drafts). */
void launch_spec_accept_mixed_gpu(const float* d_logits,               /* [B * K_ver, V] */
                                  const int32_t* d_draft_toks,         /* [B * draft_stride] */
                                  uint32_t draft_stride,               /* 8 or 16 */
                                  const Ink2GpuSamplingParam* d_params,/* [B] */
                                  const uint32_t* d_max_emit,          /* [B] (optional; nullptr -> K_ver) */
                                  uint32_t* d_presence_bits,           /* [max_batch * words_per_slot] or nullptr */
                                  uint32_t words_per_slot,
                                  int32_t* d_out_tokens,               /* [B * out_stride] */
                                  uint32_t out_stride,                 /* 8 or 16 */
                                  uint32_t* d_accept_lens,             /* [B] */
                                  uint32_t* d_total_drafted_acc,       /* [2] optional */
                                  uint32_t B,
                                  uint32_t K_ver,
                                  uint32_t V,
                                  bool apply_softcap,
                                  cudaStream_t stream,
                                  const Ink2DraftDist* d_draft_dists = nullptr,
                                  uint32_t draft_dist_stride = 0u,
                                  int32_t eos_token_id = -1,
                                  uint32_t ignore_eos_mask = 0u);

/* 21D. Zero-Overhead Runtime .svec Activation Steering Kernels (matches src/core/steering_svec.h) */
struct alignas(16) Ink2SlotSteeringDev {
    int32_t vector_id;   /* -1 = inactive, 0..INK2_STEER_MAX_VECS-1 */
    float   proj_scale;  /* directional projection scale (0.0f disables) */
    float   add_scale;   /* additive steering scale (0.0f disables) */
    uint8_t active;      /* 1 = active, 0 = paused/inactive */
    uint8_t pad[3];
};

struct Ink2SteerVecDesc {
    const __nv_bfloat16* ffn_data;        /* [popcount(ffn_layer_mask),  rank, INK2_H] BF16 */
    const __nv_bfloat16* attn_data;       /* [popcount(attn_layer_mask), rank, INK2_H] BF16 */
    uint64_t             ffn_layer_mask;  /* bit l => logical layer l in [0..47] */
    uint64_t             attn_layer_mask; /* bit l => logical layer l in [0..47] */
    uint32_t             rank;            /* >= 1 (supports 1, 4, 8, ...) */
    uint32_t             pad;
};

struct Ink2SteerBank {
    uint32_t         num_vecs;
    uint32_t         pad;
    uint64_t         union_ffn_mask;
    uint64_t         union_attn_mask;
    Ink2SteerVecDesc vecs[INK2_STEER_MAX_VECS];
};

/* Applies h <- h + sum_{r=0}^{rank-1} (add_scale - proj_scale * <h, U_r>) * U_r in FP32.
 * Inactive slots or untargeted layers return immediately with zero global writes. */
void launch_svec_steer_bf16(__nv_bfloat16* d_h,                    /* [M, INK2_H] in-place */
                            const uint32_t* d_slot_ids,            /* [M] (or nullptr -> slot 0) */
                            const Ink2SlotSteeringDev* d_slot_cfg, /* [max_batch] */
                            const Ink2SteerBank* d_bank,           /* device bank (nullptr -> no-op) */
                            uint32_t layer_idx,                    /* logical layer 0..47 */
                            bool is_attn,                          /* false = FFN hook, true = Attn hook */
                            uint32_t M,
                            cudaStream_t stream);

void launch_svec_steer_f32(float* d_h,                             /* [M, INK2_H] in-place */
                           const uint32_t* d_slot_ids,             /* [M] (or nullptr -> slot 0) */
                           const Ink2SlotSteeringDev* d_slot_cfg,  /* [max_batch] */
                           const Ink2SteerBank* d_bank,            /* device bank (nullptr -> no-op) */
                           uint32_t layer_idx,                     /* logical layer 0..47 */
                           bool is_attn,                           /* false = FFN hook, true = Attn hook */
                           uint32_t M,
                           cudaStream_t stream);

/* ============================================================================
 * 22. Track 12D On-the-Fly Fused Relative-Logit Prefill Attention (M >= 16)
 *     Computes dot16(r_ready[q, h], rel_proj[:, dist]) inside Q@K^T score
 *     accumulation, skipping launch_rel_logits & 192 MiB d_rel_logits DRAM R/W!
 * ============================================================================ */
void launch_attn_sliding_prefill_fused_rel(const __nv_bfloat16* d_q,          /* [M, 24, 128] */
                                           const __nv_bfloat16* d_ring_k,     /* [max_batch, 40, 1024, 8, 128] */
                                           const __nv_bfloat16* d_ring_v,
                                           const __nv_bfloat16* d_chunk_k,    /* [M, 8, 128] normalized */
                                           const __nv_bfloat16* d_chunk_v,    /* [M, 8, 128] normalized */
                                           uint32_t swa_idx,
                                           uint32_t sess,
                                           uint32_t start_pos,
                                           const __nv_bfloat16* d_r_ready,    /* [M, 24, 16] */
                                           const __nv_bfloat16* d_rel_proj,   /* [16, 1024] */
                                           const float* d_sinks,              /* [M, 24] */
                                           const __nv_bfloat16* d_gate,       /* [M, 3072] */
                                           __nv_bfloat16* d_out,              /* [M, 3072] (gated!) */
                                           uint32_t M,
                                           cudaStream_t stream);

void launch_attn_sliding_prefill_fp8_g32_fused_rel(const __nv_bfloat16* d_q,          /* [M, 24, 128] */
                                                   const __nv_fp8_e4m3* d_ring_k_fp8, /* [max_batch, 40, 1024, 8, 128] */
                                                   const __nv_fp8_e4m3* d_ring_v_fp8,
                                                   const __half* d_ring_k_scale,      /* [max_batch, 40, 1024, 8, 4] */
                                                   const __half* d_ring_v_scale,
                                                   const __nv_bfloat16* d_chunk_k,    /* [M, 8, 128] normalized */
                                                   const __nv_bfloat16* d_chunk_v,    /* [M, 8, 128] normalized */
                                                   uint32_t swa_idx,
                                                   uint32_t sess,
                                                   uint32_t start_pos,
                                                   const __nv_bfloat16* d_r_ready,    /* [M, 24, 16] */
                                                   const __nv_bfloat16* d_rel_proj,   /* [16, 1024] */
                                                   const float* d_sinks,              /* [M, 24] */
                                                   const __nv_bfloat16* d_gate,       /* [M, 3072] */
                                                   __nv_bfloat16* d_out,              /* [M, 3072] (gated!) */
                                                   uint32_t M,
                                                   cudaStream_t stream);

void launch_attn_full_prefill_fused_rel(const __nv_bfloat16* d_q,             /* [M, 24, 128] */
                                        const __nv_bfloat16* d_pool_k,        /* [num_pages, 8_full, 16, 8, 128] */
                                        const __nv_bfloat16* d_pool_v,
                                        uint32_t full_idx,
                                        const int32_t* d_page_tables,         /* [max_batch, max_pages_per_seq] */
                                        uint32_t max_pages_per_seq,
                                        const __nv_bfloat16* d_r_ready,       /* [M, 24, 16] */
                                        const __nv_bfloat16* d_rel_proj,      /* [16, 1024] */
                                        const float* d_sinks,                 /* [M, 24] */
                                        const __nv_bfloat16* d_gate,          /* [M, 3072] */
                                        const uint32_t* d_slot_ids,           /* [M] (or nullptr -> slot0) */
                                        const uint32_t* d_pos,                /* [M] */
                                        __nv_bfloat16* d_out,                 /* [M, 3072] (gated!) */
                                        uint32_t M,
                                        cudaStream_t stream);

void launch_attn_full_prefill_fp8_g32_fused_rel(const __nv_bfloat16* d_q,             /* [M, 24, 128] */
                                                const __nv_fp8_e4m3* d_pool_k_fp8,    /* [num_pages, 8_full, 16, 8, 128] */
                                                const __nv_fp8_e4m3* d_pool_v_fp8,
                                                const __half* d_pool_k_scale,         /* [num_pages, 8_full, 16, 8, 4] */
                                                const __half* d_pool_v_scale,
                                                uint32_t full_idx,
                                                const int32_t* d_page_tables,         /* [max_batch, max_pages_per_seq] */
                                                uint32_t max_pages_per_seq,
                                                const __nv_bfloat16* d_r_ready,       /* [M, 24, 16] */
                                                const __nv_bfloat16* d_rel_proj,      /* [16, 1024] */
                                                const float* d_sinks,                 /* [M, 24] */
                                                const __nv_bfloat16* d_gate,          /* [M, 3072] */
                                                const uint32_t* d_slot_ids,           /* [M] (or nullptr -> slot0) */
                                                const uint32_t* d_pos,                /* [M] */
                                                __nv_bfloat16* d_out,                 /* [M, 3072] (gated!) */
                                                uint32_t M,
                                                cudaStream_t stream);

} /* namespace ink2 */
} /* namespace sparkles */
