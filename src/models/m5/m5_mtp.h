#pragma once
/*
 * Wave 2: Native Single-Block MTP Speculative Draft Head for Mistral 5
 * (Nano & Flash — NemotronShortcut).
 *
 * Matches vllm/models/nemotron_shortcut/nvidia/mtp.py:
 *   - Shared single MTP block reused across speculative depths d = 1..7 (B==1) / 1..3 (B>=2)
 *   - Fused embed + enorm(embed(tok)) || hnorm(h_prev) -> eh_proj [H, 2*H]
 *   - Single ShortcutMoEAttentionLayer (or NemotronShortcutMoEAttentionLayer when
 *     moe_shortcut_disable_mtp == true) with plain residual (wide_residual=false)
 *   - 16-head MQA KV-sharing Split-K attention (BF16 or Group-32 FP8 KV, dense & sparse)
 *   - Native Group-32 FP8 4-head DSA Lightning Indexer + Multi-CTA 3-pass exact radix Top-K
 *   - Zero-lcuda VmmSlab demand-paged KV & indexer caches with 0-based relative lane pooling
 *   - Dense + Sparse Fork-Join CUDA Graphs (greedy & stochastic) with routed-MoE overlap
 *   - Optional native qscale_weight MXFP8 quantization for quantizable dense projections
 *   - Offset-sorted pinned-staging zero-copy loader for native MXFP4/NVFP4 routed experts
 *   - final_layernorm -> shared lm_head -> greedy/stochastic draft token
 *   - Transactional rollback for GDP conv/SSM state, KV positions, and MTP KV state
 */

#include "m5_config.h"

#ifdef __CUDACC__
#include "m5_kernels.h"
#include <cuda_bf16.h>
#endif
#include <stddef.h>
#include <stdint.h>
#include <vector>

struct M5MtpModule;
struct M5MtpSnapshot;

/* Internal hooks called by m5_engine.cu */
M5MtpModule* m5_mtp_create_from_engine(M5Engine* eng,
                                       const char* model_dir,
                                       uint32_t max_depth,
                                       bool adaptive);
void         m5_mtp_destroy(M5MtpModule* mtp);

bool           m5_mtp_is_ready(const M5MtpModule* mtp);
uint32_t       m5_mtp_depth(const M5MtpModule* mtp);
void           m5_mtp_set_runtime_depth(M5MtpModule* mtp, uint32_t depth);
bool           m5_mtp_is_adaptive(const M5MtpModule* mtp);
void           m5_mtp_get_depth_hist(const M5MtpModule* mtp, uint64_t out_hist[8]);
bool           m5_mtp_has_indexer(const M5MtpModule* mtp);
bool           m5_mtp_has_nvfp4_draft_lmhead(const M5MtpModule* mtp);
bool           m5_mtp_has_nvfp4_body(const M5MtpModule* mtp);
uint32_t       m5_mtp_nvfp4_body_mask(const M5MtpModule* mtp);
size_t         m5_mtp_cow_host_bytes(const M5MtpModule* mtp);
size_t         m5_mtp_cow_chunk_count(const M5MtpModule* mtp);
size_t         m5_mtp_cow_handle_count(const M5MtpModule* mtp);
M5WeightFormat m5_mtp_dense_format(const M5MtpModule* mtp);
double         m5_mtp_gpu_allocated_gb(const M5MtpModule* mtp);

void         m5_mtp_reset_slot(M5MtpModule* mtp, uint32_t sess);
uint32_t     m5_mtp_slot_pos(const M5MtpModule* mtp, uint32_t sess);

/* Snapshot / restore of MTP per-slot KV cache + cached hidden state for prefix caching */
size_t       m5_mtp_snapshot_bytes(const M5MtpModule* mtp);
bool         m5_mtp_save_slot_state(const M5MtpModule* mtp, uint32_t sess, void* dst_host_buf);
bool         m5_mtp_restore_slot_state(M5MtpModule* mtp, uint32_t sess,
                                       const void* src_host_buf, uint32_t restored_pos);
bool         m5_mtp_save_slot_kv_history(const M5MtpModule* mtp, uint32_t sess,
                                         uint32_t& out_kv_start, uint32_t& out_kv_end,
                                         std::vector<uint8_t>& out_kv_bytes);
bool         m5_mtp_restore_slot_kv_history(M5MtpModule* mtp, uint32_t sess,
                                            uint32_t kv_start, uint32_t kv_end,
                                            const void* kv_bytes, size_t kv_nbytes,
                                            uint32_t restored_pos);

/* Record the latest accepted hidden state h_prev [H] BF16 for a slot after prefill/decode. */
void         m5_mtp_update_slot_hidden(M5MtpModule* mtp, uint32_t sess,
                                       const void* d_hidden_bf16, uint32_t pos);

#ifdef __CUDACC__
/* Track 7A: Batched projection-only MTP KV + DSA indexer history ingestion during prefill.
 * Handles cross-chunk boundary pairing with carried slot_hidden[sess] seamlessly, then
 * updates slot_hidden[sess] = d_final_hidden[T-1] and slot_pos[sess] = start_pos + T. */
bool         m5_mtp_ingest_prefill_chunk(M5Engine* eng, M5MtpModule* mtp, uint32_t sess,
                                         uint32_t start_pos, const int32_t* d_tokens,
                                         const __nv_bfloat16* d_final_hidden, uint32_t T);
#endif

/* Track 7A: Ingest (slot_hidden[s], input_tokens[b]) into MTP KV + indexer cache at pos[b]-1
 * before batched AR decode overwrites slot_hidden[s], preserving seamless c4->c1 MTP history. */
bool         m5_mtp_ingest_ar_decode_slots(M5Engine* eng, M5MtpModule* mtp, uint32_t B,
                                           const uint32_t* slot_ids,
                                           const uint32_t* pre_positions,
                                           const int32_t* input_tokens);

/* Run transactional single-slot speculative step (MTP-1..7 + optional Suffix fallback). */
bool         m5_mtp_run_spec_step_slot0(M5Engine* eng,
                                        M5MtpModule* mtp,
                                        int32_t cur_tok,
                                        uint32_t max_emit,
                                        bool allow_mtp,
                                        int32_t* out_tokens,
                                        uint32_t* out_count,
                                        uint64_t* out_drafted,
                                        uint64_t* out_accepted,
                                        const M5SamplingParams* sampling,
                                        bool ignore_eos = false);

/* Run transactional batched speculative step across B slots. */
bool         m5_mtp_run_spec_step_batch(M5Engine* eng,
                                        M5MtpModule* mtp,
                                        uint32_t B,
                                        const uint32_t* slot_ids,
                                        const int32_t* input_tokens,
                                        const uint32_t* max_emit_per_slot,
                                        uint32_t req_kd,
                                        int32_t* out_tokens_stride8,
                                        uint32_t* out_counts,
                                        uint64_t* out_drafted,
                                        uint64_t* out_accepted,
                                        uint32_t* out_used_kd,
                                        const M5SamplingParams* sampling_params,
                                        const uint8_t* ignore_eos_mask = nullptr);

/* Pure-host engine-level entrypoints callable directly from m5_backend.cpp */
int32_t      m5_mtp_engine_eos_token_id(const M5Engine* eng);

bool         m5_mtp_engine_spec_step_slot0(M5Engine* eng,
                                           int32_t cur_tok,
                                           uint32_t max_emit,
                                           bool allow_mtp,
                                           int32_t* out_tokens,
                                           uint32_t* out_count,
                                           uint64_t* out_drafted,
                                           uint64_t* out_accepted,
                                           const M5SamplingParams* sampling,
                                           bool ignore_eos = false);

bool         m5_mtp_engine_spec_step_batch(M5Engine* eng,
                                           uint32_t B,
                                           const uint32_t* slot_ids,
                                           const int32_t* input_tokens,
                                           const uint32_t* max_emit_per_slot,
                                           uint32_t req_kd,
                                           int32_t* out_tokens_stride8,
                                           uint32_t* out_counts,
                                           uint64_t* out_drafted,
                                           uint64_t* out_accepted,
                                           uint32_t* out_used_kd,
                                           const M5SamplingParams* sampling_params,
                                           const uint8_t* ignore_eos_mask = nullptr);

#ifdef __CUDACC__
/* In-GPU per-token GDP verify checkpoint hooks (implemented in kernels_gdp.cu).
 * When armed during a single-slot MTP verify pass (T >= 2), each GDP layer writes
 * its post-token-(t) (ssm_state, conv_state) for t = 0..T-2 into GPU checkpoint
 * buffers so partial rejections roll back in-GPU without CPU snapshots or re-forward. */
void         m5_gdp_arm_verify_checkpoints(float* d_ssm_ckpts,
                                           __nv_bfloat16* d_conv_ckpts,
                                           uint32_t max_layers,
                                           uint32_t max_steps,
                                           uint32_t ssm_elems_per_layer,
                                           uint32_t conv_elems_per_layer);
void         m5_gdp_disarm_verify_checkpoints();

/* In-GPU per-(batch_slot, step, layer) GDP verify checkpoint descriptor shared with m5_engine.cu.
 * Base steps [0..base_steps-1] (<=3) live in d_ssm_ckpts/d_conv_ckpts for all B slots.
 * Deep steps [base_steps..max_steps-1] (steps 3..6 for B==1 k=4..7) live in separate demand-paged
 * VmmSlab buffers d_deep_ssm_ckpts/d_deep_conv_ckpts allocated ONLY for slot 0 (B==1). */
struct M5MtpGdpCkptDesc {
    float*         d_ssm_ckpts       = nullptr; /* [max_batch, base_steps, num_layers, ssm_elems] */
    __nv_bfloat16* d_conv_ckpts      = nullptr; /* [max_batch, base_steps, num_layers, conv_elems] */
    float*         d_deep_ssm_ckpts  = nullptr; /* [1, max_steps - base_steps, num_layers, ssm_elems] */
    __nv_bfloat16* d_deep_conv_ckpts = nullptr; /* [1, max_steps - base_steps, num_layers, conv_elems] */
    uint32_t       max_batch         = 0u;
    uint32_t       base_steps        = 0u;
    uint32_t       max_steps         = 0u;
    uint32_t       num_layers        = 0u;
    uint32_t       ssm_elems         = 0u;
    uint32_t       conv_elems        = 0u;
};

/* Internal hooks called by m5_engine.cu for Fork-Join verify & MTP draft CUDA Graph capture */
bool           m5_mtp_arm_verify_checkpoints(const M5MtpModule* mtp, uint32_t verify_K);
bool           m5_mtp_get_gdp_ckpt_desc(const M5MtpModule* mtp, M5MtpGdpCkptDesc& out);
bool           m5_mtp_ensure_gdp_ckpt_mapped(M5Engine* eng, M5MtpModule* mtp, uint32_t B, uint32_t verify_K = 4u);
uint32_t       m5_mtp_max_batch_spec(const M5MtpModule* mtp);
uint32_t       m5_mtp_max_kd_for_batch(const M5MtpModule* mtp, uint32_t B);
bool           m5_mtp_is_b1_graph_kd(const M5MtpModule* mtp, uint32_t kd);
bool           m5_mtp_warmup_draft_graphs(M5Engine* eng, M5MtpModule* mtp);
__nv_bfloat16* m5_mtp_slot_hidden_ptr(M5MtpModule* mtp);

/* Wave 10 Track 10A: GPU MXFP8/BF16 -> block-16 NVFP4 64K draft lm_head quantizer &
 * fused 256-bit NVFP4 GEMV + online argmax launchers (usable by standalone parity tests). */
bool           m5_mtp_quantize_lmhead_nvfp4(const sparkles::m5::M5LinearWeight& src_lm,
                                            uint32_t draft_rows,
                                            uint8_t* d_dst_packed,
                                            uint8_t* d_dst_scale,
                                            float* d_tmp_scale2,
                                            float* out_host_scale2,
                                            cudaStream_t stream);
void           m5_mtp_launch_nvfp4_lmhead_logits(const __nv_bfloat16* d_hidden,
                                                 const sparkles::m5::M5LinearWeight& nvfp4_lm,
                                                 float* d_out_logits,
                                                 uint32_t B,
                                                 cudaStream_t stream);
void           m5_mtp_launch_nvfp4_lmhead_argmax(const __nv_bfloat16* d_hidden,
                                                 const sparkles::m5::M5LinearWeight& nvfp4_lm,
                                                 float* d_part_val,
                                                 int32_t* d_part_idx,
                                                 uint32_t max_parts,
                                                 int32_t* d_out_tokens,
                                                 uint32_t B,
                                                 cudaStream_t stream);
/* Wave 17A: Zero-extra-VRAM fused online-argmax Q2 draft lm_head launcher reusing
 * eng->q2_lm_head warp-coalesced 16-row tile layout (T=1 & batched B=2..8). */
void           m5_mtp_launch_q2_draft_argmax(const __nv_bfloat16* d_hidden,
                                             const uint32_t* q2_codes,
                                             const void* q2_meta_half2,
                                             uint32_t V_draft,
                                             uint32_t H,
                                             float* d_part_val,
                                             int32_t* d_part_idx,
                                             uint32_t max_parts,
                                             int32_t* d_out_tokens,
                                             uint32_t B,
                                             const sparkles::m5::M5LinearWeight* exact_rescore_lm,
                                             cudaStream_t stream);
void           m5_mtp_launch_nvfp4_linear_bf16(const __nv_bfloat16* d_x,
                                               const sparkles::m5::M5LinearWeight& w_nvfp4,
                                               __nv_bfloat16* d_y,
                                               uint32_t B,
                                               bool accumulate,
                                               cudaStream_t stream);
/* Wave 11 Track 11C: Standalone launcher exercising MTP's exact 3-pass radix Top-K
 * with deterministic ascending-index tie-breaking (single-slot B==1 and batched B>=2). */
void           m5_mtp_launch_dsa_topk_from_scores(const float* d_scores,
                                                  const uint32_t* d_meta,
                                                  uint32_t B,
                                                  uint32_t depth_off,
                                                  uint32_t max_ctx,
                                                  uint32_t top_k,
                                                  int32_t* d_topk_indices,
                                                  int32_t* d_valid_counts,
                                                  cudaStream_t stream);
#endif
void           m5_mtp_note_ar_decode_slots(M5MtpModule* mtp, uint32_t B,
                                           const uint32_t* slot_ids,
                                           const uint32_t* new_positions);
