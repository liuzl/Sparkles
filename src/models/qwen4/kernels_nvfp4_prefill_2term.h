#pragma once
/*
 * Qwen4-35B-A3B SM121 Native 2-Term Residual NVFP4 Prefill Wrapper Interface.
 *
 * Isolates all `sparkles::sm121::nvfp4_prefill` (OMMA.SF.16864 Early-TMA dense +
 * PDL-chained grouped MoE) template instantiations in `kernels_nvfp4_prefill_2term.cu`
 * with zero weight re-packing on `Q4GB10 H2` (`WeightScaleLayout::Swizzled128x4`,
 * `MoeGateUpLayout::Split`, `SwiGluActivation`).
 */

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace qwen4 {

/* Pre-quantized 2-term residual NVFP4 activation view for dense [M, K] (K % 128 == 0). */
struct Nvfp4Act2TermView {
    uint8_t* x_q_hi    = nullptr; /* [M, K/2] packed E2M1 primary term (256B aligned) */
    uint8_t* x_q_lo    = nullptr; /* [M, K/2] packed E2M1 residual term (256B aligned) */
    uint4*   x_sf_2t_T = nullptr; /* [K/128, M] transposed uint4: {hi0..3, hi4..7, lo0..3, lo4..7} */
    float*   x_scale2  = nullptr; /* [M] per-token FP32 dynamic scale = tok_amax / (448 * 6) */
    uint32_t M         = 0u;
    uint32_t K         = 0u;
};

/* Pre-quantized 1-term NVFP4 activation view for dense [M, K] (K % 128 == 0). */
struct Nvfp4Act1TermView {
    uint8_t* x_q_hi    = nullptr; /* [M, K/2] packed E2M1 primary term (256B aligned) */
    uint2*   x_sf_1t_T = nullptr; /* [K/128, M] transposed uint2: {hi0..3, hi4..7} */
    float*   x_scale2  = nullptr; /* [M] per-token FP32 dynamic scale = tok_amax / (448 * 6) */
    uint32_t M         = 0u;
    uint32_t K         = 0u;
};

/* Scratch & pre-transposed weight-scale sizing helpers. */
size_t nvfp4_2term_moe_scratch_bytes(uint32_t M, uint32_t top_k, uint32_t E, uint32_t H, uint32_t I);
size_t nvfp4_2term_dense_wsf_T_bytes(uint32_t N, uint32_t K);

/* On-load dense weight-scale transpose: Q4GB10 Swizzled128x4 UE4M3 -> coalesced W_sf_T[K/128, N] (uint2). */
bool launch_nvfp4_2term_transpose_wsf_swizzled(
    const uint8_t* d_w_block_scales,
    uint2*         d_w_sf_T,
    uint32_t       N,
    uint32_t       K,
    cudaStream_t   stream);

/* Quant-once 2-term activation quantizers (BF16 / FP16 / fused GDN out-norm+gate -> Nvfp4Act2TermView). */
bool launch_quant_bf16_to_nvfp4_2term(
    const __nv_bfloat16*    d_X,
    const Nvfp4Act2TermView& dst,
    cudaStream_t            stream);

bool launch_quant_f16_to_nvfp4_2term(
    const __half*           d_X,
    const Nvfp4Act2TermView& dst,
    cudaStream_t            stream);

bool launch_quant_f16_to_nvfp4_1term(
    const __half*           d_X,
    const Nvfp4Act1TermView& dst,
    cudaStream_t            stream);

/* Fused 1-pass GDN Out-RMSNorm + Z-Gate + 2-Term NVFP4 Quant for L2-resident 256-tok strips (Hv=32, Dl=128). */
bool launch_gdn_out_norm_gate_quant_nvfp4_2term_strip(
    bool                    z_is_bf16,
    const Nvfp4Act2TermView& dst,
    const __half*           lin_o_strip,
    const void*             z_raw,
    const float*            z_w_scales,
    const float*            z_x_scales,
    const float*            norm_w,
    uint32_t                dst_t0,
    uint32_t                st_T,
    float                   eps,
    cudaStream_t            stream);

/* Fused 1-pass GDN Out-RMSNorm + Z-Gate + 2-Term NVFP4 Quant for full-chunk lin_o (Hv=32, Dl=128). */
bool launch_gdn_out_norm_gate_quant_nvfp4_2term(
    bool                    z_is_bf16,
    bool                    o_is_f16,
    const Nvfp4Act2TermView& dst,
    const void*             lin_o,
    const void*             z_raw,
    const float*            z_w_scales,
    const float*            z_x_scales,
    const float*            norm_w,
    uint32_t                T,
    float                   eps,
    cudaStream_t            stream);

/* Dense 2-term NVFP4 OMMA.SF.16864 Early-TMA GEMM (Y[M, N] BF16 = X[M, K] @ W[N, K]^T).
 * Consumes pre-quantized Nvfp4Act2TermView (enables quant-once reuse across multiple projections). */
bool launch_nvfp4_dense_prefill_2term_prequant(
    const Nvfp4Act2TermView& act,
    const uint8_t*          d_w_data,
    const uint8_t*          d_w_block_scales,
    const uint2*            d_pretransposed_wsf_T,
    float                   alpha_scale,
    __nv_bfloat16*          d_Y_bf16,
    uint32_t                N,
    uint32_t                K,
    uint32_t*               d_bm_done,
    bool                    discard_x_l2,
    uint32_t                force_bn,
    cudaStream_t            stream);

/* Explicit kernel-selection mode for Sprint 40A / 42B 2-term dense A/B benchmarking & verification:
 *   AUTO       : production shape-optimal dispatch (W4_SNKX / W4_WSTAT / K16W / CORE)
 *   CORE_BN128 : sm121_nvfp4_prefill.cuh k_nvfp4_dense_omma_tma_2term<128> (8w/SM)
 *   CORE_BN256 : sm121_nvfp4_prefill.cuh k_nvfp4_dense_omma_tma_2term<256> (8w/SM)
 *   K16W       : k_qwen4_dense_nvfp4_2term_16w (16w/SM BN=128, W_STAT L2, STG.256)
 *   BN256      : k_qwen4_dense_nvfp4_2term_bn256 (8w/SM BN=256, W_STAT L2, STG.256)
 *   W4_WSTAT   : k_qwen4_dense_nvfp4_2term_4w_wstat (8w/SM BN=128, W_STAT L2, STG.256)
 *   W4_SNKX    : Sprint 42B 8w/SM BN=128 2D snake swizzle + L2_128B normal W&X + STG.256 */
enum class Dense2TermGemmMode : uint32_t {
    AUTO       = 0u,
    CORE_BN128 = 1u,
    CORE_BN256 = 2u,
    K16W       = 3u,
    BN256      = 4u,
    W4_WSTAT   = 5u,
    W4_SNKX    = 6u,
};

bool launch_nvfp4_dense_prefill_2term_prequant_mode(
    const Nvfp4Act2TermView& act,
    const uint8_t*          d_w_data,
    const uint8_t*          d_w_block_scales,
    const uint2*            d_pretransposed_wsf_T,
    float                   alpha_scale,
    __nv_bfloat16*          d_Y_bf16,
    uint32_t                N,
    uint32_t                K,
    uint32_t*               d_bm_done,
    bool                    discard_x_l2,
    uint32_t                force_bn,
    Dense2TermGemmMode      mode,
    cudaStream_t            stream);

/* Convenience PDL-chained BF16 -> Quant + Early-TMA Dense 2-Term NVFP4 GEMM. */
bool launch_nvfp4_dense_prefill_2term_bf16(
    const __nv_bfloat16*    d_X,
    const Nvfp4Act2TermView& act_scratch,
    const uint8_t*          d_w_data,
    const uint8_t*          d_w_block_scales,
    const uint2*            d_pretransposed_wsf_T,
    float                   alpha_scale,
    __nv_bfloat16*          d_Y_bf16,
    uint32_t                N,
    uint32_t                K,
    uint32_t*               d_bm_done,
    bool                    discard_x_l2,
    uint32_t                force_bn,
    cudaStream_t            stream);

/* Dense 1-term NVFP4 OMMA.SF.16864 Early-TMA GEMM (Y[M, N] BF16 = X[M, K] @ W[N, K]^T). */
bool launch_nvfp4_dense_prefill_1term_prequant(
    const Nvfp4Act1TermView& act,
    const uint8_t*          d_w_data,
    const uint8_t*          d_w_block_scales,
    const uint2*            d_pretransposed_wsf_T,
    float                   alpha_scale,
    __nv_bfloat16*          d_Y_bf16,
    uint32_t                N,
    uint32_t                K,
    uint32_t*               d_bm_done,
    bool                    discard_x_l2,
    uint32_t                force_bn,
    cudaStream_t            stream);

/* Convenience PDL-chained BF16 -> 1-Term Quant + Early-TMA Dense 1-Term NVFP4 GEMM. */
bool launch_nvfp4_dense_prefill_1term_bf16(
    const __nv_bfloat16*    d_X,
    const Nvfp4Act1TermView& act_scratch,
    const uint8_t*          d_w_data,
    const uint8_t*          d_w_block_scales,
    const uint2*            d_pretransposed_wsf_T,
    float                   alpha_scale,
    __nv_bfloat16*          d_Y_bf16,
    uint32_t                N,
    uint32_t                K,
    uint32_t*               d_bm_done,
    bool                    discard_x_l2,
    uint32_t                force_bn,
    cudaStream_t            stream);

/* Grouped NVFP4 2-Term MoE Prefill (Split gate/up, Swizzled128x4 scales, SwiGLU, PDL-chained TMA).
 * Outputs weighted-summed routed MoE result directly into row-major BF16 d_Y_bf16 [M, H]. */
bool launch_nvfp4_moe_prefill_2term_qwen4(
    const __nv_bfloat16* d_X,
    const int32_t*       d_topk_ids,
    const float*         d_topk_weights,
    const uint8_t*       d_w_gate,
    const uint8_t*       d_w_gate_scale,
    const float*         d_w_gate_sc,
    const uint8_t*       d_w_up,
    const uint8_t*       d_w_up_scale,
    const float*         d_w_up_sc,
    const uint8_t*       d_w_down,
    const uint8_t*       d_w_down_scale,
    const float*         d_w_down_sc,
    size_t               gate_scale_exp_stride,
    size_t               up_scale_exp_stride,
    size_t               down_scale_exp_stride,
    __nv_bfloat16*       d_Y_bf16,
    uint8_t*             d_scratch_base,
    size_t               scratch_bytes,
    uint32_t             M,
    uint32_t             top_k,
    uint32_t             E,
    uint32_t             H,
    uint32_t             I,
    cudaStream_t         stream,
    bool                 sort_tiles_desc = false,
    bool                 skip_bf16_cast  = false,
    float**              out_acc_f32     = nullptr,
    uint32_t             layer_idx       = 0xFFFFFFFFu);

/* Explicit kernel-selection mode for Sprint 41A MoE 1-term & 2-term A/B benchmarking & verification:
 *   AUTO             : production Sprint 41A locked dispatch (OPT_1T_STREAM_PP for 1-term, OPT_2T_3S16W_B8 for 2-term)
 *   LEGACY_1T_BM128  : v3.18.0 1-term baseline (BM=128 256t GU + bn128_16w Down)
 *   OPT_1T_STREAM_PP : Sprint 41A 1-term winner (BM=128 3s GU + streaming evict_first mid_q_hi + 8MiB bands + ping-pong + non-tail evict_mh)
 *   LEGACY_2T_CORE   : v3.18.0 L0/L1/L39 2-term baseline (sm121_nvfp4_prefill.cuh BM=128 + bn256)
 *   OPT_2T_BN128_16W : L0/L1/L39 2-term: co-sched build+quant2t + legacy BM=128 GU + 2-CTA/SM bn128_16w 8MiB
 *   OPT_2T_3S16W_B8  : Sprint 41A L0/L1/L39 2-term winner: co-sched build+quant2t + 2-CTA/SM 3s-W STREAM_MID GU + 2-CTA/SM bn128_16w 8MiB ping-pong */
enum class MoePrefillOptMode : uint32_t {
    AUTO             = 0u,
    LEGACY_1T_BM128  = 1u,
    OPT_1T_STREAM_PP = 2u,
    LEGACY_2T_CORE   = 3u,
    OPT_2T_BN128_16W = 4u,
    OPT_2T_3S16W_B8  = 5u,
};

bool launch_nvfp4_moe_prefill_2term_qwen4_mode(
    const __nv_bfloat16* d_X,
    const int32_t*       d_topk_ids,
    const float*         d_topk_weights,
    const uint8_t*       d_w_gate,
    const uint8_t*       d_w_gate_scale,
    const float*         d_w_gate_sc,
    const uint8_t*       d_w_up,
    const uint8_t*       d_w_up_scale,
    const float*         d_w_up_sc,
    const uint8_t*       d_w_down,
    const uint8_t*       d_w_down_scale,
    const float*         d_w_down_sc,
    size_t               gate_scale_exp_stride,
    size_t               up_scale_exp_stride,
    size_t               down_scale_exp_stride,
    __nv_bfloat16*       d_Y_bf16,
    uint8_t*             d_scratch_base,
    size_t               scratch_bytes,
    uint32_t             M,
    uint32_t             top_k,
    uint32_t             E,
    uint32_t             H,
    uint32_t             I,
    cudaStream_t         stream,
    MoePrefillOptMode    opt_mode,
    bool                 sort_tiles_desc = false,
    bool                 skip_bf16_cast  = false,
    float**              out_acc_f32     = nullptr,
    uint32_t             layer_idx       = 0xFFFFFFFFu);

/* Fused BF16 or FP32 pre-reduced routed MoE + shared expert + HC residual combine (+ optional next Attn-HC).
 * Drop-in companion to `launch_nvfp4_moe_prefill_2term_qwen4` matching `launch_moe_reduce_hc_prefill`. */
void launch_moe_bf16_reduce_hc_prefill(
    void*                R_buf,
    float*               d_xn,
    uint8_t*             d_x_fp8,
    float*               d_lt_x_scale,
    float*               d_inj,
    const void*          d_moe_out,
    const void*          d_sh_out,
    const float*         d_sh_gate_logit,
    const float*         next_hc_norm,
    const __nv_bfloat16* next_hc_inject_w,
    uint32_t             E,
    uint32_t             hc,
    uint32_t             T,
    uint32_t             Tp_hc,
    float                eps,
    bool                 fuse_next_hc,
    cudaStream_t         stream,
    int                  sh_mode,
    const float*         sh_w_scales,
    const float*         sh_x_scales,
    bool                 r_is_bf16,
    uint32_t             part_t0 = 0u,
    bool                 moe_is_f32 = false);

/* ============================================================================
 * 4-Stream Hyper-Connection (HC) SM121 L2-Resident DRAM-Sweep Fusion API
 *
 * Replaces multi-pass DRAM sweeps + cuBLASLt hc.down + serial strip tiling with
 * custom SM121 QMMA.16832 3-stage Split-K hc_down, PDL-chained reduce/post_mix,
 * and SM-partitioned 2-stream overlap (16 SMs HIGH-prio DRAM || 32 SMs LOW-prio TC)
 * over double-buffered 256-token L2-hot strips in reverse order.
 * 100% lossless (<= 1e-4 / ~3.8e-6 sigmoid parity, 0.0000 NLL delta), zero extra VRAM.
 * ============================================================================ */

/* Scratch bytes required by launch_hc_mix_l2_fused_prefill / launch_moe_hc_mix_l2_fused_prefill
 * (~10.13 MiB for default T_strip=256, split_k=8; fits inside eng->d_up or eng->d_x_fp8). */
size_t hc_mix_l2_fused_scratch_bytes(uint32_t T_strip = 256u, uint32_t split_k = 8u);

/* Custom SM121 QMMA.16832 3-stage Split-K FP8 HC-Down GEMM + PDL-chained Reduce + SiLU + FP8 Quant.
 * Drop-in replacement for run_cublaslt_fp8_matmul_raw(hc.down) + launch_hc_down_scale_act_quant
 * for E=2048, hc=4 (hc_dim=8192), rank=256.
 * d_part_scratch must hold at least split_k * T * 256 * sizeof(float) bytes (256B aligned).
 * max_tc_ctas / max_red_ctas == 0 launches full grid; > 0 caps CTAs for SM-partitioned overlap.
 * Returns false (no launch) if shape/alignment constraints are not met. */
bool launch_hc_down_act_quant_prefill_fp8_tc(
    uint8_t*       dst_lo_fp8,
    float*         dst_lo_scales,
    float*         d_part_scratch,
    const uint8_t* x_fp8,
    const float*   x_scales,
    const uint8_t* down_w_data,
    const float*   down_w_scales,
    uint32_t       T,
    uint32_t       hc_dim,
    uint32_t       rank,
    uint32_t       hc,
    cudaStream_t   stream,
    uint32_t       split_k = 0u,
    uint32_t       max_tc_ctas = 0u,
    uint32_t       max_red_ctas = 0u);

/* Grid-stride SM121 QMMA.16832 HC-Up + Sigmoid + 4-Stream Mix + PDL Post-Quant/ShGate.
 * Supports capped CTA counts (max_up_ctas=64 [32 SMs], max_post_ctas=128 [32 SMs]) for
 * SM-partitioned 2-stream overlap, plus optional Tp zero-padding on dst_fp8/dst_fp8_sc. */
bool launch_hc_up_post_prefill_fp8_tc_gs(
    const uint8_t*       lo_fp8,
    const float*         lo_sc,
    const uint8_t*       up_w_data,
    const float*         up_w_scales,
    const uint8_t*       xn_fp8,
    const float*         xn_scales,
    __nv_bfloat16*       dst_bf16,
    uint8_t*             dst_fp8,
    float*               dst_fp8_sc,
    const __nv_bfloat16* sh_gate_w,
    float*               dst_sh_gate_logit,
    __nv_bfloat16*       tmp_bf16,
    uint32_t             T,
    uint32_t             Tp,
    uint32_t             E,
    uint32_t             rank,
    uint32_t             hc,
    cudaStream_t         stream,
    uint32_t             max_up_ctas = 0u,
    uint32_t             max_post_ctas = 0u,
    bool                 discard_xn_l2 = true,
    bool                 evict_bf16_on_post = true);

/* All-in-one Attn->MLP HC L2-Resident SM-Partitioned 2-Stream Prefill Fusion:
 * Replaces run_hc_mix_l2_tiled for the hot BF16-residual / BF16-o_proj / FP8-HC path.
 * Uses double-buffered 256-token strips in reverse order with 16 SMs HIGH-prio DRAM (NQI)
 * overlapped against 32 SMs LOW-prio TC (hc_down + PDL reduce + hc_up + PDL post).
 * Zero host sync; falls back cleanly to single-stream execution for T <= 256 or graph capture.
 * Returns false with zero side effects if constraints are unmet (caller uses fallback). */
bool launch_hc_mix_l2_fused_prefill(
    __nv_bfloat16*       R_bf16,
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

/* All-in-one MoE->Next-Attn HC L2-Resident SM-Partitioned 2-Stream Prefill Fusion:
 * Replaces tile_next_hc for the hot BF16-residual / (FP32 band-major or BF16) MoE / BF16 sh_out path.
 * Automatically resolves band-major acc_f32 layout via internal registry.
 * Uses double-buffered 256-token strips in reverse order with 16 SMs HIGH-prio DRAM (MoE NQI)
 * overlapped against 32 SMs LOW-prio TC (hc_down + PDL reduce + hc_up + PDL post).
 * Zero host sync; falls back cleanly to single-stream execution for T <= 256 or graph capture.
 * Returns false with zero side effects if constraints are unmet (caller uses fallback). */
bool launch_moe_hc_mix_l2_fused_prefill(
    __nv_bfloat16*       R_bf16,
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

/* ============================================================================
 * Sprint 34C: Fused Single-Pass BF16 Tensor Core Prefill Projections
 *   - launch_gdn_ab_bf16_prefill_tc: Fused ga[T, 32] + gb[T, 32] reading X_bf16[T, E] ONCE
 *     (replaces 2x cuBLASLt/CUTLASS Kernel2 BF16 GEMMs; 100% lossless BF16->FP32).
 *   - launch_moe_router_bf16_topk_prefill_tc: Fused BF16 router GEMM [T, E] x [256, E]^T
 *     + inline Softmax + Top-K (eliminates 4.19 MiB router_logits DRAM bounce; 100% lossless).
 * ============================================================================ */

bool launch_gdn_ab_bf16_prefill_tc(
    float*               d_ga,
    float*               d_gb,
    const __nv_bfloat16* d_wa_bf16,
    const __nv_bfloat16* d_wb_bf16,
    const __nv_bfloat16* d_x_bf16,
    uint32_t             T,
    uint32_t             Hv,
    uint32_t             E,
    cudaStream_t         stream);

bool launch_moe_router_bf16_topk_prefill_tc(
    int32_t*             d_selected,
    float*               d_weights,
    const __nv_bfloat16* d_router_w_bf16,
    const __nv_bfloat16* d_x_bf16,
    uint32_t             T,
    uint32_t             NE,
    uint32_t             NS,
    uint32_t             E,
    int                  topk_norm_mode,
    cudaStream_t         stream);

} /* namespace qwen4 */
