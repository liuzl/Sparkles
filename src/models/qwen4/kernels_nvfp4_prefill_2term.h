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
    float**              out_acc_f32     = nullptr);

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

} /* namespace qwen4 */
