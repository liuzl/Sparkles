#pragma once
/*
 * Clean-Room MIT SM121 (NVIDIA Blackwell GB10, sm_121a) TMA + QMMA.16832
 * FP8 E4M3 Dense Prefill GEMM Suite for Qwen4-35B-A3B.
 *
 * Computes:
 *   Y[m, n] = (sum_k X_fp8[m, k] * W_fp8[n, k]) * scale_a(m) * scale_b(n) * extra_scale
 * where:
 *   - X_fp8   : [M, K] row-major FP8 E4M3 (uint8_t, 16-byte aligned)
 *   - W_fp8   : [N, K] row-major FP8 E4M3 (uint8_t, 16-byte aligned)
 *   - a_scale : optional [M] FP32 per-token scales (nullptr => 1.0f)
 *   - b_scale : optional [N] FP32 per-row weight scales (nullptr => 1.0f)
 *   - Y       : [M, N] row-major BF16, FP16, or FP32 (inline fused epilogue!)
 *
 * Also provides:
 *   1. Fused HC Down (GEMM + scale/hc + SiLU + per-token E4M3 quantize):
 *      replaces run_cublaslt_fp8_matmul_raw(hc.down) + launch_hc_down_scale_act_quant.
 *   2. Fused MoE Shared Gate+Up+SwiGLU+FP8 Quantize (N == 512):
 *      replaces run_cublaslt_fp8_matmul_raw(shared_gate) +
 *               run_cublaslt_fp8_matmul_raw(shared_up) +
 *               launch_swiglu_scale_quant_fp8 in ONE pass (reads X_fp8 1.00x,
 *               zero intermediate d_sh_gate / d_sh_up BF16 write/read!).
 *
 * Zero-Overhead & Hygiene Contract:
 *   - Zero -lcuda DT_NEEDED dependency (resolves cuTensorMapEncodeTiled lazily
 *     via cudaGetDriverEntryPointByVersion).
 *   - 100% STACK:0 LOCAL:0, CALL.REL == 0, 0 compiler warnings.
 *   - Arbitrary M >= 1 (including non-multiple-of-128 tail chunks) with zero OOB.
 */

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stddef.h>
#include <stdint.h>

namespace qwen4 {

enum Fp8TcOutDtype : uint32_t {
    FP8_TC_OUT_BF16 = 0u,
    FP8_TC_OUT_FP16 = 1u,
    FP8_TC_OUT_FP32 = 2u,
};

/* Optional explicit tile / algorithm override for A/B microbenchmarking (0 = auto). */
enum Fp8TcTileMode : uint32_t {
    FP8_TC_TILE_AUTO           = 0u,
    FP8_TC_TILE_128x128x64_S3  = 1u, /* 128T (2x2 warps), 2 CTAs/SM, 48 KiB SMEM, SWIZZLE_64B */
    FP8_TC_TILE_128x128x64_W8  = 2u, /* 256T (4x2 warps), 2 CTAs/SM, 48 KiB SMEM, SWIZZLE_64B */
    FP8_TC_TILE_128x128x128_S3 = 3u, /* 256T (4x2 warps), 1 CTA/SM,  96 KiB SMEM, SWIZZLE_128B */
    FP8_TC_TILE_128x256x64_S4  = 4u, /* 256T (2x4 warps), 1 CTA/SM,  96 KiB SMEM, SWIZZLE_64B */
    FP8_TC_TILE_256x128x64_S4  = 5u, /* 256T (4x2 warps), 1 CTA/SM,  96 KiB SMEM, SWIZZLE_64B */
    FP8_TC_TILE_64x128x64_S3   = 6u, /* 128T (2x2 warps), 2 CTAs/SM, 36 KiB SMEM, SWIZZLE_64B */
    FP8_TC_TILE_64x128x128_S3  = 7u, /* 256T (4x2 warps), 1 CTA/SM,  72 KiB SMEM, SWIZZLE_128B */
    FP8_TC_TILE_64x256x64_S2   = 8u, /* 128T (1x4 warps), 2 CTAs/SM, 40 KiB SMEM, SWIZZLE_64B */
    FP8_TC_TILE_32x256x64_S2   = 9u, /* 256T (2x4 warps), 2 CTAs/SM, 36 KiB SMEM, SWIZZLE_64B */
    FP8_TC_TILE_SPLITK_64x128  = 10u,/* Split-K 64x128x64_S3 -> fused epilogue reduce */
    FP8_TC_TILE_SPLITK_32x256  = 11u,/* Split-K 32x256x128_S2 (256T) -> fused epilogue reduce */
};

static inline size_t fp8_prefill_tc_splitk_ws_bytes(uint32_t M, uint32_t N, uint32_t split_k) {
    return static_cast<size_t>(split_k) * static_cast<size_t>(M) * static_cast<size_t>(N) * sizeof(float);
}

bool fp8_prefill_tc_supported(
    const uint8_t* X_fp8,
    const uint8_t* W_fp8,
    uint32_t M,
    uint32_t N,
    uint32_t K);

bool launch_fp8_prefill_tc(
    void* Y_out,
    Fp8TcOutDtype out_dtype,
    const uint8_t* X_fp8,
    const uint8_t* W_fp8,
    const float* a_scale,
    const float* b_scale,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    cudaStream_t stream,
    float extra_scale = 1.0f,
    float* d_splitk_ws = nullptr,
    size_t splitk_ws_bytes = 0u,
    Fp8TcTileMode tile_override = FP8_TC_TILE_AUTO,
    uint32_t splitk_override = 0u);

/*
 * Fused HC Down Prefill Kernel:
 *   lo_f32[m, n] = SiLU( (X_fp8[m, :] @ W_down[n, :]^T) * w_scale[n] * (x_scale[m] / hc) )
 *   dst_fp8[m, n], dst_scale[m] = per-token symmetric E4M3 quantization of lo_f32[m, 0..N-1]
 *   (rows m in [M, Tp) are zero-filled with dst_scale[m] = 1.0f).
 *
 * hc_mode:
 *   0 = auto (FUSED_32x256_128 if d_splitk_ws==nullptr, else selects optimal single/Split-K)
 *   1 = Single-kernel fused 16x256x64_S2 (ZERO workspace!)
 *   2 = Single-kernel fused 32x256x128_S2 (256T, ZERO workspace! Fastest Cold-DRAM)
 *   3 = Single-kernel fused 32x256x64_S2 (256T, 2 CTAs/SM, ZERO workspace!)
 *   4 = Split-K 32x256x128_S2 (256T) -> L2-hot reduce+SiLU+quant
 *   5 = Split-K 64x128x64_S3 (128T, 2 CTAs/SM) -> L2-hot reduce+SiLU+quant (Fastest L2-HOT!)
 *   6 = Split-K 64x128x64_W8 (256T, 2 CTAs/SM) -> L2-hot reduce+SiLU+quant
 */
bool launch_fp8_hc_down_silu_quant_tc(
    uint8_t* dst_fp8,
    float* dst_scale,
    const uint8_t* X_fp8,
    const float* x_scale,
    const uint8_t* W_down_fp8,
    const float* w_scale,
    float* d_splitk_ws,
    size_t splitk_ws_bytes,
    uint32_t M,
    uint32_t Tp,
    uint32_t N,
    uint32_t K,
    uint32_t hc,
    cudaStream_t stream,
    uint32_t splitk_override = 0u,
    uint32_t hc_mode = 0u);

/* Grid-stride single-kernel TMA Fused HC Down (N == 256, K == 8192, ZERO d_part scratch!).
 * Respects max_ctas (> 0 caps CTAs for 2-stream HC overlap) and keeps X_fp8 L2-resident
 * (evict_last) when keep_x_l2 is true so hc_up immediately hits L2!
 * gs_mode: 1 = 16x256x64_S2 (2 CTAs/SM), 2 = 32x256x128_S2 (1 CTA/SM), 3 = 32x256x64_S2 (2 CTAs/SM). */
bool launch_fp8_hc_down_silu_quant_tc_gs(
    uint8_t* dst_fp8,
    float* dst_scale,
    const uint8_t* X_fp8,
    const float* x_scale,
    const uint8_t* W_down_fp8,
    const float* w_scale,
    uint32_t M,
    uint32_t Tp,
    uint32_t N,
    uint32_t K,
    uint32_t hc,
    cudaStream_t stream,
    uint32_t max_ctas = 0u,
    uint32_t gs_mode = 3u,
    bool keep_x_l2 = true);

/* Sprint 38B / 40B Single-Kernel Hardware-TMA Split-K Fused HC Down (N == 256, K == 8192).
 * Lock-free deterministic in-CTA split-K reduce + SiLU + FP8 quant + L2 discard of d_part,
 * eliminating hc_down_red_gs_kernel (-4,973 launches / -48.5 ms @ 32K!).
 * sk_mode:
 *   1 = BM64xBN256 BK64_S3  (62 KiB SMEM, 1 CTA/SM)
 *   2 = BM64xBN256 BK128_S2 (82 KiB SMEM, 1 CTA/SM, SWIZZLE_128B)
 *   3 = BM64xBN256 BK64_S2  (42 KiB SMEM, 2 CTAs/SM)
 *   4 = BM64xBN128 BK64_S3  (37 KiB SMEM, 2 CTAs/SM, 2x CTA parallelism @ strip=512/768/1024!)
 *   5 = BM64xBN128 BK128_S2 (49 KiB SMEM, 2 CTAs/SM, SWIZZLE_128B, half barriers!)
 *   6 = BM128xBN128 BK128_S2 (64 KiB SMEM, 512T 1 CTA/SM=16w/SM, -50% W_down L2 reads! Writes d_part + PDL -> hc_down_red)
 *   7 = BM128xBN128 BK64_S2  (32 KiB SMEM, 256T 2 CTAs/SM, CO-RESIDENT w/ NQI, -50% W_down L2 reads! + PDL -> hc_down_red)
 *   8 = BM128xBN128 BK64_S3  (48 KiB SMEM, 256T 2 CTAs/SM, CO-RESIDENT w/ NQI, -50% W_down L2 reads! + PDL -> hc_down_red) */
bool launch_fp8_hc_down_tma_splitk_fused_gs(
    uint8_t* dst_fp8,
    float* dst_scale,
    float* d_part_scratch,
    const uint8_t* X_fp8,
    const float* x_scale,
    const uint8_t* W_down_fp8,
    const float* w_scale,
    uint32_t M,
    uint32_t Tp,
    uint32_t N,
    uint32_t K,
    uint32_t hc,
    cudaStream_t stream,
    uint32_t split_k = 4u,
    uint32_t max_ctas = 0u,
    uint32_t sk_mode = 2u,
    bool keep_x_l2 = true);

/* Sprint 38B / 40B Hardware-TMA BM=64 BN=128 HC-Up (+ optional Post-Quant/ShGate).
 * up_mode:
 *   1 = Fused BK64  (40 KiB, 2 CTAs/SM)
 *   2 = Fused BK128 (56 KiB, 1 CTA/SM, SWIZZLE_128B)
 *   3 = Pure TMA HC-Up BK64_S2 (40 KiB, 2 CTAs/SM) + PDL -> hc_post_pdl
 *   4 = Pure TMA HC-Up BK64_S3 (48 KiB, 2 CTAs/SM, continuous 3-stage W_up + step=0 xn prefetch!) + PDL
 *   5 = Pure TMA HC-Up BK64_S2 (40 KiB, 2 CTAs/SM, step=0 xn prefetch!) + PDL
 *   6 = Pure TMA HC-Up BM128xBN128 BK128_S2 (80 KiB, 512T 1 CTA/SM=16w/SM, -50% W_up L2 reads, 8 barriers!) + PDL
 *   7 = Pure TMA HC-Up BM128xBN64  BK64_S2  (48 KiB, 256T 2 CTAs/SM, CO-RESIDENT w/ NQI, -50% W_up L2 reads!) + PDL */
bool launch_fp8_hc_up_tma_post_fused_gs(
    const uint8_t* lo_fp8,
    const float* lo_sc,
    const uint8_t* up_w_data,
    const float* up_w_scales,
    const uint8_t* xn_fp8,
    const float* xn_scales,
    __nv_bfloat16* dst_bf16,
    uint8_t* dst_fp8,
    float* dst_fp8_sc,
    const __nv_bfloat16* sh_gate_w,
    float* dst_sh_gate_logit,
    __nv_bfloat16* tmp_bf16,
    uint32_t T,
    uint32_t Tp,
    uint32_t E,
    uint32_t rank,
    uint32_t hc,
    cudaStream_t stream,
    uint32_t max_ctas = 0u,
    uint32_t up_mode = 2u,
    bool discard_xn_l2 = true,
    bool evict_bf16_on_post = true);

/*
 * Single-Kernel Fused MoE Shared Expert Gate + Up + SwiGLU + Per-Token E4M3 Quantize:
 *   g[m, n] = (X_fp8[m, :] @ W_gate[n, :]^T) * wg_scale[n] * x_scale[m]
 *   u[m, n] = (X_fp8[m, :] @ W_up[n, :]^T)   * wu_scale[n] * x_scale[m]
 *   mid[m, n] = SiLU(g[m, n]) * u[m, n]
 *   dst_fp8[m, n], dst_scale[m] = per-token symmetric E4M3 quantization of mid[m, 0..N-1]
 *   (rows m in [M, Tp) are zero-filled with dst_scale[m] = 1.0f).
 *
 * Requires N == 512 (Qwen4 shared_ff == 512), K >= 64, (K & 63) == 0, 16B aligned inputs.
 * ZERO intermediate buffers (eliminates d_sh_gate 4 MiB + d_sh_up 4 MiB + swiglu_scale_quant_fp8!).
 * swiglu_mode: 0 = auto, 1=BM16, 2=BM32, 3=BM48(256T 1-pass), 4=BM64(256T 2-pass),
 *              5=BM96(384T 2-pass), 6=BM48(384T 1-pass), 7=BM64(512T 2-pass 3sW), 8=BM32(512T 1-pass).
 */
bool launch_fp8_shared_gate_up_swiglu_quant_tc(
    uint8_t* dst_fp8,
    float* dst_scale,
    const uint8_t* X_fp8,
    const float* x_scale,
    const uint8_t* W_gate_fp8,
    const float* wg_scale,
    const uint8_t* W_up_fp8,
    const float* wu_scale,
    uint32_t M,
    uint32_t Tp,
    uint32_t N,
    uint32_t K,
    cudaStream_t stream,
    uint32_t swiglu_mode = 0u);

/*
 * Sprint 42C Hardware-TMA BF16 Router GEMM + Inline Softmax + Top-K (NE == 256, NS <= 16):
 *   - Drop-in replacement for launch_moe_router_bf16_topk_prefill_tc (100% exact Top-K, rel_l2 < 1e-6).
 *   - Decoupled 4-stage TMA X prefetch (L2::evict_first) + 2-stage TMA W prefetch (L2::evict_last),
 *     single-pass BN=256 (reads 32 MiB X 1.00x), zero-redundant-expf Top-K + coalesced stores.
 *   - router_mode: 0 = auto, 1=BM64_BK32_2CTA, 2=BM64_BK64_1CTA, 3=BM128_BK32_512T,
 *                  4=BM32_BK32_2CTA, 5=BM96_BK32_384T.
 */
bool launch_moe_router_bf16_topk_prefill_tma_tc(
    int32_t*             d_selected,
    float*               d_weights,
    const __nv_bfloat16* d_router_w_bf16,
    const __nv_bfloat16* d_x_bf16,
    uint32_t             T,
    uint32_t             NE,
    uint32_t             NS,
    uint32_t             E,
    int                  topk_norm_mode,
    cudaStream_t         stream,
    uint32_t             router_mode = 0u);

} // namespace qwen4
