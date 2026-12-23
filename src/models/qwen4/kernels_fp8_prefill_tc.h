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

/* Sprint 38B Single-Kernel Hardware-TMA BM=64 BN=256 Split-K Fused HC Down (N == 256, K == 8192).
 * Minimal W_down L2 reads (M/64x), lock-free deterministic in-CTA split-K reduce + SiLU + FP8 quant
 * + L2 discard of d_part, eliminating hc_down_red_gs_kernel (-4,864 launches / -41.5 ms @ 32K!).
 * sk_mode: 1 = BK64_S3 (62 KiB SMEM, 1 CTA/SM), 2 = BK128_S2 (82 KiB SMEM, 1 CTA/SM, SWIZZLE_128B). */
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

/* Sprint 38B Single-Kernel Hardware-TMA BM=64 BN=128 Fused HC-Up + Sigmoid + 4-Stream Mix + Post-Quant/ShGate.
 * Full 128-tile occupancy (minimal W_up L2 reads M/64x), 8 barriers/tile (BK=128) or 2 CTAs/SM (BK=64),
 * in-register amax + sh_gate partial + lock-free deterministic last-EB reduce & L2-hot FP8 quantize.
 * Eliminates hc_post_pdl_gs_kernel (-4,864 launches / -39.1 ms @ 32K!).
 * up_mode: 1 = BK64 (40 KiB, 2 CTAs/SM), 2 = BK128 (56 KiB, 1 CTA/SM, SWIZZLE_128B, half barriers). */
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
 * swiglu_mode: 0 = auto (BM=48 for M>=2048, BM=32 for M>=512, BM=16 for small M), 1=BM16, 2=BM32, 3=BM48.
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

} // namespace qwen4
