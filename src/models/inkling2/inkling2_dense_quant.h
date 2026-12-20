#pragma once
/*
 * On-Load Quantized Dense Weight Structures & SM121 Kernel Declarations
 * for thinkingmachines/Inkling-2-Mini (FP8 E4M3 & NVFP4 blk-16 UE4M3).
 */

#include "inkling2_config.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace sparkles {
namespace ink2 {

/* Per-row FP8 E4M3 weight matrix [N, K]: W_hat[r, k] = e4m3(data[r, k]) * scale[r] */
struct DenseFp8Weight {
    uint8_t* data  = nullptr; /* [N, K] E4M3 */
    float*   scale = nullptr; /* [N] FP32 = row_amax / 448.0f */
    uint32_t N     = 0u;
    uint32_t K     = 0u;
};

/* Block-16 NVFP4 weight matrix [N, K] (K % 16 == 0):
 * W_hat[r, 16*b + j] = e2m1(nibble) * ue4m3(scale[r, b]) * outer_scale[r] */
struct DenseNvfp4Weight {
    uint8_t* data        = nullptr; /* [N, K / 2] packed E2M1 nibbles (lo=even, hi=odd) */
    uint8_t* scale       = nullptr; /* [N, K / 16] UE4M3 block-16 scales */
    uint2*   scale_T     = nullptr; /* [K / 128, N] pre-transposed weight scales for SM121 TMA dense prefill */
    float*   outer_scale = nullptr; /* [N] FP32 = row_amax / (6.0f * 448.0f) */
    uint32_t N           = 0u;
    uint32_t K           = 0u;
};

/* Symmetric Block-128 INT8 weight matrix [N, K] (K % 128 == 0):
 * W_hat[r, 128*b + j] = int8(data[r, 128*b + j]) * scale[r, b] */
struct DenseInt8Weight {
    int8_t*  data  = nullptr; /* [N, K] symmetric int8 in [-127, 127] */
    float*   scale = nullptr; /* [N, K / 128] FP32 = blk_amax / 127.0f */
    uint32_t N     = 0u;
    uint32_t K     = 0u;
};

/* 1. Fast On-Load GPU Quantization (BF16 [N, K] -> FP8 / NVFP4 / INT8 blk-128) */
void launch_quantize_bf16_to_fp8(const __nv_bfloat16* d_src,
                                 uint8_t* d_dst_data,
                                 float* d_dst_scale,
                                 uint32_t N, uint32_t K,
                                 cudaStream_t stream);

void launch_quantize_bf16_to_nvfp4(const __nv_bfloat16* d_src,
                                   uint8_t* d_dst_data,
                                   uint8_t* d_dst_scale,
                                   float* d_dst_outer_scale,
                                   uint32_t N, uint32_t K,
                                   cudaStream_t stream);

void launch_quantize_bf16_to_int8(const __nv_bfloat16* d_src,
                                  int8_t* d_dst_data,
                                  float* d_dst_scale,
                                  uint32_t N, uint32_t K,
                                  cudaStream_t stream);

/* 2. L2-Hot On-The-Fly Dequantization to BF16 Scratch for M > 1 Tensor-Core cuBLAS GEMMs */
void launch_dequant_fp8_to_bf16(const uint8_t* d_data,
                                const float* d_scale,
                                __nv_bfloat16* d_dst,
                                uint32_t N, uint32_t K,
                                cudaStream_t stream);

void launch_dequant_nvfp4_to_bf16(const uint8_t* d_data,
                                  const uint8_t* d_scale,
                                  const float* d_outer_scale,
                                  __nv_bfloat16* d_dst,
                                  uint32_t N, uint32_t K,
                                  cudaStream_t stream);

void launch_dequant_int8_to_bf16(const int8_t* d_data,
                                 const float* d_scale,
                                 __nv_bfloat16* d_dst,
                                 uint32_t N, uint32_t K,
                                 cudaStream_t stream);

/* 3. Decode (M == 1) High-Bandwidth SM121 FP8 GEMV & Fused Attention Projections */
void launch_fp8_gemv_bf16(const __nv_bfloat16* d_x,
                          const uint8_t* d_w,
                          const float* d_scale,
                          __nv_bfloat16* d_y,
                          uint32_t M, uint32_t N, uint32_t K,
                          cudaStream_t stream);

void launch_fp8_gemv_f32(const __nv_bfloat16* d_x,
                         const uint8_t* d_w,
                         const float* d_scale,
                         float* d_y,
                         uint32_t M, uint32_t N, uint32_t K,
                         cudaStream_t stream);

/* Fused 4-way (Q+Gate+R+Sink[bf16]) or 6-way (+ K + V) FP8 attention projection for M == 1 */
void launch_fp8_gemv_attn_fused(const __nv_bfloat16* d_x,
                                const DenseFp8Weight& wq,
                                const DenseFp8Weight& wr,
                                const DenseFp8Weight& wgate,
                                const __nv_bfloat16* d_wsink,
                                const DenseFp8Weight* wk,
                                const DenseFp8Weight* wv,
                                __nv_bfloat16* d_q_out,
                                __nv_bfloat16* d_r_out,
                                __nv_bfloat16* d_gate_out,
                                float* d_sink_out,
                                __nv_bfloat16* d_k_out,
                                __nv_bfloat16* d_v_out,
                                cudaStream_t stream);

/* Fused K/V(1024, FP8) + dyn_sconv weight_proj(32, BF16->F32) for M == 1 full-attention decode */
void launch_fp8_gemv_kv_dynw_fused(const __nv_bfloat16* d_x,
                                   const DenseFp8Weight& wkv,
                                   const __nv_bfloat16* d_wwp,
                                   __nv_bfloat16* d_kv_out,
                                   float* d_dynw_out,
                                   cudaStream_t stream);

/* 4. Decode (M == 1) High-Bandwidth SM121 NVFP4 GEMV & Fused Attention Projections */
void launch_nvfp4_gemv_bf16(const __nv_bfloat16* d_x,
                            const uint8_t* d_w,
                            const uint8_t* d_scale,
                            const float* d_outer_scale,
                            __nv_bfloat16* d_y,
                            uint32_t M, uint32_t N, uint32_t K,
                            cudaStream_t stream);

/* Fused 4-way or 6-way NVFP4 attention projection (Sink stays BF16; optional wr in FP8) */
void launch_nvfp4_gemv_attn_fused(const __nv_bfloat16* d_x,
                                  const DenseNvfp4Weight& wq,
                                  const DenseNvfp4Weight* wr_nvfp4,
                                  const DenseFp8Weight* wr_fp8,
                                  const DenseNvfp4Weight& wgate,
                                  const __nv_bfloat16* d_wsink,
                                  const DenseNvfp4Weight* wk,
                                  const DenseNvfp4Weight* wv,
                                  __nv_bfloat16* d_q_out,
                                  __nv_bfloat16* d_r_out,
                                  __nv_bfloat16* d_gate_out,
                                  float* d_sink_out,
                                  __nv_bfloat16* d_k_out,
                                  __nv_bfloat16* d_v_out,
                                  cudaStream_t stream);

/* Fused K/V(1024, NVFP4) + dyn_sconv weight_proj(32, BF16->F32) for M == 1 full-attention decode */
void launch_nvfp4_gemv_kv_dynw_fused(const __nv_bfloat16* d_x,
                                     const DenseNvfp4Weight& wkv,
                                     const __nv_bfloat16* d_wwp,
                                     __nv_bfloat16* d_kv_out,
                                     float* d_dynw_out,
                                     cudaStream_t stream);

/* 5. Decode (M == 1) High-Bandwidth SM121 Symmetric Block-128 INT8 GEMV & Fused Attention */
void launch_int8_gemv_bf16(const __nv_bfloat16* d_x,
                           const int8_t* d_w,
                           const float* d_scale,
                           __nv_bfloat16* d_y,
                           uint32_t M, uint32_t N, uint32_t K,
                           cudaStream_t stream);

void launch_int8_gemv_f32(const __nv_bfloat16* d_x,
                          const int8_t* d_w,
                          const float* d_scale,
                          float* d_y,
                          uint32_t M, uint32_t N, uint32_t K,
                          cudaStream_t stream);

void launch_int8_gemv_attn_fused(const __nv_bfloat16* d_x,
                                 const DenseInt8Weight& wq,
                                 const DenseInt8Weight& wr,
                                 const DenseInt8Weight& wgate,
                                 const __nv_bfloat16* d_wsink,
                                 const DenseInt8Weight* wk,
                                 const DenseInt8Weight* wv,
                                 __nv_bfloat16* d_q_out,
                                 __nv_bfloat16* d_r_out,
                                 __nv_bfloat16* d_gate_out,
                                 float* d_sink_out,
                                 __nv_bfloat16* d_k_out,
                                 __nv_bfloat16* d_v_out,
                                 cudaStream_t stream);

void launch_int8_gemv_kv_dynw_fused(const __nv_bfloat16* d_x,
                                    const DenseInt8Weight& wkv,
                                    const __nv_bfloat16* d_wwp,
                                    __nv_bfloat16* d_kv_out,
                                    float* d_dynw_out,
                                    cudaStream_t stream);

/* 6. Direct Zero-Scratch Small/Medium/Prefill-Batch (2 <= M <= 1024) SM121 BF16-TC FP8 & INT8 GEMMs */
void launch_fp8_gemm_small_bf16(const __nv_bfloat16* d_x,
                                const uint8_t* d_w,
                                const float* d_scale,
                                __nv_bfloat16* d_y,
                                uint32_t M, uint32_t N, uint32_t K,
                                cudaStream_t stream);

void launch_fp8_gemm_small_f32(const __nv_bfloat16* d_x,
                               const uint8_t* d_w,
                               const float* d_scale,
                               float* d_y,
                               uint32_t M, uint32_t N, uint32_t K,
                               cudaStream_t stream);

void launch_int8_gemm_small_bf16(const __nv_bfloat16* d_x,
                                 const int8_t* d_w,
                                 const float* d_scale,
                                 __nv_bfloat16* d_y,
                                 uint32_t M, uint32_t N, uint32_t K,
                                 cudaStream_t stream);

void launch_int8_gemm_small_f32(const __nv_bfloat16* d_x,
                                const int8_t* d_w,
                                const float* d_scale,
                                float* d_y,
                                uint32_t M, uint32_t N, uint32_t K,
                                cudaStream_t stream);

/* 7. Fused Small/Medium/Prefill-Batch (2 <= M <= 1024) SM121 BF16-TC Attention & KV+DynW Projections */
void launch_fp8_gemm_small_attn_fused(const __nv_bfloat16* d_x,
                                      const DenseFp8Weight& wq,
                                      const DenseFp8Weight& wr,
                                      const DenseFp8Weight& wgate,
                                      const __nv_bfloat16* d_wsink,
                                      const DenseFp8Weight* wk,
                                      const DenseFp8Weight* wv,
                                      __nv_bfloat16* d_q_out,
                                      __nv_bfloat16* d_r_out,
                                      __nv_bfloat16* d_gate_out,
                                      float* d_sink_out,
                                      __nv_bfloat16* d_k_out,
                                      __nv_bfloat16* d_v_out,
                                      uint32_t M,
                                      cudaStream_t stream);

void launch_fp8_gemm_small_kv_dynw_fused(const __nv_bfloat16* d_x,
                                         const DenseFp8Weight& wkv,
                                         const __nv_bfloat16* d_wwp,
                                         __nv_bfloat16* d_kv_out,
                                         float* d_dynw_out,
                                         uint32_t M,
                                         cudaStream_t stream);

void launch_int8_gemm_small_attn_fused(const __nv_bfloat16* d_x,
                                       const DenseInt8Weight& wq,
                                       const DenseInt8Weight& wr,
                                       const DenseInt8Weight& wgate,
                                       const __nv_bfloat16* d_wsink,
                                       const DenseInt8Weight* wk,
                                       const DenseInt8Weight* wv,
                                       __nv_bfloat16* d_q_out,
                                       __nv_bfloat16* d_r_out,
                                       __nv_bfloat16* d_gate_out,
                                       float* d_sink_out,
                                       __nv_bfloat16* d_k_out,
                                       __nv_bfloat16* d_v_out,
                                       uint32_t M,
                                       cudaStream_t stream);

void launch_int8_gemm_small_kv_dynw_fused(const __nv_bfloat16* d_x,
                                          const DenseInt8Weight& wkv,
                                          const __nv_bfloat16* d_wwp,
                                          __nv_bfloat16* d_kv_out,
                                          float* d_dynw_out,
                                          uint32_t M,
                                          cudaStream_t stream);

/* 7B. Direct Small-M (M=2..63) NVFP4 BF16-TC GEMM & Fused Attention / KV+DynW (Zero Dequant/cuBLAS!) */
void launch_nvfp4_gemm_small_bf16(const __nv_bfloat16* d_x,
                                  const uint8_t* d_w,
                                  const uint8_t* d_scale,
                                  const float* d_outer_scale,
                                  __nv_bfloat16* d_y,
                                  uint32_t M, uint32_t N, uint32_t K,
                                  cudaStream_t stream);

void launch_nvfp4_gemm_small_attn_fused(const __nv_bfloat16* d_x,
                                        const DenseNvfp4Weight& wq,
                                        const DenseNvfp4Weight* wr_nvfp4,
                                        const DenseFp8Weight* wr_fp8,
                                        const DenseNvfp4Weight& wgate,
                                        const __nv_bfloat16* d_wsink,
                                        const DenseNvfp4Weight* wk,
                                        const DenseNvfp4Weight* wv,
                                        __nv_bfloat16* d_q_out,
                                        __nv_bfloat16* d_r_out,
                                        __nv_bfloat16* d_gate_out,
                                        float* d_sink_out,
                                        __nv_bfloat16* d_k_out,
                                        __nv_bfloat16* d_v_out,
                                        uint32_t M,
                                        cudaStream_t stream);

void launch_nvfp4_gemm_small_kv_dynw_fused(const __nv_bfloat16* d_x,
                                           const DenseNvfp4Weight& wkv,
                                           const __nv_bfloat16* d_wwp,
                                           __nv_bfloat16* d_kv_out,
                                           float* d_dynw_out,
                                           uint32_t M,
                                           cudaStream_t stream);

/* 7C. Native SM121 Early-TMA 2-Term Residual NVFP4 Dense Prefill (Quant-Once + Pre-Transposed WSF) */
size_t ink2_nvfp4_dense_act_2term_bytes(uint32_t M, uint32_t K);

void launch_transpose_nvfp4_wsf(const uint8_t* d_scale,
                                uint2* d_scale_T,
                                uint32_t N, uint32_t K,
                                cudaStream_t stream);

bool launch_nvfp4_quant_act_2term(const __nv_bfloat16* d_x,
                                  uint8_t* d_act_scratch,
                                  uint32_t M, uint32_t K,
                                  cudaStream_t stream);

bool launch_nvfp4_dense_prefill_2term_prequant(uint8_t* d_act_scratch,
                                               const DenseNvfp4Weight& w,
                                               __nv_bfloat16* d_y,
                                               uint32_t* d_bn_done,
                                               uint32_t M,
                                               bool discard_x_l2,
                                               cudaStream_t stream);

bool launch_nvfp4_dense_prefill_2term(const __nv_bfloat16* d_x,
                                      uint8_t* d_act_scratch,
                                      const DenseNvfp4Weight& w,
                                      __nv_bfloat16* d_y,
                                      uint32_t* d_bn_done,
                                      uint32_t M,
                                      bool discard_x_l2,
                                      cudaStream_t stream);

static constexpr uint32_t INK2_DENSE_NVFP4_2TERM_MIN_M = 64u;

static inline bool ink2_prefer_nvfp4_2term_prefill(uint32_t M, uint32_t N, uint32_t K) {
    return M >= INK2_DENSE_NVFP4_2TERM_MIN_M && ((N & 127u) == 0u) && ((K & 127u) == 0u);
}

/* 7D. Native SM121 Early-TMA MXFP8 (OMMA.SF.16832, block-32 UE8M0) Dense Prefill
 *     for INT8 blk-128 & FP8 per-row weights (Quant-Once on X + L2-hot on-the-fly W -> MXFP8 + L2 discard). */
bool ink2_dense_prefill_want_mxfp8();

size_t ink2_mxfp8_dense_act_bytes(uint32_t M, uint32_t K);

bool launch_mxfp8_quant_act(const __nv_bfloat16* d_x,
                            uint8_t* d_act_scratch,
                            uint32_t* d_bn_done,
                            uint32_t M, uint32_t K,
                            cudaStream_t stream);

bool launch_int8_dense_prefill_mxfp8_prequant(uint8_t* d_act_scratch,
                                              void* d_w_scratch,
                                              const DenseInt8Weight& w,
                                              __nv_bfloat16* d_y,
                                              uint32_t* d_bn_done,
                                              uint32_t M,
                                              bool discard_x_l2,
                                              bool stream_y_cs,
                                              cudaStream_t stream);

bool launch_int8_dense_prefill_mxfp8(const __nv_bfloat16* d_x,
                                     uint8_t* d_act_scratch,
                                     void* d_w_scratch,
                                     const DenseInt8Weight& w,
                                     __nv_bfloat16* d_y,
                                     uint32_t* d_bn_done,
                                     uint32_t M,
                                     bool discard_x_l2,
                                     bool stream_y_cs,
                                     cudaStream_t stream);

bool launch_fp8_dense_prefill_mxfp8_prequant(uint8_t* d_act_scratch,
                                             void* d_w_scratch,
                                             const DenseFp8Weight& w,
                                             __nv_bfloat16* d_y,
                                             uint32_t* d_bn_done,
                                             uint32_t M,
                                             bool discard_x_l2,
                                             bool stream_y_cs,
                                             cudaStream_t stream);

bool launch_fp8_dense_prefill_mxfp8(const __nv_bfloat16* d_x,
                                    uint8_t* d_act_scratch,
                                    void* d_w_scratch,
                                    const DenseFp8Weight& w,
                                    __nv_bfloat16* d_y,
                                    uint32_t* d_bn_done,
                                    uint32_t M,
                                    bool discard_x_l2,
                                    bool stream_y_cs,
                                    cudaStream_t stream);

static constexpr uint32_t INK2_DENSE_MXFP8_MIN_M      = 256u;
static constexpr uint32_t INK2_DENSE_MXFP8_ATTN_MIN_M = 512u;

static inline bool ink2_prefer_mxfp8_dense_prefill(uint32_t M, uint32_t N, uint32_t K) {
    return M >= INK2_DENSE_MXFP8_MIN_M && ((N & 127u) == 0u) && ((K & 127u) == 0u);
}

/* 8. Empirical GB10 SM121 Direct-TC vs Dequant+cuBLAS Crossover Predicates (Sprint 7B):
 *    - FP8:  Direct SM121 BF16-TC (BN=64, BM=128, LDG.256, 2-stage cp.async) beats dequant+cuBLAS
 *            across M <= 1024 on QKVRSG (1.29x @ M=1024) & O_proj (1.48x @ M=1024), and M <= 256 on K/V (N=1024).
 *    - INT8: Direct SM121 BF16-TC beats dequant+cuBLAS across M <= 1024 on O_proj (1.12x @ M=1024),
 *            M <= 768 on fused QKVRSG (1.34x @ M=512, tie @ M=1024), and M <= 256 on standalone K/V (N=1024). */
static constexpr uint32_t INK2_DENSE_FP8_DIRECT_TC_MAX_M       = 1024u;
static constexpr uint32_t INK2_DENSE_INT8_DIRECT_TC_MAX_M      = 1024u;
static constexpr uint32_t INK2_DENSE_INT8_ATTN_DIRECT_TC_MAX_M = 768u;
static constexpr uint32_t INK2_DENSE_KV_DIRECT_TC_MAX_M        = 256u;

static inline bool ink2_prefer_direct_fp8_tc(uint32_t M, uint32_t N) {
    if (M <= 1u) return false;
    return (N <= 1024u) ? (M <= INK2_DENSE_KV_DIRECT_TC_MAX_M) : (M <= INK2_DENSE_FP8_DIRECT_TC_MAX_M);
}

static inline bool ink2_prefer_direct_int8_tc(uint32_t M, uint32_t N) {
    if (M <= 1u) return false;
    return (N <= 1024u) ? (M <= INK2_DENSE_KV_DIRECT_TC_MAX_M) : (M <= INK2_DENSE_INT8_DIRECT_TC_MAX_M);
}

static inline bool ink2_prefer_direct_fp8_attn_tc(uint32_t M) {
    return M >= 2u && M <= INK2_DENSE_FP8_DIRECT_TC_MAX_M;
}

static inline bool ink2_prefer_direct_int8_attn_tc(uint32_t M) {
    return M >= 2u && M <= INK2_DENSE_INT8_ATTN_DIRECT_TC_MAX_M;
}

/* 9. Zero-DRAM Tiled Online-Argmax Unembed (INT8 blk-128, FP8 E4M3, BF16):
 *    Streams unembed weights ONCE with L2::evict_first, reduces (max_val, argmax_id)
 *    online in registers/SMEM, and writes ONLY INK2_UNEMBED_ARGMAX_PARTS (48 <= 64)
 *    partial pairs per row — 100% drop-in reuse of d_argmax_v [M, 64] / d_argmax_i [M, 64]
 *    with ZERO d_logits DRAM traffic, CUDA-Graph safe, deterministic smaller-ID tie-break. */
static constexpr uint32_t INK2_UNEMBED_ARGMAX_PARTS = 48u;

void launch_int8_unembed_argmax(
    const __nv_bfloat16* d_x,         /* [M, K] BF16 */
    const int8_t*        d_w,         /* [V, K] INT8 */
    const float*         d_scale,     /* [V, K/128] FP32 */
    float*               d_part_val,  /* [M, max_parts] FP32 scratch (max_parts >= 48, reuses d_argmax_v) */
    int32_t*             d_part_idx,  /* [M, max_parts] INT32 scratch (max_parts >= 48, reuses d_argmax_i) */
    int32_t*             d_tok_out,   /* [M] INT32 final argmax token IDs */
    uint32_t             M,
    uint32_t             V,
    uint32_t             K,
    cudaStream_t         stream);

void launch_fp8_unembed_argmax(
    const __nv_bfloat16* d_x,
    const uint8_t*       d_w,
    const float*         d_scale,
    float*               d_part_val,
    int32_t*             d_part_idx,
    int32_t*             d_tok_out,
    uint32_t             M,
    uint32_t             V,
    uint32_t             K,
    cudaStream_t         stream);

void launch_bf16_unembed_argmax(
    const __nv_bfloat16* d_x,
    const __nv_bfloat16* d_w,
    float*               d_part_val,
    int32_t*             d_part_idx,
    int32_t*             d_tok_out,
    uint32_t             M,
    uint32_t             V,
    uint32_t             K,
    cudaStream_t         stream);

} /* namespace ink2 */
} /* namespace sparkles */
