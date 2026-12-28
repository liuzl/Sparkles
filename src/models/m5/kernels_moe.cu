/*
 * SM121 CUDA Kernels for Mistral 5 Shortcut Latent MoE:
 *   - Bit-exact FP32 Router (512 experts, top-10, normalized sigmoid * routed_scale=3.16)
 *     with single-pass K=256 SMEM-tiled multi-token GEMM (TT=1..32, zero gate_w re-reads)
 *     and zero-SMEM warp-register Top-K finalize (0 __syncthreads() for E <= 512).
 *   - T=1 MXFP4 Routed Experts: 8-lane sub-warp zero-idle-lane Up-proj (32/32 lanes active on
 *     latent_dim=768) + Split-R deterministic Down-proj with explicit bank-conflict-free LDS.128
 *     and non-overfetching L2::evict_first 128b streaming loads.
 *   - T=2..32 Active-Expert Deduplicated MXFP4 MoE (100% CUDA Graph safe):
 *     Parallel 256-thread SMEM histogram/prefix-sum/scatter dedup + single-pass SM121 HMMA.16816
 *     Tensor Core Up/Down kernels (M_TILE=64, K_TILE=128, N_TILE=8/16, <= 8.5 KiB SMEM/CTA).
 *   - Non-captured prefill (T >= 16) delegates to kernels_prefill.cu OMMA.SF.16864 / cuBLASLt TC.
 */

#include "m5_common.cuh"
#include "m5_kernels.h"

#include <algorithm>
#include <float.h>
#include <stdint.h>
#include <type_traits>

namespace sparkles {
namespace m5 {

/* Defined in kernels_prefill.cu (token-grouped SM121 HMMA.16816 MXFP4 MoE & cuBLASLt router prefill). */
bool try_launch_m5_routed_experts_mxfp4_prefill_tc(
    const __nv_bfloat16* x_latent,
    const M5ExpertWeights& experts,
    const int32_t* topk_ids,
    const float* topk_weights,
    __nv_bfloat16* out_latent,
    __nv_bfloat16* mid_scratch,
    float* acc_scratch,
    uint32_t T, uint32_t top_k,
    float clamp_val,
    cudaStream_t stream);

bool try_launch_m5_moe_router_prefill_tc(
    const __nv_bfloat16* x_routed,
    const __nv_bfloat16* gate_w_bf16,
    const float* gate_w_fp32,
    const float* e_score_bias,
    int32_t* topk_ids,
    float* topk_weights,
    uint32_t T, uint32_t H, uint32_t E, uint32_t top_k,
    float routed_scale,
    M5RouterBiasSpace bias_space,
    cudaStream_t stream);

namespace {

/* ============================================================================
 * 0. Static Fixed-Size Device Scratch (100% CUDA Graph Safe, 0 cudaMalloc/Leaks)
 * ============================================================================ */

static constexpr uint32_t M5_SPLIT_ROUTER_MAX_T = 64u;
static constexpr uint32_t M5_SPLIT_ROUTER_MAX_E = 1024u;
static constexpr uint32_t M5_SPLIT_ROUTER_MAX_K = 32u;
static constexpr size_t   M5_ROUTER_SMEM_CAP    = 48u * 1024u; /* 48 KiB default dynamic SMEM */

static constexpr uint32_t M5_DEDUP_MAX_T        = 32u;
static constexpr uint32_t M5_DEDUP_MAX_TOPK     = 16u;
static constexpr uint32_t M5_DEDUP_MAX_U        = 320u;
static constexpr uint32_t M5_DEDUP_MAX_E        = 1024u;
static constexpr size_t   M5_DEDUP_SMEM_CAP     = 48u * 1024u; /* 48 KiB default dynamic SMEM */
static constexpr uint32_t M5_T1_DOWN_MAX_LATENT = 2048u;

/* 256 KiB persistent static logits scratch for 48-SM Split-E Router */
__device__ float         g_m5_router_scores[M5_SPLIT_ROUTER_MAX_T * M5_SPLIT_ROUTER_MAX_E];

/* 64 KiB persistent static BF16 partial buffer for deterministic Split-R T=1 MXFP4 Down-Proj */
__device__ __nv_bfloat16 g_m5_t1_down_partials[M5_DEDUP_MAX_TOPK * M5_T1_DOWN_MAX_LATENT];

/* Compact (~6.5 KiB total!) persistent static active-expert tile tables for T=2..32 MXFP4 MoE
 * g_m5_dedup_num[0] = total tiles; g_m5_dedup_num[1] = heavy tiles (legacy 2-bucket path).
 * 3-bucket ranges: bucket 0 = HMMA (cnt>=5), bucket 1 = SIMT multi-tok (cnt=2..4), bucket 2 = SIMT GEMV (cnt==1). */
__device__ uint32_t      g_m5_dedup_num[2];
__device__ uint32_t      g_m5_dedup_b_off[3];
__device__ uint32_t      g_m5_dedup_b_cnt[3];
__device__ uint32_t      g_m5_dedup_tile_e[M5_DEDUP_MAX_U];   /* bit 15 = evict_first, bits 0..14 = expert_id */
__device__ uint32_t      g_m5_dedup_tile_cnt[M5_DEDUP_MAX_U]; /* tokens in tile (1..tile_cap) */
__device__ uint32_t      g_m5_dedup_tile_off[M5_DEDUP_MAX_U]; /* start index in mid_scratch & sorted tok/w */
__device__ uint32_t      g_m5_dedup_sorted_tok[M5_DEDUP_MAX_U];
__device__ float         g_m5_dedup_sorted_w[M5_DEDUP_MAX_U];
__device__ uint32_t      g_m5_dedup_work_ctr[2]; /* Dynamic work-stealing counters [0]=up, [1]=down */

__device__ __forceinline__ uint64_t m5_moe_l2_policy(bool evict_first) {
    unsigned long long pol = 0;
#if SPARKLES_HAS_L2_CACHE_HINT
    if (evict_first) {
        asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    } else {
        asm("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pol));
    }
#else
    (void)evict_first;
#endif
    return (uint64_t)pol;
}

/* SM121 BF16x2 / HMMA.16816 helpers (self-contained in kernels_moe.cu) */
__device__ __forceinline__ uint32_t m5_moe_prmt_b32(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t out;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(out) : "r"(a), "r"(b), "r"(sel));
    return out;
}

__device__ __forceinline__ uint32_t m5_moe_mul_bf16x2(uint32_t a, uint32_t b) {
    uint32_t out;
    asm("mul.bf16x2 %0, %1, %2;" : "=r"(out) : "r"(a), "r"(b));
    return out;
}

__device__ __forceinline__ uint32_t m5_moe_ue8m0_to_bf16x2(uint8_t s) {
    const uint32_t h = (s == 0u) ? 0x0040u : ((s == 255u) ? 0u : ((uint32_t)s << 7));
    return h | (h << 16);
}

__device__ __forceinline__ void m5_moe_transpose_4x4_lanes(
    uint32_t& p0, uint32_t& p1, uint32_t& p2, uint32_t& p3, uint32_t t)
{
    const bool s1 = (t & 1u) != 0u;
    const uint32_t ex0 = __shfl_xor_sync(0xffffffffu, s1 ? p0 : p1, 1);
    const uint32_t ex1 = __shfl_xor_sync(0xffffffffu, s1 ? p2 : p3, 1);
    if (s1) { p0 = ex0; p2 = ex1; } else { p1 = ex0; p3 = ex1; }

    const bool s2 = (t & 2u) != 0u;
    const uint32_t ex2 = __shfl_xor_sync(0xffffffffu, s2 ? p0 : p2, 2);
    const uint32_t ex3 = __shfl_xor_sync(0xffffffffu, s2 ? p1 : p3, 2);
    if (s2) { p0 = ex2; p1 = ex3; } else { p2 = ex2; p3 = ex3; }
}

/* Repack 4 lanes x 16B (128 E2M1 nibbles = 4 MXFP4 blocks) into 4 per-block uint32_t words
 * laid out directly for HMMA.16816 (e2m1x8_to_bf16x2x4_sm121 -> a0_even, a2_even, a0_odd, a2_odd). */
__device__ __forceinline__ void m5_moe_repack_mxfp4_k128(
    const uint4& w, uint32_t t,
    uint32_t& b0, uint32_t& b1, uint32_t& b2, uint32_t& b3)
{
    const uint32_t u0 = m5_moe_prmt_b32(w.x, w.y, 0x5140u);
    const uint32_t u1 = m5_moe_prmt_b32(w.x, w.y, 0x7362u);
    const uint32_t v0 = m5_moe_prmt_b32(w.z, w.w, 0x5140u);
    const uint32_t v1 = m5_moe_prmt_b32(w.z, w.w, 0x7362u);
    b0 = m5_moe_prmt_b32(u0, v0, 0x5410u);
    b1 = m5_moe_prmt_b32(u0, v0, 0x7632u);
    b2 = m5_moe_prmt_b32(u1, v1, 0x5410u);
    b3 = m5_moe_prmt_b32(u1, v1, 0x7632u);
    m5_moe_transpose_4x4_lanes(b0, b1, b2, b3, t);
}

__device__ __forceinline__ uint32_t m5_moe_swiz_x128(uint32_t row, uint32_t c16) {
    return c16 ^ (row & 7u);
}

__device__ __forceinline__ void m5_moe_ldmatrix_x2(
    uint32_t& r0, uint32_t& r1, const void* ptr)
{
    const uint32_t s = (uint32_t)__cvta_generic_to_shared(ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r0), "=r"(r1) : "r"(s));
}

__device__ __forceinline__ void m5_moe_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr)
{
    const uint32_t s = (uint32_t)__cvta_generic_to_shared(ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(s));
}

__device__ __forceinline__ void m5_moe_mma_m16n8k16_bf16_f32(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

/* ============================================================================
 * 1. Bit-Exact FP32 Router Kernels (512 experts -> top-10 sorted ascending)
 *    - 1a: T=1..4 Single-Barrier SMEM Router (k_m5_moe_router_gemv_smem<TT_MAX>):
 *          Loads x[T, H] ONCE into SMEM (1 barrier!), pure LDS.128, m5_ld_evict_first_256b.
 *    - 1b: T=5..32 K-Tiled Router (k_m5_moe_router_gemv_ktile<TT_MAX, K_TILE>):
 *          TT=8, K_TILE=1024 (3 barriers, 1x gate_w read for T<=8);
 *          TT=16, K_TILE=512 (6 barriers, 1x read for T<=16, 2x read for T<=32, 16 KiB SMEM).
 *          Exact 0-ULP bit-parity (identical vi = lane + 32*k accumulation order!).
 *    - 1c: 256-Thread Register-Resident Top-K Finalize (E <= 512: 2 regs/thread, 0 SMEM array!).
 * ============================================================================ */

template <uint32_t TT_MAX>
__global__ void __launch_bounds__(128) k_m5_moe_router_gemv_smem(
    const __nv_bfloat16* __restrict__ x_routed,
    const __nv_bfloat16* __restrict__ gate_w_bf16,
    const float* __restrict__ gate_w_fp32,
    uint32_t T, uint32_t H, uint32_t E)
{
    const uint32_t t_base = blockIdx.y * TT_MAX;
    if (t_base >= T) return;
    const uint32_t t_cnt  = (T - t_base < TT_MAX) ? (T - t_base) : TT_MAX;
    const uint32_t vcols  = H >> 3;

    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t e       = blockIdx.x * 4u + warp_id;
    const uint64_t l2_pol  = m5_moe_l2_policy(gridDim.y == 1u);

    /* Pre-fetch tile 0 of cold router weights BEFORE fenced PDL wait! */
    uint4 w_bf16_pre = make_uint4(0u, 0u, 0u, 0u);
    if (!gate_w_fp32 && e < E && lane < vcols) {
        const uint4* wv_pre = reinterpret_cast<const uint4*>(gate_w_bf16 + (uint64_t)e * H);
        w_bf16_pre = m5_ld_evict_first_128b(wv_pre + lane, l2_pol);
    }

    m5_pdl_wait_fenced((uint32_t)(H == 0xFFFFFFFFu));

    extern __shared__ uint4 s_x_u4[];
    #pragma unroll
    for (uint32_t tt = 0u; tt < TT_MAX; ++tt) {
        if (tt < t_cnt) {
            const uint4* sv = reinterpret_cast<const uint4*>(x_routed + (uint64_t)(t_base + tt) * H);
            uint4*       dv = s_x_u4 + (size_t)tt * vcols;
            for (uint32_t i = threadIdx.x; i < vcols; i += blockDim.x) {
                dv[i] = m5_pdl_ld_u4(sv + i);
            }
        }
    }
    __syncthreads();

    if (e >= E) return;

    float acc[TT_MAX];
    #pragma unroll
    for (uint32_t tt = 0u; tt < TT_MAX; ++tt) acc[tt] = 0.0f;

    if (gate_w_fp32) {
        const float* w_row = gate_w_fp32 + (uint64_t)e * H;
        const bool   w_a32 = (((uintptr_t)w_row & 31u) == 0u);
        for (uint32_t vi = lane; vi < vcols; vi += 32u) {
            uint4 lo{}, hi{};
            const float* wp = w_row + (vi << 3);
            if (w_a32) {
                m5_ld_evict_first_256b(wp, l2_pol, lo, hi);
            } else {
                lo = m5_ld_evict_first_128b(wp, l2_pol);
                hi = m5_ld_evict_first_128b(wp + 4u, l2_pol);
            }
            const float w0 = __uint_as_float(lo.x);
            const float w1 = __uint_as_float(lo.y);
            const float w2 = __uint_as_float(lo.z);
            const float w3 = __uint_as_float(lo.w);
            const float w4 = __uint_as_float(hi.x);
            const float w5 = __uint_as_float(hi.y);
            const float w6 = __uint_as_float(hi.z);
            const float w7 = __uint_as_float(hi.w);

            #pragma unroll
            for (uint32_t tt = 0u; tt < TT_MAX; ++tt) {
                if (tt < t_cnt) {
                    const uint4 x4 = s_x_u4[(size_t)tt * vcols + vi];
                    float a = acc[tt];
                    a = fmaf(bf16x2_lo_f32(x4.x), w0, a);
                    a = fmaf(bf16x2_hi_f32(x4.x), w1, a);
                    a = fmaf(bf16x2_lo_f32(x4.y), w2, a);
                    a = fmaf(bf16x2_hi_f32(x4.y), w3, a);
                    a = fmaf(bf16x2_lo_f32(x4.z), w4, a);
                    a = fmaf(bf16x2_hi_f32(x4.z), w5, a);
                    a = fmaf(bf16x2_lo_f32(x4.w), w6, a);
                    a = fmaf(bf16x2_hi_f32(x4.w), w7, a);
                    acc[tt] = a;
                }
            }
        }
    } else {
        const uint4* wv = reinterpret_cast<const uint4*>(gate_w_bf16 + (uint64_t)e * H);
        if constexpr (TT_MAX == 4u) {
            if (t_cnt == 4u) {
                for (uint32_t vi = lane; vi < vcols; vi += 32u) {
                    const uint4 w4 = (vi == lane) ? w_bf16_pre : m5_ld_evict_first_128b(wv + vi, l2_pol);
                    const float w0 = bf16x2_lo_f32(w4.x), w1 = bf16x2_hi_f32(w4.x);
                    const float w2 = bf16x2_lo_f32(w4.y), w3 = bf16x2_hi_f32(w4.y);
                    const float w4f = bf16x2_lo_f32(w4.z), w5 = bf16x2_hi_f32(w4.z);
                    const float w6 = bf16x2_lo_f32(w4.w), w7 = bf16x2_hi_f32(w4.w);
                    #pragma unroll
                    for (uint32_t tt = 0u; tt < 4u; ++tt) {
                        const uint4 x4 = s_x_u4[(size_t)tt * vcols + vi];
                        float a = acc[tt];
                        a = fmaf(bf16x2_lo_f32(x4.x), w0, a);
                        a = fmaf(bf16x2_hi_f32(x4.x), w1, a);
                        a = fmaf(bf16x2_lo_f32(x4.y), w2, a);
                        a = fmaf(bf16x2_hi_f32(x4.y), w3, a);
                        a = fmaf(bf16x2_lo_f32(x4.z), w4f, a);
                        a = fmaf(bf16x2_hi_f32(x4.z), w5, a);
                        a = fmaf(bf16x2_lo_f32(x4.w), w6, a);
                        a = fmaf(bf16x2_hi_f32(x4.w), w7, a);
                        acc[tt] = a;
                    }
                }
            } else {
                for (uint32_t vi = lane; vi < vcols; vi += 32u) {
                    const uint4 w4 = (vi == lane) ? w_bf16_pre : m5_ld_evict_first_128b(wv + vi, l2_pol);
                    const float w0 = bf16x2_lo_f32(w4.x), w1 = bf16x2_hi_f32(w4.x);
                    const float w2 = bf16x2_lo_f32(w4.y), w3 = bf16x2_hi_f32(w4.y);
                    const float w4f = bf16x2_lo_f32(w4.z), w5 = bf16x2_hi_f32(w4.z);
                    const float w6 = bf16x2_lo_f32(w4.w), w7 = bf16x2_hi_f32(w4.w);
                    #pragma unroll
                    for (uint32_t tt = 0u; tt < 4u; ++tt) {
                        if (tt < t_cnt) {
                            const uint4 x4 = s_x_u4[(size_t)tt * vcols + vi];
                            float a = acc[tt];
                            a = fmaf(bf16x2_lo_f32(x4.x), w0, a);
                            a = fmaf(bf16x2_hi_f32(x4.x), w1, a);
                            a = fmaf(bf16x2_lo_f32(x4.y), w2, a);
                            a = fmaf(bf16x2_hi_f32(x4.y), w3, a);
                            a = fmaf(bf16x2_lo_f32(x4.z), w4f, a);
                            a = fmaf(bf16x2_hi_f32(x4.z), w5, a);
                            a = fmaf(bf16x2_lo_f32(x4.w), w6, a);
                            a = fmaf(bf16x2_hi_f32(x4.w), w7, a);
                            acc[tt] = a;
                        }
                    }
                }
            }
        } else {
            for (uint32_t vi = lane; vi < vcols; vi += 32u) {
                const uint4 w4 = (vi == lane) ? w_bf16_pre : m5_ld_evict_first_128b(wv + vi, l2_pol);
                #pragma unroll
                for (uint32_t tt = 0u; tt < TT_MAX; ++tt) {
                    if (tt < t_cnt) {
                        const uint4 x4 = s_x_u4[(size_t)tt * vcols + vi];
                        acc[tt] = m5_bf16x8_fma_f32(acc[tt], x4, w4);
                    }
                }
            }
        }
    }

    m5_pdl_launch_dependents();

    #pragma unroll
    for (uint32_t tt = 0u; tt < TT_MAX; ++tt) {
        if (tt < t_cnt) {
            const float sum = warp_sum(acc[tt]);
            if (lane == 0u) {
                g_m5_router_scores[(uint64_t)(t_base + tt) * E + e] = sum;
            }
        }
    }
}

template <uint32_t TT_MAX, uint32_t K_TILE>
__global__ void __launch_bounds__(128, 6) k_m5_moe_router_gemv_ktile(
    const __nv_bfloat16* __restrict__ x_routed,
    const __nv_bfloat16* __restrict__ gate_w_bf16,
    const float* __restrict__ gate_w_fp32,
    uint32_t T, uint32_t H, uint32_t E)
{
    static_assert((K_TILE & 255u) == 0u, "K_TILE must be multiple of 256");
    constexpr uint32_t K_U4      = K_TILE >> 3;  /* uint4s per token per K-tile */
    constexpr uint32_t K_STEPS   = K_TILE >> 8;  /* 256-elem steps per K-tile */
    constexpr uint32_t TOTAL_U4  = TT_MAX * K_U4;
    constexpr uint32_t LD_ITERS  = TOTAL_U4 / 128u;

    const uint32_t t_base = blockIdx.y * TT_MAX;
    if (t_base >= T) return;
    const uint32_t t_cnt  = (T - t_base < TT_MAX) ? (T - t_base) : TT_MAX;

    const uint32_t tid     = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane    = tid & 31u;
    const uint32_t e       = blockIdx.x * 4u + warp_id;
    const bool     e_valid = (e < E);

    __shared__ alignas(16) uint4 s_x[TT_MAX][K_U4];

    const uint32_t vcols  = H >> 3;
    const uint64_t l2_pol = m5_moe_l2_policy(gridDim.y == 1u);

    float acc[TT_MAX];
    #pragma unroll
    for (uint32_t tt = 0u; tt < TT_MAX; ++tt) acc[tt] = 0.0f;

    const float* w_f32_row = (gate_w_fp32 && e_valid) ? (gate_w_fp32 + (uint64_t)e * H) : gate_w_fp32;
    const bool   w_a32     = gate_w_fp32 ? (((uintptr_t)w_f32_row & 31u) == 0u) : false;
    const uint4* w_bf_row  = (!gate_w_fp32 && e_valid)
                           ? (reinterpret_cast<const uint4*>(gate_w_bf16) + (uint64_t)e * vcols)
                           : reinterpret_cast<const uint4*>(gate_w_bf16);

    m5_pdl_wait();

    for (uint32_t k0 = 0u; k0 < H; k0 += K_TILE) {
        const uint32_t vi_base = k0 >> 3;
        #pragma unroll
        for (uint32_t it = 0u; it < LD_ITERS; ++it) {
            const uint32_t idx = tid + it * 128u;
            const uint32_t tt  = idx / K_U4;
            const uint32_t c   = idx - tt * K_U4;
            if (tt < t_cnt) {
                const uint4* src = reinterpret_cast<const uint4*>(
                    x_routed + (uint64_t)(t_base + tt) * H) + vi_base + c;
                s_x[tt][c] = m5_pdl_ld_u4(src);
            }
        }
        __syncthreads();

        if (e_valid) {
            if (gate_w_fp32) {
                #pragma unroll
                for (uint32_t ks = 0u; ks < K_STEPS; ++ks) {
                    const uint32_t local_vi = (ks << 5) + lane;
                    const uint32_t vi       = vi_base + local_vi;
                    uint4 lo{}, hi{};
                    const float* wp = w_f32_row + (vi << 3);
                    if (w_a32) {
                        m5_ld_evict_first_256b(wp, l2_pol, lo, hi);
                    } else {
                        lo = m5_ld_evict_first_128b(wp, l2_pol);
                        hi = m5_ld_evict_first_128b(wp + 4u, l2_pol);
                    }
                    const float w0 = __uint_as_float(lo.x);
                    const float w1 = __uint_as_float(lo.y);
                    const float w2 = __uint_as_float(lo.z);
                    const float w3 = __uint_as_float(lo.w);
                    const float w4 = __uint_as_float(hi.x);
                    const float w5 = __uint_as_float(hi.y);
                    const float w6 = __uint_as_float(hi.z);
                    const float w7 = __uint_as_float(hi.w);

                    #pragma unroll
                    for (uint32_t tt = 0u; tt < TT_MAX; ++tt) {
                        if (tt < t_cnt) {
                            const uint4 x4 = s_x[tt][local_vi];
                            float a = acc[tt];
                            a = fmaf(bf16x2_lo_f32(x4.x), w0, a);
                            a = fmaf(bf16x2_hi_f32(x4.x), w1, a);
                            a = fmaf(bf16x2_lo_f32(x4.y), w2, a);
                            a = fmaf(bf16x2_hi_f32(x4.y), w3, a);
                            a = fmaf(bf16x2_lo_f32(x4.z), w4, a);
                            a = fmaf(bf16x2_hi_f32(x4.z), w5, a);
                            a = fmaf(bf16x2_lo_f32(x4.w), w6, a);
                            a = fmaf(bf16x2_hi_f32(x4.w), w7, a);
                            acc[tt] = a;
                        }
                    }
                }
            } else {
                #pragma unroll
                for (uint32_t ks = 0u; ks < K_STEPS; ++ks) {
                    const uint32_t local_vi = (ks << 5) + lane;
                    const uint4    w4       = m5_ld_evict_first_128b(w_bf_row + vi_base + local_vi, l2_pol);
                    #pragma unroll
                    for (uint32_t tt = 0u; tt < TT_MAX; ++tt) {
                        if (tt < t_cnt) {
                            acc[tt] = m5_bf16x8_fma_f32(acc[tt], s_x[tt][local_vi], w4);
                        }
                    }
                }
            }
        }
        if (k0 + K_TILE < H) __syncthreads();
    }

    m5_pdl_launch_dependents();

    if (e_valid) {
        #pragma unroll
        for (uint32_t tt = 0u; tt < TT_MAX; ++tt) {
            if (tt < t_cnt) {
                const float sum = warp_sum(acc[tt]);
                if (lane == 0u) {
                    g_m5_router_scores[(uint64_t)(t_base + tt) * E + e] = sum;
                }
            }
        }
    }
}

template <uint32_t MAX_TT>
__global__ void __launch_bounds__(128) k_m5_moe_router_gemv_split(
    const __nv_bfloat16* __restrict__ x_routed,
    const __nv_bfloat16* __restrict__ gate_w_bf16,
    const float* __restrict__ gate_w_fp32,
    uint32_t T, uint32_t H, uint32_t E,
    bool use_smem)
{
    const uint32_t t_base = blockIdx.y * MAX_TT;
    if (t_base >= T) return;
    const uint32_t t_cnt  = (T - t_base < MAX_TT) ? (T - t_base) : MAX_TT;
    const uint32_t H_pad  = (H + 7u) & ~7u;

    extern __shared__ uint4 s_router_x_u4[];
    __nv_bfloat16* s_x = reinterpret_cast<__nv_bfloat16*>(s_router_x_u4);

    m5_pdl_wait();

    if (use_smem) {
        const bool h_mul8 = ((H & 7u) == 0u);
        const uint32_t vcols = H >> 3;
        const uint32_t stride_u4 = H_pad >> 3;
        #pragma unroll
        for (uint32_t tt = 0u; tt < MAX_TT; ++tt) {
            if (tt < t_cnt) {
                const __nv_bfloat16* x_src = x_routed + (uint64_t)(t_base + tt) * H;
                if (h_mul8 && (((uintptr_t)x_src & 15u) == 0u)) {
                    const uint4* sv = reinterpret_cast<const uint4*>(x_src);
                    uint4*       dv = s_router_x_u4 + (size_t)tt * stride_u4;
                    for (uint32_t i = threadIdx.x; i < vcols; i += blockDim.x) {
                        dv[i] = m5_pdl_ld_u4(sv + i);
                    }
                } else {
                    __nv_bfloat16* dst = s_x + (size_t)tt * H_pad;
                    for (uint32_t i = threadIdx.x; i < H; i += blockDim.x) {
                        dst[i] = m5_pdl_ld_bf16(x_src + i);
                    }
                }
            }
        }
        __syncthreads();
    }

    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t e       = blockIdx.x * 4u + warp_id;
    if (e >= E) return;

    const uint64_t l2_pol    = m5_moe_l2_policy(gridDim.y == 1u);
    const uint32_t vcols     = H >> 3;
    const uint32_t stride_u4 = H_pad >> 3;
    const bool     x_vec_ok  = ((H & 7u) == 0u) &&
                               (use_smem || (((uintptr_t)x_routed & 15u) == 0u));

    float acc[MAX_TT];
    #pragma unroll
    for (uint32_t tt = 0u; tt < MAX_TT; ++tt) acc[tt] = 0.0f;

    if (gate_w_fp32) {
        const float* w_row = gate_w_fp32 + (uint64_t)e * H;
        if (x_vec_ok && (((uintptr_t)w_row & 15u) == 0u)) {
            const bool w_aligned32 = (((uintptr_t)w_row & 31u) == 0u);
            for (uint32_t vi = lane; vi < vcols; vi += 32u) {
                uint4 lo{}, hi{};
                const float* wp = w_row + (vi << 3);
                if (w_aligned32) {
                    m5_ld_evict_first_256b(wp, l2_pol, lo, hi);
                } else {
                    lo = m5_ld_evict_first_128b(wp, l2_pol);
                    hi = m5_ld_evict_first_128b(wp + 4u, l2_pol);
                }
                const float w0 = __uint_as_float(lo.x);
                const float w1 = __uint_as_float(lo.y);
                const float w2 = __uint_as_float(lo.z);
                const float w3 = __uint_as_float(lo.w);
                const float w4 = __uint_as_float(hi.x);
                const float w5 = __uint_as_float(hi.y);
                const float w6 = __uint_as_float(hi.z);
                const float w7 = __uint_as_float(hi.w);

                #pragma unroll
                for (uint32_t tt = 0u; tt < MAX_TT; ++tt) {
                    if (tt < t_cnt) {
                        const uint4 x4 = use_smem
                            ? s_router_x_u4[(size_t)tt * stride_u4 + vi]
                            : m5_pdl_ld_u4(reinterpret_cast<const uint4*>(x_routed + (uint64_t)(t_base + tt) * H) + vi);
                        float a = acc[tt];
                        a = fmaf(bf16x2_lo_f32(x4.x), w0, a);
                        a = fmaf(bf16x2_hi_f32(x4.x), w1, a);
                        a = fmaf(bf16x2_lo_f32(x4.y), w2, a);
                        a = fmaf(bf16x2_hi_f32(x4.y), w3, a);
                        a = fmaf(bf16x2_lo_f32(x4.z), w4, a);
                        a = fmaf(bf16x2_hi_f32(x4.z), w5, a);
                        a = fmaf(bf16x2_lo_f32(x4.w), w6, a);
                        a = fmaf(bf16x2_hi_f32(x4.w), w7, a);
                        acc[tt] = a;
                    }
                }
            }
        } else {
            for (uint32_t c = lane; c < H; c += 32u) {
                const float wv = w_row[c];
                #pragma unroll
                for (uint32_t tt = 0u; tt < MAX_TT; ++tt) {
                    if (tt < t_cnt) {
                        const __nv_bfloat16 xv = use_smem
                            ? s_x[(size_t)tt * H_pad + c]
                            : m5_pdl_ld_bf16(x_routed + (uint64_t)(t_base + tt) * H + c);
                        acc[tt] = fmaf(__bfloat162float(xv), wv, acc[tt]);
                    }
                }
            }
        }
    } else {
        const __nv_bfloat16* w_row = gate_w_bf16 + (uint64_t)e * H;
        if (x_vec_ok && (((uintptr_t)w_row & 15u) == 0u)) {
            const uint4* wv = reinterpret_cast<const uint4*>(w_row);
            for (uint32_t vi = lane; vi < vcols; vi += 32u) {
                const uint4 w4 = m5_ld_evict_first_128b(wv + vi, l2_pol);
                #pragma unroll
                for (uint32_t tt = 0u; tt < MAX_TT; ++tt) {
                    if (tt < t_cnt) {
                        const uint4 x4 = use_smem
                            ? s_router_x_u4[(size_t)tt * stride_u4 + vi]
                            : m5_pdl_ld_u4(reinterpret_cast<const uint4*>(x_routed + (uint64_t)(t_base + tt) * H) + vi);
                        acc[tt] = m5_bf16x8_fma_f32(acc[tt], x4, w4);
                    }
                }
            }
        } else {
            for (uint32_t c = lane; c < H; c += 32u) {
                const float wv = __bfloat162float(w_row[c]);
                #pragma unroll
                for (uint32_t tt = 0u; tt < MAX_TT; ++tt) {
                    if (tt < t_cnt) {
                        const __nv_bfloat16 xv = use_smem
                            ? s_x[(size_t)tt * H_pad + c]
                            : m5_pdl_ld_bf16(x_routed + (uint64_t)(t_base + tt) * H + c);
                        acc[tt] = fmaf(__bfloat162float(xv), wv, acc[tt]);
                    }
                }
            }
        }
    }

    m5_pdl_launch_dependents();

    #pragma unroll
    for (uint32_t tt = 0u; tt < MAX_TT; ++tt) {
        if (tt < t_cnt) {
            const float sum = warp_sum(acc[tt]);
            if (lane == 0u) {
                g_m5_router_scores[(uint64_t)(t_base + tt) * E + e] = sum;
            }
        }
    }
}

/* Single-pass SM121 HMMA.16816 BF16->FP32 Router GEMM (1x gate_w read for ALL T <= 32!):
 *   - M_TILE = 16 experts/CTA, K_TILE = 128 (half the barriers!), N_CAP in {8, 16, 32},
 *     Split-K across gridDim.y (1..4) so E=512 launches 32*4 = 128 CTAs across all 48 GB10 SMs!
 *   - Double-buffered cp.async (L2::evict_first on gate_w, ca on x_routed), XOR-swizzled ldmatrix,
 *     ONLY 4 FP32 accumulator regs/thread (REG <= 56, <= 24 KiB SMEM).
 *   - Zero atomicAdd: writes deterministic Split-K slices into g_m5_router_scores for fused Top-K! */
template <uint32_t N_CAP>
__global__ void __launch_bounds__(128, 6) k_m5_moe_router_hmma_bf16(
    const __nv_bfloat16* __restrict__ x_routed,
    const __nv_bfloat16* __restrict__ gate_w_bf16,
    uint32_t T, uint32_t H, uint32_t E)
{
    static_assert(N_CAP == 8u || N_CAP == 16u || N_CAP == 32u, "N_CAP must be 8, 16, or 32");
    constexpr uint32_t N_WARPS_N = N_CAP >> 3;        /* 1, 2, or 4 warps along N */
    constexpr uint32_t N_WARPS_K = 4u / N_WARPS_N;    /* 4, 2, or 1 warps splitting K_TILE=128 */
    constexpr uint32_t K_STEPS_W = 8u / N_WARPS_K;    /* 2, 4, or 8 k16 MMA steps per warp per tile */
    constexpr uint32_t X_ITERS   = (N_CAP * 16u) / 128u; /* 1, 2, or 4 */

    const uint32_t m0      = blockIdx.x * 16u;
    if (m0 >= E) return;

    const uint32_t sk      = blockIdx.y;
    const uint32_t split_k = gridDim.y;
    const uint32_t n_kt_tot = H >> 7; /* H / 128 */
    const uint32_t kt_per   = n_kt_tot / split_k;
    const uint32_t kt_beg   = sk * kt_per;
    const uint32_t kt_end   = (sk + 1u == split_k) ? n_kt_tot : (kt_beg + kt_per);
    const uint32_t n_kt     = kt_end - kt_beg;
    if (n_kt == 0u) return;

    const uint32_t tid     = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane    = tid & 31u;
    const uint32_t g       = lane >> 2;
    const uint32_t t       = lane & 3u;

    const uint32_t wn      = warp_id & (N_WARPS_N - 1u);
    const uint32_t wk      = warp_id >> ((N_WARPS_N == 1u) ? 0u : ((N_WARPS_N == 2u) ? 1u : 2u));

    __shared__ union {
        struct {
            alignas(16) uint4 s_w[2][16][16];
            alignas(16) uint4 s_x[2][N_CAP][16];
        } pipe;
        alignas(16) float s_red[N_WARPS_K][16][N_CAP];
    } sm;

    const uint64_t l2_pol = l2_evict_first_policy();

    auto issue_w = [&](uint32_t st, uint32_t kt) {
        const uint32_t k0 = kt << 7;
        /* Load W[m0..m0+15, k0..k0+127]: 256 uint4s -> 2 cp.async per thread! */
        #pragma unroll
        for (uint32_t it = 0u; it < 2u; ++it) {
            const uint32_t idx = tid + it * 128u;
            const uint32_t wr  = idx >> 4;
            const uint32_t wc  = idx & 15u;
            const uint32_t ge  = m0 + wr;
            const bool     vw  = (ge < E);
            cp_async_cg_16_hint(
                &sm.pipe.s_w[st][wr][m5_moe_swiz_x128(wr, wc)],
                vw ? (gate_w_bf16 + (uint64_t)ge * H + k0 + (wc << 3)) : gate_w_bf16,
                vw ? 16 : 0, l2_pol);
        }
    };

    auto issue_x = [&](uint32_t st, uint32_t kt) {
        const uint32_t k0 = kt << 7;
        /* Load X[0..N_CAP-1, k0..k0+127] */
        #pragma unroll
        for (uint32_t it = 0u; it < X_ITERS; ++it) {
            const uint32_t idx = tid + it * 128u;
            const uint32_t xr  = idx >> 4;
            const uint32_t xc  = idx & 15u;
            const bool     vx  = (xr < T);
            cp_async_ca_16(
                &sm.pipe.s_x[st][xr][m5_moe_swiz_x128(xr, xc)],
                vx ? (x_routed + (uint64_t)xr * H + k0 + (xc << 3)) : x_routed,
                vx ? 16 : 0);
        }
    };

    auto issue_tile = [&](uint32_t st, uint32_t kt) {
        issue_w(st, kt);
        issue_x(st, kt);
        cp_async_commit();
    };

    /* Pre-issue tile 0 weight cp.async BEFORE m5_pdl_wait() to hide DRAM latency behind producer tail! */
    issue_w(0u, kt_beg);
    m5_pdl_wait();
    issue_x(0u, kt_beg);
    cp_async_commit();

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    const uint32_t a_row = lane & 15u;
    const uint32_t a_c   = lane >> 4;
    const uint32_t b_tok = wn * 8u + (lane & 7u);
    const uint32_t b_c   = (lane >> 3) & 1u;

    for (uint32_t step = 0u; step < n_kt; ++step) {
        const uint32_t st = step & 1u;
        cp_async_wait_all();
        __syncthreads();
        if (step + 1u < n_kt) {
            issue_tile(st ^ 1u, kt_beg + step + 1u);
        }

        #pragma unroll
        for (uint32_t ks = 0u; ks < K_STEPS_W; ++ks) {
            const uint32_t k_sub = (wk * K_STEPS_W + ks) * 2u; /* uint4 offset: 0..14 */
            uint32_t a0, a1, a2, a3, b0, b1;
            m5_moe_ldmatrix_x4(a0, a1, a2, a3,
                               &sm.pipe.s_w[st][a_row][m5_moe_swiz_x128(a_row, k_sub + a_c)]);
            m5_moe_ldmatrix_x2(b0, b1,
                               &sm.pipe.s_x[st][b_tok][m5_moe_swiz_x128(b_tok, k_sub + b_c)]);
            m5_moe_mma_m16n8k16_bf16_f32(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        }
    }

    const uint64_t slice_off = (uint64_t)sk * (uint64_t)T * E;

    m5_pdl_launch_dependents();

    if constexpr (N_WARPS_K == 1u) {
        const uint32_t e0  = m0 + g;
        const uint32_t e1  = e0 + 8u;
        const uint32_t ta  = wn * 8u + t * 2u;
        const uint32_t tb  = ta + 1u;
        if (e0 < E) {
            if (ta < T) g_m5_router_scores[slice_off + (uint64_t)ta * E + e0] = d0;
            if (tb < T) g_m5_router_scores[slice_off + (uint64_t)tb * E + e0] = d1;
        }
        if (e1 < E) {
            if (ta < T) g_m5_router_scores[slice_off + (uint64_t)ta * E + e1] = d2;
            if (tb < T) g_m5_router_scores[slice_off + (uint64_t)tb * E + e1] = d3;
        }
    } else {
        __syncthreads();
        const uint32_t lr0 = g;
        const uint32_t lr1 = g + 8u;
        const uint32_t ta  = wn * 8u + t * 2u;
        const uint32_t tb  = ta + 1u;
        sm.s_red[wk][lr0][ta] = d0;
        sm.s_red[wk][lr0][tb] = d1;
        sm.s_red[wk][lr1][ta] = d2;
        sm.s_red[wk][lr1][tb] = d3;
        __syncthreads();

        const uint32_t total_out = 16u * N_CAP;
        for (uint32_t idx = tid; idx < total_out; idx += 128u) {
            const uint32_t lr = idx / N_CAP;
            const uint32_t tn = idx - lr * N_CAP;
            const uint32_t ge = m0 + lr;
            if (ge < E && tn < T) {
                float sum = 0.0f;
                #pragma unroll
                for (uint32_t k = 0u; k < N_WARPS_K; ++k) sum += sm.s_red[k][lr][tn];
                g_m5_router_scores[slice_off + (uint64_t)tn * E + ge] = sum;
            }
        }
    }
}

/* 128-Thread (4-Warp) Parallel-Epilogue Top-K Finalize for T <= 4, E <= 512:
 *   - 4 experts/thread via 1 coalesced float4 LDG.128 (4x faster sigmoid than 1-warp on T=1..4!),
 *   - Parallel warp-0 dev_softplus, expf, 0-ULP bit-exact w_sum, and O(top_k) rank sort! */
template <uint32_t SPLIT_K>
__global__ void __launch_bounds__(128) k_m5_moe_router_topk_finalize_128(
    const float* __restrict__ e_score_bias,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    uint32_t T, uint32_t E, uint32_t top_k,
    float routed_scale,
    uint32_t bias_space)
{
    const uint32_t t = blockIdx.x;
    if (t >= T) return;

    const uint32_t tid    = threadIdx.x;
    const uint32_t wid    = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint64_t stride = (uint64_t)T * E;
    const float*   row0   = g_m5_router_scores + (uint64_t)t * E;

    float s0 = -FLT_MAX, s1 = -FLT_MAX, s2 = -FLT_MAX, s3 = -FLT_MAX;
    const bool vec4_ok = ((E & 3u) == 0u) &&
                         (((uintptr_t)row0 & 15u) == 0u) &&
                         ((stride & 3u) == 0u) &&
                         (!e_score_bias || (((uintptr_t)e_score_bias & 15u) == 0u));

    if (vec4_ok) {
        const uint32_t e4 = E >> 2;
        const float4*  b_v4 = reinterpret_cast<const float4*>(e_score_bias);
        const float4   bv   = (tid < e4 && b_v4) ? b_v4[tid] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        m5_pdl_wait_fenced((uint32_t)(E == 0xFFFFFFFFu));
        if (tid < e4) {
            const float4*  r0_v4 = reinterpret_cast<const float4*>(row0);
            const uint64_t s4    = stride >> 2;
            float4 a = m5_pdl_ld_f4(r0_v4 + tid);
            if constexpr (SPLIT_K >= 2u) {
                const float4 a1 = m5_pdl_ld_f4(r0_v4 + s4 + tid);
                a.x += a1.x; a.y += a1.y; a.z += a1.z; a.w += a1.w;
            }
            if constexpr (SPLIT_K >= 3u) {
                const float4 a2 = m5_pdl_ld_f4(r0_v4 + 2ull * s4 + tid);
                a.x += a2.x; a.y += a2.y; a.z += a2.z; a.w += a2.w;
            }
            if constexpr (SPLIT_K >= 4u) {
                const float4 a3 = m5_pdl_ld_f4(r0_v4 + 3ull * s4 + tid);
                a.x += a3.x; a.y += a3.y; a.z += a3.z; a.w += a3.w;
            }
            if (bias_space == (uint32_t)M5_ROUTER_BIAS_LOGIT) {
                s0 = a.x + bv.x; s1 = a.y + bv.y; s2 = a.z + bv.z; s3 = a.w + bv.w;
            } else {
                s0 = fast_sigmoid_f32(a.x) + bv.x;
                s1 = fast_sigmoid_f32(a.y) + bv.y;
                s2 = fast_sigmoid_f32(a.z) + bv.z;
                s3 = fast_sigmoid_f32(a.w) + bv.w;
            }
        }
    } else {
        m5_pdl_wait();
        auto load_one = [&](uint32_t e) -> float {
            if (e >= E) return -FLT_MAX;
            float acc = m5_pdl_ld_f32(row0 + e);
            if constexpr (SPLIT_K >= 2u) acc += m5_pdl_ld_f32(row0 + stride + e);
            if constexpr (SPLIT_K >= 3u) acc += m5_pdl_ld_f32(row0 + 2ull * stride + e);
            if constexpr (SPLIT_K >= 4u) acc += m5_pdl_ld_f32(row0 + 3ull * stride + e);
            const float bias = e_score_bias ? e_score_bias[e] : 0.0f;
            return (bias_space == (uint32_t)M5_ROUTER_BIAS_LOGIT) ? (acc + bias) : (fast_sigmoid_f32(acc) + bias);
        };
        const uint32_t base_e = tid << 2;
        s0 = load_one(base_e + 0u);
        s1 = load_one(base_e + 1u);
        s2 = load_one(base_e + 2u);
        s3 = load_one(base_e + 3u);
    }

    __shared__ float   s_val[2][4];
    __shared__ int32_t s_idx[2][4];

    const int32_t e0 = (int32_t)(tid << 2);
    int32_t my_e = 0;

    for (uint32_t r = 0u; r < top_k; ++r) {
        float   best_v = s0;
        int32_t best_e = (s0 > -FLT_MAX) ? (e0 + 0) : 0x7fffffff;
        if (s1 > best_v) { best_v = s1; best_e = e0 + 1; }
        if (s2 > best_v) { best_v = s2; best_e = e0 + 2; }
        if (s3 > best_v) { best_v = s3; best_e = e0 + 3; }

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float   ov = __shfl_xor_sync(0xffffffffu, best_v, off);
            const int32_t oe = __shfl_xor_sync(0xffffffffu, best_e, off);
            if (ov > best_v || (ov == best_v && oe < best_e)) {
                best_v = ov;
                best_e = oe;
            }
        }

        const uint32_t buf = r & 1u;
        if (lane == 0u) {
            s_val[buf][wid] = best_v;
            s_idx[buf][wid] = best_e;
        }
        __syncthreads();

        float   wv = s_val[buf][0];
        int32_t we = s_idx[buf][0];
        #pragma unroll
        for (uint32_t w = 1u; w < 4u; ++w) {
            const float   cv = s_val[buf][w];
            const int32_t ce = s_idx[buf][w];
            if (cv > wv || (cv == wv && ce < we)) {
                wv = cv;
                we = ce;
            }
        }
        if (we == 0x7fffffff) we = 0;

        if (((uint32_t)we >> 2) == tid) {
            const uint32_t j = (uint32_t)we & 3u;
            if      (j == 0u) s0 = -FLT_MAX;
            else if (j == 1u) s1 = -FLT_MAX;
            else if (j == 2u) s2 = -FLT_MAX;
            else              s3 = -FLT_MAX;
        }
        if (wid == 0u && lane == r) my_e = we;
    }

    m5_pdl_launch_dependents();

    if (wid == 0u) {
        float my_ls = -FLT_MAX;
        if (lane < top_k) {
            float acc = m5_pdl_ld_f32(row0 + my_e);
            if constexpr (SPLIT_K >= 2u) acc += m5_pdl_ld_f32(row0 + stride + my_e);
            if constexpr (SPLIT_K >= 3u) acc += m5_pdl_ld_f32(row0 + 2ull * stride + my_e);
            if constexpr (SPLIT_K >= 4u) acc += m5_pdl_ld_f32(row0 + 3ull * stride + my_e);
            my_ls = -dev_softplus(-acc);
        }
        float max_ls = my_ls;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            max_ls = fmaxf(max_ls, __shfl_xor_sync(0xffffffffu, max_ls, off));
        }
        const float my_p = (lane < top_k) ? expf(my_ls - max_ls) : 0.0f;
        float w_sum = 0.0f;
        for (uint32_t r = 0u; r < top_k; ++r) {
            w_sum += __shfl_sync(0xffffffffu, my_p, r);
        }
        const float my_w = my_p * (routed_scale * fast_rcp_f32(w_sum + 1.0e-20f));
        uint32_t rank = 0u;
        for (uint32_t r = 0u; r < top_k; ++r) {
            const int32_t oe = __shfl_sync(0xffffffffu, my_e, r);
            if (oe < my_e || (oe == my_e && r < lane)) ++rank;
        }
        if (lane < top_k) {
            topk_ids[(uint64_t)t * top_k + rank]     = my_e;
            topk_weights[(uint64_t)t * top_k + rank] = my_w;
        }
    }
}

/* 1-Warp (32-Thread) Zero-Barrier Register-Resident Top-K Finalize for E <= 512:
 *   - 16 experts/lane via 4 coalesced float4 LDG.128 per Split-K slice, ZERO __syncthreads(), ZERO SMEM!
 *   - Lazy single-lane rescan (31/32 lanes skip inner rescan), 10x parallel dev_softplus & expf,
 *     0-ULP bit-exact sequential w_sum, and parallel O(top_k) warp rank-sort directly to output! */
template <uint32_t SPLIT_K>
__global__ void __launch_bounds__(32) k_m5_moe_router_topk_finalize_warp32(
    const float* __restrict__ e_score_bias,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    uint32_t T, uint32_t E, uint32_t top_k,
    float routed_scale,
    uint32_t bias_space)
{
    const uint32_t t = blockIdx.x;
    if (t >= T) return;

    const uint32_t lane   = threadIdx.x;
    const uint64_t stride = (uint64_t)T * E;
    const float*   row0   = g_m5_router_scores + (uint64_t)t * E;

    float   s[16];
    float   local_v = -FLT_MAX;
    int32_t local_e = 0x7fffffff;

    const bool vec4_ok = ((E & 3u) == 0u) &&
                         (((uintptr_t)row0 & 15u) == 0u) &&
                         ((stride & 3u) == 0u) &&
                         (!e_score_bias || (((uintptr_t)e_score_bias & 15u) == 0u));

    if (vec4_ok) {
        const float4*  r0_v4 = reinterpret_cast<const float4*>(row0);
        const float4*  b_v4  = reinterpret_cast<const float4*>(e_score_bias);
        const uint64_t s4    = stride >> 2;
        const uint32_t e4    = E >> 2;

        float4 bv_pre[4];
        #pragma unroll
        for (uint32_t c = 0u; c < 4u; ++c) {
            const uint32_t idx4 = (c << 5) + lane;
            bv_pre[c] = (idx4 < e4 && b_v4) ? b_v4[idx4] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        m5_pdl_wait_fenced((uint32_t)(E == 0xFFFFFFFFu));

        #pragma unroll
        for (uint32_t c = 0u; c < 4u; ++c) {
            const uint32_t idx4 = (c << 5) + lane;
            float v0 = -FLT_MAX, v1 = -FLT_MAX, v2 = -FLT_MAX, v3 = -FLT_MAX;
            if (idx4 < e4) {
                float4 a = m5_pdl_ld_f4(r0_v4 + idx4);
                if constexpr (SPLIT_K >= 2u) {
                    const float4 a1 = m5_pdl_ld_f4(r0_v4 + s4 + idx4);
                    a.x += a1.x; a.y += a1.y; a.z += a1.z; a.w += a1.w;
                }
                if constexpr (SPLIT_K >= 3u) {
                    const float4 a2 = m5_pdl_ld_f4(r0_v4 + 2ull * s4 + idx4);
                    a.x += a2.x; a.y += a2.y; a.z += a2.z; a.w += a2.w;
                }
                if constexpr (SPLIT_K >= 4u) {
                    const float4 a3 = m5_pdl_ld_f4(r0_v4 + 3ull * s4 + idx4);
                    a.x += a3.x; a.y += a3.y; a.z += a3.z; a.w += a3.w;
                }
                const float4 bv = bv_pre[c];
                if (bias_space == (uint32_t)M5_ROUTER_BIAS_LOGIT) {
                    v0 = a.x + bv.x; v1 = a.y + bv.y; v2 = a.z + bv.z; v3 = a.w + bv.w;
                } else {
                    v0 = fast_sigmoid_f32(a.x) + bv.x;
                    v1 = fast_sigmoid_f32(a.y) + bv.y;
                    v2 = fast_sigmoid_f32(a.z) + bv.z;
                    v3 = fast_sigmoid_f32(a.w) + bv.w;
                }
            }
            s[(c << 2) + 0u] = v0;
            s[(c << 2) + 1u] = v1;
            s[(c << 2) + 2u] = v2;
            s[(c << 2) + 3u] = v3;
            const int32_t eb = (int32_t)(idx4 << 2);
            if (v0 > local_v) { local_v = v0; local_e = eb + 0; }
            if (v1 > local_v) { local_v = v1; local_e = eb + 1; }
            if (v2 > local_v) { local_v = v2; local_e = eb + 2; }
            if (v3 > local_v) { local_v = v3; local_e = eb + 3; }
        }
    } else {
        m5_pdl_wait();
        auto load_one = [&](uint32_t e) -> float {
            if (e >= E) return -FLT_MAX;
            float acc = m5_pdl_ld_f32(row0 + e);
            if constexpr (SPLIT_K >= 2u) acc += m5_pdl_ld_f32(row0 + stride + e);
            if constexpr (SPLIT_K >= 3u) acc += m5_pdl_ld_f32(row0 + 2ull * stride + e);
            if constexpr (SPLIT_K >= 4u) acc += m5_pdl_ld_f32(row0 + 3ull * stride + e);
            const float bias = e_score_bias ? e_score_bias[e] : 0.0f;
            return (bias_space == (uint32_t)M5_ROUTER_BIAS_LOGIT) ? (acc + bias) : (fast_sigmoid_f32(acc) + bias);
        };
        #pragma unroll
        for (uint32_t c = 0u; c < 4u; ++c) {
            const uint32_t base_e = ((c << 5) + lane) << 2;
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const float sv = load_one(base_e + j);
                s[(c << 2) + j] = sv;
                if (sv > local_v) { local_v = sv; local_e = (int32_t)(base_e + j); }
            }
        }
    }

    int32_t my_e = 0;
    for (uint32_t r = 0u; r < top_k; ++r) {
        float   bv = local_v;
        int32_t be = local_e;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float   ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const int32_t oe = __shfl_xor_sync(0xffffffffu, be, off);
            if (ov > bv || (ov == bv && oe < be)) {
                bv = ov;
                be = oe;
            }
        }
        if (be == 0x7fffffff) be = 0;
        if (lane == r) my_e = be;

        if (local_e == be) {
            const uint32_t c = (uint32_t)be >> 7;
            const uint32_t j = (uint32_t)be & 3u;
            s[(c << 2) + j] = -FLT_MAX;
            local_v = -FLT_MAX;
            local_e = 0x7fffffff;
            #pragma unroll
            for (uint32_t cc = 0u; cc < 4u; ++cc) {
                const int32_t eb = (int32_t)(((cc << 5) + lane) << 2);
                #pragma unroll
                for (uint32_t jj = 0u; jj < 4u; ++jj) {
                    const float sv = s[(cc << 2) + jj];
                    if (sv > local_v) { local_v = sv; local_e = eb + (int32_t)jj; }
                }
            }
        }
    }

    m5_pdl_launch_dependents();

    float my_ls = -FLT_MAX;
    if (lane < top_k) {
        float acc = m5_pdl_ld_f32(row0 + my_e);
        if constexpr (SPLIT_K >= 2u) acc += m5_pdl_ld_f32(row0 + stride + my_e);
        if constexpr (SPLIT_K >= 3u) acc += m5_pdl_ld_f32(row0 + 2ull * stride + my_e);
        if constexpr (SPLIT_K >= 4u) acc += m5_pdl_ld_f32(row0 + 3ull * stride + my_e);
        my_ls = -dev_softplus(-acc);
    }

    float max_ls = my_ls;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        max_ls = fmaxf(max_ls, __shfl_xor_sync(0xffffffffu, max_ls, off));
    }

    const float my_p = (lane < top_k) ? expf(my_ls - max_ls) : 0.0f;
    float w_sum = 0.0f;
    for (uint32_t r = 0u; r < top_k; ++r) {
        w_sum += __shfl_sync(0xffffffffu, my_p, r);
    }
    const float my_w = my_p * (routed_scale * fast_rcp_f32(w_sum + 1.0e-20f));

    uint32_t rank = 0u;
    for (uint32_t r = 0u; r < top_k; ++r) {
        const int32_t oe = __shfl_sync(0xffffffffu, my_e, r);
        if (oe < my_e || (oe == my_e && r < lane)) ++rank;
    }

    if (lane < top_k) {
        topk_ids[(uint64_t)t * top_k + rank]     = my_e;
        topk_weights[(uint64_t)t * top_k + rank] = my_w;
    }
}

/* 1-Warp-Per-Token SMEM Top-K Finalize for 512 < E <= 1024 (zero __syncthreads()). */
__global__ void __launch_bounds__(32) k_m5_moe_router_topk_finalize(
    const float* __restrict__ e_score_bias,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    uint32_t T, uint32_t E, uint32_t top_k,
    float routed_scale,
    uint32_t bias_space)
{
    const uint32_t t = blockIdx.x;
    if (t >= T) return;

    const float* row = g_m5_router_scores + (uint64_t)t * E;

    extern __shared__ float s_select[]; /* [E] */
    __shared__ int32_t s_out_id[M5_SPLIT_ROUTER_MAX_K];
    __shared__ float   s_out_wt[M5_SPLIT_ROUTER_MAX_K];

    const uint32_t lane = threadIdx.x;

    m5_pdl_wait();

    for (uint32_t e = lane; e < E; e += 32u) {
        const float acc  = m5_pdl_ld_f32(row + e);
        const float sig  = fast_sigmoid_f32(acc);
        const float bias = e_score_bias ? e_score_bias[e] : 0.0f;
        s_select[e] = (bias_space == (uint32_t)M5_ROUTER_BIAS_LOGIT) ? (acc + bias) : (sig + bias);
    }
    __syncwarp();

    for (uint32_t r = 0u; r < top_k; ++r) {
        float   best_v = -FLT_MAX;
        int32_t best_e = 0x7fffffff;
        for (uint32_t e = lane; e < E; e += 32u) {
            const float sv = s_select[e];
            if (sv > best_v || (sv > -FLT_MAX && sv == best_v && (int32_t)e < best_e)) {
                best_v = sv;
                best_e = (int32_t)e;
            }
        }

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float   ov = __shfl_xor_sync(0xffffffffu, best_v, off);
            const int32_t oe = __shfl_xor_sync(0xffffffffu, best_e, off);
            if (ov > best_v || (ov == best_v && oe < best_e)) {
                best_v = ov;
                best_e = oe;
            }
        }

        if (lane == 0u) {
            const int32_t we = (best_e == 0x7fffffff) ? 0 : best_e;
            s_select[we] = -FLT_MAX;
            s_out_id[r]  = we;
            s_out_wt[r]  = -dev_softplus(-m5_pdl_ld_f32(row + we));
        }
        __syncwarp();
    }

    m5_pdl_launch_dependents();

    if (lane == 0u) {
        float max_ls = -FLT_MAX;
        for (uint32_t r = 0u; r < top_k; ++r) {
            if (s_out_wt[r] > max_ls) max_ls = s_out_wt[r];
        }

        float w_sum = 0.0f;
        for (uint32_t r = 0u; r < top_k; ++r) {
            const float p = expf(s_out_wt[r] - max_ls);
            s_out_wt[r] = p;
            w_sum += p;
        }
        const float norm = routed_scale * fast_rcp_f32(w_sum + 1.0e-20f);
        for (uint32_t r = 0u; r < top_k; ++r) {
            s_out_wt[r] *= norm;
        }

        for (uint32_t i = 1u; i < top_k; ++i) {
            const int32_t kid = s_out_id[i];
            const float   kwt = s_out_wt[i];
            int32_t j = (int32_t)i - 1;
            while (j >= 0 && s_out_id[j] > kid) {
                s_out_id[j + 1] = s_out_id[j];
                s_out_wt[j + 1] = s_out_wt[j];
                --j;
            }
            s_out_id[j + 1] = kid;
            s_out_wt[j + 1] = kwt;
        }

        int32_t* out_id = topk_ids     + (uint64_t)t * top_k;
        float*   out_wt = topk_weights + (uint64_t)t * top_k;
        for (uint32_t r = 0u; r < top_k; ++r) {
            out_id[r] = s_out_id[r];
            out_wt[r] = s_out_wt[r];
        }
    }
}

__global__ void __launch_bounds__(256) k_m5_moe_router(
    const __nv_bfloat16* __restrict__ x_routed,
    const __nv_bfloat16* __restrict__ gate_w_bf16,
    const float* __restrict__ gate_w_fp32,
    const float* __restrict__ e_score_bias,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    uint32_t T, uint32_t H, uint32_t E, uint32_t top_k,
    float routed_scale,
    uint32_t bias_space)
{
    const uint32_t t = blockIdx.x;
    if (t >= T) return;

    const __nv_bfloat16* x_row = x_routed + (uint64_t)t * H;

    extern __shared__ float smem[];
    float* s_logits = smem;      /* [E] */
    float* s_select = smem + E;  /* [E] */

    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t nwarps  = blockDim.x >> 5;

    const bool x_aligned16 = ((H & 7u) == 0u) && (((uintptr_t)x_row & 15u) == 0u);
    const uint32_t vcols   = H >> 3;

    m5_pdl_wait();

    for (uint32_t e = warp_id; e < E; e += nwarps) {
        float acc = 0.0f;
        if (gate_w_fp32) {
            const float* w_row = gate_w_fp32 + (uint64_t)e * H;
            if (x_aligned16 && (((uintptr_t)w_row & 15u) == 0u)) {
                const uint4*  xv = reinterpret_cast<const uint4*>(x_row);
                const float4* wv = reinterpret_cast<const float4*>(w_row);
                for (uint32_t vi = lane; vi < vcols; vi += 32u) {
                    const uint4  x4 = m5_pdl_ld_u4(xv + vi);
                    const float4 w0 = wv[vi * 2u];
                    const float4 w1 = wv[vi * 2u + 1u];
                    acc = fmaf(bf16x2_lo_f32(x4.x), w0.x, acc);
                    acc = fmaf(bf16x2_hi_f32(x4.x), w0.y, acc);
                    acc = fmaf(bf16x2_lo_f32(x4.y), w0.z, acc);
                    acc = fmaf(bf16x2_hi_f32(x4.y), w0.w, acc);
                    acc = fmaf(bf16x2_lo_f32(x4.z), w1.x, acc);
                    acc = fmaf(bf16x2_hi_f32(x4.z), w1.y, acc);
                    acc = fmaf(bf16x2_lo_f32(x4.w), w1.z, acc);
                    acc = fmaf(bf16x2_hi_f32(x4.w), w1.w, acc);
                }
            } else {
                for (uint32_t c = lane; c < H; c += 32u) {
                    acc = fmaf(__bfloat162float(m5_pdl_ld_bf16(x_row + c)), w_row[c], acc);
                }
            }
        } else {
            const __nv_bfloat16* w_row = gate_w_bf16 + (uint64_t)e * H;
            if (x_aligned16 && (((uintptr_t)w_row & 15u) == 0u)) {
                const uint4* xv = reinterpret_cast<const uint4*>(x_row);
                const uint4* wv = reinterpret_cast<const uint4*>(w_row);
                for (uint32_t vi = lane; vi < vcols; vi += 32u) {
                    acc = m5_bf16x8_fma_f32(acc, m5_pdl_ld_u4(xv + vi), ld_cs_u4(wv + vi));
                }
            } else {
                for (uint32_t c = lane; c < H; c += 32u) {
                    acc = fmaf(__bfloat162float(m5_pdl_ld_bf16(x_row + c)), __bfloat162float(w_row[c]), acc);
                }
            }
        }
        acc = warp_sum(acc);
        if (lane == 0u) {
            const float sig  = fast_sigmoid_f32(acc);
            const float bias = e_score_bias ? e_score_bias[e] : 0.0f;
            s_logits[e] = acc;
            if (bias_space == (uint32_t)M5_ROUTER_BIAS_LOGIT) {
                s_select[e] = acc + bias;
            } else {
                s_select[e] = sig + bias;
            }
        }
    }
    __syncthreads();
    m5_pdl_launch_dependents();

    if (threadIdx.x == 0u) {
        int32_t* out_id = topk_ids     + (uint64_t)t * top_k;
        float*   out_wt = topk_weights + (uint64_t)t * top_k;

        float max_ls = -FLT_MAX;
        for (uint32_t r = 0u; r < top_k; ++r) {
            float   best_s = -FLT_MAX;
            int32_t best_e = 0;
            for (uint32_t e = 0u; e < E; ++e) {
                const float sv = s_select[e];
                if (sv > best_s) {
                    best_s = sv;
                    best_e = (int32_t)e;
                }
            }
            s_select[best_e] = -FLT_MAX;
            out_id[r] = best_e;
            const float ls = -dev_softplus(-s_logits[best_e]);
            out_wt[r] = ls;
            if (ls > max_ls) max_ls = ls;
        }

        float w_sum = 0.0f;
        for (uint32_t r = 0u; r < top_k; ++r) {
            const float p = expf(out_wt[r] - max_ls);
            out_wt[r] = p;
            w_sum += p;
        }
        const float norm = routed_scale * fast_rcp_f32(w_sum + 1.0e-20f);
        for (uint32_t r = 0u; r < top_k; ++r) {
            out_wt[r] *= norm;
        }

        for (uint32_t i = 1u; i < top_k; ++i) {
            const int32_t kid = out_id[i];
            const float   kwt = out_wt[i];
            int32_t j = (int32_t)i - 1;
            while (j >= 0 && out_id[j] > kid) {
                out_id[j + 1] = out_id[j];
                out_wt[j + 1] = out_wt[j];
                --j;
            }
            out_id[j + 1] = kid;
            out_wt[j + 1] = kwt;
        }
    }
}

/* ============================================================================
 * 2. Cooperative SMEM Activation Loaders & Vectorized Dot Helpers
 * ============================================================================ */

static constexpr uint32_t M5_MOE_SMEM_MAX_ELEMS = 16384u; /* 32 KiB BF16 cap */

__device__ __forceinline__ void load_bf16_vec_to_smem(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst_smem,
    uint32_t K)
{
    if (((K & 7u) == 0u) && (((uintptr_t)src & 15u) == 0u)) {
        const uint32_t vcols = K >> 3;
        const uint4* sv = reinterpret_cast<const uint4*>(src);
        uint4*       dv = reinterpret_cast<uint4*>(dst_smem);
        for (uint32_t i = threadIdx.x; i < vcols; i += blockDim.x) {
            dv[i] = m5_pdl_ld_u4(sv + i);
        }
    } else {
        for (uint32_t i = threadIdx.x; i < K; i += blockDim.x) {
            dst_smem[i] = m5_pdl_ld_bf16(src + i);
        }
    }
}

/* Bank-conflict-free (sub, blk) transposed SMEM loader for MXFP4 block-32 dot products.
 * Padding blk_stride by +2 when n_blk32 % 8 == 0 eliminates bank conflicts on BOTH STS.128 & LDS.128! */
__device__ __forceinline__ uint32_t m5_moe_blk_stride(uint32_t n_blk32) {
    return n_blk32 + (((n_blk32 & 7u) == 0u) ? 2u : 0u);
}

__device__ __forceinline__ void load_bf16_mxfp4_smem_transposed(
    const __nv_bfloat16* __restrict__ src,
    uint4* __restrict__ s_u4,
    uint32_t K,
    uint32_t blk_stride)
{
    const uint32_t vcols = K >> 3; /* K / 8 uint4s */
    const uint4* sv = reinterpret_cast<const uint4*>(src);
    for (uint32_t vi = threadIdx.x; vi < vcols; vi += blockDim.x) {
        const uint32_t blk = vi >> 2;
        const uint32_t sub = vi & 3u;
        s_u4[(size_t)sub * blk_stride + blk] = m5_pdl_ld_u4(sv + vi);
    }
}

__device__ __forceinline__ void load_mxfp8_blk32_moe(
    const uint8_t* __restrict__ ptr, uint64_t l2_pol, bool aligned32, uint4& lo, uint4& hi)
{
    if (aligned32) {
        m5_ld_evict_first_256b(ptr, l2_pol, lo, hi);
    } else {
        lo = m5_ld_evict_first_128b(ptr, l2_pol);
        hi = m5_ld_evict_first_128b(ptr + 16u, l2_pol);
    }
}

/* Compute dot products for 2 consecutive expert rows (row0, row0 + 1) against x_vec[K].
 * Templated on USE_SMEM so nvcc preserves SMEM address space and emits LDS.128 (zero generic LD!). */
template <M5WeightFormat FMT, bool USE_SMEM>
__device__ __forceinline__ void dot_expert_2rows(
    const __nv_bfloat16* __restrict__ x_global,
    const uint4* __restrict__ s_x_u4,
    const void* __restrict__ w_data,
    const uint8_t* __restrict__ w_scale,
    const float* __restrict__ w_scale_f32,
    const float* __restrict__ w_scale2,
    int32_t e, uint32_t out_dim, uint32_t row0,
    bool valid0, bool valid1,
    uint32_t K, uint32_t blk_stride, uint32_t lane, uint64_t l2_pol, bool x_aligned16,
    float& out0, float& out1)
{
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    if (!valid0 && !valid1) {
        out0 = 0.0f;
        out1 = 0.0f;
        return;
    }

    const uint64_t rg0 = (uint64_t)e * out_dim + row0;

    if constexpr (FMT == M5_WEIGHT_BF16) {
        const __nv_bfloat16* wp0 = reinterpret_cast<const __nv_bfloat16*>(w_data) + rg0 * K;
        const __nv_bfloat16* wp1 = wp0 + K;
        if ((USE_SMEM || x_aligned16) && ((K & 7u) == 0u) && (((uintptr_t)w_data & 15u) == 0u)) {
            const uint32_t vcols = K >> 3;
            const uint4* wv0 = reinterpret_cast<const uint4*>(wp0);
            const uint4* wv1 = reinterpret_cast<const uint4*>(wp1);
            for (uint32_t vi = lane; vi < vcols; vi += 32u) {
                const uint4 x4 = USE_SMEM ? s_x_u4[vi] : reinterpret_cast<const uint4*>(x_global)[vi];
                if (valid0) acc0 = m5_bf16x8_fma_f32(acc0, x4, m5_ld_evict_first_128b(wv0 + vi, l2_pol));
                if (valid1) acc1 = m5_bf16x8_fma_f32(acc1, x4, m5_ld_evict_first_128b(wv1 + vi, l2_pol));
            }
        } else {
            const __nv_bfloat16* s_bf16 = reinterpret_cast<const __nv_bfloat16*>(s_x_u4);
            for (uint32_t c = lane; c < K; c += 32u) {
                const float xv = __bfloat162float(USE_SMEM ? s_bf16[c] : x_global[c]);
                if (valid0) acc0 = fmaf(xv, __bfloat162float(wp0[c]), acc0);
                if (valid1) acc1 = fmaf(xv, __bfloat162float(wp1[c]), acc1);
            }
        }
    } else if constexpr (FMT == M5_WEIGHT_MXFP4) {
        const uint32_t half_k  = K >> 1;
        const uint32_t n_blk32 = K >> 5;
        const uint8_t* wp0 = reinterpret_cast<const uint8_t*>(w_data) + rg0 * half_k;
        const uint8_t* wp1 = wp0 + half_k;
        const uint8_t* sp0 = w_scale + rg0 * n_blk32;
        const uint8_t* sp1 = sp0 + n_blk32;

        if ((USE_SMEM || x_aligned16) && ((K & 31u) == 0u) && (((uintptr_t)w_data & 15u) == 0u)) {
            const uint4* wv0 = reinterpret_cast<const uint4*>(wp0);
            const uint4* wv1 = reinterpret_cast<const uint4*>(wp1);
            for (uint32_t blk = lane; blk < n_blk32; blk += 32u) {
                uint4 w0{}, w1{};
                float sc0 = 0.0f, sc1 = 0.0f;
                if (valid0) {
                    w0  = m5_ld_evict_first_128b(wv0 + blk, l2_pol);
                    sc0 = ue8m0_to_f32(sp0[blk]);
                }
                if (valid1) {
                    w1  = m5_ld_evict_first_128b(wv1 + blk, l2_pol);
                    sc1 = ue8m0_to_f32(sp1[blk]);
                }
                float d0 = 0.0f, d1 = 0.0f;
                if constexpr (USE_SMEM) {
                    const uint4 x0 = s_x_u4[0u * blk_stride + blk];
                    if (valid0) d0 = m5_e2m1x8_bf16x8_fma(0.0f, w0.x, x0);
                    if (valid1) d1 = m5_e2m1x8_bf16x8_fma(0.0f, w1.x, x0);
                    const uint4 x1 = s_x_u4[1u * blk_stride + blk];
                    if (valid0) d0 = m5_e2m1x8_bf16x8_fma(d0, w0.y, x1);
                    if (valid1) d1 = m5_e2m1x8_bf16x8_fma(d1, w1.y, x1);
                    const uint4 x2 = s_x_u4[2u * blk_stride + blk];
                    if (valid0) d0 = m5_e2m1x8_bf16x8_fma(d0, w0.z, x2);
                    if (valid1) d1 = m5_e2m1x8_bf16x8_fma(d1, w1.z, x2);
                    const uint4 x3 = s_x_u4[3u * blk_stride + blk];
                    if (valid0) d0 = m5_e2m1x8_bf16x8_fma(d0, w0.w, x3);
                    if (valid1) d1 = m5_e2m1x8_bf16x8_fma(d1, w1.w, x3);
                } else {
                    const uint4* xb = reinterpret_cast<const uint4*>(x_global) + (blk << 2);
                    const uint4 x0 = xb[0];
                    if (valid0) d0 = m5_e2m1x8_bf16x8_fma(0.0f, w0.x, x0);
                    if (valid1) d1 = m5_e2m1x8_bf16x8_fma(0.0f, w1.x, x0);
                    const uint4 x1 = xb[1];
                    if (valid0) d0 = m5_e2m1x8_bf16x8_fma(d0, w0.y, x1);
                    if (valid1) d1 = m5_e2m1x8_bf16x8_fma(d1, w1.y, x1);
                    const uint4 x2 = xb[2];
                    if (valid0) d0 = m5_e2m1x8_bf16x8_fma(d0, w0.z, x2);
                    if (valid1) d1 = m5_e2m1x8_bf16x8_fma(d1, w1.z, x2);
                    const uint4 x3 = xb[3];
                    if (valid0) d0 = m5_e2m1x8_bf16x8_fma(d0, w0.w, x3);
                    if (valid1) d1 = m5_e2m1x8_bf16x8_fma(d1, w1.w, x3);
                }
                if (valid0) acc0 = fmaf(d0, sc0, acc0);
                if (valid1) acc1 = fmaf(d1, sc1, acc1);
            }
        } else {
            const __nv_bfloat16* s_bf16 = reinterpret_cast<const __nv_bfloat16*>(s_x_u4);
            for (uint32_t hi = lane; hi < half_k; hi += 32u) {
                const uint32_t blk = hi >> 4;
                const uint32_t c   = hi << 1;
                const float x0 = __bfloat162float(USE_SMEM ? s_bf16[c]      : x_global[c]);
                const float x1 = __bfloat162float(USE_SMEM ? s_bf16[c + 1u] : x_global[c + 1u]);
                if (valid0) {
                    const float sc0 = ue8m0_to_f32(sp0[blk]);
                    const float2 w2 = m5_fp4x2_to_f32x2(wp0[hi]);
                    acc0 = fmaf(x0 * w2.x + x1 * w2.y, sc0, acc0);
                }
                if (valid1) {
                    const float sc1 = ue8m0_to_f32(sp1[blk]);
                    const float2 w2 = m5_fp4x2_to_f32x2(wp1[hi]);
                    acc1 = fmaf(x0 * w2.x + x1 * w2.y, sc1, acc1);
                }
            }
        }
    } else if constexpr (FMT == M5_WEIGHT_NVFP4) {
        const uint32_t half_k  = K >> 1;
        const uint32_t n_blk16 = K >> 4;
        const uint8_t* wp0 = reinterpret_cast<const uint8_t*>(w_data) + rg0 * half_k;
        const uint8_t* wp1 = wp0 + half_k;
        const uint8_t* sp0 = w_scale + rg0 * n_blk16;
        const uint8_t* sp1 = sp0 + n_blk16;
        const float    s2  = w_scale2 ? w_scale2[e] : 1.0f;

        if ((USE_SMEM || x_aligned16) && ((K & 31u) == 0u) && (((uintptr_t)w_data & 15u) == 0u)) {
            const uint32_t n_blk32 = K >> 5;
            const uint4* wv0 = reinterpret_cast<const uint4*>(wp0);
            const uint4* wv1 = reinterpret_cast<const uint4*>(wp1);
            for (uint32_t blk = lane; blk < n_blk32; blk += 32u) {
                uint4 w0{}, w1{};
                float sc0_lo = 0.0f, sc0_hi = 0.0f, sc1_lo = 0.0f, sc1_hi = 0.0f;
                if (valid0) {
                    w0     = m5_ld_evict_first_128b(wv0 + blk, l2_pol);
                    sc0_lo = m5_e4m3_to_f32(sp0[blk * 2u]);
                    sc0_hi = m5_e4m3_to_f32(sp0[blk * 2u + 1u]);
                }
                if (valid1) {
                    w1     = m5_ld_evict_first_128b(wv1 + blk, l2_pol);
                    sc1_lo = m5_e4m3_to_f32(sp1[blk * 2u]);
                    sc1_hi = m5_e4m3_to_f32(sp1[blk * 2u + 1u]);
                }
                const uint4* xb = (USE_SMEM ? s_x_u4 : reinterpret_cast<const uint4*>(x_global)) + (blk << 2);
                float d0_lo = 0.0f, d1_lo = 0.0f;
                {
                    const uint4 x0 = xb[0];
                    if (valid0) d0_lo = m5_e2m1x8_bf16x8_fma(0.0f, w0.x, x0);
                    if (valid1) d1_lo = m5_e2m1x8_bf16x8_fma(0.0f, w1.x, x0);
                }
                {
                    const uint4 x1 = xb[1];
                    if (valid0) d0_lo = m5_e2m1x8_bf16x8_fma(d0_lo, w0.y, x1);
                    if (valid1) d1_lo = m5_e2m1x8_bf16x8_fma(d1_lo, w1.y, x1);
                }
                if (valid0) acc0 = fmaf(d0_lo, sc0_lo, acc0);
                if (valid1) acc1 = fmaf(d1_lo, sc1_lo, acc1);

                float d0_hi = 0.0f, d1_hi = 0.0f;
                {
                    const uint4 x2 = xb[2];
                    if (valid0) d0_hi = m5_e2m1x8_bf16x8_fma(0.0f, w0.z, x2);
                    if (valid1) d1_hi = m5_e2m1x8_bf16x8_fma(0.0f, w1.z, x2);
                }
                {
                    const uint4 x3 = xb[3];
                    if (valid0) d0_hi = m5_e2m1x8_bf16x8_fma(d0_hi, w0.w, x3);
                    if (valid1) d1_hi = m5_e2m1x8_bf16x8_fma(d1_hi, w1.w, x3);
                }
                if (valid0) acc0 = fmaf(d0_hi, sc0_hi, acc0);
                if (valid1) acc1 = fmaf(d1_hi, sc1_hi, acc1);
            }
        } else {
            const __nv_bfloat16* s_bf16 = reinterpret_cast<const __nv_bfloat16*>(s_x_u4);
            for (uint32_t hi = lane; hi < half_k; hi += 32u) {
                const uint32_t blk = hi >> 3;
                const uint32_t c   = hi << 1;
                const float x0 = __bfloat162float(USE_SMEM ? s_bf16[c]      : x_global[c]);
                const float x1 = __bfloat162float(USE_SMEM ? s_bf16[c + 1u] : x_global[c + 1u]);
                if (valid0) {
                    const float sc0 = m5_e4m3_to_f32(sp0[blk]);
                    const float2 w2 = m5_fp4x2_to_f32x2(wp0[hi]);
                    acc0 = fmaf(x0 * w2.x + x1 * w2.y, sc0, acc0);
                }
                if (valid1) {
                    const float sc1 = m5_e4m3_to_f32(sp1[blk]);
                    const float2 w2 = m5_fp4x2_to_f32x2(wp1[hi]);
                    acc1 = fmaf(x0 * w2.x + x1 * w2.y, sc1, acc1);
                }
            }
        }
        acc0 *= s2;
        acc1 *= s2;
    } else if constexpr (FMT == M5_WEIGHT_MXFP8) {
        const uint32_t n_blk32 = K >> 5;
        const uint8_t* wp0 = reinterpret_cast<const uint8_t*>(w_data) + rg0 * K;
        const uint8_t* wp1 = wp0 + K;
        const uint8_t* sp0 = w_scale + rg0 * n_blk32;
        const uint8_t* sp1 = sp0 + n_blk32;

        if ((USE_SMEM || x_aligned16) && ((K & 31u) == 0u) && (((uintptr_t)w_data & 15u) == 0u)) {
            const bool aligned32_w = (((uintptr_t)w_data & 31u) == 0u);
            for (uint32_t blk = lane; blk < n_blk32; blk += 32u) {
                uint4 w0a{}, w0b{}, w1a{}, w1b{};
                float sc0 = 0.0f, sc1 = 0.0f;
                if (valid0) {
                    load_mxfp8_blk32_moe(wp0 + (blk << 5), l2_pol, aligned32_w, w0a, w0b);
                    sc0 = ue8m0_to_f32(sp0[blk]);
                }
                if (valid1) {
                    load_mxfp8_blk32_moe(wp1 + (blk << 5), l2_pol, aligned32_w, w1a, w1b);
                    sc1 = ue8m0_to_f32(sp1[blk]);
                }
                const uint4* xb = (USE_SMEM ? s_x_u4 : reinterpret_cast<const uint4*>(x_global)) + (blk << 2);
                float d0 = 0.0f, d1 = 0.0f;
                {
                    const uint4 x0 = xb[0];
                    const uint4 x1 = xb[1];
                    if (valid0) d0 = m5_e4m3x16_bf16x16_fma(0.0f, w0a, x0, x1);
                    if (valid1) d1 = m5_e4m3x16_bf16x16_fma(0.0f, w1a, x0, x1);
                }
                {
                    const uint4 x2 = xb[2];
                    const uint4 x3 = xb[3];
                    if (valid0) d0 = m5_e4m3x16_bf16x16_fma(d0, w0b, x2, x3);
                    if (valid1) d1 = m5_e4m3x16_bf16x16_fma(d1, w1b, x2, x3);
                }
                if (valid0) acc0 = fmaf(d0, sc0, acc0);
                if (valid1) acc1 = fmaf(d1, sc1, acc1);
            }
        } else {
            const __nv_bfloat16* s_bf16 = reinterpret_cast<const __nv_bfloat16*>(s_x_u4);
            for (uint32_t b = 0u; b < n_blk32; ++b) {
                const uint32_t c = (b << 5) + lane;
                const float xv = __bfloat162float(USE_SMEM ? s_bf16[c] : x_global[c]);
                if (valid0) acc0 = fmaf(xv, m5_e4m3_to_f32(wp0[c]) * ue8m0_to_f32(sp0[b]), acc0);
                if (valid1) acc1 = fmaf(xv, m5_e4m3_to_f32(wp1[c]) * ue8m0_to_f32(sp1[b]), acc1);
            }
        }
    } else if constexpr (FMT == M5_WEIGHT_FP8_TENSOR || FMT == M5_WEIGHT_FP8_CHANNEL || FMT == M5_WEIGHT_FP8_BLOCK128) {
        const uint8_t* wp0 = reinterpret_cast<const uint8_t*>(w_data) + rg0 * K;
        const uint8_t* wp1 = wp0 + K;
        const uint32_t s_rows = (out_dim + 127u) >> 7;
        const uint32_t s_cols = (K + 127u) >> 7;
        const float* s_blk_row = (FMT == M5_WEIGHT_FP8_BLOCK128)
                               ? (w_scale_f32 + ((uint64_t)e * s_rows + (row0 >> 7)) * s_cols)
                               : nullptr;

        if ((USE_SMEM || x_aligned16) && ((K & 15u) == 0u) && (((uintptr_t)w_data & 15u) == 0u)) {
            const uint32_t vec16 = K >> 4;
            const uint4* wv0 = reinterpret_cast<const uint4*>(wp0);
            const uint4* wv1 = reinterpret_cast<const uint4*>(wp1);
            for (uint32_t vi = lane; vi < vec16; vi += 32u) {
                const uint4 x0 = USE_SMEM ? s_x_u4[vi * 2u]      : reinterpret_cast<const uint4*>(x_global)[vi * 2u];
                const uint4 x1 = USE_SMEM ? s_x_u4[vi * 2u + 1u] : reinterpret_cast<const uint4*>(x_global)[vi * 2u + 1u];
                const float blk_sc = (FMT == M5_WEIGHT_FP8_BLOCK128) ? s_blk_row[vi >> 3] : 1.0f;
                if (valid0) {
                    const uint4 w0 = m5_ld_evict_first_128b(wv0 + vi, l2_pol);
                    if constexpr (FMT == M5_WEIGHT_FP8_BLOCK128) {
                        acc0 = fmaf(m5_e4m3x16_bf16x16_fma(0.0f, w0, x0, x1), blk_sc, acc0);
                    } else {
                        acc0 = m5_e4m3x16_bf16x16_fma(acc0, w0, x0, x1);
                    }
                }
                if (valid1) {
                    const uint4 w1 = m5_ld_evict_first_128b(wv1 + vi, l2_pol);
                    if constexpr (FMT == M5_WEIGHT_FP8_BLOCK128) {
                        acc1 = fmaf(m5_e4m3x16_bf16x16_fma(0.0f, w1, x0, x1), blk_sc, acc1);
                    } else {
                        acc1 = m5_e4m3x16_bf16x16_fma(acc1, w1, x0, x1);
                    }
                }
            }
        } else {
            const __nv_bfloat16* s_bf16 = reinterpret_cast<const __nv_bfloat16*>(s_x_u4);
            for (uint32_t c = lane; c < K; c += 32u) {
                const float xv = __bfloat162float(USE_SMEM ? s_bf16[c] : x_global[c]);
                const float blk_sc = (FMT == M5_WEIGHT_FP8_BLOCK128) ? s_blk_row[c >> 7] : 1.0f;
                if (valid0) {
                    const float wv = m5_e4m3_to_f32(wp0[c]);
                    acc0 = fmaf(xv, (FMT == M5_WEIGHT_FP8_BLOCK128) ? (wv * blk_sc) : wv, acc0);
                }
                if (valid1) {
                    const float wv = m5_e4m3_to_f32(wp1[c]);
                    acc1 = fmaf(xv, (FMT == M5_WEIGHT_FP8_BLOCK128) ? (wv * blk_sc) : wv, acc1);
                }
            }
        }

        if constexpr (FMT == M5_WEIGHT_FP8_TENSOR) {
            const float sc = w_scale2 ? w_scale2[e] : 1.0f;
            acc0 *= sc;
            acc1 *= sc;
        } else if constexpr (FMT == M5_WEIGHT_FP8_CHANNEL) {
            if (valid0) acc0 *= w_scale_f32[rg0];
            if (valid1) acc1 *= w_scale_f32[rg0 + 1u];
        }
    }

    out0 = valid0 ? warp_sum(acc0) : 0.0f;
    out1 = valid1 ? warp_sum(acc1) : 0.0f;
}

/* ============================================================================
 * 3. T=1 (and Fallback) Routed Expert Stage 1: Up-Proj + Clamped ReLU² + Weight
 *    - 3a: k_m5_expert_up_mxfp4_sub8 (fast SMEM path for (latent_dim & 255) == 0):
 *          8-lane sub-warps -> 32/32 lanes active on latent_dim=768 (0 idle lanes!),
 *          128B full-cache-line coalesced weight loads (m5_ld_evict_first_128b),
 *          0-bank-conflict LDS.128, 3-SHFL sub-warp reduce, 32 rows/CTA (8 rows/warp),
 *          REG <= 48, 0 generic LD!
 *    - 3b: k_m5_expert_up_mxfp4 (general MXFP4 fallback with explicit SMEM LDS.128).
 *    - 3c: k_m5_expert_up<FMT> (all non-MXFP4 formats).
 * ============================================================================ */

__global__ void __launch_bounds__(128, 8) k_m5_expert_up_mxfp4_sub8(
    const __nv_bfloat16* __restrict__ x_latent,
    const uint8_t* __restrict__ up_data,
    const uint8_t* __restrict__ up_scale,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    __nv_bfloat16* __restrict__ mid_out,
    uint32_t T, uint32_t top_k, uint32_t latent_dim, uint32_t inter_dim,
    float clamp_val)
{
    const uint32_t assign = blockIdx.y;
    if (assign >= T * top_k) return;

    const uint32_t t          = assign / top_k;
    const uint32_t n_blk32    = latent_dim >> 5;
    const uint32_t blk_stride = m5_moe_blk_stride(n_blk32);

    const uint32_t warp_id  = threadIdx.x >> 5;
    const uint32_t lane     = threadIdx.x & 31u;
    const uint32_t sub_grp  = lane >> 3;    /* 0..3 */
    const uint32_t sub_lane = lane & 7u;    /* 0..7 */
    const uint32_t row_a    = blockIdx.x * 32u + warp_id * 8u + sub_grp * 2u;
    const uint32_t row_b    = row_a + 1u;
    const bool     va       = (row_a < inter_dim);
    const bool     vb       = (row_b < inter_dim);
    const uint64_t l2_pol   = l2_evict_first_policy();
    const uint32_t half_k   = latent_dim >> 1;

    m5_pdl_wait();

    extern __shared__ uint4 s_x_u4[];
    load_bf16_mxfp4_smem_transposed(
        x_latent + (uint64_t)t * latent_dim, s_x_u4, latent_dim, blk_stride);
    __syncthreads();

    /* 4 warps/CTA, 4 x 8-lane sub-groups/warp, 2 rows/sub-group = 32 rows/CTA!
     * Software-pipelined 128B full-cache-line weight loads (ld_evict_first_u4 w/ L2::256B). */
    if (!va && !vb) return;

    const int32_t  e      = m5_pdl_ld_i32(topk_ids + assign);
    const float    rw     = m5_pdl_ld_f32(topk_weights + assign);

    const uint64_t rg_a = (uint64_t)e * inter_dim + row_a;
    const uint8_t* wpa  = up_data  + rg_a * half_k;
    const uint8_t* wpb  = wpa + half_k;
    const uint8_t* spa  = up_scale + rg_a * n_blk32;
    const uint8_t* spb  = spa + n_blk32;

    float acc_a = 0.0f;
    float acc_b = 0.0f;

    if (va && vb && n_blk32 == 24u) {
        #pragma unroll
        for (uint32_t it = 0u; it < 3u; ++it) {
            const uint32_t blk = sub_lane + (it << 3);
            const uint4 wa  = m5_ld_evict_first_128b(wpa + (blk << 4), l2_pol);
            const uint4 wb  = m5_ld_evict_first_128b(wpb + (blk << 4), l2_pol);
            const float sca = ue8m0_to_f32(spa[blk]);
            const float scb = ue8m0_to_f32(spb[blk]);

            float da = 0.0f, db = 0.0f;
            {
                const uint4 x0 = s_x_u4[0u * blk_stride + blk];
                da = m5_e2m1x8_bf16x8_fma(0.0f, wa.x, x0);
                db = m5_e2m1x8_bf16x8_fma(0.0f, wb.x, x0);
            }
            {
                const uint4 x1 = s_x_u4[1u * blk_stride + blk];
                da = m5_e2m1x8_bf16x8_fma(da, wa.y, x1);
                db = m5_e2m1x8_bf16x8_fma(db, wb.y, x1);
            }
            {
                const uint4 x2 = s_x_u4[2u * blk_stride + blk];
                da = m5_e2m1x8_bf16x8_fma(da, wa.z, x2);
                db = m5_e2m1x8_bf16x8_fma(db, wb.z, x2);
            }
            {
                const uint4 x3 = s_x_u4[3u * blk_stride + blk];
                da = m5_e2m1x8_bf16x8_fma(da, wa.w, x3);
                db = m5_e2m1x8_bf16x8_fma(db, wb.w, x3);
            }
            acc_a = fmaf(da, sca, acc_a);
            acc_b = fmaf(db, scb, acc_b);
        }
    } else {
        for (uint32_t blk = sub_lane; blk < n_blk32; blk += 8u) {
            uint4 wa{}, wb{};
            float sca = 0.0f, scb = 0.0f;
            if (va) {
                wa  = m5_ld_evict_first_128b(wpa + (blk << 4), l2_pol);
                sca = ue8m0_to_f32(spa[blk]);
            }
            if (vb) {
                wb  = m5_ld_evict_first_128b(wpb + (blk << 4), l2_pol);
                scb = ue8m0_to_f32(spb[blk]);
            }
            float da = 0.0f, db = 0.0f;
            {
                const uint4 x0 = s_x_u4[0u * blk_stride + blk];
                if (va) da = m5_e2m1x8_bf16x8_fma(0.0f, wa.x, x0);
                if (vb) db = m5_e2m1x8_bf16x8_fma(0.0f, wb.x, x0);
            }
            {
                const uint4 x1 = s_x_u4[1u * blk_stride + blk];
                if (va) da = m5_e2m1x8_bf16x8_fma(da, wa.y, x1);
                if (vb) db = m5_e2m1x8_bf16x8_fma(db, wb.y, x1);
            }
            {
                const uint4 x2 = s_x_u4[2u * blk_stride + blk];
                if (va) da = m5_e2m1x8_bf16x8_fma(da, wa.z, x2);
                if (vb) db = m5_e2m1x8_bf16x8_fma(db, wb.z, x2);
            }
            {
                const uint4 x3 = s_x_u4[3u * blk_stride + blk];
                if (va) da = m5_e2m1x8_bf16x8_fma(da, wa.w, x3);
                if (vb) db = m5_e2m1x8_bf16x8_fma(db, wb.w, x3);
            }
            if (va) acc_a = fmaf(da, sca, acc_a);
            if (vb) acc_b = fmaf(db, scb, acc_b);
        }
    }

    m5_pdl_launch_dependents();

    /* 8-lane sub-warp reduction (only 3 SHFLs instead of 5!) */
    #pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        acc_a += __shfl_xor_sync(0xffffffffu, acc_a, off, 8);
        acc_b += __shfl_xor_sync(0xffffffffu, acc_b, off, 8);
    }

    if (sub_lane == 0u) {
        const uint64_t out_base = (uint64_t)assign * inter_dim;
        if (va) {
            const float v_bf16 = __bfloat162float(__float2bfloat16_rn(acc_a));
            const float act    = __bfloat162float(__float2bfloat16_rn(dev_clamped_relu2(v_bf16, clamp_val)));
            mid_out[out_base + row_a] = __float2bfloat16_rn(act * rw);
        }
        if (vb) {
            const float v_bf16 = __bfloat162float(__float2bfloat16_rn(acc_b));
            const float act    = __bfloat162float(__float2bfloat16_rn(dev_clamped_relu2(v_bf16, clamp_val)));
            mid_out[out_base + row_b] = __float2bfloat16_rn(act * rw);
        }
    }
}

static inline int m5_moe_w23c_opt_mode() {
    static const int mode = []() -> int {
        const char* env = std::getenv("SPARKLES_M5_MOE_W23C_OPT");
        if (!env || env[0] == '\0') return 1;
        if (std::strcmp(env, "0") == 0 || std::strcmp(env, "false") == 0 ||
            std::strcmp(env, "FALSE") == 0 || std::strcmp(env, "off") == 0 ||
            std::strcmp(env, "OFF") == 0) return 0;
        return (int)std::strtol(env, nullptr, 10);
    }();
    return mode;
}

/* Keeping T=1 on proven k_m5_expert_up_mxfp4_sub8 (REG:62, 1280 CTAs beat sub4_256b by +2.6% empirically). */

template <bool USE_SMEM>
__global__ void __launch_bounds__(128) k_m5_expert_up_mxfp4(
    const __nv_bfloat16* __restrict__ x_latent,
    const uint8_t* __restrict__ up_data,
    const uint8_t* __restrict__ up_scale,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    __nv_bfloat16* __restrict__ mid_out,
    uint32_t T, uint32_t top_k, uint32_t latent_dim, uint32_t inter_dim,
    float clamp_val)
{
    const uint32_t assign = blockIdx.y;
    if (assign >= T * top_k) return;

    const uint32_t t = assign / top_k;
    const __nv_bfloat16* x_global = x_latent + (uint64_t)t * latent_dim;
    const uint32_t half_k     = latent_dim >> 1;
    const uint32_t n_blk32    = latent_dim >> 5;
    const uint32_t blk_stride = m5_moe_blk_stride(n_blk32);
    const bool     fast_u4    = ((latent_dim & 31u) == 0u) && (((uintptr_t)up_data & 15u) == 0u) &&
                                (USE_SMEM || (((uintptr_t)x_global & 15u) == 0u));

    extern __shared__ uint4 s_act_u4[];
    if constexpr (USE_SMEM) {
        if (fast_u4 && (((uintptr_t)x_global & 15u) == 0u)) {
            load_bf16_mxfp4_smem_transposed(x_global, s_act_u4, latent_dim, blk_stride);
        } else {
            load_bf16_vec_to_smem(x_global, reinterpret_cast<__nv_bfloat16*>(s_act_u4), latent_dim);
        }
        __syncthreads();
    }

    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t row0    = (blockIdx.x * 4u + warp_id) * 4u;
    if (row0 >= inter_dim) return;

    const int32_t  e      = topk_ids[assign];
    const float    rw     = topk_weights[assign];
    const uint64_t l2_pol = l2_evict_first_policy();
    const uint64_t rg0    = (uint64_t)e * inter_dim + row0;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint8_t* wp0 = up_data  + rg0 * half_k;
    const uint8_t* sp0 = up_scale + rg0 * n_blk32;

    if (fast_u4 && (!USE_SMEM || (((uintptr_t)x_global & 15u) == 0u))) {
        for (uint32_t blk = lane; blk < n_blk32; blk += 32u) {
            #pragma unroll
            for (int pair = 0; pair < 2; ++pair) {
                const uint32_t r_a = (uint32_t)(pair * 2);
                const uint32_t r_b = r_a + 1u;
                const bool va = (row0 + r_a < inter_dim);
                const bool vb = (row0 + r_b < inter_dim);
                uint4 wa{}, wb{};
                float sca = 0.0f, scb = 0.0f;
                if (va) {
                    wa  = m5_ld_evict_first_128b(wp0 + (uint64_t)r_a * half_k + (blk << 4), l2_pol);
                    sca = ue8m0_to_f32(sp0[(uint64_t)r_a * n_blk32 + blk]);
                }
                if (vb) {
                    wb  = m5_ld_evict_first_128b(wp0 + (uint64_t)r_b * half_k + (blk << 4), l2_pol);
                    scb = ue8m0_to_f32(sp0[(uint64_t)r_b * n_blk32 + blk]);
                }
                float da = 0.0f, db = 0.0f;
                if constexpr (USE_SMEM) {
                    const uint4 x0 = s_act_u4[0u * blk_stride + blk];
                    if (va) da = m5_e2m1x8_bf16x8_fma(0.0f, wa.x, x0);
                    if (vb) db = m5_e2m1x8_bf16x8_fma(0.0f, wb.x, x0);
                    const uint4 x1 = s_act_u4[1u * blk_stride + blk];
                    if (va) da = m5_e2m1x8_bf16x8_fma(da, wa.y, x1);
                    if (vb) db = m5_e2m1x8_bf16x8_fma(db, wb.y, x1);
                    const uint4 x2 = s_act_u4[2u * blk_stride + blk];
                    if (va) da = m5_e2m1x8_bf16x8_fma(da, wa.z, x2);
                    if (vb) db = m5_e2m1x8_bf16x8_fma(db, wb.z, x2);
                    const uint4 x3 = s_act_u4[3u * blk_stride + blk];
                    if (va) da = m5_e2m1x8_bf16x8_fma(da, wa.w, x3);
                    if (vb) db = m5_e2m1x8_bf16x8_fma(db, wb.w, x3);
                } else {
                    const uint4* xb = reinterpret_cast<const uint4*>(x_global) + (blk << 2);
                    const uint4 x0 = xb[0];
                    if (va) da = m5_e2m1x8_bf16x8_fma(0.0f, wa.x, x0);
                    if (vb) db = m5_e2m1x8_bf16x8_fma(0.0f, wb.x, x0);
                    const uint4 x1 = xb[1];
                    if (va) da = m5_e2m1x8_bf16x8_fma(da, wa.y, x1);
                    if (vb) db = m5_e2m1x8_bf16x8_fma(db, wb.y, x1);
                    const uint4 x2 = xb[2];
                    if (va) da = m5_e2m1x8_bf16x8_fma(da, wa.z, x2);
                    if (vb) db = m5_e2m1x8_bf16x8_fma(db, wb.z, x2);
                    const uint4 x3 = xb[3];
                    if (va) da = m5_e2m1x8_bf16x8_fma(da, wa.w, x3);
                    if (vb) db = m5_e2m1x8_bf16x8_fma(db, wb.w, x3);
                }
                if (va) acc[pair * 2]     = fmaf(da, sca, acc[pair * 2]);
                if (vb) acc[pair * 2 + 1] = fmaf(db, scb, acc[pair * 2 + 1]);
            }
        }
    } else {
        const __nv_bfloat16* s_bf16 = reinterpret_cast<const __nv_bfloat16*>(s_act_u4);
        for (uint32_t hi = lane; hi < half_k; hi += 32u) {
            const uint32_t blk = hi >> 4;
            const uint32_t c   = hi << 1;
            const float x0 = __bfloat162float(USE_SMEM ? s_bf16[c]      : x_global[c]);
            const float x1 = __bfloat162float(USE_SMEM ? s_bf16[c + 1u] : x_global[c + 1u]);
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                if (row0 + (uint32_t)r < inter_dim) {
                    const float sc = ue8m0_to_f32(sp0[(uint64_t)r * n_blk32 + blk]);
                    const float2 w2 = m5_fp4x2_to_f32x2(wp0[(uint64_t)r * half_k + hi]);
                    acc[r] = fmaf(x0 * w2.x + x1 * w2.y, sc, acc[r]);
                }
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const uint32_t rr = row0 + (uint32_t)r;
        if (rr < inter_dim) {
            const float val = warp_sum(acc[r]);
            if (lane == 0u) {
                const float v_bf16 = __bfloat162float(__float2bfloat16_rn(val));
                const float act    = __bfloat162float(__float2bfloat16_rn(dev_clamped_relu2(v_bf16, clamp_val)));
                mid_out[(uint64_t)assign * inter_dim + rr] = __float2bfloat16_rn(act * rw);
            }
        }
    }
}

template <M5WeightFormat FMT, bool USE_SMEM>
__global__ void __launch_bounds__(128) k_m5_expert_up(
    const __nv_bfloat16* __restrict__ x_latent,
    const void* __restrict__ up_data,
    const uint8_t* __restrict__ up_scale,
    const float* __restrict__ up_scale_f32,
    const float* __restrict__ up_scale2,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    __nv_bfloat16* __restrict__ mid_out,
    uint32_t T, uint32_t top_k, uint32_t latent_dim, uint32_t inter_dim,
    float clamp_val)
{
    const uint32_t assign = blockIdx.y;
    if (assign >= T * top_k) return;

    const uint32_t t = assign / top_k;
    const __nv_bfloat16* x_global = x_latent + (uint64_t)t * latent_dim;

    m5_pdl_wait();

    extern __shared__ uint4 s_act_u4[];
    if constexpr (USE_SMEM) {
        load_bf16_vec_to_smem(x_global, reinterpret_cast<__nv_bfloat16*>(s_act_u4), latent_dim);
        __syncthreads();
    }

    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t row0    = (blockIdx.x * 4u + warp_id) * 2u;
    if (row0 >= inter_dim) return;

    const bool     valid0      = true;
    const bool     valid1      = (row0 + 1u < inter_dim);
    const int32_t  e           = m5_pdl_ld_i32(topk_ids + assign);
    const float    w           = m5_pdl_ld_f32(topk_weights + assign);
    const uint64_t l2_pol      = l2_evict_first_policy();
    const bool     x_aligned16 = (((uintptr_t)x_global & 15u) == 0u);

    float val0 = 0.0f, val1 = 0.0f;
    dot_expert_2rows<FMT, USE_SMEM>(
        x_global, s_act_u4, up_data, up_scale, up_scale_f32, up_scale2,
        e, inter_dim, row0, valid0, valid1,
        latent_dim, latent_dim >> 5, lane, l2_pol, x_aligned16, val0, val1);

    m5_pdl_launch_dependents();
    if (lane == 0u) {
        const float v0_bf16 = __bfloat162float(__float2bfloat16_rn(val0));
        const float act0    = __bfloat162float(__float2bfloat16_rn(dev_clamped_relu2(v0_bf16, clamp_val)));
        mid_out[(uint64_t)assign * inter_dim + row0] = __float2bfloat16_rn(act0 * w);
        if (valid1) {
            const float v1_bf16 = __bfloat162float(__float2bfloat16_rn(val1));
            const float act1    = __bfloat162float(__float2bfloat16_rn(dev_clamped_relu2(v1_bf16, clamp_val)));
            mid_out[(uint64_t)assign * inter_dim + (row0 + 1u)] = __float2bfloat16_rn(act1 * w);
        }
    }
}

/* ============================================================================
 * 4. T=1 (and Fallback) Routed Expert Stage 2: Down-Proj + Deterministic FP32 Sum
 *    - 4a: Split-R T=1 MXFP4 Fast Path (10x higher CTA parallelism, 1 barrier instead of 20,
 *          bank-conflict-free LDS.128, non-overfetching m5_ld_evict_first_128b,
 *          exact deterministic ascending-order FP32 sum -> 0.00000 KL!).
 *    - 4b: Generic k_m5_expert_down_sum<FMT, USE_SMEM> for all other formats & shapes.
 * ============================================================================ */

__global__ void __launch_bounds__(128, 8) k_m5_expert_down_mxfp4_t1_stage1(
    const __nv_bfloat16* __restrict__ mid_in,
    const uint8_t* __restrict__ down_data,
    const uint8_t* __restrict__ down_scale,
    const int32_t* __restrict__ topk_ids,
    uint32_t top_k, uint32_t latent_dim, uint32_t inter_dim)
{
    const uint32_t r = blockIdx.y;
    if (r >= top_k) return;

    const uint32_t n_blk32 = inter_dim >> 5;
    const bool     use_256 = ((inter_dim & 63u) == 0u) && (((uintptr_t)down_data & 31u) == 0u);

    /* 4 warps/CTA x 2 rows/warp = 8 latent rows/CTA -> (96, 10) = 960 CTAs, REG <= 56, STACK:0!
     * topk_ids[r] was written by router (never modified by expert_up), so compute weight pointers
     * BEFORE m5_pdl_wait() to hide address & metadata latency behind expert_up tail! */
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t row0    = (blockIdx.x * 4u + warp_id) * 2u;
    const int32_t  e       = m5_pdl_ld_i32(topk_ids + r);
    const uint64_t l2_pol  = l2_evict_first_policy();
    const uint32_t half_k  = inter_dim >> 1;
    const uint64_t rg0     = (uint64_t)e * latent_dim + row0;
    const uint8_t* wp0     = down_data  + rg0 * half_k;
    const uint8_t* sp0     = down_scale + rg0 * n_blk32;

    /* Pre-fetch row-0 256-bit MXFP4 weight tile BEFORE fenced PDL wait (0 stack spills!).
     * topk_ids[r] was written by router (never touched by expert_up). */
    const uint32_t n_blk64_pre = inter_dim >> 6;
    const bool     pre_ok      = use_256 && (row0 + 1u < latent_dim) && (lane < n_blk64_pre);
    uint4 wa_lo_p{}, wa_hi_p{};
    if (pre_ok) {
        m5_ld_evict_first_256b(wp0 + (lane << 5), l2_pol, wa_lo_p, wa_hi_p);
    }

    m5_pdl_wait_fenced((uint32_t)(inter_dim == 0xFFFFFFFFu));

    extern __shared__ uint4 s_mid_u4[];
    if (use_256) {
        /* 0-bank-conflict (odd, sub, blk2) layout for 256-bit (2-block) streaming weight loads! */
        const uint32_t n_blk64     = inter_dim >> 6;
        const uint32_t blk2_stride = m5_moe_blk_stride(n_blk64);
        const uint32_t vcols       = inter_dim >> 3;
        const uint4*   sv          = reinterpret_cast<const uint4*>(mid_in + (uint64_t)r * inter_dim);
        for (uint32_t vi = threadIdx.x; vi < vcols; vi += 128u) {
            const uint32_t blk  = vi >> 2;
            const uint32_t sub  = vi & 3u;
            const uint32_t blk2 = blk >> 1;
            const uint32_t odd  = blk & 1u;
            s_mid_u4[(size_t)((odd << 2) | sub) * blk2_stride + blk2] = m5_pdl_ld_u4(sv + vi);
        }
    } else {
        const uint32_t blk_stride = m5_moe_blk_stride(n_blk32);
        load_bf16_mxfp4_smem_transposed(
            mid_in + (uint64_t)r * inter_dim, s_mid_u4, inter_dim, blk_stride);
    }
    __syncthreads();

    if (row0 >= latent_dim) return;

    const bool v0 = (row0 + 0u < latent_dim);
    const bool v1 = (row0 + 1u < latent_dim);

    float acc0 = 0.0f, acc1 = 0.0f;

    if (use_256) {
        const uint32_t n_blk64     = inter_dim >> 6;
        const uint32_t blk2_stride = m5_moe_blk_stride(n_blk64);
        const bool     s_al2       = (((uintptr_t)sp0 & 1u) == 0u);

        auto ld_s2 = [&](const uint8_t* sp, uint32_t off, float& s_lo, float& s_hi) {
            if (s_al2) {
                const uint16_t u = *reinterpret_cast<const uint16_t*>(sp + off);
                s_lo = ue8m0_to_f32((uint8_t)(u & 0xFFu));
                s_hi = ue8m0_to_f32((uint8_t)(u >> 8));
            } else {
                s_lo = ue8m0_to_f32(sp[off]);
                s_hi = ue8m0_to_f32(sp[off + 1u]);
            }
        };

        if (v0 && v1) {
            for (uint32_t blk2 = lane; blk2 < n_blk64; blk2 += 32u) {
                const uint32_t b_off = blk2 << 5;
                const uint32_t s_off = blk2 << 1;
                uint4 wa_lo{}, wa_hi{}, wb_lo{}, wb_hi{};
                float sca0 = 0.0f, sca1 = 0.0f, scb0 = 0.0f, scb1 = 0.0f;
                if (blk2 == lane) {
                    wa_lo = wa_lo_p; wa_hi = wa_hi_p;
                } else {
                    m5_ld_evict_first_256b(wp0 + b_off, l2_pol, wa_lo, wa_hi);
                }
                m5_ld_evict_first_256b(wp0 + half_k + b_off, l2_pol, wb_lo, wb_hi);
                ld_s2(sp0, s_off, sca0, sca1);
                ld_s2(sp0 + n_blk32, s_off, scb0, scb1);

                float da0, db0;
                {
                    const uint4 x0 = s_mid_u4[0u * blk2_stride + blk2];
                    da0 = m5_e2m1x8_bf16x8_fma(0.0f, wa_lo.x, x0);
                    db0 = m5_e2m1x8_bf16x8_fma(0.0f, wb_lo.x, x0);
                }
                {
                    const uint4 x1 = s_mid_u4[1u * blk2_stride + blk2];
                    da0 = m5_e2m1x8_bf16x8_fma(da0, wa_lo.y, x1);
                    db0 = m5_e2m1x8_bf16x8_fma(db0, wb_lo.y, x1);
                }
                {
                    const uint4 x2 = s_mid_u4[2u * blk2_stride + blk2];
                    da0 = m5_e2m1x8_bf16x8_fma(da0, wa_lo.z, x2);
                    db0 = m5_e2m1x8_bf16x8_fma(db0, wb_lo.z, x2);
                }
                {
                    const uint4 x3 = s_mid_u4[3u * blk2_stride + blk2];
                    da0 = m5_e2m1x8_bf16x8_fma(da0, wa_lo.w, x3);
                    db0 = m5_e2m1x8_bf16x8_fma(db0, wb_lo.w, x3);
                }
                acc0 = fmaf(da0, sca0, acc0);
                acc1 = fmaf(db0, scb0, acc1);

                float da1, db1;
                {
                    const uint4 x4 = s_mid_u4[4u * blk2_stride + blk2];
                    da1 = m5_e2m1x8_bf16x8_fma(0.0f, wa_hi.x, x4);
                    db1 = m5_e2m1x8_bf16x8_fma(0.0f, wb_hi.x, x4);
                }
                {
                    const uint4 x5 = s_mid_u4[5u * blk2_stride + blk2];
                    da1 = m5_e2m1x8_bf16x8_fma(da1, wa_hi.y, x5);
                    db1 = m5_e2m1x8_bf16x8_fma(db1, wb_hi.y, x5);
                }
                {
                    const uint4 x6 = s_mid_u4[6u * blk2_stride + blk2];
                    da1 = m5_e2m1x8_bf16x8_fma(da1, wa_hi.z, x6);
                    db1 = m5_e2m1x8_bf16x8_fma(db1, wb_hi.z, x6);
                }
                {
                    const uint4 x7 = s_mid_u4[7u * blk2_stride + blk2];
                    da1 = m5_e2m1x8_bf16x8_fma(da1, wa_hi.w, x7);
                    db1 = m5_e2m1x8_bf16x8_fma(db1, wb_hi.w, x7);
                }
                acc0 = fmaf(da1, sca1, acc0);
                acc1 = fmaf(db1, scb1, acc1);
            }
        } else {
            for (uint32_t blk2 = lane; blk2 < n_blk64; blk2 += 32u) {
                const uint32_t b_off = blk2 << 5;
                const uint32_t s_off = blk2 << 1;
                uint4 wa_lo{}, wa_hi{}, wb_lo{}, wb_hi{};
                float sca0 = 0.0f, sca1 = 0.0f, scb0 = 0.0f, scb1 = 0.0f;
                if (v0) {
                    m5_ld_evict_first_256b(wp0 + b_off, l2_pol, wa_lo, wa_hi);
                    ld_s2(sp0, s_off, sca0, sca1);
                }
                if (v1) {
                    m5_ld_evict_first_256b(wp0 + half_k + b_off, l2_pol, wb_lo, wb_hi);
                    ld_s2(sp0 + n_blk32, s_off, scb0, scb1);
                }

                float da0 = 0.0f, db0 = 0.0f;
                {
                    const uint4 x0 = s_mid_u4[0u * blk2_stride + blk2];
                    if (v0) da0 = m5_e2m1x8_bf16x8_fma(0.0f, wa_lo.x, x0);
                    if (v1) db0 = m5_e2m1x8_bf16x8_fma(0.0f, wb_lo.x, x0);
                }
                {
                    const uint4 x1 = s_mid_u4[1u * blk2_stride + blk2];
                    if (v0) da0 = m5_e2m1x8_bf16x8_fma(da0, wa_lo.y, x1);
                    if (v1) db0 = m5_e2m1x8_bf16x8_fma(db0, wb_lo.y, x1);
                }
                {
                    const uint4 x2 = s_mid_u4[2u * blk2_stride + blk2];
                    if (v0) da0 = m5_e2m1x8_bf16x8_fma(da0, wa_lo.z, x2);
                    if (v1) db0 = m5_e2m1x8_bf16x8_fma(db0, wb_lo.z, x2);
                }
                {
                    const uint4 x3 = s_mid_u4[3u * blk2_stride + blk2];
                    if (v0) da0 = m5_e2m1x8_bf16x8_fma(da0, wa_lo.w, x3);
                    if (v1) db0 = m5_e2m1x8_bf16x8_fma(db0, wb_lo.w, x3);
                }

                float da1 = 0.0f, db1 = 0.0f;
                {
                    const uint4 x4 = s_mid_u4[4u * blk2_stride + blk2];
                    if (v0) da1 = m5_e2m1x8_bf16x8_fma(0.0f, wa_hi.x, x4);
                    if (v1) db1 = m5_e2m1x8_bf16x8_fma(0.0f, wb_hi.x, x4);
                }
                {
                    const uint4 x5 = s_mid_u4[5u * blk2_stride + blk2];
                    if (v0) da1 = m5_e2m1x8_bf16x8_fma(da1, wa_hi.y, x5);
                    if (v1) db1 = m5_e2m1x8_bf16x8_fma(db1, wb_hi.y, x5);
                }
                {
                    const uint4 x6 = s_mid_u4[6u * blk2_stride + blk2];
                    if (v0) da1 = m5_e2m1x8_bf16x8_fma(da1, wa_hi.z, x6);
                    if (v1) db1 = m5_e2m1x8_bf16x8_fma(db1, wb_hi.z, x6);
                }
                {
                    const uint4 x7 = s_mid_u4[7u * blk2_stride + blk2];
                    if (v0) da1 = m5_e2m1x8_bf16x8_fma(da1, wa_hi.w, x7);
                    if (v1) db1 = m5_e2m1x8_bf16x8_fma(db1, wb_hi.w, x7);
                }

                if (v0) { acc0 = fmaf(da0, sca0, acc0); acc0 = fmaf(da1, sca1, acc0); }
                if (v1) { acc1 = fmaf(db0, scb0, acc1); acc1 = fmaf(db1, scb1, acc1); }
            }
        }
    } else {
        const uint32_t blk_stride = m5_moe_blk_stride(n_blk32);
        for (uint32_t blk = lane; blk < n_blk32; blk += 32u) {
            uint4 wa{}, wb{};
            float sca = 0.0f, scb = 0.0f;
            if (v0) {
                wa  = m5_ld_evict_first_128b(wp0 + (blk << 4), l2_pol);
                sca = ue8m0_to_f32(sp0[blk]);
            }
            if (v1) {
                wb  = m5_ld_evict_first_128b(wp0 + half_k + (blk << 4), l2_pol);
                scb = ue8m0_to_f32(sp0[n_blk32 + blk]);
            }
            float da = 0.0f, db = 0.0f;
            {
                const uint4 x0 = s_mid_u4[0u * blk_stride + blk];
                if (v0) da = m5_e2m1x8_bf16x8_fma(0.0f, wa.x, x0);
                if (v1) db = m5_e2m1x8_bf16x8_fma(0.0f, wb.x, x0);
            }
            {
                const uint4 x1 = s_mid_u4[1u * blk_stride + blk];
                if (v0) da = m5_e2m1x8_bf16x8_fma(da, wa.y, x1);
                if (v1) db = m5_e2m1x8_bf16x8_fma(db, wb.y, x1);
            }
            {
                const uint4 x2 = s_mid_u4[2u * blk_stride + blk];
                if (v0) da = m5_e2m1x8_bf16x8_fma(da, wa.z, x2);
                if (v1) db = m5_e2m1x8_bf16x8_fma(db, wb.z, x2);
            }
            {
                const uint4 x3 = s_mid_u4[3u * blk_stride + blk];
                if (v0) da = m5_e2m1x8_bf16x8_fma(da, wa.w, x3);
                if (v1) db = m5_e2m1x8_bf16x8_fma(db, wb.w, x3);
            }
            if (v0) acc0 = fmaf(da, sca, acc0);
            if (v1) acc1 = fmaf(db, scb, acc1);
        }
    }

    m5_pdl_launch_dependents();

    const float s0 = v0 ? warp_sum(acc0) : 0.0f;
    const float s1 = v1 ? warp_sum(acc1) : 0.0f;

    if (lane == 0u) {
        __nv_bfloat16* dst = g_m5_t1_down_partials + (size_t)r * latent_dim + row0;
        if (v0) dst[0] = __float2bfloat16_rn(s0);
        if (v1) dst[1] = __float2bfloat16_rn(s1);
    }
}

__global__ void __launch_bounds__(256) k_m5_expert_down_mxfp4_t1_reduce(
    __nv_bfloat16* __restrict__ out_latent,
    uint32_t top_k, uint32_t latent_dim)
{
    const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    m5_pdl_wait();
    if (((latent_dim & 7u) == 0u) && (((uintptr_t)out_latent & 15u) == 0u)) {
        const uint32_t vcols = latent_dim >> 3;
        if (tid >= vcols) return;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
        const uint4* src_u4 = reinterpret_cast<const uint4*>(g_m5_t1_down_partials);
        for (uint32_t r = 0u; r < top_k; ++r) {
            const uint4 v = m5_pdl_ld_u4(src_u4 + (size_t)r * vcols + tid);
            a0 += bf16x2_lo_f32(v.x); a1 += bf16x2_hi_f32(v.x);
            a2 += bf16x2_lo_f32(v.y); a3 += bf16x2_hi_f32(v.y);
            a4 += bf16x2_lo_f32(v.z); a5 += bf16x2_hi_f32(v.z);
            a6 += bf16x2_lo_f32(v.w); a7 += bf16x2_hi_f32(v.w);
        }
        m5_pdl_launch_dependents();
        const uint2 lo = pack_bf16x4(make_float4(a0, a1, a2, a3));
        const uint2 hi = pack_bf16x4(make_float4(a4, a5, a6, a7));
        reinterpret_cast<uint4*>(out_latent)[tid] = make_uint4(lo.x, lo.y, hi.x, hi.y);
        return;
    }
    if (tid >= latent_dim) return;

    float total = 0.0f;
    for (uint32_t r = 0u; r < top_k; ++r) {
        total += __bfloat162float(m5_pdl_ld_bf16(g_m5_t1_down_partials + (size_t)r * latent_dim + tid));
    }
    m5_pdl_launch_dependents();
    out_latent[tid] = __float2bfloat16_rn(total);
}

template <M5WeightFormat FMT, bool USE_SMEM>
__global__ void __launch_bounds__(128) k_m5_expert_down_sum(
    const __nv_bfloat16* __restrict__ mid_in,
    const void* __restrict__ down_data,
    const uint8_t* __restrict__ down_scale,
    const float* __restrict__ down_scale_f32,
    const float* __restrict__ down_scale2,
    const int32_t* __restrict__ topk_ids,
    __nv_bfloat16* __restrict__ out_latent,
    uint32_t T, uint32_t top_k, uint32_t latent_dim, uint32_t inter_dim)
{
    const uint32_t t = blockIdx.y;
    if (t >= T) return;

    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t row0    = (blockIdx.x * 4u + warp_id) * 2u;
    const bool     valid0  = (row0 < latent_dim);
    const bool     valid1  = (row0 + 1u < latent_dim);

    extern __shared__ uint4 s_mid_u4[];

    const uint64_t l2_pol     = l2_evict_first_policy();
    const uint32_t n_blk32    = inter_dim >> 5;
    const uint32_t blk_stride = m5_moe_blk_stride(n_blk32);
    float total0 = 0.0f;
    float total1 = 0.0f;

    m5_pdl_wait();

    for (uint32_t r = 0u; r < top_k; ++r) {
        const uint32_t assign = t * top_k + r;
        const int32_t  e      = m5_pdl_ld_i32(topk_ids + assign);
        const __nv_bfloat16* x_global = mid_in + (uint64_t)assign * inter_dim;
        const bool x_aligned16 = (((uintptr_t)x_global & 15u) == 0u);

        if constexpr (USE_SMEM) {
            if constexpr (FMT == M5_WEIGHT_MXFP4) {
                if (((inter_dim & 31u) == 0u) && x_aligned16 && (((uintptr_t)down_data & 15u) == 0u)) {
                    load_bf16_mxfp4_smem_transposed(x_global, s_mid_u4, inter_dim, blk_stride);
                } else {
                    load_bf16_vec_to_smem(x_global, reinterpret_cast<__nv_bfloat16*>(s_mid_u4), inter_dim);
                }
            } else {
                load_bf16_vec_to_smem(x_global, reinterpret_cast<__nv_bfloat16*>(s_mid_u4), inter_dim);
            }
            __syncthreads();
        }

        float part0 = 0.0f, part1 = 0.0f;
        dot_expert_2rows<FMT, USE_SMEM>(
            x_global, s_mid_u4, down_data, down_scale, down_scale_f32, down_scale2,
            e, latent_dim, row0, valid0, valid1,
            inter_dim, blk_stride, lane, l2_pol, x_aligned16, part0, part1);

        if (lane == 0u) {
            if (valid0) total0 += __bfloat162float(__float2bfloat16_rn(part0));
            if (valid1) total1 += __bfloat162float(__float2bfloat16_rn(part1));
        }

        if constexpr (USE_SMEM) {
            if (r + 1u < top_k) __syncthreads();
        }
    }

    m5_pdl_launch_dependents();
    if (lane == 0u) {
        if (valid0) out_latent[(uint64_t)t * latent_dim + row0]      = __float2bfloat16_rn(total0);
        if (valid1) out_latent[(uint64_t)t * latent_dim + row0 + 1u] = __float2bfloat16_rn(total1);
    }
}

/* ============================================================================
 * 5. T = 2..32 Active-Expert Deduplicated MXFP4 MoE (100% CUDA Graph Safe)
 *    - Step 1 (k_m5_moe_dedup_small_t): Parallel 256-thread SMEM histogram +
 *      2-bucket prefix sum (heavy cnt>=2 tiles first, cnt==1 tiles last to eliminate
 *      tail stragglers) + parallel scatter (~3-4 us vs 38.6 us serial!).
 *    - Step 2 (k_m5_expert_up_mxfp4_hmma<N_TILE>): Single-pass SM121 HMMA.16816
 *      (M_TILE=64, K_TILE=128, N_TILE=8 or 16, 4-8 KiB SMEM, 0 idle lanes, coalesced STG.128!).
 *    - Step 3 (k_m5_expert_down_mxfp4_hmma<N_TILE>): Single-pass SM121 HMMA.16816
 *      (M_TILE=64, K_TILE=128, N_TILE=8 or 16, 4-8 KiB SMEM vs 32 KiB, coalesced atomicAdd!).
 *    - Fallback SIMT dedup kernels for small synthetic shapes where (dim & 127) != 0.
 *    - Step 4 (k_m5_moe_acc_f32_to_bf16): Vectorized FP32 -> BF16 cast.
 * ============================================================================ */

/* Parallel 256-thread Active-Expert Dedup & Tile Builder (supports E <= 1024, P <= 320).
 * mode == 0: legacy 2-bucket layout (all tiles in [0..tot-1], heavy cnt>=2 first, light cnt==1 last;
 *            also mirrors [0..tot-1] into bucket 0 for 1-bucket HMMA fallback).
 * mode == 1: 3-bucket layout for T=2..4 exact SIMT256 (bucket 0 empty, bucket 1 = cnt 2..4, bucket 2 = cnt==1).
 * mode == 2: 3-bucket layout for T=5..32 dynamic-M (bucket 0 = cnt>=5 HMMA, bucket 1 = cnt 2..4 SIMT256,
 *            bucket 2 = cnt==1 SIMT256; remainders of hot experts spill cleanly into bucket 1/2 with L2 reuse!). */
__global__ void __launch_bounds__(256) k_m5_moe_dedup_small_t(
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    float* __restrict__ acc_scratch,
    uint32_t T, uint32_t top_k, uint32_t E, uint32_t latent_dim,
    uint32_t tile_n,
    uint32_t mode,
    uint32_t init_up_ctr = 0u,
    uint32_t init_dn_ctr = 0u)
{
    __shared__ uint32_t s_cnt[M5_DEDUP_MAX_E];
    __shared__ uint32_t s_mid_off[M5_DEDUP_MAX_E];
    __shared__ int32_t  s_ids[M5_DEDUP_MAX_U];
    __shared__ float    s_w[M5_DEDUP_MAX_U];
    __shared__ uint32_t s_pos_in_e[M5_DEDUP_MAX_U];
    __shared__ uint32_t s_warp_mid[8];
    __shared__ uint32_t s_warp_b0[8];
    __shared__ uint32_t s_warp_b1[8];
    __shared__ uint32_t s_warp_b2[8];
    __shared__ uint32_t s_off_b1;
    __shared__ uint32_t s_off_b2;

    const uint32_t tid  = threadIdx.x;
    const uint32_t wid  = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t P    = T * top_k;

    /* 1. Zero expert histogram on CTA 0 (independent of producer!), then wait for producer before
     *    touching acc_scratch / topk_ids / topk_weights / work counters (100% PDL race-free!). */
    if (blockIdx.x == 0u) {
        for (uint32_t e = tid; e < E; e += 256u) {
            s_cnt[e] = 0u;
        }
    }
    m5_pdl_wait();

    /* 2. Multi-CTA cooperative zero of FP32 acc_scratch[T * latent_dim]. */
    const uint32_t total_acc = T * latent_dim;
    const uint32_t gtid      = blockIdx.x * 256u + tid;
    const uint32_t gstride   = gridDim.x * 256u;
    if (((total_acc & 3u) == 0u) && (((uintptr_t)acc_scratch & 15u) == 0u)) {
        float4* dst4 = reinterpret_cast<float4*>(acc_scratch);
        const uint32_t n4 = total_acc >> 2;
        for (uint32_t i = gtid; i < n4; i += gstride) {
            dst4[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
    } else {
        for (uint32_t i = gtid; i < total_acc; i += gstride) {
            acc_scratch[i] = 0.0f;
        }
    }

    if (blockIdx.x != 0u) return;

    if (tid == 0u) {
        g_m5_dedup_work_ctr[0] = init_up_ctr;
        g_m5_dedup_work_ctr[1] = init_dn_ctr;
    }
    for (uint32_t p = tid; p < P; p += 256u) {
        s_ids[p] = m5_pdl_ld_i32(topk_ids + p);
        s_w[p]   = m5_pdl_ld_f32(topk_weights + p);
    }
    __syncthreads();

    /* 3. Parallel SMEM histogram (assigns unique per-expert slot to every route p). */
    for (uint32_t p = tid; p < P; p += 256u) {
        const int32_t e = s_ids[p];
        if (e >= 0 && (uint32_t)e < E) {
            s_pos_in_e[p] = atomicAdd(&s_cnt[(uint32_t)e], 1u);
        } else {
            s_pos_in_e[p] = 0u;
        }
    }
    __syncthreads();

    /* 4. Parallel 8-warp prefix sum over e = 0..E-1 (4 contiguous experts per thread for E <= 1024). */
    const uint32_t e_base = tid * 4u;
    uint32_t c_loc[4]  = {0u, 0u, 0u, 0u};
    uint32_t b0_loc[4] = {0u, 0u, 0u, 0u};
    uint32_t b1_loc[4] = {0u, 0u, 0u, 0u};
    uint32_t b2_loc[4] = {0u, 0u, 0u, 0u};
    uint32_t sum_c = 0u, sum_b0 = 0u, sum_b1 = 0u, sum_b2 = 0u;

    #pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        const uint32_t e = e_base + j;
        if (e < E) {
            const uint32_t c = s_cnt[e];
            c_loc[j] = c;
            if (c > 0u) {
                if (mode == 2u) {
                    const uint32_t nf  = c / tile_n;
                    const uint32_t rem = c - nf * tile_n;
                    b0_loc[j] = nf + ((rem >= 5u) ? 1u : 0u);
                    b1_loc[j] = (rem >= 2u && rem <= 4u) ? 1u : 0u;
                    b2_loc[j] = (rem == 1u) ? 1u : 0u;
                } else if (mode == 1u) {
                    const uint32_t nf  = c / tile_n; /* tile_n = 4 */
                    const uint32_t rem = c - nf * tile_n;
                    b0_loc[j] = 0u;
                    b1_loc[j] = nf + ((rem >= 2u) ? 1u : 0u);
                    b2_loc[j] = (rem == 1u) ? 1u : 0u;
                } else {
                    if (c >= 2u) b0_loc[j] = (c + tile_n - 1u) / tile_n;
                    else         b2_loc[j] = 1u;
                }
            }
            sum_c  += c;
            sum_b0 += b0_loc[j];
            sum_b1 += b1_loc[j];
            sum_b2 += b2_loc[j];
        }
    }

    uint32_t scan_c = sum_c, scan_b0 = sum_b0, scan_b1 = sum_b1, scan_b2 = sum_b2;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const uint32_t oc  = __shfl_up_sync(0xffffffffu, scan_c,  off);
        const uint32_t o0  = __shfl_up_sync(0xffffffffu, scan_b0, off);
        const uint32_t o1  = __shfl_up_sync(0xffffffffu, scan_b1, off);
        const uint32_t o2  = __shfl_up_sync(0xffffffffu, scan_b2, off);
        if (lane >= (uint32_t)off) {
            scan_c  += oc;
            scan_b0 += o0;
            scan_b1 += o1;
            scan_b2 += o2;
        }
    }

    if (lane == 31u) {
        s_warp_mid[wid] = scan_c;
        s_warp_b0[wid]  = scan_b0;
        s_warp_b1[wid]  = scan_b1;
        s_warp_b2[wid]  = scan_b2;
    }
    __syncthreads();

    if (wid == 0u) {
        uint32_t wc = (lane < 8u) ? s_warp_mid[lane] : 0u;
        uint32_t w0 = (lane < 8u) ? s_warp_b0[lane]  : 0u;
        uint32_t w1 = (lane < 8u) ? s_warp_b1[lane]  : 0u;
        uint32_t w2 = (lane < 8u) ? s_warp_b2[lane]  : 0u;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            const uint32_t oc = __shfl_up_sync(0xffffffffu, wc, off);
            const uint32_t o0 = __shfl_up_sync(0xffffffffu, w0, off);
            const uint32_t o1 = __shfl_up_sync(0xffffffffu, w1, off);
            const uint32_t o2 = __shfl_up_sync(0xffffffffu, w2, off);
            if (lane >= (uint32_t)off) {
                wc += oc; w0 += o0; w1 += o1; w2 += o2;
            }
        }
        if (lane < 8u) {
            s_warp_mid[lane] = wc;
            s_warp_b0[lane]  = w0;
            s_warp_b1[lane]  = w1;
            s_warp_b2[lane]  = w2;
        }
        if (lane == 7u) {
            const uint32_t tot_raw = w0 + w1 + w2;
            const uint32_t tot     = (tot_raw <= M5_DEDUP_MAX_U) ? tot_raw : M5_DEDUP_MAX_U;
            const uint32_t c0      = (w0 <= M5_DEDUP_MAX_U) ? w0 : M5_DEDUP_MAX_U;
            const uint32_t o1      = c0;
            const uint32_t c1      = (o1 + w1 <= M5_DEDUP_MAX_U) ? w1 : (M5_DEDUP_MAX_U - o1);
            const uint32_t o2      = o1 + c1;
            const uint32_t c2      = (o2 + w2 <= M5_DEDUP_MAX_U) ? w2 : (M5_DEDUP_MAX_U - o2);

            s_off_b1          = o1;
            s_off_b2          = o2;
            g_m5_dedup_num[0] = tot;
            g_m5_dedup_num[1] = c0;
            if (mode == 0u) {
                g_m5_dedup_b_off[0] = 0u;  g_m5_dedup_b_cnt[0] = tot;
                g_m5_dedup_b_off[1] = tot; g_m5_dedup_b_cnt[1] = 0u;
                g_m5_dedup_b_off[2] = tot; g_m5_dedup_b_cnt[2] = 0u;
            } else {
                g_m5_dedup_b_off[0] = 0u; g_m5_dedup_b_cnt[0] = c0;
                g_m5_dedup_b_off[1] = o1; g_m5_dedup_b_cnt[1] = c1;
                g_m5_dedup_b_off[2] = o2; g_m5_dedup_b_cnt[2] = c2;
            }
        }
    }
    __syncthreads();

    uint32_t base_c  = (wid > 0u ? s_warp_mid[wid - 1u] : 0u) + (scan_c  - sum_c);
    uint32_t base_b0 = (wid > 0u ? s_warp_b0[wid - 1u]  : 0u) + (scan_b0 - sum_b0);
    uint32_t base_b1 = s_off_b1 + (wid > 0u ? s_warp_b1[wid - 1u] : 0u) + (scan_b1 - sum_b1);
    uint32_t base_b2 = s_off_b2 + (wid > 0u ? s_warp_b2[wid - 1u] : 0u) + (scan_b2 - sum_b2);

    #pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        const uint32_t e = e_base + j;
        if (e < E) {
            const uint32_t c = c_loc[j];
            s_mid_off[e] = base_c;
            if (c > 0u) {
                const uint32_t n0 = b0_loc[j];
                const uint32_t n1 = b1_loc[j];
                const uint32_t n2 = b2_loc[j];
                uint32_t tb = 0u;
                for (uint32_t k = 0u; k < n0; ++k) {
                    const uint32_t tile_id = base_b0 + k;
                    const uint32_t rem     = c - tb;
                    const uint32_t c_tile  = (rem < tile_n) ? rem : tile_n;
                    const bool     is_last = (k + 1u == n0) && (n1 == 0u) && (n2 == 0u);
                    if (tile_id < M5_DEDUP_MAX_U) {
                        g_m5_dedup_tile_e[tile_id]   = (e & 0x7FFFu) | (is_last ? 0x8000u : 0u);
                        g_m5_dedup_tile_cnt[tile_id] = c_tile;
                        g_m5_dedup_tile_off[tile_id] = base_c + tb;
                    }
                    tb += c_tile;
                }
                base_b0 += n0;

                for (uint32_t k = 0u; k < n1; ++k) {
                    const uint32_t tile_id = base_b1 + k;
                    const uint32_t rem     = c - tb;
                    const uint32_t cap     = (mode == 2u) ? 4u : tile_n;
                    const uint32_t c_tile  = (rem < cap) ? rem : cap;
                    const bool     is_last = (k + 1u == n1) && (n2 == 0u);
                    if (tile_id < M5_DEDUP_MAX_U) {
                        g_m5_dedup_tile_e[tile_id]   = (e & 0x7FFFu) | (is_last ? 0x8000u : 0u);
                        g_m5_dedup_tile_cnt[tile_id] = c_tile;
                        g_m5_dedup_tile_off[tile_id] = base_c + tb;
                    }
                    tb += c_tile;
                }
                base_b1 += n1;

                if (n2 > 0u) {
                    if (base_b2 < M5_DEDUP_MAX_U) {
                        g_m5_dedup_tile_e[base_b2]   = (e & 0x7FFFu) | 0x8000u;
                        g_m5_dedup_tile_cnt[base_b2] = 1u;
                        g_m5_dedup_tile_off[base_b2] = base_c + tb;
                    }
                    base_b2 += 1u;
                }
            }
            base_c += c;
        }
    }
    __syncthreads();
    m5_pdl_launch_dependents();

    /* 5. Parallel scatter of (token_id, routing_weight) into flat sorted tables [0..P-1]. */
    for (uint32_t p = tid; p < P; p += 256u) {
        const int32_t e = s_ids[p];
        if (e >= 0 && (uint32_t)e < E) {
            const uint32_t idx = s_mid_off[(uint32_t)e] + s_pos_in_e[p];
            if (idx < M5_DEDUP_MAX_U) {
                g_m5_dedup_sorted_tok[idx] = p / top_k;
                g_m5_dedup_sorted_w[idx]   = s_w[p];
            }
        }
    }
}

/* Single-pass SM121 HMMA.16816 MXFP4 Up-Proj for T = 5..32:
 *   - M_TILE = 64 (4 warps x 16 rows/warp), K_TILE = 128 (128b LDG) or 256 (256b = 128B cache-line LDG!)
 *   - N_TILE = 8 or 16, 0% idle lanes on latent_dim=768/1536, coalesced STG.128 mid_out epilogue! */
template <int N_TILE, int K_TILE>
__global__ void __launch_bounds__(128, (N_TILE == 8) ? 8 : 6) k_m5_expert_up_mxfp4_hmma(
    const __nv_bfloat16* __restrict__ x_latent,
    const uint8_t* __restrict__ up_data,
    const uint8_t* __restrict__ up_scale,
    __nv_bfloat16* __restrict__ mid_out,
    uint32_t latent_dim, uint32_t inter_dim,
    float clamp_val)
{
    static_assert(N_TILE == 8 || N_TILE == 16, "N_TILE must be 8 or 16");
    static_assert(K_TILE == 128 || K_TILE == 256, "K_TILE must be 128 or 256");

    const uint32_t local_tid = blockIdx.y;
    if (local_tid >= g_m5_dedup_b_cnt[0]) return;
    const uint32_t tile_id = g_m5_dedup_b_off[0] + local_tid;

    const uint32_t e_pack  = g_m5_dedup_tile_e[tile_id];
    const uint32_t e       = e_pack & 0x7FFFu;
    const bool     evict_w = ((e_pack & 0x8000u) != 0u);
    const uint32_t cnt     = g_m5_dedup_tile_cnt[tile_id];
    const uint32_t off     = g_m5_dedup_tile_off[tile_id];
    if (cnt == 0u) return;

    constexpr uint32_t M_TILE    = 64u;
    constexpr uint32_t N_SUB     = (uint32_t)N_TILE / 8u;
    constexpr uint32_t K_U4      = (uint32_t)K_TILE >> 3;  /* 16 or 32 uint4s/tok */
    constexpr uint32_t K_U4_LOG2 = (K_TILE == 256) ? 5u : 4u;
    constexpr uint32_t TOTAL_XU4 = (uint32_t)N_TILE * K_U4;
    constexpr uint32_t X_ITERS   = TOTAL_XU4 / 128u; /* 1, 2, or 4 */
    constexpr uint32_t X_HALF_IT = (8u * K_U4) / 128u; /* iters covering first 8 tokens */

    const uint32_t tid     = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane    = tid & 31u;
    const uint32_t g       = lane >> 2;
    const uint32_t t       = lane & 3u;
    const uint32_t bm0     = blockIdx.x * M_TILE;

    __shared__ uint32_t s_tok[N_TILE];
    __shared__ float    s_w[N_TILE];
    __shared__ union {
        alignas(16) uint4         s_x[2][N_TILE][K_U4];
        alignas(16) __nv_bfloat16 s_out[N_TILE][M_TILE + 8u];
    } sm;

    if (tid < (uint32_t)N_TILE) {
        if (tid < cnt) {
            s_tok[tid] = g_m5_dedup_sorted_tok[off + tid];
            s_w[tid]   = g_m5_dedup_sorted_w[off + tid];
        } else {
            s_tok[tid] = 0u;
            s_w[tid]   = 0.0f;
        }
    }
    __syncthreads();

    float d0[N_SUB], d1[N_SUB], d2[N_SUB], d3[N_SUB];
    #pragma unroll
    for (uint32_t in = 0u; in < N_SUB; ++in) {
        d0[in] = 0.0f; d1[in] = 0.0f; d2[in] = 0.0f; d3[in] = 0.0f;
    }

    const uint64_t l2_pol   = m5_moe_l2_policy(evict_w);
    const uint32_t half_k   = latent_dim >> 1;
    const uint32_t n_blk32  = latent_dim >> 5;
    const uint32_t n_ktiles = (K_TILE == 256) ? (latent_dim >> 8) : (latent_dim >> 7);
    const bool     use_hi   = (N_TILE == 16) && (cnt > 8u);

    const uint32_t r0       = bm0 + warp_id * 16u + g;
    const uint32_t r1       = r0 + 8u;
    const bool     v0       = (r0 < inter_dim);
    const bool     v1       = (r1 < inter_dim);

    const uint32_t lane_w_off = (K_TILE == 256) ? (t << 5) : (t << 4);
    const uint8_t* w0_base  = v0 ? (up_data  + ((uint64_t)e * inter_dim + r0) * half_k  + lane_w_off) : up_data;
    const uint8_t* w1_base  = v1 ? (up_data  + ((uint64_t)e * inter_dim + r1) * half_k  + lane_w_off) : up_data;
    const uint8_t* s0_base  = v0 ? (up_scale + ((uint64_t)e * inter_dim + r0) * n_blk32)              : up_scale;
    const uint8_t* s1_base  = v1 ? (up_scale + ((uint64_t)e * inter_dim + r1) * n_blk32)              : up_scale;
    const bool     s_al4    = (((uintptr_t)up_scale & 3u) == 0u);

    auto issue_x = [&](uint32_t st, uint32_t ki) {
        const uint32_t k_base = (K_TILE == 256) ? (ki << 8) : (ki << 7);
        #pragma unroll
        for (uint32_t it = 0u; it < X_ITERS; ++it) {
            if (it >= X_HALF_IT && !use_hi) break;
            const uint32_t idx = tid + it * 128u;
            const uint32_t c   = idx & (K_U4 - 1u);
            const uint32_t tok = idx >> K_U4_LOG2;
            const bool     vx  = (tok < cnt);
            const uint32_t gt  = s_tok[tok];
            cp_async_ca_16(&sm.s_x[st][tok][m5_moe_swiz_x128(tok, c)],
                           vx ? (x_latent + (uint64_t)gt * latent_dim + k_base + (c << 3)) : x_latent,
                           vx ? 16 : 0);
        }
        cp_async_commit();
    };

    const uint32_t ldm_tok_x2   = lane & 7u;
    const uint32_t ldm_tok_x4   = (lane & 7u) + ((lane >> 4) * 8u);
    const uint32_t ldm_c16_half = (lane >> 3) & 1u;

    if (n_ktiles > 0u) {
        issue_x(0u, 0u);
    }

    auto ld_s4 = [&](const uint8_t* sb, uint32_t soff) -> uint32_t {
        if (s_al4) return ld_nc_u32(sb + soff);
        return (uint32_t)sb[soff]
             | ((uint32_t)sb[soff + 1u] << 8)
             | ((uint32_t)sb[soff + 2u] << 16)
             | ((uint32_t)sb[soff + 3u] << 24);
    };

    auto run_blk4_packed = [&](uint32_t st, const uint4& w0_in, const uint4& w1_in,
                               uint32_t s0_a, uint32_t s0_b, uint32_t s1_a, uint32_t s1_b,
                               bool odd_half, uint32_t c_base_off, uint32_t c_stride) {
        uint32_t p0[4], p1[4];
        m5_moe_repack_mxfp4_k128(w0_in, t, p0[0], p0[1], p0[2], p0[3]);
        m5_moe_repack_mxfp4_k128(w1_in, t, p1[0], p1[1], p1[2], p1[3]);

        #pragma unroll
        for (uint32_t b = 0u; b < 4u; ++b) {
            uint8_t sb0, sb1;
            if constexpr (K_TILE == 256) {
                const uint32_t s0_w = (b < 2u) ? s0_a : s0_b;
                const uint32_t s1_w = (b < 2u) ? s1_a : s1_b;
                const uint32_t sh   = ((b & 1u) * 16u) + (odd_half ? 8u : 0u);
                sb0 = (uint8_t)((s0_w >> sh) & 0xFFu);
                sb1 = (uint8_t)((s1_w >> sh) & 0xFFu);
            } else {
                const uint32_t sh = b * 8u;
                sb0 = (uint8_t)((s0_a >> sh) & 0xFFu);
                sb1 = (uint8_t)((s1_a >> sh) & 0xFFu);
            }
            const uint32_t sc0 = m5_moe_ue8m0_to_bf16x2(sb0);
            const uint32_t sc1 = m5_moe_ue8m0_to_bf16x2(sb1);
            uint32_t e0_0, e0_1, e0_2, e0_3;
            uint32_t e1_0, e1_1, e1_2, e1_3;
            e2m1x8_to_bf16x2x4_sm121(p0[b], e0_0, e0_1, e0_2, e0_3);
            e2m1x8_to_bf16x2x4_sm121(p1[b], e1_0, e1_1, e1_2, e1_3);

            {
                const uint32_t a0  = m5_moe_mul_bf16x2(e0_0, sc0);
                const uint32_t a2  = m5_moe_mul_bf16x2(e0_1, sc0);
                const uint32_t a1  = m5_moe_mul_bf16x2(e1_0, sc1);
                const uint32_t a3  = m5_moe_mul_bf16x2(e1_1, sc1);
                const uint32_t c16 = c_base_off + b * c_stride + ldm_c16_half;
                if (use_hi) {
                    uint32_t b0_0, b1_0, b0_1, b1_1;
                    m5_moe_ldmatrix_x4(b0_0, b1_0, b0_1, b1_1,
                                       &sm.s_x[st][ldm_tok_x4][m5_moe_swiz_x128(ldm_tok_x4, c16)]);
                    m5_moe_mma_m16n8k16_bf16_f32(d0[0], d1[0], d2[0], d3[0], a0, a1, a2, a3, b0_0, b1_0);
                    if constexpr (N_TILE == 16) {
                        m5_moe_mma_m16n8k16_bf16_f32(d0[1], d1[1], d2[1], d3[1], a0, a1, a2, a3, b0_1, b1_1);
                    }
                } else {
                    uint32_t b0_0, b1_0;
                    m5_moe_ldmatrix_x2(b0_0, b1_0,
                                       &sm.s_x[st][ldm_tok_x2][m5_moe_swiz_x128(ldm_tok_x2, c16)]);
                    m5_moe_mma_m16n8k16_bf16_f32(d0[0], d1[0], d2[0], d3[0], a0, a1, a2, a3, b0_0, b1_0);
                }
            }
            {
                const uint32_t a0  = m5_moe_mul_bf16x2(e0_2, sc0);
                const uint32_t a2  = m5_moe_mul_bf16x2(e0_3, sc0);
                const uint32_t a1  = m5_moe_mul_bf16x2(e1_2, sc1);
                const uint32_t a3  = m5_moe_mul_bf16x2(e1_3, sc1);
                const uint32_t c16 = c_base_off + b * c_stride + 2u + ldm_c16_half;
                if (use_hi) {
                    uint32_t b0_0, b1_0, b0_1, b1_1;
                    m5_moe_ldmatrix_x4(b0_0, b1_0, b0_1, b1_1,
                                       &sm.s_x[st][ldm_tok_x4][m5_moe_swiz_x128(ldm_tok_x4, c16)]);
                    m5_moe_mma_m16n8k16_bf16_f32(d0[0], d1[0], d2[0], d3[0], a0, a1, a2, a3, b0_0, b1_0);
                    if constexpr (N_TILE == 16) {
                        m5_moe_mma_m16n8k16_bf16_f32(d0[1], d1[1], d2[1], d3[1], a0, a1, a2, a3, b0_1, b1_1);
                    }
                } else {
                    uint32_t b0_0, b1_0;
                    m5_moe_ldmatrix_x2(b0_0, b1_0,
                                       &sm.s_x[st][ldm_tok_x2][m5_moe_swiz_x128(ldm_tok_x2, c16)]);
                    m5_moe_mma_m16n8k16_bf16_f32(d0[0], d1[0], d2[0], d3[0], a0, a1, a2, a3, b0_0, b1_0);
                }
            }
        }
    };

    for (uint32_t ki = 0u; ki < n_ktiles; ++ki) {
        const uint32_t st = ki & 1u;

        if constexpr (K_TILE == 256) {
            const uint32_t kb    = ki << 7; /* 128B full cache line per row! */
            const uint32_t s_off = ki << 3; /* 8 scale bytes per K_TILE=256 */
            uint4 w0a = make_uint4(0u, 0u, 0u, 0u), w0b = make_uint4(0u, 0u, 0u, 0u);
            uint4 w1a = make_uint4(0u, 0u, 0u, 0u), w1b = make_uint4(0u, 0u, 0u, 0u);
            uint32_t s0_lo = 0u, s0_hi = 0u, s1_lo = 0u, s1_hi = 0u;
            if (v0) {
                m5_ld_evict_first_256b(w0_base + kb, l2_pol, w0a, w0b);
                s0_lo = ld_s4(s0_base, s_off);
                s0_hi = ld_s4(s0_base, s_off + 4u);
            }
            if (v1) {
                m5_ld_evict_first_256b(w1_base + kb, l2_pol, w1a, w1b);
                s1_lo = ld_s4(s1_base, s_off);
                s1_hi = ld_s4(s1_base, s_off + 4u);
            }

            cp_async_wait_all();
            __syncthreads();
            if (ki + 1u < n_ktiles) issue_x(st ^ 1u, ki + 1u);

            run_blk4_packed(st, w0a, w1a, s0_lo, s0_hi, s1_lo, s1_hi, false, 0u, 8u);
            run_blk4_packed(st, w0b, w1b, s0_lo, s0_hi, s1_lo, s1_hi, true,  4u, 8u);
        } else {
            const uint32_t kb    = ki << 6;
            const uint32_t s_off = ki << 2;
            uint4 w0 = v0 ? m5_ld_evict_first_128b(w0_base + kb, l2_pol) : make_uint4(0u, 0u, 0u, 0u);
            uint4 w1 = v1 ? m5_ld_evict_first_128b(w1_base + kb, l2_pol) : make_uint4(0u, 0u, 0u, 0u);
            uint32_t s0_pack = v0 ? ld_s4(s0_base, s_off) : 0u;
            uint32_t s1_pack = v1 ? ld_s4(s1_base, s_off) : 0u;

            cp_async_wait_all();
            __syncthreads();
            if (ki + 1u < n_ktiles) issue_x(st ^ 1u, ki + 1u);

            run_blk4_packed(st, w0, w1, s0_pack, 0u, s1_pack, 0u, false, 0u, 4u);
        }
    }

    __syncthreads();

    /* Epilogue: BF16 round -> Clamped ReLU² -> BF16 round -> * rw -> BF16 -> SMEM -> Coalesced STG.128! */
    const uint32_t lr0 = warp_id * 16u + g;
    const uint32_t lr1 = lr0 + 8u;
    #pragma unroll
    for (uint32_t in = 0u; in < N_SUB; ++in) {
        if (in == 1u && !use_hi) break;
        const uint32_t ta = in * 8u + t * 2u;
        const uint32_t tb = ta + 1u;
        if (ta < cnt) {
            const float rw = s_w[ta];
            const float x0 = __bfloat162float(__float2bfloat16_rn(d0[in]));
            const float a0 = __bfloat162float(__float2bfloat16_rn(dev_clamped_relu2(x0, clamp_val)));
            sm.s_out[ta][lr0] = __float2bfloat16_rn(a0 * rw);
            const float x2 = __bfloat162float(__float2bfloat16_rn(d2[in]));
            const float a2 = __bfloat162float(__float2bfloat16_rn(dev_clamped_relu2(x2, clamp_val)));
            sm.s_out[ta][lr1] = __float2bfloat16_rn(a2 * rw);
        }
        if (tb < cnt) {
            const float rw = s_w[tb];
            const float x1 = __bfloat162float(__float2bfloat16_rn(d1[in]));
            const float a1 = __bfloat162float(__float2bfloat16_rn(dev_clamped_relu2(x1, clamp_val)));
            sm.s_out[tb][lr0] = __float2bfloat16_rn(a1 * rw);
            const float x3 = __bfloat162float(__float2bfloat16_rn(d3[in]));
            const float a3 = __bfloat162float(__float2bfloat16_rn(dev_clamped_relu2(x3, clamp_val)));
            sm.s_out[tb][lr1] = __float2bfloat16_rn(a3 * rw);
        }
    }
    __syncthreads();

    const uint32_t total_v8 = cnt * 8u;
    if (tid < total_v8) {
        const uint32_t tok = tid >> 3;
        const uint32_t c8  = tid & 7u;
        const uint32_t gm  = bm0 + (c8 << 3);
        if (gm + 8u <= inter_dim) {
            *reinterpret_cast<uint4*>(mid_out + (uint64_t)(off + tok) * inter_dim + gm) =
                *reinterpret_cast<const uint4*>(&sm.s_out[tok][c8 << 3]);
        } else if (gm < inter_dim) {
            for (uint32_t j = 0u; j < 8u && gm + j < inter_dim; ++j) {
                mid_out[(uint64_t)(off + tok) * inter_dim + gm + j] = sm.s_out[tok][(c8 << 3) + j];
            }
        }
    }
}

/* Single-pass SM121 HMMA.16816 MXFP4 Down-Proj for T = 5..32:
 *   - M_TILE = 64, K_TILE = 128 or 256 (256b = 128B full cache line LDG, half the barriers!)
 *   - Coalesced warp-wide BF16-rounded partial FP32 atomicAdd into acc_scratch[T, latent_dim]. */
template <int N_TILE, int K_TILE>
__global__ void __launch_bounds__(128, (N_TILE == 8) ? 8 : 6) k_m5_expert_down_mxfp4_hmma(
    const __nv_bfloat16* __restrict__ mid_in,
    const uint8_t* __restrict__ down_data,
    const uint8_t* __restrict__ down_scale,
    float* __restrict__ acc_scratch,
    uint32_t latent_dim, uint32_t inter_dim)
{
    static_assert(N_TILE == 8 || N_TILE == 16, "N_TILE must be 8 or 16");
    static_assert(K_TILE == 128 || K_TILE == 256, "K_TILE must be 128 or 256");

    const uint32_t local_tid = blockIdx.y;
    if (local_tid >= g_m5_dedup_b_cnt[0]) return;
    const uint32_t tile_id = g_m5_dedup_b_off[0] + local_tid;

    const uint32_t e_pack  = g_m5_dedup_tile_e[tile_id];
    const uint32_t e       = e_pack & 0x7FFFu;
    const bool     evict_w = ((e_pack & 0x8000u) != 0u);
    const uint32_t cnt     = g_m5_dedup_tile_cnt[tile_id];
    const uint32_t off     = g_m5_dedup_tile_off[tile_id];
    if (cnt == 0u) return;

    constexpr uint32_t M_TILE    = 64u;
    constexpr uint32_t N_SUB     = (uint32_t)N_TILE / 8u;
    constexpr uint32_t K_U4      = (uint32_t)K_TILE >> 3;
    constexpr uint32_t K_U4_LOG2 = (K_TILE == 256) ? 5u : 4u;
    constexpr uint32_t TOTAL_XU4 = (uint32_t)N_TILE * K_U4;
    constexpr uint32_t X_ITERS   = TOTAL_XU4 / 128u;
    constexpr uint32_t X_HALF_IT = (8u * K_U4) / 128u;

    const uint32_t tid     = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane    = tid & 31u;
    const uint32_t g       = lane >> 2;
    const uint32_t t       = lane & 3u;
    const uint32_t bm0     = blockIdx.x * M_TILE;

    __shared__ uint32_t s_tok[N_TILE];
    __shared__ union {
        alignas(16) uint4         s_x[2][N_TILE][K_U4];
        alignas(16) __nv_bfloat16 s_out[N_TILE][M_TILE + 8u];
    } sm;

    if (tid < (uint32_t)N_TILE) {
        s_tok[tid] = (tid < cnt) ? g_m5_dedup_sorted_tok[off + tid] : 0u;
    }
    __syncthreads();

    float d0[N_SUB], d1[N_SUB], d2[N_SUB], d3[N_SUB];
    #pragma unroll
    for (uint32_t in = 0u; in < N_SUB; ++in) {
        d0[in] = 0.0f; d1[in] = 0.0f; d2[in] = 0.0f; d3[in] = 0.0f;
    }

    const uint64_t l2_pol   = m5_moe_l2_policy(evict_w);
    const uint32_t half_k   = inter_dim >> 1;
    const uint32_t n_blk32  = inter_dim >> 5;
    const uint32_t n_ktiles = (K_TILE == 256) ? (inter_dim >> 8) : (inter_dim >> 7);
    const bool     use_hi   = (N_TILE == 16) && (cnt > 8u);

    const uint32_t r0       = bm0 + warp_id * 16u + g;
    const uint32_t r1       = r0 + 8u;
    const bool     v0       = (r0 < latent_dim);
    const bool     v1       = (r1 < latent_dim);

    const uint32_t lane_w_off = (K_TILE == 256) ? (t << 5) : (t << 4);
    const uint8_t* w0_base  = v0 ? (down_data  + ((uint64_t)e * latent_dim + r0) * half_k  + lane_w_off) : down_data;
    const uint8_t* w1_base  = v1 ? (down_data  + ((uint64_t)e * latent_dim + r1) * half_k  + lane_w_off) : down_data;
    const uint8_t* s0_base  = v0 ? (down_scale + ((uint64_t)e * latent_dim + r0) * n_blk32)              : down_scale;
    const uint8_t* s1_base  = v1 ? (down_scale + ((uint64_t)e * latent_dim + r1) * n_blk32)              : down_scale;
    const bool     s_al4    = (((uintptr_t)down_scale & 3u) == 0u);

    auto issue_x = [&](uint32_t st, uint32_t ki) {
        const uint32_t k_base = (K_TILE == 256) ? (ki << 8) : (ki << 7);
        #pragma unroll
        for (uint32_t it = 0u; it < X_ITERS; ++it) {
            if (it >= X_HALF_IT && !use_hi) break;
            const uint32_t idx = tid + it * 128u;
            const uint32_t c   = idx & (K_U4 - 1u);
            const uint32_t tok = idx >> K_U4_LOG2;
            const bool     vx  = (tok < cnt);
            cp_async_ca_16(&sm.s_x[st][tok][m5_moe_swiz_x128(tok, c)],
                           vx ? (mid_in + (uint64_t)(off + tok) * inter_dim + k_base + (c << 3)) : mid_in,
                           vx ? 16 : 0);
        }
        cp_async_commit();
    };

    const uint32_t ldm_tok_x2   = lane & 7u;
    const uint32_t ldm_tok_x4   = (lane & 7u) + ((lane >> 4) * 8u);
    const uint32_t ldm_c16_half = (lane >> 3) & 1u;

    if (n_ktiles > 0u) {
        issue_x(0u, 0u);
    }

    auto ld_s4 = [&](const uint8_t* sb, uint32_t soff) -> uint32_t {
        if (s_al4) return ld_nc_u32(sb + soff);
        return (uint32_t)sb[soff]
             | ((uint32_t)sb[soff + 1u] << 8)
             | ((uint32_t)sb[soff + 2u] << 16)
             | ((uint32_t)sb[soff + 3u] << 24);
    };

    auto run_blk4_packed = [&](uint32_t st, const uint4& w0_in, const uint4& w1_in,
                               uint32_t s0_a, uint32_t s0_b, uint32_t s1_a, uint32_t s1_b,
                               bool odd_half, uint32_t c_base_off, uint32_t c_stride) {
        uint32_t p0[4], p1[4];
        m5_moe_repack_mxfp4_k128(w0_in, t, p0[0], p0[1], p0[2], p0[3]);
        m5_moe_repack_mxfp4_k128(w1_in, t, p1[0], p1[1], p1[2], p1[3]);

        #pragma unroll
        for (uint32_t b = 0u; b < 4u; ++b) {
            uint8_t sb0, sb1;
            if constexpr (K_TILE == 256) {
                const uint32_t s0_w = (b < 2u) ? s0_a : s0_b;
                const uint32_t s1_w = (b < 2u) ? s1_a : s1_b;
                const uint32_t sh   = ((b & 1u) * 16u) + (odd_half ? 8u : 0u);
                sb0 = (uint8_t)((s0_w >> sh) & 0xFFu);
                sb1 = (uint8_t)((s1_w >> sh) & 0xFFu);
            } else {
                const uint32_t sh = b * 8u;
                sb0 = (uint8_t)((s0_a >> sh) & 0xFFu);
                sb1 = (uint8_t)((s1_a >> sh) & 0xFFu);
            }
            const uint32_t sc0 = m5_moe_ue8m0_to_bf16x2(sb0);
            const uint32_t sc1 = m5_moe_ue8m0_to_bf16x2(sb1);
            uint32_t e0_0, e0_1, e0_2, e0_3;
            uint32_t e1_0, e1_1, e1_2, e1_3;
            e2m1x8_to_bf16x2x4_sm121(p0[b], e0_0, e0_1, e0_2, e0_3);
            e2m1x8_to_bf16x2x4_sm121(p1[b], e1_0, e1_1, e1_2, e1_3);

            {
                const uint32_t a0  = m5_moe_mul_bf16x2(e0_0, sc0);
                const uint32_t a2  = m5_moe_mul_bf16x2(e0_1, sc0);
                const uint32_t a1  = m5_moe_mul_bf16x2(e1_0, sc1);
                const uint32_t a3  = m5_moe_mul_bf16x2(e1_1, sc1);
                const uint32_t c16 = c_base_off + b * c_stride + ldm_c16_half;
                if (use_hi) {
                    uint32_t b0_0, b1_0, b0_1, b1_1;
                    m5_moe_ldmatrix_x4(b0_0, b1_0, b0_1, b1_1,
                                       &sm.s_x[st][ldm_tok_x4][m5_moe_swiz_x128(ldm_tok_x4, c16)]);
                    m5_moe_mma_m16n8k16_bf16_f32(d0[0], d1[0], d2[0], d3[0], a0, a1, a2, a3, b0_0, b1_0);
                    if constexpr (N_TILE == 16) {
                        m5_moe_mma_m16n8k16_bf16_f32(d0[1], d1[1], d2[1], d3[1], a0, a1, a2, a3, b0_1, b1_1);
                    }
                } else {
                    uint32_t b0_0, b1_0;
                    m5_moe_ldmatrix_x2(b0_0, b1_0,
                                       &sm.s_x[st][ldm_tok_x2][m5_moe_swiz_x128(ldm_tok_x2, c16)]);
                    m5_moe_mma_m16n8k16_bf16_f32(d0[0], d1[0], d2[0], d3[0], a0, a1, a2, a3, b0_0, b1_0);
                }
            }
            {
                const uint32_t a0  = m5_moe_mul_bf16x2(e0_2, sc0);
                const uint32_t a2  = m5_moe_mul_bf16x2(e0_3, sc0);
                const uint32_t a1  = m5_moe_mul_bf16x2(e1_2, sc1);
                const uint32_t a3  = m5_moe_mul_bf16x2(e1_3, sc1);
                const uint32_t c16 = c_base_off + b * c_stride + 2u + ldm_c16_half;
                if (use_hi) {
                    uint32_t b0_0, b1_0, b0_1, b1_1;
                    m5_moe_ldmatrix_x4(b0_0, b1_0, b0_1, b1_1,
                                       &sm.s_x[st][ldm_tok_x4][m5_moe_swiz_x128(ldm_tok_x4, c16)]);
                    m5_moe_mma_m16n8k16_bf16_f32(d0[0], d1[0], d2[0], d3[0], a0, a1, a2, a3, b0_0, b1_0);
                    if constexpr (N_TILE == 16) {
                        m5_moe_mma_m16n8k16_bf16_f32(d0[1], d1[1], d2[1], d3[1], a0, a1, a2, a3, b0_1, b1_1);
                    }
                } else {
                    uint32_t b0_0, b1_0;
                    m5_moe_ldmatrix_x2(b0_0, b1_0,
                                       &sm.s_x[st][ldm_tok_x2][m5_moe_swiz_x128(ldm_tok_x2, c16)]);
                    m5_moe_mma_m16n8k16_bf16_f32(d0[0], d1[0], d2[0], d3[0], a0, a1, a2, a3, b0_0, b1_0);
                }
            }
        }
    };

    for (uint32_t ki = 0u; ki < n_ktiles; ++ki) {
        const uint32_t st = ki & 1u;

        if constexpr (K_TILE == 256) {
            const uint32_t kb    = ki << 7;
            const uint32_t s_off = ki << 3;
            uint4 w0a = make_uint4(0u, 0u, 0u, 0u), w0b = make_uint4(0u, 0u, 0u, 0u);
            uint4 w1a = make_uint4(0u, 0u, 0u, 0u), w1b = make_uint4(0u, 0u, 0u, 0u);
            uint32_t s0_lo = 0u, s0_hi = 0u, s1_lo = 0u, s1_hi = 0u;
            if (v0) {
                m5_ld_evict_first_256b(w0_base + kb, l2_pol, w0a, w0b);
                s0_lo = ld_s4(s0_base, s_off);
                s0_hi = ld_s4(s0_base, s_off + 4u);
            }
            if (v1) {
                m5_ld_evict_first_256b(w1_base + kb, l2_pol, w1a, w1b);
                s1_lo = ld_s4(s1_base, s_off);
                s1_hi = ld_s4(s1_base, s_off + 4u);
            }

            cp_async_wait_all();
            __syncthreads();
            if (ki + 1u < n_ktiles) issue_x(st ^ 1u, ki + 1u);

            run_blk4_packed(st, w0a, w1a, s0_lo, s0_hi, s1_lo, s1_hi, false, 0u, 8u);
            run_blk4_packed(st, w0b, w1b, s0_lo, s0_hi, s1_lo, s1_hi, true,  4u, 8u);
        } else {
            const uint32_t kb    = ki << 6;
            const uint32_t s_off = ki << 2;
            uint4 w0 = v0 ? m5_ld_evict_first_128b(w0_base + kb, l2_pol) : make_uint4(0u, 0u, 0u, 0u);
            uint4 w1 = v1 ? m5_ld_evict_first_128b(w1_base + kb, l2_pol) : make_uint4(0u, 0u, 0u, 0u);
            uint32_t s0_pack = v0 ? ld_s4(s0_base, s_off) : 0u;
            uint32_t s1_pack = v1 ? ld_s4(s1_base, s_off) : 0u;

            cp_async_wait_all();
            __syncthreads();
            if (ki + 1u < n_ktiles) issue_x(st ^ 1u, ki + 1u);

            run_blk4_packed(st, w0, w1, s0_pack, 0u, s1_pack, 0u, false, 0u, 4u);
        }
    }

    __syncthreads();

    /* Epilogue: BF16-round each expert's partial -> SMEM -> Coalesced warp-wide FP32 atomicAdd! */
    const uint32_t lr0 = warp_id * 16u + g;
    const uint32_t lr1 = lr0 + 8u;
    #pragma unroll
    for (uint32_t in = 0u; in < N_SUB; ++in) {
        if (in == 1u && !use_hi) break;
        const uint32_t ta = in * 8u + t * 2u;
        const uint32_t tb = ta + 1u;
        if (ta < cnt) {
            sm.s_out[ta][lr0] = __float2bfloat16_rn(d0[in]);
            sm.s_out[ta][lr1] = __float2bfloat16_rn(d2[in]);
        }
        if (tb < cnt) {
            sm.s_out[tb][lr0] = __float2bfloat16_rn(d1[in]);
            sm.s_out[tb][lr1] = __float2bfloat16_rn(d3[in]);
        }
    }
    __syncthreads();

    const uint32_t col = tid & 63u;
    const uint32_t gm  = bm0 + col;
    if (gm < latent_dim) {
        for (uint32_t tok = (tid >> 6); tok < cnt; tok += 2u) {
            const float val = __bfloat162float(sm.s_out[tok][col]);
            atomicAdd(&acc_scratch[(uint64_t)s_tok[tok] * latent_dim + gm], val);
        }
    }
}

/* Streamlined SIMT Fallback for T=2..32 when latent_dim or inter_dim is NOT a multiple of 128
 * (e.g., small synthetic unit tests). Low-register (<= 56), non-overfetching m5_ld_evict_first_128b. */
__device__ __forceinline__ float m5_bf16x8_unpacked_fma(
    float acc, uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3, const uint4& x8)
{
    acc = fmaf(bf16x2_lo_f32(w0), bf16x2_lo_f32(x8.x), acc);
    acc = fmaf(bf16x2_hi_f32(w0), bf16x2_hi_f32(x8.x), acc);
    acc = fmaf(bf16x2_lo_f32(w1), bf16x2_lo_f32(x8.y), acc);
    acc = fmaf(bf16x2_hi_f32(w1), bf16x2_hi_f32(x8.y), acc);
    acc = fmaf(bf16x2_lo_f32(w2), bf16x2_lo_f32(x8.z), acc);
    acc = fmaf(bf16x2_hi_f32(w2), bf16x2_hi_f32(x8.z), acc);
    acc = fmaf(bf16x2_lo_f32(w3), bf16x2_lo_f32(x8.w), acc);
    acc = fmaf(bf16x2_hi_f32(w3), bf16x2_hi_f32(x8.w), acc);
    return acc;
}

__device__ __forceinline__ float m5_bf16x8_f32w_fma(
    float acc,
    float w0, float w1, float w2, float w3,
    float w4, float w5, float w6, float w7,
    const uint4& x8)
{
    acc = fmaf(w0, bf16x2_lo_f32(x8.x), acc);
    acc = fmaf(w1, bf16x2_hi_f32(x8.x), acc);
    acc = fmaf(w2, bf16x2_lo_f32(x8.y), acc);
    acc = fmaf(w3, bf16x2_hi_f32(x8.y), acc);
    acc = fmaf(w4, bf16x2_lo_f32(x8.z), acc);
    acc = fmaf(w5, bf16x2_hi_f32(x8.z), acc);
    acc = fmaf(w6, bf16x2_lo_f32(x8.w), acc);
    acc = fmaf(w7, bf16x2_hi_f32(x8.w), acc);
    return acc;
}

/* ============================================================================
 * 5b. Single Persistent Dynamic-M MXFP4 MoE Kernels (Zero Empty CTAs, 2 Launches/Layer!)
 *     - Replaces 6 static worst-case bucket launches (up to 112K CTAs) with 2 persistent
 *       dynamic work-stealing launches (192-240 CTAs = 4-5 CTAs/SM across 48 GB10 SMs):
 *         * Bucket 0 (cnt>=5, HAS_HMMA=true): SM121 HMMA.16816 Tensor Core (M_TILE=64)
 *         * Bucket 1 (cnt=2..4): 256-bit SIMT multi-token fast path (M_TILE=128 Up / 16 Down)
 *         * Bucket 2 (cnt==1):   256-bit SIMT GEMV fast path (M_TILE=128 Up / 32 Down)
 *     - Heaviest tiles (HMMA) start first; fine-grained S1 tiles fill the tail smoothly.
 *     - ZERO extra SMEM beyond HMMA, STACK:0 LOCAL:0, CALL.REL==0, 100% CUDA Graph safe.
 * ============================================================================ */

template <int N_TILE, int K_TILE, bool HAS_HMMA>
__global__ void __launch_bounds__(128, (N_TILE == 16 && K_TILE == 256) ? 6 : ((HAS_HMMA && K_TILE == 128) ? 5 : 6)) k_m5_expert_up_mxfp4_persist(
    const __nv_bfloat16* __restrict__ x_latent,
    const uint8_t* __restrict__ up_data,
    const uint8_t* __restrict__ up_scale,
    __nv_bfloat16* __restrict__ mid_out,
    uint32_t latent_dim, uint32_t inter_dim,
    float clamp_val)
{
    static_assert(N_TILE == 8 || N_TILE == 16, "N_TILE must be 8 or 16");
    static_assert(K_TILE == 128 || K_TILE == 256, "K_TILE must be 128 or 256");

    const uint32_t tid      = threadIdx.x;
    const uint32_t warp_id  = tid >> 5;
    const uint32_t lane     = tid & 31u;
    const uint32_t half_k   = latent_dim >> 1;
    const uint32_t n_blk32  = latent_dim >> 5;
    const uint32_t n_blk64  = latent_dim >> 6;
    const uint32_t b2_stride = n_blk64 + (((n_blk64 & 1u) == 0u) ? 1u : 0u);
    const uint32_t tok_stride = 8u * b2_stride;
    const uint32_t vcols    = latent_dim >> 3;
    constexpr uint32_t SIMT_PASSES = (N_TILE == 8) ? 2u : 1u;
    const uint32_t n_m_h    = (inter_dim + 63u) >> 6;  /* M_TILE = 64 for HMMA (Bucket 0) */
    const uint32_t n_m_s    = (SIMT_PASSES == 2u) ? ((inter_dim + 127u) >> 7) : n_m_h;

    m5_pdl_wait();

    const uint32_t b0    = HAS_HMMA ? m5_pdl_ld_u32(&g_m5_dedup_b_cnt[0]) : 0u;
    const uint32_t b1    = m5_pdl_ld_u32(&g_m5_dedup_b_cnt[1]);
    const uint32_t b2    = m5_pdl_ld_u32(&g_m5_dedup_b_cnt[2]);
    const uint32_t w0    = b0 * n_m_h;
    const uint32_t w12   = (b1 + b2) * n_m_s;
    const uint32_t w_tot = w0 + w12;
    if (w_tot == 0u) {
        m5_pdl_launch_dependents();
        return;
    }

    __shared__ uint32_t s_tok[N_TILE];
    __shared__ float    s_w[N_TILE];
    __shared__ uint32_t s_next_w;
    extern __shared__ uint4 s_dyn[];

    for (uint32_t w = blockIdx.x; w < w_tot; ) {
        const bool     is_hmma = HAS_HMMA && (w < w0);
        uint32_t       tile_id;
        uint32_t       bm0;
        if (is_hmma) {
            tile_id = w / n_m_h;
            const uint32_t bm = w - tile_id * n_m_h;
            bm0 = bm << 6;
        } else {
            const uint32_t lw        = w - w0;
            const uint32_t local_tid = lw / n_m_s;
            const uint32_t bm        = lw - local_tid * n_m_s;
            tile_id = b0 + local_tid;
            bm0     = (SIMT_PASSES == 2u) ? (bm << 7) : (bm << 6);
        }

        const uint32_t e_pack  = m5_pdl_ld_u32(&g_m5_dedup_tile_e[tile_id]);
        const uint32_t e       = e_pack & 0x7FFFu;
        const bool     evict_w = ((e_pack & 0x8000u) != 0u);
        const uint32_t cnt     = m5_pdl_ld_u32(&g_m5_dedup_tile_cnt[tile_id]);
        const uint32_t off     = m5_pdl_ld_u32(&g_m5_dedup_tile_off[tile_id]);

        if (cnt > 0u) {
            const uint64_t l2_pol = m5_moe_l2_policy(evict_w);

            if (is_hmma) {
                if constexpr (HAS_HMMA) {
                constexpr uint32_t M_TILE    = 64u;
                constexpr uint32_t N_SUB     = (uint32_t)N_TILE / 8u;
                constexpr uint32_t K_U4      = (uint32_t)K_TILE >> 3;
                constexpr uint32_t K_U4_LOG2 = (K_TILE == 256) ? 5u : 4u;
                constexpr uint32_t TOTAL_XU4 = (uint32_t)N_TILE * K_U4;
                constexpr uint32_t X_ITERS   = TOTAL_XU4 / 128u;
                constexpr uint32_t X_HALF_IT = (8u * K_U4) / 128u;

                const uint32_t g = lane >> 2;
                const uint32_t t = lane & 3u;

                if (tid < (uint32_t)N_TILE) {
                    if (tid < cnt) {
                        s_tok[tid] = m5_pdl_ld_u32(&g_m5_dedup_sorted_tok[off + tid]);
                        s_w[tid]   = m5_pdl_ld_f32(&g_m5_dedup_sorted_w[off + tid]);
                    } else {
                        s_tok[tid] = 0u;
                        s_w[tid]   = 0.0f;
                    }
                }
                __syncthreads();

                float d0[N_SUB], d1[N_SUB], d2[N_SUB], d3[N_SUB];
                #pragma unroll
                for (uint32_t in = 0u; in < N_SUB; ++in) {
                    d0[in] = 0.0f; d1[in] = 0.0f; d2[in] = 0.0f; d3[in] = 0.0f;
                }

                const uint32_t n_ktiles = (K_TILE == 256) ? (latent_dim >> 8) : (latent_dim >> 7);
                const bool     use_hi   = (N_TILE == 16) && (cnt > 8u);

                const uint32_t r0       = bm0 + warp_id * 16u + g;
                const uint32_t r1       = r0 + 8u;
                const bool     v0       = (r0 < inter_dim);
                const bool     v1       = (r1 < inter_dim);

                const uint32_t lane_w_off = (K_TILE == 256) ? (t << 5) : (t << 4);
                const uint8_t* w0_base  = v0 ? (up_data  + ((uint64_t)e * inter_dim + r0) * half_k  + lane_w_off) : up_data;
                const uint8_t* w1_base  = v1 ? (up_data  + ((uint64_t)e * inter_dim + r1) * half_k  + lane_w_off) : up_data;
                const uint8_t* s0_base  = v0 ? (up_scale + ((uint64_t)e * inter_dim + r0) * n_blk32)              : up_scale;
                const uint8_t* s1_base  = v1 ? (up_scale + ((uint64_t)e * inter_dim + r1) * n_blk32)              : up_scale;
                const bool     s_al4    = (((uintptr_t)up_scale & 3u) == 0u);

                auto sx_ptr = [&](uint32_t st, uint32_t tok, uint32_t c) -> uint4* {
                    return &s_dyn[((st * (uint32_t)N_TILE + tok) << K_U4_LOG2) + c];
                };

                auto issue_x = [&](uint32_t st, uint32_t ki) {
                    const uint32_t k_base = (K_TILE == 256) ? (ki << 8) : (ki << 7);
                    #pragma unroll
                    for (uint32_t it = 0u; it < X_ITERS; ++it) {
                        if (it >= X_HALF_IT && !use_hi) break;
                        const uint32_t idx = tid + it * 128u;
                        const uint32_t c   = idx & (K_U4 - 1u);
                        const uint32_t tok = idx >> K_U4_LOG2;
                        const bool     vx  = (tok < cnt);
                        const uint32_t gt  = s_tok[tok];
                        cp_async_ca_16(sx_ptr(st, tok, m5_moe_swiz_x128(tok, c)),
                                       vx ? (x_latent + (uint64_t)gt * latent_dim + k_base + (c << 3)) : x_latent,
                                       vx ? 16 : 0);
                    }
                    cp_async_commit();
                };

                const uint32_t ldm_tok_x2   = lane & 7u;
                const uint32_t ldm_tok_x4   = (lane & 7u) + ((lane >> 4) * 8u);
                const uint32_t ldm_c16_half = (lane >> 3) & 1u;

                if (n_ktiles > 0u) issue_x(0u, 0u);

                auto ld_s4 = [&](const uint8_t* sb, uint32_t soff) -> uint32_t {
                    if (s_al4) return ld_nc_u32(sb + soff);
                    return (uint32_t)sb[soff]
                         | ((uint32_t)sb[soff + 1u] << 8)
                         | ((uint32_t)sb[soff + 2u] << 16)
                         | ((uint32_t)sb[soff + 3u] << 24);
                };

                auto run_blk4_packed = [&](uint32_t st, const uint4& w0_in, const uint4& w1_in,
                                           uint32_t s0_a, uint32_t s0_b, uint32_t s1_a, uint32_t s1_b,
                                           bool odd_half, uint32_t c_base_off, uint32_t c_stride) {
                    uint32_t p0[4], p1[4];
                    m5_moe_repack_mxfp4_k128(w0_in, t, p0[0], p0[1], p0[2], p0[3]);
                    m5_moe_repack_mxfp4_k128(w1_in, t, p1[0], p1[1], p1[2], p1[3]);

                    #pragma unroll
                    for (uint32_t b = 0u; b < 4u; ++b) {
                        uint8_t sb0, sb1;
                        if constexpr (K_TILE == 256) {
                            const uint32_t s0_w = (b < 2u) ? s0_a : s0_b;
                            const uint32_t s1_w = (b < 2u) ? s1_a : s1_b;
                            const uint32_t sh   = ((b & 1u) * 16u) + (odd_half ? 8u : 0u);
                            sb0 = (uint8_t)((s0_w >> sh) & 0xFFu);
                            sb1 = (uint8_t)((s1_w >> sh) & 0xFFu);
                        } else {
                            const uint32_t sh = b * 8u;
                            sb0 = (uint8_t)((s0_a >> sh) & 0xFFu);
                            sb1 = (uint8_t)((s1_a >> sh) & 0xFFu);
                        }
                        const uint32_t sc0 = m5_moe_ue8m0_to_bf16x2(sb0);
                        const uint32_t sc1 = m5_moe_ue8m0_to_bf16x2(sb1);
                        uint32_t e0_0, e0_1, e0_2, e0_3;
                        uint32_t e1_0, e1_1, e1_2, e1_3;
                        e2m1x8_to_bf16x2x4_sm121(p0[b], e0_0, e0_1, e0_2, e0_3);
                        e2m1x8_to_bf16x2x4_sm121(p1[b], e1_0, e1_1, e1_2, e1_3);

                        {
                            const uint32_t a0  = m5_moe_mul_bf16x2(e0_0, sc0);
                            const uint32_t a2  = m5_moe_mul_bf16x2(e0_1, sc0);
                            const uint32_t a1  = m5_moe_mul_bf16x2(e1_0, sc1);
                            const uint32_t a3  = m5_moe_mul_bf16x2(e1_1, sc1);
                            const uint32_t c16 = c_base_off + b * c_stride + ldm_c16_half;
                            if (use_hi) {
                                uint32_t b0_0, b1_0, b0_1, b1_1;
                                m5_moe_ldmatrix_x4(b0_0, b1_0, b0_1, b1_1,
                                                   sx_ptr(st, ldm_tok_x4, m5_moe_swiz_x128(ldm_tok_x4, c16)));
                                m5_moe_mma_m16n8k16_bf16_f32(d0[0], d1[0], d2[0], d3[0], a0, a1, a2, a3, b0_0, b1_0);
                                if constexpr (N_TILE == 16) {
                                    m5_moe_mma_m16n8k16_bf16_f32(d0[1], d1[1], d2[1], d3[1], a0, a1, a2, a3, b0_1, b1_1);
                                }
                            } else {
                                uint32_t b0_0, b1_0;
                                m5_moe_ldmatrix_x2(b0_0, b1_0,
                                                   sx_ptr(st, ldm_tok_x2, m5_moe_swiz_x128(ldm_tok_x2, c16)));
                                m5_moe_mma_m16n8k16_bf16_f32(d0[0], d1[0], d2[0], d3[0], a0, a1, a2, a3, b0_0, b1_0);
                            }
                        }
                        {
                            const uint32_t a0  = m5_moe_mul_bf16x2(e0_2, sc0);
                            const uint32_t a2  = m5_moe_mul_bf16x2(e0_3, sc0);
                            const uint32_t a1  = m5_moe_mul_bf16x2(e1_2, sc1);
                            const uint32_t a3  = m5_moe_mul_bf16x2(e1_3, sc1);
                            const uint32_t c16 = c_base_off + b * c_stride + 2u + ldm_c16_half;
                            if (use_hi) {
                                uint32_t b0_0, b1_0, b0_1, b1_1;
                                m5_moe_ldmatrix_x4(b0_0, b1_0, b0_1, b1_1,
                                                   sx_ptr(st, ldm_tok_x4, m5_moe_swiz_x128(ldm_tok_x4, c16)));
                                m5_moe_mma_m16n8k16_bf16_f32(d0[0], d1[0], d2[0], d3[0], a0, a1, a2, a3, b0_0, b1_0);
                                if constexpr (N_TILE == 16) {
                                    m5_moe_mma_m16n8k16_bf16_f32(d0[1], d1[1], d2[1], d3[1], a0, a1, a2, a3, b0_1, b1_1);
                                }
                            } else {
                                uint32_t b0_0, b1_0;
                                m5_moe_ldmatrix_x2(b0_0, b1_0,
                                                   sx_ptr(st, ldm_tok_x2, m5_moe_swiz_x128(ldm_tok_x2, c16)));
                                m5_moe_mma_m16n8k16_bf16_f32(d0[0], d1[0], d2[0], d3[0], a0, a1, a2, a3, b0_0, b1_0);
                            }
                        }
                    }
                };

                for (uint32_t ki = 0u; ki < n_ktiles; ++ki) {
                    const uint32_t st = ki & 1u;
                    if constexpr (K_TILE == 256) {
                        const uint32_t kb    = ki << 7;
                        const uint32_t s_off = ki << 3;
                        uint4 w0a = make_uint4(0u, 0u, 0u, 0u), w0b = make_uint4(0u, 0u, 0u, 0u);
                        uint4 w1a = make_uint4(0u, 0u, 0u, 0u), w1b = make_uint4(0u, 0u, 0u, 0u);
                        uint32_t s0_lo = 0u, s0_hi = 0u, s1_lo = 0u, s1_hi = 0u;
                        if (v0) {
                            m5_ld_evict_first_256b(w0_base + kb, l2_pol, w0a, w0b);
                            s0_lo = ld_s4(s0_base, s_off);
                            s0_hi = ld_s4(s0_base, s_off + 4u);
                        }
                        if (v1) {
                            m5_ld_evict_first_256b(w1_base + kb, l2_pol, w1a, w1b);
                            s1_lo = ld_s4(s1_base, s_off);
                            s1_hi = ld_s4(s1_base, s_off + 4u);
                        }
                        cp_async_wait_all();
                        __syncthreads();
                        if (ki + 1u < n_ktiles) issue_x(st ^ 1u, ki + 1u);
                        run_blk4_packed(st, w0a, w1a, s0_lo, s0_hi, s1_lo, s1_hi, false, 0u, 8u);
                        run_blk4_packed(st, w0b, w1b, s0_lo, s0_hi, s1_lo, s1_hi, true,  4u, 8u);
                    } else {
                        const uint32_t kb    = ki << 6;
                        const uint32_t s_off = ki << 2;
                        uint4 w0 = v0 ? m5_ld_evict_first_128b(w0_base + kb, l2_pol) : make_uint4(0u, 0u, 0u, 0u);
                        uint4 w1 = v1 ? m5_ld_evict_first_128b(w1_base + kb, l2_pol) : make_uint4(0u, 0u, 0u, 0u);
                        uint32_t s0_pack = v0 ? ld_s4(s0_base, s_off) : 0u;
                        uint32_t s1_pack = v1 ? ld_s4(s1_base, s_off) : 0u;
                        cp_async_wait_all();
                        __syncthreads();
                        if (ki + 1u < n_ktiles) issue_x(st ^ 1u, ki + 1u);
                        run_blk4_packed(st, w0, w1, s0_pack, 0u, s1_pack, 0u, false, 0u, 4u);
                    }
                }
                __syncthreads();

                __nv_bfloat16* s_out = reinterpret_cast<__nv_bfloat16*>(s_dyn);
                constexpr uint32_t OUT_STRIDE = M_TILE + 8u;
                const uint32_t lr0 = warp_id * 16u + g;
                const uint32_t lr1 = lr0 + 8u;
                #pragma unroll
                for (uint32_t in = 0u; in < N_SUB; ++in) {
                    if (in == 1u && !use_hi) break;
                    const uint32_t ta = in * 8u + t * 2u;
                    const uint32_t tb = ta + 1u;
                    if (ta < cnt) {
                        const float rw = s_w[ta];
                        const float x0 = __bfloat162float(__float2bfloat16_rn(d0[in]));
                        const float a0 = __bfloat162float(__float2bfloat16_rn(dev_clamped_relu2(x0, clamp_val)));
                        s_out[ta * OUT_STRIDE + lr0] = __float2bfloat16_rn(a0 * rw);
                        const float x2 = __bfloat162float(__float2bfloat16_rn(d2[in]));
                        const float a2 = __bfloat162float(__float2bfloat16_rn(dev_clamped_relu2(x2, clamp_val)));
                        s_out[ta * OUT_STRIDE + lr1] = __float2bfloat16_rn(a2 * rw);
                    }
                    if (tb < cnt) {
                        const float rw = s_w[tb];
                        const float x1 = __bfloat162float(__float2bfloat16_rn(d1[in]));
                        const float a1 = __bfloat162float(__float2bfloat16_rn(dev_clamped_relu2(x1, clamp_val)));
                        s_out[tb * OUT_STRIDE + lr0] = __float2bfloat16_rn(a1 * rw);
                        const float x3 = __bfloat162float(__float2bfloat16_rn(d3[in]));
                        const float a3 = __bfloat162float(__float2bfloat16_rn(dev_clamped_relu2(x3, clamp_val)));
                        s_out[tb * OUT_STRIDE + lr1] = __float2bfloat16_rn(a3 * rw);
                    }
                }
                __syncthreads();

                const uint32_t total_v8 = cnt * 8u;
                if (tid < total_v8) {
                    const uint32_t tok = tid >> 3;
                    const uint32_t c8  = tid & 7u;
                    const uint32_t gm  = bm0 + (c8 << 3);
                    if (gm + 8u <= inter_dim) {
                        *reinterpret_cast<uint4*>(mid_out + (uint64_t)(off + tok) * inter_dim + gm) =
                            *reinterpret_cast<const uint4*>(&s_out[tok * OUT_STRIDE + (c8 << 3)]);
                    } else if (gm < inter_dim) {
                        for (uint32_t j = 0u; j < 8u && gm + j < inter_dim; ++j) {
                            mid_out[(uint64_t)(off + tok) * inter_dim + gm + j] =
                                s_out[tok * OUT_STRIDE + (c8 << 3) + j];
                        }
                    }
                }
                }
            } else {
                const uint32_t sub_grp  = lane >> 2; /* 0..7 */
                const uint32_t sub_lane = lane & 3u; /* 0..3 */

                if (cnt == 1u) {
                    const uint32_t tok = m5_pdl_ld_u32(&g_m5_dedup_sorted_tok[off]);
                    const uint4*   sv  = reinterpret_cast<const uint4*>(x_latent + (uint64_t)tok * latent_dim);
                    for (uint32_t vi = tid; vi < vcols; vi += 128u) {
                        s_dyn[(size_t)(vi & 7u) * b2_stride + (vi >> 3)] = m5_pdl_ld_u4(sv + vi);
                    }
                    __syncthreads();

                    /* SIMT_PASSES x 64 rows/CTA reusing s_dyn (M_TILE=128 for T=5..8, M_TILE=64 for T=9..32) */
                    #pragma unroll 1
                    for (uint32_t pass = 0u; pass < SIMT_PASSES; ++pass) {
                    const uint32_t row_a = bm0 + (pass << 6) + warp_id * 16u + sub_grp * 2u;
                    const uint32_t row_b = row_a + 1u;
                    const bool     va    = (row_a < inter_dim);
                    const bool     vb    = (row_b < inter_dim);

                    if (va) {
                        const uint64_t rg_a  = (uint64_t)e * inter_dim + row_a;
                        const uint8_t* wpa   = up_data  + rg_a * half_k;
                        const uint8_t* spa   = up_scale + rg_a * n_blk32;
                        const bool     s_al2 = (((uintptr_t)spa & 1u) == 0u);

                        auto ld_s2 = [&](const uint8_t* sp, uint32_t soff, float& s_lo, float& s_hi) {
                            if (s_al2) {
                                const uint16_t u = *reinterpret_cast<const uint16_t*>(sp + soff);
                                s_lo = ue8m0_to_f32((uint8_t)(u & 0xFFu));
                                s_hi = ue8m0_to_f32((uint8_t)(u >> 8));
                            } else {
                                s_lo = ue8m0_to_f32(sp[soff]);
                                s_hi = ue8m0_to_f32(sp[soff + 1u]);
                            }
                        };

                        float acc_a = 0.0f, acc_b = 0.0f;
                        if constexpr (!HAS_HMMA) {
                            float acc_ae = 0.0f, acc_ao = 0.0f, acc_be = 0.0f, acc_bo = 0.0f;
                            if (vb && n_blk64 == 12u) {
                                #pragma unroll
                                for (uint32_t it = 0u; it < 3u; ++it) {
                                    const uint32_t blk2 = sub_lane + (it << 2);
                                    const uint32_t bo   = blk2 << 5;
                                    const uint32_t so   = blk2 << 1;
                                    uint4 wa_lo{}, wa_hi{}, wb_lo{}, wb_hi{};
                                    float sca0, sca1, scb0, scb1;
                                    m5_ld_evict_first_256b(wpa + bo, l2_pol, wa_lo, wa_hi);
                                    m5_ld_evict_first_256b(wpa + half_k + bo, l2_pol, wb_lo, wb_hi);
                                    ld_s2(spa, so, sca0, sca1);
                                    ld_s2(spa + n_blk32, so, scb0, scb1);

                                    float da0, db0;
                                    { const uint4 x = s_dyn[0u * b2_stride + blk2]; da0 = m5_e2m1x8_bf16x8_fma(0.0f, wa_lo.x, x); db0 = m5_e2m1x8_bf16x8_fma(0.0f, wb_lo.x, x); }
                                    { const uint4 x = s_dyn[1u * b2_stride + blk2]; da0 = m5_e2m1x8_bf16x8_fma(da0,  wa_lo.y, x); db0 = m5_e2m1x8_bf16x8_fma(db0,  wb_lo.y, x); }
                                    { const uint4 x = s_dyn[2u * b2_stride + blk2]; da0 = m5_e2m1x8_bf16x8_fma(da0,  wa_lo.z, x); db0 = m5_e2m1x8_bf16x8_fma(db0,  wb_lo.z, x); }
                                    { const uint4 x = s_dyn[3u * b2_stride + blk2]; da0 = m5_e2m1x8_bf16x8_fma(da0,  wa_lo.w, x); db0 = m5_e2m1x8_bf16x8_fma(db0,  wb_lo.w, x); }
                                    acc_ae = fmaf(da0, sca0, acc_ae);
                                    acc_be = fmaf(db0, scb0, acc_be);

                                    float da1, db1;
                                    { const uint4 x = s_dyn[4u * b2_stride + blk2]; da1 = m5_e2m1x8_bf16x8_fma(0.0f, wa_hi.x, x); db1 = m5_e2m1x8_bf16x8_fma(0.0f, wb_hi.x, x); }
                                    { const uint4 x = s_dyn[5u * b2_stride + blk2]; da1 = m5_e2m1x8_bf16x8_fma(da1,  wa_hi.y, x); db1 = m5_e2m1x8_bf16x8_fma(db1,  wb_hi.y, x); }
                                    { const uint4 x = s_dyn[6u * b2_stride + blk2]; da1 = m5_e2m1x8_bf16x8_fma(da1,  wa_hi.z, x); db1 = m5_e2m1x8_bf16x8_fma(db1,  wb_hi.z, x); }
                                    { const uint4 x = s_dyn[7u * b2_stride + blk2]; da1 = m5_e2m1x8_bf16x8_fma(da1,  wa_hi.w, x); db1 = m5_e2m1x8_bf16x8_fma(db1,  wb_hi.w, x); }
                                    acc_ao = fmaf(da1, sca1, acc_ao);
                                    acc_bo = fmaf(db1, scb1, acc_bo);
                                }
                            } else {
                                for (uint32_t blk2 = sub_lane; blk2 < n_blk64; blk2 += 4u) {
                                    const uint32_t bo = blk2 << 5;
                                    const uint32_t so = blk2 << 1;
                                    uint4 wa_lo{}, wa_hi{}, wb_lo{}, wb_hi{};
                                    float sca0 = 0.0f, sca1 = 0.0f, scb0 = 0.0f, scb1 = 0.0f;
                                    m5_ld_evict_first_256b(wpa + bo, l2_pol, wa_lo, wa_hi);
                                    ld_s2(spa, so, sca0, sca1);
                                    if (vb) {
                                        m5_ld_evict_first_256b(wpa + half_k + bo, l2_pol, wb_lo, wb_hi);
                                        ld_s2(spa + n_blk32, so, scb0, scb1);
                                    }

                                    float da0, db0 = 0.0f;
                                    { const uint4 x = s_dyn[0u * b2_stride + blk2]; da0 = m5_e2m1x8_bf16x8_fma(0.0f, wa_lo.x, x); if (vb) db0 = m5_e2m1x8_bf16x8_fma(0.0f, wb_lo.x, x); }
                                    { const uint4 x = s_dyn[1u * b2_stride + blk2]; da0 = m5_e2m1x8_bf16x8_fma(da0,  wa_lo.y, x); if (vb) db0 = m5_e2m1x8_bf16x8_fma(db0,  wb_lo.y, x); }
                                    { const uint4 x = s_dyn[2u * b2_stride + blk2]; da0 = m5_e2m1x8_bf16x8_fma(da0,  wa_lo.z, x); if (vb) db0 = m5_e2m1x8_bf16x8_fma(db0,  wb_lo.z, x); }
                                    { const uint4 x = s_dyn[3u * b2_stride + blk2]; da0 = m5_e2m1x8_bf16x8_fma(da0,  wa_lo.w, x); if (vb) db0 = m5_e2m1x8_bf16x8_fma(db0,  wb_lo.w, x); }
                                    acc_ae = fmaf(da0, sca0, acc_ae);
                                    if (vb) acc_be = fmaf(db0, scb0, acc_be);

                                    float da1, db1 = 0.0f;
                                    { const uint4 x = s_dyn[4u * b2_stride + blk2]; da1 = m5_e2m1x8_bf16x8_fma(0.0f, wa_hi.x, x); if (vb) db1 = m5_e2m1x8_bf16x8_fma(0.0f, wb_hi.x, x); }
                                    { const uint4 x = s_dyn[5u * b2_stride + blk2]; da1 = m5_e2m1x8_bf16x8_fma(da1,  wa_hi.y, x); if (vb) db1 = m5_e2m1x8_bf16x8_fma(db1,  wb_hi.y, x); }
                                    { const uint4 x = s_dyn[6u * b2_stride + blk2]; da1 = m5_e2m1x8_bf16x8_fma(da1,  wa_hi.z, x); if (vb) db1 = m5_e2m1x8_bf16x8_fma(db1,  wb_hi.z, x); }
                                    { const uint4 x = s_dyn[7u * b2_stride + blk2]; da1 = m5_e2m1x8_bf16x8_fma(da1,  wa_hi.w, x); if (vb) db1 = m5_e2m1x8_bf16x8_fma(db1,  wb_hi.w, x); }
                                    acc_ao = fmaf(da1, sca1, acc_ao);
                                    if (vb) acc_bo = fmaf(db1, scb1, acc_bo);
                                }
                            }
                            /* Dual even/odd tree reduction: 0-ULP IEEE-754 identical to 8-lane sub8! */
                            acc_ae += __shfl_xor_sync(0xffffffffu, acc_ae, 2, 4);
                            acc_ao += __shfl_xor_sync(0xffffffffu, acc_ao, 2, 4);
                            acc_ae += __shfl_xor_sync(0xffffffffu, acc_ae, 1, 4);
                            acc_ao += __shfl_xor_sync(0xffffffffu, acc_ao, 1, 4);
                            acc_a = acc_ae + acc_ao;
                            if (vb) {
                                acc_be += __shfl_xor_sync(0xffffffffu, acc_be, 2, 4);
                                acc_bo += __shfl_xor_sync(0xffffffffu, acc_bo, 2, 4);
                                acc_be += __shfl_xor_sync(0xffffffffu, acc_be, 1, 4);
                                acc_bo += __shfl_xor_sync(0xffffffffu, acc_bo, 1, 4);
                                acc_b = acc_be + acc_bo;
                            }
                        } else {
                            if (vb && n_blk64 == 12u) {
                                #pragma unroll
                                for (uint32_t it = 0u; it < 3u; ++it) {
                                    const uint32_t blk2 = sub_lane + (it << 2);
                                    const uint32_t bo   = blk2 << 5;
                                    const uint32_t so   = blk2 << 1;
                                    uint4 wa_lo{}, wa_hi{}, wb_lo{}, wb_hi{};
                                    float sca0, sca1, scb0, scb1;
                                    m5_ld_evict_first_256b(wpa + bo, l2_pol, wa_lo, wa_hi);
                                    m5_ld_evict_first_256b(wpa + half_k + bo, l2_pol, wb_lo, wb_hi);
                                    ld_s2(spa, so, sca0, sca1);
                                    ld_s2(spa + n_blk32, so, scb0, scb1);

                                    float da0, db0;
                                    { const uint4 x = s_dyn[0u * b2_stride + blk2]; da0 = m5_e2m1x8_bf16x8_fma(0.0f, wa_lo.x, x); db0 = m5_e2m1x8_bf16x8_fma(0.0f, wb_lo.x, x); }
                                    { const uint4 x = s_dyn[1u * b2_stride + blk2]; da0 = m5_e2m1x8_bf16x8_fma(da0,  wa_lo.y, x); db0 = m5_e2m1x8_bf16x8_fma(db0,  wb_lo.y, x); }
                                    { const uint4 x = s_dyn[2u * b2_stride + blk2]; da0 = m5_e2m1x8_bf16x8_fma(da0,  wa_lo.z, x); db0 = m5_e2m1x8_bf16x8_fma(db0,  wb_lo.z, x); }
                                    { const uint4 x = s_dyn[3u * b2_stride + blk2]; da0 = m5_e2m1x8_bf16x8_fma(da0,  wa_lo.w, x); db0 = m5_e2m1x8_bf16x8_fma(db0,  wb_lo.w, x); }
                                    acc_a = fmaf(da0, sca0, acc_a);
                                    acc_b = fmaf(db0, scb0, acc_b);

                                    float da1, db1;
                                    { const uint4 x = s_dyn[4u * b2_stride + blk2]; da1 = m5_e2m1x8_bf16x8_fma(0.0f, wa_hi.x, x); db1 = m5_e2m1x8_bf16x8_fma(0.0f, wb_hi.x, x); }
                                    { const uint4 x = s_dyn[5u * b2_stride + blk2]; da1 = m5_e2m1x8_bf16x8_fma(da1,  wa_hi.y, x); db1 = m5_e2m1x8_bf16x8_fma(db1,  wb_hi.y, x); }
                                    { const uint4 x = s_dyn[6u * b2_stride + blk2]; da1 = m5_e2m1x8_bf16x8_fma(da1,  wa_hi.z, x); db1 = m5_e2m1x8_bf16x8_fma(db1,  wb_hi.z, x); }
                                    { const uint4 x = s_dyn[7u * b2_stride + blk2]; da1 = m5_e2m1x8_bf16x8_fma(da1,  wa_hi.w, x); db1 = m5_e2m1x8_bf16x8_fma(db1,  wb_hi.w, x); }
                                    acc_a = fmaf(da1, sca1, acc_a);
                                    acc_b = fmaf(db1, scb1, acc_b);
                                }
                            } else {
                                for (uint32_t blk2 = sub_lane; blk2 < n_blk64; blk2 += 4u) {
                                    const uint32_t bo = blk2 << 5;
                                    const uint32_t so = blk2 << 1;
                                    uint4 wa_lo{}, wa_hi{}, wb_lo{}, wb_hi{};
                                    float sca0 = 0.0f, sca1 = 0.0f, scb0 = 0.0f, scb1 = 0.0f;
                                    m5_ld_evict_first_256b(wpa + bo, l2_pol, wa_lo, wa_hi);
                                    ld_s2(spa, so, sca0, sca1);
                                    if (vb) {
                                        m5_ld_evict_first_256b(wpa + half_k + bo, l2_pol, wb_lo, wb_hi);
                                        ld_s2(spa + n_blk32, so, scb0, scb1);
                                    }

                                    float da0, db0 = 0.0f;
                                    { const uint4 x = s_dyn[0u * b2_stride + blk2]; da0 = m5_e2m1x8_bf16x8_fma(0.0f, wa_lo.x, x); if (vb) db0 = m5_e2m1x8_bf16x8_fma(0.0f, wb_lo.x, x); }
                                    { const uint4 x = s_dyn[1u * b2_stride + blk2]; da0 = m5_e2m1x8_bf16x8_fma(da0,  wa_lo.y, x); if (vb) db0 = m5_e2m1x8_bf16x8_fma(db0,  wb_lo.y, x); }
                                    { const uint4 x = s_dyn[2u * b2_stride + blk2]; da0 = m5_e2m1x8_bf16x8_fma(da0,  wa_lo.z, x); if (vb) db0 = m5_e2m1x8_bf16x8_fma(db0,  wb_lo.z, x); }
                                    { const uint4 x = s_dyn[3u * b2_stride + blk2]; da0 = m5_e2m1x8_bf16x8_fma(da0,  wa_lo.w, x); if (vb) db0 = m5_e2m1x8_bf16x8_fma(db0,  wb_lo.w, x); }
                                    acc_a = fmaf(da0, sca0, acc_a);
                                    if (vb) acc_b = fmaf(db0, scb0, acc_b);

                                    float da1, db1 = 0.0f;
                                    { const uint4 x = s_dyn[4u * b2_stride + blk2]; da1 = m5_e2m1x8_bf16x8_fma(0.0f, wa_hi.x, x); if (vb) db1 = m5_e2m1x8_bf16x8_fma(0.0f, wb_hi.x, x); }
                                    { const uint4 x = s_dyn[5u * b2_stride + blk2]; da1 = m5_e2m1x8_bf16x8_fma(da1,  wa_hi.y, x); if (vb) db1 = m5_e2m1x8_bf16x8_fma(db1,  wb_hi.y, x); }
                                    { const uint4 x = s_dyn[6u * b2_stride + blk2]; da1 = m5_e2m1x8_bf16x8_fma(da1,  wa_hi.z, x); if (vb) db1 = m5_e2m1x8_bf16x8_fma(db1,  wb_hi.z, x); }
                                    { const uint4 x = s_dyn[7u * b2_stride + blk2]; da1 = m5_e2m1x8_bf16x8_fma(da1,  wa_hi.w, x); if (vb) db1 = m5_e2m1x8_bf16x8_fma(db1,  wb_hi.w, x); }
                                    acc_a = fmaf(da1, sca1, acc_a);
                                    if (vb) acc_b = fmaf(db1, scb1, acc_b);
                                }
                            }
                            acc_a += __shfl_xor_sync(0xffffffffu, acc_a, 2, 4);
                            acc_a += __shfl_xor_sync(0xffffffffu, acc_a, 1, 4);
                            if (vb) {
                                acc_b += __shfl_xor_sync(0xffffffffu, acc_b, 2, 4);
                                acc_b += __shfl_xor_sync(0xffffffffu, acc_b, 1, 4);
                            }
                        }

                        if (sub_lane == 0u) {
                            const float rw   = g_m5_dedup_sorted_w[off];
                            const float va_b = __bfloat162float(__float2bfloat16_rn(acc_a));
                            const float aa_b = __bfloat162float(__float2bfloat16_rn(dev_clamped_relu2(va_b, clamp_val)));
                            mid_out[(uint64_t)off * inter_dim + row_a] = __float2bfloat16_rn(aa_b * rw);
                            if (vb) {
                                const float vb_b = __bfloat162float(__float2bfloat16_rn(acc_b));
                                const float ab_b = __bfloat162float(__float2bfloat16_rn(dev_clamped_relu2(vb_b, clamp_val)));
                                mid_out[(uint64_t)off * inter_dim + row_b] = __float2bfloat16_rn(ab_b * rw);
                            }
                        }
                    }
                    }
                } else {
            /* cnt == 2..4 */
            for (uint32_t i = 0u; i < cnt; ++i) {
                const uint32_t tok = m5_pdl_ld_u32(&g_m5_dedup_sorted_tok[off + i]);
                const uint4*   sv  = reinterpret_cast<const uint4*>(x_latent + (uint64_t)tok * latent_dim);
                uint4*         dst = s_dyn + (size_t)i * tok_stride;
                for (uint32_t vi = tid; vi < vcols; vi += 128u) {
                    dst[(size_t)(vi & 7u) * b2_stride + (vi >> 3)] = m5_pdl_ld_u4(sv + vi);
                }
            }
            __syncthreads();

            /* SIMT_PASSES x 64 rows/CTA reusing s_dyn! */
            #pragma unroll 1
            for (uint32_t pr = 0u; pr < (2u * SIMT_PASSES); ++pr) {
                const uint32_t row = bm0 + ((pr >> 1) << 6) + warp_id * 16u + sub_grp * 2u + (pr & 1u);
                if (row >= inter_dim) continue;

                const uint64_t rg    = (uint64_t)e * inter_dim + row;
                const uint8_t* wp    = up_data  + rg * half_k;
                const uint8_t* sp    = up_scale + rg * n_blk32;
                const bool     s_al2 = (((uintptr_t)sp & 1u) == 0u);

                auto ld_s2 = [&](uint32_t soff, float& s_lo, float& s_hi) {
                    if (s_al2) {
                        const uint16_t u = *reinterpret_cast<const uint16_t*>(sp + soff);
                        s_lo = ue8m0_to_f32((uint8_t)(u & 0xFFu));
                        s_hi = ue8m0_to_f32((uint8_t)(u >> 8));
                    } else {
                        s_lo = ue8m0_to_f32(sp[soff]);
                        s_hi = ue8m0_to_f32(sp[soff + 1u]);
                    }
                };

                if (cnt == 2u) {
                    float a0 = 0.0f, a1 = 0.0f;
                    if constexpr (!HAS_HMMA) {
                        float a0e = 0.0f, a0o = 0.0f, a1e = 0.0f, a1o = 0.0f;
                        for (uint32_t blk2 = sub_lane; blk2 < n_blk64; blk2 += 4u) {
                            uint4 w_lo{}, w_hi{};
                            float sc0, sc1;
                            m5_ld_evict_first_256b(wp + (blk2 << 5), l2_pol, w_lo, w_hi);
                            ld_s2(blk2 << 1, sc0, sc1);

                            auto half2 = [&](const uint4& wv, uint32_t bs, float sc, float& r0, float& r1) {
                                float d0 = 0.0f, d1 = 0.0f;
                                const uint32_t qv[4] = {wv.x, wv.y, wv.z, wv.w};
                                #pragma unroll
                                for (uint32_t q = 0u; q < 4u; ++q) {
                                    uint32_t u0, u1, u2, u3;
                                    e2m1x8_to_bf16x2x4_sm121(qv[q], u0, u1, u2, u3);
                                    const float f0 = bf16x2_lo_f32(u0), f1 = bf16x2_hi_f32(u0);
                                    const float f2 = bf16x2_lo_f32(u1), f3 = bf16x2_hi_f32(u1);
                                    const float f4 = bf16x2_lo_f32(u2), f5 = bf16x2_hi_f32(u2);
                                    const float f6 = bf16x2_lo_f32(u3), f7 = bf16x2_hi_f32(u3);
                                    const size_t soff = (size_t)(bs + q) * b2_stride + blk2;
                                    d0 = m5_bf16x8_f32w_fma(d0, f0, f1, f2, f3, f4, f5, f6, f7, s_dyn[soff]);
                                    d1 = m5_bf16x8_f32w_fma(d1, f0, f1, f2, f3, f4, f5, f6, f7, s_dyn[tok_stride + soff]);
                                }
                                r0 = fmaf(d0, sc, r0);
                                r1 = fmaf(d1, sc, r1);
                            };
                            half2(w_lo, 0u, sc0, a0e, a1e);
                            half2(w_hi, 4u, sc1, a0o, a1o);
                        }
                        a0e += __shfl_xor_sync(0xffffffffu, a0e, 2, 4);
                        a0o += __shfl_xor_sync(0xffffffffu, a0o, 2, 4);
                        a0e += __shfl_xor_sync(0xffffffffu, a0e, 1, 4);
                        a0o += __shfl_xor_sync(0xffffffffu, a0o, 1, 4);
                        a1e += __shfl_xor_sync(0xffffffffu, a1e, 2, 4);
                        a1o += __shfl_xor_sync(0xffffffffu, a1o, 2, 4);
                        a1e += __shfl_xor_sync(0xffffffffu, a1e, 1, 4);
                        a1o += __shfl_xor_sync(0xffffffffu, a1o, 1, 4);
                        a0 = a0e + a0o;
                        a1 = a1e + a1o;
                    } else {
                        for (uint32_t blk2 = sub_lane; blk2 < n_blk64; blk2 += 4u) {
                            uint4 w_lo{}, w_hi{};
                            float sc0, sc1;
                            m5_ld_evict_first_256b(wp + (blk2 << 5), l2_pol, w_lo, w_hi);
                            ld_s2(blk2 << 1, sc0, sc1);

                            auto half2 = [&](const uint4& wv, uint32_t bs, float sc) {
                                float d0 = 0.0f, d1 = 0.0f;
                                const uint32_t qv[4] = {wv.x, wv.y, wv.z, wv.w};
                                #pragma unroll
                                for (uint32_t q = 0u; q < 4u; ++q) {
                                    uint32_t u0, u1, u2, u3;
                                    e2m1x8_to_bf16x2x4_sm121(qv[q], u0, u1, u2, u3);
                                    const float f0 = bf16x2_lo_f32(u0), f1 = bf16x2_hi_f32(u0);
                                    const float f2 = bf16x2_lo_f32(u1), f3 = bf16x2_hi_f32(u1);
                                    const float f4 = bf16x2_lo_f32(u2), f5 = bf16x2_hi_f32(u2);
                                    const float f6 = bf16x2_lo_f32(u3), f7 = bf16x2_hi_f32(u3);
                                    const size_t soff = (size_t)(bs + q) * b2_stride + blk2;
                                    d0 = m5_bf16x8_f32w_fma(d0, f0, f1, f2, f3, f4, f5, f6, f7, s_dyn[soff]);
                                    d1 = m5_bf16x8_f32w_fma(d1, f0, f1, f2, f3, f4, f5, f6, f7, s_dyn[tok_stride + soff]);
                                }
                                a0 = fmaf(d0, sc, a0);
                                a1 = fmaf(d1, sc, a1);
                            };
                            half2(w_lo, 0u, sc0);
                            half2(w_hi, 4u, sc1);
                        }
                        a0 += __shfl_xor_sync(0xffffffffu, a0, 2, 4);
                        a0 += __shfl_xor_sync(0xffffffffu, a0, 1, 4);
                        a1 += __shfl_xor_sync(0xffffffffu, a1, 2, 4);
                        a1 += __shfl_xor_sync(0xffffffffu, a1, 1, 4);
                    }
                    if (sub_lane == 0u) {
                        const float rw0 = g_m5_dedup_sorted_w[off + 0u];
                        const float rw1 = g_m5_dedup_sorted_w[off + 1u];
                        const float v0  = __bfloat162float(__float2bfloat16_rn(a0));
                        const float c0  = __bfloat162float(__float2bfloat16_rn(dev_clamped_relu2(v0, clamp_val)));
                        mid_out[(uint64_t)(off + 0u) * inter_dim + row] = __float2bfloat16_rn(c0 * rw0);
                        const float v1  = __bfloat162float(__float2bfloat16_rn(a1));
                        const float c1  = __bfloat162float(__float2bfloat16_rn(dev_clamped_relu2(v1, clamp_val)));
                        mid_out[(uint64_t)(off + 1u) * inter_dim + row] = __float2bfloat16_rn(c1 * rw1);
                    }
                } else if constexpr (!HAS_HMMA) {
                    float acc_e[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    float acc_o[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    for (uint32_t blk2 = sub_lane; blk2 < n_blk64; blk2 += 4u) {
                        uint4 w_lo{}, w_hi{};
                        float sc0, sc1;
                        m5_ld_evict_first_256b(wp + (blk2 << 5), l2_pol, w_lo, w_hi);
                        ld_s2(blk2 << 1, sc0, sc1);

                        auto half_n = [&](const uint4& wv, uint32_t bs, float sc, float* acc_dst) {
                            float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                            const uint32_t qv[4] = {wv.x, wv.y, wv.z, wv.w};
                            #pragma unroll
                            for (uint32_t q = 0u; q < 4u; ++q) {
                                uint32_t u0, u1, u2, u3;
                                e2m1x8_to_bf16x2x4_sm121(qv[q], u0, u1, u2, u3);
                                const float f0 = bf16x2_lo_f32(u0), f1 = bf16x2_hi_f32(u0);
                                const float f2 = bf16x2_lo_f32(u1), f3 = bf16x2_hi_f32(u1);
                                const float f4 = bf16x2_lo_f32(u2), f5 = bf16x2_hi_f32(u2);
                                const float f6 = bf16x2_lo_f32(u3), f7 = bf16x2_hi_f32(u3);
                                const size_t soff = (size_t)(bs + q) * b2_stride + blk2;
                                #pragma unroll
                                for (uint32_t i = 0u; i < 4u; ++i) {
                                    if (i < cnt) {
                                        d[i] = m5_bf16x8_f32w_fma(d[i], f0, f1, f2, f3, f4, f5, f6, f7, s_dyn[(size_t)i * tok_stride + soff]);
                                    }
                                }
                            }
                            #pragma unroll
                            for (uint32_t i = 0u; i < 4u; ++i) {
                                if (i < cnt) acc_dst[i] = fmaf(d[i], sc, acc_dst[i]);
                            }
                        };
                        half_n(w_lo, 0u, sc0, acc_e);
                        half_n(w_hi, 4u, sc1, acc_o);
                    }
                    #pragma unroll
                    for (uint32_t i = 0u; i < 4u; ++i) {
                        if (i < cnt) {
                            float ve = acc_e[i];
                            float vo = acc_o[i];
                            ve += __shfl_xor_sync(0xffffffffu, ve, 2, 4);
                            vo += __shfl_xor_sync(0xffffffffu, vo, 2, 4);
                            ve += __shfl_xor_sync(0xffffffffu, ve, 1, 4);
                            vo += __shfl_xor_sync(0xffffffffu, vo, 1, 4);
                            if (sub_lane == 0u) {
                                const float rw   = g_m5_dedup_sorted_w[off + i];
                                const float v_bf = __bfloat162float(__float2bfloat16_rn(ve + vo));
                                const float a_bf = __bfloat162float(__float2bfloat16_rn(dev_clamped_relu2(v_bf, clamp_val)));
                                mid_out[(uint64_t)(off + i) * inter_dim + row] = __float2bfloat16_rn(a_bf * rw);
                            }
                        }
                    }
                } else {
                    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    for (uint32_t blk2 = sub_lane; blk2 < n_blk64; blk2 += 4u) {
                        uint4 w_lo{}, w_hi{};
                        float sc0, sc1;
                        m5_ld_evict_first_256b(wp + (blk2 << 5), l2_pol, w_lo, w_hi);
                        ld_s2(blk2 << 1, sc0, sc1);

                        auto half_n = [&](const uint4& wv, uint32_t bs, float sc) {
                            float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                            const uint32_t qv[4] = {wv.x, wv.y, wv.z, wv.w};
                            #pragma unroll
                            for (uint32_t q = 0u; q < 4u; ++q) {
                                uint32_t u0, u1, u2, u3;
                                e2m1x8_to_bf16x2x4_sm121(qv[q], u0, u1, u2, u3);
                                const float f0 = bf16x2_lo_f32(u0), f1 = bf16x2_hi_f32(u0);
                                const float f2 = bf16x2_lo_f32(u1), f3 = bf16x2_hi_f32(u1);
                                const float f4 = bf16x2_lo_f32(u2), f5 = bf16x2_hi_f32(u2);
                                const float f6 = bf16x2_lo_f32(u3), f7 = bf16x2_hi_f32(u3);
                                const size_t soff = (size_t)(bs + q) * b2_stride + blk2;
                                #pragma unroll
                                for (uint32_t i = 0u; i < 4u; ++i) {
                                    if (i < cnt) {
                                        d[i] = m5_bf16x8_f32w_fma(d[i], f0, f1, f2, f3, f4, f5, f6, f7, s_dyn[(size_t)i * tok_stride + soff]);
                                    }
                                }
                            }
                            #pragma unroll
                            for (uint32_t i = 0u; i < 4u; ++i) {
                                if (i < cnt) acc[i] = fmaf(d[i], sc, acc[i]);
                            }
                        };
                        half_n(w_lo, 0u, sc0);
                        half_n(w_hi, 4u, sc1);
                    }
                    #pragma unroll
                    for (uint32_t i = 0u; i < 4u; ++i) {
                        if (i < cnt) {
                            float v = acc[i];
                            v += __shfl_xor_sync(0xffffffffu, v, 2, 4);
                            v += __shfl_xor_sync(0xffffffffu, v, 1, 4);
                            if (sub_lane == 0u) {
                                const float rw   = g_m5_dedup_sorted_w[off + i];
                                const float v_bf = __bfloat162float(__float2bfloat16_rn(v));
                                const float a_bf = __bfloat162float(__float2bfloat16_rn(dev_clamped_relu2(v_bf, clamp_val)));
                                mid_out[(uint64_t)(off + i) * inter_dim + row] = __float2bfloat16_rn(a_bf * rw);
                            }
                        }
                    }
                }
            }
            }
            }
        }
        /* Dynamic work-stealing (0 atomics on iter 0; eliminates wave-tail & Fork-Join Track A stragglers). */
        __syncthreads();
        if (tid == 0u) s_next_w = atomicAdd(&g_m5_dedup_work_ctr[0], 1u);
        __syncthreads();
        w = s_next_w;
    }
    m5_pdl_launch_dependents();
}

template <int N_TILE, int K_TILE, bool HAS_HMMA>
__global__ void __launch_bounds__(128, (N_TILE == 16 && K_TILE == 256) ? 5 : 6) k_m5_expert_down_mxfp4_persist(
    const __nv_bfloat16* __restrict__ mid_in,
    const uint8_t* __restrict__ down_data,
    const uint8_t* __restrict__ down_scale,
    float* __restrict__ acc_scratch,
    uint32_t latent_dim, uint32_t inter_dim)
{
    static_assert(N_TILE == 8 || N_TILE == 16, "N_TILE must be 8 or 16");
    static_assert(K_TILE == 128 || K_TILE == 256, "K_TILE must be 128 or 256");

    constexpr uint32_t K_U4      = (uint32_t)K_TILE >> 3;
    constexpr uint32_t C2_BLK    = (!HAS_HMMA || (N_TILE == 16 && K_TILE == 256)) ? 64u : 32u;
    constexpr bool     C4_IS_256 = (C2_BLK == 64u);

    __shared__ uint32_t s_tok[N_TILE];
    __shared__ uint32_t s_next_w;
    __shared__ union {
        alignas(16) uint4         s_x[2][N_TILE][HAS_HMMA ? K_U4 : 1u];
        alignas(16) __nv_bfloat16 s_out[N_TILE][HAS_HMMA ? (64u + 8u) : 1u];
        alignas(16) uint4         s1[8u][64u];          /* 8 KiB: full inter_dim=4096 in 1 barrier! */
        alignas(16) uint4         c2[2u][8u][C2_BLK];   /* 8 KiB (32) or 16 KiB (64) */
        alignas(16) uint4         c4_256[4u][8u][C4_IS_256 ? 32u : 1u]; /* 16 KiB when HMMA<16,256> */
        alignas(16) uint4         c4_128[4u][4u][32u];  /* 8 KiB: 32/32 active lanes (128b LDG) */
    } sm;

    const uint32_t tid     = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane    = tid & 31u;
    const uint32_t half_k  = inter_dim >> 1;
    const uint32_t n_blk32 = inter_dim >> 5;
    const uint32_t n_blk64 = inter_dim >> 6;
    const bool     s_al2   = (((uintptr_t)down_scale & 1u) == 0u);

    m5_pdl_wait();

    const uint32_t b0    = HAS_HMMA ? m5_pdl_ld_u32(&g_m5_dedup_b_cnt[0]) : 0u;
    const uint32_t b1    = m5_pdl_ld_u32(&g_m5_dedup_b_cnt[1]);
    const uint32_t b2    = m5_pdl_ld_u32(&g_m5_dedup_b_cnt[2]);
    const uint32_t n_m_h = (latent_dim + 63u) >> 6; /* M_TILE = 64 for HMMA */
    const uint32_t n_m_m = (latent_dim + 15u) >> 4; /* M_TILE = 16 for M24 (cnt=2..4) */
    const uint32_t n_m_s = (latent_dim + 31u) >> 5; /* M_TILE = 32 for S1 (cnt==1, 1x mid load -> 32 rows!) */
    const uint32_t w0    = b0 * n_m_h;
    const uint32_t w1    = b1 * n_m_m;
    const uint32_t w2    = b2 * n_m_s;
    const uint32_t w_tot = w0 + w1 + w2;
    if (w_tot == 0u) {
        m5_pdl_launch_dependents();
        return;
    }

    auto ld_s2 = [&](const uint8_t* sp, uint32_t soff, float& s_lo, float& s_hi) {
        if (s_al2) {
            const uint16_t u = *reinterpret_cast<const uint16_t*>(sp + soff);
            s_lo = ue8m0_to_f32((uint8_t)(u & 0xFFu));
            s_hi = ue8m0_to_f32((uint8_t)(u >> 8));
        } else {
            s_lo = ue8m0_to_f32(sp[soff]);
            s_hi = ue8m0_to_f32(sp[soff + 1u]);
        }
    };

    for (uint32_t w = blockIdx.x; w < w_tot; ) {
        if (HAS_HMMA && w < w0) {
            if constexpr (HAS_HMMA) {
                const uint32_t local_tid = w / n_m_h;
                const uint32_t bm        = w - local_tid * n_m_h;
                const uint32_t bm0       = bm << 6;
                const uint32_t tile_id   = g_m5_dedup_b_off[0] + local_tid;

                const uint32_t e_pack  = g_m5_dedup_tile_e[tile_id];
                const uint32_t e       = e_pack & 0x7FFFu;
                const bool     evict_w = ((e_pack & 0x8000u) != 0u);
                const uint32_t cnt     = g_m5_dedup_tile_cnt[tile_id];
                const uint32_t off     = g_m5_dedup_tile_off[tile_id];
                if (cnt > 0u) {

                constexpr uint32_t N_SUB     = (uint32_t)N_TILE / 8u;
                constexpr uint32_t K_U4_LOG2 = (K_TILE == 256) ? 5u : 4u;
                constexpr uint32_t TOTAL_XU4 = (uint32_t)N_TILE * K_U4;
                constexpr uint32_t X_ITERS   = TOTAL_XU4 / 128u;
                constexpr uint32_t X_HALF_IT = (8u * K_U4) / 128u;

                const uint32_t g = lane >> 2;
                const uint32_t t = lane & 3u;

                if (tid < (uint32_t)N_TILE) {
                    s_tok[tid] = (tid < cnt) ? g_m5_dedup_sorted_tok[off + tid] : 0u;
                }
                __syncthreads();

                float d0[N_SUB], d1[N_SUB], d2[N_SUB], d3[N_SUB];
                #pragma unroll
                for (uint32_t in = 0u; in < N_SUB; ++in) {
                    d0[in] = 0.0f; d1[in] = 0.0f; d2[in] = 0.0f; d3[in] = 0.0f;
                }

                const uint64_t l2_pol   = m5_moe_l2_policy(evict_w);
                const uint32_t n_ktiles = (K_TILE == 256) ? (inter_dim >> 8) : (inter_dim >> 7);
                const bool     use_hi   = (N_TILE == 16) && (cnt > 8u);

                const uint32_t r0       = bm0 + warp_id * 16u + g;
                const uint32_t r1       = r0 + 8u;
                const bool     v0       = (r0 < latent_dim);
                const bool     v1       = (r1 < latent_dim);

                const uint32_t lane_w_off = (K_TILE == 256) ? (t << 5) : (t << 4);
                const uint8_t* w0_base  = v0 ? (down_data  + ((uint64_t)e * latent_dim + r0) * half_k  + lane_w_off) : down_data;
                const uint8_t* w1_base  = v1 ? (down_data  + ((uint64_t)e * latent_dim + r1) * half_k  + lane_w_off) : down_data;
                const uint8_t* s0_base  = v0 ? (down_scale + ((uint64_t)e * latent_dim + r0) * n_blk32)              : down_scale;
                const uint8_t* s1_base  = v1 ? (down_scale + ((uint64_t)e * latent_dim + r1) * n_blk32)              : down_scale;
                const bool     s_al4    = (((uintptr_t)down_scale & 3u) == 0u);

                auto issue_x = [&](uint32_t st, uint32_t ki) {
                    const uint32_t k_base = (K_TILE == 256) ? (ki << 8) : (ki << 7);
                    #pragma unroll
                    for (uint32_t it = 0u; it < X_ITERS; ++it) {
                        if (it >= X_HALF_IT && !use_hi) break;
                        const uint32_t idx = tid + it * 128u;
                        const uint32_t c   = idx & (K_U4 - 1u);
                        const uint32_t tok = idx >> K_U4_LOG2;
                        const bool     vx  = (tok < cnt);
                        cp_async_ca_16(&sm.s_x[st][tok][m5_moe_swiz_x128(tok, c)],
                                       vx ? (mid_in + (uint64_t)(off + tok) * inter_dim + k_base + (c << 3)) : mid_in,
                                       vx ? 16 : 0);
                    }
                    cp_async_commit();
                };

                const uint32_t ldm_tok_x2   = lane & 7u;
                const uint32_t ldm_tok_x4   = (lane & 7u) + ((lane >> 4) * 8u);
                const uint32_t ldm_c16_half = (lane >> 3) & 1u;

                if (n_ktiles > 0u) issue_x(0u, 0u);

                auto ld_s4 = [&](const uint8_t* sb, uint32_t soff) -> uint32_t {
                    if (s_al4) return ld_nc_u32(sb + soff);
                    return (uint32_t)sb[soff]
                         | ((uint32_t)sb[soff + 1u] << 8)
                         | ((uint32_t)sb[soff + 2u] << 16)
                         | ((uint32_t)sb[soff + 3u] << 24);
                };

                auto run_blk4_packed = [&](uint32_t st, const uint4& w0_in, const uint4& w1_in,
                                           uint32_t s0_a, uint32_t s0_b, uint32_t s1_a, uint32_t s1_b,
                                           bool odd_half, uint32_t c_base_off, uint32_t c_stride) {
                    uint32_t p0[4], p1[4];
                    m5_moe_repack_mxfp4_k128(w0_in, t, p0[0], p0[1], p0[2], p0[3]);
                    m5_moe_repack_mxfp4_k128(w1_in, t, p1[0], p1[1], p1[2], p1[3]);

                    #pragma unroll
                    for (uint32_t b = 0u; b < 4u; ++b) {
                        uint8_t sb0, sb1;
                        if constexpr (K_TILE == 256) {
                            const uint32_t s0_w = (b < 2u) ? s0_a : s0_b;
                            const uint32_t s1_w = (b < 2u) ? s1_a : s1_b;
                            const uint32_t sh   = ((b & 1u) * 16u) + (odd_half ? 8u : 0u);
                            sb0 = (uint8_t)((s0_w >> sh) & 0xFFu);
                            sb1 = (uint8_t)((s1_w >> sh) & 0xFFu);
                        } else {
                            const uint32_t sh = b * 8u;
                            sb0 = (uint8_t)((s0_a >> sh) & 0xFFu);
                            sb1 = (uint8_t)((s1_a >> sh) & 0xFFu);
                        }
                        const uint32_t sc0 = m5_moe_ue8m0_to_bf16x2(sb0);
                        const uint32_t sc1 = m5_moe_ue8m0_to_bf16x2(sb1);
                        uint32_t e0_0, e0_1, e0_2, e0_3;
                        uint32_t e1_0, e1_1, e1_2, e1_3;
                        e2m1x8_to_bf16x2x4_sm121(p0[b], e0_0, e0_1, e0_2, e0_3);
                        e2m1x8_to_bf16x2x4_sm121(p1[b], e1_0, e1_1, e1_2, e1_3);

                        {
                            const uint32_t a0  = m5_moe_mul_bf16x2(e0_0, sc0);
                            const uint32_t a2  = m5_moe_mul_bf16x2(e0_1, sc0);
                            const uint32_t a1  = m5_moe_mul_bf16x2(e1_0, sc1);
                            const uint32_t a3  = m5_moe_mul_bf16x2(e1_1, sc1);
                            const uint32_t c16 = c_base_off + b * c_stride + ldm_c16_half;
                            if (use_hi) {
                                uint32_t b0_0, b1_0, b0_1, b1_1;
                                m5_moe_ldmatrix_x4(b0_0, b1_0, b0_1, b1_1,
                                                   &sm.s_x[st][ldm_tok_x4][m5_moe_swiz_x128(ldm_tok_x4, c16)]);
                                m5_moe_mma_m16n8k16_bf16_f32(d0[0], d1[0], d2[0], d3[0], a0, a1, a2, a3, b0_0, b1_0);
                                if constexpr (N_TILE == 16) {
                                    m5_moe_mma_m16n8k16_bf16_f32(d0[1], d1[1], d2[1], d3[1], a0, a1, a2, a3, b0_1, b1_1);
                                }
                            } else {
                                uint32_t b0_0, b1_0;
                                m5_moe_ldmatrix_x2(b0_0, b1_0,
                                                   &sm.s_x[st][ldm_tok_x2][m5_moe_swiz_x128(ldm_tok_x2, c16)]);
                                m5_moe_mma_m16n8k16_bf16_f32(d0[0], d1[0], d2[0], d3[0], a0, a1, a2, a3, b0_0, b1_0);
                            }
                        }
                        {
                            const uint32_t a0  = m5_moe_mul_bf16x2(e0_2, sc0);
                            const uint32_t a2  = m5_moe_mul_bf16x2(e0_3, sc0);
                            const uint32_t a1  = m5_moe_mul_bf16x2(e1_2, sc1);
                            const uint32_t a3  = m5_moe_mul_bf16x2(e1_3, sc1);
                            const uint32_t c16 = c_base_off + b * c_stride + 2u + ldm_c16_half;
                            if (use_hi) {
                                uint32_t b0_0, b1_0, b0_1, b1_1;
                                m5_moe_ldmatrix_x4(b0_0, b1_0, b0_1, b1_1,
                                                   &sm.s_x[st][ldm_tok_x4][m5_moe_swiz_x128(ldm_tok_x4, c16)]);
                                m5_moe_mma_m16n8k16_bf16_f32(d0[0], d1[0], d2[0], d3[0], a0, a1, a2, a3, b0_0, b1_0);
                                if constexpr (N_TILE == 16) {
                                    m5_moe_mma_m16n8k16_bf16_f32(d0[1], d1[1], d2[1], d3[1], a0, a1, a2, a3, b0_1, b1_1);
                                }
                            } else {
                                uint32_t b0_0, b1_0;
                                m5_moe_ldmatrix_x2(b0_0, b1_0,
                                                   &sm.s_x[st][ldm_tok_x2][m5_moe_swiz_x128(ldm_tok_x2, c16)]);
                                m5_moe_mma_m16n8k16_bf16_f32(d0[0], d1[0], d2[0], d3[0], a0, a1, a2, a3, b0_0, b1_0);
                            }
                        }
                    }
                };

                for (uint32_t ki = 0u; ki < n_ktiles; ++ki) {
                    const uint32_t st = ki & 1u;
                    if constexpr (K_TILE == 256) {
                        const uint32_t kb    = ki << 7;
                        const uint32_t s_off = ki << 3;
                        uint4 w0a = make_uint4(0u, 0u, 0u, 0u), w0b = make_uint4(0u, 0u, 0u, 0u);
                        uint4 w1a = make_uint4(0u, 0u, 0u, 0u), w1b = make_uint4(0u, 0u, 0u, 0u);
                        uint32_t s0_lo = 0u, s0_hi = 0u, s1_lo = 0u, s1_hi = 0u;
                        if (v0) {
                            m5_ld_evict_first_256b(w0_base + kb, l2_pol, w0a, w0b);
                            s0_lo = ld_s4(s0_base, s_off);
                            s0_hi = ld_s4(s0_base, s_off + 4u);
                        }
                        if (v1) {
                            m5_ld_evict_first_256b(w1_base + kb, l2_pol, w1a, w1b);
                            s1_lo = ld_s4(s1_base, s_off);
                            s1_hi = ld_s4(s1_base, s_off + 4u);
                        }
                        cp_async_wait_all();
                        __syncthreads();
                        if (ki + 1u < n_ktiles) issue_x(st ^ 1u, ki + 1u);
                        run_blk4_packed(st, w0a, w1a, s0_lo, s0_hi, s1_lo, s1_hi, false, 0u, 8u);
                        run_blk4_packed(st, w0b, w1b, s0_lo, s0_hi, s1_lo, s1_hi, true,  4u, 8u);
                    } else {
                        const uint32_t kb    = ki << 6;
                        const uint32_t s_off = ki << 2;
                        uint4 w0 = v0 ? m5_ld_evict_first_128b(w0_base + kb, l2_pol) : make_uint4(0u, 0u, 0u, 0u);
                        uint4 w1 = v1 ? m5_ld_evict_first_128b(w1_base + kb, l2_pol) : make_uint4(0u, 0u, 0u, 0u);
                        uint32_t s0_pack = v0 ? ld_s4(s0_base, s_off) : 0u;
                        uint32_t s1_pack = v1 ? ld_s4(s1_base, s_off) : 0u;
                        cp_async_wait_all();
                        __syncthreads();
                        if (ki + 1u < n_ktiles) issue_x(st ^ 1u, ki + 1u);
                        run_blk4_packed(st, w0, w1, s0_pack, 0u, s1_pack, 0u, false, 0u, 4u);
                    }
                }
                __syncthreads();

                const uint32_t lr0 = warp_id * 16u + g;
                const uint32_t lr1 = lr0 + 8u;
                #pragma unroll
                for (uint32_t in = 0u; in < N_SUB; ++in) {
                    if (in == 1u && !use_hi) break;
                    const uint32_t ta = in * 8u + t * 2u;
                    const uint32_t tb = ta + 1u;
                    if (ta < cnt) {
                        sm.s_out[ta][lr0] = __float2bfloat16_rn(d0[in]);
                        sm.s_out[ta][lr1] = __float2bfloat16_rn(d2[in]);
                    }
                    if (tb < cnt) {
                        sm.s_out[tb][lr0] = __float2bfloat16_rn(d1[in]);
                        sm.s_out[tb][lr1] = __float2bfloat16_rn(d3[in]);
                    }
                }
                __syncthreads();

                const uint32_t col = tid & 63u;
                const uint32_t gm  = bm0 + col;
                if (gm < latent_dim) {
                    for (uint32_t tok = (tid >> 6); tok < cnt; tok += 2u) {
                        const float val = __bfloat162float(sm.s_out[tok][col]);
                        atomicAdd(&acc_scratch[(uint64_t)s_tok[tok] * latent_dim + gm], val);
                    }
                }
                }
            }
        } else if (w < w0 + w1) {
            /* Bucket 1 (cnt == 2..4): M_TILE = 16 (4 rows/warp = 2 passes x 2 rows/warp) */
            const uint32_t lw        = w - w0;
            const uint32_t local_tid = lw / n_m_m;
            const uint32_t bm        = lw - local_tid * n_m_m;
            const uint32_t bm0       = bm << 4;
            const uint32_t tile_id   = g_m5_dedup_b_off[1] + local_tid;

            const uint32_t e_pack  = g_m5_dedup_tile_e[tile_id];
            const uint32_t e       = e_pack & 0x7FFFu;
            const bool     evict_w = ((e_pack & 0x8000u) != 0u);
            const uint32_t cnt     = g_m5_dedup_tile_cnt[tile_id];
            const uint32_t off     = g_m5_dedup_tile_off[tile_id];
            if (cnt > 0u) {

            const uint64_t l2_pol = m5_moe_l2_policy(evict_w);

            if (cnt == 2u) {
                float a0_0_p0 = 0.0f, a0_1_p0 = 0.0f, a1_0_p0 = 0.0f, a1_1_p0 = 0.0f;
                float a0_0_p1 = 0.0f, a0_1_p1 = 0.0f, a1_0_p1 = 0.0f, a1_1_p1 = 0.0f;
                const uint4* src0 = reinterpret_cast<const uint4*>(mid_in + (uint64_t)(off + 0u) * inter_dim);
                const uint4* src1 = reinterpret_cast<const uint4*>(mid_in + (uint64_t)(off + 1u) * inter_dim);

                for (uint32_t b2_0 = 0u; b2_0 < n_blk64; b2_0 += C2_BLK) {
                    const uint32_t rem    = n_blk64 - b2_0;
                    const uint32_t n_cur  = (rem < C2_BLK) ? rem : C2_BLK;
                    const uint32_t cur_u4 = n_cur << 3;
                    for (uint32_t vi = tid; vi < cur_u4; vi += 128u) {
                        const uint32_t lb2  = vi >> 3;
                        const uint32_t sub8 = vi & 7u;
                        const uint32_t slot = lb2 ^ sub8;
                        sm.c2[0u][sub8][slot] = m5_pdl_ld_u4(src0 + (b2_0 << 3) + vi);
                        sm.c2[1u][sub8][slot] = m5_pdl_ld_u4(src1 + (b2_0 << 3) + vi);
                    }
                    __syncthreads();

                    #pragma unroll 1
                    for (uint32_t p = 0u; p < 2u; ++p) {
                        const uint32_t row0 = bm0 + (warp_id * 2u + p) * 2u;
                        const bool     v0   = (row0 + 0u < latent_dim);
                        const bool     v1   = (row0 + 1u < latent_dim);
                        if (!v0) continue;

                        const uint64_t rg0 = (uint64_t)e * latent_dim + row0;
                        const uint8_t* wp0 = down_data  + rg0 * half_k;
                        const uint8_t* sp0 = down_scale + rg0 * n_blk32;

                        float t00 = (p == 0u) ? a0_0_p0 : a0_0_p1;
                        float t01 = (p == 0u) ? a0_1_p0 : a0_1_p1;
                        float t10 = (p == 0u) ? a1_0_p0 : a1_0_p1;
                        float t11 = (p == 0u) ? a1_1_p0 : a1_1_p1;
                        for (uint32_t lb2 = lane; lb2 < n_cur; lb2 += 32u) {
                            const uint32_t blk2  = b2_0 + lb2;
                            const uint32_t b_off = blk2 << 5;
                            const uint32_t s_off = blk2 << 1;
                            uint4 wa_lo{}, wa_hi{}, wb_lo{}, wb_hi{};
                            float sca0 = 0.0f, sca1 = 0.0f, scb0 = 0.0f, scb1 = 0.0f;
                            m5_ld_evict_first_256b(wp0 + b_off, l2_pol, wa_lo, wa_hi);
                            ld_s2(sp0, s_off, sca0, sca1);
                            if (v1) {
                                m5_ld_evict_first_256b(wp0 + half_k + b_off, l2_pol, wb_lo, wb_hi);
                                ld_s2(sp0 + n_blk32, s_off, scb0, scb1);
                            }

                            auto run_half2 = [&](const uint4& wa, const uint4& wb, uint32_t bs, float sa, float sb) {
                                float da0 = 0.0f, da1 = 0.0f, db0 = 0.0f, db1 = 0.0f;
                                const uint32_t qa[4] = {wa.x, wa.y, wa.z, wa.w};
                                const uint32_t qb[4] = {wb.x, wb.y, wb.z, wb.w};
                                #pragma unroll
                                for (uint32_t q = 0u; q < 4u; ++q) {
                                    const uint32_t sub8 = bs + q;
                                    const uint32_t slot = lb2 ^ sub8;
                                    const uint4 x0 = sm.c2[0u][sub8][slot];
                                    const uint4 x1 = sm.c2[1u][sub8][slot];
                                    uint32_t u0, u1, u2, u3;
                                    e2m1x8_to_bf16x2x4_sm121(qa[q], u0, u1, u2, u3);
                                    da0 = m5_bf16x8_unpacked_fma(da0, u0, u1, u2, u3, x0);
                                    da1 = m5_bf16x8_unpacked_fma(da1, u0, u1, u2, u3, x1);
                                    if (v1) {
                                        e2m1x8_to_bf16x2x4_sm121(qb[q], u0, u1, u2, u3);
                                        db0 = m5_bf16x8_unpacked_fma(db0, u0, u1, u2, u3, x0);
                                        db1 = m5_bf16x8_unpacked_fma(db1, u0, u1, u2, u3, x1);
                                    }
                                }
                                t00 = fmaf(da0, sa, t00); t01 = fmaf(da1, sa, t01);
                                if (v1) { t10 = fmaf(db0, sb, t10); t11 = fmaf(db1, sb, t11); }
                            };
                            run_half2(wa_lo, wb_lo, 0u, sca0, scb0);
                            run_half2(wa_hi, wb_hi, 4u, sca1, scb1);
                        }
                        if (p == 0u) { a0_0_p0 = t00; a0_1_p0 = t01; a1_0_p0 = t10; a1_1_p0 = t11; }
                        else         { a0_0_p1 = t00; a0_1_p1 = t01; a1_0_p1 = t10; a1_1_p1 = t11; }
                    }
                    if (b2_0 + C2_BLK < n_blk64) __syncthreads();
                }

                const uint32_t t0 = g_m5_dedup_sorted_tok[off + 0u];
                const uint32_t t1 = g_m5_dedup_sorted_tok[off + 1u];
                auto emit_c2 = [&](uint32_t p, float x00, float x01, float x10, float x11) {
                    const uint32_t row0 = bm0 + (warp_id * 2u + p) * 2u;
                    const bool     v0   = (row0 + 0u < latent_dim);
                    const bool     v1   = (row0 + 1u < latent_dim);
                    if (v0) {
                        const float s0_0 = warp_sum(x00);
                        const float s1_0 = v1 ? warp_sum(x10) : 0.0f;
                        const float s0_1 = warp_sum(x01);
                        const float s1_1 = v1 ? warp_sum(x11) : 0.0f;
                        if (lane == 0u) {
                            const uint64_t o0 = (uint64_t)t0 * latent_dim + row0;
                            const uint64_t o1 = (uint64_t)t1 * latent_dim + row0;
                            atomicAdd(&acc_scratch[o0 + 0u], __bfloat162float(__float2bfloat16_rn(s0_0)));
                            if (v1) atomicAdd(&acc_scratch[o0 + 1u], __bfloat162float(__float2bfloat16_rn(s1_0)));
                            atomicAdd(&acc_scratch[o1 + 0u], __bfloat162float(__float2bfloat16_rn(s0_1)));
                            if (v1) atomicAdd(&acc_scratch[o1 + 1u], __bfloat162float(__float2bfloat16_rn(s1_1)));
                        }
                    }
                };
                emit_c2(0u, a0_0_p0, a0_1_p0, a1_0_p0, a1_1_p0);
                emit_c2(1u, a0_0_p1, a0_1_p1, a1_0_p1, a1_1_p1);
            } else {
                /* cnt == 3..4: 2 passes x 2 rows/warp = 16 rows/CTA (reuses acc0[4], acc1[4] across passes) */
                #pragma unroll 1
                for (uint32_t p = 0u; p < 2u; ++p) {
                    if (p > 0u) __syncthreads();
                    const uint32_t row0 = bm0 + (warp_id * 2u + p) * 2u;
                    const bool     v0   = (row0 + 0u < latent_dim);
                    const bool     v1   = (row0 + 1u < latent_dim);
                    const uint64_t rg0  = (uint64_t)e * latent_dim + row0;
                    const uint8_t* wp0  = down_data  + rg0 * half_k;
                    const uint8_t* sp0  = down_scale + rg0 * n_blk32;

                    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

                    if constexpr (C4_IS_256) {
                        for (uint32_t b2_0 = 0u; b2_0 < n_blk64; b2_0 += 32u) {
                            const uint32_t rem    = n_blk64 - b2_0;
                            const uint32_t n_cur  = (rem < 32u) ? rem : 32u;
                            const uint32_t cur_u4 = n_cur << 3;
                            for (uint32_t i = 0u; i < cnt; ++i) {
                                const uint4* src_i = reinterpret_cast<const uint4*>(mid_in + (uint64_t)(off + i) * inter_dim);
                                for (uint32_t vi = tid; vi < cur_u4; vi += 128u) {
                                    const uint32_t lb2  = vi >> 3;
                                    const uint32_t sub8 = vi & 7u;
                                    sm.c4_256[i][sub8][lb2 ^ sub8] = m5_pdl_ld_u4(src_i + (b2_0 << 3) + vi);
                                }
                            }
                            __syncthreads();

                            if (v0 && lane < n_cur) {
                                const uint32_t blk2  = b2_0 + lane;
                                const uint32_t b_off = blk2 << 5;
                                const uint32_t s_off = blk2 << 1;
                                #pragma unroll 1
                                for (uint32_t r = 0u; r < 2u; ++r) {
                                    if (r == 1u && !v1) continue;
                                    uint4 w_lo{}, w_hi{};
                                    float sc0 = 0.0f, sc1 = 0.0f;
                                    m5_ld_evict_first_256b(wp0 + (uint64_t)r * half_k + b_off, l2_pol, w_lo, w_hi);
                                    ld_s2(sp0 + (uint64_t)r * n_blk32, s_off, sc0, sc1);

                                    auto run_half_n = [&](const uint4& wv, uint32_t bs, float sc) {
                                        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                                        const uint32_t qv[4] = {wv.x, wv.y, wv.z, wv.w};
                                        #pragma unroll
                                        for (uint32_t q = 0u; q < 4u; ++q) {
                                            uint32_t u0, u1, u2, u3;
                                            e2m1x8_to_bf16x2x4_sm121(qv[q], u0, u1, u2, u3);
                                            const uint32_t sub8 = bs + q;
                                            const uint32_t slot = lane ^ sub8;
                                            #pragma unroll
                                            for (uint32_t i = 0u; i < 4u; ++i) {
                                                if (i < cnt) {
                                                    d[i] = m5_bf16x8_unpacked_fma(d[i], u0, u1, u2, u3, sm.c4_256[i][sub8][slot]);
                                                }
                                            }
                                        }
                                        #pragma unroll
                                        for (uint32_t i = 0u; i < 4u; ++i) {
                                            if (i < cnt) {
                                                if (r == 0u) acc0[i] = fmaf(d[i], sc, acc0[i]);
                                                else         acc1[i] = fmaf(d[i], sc, acc1[i]);
                                            }
                                        }
                                    };
                                    run_half_n(w_lo, 0u, sc0);
                                    run_half_n(w_hi, 4u, sc1);
                                }
                            }
                            if (b2_0 + 32u < n_blk64) __syncthreads();
                        }
                    } else {
                        /* 8 KiB SMEM path: 32 blk32/chunk = 32/32 active lanes via 128b LDG, 0 bank conflicts! */
                        for (uint32_t b_0 = 0u; b_0 < n_blk32; b_0 += 32u) {
                            const uint32_t rem    = n_blk32 - b_0;
                            const uint32_t n_cur  = (rem < 32u) ? rem : 32u;
                            const uint32_t cur_u4 = n_cur << 2;
                            for (uint32_t i = 0u; i < cnt; ++i) {
                                const uint4* src_i = reinterpret_cast<const uint4*>(mid_in + (uint64_t)(off + i) * inter_dim);
                                for (uint32_t vi = tid; vi < cur_u4; vi += 128u) {
                                    const uint32_t lb   = vi >> 2;
                                    const uint32_t sub4 = vi & 3u;
                                    sm.c4_128[i][sub4][lb ^ (sub4 << 1)] = m5_pdl_ld_u4(src_i + (b_0 << 2) + vi);
                                }
                            }
                            __syncthreads();

                            if (v0 && lane < n_cur) {
                                const uint32_t blk = b_0 + lane;
                                #pragma unroll 1
                                for (uint32_t r = 0u; r < 2u; ++r) {
                                    if (r == 1u && !v1) continue;
                                    const uint4 wv = m5_ld_evict_first_128b(wp0 + (uint64_t)r * half_k + (blk << 4), l2_pol);
                                    const float sc = ue8m0_to_f32(sp0[(uint64_t)r * n_blk32 + blk]);
                                    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                                    const uint32_t qv[4] = {wv.x, wv.y, wv.z, wv.w};
                                    #pragma unroll
                                    for (uint32_t q = 0u; q < 4u; ++q) {
                                        uint32_t u0, u1, u2, u3;
                                        e2m1x8_to_bf16x2x4_sm121(qv[q], u0, u1, u2, u3);
                                        const uint32_t slot = lane ^ (q << 1);
                                        #pragma unroll
                                        for (uint32_t i = 0u; i < 4u; ++i) {
                                            if (i < cnt) {
                                                d[i] = m5_bf16x8_unpacked_fma(d[i], u0, u1, u2, u3, sm.c4_128[i][q][slot]);
                                            }
                                        }
                                    }
                                    #pragma unroll
                                    for (uint32_t i = 0u; i < 4u; ++i) {
                                        if (i < cnt) {
                                            if (r == 0u) acc0[i] = fmaf(d[i], sc, acc0[i]);
                                            else         acc1[i] = fmaf(d[i], sc, acc1[i]);
                                        }
                                    }
                                }
                            }
                            if (b_0 + 32u < n_blk32) __syncthreads();
                        }
                    }

                    if (v0) {
                        #pragma unroll
                        for (uint32_t i = 0u; i < 4u; ++i) {
                            if (i < cnt) {
                                const float s0 = warp_sum(acc0[i]);
                                const float s1 = v1 ? warp_sum(acc1[i]) : 0.0f;
                                if (lane == 0u) {
                                    const uint32_t tok = g_m5_dedup_sorted_tok[off + i];
                                    const uint64_t oo  = (uint64_t)tok * latent_dim + row0;
                                    atomicAdd(&acc_scratch[oo + 0u], __bfloat162float(__float2bfloat16_rn(s0)));
                                    if (v1) atomicAdd(&acc_scratch[oo + 1u], __bfloat162float(__float2bfloat16_rn(s1)));
                                }
                            }
                        }
                    }
                }
            }
            }
        } else {
            /* Bucket 2 (cnt == 1): M_TILE = 32 (8 rows/warp = 4 passes x 2 rows/warp),
             * 8 KiB SMEM holds FULL inter_dim=4096 in 1 single load + 1 barrier for all 32 rows! */
            const uint32_t lw        = w - (w0 + w1);
            const uint32_t local_tid = lw / n_m_s;
            const uint32_t bm        = lw - local_tid * n_m_s;
            const uint32_t bm0       = bm << 5;
            const uint32_t tile_id   = g_m5_dedup_b_off[2] + local_tid;

            const uint32_t e_pack  = g_m5_dedup_tile_e[tile_id];
            const uint32_t e       = e_pack & 0x7FFFu;
            const bool     evict_w = ((e_pack & 0x8000u) != 0u);
            const uint32_t off     = g_m5_dedup_tile_off[tile_id];
            const uint64_t l2_pol  = m5_moe_l2_policy(evict_w);
            const uint4*   src_base = reinterpret_cast<const uint4*>(mid_in + (uint64_t)off * inter_dim);
            const uint32_t tok      = g_m5_dedup_sorted_tok[off];

            if (n_blk64 <= 64u) {
                /* Single-load fast path (100% of Mistral-5-Nano inter_dim=4096): 1 load + 1 barrier -> 32 rows! */
                const uint32_t cur_u4 = n_blk64 << 3;
                for (uint32_t vi = tid; vi < cur_u4; vi += 128u) {
                    const uint32_t lb2  = vi >> 3;
                    const uint32_t sub8 = vi & 7u;
                    sm.s1[sub8][lb2 ^ sub8] = m5_pdl_ld_u4(src_base + vi);
                }
                __syncthreads();

                #pragma unroll 1
                for (uint32_t p = 0u; p < 4u; ++p) {
                    const uint32_t row0 = bm0 + (warp_id * 4u + p) * 2u;
                    const bool     v0   = (row0 + 0u < latent_dim);
                    const bool     v1   = (row0 + 1u < latent_dim);
                    if (!v0) continue;

                    const uint64_t rg0 = (uint64_t)e * latent_dim + row0;
                    const uint8_t* wp0 = down_data  + rg0 * half_k;
                    const uint8_t* sp0 = down_scale + rg0 * n_blk32;
                    float a0 = 0.0f, a1 = 0.0f;

                    if (v1 && n_blk64 == 64u) {
                        #pragma unroll
                        for (uint32_t it = 0u; it < 2u; ++it) {
                            const uint32_t lb2   = lane + (it << 5);
                            const uint32_t b_off = lb2 << 5;
                            const uint32_t s_off = lb2 << 1;
                            uint4 wa_lo{}, wa_hi{}, wb_lo{}, wb_hi{};
                            float sca0, sca1, scb0, scb1;
                            m5_ld_evict_first_256b(wp0 + b_off, l2_pol, wa_lo, wa_hi);
                            m5_ld_evict_first_256b(wp0 + half_k + b_off, l2_pol, wb_lo, wb_hi);
                            ld_s2(sp0, s_off, sca0, sca1);
                            ld_s2(sp0 + n_blk32, s_off, scb0, scb1);

                            float da0, db0;
                            { const uint4 x = sm.s1[0u][lb2 ^ 0u]; da0 = m5_e2m1x8_bf16x8_fma(0.0f, wa_lo.x, x); db0 = m5_e2m1x8_bf16x8_fma(0.0f, wb_lo.x, x); }
                            { const uint4 x = sm.s1[1u][lb2 ^ 1u]; da0 = m5_e2m1x8_bf16x8_fma(da0,  wa_lo.y, x); db0 = m5_e2m1x8_bf16x8_fma(db0,  wb_lo.y, x); }
                            { const uint4 x = sm.s1[2u][lb2 ^ 2u]; da0 = m5_e2m1x8_bf16x8_fma(da0,  wa_lo.z, x); db0 = m5_e2m1x8_bf16x8_fma(db0,  wb_lo.z, x); }
                            { const uint4 x = sm.s1[3u][lb2 ^ 3u]; da0 = m5_e2m1x8_bf16x8_fma(da0,  wa_lo.w, x); db0 = m5_e2m1x8_bf16x8_fma(db0,  wb_lo.w, x); }
                            a0 = fmaf(da0, sca0, a0);
                            a1 = fmaf(db0, scb0, a1);

                            float da1, db1;
                            { const uint4 x = sm.s1[4u][lb2 ^ 4u]; da1 = m5_e2m1x8_bf16x8_fma(0.0f, wa_hi.x, x); db1 = m5_e2m1x8_bf16x8_fma(0.0f, wb_hi.x, x); }
                            { const uint4 x = sm.s1[5u][lb2 ^ 5u]; da1 = m5_e2m1x8_bf16x8_fma(da1,  wa_hi.y, x); db1 = m5_e2m1x8_bf16x8_fma(db1,  wb_hi.y, x); }
                            { const uint4 x = sm.s1[6u][lb2 ^ 6u]; da1 = m5_e2m1x8_bf16x8_fma(da1,  wa_hi.z, x); db1 = m5_e2m1x8_bf16x8_fma(db1,  wb_hi.z, x); }
                            { const uint4 x = sm.s1[7u][lb2 ^ 7u]; da1 = m5_e2m1x8_bf16x8_fma(da1,  wa_hi.w, x); db1 = m5_e2m1x8_bf16x8_fma(db1,  wb_hi.w, x); }
                            a0 = fmaf(da1, sca1, a0);
                            a1 = fmaf(db1, scb1, a1);
                        }
                    } else {
                        for (uint32_t lb2 = lane; lb2 < n_blk64; lb2 += 32u) {
                            const uint32_t b_off = lb2 << 5;
                            const uint32_t s_off = lb2 << 1;
                            uint4 wa_lo{}, wa_hi{}, wb_lo{}, wb_hi{};
                            float sca0 = 0.0f, sca1 = 0.0f, scb0 = 0.0f, scb1 = 0.0f;
                            m5_ld_evict_first_256b(wp0 + b_off, l2_pol, wa_lo, wa_hi);
                            ld_s2(sp0, s_off, sca0, sca1);
                            if (v1) {
                                m5_ld_evict_first_256b(wp0 + half_k + b_off, l2_pol, wb_lo, wb_hi);
                                ld_s2(sp0 + n_blk32, s_off, scb0, scb1);
                            }

                            float da0, db0 = 0.0f;
                            { const uint4 x = sm.s1[0u][lb2 ^ 0u]; da0 = m5_e2m1x8_bf16x8_fma(0.0f, wa_lo.x, x); if (v1) db0 = m5_e2m1x8_bf16x8_fma(0.0f, wb_lo.x, x); }
                            { const uint4 x = sm.s1[1u][lb2 ^ 1u]; da0 = m5_e2m1x8_bf16x8_fma(da0,  wa_lo.y, x); if (v1) db0 = m5_e2m1x8_bf16x8_fma(db0,  wb_lo.y, x); }
                            { const uint4 x = sm.s1[2u][lb2 ^ 2u]; da0 = m5_e2m1x8_bf16x8_fma(da0,  wa_lo.z, x); if (v1) db0 = m5_e2m1x8_bf16x8_fma(db0,  wb_lo.z, x); }
                            { const uint4 x = sm.s1[3u][lb2 ^ 3u]; da0 = m5_e2m1x8_bf16x8_fma(da0,  wa_lo.w, x); if (v1) db0 = m5_e2m1x8_bf16x8_fma(db0,  wb_lo.w, x); }
                            a0 = fmaf(da0, sca0, a0);
                            if (v1) a1 = fmaf(db0, scb0, a1);

                            float da1, db1 = 0.0f;
                            { const uint4 x = sm.s1[4u][lb2 ^ 4u]; da1 = m5_e2m1x8_bf16x8_fma(0.0f, wa_hi.x, x); if (v1) db1 = m5_e2m1x8_bf16x8_fma(0.0f, wb_hi.x, x); }
                            { const uint4 x = sm.s1[5u][lb2 ^ 5u]; da1 = m5_e2m1x8_bf16x8_fma(da1,  wa_hi.y, x); if (v1) db1 = m5_e2m1x8_bf16x8_fma(db1,  wb_hi.y, x); }
                            { const uint4 x = sm.s1[6u][lb2 ^ 6u]; da1 = m5_e2m1x8_bf16x8_fma(da1,  wa_hi.z, x); if (v1) db1 = m5_e2m1x8_bf16x8_fma(db1,  wb_hi.z, x); }
                            { const uint4 x = sm.s1[7u][lb2 ^ 7u]; da1 = m5_e2m1x8_bf16x8_fma(da1,  wa_hi.w, x); if (v1) db1 = m5_e2m1x8_bf16x8_fma(db1,  wb_hi.w, x); }
                            a0 = fmaf(da1, sca1, a0);
                            if (v1) a1 = fmaf(db1, scb1, a1);
                        }
                    }

                    const float s0 = warp_sum(a0);
                    const float s1 = v1 ? warp_sum(a1) : 0.0f;
                    if (lane == 0u) {
                        const uint64_t out_off = (uint64_t)tok * latent_dim + row0;
                        atomicAdd(&acc_scratch[out_off + 0u], __bfloat162float(__float2bfloat16_rn(s0)));
                        if (v1) atomicAdd(&acc_scratch[out_off + 1u], __bfloat162float(__float2bfloat16_rn(s1)));
                    }
                }
            } else {
                /* Multi-chunk general fallback (e.g. M5 Flash inter_dim=7168): 2 sub-groups of 2 passes */
                #pragma unroll 1
                for (uint32_t g2 = 0u; g2 < 2u; ++g2) {
                    if (g2 > 0u) __syncthreads();
                    float acc0_p0 = 0.0f, acc0_p1 = 0.0f;
                    float acc1_p0 = 0.0f, acc1_p1 = 0.0f;

                    for (uint32_t b2_0 = 0u; b2_0 < n_blk64; b2_0 += 64u) {
                        const uint32_t rem    = n_blk64 - b2_0;
                        const uint32_t n_cur  = (rem < 64u) ? rem : 64u;
                        const uint32_t cur_u4 = n_cur << 3;
                        const uint4*   src_p  = src_base + (b2_0 << 3);
                        for (uint32_t vi = tid; vi < cur_u4; vi += 128u) {
                            const uint32_t lb2  = vi >> 3;
                            const uint32_t sub8 = vi & 7u;
                            sm.s1[sub8][lb2 ^ sub8] = m5_pdl_ld_u4(src_p + vi);
                        }
                        __syncthreads();

                        #pragma unroll 1
                        for (uint32_t p = 0u; p < 2u; ++p) {
                            const uint32_t row0 = bm0 + (warp_id * 4u + g2 * 2u + p) * 2u;
                            const bool     v0   = (row0 + 0u < latent_dim);
                            const bool     v1   = (row0 + 1u < latent_dim);
                            if (!v0) continue;

                            const uint64_t rg0 = (uint64_t)e * latent_dim + row0;
                            const uint8_t* wp0 = down_data  + rg0 * half_k;
                            const uint8_t* sp0 = down_scale + rg0 * n_blk32;
                            float a0 = (p == 0u) ? acc0_p0 : acc0_p1;
                            float a1 = (p == 0u) ? acc1_p0 : acc1_p1;

                            for (uint32_t lb2 = lane; lb2 < n_cur; lb2 += 32u) {
                                const uint32_t blk2  = b2_0 + lb2;
                                const uint32_t b_off = blk2 << 5;
                                const uint32_t s_off = blk2 << 1;
                                uint4 wa_lo{}, wa_hi{}, wb_lo{}, wb_hi{};
                                float sca0 = 0.0f, sca1 = 0.0f, scb0 = 0.0f, scb1 = 0.0f;
                                m5_ld_evict_first_256b(wp0 + b_off, l2_pol, wa_lo, wa_hi);
                                ld_s2(sp0, s_off, sca0, sca1);
                                if (v1) {
                                    m5_ld_evict_first_256b(wp0 + half_k + b_off, l2_pol, wb_lo, wb_hi);
                                    ld_s2(sp0 + n_blk32, s_off, scb0, scb1);
                                }

                                float da0, db0 = 0.0f;
                                { const uint4 x = sm.s1[0u][lb2 ^ 0u]; da0 = m5_e2m1x8_bf16x8_fma(0.0f, wa_lo.x, x); if (v1) db0 = m5_e2m1x8_bf16x8_fma(0.0f, wb_lo.x, x); }
                                { const uint4 x = sm.s1[1u][lb2 ^ 1u]; da0 = m5_e2m1x8_bf16x8_fma(da0,  wa_lo.y, x); if (v1) db0 = m5_e2m1x8_bf16x8_fma(db0,  wb_lo.y, x); }
                                { const uint4 x = sm.s1[2u][lb2 ^ 2u]; da0 = m5_e2m1x8_bf16x8_fma(da0,  wa_lo.z, x); if (v1) db0 = m5_e2m1x8_bf16x8_fma(db0,  wb_lo.z, x); }
                                { const uint4 x = sm.s1[3u][lb2 ^ 3u]; da0 = m5_e2m1x8_bf16x8_fma(da0,  wa_lo.w, x); if (v1) db0 = m5_e2m1x8_bf16x8_fma(db0,  wb_lo.w, x); }
                                a0 = fmaf(da0, sca0, a0);
                                if (v1) a1 = fmaf(db0, scb0, a1);

                                float da1, db1 = 0.0f;
                                { const uint4 x = sm.s1[4u][lb2 ^ 4u]; da1 = m5_e2m1x8_bf16x8_fma(0.0f, wa_hi.x, x); if (v1) db1 = m5_e2m1x8_bf16x8_fma(0.0f, wb_hi.x, x); }
                                { const uint4 x = sm.s1[5u][lb2 ^ 5u]; da1 = m5_e2m1x8_bf16x8_fma(da1,  wa_hi.y, x); if (v1) db1 = m5_e2m1x8_bf16x8_fma(db1,  wb_hi.y, x); }
                                { const uint4 x = sm.s1[6u][lb2 ^ 6u]; da1 = m5_e2m1x8_bf16x8_fma(da1,  wa_hi.z, x); if (v1) db1 = m5_e2m1x8_bf16x8_fma(db1,  wb_hi.z, x); }
                                { const uint4 x = sm.s1[7u][lb2 ^ 7u]; da1 = m5_e2m1x8_bf16x8_fma(da1,  wa_hi.w, x); if (v1) db1 = m5_e2m1x8_bf16x8_fma(db1,  wb_hi.w, x); }
                                a0 = fmaf(da1, sca1, a0);
                                if (v1) a1 = fmaf(db1, scb1, a1);
                            }
                            if (p == 0u) { acc0_p0 = a0; acc1_p0 = a1; }
                            else         { acc0_p1 = a0; acc1_p1 = a1; }
                        }
                        if (b2_0 + 64u < n_blk64) __syncthreads();
                    }

                    auto emit_s1 = [&](uint32_t p, float x0, float x1) {
                        const uint32_t row0 = bm0 + (warp_id * 4u + g2 * 2u + p) * 2u;
                        const bool     v0   = (row0 + 0u < latent_dim);
                        const bool     v1   = (row0 + 1u < latent_dim);
                        if (v0) {
                            const float s0 = warp_sum(x0);
                            const float s1 = v1 ? warp_sum(x1) : 0.0f;
                            if (lane == 0u) {
                                const uint64_t out_off = (uint64_t)tok * latent_dim + row0;
                                atomicAdd(&acc_scratch[out_off + 0u], __bfloat162float(__float2bfloat16_rn(s0)));
                                if (v1) atomicAdd(&acc_scratch[out_off + 1u], __bfloat162float(__float2bfloat16_rn(s1)));
                            }
                        }
                    };
                    emit_s1(0u, acc0_p0, acc1_p0);
                    emit_s1(1u, acc0_p1, acc1_p1);
                }
            }
        }
        __syncthreads();
        if (tid == 0u) s_next_w = atomicAdd(&g_m5_dedup_work_ctr[1], 1u);
        __syncthreads();
        w = s_next_w;
    }
    m5_pdl_launch_dependents();
}

/* Exact IEEE-754 FMA T=2..4 Deduplicated MXFP4 Up-Proj (MTP-3 verify):
 *   - 8-lane sub-warps -> 32/32 lanes active on latent_dim=768 (0% idle lanes!), 32 rows/CTA
 *   - Grid-stride over num_tiles (0 empty CTAs), unrolled cnt==1 & cnt==2 fast paths (>95% of tiles!)
 *   - Bank-conflict-free LDS.128, non-overfetching m5_ld_evict_first_128b, 0-ULP bit-exact to T=1 sub8! */
__global__ void __launch_bounds__(128, 8) k_m5_expert_up_mxfp4_dedup_t4(
    const __nv_bfloat16* __restrict__ x_latent,
    const uint8_t* __restrict__ up_data,
    const uint8_t* __restrict__ up_scale,
    __nv_bfloat16* __restrict__ mid_out,
    uint32_t latent_dim, uint32_t inter_dim,
    float clamp_val)
{
    const uint32_t tile_id = blockIdx.y;

    const uint32_t n_blk32    = latent_dim >> 5;
    const uint32_t blk_stride = m5_moe_blk_stride(n_blk32);
    const uint32_t tok_stride = 4u * blk_stride;
    const uint32_t stride_u4  = latent_dim >> 3;
    const uint32_t half_k     = latent_dim >> 1;

    const uint32_t warp_id  = threadIdx.x >> 5;
    const uint32_t lane     = threadIdx.x & 31u;
    const uint32_t sub_grp  = lane >> 3;
    const uint32_t sub_lane = lane & 7u;
    const uint32_t row_a    = blockIdx.x * 32u + warp_id * 8u + sub_grp * 2u;
    const uint32_t row_b    = row_a + 1u;
    const bool     va       = (row_a < inter_dim);
    const bool     vb       = (row_b < inter_dim);

    m5_pdl_wait();

    if (tile_id >= m5_pdl_ld_u32(&g_m5_dedup_num[0])) return;

    extern __shared__ uint4 s_x_u4[];

    {
        const uint32_t e_pack  = m5_pdl_ld_u32(&g_m5_dedup_tile_e[tile_id]);
        const uint32_t e       = e_pack & 0x7FFFu;
        const bool     evict_w = ((e_pack & 0x8000u) != 0u);
        const uint32_t cnt     = m5_pdl_ld_u32(&g_m5_dedup_tile_cnt[tile_id]);
        const uint32_t off     = m5_pdl_ld_u32(&g_m5_dedup_tile_off[tile_id]);
        if (cnt == 0u) return;

        for (uint32_t i = 0u; i < cnt; ++i) {
            const uint32_t tok = m5_pdl_ld_u32(&g_m5_dedup_sorted_tok[off + i]);
            const uint4* src_u4 = reinterpret_cast<const uint4*>(x_latent + (uint64_t)tok * latent_dim);
            uint4* dst_i = s_x_u4 + (size_t)i * tok_stride;
            for (uint32_t vi = threadIdx.x; vi < stride_u4; vi += blockDim.x) {
                const uint32_t blk = vi >> 2;
                const uint32_t sub = vi & 3u;
                dst_i[(size_t)sub * blk_stride + blk] = m5_pdl_ld_u4(src_u4 + vi);
            }
        }
        __syncthreads();

        if (va || vb) {
            const uint64_t l2_pol = m5_moe_l2_policy(evict_w);
            const uint64_t rg_a   = (uint64_t)e * inter_dim + row_a;
            const uint8_t* wpa    = up_data  + rg_a * half_k;
            const uint8_t* wpb    = wpa + half_k;
            const uint8_t* spa    = up_scale + rg_a * n_blk32;
            const uint8_t* spb    = spa + n_blk32;

            if (cnt == 1u) {
                float acc_a = 0.0f;
                float acc_b = 0.0f;
                if (va && vb && n_blk32 == 24u) {
                    #pragma unroll
                    for (uint32_t it = 0u; it < 3u; ++it) {
                        const uint32_t blk = sub_lane + (it << 3);
                        const uint4 wa  = m5_ld_evict_first_128b(wpa + (blk << 4), l2_pol);
                        const uint4 wb  = m5_ld_evict_first_128b(wpb + (blk << 4), l2_pol);
                        const float sca = ue8m0_to_f32(spa[blk]);
                        const float scb = ue8m0_to_f32(spb[blk]);
                        float da, db;
                        {
                            const uint4 x0 = s_x_u4[0u * blk_stride + blk];
                            da = m5_e2m1x8_bf16x8_fma(0.0f, wa.x, x0);
                            db = m5_e2m1x8_bf16x8_fma(0.0f, wb.x, x0);
                        }
                        {
                            const uint4 x1 = s_x_u4[1u * blk_stride + blk];
                            da = m5_e2m1x8_bf16x8_fma(da, wa.y, x1);
                            db = m5_e2m1x8_bf16x8_fma(db, wb.y, x1);
                        }
                        {
                            const uint4 x2 = s_x_u4[2u * blk_stride + blk];
                            da = m5_e2m1x8_bf16x8_fma(da, wa.z, x2);
                            db = m5_e2m1x8_bf16x8_fma(db, wb.z, x2);
                        }
                        {
                            const uint4 x3 = s_x_u4[3u * blk_stride + blk];
                            da = m5_e2m1x8_bf16x8_fma(da, wa.w, x3);
                            db = m5_e2m1x8_bf16x8_fma(db, wb.w, x3);
                        }
                        acc_a = fmaf(da, sca, acc_a);
                        acc_b = fmaf(db, scb, acc_b);
                    }
                } else {
                    for (uint32_t blk = sub_lane; blk < n_blk32; blk += 8u) {
                        uint4 wa{}, wb{};
                        float sca = 0.0f, scb = 0.0f;
                        if (va) {
                            wa  = m5_ld_evict_first_128b(wpa + (blk << 4), l2_pol);
                            sca = ue8m0_to_f32(spa[blk]);
                        }
                        if (vb) {
                            wb  = m5_ld_evict_first_128b(wpb + (blk << 4), l2_pol);
                            scb = ue8m0_to_f32(spb[blk]);
                        }
                        float da = 0.0f, db = 0.0f;
                        {
                            const uint4 x0 = s_x_u4[0u * blk_stride + blk];
                            if (va) da = m5_e2m1x8_bf16x8_fma(0.0f, wa.x, x0);
                            if (vb) db = m5_e2m1x8_bf16x8_fma(0.0f, wb.x, x0);
                        }
                        {
                            const uint4 x1 = s_x_u4[1u * blk_stride + blk];
                            if (va) da = m5_e2m1x8_bf16x8_fma(da, wa.y, x1);
                            if (vb) db = m5_e2m1x8_bf16x8_fma(db, wb.y, x1);
                        }
                        {
                            const uint4 x2 = s_x_u4[2u * blk_stride + blk];
                            if (va) da = m5_e2m1x8_bf16x8_fma(da, wa.z, x2);
                            if (vb) db = m5_e2m1x8_bf16x8_fma(db, wb.z, x2);
                        }
                        {
                            const uint4 x3 = s_x_u4[3u * blk_stride + blk];
                            if (va) da = m5_e2m1x8_bf16x8_fma(da, wa.w, x3);
                            if (vb) db = m5_e2m1x8_bf16x8_fma(db, wb.w, x3);
                        }
                        if (va) acc_a = fmaf(da, sca, acc_a);
                        if (vb) acc_b = fmaf(db, scb, acc_b);
                    }
                }
                m5_pdl_launch_dependents();
                #pragma unroll
                for (int s = 4; s > 0; s >>= 1) {
                    acc_a += __shfl_xor_sync(0xffffffffu, acc_a, s, 8);
                    acc_b += __shfl_xor_sync(0xffffffffu, acc_b, s, 8);
                }
                if (sub_lane == 0u) {
                    const float    rw      = g_m5_dedup_sorted_w[off];
                    const uint64_t row_off = (uint64_t)off * inter_dim;
                    if (va) {
                        const float v_bf = __bfloat162float(__float2bfloat16_rn(acc_a));
                        const float a_bf = __bfloat162float(__float2bfloat16_rn(dev_clamped_relu2(v_bf, clamp_val)));
                        mid_out[row_off + row_a] = __float2bfloat16_rn(a_bf * rw);
                    }
                    if (vb) {
                        const float v_bf = __bfloat162float(__float2bfloat16_rn(acc_b));
                        const float a_bf = __bfloat162float(__float2bfloat16_rn(dev_clamped_relu2(v_bf, clamp_val)));
                        mid_out[row_off + row_b] = __float2bfloat16_rn(a_bf * rw);
                    }
                }
            } else if (cnt == 2u && va && vb && n_blk32 == 24u) {
                float aa0 = 0.0f, aa1 = 0.0f, ab0 = 0.0f, ab1 = 0.0f;
                #pragma unroll 1
                for (uint32_t it = 0u; it < 3u; ++it) {
                    const uint32_t blk = sub_lane + (it << 3);
                    const uint4 wa  = m5_ld_evict_first_128b(wpa + (blk << 4), l2_pol);
                    const uint4 wb  = m5_ld_evict_first_128b(wpb + (blk << 4), l2_pol);
                    const float sca = ue8m0_to_f32(spa[blk]);
                    const float scb = ue8m0_to_f32(spb[blk]);
                    float da0 = 0.0f, da1 = 0.0f, db0 = 0.0f, db1 = 0.0f;
                    auto step2 = [&](uint32_t qa, uint32_t qb, uint32_t q) {
                        const uint4 x0 = s_x_u4[(size_t)q * blk_stride + blk];
                        const uint4 x1 = s_x_u4[tok_stride + (size_t)q * blk_stride + blk];
                        uint32_t w0, w1, w2, w3;
                        e2m1x8_to_bf16x2x4_sm121(qa, w0, w1, w2, w3);
                        da0 = m5_bf16x8_unpacked_fma(da0, w0, w1, w2, w3, x0);
                        da1 = m5_bf16x8_unpacked_fma(da1, w0, w1, w2, w3, x1);
                        e2m1x8_to_bf16x2x4_sm121(qb, w0, w1, w2, w3);
                        db0 = m5_bf16x8_unpacked_fma(db0, w0, w1, w2, w3, x0);
                        db1 = m5_bf16x8_unpacked_fma(db1, w0, w1, w2, w3, x1);
                    };
                    step2(wa.x, wb.x, 0u);
                    step2(wa.y, wb.y, 1u);
                    step2(wa.z, wb.z, 2u);
                    step2(wa.w, wb.w, 3u);
                    aa0 = fmaf(da0, sca, aa0);
                    aa1 = fmaf(da1, sca, aa1);
                    ab0 = fmaf(db0, scb, ab0);
                    ab1 = fmaf(db1, scb, ab1);
                }
                m5_pdl_launch_dependents();
                #pragma unroll
                for (int s = 4; s > 0; s >>= 1) {
                    aa0 += __shfl_xor_sync(0xffffffffu, aa0, s, 8);
                    aa1 += __shfl_xor_sync(0xffffffffu, aa1, s, 8);
                    ab0 += __shfl_xor_sync(0xffffffffu, ab0, s, 8);
                    ab1 += __shfl_xor_sync(0xffffffffu, ab1, s, 8);
                }
                if (sub_lane == 0u) {
                    const float rw0 = g_m5_dedup_sorted_w[off + 0u];
                    const float rw1 = g_m5_dedup_sorted_w[off + 1u];
                    const uint64_t ro0 = (uint64_t)(off + 0u) * inter_dim;
                    const uint64_t ro1 = (uint64_t)(off + 1u) * inter_dim;
                    auto st_out = [&](uint64_t ro, uint32_t r, float v, float rw) {
                        const float v_bf = __bfloat162float(__float2bfloat16_rn(v));
                        const float a_bf = __bfloat162float(__float2bfloat16_rn(dev_clamped_relu2(v_bf, clamp_val)));
                        mid_out[ro + r] = __float2bfloat16_rn(a_bf * rw);
                    };
                    st_out(ro0, row_a, aa0, rw0);
                    st_out(ro0, row_b, ab0, rw0);
                    st_out(ro1, row_a, aa1, rw1);
                    st_out(ro1, row_b, ab1, rw1);
                }
            } else {
                float acc_a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float acc_b[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                for (uint32_t blk = sub_lane; blk < n_blk32; blk += 8u) {
                    if (va) {
                        const uint4 wa  = m5_ld_evict_first_128b(wpa + (blk << 4), l2_pol);
                        const float sca = ue8m0_to_f32(spa[blk]);
                        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        const uint32_t qa[4] = {wa.x, wa.y, wa.z, wa.w};
                        #pragma unroll
                        for (uint32_t q = 0u; q < 4u; ++q) {
                            uint32_t w0, w1, w2, w3;
                            e2m1x8_to_bf16x2x4_sm121(qa[q], w0, w1, w2, w3);
                            #pragma unroll
                            for (uint32_t i = 0u; i < 4u; ++i) {
                                if (i < cnt) {
                                    const uint4 x8 = s_x_u4[(size_t)i * tok_stride + (size_t)q * blk_stride + blk];
                                    d[i] = m5_bf16x8_unpacked_fma(d[i], w0, w1, w2, w3, x8);
                                }
                            }
                        }
                        #pragma unroll
                        for (uint32_t i = 0u; i < 4u; ++i) {
                            if (i < cnt) acc_a[i] = fmaf(d[i], sca, acc_a[i]);
                        }
                    }
                    if (vb) {
                        const uint4 wb  = m5_ld_evict_first_128b(wpb + (blk << 4), l2_pol);
                        const float scb = ue8m0_to_f32(spb[blk]);
                        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        const uint32_t qb[4] = {wb.x, wb.y, wb.z, wb.w};
                        #pragma unroll
                        for (uint32_t q = 0u; q < 4u; ++q) {
                            uint32_t w0, w1, w2, w3;
                            e2m1x8_to_bf16x2x4_sm121(qb[q], w0, w1, w2, w3);
                            #pragma unroll
                            for (uint32_t i = 0u; i < 4u; ++i) {
                                if (i < cnt) {
                                    const uint4 x8 = s_x_u4[(size_t)i * tok_stride + (size_t)q * blk_stride + blk];
                                    d[i] = m5_bf16x8_unpacked_fma(d[i], w0, w1, w2, w3, x8);
                                }
                            }
                        }
                        #pragma unroll
                        for (uint32_t i = 0u; i < 4u; ++i) {
                            if (i < cnt) acc_b[i] = fmaf(d[i], scb, acc_b[i]);
                        }
                    }
                }
                m5_pdl_launch_dependents();
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    if (i < cnt) {
                        float sa = acc_a[i], sb = acc_b[i];
                        #pragma unroll
                        for (int s = 4; s > 0; s >>= 1) {
                            sa += __shfl_xor_sync(0xffffffffu, sa, s, 8);
                            sb += __shfl_xor_sync(0xffffffffu, sb, s, 8);
                        }
                        if (sub_lane == 0u) {
                            const float    rw      = g_m5_dedup_sorted_w[off + i];
                            const uint64_t row_off = (uint64_t)(off + i) * inter_dim;
                            if (va) {
                                const float v_bf = __bfloat162float(__float2bfloat16_rn(sa));
                                const float a_bf = __bfloat162float(__float2bfloat16_rn(dev_clamped_relu2(v_bf, clamp_val)));
                                mid_out[row_off + row_a] = __float2bfloat16_rn(a_bf * rw);
                            }
                            if (vb) {
                                const float v_bf = __bfloat162float(__float2bfloat16_rn(sb));
                                const float a_bf = __bfloat162float(__float2bfloat16_rn(dev_clamped_relu2(v_bf, clamp_val)));
                                mid_out[row_off + row_b] = __float2bfloat16_rn(a_bf * rw);
                            }
                        }
                    }
                }
            }
        }
    }
}

/* Exact IEEE-754 FMA K-Tiled T=2..4 Deduplicated MXFP4 Down-Proj (MTP-3 verify):
 *   - 4 warps x 2 rows/warp = 8 rows/CTA (grid.x=96), grid-stride over num_tiles (0 empty CTAs!)
 *   - Full 256-bit L2::evict_first streaming loads (LDG.E.NA.ENL2.256) matching T=1 down_t1_stage1!
 *   - Zero-padding XOR-swizzled 16.0 KiB SMEM (K_TILE=2048 -> 2 barriers, 0 bank conflicts, 6 CTAs/SM!)
 *   - Dedicated cnt==1 & cnt==2 fast paths (>95% of tiles at T=4), REG<=62, STACK:0, 0-ULP to T=1! */
__global__ void __launch_bounds__(128, 6) k_m5_expert_down_mxfp4_dedup_t4(
    const __nv_bfloat16* __restrict__ mid_in,
    const uint8_t* __restrict__ down_data,
    const uint8_t* __restrict__ down_scale,
    float* __restrict__ acc_scratch,
    uint32_t latent_dim, uint32_t inter_dim)
{
    const uint32_t tile_id = blockIdx.y;
    if (tile_id >= g_m5_dedup_num[0]) return;

    /* 4 tokens x 8 sub-quads x 32 blk64s x 16B = 16,384 B exact (XOR-swizzled: 0 bank conflicts!). */
    __shared__ alignas(16) uint4 s_mid[4u][8u][32u];

    const uint32_t tid     = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane    = tid & 31u;
    const uint32_t row0    = (blockIdx.x * 4u + warp_id) * 2u;
    const bool     v0      = (row0 + 0u < latent_dim);
    const bool     v1      = (row0 + 1u < latent_dim);

    const uint32_t half_k  = inter_dim >> 1;
    const uint32_t n_blk32 = inter_dim >> 5;
    const bool     use_256 = ((inter_dim & 63u) == 0u) && (((uintptr_t)down_data & 31u) == 0u);

    {
        const uint32_t e_pack  = g_m5_dedup_tile_e[tile_id];
        const uint32_t e       = e_pack & 0x7FFFu;
        const bool     evict_w = ((e_pack & 0x8000u) != 0u);
        const uint32_t cnt     = g_m5_dedup_tile_cnt[tile_id];
        const uint32_t off     = g_m5_dedup_tile_off[tile_id];
        if (cnt == 0u) return;

        const uint64_t l2_pol  = m5_moe_l2_policy(evict_w);
        const uint64_t rg0     = (uint64_t)e * latent_dim + row0;
        const uint8_t* wp0     = down_data  + rg0 * half_k;
        const uint8_t* sp0     = down_scale + rg0 * n_blk32;

        m5_pdl_wait();

        if (use_256) {
            const uint32_t n_blk64 = inter_dim >> 6;
            const bool     s_al2   = (((uintptr_t)sp0 & 1u) == 0u);
            auto ld_s2 = [&](const uint8_t* sp, uint32_t soff, float& s_lo, float& s_hi) {
                if (s_al2) {
                    const uint16_t u = *reinterpret_cast<const uint16_t*>(sp + soff);
                    s_lo = ue8m0_to_f32((uint8_t)(u & 0xFFu));
                    s_hi = ue8m0_to_f32((uint8_t)(u >> 8));
                } else {
                    s_lo = ue8m0_to_f32(sp[soff]);
                    s_hi = ue8m0_to_f32(sp[soff + 1u]);
                }
            };

            if (cnt == 1u) {
                float acc0 = 0.0f, acc1 = 0.0f;
                const uint4* src_base = reinterpret_cast<const uint4*>(mid_in + (uint64_t)off * inter_dim);

                for (uint32_t b2_0 = 0u; b2_0 < n_blk64; b2_0 += 32u) {
                    const uint32_t rem   = n_blk64 - b2_0;
                    const uint32_t n_cur = (rem < 32u) ? rem : 32u;
                    const uint32_t cur_u4 = n_cur << 3;
                    for (uint32_t vi = tid; vi < cur_u4; vi += 128u) {
                        const uint32_t lb2  = vi >> 3;
                        const uint32_t sub8 = vi & 7u;
                        s_mid[0u][sub8][lb2 ^ sub8] = m5_pdl_ld_u4(src_base + (b2_0 << 3) + vi);
                    }
                    __syncthreads();

                    if (row0 < latent_dim && lane < n_cur) {
                        const uint32_t blk2  = b2_0 + lane;
                        const uint32_t b_off = blk2 << 5;
                        const uint32_t s_off = blk2 << 1;
                        uint4 wa_lo{}, wa_hi{}, wb_lo{}, wb_hi{};
                        float sca0 = 0.0f, sca1 = 0.0f, scb0 = 0.0f, scb1 = 0.0f;
                        if (v0) {
                            m5_ld_evict_first_256b(wp0 + b_off, l2_pol, wa_lo, wa_hi);
                            ld_s2(sp0, s_off, sca0, sca1);
                        }
                        if (v1) {
                            m5_ld_evict_first_256b(wp0 + half_k + b_off, l2_pol, wb_lo, wb_hi);
                            ld_s2(sp0 + n_blk32, s_off, scb0, scb1);
                        }
                        float da0 = 0.0f, db0 = 0.0f;
                        {
                            const uint4 x0 = s_mid[0u][0u][lane ^ 0u];
                            if (v0) da0 = m5_e2m1x8_bf16x8_fma(0.0f, wa_lo.x, x0);
                            if (v1) db0 = m5_e2m1x8_bf16x8_fma(0.0f, wb_lo.x, x0);
                        }
                        {
                            const uint4 x1 = s_mid[0u][1u][lane ^ 1u];
                            if (v0) da0 = m5_e2m1x8_bf16x8_fma(da0, wa_lo.y, x1);
                            if (v1) db0 = m5_e2m1x8_bf16x8_fma(db0, wb_lo.y, x1);
                        }
                        {
                            const uint4 x2 = s_mid[0u][2u][lane ^ 2u];
                            if (v0) da0 = m5_e2m1x8_bf16x8_fma(da0, wa_lo.z, x2);
                            if (v1) db0 = m5_e2m1x8_bf16x8_fma(db0, wb_lo.z, x2);
                        }
                        {
                            const uint4 x3 = s_mid[0u][3u][lane ^ 3u];
                            if (v0) da0 = m5_e2m1x8_bf16x8_fma(da0, wa_lo.w, x3);
                            if (v1) db0 = m5_e2m1x8_bf16x8_fma(db0, wb_lo.w, x3);
                        }
                        if (v0) acc0 = fmaf(da0, sca0, acc0);
                        if (v1) acc1 = fmaf(db0, scb0, acc1);

                        float da1 = 0.0f, db1 = 0.0f;
                        {
                            const uint4 x4 = s_mid[0u][4u][lane ^ 4u];
                            if (v0) da1 = m5_e2m1x8_bf16x8_fma(0.0f, wa_hi.x, x4);
                            if (v1) db1 = m5_e2m1x8_bf16x8_fma(0.0f, wb_hi.x, x4);
                        }
                        {
                            const uint4 x5 = s_mid[0u][5u][lane ^ 5u];
                            if (v0) da1 = m5_e2m1x8_bf16x8_fma(da1, wa_hi.y, x5);
                            if (v1) db1 = m5_e2m1x8_bf16x8_fma(db1, wb_hi.y, x5);
                        }
                        {
                            const uint4 x6 = s_mid[0u][6u][lane ^ 6u];
                            if (v0) da1 = m5_e2m1x8_bf16x8_fma(da1, wa_hi.z, x6);
                            if (v1) db1 = m5_e2m1x8_bf16x8_fma(db1, wb_hi.z, x6);
                        }
                        {
                            const uint4 x7 = s_mid[0u][7u][lane ^ 7u];
                            if (v0) da1 = m5_e2m1x8_bf16x8_fma(da1, wa_hi.w, x7);
                            if (v1) db1 = m5_e2m1x8_bf16x8_fma(db1, wb_hi.w, x7);
                        }
                        if (v0) acc0 = fmaf(da1, sca1, acc0);
                        if (v1) acc1 = fmaf(db1, scb1, acc1);
                    }
                    if (b2_0 + 32u < n_blk64) __syncthreads();
                }

                m5_pdl_launch_dependents();
                if (row0 < latent_dim) {
                    const float s0 = v0 ? warp_sum(acc0) : 0.0f;
                    const float s1 = v1 ? warp_sum(acc1) : 0.0f;
                    if (lane == 0u) {
                        const uint32_t tok = g_m5_dedup_sorted_tok[off];
                        const uint64_t out_off = (uint64_t)tok * latent_dim + row0;
                        if (v0) atomicAdd(&acc_scratch[out_off + 0u], __bfloat162float(__float2bfloat16_rn(s0)));
                        if (v1) atomicAdd(&acc_scratch[out_off + 1u], __bfloat162float(__float2bfloat16_rn(s1)));
                    }
                }
            } else if (cnt == 2u) {
                float a0_0 = 0.0f, a0_1 = 0.0f, a1_0 = 0.0f, a1_1 = 0.0f;
                const uint4* src0 = reinterpret_cast<const uint4*>(mid_in + (uint64_t)(off + 0u) * inter_dim);
                const uint4* src1 = reinterpret_cast<const uint4*>(mid_in + (uint64_t)(off + 1u) * inter_dim);

                for (uint32_t b2_0 = 0u; b2_0 < n_blk64; b2_0 += 32u) {
                    const uint32_t rem    = n_blk64 - b2_0;
                    const uint32_t n_cur  = (rem < 32u) ? rem : 32u;
                    const uint32_t cur_u4 = n_cur << 3;
                    for (uint32_t vi = tid; vi < cur_u4; vi += 128u) {
                        const uint32_t lb2  = vi >> 3;
                        const uint32_t sub8 = vi & 7u;
                        const uint32_t slot = lb2 ^ sub8;
                        s_mid[0u][sub8][slot] = m5_pdl_ld_u4(src0 + (b2_0 << 3) + vi);
                        s_mid[1u][sub8][slot] = m5_pdl_ld_u4(src1 + (b2_0 << 3) + vi);
                    }
                    __syncthreads();

                    if (row0 < latent_dim && lane < n_cur) {
                        const uint32_t blk2  = b2_0 + lane;
                        const uint32_t b_off = blk2 << 5;
                        const uint32_t s_off = blk2 << 1;
                        uint4 wa_lo{}, wa_hi{}, wb_lo{}, wb_hi{};
                        float sca0 = 0.0f, sca1 = 0.0f, scb0 = 0.0f, scb1 = 0.0f;
                        if (v0) {
                            m5_ld_evict_first_256b(wp0 + b_off, l2_pol, wa_lo, wa_hi);
                            ld_s2(sp0, s_off, sca0, sca1);
                        }
                        if (v1) {
                            m5_ld_evict_first_256b(wp0 + half_k + b_off, l2_pol, wb_lo, wb_hi);
                            ld_s2(sp0 + n_blk32, s_off, scb0, scb1);
                        }

                        auto run_half2 = [&](const uint4& wa, const uint4& wb, uint32_t base_s,
                                             float sc0, float sc1) {
                            float da0 = 0.0f, da1 = 0.0f, db0 = 0.0f, db1 = 0.0f;
                            const uint32_t qa[4] = {wa.x, wa.y, wa.z, wa.w};
                            const uint32_t qb[4] = {wb.x, wb.y, wb.z, wb.w};
                            #pragma unroll
                            for (uint32_t q = 0u; q < 4u; ++q) {
                                const uint32_t sub8 = base_s + q;
                                const uint32_t slot = lane ^ sub8;
                                const uint4 x0 = s_mid[0u][sub8][slot];
                                const uint4 x1 = s_mid[1u][sub8][slot];
                                if (v0) {
                                    uint32_t w0, w1, w2, w3;
                                    e2m1x8_to_bf16x2x4_sm121(qa[q], w0, w1, w2, w3);
                                    da0 = m5_bf16x8_unpacked_fma(da0, w0, w1, w2, w3, x0);
                                    da1 = m5_bf16x8_unpacked_fma(da1, w0, w1, w2, w3, x1);
                                }
                                if (v1) {
                                    uint32_t w0, w1, w2, w3;
                                    e2m1x8_to_bf16x2x4_sm121(qb[q], w0, w1, w2, w3);
                                    db0 = m5_bf16x8_unpacked_fma(db0, w0, w1, w2, w3, x0);
                                    db1 = m5_bf16x8_unpacked_fma(db1, w0, w1, w2, w3, x1);
                                }
                            }
                            if (v0) { a0_0 = fmaf(da0, sc0, a0_0); a0_1 = fmaf(da1, sc0, a0_1); }
                            if (v1) { a1_0 = fmaf(db0, sc1, a1_0); a1_1 = fmaf(db1, sc1, a1_1); }
                        };
                        run_half2(wa_lo, wb_lo, 0u, sca0, scb0);
                        run_half2(wa_hi, wb_hi, 4u, sca1, scb1);
                    }
                    if (b2_0 + 32u < n_blk64) __syncthreads();
                }

                m5_pdl_launch_dependents();
                if (row0 < latent_dim) {
                    const float s0_0 = v0 ? warp_sum(a0_0) : 0.0f;
                    const float s1_0 = v1 ? warp_sum(a1_0) : 0.0f;
                    const float s0_1 = v0 ? warp_sum(a0_1) : 0.0f;
                    const float s1_1 = v1 ? warp_sum(a1_1) : 0.0f;
                    if (lane == 0u) {
                        const uint32_t t0 = g_m5_dedup_sorted_tok[off + 0u];
                        const uint32_t t1 = g_m5_dedup_sorted_tok[off + 1u];
                        const uint64_t o0 = (uint64_t)t0 * latent_dim + row0;
                        const uint64_t o1 = (uint64_t)t1 * latent_dim + row0;
                        if (v0) atomicAdd(&acc_scratch[o0 + 0u], __bfloat162float(__float2bfloat16_rn(s0_0)));
                        if (v1) atomicAdd(&acc_scratch[o0 + 1u], __bfloat162float(__float2bfloat16_rn(s1_0)));
                        if (v0) atomicAdd(&acc_scratch[o1 + 0u], __bfloat162float(__float2bfloat16_rn(s0_1)));
                        if (v1) atomicAdd(&acc_scratch[o1 + 1u], __bfloat162float(__float2bfloat16_rn(s1_1)));
                    }
                }
            } else {
                float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

                for (uint32_t b2_0 = 0u; b2_0 < n_blk64; b2_0 += 32u) {
                    const uint32_t rem    = n_blk64 - b2_0;
                    const uint32_t n_cur  = (rem < 32u) ? rem : 32u;
                    const uint32_t cur_u4 = n_cur << 3;
                    for (uint32_t i = 0u; i < cnt; ++i) {
                        const uint4* src_i = reinterpret_cast<const uint4*>(mid_in + (uint64_t)(off + i) * inter_dim);
                        for (uint32_t vi = tid; vi < cur_u4; vi += 128u) {
                            const uint32_t lb2  = vi >> 3;
                            const uint32_t sub8 = vi & 7u;
                            s_mid[i][sub8][lb2 ^ sub8] = m5_pdl_ld_u4(src_i + (b2_0 << 3) + vi);
                        }
                    }
                    __syncthreads();

                    if (row0 < latent_dim && lane < n_cur) {
                        const uint32_t blk2  = b2_0 + lane;
                        const uint32_t b_off = blk2 << 5;
                        const uint32_t s_off = blk2 << 1;
                        #pragma unroll 1
                        for (uint32_t r = 0u; r < 2u; ++r) {
                            const bool vr = (r == 0u) ? v0 : v1;
                            if (!vr) continue;
                            uint4 w_lo{}, w_hi{};
                            float sc0 = 0.0f, sc1 = 0.0f;
                            m5_ld_evict_first_256b(wp0 + (uint64_t)r * half_k + b_off, l2_pol, w_lo, w_hi);
                            ld_s2(sp0 + (uint64_t)r * n_blk32, s_off, sc0, sc1);

                            auto run_half_n = [&](const uint4& wv, uint32_t base_s, float sc) {
                                float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                                const uint32_t qv[4] = {wv.x, wv.y, wv.z, wv.w};
                                #pragma unroll
                                for (uint32_t q = 0u; q < 4u; ++q) {
                                    uint32_t w0, w1, w2, w3;
                                    e2m1x8_to_bf16x2x4_sm121(qv[q], w0, w1, w2, w3);
                                    const uint32_t sub8 = base_s + q;
                                    const uint32_t slot = lane ^ sub8;
                                    #pragma unroll
                                    for (uint32_t i = 0u; i < 4u; ++i) {
                                        if (i < cnt) {
                                            const uint4 x8 = s_mid[i][sub8][slot];
                                            d[i] = m5_bf16x8_unpacked_fma(d[i], w0, w1, w2, w3, x8);
                                        }
                                    }
                                }
                                #pragma unroll
                                for (uint32_t i = 0u; i < 4u; ++i) {
                                    if (i < cnt) {
                                        if (r == 0u) acc0[i] = fmaf(d[i], sc, acc0[i]);
                                        else         acc1[i] = fmaf(d[i], sc, acc1[i]);
                                    }
                                }
                            };
                            run_half_n(w_lo, 0u, sc0);
                            run_half_n(w_hi, 4u, sc1);
                        }
                    }
                    if (b2_0 + 32u < n_blk64) __syncthreads();
                }

                m5_pdl_launch_dependents();
                if (row0 < latent_dim) {
                    #pragma unroll
                    for (uint32_t i = 0u; i < 4u; ++i) {
                        if (i < cnt) {
                            const float s0 = v0 ? warp_sum(acc0[i]) : 0.0f;
                            const float s1 = v1 ? warp_sum(acc1[i]) : 0.0f;
                            if (lane == 0u) {
                                const uint32_t tok = g_m5_dedup_sorted_tok[off + i];
                                const uint64_t out_off = (uint64_t)tok * latent_dim + row0;
                                if (v0) atomicAdd(&acc_scratch[out_off + 0u], __bfloat162float(__float2bfloat16_rn(s0)));
                                if (v1) atomicAdd(&acc_scratch[out_off + 1u], __bfloat162float(__float2bfloat16_rn(s1)));
                            }
                        }
                    }
                }
            }
        } else {
            /* 128-bit fallback when inter_dim is not a multiple of 64 or down_data is 16B-aligned only. */
            float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (uint32_t blk0 = 0u; blk0 < n_blk32; blk0 += 32u) {
                const uint32_t rem    = n_blk32 - blk0;
                const uint32_t n_cur  = (rem < 32u) ? rem : 32u;
                const uint32_t cur_u4 = n_cur << 2;
                for (uint32_t i = 0u; i < cnt; ++i) {
                    const uint4* src_i = reinterpret_cast<const uint4*>(mid_in + (uint64_t)(off + i) * inter_dim);
                    for (uint32_t vi = tid; vi < cur_u4; vi += 128u) {
                        const uint32_t lb  = vi >> 2;
                        const uint32_t sub = vi & 3u;
                        s_mid[i][sub][lb ^ sub] = m5_pdl_ld_u4(src_i + (blk0 << 2) + vi);
                    }
                }
                __syncthreads();

                if (row0 < latent_dim && lane < n_cur) {
                    const uint32_t blk = blk0 + lane;
                    #pragma unroll 1
                    for (uint32_t r = 0u; r < 2u; ++r) {
                        const bool vr = (r == 0u) ? v0 : v1;
                        if (!vr) continue;
                        const uint4 w  = m5_ld_evict_first_128b(wp0 + (uint64_t)r * half_k + (blk << 4), l2_pol);
                        const float sc = ue8m0_to_f32(sp0[(uint64_t)r * n_blk32 + blk]);
                        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        const uint32_t qv[4] = {w.x, w.y, w.z, w.w};
                        #pragma unroll
                        for (uint32_t q = 0u; q < 4u; ++q) {
                            uint32_t w0, w1, w2, w3;
                            e2m1x8_to_bf16x2x4_sm121(qv[q], w0, w1, w2, w3);
                            const uint32_t slot = lane ^ q;
                            #pragma unroll
                            for (uint32_t i = 0u; i < 4u; ++i) {
                                if (i < cnt) {
                                    const uint4 x8 = s_mid[i][q][slot];
                                    d[i] = m5_bf16x8_unpacked_fma(d[i], w0, w1, w2, w3, x8);
                                }
                            }
                        }
                        #pragma unroll
                        for (uint32_t i = 0u; i < 4u; ++i) {
                            if (i < cnt) {
                                if (r == 0u) acc0[i] = fmaf(d[i], sc, acc0[i]);
                                else         acc1[i] = fmaf(d[i], sc, acc1[i]);
                            }
                        }
                    }
                }
                if (blk0 + 32u < n_blk32) __syncthreads();
            }

            m5_pdl_launch_dependents();
            if (row0 < latent_dim) {
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    if (i < cnt) {
                        const float s0 = v0 ? warp_sum(acc0[i]) : 0.0f;
                        const float s1 = v1 ? warp_sum(acc1[i]) : 0.0f;
                        if (lane == 0u) {
                            const uint32_t tok = g_m5_dedup_sorted_tok[off + i];
                            const uint64_t out_off = (uint64_t)tok * latent_dim + row0;
                            if (v0) atomicAdd(&acc_scratch[out_off + 0u], __bfloat162float(__float2bfloat16_rn(s0)));
                            if (v1) atomicAdd(&acc_scratch[out_off + 1u], __bfloat162float(__float2bfloat16_rn(s1)));
                        }
                    }
                }
            }
        }
    }
}

__global__ void __launch_bounds__(128) k_m5_expert_up_mxfp4_dedup_simt(
    const __nv_bfloat16* __restrict__ x_latent,
    const uint8_t* __restrict__ up_data,
    const uint8_t* __restrict__ up_scale,
    __nv_bfloat16* __restrict__ mid_out,
    uint32_t latent_dim, uint32_t inter_dim,
    float clamp_val)
{
    const uint32_t tile_id = blockIdx.y;
    if (tile_id >= g_m5_dedup_num[0]) return;

    const uint32_t e_pack  = g_m5_dedup_tile_e[tile_id];
    const uint32_t e       = e_pack & 0x7FFFu;
    const bool     evict_w = ((e_pack & 0x8000u) != 0u);
    const uint32_t cnt     = g_m5_dedup_tile_cnt[tile_id];
    const uint32_t off     = g_m5_dedup_tile_off[tile_id];
    if (cnt == 0u) return;

    const uint32_t warp_id   = threadIdx.x >> 5;
    const uint32_t lane      = threadIdx.x & 31u;
    const uint32_t row0      = (blockIdx.x * 4u + warp_id) * 2u;
    const uint32_t half_k    = latent_dim >> 1;
    const uint32_t n_blk32   = latent_dim >> 5;
    const uint32_t stride_u4 = latent_dim >> 3;

    extern __shared__ uint4 s_x_u4[];
    for (uint32_t i = 0u; i < cnt; ++i) {
        const uint32_t tok = g_m5_dedup_sorted_tok[off + i];
        const uint4* src_u4 = reinterpret_cast<const uint4*>(x_latent + (uint64_t)tok * latent_dim);
        for (uint32_t vi = threadIdx.x; vi < stride_u4; vi += blockDim.x) {
            const uint32_t blk = vi >> 2;
            const uint32_t sub = vi & 3u;
            s_x_u4[(size_t)(i * 4u + sub) * n_blk32 + blk] = src_u4[vi];
        }
    }
    __syncthreads();

    if (row0 >= inter_dim) return;
    const bool va = true;
    const bool vb = (row0 + 1u < inter_dim);
    const uint64_t l2_pol = m5_moe_l2_policy(evict_w);
    const uint64_t rg0    = (uint64_t)e * inter_dim + row0;
    const uint8_t* wp0    = up_data  + rg0 * half_k;
    const uint8_t* sp0    = up_scale + rg0 * n_blk32;

    float acc_a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc_b[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t blk = lane; blk < n_blk32; blk += 32u) {
        const uint4 wa = m5_ld_evict_first_128b(wp0 + (blk << 4), l2_pol);
        const float sca = ue8m0_to_f32(sp0[blk]);
        uint4 wb{};
        float scb = 0.0f;
        if (vb) {
            wb  = m5_ld_evict_first_128b(wp0 + half_k + (blk << 4), l2_pol);
            scb = ue8m0_to_f32(sp0[n_blk32 + blk]);
        }

        float da[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float db[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const uint32_t qa[4] = {wa.x, wa.y, wa.z, wa.w};
        const uint32_t qb[4] = {wb.x, wb.y, wb.z, wb.w};
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            uint32_t a0, a1, a2, a3;
            uint32_t b0 = 0u, b1 = 0u, b2 = 0u, b3 = 0u;
            e2m1x8_to_bf16x2x4_sm121(qa[q], a0, a1, a2, a3);
            if (vb) e2m1x8_to_bf16x2x4_sm121(qb[q], b0, b1, b2, b3);
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                if (i < cnt) {
                    const uint4 x8 = s_x_u4[(size_t)(i * 4u + (uint32_t)q) * n_blk32 + blk];
                    da[i] = m5_bf16x8_unpacked_fma(da[i], a0, a1, a2, a3, x8);
                    if (vb) db[i] = m5_bf16x8_unpacked_fma(db[i], b0, b1, b2, b3, x8);
                }
            }
        }
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            if (i < cnt) {
                if (va) acc_a[i] = fmaf(da[i], sca, acc_a[i]);
                if (vb) acc_b[i] = fmaf(db[i], scb, acc_b[i]);
            }
        }
    }

    #pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        if (i < cnt) {
            const float sum_a = warp_sum(acc_a[i]);
            const float sum_b = vb ? warp_sum(acc_b[i]) : 0.0f;
            if (lane == 0u) {
                const float rw = g_m5_dedup_sorted_w[off + i];
                const uint64_t row_off = (uint64_t)(off + i) * inter_dim;
                const float va_bf = __bfloat162float(__float2bfloat16_rn(sum_a));
                const float aa_bf = __bfloat162float(__float2bfloat16_rn(dev_clamped_relu2(va_bf, clamp_val)));
                mid_out[row_off + row0] = __float2bfloat16_rn(aa_bf * rw);
                if (vb) {
                    const float vb_bf = __bfloat162float(__float2bfloat16_rn(sum_b));
                    const float ab_bf = __bfloat162float(__float2bfloat16_rn(dev_clamped_relu2(vb_bf, clamp_val)));
                    mid_out[row_off + row0 + 1u] = __float2bfloat16_rn(ab_bf * rw);
                }
            }
        }
    }
}

__global__ void __launch_bounds__(128) k_m5_expert_down_mxfp4_dedup_simt(
    const __nv_bfloat16* __restrict__ mid_in,
    const uint8_t* __restrict__ down_data,
    const uint8_t* __restrict__ down_scale,
    float* __restrict__ acc_scratch,
    uint32_t latent_dim, uint32_t inter_dim)
{
    const uint32_t tile_id = blockIdx.y;
    if (tile_id >= g_m5_dedup_num[0]) return;

    const uint32_t e_pack  = g_m5_dedup_tile_e[tile_id];
    const uint32_t e       = e_pack & 0x7FFFu;
    const bool     evict_w = ((e_pack & 0x8000u) != 0u);
    const uint32_t cnt     = g_m5_dedup_tile_cnt[tile_id];
    const uint32_t off     = g_m5_dedup_tile_off[tile_id];
    if (cnt == 0u) return;

    const uint32_t warp_id   = threadIdx.x >> 5;
    const uint32_t lane      = threadIdx.x & 31u;
    const uint32_t row0      = (blockIdx.x * 4u + warp_id) * 2u;
    const uint32_t half_k    = inter_dim >> 1;
    const uint32_t n_blk32   = inter_dim >> 5;
    const uint32_t stride_u4 = inter_dim >> 3;

    extern __shared__ uint4 s_mid_u4[];
    for (uint32_t i = 0u; i < cnt; ++i) {
        const uint4* src_u4 = reinterpret_cast<const uint4*>(
            mid_in + (uint64_t)(off + i) * inter_dim);
        for (uint32_t vi = threadIdx.x; vi < stride_u4; vi += blockDim.x) {
            const uint32_t blk = vi >> 2;
            const uint32_t sub = vi & 3u;
            s_mid_u4[(size_t)(i * 4u + sub) * n_blk32 + blk] = src_u4[vi];
        }
    }
    __syncthreads();

    if (row0 >= latent_dim) return;
    const bool vb = (row0 + 1u < latent_dim);
    const uint64_t l2_pol = m5_moe_l2_policy(evict_w);
    const uint64_t rg0    = (uint64_t)e * latent_dim + row0;
    const uint8_t* wp0    = down_data  + rg0 * half_k;
    const uint8_t* sp0    = down_scale + rg0 * n_blk32;

    float acc_a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float acc_b[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (uint32_t blk = lane; blk < n_blk32; blk += 32u) {
        const uint4 wa = m5_ld_evict_first_128b(wp0 + (blk << 4), l2_pol);
        const float sca = ue8m0_to_f32(sp0[blk]);
        uint4 wb{};
        float scb = 0.0f;
        if (vb) {
            wb  = m5_ld_evict_first_128b(wp0 + half_k + (blk << 4), l2_pol);
            scb = ue8m0_to_f32(sp0[n_blk32 + blk]);
        }

        float da[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float db[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const uint32_t qa[4] = {wa.x, wa.y, wa.z, wa.w};
        const uint32_t qb[4] = {wb.x, wb.y, wb.z, wb.w};
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            uint32_t a0, a1, a2, a3;
            uint32_t b0 = 0u, b1 = 0u, b2 = 0u, b3 = 0u;
            e2m1x8_to_bf16x2x4_sm121(qa[q], a0, a1, a2, a3);
            if (vb) e2m1x8_to_bf16x2x4_sm121(qb[q], b0, b1, b2, b3);
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                if (i < cnt) {
                    const uint4 x8 = s_mid_u4[(size_t)(i * 4u + (uint32_t)q) * n_blk32 + blk];
                    da[i] = m5_bf16x8_unpacked_fma(da[i], a0, a1, a2, a3, x8);
                    if (vb) db[i] = m5_bf16x8_unpacked_fma(db[i], b0, b1, b2, b3, x8);
                }
            }
        }
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            if (i < cnt) {
                acc_a[i] = fmaf(da[i], sca, acc_a[i]);
                if (vb) acc_b[i] = fmaf(db[i], scb, acc_b[i]);
            }
        }
    }

    #pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        if (i < cnt) {
            const float sum_a = warp_sum(acc_a[i]);
            const float sum_b = vb ? warp_sum(acc_b[i]) : 0.0f;
            if (lane == 0u) {
                const uint32_t tok = g_m5_dedup_sorted_tok[off + i];
                const uint64_t out_off = (uint64_t)tok * latent_dim;
                atomicAdd(&acc_scratch[out_off + row0], __bfloat162float(__float2bfloat16_rn(sum_a)));
                if (vb) {
                    atomicAdd(&acc_scratch[out_off + row0 + 1u], __bfloat162float(__float2bfloat16_rn(sum_b)));
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256) k_m5_moe_acc_f32_to_bf16(
    const float* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    uint32_t N)
{
    const uint32_t i4 = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t n4 = N >> 2;
    m5_pdl_wait();
    if (i4 < n4) {
        const float4 f = m5_pdl_ld_f4(reinterpret_cast<const float4*>(src) + i4);
        m5_pdl_launch_dependents();
        reinterpret_cast<uint2*>(dst)[i4] = pack_bf16x4(f);
    } else if (i4 == n4) {
        m5_pdl_launch_dependents();
        for (uint32_t j = n4 << 2; j < N; ++j) {
            dst[j] = __float2bfloat16_rn(m5_pdl_ld_f32(src + j));
        }
    }
}

/* ============================================================================
 * 6. Wave 18: Zero-VRAM Neuron-Major (w2_col / s2_col) MXFP4 FC2 Kernels
 *    - Exact byte-size-identical layout:
 *        w2_col [E, H_exp, D_lat/2] (byte b = low nibble d=2b, high nibble d=2b+1)
 *        s2_col [E, H_exp/32, D_lat] (UE8M0 scale for 32-neuron group kg = h >> 5)
 *    - Load-time GPU transpose kernels (64x64 weight tile, 32x32 scale tile)
 *    - ReLU^2 activation-sparse T=1, T=2..4, and Persistent T=5..32 (Sparse cnt=1..4
 *      + Zero-Regression Col-Major HMMA.16816 cnt>=5) + Generic Fallbacks
 * ============================================================================ */

__device__ __forceinline__ uint32_t m5_col_ld_evict_u8(const void* ptr, uint64_t l2_pol) {
    uint32_t v;
#if SPARKLES_HAS_L2_CACHE_HINT
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.u8 %0, [%1], %2;"
                 : "=r"(v) : "l"(ptr), "l"(l2_pol));
#else
    (void)l2_pol;
    asm volatile("ld.global.nc.L1::no_allocate.u8 %0, [%1];"
                 : "=r"(v) : "l"(ptr));
#endif
    return v;
}

__device__ __forceinline__ uint32_t m5_col_ld_evict_u16(const void* ptr, uint64_t l2_pol) {
    uint32_t v;
#if SPARKLES_HAS_L2_CACHE_HINT
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.u16 %0, [%1], %2;"
                 : "=r"(v) : "l"(ptr), "l"(l2_pol));
#else
    (void)l2_pol;
    asm volatile("ld.global.nc.L1::no_allocate.u16 %0, [%1];"
                 : "=r"(v) : "l"(ptr));
#endif
    return v;
}

__device__ __forceinline__ uint32_t m5_col_ld_evict_u32(const void* ptr, uint64_t l2_pol) {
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

__device__ __forceinline__ uint2 m5_col_ld_evict_u64(const void* ptr, uint64_t l2_pol) {
    uint2 v;
#if SPARKLES_HAS_L2_CACHE_HINT
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v2.u32 {%0, %1}, [%2], %3;"
                 : "=r"(v.x), "=r"(v.y) : "l"(ptr), "l"(l2_pol));
#else
    (void)l2_pol;
    asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0, %1}, [%2];"
                 : "=r"(v.x), "=r"(v.y) : "l"(ptr));
#endif
    return v;
}

__device__ __forceinline__ void m5_col_accum_e2m1x8(
    float a, uint32_t w32,
    float& g0, float& g1, float& g2, float& g3,
    float& g4, float& g5, float& g6, float& g7)
{
    uint32_t u0, u1, u2, u3;
    asm("{\n\t"
        ".reg .b8 b0, b1, b2, b3;\n\t"
        "mov.b32 {b0, b1, b2, b3}, %4;\n\t"
        "cvt.rn.bf16x2.e2m1x2 %0, b0;\n\t"
        "cvt.rn.bf16x2.e2m1x2 %1, b1;\n\t"
        "cvt.rn.bf16x2.e2m1x2 %2, b2;\n\t"
        "cvt.rn.bf16x2.e2m1x2 %3, b3;\n\t"
        "}"
        : "=r"(u0), "=r"(u1), "=r"(u2), "=r"(u3) : "r"(w32));
    g0 = fmaf(a, bf16x2_lo_f32(u0), g0); g1 = fmaf(a, bf16x2_hi_f32(u0), g1);
    g2 = fmaf(a, bf16x2_lo_f32(u1), g2); g3 = fmaf(a, bf16x2_hi_f32(u1), g3);
    g4 = fmaf(a, bf16x2_lo_f32(u2), g4); g5 = fmaf(a, bf16x2_hi_f32(u2), g5);
    g6 = fmaf(a, bf16x2_lo_f32(u3), g6); g7 = fmaf(a, bf16x2_hi_f32(u3), g7);
}

__device__ __forceinline__ uint16_t m5_col_pdl_ld_u16(const void* ptr) {
    unsigned short v;
    asm volatile("ld.global.u16 %0, [%1];" : "=h"(v) : "l"(ptr));
    return (uint16_t)v;
}

/* Convert 1 packed E2M1 byte (low nibble = even d, high nibble = odd d) -> BF16x2 via SM121 HW cvt. */
__device__ __forceinline__ uint32_t m5_col_e2m1x2_to_bf16x2(uint32_t b_u32) {
    uint32_t out;
    asm("{\n\t"
        ".reg .b8 b0;\n\t"
        "cvt.u8.u32 b0, %1;\n\t"
        "cvt.rn.bf16x2.e2m1x2 %0, b0;\n\t"
        "}"
        : "=r"(out) : "r"(b_u32));
    return out;
}

/* Weight transpose: src_w [E, D, H/2] -> dst_w [E, H, D/2], 64x64 FP4 elements per CTA (2 KiB tile).
 * Grid: (D/64, H/64, E), Block: 256 threads. 100% coalesced 64-bit loads & stores, 0 bank conflicts. */
__global__ void __launch_bounds__(256) k_m5_transpose_mxfp4_down_w_to_col(
    const uint8_t* __restrict__ src_w,
    uint8_t* __restrict__ dst_w,
    uint32_t D, uint32_t H)
{
    const uint32_t d_base = blockIdx.x * 64u;
    const uint32_t h_base = blockIdx.y * 64u;
    const uint32_t e      = blockIdx.z;
    const uint32_t tid    = threadIdx.x;

    const uint32_t half_h = H >> 1;
    const uint32_t half_d = D >> 1;

    /* 64 rows x 36B stride (32B payload + 4B pad -> 9 banks/row -> 0 bank conflicts on column read). */
    __shared__ alignas(8) uint8_t s_in[64u][36u];

    const uint32_t r_ld = tid >> 2;      /* 0..63 (row of D) */
    const uint32_t c_ld = (tid & 3u) << 3; /* 0, 8, 16, 24 (byte offset along H/2) */
    const uint8_t* sp   = src_w + ((size_t)e * D + (d_base + r_ld)) * half_h + (h_base >> 1) + c_ld;
    const uint2    v_in = *reinterpret_cast<const uint2*>(sp);
    uint32_t*      s_dst = reinterpret_cast<uint32_t*>(&s_in[r_ld][c_ld]);
    s_dst[0] = v_in.x;
    s_dst[1] = v_in.y;
    __syncthreads();

    /* Each thread writes 8 contiguous bytes (16 d-outputs) for one h-row. */
    const uint32_t lh      = tid >> 2;         /* 0..63 */
    const uint32_t c8      = tid & 3u;         /* 0..3 */
    const uint32_t ld0     = c8 << 4;          /* 0, 16, 32, 48 */
    const uint32_t h_byte  = lh >> 1;          /* 0..31 */
    const uint32_t h_shift = (lh & 1u) << 2;   /* 0 or 4 */

    uint32_t out0 = 0u, out1 = 0u;
    #pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        const uint32_t b_ev = (s_in[ld0 + 2u * i + 0u][h_byte] >> h_shift) & 0xFu;
        const uint32_t b_od = (s_in[ld0 + 2u * i + 1u][h_byte] >> h_shift) & 0xFu;
        out0 |= ((b_ev | (b_od << 4)) << (i * 8u));
    }
    #pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        const uint32_t b_ev = (s_in[ld0 + 8u + 2u * i + 0u][h_byte] >> h_shift) & 0xFu;
        const uint32_t b_od = (s_in[ld0 + 8u + 2u * i + 1u][h_byte] >> h_shift) & 0xFu;
        out1 |= ((b_ev | (b_od << 4)) << (i * 8u));
    }

    uint8_t* dp = dst_w + ((size_t)e * H + (h_base + lh)) * half_d + (d_base >> 1) + (c8 << 3);
    *reinterpret_cast<uint2*>(dp) = make_uint2(out0, out1);
}

/* Fast 128x128 weight transpose: src_w [E, D, H/2] -> dst_w [E, H, D/2] (8 KiB tile, 4x fewer CTAs).
 * 16 threads/row x 4B = 64B coalesced row loads & stores, XOR-swizzled SMEM, paired h-row unpack (2x fewer LDS).
 * Requires (D & 127) == 0 && (H & 127) == 0. Grid: (D/128, H/128, E), Block: 256 threads. */
__global__ void __launch_bounds__(256) k_m5_transpose_mxfp4_down_w_to_col_128(
    const uint8_t* __restrict__ src_w,
    uint8_t* __restrict__ dst_w,
    uint32_t D, uint32_t H)
{
    const uint32_t d_base = blockIdx.x * 128u;
    const uint32_t h_base = blockIdx.y * 128u;
    const uint32_t e      = blockIdx.z;
    const uint32_t tid    = threadIdx.x;

    const uint32_t half_h = H >> 1;
    const uint32_t half_d = D >> 1;

    __shared__ alignas(16) uint8_t s_in[128u][64u];

    const uint32_t r0   = tid >> 4;        /* 0..15 */
    const uint32_t c_ld = (tid & 15u) << 2; /* 0, 4, ..., 60 (byte offset along H/2) */
    const uint8_t* sp_base = src_w + ((size_t)e * D + d_base) * half_h + (h_base >> 1) + c_ld;

    #pragma unroll
    for (uint32_t it = 0u; it < 8u; ++it) {
        const uint32_t r      = r0 + it * 16u;
        const uint32_t c_swiz = c_ld ^ (((r >> 3) & 15u) << 2);
        *reinterpret_cast<uint32_t*>(&s_in[r][c_swiz]) =
            *reinterpret_cast<const uint32_t*>(sp_base + (size_t)r * half_h);
    }
    __syncthreads();

    /* Each thread processes 4 pairs of adjacent h-rows (8 rows total, 4B = 8 d-outputs per row).
     * Each SMEM byte s_in[d][h_pair] holds BOTH h=2*h_pair (low nibble) and h=2*h_pair+1 (high nibble). */
    const uint32_t h0    = tid >> 4;       /* 0..15 */
    const uint32_t c4    = tid & 15u;      /* 0..15 */
    const uint32_t d_off = c4 << 3;        /* 0, 8, ..., 120 */
    uint8_t* dp_base = dst_w + ((size_t)e * H + h_base) * half_d + (d_base >> 1) + (c4 << 2);

    #pragma unroll
    for (uint32_t it = 0u; it < 4u; ++it) {
        const uint32_t h_pair = h0 + it * 16u;
        const uint32_t h_swiz = h_pair ^ (c4 << 2);
        uint32_t out_ev = 0u, out_od = 0u;
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            const uint32_t b0 = s_in[d_off + 2u * i + 0u][h_swiz];
            const uint32_t b1 = s_in[d_off + 2u * i + 1u][h_swiz];
            const uint32_t ev = (b0 & 0x0Fu) | ((b1 & 0x0Fu) << 4);
            const uint32_t od = (b0 >> 4)    | (b1 & 0xF0u);
            out_ev |= (ev << (i * 8u));
            out_od |= (od << (i * 8u));
        }
        const uint32_t lh = h_pair << 1;
        *reinterpret_cast<uint32_t*>(dp_base + (size_t)(lh + 0u) * half_d) = out_ev;
        *reinterpret_cast<uint32_t*>(dp_base + (size_t)(lh + 1u) * half_d) = out_od;
    }
}

/* Scale transpose: src_s [E, D, KG] -> dst_s [E, KG, D], 32x32 byte tile per CTA.
 * Grid: (ceil(KG/32), ceil(D/32), E), Block: 256 threads. */
__global__ void __launch_bounds__(256) k_m5_transpose_mxfp4_down_s_to_col(
    const uint8_t* __restrict__ src_s,
    uint8_t* __restrict__ dst_s,
    uint32_t D, uint32_t KG)
{
    const uint32_t kg_base = blockIdx.x * 32u;
    const uint32_t d_base  = blockIdx.y * 32u;
    const uint32_t e       = blockIdx.z;
    const uint32_t tid     = threadIdx.x;

    __shared__ uint8_t s_tile[32u][33u];

    const uint32_t ld_r = tid >> 3;        /* 0..31 (d offset) */
    const uint32_t ld_c = (tid & 7u) << 2; /* 0, 4, .., 28 (kg offset) */
    const uint32_t gd   = d_base + ld_r;
    if (gd < D) {
        const uint8_t* sp = src_s + ((size_t)e * D + gd) * KG + kg_base + ld_c;
        if (kg_base + ld_c + 4u <= KG && (((uintptr_t)sp & 3u) == 0u)) {
            const uint32_t v = *reinterpret_cast<const uint32_t*>(sp);
            s_tile[ld_r][ld_c + 0u] = (uint8_t)(v & 0xFFu);
            s_tile[ld_r][ld_c + 1u] = (uint8_t)((v >> 8) & 0xFFu);
            s_tile[ld_r][ld_c + 2u] = (uint8_t)((v >> 16) & 0xFFu);
            s_tile[ld_r][ld_c + 3u] = (uint8_t)((v >> 24) & 0xFFu);
        } else {
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                s_tile[ld_r][ld_c + i] = (kg_base + ld_c + i < KG) ? sp[i] : 0u;
            }
        }
    }
    __syncthreads();

    const uint32_t st_r = tid >> 3;        /* 0..31 (kg offset) */
    const uint32_t st_c = (tid & 7u) << 2; /* 0, 4, .., 28 (d offset) */
    const uint32_t gkg  = kg_base + st_r;
    if (gkg < KG) {
        uint8_t* dp = dst_s + ((size_t)e * KG + gkg) * D + d_base + st_c;
        if (d_base + st_c + 4u <= D && (((uintptr_t)dp & 3u) == 0u)) {
            const uint32_t v = (uint32_t)s_tile[st_c + 0u][st_r]
                             | ((uint32_t)s_tile[st_c + 1u][st_r] << 8)
                             | ((uint32_t)s_tile[st_c + 2u][st_r] << 16)
                             | ((uint32_t)s_tile[st_c + 3u][st_r] << 24);
            *reinterpret_cast<uint32_t*>(dp) = v;
        } else {
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                if (d_base + st_c + i < D) dp[i] = s_tile[st_c + i][st_r];
            }
        }
    }
}

/* ReLU^2 Activation-Sparse T=1 MXFP4 FC2 Stage 1 on w2_col / s2_col:
 *   - Grid: (ceil(latent_dim / 64), top_k), Block: 128 threads (4 warps split KG=inter_dim/32).
 *   - Every active neuron loads 32B (1 exact DRAM sector) with L1::no_allocate + L2::evict_first.
 *   - Exact zero-skipping via __ballot_sync((raw & 0x7FFFu) != 0u), 4x pipelined bit-popping!
 *   - Deterministic 4-warp SMEM reduction -> g_m5_t1_down_partials (reuses k_m5_expert_down_mxfp4_t1_reduce). */
__global__ void __launch_bounds__(128, 8) k_m5_expert_down_mxfp4_col_t1_stage1(
    const __nv_bfloat16* __restrict__ mid_in,
    const uint8_t* __restrict__ w2_col,
    const uint8_t* __restrict__ s2_col,
    const int32_t* __restrict__ topk_ids,
    uint32_t top_k, uint32_t latent_dim, uint32_t inter_dim)
{
    const uint32_t r = blockIdx.y;
    if (r >= top_k) return;

    const uint32_t tid     = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane    = tid & 31u;
    const uint32_t d_base  = blockIdx.x * 64u;
    const uint32_t d0      = d_base + lane * 2u;
    const bool     v_lane  = (d0 < latent_dim);

    /* Read expert id BEFORE m5_pdl_wait to hide metadata latency behind expert_up tail! */
    const int32_t  e       = m5_pdl_ld_i32(topk_ids + r);
    const uint64_t l2_pol  = l2_evict_first_policy();
    const uint32_t half_d  = latent_dim >> 1;
    const uint32_t n_blk32 = inter_dim >> 5;

    const uint8_t* w_e     = w2_col + (size_t)e * inter_dim * half_d + (v_lane ? (d0 >> 1) : 0u);
    const uint8_t* s_e     = s2_col + (size_t)e * n_blk32 * latent_dim + (v_lane ? d0 : 0u);
    const uint16_t* mid_r  = reinterpret_cast<const uint16_t*>(mid_in + (size_t)r * inter_dim);

    m5_pdl_wait();

    float acc0 = 0.0f, acc1 = 0.0f;

    for (uint32_t kg = warp_id; kg < n_blk32; kg += 4u) {
        const uint16_t raw  = m5_col_pdl_ld_u16(mid_r + (kg << 5) + lane);
        uint32_t       mask = __ballot_sync(0xffffffffu, (raw & 0x7FFFu) != 0u);
        if (mask == 0u) continue;

        const float a_lane = __bfloat162float(__ushort_as_bfloat16(raw));
        const uint32_t s_pair = v_lane ? m5_col_ld_evict_u16(s_e + (size_t)kg * latent_dim, l2_pol) : 0u;
        const float s0 = ue8m0_to_f32((uint8_t)(s_pair & 0xFFu));
        const float s1 = ue8m0_to_f32((uint8_t)(s_pair >> 8));

        const uint8_t* w_kg = w_e + (size_t)(kg << 5) * half_d;
        float g0 = 0.0f, g1 = 0.0f;

        while (mask) {
            if (__popc(mask) >= 4) {
                const uint32_t b0 = (uint32_t)__ffs(mask) - 1u; mask &= mask - 1u;
                const uint32_t b1 = (uint32_t)__ffs(mask) - 1u; mask &= mask - 1u;
                const uint32_t b2 = (uint32_t)__ffs(mask) - 1u; mask &= mask - 1u;
                const uint32_t b3 = (uint32_t)__ffs(mask) - 1u; mask &= mask - 1u;

                const float a0 = __shfl_sync(0xffffffffu, a_lane, (int)b0);
                const float a1 = __shfl_sync(0xffffffffu, a_lane, (int)b1);
                const float a2 = __shfl_sync(0xffffffffu, a_lane, (int)b2);
                const float a3 = __shfl_sync(0xffffffffu, a_lane, (int)b3);

                const uint32_t w0 = v_lane ? m5_col_ld_evict_u8(w_kg + (size_t)b0 * half_d, l2_pol) : 0u;
                const uint32_t w1 = v_lane ? m5_col_ld_evict_u8(w_kg + (size_t)b1 * half_d, l2_pol) : 0u;
                const uint32_t w2 = v_lane ? m5_col_ld_evict_u8(w_kg + (size_t)b2 * half_d, l2_pol) : 0u;
                const uint32_t w3 = v_lane ? m5_col_ld_evict_u8(w_kg + (size_t)b3 * half_d, l2_pol) : 0u;

                const uint32_t u0 = m5_col_e2m1x2_to_bf16x2(w0);
                const uint32_t u1 = m5_col_e2m1x2_to_bf16x2(w1);
                const uint32_t u2 = m5_col_e2m1x2_to_bf16x2(w2);
                const uint32_t u3 = m5_col_e2m1x2_to_bf16x2(w3);

                g0 = fmaf(a0, bf16x2_lo_f32(u0), g0); g1 = fmaf(a0, bf16x2_hi_f32(u0), g1);
                g0 = fmaf(a1, bf16x2_lo_f32(u1), g0); g1 = fmaf(a1, bf16x2_hi_f32(u1), g1);
                g0 = fmaf(a2, bf16x2_lo_f32(u2), g0); g1 = fmaf(a2, bf16x2_hi_f32(u2), g1);
                g0 = fmaf(a3, bf16x2_lo_f32(u3), g0); g1 = fmaf(a3, bf16x2_hi_f32(u3), g1);
            } else {
                const uint32_t b0 = (uint32_t)__ffs(mask) - 1u; mask &= mask - 1u;
                const float a0 = __shfl_sync(0xffffffffu, a_lane, (int)b0);
                const uint32_t w0 = v_lane ? m5_col_ld_evict_u8(w_kg + (size_t)b0 * half_d, l2_pol) : 0u;
                const uint32_t u0 = m5_col_e2m1x2_to_bf16x2(w0);
                g0 = fmaf(a0, bf16x2_lo_f32(u0), g0); g1 = fmaf(a0, bf16x2_hi_f32(u0), g1);
            }
        }
        acc0 = fmaf(g0, s0, acc0);
        acc1 = fmaf(g1, s1, acc1);
    }

    __shared__ float s_red[4u][64u];
    s_red[warp_id][lane * 2u + 0u] = acc0;
    s_red[warp_id][lane * 2u + 1u] = acc1;
    __syncthreads();
    m5_pdl_launch_dependents();

    if (tid < 64u) {
        const uint32_t d = d_base + tid;
        if (d < latent_dim) {
            const float sum = (s_red[0u][tid] + s_red[1u][tid]) + (s_red[2u][tid] + s_red[3u][tid]);
            g_m5_t1_down_partials[(size_t)r * latent_dim + d] = __float2bfloat16_rn(sum);
        }
    }
}

/* High-Throughput ReLU^2 Activation-Sparse T=1 MXFP4 FC2 Stage 1 (D_TILE=256, SPLIT_K=8):
 *   - Grid: (latent_dim / 256, SPLIT_K, top_k) = (3, 8, 10) = 240 CTAs = 5.0 CTAs/SM on 48 SMs!
 *   - 128B full-cache-line coalesced weight loads (LDG.E.NA.U32 = 4B/lane x 32 lanes),
 *     256B full-cache-line scale loads (LDG.E.NA.U64 = 8B/lane, latency-hidden behind inner loop),
 *     4x fewer mid_in reads / ballot / ffs / shfl ops, 2x better straggler balance across 48 SMs!
 *   - Zero extra permanent VRAM: reuses dead g_m5_router_scores (256 KiB) for deterministic FP32 partials. */
template <uint32_t SPLIT_K>
__global__ void __launch_bounds__(128, 6) k_m5_expert_down_mxfp4_col_t1_splitk_stage1(
    const __nv_bfloat16* __restrict__ mid_in,
    const uint8_t* __restrict__ w2_col,
    const uint8_t* __restrict__ s2_col,
    const int32_t* __restrict__ topk_ids,
    uint32_t top_k, uint32_t latent_dim, uint32_t inter_dim)
{
    const uint32_t r = blockIdx.z;
    if (r >= top_k) return;

    const uint32_t d_base  = blockIdx.x << 8; /* multiple of 256 */
    const uint32_t sk      = blockIdx.y;      /* 0..SPLIT_K-1 */
    const uint32_t tid     = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane    = tid & 31u;

    /* Read expert id BEFORE m5_pdl_wait to hide metadata latency behind expert_up tail! */
    const int32_t  e       = m5_pdl_ld_i32(topk_ids + r);
    const uint64_t l2_pol  = l2_evict_first_policy();
    const uint32_t half_d  = latent_dim >> 1;
    const uint32_t n_blk32 = inter_dim >> 5;

    const uint8_t* w_e    = w2_col + (size_t)e * inter_dim * half_d + (d_base >> 1) + (lane << 2);
    const uint8_t* s_e    = s2_col + (size_t)e * n_blk32 * latent_dim + d_base + (lane << 3);
    const uint16_t* mid_r = reinterpret_cast<const uint16_t*>(mid_in + (size_t)r * inter_dim);

    m5_pdl_wait();

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;

    for (uint32_t kg = sk * 4u + warp_id; kg < n_blk32; kg += SPLIT_K * 4u) {
        const uint16_t raw  = m5_col_pdl_ld_u16(mid_r + (kg << 5) + lane);
        uint32_t       mask = __ballot_sync(0xffffffffu, (raw & 0x7FFFu) != 0u);
        if (mask == 0u) continue;

        /* Issue 64-bit UE8M0 scale load early (only 2 live regs) to overlap with active neuron loads! */
        const uint2    sc     = m5_col_ld_evict_u64(s_e + (size_t)kg * latent_dim, l2_pol);
        const float    a_lane = __bfloat162float(__ushort_as_bfloat16(raw));
        const uint8_t* w_kg   = w_e + (size_t)(kg << 5) * half_d;

        float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
        float g4 = 0.0f, g5 = 0.0f, g6 = 0.0f, g7 = 0.0f;

        while (mask) {
            const uint32_t b0 = (uint32_t)__ffs(mask) - 1u;
            mask &= mask - 1u;
            if (mask) {
                const uint32_t b1 = (uint32_t)__ffs(mask) - 1u;
                mask &= mask - 1u;

                const float a0 = __shfl_sync(0xffffffffu, a_lane, (int)b0);
                const float a1 = __shfl_sync(0xffffffffu, a_lane, (int)b1);

                const uint32_t w0 = m5_col_ld_evict_u32(w_kg + (size_t)b0 * half_d, l2_pol);
                const uint32_t w1 = m5_col_ld_evict_u32(w_kg + (size_t)b1 * half_d, l2_pol);

                m5_col_accum_e2m1x8(a0, w0, g0, g1, g2, g3, g4, g5, g6, g7);
                m5_col_accum_e2m1x8(a1, w1, g0, g1, g2, g3, g4, g5, g6, g7);
            } else {
                const float a0 = __shfl_sync(0xffffffffu, a_lane, (int)b0);
                const uint32_t w0 = m5_col_ld_evict_u32(w_kg + (size_t)b0 * half_d, l2_pol);
                m5_col_accum_e2m1x8(a0, w0, g0, g1, g2, g3, g4, g5, g6, g7);
            }
        }

        acc0 = fmaf(g0, ue8m0_to_f32((uint8_t)(sc.x        & 0xFFu)), acc0);
        acc1 = fmaf(g1, ue8m0_to_f32((uint8_t)((sc.x >>  8) & 0xFFu)), acc1);
        acc2 = fmaf(g2, ue8m0_to_f32((uint8_t)((sc.x >> 16) & 0xFFu)), acc2);
        acc3 = fmaf(g3, ue8m0_to_f32((uint8_t)(sc.x >> 24)),           acc3);
        acc4 = fmaf(g4, ue8m0_to_f32((uint8_t)(sc.y        & 0xFFu)), acc4);
        acc5 = fmaf(g5, ue8m0_to_f32((uint8_t)((sc.y >>  8) & 0xFFu)), acc5);
        acc6 = fmaf(g6, ue8m0_to_f32((uint8_t)((sc.y >> 16) & 0xFFu)), acc6);
        acc7 = fmaf(g7, ue8m0_to_f32((uint8_t)(sc.y >> 24)),           acc7);
    }

    __shared__ alignas(16) float s_red[4u][256u];
    float4* s_w = reinterpret_cast<float4*>(&s_red[warp_id][lane * 8u]);
    s_w[0] = make_float4(acc0, acc1, acc2, acc3);
    s_w[1] = make_float4(acc4, acc5, acc6, acc7);
    __syncthreads();
    m5_pdl_launch_dependents();

    if (tid < 64u) {
        const float4 v0 = reinterpret_cast<const float4*>(s_red[0u])[tid];
        const float4 v1 = reinterpret_cast<const float4*>(s_red[1u])[tid];
        const float4 v2 = reinterpret_cast<const float4*>(s_red[2u])[tid];
        const float4 v3 = reinterpret_cast<const float4*>(s_red[3u])[tid];
        const float4 sum = make_float4(
            (v0.x + v1.x) + (v2.x + v3.x),
            (v0.y + v1.y) + (v2.y + v3.y),
            (v0.z + v1.z) + (v2.z + v3.z),
            (v0.w + v1.w) + (v2.w + v3.w));
        float* dst = g_m5_router_scores + ((size_t)r * SPLIT_K + sk) * latent_dim + d_base;
        reinterpret_cast<float4*>(dst)[tid] = sum;
    }
}

template <uint32_t SPLIT_K>
__global__ void __launch_bounds__(256) k_m5_expert_down_mxfp4_col_t1_splitk_reduce(
    __nv_bfloat16* __restrict__ out_latent,
    uint32_t top_k, uint32_t latent_dim)
{
    const uint32_t col4  = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t vcols = latent_dim >> 2;
    m5_pdl_wait();
    if (col4 >= vcols) return;

    const float4* src_f4 = reinterpret_cast<const float4*>(g_m5_router_scores);
    float tot0 = 0.0f, tot1 = 0.0f, tot2 = 0.0f, tot3 = 0.0f;

    for (uint32_t r = 0u; r < top_k; ++r) {
        const float4* r_base = src_f4 + (size_t)r * SPLIT_K * vcols + col4;
        float e0 = 0.0f, e1 = 0.0f, e2 = 0.0f, e3 = 0.0f;
        if constexpr (SPLIT_K == 8u) {
            const float4 v0 = m5_pdl_ld_f4(r_base + 0u * vcols);
            const float4 v1 = m5_pdl_ld_f4(r_base + 1u * vcols);
            const float4 v2 = m5_pdl_ld_f4(r_base + 2u * vcols);
            const float4 v3 = m5_pdl_ld_f4(r_base + 3u * vcols);
            const float4 v4 = m5_pdl_ld_f4(r_base + 4u * vcols);
            const float4 v5 = m5_pdl_ld_f4(r_base + 5u * vcols);
            const float4 v6 = m5_pdl_ld_f4(r_base + 6u * vcols);
            const float4 v7 = m5_pdl_ld_f4(r_base + 7u * vcols);
            e0 = ((v0.x + v1.x) + (v2.x + v3.x)) + ((v4.x + v5.x) + (v6.x + v7.x));
            e1 = ((v0.y + v1.y) + (v2.y + v3.y)) + ((v4.y + v5.y) + (v6.y + v7.y));
            e2 = ((v0.z + v1.z) + (v2.z + v3.z)) + ((v4.z + v5.z) + (v6.z + v7.z));
            e3 = ((v0.w + v1.w) + (v2.w + v3.w)) + ((v4.w + v5.w) + (v6.w + v7.w));
        } else {
            #pragma unroll
            for (uint32_t sk = 0u; sk < SPLIT_K; ++sk) {
                const float4 v = m5_pdl_ld_f4(r_base + (size_t)sk * vcols);
                e0 += v.x; e1 += v.y; e2 += v.z; e3 += v.w;
            }
        }
        /* Match dense t1_stage1 -> BF16 partial -> t1_reduce rounding bit-for-bit! */
        tot0 += __bfloat162float(__float2bfloat16_rn(e0));
        tot1 += __bfloat162float(__float2bfloat16_rn(e1));
        tot2 += __bfloat162float(__float2bfloat16_rn(e2));
        tot3 += __bfloat162float(__float2bfloat16_rn(e3));
    }

    m5_pdl_launch_dependents();
    reinterpret_cast<uint2*>(out_latent)[col4] = pack_bf16x4(make_float4(tot0, tot1, tot2, tot3));
}

/* Shared helper for 1-token, 2-token, and 3..4-token ReLU^2 sparse accumulation over 64 outputs (4 warps split KG). */
__device__ __forceinline__ void m5_col_sparse_tile_1tok(
    const uint16_t* __restrict__ mid_0,
    const uint8_t* __restrict__ w_e,
    const uint8_t* __restrict__ s_e,
    uint32_t n_blk32, uint32_t latent_dim, uint32_t half_d,
    uint32_t warp_id, uint32_t lane, bool v_lane, uint64_t l2_pol,
    float& acc0, float& acc1)
{
    acc0 = 0.0f; acc1 = 0.0f;
    for (uint32_t kg = warp_id; kg < n_blk32; kg += 4u) {
        const uint16_t raw  = m5_col_pdl_ld_u16(mid_0 + (kg << 5) + lane);
        uint32_t       mask = __ballot_sync(0xffffffffu, (raw & 0x7FFFu) != 0u);
        if (mask == 0u) continue;

        const float a_lane = __bfloat162float(__ushort_as_bfloat16(raw));
        const uint32_t s_pair = v_lane ? m5_col_ld_evict_u16(s_e + (size_t)kg * latent_dim, l2_pol) : 0u;
        const float s0 = ue8m0_to_f32((uint8_t)(s_pair & 0xFFu));
        const float s1 = ue8m0_to_f32((uint8_t)(s_pair >> 8));
        const uint8_t* w_kg = w_e + (size_t)(kg << 5) * half_d;
        float g0 = 0.0f, g1 = 0.0f;

        while (mask) {
            if (__popc(mask) >= 4) {
                const uint32_t b0 = (uint32_t)__ffs(mask) - 1u; mask &= mask - 1u;
                const uint32_t b1 = (uint32_t)__ffs(mask) - 1u; mask &= mask - 1u;
                const uint32_t b2 = (uint32_t)__ffs(mask) - 1u; mask &= mask - 1u;
                const uint32_t b3 = (uint32_t)__ffs(mask) - 1u; mask &= mask - 1u;
                const float a0 = __shfl_sync(0xffffffffu, a_lane, (int)b0);
                const float a1 = __shfl_sync(0xffffffffu, a_lane, (int)b1);
                const float a2 = __shfl_sync(0xffffffffu, a_lane, (int)b2);
                const float a3 = __shfl_sync(0xffffffffu, a_lane, (int)b3);
                const uint32_t w0 = v_lane ? m5_col_ld_evict_u8(w_kg + (size_t)b0 * half_d, l2_pol) : 0u;
                const uint32_t w1 = v_lane ? m5_col_ld_evict_u8(w_kg + (size_t)b1 * half_d, l2_pol) : 0u;
                const uint32_t w2 = v_lane ? m5_col_ld_evict_u8(w_kg + (size_t)b2 * half_d, l2_pol) : 0u;
                const uint32_t w3 = v_lane ? m5_col_ld_evict_u8(w_kg + (size_t)b3 * half_d, l2_pol) : 0u;
                const uint32_t u0 = m5_col_e2m1x2_to_bf16x2(w0);
                const uint32_t u1 = m5_col_e2m1x2_to_bf16x2(w1);
                const uint32_t u2 = m5_col_e2m1x2_to_bf16x2(w2);
                const uint32_t u3 = m5_col_e2m1x2_to_bf16x2(w3);
                g0 = fmaf(a0, bf16x2_lo_f32(u0), g0); g1 = fmaf(a0, bf16x2_hi_f32(u0), g1);
                g0 = fmaf(a1, bf16x2_lo_f32(u1), g0); g1 = fmaf(a1, bf16x2_hi_f32(u1), g1);
                g0 = fmaf(a2, bf16x2_lo_f32(u2), g0); g1 = fmaf(a2, bf16x2_hi_f32(u2), g1);
                g0 = fmaf(a3, bf16x2_lo_f32(u3), g0); g1 = fmaf(a3, bf16x2_hi_f32(u3), g1);
            } else {
                const uint32_t b0 = (uint32_t)__ffs(mask) - 1u; mask &= mask - 1u;
                const float a0 = __shfl_sync(0xffffffffu, a_lane, (int)b0);
                const uint32_t w0 = v_lane ? m5_col_ld_evict_u8(w_kg + (size_t)b0 * half_d, l2_pol) : 0u;
                const uint32_t u0 = m5_col_e2m1x2_to_bf16x2(w0);
                g0 = fmaf(a0, bf16x2_lo_f32(u0), g0); g1 = fmaf(a0, bf16x2_hi_f32(u0), g1);
            }
        }
        acc0 = fmaf(g0, s0, acc0);
        acc1 = fmaf(g1, s1, acc1);
    }
}

__device__ __forceinline__ void m5_col_sparse_tile_2tok(
    const uint16_t* __restrict__ mid_0,
    const uint16_t* __restrict__ mid_1,
    const uint8_t* __restrict__ w_e,
    const uint8_t* __restrict__ s_e,
    uint32_t n_blk32, uint32_t latent_dim, uint32_t half_d,
    uint32_t warp_id, uint32_t lane, bool v_lane, uint64_t l2_pol,
    float& acc0_0, float& acc1_0, float& acc0_1, float& acc1_1)
{
    acc0_0 = 0.0f; acc1_0 = 0.0f; acc0_1 = 0.0f; acc1_1 = 0.0f;
    for (uint32_t kg = warp_id; kg < n_blk32; kg += 4u) {
        const uint16_t raw0 = m5_col_pdl_ld_u16(mid_0 + (kg << 5) + lane);
        const uint16_t raw1 = m5_col_pdl_ld_u16(mid_1 + (kg << 5) + lane);
        uint32_t       mask = __ballot_sync(0xffffffffu, ((raw0 | raw1) & 0x7FFFu) != 0u);
        if (mask == 0u) continue;

        const float a0_lane = __bfloat162float(__ushort_as_bfloat16(raw0));
        const float a1_lane = __bfloat162float(__ushort_as_bfloat16(raw1));
        const uint32_t s_pair = v_lane ? m5_col_ld_evict_u16(s_e + (size_t)kg * latent_dim, l2_pol) : 0u;
        const float s0 = ue8m0_to_f32((uint8_t)(s_pair & 0xFFu));
        const float s1 = ue8m0_to_f32((uint8_t)(s_pair >> 8));
        const uint8_t* w_kg = w_e + (size_t)(kg << 5) * half_d;
        float g00 = 0.0f, g10 = 0.0f, g01 = 0.0f, g11 = 0.0f;

        while (mask) {
            if (__popc(mask) >= 4) {
                const uint32_t b0 = (uint32_t)__ffs(mask) - 1u; mask &= mask - 1u;
                const uint32_t b1 = (uint32_t)__ffs(mask) - 1u; mask &= mask - 1u;
                const uint32_t b2 = (uint32_t)__ffs(mask) - 1u; mask &= mask - 1u;
                const uint32_t b3 = (uint32_t)__ffs(mask) - 1u; mask &= mask - 1u;
                const uint32_t w0 = v_lane ? m5_col_ld_evict_u8(w_kg + (size_t)b0 * half_d, l2_pol) : 0u;
                const uint32_t w1 = v_lane ? m5_col_ld_evict_u8(w_kg + (size_t)b1 * half_d, l2_pol) : 0u;
                const uint32_t w2 = v_lane ? m5_col_ld_evict_u8(w_kg + (size_t)b2 * half_d, l2_pol) : 0u;
                const uint32_t w3 = v_lane ? m5_col_ld_evict_u8(w_kg + (size_t)b3 * half_d, l2_pol) : 0u;

                const uint32_t u0 = m5_col_e2m1x2_to_bf16x2(w0);
                const float x0_0 = __shfl_sync(0xffffffffu, a0_lane, (int)b0);
                const float x1_0 = __shfl_sync(0xffffffffu, a1_lane, (int)b0);
                const float wl0 = bf16x2_lo_f32(u0), wh0 = bf16x2_hi_f32(u0);
                g00 = fmaf(x0_0, wl0, g00); g10 = fmaf(x0_0, wh0, g10);
                g01 = fmaf(x1_0, wl0, g01); g11 = fmaf(x1_0, wh0, g11);

                const uint32_t u1 = m5_col_e2m1x2_to_bf16x2(w1);
                const float x0_1 = __shfl_sync(0xffffffffu, a0_lane, (int)b1);
                const float x1_1 = __shfl_sync(0xffffffffu, a1_lane, (int)b1);
                const float wl1 = bf16x2_lo_f32(u1), wh1 = bf16x2_hi_f32(u1);
                g00 = fmaf(x0_1, wl1, g00); g10 = fmaf(x0_1, wh1, g10);
                g01 = fmaf(x1_1, wl1, g01); g11 = fmaf(x1_1, wh1, g11);

                const uint32_t u2 = m5_col_e2m1x2_to_bf16x2(w2);
                const float x0_2 = __shfl_sync(0xffffffffu, a0_lane, (int)b2);
                const float x1_2 = __shfl_sync(0xffffffffu, a1_lane, (int)b2);
                const float wl2 = bf16x2_lo_f32(u2), wh2 = bf16x2_hi_f32(u2);
                g00 = fmaf(x0_2, wl2, g00); g10 = fmaf(x0_2, wh2, g10);
                g01 = fmaf(x1_2, wl2, g01); g11 = fmaf(x1_2, wh2, g11);

                const uint32_t u3 = m5_col_e2m1x2_to_bf16x2(w3);
                const float x0_3 = __shfl_sync(0xffffffffu, a0_lane, (int)b3);
                const float x1_3 = __shfl_sync(0xffffffffu, a1_lane, (int)b3);
                const float wl3 = bf16x2_lo_f32(u3), wh3 = bf16x2_hi_f32(u3);
                g00 = fmaf(x0_3, wl3, g00); g10 = fmaf(x0_3, wh3, g10);
                g01 = fmaf(x1_3, wl3, g01); g11 = fmaf(x1_3, wh3, g11);
            } else {
                const uint32_t b0 = (uint32_t)__ffs(mask) - 1u; mask &= mask - 1u;
                const uint32_t w0 = v_lane ? m5_col_ld_evict_u8(w_kg + (size_t)b0 * half_d, l2_pol) : 0u;
                const uint32_t u0 = m5_col_e2m1x2_to_bf16x2(w0);
                const float x0_0 = __shfl_sync(0xffffffffu, a0_lane, (int)b0);
                const float x1_0 = __shfl_sync(0xffffffffu, a1_lane, (int)b0);
                const float wl0 = bf16x2_lo_f32(u0), wh0 = bf16x2_hi_f32(u0);
                g00 = fmaf(x0_0, wl0, g00); g10 = fmaf(x0_0, wh0, g10);
                g01 = fmaf(x1_0, wl0, g01); g11 = fmaf(x1_0, wh0, g11);
            }
        }
        acc0_0 = fmaf(g00, s0, acc0_0); acc1_0 = fmaf(g10, s1, acc1_0);
        acc0_1 = fmaf(g01, s0, acc0_1); acc1_1 = fmaf(g11, s1, acc1_1);
    }
}

__device__ __forceinline__ void m5_col_sparse_tile_34tok(
    const __nv_bfloat16* __restrict__ mid_base,
    uint32_t cnt, uint32_t inter_dim,
    const uint8_t* __restrict__ w_e,
    const uint8_t* __restrict__ s_e,
    uint32_t n_blk32, uint32_t latent_dim, uint32_t half_d,
    uint32_t warp_id, uint32_t lane, bool v_lane, uint64_t l2_pol,
    float& a0_0, float& a1_0, float& a0_1, float& a1_1,
    float& a0_2, float& a1_2, float& a0_3, float& a1_3)
{
    a0_0 = 0.0f; a1_0 = 0.0f; a0_1 = 0.0f; a1_1 = 0.0f;
    a0_2 = 0.0f; a1_2 = 0.0f; a0_3 = 0.0f; a1_3 = 0.0f;

    const uint16_t* m0 = reinterpret_cast<const uint16_t*>(mid_base + (size_t)0u * inter_dim);
    const uint16_t* m1 = reinterpret_cast<const uint16_t*>(mid_base + (size_t)1u * inter_dim);
    const uint16_t* m2 = reinterpret_cast<const uint16_t*>(mid_base + (size_t)2u * inter_dim);
    const uint16_t* m3 = (cnt == 4u) ? reinterpret_cast<const uint16_t*>(mid_base + (size_t)3u * inter_dim) : m2;

    for (uint32_t kg = warp_id; kg < n_blk32; kg += 4u) {
        const uint32_t k_off = (kg << 5) + lane;
        const uint16_t r0 = m5_col_pdl_ld_u16(m0 + k_off);
        const uint16_t r1 = m5_col_pdl_ld_u16(m1 + k_off);
        const uint16_t r2 = m5_col_pdl_ld_u16(m2 + k_off);
        const uint16_t r3 = (cnt == 4u) ? m5_col_pdl_ld_u16(m3 + k_off) : 0u;
        uint32_t mask = __ballot_sync(0xffffffffu, ((r0 | r1 | r2 | r3) & 0x7FFFu) != 0u);
        if (mask == 0u) continue;

        const float a0_l = __bfloat162float(__ushort_as_bfloat16(r0));
        const float a1_l = __bfloat162float(__ushort_as_bfloat16(r1));
        const float a2_l = __bfloat162float(__ushort_as_bfloat16(r2));
        const float a3_l = (cnt == 4u) ? __bfloat162float(__ushort_as_bfloat16(r3)) : 0.0f;

        const uint32_t s_pair = v_lane ? m5_col_ld_evict_u16(s_e + (size_t)kg * latent_dim, l2_pol) : 0u;
        const float s0 = ue8m0_to_f32((uint8_t)(s_pair & 0xFFu));
        const float s1 = ue8m0_to_f32((uint8_t)(s_pair >> 8));
        const uint8_t* w_kg = w_e + (size_t)(kg << 5) * half_d;

        float g0_0 = 0.0f, g1_0 = 0.0f, g0_1 = 0.0f, g1_1 = 0.0f;
        float g0_2 = 0.0f, g1_2 = 0.0f, g0_3 = 0.0f, g1_3 = 0.0f;

        while (mask) {
            if (__popc(mask) >= 2) {
                const uint32_t b0 = (uint32_t)__ffs(mask) - 1u; mask &= mask - 1u;
                const uint32_t b1 = (uint32_t)__ffs(mask) - 1u; mask &= mask - 1u;
                const uint32_t w0 = v_lane ? m5_col_ld_evict_u8(w_kg + (size_t)b0 * half_d, l2_pol) : 0u;
                const uint32_t w1 = v_lane ? m5_col_ld_evict_u8(w_kg + (size_t)b1 * half_d, l2_pol) : 0u;

                const uint32_t u0 = m5_col_e2m1x2_to_bf16x2(w0);
                const float wl0 = bf16x2_lo_f32(u0), wh0 = bf16x2_hi_f32(u0);
                const float x0a = __shfl_sync(0xffffffffu, a0_l, (int)b0);
                const float x1a = __shfl_sync(0xffffffffu, a1_l, (int)b0);
                const float x2a = __shfl_sync(0xffffffffu, a2_l, (int)b0);
                g0_0 = fmaf(x0a, wl0, g0_0); g1_0 = fmaf(x0a, wh0, g1_0);
                g0_1 = fmaf(x1a, wl0, g0_1); g1_1 = fmaf(x1a, wh0, g1_1);
                g0_2 = fmaf(x2a, wl0, g0_2); g1_2 = fmaf(x2a, wh0, g1_2);
                if (cnt == 4u) {
                    const float x3a = __shfl_sync(0xffffffffu, a3_l, (int)b0);
                    g0_3 = fmaf(x3a, wl0, g0_3); g1_3 = fmaf(x3a, wh0, g1_3);
                }

                const uint32_t u1 = m5_col_e2m1x2_to_bf16x2(w1);
                const float wl1 = bf16x2_lo_f32(u1), wh1 = bf16x2_hi_f32(u1);
                const float x0b = __shfl_sync(0xffffffffu, a0_l, (int)b1);
                const float x1b = __shfl_sync(0xffffffffu, a1_l, (int)b1);
                const float x2b = __shfl_sync(0xffffffffu, a2_l, (int)b1);
                g0_0 = fmaf(x0b, wl1, g0_0); g1_0 = fmaf(x0b, wh1, g1_0);
                g0_1 = fmaf(x1b, wl1, g0_1); g1_1 = fmaf(x1b, wh1, g1_1);
                g0_2 = fmaf(x2b, wl1, g0_2); g1_2 = fmaf(x2b, wh1, g1_2);
                if (cnt == 4u) {
                    const float x3b = __shfl_sync(0xffffffffu, a3_l, (int)b1);
                    g0_3 = fmaf(x3b, wl1, g0_3); g1_3 = fmaf(x3b, wh1, g1_3);
                }
            } else {
                const uint32_t b0 = (uint32_t)__ffs(mask) - 1u; mask &= mask - 1u;
                const uint32_t w0 = v_lane ? m5_col_ld_evict_u8(w_kg + (size_t)b0 * half_d, l2_pol) : 0u;
                const uint32_t u0 = m5_col_e2m1x2_to_bf16x2(w0);
                const float wl0 = bf16x2_lo_f32(u0), wh0 = bf16x2_hi_f32(u0);
                const float x0a = __shfl_sync(0xffffffffu, a0_l, (int)b0);
                const float x1a = __shfl_sync(0xffffffffu, a1_l, (int)b0);
                const float x2a = __shfl_sync(0xffffffffu, a2_l, (int)b0);
                g0_0 = fmaf(x0a, wl0, g0_0); g1_0 = fmaf(x0a, wh0, g1_0);
                g0_1 = fmaf(x1a, wl0, g0_1); g1_1 = fmaf(x1a, wh0, g1_1);
                g0_2 = fmaf(x2a, wl0, g0_2); g1_2 = fmaf(x2a, wh0, g1_2);
                if (cnt == 4u) {
                    const float x3a = __shfl_sync(0xffffffffu, a3_l, (int)b0);
                    g0_3 = fmaf(x3a, wl0, g0_3); g1_3 = fmaf(x3a, wh0, g1_3);
                }
            }
        }
        a0_0 = fmaf(g0_0, s0, a0_0); a1_0 = fmaf(g1_0, s1, a1_0);
        a0_1 = fmaf(g0_1, s0, a0_1); a1_1 = fmaf(g1_1, s1, a1_1);
        a0_2 = fmaf(g0_2, s0, a0_2); a1_2 = fmaf(g1_2, s1, a1_2);
        if (cnt == 4u) {
            a0_3 = fmaf(g0_3, s0, a0_3); a1_3 = fmaf(g1_3, s1, a1_3);
        }
    }
}

/* ReLU^2 Activation-Sparse T=2..4 Deduplicated MXFP4 Down-Proj on w2_col / s2_col.
 * Grid: (ceil(latent_dim / 64), max_tiles), Block: 128 threads. */
__global__ void __launch_bounds__(128, 8) k_m5_expert_down_mxfp4_col_dedup_t4(
    const __nv_bfloat16* __restrict__ mid_in,
    const uint8_t* __restrict__ w2_col,
    const uint8_t* __restrict__ s2_col,
    float* __restrict__ acc_scratch,
    uint32_t latent_dim, uint32_t inter_dim)
{
    const uint32_t tile_id = blockIdx.y;
    if (tile_id >= g_m5_dedup_num[0]) return;

    const uint32_t e_pack  = g_m5_dedup_tile_e[tile_id];
    const uint32_t e       = e_pack & 0x7FFFu;
    const bool     evict_w = ((e_pack & 0x8000u) != 0u);
    const uint32_t cnt     = g_m5_dedup_tile_cnt[tile_id];
    const uint32_t off     = g_m5_dedup_tile_off[tile_id];
    if (cnt == 0u) return;

    const uint32_t tid     = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane    = tid & 31u;
    const uint32_t d_base  = blockIdx.x * 64u;
    const uint32_t d0      = d_base + lane * 2u;
    const bool     v_lane  = (d0 < latent_dim);
    const uint32_t half_d  = latent_dim >> 1;
    const uint32_t n_blk32 = inter_dim >> 5;
    const uint64_t l2_pol  = m5_moe_l2_policy(evict_w);

    const uint8_t* w_e = w2_col + (size_t)e * inter_dim * half_d + (v_lane ? (d0 >> 1) : 0u);
    const uint8_t* s_e = s2_col + (size_t)e * n_blk32 * latent_dim + (v_lane ? d0 : 0u);

    m5_pdl_wait();

    __shared__ float s_red[4u][64u];

    auto reduce_and_add = [&](uint32_t tok, float a0, float a1) {
        s_red[warp_id][lane * 2u + 0u] = a0;
        s_red[warp_id][lane * 2u + 1u] = a1;
        __syncthreads();
        if (tid < 64u) {
            const uint32_t d = d_base + tid;
            if (d < latent_dim) {
                const float sum = (s_red[0u][tid] + s_red[1u][tid]) + (s_red[2u][tid] + s_red[3u][tid]);
                atomicAdd(&acc_scratch[(uint64_t)tok * latent_dim + d],
                          __bfloat162float(__float2bfloat16_rn(sum)));
            }
        }
    };

    if (cnt == 1u) {
        float a0, a1;
        m5_col_sparse_tile_1tok(
            reinterpret_cast<const uint16_t*>(mid_in + (size_t)off * inter_dim),
            w_e, s_e, n_blk32, latent_dim, half_d, warp_id, lane, v_lane, l2_pol, a0, a1);
        reduce_and_add(g_m5_dedup_sorted_tok[off], a0, a1);
    } else if (cnt == 2u) {
        float a00, a10, a01, a11;
        m5_col_sparse_tile_2tok(
            reinterpret_cast<const uint16_t*>(mid_in + (size_t)(off + 0u) * inter_dim),
            reinterpret_cast<const uint16_t*>(mid_in + (size_t)(off + 1u) * inter_dim),
            w_e, s_e, n_blk32, latent_dim, half_d, warp_id, lane, v_lane, l2_pol,
            a00, a10, a01, a11);
        reduce_and_add(g_m5_dedup_sorted_tok[off + 0u], a00, a10);
        __syncthreads();
        reduce_and_add(g_m5_dedup_sorted_tok[off + 1u], a01, a11);
    } else {
        float a0_0, a1_0, a0_1, a1_1, a0_2, a1_2, a0_3, a1_3;
        m5_col_sparse_tile_34tok(
            mid_in + (size_t)off * inter_dim, cnt, inter_dim,
            w_e, s_e, n_blk32, latent_dim, half_d, warp_id, lane, v_lane, l2_pol,
            a0_0, a1_0, a0_1, a1_1, a0_2, a1_2, a0_3, a1_3);
        reduce_and_add(g_m5_dedup_sorted_tok[off + 0u], a0_0, a1_0);
        __syncthreads();
        reduce_and_add(g_m5_dedup_sorted_tok[off + 1u], a0_1, a1_1);
        __syncthreads();
        reduce_and_add(g_m5_dedup_sorted_tok[off + 2u], a0_2, a1_2);
        if (cnt == 4u) {
            __syncthreads();
            reduce_and_add(g_m5_dedup_sorted_tok[off + 3u], a0_3, a1_3);
        }
    }
}

/* Persistent Dynamic-M 3-Bucket MXFP4 Down-Proj on w2_col / s2_col (T=5..32: MTP-5/7 & c8..c32):
 *   - Bucket 2 (cnt == 1):  ReLU^2 activation-sparse 1-token bitmask (M_TILE=64)
 *   - Bucket 1 (cnt = 2..4): ReLU^2 activation-sparse union bitmask (M_TILE=64)
 *   - Bucket 0 (cnt >= 5):  Zero-regression dense col-major SM121 HMMA.16816 (M_TILE=64, K_TILE=128)
 *     using 0-bank-conflict s_w[128][36] + SM121 cvt.rn.bf16x2.e2m1x2 + prmt (0 warp shuffles!). */
template <int N_TILE>
__global__ void __launch_bounds__(128, (N_TILE == 16) ? 5 : 6) k_m5_expert_down_mxfp4_col_persist(
    const __nv_bfloat16* __restrict__ mid_in,
    const uint8_t* __restrict__ w2_col,
    const uint8_t* __restrict__ s2_col,
    float* __restrict__ acc_scratch,
    uint32_t latent_dim, uint32_t inter_dim)
{
    static_assert(N_TILE == 8 || N_TILE == 16, "N_TILE must be 8 or 16");
    constexpr uint32_t K_TILE    = 128u;
    constexpr uint32_t K_U4      = K_TILE >> 3; /* 16 uint4s */
    constexpr uint32_t N_SUB     = (uint32_t)N_TILE / 8u;
    constexpr uint32_t TOTAL_XU4 = (uint32_t)N_TILE * K_U4;
    constexpr uint32_t X_ITERS   = TOTAL_XU4 / 128u;
    constexpr uint32_t X_HALF_IT = (8u * K_U4) / 128u;

    __shared__ uint32_t s_tok[N_TILE];
    __shared__ uint32_t s_next_w;
    __shared__ union {
        struct {
            alignas(16) uint4   s_x[2][N_TILE][K_U4]; /* 4 KiB (N=8) or 8 KiB (N=16) */
            alignas(16) uint8_t s_w[128u][36u];       /* 4.5 KiB (36B stride -> 0 bank conflicts!) */
            alignas(16) uint8_t s_sc[4u][64u];        /* 256 B */
        } hmma;
        alignas(16) __nv_bfloat16 s_out[N_TILE][72u];
        alignas(16) float         s_red[4u][64u];
    } sm;

    const uint32_t tid     = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane    = tid & 31u;
    const uint32_t half_d  = latent_dim >> 1;
    const uint32_t n_blk32 = inter_dim >> 5;

    m5_pdl_wait();

    const uint32_t b0    = m5_pdl_ld_u32(&g_m5_dedup_b_cnt[0]);
    const uint32_t b1    = m5_pdl_ld_u32(&g_m5_dedup_b_cnt[1]);
    const uint32_t b2    = m5_pdl_ld_u32(&g_m5_dedup_b_cnt[2]);
    const uint32_t n_m   = (latent_dim + 63u) >> 6; /* M_TILE = 64 for all 3 buckets */
    const uint32_t w0    = b0 * n_m;
    const uint32_t w1    = b1 * n_m;
    const uint32_t w2    = b2 * n_m;
    const uint32_t w_tot = w0 + w1 + w2;
    if (w_tot == 0u) {
        m5_pdl_launch_dependents();
        return;
    }

    auto reduce_and_add_64 = [&](uint32_t d_base, uint32_t tok, float a0, float a1) {
        sm.s_red[warp_id][lane * 2u + 0u] = a0;
        sm.s_red[warp_id][lane * 2u + 1u] = a1;
        __syncthreads();
        if (tid < 64u) {
            const uint32_t d = d_base + tid;
            if (d < latent_dim) {
                const float sum = (sm.s_red[0u][tid] + sm.s_red[1u][tid])
                                + (sm.s_red[2u][tid] + sm.s_red[3u][tid]);
                atomicAdd(&acc_scratch[(uint64_t)tok * latent_dim + d],
                          __bfloat162float(__float2bfloat16_rn(sum)));
            }
        }
    };

    for (uint32_t w = blockIdx.x; w < w_tot; ) {
        if (w < w0) {
            /* Bucket 0 (cnt >= 5): Dense Col-Major HMMA.16816 (M_TILE=64, K_TILE=128). */
            const uint32_t local_tid = w / n_m;
            const uint32_t bm        = w - local_tid * n_m;
            const uint32_t bm0       = bm << 6;
            const uint32_t tile_id   = g_m5_dedup_b_off[0] + local_tid;

            const uint32_t e_pack  = g_m5_dedup_tile_e[tile_id];
            const uint32_t e       = e_pack & 0x7FFFu;
            const bool     evict_w = ((e_pack & 0x8000u) != 0u);
            const uint32_t cnt     = g_m5_dedup_tile_cnt[tile_id];
            const uint32_t off     = g_m5_dedup_tile_off[tile_id];
            if (cnt > 0u) {
                const uint32_t g = lane >> 2;
                const uint32_t t = lane & 3u;

                if (tid < (uint32_t)N_TILE) {
                    s_tok[tid] = (tid < cnt) ? g_m5_dedup_sorted_tok[off + tid] : 0u;
                }
                __syncthreads();

                float d0[N_SUB], d1[N_SUB], d2[N_SUB], d3[N_SUB];
                #pragma unroll
                for (uint32_t in = 0u; in < N_SUB; ++in) {
                    d0[in] = 0.0f; d1[in] = 0.0f; d2[in] = 0.0f; d3[in] = 0.0f;
                }

                const uint64_t l2_pol   = m5_moe_l2_policy(evict_w);
                const uint32_t n_ktiles = inter_dim >> 7;
                const bool     use_hi   = (N_TILE == 16) && (cnt > 8u);

                const uint8_t* w_tile_base = w2_col + (size_t)e * inter_dim * half_d + (bm0 >> 1);
                const uint8_t* s_tile_base = s2_col + (size_t)e * n_blk32 * latent_dim + bm0;

                const uint32_t w_row_ld  = tid >> 1;          /* 0..63 */
                const uint32_t w_c16_ld  = (tid & 1u) << 4;   /* 0 or 16 */
                const uint32_t sc_lg_ld  = tid >> 5;          /* 0..3 */
                const uint32_t sc_off_ld = (tid & 31u) << 1;  /* 0, 2, .., 62 */
                const bool     w_valid   = (bm0 + (w_c16_ld << 1) < latent_dim);
                const bool     sc_valid  = (bm0 + sc_off_ld < latent_dim);

                auto issue_x = [&](uint32_t st, uint32_t ki) {
                    const uint32_t k_base = ki << 7;
                    #pragma unroll
                    for (uint32_t it = 0u; it < X_ITERS; ++it) {
                        if (it >= X_HALF_IT && !use_hi) break;
                        const uint32_t idx = tid + it * 128u;
                        const uint32_t c   = idx & 15u;
                        const uint32_t tok = idx >> 4;
                        const bool     vx  = (tok < cnt);
                        cp_async_ca_16(&sm.hmma.s_x[st][tok][m5_moe_swiz_x128(tok, c)],
                                       vx ? (mid_in + (uint64_t)(off + tok) * inter_dim + k_base + (c << 3)) : mid_in,
                                       vx ? 16 : 0);
                    }
                    cp_async_commit();
                };

                const uint32_t ldm_tok_x2   = lane & 7u;
                const uint32_t ldm_tok_x4   = (lane & 7u) + ((lane >> 4) * 8u);
                const uint32_t ldm_c16_half = (lane >> 3) & 1u;

                /* Warp's 16 outputs mapped as pairs: MMA row g -> lr0 = warp*16 + 2*g, row g+8 -> lr1 = lr0 + 1. */
                const uint32_t lr0   = warp_id * 16u + g * 2u;
                const uint32_t lr1   = lr0 + 1u;
                const uint32_t b_col = warp_id * 8u + g;

                if (n_ktiles > 0u) issue_x(0u, 0u);

                for (uint32_t ki = 0u; ki < n_ktiles; ++ki) {
                    const uint32_t st     = ki & 1u;
                    const uint32_t k_base = ki << 7;
                    const uint32_t kg_b   = ki << 2;

                    const uint4 wv0 = w_valid
                        ? m5_ld_evict_first_128b(w_tile_base + (size_t)(k_base + w_row_ld) * half_d + w_c16_ld, l2_pol)
                        : make_uint4(0u, 0u, 0u, 0u);
                    const uint4 wv1 = w_valid
                        ? m5_ld_evict_first_128b(w_tile_base + (size_t)(k_base + 64u + w_row_ld) * half_d + w_c16_ld, l2_pol)
                        : make_uint4(0u, 0u, 0u, 0u);
                    const uint32_t sc_u16 = sc_valid
                        ? m5_col_ld_evict_u16(s_tile_base + (size_t)(kg_b + sc_lg_ld) * latent_dim + sc_off_ld, l2_pol)
                        : 0u;

                    cp_async_wait_all();
                    __syncthreads();

                    uint32_t* sw0 = reinterpret_cast<uint32_t*>(&sm.hmma.s_w[w_row_ld][w_c16_ld]);
                    sw0[0] = wv0.x; sw0[1] = wv0.y; sw0[2] = wv0.z; sw0[3] = wv0.w;
                    uint32_t* sw1 = reinterpret_cast<uint32_t*>(&sm.hmma.s_w[64u + w_row_ld][w_c16_ld]);
                    sw1[0] = wv1.x; sw1[1] = wv1.y; sw1[2] = wv1.z; sw1[3] = wv1.w;
                    sm.hmma.s_sc[sc_lg_ld][sc_off_ld + 0u] = (uint8_t)(sc_u16 & 0xFFu);
                    sm.hmma.s_sc[sc_lg_ld][sc_off_ld + 1u] = (uint8_t)(sc_u16 >> 8);

                    if (ki + 1u < n_ktiles) issue_x(st ^ 1u, ki + 1u);
                    __syncthreads();

                    #pragma unroll
                    for (uint32_t lg = 0u; lg < 4u; ++lg) {
                        const uint32_t sc0 = m5_moe_ue8m0_to_bf16x2(sm.hmma.s_sc[lg][lr0]);
                        const uint32_t sc1 = m5_moe_ue8m0_to_bf16x2(sm.hmma.s_sc[lg][lr1]);
                        #pragma unroll
                        for (uint32_t k16 = 0u; k16 < 2u; ++k16) {
                            const uint32_t hb = lg * 32u + k16 * 16u + t * 2u;
                            const uint32_t u0 = m5_col_e2m1x2_to_bf16x2(sm.hmma.s_w[hb + 0u][b_col]);
                            const uint32_t u1 = m5_col_e2m1x2_to_bf16x2(sm.hmma.s_w[hb + 1u][b_col]);
                            const uint32_t u2 = m5_col_e2m1x2_to_bf16x2(sm.hmma.s_w[hb + 8u][b_col]);
                            const uint32_t u3 = m5_col_e2m1x2_to_bf16x2(sm.hmma.s_w[hb + 9u][b_col]);
                            const uint32_t a0 = m5_moe_mul_bf16x2(m5_moe_prmt_b32(u0, u1, 0x5410u), sc0);
                            const uint32_t a1 = m5_moe_mul_bf16x2(m5_moe_prmt_b32(u0, u1, 0x7632u), sc1);
                            const uint32_t a2 = m5_moe_mul_bf16x2(m5_moe_prmt_b32(u2, u3, 0x5410u), sc0);
                            const uint32_t a3 = m5_moe_mul_bf16x2(m5_moe_prmt_b32(u2, u3, 0x7632u), sc1);
                            const uint32_t c16 = lg * 4u + k16 * 2u + ldm_c16_half;
                            if (use_hi) {
                                uint32_t b0_0, b1_0, b0_1, b1_1;
                                m5_moe_ldmatrix_x4(b0_0, b1_0, b0_1, b1_1,
                                                   &sm.hmma.s_x[st][ldm_tok_x4][m5_moe_swiz_x128(ldm_tok_x4, c16)]);
                                m5_moe_mma_m16n8k16_bf16_f32(d0[0], d1[0], d2[0], d3[0], a0, a1, a2, a3, b0_0, b1_0);
                                if constexpr (N_TILE == 16) {
                                    m5_moe_mma_m16n8k16_bf16_f32(d0[1], d1[1], d2[1], d3[1], a0, a1, a2, a3, b0_1, b1_1);
                                }
                            } else {
                                uint32_t b0_0, b1_0;
                                m5_moe_ldmatrix_x2(b0_0, b1_0,
                                                   &sm.hmma.s_x[st][ldm_tok_x2][m5_moe_swiz_x128(ldm_tok_x2, c16)]);
                                m5_moe_mma_m16n8k16_bf16_f32(d0[0], d1[0], d2[0], d3[0], a0, a1, a2, a3, b0_0, b1_0);
                            }
                        }
                    }
                    __syncthreads();
                }

                #pragma unroll
                for (uint32_t in = 0u; in < N_SUB; ++in) {
                    if (in == 1u && !use_hi) break;
                    const uint32_t ta = in * 8u + t * 2u;
                    const uint32_t tb = ta + 1u;
                    if (ta < cnt) {
                        sm.s_out[ta][lr0] = __float2bfloat16_rn(d0[in]);
                        sm.s_out[ta][lr1] = __float2bfloat16_rn(d2[in]);
                    }
                    if (tb < cnt) {
                        sm.s_out[tb][lr0] = __float2bfloat16_rn(d1[in]);
                        sm.s_out[tb][lr1] = __float2bfloat16_rn(d3[in]);
                    }
                }
                __syncthreads();

                const uint32_t col = tid & 63u;
                const uint32_t gm  = bm0 + col;
                if (gm < latent_dim) {
                    for (uint32_t tok = (tid >> 6); tok < cnt; tok += 2u) {
                        const float val = __bfloat162float(sm.s_out[tok][col]);
                        atomicAdd(&acc_scratch[(uint64_t)s_tok[tok] * latent_dim + gm], val);
                    }
                }
            }
        } else if (w < w0 + w1) {
            /* Bucket 1 (cnt == 2..4): ReLU^2 activation-sparse union bitmask (M_TILE=64). */
            const uint32_t lw        = w - w0;
            const uint32_t local_tid = lw / n_m;
            const uint32_t bm        = lw - local_tid * n_m;
            const uint32_t bm0       = bm << 6;
            const uint32_t tile_id   = g_m5_dedup_b_off[1] + local_tid;

            const uint32_t e_pack  = g_m5_dedup_tile_e[tile_id];
            const uint32_t e       = e_pack & 0x7FFFu;
            const bool     evict_w = ((e_pack & 0x8000u) != 0u);
            const uint32_t cnt     = g_m5_dedup_tile_cnt[tile_id];
            const uint32_t off     = g_m5_dedup_tile_off[tile_id];
            if (cnt > 0u) {
                const uint32_t d0     = bm0 + lane * 2u;
                const bool     v_lane = (d0 < latent_dim);
                const uint64_t l2_pol = m5_moe_l2_policy(evict_w);
                const uint8_t* w_e    = w2_col + (size_t)e * inter_dim * half_d + (v_lane ? (d0 >> 1) : 0u);
                const uint8_t* s_e    = s2_col + (size_t)e * n_blk32 * latent_dim + (v_lane ? d0 : 0u);

                if (cnt == 2u) {
                    float a00, a10, a01, a11;
                    m5_col_sparse_tile_2tok(
                        reinterpret_cast<const uint16_t*>(mid_in + (size_t)(off + 0u) * inter_dim),
                        reinterpret_cast<const uint16_t*>(mid_in + (size_t)(off + 1u) * inter_dim),
                        w_e, s_e, n_blk32, latent_dim, half_d, warp_id, lane, v_lane, l2_pol,
                        a00, a10, a01, a11);
                    reduce_and_add_64(bm0, g_m5_dedup_sorted_tok[off + 0u], a00, a10);
                    __syncthreads();
                    reduce_and_add_64(bm0, g_m5_dedup_sorted_tok[off + 1u], a01, a11);
                } else {
                    float a0_0, a1_0, a0_1, a1_1, a0_2, a1_2, a0_3, a1_3;
                    m5_col_sparse_tile_34tok(
                        mid_in + (size_t)off * inter_dim, cnt, inter_dim,
                        w_e, s_e, n_blk32, latent_dim, half_d, warp_id, lane, v_lane, l2_pol,
                        a0_0, a1_0, a0_1, a1_1, a0_2, a1_2, a0_3, a1_3);
                    reduce_and_add_64(bm0, g_m5_dedup_sorted_tok[off + 0u], a0_0, a1_0);
                    __syncthreads();
                    reduce_and_add_64(bm0, g_m5_dedup_sorted_tok[off + 1u], a0_1, a1_1);
                    __syncthreads();
                    reduce_and_add_64(bm0, g_m5_dedup_sorted_tok[off + 2u], a0_2, a1_2);
                    if (cnt == 4u) {
                        __syncthreads();
                        reduce_and_add_64(bm0, g_m5_dedup_sorted_tok[off + 3u], a0_3, a1_3);
                    }
                }
            }
        } else {
            /* Bucket 2 (cnt == 1): ReLU^2 activation-sparse singleton (M_TILE=64). */
            const uint32_t lw        = w - (w0 + w1);
            const uint32_t local_tid = lw / n_m;
            const uint32_t bm        = lw - local_tid * n_m;
            const uint32_t bm0       = bm << 6;
            const uint32_t tile_id   = g_m5_dedup_b_off[2] + local_tid;

            const uint32_t e_pack  = g_m5_dedup_tile_e[tile_id];
            const uint32_t e       = e_pack & 0x7FFFu;
            const bool     evict_w = ((e_pack & 0x8000u) != 0u);
            const uint32_t off     = g_m5_dedup_tile_off[tile_id];
            const uint32_t d0      = bm0 + lane * 2u;
            const bool     v_lane  = (d0 < latent_dim);
            const uint64_t l2_pol  = m5_moe_l2_policy(evict_w);
            const uint8_t* w_e     = w2_col + (size_t)e * inter_dim * half_d + (v_lane ? (d0 >> 1) : 0u);
            const uint8_t* s_e     = s2_col + (size_t)e * n_blk32 * latent_dim + (v_lane ? d0 : 0u);

            float a0, a1;
            m5_col_sparse_tile_1tok(
                reinterpret_cast<const uint16_t*>(mid_in + (size_t)off * inter_dim),
                w_e, s_e, n_blk32, latent_dim, half_d, warp_id, lane, v_lane, l2_pol, a0, a1);
            reduce_and_add_64(bm0, g_m5_dedup_sorted_tok[off], a0, a1);
        }

        __syncthreads();
        if (tid == 0u) s_next_w = atomicAdd(&g_m5_dedup_work_ctr[1], 1u);
        __syncthreads();
        w = s_next_w;
    }
    m5_pdl_launch_dependents();
}

__device__ __forceinline__ void m5_col_accum_e2m1x4(
    float a, uint32_t w16,
    float& g0, float& g1, float& g2, float& g3)
{
    uint32_t u0, u1;
    asm("{\n\t"
        ".reg .b8 b0, b1, b2, b3;\n\t"
        "mov.b32 {b0, b1, b2, b3}, %2;\n\t"
        "cvt.rn.bf16x2.e2m1x2 %0, b0;\n\t"
        "cvt.rn.bf16x2.e2m1x2 %1, b1;\n\t"
        "}"
        : "=r"(u0), "=r"(u1) : "r"(w16));
    g0 = fmaf(a, bf16x2_lo_f32(u0), g0); g1 = fmaf(a, bf16x2_hi_f32(u0), g1);
    g2 = fmaf(a, bf16x2_lo_f32(u1), g2); g3 = fmaf(a, bf16x2_hi_f32(u1), g3);
}

__device__ __forceinline__ void m5_col_accum_e2m1x4_2tok(
    float a0, float a1, uint32_t w16,
    float& g00, float& g01, float& g02, float& g03,
    float& g10, float& g11, float& g12, float& g13)
{
    uint32_t u0, u1;
    asm("{\n\t"
        ".reg .b8 b0, b1, b2, b3;\n\t"
        "mov.b32 {b0, b1, b2, b3}, %2;\n\t"
        "cvt.rn.bf16x2.e2m1x2 %0, b0;\n\t"
        "cvt.rn.bf16x2.e2m1x2 %1, b1;\n\t"
        "}"
        : "=r"(u0), "=r"(u1) : "r"(w16));
    const float w0 = bf16x2_lo_f32(u0), w1 = bf16x2_hi_f32(u0);
    const float w2 = bf16x2_lo_f32(u1), w3 = bf16x2_hi_f32(u1);
    g00 = fmaf(a0, w0, g00); g01 = fmaf(a0, w1, g01); g02 = fmaf(a0, w2, g02); g03 = fmaf(a0, w3, g03);
    g10 = fmaf(a1, w0, g10); g11 = fmaf(a1, w1, g11); g12 = fmaf(a1, w2, g12); g13 = fmaf(a1, w3, g13);
}

/* 4x-ILP D_TILE=128 (64B LDG.U16 + 128B LDG.U32 scales, 6 tiles/expert -> high occupancy + 2x wider loads!) */
__device__ __forceinline__ void m5_col_sparse_tile_128_1tok(
    const uint16_t* __restrict__ mid_0,
    const uint8_t* __restrict__ w_e,
    const uint8_t* __restrict__ s_e,
    uint32_t n_blk32, uint32_t latent_dim, uint32_t half_d,
    uint32_t warp_id, uint32_t lane, uint64_t l2_pol,
    float& acc0, float& acc1, float& acc2, float& acc3)
{
    acc0 = 0.0f; acc1 = 0.0f; acc2 = 0.0f; acc3 = 0.0f;
    for (uint32_t kg = warp_id; kg < n_blk32; kg += 4u) {
        const uint16_t raw  = m5_col_pdl_ld_u16(mid_0 + (kg << 5) + lane);
        uint32_t       mask = __ballot_sync(0xffffffffu, (raw & 0x7FFFu) != 0u);
        if (mask == 0u) continue;

        const uint32_t sc     = m5_col_ld_evict_u32(s_e + (size_t)kg * latent_dim, l2_pol);
        const float    a_lane = __bfloat162float(__ushort_as_bfloat16(raw));
        const uint8_t* w_kg   = w_e + (size_t)(kg << 5) * half_d;

        float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
        while (mask) {
            if (__popc(mask) >= 4) {
                const uint32_t b0 = (uint32_t)__ffs(mask) - 1u; mask &= mask - 1u;
                const uint32_t b1 = (uint32_t)__ffs(mask) - 1u; mask &= mask - 1u;
                const uint32_t b2 = (uint32_t)__ffs(mask) - 1u; mask &= mask - 1u;
                const uint32_t b3 = (uint32_t)__ffs(mask) - 1u; mask &= mask - 1u;
                const uint32_t w0 = m5_col_ld_evict_u16(w_kg + (size_t)b0 * half_d, l2_pol);
                const uint32_t w1 = m5_col_ld_evict_u16(w_kg + (size_t)b1 * half_d, l2_pol);
                const uint32_t w2 = m5_col_ld_evict_u16(w_kg + (size_t)b2 * half_d, l2_pol);
                const uint32_t w3 = m5_col_ld_evict_u16(w_kg + (size_t)b3 * half_d, l2_pol);
                const float a0 = __shfl_sync(0xffffffffu, a_lane, (int)b0);
                const float a1 = __shfl_sync(0xffffffffu, a_lane, (int)b1);
                const float a2 = __shfl_sync(0xffffffffu, a_lane, (int)b2);
                const float a3 = __shfl_sync(0xffffffffu, a_lane, (int)b3);
                m5_col_accum_e2m1x4(a0, w0, g0, g1, g2, g3);
                m5_col_accum_e2m1x4(a1, w1, g0, g1, g2, g3);
                m5_col_accum_e2m1x4(a2, w2, g0, g1, g2, g3);
                m5_col_accum_e2m1x4(a3, w3, g0, g1, g2, g3);
            } else {
                const uint32_t b0 = (uint32_t)__ffs(mask) - 1u; mask &= mask - 1u;
                const uint32_t w0 = m5_col_ld_evict_u16(w_kg + (size_t)b0 * half_d, l2_pol);
                const float a0 = __shfl_sync(0xffffffffu, a_lane, (int)b0);
                m5_col_accum_e2m1x4(a0, w0, g0, g1, g2, g3);
            }
        }
        acc0 = fmaf(g0, ue8m0_to_f32((uint8_t)(sc        & 0xFFu)), acc0);
        acc1 = fmaf(g1, ue8m0_to_f32((uint8_t)((sc >>  8) & 0xFFu)), acc1);
        acc2 = fmaf(g2, ue8m0_to_f32((uint8_t)((sc >> 16) & 0xFFu)), acc2);
        acc3 = fmaf(g3, ue8m0_to_f32((uint8_t)(sc >> 24)),           acc3);
    }
}

__device__ __forceinline__ void m5_col_sparse_tile_128_2tok(
    const uint16_t* __restrict__ mid_0,
    const uint16_t* __restrict__ mid_1,
    const uint8_t* __restrict__ w_e,
    const uint8_t* __restrict__ s_e,
    uint32_t n_blk32, uint32_t latent_dim, uint32_t half_d,
    uint32_t warp_id, uint32_t lane, uint64_t l2_pol,
    float& a00, float& a01, float& a02, float& a03,
    float& a10, float& a11, float& a12, float& a13)
{
    a00 = 0.0f; a01 = 0.0f; a02 = 0.0f; a03 = 0.0f;
    a10 = 0.0f; a11 = 0.0f; a12 = 0.0f; a13 = 0.0f;
    for (uint32_t kg = warp_id; kg < n_blk32; kg += 4u) {
        const uint16_t raw0 = m5_col_pdl_ld_u16(mid_0 + (kg << 5) + lane);
        const uint16_t raw1 = m5_col_pdl_ld_u16(mid_1 + (kg << 5) + lane);
        uint32_t       mask = __ballot_sync(0xffffffffu, ((raw0 | raw1) & 0x7FFFu) != 0u);
        if (mask == 0u) continue;

        const uint32_t sc      = m5_col_ld_evict_u32(s_e + (size_t)kg * latent_dim, l2_pol);
        const float    a0_lane = __bfloat162float(__ushort_as_bfloat16(raw0));
        const float    a1_lane = __bfloat162float(__ushort_as_bfloat16(raw1));
        const uint8_t* w_kg    = w_e + (size_t)(kg << 5) * half_d;

        float g00 = 0.0f, g01 = 0.0f, g02 = 0.0f, g03 = 0.0f;
        float g10 = 0.0f, g11 = 0.0f, g12 = 0.0f, g13 = 0.0f;
        while (mask) {
            if (__popc(mask) >= 4) {
                const uint32_t b0 = (uint32_t)__ffs(mask) - 1u; mask &= mask - 1u;
                const uint32_t b1 = (uint32_t)__ffs(mask) - 1u; mask &= mask - 1u;
                const uint32_t b2 = (uint32_t)__ffs(mask) - 1u; mask &= mask - 1u;
                const uint32_t b3 = (uint32_t)__ffs(mask) - 1u; mask &= mask - 1u;
                const uint32_t w0 = m5_col_ld_evict_u16(w_kg + (size_t)b0 * half_d, l2_pol);
                const uint32_t w1 = m5_col_ld_evict_u16(w_kg + (size_t)b1 * half_d, l2_pol);
                const uint32_t w2 = m5_col_ld_evict_u16(w_kg + (size_t)b2 * half_d, l2_pol);
                const uint32_t w3 = m5_col_ld_evict_u16(w_kg + (size_t)b3 * half_d, l2_pol);
                m5_col_accum_e2m1x4_2tok(__shfl_sync(0xffffffffu, a0_lane, (int)b0),
                                         __shfl_sync(0xffffffffu, a1_lane, (int)b0),
                                         w0, g00, g01, g02, g03, g10, g11, g12, g13);
                m5_col_accum_e2m1x4_2tok(__shfl_sync(0xffffffffu, a0_lane, (int)b1),
                                         __shfl_sync(0xffffffffu, a1_lane, (int)b1),
                                         w1, g00, g01, g02, g03, g10, g11, g12, g13);
                m5_col_accum_e2m1x4_2tok(__shfl_sync(0xffffffffu, a0_lane, (int)b2),
                                         __shfl_sync(0xffffffffu, a1_lane, (int)b2),
                                         w2, g00, g01, g02, g03, g10, g11, g12, g13);
                m5_col_accum_e2m1x4_2tok(__shfl_sync(0xffffffffu, a0_lane, (int)b3),
                                         __shfl_sync(0xffffffffu, a1_lane, (int)b3),
                                         w3, g00, g01, g02, g03, g10, g11, g12, g13);
            } else {
                const uint32_t b0 = (uint32_t)__ffs(mask) - 1u; mask &= mask - 1u;
                const uint32_t w0 = m5_col_ld_evict_u16(w_kg + (size_t)b0 * half_d, l2_pol);
                m5_col_accum_e2m1x4_2tok(__shfl_sync(0xffffffffu, a0_lane, (int)b0),
                                         __shfl_sync(0xffffffffu, a1_lane, (int)b0),
                                         w0, g00, g01, g02, g03, g10, g11, g12, g13);
            }
        }
        const float s0 = ue8m0_to_f32((uint8_t)(sc        & 0xFFu));
        const float s1 = ue8m0_to_f32((uint8_t)((sc >>  8) & 0xFFu));
        const float s2 = ue8m0_to_f32((uint8_t)((sc >> 16) & 0xFFu));
        const float s3 = ue8m0_to_f32((uint8_t)(sc >> 24));
        a00 = fmaf(g00, s0, a00); a01 = fmaf(g01, s1, a01); a02 = fmaf(g02, s2, a02); a03 = fmaf(g03, s3, a03);
        a10 = fmaf(g10, s0, a10); a11 = fmaf(g11, s1, a11); a12 = fmaf(g12, s2, a12); a13 = fmaf(g13, s3, a13);
    }
}

__device__ __forceinline__ void m5_col_accum_e2m1x8_2tok(
    float a0, float a1, uint32_t w32,
    float& g00, float& g01, float& g02, float& g03,
    float& g04, float& g05, float& g06, float& g07,
    float& g10, float& g11, float& g12, float& g13,
    float& g14, float& g15, float& g16, float& g17)
{
    uint32_t u0, u1, u2, u3;
    asm("{\n\t"
        ".reg .b8 b0, b1, b2, b3;\n\t"
        "mov.b32 {b0, b1, b2, b3}, %4;\n\t"
        "cvt.rn.bf16x2.e2m1x2 %0, b0;\n\t"
        "cvt.rn.bf16x2.e2m1x2 %1, b1;\n\t"
        "cvt.rn.bf16x2.e2m1x2 %2, b2;\n\t"
        "cvt.rn.bf16x2.e2m1x2 %3, b3;\n\t"
        "}"
        : "=r"(u0), "=r"(u1), "=r"(u2), "=r"(u3) : "r"(w32));
    {
        const float w0 = bf16x2_lo_f32(u0), w1 = bf16x2_hi_f32(u0);
        g00 = fmaf(a0, w0, g00); g01 = fmaf(a0, w1, g01);
        g10 = fmaf(a1, w0, g10); g11 = fmaf(a1, w1, g11);
    }
    {
        const float w2 = bf16x2_lo_f32(u1), w3 = bf16x2_hi_f32(u1);
        g02 = fmaf(a0, w2, g02); g03 = fmaf(a0, w3, g03);
        g12 = fmaf(a1, w2, g12); g13 = fmaf(a1, w3, g13);
    }
    {
        const float w4 = bf16x2_lo_f32(u2), w5 = bf16x2_hi_f32(u2);
        g04 = fmaf(a0, w4, g04); g05 = fmaf(a0, w5, g05);
        g14 = fmaf(a1, w4, g14); g15 = fmaf(a1, w5, g15);
    }
    {
        const float w6 = bf16x2_lo_f32(u3), w7 = bf16x2_hi_f32(u3);
        g06 = fmaf(a0, w6, g06); g07 = fmaf(a0, w7, g07);
        g16 = fmaf(a1, w6, g16); g17 = fmaf(a1, w7, g17);
    }
}

__device__ __forceinline__ void m5_col_sparse_tile_256_1tok(
    const uint16_t* __restrict__ mid_0,
    const uint8_t* __restrict__ w_e,
    const uint8_t* __restrict__ s_e,
    uint32_t n_blk32, uint32_t latent_dim, uint32_t half_d,
    uint32_t warp_id, uint32_t lane, uint64_t l2_pol,
    float& acc0, float& acc1, float& acc2, float& acc3,
    float& acc4, float& acc5, float& acc6, float& acc7)
{
    acc0 = 0.0f; acc1 = 0.0f; acc2 = 0.0f; acc3 = 0.0f;
    acc4 = 0.0f; acc5 = 0.0f; acc6 = 0.0f; acc7 = 0.0f;
    for (uint32_t kg = warp_id; kg < n_blk32; kg += 4u) {
        const uint16_t raw  = m5_col_pdl_ld_u16(mid_0 + (kg << 5) + lane);
        uint32_t       mask = __ballot_sync(0xffffffffu, (raw & 0x7FFFu) != 0u);
        if (mask == 0u) continue;

        const uint2    sc     = m5_col_ld_evict_u64(s_e + (size_t)kg * latent_dim, l2_pol);
        const float    a_lane = __bfloat162float(__ushort_as_bfloat16(raw));
        const uint8_t* w_kg   = w_e + (size_t)(kg << 5) * half_d;

        float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
        float g4 = 0.0f, g5 = 0.0f, g6 = 0.0f, g7 = 0.0f;
        while (mask) {
            if (__popc(mask) >= 4) {
                const uint32_t b0 = (uint32_t)__ffs(mask) - 1u; mask &= mask - 1u;
                const uint32_t b1 = (uint32_t)__ffs(mask) - 1u; mask &= mask - 1u;
                const uint32_t b2 = (uint32_t)__ffs(mask) - 1u; mask &= mask - 1u;
                const uint32_t b3 = (uint32_t)__ffs(mask) - 1u; mask &= mask - 1u;
                const uint32_t w0 = m5_col_ld_evict_u32(w_kg + (size_t)b0 * half_d, l2_pol);
                const uint32_t w1 = m5_col_ld_evict_u32(w_kg + (size_t)b1 * half_d, l2_pol);
                const uint32_t w2 = m5_col_ld_evict_u32(w_kg + (size_t)b2 * half_d, l2_pol);
                const uint32_t w3 = m5_col_ld_evict_u32(w_kg + (size_t)b3 * half_d, l2_pol);
                m5_col_accum_e2m1x8(__shfl_sync(0xffffffffu, a_lane, (int)b0), w0, g0, g1, g2, g3, g4, g5, g6, g7);
                m5_col_accum_e2m1x8(__shfl_sync(0xffffffffu, a_lane, (int)b1), w1, g0, g1, g2, g3, g4, g5, g6, g7);
                m5_col_accum_e2m1x8(__shfl_sync(0xffffffffu, a_lane, (int)b2), w2, g0, g1, g2, g3, g4, g5, g6, g7);
                m5_col_accum_e2m1x8(__shfl_sync(0xffffffffu, a_lane, (int)b3), w3, g0, g1, g2, g3, g4, g5, g6, g7);
            } else {
                const uint32_t b0 = (uint32_t)__ffs(mask) - 1u; mask &= mask - 1u;
                const uint32_t w0 = m5_col_ld_evict_u32(w_kg + (size_t)b0 * half_d, l2_pol);
                m5_col_accum_e2m1x8(__shfl_sync(0xffffffffu, a_lane, (int)b0), w0, g0, g1, g2, g3, g4, g5, g6, g7);
            }
        }
        acc0 = fmaf(g0, ue8m0_to_f32((uint8_t)(sc.x        & 0xFFu)), acc0);
        acc1 = fmaf(g1, ue8m0_to_f32((uint8_t)((sc.x >>  8) & 0xFFu)), acc1);
        acc2 = fmaf(g2, ue8m0_to_f32((uint8_t)((sc.x >> 16) & 0xFFu)), acc2);
        acc3 = fmaf(g3, ue8m0_to_f32((uint8_t)(sc.x >> 24)),           acc3);
        acc4 = fmaf(g4, ue8m0_to_f32((uint8_t)(sc.y        & 0xFFu)), acc4);
        acc5 = fmaf(g5, ue8m0_to_f32((uint8_t)((sc.y >>  8) & 0xFFu)), acc5);
        acc6 = fmaf(g6, ue8m0_to_f32((uint8_t)((sc.y >> 16) & 0xFFu)), acc6);
        acc7 = fmaf(g7, ue8m0_to_f32((uint8_t)(sc.y >> 24)),           acc7);
    }
}

__device__ __forceinline__ void m5_col_sparse_tile_256_2tok(
    const uint16_t* __restrict__ mid_0,
    const uint16_t* __restrict__ mid_1,
    const uint8_t* __restrict__ w_e,
    const uint8_t* __restrict__ s_e,
    uint32_t n_blk32, uint32_t latent_dim, uint32_t half_d,
    uint32_t warp_id, uint32_t lane, uint64_t l2_pol,
    float& a00, float& a01, float& a02, float& a03,
    float& a04, float& a05, float& a06, float& a07,
    float& a10, float& a11, float& a12, float& a13,
    float& a14, float& a15, float& a16, float& a17)
{
    a00 = 0.0f; a01 = 0.0f; a02 = 0.0f; a03 = 0.0f;
    a04 = 0.0f; a05 = 0.0f; a06 = 0.0f; a07 = 0.0f;
    a10 = 0.0f; a11 = 0.0f; a12 = 0.0f; a13 = 0.0f;
    a14 = 0.0f; a15 = 0.0f; a16 = 0.0f; a17 = 0.0f;
    for (uint32_t kg = warp_id; kg < n_blk32; kg += 4u) {
        const uint16_t raw0 = m5_col_pdl_ld_u16(mid_0 + (kg << 5) + lane);
        const uint16_t raw1 = m5_col_pdl_ld_u16(mid_1 + (kg << 5) + lane);
        uint32_t       mask = __ballot_sync(0xffffffffu, ((raw0 | raw1) & 0x7FFFu) != 0u);
        if (mask == 0u) continue;

        const uint2    sc      = m5_col_ld_evict_u64(s_e + (size_t)kg * latent_dim, l2_pol);
        const float    a0_lane = __bfloat162float(__ushort_as_bfloat16(raw0));
        const float    a1_lane = __bfloat162float(__ushort_as_bfloat16(raw1));
        const uint8_t* w_kg    = w_e + (size_t)(kg << 5) * half_d;

        float g00 = 0.0f, g01 = 0.0f, g02 = 0.0f, g03 = 0.0f;
        float g04 = 0.0f, g05 = 0.0f, g06 = 0.0f, g07 = 0.0f;
        float g10 = 0.0f, g11 = 0.0f, g12 = 0.0f, g13 = 0.0f;
        float g14 = 0.0f, g15 = 0.0f, g16 = 0.0f, g17 = 0.0f;
        while (mask) {
            if (__popc(mask) >= 4) {
                const uint32_t b0 = (uint32_t)__ffs(mask) - 1u; mask &= mask - 1u;
                const uint32_t b1 = (uint32_t)__ffs(mask) - 1u; mask &= mask - 1u;
                const uint32_t b2 = (uint32_t)__ffs(mask) - 1u; mask &= mask - 1u;
                const uint32_t b3 = (uint32_t)__ffs(mask) - 1u; mask &= mask - 1u;
                const uint32_t w0 = m5_col_ld_evict_u32(w_kg + (size_t)b0 * half_d, l2_pol);
                const uint32_t w1 = m5_col_ld_evict_u32(w_kg + (size_t)b1 * half_d, l2_pol);
                const uint32_t w2 = m5_col_ld_evict_u32(w_kg + (size_t)b2 * half_d, l2_pol);
                const uint32_t w3 = m5_col_ld_evict_u32(w_kg + (size_t)b3 * half_d, l2_pol);
                m5_col_accum_e2m1x8_2tok(__shfl_sync(0xffffffffu, a0_lane, (int)b0),
                                         __shfl_sync(0xffffffffu, a1_lane, (int)b0),
                                         w0, g00, g01, g02, g03, g04, g05, g06, g07,
                                         g10, g11, g12, g13, g14, g15, g16, g17);
                m5_col_accum_e2m1x8_2tok(__shfl_sync(0xffffffffu, a0_lane, (int)b1),
                                         __shfl_sync(0xffffffffu, a1_lane, (int)b1),
                                         w1, g00, g01, g02, g03, g04, g05, g06, g07,
                                         g10, g11, g12, g13, g14, g15, g16, g17);
                m5_col_accum_e2m1x8_2tok(__shfl_sync(0xffffffffu, a0_lane, (int)b2),
                                         __shfl_sync(0xffffffffu, a1_lane, (int)b2),
                                         w2, g00, g01, g02, g03, g04, g05, g06, g07,
                                         g10, g11, g12, g13, g14, g15, g16, g17);
                m5_col_accum_e2m1x8_2tok(__shfl_sync(0xffffffffu, a0_lane, (int)b3),
                                         __shfl_sync(0xffffffffu, a1_lane, (int)b3),
                                         w3, g00, g01, g02, g03, g04, g05, g06, g07,
                                         g10, g11, g12, g13, g14, g15, g16, g17);
            } else {
                const uint32_t b0 = (uint32_t)__ffs(mask) - 1u; mask &= mask - 1u;
                const uint32_t w0 = m5_col_ld_evict_u32(w_kg + (size_t)b0 * half_d, l2_pol);
                m5_col_accum_e2m1x8_2tok(__shfl_sync(0xffffffffu, a0_lane, (int)b0),
                                         __shfl_sync(0xffffffffu, a1_lane, (int)b0),
                                         w0, g00, g01, g02, g03, g04, g05, g06, g07,
                                         g10, g11, g12, g13, g14, g15, g16, g17);
            }
        }
        const float s0 = ue8m0_to_f32((uint8_t)(sc.x        & 0xFFu));
        const float s1 = ue8m0_to_f32((uint8_t)((sc.x >>  8) & 0xFFu));
        const float s2 = ue8m0_to_f32((uint8_t)((sc.x >> 16) & 0xFFu));
        const float s3 = ue8m0_to_f32((uint8_t)(sc.x >> 24));
        const float s4 = ue8m0_to_f32((uint8_t)(sc.y        & 0xFFu));
        const float s5 = ue8m0_to_f32((uint8_t)((sc.y >>  8) & 0xFFu));
        const float s6 = ue8m0_to_f32((uint8_t)((sc.y >> 16) & 0xFFu));
        const float s7 = ue8m0_to_f32((uint8_t)(sc.y >> 24));
        a00 = fmaf(g00, s0, a00); a01 = fmaf(g01, s1, a01);
        a02 = fmaf(g02, s2, a02); a03 = fmaf(g03, s3, a03);
        a04 = fmaf(g04, s4, a04); a05 = fmaf(g05, s5, a05);
        a06 = fmaf(g06, s6, a06); a07 = fmaf(g07, s7, a07);
        a10 = fmaf(g10, s0, a10); a11 = fmaf(g11, s1, a11);
        a12 = fmaf(g12, s2, a12); a13 = fmaf(g13, s3, a13);
        a14 = fmaf(g14, s4, a14); a15 = fmaf(g15, s5, a15);
        a16 = fmaf(g16, s6, a16); a17 = fmaf(g17, s7, a17);
    }
}

__device__ __forceinline__ void m5_col_sparse_tile_128_34tok(
    const __nv_bfloat16* __restrict__ mid_base,
    uint32_t cnt, uint32_t inter_dim,
    const uint8_t* __restrict__ w_e,
    const uint8_t* __restrict__ s_e,
    uint32_t n_blk32, uint32_t latent_dim, uint32_t half_d,
    uint32_t warp_id, uint32_t lane, uint64_t l2_pol,
    float& a0_0, float& a1_0, float& a2_0, float& a3_0,
    float& a0_1, float& a1_1, float& a2_1, float& a3_1,
    float& a0_2, float& a1_2, float& a2_2, float& a3_2,
    float& a0_3, float& a1_3, float& a2_3, float& a3_3)
{
    a0_0 = 0.0f; a1_0 = 0.0f; a2_0 = 0.0f; a3_0 = 0.0f;
    a0_1 = 0.0f; a1_1 = 0.0f; a2_1 = 0.0f; a3_1 = 0.0f;
    a0_2 = 0.0f; a1_2 = 0.0f; a2_2 = 0.0f; a3_2 = 0.0f;
    a0_3 = 0.0f; a1_3 = 0.0f; a2_3 = 0.0f; a3_3 = 0.0f;

    const uint16_t* m0 = reinterpret_cast<const uint16_t*>(mid_base + (size_t)0u * inter_dim);
    const uint16_t* m1 = reinterpret_cast<const uint16_t*>(mid_base + (size_t)1u * inter_dim);
    const uint16_t* m2 = reinterpret_cast<const uint16_t*>(mid_base + (size_t)2u * inter_dim);
    const uint16_t* m3 = (cnt == 4u) ? reinterpret_cast<const uint16_t*>(mid_base + (size_t)3u * inter_dim) : m2;

    for (uint32_t kg = warp_id; kg < n_blk32; kg += 4u) {
        const uint32_t k_off = (kg << 5) + lane;
        const uint16_t r0 = m5_col_pdl_ld_u16(m0 + k_off);
        const uint16_t r1 = m5_col_pdl_ld_u16(m1 + k_off);
        const uint16_t r2 = m5_col_pdl_ld_u16(m2 + k_off);
        const uint16_t r3 = (cnt == 4u) ? m5_col_pdl_ld_u16(m3 + k_off) : 0u;
        uint32_t mask = __ballot_sync(0xffffffffu, ((r0 | r1 | r2 | r3) & 0x7FFFu) != 0u);
        if (mask == 0u) continue;

        const uint32_t sc   = m5_col_ld_evict_u32(s_e + (size_t)kg * latent_dim, l2_pol);
        const float    a0_l = __bfloat162float(__ushort_as_bfloat16(r0));
        const float    a1_l = __bfloat162float(__ushort_as_bfloat16(r1));
        const float    a2_l = __bfloat162float(__ushort_as_bfloat16(r2));
        const float    a3_l = (cnt == 4u) ? __bfloat162float(__ushort_as_bfloat16(r3)) : 0.0f;
        const uint8_t* w_kg = w_e + (size_t)(kg << 5) * half_d;

        float g0_0 = 0.0f, g1_0 = 0.0f, g2_0 = 0.0f, g3_0 = 0.0f;
        float g0_1 = 0.0f, g1_1 = 0.0f, g2_1 = 0.0f, g3_1 = 0.0f;
        float g0_2 = 0.0f, g1_2 = 0.0f, g2_2 = 0.0f, g3_2 = 0.0f;
        float g0_3 = 0.0f, g1_3 = 0.0f, g2_3 = 0.0f, g3_3 = 0.0f;
        while (mask) {
            if (__popc(mask) >= 2) {
                const uint32_t b0  = (uint32_t)__ffs(mask) - 1u; mask &= mask - 1u;
                const uint32_t b1  = (uint32_t)__ffs(mask) - 1u; mask &= mask - 1u;
                const uint32_t wa  = m5_col_ld_evict_u16(w_kg + (size_t)b0 * half_d, l2_pol);
                const uint32_t wb  = m5_col_ld_evict_u16(w_kg + (size_t)b1 * half_d, l2_pol);
                {
                    const uint32_t u0  = m5_col_e2m1x2_to_bf16x2(wa & 0xFFu);
                    const uint32_t u1  = m5_col_e2m1x2_to_bf16x2(wa >> 8);
                    const float wl0 = bf16x2_lo_f32(u0), wh0 = bf16x2_hi_f32(u0);
                    const float wl1 = bf16x2_lo_f32(u1), wh1 = bf16x2_hi_f32(u1);
                    const float x0 = __shfl_sync(0xffffffffu, a0_l, (int)b0);
                    const float x1 = __shfl_sync(0xffffffffu, a1_l, (int)b0);
                    const float x2 = __shfl_sync(0xffffffffu, a2_l, (int)b0);
                    g0_0 = fmaf(x0, wl0, g0_0); g1_0 = fmaf(x0, wh0, g1_0); g2_0 = fmaf(x0, wl1, g2_0); g3_0 = fmaf(x0, wh1, g3_0);
                    g0_1 = fmaf(x1, wl0, g0_1); g1_1 = fmaf(x1, wh0, g1_1); g2_1 = fmaf(x1, wl1, g2_1); g3_1 = fmaf(x1, wh1, g3_1);
                    g0_2 = fmaf(x2, wl0, g0_2); g1_2 = fmaf(x2, wh0, g1_2); g2_2 = fmaf(x2, wl1, g2_2); g3_2 = fmaf(x2, wh1, g3_2);
                    if (cnt == 4u) {
                        const float x3 = __shfl_sync(0xffffffffu, a3_l, (int)b0);
                        g0_3 = fmaf(x3, wl0, g0_3); g1_3 = fmaf(x3, wh0, g1_3); g2_3 = fmaf(x3, wl1, g2_3); g3_3 = fmaf(x3, wh1, g3_3);
                    }
                }
                {
                    const uint32_t u0  = m5_col_e2m1x2_to_bf16x2(wb & 0xFFu);
                    const uint32_t u1  = m5_col_e2m1x2_to_bf16x2(wb >> 8);
                    const float wl0 = bf16x2_lo_f32(u0), wh0 = bf16x2_hi_f32(u0);
                    const float wl1 = bf16x2_lo_f32(u1), wh1 = bf16x2_hi_f32(u1);
                    const float x0 = __shfl_sync(0xffffffffu, a0_l, (int)b1);
                    const float x1 = __shfl_sync(0xffffffffu, a1_l, (int)b1);
                    const float x2 = __shfl_sync(0xffffffffu, a2_l, (int)b1);
                    g0_0 = fmaf(x0, wl0, g0_0); g1_0 = fmaf(x0, wh0, g1_0); g2_0 = fmaf(x0, wl1, g2_0); g3_0 = fmaf(x0, wh1, g3_0);
                    g0_1 = fmaf(x1, wl0, g0_1); g1_1 = fmaf(x1, wh0, g1_1); g2_1 = fmaf(x1, wl1, g2_1); g3_1 = fmaf(x1, wh1, g3_1);
                    g0_2 = fmaf(x2, wl0, g0_2); g1_2 = fmaf(x2, wh0, g1_2); g2_2 = fmaf(x2, wl1, g2_2); g3_2 = fmaf(x2, wh1, g3_2);
                    if (cnt == 4u) {
                        const float x3 = __shfl_sync(0xffffffffu, a3_l, (int)b1);
                        g0_3 = fmaf(x3, wl0, g0_3); g1_3 = fmaf(x3, wh0, g1_3); g2_3 = fmaf(x3, wl1, g2_3); g3_3 = fmaf(x3, wh1, g3_3);
                    }
                }
            } else {
                const uint32_t b0 = (uint32_t)__ffs(mask) - 1u; mask &= mask - 1u;
                const uint32_t w16 = m5_col_ld_evict_u16(w_kg + (size_t)b0 * half_d, l2_pol);
                const uint32_t u0  = m5_col_e2m1x2_to_bf16x2(w16 & 0xFFu);
                const uint32_t u1  = m5_col_e2m1x2_to_bf16x2(w16 >> 8);
                const float wl0 = bf16x2_lo_f32(u0), wh0 = bf16x2_hi_f32(u0);
                const float wl1 = bf16x2_lo_f32(u1), wh1 = bf16x2_hi_f32(u1);
                const float x0 = __shfl_sync(0xffffffffu, a0_l, (int)b0);
                const float x1 = __shfl_sync(0xffffffffu, a1_l, (int)b0);
                const float x2 = __shfl_sync(0xffffffffu, a2_l, (int)b0);
                g0_0 = fmaf(x0, wl0, g0_0); g1_0 = fmaf(x0, wh0, g1_0); g2_0 = fmaf(x0, wl1, g2_0); g3_0 = fmaf(x0, wh1, g3_0);
                g0_1 = fmaf(x1, wl0, g0_1); g1_1 = fmaf(x1, wh0, g1_1); g2_1 = fmaf(x1, wl1, g2_1); g3_1 = fmaf(x1, wh1, g3_1);
                g0_2 = fmaf(x2, wl0, g0_2); g1_2 = fmaf(x2, wh0, g1_2); g2_2 = fmaf(x2, wl1, g2_2); g3_2 = fmaf(x2, wh1, g3_2);
                if (cnt == 4u) {
                    const float x3 = __shfl_sync(0xffffffffu, a3_l, (int)b0);
                    g0_3 = fmaf(x3, wl0, g0_3); g1_3 = fmaf(x3, wh0, g1_3); g2_3 = fmaf(x3, wl1, g2_3); g3_3 = fmaf(x3, wh1, g3_3);
                }
            }
        }
        const float s0 = ue8m0_to_f32((uint8_t)(sc        & 0xFFu));
        const float s1 = ue8m0_to_f32((uint8_t)((sc >>  8) & 0xFFu));
        const float s2 = ue8m0_to_f32((uint8_t)((sc >> 16) & 0xFFu));
        const float s3 = ue8m0_to_f32((uint8_t)(sc >> 24));
        a0_0 = fmaf(g0_0, s0, a0_0); a1_0 = fmaf(g1_0, s1, a1_0); a2_0 = fmaf(g2_0, s2, a2_0); a3_0 = fmaf(g3_0, s3, a3_0);
        a0_1 = fmaf(g0_1, s0, a0_1); a1_1 = fmaf(g1_1, s1, a1_1); a2_1 = fmaf(g2_1, s2, a2_1); a3_1 = fmaf(g3_1, s3, a3_1);
        a0_2 = fmaf(g0_2, s0, a0_2); a1_2 = fmaf(g1_2, s1, a1_2); a2_2 = fmaf(g2_2, s2, a2_2); a3_2 = fmaf(g3_2, s3, a3_2);
        if (cnt == 4u) {
            a0_3 = fmaf(g0_3, s0, a0_3); a1_3 = fmaf(g1_3, s1, a1_3); a2_3 = fmaf(g2_3, s2, a2_3); a3_3 = fmaf(g3_3, s3, a3_3);
        }
    }
}

/* Wave 23C: Wide-Tile D_TILE=256 (128B full-cache-line LDG.U32 + 256B LDG.U64 scales) Persistent
 * 3-Bucket MXFP4 Down-Proj on w2_col / s2_col for T=2..4 (HAS_HMMA=false) & T=5..32 (HAS_HMMA=true):
 *   - Bucket 2 (cnt == 1):  D_TILE=256 (4x fewer mid_in reads, 4x fewer ballot/ffs/shfl, 4x wider loads)
 *   - Bucket 1 (cnt == 2):  D_TILE=256 union bitmask (single 128B weight load shared across 2 tokens)
 *   - Bucket 1 (cnt == 3..4): 2x D_TILE=128 (64B LDG.U16, REG<=58, STACK:0 LOCAL:0)
 *   - Bucket 0 (cnt >= 5, HAS_HMMA): Zero-regression dense col-major HMMA.16816 (M_TILE=64, K_TILE=128) */
template <int N_TILE, bool HAS_HMMA>
__global__ void __launch_bounds__(128, (N_TILE == 16) ? 5 : 6) k_m5_expert_down_mxfp4_col_persist256(
    const __nv_bfloat16* __restrict__ mid_in,
    const uint8_t* __restrict__ w2_col,
    const uint8_t* __restrict__ s2_col,
    float* __restrict__ acc_scratch,
    uint32_t latent_dim, uint32_t inter_dim)
{
    static_assert(N_TILE == 8 || N_TILE == 16, "N_TILE must be 8 or 16");
    constexpr uint32_t K_TILE    = 128u;
    constexpr uint32_t K_U4      = K_TILE >> 3;
    constexpr uint32_t N_SUB     = (uint32_t)N_TILE / 8u;
    constexpr uint32_t TOTAL_XU4 = (uint32_t)N_TILE * K_U4;
    constexpr uint32_t X_ITERS   = TOTAL_XU4 / 128u;
    constexpr uint32_t X_HALF_IT = (8u * K_U4) / 128u;

    __shared__ uint32_t s_tok[N_TILE];
    __shared__ uint32_t s_next_w;
    __shared__ union {
        struct {
            alignas(16) uint4   s_x[2][N_TILE][K_U4];
            alignas(16) uint8_t s_w[128u][36u];
            alignas(16) uint8_t s_sc[4u][64u];
        } hmma;
        alignas(16) __nv_bfloat16 s_out[N_TILE][72u];
        alignas(16) float         s_red256[4u][256u]; /* 4 KiB */
    } sm;

    const uint32_t tid     = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane    = tid & 31u;
    const uint32_t half_d  = latent_dim >> 1;
    const uint32_t n_blk32 = inter_dim >> 5;

    m5_pdl_wait();

    const uint32_t b0     = HAS_HMMA ? m5_pdl_ld_u32(&g_m5_dedup_b_cnt[0]) : 0u;
    const uint32_t b1     = m5_pdl_ld_u32(&g_m5_dedup_b_cnt[1]);
    const uint32_t b2     = m5_pdl_ld_u32(&g_m5_dedup_b_cnt[2]);
    const uint32_t n_m64  = latent_dim >> 6;
    const uint32_t n_m256 = latent_dim >> 8;
    const uint32_t w0     = b0 * n_m64;
    const uint32_t w1     = b1 * n_m256;
    const uint32_t w2     = b2 * n_m256;
    const uint32_t w_tot  = w0 + w1 + w2;
    if (w_tot == 0u) {
        m5_pdl_launch_dependents();
        return;
    }

    auto reduce_and_add_256 = [&](uint32_t d_base, uint32_t tok,
                                  float v0, float v1, float v2, float v3,
                                  float v4, float v5, float v6, float v7) {
        float4* sw = reinterpret_cast<float4*>(&sm.s_red256[warp_id][lane * 8u]);
        sw[0] = make_float4(v0, v1, v2, v3);
        sw[1] = make_float4(v4, v5, v6, v7);
        __syncthreads();
        if (tid < 64u) {
            const float4 r0 = reinterpret_cast<const float4*>(sm.s_red256[0u])[tid];
            const float4 r1 = reinterpret_cast<const float4*>(sm.s_red256[1u])[tid];
            const float4 r2 = reinterpret_cast<const float4*>(sm.s_red256[2u])[tid];
            const float4 r3 = reinterpret_cast<const float4*>(sm.s_red256[3u])[tid];
            float* dst = acc_scratch + (uint64_t)tok * latent_dim + d_base + tid * 4u;
            atomicAdd(dst + 0u, __bfloat162float(__float2bfloat16_rn((r0.x + r1.x) + (r2.x + r3.x))));
            atomicAdd(dst + 1u, __bfloat162float(__float2bfloat16_rn((r0.y + r1.y) + (r2.y + r3.y))));
            atomicAdd(dst + 2u, __bfloat162float(__float2bfloat16_rn((r0.z + r1.z) + (r2.z + r3.z))));
            atomicAdd(dst + 3u, __bfloat162float(__float2bfloat16_rn((r0.w + r1.w) + (r2.w + r3.w))));
        }
    };

    auto reduce_and_add_128 = [&](uint32_t d_base, uint32_t tok,
                                  float v0, float v1, float v2, float v3) {
        reinterpret_cast<float4*>(&sm.s_red256[warp_id][lane * 4u])[0] = make_float4(v0, v1, v2, v3);
        __syncthreads();
        if (tid < 32u) {
            const float4 r0 = reinterpret_cast<const float4*>(sm.s_red256[0u])[tid];
            const float4 r1 = reinterpret_cast<const float4*>(sm.s_red256[1u])[tid];
            const float4 r2 = reinterpret_cast<const float4*>(sm.s_red256[2u])[tid];
            const float4 r3 = reinterpret_cast<const float4*>(sm.s_red256[3u])[tid];
            float* dst = acc_scratch + (uint64_t)tok * latent_dim + d_base + tid * 4u;
            atomicAdd(dst + 0u, __bfloat162float(__float2bfloat16_rn((r0.x + r1.x) + (r2.x + r3.x))));
            atomicAdd(dst + 1u, __bfloat162float(__float2bfloat16_rn((r0.y + r1.y) + (r2.y + r3.y))));
            atomicAdd(dst + 2u, __bfloat162float(__float2bfloat16_rn((r0.z + r1.z) + (r2.z + r3.z))));
            atomicAdd(dst + 3u, __bfloat162float(__float2bfloat16_rn((r0.w + r1.w) + (r2.w + r3.w))));
        }
    };

    for (uint32_t w = blockIdx.x; w < w_tot; ) {
        if (HAS_HMMA && w < w0) {
            if constexpr (HAS_HMMA) {
            const uint32_t local_tid = w / n_m64;
            const uint32_t bm        = w - local_tid * n_m64;
            const uint32_t bm0       = bm << 6;
            const uint32_t tile_id   = g_m5_dedup_b_off[0] + local_tid;

            const uint32_t e_pack  = g_m5_dedup_tile_e[tile_id];
            const uint32_t e       = e_pack & 0x7FFFu;
            const bool     evict_w = ((e_pack & 0x8000u) != 0u);
            const uint32_t cnt     = g_m5_dedup_tile_cnt[tile_id];
            const uint32_t off     = g_m5_dedup_tile_off[tile_id];
            if (cnt > 0u) {
                const uint32_t g = lane >> 2;
                const uint32_t t = lane & 3u;
                if (tid < (uint32_t)N_TILE) {
                    s_tok[tid] = (tid < cnt) ? g_m5_dedup_sorted_tok[off + tid] : 0u;
                }
                __syncthreads();

                float d0[N_SUB], d1[N_SUB], d2[N_SUB], d3[N_SUB];
                #pragma unroll
                for (uint32_t in = 0u; in < N_SUB; ++in) {
                    d0[in] = 0.0f; d1[in] = 0.0f; d2[in] = 0.0f; d3[in] = 0.0f;
                }

                const uint64_t l2_pol   = m5_moe_l2_policy(evict_w);
                const uint32_t n_ktiles = inter_dim >> 7;
                const bool     use_hi   = (N_TILE == 16) && (cnt > 8u);

                const uint8_t* w_tile_base = w2_col + (size_t)e * inter_dim * half_d + (bm0 >> 1);
                const uint8_t* s_tile_base = s2_col + (size_t)e * n_blk32 * latent_dim + bm0;

                const uint32_t w_row_ld  = tid >> 1;
                const uint32_t w_c16_ld  = (tid & 1u) << 4;
                const uint32_t sc_lg_ld  = tid >> 5;
                const uint32_t sc_off_ld = (tid & 31u) << 1;

                auto issue_x = [&](uint32_t st, uint32_t ki) {
                    const uint32_t k_base = ki << 7;
                    #pragma unroll
                    for (uint32_t it = 0u; it < X_ITERS; ++it) {
                        if (it >= X_HALF_IT && !use_hi) break;
                        const uint32_t idx = tid + it * 128u;
                        const uint32_t c   = idx & 15u;
                        const uint32_t tok = idx >> 4;
                        const bool     vx  = (tok < cnt);
                        cp_async_ca_16(&sm.hmma.s_x[st][tok][m5_moe_swiz_x128(tok, c)],
                                       vx ? (mid_in + (uint64_t)(off + tok) * inter_dim + k_base + (c << 3)) : mid_in,
                                       vx ? 16 : 0);
                    }
                    cp_async_commit();
                };

                const uint32_t ldm_tok_x2   = lane & 7u;
                const uint32_t ldm_tok_x4   = (lane & 7u) + ((lane >> 4) * 8u);
                const uint32_t ldm_c16_half = (lane >> 3) & 1u;
                const uint32_t lr0          = warp_id * 16u + g * 2u;
                const uint32_t lr1          = lr0 + 1u;
                const uint32_t b_col        = warp_id * 8u + g;

                if (n_ktiles > 0u) issue_x(0u, 0u);

                for (uint32_t ki = 0u; ki < n_ktiles; ++ki) {
                    const uint32_t st     = ki & 1u;
                    const uint32_t k_base = ki << 7;
                    const uint32_t kg_b   = ki << 2;

                    const uint4 wv0 = m5_ld_evict_first_128b(w_tile_base + (size_t)(k_base + w_row_ld) * half_d + w_c16_ld, l2_pol);
                    const uint4 wv1 = m5_ld_evict_first_128b(w_tile_base + (size_t)(k_base + 64u + w_row_ld) * half_d + w_c16_ld, l2_pol);
                    const uint32_t sc_u16 = m5_col_ld_evict_u16(s_tile_base + (size_t)(kg_b + sc_lg_ld) * latent_dim + sc_off_ld, l2_pol);

                    cp_async_wait_all();
                    __syncthreads();

                    uint32_t* sw0 = reinterpret_cast<uint32_t*>(&sm.hmma.s_w[w_row_ld][w_c16_ld]);
                    sw0[0] = wv0.x; sw0[1] = wv0.y; sw0[2] = wv0.z; sw0[3] = wv0.w;
                    uint32_t* sw1 = reinterpret_cast<uint32_t*>(&sm.hmma.s_w[64u + w_row_ld][w_c16_ld]);
                    sw1[0] = wv1.x; sw1[1] = wv1.y; sw1[2] = wv1.z; sw1[3] = wv1.w;
                    sm.hmma.s_sc[sc_lg_ld][sc_off_ld + 0u] = (uint8_t)(sc_u16 & 0xFFu);
                    sm.hmma.s_sc[sc_lg_ld][sc_off_ld + 1u] = (uint8_t)(sc_u16 >> 8);

                    if (ki + 1u < n_ktiles) issue_x(st ^ 1u, ki + 1u);
                    __syncthreads();

                    #pragma unroll
                    for (uint32_t lg = 0u; lg < 4u; ++lg) {
                        const uint32_t sc0 = m5_moe_ue8m0_to_bf16x2(sm.hmma.s_sc[lg][lr0]);
                        const uint32_t sc1 = m5_moe_ue8m0_to_bf16x2(sm.hmma.s_sc[lg][lr1]);
                        #pragma unroll
                        for (uint32_t k16 = 0u; k16 < 2u; ++k16) {
                            const uint32_t hb = lg * 32u + k16 * 16u + t * 2u;
                            const uint32_t u0 = m5_col_e2m1x2_to_bf16x2(sm.hmma.s_w[hb + 0u][b_col]);
                            const uint32_t u1 = m5_col_e2m1x2_to_bf16x2(sm.hmma.s_w[hb + 1u][b_col]);
                            const uint32_t u2 = m5_col_e2m1x2_to_bf16x2(sm.hmma.s_w[hb + 8u][b_col]);
                            const uint32_t u3 = m5_col_e2m1x2_to_bf16x2(sm.hmma.s_w[hb + 9u][b_col]);
                            const uint32_t a0 = m5_moe_mul_bf16x2(m5_moe_prmt_b32(u0, u1, 0x5410u), sc0);
                            const uint32_t a1 = m5_moe_mul_bf16x2(m5_moe_prmt_b32(u0, u1, 0x7632u), sc1);
                            const uint32_t a2 = m5_moe_mul_bf16x2(m5_moe_prmt_b32(u2, u3, 0x5410u), sc0);
                            const uint32_t a3 = m5_moe_mul_bf16x2(m5_moe_prmt_b32(u2, u3, 0x7632u), sc1);
                            const uint32_t c16 = lg * 4u + k16 * 2u + ldm_c16_half;
                            if (use_hi) {
                                uint32_t b0_0, b1_0, b0_1, b1_1;
                                m5_moe_ldmatrix_x4(b0_0, b1_0, b0_1, b1_1,
                                                   &sm.hmma.s_x[st][ldm_tok_x4][m5_moe_swiz_x128(ldm_tok_x4, c16)]);
                                m5_moe_mma_m16n8k16_bf16_f32(d0[0], d1[0], d2[0], d3[0], a0, a1, a2, a3, b0_0, b1_0);
                                if constexpr (N_TILE == 16) {
                                    m5_moe_mma_m16n8k16_bf16_f32(d0[1], d1[1], d2[1], d3[1], a0, a1, a2, a3, b0_1, b1_1);
                                }
                            } else {
                                uint32_t b0_0, b1_0;
                                m5_moe_ldmatrix_x2(b0_0, b1_0,
                                                   &sm.hmma.s_x[st][ldm_tok_x2][m5_moe_swiz_x128(ldm_tok_x2, c16)]);
                                m5_moe_mma_m16n8k16_bf16_f32(d0[0], d1[0], d2[0], d3[0], a0, a1, a2, a3, b0_0, b1_0);
                            }
                        }
                    }
                    __syncthreads();
                }

                #pragma unroll
                for (uint32_t in = 0u; in < N_SUB; ++in) {
                    if (in == 1u && !use_hi) break;
                    const uint32_t ta = in * 8u + t * 2u;
                    const uint32_t tb = ta + 1u;
                    if (ta < cnt) {
                        sm.s_out[ta][lr0] = __float2bfloat16_rn(d0[in]);
                        sm.s_out[ta][lr1] = __float2bfloat16_rn(d2[in]);
                    }
                    if (tb < cnt) {
                        sm.s_out[tb][lr0] = __float2bfloat16_rn(d1[in]);
                        sm.s_out[tb][lr1] = __float2bfloat16_rn(d3[in]);
                    }
                }
                __syncthreads();

                const uint32_t col = tid & 63u;
                const uint32_t gm  = bm0 + col;
                for (uint32_t tok = (tid >> 6); tok < cnt; tok += 2u) {
                    const float val = __bfloat162float(sm.s_out[tok][col]);
                    atomicAdd(&acc_scratch[(uint64_t)s_tok[tok] * latent_dim + gm], val);
                }
            }
            }
        } else if (w < w0 + w1) {
            /* Bucket 1 (cnt == 2..4): D_TILE=256 (128B LDG.U32 for cnt==2; 2x D_TILE=128 64B LDG.U16 for cnt==3..4). */
            const uint32_t lw        = w - w0;
            const uint32_t local_tid = lw / n_m256;
            const uint32_t bm        = lw - local_tid * n_m256;
            const uint32_t bm0       = bm << 8;
            const uint32_t tile_id   = g_m5_dedup_b_off[1] + local_tid;

            const uint32_t e_pack  = g_m5_dedup_tile_e[tile_id];
            const uint32_t e       = e_pack & 0x7FFFu;
            const bool     evict_w = ((e_pack & 0x8000u) != 0u);
            const uint32_t cnt     = g_m5_dedup_tile_cnt[tile_id];
            const uint32_t off     = g_m5_dedup_tile_off[tile_id];
            if (cnt > 0u) {
                const uint64_t l2_pol = m5_moe_l2_policy(evict_w);
                if (cnt == 2u) {
                    const uint8_t* w_e = w2_col + (size_t)e * inter_dim * half_d + (bm0 >> 1) + (lane << 2);
                    const uint8_t* s_e = s2_col + (size_t)e * n_blk32 * latent_dim + bm0 + (lane << 3);
                    float a00, a01, a02, a03, a04, a05, a06, a07;
                    float a10, a11, a12, a13, a14, a15, a16, a17;
                    m5_col_sparse_tile_256_2tok(
                        reinterpret_cast<const uint16_t*>(mid_in + (size_t)(off + 0u) * inter_dim),
                        reinterpret_cast<const uint16_t*>(mid_in + (size_t)(off + 1u) * inter_dim),
                        w_e, s_e, n_blk32, latent_dim, half_d, warp_id, lane, l2_pol,
                        a00, a01, a02, a03, a04, a05, a06, a07,
                        a10, a11, a12, a13, a14, a15, a16, a17);
                    reduce_and_add_256(bm0, g_m5_dedup_sorted_tok[off + 0u],
                                       a00, a01, a02, a03, a04, a05, a06, a07);
                    __syncthreads();
                    reduce_and_add_256(bm0, g_m5_dedup_sorted_tok[off + 1u],
                                       a10, a11, a12, a13, a14, a15, a16, a17);
                } else {
                    #pragma unroll 1
                    for (uint32_t sub = 0u; sub < 2u; ++sub) {
                        const uint32_t d_sub = bm0 + (sub << 7);
                        const uint8_t* w_e = w2_col + (size_t)e * inter_dim * half_d + (d_sub >> 1) + (lane << 1);
                        const uint8_t* s_e = s2_col + (size_t)e * n_blk32 * latent_dim + d_sub + (lane << 2);
                        float a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1;
                        float a0_2, a1_2, a2_2, a3_2, a0_3, a1_3, a2_3, a3_3;
                        m5_col_sparse_tile_128_34tok(
                            mid_in + (size_t)off * inter_dim, cnt, inter_dim,
                            w_e, s_e, n_blk32, latent_dim, half_d, warp_id, lane, l2_pol,
                            a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1,
                            a0_2, a1_2, a2_2, a3_2, a0_3, a1_3, a2_3, a3_3);
                        reduce_and_add_128(d_sub, g_m5_dedup_sorted_tok[off + 0u], a0_0, a1_0, a2_0, a3_0);
                        __syncthreads();
                        reduce_and_add_128(d_sub, g_m5_dedup_sorted_tok[off + 1u], a0_1, a1_1, a2_1, a3_1);
                        __syncthreads();
                        reduce_and_add_128(d_sub, g_m5_dedup_sorted_tok[off + 2u], a0_2, a1_2, a2_2, a3_2);
                        if (cnt == 4u) {
                            __syncthreads();
                            reduce_and_add_128(d_sub, g_m5_dedup_sorted_tok[off + 3u], a0_3, a1_3, a2_3, a3_3);
                        }
                        if (sub == 0u) __syncthreads();
                    }
                }
            }
        } else {
            /* Bucket 2 (cnt == 1): D_TILE=256 (128B full-cache-line LDG.U32 + 256B LDG.U64 scales). */
            const uint32_t lw        = w - (w0 + w1);
            const uint32_t local_tid = lw / n_m256;
            const uint32_t bm        = lw - local_tid * n_m256;
            const uint32_t bm0       = bm << 8;
            const uint32_t tile_id   = g_m5_dedup_b_off[2] + local_tid;

            const uint32_t e_pack  = g_m5_dedup_tile_e[tile_id];
            const uint32_t e       = e_pack & 0x7FFFu;
            const bool     evict_w = ((e_pack & 0x8000u) != 0u);
            const uint32_t off     = g_m5_dedup_tile_off[tile_id];
            const uint64_t l2_pol  = m5_moe_l2_policy(evict_w);
            const uint8_t* w_e     = w2_col + (size_t)e * inter_dim * half_d + (bm0 >> 1) + (lane << 2);
            const uint8_t* s_e     = s2_col + (size_t)e * n_blk32 * latent_dim + bm0 + (lane << 3);

            float a0, a1, a2, a3, a4, a5, a6, a7;
            m5_col_sparse_tile_256_1tok(
                reinterpret_cast<const uint16_t*>(mid_in + (size_t)off * inter_dim),
                w_e, s_e, n_blk32, latent_dim, half_d, warp_id, lane, l2_pol,
                a0, a1, a2, a3, a4, a5, a6, a7);
            reduce_and_add_256(bm0, g_m5_dedup_sorted_tok[off], a0, a1, a2, a3, a4, a5, a6, a7);
        }

        __syncthreads();
        if (tid == 0u) s_next_w = atomicAdd(&g_m5_dedup_work_ctr[1], 1u);
        __syncthreads();
        w = s_next_w;
    }
    m5_pdl_launch_dependents();
}

/* Wave 23C: 4x-ILP D_TILE=128 (64B LDG.U16 + 128B LDG.U32 scales) T=2..4 Sparse w2_col Down-Proj.
 * Grid: (latent_dim / 128, max_tiles), Block: 128 threads. 2x wider loads + 2x fewer mid_in/ballot/atomicAdd vs D_TILE=64! */
__global__ void __launch_bounds__(128, 8) k_m5_expert_down_mxfp4_col_dedup_t4_d128(
    const __nv_bfloat16* __restrict__ mid_in,
    const uint8_t* __restrict__ w2_col,
    const uint8_t* __restrict__ s2_col,
    float* __restrict__ acc_scratch,
    uint32_t latent_dim, uint32_t inter_dim)
{
    const uint32_t tile_id = blockIdx.y;
    if (tile_id >= g_m5_dedup_num[0]) return;

    const uint32_t e_pack  = g_m5_dedup_tile_e[tile_id];
    const uint32_t e       = e_pack & 0x7FFFu;
    const bool     evict_w = ((e_pack & 0x8000u) != 0u);
    const uint32_t cnt     = g_m5_dedup_tile_cnt[tile_id];
    const uint32_t off     = g_m5_dedup_tile_off[tile_id];
    if (cnt == 0u) return;

    const uint32_t tid     = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane    = tid & 31u;
    const uint32_t d_base  = blockIdx.x << 7;
    const uint32_t half_d  = latent_dim >> 1;
    const uint32_t n_blk32 = inter_dim >> 5;
    const uint64_t l2_pol  = m5_moe_l2_policy(evict_w);

    const uint8_t* w_e = w2_col + (size_t)e * inter_dim * half_d + (d_base >> 1) + (lane << 1);
    const uint8_t* s_e = s2_col + (size_t)e * n_blk32 * latent_dim + d_base + (lane << 2);

    m5_pdl_wait();

    __shared__ alignas(16) float s_red[4u][128u];
    auto reduce_and_add_128 = [&](uint32_t tok, float v0, float v1, float v2, float v3) {
        reinterpret_cast<float4*>(&s_red[warp_id][lane * 4u])[0] = make_float4(v0, v1, v2, v3);
        __syncthreads();
        if (tid < 32u) {
            const float4 r0 = reinterpret_cast<const float4*>(s_red[0u])[tid];
            const float4 r1 = reinterpret_cast<const float4*>(s_red[1u])[tid];
            const float4 r2 = reinterpret_cast<const float4*>(s_red[2u])[tid];
            const float4 r3 = reinterpret_cast<const float4*>(s_red[3u])[tid];
            float* dst = acc_scratch + (uint64_t)tok * latent_dim + d_base + tid * 4u;
            atomicAdd(dst + 0u, __bfloat162float(__float2bfloat16_rn((r0.x + r1.x) + (r2.x + r3.x))));
            atomicAdd(dst + 1u, __bfloat162float(__float2bfloat16_rn((r0.y + r1.y) + (r2.y + r3.y))));
            atomicAdd(dst + 2u, __bfloat162float(__float2bfloat16_rn((r0.z + r1.z) + (r2.z + r3.z))));
            atomicAdd(dst + 3u, __bfloat162float(__float2bfloat16_rn((r0.w + r1.w) + (r2.w + r3.w))));
        }
    };

    if (cnt == 1u) {
        float a0, a1, a2, a3;
        m5_col_sparse_tile_128_1tok(
            reinterpret_cast<const uint16_t*>(mid_in + (size_t)off * inter_dim),
            w_e, s_e, n_blk32, latent_dim, half_d, warp_id, lane, l2_pol,
            a0, a1, a2, a3);
        reduce_and_add_128(g_m5_dedup_sorted_tok[off], a0, a1, a2, a3);
    } else if (cnt == 2u) {
        float a00, a01, a02, a03, a10, a11, a12, a13;
        m5_col_sparse_tile_128_2tok(
            reinterpret_cast<const uint16_t*>(mid_in + (size_t)(off + 0u) * inter_dim),
            reinterpret_cast<const uint16_t*>(mid_in + (size_t)(off + 1u) * inter_dim),
            w_e, s_e, n_blk32, latent_dim, half_d, warp_id, lane, l2_pol,
            a00, a01, a02, a03, a10, a11, a12, a13);
        reduce_and_add_128(g_m5_dedup_sorted_tok[off + 0u], a00, a01, a02, a03);
        __syncthreads();
        reduce_and_add_128(g_m5_dedup_sorted_tok[off + 1u], a10, a11, a12, a13);
    } else {
        float a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1;
        float a0_2, a1_2, a2_2, a3_2, a0_3, a1_3, a2_3, a3_3;
        m5_col_sparse_tile_128_34tok(
            mid_in + (size_t)off * inter_dim, cnt, inter_dim,
            w_e, s_e, n_blk32, latent_dim, half_d, warp_id, lane, l2_pol,
            a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1,
            a0_2, a1_2, a2_2, a3_2, a0_3, a1_3, a2_3, a3_3);
        reduce_and_add_128(g_m5_dedup_sorted_tok[off + 0u], a0_0, a1_0, a2_0, a3_0);
        __syncthreads();
        reduce_and_add_128(g_m5_dedup_sorted_tok[off + 1u], a0_1, a1_1, a2_1, a3_1);
        __syncthreads();
        reduce_and_add_128(g_m5_dedup_sorted_tok[off + 2u], a0_2, a1_2, a2_2, a3_2);
        if (cnt == 4u) {
            __syncthreads();
            reduce_and_add_128(g_m5_dedup_sorted_tok[off + 3u], a0_3, a1_3, a2_3, a3_3);
        }
    }
}

/* Wave 23C: 4x-ILP D_TILE=128 Persistent 3-Bucket MXFP4 Down-Proj on w2_col (T=5..32).
 * Uses 64B LDG.U16 + 128B LDG.U32 scales + 6 tiles/expert (full occupancy + 2x wider loads + 2x fewer mid_in/ballot). */
template <int N_TILE>
__global__ void __launch_bounds__(128, (N_TILE == 16) ? 5 : 6) k_m5_expert_down_mxfp4_col_persist128(
    const __nv_bfloat16* __restrict__ mid_in,
    const uint8_t* __restrict__ w2_col,
    const uint8_t* __restrict__ s2_col,
    float* __restrict__ acc_scratch,
    uint32_t latent_dim, uint32_t inter_dim)
{
    static_assert(N_TILE == 8 || N_TILE == 16, "N_TILE must be 8 or 16");
    constexpr uint32_t K_TILE    = 128u;
    constexpr uint32_t K_U4      = K_TILE >> 3;
    constexpr uint32_t N_SUB     = (uint32_t)N_TILE / 8u;
    constexpr uint32_t TOTAL_XU4 = (uint32_t)N_TILE * K_U4;
    constexpr uint32_t X_ITERS   = TOTAL_XU4 / 128u;
    constexpr uint32_t X_HALF_IT = (8u * K_U4) / 128u;

    __shared__ uint32_t s_tok[N_TILE];
    __shared__ uint32_t s_next_w;
    __shared__ union {
        struct {
            alignas(16) uint4   s_x[2][N_TILE][K_U4];
            alignas(16) uint8_t s_w[128u][36u];
            alignas(16) uint8_t s_sc[4u][64u];
        } hmma;
        alignas(16) __nv_bfloat16 s_out[N_TILE][72u];
        alignas(16) float         s_red128[4u][128u];
    } sm;

    const uint32_t tid     = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane    = tid & 31u;
    const uint32_t half_d  = latent_dim >> 1;
    const uint32_t n_blk32 = inter_dim >> 5;

    m5_pdl_wait();

    const uint32_t b0     = m5_pdl_ld_u32(&g_m5_dedup_b_cnt[0]);
    const uint32_t b1     = m5_pdl_ld_u32(&g_m5_dedup_b_cnt[1]);
    const uint32_t b2     = m5_pdl_ld_u32(&g_m5_dedup_b_cnt[2]);
    const uint32_t n_m64  = latent_dim >> 6;
    const uint32_t n_m128 = latent_dim >> 7;
    const uint32_t w0     = b0 * n_m64;
    const uint32_t w1     = b1 * n_m128;
    const uint32_t w2     = b2 * n_m128;
    const uint32_t w_tot  = w0 + w1 + w2;
    if (w_tot == 0u) {
        m5_pdl_launch_dependents();
        return;
    }

    auto reduce_and_add_128 = [&](uint32_t d_base, uint32_t tok,
                                  float v0, float v1, float v2, float v3) {
        reinterpret_cast<float4*>(&sm.s_red128[warp_id][lane * 4u])[0] = make_float4(v0, v1, v2, v3);
        __syncthreads();
        if (tid < 32u) {
            const float4 r0 = reinterpret_cast<const float4*>(sm.s_red128[0u])[tid];
            const float4 r1 = reinterpret_cast<const float4*>(sm.s_red128[1u])[tid];
            const float4 r2 = reinterpret_cast<const float4*>(sm.s_red128[2u])[tid];
            const float4 r3 = reinterpret_cast<const float4*>(sm.s_red128[3u])[tid];
            float* dst = acc_scratch + (uint64_t)tok * latent_dim + d_base + tid * 4u;
            atomicAdd(dst + 0u, __bfloat162float(__float2bfloat16_rn((r0.x + r1.x) + (r2.x + r3.x))));
            atomicAdd(dst + 1u, __bfloat162float(__float2bfloat16_rn((r0.y + r1.y) + (r2.y + r3.y))));
            atomicAdd(dst + 2u, __bfloat162float(__float2bfloat16_rn((r0.z + r1.z) + (r2.z + r3.z))));
            atomicAdd(dst + 3u, __bfloat162float(__float2bfloat16_rn((r0.w + r1.w) + (r2.w + r3.w))));
        }
    };

    for (uint32_t w = blockIdx.x; w < w_tot; ) {
        if (w < w0) {
            const uint32_t local_tid = w / n_m64;
            const uint32_t bm        = w - local_tid * n_m64;
            const uint32_t bm0       = bm << 6;
            const uint32_t tile_id   = g_m5_dedup_b_off[0] + local_tid;

            const uint32_t e_pack  = g_m5_dedup_tile_e[tile_id];
            const uint32_t e       = e_pack & 0x7FFFu;
            const bool     evict_w = ((e_pack & 0x8000u) != 0u);
            const uint32_t cnt     = g_m5_dedup_tile_cnt[tile_id];
            const uint32_t off     = g_m5_dedup_tile_off[tile_id];
            if (cnt > 0u) {
                const uint32_t g = lane >> 2;
                const uint32_t t = lane & 3u;
                if (tid < (uint32_t)N_TILE) {
                    s_tok[tid] = (tid < cnt) ? g_m5_dedup_sorted_tok[off + tid] : 0u;
                }
                __syncthreads();

                float d0[N_SUB], d1[N_SUB], d2[N_SUB], d3[N_SUB];
                #pragma unroll
                for (uint32_t in = 0u; in < N_SUB; ++in) {
                    d0[in] = 0.0f; d1[in] = 0.0f; d2[in] = 0.0f; d3[in] = 0.0f;
                }

                const uint64_t l2_pol   = m5_moe_l2_policy(evict_w);
                const uint32_t n_ktiles = inter_dim >> 7;
                const bool     use_hi   = (N_TILE == 16) && (cnt > 8u);

                const uint8_t* w_tile_base = w2_col + (size_t)e * inter_dim * half_d + (bm0 >> 1);
                const uint8_t* s_tile_base = s2_col + (size_t)e * n_blk32 * latent_dim + bm0;

                const uint32_t w_row_ld  = tid >> 1;
                const uint32_t w_c16_ld  = (tid & 1u) << 4;
                const uint32_t sc_lg_ld  = tid >> 5;
                const uint32_t sc_off_ld = (tid & 31u) << 1;

                auto issue_x = [&](uint32_t st, uint32_t ki) {
                    const uint32_t k_base = ki << 7;
                    #pragma unroll
                    for (uint32_t it = 0u; it < X_ITERS; ++it) {
                        if (it >= X_HALF_IT && !use_hi) break;
                        const uint32_t idx = tid + it * 128u;
                        const uint32_t c   = idx & 15u;
                        const uint32_t tok = idx >> 4;
                        const bool     vx  = (tok < cnt);
                        cp_async_ca_16(&sm.hmma.s_x[st][tok][m5_moe_swiz_x128(tok, c)],
                                       vx ? (mid_in + (uint64_t)(off + tok) * inter_dim + k_base + (c << 3)) : mid_in,
                                       vx ? 16 : 0);
                    }
                    cp_async_commit();
                };

                const uint32_t ldm_tok_x2   = lane & 7u;
                const uint32_t ldm_tok_x4   = (lane & 7u) + ((lane >> 4) * 8u);
                const uint32_t ldm_c16_half = (lane >> 3) & 1u;
                const uint32_t lr0          = warp_id * 16u + g * 2u;
                const uint32_t lr1          = lr0 + 1u;
                const uint32_t b_col        = warp_id * 8u + g;

                if (n_ktiles > 0u) issue_x(0u, 0u);

                for (uint32_t ki = 0u; ki < n_ktiles; ++ki) {
                    const uint32_t st     = ki & 1u;
                    const uint32_t k_base = ki << 7;
                    const uint32_t kg_b   = ki << 2;

                    const uint4 wv0 = m5_ld_evict_first_128b(w_tile_base + (size_t)(k_base + w_row_ld) * half_d + w_c16_ld, l2_pol);
                    const uint4 wv1 = m5_ld_evict_first_128b(w_tile_base + (size_t)(k_base + 64u + w_row_ld) * half_d + w_c16_ld, l2_pol);
                    const uint32_t sc_u16 = m5_col_ld_evict_u16(s_tile_base + (size_t)(kg_b + sc_lg_ld) * latent_dim + sc_off_ld, l2_pol);

                    cp_async_wait_all();
                    __syncthreads();

                    uint32_t* sw0 = reinterpret_cast<uint32_t*>(&sm.hmma.s_w[w_row_ld][w_c16_ld]);
                    sw0[0] = wv0.x; sw0[1] = wv0.y; sw0[2] = wv0.z; sw0[3] = wv0.w;
                    uint32_t* sw1 = reinterpret_cast<uint32_t*>(&sm.hmma.s_w[64u + w_row_ld][w_c16_ld]);
                    sw1[0] = wv1.x; sw1[1] = wv1.y; sw1[2] = wv1.z; sw1[3] = wv1.w;
                    sm.hmma.s_sc[sc_lg_ld][sc_off_ld + 0u] = (uint8_t)(sc_u16 & 0xFFu);
                    sm.hmma.s_sc[sc_lg_ld][sc_off_ld + 1u] = (uint8_t)(sc_u16 >> 8);

                    if (ki + 1u < n_ktiles) issue_x(st ^ 1u, ki + 1u);
                    __syncthreads();

                    #pragma unroll
                    for (uint32_t lg = 0u; lg < 4u; ++lg) {
                        const uint32_t sc0 = m5_moe_ue8m0_to_bf16x2(sm.hmma.s_sc[lg][lr0]);
                        const uint32_t sc1 = m5_moe_ue8m0_to_bf16x2(sm.hmma.s_sc[lg][lr1]);
                        #pragma unroll
                        for (uint32_t k16 = 0u; k16 < 2u; ++k16) {
                            const uint32_t hb = lg * 32u + k16 * 16u + t * 2u;
                            const uint32_t u0 = m5_col_e2m1x2_to_bf16x2(sm.hmma.s_w[hb + 0u][b_col]);
                            const uint32_t u1 = m5_col_e2m1x2_to_bf16x2(sm.hmma.s_w[hb + 1u][b_col]);
                            const uint32_t u2 = m5_col_e2m1x2_to_bf16x2(sm.hmma.s_w[hb + 8u][b_col]);
                            const uint32_t u3 = m5_col_e2m1x2_to_bf16x2(sm.hmma.s_w[hb + 9u][b_col]);
                            const uint32_t a0 = m5_moe_mul_bf16x2(m5_moe_prmt_b32(u0, u1, 0x5410u), sc0);
                            const uint32_t a1 = m5_moe_mul_bf16x2(m5_moe_prmt_b32(u0, u1, 0x7632u), sc1);
                            const uint32_t a2 = m5_moe_mul_bf16x2(m5_moe_prmt_b32(u2, u3, 0x5410u), sc0);
                            const uint32_t a3 = m5_moe_mul_bf16x2(m5_moe_prmt_b32(u2, u3, 0x7632u), sc1);
                            const uint32_t c16 = lg * 4u + k16 * 2u + ldm_c16_half;
                            if (use_hi) {
                                uint32_t b0_0, b1_0, b0_1, b1_1;
                                m5_moe_ldmatrix_x4(b0_0, b1_0, b0_1, b1_1,
                                                   &sm.hmma.s_x[st][ldm_tok_x4][m5_moe_swiz_x128(ldm_tok_x4, c16)]);
                                m5_moe_mma_m16n8k16_bf16_f32(d0[0], d1[0], d2[0], d3[0], a0, a1, a2, a3, b0_0, b1_0);
                                if constexpr (N_TILE == 16) {
                                    m5_moe_mma_m16n8k16_bf16_f32(d0[1], d1[1], d2[1], d3[1], a0, a1, a2, a3, b0_1, b1_1);
                                }
                            } else {
                                uint32_t b0_0, b1_0;
                                m5_moe_ldmatrix_x2(b0_0, b1_0,
                                                   &sm.hmma.s_x[st][ldm_tok_x2][m5_moe_swiz_x128(ldm_tok_x2, c16)]);
                                m5_moe_mma_m16n8k16_bf16_f32(d0[0], d1[0], d2[0], d3[0], a0, a1, a2, a3, b0_0, b1_0);
                            }
                        }
                    }
                    __syncthreads();
                }

                #pragma unroll
                for (uint32_t in = 0u; in < N_SUB; ++in) {
                    if (in == 1u && !use_hi) break;
                    const uint32_t ta = in * 8u + t * 2u;
                    const uint32_t tb = ta + 1u;
                    if (ta < cnt) {
                        sm.s_out[ta][lr0] = __float2bfloat16_rn(d0[in]);
                        sm.s_out[ta][lr1] = __float2bfloat16_rn(d2[in]);
                    }
                    if (tb < cnt) {
                        sm.s_out[tb][lr0] = __float2bfloat16_rn(d1[in]);
                        sm.s_out[tb][lr1] = __float2bfloat16_rn(d3[in]);
                    }
                }
                __syncthreads();

                const uint32_t col = tid & 63u;
                const uint32_t gm  = bm0 + col;
                for (uint32_t tok = (tid >> 6); tok < cnt; tok += 2u) {
                    const float val = __bfloat162float(sm.s_out[tok][col]);
                    atomicAdd(&acc_scratch[(uint64_t)s_tok[tok] * latent_dim + gm], val);
                }
            }
        } else if (w < w0 + w1) {
            const uint32_t lw        = w - w0;
            const uint32_t local_tid = lw / n_m128;
            const uint32_t bm        = lw - local_tid * n_m128;
            const uint32_t bm0       = bm << 7;
            const uint32_t tile_id   = g_m5_dedup_b_off[1] + local_tid;

            const uint32_t e_pack  = g_m5_dedup_tile_e[tile_id];
            const uint32_t e       = e_pack & 0x7FFFu;
            const bool     evict_w = ((e_pack & 0x8000u) != 0u);
            const uint32_t cnt     = g_m5_dedup_tile_cnt[tile_id];
            const uint32_t off     = g_m5_dedup_tile_off[tile_id];
            if (cnt > 0u) {
                const uint64_t l2_pol = m5_moe_l2_policy(evict_w);
                const uint8_t* w_e    = w2_col + (size_t)e * inter_dim * half_d + (bm0 >> 1) + (lane << 1);
                const uint8_t* s_e    = s2_col + (size_t)e * n_blk32 * latent_dim + bm0 + (lane << 2);
                if (cnt == 2u) {
                    float a00, a01, a02, a03, a10, a11, a12, a13;
                    m5_col_sparse_tile_128_2tok(
                        reinterpret_cast<const uint16_t*>(mid_in + (size_t)(off + 0u) * inter_dim),
                        reinterpret_cast<const uint16_t*>(mid_in + (size_t)(off + 1u) * inter_dim),
                        w_e, s_e, n_blk32, latent_dim, half_d, warp_id, lane, l2_pol,
                        a00, a01, a02, a03, a10, a11, a12, a13);
                    reduce_and_add_128(bm0, g_m5_dedup_sorted_tok[off + 0u], a00, a01, a02, a03);
                    __syncthreads();
                    reduce_and_add_128(bm0, g_m5_dedup_sorted_tok[off + 1u], a10, a11, a12, a13);
                } else {
                    float a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1;
                    float a0_2, a1_2, a2_2, a3_2, a0_3, a1_3, a2_3, a3_3;
                    m5_col_sparse_tile_128_34tok(
                        mid_in + (size_t)off * inter_dim, cnt, inter_dim,
                        w_e, s_e, n_blk32, latent_dim, half_d, warp_id, lane, l2_pol,
                        a0_0, a1_0, a2_0, a3_0, a0_1, a1_1, a2_1, a3_1,
                        a0_2, a1_2, a2_2, a3_2, a0_3, a1_3, a2_3, a3_3);
                    reduce_and_add_128(bm0, g_m5_dedup_sorted_tok[off + 0u], a0_0, a1_0, a2_0, a3_0);
                    __syncthreads();
                    reduce_and_add_128(bm0, g_m5_dedup_sorted_tok[off + 1u], a0_1, a1_1, a2_1, a3_1);
                    __syncthreads();
                    reduce_and_add_128(bm0, g_m5_dedup_sorted_tok[off + 2u], a0_2, a1_2, a2_2, a3_2);
                    if (cnt == 4u) {
                        __syncthreads();
                        reduce_and_add_128(bm0, g_m5_dedup_sorted_tok[off + 3u], a0_3, a1_3, a2_3, a3_3);
                    }
                }
            }
        } else {
            const uint32_t lw        = w - (w0 + w1);
            const uint32_t local_tid = lw / n_m128;
            const uint32_t bm        = lw - local_tid * n_m128;
            const uint32_t bm0       = bm << 7;
            const uint32_t tile_id   = g_m5_dedup_b_off[2] + local_tid;

            const uint32_t e_pack  = g_m5_dedup_tile_e[tile_id];
            const uint32_t e       = e_pack & 0x7FFFu;
            const bool     evict_w = ((e_pack & 0x8000u) != 0u);
            const uint32_t off     = g_m5_dedup_tile_off[tile_id];
            const uint64_t l2_pol  = m5_moe_l2_policy(evict_w);
            const uint8_t* w_e     = w2_col + (size_t)e * inter_dim * half_d + (bm0 >> 1) + (lane << 1);
            const uint8_t* s_e     = s2_col + (size_t)e * n_blk32 * latent_dim + bm0 + (lane << 2);

            float a0, a1, a2, a3;
            m5_col_sparse_tile_128_1tok(
                reinterpret_cast<const uint16_t*>(mid_in + (size_t)off * inter_dim),
                w_e, s_e, n_blk32, latent_dim, half_d, warp_id, lane, l2_pol,
                a0, a1, a2, a3);
            reduce_and_add_128(bm0, g_m5_dedup_sorted_tok[off], a0, a1, a2, a3);
        }

        __syncthreads();
        if (tid == 0u) s_next_w = atomicAdd(&g_m5_dedup_work_ctr[1], 1u);
        __syncthreads();
        w = s_next_w;
    }
    m5_pdl_launch_dependents();
}

/* Generic deduplicated col-major fallback (handles any cnt >= 1 & synthetic shapes where !can_simt256).
 * Grid: (ceil(latent_dim / 64), max_tiles), Block: 128 threads. */
__global__ void __launch_bounds__(128) k_m5_expert_down_mxfp4_col_dedup_generic(
    const __nv_bfloat16* __restrict__ mid_in,
    const uint8_t* __restrict__ w2_col,
    const uint8_t* __restrict__ s2_col,
    float* __restrict__ acc_scratch,
    uint32_t latent_dim, uint32_t inter_dim)
{
    const uint32_t tile_id = blockIdx.y;
    if (tile_id >= g_m5_dedup_num[0]) return;

    const uint32_t e_pack  = g_m5_dedup_tile_e[tile_id];
    const uint32_t e       = e_pack & 0x7FFFu;
    const bool     evict_w = ((e_pack & 0x8000u) != 0u);
    const uint32_t cnt     = g_m5_dedup_tile_cnt[tile_id];
    const uint32_t off     = g_m5_dedup_tile_off[tile_id];
    if (cnt == 0u) return;

    const uint32_t tid     = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane    = tid & 31u;
    const uint32_t d_base  = blockIdx.x * 64u;
    const uint32_t d0      = d_base + lane * 2u;
    const bool     v_lane  = (d0 < latent_dim);
    const uint32_t half_d  = latent_dim >> 1;
    const uint32_t n_blk32 = inter_dim >> 5;
    const uint64_t l2_pol  = m5_moe_l2_policy(evict_w);

    const uint8_t* w_e = w2_col + (size_t)e * inter_dim * half_d + (v_lane ? (d0 >> 1) : 0u);
    const uint8_t* s_e = s2_col + (size_t)e * n_blk32 * latent_dim + (v_lane ? d0 : 0u);

    __shared__ float s_red[4u][64u];

    for (uint32_t i = 0u; i < cnt; ++i) {
        if (i > 0u) __syncthreads();
        float a0, a1;
        m5_col_sparse_tile_1tok(
            reinterpret_cast<const uint16_t*>(mid_in + (size_t)(off + i) * inter_dim),
            w_e, s_e, n_blk32, latent_dim, half_d, warp_id, lane, v_lane, l2_pol, a0, a1);
        s_red[warp_id][lane * 2u + 0u] = a0;
        s_red[warp_id][lane * 2u + 1u] = a1;
        __syncthreads();
        if (tid < 64u) {
            const uint32_t d = d_base + tid;
            if (d < latent_dim) {
                const float sum = (s_red[0u][tid] + s_red[1u][tid]) + (s_red[2u][tid] + s_red[3u][tid]);
                const uint32_t tok = g_m5_dedup_sorted_tok[off + i];
                atomicAdd(&acc_scratch[(uint64_t)tok * latent_dim + d],
                          __bfloat162float(__float2bfloat16_rn(sum)));
            }
        }
    }
}

/* Deterministic non-dedup fallback for down_col_major == true (arbitrary T & latent_dim).
 * Grid: (ceil(latent_dim / 64), T), Block: 128 threads. */
__global__ void __launch_bounds__(128) k_m5_expert_down_mxfp4_col_sum(
    const __nv_bfloat16* __restrict__ mid_in,
    const uint8_t* __restrict__ w2_col,
    const uint8_t* __restrict__ s2_col,
    const int32_t* __restrict__ topk_ids,
    __nv_bfloat16* __restrict__ out_latent,
    uint32_t T, uint32_t top_k, uint32_t latent_dim, uint32_t inter_dim)
{
    const uint32_t tok = blockIdx.y;
    if (tok >= T) return;

    const uint32_t tid     = threadIdx.x;
    const uint32_t warp_id = tid >> 5;
    const uint32_t lane    = tid & 31u;
    const uint32_t d_base  = blockIdx.x * 64u;
    const uint32_t d0      = d_base + lane * 2u;
    const bool     v_lane  = (d0 < latent_dim);
    const uint32_t half_d  = latent_dim >> 1;
    const uint32_t n_blk32 = inter_dim >> 5;
    const uint64_t l2_pol  = l2_evict_first_policy();

    __shared__ float s_red[4u][64u];
    float total = 0.0f;

    for (uint32_t r = 0u; r < top_k; ++r) {
        if (r > 0u) __syncthreads();
        const int32_t  e   = topk_ids[(size_t)tok * top_k + r];
        const uint8_t* w_e = w2_col + (size_t)e * inter_dim * half_d + (v_lane ? (d0 >> 1) : 0u);
        const uint8_t* s_e = s2_col + (size_t)e * n_blk32 * latent_dim + (v_lane ? d0 : 0u);
        float a0, a1;
        m5_col_sparse_tile_1tok(
            reinterpret_cast<const uint16_t*>(mid_in + ((size_t)tok * top_k + r) * inter_dim),
            w_e, s_e, n_blk32, latent_dim, half_d, warp_id, lane, v_lane, l2_pol, a0, a1);
        s_red[warp_id][lane * 2u + 0u] = a0;
        s_red[warp_id][lane * 2u + 1u] = a1;
        __syncthreads();
        if (tid < 64u) {
            const float sum = (s_red[0u][tid] + s_red[1u][tid]) + (s_red[2u][tid] + s_red[3u][tid]);
            total += __bfloat162float(__float2bfloat16_rn(sum));
        }
    }
    if (tid < 64u) {
        const uint32_t d = d_base + tid;
        if (d < latent_dim) {
            out_latent[(size_t)tok * latent_dim + d] = __float2bfloat16_rn(total);
        }
    }
}

} /* anonymous namespace */

void launch_m5_transpose_mxfp4_down_to_col(
    const uint8_t* src_w,
    const uint8_t* src_s,
    uint8_t* dst_w,
    uint8_t* dst_s,
    uint32_t n_experts,
    uint32_t latent_dim,
    uint32_t inter_dim,
    cudaStream_t stream)
{
    if (!src_w || !src_s || !dst_w || !dst_s || n_experts == 0u || latent_dim == 0u || inter_dim == 0u) return;
    if ((latent_dim & 63u) != 0u || (inter_dim & 63u) != 0u) return;

    if ((latent_dim & 127u) == 0u && (inter_dim & 127u) == 0u &&
        (((uintptr_t)src_w | (uintptr_t)dst_w) & 3u) == 0u) {
        const dim3 w_grid(latent_dim >> 7, inter_dim >> 7, n_experts);
        k_m5_transpose_mxfp4_down_w_to_col_128<<<w_grid, 256u, 0, stream>>>(
            src_w, dst_w, latent_dim, inter_dim);
    } else {
        const dim3 w_grid(latent_dim >> 6, inter_dim >> 6, n_experts);
        k_m5_transpose_mxfp4_down_w_to_col<<<w_grid, 256u, 0, stream>>>(
            src_w, dst_w, latent_dim, inter_dim);
    }

    const uint32_t KG = inter_dim >> 5;
    const dim3 s_grid((KG + 31u) >> 5, (latent_dim + 31u) >> 5, n_experts);
    k_m5_transpose_mxfp4_down_s_to_col<<<s_grid, 256u, 0, stream>>>(
        src_s, dst_s, latent_dim, KG);
}

/* ============================================================================
 * Host Launchers
 * ============================================================================ */

void launch_m5_moe_router(
    const __nv_bfloat16* x_routed,
    const __nv_bfloat16* gate_w,
    const float* gate_w_fp32,
    const float* e_score_bias,
    int32_t* topk_ids,
    float* topk_weights,
    uint32_t T, uint32_t H, uint32_t E, uint32_t top_k,
    float routed_scale,
    M5RouterBiasSpace bias_space,
    cudaStream_t stream)
{
    if (T == 0u || E == 0u || top_k == 0u) return;
    if (T >= 16u && try_launch_m5_moe_router_prefill_tc(
            x_routed, gate_w, gate_w_fp32, e_score_bias,
            topk_ids, topk_weights, T, H, E, top_k,
            routed_scale, bias_space, stream)) {
        return;
    }

    /* 48-SM Saturating Multi-Block Split-E Router (100% CUDA Graph safe via static device scratch). */
    if (E >= 64u && E <= M5_SPLIT_ROUTER_MAX_E &&
        T <= M5_SPLIT_ROUTER_MAX_T && top_k <= M5_SPLIT_ROUTER_MAX_K) {
        const uint32_t grid_x = (E + 3u) / 4u;
        const bool vec8_ok =
            ((H & 7u) == 0u) && (H > 0u) &&
            ((((uintptr_t)x_routed) & 15u) == 0u) &&
            (gate_w_fp32 ? ((((uintptr_t)gate_w_fp32) & 15u) == 0u)
                         : ((((uintptr_t)gate_w) & 15u) == 0u));
        const size_t row_bytes = (size_t)((H + 7u) & ~7u) * sizeof(__nv_bfloat16);
        uint32_t router_split_k = 1u;

        /* Single-pass SM121 HMMA.16816 BF16->FP32 Router for T=5..32 (1x gate_w read, 128 CTAs across 48 SMs!).
         * T=1..4 (AR & MTP-3 verify) keep exact IEEE-754 FMA parity with T=1 AR (0.00000 KL + 100% AR==MTP-3). */
        const bool can_hmma_bf16 =
            (gate_w_fp32 == nullptr) && (gate_w != nullptr) &&
            (T >= 5u && T <= 32u) && (E <= 512u) &&
            ((H & 127u) == 0u) && (H >= 128u) &&
            ((((uintptr_t)x_routed | (uintptr_t)gate_w) & 15u) == 0u);

        if (can_hmma_bf16) {
            const uint64_t cap_elems = (uint64_t)M5_SPLIT_ROUTER_MAX_T * M5_SPLIT_ROUTER_MAX_E;
            if ((H & 511u) == 0u && 4ull * (uint64_t)T * E <= cap_elems) {
                router_split_k = 4u;
            } else if ((H % 384u) == 0u && 3ull * (uint64_t)T * E <= cap_elems) {
                router_split_k = 3u;
            } else if ((H & 255u) == 0u && 2ull * (uint64_t)T * E <= cap_elems) {
                router_split_k = 2u;
            } else {
                router_split_k = 1u;
            }
            const dim3 hmma_grid((E + 15u) / 16u, router_split_k);
            if (T <= 8u) {
                m5_launch_pdl(k_m5_moe_router_hmma_bf16<8u>, hmma_grid, dim3(128u), 0, stream,
                    x_routed, gate_w, T, H, E);
            } else if (T <= 16u) {
                m5_launch_pdl(k_m5_moe_router_hmma_bf16<16u>, hmma_grid, dim3(128u), 0, stream,
                    x_routed, gate_w, T, H, E);
            } else {
                m5_launch_pdl(k_m5_moe_router_hmma_bf16<32u>, hmma_grid, dim3(128u), 0, stream,
                    x_routed, gate_w, T, H, E);
            }
        } else if (vec8_ok && T == 1u && row_bytes <= M5_ROUTER_SMEM_CAP) {
            m5_launch_pdl(k_m5_moe_router_gemv_smem<1u>, dim3(grid_x, 1u), dim3(128u), row_bytes, stream,
                x_routed, gate_w, gate_w_fp32, T, H, E);
        } else if (vec8_ok && T <= 4u && (size_t)T * row_bytes <= M5_ROUTER_SMEM_CAP) {
            m5_launch_pdl(k_m5_moe_router_gemv_smem<4u>, dim3(grid_x, 1u), dim3(128u), (size_t)T * row_bytes, stream,
                x_routed, gate_w, gate_w_fp32, T, H, E);
        } else if (vec8_ok && T <= 8u && ((H & 1023u) == 0u)) {
            m5_launch_pdl(k_m5_moe_router_gemv_ktile<8u, 1024u>, dim3(grid_x, 1u), dim3(128u), 0, stream,
                x_routed, gate_w, gate_w_fp32, T, H, E);
        } else if (vec8_ok && ((H & 511u) == 0u)) {
            const uint32_t grid_y = (T + 15u) / 16u;
            m5_launch_pdl(k_m5_moe_router_gemv_ktile<16u, 512u>, dim3(grid_x, grid_y), dim3(128u), 0, stream,
                x_routed, gate_w, gate_w_fp32, T, H, E);
        } else {
            if (T >= 2u && (size_t)std::min(T, 4u) * row_bytes <= M5_ROUTER_SMEM_CAP) {
                const uint32_t tt_cap = std::min(T, 4u);
                const uint32_t grid_y = (T + 3u) / 4u;
                const size_t   smem_b = (size_t)tt_cap * row_bytes;
                m5_launch_pdl(k_m5_moe_router_gemv_split<4u>, dim3(grid_x, grid_y), dim3(128u), smem_b, stream,
                    x_routed, gate_w, gate_w_fp32, T, H, E, true);
            } else {
                const bool   use_smem = (row_bytes <= M5_ROUTER_SMEM_CAP);
                const size_t smem_b   = use_smem ? row_bytes : 0u;
                m5_launch_pdl(k_m5_moe_router_gemv_split<1u>, dim3(grid_x, T), dim3(128u), smem_b, stream,
                    x_routed, gate_w, gate_w_fp32, T, H, E, use_smem);
            }
        }

        if (E <= 512u && T <= 4u) {
            if (router_split_k == 4u) {
                m5_launch_pdl(k_m5_moe_router_topk_finalize_128<4u>, dim3(T), dim3(128u), 0, stream,
                    e_score_bias, topk_ids, topk_weights, T, E, top_k,
                    routed_scale, (uint32_t)bias_space);
            } else if (router_split_k == 3u) {
                m5_launch_pdl(k_m5_moe_router_topk_finalize_128<3u>, dim3(T), dim3(128u), 0, stream,
                    e_score_bias, topk_ids, topk_weights, T, E, top_k,
                    routed_scale, (uint32_t)bias_space);
            } else if (router_split_k == 2u) {
                m5_launch_pdl(k_m5_moe_router_topk_finalize_128<2u>, dim3(T), dim3(128u), 0, stream,
                    e_score_bias, topk_ids, topk_weights, T, E, top_k,
                    routed_scale, (uint32_t)bias_space);
            } else {
                m5_launch_pdl(k_m5_moe_router_topk_finalize_128<1u>, dim3(T), dim3(128u), 0, stream,
                    e_score_bias, topk_ids, topk_weights, T, E, top_k,
                    routed_scale, (uint32_t)bias_space);
            }
        } else if (E <= 512u) {
            if (router_split_k == 4u) {
                m5_launch_pdl(k_m5_moe_router_topk_finalize_warp32<4u>, dim3(T), dim3(32u), 0, stream,
                    e_score_bias, topk_ids, topk_weights, T, E, top_k,
                    routed_scale, (uint32_t)bias_space);
            } else if (router_split_k == 3u) {
                m5_launch_pdl(k_m5_moe_router_topk_finalize_warp32<3u>, dim3(T), dim3(32u), 0, stream,
                    e_score_bias, topk_ids, topk_weights, T, E, top_k,
                    routed_scale, (uint32_t)bias_space);
            } else if (router_split_k == 2u) {
                m5_launch_pdl(k_m5_moe_router_topk_finalize_warp32<2u>, dim3(T), dim3(32u), 0, stream,
                    e_score_bias, topk_ids, topk_weights, T, E, top_k,
                    routed_scale, (uint32_t)bias_space);
            } else {
                m5_launch_pdl(k_m5_moe_router_topk_finalize_warp32<1u>, dim3(T), dim3(32u), 0, stream,
                    e_score_bias, topk_ids, topk_weights, T, E, top_k,
                    routed_scale, (uint32_t)bias_space);
            }
        } else {
            const size_t topk_smem = (size_t)E * sizeof(float);
            m5_launch_pdl(k_m5_moe_router_topk_finalize, dim3(T), dim3(32u), topk_smem, stream,
                e_score_bias, topk_ids, topk_weights, T, E, top_k,
                routed_scale, (uint32_t)bias_space);
        }
        return;
    }

    const size_t smem_bytes = (size_t)E * 2u * sizeof(float);
    m5_launch_pdl(k_m5_moe_router, dim3(T), dim3(256u), smem_bytes, stream,
        x_routed, gate_w, gate_w_fp32, e_score_bias,
        topk_ids, topk_weights, T, H, E, top_k,
        routed_scale, (uint32_t)bias_space);
}

void launch_m5_routed_experts(
    const __nv_bfloat16* x_latent,
    const M5ExpertWeights& experts,
    const int32_t* topk_ids,
    const float* topk_weights,
    __nv_bfloat16* out_latent,
    __nv_bfloat16* mid_scratch,
    float* acc_scratch,
    uint32_t T, uint32_t top_k,
    float clamp_val,
    cudaStream_t stream)
{
    if (T == 0u || top_k == 0u) return;

    const int  w23c_mode = m5_moe_w23c_opt_mode();
    const bool w23c_opt  = (w23c_mode > 0);

    /* Dispatch non-captured MXFP4 MoE prefill to token-grouped SM121 TC GEMM.
     * When sparse w2_col + Wave 23C is active, keep T <= 32 on sparse dedup_persist
     * (skips 80-90% of W2 DRAM reads vs dense prefill TC at T=16..32!). */
    const uint32_t prefill_tc_min_t = (w23c_opt && experts.down_col_major) ? 33u : 16u;
    if (T >= prefill_tc_min_t && experts.format == M5_WEIGHT_MXFP4 &&
        try_launch_m5_routed_experts_mxfp4_prefill_tc(
            x_latent, experts, topk_ids, topk_weights,
            out_latent, mid_scratch, acc_scratch,
            T, top_k, clamp_val, stream)) {
        return;
    }

    /* T = 2..32 Active-Expert Deduplicated MXFP4 MoE (MTP-3 verify & c2..c32 batched serving graphs;
     * 100% CUDA Graph safe via fixed-grid early-exit & static device dedup scratch). */
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    const bool is_stream_capturing =
        (cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess &&
         cap_st != cudaStreamCaptureStatusNone);

    const bool can_dedup_mxfp4 =
        (T >= 2u && T <= M5_DEDUP_MAX_T) &&
        (T < prefill_tc_min_t || is_stream_capturing) &&
        (experts.format == M5_WEIGHT_MXFP4) &&
        (top_k <= M5_DEDUP_MAX_TOPK) &&
        (T * top_k <= M5_DEDUP_MAX_U) &&
        (experts.n_experts > 0u && experts.n_experts <= M5_DEDUP_MAX_E) &&
        (experts.latent_dim > 0u && (experts.latent_dim & 31u) == 0u) &&
        (experts.inter_dim  > 0u && (experts.inter_dim  & 31u) == 0u) &&
        (x_latent != nullptr && experts.up_data != nullptr && experts.up_scale != nullptr &&
         experts.down_data != nullptr && experts.down_scale != nullptr &&
         topk_ids != nullptr && topk_weights != nullptr &&
         out_latent != nullptr && mid_scratch != nullptr && acc_scratch != nullptr) &&
        ((((uintptr_t)x_latent | (uintptr_t)experts.up_data | (uintptr_t)experts.down_data |
           (uintptr_t)mid_scratch) & 15u) == 0u);

    if (can_dedup_mxfp4) {
        const uint32_t max_tiles = T * top_k;
        const bool can_simt256_up =
            ((experts.latent_dim & 255u) == 0u) && (experts.latent_dim > 0u) &&
            ((((uintptr_t)experts.up_data) & 31u) == 0u);
        const bool can_simt256_dn =
            ((experts.inter_dim & 63u) == 0u) && (experts.inter_dim > 0u) &&
            ((((uintptr_t)experts.down_data) & 31u) == 0u);
        const bool can_col_d128 =
            w23c_opt && experts.down_col_major &&
            ((experts.latent_dim & 127u) == 0u) && (experts.latent_dim > 0u) &&
            ((experts.inter_dim  & 31u)  == 0u) && (experts.inter_dim  > 0u) &&
            ((((uintptr_t)experts.down_data)  & 1u) == 0u) &&
            ((((uintptr_t)experts.down_scale) & 3u) == 0u);
        const bool can_col_p256 =
            w23c_opt && experts.down_col_major &&
            ((w23c_mode == 2 && T >= 16u) || (w23c_mode == 1 && T >= 24u)) &&
            ((experts.latent_dim & 255u) == 0u) && (experts.latent_dim > 0u) &&
            ((experts.inter_dim  & 31u)  == 0u) && (experts.inter_dim  > 0u) &&
            ((((uintptr_t)experts.down_data)  & 3u) == 0u) &&
            ((((uintptr_t)experts.down_scale) & 7u) == 0u);
        const uint32_t up_nb64    = experts.latent_dim >> 6;
        const uint32_t up_b2_str  = up_nb64 + (((up_nb64 & 1u) == 0u) ? 1u : 0u);
        const size_t   up_smem_s1 = (size_t)8u * up_b2_str * sizeof(uint4);
        const size_t   up_smem_m4 = (size_t)4u * up_smem_s1;
        const bool can_simt256 =
            can_simt256_up && can_simt256_dn && (up_smem_m4 <= M5_DEDUP_SMEM_CAP);

        const bool can_t4_exact =
            (T <= 4u) &&
            ((experts.latent_dim & 255u) == 0u) && (experts.latent_dim > 0u) &&
            ((experts.inter_dim  & 31u)  == 0u) && (experts.inter_dim  > 0u);
        const uint32_t up_nb_t4 = experts.latent_dim >> 5;
        const uint32_t up_bs_t4 = up_nb_t4 + (((up_nb_t4 & 7u) == 0u) ? 2u : 0u);
        const size_t   up_smem_t4 = (size_t)T * 4u * up_bs_t4 * sizeof(uint4);

        if (can_t4_exact && up_smem_t4 <= M5_DEDUP_SMEM_CAP) {
            m5_launch_pdl(k_m5_moe_dedup_small_t, dim3(1u), dim3(256u), 0, stream,
                topk_ids, topk_weights, acc_scratch,
                T, top_k, experts.n_experts, experts.latent_dim, T, 0u, 0u, 0u);

            const dim3 up_grid((experts.inter_dim  + 31u) / 32u, max_tiles);
            m5_launch_pdl(k_m5_expert_up_mxfp4_dedup_t4, up_grid, dim3(128u), up_smem_t4, stream,
                x_latent,
                reinterpret_cast<const uint8_t*>(experts.up_data), experts.up_scale,
                mid_scratch, experts.latent_dim, experts.inter_dim, clamp_val);
            if (can_col_d128) {
                const dim3 dn_grid(experts.latent_dim >> 7, max_tiles);
                m5_launch_pdl(k_m5_expert_down_mxfp4_col_dedup_t4_d128, dn_grid, dim3(128u), 0, stream,
                    mid_scratch,
                    reinterpret_cast<const uint8_t*>(experts.down_data), experts.down_scale,
                    acc_scratch, experts.latent_dim, experts.inter_dim);
            } else if (experts.down_col_major) {
                const dim3 dn_grid((experts.latent_dim + 63u) / 64u, max_tiles);
                m5_launch_pdl(k_m5_expert_down_mxfp4_col_dedup_t4, dn_grid, dim3(128u), 0, stream,
                    mid_scratch,
                    reinterpret_cast<const uint8_t*>(experts.down_data), experts.down_scale,
                    acc_scratch, experts.latent_dim, experts.inter_dim);
            } else {
                const dim3 dn_grid((experts.latent_dim + 7u)  / 8u,  max_tiles);
                m5_launch_pdl(k_m5_expert_down_mxfp4_dedup_t4, dn_grid, dim3(128u), 0, stream,
                    mid_scratch,
                    reinterpret_cast<const uint8_t*>(experts.down_data), experts.down_scale,
                    acc_scratch, experts.latent_dim, experts.inter_dim);
            }

            const uint32_t total_out = T * experts.latent_dim;
            const uint32_t cast_grid = (((total_out >> 2) + 1u) + 255u) / 256u;
            m5_launch_pdl(k_m5_moe_acc_f32_to_bf16, dim3(cast_grid), dim3(256u), 0, stream,
                acc_scratch, out_latent, total_out);
            return;
        }

        const bool can_hmma = ((experts.latent_dim & 127u) == 0u) && ((experts.inter_dim & 127u) == 0u);

        if (can_hmma) {
            const uint32_t tile_n  = (T <= 8u) ? 8u : 16u;
            const bool     up_k256 = ((experts.latent_dim & 255u) == 0u) && ((((uintptr_t)experts.up_data)   & 31u) == 0u);
            const bool     dn_k256 = ((experts.inter_dim  & 255u) == 0u) && ((((uintptr_t)experts.down_data) & 31u) == 0u);

            if (can_simt256) {
                const uint32_t up_nm  = (experts.inter_dim  + 63u) >> 6;
                const uint32_t dn_nm  = can_col_p256
                                            ? (experts.latent_dim >> 8)
                                            : (can_col_d128
                                                   ? (experts.latent_dim >> 7)
                                                   : (experts.down_col_major
                                                          ? ((experts.latent_dim + 63u) >> 6)
                                                          : ((experts.latent_dim + 15u) >> 4)));
                const size_t   up_hmma_smem = (size_t)2u * tile_n * ((up_k256 ? 256u : 128u) >> 3) * sizeof(uint4);
                const size_t   up_smem_dyn  = std::max(up_hmma_smem, up_smem_m4);
                const uint32_t up_grid      = std::min(192u, std::max(1u, max_tiles * up_nm));
                const uint32_t dn_grid      = std::min(192u, std::max(1u, max_tiles * dn_nm));
                const uint32_t dedup_grid   = (T >= 8u) ? 8u : 4u;

                m5_launch_pdl(k_m5_moe_dedup_small_t, dim3(dedup_grid), dim3(256u), 0, stream,
                    topk_ids, topk_weights, acc_scratch,
                    T, top_k, experts.n_experts, experts.latent_dim, tile_n, 2u, up_grid, dn_grid);

                /* Stage 1: Single Persistent Dynamic-M Up-Proj */
                if (tile_n == 8u) {
                    if (up_k256) {
                        m5_launch_pdl(k_m5_expert_up_mxfp4_persist<8, 256, true>, dim3(up_grid), dim3(128u), up_smem_dyn, stream,
                            x_latent, reinterpret_cast<const uint8_t*>(experts.up_data), experts.up_scale,
                            mid_scratch, experts.latent_dim, experts.inter_dim, clamp_val);
                    } else {
                        m5_launch_pdl(k_m5_expert_up_mxfp4_persist<8, 128, true>, dim3(up_grid), dim3(128u), up_smem_dyn, stream,
                            x_latent, reinterpret_cast<const uint8_t*>(experts.up_data), experts.up_scale,
                            mid_scratch, experts.latent_dim, experts.inter_dim, clamp_val);
                    }
                } else {
                    if (up_k256) {
                        m5_launch_pdl(k_m5_expert_up_mxfp4_persist<16, 256, true>, dim3(up_grid), dim3(128u), up_smem_dyn, stream,
                            x_latent, reinterpret_cast<const uint8_t*>(experts.up_data), experts.up_scale,
                            mid_scratch, experts.latent_dim, experts.inter_dim, clamp_val);
                    } else {
                        m5_launch_pdl(k_m5_expert_up_mxfp4_persist<16, 128, true>, dim3(up_grid), dim3(128u), up_smem_dyn, stream,
                            x_latent, reinterpret_cast<const uint8_t*>(experts.up_data), experts.up_scale,
                            mid_scratch, experts.latent_dim, experts.inter_dim, clamp_val);
                    }
                }

                /* Stage 2: Single Persistent Dynamic-M Down-Proj */
                if (can_col_p256) {
                    if (tile_n == 8u) {
                        m5_launch_pdl(k_m5_expert_down_mxfp4_col_persist256<8, true>, dim3(dn_grid), dim3(128u), 0, stream,
                            mid_scratch, reinterpret_cast<const uint8_t*>(experts.down_data), experts.down_scale,
                            acc_scratch, experts.latent_dim, experts.inter_dim);
                    } else {
                        m5_launch_pdl(k_m5_expert_down_mxfp4_col_persist256<16, true>, dim3(dn_grid), dim3(128u), 0, stream,
                            mid_scratch, reinterpret_cast<const uint8_t*>(experts.down_data), experts.down_scale,
                            acc_scratch, experts.latent_dim, experts.inter_dim);
                    }
                } else if (can_col_d128) {
                    if (tile_n == 8u) {
                        m5_launch_pdl(k_m5_expert_down_mxfp4_col_persist128<8>, dim3(dn_grid), dim3(128u), 0, stream,
                            mid_scratch, reinterpret_cast<const uint8_t*>(experts.down_data), experts.down_scale,
                            acc_scratch, experts.latent_dim, experts.inter_dim);
                    } else {
                        m5_launch_pdl(k_m5_expert_down_mxfp4_col_persist128<16>, dim3(dn_grid), dim3(128u), 0, stream,
                            mid_scratch, reinterpret_cast<const uint8_t*>(experts.down_data), experts.down_scale,
                            acc_scratch, experts.latent_dim, experts.inter_dim);
                    }
                } else if (experts.down_col_major) {
                    if (tile_n == 8u) {
                        m5_launch_pdl(k_m5_expert_down_mxfp4_col_persist<8>, dim3(dn_grid), dim3(128u), 0, stream,
                            mid_scratch, reinterpret_cast<const uint8_t*>(experts.down_data), experts.down_scale,
                            acc_scratch, experts.latent_dim, experts.inter_dim);
                    } else {
                        m5_launch_pdl(k_m5_expert_down_mxfp4_col_persist<16>, dim3(dn_grid), dim3(128u), 0, stream,
                            mid_scratch, reinterpret_cast<const uint8_t*>(experts.down_data), experts.down_scale,
                            acc_scratch, experts.latent_dim, experts.inter_dim);
                    }
                } else if (tile_n == 8u) {
                    if (dn_k256) {
                        m5_launch_pdl(k_m5_expert_down_mxfp4_persist<8, 256, true>, dim3(dn_grid), dim3(128u), 0, stream,
                            mid_scratch, reinterpret_cast<const uint8_t*>(experts.down_data), experts.down_scale,
                            acc_scratch, experts.latent_dim, experts.inter_dim);
                    } else {
                        m5_launch_pdl(k_m5_expert_down_mxfp4_persist<8, 128, true>, dim3(dn_grid), dim3(128u), 0, stream,
                            mid_scratch, reinterpret_cast<const uint8_t*>(experts.down_data), experts.down_scale,
                            acc_scratch, experts.latent_dim, experts.inter_dim);
                    }
                } else {
                    if (dn_k256) {
                        m5_launch_pdl(k_m5_expert_down_mxfp4_persist<16, 256, true>, dim3(dn_grid), dim3(128u), 0, stream,
                            mid_scratch, reinterpret_cast<const uint8_t*>(experts.down_data), experts.down_scale,
                            acc_scratch, experts.latent_dim, experts.inter_dim);
                    } else {
                        m5_launch_pdl(k_m5_expert_down_mxfp4_persist<16, 128, true>, dim3(dn_grid), dim3(128u), 0, stream,
                            mid_scratch, reinterpret_cast<const uint8_t*>(experts.down_data), experts.down_scale,
                            acc_scratch, experts.latent_dim, experts.inter_dim);
                    }
                }

                const uint32_t total_out = T * experts.latent_dim;
                const uint32_t cast_grid = (((total_out >> 2) + 1u) + 255u) / 256u;
                m5_launch_pdl(k_m5_moe_acc_f32_to_bf16, dim3(cast_grid), dim3(256u), 0, stream,
                    acc_scratch, out_latent, total_out);
                return;
            }

            /* 1-bucket HMMA fallback for synthetic shapes not eligible for 256-bit SIMT (e.g., latent_dim=128). */
            k_m5_moe_dedup_small_t<<<1u, 256u, 0, stream>>>(
                topk_ids, topk_weights, acc_scratch,
                T, top_k, experts.n_experts, experts.latent_dim, tile_n, 0u);

            const dim3 up_grid((experts.inter_dim  + 63u) / 64u, max_tiles);
            const dim3 dn_grid((experts.latent_dim + 63u) / 64u, max_tiles);

            if (tile_n == 8u) {
                if (up_k256) {
                    k_m5_expert_up_mxfp4_hmma<8, 256><<<up_grid, 128u, 0, stream>>>(
                        x_latent,
                        reinterpret_cast<const uint8_t*>(experts.up_data), experts.up_scale,
                        mid_scratch, experts.latent_dim, experts.inter_dim, clamp_val);
                } else {
                    k_m5_expert_up_mxfp4_hmma<8, 128><<<up_grid, 128u, 0, stream>>>(
                        x_latent,
                        reinterpret_cast<const uint8_t*>(experts.up_data), experts.up_scale,
                        mid_scratch, experts.latent_dim, experts.inter_dim, clamp_val);
                }
                if (experts.down_col_major) {
                    k_m5_expert_down_mxfp4_col_dedup_generic<<<dn_grid, 128u, 0, stream>>>(
                        mid_scratch,
                        reinterpret_cast<const uint8_t*>(experts.down_data), experts.down_scale,
                        acc_scratch, experts.latent_dim, experts.inter_dim);
                } else if (dn_k256) {
                    k_m5_expert_down_mxfp4_hmma<8, 256><<<dn_grid, 128u, 0, stream>>>(
                        mid_scratch,
                        reinterpret_cast<const uint8_t*>(experts.down_data), experts.down_scale,
                        acc_scratch, experts.latent_dim, experts.inter_dim);
                } else {
                    k_m5_expert_down_mxfp4_hmma<8, 128><<<dn_grid, 128u, 0, stream>>>(
                        mid_scratch,
                        reinterpret_cast<const uint8_t*>(experts.down_data), experts.down_scale,
                        acc_scratch, experts.latent_dim, experts.inter_dim);
                }
            } else {
                if (up_k256) {
                    k_m5_expert_up_mxfp4_hmma<16, 256><<<up_grid, 128u, 0, stream>>>(
                        x_latent,
                        reinterpret_cast<const uint8_t*>(experts.up_data), experts.up_scale,
                        mid_scratch, experts.latent_dim, experts.inter_dim, clamp_val);
                } else {
                    k_m5_expert_up_mxfp4_hmma<16, 128><<<up_grid, 128u, 0, stream>>>(
                        x_latent,
                        reinterpret_cast<const uint8_t*>(experts.up_data), experts.up_scale,
                        mid_scratch, experts.latent_dim, experts.inter_dim, clamp_val);
                }
                if (experts.down_col_major) {
                    k_m5_expert_down_mxfp4_col_dedup_generic<<<dn_grid, 128u, 0, stream>>>(
                        mid_scratch,
                        reinterpret_cast<const uint8_t*>(experts.down_data), experts.down_scale,
                        acc_scratch, experts.latent_dim, experts.inter_dim);
                } else if (dn_k256) {
                    k_m5_expert_down_mxfp4_hmma<16, 256><<<dn_grid, 128u, 0, stream>>>(
                        mid_scratch,
                        reinterpret_cast<const uint8_t*>(experts.down_data), experts.down_scale,
                        acc_scratch, experts.latent_dim, experts.inter_dim);
                } else {
                    k_m5_expert_down_mxfp4_hmma<16, 128><<<dn_grid, 128u, 0, stream>>>(
                        mid_scratch,
                        reinterpret_cast<const uint8_t*>(experts.down_data), experts.down_scale,
                        acc_scratch, experts.latent_dim, experts.inter_dim);
                }
            }

            const uint32_t total_out = T * experts.latent_dim;
            const uint32_t cast_grid = (((total_out >> 2) + 1u) + 255u) / 256u;
            k_m5_moe_acc_f32_to_bf16<<<cast_grid, 256u, 0, stream>>>(
                acc_scratch, out_latent, total_out);
            return;
        }

        const size_t up_row_bytes = (size_t)experts.latent_dim * sizeof(__nv_bfloat16);
        const size_t dn_row_bytes = (size_t)experts.inter_dim  * sizeof(__nv_bfloat16);
        if (up_row_bytes <= M5_DEDUP_SMEM_CAP && dn_row_bytes <= M5_DEDUP_SMEM_CAP) {
            uint32_t tile_n = std::min(T, 4u);
            while (tile_n > 1u && ((size_t)tile_n * up_row_bytes > M5_DEDUP_SMEM_CAP ||
                                   (size_t)tile_n * dn_row_bytes > M5_DEDUP_SMEM_CAP)) {
                --tile_n;
            }
            const size_t   up_smem   = (size_t)tile_n * up_row_bytes;
            const size_t   dn_smem   = (size_t)tile_n * dn_row_bytes;

            k_m5_moe_dedup_small_t<<<1u, 256u, 0, stream>>>(
                topk_ids, topk_weights, acc_scratch,
                T, top_k, experts.n_experts, experts.latent_dim, tile_n, 0u);

            const dim3 up_grid((experts.inter_dim  + 7u) / 8u, max_tiles);
            const dim3 dn_grid((experts.latent_dim + 7u) / 8u, max_tiles);
            k_m5_expert_up_mxfp4_dedup_simt<<<up_grid, 128u, up_smem, stream>>>(
                x_latent,
                reinterpret_cast<const uint8_t*>(experts.up_data), experts.up_scale,
                mid_scratch, experts.latent_dim, experts.inter_dim, clamp_val);
            if (experts.down_col_major) {
                const dim3 dn_col_grid((experts.latent_dim + 63u) / 64u, max_tiles);
                k_m5_expert_down_mxfp4_col_dedup_generic<<<dn_col_grid, 128u, 0, stream>>>(
                    mid_scratch,
                    reinterpret_cast<const uint8_t*>(experts.down_data), experts.down_scale,
                    acc_scratch, experts.latent_dim, experts.inter_dim);
            } else {
                k_m5_expert_down_mxfp4_dedup_simt<<<dn_grid, 128u, dn_smem, stream>>>(
                    mid_scratch,
                    reinterpret_cast<const uint8_t*>(experts.down_data), experts.down_scale,
                    acc_scratch, experts.latent_dim, experts.inter_dim);
            }

            const uint32_t total_out = T * experts.latent_dim;
            const uint32_t cast_grid = (((total_out >> 2) + 1u) + 255u) / 256u;
            k_m5_moe_acc_f32_to_bf16<<<cast_grid, 256u, 0, stream>>>(
                acc_scratch, out_latent, total_out);
            return;
        }
    }

    (void)acc_scratch; /* Deterministic sorted-order path needs zero atomic scratch */

    const auto smem_bytes_for_k = [&](uint32_t K, bool is_mxfp4) -> size_t {
        if (is_mxfp4 && ((K & 31u) == 0u)) {
            const uint32_t nb = K >> 5;
            const uint32_t bs = nb + (((nb & 7u) == 0u) ? 2u : 0u);
            return (size_t)4u * bs * sizeof(uint4);
        }
        return (((size_t)K + 7u) & ~7u) * sizeof(__nv_bfloat16);
    };

    const bool   is_mxfp4    = (experts.format == M5_WEIGHT_MXFP4);
    const size_t up_smem_req = smem_bytes_for_k(experts.latent_dim, is_mxfp4);
    const size_t dn_smem_req = smem_bytes_for_k(experts.inter_dim,  is_mxfp4);
    const bool   up_use_smem = (experts.latent_dim <= M5_MOE_SMEM_MAX_ELEMS) && (up_smem_req <= M5_DEDUP_SMEM_CAP);
    const bool   dn_use_smem = (experts.inter_dim  <= M5_MOE_SMEM_MAX_ELEMS) && (dn_smem_req <= M5_DEDUP_SMEM_CAP);
    const size_t up_smem     = up_use_smem ? up_smem_req : 0u;
    const size_t dn_smem     = dn_use_smem ? dn_smem_req : 0u;

    dim3 up_grid_8((experts.inter_dim + 7u) / 8u, T * top_k);
    dim3 up_grid_16((experts.inter_dim + 15u) / 16u, T * top_k);
    dim3 dn_grid((experts.latent_dim + 7u) / 8u, T);
    dim3 block(128u);

    auto dispatch = [&](auto fmt_tag) {
        constexpr M5WeightFormat FMT = decltype(fmt_tag)::value;
        if constexpr (FMT == M5_WEIGHT_MXFP4) {
            const bool up_sub8_ok =
                up_use_smem &&
                ((experts.latent_dim & 255u) == 0u) && (experts.latent_dim > 0u) &&
                ((((uintptr_t)x_latent | (uintptr_t)experts.up_data) & 15u) == 0u);
            if (up_sub8_ok) {
                const dim3 up_grid_32((experts.inter_dim + 31u) / 32u, T * top_k);
                m5_launch_pdl(k_m5_expert_up_mxfp4_sub8, up_grid_32, block, up_smem, stream,
                    x_latent, reinterpret_cast<const uint8_t*>(experts.up_data), experts.up_scale,
                    topk_ids, topk_weights, mid_scratch, T, top_k,
                    experts.latent_dim, experts.inter_dim, clamp_val);
            } else if (up_use_smem) {
                k_m5_expert_up_mxfp4<true><<<up_grid_16, block, up_smem, stream>>>(
                    x_latent, reinterpret_cast<const uint8_t*>(experts.up_data), experts.up_scale,
                    topk_ids, topk_weights, mid_scratch, T, top_k,
                    experts.latent_dim, experts.inter_dim, clamp_val);
            } else {
                k_m5_expert_up_mxfp4<false><<<up_grid_16, block, 0, stream>>>(
                    x_latent, reinterpret_cast<const uint8_t*>(experts.up_data), experts.up_scale,
                    topk_ids, topk_weights, mid_scratch, T, top_k,
                    experts.latent_dim, experts.inter_dim, clamp_val);
            }

            const bool dn_t1_splitr_ok =
                (T == 1u) && (experts.down_col_major || dn_use_smem) &&
                (top_k <= M5_DEDUP_MAX_TOPK) &&
                (experts.latent_dim <= M5_T1_DOWN_MAX_LATENT) &&
                ((experts.inter_dim & 31u) == 0u) && (experts.inter_dim > 0u) &&
                ((((uintptr_t)mid_scratch | (uintptr_t)experts.down_data) & 15u) == 0u);
            if (dn_t1_splitr_ok && experts.down_col_major) {
                constexpr uint32_t kT1ColSplitK = 8u;
                const bool splitk_fast_ok =
                    ((experts.latent_dim & 255u) == 0u) && (experts.latent_dim > 0u) &&
                    ((size_t)top_k * kT1ColSplitK * experts.latent_dim <=
                     (size_t)M5_SPLIT_ROUTER_MAX_T * M5_SPLIT_ROUTER_MAX_E) &&
                    ((((uintptr_t)experts.down_scale | (uintptr_t)out_latent) & 7u) == 0u);
                if (splitk_fast_ok) {
                    const dim3 s1_grid(experts.latent_dim >> 8, kT1ColSplitK, top_k);
                    m5_launch_pdl(k_m5_expert_down_mxfp4_col_t1_splitk_stage1<kT1ColSplitK>,
                        s1_grid, block, 0, stream,
                        mid_scratch, reinterpret_cast<const uint8_t*>(experts.down_data), experts.down_scale,
                        topk_ids, top_k, experts.latent_dim, experts.inter_dim);
                    const uint32_t red_v4   = experts.latent_dim >> 2;
                    const uint32_t red_grid = (red_v4 + 255u) / 256u;
                    m5_launch_pdl(k_m5_expert_down_mxfp4_col_t1_splitk_reduce<kT1ColSplitK>,
                        dim3(red_grid), dim3(256u), 0, stream,
                        out_latent, top_k, experts.latent_dim);
                } else {
                    const dim3 dn_s1_grid((experts.latent_dim + 63u) / 64u, top_k);
                    m5_launch_pdl(k_m5_expert_down_mxfp4_col_t1_stage1, dn_s1_grid, block, 0, stream,
                        mid_scratch, reinterpret_cast<const uint8_t*>(experts.down_data), experts.down_scale,
                        topk_ids, top_k, experts.latent_dim, experts.inter_dim);
                    const bool red_v8 = ((experts.latent_dim & 7u) == 0u) && (((uintptr_t)out_latent & 15u) == 0u);
                    const uint32_t red_n    = red_v8 ? (experts.latent_dim >> 3) : experts.latent_dim;
                    const uint32_t red_grid = (red_n + 255u) / 256u;
                    m5_launch_pdl(k_m5_expert_down_mxfp4_t1_reduce, dim3(red_grid), dim3(256u), 0, stream,
                        out_latent, top_k, experts.latent_dim);
                }
            } else if (experts.down_col_major) {
                const dim3 dn_col_grid((experts.latent_dim + 63u) / 64u, T);
                k_m5_expert_down_mxfp4_col_sum<<<dn_col_grid, block, 0, stream>>>(
                    mid_scratch, reinterpret_cast<const uint8_t*>(experts.down_data), experts.down_scale,
                    topk_ids, out_latent, T, top_k, experts.latent_dim, experts.inter_dim);
            } else if (dn_t1_splitr_ok) {
                const uint32_t nb64  = experts.inter_dim >> 6;
                const uint32_t bs2   = nb64 + (((nb64 & 7u) == 0u) ? 2u : 0u);
                const size_t   sm256 = ((experts.inter_dim & 63u) == 0u) ? ((size_t)8u * bs2 * sizeof(uint4)) : 0u;
                const size_t   dn_s1_smem = std::max(dn_smem, sm256);
                const dim3 dn_s1_grid((experts.latent_dim + 7u) / 8u, top_k);
                m5_launch_pdl(k_m5_expert_down_mxfp4_t1_stage1, dn_s1_grid, block, dn_s1_smem, stream,
                    mid_scratch, reinterpret_cast<const uint8_t*>(experts.down_data), experts.down_scale,
                    topk_ids, top_k, experts.latent_dim, experts.inter_dim);
                const bool red_v8 = ((experts.latent_dim & 7u) == 0u) && (((uintptr_t)out_latent & 15u) == 0u);
                const uint32_t red_n    = red_v8 ? (experts.latent_dim >> 3) : experts.latent_dim;
                const uint32_t red_grid = (red_n + 255u) / 256u;
                m5_launch_pdl(k_m5_expert_down_mxfp4_t1_reduce, dim3(red_grid), dim3(256u), 0, stream,
                    out_latent, top_k, experts.latent_dim);
            } else if (dn_use_smem) {
                m5_launch_pdl(k_m5_expert_down_sum<FMT, true>, dn_grid, block, dn_smem, stream,
                    mid_scratch, experts.down_data, experts.down_scale, experts.down_scale_f32, experts.down_scale2,
                    topk_ids, out_latent, T, top_k, experts.latent_dim, experts.inter_dim);
            } else {
                k_m5_expert_down_sum<FMT, false><<<dn_grid, block, 0, stream>>>(
                    mid_scratch, experts.down_data, experts.down_scale, experts.down_scale_f32, experts.down_scale2,
                    topk_ids, out_latent, T, top_k, experts.latent_dim, experts.inter_dim);
            }
        } else {
            if (up_use_smem) {
                m5_launch_pdl(k_m5_expert_up<FMT, true>, up_grid_8, block, up_smem, stream,
                    x_latent, experts.up_data, experts.up_scale, experts.up_scale_f32, experts.up_scale2,
                    topk_ids, topk_weights, mid_scratch, T, top_k,
                    experts.latent_dim, experts.inter_dim, clamp_val);
            } else {
                k_m5_expert_up<FMT, false><<<up_grid_8, block, 0, stream>>>(
                    x_latent, experts.up_data, experts.up_scale, experts.up_scale_f32, experts.up_scale2,
                    topk_ids, topk_weights, mid_scratch, T, top_k,
                    experts.latent_dim, experts.inter_dim, clamp_val);
            }
            if (dn_use_smem) {
                m5_launch_pdl(k_m5_expert_down_sum<FMT, true>, dn_grid, block, dn_smem, stream,
                    mid_scratch, experts.down_data, experts.down_scale, experts.down_scale_f32, experts.down_scale2,
                    topk_ids, out_latent, T, top_k, experts.latent_dim, experts.inter_dim);
            } else {
                k_m5_expert_down_sum<FMT, false><<<dn_grid, block, 0, stream>>>(
                    mid_scratch, experts.down_data, experts.down_scale, experts.down_scale_f32, experts.down_scale2,
                    topk_ids, out_latent, T, top_k, experts.latent_dim, experts.inter_dim);
            }
        }
    };

    switch (experts.format) {
        case M5_WEIGHT_BF16:
            dispatch(std::integral_constant<M5WeightFormat, M5_WEIGHT_BF16>{});
            break;
        case M5_WEIGHT_MXFP8:
            dispatch(std::integral_constant<M5WeightFormat, M5_WEIGHT_MXFP8>{});
            break;
        case M5_WEIGHT_NVFP4:
            dispatch(std::integral_constant<M5WeightFormat, M5_WEIGHT_NVFP4>{});
            break;
        case M5_WEIGHT_MXFP4:
            dispatch(std::integral_constant<M5WeightFormat, M5_WEIGHT_MXFP4>{});
            break;
        case M5_WEIGHT_FP8_TENSOR:
            dispatch(std::integral_constant<M5WeightFormat, M5_WEIGHT_FP8_TENSOR>{});
            break;
        case M5_WEIGHT_FP8_CHANNEL:
            dispatch(std::integral_constant<M5WeightFormat, M5_WEIGHT_FP8_CHANNEL>{});
            break;
        case M5_WEIGHT_FP8_BLOCK128:
            dispatch(std::integral_constant<M5WeightFormat, M5_WEIGHT_FP8_BLOCK128>{});
            break;
    }
}

} /* namespace m5 */
} /* namespace sparkles */
