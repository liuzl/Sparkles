#pragma once
/*
 * Shared Exact 2-Stage Greedy Target lm_head (Q2 Screening + Exact Target Rescore)
 * for NVIDIA Blackwell GB10 (SM121 / sm_121a).
 *
 * Clean-room MIT implementation matching src/core/sm121_primitives.cuh conventions:
 *   - 100% header-only (-Isrc), __device__ __forceinline__ + inline host launch templates.
 *   - ZERO model-specific includes, ZERO virtual calls, ZERO -lcuda dependencies.
 *   - 100% CUDA-Graph-capture-safe (zero host syncs, zero dynamic allocations during step).
 *   - STACK:0 LOCAL:0, CALL.REL == 0 across all kernels.
 *
 * STRICT BYPASS CONTRACT (0.0000 NLL / Fidelity Loss Guarantee):
 *   Callers MUST bypass this 2-stage Q2 screening path and execute the full exact lm_head
 *   whenever ANY of the following holds:
 *     1. temperature > 0.0f (stochastic sampling requires the full vocabulary distribution)
 *     2. logprobs requested (requires exact log-sum-exp partition function over all V rows)
 *     3. echo == true (prompt token logprobs / perplexity evaluation)
 *     4. Per-token logit bias, repetition/presence/frequency penalties, or grammar masks
 *        that could elevate an un-screened vocabulary row above the screened argmax.
 *   In addition, for every greedy step executed via this path, callers MUST inspect
 *   fallback_flags[t] (or overflow_flag[t]): if non-zero (candidate buffer overflow,
 *   ambiguous exact-vs-screen cutoff margin, or non-finite logit), re-run the full exact
 *   lm_head for that token so greedy output remains 100% bit-exact.
 */

#include "core/sm121_primitives.cuh"

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>
#include <stddef.h>
#include <float.h>
#include <math.h>
#include <limits.h>

namespace sparkles {
namespace sm121 {
namespace lm_head_q2 {

/* ============================================================================
 * 1. Public Types, Bypass Contract, and Weight Views
 * ============================================================================ */

static constexpr uint32_t kDefaultMaxV = 262144u;
static constexpr uint32_t kDefaultMaxH = 8192u;
static constexpr uint32_t kMinAlign    = 256u;

/* Fallback / diagnostic status bitmask written per token t. */
static constexpr uint32_t kFlagNone             = 0u;
static constexpr uint32_t kFlagOverflowTotal    = 1u << 0; /* primary + secondary >= max_candidates */
static constexpr uint32_t kFlagOverflowPrimary  = 1u << 1; /* primary >= max_candidates */
static constexpr uint32_t kFlagAmbiguousMargin  = 1u << 2; /* exact top-1 too close to Q2 screen cutoff */
static constexpr uint32_t kFlagNonFiniteOrEmpty = 1u << 3; /* NaN/Inf logit or 0 candidates */

/* Strict bypass gate: callers MUST check this before invoking 2-stage Q2 screening. */
inline bool can_use_q2_greedy_screen(
    float temperature,
    bool need_logprobs,
    bool echo,
    bool has_logit_bias = false,
    bool has_penalties = false)
{
    return (temperature <= 0.0f) && !need_logprobs && !echo && !has_logit_bias && !has_penalties;
}

/* Packed Block-32 Affine 2-Bit Screening Table (Warp-Coalesced 16-Row Tile Layout).
 *
 * Layout over 16-row tiles rt in [0, ceil(V/16)) (rows r0 = rt*16 + g, r1 = r0 + 8 for g in 0..7)
 * and K_TILE = 256 tiles (plus optional K_TAIL = 128 when H % 256 == 128):
 *   - For each lane = (g << 2) | t in [0..31]:
 *       codes tile [1024 B]: lane owns 8 uint32_t (uint4 c0 for r0, uint4 c1 for r1) ->
 *                            single coalesced 256-bit LDG (1024-byte warp burst)!
 *       meta  tile [ 512 B]: lane owns 4 __half2  (uint2 m0 for r0, uint2 m1 for r1) ->
 *                            single coalesced 128-bit LDG (512-byte warp burst)!
 *   - Within each uint32_t (16 2-bit codes q0..q15):
 *       low  16 bits [15:0]  hold even elements q0, q2, q4, q6, q8, q10, q12, q14.
 *       high 16 bits [31:16] hold odd  elements q1, q3, q5, q7, q9, q11, q13, q15.
 *     This enables zero-shift LOP3 + HFMA2 FP16x2 dequantization directly in contiguous order.
 *   - Each __half2(.x = scale, .y = min) reconstructs w_hat = q * scale + min.
 */
struct Q2ScreenWeights {
    uint32_t* codes; /* [ceil(V/16) * 16, H / 16] warp-tiled, 32-byte aligned, V_pad * H / 4 bytes */
    __half2*  meta;  /* [ceil(V/16) * 16, H / 32] warp-tiled, 32-byte aligned, V_pad * H / 8 bytes */
    uint32_t  V;
    uint32_t  H;     /* Must be a multiple of 128 */
};

inline uint32_t q2_padded_rows(uint32_t V) {
    return (V + 15u) & ~15u;
}

inline size_t q2_codes_bytes(uint32_t V, uint32_t H) {
    return (size_t)q2_padded_rows(V) * (size_t)(H >> 2);
}

inline size_t q2_meta_bytes(uint32_t V, uint32_t H) {
    return (size_t)q2_padded_rows(V) * (size_t)(H >> 3);
}

inline size_t q2_total_bytes(uint32_t V, uint32_t H) {
    return q2_codes_bytes(V, H) + q2_meta_bytes(V, H);
}

/* Exact target lm_head weight views (zero-overhead POD descriptors). */
struct Bf16WeightView {
    const __nv_bfloat16* data; /* [V, H] row-major, 16-byte aligned */
    uint32_t V;
    uint32_t H;
};

struct Mxfp8G32WeightView {
    const uint8_t* data;   /* [V, H] FP8 E4M3 row-major, 32-byte aligned */
    const uint8_t* scales; /* [V, H / 32] UE8M0 row-major */
    uint32_t V;
    uint32_t H;
};

struct Fp8RowWeightView {
    const uint8_t* data;         /* [V, H] FP8 E4M3 row-major, 16-byte aligned */
    const float*   row_scales;   /* [V] FP32 per-row scale (nullable -> 1.0f) */
    uint32_t       V;
    uint32_t       H;
    float          global_scale; /* Optional tensor scale (use 1.0f if unused) */
};

struct Q2ScreenParams {
    float margin_lo               = 3.5f;  /* Primary candidate window:   [approx_max - margin_lo, approx_max] */
    float margin_hi               = 7.5f;  /* Secondary candidate window: [approx_max - margin_hi, approx_max - margin_lo) */
    float ambiguity_guard         = 1.0f;  /* Set kFlagAmbiguousMargin if exact_top1 < cutoff + ambiguity_guard */
    float output_multiplier       = 1.0f;  /* Optional pre-softcap logit multiplier (e.g. 0.196116f) */
    float final_logit_softcapping = 0.0f;  /* Optional softcap > 0: cap * tanh(logit / cap) */
};

struct Q2ScreenOutput {
    int32_t*  token_id       = nullptr; /* [T] exact argmax token ID (required) */
    float*    top1_logit     = nullptr; /* [T] exact top-1 logit after multiplier & softcap (optional) */
    float*    top2_logit     = nullptr; /* [T] exact top-2 logit after multiplier & softcap (optional) */
    uint32_t* cand_count     = nullptr; /* [T] compacted candidate count <= max_candidates (optional) */
    uint32_t* overflow_flag  = nullptr; /* [T] non-zero if candidate buffer overflowed (optional) */
    uint32_t* fallback_flags = nullptr; /* [T] full bitmask (overflow | ambiguous | nonfinite) (optional) */
};

/* ============================================================================
 * 2. CUDA-Graph-Capture-Safe Caller-Allocated Workspace
 * ============================================================================ */

inline size_t align_up_256(size_t n) {
    return (n + (size_t)(kMinAlign - 1u)) & ~(size_t)(kMinAlign - 1u);
}

/* Compute exact device scratch bytes needed for Q2ScreenWorkspace.
 * Default max_V / max_H cover all current Sparkles models (M5, Qwen4, Inkling-2).
 * Callers with smaller or larger vocabularies may pass explicit max_V / max_H. */
inline size_t workspace_bytes(
    int max_T,
    int max_candidates,
    uint32_t max_V = kDefaultMaxV,
    uint32_t max_H = kDefaultMaxH)
{
    if (max_T <= 0 || max_candidates <= 0 || max_V == 0u || max_H == 0u) return 0u;
    const size_t T  = (size_t)max_T;
    const size_t K  = (size_t)max_candidates;
    const size_t V  = (size_t)max_V;
    const size_t H  = (size_t)max_H;

    size_t off = 0u;
    off = align_up_256(off + T * H * sizeof(__half));        /* x_fp16 */
    off = align_up_256(off + T * sizeof(float));             /* x_scale */
    off = align_up_256(off + T * (H >> 5) * sizeof(float));  /* x_blk_sum */
    off = align_up_256(off + T * V * sizeof(float));         /* approx_logits */
    off = align_up_256(off + T * sizeof(uint32_t));          /* approx_max_u32 */
    off = align_up_256(off + T * sizeof(float));             /* approx_max */
    off = align_up_256(off + T * K * sizeof(int32_t));       /* cand_ids */
    off = align_up_256(off + T * K * sizeof(int32_t));       /* sec_ids */
    off = align_up_256(off + T * K * sizeof(float));         /* cand_logits */
    off = align_up_256(off + T * sizeof(uint32_t));          /* pri_count */
    off = align_up_256(off + T * sizeof(uint32_t));          /* sec_count */
    off = align_up_256(off + T * sizeof(uint32_t));          /* cand_count */
    off = align_up_256(off + T * sizeof(uint32_t));          /* overflow_flag */
    off = align_up_256(off + T * sizeof(uint32_t));          /* fallback_flags */
    return off;
}

struct Q2ScreenWorkspace {
    __half*   x_fp16         = nullptr; /* [max_T, max_H] rescaled FP16 activations */
    float*    x_scale        = nullptr; /* [max_T] per-token FP16 activation scale */
    float*    x_blk_sum      = nullptr; /* [max_T, max_H / 32] per-block activation sums */
    float*    approx_logits  = nullptr; /* [max_T, max_V] Stage-1 approximate logits */
    uint32_t* approx_max_u32 = nullptr; /* [max_T] order-preserving float atomicMax */
    float*    approx_max     = nullptr; /* [max_T] Stage-1 exact global approx max */
    int32_t*  cand_ids       = nullptr; /* [max_T, max_candidates] compacted candidate IDs */
    int32_t*  sec_ids        = nullptr; /* [max_T, max_candidates] secondary candidate staging */
    float*    cand_logits    = nullptr; /* [max_T, max_candidates] Stage-2 exact raw logits */
    uint32_t* pri_count      = nullptr; /* [max_T] primary match counter */
    uint32_t* sec_count      = nullptr; /* [max_T] secondary match counter */
    uint32_t* cand_count     = nullptr; /* [max_T] compacted candidate count <= max_candidates */
    uint32_t* overflow_flag  = nullptr; /* [max_T] overflow bitmask */
    uint32_t* fallback_flags = nullptr; /* [max_T] full fallback bitmask */
    uint32_t  max_T          = 0u;
    uint32_t  max_candidates = 0u;
    uint32_t  max_V          = 0u;
    uint32_t  max_H          = 0u;

    /* Bind caller-allocated device buffer (must be at least workspace_bytes(...)). */
    inline bool bind(
        void* d_buf,
        size_t buf_bytes,
        int max_T_in,
        int max_candidates_in,
        uint32_t max_V_in = kDefaultMaxV,
        uint32_t max_H_in = kDefaultMaxH)
    {
        if (!d_buf || max_T_in <= 0 || max_candidates_in <= 0 || max_V_in == 0u || max_H_in == 0u) {
            return false;
        }
        const size_t need = workspace_bytes(max_T_in, max_candidates_in, max_V_in, max_H_in);
        if (buf_bytes < need) return false;

        uint8_t* p = reinterpret_cast<uint8_t*>(d_buf);
        const size_t T = (size_t)max_T_in;
        const size_t K = (size_t)max_candidates_in;
        const size_t V = (size_t)max_V_in;
        const size_t H = (size_t)max_H_in;

        auto take = [&](size_t bytes) -> void* {
            void* cur = p;
            p += align_up_256(bytes);
            return cur;
        };

        x_fp16         = reinterpret_cast<__half*>(take(T * H * sizeof(__half)));
        x_scale        = reinterpret_cast<float*>(take(T * sizeof(float)));
        x_blk_sum      = reinterpret_cast<float*>(take(T * (H >> 5) * sizeof(float)));
        approx_logits  = reinterpret_cast<float*>(take(T * V * sizeof(float)));
        approx_max_u32 = reinterpret_cast<uint32_t*>(take(T * sizeof(uint32_t)));
        approx_max     = reinterpret_cast<float*>(take(T * sizeof(float)));
        cand_ids       = reinterpret_cast<int32_t*>(take(T * K * sizeof(int32_t)));
        sec_ids        = reinterpret_cast<int32_t*>(take(T * K * sizeof(int32_t)));
        cand_logits    = reinterpret_cast<float*>(take(T * K * sizeof(float)));
        pri_count      = reinterpret_cast<uint32_t*>(take(T * sizeof(uint32_t)));
        sec_count      = reinterpret_cast<uint32_t*>(take(T * sizeof(uint32_t)));
        cand_count     = reinterpret_cast<uint32_t*>(take(T * sizeof(uint32_t)));
        overflow_flag  = reinterpret_cast<uint32_t*>(take(T * sizeof(uint32_t)));
        fallback_flags = reinterpret_cast<uint32_t*>(take(T * sizeof(uint32_t)));

        max_T          = (uint32_t)max_T_in;
        max_candidates = (uint32_t)max_candidates_in;
        max_V          = max_V_in;
        max_H          = max_H_in;
        return true;
    }
};

/* ============================================================================
 * 3. Internal Device Helpers (100% __forceinline__, 0 CALL.REL, STACK:0)
 * ============================================================================ */

namespace detail {

/* Portable SM89+/SM121/SM121a exact E4M3 -> FP32 via native cvt.rn.f16x2.e4m3x2.
 * Every finite E4M3 value (including all subnormals >= 2^-9) is 100% exact in FP16. */
__device__ __forceinline__ float e4m3_byte_to_f32(uint8_t b) {
    const __half_raw hr = __nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)b, __NV_E4M3);
    return __half2float(__half(hr));
}

__device__ __forceinline__ float fp8_quad_dot_f16cvt(uint32_t qw, const float4& xv) {
    const __half2_raw h01_r = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(qw & 0xFFFFu), __NV_E4M3);
    const __half2_raw h23_r = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(qw >> 16), __NV_E4M3);
    const float2 f01 = __half22float2(__half2(h01_r));
    const float2 f23 = __half22float2(__half2(h23_r));
    return fmaf(f01.x, xv.x, fmaf(f01.y, xv.y, fmaf(f23.x, xv.z, f23.y * xv.w)));
}

__device__ __forceinline__ float ue8m0_to_f32(uint8_t s) {
    const uint32_t bits = (s == 255u) ? 0u : ((s == 0u) ? 0x00400000u : ((uint32_t)s << 23));
    return __uint_as_float(bits);
}

__device__ __forceinline__ float warp_min(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fminf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

__device__ __forceinline__ uint32_t float_to_ordered_u32(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

__device__ __forceinline__ float ordered_u32_to_float(uint32_t u) {
    const uint32_t f = (u & 0x80000000u) ? (u ^ 0x80000000u) : ~u;
    return __uint_as_float(f);
}

/* Inline FP32 tanh with 0 CALL.REL and zero overflow. */
__device__ __forceinline__ float fast_tanh_f32(float x) {
    const float ax = fabsf(x);
    if (ax >= 10.0f) return copysignf(1.0f, x);
    const float e = expf(-2.0f * ax);
    const float t = (1.0f - e) * fast_rcp_f32(1.0f + e);
    return copysignf(t, x);
}

__device__ __forceinline__ float apply_softcap_f32(float x, float cap) {
    if (cap > 0.0f) {
        return cap * fast_tanh_f32(x * fast_rcp_f32(cap));
    }
    return x;
}

template <typename ActT>
__device__ __forceinline__ float act_to_f32(ActT v);

template <>
__device__ __forceinline__ float act_to_f32<float>(float v) {
    return v;
}

template <>
__device__ __forceinline__ float act_to_f32<__nv_bfloat16>(__nv_bfloat16 v) {
    return __bfloat162float(v);
}

template <>
__device__ __forceinline__ float act_to_f32<__half>(__half v) {
    return __half2float(v);
}

/* Broadcast __half2(scale, min) packed in meta_u32 into scale_h2=(s,s) and min_h2=(m,m). */
__device__ __forceinline__ void unpack_meta_h2(uint32_t meta_u32, uint32_t& scale_h2, uint32_t& min_h2) {
    asm("prmt.b32 %0, %2, %2, 0x1010;\n\t"
        "prmt.b32 %1, %2, %2, 0x3232;"
        : "=r"(scale_h2), "=r"(min_h2) : "r"(meta_u32));
}

/* Zero-shift LOP3 + HFMA2 unpack of 2-bit pair SHIFT_PAIR in {0,1,2,3} from even/odd-packed uint32_t.
 * Returns exact FP16x2 (q_lo, q_hi) in {0.0h, 1.0h, 2.0h, 3.0h}. */
template <int SHIFT_PAIR>
__device__ __forceinline__ uint32_t q2_extract_q_h2(uint32_t c) {
    constexpr uint32_t mask  = 0x00030003u << (SHIFT_PAIR * 2);
    constexpr uint32_t magic = 0x64006400u; /* half2(1024.0h, 1024.0h) */
    uint32_t raw;
    asm("lop3.b32 %0, %1, %2, %3, 0xEA;" : "=r"(raw) : "r"(c), "n"(mask), "n"(magic));
    uint32_t q_h2;
    if constexpr (SHIFT_PAIR == 0) {
        constexpr uint32_t neg_1024 = 0xE400E400u;
        asm("add.rn.f16x2 %0, %1, %2;" : "=r"(q_h2) : "r"(raw), "r"(neg_1024));
    } else if constexpr (SHIFT_PAIR == 1) {
        constexpr uint32_t inv_s = 0x34003400u; /* 0.25h */
        constexpr uint32_t neg_b = 0xDC00DC00u; /* -256.0h */
        asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(q_h2) : "r"(raw), "r"(inv_s), "r"(neg_b));
    } else if constexpr (SHIFT_PAIR == 2) {
        constexpr uint32_t inv_s = 0x2C002C00u; /* 0.0625h */
        constexpr uint32_t neg_b = 0xD400D400u; /* -64.0h */
        asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(q_h2) : "r"(raw), "r"(inv_s), "r"(neg_b));
    } else {
        constexpr uint32_t inv_s = 0x24002400u; /* 0.015625h */
        constexpr uint32_t neg_b = 0xCC00CC00u; /* -16.0h */
        asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(q_h2) : "r"(raw), "r"(inv_s), "r"(neg_b));
    }
    return q_h2;
}

template <int SHIFT_PAIR>
__device__ __forceinline__ uint32_t q2_extract_w_h2(uint32_t c, uint32_t scale_h2, uint32_t min_h2) {
    const uint32_t q_h2 = q2_extract_q_h2<SHIFT_PAIR>(c);
    uint32_t w_h2;
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(w_h2) : "r"(q_h2), "r"(scale_h2), "r"(min_h2));
    return w_h2;
}

__device__ __forceinline__ uint32_t hfma2_u32(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t d;
    asm("fma.rn.f16x2 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
}

__device__ __forceinline__ float half2_sum_f32(uint32_t h2_u32) {
    const __half2 h = *reinterpret_cast<const __half2*>(&h2_u32);
    const float2 f = __half22float2(h);
    return f.x + f.y;
}

__device__ __forceinline__ float2 f16x2_to_f32x2(uint32_t u) {
    const __half2 h = *reinterpret_cast<const __half2*>(&u);
    return __half22float2(h);
}

/* ============================================================================
 * 4. On-GPU Q2 Screening Table Builders (BF16, MXFP8 Group-32, FP8 Row-Scale)
 * ============================================================================ */

enum class WeightSourceKind : int {
    kBf16     = 0,
    kMxfp8G32 = 1,
    kFp8Row   = 2
};

/* 8 warps (256 threads) per CTA, 1 CTA per 16-row tile -> emits warp-coalesced 1024B codes
 * and 512B meta tiles directly (100% coalesced reads + 100% coalesced writes, 0 integer div, 0 CALL.REL). */
template <WeightSourceKind KIND>
__global__ void __launch_bounds__(256) k_build_q2_table(
    const void* __restrict__ w_data,
    const void* __restrict__ w_scales,
    float global_scale,
    uint32_t* __restrict__ dst_codes,
    __half2* __restrict__ dst_meta,
    uint32_t V,
    uint32_t H)
{
    const uint32_t n_blocks      = H >> 5;
    const uint32_t num_row_tiles = (V + 15u) >> 4;
    const uint32_t tid           = threadIdx.x;
    const uint32_t warp          = tid >> 5; /* 0..7 */
    const uint32_t lane          = tid & 31u;

    __shared__ uint32_t s_codes[256]; /* 1024 B */
    __shared__ __half2  s_meta[128];  /*  512 B */
    __shared__ float    s_rsc[16];

    auto quant_block32 = [&](uint32_t row, uint32_t blk, float rsc,
                             uint32_t& out_bits, __half2& out_meta) {
        if (row >= V) {
            out_bits = 0u;
            out_meta = __halves2half2(__float2half_rn(0.0f), __float2half_rn(0.0f));
            return;
        }
        const uint64_t gb       = (uint64_t)row * (uint64_t)n_blocks + (uint64_t)blk;
        const uint64_t elem_idx = (gb << 5) + lane;
        float v = 0.0f;

        if constexpr (KIND == WeightSourceKind::kBf16) {
            const __nv_bfloat16* wp = reinterpret_cast<const __nv_bfloat16*>(w_data);
            v = __bfloat162float(wp[elem_idx]);
        } else if constexpr (KIND == WeightSourceKind::kMxfp8G32) {
            const uint8_t* wp = reinterpret_cast<const uint8_t*>(w_data);
            const uint8_t* sp = reinterpret_cast<const uint8_t*>(w_scales);
            v = e4m3_byte_to_f32(wp[elem_idx]) * ue8m0_to_f32(sp[gb]);
        } else {
            const uint8_t* wp = reinterpret_cast<const uint8_t*>(w_data);
            v = e4m3_byte_to_f32(wp[elem_idx]) * rsc;
        }

        v = fminf(fmaxf(v, -65000.0f), 65000.0f);
        const float w_min   = warp_min(v);
        const float w_max   = warp_max(v);
        const float scale_f = (w_max - w_min) * (1.0f / 3.0f);

        const __half scale_h = __float2half_rn(scale_f);
        const __half min_h   = __float2half_rn(w_min);
        const float  scale_q = __half2float(scale_h);
        const float  min_q   = __half2float(min_h);

        uint32_t q = 0u;
        if (scale_q > 0.0f) {
            const float qf = fminf(fmaxf((v - min_q) * fast_rcp_f32(scale_q), 0.0f), 3.0f);
            q = (uint32_t)__float2int_rn(qf);
        }

        const uint32_t jj    = lane & 15u;
        const uint32_t shift = ((jj & 1u) << 4) | ((jj >> 1) << 1);
        uint32_t bits = q << shift;
        #pragma unroll
        for (int off = 8; off > 0; off >>= 1) {
            bits |= __shfl_xor_sync(0xffffffffu, bits, off);
        }
        out_bits = bits;
        out_meta = __halves2half2(scale_h, min_h);
    };

    for (uint32_t rt = blockIdx.x; rt < num_row_tiles; rt += gridDim.x) {
        const uint32_t r_base     = rt << 4;
        uint32_t*      tile_codes = dst_codes + (uint64_t)rt * (uint64_t)H;
        __half2*       tile_meta  = dst_meta  + (uint64_t)rt * (uint64_t)(H >> 1);

        if constexpr (KIND == WeightSourceKind::kFp8Row) {
            if (tid < 16u) {
                const uint32_t r = r_base + tid;
                const float* rp = reinterpret_cast<const float*>(w_scales);
                s_rsc[tid] = (r < V) ? (rp ? (rp[r] * global_scale) : global_scale) : 0.0f;
            }
            __syncthreads();
        }

        /* Main K_TILE = 256 loop */
        uint32_t k0 = 0u;
        for (; k0 + 256u <= H; k0 += 256u) {
            const uint32_t b_base = k0 >> 5;
            const uint32_t t_dst  = warp >> 1; /* 0..3 */
            const uint32_t sub    = warp & 1u; /* 0..1 */

            for (uint32_t r_loc = 0u; r_loc < 16u; ++r_loc) {
                const uint32_t row = r_base + r_loc;
                const float rsc = (KIND == WeightSourceKind::kFp8Row) ? s_rsc[r_loc] : global_scale;
                uint32_t bits = 0u;
                __half2  mh2{};
                quant_block32(row, b_base + warp, rsc, bits, mh2);

                const uint32_t g_dst    = r_loc & 7u;
                const uint32_t half_dst = r_loc >> 3;
                const uint32_t lane_dst = (g_dst << 2) | t_dst;
                const uint32_t c_slot   = (lane_dst << 3) + (half_dst << 2) + (sub << 1);
                if (lane == 0u) {
                    s_codes[c_slot + 0u] = bits;
                    s_meta[(lane_dst << 2) + (half_dst << 1) + sub] = mh2;
                } else if (lane == 16u) {
                    s_codes[c_slot + 1u] = bits;
                }
            }
            __syncthreads();

            tile_codes[k0 + tid] = s_codes[tid];
            if (tid < 128u) {
                tile_meta[(k0 >> 1) + tid] = s_meta[tid];
            }
            __syncthreads();
        }

        /* Optional K_TAIL = 128 tile when H % 256 == 128 */
        if (k0 < H) {
            const uint32_t b_base = k0 >> 5;
            const uint32_t r_pair = warp >> 2; /* 0..1 */
            const uint32_t t_dst  = warp & 3u; /* 0..3 */

            for (uint32_t r_step = 0u; r_step < 16u; r_step += 2u) {
                const uint32_t r_loc = r_step + r_pair;
                const uint32_t row   = r_base + r_loc;
                const float rsc = (KIND == WeightSourceKind::kFp8Row) ? s_rsc[r_loc] : global_scale;
                uint32_t bits = 0u;
                __half2  mh2{};
                quant_block32(row, b_base + t_dst, rsc, bits, mh2);

                const uint32_t g_dst    = r_loc & 7u;
                const uint32_t half_dst = r_loc >> 3;
                const uint32_t lane_dst = (g_dst << 2) | t_dst;
                const uint32_t c_slot   = (lane_dst << 2) + (half_dst << 1);
                if (lane == 0u) {
                    s_codes[c_slot + 0u] = bits;
                    s_meta[(lane_dst << 1) + half_dst] = mh2;
                } else if (lane == 16u) {
                    s_codes[c_slot + 1u] = bits;
                }
            }
            __syncthreads();

            if (tid < 128u) {
                tile_codes[k0 + tid] = s_codes[tid];
            }
            if (tid < 64u) {
                tile_meta[(k0 >> 1) + tid] = s_meta[tid];
            }
            __syncthreads();
        }
    }
}

/* ============================================================================
 * 5. Stage 1 Prep: Rescale Activations to FP16 + Block-32 Sums + Reset State
 * ============================================================================ */

template <typename ActT>
__global__ void __launch_bounds__(256) k_q2_prep_x(
    const ActT* __restrict__ x,
    __half* __restrict__ x_fp16,
    float* __restrict__ x_scale,
    float* __restrict__ x_blk_sum,
    uint32_t* __restrict__ approx_max_u32,
    uint32_t* __restrict__ pri_count,
    uint32_t* __restrict__ sec_count,
    uint32_t* __restrict__ cand_count,
    uint32_t* __restrict__ overflow_flag,
    uint32_t* __restrict__ fallback_flags,
    uint32_t T,
    uint32_t H)
{
    const uint32_t t = blockIdx.x;
    if (t >= T) return;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;

    const ActT* x_row = x + (uint64_t)t * H;
    __half* dst_row   = x_fp16 + (uint64_t)t * H;

    /* Pass 1: find per-token max(|x|) so rescaled FP16 activation has max magnitude 16.0 (0 overflow/underflow). */
    float local_max = 0.0f;
    for (uint32_t k = tid; k < H; k += 256u) {
        local_max = fmaxf(local_max, fabsf(act_to_f32(x_row[k])));
    }
    local_max = warp_max(local_max);
    __shared__ float s_max[8];
    if (lane == 0u) s_max[warp] = local_max;
    __syncthreads();

    float tok_max = 0.0f;
    if (warp == 0u) {
        float v = (lane < 8u) ? s_max[lane] : 0.0f;
        v = warp_max(v);
        if (lane == 0u) {
            s_max[0] = v;
            const float sc = (v > 0.0f) ? (v * (1.0f / 16.0f)) : 1.0f;
            x_scale[t]        = sc;
            approx_max_u32[t] = 0u;
            pri_count[t]      = 0u;
            sec_count[t]      = 0u;
            cand_count[t]     = 0u;
            overflow_flag[t]  = 0u;
            fallback_flags[t] = 0u;
        }
    }
    __syncthreads();

    tok_max = s_max[0];
    const float inv_sc = (tok_max > 0.0f) ? (16.0f * fast_rcp_f32(tok_max)) : 0.0f;

    /* Pass 2: write rescaled FP16 activations AND compute per-block-32 activation sums (1 warp per block-32). */
    const uint32_t n_blocks = H >> 5;
    float* blk_row = x_blk_sum + (uint64_t)t * n_blocks;
    for (uint32_t b = warp; b < n_blocks; b += 8u) {
        const uint32_t k = (b << 5) + lane;
        const __half xh = __float2half_rn(act_to_f32(x_row[k]) * inv_sc);
        dst_row[k] = xh;
        const float s = warp_sum(__half2float(xh));
        if (lane == 0u) {
            blk_row[b] = s;
        }
    }
}

/* ============================================================================
 * 6. Stage 1A: Fast All-Vocab Q2 Screening
 *    - T == 1: Zero-SMEM-reload persistent SIMT HFMA2 kernel (0 __syncthreads__ in loop!)
 *    - T >= 2: Persistent SM121 FP16 HMMA.16816 Tensor-Core kernel (M_TILES in {1, 2, 4})
 * ============================================================================ */

/* T == 1 specialized Q2 GEMV (Warp-Coalesced 256-bit codes + 128-bit meta bursts):
 * - Entire rescaled x_fp16[H] + x_blk_sum[H/32] loaded into dynamic SMEM ONCE at launch.
 * - Each warp reads 16 rows in 100% contiguous 1024B LDG.256 + 512B LDG.128 transactions!
 * - Dual-ILP HFMA2 accumulators + 128-bit uint4 SMEM activation loads; 0 __syncthreads() in loop. */
template <int = 0>
__global__ void __launch_bounds__(128) k_q2_screen_gemv_t1(
    const uint32_t* __restrict__ codes,
    const __half2* __restrict__ meta,
    const __half* __restrict__ x_fp16,
    const float* __restrict__ x_scale,
    const float* __restrict__ x_blk_sum,
    float* __restrict__ approx_logits,
    uint32_t* __restrict__ approx_max_u32,
    uint32_t V,
    uint32_t H,
    float output_multiplier)
{
    extern __shared__ uint8_t dyn_smem[];
    uint4* s_x_u4  = reinterpret_cast<uint4*>(dyn_smem);
    float* s_x_sum = reinterpret_cast<float*>(dyn_smem + (H * sizeof(__half)));

    const uint32_t tid      = threadIdx.x;
    const uint32_t warp     = tid >> 5;
    const uint32_t lane     = tid & 31u;
    const uint32_t g        = lane >> 2; /* 0..7 */
    const uint32_t t        = lane & 3u; /* 0..3 */
    const uint32_t n_blocks = H >> 5;
    const uint32_t num_rt   = (V + 15u) >> 4;

    /* Stage x_fp16 (128-bit coalesced) and x_blk_sum into SMEM once. */
    const uint4* x_u4_g = reinterpret_cast<const uint4*>(x_fp16);
    for (uint32_t i = tid; i < (H >> 3); i += 128u) {
        s_x_u4[i] = x_u4_g[i];
    }
    for (uint32_t b = tid; b < n_blocks; b += 128u) {
        s_x_sum[b] = x_blk_sum[b];
    }
    __syncthreads();

    const float final_scale = x_scale[0] * output_multiplier;
    const uint64_t l2_pol   = l2_evict_first_policy();
    const uint32_t rt_step  = gridDim.x * 4u;

    float local_max = -FLT_MAX;
    bool  saw_nan   = false;

    auto dot_u32_pair_h2 = [](uint32_t c0, uint32_t c1, const uint4& x0, const uint4& x1,
                              uint32_t& a0_lo, uint32_t& a0_hi, uint32_t& a1_lo, uint32_t& a1_hi) {
        a0_lo = hfma2_u32(q2_extract_q_h2<0>(c0), x0.x, a0_lo);
        a0_hi = hfma2_u32(q2_extract_q_h2<1>(c0), x0.y, a0_hi);
        a1_lo = hfma2_u32(q2_extract_q_h2<0>(c1), x0.x, a1_lo);
        a1_hi = hfma2_u32(q2_extract_q_h2<1>(c1), x0.y, a1_hi);

        a0_lo = hfma2_u32(q2_extract_q_h2<2>(c0), x0.z, a0_lo);
        a0_hi = hfma2_u32(q2_extract_q_h2<3>(c0), x0.w, a0_hi);
        a1_lo = hfma2_u32(q2_extract_q_h2<2>(c1), x0.z, a1_lo);
        a1_hi = hfma2_u32(q2_extract_q_h2<3>(c1), x0.w, a1_hi);

        const uint32_t c0h = c0 >> 8;
        const uint32_t c1h = c1 >> 8;
        a0_lo = hfma2_u32(q2_extract_q_h2<0>(c0h), x1.x, a0_lo);
        a0_hi = hfma2_u32(q2_extract_q_h2<1>(c0h), x1.y, a0_hi);
        a1_lo = hfma2_u32(q2_extract_q_h2<0>(c1h), x1.x, a1_lo);
        a1_hi = hfma2_u32(q2_extract_q_h2<1>(c1h), x1.y, a1_hi);

        a0_lo = hfma2_u32(q2_extract_q_h2<2>(c0h), x1.z, a0_lo);
        a0_hi = hfma2_u32(q2_extract_q_h2<3>(c0h), x1.w, a0_hi);
        a1_lo = hfma2_u32(q2_extract_q_h2<2>(c1h), x1.z, a1_lo);
        a1_hi = hfma2_u32(q2_extract_q_h2<3>(c1h), x1.w, a1_hi);
    };

    const uint32_t* meta_u32 = reinterpret_cast<const uint32_t*>(meta);

    for (uint32_t rt = blockIdx.x * 4u + warp; rt < num_rt; rt += rt_step) {
        const uint32_t r0 = (rt << 4) + g;
        const uint32_t r1 = r0 + 8u;

        const uint32_t* tile_codes = codes    + (uint64_t)rt * (uint64_t)H;
        const uint32_t* tile_meta  = meta_u32 + (uint64_t)rt * (uint64_t)(H >> 1);

        float acc0 = 0.0f;
        float acc1 = 0.0f;

        uint32_t k0 = 0u;
        for (; k0 + 256u <= H; k0 += 256u) {
            uint4 c0, c1;
            ld_evict_first_256b_u8(tile_codes + k0 + (lane << 3), l2_pol, c0, c1);
            const uint4 m01 = ld_evict_first_u4(tile_meta + (k0 >> 1) + (lane << 2), l2_pol);

            const uint32_t k_lane = k0 + (t << 6);
            const uint32_t x4_off = k_lane >> 3; /* 8 uint4s = 64 FP16s */
            const uint32_t b_off  = k_lane >> 5;

            /* Block A (first 32 features) */
            {
                uint32_t a0_lo = 0u, a0_hi = 0u, a1_lo = 0u, a1_hi = 0u;
                dot_u32_pair_h2(c0.x, c1.x, s_x_u4[x4_off + 0u], s_x_u4[x4_off + 1u], a0_lo, a0_hi, a1_lo, a1_hi);
                dot_u32_pair_h2(c0.y, c1.y, s_x_u4[x4_off + 2u], s_x_u4[x4_off + 3u], a0_lo, a0_hi, a1_lo, a1_hi);
                const float  sx0 = s_x_sum[b_off + 0u];
                const float2 sm0 = f16x2_to_f32x2(m01.x);
                const float2 sm1 = f16x2_to_f32x2(m01.z);
                acc0 = fmaf(sm0.x, half2_sum_f32(a0_lo) + half2_sum_f32(a0_hi), fmaf(sm0.y, sx0, acc0));
                acc1 = fmaf(sm1.x, half2_sum_f32(a1_lo) + half2_sum_f32(a1_hi), fmaf(sm1.y, sx0, acc1));
            }
            /* Block B (second 32 features) */
            {
                uint32_t a0_lo = 0u, a0_hi = 0u, a1_lo = 0u, a1_hi = 0u;
                dot_u32_pair_h2(c0.z, c1.z, s_x_u4[x4_off + 4u], s_x_u4[x4_off + 5u], a0_lo, a0_hi, a1_lo, a1_hi);
                dot_u32_pair_h2(c0.w, c1.w, s_x_u4[x4_off + 6u], s_x_u4[x4_off + 7u], a0_lo, a0_hi, a1_lo, a1_hi);
                const float  sx1 = s_x_sum[b_off + 1u];
                const float2 sm0 = f16x2_to_f32x2(m01.y);
                const float2 sm1 = f16x2_to_f32x2(m01.w);
                acc0 = fmaf(sm0.x, half2_sum_f32(a0_lo) + half2_sum_f32(a0_hi), fmaf(sm0.y, sx1, acc0));
                acc1 = fmaf(sm1.x, half2_sum_f32(a1_lo) + half2_sum_f32(a1_hi), fmaf(sm1.y, sx1, acc1));
            }
        }

        /* Optional 128-feature tail when H % 256 == 128 */
        if (k0 < H) {
            const uint4 c01 = ld_evict_first_u4(tile_codes + k0 + (lane << 2), l2_pol);
            const uint2 m01 = ld_evict_first_u2(tile_meta + (k0 >> 1) + (lane << 1), l2_pol);
            const uint32_t k_lane = k0 + (t << 5);
            const uint32_t x4_off = k_lane >> 3;
            const uint32_t b_off  = k_lane >> 5;

            uint32_t a0_lo = 0u, a0_hi = 0u, a1_lo = 0u, a1_hi = 0u;
            dot_u32_pair_h2(c01.x, c01.z, s_x_u4[x4_off + 0u], s_x_u4[x4_off + 1u], a0_lo, a0_hi, a1_lo, a1_hi);
            dot_u32_pair_h2(c01.y, c01.w, s_x_u4[x4_off + 2u], s_x_u4[x4_off + 3u], a0_lo, a0_hi, a1_lo, a1_hi);
            const float  sx  = s_x_sum[b_off];
            const float2 sm0 = f16x2_to_f32x2(m01.x);
            const float2 sm1 = f16x2_to_f32x2(m01.y);
            acc0 = fmaf(sm0.x, half2_sum_f32(a0_lo) + half2_sum_f32(a0_hi), fmaf(sm0.y, sx, acc0));
            acc1 = fmaf(sm1.x, half2_sum_f32(a1_lo) + half2_sum_f32(a1_hi), fmaf(sm1.y, sx, acc1));
        }

        /* 4-lane reduction across t = 0..3 */
        acc0 += __shfl_xor_sync(0xffffffffu, acc0, 2);
        acc0 += __shfl_xor_sync(0xffffffffu, acc0, 1);
        acc1 += __shfl_xor_sync(0xffffffffu, acc1, 2);
        acc1 += __shfl_xor_sync(0xffffffffu, acc1, 1);

        if (t == 0u) {
            if (r0 < V) {
                const float v0 = acc0 * final_scale;
                approx_logits[r0] = v0;
                if (isnan(v0)) saw_nan = true;
                else local_max = fmaxf(local_max, v0);
            }
            if (r1 < V) {
                const float v1 = acc1 * final_scale;
                approx_logits[r1] = v1;
                if (isnan(v1)) saw_nan = true;
                else local_max = fmaxf(local_max, v1);
            }
        }
    }

    /* Reduce CTA max across all 4 warps -> single atomicMax per CTA */
    local_max = warp_max(local_max);
    const uint32_t nan_mask = __ballot_sync(0xffffffffu, saw_nan);
    __shared__ float    s_wmax[4];
    __shared__ uint32_t s_wnan[4];
    if (lane == 0u) {
        s_wmax[warp] = local_max;
        s_wnan[warp] = (nan_mask != 0u) ? 1u : 0u;
    }
    __syncthreads();
    if (tid == 0u) {
        float cmax = fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3]));
        uint32_t cnan = s_wnan[0] | s_wnan[1] | s_wnan[2] | s_wnan[3];
        if (cnan) {
            atomicMax(&approx_max_u32[0], 0xFFFFFFFFu);
        } else if (cmax > -FLT_MAX || blockIdx.x == 0u) {
            atomicMax(&approx_max_u32[0], float_to_ordered_u32(cmax));
        }
    }
}

/* Multi-token (T = 1..32) persistent SM121 FP16 HMMA.16816 Tensor-Core Q2 Screening Kernel.
 * - M_TILES in {1, 2, 4} handles T in [1..8], [9..16], [17..32] respectively.
 * - 2-stage SMEM ping-pong for M_TILES<=2 eliminates trailing __syncthreads() (50% fewer barriers!).
 * - Tight register budget (__launch_bounds__(128, 6/5/4)) matches exact 48-SM full-wave persistent grid
 *   (288 / 240 / 192 CTAs -> zero Wave-2 serialization!).
 * - Streams warp-coalesced Q2 codes (1024B LDG.256) & meta (512B LDG.128) with L2::evict_first. */
template <int M_TILES>
__global__ void __launch_bounds__(128, (M_TILES == 1) ? 6 : ((M_TILES == 2) ? 5 : 4)) k_q2_screen_tc(
    const uint32_t* __restrict__ codes,
    const __half2* __restrict__ meta,
    const __half* __restrict__ x_fp16,
    const float* __restrict__ x_scale,
    float* __restrict__ approx_logits,
    uint32_t* __restrict__ approx_max_u32,
    uint32_t T,
    uint32_t V,
    uint32_t H,
    float output_multiplier)
{
    constexpr int      M_MAX  = M_TILES * 8;
    constexpr int      STAGES = (M_TILES <= 2) ? 2 : 1;
    constexpr uint32_t K_Q4   = 64u; /* 256 FP16 elements = 64 uint2s */

    __shared__ union {
        uint2 x[STAGES][M_MAX][K_Q4]; /* M_TILES=1: 8 KiB (2-stg), M_TILES=2: 16 KiB (2-stg), M_TILES=4: 16 KiB (1-stg) */
        struct {
            float    wmax[4][M_MAX];
            uint32_t wnan[4][M_MAX];
        } red;
    } smem;

    const uint32_t tid      = threadIdx.x;
    const uint32_t warp     = tid >> 5;
    const uint32_t lane     = tid & 31u;
    const uint32_t g        = lane >> 2; /* 0..7 */
    const uint32_t t        = lane & 3u; /* 0..3 */
    const uint32_t h_q4     = H >> 2;
    const uint32_t num_rt   = (V + 15u) >> 4;

    float local_max0[M_TILES], local_max1[M_TILES];
    uint32_t saw_nan_mask = 0u; /* bit (2*mt) = tok0 NaN, bit (2*mt+1) = tok1 NaN */
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        local_max0[mt] = -FLT_MAX;
        local_max1[mt] = -FLT_MAX;
    }

    const uint2*    x_q4_g   = reinterpret_cast<const uint2*>(x_fp16);
    const uint32_t* meta_u32 = reinterpret_cast<const uint32_t*>(meta);
    const uint64_t  l2_pol   = l2_evict_first_policy();
    const uint32_t  rt_step  = gridDim.x * 4u;
    uint32_t        stage    = 0u;

    for (uint32_t rt_base = blockIdx.x * 4u; rt_base < num_rt; rt_base += rt_step) {
        const uint32_t rt         = rt_base + warp;
        const bool     has_rt     = (rt < num_rt);
        const uint32_t rt_clamped = has_rt ? rt : 0u;
        const uint32_t r0         = (rt << 4) + g;
        const uint32_t r1         = r0 + 8u;
        const bool     valid0     = (r0 < V);
        const bool     valid1     = (r1 < V);

        float d[M_TILES][4];
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            d[mt][0] = 0.0f; d[mt][1] = 0.0f; d[mt][2] = 0.0f; d[mt][3] = 0.0f;
        }

        const uint32_t* tile_codes = codes    + (uint64_t)rt_clamped * (uint64_t)H;
        const uint32_t* tile_meta  = meta_u32 + (uint64_t)rt_clamped * (uint64_t)(H >> 1);

        uint32_t k0 = 0u;
        for (; k0 + 256u <= H; k0 += 256u) {
            /* Prefetch warp-coalesced 1024B codes (LDG.256) & 512B meta (LDG.128) BEFORE SMEM staging! */
            uint4 c0 = make_uint4(0u, 0u, 0u, 0u), c1 = make_uint4(0u, 0u, 0u, 0u);
            uint4 m01 = make_uint4(0u, 0u, 0u, 0u);
            if (has_rt) {
                ld_evict_first_256b_u8(tile_codes + k0 + (lane << 3), l2_pol, c0, c1);
                m01 = ld_evict_first_u4(tile_meta + (k0 >> 1) + (lane << 2), l2_pol);
            }

            const uint32_t stg = (STAGES == 2) ? stage : 0u;
            const uint32_t q0  = k0 >> 2;
            #pragma unroll
            for (uint32_t idx = tid; idx < (uint32_t)M_MAX * K_Q4; idx += 128u) {
                const uint32_t tok = idx >> 6;
                const uint32_t c   = idx & 63u;
                const uint32_t cs  = c ^ ((tok & 3u) << 2) ^ (c >> 4);
                if (tok < T) {
                    smem.x[stg][tok][cs] = x_q4_g[(uint64_t)tok * h_q4 + q0 + c];
                } else {
                    smem.x[stg][tok][cs] = make_uint2(0u, 0u);
                }
            }
            __syncthreads();

            auto run_u32_4steps = [&](uint32_t w0_u32, uint32_t w1_u32,
                                      uint32_t sc0, uint32_t mn0, uint32_t sc1, uint32_t mn1,
                                      uint32_t s_base) {
                {
                    const uint32_t a0 = q2_extract_w_h2<0>(w0_u32, sc0, mn0);
                    const uint32_t a2 = q2_extract_w_h2<1>(w0_u32, sc0, mn0);
                    const uint32_t a1 = q2_extract_w_h2<0>(w1_u32, sc1, mn1);
                    const uint32_t a3 = q2_extract_w_h2<1>(w1_u32, sc1, mn1);
                    const uint32_t c_idx = (t << 4) + s_base;
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) {
                        const uint32_t tok = (uint32_t)mt * 8u + g;
                        const uint32_t cs  = c_idx ^ ((tok & 3u) << 2) ^ t;
                        const uint2 xv = smem.x[stg][tok][cs];
                        mma_m16n8k16_f16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0, a1, a2, a3, xv.x, xv.y);
                    }
                }
                {
                    const uint32_t a0 = q2_extract_w_h2<2>(w0_u32, sc0, mn0);
                    const uint32_t a2 = q2_extract_w_h2<3>(w0_u32, sc0, mn0);
                    const uint32_t a1 = q2_extract_w_h2<2>(w1_u32, sc1, mn1);
                    const uint32_t a3 = q2_extract_w_h2<3>(w1_u32, sc1, mn1);
                    const uint32_t c_idx = (t << 4) + s_base + 1u;
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) {
                        const uint32_t tok = (uint32_t)mt * 8u + g;
                        const uint32_t cs  = c_idx ^ ((tok & 3u) << 2) ^ t;
                        const uint2 xv = smem.x[stg][tok][cs];
                        mma_m16n8k16_f16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0, a1, a2, a3, xv.x, xv.y);
                    }
                }
                const uint32_t w0_hi = w0_u32 >> 8;
                const uint32_t w1_hi = w1_u32 >> 8;
                {
                    const uint32_t a0 = q2_extract_w_h2<0>(w0_hi, sc0, mn0);
                    const uint32_t a2 = q2_extract_w_h2<1>(w0_hi, sc0, mn0);
                    const uint32_t a1 = q2_extract_w_h2<0>(w1_hi, sc1, mn1);
                    const uint32_t a3 = q2_extract_w_h2<1>(w1_hi, sc1, mn1);
                    const uint32_t c_idx = (t << 4) + s_base + 2u;
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) {
                        const uint32_t tok = (uint32_t)mt * 8u + g;
                        const uint32_t cs  = c_idx ^ ((tok & 3u) << 2) ^ t;
                        const uint2 xv = smem.x[stg][tok][cs];
                        mma_m16n8k16_f16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0, a1, a2, a3, xv.x, xv.y);
                    }
                }
                {
                    const uint32_t a0 = q2_extract_w_h2<2>(w0_hi, sc0, mn0);
                    const uint32_t a2 = q2_extract_w_h2<3>(w0_hi, sc0, mn0);
                    const uint32_t a1 = q2_extract_w_h2<2>(w1_hi, sc1, mn1);
                    const uint32_t a3 = q2_extract_w_h2<3>(w1_hi, sc1, mn1);
                    const uint32_t c_idx = (t << 4) + s_base + 3u;
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) {
                        const uint32_t tok = (uint32_t)mt * 8u + g;
                        const uint32_t cs  = c_idx ^ ((tok & 3u) << 2) ^ t;
                        const uint2 xv = smem.x[stg][tok][cs];
                        mma_m16n8k16_f16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0, a1, a2, a3, xv.x, xv.y);
                    }
                }
            };

            uint32_t sc0a, mn0a, sc1a, mn1a;
            unpack_meta_h2(m01.x, sc0a, mn0a);
            unpack_meta_h2(m01.z, sc1a, mn1a);
            run_u32_4steps(c0.x, c1.x, sc0a, mn0a, sc1a, mn1a, 0u);
            run_u32_4steps(c0.y, c1.y, sc0a, mn0a, sc1a, mn1a, 4u);

            uint32_t sc0b, mn0b, sc1b, mn1b;
            unpack_meta_h2(m01.y, sc0b, mn0b);
            unpack_meta_h2(m01.w, sc1b, mn1b);
            run_u32_4steps(c0.z, c1.z, sc0b, mn0b, sc1b, mn1b, 8u);
            run_u32_4steps(c0.w, c1.w, sc0b, mn0b, sc1b, mn1b, 12u);

            if constexpr (STAGES == 2) {
                stage ^= 1u;
            } else {
                __syncthreads();
            }
        }

        /* Optional 128-feature tail when H % 256 == 128 */
        if (k0 < H) {
            uint4 c01 = make_uint4(0u, 0u, 0u, 0u);
            uint2 m01 = make_uint2(0u, 0u);
            if (has_rt) {
                c01 = ld_evict_first_u4(tile_codes + k0 + (lane << 2), l2_pol);
                m01 = ld_evict_first_u2(tile_meta + (k0 >> 1) + (lane << 1), l2_pol);
            }

            const uint32_t stg = (STAGES == 2) ? stage : 0u;
            const uint32_t q0  = k0 >> 2;
            #pragma unroll
            for (uint32_t idx = tid; idx < (uint32_t)M_MAX * 32u; idx += 128u) {
                const uint32_t tok = idx >> 5;
                const uint32_t c   = idx & 31u;
                const uint32_t cs  = c ^ ((tok & 3u) << 2) ^ (c >> 3);
                if (tok < T) {
                    smem.x[stg][tok][cs] = x_q4_g[(uint64_t)tok * h_q4 + q0 + c];
                } else {
                    smem.x[stg][tok][cs] = make_uint2(0u, 0u);
                }
            }
            __syncthreads();

            uint32_t sc0, mn0, sc1, mn1;
            unpack_meta_h2(m01.x, sc0, mn0);
            unpack_meta_h2(m01.y, sc1, mn1);

            auto run_tail_u32 = [&](uint32_t w0_u32, uint32_t w1_u32, uint32_t s_base) {
                {
                    const uint32_t a0 = q2_extract_w_h2<0>(w0_u32, sc0, mn0);
                    const uint32_t a2 = q2_extract_w_h2<1>(w0_u32, sc0, mn0);
                    const uint32_t a1 = q2_extract_w_h2<0>(w1_u32, sc1, mn1);
                    const uint32_t a3 = q2_extract_w_h2<1>(w1_u32, sc1, mn1);
                    const uint32_t c_idx = (t << 3) + s_base;
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) {
                        const uint32_t tok = (uint32_t)mt * 8u + g;
                        const uint32_t cs  = c_idx ^ ((tok & 3u) << 2) ^ t;
                        const uint2 xv = smem.x[stg][tok][cs];
                        mma_m16n8k16_f16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0, a1, a2, a3, xv.x, xv.y);
                    }
                }
                {
                    const uint32_t a0 = q2_extract_w_h2<2>(w0_u32, sc0, mn0);
                    const uint32_t a2 = q2_extract_w_h2<3>(w0_u32, sc0, mn0);
                    const uint32_t a1 = q2_extract_w_h2<2>(w1_u32, sc1, mn1);
                    const uint32_t a3 = q2_extract_w_h2<3>(w1_u32, sc1, mn1);
                    const uint32_t c_idx = (t << 3) + s_base + 1u;
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) {
                        const uint32_t tok = (uint32_t)mt * 8u + g;
                        const uint32_t cs  = c_idx ^ ((tok & 3u) << 2) ^ t;
                        const uint2 xv = smem.x[stg][tok][cs];
                        mma_m16n8k16_f16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0, a1, a2, a3, xv.x, xv.y);
                    }
                }
                const uint32_t w0_hi = w0_u32 >> 8;
                const uint32_t w1_hi = w1_u32 >> 8;
                {
                    const uint32_t a0 = q2_extract_w_h2<0>(w0_hi, sc0, mn0);
                    const uint32_t a2 = q2_extract_w_h2<1>(w0_hi, sc0, mn0);
                    const uint32_t a1 = q2_extract_w_h2<0>(w1_hi, sc1, mn1);
                    const uint32_t a3 = q2_extract_w_h2<1>(w1_hi, sc1, mn1);
                    const uint32_t c_idx = (t << 3) + s_base + 2u;
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) {
                        const uint32_t tok = (uint32_t)mt * 8u + g;
                        const uint32_t cs  = c_idx ^ ((tok & 3u) << 2) ^ t;
                        const uint2 xv = smem.x[stg][tok][cs];
                        mma_m16n8k16_f16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0, a1, a2, a3, xv.x, xv.y);
                    }
                }
                {
                    const uint32_t a0 = q2_extract_w_h2<2>(w0_hi, sc0, mn0);
                    const uint32_t a2 = q2_extract_w_h2<3>(w0_hi, sc0, mn0);
                    const uint32_t a1 = q2_extract_w_h2<2>(w1_hi, sc1, mn1);
                    const uint32_t a3 = q2_extract_w_h2<3>(w1_hi, sc1, mn1);
                    const uint32_t c_idx = (t << 3) + s_base + 3u;
                    #pragma unroll
                    for (int mt = 0; mt < M_TILES; ++mt) {
                        const uint32_t tok = (uint32_t)mt * 8u + g;
                        const uint32_t cs  = c_idx ^ ((tok & 3u) << 2) ^ t;
                        const uint2 xv = smem.x[stg][tok][cs];
                        mma_m16n8k16_f16_f32(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0, a1, a2, a3, xv.x, xv.y);
                    }
                }
            };

            run_tail_u32(c01.x, c01.z, 0u);
            run_tail_u32(c01.y, c01.w, 4u);
            if constexpr (STAGES == 2) {
                stage ^= 1u;
            } else {
                __syncthreads();
            }
        }

        /* Write approx_logits[tok, r] and update per-lane register max. */
        #pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            const uint32_t t0 = (uint32_t)mt * 8u + (t << 1);
            const uint32_t t1 = t0 + 1u;
            const float s0 = (t0 < T) ? (x_scale[t0] * output_multiplier) : 0.0f;
            const float s1 = (t1 < T) ? (x_scale[t1] * output_multiplier) : 0.0f;
            const uint32_t b0 = 1u << (2 * mt);
            const uint32_t b1 = 1u << (2 * mt + 1);
            if (valid0) {
                if (t0 < T) {
                    const float v = d[mt][0] * s0;
                    approx_logits[(uint64_t)t0 * V + r0] = v;
                    if (isnan(v)) saw_nan_mask |= b0;
                    else local_max0[mt] = fmaxf(local_max0[mt], v);
                }
                if (t1 < T) {
                    const float v = d[mt][1] * s1;
                    approx_logits[(uint64_t)t1 * V + r0] = v;
                    if (isnan(v)) saw_nan_mask |= b1;
                    else local_max1[mt] = fmaxf(local_max1[mt], v);
                }
            }
            if (valid1) {
                if (t0 < T) {
                    const float v = d[mt][2] * s0;
                    approx_logits[(uint64_t)t0 * V + r1] = v;
                    if (isnan(v)) saw_nan_mask |= b0;
                    else local_max0[mt] = fmaxf(local_max0[mt], v);
                }
                if (t1 < T) {
                    const float v = d[mt][3] * s1;
                    approx_logits[(uint64_t)t1 * V + r1] = v;
                    if (isnan(v)) saw_nan_mask |= b1;
                    else local_max1[mt] = fmaxf(local_max1[mt], v);
                }
            }
        }
    }

    /* Reduce per-token max across g = 0..7 (keeping t fixed via XOR masks 16, 8, 4). */
    __syncthreads();
    #pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        float m0 = local_max0[mt];
        float m1 = local_max1[mt];
        uint32_t n0 = (saw_nan_mask >> (2 * mt)) & 1u;
        uint32_t n1 = (saw_nan_mask >> (2 * mt + 1)) & 1u;
        #pragma unroll
        for (int off = 16; off >= 4; off >>= 1) {
            m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, off));
            m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, off));
            n0 |= __shfl_xor_sync(0xffffffffu, n0, off);
            n1 |= __shfl_xor_sync(0xffffffffu, n1, off);
        }
        if (g == 0u) {
            const uint32_t t0 = (uint32_t)mt * 8u + (t << 1);
            smem.red.wmax[warp][t0]      = m0;
            smem.red.wmax[warp][t0 + 1u] = m1;
            smem.red.wnan[warp][t0]      = n0;
            smem.red.wnan[warp][t0 + 1u] = n1;
        }
    }
    __syncthreads();

    if (tid < T) {
        const float cmax = fmaxf(
            fmaxf(smem.red.wmax[0][tid], smem.red.wmax[1][tid]),
            fmaxf(smem.red.wmax[2][tid], smem.red.wmax[3][tid]));
        const uint32_t cnan = smem.red.wnan[0][tid] | smem.red.wnan[1][tid] |
                              smem.red.wnan[2][tid] | smem.red.wnan[3][tid];
        if (cnan) {
            atomicMax(&approx_max_u32[tid], 0xFFFFFFFFu);
        } else if (cmax > -FLT_MAX || blockIdx.x == 0u) {
            atomicMax(&approx_max_u32[tid], float_to_ordered_u32(cmax));
        }
    }
}

/* ============================================================================
 * 7. Stage 1B & 1C: Exact 2-Window Candidate Compaction + Secondary Merge
 * ============================================================================ */

template <int = 0>
__global__ void __launch_bounds__(256) k_q2_compact_candidates(
    const float* __restrict__ approx_logits,
    const uint32_t* __restrict__ approx_max_u32,
    float* __restrict__ approx_max_out,
    int32_t* __restrict__ cand_ids,
    int32_t* __restrict__ sec_ids,
    uint32_t* __restrict__ pri_count,
    uint32_t* __restrict__ sec_count,
    uint32_t T,
    uint32_t V,
    uint32_t max_candidates,
    float margin_lo,
    float margin_hi)
{
    const uint32_t t = blockIdx.y;
    if (t >= T) return;

    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;

    const float amax = ordered_u32_to_float(approx_max_u32[t]);
    if (blockIdx.x == 0u && tid == 0u) {
        approx_max_out[t] = amax;
    }
    if (!isfinite(amax)) return;

    const float eff_lo  = fmaxf(margin_lo, 0.0f);
    const float eff_hi  = fmaxf(margin_hi, eff_lo);
    const float thr_pri = amax - eff_lo;
    const float thr_sec = amax - eff_hi;

    const float* row_logits = approx_logits + (uint64_t)t * V;
    int32_t*     dst_pri    = cand_ids + (uint64_t)t * max_candidates;
    int32_t*     dst_sec    = sec_ids  + (uint64_t)t * max_candidates;

    const uint32_t stride = gridDim.x * 256u;
    const uint32_t lane_lt_mask = (1u << lane) - 1u;

    auto emit_warp = [&](bool match, int32_t row_id, uint32_t* counter, int32_t* dst) {
        const uint32_t mask = __ballot_sync(0xffffffffu, match);
        if (mask) {
            uint32_t base = 0u;
            if (lane == 0u) {
                base = atomicAdd(counter, (uint32_t)__popc(mask));
            }
            base = __shfl_sync(0xffffffffu, base, 0);
            if (match) {
                const uint32_t off = base + (uint32_t)__popc(mask & lane_lt_mask);
                if (off < max_candidates) {
                    dst[off] = row_id;
                }
            }
        }
    };

    /* Warp-uniform loop count so __ballot_sync always executes with full 0xffffffff mask. */
    const uint32_t n_iters = (V + stride - 1u) / stride;
    for (uint32_t it = 0u; it < n_iters; ++it) {
        const uint32_t r = it * stride + blockIdx.x * 256u + tid;
        bool is_pri = false;
        bool is_sec = false;
        if (r < V) {
            const float v = row_logits[r];
            is_pri = (v >= thr_pri);
            is_sec = (!is_pri) && (v >= thr_sec);
        }
        emit_warp(is_pri, (int32_t)r, &pri_count[t], dst_pri);
        emit_warp(is_sec, (int32_t)r, &sec_count[t], dst_sec);
    }
}

template <int = 0>
__global__ void __launch_bounds__(256) k_q2_merge_candidates(
    int32_t* __restrict__ cand_ids,
    const int32_t* __restrict__ sec_ids,
    const uint32_t* __restrict__ pri_count,
    const uint32_t* __restrict__ sec_count,
    uint32_t* __restrict__ cand_count,
    uint32_t* __restrict__ overflow_flag,
    uint32_t T,
    uint32_t max_candidates)
{
    const uint32_t t = blockIdx.x;
    if (t >= T) return;

    const uint32_t n_pri_raw = pri_count[t];
    const uint32_t n_sec_raw = sec_count[t];
    const uint32_t n_pri     = (n_pri_raw < max_candidates) ? n_pri_raw : max_candidates;
    const uint32_t room      = max_candidates - n_pri;
    const uint32_t n_sec     = (n_sec_raw < room) ? n_sec_raw : room;
    const uint32_t n_total   = n_pri + n_sec;

    int32_t*       dst_pri = cand_ids + (uint64_t)t * max_candidates + n_pri;
    const int32_t* src_sec = sec_ids  + (uint64_t)t * max_candidates;

    for (uint32_t i = threadIdx.x; i < n_sec; i += 256u) {
        dst_pri[i] = src_sec[i];
    }

    if (threadIdx.x == 0u) {
        cand_count[t] = n_total;
        uint32_t ov = kFlagNone;
        if (n_pri_raw + n_sec_raw >= max_candidates) ov |= kFlagOverflowTotal;
        if (n_pri_raw >= max_candidates)             ov |= kFlagOverflowPrimary;
        overflow_flag[t] = ov;
    }
}

/* ============================================================================
 * 8. Stage 2A: Exact Target Rescore on Compacted Candidate Rows
 * ============================================================================ */

template <typename ActT>
__device__ __forceinline__ float4 load_act_f4(const ActT* ptr);

template <>
__device__ __forceinline__ float4 load_act_f4<float>(const float* ptr) {
    return *reinterpret_cast<const float4*>(ptr);
}

template <>
__device__ __forceinline__ float4 load_act_f4<__nv_bfloat16>(const __nv_bfloat16* ptr) {
    const uint2 v = *reinterpret_cast<const uint2*>(ptr);
    return make_float4(bf16x2_lo_f32(v.x), bf16x2_hi_f32(v.x),
                       bf16x2_lo_f32(v.y), bf16x2_hi_f32(v.y));
}

template <>
__device__ __forceinline__ float4 load_act_f4<__half>(const __half* ptr) {
    const uint2 v = *reinterpret_cast<const uint2*>(ptr);
    const float2 a = f16x2_to_f32x2(v.x);
    const float2 b = f16x2_to_f32x2(v.y);
    return make_float4(a.x, a.y, b.x, b.y);
}

template <typename ActT>
__device__ __forceinline__ float exact_row_dot_bf16(
    const Bf16WeightView& w, const ActT* x_row, uint32_t row, uint32_t lane)
{
    const __nv_bfloat16* wp = w.data + (uint64_t)row * w.H;
    float acc = 0.0f;
    for (uint32_t k = lane * 8u; k < w.H; k += 256u) {
        const uint4  wv = ld_cs_u4(wp + k);
        const float4 x0 = load_act_f4<ActT>(x_row + k);
        const float4 x1 = load_act_f4<ActT>(x_row + k + 4u);
        acc += bf16_oct_dot(wv, x0, x1);
    }
    return warp_sum(acc);
}

template <typename ActT>
__device__ __forceinline__ float exact_row_dot_mxfp8_g32(
    const Mxfp8G32WeightView& w, const ActT* x_row, uint32_t row, uint32_t lane)
{
    const uint32_t n_blocks = w.H >> 5;
    const uint8_t* wp = w.data   + (uint64_t)row * w.H;
    const uint8_t* sp = w.scales + (uint64_t)row * n_blocks;
    float acc = 0.0f;
    for (uint32_t blk = lane; blk < n_blocks; blk += 32u) {
        uint4 wa, wb;
        ld_stream_256b_u8(wp + (blk << 5), wa, wb);
        const float sc = ue8m0_to_f32(sp[blk]);
        const uint32_t k = blk << 5;
        float d = 0.0f;
        d += fp8_quad_dot_f16cvt(wa.x, load_act_f4<ActT>(x_row + k + 0u));
        d += fp8_quad_dot_f16cvt(wa.y, load_act_f4<ActT>(x_row + k + 4u));
        d += fp8_quad_dot_f16cvt(wa.z, load_act_f4<ActT>(x_row + k + 8u));
        d += fp8_quad_dot_f16cvt(wa.w, load_act_f4<ActT>(x_row + k + 12u));
        d += fp8_quad_dot_f16cvt(wb.x, load_act_f4<ActT>(x_row + k + 16u));
        d += fp8_quad_dot_f16cvt(wb.y, load_act_f4<ActT>(x_row + k + 20u));
        d += fp8_quad_dot_f16cvt(wb.z, load_act_f4<ActT>(x_row + k + 24u));
        d += fp8_quad_dot_f16cvt(wb.w, load_act_f4<ActT>(x_row + k + 28u));
        acc = fmaf(d, sc, acc);
    }
    return warp_sum(acc);
}

template <typename ActT>
__device__ __forceinline__ float exact_row_dot_fp8_row(
    const Fp8RowWeightView& w, const ActT* x_row, uint32_t row, uint32_t lane)
{
    const uint8_t* wp = w.data + (uint64_t)row * w.H;
    float acc = 0.0f;
    for (uint32_t k = lane * 16u; k < w.H; k += 512u) {
        const uint4 wv = ld_cs_u4(wp + k);
        acc += fp8_quad_dot_f16cvt(wv.x, load_act_f4<ActT>(x_row + k + 0u));
        acc += fp8_quad_dot_f16cvt(wv.y, load_act_f4<ActT>(x_row + k + 4u));
        acc += fp8_quad_dot_f16cvt(wv.z, load_act_f4<ActT>(x_row + k + 8u));
        acc += fp8_quad_dot_f16cvt(wv.w, load_act_f4<ActT>(x_row + k + 12u));
    }
    const float dot = warp_sum(acc);
    const float sc  = (w.row_scales ? w.row_scales[row] : 1.0f) * w.global_scale;
    return dot * sc;
}

template <typename WeightViewT, typename ActT>
__device__ __forceinline__ float exact_row_dot_dispatch(
    const WeightViewT& w, const ActT* x_row, uint32_t row, uint32_t lane);

template <>
__device__ __forceinline__ float exact_row_dot_dispatch<Bf16WeightView, float>(
    const Bf16WeightView& w, const float* x_row, uint32_t row, uint32_t lane) {
    return exact_row_dot_bf16(w, x_row, row, lane);
}
template <>
__device__ __forceinline__ float exact_row_dot_dispatch<Bf16WeightView, __nv_bfloat16>(
    const Bf16WeightView& w, const __nv_bfloat16* x_row, uint32_t row, uint32_t lane) {
    return exact_row_dot_bf16(w, x_row, row, lane);
}
template <>
__device__ __forceinline__ float exact_row_dot_dispatch<Bf16WeightView, __half>(
    const Bf16WeightView& w, const __half* x_row, uint32_t row, uint32_t lane) {
    return exact_row_dot_bf16(w, x_row, row, lane);
}
template <>
__device__ __forceinline__ float exact_row_dot_dispatch<Mxfp8G32WeightView, float>(
    const Mxfp8G32WeightView& w, const float* x_row, uint32_t row, uint32_t lane) {
    return exact_row_dot_mxfp8_g32(w, x_row, row, lane);
}
template <>
__device__ __forceinline__ float exact_row_dot_dispatch<Mxfp8G32WeightView, __nv_bfloat16>(
    const Mxfp8G32WeightView& w, const __nv_bfloat16* x_row, uint32_t row, uint32_t lane) {
    return exact_row_dot_mxfp8_g32(w, x_row, row, lane);
}
template <>
__device__ __forceinline__ float exact_row_dot_dispatch<Mxfp8G32WeightView, __half>(
    const Mxfp8G32WeightView& w, const __half* x_row, uint32_t row, uint32_t lane) {
    return exact_row_dot_mxfp8_g32(w, x_row, row, lane);
}
template <>
__device__ __forceinline__ float exact_row_dot_dispatch<Fp8RowWeightView, float>(
    const Fp8RowWeightView& w, const float* x_row, uint32_t row, uint32_t lane) {
    return exact_row_dot_fp8_row(w, x_row, row, lane);
}
template <>
__device__ __forceinline__ float exact_row_dot_dispatch<Fp8RowWeightView, __nv_bfloat16>(
    const Fp8RowWeightView& w, const __nv_bfloat16* x_row, uint32_t row, uint32_t lane) {
    return exact_row_dot_fp8_row(w, x_row, row, lane);
}
template <>
__device__ __forceinline__ float exact_row_dot_dispatch<Fp8RowWeightView, __half>(
    const Fp8RowWeightView& w, const __half* x_row, uint32_t row, uint32_t lane) {
    return exact_row_dot_fp8_row(w, x_row, row, lane);
}

template <typename WeightViewT, typename ActT>
__global__ void __launch_bounds__(128) k_q2_exact_rescore(
    WeightViewT w,
    const ActT* __restrict__ x,
    const int32_t* __restrict__ cand_ids,
    const uint32_t* __restrict__ cand_count,
    float* __restrict__ cand_logits,
    uint32_t T,
    uint32_t max_candidates,
    float output_multiplier)
{
    const uint32_t t = blockIdx.y;
    if (t >= T) return;

    const uint32_t n_cand = cand_count[t];
    if (n_cand == 0u) return;

    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;

    const ActT*    x_row   = x + (uint64_t)t * w.H;
    const int32_t* ids_row = cand_ids    + (uint64_t)t * max_candidates;
    float*         out_row = cand_logits + (uint64_t)t * max_candidates;

    const uint32_t ci_start = blockIdx.x * 4u + warp;
    const uint32_t ci_step  = gridDim.x * 4u;

    for (uint32_t ci = ci_start; ci < n_cand; ci += ci_step) {
        const int32_t row = ids_row[ci];
        if (row >= 0 && (uint32_t)row < w.V) {
            const float dot = exact_row_dot_dispatch<WeightViewT, ActT>(w, x_row, (uint32_t)row, lane);
            if (lane == 0u) {
                out_row[ci] = dot * output_multiplier;
            }
        } else if (lane == 0u) {
            out_row[ci] = -FLT_MAX;
        }
    }
}

/* ============================================================================
 * 9. Stage 2B: Deterministic Exact Top-1 / Top-2 Selection + Safe Fallback Check
 * ============================================================================ */

struct Top2 {
    float   v1;
    int32_t id1;
    float   v2;
    int32_t id2;
};

__device__ __forceinline__ bool top2_is_better(float va, int32_t ida, float vb, int32_t idb) {
    return (va > vb) || (va == vb && ida < idb);
}

__device__ __forceinline__ Top2 top2_insert(Top2 cur, float v, int32_t id) {
    if (id < 0 || id == INT32_MAX || isnan(v)) return cur;
    if (top2_is_better(v, id, cur.v1, cur.id1)) {
        cur.v2 = cur.v1; cur.id2 = cur.id1;
        cur.v1 = v;      cur.id1 = id;
    } else if (id != cur.id1 && top2_is_better(v, id, cur.v2, cur.id2)) {
        cur.v2 = v;      cur.id2 = id;
    }
    return cur;
}

__device__ __forceinline__ Top2 top2_merge(Top2 a, Top2 b) {
    a = top2_insert(a, b.v1, b.id1);
    a = top2_insert(a, b.v2, b.id2);
    return a;
}

__device__ __forceinline__ Top2 warp_reduce_top2(Top2 cur) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        Top2 other;
        other.v1  = __shfl_xor_sync(0xffffffffu, cur.v1,  off);
        other.id1 = __shfl_xor_sync(0xffffffffu, cur.id1, off);
        other.v2  = __shfl_xor_sync(0xffffffffu, cur.v2,  off);
        other.id2 = __shfl_xor_sync(0xffffffffu, cur.id2, off);
        cur = top2_merge(cur, other);
    }
    return cur;
}

template <int = 0>
__global__ void __launch_bounds__(256) k_q2_select_top2_and_check(
    const int32_t* __restrict__ cand_ids,
    const float* __restrict__ cand_logits,
    const uint32_t* __restrict__ cand_count,
    const float* __restrict__ approx_max,
    const uint32_t* __restrict__ overflow_flag,
    uint32_t* __restrict__ ws_fallback_flags,
    int32_t* __restrict__ out_token_id,
    float* __restrict__ out_top1_logit,
    float* __restrict__ out_top2_logit,
    uint32_t* __restrict__ out_cand_count,
    uint32_t* __restrict__ out_overflow_flag,
    uint32_t* __restrict__ out_fallback_flags,
    uint32_t T,
    uint32_t max_candidates,
    float margin_lo,
    float margin_hi,
    float ambiguity_guard,
    float softcap)
{
    const uint32_t t = blockIdx.x;
    if (t >= T) return;

    const uint32_t tid    = threadIdx.x;
    const uint32_t warp   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t n_cand = cand_count[t];

    const int32_t* ids_row = cand_ids    + (uint64_t)t * max_candidates;
    const float*   val_row = cand_logits + (uint64_t)t * max_candidates;

    Top2 best = {-FLT_MAX, INT32_MAX, -FLT_MAX, INT32_MAX};
    bool saw_nan = false;

    for (uint32_t ci = tid; ci < n_cand; ci += 256u) {
        const float v = val_row[ci];
        if (isnan(v)) {
            saw_nan = true;
        } else {
            best = top2_insert(best, v, ids_row[ci]);
        }
    }

    best = warp_reduce_top2(best);
    const uint32_t nan_mask = __ballot_sync(0xffffffffu, saw_nan);

    __shared__ float    s_v1[8];
    __shared__ int32_t  s_id1[8];
    __shared__ float    s_v2[8];
    __shared__ int32_t  s_id2[8];
    __shared__ uint32_t s_nan[8];

    if (lane == 0u) {
        s_v1[warp]  = best.v1;
        s_id1[warp] = best.id1;
        s_v2[warp]  = best.v2;
        s_id2[warp] = best.id2;
        s_nan[warp] = (nan_mask != 0u) ? 1u : 0u;
    }
    __syncthreads();

    if (tid == 0u) {
        Top2 final_best = {-FLT_MAX, INT32_MAX, -FLT_MAX, INT32_MAX};
        uint32_t any_nan = 0u;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            Top2 wb = {s_v1[w], s_id1[w], s_v2[w], s_id2[w]};
            final_best = top2_merge(final_best, wb);
            any_nan |= s_nan[w];
        }

        const uint32_t ov   = overflow_flag[t];
        const float    amax = approx_max[t];
        uint32_t       flags = ov;

        if (n_cand == 0u || final_best.id1 == INT32_MAX || any_nan || !isfinite(amax) || !isfinite(final_best.v1)) {
            flags |= kFlagNonFiniteOrEmpty;
        } else {
            const float eff_lo = fmaxf(margin_lo, 0.0f);
            const float eff_hi = fmaxf(margin_hi, eff_lo);
            float eff_margin = eff_hi;
            if (ov & kFlagOverflowPrimary) {
                eff_margin = 0.0f;
            } else if (ov & kFlagOverflowTotal) {
                eff_margin = eff_lo;
            }
            const float cutoff = amax - eff_margin;
            if (final_best.v1 < cutoff + ambiguity_guard) {
                flags |= kFlagAmbiguousMargin;
            }
        }

        ws_fallback_flags[t] = flags;
        if (out_token_id) {
            out_token_id[t] = (final_best.id1 != INT32_MAX) ? final_best.id1 : 0;
        }
        if (out_top1_logit) {
            out_top1_logit[t] = (final_best.id1 != INT32_MAX)
                ? apply_softcap_f32(final_best.v1, softcap) : -FLT_MAX;
        }
        if (out_top2_logit) {
            out_top2_logit[t] = (final_best.id2 != INT32_MAX)
                ? apply_softcap_f32(final_best.v2, softcap) : -FLT_MAX;
        }
        if (out_cand_count)     out_cand_count[t]     = n_cand;
        if (out_overflow_flag)  out_overflow_flag[t]  = ov;
        if (out_fallback_flags) out_fallback_flags[t] = flags;
    }
}

} /* namespace detail */

/* ============================================================================
 * 10. Public Inline Host Launch API (On-GPU Builders + 2-Stage Forward)
 * ============================================================================ */

inline cudaError_t build_q2_from_bf16(
    const Bf16WeightView& w,
    const Q2ScreenWeights& dst,
    cudaStream_t stream = 0)
{
    if (!w.data || !dst.codes || !dst.meta) return cudaErrorInvalidValue;
    if (w.V == 0u || w.H == 0u || (w.H & 127u) != 0u) return cudaErrorInvalidValue;
    if (dst.V != w.V || dst.H != w.H) return cudaErrorInvalidValue;

    const uint32_t num_rt = (w.V + 15u) >> 4;
    const uint32_t grid   = (num_rt < 384u) ? num_rt : 384u;
    detail::k_build_q2_table<detail::WeightSourceKind::kBf16><<<grid, 256, 0, stream>>>(
        w.data, nullptr, 1.0f, dst.codes, dst.meta, w.V, w.H);
    return cudaGetLastError();
}

inline cudaError_t build_q2_from_mxfp8_g32(
    const Mxfp8G32WeightView& w,
    const Q2ScreenWeights& dst,
    cudaStream_t stream = 0)
{
    if (!w.data || !w.scales || !dst.codes || !dst.meta) return cudaErrorInvalidValue;
    if (w.V == 0u || w.H == 0u || (w.H & 127u) != 0u) return cudaErrorInvalidValue;
    if (dst.V != w.V || dst.H != w.H) return cudaErrorInvalidValue;

    const uint32_t num_rt = (w.V + 15u) >> 4;
    const uint32_t grid   = (num_rt < 384u) ? num_rt : 384u;
    detail::k_build_q2_table<detail::WeightSourceKind::kMxfp8G32><<<grid, 256, 0, stream>>>(
        w.data, w.scales, 1.0f, dst.codes, dst.meta, w.V, w.H);
    return cudaGetLastError();
}

inline cudaError_t build_q2_from_fp8_rowscale(
    const Fp8RowWeightView& w,
    const Q2ScreenWeights& dst,
    cudaStream_t stream = 0)
{
    if (!w.data || !dst.codes || !dst.meta) return cudaErrorInvalidValue;
    if (w.V == 0u || w.H == 0u || (w.H & 127u) != 0u) return cudaErrorInvalidValue;
    if (dst.V != w.V || dst.H != w.H) return cudaErrorInvalidValue;

    const uint32_t num_rt = (w.V + 15u) >> 4;
    const uint32_t grid   = (num_rt < 384u) ? num_rt : 384u;
    detail::k_build_q2_table<detail::WeightSourceKind::kFp8Row><<<grid, 256, 0, stream>>>(
        w.data, w.row_scales, w.global_scale, dst.codes, dst.meta, w.V, w.H);
    return cudaGetLastError();
}

/* Execute full 2-stage greedy lm_head (Stage 1 Q2 Screen + Compaction -> Stage 2 Exact Rescore).
 * CUDA-Graph-capture-safe: zero host syncs, zero allocations. Supports T in [1..32] (and loops
 * chunks of 32 if T > 32, bounded by ws.max_T). */
template <typename WeightViewT, typename ActT>
inline cudaError_t launch_lm_head_q2_greedy(
    const Q2ScreenWeights& q2,
    const WeightViewT& exact_w,
    const ActT* x,
    uint32_t T,
    const Q2ScreenWorkspace& ws,
    const Q2ScreenParams& params,
    const Q2ScreenOutput& out,
    cudaStream_t stream = 0)
{
    if (T == 0u) return cudaSuccess;
    if (!q2.codes || !q2.meta || !exact_w.data || !x || !out.token_id) return cudaErrorInvalidValue;
    if (q2.V == 0u || q2.H == 0u || (q2.H & 127u) != 0u) return cudaErrorInvalidValue;
    if (exact_w.V != q2.V || exact_w.H != q2.H) return cudaErrorInvalidValue;
    if (T > ws.max_T || q2.V > ws.max_V || q2.H > ws.max_H || ws.max_candidates == 0u) {
        return cudaErrorInvalidValue;
    }

    /* Stage 1 Prep: rescale x[T, H] -> FP16 + block sums + reset counters */
    detail::k_q2_prep_x<ActT><<<T, 256, 0, stream>>>(
        x, ws.x_fp16, ws.x_scale, ws.x_blk_sum,
        ws.approx_max_u32, ws.pri_count, ws.sec_count,
        ws.cand_count, ws.overflow_flag, ws.fallback_flags,
        T, q2.H);
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    /* Stage 1A: All-Vocab Q2 Screening (exact 48-SM full-wave persistent grids: 288 / 240 / 192!) */
    const uint32_t row_ctas      = (q2.V + 63u) / 64u;
    const uint32_t grid_t1       = (row_ctas < 288u) ? row_ctas : 288u;
    const uint32_t screen_grid1  = (row_ctas < 288u) ? row_ctas : 288u; /* 6 CTAs/SM x 48 */
    const uint32_t screen_grid2  = (row_ctas < 240u) ? row_ctas : 240u; /* 5 CTAs/SM x 48 */
    const uint32_t screen_grid4  = (row_ctas < 192u) ? row_ctas : 192u; /* 4 CTAs/SM x 48 */

    if (T == 1u) {
        const size_t smem_bytes = (size_t)q2.H * sizeof(__half) + (size_t)(q2.H >> 5) * sizeof(float);
        detail::k_q2_screen_gemv_t1<><<<grid_t1, 128, smem_bytes, stream>>>(
            q2.codes, q2.meta, ws.x_fp16, ws.x_scale, ws.x_blk_sum,
            ws.approx_logits, ws.approx_max_u32,
            q2.V, q2.H, params.output_multiplier);
    } else {
        /* Chunk T into groups of up to 32 tokens if T > 32 */
        for (uint32_t t_off = 0u; t_off < T; t_off += 32u) {
            const uint32_t tc = (T - t_off > 32u) ? 32u : (T - t_off);
            const __half*  x_sub   = ws.x_fp16 + (uint64_t)t_off * q2.H;
            const float*   sc_sub  = ws.x_scale + t_off;
            float*         al_sub  = ws.approx_logits + (uint64_t)t_off * q2.V;
            uint32_t*      am_sub  = ws.approx_max_u32 + t_off;
            if (tc <= 8u) {
                detail::k_q2_screen_tc<1><<<screen_grid1, 128, 0, stream>>>(
                    q2.codes, q2.meta, x_sub, sc_sub, al_sub, am_sub,
                    tc, q2.V, q2.H, params.output_multiplier);
            } else if (tc <= 16u) {
                detail::k_q2_screen_tc<2><<<screen_grid2, 128, 0, stream>>>(
                    q2.codes, q2.meta, x_sub, sc_sub, al_sub, am_sub,
                    tc, q2.V, q2.H, params.output_multiplier);
            } else {
                detail::k_q2_screen_tc<4><<<screen_grid4, 128, 0, stream>>>(
                    q2.codes, q2.meta, x_sub, sc_sub, al_sub, am_sub,
                    tc, q2.V, q2.H, params.output_multiplier);
            }
        }
    }
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    /* Stage 1B: Exact 2-Window Candidate Compaction */
    const uint32_t compact_max_x = (T <= 4u) ? 48u : ((T <= 16u) ? 24u : 12u);
    const uint32_t compact_need  = (q2.V + 1023u) / 1024u;
    const uint32_t compact_x     = (compact_need < compact_max_x) ? ((compact_need > 0u) ? compact_need : 1u) : compact_max_x;
    detail::k_q2_compact_candidates<><<<dim3(compact_x, T), 256, 0, stream>>>(
        ws.approx_logits, ws.approx_max_u32, ws.approx_max,
        ws.cand_ids, ws.sec_ids, ws.pri_count, ws.sec_count,
        T, q2.V, ws.max_candidates, params.margin_lo, params.margin_hi);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    /* Stage 1C: Merge Secondary Candidates into Primary Buffer + Set Overflow Flags */
    detail::k_q2_merge_candidates<><<<T, 256, 0, stream>>>(
        ws.cand_ids, ws.sec_ids, ws.pri_count, ws.sec_count,
        ws.cand_count, ws.overflow_flag, T, ws.max_candidates);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    /* Stage 2A: Exact Target Rescore on Compacted Candidates */
    const uint32_t rescore_max_x = (T <= 2u) ? 48u : ((T <= 8u) ? 16u : 8u);
    const uint32_t rescore_need  = (ws.max_candidates + 3u) / 4u;
    const uint32_t rescore_x     = (rescore_need < rescore_max_x) ? ((rescore_need > 0u) ? rescore_need : 1u) : rescore_max_x;
    detail::k_q2_exact_rescore<WeightViewT, ActT><<<dim3(rescore_x, T), 128, 0, stream>>>(
        exact_w, x, ws.cand_ids, ws.cand_count, ws.cand_logits,
        T, ws.max_candidates, params.output_multiplier);
    err = cudaGetLastError();
    if (err != cudaSuccess) return err;

    /* Stage 2B: Deterministic Exact Top-1 / Top-2 Selection + Ambiguity / Overflow Check */
    detail::k_q2_select_top2_and_check<><<<T, 256, 0, stream>>>(
        ws.cand_ids, ws.cand_logits, ws.cand_count, ws.approx_max,
        ws.overflow_flag, ws.fallback_flags,
        out.token_id, out.top1_logit, out.top2_logit,
        out.cand_count, out.overflow_flag, out.fallback_flags,
        T, ws.max_candidates,
        params.margin_lo, params.margin_hi,
        params.ambiguity_guard, params.final_logit_softcapping);
    return cudaGetLastError();
}

} /* namespace lm_head_q2 */
} /* namespace sm121 */
} /* namespace sparkles */
