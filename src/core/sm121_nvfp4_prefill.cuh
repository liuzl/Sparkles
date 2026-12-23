#pragma once
/*
 * Reusable Header-Only Native SM121 (NVIDIA Blackwell GB10, sm_121a)
 * 2-Term Residual NVFP4 (OMMA.SF.16864, scale_vec::4X, UE4M3 block-16)
 * Early-TMA Dense Prefill GEMM + Quant-Once Grouped MoE Prefill.
 *
 * Zero-Overhead & Isolation Contract:
 *   - Strictly `-Isrc` header-only (`__device__ __forceinline__` + inline host launch templates)
 *     in `namespace sparkles::sm121::nvfp4_prefill`.
 *   - Zero model-specific includes, zero virtual calls, zero `-lcuda` DT_NEEDED dependency
 *     (resolves `cuTensorMapEncodeTiled` lazily via `cudaGetDriverEntryPointByVersion`).
 *   - Zero register spills (`STACK:0 LOCAL:0`) and zero device calls (`CALL.REL == 0`) across all kernels.
 *   - Zero `cuBLASLt`, zero BF16 weight dequantization staging.
 *
 * ============================================================================
 * Weight & Scale Layout Compatibility Guide (Zero Weight Re-Packing!)
 * ============================================================================
 *
 * 1. M5 (Mistral-5) & Generic Linear NVFP4:
 *    - W_data  : [N, K/2] row-major packed adjacent-nibble E2M1 (lo nibble = even k, hi nibble = odd k).
 *    - W_scale : [N, K/16] row-major linear UE4M3 block-16 scales (`WeightScaleLayout::LinearRowMajor`).
 *    - Scale2  : global FP32 `alpha_scale = W.scale2`, `row_scale = nullptr`.
 *    - Pass `W.data`, `W.scale` directly; `transpose_nvfp4_wsf` runs a ~3 us coalesced SMEM transpose
 *      to `W_sf_T[K/128, N]` (`uint2`), or pre-transpose once on model load and pass `pretransposed_wsf_T`.
 *
 * 2. Qwen4 (`Q4GB10` v1 Container — Dense & `E=256, H=2048, I=512, top_k=8` MoE):
 *    - W_data  : [N, K/2] (dense) or [E, N, K/2] (MoE, `Kp = align(K, 64) == K` when `K % 128 == 0`).
 *                Zero weight re-packing! Pass `WeightTensor::data` directly.
 *    - W_scale : cuBLASLt 128x4 swizzled UE4M3 block-16 scales (`WeightTensor::block_scales`) indexed by
 *                `swizzled_128x4_scale_offset(r, j, K/16)` (`WeightScaleLayout::Swizzled128x4`).
 *                Both dense (`transpose_nvfp4_wsf<WeightScaleLayout::Swizzled128x4>`) and MoE kernels
 *                read `Q4GB10` swizzled scales natively in-place with ZERO on-load re-swizzle!
 *                (Optionally pre-transpose dense weights once on load into `W_sf_T[K/128, N]` to skip the
 *                ~3 us per-call transpose.)
 *    - Scale2  : dense uses `alpha_scale = h_scale` (from `WeightTensor::scales[0]`), `row_scale = nullptr`;
 *                MoE uses per-expert device arrays `g_sc[E]`, `u_sc[E]`, `d_sc[E]` directly with
 *                `MoeGateUpLayout::Split` and `SwiGluActivation`.
 *
 * 3. Inkling-2-Mini (Official `safetensors` NVFP4 — Dense & `E=128, H=2048/2304, I=1024/1152/1536, top_k=8` MoE):
 *    - Dense (`DenseNvfp4Weight`):
 *      - W_data      : [N, K/2] packed E2M1 -> pass `w.data` directly.
 *      - W_scale     : [N, K/16] linear UE4M3 -> `WeightScaleLayout::LinearRowMajor`, pass `w.scale` directly.
 *      - Outer scale : per-row FP32 `w.outer_scale [N]` -> pass as `row_scale`, `alpha_scale = 1.0f`.
 *      - Direct-NVFP4 `wo` fusion: use `EpilogueStoreDirectNvfp4` to quantize the output tile straight
 *        from SMEM into NVFP4 (`out_q_hi`, optional `out_q_lo`, `out_sf`) with zero BF16 DRAM round-trip.
 *    - MoE (`d_w13`, `d_w2`):
 *      - `d_w13`       : [E, 2*I, H/2] interleaved `[gate_i, up_i]` -> `MoeGateUpLayout::FusedInterleaved`
 *                        (or `MoeGateUpLayout::FusedConcat` for `[gate; up]` checkpoints).
 *      - `d_w13_scale` : [E, 2*I, H/16] linear UE4M3 -> `WeightScaleLayout::LinearRowMajor`.
 *      - `d_w13_factor`: [E] per-expert FP32 scale; same for `d_w2`, `d_w2_scale`, `d_w2_factor`.
 *      - Activation    : `SoftcappedSwiGluActivation` (default caps 4.0 / 25.0) or `SwiGluActivation`.
 */

#include "core/sm121_primitives.cuh"

#include <cuda.h>
#include <cudaTypedefs.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <type_traits>

namespace sparkles {
namespace sm121 {
namespace nvfp4_prefill {

/* ============================================================================
 * 0A. Zero-Overhead Host-Cached Hardening Kill Switches (Default Enabled)
 *   - SPARKLES_SM121_PDL=0         : disable SM121 PDL across prefill TMA chains
 *   - SPARKLES_SM121_L2_DISCARD=0  : disable discard.global.L2 (CCTL.E.RML2)
 *   - SPARKLES_SM121_H1_HINTS=0    : disable L2::cache_hint (evict_first/last)
 * ============================================================================ */

inline bool env_flag_enabled(const char* name) {
    const char* v = std::getenv(name);
    if (!v || v[0] == '\0') return true;
    return std::strcmp(v, "0") != 0 && std::strcmp(v, "false") != 0 &&
           std::strcmp(v, "FALSE") != 0 && std::strcmp(v, "off") != 0;
}

inline bool pdl_env_enabled() {
    static const bool enabled = env_flag_enabled("SPARKLES_SM121_PDL");
    return enabled;
}

inline bool l2_discard_env_enabled() {
    static const bool enabled = env_flag_enabled("SPARKLES_SM121_L2_DISCARD");
    return enabled;
}

inline bool h1_hints_env_enabled() {
    static const bool enabled = env_flag_enabled("SPARKLES_SM121_H1_HINTS");
    return enabled;
}

/* MoE Down H-band L2 swizzle width in 128-col n_tiles (SPARKLES_MOE_DOWN_HBAND):
 *   - Default 4 (512 cols/band = 8.0 MiB contiguous FP32 acc_scratch @ M=4096, 3x < 24 MiB L2).
 *   - 0 disables H-banding (legacy un-swizzled row-major acc_scratch for A/B).
 *   - Supports e.g. {0, 2, 4, 8}; auto-falls back to 0 if H <= band_n*128 or (H/128) % band_n != 0. */
inline uint32_t moe_down_hband_env() {
    static const uint32_t val = []() -> uint32_t {
        const char* v = std::getenv("SPARKLES_MOE_DOWN_HBAND");
        if (!v || v[0] == '\0') return 4u;
        char* end = nullptr;
        const long parsed = std::strtol(v, &end, 10);
        if (end == v || parsed <= 0) return 0u;
        return static_cast<uint32_t>(parsed);
    }();
    return val;
}

inline uint32_t moe_down_hband_tiles(uint32_t H) {
    const uint32_t req = moe_down_hband_env();
    if (req == 0u || (H & 127u) != 0u) return 0u;
    const uint32_t n_tiles = H >> 7;
    if (n_tiles <= req || (n_tiles % req) != 0u) return 0u;
    return req;
}

inline uint32_t moe_down_hband_cols(uint32_t H) {
    return moe_down_hband_tiles(H) << 7;
}

/* Optional 1-term MoE mid outer scale override (SPARKLES_MOE_1TERM_MID_SCALE2, default 0 = use cfg.mid_scale2).
 * Raising from 0.125 -> 0.5 or 1.0 extends 1-term SwiGLU headroom from [-336, 336] -> [-1344, 1344] / [-2688, 2688]. */
inline float moe_1term_mid_scale2_env() {
    static const float val = []() -> float {
        const char* v = std::getenv("SPARKLES_MOE_1TERM_MID_SCALE2");
        if (!v || v[0] == '\0') return 0.0f;
        char* end = nullptr;
        const float parsed = std::strtof(v, &end);
        if (end == v || !(parsed > 0.0f)) return 0.0f;
        return parsed;
    }();
    return val;
}

/* Optional adaptive 1.0x-term MoE down residual rescue threshold (SPARKLES_MOE_ADAPTIVE_DOWN_THRESH, default 0 = off).
 * When > 0, each (tile, col64) runs 1-term unless any block overflows UE4M3 or tile relL2 > thresh (1e9 = overflow-only). */
inline float moe_adaptive_down_thresh_env() {
    static const float val = []() -> float {
        const char* v = std::getenv("SPARKLES_MOE_ADAPTIVE_DOWN_THRESH");
        if (!v || v[0] == '\0') return 0.0f;
        char* end = nullptr;
        const float parsed = std::strtof(v, &end);
        if (end == v || !(parsed > 0.0f)) return 0.0f;
        return parsed;
    }();
    return val;
}

/* ============================================================================
 * 0. Layout Enums, Public Descriptors & Scratch Workspace Sizing
 * ============================================================================ */

enum class WeightScaleLayout : uint32_t {
    LinearRowMajor = 0u, /* [N, K/16] contiguous row-major UE4M3 (M5, Inkling-2) */
    Swizzled128x4  = 1u, /* cuBLASLt / Q4GB10 128x4 swizzled UE4M3 (Qwen4) */
};

enum class MoeGateUpLayout : uint32_t {
    Split            = 0u, /* Separate w_gate [E, I, H/2] and w_up [E, I, H/2] (Qwen4) */
    FusedInterleaved = 1u, /* Single w_gate_up [E, 2*I, H/2], row 2i=gate, 2i+1=up (Inkling-2) */
    FusedConcat      = 2u, /* Single w_gate_up [E, 2*I, H/2], rows [0..I)=gate, [I..2I)=up */
};

/* Exact cuBLASLt / Q4GB10 128x4 NVFP4 scale swizzle byte offset.
 * r: output row [0, Np), j: block-16 index [0, J) where J = Kp / 16 (multiple of 4). */
__host__ __device__ __forceinline__ uint64_t swizzled_128x4_scale_offset(
    uint64_t r, uint64_t j, uint64_t J)
{
    const uint64_t tile    = ((r >> 7) * (J >> 2) + (j >> 2)) << 9; /* * 512 */
    const uint64_t in_tile = ((r & 31ull) << 4) | (((r & 127ull) >> 5) << 2) | (j & 3ull);
    return tile + in_tile;
}

static inline size_t align_up_256(size_t n) {
    return (n + 255u) & ~static_cast<size_t>(255u);
}

/* Pre-quantized 2-term residual NVFP4 activation view for [M, K] (K % 128 == 0).
 * Quantized once and reusable across multiple dense or MoE projections. */
struct QuantizedAct2TermView {
    uint8_t* x_q_hi     = nullptr; /* [M, K/2] packed E2M1 primary term (256B aligned) */
    uint8_t* x_q_lo     = nullptr; /* [M, K/2] packed E2M1 residual term (256B aligned) */
    uint4*   x_sf_2t_T  = nullptr; /* [K/128, M] transposed uint4: {hi0..3, hi4..7, lo0..3, lo4..7} (dense TMA) */
    uint4*   x_sf_2t_rm = nullptr; /* optional [M, K/128] row-major uint4 (MoE / scatter) */
    float*   x_scale2   = nullptr; /* [M] per-token FP32 dynamic scale = tok_amax / (448*6) */
    uint32_t M          = 0u;
    uint32_t K          = 0u;
};

/* Pre-quantized 1-term NVFP4 activation view for [M, K] (K % 128 == 0).
 * Halves activation memory, scale bandwidth, and OMMA TC FLOPs vs 2-term. */
struct QuantizedAct1TermView {
    uint8_t* x_q_hi     = nullptr; /* [M, K/2] packed E2M1 primary term (256B aligned) */
    uint2*   x_sf_1t_T  = nullptr; /* [K/128, M] transposed uint2: {hi0..3, hi4..7} (dense TMA) */
    uint2*   x_sf_1t_rm = nullptr; /* optional [M, K/128] row-major uint2 */
    float*   x_scale2   = nullptr; /* [M] per-token FP32 dynamic scale = tok_amax / (448*6) */
    uint32_t M          = 0u;
    uint32_t K          = 0u;
};

/* Dense NVFP4 weight descriptor for W [N, K] (K % 128 == 0, N % 128 == 0). */
struct DenseNvfp4WeightView {
    const uint8_t* w_data              = nullptr; /* [N, K/2] packed E2M1 (16B aligned) */
    const uint8_t* w_scale             = nullptr; /* UE4M3 block-16 scales in LinearRowMajor or Swizzled128x4 */
    const uint2*   pretransposed_wsf_T = nullptr; /* Optional precomputed [K/128, N] uint2 (skips transpose!) */
    const float*   row_scale           = nullptr; /* Optional [N] per-output-row FP32 scale (Inkling-2) */
    float          alpha_scale         = 1.0f;    /* Global scalar FP32 scale (M5 / Qwen4) */
    uint32_t       N                   = 0u;
    uint32_t       K                   = 0u;
};

/* Dense GEMM launch configuration & workspace (caller-owned, zero hidden allocations). */
struct DensePrefillConfig {
    uint2*    d_wsf_T_scratch = nullptr; /* [K/128, N] uint2 if pretransposed_wsf_T == nullptr */
    uint32_t* d_bn_done       = nullptr; /* Optional [ceil(M/128)] uint32_t for last-CTA L2 discard */
    uint32_t  force_bn        = 0u;      /* 0 = auto (128 or 256), 128 or 256 to force tile N */
    bool      enable_pdl      = true;
    bool      discard_x_l2    = false;   /* Set true ONLY on the final consumer of QuantizedAct2TermView! */
    bool      streaming_store = false;   /* Optional hint; auto-enabled when output > 20 MiB */
};

/* ============================================================================
 * 1. Templated Zero-Overhead Dense Epilogue Policies
 * ============================================================================ */

struct EpilogueStoreBf16 {
    __nv_bfloat16* Y = nullptr; /* [M, N] row-major BF16 */
    static constexpr bool kReadsY       = false;
    static constexpr bool kDirectNvfp4  = false;
};

struct EpilogueResidualAddBf16 {
    __nv_bfloat16*       Y        = nullptr; /* [M, N] row-major BF16 output */
    const __nv_bfloat16* residual = nullptr; /* [M, N] row-major BF16 residual (nullptr => in-place Y += X@W^T) */
    static constexpr bool kReadsY       = true;
    static constexpr bool kDirectNvfp4  = false;
};

/* Direct SMEM -> NVFP4 output quantization epilogue (zero BF16 DRAM round-trip!).
 * - Always writes primary E2M1 `out_q_hi [M, N/2]`.
 * - If `out_sf_rm != nullptr`: writes linear UE4M3 block-16 scales `[M, N/16]` (1-term NVFP4).
 * - If `out_q_lo != nullptr` and `out_sf_2t_T != nullptr`: ALSO emits the 2nd residual term
 *   directly in transposed `[N/128, M]` `uint4` layout ready for a chained 2-term NVFP4 GEMM!
 * - `out_scale2` is the fixed outer scale (default `1.0f`: represents magnitudes in `[2^-10, 2688.0]`;
 *   set e.g. `0.125f` for `[2^-13, 336.0]`). */
struct EpilogueStoreDirectNvfp4 {
    uint8_t* out_q_hi    = nullptr; /* [M, N/2] packed E2M1 primary term (16B aligned) */
    uint8_t* out_q_lo    = nullptr; /* Optional [M, N/2] packed E2M1 residual term */
    uint8_t* out_sf_rm   = nullptr; /* Optional [M, N/16] linear UE4M3 primary scales */
    uint4*   out_sf_2t_T = nullptr; /* Optional [N/128, M] transposed 2-term scales */
    float    out_scale2  = 1.0f;
    static constexpr bool kReadsY       = false;
    static constexpr bool kDirectNvfp4  = true;
};

/* ============================================================================
 * 2. Templated Zero-Overhead MoE Activation Policies & Descriptors
 * ============================================================================ */

struct SwiGluActivation {
    __device__ __forceinline__ float operator()(float g, float u) const {
        return fast_silu_f32(g) * u;
    }
};

struct SoftcappedSwiGluActivation {
    float gate_cap     = 4.0f;
    float inv_gate_cap = 0.25f;
    float up_cap       = 25.0f;
    float inv_up_cap   = 0.04f;

    SoftcappedSwiGluActivation() = default;
    __host__ __device__ __forceinline__ SoftcappedSwiGluActivation(float gc, float uc)
        : gate_cap(gc), inv_gate_cap(1.0f / gc), up_cap(uc), inv_up_cap(1.0f / uc) {}

    __device__ __forceinline__ float operator()(float g, float u) const {
        float tg, tu;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
        asm("tanh.approx.f32 %0, %1;" : "=f"(tg) : "f"(g * inv_gate_cap));
        asm("tanh.approx.f32 %0, %1;" : "=f"(tu) : "f"(u * inv_up_cap));
#else
        tg = tanhf(g * inv_gate_cap);
        tu = tanhf(u * inv_up_cap);
#endif
        return (tg * gate_cap) * fast_sigmoid_f32(g) * (tu * up_cap);
    }
};

struct alignas(16) MoeTileMeta {
    uint16_t expert;    /* bits 0..14: expert id; bit 15: 1 if final tile of expert (L2::evict_first) */
    uint16_t tok_cnt;   /* 1..BM */
    uint32_t tok_start; /* starting index in sorted token array [0..P-1] */
    uint32_t done_cnt;  /* atomic counter for last-reader L2 discard of mid buffer */
    uint32_t _pad;
};

static constexpr uint32_t kMoeMaxExperts = 512u;

/* Grouped NVFP4 MoE weight descriptor covering Qwen4 (Split + Swizzled128x4)
 * and Inkling-2 (FusedInterleaved/FusedConcat + LinearRowMajor). */
struct MoeNvfp4WeightsView {
    /* Gate / Up weights:
     * - Split: use w_gate/w_gate_scale/w_gate_sc AND w_up/w_up_scale/w_up_sc.
     * - FusedInterleaved / FusedConcat: use w_gate/w_gate_scale/w_gate_sc as w_gate_up [E, 2*I, H/2]. */
    const uint8_t* w_gate       = nullptr; /* [E, I, H/2] or [E, 2*I, H/2] */
    const uint8_t* w_gate_scale = nullptr; /* UE4M3 block-16 scales */
    const float*   w_gate_sc    = nullptr; /* [E] per-expert FP32 scale */

    const uint8_t* w_up         = nullptr; /* [E, I, H/2] (Split only) */
    const uint8_t* w_up_scale   = nullptr; /* UE4M3 block-16 scales (Split only) */
    const float*   w_up_sc      = nullptr; /* [E] per-expert FP32 scale (Split only) */

    /* Down weights: [E, H, I/2] */
    const uint8_t* w_down       = nullptr;
    const uint8_t* w_down_scale = nullptr;
    const float*   w_down_sc    = nullptr; /* [E] per-expert FP32 scale */

    /* Optional explicit per-expert byte strides (0 => tightly packed).
     * Useful for Q4GB10 when Np = align(N, 128) differs from N (always equal when I, H % 128 == 0). */
    size_t gate_scale_exp_stride = 0u;
    size_t up_scale_exp_stride   = 0u;
    size_t down_scale_exp_stride = 0u;

    uint32_t E = 0u; /* Number of experts (<= 512) */
    uint32_t H = 0u; /* Hidden dim (multiple of 128) */
    uint32_t I = 0u; /* Intermediate dim per expert (multiple of 128) */
};

/* Caller-owned flat GPU workspace for grouped NVFP4 MoE prefill (zero internal cudaMalloc). */
struct MoePrefillScratch {
    uint8_t* base  = nullptr;
    size_t   bytes = 0u;
};

struct MoeLaunchConfig {
    uint32_t force_bm         = 0u;     /* 0 = adaptive (64 vs 128), or explicit 64 / 128 */
    float    mid_scale2       = 0.125f; /* Fixed outer scale for fused 2-term mid NVFP4 (0.125 -> range [-336, 336]) */
    bool     enable_pdl       = true;
    bool     discard_l2       = true;
    bool     accumulate_out   = false;  /* false => Y = moe(X), true => Y += moe(X) */
    bool     sort_tiles_desc  = false;  /* true => sort experts by descending count (largest tiles first!) */
    bool      skip_bf16_cast     = false;  /* true => skip Stage 4 FP32->BF16 cast; caller consumes *out_acc_f32 directly */
    float**   out_acc_f32        = nullptr;/* optional: receives internal d_acc_f32 pointer when skip_bf16_cast=true */
    uint32_t* out_acc_hband_cols = nullptr;/* optional: receives acc_f32 band_H cols (0 => [M, H], >0 => [H/band_H, M, band_H]) */
    bool      one_term_gate_up        = false;  /* true => opt-in 1-term W4A4 (x_q_hi only) for Stage 1 + Stage 2 */
    bool      one_term_down           = false;  /* true => opt-in 1-term W4A4 (mid_q_hi only) for Stage 2 mid-quant + Stage 3 */
    bool      down_bn256              = false;  /* true => opt-in BN=256 (8-warp) MoE down TMA kernel (halves mid TMA traffic!) */
    float     one_term_mid_scale2     = 0.0f;   /* >0 => opt-in mid_scale2 override for 1-term down (e.g. 0.5f => [-1344, 1344]) */
    float     adaptive_down_lo_thresh = 0.0f;   /* >0 => opt-in adaptive 1.0x-term down (2-term rescue on overflow or tile relL2 > thresh; 1e9f = overflow-only) */
};

/* Compute exact flat scratch byte requirement for `launch_nvfp4_moe_prefill_2term`. */
inline size_t moe_prefill_scratch_bytes(uint32_t M, uint32_t top_k, uint32_t E, uint32_t H, uint32_t I) {
    const size_t P         = static_cast<size_t>(M) * static_cast<size_t>(top_k);
    const size_t max_tiles = std::min(P, static_cast<size_t>(E) + (P / 64u) + 1u);
    size_t off = 0u;
    off += align_up_256(4u * sizeof(uint32_t));               /* d_num_tiles[4] */
    off += align_up_256(max_tiles * sizeof(MoeTileMeta));     /* d_tiles */
    off += align_up_256(P * sizeof(int32_t));                 /* d_sorted_tok */
    off += align_up_256(P * sizeof(float));                   /* d_sorted_w */
    off += align_up_256(static_cast<size_t>(M) * H);          /* d_x_q_2t (interleaved hi+lo per k128) */
    off += align_up_256(static_cast<size_t>(M) * (H >> 3));   /* d_x_sf_2t ([M, H/128] uint4) */
    off += align_up_256(static_cast<size_t>(M) * sizeof(float)); /* d_x_scale2 */
    off += align_up_256(P * (I >> 1));                        /* d_mid_q_hi */
    off += align_up_256(P * (I >> 1));                        /* d_mid_q_lo */
    off += align_up_256(P * (I >> 3));                        /* d_mid_sf ([P, I/128] uint4) */
    off += align_up_256(static_cast<size_t>(M) * H * sizeof(float)); /* d_acc_f32 */
    return off;
}

/* Compute flat scratch byte requirement for `quantize_bf16_to_nvfp4_2term`. */
inline size_t dense_act_2term_bytes(uint32_t M, uint32_t K, bool include_row_major_sf = false) {
    size_t off = 0u;
    off += align_up_256(static_cast<size_t>(M) * (K >> 1));          /* x_q_hi */
    off += align_up_256(static_cast<size_t>(M) * (K >> 1));          /* x_q_lo */
    off += align_up_256(static_cast<size_t>(K >> 7) * M * sizeof(uint4)); /* x_sf_2t_T */
    if (include_row_major_sf) {
        off += align_up_256(static_cast<size_t>(M) * (K >> 7) * sizeof(uint4)); /* x_sf_2t_rm */
    }
    off += align_up_256(static_cast<size_t>(M) * sizeof(float));     /* x_scale2 */
    return off;
}

inline QuantizedAct2TermView make_act_2term_view(
    uint8_t* base, uint32_t M, uint32_t K, bool include_row_major_sf = false)
{
    QuantizedAct2TermView v{};
    size_t off = 0u;
    v.x_q_hi    = base + off; off += align_up_256(static_cast<size_t>(M) * (K >> 1));
    v.x_q_lo    = base + off; off += align_up_256(static_cast<size_t>(M) * (K >> 1));
    v.x_sf_2t_T = reinterpret_cast<uint4*>(base + off);
    off += align_up_256(static_cast<size_t>(K >> 7) * M * sizeof(uint4));
    if (include_row_major_sf) {
        v.x_sf_2t_rm = reinterpret_cast<uint4*>(base + off);
        off += align_up_256(static_cast<size_t>(M) * (K >> 7) * sizeof(uint4));
    }
    v.x_scale2 = reinterpret_cast<float*>(base + off);
    v.M = M;
    v.K = K;
    return v;
}

/* Compute flat scratch byte requirement for `quantize_bf16_to_nvfp4_1term`. */
inline size_t dense_act_1term_bytes(uint32_t M, uint32_t K, bool include_row_major_sf = false) {
    size_t off = 0u;
    off += align_up_256(static_cast<size_t>(M) * (K >> 1));               /* x_q_hi */
    off += align_up_256(static_cast<size_t>(K >> 7) * M * sizeof(uint2)); /* x_sf_1t_T */
    if (include_row_major_sf) {
        off += align_up_256(static_cast<size_t>(M) * (K >> 7) * sizeof(uint2)); /* x_sf_1t_rm */
    }
    off += align_up_256(static_cast<size_t>(M) * sizeof(float));          /* x_scale2 */
    return off;
}

inline QuantizedAct1TermView make_act_1term_view(
    uint8_t* base, uint32_t M, uint32_t K, bool include_row_major_sf = false)
{
    QuantizedAct1TermView v{};
    size_t off = 0u;
    v.x_q_hi    = base + off; off += align_up_256(static_cast<size_t>(M) * (K >> 1));
    v.x_sf_1t_T = reinterpret_cast<uint2*>(base + off);
    off += align_up_256(static_cast<size_t>(K >> 7) * M * sizeof(uint2));
    if (include_row_major_sf) {
        v.x_sf_1t_rm = reinterpret_cast<uint2*>(base + off);
        off += align_up_256(static_cast<size_t>(M) * (K >> 7) * sizeof(uint2));
    }
    v.x_scale2 = reinterpret_cast<float*>(base + off);
    v.M = M;
    v.K = K;
    return v;
}

/* ============================================================================
 * 3. Internal SM121 PTX Primitives & Zero-`-lcuda` TMA Descriptor Runtime
 * ============================================================================ */

namespace detail {

__device__ __forceinline__ uint32_t pdl_ld_u32(const uint32_t* ptr) {
    uint32_t v;
    asm volatile("ld.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
    return v;
}

__device__ __forceinline__ uint2 pdl_ld_u2(const uint2* ptr) {
    uint2 v;
    asm volatile("ld.global.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(ptr) : "memory");
    return v;
}

__device__ __forceinline__ uint4 pdl_ld_u4(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr) : "memory");
    return v;
}

__device__ __forceinline__ uint2 ld_nc_u2(const void* ptr) {
    uint2 v;
    asm volatile("ld.global.nc.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(ptr));
    return v;
}

__device__ __forceinline__ uint32_t atom_global_acq_rel_add_u32(uint32_t* addr, uint32_t val) {
    uint32_t prev;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("atom.global.acq_rel.gpu.add.u32 %0, [%1], %2;"
                 : "=r"(prev) : "l"(addr), "r"(val) : "memory");
#else
    prev = atomicAdd(addr, val);
#endif
    return prev;
}

__device__ __forceinline__ void pdl_wait_flags(uint32_t pdl_flags) {
    if (pdl_flags & 1u) pdl_wait_fenced(pdl_flags >> 2);
}

__device__ __forceinline__ void pdl_signal_flags(uint32_t pdl_flags) {
    if (pdl_flags & 2u) pdl_launch_dependents();
}

__device__ __forceinline__ void st_cs_u4(void* dst, uint4 v) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

__device__ __forceinline__ void st_cs_zero_256b(void* dst) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    const uint32_t z = 0u;
    asm volatile("st.global.cs.v8.u32 [%0], {%1, %1, %1, %1, %1, %1, %1, %1};"
                 :: "l"(dst), "r"(z) : "memory");
#else
    const uint4 zv = make_uint4(0u, 0u, 0u, 0u);
    uint4* p = reinterpret_cast<uint4*>(dst);
    st_cs_u4(p + 0, zv);
    st_cs_u4(p + 1, zv);
#endif
}

__device__ __forceinline__ void st_cs_u2(void* dst, uint2 v) {
    asm volatile("st.global.cs.v2.u32 [%0], {%1, %2};"
                 :: "l"(dst), "r"(v.x), "r"(v.y) : "memory");
}

__device__ __forceinline__ void red_add_f32x4(float* addr, float v0, float v1, float v2, float v3) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("red.global.add.v4.f32 [%0], {%1, %2, %3, %4};"
                 :: "l"(addr), "f"(v0), "f"(v1), "f"(v2), "f"(v3) : "memory");
#else
    atomicAdd(addr + 0, v0);
    atomicAdd(addr + 1, v1);
    atomicAdd(addr + 2, v2);
    atomicAdd(addr + 3, v3);
#endif
}

__device__ __forceinline__ uint32_t bf16x2_absmax(uint32_t a, uint32_t b) {
    uint32_t out;
    asm("{\n\t"
        ".reg .b32 aa, bb;\n\t"
        "and.b32 aa, %1, 0x7fff7fff;\n\t"
        "and.b32 bb, %2, 0x7fff7fff;\n\t"
        "max.bf16x2 %0, aa, bb;\n\t"
        "}" : "=r"(out) : "r"(a), "r"(b));
    return out;
}

__device__ __forceinline__ uint32_t bf16x2_max(uint32_t a, uint32_t b) {
    uint32_t out;
    asm("max.bf16x2 %0, %1, %2;" : "=r"(out) : "r"(a), "r"(b));
    return out;
}

/* Zero-bank-conflict 64B SMEM swizzle matching CU_TENSOR_MAP_SWIZZLE_64B & ldmatrix.m8n8.x4. */
__device__ __forceinline__ uint32_t swiz_w64_u4(uint32_t row, uint32_t c4) {
    return c4 ^ ((row >> 1) & 3u);
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr)
{
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(s));
}

template <int N_WAIT>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT) : "memory");
}

__device__ __forceinline__ uint64_t l2_evict_last_policy() {
    unsigned long long p = 0;
#if SPARKLES_HAS_L2_CACHE_HINT
    asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
#endif
    return static_cast<uint64_t>(p);
}

__device__ __forceinline__ uint64_t l2_policy_for_tile(bool evict_w) {
    unsigned long long pol = 0;
#if SPARKLES_HAS_L2_CACHE_HINT
    if (evict_w) {
        asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    } else {
        asm("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(pol));
    }
#else
    (void)evict_w;
#endif
    return static_cast<uint64_t>(pol);
}

/* Native SM121 8x FP32 -> packed 32-bit E2M1x8 via 4x cvt.rn.satfinite.e2m1x2.f32. */
__device__ __forceinline__ uint32_t f32x8_to_e2m1x8(
    float v0, float v1, float v2, float v3,
    float v4, float v5, float v6, float v7)
{
    uint32_t out;
    asm("{\n\t"
        ".reg .b8 b0, b1, b2, b3;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 b3, %8, %7;\n\t"
        "mov.b32 %0, {b0, b1, b2, b3};\n\t"
        "}"
        : "=r"(out)
        : "f"(v0), "f"(v1), "f"(v2), "f"(v3),
          "f"(v4), "f"(v5), "f"(v6), "f"(v7));
    return out;
}

/* Native SM121 branchless FP32 (>= 0) -> UE4M3 scale byte (clamps > 448 to 0x7E). */
__device__ __forceinline__ uint8_t f32_to_ue4m3_fast(float v) {
    uint16_t h;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %1;" : "=h"(h) : "f"(v));
    return static_cast<uint8_t>(h & 0x7Fu);
}

/* Native SM121 OMMA.SF.16864 NVFP4 block-16 UE4M3 Tensor Core instruction. */
template <uint16_t TID_B>
__device__ __forceinline__ void mma_m16n8k64_nvf4_ue4m3(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb)
{
    const uint16_t bidA = 0u, tidA = 0u, bidB = 0u, tidB = TID_B;
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
        "%10, {%11, %12}, %13, {%14, %15};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(sfa), "h"(bidA), "h"(tidA),
          "r"(sfb), "h"(bidB), "h"(tidB));
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
__device__ __forceinline__ void mbar_init(uint64_t* m, uint32_t cnt) {
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(m));
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(s), "r"(cnt) : "memory");
}

__device__ __forceinline__ void mbar_expect_tx(uint64_t* m, uint32_t bytes) {
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(m));
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(s), "r"(bytes) : "memory");
}

__device__ __forceinline__ void mbar_wait(uint64_t* m, uint32_t phase) {
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(m));
    asm volatile(
        "{\n\t.reg .pred p;\n\t"
        "L_SM121_MBW_%=:\n\t"
        "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n\t"
        "@!p bra L_SM121_MBW_%=;\n\t}\n"
        :: "r"(s), "r"(phase) : "memory");
}

__device__ __forceinline__ void tma_load_2d(
    void* smem_dst, const CUtensorMap* tmap, uint64_t* mbar, int32_t c0, int32_t c1)
{
    const uint32_t ds = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    const uint32_t ms = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
        "[%0], [%1, {%2, %3}], [%4];\n"
        :: "r"(ds), "l"(tmap), "r"(c0), "r"(c1), "r"(ms) : "memory");
}

__device__ __forceinline__ void tma_load_2d_hint(
    void* smem_dst, const CUtensorMap* tmap, uint64_t* mbar, int32_t c0, int32_t c1, uint64_t hint)
{
#if SPARKLES_HAS_L2_CACHE_HINT
    const uint32_t ds = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    const uint32_t ms = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint "
        "[%0], [%1, {%2, %3}], [%4], %5;\n"
        :: "r"(ds), "l"(tmap), "r"(c0), "r"(c1), "r"(ms), "l"(hint) : "memory");
#else
    (void)hint;
    tma_load_2d(smem_dst, tmap, mbar, c0, c1);
#endif
}
#endif

/* Quantize 16 FP32 values into 2-term residual NVFP4 (block-16 UE4M3). */
__device__ __forceinline__ void quant_block16_2term_f32_regs(
    float v0,  float v1,  float v2,  float v3,
    float v4,  float v5,  float v6,  float v7,
    float v8,  float v9,  float v10, float v11,
    float v12, float v13, float v14, float v15,
    float bmax_hi, float x_scale2, float inv_xs2_div6,
    uint2& qh, uint2& ql, uint8_t& sf_hi, uint8_t& sf_lo)
{
    qh    = make_uint2(0u, 0u);
    ql    = make_uint2(0u, 0u);
    sf_hi = 0u;
    sf_lo = 0u;
    if (!(bmax_hi > 0.0f)) return;

    sf_hi = f32_to_ue4m3_fast(bmax_hi * inv_xs2_div6);
    if (sf_hi == 0u) sf_hi = 1u;
    const float eff_s = e4m3_to_f32(sf_hi) * x_scale2;
    const float inv_s = fast_rcp_f32(eff_s);
    qh.x = f32x8_to_e2m1x8(v0 * inv_s, v1 * inv_s, v2 * inv_s, v3 * inv_s,
                           v4 * inv_s, v5 * inv_s, v6 * inv_s, v7 * inv_s);
    qh.y = f32x8_to_e2m1x8(v8 * inv_s, v9 * inv_s, v10 * inv_s, v11 * inv_s,
                           v12 * inv_s, v13 * inv_s, v14 * inv_s, v15 * inv_s);

    uint32_t d0, d1, d2, d3, d4, d5, d6, d7;
    e2m1x8_to_bf16x2x4_sm121(qh.x, d0, d1, d2, d3);
    e2m1x8_to_bf16x2x4_sm121(qh.y, d4, d5, d6, d7);
    v0  = fmaf(-bf16x2_lo_f32(d0), eff_s, v0);  v1  = fmaf(-bf16x2_hi_f32(d0), eff_s, v1);
    v2  = fmaf(-bf16x2_lo_f32(d1), eff_s, v2);  v3  = fmaf(-bf16x2_hi_f32(d1), eff_s, v3);
    v4  = fmaf(-bf16x2_lo_f32(d2), eff_s, v4);  v5  = fmaf(-bf16x2_hi_f32(d2), eff_s, v5);
    v6  = fmaf(-bf16x2_lo_f32(d3), eff_s, v6);  v7  = fmaf(-bf16x2_hi_f32(d3), eff_s, v7);
    v8  = fmaf(-bf16x2_lo_f32(d4), eff_s, v8);  v9  = fmaf(-bf16x2_hi_f32(d4), eff_s, v9);
    v10 = fmaf(-bf16x2_lo_f32(d5), eff_s, v10); v11 = fmaf(-bf16x2_hi_f32(d5), eff_s, v11);
    v12 = fmaf(-bf16x2_lo_f32(d6), eff_s, v12); v13 = fmaf(-bf16x2_hi_f32(d6), eff_s, v13);
    v14 = fmaf(-bf16x2_lo_f32(d7), eff_s, v14); v15 = fmaf(-bf16x2_hi_f32(d7), eff_s, v15);

    const float bmax_lo = fmaxf(
        fmaxf(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))),
              fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7)))),
        fmaxf(fmaxf(fmaxf(fabsf(v8), fabsf(v9)), fmaxf(fabsf(v10), fabsf(v11))),
              fmaxf(fmaxf(fabsf(v12), fabsf(v13)), fmaxf(fabsf(v14), fabsf(v15)))));
    if (bmax_lo > 0.0f) {
        sf_lo = f32_to_ue4m3_fast(bmax_lo * inv_xs2_div6);
        if (sf_lo > 0u) {
            const float eff_sl = e4m3_to_f32(sf_lo) * x_scale2;
            const float inv_sl = fast_rcp_f32(eff_sl);
            ql.x = f32x8_to_e2m1x8(v0 * inv_sl, v1 * inv_sl, v2 * inv_sl, v3 * inv_sl,
                                   v4 * inv_sl, v5 * inv_sl, v6 * inv_sl, v7 * inv_sl);
            ql.y = f32x8_to_e2m1x8(v8 * inv_sl, v9 * inv_sl, v10 * inv_sl, v11 * inv_sl,
                                   v12 * inv_sl, v13 * inv_sl, v14 * inv_sl, v15 * inv_sl);
        }
    }
}

__device__ __forceinline__ void quant_block16_2term_bf16(
    const uint4& u0, const uint4& u1, float bmax_hi,
    float x_scale2, float inv_xs2_div6,
    uint2& qh, uint2& ql, uint8_t& sf_hi, uint8_t& sf_lo)
{
    quant_block16_2term_f32_regs(
        bf16x2_lo_f32(u0.x), bf16x2_hi_f32(u0.x), bf16x2_lo_f32(u0.y), bf16x2_hi_f32(u0.y),
        bf16x2_lo_f32(u0.z), bf16x2_hi_f32(u0.z), bf16x2_lo_f32(u0.w), bf16x2_hi_f32(u0.w),
        bf16x2_lo_f32(u1.x), bf16x2_hi_f32(u1.x), bf16x2_lo_f32(u1.y), bf16x2_hi_f32(u1.y),
        bf16x2_lo_f32(u1.z), bf16x2_hi_f32(u1.z), bf16x2_lo_f32(u1.w), bf16x2_hi_f32(u1.w),
        bmax_hi, x_scale2, inv_xs2_div6, qh, ql, sf_hi, sf_lo);
}

/* Quantize 16 FP32 values into 1-term NVFP4 (primary E2M1 + UE4M3 block-16 scale only). */
__device__ __forceinline__ void quant_block16_1term_f32_regs(
    float v0,  float v1,  float v2,  float v3,
    float v4,  float v5,  float v6,  float v7,
    float v8,  float v9,  float v10, float v11,
    float v12, float v13, float v14, float v15,
    float bmax_hi, float x_scale2, float inv_xs2_div6,
    uint2& qh, uint8_t& sf_hi)
{
    qh    = make_uint2(0u, 0u);
    sf_hi = 0u;
    if (!(bmax_hi > 0.0f)) return;

    sf_hi = f32_to_ue4m3_fast(bmax_hi * inv_xs2_div6);
    if (sf_hi == 0u) sf_hi = 1u;
    const float eff_s = e4m3_to_f32(sf_hi) * x_scale2;
    const float inv_s = fast_rcp_f32(eff_s);
    qh.x = f32x8_to_e2m1x8(v0 * inv_s, v1 * inv_s, v2 * inv_s, v3 * inv_s,
                           v4 * inv_s, v5 * inv_s, v6 * inv_s, v7 * inv_s);
    qh.y = f32x8_to_e2m1x8(v8 * inv_s, v9 * inv_s, v10 * inv_s, v11 * inv_s,
                           v12 * inv_s, v13 * inv_s, v14 * inv_s, v15 * inv_s);
}

__device__ __forceinline__ void quant_block16_1term_bf16(
    const uint4& u0, const uint4& u1, float bmax_hi,
    float x_scale2, float inv_xs2_div6,
    uint2& qh, uint8_t& sf_hi)
{
    quant_block16_1term_f32_regs(
        bf16x2_lo_f32(u0.x), bf16x2_hi_f32(u0.x), bf16x2_lo_f32(u0.y), bf16x2_hi_f32(u0.y),
        bf16x2_lo_f32(u0.z), bf16x2_hi_f32(u0.z), bf16x2_lo_f32(u0.w), bf16x2_hi_f32(u0.w),
        bf16x2_lo_f32(u1.x), bf16x2_hi_f32(u1.x), bf16x2_lo_f32(u1.y), bf16x2_hi_f32(u1.y),
        bf16x2_lo_f32(u1.z), bf16x2_hi_f32(u1.z), bf16x2_lo_f32(u1.w), bf16x2_hi_f32(u1.w),
        bmax_hi, x_scale2, inv_xs2_div6, qh, sf_hi);
}

/* Lazy CUDA Driver TMA encoder lookup with ZERO -lcuda link dependency. */
struct TmaRuntime {
    std::mutex                        mu;
    PFN_cuTensorMapEncodeTiled_v12000 pfn_encode = nullptr;
    bool                              probed     = false;

    static TmaRuntime& instance() {
        static TmaRuntime rt;
        return rt;
    }

    PFN_cuTensorMapEncodeTiled_v12000 get_encoder() {
        std::lock_guard<std::mutex> lk(mu);
        if (!probed) {
            probed = true;
            void* fn = nullptr;
            cudaDriverEntryPointQueryResult qres = cudaDriverEntryPointSymbolNotFound;
            if (cudaGetDriverEntryPointByVersion(
                    "cuTensorMapEncodeTiled", &fn, 12000u, cudaEnableDefault, &qres) == cudaSuccess &&
                qres == cudaDriverEntryPointSuccess && fn != nullptr) {
                pfn_encode = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(fn);
            }
        }
        return pfn_encode;
    }

    bool encode_2d_u8_64xB(
        CUtensorMap& tm, const void* ptr, uint32_t rows, uint32_t cols_bytes,
        uint32_t box_rows,
        CUtensorMapL2promotion l2_promo = CU_TENSOR_MAP_L2_PROMOTION_L2_128B)
    {
        auto fn = get_encoder();
        if (!fn || ptr == nullptr || rows == 0u || cols_bytes == 0u) return false;
        const cuuint64_t gdim[2] = {static_cast<cuuint64_t>(cols_bytes), static_cast<cuuint64_t>(rows)};
        const cuuint64_t gstr[1] = {static_cast<cuuint64_t>(cols_bytes)};
        const cuuint32_t bdim[2] = {64u, box_rows};
        const cuuint32_t estr[2] = {1u, 1u};
        return fn(&tm, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2u, const_cast<void*>(ptr),
                  gdim, gstr, bdim, estr,
                  CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B,
                  l2_promo, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
    }
};

/* Per-kernel thread-safe dynamic SMEM opt-in cache (unique per kernel via C++17 template<auto>). */
template <auto KernelFn>
inline bool ensure_kernel_smem(uint32_t smem_bytes) {
    static std::once_flag once;
    static bool ok = false;
    std::call_once(once, [&]() {
        ok = (cudaFuncSetAttribute(
                  KernelFn,
                  cudaFuncAttributeMaxDynamicSharedMemorySize,
                  static_cast<int>(smem_bytes)) == cudaSuccess);
    });
    return ok;
}

/* ============================================================================
 * 4. Quant-Once 2-Term Activation Quantizers (Dense & MoE / Scattered)
 * ============================================================================ */

/* Single-pass per-token dynamic x_scale2[tok] 2-term residual NVFP4 activation quantizer.
 * Writes row-major x_q_hi [M, K/2], x_q_lo [M, K/2], x_scale2 [M], and optional
 * transposed x_sf_2t_T [K/128, M] and/or row-major x_sf_2t_rm [M, K/128]. */
template <uint32_t NT>
__global__ void __launch_bounds__(NT) k_quant_bf16_to_nvfp4_2term(
    const __nv_bfloat16* __restrict__ X,
    uint8_t* __restrict__ X_q_hi,
    uint8_t* __restrict__ X_q_lo,
    uint4* __restrict__ X_sf_2t_T,
    uint4* __restrict__ X_sf_2t_rm,
    float* __restrict__ X_scale2,
    uint32_t M,
    uint32_t K,
    uint32_t pdl_flags = 0u)
{
    const uint32_t tok = blockIdx.x;
    if (tok >= M) {
        pdl_wait_flags(pdl_flags);
        pdl_signal_flags(pdl_flags);
        return;
    }
    const uint32_t tid     = threadIdx.x;
    const uint32_t n_blk16 = K >> 4;
    const uint32_t n_k128  = K >> 7;
    const uint64_t ef_pol  = l2_evict_first_policy();
    const bool     a32     = ((reinterpret_cast<uintptr_t>(X) & 31u) == 0u);

    static constexpr uint32_t NWARPS = NT >> 5;
    __shared__ float s_wmax[NWARPS];

    const __nv_bfloat16* x_row = X + static_cast<size_t>(tok) * K;
    if (n_blk16 <= NT) {
        const bool active = (tid < n_blk16);
        uint4 u0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 u1 = make_uint4(0u, 0u, 0u, 0u);
        float bmax_hi = 0.0f;
        if (active) {
            const uint4* src = reinterpret_cast<const uint4*>(x_row + static_cast<size_t>(tid) * 16u);
            if (a32) {
                ld_evict_first_256b_u8(src, ef_pol, u0, u1);
            } else {
                u0 = ld_evict_first_u4(src, ef_pol);
                u1 = ld_evict_first_u4(src + 1, ef_pol);
            }
            const uint32_t m0 = bf16x2_max(bf16x2_absmax(u0.x, u0.y), bf16x2_absmax(u0.z, u0.w));
            const uint32_t m1 = bf16x2_max(bf16x2_absmax(u1.x, u1.y), bf16x2_absmax(u1.z, u1.w));
            const uint32_t mm = bf16x2_max(m0, m1);
            bmax_hi = fmaxf(bf16x2_lo_f32(mm), bf16x2_hi_f32(mm));
        }

        const float wmax = warp_max(bmax_hi);
        if ((tid & 31u) == 0u) s_wmax[tid >> 5] = wmax;
        __syncthreads();
        float tok_amax = 0.0f;
        #pragma unroll
        for (uint32_t w = 0u; w < NWARPS; ++w) tok_amax = fmaxf(tok_amax, s_wmax[w]);

        const float x_scale2     = (tok_amax > 0.0f) ? (tok_amax * (1.0f / (448.0f * 6.0f))) : 1.0f;
        const float inv_xs2_div6 = (tok_amax > 0.0f) ? (448.0f * fast_rcp_f32(tok_amax)) : 0.0f;
        if (tid == 0u) X_scale2[tok] = x_scale2;

        uint8_t sf_hi = 0u, sf_lo = 0u;
        if (active) {
            uint2 qh, ql;
            quant_block16_2term_bf16(u0, u1, bmax_hi, x_scale2, inv_xs2_div6, qh, ql, sf_hi, sf_lo);
            const size_t q_off = static_cast<size_t>(tok) * (K >> 1) + static_cast<size_t>(tid) * 8u;
            *reinterpret_cast<uint2*>(X_q_hi + q_off) = qh;
            *reinterpret_cast<uint2*>(X_q_lo + q_off) = ql;
        }

        const uint32_t hi_u = static_cast<uint32_t>(sf_hi);
        const uint32_t h01  = hi_u | (__shfl_xor_sync(0xffffffffu, hi_u, 1) << 8);
        const uint32_t h03  = h01  | (__shfl_xor_sync(0xffffffffu, h01,  2) << 16);
        const uint32_t h47  = __shfl_xor_sync(0xffffffffu, h03, 4);
        const uint32_t lo_u = static_cast<uint32_t>(sf_lo);
        const uint32_t l01  = lo_u | (__shfl_xor_sync(0xffffffffu, lo_u, 1) << 8);
        const uint32_t l03  = l01  | (__shfl_xor_sync(0xffffffffu, l01,  2) << 16);
        const uint32_t l47  = __shfl_xor_sync(0xffffffffu, l03, 4);
        if (active && (tid & 7u) == 0u) {
            const uint32_t k128 = tid >> 3;
            const uint4 sf4 = make_uint4(h03, h47, l03, l47);
            if (X_sf_2t_T  != nullptr) X_sf_2t_T[static_cast<size_t>(k128) * M + tok] = sf4;
            if (X_sf_2t_rm != nullptr) X_sf_2t_rm[static_cast<size_t>(tok) * n_k128 + k128] = sf4;
        }
    } else {
        float tmax = 0.0f;
        for (uint32_t b = tid; b < n_blk16; b += NT) {
            const uint4* src = reinterpret_cast<const uint4*>(x_row + static_cast<size_t>(b) * 16u);
            const uint4 u0 = src[0];
            const uint4 u1 = src[1];
            const uint32_t m0 = bf16x2_max(bf16x2_absmax(u0.x, u0.y), bf16x2_absmax(u0.z, u0.w));
            const uint32_t m1 = bf16x2_max(bf16x2_absmax(u1.x, u1.y), bf16x2_absmax(u1.z, u1.w));
            const uint32_t mm = bf16x2_max(m0, m1);
            tmax = fmaxf(tmax, fmaxf(bf16x2_lo_f32(mm), bf16x2_hi_f32(mm)));
        }
        const float wmax = warp_max(tmax);
        if ((tid & 31u) == 0u) s_wmax[tid >> 5] = wmax;
        __syncthreads();
        float tok_amax = 0.0f;
        #pragma unroll
        for (uint32_t w = 0u; w < NWARPS; ++w) tok_amax = fmaxf(tok_amax, s_wmax[w]);

        const float x_scale2     = (tok_amax > 0.0f) ? (tok_amax * (1.0f / (448.0f * 6.0f))) : 1.0f;
        const float inv_xs2_div6 = (tok_amax > 0.0f) ? (448.0f * fast_rcp_f32(tok_amax)) : 0.0f;
        if (tid == 0u) X_scale2[tok] = x_scale2;

        const uint32_t n_blk16_aligned = (n_blk16 + NT - 1u) & ~(NT - 1u);
        for (uint32_t b = tid; b < n_blk16_aligned; b += NT) {
            const bool active = (b < n_blk16);
            uint8_t sf_hi = 0u, sf_lo = 0u;
            if (active) {
                const uint4* src = reinterpret_cast<const uint4*>(x_row + static_cast<size_t>(b) * 16u);
                const uint4 u0 = src[0];
                const uint4 u1 = src[1];
                const uint32_t m0 = bf16x2_max(bf16x2_absmax(u0.x, u0.y), bf16x2_absmax(u0.z, u0.w));
                const uint32_t m1 = bf16x2_max(bf16x2_absmax(u1.x, u1.y), bf16x2_absmax(u1.z, u1.w));
                const uint32_t mm = bf16x2_max(m0, m1);
                const float bmax_hi = fmaxf(bf16x2_lo_f32(mm), bf16x2_hi_f32(mm));
                uint2 qh, ql;
                quant_block16_2term_bf16(u0, u1, bmax_hi, x_scale2, inv_xs2_div6, qh, ql, sf_hi, sf_lo);
                const size_t q_off = static_cast<size_t>(tok) * (K >> 1) + static_cast<size_t>(b) * 8u;
                *reinterpret_cast<uint2*>(X_q_hi + q_off) = qh;
                *reinterpret_cast<uint2*>(X_q_lo + q_off) = ql;
            }
            const uint32_t hi_u = static_cast<uint32_t>(sf_hi);
            const uint32_t h01  = hi_u | (__shfl_xor_sync(0xffffffffu, hi_u, 1) << 8);
            const uint32_t h03  = h01  | (__shfl_xor_sync(0xffffffffu, h01,  2) << 16);
            const uint32_t h47  = __shfl_xor_sync(0xffffffffu, h03, 4);
            const uint32_t lo_u = static_cast<uint32_t>(sf_lo);
            const uint32_t l01  = lo_u | (__shfl_xor_sync(0xffffffffu, lo_u, 1) << 8);
            const uint32_t l03  = l01  | (__shfl_xor_sync(0xffffffffu, l01,  2) << 16);
            const uint32_t l47  = __shfl_xor_sync(0xffffffffu, l03, 4);
            if (active && (tid & 7u) == 0u) {
                const uint32_t k128 = b >> 3;
                const uint4 sf4 = make_uint4(h03, h47, l03, l47);
                if (X_sf_2t_T  != nullptr) X_sf_2t_T[static_cast<size_t>(k128) * M + tok] = sf4;
                if (X_sf_2t_rm != nullptr) X_sf_2t_rm[static_cast<size_t>(tok) * n_k128 + k128] = sf4;
            }
        }
    }
    __syncthreads();
    pdl_wait_flags(pdl_flags);
    pdl_signal_flags(pdl_flags);
}

/* Single-pass per-token dynamic x_scale2[tok] 1-term NVFP4 activation quantizer.
 * Writes row-major x_q_hi [M, K/2], x_scale2 [M], and optional transposed x_sf_1t_T [K/128, M] (uint2)
 * and/or row-major x_sf_1t_rm [M, K/128] (uint2). Zero residual dequant/requant -> ~2x faster! */
template <uint32_t NT>
__global__ void __launch_bounds__(NT) k_quant_bf16_to_nvfp4_1term(
    const __nv_bfloat16* __restrict__ X,
    uint8_t* __restrict__ X_q_hi,
    uint2* __restrict__ X_sf_1t_T,
    uint2* __restrict__ X_sf_1t_rm,
    float* __restrict__ X_scale2,
    uint32_t M,
    uint32_t K,
    uint32_t pdl_flags = 0u)
{
    const uint32_t tok = blockIdx.x;
    if (tok >= M) {
        pdl_wait_flags(pdl_flags);
        pdl_signal_flags(pdl_flags);
        return;
    }
    const uint32_t tid     = threadIdx.x;
    const uint32_t n_blk16 = K >> 4;
    const uint32_t n_k128  = K >> 7;
    const uint64_t ef_pol  = l2_evict_first_policy();
    const bool     a32     = ((reinterpret_cast<uintptr_t>(X) & 31u) == 0u);

    static constexpr uint32_t NWARPS = NT >> 5;
    __shared__ float s_wmax[NWARPS];

    const __nv_bfloat16* x_row = X + static_cast<size_t>(tok) * K;
    if (n_blk16 <= NT) {
        const bool active = (tid < n_blk16);
        uint4 u0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 u1 = make_uint4(0u, 0u, 0u, 0u);
        float bmax_hi = 0.0f;
        if (active) {
            const uint4* src = reinterpret_cast<const uint4*>(x_row + static_cast<size_t>(tid) * 16u);
            if (a32) {
                ld_evict_first_256b_u8(src, ef_pol, u0, u1);
            } else {
                u0 = ld_evict_first_u4(src, ef_pol);
                u1 = ld_evict_first_u4(src + 1, ef_pol);
            }
            const uint32_t m0 = bf16x2_max(bf16x2_absmax(u0.x, u0.y), bf16x2_absmax(u0.z, u0.w));
            const uint32_t m1 = bf16x2_max(bf16x2_absmax(u1.x, u1.y), bf16x2_absmax(u1.z, u1.w));
            const uint32_t mm = bf16x2_max(m0, m1);
            bmax_hi = fmaxf(bf16x2_lo_f32(mm), bf16x2_hi_f32(mm));
        }

        const float wmax = warp_max(bmax_hi);
        if ((tid & 31u) == 0u) s_wmax[tid >> 5] = wmax;
        __syncthreads();
        float tok_amax = 0.0f;
        #pragma unroll
        for (uint32_t w = 0u; w < NWARPS; ++w) tok_amax = fmaxf(tok_amax, s_wmax[w]);

        const float x_scale2     = (tok_amax > 0.0f) ? (tok_amax * (1.0f / (448.0f * 6.0f))) : 1.0f;
        const float inv_xs2_div6 = (tok_amax > 0.0f) ? (448.0f * fast_rcp_f32(tok_amax)) : 0.0f;
        if (tid == 0u) X_scale2[tok] = x_scale2;

        uint8_t sf_hi = 0u;
        if (active) {
            uint2 qh;
            quant_block16_1term_bf16(u0, u1, bmax_hi, x_scale2, inv_xs2_div6, qh, sf_hi);
            const size_t q_off = static_cast<size_t>(tok) * (K >> 1) + static_cast<size_t>(tid) * 8u;
            *reinterpret_cast<uint2*>(X_q_hi + q_off) = qh;
        }

        const uint32_t hi_u = static_cast<uint32_t>(sf_hi);
        const uint32_t h01  = hi_u | (__shfl_xor_sync(0xffffffffu, hi_u, 1) << 8);
        const uint32_t h03  = h01  | (__shfl_xor_sync(0xffffffffu, h01,  2) << 16);
        const uint32_t h47  = __shfl_xor_sync(0xffffffffu, h03, 4);
        if (active && (tid & 7u) == 0u) {
            const uint32_t k128 = tid >> 3;
            const uint2 sf2 = make_uint2(h03, h47);
            if (X_sf_1t_T  != nullptr) X_sf_1t_T[static_cast<size_t>(k128) * M + tok] = sf2;
            if (X_sf_1t_rm != nullptr) X_sf_1t_rm[static_cast<size_t>(tok) * n_k128 + k128] = sf2;
        }
    } else {
        float tmax = 0.0f;
        for (uint32_t b = tid; b < n_blk16; b += NT) {
            const uint4* src = reinterpret_cast<const uint4*>(x_row + static_cast<size_t>(b) * 16u);
            const uint4 u0 = src[0];
            const uint4 u1 = src[1];
            const uint32_t m0 = bf16x2_max(bf16x2_absmax(u0.x, u0.y), bf16x2_absmax(u0.z, u0.w));
            const uint32_t m1 = bf16x2_max(bf16x2_absmax(u1.x, u1.y), bf16x2_absmax(u1.z, u1.w));
            const uint32_t mm = bf16x2_max(m0, m1);
            tmax = fmaxf(tmax, fmaxf(bf16x2_lo_f32(mm), bf16x2_hi_f32(mm)));
        }
        const float wmax = warp_max(tmax);
        if ((tid & 31u) == 0u) s_wmax[tid >> 5] = wmax;
        __syncthreads();
        float tok_amax = 0.0f;
        #pragma unroll
        for (uint32_t w = 0u; w < NWARPS; ++w) tok_amax = fmaxf(tok_amax, s_wmax[w]);

        const float x_scale2     = (tok_amax > 0.0f) ? (tok_amax * (1.0f / (448.0f * 6.0f))) : 1.0f;
        const float inv_xs2_div6 = (tok_amax > 0.0f) ? (448.0f * fast_rcp_f32(tok_amax)) : 0.0f;
        if (tid == 0u) X_scale2[tok] = x_scale2;

        const uint32_t n_blk16_aligned = (n_blk16 + NT - 1u) & ~(NT - 1u);
        for (uint32_t b = tid; b < n_blk16_aligned; b += NT) {
            const bool active = (b < n_blk16);
            uint8_t sf_hi = 0u;
            if (active) {
                const uint4* src = reinterpret_cast<const uint4*>(x_row + static_cast<size_t>(b) * 16u);
                const uint4 u0 = src[0];
                const uint4 u1 = src[1];
                const uint32_t m0 = bf16x2_max(bf16x2_absmax(u0.x, u0.y), bf16x2_absmax(u0.z, u0.w));
                const uint32_t m1 = bf16x2_max(bf16x2_absmax(u1.x, u1.y), bf16x2_absmax(u1.z, u1.w));
                const uint32_t mm = bf16x2_max(m0, m1);
                const float bmax_hi = fmaxf(bf16x2_lo_f32(mm), bf16x2_hi_f32(mm));
                uint2 qh;
                quant_block16_1term_bf16(u0, u1, bmax_hi, x_scale2, inv_xs2_div6, qh, sf_hi);
                const size_t q_off = static_cast<size_t>(tok) * (K >> 1) + static_cast<size_t>(b) * 8u;
                *reinterpret_cast<uint2*>(X_q_hi + q_off) = qh;
            }
            const uint32_t hi_u = static_cast<uint32_t>(sf_hi);
            const uint32_t h01  = hi_u | (__shfl_xor_sync(0xffffffffu, hi_u, 1) << 8);
            const uint32_t h03  = h01  | (__shfl_xor_sync(0xffffffffu, h01,  2) << 16);
            const uint32_t h47  = __shfl_xor_sync(0xffffffffu, h03, 4);
            if (active && (tid & 7u) == 0u) {
                const uint32_t k128 = b >> 3;
                const uint2 sf2 = make_uint2(h03, h47);
                if (X_sf_1t_T  != nullptr) X_sf_1t_T[static_cast<size_t>(k128) * M + tok] = sf2;
                if (X_sf_1t_rm != nullptr) X_sf_1t_rm[static_cast<size_t>(tok) * n_k128 + k128] = sf2;
            }
        }
    }
    __syncthreads();
    pdl_wait_flags(pdl_flags);
    pdl_signal_flags(pdl_flags);
}

/* Fused BF16 [M, K] -> scattered 2-term NVFP4 [P, K] using d_sorted_tok[P] (for TMA-direct MoE consumers). */
template <uint32_t NT>
__global__ void __launch_bounds__(NT) k_quant_and_scatter_moe_tokens_2term(
    const __nv_bfloat16* __restrict__ X,
    const int32_t* __restrict__ d_sorted_tok,
    uint8_t* __restrict__ dst_q_hi,
    uint8_t* __restrict__ dst_q_lo,
    uint4* __restrict__ dst_sf_2t_rm,
    float* __restrict__ dst_scale2,
    uint32_t P,
    uint32_t K,
    uint32_t pdl_flags = 0u)
{
    pdl_wait_flags(pdl_flags);
    const uint32_t slot = blockIdx.x;
    if (slot >= P) {
        pdl_signal_flags(pdl_flags);
        return;
    }
    const uint32_t tid     = threadIdx.x;
    const uint32_t n_blk16 = K >> 4;
    const uint32_t n_k128  = K >> 7;
    const uint32_t src_tok = static_cast<uint32_t>(pdl_ld_u32(reinterpret_cast<const uint32_t*>(&d_sorted_tok[slot])));
    const __nv_bfloat16* x_row = X + static_cast<size_t>(src_tok) * K;

    static constexpr uint32_t NWARPS = NT >> 5;
    __shared__ float s_wmax[NWARPS];

    if (n_blk16 <= NT) {
        const bool active = (tid < n_blk16);
        uint4 u0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 u1 = make_uint4(0u, 0u, 0u, 0u);
        float bmax_hi = 0.0f;
        if (active) {
            const uint4* src = reinterpret_cast<const uint4*>(x_row + static_cast<size_t>(tid) * 16u);
            u0 = src[0];
            u1 = src[1];
            const uint32_t m0 = bf16x2_max(bf16x2_absmax(u0.x, u0.y), bf16x2_absmax(u0.z, u0.w));
            const uint32_t m1 = bf16x2_max(bf16x2_absmax(u1.x, u1.y), bf16x2_absmax(u1.z, u1.w));
            const uint32_t mm = bf16x2_max(m0, m1);
            bmax_hi = fmaxf(bf16x2_lo_f32(mm), bf16x2_hi_f32(mm));
        }
        const float wmax = warp_max(bmax_hi);
        if ((tid & 31u) == 0u) s_wmax[tid >> 5] = wmax;
        __syncthreads();
        float tok_amax = 0.0f;
        #pragma unroll
        for (uint32_t w = 0u; w < NWARPS; ++w) tok_amax = fmaxf(tok_amax, s_wmax[w]);

        const float x_scale2     = (tok_amax > 0.0f) ? (tok_amax * (1.0f / (448.0f * 6.0f))) : 1.0f;
        const float inv_xs2_div6 = (tok_amax > 0.0f) ? (448.0f * fast_rcp_f32(tok_amax)) : 0.0f;
        if (tid == 0u) dst_scale2[slot] = x_scale2;

        uint8_t sf_hi = 0u, sf_lo = 0u;
        if (active) {
            uint2 qh, ql;
            quant_block16_2term_bf16(u0, u1, bmax_hi, x_scale2, inv_xs2_div6, qh, ql, sf_hi, sf_lo);
            const size_t q_off = static_cast<size_t>(slot) * (K >> 1) + static_cast<size_t>(tid) * 8u;
            *reinterpret_cast<uint2*>(dst_q_hi + q_off) = qh;
            *reinterpret_cast<uint2*>(dst_q_lo + q_off) = ql;
        }
        const uint32_t hi_u = static_cast<uint32_t>(sf_hi);
        const uint32_t h01  = hi_u | (__shfl_xor_sync(0xffffffffu, hi_u, 1) << 8);
        const uint32_t h03  = h01  | (__shfl_xor_sync(0xffffffffu, h01,  2) << 16);
        const uint32_t h47  = __shfl_xor_sync(0xffffffffu, h03, 4);
        const uint32_t lo_u = static_cast<uint32_t>(sf_lo);
        const uint32_t l01  = lo_u | (__shfl_xor_sync(0xffffffffu, lo_u, 1) << 8);
        const uint32_t l03  = l01  | (__shfl_xor_sync(0xffffffffu, l01,  2) << 16);
        const uint32_t l47  = __shfl_xor_sync(0xffffffffu, l03, 4);
        if (active && (tid & 7u) == 0u) {
            dst_sf_2t_rm[static_cast<size_t>(slot) * n_k128 + (tid >> 3)] = make_uint4(h03, h47, l03, l47);
        }
    } else {
        float tmax = 0.0f;
        for (uint32_t b = tid; b < n_blk16; b += NT) {
            const uint4* src = reinterpret_cast<const uint4*>(x_row + static_cast<size_t>(b) * 16u);
            const uint4 u0 = src[0], u1 = src[1];
            const uint32_t m0 = bf16x2_max(bf16x2_absmax(u0.x, u0.y), bf16x2_absmax(u0.z, u0.w));
            const uint32_t m1 = bf16x2_max(bf16x2_absmax(u1.x, u1.y), bf16x2_absmax(u1.z, u1.w));
            const uint32_t mm = bf16x2_max(m0, m1);
            tmax = fmaxf(tmax, fmaxf(bf16x2_lo_f32(mm), bf16x2_hi_f32(mm)));
        }
        const float wmax = warp_max(tmax);
        if ((tid & 31u) == 0u) s_wmax[tid >> 5] = wmax;
        __syncthreads();
        float tok_amax = 0.0f;
        #pragma unroll
        for (uint32_t w = 0u; w < NWARPS; ++w) tok_amax = fmaxf(tok_amax, s_wmax[w]);

        const float x_scale2     = (tok_amax > 0.0f) ? (tok_amax * (1.0f / (448.0f * 6.0f))) : 1.0f;
        const float inv_xs2_div6 = (tok_amax > 0.0f) ? (448.0f * fast_rcp_f32(tok_amax)) : 0.0f;
        if (tid == 0u) dst_scale2[slot] = x_scale2;

        const uint32_t n_blk16_aligned = (n_blk16 + NT - 1u) & ~(NT - 1u);
        for (uint32_t b = tid; b < n_blk16_aligned; b += NT) {
            const bool active = (b < n_blk16);
            uint8_t sf_hi = 0u, sf_lo = 0u;
            if (active) {
                const uint4* src = reinterpret_cast<const uint4*>(x_row + static_cast<size_t>(b) * 16u);
                const uint4 u0 = src[0], u1 = src[1];
                const uint32_t m0 = bf16x2_max(bf16x2_absmax(u0.x, u0.y), bf16x2_absmax(u0.z, u0.w));
                const uint32_t m1 = bf16x2_max(bf16x2_absmax(u1.x, u1.y), bf16x2_absmax(u1.z, u1.w));
                const uint32_t mm = bf16x2_max(m0, m1);
                const float bmax_hi = fmaxf(bf16x2_lo_f32(mm), bf16x2_hi_f32(mm));
                uint2 qh, ql;
                quant_block16_2term_bf16(u0, u1, bmax_hi, x_scale2, inv_xs2_div6, qh, ql, sf_hi, sf_lo);
                const size_t q_off = static_cast<size_t>(slot) * (K >> 1) + static_cast<size_t>(b) * 8u;
                *reinterpret_cast<uint2*>(dst_q_hi + q_off) = qh;
                *reinterpret_cast<uint2*>(dst_q_lo + q_off) = ql;
            }
            const uint32_t hi_u = static_cast<uint32_t>(sf_hi);
            const uint32_t h01  = hi_u | (__shfl_xor_sync(0xffffffffu, hi_u, 1) << 8);
            const uint32_t h03  = h01  | (__shfl_xor_sync(0xffffffffu, h01,  2) << 16);
            const uint32_t h47  = __shfl_xor_sync(0xffffffffu, h03, 4);
            const uint32_t lo_u = static_cast<uint32_t>(sf_lo);
            const uint32_t l01  = lo_u | (__shfl_xor_sync(0xffffffffu, lo_u, 1) << 8);
            const uint32_t l03  = l01  | (__shfl_xor_sync(0xffffffffu, l01,  2) << 16);
            const uint32_t l47  = __shfl_xor_sync(0xffffffffu, l03, 4);
            if (active && (tid & 7u) == 0u) {
                dst_sf_2t_rm[static_cast<size_t>(slot) * n_k128 + (b >> 3)] = make_uint4(h03, h47, l03, l47);
            }
        }
    }
    __syncthreads();
    pdl_signal_flags(pdl_flags);
}

/* Quant-once MoE activation quantizer with FUSED acc_scratch zeroing (zero cudaMemsetAsync!).
 * - ONE_TERM == false: writes interleaved 128B k128-line x_q_2t [M, H] (64B q_hi + 64B q_lo),
 *   row-major x_sf_2t [M, H/128] uint4, and x_scale2 [M].
 * - ONE_TERM == true: writes contiguous 64B k128-line x_q_hi [M, H/2],
 *   row-major x_sf_1t [M, H/128] uint2 (stored in X_sf_2t), and x_scale2 [M]. */
template <uint32_t NT, bool ONE_TERM = false>
__global__ void __launch_bounds__(NT) k_quant_x_moe_nvfp4_2term_zero_acc(
    const __nv_bfloat16* __restrict__ X,
    uint8_t* __restrict__ X_q_2t,
    uint4* __restrict__ X_sf_2t,
    float* __restrict__ X_scale2,
    float* __restrict__ acc_zero,
    uint32_t M,
    uint32_t H,
    uint32_t pdl_flags = 0u)
{
    const uint32_t tok = blockIdx.x;
    if (tok >= M) {
        pdl_wait_flags(pdl_flags);
        pdl_signal_flags(pdl_flags);
        return;
    }
    const uint32_t tid     = threadIdx.x;
    const uint32_t n_blk16 = H >> 4;
    const uint32_t n_k128  = H >> 7;
    const uint64_t ef_pol  = l2_evict_first_policy();
    const bool     a32     = ((reinterpret_cast<uintptr_t>(X) & 31u) == 0u);

    static constexpr uint32_t NWARPS = NT >> 5;
    __shared__ float s_wmax[NWARPS];

    const __nv_bfloat16* x_row = X + static_cast<size_t>(tok) * H;
    if (n_blk16 <= NT) {
        const bool active = (tid < n_blk16);
        uint4 u0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 u1 = make_uint4(0u, 0u, 0u, 0u);
        float bmax_hi = 0.0f;
        if (active) {
            const uint4* src = reinterpret_cast<const uint4*>(x_row + static_cast<size_t>(tid) * 16u);
            if (a32) {
                ld_evict_first_256b_u8(src, ef_pol, u0, u1);
            } else {
                u0 = ld_evict_first_u4(src, ef_pol);
                u1 = ld_evict_first_u4(src + 1, ef_pol);
            }
            const uint32_t m0 = bf16x2_max(bf16x2_absmax(u0.x, u0.y), bf16x2_absmax(u0.z, u0.w));
            const uint32_t m1 = bf16x2_max(bf16x2_absmax(u1.x, u1.y), bf16x2_absmax(u1.z, u1.w));
            const uint32_t mm = bf16x2_max(m0, m1);
            bmax_hi = fmaxf(bf16x2_lo_f32(mm), bf16x2_hi_f32(mm));
        }
        const float wmax = warp_max(bmax_hi);
        if ((tid & 31u) == 0u) s_wmax[tid >> 5] = wmax;
        __syncthreads();
        float tok_amax = 0.0f;
        #pragma unroll
        for (uint32_t w = 0u; w < NWARPS; ++w) tok_amax = fmaxf(tok_amax, s_wmax[w]);

        const float x_scale2     = (tok_amax > 0.0f) ? (tok_amax * (1.0f / (448.0f * 6.0f))) : 1.0f;
        const float inv_xs2_div6 = (tok_amax > 0.0f) ? (448.0f * fast_rcp_f32(tok_amax)) : 0.0f;
        if (tid == 0u) X_scale2[tok] = x_scale2;

        uint8_t sf_hi = 0u, sf_lo = 0u;
        if (active) {
            const uint32_t k128 = tid >> 3;
            const uint32_t sub8 = tid & 7u;
            if constexpr (ONE_TERM) {
                uint2 qh;
                quant_block16_1term_bf16(u0, u1, bmax_hi, x_scale2, inv_xs2_div6, qh, sf_hi);
                const size_t base = static_cast<size_t>(tok) * (H >> 1) + static_cast<size_t>(k128) * 64u;
                *reinterpret_cast<uint2*>(X_q_2t + base + static_cast<size_t>(sub8) * 8u) = qh;
            } else {
                uint2 qh, ql;
                quant_block16_2term_bf16(u0, u1, bmax_hi, x_scale2, inv_xs2_div6, qh, ql, sf_hi, sf_lo);
                const size_t base = static_cast<size_t>(tok) * H + static_cast<size_t>(k128) * 128u;
                *reinterpret_cast<uint2*>(X_q_2t + base + static_cast<size_t>(sub8) * 8u)       = qh;
                *reinterpret_cast<uint2*>(X_q_2t + base + 64u + static_cast<size_t>(sub8) * 8u) = ql;
            }
            if (acc_zero != nullptr) {
                uint4* z = reinterpret_cast<uint4*>(acc_zero + static_cast<size_t>(tok) * H + static_cast<size_t>(tid) * 16u);
                if ((reinterpret_cast<uintptr_t>(z) & 31u) == 0u) {
                    st_cs_zero_256b(z + 0);
                    st_cs_zero_256b(z + 2);
                } else {
                    const uint4 zv = make_uint4(0u, 0u, 0u, 0u);
                    st_cs_u4(z + 0, zv);
                    st_cs_u4(z + 1, zv);
                    st_cs_u4(z + 2, zv);
                    st_cs_u4(z + 3, zv);
                }
            }
        }
        const uint32_t hi_u = static_cast<uint32_t>(sf_hi);
        const uint32_t h01  = hi_u | (__shfl_xor_sync(0xffffffffu, hi_u, 1) << 8);
        const uint32_t h03  = h01  | (__shfl_xor_sync(0xffffffffu, h01,  2) << 16);
        const uint32_t h47  = __shfl_xor_sync(0xffffffffu, h03, 4);
        if constexpr (ONE_TERM) {
            if (active && (tid & 7u) == 0u) {
                reinterpret_cast<uint2*>(X_sf_2t)[static_cast<size_t>(tok) * n_k128 + (tid >> 3)] = make_uint2(h03, h47);
            }
        } else {
            const uint32_t lo_u = static_cast<uint32_t>(sf_lo);
            const uint32_t l01  = lo_u | (__shfl_xor_sync(0xffffffffu, lo_u, 1) << 8);
            const uint32_t l03  = l01  | (__shfl_xor_sync(0xffffffffu, l01,  2) << 16);
            const uint32_t l47  = __shfl_xor_sync(0xffffffffu, l03, 4);
            if (active && (tid & 7u) == 0u) {
                X_sf_2t[static_cast<size_t>(tok) * n_k128 + (tid >> 3)] = make_uint4(h03, h47, l03, l47);
            }
        }
    } else {
        float tmax = 0.0f;
        for (uint32_t b = tid; b < n_blk16; b += NT) {
            const uint4* src = reinterpret_cast<const uint4*>(x_row + static_cast<size_t>(b) * 16u);
            const uint4 u0 = src[0], u1 = src[1];
            const uint32_t m0 = bf16x2_max(bf16x2_absmax(u0.x, u0.y), bf16x2_absmax(u0.z, u0.w));
            const uint32_t m1 = bf16x2_max(bf16x2_absmax(u1.x, u1.y), bf16x2_absmax(u1.z, u1.w));
            const uint32_t mm = bf16x2_max(m0, m1);
            tmax = fmaxf(tmax, fmaxf(bf16x2_lo_f32(mm), bf16x2_hi_f32(mm)));
        }
        const float wmax = warp_max(tmax);
        if ((tid & 31u) == 0u) s_wmax[tid >> 5] = wmax;
        __syncthreads();
        float tok_amax = 0.0f;
        #pragma unroll
        for (uint32_t w = 0u; w < NWARPS; ++w) tok_amax = fmaxf(tok_amax, s_wmax[w]);

        const float x_scale2     = (tok_amax > 0.0f) ? (tok_amax * (1.0f / (448.0f * 6.0f))) : 1.0f;
        const float inv_xs2_div6 = (tok_amax > 0.0f) ? (448.0f * fast_rcp_f32(tok_amax)) : 0.0f;
        if (tid == 0u) X_scale2[tok] = x_scale2;

        const uint32_t n_blk16_aligned = (n_blk16 + NT - 1u) & ~(NT - 1u);
        for (uint32_t b = tid; b < n_blk16_aligned; b += NT) {
            const bool active = (b < n_blk16);
            uint8_t sf_hi = 0u, sf_lo = 0u;
            if (active) {
                const uint4* src = reinterpret_cast<const uint4*>(x_row + static_cast<size_t>(b) * 16u);
                const uint4 u0 = src[0], u1 = src[1];
                const uint32_t m0 = bf16x2_max(bf16x2_absmax(u0.x, u0.y), bf16x2_absmax(u0.z, u0.w));
                const uint32_t m1 = bf16x2_max(bf16x2_absmax(u1.x, u1.y), bf16x2_absmax(u1.z, u1.w));
                const uint32_t mm = bf16x2_max(m0, m1);
                const float bmax_hi = fmaxf(bf16x2_lo_f32(mm), bf16x2_hi_f32(mm));
                const uint32_t k128 = b >> 3;
                const uint32_t sub8 = b & 7u;
                if constexpr (ONE_TERM) {
                    uint2 qh;
                    quant_block16_1term_bf16(u0, u1, bmax_hi, x_scale2, inv_xs2_div6, qh, sf_hi);
                    const size_t base = static_cast<size_t>(tok) * (H >> 1) + static_cast<size_t>(k128) * 64u;
                    *reinterpret_cast<uint2*>(X_q_2t + base + static_cast<size_t>(sub8) * 8u) = qh;
                } else {
                    uint2 qh, ql;
                    quant_block16_2term_bf16(u0, u1, bmax_hi, x_scale2, inv_xs2_div6, qh, ql, sf_hi, sf_lo);
                    const size_t base = static_cast<size_t>(tok) * H + static_cast<size_t>(k128) * 128u;
                    *reinterpret_cast<uint2*>(X_q_2t + base + static_cast<size_t>(sub8) * 8u)       = qh;
                    *reinterpret_cast<uint2*>(X_q_2t + base + 64u + static_cast<size_t>(sub8) * 8u) = ql;
                }
                if (acc_zero != nullptr) {
                    uint4* z = reinterpret_cast<uint4*>(acc_zero + static_cast<size_t>(tok) * H + static_cast<size_t>(b) * 16u);
                    const uint4 zv = make_uint4(0u, 0u, 0u, 0u);
                    st_cs_u4(z + 0, zv);
                    st_cs_u4(z + 1, zv);
                    st_cs_u4(z + 2, zv);
                    st_cs_u4(z + 3, zv);
                }
            }
            const uint32_t hi_u = static_cast<uint32_t>(sf_hi);
            const uint32_t h01  = hi_u | (__shfl_xor_sync(0xffffffffu, hi_u, 1) << 8);
            const uint32_t h03  = h01  | (__shfl_xor_sync(0xffffffffu, h01,  2) << 16);
            const uint32_t h47  = __shfl_xor_sync(0xffffffffu, h03, 4);
            if constexpr (ONE_TERM) {
                if (active && (tid & 7u) == 0u) {
                    reinterpret_cast<uint2*>(X_sf_2t)[static_cast<size_t>(tok) * n_k128 + (b >> 3)] = make_uint2(h03, h47);
                }
            } else {
                const uint32_t lo_u = static_cast<uint32_t>(sf_lo);
                const uint32_t l01  = lo_u | (__shfl_xor_sync(0xffffffffu, lo_u, 1) << 8);
                const uint32_t l03  = l01  | (__shfl_xor_sync(0xffffffffu, l01,  2) << 16);
                const uint32_t l47  = __shfl_xor_sync(0xffffffffu, l03, 4);
                if (active && (tid & 7u) == 0u) {
                    X_sf_2t[static_cast<size_t>(tok) * n_k128 + (b >> 3)] = make_uint4(h03, h47, l03, l47);
                }
            }
        }
    }
    __syncthreads();
    pdl_wait_flags(pdl_flags);
    pdl_signal_flags(pdl_flags);
}

/* ============================================================================
 * 5. Coalesced Weight-Scale Transpose (LinearRowMajor & Swizzled128x4)
 * ============================================================================ */

template <WeightScaleLayout Layout>
__global__ void __launch_bounds__(256) k_transpose_nvfp4_wsf(
    const uint8_t* __restrict__ W_sf,
    uint2* __restrict__ W_sf_T,
    uint32_t N,
    uint32_t K,
    uint32_t pdl_flags = 0u,
    uint32_t* __restrict__ d_bn_done = nullptr,
    uint32_t n_bm_tiles = 0u)
{
    const uint32_t n_k128 = K >> 7;
    const uint64_t J      = static_cast<uint64_t>(K >> 4);
    const uint32_t k0     = blockIdx.x * 32u;
    const uint32_t n0     = blockIdx.y * 32u;
    const uint32_t tid    = threadIdx.x;
    if (d_bn_done != nullptr && blockIdx.x == 0u && blockIdx.y == 0u) {
        for (uint32_t i = tid; i < n_bm_tiles; i += 256u) d_bn_done[i] = 0u;
    }
    pdl_signal_flags(pdl_flags);
    const bool aligned = ((reinterpret_cast<uintptr_t>(W_sf) & 7u) == 0u);

    __shared__ uint2 tile[32][33];
    const uint2* src_u2 = reinterpret_cast<const uint2*>(W_sf);
    #pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        const uint32_t idx = tid + i * 256u;
        const uint32_t r   = idx >> 5;
        const uint32_t c   = idx & 31u;
        const uint32_t gn  = n0 + r;
        const uint32_t gk  = k0 + c;
        uint2 v = make_uint2(0u, 0u);
        if (gn < N && gk < n_k128) {
            if constexpr (Layout == WeightScaleLayout::LinearRowMajor) {
                if (aligned) {
                    v = src_u2[static_cast<size_t>(gn) * n_k128 + gk];
                } else {
                    const uint8_t* p = W_sf + (static_cast<size_t>(gn) * n_k128 + gk) * 8u;
                    v.x = static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
                          (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
                    v.y = static_cast<uint32_t>(p[4]) | (static_cast<uint32_t>(p[5]) << 8) |
                          (static_cast<uint32_t>(p[6]) << 16) | (static_cast<uint32_t>(p[7]) << 24);
                }
            } else {
                const uint64_t j0 = static_cast<uint64_t>(gk) << 3;
                v.x = ld_nc_u32(W_sf + swizzled_128x4_scale_offset(gn, j0, J));
                v.y = ld_nc_u32(W_sf + swizzled_128x4_scale_offset(gn, j0 + 4ull, J));
            }
        }
        tile[r][c] = v;
    }
    __syncthreads();

    #pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        const uint32_t idx   = tid + i * 256u;
        const uint32_t k_loc = idx >> 5;
        const uint32_t n_loc = idx & 31u;
        const uint32_t gn    = n0 + n_loc;
        const uint32_t gk    = k0 + k_loc;
        if (gn < N && gk < n_k128) {
            W_sf_T[static_cast<size_t>(gk) * N + gn] = tile[n_loc][k_loc];
        }
    }
}

/* ============================================================================
 * 6. Dense 2-Term NVFP4 OMMA.SF.16864 Early-TMA GEMM (BM=128, BN=128/256, BK=128)
 *    Y[M, N] = X[M, K] @ W[N, K]^T
 * ============================================================================ */

__device__ __forceinline__ void dense_cta_swizzle_tma(
    uint32_t N, uint32_t M, uint32_t K, uint32_t& bn_idx, uint32_t& bm_idx)
{
    const uint32_t n_tiles = gridDim.x; /* along N (W rows) */
    const uint32_t m_tiles = gridDim.y; /* along M (tokens) */
    const uint32_t flat    = blockIdx.y * n_tiles + blockIdx.x;
    const bool use_h1      = (N >= 3072u && M >= 2048u && K <= 4096u);
    const bool n_stat      = (K <= 4096u) && !use_h1;
    if (n_stat) {
        const uint32_t grp_n         = (N >= 12288u) ? 4u : 8u;
        const uint32_t tiles_per_grp = m_tiles * grp_n;
        const uint32_t grp_id        = flat / tiles_per_grp;
        const uint32_t rem           = flat - grp_id * tiles_per_grp;
        const uint32_t n_base        = grp_id * grp_n;
        const uint32_t grp_h         = (n_tiles - n_base < grp_n) ? (n_tiles - n_base) : grp_n;
        bm_idx                       = rem / grp_h;
        bn_idx                       = n_base + (rem - bm_idx * grp_h);
    } else {
        const uint32_t grp_m         = use_h1 ? 32u : 8u;
        const uint32_t tiles_per_grp = n_tiles * grp_m;
        const uint32_t grp_id        = flat / tiles_per_grp;
        const uint32_t rem           = flat - grp_id * tiles_per_grp;
        const uint32_t m_base        = grp_id * grp_m;
        const uint32_t grp_w         = (m_tiles - m_base < grp_m) ? (m_tiles - m_base) : grp_m;
        bn_idx                       = rem / grp_w;
        bm_idx                       = m_base + (rem - bn_idx * grp_w);
    }
}

template <uint32_t BN>
__device__ __forceinline__ void dense_compute_ks0_2term(
    float (&d0)[4][8], float (&d1)[4][8], float (&d2)[4][8], float (&d3)[4][8],
    uint32_t (&a0)[4], uint32_t (&a1)[4], uint32_t (&a2)[4], uint32_t (&a3)[4],
    uint32_t& bh0, uint32_t& bh1, uint32_t& bh2, uint32_t& bh3,
    const uint4 (&s_w)[BN][4], const uint4 (&s_xh)[128][4], const uint4 (&s_xl)[128][4],
    uint32_t ldm_w_row0, uint32_t ldm_w_c4_off, uint32_t x0, uint32_t ldm_c4_half,
    uint32_t sfa0_x, uint32_t sfa1_x, uint32_t sfa2_x, uint32_t sfa3_x,
    uint32_t sfbh0_x, uint32_t sfbl0_x, uint32_t sfbh1_x, uint32_t sfbl1_x)
{
    uint32_t bl0, bl1, bl2, bl3;
    const uint32_t sfa_x[4] = {sfa0_x, sfa1_x, sfa2_x, sfa3_x};

    ldmatrix_x4(a0[0], a1[0], a2[0], a3[0], &s_w[ldm_w_row0 +  0u][swiz_w64_u4(ldm_w_row0 +  0u, ldm_w_c4_off)]);
    ldmatrix_x4(a0[1], a1[1], a2[1], a3[1], &s_w[ldm_w_row0 + 16u][swiz_w64_u4(ldm_w_row0 + 16u, ldm_w_c4_off)]);
    ldmatrix_x4(bh0, bh1, bh2, bh3,         &s_xh[x0 + 0u][swiz_w64_u4(x0 + 0u, ldm_c4_half)]);
    ldmatrix_x4(a0[2], a1[2], a2[2], a3[2], &s_w[ldm_w_row0 + 32u][swiz_w64_u4(ldm_w_row0 + 32u, ldm_w_c4_off)]);
    ldmatrix_x4(a0[3], a1[3], a2[3], a3[3], &s_w[ldm_w_row0 + 48u][swiz_w64_u4(ldm_w_row0 + 48u, ldm_w_c4_off)]);
    ldmatrix_x4(bl0, bl1, bl2, bl3,         &s_xl[x0 + 0u][swiz_w64_u4(x0 + 0u, ldm_c4_half)]);

    #pragma unroll
    for (int im = 0; im < 4; ++im) {
        mma_m16n8k64_nvf4_ue4m3<0u>(d0[im][0], d1[im][0], d2[im][0], d3[im][0], a0[im], a1[im], a2[im], a3[im], bh0, bh1, sfa_x[im], sfbh0_x);
        mma_m16n8k64_nvf4_ue4m3<1u>(d0[im][1], d1[im][1], d2[im][1], d3[im][1], a0[im], a1[im], a2[im], a3[im], bh2, bh3, sfa_x[im], sfbh0_x);
    }
    ldmatrix_x4(bh0, bh1, bh2, bh3, &s_xh[x0 + 16u][swiz_w64_u4(x0 + 16u, ldm_c4_half)]);
    #pragma unroll
    for (int im = 0; im < 4; ++im) {
        mma_m16n8k64_nvf4_ue4m3<0u>(d0[im][0], d1[im][0], d2[im][0], d3[im][0], a0[im], a1[im], a2[im], a3[im], bl0, bl1, sfa_x[im], sfbl0_x);
        mma_m16n8k64_nvf4_ue4m3<1u>(d0[im][1], d1[im][1], d2[im][1], d3[im][1], a0[im], a1[im], a2[im], a3[im], bl2, bl3, sfa_x[im], sfbl0_x);
    }
    ldmatrix_x4(bl0, bl1, bl2, bl3, &s_xl[x0 + 16u][swiz_w64_u4(x0 + 16u, ldm_c4_half)]);

    #pragma unroll
    for (int im = 0; im < 4; ++im) {
        mma_m16n8k64_nvf4_ue4m3<2u>(d0[im][2], d1[im][2], d2[im][2], d3[im][2], a0[im], a1[im], a2[im], a3[im], bh0, bh1, sfa_x[im], sfbh0_x);
        mma_m16n8k64_nvf4_ue4m3<3u>(d0[im][3], d1[im][3], d2[im][3], d3[im][3], a0[im], a1[im], a2[im], a3[im], bh2, bh3, sfa_x[im], sfbh0_x);
    }
    ldmatrix_x4(bh0, bh1, bh2, bh3, &s_xh[x0 + 32u][swiz_w64_u4(x0 + 32u, ldm_c4_half)]);
    #pragma unroll
    for (int im = 0; im < 4; ++im) {
        mma_m16n8k64_nvf4_ue4m3<2u>(d0[im][2], d1[im][2], d2[im][2], d3[im][2], a0[im], a1[im], a2[im], a3[im], bl0, bl1, sfa_x[im], sfbl0_x);
        mma_m16n8k64_nvf4_ue4m3<3u>(d0[im][3], d1[im][3], d2[im][3], d3[im][3], a0[im], a1[im], a2[im], a3[im], bl2, bl3, sfa_x[im], sfbl0_x);
    }
    ldmatrix_x4(bl0, bl1, bl2, bl3, &s_xl[x0 + 32u][swiz_w64_u4(x0 + 32u, ldm_c4_half)]);

    #pragma unroll
    for (int im = 0; im < 4; ++im) {
        mma_m16n8k64_nvf4_ue4m3<0u>(d0[im][4], d1[im][4], d2[im][4], d3[im][4], a0[im], a1[im], a2[im], a3[im], bh0, bh1, sfa_x[im], sfbh1_x);
        mma_m16n8k64_nvf4_ue4m3<1u>(d0[im][5], d1[im][5], d2[im][5], d3[im][5], a0[im], a1[im], a2[im], a3[im], bh2, bh3, sfa_x[im], sfbh1_x);
    }
    ldmatrix_x4(bh0, bh1, bh2, bh3, &s_xh[x0 + 48u][swiz_w64_u4(x0 + 48u, ldm_c4_half)]);
    #pragma unroll
    for (int im = 0; im < 4; ++im) {
        mma_m16n8k64_nvf4_ue4m3<0u>(d0[im][4], d1[im][4], d2[im][4], d3[im][4], a0[im], a1[im], a2[im], a3[im], bl0, bl1, sfa_x[im], sfbl1_x);
        mma_m16n8k64_nvf4_ue4m3<1u>(d0[im][5], d1[im][5], d2[im][5], d3[im][5], a0[im], a1[im], a2[im], a3[im], bl2, bl3, sfa_x[im], sfbl1_x);
    }
    ldmatrix_x4(bl0, bl1, bl2, bl3, &s_xl[x0 + 48u][swiz_w64_u4(x0 + 48u, ldm_c4_half)]);

    const uint32_t c4w = 2u + ldm_w_c4_off;
    const uint32_t c4x = 2u + ldm_c4_half;
    #pragma unroll
    for (int im = 0; im < 4; ++im) {
        mma_m16n8k64_nvf4_ue4m3<2u>(d0[im][6], d1[im][6], d2[im][6], d3[im][6], a0[im], a1[im], a2[im], a3[im], bh0, bh1, sfa_x[im], sfbh1_x);
        mma_m16n8k64_nvf4_ue4m3<3u>(d0[im][7], d1[im][7], d2[im][7], d3[im][7], a0[im], a1[im], a2[im], a3[im], bh2, bh3, sfa_x[im], sfbh1_x);
    }
    ldmatrix_x4(bh0, bh1, bh2, bh3, &s_xh[x0 + 0u][swiz_w64_u4(x0 + 0u, c4x)]);
    #pragma unroll
    for (int im = 0; im < 4; ++im) {
        mma_m16n8k64_nvf4_ue4m3<2u>(d0[im][6], d1[im][6], d2[im][6], d3[im][6], a0[im], a1[im], a2[im], a3[im], bl0, bl1, sfa_x[im], sfbl1_x);
        mma_m16n8k64_nvf4_ue4m3<3u>(d0[im][7], d1[im][7], d2[im][7], d3[im][7], a0[im], a1[im], a2[im], a3[im], bl2, bl3, sfa_x[im], sfbl1_x);
        const uint32_t rw = ldm_w_row0 + static_cast<uint32_t>(im) * 16u;
        ldmatrix_x4(a0[im], a1[im], a2[im], a3[im], &s_w[rw][swiz_w64_u4(rw, c4w)]);
    }
}

__device__ __forceinline__ void dense_compute_ks1_2term(
    float (&d0)[4][8], float (&d1)[4][8], float (&d2)[4][8], float (&d3)[4][8],
    const uint32_t (&a0)[4], const uint32_t (&a1)[4], const uint32_t (&a2)[4], const uint32_t (&a3)[4],
    uint32_t& bh0, uint32_t& bh1, uint32_t& bh2, uint32_t& bh3,
    const uint4 (&s_xh)[128][4], const uint4 (&s_xl)[128][4],
    uint32_t x0, uint32_t ldm_c4_half,
    uint32_t sfa0_y, uint32_t sfa1_y, uint32_t sfa2_y, uint32_t sfa3_y,
    uint32_t sfbh0_y, uint32_t sfbl0_y, uint32_t sfbh1_y, uint32_t sfbl1_y)
{
    uint32_t bl0, bl1, bl2, bl3;
    const uint32_t sfa_y[4] = {sfa0_y, sfa1_y, sfa2_y, sfa3_y};
    const uint32_t c4x = 2u + ldm_c4_half;

    ldmatrix_x4(bl0, bl1, bl2, bl3, &s_xl[x0 + 0u][swiz_w64_u4(x0 + 0u, c4x)]);
    #pragma unroll
    for (int im = 0; im < 4; ++im) {
        mma_m16n8k64_nvf4_ue4m3<0u>(d0[im][0], d1[im][0], d2[im][0], d3[im][0], a0[im], a1[im], a2[im], a3[im], bh0, bh1, sfa_y[im], sfbh0_y);
        mma_m16n8k64_nvf4_ue4m3<1u>(d0[im][1], d1[im][1], d2[im][1], d3[im][1], a0[im], a1[im], a2[im], a3[im], bh2, bh3, sfa_y[im], sfbh0_y);
    }
    ldmatrix_x4(bh0, bh1, bh2, bh3, &s_xh[x0 + 16u][swiz_w64_u4(x0 + 16u, c4x)]);
    #pragma unroll
    for (int im = 0; im < 4; ++im) {
        mma_m16n8k64_nvf4_ue4m3<0u>(d0[im][0], d1[im][0], d2[im][0], d3[im][0], a0[im], a1[im], a2[im], a3[im], bl0, bl1, sfa_y[im], sfbl0_y);
        mma_m16n8k64_nvf4_ue4m3<1u>(d0[im][1], d1[im][1], d2[im][1], d3[im][1], a0[im], a1[im], a2[im], a3[im], bl2, bl3, sfa_y[im], sfbl0_y);
    }
    ldmatrix_x4(bl0, bl1, bl2, bl3, &s_xl[x0 + 16u][swiz_w64_u4(x0 + 16u, c4x)]);

    #pragma unroll
    for (int im = 0; im < 4; ++im) {
        mma_m16n8k64_nvf4_ue4m3<2u>(d0[im][2], d1[im][2], d2[im][2], d3[im][2], a0[im], a1[im], a2[im], a3[im], bh0, bh1, sfa_y[im], sfbh0_y);
        mma_m16n8k64_nvf4_ue4m3<3u>(d0[im][3], d1[im][3], d2[im][3], d3[im][3], a0[im], a1[im], a2[im], a3[im], bh2, bh3, sfa_y[im], sfbh0_y);
    }
    ldmatrix_x4(bh0, bh1, bh2, bh3, &s_xh[x0 + 32u][swiz_w64_u4(x0 + 32u, c4x)]);
    #pragma unroll
    for (int im = 0; im < 4; ++im) {
        mma_m16n8k64_nvf4_ue4m3<2u>(d0[im][2], d1[im][2], d2[im][2], d3[im][2], a0[im], a1[im], a2[im], a3[im], bl0, bl1, sfa_y[im], sfbl0_y);
        mma_m16n8k64_nvf4_ue4m3<3u>(d0[im][3], d1[im][3], d2[im][3], d3[im][3], a0[im], a1[im], a2[im], a3[im], bl2, bl3, sfa_y[im], sfbl0_y);
    }
    ldmatrix_x4(bl0, bl1, bl2, bl3, &s_xl[x0 + 32u][swiz_w64_u4(x0 + 32u, c4x)]);

    #pragma unroll
    for (int im = 0; im < 4; ++im) {
        mma_m16n8k64_nvf4_ue4m3<0u>(d0[im][4], d1[im][4], d2[im][4], d3[im][4], a0[im], a1[im], a2[im], a3[im], bh0, bh1, sfa_y[im], sfbh1_y);
        mma_m16n8k64_nvf4_ue4m3<1u>(d0[im][5], d1[im][5], d2[im][5], d3[im][5], a0[im], a1[im], a2[im], a3[im], bh2, bh3, sfa_y[im], sfbh1_y);
    }
    ldmatrix_x4(bh0, bh1, bh2, bh3, &s_xh[x0 + 48u][swiz_w64_u4(x0 + 48u, c4x)]);
    #pragma unroll
    for (int im = 0; im < 4; ++im) {
        mma_m16n8k64_nvf4_ue4m3<0u>(d0[im][4], d1[im][4], d2[im][4], d3[im][4], a0[im], a1[im], a2[im], a3[im], bl0, bl1, sfa_y[im], sfbl1_y);
        mma_m16n8k64_nvf4_ue4m3<1u>(d0[im][5], d1[im][5], d2[im][5], d3[im][5], a0[im], a1[im], a2[im], a3[im], bl2, bl3, sfa_y[im], sfbl1_y);
    }
    ldmatrix_x4(bl0, bl1, bl2, bl3, &s_xl[x0 + 48u][swiz_w64_u4(x0 + 48u, c4x)]);

    #pragma unroll
    for (int im = 0; im < 4; ++im) {
        mma_m16n8k64_nvf4_ue4m3<2u>(d0[im][6], d1[im][6], d2[im][6], d3[im][6], a0[im], a1[im], a2[im], a3[im], bh0, bh1, sfa_y[im], sfbh1_y);
        mma_m16n8k64_nvf4_ue4m3<3u>(d0[im][7], d1[im][7], d2[im][7], d3[im][7], a0[im], a1[im], a2[im], a3[im], bh2, bh3, sfa_y[im], sfbh1_y);
    }
    #pragma unroll
    for (int im = 0; im < 4; ++im) {
        mma_m16n8k64_nvf4_ue4m3<2u>(d0[im][6], d1[im][6], d2[im][6], d3[im][6], a0[im], a1[im], a2[im], a3[im], bl0, bl1, sfa_y[im], sfbl1_y);
        mma_m16n8k64_nvf4_ue4m3<3u>(d0[im][7], d1[im][7], d2[im][7], d3[im][7], a0[im], a1[im], a2[im], a3[im], bl2, bl3, sfa_y[im], sfbl1_y);
    }
}

/* 1-term W4A4 (primary x_q_hi only) double-buffered OMMA.SF.16864 compute helpers for BM=128. */
template <uint32_t BN>
__device__ __forceinline__ void dense_compute_ks0_1term(
    float (&d0)[4][8], float (&d1)[4][8], float (&d2)[4][8], float (&d3)[4][8],
    uint32_t (&a0)[4], uint32_t (&a1)[4], uint32_t (&a2)[4], uint32_t (&a3)[4],
    uint32_t& bh0, uint32_t& bh1, uint32_t& bh2, uint32_t& bh3,
    const uint4 (&s_w)[BN][4], const uint4 (&s_xh)[128][4],
    uint32_t ldm_w_row0, uint32_t ldm_w_c4_off, uint32_t x0, uint32_t ldm_c4_half,
    uint32_t sfa0_x, uint32_t sfa1_x, uint32_t sfa2_x, uint32_t sfa3_x,
    uint32_t sfbh0_x, uint32_t sfbh1_x)
{
    uint32_t bn0, bn1, bn2, bn3;
    const uint32_t sfa_x[4] = {sfa0_x, sfa1_x, sfa2_x, sfa3_x};

    ldmatrix_x4(a0[0], a1[0], a2[0], a3[0], &s_w[ldm_w_row0 +  0u][swiz_w64_u4(ldm_w_row0 +  0u, ldm_w_c4_off)]);
    ldmatrix_x4(a0[1], a1[1], a2[1], a3[1], &s_w[ldm_w_row0 + 16u][swiz_w64_u4(ldm_w_row0 + 16u, ldm_w_c4_off)]);
    ldmatrix_x4(bh0, bh1, bh2, bh3,         &s_xh[x0 +  0u][swiz_w64_u4(x0 +  0u, ldm_c4_half)]);
    ldmatrix_x4(a0[2], a1[2], a2[2], a3[2], &s_w[ldm_w_row0 + 32u][swiz_w64_u4(ldm_w_row0 + 32u, ldm_w_c4_off)]);
    ldmatrix_x4(a0[3], a1[3], a2[3], a3[3], &s_w[ldm_w_row0 + 48u][swiz_w64_u4(ldm_w_row0 + 48u, ldm_w_c4_off)]);
    ldmatrix_x4(bn0, bn1, bn2, bn3,         &s_xh[x0 + 16u][swiz_w64_u4(x0 + 16u, ldm_c4_half)]);

    #pragma unroll
    for (int im = 0; im < 4; ++im) {
        mma_m16n8k64_nvf4_ue4m3<0u>(d0[im][0], d1[im][0], d2[im][0], d3[im][0], a0[im], a1[im], a2[im], a3[im], bh0, bh1, sfa_x[im], sfbh0_x);
        mma_m16n8k64_nvf4_ue4m3<1u>(d0[im][1], d1[im][1], d2[im][1], d3[im][1], a0[im], a1[im], a2[im], a3[im], bh2, bh3, sfa_x[im], sfbh0_x);
    }
    ldmatrix_x4(bh0, bh1, bh2, bh3, &s_xh[x0 + 32u][swiz_w64_u4(x0 + 32u, ldm_c4_half)]);

    #pragma unroll
    for (int im = 0; im < 4; ++im) {
        mma_m16n8k64_nvf4_ue4m3<2u>(d0[im][2], d1[im][2], d2[im][2], d3[im][2], a0[im], a1[im], a2[im], a3[im], bn0, bn1, sfa_x[im], sfbh0_x);
        mma_m16n8k64_nvf4_ue4m3<3u>(d0[im][3], d1[im][3], d2[im][3], d3[im][3], a0[im], a1[im], a2[im], a3[im], bn2, bn3, sfa_x[im], sfbh0_x);
    }
    ldmatrix_x4(bn0, bn1, bn2, bn3, &s_xh[x0 + 48u][swiz_w64_u4(x0 + 48u, ldm_c4_half)]);

    const uint32_t c4w = 2u + ldm_w_c4_off;
    const uint32_t c4x = 2u + ldm_c4_half;
    #pragma unroll
    for (int im = 0; im < 4; ++im) {
        mma_m16n8k64_nvf4_ue4m3<0u>(d0[im][4], d1[im][4], d2[im][4], d3[im][4], a0[im], a1[im], a2[im], a3[im], bh0, bh1, sfa_x[im], sfbh1_x);
        mma_m16n8k64_nvf4_ue4m3<1u>(d0[im][5], d1[im][5], d2[im][5], d3[im][5], a0[im], a1[im], a2[im], a3[im], bh2, bh3, sfa_x[im], sfbh1_x);
    }
    ldmatrix_x4(bh0, bh1, bh2, bh3, &s_xh[x0 + 0u][swiz_w64_u4(x0 + 0u, c4x)]);

    #pragma unroll
    for (int im = 0; im < 4; ++im) {
        mma_m16n8k64_nvf4_ue4m3<2u>(d0[im][6], d1[im][6], d2[im][6], d3[im][6], a0[im], a1[im], a2[im], a3[im], bn0, bn1, sfa_x[im], sfbh1_x);
        mma_m16n8k64_nvf4_ue4m3<3u>(d0[im][7], d1[im][7], d2[im][7], d3[im][7], a0[im], a1[im], a2[im], a3[im], bn2, bn3, sfa_x[im], sfbh1_x);
        const uint32_t rw = ldm_w_row0 + static_cast<uint32_t>(im) * 16u;
        ldmatrix_x4(a0[im], a1[im], a2[im], a3[im], &s_w[rw][swiz_w64_u4(rw, c4w)]);
    }
}

__device__ __forceinline__ void dense_compute_ks1_1term(
    float (&d0)[4][8], float (&d1)[4][8], float (&d2)[4][8], float (&d3)[4][8],
    const uint32_t (&a0)[4], const uint32_t (&a1)[4], const uint32_t (&a2)[4], const uint32_t (&a3)[4],
    uint32_t& bh0, uint32_t& bh1, uint32_t& bh2, uint32_t& bh3,
    const uint4 (&s_xh)[128][4],
    uint32_t x0, uint32_t ldm_c4_half,
    uint32_t sfa0_y, uint32_t sfa1_y, uint32_t sfa2_y, uint32_t sfa3_y,
    uint32_t sfbh0_y, uint32_t sfbh1_y)
{
    uint32_t bn0, bn1, bn2, bn3;
    const uint32_t sfa_y[4] = {sfa0_y, sfa1_y, sfa2_y, sfa3_y};
    const uint32_t c4x = 2u + ldm_c4_half;

    ldmatrix_x4(bn0, bn1, bn2, bn3, &s_xh[x0 + 16u][swiz_w64_u4(x0 + 16u, c4x)]);
    #pragma unroll
    for (int im = 0; im < 4; ++im) {
        mma_m16n8k64_nvf4_ue4m3<0u>(d0[im][0], d1[im][0], d2[im][0], d3[im][0], a0[im], a1[im], a2[im], a3[im], bh0, bh1, sfa_y[im], sfbh0_y);
        mma_m16n8k64_nvf4_ue4m3<1u>(d0[im][1], d1[im][1], d2[im][1], d3[im][1], a0[im], a1[im], a2[im], a3[im], bh2, bh3, sfa_y[im], sfbh0_y);
    }
    ldmatrix_x4(bh0, bh1, bh2, bh3, &s_xh[x0 + 32u][swiz_w64_u4(x0 + 32u, c4x)]);

    #pragma unroll
    for (int im = 0; im < 4; ++im) {
        mma_m16n8k64_nvf4_ue4m3<2u>(d0[im][2], d1[im][2], d2[im][2], d3[im][2], a0[im], a1[im], a2[im], a3[im], bn0, bn1, sfa_y[im], sfbh0_y);
        mma_m16n8k64_nvf4_ue4m3<3u>(d0[im][3], d1[im][3], d2[im][3], d3[im][3], a0[im], a1[im], a2[im], a3[im], bn2, bn3, sfa_y[im], sfbh0_y);
    }
    ldmatrix_x4(bn0, bn1, bn2, bn3, &s_xh[x0 + 48u][swiz_w64_u4(x0 + 48u, c4x)]);

    #pragma unroll
    for (int im = 0; im < 4; ++im) {
        mma_m16n8k64_nvf4_ue4m3<0u>(d0[im][4], d1[im][4], d2[im][4], d3[im][4], a0[im], a1[im], a2[im], a3[im], bh0, bh1, sfa_y[im], sfbh1_y);
        mma_m16n8k64_nvf4_ue4m3<1u>(d0[im][5], d1[im][5], d2[im][5], d3[im][5], a0[im], a1[im], a2[im], a3[im], bh2, bh3, sfa_y[im], sfbh1_y);
    }
    #pragma unroll
    for (int im = 0; im < 4; ++im) {
        mma_m16n8k64_nvf4_ue4m3<2u>(d0[im][6], d1[im][6], d2[im][6], d3[im][6], a0[im], a1[im], a2[im], a3[im], bn0, bn1, sfa_y[im], sfbh1_y);
        mma_m16n8k64_nvf4_ue4m3<3u>(d0[im][7], d1[im][7], d2[im][7], d3[im][7], a0[im], a1[im], a2[im], a3[im], bn2, bn3, sfa_y[im], sfbh1_y);
    }
}

template <uint32_t BN>
struct DenseTmaSmemTraits;

template <>
struct DenseTmaSmemTraits<128u> {
    static constexpr uint32_t kThreads    = 128u;
    static constexpr uint32_t kMinBlocks  = 2u;
    static constexpr uint32_t kOutStride  = 136u;
    static constexpr uint32_t kSmemBytes  = 49280u; /* 2 CTAs/SM on GB10 (98.56 KiB <= 99 KiB) */
    static constexpr uint32_t kTxBytes    = 24576u; /* 3 * 8192 B */
};

template <>
struct DenseTmaSmemTraits<256u> {
    static constexpr uint32_t kThreads    = 256u;
    static constexpr uint32_t kMinBlocks  = 1u;
    static constexpr uint32_t kOutStride  = 264u;
    static constexpr uint32_t kSmemBytes  = 70656u; /* 1 CTA/SM, halves X traffic for wide N */
    static constexpr uint32_t kTxBytes    = 32768u; /* 4 * 8192 B */
};

template <uint32_t BN, typename Epilogue, bool ST_CS>
__global__ void __launch_bounds__(DenseTmaSmemTraits<BN>::kThreads, DenseTmaSmemTraits<BN>::kMinBlocks)
k_nvfp4_dense_omma_tma_2term(
    const __grid_constant__ CUtensorMap tmapW,
    const __grid_constant__ CUtensorMap tmapXh,
    const __grid_constant__ CUtensorMap tmapXl,
    const uint2* __restrict__ W_sf_T,
    const uint4* __restrict__ X_sf_2t_T,
    const float* __restrict__ X_scale2,
    const float* __restrict__ W_row_scale,
    Epilogue epilogue,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    float alpha_scale,
    uint32_t pdl_flags = 0u,
    const uint8_t* __restrict__ X_qh_disc = nullptr,
    const uint8_t* __restrict__ X_ql_disc = nullptr,
    uint32_t* __restrict__ d_bm_done = nullptr,
    uint32_t allow_h1 = 1u)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    static_assert(BN == 128u || BN == 256u, "BN must be 128 or 256");
    constexpr uint32_t kThreads   = DenseTmaSmemTraits<BN>::kThreads;
    constexpr uint32_t kOutStride = DenseTmaSmemTraits<BN>::kOutStride;
    constexpr uint32_t kTxBytes   = DenseTmaSmemTraits<BN>::kTxBytes;
    constexpr uint32_t kWBytes    = (BN == 256u) ? 16384u : 8192u;
    constexpr uint32_t kXBytes    = 16384u;

    uint32_t bn_idx, bm_idx;
    dense_cta_swizzle_tma(N, M, K, bn_idx, bm_idx);

    const uint32_t bn0  = bn_idx * BN;
    const uint32_t bm0  = bm_idx * 128u;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t wn   = warp >> 1; /* 0..1 (BN=128) or 0..3 (BN=256), 64 W-rows/warp */
    const uint32_t wm   = warp & 1u; /* 0..1, 64 tokens/warp */
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    extern __shared__ __align__(1024) uint8_t dsm[];
    struct Sm {
        union {
            struct {
                alignas(128) uint4 s_xh[2][128][4];
                alignas(128) uint4 s_xl[2][128][4];
                alignas(128) uint4 s_w[2][BN][4];
            } p;
            struct {
                alignas(128) __nv_bfloat16 s_out[128][kOutStride];
                alignas(16)  float         s_xs2[128];
                alignas(16)  float         s_rsc[BN];
            } e;
        } u;
        uint64_t mb[2];
        uint64_t mb_early;
        uint32_t s_is_last;
    };
    static_assert(sizeof(Sm) <= DenseTmaSmemTraits<BN>::kSmemBytes, "Dense TMA SMEM exceeds budget");
    Sm& sm = *reinterpret_cast<Sm*>(dsm);

    const uint32_t n_k128 = K >> 7;
    const bool     use_h1 = (allow_h1 != 0u) && (N >= 3072u && M >= 2048u && K <= 4096u);
    const uint64_t h_ef   = (tid == 0u && use_h1) ? l2_evict_first_policy() : 0ull;
    const uint64_t h_el   = (tid == 0u && use_h1) ? l2_evict_last_policy()  : 0ull;

    if (tid == 0u) {
        mbar_init(&sm.mb[0], 1u);
        mbar_init(&sm.mb[1], 1u);
        mbar_init(&sm.mb_early, 1u);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();

    /* Overlap k=0 weight TMA load with upstream quantizer tail via dedicated mb_early (no split expect_tx!). */
    if (n_k128 > 0u && tid == 0u) {
        mbar_expect_tx(&sm.mb_early, kWBytes);
        if (use_h1) {
            tma_load_2d_hint(&sm.u.p.s_w[0][0][0], &tmapW, &sm.mb_early, 0, static_cast<int32_t>(bn0), h_ef);
            if constexpr (BN == 256u) {
                tma_load_2d_hint(&sm.u.p.s_w[0][128][0], &tmapW, &sm.mb_early, 0, static_cast<int32_t>(bn0 + 128u), h_ef);
            }
        } else {
            tma_load_2d(&sm.u.p.s_w[0][0][0], &tmapW, &sm.mb_early, 0, static_cast<int32_t>(bn0));
            if constexpr (BN == 256u) {
                tma_load_2d(&sm.u.p.s_w[0][128][0], &tmapW, &sm.mb_early, 0, static_cast<int32_t>(bn0 + 128u));
            }
        }
    }

    pdl_wait_flags(pdl_flags);

    auto issue = [&](uint32_t st, uint32_t k128) {
        if (tid == 0u) {
            mbar_expect_tx(&sm.mb[st], kTxBytes);
            const int32_t kc = static_cast<int32_t>(k128 << 6);
            if (use_h1) {
                tma_load_2d_hint(&sm.u.p.s_xh[st][0][0], &tmapXh, &sm.mb[st], kc, static_cast<int32_t>(bm0), h_el);
                tma_load_2d_hint(&sm.u.p.s_xl[st][0][0], &tmapXl, &sm.mb[st], kc, static_cast<int32_t>(bm0), h_el);
                tma_load_2d_hint(&sm.u.p.s_w[st][0][0],  &tmapW,  &sm.mb[st], kc, static_cast<int32_t>(bn0), h_ef);
                if constexpr (BN == 256u) {
                    tma_load_2d_hint(&sm.u.p.s_w[st][128][0], &tmapW, &sm.mb[st], kc, static_cast<int32_t>(bn0 + 128u), h_ef);
                }
            } else {
                tma_load_2d(&sm.u.p.s_xh[st][0][0], &tmapXh, &sm.mb[st], kc, static_cast<int32_t>(bm0));
                tma_load_2d(&sm.u.p.s_xl[st][0][0], &tmapXl, &sm.mb[st], kc, static_cast<int32_t>(bm0));
                tma_load_2d(&sm.u.p.s_w[st][0][0],  &tmapW,  &sm.mb[st], kc, static_cast<int32_t>(bn0));
                if constexpr (BN == 256u) {
                    tma_load_2d(&sm.u.p.s_w[st][128][0], &tmapW, &sm.mb[st], kc, static_cast<int32_t>(bn0 + 128u));
                }
            }
        }
    };
    if (n_k128 > 0u && tid == 0u) {
        mbar_expect_tx(&sm.mb[0], kXBytes);
        if (use_h1) {
            tma_load_2d_hint(&sm.u.p.s_xh[0][0][0], &tmapXh, &sm.mb[0], 0, static_cast<int32_t>(bm0), h_el);
            tma_load_2d_hint(&sm.u.p.s_xl[0][0][0], &tmapXl, &sm.mb[0], 0, static_cast<int32_t>(bm0), h_el);
        } else {
            tma_load_2d(&sm.u.p.s_xh[0][0][0], &tmapXh, &sm.mb[0], 0, static_cast<int32_t>(bm0));
            tma_load_2d(&sm.u.p.s_xl[0][0][0], &tmapXl, &sm.mb[0], 0, static_cast<int32_t>(bm0));
        }
    }

    float d0[4][8], d1[4][8], d2[4][8], d3[4][8];
    #pragma unroll
    for (int im = 0; im < 4; ++im) {
        #pragma unroll
        for (int in = 0; in < 8; ++in) {
            d0[im][in] = 0.0f; d1[im][in] = 0.0f; d2[im][in] = 0.0f; d3[im][in] = 0.0f;
        }
    }

    const bool     wm_active     = (bm0 + wm * 64u < M);
    const uint32_t ldm_tok_local = (lane & 7u) + ((lane >> 4) * 8u);
    const uint32_t ldm_c4_half   = (lane >> 3) & 1u;
    const uint32_t ldm_w_row0    = wn * 64u + (lane & 15u);
    const uint32_t ldm_w_c4_off  = (lane >> 4) & 1u;
    const uint32_t r0            = bn0 + wn * 64u + g + ((t & 1u) ? 8u : 0u);
    const bool     vt            = (t < 2u);
    const uint32_t t0            = bm0 + wm * 64u + t * 8u + g;
    const uint32_t t1            = t0 + 32u;
    const uint32_t x0            = wm * 64u + ldm_tok_local;

    uint2 sfa0 = (n_k128 > 0u && vt && r0 < N)       ? pdl_ld_u2(&W_sf_T[r0])       : make_uint2(0u, 0u);
    uint2 sfa1 = (n_k128 > 0u && vt && r0 + 16u < N) ? pdl_ld_u2(&W_sf_T[r0 + 16u]) : make_uint2(0u, 0u);
    uint2 sfa2 = (n_k128 > 0u && vt && r0 + 32u < N) ? pdl_ld_u2(&W_sf_T[r0 + 32u]) : make_uint2(0u, 0u);
    uint2 sfa3 = (n_k128 > 0u && vt && r0 + 48u < N) ? pdl_ld_u2(&W_sf_T[r0 + 48u]) : make_uint2(0u, 0u);
    uint4 sfb0 = (n_k128 > 0u && t0 < M)             ? pdl_ld_u4(&X_sf_2t_T[t0])    : make_uint4(0u, 0u, 0u, 0u);
    uint4 sfb1 = (n_k128 > 0u && t1 < M)             ? pdl_ld_u4(&X_sf_2t_T[t1])    : make_uint4(0u, 0u, 0u, 0u);

    uint32_t ph_mask = 0u;
    for (uint32_t k128 = 0u; k128 < n_k128; ++k128) {
        const uint32_t st  = k128 & 1u;
        const uint32_t st1 = st ^ 1u;
        if (k128 + 1u < n_k128) issue(st1, k128 + 1u);
        if (k128 == 0u) mbar_wait(&sm.mb_early, 0u);
        mbar_wait(&sm.mb[st], (ph_mask >> st) & 1u);
        ph_mask ^= (1u << st);

        uint32_t a0[4], a1[4], a2[4], a3[4];
        uint32_t bh0 = 0u, bh1 = 0u, bh2 = 0u, bh3 = 0u;
        if (wm_active) {
            dense_compute_ks0_2term<BN>(
                d0, d1, d2, d3, a0, a1, a2, a3, bh0, bh1, bh2, bh3,
                sm.u.p.s_w[st], sm.u.p.s_xh[st], sm.u.p.s_xl[st],
                ldm_w_row0, ldm_w_c4_off, x0, ldm_c4_half,
                sfa0.x, sfa1.x, sfa2.x, sfa3.x,
                sfb0.x, sfb0.z, sfb1.x, sfb1.z);
        }

        const bool   has_n = (k128 + 1u < n_k128);
        const size_t nk    = static_cast<size_t>(k128 + 1u);
        const uint2  n_a0  = (has_n && vt && r0 < N)       ? pdl_ld_u2(&W_sf_T[nk * N + r0])       : make_uint2(0u, 0u);
        const uint2  n_a1  = (has_n && vt && r0 + 16u < N) ? pdl_ld_u2(&W_sf_T[nk * N + r0 + 16u]) : make_uint2(0u, 0u);
        const uint2  n_a2  = (has_n && vt && r0 + 32u < N) ? pdl_ld_u2(&W_sf_T[nk * N + r0 + 32u]) : make_uint2(0u, 0u);
        const uint2  n_a3  = (has_n && vt && r0 + 48u < N) ? pdl_ld_u2(&W_sf_T[nk * N + r0 + 48u]) : make_uint2(0u, 0u);
        const uint4  n_b0  = (has_n && t0 < M)             ? pdl_ld_u4(&X_sf_2t_T[nk * M + t0])    : make_uint4(0u, 0u, 0u, 0u);
        const uint4  n_b1  = (has_n && t1 < M)             ? pdl_ld_u4(&X_sf_2t_T[nk * M + t1])    : make_uint4(0u, 0u, 0u, 0u);

        if (wm_active) {
            dense_compute_ks1_2term(
                d0, d1, d2, d3, a0, a1, a2, a3, bh0, bh1, bh2, bh3,
                sm.u.p.s_xh[st], sm.u.p.s_xl[st],
                x0, ldm_c4_half,
                sfa0.y, sfa1.y, sfa2.y, sfa3.y,
                sfb0.y, sfb0.w, sfb1.y, sfb1.w);
        }
        __syncthreads();
        sfa0 = n_a0; sfa1 = n_a1; sfa2 = n_a2; sfa3 = n_a3;
        sfb0 = n_b0; sfb1 = n_b1;
    }

    /* Stage per-token scale and optional per-row weight scale into epilogue SMEM. */
    if (tid < 128u) {
        sm.u.e.s_xs2[tid] = (bm0 + tid < M) ? (pdl_load_dep_f32(&X_scale2[bm0 + tid]) * alpha_scale) : 0.0f;
    }
    for (uint32_t i = tid; i < BN; i += kThreads) {
        sm.u.e.s_rsc[i] = (W_row_scale != nullptr && bn0 + i < N) ? W_row_scale[bn0 + i] : 1.0f;
    }
    if (tid == 0u) {
        sm.s_is_last = (d_bm_done != nullptr &&
                        atom_global_acq_rel_add_u32(&d_bm_done[bm_idx], 1u) == (gridDim.x - 1u)) ? 1u : 0u;
    }

    if constexpr (Epilogue::kReadsY) {
        const __nv_bfloat16* src_y = (epilogue.residual != nullptr) ? epilogue.residual : epilogue.Y;
        const uint64_t y_ef_pol    = ST_CS ? l2_evict_first_policy() : 0ull;
        constexpr uint32_t kColsU4 = BN >> 3; /* 16 or 32 */
        constexpr uint32_t kTotU4  = 128u * kColsU4;
        for (uint32_t idx = tid; idx < kTotU4; idx += kThreads) {
            const uint32_t tok = idx / kColsU4;
            const uint32_t c8  = idx - tok * kColsU4;
            const uint32_t gt  = bm0 + tok;
            const uint32_t gn  = bn0 + c8 * 8u;
            uint4 zv = make_uint4(0u, 0u, 0u, 0u);
            if (gt < M) {
                if (((N & 7u) == 0u) && (gn + 8u <= N)) {
                    const uint4* ysrc = reinterpret_cast<const uint4*>(src_y + static_cast<size_t>(gt) * N + gn);
                    zv = ST_CS ? ld_evict_first_u4(ysrc, y_ef_pol) : *ysrc;
                    *reinterpret_cast<uint4*>(&sm.u.e.s_out[tok][c8 * 8u]) = zv;
                } else if (gn < N) {
                    #pragma unroll 1
                    for (uint32_t j = 0u; j < 8u && gn + j < N; ++j) {
                        sm.u.e.s_out[tok][c8 * 8u + j] = src_y[static_cast<size_t>(gt) * N + gn + j];
                    }
                }
            }
        }
    }
    __syncthreads();

    if (wm_active) {
        #pragma unroll
        for (uint32_t im = 0u; im < 4u; ++im) {
            const uint32_t rr0 = wn * 64u + im * 16u + g;
            const uint32_t rr1 = rr0 + 8u;
            const uint32_t gr0 = bn0 + rr0;
            const uint32_t gr1 = bn0 + rr1;
            const float rs0    = sm.u.e.s_rsc[rr0];
            const float rs1    = sm.u.e.s_rsc[rr1];
            #pragma unroll
            for (uint32_t in = 0u; in < 8u; ++in) {
                const uint32_t ta = wm * 64u + in * 8u + t * 2u;
                const uint32_t tb = ta + 1u;
                const float sa    = sm.u.e.s_xs2[ta];
                const float sb    = sm.u.e.s_xs2[tb];
                float v0 = d0[im][in] * (sa * rs0);
                float v1 = d1[im][in] * (sb * rs0);
                float v2 = d2[im][in] * (sa * rs1);
                float v3 = d3[im][in] * (sb * rs1);
                if constexpr (Epilogue::kReadsY) {
                    const uint32_t gta = bm0 + ta;
                    const uint32_t gtb = bm0 + tb;
                    if (gta < M) {
                        if (gr0 < N) v0 += __bfloat162float(sm.u.e.s_out[ta][rr0]);
                        if (gr1 < N) v2 += __bfloat162float(sm.u.e.s_out[ta][rr1]);
                    }
                    if (gtb < M) {
                        if (gr0 < N) v1 += __bfloat162float(sm.u.e.s_out[tb][rr0]);
                        if (gr1 < N) v3 += __bfloat162float(sm.u.e.s_out[tb][rr1]);
                    }
                }
                sm.u.e.s_out[ta][rr0] = __float2bfloat16_rn(v0);
                sm.u.e.s_out[ta][rr1] = __float2bfloat16_rn(v2);
                sm.u.e.s_out[tb][rr0] = __float2bfloat16_rn(v1);
                sm.u.e.s_out[tb][rr1] = __float2bfloat16_rn(v3);
            }
        }
    }
    __syncthreads();

    if constexpr (!Epilogue::kDirectNvfp4) {
        constexpr uint32_t kColsU4 = BN >> 3;
        constexpr uint32_t kTotU4  = 128u * kColsU4;
        for (uint32_t idx = tid; idx < kTotU4; idx += kThreads) {
            const uint32_t tok = idx / kColsU4;
            const uint32_t c8  = idx - tok * kColsU4;
            const uint32_t gt  = bm0 + tok;
            const uint32_t gn  = bn0 + c8 * 8u;
            if (gt < M) {
                if (((N & 7u) == 0u) && (gn + 8u <= N)) {
                    const uint4 v = *reinterpret_cast<const uint4*>(&sm.u.e.s_out[tok][c8 * 8u]);
                    if constexpr (ST_CS) {
                        st_cs_u4(epilogue.Y + static_cast<size_t>(gt) * N + gn, v);
                    } else {
                        *reinterpret_cast<uint4*>(epilogue.Y + static_cast<size_t>(gt) * N + gn) = v;
                    }
                } else if (gn < N) {
                    #pragma unroll 1
                    for (uint32_t j = 0u; j < 8u && gn + j < N; ++j) {
                        epilogue.Y[static_cast<size_t>(gt) * N + gn + j] = sm.u.e.s_out[tok][c8 * 8u + j];
                    }
                }
            }
        }
    } else {
        /* Direct SMEM -> NVFP4 quantization (zero BF16 DRAM write!).
         * Each group of 8 lanes handles 1 token x 128 columns (= 8 block-16s). */
        const float out_s2     = (epilogue.out_scale2 > 0.0f) ? epilogue.out_scale2 : 1.0f;
        const float inv_6s2    = fast_rcp_f32(6.0f * out_s2);
        const bool  emit_2term = (epilogue.out_q_lo != nullptr);
        const uint32_t sub8    = tid & 7u;
        constexpr uint32_t kSlabs128 = BN >> 7; /* 1 or 2 */
        constexpr uint32_t kToksPerStep = kThreads >> 3; /* 16 or 32 */
        #pragma unroll
        for (uint32_t sl = 0u; sl < kSlabs128; ++sl) {
            const uint32_t col128_loc = sl * 128u;
            const uint32_t col128_glb = bn0 + col128_loc;
            if (col128_glb >= N) break;
            for (uint32_t tok_base = 0u; tok_base < 128u; tok_base += kToksPerStep) {
                const uint32_t tok = tok_base + (tid >> 3);
                const uint32_t gt  = bm0 + tok;
                uint8_t sf_hi = 0u, sf_lo = 0u;
                if (gt < M) {
                    const uint4* src = reinterpret_cast<const uint4*>(&sm.u.e.s_out[tok][col128_loc + sub8 * 16u]);
                    const uint4 u0 = src[0];
                    const uint4 u1 = src[1];
                    const uint32_t m0 = bf16x2_max(bf16x2_absmax(u0.x, u0.y), bf16x2_absmax(u0.z, u0.w));
                    const uint32_t m1 = bf16x2_max(bf16x2_absmax(u1.x, u1.y), bf16x2_absmax(u1.z, u1.w));
                    const uint32_t mm = bf16x2_max(m0, m1);
                    const float bmax  = fmaxf(bf16x2_lo_f32(mm), bf16x2_hi_f32(mm));
                    uint2 qh, ql;
                    quant_block16_2term_bf16(u0, u1, bmax, out_s2, inv_6s2, qh, ql, sf_hi, sf_lo);
                    const size_t q_off = static_cast<size_t>(gt) * (N >> 1) +
                                         static_cast<size_t>(col128_glb >> 1) + static_cast<size_t>(sub8) * 8u;
                    *reinterpret_cast<uint2*>(epilogue.out_q_hi + q_off) = qh;
                    if (emit_2term) {
                        *reinterpret_cast<uint2*>(epilogue.out_q_lo + q_off) = ql;
                    }
                }
                const uint32_t hi_u = static_cast<uint32_t>(sf_hi);
                const uint32_t h01  = hi_u | (__shfl_xor_sync(0xffffffffu, hi_u, 1) << 8);
                const uint32_t h03  = h01  | (__shfl_xor_sync(0xffffffffu, h01,  2) << 16);
                const uint32_t h47  = __shfl_xor_sync(0xffffffffu, h03, 4);
                const uint32_t lo_u = static_cast<uint32_t>(sf_lo);
                const uint32_t l01  = lo_u | (__shfl_xor_sync(0xffffffffu, lo_u, 1) << 8);
                const uint32_t l03  = l01  | (__shfl_xor_sync(0xffffffffu, l01,  2) << 16);
                const uint32_t l47  = __shfl_xor_sync(0xffffffffu, l03, 4);
                if (gt < M && sub8 == 0u) {
                    if (epilogue.out_sf_rm != nullptr) {
                        const size_t s_off = static_cast<size_t>(gt) * (N >> 4) + (col128_glb >> 4);
                        *reinterpret_cast<uint2*>(epilogue.out_sf_rm + s_off) = make_uint2(h03, h47);
                    }
                    if (epilogue.out_sf_2t_T != nullptr) {
                        const uint32_t n128 = col128_glb >> 7;
                        epilogue.out_sf_2t_T[static_cast<size_t>(n128) * M + gt] = make_uint4(h03, h47, l03, l47);
                    }
                }
            }
        }
    }

    /* Last-CTA zero-extra-barrier L2 discard of consumed 2-term activation slice. */
    if (sm.s_is_last && X_qh_disc != nullptr && X_ql_disc != nullptr &&
        (((reinterpret_cast<uintptr_t>(X_qh_disc) | reinterpret_cast<uintptr_t>(X_ql_disc)) & 127u) == 0u) &&
        bm0 < M) {
        const uint32_t rows    = (M - bm0 < 128u) ? (M - bm0) : 128u;
        const size_t   k_half  = static_cast<size_t>(K >> 1);
        const uint32_t n_lines = static_cast<uint32_t>((static_cast<size_t>(rows) * k_half) >> 7);
        const uint8_t* hb      = X_qh_disc + static_cast<size_t>(bm0) * k_half;
        const uint8_t* lb      = X_ql_disc + static_cast<size_t>(bm0) * k_half;
        #pragma unroll 4
        for (uint32_t li = tid; li < n_lines; li += kThreads) {
            l2_discard_128b(hb + static_cast<size_t>(li) * 128u);
            l2_discard_128b(lb + static_cast<size_t>(li) * 128u);
        }
    }
#else
    (void)tmapW; (void)tmapXh; (void)tmapXl; (void)W_sf_T; (void)X_sf_2t_T;
    (void)X_scale2; (void)W_row_scale; (void)epilogue; (void)M; (void)N; (void)K;
    (void)alpha_scale; (void)pdl_flags; (void)X_qh_disc; (void)X_ql_disc; (void)d_bm_done; (void)allow_h1;
#endif
}

/* ============================================================================
 * 6B. Opt-In 1-Term NVFP4 OMMA.SF.16864 Early-TMA Dense Prefill GEMM
 *     Halves OMMA TC FLOPs, activation TMA loads, and activation SMEM/scale BW
 *     with ZERO weight re-packing! (Safe for interior Qwen4 layers L8..L31.)
 * ============================================================================ */

template <uint32_t BN>
struct DenseTma1TermSmemTraits;

template <>
struct DenseTma1TermSmemTraits<128u> {
    static constexpr uint32_t kThreads    = 128u;
    static constexpr uint32_t kMinBlocks  = 2u;
    static constexpr uint32_t kOutStride  = 136u;
    static constexpr uint32_t kSmemBytes  = 36864u; /* 2 CTAs/SM on GB10 (73.7 KiB <= 99 KiB) */
    static constexpr uint32_t kTxBytes    = 16384u; /* 2 * 8192 B (W + X_hi only) */
};

template <>
struct DenseTma1TermSmemTraits<256u> {
    static constexpr uint32_t kThreads    = 256u;
    static constexpr uint32_t kMinBlocks  = 1u;
    static constexpr uint32_t kOutStride  = 264u;
    static constexpr uint32_t kSmemBytes  = 70656u; /* 1 CTA/SM, halves X traffic for wide N */
    static constexpr uint32_t kTxBytes    = 24576u; /* 16384 B W + 8192 B X_hi */
};

template <uint32_t BN, typename Epilogue, bool ST_CS>
__global__ void __launch_bounds__(DenseTma1TermSmemTraits<BN>::kThreads, DenseTma1TermSmemTraits<BN>::kMinBlocks)
k_nvfp4_dense_omma_tma_1term(
    const __grid_constant__ CUtensorMap tmapW,
    const __grid_constant__ CUtensorMap tmapXh,
    const uint2* __restrict__ W_sf_T,
    const uint2* __restrict__ X_sf_1t_T,
    const float* __restrict__ X_scale2,
    const float* __restrict__ W_row_scale,
    Epilogue epilogue,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    float alpha_scale,
    uint32_t pdl_flags = 0u,
    const uint8_t* __restrict__ X_qh_disc = nullptr,
    uint32_t* __restrict__ d_bm_done = nullptr,
    uint32_t allow_h1 = 1u)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    static_assert(BN == 128u || BN == 256u, "BN must be 128 or 256");
    constexpr uint32_t kThreads   = DenseTma1TermSmemTraits<BN>::kThreads;
    constexpr uint32_t kOutStride = DenseTma1TermSmemTraits<BN>::kOutStride;
    constexpr uint32_t kTxBytes   = DenseTma1TermSmemTraits<BN>::kTxBytes;
    constexpr uint32_t kWBytes    = (BN == 256u) ? 16384u : 8192u;
    constexpr uint32_t kXBytes    = 8192u;

    uint32_t bn_idx, bm_idx;
    dense_cta_swizzle_tma(N, M, K, bn_idx, bm_idx);

    const uint32_t bn0  = bn_idx * BN;
    const uint32_t bm0  = bm_idx * 128u;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t wn   = warp >> 1;
    const uint32_t wm   = warp & 1u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    extern __shared__ __align__(1024) uint8_t dsm[];
    struct Sm {
        union {
            struct {
                alignas(128) uint4 s_xh[2][128][4];
                alignas(128) uint4 s_w[2][BN][4];
            } p;
            struct {
                alignas(128) __nv_bfloat16 s_out[128][kOutStride];
                alignas(16)  float         s_xs2[128];
                alignas(16)  float         s_rsc[BN];
            } e;
        } u;
        uint64_t mb[2];
        uint64_t mb_early;
        uint32_t s_is_last;
    };
    static_assert(sizeof(Sm) <= DenseTma1TermSmemTraits<BN>::kSmemBytes, "Dense 1-term TMA SMEM exceeds budget");
    Sm& sm = *reinterpret_cast<Sm*>(dsm);

    const uint32_t n_k128 = K >> 7;
    const bool     use_h1 = (allow_h1 != 0u) && (N >= 3072u && M >= 2048u && K <= 4096u);
    const uint64_t h_ef   = (tid == 0u && use_h1) ? l2_evict_first_policy() : 0ull;
    const uint64_t h_el   = (tid == 0u && use_h1) ? l2_evict_last_policy()  : 0ull;

    if (tid == 0u) {
        mbar_init(&sm.mb[0], 1u);
        mbar_init(&sm.mb[1], 1u);
        mbar_init(&sm.mb_early, 1u);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();

    if (n_k128 > 0u && tid == 0u) {
        mbar_expect_tx(&sm.mb_early, kWBytes);
        if (use_h1) {
            tma_load_2d_hint(&sm.u.p.s_w[0][0][0], &tmapW, &sm.mb_early, 0, static_cast<int32_t>(bn0), h_ef);
            if constexpr (BN == 256u) {
                tma_load_2d_hint(&sm.u.p.s_w[0][128][0], &tmapW, &sm.mb_early, 0, static_cast<int32_t>(bn0 + 128u), h_ef);
            }
        } else {
            tma_load_2d(&sm.u.p.s_w[0][0][0], &tmapW, &sm.mb_early, 0, static_cast<int32_t>(bn0));
            if constexpr (BN == 256u) {
                tma_load_2d(&sm.u.p.s_w[0][128][0], &tmapW, &sm.mb_early, 0, static_cast<int32_t>(bn0 + 128u));
            }
        }
    }

    pdl_wait_flags(pdl_flags);

    auto issue = [&](uint32_t st, uint32_t k128) {
        if (tid == 0u) {
            mbar_expect_tx(&sm.mb[st], kTxBytes);
            const int32_t kc = static_cast<int32_t>(k128 << 6);
            if (use_h1) {
                tma_load_2d_hint(&sm.u.p.s_xh[st][0][0], &tmapXh, &sm.mb[st], kc, static_cast<int32_t>(bm0), h_el);
                tma_load_2d_hint(&sm.u.p.s_w[st][0][0],  &tmapW,  &sm.mb[st], kc, static_cast<int32_t>(bn0), h_ef);
                if constexpr (BN == 256u) {
                    tma_load_2d_hint(&sm.u.p.s_w[st][128][0], &tmapW, &sm.mb[st], kc, static_cast<int32_t>(bn0 + 128u), h_ef);
                }
            } else {
                tma_load_2d(&sm.u.p.s_xh[st][0][0], &tmapXh, &sm.mb[st], kc, static_cast<int32_t>(bm0));
                tma_load_2d(&sm.u.p.s_w[st][0][0],  &tmapW,  &sm.mb[st], kc, static_cast<int32_t>(bn0));
                if constexpr (BN == 256u) {
                    tma_load_2d(&sm.u.p.s_w[st][128][0], &tmapW, &sm.mb[st], kc, static_cast<int32_t>(bn0 + 128u));
                }
            }
        }
    };
    if (n_k128 > 0u && tid == 0u) {
        mbar_expect_tx(&sm.mb[0], kXBytes);
        if (use_h1) {
            tma_load_2d_hint(&sm.u.p.s_xh[0][0][0], &tmapXh, &sm.mb[0], 0, static_cast<int32_t>(bm0), h_el);
        } else {
            tma_load_2d(&sm.u.p.s_xh[0][0][0], &tmapXh, &sm.mb[0], 0, static_cast<int32_t>(bm0));
        }
    }

    float d0[4][8], d1[4][8], d2[4][8], d3[4][8];
    #pragma unroll
    for (int im = 0; im < 4; ++im) {
        #pragma unroll
        for (int in = 0; in < 8; ++in) {
            d0[im][in] = 0.0f; d1[im][in] = 0.0f; d2[im][in] = 0.0f; d3[im][in] = 0.0f;
        }
    }

    const bool     wm_active     = (bm0 + wm * 64u < M);
    const uint32_t ldm_tok_local = (lane & 7u) + ((lane >> 4) * 8u);
    const uint32_t ldm_c4_half   = (lane >> 3) & 1u;
    const uint32_t ldm_w_row0    = wn * 64u + (lane & 15u);
    const uint32_t ldm_w_c4_off  = (lane >> 4) & 1u;
    const uint32_t r0            = bn0 + wn * 64u + g + ((t & 1u) ? 8u : 0u);
    const bool     vt            = (t < 2u);
    const uint32_t t0            = bm0 + wm * 64u + t * 8u + g;
    const uint32_t t1            = t0 + 32u;
    const uint32_t x0            = wm * 64u + ldm_tok_local;

    uint2 sfa0 = (n_k128 > 0u && vt && r0 < N)       ? pdl_ld_u2(&W_sf_T[r0])       : make_uint2(0u, 0u);
    uint2 sfa1 = (n_k128 > 0u && vt && r0 + 16u < N) ? pdl_ld_u2(&W_sf_T[r0 + 16u]) : make_uint2(0u, 0u);
    uint2 sfa2 = (n_k128 > 0u && vt && r0 + 32u < N) ? pdl_ld_u2(&W_sf_T[r0 + 32u]) : make_uint2(0u, 0u);
    uint2 sfa3 = (n_k128 > 0u && vt && r0 + 48u < N) ? pdl_ld_u2(&W_sf_T[r0 + 48u]) : make_uint2(0u, 0u);
    uint2 sfb0 = (n_k128 > 0u && t0 < M)             ? pdl_ld_u2(&X_sf_1t_T[t0])    : make_uint2(0u, 0u);
    uint2 sfb1 = (n_k128 > 0u && t1 < M)             ? pdl_ld_u2(&X_sf_1t_T[t1])    : make_uint2(0u, 0u);

    uint32_t ph_mask = 0u;
    for (uint32_t k128 = 0u; k128 < n_k128; ++k128) {
        const uint32_t st  = k128 & 1u;
        const uint32_t st1 = st ^ 1u;
        if (k128 + 1u < n_k128) issue(st1, k128 + 1u);
        if (k128 == 0u) mbar_wait(&sm.mb_early, 0u);
        mbar_wait(&sm.mb[st], (ph_mask >> st) & 1u);
        ph_mask ^= (1u << st);

        uint32_t a0[4], a1[4], a2[4], a3[4];
        uint32_t bh0 = 0u, bh1 = 0u, bh2 = 0u, bh3 = 0u;
        if (wm_active) {
            dense_compute_ks0_1term<BN>(
                d0, d1, d2, d3, a0, a1, a2, a3, bh0, bh1, bh2, bh3,
                sm.u.p.s_w[st], sm.u.p.s_xh[st],
                ldm_w_row0, ldm_w_c4_off, x0, ldm_c4_half,
                sfa0.x, sfa1.x, sfa2.x, sfa3.x,
                sfb0.x, sfb1.x);
        }

        const bool   has_n = (k128 + 1u < n_k128);
        const size_t nk    = static_cast<size_t>(k128 + 1u);
        const uint2  n_a0  = (has_n && vt && r0 < N)       ? pdl_ld_u2(&W_sf_T[nk * N + r0])       : make_uint2(0u, 0u);
        const uint2  n_a1  = (has_n && vt && r0 + 16u < N) ? pdl_ld_u2(&W_sf_T[nk * N + r0 + 16u]) : make_uint2(0u, 0u);
        const uint2  n_a2  = (has_n && vt && r0 + 32u < N) ? pdl_ld_u2(&W_sf_T[nk * N + r0 + 32u]) : make_uint2(0u, 0u);
        const uint2  n_a3  = (has_n && vt && r0 + 48u < N) ? pdl_ld_u2(&W_sf_T[nk * N + r0 + 48u]) : make_uint2(0u, 0u);
        const uint2  n_b0  = (has_n && t0 < M)             ? pdl_ld_u2(&X_sf_1t_T[nk * M + t0])    : make_uint2(0u, 0u);
        const uint2  n_b1  = (has_n && t1 < M)             ? pdl_ld_u2(&X_sf_1t_T[nk * M + t1])    : make_uint2(0u, 0u);

        if (wm_active) {
            dense_compute_ks1_1term(
                d0, d1, d2, d3, a0, a1, a2, a3, bh0, bh1, bh2, bh3,
                sm.u.p.s_xh[st],
                x0, ldm_c4_half,
                sfa0.y, sfa1.y, sfa2.y, sfa3.y,
                sfb0.y, sfb1.y);
        }
        __syncthreads();
        sfa0 = n_a0; sfa1 = n_a1; sfa2 = n_a2; sfa3 = n_a3;
        sfb0 = n_b0; sfb1 = n_b1;
    }

    if (tid < 128u) {
        sm.u.e.s_xs2[tid] = (bm0 + tid < M) ? (pdl_load_dep_f32(&X_scale2[bm0 + tid]) * alpha_scale) : 0.0f;
    }
    for (uint32_t i = tid; i < BN; i += kThreads) {
        sm.u.e.s_rsc[i] = (W_row_scale != nullptr && bn0 + i < N) ? W_row_scale[bn0 + i] : 1.0f;
    }
    if (tid == 0u) {
        sm.s_is_last = (d_bm_done != nullptr &&
                        atom_global_acq_rel_add_u32(&d_bm_done[bm_idx], 1u) == (gridDim.x - 1u)) ? 1u : 0u;
    }

    if constexpr (Epilogue::kReadsY) {
        const __nv_bfloat16* src_y = (epilogue.residual != nullptr) ? epilogue.residual : epilogue.Y;
        const uint64_t y_ef_pol    = ST_CS ? l2_evict_first_policy() : 0ull;
        constexpr uint32_t kColsU4 = BN >> 3;
        constexpr uint32_t kTotU4  = 128u * kColsU4;
        for (uint32_t idx = tid; idx < kTotU4; idx += kThreads) {
            const uint32_t tok = idx / kColsU4;
            const uint32_t c8  = idx - tok * kColsU4;
            const uint32_t gt  = bm0 + tok;
            const uint32_t gn  = bn0 + c8 * 8u;
            uint4 zv = make_uint4(0u, 0u, 0u, 0u);
            if (gt < M) {
                if (((N & 7u) == 0u) && (gn + 8u <= N)) {
                    const uint4* ysrc = reinterpret_cast<const uint4*>(src_y + static_cast<size_t>(gt) * N + gn);
                    zv = ST_CS ? ld_evict_first_u4(ysrc, y_ef_pol) : *ysrc;
                    *reinterpret_cast<uint4*>(&sm.u.e.s_out[tok][c8 * 8u]) = zv;
                } else if (gn < N) {
                    #pragma unroll 1
                    for (uint32_t j = 0u; j < 8u && gn + j < N; ++j) {
                        sm.u.e.s_out[tok][c8 * 8u + j] = src_y[static_cast<size_t>(gt) * N + gn + j];
                    }
                }
            }
        }
    }
    __syncthreads();

    if (wm_active) {
        #pragma unroll
        for (uint32_t im = 0u; im < 4u; ++im) {
            const uint32_t rr0 = wn * 64u + im * 16u + g;
            const uint32_t rr1 = rr0 + 8u;
            const uint32_t gr0 = bn0 + rr0;
            const uint32_t gr1 = bn0 + rr1;
            const float rs0    = sm.u.e.s_rsc[rr0];
            const float rs1    = sm.u.e.s_rsc[rr1];
            #pragma unroll
            for (uint32_t in = 0u; in < 8u; ++in) {
                const uint32_t ta = wm * 64u + in * 8u + t * 2u;
                const uint32_t tb = ta + 1u;
                const float sa    = sm.u.e.s_xs2[ta];
                const float sb    = sm.u.e.s_xs2[tb];
                float v0 = d0[im][in] * (sa * rs0);
                float v1 = d1[im][in] * (sb * rs0);
                float v2 = d2[im][in] * (sa * rs1);
                float v3 = d3[im][in] * (sb * rs1);
                if constexpr (Epilogue::kReadsY) {
                    const uint32_t gta = bm0 + ta;
                    const uint32_t gtb = bm0 + tb;
                    if (gta < M) {
                        if (gr0 < N) v0 += __bfloat162float(sm.u.e.s_out[ta][rr0]);
                        if (gr1 < N) v2 += __bfloat162float(sm.u.e.s_out[ta][rr1]);
                    }
                    if (gtb < M) {
                        if (gr0 < N) v1 += __bfloat162float(sm.u.e.s_out[tb][rr0]);
                        if (gr1 < N) v3 += __bfloat162float(sm.u.e.s_out[tb][rr1]);
                    }
                }
                sm.u.e.s_out[ta][rr0] = __float2bfloat16_rn(v0);
                sm.u.e.s_out[ta][rr1] = __float2bfloat16_rn(v2);
                sm.u.e.s_out[tb][rr0] = __float2bfloat16_rn(v1);
                sm.u.e.s_out[tb][rr1] = __float2bfloat16_rn(v3);
            }
        }
    }
    __syncthreads();

    if constexpr (!Epilogue::kDirectNvfp4) {
        constexpr uint32_t kColsU4 = BN >> 3;
        constexpr uint32_t kTotU4  = 128u * kColsU4;
        for (uint32_t idx = tid; idx < kTotU4; idx += kThreads) {
            const uint32_t tok = idx / kColsU4;
            const uint32_t c8  = idx - tok * kColsU4;
            const uint32_t gt  = bm0 + tok;
            const uint32_t gn  = bn0 + c8 * 8u;
            if (gt < M) {
                if (((N & 7u) == 0u) && (gn + 8u <= N)) {
                    const uint4 v = *reinterpret_cast<const uint4*>(&sm.u.e.s_out[tok][c8 * 8u]);
                    if constexpr (ST_CS) {
                        st_cs_u4(epilogue.Y + static_cast<size_t>(gt) * N + gn, v);
                    } else {
                        *reinterpret_cast<uint4*>(epilogue.Y + static_cast<size_t>(gt) * N + gn) = v;
                    }
                } else if (gn < N) {
                    #pragma unroll 1
                    for (uint32_t j = 0u; j < 8u && gn + j < N; ++j) {
                        epilogue.Y[static_cast<size_t>(gt) * N + gn + j] = sm.u.e.s_out[tok][c8 * 8u + j];
                    }
                }
            }
        }
    } else {
        const float out_s2     = (epilogue.out_scale2 > 0.0f) ? epilogue.out_scale2 : 1.0f;
        const float inv_6s2    = fast_rcp_f32(6.0f * out_s2);
        const bool  emit_2term = (epilogue.out_q_lo != nullptr);
        const uint32_t sub8    = tid & 7u;
        constexpr uint32_t kSlabs128 = BN >> 7;
        constexpr uint32_t kToksPerStep = kThreads >> 3;
        #pragma unroll
        for (uint32_t sl = 0u; sl < kSlabs128; ++sl) {
            const uint32_t col128_loc = sl * 128u;
            const uint32_t col128_glb = bn0 + col128_loc;
            if (col128_glb >= N) break;
            for (uint32_t tok_base = 0u; tok_base < 128u; tok_base += kToksPerStep) {
                const uint32_t tok = tok_base + (tid >> 3);
                const uint32_t gt  = bm0 + tok;
                uint8_t sf_hi = 0u, sf_lo = 0u;
                if (gt < M) {
                    const uint4* src = reinterpret_cast<const uint4*>(&sm.u.e.s_out[tok][col128_loc + sub8 * 16u]);
                    const uint4 u0 = src[0];
                    const uint4 u1 = src[1];
                    const uint32_t m0 = bf16x2_max(bf16x2_absmax(u0.x, u0.y), bf16x2_absmax(u0.z, u0.w));
                    const uint32_t m1 = bf16x2_max(bf16x2_absmax(u1.x, u1.y), bf16x2_absmax(u1.z, u1.w));
                    const uint32_t mm = bf16x2_max(m0, m1);
                    const float bmax  = fmaxf(bf16x2_lo_f32(mm), bf16x2_hi_f32(mm));
                    if (emit_2term) {
                        uint2 qh, ql;
                        quant_block16_2term_bf16(u0, u1, bmax, out_s2, inv_6s2, qh, ql, sf_hi, sf_lo);
                        const size_t q_off = static_cast<size_t>(gt) * (N >> 1) +
                                             static_cast<size_t>(col128_glb >> 1) + static_cast<size_t>(sub8) * 8u;
                        *reinterpret_cast<uint2*>(epilogue.out_q_hi + q_off) = qh;
                        *reinterpret_cast<uint2*>(epilogue.out_q_lo + q_off) = ql;
                    } else {
                        uint2 qh;
                        quant_block16_1term_bf16(u0, u1, bmax, out_s2, inv_6s2, qh, sf_hi);
                        const size_t q_off = static_cast<size_t>(gt) * (N >> 1) +
                                             static_cast<size_t>(col128_glb >> 1) + static_cast<size_t>(sub8) * 8u;
                        *reinterpret_cast<uint2*>(epilogue.out_q_hi + q_off) = qh;
                    }
                }
                const uint32_t hi_u = static_cast<uint32_t>(sf_hi);
                const uint32_t h01  = hi_u | (__shfl_xor_sync(0xffffffffu, hi_u, 1) << 8);
                const uint32_t h03  = h01  | (__shfl_xor_sync(0xffffffffu, h01,  2) << 16);
                const uint32_t h47  = __shfl_xor_sync(0xffffffffu, h03, 4);
                const uint32_t lo_u = static_cast<uint32_t>(sf_lo);
                const uint32_t l01  = lo_u | (__shfl_xor_sync(0xffffffffu, lo_u, 1) << 8);
                const uint32_t l03  = l01  | (__shfl_xor_sync(0xffffffffu, l01,  2) << 16);
                const uint32_t l47  = __shfl_xor_sync(0xffffffffu, l03, 4);
                if (gt < M && sub8 == 0u) {
                    if (epilogue.out_sf_rm != nullptr) {
                        const size_t s_off = static_cast<size_t>(gt) * (N >> 4) + (col128_glb >> 4);
                        *reinterpret_cast<uint2*>(epilogue.out_sf_rm + s_off) = make_uint2(h03, h47);
                    }
                    if (epilogue.out_sf_2t_T != nullptr) {
                        const uint32_t n128 = col128_glb >> 7;
                        epilogue.out_sf_2t_T[static_cast<size_t>(n128) * M + gt] = make_uint4(h03, h47, l03, l47);
                    }
                }
            }
        }
    }

    if (sm.s_is_last && X_qh_disc != nullptr &&
        ((reinterpret_cast<uintptr_t>(X_qh_disc) & 127u) == 0u) && bm0 < M) {
        const uint32_t rows    = (M - bm0 < 128u) ? (M - bm0) : 128u;
        const size_t   k_half  = static_cast<size_t>(K >> 1);
        const uint32_t n_lines = static_cast<uint32_t>((static_cast<size_t>(rows) * k_half) >> 7);
        const uint8_t* hb      = X_qh_disc + static_cast<size_t>(bm0) * k_half;
        #pragma unroll 4
        for (uint32_t li = tid; li < n_lines; li += kThreads) {
            l2_discard_128b(hb + static_cast<size_t>(li) * 128u);
        }
    }
#else
    (void)tmapW; (void)tmapXh; (void)W_sf_T; (void)X_sf_1t_T;
    (void)X_scale2; (void)W_row_scale; (void)epilogue; (void)M; (void)N; (void)K;
    (void)alpha_scale; (void)pdl_flags; (void)X_qh_disc; (void)d_bm_done; (void)allow_h1;
#endif
}

/* ============================================================================
 * 7. Grouped NVFP4 MoE Prefill Kernels (Early-TMA + Quant-Once + Fused Mid 2-Term)
 * ============================================================================ */

/* Single-CTA (512 threads) parallel histogram + exclusive prefix sum + tile builder + scatter. */
template <uint32_t BM>
__global__ void __launch_bounds__(512) k_moe_build_and_scatter(
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    MoeTileMeta* __restrict__ d_tiles,
    uint32_t* __restrict__ d_num_tiles,
    int32_t* __restrict__ d_sorted_tok,
    float* __restrict__ d_sorted_w,
    uint32_t P,
    uint32_t top_k,
    uint32_t E,
    uint32_t pdl_flags = 0u,
    bool sort_desc = false)
{
    /* Disjoint from quant_x: signal immediately so quant_x runs on the other 47 SMs! */
    pdl_signal_flags(pdl_flags);

    __shared__ uint32_t s_counts[kMoeMaxExperts];
    __shared__ uint32_t s_write_pos[kMoeMaxExperts];
    __shared__ uint32_t s_key[kMoeMaxExperts];
    __shared__ uint32_t s_warp_c[16];
    __shared__ uint32_t s_warp_nt[16];

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    s_counts[tid] = 0u;
    __syncthreads();

    const bool vec4 = (((reinterpret_cast<uintptr_t>(topk_ids) | reinterpret_cast<uintptr_t>(topk_weights)) & 15u) == 0u);
    const uint32_t P4 = vec4 ? (P & ~3u) : 0u;
    if (P4 > 0u) {
        const int4* ids4 = reinterpret_cast<const int4*>(topk_ids);
        for (uint32_t p4 = tid; p4 < (P4 >> 2); p4 += 512u) {
            const int4 v = ids4[p4];
            if (static_cast<uint32_t>(v.x) < E) atomicAdd(&s_counts[static_cast<uint32_t>(v.x)], 1u);
            if (static_cast<uint32_t>(v.y) < E) atomicAdd(&s_counts[static_cast<uint32_t>(v.y)], 1u);
            if (static_cast<uint32_t>(v.z) < E) atomicAdd(&s_counts[static_cast<uint32_t>(v.z)], 1u);
            if (static_cast<uint32_t>(v.w) < E) atomicAdd(&s_counts[static_cast<uint32_t>(v.w)], 1u);
        }
    }
    for (uint32_t p = P4 + tid; p < P; p += 512u) {
        const uint32_t e = static_cast<uint32_t>(topk_ids[p]);
        if (e < E) atomicAdd(&s_counts[e], 1u);
    }
    __syncthreads();

    uint32_t orig_e = tid;
    if (sort_desc) {
        /* Pack (count << 10) | (512 + (511 - e)) so all valid e < E sort strictly before padded slots (0u)
         * and descending by count with deterministic ascending-expert tie-break; experts stay contiguous! */
        s_key[tid] = (tid < E) ? ((s_counts[tid] << 10) | (512u + (511u - tid))) : 0u;
        __syncthreads();
        for (uint32_t k = 2u; k <= kMoeMaxExperts; k <<= 1) {
            for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
                const uint32_t ixj = tid ^ j;
                if (ixj > tid) {
                    const uint32_t a = s_key[tid];
                    const uint32_t b = s_key[ixj];
                    const bool desc_dir = ((tid & k) == 0u);
                    if (desc_dir ? (a < b) : (a > b)) {
                        s_key[tid] = b;
                        s_key[ixj] = a;
                    }
                }
                __syncthreads();
            }
        }
        if (tid < E) orig_e = 511u - (s_key[tid] & 511u);
    }

    const uint32_t c  = (tid < E) ? s_counts[orig_e] : 0u;
    const uint32_t nt = (c + BM - 1u) / BM;
    uint32_t wc = c, wnt = nt;
    #pragma unroll
    for (uint32_t off = 1u; off < 32u; off <<= 1) {
        const uint32_t pc  = __shfl_up_sync(0xffffffffu, wc,  off);
        const uint32_t pnt = __shfl_up_sync(0xffffffffu, wnt, off);
        if (lane >= off) { wc += pc; wnt += pnt; }
    }
    if (lane == 31u) {
        s_warp_c[warp]  = wc;
        s_warp_nt[warp] = wnt;
    }
    __syncthreads();

    if (warp == 0u) {
        uint32_t bc  = (lane < 16u) ? s_warp_c[lane]  : 0u;
        uint32_t bnt = (lane < 16u) ? s_warp_nt[lane] : 0u;
        const uint32_t b0c = bc, b0nt = bnt;
        #pragma unroll
        for (uint32_t off = 1u; off < 16u; off <<= 1) {
            const uint32_t pc  = __shfl_up_sync(0xffffffffu, bc,  off);
            const uint32_t pnt = __shfl_up_sync(0xffffffffu, bnt, off);
            if (lane >= off) { bc += pc; bnt += pnt; }
        }
        if (lane < 16u) {
            s_warp_c[lane]  = bc  - b0c;
            s_warp_nt[lane] = bnt - b0nt;
        }
    }
    __syncthreads();

    const uint32_t tok_off  = (wc  - c)  + s_warp_c[warp];
    const uint32_t tile_off = (wnt - nt) + s_warp_nt[warp];
    if (tid < E) {
        s_write_pos[orig_e] = tok_off;
        if (c > 0u) {
            uint32_t t_idx = tile_off;
            for (uint32_t off = 0u; off < c; off += BM) {
                const uint32_t cnt = (c - off < BM) ? (c - off) : BM;
                MoeTileMeta tm{};
                tm.expert    = static_cast<uint16_t>(orig_e | ((off + BM >= c) ? 0x8000u : 0u));
                tm.tok_cnt   = static_cast<uint16_t>(cnt);
                tm.tok_start = tok_off + off;
                tm.done_cnt  = 0u;
                tm._pad      = 0u;
                d_tiles[t_idx++] = tm;
            }
        }
    }
    if (tid == 511u) {
        d_num_tiles[0] = tile_off + nt;
        d_num_tiles[1] = 0u;
    }
    __syncthreads();

    const bool topk_is_8 = (top_k == 8u);
    auto emit_one = [&](uint32_t mk, uint32_t e, float w) __attribute__((always_inline)) {
        if (e < E) {
            const uint32_t pos = atomicAdd(&s_write_pos[e], 1u);
            d_sorted_tok[pos] = topk_is_8 ? static_cast<int32_t>(mk >> 3) : static_cast<int32_t>(mk / top_k);
            d_sorted_w[pos]   = w;
        }
    };
    if (P4 > 0u) {
        const int4*   ids4 = reinterpret_cast<const int4*>(topk_ids);
        const float4* wts4 = reinterpret_cast<const float4*>(topk_weights);
        for (uint32_t p4 = tid; p4 < (P4 >> 2); p4 += 512u) {
            const int4   ev  = ids4[p4];
            const float4 wv  = wts4[p4];
            const uint32_t mk0 = p4 << 2;
            emit_one(mk0 + 0u, static_cast<uint32_t>(ev.x), wv.x);
            emit_one(mk0 + 1u, static_cast<uint32_t>(ev.y), wv.y);
            emit_one(mk0 + 2u, static_cast<uint32_t>(ev.z), wv.z);
            emit_one(mk0 + 3u, static_cast<uint32_t>(ev.w), wv.w);
        }
    }
    for (uint32_t mk = P4 + tid; mk < P; mk += 512u) {
        emit_one(mk, static_cast<uint32_t>(topk_ids[mk]), topk_weights[mk]);
    }
}

__device__ __forceinline__ void moe_load_tile_meta(
    const MoeTileMeta* p, uint32_t& e, bool& evict_w, uint32_t& batch, uint32_t& tok_start)
{
    const uint32_t* u = reinterpret_cast<const uint32_t*>(p);
    uint32_t w0, w1;
    asm volatile("ld.global.u32 %0, [%1];" : "=r"(w0) : "l"(u) : "memory");
    asm volatile("ld.global.u32 %0, [%1];" : "=r"(w1) : "l"(u + 1) : "memory");
    e         = w0 & 0x7fffu;
    evict_w   = ((w0 & 0x8000u) != 0u);
    batch     = w0 >> 16;
    tok_start = w1;
}

template <WeightScaleLayout ScaleLayout>
__device__ __forceinline__ uint2 moe_load_wsf_k128(
    const uint8_t* w_sb, uint32_t row, uint32_t k128, uint32_t n_k128, uint64_t J)
{
    if constexpr (ScaleLayout == WeightScaleLayout::LinearRowMajor) {
        const uint8_t* p = w_sb + (static_cast<size_t>(row) * n_k128 + k128) * 8u;
        if ((reinterpret_cast<uintptr_t>(p) & 7u) == 0u) {
            return ld_nc_u2(p);
        }
        uint2 v;
        v.x = static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
              (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
        v.y = static_cast<uint32_t>(p[4]) | (static_cast<uint32_t>(p[5]) << 8) |
              (static_cast<uint32_t>(p[6]) << 16) | (static_cast<uint32_t>(p[7]) << 24);
        return v;
    } else {
        const uint64_t j0 = static_cast<uint64_t>(k128) << 3;
        return make_uint2(
            ld_nc_u32(w_sb + swizzled_128x4_scale_offset(row, j0, J)),
            ld_nc_u32(w_sb + swizzled_128x4_scale_offset(row, j0 + 4ull, J)));
    }
}

/* Stage 2: Native SM121 Early-TMA 2-Term NVFP4 MoE Gate+Up+Activation -> Fused 2-Term NVFP4 Mid.
 * - BM = 64 or 128 tokens/tile, BN_INTER = 64 intermediate channels (= 128 weight rows), BK = 128.
 * - 256 threads/CTA (8 warps), ~37 KiB SMEM -> 2 CTAs/SM, STACK:0 LOCAL:0!
 * - Hardware 2D TMA loads W_gate / W_up / W_gate_up with Belady L2 policy; cp.async gathers L2-hot x_q_2t.
 * - Epilogue computes exact FP32 activation (SwiGLU / SoftcappedSwiGLU) and directly quantizes into
 *   tile-contiguous 2-term NVFP4 (mid_q_hi, mid_q_lo, mid_sf) so Stage 3 (Down) runs pure Hardware TMA! */
static constexpr uint32_t kMoeGateUpSmemBytes = 37888u; /* 37 KiB -> 2 CTAs/SM */

template <uint32_t BM, MoeGateUpLayout WLayout, WeightScaleLayout ScaleLayout, typename ActivationFn, bool ONE_TERM = false>
__global__ void __launch_bounds__(256, 2) k_moe_nvfp4_2term_gate_up_tma(
    const __grid_constant__ CUtensorMap tmapW0,
    const __grid_constant__ CUtensorMap tmapW1,
    const uint8_t* __restrict__ x_q_2t,
    const uint4* __restrict__ x_sf_2t,
    const float* __restrict__ x_scale2,
    const uint8_t* __restrict__ w_gate_scale,
    const uint8_t* __restrict__ w_up_scale,
    const float* __restrict__ w_gate_sc,
    const float* __restrict__ w_up_sc,
    MoeTileMeta* __restrict__ d_tiles,
    uint32_t* __restrict__ d_num_tiles,
    const int32_t* __restrict__ d_sorted_tok,
    uint8_t* __restrict__ mid_q_hi,
    uint8_t* __restrict__ mid_q_lo,
    uint2* __restrict__ mid_sf_u2,
    uint32_t H,
    uint32_t I,
    size_t gate_scale_exp_stride,
    size_t up_scale_exp_stride,
    float mid_scale2,
    uint32_t x_disc_lines,
    ActivationFn act_fn,
    uint32_t pdl_flags = 0u,
    uint32_t use_l2_hints = 1u,
    uint32_t one_term_mid = 0u,
    float adaptive_lo_thresh = 0.0f)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    static_assert(BM == 64u || BM == 128u, "BM must be 64 or 128");
    const uint32_t tid = threadIdx.x;
    extern __shared__ __align__(1024) uint8_t dsm[];
    using XsfT = typename std::conditional<ONE_TERM, uint2, uint4>::type;
    struct Sm {
        union {
            struct {
                alignas(128) uint4 s_w[2][128][4];                                /* 16,384 B (TMA SWIZZLE_64B) */
                alignas(128) uint4 s_xh[2][64][4];                                /*  8,192 B (XOR swiz_w64_u4) */
                alignas(128) uint4 s_xl[ONE_TERM ? 1 : 2][ONE_TERM ? 1 : 64][4];  /*  8,192 B (2-term) or 64 B (1-term) */
                alignas(16)  XsfT  s_xsf[2][64];                                  /*  2,048 B (2-term) or 1,024 B (1-term) */
            } p;
            alignas(128) float s_ep[BM][68];          /* 17,408 B (BM=64) or 34,816 B (BM=128) */
        } u;
        uint32_t s_toks[BM];
        float    s_xsc[BM];
        uint32_t s_gw_row0;
        uint32_t s_gw_row1;
        uint32_t s_tok_start;
        uint32_t s_num_tiles;
        uint32_t s_is_last;
        uint64_t s_w_pol;
        uint64_t mb[2];
    };
    static_assert(sizeof(Sm) <= kMoeGateUpSmemBytes, "MoE Gate+Up TMA SMEM exceeds budget");
    Sm& sm = *reinterpret_cast<Sm*>(dsm);

    if (tid == 0u) {
        mbar_init(&sm.mb[0], 1u);
        mbar_init(&sm.mb[1], 1u);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    pdl_wait_flags(pdl_flags);

    const uint32_t num_tiles = pdl_ld_u32(&d_num_tiles[0]);
    const uint32_t tile_id   = blockIdx.y;
    if (tile_id >= num_tiles) {
        /* Do NOT fire premature PREEXIT from idle tail CTAs before active Stage-2 work runs. */
        return;
    }

    uint32_t e, batch, tok_start_init;
    bool evict_w;
    moe_load_tile_meta(&d_tiles[tile_id], e, evict_w, batch, tok_start_init);

    const uint32_t warp   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t g      = lane >> 2;
    const uint32_t t      = lane & 3u;
    const uint32_t n_k128 = H >> 7;
    const uint64_t J_h    = static_cast<uint64_t>(H >> 4);
    const uint32_t col64  = blockIdx.x * 64u;

    if (tid == 0u) {
        if constexpr (WLayout == MoeGateUpLayout::Split) {
            sm.s_gw_row0 = e * I + col64;
            sm.s_gw_row1 = e * I + col64;
        } else if constexpr (WLayout == MoeGateUpLayout::FusedConcat) {
            sm.s_gw_row0 = e * (2u * I) + col64;
            sm.s_gw_row1 = e * (2u * I) + I + col64;
        } else {
            sm.s_gw_row0 = e * (2u * I) + col64 * 2u;
            sm.s_gw_row1 = 0u;
        }
        sm.s_tok_start = tok_start_init;
        sm.s_num_tiles = num_tiles;
        sm.s_w_pol     = (use_l2_hints != 0u) ? l2_policy_for_tile(evict_w) : 0ull;
    }
    __syncthreads();

    auto issue_w = [&](uint32_t st, uint32_t k128) {
        if (tid == 0u) {
            mbar_expect_tx(&sm.mb[st], 8192u);
            const int32_t kc = static_cast<int32_t>(k128 << 6);
            if (use_l2_hints != 0u) {
                if constexpr (WLayout == MoeGateUpLayout::Split) {
                    tma_load_2d_hint(&sm.u.p.s_w[st][0][0],  &tmapW0, &sm.mb[st], kc, static_cast<int32_t>(sm.s_gw_row0), sm.s_w_pol);
                    tma_load_2d_hint(&sm.u.p.s_w[st][64][0], &tmapW1, &sm.mb[st], kc, static_cast<int32_t>(sm.s_gw_row1), sm.s_w_pol);
                } else if constexpr (WLayout == MoeGateUpLayout::FusedConcat) {
                    tma_load_2d_hint(&sm.u.p.s_w[st][0][0],  &tmapW0, &sm.mb[st], kc, static_cast<int32_t>(sm.s_gw_row0), sm.s_w_pol);
                    tma_load_2d_hint(&sm.u.p.s_w[st][64][0], &tmapW0, &sm.mb[st], kc, static_cast<int32_t>(sm.s_gw_row1), sm.s_w_pol);
                } else {
                    tma_load_2d_hint(&sm.u.p.s_w[st][0][0],  &tmapW0, &sm.mb[st], kc, static_cast<int32_t>(sm.s_gw_row0), sm.s_w_pol);
                }
            } else {
                if constexpr (WLayout == MoeGateUpLayout::Split) {
                    tma_load_2d(&sm.u.p.s_w[st][0][0],  &tmapW0, &sm.mb[st], kc, static_cast<int32_t>(sm.s_gw_row0));
                    tma_load_2d(&sm.u.p.s_w[st][64][0], &tmapW1, &sm.mb[st], kc, static_cast<int32_t>(sm.s_gw_row1));
                } else if constexpr (WLayout == MoeGateUpLayout::FusedConcat) {
                    tma_load_2d(&sm.u.p.s_w[st][0][0],  &tmapW0, &sm.mb[st], kc, static_cast<int32_t>(sm.s_gw_row0));
                    tma_load_2d(&sm.u.p.s_w[st][64][0], &tmapW0, &sm.mb[st], kc, static_cast<int32_t>(sm.s_gw_row1));
                } else {
                    tma_load_2d(&sm.u.p.s_w[st][0][0],  &tmapW0, &sm.mb[st], kc, static_cast<int32_t>(sm.s_gw_row0));
                }
            }
        }
    };
    if (n_k128 > 0u) issue_w(0u, 0u);
    if (n_k128 > 1u) issue_w(1u, 1u);

    if (tid < BM) {
        if (tid < batch) {
            const uint32_t tok = pdl_ld_u32(reinterpret_cast<const uint32_t*>(&d_sorted_tok[tok_start_init + tid]));
            sm.s_toks[tid] = tok;
            sm.s_xsc[tid]  = pdl_load_dep_f32(&x_scale2[tok]);
        } else {
            sm.s_toks[tid] = 0u;
            sm.s_xsc[tid]  = 0.0f;
        }
    }
    __syncthreads();

    auto issue_x64 = [&](uint32_t xs, uint32_t k128, uint32_t tok_base) {
        if constexpr (ONE_TERM) {
            const uint32_t x_tloc = tid >> 2; /* 0..63 */
            const uint32_t x_c4   = tid & 3u; /* 0..3 */
            const uint32_t tl     = tok_base + x_tloc;
            const size_t   k_off  = static_cast<size_t>(k128) * 64u + static_cast<size_t>(x_c4) * 16u;
            void* d0 = static_cast<void*>(&sm.u.p.s_xh[xs][x_tloc][swiz_w64_u4(x_tloc, x_c4)]);
            cp_async_ca_16(d0, (tl < batch) ? (x_q_2t + static_cast<size_t>(sm.s_toks[tl]) * (H >> 1) + k_off) : x_q_2t,
                           (tl < batch) ? 16 : 0);
            if (tid < 64u) {
                const uint32_t tsf = tok_base + tid;
                const uint2* x_sf_1t = reinterpret_cast<const uint2*>(x_sf_2t);
                cp_async_ca_8(&sm.u.p.s_xsf[xs][tid],
                              (tsf < batch) ? (&x_sf_1t[static_cast<size_t>(sm.s_toks[tsf]) * n_k128 + k128]) : x_sf_1t,
                              (tsf < batch) ? 8 : 0);
            }
            cp_async_commit();
        } else {
            const uint32_t x_tloc  = tid >> 3; /* 0..31 */
            const uint32_t x_c16   = tid & 7u; /* 0..3 -> hi, 4..7 -> lo */
            const uint32_t x_c4    = x_c16 & 3u;
            const bool     x_is_lo = (x_c16 >= 4u);
            const uint32_t tl0     = tok_base + x_tloc;
            const uint32_t tl1     = tl0 + 32u;
            const size_t   k_off   = static_cast<size_t>(k128) * 128u + static_cast<size_t>(x_c16) * 16u;
            void* d0 = x_is_lo ? static_cast<void*>(&sm.u.p.s_xl[xs][x_tloc][swiz_w64_u4(x_tloc, x_c4)])
                               : static_cast<void*>(&sm.u.p.s_xh[xs][x_tloc][swiz_w64_u4(x_tloc, x_c4)]);
            void* d1 = x_is_lo ? static_cast<void*>(&sm.u.p.s_xl[xs][x_tloc + 32u][swiz_w64_u4(x_tloc + 32u, x_c4)])
                               : static_cast<void*>(&sm.u.p.s_xh[xs][x_tloc + 32u][swiz_w64_u4(x_tloc + 32u, x_c4)]);
            cp_async_ca_16(d0, (tl0 < batch) ? (x_q_2t + static_cast<size_t>(sm.s_toks[tl0]) * H + k_off) : x_q_2t,
                           (tl0 < batch) ? 16 : 0);
            cp_async_ca_16(d1, (tl1 < batch) ? (x_q_2t + static_cast<size_t>(sm.s_toks[tl1]) * H + k_off) : x_q_2t,
                           (tl1 < batch) ? 16 : 0);
            if (tid < 64u) {
                const uint32_t tsf = tok_base + tid;
                cp_async_ca_16(&sm.u.p.s_xsf[xs][tid],
                               (tsf < batch) ? (&x_sf_2t[static_cast<size_t>(sm.s_toks[tsf]) * n_k128 + k128]) : x_sf_2t,
                               (tsf < batch) ? 16 : 0);
            }
            cp_async_commit();
        }
    };

    constexpr uint32_t kNumNs = BM >> 4; /* 4 (BM=64) or 8 (BM=128) tokens/8 per warp */
    float d0[2][kNumNs], d1[2][kNumNs], d2[2][kNumNs], d3[2][kNumNs];
    #pragma unroll
    for (int im = 0; im < 2; ++im) {
        #pragma unroll
        for (uint32_t ns = 0u; ns < kNumNs; ++ns) {
            d0[im][ns] = 0.0f; d1[im][ns] = 0.0f; d2[im][ns] = 0.0f; d3[im][ns] = 0.0f;
        }
    }

    const uint32_t wm          = warp >> 1; /* 0..3 -> 32 weight rows/warp (4.0 OMMA/LDSM!) */
    const uint32_t wn          = warp & 1u; /* 0..1 -> 32 tokens/half-batch */
    const bool     is_up_warp  = (wm >= 2u);
    const uint32_t ldm_w_row0  = wm * 32u + (lane & 15u);
    const uint32_t ldm_w_c4    = (lane >> 4) & 1u;
    const uint32_t ldm_tok_off = ((lane >> 4) * 8u) + (lane & 7u);
    const uint32_t ldm_c4_b    = (lane >> 3) & 1u;
    const bool     vt          = (t < 2u);

    /* Per-warp weight scale base and row indices for im=0,1 (only t < 2 loads sfa). */
    const uint8_t* w_sb = nullptr;
    uint32_t       w_sf_row0 = 0u;
    uint32_t       w_sf_lim  = 0u;
    if constexpr (WLayout == MoeGateUpLayout::Split) {
        w_sb      = is_up_warp ? (w_up_scale + static_cast<size_t>(e) * up_scale_exp_stride)
                               : (w_gate_scale + static_cast<size_t>(e) * gate_scale_exp_stride);
        w_sf_row0 = col64 + (wm & 1u) * 32u + g + ((t & 1u) ? 8u : 0u);
        w_sf_lim  = I;
    } else if constexpr (WLayout == MoeGateUpLayout::FusedConcat) {
        w_sb      = w_gate_scale + static_cast<size_t>(e) * gate_scale_exp_stride;
        w_sf_row0 = (is_up_warp ? I : 0u) + col64 + (wm & 1u) * 32u + g + ((t & 1u) ? 8u : 0u);
        w_sf_lim  = 2u * I;
    } else {
        w_sb      = w_gate_scale + static_cast<size_t>(e) * gate_scale_exp_stride;
        w_sf_row0 = col64 * 2u + wm * 32u + g + ((t & 1u) ? 8u : 0u);
        w_sf_lim  = 2u * I;
    }
    const bool v_sf0 = vt && (w_sf_row0 < w_sf_lim);
    const bool v_sf1 = vt && (w_sf_row0 + 16u < w_sf_lim);

    const uint32_t active_hb = (BM == 128u) ? ((batch + 63u) >> 6) : 1u;
    if (n_k128 > 0u) issue_x64(0u, 0u, 0u);
    uint2 sfa0_cur = (n_k128 > 0u && v_sf0) ? moe_load_wsf_k128<ScaleLayout>(w_sb, w_sf_row0,       0u, n_k128, J_h) : make_uint2(0u, 0u);
    uint2 sfa1_cur = (n_k128 > 0u && v_sf1) ? moe_load_wsf_k128<ScaleLayout>(w_sb, w_sf_row0 + 16u, 0u, n_k128, J_h) : make_uint2(0u, 0u);

    uint32_t ph_mask = 0u;
    uint32_t xs_cur  = 0u;
    #pragma unroll 1
    for (uint32_t k128 = 0u; k128 < n_k128; ++k128) {
        const uint32_t st  = k128 & 1u;
        const uint32_t st1 = st ^ 1u;
        mbar_wait(&sm.mb[st], (ph_mask >> st) & 1u);
        ph_mask ^= (1u << st);

        const uint2 sfa0_next = (k128 + 1u < n_k128 && v_sf0)
                                    ? moe_load_wsf_k128<ScaleLayout>(w_sb, w_sf_row0,       k128 + 1u, n_k128, J_h)
                                    : make_uint2(0u, 0u);
        const uint2 sfa1_next = (k128 + 1u < n_k128 && v_sf1)
                                    ? moe_load_wsf_k128<ScaleLayout>(w_sb, w_sf_row0 + 16u, k128 + 1u, n_k128, J_h)
                                    : make_uint2(0u, 0u);

        uint32_t a0_0[2], a1_0[2], a2_0[2], a3_0[2];
        uint32_t a0_1[2], a1_1[2], a2_1[2], a3_1[2];
        ldmatrix_x4(a0_0[0], a1_0[0], a2_0[0], a3_0[0], &sm.u.p.s_w[st][ldm_w_row0 +  0u][swiz_w64_u4(ldm_w_row0 +  0u, ldm_w_c4)]);
        ldmatrix_x4(a0_0[1], a1_0[1], a2_0[1], a3_0[1], &sm.u.p.s_w[st][ldm_w_row0 + 16u][swiz_w64_u4(ldm_w_row0 + 16u, ldm_w_c4)]);
        ldmatrix_x4(a0_1[0], a1_1[0], a2_1[0], a3_1[0], &sm.u.p.s_w[st][ldm_w_row0 +  0u][swiz_w64_u4(ldm_w_row0 +  0u, 2u + ldm_w_c4)]);
        ldmatrix_x4(a0_1[1], a1_1[1], a2_1[1], a3_1[1], &sm.u.p.s_w[st][ldm_w_row0 + 16u][swiz_w64_u4(ldm_w_row0 + 16u, 2u + ldm_w_c4)]);

        #pragma unroll
        for (uint32_t hb = 0u; hb < (BM >> 6); ++hb) {
            if (hb >= active_hb) break;
            const bool     has_next_x = (hb + 1u < active_hb) || (k128 + 1u < n_k128);
            const uint32_t next_xs    = xs_cur ^ 1u;
            cp_async_wait<0>();
            __syncthreads();
            if (hb == 0u && k128 > 0u && k128 + 1u < n_k128) {
                issue_w(st1, k128 + 1u);
            }
            if (has_next_x) {
                if (hb + 1u < active_hb) issue_x64(next_xs, k128, (hb + 1u) << 6);
                else                     issue_x64(next_xs, k128 + 1u, 0u);
            }

            const uint32_t tok_q4 = (hb << 6) + (wn << 5);
            if (tok_q4 < batch) {
                const uint32_t ns0    = hb << 2;
                const uint32_t sf_idx = (wn << 5) + t * 8u + g;
                const uint32_t ra     = (wn << 5) + ldm_tok_off;
                const uint32_t rb     = ra + 16u;
                const bool     has_rb = (tok_q4 + 16u < batch);
                if constexpr (ONE_TERM) {
                    const uint2 sfb = sm.u.p.s_xsf[xs_cur][sf_idx];
                    uint32_t bh0, bh1, bh2, bh3, bn0, bn1, bn2, bn3;

                    /* ks = 0 (1-term W4A4: x_q_hi only, double-buffered ldmatrix!) */
                    ldmatrix_x4(bh0, bh1, bh2, bh3, &sm.u.p.s_xh[xs_cur][ra][swiz_w64_u4(ra, ldm_c4_b)]);
                    if (has_rb) ldmatrix_x4(bn0, bn1, bn2, bn3, &sm.u.p.s_xh[xs_cur][rb][swiz_w64_u4(rb, ldm_c4_b)]);
                    mma_m16n8k64_nvf4_ue4m3<0u>(d0[0][ns0+0u], d1[0][ns0+0u], d2[0][ns0+0u], d3[0][ns0+0u], a0_0[0], a1_0[0], a2_0[0], a3_0[0], bh0, bh1, sfa0_cur.x, sfb.x);
                    mma_m16n8k64_nvf4_ue4m3<1u>(d0[0][ns0+1u], d1[0][ns0+1u], d2[0][ns0+1u], d3[0][ns0+1u], a0_0[0], a1_0[0], a2_0[0], a3_0[0], bh2, bh3, sfa0_cur.x, sfb.x);
                    mma_m16n8k64_nvf4_ue4m3<0u>(d0[1][ns0+0u], d1[1][ns0+0u], d2[1][ns0+0u], d3[1][ns0+0u], a0_0[1], a1_0[1], a2_0[1], a3_0[1], bh0, bh1, sfa1_cur.x, sfb.x);
                    mma_m16n8k64_nvf4_ue4m3<1u>(d0[1][ns0+1u], d1[1][ns0+1u], d2[1][ns0+1u], d3[1][ns0+1u], a0_0[1], a1_0[1], a2_0[1], a3_0[1], bh2, bh3, sfa1_cur.x, sfb.x);
                    ldmatrix_x4(bh0, bh1, bh2, bh3, &sm.u.p.s_xh[xs_cur][ra][swiz_w64_u4(ra, 2u + ldm_c4_b)]);
                    if (has_rb) {
                        mma_m16n8k64_nvf4_ue4m3<2u>(d0[0][ns0+2u], d1[0][ns0+2u], d2[0][ns0+2u], d3[0][ns0+2u], a0_0[0], a1_0[0], a2_0[0], a3_0[0], bn0, bn1, sfa0_cur.x, sfb.x);
                        mma_m16n8k64_nvf4_ue4m3<3u>(d0[0][ns0+3u], d1[0][ns0+3u], d2[0][ns0+3u], d3[0][ns0+3u], a0_0[0], a1_0[0], a2_0[0], a3_0[0], bn2, bn3, sfa0_cur.x, sfb.x);
                        mma_m16n8k64_nvf4_ue4m3<2u>(d0[1][ns0+2u], d1[1][ns0+2u], d2[1][ns0+2u], d3[1][ns0+2u], a0_0[1], a1_0[1], a2_0[1], a3_0[1], bn0, bn1, sfa1_cur.x, sfb.x);
                        mma_m16n8k64_nvf4_ue4m3<3u>(d0[1][ns0+3u], d1[1][ns0+3u], d2[1][ns0+3u], d3[1][ns0+3u], a0_0[1], a1_0[1], a2_0[1], a3_0[1], bn2, bn3, sfa1_cur.x, sfb.x);
                    }

                    /* ks = 1 */
                    if (has_rb) ldmatrix_x4(bn0, bn1, bn2, bn3, &sm.u.p.s_xh[xs_cur][rb][swiz_w64_u4(rb, 2u + ldm_c4_b)]);
                    mma_m16n8k64_nvf4_ue4m3<0u>(d0[0][ns0+0u], d1[0][ns0+0u], d2[0][ns0+0u], d3[0][ns0+0u], a0_1[0], a1_1[0], a2_1[0], a3_1[0], bh0, bh1, sfa0_cur.y, sfb.y);
                    mma_m16n8k64_nvf4_ue4m3<1u>(d0[0][ns0+1u], d1[0][ns0+1u], d2[0][ns0+1u], d3[0][ns0+1u], a0_1[0], a1_1[0], a2_1[0], a3_1[0], bh2, bh3, sfa0_cur.y, sfb.y);
                    mma_m16n8k64_nvf4_ue4m3<0u>(d0[1][ns0+0u], d1[1][ns0+0u], d2[1][ns0+0u], d3[1][ns0+0u], a0_1[1], a1_1[1], a2_1[1], a3_1[1], bh0, bh1, sfa1_cur.y, sfb.y);
                    mma_m16n8k64_nvf4_ue4m3<1u>(d0[1][ns0+1u], d1[1][ns0+1u], d2[1][ns0+1u], d3[1][ns0+1u], a0_1[1], a1_1[1], a2_1[1], a3_1[1], bh2, bh3, sfa1_cur.y, sfb.y);
                    if (has_rb) {
                        mma_m16n8k64_nvf4_ue4m3<2u>(d0[0][ns0+2u], d1[0][ns0+2u], d2[0][ns0+2u], d3[0][ns0+2u], a0_1[0], a1_1[0], a2_1[0], a3_1[0], bn0, bn1, sfa0_cur.y, sfb.y);
                        mma_m16n8k64_nvf4_ue4m3<3u>(d0[0][ns0+3u], d1[0][ns0+3u], d2[0][ns0+3u], d3[0][ns0+3u], a0_1[0], a1_1[0], a2_1[0], a3_1[0], bn2, bn3, sfa0_cur.y, sfb.y);
                        mma_m16n8k64_nvf4_ue4m3<2u>(d0[1][ns0+2u], d1[1][ns0+2u], d2[1][ns0+2u], d3[1][ns0+2u], a0_1[1], a1_1[1], a2_1[1], a3_1[1], bn0, bn1, sfa1_cur.y, sfb.y);
                        mma_m16n8k64_nvf4_ue4m3<3u>(d0[1][ns0+3u], d1[1][ns0+3u], d2[1][ns0+3u], d3[1][ns0+3u], a0_1[1], a1_1[1], a2_1[1], a3_1[1], bn2, bn3, sfa1_cur.y, sfb.y);
                    }
                } else {
                    const uint4 sfb = sm.u.p.s_xsf[xs_cur][sf_idx];
                    uint32_t bh0, bh1, bh2, bh3, bl0, bl1, bl2, bl3;

                    /* ks = 0 (4.0 OMMA/LDSM!) */
                    ldmatrix_x4(bh0, bh1, bh2, bh3, &sm.u.p.s_xh[xs_cur][ra][swiz_w64_u4(ra, ldm_c4_b)]);
                    ldmatrix_x4(bl0, bl1, bl2, bl3, &sm.u.p.s_xl[xs_cur][ra][swiz_w64_u4(ra, ldm_c4_b)]);
                    mma_m16n8k64_nvf4_ue4m3<0u>(d0[0][ns0+0u], d1[0][ns0+0u], d2[0][ns0+0u], d3[0][ns0+0u], a0_0[0], a1_0[0], a2_0[0], a3_0[0], bh0, bh1, sfa0_cur.x, sfb.x);
                    mma_m16n8k64_nvf4_ue4m3<1u>(d0[0][ns0+1u], d1[0][ns0+1u], d2[0][ns0+1u], d3[0][ns0+1u], a0_0[0], a1_0[0], a2_0[0], a3_0[0], bh2, bh3, sfa0_cur.x, sfb.x);
                    mma_m16n8k64_nvf4_ue4m3<0u>(d0[1][ns0+0u], d1[1][ns0+0u], d2[1][ns0+0u], d3[1][ns0+0u], a0_0[1], a1_0[1], a2_0[1], a3_0[1], bh0, bh1, sfa1_cur.x, sfb.x);
                    mma_m16n8k64_nvf4_ue4m3<1u>(d0[1][ns0+1u], d1[1][ns0+1u], d2[1][ns0+1u], d3[1][ns0+1u], a0_0[1], a1_0[1], a2_0[1], a3_0[1], bh2, bh3, sfa1_cur.x, sfb.x);
                    if (has_rb) ldmatrix_x4(bh0, bh1, bh2, bh3, &sm.u.p.s_xh[xs_cur][rb][swiz_w64_u4(rb, ldm_c4_b)]);
                    mma_m16n8k64_nvf4_ue4m3<0u>(d0[0][ns0+0u], d1[0][ns0+0u], d2[0][ns0+0u], d3[0][ns0+0u], a0_0[0], a1_0[0], a2_0[0], a3_0[0], bl0, bl1, sfa0_cur.x, sfb.z);
                    mma_m16n8k64_nvf4_ue4m3<1u>(d0[0][ns0+1u], d1[0][ns0+1u], d2[0][ns0+1u], d3[0][ns0+1u], a0_0[0], a1_0[0], a2_0[0], a3_0[0], bl2, bl3, sfa0_cur.x, sfb.z);
                    mma_m16n8k64_nvf4_ue4m3<0u>(d0[1][ns0+0u], d1[1][ns0+0u], d2[1][ns0+0u], d3[1][ns0+0u], a0_0[1], a1_0[1], a2_0[1], a3_0[1], bl0, bl1, sfa1_cur.x, sfb.z);
                    mma_m16n8k64_nvf4_ue4m3<1u>(d0[1][ns0+1u], d1[1][ns0+1u], d2[1][ns0+1u], d3[1][ns0+1u], a0_0[1], a1_0[1], a2_0[1], a3_0[1], bl2, bl3, sfa1_cur.x, sfb.z);
                    if (has_rb) {
                        ldmatrix_x4(bl0, bl1, bl2, bl3, &sm.u.p.s_xl[xs_cur][rb][swiz_w64_u4(rb, ldm_c4_b)]);
                        mma_m16n8k64_nvf4_ue4m3<2u>(d0[0][ns0+2u], d1[0][ns0+2u], d2[0][ns0+2u], d3[0][ns0+2u], a0_0[0], a1_0[0], a2_0[0], a3_0[0], bh0, bh1, sfa0_cur.x, sfb.x);
                        mma_m16n8k64_nvf4_ue4m3<3u>(d0[0][ns0+3u], d1[0][ns0+3u], d2[0][ns0+3u], d3[0][ns0+3u], a0_0[0], a1_0[0], a2_0[0], a3_0[0], bh2, bh3, sfa0_cur.x, sfb.x);
                        mma_m16n8k64_nvf4_ue4m3<2u>(d0[1][ns0+2u], d1[1][ns0+2u], d2[1][ns0+2u], d3[1][ns0+2u], a0_0[1], a1_0[1], a2_0[1], a3_0[1], bh0, bh1, sfa1_cur.x, sfb.x);
                        mma_m16n8k64_nvf4_ue4m3<3u>(d0[1][ns0+3u], d1[1][ns0+3u], d2[1][ns0+3u], d3[1][ns0+3u], a0_0[1], a1_0[1], a2_0[1], a3_0[1], bh2, bh3, sfa1_cur.x, sfb.x);
                        ldmatrix_x4(bh0, bh1, bh2, bh3, &sm.u.p.s_xh[xs_cur][ra][swiz_w64_u4(ra, 2u + ldm_c4_b)]);
                        mma_m16n8k64_nvf4_ue4m3<2u>(d0[0][ns0+2u], d1[0][ns0+2u], d2[0][ns0+2u], d3[0][ns0+2u], a0_0[0], a1_0[0], a2_0[0], a3_0[0], bl0, bl1, sfa0_cur.x, sfb.z);
                        mma_m16n8k64_nvf4_ue4m3<3u>(d0[0][ns0+3u], d1[0][ns0+3u], d2[0][ns0+3u], d3[0][ns0+3u], a0_0[0], a1_0[0], a2_0[0], a3_0[0], bl2, bl3, sfa0_cur.x, sfb.z);
                        mma_m16n8k64_nvf4_ue4m3<2u>(d0[1][ns0+2u], d1[1][ns0+2u], d2[1][ns0+2u], d3[1][ns0+2u], a0_0[1], a1_0[1], a2_0[1], a3_0[1], bl0, bl1, sfa1_cur.x, sfb.z);
                        mma_m16n8k64_nvf4_ue4m3<3u>(d0[1][ns0+3u], d1[1][ns0+3u], d2[1][ns0+3u], d3[1][ns0+3u], a0_0[1], a1_0[1], a2_0[1], a3_0[1], bl2, bl3, sfa1_cur.x, sfb.z);
                    } else {
                        ldmatrix_x4(bh0, bh1, bh2, bh3, &sm.u.p.s_xh[xs_cur][ra][swiz_w64_u4(ra, 2u + ldm_c4_b)]);
                    }

                    /* ks = 1 */
                    ldmatrix_x4(bl0, bl1, bl2, bl3, &sm.u.p.s_xl[xs_cur][ra][swiz_w64_u4(ra, 2u + ldm_c4_b)]);
                    mma_m16n8k64_nvf4_ue4m3<0u>(d0[0][ns0+0u], d1[0][ns0+0u], d2[0][ns0+0u], d3[0][ns0+0u], a0_1[0], a1_1[0], a2_1[0], a3_1[0], bh0, bh1, sfa0_cur.y, sfb.y);
                    mma_m16n8k64_nvf4_ue4m3<1u>(d0[0][ns0+1u], d1[0][ns0+1u], d2[0][ns0+1u], d3[0][ns0+1u], a0_1[0], a1_1[0], a2_1[0], a3_1[0], bh2, bh3, sfa0_cur.y, sfb.y);
                    mma_m16n8k64_nvf4_ue4m3<0u>(d0[1][ns0+0u], d1[1][ns0+0u], d2[1][ns0+0u], d3[1][ns0+0u], a0_1[1], a1_1[1], a2_1[1], a3_1[1], bh0, bh1, sfa1_cur.y, sfb.y);
                    mma_m16n8k64_nvf4_ue4m3<1u>(d0[1][ns0+1u], d1[1][ns0+1u], d2[1][ns0+1u], d3[1][ns0+1u], a0_1[1], a1_1[1], a2_1[1], a3_1[1], bh2, bh3, sfa1_cur.y, sfb.y);
                    if (has_rb) ldmatrix_x4(bh0, bh1, bh2, bh3, &sm.u.p.s_xh[xs_cur][rb][swiz_w64_u4(rb, 2u + ldm_c4_b)]);
                    mma_m16n8k64_nvf4_ue4m3<0u>(d0[0][ns0+0u], d1[0][ns0+0u], d2[0][ns0+0u], d3[0][ns0+0u], a0_1[0], a1_1[0], a2_1[0], a3_1[0], bl0, bl1, sfa0_cur.y, sfb.w);
                    mma_m16n8k64_nvf4_ue4m3<1u>(d0[0][ns0+1u], d1[0][ns0+1u], d2[0][ns0+1u], d3[0][ns0+1u], a0_1[0], a1_1[0], a2_1[0], a3_1[0], bl2, bl3, sfa0_cur.y, sfb.w);
                    mma_m16n8k64_nvf4_ue4m3<0u>(d0[1][ns0+0u], d1[1][ns0+0u], d2[1][ns0+0u], d3[1][ns0+0u], a0_1[1], a1_1[1], a2_1[1], a3_1[1], bl0, bl1, sfa1_cur.y, sfb.w);
                    mma_m16n8k64_nvf4_ue4m3<1u>(d0[1][ns0+1u], d1[1][ns0+1u], d2[1][ns0+1u], d3[1][ns0+1u], a0_1[1], a1_1[1], a2_1[1], a3_1[1], bl2, bl3, sfa1_cur.y, sfb.w);
                    if (has_rb) {
                        ldmatrix_x4(bl0, bl1, bl2, bl3, &sm.u.p.s_xl[xs_cur][rb][swiz_w64_u4(rb, 2u + ldm_c4_b)]);
                        mma_m16n8k64_nvf4_ue4m3<2u>(d0[0][ns0+2u], d1[0][ns0+2u], d2[0][ns0+2u], d3[0][ns0+2u], a0_1[0], a1_1[0], a2_1[0], a3_1[0], bh0, bh1, sfa0_cur.y, sfb.y);
                        mma_m16n8k64_nvf4_ue4m3<3u>(d0[0][ns0+3u], d1[0][ns0+3u], d2[0][ns0+3u], d3[0][ns0+3u], a0_1[0], a1_1[0], a2_1[0], a3_1[0], bh2, bh3, sfa0_cur.y, sfb.y);
                        mma_m16n8k64_nvf4_ue4m3<2u>(d0[1][ns0+2u], d1[1][ns0+2u], d2[1][ns0+2u], d3[1][ns0+2u], a0_1[1], a1_1[1], a2_1[1], a3_1[1], bh0, bh1, sfa1_cur.y, sfb.y);
                        mma_m16n8k64_nvf4_ue4m3<3u>(d0[1][ns0+3u], d1[1][ns0+3u], d2[1][ns0+3u], d3[1][ns0+3u], a0_1[1], a1_1[1], a2_1[1], a3_1[1], bh2, bh3, sfa1_cur.y, sfb.y);
                        mma_m16n8k64_nvf4_ue4m3<2u>(d0[0][ns0+2u], d1[0][ns0+2u], d2[0][ns0+2u], d3[0][ns0+2u], a0_1[0], a1_1[0], a2_1[0], a3_1[0], bl0, bl1, sfa0_cur.y, sfb.w);
                        mma_m16n8k64_nvf4_ue4m3<3u>(d0[0][ns0+3u], d1[0][ns0+3u], d2[0][ns0+3u], d3[0][ns0+3u], a0_1[0], a1_1[0], a2_1[0], a3_1[0], bl2, bl3, sfa0_cur.y, sfb.w);
                        mma_m16n8k64_nvf4_ue4m3<2u>(d0[1][ns0+2u], d1[1][ns0+2u], d2[1][ns0+2u], d3[1][ns0+2u], a0_1[1], a1_1[1], a2_1[1], a3_1[1], bl0, bl1, sfa1_cur.y, sfb.w);
                        mma_m16n8k64_nvf4_ue4m3<3u>(d0[1][ns0+3u], d1[1][ns0+3u], d2[1][ns0+3u], d3[1][ns0+3u], a0_1[1], a1_1[1], a2_1[1], a3_1[1], bl2, bl3, sfa1_cur.y, sfb.w);
                    }
                }
            }
            xs_cur = next_xs;
        }
        sfa0_cur = sfa0_next;
        sfa1_cur = sfa1_next;
    }
    __syncthreads();

    if (tid == 0u) {
        sm.s_is_last = (x_disc_lines > 0u &&
                        atom_global_acq_rel_add_u32(&d_num_tiles[1], 1u) == (gridDim.x * sm.s_num_tiles - 1u)) ? 1u : 0u;
    }
    pdl_signal_flags(pdl_flags);

    /* Epilogue 1: Exact FP32 SwiGLU / SoftcappedSwiGLU into sm.u.s_ep[batch][64]. */
    if constexpr (WLayout == MoeGateUpLayout::FusedInterleaved) {
        const float w_gs    = (w_gate_sc != nullptr) ? w_gate_sc[e] : 1.0f;
        const bool  is_gate = ((g & 1u) == 0u);
        #pragma unroll
        for (uint32_t hb = 0u; hb < (BM >> 6); ++hb) {
            if (hb >= active_hb) break;
            #pragma unroll
            for (uint32_t q = 0u; q < 4u; ++q) {
                const uint32_t ns = (hb << 2) + q;
                const uint32_t ta = (hb << 6) + (wn << 5) + q * 8u + t * 2u;
                const uint32_t tb = ta + 1u;
                const float sca   = (ta < batch) ? (w_gs * sm.s_xsc[ta]) : 0.0f;
                const float scb   = (tb < batch) ? (w_gs * sm.s_xsc[tb]) : 0.0f;
                #pragma unroll
                for (uint32_t im = 0u; im < 2u; ++im) {
                    const uint32_t i0 = (wm * 32u + im * 16u + g) >> 1;
                    const uint32_t i1 = i0 + 4u;
                    const float v0 = d0[im][ns] * sca, v1 = d1[im][ns] * scb;
                    const float v2 = d2[im][ns] * sca, v3 = d3[im][ns] * scb;
                    const float p0 = __shfl_xor_sync(0xffffffffu, v0, 4);
                    const float p1 = __shfl_xor_sync(0xffffffffu, v1, 4);
                    const float p2 = __shfl_xor_sync(0xffffffffu, v2, 4);
                    const float p3 = __shfl_xor_sync(0xffffffffu, v3, 4);
                    if (is_gate) {
                        if (ta < batch) {
                            sm.u.s_ep[ta][i0] = act_fn(v0, p0);
                            sm.u.s_ep[ta][i1] = act_fn(v2, p2);
                        }
                        if (tb < batch) {
                            sm.u.s_ep[tb][i0] = act_fn(v1, p1);
                            sm.u.s_ep[tb][i1] = act_fn(v3, p3);
                        }
                    }
                }
            }
        }
        __syncthreads();
    } else {
        const float g_gs = (w_gate_sc != nullptr) ? w_gate_sc[e] : 1.0f;
        const float u_gs = (WLayout == MoeGateUpLayout::Split)
                               ? ((w_up_sc != nullptr) ? w_up_sc[e] : 1.0f)
                               : g_gs;
        const uint32_t lr_base = (wm & 1u) * 32u + g;
        if (!is_up_warp) {
            #pragma unroll
            for (uint32_t hb = 0u; hb < (BM >> 6); ++hb) {
                if (hb >= active_hb) break;
                #pragma unroll
                for (uint32_t q = 0u; q < 4u; ++q) {
                    const uint32_t ns = (hb << 2) + q;
                    const uint32_t ta = (hb << 6) + (wn << 5) + q * 8u + t * 2u;
                    const uint32_t tb = ta + 1u;
                    if (ta < batch) {
                        const float sca = g_gs * sm.s_xsc[ta];
                        sm.u.s_ep[ta][lr_base +  0u] = d0[0][ns] * sca;
                        sm.u.s_ep[ta][lr_base +  8u] = d2[0][ns] * sca;
                        sm.u.s_ep[ta][lr_base + 16u] = d0[1][ns] * sca;
                        sm.u.s_ep[ta][lr_base + 24u] = d2[1][ns] * sca;
                    }
                    if (tb < batch) {
                        const float scb = g_gs * sm.s_xsc[tb];
                        sm.u.s_ep[tb][lr_base +  0u] = d1[0][ns] * scb;
                        sm.u.s_ep[tb][lr_base +  8u] = d3[0][ns] * scb;
                        sm.u.s_ep[tb][lr_base + 16u] = d1[1][ns] * scb;
                        sm.u.s_ep[tb][lr_base + 24u] = d3[1][ns] * scb;
                    }
                }
            }
        }
        __syncthreads();
        if (is_up_warp) {
            #pragma unroll
            for (uint32_t hb = 0u; hb < (BM >> 6); ++hb) {
                if (hb >= active_hb) break;
                #pragma unroll
                for (uint32_t q = 0u; q < 4u; ++q) {
                    const uint32_t ns = (hb << 2) + q;
                    const uint32_t ta = (hb << 6) + (wn << 5) + q * 8u + t * 2u;
                    const uint32_t tb = ta + 1u;
                    if (ta < batch) {
                        const float sca = u_gs * sm.s_xsc[ta];
                        sm.u.s_ep[ta][lr_base +  0u] = act_fn(sm.u.s_ep[ta][lr_base +  0u], d0[0][ns] * sca);
                        sm.u.s_ep[ta][lr_base +  8u] = act_fn(sm.u.s_ep[ta][lr_base +  8u], d2[0][ns] * sca);
                        sm.u.s_ep[ta][lr_base + 16u] = act_fn(sm.u.s_ep[ta][lr_base + 16u], d0[1][ns] * sca);
                        sm.u.s_ep[ta][lr_base + 24u] = act_fn(sm.u.s_ep[ta][lr_base + 24u], d2[1][ns] * sca);
                    }
                    if (tb < batch) {
                        const float scb = u_gs * sm.s_xsc[tb];
                        sm.u.s_ep[tb][lr_base +  0u] = act_fn(sm.u.s_ep[tb][lr_base +  0u], d1[0][ns] * scb);
                        sm.u.s_ep[tb][lr_base +  8u] = act_fn(sm.u.s_ep[tb][lr_base +  8u], d3[0][ns] * scb);
                        sm.u.s_ep[tb][lr_base + 16u] = act_fn(sm.u.s_ep[tb][lr_base + 16u], d1[1][ns] * scb);
                        sm.u.s_ep[tb][lr_base + 24u] = act_fn(sm.u.s_ep[tb][lr_base + 24u], d3[1][ns] * scb);
                    }
                }
            }
        }
        __syncthreads();
    }

    /* Epilogue 2: Direct FP32 -> 2-term or 1-term NVFP4 mid_q_hi [/ mid_q_lo] / mid_sf (zero BF16 mid traffic!).
     * 4 threads per token (each thread quantizes 16 consecutive cols -> 4*16 = 64 cols).
     * 256 threads = 64 tokens per pass (1 pass for BM=64, 2 passes for BM=128). */
    const uint32_t tok_start = sm.s_tok_start;
    const float    inv_6ms2  = fast_rcp_f32(6.0f * mid_scale2);
    const uint32_t q_b4      = tid & 3u;
    const uint32_t n_c64     = I >> 6;
    if (one_term_mid == 1u) {
        uint32_t* mid_sf_u1 = reinterpret_cast<uint32_t*>(mid_sf_u2);
        #pragma unroll
        for (uint32_t pass = 0u; pass < (BM >> 6); ++pass) {
            const uint32_t q_tok = pass * 64u + (tid >> 2);
            if (pass == 1u && batch <= 64u) break;
            uint8_t sf_hi = 0u;
            if (q_tok < batch) {
                const float* sp = &sm.u.s_ep[q_tok][q_b4 * 16u];
                const float4 f0 = *reinterpret_cast<const float4*>(sp +  0u);
                const float4 f1 = *reinterpret_cast<const float4*>(sp +  4u);
                const float4 f2 = *reinterpret_cast<const float4*>(sp +  8u);
                const float4 f3 = *reinterpret_cast<const float4*>(sp + 12u);
                const float bmax = fmaxf(
                    fmaxf(fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f0.z), fabsf(f0.w))),
                          fmaxf(fmaxf(fabsf(f1.x), fabsf(f1.y)), fmaxf(fabsf(f1.z), fabsf(f1.w)))),
                    fmaxf(fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f2.z), fabsf(f2.w))),
                          fmaxf(fmaxf(fabsf(f3.x), fabsf(f3.y)), fmaxf(fabsf(f3.z), fabsf(f3.w)))));
                uint2 qh;
                quant_block16_1term_f32_regs(
                    f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w,
                    f2.x, f2.y, f2.z, f2.w, f3.x, f3.y, f3.z, f3.w,
                    bmax, mid_scale2, inv_6ms2, qh, sf_hi);
                const size_t p_slot = static_cast<size_t>(tok_start + q_tok);
                const size_t q_off  = p_slot * (I >> 1) + static_cast<size_t>(col64 >> 1) + static_cast<size_t>(q_b4) * 8u;
                *reinterpret_cast<uint2*>(mid_q_hi + q_off) = qh;
            }
            const uint32_t hi_u = static_cast<uint32_t>(sf_hi);
            const uint32_t h01  = hi_u | (__shfl_xor_sync(0xffffffffu, hi_u, 1) << 8);
            const uint32_t h03  = h01  | (__shfl_xor_sync(0xffffffffu, h01,  2) << 16);
            if (q_tok < batch && q_b4 == 0u) {
                const size_t p_slot = static_cast<size_t>(tok_start + q_tok);
                mid_sf_u1[p_slot * n_c64 + blockIdx.x] = h03;
            }
        }
    } else if (one_term_mid == 2u) {
        /* Adaptive 1.0x-term mid quantizer:
         * Always emits primary mid_q_hi + sf_hi; conditionally emits mid_q_lo + sf_lo and sets
         * bit `blockIdx.x` in d_tiles[tile_id]._pad ONLY when any block overflows UE4M3 (bmax > 6*448*mid_scale2)
         * or (when adaptive_lo_thresh < 1e6f) the tile-col64 relative L2 residual exceeds adaptive_lo_thresh. */
        const bool check_rel_l2 = (adaptive_lo_thresh > 0.0f && adaptive_lo_thresh < 1e6f);
        uint32_t saved_h03[2] = {0u, 0u};
        int local_overflow = 0;
        float local_err2 = 0.0f;
        float local_val2 = 0.0f;
        #pragma unroll
        for (uint32_t pass = 0u; pass < (BM >> 6); ++pass) {
            const uint32_t q_tok = pass * 64u + (tid >> 2);
            if (pass == 1u && batch <= 64u) break;
            uint8_t sf_hi = 0u;
            if (q_tok < batch) {
                const float* sp = &sm.u.s_ep[q_tok][q_b4 * 16u];
                const float4 f0 = *reinterpret_cast<const float4*>(sp +  0u);
                const float4 f1 = *reinterpret_cast<const float4*>(sp +  4u);
                const float4 f2 = *reinterpret_cast<const float4*>(sp +  8u);
                const float4 f3 = *reinterpret_cast<const float4*>(sp + 12u);
                const float bmax = fmaxf(
                    fmaxf(fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f0.z), fabsf(f0.w))),
                          fmaxf(fmaxf(fabsf(f1.x), fabsf(f1.y)), fmaxf(fabsf(f1.z), fabsf(f1.w)))),
                    fmaxf(fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f2.z), fabsf(f2.w))),
                          fmaxf(fmaxf(fabsf(f3.x), fabsf(f3.y)), fmaxf(fabsf(f3.z), fabsf(f3.w)))));
                if (bmax * inv_6ms2 > 448.0f) local_overflow = 1;
                uint2 qh;
                quant_block16_1term_f32_regs(
                    f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w,
                    f2.x, f2.y, f2.z, f2.w, f3.x, f3.y, f3.z, f3.w,
                    bmax, mid_scale2, inv_6ms2, qh, sf_hi);
                const size_t p_slot = static_cast<size_t>(tok_start + q_tok);
                const size_t q_off  = p_slot * (I >> 1) + static_cast<size_t>(col64 >> 1) + static_cast<size_t>(q_b4) * 8u;
                *reinterpret_cast<uint2*>(mid_q_hi + q_off) = qh;
                if (check_rel_l2 && bmax > 0.0f) {
                    const float eff_s = e4m3_to_f32(sf_hi) * mid_scale2;
                    uint32_t dq0, dq1, dq2, dq3, dq4, dq5, dq6, dq7;
                    e2m1x8_to_bf16x2x4_sm121(qh.x, dq0, dq1, dq2, dq3);
                    e2m1x8_to_bf16x2x4_sm121(qh.y, dq4, dq5, dq6, dq7);
                    auto acc_pair = [&](float va, float vb, uint32_t dq) {
                        const float ra = fmaf(-bf16x2_lo_f32(dq), eff_s, va);
                        const float rb = fmaf(-bf16x2_hi_f32(dq), eff_s, vb);
                        local_err2 = fmaf(ra, ra, fmaf(rb, rb, local_err2));
                        local_val2 = fmaf(va, va, fmaf(vb, vb, local_val2));
                    };
                    acc_pair(f0.x, f0.y, dq0); acc_pair(f0.z, f0.w, dq1);
                    acc_pair(f1.x, f1.y, dq2); acc_pair(f1.z, f1.w, dq3);
                    acc_pair(f2.x, f2.y, dq4); acc_pair(f2.z, f2.w, dq5);
                    acc_pair(f3.x, f3.y, dq6); acc_pair(f3.z, f3.w, dq7);
                }
            }
            const uint32_t hi_u = static_cast<uint32_t>(sf_hi);
            const uint32_t h01  = hi_u | (__shfl_xor_sync(0xffffffffu, hi_u, 1) << 8);
            saved_h03[pass]     = h01  | (__shfl_xor_sync(0xffffffffu, h01,  2) << 16);
        }

        int cta_need_lo = __syncthreads_or(local_overflow);
        if (!cta_need_lo && check_rel_l2) {
            const float we = warp_sum(local_err2);
            const float wv = warp_sum(local_val2);
            if (lane == 0u) {
                sm.s_xsc[warp]      = we;
                sm.s_xsc[8u + warp] = wv;
            }
            __syncthreads();
            float ce = 0.0f, cv = 0.0f;
            #pragma unroll
            for (uint32_t w = 0u; w < 8u; ++w) {
                ce += sm.s_xsc[w];
                cv += sm.s_xsc[8u + w];
            }
            if (ce > (adaptive_lo_thresh * adaptive_lo_thresh) * cv) cta_need_lo = 1;
        }

        if (cta_need_lo != 0) {
            if (tid == 0u) atomicOr(&d_tiles[tile_id]._pad, 1u << blockIdx.x);
            #pragma unroll
            for (uint32_t pass = 0u; pass < (BM >> 6); ++pass) {
                const uint32_t q_tok = pass * 64u + (tid >> 2);
                if (pass == 1u && batch <= 64u) break;
                uint8_t sf_hi_tmp = 0u, sf_lo = 0u;
                if (q_tok < batch) {
                    const float* sp = &sm.u.s_ep[q_tok][q_b4 * 16u];
                    const float4 f0 = *reinterpret_cast<const float4*>(sp +  0u);
                    const float4 f1 = *reinterpret_cast<const float4*>(sp +  4u);
                    const float4 f2 = *reinterpret_cast<const float4*>(sp +  8u);
                    const float4 f3 = *reinterpret_cast<const float4*>(sp + 12u);
                    const float bmax = fmaxf(
                        fmaxf(fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f0.z), fabsf(f0.w))),
                              fmaxf(fmaxf(fabsf(f1.x), fabsf(f1.y)), fmaxf(fabsf(f1.z), fabsf(f1.w)))),
                        fmaxf(fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f2.z), fabsf(f2.w))),
                              fmaxf(fmaxf(fabsf(f3.x), fabsf(f3.y)), fmaxf(fabsf(f3.z), fabsf(f3.w)))));
                    uint2 qh_tmp, ql;
                    quant_block16_2term_f32_regs(
                        f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w,
                        f2.x, f2.y, f2.z, f2.w, f3.x, f3.y, f3.z, f3.w,
                        bmax, mid_scale2, inv_6ms2, qh_tmp, ql, sf_hi_tmp, sf_lo);
                    const size_t p_slot = static_cast<size_t>(tok_start + q_tok);
                    const size_t q_off  = p_slot * (I >> 1) + static_cast<size_t>(col64 >> 1) + static_cast<size_t>(q_b4) * 8u;
                    *reinterpret_cast<uint2*>(mid_q_lo + q_off) = ql;
                }
                const uint32_t lo_u = static_cast<uint32_t>(sf_lo);
                const uint32_t l01  = lo_u | (__shfl_xor_sync(0xffffffffu, lo_u, 1) << 8);
                const uint32_t l03  = l01  | (__shfl_xor_sync(0xffffffffu, l01,  2) << 16);
                if (q_tok < batch && q_b4 == 0u) {
                    const size_t p_slot = static_cast<size_t>(tok_start + q_tok);
                    mid_sf_u2[p_slot * n_c64 + blockIdx.x] = make_uint2(saved_h03[pass], l03);
                }
            }
        } else {
            #pragma unroll
            for (uint32_t pass = 0u; pass < (BM >> 6); ++pass) {
                const uint32_t q_tok = pass * 64u + (tid >> 2);
                if (pass == 1u && batch <= 64u) break;
                if (q_tok < batch && q_b4 == 0u) {
                    const size_t p_slot = static_cast<size_t>(tok_start + q_tok);
                    mid_sf_u2[p_slot * n_c64 + blockIdx.x] = make_uint2(saved_h03[pass], 0u);
                }
            }
        }
    } else {
        #pragma unroll
        for (uint32_t pass = 0u; pass < (BM >> 6); ++pass) {
            const uint32_t q_tok = pass * 64u + (tid >> 2);
            if (pass == 1u && batch <= 64u) break;
            uint8_t sf_hi = 0u, sf_lo = 0u;
            if (q_tok < batch) {
                const float* sp = &sm.u.s_ep[q_tok][q_b4 * 16u];
                const float4 f0 = *reinterpret_cast<const float4*>(sp +  0u);
                const float4 f1 = *reinterpret_cast<const float4*>(sp +  4u);
                const float4 f2 = *reinterpret_cast<const float4*>(sp +  8u);
                const float4 f3 = *reinterpret_cast<const float4*>(sp + 12u);
                const float bmax = fmaxf(
                    fmaxf(fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f0.z), fabsf(f0.w))),
                          fmaxf(fmaxf(fabsf(f1.x), fabsf(f1.y)), fmaxf(fabsf(f1.z), fabsf(f1.w)))),
                    fmaxf(fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f2.z), fabsf(f2.w))),
                          fmaxf(fmaxf(fabsf(f3.x), fabsf(f3.y)), fmaxf(fabsf(f3.z), fabsf(f3.w)))));
                uint2 qh, ql;
                quant_block16_2term_f32_regs(
                    f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w,
                    f2.x, f2.y, f2.z, f2.w, f3.x, f3.y, f3.z, f3.w,
                    bmax, mid_scale2, inv_6ms2, qh, ql, sf_hi, sf_lo);
                const size_t p_slot = static_cast<size_t>(tok_start + q_tok);
                const size_t q_off  = p_slot * (I >> 1) + static_cast<size_t>(col64 >> 1) + static_cast<size_t>(q_b4) * 8u;
                *reinterpret_cast<uint2*>(mid_q_hi + q_off) = qh;
                *reinterpret_cast<uint2*>(mid_q_lo + q_off) = ql;
            }
            const uint32_t hi_u = static_cast<uint32_t>(sf_hi);
            const uint32_t h01  = hi_u | (__shfl_xor_sync(0xffffffffu, hi_u, 1) << 8);
            const uint32_t h03  = h01  | (__shfl_xor_sync(0xffffffffu, h01,  2) << 16);
            const uint32_t lo_u = static_cast<uint32_t>(sf_lo);
            const uint32_t l01  = lo_u | (__shfl_xor_sync(0xffffffffu, lo_u, 1) << 8);
            const uint32_t l03  = l01  | (__shfl_xor_sync(0xffffffffu, l01,  2) << 16);
            if (q_tok < batch && q_b4 == 0u) {
                const size_t p_slot = static_cast<size_t>(tok_start + q_tok);
                mid_sf_u2[p_slot * n_c64 + blockIdx.x] = make_uint2(h03, l03);
            }
        }
    }

    if (sm.s_is_last && ((reinterpret_cast<uintptr_t>(x_q_2t) & 127u) == 0u)) {
        #pragma unroll 4
        for (uint32_t li = tid; li < x_disc_lines; li += 256u) {
            l2_discard_128b(x_q_2t + static_cast<size_t>(li) * 128u);
        }
    }
#else
    (void)tmapW0; (void)tmapW1; (void)x_q_2t; (void)x_sf_2t; (void)x_scale2;
    (void)w_gate_scale; (void)w_up_scale; (void)w_gate_sc; (void)w_up_sc;
    (void)d_tiles; (void)d_num_tiles; (void)d_sorted_tok; (void)mid_q_hi; (void)mid_q_lo;
    (void)mid_sf_u2; (void)H; (void)I; (void)gate_scale_exp_stride; (void)up_scale_exp_stride;
    (void)mid_scale2; (void)x_disc_lines; (void)act_fn; (void)pdl_flags; (void)use_l2_hints; (void)one_term_mid; (void)adaptive_lo_thresh;
#endif
}

/* Stage 3: Native SM121 Full-Hardware-TMA 2-Term NVFP4 MoE Down-Proj + Weighted Scatter-Add.
 * - Loads W_down, mid_q_hi, AND mid_q_lo ALL via Hardware 2D TMA (SWIZZLE_64B)!
 * - 128 threads/CTA (4 warps), BN=128 output rows, BM=64 or 128 tokens, BK=128, 2 CTAs/SM (49 KiB SMEM)!
 * - Exact same peak-TFLOPS OMMA.SF.16864 compute loop as dense Early-TMA GEMM, plus vectorized
 *   red.global.add.v4.f32 weighted scatter-add and guaranteed last-reader L2 discard of mid buffers! */
static constexpr uint32_t kMoeDownTmaSmemBm128      = 49280u; /* 2 CTAs/SM */
static constexpr uint32_t kMoeDownTmaSmemBm64       = 34816u; /* 2 CTAs/SM */
static constexpr uint32_t kMoeDownTmaSmem1TermBm128 = 36864u; /* 2 CTAs/SM (no s_xl) */
static constexpr uint32_t kMoeDownTmaSmem1TermBm64  = 25600u; /* 2 CTAs/SM (no s_xl) */

template <uint32_t BM, WeightScaleLayout ScaleLayout, bool ONE_TERM = false>
__global__ void __launch_bounds__(128, 2) k_moe_nvfp4_2term_down_tma(
    const __grid_constant__ CUtensorMap tmapW,
    const __grid_constant__ CUtensorMap tmapMh,
    const __grid_constant__ CUtensorMap tmapMl,
    const uint4* __restrict__ mid_sf_u4,
    const uint8_t* __restrict__ w_down_scale,
    const float* __restrict__ w_down_sc,
    MoeTileMeta* __restrict__ d_tiles,
    const uint32_t* __restrict__ d_num_tiles,
    const int32_t* __restrict__ d_sorted_tok,
    const float* __restrict__ d_sorted_w,
    float* __restrict__ acc_scratch,
    uint32_t H,
    uint32_t I,
    size_t down_scale_exp_stride,
    float mid_scale2,
    const uint8_t* __restrict__ mid_qh_disc = nullptr,
    const uint8_t* __restrict__ mid_ql_disc = nullptr,
    uint32_t pdl_flags = 0u,
    uint32_t use_l2_hints = 1u,
    bool forward_tiles = false,
    uint32_t M = 0u,
    uint32_t hband_n = 0u)
{
    (void)mid_qh_disc;
    (void)mid_ql_disc;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    static_assert(BM == 64u || BM == 128u, "BM must be 64 or 128");
    const uint32_t num_tiles = pdl_ld_u32(&d_num_tiles[0]);
    const uint32_t tile_pos  = (hband_n > 0u) ? (blockIdx.x / hband_n) : blockIdx.y;
    if (tile_pos >= num_tiles) {
        pdl_wait_flags(pdl_flags);
        /* Do NOT fire premature PREEXIT from idle tail CTAs before active Stage-3 work runs. */
        return;
    }
    const uint32_t n_tile = (hband_n > 0u)
                                ? (blockIdx.y * hband_n + (blockIdx.x - tile_pos * hband_n))
                                : blockIdx.x;
    /* When forward_tiles=true (sorted descending-count tiles), launch largest tiles first!
     * Otherwise reverse tile order so newly produced Stage-2 tail tiles stay L2-hot. */
    const uint32_t tile_id = forward_tiles ? tile_pos : (num_tiles - 1u - tile_pos);
    uint32_t e, batch, tok_start;
    bool evict_fwd;
    moe_load_tile_meta(&d_tiles[tile_id], e, evict_fwd, batch, tok_start);
    /* In H-band mode, force L2::evict_first on streaming W_down so it never evicts the L2-hot acc_scratch band! */
    bool evict_w = true;
    if (hband_n == 0u) {
        evict_w = evict_fwd;
        if (!forward_tiles) {
            uint32_t prev_ex = 0xffffffffu;
            if (tile_id > 0u) {
                const uint32_t pw = pdl_ld_u32(reinterpret_cast<const uint32_t*>(&d_tiles[tile_id - 1u]));
                prev_ex = pw & 0x7fffu;
            }
            evict_w = (tile_id == 0u) || (prev_ex != e);
        }
    }

    const uint32_t tid      = threadIdx.x;
    const uint32_t warp     = tid >> 5;
    const uint32_t lane     = tid & 31u;
    const uint32_t wn       = warp >> 1; /* 0..1 -> 64 H-rows/warp */
    const uint32_t wm       = warp & 1u; /* 0..1 -> 64 toks/warp (BM=128) or 32 toks/warp (BM=64) */
    const uint32_t g        = lane >> 2;
    const uint32_t t        = lane & 3u;
    const uint32_t row_base = n_tile * 128u;
    const uint32_t g_w_row0 = e * H + row_base;
    const uint32_t n_k128   = I >> 7;
    const uint64_t J_i      = static_cast<uint64_t>(I >> 4);
    const uint64_t w_pol    = (tid == 0u && use_l2_hints != 0u) ? l2_policy_for_tile(evict_w) : 0ull;

    /* CTA-uniform half-tile skip when BM=128 & batch <= 64: cuts TMA mid transfer by 50%! */
    const bool     need_hi   = (BM == 128u) && (batch > 64u);
    constexpr uint32_t kWBytes = 8192u;
    const uint32_t mid_bytes = ONE_TERM ? (need_hi ? 8192u : 4096u) : (need_hi ? 16384u : 8192u);
    const uint32_t tx_bytes  = kWBytes + mid_bytes;

    extern __shared__ __align__(1024) uint8_t dsm[];
    struct Sm {
        union {
            struct {
                alignas(128) uint4 s_xh[2][BM][4];
                alignas(128) uint4 s_w[2][128][4];
                alignas(128) uint4 s_xl[ONE_TERM ? 1 : 2][ONE_TERM ? 1 : BM][4];
            } p;
            struct {
                alignas(128) __nv_bfloat16 s_out[BM][136]; /* 34,816 B (BM=128) or 17,408 B (BM=64) */
                alignas(16)  uint32_t      s_toks[BM];
                alignas(16)  float         s_rw[BM];
            } e;
        } u;
        uint64_t mb[2];
        uint64_t mb_early;
    };
    static_assert(sizeof(Sm) <= (ONE_TERM ? ((BM == 128u) ? kMoeDownTmaSmem1TermBm128 : kMoeDownTmaSmem1TermBm64)
                                          : ((BM == 128u) ? kMoeDownTmaSmemBm128      : kMoeDownTmaSmemBm64)),
                  "MoE Down TMA SMEM exceeds budget");
    Sm& sm = *reinterpret_cast<Sm*>(dsm);

    if (tid == 0u) {
        mbar_init(&sm.mb[0], 1u);
        mbar_init(&sm.mb[1], 1u);
        mbar_init(&sm.mb_early, 1u);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();

    /* Early-TMA: prefetch W_down k=0 on dedicated mb_early (zero split expect_tx across ACQBULK!). */
    if (n_k128 > 0u && tid == 0u) {
        mbar_expect_tx(&sm.mb_early, kWBytes);
        if (use_l2_hints != 0u) {
            tma_load_2d_hint(&sm.u.p.s_w[0][0][0], &tmapW, &sm.mb_early, 0, static_cast<int32_t>(g_w_row0), w_pol);
        } else {
            tma_load_2d(&sm.u.p.s_w[0][0][0], &tmapW, &sm.mb_early, 0, static_cast<int32_t>(g_w_row0));
        }
    }

    pdl_wait_flags(pdl_flags);

    auto issue = [&](uint32_t st, uint32_t k128) {
        if (tid == 0u) {
            mbar_expect_tx(&sm.mb[st], tx_bytes);
            const int32_t kc = static_cast<int32_t>(k128 << 6);
            tma_load_2d(&sm.u.p.s_xh[st][0][0],      &tmapMh, &sm.mb[st], kc, static_cast<int32_t>(tok_start));
            if constexpr (!ONE_TERM) {
                tma_load_2d(&sm.u.p.s_xl[st][0][0],  &tmapMl, &sm.mb[st], kc, static_cast<int32_t>(tok_start));
            }
            if constexpr (BM == 128u) {
                if (need_hi) {
                    tma_load_2d(&sm.u.p.s_xh[st][64][0], &tmapMh, &sm.mb[st], kc, static_cast<int32_t>(tok_start + 64u));
                    if constexpr (!ONE_TERM) {
                        tma_load_2d(&sm.u.p.s_xl[st][64][0], &tmapMl, &sm.mb[st], kc, static_cast<int32_t>(tok_start + 64u));
                    }
                }
            }
            if (use_l2_hints != 0u) {
                tma_load_2d_hint(&sm.u.p.s_w[st][0][0], &tmapW, &sm.mb[st], kc, static_cast<int32_t>(g_w_row0), w_pol);
            } else {
                tma_load_2d(&sm.u.p.s_w[st][0][0], &tmapW, &sm.mb[st], kc, static_cast<int32_t>(g_w_row0));
            }
        }
    };
    if (n_k128 > 0u && tid == 0u) {
        mbar_expect_tx(&sm.mb[0], mid_bytes);
        tma_load_2d(&sm.u.p.s_xh[0][0][0], &tmapMh, &sm.mb[0], 0, static_cast<int32_t>(tok_start));
        if constexpr (!ONE_TERM) {
            tma_load_2d(&sm.u.p.s_xl[0][0][0], &tmapMl, &sm.mb[0], 0, static_cast<int32_t>(tok_start));
        }
        if constexpr (BM == 128u) {
            if (need_hi) {
                tma_load_2d(&sm.u.p.s_xh[0][64][0], &tmapMh, &sm.mb[0], 0, static_cast<int32_t>(tok_start + 64u));
                if constexpr (!ONE_TERM) {
                    tma_load_2d(&sm.u.p.s_xl[0][64][0], &tmapMl, &sm.mb[0], 0, static_cast<int32_t>(tok_start + 64u));
                }
            }
        }
    }

    constexpr uint32_t kWarpIn = (BM == 128u) ? 8u : 4u; /* 64 or 32 tokens/warp */
    float d0[4][kWarpIn], d1[4][kWarpIn], d2[4][kWarpIn], d3[4][kWarpIn];
    #pragma unroll
    for (int im = 0; im < 4; ++im) {
        #pragma unroll
        for (uint32_t in = 0u; in < kWarpIn; ++in) {
            d0[im][in] = 0.0f; d1[im][in] = 0.0f; d2[im][in] = 0.0f; d3[im][in] = 0.0f;
        }
    }

    const uint32_t warp_tok0     = wm * (BM >> 1);
    const bool     wm_active     = (warp_tok0 < batch);
    const uint32_t ldm_tok_local = (lane & 7u) + ((lane >> 4) * 8u);
    const uint32_t ldm_c4_half   = (lane >> 3) & 1u;
    const uint32_t ldm_w_row0    = wn * 64u + (lane & 15u);
    const uint32_t ldm_w_c4_off  = (lane >> 4) & 1u;
    const uint32_t r0            = row_base + wn * 64u + g + ((t & 1u) ? 8u : 0u);
    const bool     vt            = (t < 2u);
    const uint32_t t0_loc        = warp_tok0 + t * 8u + g;
    const uint32_t t1_loc        = t0_loc + 32u;
    const uint32_t x0            = warp_tok0 + ldm_tok_local;
    const uint8_t* w_sb          = w_down_scale + static_cast<size_t>(e) * down_scale_exp_stride;

    auto load_sfa = [&](uint32_t k128, uint2& a0, uint2& a1, uint2& a2, uint2& a3) __attribute__((always_inline)) {
        a0 = (vt && r0 +  0u < H) ? moe_load_wsf_k128<ScaleLayout>(w_sb, r0 +  0u, k128, n_k128, J_i) : make_uint2(0u, 0u);
        a1 = (vt && r0 + 16u < H) ? moe_load_wsf_k128<ScaleLayout>(w_sb, r0 + 16u, k128, n_k128, J_i) : make_uint2(0u, 0u);
        a2 = (vt && r0 + 32u < H) ? moe_load_wsf_k128<ScaleLayout>(w_sb, r0 + 32u, k128, n_k128, J_i) : make_uint2(0u, 0u);
        a3 = (vt && r0 + 48u < H) ? moe_load_wsf_k128<ScaleLayout>(w_sb, r0 + 48u, k128, n_k128, J_i) : make_uint2(0u, 0u);
    };
    auto load_sfb = [&](uint32_t k128, uint4& b0, uint4& b1) __attribute__((always_inline)) {
        if constexpr (ONE_TERM) {
            /* 1-term mid_sf packs {hi_ks0, hi_ks1} as uint2 at [p_slot * n_k128 + k128]. */
            const uint2* mid_sf_1t = reinterpret_cast<const uint2*>(mid_sf_u4);
            const uint2 u0 = (t0_loc < batch) ? pdl_ld_u2(&mid_sf_1t[static_cast<size_t>(tok_start + t0_loc) * n_k128 + k128])
                                              : make_uint2(0u, 0u);
            b0 = make_uint4(u0.x, 0u, u0.y, 0u);
            if constexpr (BM == 128u) {
                const uint2 u1 = (t1_loc < batch) ? pdl_ld_u2(&mid_sf_1t[static_cast<size_t>(tok_start + t1_loc) * n_k128 + k128])
                                                  : make_uint2(0u, 0u);
                b1 = make_uint4(u1.x, 0u, u1.y, 0u);
            } else {
                b1 = make_uint4(0u, 0u, 0u, 0u);
            }
        } else {
            /* mid_sf_u4 packs {hi_ks0, lo_ks0, hi_ks1, lo_ks1} at [p_slot * n_k128 + k128]. */
            b0 = (t0_loc < batch) ? pdl_ld_u4(&mid_sf_u4[static_cast<size_t>(tok_start + t0_loc) * n_k128 + k128])
                                  : make_uint4(0u, 0u, 0u, 0u);
            if constexpr (BM == 128u) {
                b1 = (t1_loc < batch) ? pdl_ld_u4(&mid_sf_u4[static_cast<size_t>(tok_start + t1_loc) * n_k128 + k128])
                                      : make_uint4(0u, 0u, 0u, 0u);
            } else {
                b1 = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    uint2 sfa0 = make_uint2(0u, 0u), sfa1 = make_uint2(0u, 0u), sfa2 = make_uint2(0u, 0u), sfa3 = make_uint2(0u, 0u);
    uint4 sfb0 = make_uint4(0u, 0u, 0u, 0u), sfb1 = make_uint4(0u, 0u, 0u, 0u);
    if (n_k128 > 0u && wm_active) {
        load_sfa(0u, sfa0, sfa1, sfa2, sfa3);
        load_sfb(0u, sfb0, sfb1);
    }

    uint32_t ph_mask = 0u;
    for (uint32_t k128 = 0u; k128 < n_k128; ++k128) {
        const uint32_t st  = k128 & 1u;
        const uint32_t st1 = st ^ 1u;
        if (k128 + 1u < n_k128) issue(st1, k128 + 1u);
        if (k128 == 0u) mbar_wait(&sm.mb_early, 0u);
        mbar_wait(&sm.mb[st], (ph_mask >> st) & 1u);
        ph_mask ^= (1u << st);

        uint32_t a0[4], a1[4], a2[4], a3[4];
        uint32_t bh0 = 0u, bh1 = 0u, bh2 = 0u, bh3 = 0u;
        uint32_t bl0 = 0u, bl1 = 0u, bl2 = 0u, bl3 = 0u;

        if constexpr (BM == 128u) {
            if (wm_active) {
                if constexpr (ONE_TERM) {
                    dense_compute_ks0_1term<128u>(
                        d0, d1, d2, d3, a0, a1, a2, a3, bh0, bh1, bh2, bh3,
                        sm.u.p.s_w[st], sm.u.p.s_xh[st],
                        ldm_w_row0, ldm_w_c4_off, x0, ldm_c4_half,
                        sfa0.x, sfa1.x, sfa2.x, sfa3.x,
                        sfb0.x, sfb1.x);
                } else {
                    dense_compute_ks0_2term<128u>(
                        d0, d1, d2, d3, a0, a1, a2, a3, bh0, bh1, bh2, bh3,
                        sm.u.p.s_w[st], sm.u.p.s_xh[st], sm.u.p.s_xl[st],
                        ldm_w_row0, ldm_w_c4_off, x0, ldm_c4_half,
                        sfa0.x, sfa1.x, sfa2.x, sfa3.x,
                        sfb0.x, sfb0.y, sfb1.x, sfb1.y);
                }
            }
        } else {
            if (wm_active) {
                const uint32_t sfa_x[4] = {sfa0.x, sfa1.x, sfa2.x, sfa3.x};
                if constexpr (ONE_TERM) {
                    ldmatrix_x4(a0[0], a1[0], a2[0], a3[0], &sm.u.p.s_w[st][ldm_w_row0 +  0u][swiz_w64_u4(ldm_w_row0 +  0u, ldm_w_c4_off)]);
                    ldmatrix_x4(a0[1], a1[1], a2[1], a3[1], &sm.u.p.s_w[st][ldm_w_row0 + 16u][swiz_w64_u4(ldm_w_row0 + 16u, ldm_w_c4_off)]);
                    ldmatrix_x4(bh0, bh1, bh2, bh3,         &sm.u.p.s_xh[st][x0 +  0u][swiz_w64_u4(x0 +  0u, ldm_c4_half)]);
                    ldmatrix_x4(a0[2], a1[2], a2[2], a3[2], &sm.u.p.s_w[st][ldm_w_row0 + 32u][swiz_w64_u4(ldm_w_row0 + 32u, ldm_w_c4_off)]);
                    ldmatrix_x4(a0[3], a1[3], a2[3], a3[3], &sm.u.p.s_w[st][ldm_w_row0 + 48u][swiz_w64_u4(ldm_w_row0 + 48u, ldm_w_c4_off)]);
                    ldmatrix_x4(bl0, bl1, bl2, bl3,         &sm.u.p.s_xh[st][x0 + 16u][swiz_w64_u4(x0 + 16u, ldm_c4_half)]);
                    const uint32_t c4w = 2u + ldm_w_c4_off;
                    const uint32_t c4x = 2u + ldm_c4_half;
                    #pragma unroll
                    for (int im = 0; im < 4; ++im) {
                        mma_m16n8k64_nvf4_ue4m3<0u>(d0[im][0], d1[im][0], d2[im][0], d3[im][0], a0[im], a1[im], a2[im], a3[im], bh0, bh1, sfa_x[im], sfb0.x);
                        mma_m16n8k64_nvf4_ue4m3<1u>(d0[im][1], d1[im][1], d2[im][1], d3[im][1], a0[im], a1[im], a2[im], a3[im], bh2, bh3, sfa_x[im], sfb0.x);
                    }
                    ldmatrix_x4(bh0, bh1, bh2, bh3, &sm.u.p.s_xh[st][x0 + 0u][swiz_w64_u4(x0 + 0u, c4x)]);
                    #pragma unroll
                    for (int im = 0; im < 4; ++im) {
                        mma_m16n8k64_nvf4_ue4m3<2u>(d0[im][2], d1[im][2], d2[im][2], d3[im][2], a0[im], a1[im], a2[im], a3[im], bl0, bl1, sfa_x[im], sfb0.x);
                        mma_m16n8k64_nvf4_ue4m3<3u>(d0[im][3], d1[im][3], d2[im][3], d3[im][3], a0[im], a1[im], a2[im], a3[im], bl2, bl3, sfa_x[im], sfb0.x);
                        const uint32_t rw = ldm_w_row0 + static_cast<uint32_t>(im) * 16u;
                        ldmatrix_x4(a0[im], a1[im], a2[im], a3[im], &sm.u.p.s_w[st][rw][swiz_w64_u4(rw, c4w)]);
                    }
                } else {
                    ldmatrix_x4(a0[0], a1[0], a2[0], a3[0], &sm.u.p.s_w[st][ldm_w_row0 +  0u][swiz_w64_u4(ldm_w_row0 +  0u, ldm_w_c4_off)]);
                    ldmatrix_x4(a0[1], a1[1], a2[1], a3[1], &sm.u.p.s_w[st][ldm_w_row0 + 16u][swiz_w64_u4(ldm_w_row0 + 16u, ldm_w_c4_off)]);
                    ldmatrix_x4(bh0, bh1, bh2, bh3,         &sm.u.p.s_xh[st][x0 + 0u][swiz_w64_u4(x0 + 0u, ldm_c4_half)]);
                    ldmatrix_x4(a0[2], a1[2], a2[2], a3[2], &sm.u.p.s_w[st][ldm_w_row0 + 32u][swiz_w64_u4(ldm_w_row0 + 32u, ldm_w_c4_off)]);
                    ldmatrix_x4(a0[3], a1[3], a2[3], a3[3], &sm.u.p.s_w[st][ldm_w_row0 + 48u][swiz_w64_u4(ldm_w_row0 + 48u, ldm_w_c4_off)]);
                    ldmatrix_x4(bl0, bl1, bl2, bl3,         &sm.u.p.s_xl[st][x0 + 0u][swiz_w64_u4(x0 + 0u, ldm_c4_half)]);
                    #pragma unroll
                    for (int im = 0; im < 4; ++im) {
                        mma_m16n8k64_nvf4_ue4m3<0u>(d0[im][0], d1[im][0], d2[im][0], d3[im][0], a0[im], a1[im], a2[im], a3[im], bh0, bh1, sfa_x[im], sfb0.x);
                        mma_m16n8k64_nvf4_ue4m3<1u>(d0[im][1], d1[im][1], d2[im][1], d3[im][1], a0[im], a1[im], a2[im], a3[im], bh2, bh3, sfa_x[im], sfb0.x);
                    }
                    ldmatrix_x4(bh0, bh1, bh2, bh3, &sm.u.p.s_xh[st][x0 + 16u][swiz_w64_u4(x0 + 16u, ldm_c4_half)]);
                    #pragma unroll
                    for (int im = 0; im < 4; ++im) {
                        mma_m16n8k64_nvf4_ue4m3<0u>(d0[im][0], d1[im][0], d2[im][0], d3[im][0], a0[im], a1[im], a2[im], a3[im], bl0, bl1, sfa_x[im], sfb0.y);
                        mma_m16n8k64_nvf4_ue4m3<1u>(d0[im][1], d1[im][1], d2[im][1], d3[im][1], a0[im], a1[im], a2[im], a3[im], bl2, bl3, sfa_x[im], sfb0.y);
                    }
                    ldmatrix_x4(bl0, bl1, bl2, bl3, &sm.u.p.s_xl[st][x0 + 16u][swiz_w64_u4(x0 + 16u, ldm_c4_half)]);
                    #pragma unroll
                    for (int im = 0; im < 4; ++im) {
                        mma_m16n8k64_nvf4_ue4m3<2u>(d0[im][2], d1[im][2], d2[im][2], d3[im][2], a0[im], a1[im], a2[im], a3[im], bh0, bh1, sfa_x[im], sfb0.x);
                        mma_m16n8k64_nvf4_ue4m3<3u>(d0[im][3], d1[im][3], d2[im][3], d3[im][3], a0[im], a1[im], a2[im], a3[im], bh2, bh3, sfa_x[im], sfb0.x);
                    }
                    const uint32_t c4w = 2u + ldm_w_c4_off;
                    const uint32_t c4x = 2u + ldm_c4_half;
                    ldmatrix_x4(bh0, bh1, bh2, bh3, &sm.u.p.s_xh[st][x0 + 0u][swiz_w64_u4(x0 + 0u, c4x)]);
                    #pragma unroll
                    for (int im = 0; im < 4; ++im) {
                        mma_m16n8k64_nvf4_ue4m3<2u>(d0[im][2], d1[im][2], d2[im][2], d3[im][2], a0[im], a1[im], a2[im], a3[im], bl0, bl1, sfa_x[im], sfb0.y);
                        mma_m16n8k64_nvf4_ue4m3<3u>(d0[im][3], d1[im][3], d2[im][3], d3[im][3], a0[im], a1[im], a2[im], a3[im], bl2, bl3, sfa_x[im], sfb0.y);
                        const uint32_t rw = ldm_w_row0 + static_cast<uint32_t>(im) * 16u;
                        ldmatrix_x4(a0[im], a1[im], a2[im], a3[im], &sm.u.p.s_w[st][rw][swiz_w64_u4(rw, c4w)]);
                    }
                }
            }
        }

        uint2 n_a0 = make_uint2(0u, 0u), n_a1 = make_uint2(0u, 0u), n_a2 = make_uint2(0u, 0u), n_a3 = make_uint2(0u, 0u);
        uint4 n_b0 = make_uint4(0u, 0u, 0u, 0u), n_b1 = make_uint4(0u, 0u, 0u, 0u);
        if (k128 + 1u < n_k128 && wm_active) {
            load_sfa(k128 + 1u, n_a0, n_a1, n_a2, n_a3);
            load_sfb(k128 + 1u, n_b0, n_b1);
        }

        if constexpr (BM == 128u) {
            if (wm_active) {
                if constexpr (ONE_TERM) {
                    dense_compute_ks1_1term(
                        d0, d1, d2, d3, a0, a1, a2, a3, bh0, bh1, bh2, bh3,
                        sm.u.p.s_xh[st],
                        x0, ldm_c4_half,
                        sfa0.y, sfa1.y, sfa2.y, sfa3.y,
                        sfb0.z, sfb1.z);
                } else {
                    dense_compute_ks1_2term(
                        d0, d1, d2, d3, a0, a1, a2, a3, bh0, bh1, bh2, bh3,
                        sm.u.p.s_xh[st], sm.u.p.s_xl[st],
                        x0, ldm_c4_half,
                        sfa0.y, sfa1.y, sfa2.y, sfa3.y,
                        sfb0.z, sfb0.w, sfb1.z, sfb1.w);
                }
            }
        } else {
            if (wm_active) {
                const uint32_t sfa_y[4] = {sfa0.y, sfa1.y, sfa2.y, sfa3.y};
                const uint32_t c4x = 2u + ldm_c4_half;
                if constexpr (ONE_TERM) {
                    ldmatrix_x4(bl0, bl1, bl2, bl3, &sm.u.p.s_xh[st][x0 + 16u][swiz_w64_u4(x0 + 16u, c4x)]);
                    #pragma unroll
                    for (int im = 0; im < 4; ++im) {
                        mma_m16n8k64_nvf4_ue4m3<0u>(d0[im][0], d1[im][0], d2[im][0], d3[im][0], a0[im], a1[im], a2[im], a3[im], bh0, bh1, sfa_y[im], sfb0.z);
                        mma_m16n8k64_nvf4_ue4m3<1u>(d0[im][1], d1[im][1], d2[im][1], d3[im][1], a0[im], a1[im], a2[im], a3[im], bh2, bh3, sfa_y[im], sfb0.z);
                    }
                    #pragma unroll
                    for (int im = 0; im < 4; ++im) {
                        mma_m16n8k64_nvf4_ue4m3<2u>(d0[im][2], d1[im][2], d2[im][2], d3[im][2], a0[im], a1[im], a2[im], a3[im], bl0, bl1, sfa_y[im], sfb0.z);
                        mma_m16n8k64_nvf4_ue4m3<3u>(d0[im][3], d1[im][3], d2[im][3], d3[im][3], a0[im], a1[im], a2[im], a3[im], bl2, bl3, sfa_y[im], sfb0.z);
                    }
                } else {
                    ldmatrix_x4(bl0, bl1, bl2, bl3, &sm.u.p.s_xl[st][x0 + 0u][swiz_w64_u4(x0 + 0u, c4x)]);
                    #pragma unroll
                    for (int im = 0; im < 4; ++im) {
                        mma_m16n8k64_nvf4_ue4m3<0u>(d0[im][0], d1[im][0], d2[im][0], d3[im][0], a0[im], a1[im], a2[im], a3[im], bh0, bh1, sfa_y[im], sfb0.z);
                        mma_m16n8k64_nvf4_ue4m3<1u>(d0[im][1], d1[im][1], d2[im][1], d3[im][1], a0[im], a1[im], a2[im], a3[im], bh2, bh3, sfa_y[im], sfb0.z);
                    }
                    ldmatrix_x4(bh0, bh1, bh2, bh3, &sm.u.p.s_xh[st][x0 + 16u][swiz_w64_u4(x0 + 16u, c4x)]);
                    #pragma unroll
                    for (int im = 0; im < 4; ++im) {
                        mma_m16n8k64_nvf4_ue4m3<0u>(d0[im][0], d1[im][0], d2[im][0], d3[im][0], a0[im], a1[im], a2[im], a3[im], bl0, bl1, sfa_y[im], sfb0.w);
                        mma_m16n8k64_nvf4_ue4m3<1u>(d0[im][1], d1[im][1], d2[im][1], d3[im][1], a0[im], a1[im], a2[im], a3[im], bl2, bl3, sfa_y[im], sfb0.w);
                    }
                    ldmatrix_x4(bl0, bl1, bl2, bl3, &sm.u.p.s_xl[st][x0 + 16u][swiz_w64_u4(x0 + 16u, c4x)]);
                    #pragma unroll
                    for (int im = 0; im < 4; ++im) {
                        mma_m16n8k64_nvf4_ue4m3<2u>(d0[im][2], d1[im][2], d2[im][2], d3[im][2], a0[im], a1[im], a2[im], a3[im], bh0, bh1, sfa_y[im], sfb0.z);
                        mma_m16n8k64_nvf4_ue4m3<3u>(d0[im][3], d1[im][3], d2[im][3], d3[im][3], a0[im], a1[im], a2[im], a3[im], bh2, bh3, sfa_y[im], sfb0.z);
                    }
                    #pragma unroll
                    for (int im = 0; im < 4; ++im) {
                        mma_m16n8k64_nvf4_ue4m3<2u>(d0[im][2], d1[im][2], d2[im][2], d3[im][2], a0[im], a1[im], a2[im], a3[im], bl0, bl1, sfa_y[im], sfb0.w);
                        mma_m16n8k64_nvf4_ue4m3<3u>(d0[im][3], d1[im][3], d2[im][3], d3[im][3], a0[im], a1[im], a2[im], a3[im], bl2, bl3, sfa_y[im], sfb0.w);
                    }
                }
            }
        }
        __syncthreads();
        sfa0 = n_a0; sfa1 = n_a1; sfa2 = n_a2; sfa3 = n_a3;
        sfb0 = n_b0; sfb1 = n_b1;
    }

    pdl_signal_flags(pdl_flags);

    const float w_gs = ((w_down_sc != nullptr) ? w_down_sc[e] : 1.0f) * mid_scale2;
    if (tid < BM) {
        if (tid < batch) {
            sm.u.e.s_toks[tid] = pdl_ld_u32(reinterpret_cast<const uint32_t*>(&d_sorted_tok[tok_start + tid]));
            sm.u.e.s_rw[tid]   = pdl_load_dep_f32(&d_sorted_w[tok_start + tid]) * w_gs;
        } else {
            sm.u.e.s_toks[tid] = 0u;
            sm.u.e.s_rw[tid]   = 0.0f;
        }
    }
    __syncthreads();

    if (wm_active) {
        #pragma unroll
        for (uint32_t im = 0u; im < 4u; ++im) {
            const uint32_t rr0 = wn * 64u + im * 16u + g;
            const uint32_t rr1 = rr0 + 8u;
            #pragma unroll
            for (uint32_t in = 0u; in < kWarpIn; ++in) {
                const uint32_t ta = warp_tok0 + in * 8u + t * 2u;
                const uint32_t tb = ta + 1u;
                if (ta < batch) {
                    const float sa = sm.u.e.s_rw[ta];
                    sm.u.e.s_out[ta][rr0] = __float2bfloat16_rn(d0[im][in] * sa);
                    sm.u.e.s_out[ta][rr1] = __float2bfloat16_rn(d2[im][in] * sa);
                }
                if (tb < batch) {
                    const float sb = sm.u.e.s_rw[tb];
                    sm.u.e.s_out[tb][rr0] = __float2bfloat16_rn(d1[im][in] * sb);
                    sm.u.e.s_out[tb][rr1] = __float2bfloat16_rn(d3[im][in] * sb);
                }
            }
        }
    }
    __syncthreads();

    /* Vectorized 128-bit FP32 scatter-add into acc_scratch:
     * - hband_n == 0: row-major  [M, H]                 at acc_scratch[tok_id * H + row_base + c0]
     * - hband_n >  0: band-major [num_bands, M, band_H] at acc_scratch[(band * M + tok_id) * band_H + local_n * 128 + c0]
     * Recompute band/local_n after MMA writeback so zero extra registers stay live across the K-loop!
     * Note: Do NOT issue discard.global.L2 on mid_q_hi/mid_q_lo here: partial tiles (batch < BM)
     * issue 2D TMA box loads [tok_start, tok_start + BM) that overlap subsequent tiles. */
    const uint32_t ep_tile_pos   = (hband_n > 0u) ? (blockIdx.x / hband_n) : blockIdx.y;
    const uint32_t ep_local_n    = (hband_n > 0u) ? (blockIdx.x - ep_tile_pos * hband_n) : 0u;
    const uint32_t ep_row_base   = (hband_n > 0u)
                                       ? ((blockIdx.y * hband_n + ep_local_n) * 128u)
                                       : (blockIdx.x * 128u);
    const uint32_t acc_stride    = (hband_n > 0u) ? (hband_n << 7) : H;
    const uint32_t acc_col_base  = (hband_n > 0u) ? (ep_local_n << 7) : ep_row_base;
    float* const   acc_band_base = (hband_n > 0u)
                                       ? (acc_scratch + static_cast<size_t>(blockIdx.y) * static_cast<size_t>(M) * static_cast<size_t>(acc_stride))
                                       : acc_scratch;
    for (uint32_t tok = warp; tok < batch; tok += 4u) {
        float* dst = acc_band_base + static_cast<size_t>(sm.u.e.s_toks[tok]) * acc_stride + acc_col_base;
        const uint32_t c0 = lane * 4u;
        if (ep_row_base + c0 + 4u <= H) {
            const uint2 v = *reinterpret_cast<const uint2*>(&sm.u.e.s_out[tok][c0]);
            red_add_f32x4(dst + c0,
                          bf16x2_lo_f32(v.x), bf16x2_hi_f32(v.x),
                          bf16x2_lo_f32(v.y), bf16x2_hi_f32(v.y));
        }
    }
#else
    (void)tmapW; (void)tmapMh; (void)tmapMl; (void)mid_sf_u4; (void)w_down_scale; (void)w_down_sc;
    (void)d_tiles; (void)d_num_tiles; (void)d_sorted_tok; (void)d_sorted_w; (void)acc_scratch;
    (void)H; (void)I; (void)down_scale_exp_stride; (void)mid_scale2; (void)pdl_flags; (void)use_l2_hints;
    (void)forward_tiles; (void)M; (void)hband_n;
#endif
}

/* Opt-In BN=256 (8-warp, 256 H-cols/CTA) Full-TMA 2-Term NVFP4 MoE Down-Proj + Weighted Scatter-Add.
 * Halves mid_q_hi/mid_q_lo/mid_sf TMA & L2 traffic (16x -> 8x across H=2048) and CTA launch count
 * while keeping identical 8-warp/SM occupancy and 100% bit-exact 2-term math! */
static constexpr uint32_t kMoeDownTmaBn256SmemBm128      = 70656u; /* 1 CTA/SM (8 warps/SM) */
static constexpr uint32_t kMoeDownTmaBn256SmemBm64       = 51200u; /* 1 CTA/SM (8 warps/SM) */

template <uint32_t BM, WeightScaleLayout ScaleLayout, bool ONE_TERM = false>
__global__ void __launch_bounds__(256, 1) k_moe_nvfp4_2term_down_tma_bn256(
    const __grid_constant__ CUtensorMap tmapW,
    const __grid_constant__ CUtensorMap tmapMh,
    const __grid_constant__ CUtensorMap tmapMl,
    const uint4* __restrict__ mid_sf_u4,
    const uint8_t* __restrict__ w_down_scale,
    const float* __restrict__ w_down_sc,
    MoeTileMeta* __restrict__ d_tiles,
    const uint32_t* __restrict__ d_num_tiles,
    const int32_t* __restrict__ d_sorted_tok,
    const float* __restrict__ d_sorted_w,
    float* __restrict__ acc_scratch,
    uint32_t H,
    uint32_t I,
    size_t down_scale_exp_stride,
    float mid_scale2,
    uint32_t pdl_flags = 0u,
    uint32_t use_l2_hints = 1u,
    bool forward_tiles = false,
    uint32_t M = 0u,
    uint32_t hband_n256 = 0u) /* band width in 256-col tiles (e.g. 2 => 512 cols = hband_n=4!) */
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    static_assert(BM == 64u || BM == 128u, "BM must be 64 or 128");
    const uint32_t num_tiles = pdl_ld_u32(&d_num_tiles[0]);
    const uint32_t tile_pos  = (hband_n256 > 0u) ? (blockIdx.x / hband_n256) : blockIdx.y;
    if (tile_pos >= num_tiles) {
        pdl_wait_flags(pdl_flags);
        return;
    }
    const uint32_t n_tile = (hband_n256 > 0u)
                                ? (blockIdx.y * hband_n256 + (blockIdx.x - tile_pos * hband_n256))
                                : blockIdx.x;
    const uint32_t tile_id = forward_tiles ? tile_pos : (num_tiles - 1u - tile_pos);
    uint32_t e, batch, tok_start;
    bool evict_fwd;
    moe_load_tile_meta(&d_tiles[tile_id], e, evict_fwd, batch, tok_start);
    bool evict_w = true;
    if (hband_n256 == 0u) {
        evict_w = evict_fwd;
        if (!forward_tiles) {
            uint32_t prev_ex = 0xffffffffu;
            if (tile_id > 0u) {
                const uint32_t pw = pdl_ld_u32(reinterpret_cast<const uint32_t*>(&d_tiles[tile_id - 1u]));
                prev_ex = pw & 0x7fffu;
            }
            evict_w = (tile_id == 0u) || (prev_ex != e);
        }
    }

    const uint32_t tid      = threadIdx.x;
    const uint32_t warp     = tid >> 5;
    const uint32_t lane     = tid & 31u;
    const uint32_t wn       = warp >> 1; /* 0..3 -> 64 H-rows/warp (256 H-rows/CTA) */
    const uint32_t wm       = warp & 1u; /* 0..1 -> 64 toks/warp (BM=128) or 32 toks/warp (BM=64) */
    const uint32_t g        = lane >> 2;
    const uint32_t t        = lane & 3u;
    const uint32_t row_base = n_tile * 256u;
    const uint32_t g_w_row0 = e * H + row_base;
    const uint32_t n_k128   = I >> 7;
    const uint64_t J_i      = static_cast<uint64_t>(I >> 4);
    const uint64_t w_pol    = (tid == 0u && use_l2_hints != 0u) ? l2_policy_for_tile(evict_w) : 0ull;

    const bool     need_hi   = (BM == 128u) && (batch > 64u);
    constexpr uint32_t kWBytes = 16384u;
    const uint32_t mid_bytes = ONE_TERM ? (need_hi ? 8192u : 4096u) : (need_hi ? 16384u : 8192u);
    const uint32_t tx_bytes  = kWBytes + mid_bytes;

    extern __shared__ __align__(1024) uint8_t dsm[];
    struct Sm {
        union {
            struct {
                alignas(128) uint4 s_xh[2][BM][4];
                alignas(128) uint4 s_w[2][256][4];
                alignas(128) uint4 s_xl[ONE_TERM ? 1 : 2][ONE_TERM ? 1 : BM][4];
            } p;
            struct {
                alignas(128) __nv_bfloat16 s_out[BM][264]; /* 67,584 B (BM=128) or 33,792 B (BM=64) */
                alignas(16)  uint32_t      s_toks[BM];
                alignas(16)  float         s_rw[BM];
            } e;
        } u;
        uint64_t mb[2];
        uint64_t mb_early;
    };
    static_assert(sizeof(Sm) <= ((BM == 128u) ? kMoeDownTmaBn256SmemBm128 : kMoeDownTmaBn256SmemBm64),
                  "MoE Down BN256 TMA SMEM exceeds budget");
    Sm& sm = *reinterpret_cast<Sm*>(dsm);

    if (tid == 0u) {
        mbar_init(&sm.mb[0], 1u);
        mbar_init(&sm.mb[1], 1u);
        mbar_init(&sm.mb_early, 1u);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();

    if (n_k128 > 0u && tid == 0u) {
        mbar_expect_tx(&sm.mb_early, kWBytes);
        if (use_l2_hints != 0u) {
            tma_load_2d_hint(&sm.u.p.s_w[0][0][0],   &tmapW, &sm.mb_early, 0, static_cast<int32_t>(g_w_row0),        w_pol);
            tma_load_2d_hint(&sm.u.p.s_w[0][128][0], &tmapW, &sm.mb_early, 0, static_cast<int32_t>(g_w_row0 + 128u), w_pol);
        } else {
            tma_load_2d(&sm.u.p.s_w[0][0][0],   &tmapW, &sm.mb_early, 0, static_cast<int32_t>(g_w_row0));
            tma_load_2d(&sm.u.p.s_w[0][128][0], &tmapW, &sm.mb_early, 0, static_cast<int32_t>(g_w_row0 + 128u));
        }
    }

    pdl_wait_flags(pdl_flags);

    auto issue = [&](uint32_t st, uint32_t k128) {
        if (tid == 0u) {
            mbar_expect_tx(&sm.mb[st], tx_bytes);
            const int32_t kc = static_cast<int32_t>(k128 << 6);
            tma_load_2d(&sm.u.p.s_xh[st][0][0], &tmapMh, &sm.mb[st], kc, static_cast<int32_t>(tok_start));
            if constexpr (!ONE_TERM) {
                tma_load_2d(&sm.u.p.s_xl[st][0][0], &tmapMl, &sm.mb[st], kc, static_cast<int32_t>(tok_start));
            }
            if constexpr (BM == 128u) {
                if (need_hi) {
                    tma_load_2d(&sm.u.p.s_xh[st][64][0], &tmapMh, &sm.mb[st], kc, static_cast<int32_t>(tok_start + 64u));
                    if constexpr (!ONE_TERM) {
                        tma_load_2d(&sm.u.p.s_xl[st][64][0], &tmapMl, &sm.mb[st], kc, static_cast<int32_t>(tok_start + 64u));
                    }
                }
            }
            if (use_l2_hints != 0u) {
                tma_load_2d_hint(&sm.u.p.s_w[st][0][0],   &tmapW, &sm.mb[st], kc, static_cast<int32_t>(g_w_row0),        w_pol);
                tma_load_2d_hint(&sm.u.p.s_w[st][128][0], &tmapW, &sm.mb[st], kc, static_cast<int32_t>(g_w_row0 + 128u), w_pol);
            } else {
                tma_load_2d(&sm.u.p.s_w[st][0][0],   &tmapW, &sm.mb[st], kc, static_cast<int32_t>(g_w_row0));
                tma_load_2d(&sm.u.p.s_w[st][128][0], &tmapW, &sm.mb[st], kc, static_cast<int32_t>(g_w_row0 + 128u));
            }
        }
    };
    if (n_k128 > 0u && tid == 0u) {
        mbar_expect_tx(&sm.mb[0], mid_bytes);
        tma_load_2d(&sm.u.p.s_xh[0][0][0], &tmapMh, &sm.mb[0], 0, static_cast<int32_t>(tok_start));
        if constexpr (!ONE_TERM) {
            tma_load_2d(&sm.u.p.s_xl[0][0][0], &tmapMl, &sm.mb[0], 0, static_cast<int32_t>(tok_start));
        }
        if constexpr (BM == 128u) {
            if (need_hi) {
                tma_load_2d(&sm.u.p.s_xh[0][64][0], &tmapMh, &sm.mb[0], 0, static_cast<int32_t>(tok_start + 64u));
                if constexpr (!ONE_TERM) {
                    tma_load_2d(&sm.u.p.s_xl[0][64][0], &tmapMl, &sm.mb[0], 0, static_cast<int32_t>(tok_start + 64u));
                }
            }
        }
    }

    constexpr uint32_t kWarpIn = (BM == 128u) ? 8u : 4u;
    float d0[4][kWarpIn], d1[4][kWarpIn], d2[4][kWarpIn], d3[4][kWarpIn];
    #pragma unroll
    for (int im = 0; im < 4; ++im) {
        #pragma unroll
        for (uint32_t in = 0u; in < kWarpIn; ++in) {
            d0[im][in] = 0.0f; d1[im][in] = 0.0f; d2[im][in] = 0.0f; d3[im][in] = 0.0f;
        }
    }

    const uint32_t warp_tok0     = wm * (BM >> 1);
    const bool     wm_active     = (warp_tok0 < batch);
    const uint32_t ldm_tok_local = (lane & 7u) + ((lane >> 4) * 8u);
    const uint32_t ldm_c4_half   = (lane >> 3) & 1u;
    const uint32_t ldm_w_row0    = wn * 64u + (lane & 15u);
    const uint32_t ldm_w_c4_off  = (lane >> 4) & 1u;
    const uint32_t r0            = row_base + wn * 64u + g + ((t & 1u) ? 8u : 0u);
    const bool     vt            = (t < 2u);
    const uint32_t t0_loc        = warp_tok0 + t * 8u + g;
    const uint32_t t1_loc        = t0_loc + 32u;
    const uint32_t x0            = warp_tok0 + ldm_tok_local;
    const uint8_t* w_sb          = w_down_scale + static_cast<size_t>(e) * down_scale_exp_stride;

    auto load_sfa = [&](uint32_t k128, uint2& a0, uint2& a1, uint2& a2, uint2& a3) __attribute__((always_inline)) {
        a0 = (vt && r0 +  0u < H) ? moe_load_wsf_k128<ScaleLayout>(w_sb, r0 +  0u, k128, n_k128, J_i) : make_uint2(0u, 0u);
        a1 = (vt && r0 + 16u < H) ? moe_load_wsf_k128<ScaleLayout>(w_sb, r0 + 16u, k128, n_k128, J_i) : make_uint2(0u, 0u);
        a2 = (vt && r0 + 32u < H) ? moe_load_wsf_k128<ScaleLayout>(w_sb, r0 + 32u, k128, n_k128, J_i) : make_uint2(0u, 0u);
        a3 = (vt && r0 + 48u < H) ? moe_load_wsf_k128<ScaleLayout>(w_sb, r0 + 48u, k128, n_k128, J_i) : make_uint2(0u, 0u);
    };
    auto load_sfb = [&](uint32_t k128, uint4& b0, uint4& b1) __attribute__((always_inline)) {
        if constexpr (ONE_TERM) {
            const uint2* mid_sf_1t = reinterpret_cast<const uint2*>(mid_sf_u4);
            const uint2 u0 = (t0_loc < batch) ? pdl_ld_u2(&mid_sf_1t[static_cast<size_t>(tok_start + t0_loc) * n_k128 + k128])
                                              : make_uint2(0u, 0u);
            b0 = make_uint4(u0.x, 0u, u0.y, 0u);
            if constexpr (BM == 128u) {
                const uint2 u1 = (t1_loc < batch) ? pdl_ld_u2(&mid_sf_1t[static_cast<size_t>(tok_start + t1_loc) * n_k128 + k128])
                                                  : make_uint2(0u, 0u);
                b1 = make_uint4(u1.x, 0u, u1.y, 0u);
            } else {
                b1 = make_uint4(0u, 0u, 0u, 0u);
            }
        } else {
            b0 = (t0_loc < batch) ? pdl_ld_u4(&mid_sf_u4[static_cast<size_t>(tok_start + t0_loc) * n_k128 + k128])
                                  : make_uint4(0u, 0u, 0u, 0u);
            if constexpr (BM == 128u) {
                b1 = (t1_loc < batch) ? pdl_ld_u4(&mid_sf_u4[static_cast<size_t>(tok_start + t1_loc) * n_k128 + k128])
                                      : make_uint4(0u, 0u, 0u, 0u);
            } else {
                b1 = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    uint2 sfa0 = make_uint2(0u, 0u), sfa1 = make_uint2(0u, 0u), sfa2 = make_uint2(0u, 0u), sfa3 = make_uint2(0u, 0u);
    uint4 sfb0 = make_uint4(0u, 0u, 0u, 0u), sfb1 = make_uint4(0u, 0u, 0u, 0u);
    if (n_k128 > 0u && wm_active) {
        load_sfa(0u, sfa0, sfa1, sfa2, sfa3);
        load_sfb(0u, sfb0, sfb1);
    }

    uint32_t ph_mask = 0u;
    for (uint32_t k128 = 0u; k128 < n_k128; ++k128) {
        const uint32_t st  = k128 & 1u;
        const uint32_t st1 = st ^ 1u;
        if (k128 + 1u < n_k128) issue(st1, k128 + 1u);
        if (k128 == 0u) mbar_wait(&sm.mb_early, 0u);
        mbar_wait(&sm.mb[st], (ph_mask >> st) & 1u);
        ph_mask ^= (1u << st);

        uint32_t a0[4], a1[4], a2[4], a3[4];
        uint32_t bh0 = 0u, bh1 = 0u, bh2 = 0u, bh3 = 0u;
        uint32_t bl0 = 0u, bl1 = 0u, bl2 = 0u, bl3 = 0u;

        if constexpr (BM == 128u) {
            if (wm_active) {
                if constexpr (ONE_TERM) {
                    dense_compute_ks0_1term<256u>(
                        d0, d1, d2, d3, a0, a1, a2, a3, bh0, bh1, bh2, bh3,
                        sm.u.p.s_w[st], sm.u.p.s_xh[st],
                        ldm_w_row0, ldm_w_c4_off, x0, ldm_c4_half,
                        sfa0.x, sfa1.x, sfa2.x, sfa3.x,
                        sfb0.x, sfb1.x);
                } else {
                    dense_compute_ks0_2term<256u>(
                        d0, d1, d2, d3, a0, a1, a2, a3, bh0, bh1, bh2, bh3,
                        sm.u.p.s_w[st], sm.u.p.s_xh[st], sm.u.p.s_xl[st],
                        ldm_w_row0, ldm_w_c4_off, x0, ldm_c4_half,
                        sfa0.x, sfa1.x, sfa2.x, sfa3.x,
                        sfb0.x, sfb0.y, sfb1.x, sfb1.y);
                }
            }
        } else {
            if (wm_active) {
                const uint32_t sfa_x[4] = {sfa0.x, sfa1.x, sfa2.x, sfa3.x};
                if constexpr (ONE_TERM) {
                    ldmatrix_x4(a0[0], a1[0], a2[0], a3[0], &sm.u.p.s_w[st][ldm_w_row0 +  0u][swiz_w64_u4(ldm_w_row0 +  0u, ldm_w_c4_off)]);
                    ldmatrix_x4(a0[1], a1[1], a2[1], a3[1], &sm.u.p.s_w[st][ldm_w_row0 + 16u][swiz_w64_u4(ldm_w_row0 + 16u, ldm_w_c4_off)]);
                    ldmatrix_x4(bh0, bh1, bh2, bh3,         &sm.u.p.s_xh[st][x0 +  0u][swiz_w64_u4(x0 +  0u, ldm_c4_half)]);
                    ldmatrix_x4(a0[2], a1[2], a2[2], a3[2], &sm.u.p.s_w[st][ldm_w_row0 + 32u][swiz_w64_u4(ldm_w_row0 + 32u, ldm_w_c4_off)]);
                    ldmatrix_x4(a0[3], a1[3], a2[3], a3[3], &sm.u.p.s_w[st][ldm_w_row0 + 48u][swiz_w64_u4(ldm_w_row0 + 48u, ldm_w_c4_off)]);
                    ldmatrix_x4(bl0, bl1, bl2, bl3,         &sm.u.p.s_xh[st][x0 + 16u][swiz_w64_u4(x0 + 16u, ldm_c4_half)]);
                    const uint32_t c4w = 2u + ldm_w_c4_off;
                    const uint32_t c4x = 2u + ldm_c4_half;
                    #pragma unroll
                    for (int im = 0; im < 4; ++im) {
                        mma_m16n8k64_nvf4_ue4m3<0u>(d0[im][0], d1[im][0], d2[im][0], d3[im][0], a0[im], a1[im], a2[im], a3[im], bh0, bh1, sfa_x[im], sfb0.x);
                        mma_m16n8k64_nvf4_ue4m3<1u>(d0[im][1], d1[im][1], d2[im][1], d3[im][1], a0[im], a1[im], a2[im], a3[im], bh2, bh3, sfa_x[im], sfb0.x);
                    }
                    ldmatrix_x4(bh0, bh1, bh2, bh3, &sm.u.p.s_xh[st][x0 + 0u][swiz_w64_u4(x0 + 0u, c4x)]);
                    #pragma unroll
                    for (int im = 0; im < 4; ++im) {
                        mma_m16n8k64_nvf4_ue4m3<2u>(d0[im][2], d1[im][2], d2[im][2], d3[im][2], a0[im], a1[im], a2[im], a3[im], bl0, bl1, sfa_x[im], sfb0.x);
                        mma_m16n8k64_nvf4_ue4m3<3u>(d0[im][3], d1[im][3], d2[im][3], d3[im][3], a0[im], a1[im], a2[im], a3[im], bl2, bl3, sfa_x[im], sfb0.x);
                        const uint32_t rw = ldm_w_row0 + static_cast<uint32_t>(im) * 16u;
                        ldmatrix_x4(a0[im], a1[im], a2[im], a3[im], &sm.u.p.s_w[st][rw][swiz_w64_u4(rw, c4w)]);
                    }
                } else {
                    ldmatrix_x4(a0[0], a1[0], a2[0], a3[0], &sm.u.p.s_w[st][ldm_w_row0 +  0u][swiz_w64_u4(ldm_w_row0 +  0u, ldm_w_c4_off)]);
                    ldmatrix_x4(a0[1], a1[1], a2[1], a3[1], &sm.u.p.s_w[st][ldm_w_row0 + 16u][swiz_w64_u4(ldm_w_row0 + 16u, ldm_w_c4_off)]);
                    ldmatrix_x4(bh0, bh1, bh2, bh3,         &sm.u.p.s_xh[st][x0 + 0u][swiz_w64_u4(x0 + 0u, ldm_c4_half)]);
                    ldmatrix_x4(a0[2], a1[2], a2[2], a3[2], &sm.u.p.s_w[st][ldm_w_row0 + 32u][swiz_w64_u4(ldm_w_row0 + 32u, ldm_w_c4_off)]);
                    ldmatrix_x4(a0[3], a1[3], a2[3], a3[3], &sm.u.p.s_w[st][ldm_w_row0 + 48u][swiz_w64_u4(ldm_w_row0 + 48u, ldm_w_c4_off)]);
                    ldmatrix_x4(bl0, bl1, bl2, bl3,         &sm.u.p.s_xl[st][x0 + 0u][swiz_w64_u4(x0 + 0u, ldm_c4_half)]);
                    #pragma unroll
                    for (int im = 0; im < 4; ++im) {
                        mma_m16n8k64_nvf4_ue4m3<0u>(d0[im][0], d1[im][0], d2[im][0], d3[im][0], a0[im], a1[im], a2[im], a3[im], bh0, bh1, sfa_x[im], sfb0.x);
                        mma_m16n8k64_nvf4_ue4m3<1u>(d0[im][1], d1[im][1], d2[im][1], d3[im][1], a0[im], a1[im], a2[im], a3[im], bh2, bh3, sfa_x[im], sfb0.x);
                    }
                    ldmatrix_x4(bh0, bh1, bh2, bh3, &sm.u.p.s_xh[st][x0 + 16u][swiz_w64_u4(x0 + 16u, ldm_c4_half)]);
                    #pragma unroll
                    for (int im = 0; im < 4; ++im) {
                        mma_m16n8k64_nvf4_ue4m3<0u>(d0[im][0], d1[im][0], d2[im][0], d3[im][0], a0[im], a1[im], a2[im], a3[im], bl0, bl1, sfa_x[im], sfb0.y);
                        mma_m16n8k64_nvf4_ue4m3<1u>(d0[im][1], d1[im][1], d2[im][1], d3[im][1], a0[im], a1[im], a2[im], a3[im], bl2, bl3, sfa_x[im], sfb0.y);
                    }
                    ldmatrix_x4(bl0, bl1, bl2, bl3, &sm.u.p.s_xl[st][x0 + 16u][swiz_w64_u4(x0 + 16u, ldm_c4_half)]);
                    #pragma unroll
                    for (int im = 0; im < 4; ++im) {
                        mma_m16n8k64_nvf4_ue4m3<2u>(d0[im][2], d1[im][2], d2[im][2], d3[im][2], a0[im], a1[im], a2[im], a3[im], bh0, bh1, sfa_x[im], sfb0.x);
                        mma_m16n8k64_nvf4_ue4m3<3u>(d0[im][3], d1[im][3], d2[im][3], d3[im][3], a0[im], a1[im], a2[im], a3[im], bh2, bh3, sfa_x[im], sfb0.x);
                    }
                    const uint32_t c4w = 2u + ldm_w_c4_off;
                    const uint32_t c4x = 2u + ldm_c4_half;
                    ldmatrix_x4(bh0, bh1, bh2, bh3, &sm.u.p.s_xh[st][x0 + 0u][swiz_w64_u4(x0 + 0u, c4x)]);
                    #pragma unroll
                    for (int im = 0; im < 4; ++im) {
                        mma_m16n8k64_nvf4_ue4m3<2u>(d0[im][2], d1[im][2], d2[im][2], d3[im][2], a0[im], a1[im], a2[im], a3[im], bl0, bl1, sfa_x[im], sfb0.y);
                        mma_m16n8k64_nvf4_ue4m3<3u>(d0[im][3], d1[im][3], d2[im][3], d3[im][3], a0[im], a1[im], a2[im], a3[im], bl2, bl3, sfa_x[im], sfb0.y);
                        const uint32_t rw = ldm_w_row0 + static_cast<uint32_t>(im) * 16u;
                        ldmatrix_x4(a0[im], a1[im], a2[im], a3[im], &sm.u.p.s_w[st][rw][swiz_w64_u4(rw, c4w)]);
                    }
                }
            }
        }

        uint2 n_a0 = make_uint2(0u, 0u), n_a1 = make_uint2(0u, 0u), n_a2 = make_uint2(0u, 0u), n_a3 = make_uint2(0u, 0u);
        uint4 n_b0 = make_uint4(0u, 0u, 0u, 0u), n_b1 = make_uint4(0u, 0u, 0u, 0u);
        if (k128 + 1u < n_k128 && wm_active) {
            load_sfa(k128 + 1u, n_a0, n_a1, n_a2, n_a3);
            load_sfb(k128 + 1u, n_b0, n_b1);
        }

        if constexpr (BM == 128u) {
            if (wm_active) {
                if constexpr (ONE_TERM) {
                    dense_compute_ks1_1term(
                        d0, d1, d2, d3, a0, a1, a2, a3, bh0, bh1, bh2, bh3,
                        sm.u.p.s_xh[st],
                        x0, ldm_c4_half,
                        sfa0.y, sfa1.y, sfa2.y, sfa3.y,
                        sfb0.z, sfb1.z);
                } else {
                    dense_compute_ks1_2term(
                        d0, d1, d2, d3, a0, a1, a2, a3, bh0, bh1, bh2, bh3,
                        sm.u.p.s_xh[st], sm.u.p.s_xl[st],
                        x0, ldm_c4_half,
                        sfa0.y, sfa1.y, sfa2.y, sfa3.y,
                        sfb0.z, sfb0.w, sfb1.z, sfb1.w);
                }
            }
        } else {
            if (wm_active) {
                const uint32_t sfa_y[4] = {sfa0.y, sfa1.y, sfa2.y, sfa3.y};
                const uint32_t c4x = 2u + ldm_c4_half;
                if constexpr (ONE_TERM) {
                    ldmatrix_x4(bl0, bl1, bl2, bl3, &sm.u.p.s_xh[st][x0 + 16u][swiz_w64_u4(x0 + 16u, c4x)]);
                    #pragma unroll
                    for (int im = 0; im < 4; ++im) {
                        mma_m16n8k64_nvf4_ue4m3<0u>(d0[im][0], d1[im][0], d2[im][0], d3[im][0], a0[im], a1[im], a2[im], a3[im], bh0, bh1, sfa_y[im], sfb0.z);
                        mma_m16n8k64_nvf4_ue4m3<1u>(d0[im][1], d1[im][1], d2[im][1], d3[im][1], a0[im], a1[im], a2[im], a3[im], bh2, bh3, sfa_y[im], sfb0.z);
                    }
                    #pragma unroll
                    for (int im = 0; im < 4; ++im) {
                        mma_m16n8k64_nvf4_ue4m3<2u>(d0[im][2], d1[im][2], d2[im][2], d3[im][2], a0[im], a1[im], a2[im], a3[im], bl0, bl1, sfa_y[im], sfb0.z);
                        mma_m16n8k64_nvf4_ue4m3<3u>(d0[im][3], d1[im][3], d2[im][3], d3[im][3], a0[im], a1[im], a2[im], a3[im], bl2, bl3, sfa_y[im], sfb0.z);
                    }
                } else {
                    ldmatrix_x4(bl0, bl1, bl2, bl3, &sm.u.p.s_xl[st][x0 + 0u][swiz_w64_u4(x0 + 0u, c4x)]);
                    #pragma unroll
                    for (int im = 0; im < 4; ++im) {
                        mma_m16n8k64_nvf4_ue4m3<0u>(d0[im][0], d1[im][0], d2[im][0], d3[im][0], a0[im], a1[im], a2[im], a3[im], bh0, bh1, sfa_y[im], sfb0.z);
                        mma_m16n8k64_nvf4_ue4m3<1u>(d0[im][1], d1[im][1], d2[im][1], d3[im][1], a0[im], a1[im], a2[im], a3[im], bh2, bh3, sfa_y[im], sfb0.z);
                    }
                    ldmatrix_x4(bh0, bh1, bh2, bh3, &sm.u.p.s_xh[st][x0 + 16u][swiz_w64_u4(x0 + 16u, c4x)]);
                    #pragma unroll
                    for (int im = 0; im < 4; ++im) {
                        mma_m16n8k64_nvf4_ue4m3<0u>(d0[im][0], d1[im][0], d2[im][0], d3[im][0], a0[im], a1[im], a2[im], a3[im], bl0, bl1, sfa_y[im], sfb0.w);
                        mma_m16n8k64_nvf4_ue4m3<1u>(d0[im][1], d1[im][1], d2[im][1], d3[im][1], a0[im], a1[im], a2[im], a3[im], bl2, bl3, sfa_y[im], sfb0.w);
                    }
                    ldmatrix_x4(bl0, bl1, bl2, bl3, &sm.u.p.s_xl[st][x0 + 16u][swiz_w64_u4(x0 + 16u, c4x)]);
                    #pragma unroll
                    for (int im = 0; im < 4; ++im) {
                        mma_m16n8k64_nvf4_ue4m3<2u>(d0[im][2], d1[im][2], d2[im][2], d3[im][2], a0[im], a1[im], a2[im], a3[im], bh0, bh1, sfa_y[im], sfb0.z);
                        mma_m16n8k64_nvf4_ue4m3<3u>(d0[im][3], d1[im][3], d2[im][3], d3[im][3], a0[im], a1[im], a2[im], a3[im], bh2, bh3, sfa_y[im], sfb0.z);
                    }
                    #pragma unroll
                    for (int im = 0; im < 4; ++im) {
                        mma_m16n8k64_nvf4_ue4m3<2u>(d0[im][2], d1[im][2], d2[im][2], d3[im][2], a0[im], a1[im], a2[im], a3[im], bl0, bl1, sfa_y[im], sfb0.w);
                        mma_m16n8k64_nvf4_ue4m3<3u>(d0[im][3], d1[im][3], d2[im][3], d3[im][3], a0[im], a1[im], a2[im], a3[im], bl2, bl3, sfa_y[im], sfb0.w);
                    }
                }
            }
        }
        __syncthreads();
        sfa0 = n_a0; sfa1 = n_a1; sfa2 = n_a2; sfa3 = n_a3;
        sfb0 = n_b0; sfb1 = n_b1;
    }

    pdl_signal_flags(pdl_flags);

    const float w_gs = ((w_down_sc != nullptr) ? w_down_sc[e] : 1.0f) * mid_scale2;
    if (tid < BM) {
        if (tid < batch) {
            sm.u.e.s_toks[tid] = pdl_ld_u32(reinterpret_cast<const uint32_t*>(&d_sorted_tok[tok_start + tid]));
            sm.u.e.s_rw[tid]   = pdl_load_dep_f32(&d_sorted_w[tok_start + tid]) * w_gs;
        } else {
            sm.u.e.s_toks[tid] = 0u;
            sm.u.e.s_rw[tid]   = 0.0f;
        }
    }
    __syncthreads();

    if (wm_active) {
        #pragma unroll
        for (uint32_t im = 0u; im < 4u; ++im) {
            const uint32_t rr0 = wn * 64u + im * 16u + g;
            const uint32_t rr1 = rr0 + 8u;
            #pragma unroll
            for (uint32_t in = 0u; in < kWarpIn; ++in) {
                const uint32_t ta = warp_tok0 + in * 8u + t * 2u;
                const uint32_t tb = ta + 1u;
                if (ta < batch) {
                    const float sa = sm.u.e.s_rw[ta];
                    sm.u.e.s_out[ta][rr0] = __float2bfloat16_rn(d0[im][in] * sa);
                    sm.u.e.s_out[ta][rr1] = __float2bfloat16_rn(d2[im][in] * sa);
                }
                if (tb < batch) {
                    const float sb = sm.u.e.s_rw[tb];
                    sm.u.e.s_out[tb][rr0] = __float2bfloat16_rn(d1[im][in] * sb);
                    sm.u.e.s_out[tb][rr1] = __float2bfloat16_rn(d3[im][in] * sb);
                }
            }
        }
    }
    __syncthreads();

    const uint32_t ep_tile_pos   = (hband_n256 > 0u) ? (blockIdx.x / hband_n256) : blockIdx.y;
    const uint32_t ep_local_n    = (hband_n256 > 0u) ? (blockIdx.x - ep_tile_pos * hband_n256) : 0u;
    const uint32_t ep_row_base   = (hband_n256 > 0u)
                                       ? ((blockIdx.y * hband_n256 + ep_local_n) * 256u)
                                       : (blockIdx.x * 256u);
    const uint32_t acc_stride    = (hband_n256 > 0u) ? (hband_n256 << 8) : H;
    const uint32_t acc_col_base  = (hband_n256 > 0u) ? (ep_local_n << 8) : ep_row_base;
    float* const   acc_band_base = (hband_n256 > 0u)
                                       ? (acc_scratch + static_cast<size_t>(blockIdx.y) * static_cast<size_t>(M) * static_cast<size_t>(acc_stride))
                                       : acc_scratch;
    for (uint32_t tok = warp; tok < batch; tok += 8u) {
        float* dst = acc_band_base + static_cast<size_t>(sm.u.e.s_toks[tok]) * acc_stride + acc_col_base;
        const uint32_t c0 = lane * 4u;
        if (ep_row_base + c0 + 4u <= H) {
            const uint2 v0 = *reinterpret_cast<const uint2*>(&sm.u.e.s_out[tok][c0]);
            red_add_f32x4(dst + c0,
                          bf16x2_lo_f32(v0.x), bf16x2_hi_f32(v0.x),
                          bf16x2_lo_f32(v0.y), bf16x2_hi_f32(v0.y));
        }
        const uint32_t c1 = 128u + lane * 4u;
        if (ep_row_base + c1 + 4u <= H) {
            const uint2 v1 = *reinterpret_cast<const uint2*>(&sm.u.e.s_out[tok][c1]);
            red_add_f32x4(dst + c1,
                          bf16x2_lo_f32(v1.x), bf16x2_hi_f32(v1.x),
                          bf16x2_lo_f32(v1.y), bf16x2_hi_f32(v1.y));
        }
    }
#else
    (void)tmapW; (void)tmapMh; (void)tmapMl; (void)mid_sf_u4; (void)w_down_scale; (void)w_down_sc;
    (void)d_tiles; (void)d_num_tiles; (void)d_sorted_tok; (void)d_sorted_w; (void)acc_scratch;
    (void)H; (void)I; (void)down_scale_exp_stride; (void)mid_scale2; (void)pdl_flags; (void)use_l2_hints;
    (void)forward_tiles; (void)M; (void)hband_n256;
#endif
}

/* Adaptive 1.0x-Term BN=256 Full-TMA MoE Down-Proj + Weighted Scatter-Add.
 * Reads per-tile col64 residual bitmask from d_tiles[tile_id]._pad (set by Stage 2 adaptive quantizer).
 * Clean col64 slices skip tmapMl TMA transfer, s_xl ldmatrix, and 2nd-term OMMA.SF completely;
 * outlier/high-residual col64 slices execute exact 2-term residual accumulation! */
template <uint32_t BM, WeightScaleLayout ScaleLayout>
__global__ void __launch_bounds__(256, 1) k_moe_nvfp4_adaptive_down_tma_bn256(
    const __grid_constant__ CUtensorMap tmapW,
    const __grid_constant__ CUtensorMap tmapMh,
    const __grid_constant__ CUtensorMap tmapMl,
    const uint4* __restrict__ mid_sf_u4,
    const uint8_t* __restrict__ w_down_scale,
    const float* __restrict__ w_down_sc,
    MoeTileMeta* __restrict__ d_tiles,
    const uint32_t* __restrict__ d_num_tiles,
    const int32_t* __restrict__ d_sorted_tok,
    const float* __restrict__ d_sorted_w,
    float* __restrict__ acc_scratch,
    uint32_t H,
    uint32_t I,
    size_t down_scale_exp_stride,
    float mid_scale2,
    uint32_t pdl_flags = 0u,
    uint32_t use_l2_hints = 1u,
    bool forward_tiles = false,
    uint32_t M = 0u,
    uint32_t hband_n256 = 0u)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    static_assert(BM == 64u || BM == 128u, "BM must be 64 or 128");
    const uint32_t num_tiles = pdl_ld_u32(&d_num_tiles[0]);
    const uint32_t tile_pos  = (hband_n256 > 0u) ? (blockIdx.x / hband_n256) : blockIdx.y;
    if (tile_pos >= num_tiles) {
        pdl_wait_flags(pdl_flags);
        return;
    }
    const uint32_t n_tile = (hband_n256 > 0u)
                                ? (blockIdx.y * hband_n256 + (blockIdx.x - tile_pos * hband_n256))
                                : blockIdx.x;
    const uint32_t tile_id = forward_tiles ? tile_pos : (num_tiles - 1u - tile_pos);
    uint32_t e, batch, tok_start;
    bool evict_fwd;
    moe_load_tile_meta(&d_tiles[tile_id], e, evict_fwd, batch, tok_start);
    bool evict_w = true;
    if (hband_n256 == 0u) {
        evict_w = evict_fwd;
        if (!forward_tiles) {
            uint32_t prev_ex = 0xffffffffu;
            if (tile_id > 0u) {
                const uint32_t pw = pdl_ld_u32(reinterpret_cast<const uint32_t*>(&d_tiles[tile_id - 1u]));
                prev_ex = pw & 0x7fffu;
            }
            evict_w = (tile_id == 0u) || (prev_ex != e);
        }
    }

    const uint32_t tid      = threadIdx.x;
    const uint32_t warp     = tid >> 5;
    const uint32_t lane     = tid & 31u;
    const uint32_t wn       = warp >> 1;
    const uint32_t wm       = warp & 1u;
    const uint32_t g        = lane >> 2;
    const uint32_t t        = lane & 3u;
    const uint32_t row_base = n_tile * 256u;
    const uint32_t g_w_row0 = e * H + row_base;
    const uint32_t n_k128   = I >> 7;
    const uint64_t J_i      = static_cast<uint64_t>(I >> 4);
    const uint64_t w_pol    = (tid == 0u && use_l2_hints != 0u) ? l2_policy_for_tile(evict_w) : 0ull;

    const bool     need_hi    = (BM == 128u) && (batch > 64u);
    constexpr uint32_t kWBytes = 16384u;
    const uint32_t mh_bytes   = need_hi ? 8192u : 4096u;

    extern __shared__ __align__(1024) uint8_t dsm[];
    struct Sm {
        union {
            struct {
                alignas(128) uint4 s_xh[2][BM][4];
                alignas(128) uint4 s_w[2][256][4];
                alignas(128) uint4 s_xl[2][BM][4];
            } p;
            struct {
                alignas(128) __nv_bfloat16 s_out[BM][264];
                alignas(16)  uint32_t      s_toks[BM];
                alignas(16)  float         s_rw[BM];
            } e;
        } u;
        uint64_t mb[2];
        uint64_t mb_early;
    };
    static_assert(sizeof(Sm) <= ((BM == 128u) ? kMoeDownTmaBn256SmemBm128 : kMoeDownTmaBn256SmemBm64),
                  "MoE Down Adaptive BN256 TMA SMEM exceeds budget");
    Sm& sm = *reinterpret_cast<Sm*>(dsm);

    if (tid == 0u) {
        mbar_init(&sm.mb[0], 1u);
        mbar_init(&sm.mb[1], 1u);
        mbar_init(&sm.mb_early, 1u);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();

    if (n_k128 > 0u && tid == 0u) {
        mbar_expect_tx(&sm.mb_early, kWBytes);
        if (use_l2_hints != 0u) {
            tma_load_2d_hint(&sm.u.p.s_w[0][0][0],   &tmapW, &sm.mb_early, 0, static_cast<int32_t>(g_w_row0),        w_pol);
            tma_load_2d_hint(&sm.u.p.s_w[0][128][0], &tmapW, &sm.mb_early, 0, static_cast<int32_t>(g_w_row0 + 128u), w_pol);
        } else {
            tma_load_2d(&sm.u.p.s_w[0][0][0],   &tmapW, &sm.mb_early, 0, static_cast<int32_t>(g_w_row0));
            tma_load_2d(&sm.u.p.s_w[0][128][0], &tmapW, &sm.mb_early, 0, static_cast<int32_t>(g_w_row0 + 128u));
        }
    }

    pdl_wait_flags(pdl_flags);
    const uint32_t lo_mask = pdl_ld_u32(&d_tiles[tile_id]._pad);

    auto issue = [&](uint32_t st, uint32_t k128) {
        if (tid == 0u) {
            const bool any_lo = (((lo_mask >> (2u * k128)) & 3u) != 0u);
            mbar_expect_tx(&sm.mb[st], kWBytes + mh_bytes + (any_lo ? mh_bytes : 0u));
            const int32_t kc = static_cast<int32_t>(k128 << 6);
            tma_load_2d(&sm.u.p.s_xh[st][0][0], &tmapMh, &sm.mb[st], kc, static_cast<int32_t>(tok_start));
            if (any_lo) tma_load_2d(&sm.u.p.s_xl[st][0][0], &tmapMl, &sm.mb[st], kc, static_cast<int32_t>(tok_start));
            if constexpr (BM == 128u) {
                if (need_hi) {
                    tma_load_2d(&sm.u.p.s_xh[st][64][0], &tmapMh, &sm.mb[st], kc, static_cast<int32_t>(tok_start + 64u));
                    if (any_lo) tma_load_2d(&sm.u.p.s_xl[st][64][0], &tmapMl, &sm.mb[st], kc, static_cast<int32_t>(tok_start + 64u));
                }
            }
            if (use_l2_hints != 0u) {
                tma_load_2d_hint(&sm.u.p.s_w[st][0][0],   &tmapW, &sm.mb[st], kc, static_cast<int32_t>(g_w_row0),        w_pol);
                tma_load_2d_hint(&sm.u.p.s_w[st][128][0], &tmapW, &sm.mb[st], kc, static_cast<int32_t>(g_w_row0 + 128u), w_pol);
            } else {
                tma_load_2d(&sm.u.p.s_w[st][0][0],   &tmapW, &sm.mb[st], kc, static_cast<int32_t>(g_w_row0));
                tma_load_2d(&sm.u.p.s_w[st][128][0], &tmapW, &sm.mb[st], kc, static_cast<int32_t>(g_w_row0 + 128u));
            }
        }
    };
    if (n_k128 > 0u && tid == 0u) {
        const bool any_lo0 = ((lo_mask & 3u) != 0u);
        mbar_expect_tx(&sm.mb[0], mh_bytes + (any_lo0 ? mh_bytes : 0u));
        tma_load_2d(&sm.u.p.s_xh[0][0][0], &tmapMh, &sm.mb[0], 0, static_cast<int32_t>(tok_start));
        if (any_lo0) tma_load_2d(&sm.u.p.s_xl[0][0][0], &tmapMl, &sm.mb[0], 0, static_cast<int32_t>(tok_start));
        if constexpr (BM == 128u) {
            if (need_hi) {
                tma_load_2d(&sm.u.p.s_xh[0][64][0], &tmapMh, &sm.mb[0], 0, static_cast<int32_t>(tok_start + 64u));
                if (any_lo0) tma_load_2d(&sm.u.p.s_xl[0][64][0], &tmapMl, &sm.mb[0], 0, static_cast<int32_t>(tok_start + 64u));
            }
        }
    }

    constexpr uint32_t kWarpIn = (BM == 128u) ? 8u : 4u;
    float d0[4][kWarpIn], d1[4][kWarpIn], d2[4][kWarpIn], d3[4][kWarpIn];
    #pragma unroll
    for (int im = 0; im < 4; ++im) {
        #pragma unroll
        for (uint32_t in = 0u; in < kWarpIn; ++in) {
            d0[im][in] = 0.0f; d1[im][in] = 0.0f; d2[im][in] = 0.0f; d3[im][in] = 0.0f;
        }
    }

    const uint32_t warp_tok0     = wm * (BM >> 1);
    const bool     wm_active     = (warp_tok0 < batch);
    const uint32_t ldm_tok_local = (lane & 7u) + ((lane >> 4) * 8u);
    const uint32_t ldm_c4_half   = (lane >> 3) & 1u;
    const uint32_t ldm_w_row0    = wn * 64u + (lane & 15u);
    const uint32_t ldm_w_c4_off  = (lane >> 4) & 1u;
    const uint32_t r0            = row_base + wn * 64u + g + ((t & 1u) ? 8u : 0u);
    const bool     vt            = (t < 2u);
    const uint32_t t0_loc        = warp_tok0 + t * 8u + g;
    const uint32_t t1_loc        = t0_loc + 32u;
    const uint32_t x0            = warp_tok0 + ldm_tok_local;
    const uint8_t* w_sb          = w_down_scale + static_cast<size_t>(e) * down_scale_exp_stride;

    auto load_sfa = [&](uint32_t k128, uint2& a0, uint2& a1, uint2& a2, uint2& a3) __attribute__((always_inline)) {
        a0 = (vt && r0 +  0u < H) ? moe_load_wsf_k128<ScaleLayout>(w_sb, r0 +  0u, k128, n_k128, J_i) : make_uint2(0u, 0u);
        a1 = (vt && r0 + 16u < H) ? moe_load_wsf_k128<ScaleLayout>(w_sb, r0 + 16u, k128, n_k128, J_i) : make_uint2(0u, 0u);
        a2 = (vt && r0 + 32u < H) ? moe_load_wsf_k128<ScaleLayout>(w_sb, r0 + 32u, k128, n_k128, J_i) : make_uint2(0u, 0u);
        a3 = (vt && r0 + 48u < H) ? moe_load_wsf_k128<ScaleLayout>(w_sb, r0 + 48u, k128, n_k128, J_i) : make_uint2(0u, 0u);
    };
    auto load_sfb = [&](uint32_t k128, uint4& b0, uint4& b1) __attribute__((always_inline)) {
        b0 = (t0_loc < batch) ? pdl_ld_u4(&mid_sf_u4[static_cast<size_t>(tok_start + t0_loc) * n_k128 + k128])
                              : make_uint4(0u, 0u, 0u, 0u);
        if constexpr (BM == 128u) {
            b1 = (t1_loc < batch) ? pdl_ld_u4(&mid_sf_u4[static_cast<size_t>(tok_start + t1_loc) * n_k128 + k128])
                                  : make_uint4(0u, 0u, 0u, 0u);
        } else {
            b1 = make_uint4(0u, 0u, 0u, 0u);
        }
    };

    uint2 sfa0 = make_uint2(0u, 0u), sfa1 = make_uint2(0u, 0u), sfa2 = make_uint2(0u, 0u), sfa3 = make_uint2(0u, 0u);
    uint4 sfb0 = make_uint4(0u, 0u, 0u, 0u), sfb1 = make_uint4(0u, 0u, 0u, 0u);
    if (n_k128 > 0u && wm_active) {
        load_sfa(0u, sfa0, sfa1, sfa2, sfa3);
        load_sfb(0u, sfb0, sfb1);
    }

    uint32_t ph_mask = 0u;
    for (uint32_t k128 = 0u; k128 < n_k128; ++k128) {
        const uint32_t st  = k128 & 1u;
        const uint32_t st1 = st ^ 1u;
        const bool lo0 = (((lo_mask >> (2u * k128)) & 1u) != 0u);
        const bool lo1 = (((lo_mask >> (2u * k128 + 1u)) & 1u) != 0u);
        if (k128 + 1u < n_k128) issue(st1, k128 + 1u);
        if (k128 == 0u) mbar_wait(&sm.mb_early, 0u);
        mbar_wait(&sm.mb[st], (ph_mask >> st) & 1u);
        ph_mask ^= (1u << st);

        uint32_t a0[4], a1[4], a2[4], a3[4];
        uint32_t bh0 = 0u, bh1 = 0u, bh2 = 0u, bh3 = 0u;
        uint32_t bl0 = 0u, bl1 = 0u, bl2 = 0u, bl3 = 0u;

        if constexpr (BM == 128u) {
            if (wm_active) {
                if (!lo0) {
                    dense_compute_ks0_1term<256u>(
                        d0, d1, d2, d3, a0, a1, a2, a3, bh0, bh1, bh2, bh3,
                        sm.u.p.s_w[st], sm.u.p.s_xh[st],
                        ldm_w_row0, ldm_w_c4_off, x0, ldm_c4_half,
                        sfa0.x, sfa1.x, sfa2.x, sfa3.x, sfb0.x, sfb1.x);
                } else {
                    dense_compute_ks0_2term<256u>(
                        d0, d1, d2, d3, a0, a1, a2, a3, bh0, bh1, bh2, bh3,
                        sm.u.p.s_w[st], sm.u.p.s_xh[st], sm.u.p.s_xl[st],
                        ldm_w_row0, ldm_w_c4_off, x0, ldm_c4_half,
                        sfa0.x, sfa1.x, sfa2.x, sfa3.x, sfb0.x, sfb0.y, sfb1.x, sfb1.y);
                }
            }
        } else {
            if (wm_active) {
                const uint32_t sfa_x[4] = {sfa0.x, sfa1.x, sfa2.x, sfa3.x};
                const uint32_t c4w = 2u + ldm_w_c4_off;
                const uint32_t c4x = 2u + ldm_c4_half;
                if (!lo0) {
                    ldmatrix_x4(a0[0], a1[0], a2[0], a3[0], &sm.u.p.s_w[st][ldm_w_row0 +  0u][swiz_w64_u4(ldm_w_row0 +  0u, ldm_w_c4_off)]);
                    ldmatrix_x4(a0[1], a1[1], a2[1], a3[1], &sm.u.p.s_w[st][ldm_w_row0 + 16u][swiz_w64_u4(ldm_w_row0 + 16u, ldm_w_c4_off)]);
                    ldmatrix_x4(bh0, bh1, bh2, bh3,         &sm.u.p.s_xh[st][x0 +  0u][swiz_w64_u4(x0 +  0u, ldm_c4_half)]);
                    ldmatrix_x4(a0[2], a1[2], a2[2], a3[2], &sm.u.p.s_w[st][ldm_w_row0 + 32u][swiz_w64_u4(ldm_w_row0 + 32u, ldm_w_c4_off)]);
                    ldmatrix_x4(a0[3], a1[3], a2[3], a3[3], &sm.u.p.s_w[st][ldm_w_row0 + 48u][swiz_w64_u4(ldm_w_row0 + 48u, ldm_w_c4_off)]);
                    ldmatrix_x4(bl0, bl1, bl2, bl3,         &sm.u.p.s_xh[st][x0 + 16u][swiz_w64_u4(x0 + 16u, ldm_c4_half)]);
                    #pragma unroll
                    for (int im = 0; im < 4; ++im) {
                        mma_m16n8k64_nvf4_ue4m3<0u>(d0[im][0], d1[im][0], d2[im][0], d3[im][0], a0[im], a1[im], a2[im], a3[im], bh0, bh1, sfa_x[im], sfb0.x);
                        mma_m16n8k64_nvf4_ue4m3<1u>(d0[im][1], d1[im][1], d2[im][1], d3[im][1], a0[im], a1[im], a2[im], a3[im], bh2, bh3, sfa_x[im], sfb0.x);
                    }
                    ldmatrix_x4(bh0, bh1, bh2, bh3, &sm.u.p.s_xh[st][x0 + 0u][swiz_w64_u4(x0 + 0u, c4x)]);
                    #pragma unroll
                    for (int im = 0; im < 4; ++im) {
                        mma_m16n8k64_nvf4_ue4m3<2u>(d0[im][2], d1[im][2], d2[im][2], d3[im][2], a0[im], a1[im], a2[im], a3[im], bl0, bl1, sfa_x[im], sfb0.x);
                        mma_m16n8k64_nvf4_ue4m3<3u>(d0[im][3], d1[im][3], d2[im][3], d3[im][3], a0[im], a1[im], a2[im], a3[im], bl2, bl3, sfa_x[im], sfb0.x);
                        const uint32_t rw = ldm_w_row0 + static_cast<uint32_t>(im) * 16u;
                        ldmatrix_x4(a0[im], a1[im], a2[im], a3[im], &sm.u.p.s_w[st][rw][swiz_w64_u4(rw, c4w)]);
                    }
                } else {
                    ldmatrix_x4(a0[0], a1[0], a2[0], a3[0], &sm.u.p.s_w[st][ldm_w_row0 +  0u][swiz_w64_u4(ldm_w_row0 +  0u, ldm_w_c4_off)]);
                    ldmatrix_x4(a0[1], a1[1], a2[1], a3[1], &sm.u.p.s_w[st][ldm_w_row0 + 16u][swiz_w64_u4(ldm_w_row0 + 16u, ldm_w_c4_off)]);
                    ldmatrix_x4(bh0, bh1, bh2, bh3,         &sm.u.p.s_xh[st][x0 + 0u][swiz_w64_u4(x0 + 0u, ldm_c4_half)]);
                    ldmatrix_x4(a0[2], a1[2], a2[2], a3[2], &sm.u.p.s_w[st][ldm_w_row0 + 32u][swiz_w64_u4(ldm_w_row0 + 32u, ldm_w_c4_off)]);
                    ldmatrix_x4(a0[3], a1[3], a2[3], a3[3], &sm.u.p.s_w[st][ldm_w_row0 + 48u][swiz_w64_u4(ldm_w_row0 + 48u, ldm_w_c4_off)]);
                    ldmatrix_x4(bl0, bl1, bl2, bl3,         &sm.u.p.s_xl[st][x0 + 0u][swiz_w64_u4(x0 + 0u, ldm_c4_half)]);
                    #pragma unroll
                    for (int im = 0; im < 4; ++im) {
                        mma_m16n8k64_nvf4_ue4m3<0u>(d0[im][0], d1[im][0], d2[im][0], d3[im][0], a0[im], a1[im], a2[im], a3[im], bh0, bh1, sfa_x[im], sfb0.x);
                        mma_m16n8k64_nvf4_ue4m3<1u>(d0[im][1], d1[im][1], d2[im][1], d3[im][1], a0[im], a1[im], a2[im], a3[im], bh2, bh3, sfa_x[im], sfb0.x);
                    }
                    ldmatrix_x4(bh0, bh1, bh2, bh3, &sm.u.p.s_xh[st][x0 + 16u][swiz_w64_u4(x0 + 16u, ldm_c4_half)]);
                    #pragma unroll
                    for (int im = 0; im < 4; ++im) {
                        mma_m16n8k64_nvf4_ue4m3<0u>(d0[im][0], d1[im][0], d2[im][0], d3[im][0], a0[im], a1[im], a2[im], a3[im], bl0, bl1, sfa_x[im], sfb0.y);
                        mma_m16n8k64_nvf4_ue4m3<1u>(d0[im][1], d1[im][1], d2[im][1], d3[im][1], a0[im], a1[im], a2[im], a3[im], bl2, bl3, sfa_x[im], sfb0.y);
                    }
                    ldmatrix_x4(bl0, bl1, bl2, bl3, &sm.u.p.s_xl[st][x0 + 16u][swiz_w64_u4(x0 + 16u, ldm_c4_half)]);
                    #pragma unroll
                    for (int im = 0; im < 4; ++im) {
                        mma_m16n8k64_nvf4_ue4m3<2u>(d0[im][2], d1[im][2], d2[im][2], d3[im][2], a0[im], a1[im], a2[im], a3[im], bh0, bh1, sfa_x[im], sfb0.x);
                        mma_m16n8k64_nvf4_ue4m3<3u>(d0[im][3], d1[im][3], d2[im][3], d3[im][3], a0[im], a1[im], a2[im], a3[im], bh2, bh3, sfa_x[im], sfb0.x);
                    }
                    ldmatrix_x4(bh0, bh1, bh2, bh3, &sm.u.p.s_xh[st][x0 + 0u][swiz_w64_u4(x0 + 0u, c4x)]);
                    #pragma unroll
                    for (int im = 0; im < 4; ++im) {
                        mma_m16n8k64_nvf4_ue4m3<2u>(d0[im][2], d1[im][2], d2[im][2], d3[im][2], a0[im], a1[im], a2[im], a3[im], bl0, bl1, sfa_x[im], sfb0.y);
                        mma_m16n8k64_nvf4_ue4m3<3u>(d0[im][3], d1[im][3], d2[im][3], d3[im][3], a0[im], a1[im], a2[im], a3[im], bl2, bl3, sfa_x[im], sfb0.y);
                        const uint32_t rw = ldm_w_row0 + static_cast<uint32_t>(im) * 16u;
                        ldmatrix_x4(a0[im], a1[im], a2[im], a3[im], &sm.u.p.s_w[st][rw][swiz_w64_u4(rw, c4w)]);
                    }
                }
            }
        }

        uint2 n_a0 = make_uint2(0u, 0u), n_a1 = make_uint2(0u, 0u), n_a2 = make_uint2(0u, 0u), n_a3 = make_uint2(0u, 0u);
        uint4 n_b0 = make_uint4(0u, 0u, 0u, 0u), n_b1 = make_uint4(0u, 0u, 0u, 0u);
        if (k128 + 1u < n_k128 && wm_active) {
            load_sfa(k128 + 1u, n_a0, n_a1, n_a2, n_a3);
            load_sfb(k128 + 1u, n_b0, n_b1);
        }

        if constexpr (BM == 128u) {
            if (wm_active) {
                if (!lo1) {
                    dense_compute_ks1_1term(
                        d0, d1, d2, d3, a0, a1, a2, a3, bh0, bh1, bh2, bh3,
                        sm.u.p.s_xh[st], x0, ldm_c4_half,
                        sfa0.y, sfa1.y, sfa2.y, sfa3.y, sfb0.z, sfb1.z);
                } else {
                    dense_compute_ks1_2term(
                        d0, d1, d2, d3, a0, a1, a2, a3, bh0, bh1, bh2, bh3,
                        sm.u.p.s_xh[st], sm.u.p.s_xl[st], x0, ldm_c4_half,
                        sfa0.y, sfa1.y, sfa2.y, sfa3.y, sfb0.z, sfb0.w, sfb1.z, sfb1.w);
                }
            }
        } else {
            if (wm_active) {
                const uint32_t sfa_y[4] = {sfa0.y, sfa1.y, sfa2.y, sfa3.y};
                const uint32_t c4x = 2u + ldm_c4_half;
                if (!lo1) {
                    ldmatrix_x4(bl0, bl1, bl2, bl3, &sm.u.p.s_xh[st][x0 + 16u][swiz_w64_u4(x0 + 16u, c4x)]);
                    #pragma unroll
                    for (int im = 0; im < 4; ++im) {
                        mma_m16n8k64_nvf4_ue4m3<0u>(d0[im][0], d1[im][0], d2[im][0], d3[im][0], a0[im], a1[im], a2[im], a3[im], bh0, bh1, sfa_y[im], sfb0.z);
                        mma_m16n8k64_nvf4_ue4m3<1u>(d0[im][1], d1[im][1], d2[im][1], d3[im][1], a0[im], a1[im], a2[im], a3[im], bh2, bh3, sfa_y[im], sfb0.z);
                    }
                    #pragma unroll
                    for (int im = 0; im < 4; ++im) {
                        mma_m16n8k64_nvf4_ue4m3<2u>(d0[im][2], d1[im][2], d2[im][2], d3[im][2], a0[im], a1[im], a2[im], a3[im], bl0, bl1, sfa_y[im], sfb0.z);
                        mma_m16n8k64_nvf4_ue4m3<3u>(d0[im][3], d1[im][3], d2[im][3], d3[im][3], a0[im], a1[im], a2[im], a3[im], bl2, bl3, sfa_y[im], sfb0.z);
                    }
                } else {
                    ldmatrix_x4(bl0, bl1, bl2, bl3, &sm.u.p.s_xl[st][x0 + 0u][swiz_w64_u4(x0 + 0u, c4x)]);
                    #pragma unroll
                    for (int im = 0; im < 4; ++im) {
                        mma_m16n8k64_nvf4_ue4m3<0u>(d0[im][0], d1[im][0], d2[im][0], d3[im][0], a0[im], a1[im], a2[im], a3[im], bh0, bh1, sfa_y[im], sfb0.z);
                        mma_m16n8k64_nvf4_ue4m3<1u>(d0[im][1], d1[im][1], d2[im][1], d3[im][1], a0[im], a1[im], a2[im], a3[im], bh2, bh3, sfa_y[im], sfb0.z);
                    }
                    ldmatrix_x4(bh0, bh1, bh2, bh3, &sm.u.p.s_xh[st][x0 + 16u][swiz_w64_u4(x0 + 16u, c4x)]);
                    #pragma unroll
                    for (int im = 0; im < 4; ++im) {
                        mma_m16n8k64_nvf4_ue4m3<0u>(d0[im][0], d1[im][0], d2[im][0], d3[im][0], a0[im], a1[im], a2[im], a3[im], bl0, bl1, sfa_y[im], sfb0.w);
                        mma_m16n8k64_nvf4_ue4m3<1u>(d0[im][1], d1[im][1], d2[im][1], d3[im][1], a0[im], a1[im], a2[im], a3[im], bl2, bl3, sfa_y[im], sfb0.w);
                    }
                    ldmatrix_x4(bl0, bl1, bl2, bl3, &sm.u.p.s_xl[st][x0 + 16u][swiz_w64_u4(x0 + 16u, c4x)]);
                    #pragma unroll
                    for (int im = 0; im < 4; ++im) {
                        mma_m16n8k64_nvf4_ue4m3<2u>(d0[im][2], d1[im][2], d2[im][2], d3[im][2], a0[im], a1[im], a2[im], a3[im], bh0, bh1, sfa_y[im], sfb0.z);
                        mma_m16n8k64_nvf4_ue4m3<3u>(d0[im][3], d1[im][3], d2[im][3], d3[im][3], a0[im], a1[im], a2[im], a3[im], bh2, bh3, sfa_y[im], sfb0.z);
                    }
                    #pragma unroll
                    for (int im = 0; im < 4; ++im) {
                        mma_m16n8k64_nvf4_ue4m3<2u>(d0[im][2], d1[im][2], d2[im][2], d3[im][2], a0[im], a1[im], a2[im], a3[im], bl0, bl1, sfa_y[im], sfb0.w);
                        mma_m16n8k64_nvf4_ue4m3<3u>(d0[im][3], d1[im][3], d2[im][3], d3[im][3], a0[im], a1[im], a2[im], a3[im], bl2, bl3, sfa_y[im], sfb0.w);
                    }
                }
            }
        }
        __syncthreads();
        sfa0 = n_a0; sfa1 = n_a1; sfa2 = n_a2; sfa3 = n_a3;
        sfb0 = n_b0; sfb1 = n_b1;
    }

    pdl_signal_flags(pdl_flags);

    const float w_gs = ((w_down_sc != nullptr) ? w_down_sc[e] : 1.0f) * mid_scale2;
    if (tid < BM) {
        if (tid < batch) {
            sm.u.e.s_toks[tid] = pdl_ld_u32(reinterpret_cast<const uint32_t*>(&d_sorted_tok[tok_start + tid]));
            sm.u.e.s_rw[tid]   = pdl_load_dep_f32(&d_sorted_w[tok_start + tid]) * w_gs;
        } else {
            sm.u.e.s_toks[tid] = 0u;
            sm.u.e.s_rw[tid]   = 0.0f;
        }
    }
    __syncthreads();

    if (wm_active) {
        #pragma unroll
        for (uint32_t im = 0u; im < 4u; ++im) {
            const uint32_t rr0 = wn * 64u + im * 16u + g;
            const uint32_t rr1 = rr0 + 8u;
            #pragma unroll
            for (uint32_t in = 0u; in < kWarpIn; ++in) {
                const uint32_t ta = warp_tok0 + in * 8u + t * 2u;
                const uint32_t tb = ta + 1u;
                if (ta < batch) {
                    const float sa = sm.u.e.s_rw[ta];
                    sm.u.e.s_out[ta][rr0] = __float2bfloat16_rn(d0[im][in] * sa);
                    sm.u.e.s_out[ta][rr1] = __float2bfloat16_rn(d2[im][in] * sa);
                }
                if (tb < batch) {
                    const float sb = sm.u.e.s_rw[tb];
                    sm.u.e.s_out[tb][rr0] = __float2bfloat16_rn(d1[im][in] * sb);
                    sm.u.e.s_out[tb][rr1] = __float2bfloat16_rn(d3[im][in] * sb);
                }
            }
        }
    }
    __syncthreads();

    const uint32_t ep_tile_pos   = (hband_n256 > 0u) ? (blockIdx.x / hband_n256) : blockIdx.y;
    const uint32_t ep_local_n    = (hband_n256 > 0u) ? (blockIdx.x - ep_tile_pos * hband_n256) : 0u;
    const uint32_t ep_row_base   = (hband_n256 > 0u)
                                       ? ((blockIdx.y * hband_n256 + ep_local_n) * 256u)
                                       : (blockIdx.x * 256u);
    const uint32_t acc_stride    = (hband_n256 > 0u) ? (hband_n256 << 8) : H;
    const uint32_t acc_col_base  = (hband_n256 > 0u) ? (ep_local_n << 8) : ep_row_base;
    float* const   acc_band_base = (hband_n256 > 0u)
                                       ? (acc_scratch + static_cast<size_t>(blockIdx.y) * static_cast<size_t>(M) * static_cast<size_t>(acc_stride))
                                       : acc_scratch;
    for (uint32_t tok = warp; tok < batch; tok += 8u) {
        float* dst = acc_band_base + static_cast<size_t>(sm.u.e.s_toks[tok]) * acc_stride + acc_col_base;
        const uint32_t c0 = lane * 4u;
        if (ep_row_base + c0 + 4u <= H) {
            const uint2 v0 = *reinterpret_cast<const uint2*>(&sm.u.e.s_out[tok][c0]);
            red_add_f32x4(dst + c0,
                          bf16x2_lo_f32(v0.x), bf16x2_hi_f32(v0.x),
                          bf16x2_lo_f32(v0.y), bf16x2_hi_f32(v0.y));
        }
        const uint32_t c1 = 128u + lane * 4u;
        if (ep_row_base + c1 + 4u <= H) {
            const uint2 v1 = *reinterpret_cast<const uint2*>(&sm.u.e.s_out[tok][c1]);
            red_add_f32x4(dst + c1,
                          bf16x2_lo_f32(v1.x), bf16x2_hi_f32(v1.x),
                          bf16x2_lo_f32(v1.y), bf16x2_hi_f32(v1.y));
        }
    }
#else
    (void)tmapW; (void)tmapMh; (void)tmapMl; (void)mid_sf_u4; (void)w_down_scale; (void)w_down_sc;
    (void)d_tiles; (void)d_num_tiles; (void)d_sorted_tok; (void)d_sorted_w; (void)acc_scratch;
    (void)H; (void)I; (void)down_scale_exp_stride; (void)mid_scale2; (void)pdl_flags; (void)use_l2_hints;
    (void)forward_tiles; (void)M; (void)hband_n256;
#endif
}

template <bool ACCUMULATE>
__global__ void __launch_bounds__(256) k_moe_f32_to_bf16_vec(
    const float* __restrict__ acc_f32,
    __nv_bfloat16* __restrict__ out_bf16,
    uint64_t total_elems,
    bool discard_acc,
    uint32_t pdl_flags = 0u)
{
    pdl_wait_flags(pdl_flags);
    const uint64_t idx4 = static_cast<uint64_t>(blockIdx.x) * 256ull + threadIdx.x;
    const uint64_t off  = idx4 << 2;
    const bool do_disc = discard_acc && ((off & 31ull) == 0ull) && (off + 32ull <= total_elems) &&
                         ((reinterpret_cast<uintptr_t>(acc_f32) & 127u) == 0u);
    if (off + 4ull <= total_elems) {
        const float4 v = pdl_load_dep_f4(acc_f32 + off);
        uint2 out_u2;
        if constexpr (ACCUMULATE) {
            const uint2 prev = *reinterpret_cast<const uint2*>(out_bf16 + off);
            out_u2 = pack_bf16x4(make_float4(
                v.x + bf16x2_lo_f32(prev.x), v.y + bf16x2_hi_f32(prev.x),
                v.z + bf16x2_lo_f32(prev.y), v.w + bf16x2_hi_f32(prev.y)));
        } else {
            out_u2 = pack_bf16x4(v);
        }
        *reinterpret_cast<uint2*>(out_bf16 + off) = out_u2;
    }
    __syncwarp();
    if (do_disc) {
        l2_discard_128b(acc_f32 + off);
    }
}

/* Band-major companion for H-band swizzled acc_f32 [num_bands, M, band_H] -> row-major BF16 [M, H].
 * Preserves 128B warp-coalesced reads and strictly 128B-aligned warp-synchronized L2 discard. */
template <bool ACCUMULATE>
__global__ void __launch_bounds__(256) k_moe_f32_to_bf16_vec_hband(
    const float* __restrict__ acc_f32,
    __nv_bfloat16* __restrict__ out_bf16,
    uint64_t total_elems,
    bool discard_acc,
    uint32_t pdl_flags,
    uint32_t M,
    uint32_t H,
    uint32_t hband_n)
{
    pdl_wait_flags(pdl_flags);
    const uint64_t idx4 = static_cast<uint64_t>(blockIdx.x) * 256ull + threadIdx.x;
    const uint64_t off  = idx4 << 2;
    uint64_t src_off = off;
    if (off < total_elems) {
        const uint32_t n_tiles_h  = H >> 7;
        const uint32_t band_H     = hband_n << 7;
        const uint32_t warp_idx   = static_cast<uint32_t>(idx4 >> 5); /* 128-float slab index */
        const uint32_t tok        = warp_idx / n_tiles_h;
        const uint32_t tile_col   = warp_idx - tok * n_tiles_h;
        const uint32_t band       = tile_col / hband_n;
        const uint32_t local_tile = tile_col - band * hband_n;
        const uint32_t local_col  = (local_tile << 7) + ((static_cast<uint32_t>(idx4) & 31u) << 2);
        src_off = (static_cast<uint64_t>(band) * static_cast<uint64_t>(M) + static_cast<uint64_t>(tok)) *
                      static_cast<uint64_t>(band_H) +
                  static_cast<uint64_t>(local_col);
    }
    const bool do_disc = discard_acc && ((off & 31ull) == 0ull) && (off + 32ull <= total_elems) &&
                         ((reinterpret_cast<uintptr_t>(acc_f32) & 127u) == 0u);
    if (off + 4ull <= total_elems) {
        const float4 v = pdl_load_dep_f4(acc_f32 + src_off);
        uint2 out_u2;
        if constexpr (ACCUMULATE) {
            const uint2 prev = *reinterpret_cast<const uint2*>(out_bf16 + off);
            out_u2 = pack_bf16x4(make_float4(
                v.x + bf16x2_lo_f32(prev.x), v.y + bf16x2_hi_f32(prev.x),
                v.z + bf16x2_lo_f32(prev.y), v.w + bf16x2_hi_f32(prev.y)));
        } else {
            out_u2 = pack_bf16x4(v);
        }
        *reinterpret_cast<uint2*>(out_bf16 + off) = out_u2;
    }
    __syncwarp();
    if (do_disc) {
        l2_discard_128b(acc_f32 + src_off);
    }
}

} /* namespace detail */

/* ============================================================================
 * 8. Public Host Launch APIs
 * ============================================================================ */

/* 1A. Quant-Once 2-Term Activation Quantizer: BF16 [M, K] -> QuantizedAct2TermView.
 * Single coalesced pass; output view is reusable across Q/K/V, Gate/Up, or multiple consumers. */
inline cudaError_t quantize_bf16_to_nvfp4_2term(
    const __nv_bfloat16* d_X,
    const QuantizedAct2TermView& dst,
    cudaStream_t stream,
    bool enable_pdl = false,
    uint32_t pdl_flags = 0u)
{
    if (!d_X || !dst.x_q_hi || !dst.x_q_lo || !dst.x_scale2 || dst.M == 0u || dst.K == 0u || (dst.K & 127u) != 0u) {
        return cudaErrorInvalidValue;
    }
    const uint32_t n_blk16 = dst.K >> 4;
    if (n_blk16 <= 128u) {
        return pdl_launch(detail::k_quant_bf16_to_nvfp4_2term<128u>, dim3(dst.M), 128u, 0, stream, enable_pdl,
                          d_X, dst.x_q_hi, dst.x_q_lo, dst.x_sf_2t_T, dst.x_sf_2t_rm, dst.x_scale2, dst.M, dst.K, pdl_flags);
    } else if (n_blk16 <= 192u) {
        return pdl_launch(detail::k_quant_bf16_to_nvfp4_2term<192u>, dim3(dst.M), 192u, 0, stream, enable_pdl,
                          d_X, dst.x_q_hi, dst.x_q_lo, dst.x_sf_2t_T, dst.x_sf_2t_rm, dst.x_scale2, dst.M, dst.K, pdl_flags);
    } else if (n_blk16 <= 256u) {
        return pdl_launch(detail::k_quant_bf16_to_nvfp4_2term<256u>, dim3(dst.M), 256u, 0, stream, enable_pdl,
                          d_X, dst.x_q_hi, dst.x_q_lo, dst.x_sf_2t_T, dst.x_sf_2t_rm, dst.x_scale2, dst.M, dst.K, pdl_flags);
    } else if (n_blk16 <= 512u) {
        return pdl_launch(detail::k_quant_bf16_to_nvfp4_2term<512u>, dim3(dst.M), 512u, 0, stream, enable_pdl,
                          d_X, dst.x_q_hi, dst.x_q_lo, dst.x_sf_2t_T, dst.x_sf_2t_rm, dst.x_scale2, dst.M, dst.K, pdl_flags);
    } else {
        return pdl_launch(detail::k_quant_bf16_to_nvfp4_2term<256u>, dim3(dst.M), 256u, 0, stream, enable_pdl,
                          d_X, dst.x_q_hi, dst.x_q_lo, dst.x_sf_2t_T, dst.x_sf_2t_rm, dst.x_scale2, dst.M, dst.K, pdl_flags);
    }
}

/* 1A-2. Quant-Once 1-Term Activation Quantizer: BF16 [M, K] -> QuantizedAct1TermView. */
inline cudaError_t quantize_bf16_to_nvfp4_1term(
    const __nv_bfloat16* d_X,
    const QuantizedAct1TermView& dst,
    cudaStream_t stream,
    bool enable_pdl = false,
    uint32_t pdl_flags = 0u)
{
    if (!d_X || !dst.x_q_hi || !dst.x_scale2 || dst.M == 0u || dst.K == 0u || (dst.K & 127u) != 0u) {
        return cudaErrorInvalidValue;
    }
    const uint32_t n_blk16 = dst.K >> 4;
    if (n_blk16 <= 128u) {
        return pdl_launch(detail::k_quant_bf16_to_nvfp4_1term<128u>, dim3(dst.M), 128u, 0, stream, enable_pdl,
                          d_X, dst.x_q_hi, dst.x_sf_1t_T, dst.x_sf_1t_rm, dst.x_scale2, dst.M, dst.K, pdl_flags);
    } else if (n_blk16 <= 192u) {
        return pdl_launch(detail::k_quant_bf16_to_nvfp4_1term<192u>, dim3(dst.M), 192u, 0, stream, enable_pdl,
                          d_X, dst.x_q_hi, dst.x_sf_1t_T, dst.x_sf_1t_rm, dst.x_scale2, dst.M, dst.K, pdl_flags);
    } else if (n_blk16 <= 256u) {
        return pdl_launch(detail::k_quant_bf16_to_nvfp4_1term<256u>, dim3(dst.M), 256u, 0, stream, enable_pdl,
                          d_X, dst.x_q_hi, dst.x_sf_1t_T, dst.x_sf_1t_rm, dst.x_scale2, dst.M, dst.K, pdl_flags);
    } else if (n_blk16 <= 512u) {
        return pdl_launch(detail::k_quant_bf16_to_nvfp4_1term<512u>, dim3(dst.M), 512u, 0, stream, enable_pdl,
                          d_X, dst.x_q_hi, dst.x_sf_1t_T, dst.x_sf_1t_rm, dst.x_scale2, dst.M, dst.K, pdl_flags);
    } else {
        return pdl_launch(detail::k_quant_bf16_to_nvfp4_1term<256u>, dim3(dst.M), 256u, 0, stream, enable_pdl,
                          d_X, dst.x_q_hi, dst.x_sf_1t_T, dst.x_sf_1t_rm, dst.x_scale2, dst.M, dst.K, pdl_flags);
    }
}

/* 1B. Fused Quantize-and-Scatter for MoE Tokens: BF16 [M, K] + d_sorted_tok[P] -> 2-term NVFP4 [P, K]. */
inline cudaError_t quantize_and_scatter_moe_tokens_2term(
    const __nv_bfloat16* d_X,
    const int32_t* d_sorted_tok,
    uint8_t* dst_q_hi,
    uint8_t* dst_q_lo,
    uint4* dst_sf_2t_rm,
    float* dst_scale2,
    uint32_t P,
    uint32_t K,
    cudaStream_t stream,
    bool enable_pdl = false,
    uint32_t pdl_flags = 0u)
{
    if (!d_X || !d_sorted_tok || !dst_q_hi || !dst_q_lo || !dst_sf_2t_rm || !dst_scale2 ||
        P == 0u || K == 0u || (K & 127u) != 0u) {
        return cudaErrorInvalidValue;
    }
    const uint32_t n_blk16 = K >> 4;
    if (n_blk16 <= 128u) {
        return pdl_launch(detail::k_quant_and_scatter_moe_tokens_2term<128u>, dim3(P), 128u, 0, stream, enable_pdl,
                          d_X, d_sorted_tok, dst_q_hi, dst_q_lo, dst_sf_2t_rm, dst_scale2, P, K, pdl_flags);
    } else if (n_blk16 <= 256u) {
        return pdl_launch(detail::k_quant_and_scatter_moe_tokens_2term<256u>, dim3(P), 256u, 0, stream, enable_pdl,
                          d_X, d_sorted_tok, dst_q_hi, dst_q_lo, dst_sf_2t_rm, dst_scale2, P, K, pdl_flags);
    } else {
        return pdl_launch(detail::k_quant_and_scatter_moe_tokens_2term<256u>, dim3(P), 256u, 0, stream, enable_pdl,
                          d_X, d_sorted_tok, dst_q_hi, dst_q_lo, dst_sf_2t_rm, dst_scale2, P, K, pdl_flags);
    }
}

/* 1C. Standalone Weight-Scale Transpose (can be called once at model load time to eliminate per-call transpose). */
template <WeightScaleLayout ScaleLayout = WeightScaleLayout::LinearRowMajor>
inline cudaError_t transpose_nvfp4_wsf(
    const uint8_t* d_w_scale,
    uint2* d_w_sf_T,
    uint32_t N,
    uint32_t K,
    cudaStream_t stream,
    uint32_t pdl_flags = 0u,
    uint32_t* d_bm_done = nullptr,
    uint32_t n_bm_tiles = 0u)
{
    if (!d_w_scale || !d_w_sf_T || N == 0u || K == 0u || (K & 127u) != 0u) {
        return cudaErrorInvalidValue;
    }
    const dim3 tgrid(((K >> 7) + 31u) >> 5, (N + 31u) >> 5);
    detail::k_transpose_nvfp4_wsf<ScaleLayout><<<tgrid, 256u, 0, stream>>>(
        d_w_scale, d_w_sf_T, N, K, pdl_flags, d_bm_done, n_bm_tiles);
    return cudaGetLastError();
}

/* 2A. Dense 2-Term NVFP4 OMMA.SF.16864 Early-TMA GEMM consuming a pre-quantized QuantizedAct2TermView.
 *     Computes Y[M, N] = X[M, K] @ W[N, K]^T with templated zero-overhead epilogue & weight-scale layout. */
template <
    WeightScaleLayout ScaleLayout = WeightScaleLayout::LinearRowMajor,
    typename Epilogue = EpilogueStoreBf16>
inline cudaError_t launch_nvfp4_dense_prefill_2term(
    const QuantizedAct2TermView& act,
    const DenseNvfp4WeightView& weight,
    Epilogue epilogue,
    const DensePrefillConfig& cfg,
    cudaStream_t stream)
{
    const uint32_t M = act.M;
    const uint32_t N = weight.N;
    const uint32_t K = weight.K;
    if (!act.x_q_hi || !act.x_q_lo || !act.x_sf_2t_T || !act.x_scale2 ||
        !weight.w_data || M == 0u || N == 0u || K == 0u ||
        act.K != K || (K & 127u) != 0u || (N & 127u) != 0u) {
        return cudaErrorInvalidValue;
    }
    if (((reinterpret_cast<uintptr_t>(weight.w_data) |
          reinterpret_cast<uintptr_t>(act.x_q_hi) |
          reinterpret_cast<uintptr_t>(act.x_q_lo)) & 15u) != 0u) {
        return cudaErrorInvalidValue;
    }

    const uint32_t n_bm_tiles = (M + 127u) / 128u;
    const bool eff_pdl   = cfg.enable_pdl && pdl_env_enabled();
    const bool eff_h1    = h1_hints_env_enabled();
    const bool do_disc   = l2_discard_env_enabled() && cfg.discard_x_l2 && (M >= 512u) && cfg.d_bn_done != nullptr &&
                           (((reinterpret_cast<uintptr_t>(act.x_q_hi) | reinterpret_cast<uintptr_t>(act.x_q_lo)) & 127u) == 0u);
    uint32_t* const d_bm_done = do_disc ? cfg.d_bn_done : nullptr;

    const uint2* d_wsf_T = weight.pretransposed_wsf_T;
    bool launched_transpose = false;
    if (d_wsf_T == nullptr) {
        if (!weight.w_scale || !cfg.d_wsf_T_scratch) return cudaErrorInvalidValue;
        cudaError_t te = transpose_nvfp4_wsf<ScaleLayout>(
            weight.w_scale, cfg.d_wsf_T_scratch, N, K, stream,
            eff_pdl ? 2u : 0u, d_bm_done, n_bm_tiles);
        if (te != cudaSuccess) return te;
        d_wsf_T = cfg.d_wsf_T_scratch;
        launched_transpose = true;
    } else if (d_bm_done != nullptr) {
        cudaMemsetAsync(d_bm_done, 0, static_cast<size_t>(n_bm_tiles) * sizeof(uint32_t), stream);
    }

    const bool use_bn256 = (cfg.force_bn == 256u && (N & 255u) == 0u);
    const bool use_h1    = eff_h1 && (N >= 3072u && M >= 2048u && K <= 4096u);

    CUtensorMap tmW{}, tmXh{}, tmXl{};
    auto& tma = detail::TmaRuntime::instance();
    if (!tma.encode_2d_u8_64xB(tmW, weight.w_data, N, K >> 1, 128u,
                               use_h1 ? CU_TENSOR_MAP_L2_PROMOTION_NONE : CU_TENSOR_MAP_L2_PROMOTION_L2_128B) ||
        !tma.encode_2d_u8_64xB(tmXh, act.x_q_hi, M, K >> 1, 128u, CU_TENSOR_MAP_L2_PROMOTION_L2_128B) ||
        !tma.encode_2d_u8_64xB(tmXl, act.x_q_lo, M, K >> 1, 128u, CU_TENSOR_MAP_L2_PROMOTION_L2_128B)) {
        return cudaErrorNotSupported;
    }

    const size_t y_bytes   = static_cast<size_t>(M) * static_cast<size_t>(N) * sizeof(__nv_bfloat16);
    const bool   st_cs     = cfg.streaming_store || (y_bytes > (20ull << 20));
    const bool   use_pdl   = eff_pdl && launched_transpose;
    const uint32_t pdl_flg = use_pdl ? 1u : 0u;
    const uint32_t h1_flg  = eff_h1 ? 1u : 0u;
    const uint8_t* xh_disc = do_disc ? act.x_q_hi : nullptr;
    const uint8_t* xl_disc = do_disc ? act.x_q_lo : nullptr;

    if (use_bn256) {
        constexpr uint32_t kSmem = detail::DenseTmaSmemTraits<256u>::kSmemBytes;
        const dim3 grid((N + 255u) / 256u, n_bm_tiles);
        if (st_cs) {
            constexpr auto k = detail::k_nvfp4_dense_omma_tma_2term<256u, Epilogue, true>;
            if (!detail::ensure_kernel_smem<k>(kSmem)) return cudaErrorMemoryAllocation;
            return pdl_launch(k, grid, 256u, kSmem, stream, use_pdl,
                              tmW, tmXh, tmXl, d_wsf_T, act.x_sf_2t_T, act.x_scale2,
                              weight.row_scale, epilogue, M, N, K, weight.alpha_scale,
                              pdl_flg, xh_disc, xl_disc, d_bm_done, h1_flg);
        } else {
            constexpr auto k = detail::k_nvfp4_dense_omma_tma_2term<256u, Epilogue, false>;
            if (!detail::ensure_kernel_smem<k>(kSmem)) return cudaErrorMemoryAllocation;
            return pdl_launch(k, grid, 256u, kSmem, stream, use_pdl,
                              tmW, tmXh, tmXl, d_wsf_T, act.x_sf_2t_T, act.x_scale2,
                              weight.row_scale, epilogue, M, N, K, weight.alpha_scale,
                              pdl_flg, xh_disc, xl_disc, d_bm_done, h1_flg);
        }
    } else {
        constexpr uint32_t kSmem = detail::DenseTmaSmemTraits<128u>::kSmemBytes;
        const dim3 grid((N + 127u) / 128u, n_bm_tiles);
        if (st_cs) {
            constexpr auto k = detail::k_nvfp4_dense_omma_tma_2term<128u, Epilogue, true>;
            if (!detail::ensure_kernel_smem<k>(kSmem)) return cudaErrorMemoryAllocation;
            return pdl_launch(k, grid, 128u, kSmem, stream, use_pdl,
                              tmW, tmXh, tmXl, d_wsf_T, act.x_sf_2t_T, act.x_scale2,
                              weight.row_scale, epilogue, M, N, K, weight.alpha_scale,
                              pdl_flg, xh_disc, xl_disc, d_bm_done, h1_flg);
        } else {
            constexpr auto k = detail::k_nvfp4_dense_omma_tma_2term<128u, Epilogue, false>;
            if (!detail::ensure_kernel_smem<k>(kSmem)) return cudaErrorMemoryAllocation;
            return pdl_launch(k, grid, 128u, kSmem, stream, use_pdl,
                              tmW, tmXh, tmXl, d_wsf_T, act.x_sf_2t_T, act.x_scale2,
                              weight.row_scale, epilogue, M, N, K, weight.alpha_scale,
                              pdl_flg, xh_disc, xl_disc, d_bm_done, h1_flg);
        }
    }
}

/* 2B. Convenience Overload: Quantize BF16 X[M, K] + Early-TMA Dense 2-Term NVFP4 GEMM in one PDL chain. */
template <
    WeightScaleLayout ScaleLayout = WeightScaleLayout::LinearRowMajor,
    typename Epilogue = EpilogueStoreBf16>
inline cudaError_t launch_nvfp4_dense_prefill_2term(
    const __nv_bfloat16* d_X,
    const QuantizedAct2TermView& act_scratch,
    const DenseNvfp4WeightView& weight,
    Epilogue epilogue,
    const DensePrefillConfig& cfg,
    cudaStream_t stream)
{
    const uint32_t M = act_scratch.M;
    const uint32_t N = weight.N;
    const uint32_t K = weight.K;
    if (!d_X || !act_scratch.x_q_hi || !act_scratch.x_q_lo || !act_scratch.x_sf_2t_T || !act_scratch.x_scale2 ||
        !weight.w_data || M == 0u || N == 0u || K == 0u || act_scratch.K != K || (K & 127u) != 0u || (N & 127u) != 0u) {
        return cudaErrorInvalidValue;
    }
    if (((reinterpret_cast<uintptr_t>(weight.w_data) |
          reinterpret_cast<uintptr_t>(act_scratch.x_q_hi) |
          reinterpret_cast<uintptr_t>(act_scratch.x_q_lo)) & 15u) != 0u) {
        return cudaErrorInvalidValue;
    }

    const uint32_t n_bm_tiles = (M + 127u) / 128u;
    const bool eff_pdl   = cfg.enable_pdl && pdl_env_enabled();
    const bool eff_h1    = h1_hints_env_enabled();
    const bool do_disc   = l2_discard_env_enabled() && cfg.discard_x_l2 && (M >= 512u) && cfg.d_bn_done != nullptr &&
                           (((reinterpret_cast<uintptr_t>(act_scratch.x_q_hi) |
                              reinterpret_cast<uintptr_t>(act_scratch.x_q_lo)) & 127u) == 0u);
    uint32_t* const d_bm_done = do_disc ? cfg.d_bn_done : nullptr;

    const uint2* d_wsf_T = weight.pretransposed_wsf_T;
    if (d_wsf_T == nullptr) {
        if (!weight.w_scale || !cfg.d_wsf_T_scratch) return cudaErrorInvalidValue;
        cudaError_t te = transpose_nvfp4_wsf<ScaleLayout>(
            weight.w_scale, cfg.d_wsf_T_scratch, N, K, stream,
            eff_pdl ? 2u : 0u, d_bm_done, n_bm_tiles);
        if (te != cudaSuccess) return te;
        d_wsf_T = cfg.d_wsf_T_scratch;
    } else if (d_bm_done != nullptr) {
        cudaMemsetAsync(d_bm_done, 0, static_cast<size_t>(n_bm_tiles) * sizeof(uint32_t), stream);
    }

    const bool     q_is_dep = eff_pdl && (weight.pretransposed_wsf_T == nullptr);
    const uint32_t q_pdl    = eff_pdl ? (q_is_dep ? 3u : 2u) : 0u;
    cudaError_t qe = quantize_bf16_to_nvfp4_2term(d_X, act_scratch, stream, q_is_dep, q_pdl);
    if (qe != cudaSuccess) return qe;

    DenseNvfp4WeightView w_ready = weight;
    w_ready.pretransposed_wsf_T  = d_wsf_T;

    DensePrefillConfig cfg_ready = cfg;
    /* d_bm_done was already zeroed above; run GEMM with PDL wait on quantizer! */
    const bool use_bn256 = (cfg.force_bn == 256u && (N & 255u) == 0u);
    const bool use_h1    = eff_h1 && (N >= 3072u && M >= 2048u && K <= 4096u);

    CUtensorMap tmW{}, tmXh{}, tmXl{};
    auto& tma = detail::TmaRuntime::instance();
    if (!tma.encode_2d_u8_64xB(tmW, weight.w_data, N, K >> 1, 128u,
                               use_h1 ? CU_TENSOR_MAP_L2_PROMOTION_NONE : CU_TENSOR_MAP_L2_PROMOTION_L2_128B) ||
        !tma.encode_2d_u8_64xB(tmXh, act_scratch.x_q_hi, M, K >> 1, 128u, CU_TENSOR_MAP_L2_PROMOTION_L2_128B) ||
        !tma.encode_2d_u8_64xB(tmXl, act_scratch.x_q_lo, M, K >> 1, 128u, CU_TENSOR_MAP_L2_PROMOTION_L2_128B)) {
        return cudaErrorNotSupported;
    }

    const size_t y_bytes   = static_cast<size_t>(M) * static_cast<size_t>(N) * sizeof(__nv_bfloat16);
    const bool   st_cs     = cfg_ready.streaming_store || (y_bytes > (20ull << 20));
    const uint32_t pdl_flg = eff_pdl ? 1u : 0u;
    const uint32_t h1_flg  = eff_h1 ? 1u : 0u;
    const uint8_t* xh_disc = do_disc ? act_scratch.x_q_hi : nullptr;
    const uint8_t* xl_disc = do_disc ? act_scratch.x_q_lo : nullptr;

    if (use_bn256) {
        constexpr uint32_t kSmem = detail::DenseTmaSmemTraits<256u>::kSmemBytes;
        const dim3 grid((N + 255u) / 256u, n_bm_tiles);
        if (st_cs) {
            constexpr auto k = detail::k_nvfp4_dense_omma_tma_2term<256u, Epilogue, true>;
            if (!detail::ensure_kernel_smem<k>(kSmem)) return cudaErrorMemoryAllocation;
            return pdl_launch(k, grid, 256u, kSmem, stream, eff_pdl,
                              tmW, tmXh, tmXl, d_wsf_T, act_scratch.x_sf_2t_T, act_scratch.x_scale2,
                              weight.row_scale, epilogue, M, N, K, weight.alpha_scale,
                              pdl_flg, xh_disc, xl_disc, d_bm_done, h1_flg);
        } else {
            constexpr auto k = detail::k_nvfp4_dense_omma_tma_2term<256u, Epilogue, false>;
            if (!detail::ensure_kernel_smem<k>(kSmem)) return cudaErrorMemoryAllocation;
            return pdl_launch(k, grid, 256u, kSmem, stream, eff_pdl,
                              tmW, tmXh, tmXl, d_wsf_T, act_scratch.x_sf_2t_T, act_scratch.x_scale2,
                              weight.row_scale, epilogue, M, N, K, weight.alpha_scale,
                              pdl_flg, xh_disc, xl_disc, d_bm_done, h1_flg);
        }
    } else {
        constexpr uint32_t kSmem = detail::DenseTmaSmemTraits<128u>::kSmemBytes;
        const dim3 grid((N + 127u) / 128u, n_bm_tiles);
        if (st_cs) {
            constexpr auto k = detail::k_nvfp4_dense_omma_tma_2term<128u, Epilogue, true>;
            if (!detail::ensure_kernel_smem<k>(kSmem)) return cudaErrorMemoryAllocation;
            return pdl_launch(k, grid, 128u, kSmem, stream, eff_pdl,
                              tmW, tmXh, tmXl, d_wsf_T, act_scratch.x_sf_2t_T, act_scratch.x_scale2,
                              weight.row_scale, epilogue, M, N, K, weight.alpha_scale,
                              pdl_flg, xh_disc, xl_disc, d_bm_done, h1_flg);
        } else {
            constexpr auto k = detail::k_nvfp4_dense_omma_tma_2term<128u, Epilogue, false>;
            if (!detail::ensure_kernel_smem<k>(kSmem)) return cudaErrorMemoryAllocation;
            return pdl_launch(k, grid, 128u, kSmem, stream, eff_pdl,
                              tmW, tmXh, tmXl, d_wsf_T, act_scratch.x_sf_2t_T, act_scratch.x_scale2,
                              weight.row_scale, epilogue, M, N, K, weight.alpha_scale,
                              pdl_flg, xh_disc, xl_disc, d_bm_done, h1_flg);
        }
    }
}

/* 2C. Opt-In Dense 1-Term NVFP4 OMMA.SF.16864 Early-TMA GEMM consuming pre-quantized QuantizedAct1TermView. */
template <
    WeightScaleLayout ScaleLayout = WeightScaleLayout::LinearRowMajor,
    typename Epilogue = EpilogueStoreBf16>
inline cudaError_t launch_nvfp4_dense_prefill_1term(
    const QuantizedAct1TermView& act,
    const DenseNvfp4WeightView& weight,
    Epilogue epilogue,
    const DensePrefillConfig& cfg,
    cudaStream_t stream)
{
    const uint32_t M = act.M;
    const uint32_t N = weight.N;
    const uint32_t K = weight.K;
    if (!act.x_q_hi || !act.x_sf_1t_T || !act.x_scale2 ||
        !weight.w_data || M == 0u || N == 0u || K == 0u ||
        act.K != K || (K & 127u) != 0u || (N & 127u) != 0u) {
        return cudaErrorInvalidValue;
    }
    if (((reinterpret_cast<uintptr_t>(weight.w_data) |
          reinterpret_cast<uintptr_t>(act.x_q_hi)) & 15u) != 0u) {
        return cudaErrorInvalidValue;
    }

    const uint32_t n_bm_tiles = (M + 127u) / 128u;
    const bool eff_pdl   = cfg.enable_pdl && pdl_env_enabled();
    const bool eff_h1    = h1_hints_env_enabled();
    const bool do_disc   = l2_discard_env_enabled() && cfg.discard_x_l2 && (M >= 512u) && cfg.d_bn_done != nullptr &&
                           ((reinterpret_cast<uintptr_t>(act.x_q_hi) & 127u) == 0u);
    uint32_t* const d_bm_done = do_disc ? cfg.d_bn_done : nullptr;

    const uint2* d_wsf_T = weight.pretransposed_wsf_T;
    bool launched_transpose = false;
    if (d_wsf_T == nullptr) {
        if (!weight.w_scale || !cfg.d_wsf_T_scratch) return cudaErrorInvalidValue;
        cudaError_t te = transpose_nvfp4_wsf<ScaleLayout>(
            weight.w_scale, cfg.d_wsf_T_scratch, N, K, stream,
            eff_pdl ? 2u : 0u, d_bm_done, n_bm_tiles);
        if (te != cudaSuccess) return te;
        d_wsf_T = cfg.d_wsf_T_scratch;
        launched_transpose = true;
    } else if (d_bm_done != nullptr) {
        cudaMemsetAsync(d_bm_done, 0, static_cast<size_t>(n_bm_tiles) * sizeof(uint32_t), stream);
    }

    const bool use_bn256 = (cfg.force_bn == 256u && (N & 255u) == 0u);
    const bool use_h1    = eff_h1 && (N >= 3072u && M >= 2048u && K <= 4096u);

    CUtensorMap tmW{}, tmXh{};
    auto& tma = detail::TmaRuntime::instance();
    if (!tma.encode_2d_u8_64xB(tmW, weight.w_data, N, K >> 1, 128u,
                               use_h1 ? CU_TENSOR_MAP_L2_PROMOTION_NONE : CU_TENSOR_MAP_L2_PROMOTION_L2_128B) ||
        !tma.encode_2d_u8_64xB(tmXh, act.x_q_hi, M, K >> 1, 128u, CU_TENSOR_MAP_L2_PROMOTION_L2_128B)) {
        return cudaErrorNotSupported;
    }

    const size_t y_bytes   = static_cast<size_t>(M) * static_cast<size_t>(N) * sizeof(__nv_bfloat16);
    const bool   st_cs     = cfg.streaming_store || (y_bytes > (20ull << 20));
    const bool   use_pdl   = eff_pdl && launched_transpose;
    const uint32_t pdl_flg = use_pdl ? 1u : 0u;
    const uint32_t h1_flg  = eff_h1 ? 1u : 0u;
    const uint8_t* xh_disc = do_disc ? act.x_q_hi : nullptr;

    if (use_bn256) {
        constexpr uint32_t kSmem = detail::DenseTma1TermSmemTraits<256u>::kSmemBytes;
        const dim3 grid((N + 255u) / 256u, n_bm_tiles);
        if (st_cs) {
            constexpr auto k = detail::k_nvfp4_dense_omma_tma_1term<256u, Epilogue, true>;
            if (!detail::ensure_kernel_smem<k>(kSmem)) return cudaErrorMemoryAllocation;
            return pdl_launch(k, grid, 256u, kSmem, stream, use_pdl,
                              tmW, tmXh, d_wsf_T, act.x_sf_1t_T, act.x_scale2,
                              weight.row_scale, epilogue, M, N, K, weight.alpha_scale,
                              pdl_flg, xh_disc, d_bm_done, h1_flg);
        } else {
            constexpr auto k = detail::k_nvfp4_dense_omma_tma_1term<256u, Epilogue, false>;
            if (!detail::ensure_kernel_smem<k>(kSmem)) return cudaErrorMemoryAllocation;
            return pdl_launch(k, grid, 256u, kSmem, stream, use_pdl,
                              tmW, tmXh, d_wsf_T, act.x_sf_1t_T, act.x_scale2,
                              weight.row_scale, epilogue, M, N, K, weight.alpha_scale,
                              pdl_flg, xh_disc, d_bm_done, h1_flg);
        }
    } else {
        constexpr uint32_t kSmem = detail::DenseTma1TermSmemTraits<128u>::kSmemBytes;
        const dim3 grid((N + 127u) / 128u, n_bm_tiles);
        if (st_cs) {
            constexpr auto k = detail::k_nvfp4_dense_omma_tma_1term<128u, Epilogue, true>;
            if (!detail::ensure_kernel_smem<k>(kSmem)) return cudaErrorMemoryAllocation;
            return pdl_launch(k, grid, 128u, kSmem, stream, use_pdl,
                              tmW, tmXh, d_wsf_T, act.x_sf_1t_T, act.x_scale2,
                              weight.row_scale, epilogue, M, N, K, weight.alpha_scale,
                              pdl_flg, xh_disc, d_bm_done, h1_flg);
        } else {
            constexpr auto k = detail::k_nvfp4_dense_omma_tma_1term<128u, Epilogue, false>;
            if (!detail::ensure_kernel_smem<k>(kSmem)) return cudaErrorMemoryAllocation;
            return pdl_launch(k, grid, 128u, kSmem, stream, use_pdl,
                              tmW, tmXh, d_wsf_T, act.x_sf_1t_T, act.x_scale2,
                              weight.row_scale, epilogue, M, N, K, weight.alpha_scale,
                              pdl_flg, xh_disc, d_bm_done, h1_flg);
        }
    }
}

/* 2D. Convenience Overload: Quantize BF16 X[M, K] + Early-TMA Dense 1-Term NVFP4 GEMM in one PDL chain. */
template <
    WeightScaleLayout ScaleLayout = WeightScaleLayout::LinearRowMajor,
    typename Epilogue = EpilogueStoreBf16>
inline cudaError_t launch_nvfp4_dense_prefill_1term(
    const __nv_bfloat16* d_X,
    const QuantizedAct1TermView& act_scratch,
    const DenseNvfp4WeightView& weight,
    Epilogue epilogue,
    const DensePrefillConfig& cfg,
    cudaStream_t stream)
{
    const uint32_t M = act_scratch.M;
    const uint32_t N = weight.N;
    const uint32_t K = weight.K;
    if (!d_X || !act_scratch.x_q_hi || !act_scratch.x_sf_1t_T || !act_scratch.x_scale2 ||
        !weight.w_data || M == 0u || N == 0u || K == 0u || act_scratch.K != K || (K & 127u) != 0u || (N & 127u) != 0u) {
        return cudaErrorInvalidValue;
    }
    if (((reinterpret_cast<uintptr_t>(weight.w_data) |
          reinterpret_cast<uintptr_t>(act_scratch.x_q_hi)) & 15u) != 0u) {
        return cudaErrorInvalidValue;
    }

    const uint32_t n_bm_tiles = (M + 127u) / 128u;
    const bool eff_pdl   = cfg.enable_pdl && pdl_env_enabled();
    const bool eff_h1    = h1_hints_env_enabled();
    const bool do_disc   = l2_discard_env_enabled() && cfg.discard_x_l2 && (M >= 512u) && cfg.d_bn_done != nullptr &&
                           ((reinterpret_cast<uintptr_t>(act_scratch.x_q_hi) & 127u) == 0u);
    uint32_t* const d_bm_done = do_disc ? cfg.d_bn_done : nullptr;

    const uint2* d_wsf_T = weight.pretransposed_wsf_T;
    if (d_wsf_T == nullptr) {
        if (!weight.w_scale || !cfg.d_wsf_T_scratch) return cudaErrorInvalidValue;
        cudaError_t te = transpose_nvfp4_wsf<ScaleLayout>(
            weight.w_scale, cfg.d_wsf_T_scratch, N, K, stream,
            eff_pdl ? 2u : 0u, d_bm_done, n_bm_tiles);
        if (te != cudaSuccess) return te;
        d_wsf_T = cfg.d_wsf_T_scratch;
    } else if (d_bm_done != nullptr) {
        cudaMemsetAsync(d_bm_done, 0, static_cast<size_t>(n_bm_tiles) * sizeof(uint32_t), stream);
    }

    const bool     q_is_dep = eff_pdl && (weight.pretransposed_wsf_T == nullptr);
    const uint32_t q_pdl    = eff_pdl ? (q_is_dep ? 3u : 2u) : 0u;
    cudaError_t qe = quantize_bf16_to_nvfp4_1term(d_X, act_scratch, stream, q_is_dep, q_pdl);
    if (qe != cudaSuccess) return qe;

    const bool use_bn256 = (cfg.force_bn == 256u && (N & 255u) == 0u);
    const bool use_h1    = eff_h1 && (N >= 3072u && M >= 2048u && K <= 4096u);

    CUtensorMap tmW{}, tmXh{};
    auto& tma = detail::TmaRuntime::instance();
    if (!tma.encode_2d_u8_64xB(tmW, weight.w_data, N, K >> 1, 128u,
                               use_h1 ? CU_TENSOR_MAP_L2_PROMOTION_NONE : CU_TENSOR_MAP_L2_PROMOTION_L2_128B) ||
        !tma.encode_2d_u8_64xB(tmXh, act_scratch.x_q_hi, M, K >> 1, 128u, CU_TENSOR_MAP_L2_PROMOTION_L2_128B)) {
        return cudaErrorNotSupported;
    }

    const size_t y_bytes   = static_cast<size_t>(M) * static_cast<size_t>(N) * sizeof(__nv_bfloat16);
    const bool   st_cs     = cfg.streaming_store || (y_bytes > (20ull << 20));
    const uint32_t pdl_flg = eff_pdl ? 1u : 0u;
    const uint32_t h1_flg  = eff_h1 ? 1u : 0u;
    const uint8_t* xh_disc = do_disc ? act_scratch.x_q_hi : nullptr;

    if (use_bn256) {
        constexpr uint32_t kSmem = detail::DenseTma1TermSmemTraits<256u>::kSmemBytes;
        const dim3 grid((N + 255u) / 256u, n_bm_tiles);
        if (st_cs) {
            constexpr auto k = detail::k_nvfp4_dense_omma_tma_1term<256u, Epilogue, true>;
            if (!detail::ensure_kernel_smem<k>(kSmem)) return cudaErrorMemoryAllocation;
            return pdl_launch(k, grid, 256u, kSmem, stream, eff_pdl,
                              tmW, tmXh, d_wsf_T, act_scratch.x_sf_1t_T, act_scratch.x_scale2,
                              weight.row_scale, epilogue, M, N, K, weight.alpha_scale,
                              pdl_flg, xh_disc, d_bm_done, h1_flg);
        } else {
            constexpr auto k = detail::k_nvfp4_dense_omma_tma_1term<256u, Epilogue, false>;
            if (!detail::ensure_kernel_smem<k>(kSmem)) return cudaErrorMemoryAllocation;
            return pdl_launch(k, grid, 256u, kSmem, stream, eff_pdl,
                              tmW, tmXh, d_wsf_T, act_scratch.x_sf_1t_T, act_scratch.x_scale2,
                              weight.row_scale, epilogue, M, N, K, weight.alpha_scale,
                              pdl_flg, xh_disc, d_bm_done, h1_flg);
        }
    } else {
        constexpr uint32_t kSmem = detail::DenseTma1TermSmemTraits<128u>::kSmemBytes;
        const dim3 grid((N + 127u) / 128u, n_bm_tiles);
        if (st_cs) {
            constexpr auto k = detail::k_nvfp4_dense_omma_tma_1term<128u, Epilogue, true>;
            if (!detail::ensure_kernel_smem<k>(kSmem)) return cudaErrorMemoryAllocation;
            return pdl_launch(k, grid, 128u, kSmem, stream, eff_pdl,
                              tmW, tmXh, d_wsf_T, act_scratch.x_sf_1t_T, act_scratch.x_scale2,
                              weight.row_scale, epilogue, M, N, K, weight.alpha_scale,
                              pdl_flg, xh_disc, d_bm_done, h1_flg);
        } else {
            constexpr auto k = detail::k_nvfp4_dense_omma_tma_1term<128u, Epilogue, false>;
            if (!detail::ensure_kernel_smem<k>(kSmem)) return cudaErrorMemoryAllocation;
            return pdl_launch(k, grid, 128u, kSmem, stream, eff_pdl,
                              tmW, tmXh, d_wsf_T, act_scratch.x_sf_1t_T, act_scratch.x_scale2,
                              weight.row_scale, epilogue, M, N, K, weight.alpha_scale,
                              pdl_flg, xh_disc, d_bm_done, h1_flg);
        }
    }
}

/* 3. Grouped NVFP4 MoE Prefill (Quant-Once + Adaptive BM=64/128 + Fused Acc-Zero + Early-TMA).
 *    Supports Qwen4 (`Split` + `Swizzled128x4` + `SwiGluActivation`),
 *    Inkling-2 (`FusedInterleaved`/`FusedConcat` + `LinearRowMajor` + `SoftcappedSwiGluActivation`),
 *    and arbitrary `(E <= 512, top_k, H % 128 == 0, I % 128 == 0)` shapes with zero `cuBLASLt`! */
template <
    MoeGateUpLayout   WLayout     = MoeGateUpLayout::Split,
    WeightScaleLayout ScaleLayout = WeightScaleLayout::LinearRowMajor,
    typename          ActivationFn = SwiGluActivation>
inline cudaError_t launch_nvfp4_moe_prefill_2term(
    const __nv_bfloat16* d_X,
    const int32_t* d_topk_ids,
    const float* d_topk_weights,
    const MoeNvfp4WeightsView& w,
    __nv_bfloat16* d_Y,
    const MoePrefillScratch& scratch,
    uint32_t M,
    uint32_t top_k,
    const MoeLaunchConfig& cfg,
    cudaStream_t stream,
    ActivationFn act_fn = ActivationFn{})
{
    if (!d_X || !d_topk_ids || !d_topk_weights || (!cfg.skip_bf16_cast && !d_Y) || !scratch.base ||
        !w.w_gate || !w.w_gate_scale || !w.w_down || !w.w_down_scale ||
        M == 0u || top_k == 0u || w.E == 0u || w.E > kMoeMaxExperts ||
        w.H == 0u || w.I == 0u || (w.H & 127u) != 0u || (w.I & 127u) != 0u) {
        return cudaErrorInvalidValue;
    }
    if constexpr (WLayout == MoeGateUpLayout::Split) {
        if (!w.w_up || !w.w_up_scale) return cudaErrorInvalidValue;
    }
    const size_t need = moe_prefill_scratch_bytes(M, top_k, w.E, w.H, w.I);
    if (scratch.bytes < need || (reinterpret_cast<uintptr_t>(scratch.base) & 255u) != 0u) {
        return cudaErrorInvalidValue;
    }

    const uint32_t P = M * top_k;
    const bool use_bm128 = (cfg.force_bm == 128u) ||
                           (cfg.force_bm == 0u && (static_cast<uint64_t>(P) >= static_cast<uint64_t>(w.E) * 80ull));
    const uint32_t BM        = use_bm128 ? 128u : 64u;
    const uint32_t max_tiles = static_cast<uint32_t>(std::min<size_t>(P, static_cast<size_t>(w.E) + (P / BM) + 1u));

    /* Carve caller-owned flat scratch buffer (all pointers 256B aligned). */
    size_t off = 0u;
    uint32_t*    d_num_tiles  = reinterpret_cast<uint32_t*>(scratch.base + off); off += align_up_256(4u * sizeof(uint32_t));
    MoeTileMeta* d_tiles      = reinterpret_cast<MoeTileMeta*>(scratch.base + off);
    off += align_up_256(std::min<size_t>(P, static_cast<size_t>(w.E) + (P / 64u) + 1u) * sizeof(MoeTileMeta));
    int32_t*     d_sorted_tok = reinterpret_cast<int32_t*>(scratch.base + off);  off += align_up_256(static_cast<size_t>(P) * sizeof(int32_t));
    float*       d_sorted_w   = reinterpret_cast<float*>(scratch.base + off);    off += align_up_256(static_cast<size_t>(P) * sizeof(float));
    uint8_t*     d_x_q_2t     = scratch.base + off;                              off += align_up_256(static_cast<size_t>(M) * w.H);
    uint4*       d_x_sf_2t    = reinterpret_cast<uint4*>(scratch.base + off);    off += align_up_256(static_cast<size_t>(M) * (w.H >> 3));
    float*       d_x_scale2   = reinterpret_cast<float*>(scratch.base + off);    off += align_up_256(static_cast<size_t>(M) * sizeof(float));
    uint8_t*     d_mid_q_hi   = scratch.base + off;                              off += align_up_256(static_cast<size_t>(P) * (w.I >> 1));
    uint8_t*     d_mid_q_lo   = scratch.base + off;                              off += align_up_256(static_cast<size_t>(P) * (w.I >> 1));
    uint2*       d_mid_sf_u2  = reinterpret_cast<uint2*>(scratch.base + off);    off += align_up_256(static_cast<size_t>(P) * (w.I >> 3));
    float*       d_acc_f32    = reinterpret_cast<float*>(scratch.base + off);

    const size_t gate_exp_rows   = (WLayout == MoeGateUpLayout::Split) ? w.I : (2u * w.I);
    const size_t gate_sc_stride  = (w.gate_scale_exp_stride != 0u) ? w.gate_scale_exp_stride : (gate_exp_rows * (w.H >> 4));
    const size_t up_sc_stride    = (w.up_scale_exp_stride != 0u) ? w.up_scale_exp_stride : (static_cast<size_t>(w.I) * (w.H >> 4));
    const size_t down_sc_stride  = (w.down_scale_exp_stride != 0u) ? w.down_scale_exp_stride : (static_cast<size_t>(w.H) * (w.I >> 4));

    const bool     use_pdl   = cfg.enable_pdl && pdl_env_enabled();
    const bool     use_disc  = cfg.discard_l2 && l2_discard_env_enabled();
    const uint32_t use_hints = h1_hints_env_enabled() ? 1u : 0u;
    const uint32_t hband_n   = moe_down_hband_tiles(w.H);
    const uint32_t n_blk16_h = w.H >> 4;
    const uint32_t gu_grid_x = w.I >> 6; /* 64 intermediate channels per CTA */
    const uint32_t dn_grid_x = w.H >> 7; /* 128 hidden channels per CTA */
    const uint32_t num_bands = (hband_n > 0u) ? (dn_grid_x / hband_n) : 0u;
    const dim3     dn_grid   = (hband_n > 0u) ? dim3(hband_n * max_tiles, num_bands)
                                              : dim3(dn_grid_x, max_tiles);
    const uint32_t x_disc_lines = (use_disc && M >= 512u)
                                      ? static_cast<uint32_t>((static_cast<size_t>(M) * (cfg.one_term_gate_up ? (w.H >> 1) : w.H)) >> 7)
                                      : 0u;

    /* Encode Hardware 2D TMA Tensor Maps (zero -lcuda). */
    auto& tma = detail::TmaRuntime::instance();
    CUtensorMap tmW0{}, tmW1{}, tmWd{}, tmMh{}, tmMl{};
    const uint32_t w0_box_rows = (WLayout == MoeGateUpLayout::FusedInterleaved) ? 128u : 64u;
    if (!tma.encode_2d_u8_64xB(tmW0, w.w_gate, static_cast<uint32_t>(w.E * gate_exp_rows),
                               w.H >> 1, w0_box_rows, CU_TENSOR_MAP_L2_PROMOTION_L2_256B)) {
        return cudaErrorNotSupported;
    }
    if constexpr (WLayout == MoeGateUpLayout::Split) {
        if (!tma.encode_2d_u8_64xB(tmW1, w.w_up, w.E * w.I,
                                   w.H >> 1, 64u, CU_TENSOR_MAP_L2_PROMOTION_L2_256B)) {
            return cudaErrorNotSupported;
        }
    } else {
        tmW1 = tmW0;
    }
    /* In H-band mode, disable L2 promotion on streaming W_down so the 8 MiB acc_scratch band stays L2-resident! */
    const CUtensorMapL2promotion wd_l2_promo =
        (hband_n > 0u && use_hints != 0u) ? CU_TENSOR_MAP_L2_PROMOTION_NONE
                                          : CU_TENSOR_MAP_L2_PROMOTION_L2_128B;
    if (!tma.encode_2d_u8_64xB(tmWd, w.w_down, w.E * w.H, w.I >> 1, 128u, wd_l2_promo) ||
        !tma.encode_2d_u8_64xB(tmMh, d_mid_q_hi, P, w.I >> 1, 64u, CU_TENSOR_MAP_L2_PROMOTION_L2_128B)) {
        return cudaErrorNotSupported;
    }
    const bool use_bn256_path = cfg.down_bn256 && ((w.H & 255u) == 0u) && (hband_n == 0u || (hband_n & 1u) == 0u);
    const float eff_adaptive_thresh = (cfg.adaptive_down_lo_thresh > 0.0f)
                                          ? cfg.adaptive_down_lo_thresh
                                          : (cfg.one_term_gate_up ? moe_adaptive_down_thresh_env() : 0.0f);
    const bool use_adaptive_down = (!cfg.one_term_down) && (eff_adaptive_thresh > 0.0f) &&
                                   use_bn256_path && (w.I <= 2048u);

    if (!cfg.one_term_down || use_adaptive_down) {
        if (!tma.encode_2d_u8_64xB(tmMl, d_mid_q_lo, P, w.I >> 1, 64u, CU_TENSOR_MAP_L2_PROMOTION_L2_128B)) {
            return cudaErrorNotSupported;
        }
    } else {
        tmMl = tmMh;
    }

    /* Stage 0: Parallel histogram + prefix sum + tile builder + token/weight scatter. */
    if (use_bm128) {
        detail::k_moe_build_and_scatter<128u><<<1u, 512u, 0, stream>>>(
            d_topk_ids, d_topk_weights, d_tiles, d_num_tiles, d_sorted_tok, d_sorted_w,
            P, top_k, w.E, use_pdl ? 2u : 0u, cfg.sort_tiles_desc);
    } else {
        detail::k_moe_build_and_scatter<64u><<<1u, 512u, 0, stream>>>(
            d_topk_ids, d_topk_weights, d_tiles, d_num_tiles, d_sorted_tok, d_sorted_w,
            P, top_k, w.E, use_pdl ? 2u : 0u, cfg.sort_tiles_desc);
    }

    /* Stage 1: Quant-Once Activation Quantizer (2-term or 1-term) + Fused acc_scratch Zeroing. */
    const uint32_t q_pdl = use_pdl ? 3u : 0u;
    cudaError_t err = cudaSuccess;
    auto launch_stage1 = [&](auto one_term_tag) -> cudaError_t {
        constexpr bool OT = decltype(one_term_tag)::value;
        if (n_blk16_h <= 128u) {
            return pdl_launch(detail::k_quant_x_moe_nvfp4_2term_zero_acc<128u, OT>, dim3(M), 128u, 0, stream, use_pdl,
                              d_X, d_x_q_2t, d_x_sf_2t, d_x_scale2, d_acc_f32, M, w.H, q_pdl);
        } else if (n_blk16_h <= 192u) {
            return pdl_launch(detail::k_quant_x_moe_nvfp4_2term_zero_acc<192u, OT>, dim3(M), 192u, 0, stream, use_pdl,
                              d_X, d_x_q_2t, d_x_sf_2t, d_x_scale2, d_acc_f32, M, w.H, q_pdl);
        } else if (n_blk16_h <= 256u) {
            return pdl_launch(detail::k_quant_x_moe_nvfp4_2term_zero_acc<256u, OT>, dim3(M), 256u, 0, stream, use_pdl,
                              d_X, d_x_q_2t, d_x_sf_2t, d_x_scale2, d_acc_f32, M, w.H, q_pdl);
        } else {
            return pdl_launch(detail::k_quant_x_moe_nvfp4_2term_zero_acc<256u, OT>, dim3(M), 256u, 0, stream, use_pdl,
                              d_X, d_x_q_2t, d_x_sf_2t, d_x_scale2, d_acc_f32, M, w.H, q_pdl);
        }
    };
    err = cfg.one_term_gate_up ? launch_stage1(std::true_type{}) : launch_stage1(std::false_type{});
    if (err != cudaSuccess) return err;

    /* Stage 2 + Stage 3: Early-TMA Gate+Up+Act+MidQuant -> Full-TMA Down+WeightedScatterAdd. */
    float mid_s2 = (cfg.mid_scale2 > 0.0f) ? cfg.mid_scale2 : 0.125f;
    if (cfg.one_term_down || use_adaptive_down) {
        const float ov = (cfg.one_term_mid_scale2 > 0.0f) ? cfg.one_term_mid_scale2 : moe_1term_mid_scale2_env();
        if (ov > 0.0f) mid_s2 = ov;
    }
    const uint32_t dn_pdl       = use_pdl ? (cfg.skip_bf16_cast ? 1u : 3u) : 0u;
    const uint32_t one_term_mid = cfg.one_term_down ? 1u : (use_adaptive_down ? 2u : 0u);
    auto launch_stage2_3 = [&](auto bm_tag) -> cudaError_t {
        constexpr uint32_t BM_T = decltype(bm_tag)::value;
        cudaError_t e2 = cudaSuccess;
        if (cfg.one_term_gate_up) {
            constexpr auto k_gu = detail::k_moe_nvfp4_2term_gate_up_tma<BM_T, WLayout, ScaleLayout, ActivationFn, true>;
            if (!detail::ensure_kernel_smem<k_gu>(detail::kMoeGateUpSmemBytes)) return cudaErrorMemoryAllocation;
            e2 = pdl_launch(k_gu, dim3(gu_grid_x, max_tiles), 256u, detail::kMoeGateUpSmemBytes, stream, use_pdl,
                            tmW0, tmW1, d_x_q_2t, d_x_sf_2t, d_x_scale2,
                            w.w_gate_scale, w.w_up_scale, w.w_gate_sc, w.w_up_sc,
                            d_tiles, d_num_tiles, d_sorted_tok,
                            d_mid_q_hi, d_mid_q_lo, d_mid_sf_u2,
                            w.H, w.I, gate_sc_stride, up_sc_stride, mid_s2, x_disc_lines, act_fn,
                            use_pdl ? 3u : 0u, use_hints, one_term_mid, eff_adaptive_thresh);
        } else {
            constexpr auto k_gu = detail::k_moe_nvfp4_2term_gate_up_tma<BM_T, WLayout, ScaleLayout, ActivationFn, false>;
            if (!detail::ensure_kernel_smem<k_gu>(detail::kMoeGateUpSmemBytes)) return cudaErrorMemoryAllocation;
            e2 = pdl_launch(k_gu, dim3(gu_grid_x, max_tiles), 256u, detail::kMoeGateUpSmemBytes, stream, use_pdl,
                            tmW0, tmW1, d_x_q_2t, d_x_sf_2t, d_x_scale2,
                            w.w_gate_scale, w.w_up_scale, w.w_gate_sc, w.w_up_sc,
                            d_tiles, d_num_tiles, d_sorted_tok,
                            d_mid_q_hi, d_mid_q_lo, d_mid_sf_u2,
                            w.H, w.I, gate_sc_stride, up_sc_stride, mid_s2, x_disc_lines, act_fn,
                            use_pdl ? 3u : 0u, use_hints, one_term_mid, eff_adaptive_thresh);
        }
        if (e2 != cudaSuccess) return e2;
        if (use_bn256_path) {
            const uint32_t dn_grid_x256 = w.H >> 8;
            const uint32_t hband_n256   = hband_n >> 1;
            const dim3     dn_grid256   = (hband_n256 > 0u) ? dim3(hband_n256 * max_tiles, num_bands)
                                                            : dim3(dn_grid_x256, max_tiles);
            constexpr uint32_t kDnSmem256 = (BM_T == 128u) ? detail::kMoeDownTmaBn256SmemBm128
                                                           : detail::kMoeDownTmaBn256SmemBm64;
            if (cfg.one_term_down) {
                constexpr auto k_dn = detail::k_moe_nvfp4_2term_down_tma_bn256<BM_T, ScaleLayout, true>;
                if (!detail::ensure_kernel_smem<k_dn>(kDnSmem256)) return cudaErrorMemoryAllocation;
                return pdl_launch(k_dn, dn_grid256, 256u, kDnSmem256, stream, use_pdl,
                                  tmWd, tmMh, tmMl, reinterpret_cast<const uint4*>(d_mid_sf_u2),
                                  w.w_down_scale, w.w_down_sc, d_tiles, d_num_tiles, d_sorted_tok, d_sorted_w,
                                  d_acc_f32, w.H, w.I, down_sc_stride, mid_s2,
                                  dn_pdl, use_hints, cfg.sort_tiles_desc, M, hband_n256);
            } else if (use_adaptive_down) {
                constexpr auto k_dn = detail::k_moe_nvfp4_adaptive_down_tma_bn256<BM_T, ScaleLayout>;
                if (!detail::ensure_kernel_smem<k_dn>(kDnSmem256)) return cudaErrorMemoryAllocation;
                return pdl_launch(k_dn, dn_grid256, 256u, kDnSmem256, stream, use_pdl,
                                  tmWd, tmMh, tmMl, reinterpret_cast<const uint4*>(d_mid_sf_u2),
                                  w.w_down_scale, w.w_down_sc, d_tiles, d_num_tiles, d_sorted_tok, d_sorted_w,
                                  d_acc_f32, w.H, w.I, down_sc_stride, mid_s2,
                                  dn_pdl, use_hints, cfg.sort_tiles_desc, M, hband_n256);
            } else {
                constexpr auto k_dn = detail::k_moe_nvfp4_2term_down_tma_bn256<BM_T, ScaleLayout, false>;
                if (!detail::ensure_kernel_smem<k_dn>(kDnSmem256)) return cudaErrorMemoryAllocation;
                return pdl_launch(k_dn, dn_grid256, 256u, kDnSmem256, stream, use_pdl,
                                  tmWd, tmMh, tmMl, reinterpret_cast<const uint4*>(d_mid_sf_u2),
                                  w.w_down_scale, w.w_down_sc, d_tiles, d_num_tiles, d_sorted_tok, d_sorted_w,
                                  d_acc_f32, w.H, w.I, down_sc_stride, mid_s2,
                                  dn_pdl, use_hints, cfg.sort_tiles_desc, M, hband_n256);
            }
        }
        if (cfg.one_term_down) {
            constexpr uint32_t kDnSmem = (BM_T == 128u) ? detail::kMoeDownTmaSmem1TermBm128
                                                        : detail::kMoeDownTmaSmem1TermBm64;
            constexpr auto k_dn = detail::k_moe_nvfp4_2term_down_tma<BM_T, ScaleLayout, true>;
            if (!detail::ensure_kernel_smem<k_dn>(kDnSmem)) return cudaErrorMemoryAllocation;
            return pdl_launch(k_dn, dn_grid, 128u, kDnSmem, stream, use_pdl,
                              tmWd, tmMh, tmMl, reinterpret_cast<const uint4*>(d_mid_sf_u2),
                              w.w_down_scale, w.w_down_sc, d_tiles, d_num_tiles, d_sorted_tok, d_sorted_w,
                              d_acc_f32, w.H, w.I, down_sc_stride, mid_s2,
                              static_cast<const uint8_t*>(nullptr), static_cast<const uint8_t*>(nullptr),
                              dn_pdl, use_hints, cfg.sort_tiles_desc, M, hband_n);
        } else {
            constexpr uint32_t kDnSmem = (BM_T == 128u) ? detail::kMoeDownTmaSmemBm128
                                                        : detail::kMoeDownTmaSmemBm64;
            constexpr auto k_dn = detail::k_moe_nvfp4_2term_down_tma<BM_T, ScaleLayout, false>;
            if (!detail::ensure_kernel_smem<k_dn>(kDnSmem)) return cudaErrorMemoryAllocation;
            return pdl_launch(k_dn, dn_grid, 128u, kDnSmem, stream, use_pdl,
                              tmWd, tmMh, tmMl, reinterpret_cast<const uint4*>(d_mid_sf_u2),
                              w.w_down_scale, w.w_down_sc, d_tiles, d_num_tiles, d_sorted_tok, d_sorted_w,
                              d_acc_f32, w.H, w.I, down_sc_stride, mid_s2,
                              static_cast<const uint8_t*>(nullptr), static_cast<const uint8_t*>(nullptr),
                              dn_pdl, use_hints, cfg.sort_tiles_desc, M, hband_n);
        }
    };
    err = use_bm128 ? launch_stage2_3(std::integral_constant<uint32_t, 128u>{})
                    : launch_stage2_3(std::integral_constant<uint32_t, 64u>{});
    if (err != cudaSuccess) return err;

    if (cfg.out_acc_f32 != nullptr) *cfg.out_acc_f32 = d_acc_f32;
    if (cfg.out_acc_hband_cols != nullptr) *cfg.out_acc_hband_cols = (hband_n << 7);
    if (cfg.skip_bf16_cast) return cudaSuccess;

    /* Stage 4: Vectorized FP32 -> BF16 cast (or residual add) + L2 discard of acc_scratch. */
    const uint64_t total_out = static_cast<uint64_t>(M) * static_cast<uint64_t>(w.H);
    const uint32_t cast_grid = static_cast<uint32_t>(((total_out >> 2) + 255ull) / 256ull);
    if (hband_n > 0u) {
        if (cfg.accumulate_out) {
            return pdl_launch(detail::k_moe_f32_to_bf16_vec_hband<true>, dim3(cast_grid), 256u, 0, stream, use_pdl,
                              d_acc_f32, d_Y, total_out, use_disc, use_pdl ? 1u : 0u, M, w.H, hband_n);
        } else {
            return pdl_launch(detail::k_moe_f32_to_bf16_vec_hband<false>, dim3(cast_grid), 256u, 0, stream, use_pdl,
                              d_acc_f32, d_Y, total_out, use_disc, use_pdl ? 1u : 0u, M, w.H, hband_n);
        }
    }
    if (cfg.accumulate_out) {
        return pdl_launch(detail::k_moe_f32_to_bf16_vec<true>, dim3(cast_grid), 256u, 0, stream, use_pdl,
                          d_acc_f32, d_Y, total_out, use_disc, use_pdl ? 1u : 0u);
    } else {
        return pdl_launch(detail::k_moe_f32_to_bf16_vec<false>, dim3(cast_grid), 256u, 0, stream, use_pdl,
                          d_acc_f32, d_Y, total_out, use_disc, use_pdl ? 1u : 0u);
    }
}

} /* namespace nvfp4_prefill */
} /* namespace sm121 */
} /* namespace sparkles */
