#pragma once
/*
 * Sprint 32A-2: DENSEW4R1 (B16-RHT + H2-GPTQ NVFP4) Decode & 1-Term Prefill
 * CUDA Kernel Interfaces for Qwen4-35B-A3B on NVIDIA DGX Spark GB10 (sm_121a).
 *
 * Clean-room MIT implementation providing:
 *   1. Fast standalone B16-RHT activation transforms (FP32, BF16, FP16->FP32)
 *      matching moe_int3_rht_sign(col, rht_seed) + normalized 16-pt FWHT bit-for-bit.
 *   2. Ultra-high-BW SM121 256-bit LDG.256 NVFP4 Decode GEMV/GEMM (T = 1..32)
 *      for row-major UE4M3 block-16 scales across all 6 Qwen4 dense shapes,
 *      100% CUDA-Graph capture safe, zero spills, zero libcuda.so.
 *   3. Optional fused shared_gate + shared_up + SwiGLU -> B16-RHT16 decode kernel.
 *   4. Fused B16-RHT -> 1-Term NVFP4 Prefill Activation Quantizers (BF16 & FP32)
 *      producing exact sparkles::sm121::nvfp4_prefill::QuantizedAct1TermView
 *      directly consumable by launch_nvfp4_dense_prefill_1term (OMMA.SF.16864).
 *   5. Load-time row-major UE4M3 scale layout helpers (Swizzled128x4 & W_sf_T).
 */

#include "sidecar_format.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace qwen4 {

/* ============================================================================
 * 0. Per-Layer x Per-Family Pareto 1-Term DENSEW4R1 Prefill Policy (Sprint 38C)
 *    Zero-overhead 64-bit layer bitmask per DenseRhtProjKind (1..12).
 *    Overridable via SPARKLES_DENSE_RHT_PREFILL_POLICY (e.g.
 *      "gdn_qkv=2-38,gdn_z=2-38,gdn_out=18-36!22,qsa_q=15-35,qsa_o=23-35"
 *      or exact hex masks "gdn_out=0x0000001ffffc0000", or "pareto"/"legacy").
 * ============================================================================ */

struct DenseRhtPrefillLayerPolicy {
    uint64_t layer_mask[13] = {}; /* index 1..12 = DenseRhtProjKind; bit il = layer il */
    bool     explicit_policy = false;

    inline void clear_all() {
        for (uint32_t pk = 0u; pk < 13u; ++pk) layer_mask[pk] = 0ull;
    }

    inline bool enabled(uint32_t il, uint32_t proj_kind) const {
        return (il < 64u) && (proj_kind >= 1u) && (proj_kind <= 12u) &&
               ((layer_mask[proj_kind] & (1ull << il)) != 0ull);
    }

    inline bool enabled(uint32_t il, DenseRhtProjKind kind) const {
        return enabled(il, static_cast<uint32_t>(kind));
    }

    inline uint32_t active_proj_mask() const {
        uint32_t m = 0u;
        for (uint32_t pk = 1u; pk <= 12u; ++pk) {
            if (layer_mask[pk] != 0ull) m |= (1u << (pk - 1u));
        }
        return m;
    }

    inline void set_layer(uint32_t proj_kind, uint32_t il) {
        if (proj_kind >= 1u && proj_kind <= 12u && il < 64u) {
            layer_mask[proj_kind] |= (1ull << il);
        }
    }

    inline void clear_layer(uint32_t proj_kind, uint32_t il) {
        if (proj_kind >= 1u && proj_kind <= 12u && il < 64u) {
            layer_mask[proj_kind] &= ~(1ull << il);
        }
    }

    inline void set_range(uint32_t proj_kind, uint32_t lo_inc, uint32_t hi_inc) {
        if (proj_kind < 1u || proj_kind > 12u || lo_inc > hi_inc) return;
        const uint32_t hi = (hi_inc < 63u) ? hi_inc : 63u;
        for (uint32_t il = lo_inc; il <= hi; ++il) {
            layer_mask[proj_kind] |= (1ull << il);
        }
    }

    inline void clear_range(uint32_t proj_kind, uint32_t lo_inc, uint32_t hi_inc) {
        if (proj_kind < 1u || proj_kind > 12u || lo_inc > hi_inc) return;
        const uint32_t hi = (hi_inc < 63u) ? hi_inc : 63u;
        for (uint32_t il = lo_inc; il <= hi; ++il) {
            layer_mask[proj_kind] &= ~(1ull << il);
        }
    }

    inline uint32_t count_layers(uint32_t proj_kind, uint32_t num_layers = 40u) const {
        if (proj_kind < 1u || proj_kind > 12u) return 0u;
        const uint64_t valid = (num_layers >= 64u) ? ~0ull : ((1ull << num_layers) - 1ull);
        uint64_t m = layer_mask[proj_kind] & valid;
        uint32_t c = 0u;
        while (m) { m &= (m - 1ull); ++c; }
        return c;
    }

    inline uint32_t count_total_entries(uint32_t num_layers = 40u) const {
        uint32_t tot = 0u;
        for (uint32_t pk = 1u; pk <= 12u; ++pk) tot += count_layers(pk, num_layers);
        return tot;
    }
};

/* Legacy Sprint 33E default: gdn_qkv + gdn_z on L10..L38 (0x003). */
inline DenseRhtPrefillLayerPolicy dense_rht_legacy_prefill_policy() {
    DenseRhtPrefillLayerPolicy p{};
    p.set_range(static_cast<uint32_t>(DENSE_RHT_GDN_QKV), 10u, 38u);
    p.set_range(static_cast<uint32_t>(DENSE_RHT_GDN_Z),   10u, 38u);
    return p;
}

/* Sprint 41A certified Pareto Tier-1 policy on v3.18.0 (5-rep 32K NLL mean=0.618818, max=0.619716 [5/5 <= 0.6198],
 * std=0.000854, Short=1.327019 <= 1.3282; +225 tok/s @ 8K, +67 @ 32K, +63 @ 64K, +83 @ 128K, +2 @ 256K):
 *   - gdn_qkv: L10..L38 (22 GDN layers; preserves stem L2..L9 in 2-term to prevent 32K recurrence drift)
 *   - gdn_z  : L10..L38 (22 GDN layers; shares rotated 1-term activation with gdn_qkv)
 *   - qsa_q  : L19..L31 (4 trunk QSA layers: L19,23,27,31; excludes sensitive L3,7,11,15,35,39)
 * Total: 48 DENSEW4R1 prefill tables (+4 over v3.18.0's 44 tables), strict 5/5 NLL & prefill win! */
inline DenseRhtPrefillLayerPolicy dense_rht_default_pareto_policy() {
    DenseRhtPrefillLayerPolicy p{};
    p.set_range(static_cast<uint32_t>(DENSE_RHT_GDN_QKV), 10u, 38u);
    p.set_range(static_cast<uint32_t>(DENSE_RHT_GDN_Z),   10u, 38u);
    p.set_range(static_cast<uint32_t>(DENSE_RHT_QSA_Q),   19u, 31u);
    p.explicit_policy = true;
    return p;
}

/* Sprint 38C opt-in 61-table stem-expanded policy ("pareto_61"): adds gdn_qkv/z L2..L9 (-2C @ 83C, +259 tok/s @ 32K). */
inline DenseRhtPrefillLayerPolicy dense_rht_pareto61_policy() {
    DenseRhtPrefillLayerPolicy p{};
    p.set_range(static_cast<uint32_t>(DENSE_RHT_GDN_QKV), 2u, 38u);
    p.set_range(static_cast<uint32_t>(DENSE_RHT_GDN_Z),   2u, 38u);
    p.set_range(static_cast<uint32_t>(DENSE_RHT_QSA_Q),  15u, 31u);
    p.explicit_policy = true;
    return p;
}

/* Sprint 38C Pareto Tier-2 aggressive Tok/Joule policy ("pareto_hi"):
 * Adds gdn_out L18..L34 (13 GDN layers, excluding sensitive L2..17 stem & L36..38 tail) -> 74 tables (+68%). */
inline DenseRhtPrefillLayerPolicy dense_rht_aggressive_pareto_policy() {
    DenseRhtPrefillLayerPolicy p = dense_rht_pareto61_policy();
    p.set_range(static_cast<uint32_t>(DENSE_RHT_GDN_OUT), 18u, 34u);
    p.explicit_policy = true;
    return p;
}

inline uint32_t dense_rht_proj_name_to_mask(const char* name, size_t len) {
    auto eq = [&](const char* s) -> bool {
        return std::strlen(s) == len && std::strncmp(name, s, len) == 0;
    };
    if (eq("gdn_qkv"))      return (1u << 0);
    if (eq("gdn_z"))        return (1u << 1);
    if (eq("gdn_out"))      return (1u << 2);
    if (eq("qsa_q"))        return (1u << 3);
    if (eq("qsa_o"))        return (1u << 4);
    if (eq("sh_gate"))      return (1u << 5);
    if (eq("sh_up"))        return (1u << 6);
    if (eq("sh_down"))      return (1u << 7);
    if (eq("hc_attn_down")) return (1u << 8);
    if (eq("hc_attn_up"))   return (1u << 9);
    if (eq("hc_mlp_down"))  return (1u << 10);
    if (eq("hc_mlp_up"))    return (1u << 11);
    if (eq("gdn"))          return 0x003u;
    if (eq("gdn_all"))      return 0x007u;
    if (eq("qsa"))          return 0x018u;
    if (eq("sh_gu"))        return 0x060u;
    if (eq("sh"))           return 0x0E0u;
    if (eq("hc"))           return 0xF00u;
    if (eq("all"))          return 0xFFFu;
    return 0u;
}

inline bool dense_rht_parse_layer_expr(const char* expr, size_t len, uint64_t& out_mask) {
    while (len > 0u && std::isspace(static_cast<unsigned char>(*expr))) { ++expr; --len; }
    while (len > 0u && std::isspace(static_cast<unsigned char>(expr[len - 1u]))) { --len; }
    if (len == 0u) return false;
    if ((len == 3u && std::strncmp(expr, "off", 3) == 0) ||
        (len == 4u && std::strncmp(expr, "none", 4) == 0) ||
        (len == 1u && expr[0] == '0')) {
        out_mask = 0ull;
        return true;
    }
    if (len > 2u && expr[0] == '0' && (expr[1] == 'x' || expr[1] == 'X')) {
        char buf[32];
        if (len >= sizeof(buf)) return false;
        std::memcpy(buf, expr, len);
        buf[len] = '\0';
        char* end = nullptr;
        const unsigned long long v = std::strtoull(buf, &end, 16);
        if (end == buf || *end != '\0') return false;
        out_mask = static_cast<uint64_t>(v);
        return true;
    }
    /* Parse sequence of tokens separated by '+' or '!' (e.g. "2-38!10!14-16+39"). */
    uint64_t mask = 0ull;
    size_t i = 0u;
    while (i < len) {
        bool exclude = false;
        if (expr[i] == '+') { ++i; }
        else if (expr[i] == '!' || expr[i] == '~') { exclude = true; ++i; }
        if (i >= len || !std::isdigit(static_cast<unsigned char>(expr[i]))) return false;
        uint32_t a = 0u;
        while (i < len && std::isdigit(static_cast<unsigned char>(expr[i]))) {
            a = a * 10u + static_cast<uint32_t>(expr[i] - '0');
            ++i;
        }
        uint32_t b = a;
        if (i < len && (expr[i] == '-' || expr[i] == ':' ||
                        (expr[i] == '.' && (i + 1u) < len && expr[i + 1u] == '.'))) {
            i += (expr[i] == '.') ? 2u : 1u;
            if (i >= len || !std::isdigit(static_cast<unsigned char>(expr[i]))) return false;
            b = 0u;
            while (i < len && std::isdigit(static_cast<unsigned char>(expr[i]))) {
                b = b * 10u + static_cast<uint32_t>(expr[i] - '0');
                ++i;
            }
        }
        if (a > b || a >= 64u) return false;
        const uint32_t hi = (b < 63u) ? b : 63u;
        for (uint32_t il = a; il <= hi; ++il) {
            if (exclude) mask &= ~(1ull << il);
            else         mask |=  (1ull << il);
        }
        if (i < len && expr[i] == ';') ++i;
    }
    out_mask = mask;
    return true;
}

inline bool dense_rht_parse_prefill_policy(const char* spec, DenseRhtPrefillLayerPolicy& out) {
    if (!spec || spec[0] == '\0') return false;
    while (*spec && std::isspace(static_cast<unsigned char>(*spec))) ++spec;
    if (std::strcmp(spec, "pareto") == 0 || std::strcmp(spec, "default") == 0) {
        out = dense_rht_default_pareto_policy();
        return true;
    }
    if (std::strcmp(spec, "pareto_61") == 0) {
        out = dense_rht_pareto61_policy();
        return true;
    }
    if (std::strcmp(spec, "pareto_hi") == 0) {
        out = dense_rht_aggressive_pareto_policy();
        return true;
    }
    if (std::strcmp(spec, "legacy") == 0) {
        out = dense_rht_legacy_prefill_policy();
        out.explicit_policy = true;
        return true;
    }
    if (std::strcmp(spec, "off") == 0 || std::strcmp(spec, "none") == 0 || std::strcmp(spec, "0") == 0) {
        out.clear_all();
        out.explicit_policy = true;
        return true;
    }
    DenseRhtPrefillLayerPolicy tmp{};
    tmp.explicit_policy = true;
    const char* p = spec;
    bool any = false;
    while (*p) {
        while (*p && (std::isspace(static_cast<unsigned char>(*p)) || *p == ',')) ++p;
        if (!*p) break;
        const char* comma = std::strchr(p, ',');
        const char* end = comma ? comma : (p + std::strlen(p));
        const char* eq = nullptr;
        for (const char* q = p; q < end; ++q) {
            if (*q == '=' || *q == ':') { eq = q; break; }
        }
        if (!eq) return false;
        const char* kstart = p;
        size_t klen = static_cast<size_t>(eq - p);
        while (klen > 0u && std::isspace(static_cast<unsigned char>(kstart[klen - 1u]))) --klen;
        const uint32_t pmask = dense_rht_proj_name_to_mask(kstart, klen);
        if (pmask == 0u) return false;
        uint64_t lmask = 0ull;
        if (!dense_rht_parse_layer_expr(eq + 1, static_cast<size_t>(end - (eq + 1)), lmask)) return false;
        for (uint32_t pk = 1u; pk <= 12u; ++pk) {
            if ((pmask & (1u << (pk - 1u))) != 0u) tmp.layer_mask[pk] = lmask;
        }
        any = true;
        p = comma ? (comma + 1) : end;
    }
    if (!any) return false;
    out = tmp;
    return true;
}

inline DenseRhtPrefillLayerPolicy dense_rht_policy_from_legacy(
    uint32_t        prefill_mask,
    const uint32_t* min_layer_kind, /* array[13] */
    uint32_t        max_layer,
    uint32_t        num_layers = 40u)
{
    DenseRhtPrefillLayerPolicy p{};
    const uint32_t hi_cap = (num_layers > 0u) ? ((max_layer < num_layers - 1u) ? max_layer : (num_layers - 1u)) : 0u;
    for (uint32_t pk = 1u; pk <= 12u; ++pk) {
        if ((prefill_mask & (1u << (pk - 1u))) == 0u) continue;
        const uint32_t lo = min_layer_kind ? min_layer_kind[pk] : 0u;
        if (lo <= hi_cap) p.set_range(pk, lo, hi_cap);
    }
    return p;
}

/* Resolve active prefill policy:
 *   1. SPARKLES_DENSE_RHT_PREFILL_POLICY env var (if set & valid)
 *   2. Legacy SPARKLES_DENSE_RHT_PREFILL_{MASK,MIN_*,MAX_LAYER} (if has_legacy_env)
 *   3. use_pareto_default ? dense_rht_default_pareto_policy() : legacy_policy */
inline DenseRhtPrefillLayerPolicy dense_rht_resolve_prefill_policy(
    uint32_t        legacy_mask,
    const uint32_t* legacy_min_layer_kind,
    uint32_t        legacy_max_layer,
    bool            has_legacy_env,
    bool            use_pareto_default = true,
    uint32_t        num_layers = 40u)
{
    if (const char* spec = std::getenv("SPARKLES_DENSE_RHT_PREFILL_POLICY"); spec && spec[0] != '\0') {
        DenseRhtPrefillLayerPolicy parsed{};
        if (dense_rht_parse_prefill_policy(spec, parsed)) return parsed;
    }
    if (!has_legacy_env && use_pareto_default) {
        return dense_rht_default_pareto_policy();
    }
    return dense_rht_policy_from_legacy(legacy_mask, legacy_min_layer_kind, legacy_max_layer, num_layers);
}

inline void dense_rht_format_policy_summary(
    const DenseRhtPrefillLayerPolicy& p, char* buf, size_t buf_sz, uint32_t num_layers = 40u)
{
    static constexpr const char* kNames[13] = {
        "", "gdn_qkv", "gdn_z", "gdn_out", "qsa_q", "qsa_o",
        "sh_gate", "sh_up", "sh_down", "hc_ad", "hc_au", "hc_md", "hc_mu"
    };
    if (!buf || buf_sz == 0u) return;
    size_t pos = 0u;
    buf[0] = '\0';
    for (uint32_t pk = 1u; pk <= 12u; ++pk) {
        const uint32_t c = p.count_layers(pk, num_layers);
        if (c == 0u) continue;
        const int n = std::snprintf(buf + pos, (pos < buf_sz) ? (buf_sz - pos) : 0u,
                                    "%s%s=%u", (pos > 0u) ? "," : "", kNames[pk], c);
        if (n > 0) pos += static_cast<size_t>(n);
        if (pos >= buf_sz) break;
    }
    if (pos == 0u) std::snprintf(buf, buf_sz, "off");
}

/* ============================================================================
 * 1. Fast Standalone B16-RHT Activation Rotation (T = 1..32 & arbitrary rows)
 *    Exact orthogonal transform: y = (1/4) * H_16 * diag(sign(k, seed)) * x.
 *    Safe for both out-of-place and in-place (d_out == d_in) operation.
 * ============================================================================ */

bool launch_rht16_f32_to_f32_rows(
    float*       d_out,
    const float* d_in,
    uint32_t     rows,
    uint32_t     K,
    uint32_t     rht_seed,
    cudaStream_t stream);

bool launch_rht16_bf16_to_bf16_rows(
    __nv_bfloat16*       d_out,
    const __nv_bfloat16* d_in,
    uint32_t             rows,
    uint32_t             K,
    uint32_t             rht_seed,
    cudaStream_t         stream);

bool launch_rht16_f16_to_f32_rows(
    float*        d_out,
    const __half* d_in,
    uint32_t      rows,
    uint32_t      K,
    uint32_t      rht_seed,
    cudaStream_t  stream);

/* ============================================================================
 * 2. High-Throughput SM121 Row-Major-Scale NVFP4 Decode GEMV/GEMM (T = 1..32)
 *    Computes d_out[T, N] (FP32) = d_x[T, K] @ (W[N, K])^T * global_scale
 *    where W is packed adjacent-nibble E2M1 [N, K/2] with row-major UE4M3
 *    block-16 scales [N, K/16].
 *    - d_splitk_part / d_splitk_flags are optional (same scratch sizing as
 *      eng->d_splitk_part [>= 32*16384 floats] & eng->d_splitk_flags [>= 128 u32]).
 *    - Self-clearing flags; 100% CUDA-Graph capture safe.
 * ============================================================================ */

bool launch_dense_nvfp4_decode_tc(
    float*         d_out,
    const uint8_t* w_data,
    const uint8_t* w_scale,
    float          global_scale,
    const float*   d_x,
    float*         d_splitk_part,
    uint32_t*      d_splitk_flags,
    uint32_t       T,
    uint32_t       N,
    uint32_t       K,
    cudaStream_t   stream);

/* Convenience overload taking DenseRhtWeightPtrs directly. */
inline bool launch_dense_nvfp4_decode_tc(
    float*                    d_out,
    const DenseRhtWeightPtrs& w,
    const float*              d_x,
    float*                    d_splitk_part,
    uint32_t*                 d_splitk_flags,
    uint32_t                  T,
    cudaStream_t              stream)
{
    if (!w.ready) return false;
    return launch_dense_nvfp4_decode_tc(
        d_out, w.w_data, w.w_scale, w.global_scale,
        d_x, d_splitk_part, d_splitk_flags, T, w.N, w.K, stream);
}

/* Fused Shared Expert Gate + Up + SwiGLU -> B16-RHT16 Decode (T = 1..32):
 *   d_mid_rot[T, N] = RHT16(silu(d_x_rot @ W_gate^T) * (d_x_rot @ W_up^T))
 * Eliminates 2 kernel launches + 2 intermediate DRAM round-trips for shared_mlp
 * (N = 512, K = 2048). Self-clearing Split-K, 100% CUDA-Graph safe. */
bool launch_dense_nvfp4_shared_gu_swiglu_rht16(
    float*         d_mid_rot,
    const uint8_t* w_gate_data,
    const uint8_t* w_gate_scale,
    float          gate_global_scale,
    const uint8_t* w_up_data,
    const uint8_t* w_up_scale,
    float          up_global_scale,
    const float*   d_x_rot,
    float*         d_splitk_part,
    uint32_t*      d_splitk_flags,
    uint32_t       T,
    uint32_t       N,
    uint32_t       K,
    uint32_t       rht_seed,
    cudaStream_t   stream);

/* ============================================================================
 * 3. Fused B16-RHT -> 1-Term NVFP4 Prefill Activation Quantizers (M = 1..4096+)
 *    Produces exact sparkles::sm121::nvfp4_prefill::QuantizedAct1TermView:
 *      - x_q_hi    : [M, K/2] packed E2M1 primary term (16B/256B aligned)
 *      - x_sf_1t_T : [K/128, M] transposed uint2 {hi0..3, hi4..7} (dense TMA)
 *      - x_scale2  : [M] per-token FP32 dynamic scale = tok_amax / (448 * 6)
 *      - x_sf_1t_rm: optional [M, K/128] row-major uint2
 *    Requires K % 128 == 0.
 * ============================================================================ */

bool launch_rht16_bf16_to_nvfp4_1term(
    const __nv_bfloat16* d_X,
    uint8_t*             x_q_hi,
    uint2*               x_sf_1t_T,
    float*               x_scale2,
    uint32_t             M,
    uint32_t             K,
    uint32_t             rht_seed,
    cudaStream_t         stream,
    uint2*               x_sf_1t_rm = nullptr);

bool launch_rht16_f32_to_nvfp4_1term(
    const float* d_X,
    uint8_t*     x_q_hi,
    uint2*       x_sf_1t_T,
    float*       x_scale2,
    uint32_t     M,
    uint32_t     K,
    uint32_t     rht_seed,
    cudaStream_t stream,
    uint2*       x_sf_1t_rm = nullptr);

/* Fused 1-pass FP16 -> B16-RHT -> 1-Term NVFP4 Prefill Activation Quantizer (QSA o_proj: K=4096).
 * Eliminates FP16->BF16 DRAM bounce; produces exact QuantizedAct1TermView. Requires K % 128 == 0. */
bool launch_rht16_f16_to_nvfp4_1term(
    const __half* d_X,
    uint8_t*      x_q_hi,
    uint2*        x_sf_1t_T,
    float*        x_scale2,
    uint32_t      M,
    uint32_t      K,
    uint32_t      rht_seed,
    cudaStream_t  stream,
    uint2*        x_sf_1t_rm = nullptr);

/* Fused 1-pass GDN Out-RMSNorm + Z-Gate + B16-RHT -> 1-Term NVFP4 Quantizer (Hv=32, Dl=128 -> K=4096)
 * for L2-resident 256-token strips (zero BF16 bounce, zero x_q_lo, half SF traffic, L2 discard). */
bool launch_gdn_out_norm_gate_rht16_nvfp4_1term_strip(
    bool          z_is_bf16,
    uint8_t*      x_q_hi,
    uint2*        x_sf_1t_T,
    float*        x_scale2,
    uint32_t      M_total,
    const __half* lin_o_strip,
    const void*   z_raw,
    const float*  z_w_scales,
    const float*  z_x_scales,
    const float*  norm_w,
    uint32_t      dst_t0,
    uint32_t      st_T,
    float         eps,
    uint32_t      rht_seed,
    cudaStream_t  stream);

/* Fused 1-pass GDN Out-RMSNorm + Z-Gate + B16-RHT -> 1-Term NVFP4 Quantizer for full-chunk lin_o. */
bool launch_gdn_out_norm_gate_rht16_nvfp4_1term(
    bool         z_is_bf16,
    bool         o_is_f16,
    uint8_t*     x_q_hi,
    uint2*       x_sf_1t_T,
    float*       x_scale2,
    uint32_t     M_total,
    const void*  lin_o,
    const void*  z_raw,
    const float* z_w_scales,
    const float* z_x_scales,
    const float* norm_w,
    uint32_t     T,
    float        eps,
    uint32_t     rht_seed,
    cudaStream_t stream);

/* Fused 1-pass BF16 SwiGLU(gate, up) + B16-RHT -> 1-Term NVFP4 Quantizer (shared_down: K=512).
 * Discards dead L2 lines of d_gate_bf16 & d_up_bf16. Requires K % 128 == 0. */
bool launch_swiglu_rht16_nvfp4_1term_bf16(
    const __nv_bfloat16* d_gate_bf16,
    const __nv_bfloat16* d_up_bf16,
    uint8_t*             x_q_hi,
    uint2*               x_sf_1t_T,
    float*               x_scale2,
    uint32_t             M,
    uint32_t             K,
    uint32_t             rht_seed,
    cudaStream_t         stream,
    bool                 discard_inputs_l2 = true);

/* ============================================================================
 * 4. Load-Time Scale Conversion & 1-Term OMMA.SF Dense Prefill Wrappers
 * ============================================================================ */

/* Convert row-major UE4M3 block-16 scales [N, K/16] -> Q4GB10 / cuBLASLt
 * Swizzled128x4 layout [align(N, 128), align(K, 64)/16]. */
bool launch_swizzle_nvfp4_scales_rm_to_128x4(
    const uint8_t* d_rm_scales,
    uint8_t*       d_swizzled_scales,
    uint32_t       N,
    uint32_t       K,
    cudaStream_t   stream);

/* Pre-transpose row-major UE4M3 block-16 scales [N, K/16] -> coalesced
 * W_sf_T [K/128, N] (uint2) directly consumable as pretransposed_wsf_T by
 * sparkles::sm121::nvfp4_prefill::launch_nvfp4_dense_prefill_1term. */
bool launch_transpose_nvfp4_scales_rm_to_wsf_T(
    const uint8_t* d_rm_scales,
    uint2*         d_wsf_T,
    uint32_t       N,
    uint32_t       K,
    cudaStream_t   stream);

/* Exact byte requirement for W_sf_T [K/128, N] (uint2). */
size_t dense_rht_nvfp4_wsf_T_bytes(uint32_t N, uint32_t K);

/* Non-template wrapper around sm121_nvfp4_prefill::launch_nvfp4_dense_prefill_1term
 * consuming pre-quantized rotated 1-term activation + DENSEW4R1 weights (row-major
 * scales or pre-transposed w_sf_T). Outputs BF16 d_Y_bf16 [M, N]. */
bool launch_dense_rht_nvfp4_prefill_1term_prequant(
    const uint8_t* d_x_q_hi,
    const uint2*   d_x_sf_1t_T,
    const float*   d_x_scale2,
    const uint8_t* d_w_data,
    const uint8_t* d_w_scale_rm,
    const uint2*   d_pretransposed_wsf_T,
    float          global_scale,
    __nv_bfloat16* d_Y_bf16,
    uint32_t       M,
    uint32_t       N,
    uint32_t       K,
    uint2*         d_wsf_T_scratch,
    uint32_t*      d_bm_done,
    bool           discard_x_l2,
    uint32_t       force_bn,
    cudaStream_t   stream);

/* Explicit kernel-selection mode for Sprint 38C / 42B A/B benchmarking & verification:
 *   AUTO     : production shape-optimal dispatch (w4_3s / bn256_3s / 16w / core)
 *   CORE     : sm121_nvfp4_prefill.cuh k_nvfp4_dense_omma_tma_1term (2-stage)
 *   K16W     : 16-warp/SM BN=128 3-stage TMA STG.256 (direction-aware L2)
 *   BN256_3S : 8-warp/SM BN=256 3-stage TMA STG.256 (direction-aware L2)
 *   W4_3S    : Sprint 42B 4-warp/CTA x 2-CTA/SM BN=128 3-stage TMA + 2D snake swizzle + STG.256 */
enum class DenseRht1TermGemmMode : uint32_t {
    AUTO     = 0u,
    CORE     = 1u,
    K16W     = 2u,
    BN256_3S = 3u,
    W4_3S    = 4u,
};

bool launch_dense_rht_nvfp4_prefill_1term_prequant_mode(
    const uint8_t*       d_x_q_hi,
    const uint2*         d_x_sf_1t_T,
    const float*         d_x_scale2,
    const uint8_t*       d_w_data,
    const uint8_t*       d_w_scale_rm,
    const uint2*         d_pretransposed_wsf_T,
    float                global_scale,
    __nv_bfloat16*       d_Y_bf16,
    uint32_t             M,
    uint32_t             N,
    uint32_t             K,
    uint2*               d_wsf_T_scratch,
    uint32_t*            d_bm_done,
    bool                 discard_x_l2,
    uint32_t             force_bn,
    DenseRht1TermGemmMode mode,
    cudaStream_t         stream);

/* Optional legacy/tiled A/B hooks for Sprint 38C quantizer verification & benchmarking. */
bool launch_rht16_bf16_to_nvfp4_1term_ex(
    const __nv_bfloat16* d_X,
    uint8_t*             x_q_hi,
    uint2*               x_sf_1t_T,
    float*               x_scale2,
    uint32_t             M,
    uint32_t             K,
    uint32_t             rht_seed,
    float                clip_ratio,
    bool                 use_tiled,
    cudaStream_t         stream,
    uint2*               x_sf_1t_rm = nullptr);

bool launch_rht16_f16_to_nvfp4_1term_ex(
    const __half* d_X,
    uint8_t*      x_q_hi,
    uint2*        x_sf_1t_T,
    float*        x_scale2,
    uint32_t      M,
    uint32_t      K,
    uint32_t      rht_seed,
    float         clip_ratio,
    bool          use_tiled,
    cudaStream_t  stream,
    uint2*        x_sf_1t_rm = nullptr);

bool launch_gdn_out_norm_gate_rht16_nvfp4_1term_ex(
    bool         z_is_bf16,
    bool         o_is_f16,
    bool         is_strip,
    uint8_t*     x_q_hi,
    uint2*       x_sf_1t_T,
    float*       x_scale2,
    uint32_t     M_total,
    const void*  lin_o,
    const void*  z_raw,
    const float* z_w_scales,
    const float* z_x_scales,
    const float* norm_w,
    uint32_t     dst_t0,
    uint32_t     st_T,
    float        eps,
    uint32_t     rht_seed,
    float        clip_ratio,
    bool         use_tiled,
    cudaStream_t stream);

bool launch_swiglu_rht16_nvfp4_1term_bf16_ex(
    const __nv_bfloat16* d_gate_bf16,
    const __nv_bfloat16* d_up_bf16,
    uint8_t*             x_q_hi,
    uint2*               x_sf_1t_T,
    float*               x_scale2,
    uint32_t             M,
    uint32_t             K,
    uint32_t             rht_seed,
    float                clip_ratio,
    bool                 discard_inputs_l2,
    bool                 use_tiled,
    cudaStream_t         stream);

} /* namespace qwen4 */
