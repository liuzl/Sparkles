/*
 * SM121 Tensor Core Prefill Kernels for Mistral 5 (Nano & Flash — NemotronShortcut):
 *   1. cuBLASLt Tensor Core Dense Prefill (BF16 direct + vectorized MXFP8/FP8/FP4 -> BF16 staging)
 *      with bounded lazy workspace/staging allocation and leak-free teardown (0 bytes leaked).
 *   2. Zero-Host-Sync Token-Grouped SM121 HMMA.16816 (mma.sync.aligned.m16n8k16) MXFP4 MoE Prefill:
 *      - Single-CTA GPU histogram + prefix sum + tile builder + token/weight scatter
 *      - Up-proj (`W_up [inter, latent]`): reads each active expert's MXFP4 weights ONCE per tile,
 *        bank-conflict-free swizzled SMEM activation staging, fused Clamped Squared-ReLU + routing weight
 *      - Down-proj (`W_down [latent, inter]`): reads each active expert's MXFP4 weights ONCE per tile,
 *        BF16-rounded partial atomicAdd into FP32 `acc_scratch` -> vectorized FP32 -> BF16 cast
 */

#include "m5_common.cuh"
#include "m5_kernels.h"

#include <cuda.h>
#include <cudaTypedefs.h>
#include <cublasLt.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <type_traits>
#include <unordered_map>

namespace sparkles {
namespace m5 {
namespace {

/* Local SM121 PDL toggle (env SPARKLES_M5_PDL != 0, default enabled). */
inline bool m5_prefill_pdl_enabled() {
    static const bool enabled = []() -> bool {
        const char* env = std::getenv("SPARKLES_M5_PDL");
        if (!env || env[0] == '\0') return true;
        return std::strcmp(env, "0") != 0 && std::strcmp(env, "false") != 0 &&
               std::strcmp(env, "FALSE") != 0 && std::strcmp(env, "off") != 0;
    }();
    return enabled;
}

/* Wave 22A toggles (SNKX/WSF opt-in after GB10 ablation; BM256-3S, BN128-16W, and L2-hot MoE bands default ON). */
inline bool m5_dense_snkx_enabled() {
    static const bool enabled = []() -> bool {
        const char* env = std::getenv("SPARKLES_M5_DENSE_SNKX");
        if (!env || env[0] == '\0') return false;
        return std::strcmp(env, "0") != 0 && std::strcmp(env, "false") != 0 &&
               std::strcmp(env, "FALSE") != 0 && std::strcmp(env, "off") != 0;
    }();
    return enabled;
}

inline bool m5_cache_wsf_enabled() {
    static const bool enabled = []() -> bool {
        const char* env = std::getenv("SPARKLES_M5_CACHE_WSF");
        if (!env || env[0] == '\0') return false;
        return std::strcmp(env, "0") != 0 && std::strcmp(env, "false") != 0 &&
               std::strcmp(env, "FALSE") != 0 && std::strcmp(env, "off") != 0;
    }();
    return enabled;
}

inline bool m5_nvfp4_1t_bm256_enabled() {
    static const bool enabled = []() -> bool {
        const char* env = std::getenv("SPARKLES_M5_NVFP4_1T_BM256");
        if (!env || env[0] == '\0') return false;
        return std::strcmp(env, "0") != 0 && std::strcmp(env, "false") != 0 &&
               std::strcmp(env, "FALSE") != 0 && std::strcmp(env, "off") != 0;
    }();
    return enabled;
}

inline bool m5_moe_down_bn128_enabled() {
    static const bool enabled = []() -> bool {
        const char* env = std::getenv("SPARKLES_M5_MOE_DOWN_BN128");
        if (!env || env[0] == '\0') return true;
        return std::strcmp(env, "0") != 0 && std::strcmp(env, "false") != 0 &&
               std::strcmp(env, "FALSE") != 0 && std::strcmp(env, "off") != 0;
    }();
    return enabled;
}

/* L2-hot banded Up->Down ping-pong count (keeps ~8-10 MiB mid_1t_bytes inside 24 MiB L2 so
 * down reads 100% from L2 + l2_discard_128b prevents DRAM writeback!). Set =1 for unbanded A/B. */
inline uint32_t m5_moe_bands_count(uint32_t T) {
    (void)T;
    static const int env_bands = []() -> int {
        const char* env = std::getenv("SPARKLES_M5_MOE_BANDS");
        if (!env || env[0] == '\0') return 1;
        return std::atoi(env);
    }();
    return (env_bands > 1) ? (uint32_t)env_bands : 1u;
}

/* Wave 20B toggle for fused LayerNorm + MXFP8 quantization -> TMA GEMM (default enabled). */
inline bool m5_fused_ln_mxfp8_enabled() {
    static const bool enabled = []() -> bool {
        const char* env = std::getenv("SPARKLES_M5_FUSED_LN_MXFP8");
        if (!env || env[0] == '\0') return true;
        return std::strcmp(env, "0") != 0 && std::strcmp(env, "false") != 0 &&
               std::strcmp(env, "FALSE") != 0 && std::strcmp(env, "off") != 0;
    }();
    return enabled;
}

/* 1-term OMMA.SF.16864 prefill mode bitmask:
 *   bit 0 (1): 1-term MXFP4 routed MoE up-proj
 *   bit 1 (2): 1-term NVFP4 dense prefill (L0..L42: gdp_in, shared_up/down, mlp_up/down;
 *              keeps gdp_out, L43, attention/router/lm_head on 2-term/MXFP8)
 *   SPARKLES_M5_PREFILL_1TERM:
 *     0 / off / false : 2-term MoE + 2-term NVFP4 dense (canonical reference)
 *     1 / moe         : 1-term MXFP4 MoE only (NVFP4 dense stays 2-term)
 *     2 / dense / on  : 1-term NVFP4 dense (default; meets <= +0.012 short & 32K Delta-NLL gate)
 *     3 / all / both  : 1-term MXFP4 MoE + 1-term NVFP4 dense (max throughput, opt-in)
 *   Optional overrides:
 *     SPARKLES_M5_PREFILL_1TERM_DENSE=0|1 toggles NVFP4 dense 1-term bit independently.
 *     SPARKLES_M5_PREFILL_1TERM_MOE=0|1   toggles MXFP4 MoE 1-term bit independently. */
inline int m5_prefill_1term_mode() {
    static const int mode = []() -> int {
        int m = 2; /* default: NVFP4 dense 1-term (bit 1); MXFP4 MoE stays 2-term (bit 0 = 0) */
        if (const char* env = std::getenv("SPARKLES_M5_PREFILL_1TERM")) {
            if (env[0] != '\0') {
                if (std::strcmp(env, "0") == 0 || std::strcmp(env, "false") == 0 ||
                    std::strcmp(env, "FALSE") == 0 || std::strcmp(env, "off") == 0) {
                    m = 0;
                } else if (std::strcmp(env, "1") == 0 || std::strcmp(env, "moe") == 0 ||
                           std::strcmp(env, "MOE") == 0) {
                    m = 1;
                } else if (std::strcmp(env, "3") == 0 || std::strcmp(env, "all") == 0 ||
                           std::strcmp(env, "ALL") == 0 || std::strcmp(env, "both") == 0) {
                    m = 3;
                } else {
                    m = 2;
                }
            }
        }
        if (const char* denv = std::getenv("SPARKLES_M5_PREFILL_1TERM_DENSE")) {
            if (denv[0] != '\0') {
                const bool d_on = std::strcmp(denv, "0") != 0 && std::strcmp(denv, "false") != 0 &&
                                  std::strcmp(denv, "FALSE") != 0 && std::strcmp(denv, "off") != 0;
                if (d_on) m |= 2; else m &= ~2;
            }
        }
        if (const char* menv = std::getenv("SPARKLES_M5_PREFILL_1TERM_MOE")) {
            if (menv[0] != '\0') {
                const bool m_on = std::strcmp(menv, "0") != 0 && std::strcmp(menv, "false") != 0 &&
                                  std::strcmp(menv, "FALSE") != 0 && std::strcmp(menv, "off") != 0;
                if (m_on) m |= 1; else m &= ~1;
            }
        }
        return m;
    }();
    return mode;
}

inline bool m5_prefill_1term_moe_enabled() {
    return (m5_prefill_1term_mode() & 1) != 0;
}

inline bool m5_prefill_1term_dense_enabled() {
    return (m5_prefill_1term_mode() & 2) != 0;
}

/* Wave 19.1: Minimum prefill chunk token count T to engage 1-term NVFP4 dense OMMA.SF.
 * Default 1024 keeps short prompts (<= 1023t: fidelity short corpus, single-turn chat,
 * C1..C8 concurrency, golden vectors) on exact 2-term NVFP4 while preserving 100% of
 * 4K-262K long-context cold prefill speed. */
inline uint32_t m5_prefill_1term_min_t() {
    static const uint32_t min_t = []() -> uint32_t {
        if (const char* env = std::getenv("SPARKLES_M5_PREFILL_1TERM_MIN_T")) {
            if (env[0] != '\0') return (uint32_t)std::strtoul(env, nullptr, 0);
        }
        return 1024u;
    }();
    return min_t;
}

inline uint32_t m5_prefill_1term_ue8m0_man_thresh() {
    static const uint32_t thresh = []() -> uint32_t {
        if (const char* env = std::getenv("SPARKLES_M5_PREFILL_1TERM_UE8M0_ROUND")) {
            if (env[0] != '\0') {
                const int m = std::atoi(env);
                if (m == 0) return 1u;          /* exact ceil */
                if (m == 1) return 0x200000u;   /* 1.25x threshold */
                if (m == 2) return 0x3504F3u;   /* sqrt(2) nearest pow2 */
                if (m == 3) return 0x133333u;   /* 1.15x threshold */
            }
        }
        return 1u; /* exact ceil (lowest 32K Delta-NLL on MXFP4 1-term) */
    }();
    return thresh;
}

thread_local bool g_m5_prefill_nvfp4_1term_scope = false;
thread_local bool g_m5_prefill_moe_1term_scope   = true;

__device__ __forceinline__ uint32_t m5_pdl_ld_u32(const uint32_t* ptr) {
    uint32_t v;
    asm volatile("ld.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
    return v;
}
__device__ __forceinline__ uint2 m5_pdl_ld_u2(const uint2* ptr) {
    uint2 v;
    asm volatile("ld.global.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(ptr) : "memory");
    return v;
}
__device__ __forceinline__ uint4 m5_pdl_ld_u4(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr) : "memory");
    return v;
}
__device__ __forceinline__ uint32_t m5_atom_global_acq_rel_add_u32(uint32_t* addr, uint32_t val) {
    uint32_t prev;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("atom.global.acq_rel.gpu.add.u32 %0, [%1], %2;"
                 : "=r"(prev) : "l"(addr), "r"(val) : "memory");
#else
    prev = atomicAdd(addr, val);
#endif
    return prev;
}
__device__ __forceinline__ void m5_pdl_wait(uint32_t pdl_flags) {
    if (pdl_flags & 1u) pdl_wait_fenced(pdl_flags >> 2);
}
__device__ __forceinline__ void m5_pdl_signal(uint32_t pdl_flags) {
    if (pdl_flags & 2u) pdl_launch_dependents();
}

/* ============================================================================
 * 1. Device Helpers (SM121 BF16x2 Scale & Bank-Conflict-Free SMEM Swizzle)
 * ============================================================================ */

__device__ __forceinline__ uint32_t m5_mul_bf16x2_sm121(uint32_t a, uint32_t b) {
    uint32_t out;
    asm("mul.bf16x2 %0, %1, %2;" : "=r"(out) : "r"(a), "r"(b));
    return out;
}

/* Convert MXFP8 / MXFP4 UE8M0 scale byte 2^(s - 127) to packed BF16x2 (exact power of 2). */
__device__ __forceinline__ uint32_t m5_ue8m0_to_bf16x2(uint8_t s) {
    const uint32_t h = (s == 0u) ? 0x0040u : ((s == 255u) ? 0u : ((uint32_t)s << 7));
    return h | (h << 16);
}

/* Belady L2 policy selector for multi-tile expert passes:
 *   evict_w == true  -> L2::evict_first (last/only pass over expert)
 *   evict_w == false -> L2::evict_normal (keep warm for next tile of same expert) */
__device__ __forceinline__ uint64_t m5_l2_policy_for_tile(bool evict_w) {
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
    return (uint64_t)pol;
}

/* Zero-bank-conflict uint4 SMEM swizzle for K_TILE = 128 (16 uint4s/row). */
__device__ __forceinline__ uint32_t m5_swiz_k128_u4(uint32_t tok, uint32_t c8) {
    return c8 ^ ((c8 & 8u) >> 2) ^ (tok & 1u);
}

/* ============================================================================
 * 2. Vectorized On-the-Fly Dense Weight Dequantization -> BF16 Staging
 * ============================================================================ */

/* Zero-bank-conflict uint4 SMEM swizzles for SM121 bespoke dense/router GEMMs.
 * For 64B (4 uint4) rows under ldmatrix.m8n8.x4, row*16 + ((c4 ^ ((row >> 1) & 3)) * 4)
 * maps 8 consecutive rows onto all 32 unique SMEM banks (zero 2-way bank conflicts!). */
__device__ __forceinline__ uint32_t m5_swiz_x64_u4(uint32_t row, uint32_t c8) {
    return c8 ^ (row & 7u);
}
__device__ __forceinline__ uint32_t m5_swiz_w64_u4(uint32_t row, uint32_t c4) {
    return c4 ^ ((row >> 1) & 3u);
}
__device__ __forceinline__ uint32_t m5_swiz_k32_u4(uint32_t row, uint32_t c4) {
    return c4 ^ ((row >> 1) & 3u);
}

__device__ __forceinline__ void m5_ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr)
{
    const uint32_t s = (uint32_t)__cvta_generic_to_shared(ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(s));
}

__device__ __forceinline__ void m5_ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* ptr)
{
    const uint32_t s = (uint32_t)__cvta_generic_to_shared(ptr);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(s));
}

template <int N_WAIT>
__device__ __forceinline__ void m5_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT) : "memory");
}

__device__ __forceinline__ void m5_cp_async_cg_16(void* dst, const void* src, int sz) {
    const uint32_t s = (uint32_t)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(s), "l"(src), "r"(sz) : "memory");
}

__device__ __forceinline__ void m5_cp_async_cg_16_256b(void* dst, const void* src, int sz) {
    const uint32_t s = (uint32_t)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global.L2::256B [%0], [%1], 16, %2;\n"
                 :: "r"(s), "l"(src), "r"(sz) : "memory");
}

__device__ __forceinline__ void m5_red_add_f32x4(float* addr, float v0, float v1, float v2, float v3) {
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

/* Bit-exact branchless Clamped Squared-ReLU with hoisted inv_clamp (0/65536 BF16 mismatches vs tanhf,
 * eliminates >100 BSSY/BSYNC/BRA instructions in unrolled MoE up-proj epilogues!). */
__device__ __forceinline__ float m5_fast_clamped_relu2(float x, float clamp_val, float inv_clamp) {
    const float xp = fmaxf(x, 0.0f);
    float v = xp;
    if (clamp_val > 0.0f) {
        float th;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
        asm("tanh.approx.f32 %0, %1;" : "=f"(th) : "f"(xp * inv_clamp));
#else
        th = tanhf(xp * inv_clamp);
#endif
        v = __bfloat162float(__float2bfloat16_rn(clamp_val * th));
    }
    return v * v;
}

/* Vectorized 8x BF16 Clamped Squared-ReLU for Stage-2 TMA epilogues (all MMA accumulators dead -> 0 REG overhead).
 * Input `v` is already BF16-rounded in s_out, so output matches linear -> BF16 -> launch_clamped_relu2_inplace 0-ULP! */
__device__ __forceinline__ uint4 m5_bf16x8_fast_clamped_relu2(
    const uint4& v, float clamp_val, float inv_clamp)
{
    const uint2 lo = pack_bf16x4(make_float4(
        m5_fast_clamped_relu2(bf16x2_lo_f32(v.x), clamp_val, inv_clamp),
        m5_fast_clamped_relu2(bf16x2_hi_f32(v.x), clamp_val, inv_clamp),
        m5_fast_clamped_relu2(bf16x2_lo_f32(v.y), clamp_val, inv_clamp),
        m5_fast_clamped_relu2(bf16x2_hi_f32(v.y), clamp_val, inv_clamp)));
    const uint2 hi = pack_bf16x4(make_float4(
        m5_fast_clamped_relu2(bf16x2_lo_f32(v.z), clamp_val, inv_clamp),
        m5_fast_clamped_relu2(bf16x2_hi_f32(v.z), clamp_val, inv_clamp),
        m5_fast_clamped_relu2(bf16x2_lo_f32(v.w), clamp_val, inv_clamp),
        m5_fast_clamped_relu2(bf16x2_hi_f32(v.w), clamp_val, inv_clamp)));
    return make_uint4(lo.x, lo.y, hi.x, hi.y);
}

__device__ __forceinline__ void m5_cp_async_ca_4(void* dst, const void* src, int sz) {
    const uint32_t s = (uint32_t)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n"
                 :: "r"(s), "l"(src), "r"(sz) : "memory");
}

__device__ __forceinline__ void m5_prefetch_l2(const void* p) {
    asm volatile("prefetch.global.L2 [%0];\n" :: "l"(p));
}

__device__ __forceinline__ void m5_st_cs_u4(void* dst, uint4 v) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};\n"
                 :: "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

__device__ __forceinline__ void m5_st_cs_u32(void* dst, uint32_t v) {
    asm volatile("st.global.cs.u32 [%0], %1;\n" :: "l"(dst), "r"(v) : "memory");
}

__device__ __forceinline__ void m5_st_na_u4(void* dst, const uint4& v) {
    asm volatile("st.global.L1::no_allocate.v4.u32 [%0], {%1, %2, %3, %4};\n"
                 :: "l"(dst), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w) : "memory");
}

__device__ __forceinline__ void m5_st_na_u2(void* dst, const uint2& v) {
    asm volatile("st.global.L1::no_allocate.v2.u32 [%0], {%1, %2};\n"
                 :: "l"(dst), "r"(v.x), "r"(v.y) : "memory");
}

__device__ __forceinline__ void m5_st_ef_256b(void* dst, uint64_t l2_pol, const uint4& lo, const uint4& hi) {
#if SPARKLES_HAS_L2_CACHE_HINT
    asm volatile("st.global.L1::no_allocate.L2::cache_hint.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8}, %9;\n"
                 :: "l"(dst),
                    "r"(lo.x), "r"(lo.y), "r"(lo.z), "r"(lo.w),
                    "r"(hi.x), "r"(hi.y), "r"(hi.z), "r"(hi.w), "l"(l2_pol)
                 : "memory");
#else
    (void)l2_pol;
    asm volatile("st.global.L1::no_allocate.v8.b32 [%0], {%1, %2, %3, %4, %5, %6, %7, %8};\n"
                 :: "l"(dst),
                    "r"(lo.x), "r"(lo.y), "r"(lo.z), "r"(lo.w),
                    "r"(hi.x), "r"(hi.y), "r"(hi.z), "r"(hi.w)
                 : "memory");
#endif
}

__device__ __forceinline__ void m5_ld_pol_256b(const void* ptr, uint64_t pol, uint4& lo, uint4& hi) {
#if SPARKLES_HAS_L2_CACHE_HINT
    asm volatile("ld.global.L1::evict_first.L2::cache_hint.v8.u32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8], %9;\n"
                 : "=r"(lo.x), "=r"(lo.y), "=r"(lo.z), "=r"(lo.w),
                   "=r"(hi.x), "=r"(hi.y), "=r"(hi.z), "=r"(hi.w)
                 : "l"(ptr), "l"(pol));
#else
    (void)pol;
    const uint4* p = reinterpret_cast<const uint4*>(ptr);
    lo = ld_cs_u4(p);
    hi = ld_cs_u4(p + 1);
#endif
}

__device__ __forceinline__ uint4 m5_ld_pol_u4(const void* ptr, uint64_t pol) {
    return ld_evict_first_u4(ptr, pol);
}

__device__ __forceinline__ uint32_t m5_ld_pol_u32(const void* ptr, uint64_t pol) {
#if SPARKLES_HAS_L2_CACHE_HINT
    uint32_t v;
    asm volatile("ld.global.L1::evict_first.L2::cache_hint.u32 %0, [%1], %2;\n"
                 : "=r"(v) : "l"(ptr), "l"(pol));
    return v;
#else
    (void)pol;
    return ld_nc_u32(ptr);
#endif
}

__device__ __forceinline__ uint2 m5_ld_pol_u64(const void* ptr, uint64_t pol) {
    uint2 v;
#if SPARKLES_HAS_L2_CACHE_HINT
    asm volatile("ld.global.L1::evict_first.L2::cache_hint.v2.u32 {%0, %1}, [%2], %3;\n"
                 : "=r"(v.x), "=r"(v.y) : "l"(ptr), "l"(pol));
#else
    (void)pol;
    v = *reinterpret_cast<const uint2*>(ptr);
#endif
    return v;
}

__device__ __forceinline__ uint32_t m5_ld_pol_u16(const void* ptr, uint64_t pol) {
    uint32_t v;
#if SPARKLES_HAS_L2_CACHE_HINT
    asm volatile("ld.global.L1::evict_first.L2::cache_hint.u16 %0, [%1], %2;\n"
                 : "=r"(v) : "l"(ptr), "l"(pol));
#else
    (void)pol;
    v = (uint32_t)(*reinterpret_cast<const uint16_t*>(ptr));
#endif
    return v;
}

__device__ __forceinline__ uint32_t m5_ld_pol_u8(const void* ptr, uint64_t pol) {
    uint32_t v;
#if SPARKLES_HAS_L2_CACHE_HINT
    asm volatile("ld.global.L1::evict_first.L2::cache_hint.u8 %0, [%1], %2;\n"
                 : "=r"(v) : "l"(ptr), "l"(pol));
#else
    (void)pol;
    v = (uint32_t)(*reinterpret_cast<const uint8_t*>(ptr));
#endif
    return v;
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
__device__ __forceinline__ void m5_mbar_init(uint64_t* m, uint32_t cnt) {
    const uint32_t s = (uint32_t)__cvta_generic_to_shared(m);
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(s), "r"(cnt) : "memory");
}

__device__ __forceinline__ void m5_mbar_expect_tx(uint64_t* m, uint32_t bytes) {
    const uint32_t s = (uint32_t)__cvta_generic_to_shared(m);
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(s), "r"(bytes) : "memory");
}

__device__ __forceinline__ void m5_mbar_wait(uint64_t* m, uint32_t phase) {
    const uint32_t s = (uint32_t)__cvta_generic_to_shared(m);
    asm volatile(
        "{\n\t.reg .pred p;\n\t"
        "L_MBW_%=:\n\t"
        "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n\t"
        "@!p bra L_MBW_%=;\n\t}\n"
        :: "r"(s), "r"(phase) : "memory");
}

__device__ __forceinline__ void m5_tma_load_2d(
    void* smem_dst, const CUtensorMap* tmap, uint64_t* mbar, int32_t c0, int32_t c1)
{
    const uint32_t ds = (uint32_t)__cvta_generic_to_shared(smem_dst);
    const uint32_t ms = (uint32_t)__cvta_generic_to_shared(mbar);
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes "
        "[%0], [%1, {%2, %3}], [%4];\n"
        :: "r"(ds), "l"(tmap), "r"(c0), "r"(c1), "r"(ms) : "memory");
}

__device__ __forceinline__ uint64_t m5_l2_evict_last_policy() {
    unsigned long long p;
    asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(p));
    return (uint64_t)p;
}

__device__ __forceinline__ void m5_tma_load_2d_hint(
    void* smem_dst, const CUtensorMap* tmap, uint64_t* mbar, int32_t c0, int32_t c1, uint64_t hint)
{
    const uint32_t ds = (uint32_t)__cvta_generic_to_shared(smem_dst);
    const uint32_t ms = (uint32_t)__cvta_generic_to_shared(mbar);
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint "
        "[%0], [%1, {%2, %3}], [%4], %5;\n"
        :: "r"(ds), "l"(tmap), "r"(c0), "r"(c1), "r"(ms), "l"(hint) : "memory");
}
#endif

template <uint16_t BID_A, uint16_t BID_B, uint16_t TID_B>
__device__ __forceinline__ void mma_m16n8k32_mxf8_ue8m0(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb)
{
    const uint16_t bidA = BID_A, tidA = 0u, bidB = BID_B, tidB = TID_B;
    asm volatile(
        "mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
        "%10, {%11, %12}, %13, {%14, %15};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(sfa), "h"(bidA), "h"(tidA),
          "r"(sfb), "h"(bidB), "h"(tidB));
}

/* Vectorized dynamic MXFP8 (E4M3 + UE8M0 block-32) activation quantizer matching Mistral 5 params.json
 * (qscheme_act=BLOCK, qformat_act=fp8_e4m3, use_ue8m0_for_qscales=true, block_size_in=32).
 * 1 thread = 1 block of 32 BF16 elements (streaming ld_cs_u4 + native BF16x2 hmax2 -> 2x uint4 E4M3 + 1B UE8M0). */
__device__ __forceinline__ uint32_t m5_bf16x2_absmax(uint32_t a, uint32_t b) {
    uint32_t out;
    asm("{\n\t"
        ".reg .b32 aa, bb;\n\t"
        "and.b32 aa, %1, 0x7fff7fff;\n\t"
        "and.b32 bb, %2, 0x7fff7fff;\n\t"
        "max.bf16x2 %0, aa, bb;\n\t"
        "}" : "=r"(out) : "r"(a), "r"(b));
    return out;
}

__device__ __forceinline__ uint32_t m5_bf16x2_max(uint32_t a, uint32_t b) {
    uint32_t out;
    asm("max.bf16x2 %0, %1, %2;" : "=r"(out) : "r"(a), "r"(b));
    return out;
}

/* Coalesced 2D-grid warp-cooperative dynamic MXFP8 (E4M3 + UE8M0 block-32) activation quantizer.
 * Grid: (K/128, ceil(T/32)), Block: 256 (32 tokens x 8 threads/tok, 16 BF16/thread -> 128B LDG.256,
 * 1-step SHFL.BFLY absmax -> 16B STG.128 E4M3 + coalesced transposed uint32_t X_sf_T[K/128, T]).
 * Eliminates the 8x L2 sector amplification of strided scale loads in QMMA.SF.16832! Requires K % 128 == 0. */
__global__ void __launch_bounds__(256) k_m5_quant_bf16_to_mxfp8(
    const __nv_bfloat16* __restrict__ X,
    uint8_t* __restrict__ X_e4m3,
    uint32_t* __restrict__ X_sf_T,
    uint32_t T, uint32_t K,
    uint32_t pdl_flags = 0u,
    uint32_t* __restrict__ d_bn_done = nullptr,
    uint32_t n_bn_tiles = 0u)
{
    if (d_bn_done != nullptr && blockIdx.x == 0u && blockIdx.y == 0u) {
        for (uint32_t i = threadIdx.x; i < n_bn_tiles; i += 256u) d_bn_done[i] = 0u;
    }
    const uint32_t k128    = blockIdx.x;
    const uint32_t t0      = blockIdx.y * 32u;
    const uint32_t tok_loc = threadIdx.x >> 3; /* 0..31 */
    const uint32_t lane8   = threadIdx.x & 7u; /* 0..7 (4 blocks-32 x 2 threads/blk) */
    const uint32_t tok     = t0 + tok_loc;
    const bool     active  = (tok < T);

    const uint64_t ef_pol = l2_evict_first_policy();
    uint4 u0   = make_uint4(0u, 0u, 0u, 0u);
    uint4 u1   = make_uint4(0u, 0u, 0u, 0u);
    float amax = 0.0f;
    const size_t elem_off = (size_t)tok * K + (size_t)k128 * 128u + (size_t)lane8 * 16u;
    if (active) {
        const uint4* src = reinterpret_cast<const uint4*>(X + elem_off);
        if ((((uintptr_t)X) & 31u) == 0u) {
            m5_ld_evict_first_256b(src, ef_pol, u0, u1);
        } else {
            u0 = ld_evict_first_u4(src, ef_pol);
            u1 = ld_evict_first_u4(src + 1, ef_pol);
        }
        const uint32_t m0 = m5_bf16x2_max(m5_bf16x2_absmax(u0.x, u0.y), m5_bf16x2_absmax(u0.z, u0.w));
        const uint32_t m1 = m5_bf16x2_max(m5_bf16x2_absmax(u1.x, u1.y), m5_bf16x2_absmax(u1.z, u1.w));
        const uint32_t mm = m5_bf16x2_max(m0, m1);
        amax = fmaxf(bf16x2_lo_f32(mm), bf16x2_hi_f32(mm));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));

    uint8_t sf    = 0u;
    float   inv_s = 0.0f;
    if (active && amax > 0.0f) {
        const float    raw_s = amax * (1.0f / 448.0f);
        const uint32_t bits  = __float_as_uint(raw_s);
        const uint32_t exp   = (bits >> 23) & 0xFFu;
        const uint32_t man   = bits & 0x007FFFFFu;
        uint32_t e = (exp == 0u) ? 1u : (exp + ((man != 0u) ? 1u : 0u));
        if (e > 254u) e = 254u;
        sf    = (uint8_t)e;
        inv_s = (e <= 253u) ? __uint_as_float((254u - e) << 23) : 5.877471754111438e-39f;
    }

    auto cvt_u2 = [&](uint32_t b01, uint32_t b23) -> uint32_t {
        uint16_t lo, hi;
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(lo)
            : "f"(bf16x2_lo_f32(b01) * inv_s), "f"(bf16x2_hi_f32(b01) * inv_s));
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(hi)
            : "f"(bf16x2_lo_f32(b23) * inv_s), "f"(bf16x2_hi_f32(b23) * inv_s));
        return (uint32_t)lo | ((uint32_t)hi << 16);
    };

    if (active) {
        m5_st_na_u4(X_e4m3 + elem_off, make_uint4(
            cvt_u2(u0.x, u0.y), cvt_u2(u0.z, u0.w),
            cvt_u2(u1.x, u1.y), cvt_u2(u1.z, u1.w)));
    }

    /* Pack 4 consecutive UE8M0 scale bytes per K=128 block and transpose via 32-word SMEM -> 100% coalesced STG! */
    __shared__ uint32_t s_sf[32];
    const uint32_t sf_u = (uint32_t)sf;
    const uint32_t sf01 = sf_u | (__shfl_xor_sync(0xffffffffu, sf_u, 2) << 8);
    const uint32_t sf03 = sf01 | (__shfl_xor_sync(0xffffffffu, sf01, 4) << 16);
    if (lane8 == 0u) {
        s_sf[tok_loc] = sf03;
    }
    __syncthreads();
    if (threadIdx.x < 32u && (t0 + threadIdx.x) < T) {
        X_sf_T[(size_t)k128 * T + (t0 + threadIdx.x)] = s_sf[threadIdx.x];
    }
    __syncthreads();
    m5_pdl_wait(pdl_flags);
    m5_pdl_signal(pdl_flags);
}

/* Fused single-pass LayerNorm + MXFP8 (E4M3 + UE8M0 block-32) quantizer for D == NWARPS * 256
 * (Mistral 5 Nano D=3072 -> NWARPS=12 / 384t, Flash D=5632 -> NWARPS=22 / 704t).
 * Replicates k_layernorm_bf16_1pass FP32 reduction & BF16 rounding + k_m5_quant_bf16_to_mxfp8
 * block-32 UE8M0/E4M3 quantization to 0 ULP, eliminating the 24 MiB BF16 staging round-trip! */
template <int NWARPS>
__global__ void __launch_bounds__(NWARPS * 32) k_m5_layernorm_quant_bf16_to_mxfp8_1pass(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ ln_w,
    const __nv_bfloat16* __restrict__ ln_b,
    uint8_t* __restrict__ X_e4m3,
    uint32_t* __restrict__ X_sf_T,
    uint32_t T,
    float eps,
    uint32_t pdl_flags = 0u,
    uint32_t* __restrict__ d_bn_done = nullptr,
    uint32_t n_bn_tiles = 0u)
{
    constexpr uint32_t VEC8 = (uint32_t)(NWARPS * 32);
    constexpr uint32_t D    = VEC8 * 8u;

    const uint32_t t = blockIdx.x;
    if (d_bn_done != nullptr && t == 0u) {
        for (uint32_t i = threadIdx.x; i < n_bn_tiles; i += (uint32_t)(NWARPS * 32)) d_bn_done[i] = 0u;
    }
    if (t >= T) return;

    const uint32_t tid = threadIdx.x;
    const uint4 x4 = m5_pdl_ld_u4(reinterpret_cast<const uint4*>(x + (uint64_t)t * D) + tid);
    const float v0 = bf16x2_lo_f32(x4.x), v1 = bf16x2_hi_f32(x4.x);
    const float v2 = bf16x2_lo_f32(x4.y), v3 = bf16x2_hi_f32(x4.y);
    const float v4 = bf16x2_lo_f32(x4.z), v5 = bf16x2_hi_f32(x4.z);
    const float v6 = bf16x2_lo_f32(x4.w), v7 = bf16x2_hi_f32(x4.w);

    __shared__ float s_red_m[NWARPS];
    __shared__ float s_red_v[NWARPS];
    const float inv_D = fast_rcp_f32((float)D);
    const float sum   = ((v0 + v1) + (v2 + v3)) + ((v4 + v5) + (v6 + v7));
    const float mean  = m5_block_sum_once<NWARPS>(sum, s_red_m) * inv_D;

    const float d0 = v0 - mean, d1 = v1 - mean, d2 = v2 - mean, d3 = v3 - mean;
    const float d4 = v4 - mean, d5 = v5 - mean, d6 = v6 - mean, d7 = v7 - mean;
    const float var_sum = fmaf(d0, d0, fmaf(d1, d1, fmaf(d2, d2, fmaf(d3, d3,
                          fmaf(d4, d4, fmaf(d5, d5, fmaf(d6, d6, d7 * d7)))))));
    const float inv_std = rsqrtf(m5_block_sum_once<NWARPS>(var_sum, s_red_v) * inv_D + eps);

    float w0 = 1.0f, w1 = 1.0f, w2 = 1.0f, w3 = 1.0f;
    float w4f = 1.0f, w5 = 1.0f, w6 = 1.0f, w7 = 1.0f;
    if (ln_w) {
        const uint4 w4 = reinterpret_cast<const uint4*>(ln_w)[tid];
        w0 = bf16x2_lo_f32(w4.x); w1 = bf16x2_hi_f32(w4.x);
        w2 = bf16x2_lo_f32(w4.y); w3 = bf16x2_hi_f32(w4.y);
        w4f = bf16x2_lo_f32(w4.z); w5 = bf16x2_hi_f32(w4.z);
        w6 = bf16x2_lo_f32(w4.w); w7 = bf16x2_hi_f32(w4.w);
    }
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
    float b4f = 0.0f, b5 = 0.0f, b6 = 0.0f, b7 = 0.0f;
    if (ln_b) {
        const uint4 b4 = reinterpret_cast<const uint4*>(ln_b)[tid];
        b0 = bf16x2_lo_f32(b4.x); b1 = bf16x2_hi_f32(b4.x);
        b2 = bf16x2_lo_f32(b4.y); b3 = bf16x2_hi_f32(b4.y);
        b4f = bf16x2_lo_f32(b4.z); b5 = bf16x2_hi_f32(b4.z);
        b6 = bf16x2_lo_f32(b4.w); b7 = bf16x2_hi_f32(b4.w);
    }

    /* Exact BF16 intermediate rounding identical to k_layernorm_bf16_1pass. */
    const uint2 lo = pack_bf16x4(make_float4(
        fmaf(d0 * inv_std, w0, b0), fmaf(d1 * inv_std, w1, b1),
        fmaf(d2 * inv_std, w2, b2), fmaf(d3 * inv_std, w3, b3)));
    const uint2 hi = pack_bf16x4(make_float4(
        fmaf(d4 * inv_std, w4f, b4f), fmaf(d5 * inv_std, w5, b5),
        fmaf(d6 * inv_std, w6, b6), fmaf(d7 * inv_std, w7, b7)));

    /* 4 consecutive threads (4 x 8 = 32 elements) = 1 exact MXFP8 block-32 group. */
    const uint32_t mm = m5_bf16x2_max(m5_bf16x2_absmax(lo.x, lo.y), m5_bf16x2_absmax(hi.x, hi.y));
    float amax = fmaxf(bf16x2_lo_f32(mm), bf16x2_hi_f32(mm));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));

    uint8_t sf    = 0u;
    float   inv_s = 0.0f;
    if (amax > 0.0f) {
        const float    raw_s = amax * (1.0f / 448.0f);
        const uint32_t bits  = __float_as_uint(raw_s);
        const uint32_t exp   = (bits >> 23) & 0xFFu;
        const uint32_t man   = bits & 0x007FFFFFu;
        uint32_t e = (exp == 0u) ? 1u : (exp + ((man != 0u) ? 1u : 0u));
        if (e > 254u) e = 254u;
        sf    = (uint8_t)e;
        inv_s = (e <= 253u) ? __uint_as_float((254u - e) << 23) : 5.877471754111438e-39f;
    }

    auto cvt_u2 = [&](uint32_t b01, uint32_t b23) -> uint32_t {
        uint16_t qlo, qhi;
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(qlo)
            : "f"(bf16x2_lo_f32(b01) * inv_s), "f"(bf16x2_hi_f32(b01) * inv_s));
        asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(qhi)
            : "f"(bf16x2_lo_f32(b23) * inv_s), "f"(bf16x2_hi_f32(b23) * inv_s));
        return (uint32_t)qlo | ((uint32_t)qhi << 16);
    };

    reinterpret_cast<uint2*>(X_e4m3 + (size_t)t * D)[tid] =
        make_uint2(cvt_u2(lo.x, lo.y), cvt_u2(hi.x, hi.y));

    /* Pack 4 consecutive UE8M0 scale bytes (16 threads = 128 elements) -> transposed X_sf_T[k128, t]. */
    const uint32_t sf_u = (uint32_t)sf;
    const uint32_t sf01 = sf_u | (__shfl_xor_sync(0xffffffffu, sf_u, 4) << 8);
    const uint32_t sf03 = sf01 | (__shfl_xor_sync(0xffffffffu, sf01, 8) << 16);
    if ((tid & 15u) == 0u) {
        const uint32_t k128 = tid >> 4;
        X_sf_T[(size_t)k128 * T + t] = sf03;
    }

    if (pdl_flags != 0u) {
        __syncthreads();
        m5_pdl_wait(pdl_flags);
        m5_pdl_signal(pdl_flags);
    }
}

/* General 2-pass fused LayerNorm + MXFP8 quantizer fallback for arbitrary K % 128 == 0
 * (0-ULP bit-exact to k_layernorm_bf16 + k_m5_quant_bf16_to_mxfp8). */
__global__ void __launch_bounds__(256) k_m5_layernorm_quant_bf16_to_mxfp8_2pass(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ ln_w,
    const __nv_bfloat16* __restrict__ ln_b,
    uint8_t* __restrict__ X_e4m3,
    uint32_t* __restrict__ X_sf_T,
    uint32_t T,
    uint32_t K,
    float eps,
    uint32_t pdl_flags = 0u,
    uint32_t* __restrict__ d_bn_done = nullptr,
    uint32_t n_bn_tiles = 0u)
{
    const uint32_t t = blockIdx.x;
    if (d_bn_done != nullptr && t == 0u) {
        for (uint32_t i = threadIdx.x; i < n_bn_tiles; i += 256u) d_bn_done[i] = 0u;
    }
    if (t >= T) return;

    __shared__ float   s_red[32];
    __shared__ uint8_t s_sf[8];

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const __nv_bfloat16* row_in = x + (uint64_t)t * K;

    const float inv_K = fast_rcp_f32((float)K);
    float sum = 0.0f;
    for (uint32_t i = tid; i < K; i += 256u) {
        sum += __bfloat162float(row_in[i]);
    }
    const float mean = block_sum(sum, s_red) * inv_K;

    float var_sum = 0.0f;
    for (uint32_t i = tid; i < K; i += 256u) {
        const float d = __bfloat162float(row_in[i]) - mean;
        var_sum += d * d;
    }
    const float inv_std = rsqrtf(block_sum(var_sum, s_red) * inv_K + eps);

    const uint32_t n_blk32 = K >> 5;
    const uint32_t n_k128  = K >> 7;
    uint8_t* row_out = X_e4m3 + (size_t)t * K;

    for (uint32_t blk0 = 0u; blk0 < n_blk32; blk0 += 8u) {
        const uint32_t blk = blk0 + warp;
        if (blk < n_blk32) {
            const uint32_t col = blk * 32u + lane;
            const float n  = (__bfloat162float(row_in[col]) - mean) * inv_std;
            const float gw = ln_w ? __bfloat162float(ln_w[col]) : 1.0f;
            const float gb = ln_b ? __bfloat162float(ln_b[col]) : 0.0f;
            const float yf = __bfloat162float(__float2bfloat16_rn(n * gw + gb));
            const float amax = warp_max(fabsf(yf));

            uint8_t sf    = 0u;
            float   inv_s = 0.0f;
            if (amax > 0.0f) {
                const float    raw_s = amax * (1.0f / 448.0f);
                const uint32_t bits  = __float_as_uint(raw_s);
                const uint32_t exp   = (bits >> 23) & 0xFFu;
                const uint32_t man   = bits & 0x007FFFFFu;
                uint32_t e = (exp == 0u) ? 1u : (exp + ((man != 0u) ? 1u : 0u));
                if (e > 254u) e = 254u;
                sf    = (uint8_t)e;
                inv_s = (e <= 253u) ? __uint_as_float((254u - e) << 23) : 5.877471754111438e-39f;
            }

            uint16_t qpair;
            asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(qpair)
                : "f"(yf * inv_s), "f"(0.0f));
            row_out[col] = (uint8_t)(qpair & 0xFFu);
            if (lane == 0u) {
                s_sf[warp] = sf;
            }
        }
        __syncthreads();
        if (tid < 2u) {
            const uint32_t k128 = (blk0 >> 2) + tid;
            if (k128 < n_k128) {
                const uint32_t b = tid * 4u;
                const uint32_t sf03 =
                    (uint32_t)s_sf[b + 0u] |
                    ((uint32_t)s_sf[b + 1u] << 8) |
                    ((uint32_t)s_sf[b + 2u] << 16) |
                    ((uint32_t)s_sf[b + 3u] << 24);
                X_sf_T[(size_t)k128 * T + t] = sf03;
            }
        }
        __syncthreads();
    }

    if (pdl_flags != 0u) {
        m5_pdl_wait(pdl_flags);
        m5_pdl_signal(pdl_flags);
    }
}

/* 3-5 us coalesced 32x32 SMEM transpose of MXFP8 weight scales: W_sf[M, K/32] (u8) -> W_sf_T[K/128, M] (u32).
 * Leaves W_sf_T hot in L2 so every QMMA.SF CTA reads W_sf_T with 100% coalesced 128B sectors (0 pointer caching). */
__global__ void __launch_bounds__(256) k_m5_transpose_wsf(
    const uint8_t* __restrict__ W_sf,
    uint32_t* __restrict__ W_sf_T,
    uint32_t M, uint32_t K,
    uint32_t pdl_flags = 0u,
    uint32_t* __restrict__ d_bn_done = nullptr,
    uint32_t n_bn_tiles = 0u)
{
    /* W_sf -> W_sf_T is completely disjoint from X -> X_e4m3: launch quant concurrently via PDL! */
    m5_pdl_signal(pdl_flags);
    const uint32_t n_k128  = K >> 7;
    const uint32_t k0      = blockIdx.x * 32u;
    const uint32_t m0      = blockIdx.y * 32u;
    const uint32_t tid     = threadIdx.x;
    if (d_bn_done != nullptr && blockIdx.x == 0u && blockIdx.y == 0u) {
        for (uint32_t i = tid; i < n_bn_tiles; i += 256u) d_bn_done[i] = 0u;
    }
    const bool     aligned = ((((uintptr_t)W_sf) & 3u) == 0u);

    __shared__ uint32_t tile[32][33];
    const uint32_t* src_u32 = reinterpret_cast<const uint32_t*>(W_sf);
    #pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        const uint32_t idx = tid + i * 256u;
        const uint32_t r   = idx >> 5;
        const uint32_t c   = idx & 31u;
        const uint32_t gm  = m0 + r;
        const uint32_t gk  = k0 + c;
        uint32_t v = 0u;
        if (gm < M && gk < n_k128) {
            if (aligned) {
                v = src_u32[(size_t)gm * n_k128 + gk];
            } else {
                const uint8_t* p = W_sf + ((size_t)gm * n_k128 + gk) * 4u;
                v = (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
            }
        }
        tile[r][c] = v;
    }
    __syncthreads();

    #pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        const uint32_t idx   = tid + i * 256u;
        const uint32_t k_loc = idx >> 5;
        const uint32_t m_loc = idx & 31u;
        const uint32_t gm    = m0 + m_loc;
        const uint32_t gk    = k0 + k_loc;
        if (gm < M && gk < n_k128) {
            W_sf_T[(size_t)gk * M + gm] = tile[m_loc][k_loc];
        }
    }
}

template <uint16_t B0, uint16_t B1>
__device__ __forceinline__ void m5_mxfp8_compute_k64(
    float (&d0)[2][8], float (&d1)[2][8], float (&d2)[2][8], float (&d3)[2][8],
    const uint4 (&s_w)[128][4], const uint4 (&s_x)[128][4],
    uint32_t ldm_w_row0, uint32_t ldm_w_c4_off, uint32_t x0, uint32_t ldm_c4_half,
    uint32_t sfa_a, uint32_t sfa_b, uint32_t sfb_q0, uint32_t sfb_q1)
{
    uint32_t a0_a, a1_a, a2_a, a3_a, a0_b, a1_b, a2_b, a3_b;
    uint32_t b0_0, b1_0, b0_1, b1_1, nb0_0, nb1_0, nb0_1, nb1_1;

    /* ks = 0 (first 32 K elements -> B0) */
    m5_ldmatrix_x4(a0_a, a1_a, a2_a, a3_a, &s_w[ldm_w_row0][m5_swiz_w64_u4(ldm_w_row0, ldm_w_c4_off)]);
    m5_ldmatrix_x4(a0_b, a1_b, a2_b, a3_b, &s_w[ldm_w_row0 + 16u][m5_swiz_w64_u4(ldm_w_row0 + 16u, ldm_w_c4_off)]);
    m5_ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, &s_x[x0][m5_swiz_w64_u4(x0, ldm_c4_half)]);
    m5_ldmatrix_x4(nb0_0, nb1_0, nb0_1, nb1_1, &s_x[x0 + 16u][m5_swiz_w64_u4(x0 + 16u, ldm_c4_half)]);
    mma_m16n8k32_mxf8_ue8m0<B0, B0, 0u>(d0[0][0], d1[0][0], d2[0][0], d3[0][0], a0_a, a1_a, a2_a, a3_a, b0_0, b1_0, sfa_a, sfb_q0);
    mma_m16n8k32_mxf8_ue8m0<B0, B0, 1u>(d0[0][1], d1[0][1], d2[0][1], d3[0][1], a0_a, a1_a, a2_a, a3_a, b0_1, b1_1, sfa_a, sfb_q0);
    mma_m16n8k32_mxf8_ue8m0<B0, B0, 0u>(d0[1][0], d1[1][0], d2[1][0], d3[1][0], a0_b, a1_b, a2_b, a3_b, b0_0, b1_0, sfa_b, sfb_q0);
    mma_m16n8k32_mxf8_ue8m0<B0, B0, 1u>(d0[1][1], d1[1][1], d2[1][1], d3[1][1], a0_b, a1_b, a2_b, a3_b, b0_1, b1_1, sfa_b, sfb_q0);

    m5_ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, &s_x[x0 + 32u][m5_swiz_w64_u4(x0 + 32u, ldm_c4_half)]);
    mma_m16n8k32_mxf8_ue8m0<B0, B0, 2u>(d0[0][2], d1[0][2], d2[0][2], d3[0][2], a0_a, a1_a, a2_a, a3_a, nb0_0, nb1_0, sfa_a, sfb_q0);
    mma_m16n8k32_mxf8_ue8m0<B0, B0, 3u>(d0[0][3], d1[0][3], d2[0][3], d3[0][3], a0_a, a1_a, a2_a, a3_a, nb0_1, nb1_1, sfa_a, sfb_q0);
    mma_m16n8k32_mxf8_ue8m0<B0, B0, 2u>(d0[1][2], d1[1][2], d2[1][2], d3[1][2], a0_b, a1_b, a2_b, a3_b, nb0_0, nb1_0, sfa_b, sfb_q0);
    mma_m16n8k32_mxf8_ue8m0<B0, B0, 3u>(d0[1][3], d1[1][3], d2[1][3], d3[1][3], a0_b, a1_b, a2_b, a3_b, nb0_1, nb1_1, sfa_b, sfb_q0);

    m5_ldmatrix_x4(nb0_0, nb1_0, nb0_1, nb1_1, &s_x[x0 + 48u][m5_swiz_w64_u4(x0 + 48u, ldm_c4_half)]);
    mma_m16n8k32_mxf8_ue8m0<B0, B0, 0u>(d0[0][4], d1[0][4], d2[0][4], d3[0][4], a0_a, a1_a, a2_a, a3_a, b0_0, b1_0, sfa_a, sfb_q1);
    mma_m16n8k32_mxf8_ue8m0<B0, B0, 1u>(d0[0][5], d1[0][5], d2[0][5], d3[0][5], a0_a, a1_a, a2_a, a3_a, b0_1, b1_1, sfa_a, sfb_q1);
    mma_m16n8k32_mxf8_ue8m0<B0, B0, 0u>(d0[1][4], d1[1][4], d2[1][4], d3[1][4], a0_b, a1_b, a2_b, a3_b, b0_0, b1_0, sfa_b, sfb_q1);
    mma_m16n8k32_mxf8_ue8m0<B0, B0, 1u>(d0[1][5], d1[1][5], d2[1][5], d3[1][5], a0_b, a1_b, a2_b, a3_b, b0_1, b1_1, sfa_b, sfb_q1);

    /* Prefetch ks=1's first x tile while finishing ks=0! */
    const uint32_t c4x = 2u + ldm_c4_half;
    m5_ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, &s_x[x0][m5_swiz_w64_u4(x0, c4x)]);
    mma_m16n8k32_mxf8_ue8m0<B0, B0, 2u>(d0[0][6], d1[0][6], d2[0][6], d3[0][6], a0_a, a1_a, a2_a, a3_a, nb0_0, nb1_0, sfa_a, sfb_q1);
    mma_m16n8k32_mxf8_ue8m0<B0, B0, 3u>(d0[0][7], d1[0][7], d2[0][7], d3[0][7], a0_a, a1_a, a2_a, a3_a, nb0_1, nb1_1, sfa_a, sfb_q1);
    mma_m16n8k32_mxf8_ue8m0<B0, B0, 2u>(d0[1][6], d1[1][6], d2[1][6], d3[1][6], a0_b, a1_b, a2_b, a3_b, nb0_0, nb1_0, sfa_b, sfb_q1);
    mma_m16n8k32_mxf8_ue8m0<B0, B0, 3u>(d0[1][7], d1[1][7], d2[1][7], d3[1][7], a0_b, a1_b, a2_b, a3_b, nb0_1, nb1_1, sfa_b, sfb_q1);

    /* ks = 1 (second 32 K elements -> B1) */
    m5_ldmatrix_x4(a0_a, a1_a, a2_a, a3_a, &s_w[ldm_w_row0][m5_swiz_w64_u4(ldm_w_row0, 2u + ldm_w_c4_off)]);
    m5_ldmatrix_x4(a0_b, a1_b, a2_b, a3_b, &s_w[ldm_w_row0 + 16u][m5_swiz_w64_u4(ldm_w_row0 + 16u, 2u + ldm_w_c4_off)]);
    m5_ldmatrix_x4(nb0_0, nb1_0, nb0_1, nb1_1, &s_x[x0 + 16u][m5_swiz_w64_u4(x0 + 16u, c4x)]);
    mma_m16n8k32_mxf8_ue8m0<B1, B1, 0u>(d0[0][0], d1[0][0], d2[0][0], d3[0][0], a0_a, a1_a, a2_a, a3_a, b0_0, b1_0, sfa_a, sfb_q0);
    mma_m16n8k32_mxf8_ue8m0<B1, B1, 1u>(d0[0][1], d1[0][1], d2[0][1], d3[0][1], a0_a, a1_a, a2_a, a3_a, b0_1, b1_1, sfa_a, sfb_q0);
    mma_m16n8k32_mxf8_ue8m0<B1, B1, 0u>(d0[1][0], d1[1][0], d2[1][0], d3[1][0], a0_b, a1_b, a2_b, a3_b, b0_0, b1_0, sfa_b, sfb_q0);
    mma_m16n8k32_mxf8_ue8m0<B1, B1, 1u>(d0[1][1], d1[1][1], d2[1][1], d3[1][1], a0_b, a1_b, a2_b, a3_b, b0_1, b1_1, sfa_b, sfb_q0);

    m5_ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, &s_x[x0 + 32u][m5_swiz_w64_u4(x0 + 32u, c4x)]);
    mma_m16n8k32_mxf8_ue8m0<B1, B1, 2u>(d0[0][2], d1[0][2], d2[0][2], d3[0][2], a0_a, a1_a, a2_a, a3_a, nb0_0, nb1_0, sfa_a, sfb_q0);
    mma_m16n8k32_mxf8_ue8m0<B1, B1, 3u>(d0[0][3], d1[0][3], d2[0][3], d3[0][3], a0_a, a1_a, a2_a, a3_a, nb0_1, nb1_1, sfa_a, sfb_q0);
    mma_m16n8k32_mxf8_ue8m0<B1, B1, 2u>(d0[1][2], d1[1][2], d2[1][2], d3[1][2], a0_b, a1_b, a2_b, a3_b, nb0_0, nb1_0, sfa_b, sfb_q0);
    mma_m16n8k32_mxf8_ue8m0<B1, B1, 3u>(d0[1][3], d1[1][3], d2[1][3], d3[1][3], a0_b, a1_b, a2_b, a3_b, nb0_1, nb1_1, sfa_b, sfb_q0);

    m5_ldmatrix_x4(nb0_0, nb1_0, nb0_1, nb1_1, &s_x[x0 + 48u][m5_swiz_w64_u4(x0 + 48u, c4x)]);
    mma_m16n8k32_mxf8_ue8m0<B1, B1, 0u>(d0[0][4], d1[0][4], d2[0][4], d3[0][4], a0_a, a1_a, a2_a, a3_a, b0_0, b1_0, sfa_a, sfb_q1);
    mma_m16n8k32_mxf8_ue8m0<B1, B1, 1u>(d0[0][5], d1[0][5], d2[0][5], d3[0][5], a0_a, a1_a, a2_a, a3_a, b0_1, b1_1, sfa_a, sfb_q1);
    mma_m16n8k32_mxf8_ue8m0<B1, B1, 0u>(d0[1][4], d1[1][4], d2[1][4], d3[1][4], a0_b, a1_b, a2_b, a3_b, b0_0, b1_0, sfa_b, sfb_q1);
    mma_m16n8k32_mxf8_ue8m0<B1, B1, 1u>(d0[1][5], d1[1][5], d2[1][5], d3[1][5], a0_b, a1_b, a2_b, a3_b, b0_1, b1_1, sfa_b, sfb_q1);

    mma_m16n8k32_mxf8_ue8m0<B1, B1, 2u>(d0[0][6], d1[0][6], d2[0][6], d3[0][6], a0_a, a1_a, a2_a, a3_a, nb0_0, nb1_0, sfa_a, sfb_q1);
    mma_m16n8k32_mxf8_ue8m0<B1, B1, 3u>(d0[0][7], d1[0][7], d2[0][7], d3[0][7], a0_a, a1_a, a2_a, a3_a, nb0_1, nb1_1, sfa_a, sfb_q1);
    mma_m16n8k32_mxf8_ue8m0<B1, B1, 2u>(d0[1][6], d1[1][6], d2[1][6], d3[1][6], a0_b, a1_b, a2_b, a3_b, nb0_0, nb1_0, sfa_b, sfb_q1);
    mma_m16n8k32_mxf8_ue8m0<B1, B1, 3u>(d0[1][7], d1[1][7], d2[1][7], d3[1][7], a0_b, a1_b, a2_b, a3_b, nb0_1, nb1_1, sfa_b, sfb_q1);
}

__device__ __forceinline__ void m5_mxfp8_cta_swizzle(
    uint32_t K, uint32_t& bm_idx, uint32_t& bn_idx)
{
    const uint32_t n_tiles = gridDim.y;
    const uint32_t m_tiles = gridDim.x;
    const uint32_t flat    = blockIdx.y * m_tiles + blockIdx.x;
    if (K >= 4096u && n_tiles > m_tiles) {
        const uint32_t grp_m         = (K <= 4096u) ? 24u : 6u;
        const uint32_t tiles_per_grp = n_tiles * grp_m;
        const uint32_t grp_id        = flat / tiles_per_grp;
        const uint32_t rem           = flat - grp_id * tiles_per_grp;
        const uint32_t m_base        = grp_id * grp_m;
        const uint32_t grp_h         = (m_tiles - m_base < grp_m) ? (m_tiles - m_base) : grp_m;
        bn_idx                       = rem / grp_h;
        bm_idx                       = m_base + (rem - bn_idx * grp_h);
    } else if (K <= 2048u && n_tiles > m_tiles) {
        const uint32_t grp_m         = 4u;
        const uint32_t tiles_per_grp = n_tiles * grp_m;
        const uint32_t grp_id        = flat / tiles_per_grp;
        const uint32_t rem           = flat - grp_id * tiles_per_grp;
        const uint32_t m_base        = grp_id * grp_m;
        const uint32_t grp_h         = (m_tiles - m_base < grp_m) ? (m_tiles - m_base) : grp_m;
        bn_idx                       = rem / grp_h;
        bm_idx                       = m_base + (rem - bn_idx * grp_h);
    } else {
        const uint32_t grp_n         = (K <= 4096u) ? 32u : 8u;
        const uint32_t tiles_per_grp = m_tiles * grp_n;
        const uint32_t grp_id        = flat / tiles_per_grp;
        const uint32_t rem           = flat - grp_id * tiles_per_grp;
        const uint32_t n_base        = grp_id * grp_n;
        const uint32_t grp_w         = (n_tiles - n_base < grp_n) ? (n_tiles - n_base) : grp_n;
        bm_idx                       = rem / grp_w;
        bn_idx                       = n_base + (rem - bm_idx * grp_w);
    }
}

/* Wave 22A (clean-room port of Qwen4 S42B W4_SNKX): narrow 2D snake swizzle preserving L2 reuse
 * across group boundaries without premature W eviction. */
__device__ __forceinline__ void m5_dense_cta_swizzle_snkx(
    uint32_t M, uint32_t N, uint32_t K, uint32_t& bm_idx, uint32_t& bn_idx)
{
    const uint32_t m_tiles = gridDim.x;
    const uint32_t n_tiles = gridDim.y;
    const uint32_t flat    = blockIdx.y * m_tiles + blockIdx.x;
    if (M >= 3072u && N >= 2048u) {
        const uint32_t grp_n         = (M >= 8192u && K <= 4096u) ? 4u : 8u;
        const uint32_t tiles_per_grp = m_tiles * grp_n;
        const uint32_t grp_id        = flat / tiles_per_grp;
        const uint32_t rem           = flat - grp_id * tiles_per_grp;
        const uint32_t n_base        = grp_id * grp_n;
        const uint32_t grp_w         = (n_tiles - n_base < grp_n) ? (n_tiles - n_base) : grp_n;
        uint32_t       m_pos         = rem / grp_w;
        const uint32_t n_off         = rem - m_pos * grp_w;
        if ((grp_id & 1u) != 0u) m_pos = m_tiles - 1u - m_pos;
        bm_idx = m_pos;
        bn_idx = n_base + n_off;
    } else if (K <= 4096u) {
        const uint32_t grp_m         = (M >= 12288u) ? 4u : 8u;
        const uint32_t tiles_per_grp = n_tiles * grp_m;
        const uint32_t grp_id        = flat / tiles_per_grp;
        const uint32_t rem           = flat - grp_id * tiles_per_grp;
        const uint32_t m_base        = grp_id * grp_m;
        const uint32_t grp_h         = (m_tiles - m_base < grp_m) ? (m_tiles - m_base) : grp_m;
        uint32_t       n_pos         = rem / grp_h;
        const uint32_t m_off         = rem - n_pos * grp_h;
        if ((grp_id & 1u) != 0u) n_pos = n_tiles - 1u - n_pos;
        bn_idx = n_pos;
        bm_idx = m_base + m_off;
    } else {
        const uint32_t grp_n         = 8u;
        const uint32_t tiles_per_grp = m_tiles * grp_n;
        const uint32_t grp_id        = flat / tiles_per_grp;
        const uint32_t rem           = flat - grp_id * tiles_per_grp;
        const uint32_t n_base        = grp_id * grp_n;
        const uint32_t grp_w         = (n_tiles - n_base < grp_n) ? (n_tiles - n_base) : grp_n;
        uint32_t       m_pos         = rem / grp_w;
        const uint32_t n_off         = rem - m_pos * grp_w;
        if ((grp_id & 1u) != 0u) m_pos = m_tiles - 1u - m_pos;
        bm_idx = m_pos;
        bn_idx = n_base + n_off;
    }
}

/* Optimal L2-aware CTA swizzle for 128t TMA MXFP8 GEMM across all Nano shapes */
__device__ __forceinline__ void m5_mxfp8_cta_swizzle_tma(
    uint32_t M, uint32_t N, uint32_t K, uint32_t& bm_idx, uint32_t& bn_idx)
{
    const uint32_t m_tiles = gridDim.x;
    const uint32_t n_tiles = gridDim.y;
    const uint32_t flat    = blockIdx.y * m_tiles + blockIdx.x;
    const bool use_h1      = (M >= 3072u && N >= 2048u && K <= 4096u);
    const bool m_stat      = (K <= 4096u) && !use_h1;
    if (m_stat) {
        const uint32_t grp_m         = (M >= 12288u) ? 4u : 8u;
        const uint32_t tiles_per_grp = n_tiles * grp_m;
        const uint32_t grp_id        = flat / tiles_per_grp;
        const uint32_t rem           = flat - grp_id * tiles_per_grp;
        const uint32_t m_base        = grp_id * grp_m;
        const uint32_t grp_h         = (m_tiles - m_base < grp_m) ? (m_tiles - m_base) : grp_m;
        bn_idx                       = rem / grp_h;
        bm_idx                       = m_base + (rem - bn_idx * grp_h);
    } else {
        const uint32_t grp_n         = use_h1 ? 32u : 8u;
        const uint32_t tiles_per_grp = m_tiles * grp_n;
        const uint32_t grp_id        = flat / tiles_per_grp;
        const uint32_t rem           = flat - grp_id * tiles_per_grp;
        const uint32_t n_base        = grp_id * grp_n;
        const uint32_t grp_w         = (n_tiles - n_base < grp_n) ? (n_tiles - n_base) : grp_n;
        bm_idx                       = rem / grp_w;
        bn_idx                       = n_base + (rem - bm_idx * grp_w);
    }
}

/* 64x64 warp-tile MXFP8 QMMA.SF.16832 compute helper (4.0 QMMA/LDSM, 128 threads = 2x2 warps)
 * with interleaved ks=1 ldmatrix_x4(a[im]) overlap inside ks=0's tail in=6..7 loop. */
template <uint16_t B0, uint16_t B1>
__device__ __forceinline__ void m5_mxfp8_compute_k64_128t(
    float (&d0)[4][8], float (&d1)[4][8], float (&d2)[4][8], float (&d3)[4][8],
    const uint4 (&s_w)[128][4], const uint4 (&s_x)[128][4],
    uint32_t ldm_w_row0, uint32_t ldm_w_c4_off, uint32_t x0, uint32_t ldm_c4_half,
    uint32_t sfa0, uint32_t sfa1, uint32_t sfa2, uint32_t sfa3, uint32_t sfb_q0, uint32_t sfb_q1)
{
    uint32_t a0[4], a1[4], a2[4], a3[4];
    uint32_t b0_0, b1_0, b0_1, b1_1, nb0_0, nb1_0, nb0_1, nb1_1;
    const uint32_t sfa[4] = {sfa0, sfa1, sfa2, sfa3};

    /* ks = 0 (B0) */
    m5_ldmatrix_x4(a0[0], a1[0], a2[0], a3[0], &s_w[ldm_w_row0 +  0u][m5_swiz_w64_u4(ldm_w_row0 +  0u, ldm_w_c4_off)]);
    m5_ldmatrix_x4(a0[1], a1[1], a2[1], a3[1], &s_w[ldm_w_row0 + 16u][m5_swiz_w64_u4(ldm_w_row0 + 16u, ldm_w_c4_off)]);
    m5_ldmatrix_x4(b0_0, b1_0, b0_1, b1_1,     &s_x[x0 +  0u][m5_swiz_w64_u4(x0 +  0u, ldm_c4_half)]);
    m5_ldmatrix_x4(a0[2], a1[2], a2[2], a3[2], &s_w[ldm_w_row0 + 32u][m5_swiz_w64_u4(ldm_w_row0 + 32u, ldm_w_c4_off)]);
    m5_ldmatrix_x4(a0[3], a1[3], a2[3], a3[3], &s_w[ldm_w_row0 + 48u][m5_swiz_w64_u4(ldm_w_row0 + 48u, ldm_w_c4_off)]);
    m5_ldmatrix_x4(nb0_0, nb1_0, nb0_1, nb1_1, &s_x[x0 + 16u][m5_swiz_w64_u4(x0 + 16u, ldm_c4_half)]);
    #pragma unroll
    for (int im = 0; im < 4; ++im) {
        mma_m16n8k32_mxf8_ue8m0<B0, B0, 0u>(d0[im][0], d1[im][0], d2[im][0], d3[im][0], a0[im], a1[im], a2[im], a3[im], b0_0, b1_0, sfa[im], sfb_q0);
        mma_m16n8k32_mxf8_ue8m0<B0, B0, 1u>(d0[im][1], d1[im][1], d2[im][1], d3[im][1], a0[im], a1[im], a2[im], a3[im], b0_1, b1_1, sfa[im], sfb_q0);
    }
    m5_ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, &s_x[x0 + 32u][m5_swiz_w64_u4(x0 + 32u, ldm_c4_half)]);
    #pragma unroll
    for (int im = 0; im < 4; ++im) {
        mma_m16n8k32_mxf8_ue8m0<B0, B0, 2u>(d0[im][2], d1[im][2], d2[im][2], d3[im][2], a0[im], a1[im], a2[im], a3[im], nb0_0, nb1_0, sfa[im], sfb_q0);
        mma_m16n8k32_mxf8_ue8m0<B0, B0, 3u>(d0[im][3], d1[im][3], d2[im][3], d3[im][3], a0[im], a1[im], a2[im], a3[im], nb0_1, nb1_1, sfa[im], sfb_q0);
    }
    m5_ldmatrix_x4(nb0_0, nb1_0, nb0_1, nb1_1, &s_x[x0 + 48u][m5_swiz_w64_u4(x0 + 48u, ldm_c4_half)]);
    #pragma unroll
    for (int im = 0; im < 4; ++im) {
        mma_m16n8k32_mxf8_ue8m0<B0, B0, 0u>(d0[im][4], d1[im][4], d2[im][4], d3[im][4], a0[im], a1[im], a2[im], a3[im], b0_0, b1_0, sfa[im], sfb_q1);
        mma_m16n8k32_mxf8_ue8m0<B0, B0, 1u>(d0[im][5], d1[im][5], d2[im][5], d3[im][5], a0[im], a1[im], a2[im], a3[im], b0_1, b1_1, sfa[im], sfb_q1);
    }
    const uint32_t c4x = 2u + ldm_c4_half;
    const uint32_t c4w = 2u + ldm_w_c4_off;
    m5_ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, &s_x[x0][m5_swiz_w64_u4(x0, c4x)]);
    #pragma unroll
    for (int im = 0; im < 4; ++im) {
        mma_m16n8k32_mxf8_ue8m0<B0, B0, 2u>(d0[im][6], d1[im][6], d2[im][6], d3[im][6], a0[im], a1[im], a2[im], a3[im], nb0_0, nb1_0, sfa[im], sfb_q1);
        mma_m16n8k32_mxf8_ue8m0<B0, B0, 3u>(d0[im][7], d1[im][7], d2[im][7], d3[im][7], a0[im], a1[im], a2[im], a3[im], nb0_1, nb1_1, sfa[im], sfb_q1);
        const uint32_t rw = ldm_w_row0 + (uint32_t)im * 16u;
        m5_ldmatrix_x4(a0[im], a1[im], a2[im], a3[im], &s_w[rw][m5_swiz_w64_u4(rw, c4w)]);
    }

    /* ks = 1 (B1) */
    m5_ldmatrix_x4(nb0_0, nb1_0, nb0_1, nb1_1, &s_x[x0 + 16u][m5_swiz_w64_u4(x0 + 16u, c4x)]);
    #pragma unroll
    for (int im = 0; im < 4; ++im) {
        mma_m16n8k32_mxf8_ue8m0<B1, B1, 0u>(d0[im][0], d1[im][0], d2[im][0], d3[im][0], a0[im], a1[im], a2[im], a3[im], b0_0, b1_0, sfa[im], sfb_q0);
        mma_m16n8k32_mxf8_ue8m0<B1, B1, 1u>(d0[im][1], d1[im][1], d2[im][1], d3[im][1], a0[im], a1[im], a2[im], a3[im], b0_1, b1_1, sfa[im], sfb_q0);
    }
    m5_ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, &s_x[x0 + 32u][m5_swiz_w64_u4(x0 + 32u, c4x)]);
    #pragma unroll
    for (int im = 0; im < 4; ++im) {
        mma_m16n8k32_mxf8_ue8m0<B1, B1, 2u>(d0[im][2], d1[im][2], d2[im][2], d3[im][2], a0[im], a1[im], a2[im], a3[im], nb0_0, nb1_0, sfa[im], sfb_q0);
        mma_m16n8k32_mxf8_ue8m0<B1, B1, 3u>(d0[im][3], d1[im][3], d2[im][3], d3[im][3], a0[im], a1[im], a2[im], a3[im], nb0_1, nb1_1, sfa[im], sfb_q0);
    }
    m5_ldmatrix_x4(nb0_0, nb1_0, nb0_1, nb1_1, &s_x[x0 + 48u][m5_swiz_w64_u4(x0 + 48u, c4x)]);
    #pragma unroll
    for (int im = 0; im < 4; ++im) {
        mma_m16n8k32_mxf8_ue8m0<B1, B1, 0u>(d0[im][4], d1[im][4], d2[im][4], d3[im][4], a0[im], a1[im], a2[im], a3[im], b0_0, b1_0, sfa[im], sfb_q1);
        mma_m16n8k32_mxf8_ue8m0<B1, B1, 1u>(d0[im][5], d1[im][5], d2[im][5], d3[im][5], a0[im], a1[im], a2[im], a3[im], b0_1, b1_1, sfa[im], sfb_q1);
    }
    #pragma unroll
    for (int im = 0; im < 4; ++im) {
        mma_m16n8k32_mxf8_ue8m0<B1, B1, 2u>(d0[im][6], d1[im][6], d2[im][6], d3[im][6], a0[im], a1[im], a2[im], a3[im], nb0_0, nb1_0, sfa[im], sfb_q1);
        mma_m16n8k32_mxf8_ue8m0<B1, B1, 3u>(d0[im][7], d1[im][7], d2[im][7], d3[im][7], a0[im], a1[im], a2[im], a3[im], nb0_1, nb1_1, sfa[im], sfb_q1);
    }
}

static constexpr uint32_t M5_MXFP8_TMA_SMEM_BYTES = 49216u;

/* 128-thread (2x2 warps, 64x64 warp tile -> 4.0 QMMA/LDSM) 3-stage Early-TMA 2-CTA/SM MXFP8 GEMM:
 * Achieves 185-206 TFLOP/s on high-entropy cold weights across ALL Nano shapes (REG<=205, STACK:0 LOCAL:0). */
template <bool ACCUMULATE, bool ST_CS, bool FUSE_RELU2 = false>
__global__ void __launch_bounds__(128, 2) k_m5_mxfp8_omma_tma_128t_128x128x64(
    const __grid_constant__ CUtensorMap tmapW,
    const __grid_constant__ CUtensorMap tmapX,
    const uint32_t* __restrict__ W_sf_T,
    const uint32_t* __restrict__ X_sf_T,
    __nv_bfloat16* __restrict__ Y,
    uint32_t M, uint32_t N, uint32_t K,
    uint32_t pdl_flags = 0u,
    const uint8_t* __restrict__ X_disc = nullptr,
    uint32_t* __restrict__ d_bn_done = nullptr,
    float relu2_clamp = 0.0f,
    bool use_snkx = false)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint32_t bm_idx, bn_idx;
    if (use_snkx) m5_dense_cta_swizzle_snkx(M, N, K, bm_idx, bn_idx);
    else          m5_mxfp8_cta_swizzle_tma(M, N, K, bm_idx, bn_idx);

    const uint32_t bm0  = bm_idx * 128u;
    const uint32_t bn0  = bn_idx * 128u;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t wm   = warp >> 1;
    const uint32_t wn   = warp & 1u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    extern __shared__ __align__(1024) uint8_t dsm[];
    struct Sm {
        union {
            struct {
                alignas(128) uint4 s_x[3][128][4];
                alignas(128) uint4 s_w[3][128][4];
            } p;
            alignas(128) __nv_bfloat16 s_out[128][136];
        } u;
        uint64_t mb[3];
        uint32_t s_is_last;
    };
    Sm& sm = *reinterpret_cast<Sm*>(dsm);

    const uint32_t n_k64  = K >> 6;
    const bool     use_h1 = (!use_snkx) && (M >= 3072u && N >= 2048u && K <= 4096u);
    const uint64_t h_ef   = (tid == 0u && use_h1) ? l2_evict_first_policy() : 0ull;
    const uint64_t h_el   = (tid == 0u && use_h1) ? m5_l2_evict_last_policy() : 0ull;

    if (tid == 0u) {
        m5_mbar_init(&sm.mb[0], 1u);
        m5_mbar_init(&sm.mb[1], 1u);
        m5_mbar_init(&sm.mb[2], 1u);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        /* Overlap k=0 weight TMA load with upstream quant kernel tail via SM121 PDL! */
        if (n_k64 > 0u) {
            m5_mbar_expect_tx(&sm.mb[0], 16384u);
            if (use_h1) {
                m5_tma_load_2d_hint(&sm.u.p.s_w[0][0][0], &tmapW, &sm.mb[0], 0, (int32_t)bm0, h_ef);
            } else {
                m5_tma_load_2d(&sm.u.p.s_w[0][0][0], &tmapW, &sm.mb[0], 0, (int32_t)bm0);
            }
        }
    }
    __syncthreads();

    m5_pdl_wait(pdl_flags);

    auto issue_tma = [&](uint32_t st, uint32_t k64) {
        if (tid == 0u) {
            m5_mbar_expect_tx(&sm.mb[st], 16384u);
            if (use_h1) {
                m5_tma_load_2d_hint(&sm.u.p.s_x[st][0][0], &tmapX, &sm.mb[st], (int32_t)(k64 << 6), (int32_t)bn0, h_el);
                m5_tma_load_2d_hint(&sm.u.p.s_w[st][0][0], &tmapW, &sm.mb[st], (int32_t)(k64 << 6), (int32_t)bm0, h_ef);
            } else {
                m5_tma_load_2d(&sm.u.p.s_x[st][0][0], &tmapX, &sm.mb[st], (int32_t)(k64 << 6), (int32_t)bn0);
                m5_tma_load_2d(&sm.u.p.s_w[st][0][0], &tmapW, &sm.mb[st], (int32_t)(k64 << 6), (int32_t)bm0);
            }
        }
    };
    if (n_k64 > 0u && tid == 0u) {
        if (use_h1) {
            m5_tma_load_2d_hint(&sm.u.p.s_x[0][0][0], &tmapX, &sm.mb[0], 0, (int32_t)bn0, h_el);
        } else {
            m5_tma_load_2d(&sm.u.p.s_x[0][0][0], &tmapX, &sm.mb[0], 0, (int32_t)bn0);
        }
    }
    if (n_k64 > 1u) issue_tma(1u, 1u);

    float d0[4][8], d1[4][8], d2[4][8], d3[4][8];
    #pragma unroll
    for (int im = 0; im < 4; ++im) {
        #pragma unroll
        for (int in = 0; in < 8; ++in) {
            d0[im][in] = 0.0f; d1[im][in] = 0.0f; d2[im][in] = 0.0f; d3[im][in] = 0.0f;
        }
    }

    const bool     wn_active     = (bn0 + wn * 64u < N);
    const uint32_t ldm_tok_local = (lane & 7u) + ((lane >> 4) * 8u);
    const uint32_t ldm_c4_half   = (lane >> 3) & 1u;
    const uint32_t ldm_w_row0    = wm * 64u + (lane & 15u);
    const uint32_t ldm_w_c4_off  = (lane >> 4) & 1u;
    const uint32_t r0            = bm0 + wm * 64u + g + ((t & 1u) ? 8u : 0u);
    const uint32_t t0            = bn0 + wn * 64u + t * 8u + g;
    const uint32_t t1            = t0 + 32u;
    const bool     vt            = (t < 2u);
    const uint32_t x0            = wn * 64u + ldm_tok_local;

    uint32_t sfa0 = (n_k64 > 0u && vt && r0 < M)       ? m5_pdl_ld_u32(&W_sf_T[r0])       : 0u;
    uint32_t sfa1 = (n_k64 > 0u && vt && r0 + 16u < M) ? m5_pdl_ld_u32(&W_sf_T[r0 + 16u]) : 0u;
    uint32_t sfa2 = (n_k64 > 0u && vt && r0 + 32u < M) ? m5_pdl_ld_u32(&W_sf_T[r0 + 32u]) : 0u;
    uint32_t sfa3 = (n_k64 > 0u && vt && r0 + 48u < M) ? m5_pdl_ld_u32(&W_sf_T[r0 + 48u]) : 0u;
    uint32_t sfb0 = (n_k64 > 0u && t0 < N)             ? m5_pdl_ld_u32(&X_sf_T[t0])       : 0u;
    uint32_t sfb1 = (n_k64 > 0u && t1 < N)             ? m5_pdl_ld_u32(&X_sf_T[t1])       : 0u;

    uint32_t st      = 0u;
    uint32_t ph_mask = 0u;
    for (uint32_t k64 = 0u; k64 < n_k64; k64 += 2u) {
        const uint32_t st1 = (st + 1u == 3u) ? 0u : (st + 1u);
        const uint32_t st2 = (st1 + 1u == 3u) ? 0u : (st1 + 1u);
        /* Early TMA issue on guaranteed-free st2 before waiting on st! */
        if (k64 + 2u < n_k64) issue_tma(st2, k64 + 2u);
        m5_mbar_wait(&sm.mb[st], (ph_mask >> st) & 1u);
        ph_mask ^= (1u << st);

        if (wn_active) {
            m5_mxfp8_compute_k64_128t<0u, 1u>(
                d0, d1, d2, d3, sm.u.p.s_w[st], sm.u.p.s_x[st],
                ldm_w_row0, ldm_w_c4_off, x0, ldm_c4_half,
                sfa0, sfa1, sfa2, sfa3, sfb0, sfb1);
        }
        __syncthreads();

        if (k64 + 1u < n_k64) {
            if (k64 + 3u < n_k64) issue_tma(st, k64 + 3u);
            m5_mbar_wait(&sm.mb[st1], (ph_mask >> st1) & 1u);
            ph_mask ^= (1u << st1);

            const size_t   nk128 = (size_t)((k64 + 2u) >> 1);
            const bool     has_n = (k64 + 2u < n_k64);
            const uint32_t n0    = (has_n && vt && r0 < M)       ? m5_pdl_ld_u32(&W_sf_T[nk128 * M + r0])       : 0u;
            const uint32_t n1    = (has_n && vt && r0 + 16u < M) ? m5_pdl_ld_u32(&W_sf_T[nk128 * M + r0 + 16u]) : 0u;
            const uint32_t n2    = (has_n && vt && r0 + 32u < M) ? m5_pdl_ld_u32(&W_sf_T[nk128 * M + r0 + 32u]) : 0u;
            const uint32_t n3    = (has_n && vt && r0 + 48u < M) ? m5_pdl_ld_u32(&W_sf_T[nk128 * M + r0 + 48u]) : 0u;
            const uint32_t nb0   = (has_n && t0 < N)             ? m5_pdl_ld_u32(&X_sf_T[nk128 * N + t0])       : 0u;
            const uint32_t nb1   = (has_n && t1 < N)             ? m5_pdl_ld_u32(&X_sf_T[nk128 * N + t1])       : 0u;
            if (wn_active) {
                m5_mxfp8_compute_k64_128t<2u, 3u>(
                    d0, d1, d2, d3, sm.u.p.s_w[st1], sm.u.p.s_x[st1],
                    ldm_w_row0, ldm_w_c4_off, x0, ldm_c4_half,
                    sfa0, sfa1, sfa2, sfa3, sfb0, sfb1);
            }
            __syncthreads();
            sfa0 = n0; sfa1 = n1; sfa2 = n2; sfa3 = n3; sfb0 = nb0; sfb1 = nb1;
        }
        st = st2;
    }

    if (tid == 0u) {
        sm.s_is_last = (d_bn_done != nullptr &&
                        m5_atom_global_acq_rel_add_u32(&d_bn_done[bn_idx], 1u) == (gridDim.x - 1u)) ? 1u : 0u;
    }
    if constexpr (ACCUMULATE) {
        const uint64_t y_ef_pol = ST_CS ? l2_evict_first_policy() : 0ull;
        #pragma unroll
        for (uint32_t it = 0u; it < 16u; ++it) {
            const uint32_t idx = tid + it * 128u;
            const uint32_t tok = idx >> 4;
            const uint32_t c8  = idx & 15u;
            const uint32_t gt  = bn0 + tok;
            const uint32_t gm  = bm0 + c8 * 8u;
            if (gt < N) {
                if (((M & 7u) == 0u) && (gm + 8u <= M)) {
                    const uint4* ysrc = reinterpret_cast<const uint4*>(Y + (size_t)gt * M + gm);
                    *reinterpret_cast<uint4*>(&sm.u.s_out[tok][c8 * 8u]) =
                        ST_CS ? ld_evict_first_u4(ysrc, y_ef_pol) : *ysrc;
                } else if (gm < M) {
                    #pragma unroll 1
                    for (uint32_t j = 0u; j < 8u && gm + j < M; ++j) {
                        sm.u.s_out[tok][c8 * 8u + j] = Y[(size_t)gt * M + gm + j];
                    }
                }
            }
        }
        __syncthreads();
    }

    if (wn_active) {
        #pragma unroll
        for (uint32_t im = 0u; im < 4u; ++im) {
            const uint32_t rr0 = wm * 64u + im * 16u + g;
            const uint32_t rr1 = rr0 + 8u;
            const uint32_t gr0 = bm0 + rr0;
            const uint32_t gr1 = bm0 + rr1;
            #pragma unroll
            for (uint32_t in = 0u; in < 8u; ++in) {
                const uint32_t ta = wn * 64u + in * 8u + t * 2u;
                const uint32_t tb = ta + 1u;
                float v0 = d0[im][in], v1 = d1[im][in], v2 = d2[im][in], v3 = d3[im][in];
                if constexpr (ACCUMULATE) {
                    const uint32_t gta = bn0 + ta;
                    const uint32_t gtb = bn0 + tb;
                    if (gta < N) {
                        if (gr0 < M) v0 += __bfloat162float(sm.u.s_out[ta][rr0]);
                        if (gr1 < M) v2 += __bfloat162float(sm.u.s_out[ta][rr1]);
                    }
                    if (gtb < N) {
                        if (gr0 < M) v1 += __bfloat162float(sm.u.s_out[tb][rr0]);
                        if (gr1 < M) v3 += __bfloat162float(sm.u.s_out[tb][rr1]);
                    }
                }
                sm.u.s_out[ta][rr0] = __float2bfloat16_rn(v0);
                sm.u.s_out[ta][rr1] = __float2bfloat16_rn(v2);
                sm.u.s_out[tb][rr0] = __float2bfloat16_rn(v1);
                sm.u.s_out[tb][rr1] = __float2bfloat16_rn(v3);
            }
        }
    }
    __syncthreads();

    const float    inv_clamp = (FUSE_RELU2 && relu2_clamp > 0.0f) ? fast_rcp_f32(relu2_clamp) : 0.0f;
    const uint64_t y_ef_pol  = ST_CS ? l2_evict_first_policy() : 0ull;
    const bool     vec256_ok = ((M & 15u) == 0u) && ((((uintptr_t)Y) & 31u) == 0u);
    if (vec256_ok) {
        #pragma unroll
        for (uint32_t it = 0u; it < 8u; ++it) {
            const uint32_t idx = tid + it * 128u;
            const uint32_t tok = idx >> 3;
            const uint32_t c16 = idx & 7u;
            const uint32_t gt  = bn0 + tok;
            const uint32_t gm  = bm0 + c16 * 16u;
            if (gt < N && gm + 16u <= M) {
                uint4 lo = *reinterpret_cast<const uint4*>(&sm.u.s_out[tok][c16 * 16u]);
                uint4 hi = *reinterpret_cast<const uint4*>(&sm.u.s_out[tok][c16 * 16u + 8u]);
                if constexpr (FUSE_RELU2) {
                    lo = m5_bf16x8_fast_clamped_relu2(lo, relu2_clamp, inv_clamp);
                    hi = m5_bf16x8_fast_clamped_relu2(hi, relu2_clamp, inv_clamp);
                }
                __nv_bfloat16* dst = Y + (size_t)gt * M + gm;
                if constexpr (ST_CS) {
                    m5_st_ef_256b(dst, y_ef_pol, lo, hi);
                } else {
                    uint4* d4 = reinterpret_cast<uint4*>(dst);
                    d4[0] = lo;
                    d4[1] = hi;
                }
            }
        }
    } else {
        #pragma unroll
        for (uint32_t it = 0u; it < 16u; ++it) {
            const uint32_t idx = tid + it * 128u;
            const uint32_t tok = idx >> 4;
            const uint32_t c8  = idx & 15u;
            const uint32_t gt  = bn0 + tok;
            const uint32_t gm  = bm0 + c8 * 8u;
            if (gt < N) {
                if (((M & 7u) == 0u) && (gm + 8u <= M)) {
                    uint4 v = *reinterpret_cast<const uint4*>(&sm.u.s_out[tok][c8 * 8u]);
                    if constexpr (FUSE_RELU2) {
                        v = m5_bf16x8_fast_clamped_relu2(v, relu2_clamp, inv_clamp);
                    }
                    if constexpr (ST_CS) {
                        m5_st_cs_u4(Y + (size_t)gt * M + gm, v);
                    } else {
                        *reinterpret_cast<uint4*>(Y + (size_t)gt * M + gm) = v;
                    }
                } else if (gm < M) {
                    #pragma unroll 1
                    for (uint32_t j = 0u; j < 8u && gm + j < M; ++j) {
                        __nv_bfloat16 val = sm.u.s_out[tok][c8 * 8u + j];
                        if constexpr (FUSE_RELU2) {
                            val = __float2bfloat16_rn(
                                m5_fast_clamped_relu2(__bfloat162float(val), relu2_clamp, inv_clamp));
                        }
                        Y[(size_t)gt * M + gm + j] = val;
                    }
                }
            }
        }
    }
    /* Zero-extra-barrier last-CTA L2 discard of dead dirty X_e4m3 slice for bn_idx. */
    if (sm.s_is_last && X_disc != nullptr && ((((uintptr_t)X_disc) & 127u) == 0u) && bn0 < N) {
        const uint32_t rows    = (N - bn0 < 128u) ? (N - bn0) : 128u;
        const uint32_t n_lines = (uint32_t)(((size_t)rows * (size_t)K) >> 7);
        const uint8_t* xb      = X_disc + (size_t)bn0 * (size_t)K;
        #pragma unroll 4
        for (uint32_t li = tid; li < n_lines; li += 128u) {
            l2_discard_128b(xb + (size_t)li * 128u);
        }
    }
#else
    (void)tmapW; (void)tmapX; (void)W_sf_T; (void)X_sf_T; (void)Y; (void)M; (void)N; (void)K;
    (void)pdl_flags; (void)X_disc; (void)d_bn_done; (void)relu2_clamp; (void)use_snkx;
#endif
}

/* ============================================================================
 * 1B. Native SM121 NVFP4 (OMMA.SF.16864, scale_vec::4X, ue4m3 block-16)
 *     Zero-cuBLASLt, Zero-BF16-Staging Early-TMA Dense Prefill GEMM
 * ============================================================================ */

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

/* Native SM121 8x FP32 -> packed 32-bit E2M1x8 via 4x cvt.rn.satfinite.e2m1x2.f32. */
__device__ __forceinline__ uint32_t m5_f32x8_to_e2m1x8(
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

/* Native SM121 branchless FP32 (>= 0) -> UE4M3 scale byte (1x cvt.rn.satfinite.e4m3x2.f32, clamps >448 to 0x7E). */
__device__ __forceinline__ uint8_t m5_f32_to_ue4m3_fast(float v)
{
    uint16_t h;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %1;" : "=h"(h) : "f"(v));
    return (uint8_t)(h & 0x7Fu);
}

/* Wave 23A: Block-16 Randomized Hadamard Transform (WHT-16 / DENSEW4R1) in-register helpers.
 * Matches kernels_core.cu m5_rht16_inreg_f32 bit-for-bit. */
__device__ __forceinline__ float m5_pf_wht16_apply_sign_f32(float v, uint32_t col, uint32_t seed) {
    uint32_t h = (col ^ seed) * 0x27D4EB2Du;
    h ^= (h >> 15);
    return __uint_as_float(__float_as_uint(v) ^ (h << 31));
}

__device__ __forceinline__ void m5_pf_wht16_bfly(float& a, float& b) {
    const float s = a + b;
    const float d = a - b;
    a = s;
    b = d;
}

template <bool APPLY_SCALE = true>
__device__ __forceinline__ void m5_pf_rht16_inreg_f32(
    float& v0,  float& v1,  float& v2,  float& v3,
    float& v4,  float& v5,  float& v6,  float& v7,
    float& v8,  float& v9,  float& v10, float& v11,
    float& v12, float& v13, float& v14, float& v15,
    uint32_t k_base,
    uint32_t seed)
{
    v0  = m5_pf_wht16_apply_sign_f32(v0,  k_base +  0u, seed);
    v1  = m5_pf_wht16_apply_sign_f32(v1,  k_base +  1u, seed);
    v2  = m5_pf_wht16_apply_sign_f32(v2,  k_base +  2u, seed);
    v3  = m5_pf_wht16_apply_sign_f32(v3,  k_base +  3u, seed);
    v4  = m5_pf_wht16_apply_sign_f32(v4,  k_base +  4u, seed);
    v5  = m5_pf_wht16_apply_sign_f32(v5,  k_base +  5u, seed);
    v6  = m5_pf_wht16_apply_sign_f32(v6,  k_base +  6u, seed);
    v7  = m5_pf_wht16_apply_sign_f32(v7,  k_base +  7u, seed);
    v8  = m5_pf_wht16_apply_sign_f32(v8,  k_base +  8u, seed);
    v9  = m5_pf_wht16_apply_sign_f32(v9,  k_base +  9u, seed);
    v10 = m5_pf_wht16_apply_sign_f32(v10, k_base + 10u, seed);
    v11 = m5_pf_wht16_apply_sign_f32(v11, k_base + 11u, seed);
    v12 = m5_pf_wht16_apply_sign_f32(v12, k_base + 12u, seed);
    v13 = m5_pf_wht16_apply_sign_f32(v13, k_base + 13u, seed);
    v14 = m5_pf_wht16_apply_sign_f32(v14, k_base + 14u, seed);
    v15 = m5_pf_wht16_apply_sign_f32(v15, k_base + 15u, seed);

    m5_pf_wht16_bfly(v0,  v1);  m5_pf_wht16_bfly(v2,  v3);  m5_pf_wht16_bfly(v4,  v5);  m5_pf_wht16_bfly(v6,  v7);
    m5_pf_wht16_bfly(v8,  v9);  m5_pf_wht16_bfly(v10, v11); m5_pf_wht16_bfly(v12, v13); m5_pf_wht16_bfly(v14, v15);
    m5_pf_wht16_bfly(v0,  v2);  m5_pf_wht16_bfly(v1,  v3);  m5_pf_wht16_bfly(v4,  v6);  m5_pf_wht16_bfly(v5,  v7);
    m5_pf_wht16_bfly(v8,  v10); m5_pf_wht16_bfly(v9,  v11); m5_pf_wht16_bfly(v12, v14); m5_pf_wht16_bfly(v13, v15);
    m5_pf_wht16_bfly(v0,  v4);  m5_pf_wht16_bfly(v1,  v5);  m5_pf_wht16_bfly(v2,  v6);  m5_pf_wht16_bfly(v3,  v7);
    m5_pf_wht16_bfly(v8,  v12); m5_pf_wht16_bfly(v9,  v13); m5_pf_wht16_bfly(v10, v14); m5_pf_wht16_bfly(v11, v15);
    m5_pf_wht16_bfly(v0,  v8);  m5_pf_wht16_bfly(v1,  v9);  m5_pf_wht16_bfly(v2,  v10); m5_pf_wht16_bfly(v3,  v11);
    m5_pf_wht16_bfly(v4,  v12); m5_pf_wht16_bfly(v5,  v13); m5_pf_wht16_bfly(v6,  v14); m5_pf_wht16_bfly(v7,  v15);

    if constexpr (APPLY_SCALE) {
        v0  *= 0.25f; v1  *= 0.25f; v2  *= 0.25f; v3  *= 0.25f;
        v4  *= 0.25f; v5  *= 0.25f; v6  *= 0.25f; v7  *= 0.25f;
        v8  *= 0.25f; v9  *= 0.25f; v10 *= 0.25f; v11 *= 0.25f;
        v12 *= 0.25f; v13 *= 0.25f; v14 *= 0.25f; v15 *= 0.25f;
    }
}

/* Inverse B16-RHT: R_16^{-1} = diag(sign) * (1/4 H_16) (with 0.25f folded into caller's scale). */
__device__ __forceinline__ void m5_pf_irht16_inreg_f32_unscaled(
    float& v0,  float& v1,  float& v2,  float& v3,
    float& v4,  float& v5,  float& v6,  float& v7,
    float& v8,  float& v9,  float& v10, float& v11,
    float& v12, float& v13, float& v14, float& v15,
    uint32_t k_base,
    uint32_t seed)
{
    m5_pf_wht16_bfly(v0,  v1);  m5_pf_wht16_bfly(v2,  v3);  m5_pf_wht16_bfly(v4,  v5);  m5_pf_wht16_bfly(v6,  v7);
    m5_pf_wht16_bfly(v8,  v9);  m5_pf_wht16_bfly(v10, v11); m5_pf_wht16_bfly(v12, v13); m5_pf_wht16_bfly(v14, v15);
    m5_pf_wht16_bfly(v0,  v2);  m5_pf_wht16_bfly(v1,  v3);  m5_pf_wht16_bfly(v4,  v6);  m5_pf_wht16_bfly(v5,  v7);
    m5_pf_wht16_bfly(v8,  v10); m5_pf_wht16_bfly(v9,  v11); m5_pf_wht16_bfly(v12, v14); m5_pf_wht16_bfly(v13, v15);
    m5_pf_wht16_bfly(v0,  v4);  m5_pf_wht16_bfly(v1,  v5);  m5_pf_wht16_bfly(v2,  v6);  m5_pf_wht16_bfly(v3,  v7);
    m5_pf_wht16_bfly(v8,  v12); m5_pf_wht16_bfly(v9,  v13); m5_pf_wht16_bfly(v10, v14); m5_pf_wht16_bfly(v11, v15);
    m5_pf_wht16_bfly(v0,  v8);  m5_pf_wht16_bfly(v1,  v9);  m5_pf_wht16_bfly(v2,  v10); m5_pf_wht16_bfly(v3,  v11);
    m5_pf_wht16_bfly(v4,  v12); m5_pf_wht16_bfly(v5,  v13); m5_pf_wht16_bfly(v6,  v14); m5_pf_wht16_bfly(v7,  v15);

    v0  = m5_pf_wht16_apply_sign_f32(v0,  k_base +  0u, seed);
    v1  = m5_pf_wht16_apply_sign_f32(v1,  k_base +  1u, seed);
    v2  = m5_pf_wht16_apply_sign_f32(v2,  k_base +  2u, seed);
    v3  = m5_pf_wht16_apply_sign_f32(v3,  k_base +  3u, seed);
    v4  = m5_pf_wht16_apply_sign_f32(v4,  k_base +  4u, seed);
    v5  = m5_pf_wht16_apply_sign_f32(v5,  k_base +  5u, seed);
    v6  = m5_pf_wht16_apply_sign_f32(v6,  k_base +  6u, seed);
    v7  = m5_pf_wht16_apply_sign_f32(v7,  k_base +  7u, seed);
    v8  = m5_pf_wht16_apply_sign_f32(v8,  k_base +  8u, seed);
    v9  = m5_pf_wht16_apply_sign_f32(v9,  k_base +  9u, seed);
    v10 = m5_pf_wht16_apply_sign_f32(v10, k_base + 10u, seed);
    v11 = m5_pf_wht16_apply_sign_f32(v11, k_base + 11u, seed);
    v12 = m5_pf_wht16_apply_sign_f32(v12, k_base + 12u, seed);
    v13 = m5_pf_wht16_apply_sign_f32(v13, k_base + 13u, seed);
    v14 = m5_pf_wht16_apply_sign_f32(v14, k_base + 14u, seed);
    v15 = m5_pf_wht16_apply_sign_f32(v15, k_base + 15u, seed);
}

__device__ __forceinline__ void m5_pf_unpack_bf16x16_f32(
    const uint4& u0, const uint4& u1,
    float& v0,  float& v1,  float& v2,  float& v3,
    float& v4,  float& v5,  float& v6,  float& v7,
    float& v8,  float& v9,  float& v10, float& v11,
    float& v12, float& v13, float& v14, float& v15)
{
    v0  = bf16x2_lo_f32(u0.x); v1  = bf16x2_hi_f32(u0.x);
    v2  = bf16x2_lo_f32(u0.y); v3  = bf16x2_hi_f32(u0.y);
    v4  = bf16x2_lo_f32(u0.z); v5  = bf16x2_hi_f32(u0.z);
    v6  = bf16x2_lo_f32(u0.w); v7  = bf16x2_hi_f32(u0.w);
    v8  = bf16x2_lo_f32(u1.x); v9  = bf16x2_hi_f32(u1.x);
    v10 = bf16x2_lo_f32(u1.y); v11 = bf16x2_hi_f32(u1.y);
    v12 = bf16x2_lo_f32(u1.z); v13 = bf16x2_hi_f32(u1.z);
    v14 = bf16x2_lo_f32(u1.w); v15 = bf16x2_hi_f32(u1.w);
}

/* Single-pass per-token dynamic x_scale2[tok] 2-term residual NVFP4 (block-16, ue4m3) activation quantizer.
 * When TOK_BLK == 8 (T >= 512, n_blk16 <= NT), each CTA processes 8 tokens and stages X_sf_2t_T in SMEM
 * to emit 100% coalesced 128B L2 cache lines (eliminating 8x scatter write amplification on K/128 * T).
 * When WHT16 == true, fuses in-register block-16 WHT-16 (folding 0.25f into X_scale2[tok]) with zero extra DRAM traffic. */
template <uint32_t NT, uint32_t TOK_BLK = 1u, bool WHT16 = false>
__global__ void __launch_bounds__(NT) k_m5_quant_bf16_to_nvfp4_2term(
    const __nv_bfloat16* __restrict__ X,
    uint8_t* __restrict__ X_q_hi,
    uint8_t* __restrict__ X_q_lo,
    uint4* __restrict__ X_sf_2t_T,
    float* __restrict__ X_scale2,
    uint32_t T, uint32_t K,
    uint32_t pdl_flags = 0u,
    uint32_t* __restrict__ d_bn_done = nullptr,
    uint32_t n_bn_tiles = 0u,
    uint32_t wht16_seed = 0u)
{
    if (d_bn_done != nullptr && blockIdx.x == 0u) {
        for (uint32_t i = threadIdx.x; i < n_bn_tiles; i += NT) d_bn_done[i] = 0u;
    }
    const uint32_t tok_base = blockIdx.x * TOK_BLK;
    if (tok_base >= T) {
        m5_pdl_wait(pdl_flags);
        m5_pdl_signal(pdl_flags);
        return;
    }
    const uint32_t tid     = threadIdx.x;
    const uint32_t n_blk16 = K >> 4;
    const uint64_t ef_pol  = l2_evict_first_policy();
    const bool     a32     = ((((uintptr_t)X) & 31u) == 0u);

    static constexpr uint32_t NWARPS   = NT >> 5;
    static constexpr uint32_t MAX_K128 = (TOK_BLK > 1u) ? (NT >> 3) : 1u;
    __shared__ float s_wmax[NWARPS];
    __shared__ uint4 s_sf[MAX_K128][TOK_BLK];

    auto quant_f32_blk16_2t = [&](float v0,  float v1,  float v2,  float v3,
                                  float v4,  float v5,  float v6,  float v7,
                                  float v8,  float v9,  float v10, float v11,
                                  float v12, float v13, float v14, float v15,
                                  float bmax_hi, float raw_s2, float inv_xs2_div6,
                                  uint2& qh, uint2& ql, uint8_t& sf_hi, uint8_t& sf_lo) __attribute__((always_inline)) {
        qh = make_uint2(0u, 0u);
        ql = make_uint2(0u, 0u);
        sf_hi = 0u;
        sf_lo = 0u;
        if (!(bmax_hi > 0.0f)) return;

        sf_hi = m5_f32_to_ue4m3_fast(bmax_hi * inv_xs2_div6);
        const float eff_s = m5_e4m3_to_f32(sf_hi) * raw_s2;
        const float inv_s = (eff_s > 0.0f) ? fast_rcp_f32(eff_s) : 0.0f;
        qh.x = m5_f32x8_to_e2m1x8(v0 * inv_s, v1 * inv_s, v2 * inv_s, v3 * inv_s,
                                  v4 * inv_s, v5 * inv_s, v6 * inv_s, v7 * inv_s);
        qh.y = m5_f32x8_to_e2m1x8(v8 * inv_s, v9 * inv_s, v10 * inv_s, v11 * inv_s,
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
            sf_lo = m5_f32_to_ue4m3_fast(bmax_lo * inv_xs2_div6);
            const float eff_sl = m5_e4m3_to_f32(sf_lo) * raw_s2;
            const float inv_sl = (eff_sl > 0.0f) ? fast_rcp_f32(eff_sl) : 0.0f;
            ql.x = m5_f32x8_to_e2m1x8(v0 * inv_sl, v1 * inv_sl, v2 * inv_sl, v3 * inv_sl,
                                      v4 * inv_sl, v5 * inv_sl, v6 * inv_sl, v7 * inv_sl);
            ql.y = m5_f32x8_to_e2m1x8(v8 * inv_sl, v9 * inv_sl, v10 * inv_sl, v11 * inv_sl,
                                      v12 * inv_sl, v13 * inv_sl, v14 * inv_sl, v15 * inv_sl);
        }
    };

    if (n_blk16 <= NT) {
        const uint32_t tok_cnt = (tok_base + TOK_BLK <= T) ? TOK_BLK : (T - tok_base);
        const bool     active  = (tid < n_blk16);
        for (uint32_t ti = 0u; ti < tok_cnt; ++ti) {
            const uint32_t       tok   = tok_base + ti;
            const __nv_bfloat16* x_row = X + (size_t)tok * K;
            uint4 u0 = make_uint4(0u, 0u, 0u, 0u);
            uint4 u1 = make_uint4(0u, 0u, 0u, 0u);
            float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
            float v4 = 0.0f, v5 = 0.0f, v6 = 0.0f, v7 = 0.0f;
            float v8 = 0.0f, v9 = 0.0f, v10 = 0.0f, v11 = 0.0f;
            float v12 = 0.0f, v13 = 0.0f, v14 = 0.0f, v15 = 0.0f;
            float bmax_hi = 0.0f;
            if (active) {
                const uint4* src = reinterpret_cast<const uint4*>(x_row + (size_t)tid * 16u);
                if (a32) {
                    m5_ld_evict_first_256b(src, ef_pol, u0, u1);
                } else {
                    u0 = ld_evict_first_u4(src, ef_pol);
                    u1 = ld_evict_first_u4(src + 1, ef_pol);
                }
                if constexpr (WHT16) {
                    m5_pf_unpack_bf16x16_f32(u0, u1, v0, v1, v2, v3, v4, v5, v6, v7,
                                             v8, v9, v10, v11, v12, v13, v14, v15);
                    m5_pf_rht16_inreg_f32<false>(v0, v1, v2, v3, v4, v5, v6, v7,
                                                 v8, v9, v10, v11, v12, v13, v14, v15,
                                                 tid << 4, wht16_seed);
                    const float m0 = fmaxf(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))),
                                           fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7))));
                    const float m1 = fmaxf(fmaxf(fmaxf(fabsf(v8), fabsf(v9)), fmaxf(fabsf(v10), fabsf(v11))),
                                           fmaxf(fmaxf(fabsf(v12), fabsf(v13)), fmaxf(fabsf(v14), fabsf(v15))));
                    bmax_hi = fmaxf(m0, m1);
                } else {
                    const uint32_t m0 = m5_bf16x2_max(m5_bf16x2_absmax(u0.x, u0.y), m5_bf16x2_absmax(u0.z, u0.w));
                    const uint32_t m1 = m5_bf16x2_max(m5_bf16x2_absmax(u1.x, u1.y), m5_bf16x2_absmax(u1.z, u1.w));
                    const uint32_t mm = m5_bf16x2_max(m0, m1);
                    bmax_hi = fmaxf(bf16x2_lo_f32(mm), bf16x2_hi_f32(mm));
                }
            }

            if constexpr (TOK_BLK > 1u) {
                if (ti > 0u) __syncthreads();
            }
            const float wmax = warp_max(bmax_hi);
            if ((tid & 31u) == 0u) s_wmax[tid >> 5] = wmax;
            __syncthreads();
            float tok_amax = 0.0f;
            #pragma unroll
            for (uint32_t w = 0u; w < NWARPS; ++w) tok_amax = fmaxf(tok_amax, s_wmax[w]);

            const float raw_s2       = (tok_amax > 0.0f) ? (tok_amax * (1.0f / (448.0f * 6.0f))) : 1.0f;
            const float inv_xs2_div6 = (tok_amax > 0.0f) ? (448.0f * fast_rcp_f32(tok_amax)) : 0.0f;
            if (tid == 0u) X_scale2[tok] = WHT16 ? (raw_s2 * 0.25f) : raw_s2;

            uint8_t sf_hi = 0u, sf_lo = 0u;
            if (active) {
                uint2 qh, ql;
                if constexpr (!WHT16) {
                    m5_pf_unpack_bf16x16_f32(u0, u1, v0, v1, v2, v3, v4, v5, v6, v7,
                                             v8, v9, v10, v11, v12, v13, v14, v15);
                }
                quant_f32_blk16_2t(v0, v1, v2, v3, v4, v5, v6, v7,
                                   v8, v9, v10, v11, v12, v13, v14, v15,
                                   bmax_hi, raw_s2, inv_xs2_div6, qh, ql, sf_hi, sf_lo);
                const size_t q_off = (size_t)tok * (K >> 1) + (size_t)tid * 8u;
                m5_st_na_u2(X_q_hi + q_off, qh);
                m5_st_na_u2(X_q_lo + q_off, ql);
            }

            const uint32_t hi_u = (uint32_t)sf_hi;
            const uint32_t h01  = hi_u | (__shfl_xor_sync(0xffffffffu, hi_u, 1) << 8);
            const uint32_t h03  = h01  | (__shfl_xor_sync(0xffffffffu, h01,  2) << 16);
            const uint32_t h47  = __shfl_xor_sync(0xffffffffu, h03, 4);
            const uint32_t lo_u = (uint32_t)sf_lo;
            const uint32_t l01  = lo_u | (__shfl_xor_sync(0xffffffffu, lo_u, 1) << 8);
            const uint32_t l03  = l01  | (__shfl_xor_sync(0xffffffffu, l01,  2) << 16);
            const uint32_t l47  = __shfl_xor_sync(0xffffffffu, l03, 4);
            if (active && (tid & 7u) == 0u) {
                const uint32_t k128 = tid >> 3;
                if constexpr (TOK_BLK > 1u) {
                    s_sf[k128][ti] = make_uint4(h03, h47, l03, l47);
                } else {
                    X_sf_2t_T[(size_t)k128 * T + tok] = make_uint4(h03, h47, l03, l47);
                }
            }
        }
        if constexpr (TOK_BLK > 1u) {
            __syncthreads();
            const uint32_t n_k128   = K >> 7;
            const uint32_t total_sf = n_k128 * TOK_BLK;
            for (uint32_t idx = tid; idx < total_sf; idx += NT) {
                const uint32_t k128 = idx / TOK_BLK;
                const uint32_t ti   = idx - k128 * TOK_BLK;
                if (ti < tok_cnt) {
                    X_sf_2t_T[(size_t)k128 * T + (tok_base + ti)] = s_sf[k128][ti];
                }
            }
        }
    } else if constexpr (NT == 256u && TOK_BLK == 1u) {
        const uint32_t       tok   = tok_base;
        const __nv_bfloat16* x_row = X + (size_t)tok * K;
        float tmax = 0.0f;
        for (uint32_t b = tid; b < n_blk16; b += NT) {
            const uint4* src = reinterpret_cast<const uint4*>(x_row + (size_t)b * 16u);
            const uint4 u0 = src[0];
            const uint4 u1 = src[1];
            if constexpr (WHT16) {
                float v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15;
                m5_pf_unpack_bf16x16_f32(u0, u1, v0, v1, v2, v3, v4, v5, v6, v7,
                                         v8, v9, v10, v11, v12, v13, v14, v15);
                m5_pf_rht16_inreg_f32<false>(v0, v1, v2, v3, v4, v5, v6, v7,
                                             v8, v9, v10, v11, v12, v13, v14, v15,
                                             b << 4, wht16_seed);
                const float m0 = fmaxf(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))),
                                       fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7))));
                const float m1 = fmaxf(fmaxf(fmaxf(fabsf(v8), fabsf(v9)), fmaxf(fabsf(v10), fabsf(v11))),
                                       fmaxf(fmaxf(fabsf(v12), fabsf(v13)), fmaxf(fabsf(v14), fabsf(v15))));
                tmax = fmaxf(tmax, fmaxf(m0, m1));
            } else {
                const uint32_t m0 = m5_bf16x2_max(m5_bf16x2_absmax(u0.x, u0.y), m5_bf16x2_absmax(u0.z, u0.w));
                const uint32_t m1 = m5_bf16x2_max(m5_bf16x2_absmax(u1.x, u1.y), m5_bf16x2_absmax(u1.z, u1.w));
                const uint32_t mm = m5_bf16x2_max(m0, m1);
                tmax = fmaxf(tmax, fmaxf(bf16x2_lo_f32(mm), bf16x2_hi_f32(mm)));
            }
        }
        const float wmax = warp_max(tmax);
        if ((tid & 31u) == 0u) s_wmax[tid >> 5] = wmax;
        __syncthreads();
        float tok_amax = 0.0f;
        #pragma unroll
        for (uint32_t w = 0u; w < NWARPS; ++w) tok_amax = fmaxf(tok_amax, s_wmax[w]);

        const float raw_s2       = (tok_amax > 0.0f) ? (tok_amax * (1.0f / (448.0f * 6.0f))) : 1.0f;
        const float inv_xs2_div6 = (tok_amax > 0.0f) ? (448.0f * fast_rcp_f32(tok_amax)) : 0.0f;
        if (tid == 0u) X_scale2[tok] = WHT16 ? (raw_s2 * 0.25f) : raw_s2;

        const uint32_t n_blk16_aligned = (n_blk16 + NT - 1u) & ~(NT - 1u);
        for (uint32_t b = tid; b < n_blk16_aligned; b += NT) {
            const bool active = (b < n_blk16);
            uint8_t sf_hi = 0u, sf_lo = 0u;
            if (active) {
                const uint4* src = reinterpret_cast<const uint4*>(x_row + (size_t)b * 16u);
                const uint4 u0 = src[0];
                const uint4 u1 = src[1];
                float v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15;
                m5_pf_unpack_bf16x16_f32(u0, u1, v0, v1, v2, v3, v4, v5, v6, v7,
                                         v8, v9, v10, v11, v12, v13, v14, v15);
                float bmax_hi;
                if constexpr (WHT16) {
                    m5_pf_rht16_inreg_f32<false>(v0, v1, v2, v3, v4, v5, v6, v7,
                                                 v8, v9, v10, v11, v12, v13, v14, v15,
                                                 b << 4, wht16_seed);
                    const float m0 = fmaxf(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))),
                                           fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7))));
                    const float m1 = fmaxf(fmaxf(fmaxf(fabsf(v8), fabsf(v9)), fmaxf(fabsf(v10), fabsf(v11))),
                                           fmaxf(fmaxf(fabsf(v12), fabsf(v13)), fmaxf(fabsf(v14), fabsf(v15))));
                    bmax_hi = fmaxf(m0, m1);
                } else {
                    const uint32_t m0 = m5_bf16x2_max(m5_bf16x2_absmax(u0.x, u0.y), m5_bf16x2_absmax(u0.z, u0.w));
                    const uint32_t m1 = m5_bf16x2_max(m5_bf16x2_absmax(u1.x, u1.y), m5_bf16x2_absmax(u1.z, u1.w));
                    const uint32_t mm = m5_bf16x2_max(m0, m1);
                    bmax_hi = fmaxf(bf16x2_lo_f32(mm), bf16x2_hi_f32(mm));
                }
                uint2 qh, ql;
                quant_f32_blk16_2t(v0, v1, v2, v3, v4, v5, v6, v7,
                                   v8, v9, v10, v11, v12, v13, v14, v15,
                                   bmax_hi, raw_s2, inv_xs2_div6, qh, ql, sf_hi, sf_lo);
                const size_t q_off = (size_t)tok * (K >> 1) + (size_t)b * 8u;
                *reinterpret_cast<uint2*>(X_q_hi + q_off) = qh;
                *reinterpret_cast<uint2*>(X_q_lo + q_off) = ql;
            }
            const uint32_t hi_u = (uint32_t)sf_hi;
            const uint32_t h01  = hi_u | (__shfl_xor_sync(0xffffffffu, hi_u, 1) << 8);
            const uint32_t h03  = h01  | (__shfl_xor_sync(0xffffffffu, h01,  2) << 16);
            const uint32_t h47  = __shfl_xor_sync(0xffffffffu, h03, 4);
            const uint32_t lo_u = (uint32_t)sf_lo;
            const uint32_t l01  = lo_u | (__shfl_xor_sync(0xffffffffu, lo_u, 1) << 8);
            const uint32_t l03  = l01  | (__shfl_xor_sync(0xffffffffu, l01,  2) << 16);
            const uint32_t l47  = __shfl_xor_sync(0xffffffffu, l03, 4);
            if (active && (tid & 7u) == 0u) {
                const uint32_t k128 = b >> 3;
                X_sf_2t_T[(size_t)k128 * T + tok] = make_uint4(h03, h47, l03, l47);
            }
        }
    }
    __syncthreads();
    m5_pdl_wait(pdl_flags);
    m5_pdl_signal(pdl_flags);
}

/* Single-pass per-token dynamic x_scale2[tok] 1-term NVFP4 (block-16, ue4m3) activation quantizer.
 * Drops residual x_q_lo computation and writes only X_q_hi [T, K/2] + X_sf_1t_T [K/128, T] (uint2).
 * When WHT16 == true, fuses in-register block-16 WHT-16 (folding 0.25f into X_scale2[tok]) with zero extra DRAM traffic. */
template <uint32_t NT, uint32_t TOK_BLK = 1u, bool WHT16 = false>
__global__ void __launch_bounds__(NT, (WHT16 && NT == 96u) ? 8 : 1) k_m5_quant_bf16_to_nvfp4_1term(
    const __nv_bfloat16* __restrict__ X,
    uint8_t* __restrict__ X_q_hi,
    uint2* __restrict__ X_sf_1t_T,
    float* __restrict__ X_scale2,
    uint32_t T, uint32_t K,
    uint32_t pdl_flags = 0u,
    uint32_t* __restrict__ d_bn_done = nullptr,
    uint32_t n_bn_tiles = 0u,
    uint32_t wht16_seed = 0u)
{
    if (d_bn_done != nullptr && blockIdx.x == 0u) {
        for (uint32_t i = threadIdx.x; i < n_bn_tiles; i += NT) d_bn_done[i] = 0u;
    }
    const uint32_t tok_base = blockIdx.x * TOK_BLK;
    if (tok_base >= T) {
        m5_pdl_wait(pdl_flags);
        m5_pdl_signal(pdl_flags);
        return;
    }
    const uint32_t tid     = threadIdx.x;
    const uint32_t n_blk16 = K >> 4;
    const uint64_t ef_pol  = l2_evict_first_policy();
    const bool     a32     = ((((uintptr_t)X) & 31u) == 0u);

    static constexpr uint32_t NWARPS   = NT >> 5;
    static constexpr uint32_t MAX_K128 = (TOK_BLK > 1u) ? (NT >> 3) : 1u;
    __shared__ float s_wmax[NWARPS];
    __shared__ uint2 s_sf[MAX_K128][TOK_BLK];

    auto quant_f32_blk16_1t = [&](float v0,  float v1,  float v2,  float v3,
                                  float v4,  float v5,  float v6,  float v7,
                                  float v8,  float v9,  float v10, float v11,
                                  float v12, float v13, float v14, float v15,
                                  float bmax_hi, float raw_s2, float inv_xs2_div6,
                                  uint2& qh, uint8_t& sf_hi) __attribute__((always_inline)) {
        qh = make_uint2(0u, 0u);
        sf_hi = 0u;
        if (!(bmax_hi > 0.0f)) return;
        sf_hi = m5_f32_to_ue4m3_fast(bmax_hi * inv_xs2_div6);
        const float eff_s = m5_e4m3_to_f32(sf_hi) * raw_s2;
        const float inv_s = (eff_s > 0.0f) ? fast_rcp_f32(eff_s) : 0.0f;
        qh.x = m5_f32x8_to_e2m1x8(v0 * inv_s, v1 * inv_s, v2 * inv_s, v3 * inv_s,
                                  v4 * inv_s, v5 * inv_s, v6 * inv_s, v7 * inv_s);
        qh.y = m5_f32x8_to_e2m1x8(v8 * inv_s, v9 * inv_s, v10 * inv_s, v11 * inv_s,
                                  v12 * inv_s, v13 * inv_s, v14 * inv_s, v15 * inv_s);
    };

    if (n_blk16 <= NT) {
        const uint32_t tok_cnt = (tok_base + TOK_BLK <= T) ? TOK_BLK : (T - tok_base);
        const bool     active  = (tid < n_blk16);
        #pragma unroll 1
        for (uint32_t ti = 0u; ti < tok_cnt; ++ti) {
            const uint32_t       tok   = tok_base + ti;
            const __nv_bfloat16* x_row = X + (size_t)tok * K;
            uint4 u0 = make_uint4(0u, 0u, 0u, 0u);
            uint4 u1 = make_uint4(0u, 0u, 0u, 0u);
            float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
            float v4 = 0.0f, v5 = 0.0f, v6 = 0.0f, v7 = 0.0f;
            float v8 = 0.0f, v9 = 0.0f, v10 = 0.0f, v11 = 0.0f;
            float v12 = 0.0f, v13 = 0.0f, v14 = 0.0f, v15 = 0.0f;
            float bmax_hi = 0.0f;
            if (active) {
                const uint4* src = reinterpret_cast<const uint4*>(x_row + (size_t)tid * 16u);
                if (a32) {
                    m5_ld_evict_first_256b(src, ef_pol, u0, u1);
                } else {
                    u0 = ld_evict_first_u4(src, ef_pol);
                    u1 = ld_evict_first_u4(src + 1, ef_pol);
                }
                if constexpr (WHT16) {
                    m5_pf_unpack_bf16x16_f32(u0, u1, v0, v1, v2, v3, v4, v5, v6, v7,
                                             v8, v9, v10, v11, v12, v13, v14, v15);
                    m5_pf_rht16_inreg_f32<false>(v0, v1, v2, v3, v4, v5, v6, v7,
                                                 v8, v9, v10, v11, v12, v13, v14, v15,
                                                 tid << 4, wht16_seed);
                    const float m0 = fmaxf(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))),
                                           fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7))));
                    const float m1 = fmaxf(fmaxf(fmaxf(fabsf(v8), fabsf(v9)), fmaxf(fabsf(v10), fabsf(v11))),
                                           fmaxf(fmaxf(fabsf(v12), fabsf(v13)), fmaxf(fabsf(v14), fabsf(v15))));
                    bmax_hi = fmaxf(m0, m1);
                } else {
                    const uint32_t m0 = m5_bf16x2_max(m5_bf16x2_absmax(u0.x, u0.y), m5_bf16x2_absmax(u0.z, u0.w));
                    const uint32_t m1 = m5_bf16x2_max(m5_bf16x2_absmax(u1.x, u1.y), m5_bf16x2_absmax(u1.z, u1.w));
                    const uint32_t mm = m5_bf16x2_max(m0, m1);
                    bmax_hi = fmaxf(bf16x2_lo_f32(mm), bf16x2_hi_f32(mm));
                }
            }

            if constexpr (TOK_BLK > 1u) {
                if (ti > 0u) __syncthreads();
            }
            const float wmax = warp_max(bmax_hi);
            if ((tid & 31u) == 0u) s_wmax[tid >> 5] = wmax;
            __syncthreads();
            float tok_amax = 0.0f;
            #pragma unroll
            for (uint32_t w = 0u; w < NWARPS; ++w) tok_amax = fmaxf(tok_amax, s_wmax[w]);

            const float raw_s2       = (tok_amax > 0.0f) ? (tok_amax * (1.0f / (448.0f * 6.0f))) : 1.0f;
            const float inv_xs2_div6 = (tok_amax > 0.0f) ? (448.0f * fast_rcp_f32(tok_amax)) : 0.0f;
            if (tid == 0u) X_scale2[tok] = WHT16 ? (raw_s2 * 0.25f) : raw_s2;

            uint8_t sf_hi = 0u;
            if (active) {
                uint2 qh;
                if constexpr (!WHT16) {
                    m5_pf_unpack_bf16x16_f32(u0, u1, v0, v1, v2, v3, v4, v5, v6, v7,
                                             v8, v9, v10, v11, v12, v13, v14, v15);
                }
                quant_f32_blk16_1t(v0, v1, v2, v3, v4, v5, v6, v7,
                                   v8, v9, v10, v11, v12, v13, v14, v15,
                                   bmax_hi, raw_s2, inv_xs2_div6, qh, sf_hi);
                const size_t q_off = (size_t)tok * (K >> 1) + (size_t)tid * 8u;
                m5_st_na_u2(X_q_hi + q_off, qh);
            }

            const uint32_t hi_u = (uint32_t)sf_hi;
            const uint32_t h01  = hi_u | (__shfl_xor_sync(0xffffffffu, hi_u, 1) << 8);
            const uint32_t h03  = h01  | (__shfl_xor_sync(0xffffffffu, h01,  2) << 16);
            const uint32_t h47  = __shfl_xor_sync(0xffffffffu, h03, 4);
            if (active && (tid & 7u) == 0u) {
                const uint32_t k128 = tid >> 3;
                if constexpr (TOK_BLK > 1u) {
                    s_sf[k128][ti] = make_uint2(h03, h47);
                } else {
                    X_sf_1t_T[(size_t)k128 * T + tok] = make_uint2(h03, h47);
                }
            }
        }
        if constexpr (TOK_BLK > 1u) {
            __syncthreads();
            const uint32_t n_k128   = K >> 7;
            const uint32_t total_sf = n_k128 * TOK_BLK;
            for (uint32_t idx = tid; idx < total_sf; idx += NT) {
                const uint32_t k128 = idx / TOK_BLK;
                const uint32_t ti   = idx - k128 * TOK_BLK;
                if (ti < tok_cnt) {
                    X_sf_1t_T[(size_t)k128 * T + (tok_base + ti)] = s_sf[k128][ti];
                }
            }
        }
    } else if constexpr (NT == 256u && TOK_BLK == 1u) {
        const uint32_t       tok   = tok_base;
        const __nv_bfloat16* x_row = X + (size_t)tok * K;
        float tmax = 0.0f;
        for (uint32_t b = tid; b < n_blk16; b += NT) {
            const uint4* src = reinterpret_cast<const uint4*>(x_row + (size_t)b * 16u);
            const uint4 u0 = src[0];
            const uint4 u1 = src[1];
            if constexpr (WHT16) {
                float v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15;
                m5_pf_unpack_bf16x16_f32(u0, u1, v0, v1, v2, v3, v4, v5, v6, v7,
                                         v8, v9, v10, v11, v12, v13, v14, v15);
                m5_pf_rht16_inreg_f32<false>(v0, v1, v2, v3, v4, v5, v6, v7,
                                             v8, v9, v10, v11, v12, v13, v14, v15,
                                             b << 4, wht16_seed);
                const float m0 = fmaxf(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))),
                                       fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7))));
                const float m1 = fmaxf(fmaxf(fmaxf(fabsf(v8), fabsf(v9)), fmaxf(fabsf(v10), fabsf(v11))),
                                       fmaxf(fmaxf(fabsf(v12), fabsf(v13)), fmaxf(fabsf(v14), fabsf(v15))));
                tmax = fmaxf(tmax, fmaxf(m0, m1));
            } else {
                const uint32_t m0 = m5_bf16x2_max(m5_bf16x2_absmax(u0.x, u0.y), m5_bf16x2_absmax(u0.z, u0.w));
                const uint32_t m1 = m5_bf16x2_max(m5_bf16x2_absmax(u1.x, u1.y), m5_bf16x2_absmax(u1.z, u1.w));
                const uint32_t mm = m5_bf16x2_max(m0, m1);
                tmax = fmaxf(tmax, fmaxf(bf16x2_lo_f32(mm), bf16x2_hi_f32(mm)));
            }
        }
        const float wmax = warp_max(tmax);
        if ((tid & 31u) == 0u) s_wmax[tid >> 5] = wmax;
        __syncthreads();
        float tok_amax = 0.0f;
        #pragma unroll
        for (uint32_t w = 0u; w < NWARPS; ++w) tok_amax = fmaxf(tok_amax, s_wmax[w]);

        const float raw_s2       = (tok_amax > 0.0f) ? (tok_amax * (1.0f / (448.0f * 6.0f))) : 1.0f;
        const float inv_xs2_div6 = (tok_amax > 0.0f) ? (448.0f * fast_rcp_f32(tok_amax)) : 0.0f;
        if (tid == 0u) X_scale2[tok] = WHT16 ? (raw_s2 * 0.25f) : raw_s2;

        const uint32_t n_blk16_aligned = (n_blk16 + NT - 1u) & ~(NT - 1u);
        for (uint32_t b = tid; b < n_blk16_aligned; b += NT) {
            const bool active = (b < n_blk16);
            uint8_t sf_hi = 0u;
            if (active) {
                const uint4* src = reinterpret_cast<const uint4*>(x_row + (size_t)b * 16u);
                const uint4 u0 = src[0];
                const uint4 u1 = src[1];
                float v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15;
                m5_pf_unpack_bf16x16_f32(u0, u1, v0, v1, v2, v3, v4, v5, v6, v7,
                                         v8, v9, v10, v11, v12, v13, v14, v15);
                float bmax_hi;
                if constexpr (WHT16) {
                    m5_pf_rht16_inreg_f32<false>(v0, v1, v2, v3, v4, v5, v6, v7,
                                                 v8, v9, v10, v11, v12, v13, v14, v15,
                                                 b << 4, wht16_seed);
                    const float m0 = fmaxf(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))),
                                           fmaxf(fmaxf(fabsf(v4), fabsf(v5)), fmaxf(fabsf(v6), fabsf(v7))));
                    const float m1 = fmaxf(fmaxf(fmaxf(fabsf(v8), fabsf(v9)), fmaxf(fabsf(v10), fabsf(v11))),
                                           fmaxf(fmaxf(fabsf(v12), fabsf(v13)), fmaxf(fabsf(v14), fabsf(v15))));
                    bmax_hi = fmaxf(m0, m1);
                } else {
                    const uint32_t m0 = m5_bf16x2_max(m5_bf16x2_absmax(u0.x, u0.y), m5_bf16x2_absmax(u0.z, u0.w));
                    const uint32_t m1 = m5_bf16x2_max(m5_bf16x2_absmax(u1.x, u1.y), m5_bf16x2_absmax(u1.z, u1.w));
                    const uint32_t mm = m5_bf16x2_max(m0, m1);
                    bmax_hi = fmaxf(bf16x2_lo_f32(mm), bf16x2_hi_f32(mm));
                }
                uint2 qh;
                quant_f32_blk16_1t(v0, v1, v2, v3, v4, v5, v6, v7,
                                   v8, v9, v10, v11, v12, v13, v14, v15,
                                   bmax_hi, raw_s2, inv_xs2_div6, qh, sf_hi);
                const size_t q_off = (size_t)tok * (K >> 1) + (size_t)b * 8u;
                *reinterpret_cast<uint2*>(X_q_hi + q_off) = qh;
            }
            const uint32_t hi_u = (uint32_t)sf_hi;
            const uint32_t h01  = hi_u | (__shfl_xor_sync(0xffffffffu, hi_u, 1) << 8);
            const uint32_t h03  = h01  | (__shfl_xor_sync(0xffffffffu, h01,  2) << 16);
            const uint32_t h47  = __shfl_xor_sync(0xffffffffu, h03, 4);
            if (active && (tid & 7u) == 0u) {
                const uint32_t k128 = b >> 3;
                X_sf_1t_T[(size_t)k128 * T + tok] = make_uint2(h03, h47);
            }
        }
    }
    __syncthreads();
    m5_pdl_wait(pdl_flags);
    m5_pdl_signal(pdl_flags);
}

/* Coalesced 32x32 SMEM transpose of NVFP4 weight scales: W_sf[M, K/16] (u8) -> W_sf_T[K/128, M] (uint2). */
__global__ void __launch_bounds__(256) k_m5_transpose_nvfp4_wsf(
    const uint8_t* __restrict__ W_sf,
    uint2* __restrict__ W_sf_T,
    uint32_t M, uint32_t K,
    uint32_t pdl_flags = 0u,
    uint32_t* __restrict__ d_bn_done = nullptr,
    uint32_t n_bn_tiles = 0u)
{
    m5_pdl_signal(pdl_flags);
    const uint32_t n_k128  = K >> 7;
    const uint32_t k0      = blockIdx.x * 32u;
    const uint32_t m0      = blockIdx.y * 32u;
    const uint32_t tid     = threadIdx.x;
    if (d_bn_done != nullptr && blockIdx.x == 0u && blockIdx.y == 0u) {
        for (uint32_t i = tid; i < n_bn_tiles; i += 256u) d_bn_done[i] = 0u;
    }
    const bool     aligned = ((((uintptr_t)W_sf) & 7u) == 0u);

    __shared__ uint2 tile[32][33];
    const uint2* src_u2 = reinterpret_cast<const uint2*>(W_sf);
    #pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        const uint32_t idx = tid + i * 256u;
        const uint32_t r   = idx >> 5;
        const uint32_t c   = idx & 31u;
        const uint32_t gm  = m0 + r;
        const uint32_t gk  = k0 + c;
        uint2 v = make_uint2(0u, 0u);
        if (gm < M && gk < n_k128) {
            if (aligned) {
                v = src_u2[(size_t)gm * n_k128 + gk];
            } else {
                const uint8_t* p = W_sf + ((size_t)gm * n_k128 + gk) * 8u;
                v.x = (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
                v.y = (uint32_t)p[4] | ((uint32_t)p[5] << 8) | ((uint32_t)p[6] << 16) | ((uint32_t)p[7] << 24);
            }
        }
        tile[r][c] = v;
    }
    __syncthreads();

    #pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        const uint32_t idx   = tid + i * 256u;
        const uint32_t k_loc = idx >> 5;
        const uint32_t m_loc = idx & 31u;
        const uint32_t gm    = m0 + m_loc;
        const uint32_t gk    = k0 + k_loc;
        if (gm < M && gk < n_k128) {
            W_sf_T[(size_t)gk * M + gm] = tile[m_loc][k_loc];
        }
    }
}

__device__ __forceinline__ void m5_nvfp4_cta_swizzle_tma(
    uint32_t M, uint32_t N, uint32_t K, uint32_t& bm_idx, uint32_t& bn_idx)
{
    const uint32_t m_tiles = gridDim.x;
    const uint32_t n_tiles = gridDim.y;
    const uint32_t flat    = blockIdx.y * m_tiles + blockIdx.x;
    const bool use_h1      = (M >= 3072u && N >= 2048u && K <= 4096u);
    const bool m_stat      = (K <= 4096u) && !use_h1;
    if (m_stat) {
        const uint32_t grp_m         = (M >= 12288u) ? 4u : 8u;
        const uint32_t tiles_per_grp = n_tiles * grp_m;
        const uint32_t grp_id        = flat / tiles_per_grp;
        const uint32_t rem           = flat - grp_id * tiles_per_grp;
        const uint32_t m_base        = grp_id * grp_m;
        const uint32_t grp_h         = (m_tiles - m_base < grp_m) ? (m_tiles - m_base) : grp_m;
        bn_idx                       = rem / grp_h;
        bm_idx                       = m_base + (rem - bn_idx * grp_h);
    } else {
        const uint32_t grp_n         = use_h1 ? 32u : 8u;
        const uint32_t tiles_per_grp = m_tiles * grp_n;
        const uint32_t grp_id        = flat / tiles_per_grp;
        const uint32_t rem           = flat - grp_id * tiles_per_grp;
        const uint32_t n_base        = grp_id * grp_n;
        const uint32_t grp_w         = (n_tiles - n_base < grp_n) ? (n_tiles - n_base) : grp_n;
        bm_idx                       = rem / grp_w;
        bn_idx                       = n_base + (rem - bm_idx * grp_w);
    }
}

__device__ __forceinline__ void m5_nvfp4_compute_ks0_2term(
    float (&d0)[4][8], float (&d1)[4][8], float (&d2)[4][8], float (&d3)[4][8],
    uint32_t (&a0)[4], uint32_t (&a1)[4], uint32_t (&a2)[4], uint32_t (&a3)[4],
    uint32_t& bh0, uint32_t& bh1, uint32_t& bh2, uint32_t& bh3,
    const uint4 (&s_w)[128][4], const uint4 (&s_xh)[128][4], const uint4 (&s_xl)[128][4],
    uint32_t ldm_w_row0, uint32_t ldm_w_c4_off, uint32_t x0, uint32_t ldm_c4_half,
    uint32_t sfa0_x, uint32_t sfa1_x, uint32_t sfa2_x, uint32_t sfa3_x,
    uint32_t sfbh0_x, uint32_t sfbl0_x, uint32_t sfbh1_x, uint32_t sfbl1_x)
{
    uint32_t bl0, bl1, bl2, bl3;
    const uint32_t sfa_x[4] = {sfa0_x, sfa1_x, sfa2_x, sfa3_x};

    /* ks = 0 */
    m5_ldmatrix_x4(a0[0], a1[0], a2[0], a3[0], &s_w[ldm_w_row0 +  0u][m5_swiz_w64_u4(ldm_w_row0 +  0u, ldm_w_c4_off)]);
    m5_ldmatrix_x4(a0[1], a1[1], a2[1], a3[1], &s_w[ldm_w_row0 + 16u][m5_swiz_w64_u4(ldm_w_row0 + 16u, ldm_w_c4_off)]);
    m5_ldmatrix_x4(bh0, bh1, bh2, bh3,         &s_xh[x0 + 0u][m5_swiz_w64_u4(x0 + 0u, ldm_c4_half)]);
    m5_ldmatrix_x4(a0[2], a1[2], a2[2], a3[2], &s_w[ldm_w_row0 + 32u][m5_swiz_w64_u4(ldm_w_row0 + 32u, ldm_w_c4_off)]);
    m5_ldmatrix_x4(a0[3], a1[3], a2[3], a3[3], &s_w[ldm_w_row0 + 48u][m5_swiz_w64_u4(ldm_w_row0 + 48u, ldm_w_c4_off)]);
    m5_ldmatrix_x4(bl0, bl1, bl2, bl3,         &s_xl[x0 + 0u][m5_swiz_w64_u4(x0 + 0u, ldm_c4_half)]);

    #pragma unroll
    for (int im = 0; im < 4; ++im) {
        mma_m16n8k64_nvf4_ue4m3<0u>(d0[im][0], d1[im][0], d2[im][0], d3[im][0], a0[im], a1[im], a2[im], a3[im], bh0, bh1, sfa_x[im], sfbh0_x);
        mma_m16n8k64_nvf4_ue4m3<1u>(d0[im][1], d1[im][1], d2[im][1], d3[im][1], a0[im], a1[im], a2[im], a3[im], bh2, bh3, sfa_x[im], sfbh0_x);
    }
    m5_ldmatrix_x4(bh0, bh1, bh2, bh3, &s_xh[x0 + 16u][m5_swiz_w64_u4(x0 + 16u, ldm_c4_half)]);
    #pragma unroll
    for (int im = 0; im < 4; ++im) {
        mma_m16n8k64_nvf4_ue4m3<0u>(d0[im][0], d1[im][0], d2[im][0], d3[im][0], a0[im], a1[im], a2[im], a3[im], bl0, bl1, sfa_x[im], sfbl0_x);
        mma_m16n8k64_nvf4_ue4m3<1u>(d0[im][1], d1[im][1], d2[im][1], d3[im][1], a0[im], a1[im], a2[im], a3[im], bl2, bl3, sfa_x[im], sfbl0_x);
    }
    m5_ldmatrix_x4(bl0, bl1, bl2, bl3, &s_xl[x0 + 16u][m5_swiz_w64_u4(x0 + 16u, ldm_c4_half)]);

    #pragma unroll
    for (int im = 0; im < 4; ++im) {
        mma_m16n8k64_nvf4_ue4m3<2u>(d0[im][2], d1[im][2], d2[im][2], d3[im][2], a0[im], a1[im], a2[im], a3[im], bh0, bh1, sfa_x[im], sfbh0_x);
        mma_m16n8k64_nvf4_ue4m3<3u>(d0[im][3], d1[im][3], d2[im][3], d3[im][3], a0[im], a1[im], a2[im], a3[im], bh2, bh3, sfa_x[im], sfbh0_x);
    }
    m5_ldmatrix_x4(bh0, bh1, bh2, bh3, &s_xh[x0 + 32u][m5_swiz_w64_u4(x0 + 32u, ldm_c4_half)]);
    #pragma unroll
    for (int im = 0; im < 4; ++im) {
        mma_m16n8k64_nvf4_ue4m3<2u>(d0[im][2], d1[im][2], d2[im][2], d3[im][2], a0[im], a1[im], a2[im], a3[im], bl0, bl1, sfa_x[im], sfbl0_x);
        mma_m16n8k64_nvf4_ue4m3<3u>(d0[im][3], d1[im][3], d2[im][3], d3[im][3], a0[im], a1[im], a2[im], a3[im], bl2, bl3, sfa_x[im], sfbl0_x);
    }
    m5_ldmatrix_x4(bl0, bl1, bl2, bl3, &s_xl[x0 + 32u][m5_swiz_w64_u4(x0 + 32u, ldm_c4_half)]);

    #pragma unroll
    for (int im = 0; im < 4; ++im) {
        mma_m16n8k64_nvf4_ue4m3<0u>(d0[im][4], d1[im][4], d2[im][4], d3[im][4], a0[im], a1[im], a2[im], a3[im], bh0, bh1, sfa_x[im], sfbh1_x);
        mma_m16n8k64_nvf4_ue4m3<1u>(d0[im][5], d1[im][5], d2[im][5], d3[im][5], a0[im], a1[im], a2[im], a3[im], bh2, bh3, sfa_x[im], sfbh1_x);
    }
    m5_ldmatrix_x4(bh0, bh1, bh2, bh3, &s_xh[x0 + 48u][m5_swiz_w64_u4(x0 + 48u, ldm_c4_half)]);
    #pragma unroll
    for (int im = 0; im < 4; ++im) {
        mma_m16n8k64_nvf4_ue4m3<0u>(d0[im][4], d1[im][4], d2[im][4], d3[im][4], a0[im], a1[im], a2[im], a3[im], bl0, bl1, sfa_x[im], sfbl1_x);
        mma_m16n8k64_nvf4_ue4m3<1u>(d0[im][5], d1[im][5], d2[im][5], d3[im][5], a0[im], a1[im], a2[im], a3[im], bl2, bl3, sfa_x[im], sfbl1_x);
    }
    m5_ldmatrix_x4(bl0, bl1, bl2, bl3, &s_xl[x0 + 48u][m5_swiz_w64_u4(x0 + 48u, ldm_c4_half)]);

    const uint32_t c4w = 2u + ldm_w_c4_off;
    const uint32_t c4x = 2u + ldm_c4_half;
    #pragma unroll
    for (int im = 0; im < 4; ++im) {
        mma_m16n8k64_nvf4_ue4m3<2u>(d0[im][6], d1[im][6], d2[im][6], d3[im][6], a0[im], a1[im], a2[im], a3[im], bh0, bh1, sfa_x[im], sfbh1_x);
        mma_m16n8k64_nvf4_ue4m3<3u>(d0[im][7], d1[im][7], d2[im][7], d3[im][7], a0[im], a1[im], a2[im], a3[im], bh2, bh3, sfa_x[im], sfbh1_x);
    }
    m5_ldmatrix_x4(bh0, bh1, bh2, bh3, &s_xh[x0 + 0u][m5_swiz_w64_u4(x0 + 0u, c4x)]);
    #pragma unroll
    for (int im = 0; im < 4; ++im) {
        mma_m16n8k64_nvf4_ue4m3<2u>(d0[im][6], d1[im][6], d2[im][6], d3[im][6], a0[im], a1[im], a2[im], a3[im], bl0, bl1, sfa_x[im], sfbl1_x);
        mma_m16n8k64_nvf4_ue4m3<3u>(d0[im][7], d1[im][7], d2[im][7], d3[im][7], a0[im], a1[im], a2[im], a3[im], bl2, bl3, sfa_x[im], sfbl1_x);
        const uint32_t rw = ldm_w_row0 + (uint32_t)im * 16u;
        m5_ldmatrix_x4(a0[im], a1[im], a2[im], a3[im], &s_w[rw][m5_swiz_w64_u4(rw, c4w)]);
    }
}

__device__ __forceinline__ void m5_nvfp4_compute_ks1_2term(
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

    /* ks = 1 */
    m5_ldmatrix_x4(bl0, bl1, bl2, bl3, &s_xl[x0 + 0u][m5_swiz_w64_u4(x0 + 0u, c4x)]);
    #pragma unroll
    for (int im = 0; im < 4; ++im) {
        mma_m16n8k64_nvf4_ue4m3<0u>(d0[im][0], d1[im][0], d2[im][0], d3[im][0], a0[im], a1[im], a2[im], a3[im], bh0, bh1, sfa_y[im], sfbh0_y);
        mma_m16n8k64_nvf4_ue4m3<1u>(d0[im][1], d1[im][1], d2[im][1], d3[im][1], a0[im], a1[im], a2[im], a3[im], bh2, bh3, sfa_y[im], sfbh0_y);
    }
    m5_ldmatrix_x4(bh0, bh1, bh2, bh3, &s_xh[x0 + 16u][m5_swiz_w64_u4(x0 + 16u, c4x)]);
    #pragma unroll
    for (int im = 0; im < 4; ++im) {
        mma_m16n8k64_nvf4_ue4m3<0u>(d0[im][0], d1[im][0], d2[im][0], d3[im][0], a0[im], a1[im], a2[im], a3[im], bl0, bl1, sfa_y[im], sfbl0_y);
        mma_m16n8k64_nvf4_ue4m3<1u>(d0[im][1], d1[im][1], d2[im][1], d3[im][1], a0[im], a1[im], a2[im], a3[im], bl2, bl3, sfa_y[im], sfbl0_y);
    }
    m5_ldmatrix_x4(bl0, bl1, bl2, bl3, &s_xl[x0 + 16u][m5_swiz_w64_u4(x0 + 16u, c4x)]);

    #pragma unroll
    for (int im = 0; im < 4; ++im) {
        mma_m16n8k64_nvf4_ue4m3<2u>(d0[im][2], d1[im][2], d2[im][2], d3[im][2], a0[im], a1[im], a2[im], a3[im], bh0, bh1, sfa_y[im], sfbh0_y);
        mma_m16n8k64_nvf4_ue4m3<3u>(d0[im][3], d1[im][3], d2[im][3], d3[im][3], a0[im], a1[im], a2[im], a3[im], bh2, bh3, sfa_y[im], sfbh0_y);
    }
    m5_ldmatrix_x4(bh0, bh1, bh2, bh3, &s_xh[x0 + 32u][m5_swiz_w64_u4(x0 + 32u, c4x)]);
    #pragma unroll
    for (int im = 0; im < 4; ++im) {
        mma_m16n8k64_nvf4_ue4m3<2u>(d0[im][2], d1[im][2], d2[im][2], d3[im][2], a0[im], a1[im], a2[im], a3[im], bl0, bl1, sfa_y[im], sfbl0_y);
        mma_m16n8k64_nvf4_ue4m3<3u>(d0[im][3], d1[im][3], d2[im][3], d3[im][3], a0[im], a1[im], a2[im], a3[im], bl2, bl3, sfa_y[im], sfbl0_y);
    }
    m5_ldmatrix_x4(bl0, bl1, bl2, bl3, &s_xl[x0 + 32u][m5_swiz_w64_u4(x0 + 32u, c4x)]);

    #pragma unroll
    for (int im = 0; im < 4; ++im) {
        mma_m16n8k64_nvf4_ue4m3<0u>(d0[im][4], d1[im][4], d2[im][4], d3[im][4], a0[im], a1[im], a2[im], a3[im], bh0, bh1, sfa_y[im], sfbh1_y);
        mma_m16n8k64_nvf4_ue4m3<1u>(d0[im][5], d1[im][5], d2[im][5], d3[im][5], a0[im], a1[im], a2[im], a3[im], bh2, bh3, sfa_y[im], sfbh1_y);
    }
    m5_ldmatrix_x4(bh0, bh1, bh2, bh3, &s_xh[x0 + 48u][m5_swiz_w64_u4(x0 + 48u, c4x)]);
    #pragma unroll
    for (int im = 0; im < 4; ++im) {
        mma_m16n8k64_nvf4_ue4m3<0u>(d0[im][4], d1[im][4], d2[im][4], d3[im][4], a0[im], a1[im], a2[im], a3[im], bl0, bl1, sfa_y[im], sfbl1_y);
        mma_m16n8k64_nvf4_ue4m3<1u>(d0[im][5], d1[im][5], d2[im][5], d3[im][5], a0[im], a1[im], a2[im], a3[im], bl2, bl3, sfa_y[im], sfbl1_y);
    }
    m5_ldmatrix_x4(bl0, bl1, bl2, bl3, &s_xl[x0 + 48u][m5_swiz_w64_u4(x0 + 48u, c4x)]);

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

static constexpr uint32_t M5_NVFP4_TMA_SMEM_BYTES = 49216u;

template <bool ACCUMULATE, bool ST_CS, bool FUSE_RELU2 = false>
__global__ void __launch_bounds__(128, 2) k_m5_nvfp4_omma_tma_128t_128x128x128(
    const __grid_constant__ CUtensorMap tmapW,
    const __grid_constant__ CUtensorMap tmapXh,
    const __grid_constant__ CUtensorMap tmapXl,
    const uint2* __restrict__ W_sf_T,
    const uint4* __restrict__ X_sf_2t_T,
    const float* __restrict__ X_scale2,
    __nv_bfloat16* __restrict__ Y,
    uint32_t M, uint32_t N, uint32_t K,
    float w_scale2,
    uint32_t pdl_flags = 0u,
    const uint8_t* __restrict__ X_qh_disc = nullptr,
    const uint8_t* __restrict__ X_ql_disc = nullptr,
    uint32_t* __restrict__ d_bn_done = nullptr,
    float relu2_clamp = 0.0f,
    bool use_snkx = false)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint32_t bm_idx, bn_idx;
    if (use_snkx) m5_dense_cta_swizzle_snkx(M, N, K, bm_idx, bn_idx);
    else          m5_nvfp4_cta_swizzle_tma(M, N, K, bm_idx, bn_idx);

    const uint32_t bm0  = bm_idx * 128u;
    const uint32_t bn0  = bn_idx * 128u;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t wm   = warp >> 1;
    const uint32_t wn   = warp & 1u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    extern __shared__ __align__(1024) uint8_t dsm[];
    struct Sm2 {
        union {
            struct {
                alignas(128) uint4 s_xh[2][128][4];
                alignas(128) uint4 s_xl[2][128][4];
                alignas(128) uint4 s_w[2][128][4];
            } p;
            alignas(128) __nv_bfloat16 s_out[128][136];
        } u;
        uint64_t mb[2];
        uint32_t s_is_last;
    };
    Sm2& sm = *reinterpret_cast<Sm2*>(dsm);

    const uint32_t n_k128 = K >> 7;
    const bool     use_h1 = (!use_snkx) && (M >= 3072u && N >= 2048u && K <= 4096u);
    const uint64_t h_ef   = (tid == 0u && use_h1) ? l2_evict_first_policy() : 0ull;
    const uint64_t h_el   = (tid == 0u && use_h1) ? m5_l2_evict_last_policy() : 0ull;

    if (tid == 0u) {
        m5_mbar_init(&sm.mb[0], 1u);
        m5_mbar_init(&sm.mb[1], 1u);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        /* Overlap k=0 weight TMA load with upstream quant kernel tail via SM121 PDL! */
        if (n_k128 > 0u) {
            m5_mbar_expect_tx(&sm.mb[0], 24576u);
            if (use_h1) {
                m5_tma_load_2d_hint(&sm.u.p.s_w[0][0][0], &tmapW, &sm.mb[0], 0, (int32_t)bm0, h_ef);
            } else {
                m5_tma_load_2d(&sm.u.p.s_w[0][0][0], &tmapW, &sm.mb[0], 0, (int32_t)bm0);
            }
        }
    }
    __syncthreads();

    m5_pdl_wait(pdl_flags);

    auto issue = [&](uint32_t st, uint32_t k128) {
        if (tid == 0u) {
            m5_mbar_expect_tx(&sm.mb[st], 24576u);
            if (use_h1) {
                m5_tma_load_2d_hint(&sm.u.p.s_xh[st][0][0], &tmapXh, &sm.mb[st], (int32_t)(k128 << 6), (int32_t)bn0, h_el);
                m5_tma_load_2d_hint(&sm.u.p.s_xl[st][0][0], &tmapXl, &sm.mb[st], (int32_t)(k128 << 6), (int32_t)bn0, h_el);
                m5_tma_load_2d_hint(&sm.u.p.s_w[st][0][0],  &tmapW,  &sm.mb[st], (int32_t)(k128 << 6), (int32_t)bm0, h_ef);
            } else {
                m5_tma_load_2d(&sm.u.p.s_xh[st][0][0], &tmapXh, &sm.mb[st], (int32_t)(k128 << 6), (int32_t)bn0);
                m5_tma_load_2d(&sm.u.p.s_xl[st][0][0], &tmapXl, &sm.mb[st], (int32_t)(k128 << 6), (int32_t)bn0);
                m5_tma_load_2d(&sm.u.p.s_w[st][0][0],  &tmapW,  &sm.mb[st], (int32_t)(k128 << 6), (int32_t)bm0);
            }
        }
    };
    if (n_k128 > 0u && tid == 0u) {
        if (use_h1) {
            m5_tma_load_2d_hint(&sm.u.p.s_xh[0][0][0], &tmapXh, &sm.mb[0], 0, (int32_t)bn0, h_el);
            m5_tma_load_2d_hint(&sm.u.p.s_xl[0][0][0], &tmapXl, &sm.mb[0], 0, (int32_t)bn0, h_el);
        } else {
            m5_tma_load_2d(&sm.u.p.s_xh[0][0][0], &tmapXh, &sm.mb[0], 0, (int32_t)bn0);
            m5_tma_load_2d(&sm.u.p.s_xl[0][0][0], &tmapXl, &sm.mb[0], 0, (int32_t)bn0);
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

    const bool     wn_active     = (bn0 + wn * 64u < N);
    const uint32_t ldm_tok_local = (lane & 7u) + ((lane >> 4) * 8u);
    const uint32_t ldm_c4_half   = (lane >> 3) & 1u;
    const uint32_t ldm_w_row0    = wm * 64u + (lane & 15u);
    const uint32_t ldm_w_c4_off  = (lane >> 4) & 1u;
    const uint32_t r0            = bm0 + wm * 64u + g + ((t & 1u) ? 8u : 0u);
    const bool     vt            = (t < 2u);
    const uint32_t t0            = bn0 + wn * 64u + t * 8u + g;
    const uint32_t t1            = t0 + 32u;
    const uint32_t x0            = wn * 64u + ldm_tok_local;

    uint2 sfa0 = (n_k128 > 0u && vt && r0 < M)       ? m5_pdl_ld_u2(&W_sf_T[r0])       : make_uint2(0u, 0u);
    uint2 sfa1 = (n_k128 > 0u && vt && r0 + 16u < M) ? m5_pdl_ld_u2(&W_sf_T[r0 + 16u]) : make_uint2(0u, 0u);
    uint2 sfa2 = (n_k128 > 0u && vt && r0 + 32u < M) ? m5_pdl_ld_u2(&W_sf_T[r0 + 32u]) : make_uint2(0u, 0u);
    uint2 sfa3 = (n_k128 > 0u && vt && r0 + 48u < M) ? m5_pdl_ld_u2(&W_sf_T[r0 + 48u]) : make_uint2(0u, 0u);
    uint4 sfb0 = (n_k128 > 0u && t0 < N)             ? m5_pdl_ld_u4(&X_sf_2t_T[t0])    : make_uint4(0u, 0u, 0u, 0u);
    uint4 sfb1 = (n_k128 > 0u && t1 < N)             ? m5_pdl_ld_u4(&X_sf_2t_T[t1])    : make_uint4(0u, 0u, 0u, 0u);

    uint32_t ph_mask = 0u;
    for (uint32_t k128 = 0u; k128 < n_k128; ++k128) {
        const uint32_t st  = k128 & 1u;
        const uint32_t st1 = st ^ 1u;
        if (k128 + 1u < n_k128) issue(st1, k128 + 1u);
        m5_mbar_wait(&sm.mb[st], (ph_mask >> st) & 1u);
        ph_mask ^= (1u << st);

        uint32_t a0[4], a1[4], a2[4], a3[4];
        uint32_t bh0 = 0u, bh1 = 0u, bh2 = 0u, bh3 = 0u;
        if (wn_active) {
            m5_nvfp4_compute_ks0_2term(
                d0, d1, d2, d3, a0, a1, a2, a3, bh0, bh1, bh2, bh3,
                sm.u.p.s_w[st], sm.u.p.s_xh[st], sm.u.p.s_xl[st],
                ldm_w_row0, ldm_w_c4_off, x0, ldm_c4_half,
                sfa0.x, sfa1.x, sfa2.x, sfa3.x,
                sfb0.x, sfb0.z, sfb1.x, sfb1.z);
        }

        const bool   has_n = (k128 + 1u < n_k128);
        const size_t nk    = (size_t)(k128 + 1u);
        const uint2  n_a0  = (has_n && vt && r0 < M)       ? m5_pdl_ld_u2(&W_sf_T[nk * M + r0])       : make_uint2(0u, 0u);
        const uint2  n_a1  = (has_n && vt && r0 + 16u < M) ? m5_pdl_ld_u2(&W_sf_T[nk * M + r0 + 16u]) : make_uint2(0u, 0u);
        const uint2  n_a2  = (has_n && vt && r0 + 32u < M) ? m5_pdl_ld_u2(&W_sf_T[nk * M + r0 + 32u]) : make_uint2(0u, 0u);
        const uint2  n_a3  = (has_n && vt && r0 + 48u < M) ? m5_pdl_ld_u2(&W_sf_T[nk * M + r0 + 48u]) : make_uint2(0u, 0u);
        const uint4  n_b0  = (has_n && t0 < N)             ? m5_pdl_ld_u4(&X_sf_2t_T[nk * N + t0])    : make_uint4(0u, 0u, 0u, 0u);
        const uint4  n_b1  = (has_n && t1 < N)             ? m5_pdl_ld_u4(&X_sf_2t_T[nk * N + t1])    : make_uint4(0u, 0u, 0u, 0u);

        if (wn_active) {
            m5_nvfp4_compute_ks1_2term(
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

    auto*  s_out = reinterpret_cast<__nv_bfloat16 (*)[136]>(dsm);
    float* s_xs2 = reinterpret_cast<float*>(dsm + 35328u); /* 512B after s_out[128][136]=34816B, fits in 49216B */
    s_xs2[tid] = (bn0 + tid < N) ? (pdl_load_dep_f32(&X_scale2[bn0 + tid]) * w_scale2) : 0.0f;
    if (tid == 0u) {
        sm.s_is_last = (d_bn_done != nullptr &&
                        m5_atom_global_acq_rel_add_u32(&d_bn_done[bn_idx], 1u) == (gridDim.x - 1u)) ? 1u : 0u;
    }
    if constexpr (ACCUMULATE) {
        const uint64_t y_ef_pol = ST_CS ? l2_evict_first_policy() : 0ull;
        #pragma unroll
        for (uint32_t it = 0u; it < 16u; ++it) {
            const uint32_t idx = tid + it * 128u;
            const uint32_t tok = idx >> 4;
            const uint32_t c8  = idx & 15u;
            const uint32_t gt  = bn0 + tok;
            const uint32_t gm  = bm0 + c8 * 8u;
            if (gt < N) {
                if (((M & 7u) == 0u) && (gm + 8u <= M)) {
                    const uint4* ysrc = reinterpret_cast<const uint4*>(Y + (size_t)gt * M + gm);
                    *reinterpret_cast<uint4*>(&s_out[tok][c8 * 8u]) =
                        ST_CS ? ld_evict_first_u4(ysrc, y_ef_pol) : *ysrc;
                } else if (gm < M) {
                    #pragma unroll 1
                    for (uint32_t j = 0u; j < 8u && gm + j < M; ++j) {
                        s_out[tok][c8 * 8u + j] = Y[(size_t)gt * M + gm + j];
                    }
                }
            }
        }
    }
    __syncthreads();

    if (wn_active) {
        #pragma unroll
        for (uint32_t im = 0u; im < 4u; ++im) {
            const uint32_t rr0 = wm * 64u + im * 16u + g;
            const uint32_t rr1 = rr0 + 8u;
            const uint32_t gr0 = bm0 + rr0;
            const uint32_t gr1 = bm0 + rr1;
            #pragma unroll
            for (uint32_t in = 0u; in < 8u; ++in) {
                const uint32_t ta = wn * 64u + in * 8u + t * 2u;
                const uint32_t tb = ta + 1u;
                const float sa = s_xs2[ta];
                const float sb = s_xs2[tb];
                float v0 = d0[im][in] * sa;
                float v1 = d1[im][in] * sb;
                float v2 = d2[im][in] * sa;
                float v3 = d3[im][in] * sb;
                if constexpr (ACCUMULATE) {
                    const uint32_t gta = bn0 + ta;
                    const uint32_t gtb = bn0 + tb;
                    if (gta < N) {
                        if (gr0 < M) v0 += __bfloat162float(s_out[ta][rr0]);
                        if (gr1 < M) v2 += __bfloat162float(s_out[ta][rr1]);
                    }
                    if (gtb < N) {
                        if (gr0 < M) v1 += __bfloat162float(s_out[tb][rr0]);
                        if (gr1 < M) v3 += __bfloat162float(s_out[tb][rr1]);
                    }
                }
                s_out[ta][rr0] = __float2bfloat16_rn(v0);
                s_out[ta][rr1] = __float2bfloat16_rn(v2);
                s_out[tb][rr0] = __float2bfloat16_rn(v1);
                s_out[tb][rr1] = __float2bfloat16_rn(v3);
            }
        }
    }
    __syncthreads();

    const float    inv_clamp = (FUSE_RELU2 && relu2_clamp > 0.0f) ? fast_rcp_f32(relu2_clamp) : 0.0f;
    const uint64_t y_ef_pol  = ST_CS ? l2_evict_first_policy() : 0ull;
    const bool     vec256_ok = ((M & 15u) == 0u) && ((((uintptr_t)Y) & 31u) == 0u);
    if (vec256_ok) {
        #pragma unroll
        for (uint32_t it = 0u; it < 8u; ++it) {
            const uint32_t idx = tid + it * 128u;
            const uint32_t tok = idx >> 3;
            const uint32_t c16 = idx & 7u;
            const uint32_t gt  = bn0 + tok;
            const uint32_t gm  = bm0 + c16 * 16u;
            if (gt < N && gm + 16u <= M) {
                uint4 lo = *reinterpret_cast<const uint4*>(&s_out[tok][c16 * 16u]);
                uint4 hi = *reinterpret_cast<const uint4*>(&s_out[tok][c16 * 16u + 8u]);
                if constexpr (FUSE_RELU2) {
                    lo = m5_bf16x8_fast_clamped_relu2(lo, relu2_clamp, inv_clamp);
                    hi = m5_bf16x8_fast_clamped_relu2(hi, relu2_clamp, inv_clamp);
                }
                __nv_bfloat16* dst = Y + (size_t)gt * M + gm;
                if constexpr (ST_CS) {
                    m5_st_ef_256b(dst, y_ef_pol, lo, hi);
                } else {
                    uint4* d4 = reinterpret_cast<uint4*>(dst);
                    d4[0] = lo;
                    d4[1] = hi;
                }
            }
        }
    } else {
        #pragma unroll
        for (uint32_t it = 0u; it < 16u; ++it) {
            const uint32_t idx = tid + it * 128u;
            const uint32_t tok = idx >> 4;
            const uint32_t c8  = idx & 15u;
            const uint32_t gt  = bn0 + tok;
            const uint32_t gm  = bm0 + c8 * 8u;
            if (gt < N) {
                if (((M & 7u) == 0u) && (gm + 8u <= M)) {
                    uint4 v = *reinterpret_cast<const uint4*>(&s_out[tok][c8 * 8u]);
                    if constexpr (FUSE_RELU2) {
                        v = m5_bf16x8_fast_clamped_relu2(v, relu2_clamp, inv_clamp);
                    }
                    if constexpr (ST_CS) {
                        m5_st_cs_u4(Y + (size_t)gt * M + gm, v);
                    } else {
                        *reinterpret_cast<uint4*>(Y + (size_t)gt * M + gm) = v;
                    }
                } else if (gm < M) {
                    #pragma unroll 1
                    for (uint32_t j = 0u; j < 8u && gm + j < M; ++j) {
                        __nv_bfloat16 val = s_out[tok][c8 * 8u + j];
                        if constexpr (FUSE_RELU2) {
                            val = __float2bfloat16_rn(
                                m5_fast_clamped_relu2(__bfloat162float(val), relu2_clamp, inv_clamp));
                        }
                        Y[(size_t)gt * M + gm + j] = val;
                    }
                }
            }
        }
    }
    /* Zero-extra-barrier last-CTA L2 discard of dead dirty X_q_hi + X_q_lo slice for bn_idx. */
    if (sm.s_is_last && X_qh_disc != nullptr && X_ql_disc != nullptr &&
        ((((uintptr_t)X_qh_disc | (uintptr_t)X_ql_disc) & 127u) == 0u) && bn0 < N) {
        const uint32_t rows    = (N - bn0 < 128u) ? (N - bn0) : 128u;
        const size_t   k_half  = (size_t)(K >> 1);
        const uint32_t n_lines = (uint32_t)(((size_t)rows * k_half) >> 7);
        const uint8_t* hb      = X_qh_disc + (size_t)bn0 * k_half;
        const uint8_t* lb      = X_ql_disc + (size_t)bn0 * k_half;
        #pragma unroll 4
        for (uint32_t li = tid; li < n_lines; li += 128u) {
            l2_discard_128b(hb + (size_t)li * 128u);
            l2_discard_128b(lb + (size_t)li * 128u);
        }
    }
#else
    (void)tmapW; (void)tmapXh; (void)tmapXl; (void)W_sf_T; (void)X_sf_2t_T;
    (void)X_scale2; (void)Y; (void)M; (void)N; (void)K; (void)w_scale2; (void)pdl_flags;
    (void)X_qh_disc; (void)X_ql_disc; (void)d_bn_done; (void)relu2_clamp; (void)use_snkx;
#endif
}

template <uint32_t W_ROWS = 128u>
__device__ __forceinline__ void m5_nvfp4_compute_ks0_1term(
    float (&d0)[4][8], float (&d1)[4][8], float (&d2)[4][8], float (&d3)[4][8],
    uint32_t (&a0)[4], uint32_t (&a1)[4], uint32_t (&a2)[4], uint32_t (&a3)[4],
    uint32_t& bh0, uint32_t& bh1, uint32_t& bh2, uint32_t& bh3,
    const uint4 (&s_w)[W_ROWS][4], const uint4 (&s_xh)[128][4],
    uint32_t ldm_w_row0, uint32_t ldm_w_c4_off, uint32_t x0, uint32_t ldm_c4_half,
    uint32_t sfa0_x, uint32_t sfa1_x, uint32_t sfa2_x, uint32_t sfa3_x,
    uint32_t sfbh0_x, uint32_t sfbh1_x)
{
    uint32_t nb0, nb1, nb2, nb3;
    const uint32_t sfa_x[4] = {sfa0_x, sfa1_x, sfa2_x, sfa3_x};

    /* ks = 0 */
    m5_ldmatrix_x4(a0[0], a1[0], a2[0], a3[0], &s_w[ldm_w_row0 +  0u][m5_swiz_w64_u4(ldm_w_row0 +  0u, ldm_w_c4_off)]);
    m5_ldmatrix_x4(a0[1], a1[1], a2[1], a3[1], &s_w[ldm_w_row0 + 16u][m5_swiz_w64_u4(ldm_w_row0 + 16u, ldm_w_c4_off)]);
    m5_ldmatrix_x4(bh0, bh1, bh2, bh3,         &s_xh[x0 +  0u][m5_swiz_w64_u4(x0 +  0u, ldm_c4_half)]);
    m5_ldmatrix_x4(a0[2], a1[2], a2[2], a3[2], &s_w[ldm_w_row0 + 32u][m5_swiz_w64_u4(ldm_w_row0 + 32u, ldm_w_c4_off)]);
    m5_ldmatrix_x4(a0[3], a1[3], a2[3], a3[3], &s_w[ldm_w_row0 + 48u][m5_swiz_w64_u4(ldm_w_row0 + 48u, ldm_w_c4_off)]);
    m5_ldmatrix_x4(nb0, nb1, nb2, nb3,         &s_xh[x0 + 16u][m5_swiz_w64_u4(x0 + 16u, ldm_c4_half)]);

    #pragma unroll
    for (int im = 0; im < 4; ++im) {
        mma_m16n8k64_nvf4_ue4m3<0u>(d0[im][0], d1[im][0], d2[im][0], d3[im][0], a0[im], a1[im], a2[im], a3[im], bh0, bh1, sfa_x[im], sfbh0_x);
        mma_m16n8k64_nvf4_ue4m3<1u>(d0[im][1], d1[im][1], d2[im][1], d3[im][1], a0[im], a1[im], a2[im], a3[im], bh2, bh3, sfa_x[im], sfbh0_x);
    }
    m5_ldmatrix_x4(bh0, bh1, bh2, bh3, &s_xh[x0 + 32u][m5_swiz_w64_u4(x0 + 32u, ldm_c4_half)]);
    #pragma unroll
    for (int im = 0; im < 4; ++im) {
        mma_m16n8k64_nvf4_ue4m3<2u>(d0[im][2], d1[im][2], d2[im][2], d3[im][2], a0[im], a1[im], a2[im], a3[im], nb0, nb1, sfa_x[im], sfbh0_x);
        mma_m16n8k64_nvf4_ue4m3<3u>(d0[im][3], d1[im][3], d2[im][3], d3[im][3], a0[im], a1[im], a2[im], a3[im], nb2, nb3, sfa_x[im], sfbh0_x);
    }
    m5_ldmatrix_x4(nb0, nb1, nb2, nb3, &s_xh[x0 + 48u][m5_swiz_w64_u4(x0 + 48u, ldm_c4_half)]);
    #pragma unroll
    for (int im = 0; im < 4; ++im) {
        mma_m16n8k64_nvf4_ue4m3<0u>(d0[im][4], d1[im][4], d2[im][4], d3[im][4], a0[im], a1[im], a2[im], a3[im], bh0, bh1, sfa_x[im], sfbh1_x);
        mma_m16n8k64_nvf4_ue4m3<1u>(d0[im][5], d1[im][5], d2[im][5], d3[im][5], a0[im], a1[im], a2[im], a3[im], bh2, bh3, sfa_x[im], sfbh1_x);
    }
    const uint32_t c4w = 2u + ldm_w_c4_off;
    const uint32_t c4x = 2u + ldm_c4_half;
    m5_ldmatrix_x4(bh0, bh1, bh2, bh3, &s_xh[x0 + 0u][m5_swiz_w64_u4(x0 + 0u, c4x)]);
    #pragma unroll
    for (int im = 0; im < 4; ++im) {
        mma_m16n8k64_nvf4_ue4m3<2u>(d0[im][6], d1[im][6], d2[im][6], d3[im][6], a0[im], a1[im], a2[im], a3[im], nb0, nb1, sfa_x[im], sfbh1_x);
        mma_m16n8k64_nvf4_ue4m3<3u>(d0[im][7], d1[im][7], d2[im][7], d3[im][7], a0[im], a1[im], a2[im], a3[im], nb2, nb3, sfa_x[im], sfbh1_x);
        const uint32_t rw = ldm_w_row0 + (uint32_t)im * 16u;
        m5_ldmatrix_x4(a0[im], a1[im], a2[im], a3[im], &s_w[rw][m5_swiz_w64_u4(rw, c4w)]);
    }
}

__device__ __forceinline__ void m5_nvfp4_compute_ks1_1term(
    float (&d0)[4][8], float (&d1)[4][8], float (&d2)[4][8], float (&d3)[4][8],
    const uint32_t (&a0)[4], const uint32_t (&a1)[4], const uint32_t (&a2)[4], const uint32_t (&a3)[4],
    uint32_t& bh0, uint32_t& bh1, uint32_t& bh2, uint32_t& bh3,
    const uint4 (&s_xh)[128][4],
    uint32_t x0, uint32_t ldm_c4_half,
    uint32_t sfa0_y, uint32_t sfa1_y, uint32_t sfa2_y, uint32_t sfa3_y,
    uint32_t sfbh0_y, uint32_t sfbh1_y)
{
    uint32_t nb0, nb1, nb2, nb3;
    const uint32_t sfa_y[4] = {sfa0_y, sfa1_y, sfa2_y, sfa3_y};
    const uint32_t c4x = 2u + ldm_c4_half;

    /* ks = 1 */
    m5_ldmatrix_x4(nb0, nb1, nb2, nb3, &s_xh[x0 + 16u][m5_swiz_w64_u4(x0 + 16u, c4x)]);
    #pragma unroll
    for (int im = 0; im < 4; ++im) {
        mma_m16n8k64_nvf4_ue4m3<0u>(d0[im][0], d1[im][0], d2[im][0], d3[im][0], a0[im], a1[im], a2[im], a3[im], bh0, bh1, sfa_y[im], sfbh0_y);
        mma_m16n8k64_nvf4_ue4m3<1u>(d0[im][1], d1[im][1], d2[im][1], d3[im][1], a0[im], a1[im], a2[im], a3[im], bh2, bh3, sfa_y[im], sfbh0_y);
    }
    m5_ldmatrix_x4(bh0, bh1, bh2, bh3, &s_xh[x0 + 32u][m5_swiz_w64_u4(x0 + 32u, c4x)]);
    #pragma unroll
    for (int im = 0; im < 4; ++im) {
        mma_m16n8k64_nvf4_ue4m3<2u>(d0[im][2], d1[im][2], d2[im][2], d3[im][2], a0[im], a1[im], a2[im], a3[im], nb0, nb1, sfa_y[im], sfbh0_y);
        mma_m16n8k64_nvf4_ue4m3<3u>(d0[im][3], d1[im][3], d2[im][3], d3[im][3], a0[im], a1[im], a2[im], a3[im], nb2, nb3, sfa_y[im], sfbh0_y);
    }
    m5_ldmatrix_x4(nb0, nb1, nb2, nb3, &s_xh[x0 + 48u][m5_swiz_w64_u4(x0 + 48u, c4x)]);
    #pragma unroll
    for (int im = 0; im < 4; ++im) {
        mma_m16n8k64_nvf4_ue4m3<0u>(d0[im][4], d1[im][4], d2[im][4], d3[im][4], a0[im], a1[im], a2[im], a3[im], bh0, bh1, sfa_y[im], sfbh1_y);
        mma_m16n8k64_nvf4_ue4m3<1u>(d0[im][5], d1[im][5], d2[im][5], d3[im][5], a0[im], a1[im], a2[im], a3[im], bh2, bh3, sfa_y[im], sfbh1_y);
    }
    #pragma unroll
    for (int im = 0; im < 4; ++im) {
        mma_m16n8k64_nvf4_ue4m3<2u>(d0[im][6], d1[im][6], d2[im][6], d3[im][6], a0[im], a1[im], a2[im], a3[im], nb0, nb1, sfa_y[im], sfbh1_y);
        mma_m16n8k64_nvf4_ue4m3<3u>(d0[im][7], d1[im][7], d2[im][7], d3[im][7], a0[im], a1[im], a2[im], a3[im], nb2, nb3, sfa_y[im], sfbh1_y);
    }
}

/* 3-stage Early-TMA 2-CTA/SM 1-Term NVFP4 OMMA.SF.16864 GEMM (49,184 B <= 49,216 B SMEM):
 * Halves activation TMA loads, halves scale loads, halves OMMA count, and unlocks a full
 * 3-stage TMA ring buffer at 2 CTAs/SM (STACK:0 LOCAL:0). */
template <bool ACCUMULATE, bool ST_CS, bool FUSE_RELU2 = false>
__global__ void __launch_bounds__(128, 2) k_m5_nvfp4_omma_tma_128t_128x128x128_1term(
    const __grid_constant__ CUtensorMap tmapW,
    const __grid_constant__ CUtensorMap tmapXh,
    const uint2* __restrict__ W_sf_T,
    const uint2* __restrict__ X_sf_1t_T,
    const float* __restrict__ X_scale2,
    __nv_bfloat16* __restrict__ Y,
    uint32_t M, uint32_t N, uint32_t K,
    float w_scale2,
    uint32_t pdl_flags = 0u,
    const uint8_t* __restrict__ X_qh_disc = nullptr,
    uint32_t* __restrict__ d_bn_done = nullptr,
    float relu2_clamp = 0.0f,
    bool use_snkx = false)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint32_t bm_idx, bn_idx;
    if (use_snkx) m5_dense_cta_swizzle_snkx(M, N, K, bm_idx, bn_idx);
    else          m5_nvfp4_cta_swizzle_tma(M, N, K, bm_idx, bn_idx);

    const uint32_t bm0  = bm_idx * 128u;
    const uint32_t bn0  = bn_idx * 128u;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t wm   = warp >> 1;
    const uint32_t wn   = warp & 1u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    extern __shared__ __align__(1024) uint8_t dsm[];
    struct Sm3 {
        union {
            struct {
                alignas(128) uint4 s_xh[3][128][4]; /* 24,576 B */
                alignas(128) uint4 s_w[3][128][4];  /* 24,576 B */
            } p;
            alignas(128) __nv_bfloat16 s_out[128][136];
        } u;
        uint64_t mb[3];
        uint32_t s_is_last;
    };
    Sm3& sm = *reinterpret_cast<Sm3*>(dsm);

    const uint32_t n_k128 = K >> 7;
    const bool     use_h1 = (!use_snkx) && (M >= 3072u && N >= 2048u && K <= 4096u);
    const uint64_t h_ef   = (tid == 0u && use_h1) ? l2_evict_first_policy() : 0ull;
    const uint64_t h_el   = (tid == 0u && use_h1) ? m5_l2_evict_last_policy() : 0ull;

    if (tid == 0u) {
        m5_mbar_init(&sm.mb[0], 1u);
        m5_mbar_init(&sm.mb[1], 1u);
        m5_mbar_init(&sm.mb[2], 1u);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        /* Overlap k=0 weight TMA load with upstream quant kernel tail via SM121 PDL! */
        if (n_k128 > 0u) {
            m5_mbar_expect_tx(&sm.mb[0], 16384u);
            if (use_h1) {
                m5_tma_load_2d_hint(&sm.u.p.s_w[0][0][0], &tmapW, &sm.mb[0], 0, (int32_t)bm0, h_ef);
            } else {
                m5_tma_load_2d(&sm.u.p.s_w[0][0][0], &tmapW, &sm.mb[0], 0, (int32_t)bm0);
            }
        }
    }
    __syncthreads();

    m5_pdl_wait(pdl_flags);

    auto issue = [&](uint32_t st, uint32_t k128) {
        if (tid == 0u) {
            m5_mbar_expect_tx(&sm.mb[st], 16384u);
            if (use_h1) {
                m5_tma_load_2d_hint(&sm.u.p.s_xh[st][0][0], &tmapXh, &sm.mb[st], (int32_t)(k128 << 6), (int32_t)bn0, h_el);
                m5_tma_load_2d_hint(&sm.u.p.s_w[st][0][0],  &tmapW,  &sm.mb[st], (int32_t)(k128 << 6), (int32_t)bm0, h_ef);
            } else {
                m5_tma_load_2d(&sm.u.p.s_xh[st][0][0], &tmapXh, &sm.mb[st], (int32_t)(k128 << 6), (int32_t)bn0);
                m5_tma_load_2d(&sm.u.p.s_w[st][0][0],  &tmapW,  &sm.mb[st], (int32_t)(k128 << 6), (int32_t)bm0);
            }
        }
    };
    if (n_k128 > 0u && tid == 0u) {
        if (use_h1) {
            m5_tma_load_2d_hint(&sm.u.p.s_xh[0][0][0], &tmapXh, &sm.mb[0], 0, (int32_t)bn0, h_el);
        } else {
            m5_tma_load_2d(&sm.u.p.s_xh[0][0][0], &tmapXh, &sm.mb[0], 0, (int32_t)bn0);
        }
    }
    if (n_k128 > 1u) issue(1u, 1u);

    float d0[4][8], d1[4][8], d2[4][8], d3[4][8];
    #pragma unroll
    for (int im = 0; im < 4; ++im) {
        #pragma unroll
        for (int in = 0; in < 8; ++in) {
            d0[im][in] = 0.0f; d1[im][in] = 0.0f; d2[im][in] = 0.0f; d3[im][in] = 0.0f;
        }
    }

    const bool     wn_active     = (bn0 + wn * 64u < N);
    const uint32_t ldm_tok_local = (lane & 7u) + ((lane >> 4) * 8u);
    const uint32_t ldm_c4_half   = (lane >> 3) & 1u;
    const uint32_t ldm_w_row0    = wm * 64u + (lane & 15u);
    const uint32_t ldm_w_c4_off  = (lane >> 4) & 1u;
    const uint32_t r0            = bm0 + wm * 64u + g + ((t & 1u) ? 8u : 0u);
    const bool     vt            = (t < 2u);
    const uint32_t t0            = bn0 + wn * 64u + t * 8u + g;
    const uint32_t t1            = t0 + 32u;
    const uint32_t x0            = wn * 64u + ldm_tok_local;

    uint2 sfa0 = (n_k128 > 0u && vt && r0 < M)       ? m5_pdl_ld_u2(&W_sf_T[r0])       : make_uint2(0u, 0u);
    uint2 sfa1 = (n_k128 > 0u && vt && r0 + 16u < M) ? m5_pdl_ld_u2(&W_sf_T[r0 + 16u]) : make_uint2(0u, 0u);
    uint2 sfa2 = (n_k128 > 0u && vt && r0 + 32u < M) ? m5_pdl_ld_u2(&W_sf_T[r0 + 32u]) : make_uint2(0u, 0u);
    uint2 sfa3 = (n_k128 > 0u && vt && r0 + 48u < M) ? m5_pdl_ld_u2(&W_sf_T[r0 + 48u]) : make_uint2(0u, 0u);
    uint2 sfb0 = (n_k128 > 0u && t0 < N)             ? m5_pdl_ld_u2(&X_sf_1t_T[t0])    : make_uint2(0u, 0u);
    uint2 sfb1 = (n_k128 > 0u && t1 < N)             ? m5_pdl_ld_u2(&X_sf_1t_T[t1])    : make_uint2(0u, 0u);

    uint32_t st      = 0u;
    uint32_t ph_mask = 0u;
    for (uint32_t k128 = 0u; k128 < n_k128; ++k128) {
        const uint32_t st1 = (st + 1u == 3u) ? 0u : (st + 1u);
        const uint32_t st2 = (st1 + 1u == 3u) ? 0u : (st1 + 1u);
        if (k128 + 2u < n_k128) issue(st2, k128 + 2u);
        m5_mbar_wait(&sm.mb[st], (ph_mask >> st) & 1u);
        ph_mask ^= (1u << st);

        uint32_t a0[4], a1[4], a2[4], a3[4];
        uint32_t bh0 = 0u, bh1 = 0u, bh2 = 0u, bh3 = 0u;
        if (wn_active) {
            m5_nvfp4_compute_ks0_1term(
                d0, d1, d2, d3, a0, a1, a2, a3, bh0, bh1, bh2, bh3,
                sm.u.p.s_w[st], sm.u.p.s_xh[st],
                ldm_w_row0, ldm_w_c4_off, x0, ldm_c4_half,
                sfa0.x, sfa1.x, sfa2.x, sfa3.x,
                sfb0.x, sfb1.x);
        }

        const bool   has_n = (k128 + 1u < n_k128);
        const size_t nk    = (size_t)(k128 + 1u);
        const uint2  n_a0  = (has_n && vt && r0 < M)       ? m5_pdl_ld_u2(&W_sf_T[nk * M + r0])       : make_uint2(0u, 0u);
        const uint2  n_a1  = (has_n && vt && r0 + 16u < M) ? m5_pdl_ld_u2(&W_sf_T[nk * M + r0 + 16u]) : make_uint2(0u, 0u);
        const uint2  n_a2  = (has_n && vt && r0 + 32u < M) ? m5_pdl_ld_u2(&W_sf_T[nk * M + r0 + 32u]) : make_uint2(0u, 0u);
        const uint2  n_a3  = (has_n && vt && r0 + 48u < M) ? m5_pdl_ld_u2(&W_sf_T[nk * M + r0 + 48u]) : make_uint2(0u, 0u);
        const uint2  n_b0  = (has_n && t0 < N)             ? m5_pdl_ld_u2(&X_sf_1t_T[nk * N + t0])    : make_uint2(0u, 0u);
        const uint2  n_b1  = (has_n && t1 < N)             ? m5_pdl_ld_u2(&X_sf_1t_T[nk * N + t1])    : make_uint2(0u, 0u);

        if (wn_active) {
            m5_nvfp4_compute_ks1_1term(
                d0, d1, d2, d3, a0, a1, a2, a3, bh0, bh1, bh2, bh3,
                sm.u.p.s_xh[st],
                x0, ldm_c4_half,
                sfa0.y, sfa1.y, sfa2.y, sfa3.y,
                sfb0.y, sfb1.y);
        }
        __syncthreads();
        sfa0 = n_a0; sfa1 = n_a1; sfa2 = n_a2; sfa3 = n_a3;
        sfb0 = n_b0; sfb1 = n_b1;
        st   = st1;
    }

    auto*  s_out = reinterpret_cast<__nv_bfloat16 (*)[136]>(dsm);
    float* s_xs2 = reinterpret_cast<float*>(dsm + 35328u);
    s_xs2[tid] = (bn0 + tid < N) ? (pdl_load_dep_f32(&X_scale2[bn0 + tid]) * w_scale2) : 0.0f;
    if (tid == 0u) {
        sm.s_is_last = (d_bn_done != nullptr &&
                        m5_atom_global_acq_rel_add_u32(&d_bn_done[bn_idx], 1u) == (gridDim.x - 1u)) ? 1u : 0u;
    }
    if constexpr (ACCUMULATE) {
        const uint64_t y_ef_pol = ST_CS ? l2_evict_first_policy() : 0ull;
        #pragma unroll
        for (uint32_t it = 0u; it < 16u; ++it) {
            const uint32_t idx = tid + it * 128u;
            const uint32_t tok = idx >> 4;
            const uint32_t c8  = idx & 15u;
            const uint32_t gt  = bn0 + tok;
            const uint32_t gm  = bm0 + c8 * 8u;
            if (gt < N) {
                if (((M & 7u) == 0u) && (gm + 8u <= M)) {
                    const uint4* ysrc = reinterpret_cast<const uint4*>(Y + (size_t)gt * M + gm);
                    *reinterpret_cast<uint4*>(&s_out[tok][c8 * 8u]) =
                        ST_CS ? ld_evict_first_u4(ysrc, y_ef_pol) : *ysrc;
                } else if (gm < M) {
                    #pragma unroll 1
                    for (uint32_t j = 0u; j < 8u && gm + j < M; ++j) {
                        s_out[tok][c8 * 8u + j] = Y[(size_t)gt * M + gm + j];
                    }
                }
            }
        }
    }
    __syncthreads();

    if (wn_active) {
        #pragma unroll
        for (uint32_t im = 0u; im < 4u; ++im) {
            const uint32_t rr0 = wm * 64u + im * 16u + g;
            const uint32_t rr1 = rr0 + 8u;
            const uint32_t gr0 = bm0 + rr0;
            const uint32_t gr1 = bm0 + rr1;
            #pragma unroll
            for (uint32_t in = 0u; in < 8u; ++in) {
                const uint32_t ta = wn * 64u + in * 8u + t * 2u;
                const uint32_t tb = ta + 1u;
                const float sa = s_xs2[ta];
                const float sb = s_xs2[tb];
                float v0 = d0[im][in] * sa;
                float v1 = d1[im][in] * sb;
                float v2 = d2[im][in] * sa;
                float v3 = d3[im][in] * sb;
                if constexpr (ACCUMULATE) {
                    const uint32_t gta = bn0 + ta;
                    const uint32_t gtb = bn0 + tb;
                    if (gta < N) {
                        if (gr0 < M) v0 += __bfloat162float(s_out[ta][rr0]);
                        if (gr1 < M) v2 += __bfloat162float(s_out[ta][rr1]);
                    }
                    if (gtb < N) {
                        if (gr0 < M) v1 += __bfloat162float(s_out[tb][rr0]);
                        if (gr1 < M) v3 += __bfloat162float(s_out[tb][rr1]);
                    }
                }
                s_out[ta][rr0] = __float2bfloat16_rn(v0);
                s_out[ta][rr1] = __float2bfloat16_rn(v2);
                s_out[tb][rr0] = __float2bfloat16_rn(v1);
                s_out[tb][rr1] = __float2bfloat16_rn(v3);
            }
        }
    }
    __syncthreads();

    const float    inv_clamp = (FUSE_RELU2 && relu2_clamp > 0.0f) ? fast_rcp_f32(relu2_clamp) : 0.0f;
    const uint64_t y_ef_pol  = ST_CS ? l2_evict_first_policy() : 0ull;
    const bool     vec256_ok = ((M & 15u) == 0u) && ((((uintptr_t)Y) & 31u) == 0u);
    if (vec256_ok) {
        #pragma unroll
        for (uint32_t it = 0u; it < 8u; ++it) {
            const uint32_t idx = tid + it * 128u;
            const uint32_t tok = idx >> 3;
            const uint32_t c16 = idx & 7u;
            const uint32_t gt  = bn0 + tok;
            const uint32_t gm  = bm0 + c16 * 16u;
            if (gt < N && gm + 16u <= M) {
                uint4 lo = *reinterpret_cast<const uint4*>(&s_out[tok][c16 * 16u]);
                uint4 hi = *reinterpret_cast<const uint4*>(&s_out[tok][c16 * 16u + 8u]);
                if constexpr (FUSE_RELU2) {
                    lo = m5_bf16x8_fast_clamped_relu2(lo, relu2_clamp, inv_clamp);
                    hi = m5_bf16x8_fast_clamped_relu2(hi, relu2_clamp, inv_clamp);
                }
                __nv_bfloat16* dst = Y + (size_t)gt * M + gm;
                if constexpr (ST_CS) {
                    m5_st_ef_256b(dst, y_ef_pol, lo, hi);
                } else {
                    uint4* d4 = reinterpret_cast<uint4*>(dst);
                    d4[0] = lo;
                    d4[1] = hi;
                }
            }
        }
    } else {
        #pragma unroll
        for (uint32_t it = 0u; it < 16u; ++it) {
            const uint32_t idx = tid + it * 128u;
            const uint32_t tok = idx >> 4;
            const uint32_t c8  = idx & 15u;
            const uint32_t gt  = bn0 + tok;
            const uint32_t gm  = bm0 + c8 * 8u;
            if (gt < N) {
                if (((M & 7u) == 0u) && (gm + 8u <= M)) {
                    uint4 v = *reinterpret_cast<const uint4*>(&s_out[tok][c8 * 8u]);
                    if constexpr (FUSE_RELU2) {
                        v = m5_bf16x8_fast_clamped_relu2(v, relu2_clamp, inv_clamp);
                    }
                    if constexpr (ST_CS) {
                        m5_st_cs_u4(Y + (size_t)gt * M + gm, v);
                    } else {
                        *reinterpret_cast<uint4*>(Y + (size_t)gt * M + gm) = v;
                    }
                } else if (gm < M) {
                    #pragma unroll 1
                    for (uint32_t j = 0u; j < 8u && gm + j < M; ++j) {
                        __nv_bfloat16 val = s_out[tok][c8 * 8u + j];
                        if constexpr (FUSE_RELU2) {
                            val = __float2bfloat16_rn(
                                m5_fast_clamped_relu2(__bfloat162float(val), relu2_clamp, inv_clamp));
                        }
                        Y[(size_t)gt * M + gm + j] = val;
                    }
                }
            }
        }
    }
    /* Zero-extra-barrier last-CTA L2 discard of dead dirty X_q_hi slice for bn_idx. */
    if (sm.s_is_last && X_qh_disc != nullptr &&
        ((((uintptr_t)X_qh_disc) & 127u) == 0u) && bn0 < N) {
        const uint32_t rows    = (N - bn0 < 128u) ? (N - bn0) : 128u;
        const size_t   k_half  = (size_t)(K >> 1);
        const uint32_t n_lines = (uint32_t)(((size_t)rows * k_half) >> 7);
        const uint8_t* hb      = X_qh_disc + (size_t)bn0 * k_half;
        #pragma unroll 4
        for (uint32_t li = tid; li < n_lines; li += 128u) {
            l2_discard_128b(hb + (size_t)li * 128u);
        }
    }
#else
    (void)tmapW; (void)tmapXh; (void)W_sf_T; (void)X_sf_1t_T;
    (void)X_scale2; (void)Y; (void)M; (void)N; (void)K; (void)w_scale2; (void)pdl_flags;
    (void)X_qh_disc; (void)d_bn_done; (void)relu2_clamp; (void)use_snkx;
#endif
}

/* Wave 22A: 3-stage Early-TMA 1-Term NVFP4 OMMA.SF.16864 BM=256xBN=128xBK=128 (256t, 8w/CTA, 1 CTA/SM):
 * Clean-room port of Qwen4 BN256-3S — halves X TMA traffic on tall M (gdp_in 14464, shared_up 4096)
 * with coalesced 256-bit STG.256 epilogue, 0-ULP bit-exact to 128t_128x128x128_1term (STACK:0 LOCAL:0). */
static constexpr uint32_t M5_NVFP4_BM256_3S_SMEM_BYTES = 75776u;

template <bool ACCUMULATE, bool ST_CS, bool FUSE_RELU2 = false>
__global__ void __launch_bounds__(256, 1) k_m5_nvfp4_omma_tma_256t_256x128x128_1term(
    const __grid_constant__ CUtensorMap tmapW,
    const __grid_constant__ CUtensorMap tmapXh,
    const uint2* __restrict__ W_sf_T,
    const uint2* __restrict__ X_sf_1t_T,
    const float* __restrict__ X_scale2,
    __nv_bfloat16* __restrict__ Y,
    uint32_t M, uint32_t N, uint32_t K,
    float w_scale2,
    uint32_t pdl_flags = 0u,
    const uint8_t* __restrict__ X_qh_disc = nullptr,
    uint32_t* __restrict__ d_bn_done = nullptr,
    float relu2_clamp = 0.0f)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    uint32_t bm_idx, bn_idx;
    m5_nvfp4_cta_swizzle_tma(M, N, K, bm_idx, bn_idx);

    const uint32_t bm0  = bm_idx * 256u;
    const uint32_t bn0  = bn_idx * 128u;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t wm   = warp >> 1; /* 0..3 -> 64 W-rows/warp (256 total) */
    const uint32_t wn   = warp & 1u; /* 0..1 -> 64 tokens/warp (128 total) */
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    extern __shared__ __align__(1024) uint8_t dsm[];
    struct SmB256 {
        union {
            struct {
                alignas(128) uint4 s_xh[3][128][4]; /* 24,576 B */
                alignas(128) uint4 s_w[3][256][4];  /* 49,152 B -> 73,728 B */
            } p;
            struct {
                alignas(128) __nv_bfloat16 s_out[128][264]; /* 67,584 B */
                alignas(16)  float         s_xs2[128];      /*    512 B */
            } e;
        } u;
        uint64_t mb[3];
        uint32_t s_is_last;
    };
    static_assert(sizeof(SmB256) <= M5_NVFP4_BM256_3S_SMEM_BYTES, "NVFP4 BM256-3S SMEM exceeds budget");
    SmB256& sm = *reinterpret_cast<SmB256*>(dsm);

    const uint32_t n_k128 = K >> 7;
    const bool     use_h1 = (M >= 3072u && N >= 2048u && K <= 4096u);
    const uint64_t h_ef   = (tid == 0u && use_h1) ? l2_evict_first_policy() : 0ull;
    const uint64_t h_el   = (tid == 0u && use_h1) ? m5_l2_evict_last_policy() : 0ull;

    if (tid == 0u) {
        m5_mbar_init(&sm.mb[0], 1u);
        m5_mbar_init(&sm.mb[1], 1u);
        m5_mbar_init(&sm.mb[2], 1u);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
        if (n_k128 > 0u) {
            m5_mbar_expect_tx(&sm.mb[0], 24576u);
            if (use_h1) {
                m5_tma_load_2d_hint(&sm.u.p.s_w[0][0][0],   &tmapW, &sm.mb[0], 0, (int32_t)bm0,          h_ef);
                m5_tma_load_2d_hint(&sm.u.p.s_w[0][128][0], &tmapW, &sm.mb[0], 0, (int32_t)(bm0 + 128u), h_ef);
            } else {
                m5_tma_load_2d(&sm.u.p.s_w[0][0][0],   &tmapW, &sm.mb[0], 0, (int32_t)bm0);
                m5_tma_load_2d(&sm.u.p.s_w[0][128][0], &tmapW, &sm.mb[0], 0, (int32_t)(bm0 + 128u));
            }
        }
    }
    __syncthreads();

    m5_pdl_wait(pdl_flags);

    auto issue = [&](uint32_t st, uint32_t k128) {
        if (tid == 0u) {
            m5_mbar_expect_tx(&sm.mb[st], 24576u);
            const int32_t kc = (int32_t)(k128 << 6);
            if (use_h1) {
                m5_tma_load_2d_hint(&sm.u.p.s_xh[st][0][0],  &tmapXh, &sm.mb[st], kc, (int32_t)bn0,          h_el);
                m5_tma_load_2d_hint(&sm.u.p.s_w[st][0][0],   &tmapW,  &sm.mb[st], kc, (int32_t)bm0,          h_ef);
                m5_tma_load_2d_hint(&sm.u.p.s_w[st][128][0], &tmapW,  &sm.mb[st], kc, (int32_t)(bm0 + 128u), h_ef);
            } else {
                m5_tma_load_2d(&sm.u.p.s_xh[st][0][0],  &tmapXh, &sm.mb[st], kc, (int32_t)bn0);
                m5_tma_load_2d(&sm.u.p.s_w[st][0][0],   &tmapW,  &sm.mb[st], kc, (int32_t)bm0);
                m5_tma_load_2d(&sm.u.p.s_w[st][128][0], &tmapW,  &sm.mb[st], kc, (int32_t)(bm0 + 128u));
            }
        }
    };
    if (n_k128 > 0u && tid == 0u) {
        if (use_h1) {
            m5_tma_load_2d_hint(&sm.u.p.s_xh[0][0][0], &tmapXh, &sm.mb[0], 0, (int32_t)bn0, h_el);
        } else {
            m5_tma_load_2d(&sm.u.p.s_xh[0][0][0], &tmapXh, &sm.mb[0], 0, (int32_t)bn0);
        }
    }
    if (n_k128 > 1u) issue(1u, 1u);

    float d0[4][8], d1[4][8], d2[4][8], d3[4][8];
    #pragma unroll
    for (int im = 0; im < 4; ++im) {
        #pragma unroll
        for (int in = 0; in < 8; ++in) {
            d0[im][in] = 0.0f; d1[im][in] = 0.0f; d2[im][in] = 0.0f; d3[im][in] = 0.0f;
        }
    }

    const bool     wn_active     = (bn0 + wn * 64u < N);
    const uint32_t ldm_tok_local = (lane & 7u) + ((lane >> 4) * 8u);
    const uint32_t ldm_c4_half   = (lane >> 3) & 1u;
    const uint32_t ldm_w_row0    = wm * 64u + (lane & 15u);
    const uint32_t ldm_w_c4_off  = (lane >> 4) & 1u;
    const uint32_t r0            = bm0 + wm * 64u + g + ((t & 1u) ? 8u : 0u);
    const bool     vt            = (t < 2u);
    const uint32_t t0            = bn0 + wn * 64u + t * 8u + g;
    const uint32_t t1            = t0 + 32u;
    const uint32_t x0            = wn * 64u + ldm_tok_local;

    uint2 sfa0 = (n_k128 > 0u && vt && r0 < M)       ? m5_pdl_ld_u2(&W_sf_T[r0])       : make_uint2(0u, 0u);
    uint2 sfa1 = (n_k128 > 0u && vt && r0 + 16u < M) ? m5_pdl_ld_u2(&W_sf_T[r0 + 16u]) : make_uint2(0u, 0u);
    uint2 sfa2 = (n_k128 > 0u && vt && r0 + 32u < M) ? m5_pdl_ld_u2(&W_sf_T[r0 + 32u]) : make_uint2(0u, 0u);
    uint2 sfa3 = (n_k128 > 0u && vt && r0 + 48u < M) ? m5_pdl_ld_u2(&W_sf_T[r0 + 48u]) : make_uint2(0u, 0u);
    uint2 sfb0 = (n_k128 > 0u && t0 < N)             ? m5_pdl_ld_u2(&X_sf_1t_T[t0])    : make_uint2(0u, 0u);
    uint2 sfb1 = (n_k128 > 0u && t1 < N)             ? m5_pdl_ld_u2(&X_sf_1t_T[t1])    : make_uint2(0u, 0u);

    uint32_t st      = 0u;
    uint32_t ph_mask = 0u;
    for (uint32_t k128 = 0u; k128 < n_k128; ++k128) {
        const uint32_t st1 = (st + 1u == 3u) ? 0u : (st + 1u);
        const uint32_t st2 = (st1 + 1u == 3u) ? 0u : (st1 + 1u);
        if (k128 + 2u < n_k128) issue(st2, k128 + 2u);
        m5_mbar_wait(&sm.mb[st], (ph_mask >> st) & 1u);
        ph_mask ^= (1u << st);

        uint32_t a0[4], a1[4], a2[4], a3[4];
        uint32_t bh0 = 0u, bh1 = 0u, bh2 = 0u, bh3 = 0u;
        if (wn_active) {
            m5_nvfp4_compute_ks0_1term<256u>(
                d0, d1, d2, d3, a0, a1, a2, a3, bh0, bh1, bh2, bh3,
                sm.u.p.s_w[st], sm.u.p.s_xh[st],
                ldm_w_row0, ldm_w_c4_off, x0, ldm_c4_half,
                sfa0.x, sfa1.x, sfa2.x, sfa3.x,
                sfb0.x, sfb1.x);
        }

        const bool   has_n = (k128 + 1u < n_k128);
        const size_t nk    = (size_t)(k128 + 1u);
        const uint2  n_a0  = (has_n && vt && r0 < M)       ? m5_pdl_ld_u2(&W_sf_T[nk * M + r0])       : make_uint2(0u, 0u);
        const uint2  n_a1  = (has_n && vt && r0 + 16u < M) ? m5_pdl_ld_u2(&W_sf_T[nk * M + r0 + 16u]) : make_uint2(0u, 0u);
        const uint2  n_a2  = (has_n && vt && r0 + 32u < M) ? m5_pdl_ld_u2(&W_sf_T[nk * M + r0 + 32u]) : make_uint2(0u, 0u);
        const uint2  n_a3  = (has_n && vt && r0 + 48u < M) ? m5_pdl_ld_u2(&W_sf_T[nk * M + r0 + 48u]) : make_uint2(0u, 0u);
        const uint2  n_b0  = (has_n && t0 < N)             ? m5_pdl_ld_u2(&X_sf_1t_T[nk * N + t0])    : make_uint2(0u, 0u);
        const uint2  n_b1  = (has_n && t1 < N)             ? m5_pdl_ld_u2(&X_sf_1t_T[nk * N + t1])    : make_uint2(0u, 0u);

        if (wn_active) {
            m5_nvfp4_compute_ks1_1term(
                d0, d1, d2, d3, a0, a1, a2, a3, bh0, bh1, bh2, bh3,
                sm.u.p.s_xh[st],
                x0, ldm_c4_half,
                sfa0.y, sfa1.y, sfa2.y, sfa3.y,
                sfb0.y, sfb1.y);
        }
        __syncthreads();
        sfa0 = n_a0; sfa1 = n_a1; sfa2 = n_a2; sfa3 = n_a3;
        sfb0 = n_b0; sfb1 = n_b1;
        st   = st1;
    }

    if (tid < 128u) {
        sm.u.e.s_xs2[tid] = (bn0 + tid < N) ? (pdl_load_dep_f32(&X_scale2[bn0 + tid]) * w_scale2) : 0.0f;
    }
    if (tid == 0u) {
        sm.s_is_last = (d_bn_done != nullptr &&
                        m5_atom_global_acq_rel_add_u32(&d_bn_done[bn_idx], 1u) == (gridDim.x - 1u)) ? 1u : 0u;
    }
    if constexpr (ACCUMULATE) {
        const uint64_t y_ef_pol = ST_CS ? l2_evict_first_policy() : 0ull;
        #pragma unroll
        for (uint32_t it = 0u; it < 16u; ++it) {
            const uint32_t idx = tid + it * 256u;
            const uint32_t tok = idx >> 5;  /* 0..127 */
            const uint32_t c8  = idx & 31u; /* 0..31 -> 256 cols */
            const uint32_t gt  = bn0 + tok;
            const uint32_t gm  = bm0 + c8 * 8u;
            if (gt < N) {
                if (((M & 7u) == 0u) && (gm + 8u <= M)) {
                    const uint4* ysrc = reinterpret_cast<const uint4*>(Y + (size_t)gt * M + gm);
                    *reinterpret_cast<uint4*>(&sm.u.e.s_out[tok][c8 * 8u]) =
                        ST_CS ? ld_evict_first_u4(ysrc, y_ef_pol) : *ysrc;
                } else if (gm < M) {
                    #pragma unroll 1
                    for (uint32_t j = 0u; j < 8u && gm + j < M; ++j) {
                        sm.u.e.s_out[tok][c8 * 8u + j] = Y[(size_t)gt * M + gm + j];
                    }
                }
            }
        }
    }
    __syncthreads();

    if (wn_active) {
        #pragma unroll
        for (uint32_t im = 0u; im < 4u; ++im) {
            const uint32_t rr0 = wm * 64u + im * 16u + g;
            const uint32_t rr1 = rr0 + 8u;
            const uint32_t gr0 = bm0 + rr0;
            const uint32_t gr1 = bm0 + rr1;
            #pragma unroll
            for (uint32_t in = 0u; in < 8u; ++in) {
                const uint32_t ta = wn * 64u + in * 8u + t * 2u;
                const uint32_t tb = ta + 1u;
                const float sa = sm.u.e.s_xs2[ta];
                const float sb = sm.u.e.s_xs2[tb];
                float v0 = d0[im][in] * sa;
                float v1 = d1[im][in] * sb;
                float v2 = d2[im][in] * sa;
                float v3 = d3[im][in] * sb;
                if constexpr (ACCUMULATE) {
                    const uint32_t gta = bn0 + ta;
                    const uint32_t gtb = bn0 + tb;
                    if (gta < N) {
                        if (gr0 < M) v0 += __bfloat162float(sm.u.e.s_out[ta][rr0]);
                        if (gr1 < M) v2 += __bfloat162float(sm.u.e.s_out[ta][rr1]);
                    }
                    if (gtb < N) {
                        if (gr0 < M) v1 += __bfloat162float(sm.u.e.s_out[tb][rr0]);
                        if (gr1 < M) v3 += __bfloat162float(sm.u.e.s_out[tb][rr1]);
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

    const float    inv_clamp = (FUSE_RELU2 && relu2_clamp > 0.0f) ? fast_rcp_f32(relu2_clamp) : 0.0f;
    const uint64_t y_ef_pol  = ST_CS ? l2_evict_first_policy() : 0ull;
    const bool     vec256_ok = ((M & 15u) == 0u) && ((((uintptr_t)Y) & 31u) == 0u);
    if (vec256_ok) {
        #pragma unroll
        for (uint32_t it = 0u; it < 8u; ++it) {
            const uint32_t idx = tid + it * 256u;
            const uint32_t tok = idx >> 4;  /* 0..127 */
            const uint32_t c16 = idx & 15u; /* 0..15 -> 256 cols = 512 B/half-warp */
            const uint32_t gt  = bn0 + tok;
            const uint32_t gm  = bm0 + c16 * 16u;
            if (gt < N && gm + 16u <= M) {
                uint4 lo = *reinterpret_cast<const uint4*>(&sm.u.e.s_out[tok][c16 * 16u]);
                uint4 hi = *reinterpret_cast<const uint4*>(&sm.u.e.s_out[tok][c16 * 16u + 8u]);
                if constexpr (FUSE_RELU2) {
                    lo = m5_bf16x8_fast_clamped_relu2(lo, relu2_clamp, inv_clamp);
                    hi = m5_bf16x8_fast_clamped_relu2(hi, relu2_clamp, inv_clamp);
                }
                __nv_bfloat16* dst = Y + (size_t)gt * M + gm;
                if constexpr (ST_CS) {
                    m5_st_ef_256b(dst, y_ef_pol, lo, hi);
                } else {
                    uint4* d4 = reinterpret_cast<uint4*>(dst);
                    d4[0] = lo;
                    d4[1] = hi;
                }
            }
        }
    } else {
        #pragma unroll
        for (uint32_t it = 0u; it < 16u; ++it) {
            const uint32_t idx = tid + it * 256u;
            const uint32_t tok = idx >> 5;
            const uint32_t c8  = idx & 31u;
            const uint32_t gt  = bn0 + tok;
            const uint32_t gm  = bm0 + c8 * 8u;
            if (gt < N) {
                if (((M & 7u) == 0u) && (gm + 8u <= M)) {
                    uint4 v = *reinterpret_cast<const uint4*>(&sm.u.e.s_out[tok][c8 * 8u]);
                    if constexpr (FUSE_RELU2) {
                        v = m5_bf16x8_fast_clamped_relu2(v, relu2_clamp, inv_clamp);
                    }
                    if constexpr (ST_CS) {
                        m5_st_cs_u4(Y + (size_t)gt * M + gm, v);
                    } else {
                        *reinterpret_cast<uint4*>(Y + (size_t)gt * M + gm) = v;
                    }
                } else if (gm < M) {
                    #pragma unroll 1
                    for (uint32_t j = 0u; j < 8u && gm + j < M; ++j) {
                        __nv_bfloat16 val = sm.u.e.s_out[tok][c8 * 8u + j];
                        if constexpr (FUSE_RELU2) {
                            val = __float2bfloat16_rn(
                                m5_fast_clamped_relu2(__bfloat162float(val), relu2_clamp, inv_clamp));
                        }
                        Y[(size_t)gt * M + gm + j] = val;
                    }
                }
            }
        }
    }
    if (sm.s_is_last && X_qh_disc != nullptr &&
        ((((uintptr_t)X_qh_disc) & 127u) == 0u) && bn0 < N) {
        const uint32_t rows    = (N - bn0 < 128u) ? (N - bn0) : 128u;
        const size_t   k_half  = (size_t)(K >> 1);
        const uint32_t n_lines = (uint32_t)(((size_t)rows * k_half) >> 7);
        const uint8_t* hb      = X_qh_disc + (size_t)bn0 * k_half;
        #pragma unroll 4
        for (uint32_t li = tid; li < n_lines; li += 256u) {
            l2_discard_128b(hb + (size_t)li * 128u);
        }
    }
#else
    (void)tmapW; (void)tmapXh; (void)W_sf_T; (void)X_sf_1t_T;
    (void)X_scale2; (void)Y; (void)M; (void)N; (void)K; (void)w_scale2; (void)pdl_flags;
    (void)X_qh_disc; (void)d_bn_done; (void)relu2_clamp;
#endif
}

/* Fallback cp.async Native SM121 MXFP8 QMMA.SF.16832 GEMM with coalesced W_sf_T / X_sf_T (used if TMA unavailable). */
template <bool ACCUMULATE>
__global__ void __launch_bounds__(256, 2) k_m5_mxfp8_omma_gemm_128x128x64(
    const uint8_t* __restrict__ W_e4m3,
    const uint32_t* __restrict__ W_sf_T,
    const uint8_t* __restrict__ X_e4m3,
    const uint32_t* __restrict__ X_sf_T,
    __nv_bfloat16* __restrict__ Y,
    uint32_t M, uint32_t N, uint32_t K)
{
    uint32_t bm_idx, bn_idx;
    m5_mxfp8_cta_swizzle(K, bm_idx, bn_idx);

    const uint32_t bm0  = bm_idx * 128u;
    const uint32_t bn0  = bn_idx * 128u;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t wm   = warp >> 1; /* 0..3 (32 rows) */
    const uint32_t wn   = warp & 1u; /* 0..1 (64 toks) */
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    __shared__ union {
        struct {
            alignas(16) uint4 s_x[3][128][4]; /* 24 KiB */
            alignas(16) uint4 s_w[3][128][4]; /* 24 KiB -> 48 KiB total (2 CTAs/SM!) */
        } p;
        alignas(16) __nv_bfloat16 s_out[128][136]; /* 34,816 B (padded +8 to kill epilogue bank conflicts!) */
    } sm;

    float d0[2][8], d1[2][8], d2[2][8], d3[2][8];
    #pragma unroll
    for (int im = 0; im < 2; ++im) {
        #pragma unroll
        for (int in = 0; in < 8; ++in) {
            d0[im][in] = 0.0f; d1[im][in] = 0.0f; d2[im][in] = 0.0f; d3[im][in] = 0.0f;
        }
    }

    const uint32_t n_k64     = K >> 6;
    const uint32_t r0_ld     = tid >> 2; /* 0..63 */
    const uint32_t c4_ld     = tid & 3u; /* 0..3 */
    const bool     wn_active = (bn0 + wn * 64u < N);

    const uint32_t gx0 = bn0 + r0_ld, gx1 = gx0 + 64u;
    const uint32_t gw0 = bm0 + r0_ld, gw1 = gw0 + 64u;
    const bool     vx0 = (gx0 < N), vx1 = (gx1 < N);
    const bool     vw0 = (gw0 < M), vw1 = (gw1 < M);
    const uint8_t* xp0 = vx0 ? (X_e4m3 + (size_t)gx0 * K + c4_ld * 16u) : X_e4m3;
    const uint8_t* wp0 = vw0 ? (W_e4m3 + (size_t)gw0 * K + c4_ld * 16u) : W_e4m3;
    const uint32_t sw_r = m5_swiz_w64_u4(r0_ld, c4_ld);

    auto issue_k64 = [&](uint32_t st, uint32_t k64_idx) {
        const uint32_t k0 = k64_idx << 6;
        const size_t   step64 = (size_t)64u * K;
        m5_cp_async_cg_16(&sm.p.s_x[st][r0_ld][sw_r],       xp0 + k0, vx0 ? 16 : 0);
        m5_cp_async_cg_16(&sm.p.s_x[st][r0_ld + 64u][sw_r], vx1 ? (xp0 + step64 + k0) : X_e4m3, vx1 ? 16 : 0);
        m5_cp_async_cg_16(&sm.p.s_w[st][r0_ld][sw_r],       wp0 + k0, vw0 ? 16 : 0);
        m5_cp_async_cg_16(&sm.p.s_w[st][r0_ld + 64u][sw_r], vw1 ? (wp0 + step64 + k0) : W_e4m3, vw1 ? 16 : 0);
        cp_async_commit();
    };

    if (n_k64 > 0u) issue_k64(0u, 0u);
    if (n_k64 > 1u) issue_k64(1u, 1u);

    const uint32_t ldm_tok_local = (lane & 7u) + ((lane >> 4) * 8u);
    const uint32_t ldm_c4_half   = (lane >> 3) & 1u;
    const uint32_t ldm_w_row0    = wm * 32u + (lane & 15u);
    const uint32_t ldm_w_c4_off  = (lane >> 4) & 1u;
    const uint32_t r_sf_a        = bm0 + wm * 32u + g + ((t & 1u) ? 8u : 0u);
    const uint32_t r_sf_b        = r_sf_a + 16u;
    const uint32_t t_sf_0        = bn0 + wn * 64u + t * 8u + g;
    const uint32_t t_sf_1        = t_sf_0 + 32u;
    const bool     vsfa_a        = (t < 2u) && (r_sf_a < M);
    const bool     vsfa_b        = (t < 2u) && (r_sf_b < M);
    const bool     vsfb_0        = (t_sf_0 < N);
    const bool     vsfb_1        = (t_sf_1 < N);
    const uint32_t x0            = wn * 64u + ldm_tok_local;

    uint32_t sfa_a  = (n_k64 > 0u && vsfa_a) ? W_sf_T[r_sf_a] : 0u;
    uint32_t sfa_b  = (n_k64 > 0u && vsfa_b) ? W_sf_T[r_sf_b] : 0u;
    uint32_t sfb_q0 = (n_k64 > 0u && vsfb_0) ? X_sf_T[t_sf_0] : 0u;
    uint32_t sfb_q1 = (n_k64 > 0u && vsfb_1) ? X_sf_T[t_sf_1] : 0u;

    uint32_t st = 0u;
    for (uint32_t k64 = 0u; k64 < n_k64; k64 += 2u) {
        const uint32_t st1 = (st + 1u == 3u) ? 0u : (st + 1u);
        const uint32_t st2 = (st1 + 1u == 3u) ? 0u : (st1 + 1u);
        if (k64 + 1u < n_k64) {
            m5_cp_async_wait<1>();
        } else {
            m5_cp_async_wait<0>();
        }
        __syncthreads();
        if (k64 + 2u < n_k64) issue_k64(st2, k64 + 2u);

        if (wn_active) {
            m5_mxfp8_compute_k64<0u, 1u>(
                d0, d1, d2, d3, sm.p.s_w[st], sm.p.s_x[st],
                ldm_w_row0, ldm_w_c4_off, x0, ldm_c4_half,
                sfa_a, sfa_b, sfb_q0, sfb_q1);
        }

        if (k64 + 1u < n_k64) {
            if (k64 + 2u < n_k64) {
                m5_cp_async_wait<1>();
            } else {
                m5_cp_async_wait<0>();
            }
            __syncthreads();
            if (k64 + 3u < n_k64) issue_k64(st, k64 + 3u);

            const size_t   nk128 = (size_t)((k64 + 2u) >> 1);
            const uint32_t nsf_a = (k64 + 2u < n_k64 && vsfa_a) ? W_sf_T[nk128 * M + r_sf_a] : 0u;
            const uint32_t nsf_b = (k64 + 2u < n_k64 && vsfa_b) ? W_sf_T[nk128 * M + r_sf_b] : 0u;
            const uint32_t nsf_0 = (k64 + 2u < n_k64 && vsfb_0) ? X_sf_T[nk128 * N + t_sf_0] : 0u;
            const uint32_t nsf_1 = (k64 + 2u < n_k64 && vsfb_1) ? X_sf_T[nk128 * N + t_sf_1] : 0u;
            if (wn_active) {
                m5_mxfp8_compute_k64<2u, 3u>(
                    d0, d1, d2, d3, sm.p.s_w[st1], sm.p.s_x[st1],
                    ldm_w_row0, ldm_w_c4_off, x0, ldm_c4_half,
                    sfa_a, sfa_b, sfb_q0, sfb_q1);
            }
            sfa_a = nsf_a; sfa_b = nsf_b; sfb_q0 = nsf_0; sfb_q1 = nsf_1;
        }
        st = st2;
    }
    __syncthreads();

    if constexpr (ACCUMULATE) {
        #pragma unroll
        for (uint32_t it = 0u; it < 8u; ++it) {
            const uint32_t idx = tid + it * 256u;
            const uint32_t tok = idx >> 4;
            const uint32_t c8  = idx & 15u;
            const uint32_t gt  = bn0 + tok;
            const uint32_t gm  = bm0 + c8 * 8u;
            if (gt < N) {
                if (((M & 7u) == 0u) && (gm + 8u <= M)) {
                    *reinterpret_cast<uint4*>(&sm.s_out[tok][c8 * 8u]) =
                        *reinterpret_cast<const uint4*>(Y + (size_t)gt * M + gm);
                } else if (gm < M) {
                    #pragma unroll 1
                    for (uint32_t j = 0u; j < 8u && gm + j < M; ++j) {
                        sm.s_out[tok][c8 * 8u + j] = Y[(size_t)gt * M + gm + j];
                    }
                }
            }
        }
        __syncthreads();
    }

    if (wn_active) {
        #pragma unroll
        for (uint32_t im = 0u; im < 2u; ++im) {
            const uint32_t r0  = wm * 32u + im * 16u + g;
            const uint32_t r1  = r0 + 8u;
            const uint32_t gr0 = bm0 + r0;
            const uint32_t gr1 = bm0 + r1;
            #pragma unroll
            for (uint32_t in = 0u; in < 8u; ++in) {
                const uint32_t ta = wn * 64u + in * 8u + t * 2u;
                const uint32_t tb = ta + 1u;
                float v0 = d0[im][in], v1 = d1[im][in], v2 = d2[im][in], v3 = d3[im][in];
                if constexpr (ACCUMULATE) {
                    const uint32_t gta = bn0 + ta;
                    const uint32_t gtb = bn0 + tb;
                    if (gta < N) {
                        if (gr0 < M) v0 += __bfloat162float(sm.s_out[ta][r0]);
                        if (gr1 < M) v2 += __bfloat162float(sm.s_out[ta][r1]);
                    }
                    if (gtb < N) {
                        if (gr0 < M) v1 += __bfloat162float(sm.s_out[tb][r0]);
                        if (gr1 < M) v3 += __bfloat162float(sm.s_out[tb][r1]);
                    }
                }
                sm.s_out[ta][r0] = __float2bfloat16_rn(v0);
                sm.s_out[ta][r1] = __float2bfloat16_rn(v2);
                sm.s_out[tb][r0] = __float2bfloat16_rn(v1);
                sm.s_out[tb][r1] = __float2bfloat16_rn(v3);
            }
        }
    }
    __syncthreads();

    #pragma unroll
    for (uint32_t it = 0u; it < 8u; ++it) {
        const uint32_t idx = tid + it * 256u;
        const uint32_t tok = idx >> 4;
        const uint32_t c8  = idx & 15u;
        const uint32_t gt  = bn0 + tok;
        const uint32_t gm  = bm0 + c8 * 8u;
        if (gt < N) {
            if (((M & 7u) == 0u) && (gm + 8u <= M)) {
                *reinterpret_cast<uint4*>(Y + (size_t)gt * M + gm) =
                    *reinterpret_cast<const uint4*>(&sm.s_out[tok][c8 * 8u]);
            } else if (gm < M) {
                #pragma unroll 1
                for (uint32_t j = 0u; j < 8u && gm + j < M; ++j) {
                    Y[(size_t)gt * M + gm + j] = sm.s_out[tok][c8 * 8u + j];
                }
            }
        }
    }
}

__device__ __forceinline__ void m5_e4m3x4_scaled_to_bf16x2x2(
    uint32_t qw, uint32_t sc, uint32_t& lo, uint32_t& hi)
{
    asm("{\n\t"
        ".reg .b16 h0, h1;\n\t"
        ".reg .b32 b0, b1;\n\t"
        "mov.b32 {h0, h1}, %2;\n\t"
        "cvt.rn.bf16x2.e4m3x2 b0, h0;\n\t"
        "cvt.rn.bf16x2.e4m3x2 b1, h1;\n\t"
        "mul.bf16x2 %0, b0, %3;\n\t"
        "mul.bf16x2 %1, b1, %3;\n\t"
        "}" : "=r"(lo), "=r"(hi) : "r"(qw), "r"(sc));
}

/* Repack 4 E4M3 bytes/thread from ldmatrix.x4 (t=0..3 holds [0..3],[4..7],[8..11],[12..15])
 * into m16n8k16 k-layout (t=0..3 holds [t*2,t*2+1, 8+t*2,8+t*2+1]). */
__device__ __forceinline__ uint32_t m5_repack_e4m3_for_mma(uint32_t w, uint32_t lane) {
    const uint32_t base = lane & ~3u;
    const uint32_t t    = lane & 3u;
    const uint32_t a    = __shfl_sync(0xffffffffu, w, base | (t >> 1));
    const uint32_t b    = __shfl_sync(0xffffffffu, w, base | (2u | (t >> 1)));
    const uint32_t sel  = (t & 1u) ? 0x7632u : 0x5410u;
    uint32_t out;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(out) : "r"(a), "r"(b), "r"(sel));
    return out;
}

/* Bespoke SM121 W8A16 MXFP8 (E4M3 + UE8M0 block-32) x BF16 -> BF16 Tensor Core GEMM.
 * Zero cuBLASLt cold-start, zero BF16 weight staging, 100% W8A16 bit-exact.
 * Tile: BM=128 (W rows), BN=128 (tokens), BK=64, 2-stage cp.async, 256 threads (2 CTAs/SM). */
template <bool ACCUMULATE>
__global__ void __launch_bounds__(256, 2) k_m5_w8a16_mxfp8_gemm_128x128x64(
    const uint8_t* __restrict__ W_e4m3,
    const uint8_t* __restrict__ W_scale,
    const __nv_bfloat16* __restrict__ X,
    __nv_bfloat16* __restrict__ Y,
    uint32_t M, uint32_t N, uint32_t K)
{
    /* 2D L2-friendly CTA swizzle (group 4 N-tiles per M-sweep) */
    const uint32_t n_tiles       = gridDim.y;
    const uint32_t m_tiles       = gridDim.x;
    const uint32_t flat          = blockIdx.y * m_tiles + blockIdx.x;
    const uint32_t grp_n         = 4u;
    const uint32_t tiles_per_grp = m_tiles * grp_n;
    const uint32_t grp_id        = flat / tiles_per_grp;
    const uint32_t rem           = flat - grp_id * tiles_per_grp;
    const uint32_t n_base        = grp_id * grp_n;
    const uint32_t grp_w         = (n_tiles - n_base < grp_n) ? (n_tiles - n_base) : grp_n;
    const uint32_t bm_idx        = rem / grp_w;
    const uint32_t bn_idx        = n_base + (rem - bm_idx * grp_w);

    const uint32_t bm0  = bm_idx * 128u;
    const uint32_t bn0  = bn_idx * 128u;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t wm   = warp >> 1; /* 0..3 (32 rows) */
    const uint32_t wn   = warp & 1u; /* 0..1 (64 toks) */
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    __shared__ union {
        struct {
            alignas(16) uint4    s_x[2][128][8];   /* 32 KiB */
            alignas(16) uint4    s_w[2][128][4];   /* 16 KiB */
            alignas(16) uint16_t s_sc[2][128];     /* 0.5 KiB */
        } p;
        alignas(16) __nv_bfloat16 s_out[128][128]; /* 32 KiB */
    } sm;

    float d0[2][8], d1[2][8], d2[2][8], d3[2][8];
    #pragma unroll
    for (int im = 0; im < 2; ++im) {
        #pragma unroll
        for (int in = 0; in < 8; ++in) {
            d0[im][in] = 0.0f; d1[im][in] = 0.0f; d2[im][in] = 0.0f; d3[im][in] = 0.0f;
        }
    }

    const uint64_t pol   = l2_evict_first_policy();
    const uint32_t kb    = K >> 5;
    const uint32_t n_k64 = K >> 6;
    const bool     wn_active = (bn0 + wn * 64u < N);

    const uint32_t xr0 = tid >> 3; /* 0..31 */
    const uint32_t xc8 = tid & 7u; /* 0..7 */
    const uint32_t wr0 = tid >> 2; /* 0..63 */
    const uint32_t wc4 = tid & 3u; /* 0..3 */

    auto issue_k64 = [&](uint32_t st, uint32_t k64_idx) {
        const uint32_t k0 = k64_idx << 6;
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            const uint32_t r  = xr0 + i * 32u;
            const uint32_t gr = bn0 + r;
            const bool     v  = (gr < N);
            cp_async_ca_16(&sm.p.s_x[st][r][m5_swiz_x64_u4(r, xc8)],
                           v ? (X + (size_t)gr * K + k0 + xc8 * 8u) : X, v ? 16 : 0);
        }
        #pragma unroll
        for (uint32_t i = 0u; i < 2u; ++i) {
            const uint32_t r  = wr0 + i * 64u;
            const uint32_t gr = bm0 + r;
            const bool     v  = (gr < M);
            cp_async_cg_16_hint(&sm.p.s_w[st][r][m5_swiz_w64_u4(r, wc4)],
                                v ? (W_e4m3 + (size_t)gr * K + k0 + wc4 * 16u) : W_e4m3, v ? 16 : 0, pol);
        }
        if (tid < 128u) {
            const uint32_t gr = bm0 + tid;
            if (gr < M) {
                const uint8_t* sp = W_scale + (size_t)gr * kb + (k64_idx << 1);
                sm.p.s_sc[st][tid] = (uint16_t)sp[0] | ((uint16_t)sp[1] << 8);
            } else {
                sm.p.s_sc[st][tid] = 0u;
            }
        }
        cp_async_commit();
    };

    if (n_k64 > 0u) issue_k64(0u, 0u);

    const uint32_t ldm_tok_local = (lane & 7u) + ((lane >> 4) * 8u);
    const uint32_t ldm_c4_half   = (lane >> 3) & 1u;
    const uint32_t ldm_w_row     = wm * 32u + lane;

    const uint32_t r0a = wm * 32u + g;
    const uint32_t r1a = r0a + 8u;
    const uint32_t r0b = r0a + 16u;
    const uint32_t r1b = r0b + 8u;

    for (uint32_t k64 = 0u; k64 < n_k64; ++k64) {
        const uint32_t st = k64 & 1u;
        m5_cp_async_wait<0>();
        __syncthreads();
        if (k64 + 1u < n_k64) {
            issue_k64(st ^ 1u, k64 + 1u);
        }

        if (wn_active) {
            const uint16_t sc_pair_0a = sm.p.s_sc[st][r0a];
            const uint16_t sc_pair_1a = sm.p.s_sc[st][r1a];
            const uint16_t sc_pair_0b = sm.p.s_sc[st][r0b];
            const uint16_t sc_pair_1b = sm.p.s_sc[st][r1b];

            #pragma unroll
            for (uint32_t blk2 = 0u; blk2 < 2u; ++blk2) {
                const uint32_t shift = blk2 * 8u;
                const uint32_t sc0a  = m5_ue8m0_to_bf16x2((uint8_t)(sc_pair_0a >> shift));
                const uint32_t sc1a  = m5_ue8m0_to_bf16x2((uint8_t)(sc_pair_1a >> shift));
                const uint32_t sc0b  = m5_ue8m0_to_bf16x2((uint8_t)(sc_pair_0b >> shift));
                const uint32_t sc1b  = m5_ue8m0_to_bf16x2((uint8_t)(sc_pair_1b >> shift));

                #pragma unroll
                for (uint32_t sub = 0u; sub < 2u; ++sub) {
                    const uint32_t ks = blk2 * 2u + sub;
                    uint32_t rw0a, rw1a, rw0b, rw1b;
                    m5_ldmatrix_x4(rw0a, rw1a, rw0b, rw1b, &sm.p.s_w[st][ldm_w_row][m5_swiz_w64_u4(ldm_w_row, ks)]);

                    uint32_t a0_a, a2_a, a1_a, a3_a, a0_b, a2_b, a1_b, a3_b;
                    m5_e4m3x4_scaled_to_bf16x2x2(m5_repack_e4m3_for_mma(rw0a, lane), sc0a, a0_a, a2_a);
                    m5_e4m3x4_scaled_to_bf16x2x2(m5_repack_e4m3_for_mma(rw1a, lane), sc1a, a1_a, a3_a);
                    m5_e4m3x4_scaled_to_bf16x2x2(m5_repack_e4m3_for_mma(rw0b, lane), sc0b, a0_b, a2_b);
                    m5_e4m3x4_scaled_to_bf16x2x2(m5_repack_e4m3_for_mma(rw1b, lane), sc1b, a1_b, a3_b);

                    const uint32_t c8_x = ks * 2u + ldm_c4_half;
                    uint32_t b0_0, b1_0, b0_1, b1_1;
                    const uint32_t xrow0 = wn * 64u + ldm_tok_local;
                    m5_ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, &sm.p.s_x[st][xrow0][m5_swiz_x64_u4(xrow0, c8_x)]);

                    #pragma unroll
                    for (uint32_t np = 0u; np < 4u; ++np) {
                        uint32_t nb0_0, nb1_0, nb0_1, nb1_1;
                        if (np < 3u) {
                            const uint32_t nxrow = wn * 64u + (np + 1u) * 16u + ldm_tok_local;
                            m5_ldmatrix_x4(nb0_0, nb1_0, nb0_1, nb1_1, &sm.p.s_x[st][nxrow][m5_swiz_x64_u4(nxrow, c8_x)]);
                        }
                        mma_m16n8k16_bf16_f32(d0[0][np*2+0], d1[0][np*2+0], d2[0][np*2+0], d3[0][np*2+0], a0_a, a1_a, a2_a, a3_a, b0_0, b1_0);
                        mma_m16n8k16_bf16_f32(d0[0][np*2+1], d1[0][np*2+1], d2[0][np*2+1], d3[0][np*2+1], a0_a, a1_a, a2_a, a3_a, b0_1, b1_1);
                        mma_m16n8k16_bf16_f32(d0[1][np*2+0], d1[1][np*2+0], d2[1][np*2+0], d3[1][np*2+0], a0_b, a1_b, a2_b, a3_b, b0_0, b1_0);
                        mma_m16n8k16_bf16_f32(d0[1][np*2+1], d1[1][np*2+1], d2[1][np*2+1], d3[1][np*2+1], a0_b, a1_b, a2_b, a3_b, b0_1, b1_1);
                        if (np < 3u) {
                            b0_0 = nb0_0; b1_0 = nb1_0; b0_1 = nb0_1; b1_1 = nb1_1;
                        }
                    }
                }
            }
        }
    }
    __syncthreads();

    if constexpr (ACCUMULATE) {
        /* Coalesced 128-bit preload of Y into sm.s_out for exact FP32 accumulation (zero uncoalesced scalar LDG.U16!). */
        #pragma unroll
        for (uint32_t it = 0u; it < 8u; ++it) {
            const uint32_t idx = tid + it * 256u;
            const uint32_t tok = idx >> 4;
            const uint32_t c8  = idx & 15u;
            const uint32_t gt  = bn0 + tok;
            const uint32_t gm  = bm0 + c8 * 8u;
            if (gt < N) {
                if (((M & 7u) == 0u) && (gm + 8u <= M)) {
                    *reinterpret_cast<uint4*>(&sm.s_out[tok][c8 * 8u]) =
                        *reinterpret_cast<const uint4*>(Y + (size_t)gt * M + gm);
                } else if (gm < M) {
                    for (uint32_t j = 0u; j < 8u && gm + j < M; ++j) {
                        sm.s_out[tok][c8 * 8u + j] = Y[(size_t)gt * M + gm + j];
                    }
                }
            }
        }
        __syncthreads();
    }

    if (wn_active) {
        #pragma unroll
        for (uint32_t im = 0u; im < 2u; ++im) {
            const uint32_t r0  = wm * 32u + im * 16u + g;
            const uint32_t r1  = r0 + 8u;
            const uint32_t gr0 = bm0 + r0;
            const uint32_t gr1 = bm0 + r1;
            #pragma unroll
            for (uint32_t in = 0u; in < 8u; ++in) {
                const uint32_t ta = wn * 64u + in * 8u + t * 2u;
                const uint32_t tb = ta + 1u;
                float v0 = d0[im][in], v1 = d1[im][in], v2 = d2[im][in], v3 = d3[im][in];
                if constexpr (ACCUMULATE) {
                    const uint32_t gta = bn0 + ta;
                    const uint32_t gtb = bn0 + tb;
                    if (gta < N) {
                        if (gr0 < M) v0 += __bfloat162float(sm.s_out[ta][r0]);
                        if (gr1 < M) v2 += __bfloat162float(sm.s_out[ta][r1]);
                    }
                    if (gtb < N) {
                        if (gr0 < M) v1 += __bfloat162float(sm.s_out[tb][r0]);
                        if (gr1 < M) v3 += __bfloat162float(sm.s_out[tb][r1]);
                    }
                }
                sm.s_out[ta][r0] = __float2bfloat16_rn(v0);
                sm.s_out[ta][r1] = __float2bfloat16_rn(v2);
                sm.s_out[tb][r0] = __float2bfloat16_rn(v1);
                sm.s_out[tb][r1] = __float2bfloat16_rn(v3);
            }
        }
    }
    __syncthreads();

    #pragma unroll
    for (uint32_t it = 0u; it < 8u; ++it) {
        const uint32_t idx = tid + it * 256u;
        const uint32_t tok = idx >> 4;
        const uint32_t c8  = idx & 15u;
        const uint32_t gt  = bn0 + tok;
        const uint32_t gm  = bm0 + c8 * 8u;
        if (gt < N) {
            if (((M & 7u) == 0u) && (gm + 8u <= M)) {
                *reinterpret_cast<uint4*>(Y + (size_t)gt * M + gm) =
                    *reinterpret_cast<const uint4*>(&sm.s_out[tok][c8 * 8u]);
            } else if (gm < M) {
                for (uint32_t j = 0u; j < 8u && gm + j < M; ++j) {
                    Y[(size_t)gt * M + gm + j] = sm.s_out[tok][c8 * 8u + j];
                }
            }
        }
    }
}

static constexpr uint32_t M5_BF16_TMA_SMEM_BYTES = 49216u;

/* Early-TMA 128-thread (2x2 warps -> 64x64 warp tile = 4.0 HMMA/LDSM!) 3-stage BF16 GEMM (BM=128, BN=128, BK=32).
 * Achieves ~103 TF/s on fc1_lat/fc2_lat and speeds up BF16 router logits (~20-30% faster than 256t cp.async!). */
template <bool OUT_FP32, bool ACCUMULATE, bool ST_CS = false>
__global__ void __launch_bounds__(128, 2) k_m5_bf16_tma_128t_128x128x32(
    const __grid_constant__ CUtensorMap tmapW,
    const __grid_constant__ CUtensorMap tmapX,
    void* __restrict__ Y_raw,
    uint32_t M, uint32_t N, uint32_t K,
    uint32_t pdl_flags = 0u)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    const uint32_t m_tiles = gridDim.x;
    const uint32_t n_tiles = gridDim.y;
    const uint32_t flat    = blockIdx.y * m_tiles + blockIdx.x;
    uint32_t bm_idx, bn_idx;
    if (n_tiles > m_tiles) {
        const uint32_t grp_m = 6u;
        const uint32_t tpg   = n_tiles * grp_m;
        const uint32_t gid_b = flat / tpg;
        const uint32_t rem   = flat - gid_b * tpg;
        const uint32_t mb    = gid_b * grp_m;
        const uint32_t gh    = (m_tiles - mb < grp_m) ? (m_tiles - mb) : grp_m;
        bn_idx = rem / gh;
        bm_idx = mb + (rem - bn_idx * gh);
    } else {
        const uint32_t grp_n = (M >= 16384u) ? 16u : 8u;
        const uint32_t tpg   = m_tiles * grp_n;
        const uint32_t gid_b = flat / tpg;
        const uint32_t rem   = flat - gid_b * tpg;
        const uint32_t nb    = gid_b * grp_n;
        const uint32_t gw    = (n_tiles - nb < grp_n) ? (n_tiles - nb) : grp_n;
        bm_idx = rem / gw;
        bn_idx = nb + (rem - bm_idx * gw);
    }

    const uint32_t bm0  = bm_idx * 128u;
    const uint32_t bn0  = bn_idx * 128u;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t wm   = warp >> 1;
    const uint32_t wn   = warp & 1u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    extern __shared__ __align__(1024) uint8_t dsm[];
    struct Sm {
        union {
            struct {
                alignas(128) uint4 s_x[3][128][4]; /* 24,576 B */
                alignas(128) uint4 s_w[3][128][4]; /* 24,576 B */
            } p;
            alignas(128) __nv_bfloat16 s_out[128][136];    /* 34,816 B */
            alignas(128) float         s_out_f32[64][132]; /* 33,792 B */
        } u;
        uint64_t mb[3];
    };
    Sm& sm = *reinterpret_cast<Sm*>(dsm);

    if (tid == 0u) {
        m5_mbar_init(&sm.mb[0], 1u);
        m5_mbar_init(&sm.mb[1], 1u);
        m5_mbar_init(&sm.mb[2], 1u);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();

    const uint32_t n_k32  = K >> 5;
    const bool     use_h  = (!ST_CS && M <= 768u && N >= 1024u);
    const uint64_t h_el   = ((ST_CS || use_h) && tid == 0u) ? m5_l2_evict_last_policy() : 0ull;
    const uint64_t h_ef   = (use_h && tid == 0u) ? l2_evict_first_policy() : 0ull;
    auto issue = [&](uint32_t st, uint32_t k32) {
        if (tid == 0u) {
            m5_mbar_expect_tx(&sm.mb[st], 16384u);
            if constexpr (ST_CS) {
                m5_tma_load_2d_hint(&sm.u.p.s_x[st][0][0], &tmapX, &sm.mb[st], (int32_t)(k32 << 5), (int32_t)bn0, h_el);
                m5_tma_load_2d_hint(&sm.u.p.s_w[st][0][0], &tmapW, &sm.mb[st], (int32_t)(k32 << 5), (int32_t)bm0, h_el);
            } else if (use_h) {
                m5_tma_load_2d_hint(&sm.u.p.s_x[st][0][0], &tmapX, &sm.mb[st], (int32_t)(k32 << 5), (int32_t)bn0, h_ef);
                m5_tma_load_2d_hint(&sm.u.p.s_w[st][0][0], &tmapW, &sm.mb[st], (int32_t)(k32 << 5), (int32_t)bm0, h_el);
            } else {
                m5_tma_load_2d(&sm.u.p.s_x[st][0][0], &tmapX, &sm.mb[st], (int32_t)(k32 << 5), (int32_t)bn0);
                m5_tma_load_2d(&sm.u.p.s_w[st][0][0], &tmapW, &sm.mb[st], (int32_t)(k32 << 5), (int32_t)bm0);
            }
        }
    };
    if (n_k32 > 0u) issue(0u, 0u);
    if (n_k32 > 1u) issue(1u, 1u);

    float d0[4][8], d1[4][8], d2[4][8], d3[4][8];
    #pragma unroll
    for (int im = 0; im < 4; ++im) {
        #pragma unroll
        for (int in = 0; in < 8; ++in) {
            d0[im][in] = 0.0f; d1[im][in] = 0.0f; d2[im][in] = 0.0f; d3[im][in] = 0.0f;
        }
    }

    const bool     wn_active     = (bn0 + wn * 64u < N);
    const uint32_t ldm_tok_local = (lane & 7u) + ((lane >> 4) * 8u);
    const uint32_t ldm_c4_half   = (lane >> 3) & 1u;
    const uint32_t ldm_w_row0    = wm * 64u + (lane & 15u);
    const uint32_t ldm_w_c4_off  = (lane >> 4) & 1u;
    const uint32_t x0            = wn * 64u + ldm_tok_local;

    uint32_t st = 0u, ph_mask = 0u;
    for (uint32_t k32 = 0u; k32 < n_k32; ++k32) {
        const uint32_t st1 = (st + 1u == 3u) ? 0u : (st + 1u);
        const uint32_t st2 = (st1 + 1u == 3u) ? 0u : (st1 + 1u);
        if (k32 + 2u < n_k32) issue(st2, k32 + 2u);
        m5_mbar_wait(&sm.mb[st], (ph_mask >> st) & 1u);
        ph_mask ^= (1u << st);

        if (wn_active) {
            uint32_t a0[4], a1[4], a2[4], a3[4];
            uint32_t b0_0, b1_0, b0_1, b1_1, nb0_0, nb1_0, nb0_1, nb1_1;

            /* ks = 0 */
            m5_ldmatrix_x4(a0[0], a1[0], a2[0], a3[0], &sm.u.p.s_w[st][ldm_w_row0 +  0u][m5_swiz_w64_u4(ldm_w_row0 +  0u, ldm_w_c4_off)]);
            m5_ldmatrix_x4(a0[1], a1[1], a2[1], a3[1], &sm.u.p.s_w[st][ldm_w_row0 + 16u][m5_swiz_w64_u4(ldm_w_row0 + 16u, ldm_w_c4_off)]);
            m5_ldmatrix_x4(b0_0, b1_0, b0_1, b1_1,     &sm.u.p.s_x[st][x0 +  0u][m5_swiz_w64_u4(x0 +  0u, ldm_c4_half)]);
            m5_ldmatrix_x4(a0[2], a1[2], a2[2], a3[2], &sm.u.p.s_w[st][ldm_w_row0 + 32u][m5_swiz_w64_u4(ldm_w_row0 + 32u, ldm_w_c4_off)]);
            m5_ldmatrix_x4(a0[3], a1[3], a2[3], a3[3], &sm.u.p.s_w[st][ldm_w_row0 + 48u][m5_swiz_w64_u4(ldm_w_row0 + 48u, ldm_w_c4_off)]);
            m5_ldmatrix_x4(nb0_0, nb1_0, nb0_1, nb1_1, &sm.u.p.s_x[st][x0 + 16u][m5_swiz_w64_u4(x0 + 16u, ldm_c4_half)]);
            #pragma unroll
            for (int im = 0; im < 4; ++im) {
                mma_m16n8k16_bf16_f32(d0[im][0], d1[im][0], d2[im][0], d3[im][0], a0[im], a1[im], a2[im], a3[im], b0_0, b1_0);
                mma_m16n8k16_bf16_f32(d0[im][1], d1[im][1], d2[im][1], d3[im][1], a0[im], a1[im], a2[im], a3[im], b0_1, b1_1);
            }
            m5_ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, &sm.u.p.s_x[st][x0 + 32u][m5_swiz_w64_u4(x0 + 32u, ldm_c4_half)]);
            #pragma unroll
            for (int im = 0; im < 4; ++im) {
                mma_m16n8k16_bf16_f32(d0[im][2], d1[im][2], d2[im][2], d3[im][2], a0[im], a1[im], a2[im], a3[im], nb0_0, nb1_0);
                mma_m16n8k16_bf16_f32(d0[im][3], d1[im][3], d2[im][3], d3[im][3], a0[im], a1[im], a2[im], a3[im], nb0_1, nb1_1);
            }
            m5_ldmatrix_x4(nb0_0, nb1_0, nb0_1, nb1_1, &sm.u.p.s_x[st][x0 + 48u][m5_swiz_w64_u4(x0 + 48u, ldm_c4_half)]);
            #pragma unroll
            for (int im = 0; im < 4; ++im) {
                mma_m16n8k16_bf16_f32(d0[im][4], d1[im][4], d2[im][4], d3[im][4], a0[im], a1[im], a2[im], a3[im], b0_0, b1_0);
                mma_m16n8k16_bf16_f32(d0[im][5], d1[im][5], d2[im][5], d3[im][5], a0[im], a1[im], a2[im], a3[im], b0_1, b1_1);
            }
            const uint32_t c4x = 2u + ldm_c4_half;
            const uint32_t c4w = 2u + ldm_w_c4_off;
            m5_ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, &sm.u.p.s_x[st][x0][m5_swiz_w64_u4(x0, c4x)]);
            #pragma unroll
            for (int im = 0; im < 4; ++im) {
                mma_m16n8k16_bf16_f32(d0[im][6], d1[im][6], d2[im][6], d3[im][6], a0[im], a1[im], a2[im], a3[im], nb0_0, nb1_0);
                mma_m16n8k16_bf16_f32(d0[im][7], d1[im][7], d2[im][7], d3[im][7], a0[im], a1[im], a2[im], a3[im], nb0_1, nb1_1);
                const uint32_t rw = ldm_w_row0 + (uint32_t)im * 16u;
                m5_ldmatrix_x4(a0[im], a1[im], a2[im], a3[im], &sm.u.p.s_w[st][rw][m5_swiz_w64_u4(rw, c4w)]);
            }

            /* ks = 1 */
            m5_ldmatrix_x4(nb0_0, nb1_0, nb0_1, nb1_1, &sm.u.p.s_x[st][x0 + 16u][m5_swiz_w64_u4(x0 + 16u, c4x)]);
            #pragma unroll
            for (int im = 0; im < 4; ++im) {
                mma_m16n8k16_bf16_f32(d0[im][0], d1[im][0], d2[im][0], d3[im][0], a0[im], a1[im], a2[im], a3[im], b0_0, b1_0);
                mma_m16n8k16_bf16_f32(d0[im][1], d1[im][1], d2[im][1], d3[im][1], a0[im], a1[im], a2[im], a3[im], b0_1, b1_1);
            }
            m5_ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, &sm.u.p.s_x[st][x0 + 32u][m5_swiz_w64_u4(x0 + 32u, c4x)]);
            #pragma unroll
            for (int im = 0; im < 4; ++im) {
                mma_m16n8k16_bf16_f32(d0[im][2], d1[im][2], d2[im][2], d3[im][2], a0[im], a1[im], a2[im], a3[im], nb0_0, nb1_0);
                mma_m16n8k16_bf16_f32(d0[im][3], d1[im][3], d2[im][3], d3[im][3], a0[im], a1[im], a2[im], a3[im], nb0_1, nb1_1);
            }
            m5_ldmatrix_x4(nb0_0, nb1_0, nb0_1, nb1_1, &sm.u.p.s_x[st][x0 + 48u][m5_swiz_w64_u4(x0 + 48u, c4x)]);
            #pragma unroll
            for (int im = 0; im < 4; ++im) {
                mma_m16n8k16_bf16_f32(d0[im][4], d1[im][4], d2[im][4], d3[im][4], a0[im], a1[im], a2[im], a3[im], b0_0, b1_0);
                mma_m16n8k16_bf16_f32(d0[im][5], d1[im][5], d2[im][5], d3[im][5], a0[im], a1[im], a2[im], a3[im], b0_1, b1_1);
            }
            #pragma unroll
            for (int im = 0; im < 4; ++im) {
                mma_m16n8k16_bf16_f32(d0[im][6], d1[im][6], d2[im][6], d3[im][6], a0[im], a1[im], a2[im], a3[im], nb0_0, nb1_0);
                mma_m16n8k16_bf16_f32(d0[im][7], d1[im][7], d2[im][7], d3[im][7], a0[im], a1[im], a2[im], a3[im], nb0_1, nb1_1);
            }
        }
        __syncthreads();
        st = st1;
    }
    m5_pdl_signal(pdl_flags);

    if constexpr (OUT_FP32) {
        float* Y_f32 = reinterpret_cast<float*>(Y_raw);
        #pragma unroll
        for (uint32_t half = 0u; half < 2u; ++half) {
            if (wn == half && wn_active) {
                #pragma unroll
                for (uint32_t im = 0u; im < 4u; ++im) {
                    const uint32_t r0 = wm * 64u + im * 16u + g;
                    const uint32_t r1 = r0 + 8u;
                    #pragma unroll
                    for (uint32_t in = 0u; in < 8u; ++in) {
                        const uint32_t ta = in * 8u + t * 2u;
                        sm.u.s_out_f32[ta][r0]      = d0[im][in];
                        sm.u.s_out_f32[ta][r1]      = d2[im][in];
                        sm.u.s_out_f32[ta + 1u][r0] = d1[im][in];
                        sm.u.s_out_f32[ta + 1u][r1] = d3[im][in];
                    }
                }
            }
            __syncthreads();
            #pragma unroll
            for (uint32_t it = 0u; it < 16u; ++it) {
                const uint32_t idx = tid + it * 128u;
                const uint32_t tok = idx >> 5;
                const uint32_t c4  = idx & 31u;
                const uint32_t gt  = bn0 + half * 64u + tok;
                const uint32_t gm  = bm0 + c4 * 4u;
                if (gt < N) {
                    if (((M & 3u) == 0u) && (gm + 4u <= M)) {
                        *reinterpret_cast<float4*>(Y_f32 + (size_t)gt * M + gm) =
                            *reinterpret_cast<const float4*>(&sm.u.s_out_f32[tok][c4 * 4u]);
                    } else if (gm < M) {
                        #pragma unroll 1
                        for (uint32_t j = 0u; j < 4u && gm + j < M; ++j) {
                            Y_f32[(size_t)gt * M + gm + j] = sm.u.s_out_f32[tok][c4 * 4u + j];
                        }
                    }
                }
            }
            if (half == 0u) __syncthreads();
        }
    } else {
        __nv_bfloat16* Y_bf16 = reinterpret_cast<__nv_bfloat16*>(Y_raw);
        if constexpr (ACCUMULATE) {
            #pragma unroll
            for (uint32_t it = 0u; it < 16u; ++it) {
                const uint32_t idx = tid + it * 128u;
                const uint32_t tok = idx >> 4;
                const uint32_t c8  = idx & 15u;
                const uint32_t gt  = bn0 + tok;
                const uint32_t gm  = bm0 + c8 * 8u;
                if (gt < N) {
                    if (((M & 7u) == 0u) && (gm + 8u <= M)) {
                        *reinterpret_cast<uint4*>(&sm.u.s_out[tok][c8 * 8u]) =
                            *reinterpret_cast<const uint4*>(Y_bf16 + (size_t)gt * M + gm);
                    } else if (gm < M) {
                        #pragma unroll 1
                        for (uint32_t j = 0u; j < 8u && gm + j < M; ++j) {
                            sm.u.s_out[tok][c8 * 8u + j] = Y_bf16[(size_t)gt * M + gm + j];
                        }
                    }
                }
            }
            __syncthreads();
        }
        if (wn_active) {
            #pragma unroll
            for (uint32_t im = 0u; im < 4u; ++im) {
                const uint32_t rr0 = wm * 64u + im * 16u + g;
                const uint32_t rr1 = rr0 + 8u;
                const uint32_t gr0 = bm0 + rr0;
                const uint32_t gr1 = bm0 + rr1;
                #pragma unroll
                for (uint32_t in = 0u; in < 8u; ++in) {
                    const uint32_t ta = wn * 64u + in * 8u + t * 2u;
                    const uint32_t tb = ta + 1u;
                    float v0 = d0[im][in], v1 = d1[im][in], v2 = d2[im][in], v3 = d3[im][in];
                    if constexpr (ACCUMULATE) {
                        const uint32_t gta = bn0 + ta;
                        const uint32_t gtb = bn0 + tb;
                        if (gta < N) {
                            if (gr0 < M) v0 += __bfloat162float(sm.u.s_out[ta][rr0]);
                            if (gr1 < M) v2 += __bfloat162float(sm.u.s_out[ta][rr1]);
                        }
                        if (gtb < N) {
                            if (gr0 < M) v1 += __bfloat162float(sm.u.s_out[tb][rr0]);
                            if (gr1 < M) v3 += __bfloat162float(sm.u.s_out[tb][rr1]);
                        }
                    }
                    sm.u.s_out[ta][rr0] = __float2bfloat16_rn(v0);
                    sm.u.s_out[ta][rr1] = __float2bfloat16_rn(v2);
                    sm.u.s_out[tb][rr0] = __float2bfloat16_rn(v1);
                    sm.u.s_out[tb][rr1] = __float2bfloat16_rn(v3);
                }
            }
        }
        __syncthreads();
        #pragma unroll
        for (uint32_t it = 0u; it < 16u; ++it) {
            const uint32_t idx = tid + it * 128u;
            const uint32_t tok = idx >> 4;
            const uint32_t c8  = idx & 15u;
            const uint32_t gt  = bn0 + tok;
            const uint32_t gm  = bm0 + c8 * 8u;
            if (gt < N) {
                if (((M & 7u) == 0u) && (gm + 8u <= M)) {
                    const uint4 v = *reinterpret_cast<const uint4*>(&sm.u.s_out[tok][c8 * 8u]);
                    if constexpr (ST_CS) {
                        m5_st_cs_u4(Y_bf16 + (size_t)gt * M + gm, v);
                    } else {
                        *reinterpret_cast<uint4*>(Y_bf16 + (size_t)gt * M + gm) = v;
                    }
                } else if (gm < M) {
                    #pragma unroll 1
                    for (uint32_t j = 0u; j < 8u && gm + j < M; ++j) {
                        Y_bf16[(size_t)gt * M + gm + j] = sm.u.s_out[tok][c8 * 8u + j];
                    }
                }
            }
        }
    }
#else
    (void)tmapW; (void)tmapX; (void)Y_raw; (void)M; (void)N; (void)K; (void)pdl_flags;
#endif
}

static constexpr uint32_t M5_BF16_TMA64_SMEM_BYTES = 37120u;

/* Skinny-M Early-TMA 128-thread 3-stage BF16 GEMM (BM=64, BN=128, BK=32, 36.25 KiB SMEM, 2 CTAs/SM):
 * Eliminates wave-tail waste on M=128/512/768 (idx_w, router, MoE down_in) with L2::evict_last on W
 * (0.75-4.5 MiB) and L2::evict_first on streaming X (24 MiB) + M-first CTA order sharing each X slice! */
template <bool OUT_FP32>
__global__ void __launch_bounds__(128, 2) k_m5_bf16_tma_64x128x32(
    const __grid_constant__ CUtensorMap tmapW,
    const __grid_constant__ CUtensorMap tmapX,
    void* __restrict__ Y_raw,
    uint32_t M, uint32_t N, uint32_t K,
    uint32_t pdl_flags = 0u)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    const uint32_t bm0  = blockIdx.x * 64u;
    const uint32_t bn0  = blockIdx.y * 128u;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t wm   = warp >> 1;
    const uint32_t wn   = warp & 1u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    extern __shared__ __align__(1024) uint8_t dsm[];
    struct Sm {
        union {
            struct {
                alignas(128) uint4 s_x[3][128][4]; /* 24,576 B */
                alignas(128) uint4 s_w[3][64][4];  /* 12,288 B -> 36,864 B */
            } p;
            alignas(128) __nv_bfloat16 s_out[128][72];    /* 18,432 B */
            alignas(128) float         s_out_f32[64][68]; /* 17,408 B */
        } u;
        uint64_t mb[3];
    };
    Sm& sm = *reinterpret_cast<Sm*>(dsm);

    if (tid == 0u) {
        m5_mbar_init(&sm.mb[0], 1u);
        m5_mbar_init(&sm.mb[1], 1u);
        m5_mbar_init(&sm.mb[2], 1u);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();

    const uint32_t n_k32 = K >> 5;
    const bool     use_h = (N >= 1024u && M <= 768u);
    const uint64_t h_ef  = (tid == 0u && use_h) ? l2_evict_first_policy() : 0ull;
    const uint64_t h_el  = (tid == 0u && use_h) ? m5_l2_evict_last_policy() : 0ull;

    auto issue = [&](uint32_t st, uint32_t k32) {
        if (tid == 0u) {
            m5_mbar_expect_tx(&sm.mb[st], 12288u);
            if (use_h) {
                m5_tma_load_2d_hint(&sm.u.p.s_x[st][0][0], &tmapX, &sm.mb[st], (int32_t)(k32 << 5), (int32_t)bn0, h_ef);
                m5_tma_load_2d_hint(&sm.u.p.s_w[st][0][0], &tmapW, &sm.mb[st], (int32_t)(k32 << 5), (int32_t)bm0, h_el);
            } else {
                m5_tma_load_2d(&sm.u.p.s_x[st][0][0], &tmapX, &sm.mb[st], (int32_t)(k32 << 5), (int32_t)bn0);
                m5_tma_load_2d(&sm.u.p.s_w[st][0][0], &tmapW, &sm.mb[st], (int32_t)(k32 << 5), (int32_t)bm0);
            }
        }
    };
    if (n_k32 > 0u) issue(0u, 0u);
    if (n_k32 > 1u) issue(1u, 1u);

    float d0[2][8], d1[2][8], d2[2][8], d3[2][8];
    #pragma unroll
    for (int im = 0; im < 2; ++im) {
        #pragma unroll
        for (int in = 0; in < 8; ++in) {
            d0[im][in] = 0.0f; d1[im][in] = 0.0f; d2[im][in] = 0.0f; d3[im][in] = 0.0f;
        }
    }

    const bool     wn_active     = (bn0 + wn * 64u < N);
    const uint32_t ldm_tok_local = (lane & 7u) + ((lane >> 4) * 8u);
    const uint32_t ldm_c4_half   = (lane >> 3) & 1u;
    const uint32_t ldm_w_row0    = wm * 32u + (lane & 15u);
    const uint32_t ldm_w_c4_off  = (lane >> 4) & 1u;
    const uint32_t x0            = wn * 64u + ldm_tok_local;

    uint32_t st = 0u, ph_mask = 0u;
    for (uint32_t k32 = 0u; k32 < n_k32; ++k32) {
        const uint32_t st1 = (st + 1u == 3u) ? 0u : (st + 1u);
        const uint32_t st2 = (st1 + 1u == 3u) ? 0u : (st1 + 1u);
        if (k32 + 2u < n_k32) issue(st2, k32 + 2u);
        m5_mbar_wait(&sm.mb[st], (ph_mask >> st) & 1u);
        ph_mask ^= (1u << st);

        if (wn_active) {
            uint32_t a0[2], a1[2], a2[2], a3[2];
            uint32_t b0_0, b1_0, b0_1, b1_1, nb0_0, nb1_0, nb0_1, nb1_1;

            /* ks = 0 */
            m5_ldmatrix_x4(a0[0], a1[0], a2[0], a3[0], &sm.u.p.s_w[st][ldm_w_row0 +  0u][m5_swiz_w64_u4(ldm_w_row0 +  0u, ldm_w_c4_off)]);
            m5_ldmatrix_x4(a0[1], a1[1], a2[1], a3[1], &sm.u.p.s_w[st][ldm_w_row0 + 16u][m5_swiz_w64_u4(ldm_w_row0 + 16u, ldm_w_c4_off)]);
            m5_ldmatrix_x4(b0_0, b1_0, b0_1, b1_1,     &sm.u.p.s_x[st][x0 +  0u][m5_swiz_w64_u4(x0 +  0u, ldm_c4_half)]);
            m5_ldmatrix_x4(nb0_0, nb1_0, nb0_1, nb1_1, &sm.u.p.s_x[st][x0 + 16u][m5_swiz_w64_u4(x0 + 16u, ldm_c4_half)]);
            #pragma unroll
            for (int im = 0; im < 2; ++im) {
                mma_m16n8k16_bf16_f32(d0[im][0], d1[im][0], d2[im][0], d3[im][0], a0[im], a1[im], a2[im], a3[im], b0_0, b1_0);
                mma_m16n8k16_bf16_f32(d0[im][1], d1[im][1], d2[im][1], d3[im][1], a0[im], a1[im], a2[im], a3[im], b0_1, b1_1);
            }
            m5_ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, &sm.u.p.s_x[st][x0 + 32u][m5_swiz_w64_u4(x0 + 32u, ldm_c4_half)]);
            #pragma unroll
            for (int im = 0; im < 2; ++im) {
                mma_m16n8k16_bf16_f32(d0[im][2], d1[im][2], d2[im][2], d3[im][2], a0[im], a1[im], a2[im], a3[im], nb0_0, nb1_0);
                mma_m16n8k16_bf16_f32(d0[im][3], d1[im][3], d2[im][3], d3[im][3], a0[im], a1[im], a2[im], a3[im], nb0_1, nb1_1);
            }
            m5_ldmatrix_x4(nb0_0, nb1_0, nb0_1, nb1_1, &sm.u.p.s_x[st][x0 + 48u][m5_swiz_w64_u4(x0 + 48u, ldm_c4_half)]);
            #pragma unroll
            for (int im = 0; im < 2; ++im) {
                mma_m16n8k16_bf16_f32(d0[im][4], d1[im][4], d2[im][4], d3[im][4], a0[im], a1[im], a2[im], a3[im], b0_0, b1_0);
                mma_m16n8k16_bf16_f32(d0[im][5], d1[im][5], d2[im][5], d3[im][5], a0[im], a1[im], a2[im], a3[im], b0_1, b1_1);
            }
            const uint32_t c4x = 2u + ldm_c4_half;
            const uint32_t c4w = 2u + ldm_w_c4_off;
            m5_ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, &sm.u.p.s_x[st][x0][m5_swiz_w64_u4(x0, c4x)]);
            #pragma unroll
            for (int im = 0; im < 2; ++im) {
                mma_m16n8k16_bf16_f32(d0[im][6], d1[im][6], d2[im][6], d3[im][6], a0[im], a1[im], a2[im], a3[im], nb0_0, nb1_0);
                mma_m16n8k16_bf16_f32(d0[im][7], d1[im][7], d2[im][7], d3[im][7], a0[im], a1[im], a2[im], a3[im], nb0_1, nb1_1);
                const uint32_t rw = ldm_w_row0 + (uint32_t)im * 16u;
                m5_ldmatrix_x4(a0[im], a1[im], a2[im], a3[im], &sm.u.p.s_w[st][rw][m5_swiz_w64_u4(rw, c4w)]);
            }

            /* ks = 1 */
            m5_ldmatrix_x4(nb0_0, nb1_0, nb0_1, nb1_1, &sm.u.p.s_x[st][x0 + 16u][m5_swiz_w64_u4(x0 + 16u, c4x)]);
            #pragma unroll
            for (int im = 0; im < 2; ++im) {
                mma_m16n8k16_bf16_f32(d0[im][0], d1[im][0], d2[im][0], d3[im][0], a0[im], a1[im], a2[im], a3[im], b0_0, b1_0);
                mma_m16n8k16_bf16_f32(d0[im][1], d1[im][1], d2[im][1], d3[im][1], a0[im], a1[im], a2[im], a3[im], b0_1, b1_1);
            }
            m5_ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, &sm.u.p.s_x[st][x0 + 32u][m5_swiz_w64_u4(x0 + 32u, c4x)]);
            #pragma unroll
            for (int im = 0; im < 2; ++im) {
                mma_m16n8k16_bf16_f32(d0[im][2], d1[im][2], d2[im][2], d3[im][2], a0[im], a1[im], a2[im], a3[im], nb0_0, nb1_0);
                mma_m16n8k16_bf16_f32(d0[im][3], d1[im][3], d2[im][3], d3[im][3], a0[im], a1[im], a2[im], a3[im], nb0_1, nb1_1);
            }
            m5_ldmatrix_x4(nb0_0, nb1_0, nb0_1, nb1_1, &sm.u.p.s_x[st][x0 + 48u][m5_swiz_w64_u4(x0 + 48u, c4x)]);
            #pragma unroll
            for (int im = 0; im < 2; ++im) {
                mma_m16n8k16_bf16_f32(d0[im][4], d1[im][4], d2[im][4], d3[im][4], a0[im], a1[im], a2[im], a3[im], b0_0, b1_0);
                mma_m16n8k16_bf16_f32(d0[im][5], d1[im][5], d2[im][5], d3[im][5], a0[im], a1[im], a2[im], a3[im], b0_1, b1_1);
            }
            #pragma unroll
            for (int im = 0; im < 2; ++im) {
                mma_m16n8k16_bf16_f32(d0[im][6], d1[im][6], d2[im][6], d3[im][6], a0[im], a1[im], a2[im], a3[im], nb0_0, nb1_0);
                mma_m16n8k16_bf16_f32(d0[im][7], d1[im][7], d2[im][7], d3[im][7], a0[im], a1[im], a2[im], a3[im], nb0_1, nb1_1);
            }
        }
        __syncthreads();
        st = st1;
    }
    m5_pdl_signal(pdl_flags);

    if constexpr (OUT_FP32) {
        float* Y_f32 = reinterpret_cast<float*>(Y_raw);
        #pragma unroll
        for (uint32_t half = 0u; half < 2u; ++half) {
            if (wn == half && wn_active) {
                #pragma unroll
                for (uint32_t im = 0u; im < 2u; ++im) {
                    const uint32_t r0 = wm * 32u + im * 16u + g;
                    const uint32_t r1 = r0 + 8u;
                    #pragma unroll
                    for (uint32_t in = 0u; in < 8u; ++in) {
                        const uint32_t ta = in * 8u + t * 2u;
                        sm.u.s_out_f32[ta][r0]      = d0[im][in];
                        sm.u.s_out_f32[ta][r1]      = d2[im][in];
                        sm.u.s_out_f32[ta + 1u][r0] = d1[im][in];
                        sm.u.s_out_f32[ta + 1u][r1] = d3[im][in];
                    }
                }
            }
            __syncthreads();
            #pragma unroll
            for (uint32_t it = 0u; it < 8u; ++it) {
                const uint32_t idx = tid + it * 128u;
                const uint32_t tok = idx >> 4;
                const uint32_t c4  = idx & 15u;
                const uint32_t gt  = bn0 + half * 64u + tok;
                const uint32_t gm  = bm0 + c4 * 4u;
                if (gt < N) {
                    if (((M & 3u) == 0u) && (gm + 4u <= M)) {
                        *reinterpret_cast<float4*>(Y_f32 + (size_t)gt * M + gm) =
                            *reinterpret_cast<const float4*>(&sm.u.s_out_f32[tok][c4 * 4u]);
                    } else if (gm < M) {
                        #pragma unroll 1
                        for (uint32_t j = 0u; j < 4u && gm + j < M; ++j) {
                            Y_f32[(size_t)gt * M + gm + j] = sm.u.s_out_f32[tok][c4 * 4u + j];
                        }
                    }
                }
            }
            if (half == 0u) __syncthreads();
        }
    } else {
        __nv_bfloat16* Y_bf16 = reinterpret_cast<__nv_bfloat16*>(Y_raw);
        if (wn_active) {
            #pragma unroll
            for (uint32_t im = 0u; im < 2u; ++im) {
                const uint32_t rr0 = wm * 32u + im * 16u + g;
                const uint32_t rr1 = rr0 + 8u;
                #pragma unroll
                for (uint32_t in = 0u; in < 8u; ++in) {
                    const uint32_t ta = wn * 64u + in * 8u + t * 2u;
                    const uint32_t tb = ta + 1u;
                    sm.u.s_out[ta][rr0] = __float2bfloat16_rn(d0[im][in]);
                    sm.u.s_out[ta][rr1] = __float2bfloat16_rn(d2[im][in]);
                    sm.u.s_out[tb][rr0] = __float2bfloat16_rn(d1[im][in]);
                    sm.u.s_out[tb][rr1] = __float2bfloat16_rn(d3[im][in]);
                }
            }
        }
        __syncthreads();
        #pragma unroll
        for (uint32_t it = 0u; it < 8u; ++it) {
            const uint32_t idx = tid + it * 128u;
            const uint32_t tok = idx >> 3;
            const uint32_t c8  = idx & 7u;
            const uint32_t gt  = bn0 + tok;
            const uint32_t gm  = bm0 + c8 * 8u;
            if (gt < N) {
                if (((M & 7u) == 0u) && (gm + 8u <= M)) {
                    *reinterpret_cast<uint4*>(Y_bf16 + (size_t)gt * M + gm) =
                        *reinterpret_cast<const uint4*>(&sm.u.s_out[tok][c8 * 8u]);
                } else if (gm < M) {
                    #pragma unroll 1
                    for (uint32_t j = 0u; j < 8u && gm + j < M; ++j) {
                        Y_bf16[(size_t)gt * M + gm + j] = sm.u.s_out[tok][c8 * 8u + j];
                    }
                }
            }
        }
    }
#else
    (void)tmapW; (void)tmapX; (void)Y_raw; (void)M; (void)N; (void)K; (void)pdl_flags;
#endif
}

static constexpr uint32_t M5_BF16_TMA64_K64_SMEM_BYTES = 49216u;

/* Skinny-M Early-TMA 128-thread 2-stage BK=64 SWIZZLE_128B BF16 GEMM (BM=64, BN=128, BK=64, 48.06 KiB, 2 CTAs/SM):
 * Doubles TMA line size to 128B and halves K-loop barriers vs BK=32 on router (M=512), fc1_lat (M=768), idx_k (M=128). */
template <bool OUT_FP32>
__global__ void __launch_bounds__(128, 2) k_m5_bf16_tma_64x128x64(
    const __grid_constant__ CUtensorMap tmapW,
    const __grid_constant__ CUtensorMap tmapX,
    void* __restrict__ Y_raw,
    uint32_t M, uint32_t N, uint32_t K,
    uint32_t pdl_flags = 0u)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    const uint32_t bm0  = blockIdx.x * 64u;
    const uint32_t bn0  = blockIdx.y * 128u;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t wm   = warp >> 1;
    const uint32_t wn   = warp & 1u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    extern __shared__ __align__(1024) uint8_t dsm[];
    struct Sm {
        union {
            struct {
                alignas(128) uint4 s_x[2][128][8]; /* 32,768 B (SWIZZLE_128B) */
                alignas(128) uint4 s_w[2][64][8];  /* 16,384 B -> 49,152 B */
            } p;
            alignas(128) __nv_bfloat16 s_out[128][72];    /* 18,432 B */
            alignas(128) float         s_out_f32[64][68]; /* 17,408 B */
        } u;
        uint64_t mb[2];
    };
    Sm& sm = *reinterpret_cast<Sm*>(dsm);

    if (tid == 0u) {
        m5_mbar_init(&sm.mb[0], 1u);
        m5_mbar_init(&sm.mb[1], 1u);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();

    const uint32_t n_k64 = K >> 6;
    const bool     use_h = (N >= 1024u && M <= 768u);
    const uint64_t h_ef  = (tid == 0u && use_h) ? l2_evict_first_policy() : 0ull;
    const uint64_t h_el  = (tid == 0u && use_h) ? m5_l2_evict_last_policy() : 0ull;

    auto issue = [&](uint32_t st, uint32_t k64) {
        if (tid == 0u) {
            m5_mbar_expect_tx(&sm.mb[st], 24576u);
            if (use_h) {
                m5_tma_load_2d_hint(&sm.u.p.s_x[st][0][0], &tmapX, &sm.mb[st], (int32_t)(k64 << 6), (int32_t)bn0, h_ef);
                m5_tma_load_2d_hint(&sm.u.p.s_w[st][0][0], &tmapW, &sm.mb[st], (int32_t)(k64 << 6), (int32_t)bm0, h_el);
            } else {
                m5_tma_load_2d(&sm.u.p.s_x[st][0][0], &tmapX, &sm.mb[st], (int32_t)(k64 << 6), (int32_t)bn0);
                m5_tma_load_2d(&sm.u.p.s_w[st][0][0], &tmapW, &sm.mb[st], (int32_t)(k64 << 6), (int32_t)bm0);
            }
        }
    };
    if (n_k64 > 0u) issue(0u, 0u);

    float d0[2][8], d1[2][8], d2[2][8], d3[2][8];
    #pragma unroll
    for (int im = 0; im < 2; ++im) {
        #pragma unroll
        for (int in = 0; in < 8; ++in) {
            d0[im][in] = 0.0f; d1[im][in] = 0.0f; d2[im][in] = 0.0f; d3[im][in] = 0.0f;
        }
    }

    const bool     wn_active     = (bn0 + wn * 64u < N);
    const uint32_t ldm_tok_local = (lane & 7u) + ((lane >> 4) * 8u);
    const uint32_t ldm_c4_half   = (lane >> 3) & 1u;
    const uint32_t ldm_w_row0    = wm * 32u + (lane & 15u);
    const uint32_t ldm_w_c4_off  = (lane >> 4) & 1u;
    const uint32_t x0            = wn * 64u + ldm_tok_local;

    uint32_t ph_mask = 0u;
    for (uint32_t k64 = 0u; k64 < n_k64; ++k64) {
        const uint32_t st  = k64 & 1u;
        const uint32_t st1 = st ^ 1u;
        if (k64 + 1u < n_k64) issue(st1, k64 + 1u);
        m5_mbar_wait(&sm.mb[st], (ph_mask >> st) & 1u);
        ph_mask ^= (1u << st);

        if (wn_active) {
            #pragma unroll
            for (uint32_t ks = 0u; ks < 4u; ++ks) {
                const uint32_t c8w = ks * 2u + ldm_w_c4_off;
                const uint32_t c8x = ks * 2u + ldm_c4_half;
                uint32_t a0[2], a1[2], a2[2], a3[2];
                uint32_t b0_0, b1_0, b0_1, b1_1, nb0_0, nb1_0, nb0_1, nb1_1;
                m5_ldmatrix_x4(a0[0], a1[0], a2[0], a3[0], &sm.u.p.s_w[st][ldm_w_row0 +  0u][m5_swiz_x64_u4(ldm_w_row0 +  0u, c8w)]);
                m5_ldmatrix_x4(a0[1], a1[1], a2[1], a3[1], &sm.u.p.s_w[st][ldm_w_row0 + 16u][m5_swiz_x64_u4(ldm_w_row0 + 16u, c8w)]);
                m5_ldmatrix_x4(b0_0, b1_0, b0_1, b1_1,     &sm.u.p.s_x[st][x0 +  0u][m5_swiz_x64_u4(x0 +  0u, c8x)]);
                m5_ldmatrix_x4(nb0_0, nb1_0, nb0_1, nb1_1, &sm.u.p.s_x[st][x0 + 16u][m5_swiz_x64_u4(x0 + 16u, c8x)]);
                #pragma unroll
                for (int im = 0; im < 2; ++im) {
                    mma_m16n8k16_bf16_f32(d0[im][0], d1[im][0], d2[im][0], d3[im][0], a0[im], a1[im], a2[im], a3[im], b0_0, b1_0);
                    mma_m16n8k16_bf16_f32(d0[im][1], d1[im][1], d2[im][1], d3[im][1], a0[im], a1[im], a2[im], a3[im], b0_1, b1_1);
                }
                m5_ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, &sm.u.p.s_x[st][x0 + 32u][m5_swiz_x64_u4(x0 + 32u, c8x)]);
                #pragma unroll
                for (int im = 0; im < 2; ++im) {
                    mma_m16n8k16_bf16_f32(d0[im][2], d1[im][2], d2[im][2], d3[im][2], a0[im], a1[im], a2[im], a3[im], nb0_0, nb1_0);
                    mma_m16n8k16_bf16_f32(d0[im][3], d1[im][3], d2[im][3], d3[im][3], a0[im], a1[im], a2[im], a3[im], nb0_1, nb1_1);
                }
                m5_ldmatrix_x4(nb0_0, nb1_0, nb0_1, nb1_1, &sm.u.p.s_x[st][x0 + 48u][m5_swiz_x64_u4(x0 + 48u, c8x)]);
                #pragma unroll
                for (int im = 0; im < 2; ++im) {
                    mma_m16n8k16_bf16_f32(d0[im][4], d1[im][4], d2[im][4], d3[im][4], a0[im], a1[im], a2[im], a3[im], b0_0, b1_0);
                    mma_m16n8k16_bf16_f32(d0[im][5], d1[im][5], d2[im][5], d3[im][5], a0[im], a1[im], a2[im], a3[im], b0_1, b1_1);
                }
                #pragma unroll
                for (int im = 0; im < 2; ++im) {
                    mma_m16n8k16_bf16_f32(d0[im][6], d1[im][6], d2[im][6], d3[im][6], a0[im], a1[im], a2[im], a3[im], nb0_0, nb1_0);
                    mma_m16n8k16_bf16_f32(d0[im][7], d1[im][7], d2[im][7], d3[im][7], a0[im], a1[im], a2[im], a3[im], nb0_1, nb1_1);
                }
            }
        }
        __syncthreads();
    }
    m5_pdl_signal(pdl_flags);

    if constexpr (OUT_FP32) {
        float* Y_f32 = reinterpret_cast<float*>(Y_raw);
        #pragma unroll
        for (uint32_t half = 0u; half < 2u; ++half) {
            if (wn == half && wn_active) {
                #pragma unroll
                for (uint32_t im = 0u; im < 2u; ++im) {
                    const uint32_t r0 = wm * 32u + im * 16u + g;
                    const uint32_t r1 = r0 + 8u;
                    #pragma unroll
                    for (uint32_t in = 0u; in < 8u; ++in) {
                        const uint32_t ta = in * 8u + t * 2u;
                        sm.u.s_out_f32[ta][r0]      = d0[im][in];
                        sm.u.s_out_f32[ta][r1]      = d2[im][in];
                        sm.u.s_out_f32[ta + 1u][r0] = d1[im][in];
                        sm.u.s_out_f32[ta + 1u][r1] = d3[im][in];
                    }
                }
            }
            __syncthreads();
            #pragma unroll
            for (uint32_t it = 0u; it < 8u; ++it) {
                const uint32_t idx = tid + it * 128u;
                const uint32_t tok = idx >> 4;
                const uint32_t c4  = idx & 15u;
                const uint32_t gt  = bn0 + half * 64u + tok;
                const uint32_t gm  = bm0 + c4 * 4u;
                if (gt < N) {
                    if (((M & 3u) == 0u) && (gm + 4u <= M)) {
                        *reinterpret_cast<float4*>(Y_f32 + (size_t)gt * M + gm) =
                            *reinterpret_cast<const float4*>(&sm.u.s_out_f32[tok][c4 * 4u]);
                    } else if (gm < M) {
                        #pragma unroll 1
                        for (uint32_t j = 0u; j < 4u && gm + j < M; ++j) {
                            Y_f32[(size_t)gt * M + gm + j] = sm.u.s_out_f32[tok][c4 * 4u + j];
                        }
                    }
                }
            }
            if (half == 0u) __syncthreads();
        }
    } else {
        __nv_bfloat16* Y_bf16 = reinterpret_cast<__nv_bfloat16*>(Y_raw);
        if (wn_active) {
            #pragma unroll
            for (uint32_t im = 0u; im < 2u; ++im) {
                const uint32_t rr0 = wm * 32u + im * 16u + g;
                const uint32_t rr1 = rr0 + 8u;
                #pragma unroll
                for (uint32_t in = 0u; in < 8u; ++in) {
                    const uint32_t ta = wn * 64u + in * 8u + t * 2u;
                    const uint32_t tb = ta + 1u;
                    sm.u.s_out[ta][rr0] = __float2bfloat16_rn(d0[im][in]);
                    sm.u.s_out[ta][rr1] = __float2bfloat16_rn(d2[im][in]);
                    sm.u.s_out[tb][rr0] = __float2bfloat16_rn(d1[im][in]);
                    sm.u.s_out[tb][rr1] = __float2bfloat16_rn(d3[im][in]);
                }
            }
        }
        __syncthreads();
        #pragma unroll
        for (uint32_t it = 0u; it < 8u; ++it) {
            const uint32_t idx = tid + it * 128u;
            const uint32_t tok = idx >> 3;
            const uint32_t c8  = idx & 7u;
            const uint32_t gt  = bn0 + tok;
            const uint32_t gm  = bm0 + c8 * 8u;
            if (gt < N) {
                if (((M & 7u) == 0u) && (gm + 8u <= M)) {
                    *reinterpret_cast<uint4*>(Y_bf16 + (size_t)gt * M + gm) =
                        *reinterpret_cast<const uint4*>(&sm.u.s_out[tok][c8 * 8u]);
                } else if (gm < M) {
                    #pragma unroll 1
                    for (uint32_t j = 0u; j < 8u && gm + j < M; ++j) {
                        Y_bf16[(size_t)gt * M + gm + j] = sm.u.s_out[tok][c8 * 8u + j];
                    }
                }
            }
        }
    }
#else
    (void)tmapW; (void)tmapX; (void)Y_raw; (void)M; (void)N; (void)K; (void)pdl_flags;
#endif
}

/* Bespoke SM121 BF16 x BF16 -> BF16 (or FP32 for router logits) Tensor Core GEMM.
 * Zero cuBLASLt cold-start! Tile: BM=128, BN=128, BK=32, 3-stage cp.async, 256 threads (48 KiB SMEM, 2 CTAs/SM, 82-91 TF/s). */
template <bool OUT_FP32, bool ACCUMULATE>
__global__ void __launch_bounds__(256, 2) k_m5_bf16_gemm_128x128x32(
    const __nv_bfloat16* __restrict__ W,
    const __nv_bfloat16* __restrict__ X,
    void* __restrict__ Y_raw,
    uint32_t M, uint32_t N, uint32_t K)
{
    const uint32_t n_tiles = gridDim.y;
    const uint32_t m_tiles = gridDim.x;
    const uint32_t flat    = blockIdx.y * m_tiles + blockIdx.x;
    uint32_t bm_idx, bn_idx;
    if (n_tiles > m_tiles) {
        const uint32_t grp_m         = 6u;
        const uint32_t tiles_per_grp = n_tiles * grp_m;
        const uint32_t grp_id        = flat / tiles_per_grp;
        const uint32_t rem           = flat - grp_id * tiles_per_grp;
        const uint32_t m_base        = grp_id * grp_m;
        const uint32_t grp_h         = (m_tiles - m_base < grp_m) ? (m_tiles - m_base) : grp_m;
        bn_idx                       = rem / grp_h;
        bm_idx                       = m_base + (rem - bn_idx * grp_h);
    } else {
        const uint32_t grp_n         = (M >= 16384u) ? 16u : 8u;
        const uint32_t tiles_per_grp = m_tiles * grp_n;
        const uint32_t grp_id        = flat / tiles_per_grp;
        const uint32_t rem           = flat - grp_id * tiles_per_grp;
        const uint32_t n_base        = grp_id * grp_n;
        const uint32_t grp_w         = (n_tiles - n_base < grp_n) ? (n_tiles - n_base) : grp_n;
        bm_idx                       = rem / grp_w;
        bn_idx                       = n_base + (rem - bm_idx * grp_w);
    }

    const uint32_t bm0  = bm_idx * 128u;
    const uint32_t bn0  = bn_idx * 128u;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t wm   = warp >> 1;
    const uint32_t wn   = warp & 1u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    __shared__ union {
        struct {
            alignas(16) uint4 s_x[3][128][4]; /* 24 KiB */
            alignas(16) uint4 s_w[3][128][4]; /* 24 KiB -> 48 KiB total (2 CTAs/SM!) */
        } p;
        alignas(16) __nv_bfloat16 s_out[128][136];   /* 34.8 KiB */
        alignas(16) float         s_out_f32[64][132]; /* 33.8 KiB */
    } sm;

    float d0[2][8], d1[2][8], d2[2][8], d3[2][8];
    #pragma unroll
    for (int im = 0; im < 2; ++im) {
        #pragma unroll
        for (int in = 0; in < 8; ++in) {
            d0[im][in] = 0.0f; d1[im][in] = 0.0f; d2[im][in] = 0.0f; d3[im][in] = 0.0f;
        }
    }

    const uint32_t n_k32     = K >> 5;
    const bool     wn_active = (bn0 + wn * 64u < N);

    const uint32_t r0_ld = tid >> 2; /* 0..63 */
    const uint32_t c4_ld = tid & 3u; /* 0..3 */
    const uint32_t gx0 = bn0 + r0_ld, gx1 = gx0 + 64u;
    const uint32_t gw0 = bm0 + r0_ld, gw1 = gw0 + 64u;
    const bool     vx0 = (gx0 < N), vx1 = (gx1 < N);
    const bool     vw0 = (gw0 < M), vw1 = (gw1 < M);
    const __nv_bfloat16* xp0 = vx0 ? (X + (size_t)gx0 * K + c4_ld * 8u) : X;
    const __nv_bfloat16* xp1 = vx1 ? (X + (size_t)gx1 * K + c4_ld * 8u) : X;
    const __nv_bfloat16* wp0 = vw0 ? (W + (size_t)gw0 * K + c4_ld * 8u) : W;
    const __nv_bfloat16* wp1 = vw1 ? (W + (size_t)gw1 * K + c4_ld * 8u) : W;
    const uint32_t sw_r0 = m5_swiz_k32_u4(r0_ld, c4_ld);
    const uint32_t sw_r1 = m5_swiz_k32_u4(r0_ld + 64u, c4_ld);

    auto issue_k32 = [&](uint32_t st, uint32_t k32_idx) {
        const uint32_t k0 = k32_idx << 5;
        m5_cp_async_cg_16_256b(&sm.p.s_x[st][r0_ld][sw_r0],       xp0 + k0, vx0 ? 16 : 0);
        m5_cp_async_cg_16_256b(&sm.p.s_x[st][r0_ld + 64u][sw_r1], xp1 + k0, vx1 ? 16 : 0);
        m5_cp_async_cg_16_256b(&sm.p.s_w[st][r0_ld][sw_r0],       wp0 + k0, vw0 ? 16 : 0);
        m5_cp_async_cg_16_256b(&sm.p.s_w[st][r0_ld + 64u][sw_r1], wp1 + k0, vw1 ? 16 : 0);
        cp_async_commit();
    };

    if (n_k32 > 0u) issue_k32(0u, 0u);
    if (n_k32 > 1u) issue_k32(1u, 1u);

    const uint32_t ldm_tok_local = (lane & 7u) + ((lane >> 4) * 8u);
    const uint32_t ldm_c4_half   = (lane >> 3) & 1u;
    const uint32_t ldm_w_row0    = wm * 32u + (lane & 15u);
    const uint32_t ldm_w_c4_off  = (lane >> 4) & 1u;

    uint32_t st = 0u;
    for (uint32_t k32 = 0u; k32 < n_k32; ++k32) {
        const uint32_t st1 = (st + 1u == 3u) ? 0u : (st + 1u);
        const uint32_t st2 = (st1 + 1u == 3u) ? 0u : (st1 + 1u);
        if (k32 + 1u < n_k32) {
            m5_cp_async_wait<1>();
        } else {
            m5_cp_async_wait<0>();
        }
        __syncthreads();
        if (k32 + 2u < n_k32) issue_k32(st2, k32 + 2u);

        if (wn_active) {
            #pragma unroll
            for (uint32_t ks = 0u; ks < 2u; ++ks) {
                const uint32_t c4_w = ks * 2u + ldm_w_c4_off;
                uint32_t a0_a, a1_a, a2_a, a3_a;
                uint32_t a0_b, a1_b, a2_b, a3_b;
                m5_ldmatrix_x4(a0_a, a1_a, a2_a, a3_a, &sm.p.s_w[st][ldm_w_row0][m5_swiz_k32_u4(ldm_w_row0, c4_w)]);
                m5_ldmatrix_x4(a0_b, a1_b, a2_b, a3_b, &sm.p.s_w[st][ldm_w_row0 + 16u][m5_swiz_k32_u4(ldm_w_row0 + 16u, c4_w)]);

                const uint32_t c4_x = ks * 2u + ldm_c4_half;
                const uint32_t xrow0 = wn * 64u + ldm_tok_local;
                uint32_t b0_0, b1_0, b0_1, b1_1;
                m5_ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, &sm.p.s_x[st][xrow0][m5_swiz_k32_u4(xrow0, c4_x)]);
                #pragma unroll
                for (uint32_t np = 0u; np < 4u; ++np) {
                    uint32_t nb0_0, nb1_0, nb0_1, nb1_1;
                    if (np < 3u) {
                        const uint32_t nxrow = wn * 64u + (np + 1u) * 16u + ldm_tok_local;
                        m5_ldmatrix_x4(nb0_0, nb1_0, nb0_1, nb1_1, &sm.p.s_x[st][nxrow][m5_swiz_k32_u4(nxrow, c4_x)]);
                    }
                    mma_m16n8k16_bf16_f32(d0[0][np*2+0], d1[0][np*2+0], d2[0][np*2+0], d3[0][np*2+0], a0_a, a1_a, a2_a, a3_a, b0_0, b1_0);
                    mma_m16n8k16_bf16_f32(d0[0][np*2+1], d1[0][np*2+1], d2[0][np*2+1], d3[0][np*2+1], a0_a, a1_a, a2_a, a3_a, b0_1, b1_1);
                    mma_m16n8k16_bf16_f32(d0[1][np*2+0], d1[1][np*2+0], d2[1][np*2+0], d3[1][np*2+0], a0_b, a1_b, a2_b, a3_b, b0_0, b1_0);
                    mma_m16n8k16_bf16_f32(d0[1][np*2+1], d1[1][np*2+1], d2[1][np*2+1], d3[1][np*2+1], a0_b, a1_b, a2_b, a3_b, b0_1, b1_1);
                    if (np < 3u) {
                        b0_0 = nb0_0; b1_0 = nb1_0; b0_1 = nb0_1; b1_1 = nb1_1;
                    }
                }
            }
        }
        st = st1;
    }
    __syncthreads();

    if constexpr (OUT_FP32) {
        float* Y_f32 = reinterpret_cast<float*>(Y_raw);
        #pragma unroll
        for (uint32_t half = 0u; half < 2u; ++half) {
            if (wn == half && wn_active) {
                #pragma unroll
                for (uint32_t im = 0u; im < 2u; ++im) {
                    const uint32_t r0 = wm * 32u + im * 16u + g;
                    const uint32_t r1 = r0 + 8u;
                    #pragma unroll
                    for (uint32_t in = 0u; in < 8u; ++in) {
                        const uint32_t ta = in * 8u + t * 2u;
                        const uint32_t tb = ta + 1u;
                        sm.s_out_f32[ta][r0] = d0[im][in];
                        sm.s_out_f32[ta][r1] = d2[im][in];
                        sm.s_out_f32[tb][r0] = d1[im][in];
                        sm.s_out_f32[tb][r1] = d3[im][in];
                    }
                }
            }
            __syncthreads();
            #pragma unroll
            for (uint32_t it = 0u; it < 8u; ++it) {
                const uint32_t idx = tid + it * 256u;
                const uint32_t tok = idx >> 5;  /* 0..63 */
                const uint32_t c4  = idx & 31u; /* 0..31 */
                const uint32_t gt  = bn0 + half * 64u + tok;
                const uint32_t gm  = bm0 + c4 * 4u;
                if (gt < N) {
                    if (((M & 3u) == 0u) && (gm + 4u <= M)) {
                        *reinterpret_cast<float4*>(Y_f32 + (size_t)gt * M + gm) =
                            *reinterpret_cast<const float4*>(&sm.s_out_f32[tok][c4 * 4u]);
                    } else if (gm < M) {
                        for (uint32_t j = 0u; j < 4u && gm + j < M; ++j) {
                            Y_f32[(size_t)gt * M + gm + j] = sm.s_out_f32[tok][c4 * 4u + j];
                        }
                    }
                }
            }
            if (half == 0u) __syncthreads();
        }
    } else {
        __nv_bfloat16* Y_bf16 = reinterpret_cast<__nv_bfloat16*>(Y_raw);
        if constexpr (ACCUMULATE) {
            #pragma unroll
            for (uint32_t it = 0u; it < 8u; ++it) {
                const uint32_t idx = tid + it * 256u;
                const uint32_t tok = idx >> 4;
                const uint32_t c8  = idx & 15u;
                const uint32_t gt  = bn0 + tok;
                const uint32_t gm  = bm0 + c8 * 8u;
                if (gt < N) {
                    if (((M & 7u) == 0u) && (gm + 8u <= M)) {
                        *reinterpret_cast<uint4*>(&sm.s_out[tok][c8 * 8u]) =
                            *reinterpret_cast<const uint4*>(Y_bf16 + (size_t)gt * M + gm);
                    } else if (gm < M) {
                        for (uint32_t j = 0u; j < 8u && gm + j < M; ++j) {
                            sm.s_out[tok][c8 * 8u + j] = Y_bf16[(size_t)gt * M + gm + j];
                        }
                    }
                }
            }
            __syncthreads();
        }
        if (wn_active) {
            #pragma unroll
            for (uint32_t im = 0u; im < 2u; ++im) {
                const uint32_t r0  = wm * 32u + im * 16u + g;
                const uint32_t r1  = r0 + 8u;
                const uint32_t gr0 = bm0 + r0;
                const uint32_t gr1 = bm0 + r1;
                #pragma unroll
                for (uint32_t in = 0u; in < 8u; ++in) {
                    const uint32_t ta = wn * 64u + in * 8u + t * 2u;
                    const uint32_t tb = ta + 1u;
                    float v0 = d0[im][in], v1 = d1[im][in], v2 = d2[im][in], v3 = d3[im][in];
                    if constexpr (ACCUMULATE) {
                        const uint32_t gta = bn0 + ta;
                        const uint32_t gtb = bn0 + tb;
                        if (gta < N) {
                            if (gr0 < M) v0 += __bfloat162float(sm.s_out[ta][r0]);
                            if (gr1 < M) v2 += __bfloat162float(sm.s_out[ta][r1]);
                        }
                        if (gtb < N) {
                            if (gr0 < M) v1 += __bfloat162float(sm.s_out[tb][r0]);
                            if (gr1 < M) v3 += __bfloat162float(sm.s_out[tb][r1]);
                        }
                    }
                    sm.s_out[ta][r0] = __float2bfloat16_rn(v0);
                    sm.s_out[ta][r1] = __float2bfloat16_rn(v2);
                    sm.s_out[tb][r0] = __float2bfloat16_rn(v1);
                    sm.s_out[tb][r1] = __float2bfloat16_rn(v3);
                }
            }
        }
        __syncthreads();
        #pragma unroll
        for (uint32_t it = 0u; it < 8u; ++it) {
            const uint32_t idx = tid + it * 256u;
            const uint32_t tok = idx >> 4;
            const uint32_t c8  = idx & 15u;
            const uint32_t gt  = bn0 + tok;
            const uint32_t gm  = bm0 + c8 * 8u;
            if (gt < N) {
                if (((M & 7u) == 0u) && (gm + 8u <= M)) {
                    *reinterpret_cast<uint4*>(Y_bf16 + (size_t)gt * M + gm) =
                        *reinterpret_cast<const uint4*>(&sm.s_out[tok][c8 * 8u]);
                } else if (gm < M) {
                    for (uint32_t j = 0u; j < 8u && gm + j < M; ++j) {
                        Y_bf16[(size_t)gt * M + gm + j] = sm.s_out[tok][c8 * 8u + j];
                    }
                }
            }
        }
    }
}

/* Small-M BF16 x BF16 -> BF16/FP32 Tensor Core GEMM (BM=64, BN=64, BK=32, 3-stage cp.async, 128 threads, 24 KiB SMEM -> 3-4 CTAs/SM).
 * Saturates all 48 GB10 SMs on small-M projections (router E=512, idx_w M=64/128) with coalesced float4 FP32 epilogue! */
template <bool OUT_FP32, bool ACCUMULATE>
__global__ void __launch_bounds__(128, 3) k_m5_bf16_gemm_64x64x32(
    const __nv_bfloat16* __restrict__ W,
    const __nv_bfloat16* __restrict__ X,
    void* __restrict__ Y_raw,
    uint32_t M, uint32_t N, uint32_t K)
{
    const uint32_t n_tiles = gridDim.y;
    const uint32_t m_tiles = gridDim.x;
    const uint32_t flat    = blockIdx.y * m_tiles + blockIdx.x;
    const uint32_t grp_m   = 8u;
    const uint32_t tpg     = n_tiles * grp_m;
    const uint32_t grp_id  = flat / tpg;
    const uint32_t rem     = flat - grp_id * tpg;
    const uint32_t m_base  = grp_id * grp_m;
    const uint32_t grp_h   = (m_tiles - m_base < grp_m) ? (m_tiles - m_base) : grp_m;
    const uint32_t bn_idx  = rem / grp_h;
    const uint32_t bm_idx  = m_base + (rem - bn_idx * grp_h);

    const uint32_t bm0  = bm_idx * 64u;
    const uint32_t bn0  = bn_idx * 64u;
    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t wm   = warp >> 1; /* 0..1 (32 rows) */
    const uint32_t wn   = warp & 1u; /* 0..1 (32 toks) */
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    __shared__ union {
        struct {
            alignas(16) uint4 s_x[3][64][4]; /* 12 KiB */
            alignas(16) uint4 s_w[3][64][4]; /* 12 KiB -> 24 KiB total */
        } p;
        alignas(16) __nv_bfloat16 s_out[64][72];     /*  9.2 KiB */
        alignas(16) float         s_out_f32[64][68]; /* 17.4 KiB */
    } sm;

    float d0[2][4], d1[2][4], d2[2][4], d3[2][4];
    #pragma unroll
    for (int im = 0; im < 2; ++im) {
        #pragma unroll
        for (int in = 0; in < 4; ++in) {
            d0[im][in] = 0.0f; d1[im][in] = 0.0f; d2[im][in] = 0.0f; d3[im][in] = 0.0f;
        }
    }

    const uint32_t n_k32     = K >> 5;
    const bool     wn_active = (bn0 + wn * 32u < N);
    const uint32_t r0_ld     = tid >> 2; /* 0..31 */
    const uint32_t c4_ld     = tid & 3u; /* 0..3 */
    const uint32_t gx0 = bn0 + r0_ld, gx1 = gx0 + 32u;
    const uint32_t gw0 = bm0 + r0_ld, gw1 = gw0 + 32u;
    const bool     vx0 = (gx0 < N), vx1 = (gx1 < N);
    const bool     vw0 = (gw0 < M), vw1 = (gw1 < M);
    const __nv_bfloat16* xp0 = vx0 ? (X + (size_t)gx0 * K + c4_ld * 8u) : X;
    const __nv_bfloat16* xp1 = vx1 ? (X + (size_t)gx1 * K + c4_ld * 8u) : X;
    const __nv_bfloat16* wp0 = vw0 ? (W + (size_t)gw0 * K + c4_ld * 8u) : W;
    const __nv_bfloat16* wp1 = vw1 ? (W + (size_t)gw1 * K + c4_ld * 8u) : W;
    const uint32_t sw_r0 = m5_swiz_k32_u4(r0_ld, c4_ld);
    const uint32_t sw_r1 = m5_swiz_k32_u4(r0_ld + 32u, c4_ld);

    auto issue_k32 = [&](uint32_t st, uint32_t k32_idx) {
        const uint32_t k0 = k32_idx << 5;
        m5_cp_async_cg_16_256b(&sm.p.s_x[st][r0_ld][sw_r0],       xp0 + k0, vx0 ? 16 : 0);
        m5_cp_async_cg_16_256b(&sm.p.s_x[st][r0_ld + 32u][sw_r1], xp1 + k0, vx1 ? 16 : 0);
        m5_cp_async_cg_16_256b(&sm.p.s_w[st][r0_ld][sw_r0],       wp0 + k0, vw0 ? 16 : 0);
        m5_cp_async_cg_16_256b(&sm.p.s_w[st][r0_ld + 32u][sw_r1], wp1 + k0, vw1 ? 16 : 0);
        cp_async_commit();
    };

    if (n_k32 > 0u) issue_k32(0u, 0u);
    if (n_k32 > 1u) issue_k32(1u, 1u);

    const uint32_t ldm_tok_local = (lane & 7u) + ((lane >> 4) * 8u);
    const uint32_t ldm_c4_half   = (lane >> 3) & 1u;
    const uint32_t ldm_w_row0    = wm * 32u + (lane & 15u);
    const uint32_t ldm_w_c4_off  = (lane >> 4) & 1u;

    uint32_t st = 0u;
    for (uint32_t k32 = 0u; k32 < n_k32; ++k32) {
        const uint32_t st1 = (st + 1u == 3u) ? 0u : (st + 1u);
        const uint32_t st2 = (st1 + 1u == 3u) ? 0u : (st1 + 1u);
        if (k32 + 1u < n_k32) {
            m5_cp_async_wait<1>();
        } else {
            m5_cp_async_wait<0>();
        }
        __syncthreads();
        if (k32 + 2u < n_k32) issue_k32(st2, k32 + 2u);

        if (wn_active) {
            #pragma unroll
            for (uint32_t ks = 0u; ks < 2u; ++ks) {
                const uint32_t c4_w = ks * 2u + ldm_w_c4_off;
                const uint32_t c4_x = ks * 2u + ldm_c4_half;
                uint32_t a0_a, a1_a, a2_a, a3_a, a0_b, a1_b, a2_b, a3_b;
                uint32_t b0_0, b1_0, b0_1, b1_1, nb0_0, nb1_0, nb0_1, nb1_1;
                const uint32_t xrow0 = wn * 32u + ldm_tok_local;
                const uint32_t xrow1 = xrow0 + 16u;
                m5_ldmatrix_x4(a0_a, a1_a, a2_a, a3_a, &sm.p.s_w[st][ldm_w_row0][m5_swiz_k32_u4(ldm_w_row0, c4_w)]);
                m5_ldmatrix_x4(a0_b, a1_b, a2_b, a3_b, &sm.p.s_w[st][ldm_w_row0 + 16u][m5_swiz_k32_u4(ldm_w_row0 + 16u, c4_w)]);
                m5_ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, &sm.p.s_x[st][xrow0][m5_swiz_k32_u4(xrow0, c4_x)]);
                m5_ldmatrix_x4(nb0_0, nb1_0, nb0_1, nb1_1, &sm.p.s_x[st][xrow1][m5_swiz_k32_u4(xrow1, c4_x)]);

                mma_m16n8k16_bf16_f32(d0[0][0], d1[0][0], d2[0][0], d3[0][0], a0_a, a1_a, a2_a, a3_a, b0_0, b1_0);
                mma_m16n8k16_bf16_f32(d0[0][1], d1[0][1], d2[0][1], d3[0][1], a0_a, a1_a, a2_a, a3_a, b0_1, b1_1);
                mma_m16n8k16_bf16_f32(d0[1][0], d1[1][0], d2[1][0], d3[1][0], a0_b, a1_b, a2_b, a3_b, b0_0, b1_0);
                mma_m16n8k16_bf16_f32(d0[1][1], d1[1][1], d2[1][1], d3[1][1], a0_b, a1_b, a2_b, a3_b, b0_1, b1_1);

                mma_m16n8k16_bf16_f32(d0[0][2], d1[0][2], d2[0][2], d3[0][2], a0_a, a1_a, a2_a, a3_a, nb0_0, nb1_0);
                mma_m16n8k16_bf16_f32(d0[0][3], d1[0][3], d2[0][3], d3[0][3], a0_a, a1_a, a2_a, a3_a, nb0_1, nb1_1);
                mma_m16n8k16_bf16_f32(d0[1][2], d1[1][2], d2[1][2], d3[1][2], a0_b, a1_b, a2_b, a3_b, nb0_0, nb1_0);
                mma_m16n8k16_bf16_f32(d0[1][3], d1[1][3], d2[1][3], d3[1][3], a0_b, a1_b, a2_b, a3_b, nb0_1, nb1_1);
            }
        }
        st = st1;
    }
    __syncthreads();

    if constexpr (OUT_FP32) {
        float* Y_f32 = reinterpret_cast<float*>(Y_raw);
        if (wn_active) {
            #pragma unroll
            for (uint32_t im = 0u; im < 2u; ++im) {
                const uint32_t r0 = wm * 32u + im * 16u + g;
                const uint32_t r1 = r0 + 8u;
                #pragma unroll
                for (uint32_t in = 0u; in < 4u; ++in) {
                    const uint32_t ta = wn * 32u + in * 8u + t * 2u;
                    const uint32_t tb = ta + 1u;
                    sm.s_out_f32[ta][r0] = d0[im][in];
                    sm.s_out_f32[ta][r1] = d2[im][in];
                    sm.s_out_f32[tb][r0] = d1[im][in];
                    sm.s_out_f32[tb][r1] = d3[im][in];
                }
            }
        }
        __syncthreads();
        #pragma unroll
        for (uint32_t it = 0u; it < 8u; ++it) {
            const uint32_t idx = tid + it * 128u;
            const uint32_t tok = idx >> 4;  /* 0..63 */
            const uint32_t c4  = idx & 15u; /* 0..15 */
            const uint32_t gt  = bn0 + tok;
            const uint32_t gm  = bm0 + c4 * 4u;
            if (gt < N) {
                if (((M & 3u) == 0u) && (gm + 4u <= M)) {
                    *reinterpret_cast<float4*>(Y_f32 + (size_t)gt * M + gm) =
                        *reinterpret_cast<const float4*>(&sm.s_out_f32[tok][c4 * 4u]);
                } else if (gm < M) {
                    for (uint32_t j = 0u; j < 4u && gm + j < M; ++j) {
                        Y_f32[(size_t)gt * M + gm + j] = sm.s_out_f32[tok][c4 * 4u + j];
                    }
                }
            }
        }
    } else {
        __nv_bfloat16* Y_bf16 = reinterpret_cast<__nv_bfloat16*>(Y_raw);
        if constexpr (ACCUMULATE) {
            #pragma unroll
            for (uint32_t it = 0u; it < 4u; ++it) {
                const uint32_t idx = tid + it * 128u;
                const uint32_t tok = idx >> 3;
                const uint32_t c8  = idx & 7u;
                const uint32_t gt  = bn0 + tok;
                const uint32_t gm  = bm0 + c8 * 8u;
                if (gt < N) {
                    if (((M & 7u) == 0u) && (gm + 8u <= M)) {
                        *reinterpret_cast<uint4*>(&sm.s_out[tok][c8 * 8u]) =
                            *reinterpret_cast<const uint4*>(Y_bf16 + (size_t)gt * M + gm);
                    } else if (gm < M) {
                        for (uint32_t j = 0u; j < 8u && gm + j < M; ++j) {
                            sm.s_out[tok][c8 * 8u + j] = Y_bf16[(size_t)gt * M + gm + j];
                        }
                    }
                }
            }
            __syncthreads();
        }
        if (wn_active) {
            #pragma unroll
            for (uint32_t im = 0u; im < 2u; ++im) {
                const uint32_t r0  = wm * 32u + im * 16u + g;
                const uint32_t r1  = r0 + 8u;
                const uint32_t gr0 = bm0 + r0;
                const uint32_t gr1 = bm0 + r1;
                #pragma unroll
                for (uint32_t in = 0u; in < 4u; ++in) {
                    const uint32_t ta = wn * 32u + in * 8u + t * 2u;
                    const uint32_t tb = ta + 1u;
                    float v0 = d0[im][in], v1 = d1[im][in], v2 = d2[im][in], v3 = d3[im][in];
                    if constexpr (ACCUMULATE) {
                        const uint32_t gta = bn0 + ta;
                        const uint32_t gtb = bn0 + tb;
                        if (gta < N) {
                            if (gr0 < M) v0 += __bfloat162float(sm.s_out[ta][r0]);
                            if (gr1 < M) v2 += __bfloat162float(sm.s_out[ta][r1]);
                        }
                        if (gtb < N) {
                            if (gr0 < M) v1 += __bfloat162float(sm.s_out[tb][r0]);
                            if (gr1 < M) v3 += __bfloat162float(sm.s_out[tb][r1]);
                        }
                    }
                    sm.s_out[ta][r0] = __float2bfloat16_rn(v0);
                    sm.s_out[ta][r1] = __float2bfloat16_rn(v2);
                    sm.s_out[tb][r0] = __float2bfloat16_rn(v1);
                    sm.s_out[tb][r1] = __float2bfloat16_rn(v3);
                }
            }
        }
        __syncthreads();
        #pragma unroll
        for (uint32_t it = 0u; it < 4u; ++it) {
            const uint32_t idx = tid + it * 128u;
            const uint32_t tok = idx >> 3; /* 0..63 */
            const uint32_t c8  = idx & 7u; /* 0..7 */
            const uint32_t gt  = bn0 + tok;
            const uint32_t gm  = bm0 + c8 * 8u;
            if (gt < N) {
                if (((M & 7u) == 0u) && (gm + 8u <= M)) {
                    *reinterpret_cast<uint4*>(Y_bf16 + (size_t)gt * M + gm) =
                        *reinterpret_cast<const uint4*>(&sm.s_out[tok][c8 * 8u]);
                } else if (gm < M) {
                    for (uint32_t j = 0u; j < 8u && gm + j < M; ++j) {
                        Y_bf16[(size_t)gt * M + gm + j] = sm.s_out[tok][c8 * 8u + j];
                    }
                }
            }
        }
    }
}

/* MXFP8 (E4M3 + UE8M0 block-32) -> BF16: 1 thread = 16 elements (1x uint4 read -> 2x uint4 store).
 * 2D grid ((cols/16 + 255)/256, chunk_rows) -> zero 64-bit integer division, 0 CALL.REL! */
__global__ void __launch_bounds__(256) k_mxfp8_to_bf16_vec(
    const uint8_t* __restrict__ src_e4m3,
    const uint8_t* __restrict__ scale_u8,
    __nv_bfloat16* __restrict__ dst_bf16,
    uint32_t row_off,
    uint32_t chunk_rows,
    uint32_t cols)
{
    const uint32_t lr = blockIdx.y;
    const uint32_t vec16_per_row = cols >> 4;
    const uint32_t c16 = blockIdx.x * blockDim.x + threadIdx.x;
    if (lr >= chunk_rows || c16 >= vec16_per_row) return;

    const uint32_t r     = row_off + lr;
    const uint32_t n_blk = cols >> 5;
    const uint64_t vid   = (uint64_t)lr * vec16_per_row + c16;

    const uint4* src_u4 = reinterpret_cast<const uint4*>(src_e4m3);
    const uint4  q16    = ld_cs_u4(src_u4 + (uint64_t)r * vec16_per_row + c16);
    const uint32_t sc   = m5_ue8m0_to_bf16x2(scale_u8[(uint64_t)r * n_blk + (c16 >> 1)]);

    uint32_t b0, b1, b2, b3, b4, b5, b6, b7;
    e4m3x4_to_bf16x2x2_sm121(q16.x, b0, b1);
    e4m3x4_to_bf16x2x2_sm121(q16.y, b2, b3);
    e4m3x4_to_bf16x2x2_sm121(q16.z, b4, b5);
    e4m3x4_to_bf16x2x2_sm121(q16.w, b6, b7);

    uint4* dst_u4 = reinterpret_cast<uint4*>(dst_bf16) + (vid << 1);
    dst_u4[0] = make_uint4(
        m5_mul_bf16x2_sm121(b0, sc), m5_mul_bf16x2_sm121(b1, sc),
        m5_mul_bf16x2_sm121(b2, sc), m5_mul_bf16x2_sm121(b3, sc));
    dst_u4[1] = make_uint4(
        m5_mul_bf16x2_sm121(b4, sc), m5_mul_bf16x2_sm121(b5, sc),
        m5_mul_bf16x2_sm121(b6, sc), m5_mul_bf16x2_sm121(b7, sc));
}

/* FP8 (TENSOR / CHANNEL / BLOCK128) -> BF16: 1 thread = 16 elements (1x uint4 read -> 2x uint4 store). */
template <M5WeightFormat FMT>
__global__ void __launch_bounds__(256) k_fp8_to_bf16_vec(
    const uint8_t* __restrict__ src_e4m3,
    const float* __restrict__ scale_f32,
    float scale_tensor,
    __nv_bfloat16* __restrict__ dst_bf16,
    uint32_t row_off,
    uint32_t chunk_rows,
    uint32_t cols)
{
    const uint32_t lr = blockIdx.y;
    const uint32_t vec16_per_row = cols >> 4;
    const uint32_t c16 = blockIdx.x * blockDim.x + threadIdx.x;
    if (lr >= chunk_rows || c16 >= vec16_per_row) return;

    const uint32_t r   = row_off + lr;
    const uint64_t vid = (uint64_t)lr * vec16_per_row + c16;

    float sc = 1.0f;
    if constexpr (FMT == M5_WEIGHT_FP8_TENSOR) {
        sc = scale_tensor;
    } else if constexpr (FMT == M5_WEIGHT_FP8_CHANNEL) {
        sc = scale_f32[r];
    } else if constexpr (FMT == M5_WEIGHT_FP8_BLOCK128) {
        const uint32_t s_cols = (cols + 127u) >> 7;
        sc = scale_f32[(uint64_t)(r >> 7) * s_cols + (c16 >> 3)];
    }

    const uint4* src_u4 = reinterpret_cast<const uint4*>(src_e4m3);
    const uint4  q16    = ld_cs_u4(src_u4 + (uint64_t)r * vec16_per_row + c16);

    const float4 f0 = e4m3x4_to_f32x4(q16.x);
    const float4 f1 = e4m3x4_to_f32x4(q16.y);
    const float4 f2 = e4m3x4_to_f32x4(q16.z);
    const float4 f3 = e4m3x4_to_f32x4(q16.w);

    const uint2 o0 = pack_bf16x4(make_float4(f0.x * sc, f0.y * sc, f0.z * sc, f0.w * sc));
    const uint2 o1 = pack_bf16x4(make_float4(f1.x * sc, f1.y * sc, f1.z * sc, f1.w * sc));
    const uint2 o2 = pack_bf16x4(make_float4(f2.x * sc, f2.y * sc, f2.z * sc, f2.w * sc));
    const uint2 o3 = pack_bf16x4(make_float4(f3.x * sc, f3.y * sc, f3.z * sc, f3.w * sc));

    uint4* dst_u4 = reinterpret_cast<uint4*>(dst_bf16) + (vid << 1);
    dst_u4[0] = make_uint4(o0.x, o0.y, o1.x, o1.y);
    dst_u4[1] = make_uint4(o2.x, o2.y, o3.x, o3.y);
}

/* NVFP4 / MXFP4 -> BF16: 1 thread = 16 elements (1x uint2 read -> 2x uint4 store). */
template <bool IS_MXFP4, bool WHT16 = false>
__global__ void __launch_bounds__(256) k_fp4_to_bf16_vec(
    const uint8_t* __restrict__ src_packed,
    const uint8_t* __restrict__ scale_u8,
    float scale2,
    __nv_bfloat16* __restrict__ dst_bf16,
    uint32_t row_off,
    uint32_t chunk_rows,
    uint32_t cols,
    uint32_t wht16_seed = 0u)
{
    const uint32_t lr = blockIdx.y;
    const uint32_t vec16_per_row = cols >> 4;
    const uint32_t c16 = blockIdx.x * blockDim.x + threadIdx.x;
    if (lr >= chunk_rows || c16 >= vec16_per_row) return;

    const uint32_t r   = row_off + lr;
    const uint64_t vid = (uint64_t)lr * vec16_per_row + c16;

    const uint2* src_u2 = reinterpret_cast<const uint2*>(src_packed);
    const uint2  q16    = ld_stream_256b_u2(src_u2 + (uint64_t)r * vec16_per_row + c16);

    uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
    if constexpr (IS_MXFP4) {
        const uint32_t n_blk32 = cols >> 5;
        const uint32_t sc      = m5_ue8m0_to_bf16x2(scale_u8[(uint64_t)r * n_blk32 + (c16 >> 1)]);
        e2m1x8_scaled_to_bf16x2x4_sm121(q16.x, sc, w0, w1, w2, w3);
        e2m1x8_scaled_to_bf16x2x4_sm121(q16.y, sc, w4, w5, w6, w7);
        uint4* dst_u4 = reinterpret_cast<uint4*>(dst_bf16) + (vid << 1);
        dst_u4[0] = make_uint4(w0, w1, w2, w3);
        dst_u4[1] = make_uint4(w4, w5, w6, w7);
    } else {
        const float sc = m5_e4m3_to_f32(scale_u8[(uint64_t)r * vec16_per_row + c16]) *
                         (WHT16 ? (scale2 * 0.25f) : scale2);
        e2m1x8_to_bf16x2x4_sm121(q16.x, w0, w1, w2, w3);
        e2m1x8_to_bf16x2x4_sm121(q16.y, w4, w5, w6, w7);
        float v0  = bf16x2_lo_f32(w0) * sc, v1  = bf16x2_hi_f32(w0) * sc;
        float v2  = bf16x2_lo_f32(w1) * sc, v3  = bf16x2_hi_f32(w1) * sc;
        float v4  = bf16x2_lo_f32(w2) * sc, v5  = bf16x2_hi_f32(w2) * sc;
        float v6  = bf16x2_lo_f32(w3) * sc, v7  = bf16x2_hi_f32(w3) * sc;
        float v8  = bf16x2_lo_f32(w4) * sc, v9  = bf16x2_hi_f32(w4) * sc;
        float v10 = bf16x2_lo_f32(w5) * sc, v11 = bf16x2_hi_f32(w5) * sc;
        float v12 = bf16x2_lo_f32(w6) * sc, v13 = bf16x2_hi_f32(w6) * sc;
        float v14 = bf16x2_lo_f32(w7) * sc, v15 = bf16x2_hi_f32(w7) * sc;
        if constexpr (WHT16) {
            m5_pf_irht16_inreg_f32_unscaled(v0, v1, v2, v3, v4, v5, v6, v7,
                                            v8, v9, v10, v11, v12, v13, v14, v15,
                                            c16 << 4, wht16_seed);
        }
        const uint2 o0 = pack_bf16x4(make_float4(v0,  v1,  v2,  v3));
        const uint2 o1 = pack_bf16x4(make_float4(v4,  v5,  v6,  v7));
        const uint2 o2 = pack_bf16x4(make_float4(v8,  v9,  v10, v11));
        const uint2 o3 = pack_bf16x4(make_float4(v12, v13, v14, v15));
        uint4* dst_u4 = reinterpret_cast<uint4*>(dst_bf16) + (vid << 1);
        dst_u4[0] = make_uint4(o0.x, o0.y, o1.x, o1.y);
        dst_u4[1] = make_uint4(o2.x, o2.y, o3.x, o3.y);
    }
}

/* ============================================================================
 * 3. Token-Grouped SM121 HMMA.16816 MXFP4 MoE Prefill Kernels
 * ============================================================================ */

struct M5MoeTileMeta {
    uint16_t expert;     /* bits 0..14: expert id; bit 15: 1 if final tile of expert (evict_first) */
    uint16_t tok_cnt;    /* 1..BM */
    uint32_t tok_start;  /* starting index in sorted token array [0..P-1] */
    uint32_t done_cnt;   /* atomic counter for guaranteed last-reader L2 discard of mid_scratch */
};

static constexpr uint32_t M5_PREFILL_MOE_MAX_EXP = 512u;

/* Single-CTA (512 threads) parallel warp-scan GPU histogram + prefix sum + tile builder + token/weight scatter.
 * Eliminates the serial 512-expert tid==0 scan loop and hardware UDIV for top_k==10 (~6-7x faster at 4096t!). */
template <uint32_t BM>
__global__ void __launch_bounds__(512) k_m5_moe_build_and_scatter(
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_weights,
    M5MoeTileMeta* __restrict__ d_tiles,
    uint32_t* __restrict__ d_num_tiles,
    int32_t* __restrict__ d_sorted_tok,
    float* __restrict__ d_sorted_w,
    uint32_t P,
    uint32_t top_k,
    uint32_t E,
    uint32_t pdl_flags = 0u)
{
    /* Disjoint from k_m5_quant_x_mxfp4_2term: signal at entry so quant_x runs concurrently on the other 47 SMs! */
    m5_pdl_signal(pdl_flags);
    __shared__ uint32_t s_counts[M5_PREFILL_MOE_MAX_EXP];
    __shared__ uint32_t s_write_pos[M5_PREFILL_MOE_MAX_EXP];
    __shared__ uint32_t s_warp_c[16];
    __shared__ uint32_t s_warp_nt[16];

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    s_counts[tid] = 0u;
    __syncthreads();

    const bool vec4 = ((((uintptr_t)topk_ids | (uintptr_t)topk_weights) & 15u) == 0u);
    const uint32_t P4 = vec4 ? (P & ~3u) : 0u;
    if (P4 > 0u) {
        const int4* ids4 = reinterpret_cast<const int4*>(topk_ids);
        for (uint32_t p4 = tid; p4 < (P4 >> 2); p4 += 512u) {
            const int4 v = ids4[p4];
            if ((uint32_t)v.x < E) atomicAdd(&s_counts[(uint32_t)v.x], 1u);
            if ((uint32_t)v.y < E) atomicAdd(&s_counts[(uint32_t)v.y], 1u);
            if ((uint32_t)v.z < E) atomicAdd(&s_counts[(uint32_t)v.z], 1u);
            if ((uint32_t)v.w < E) atomicAdd(&s_counts[(uint32_t)v.w], 1u);
        }
    }
    for (uint32_t p = P4 + tid; p < P; p += 512u) {
        const uint32_t e = (uint32_t)topk_ids[p];
        if (e < E) atomicAdd(&s_counts[e], 1u);
    }
    __syncthreads();

    /* 512-thread parallel exclusive prefix sum over counts and tile counts */
    const uint32_t c  = (tid < E) ? s_counts[tid] : 0u;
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
        s_write_pos[tid] = tok_off;
        if (c > 0u) {
            uint32_t t_idx = tile_off;
            for (uint32_t off = 0u; off < c; off += BM) {
                const uint32_t cnt = (c - off < BM) ? (c - off) : BM;
                M5MoeTileMeta tm;
                tm.expert    = (uint16_t)(tid | ((off + BM >= c) ? 0x8000u : 0u));
                tm.tok_cnt   = (uint16_t)cnt;
                tm.tok_start = tok_off + off;
                tm.done_cnt  = 0u;
                d_tiles[t_idx++] = tm;
            }
        }
    }
    if (tid == 511u) {
        d_num_tiles[0] = tile_off + nt;
        d_num_tiles[1] = 0u;
    }
    __syncthreads();

    auto emit_one = [&](uint32_t mk, uint32_t e, float w) __attribute__((always_inline)) {
        if (e < E) {
            const uint32_t pos = atomicAdd(&s_write_pos[e], 1u);
            d_sorted_tok[pos] = (top_k == 10u)
                ? (int32_t)(((uint64_t)mk * 0xCCCCCCCDull) >> 35)
                : (int32_t)(mk / top_k);
            d_sorted_w[pos] = w;
        }
    };
    if (P4 > 0u) {
        const int4*   ids4 = reinterpret_cast<const int4*>(topk_ids);
        const float4* wts4 = reinterpret_cast<const float4*>(topk_weights);
        for (uint32_t p4 = tid; p4 < (P4 >> 2); p4 += 512u) {
            const int4   ev = ids4[p4];
            const float4 wv = wts4[p4];
            const uint32_t mk0 = p4 << 2;
            emit_one(mk0 + 0u, (uint32_t)ev.x, wv.x);
            emit_one(mk0 + 1u, (uint32_t)ev.y, wv.y);
            emit_one(mk0 + 2u, (uint32_t)ev.z, wv.z);
            emit_one(mk0 + 3u, (uint32_t)ev.w, wv.w);
        }
    }
    for (uint32_t mk = P4 + tid; mk < P; mk += 512u) {
        emit_one(mk, (uint32_t)topk_ids[mk], topk_weights[mk]);
    }
}

/* ============================================================================
 * 3B. Native SM121 2-Term Residual MXFP4 (OMMA.SF.16864, scale_vec::2X, ue8m0)
 *     Grouped MoE Prefill (BN=128, BM=64, K_TILE=128, 256 threads, 2 CTAs/SM):
 *     - Zero weight dequantization ALU: native MXFP4 + UE8M0 hardware block-32 scales
 *     - Fused in-register 2-term MXFP4 mid_scratch quantization (47% less VRAM traffic)
 *     - Guaranteed last-reader l2_discard_128b on dead mid_scratch lines
 *     - Coalesced warp-wide contiguous FP32 atomicAdd epilogue
 * ============================================================================ */

/* m5_atom_global_acq_rel_add_u32 defined at top of file */

template <uint16_t BID_A, uint16_t BID_B, uint16_t TID_B>
__device__ __forceinline__ void mma_m16n8k64_mxf4_ue8m0(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb)
{
    const uint16_t bidA = BID_A, tidA = 0u, bidB = BID_B, tidB = TID_B;
    asm volatile(
        "mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, "
        "%10, {%11, %12}, %13, {%14, %15};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(sfa), "h"(bidA), "h"(tidA),
          "r"(sfb), "h"(bidB), "h"(tidB));
}

__device__ __forceinline__ void m5_moe_transpose_w_k128(
    const uint4& w, uint32_t tid4,
    uint32_t& ks0_lo, uint32_t& ks0_hi, uint32_t& ks1_lo, uint32_t& ks1_hi)
{
    const bool odd = (tid4 & 1u) != 0u;
    const uint32_t s0_a = odd ? w.x : w.y;
    const uint32_t s0_b = odd ? w.z : w.w;
    const uint32_t p0_a = __shfl_xor_sync(0xffffffffu, s0_a, 1);
    const uint32_t p0_b = __shfl_xor_sync(0xffffffffu, s0_b, 1);
    const uint32_t t0 = odd ? p0_a : w.x;
    const uint32_t t1 = odd ? w.y  : p0_a;
    const uint32_t t2 = odd ? p0_b : w.z;
    const uint32_t t3 = odd ? w.w  : p0_b;

    const bool hi2 = (tid4 & 2u) != 0u;
    const uint32_t s1_a = hi2 ? t0 : t2;
    const uint32_t s1_b = hi2 ? t1 : t3;
    const uint32_t p1_a = __shfl_xor_sync(0xffffffffu, s1_a, 2);
    const uint32_t p1_b = __shfl_xor_sync(0xffffffffu, s1_b, 2);
    ks0_lo = hi2 ? p1_a : t0;
    ks0_hi = hi2 ? p1_b : t1;
    ks1_lo = hi2 ? t2   : p1_a;
    ks1_hi = hi2 ? t3   : p1_b;
}

__device__ __forceinline__ uint8_t m5_amax_to_ue8m0_div6(float amax, float& scale_out, float& inv_out) {
    const float    raw_s = amax * (1.0f / 6.0f);
    const uint32_t bits  = __float_as_uint(raw_s);
    const uint32_t exp   = (bits >> 23) & 0xFFu;
    const uint32_t man   = bits & 0x007FFFFFu;
    uint32_t e = (exp == 0u) ? 1u : (exp + ((man != 0u) ? 1u : 0u));
    if (e > 254u) e = 254u;
    scale_out = __uint_as_float(e << 23);
    inv_out   = (e <= 253u) ? __uint_as_float((254u - e) << 23) : 5.877471754111438e-39f;
    return (uint8_t)e;
}

/* Single-pass BF16 x_latent [T, K] -> K_TILE=128 interleaved 2-Term Residual MXFP4 (0 global scale!)
 * with optional fused streaming zeroing of FP32 acc_scratch[T, K] (eliminates separate cudaMemsetAsync!).
 * Grid: (K/128, ceil(T/32)), Block: 128 threads (1 thread = 1 exact block-32). */
__global__ void __launch_bounds__(128) k_m5_quant_x_mxfp4_2term(
    const __nv_bfloat16* __restrict__ src_bf16,
    uint8_t* __restrict__ dst_q_2t,
    uint8_t* __restrict__ dst_sf_2t,
    float* __restrict__ acc_scratch_zero,
    uint32_t T, uint32_t K,
    uint32_t pdl_flags = 0u)
{
    const uint32_t k128 = blockIdx.x;
    const uint32_t r    = blockIdx.y * 32u + (threadIdx.x >> 2);
    const uint32_t b4   = threadIdx.x & 3u;
    uint4 q_hi = make_uint4(0u, 0u, 0u, 0u), q_lo = make_uint4(0u, 0u, 0u, 0u);
    uint8_t sf_hi = 0u, sf_lo = 0u;
    if (r < T) {
        const size_t base = (size_t)r * K + (size_t)k128 * 128u + (size_t)b4 * 32u;
        const uint4* src_u4 = reinterpret_cast<const uint4*>(src_bf16 + base);
        const uint4 u0 = src_u4[0], u1 = src_u4[1], u2 = src_u4[2], u3 = src_u4[3];
        if (acc_scratch_zero != nullptr) {
            uint8_t* z = reinterpret_cast<uint8_t*>(acc_scratch_zero + base);
            const uint4 z0 = make_uint4(0u, 0u, 0u, 0u);
            if ((((uintptr_t)z) & 31u) == 0u) {
                const uint64_t ef_pol = l2_evict_first_policy();
                #pragma unroll
                for (int i = 0; i < 4; ++i) m5_st_ef_256b(z + i * 32, ef_pol, z0, z0);
            } else {
                uint4* z4 = reinterpret_cast<uint4*>(z);
                #pragma unroll
                for (int i = 0; i < 8; ++i) m5_st_cs_u4(z4 + i, z0);
            }
        }
        const uint32_t m0 = m5_bf16x2_max(m5_bf16x2_absmax(u0.x, u0.y), m5_bf16x2_absmax(u0.z, u0.w));
        const uint32_t m1 = m5_bf16x2_max(m5_bf16x2_absmax(u1.x, u1.y), m5_bf16x2_absmax(u1.z, u1.w));
        const uint32_t m2 = m5_bf16x2_max(m5_bf16x2_absmax(u2.x, u2.y), m5_bf16x2_absmax(u2.z, u2.w));
        const uint32_t m3 = m5_bf16x2_max(m5_bf16x2_absmax(u3.x, u3.y), m5_bf16x2_absmax(u3.z, u3.w));
        const uint32_t mm = m5_bf16x2_max(m5_bf16x2_max(m0, m1), m5_bf16x2_max(m2, m3));
        const float bmax_hi = fmaxf(bf16x2_lo_f32(mm), bf16x2_hi_f32(mm));
        if (bmax_hi > 0.0f) {
            float sc_hi, inv_hi;
            sf_hi = m5_amax_to_ue8m0_div6(bmax_hi, sc_hi, inv_hi);
            float v[32];
            auto unpack8 = [&](int o, const uint4& u) __attribute__((always_inline)) {
                v[o + 0] = bf16x2_lo_f32(u.x); v[o + 1] = bf16x2_hi_f32(u.x);
                v[o + 2] = bf16x2_lo_f32(u.y); v[o + 3] = bf16x2_hi_f32(u.y);
                v[o + 4] = bf16x2_lo_f32(u.z); v[o + 5] = bf16x2_hi_f32(u.z);
                v[o + 6] = bf16x2_lo_f32(u.w); v[o + 7] = bf16x2_hi_f32(u.w);
            };
            unpack8(0, u0); unpack8(8, u1); unpack8(16, u2); unpack8(24, u3);
            q_hi.x = m5_f32x8_to_e2m1x8(v[0]*inv_hi, v[1]*inv_hi, v[2]*inv_hi, v[3]*inv_hi,
                                        v[4]*inv_hi, v[5]*inv_hi, v[6]*inv_hi, v[7]*inv_hi);
            q_hi.y = m5_f32x8_to_e2m1x8(v[8]*inv_hi, v[9]*inv_hi, v[10]*inv_hi, v[11]*inv_hi,
                                        v[12]*inv_hi, v[13]*inv_hi, v[14]*inv_hi, v[15]*inv_hi);
            q_hi.z = m5_f32x8_to_e2m1x8(v[16]*inv_hi, v[17]*inv_hi, v[18]*inv_hi, v[19]*inv_hi,
                                        v[20]*inv_hi, v[21]*inv_hi, v[22]*inv_hi, v[23]*inv_hi);
            q_hi.w = m5_f32x8_to_e2m1x8(v[24]*inv_hi, v[25]*inv_hi, v[26]*inv_hi, v[27]*inv_hi,
                                        v[28]*inv_hi, v[29]*inv_hi, v[30]*inv_hi, v[31]*inv_hi);
            float bmax_lo = 0.0f;
            auto res8 = [&](int o, uint32_t q) __attribute__((always_inline)) {
                uint32_t d0, d1, d2, d3;
                e2m1x8_to_bf16x2x4_sm121(q, d0, d1, d2, d3);
                v[o + 0] = fmaf(-bf16x2_lo_f32(d0), sc_hi, v[o + 0]);
                v[o + 1] = fmaf(-bf16x2_hi_f32(d0), sc_hi, v[o + 1]);
                v[o + 2] = fmaf(-bf16x2_lo_f32(d1), sc_hi, v[o + 2]);
                v[o + 3] = fmaf(-bf16x2_hi_f32(d1), sc_hi, v[o + 3]);
                v[o + 4] = fmaf(-bf16x2_lo_f32(d2), sc_hi, v[o + 4]);
                v[o + 5] = fmaf(-bf16x2_hi_f32(d2), sc_hi, v[o + 5]);
                v[o + 6] = fmaf(-bf16x2_lo_f32(d3), sc_hi, v[o + 6]);
                v[o + 7] = fmaf(-bf16x2_hi_f32(d3), sc_hi, v[o + 7]);
                #pragma unroll
                for (int i = 0; i < 8; ++i) bmax_lo = fmaxf(bmax_lo, fabsf(v[o + i]));
            };
            res8(0, q_hi.x); res8(8, q_hi.y); res8(16, q_hi.z); res8(24, q_hi.w);
            if (bmax_lo > 0.0f) {
                float sc_lo, inv_lo;
                sf_lo = m5_amax_to_ue8m0_div6(bmax_lo, sc_lo, inv_lo);
                q_lo.x = m5_f32x8_to_e2m1x8(v[0]*inv_lo, v[1]*inv_lo, v[2]*inv_lo, v[3]*inv_lo,
                                            v[4]*inv_lo, v[5]*inv_lo, v[6]*inv_lo, v[7]*inv_lo);
                q_lo.y = m5_f32x8_to_e2m1x8(v[8]*inv_lo, v[9]*inv_lo, v[10]*inv_lo, v[11]*inv_lo,
                                            v[12]*inv_lo, v[13]*inv_lo, v[14]*inv_lo, v[15]*inv_lo);
                q_lo.z = m5_f32x8_to_e2m1x8(v[16]*inv_lo, v[17]*inv_lo, v[18]*inv_lo, v[19]*inv_lo,
                                            v[20]*inv_lo, v[21]*inv_lo, v[22]*inv_lo, v[23]*inv_lo);
                q_lo.w = m5_f32x8_to_e2m1x8(v[24]*inv_lo, v[25]*inv_lo, v[26]*inv_lo, v[27]*inv_lo,
                                            v[28]*inv_lo, v[29]*inv_lo, v[30]*inv_lo, v[31]*inv_lo);
            }
        }
    }
    const uint32_t hi_u = (uint32_t)sf_hi;
    const uint32_t h01  = hi_u | (__shfl_xor_sync(0xffffffffu, hi_u, 1) << 8);
    const uint32_t h03  = h01  | (__shfl_xor_sync(0xffffffffu, h01,  2) << 16);
    const uint32_t lo_u = (uint32_t)sf_lo;
    const uint32_t l01  = lo_u | (__shfl_xor_sync(0xffffffffu, lo_u, 1) << 8);
    const uint32_t l03  = l01  | (__shfl_xor_sync(0xffffffffu, l01,  2) << 16);
    if (r < T) {
        uint8_t* q_blk = dst_q_2t + (size_t)r * K + (size_t)k128 * 128u;
        *(uint4*)(q_blk + (size_t)b4 * 16u)       = q_hi;
        *(uint4*)(q_blk + 64u + (size_t)b4 * 16u) = q_lo;
        if (b4 == 0u) {
            *(uint2*)(dst_sf_2t + (size_t)r * (K >> 4) + (size_t)k128 * 8u) = make_uint2(h03, l03);
        }
    }
    __syncthreads();
    m5_pdl_wait(pdl_flags);
    m5_pdl_signal(pdl_flags);
}

__device__ __forceinline__ uint8_t m5_amax_to_ue8m0_div6_thresh(
    float amax, uint32_t man_thresh, float& scale_out, float& inv_out)
{
    const float    raw_s = amax * (1.0f / 6.0f);
    const uint32_t bits  = __float_as_uint(raw_s);
    const uint32_t exp   = (bits >> 23) & 0xFFu;
    const uint32_t man   = bits & 0x007FFFFFu;
    uint32_t e = (exp == 0u) ? 1u : (exp + ((man >= man_thresh) ? 1u : 0u));
    if (e > 254u) e = 254u;
    scale_out = __uint_as_float(e << 23);
    inv_out   = (e <= 253u) ? __uint_as_float((254u - e) << 23) : 5.877471754111438e-39f;
    return (uint8_t)e;
}

/* Single-pass BF16 x_latent [T, K] -> 1-Term MXFP4 (contiguous [T, K/2] + [T, K/32] UE8M0)
 * with optional fused streaming zeroing of FP32 acc_scratch[T, K].
 * Drops residual x_q_lo computation and halves activation write/read footprint. */
__global__ void __launch_bounds__(128) k_m5_quant_x_mxfp4_1term(
    const __nv_bfloat16* __restrict__ src_bf16,
    uint8_t* __restrict__ dst_q_1t,
    uint8_t* __restrict__ dst_sf_1t,
    float* __restrict__ acc_scratch_zero,
    uint32_t T, uint32_t K,
    uint32_t man_thresh = 1u,
    uint32_t pdl_flags = 0u)
{
    const uint32_t k128 = blockIdx.x;
    const uint32_t r    = blockIdx.y * 32u + (threadIdx.x >> 2);
    const uint32_t b4   = threadIdx.x & 3u;
    uint4   q_hi  = make_uint4(0u, 0u, 0u, 0u);
    uint8_t sf_hi = 0u;
    if (r < T) {
        const size_t base = (size_t)r * K + (size_t)k128 * 128u + (size_t)b4 * 32u;
        const uint4* src_u4 = reinterpret_cast<const uint4*>(src_bf16 + base);
        const uint4 u0 = src_u4[0], u1 = src_u4[1], u2 = src_u4[2], u3 = src_u4[3];
        if (acc_scratch_zero != nullptr) {
            uint8_t* z = reinterpret_cast<uint8_t*>(acc_scratch_zero + base);
            const uint4 z0 = make_uint4(0u, 0u, 0u, 0u);
            if ((((uintptr_t)z) & 31u) == 0u) {
                const uint64_t ef_pol = l2_evict_first_policy();
                #pragma unroll
                for (int i = 0; i < 4; ++i) m5_st_ef_256b(z + i * 32, ef_pol, z0, z0);
            } else {
                uint4* z4 = reinterpret_cast<uint4*>(z);
                #pragma unroll
                for (int i = 0; i < 8; ++i) m5_st_cs_u4(z4 + i, z0);
            }
        }
        const uint32_t m0 = m5_bf16x2_max(m5_bf16x2_absmax(u0.x, u0.y), m5_bf16x2_absmax(u0.z, u0.w));
        const uint32_t m1 = m5_bf16x2_max(m5_bf16x2_absmax(u1.x, u1.y), m5_bf16x2_absmax(u1.z, u1.w));
        const uint32_t m2 = m5_bf16x2_max(m5_bf16x2_absmax(u2.x, u2.y), m5_bf16x2_absmax(u2.z, u2.w));
        const uint32_t m3 = m5_bf16x2_max(m5_bf16x2_absmax(u3.x, u3.y), m5_bf16x2_absmax(u3.z, u3.w));
        const uint32_t mm = m5_bf16x2_max(m5_bf16x2_max(m0, m1), m5_bf16x2_max(m2, m3));
        const float bmax_hi = fmaxf(bf16x2_lo_f32(mm), bf16x2_hi_f32(mm));
        if (bmax_hi > 0.0f) {
            float sc_hi, inv_hi;
            sf_hi = m5_amax_to_ue8m0_div6_thresh(bmax_hi, man_thresh, sc_hi, inv_hi);
            auto pack8 = [&](const uint4& u) __attribute__((always_inline)) -> uint32_t {
                return m5_f32x8_to_e2m1x8(
                    bf16x2_lo_f32(u.x) * inv_hi, bf16x2_hi_f32(u.x) * inv_hi,
                    bf16x2_lo_f32(u.y) * inv_hi, bf16x2_hi_f32(u.y) * inv_hi,
                    bf16x2_lo_f32(u.z) * inv_hi, bf16x2_hi_f32(u.z) * inv_hi,
                    bf16x2_lo_f32(u.w) * inv_hi, bf16x2_hi_f32(u.w) * inv_hi);
            };
            q_hi = make_uint4(pack8(u0), pack8(u1), pack8(u2), pack8(u3));
        }
    }
    const uint32_t hi_u = (uint32_t)sf_hi;
    const uint32_t h01  = hi_u | (__shfl_xor_sync(0xffffffffu, hi_u, 1) << 8);
    const uint32_t h03  = h01  | (__shfl_xor_sync(0xffffffffu, h01,  2) << 16);
    if (r < T) {
        uint8_t* q_blk = dst_q_1t + (size_t)r * (size_t)(K >> 1) + (size_t)k128 * 64u;
        *(uint4*)(q_blk + (size_t)b4 * 16u) = q_hi;
        if (b4 == 0u) {
            *(uint32_t*)(dst_sf_1t + (size_t)r * (size_t)(K >> 5) + (size_t)k128 * 4u) = h03;
        }
    }
    __syncthreads();
    m5_pdl_wait(pdl_flags);
    m5_pdl_signal(pdl_flags);
}

/* Stage 1 (2-Term Residual MXFP4 OMMA.SF.16864): Up-Proj + Clamped ReLU^2 + Routing Weight
 * + Fused in-register 2-Term MXFP4 quantization directly into packed mid_2t_bytes! */
__global__ void __launch_bounds__(256, 2) k_m5_moe_mxfp4_up_2term(
    const uint8_t* __restrict__ x_q_2t,
    const uint8_t* __restrict__ x_sf_2t,
    const uint8_t* __restrict__ up_data,
    const uint8_t* __restrict__ up_scale,
    const M5MoeTileMeta* __restrict__ d_tiles,
    const uint32_t* __restrict__ d_num_tiles,
    const int32_t* __restrict__ d_sorted_tok,
    const float* __restrict__ d_sorted_w,
    uint8_t* __restrict__ mid_2t_bytes,
    uint32_t latent_dim,
    uint32_t inter_dim,
    uint32_t mid_row_stride,
    float clamp_val)
{
    const uint32_t tile_id = blockIdx.y;
    if (tile_id >= d_num_tiles[0]) return;

    const M5MoeTileMeta tm   = d_tiles[tile_id];
    const uint32_t e         = (uint32_t)tm.expert & 0x7fffu;
    const bool     evict_w   = (((uint32_t)tm.expert & 0x8000u) != 0u);
    const uint32_t batch     = tm.tok_cnt;
    const uint32_t tok_start = tm.tok_start;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gid  = lane >> 2;
    const uint32_t tid4 = lane & 3u;

    const uint32_t row_base = blockIdx.x * 128u;
    const uint32_t lr0 = warp * 16u + gid;
    const uint32_t lr1 = lr0 + 8u;
    const uint32_t r0  = row_base + lr0;
    const uint32_t r1  = row_base + lr1;
    const bool     v0  = (r0 < inter_dim);
    const bool     v1  = (r1 < inter_dim);

    const size_t row_bytes   = (size_t)(latent_dim >> 1);
    const size_t scale_j     = (size_t)(latent_dim >> 5);
    const size_t x_sf_stride = (size_t)(latent_dim >> 4);
    const uint8_t* w_e  = up_data  + (size_t)e * inter_dim * row_bytes;
    const uint8_t* w_sb = up_scale + (size_t)e * inter_dim * scale_j;

    __shared__ uint32_t s_toks[64];
    __shared__ float    s_w[64];
    __shared__ union {
        struct {
            alignas(16) uint32_t q_hi[64][20];
            alignas(16) uint32_t q_lo[64][20];
            alignas(16) uint32_t sf[64][2];
        } x[2];
        alignas(16) __nv_bfloat16 out_bf16[64][136];
    } smem;

    if (tid < 64u) {
        if (tid < batch) {
            s_toks[tid] = (uint32_t)d_sorted_tok[tok_start + tid];
            s_w[tid]    = d_sorted_w[tok_start + tid];
        } else {
            s_toks[tid] = 0u;
            s_w[tid]    = 0.0f;
        }
    }
    __syncthreads();

    float d0[8], d1[8], d2[8], d3[8];
    #pragma unroll
    for (int ns = 0; ns < 8; ++ns) { d0[ns] = 0.0f; d1[ns] = 0.0f; d2[ns] = 0.0f; d3[ns] = 0.0f; }

    const uint32_t r_sf        = (tid4 & 1u) ? r1 : r0;
    const bool     v_sf        = (tid4 < 2u) && (r_sf < inter_dim);
    const uint32_t ldm_tok_off = ((lane >> 4) * 8u) + (lane & 7u);
    const uint32_t ldm_col_off = ((lane >> 3) & 1u) * 4u;
    const uint32_t x_tloc      = tid >> 3;
    const uint32_t x_c16       = tid & 7u;
    const bool     x_is_lo     = (x_c16 >= 4u);
    const uint32_t x_c4_col    = (x_c16 & 3u) * 4u;

    const size_t q_off0 = (size_t)s_toks[x_tloc]       * latent_dim + (size_t)x_c16 * 16u;
    const size_t q_off1 = (size_t)s_toks[x_tloc + 32u] * latent_dim + (size_t)x_c16 * 16u;
    const size_t sf_off = (tid < 64u) ? ((size_t)s_toks[tid] * x_sf_stride) : 0u;
    const uint64_t w_pol = m5_l2_policy_for_tile(evict_w);

    auto ld_w_u4 = [&](const void* p) __attribute__((always_inline)) -> uint4 {
        return m5_ld_pol_u4(p, w_pol);
    };

    if ((x_tloc & ~15u) < batch) {
        uint32_t* dst0 = x_is_lo ? &smem.x[0].q_lo[x_tloc][x_c4_col] : &smem.x[0].q_hi[x_tloc][x_c4_col];
        cp_async_ca_16(dst0, (x_tloc < batch) ? (x_q_2t + q_off0) : x_q_2t, (x_tloc < batch) ? 16 : 0);
    }
    if (((x_tloc + 32u) & ~15u) < batch) {
        const uint32_t tl1 = x_tloc + 32u;
        uint32_t* dst1 = x_is_lo ? &smem.x[0].q_lo[tl1][x_c4_col] : &smem.x[0].q_hi[tl1][x_c4_col];
        cp_async_ca_16(dst1, (tl1 < batch) ? (x_q_2t + q_off1) : x_q_2t, (tl1 < batch) ? 16 : 0);
    }
    if (tid < 64u && (tid & ~15u) < batch) {
        cp_async_ca_8(&smem.x[0].sf[tid][0],
                      (tid < batch) ? (x_sf_2t + sf_off) : x_sf_2t, (tid < batch) ? 8 : 0);
    }
    cp_async_commit();

    uint4 w0 = v0 ? ld_w_u4(w_e + (size_t)r0 * row_bytes + tid4 * 16u) : make_uint4(0u, 0u, 0u, 0u);
    uint4 w1 = v1 ? ld_w_u4(w_e + (size_t)r1 * row_bytes + tid4 * 16u) : make_uint4(0u, 0u, 0u, 0u);
    uint32_t sfa = v_sf ? m5_ld_pol_u32(w_sb + (size_t)r_sf * scale_j, w_pol) : 0u;
    cp_async_wait_all();
    __syncthreads();

    for (uint32_t k0 = 0u; k0 < latent_dim; k0 += 128u) {
        const uint32_t stage = (k0 >> 7) & 1u;
        const uint32_t next  = stage ^ 1u;
        const uint32_t nk0   = k0 + 128u;

        if (nk0 < latent_dim) {
            if ((x_tloc & ~15u) < batch) {
                uint32_t* dst0 = x_is_lo ? &smem.x[next].q_lo[x_tloc][x_c4_col] : &smem.x[next].q_hi[x_tloc][x_c4_col];
                cp_async_ca_16(dst0, (x_tloc < batch) ? (x_q_2t + q_off0 + nk0) : x_q_2t, (x_tloc < batch) ? 16 : 0);
            }
            if (((x_tloc + 32u) & ~15u) < batch) {
                const uint32_t tl1 = x_tloc + 32u;
                uint32_t* dst1 = x_is_lo ? &smem.x[next].q_lo[tl1][x_c4_col] : &smem.x[next].q_hi[tl1][x_c4_col];
                cp_async_ca_16(dst1, (tl1 < batch) ? (x_q_2t + q_off1 + nk0) : x_q_2t, (tl1 < batch) ? 16 : 0);
            }
            if (tid < 64u && (tid & ~15u) < batch) {
                cp_async_ca_8(&smem.x[next].sf[tid][0],
                              (tid < batch) ? (x_sf_2t + sf_off + (nk0 >> 4)) : x_sf_2t, (tid < batch) ? 8 : 0);
            }
            cp_async_commit();
        }

        uint32_t a0_0, a2_0, a0_1, a2_1;
        uint32_t a1_0, a3_0, a1_1, a3_1;
        m5_moe_transpose_w_k128(w0, tid4, a0_0, a2_0, a0_1, a2_1);
        m5_moe_transpose_w_k128(w1, tid4, a1_0, a3_0, a1_1, a3_1);
        const uint32_t sfa_cur = sfa;

        if (nk0 < latent_dim) {
            const size_t nkb = nk0 >> 1;
            w0  = v0   ? ld_w_u4(w_e + (size_t)r0 * row_bytes + nkb + tid4 * 16u) : make_uint4(0u, 0u, 0u, 0u);
            w1  = v1   ? ld_w_u4(w_e + (size_t)r1 * row_bytes + nkb + tid4 * 16u) : make_uint4(0u, 0u, 0u, 0u);
            sfa = v_sf ? m5_ld_pol_u32(w_sb + (size_t)r_sf * scale_j + (nk0 >> 5), w_pol) : 0u;
        }

        #pragma unroll
        for (int q4 = 0; q4 < 2; ++q4) {
            const uint32_t tok_q4 = (uint32_t)q4 * 32u;
            if (tok_q4 < batch) {
                const uint32_t ns0 = (uint32_t)q4 * 4u;
                const bool sf_valid = (tid4 < 2u || (tok_q4 + 16u) < batch);
                const uint32_t sfb4_hi = sf_valid ? smem.x[stage].sf[(ns0 + tid4) * 8u + gid][0] : 0u;
                const uint32_t sfb4_lo = sf_valid ? smem.x[stage].sf[(ns0 + tid4) * 8u + gid][1] : 0u;

                uint32_t b0_a, b1_a, b0_b, b1_b;
                m5_ldmatrix_x4(b0_a, b1_a, b0_b, b1_b, &smem.x[stage].q_hi[ns0 * 8u + ldm_tok_off][ldm_col_off]);
                mma_m16n8k64_mxf4_ue8m0<0u, 0u, 0u>(d0[ns0+0u], d1[ns0+0u], d2[ns0+0u], d3[ns0+0u], a0_0, a1_0, a2_0, a3_0, b0_a, b1_a, sfa_cur, sfb4_hi);
                if ((tok_q4 + 8u) < batch)
                    mma_m16n8k64_mxf4_ue8m0<0u, 0u, 1u>(d0[ns0+1u], d1[ns0+1u], d2[ns0+1u], d3[ns0+1u], a0_0, a1_0, a2_0, a3_0, b0_b, b1_b, sfa_cur, sfb4_hi);

                m5_ldmatrix_x4(b0_a, b1_a, b0_b, b1_b, &smem.x[stage].q_lo[ns0 * 8u + ldm_tok_off][ldm_col_off]);
                mma_m16n8k64_mxf4_ue8m0<0u, 0u, 0u>(d0[ns0+0u], d1[ns0+0u], d2[ns0+0u], d3[ns0+0u], a0_0, a1_0, a2_0, a3_0, b0_a, b1_a, sfa_cur, sfb4_lo);
                if ((tok_q4 + 8u) < batch)
                    mma_m16n8k64_mxf4_ue8m0<0u, 0u, 1u>(d0[ns0+1u], d1[ns0+1u], d2[ns0+1u], d3[ns0+1u], a0_0, a1_0, a2_0, a3_0, b0_b, b1_b, sfa_cur, sfb4_lo);

                m5_ldmatrix_x4(b0_a, b1_a, b0_b, b1_b, &smem.x[stage].q_hi[ns0 * 8u + ldm_tok_off][8u + ldm_col_off]);
                mma_m16n8k64_mxf4_ue8m0<2u, 2u, 0u>(d0[ns0+0u], d1[ns0+0u], d2[ns0+0u], d3[ns0+0u], a0_1, a1_1, a2_1, a3_1, b0_a, b1_a, sfa_cur, sfb4_hi);
                if ((tok_q4 + 8u) < batch)
                    mma_m16n8k64_mxf4_ue8m0<2u, 2u, 1u>(d0[ns0+1u], d1[ns0+1u], d2[ns0+1u], d3[ns0+1u], a0_1, a1_1, a2_1, a3_1, b0_b, b1_b, sfa_cur, sfb4_hi);

                m5_ldmatrix_x4(b0_a, b1_a, b0_b, b1_b, &smem.x[stage].q_lo[ns0 * 8u + ldm_tok_off][8u + ldm_col_off]);
                mma_m16n8k64_mxf4_ue8m0<2u, 2u, 0u>(d0[ns0+0u], d1[ns0+0u], d2[ns0+0u], d3[ns0+0u], a0_1, a1_1, a2_1, a3_1, b0_a, b1_a, sfa_cur, sfb4_lo);
                if ((tok_q4 + 8u) < batch)
                    mma_m16n8k64_mxf4_ue8m0<2u, 2u, 1u>(d0[ns0+1u], d1[ns0+1u], d2[ns0+1u], d3[ns0+1u], a0_1, a1_1, a2_1, a3_1, b0_b, b1_b, sfa_cur, sfb4_lo);

                if ((tok_q4 + 16u) < batch) {
                    m5_ldmatrix_x4(b0_a, b1_a, b0_b, b1_b, &smem.x[stage].q_hi[(ns0 + 2u) * 8u + ldm_tok_off][ldm_col_off]);
                    mma_m16n8k64_mxf4_ue8m0<0u, 0u, 2u>(d0[ns0+2u], d1[ns0+2u], d2[ns0+2u], d3[ns0+2u], a0_0, a1_0, a2_0, a3_0, b0_a, b1_a, sfa_cur, sfb4_hi);
                    if ((tok_q4 + 24u) < batch)
                        mma_m16n8k64_mxf4_ue8m0<0u, 0u, 3u>(d0[ns0+3u], d1[ns0+3u], d2[ns0+3u], d3[ns0+3u], a0_0, a1_0, a2_0, a3_0, b0_b, b1_b, sfa_cur, sfb4_hi);

                    m5_ldmatrix_x4(b0_a, b1_a, b0_b, b1_b, &smem.x[stage].q_lo[(ns0 + 2u) * 8u + ldm_tok_off][ldm_col_off]);
                    mma_m16n8k64_mxf4_ue8m0<0u, 0u, 2u>(d0[ns0+2u], d1[ns0+2u], d2[ns0+2u], d3[ns0+2u], a0_0, a1_0, a2_0, a3_0, b0_a, b1_a, sfa_cur, sfb4_lo);
                    if ((tok_q4 + 24u) < batch)
                        mma_m16n8k64_mxf4_ue8m0<0u, 0u, 3u>(d0[ns0+3u], d1[ns0+3u], d2[ns0+3u], d3[ns0+3u], a0_0, a1_0, a2_0, a3_0, b0_b, b1_b, sfa_cur, sfb4_lo);

                    m5_ldmatrix_x4(b0_a, b1_a, b0_b, b1_b, &smem.x[stage].q_hi[(ns0 + 2u) * 8u + ldm_tok_off][8u + ldm_col_off]);
                    mma_m16n8k64_mxf4_ue8m0<2u, 2u, 2u>(d0[ns0+2u], d1[ns0+2u], d2[ns0+2u], d3[ns0+2u], a0_1, a1_1, a2_1, a3_1, b0_a, b1_a, sfa_cur, sfb4_hi);
                    if ((tok_q4 + 24u) < batch)
                        mma_m16n8k64_mxf4_ue8m0<2u, 2u, 3u>(d0[ns0+3u], d1[ns0+3u], d2[ns0+3u], d3[ns0+3u], a0_1, a1_1, a2_1, a3_1, b0_b, b1_b, sfa_cur, sfb4_hi);

                    m5_ldmatrix_x4(b0_a, b1_a, b0_b, b1_b, &smem.x[stage].q_lo[(ns0 + 2u) * 8u + ldm_tok_off][8u + ldm_col_off]);
                    mma_m16n8k64_mxf4_ue8m0<2u, 2u, 2u>(d0[ns0+2u], d1[ns0+2u], d2[ns0+2u], d3[ns0+2u], a0_1, a1_1, a2_1, a3_1, b0_a, b1_a, sfa_cur, sfb4_lo);
                    if ((tok_q4 + 24u) < batch)
                        mma_m16n8k64_mxf4_ue8m0<2u, 2u, 3u>(d0[ns0+3u], d1[ns0+3u], d2[ns0+3u], d3[ns0+3u], a0_1, a1_1, a2_1, a3_1, b0_b, b1_b, sfa_cur, sfb4_lo);
                }
            }
        }

        if (nk0 < latent_dim) cp_async_wait_all();
        __syncthreads();
    }

    const float inv_clamp = (clamp_val > 0.0f) ? fast_rcp_f32(clamp_val) : 0.0f;
    #pragma unroll
    for (uint32_t ns = 0u; ns < 8u; ++ns) {
        if (ns * 8u >= batch) break;
        const uint32_t ta = ns * 8u + tid4 * 2u;
        const uint32_t tb = ta + 1u;
        if (ta < batch) {
            const float rw = s_w[ta];
            const float x0 = __bfloat162float(__float2bfloat16_rn(d0[ns]));
            const float a0 = __bfloat162float(__float2bfloat16_rn(m5_fast_clamped_relu2(x0, clamp_val, inv_clamp)));
            smem.out_bf16[ta][lr0] = __float2bfloat16_rn(a0 * rw);
            const float x2 = __bfloat162float(__float2bfloat16_rn(d2[ns]));
            const float a2 = __bfloat162float(__float2bfloat16_rn(m5_fast_clamped_relu2(x2, clamp_val, inv_clamp)));
            smem.out_bf16[ta][lr1] = __float2bfloat16_rn(a2 * rw);
        }
        if (tb < batch) {
            const float rw = s_w[tb];
            const float x1 = __bfloat162float(__float2bfloat16_rn(d1[ns]));
            const float a1 = __bfloat162float(__float2bfloat16_rn(m5_fast_clamped_relu2(x1, clamp_val, inv_clamp)));
            smem.out_bf16[tb][lr0] = __float2bfloat16_rn(a1 * rw);
            const float x3 = __bfloat162float(__float2bfloat16_rn(d3[ns]));
            const float a3 = __bfloat162float(__float2bfloat16_rn(m5_fast_clamped_relu2(x3, clamp_val, inv_clamp)));
            smem.out_bf16[tb][lr1] = __float2bfloat16_rn(a3 * rw);
        }
    }
    __syncthreads();

    /* Fused in-register 1-term MXFP4 quant of non-negative post-Clamped-ReLU2 64x128 tile
     * (1 thread = 1 block-32 -> single coalesced STG.128, 2.06x smaller mid_scratch DRAM footprint!). */
    const uint32_t q_tok = tid >> 2;
    const uint32_t q_b4  = tid & 3u;
    uint4   q_hi  = make_uint4(0u, 0u, 0u, 0u);
    uint8_t sf_hi = 0u;
    if (q_tok < batch) {
        const uint4* src_u4 = reinterpret_cast<const uint4*>(&smem.out_bf16[q_tok][q_b4 * 32u]);
        const uint4  u0     = src_u4[0];
        const uint4  u1     = src_u4[1];
        const uint4  u2     = src_u4[2];
        const uint4  u3     = src_u4[3];
        const uint32_t m01  = m5_bf16x2_max(m5_bf16x2_max(u0.x, u0.y), m5_bf16x2_max(u0.z, u0.w));
        const uint32_t m23  = m5_bf16x2_max(m5_bf16x2_max(u1.x, u1.y), m5_bf16x2_max(u1.z, u1.w));
        const uint32_t m45  = m5_bf16x2_max(m5_bf16x2_max(u2.x, u2.y), m5_bf16x2_max(u2.z, u2.w));
        const uint32_t m67  = m5_bf16x2_max(m5_bf16x2_max(u3.x, u3.y), m5_bf16x2_max(u3.z, u3.w));
        const uint32_t mall = m5_bf16x2_max(m5_bf16x2_max(m01, m23), m5_bf16x2_max(m45, m67));
        const float    bmax = fmaxf(bf16x2_lo_f32(mall), bf16x2_hi_f32(mall));
        if (bmax > 0.0f) {
            float sc_hi, inv_hi;
            sf_hi = m5_amax_to_ue8m0_div6(bmax, sc_hi, inv_hi);
            auto pack8 = [&](const uint4& u) -> uint32_t {
                const uint32_t b0 = (uint32_t)(uint8_t)__nv_cvt_float2_to_fp4x2(
                    make_float2(bf16x2_lo_f32(u.x) * inv_hi, bf16x2_hi_f32(u.x) * inv_hi), __NV_E2M1, cudaRoundNearest);
                const uint32_t b1 = (uint32_t)(uint8_t)__nv_cvt_float2_to_fp4x2(
                    make_float2(bf16x2_lo_f32(u.y) * inv_hi, bf16x2_hi_f32(u.y) * inv_hi), __NV_E2M1, cudaRoundNearest);
                const uint32_t b2 = (uint32_t)(uint8_t)__nv_cvt_float2_to_fp4x2(
                    make_float2(bf16x2_lo_f32(u.z) * inv_hi, bf16x2_hi_f32(u.z) * inv_hi), __NV_E2M1, cudaRoundNearest);
                const uint32_t b3 = (uint32_t)(uint8_t)__nv_cvt_float2_to_fp4x2(
                    make_float2(bf16x2_lo_f32(u.w) * inv_hi, bf16x2_hi_f32(u.w) * inv_hi), __NV_E2M1, cudaRoundNearest);
                return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            };
            q_hi = make_uint4(pack8(u0), pack8(u1), pack8(u2), pack8(u3));
        }
    }
    const uint32_t hi_u = (uint32_t)sf_hi;
    const uint32_t h01  = hi_u | (__shfl_xor_sync(0xffffffffu, hi_u, 1) << 8);
    const uint32_t h03  = h01  | (__shfl_xor_sync(0xffffffffu, h01,  2) << 16);
    if (q_tok < batch) {
        uint8_t* row_dst = mid_2t_bytes + (size_t)(tok_start + q_tok) * mid_row_stride;
        *(uint4*)(row_dst + (size_t)blockIdx.x * 64u + (size_t)q_b4 * 16u) = q_hi;
        if (q_b4 == 0u) {
            *(uint32_t*)(row_dst + (inter_dim >> 1) + (size_t)blockIdx.x * 4u) = h03;
        }
    }
}

/* Stage 2 (Native MXFP4 OMMA.SF.16864): Down-Proj reading 1-term MXFP4 post-ReLU2 mid_scratch
 * + Guaranteed Last-Reader L2 Discard + Coalesced Warp-Wide Contiguous FP32 atomicAdd into acc_scratch[T, latent_dim]. */
__global__ void __launch_bounds__(256, 2) k_m5_moe_mxfp4_down_2term(
    const uint8_t* __restrict__ mid_1t_bytes,
    const uint8_t* __restrict__ down_data,
    const uint8_t* __restrict__ down_scale,
    M5MoeTileMeta* __restrict__ d_tiles,
    const uint32_t* __restrict__ d_num_tiles,
    const int32_t* __restrict__ d_sorted_tok,
    float* __restrict__ acc_scratch,
    uint32_t latent_dim,
    uint32_t inter_dim,
    uint32_t mid_row_stride)
{
    const uint32_t num_tiles = d_num_tiles[0];
    if (blockIdx.y >= num_tiles) return;
    /* Reverse tile order so down-proj consumes the tail ~24 MiB of mid_1t_bytes while still hot in L2! */
    const uint32_t tile_id = num_tiles - 1u - blockIdx.y;

    const M5MoeTileMeta tm   = d_tiles[tile_id];
    const uint32_t e         = (uint32_t)tm.expert & 0x7fffu;
    const bool     evict_w   = (tile_id == 0u) || (((uint32_t)d_tiles[tile_id - 1u].expert & 0x7fffu) != e);
    const uint32_t batch     = tm.tok_cnt;
    const uint32_t tok_start = tm.tok_start;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gid  = lane >> 2;
    const uint32_t tid4 = lane & 3u;

    const uint32_t row_base = blockIdx.x * 128u;
    const uint32_t lr0 = warp * 16u + gid;
    const uint32_t lr1 = lr0 + 8u;
    const uint32_t r0  = row_base + lr0;
    const uint32_t r1  = row_base + lr1;
    const bool     v0  = (r0 < latent_dim);
    const bool     v1  = (r1 < latent_dim);

    const size_t row_bytes = (size_t)(inter_dim >> 1);
    const size_t scale_j   = (size_t)(inter_dim >> 5);
    const uint8_t* w_e  = down_data  + (size_t)e * latent_dim * row_bytes;
    const uint8_t* w_sb = down_scale + (size_t)e * latent_dim * scale_j;

    __shared__ uint32_t s_toks[64];
    __shared__ uint32_t s_is_last;
    __shared__ union {
        struct {
            alignas(16) uint32_t q_hi[64][20];
            alignas(16) uint32_t sf[64];
        } x[2];
        alignas(16) __nv_bfloat16 out_bf16[64][136];
    } smem;

    if (tid < 64u) {
        s_toks[tid] = (tid < batch) ? (uint32_t)d_sorted_tok[tok_start + tid] : 0u;
    }
    __syncthreads();

    float d0[8], d1[8], d2[8], d3[8];
    #pragma unroll
    for (int ns = 0; ns < 8; ++ns) { d0[ns] = 0.0f; d1[ns] = 0.0f; d2[ns] = 0.0f; d3[ns] = 0.0f; }

    const uint32_t r_sf        = (tid4 & 1u) ? r1 : r0;
    const bool     v_sf        = (tid4 < 2u) && (r_sf < latent_dim);
    const uint32_t ldm_tok_off = ((lane >> 4) * 8u) + (lane & 7u);
    const uint32_t ldm_col_off = ((lane >> 3) & 1u) * 4u;
    const uint32_t x_tloc      = tid >> 2;       /* 0..63 (all 64 tokens in parallel!) */
    const uint32_t x_c16       = tid & 3u;       /* 0..3 (4 x 16B = 64B = 128 E2M1) */
    const uint32_t x_c4_col    = x_c16 * 4u;

    const size_t   m_off  = (size_t)(tok_start + ((x_tloc < batch) ? x_tloc : 0u)) * mid_row_stride + (size_t)x_c16 * 16u;
    const size_t   sf_off = (tid < 64u)
        ? ((size_t)(tok_start + ((tid < batch) ? tid : 0u)) * mid_row_stride + (inter_dim >> 1))
        : 0u;
    const uint64_t w_pol = m5_l2_policy_for_tile(evict_w);

    auto ld_w_u4 = [&](const void* p) __attribute__((always_inline)) -> uint4 {
        return m5_ld_pol_u4(p, w_pol);
    };

    if ((x_tloc & ~15u) < batch) {
        cp_async_ca_16(&smem.x[0].q_hi[x_tloc][x_c4_col],
                       (x_tloc < batch) ? (mid_1t_bytes + m_off) : mid_1t_bytes, (x_tloc < batch) ? 16 : 0);
    }
    if (tid < 64u && (tid & ~15u) < batch) {
        m5_cp_async_ca_4(&smem.x[0].sf[tid],
                         (tid < batch) ? (mid_1t_bytes + sf_off) : mid_1t_bytes, (tid < batch) ? 4 : 0);
    }
    cp_async_commit();

    uint4 w0_0 = v0 ? ld_w_u4(w_e + (size_t)r0 * row_bytes + tid4 * 16u) : make_uint4(0u, 0u, 0u, 0u);
    uint4 w1_0 = v1 ? ld_w_u4(w_e + (size_t)r1 * row_bytes + tid4 * 16u) : make_uint4(0u, 0u, 0u, 0u);
    uint32_t sfa_0 = v_sf ? m5_ld_pol_u32(w_sb + (size_t)r_sf * scale_j, w_pol) : 0u;
    uint4 w0_1 = (128u < inter_dim && v0) ? ld_w_u4(w_e + (size_t)r0 * row_bytes + 64u + tid4 * 16u) : make_uint4(0u, 0u, 0u, 0u);
    uint4 w1_1 = (128u < inter_dim && v1) ? ld_w_u4(w_e + (size_t)r1 * row_bytes + 64u + tid4 * 16u) : make_uint4(0u, 0u, 0u, 0u);
    uint32_t sfa_1 = (128u < inter_dim && v_sf) ? m5_ld_pol_u32(w_sb + (size_t)r_sf * scale_j + 4u, w_pol) : 0u;
    cp_async_wait_all();
    __syncthreads();

    for (uint32_t k0 = 0u; k0 < inter_dim; k0 += 128u) {
        const uint32_t stage = (k0 >> 7) & 1u;
        const uint32_t next  = stage ^ 1u;
        const uint32_t nk0   = k0 + 128u;
        const uint32_t nk2   = k0 + 256u;

        if (nk0 < inter_dim) {
            if ((x_tloc & ~15u) < batch) {
                cp_async_ca_16(&smem.x[next].q_hi[x_tloc][x_c4_col],
                               (x_tloc < batch) ? (mid_1t_bytes + m_off + (nk0 >> 1)) : mid_1t_bytes, (x_tloc < batch) ? 16 : 0);
            }
            if (tid < 64u && (tid & ~15u) < batch) {
                m5_cp_async_ca_4(&smem.x[next].sf[tid],
                                 (tid < batch) ? (mid_1t_bytes + sf_off + (nk0 >> 5)) : mid_1t_bytes, (tid < batch) ? 4 : 0);
            }
            cp_async_commit();
        }

        uint32_t a0_0, a2_0, a0_1, a2_1;
        uint32_t a1_0, a3_0, a1_1, a3_1;
        m5_moe_transpose_w_k128(w0_0, tid4, a0_0, a2_0, a0_1, a2_1);
        m5_moe_transpose_w_k128(w1_0, tid4, a1_0, a3_0, a1_1, a3_1);
        const uint32_t sfa_cur = sfa_0;

        w0_0  = w0_1;
        w1_0  = w1_1;
        sfa_0 = sfa_1;
        if (nk2 < inter_dim) {
            const size_t nkb = nk2 >> 1;
            w0_1  = v0   ? ld_w_u4(w_e + (size_t)r0 * row_bytes + nkb + tid4 * 16u) : make_uint4(0u, 0u, 0u, 0u);
            w1_1  = v1   ? ld_w_u4(w_e + (size_t)r1 * row_bytes + nkb + tid4 * 16u) : make_uint4(0u, 0u, 0u, 0u);
            sfa_1 = v_sf ? m5_ld_pol_u32(w_sb + (size_t)r_sf * scale_j + (nk2 >> 5), w_pol) : 0u;
        }

        #pragma unroll
        for (int q4 = 0; q4 < 2; ++q4) {
            const uint32_t tok_q4 = (uint32_t)q4 * 32u;
            if (tok_q4 < batch) {
                const uint32_t ns0      = (uint32_t)q4 * 4u;
                const bool     sf_valid = (tid4 < 2u || (tok_q4 + 16u) < batch);
                const uint32_t sfb4_hi  = sf_valid ? smem.x[stage].sf[(ns0 + tid4) * 8u + gid] : 0u;

                uint32_t b0_a, b1_a, b0_b, b1_b, nb0_a, nb1_a, nb0_b, nb1_b;
                m5_ldmatrix_x4(b0_a, b1_a, b0_b, b1_b, &smem.x[stage].q_hi[ns0 * 8u + ldm_tok_off][ldm_col_off]);
                m5_ldmatrix_x4(nb0_a, nb1_a, nb0_b, nb1_b, &smem.x[stage].q_hi[ns0 * 8u + ldm_tok_off][8u + ldm_col_off]);
                mma_m16n8k64_mxf4_ue8m0<0u, 0u, 0u>(d0[ns0+0u], d1[ns0+0u], d2[ns0+0u], d3[ns0+0u], a0_0, a1_0, a2_0, a3_0, b0_a, b1_a, sfa_cur, sfb4_hi);
                if ((tok_q4 + 8u) < batch)
                    mma_m16n8k64_mxf4_ue8m0<0u, 0u, 1u>(d0[ns0+1u], d1[ns0+1u], d2[ns0+1u], d3[ns0+1u], a0_0, a1_0, a2_0, a3_0, b0_b, b1_b, sfa_cur, sfb4_hi);
                mma_m16n8k64_mxf4_ue8m0<2u, 2u, 0u>(d0[ns0+0u], d1[ns0+0u], d2[ns0+0u], d3[ns0+0u], a0_1, a1_1, a2_1, a3_1, nb0_a, nb1_a, sfa_cur, sfb4_hi);
                if ((tok_q4 + 8u) < batch)
                    mma_m16n8k64_mxf4_ue8m0<2u, 2u, 1u>(d0[ns0+1u], d1[ns0+1u], d2[ns0+1u], d3[ns0+1u], a0_1, a1_1, a2_1, a3_1, nb0_b, nb1_b, sfa_cur, sfb4_hi);

                if ((tok_q4 + 16u) < batch) {
                    m5_ldmatrix_x4(b0_a, b1_a, b0_b, b1_b, &smem.x[stage].q_hi[(ns0 + 2u) * 8u + ldm_tok_off][ldm_col_off]);
                    m5_ldmatrix_x4(nb0_a, nb1_a, nb0_b, nb1_b, &smem.x[stage].q_hi[(ns0 + 2u) * 8u + ldm_tok_off][8u + ldm_col_off]);
                    mma_m16n8k64_mxf4_ue8m0<0u, 0u, 2u>(d0[ns0+2u], d1[ns0+2u], d2[ns0+2u], d3[ns0+2u], a0_0, a1_0, a2_0, a3_0, b0_a, b1_a, sfa_cur, sfb4_hi);
                    if ((tok_q4 + 24u) < batch)
                        mma_m16n8k64_mxf4_ue8m0<0u, 0u, 3u>(d0[ns0+3u], d1[ns0+3u], d2[ns0+3u], d3[ns0+3u], a0_0, a1_0, a2_0, a3_0, b0_b, b1_b, sfa_cur, sfb4_hi);
                    mma_m16n8k64_mxf4_ue8m0<2u, 2u, 2u>(d0[ns0+2u], d1[ns0+2u], d2[ns0+2u], d3[ns0+2u], a0_1, a1_1, a2_1, a3_1, nb0_a, nb1_a, sfa_cur, sfb4_hi);
                    if ((tok_q4 + 24u) < batch)
                        mma_m16n8k64_mxf4_ue8m0<2u, 2u, 3u>(d0[ns0+3u], d1[ns0+3u], d2[ns0+3u], d3[ns0+3u], a0_1, a1_1, a2_1, a3_1, nb0_b, nb1_b, sfa_cur, sfb4_hi);
                }
            }
        }

        if (nk0 < inter_dim) cp_async_wait_all();
        __syncthreads();
    }

    /* Guaranteed last-reader L2 discard of dead mid_1t_bytes rows for this tile (0 dirty DRAM writeback!). */
    if (tid == 0u) {
        const uint32_t prev = m5_atom_global_acq_rel_add_u32(&d_tiles[tile_id].done_cnt, 1u);
        s_is_last = (prev == (gridDim.x - 1u)) ? 1u : 0u;
    }
    __syncthreads();
    if (s_is_last && ((((uintptr_t)mid_1t_bytes) & 127u) == 0u)) {
        const uint32_t lines_per_row = mid_row_stride >> 7;
        const uint32_t total_lines   = batch * lines_per_row;
        const uint8_t* base = mid_1t_bytes + (size_t)tok_start * mid_row_stride;
        for (uint32_t li = tid; li < total_lines; li += 256u) {
            l2_discard_128b(base + (size_t)li * 128u);
        }
    }

    /* Stage BF16-rounded partials into SMEM then run coalesced warp-wide contiguous FP32 atomicAdd! */
    #pragma unroll
    for (uint32_t ns = 0u; ns < 8u; ++ns) {
        if (ns * 8u >= batch) break;
        const uint32_t ta = ns * 8u + tid4 * 2u;
        const uint32_t tb = ta + 1u;
        if (ta < batch) {
            smem.out_bf16[ta][lr0] = __float2bfloat16_rn(d0[ns]);
            smem.out_bf16[ta][lr1] = __float2bfloat16_rn(d2[ns]);
        }
        if (tb < batch) {
            smem.out_bf16[tb][lr0] = __float2bfloat16_rn(d1[ns]);
            smem.out_bf16[tb][lr1] = __float2bfloat16_rn(d3[ns]);
        }
    }
    __syncthreads();

    const bool can_v4 = ((((uintptr_t)acc_scratch) & 15u) == 0u) && (row_base + 128u <= latent_dim);
    for (uint32_t tok = warp; tok < batch; tok += 8u) {
        float* dst = acc_scratch + (size_t)s_toks[tok] * latent_dim + row_base;
        if (can_v4) {
            const uint32_t col = lane * 4u;
            const uint2 v = *reinterpret_cast<const uint2*>(&smem.out_bf16[tok][col]);
            m5_red_add_f32x4(dst + col,
                             bf16x2_lo_f32(v.x), bf16x2_hi_f32(v.x),
                             bf16x2_lo_f32(v.y), bf16x2_hi_f32(v.y));
        } else {
            #pragma unroll
            for (uint32_t c = 0u; c < 128u; c += 32u) {
                const uint32_t col = c + lane;
                if (row_base + col < latent_dim) {
                    atomicAdd(dst + col, __bfloat162float(smem.out_bf16[tok][col]));
                }
            }
        }
    }
}

/* Zero-bank-conflict uint4 SMEM swizzle for 64B (4 uint4) rows under ldmatrix.x4. */
__device__ __forceinline__ uint32_t m5_swiz_mxf4_c4(uint32_t row, uint32_t c4) {
    return c4 ^ ((row >> 1) & 3u);
}

/* Stage 1 Large-T (BM=128, BN=128, 8 warps x 16 rows/warp, 256 threads, 35 KiB SMEM -> 2 CTAs/SM):
 * Reads each active expert's MXFP4 weights ONCE per 128 tokens (halving weight DRAM traffic at
 * T=4096 where average tokens/expert = 80 > 64) while keeping BN=128 (same grid_x as BM=64 so
 * x_q_2t/mid_1t reads do NOT double and all 8 warps remain active for every token count!). */
__global__ void __launch_bounds__(256, 2) k_m5_moe_mxfp4_up_2term_bm128(
    const uint8_t* __restrict__ x_q_2t,
    const uint8_t* __restrict__ x_sf_2t,
    const uint8_t* __restrict__ up_data,
    const uint8_t* __restrict__ up_scale,
    const M5MoeTileMeta* __restrict__ d_tiles,
    const uint32_t* __restrict__ d_num_tiles,
    const int32_t* __restrict__ d_sorted_tok,
    const float* __restrict__ d_sorted_w,
    uint8_t* __restrict__ mid_1t_bytes,
    uint32_t latent_dim,
    uint32_t inter_dim,
    uint32_t mid_row_stride,
    uint32_t P_total,
    float clamp_val)
{
    const uint32_t tile_id = blockIdx.y;
    if (tile_id >= d_num_tiles[0]) return;

    const M5MoeTileMeta tm   = d_tiles[tile_id];
    const uint32_t e         = (uint32_t)tm.expert & 0x7fffu;
    const bool     evict_w   = (((uint32_t)tm.expert & 0x8000u) != 0u);
    const uint32_t batch     = tm.tok_cnt; /* 1..128 */
    const uint32_t tok_start = tm.tok_start;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gid  = lane >> 2;
    const uint32_t tid4 = lane & 3u;

    const uint32_t row_base = blockIdx.x * 128u;
    const uint32_t lr0      = warp * 16u + gid;
    const uint32_t lr1      = lr0 + 8u;
    const uint32_t r0       = row_base + lr0;
    const uint32_t r1       = row_base + lr1;
    const bool     v0       = (r0 < inter_dim);
    const bool     v1       = (r1 < inter_dim);

    const size_t row_bytes   = (size_t)(latent_dim >> 1);
    const size_t scale_j     = (size_t)(latent_dim >> 5);
    const size_t x_sf_stride = (size_t)(latent_dim >> 4);
    const uint8_t* w_e       = up_data  + (size_t)e * inter_dim * row_bytes;
    const uint8_t* w_sb      = up_scale + (size_t)e * inter_dim * scale_j;

    __shared__ uint32_t s_toks[128];
    __shared__ float    s_w[128];
    __shared__ uint32_t s_wsb_flat[1024]; /* 4,096 B: coalesced SMEM-staged up_scale (latent_dim <= 1024, fits 2 CTAs/SM!) */
    __shared__ union {
        struct {
            alignas(16) uint4    q_hi[128][4]; /*  8,192 B (XOR-swizzled) */
            alignas(16) uint4    q_lo[128][4]; /*  8,192 B (XOR-swizzled) */
            alignas(16) uint32_t sf[128][2];   /*  1,024 B */
        } x[2];                                /* 34,816 B */
        alignas(16) __nv_bfloat16 out_bf16[128][136]; /* 34,816 B (padded +8, zero extra SMEM!) */
    } smem;

    const uint64_t w_pol = m5_l2_policy_for_tile(evict_w);

    if (tid < 128u) {
        if (tid < batch) {
            s_toks[tid] = (uint32_t)d_sorted_tok[tok_start + tid];
            s_w[tid]    = d_sorted_w[tok_start + tid];
        } else {
            s_toks[tid] = 0u;
            s_w[tid]    = 0.0f;
        }
    }

    const uint32_t k_u32 = latent_dim >> 7;
    if (scale_j == 24u && (row_base + 128u <= inter_dim) && ((((uintptr_t)w_sb) & 31u) == 0u)) {
        /* 1-shot contiguous 3-warp 256-bit load of all 3,072 B (128 rows x 24 B) of up_scale! */
        if (tid < 96u) {
            uint4 lo, hi;
            m5_ld_pol_256b(w_sb + (size_t)row_base * 24u + (size_t)tid * 32u, w_pol, lo, hi);
            uint4* dst = reinterpret_cast<uint4*>(s_wsb_flat) + tid * 2u;
            dst[0] = lo;
            dst[1] = hi;
        }
    } else {
        const bool     w_al4 = ((((uintptr_t)w_sb) & 3u) == 0u);
        const uint32_t n_u32 = 128u * k_u32;
        for (uint32_t idx = tid; idx < n_u32; idx += 256u) {
            const uint32_t rr    = idx / k_u32;
            const uint32_t cc    = idx - rr * k_u32;
            const uint32_t g_row = row_base + rr;
            uint32_t v = 0u;
            if (g_row < inter_dim) {
                const uint8_t* p = w_sb + (size_t)g_row * scale_j + (size_t)cc * 4u;
                if (w_al4) {
                    v = m5_ld_pol_u32(p, w_pol);
                } else {
                    v = (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
                }
            }
            s_wsb_flat[idx] = v;
        }
    }
    __syncthreads();

    float d0[16], d1[16], d2[16], d3[16];
    #pragma unroll
    for (int ns = 0; ns < 16; ++ns) { d0[ns] = 0.0f; d1[ns] = 0.0f; d2[ns] = 0.0f; d3[ns] = 0.0f; }

    const uint32_t lr_sf       = (tid4 & 1u) ? lr1 : lr0;
    const bool     v_sf        = (tid4 < 2u) && ((row_base + lr_sf) < inter_dim);
    const uint32_t ldm_tok_off = ((lane >> 4) * 8u) + (lane & 7u);
    const uint32_t ldm_c4_b    = (lane >> 3) & 1u;

    auto issue_x = [&](uint32_t s, uint32_t k0) {
        const uint32_t x_tloc  = tid >> 3;
        const uint32_t x_c16   = tid & 7u;
        const bool     x_is_lo = (x_c16 >= 4u);
        const uint32_t x_c4    = x_c16 & 3u;
        #pragma unroll
        for (uint32_t i = 0u; i < 4u; ++i) {
            const uint32_t tl = x_tloc + i * 32u;
            if ((tl & ~15u) < batch) {
                const uint32_t sw = m5_swiz_mxf4_c4(tl, x_c4);
                void* dst = x_is_lo ? (void*)&smem.x[s].q_lo[tl][sw] : (void*)&smem.x[s].q_hi[tl][sw];
                const size_t q_off = (size_t)s_toks[tl] * latent_dim + (size_t)x_c16 * 16u + k0;
                cp_async_ca_16(dst, (tl < batch) ? (x_q_2t + q_off) : x_q_2t, (tl < batch) ? 16 : 0);
            }
        }
        if (tid < 128u && (tid & ~15u) < batch) {
            const size_t sf_off = (size_t)s_toks[tid] * x_sf_stride + (k0 >> 4);
            cp_async_ca_8(&smem.x[s].sf[tid][0],
                          (tid < batch) ? (x_sf_2t + sf_off) : x_sf_2t, (tid < batch) ? 8 : 0);
        }
        cp_async_commit();
    };

    auto run_mma = [&](uint32_t stage,
                       uint32_t a0_0, uint32_t a1_0, uint32_t a2_0, uint32_t a3_0,
                       uint32_t a0_1, uint32_t a1_1, uint32_t a2_1, uint32_t a3_1,
                       uint32_t sfa_cur) __attribute__((always_inline)) {
        #pragma unroll
        for (int q4 = 0; q4 < 4; ++q4) {
            const uint32_t tok_q4 = (uint32_t)q4 * 32u;
            if (tok_q4 < batch) {
                const uint32_t ns0      = (uint32_t)q4 * 4u;
                const bool     sf_valid = (tid4 < 2u || (tok_q4 + 16u) < batch);
                const uint32_t sf_idx   = tok_q4 + tid4 * 8u + gid;
                const uint32_t sfb4_hi  = sf_valid ? smem.x[stage].sf[sf_idx][0] : 0u;
                const uint32_t sfb4_lo  = sf_valid ? smem.x[stage].sf[sf_idx][1] : 0u;

                const uint32_t r_a = tok_q4 + ldm_tok_off;
                uint32_t b0_a, b1_a, b0_b, b1_b, nb0_a, nb1_a, nb0_b, nb1_b;
                m5_ldmatrix_x4(b0_a, b1_a, b0_b, b1_b, &smem.x[stage].q_hi[r_a][m5_swiz_mxf4_c4(r_a, ldm_c4_b)]);
                m5_ldmatrix_x4(nb0_a, nb1_a, nb0_b, nb1_b, &smem.x[stage].q_lo[r_a][m5_swiz_mxf4_c4(r_a, ldm_c4_b)]);
                mma_m16n8k64_mxf4_ue8m0<0u, 0u, 0u>(d0[ns0+0u], d1[ns0+0u], d2[ns0+0u], d3[ns0+0u], a0_0, a1_0, a2_0, a3_0, b0_a, b1_a, sfa_cur, sfb4_hi);
                if ((tok_q4 + 8u) < batch)
                    mma_m16n8k64_mxf4_ue8m0<0u, 0u, 1u>(d0[ns0+1u], d1[ns0+1u], d2[ns0+1u], d3[ns0+1u], a0_0, a1_0, a2_0, a3_0, b0_b, b1_b, sfa_cur, sfb4_hi);

                m5_ldmatrix_x4(b0_a, b1_a, b0_b, b1_b, &smem.x[stage].q_hi[r_a][m5_swiz_mxf4_c4(r_a, 2u + ldm_c4_b)]);
                mma_m16n8k64_mxf4_ue8m0<0u, 0u, 0u>(d0[ns0+0u], d1[ns0+0u], d2[ns0+0u], d3[ns0+0u], a0_0, a1_0, a2_0, a3_0, nb0_a, nb1_a, sfa_cur, sfb4_lo);
                if ((tok_q4 + 8u) < batch)
                    mma_m16n8k64_mxf4_ue8m0<0u, 0u, 1u>(d0[ns0+1u], d1[ns0+1u], d2[ns0+1u], d3[ns0+1u], a0_0, a1_0, a2_0, a3_0, nb0_b, nb1_b, sfa_cur, sfb4_lo);

                m5_ldmatrix_x4(nb0_a, nb1_a, nb0_b, nb1_b, &smem.x[stage].q_lo[r_a][m5_swiz_mxf4_c4(r_a, 2u + ldm_c4_b)]);
                mma_m16n8k64_mxf4_ue8m0<2u, 2u, 0u>(d0[ns0+0u], d1[ns0+0u], d2[ns0+0u], d3[ns0+0u], a0_1, a1_1, a2_1, a3_1, b0_a, b1_a, sfa_cur, sfb4_hi);
                if ((tok_q4 + 8u) < batch)
                    mma_m16n8k64_mxf4_ue8m0<2u, 2u, 1u>(d0[ns0+1u], d1[ns0+1u], d2[ns0+1u], d3[ns0+1u], a0_1, a1_1, a2_1, a3_1, b0_b, b1_b, sfa_cur, sfb4_hi);

                mma_m16n8k64_mxf4_ue8m0<2u, 2u, 0u>(d0[ns0+0u], d1[ns0+0u], d2[ns0+0u], d3[ns0+0u], a0_1, a1_1, a2_1, a3_1, nb0_a, nb1_a, sfa_cur, sfb4_lo);
                if ((tok_q4 + 8u) < batch)
                    mma_m16n8k64_mxf4_ue8m0<2u, 2u, 1u>(d0[ns0+1u], d1[ns0+1u], d2[ns0+1u], d3[ns0+1u], a0_1, a1_1, a2_1, a3_1, nb0_b, nb1_b, sfa_cur, sfb4_lo);

                if ((tok_q4 + 16u) < batch) {
                    const uint32_t r_b = tok_q4 + 16u + ldm_tok_off;
                    m5_ldmatrix_x4(b0_a, b1_a, b0_b, b1_b, &smem.x[stage].q_hi[r_b][m5_swiz_mxf4_c4(r_b, ldm_c4_b)]);
                    m5_ldmatrix_x4(nb0_a, nb1_a, nb0_b, nb1_b, &smem.x[stage].q_lo[r_b][m5_swiz_mxf4_c4(r_b, ldm_c4_b)]);
                    mma_m16n8k64_mxf4_ue8m0<0u, 0u, 2u>(d0[ns0+2u], d1[ns0+2u], d2[ns0+2u], d3[ns0+2u], a0_0, a1_0, a2_0, a3_0, b0_a, b1_a, sfa_cur, sfb4_hi);
                    if ((tok_q4 + 24u) < batch)
                        mma_m16n8k64_mxf4_ue8m0<0u, 0u, 3u>(d0[ns0+3u], d1[ns0+3u], d2[ns0+3u], d3[ns0+3u], a0_0, a1_0, a2_0, a3_0, b0_b, b1_b, sfa_cur, sfb4_hi);

                    m5_ldmatrix_x4(b0_a, b1_a, b0_b, b1_b, &smem.x[stage].q_hi[r_b][m5_swiz_mxf4_c4(r_b, 2u + ldm_c4_b)]);
                    mma_m16n8k64_mxf4_ue8m0<0u, 0u, 2u>(d0[ns0+2u], d1[ns0+2u], d2[ns0+2u], d3[ns0+2u], a0_0, a1_0, a2_0, a3_0, nb0_a, nb1_a, sfa_cur, sfb4_lo);
                    if ((tok_q4 + 24u) < batch)
                        mma_m16n8k64_mxf4_ue8m0<0u, 0u, 3u>(d0[ns0+3u], d1[ns0+3u], d2[ns0+3u], d3[ns0+3u], a0_0, a1_0, a2_0, a3_0, nb0_b, nb1_b, sfa_cur, sfb4_lo);

                    m5_ldmatrix_x4(nb0_a, nb1_a, nb0_b, nb1_b, &smem.x[stage].q_lo[r_b][m5_swiz_mxf4_c4(r_b, 2u + ldm_c4_b)]);
                    mma_m16n8k64_mxf4_ue8m0<2u, 2u, 2u>(d0[ns0+2u], d1[ns0+2u], d2[ns0+2u], d3[ns0+2u], a0_1, a1_1, a2_1, a3_1, b0_a, b1_a, sfa_cur, sfb4_hi);
                    if ((tok_q4 + 24u) < batch)
                        mma_m16n8k64_mxf4_ue8m0<2u, 2u, 3u>(d0[ns0+3u], d1[ns0+3u], d2[ns0+3u], d3[ns0+3u], a0_1, a1_1, a2_1, a3_1, b0_b, b1_b, sfa_cur, sfb4_hi);

                    mma_m16n8k64_mxf4_ue8m0<2u, 2u, 2u>(d0[ns0+2u], d1[ns0+2u], d2[ns0+2u], d3[ns0+2u], a0_1, a1_1, a2_1, a3_1, nb0_a, nb1_a, sfa_cur, sfb4_lo);
                    if ((tok_q4 + 24u) < batch)
                        mma_m16n8k64_mxf4_ue8m0<2u, 2u, 3u>(d0[ns0+3u], d1[ns0+3u], d2[ns0+3u], d3[ns0+3u], a0_1, a1_1, a2_1, a3_1, nb0_b, nb1_b, sfa_cur, sfb4_lo);
                }
            }
        }
    };

    const uint32_t sf_row_off = lr_sf * k_u32;
    issue_x(0u, 0u);
    uint4 w0_lo = make_uint4(0u, 0u, 0u, 0u), w0_hi = make_uint4(0u, 0u, 0u, 0u);
    uint4 w1_lo = make_uint4(0u, 0u, 0u, 0u), w1_hi = make_uint4(0u, 0u, 0u, 0u);
    if (v0) m5_ld_pol_256b(w_e + (size_t)r0 * row_bytes + tid4 * 32u, w_pol, w0_lo, w0_hi);
    if (v1) m5_ld_pol_256b(w_e + (size_t)r1 * row_bytes + tid4 * 32u, w_pol, w1_lo, w1_hi);
    cp_async_wait_all();
    __syncthreads();

    #pragma unroll 1
    for (uint32_t k0 = 0u; k0 < latent_dim; k0 += 256u) {
        const uint32_t nk1 = k0 + 128u;
        const uint32_t nk2 = k0 + 256u;
        issue_x(1u, nk1);

        uint32_t l0_0, l0_1, l0_2, l0_3, h0_0, h0_1, h0_2, h0_3;
        uint32_t l1_0, l1_1, l1_2, l1_3, h1_0, h1_1, h1_2, h1_3;
        m5_moe_transpose_w_k128(w0_lo, tid4, l0_0, l0_1, l0_2, l0_3);
        m5_moe_transpose_w_k128(w0_hi, tid4, h0_0, h0_1, h0_2, h0_3);
        m5_moe_transpose_w_k128(w1_lo, tid4, l1_0, l1_1, l1_2, l1_3);
        m5_moe_transpose_w_k128(w1_hi, tid4, h1_0, h1_1, h1_2, h1_3);

        const uint32_t sf_idx = sf_row_off + (k0 >> 7);
        const uint32_t sfa_lo = v_sf ? s_wsb_flat[sf_idx] : 0u;
        run_mma(0u, l0_0, l1_0, h0_0, h1_0, l0_1, l1_1, h0_1, h1_1, sfa_lo);

        cp_async_wait_all();
        __syncthreads();
        if (nk2 < latent_dim) {
            issue_x(0u, nk2);
            const size_t nkb = nk2 >> 1;
            if (v0) m5_ld_pol_256b(w_e + (size_t)r0 * row_bytes + nkb + tid4 * 32u, w_pol, w0_lo, w0_hi);
            if (v1) m5_ld_pol_256b(w_e + (size_t)r1 * row_bytes + nkb + tid4 * 32u, w_pol, w1_lo, w1_hi);
        }
        const uint32_t sfa_hi = v_sf ? s_wsb_flat[sf_idx + 1u] : 0u;
        run_mma(1u, l0_2, l1_2, h0_2, h1_2, l0_3, l1_3, h0_3, h1_3, sfa_hi);

        if (nk2 < latent_dim) cp_async_wait_all();
        __syncthreads();
    }

    const float inv_clamp = (clamp_val > 0.0f) ? fast_rcp_f32(clamp_val) : 0.0f;
    #pragma unroll
    for (uint32_t ns = 0u; ns < 16u; ++ns) {
        if (ns * 8u >= batch) break;
        const uint32_t ta = ns * 8u + tid4 * 2u;
        const uint32_t tb = ta + 1u;
        if (ta < batch) {
            const float rw = s_w[ta];
            const float x0 = __bfloat162float(__float2bfloat16_rn(d0[ns]));
            const float a0 = __bfloat162float(__float2bfloat16_rn(m5_fast_clamped_relu2(x0, clamp_val, inv_clamp)));
            smem.out_bf16[ta][lr0] = __float2bfloat16_rn(a0 * rw);
            const float x2 = __bfloat162float(__float2bfloat16_rn(d2[ns]));
            const float a2 = __bfloat162float(__float2bfloat16_rn(m5_fast_clamped_relu2(x2, clamp_val, inv_clamp)));
            smem.out_bf16[ta][lr1] = __float2bfloat16_rn(a2 * rw);
        }
        if (tb < batch) {
            const float rw = s_w[tb];
            const float x1 = __bfloat162float(__float2bfloat16_rn(d1[ns]));
            const float a1 = __bfloat162float(__float2bfloat16_rn(m5_fast_clamped_relu2(x1, clamp_val, inv_clamp)));
            smem.out_bf16[tb][lr0] = __float2bfloat16_rn(a1 * rw);
            const float x3 = __bfloat162float(__float2bfloat16_rn(d3[ns]));
            const float a3 = __bfloat162float(__float2bfloat16_rn(m5_fast_clamped_relu2(x3, clamp_val, inv_clamp)));
            smem.out_bf16[tb][lr1] = __float2bfloat16_rn(a3 * rw);
        }
    }
    __syncthreads();

    /* Tile-chunk-contiguous mid_1t layout inside [tok_start*mid_row_stride, (tok_start+batch)*mid_row_stride):
     * - When (batch & 3) == 0 (e.g. batch=128): interleave q_hi+sf per k_chunk at stride batch*68 B
     *   (128*68 = 8704 = 17*512 B: 16B/512B-aligned, coprime to L2 power-of-2 sets -> zero 32-CTA bank conflict!).
     * - When (batch & 3) != 0: keep q_hi[k_chunk][tok] at stride batch*64 B + sf at tile_base + batch*(inter_dim/2). */
    const bool     use_st_cs = (tok_start + 8192u < P_total);
    const bool     interl_ch = ((batch & 3u) == 0u);
    const uint32_t q_b4      = tid & 3u;
    #pragma unroll
    for (uint32_t pass = 0u; pass < 2u; ++pass) {
        const uint32_t q_tok = pass * 64u + (tid >> 2);
        if (pass == 1u && batch <= 64u) break;
        uint4   q_hi  = make_uint4(0u, 0u, 0u, 0u);
        uint8_t sf_hi = 0u;
        if (q_tok < batch) {
            const uint4* src_u4 = reinterpret_cast<const uint4*>(&smem.out_bf16[q_tok][q_b4 * 32u]);
            const uint4  u0     = src_u4[0];
            const uint4  u1     = src_u4[1];
            const uint4  u2     = src_u4[2];
            const uint4  u3     = src_u4[3];
            const uint32_t m01  = m5_bf16x2_max(m5_bf16x2_max(u0.x, u0.y), m5_bf16x2_max(u0.z, u0.w));
            const uint32_t m23  = m5_bf16x2_max(m5_bf16x2_max(u1.x, u1.y), m5_bf16x2_max(u1.z, u1.w));
            const uint32_t m45  = m5_bf16x2_max(m5_bf16x2_max(u2.x, u2.y), m5_bf16x2_max(u2.z, u2.w));
            const uint32_t m67  = m5_bf16x2_max(m5_bf16x2_max(u3.x, u3.y), m5_bf16x2_max(u3.z, u3.w));
            const uint32_t mall = m5_bf16x2_max(m5_bf16x2_max(m01, m23), m5_bf16x2_max(m45, m67));
            const float    bmax = fmaxf(bf16x2_lo_f32(mall), bf16x2_hi_f32(mall));
            if (bmax > 0.0f) {
                float sc_hi, inv_hi;
                sf_hi = m5_amax_to_ue8m0_div6(bmax, sc_hi, inv_hi);
                auto pack8 = [&](const uint4& u) -> uint32_t {
                    const uint32_t b0 = (uint32_t)(uint8_t)__nv_cvt_float2_to_fp4x2(
                        make_float2(bf16x2_lo_f32(u.x) * inv_hi, bf16x2_hi_f32(u.x) * inv_hi), __NV_E2M1, cudaRoundNearest);
                    const uint32_t b1 = (uint32_t)(uint8_t)__nv_cvt_float2_to_fp4x2(
                        make_float2(bf16x2_lo_f32(u.y) * inv_hi, bf16x2_hi_f32(u.y) * inv_hi), __NV_E2M1, cudaRoundNearest);
                    const uint32_t b2 = (uint32_t)(uint8_t)__nv_cvt_float2_to_fp4x2(
                        make_float2(bf16x2_lo_f32(u.z) * inv_hi, bf16x2_hi_f32(u.z) * inv_hi), __NV_E2M1, cudaRoundNearest);
                    const uint32_t b3 = (uint32_t)(uint8_t)__nv_cvt_float2_to_fp4x2(
                        make_float2(bf16x2_lo_f32(u.w) * inv_hi, bf16x2_hi_f32(u.w) * inv_hi), __NV_E2M1, cudaRoundNearest);
                    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
                };
                q_hi = make_uint4(pack8(u0), pack8(u1), pack8(u2), pack8(u3));
            }
        }
        const uint32_t hi_u = (uint32_t)sf_hi;
        const uint32_t h01  = hi_u | (__shfl_xor_sync(0xffffffffu, hi_u, 1) << 8);
        const uint32_t h03  = h01  | (__shfl_xor_sync(0xffffffffu, h01,  2) << 16);
        if (q_tok < batch) {
            uint8_t* const tbase = mid_1t_bytes + (size_t)tok_start * mid_row_stride;
            const size_t   c_off = (size_t)blockIdx.x * (size_t)batch;
            uint8_t* const qdst  = tbase + c_off * (interl_ch ? 68u : 64u) + (size_t)q_tok * 64u + (size_t)q_b4 * 16u;
            uint8_t* const sfdst = tbase + (size_t)batch * (interl_ch ? 64u : (inter_dim >> 1))
                                 + c_off * (interl_ch ? 68u : 4u) + (size_t)q_tok * 4u;
            if (use_st_cs) {
                m5_st_cs_u4(qdst, q_hi);
                if (q_b4 == 0u) m5_st_cs_u32(sfdst, h03);
            } else {
                *(uint4*)(qdst) = q_hi;
                if (q_b4 == 0u) *(uint32_t*)(sfdst) = h03;
            }
        }
    }
}

/* Stage 2 Large-T (BM=128, BN=128, 256 threads, 36.4 KiB SMEM -> 2 CTAs/SM, REG<=127, STACK:0):
 * Coalesced SMEM-staged down_scale (fits free in existing union!), 256-bit LDG.256 weights with Belady L2
 * policy (evict_normal non-last / evict_first last), L2 prefetch, last-reader L2 discard, REDG.F32x4 epilogue.
 * Requires inter_dim % 256 == 0 and 32B-aligned down_data. */
__global__ void __launch_bounds__(256, 2) k_m5_moe_mxfp4_down_2term_bm128(
    const uint8_t* __restrict__ mid_1t_bytes,
    const uint8_t* __restrict__ down_data,
    const uint8_t* __restrict__ down_scale,
    M5MoeTileMeta* __restrict__ d_tiles,
    const uint32_t* __restrict__ d_num_tiles,
    const int32_t* __restrict__ d_sorted_tok,
    float* __restrict__ acc_scratch,
    uint32_t latent_dim,
    uint32_t inter_dim,
    uint32_t mid_row_stride)
{
    const uint32_t num_tiles = d_num_tiles[0];
    if (blockIdx.y >= num_tiles) return;
    /* Reverse tile order so down-proj consumes the tail ~18 MiB of mid_1t_bytes while still hot in L2! */
    const uint32_t tile_id = num_tiles - 1u - blockIdx.y;

    const M5MoeTileMeta tm   = d_tiles[tile_id];
    const uint32_t e         = (uint32_t)tm.expert & 0x7fffu;
    const bool     evict_w   = (tile_id == 0u) || (((uint32_t)d_tiles[tile_id - 1u].expert & 0x7fffu) != e);
    const uint32_t batch     = tm.tok_cnt; /* 1..128 */
    const uint32_t tok_start = tm.tok_start;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t gid  = lane >> 2;
    const uint32_t tid4 = lane & 3u;

    const uint32_t row_base = blockIdx.x * 128u;
    const uint32_t lr0      = warp * 16u + gid;
    const uint32_t lr1      = lr0 + 8u;
    const uint32_t r0       = row_base + lr0;
    const uint32_t r1       = row_base + lr1;
    const bool     v0       = (r0 < latent_dim);
    const bool     v1       = (r1 < latent_dim);

    const size_t row_bytes = (size_t)(inter_dim >> 1);
    const size_t scale_j   = (size_t)(inter_dim >> 5);
    const uint8_t* w_e     = down_data  + (size_t)e * latent_dim * row_bytes;
    const uint8_t* w_sb    = down_scale + (size_t)e * latent_dim * scale_j;

    __shared__ uint32_t s_toks[128];
    __shared__ uint32_t s_is_last;
    __shared__ union {
        struct {
            struct {
                alignas(16) uint4    q_hi[128][4]; /*  8,192 B (XOR-swizzled) */
                alignas(16) uint32_t sf[128];      /*    512 B */
            } x[3];                                /* 26,112 B */
            alignas(16) uint32_t w_sb[128][16];    /*  8,192 B -> 34,304 B <= 34,816 B (ZERO EXTRA SMEM!) */
        } p;
        alignas(16) __nv_bfloat16 out_bf16[128][136]; /* 34,816 B */
    } smem;

    const uint64_t w_pol = m5_l2_policy_for_tile(evict_w);

    /* Kick off k0=0 LDG.256 weights IMMEDIATELY so they overlap s_toks, s_wsb_flat, __syncthreads & issue_x(0)! */
    uint4 w0_lo = make_uint4(0u, 0u, 0u, 0u), w0_hi = make_uint4(0u, 0u, 0u, 0u);
    uint4 w1_lo = make_uint4(0u, 0u, 0u, 0u), w1_hi = make_uint4(0u, 0u, 0u, 0u);
    if (v0) m5_ld_pol_256b(w_e + (size_t)r0 * row_bytes + tid4 * 32u, w_pol, w0_lo, w0_hi);
    if (v1) m5_ld_pol_256b(w_e + (size_t)r1 * row_bytes + tid4 * 32u, w_pol, w1_lo, w1_hi);

    if (tid < 128u) {
        s_toks[tid] = (tid < batch) ? (uint32_t)d_sorted_tok[tok_start + tid] : 0u;
    }
    if (256u < inter_dim) {
        if (v0 && tid4 == 0u) m5_prefetch_l2(w_e + (size_t)r0 * row_bytes + 128u);
        if (v1 && tid4 == 1u) m5_prefetch_l2(w_e + (size_t)r1 * row_bytes + 128u);
    }
    if (512u < inter_dim) {
        if (v0 && tid4 == 2u) m5_prefetch_l2(w_e + (size_t)r0 * row_bytes + 256u);
        if (v1 && tid4 == 3u) m5_prefetch_l2(w_e + (size_t)r1 * row_bytes + 256u);
    }

    const bool fast_wsb = ((scale_j & 63u) == 0u) && (row_base + 128u <= latent_dim) && ((((uintptr_t)w_sb) & 31u) == 0u);
    const uint32_t total_u32_per_row = (uint32_t)(scale_j >> 2);
    const bool     wsb_aligned       = ((((uintptr_t)w_sb) & 3u) == 0u);
    auto load_wsb_chunk = [&](uint32_t k_byte_off) __attribute__((always_inline)) {
        if (fast_wsb) {
            const uint32_t rr = tid >> 1;
            const uint32_t cc = (tid & 1u) * 32u;
            uint4 lo, hi;
            m5_ld_pol_256b(w_sb + (size_t)(row_base + rr) * scale_j + k_byte_off + cc, w_pol, lo, hi);
            uint4* dst = reinterpret_cast<uint4*>(&smem.p.w_sb[rr][(tid & 1u) * 8u]);
            dst[0] = lo;
            dst[1] = hi;
        } else {
            const uint32_t k_u32_off = k_byte_off >> 2;
            const uint32_t chunk_u32 = (total_u32_per_row - k_u32_off < 16u) ? (total_u32_per_row - k_u32_off) : 16u;
            const uint32_t n_u32     = 128u * chunk_u32;
            for (uint32_t idx = tid; idx < n_u32; idx += 256u) {
                const uint32_t rr    = idx / chunk_u32;
                const uint32_t cc    = idx - rr * chunk_u32;
                const uint32_t g_row = row_base + rr;
                uint32_t v = 0u;
                if (g_row < latent_dim) {
                    const uint8_t* p = w_sb + (size_t)g_row * scale_j + k_byte_off + (size_t)cc * 4u;
                    if (wsb_aligned) {
                        v = m5_ld_pol_u32(p, w_pol);
                    } else {
                        v = (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
                    }
                }
                smem.p.w_sb[rr][cc] = v;
            }
        }
    };
    load_wsb_chunk(0u);
    __syncthreads();

    float d0[16], d1[16], d2[16], d3[16];
    #pragma unroll
    for (int ns = 0; ns < 16; ++ns) { d0[ns] = 0.0f; d1[ns] = 0.0f; d2[ns] = 0.0f; d3[ns] = 0.0f; }

    const uint32_t lr_sf       = (tid4 & 1u) ? lr1 : lr0;
    const bool     v_sf        = (tid4 < 2u) && ((row_base + lr_sf) < latent_dim);
    const uint32_t ldm_tok_off = ((lane >> 4) * 8u) + (lane & 7u);
    const uint32_t ldm_c4_b    = (lane >> 3) & 1u;
    const uint32_t x_tloc      = tid >> 2; /* 0..63 */
    const uint32_t x_c4        = tid & 3u; /* 0..3  */
    const uint32_t tl1         = x_tloc + 64u;
    const uint32_t sw0         = m5_swiz_mxf4_c4(x_tloc, x_c4);
    const uint32_t sw1         = m5_swiz_mxf4_c4(tl1, x_c4);

    const uint8_t* const tile_base       = mid_1t_bytes + (size_t)tok_start * mid_row_stride;
    const bool           interl_ch       = ((batch & 3u) == 0u);
    const size_t         q_chunk_stride  = (size_t)batch * (interl_ch ? 68u : 64u);
    const uint8_t* const sf_tile_base    = tile_base + (size_t)batch * (interl_ch ? 64u : (inter_dim >> 1));
    const size_t         sf_chunk_stride = (size_t)batch * (interl_ch ? 68u : 4u);
    const size_t         q_off0         = (size_t)((x_tloc < batch) ? x_tloc : 0u) * 64u + (size_t)x_c4 * 16u;
    const size_t         q_off1         = (size_t)((tl1    < batch) ? tl1    : 0u) * 64u + (size_t)x_c4 * 16u;
    const size_t         sf_off_t       = (tid < 128u && tid < batch) ? ((size_t)tid * 4u) : 0u;

    auto issue_x = [&](uint32_t s, uint32_t k0) {
        const size_t k_chunk = (size_t)(k0 >> 7);
        const uint8_t* const q_src = tile_base + k_chunk * q_chunk_stride;
        if ((x_tloc & ~15u) < batch) {
            cp_async_ca_16(&smem.p.x[s].q_hi[x_tloc][sw0],
                           (x_tloc < batch) ? (q_src + q_off0) : tile_base,
                           (x_tloc < batch) ? 16 : 0);
        }
        if ((tl1 & ~15u) < batch) {
            cp_async_ca_16(&smem.p.x[s].q_hi[tl1][sw1],
                           (tl1 < batch) ? (q_src + q_off1) : tile_base,
                           (tl1 < batch) ? 16 : 0);
        }
        if (tid < 128u && (tid & ~15u) < batch) {
            m5_cp_async_ca_4(&smem.p.x[s].sf[tid],
                             (tid < batch) ? (sf_tile_base + k_chunk * sf_chunk_stride + sf_off_t) : tile_base,
                             (tid < batch) ? 4 : 0);
        }
        cp_async_commit();
    };

    auto run_mma = [&](uint32_t st,
                       uint32_t a0_0, uint32_t a1_0, uint32_t a2_0, uint32_t a3_0,
                       uint32_t a0_1, uint32_t a1_1, uint32_t a2_1, uint32_t a3_1,
                       uint32_t sfa_cur) __attribute__((always_inline)) {
        #pragma unroll
        for (int q4 = 0; q4 < 4; ++q4) {
            const uint32_t tok_q4 = (uint32_t)q4 * 32u;
            if (tok_q4 < batch) {
                const uint32_t ns0      = (uint32_t)q4 * 4u;
                const bool     sf_valid = (tid4 < 2u || (tok_q4 + 16u) < batch);
                const uint32_t sfb4_hi  = sf_valid ? smem.p.x[st].sf[tok_q4 + tid4 * 8u + gid] : 0u;
                const uint32_t r_a      = tok_q4 + ldm_tok_off;
                uint32_t b0_a, b1_a, b0_b, b1_b, nb0_a, nb1_a, nb0_b, nb1_b;
                m5_ldmatrix_x4(b0_a, b1_a, b0_b, b1_b, &smem.p.x[st].q_hi[r_a][m5_swiz_mxf4_c4(r_a, ldm_c4_b)]);
                m5_ldmatrix_x4(nb0_a, nb1_a, nb0_b, nb1_b, &smem.p.x[st].q_hi[r_a][m5_swiz_mxf4_c4(r_a, 2u + ldm_c4_b)]);
                mma_m16n8k64_mxf4_ue8m0<0u, 0u, 0u>(d0[ns0+0u], d1[ns0+0u], d2[ns0+0u], d3[ns0+0u], a0_0, a1_0, a2_0, a3_0, b0_a, b1_a, sfa_cur, sfb4_hi);
                if ((tok_q4 + 8u) < batch)
                    mma_m16n8k64_mxf4_ue8m0<0u, 0u, 1u>(d0[ns0+1u], d1[ns0+1u], d2[ns0+1u], d3[ns0+1u], a0_0, a1_0, a2_0, a3_0, b0_b, b1_b, sfa_cur, sfb4_hi);
                mma_m16n8k64_mxf4_ue8m0<2u, 2u, 0u>(d0[ns0+0u], d1[ns0+0u], d2[ns0+0u], d3[ns0+0u], a0_1, a1_1, a2_1, a3_1, nb0_a, nb1_a, sfa_cur, sfb4_hi);
                if ((tok_q4 + 8u) < batch)
                    mma_m16n8k64_mxf4_ue8m0<2u, 2u, 1u>(d0[ns0+1u], d1[ns0+1u], d2[ns0+1u], d3[ns0+1u], a0_1, a1_1, a2_1, a3_1, nb0_b, nb1_b, sfa_cur, sfb4_hi);
                if ((tok_q4 + 16u) < batch) {
                    const uint32_t r_b = tok_q4 + 16u + ldm_tok_off;
                    m5_ldmatrix_x4(b0_a, b1_a, b0_b, b1_b, &smem.p.x[st].q_hi[r_b][m5_swiz_mxf4_c4(r_b, ldm_c4_b)]);
                    m5_ldmatrix_x4(nb0_a, nb1_a, nb0_b, nb1_b, &smem.p.x[st].q_hi[r_b][m5_swiz_mxf4_c4(r_b, 2u + ldm_c4_b)]);
                    mma_m16n8k64_mxf4_ue8m0<0u, 0u, 2u>(d0[ns0+2u], d1[ns0+2u], d2[ns0+2u], d3[ns0+2u], a0_0, a1_0, a2_0, a3_0, b0_a, b1_a, sfa_cur, sfb4_hi);
                    if ((tok_q4 + 24u) < batch)
                        mma_m16n8k64_mxf4_ue8m0<0u, 0u, 3u>(d0[ns0+3u], d1[ns0+3u], d2[ns0+3u], d3[ns0+3u], a0_0, a1_0, a2_0, a3_0, b0_b, b1_b, sfa_cur, sfb4_hi);
                    mma_m16n8k64_mxf4_ue8m0<2u, 2u, 2u>(d0[ns0+2u], d1[ns0+2u], d2[ns0+2u], d3[ns0+2u], a0_1, a1_1, a2_1, a3_1, nb0_a, nb1_a, sfa_cur, sfb4_hi);
                    if ((tok_q4 + 24u) < batch)
                        mma_m16n8k64_mxf4_ue8m0<2u, 2u, 3u>(d0[ns0+3u], d1[ns0+3u], d2[ns0+3u], d3[ns0+3u], a0_1, a1_1, a2_1, a3_1, nb0_b, nb1_b, sfa_cur, sfb4_hi);
                }
            }
        }
    };

    issue_x(0u, 0u);
    issue_x(1u, 128u);

    uint32_t st = 0u;
    for (uint32_t k0 = 0u; k0 < inter_dim; k0 += 256u) {
        if (k0 > 0u && (k0 & 2047u) == 0u) {
            __syncthreads();
            load_wsb_chunk(k0 >> 5);
            __syncthreads();
        }
        const uint32_t st1 = (st + 1u == 3u) ? 0u : (st + 1u);
        const uint32_t st2 = (st1 + 1u == 3u) ? 0u : (st1 + 1u);
        const uint32_t nk2 = k0 + 256u;
        m5_cp_async_wait<1>();
        __syncthreads();
        if (nk2 < inter_dim) issue_x(st2, nk2);
        if (k0 + 768u < inter_dim) {
            const size_t pf_b = (k0 + 768u) >> 1;
            if (v0 && tid4 == 0u) m5_prefetch_l2(w_e + (size_t)r0 * row_bytes + pf_b);
            if (v1 && tid4 == 1u) m5_prefetch_l2(w_e + (size_t)r1 * row_bytes + pf_b);
        }

        uint32_t l0_0, l0_1, l0_2, l0_3, h0_0, h0_1, h0_2, h0_3;
        uint32_t l1_0, l1_1, l1_2, l1_3, h1_0, h1_1, h1_2, h1_3;
        m5_moe_transpose_w_k128(w0_lo, tid4, l0_0, l0_1, l0_2, l0_3);
        m5_moe_transpose_w_k128(w0_hi, tid4, h0_0, h0_1, h0_2, h0_3);
        m5_moe_transpose_w_k128(w1_lo, tid4, l1_0, l1_1, l1_2, l1_3);
        m5_moe_transpose_w_k128(w1_hi, tid4, h1_0, h1_1, h1_2, h1_3);

        const uint32_t sf_slot = (k0 & 2047u) >> 7;
        const uint32_t sfa_lo  = v_sf ? smem.p.w_sb[lr_sf][sf_slot] : 0u;
        run_mma(st, l0_0, l1_0, h0_0, h1_0, l0_1, l1_1, h0_1, h1_1, sfa_lo);

        if (nk2 < inter_dim) {
            m5_cp_async_wait<1>();
        } else {
            m5_cp_async_wait<0>();
        }
        __syncthreads();
        if (nk2 + 128u < inter_dim) issue_x(st, nk2 + 128u);

        const uint32_t sfa_hi = v_sf ? smem.p.w_sb[lr_sf][sf_slot + 1u] : 0u;
        if (nk2 < inter_dim) {
            const size_t nkb = nk2 >> 1;
            if (v0) m5_ld_pol_256b(w_e + (size_t)r0 * row_bytes + nkb + tid4 * 32u, w_pol, w0_lo, w0_hi);
            if (v1) m5_ld_pol_256b(w_e + (size_t)r1 * row_bytes + nkb + tid4 * 32u, w_pol, w1_lo, w1_hi);
        }
        run_mma(st1, l0_2, l1_2, h0_2, h1_2, l0_3, l1_3, h0_3, h1_3, sfa_hi);
        st = st2;
    }

    /* Guaranteed last-reader L2 discard of dead mid_1t_bytes rows for this tile (0 dirty DRAM writeback!). */
    if (tid == 0u) {
        const uint32_t prev = m5_atom_global_acq_rel_add_u32(&d_tiles[tile_id].done_cnt, 1u);
        s_is_last = (prev == (gridDim.x - 1u)) ? 1u : 0u;
    }
    __syncthreads();
    if (s_is_last && ((((uintptr_t)mid_1t_bytes) & 127u) == 0u)) {
        const uint32_t lines_per_row = mid_row_stride >> 7;
        const uint32_t total_lines   = batch * lines_per_row;
        const uint8_t* base = mid_1t_bytes + (size_t)tok_start * mid_row_stride;
        for (uint32_t li = tid; li < total_lines; li += 256u) {
            l2_discard_128b(base + (size_t)li * 128u);
        }
    }

    #pragma unroll
    for (uint32_t ns = 0u; ns < 16u; ++ns) {
        if (ns * 8u >= batch) break;
        const uint32_t ta = ns * 8u + tid4 * 2u;
        const uint32_t tb = ta + 1u;
        if (ta < batch) {
            smem.out_bf16[ta][lr0] = __float2bfloat16_rn(d0[ns]);
            smem.out_bf16[ta][lr1] = __float2bfloat16_rn(d2[ns]);
        }
        if (tb < batch) {
            smem.out_bf16[tb][lr0] = __float2bfloat16_rn(d1[ns]);
            smem.out_bf16[tb][lr1] = __float2bfloat16_rn(d3[ns]);
        }
    }
    __syncthreads();

    const bool can_v4 = ((((uintptr_t)acc_scratch) & 15u) == 0u) && (row_base + 128u <= latent_dim);
    for (uint32_t tok = warp; tok < batch; tok += 8u) {
        float* dst = acc_scratch + (size_t)s_toks[tok] * latent_dim + row_base;
        if (can_v4) {
            const uint32_t col = lane * 4u;
            const uint2 v = *reinterpret_cast<const uint2*>(&smem.out_bf16[tok][col]);
            m5_red_add_f32x4(dst + col,
                             bf16x2_lo_f32(v.x), bf16x2_hi_f32(v.x),
                             bf16x2_lo_f32(v.y), bf16x2_hi_f32(v.y));
        } else {
            #pragma unroll
            for (uint32_t c = 0u; c < 128u; c += 32u) {
                const uint32_t col = c + lane;
                if (row_base + col < latent_dim) {
                    atomicAdd(dst + col, __bfloat162float(smem.out_bf16[tok][col]));
                }
            }
        }
    }
}

/* ============================================================================
 * 3D. Early-TMA (UTMALDG) MXFP4 MoE Prefill Kernels (BM=128) with SM121 PDL:
 *   - 4B-aligned coherent tile metadata loads (avoids ptxas 13.5 struct-PRMT bug & PDL-safe)
 *   - Stage 1 (T > 2048): TMA64 2-stage 2-CTA/SM (40 KiB, 16 warps/SM, 64-tok s_x, 0 extra sync)
 *   - Stage 1 (T <= 2048): TMA128 2-stage 1-CTA/SM (74 KiB, full 128-tok s_x, 128B full-line BW)
 *   - Stage 2 (all T >= 64): TMA128 BN=256 1-CTA/SM (92 KiB, full 128-tok s_x, halves mid_1t reads,
 *     overlaps 40 KiB W_down[0]+down_scale[0]+s_toks prologue with up-proj tail via SM121 PDL!)
 * ============================================================================ */

__device__ __forceinline__ void m5_moe_load_tile_meta(
    const M5MoeTileMeta* p, uint32_t& e, bool& evict_w, uint32_t& batch, uint32_t& tok_start)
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

__device__ __forceinline__ uint32_t m5_moe_swiz_128b_u4(uint32_t row, uint32_t c8) {
    return c8 ^ (row & 7u);
}

static constexpr uint32_t M5_MOE_UP_TMA64_SMEM      = 48128u; /* 3-stage s_w[3] -> 2 CTAs/SM (16 warps/SM) */
static constexpr uint32_t M5_MOE_DN_BN256_SMEM      = 94208u;
static constexpr uint32_t M5_MOE_DN_BN128_16W_SMEM  = 48128u; /* 3-stage s_w[3] BN=128 -> 2 CTAs/SM (16 warps/SM) */

__device__ __forceinline__ void m5_moe_clamped_relu2_pair_rw(
    float a, float b, float clamp_val, float inv_clamp, float rw,
    __nv_bfloat16& oa, __nv_bfloat16& ob)
{
    float ra, rb;
    m5_round_bf16x2_to_f32x2(a, b, ra, rb);
    ra = fmaxf(ra, 0.0f);
    rb = fmaxf(rb, 0.0f);
    if (clamp_val > 0.0f) {
        float ta, tb;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
        asm("tanh.approx.f32 %0, %1;" : "=f"(ta) : "f"(ra * inv_clamp));
        asm("tanh.approx.f32 %0, %1;" : "=f"(tb) : "f"(rb * inv_clamp));
#else
        ta = tanhf(ra * inv_clamp);
        tb = tanhf(rb * inv_clamp);
#endif
        m5_round_bf16x2_to_f32x2(clamp_val * ta, clamp_val * tb, ra, rb);
    }
    m5_round_bf16x2_to_f32x2(ra * ra, rb * rb, ra, rb);
    const __nv_bfloat162 h = __float22bfloat162_rn(make_float2(ra * rw, rb * rw));
    oa = h.x;
    ob = h.y;
}

__global__ void __launch_bounds__(256, 2) k_m5_moe_mxfp4_up_tma64_2cta_bm128(
    const __grid_constant__ CUtensorMap tmapW,
    const __grid_constant__ CUtensorMap tmapW_keep,
    const uint8_t* __restrict__ x_q_2t,
    const uint8_t* __restrict__ x_sf_2t,
    const uint8_t* __restrict__ up_scale,
    const M5MoeTileMeta* __restrict__ d_tiles,
    uint32_t* __restrict__ d_num_tiles,
    const int32_t* __restrict__ d_sorted_tok,
    const float* __restrict__ d_sorted_w,
    uint8_t* __restrict__ mid_1t_bytes,
    uint32_t latent_dim,
    uint32_t inter_dim,
    uint32_t mid_row_stride,
    uint32_t P_total,
    uint32_t x_2t_disc_lines,
    float clamp_val,
    uint32_t pdl_flags = 0u,
    uint32_t tile_base = 0u,
    uint32_t band_l2_hot = 0u)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    const uint32_t tid = threadIdx.x;
    extern __shared__ __align__(1024) uint8_t dsm[];
    struct Sm {
        union {
            struct {
                alignas(128) uint4    s_w[3][128][4];      /* 24,576 B (3-stage SWIZZLE_64B) */
                alignas(128) uint4    s_x_hi[2][64][4];    /*  8,192 B */
                alignas(128) uint4    s_x_lo[2][64][4];    /*  8,192 B */
                alignas(16)  uint32_t s_x_sf[2][64][2];    /*  1,024 B */
                alignas(16)  uint32_t s_wsb[1024];         /*  4,096 B */
            } p;
            alignas(128) __nv_bfloat16 out_bf16[128][136]; /* 34,816 B */
        } u;
        uint32_t s_toks[128];
        float    s_w_rt[128];
        uint32_t s_gw_row0;
        uint32_t s_tok_start;
        uint32_t s_is_last;
        uint32_t s_num_tiles;
        uint32_t s_evict_w;
        uint64_t s_w_pol;
        uint64_t mb[3];
    };
    static_assert(sizeof(Sm) <= M5_MOE_UP_TMA64_SMEM, "MoE Up 3S SMEM exceeds 2-CTA/SM budget");
    Sm& sm = *reinterpret_cast<Sm*>(dsm);

    if (tid == 0u) {
        m5_mbar_init(&sm.mb[0], 1u);
        m5_mbar_init(&sm.mb[1], 1u);
        m5_mbar_init(&sm.mb[2], 1u);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    m5_pdl_wait(pdl_flags);

    const uint32_t num_tiles = m5_pdl_ld_u32(&d_num_tiles[0]);
    const uint32_t tile_id   = tile_base + blockIdx.y;
    if (tile_id >= num_tiles) {
        m5_pdl_signal(pdl_flags);
        return;
    }

    uint32_t e, batch, tok_start_init;
    bool evict_w;
    m5_moe_load_tile_meta(&d_tiles[tile_id], e, evict_w, batch, tok_start_init);

    const uint32_t warp   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t wm     = warp >> 1; /* 0..3 (32 rows/warp -> 4.0 OMMA/LDSM!) */
    const uint32_t wn     = warp & 1u; /* 0..1 (32 toks/half-batch) */
    const uint32_t gid    = lane >> 2;
    const uint32_t tid4   = lane & 3u;
    const uint32_t n_k128 = latent_dim >> 7;

    if (tid == 0u) {
        sm.s_gw_row0   = e * inter_dim + blockIdx.x * 128u;
        sm.s_tok_start = tok_start_init;
        sm.s_num_tiles = num_tiles;
        sm.s_evict_w   = evict_w ? 1u : 0u;
        sm.s_w_pol     = m5_l2_policy_for_tile(evict_w);
    }
    __syncthreads();
    auto issue_w = [&](uint32_t st, uint32_t k128) {
        if (tid == 0u) {
            m5_mbar_expect_tx(&sm.mb[st], 8192u);
            const CUtensorMap* tm = sm.s_evict_w ? &tmapW : &tmapW_keep;
            m5_tma_load_2d_hint(&sm.u.p.s_w[st][0][0], tm, &sm.mb[st],
                                (int32_t)(k128 << 6), (int32_t)sm.s_gw_row0, sm.s_w_pol);
        }
    };
    if (n_k128 > 0u) issue_w(0u, 0u);
    if (n_k128 > 1u) issue_w(1u, 1u);

    if (tid < 128u) {
        if (tid < batch) {
            sm.s_toks[tid] = m5_pdl_ld_u32(reinterpret_cast<const uint32_t*>(&d_sorted_tok[tok_start_init + tid]));
            sm.s_w_rt[tid] = pdl_load_dep_f32(&d_sorted_w[tok_start_init + tid]);
        } else {
            sm.s_toks[tid] = 0u;
            sm.s_w_rt[tid] = 0.0f;
        }
    }

    {
        const uint32_t row_base = blockIdx.x * 128u;
        const uint64_t w_pol    = sm.s_w_pol;
        const size_t   scale_j  = (size_t)(latent_dim >> 5);
        const uint8_t* w_sb     = up_scale + (size_t)e * inter_dim * scale_j;
        if (scale_j == 24u && (row_base + 128u <= inter_dim) && ((((uintptr_t)w_sb) & 31u) == 0u)) {
            if (tid < 96u) {
                uint4 lo, hi;
                m5_ld_pol_256b(w_sb + (size_t)row_base * 24u + (size_t)tid * 32u, w_pol, lo, hi);
                uint4* dst = reinterpret_cast<uint4*>(sm.u.p.s_wsb) + tid * 2u;
                dst[0] = lo; dst[1] = hi;
            }
        } else {
            const bool     w_al4 = ((((uintptr_t)w_sb) & 3u) == 0u);
            const uint32_t n_u32 = 128u * n_k128;
            for (uint32_t idx = tid; idx < n_u32; idx += 256u) {
                const uint32_t rr    = idx / n_k128;
                const uint32_t cc    = idx - rr * n_k128;
                const uint32_t g_row = row_base + rr;
                uint32_t v = 0u;
                if (g_row < inter_dim) {
                    const uint8_t* p = w_sb + (size_t)g_row * scale_j + (size_t)cc * 4u;
                    v = w_al4 ? m5_ld_pol_u32(p, w_pol)
                              : ((uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24));
                }
                sm.u.p.s_wsb[idx] = v;
            }
        }
    }
    __syncthreads();

    auto issue_x64 = [&](uint32_t xs, uint32_t k0, uint32_t tok_base) {
        const uint32_t x_tloc  = tid >> 3;
        const uint32_t x_c16   = tid & 7u;
        const uint32_t x_c4    = x_c16 & 3u;
        const bool     x_is_lo = (x_c16 >= 4u);
        const uint32_t tl0     = tok_base + x_tloc;
        const uint32_t tl1     = tl0 + 32u;
        void* d0 = x_is_lo ? (void*)&sm.u.p.s_x_lo[xs][x_tloc][m5_swiz_mxf4_c4(x_tloc, x_c4)]
                           : (void*)&sm.u.p.s_x_hi[xs][x_tloc][m5_swiz_mxf4_c4(x_tloc, x_c4)];
        void* d1 = x_is_lo ? (void*)&sm.u.p.s_x_lo[xs][x_tloc + 32u][m5_swiz_mxf4_c4(x_tloc + 32u, x_c4)]
                           : (void*)&sm.u.p.s_x_hi[xs][x_tloc + 32u][m5_swiz_mxf4_c4(x_tloc + 32u, x_c4)];
        if ((tl0 & ~15u) < batch)
            cp_async_ca_16(d0, (tl0 < batch) ? (x_q_2t + (size_t)sm.s_toks[tl0] * latent_dim + (size_t)x_c16 * 16u + k0) : x_q_2t, (tl0 < batch) ? 16 : 0);
        if ((tl1 & ~15u) < batch)
            cp_async_ca_16(d1, (tl1 < batch) ? (x_q_2t + (size_t)sm.s_toks[tl1] * latent_dim + (size_t)x_c16 * 16u + k0) : x_q_2t, (tl1 < batch) ? 16 : 0);
        if (tid < 64u && ((tok_base + tid) & ~15u) < batch) {
            const uint32_t tsf = tok_base + tid;
            cp_async_ca_8(&sm.u.p.s_x_sf[xs][tid][0],
                          (tsf < batch) ? (x_sf_2t + (size_t)sm.s_toks[tsf] * (size_t)(latent_dim >> 4) + (k0 >> 4)) : x_sf_2t,
                          (tsf < batch) ? 8 : 0);
        }
        cp_async_commit();
    };

    float d0[2][8], d1[2][8], d2[2][8], d3[2][8];
    #pragma unroll
    for (int im = 0; im < 2; ++im) {
        #pragma unroll
        for (int ns = 0; ns < 8; ++ns) { d0[im][ns] = 0.0f; d1[im][ns] = 0.0f; d2[im][ns] = 0.0f; d3[im][ns] = 0.0f; }
    }

    const uint32_t ldm_w_row0  = wm * 32u + (lane & 15u);
    const uint32_t ldm_w_c4    = (lane >> 4) & 1u;
    const uint32_t ldm_tok_off = ((lane >> 4) * 8u) + (lane & 7u);
    const uint32_t ldm_c4_b    = (lane >> 3) & 1u;
    const uint32_t lr0_0       = wm * 32u + gid;
    const uint32_t active_hb   = (batch + 63u) >> 6;

    if (n_k128 > 0u) issue_x64(0u, 0u, 0u);
    uint32_t ph_mask = 0u, xs_cur = 0u, st = 0u;
    #pragma unroll 1
    for (uint32_t k128 = 0u; k128 < n_k128; ++k128) {
        const uint32_t st1 = (st == 2u) ? 0u : (st + 1u);
        const uint32_t st2 = (st1 == 2u) ? 0u : (st1 + 1u);
        m5_mbar_wait(&sm.mb[st], (ph_mask >> st) & 1u);
        ph_mask ^= (1u << st);

        const uint32_t lr_sf0 = lr0_0 + ((tid4 & 1u) ? 8u : 0u);
        const uint32_t lr_sf1 = lr_sf0 + 16u;
        const uint32_t sfa0   = (tid4 < 2u) ? sm.u.p.s_wsb[lr_sf0 * n_k128 + k128] : 0u;
        const uint32_t sfa1   = (tid4 < 2u) ? sm.u.p.s_wsb[lr_sf1 * n_k128 + k128] : 0u;

        #pragma unroll
        for (uint32_t hb = 0u; hb < 2u; ++hb) {
            if (hb >= active_hb) break;
            const bool     has_next_x = (hb + 1u < active_hb) || (k128 + 1u < n_k128);
            const uint32_t next_xs    = xs_cur ^ 1u;
            m5_cp_async_wait<0>();
            __syncthreads();
            /* 3-stage TMA lookahead: st2 is guaranteed free after hb=0's __syncthreads()! */
            if (hb == 0u && k128 + 2u < n_k128) {
                issue_w(st2, k128 + 2u);
            }
            if (has_next_x) {
                if (hb + 1u < active_hb) issue_x64(next_xs, k128 << 7, (hb + 1u) << 6);
                else                     issue_x64(next_xs, (k128 + 1u) << 7, 0u);
            }

            const uint32_t tok_q4 = (hb << 6) + (wn << 5);
            if (tok_q4 < batch) {
                const uint32_t ns0    = hb << 2;
                const bool     sv     = (tid4 < 2u || tok_q4 + 16u < batch);
                const uint32_t sf_idx = (wn << 5) + tid4 * 8u + gid;
                const uint32_t sfb_hi = sv ? sm.u.p.s_x_sf[xs_cur][sf_idx][0] : 0u;
                const uint32_t sfb_lo = sv ? sm.u.p.s_x_sf[xs_cur][sf_idx][1] : 0u;
                const uint32_t ra     = (wn << 5) + ldm_tok_off;
                const uint32_t rb     = ra + 16u;
                const bool     has_rb = (tok_q4 + 16u < batch);
                uint32_t a0[2], a1[2], a2[2], a3[2], bh0, bh1, bh2, bh3, bl0, bl1, bl2, bl3;

                /* k_half = 0 (B=0) */
                m5_ldmatrix_x4(a0[0], a1[0], a2[0], a3[0], &sm.u.p.s_w[st][ldm_w_row0 +  0u][m5_swiz_mxf4_c4(ldm_w_row0 +  0u, ldm_w_c4)]);
                m5_ldmatrix_x4(a0[1], a1[1], a2[1], a3[1], &sm.u.p.s_w[st][ldm_w_row0 + 16u][m5_swiz_mxf4_c4(ldm_w_row0 + 16u, ldm_w_c4)]);
                m5_ldmatrix_x4(bh0, bh1, bh2, bh3, &sm.u.p.s_x_hi[xs_cur][ra][m5_swiz_mxf4_c4(ra, ldm_c4_b)]);
                m5_ldmatrix_x4(bl0, bl1, bl2, bl3, &sm.u.p.s_x_lo[xs_cur][ra][m5_swiz_mxf4_c4(ra, ldm_c4_b)]);
                mma_m16n8k64_mxf4_ue8m0<0u, 0u, 0u>(d0[0][ns0+0u], d1[0][ns0+0u], d2[0][ns0+0u], d3[0][ns0+0u], a0[0], a1[0], a2[0], a3[0], bh0, bh1, sfa0, sfb_hi);
                mma_m16n8k64_mxf4_ue8m0<0u, 0u, 1u>(d0[0][ns0+1u], d1[0][ns0+1u], d2[0][ns0+1u], d3[0][ns0+1u], a0[0], a1[0], a2[0], a3[0], bh2, bh3, sfa0, sfb_hi);
                mma_m16n8k64_mxf4_ue8m0<0u, 0u, 0u>(d0[1][ns0+0u], d1[1][ns0+0u], d2[1][ns0+0u], d3[1][ns0+0u], a0[1], a1[1], a2[1], a3[1], bh0, bh1, sfa1, sfb_hi);
                mma_m16n8k64_mxf4_ue8m0<0u, 0u, 1u>(d0[1][ns0+1u], d1[1][ns0+1u], d2[1][ns0+1u], d3[1][ns0+1u], a0[1], a1[1], a2[1], a3[1], bh2, bh3, sfa1, sfb_hi);
                if (has_rb) m5_ldmatrix_x4(bh0, bh1, bh2, bh3, &sm.u.p.s_x_hi[xs_cur][rb][m5_swiz_mxf4_c4(rb, ldm_c4_b)]);
                mma_m16n8k64_mxf4_ue8m0<0u, 0u, 0u>(d0[0][ns0+0u], d1[0][ns0+0u], d2[0][ns0+0u], d3[0][ns0+0u], a0[0], a1[0], a2[0], a3[0], bl0, bl1, sfa0, sfb_lo);
                mma_m16n8k64_mxf4_ue8m0<0u, 0u, 1u>(d0[0][ns0+1u], d1[0][ns0+1u], d2[0][ns0+1u], d3[0][ns0+1u], a0[0], a1[0], a2[0], a3[0], bl2, bl3, sfa0, sfb_lo);
                mma_m16n8k64_mxf4_ue8m0<0u, 0u, 0u>(d0[1][ns0+0u], d1[1][ns0+0u], d2[1][ns0+0u], d3[1][ns0+0u], a0[1], a1[1], a2[1], a3[1], bl0, bl1, sfa1, sfb_lo);
                mma_m16n8k64_mxf4_ue8m0<0u, 0u, 1u>(d0[1][ns0+1u], d1[1][ns0+1u], d2[1][ns0+1u], d3[1][ns0+1u], a0[1], a1[1], a2[1], a3[1], bl2, bl3, sfa1, sfb_lo);
                if (has_rb) {
                    m5_ldmatrix_x4(bl0, bl1, bl2, bl3, &sm.u.p.s_x_lo[xs_cur][rb][m5_swiz_mxf4_c4(rb, ldm_c4_b)]);
                    mma_m16n8k64_mxf4_ue8m0<0u, 0u, 2u>(d0[0][ns0+2u], d1[0][ns0+2u], d2[0][ns0+2u], d3[0][ns0+2u], a0[0], a1[0], a2[0], a3[0], bh0, bh1, sfa0, sfb_hi);
                    mma_m16n8k64_mxf4_ue8m0<0u, 0u, 3u>(d0[0][ns0+3u], d1[0][ns0+3u], d2[0][ns0+3u], d3[0][ns0+3u], a0[0], a1[0], a2[0], a3[0], bh2, bh3, sfa0, sfb_hi);
                    mma_m16n8k64_mxf4_ue8m0<0u, 0u, 2u>(d0[1][ns0+2u], d1[1][ns0+2u], d2[1][ns0+2u], d3[1][ns0+2u], a0[1], a1[1], a2[1], a3[1], bh0, bh1, sfa1, sfb_hi);
                    mma_m16n8k64_mxf4_ue8m0<0u, 0u, 3u>(d0[1][ns0+3u], d1[1][ns0+3u], d2[1][ns0+3u], d3[1][ns0+3u], a0[1], a1[1], a2[1], a3[1], bh2, bh3, sfa1, sfb_hi);
                    m5_ldmatrix_x4(bh0, bh1, bh2, bh3, &sm.u.p.s_x_hi[xs_cur][ra][m5_swiz_mxf4_c4(ra, 2u + ldm_c4_b)]);
                    mma_m16n8k64_mxf4_ue8m0<0u, 0u, 2u>(d0[0][ns0+2u], d1[0][ns0+2u], d2[0][ns0+2u], d3[0][ns0+2u], a0[0], a1[0], a2[0], a3[0], bl0, bl1, sfa0, sfb_lo);
                    mma_m16n8k64_mxf4_ue8m0<0u, 0u, 3u>(d0[0][ns0+3u], d1[0][ns0+3u], d2[0][ns0+3u], d3[0][ns0+3u], a0[0], a1[0], a2[0], a3[0], bl2, bl3, sfa0, sfb_lo);
                    mma_m16n8k64_mxf4_ue8m0<0u, 0u, 2u>(d0[1][ns0+2u], d1[1][ns0+2u], d2[1][ns0+2u], d3[1][ns0+2u], a0[1], a1[1], a2[1], a3[1], bl0, bl1, sfa1, sfb_lo);
                    mma_m16n8k64_mxf4_ue8m0<0u, 0u, 3u>(d0[1][ns0+3u], d1[1][ns0+3u], d2[1][ns0+3u], d3[1][ns0+3u], a0[1], a1[1], a2[1], a3[1], bl2, bl3, sfa1, sfb_lo);
                } else {
                    m5_ldmatrix_x4(bh0, bh1, bh2, bh3, &sm.u.p.s_x_hi[xs_cur][ra][m5_swiz_mxf4_c4(ra, 2u + ldm_c4_b)]);
                }

                /* k_half = 1 (B=2) */
                m5_ldmatrix_x4(a0[0], a1[0], a2[0], a3[0], &sm.u.p.s_w[st][ldm_w_row0 +  0u][m5_swiz_mxf4_c4(ldm_w_row0 +  0u, 2u + ldm_w_c4)]);
                m5_ldmatrix_x4(a0[1], a1[1], a2[1], a3[1], &sm.u.p.s_w[st][ldm_w_row0 + 16u][m5_swiz_mxf4_c4(ldm_w_row0 + 16u, 2u + ldm_w_c4)]);
                m5_ldmatrix_x4(bl0, bl1, bl2, bl3, &sm.u.p.s_x_lo[xs_cur][ra][m5_swiz_mxf4_c4(ra, 2u + ldm_c4_b)]);
                mma_m16n8k64_mxf4_ue8m0<2u, 2u, 0u>(d0[0][ns0+0u], d1[0][ns0+0u], d2[0][ns0+0u], d3[0][ns0+0u], a0[0], a1[0], a2[0], a3[0], bh0, bh1, sfa0, sfb_hi);
                mma_m16n8k64_mxf4_ue8m0<2u, 2u, 1u>(d0[0][ns0+1u], d1[0][ns0+1u], d2[0][ns0+1u], d3[0][ns0+1u], a0[0], a1[0], a2[0], a3[0], bh2, bh3, sfa0, sfb_hi);
                mma_m16n8k64_mxf4_ue8m0<2u, 2u, 0u>(d0[1][ns0+0u], d1[1][ns0+0u], d2[1][ns0+0u], d3[1][ns0+0u], a0[1], a1[1], a2[1], a3[1], bh0, bh1, sfa1, sfb_hi);
                mma_m16n8k64_mxf4_ue8m0<2u, 2u, 1u>(d0[1][ns0+1u], d1[1][ns0+1u], d2[1][ns0+1u], d3[1][ns0+1u], a0[1], a1[1], a2[1], a3[1], bh2, bh3, sfa1, sfb_hi);
                if (has_rb) m5_ldmatrix_x4(bh0, bh1, bh2, bh3, &sm.u.p.s_x_hi[xs_cur][rb][m5_swiz_mxf4_c4(rb, 2u + ldm_c4_b)]);
                mma_m16n8k64_mxf4_ue8m0<2u, 2u, 0u>(d0[0][ns0+0u], d1[0][ns0+0u], d2[0][ns0+0u], d3[0][ns0+0u], a0[0], a1[0], a2[0], a3[0], bl0, bl1, sfa0, sfb_lo);
                mma_m16n8k64_mxf4_ue8m0<2u, 2u, 1u>(d0[0][ns0+1u], d1[0][ns0+1u], d2[0][ns0+1u], d3[0][ns0+1u], a0[0], a1[0], a2[0], a3[0], bl2, bl3, sfa0, sfb_lo);
                mma_m16n8k64_mxf4_ue8m0<2u, 2u, 0u>(d0[1][ns0+0u], d1[1][ns0+0u], d2[1][ns0+0u], d3[1][ns0+0u], a0[1], a1[1], a2[1], a3[1], bl0, bl1, sfa1, sfb_lo);
                mma_m16n8k64_mxf4_ue8m0<2u, 2u, 1u>(d0[1][ns0+1u], d1[1][ns0+1u], d2[1][ns0+1u], d3[1][ns0+1u], a0[1], a1[1], a2[1], a3[1], bl2, bl3, sfa1, sfb_lo);
                if (has_rb) {
                    m5_ldmatrix_x4(bl0, bl1, bl2, bl3, &sm.u.p.s_x_lo[xs_cur][rb][m5_swiz_mxf4_c4(rb, 2u + ldm_c4_b)]);
                    mma_m16n8k64_mxf4_ue8m0<2u, 2u, 2u>(d0[0][ns0+2u], d1[0][ns0+2u], d2[0][ns0+2u], d3[0][ns0+2u], a0[0], a1[0], a2[0], a3[0], bh0, bh1, sfa0, sfb_hi);
                    mma_m16n8k64_mxf4_ue8m0<2u, 2u, 3u>(d0[0][ns0+3u], d1[0][ns0+3u], d2[0][ns0+3u], d3[0][ns0+3u], a0[0], a1[0], a2[0], a3[0], bh2, bh3, sfa0, sfb_hi);
                    mma_m16n8k64_mxf4_ue8m0<2u, 2u, 2u>(d0[1][ns0+2u], d1[1][ns0+2u], d2[1][ns0+2u], d3[1][ns0+2u], a0[1], a1[1], a2[1], a3[1], bh0, bh1, sfa1, sfb_hi);
                    mma_m16n8k64_mxf4_ue8m0<2u, 2u, 3u>(d0[1][ns0+3u], d1[1][ns0+3u], d2[1][ns0+3u], d3[1][ns0+3u], a0[1], a1[1], a2[1], a3[1], bh2, bh3, sfa1, sfb_hi);
                    mma_m16n8k64_mxf4_ue8m0<2u, 2u, 2u>(d0[0][ns0+2u], d1[0][ns0+2u], d2[0][ns0+2u], d3[0][ns0+2u], a0[0], a1[0], a2[0], a3[0], bl0, bl1, sfa0, sfb_lo);
                    mma_m16n8k64_mxf4_ue8m0<2u, 2u, 3u>(d0[0][ns0+3u], d1[0][ns0+3u], d2[0][ns0+3u], d3[0][ns0+3u], a0[0], a1[0], a2[0], a3[0], bl2, bl3, sfa0, sfb_lo);
                    mma_m16n8k64_mxf4_ue8m0<2u, 2u, 2u>(d0[1][ns0+2u], d1[1][ns0+2u], d2[1][ns0+2u], d3[1][ns0+2u], a0[1], a1[1], a2[1], a3[1], bl0, bl1, sfa1, sfb_lo);
                    mma_m16n8k64_mxf4_ue8m0<2u, 2u, 3u>(d0[1][ns0+3u], d1[1][ns0+3u], d2[1][ns0+3u], d3[1][ns0+3u], a0[1], a1[1], a2[1], a3[1], bl2, bl3, sfa1, sfb_lo);
                }
            }
            xs_cur = next_xs;
        }
        st = st1;
    }
    __syncthreads();
    if (tid == 0u) {
        sm.s_is_last = (x_2t_disc_lines > 0u &&
                        m5_atom_global_acq_rel_add_u32(&d_num_tiles[1], 1u) == (gridDim.x * sm.s_num_tiles - 1u)) ? 1u : 0u;
    }
    m5_pdl_signal(pdl_flags);

    const float inv_clamp = (clamp_val > 0.0f) ? fast_rcp_f32(clamp_val) : 0.0f;
    #pragma unroll
    for (uint32_t hb = 0u; hb < 2u; ++hb) {
        if (hb >= active_hb) break;
        #pragma unroll
        for (uint32_t q = 0u; q < 4u; ++q) {
            const uint32_t ns = (hb << 2) + q;
            const uint32_t ta = (hb << 6) + (wn << 5) + q * 8u + tid4 * 2u;
            const uint32_t tb = ta + 1u;
            if (ta < batch) {
                const float rw = sm.s_w_rt[ta];
                m5_moe_clamped_relu2_pair_rw(d0[0][ns], d2[0][ns], clamp_val, inv_clamp, rw,
                                             sm.u.out_bf16[ta][lr0_0], sm.u.out_bf16[ta][lr0_0 + 8u]);
                m5_moe_clamped_relu2_pair_rw(d0[1][ns], d2[1][ns], clamp_val, inv_clamp, rw,
                                             sm.u.out_bf16[ta][lr0_0 + 16u], sm.u.out_bf16[ta][lr0_0 + 24u]);
            }
            if (tb < batch) {
                const float rw = sm.s_w_rt[tb];
                m5_moe_clamped_relu2_pair_rw(d1[0][ns], d3[0][ns], clamp_val, inv_clamp, rw,
                                             sm.u.out_bf16[tb][lr0_0], sm.u.out_bf16[tb][lr0_0 + 8u]);
                m5_moe_clamped_relu2_pair_rw(d1[1][ns], d3[1][ns], clamp_val, inv_clamp, rw,
                                             sm.u.out_bf16[tb][lr0_0 + 16u], sm.u.out_bf16[tb][lr0_0 + 24u]);
            }
        }
    }
    __syncthreads();

    const uint32_t tok_start = sm.s_tok_start;
    const bool     use_st_cs = (band_l2_hot == 0u) && (tok_start + 8192u < P_total);
    const bool     interl_ch = ((batch & 3u) == 0u);
    const uint32_t q_b4      = tid & 3u;
    #pragma unroll 1
    for (uint32_t pass = 0u; pass < 2u; ++pass) {
        const uint32_t q_tok = pass * 64u + (tid >> 2);
        if (pass == 1u && batch <= 64u) break;
        uint4   q_hi  = make_uint4(0u, 0u, 0u, 0u);
        uint8_t sf_hi = 0u;
        if (q_tok < batch) {
            const uint4* src_u4 = reinterpret_cast<const uint4*>(&sm.u.out_bf16[q_tok][q_b4 * 32u]);
            const uint4  u0 = src_u4[0], u1 = src_u4[1], u2 = src_u4[2], u3 = src_u4[3];
            const uint32_t mall = m5_bf16x2_max(
                m5_bf16x2_max(m5_bf16x2_max(m5_bf16x2_max(u0.x, u0.y), m5_bf16x2_max(u0.z, u0.w)),
                              m5_bf16x2_max(m5_bf16x2_max(u1.x, u1.y), m5_bf16x2_max(u1.z, u1.w))),
                m5_bf16x2_max(m5_bf16x2_max(m5_bf16x2_max(u2.x, u2.y), m5_bf16x2_max(u2.z, u2.w)),
                              m5_bf16x2_max(m5_bf16x2_max(u3.x, u3.y), m5_bf16x2_max(u3.z, u3.w))));
            const float bmax = fmaxf(bf16x2_lo_f32(mall), bf16x2_hi_f32(mall));
            if (bmax > 0.0f) {
                float sc_hi, inv_hi;
                sf_hi = m5_amax_to_ue8m0_div6(bmax, sc_hi, inv_hi);
                auto pack8 = [&](const uint4& u) __attribute__((always_inline)) -> uint32_t {
                    return m5_f32x8_to_e2m1x8(
                        bf16x2_lo_f32(u.x) * inv_hi, bf16x2_hi_f32(u.x) * inv_hi,
                        bf16x2_lo_f32(u.y) * inv_hi, bf16x2_hi_f32(u.y) * inv_hi,
                        bf16x2_lo_f32(u.z) * inv_hi, bf16x2_hi_f32(u.z) * inv_hi,
                        bf16x2_lo_f32(u.w) * inv_hi, bf16x2_hi_f32(u.w) * inv_hi);
                };
                q_hi = make_uint4(pack8(u0), pack8(u1), pack8(u2), pack8(u3));
            }
        }
        const uint32_t hi_u = (uint32_t)sf_hi;
        const uint32_t h01  = hi_u | (__shfl_xor_sync(0xffffffffu, hi_u, 1) << 8);
        const uint32_t h03  = h01  | (__shfl_xor_sync(0xffffffffu, h01,  2) << 16);
        if (q_tok < batch) {
            uint8_t* const tbase = mid_1t_bytes + (size_t)tok_start * mid_row_stride;
            const size_t   c_off = (size_t)blockIdx.x * (size_t)batch;
            uint8_t* const qdst  = tbase + c_off * (interl_ch ? 68u : 64u) + (size_t)q_tok * 64u + (size_t)q_b4 * 16u;
            uint8_t* const sfdst = tbase + (size_t)batch * (interl_ch ? 64u : (inter_dim >> 1))
                                 + c_off * (interl_ch ? 68u : 4u) + (size_t)q_tok * 4u;
            if (use_st_cs) {
                m5_st_cs_u4(qdst, q_hi);
                if (q_b4 == 0u) m5_st_cs_u32(sfdst, h03);
            } else {
                *reinterpret_cast<uint4*>(qdst) = q_hi;
                if (q_b4 == 0u) *reinterpret_cast<uint32_t*>(sfdst) = h03;
            }
        }
    }
    if (sm.s_is_last && ((((uintptr_t)x_q_2t) & 127u) == 0u)) {
        #pragma unroll 4
        for (uint32_t li = tid; li < x_2t_disc_lines; li += 256u) {
            l2_discard_128b(x_q_2t + (size_t)li * 128u);
        }
    }
#else
    (void)tmapW; (void)tmapW_keep; (void)x_q_2t; (void)x_sf_2t; (void)up_scale; (void)d_tiles; (void)d_num_tiles;
    (void)d_sorted_tok; (void)d_sorted_w; (void)mid_1t_bytes; (void)latent_dim; (void)inter_dim;
    (void)mid_row_stride; (void)P_total; (void)x_2t_disc_lines; (void)clamp_val; (void)pdl_flags;
#endif
}

/* Stage 1 (1-Term MXFP4 OMMA.SF.16864, 3-stage Early-TMA 2-CTA/SM BM=128):
 * Halves cp.async X loads (1x 16B/thread for all 64 tokens!), drops s_x_lo, 3-stage s_w[3] + Dual-TMA,
 * halves ldmatrix_x4 X loads, and halves OMMA.SF.16864 count (STACK:0 LOCAL:0). */
__global__ void __launch_bounds__(256, 2) k_m5_moe_mxfp4_up_tma64_2cta_bm128_1term(
    const __grid_constant__ CUtensorMap tmapW,
    const __grid_constant__ CUtensorMap tmapW_keep,
    const uint8_t* __restrict__ x_q_1t,
    const uint8_t* __restrict__ x_sf_1t,
    const uint8_t* __restrict__ up_scale,
    const M5MoeTileMeta* __restrict__ d_tiles,
    uint32_t* __restrict__ d_num_tiles,
    const int32_t* __restrict__ d_sorted_tok,
    const float* __restrict__ d_sorted_w,
    uint8_t* __restrict__ mid_1t_bytes,
    uint32_t latent_dim,
    uint32_t inter_dim,
    uint32_t mid_row_stride,
    uint32_t P_total,
    uint32_t x_1t_disc_lines,
    float clamp_val,
    uint32_t pdl_flags = 0u,
    uint32_t tile_base = 0u,
    uint32_t band_l2_hot = 0u)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    const uint32_t tid = threadIdx.x;
    extern __shared__ __align__(1024) uint8_t dsm[];
    struct Sm1 {
        union {
            struct {
                alignas(128) uint4    s_w[3][128][4];      /* 24,576 B (3-stage SWIZZLE_64B) */
                alignas(128) uint4    s_x_hi[2][64][4];    /*  8,192 B */
                alignas(16)  uint32_t s_x_sf[2][64];       /*    512 B */
                alignas(16)  uint32_t s_wsb[1024];         /*  4,096 B */
            } p;
            alignas(128) __nv_bfloat16 out_bf16[128][136]; /* 34,816 B */
        } u;
        uint32_t s_toks[128];
        float    s_w_rt[128];
        uint32_t s_gw_row0;
        uint32_t s_tok_start;
        uint32_t s_is_last;
        uint32_t s_num_tiles;
        uint32_t s_evict_w;
        uint64_t s_w_pol;
        uint64_t mb[3];
    };
    static_assert(sizeof(Sm1) <= M5_MOE_UP_TMA64_SMEM, "MoE Up 1T 3S SMEM exceeds 2-CTA/SM budget");
    Sm1& sm = *reinterpret_cast<Sm1*>(dsm);

    if (tid == 0u) {
        m5_mbar_init(&sm.mb[0], 1u);
        m5_mbar_init(&sm.mb[1], 1u);
        m5_mbar_init(&sm.mb[2], 1u);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    m5_pdl_wait(pdl_flags);

    const uint32_t num_tiles = m5_pdl_ld_u32(&d_num_tiles[0]);
    const uint32_t tile_id   = tile_base + blockIdx.y;
    if (tile_id >= num_tiles) {
        m5_pdl_signal(pdl_flags);
        return;
    }

    uint32_t e, batch, tok_start_init;
    bool evict_w;
    m5_moe_load_tile_meta(&d_tiles[tile_id], e, evict_w, batch, tok_start_init);

    const uint32_t warp   = tid >> 5;
    const uint32_t lane   = tid & 31u;
    const uint32_t wm     = warp >> 1;
    const uint32_t wn     = warp & 1u;
    const uint32_t gid    = lane >> 2;
    const uint32_t tid4   = lane & 3u;
    const uint32_t n_k128 = latent_dim >> 7;

    if (tid == 0u) {
        sm.s_gw_row0   = e * inter_dim + blockIdx.x * 128u;
        sm.s_tok_start = tok_start_init;
        sm.s_num_tiles = num_tiles;
        sm.s_evict_w   = evict_w ? 1u : 0u;
        sm.s_w_pol     = m5_l2_policy_for_tile(evict_w);
    }
    __syncthreads();
    auto issue_w = [&](uint32_t st, uint32_t k128) {
        if (tid == 0u) {
            m5_mbar_expect_tx(&sm.mb[st], 8192u);
            const CUtensorMap* tm = sm.s_evict_w ? &tmapW : &tmapW_keep;
            m5_tma_load_2d_hint(&sm.u.p.s_w[st][0][0], tm, &sm.mb[st],
                                (int32_t)(k128 << 6), (int32_t)sm.s_gw_row0, sm.s_w_pol);
        }
    };
    if (n_k128 > 0u) issue_w(0u, 0u);
    if (n_k128 > 1u) issue_w(1u, 1u);

    if (tid < 128u) {
        if (tid < batch) {
            sm.s_toks[tid] = m5_pdl_ld_u32(reinterpret_cast<const uint32_t*>(&d_sorted_tok[tok_start_init + tid]));
            sm.s_w_rt[tid] = pdl_load_dep_f32(&d_sorted_w[tok_start_init + tid]);
        } else {
            sm.s_toks[tid] = 0u;
            sm.s_w_rt[tid] = 0.0f;
        }
    }

    {
        const uint32_t row_base = blockIdx.x * 128u;
        const uint64_t w_pol    = sm.s_w_pol;
        const size_t   scale_j  = (size_t)(latent_dim >> 5);
        const uint8_t* w_sb     = up_scale + (size_t)e * inter_dim * scale_j;
        if (scale_j == 24u && (row_base + 128u <= inter_dim) && ((((uintptr_t)w_sb) & 31u) == 0u)) {
            if (tid < 96u) {
                uint4 lo, hi;
                m5_ld_pol_256b(w_sb + (size_t)row_base * 24u + (size_t)tid * 32u, w_pol, lo, hi);
                uint4* dst = reinterpret_cast<uint4*>(sm.u.p.s_wsb) + tid * 2u;
                dst[0] = lo; dst[1] = hi;
            }
        } else {
            const bool     w_al4 = ((((uintptr_t)w_sb) & 3u) == 0u);
            const uint32_t n_u32 = 128u * n_k128;
            for (uint32_t idx = tid; idx < n_u32; idx += 256u) {
                const uint32_t rr    = idx / n_k128;
                const uint32_t cc    = idx - rr * n_k128;
                const uint32_t g_row = row_base + rr;
                uint32_t v = 0u;
                if (g_row < inter_dim) {
                    const uint8_t* p = w_sb + (size_t)g_row * scale_j + (size_t)cc * 4u;
                    v = w_al4 ? m5_ld_pol_u32(p, w_pol)
                              : ((uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24));
                }
                sm.u.p.s_wsb[idx] = v;
            }
        }
    }
    __syncthreads();

    auto issue_x64 = [&](uint32_t xs, uint32_t k128_idx, uint32_t tok_base) {
        const uint32_t x_tloc = tid >> 2; /* 0..63 */
        const uint32_t x_c4   = tid & 3u; /* 0..3 */
        const uint32_t tl     = tok_base + x_tloc;
        void* d0 = (void*)&sm.u.p.s_x_hi[xs][x_tloc][m5_swiz_mxf4_c4(x_tloc, x_c4)];
        if ((tl & ~15u) < batch) {
            cp_async_ca_16(
                d0,
                (tl < batch) ? (x_q_1t + (size_t)sm.s_toks[tl] * (size_t)(latent_dim >> 1) +
                                ((size_t)k128_idx << 6) + (size_t)x_c4 * 16u)
                             : x_q_1t,
                (tl < batch) ? 16 : 0);
        }
        if (tid < 64u && ((tok_base + tid) & ~15u) < batch) {
            const uint32_t tsf = tok_base + tid;
            m5_cp_async_ca_4(
                &sm.u.p.s_x_sf[xs][tid],
                (tsf < batch) ? (x_sf_1t + (size_t)sm.s_toks[tsf] * (size_t)(latent_dim >> 5) +
                                 ((size_t)k128_idx << 2))
                              : x_sf_1t,
                (tsf < batch) ? 4 : 0);
        }
        cp_async_commit();
    };

    float d0[2][8], d1[2][8], d2[2][8], d3[2][8];
    #pragma unroll
    for (int im = 0; im < 2; ++im) {
        #pragma unroll
        for (int ns = 0; ns < 8; ++ns) { d0[im][ns] = 0.0f; d1[im][ns] = 0.0f; d2[im][ns] = 0.0f; d3[im][ns] = 0.0f; }
    }

    const uint32_t ldm_w_row0  = wm * 32u + (lane & 15u);
    const uint32_t ldm_w_c4    = (lane >> 4) & 1u;
    const uint32_t ldm_tok_off = ((lane >> 4) * 8u) + (lane & 7u);
    const uint32_t ldm_c4_b    = (lane >> 3) & 1u;
    const uint32_t lr0_0       = wm * 32u + gid;
    const uint32_t active_hb   = (batch + 63u) >> 6;

    if (n_k128 > 0u) issue_x64(0u, 0u, 0u);
    uint32_t ph_mask = 0u, xs_cur = 0u, st = 0u;
    #pragma unroll 1
    for (uint32_t k128 = 0u; k128 < n_k128; ++k128) {
        const uint32_t st1 = (st == 2u) ? 0u : (st + 1u);
        const uint32_t st2 = (st1 == 2u) ? 0u : (st1 + 1u);
        m5_mbar_wait(&sm.mb[st], (ph_mask >> st) & 1u);
        ph_mask ^= (1u << st);

        const uint32_t lr_sf0 = lr0_0 + ((tid4 & 1u) ? 8u : 0u);
        const uint32_t lr_sf1 = lr_sf0 + 16u;
        const uint32_t sfa0   = (tid4 < 2u) ? sm.u.p.s_wsb[lr_sf0 * n_k128 + k128] : 0u;
        const uint32_t sfa1   = (tid4 < 2u) ? sm.u.p.s_wsb[lr_sf1 * n_k128 + k128] : 0u;

        #pragma unroll
        for (uint32_t hb = 0u; hb < 2u; ++hb) {
            if (hb >= active_hb) break;
            const bool     has_next_x = (hb + 1u < active_hb) || (k128 + 1u < n_k128);
            const uint32_t next_xs    = xs_cur ^ 1u;
            m5_cp_async_wait<0>();
            __syncthreads();
            if (hb == 0u && k128 + 2u < n_k128) {
                issue_w(st2, k128 + 2u);
            }
            if (has_next_x) {
                if (hb + 1u < active_hb) issue_x64(next_xs, k128, (hb + 1u) << 6);
                else                     issue_x64(next_xs, k128 + 1u, 0u);
            }

            const uint32_t tok_q4 = (hb << 6) + (wn << 5);
            if (tok_q4 < batch) {
                const uint32_t ns0    = hb << 2;
                const bool     sv     = (tid4 < 2u || tok_q4 + 16u < batch);
                const uint32_t sf_idx = (wn << 5) + tid4 * 8u + gid;
                const uint32_t sfb_hi = sv ? sm.u.p.s_x_sf[xs_cur][sf_idx] : 0u;
                const uint32_t ra     = (wn << 5) + ldm_tok_off;
                const uint32_t rb     = ra + 16u;
                const bool     has_rb = (tok_q4 + 16u < batch);
                uint32_t a0[2], a1[2], a2[2], a3[2], bh0, bh1, bh2, bh3, nb0, nb1, nb2, nb3;

                /* k_half = 0 (B=0) */
                m5_ldmatrix_x4(a0[0], a1[0], a2[0], a3[0], &sm.u.p.s_w[st][ldm_w_row0 +  0u][m5_swiz_mxf4_c4(ldm_w_row0 +  0u, ldm_w_c4)]);
                m5_ldmatrix_x4(a0[1], a1[1], a2[1], a3[1], &sm.u.p.s_w[st][ldm_w_row0 + 16u][m5_swiz_mxf4_c4(ldm_w_row0 + 16u, ldm_w_c4)]);
                m5_ldmatrix_x4(bh0, bh1, bh2, bh3, &sm.u.p.s_x_hi[xs_cur][ra][m5_swiz_mxf4_c4(ra, ldm_c4_b)]);
                if (has_rb) m5_ldmatrix_x4(nb0, nb1, nb2, nb3, &sm.u.p.s_x_hi[xs_cur][rb][m5_swiz_mxf4_c4(rb, ldm_c4_b)]);
                mma_m16n8k64_mxf4_ue8m0<0u, 0u, 0u>(d0[0][ns0+0u], d1[0][ns0+0u], d2[0][ns0+0u], d3[0][ns0+0u], a0[0], a1[0], a2[0], a3[0], bh0, bh1, sfa0, sfb_hi);
                mma_m16n8k64_mxf4_ue8m0<0u, 0u, 1u>(d0[0][ns0+1u], d1[0][ns0+1u], d2[0][ns0+1u], d3[0][ns0+1u], a0[0], a1[0], a2[0], a3[0], bh2, bh3, sfa0, sfb_hi);
                mma_m16n8k64_mxf4_ue8m0<0u, 0u, 0u>(d0[1][ns0+0u], d1[1][ns0+0u], d2[1][ns0+0u], d3[1][ns0+0u], a0[1], a1[1], a2[1], a3[1], bh0, bh1, sfa1, sfb_hi);
                mma_m16n8k64_mxf4_ue8m0<0u, 0u, 1u>(d0[1][ns0+1u], d1[1][ns0+1u], d2[1][ns0+1u], d3[1][ns0+1u], a0[1], a1[1], a2[1], a3[1], bh2, bh3, sfa1, sfb_hi);
                m5_ldmatrix_x4(bh0, bh1, bh2, bh3, &sm.u.p.s_x_hi[xs_cur][ra][m5_swiz_mxf4_c4(ra, 2u + ldm_c4_b)]);
                if (has_rb) {
                    mma_m16n8k64_mxf4_ue8m0<0u, 0u, 2u>(d0[0][ns0+2u], d1[0][ns0+2u], d2[0][ns0+2u], d3[0][ns0+2u], a0[0], a1[0], a2[0], a3[0], nb0, nb1, sfa0, sfb_hi);
                    mma_m16n8k64_mxf4_ue8m0<0u, 0u, 3u>(d0[0][ns0+3u], d1[0][ns0+3u], d2[0][ns0+3u], d3[0][ns0+3u], a0[0], a1[0], a2[0], a3[0], nb2, nb3, sfa0, sfb_hi);
                    mma_m16n8k64_mxf4_ue8m0<0u, 0u, 2u>(d0[1][ns0+2u], d1[1][ns0+2u], d2[1][ns0+2u], d3[1][ns0+2u], a0[1], a1[1], a2[1], a3[1], nb0, nb1, sfa1, sfb_hi);
                    mma_m16n8k64_mxf4_ue8m0<0u, 0u, 3u>(d0[1][ns0+3u], d1[1][ns0+3u], d2[1][ns0+3u], d3[1][ns0+3u], a0[1], a1[1], a2[1], a3[1], nb2, nb3, sfa1, sfb_hi);
                }

                /* k_half = 1 (B=2) */
                m5_ldmatrix_x4(a0[0], a1[0], a2[0], a3[0], &sm.u.p.s_w[st][ldm_w_row0 +  0u][m5_swiz_mxf4_c4(ldm_w_row0 +  0u, 2u + ldm_w_c4)]);
                m5_ldmatrix_x4(a0[1], a1[1], a2[1], a3[1], &sm.u.p.s_w[st][ldm_w_row0 + 16u][m5_swiz_mxf4_c4(ldm_w_row0 + 16u, 2u + ldm_w_c4)]);
                if (has_rb) m5_ldmatrix_x4(nb0, nb1, nb2, nb3, &sm.u.p.s_x_hi[xs_cur][rb][m5_swiz_mxf4_c4(rb, 2u + ldm_c4_b)]);
                mma_m16n8k64_mxf4_ue8m0<2u, 2u, 0u>(d0[0][ns0+0u], d1[0][ns0+0u], d2[0][ns0+0u], d3[0][ns0+0u], a0[0], a1[0], a2[0], a3[0], bh0, bh1, sfa0, sfb_hi);
                mma_m16n8k64_mxf4_ue8m0<2u, 2u, 1u>(d0[0][ns0+1u], d1[0][ns0+1u], d2[0][ns0+1u], d3[0][ns0+1u], a0[0], a1[0], a2[0], a3[0], bh2, bh3, sfa0, sfb_hi);
                mma_m16n8k64_mxf4_ue8m0<2u, 2u, 0u>(d0[1][ns0+0u], d1[1][ns0+0u], d2[1][ns0+0u], d3[1][ns0+0u], a0[1], a1[1], a2[1], a3[1], bh0, bh1, sfa1, sfb_hi);
                mma_m16n8k64_mxf4_ue8m0<2u, 2u, 1u>(d0[1][ns0+1u], d1[1][ns0+1u], d2[1][ns0+1u], d3[1][ns0+1u], a0[1], a1[1], a2[1], a3[1], bh2, bh3, sfa1, sfb_hi);
                if (has_rb) {
                    mma_m16n8k64_mxf4_ue8m0<2u, 2u, 2u>(d0[0][ns0+2u], d1[0][ns0+2u], d2[0][ns0+2u], d3[0][ns0+2u], a0[0], a1[0], a2[0], a3[0], nb0, nb1, sfa0, sfb_hi);
                    mma_m16n8k64_mxf4_ue8m0<2u, 2u, 3u>(d0[0][ns0+3u], d1[0][ns0+3u], d2[0][ns0+3u], d3[0][ns0+3u], a0[0], a1[0], a2[0], a3[0], nb2, nb3, sfa0, sfb_hi);
                    mma_m16n8k64_mxf4_ue8m0<2u, 2u, 2u>(d0[1][ns0+2u], d1[1][ns0+2u], d2[1][ns0+2u], d3[1][ns0+2u], a0[1], a1[1], a2[1], a3[1], nb0, nb1, sfa1, sfb_hi);
                    mma_m16n8k64_mxf4_ue8m0<2u, 2u, 3u>(d0[1][ns0+3u], d1[1][ns0+3u], d2[1][ns0+3u], d3[1][ns0+3u], a0[1], a1[1], a2[1], a3[1], nb2, nb3, sfa1, sfb_hi);
                }
            }
            xs_cur = next_xs;
        }
        st = st1;
    }
    __syncthreads();
    if (tid == 0u) {
        sm.s_is_last = (x_1t_disc_lines > 0u &&
                        m5_atom_global_acq_rel_add_u32(&d_num_tiles[1], 1u) == (gridDim.x * sm.s_num_tiles - 1u)) ? 1u : 0u;
    }
    m5_pdl_signal(pdl_flags);

    const float inv_clamp = (clamp_val > 0.0f) ? fast_rcp_f32(clamp_val) : 0.0f;
    #pragma unroll
    for (uint32_t hb = 0u; hb < 2u; ++hb) {
        if (hb >= active_hb) break;
        #pragma unroll
        for (uint32_t q = 0u; q < 4u; ++q) {
            const uint32_t ns = (hb << 2) + q;
            const uint32_t ta = (hb << 6) + (wn << 5) + q * 8u + tid4 * 2u;
            const uint32_t tb = ta + 1u;
            if (ta < batch) {
                const float rw = sm.s_w_rt[ta];
                m5_moe_clamped_relu2_pair_rw(d0[0][ns], d2[0][ns], clamp_val, inv_clamp, rw,
                                             sm.u.out_bf16[ta][lr0_0], sm.u.out_bf16[ta][lr0_0 + 8u]);
                m5_moe_clamped_relu2_pair_rw(d0[1][ns], d2[1][ns], clamp_val, inv_clamp, rw,
                                             sm.u.out_bf16[ta][lr0_0 + 16u], sm.u.out_bf16[ta][lr0_0 + 24u]);
            }
            if (tb < batch) {
                const float rw = sm.s_w_rt[tb];
                m5_moe_clamped_relu2_pair_rw(d1[0][ns], d3[0][ns], clamp_val, inv_clamp, rw,
                                             sm.u.out_bf16[tb][lr0_0], sm.u.out_bf16[tb][lr0_0 + 8u]);
                m5_moe_clamped_relu2_pair_rw(d1[1][ns], d3[1][ns], clamp_val, inv_clamp, rw,
                                             sm.u.out_bf16[tb][lr0_0 + 16u], sm.u.out_bf16[tb][lr0_0 + 24u]);
            }
        }
    }
    __syncthreads();

    const uint32_t tok_start = sm.s_tok_start;
    const bool     use_st_cs = (band_l2_hot == 0u) && (tok_start + 8192u < P_total);
    const bool     interl_ch = ((batch & 3u) == 0u);
    const uint32_t q_b4      = tid & 3u;
    #pragma unroll 1
    for (uint32_t pass = 0u; pass < 2u; ++pass) {
        const uint32_t q_tok = pass * 64u + (tid >> 2);
        if (pass == 1u && batch <= 64u) break;
        uint4   q_hi  = make_uint4(0u, 0u, 0u, 0u);
        uint8_t sf_hi = 0u;
        if (q_tok < batch) {
            const uint4* src_u4 = reinterpret_cast<const uint4*>(&sm.u.out_bf16[q_tok][q_b4 * 32u]);
            const uint4  u0 = src_u4[0], u1 = src_u4[1], u2 = src_u4[2], u3 = src_u4[3];
            const uint32_t mall = m5_bf16x2_max(
                m5_bf16x2_max(m5_bf16x2_max(m5_bf16x2_max(u0.x, u0.y), m5_bf16x2_max(u0.z, u0.w)),
                              m5_bf16x2_max(m5_bf16x2_max(u1.x, u1.y), m5_bf16x2_max(u1.z, u1.w))),
                m5_bf16x2_max(m5_bf16x2_max(m5_bf16x2_max(u2.x, u2.y), m5_bf16x2_max(u2.z, u2.w)),
                              m5_bf16x2_max(m5_bf16x2_max(u3.x, u3.y), m5_bf16x2_max(u3.z, u3.w))));
            const float bmax = fmaxf(bf16x2_lo_f32(mall), bf16x2_hi_f32(mall));
            if (bmax > 0.0f) {
                float sc_hi, inv_hi;
                sf_hi = m5_amax_to_ue8m0_div6(bmax, sc_hi, inv_hi);
                auto pack8 = [&](const uint4& u) __attribute__((always_inline)) -> uint32_t {
                    return m5_f32x8_to_e2m1x8(
                        bf16x2_lo_f32(u.x) * inv_hi, bf16x2_hi_f32(u.x) * inv_hi,
                        bf16x2_lo_f32(u.y) * inv_hi, bf16x2_hi_f32(u.y) * inv_hi,
                        bf16x2_lo_f32(u.z) * inv_hi, bf16x2_hi_f32(u.z) * inv_hi,
                        bf16x2_lo_f32(u.w) * inv_hi, bf16x2_hi_f32(u.w) * inv_hi);
                };
                q_hi = make_uint4(pack8(u0), pack8(u1), pack8(u2), pack8(u3));
            }
        }
        const uint32_t hi_u = (uint32_t)sf_hi;
        const uint32_t h01  = hi_u | (__shfl_xor_sync(0xffffffffu, hi_u, 1) << 8);
        const uint32_t h03  = h01  | (__shfl_xor_sync(0xffffffffu, h01,  2) << 16);
        if (q_tok < batch) {
            uint8_t* const tbase = mid_1t_bytes + (size_t)tok_start * mid_row_stride;
            const size_t   c_off = (size_t)blockIdx.x * (size_t)batch;
            uint8_t* const qdst  = tbase + c_off * (interl_ch ? 68u : 64u) + (size_t)q_tok * 64u + (size_t)q_b4 * 16u;
            uint8_t* const sfdst = tbase + (size_t)batch * (interl_ch ? 64u : (inter_dim >> 1))
                                 + c_off * (interl_ch ? 68u : 4u) + (size_t)q_tok * 4u;
            if (use_st_cs) {
                m5_st_cs_u4(qdst, q_hi);
                if (q_b4 == 0u) m5_st_cs_u32(sfdst, h03);
            } else {
                *reinterpret_cast<uint4*>(qdst) = q_hi;
                if (q_b4 == 0u) *reinterpret_cast<uint32_t*>(sfdst) = h03;
            }
        }
    }
    if (sm.s_is_last && ((((uintptr_t)x_q_1t) & 127u) == 0u)) {
        #pragma unroll 4
        for (uint32_t li = tid; li < x_1t_disc_lines; li += 256u) {
            l2_discard_128b(x_q_1t + (size_t)li * 128u);
        }
    }
#else
    (void)tmapW; (void)tmapW_keep; (void)x_q_1t; (void)x_sf_1t; (void)up_scale; (void)d_tiles; (void)d_num_tiles;
    (void)d_sorted_tok; (void)d_sorted_w; (void)mid_1t_bytes; (void)latent_dim; (void)inter_dim;
    (void)mid_row_stride; (void)P_total; (void)x_1t_disc_lines; (void)clamp_val; (void)pdl_flags;
#endif
}

__global__ void __launch_bounds__(256, 1) k_m5_moe_mxfp4_down_tma_bn256_bm128(
    const __grid_constant__ CUtensorMap tmapW,
    const uint8_t* __restrict__ mid_1t_bytes,
    const uint8_t* __restrict__ down_scale,
    M5MoeTileMeta* __restrict__ d_tiles,
    const uint32_t* __restrict__ d_num_tiles,
    const int32_t* __restrict__ d_sorted_tok,
    float* __restrict__ acc_scratch,
    uint32_t latent_dim,
    uint32_t inter_dim,
    uint32_t mid_row_stride,
    uint32_t pdl_flags = 0u,
    uint32_t band_tile_base = 0u,
    uint32_t band_tile_end = 0xffffffffu)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    const uint32_t num_tiles = m5_pdl_ld_u32(&d_num_tiles[0]);
    const uint32_t eff_end   = (band_tile_end < num_tiles) ? band_tile_end : num_tiles;
    if (band_tile_base + blockIdx.y >= eff_end) {
        m5_pdl_wait(pdl_flags);
        m5_pdl_signal(pdl_flags);
        return;
    }
    const uint32_t tile_id = eff_end - 1u - blockIdx.y;
    uint32_t e, batch, tok_start;
    bool evict_dummy;
    m5_moe_load_tile_meta(&d_tiles[tile_id], e, evict_dummy, batch, tok_start);
    uint32_t prev_ex = 0xffffffffu;
    if (tile_id > 0u) {
        const uint32_t pw = m5_pdl_ld_u32(reinterpret_cast<const uint32_t*>(&d_tiles[tile_id - 1u]));
        prev_ex = pw & 0x7fffu;
    }
    const bool evict_w = (tile_id == 0u) || (prev_ex != e);

    const uint32_t tid      = threadIdx.x;
    const uint32_t warp     = tid >> 5;
    const uint32_t lane     = tid & 31u;
    const uint32_t gid      = lane >> 2;
    const uint32_t tid4     = lane & 3u;
    const uint32_t row_base = blockIdx.x * 256u;
    const uint32_t g_w_row0 = e * latent_dim + row_base;

    extern __shared__ __align__(1024) uint8_t dsm[];
    struct Sm {
        union {
            struct {
                alignas(128) uint4    s_w[2][256][8];      /* 65,536 B */
                alignas(128) uint4    s_x_hi[2][128][4];   /* 16,384 B (FULL 128 toks!) */
                alignas(16)  uint32_t s_x_sf[2][128];      /*  1,024 B */
                alignas(16)  uint32_t s_wsb[256][8];       /*  8,192 B */
            } p;
            alignas(128) __nv_bfloat16 out_bf16[128][264]; /* 67,584 B */
        } u;
        uint32_t s_toks[128];
        uint32_t s_is_last;
        uint64_t mb[2];
    };
    Sm& sm = *reinterpret_cast<Sm*>(dsm);

    const uint64_t w_pol  = m5_l2_policy_for_tile(evict_w);
    const uint32_t n_k256 = inter_dim >> 8;

    if (tid == 0u) {
        m5_mbar_init(&sm.mb[0], 1u);
        m5_mbar_init(&sm.mb[1], 1u);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();
    auto issue_w = [&](uint32_t st, uint32_t k256) {
        if (tid == 0u) {
            m5_mbar_expect_tx(&sm.mb[st], 32768u);
            m5_tma_load_2d_hint(&sm.u.p.s_w[st][0][0],   &tmapW, &sm.mb[st], (int32_t)(k256 << 7), (int32_t)(g_w_row0 +   0u), w_pol);
            m5_tma_load_2d_hint(&sm.u.p.s_w[st][128][0], &tmapW, &sm.mb[st], (int32_t)(k256 << 7), (int32_t)(g_w_row0 + 128u), w_pol);
        }
    };
    if (n_k256 > 0u) issue_w(0u, 0u);
    if (tid < 128u) {
        sm.s_toks[tid] = (tid < batch)
            ? m5_pdl_ld_u32(reinterpret_cast<const uint32_t*>(&d_sorted_tok[tok_start + tid]))
            : 0u;
    }

    const size_t   scale_j     = (size_t)(inter_dim >> 5);
    const uint8_t* w_sb        = down_scale + (size_t)e * latent_dim * scale_j;
    const bool     fast_wsb    = ((scale_j & 31u) == 0u) && (row_base + 256u <= latent_dim) && ((((uintptr_t)w_sb) & 31u) == 0u);
    const uint32_t tot_u32_row = (uint32_t)(scale_j >> 2);
    const bool     wsb_al4     = ((((uintptr_t)w_sb) & 3u) == 0u);
    auto load_wsb_1024 = [&](uint32_t k_byte_off) __attribute__((always_inline)) {
        if (fast_wsb) {
            uint4 lo, hi;
            m5_ld_pol_256b(w_sb + (size_t)(row_base + tid) * scale_j + k_byte_off, w_pol, lo, hi);
            uint4* dst = reinterpret_cast<uint4*>(&sm.u.p.s_wsb[tid][0]);
            dst[0] = lo; dst[1] = hi;
        } else {
            const uint32_t k_u32_off = k_byte_off >> 2;
            const uint32_t chunk_u32 = (tot_u32_row - k_u32_off < 8u) ? (tot_u32_row - k_u32_off) : 8u;
            const uint32_t n_u32     = 256u * chunk_u32;
            for (uint32_t idx = tid; idx < n_u32; idx += 256u) {
                const uint32_t rr    = idx / chunk_u32;
                const uint32_t cc    = idx - rr * chunk_u32;
                const uint32_t g_row = row_base + rr;
                uint32_t v = 0u;
                if (g_row < latent_dim) {
                    const uint8_t* p = w_sb + (size_t)g_row * scale_j + k_byte_off + (size_t)cc * 4u;
                    v = wsb_al4 ? m5_ld_pol_u32(p, w_pol)
                                : ((uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24));
                }
                sm.u.p.s_wsb[rr][cc] = v;
            }
        }
    };
    load_wsb_1024(0u);
    __syncthreads();

    m5_pdl_wait(pdl_flags);

    const uint8_t* const tile_base       = mid_1t_bytes + (size_t)tok_start * mid_row_stride;
    const bool           interl_ch       = ((batch & 3u) == 0u);
    const size_t         q_chunk_stride  = (size_t)batch * (interl_ch ? 68u : 64u);
    const uint8_t* const sf_tile_base    = tile_base + (size_t)batch * (interl_ch ? 64u : (inter_dim >> 1));
    const size_t         sf_chunk_stride = (size_t)batch * (interl_ch ? 68u : 4u);
    const uint32_t       x_tloc          = tid >> 2;
    const uint32_t       x_c4            = tid & 3u;
    const uint32_t       tl1             = x_tloc + 64u;
    const uint32_t       sw0             = m5_swiz_mxf4_c4(x_tloc, x_c4);
    const uint32_t       sw1             = m5_swiz_mxf4_c4(tl1, x_c4);
    const size_t         q_off0          = (size_t)((x_tloc < batch) ? x_tloc : 0u) * 64u + (size_t)x_c4 * 16u;
    const size_t         q_off1          = (size_t)((tl1    < batch) ? tl1    : 0u) * 64u + (size_t)x_c4 * 16u;

    auto issue_x128 = [&](uint32_t xs, uint32_t k128) {
        const uint8_t* const q_src = tile_base + (size_t)k128 * q_chunk_stride;
        if ((x_tloc & ~15u) < batch)
            cp_async_ca_16(&sm.u.p.s_x_hi[xs][x_tloc][sw0], (x_tloc < batch) ? (q_src + q_off0) : tile_base, (x_tloc < batch) ? 16 : 0);
        if ((tl1 & ~15u) < batch)
            cp_async_ca_16(&sm.u.p.s_x_hi[xs][tl1][sw1],    (tl1    < batch) ? (q_src + q_off1) : tile_base, (tl1    < batch) ? 16 : 0);
        if (tid < 128u && (tid & ~15u) < batch)
            m5_cp_async_ca_4(&sm.u.p.s_x_sf[xs][tid], (tid < batch) ? (sf_tile_base + (size_t)k128 * sf_chunk_stride + (size_t)tid * 4u) : tile_base, (tid < batch) ? 4 : 0);
        cp_async_commit();
    };

    float d0[2][16], d1[2][16], d2[2][16], d3[2][16];
    #pragma unroll
    for (int im = 0; im < 2; ++im) {
        #pragma unroll
        for (int ns = 0; ns < 16; ++ns) { d0[im][ns] = 0.0f; d1[im][ns] = 0.0f; d2[im][ns] = 0.0f; d3[im][ns] = 0.0f; }
    }

    const uint32_t ldm_w_row0  = warp * 32u + (lane & 15u);
    const uint32_t ldm_w_c4    = (lane >> 4) & 1u;
    const uint32_t ldm_tok_off = ((lane >> 4) * 8u) + (lane & 7u);
    const uint32_t ldm_c4_b    = (lane >> 3) & 1u;
    const uint32_t lr_sf0      = warp * 32u + gid + ((tid4 & 1u) ? 8u : 0u);
    const uint32_t lr_sf1      = lr_sf0 + 16u;
    const bool     v_sf0       = (tid4 < 2u) && (row_base + lr_sf0 < latent_dim);
    const bool     v_sf1       = (tid4 < 2u) && (row_base + lr_sf1 < latent_dim);

    if (n_k256 > 0u) issue_x128(0u, 0u);
    uint32_t ph_mask = 0u;
    #pragma unroll 1
    for (uint32_t k256 = 0u; k256 < n_k256; ++k256) {
        if (k256 > 0u && (k256 & 3u) == 0u) { load_wsb_1024(k256 << 3); __syncthreads(); }
        const uint32_t st = k256 & 1u, st1 = st ^ 1u;
        if (k256 + 1u < n_k256) issue_w(st1, k256 + 1u);
        m5_mbar_wait(&sm.mb[st], (ph_mask >> st) & 1u);
        ph_mask ^= (1u << st);

        const uint32_t sf_base = (k256 & 3u) << 1;
        #pragma unroll
        for (uint32_t kh = 0u; kh < 2u; ++kh) {
            const uint32_t k128       = (k256 << 1) + kh;
            const uint32_t xs         = kh;
            const uint32_t next_xs    = kh ^ 1u;
            const bool     has_next_x = (kh == 0u) || (k256 + 1u < n_k256);
            m5_cp_async_wait<0>();
            __syncthreads();
            if (has_next_x) issue_x128(next_xs, k128 + 1u);

            const uint32_t sfa0 = v_sf0 ? sm.u.p.s_wsb[lr_sf0][sf_base + kh] : 0u;
            const uint32_t sfa1 = v_sf1 ? sm.u.p.s_wsb[lr_sf1][sf_base + kh] : 0u;
            uint32_t a0_0[2], a1_0[2], a2_0[2], a3_0[2], a0_1[2], a1_1[2], a2_1[2], a3_1[2];
            m5_ldmatrix_x4(a0_0[0], a1_0[0], a2_0[0], a3_0[0], &sm.u.p.s_w[st][ldm_w_row0 +  0u][m5_moe_swiz_128b_u4(ldm_w_row0 +  0u, kh * 4u + ldm_w_c4)]);
            m5_ldmatrix_x4(a0_0[1], a1_0[1], a2_0[1], a3_0[1], &sm.u.p.s_w[st][ldm_w_row0 + 16u][m5_moe_swiz_128b_u4(ldm_w_row0 + 16u, kh * 4u + ldm_w_c4)]);
            m5_ldmatrix_x4(a0_1[0], a1_1[0], a2_1[0], a3_1[0], &sm.u.p.s_w[st][ldm_w_row0 +  0u][m5_moe_swiz_128b_u4(ldm_w_row0 +  0u, kh * 4u + 2u + ldm_w_c4)]);
            m5_ldmatrix_x4(a0_1[1], a1_1[1], a2_1[1], a3_1[1], &sm.u.p.s_w[st][ldm_w_row0 + 16u][m5_moe_swiz_128b_u4(ldm_w_row0 + 16u, kh * 4u + 2u + ldm_w_c4)]);

            #pragma unroll
            for (int q4 = 0; q4 < 4; ++q4) {
                const uint32_t tok_q4 = (uint32_t)q4 * 32u;
                if (tok_q4 >= batch) break;
                const uint32_t ns0    = (uint32_t)q4 * 4u;
                const uint32_t sfb_hi = (tid4 < 2u || tok_q4 + 16u < batch) ? sm.u.p.s_x_sf[xs][tok_q4 + tid4 * 8u + gid] : 0u;
                const uint32_t ra     = tok_q4 + ldm_tok_off;
                const uint32_t rb     = ra + 16u;
                uint32_t b0, b1, b2, b3, nb0, nb1, nb2, nb3;
                m5_ldmatrix_x4(b0, b1, b2, b3,     &sm.u.p.s_x_hi[xs][ra][m5_swiz_mxf4_c4(ra, ldm_c4_b)]);
                m5_ldmatrix_x4(nb0, nb1, nb2, nb3, &sm.u.p.s_x_hi[xs][ra][m5_swiz_mxf4_c4(ra, 2u + ldm_c4_b)]);
                mma_m16n8k64_mxf4_ue8m0<0u, 0u, 0u>(d0[0][ns0+0u], d1[0][ns0+0u], d2[0][ns0+0u], d3[0][ns0+0u], a0_0[0], a1_0[0], a2_0[0], a3_0[0], b0, b1, sfa0, sfb_hi);
                mma_m16n8k64_mxf4_ue8m0<0u, 0u, 1u>(d0[0][ns0+1u], d1[0][ns0+1u], d2[0][ns0+1u], d3[0][ns0+1u], a0_0[0], a1_0[0], a2_0[0], a3_0[0], b2, b3, sfa0, sfb_hi);
                mma_m16n8k64_mxf4_ue8m0<0u, 0u, 0u>(d0[1][ns0+0u], d1[1][ns0+0u], d2[1][ns0+0u], d3[1][ns0+0u], a0_0[1], a1_0[1], a2_0[1], a3_0[1], b0, b1, sfa1, sfb_hi);
                mma_m16n8k64_mxf4_ue8m0<0u, 0u, 1u>(d0[1][ns0+1u], d1[1][ns0+1u], d2[1][ns0+1u], d3[1][ns0+1u], a0_0[1], a1_0[1], a2_0[1], a3_0[1], b2, b3, sfa1, sfb_hi);
                if (tok_q4 + 16u < batch) {
                    m5_ldmatrix_x4(b0, b1, b2, b3, &sm.u.p.s_x_hi[xs][rb][m5_swiz_mxf4_c4(rb, ldm_c4_b)]);
                    mma_m16n8k64_mxf4_ue8m0<2u, 2u, 0u>(d0[0][ns0+0u], d1[0][ns0+0u], d2[0][ns0+0u], d3[0][ns0+0u], a0_1[0], a1_1[0], a2_1[0], a3_1[0], nb0, nb1, sfa0, sfb_hi);
                    mma_m16n8k64_mxf4_ue8m0<2u, 2u, 1u>(d0[0][ns0+1u], d1[0][ns0+1u], d2[0][ns0+1u], d3[0][ns0+1u], a0_1[0], a1_1[0], a2_1[0], a3_1[0], nb2, nb3, sfa0, sfb_hi);
                    mma_m16n8k64_mxf4_ue8m0<2u, 2u, 0u>(d0[1][ns0+0u], d1[1][ns0+0u], d2[1][ns0+0u], d3[1][ns0+0u], a0_1[1], a1_1[1], a2_1[1], a3_1[1], nb0, nb1, sfa1, sfb_hi);
                    mma_m16n8k64_mxf4_ue8m0<2u, 2u, 1u>(d0[1][ns0+1u], d1[1][ns0+1u], d2[1][ns0+1u], d3[1][ns0+1u], a0_1[1], a1_1[1], a2_1[1], a3_1[1], nb2, nb3, sfa1, sfb_hi);
                    m5_ldmatrix_x4(nb0, nb1, nb2, nb3, &sm.u.p.s_x_hi[xs][rb][m5_swiz_mxf4_c4(rb, 2u + ldm_c4_b)]);
                    mma_m16n8k64_mxf4_ue8m0<0u, 0u, 2u>(d0[0][ns0+2u], d1[0][ns0+2u], d2[0][ns0+2u], d3[0][ns0+2u], a0_0[0], a1_0[0], a2_0[0], a3_0[0], b0, b1, sfa0, sfb_hi);
                    mma_m16n8k64_mxf4_ue8m0<0u, 0u, 3u>(d0[0][ns0+3u], d1[0][ns0+3u], d2[0][ns0+3u], d3[0][ns0+3u], a0_0[0], a1_0[0], a2_0[0], a3_0[0], b2, b3, sfa0, sfb_hi);
                    mma_m16n8k64_mxf4_ue8m0<0u, 0u, 2u>(d0[1][ns0+2u], d1[1][ns0+2u], d2[1][ns0+2u], d3[1][ns0+2u], a0_0[1], a1_0[1], a2_0[1], a3_0[1], b0, b1, sfa1, sfb_hi);
                    mma_m16n8k64_mxf4_ue8m0<0u, 0u, 3u>(d0[1][ns0+3u], d1[1][ns0+3u], d2[1][ns0+3u], d3[1][ns0+3u], a0_0[1], a1_0[1], a2_0[1], a3_0[1], b2, b3, sfa1, sfb_hi);
                    mma_m16n8k64_mxf4_ue8m0<2u, 2u, 2u>(d0[0][ns0+2u], d1[0][ns0+2u], d2[0][ns0+2u], d3[0][ns0+2u], a0_1[0], a1_1[0], a2_1[0], a3_1[0], nb0, nb1, sfa0, sfb_hi);
                    mma_m16n8k64_mxf4_ue8m0<2u, 2u, 3u>(d0[0][ns0+3u], d1[0][ns0+3u], d2[0][ns0+3u], d3[0][ns0+3u], a0_1[0], a1_1[0], a2_1[0], a3_1[0], nb2, nb3, sfa0, sfb_hi);
                    mma_m16n8k64_mxf4_ue8m0<2u, 2u, 2u>(d0[1][ns0+2u], d1[1][ns0+2u], d2[1][ns0+2u], d3[1][ns0+2u], a0_1[1], a1_1[1], a2_1[1], a3_1[1], nb0, nb1, sfa1, sfb_hi);
                    mma_m16n8k64_mxf4_ue8m0<2u, 2u, 3u>(d0[1][ns0+3u], d1[1][ns0+3u], d2[1][ns0+3u], d3[1][ns0+3u], a0_1[1], a1_1[1], a2_1[1], a3_1[1], nb2, nb3, sfa1, sfb_hi);
                } else {
                    mma_m16n8k64_mxf4_ue8m0<2u, 2u, 0u>(d0[0][ns0+0u], d1[0][ns0+0u], d2[0][ns0+0u], d3[0][ns0+0u], a0_1[0], a1_1[0], a2_1[0], a3_1[0], nb0, nb1, sfa0, sfb_hi);
                    mma_m16n8k64_mxf4_ue8m0<2u, 2u, 1u>(d0[0][ns0+1u], d1[0][ns0+1u], d2[0][ns0+1u], d3[0][ns0+1u], a0_1[0], a1_1[0], a2_1[0], a3_1[0], nb2, nb3, sfa0, sfb_hi);
                    mma_m16n8k64_mxf4_ue8m0<2u, 2u, 0u>(d0[1][ns0+0u], d1[1][ns0+0u], d2[1][ns0+0u], d3[1][ns0+0u], a0_1[1], a1_1[1], a2_1[1], a3_1[1], nb0, nb1, sfa1, sfb_hi);
                    mma_m16n8k64_mxf4_ue8m0<2u, 2u, 1u>(d0[1][ns0+1u], d1[1][ns0+1u], d2[1][ns0+1u], d3[1][ns0+1u], a0_1[1], a1_1[1], a2_1[1], a3_1[1], nb2, nb3, sfa1, sfb_hi);
                }
            }
        }
        __syncthreads();
    }

    m5_pdl_signal(pdl_flags);

    if (tid == 0u) {
        const uint32_t prev = m5_atom_global_acq_rel_add_u32(&d_tiles[tile_id].done_cnt, 1u);
        sm.s_is_last = (prev == (gridDim.x - 1u)) ? 1u : 0u;
    }
    __syncthreads();
    if (sm.s_is_last && ((((uintptr_t)mid_1t_bytes) & 127u) == 0u)) {
        const uint32_t total_lines = batch * (mid_row_stride >> 7);
        const uint8_t* base        = mid_1t_bytes + (size_t)tok_start * mid_row_stride;
        for (uint32_t li = tid; li < total_lines; li += 256u) l2_discard_128b(base + (size_t)li * 128u);
    }
    #pragma unroll
    for (uint32_t ns = 0u; ns < 16u; ++ns) {
        if (ns * 8u >= batch) break;
        const uint32_t ta = ns * 8u + tid4 * 2u;
        const uint32_t tb = ta + 1u;
        #pragma unroll
        for (uint32_t im = 0u; im < 2u; ++im) {
            const uint32_t r0 = warp * 32u + im * 16u + gid;
            const uint32_t r1 = r0 + 8u;
            if (ta < batch) { sm.u.out_bf16[ta][r0] = __float2bfloat16_rn(d0[im][ns]); sm.u.out_bf16[ta][r1] = __float2bfloat16_rn(d2[im][ns]); }
            if (tb < batch) { sm.u.out_bf16[tb][r0] = __float2bfloat16_rn(d1[im][ns]); sm.u.out_bf16[tb][r1] = __float2bfloat16_rn(d3[im][ns]); }
        }
    }
    __syncthreads();
    for (uint32_t tok = warp; tok < batch; tok += 8u) {
        float* dst = acc_scratch + (size_t)sm.s_toks[tok] * latent_dim + row_base;
        const uint32_t c0 = lane * 4u, c1 = 128u + lane * 4u;
        const uint2 v0 = *reinterpret_cast<const uint2*>(&sm.u.out_bf16[tok][c0]);
        const uint2 v1 = *reinterpret_cast<const uint2*>(&sm.u.out_bf16[tok][c1]);
        m5_red_add_f32x4(dst + c0, bf16x2_lo_f32(v0.x), bf16x2_hi_f32(v0.x), bf16x2_lo_f32(v0.y), bf16x2_hi_f32(v0.y));
        m5_red_add_f32x4(dst + c1, bf16x2_lo_f32(v1.x), bf16x2_hi_f32(v1.x), bf16x2_lo_f32(v1.y), bf16x2_hi_f32(v1.y));
    }
#else
    (void)tmapW; (void)mid_1t_bytes; (void)down_scale; (void)d_tiles; (void)d_num_tiles;
    (void)d_sorted_tok; (void)acc_scratch; (void)latent_dim; (void)inter_dim;
    (void)mid_row_stride; (void)pdl_flags;
#endif
}

/* Wave 18: Zero-shuffle, 16-op in-register nibble transpose from Latin-square ldmatrix.m8n8.x4.trans
 * outputs (r0..r3) into 4 OMMA.SF.16864 A-half-fragments:
 *   out_a = output 4*gid + 0 (h = tid4*8 + 0..7)
 *   out_b = output 4*gid + 1 (h = tid4*8 + 0..7)
 *   out_c = output 4*gid + 2 (h = tid4*8 + 0..7)
 *   out_d = output 4*gid + 3 (h = tid4*8 + 0..7) */
__device__ __forceinline__ void m5_col_deinterleave_k32(
    uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3,
    uint32_t sel_ab, uint32_t sel_cd, uint32_t sel_ev, uint32_t sel_od,
    uint32_t& out_a, uint32_t& out_b, uint32_t& out_c, uint32_t& out_d)
{
    const uint32_t ab_lo = __byte_perm(r0, r1, sel_ab);
    const uint32_t ab_hi = __byte_perm(r2, r3, sel_ab);
    const uint32_t cd_lo = __byte_perm(r0, r1, sel_cd);
    const uint32_t cd_hi = __byte_perm(r2, r3, sel_cd);

    const uint32_t ab_ev = __byte_perm(ab_lo, ab_hi, sel_ev);
    const uint32_t ab_od = __byte_perm(ab_lo, ab_hi, sel_od);
    const uint32_t cd_ev = __byte_perm(cd_lo, cd_hi, sel_ev);
    const uint32_t cd_od = __byte_perm(cd_lo, cd_hi, sel_od);

    out_a = (ab_ev & 0x0F0F0F0Fu) | ((ab_od << 4) & 0xF0F0F0F0u);
    out_b = ((ab_ev >> 4) & 0x0F0F0F0Fu) | (ab_od & 0xF0F0F0F0u);
    out_c = (cd_ev & 0x0F0F0F0Fu) | ((cd_od << 4) & 0xF0F0F0F0u);
    out_d = ((cd_ev >> 4) & 0x0F0F0F0Fu) | (cd_od & 0xF0F0F0F0u);
}

__device__ __forceinline__ void m5_col_transpose_4x4_u8(
    uint32_t r0, uint32_t r1, uint32_t r2, uint32_t r3,
    uint32_t& c0, uint32_t& c1, uint32_t& c2, uint32_t& c3)
{
    const uint32_t t0 = __byte_perm(r0, r1, 0x5140u);
    const uint32_t t1 = __byte_perm(r0, r1, 0x7362u);
    const uint32_t t2 = __byte_perm(r2, r3, 0x5140u);
    const uint32_t t3 = __byte_perm(r2, r3, 0x7362u);
    c0 = __byte_perm(t0, t2, 0x5410u);
    c1 = __byte_perm(t0, t2, 0x7632u);
    c2 = __byte_perm(t1, t3, 0x5410u);
    c3 = __byte_perm(t1, t3, 0x7632u);
}

/* Wave 18: Zero-Regression TMA OMMA.SF.16864 MXFP4 Down-Proj directly on neuron-major w2_col / s2_col!
 *   - tmapW encodes w2_col [E * inter_dim, latent_dim / 2] with 128x128B CU_TENSOR_MAP_SWIZZLE_128B.
 *   - Each CTA computes BN=256 output dims x BM=128 tokens, 32,768B double-buffered TMA weight stages.
 *   - Zero-bank-conflict Latin-square ldmatrix.m8n8.x4.trans + 16-op nibble transpose -> OMMA.SF.16864!
 *   - 0-ULP bit-exact to row-major k_m5_moe_mxfp4_down_tma_bn256_bm128! */
__global__ void __launch_bounds__(256, 1) k_m5_moe_mxfp4_down_tma_bn256_bm128_col(
    const __grid_constant__ CUtensorMap tmapW,
    const uint8_t* __restrict__ mid_1t_bytes,
    const uint8_t* __restrict__ s2_col,
    M5MoeTileMeta* __restrict__ d_tiles,
    const uint32_t* __restrict__ d_num_tiles,
    const int32_t* __restrict__ d_sorted_tok,
    float* __restrict__ acc_scratch,
    uint32_t latent_dim,
    uint32_t inter_dim,
    uint32_t mid_row_stride,
    uint32_t pdl_flags = 0u,
    uint32_t band_tile_base = 0u,
    uint32_t band_tile_end = 0xffffffffu)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    const uint32_t num_tiles = m5_pdl_ld_u32(&d_num_tiles[0]);
    const uint32_t eff_end   = (band_tile_end < num_tiles) ? band_tile_end : num_tiles;
    if (band_tile_base + blockIdx.y >= eff_end) {
        m5_pdl_wait(pdl_flags);
        m5_pdl_signal(pdl_flags);
        return;
    }
    const uint32_t tile_id = eff_end - 1u - blockIdx.y;
    uint32_t e, batch, tok_start;
    bool evict_dummy;
    m5_moe_load_tile_meta(&d_tiles[tile_id], e, evict_dummy, batch, tok_start);
    uint32_t prev_ex = 0xffffffffu;
    if (tile_id > 0u) {
        const uint32_t pw = m5_pdl_ld_u32(reinterpret_cast<const uint32_t*>(&d_tiles[tile_id - 1u]));
        prev_ex = pw & 0x7fffu;
    }
    const bool evict_w = (tile_id == 0u) || (prev_ex != e);

    const uint32_t tid      = threadIdx.x;
    const uint32_t warp     = tid >> 5;
    const uint32_t lane     = tid & 31u;
    const uint32_t gid      = lane >> 2;
    const uint32_t tid4     = lane & 3u;
    const uint32_t row_base = blockIdx.x * 256u;
    const int32_t  x_w_byte = (int32_t)(row_base >> 1);
    const uint32_t g_w_h0   = e * inter_dim;

    extern __shared__ __align__(1024) uint8_t dsm[];
    struct Sm {
        union {
            struct {
                alignas(128) uint4    s_w[2][256][8];      /* 65,536 B: [h=0..255][d_u4=0..7], SWIZZLE_128B */
                alignas(128) uint4    s_x_hi[2][128][4];   /* 16,384 B (FULL 128 toks!) */
                alignas(16)  uint32_t s_x_sf[2][128];      /*  1,024 B */
                alignas(16)  uint32_t s_wsb[256][8];       /*  8,192 B */
            } p;
            alignas(128) __nv_bfloat16 out_bf16[128][264]; /* 67,584 B */
        } u;
        uint32_t s_toks[128];
        uint32_t s_is_last;
        uint64_t mb[2];
    };
    Sm& sm = *reinterpret_cast<Sm*>(dsm);

    const uint64_t w_pol  = m5_l2_policy_for_tile(evict_w);
    const uint32_t n_k256 = inter_dim >> 8;

    if (tid == 0u) {
        m5_mbar_init(&sm.mb[0], 1u);
        m5_mbar_init(&sm.mb[1], 1u);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();
    auto issue_w = [&](uint32_t st, uint32_t k256) {
        if (tid == 0u) {
            const uint32_t h_cur = g_w_h0 + (k256 << 8);
            m5_mbar_expect_tx(&sm.mb[st], 32768u);
            m5_tma_load_2d_hint(&sm.u.p.s_w[st][0][0],   &tmapW, &sm.mb[st], x_w_byte, (int32_t)(h_cur +   0u), w_pol);
            m5_tma_load_2d_hint(&sm.u.p.s_w[st][128][0], &tmapW, &sm.mb[st], x_w_byte, (int32_t)(h_cur + 128u), w_pol);
        }
    };
    if (n_k256 > 0u) issue_w(0u, 0u);
    if (tid < 128u) {
        sm.s_toks[tid] = (tid < batch)
            ? m5_pdl_ld_u32(reinterpret_cast<const uint32_t*>(&d_sorted_tok[tok_start + tid]))
            : 0u;
    }

    /* Coalesced s2_col [E, scale_j, latent_dim] loader: 8 warps x 4 kg-rows x 256B -> 4x4 byte transpose -> s_wsb[256][8]. */
    const uint32_t scale_j = inter_dim >> 5;
    const uint8_t* w_sb    = s2_col + (size_t)e * scale_j * latent_dim;
    const uint32_t sb_dloc = lane * 8u;
    const bool     sb_al8  = (row_base + sb_dloc + 8u <= latent_dim) && ((((uintptr_t)w_sb) & 7u) == 0u);
    auto load_wsb_1024_col = [&](uint32_t kg_base) __attribute__((always_inline)) {
        const uint32_t kg0 = kg_base + warp * 4u;
        uint2 r0 = make_uint2(0u, 0u), r1 = make_uint2(0u, 0u), r2 = make_uint2(0u, 0u), r3 = make_uint2(0u, 0u);
        if (sb_al8) {
            if (kg0 + 0u < scale_j) r0 = m5_ld_pol_u64(w_sb + (size_t)(kg0 + 0u) * latent_dim + row_base + sb_dloc, w_pol);
            if (kg0 + 1u < scale_j) r1 = m5_ld_pol_u64(w_sb + (size_t)(kg0 + 1u) * latent_dim + row_base + sb_dloc, w_pol);
            if (kg0 + 2u < scale_j) r2 = m5_ld_pol_u64(w_sb + (size_t)(kg0 + 2u) * latent_dim + row_base + sb_dloc, w_pol);
            if (kg0 + 3u < scale_j) r3 = m5_ld_pol_u64(w_sb + (size_t)(kg0 + 3u) * latent_dim + row_base + sb_dloc, w_pol);
        } else {
            auto ld_u2_safe = [&](uint32_t kg) -> uint2 {
                if (kg >= scale_j) return make_uint2(0u, 0u);
                const uint8_t* p = w_sb + (size_t)kg * latent_dim + row_base + sb_dloc;
                uint32_t lo = 0u, hi = 0u;
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    if (row_base + sb_dloc + i < latent_dim) lo |= ((uint32_t)p[i] << (i * 8u));
                    if (row_base + sb_dloc + 4u + i < latent_dim) hi |= ((uint32_t)p[4u + i] << (i * 8u));
                }
                return make_uint2(lo, hi);
            };
            r0 = ld_u2_safe(kg0 + 0u); r1 = ld_u2_safe(kg0 + 1u);
            r2 = ld_u2_safe(kg0 + 2u); r3 = ld_u2_safe(kg0 + 3u);
        }
        uint32_t c0, c1, c2, c3, c4, c5, c6, c7;
        m5_col_transpose_4x4_u8(r0.x, r1.x, r2.x, r3.x, c0, c1, c2, c3);
        m5_col_transpose_4x4_u8(r0.y, r1.y, r2.y, r3.y, c4, c5, c6, c7);
        sm.u.p.s_wsb[sb_dloc + 0u][warp] = c0; sm.u.p.s_wsb[sb_dloc + 1u][warp] = c1;
        sm.u.p.s_wsb[sb_dloc + 2u][warp] = c2; sm.u.p.s_wsb[sb_dloc + 3u][warp] = c3;
        sm.u.p.s_wsb[sb_dloc + 4u][warp] = c4; sm.u.p.s_wsb[sb_dloc + 5u][warp] = c5;
        sm.u.p.s_wsb[sb_dloc + 6u][warp] = c6; sm.u.p.s_wsb[sb_dloc + 7u][warp] = c7;
    };
    load_wsb_1024_col(0u);
    __syncthreads();

    m5_pdl_wait(pdl_flags);

    const uint8_t* const tile_base       = mid_1t_bytes + (size_t)tok_start * mid_row_stride;
    const bool           interl_ch       = ((batch & 3u) == 0u);
    const size_t         q_chunk_stride  = (size_t)batch * (interl_ch ? 68u : 64u);
    const uint8_t* const sf_tile_base    = tile_base + (size_t)batch * (interl_ch ? 64u : (inter_dim >> 1));
    const size_t         sf_chunk_stride = (size_t)batch * (interl_ch ? 68u : 4u);
    const uint32_t       x_tloc          = tid >> 2;
    const uint32_t       x_c4            = tid & 3u;
    const uint32_t       tl1             = x_tloc + 64u;
    const uint32_t       sw0             = m5_swiz_mxf4_c4(x_tloc, x_c4);
    const uint32_t       sw1             = m5_swiz_mxf4_c4(tl1, x_c4);
    const size_t         q_off0          = (size_t)((x_tloc < batch) ? x_tloc : 0u) * 64u + (size_t)x_c4 * 16u;
    const size_t         q_off1          = (size_t)((tl1    < batch) ? tl1    : 0u) * 64u + (size_t)x_c4 * 16u;

    auto issue_x128 = [&](uint32_t xs, uint32_t k128) {
        const uint8_t* const q_src = tile_base + (size_t)k128 * q_chunk_stride;
        if ((x_tloc & ~15u) < batch)
            cp_async_ca_16(&sm.u.p.s_x_hi[xs][x_tloc][sw0], (x_tloc < batch) ? (q_src + q_off0) : tile_base, (x_tloc < batch) ? 16 : 0);
        if ((tl1 & ~15u) < batch)
            cp_async_ca_16(&sm.u.p.s_x_hi[xs][tl1][sw1],    (tl1    < batch) ? (q_src + q_off1) : tile_base, (tl1    < batch) ? 16 : 0);
        if (tid < 128u && (tid & ~15u) < batch)
            m5_cp_async_ca_4(&sm.u.p.s_x_sf[xs][tid], (tid < batch) ? (sf_tile_base + (size_t)k128 * sf_chunk_stride + (size_t)tid * 4u) : tile_base, (tid < batch) ? 4 : 0);
        cp_async_commit();
    };

    float d0[2][16], d1[2][16], d2[2][16], d3[2][16];
    #pragma unroll
    for (int im = 0; im < 2; ++im) {
        #pragma unroll
        for (int ns = 0; ns < 16; ++ns) { d0[im][ns] = 0.0f; d1[im][ns] = 0.0f; d2[im][ns] = 0.0f; d3[im][ns] = 0.0f; }
    }

    /* Latin-square bank-conflict-free ldmatrix.m8n8.x4.trans row offset + loop-invariant selectors! */
    const uint32_t ldm_m       = lane >> 3;
    const uint32_t ldm_i       = lane & 7u;
    const uint32_t ldm_t4      = ldm_i >> 1;
    const uint32_t ldm_p       = ldm_i & 1u;
    const uint32_t ldm_h_off   = (ldm_t4 << 3) + ((ldm_m ^ ldm_t4) << 1) + ldm_p;
    const uint32_t ldm_sw_col  = m5_moe_swiz_128b_u4(ldm_h_off, warp);
    const uint32_t sel_ab      = (tid4 & 1u) ? 0x2064u : 0x6420u;
    const uint32_t sel_cd      = (tid4 & 1u) ? 0x3175u : 0x7531u;
    const uint32_t sel_ev      = (tid4 & 2u) ? 0x2064u : 0x6420u;
    const uint32_t sel_od      = (tid4 & 2u) ? 0x3175u : 0x7531u;

    const uint32_t ldm_tok_off = ((lane >> 4) * 8u) + (lane & 7u);
    const uint32_t ldm_c4_b    = (lane >> 3) & 1u;
    /* Permuted MMA row assignment matching linear w2_col outputs:
     *   im=0: row gid -> 4*gid+0, row gid+8 -> 4*gid+1
     *   im=1: row gid -> 4*gid+2, row gid+8 -> 4*gid+3 */
    const uint32_t lr_sf0      = warp * 32u + gid * 4u + (tid4 & 1u);
    const uint32_t lr_sf1      = lr_sf0 + 2u;
    const bool     v_sf0       = (tid4 < 2u) && (row_base + lr_sf0 < latent_dim);
    const bool     v_sf1       = (tid4 < 2u) && (row_base + lr_sf1 < latent_dim);

    if (n_k256 > 0u) issue_x128(0u, 0u);
    uint32_t ph_mask = 0u;
    #pragma unroll 1
    for (uint32_t k256 = 0u; k256 < n_k256; ++k256) {
        if (k256 > 0u && (k256 & 3u) == 0u) { load_wsb_1024_col(k256 << 3); __syncthreads(); }
        const uint32_t st = k256 & 1u, st1 = st ^ 1u;
        if (k256 + 1u < n_k256) issue_w(st1, k256 + 1u);
        m5_mbar_wait(&sm.mb[st], (ph_mask >> st) & 1u);
        ph_mask ^= (1u << st);

        const uint32_t sf_base = (k256 & 3u) << 1;
        #pragma unroll
        for (uint32_t kh = 0u; kh < 2u; ++kh) {
            const uint32_t k128       = (k256 << 1) + kh;
            const uint32_t xs         = kh;
            const uint32_t next_xs    = kh ^ 1u;
            const bool     has_next_x = (kh == 0u) || (k256 + 1u < n_k256);
            m5_cp_async_wait<0>();
            __syncthreads();
            if (has_next_x) issue_x128(next_xs, k128 + 1u);

            const uint32_t sfa0 = v_sf0 ? sm.u.p.s_wsb[lr_sf0][sf_base + kh] : 0u;
            const uint32_t sfa1 = v_sf1 ? sm.u.p.s_wsb[lr_sf1][sf_base + kh] : 0u;

            const uint32_t h_kh = kh * 128u + ldm_h_off;
            uint32_t a0_0[2], a1_0[2], a2_0[2], a3_0[2], a0_1[2], a1_1[2], a2_1[2], a3_1[2];
            {
                uint32_t t0, t1, t2, t3;
                m5_ldmatrix_x4_trans(t0, t1, t2, t3, &sm.u.p.s_w[st][h_kh +  0u][ldm_sw_col]);
                m5_col_deinterleave_k32(t0, t1, t2, t3, sel_ab, sel_cd, sel_ev, sel_od,
                                        a0_0[0], a1_0[0], a0_0[1], a1_0[1]);
                m5_ldmatrix_x4_trans(t0, t1, t2, t3, &sm.u.p.s_w[st][h_kh + 32u][ldm_sw_col]);
                m5_col_deinterleave_k32(t0, t1, t2, t3, sel_ab, sel_cd, sel_ev, sel_od,
                                        a2_0[0], a3_0[0], a2_0[1], a3_0[1]);
                m5_ldmatrix_x4_trans(t0, t1, t2, t3, &sm.u.p.s_w[st][h_kh + 64u][ldm_sw_col]);
                m5_col_deinterleave_k32(t0, t1, t2, t3, sel_ab, sel_cd, sel_ev, sel_od,
                                        a0_1[0], a1_1[0], a0_1[1], a1_1[1]);
                m5_ldmatrix_x4_trans(t0, t1, t2, t3, &sm.u.p.s_w[st][h_kh + 96u][ldm_sw_col]);
                m5_col_deinterleave_k32(t0, t1, t2, t3, sel_ab, sel_cd, sel_ev, sel_od,
                                        a2_1[0], a3_1[0], a2_1[1], a3_1[1]);
            }

            #pragma unroll
            for (int q4 = 0; q4 < 4; ++q4) {
                const uint32_t tok_q4 = (uint32_t)q4 * 32u;
                if (tok_q4 >= batch) break;
                const uint32_t ns0    = (uint32_t)q4 * 4u;
                const uint32_t sfb_hi = (tid4 < 2u || tok_q4 + 16u < batch) ? sm.u.p.s_x_sf[xs][tok_q4 + tid4 * 8u + gid] : 0u;
                const uint32_t ra     = tok_q4 + ldm_tok_off;
                const uint32_t rb     = ra + 16u;
                uint32_t b0, b1, b2, b3, nb0, nb1, nb2, nb3;
                m5_ldmatrix_x4(b0, b1, b2, b3,     &sm.u.p.s_x_hi[xs][ra][m5_swiz_mxf4_c4(ra, ldm_c4_b)]);
                m5_ldmatrix_x4(nb0, nb1, nb2, nb3, &sm.u.p.s_x_hi[xs][ra][m5_swiz_mxf4_c4(ra, 2u + ldm_c4_b)]);
                mma_m16n8k64_mxf4_ue8m0<0u, 0u, 0u>(d0[0][ns0+0u], d1[0][ns0+0u], d2[0][ns0+0u], d3[0][ns0+0u], a0_0[0], a1_0[0], a2_0[0], a3_0[0], b0, b1, sfa0, sfb_hi);
                mma_m16n8k64_mxf4_ue8m0<0u, 0u, 1u>(d0[0][ns0+1u], d1[0][ns0+1u], d2[0][ns0+1u], d3[0][ns0+1u], a0_0[0], a1_0[0], a2_0[0], a3_0[0], b2, b3, sfa0, sfb_hi);
                mma_m16n8k64_mxf4_ue8m0<0u, 0u, 0u>(d0[1][ns0+0u], d1[1][ns0+0u], d2[1][ns0+0u], d3[1][ns0+0u], a0_0[1], a1_0[1], a2_0[1], a3_0[1], b0, b1, sfa1, sfb_hi);
                mma_m16n8k64_mxf4_ue8m0<0u, 0u, 1u>(d0[1][ns0+1u], d1[1][ns0+1u], d2[1][ns0+1u], d3[1][ns0+1u], a0_0[1], a1_0[1], a2_0[1], a3_0[1], b2, b3, sfa1, sfb_hi);
                if (tok_q4 + 16u < batch) {
                    m5_ldmatrix_x4(b0, b1, b2, b3, &sm.u.p.s_x_hi[xs][rb][m5_swiz_mxf4_c4(rb, ldm_c4_b)]);
                    mma_m16n8k64_mxf4_ue8m0<2u, 2u, 0u>(d0[0][ns0+0u], d1[0][ns0+0u], d2[0][ns0+0u], d3[0][ns0+0u], a0_1[0], a1_1[0], a2_1[0], a3_1[0], nb0, nb1, sfa0, sfb_hi);
                    mma_m16n8k64_mxf4_ue8m0<2u, 2u, 1u>(d0[0][ns0+1u], d1[0][ns0+1u], d2[0][ns0+1u], d3[0][ns0+1u], a0_1[0], a1_1[0], a2_1[0], a3_1[0], nb2, nb3, sfa0, sfb_hi);
                    mma_m16n8k64_mxf4_ue8m0<2u, 2u, 0u>(d0[1][ns0+0u], d1[1][ns0+0u], d2[1][ns0+0u], d3[1][ns0+0u], a0_1[1], a1_1[1], a2_1[1], a3_1[1], nb0, nb1, sfa1, sfb_hi);
                    mma_m16n8k64_mxf4_ue8m0<2u, 2u, 1u>(d0[1][ns0+1u], d1[1][ns0+1u], d2[1][ns0+1u], d3[1][ns0+1u], a0_1[1], a1_1[1], a2_1[1], a3_1[1], nb2, nb3, sfa1, sfb_hi);
                    m5_ldmatrix_x4(nb0, nb1, nb2, nb3, &sm.u.p.s_x_hi[xs][rb][m5_swiz_mxf4_c4(rb, 2u + ldm_c4_b)]);
                    mma_m16n8k64_mxf4_ue8m0<0u, 0u, 2u>(d0[0][ns0+2u], d1[0][ns0+2u], d2[0][ns0+2u], d3[0][ns0+2u], a0_0[0], a1_0[0], a2_0[0], a3_0[0], b0, b1, sfa0, sfb_hi);
                    mma_m16n8k64_mxf4_ue8m0<0u, 0u, 3u>(d0[0][ns0+3u], d1[0][ns0+3u], d2[0][ns0+3u], d3[0][ns0+3u], a0_0[0], a1_0[0], a2_0[0], a3_0[0], b2, b3, sfa0, sfb_hi);
                    mma_m16n8k64_mxf4_ue8m0<0u, 0u, 2u>(d0[1][ns0+2u], d1[1][ns0+2u], d2[1][ns0+2u], d3[1][ns0+2u], a0_0[1], a1_0[1], a2_0[1], a3_0[1], b0, b1, sfa1, sfb_hi);
                    mma_m16n8k64_mxf4_ue8m0<0u, 0u, 3u>(d0[1][ns0+3u], d1[1][ns0+3u], d2[1][ns0+3u], d3[1][ns0+3u], a0_0[1], a1_0[1], a2_0[1], a3_0[1], b2, b3, sfa1, sfb_hi);
                    mma_m16n8k64_mxf4_ue8m0<2u, 2u, 2u>(d0[0][ns0+2u], d1[0][ns0+2u], d2[0][ns0+2u], d3[0][ns0+2u], a0_1[0], a1_1[0], a2_1[0], a3_1[0], nb0, nb1, sfa0, sfb_hi);
                    mma_m16n8k64_mxf4_ue8m0<2u, 2u, 3u>(d0[0][ns0+3u], d1[0][ns0+3u], d2[0][ns0+3u], d3[0][ns0+3u], a0_1[0], a1_1[0], a2_1[0], a3_1[0], nb2, nb3, sfa0, sfb_hi);
                    mma_m16n8k64_mxf4_ue8m0<2u, 2u, 2u>(d0[1][ns0+2u], d1[1][ns0+2u], d2[1][ns0+2u], d3[1][ns0+2u], a0_1[1], a1_1[1], a2_1[1], a3_1[1], nb0, nb1, sfa1, sfb_hi);
                    mma_m16n8k64_mxf4_ue8m0<2u, 2u, 3u>(d0[1][ns0+3u], d1[1][ns0+3u], d2[1][ns0+3u], d3[1][ns0+3u], a0_1[1], a1_1[1], a2_1[1], a3_1[1], nb2, nb3, sfa1, sfb_hi);
                } else {
                    mma_m16n8k64_mxf4_ue8m0<2u, 2u, 0u>(d0[0][ns0+0u], d1[0][ns0+0u], d2[0][ns0+0u], d3[0][ns0+0u], a0_1[0], a1_1[0], a2_1[0], a3_1[0], nb0, nb1, sfa0, sfb_hi);
                    mma_m16n8k64_mxf4_ue8m0<2u, 2u, 1u>(d0[0][ns0+1u], d1[0][ns0+1u], d2[0][ns0+1u], d3[0][ns0+1u], a0_1[0], a1_1[0], a2_1[0], a3_1[0], nb2, nb3, sfa0, sfb_hi);
                    mma_m16n8k64_mxf4_ue8m0<2u, 2u, 0u>(d0[1][ns0+0u], d1[1][ns0+0u], d2[1][ns0+0u], d3[1][ns0+0u], a0_1[1], a1_1[1], a2_1[1], a3_1[1], nb0, nb1, sfa1, sfb_hi);
                    mma_m16n8k64_mxf4_ue8m0<2u, 2u, 1u>(d0[1][ns0+1u], d1[1][ns0+1u], d2[1][ns0+1u], d3[1][ns0+1u], a0_1[1], a1_1[1], a2_1[1], a3_1[1], nb2, nb3, sfa1, sfb_hi);
                }
            }
        }
        __syncthreads();
    }

    m5_pdl_signal(pdl_flags);

    if (tid == 0u) {
        const uint32_t prev = m5_atom_global_acq_rel_add_u32(&d_tiles[tile_id].done_cnt, 1u);
        sm.s_is_last = (prev == (gridDim.x - 1u)) ? 1u : 0u;
    }
    __syncthreads();
    if (sm.s_is_last && ((((uintptr_t)mid_1t_bytes) & 127u) == 0u)) {
        const uint32_t total_lines = batch * (mid_row_stride >> 7);
        const uint8_t* base        = mid_1t_bytes + (size_t)tok_start * mid_row_stride;
        for (uint32_t li = tid; li < total_lines; li += 256u) l2_discard_128b(base + (size_t)li * 128u);
    }
    #pragma unroll
    for (uint32_t ns = 0u; ns < 16u; ++ns) {
        if (ns * 8u >= batch) break;
        const uint32_t ta = ns * 8u + tid4 * 2u;
        const uint32_t tb = ta + 1u;
        #pragma unroll
        for (uint32_t im = 0u; im < 2u; ++im) {
            const uint32_t r0 = warp * 32u + gid * 4u + im * 2u;
            const uint32_t r1 = r0 + 1u;
            if (ta < batch) { sm.u.out_bf16[ta][r0] = __float2bfloat16_rn(d0[im][ns]); sm.u.out_bf16[ta][r1] = __float2bfloat16_rn(d2[im][ns]); }
            if (tb < batch) { sm.u.out_bf16[tb][r0] = __float2bfloat16_rn(d1[im][ns]); sm.u.out_bf16[tb][r1] = __float2bfloat16_rn(d3[im][ns]); }
        }
    }
    __syncthreads();
    for (uint32_t tok = warp; tok < batch; tok += 8u) {
        float* dst = acc_scratch + (size_t)sm.s_toks[tok] * latent_dim + row_base;
        const uint32_t c0 = lane * 4u, c1 = 128u + lane * 4u;
        const uint2 v0 = *reinterpret_cast<const uint2*>(&sm.u.out_bf16[tok][c0]);
        const uint2 v1 = *reinterpret_cast<const uint2*>(&sm.u.out_bf16[tok][c1]);
        m5_red_add_f32x4(dst + c0, bf16x2_lo_f32(v0.x), bf16x2_hi_f32(v0.x), bf16x2_lo_f32(v0.y), bf16x2_hi_f32(v0.y));
        m5_red_add_f32x4(dst + c1, bf16x2_lo_f32(v1.x), bf16x2_hi_f32(v1.x), bf16x2_lo_f32(v1.y), bf16x2_hi_f32(v1.y));
    }
#else
    (void)tmapW; (void)mid_1t_bytes; (void)s2_col; (void)d_tiles; (void)d_num_tiles;
    (void)d_sorted_tok; (void)acc_scratch; (void)latent_dim; (void)inter_dim;
    (void)mid_row_stride; (void)pdl_flags;
#endif
}

/* Wave 22A (clean-room port of Qwen4 S38A/S41A bn128_16w):
 * 2-CTA/SM (16 warps/SM) 3-Stage Dual-TMA OMMA.SF.16864 MXFP4 Down-Proj on w2_col / s2_col!
 *   - BN=128 outputs (4 warps x 32 outputs) x BM=128 tokens (2 warps x 64 tokens) -> 64 accum regs/thread!
 *   - 3-stage s_w[3][128][4] SWIZZLE_64B + 2-stage s_x_hi[2][128][4] + s_wsb[128][8] = 46,656 B <= 48,128 B!
 *   - Zero-bank-conflict Latin-square ldmatrix.m8n8.x4.trans + Dual-TMA L2 promotion (NONE/L2_128B).
 *   - 0-ULP bit-exact to k_m5_moe_mxfp4_down_tma_bn256_bm128_col! */
__global__ void __launch_bounds__(256, 2) k_m5_moe_mxfp4_down_tma_bn128_16w_col(
    const __grid_constant__ CUtensorMap tmapW,
    const __grid_constant__ CUtensorMap tmapW_keep,
    const uint8_t* __restrict__ mid_1t_bytes,
    const uint8_t* __restrict__ s2_col,
    M5MoeTileMeta* __restrict__ d_tiles,
    const uint32_t* __restrict__ d_num_tiles,
    const int32_t* __restrict__ d_sorted_tok,
    float* __restrict__ acc_scratch,
    uint32_t latent_dim,
    uint32_t inter_dim,
    uint32_t mid_row_stride,
    uint32_t pdl_flags = 0u,
    uint32_t band_tile_base = 0u,
    uint32_t band_tile_end = 0xffffffffu)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    const uint32_t num_tiles = m5_pdl_ld_u32(&d_num_tiles[0]);
    const uint32_t eff_end   = (band_tile_end < num_tiles) ? band_tile_end : num_tiles;
    if (band_tile_base + blockIdx.y >= eff_end) {
        m5_pdl_wait(pdl_flags);
        m5_pdl_signal(pdl_flags);
        return;
    }
    const uint32_t tile_id = eff_end - 1u - blockIdx.y;
    uint32_t e, batch, tok_start;
    bool evict_dummy;
    m5_moe_load_tile_meta(&d_tiles[tile_id], e, evict_dummy, batch, tok_start);
    uint32_t prev_ex = 0xffffffffu;
    if (tile_id > 0u) {
        const uint32_t pw = m5_pdl_ld_u32(reinterpret_cast<const uint32_t*>(&d_tiles[tile_id - 1u]));
        prev_ex = pw & 0x7fffu;
    }
    const bool evict_w = (tile_id == 0u) || (prev_ex != e);

    const uint32_t tid      = threadIdx.x;
    const uint32_t warp     = tid >> 5;
    const uint32_t lane     = tid & 31u;
    const uint32_t wm       = warp >> 2; /* 0..1 -> 64 toks/warp */
    const uint32_t wn       = warp & 3u; /* 0..3 -> 32 output dims/warp */
    const uint32_t gid      = lane >> 2;
    const uint32_t tid4     = lane & 3u;
    const uint32_t row_base = blockIdx.x * 128u;
    const int32_t  x_w_byte = (int32_t)(row_base >> 1);
    const uint32_t g_w_h0   = e * inter_dim;

    extern __shared__ __align__(1024) uint8_t dsm[];
    struct Sm {
        union {
            struct {
                alignas(128) uint4    s_w[3][128][4];      /* 24,576 B: 3-stage [h=0..127][d_u4=0..3], SWIZZLE_64B */
                alignas(128) uint4    s_x_hi[2][128][4];   /* 16,384 B: 2-stage FULL 128 toks */
                alignas(16)  uint32_t s_x_sf[2][128];      /*  1,024 B */
                alignas(16)  uint32_t s_wsb[128][8];       /*  4,096 B: 128 dims x 8 k128 */
            } p;
            alignas(128) __nv_bfloat16 out_bf16[128][136]; /* 34,816 B */
        } u;
        uint32_t s_toks[128];
        uint32_t s_is_last;
        uint64_t mb[3];
    };
    static_assert(sizeof(Sm) <= M5_MOE_DN_BN128_16W_SMEM, "MoE Down BN128 16w SMEM exceeds 2-CTA/SM budget");
    Sm& sm = *reinterpret_cast<Sm*>(dsm);

    const uint64_t w_pol  = m5_l2_policy_for_tile(evict_w);
    const uint32_t n_k128 = inter_dim >> 7;

    if (tid == 0u) {
        m5_mbar_init(&sm.mb[0], 1u);
        m5_mbar_init(&sm.mb[1], 1u);
        m5_mbar_init(&sm.mb[2], 1u);
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
    }
    __syncthreads();
    auto issue_w = [&](uint32_t st, uint32_t k128) {
        if (tid == 0u) {
            const uint32_t h_cur = g_w_h0 + (k128 << 7);
            const CUtensorMap* tm = evict_w ? &tmapW : &tmapW_keep;
            m5_mbar_expect_tx(&sm.mb[st], 8192u);
            m5_tma_load_2d_hint(&sm.u.p.s_w[st][0][0], tm, &sm.mb[st], x_w_byte, (int32_t)h_cur, w_pol);
        }
    };
    if (n_k128 > 0u) issue_w(0u, 0u);
    if (n_k128 > 1u) issue_w(1u, 1u);

    if (tid < 128u) {
        sm.s_toks[tid] = (tid < batch)
            ? m5_pdl_ld_u32(reinterpret_cast<const uint32_t*>(&d_sorted_tok[tok_start + tid]))
            : 0u;
    }

    /* Coalesced s2_col [E, scale_j, latent_dim] loader: 8 warps x 4 kg-rows x 128B -> 4x4 transpose -> s_wsb[128][8]. */
    const uint32_t scale_j = inter_dim >> 5;
    const uint8_t* w_sb    = s2_col + (size_t)e * scale_j * latent_dim;
    const uint32_t sb_dloc = lane * 4u;
    const bool     sb_al4  = (row_base + sb_dloc + 4u <= latent_dim) && ((((uintptr_t)w_sb) & 3u) == 0u);
    auto load_wsb_1024_col = [&](uint32_t kg_base) __attribute__((always_inline)) {
        const uint32_t kg0 = kg_base + warp * 4u;
        uint32_t r0 = 0u, r1 = 0u, r2 = 0u, r3 = 0u;
        if (sb_al4) {
            if (kg0 + 0u < scale_j) r0 = m5_ld_pol_u32(w_sb + (size_t)(kg0 + 0u) * latent_dim + row_base + sb_dloc, w_pol);
            if (kg0 + 1u < scale_j) r1 = m5_ld_pol_u32(w_sb + (size_t)(kg0 + 1u) * latent_dim + row_base + sb_dloc, w_pol);
            if (kg0 + 2u < scale_j) r2 = m5_ld_pol_u32(w_sb + (size_t)(kg0 + 2u) * latent_dim + row_base + sb_dloc, w_pol);
            if (kg0 + 3u < scale_j) r3 = m5_ld_pol_u32(w_sb + (size_t)(kg0 + 3u) * latent_dim + row_base + sb_dloc, w_pol);
        } else {
            auto ld_u32_safe = [&](uint32_t kg) -> uint32_t {
                if (kg >= scale_j) return 0u;
                const uint8_t* p = w_sb + (size_t)kg * latent_dim + row_base + sb_dloc;
                uint32_t lo = 0u;
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    if (row_base + sb_dloc + i < latent_dim) lo |= ((uint32_t)p[i] << (i * 8u));
                }
                return lo;
            };
            r0 = ld_u32_safe(kg0 + 0u); r1 = ld_u32_safe(kg0 + 1u);
            r2 = ld_u32_safe(kg0 + 2u); r3 = ld_u32_safe(kg0 + 3u);
        }
        uint32_t c0, c1, c2, c3;
        m5_col_transpose_4x4_u8(r0, r1, r2, r3, c0, c1, c2, c3);
        sm.u.p.s_wsb[sb_dloc + 0u][warp] = c0;
        sm.u.p.s_wsb[sb_dloc + 1u][warp] = c1;
        sm.u.p.s_wsb[sb_dloc + 2u][warp] = c2;
        sm.u.p.s_wsb[sb_dloc + 3u][warp] = c3;
    };
    load_wsb_1024_col(0u);

    m5_pdl_wait(pdl_flags);

    const uint8_t* const tile_base       = mid_1t_bytes + (size_t)tok_start * mid_row_stride;
    const bool           interl_ch       = ((batch & 3u) == 0u);
    const size_t         q_chunk_stride  = (size_t)batch * (interl_ch ? 68u : 64u);
    const uint8_t* const sf_tile_base    = tile_base + (size_t)batch * (interl_ch ? 64u : (inter_dim >> 1));
    const size_t         sf_chunk_stride = (size_t)batch * (interl_ch ? 68u : 4u);
    const uint32_t       x_tloc          = tid >> 2;
    const uint32_t       x_c4            = tid & 3u;
    const uint32_t       tl1             = x_tloc + 64u;
    const uint32_t       sw0             = m5_swiz_mxf4_c4(x_tloc, x_c4);
    const uint32_t       sw1             = m5_swiz_mxf4_c4(tl1, x_c4);
    const size_t         q_off0          = (size_t)((x_tloc < batch) ? x_tloc : 0u) * 64u + (size_t)x_c4 * 16u;
    const size_t         q_off1          = (size_t)((tl1    < batch) ? tl1    : 0u) * 64u + (size_t)x_c4 * 16u;

    auto issue_x128 = [&](uint32_t xs, uint32_t k128) {
        const uint8_t* const q_src = tile_base + (size_t)k128 * q_chunk_stride;
        if ((x_tloc & ~15u) < batch)
            cp_async_ca_16(&sm.u.p.s_x_hi[xs][x_tloc][sw0], (x_tloc < batch) ? (q_src + q_off0) : tile_base, (x_tloc < batch) ? 16 : 0);
        if ((tl1 & ~15u) < batch)
            cp_async_ca_16(&sm.u.p.s_x_hi[xs][tl1][sw1],    (tl1    < batch) ? (q_src + q_off1) : tile_base, (tl1    < batch) ? 16 : 0);
        if (tid < 128u && (tid & ~15u) < batch)
            m5_cp_async_ca_4(&sm.u.p.s_x_sf[xs][tid], (tid < batch) ? (sf_tile_base + (size_t)k128 * sf_chunk_stride + (size_t)tid * 4u) : tile_base, (tid < batch) ? 4 : 0);
        cp_async_commit();
    };

    float d0[2][8], d1[2][8], d2[2][8], d3[2][8];
    #pragma unroll
    for (int im = 0; im < 2; ++im) {
        #pragma unroll
        for (int ns = 0; ns < 8; ++ns) { d0[im][ns] = 0.0f; d1[im][ns] = 0.0f; d2[im][ns] = 0.0f; d3[im][ns] = 0.0f; }
    }

    /* Zero-bank-conflict Latin-square ldmatrix.m8n8.x4.trans under SWIZZLE_64B! */
    const uint32_t ldm_m       = lane >> 3;
    const uint32_t ldm_i       = lane & 7u;
    const uint32_t ldm_t4      = ldm_i >> 1;
    const uint32_t ldm_p       = ldm_i & 1u;
    const uint32_t ldm_h_off   = (ldm_t4 << 3) + ((ldm_m ^ ldm_t4) << 1) + ldm_p;
    const uint32_t ldm_sw_col  = m5_swiz_w64_u4(ldm_h_off, wn);
    const uint32_t sel_ab      = (tid4 & 1u) ? 0x2064u : 0x6420u;
    const uint32_t sel_cd      = (tid4 & 1u) ? 0x3175u : 0x7531u;
    const uint32_t sel_ev      = (tid4 & 2u) ? 0x2064u : 0x6420u;
    const uint32_t sel_od      = (tid4 & 2u) ? 0x3175u : 0x7531u;

    const uint32_t ldm_tok_off = ((lane >> 4) * 8u) + (lane & 7u);
    const uint32_t ldm_c4_b    = (lane >> 3) & 1u;
    const uint32_t lr_sf0      = wn * 32u + gid * 4u + (tid4 & 1u);
    const uint32_t lr_sf1      = lr_sf0 + 2u;
    const bool     v_sf0       = (tid4 < 2u) && (row_base + lr_sf0 < latent_dim);
    const bool     v_sf1       = (tid4 < 2u) && (row_base + lr_sf1 < latent_dim);
    const uint32_t tok_base    = wm * 64u;
    const bool     wm_active   = (tok_base < batch);

    if (n_k128 > 0u) issue_x128(0u, 0u);
    uint32_t ph_mask = 0u, st = 0u;
    #pragma unroll 1
    for (uint32_t k128 = 0u; k128 < n_k128; ++k128) {
        if (k128 > 0u && (k128 & 7u) == 0u) {
            __syncthreads();
            load_wsb_1024_col(k128 << 2);
        }
        const uint32_t st1     = (st == 2u) ? 0u : (st + 1u);
        const uint32_t st2     = (st1 == 2u) ? 0u : (st1 + 1u);
        const uint32_t xs      = k128 & 1u;
        const uint32_t next_xs = xs ^ 1u;
        m5_mbar_wait(&sm.mb[st], (ph_mask >> st) & 1u);
        ph_mask ^= (1u << st);
        m5_cp_async_wait<0>();
        __syncthreads();
        if (k128 + 2u < n_k128) issue_w(st2, k128 + 2u);
        if (k128 + 1u < n_k128) issue_x128(next_xs, k128 + 1u);

        if (wm_active) {
            const uint32_t sf_col = k128 & 7u;
            const uint32_t sfa0   = v_sf0 ? sm.u.p.s_wsb[lr_sf0][sf_col] : 0u;
            const uint32_t sfa1   = v_sf1 ? sm.u.p.s_wsb[lr_sf1][sf_col] : 0u;

            uint32_t a0_0[2], a1_0[2], a2_0[2], a3_0[2], a0_1[2], a1_1[2], a2_1[2], a3_1[2];
            {
                uint32_t t0, t1, t2, t3;
                m5_ldmatrix_x4_trans(t0, t1, t2, t3, &sm.u.p.s_w[st][ldm_h_off +  0u][ldm_sw_col]);
                m5_col_deinterleave_k32(t0, t1, t2, t3, sel_ab, sel_cd, sel_ev, sel_od,
                                        a0_0[0], a1_0[0], a0_0[1], a1_0[1]);
                m5_ldmatrix_x4_trans(t0, t1, t2, t3, &sm.u.p.s_w[st][ldm_h_off + 32u][ldm_sw_col]);
                m5_col_deinterleave_k32(t0, t1, t2, t3, sel_ab, sel_cd, sel_ev, sel_od,
                                        a2_0[0], a3_0[0], a2_0[1], a3_0[1]);
                m5_ldmatrix_x4_trans(t0, t1, t2, t3, &sm.u.p.s_w[st][ldm_h_off + 64u][ldm_sw_col]);
                m5_col_deinterleave_k32(t0, t1, t2, t3, sel_ab, sel_cd, sel_ev, sel_od,
                                        a0_1[0], a1_1[0], a0_1[1], a1_1[1]);
                m5_ldmatrix_x4_trans(t0, t1, t2, t3, &sm.u.p.s_w[st][ldm_h_off + 96u][ldm_sw_col]);
                m5_col_deinterleave_k32(t0, t1, t2, t3, sel_ab, sel_cd, sel_ev, sel_od,
                                        a2_1[0], a3_1[0], a2_1[1], a3_1[1]);
            }

            #pragma unroll
            for (int q4 = 0; q4 < 2; ++q4) {
                const uint32_t tok_q4 = tok_base + (uint32_t)q4 * 32u;
                if (tok_q4 >= batch) break;
                const uint32_t ns0    = (uint32_t)q4 * 4u;
                const uint32_t sfb_hi = (tid4 < 2u || tok_q4 + 16u < batch) ? sm.u.p.s_x_sf[xs][tok_q4 + tid4 * 8u + gid] : 0u;
                const uint32_t ra     = tok_q4 + ldm_tok_off;
                const uint32_t rb     = ra + 16u;
                uint32_t b0, b1, b2, b3, nb0, nb1, nb2, nb3;
                m5_ldmatrix_x4(b0, b1, b2, b3,     &sm.u.p.s_x_hi[xs][ra][m5_swiz_mxf4_c4(ra, ldm_c4_b)]);
                m5_ldmatrix_x4(nb0, nb1, nb2, nb3, &sm.u.p.s_x_hi[xs][ra][m5_swiz_mxf4_c4(ra, 2u + ldm_c4_b)]);
                mma_m16n8k64_mxf4_ue8m0<0u, 0u, 0u>(d0[0][ns0+0u], d1[0][ns0+0u], d2[0][ns0+0u], d3[0][ns0+0u], a0_0[0], a1_0[0], a2_0[0], a3_0[0], b0, b1, sfa0, sfb_hi);
                mma_m16n8k64_mxf4_ue8m0<0u, 0u, 1u>(d0[0][ns0+1u], d1[0][ns0+1u], d2[0][ns0+1u], d3[0][ns0+1u], a0_0[0], a1_0[0], a2_0[0], a3_0[0], b2, b3, sfa0, sfb_hi);
                mma_m16n8k64_mxf4_ue8m0<0u, 0u, 0u>(d0[1][ns0+0u], d1[1][ns0+0u], d2[1][ns0+0u], d3[1][ns0+0u], a0_0[1], a1_0[1], a2_0[1], a3_0[1], b0, b1, sfa1, sfb_hi);
                mma_m16n8k64_mxf4_ue8m0<0u, 0u, 1u>(d0[1][ns0+1u], d1[1][ns0+1u], d2[1][ns0+1u], d3[1][ns0+1u], a0_0[1], a1_0[1], a2_0[1], a3_0[1], b2, b3, sfa1, sfb_hi);
                if (tok_q4 + 16u < batch) {
                    m5_ldmatrix_x4(b0, b1, b2, b3, &sm.u.p.s_x_hi[xs][rb][m5_swiz_mxf4_c4(rb, ldm_c4_b)]);
                    mma_m16n8k64_mxf4_ue8m0<2u, 2u, 0u>(d0[0][ns0+0u], d1[0][ns0+0u], d2[0][ns0+0u], d3[0][ns0+0u], a0_1[0], a1_1[0], a2_1[0], a3_1[0], nb0, nb1, sfa0, sfb_hi);
                    mma_m16n8k64_mxf4_ue8m0<2u, 2u, 1u>(d0[0][ns0+1u], d1[0][ns0+1u], d2[0][ns0+1u], d3[0][ns0+1u], a0_1[0], a1_1[0], a2_1[0], a3_1[0], nb2, nb3, sfa0, sfb_hi);
                    mma_m16n8k64_mxf4_ue8m0<2u, 2u, 0u>(d0[1][ns0+0u], d1[1][ns0+0u], d2[1][ns0+0u], d3[1][ns0+0u], a0_1[1], a1_1[1], a2_1[1], a3_1[1], nb0, nb1, sfa1, sfb_hi);
                    mma_m16n8k64_mxf4_ue8m0<2u, 2u, 1u>(d0[1][ns0+1u], d1[1][ns0+1u], d2[1][ns0+1u], d3[1][ns0+1u], a0_1[1], a1_1[1], a2_1[1], a3_1[1], nb2, nb3, sfa1, sfb_hi);
                    m5_ldmatrix_x4(nb0, nb1, nb2, nb3, &sm.u.p.s_x_hi[xs][rb][m5_swiz_mxf4_c4(rb, 2u + ldm_c4_b)]);
                    mma_m16n8k64_mxf4_ue8m0<0u, 0u, 2u>(d0[0][ns0+2u], d1[0][ns0+2u], d2[0][ns0+2u], d3[0][ns0+2u], a0_0[0], a1_0[0], a2_0[0], a3_0[0], b0, b1, sfa0, sfb_hi);
                    mma_m16n8k64_mxf4_ue8m0<0u, 0u, 3u>(d0[0][ns0+3u], d1[0][ns0+3u], d2[0][ns0+3u], d3[0][ns0+3u], a0_0[0], a1_0[0], a2_0[0], a3_0[0], b2, b3, sfa0, sfb_hi);
                    mma_m16n8k64_mxf4_ue8m0<0u, 0u, 2u>(d0[1][ns0+2u], d1[1][ns0+2u], d2[1][ns0+2u], d3[1][ns0+2u], a0_0[1], a1_0[1], a2_0[1], a3_0[1], b0, b1, sfa1, sfb_hi);
                    mma_m16n8k64_mxf4_ue8m0<0u, 0u, 3u>(d0[1][ns0+3u], d1[1][ns0+3u], d2[1][ns0+3u], d3[1][ns0+3u], a0_0[1], a1_0[1], a2_0[1], a3_0[1], b2, b3, sfa1, sfb_hi);
                    mma_m16n8k64_mxf4_ue8m0<2u, 2u, 2u>(d0[0][ns0+2u], d1[0][ns0+2u], d2[0][ns0+2u], d3[0][ns0+2u], a0_1[0], a1_1[0], a2_1[0], a3_1[0], nb0, nb1, sfa0, sfb_hi);
                    mma_m16n8k64_mxf4_ue8m0<2u, 2u, 3u>(d0[0][ns0+3u], d1[0][ns0+3u], d2[0][ns0+3u], d3[0][ns0+3u], a0_1[0], a1_1[0], a2_1[0], a3_1[0], nb2, nb3, sfa0, sfb_hi);
                    mma_m16n8k64_mxf4_ue8m0<2u, 2u, 2u>(d0[1][ns0+2u], d1[1][ns0+2u], d2[1][ns0+2u], d3[1][ns0+2u], a0_1[1], a1_1[1], a2_1[1], a3_1[1], nb0, nb1, sfa1, sfb_hi);
                    mma_m16n8k64_mxf4_ue8m0<2u, 2u, 3u>(d0[1][ns0+3u], d1[1][ns0+3u], d2[1][ns0+3u], d3[1][ns0+3u], a0_1[1], a1_1[1], a2_1[1], a3_1[1], nb2, nb3, sfa1, sfb_hi);
                } else {
                    mma_m16n8k64_mxf4_ue8m0<2u, 2u, 0u>(d0[0][ns0+0u], d1[0][ns0+0u], d2[0][ns0+0u], d3[0][ns0+0u], a0_1[0], a1_1[0], a2_1[0], a3_1[0], nb0, nb1, sfa0, sfb_hi);
                    mma_m16n8k64_mxf4_ue8m0<2u, 2u, 1u>(d0[0][ns0+1u], d1[0][ns0+1u], d2[0][ns0+1u], d3[0][ns0+1u], a0_1[0], a1_1[0], a2_1[0], a3_1[0], nb2, nb3, sfa0, sfb_hi);
                    mma_m16n8k64_mxf4_ue8m0<2u, 2u, 0u>(d0[1][ns0+0u], d1[1][ns0+0u], d2[1][ns0+0u], d3[1][ns0+0u], a0_1[1], a1_1[1], a2_1[1], a3_1[1], nb0, nb1, sfa1, sfb_hi);
                    mma_m16n8k64_mxf4_ue8m0<2u, 2u, 1u>(d0[1][ns0+1u], d1[1][ns0+1u], d2[1][ns0+1u], d3[1][ns0+1u], a0_1[1], a1_1[1], a2_1[1], a3_1[1], nb2, nb3, sfa1, sfb_hi);
                }
            }
        }
        st = st1;
    }

    m5_pdl_signal(pdl_flags);

    if (tid == 0u) {
        const uint32_t prev = m5_atom_global_acq_rel_add_u32(&d_tiles[tile_id].done_cnt, 1u);
        sm.s_is_last = (prev == (gridDim.x - 1u)) ? 1u : 0u;
    }
    __syncthreads();
    if (sm.s_is_last && ((((uintptr_t)mid_1t_bytes) & 127u) == 0u)) {
        const uint32_t total_lines = batch * (mid_row_stride >> 7);
        const uint8_t* base        = mid_1t_bytes + (size_t)tok_start * mid_row_stride;
        for (uint32_t li = tid; li < total_lines; li += 256u) l2_discard_128b(base + (size_t)li * 128u);
    }
    if (wm_active) {
        #pragma unroll
        for (uint32_t ns = 0u; ns < 8u; ++ns) {
            if (tok_base + ns * 8u >= batch) break;
            const uint32_t ta = tok_base + ns * 8u + tid4 * 2u;
            const uint32_t tb = ta + 1u;
            #pragma unroll
            for (uint32_t im = 0u; im < 2u; ++im) {
                const uint32_t r0 = wn * 32u + gid * 4u + im * 2u;
                const uint32_t r1 = r0 + 1u;
                if (ta < batch) { sm.u.out_bf16[ta][r0] = __float2bfloat16_rn(d0[im][ns]); sm.u.out_bf16[ta][r1] = __float2bfloat16_rn(d2[im][ns]); }
                if (tb < batch) { sm.u.out_bf16[tb][r0] = __float2bfloat16_rn(d1[im][ns]); sm.u.out_bf16[tb][r1] = __float2bfloat16_rn(d3[im][ns]); }
            }
        }
    }
    __syncthreads();
    const uint32_t c0 = lane * 4u;
    for (uint32_t tok = warp; tok < batch; tok += 8u) {
        float* dst = acc_scratch + (size_t)sm.s_toks[tok] * latent_dim + row_base;
        if (row_base + c0 + 4u <= latent_dim) {
            const uint2 v0 = *reinterpret_cast<const uint2*>(&sm.u.out_bf16[tok][c0]);
            m5_red_add_f32x4(dst + c0, bf16x2_lo_f32(v0.x), bf16x2_hi_f32(v0.x),
                             bf16x2_lo_f32(v0.y), bf16x2_hi_f32(v0.y));
        }
    }
#else
    (void)tmapW; (void)tmapW_keep; (void)mid_1t_bytes; (void)s2_col; (void)d_tiles; (void)d_num_tiles;
    (void)d_sorted_tok; (void)acc_scratch; (void)latent_dim; (void)inter_dim;
    (void)mid_row_stride; (void)pdl_flags;
#endif
}

/* Wave 18: Non-TMA / arbitrary D_lat%128==0 OMMA.SF.16864 MXFP4 Down-Proj on w2_col / s2_col (T >= 64).
 * Grid: (latent_dim / 128, max_tiles), Block: 128 threads (4 warps x 32 outputs = 128 outputs/CTA). */
template <uint32_t BM>
__global__ void __launch_bounds__(128) k_m5_moe_mxfp4_down_2term_col(
    const uint8_t* __restrict__ mid_1t_bytes,
    const uint8_t* __restrict__ w2_col,
    const uint8_t* __restrict__ s2_col,
    const M5MoeTileMeta* __restrict__ d_tiles,
    const uint32_t* __restrict__ d_num_tiles,
    const int32_t* __restrict__ d_sorted_tok,
    float* __restrict__ acc_scratch,
    uint32_t latent_dim,
    uint32_t inter_dim,
    uint32_t mid_row_stride)
{
    constexpr uint32_t NS = BM / 8u;
    const uint32_t num_tiles = d_num_tiles[0];
    if (blockIdx.y >= num_tiles) return;
    const uint32_t tile_id = num_tiles - 1u - blockIdx.y;

    const M5MoeTileMeta tm   = d_tiles[tile_id];
    const uint32_t e         = (uint32_t)tm.expert & 0x7fffu;
    const bool     evict_w   = (((uint32_t)tm.expert & 0x8000u) != 0u);
    const uint32_t batch     = tm.tok_cnt;
    const uint32_t tok_start = tm.tok_start;

    const uint32_t tid      = threadIdx.x;
    const uint32_t warp     = tid >> 5;
    const uint32_t lane     = tid & 31u;
    const uint32_t gid      = lane >> 2;
    const uint32_t tid4     = lane & 3u;
    const uint32_t row_base = blockIdx.x * 128u;
    const uint32_t half_d   = latent_dim >> 1;
    const uint32_t scale_j  = inter_dim >> 5;
    const uint32_t n_k128   = inter_dim >> 7;
    const uint64_t w_pol    = m5_l2_policy_for_tile(evict_w);

    __shared__ uint32_t s_toks[BM];
    __shared__ alignas(16) uint4    s_w[128u][5u];   /* 10 KiB (padded stride 5 -> 0 bank conflicts!) */
    __shared__ alignas(16) uint4    s_x_hi[BM][4u];  /* 4 KiB (BM=64) or 8 KiB (BM=128) */
    __shared__ alignas(16) uint32_t s_x_sf[BM];
    __shared__ alignas(16) uint32_t s_wsb[128u];     /* 512 B (4 kg bytes per output dim) */

    if (tid < BM) {
        s_toks[tid] = (tid < batch) ? (uint32_t)d_sorted_tok[tok_start + tid] : 0u;
    }
    __syncthreads();

    const uint8_t* const w_e            = w2_col + (size_t)e * inter_dim * half_d + (row_base >> 1);
    const uint8_t* const s_e            = s2_col + (size_t)e * scale_j * latent_dim + row_base;
    const uint8_t* const tile_base      = mid_1t_bytes + (size_t)tok_start * mid_row_stride;
    const bool           interl_ch      = ((batch & 3u) == 0u);
    const size_t         q_chunk_stride = (size_t)batch * (interl_ch ? 68u : 64u);
    const uint8_t* const sf_tile_base   = tile_base + (size_t)batch * (interl_ch ? 64u : (inter_dim >> 1));
    const size_t         sf_chunk_stride = (size_t)batch * (interl_ch ? 68u : 4u);

    float d0[2][NS], d1[2][NS], d2[2][NS], d3[2][NS];
    #pragma unroll
    for (uint32_t im = 0u; im < 2u; ++im) {
        #pragma unroll
        for (uint32_t ns = 0u; ns < NS; ++ns) {
            d0[im][ns] = 0.0f; d1[im][ns] = 0.0f; d2[im][ns] = 0.0f; d3[im][ns] = 0.0f;
        }
    }

    const uint32_t ldm_m      = lane >> 3;
    const uint32_t ldm_i      = lane & 7u;
    const uint32_t ldm_t4     = ldm_i >> 1;
    const uint32_t ldm_p      = ldm_i & 1u;
    const uint32_t ldm_h_off  = (ldm_t4 << 3) + ((ldm_m ^ ldm_t4) << 1) + ldm_p;
    const uint32_t sel_ab     = (tid4 & 1u) ? 0x2064u : 0x6420u;
    const uint32_t sel_cd     = (tid4 & 1u) ? 0x3175u : 0x7531u;
    const uint32_t sel_ev     = (tid4 & 2u) ? 0x2064u : 0x6420u;
    const uint32_t sel_od     = (tid4 & 2u) ? 0x3175u : 0x7531u;
    const uint32_t ldm_tok_off = ((lane >> 4) * 8u) + (lane & 7u);
    const uint32_t ldm_c4_b   = (lane >> 3) & 1u;
    const uint32_t lr_sf0     = warp * 32u + gid * 4u + (tid4 & 1u);
    const uint32_t lr_sf1     = lr_sf0 + 2u;
    const bool     v_sf0      = (tid4 < 2u) && (row_base + lr_sf0 < latent_dim);
    const bool     v_sf1      = (tid4 < 2u) && (row_base + lr_sf1 < latent_dim);

    const uint32_t w_c4 = tid & 3u;
    const uint32_t w_r0 = tid >> 2; /* 0..31 */

    for (uint32_t k128 = 0u; k128 < n_k128; ++k128) {
        const uint32_t h_base = k128 << 7;
        /* Load 128 x 64B of w2_col -> s_w[128][5] */
        #pragma unroll
        for (uint32_t it = 0u; it < 4u; ++it) {
            const uint32_t hr = it * 32u + w_r0;
            s_w[hr][w_c4] = m5_ld_pol_u4(w_e + (size_t)(h_base + hr) * half_d + (size_t)w_c4 * 16u, w_pol);
        }
        /* Load 4 x 128B of s2_col -> s_wsb[128] */
        {
            const uint32_t kg0 = k128 << 2;
            const uint8_t s0 = (row_base + tid < latent_dim) ? (uint8_t)m5_ld_pol_u8(s_e + (size_t)(kg0 + 0u) * latent_dim + tid, w_pol) : 0u;
            const uint8_t s1 = (row_base + tid < latent_dim) ? (uint8_t)m5_ld_pol_u8(s_e + (size_t)(kg0 + 1u) * latent_dim + tid, w_pol) : 0u;
            const uint8_t s2 = (row_base + tid < latent_dim) ? (uint8_t)m5_ld_pol_u8(s_e + (size_t)(kg0 + 2u) * latent_dim + tid, w_pol) : 0u;
            const uint8_t s3 = (row_base + tid < latent_dim) ? (uint8_t)m5_ld_pol_u8(s_e + (size_t)(kg0 + 3u) * latent_dim + tid, w_pol) : 0u;
            s_wsb[tid] = (uint32_t)s0 | ((uint32_t)s1 << 8) | ((uint32_t)s2 << 16) | ((uint32_t)s3 << 24);
        }
        /* Load mid_1t_bytes for BM tokens (BM==128 uses tile-chunked layout; BM==64 uses per-row mid_row_stride layout). */
        if constexpr (BM == 128u) {
            const uint8_t* const q_src = tile_base + (size_t)k128 * q_chunk_stride;
            for (uint32_t idx = tid; idx < BM * 4u; idx += 128u) {
                const uint32_t tloc = idx >> 2;
                const uint32_t c4   = idx & 3u;
                s_x_hi[tloc][m5_swiz_mxf4_c4(tloc, c4)] = (tloc < batch)
                    ? *reinterpret_cast<const uint4*>(q_src + (size_t)tloc * 64u + (size_t)c4 * 16u)
                    : make_uint4(0u, 0u, 0u, 0u);
            }
            if (tid < BM) {
                s_x_sf[tid] = (tid < batch)
                    ? *reinterpret_cast<const uint32_t*>(sf_tile_base + (size_t)k128 * sf_chunk_stride + (size_t)tid * 4u)
                    : 0u;
            }
        } else {
            for (uint32_t idx = tid; idx < BM * 4u; idx += 128u) {
                const uint32_t tloc = idx >> 2;
                const uint32_t c4   = idx & 3u;
                const uint8_t* row_src = tile_base + (size_t)tloc * mid_row_stride;
                s_x_hi[tloc][m5_swiz_mxf4_c4(tloc, c4)] = (tloc < batch)
                    ? *reinterpret_cast<const uint4*>(row_src + (size_t)k128 * 64u + (size_t)c4 * 16u)
                    : make_uint4(0u, 0u, 0u, 0u);
            }
            if (tid < BM) {
                const uint8_t* row_src = tile_base + (size_t)tid * mid_row_stride;
                s_x_sf[tid] = (tid < batch)
                    ? *reinterpret_cast<const uint32_t*>(row_src + (inter_dim >> 1) + (size_t)k128 * 4u)
                    : 0u;
            }
        }
        __syncthreads();

        const uint32_t sfa0 = v_sf0 ? s_wsb[lr_sf0] : 0u;
        const uint32_t sfa1 = v_sf1 ? s_wsb[lr_sf1] : 0u;
        uint32_t a0_0[2], a1_0[2], a2_0[2], a3_0[2], a0_1[2], a1_1[2], a2_1[2], a3_1[2];
        {
            uint32_t t0, t1, t2, t3;
            m5_ldmatrix_x4_trans(t0, t1, t2, t3, &s_w[ldm_h_off +  0u][warp]);
            m5_col_deinterleave_k32(t0, t1, t2, t3, sel_ab, sel_cd, sel_ev, sel_od, a0_0[0], a1_0[0], a0_0[1], a1_0[1]);
            m5_ldmatrix_x4_trans(t0, t1, t2, t3, &s_w[ldm_h_off + 32u][warp]);
            m5_col_deinterleave_k32(t0, t1, t2, t3, sel_ab, sel_cd, sel_ev, sel_od, a2_0[0], a3_0[0], a2_0[1], a3_0[1]);
            m5_ldmatrix_x4_trans(t0, t1, t2, t3, &s_w[ldm_h_off + 64u][warp]);
            m5_col_deinterleave_k32(t0, t1, t2, t3, sel_ab, sel_cd, sel_ev, sel_od, a0_1[0], a1_1[0], a0_1[1], a1_1[1]);
            m5_ldmatrix_x4_trans(t0, t1, t2, t3, &s_w[ldm_h_off + 96u][warp]);
            m5_col_deinterleave_k32(t0, t1, t2, t3, sel_ab, sel_cd, sel_ev, sel_od, a2_1[0], a3_1[0], a2_1[1], a3_1[1]);
        }

        constexpr uint32_t NQ4 = BM / 32u;
        #pragma unroll
        for (uint32_t q4 = 0u; q4 < NQ4; ++q4) {
            const uint32_t tok_q4 = q4 * 32u;
            if (tok_q4 >= batch) break;
            const uint32_t ns0    = q4 * 4u;
            const uint32_t sfb_hi = (tid4 < 2u || tok_q4 + 16u < batch) ? s_x_sf[tok_q4 + tid4 * 8u + gid] : 0u;
            const uint32_t ra     = tok_q4 + ldm_tok_off;
            const uint32_t rb     = ra + 16u;
            uint32_t b0, b1, b2, b3, nb0, nb1, nb2, nb3;
            m5_ldmatrix_x4(b0, b1, b2, b3,     &s_x_hi[ra][m5_swiz_mxf4_c4(ra, ldm_c4_b)]);
            m5_ldmatrix_x4(nb0, nb1, nb2, nb3, &s_x_hi[ra][m5_swiz_mxf4_c4(ra, 2u + ldm_c4_b)]);
            mma_m16n8k64_mxf4_ue8m0<0u, 0u, 0u>(d0[0][ns0+0u], d1[0][ns0+0u], d2[0][ns0+0u], d3[0][ns0+0u], a0_0[0], a1_0[0], a2_0[0], a3_0[0], b0, b1, sfa0, sfb_hi);
            mma_m16n8k64_mxf4_ue8m0<0u, 0u, 1u>(d0[0][ns0+1u], d1[0][ns0+1u], d2[0][ns0+1u], d3[0][ns0+1u], a0_0[0], a1_0[0], a2_0[0], a3_0[0], b2, b3, sfa0, sfb_hi);
            mma_m16n8k64_mxf4_ue8m0<0u, 0u, 0u>(d0[1][ns0+0u], d1[1][ns0+0u], d2[1][ns0+0u], d3[1][ns0+0u], a0_0[1], a1_0[1], a2_0[1], a3_0[1], b0, b1, sfa1, sfb_hi);
            mma_m16n8k64_mxf4_ue8m0<0u, 0u, 1u>(d0[1][ns0+1u], d1[1][ns0+1u], d2[1][ns0+1u], d3[1][ns0+1u], a0_0[1], a1_0[1], a2_0[1], a3_0[1], b2, b3, sfa1, sfb_hi);
            if (tok_q4 + 16u < batch) {
                m5_ldmatrix_x4(b0, b1, b2, b3, &s_x_hi[rb][m5_swiz_mxf4_c4(rb, ldm_c4_b)]);
                mma_m16n8k64_mxf4_ue8m0<2u, 2u, 0u>(d0[0][ns0+0u], d1[0][ns0+0u], d2[0][ns0+0u], d3[0][ns0+0u], a0_1[0], a1_1[0], a2_1[0], a3_1[0], nb0, nb1, sfa0, sfb_hi);
                mma_m16n8k64_mxf4_ue8m0<2u, 2u, 1u>(d0[0][ns0+1u], d1[0][ns0+1u], d2[0][ns0+1u], d3[0][ns0+1u], a0_1[0], a1_1[0], a2_1[0], a3_1[0], nb2, nb3, sfa0, sfb_hi);
                mma_m16n8k64_mxf4_ue8m0<2u, 2u, 0u>(d0[1][ns0+0u], d1[1][ns0+0u], d2[1][ns0+0u], d3[1][ns0+0u], a0_1[1], a1_1[1], a2_1[1], a3_1[1], nb0, nb1, sfa1, sfb_hi);
                mma_m16n8k64_mxf4_ue8m0<2u, 2u, 1u>(d0[1][ns0+1u], d1[1][ns0+1u], d2[1][ns0+1u], d3[1][ns0+1u], a0_1[1], a1_1[1], a2_1[1], a3_1[1], nb2, nb3, sfa1, sfb_hi);
                m5_ldmatrix_x4(nb0, nb1, nb2, nb3, &s_x_hi[rb][m5_swiz_mxf4_c4(rb, 2u + ldm_c4_b)]);
                mma_m16n8k64_mxf4_ue8m0<0u, 0u, 2u>(d0[0][ns0+2u], d1[0][ns0+2u], d2[0][ns0+2u], d3[0][ns0+2u], a0_0[0], a1_0[0], a2_0[0], a3_0[0], b0, b1, sfa0, sfb_hi);
                mma_m16n8k64_mxf4_ue8m0<0u, 0u, 3u>(d0[0][ns0+3u], d1[0][ns0+3u], d2[0][ns0+3u], d3[0][ns0+3u], a0_0[0], a1_0[0], a2_0[0], a3_0[0], b2, b3, sfa0, sfb_hi);
                mma_m16n8k64_mxf4_ue8m0<0u, 0u, 2u>(d0[1][ns0+2u], d1[1][ns0+2u], d2[1][ns0+2u], d3[1][ns0+2u], a0_0[1], a1_0[1], a2_0[1], a3_0[1], b0, b1, sfa1, sfb_hi);
                mma_m16n8k64_mxf4_ue8m0<0u, 0u, 3u>(d0[1][ns0+3u], d1[1][ns0+3u], d2[1][ns0+3u], d3[1][ns0+3u], a0_0[1], a1_0[1], a2_0[1], a3_0[1], b2, b3, sfa1, sfb_hi);
                mma_m16n8k64_mxf4_ue8m0<2u, 2u, 2u>(d0[0][ns0+2u], d1[0][ns0+2u], d2[0][ns0+2u], d3[0][ns0+2u], a0_1[0], a1_1[0], a2_1[0], a3_1[0], nb0, nb1, sfa0, sfb_hi);
                mma_m16n8k64_mxf4_ue8m0<2u, 2u, 3u>(d0[0][ns0+3u], d1[0][ns0+3u], d2[0][ns0+3u], d3[0][ns0+3u], a0_1[0], a1_1[0], a2_1[0], a3_1[0], nb2, nb3, sfa0, sfb_hi);
                mma_m16n8k64_mxf4_ue8m0<2u, 2u, 2u>(d0[1][ns0+2u], d1[1][ns0+2u], d2[1][ns0+2u], d3[1][ns0+2u], a0_1[1], a1_1[1], a2_1[1], a3_1[1], nb0, nb1, sfa1, sfb_hi);
                mma_m16n8k64_mxf4_ue8m0<2u, 2u, 3u>(d0[1][ns0+3u], d1[1][ns0+3u], d2[1][ns0+3u], d3[1][ns0+3u], a0_1[1], a1_1[1], a2_1[1], a3_1[1], nb2, nb3, sfa1, sfb_hi);
            } else {
                mma_m16n8k64_mxf4_ue8m0<2u, 2u, 0u>(d0[0][ns0+0u], d1[0][ns0+0u], d2[0][ns0+0u], d3[0][ns0+0u], a0_1[0], a1_1[0], a2_1[0], a3_1[0], nb0, nb1, sfa0, sfb_hi);
                mma_m16n8k64_mxf4_ue8m0<2u, 2u, 1u>(d0[0][ns0+1u], d1[0][ns0+1u], d2[0][ns0+1u], d3[0][ns0+1u], a0_1[0], a1_1[0], a2_1[0], a3_1[0], nb2, nb3, sfa0, sfb_hi);
                mma_m16n8k64_mxf4_ue8m0<2u, 2u, 0u>(d0[1][ns0+0u], d1[1][ns0+0u], d2[1][ns0+0u], d3[1][ns0+0u], a0_1[1], a1_1[1], a2_1[1], a3_1[1], nb0, nb1, sfa1, sfb_hi);
                mma_m16n8k64_mxf4_ue8m0<2u, 2u, 1u>(d0[1][ns0+1u], d1[1][ns0+1u], d2[1][ns0+1u], d3[1][ns0+1u], a0_1[1], a1_1[1], a2_1[1], a3_1[1], nb2, nb3, sfa1, sfb_hi);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        if (ns * 8u >= batch) break;
        const uint32_t ta = ns * 8u + tid4 * 2u;
        const uint32_t tb = ta + 1u;
        #pragma unroll
        for (uint32_t im = 0u; im < 2u; ++im) {
            const uint32_t r0 = row_base + warp * 32u + gid * 4u + im * 2u;
            const uint32_t r1 = r0 + 1u;
            if (ta < batch) {
                float* dst = acc_scratch + (size_t)s_toks[ta] * latent_dim;
                if (r0 < latent_dim) atomicAdd(dst + r0, __bfloat162float(__float2bfloat16_rn(d0[im][ns])));
                if (r1 < latent_dim) atomicAdd(dst + r1, __bfloat162float(__float2bfloat16_rn(d2[im][ns])));
            }
            if (tb < batch) {
                float* dst = acc_scratch + (size_t)s_toks[tb] * latent_dim;
                if (r0 < latent_dim) atomicAdd(dst + r0, __bfloat162float(__float2bfloat16_rn(d1[im][ns])));
                if (r1 < latent_dim) atomicAdd(dst + r1, __bfloat162float(__float2bfloat16_rn(d3[im][ns])));
            }
        }
    }
}

/* Wave 18: 16 <= T < 64 Token-Grouped MXFP4 Down-Proj on w2_col / s2_col.
 * Uses exact p=0..3 HMMA.16816 K-block order matching row-major k_m5_moe_mxfp4_down_tc<BM> (0-ULP bit-exact!)
 * with zero-tile skip when all batch*128 activations in a K=128 block are exact zero.
 * Grid: (ceil(latent_dim/64), max_tiles), Block: 128. */
template <uint32_t BM>
__global__ void __launch_bounds__(128) k_m5_moe_mxfp4_down_tc_col(
    const __nv_bfloat16* __restrict__ mid_in,
    const uint8_t* __restrict__ w2_col,
    const uint8_t* __restrict__ s2_col,
    const M5MoeTileMeta* __restrict__ d_tiles,
    const uint32_t* __restrict__ d_num_tiles,
    const int32_t* __restrict__ d_sorted_tok,
    float* __restrict__ acc_scratch,
    uint32_t latent_dim,
    uint32_t inter_dim)
{
    constexpr uint32_t NS = BM / 8u;
    const uint32_t tile_id = blockIdx.y;
    if (tile_id >= d_num_tiles[0]) return;

    const M5MoeTileMeta tm   = d_tiles[tile_id];
    const uint32_t e         = (uint32_t)tm.expert & 0x7fffu;
    const bool     evict_w   = (((uint32_t)tm.expert & 0x8000u) != 0u);
    const uint32_t batch     = tm.tok_cnt;
    const uint32_t tok_start = tm.tok_start;
    if (batch == 0u) return;

    const uint32_t tid      = threadIdx.x;
    const uint32_t warp     = tid >> 5;
    const uint32_t lane     = tid & 31u;
    const uint32_t g        = lane >> 2;
    const uint32_t t        = lane & 3u;
    const uint32_t bm0      = blockIdx.x * 64u;
    const uint32_t half_d   = latent_dim >> 1;
    const uint32_t n_blk32  = inter_dim >> 5;
    const uint64_t l2_pol   = m5_l2_policy_for_tile(evict_w);

    auto e2m1x2_to_bf16x2 = [](uint32_t b_u32) -> uint32_t {
        uint32_t out;
        asm("{\n\t"
            ".reg .b8 b0;\n\t"
            "cvt.u8.u32 b0, %1;\n\t"
            "cvt.rn.bf16x2.e2m1x2 %0, b0;\n\t"
            "}"
            : "=r"(out) : "r"(b_u32));
        return out;
    };

    __shared__ uint32_t s_toks[BM];
    __shared__ alignas(16) uint4   s_x[BM][16u];
    __shared__ alignas(16) uint8_t s_w[128u][36u];
    __shared__ alignas(16) uint8_t s_sc[4u][64u];

    if (tid < BM) {
        s_toks[tid] = (tid < batch) ? (uint32_t)d_sorted_tok[tok_start + tid] : 0u;
    }
    __syncthreads();

    float d0[NS], d1[NS], d2[NS], d3[NS];
    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) { d0[ns] = 0.0f; d1[ns] = 0.0f; d2[ns] = 0.0f; d3[ns] = 0.0f; }

    const uint8_t* w_tile = w2_col + (size_t)e * inter_dim * half_d + (bm0 >> 1);
    const uint8_t* s_tile = s2_col + (size_t)e * n_blk32 * latent_dim + bm0;
    const uint32_t w_row_ld  = tid >> 1;
    const uint32_t w_c16_ld  = (tid & 1u) << 4;
    const uint32_t sc_lg_ld  = tid >> 5;
    const uint32_t sc_off_ld = (tid & 31u) << 1;
    const bool     w_valid   = (bm0 + (w_c16_ld << 1) < latent_dim);
    const bool     sc_valid  = (bm0 + sc_off_ld < latent_dim);
    const uint32_t c8_load   = tid & 15u;
    const uint32_t row_off   = tid >> 4;
    const uint32_t lr0       = warp * 16u + g * 2u;
    const uint32_t lr1       = lr0 + 1u;
    const uint32_t b_col     = warp * 8u + g;

    for (uint32_t k0 = 0u; k0 < inter_dim; k0 += 128u) {
        uint32_t nz_bits = 0u;
        #pragma unroll
        for (uint32_t rb = 0u; rb < BM; rb += 8u) {
            if (rb >= batch) break;
            const uint32_t tok = rb + row_off;
            const uint4 xv = (tok < batch)
                ? *reinterpret_cast<const uint4*>(mid_in + (size_t)(tok_start + tok) * inter_dim + k0 + c8_load * 8u)
                : make_uint4(0u, 0u, 0u, 0u);
            s_x[tok][m5_swiz_k128_u4(tok, c8_load)] = xv;
            nz_bits |= ((xv.x | xv.y | xv.z | xv.w) & 0x7FFF7FFFu);
        }
        /* Exact 0-ULP skip when every activation in this K=128 block is exact zero. */
        if (__syncthreads_or(nz_bits != 0u) == 0) continue;

        const uint32_t kg_b = k0 >> 5;
        const uint4 wv0 = w_valid ? m5_ld_pol_u4(w_tile + (size_t)(k0 + w_row_ld) * half_d + w_c16_ld, l2_pol)
                                  : make_uint4(0u, 0u, 0u, 0u);
        const uint4 wv1 = w_valid ? m5_ld_pol_u4(w_tile + (size_t)(k0 + 64u + w_row_ld) * half_d + w_c16_ld, l2_pol)
                                  : make_uint4(0u, 0u, 0u, 0u);
        const uint32_t scu = sc_valid ? m5_ld_pol_u16(s_tile + (size_t)(kg_b + sc_lg_ld) * latent_dim + sc_off_ld, l2_pol) : 0u;

        uint32_t* sw0 = reinterpret_cast<uint32_t*>(&s_w[w_row_ld][w_c16_ld]);
        sw0[0] = wv0.x; sw0[1] = wv0.y; sw0[2] = wv0.z; sw0[3] = wv0.w;
        uint32_t* sw1 = reinterpret_cast<uint32_t*>(&s_w[64u + w_row_ld][w_c16_ld]);
        sw1[0] = wv1.x; sw1[1] = wv1.y; sw1[2] = wv1.z; sw1[3] = wv1.w;
        s_sc[sc_lg_ld][sc_off_ld + 0u] = (uint8_t)(scu & 0xFFu);
        s_sc[sc_lg_ld][sc_off_ld + 1u] = (uint8_t)(scu >> 8);
        __syncthreads();

        const uint32_t sc0 = m5_ue8m0_to_bf16x2(s_sc[t][lr0]);
        const uint32_t sc1 = m5_ue8m0_to_bf16x2(s_sc[t][lr1]);

        #pragma unroll
        for (uint32_t p = 0u; p < 4u; ++p) {
            const uint32_t hb = t * 32u + p * 8u;
            const uint32_t u0 = e2m1x2_to_bf16x2(s_w[hb + 0u][b_col]);
            const uint32_t u1 = e2m1x2_to_bf16x2(s_w[hb + 1u][b_col]);
            const uint32_t u2 = e2m1x2_to_bf16x2(s_w[hb + 2u][b_col]);
            const uint32_t u3 = e2m1x2_to_bf16x2(s_w[hb + 3u][b_col]);
            uint32_t a0_0, a1_0, a2_0, a3_0;
            asm("mul.bf16x2 %0, %1, %2;" : "=r"(a0_0) : "r"(__byte_perm(u0, u1, 0x5410u)), "r"(sc0));
            asm("mul.bf16x2 %0, %1, %2;" : "=r"(a1_0) : "r"(__byte_perm(u0, u1, 0x7632u)), "r"(sc1));
            asm("mul.bf16x2 %0, %1, %2;" : "=r"(a2_0) : "r"(__byte_perm(u2, u3, 0x5410u)), "r"(sc0));
            asm("mul.bf16x2 %0, %1, %2;" : "=r"(a3_0) : "r"(__byte_perm(u2, u3, 0x7632u)), "r"(sc1));

            const uint32_t u4 = e2m1x2_to_bf16x2(s_w[hb + 4u][b_col]);
            const uint32_t u5 = e2m1x2_to_bf16x2(s_w[hb + 5u][b_col]);
            const uint32_t u6 = e2m1x2_to_bf16x2(s_w[hb + 6u][b_col]);
            const uint32_t u7 = e2m1x2_to_bf16x2(s_w[hb + 7u][b_col]);
            uint32_t a0_1, a1_1, a2_1, a3_1;
            asm("mul.bf16x2 %0, %1, %2;" : "=r"(a0_1) : "r"(__byte_perm(u4, u5, 0x5410u)), "r"(sc0));
            asm("mul.bf16x2 %0, %1, %2;" : "=r"(a1_1) : "r"(__byte_perm(u4, u5, 0x7632u)), "r"(sc1));
            asm("mul.bf16x2 %0, %1, %2;" : "=r"(a2_1) : "r"(__byte_perm(u6, u7, 0x5410u)), "r"(sc0));
            asm("mul.bf16x2 %0, %1, %2;" : "=r"(a3_1) : "r"(__byte_perm(u6, u7, 0x7632u)), "r"(sc1));

            const uint32_t cs = m5_swiz_k128_u4(g, t * 4u + p);
            #pragma unroll
            for (uint32_t ns = 0u; ns < NS; ++ns) {
                if (ns > 0u && ns * 8u >= batch) break;
                const uint4 xv = s_x[ns * 8u + g][cs];
                mma_m16n8k16_bf16_f32(d0[ns], d1[ns], d2[ns], d3[ns], a0_0, a1_0, a2_0, a3_0, xv.x, xv.y);
                mma_m16n8k16_bf16_f32(d0[ns], d1[ns], d2[ns], d3[ns], a0_1, a1_1, a2_1, a3_1, xv.z, xv.w);
            }
        }
        __syncthreads();
    }

    const uint32_t gr0 = bm0 + lr0;
    const uint32_t gr1 = bm0 + lr1;
    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        if (ns > 0u && ns * 8u >= batch) break;
        const uint32_t ta = ns * 8u + t * 2u;
        const uint32_t tb = ta + 1u;
        if (ta < batch) {
            float* dst = acc_scratch + (size_t)s_toks[ta] * latent_dim;
            if (gr0 < latent_dim) atomicAdd(dst + gr0, __bfloat162float(__float2bfloat16_rn(d0[ns])));
            if (gr1 < latent_dim) atomicAdd(dst + gr1, __bfloat162float(__float2bfloat16_rn(d2[ns])));
        }
        if (tb < batch) {
            float* dst = acc_scratch + (size_t)s_toks[tb] * latent_dim;
            if (gr0 < latent_dim) atomicAdd(dst + gr0, __bfloat162float(__float2bfloat16_rn(d1[ns])));
            if (gr1 < latent_dim) atomicAdd(dst + gr1, __bfloat162float(__float2bfloat16_rn(d3[ns])));
        }
    }
}

/* 8-weight x NS_RUN*8-token HMMA.16816 MMA step (zero warp shuffles, bank-conflict-free SMEM). */
template <uint32_t NS_RUN, uint32_t NS, uint32_t BM>
__device__ __forceinline__ void m5_mxfp4_mma_step8_k128(
    float (&d0)[NS], float (&d1)[NS], float (&d2)[NS], float (&d3)[NS],
    uint32_t q0_w, uint32_t q1_w, uint32_t sc0, uint32_t sc1,
    const uint4 (&s_x)[BM][16], uint32_t g, uint32_t t, uint32_t p)
{
    uint32_t a0_0, a2_0, a0_1, a2_1, a1_0, a3_0, a1_1, a3_1;
    e2m1x8_scaled_to_bf16x2x4_sm121(q0_w, sc0, a0_0, a2_0, a0_1, a2_1);
    e2m1x8_scaled_to_bf16x2x4_sm121(q1_w, sc1, a1_0, a3_0, a1_1, a3_1);
    const uint32_t cs = m5_swiz_k128_u4(g, t * 4u + p);
    #pragma unroll
    for (uint32_t ns = 0u; ns < NS_RUN; ++ns) {
        const uint4 xv = s_x[ns * 8u + g][cs];
        mma_m16n8k16_bf16_f32(d0[ns], d1[ns], d2[ns], d3[ns], a0_0, a1_0, a2_0, a3_0, xv.x, xv.y);
        mma_m16n8k16_bf16_f32(d0[ns], d1[ns], d2[ns], d3[ns], a0_1, a1_1, a2_1, a3_1, xv.z, xv.w);
    }
}

template <uint32_t NS_RUN, uint32_t NS, uint32_t BM>
__device__ __forceinline__ void m5_mxfp4_mma_block_k128(
    float (&d0)[NS], float (&d1)[NS], float (&d2)[NS], float (&d3)[NS],
    const uint4& q0, const uint4& q1, uint32_t sc0, uint32_t sc1,
    const uint4 (&s_x)[BM][16], uint32_t g, uint32_t t)
{
    m5_mxfp4_mma_step8_k128<NS_RUN>(d0, d1, d2, d3, q0.x, q1.x, sc0, sc1, s_x, g, t, 0u);
    m5_mxfp4_mma_step8_k128<NS_RUN>(d0, d1, d2, d3, q0.y, q1.y, sc0, sc1, s_x, g, t, 1u);
    m5_mxfp4_mma_step8_k128<NS_RUN>(d0, d1, d2, d3, q0.z, q1.z, sc0, sc1, s_x, g, t, 2u);
    m5_mxfp4_mma_step8_k128<NS_RUN>(d0, d1, d2, d3, q0.w, q1.w, sc0, sc1, s_x, g, t, 3u);
}

/* Stage 1: Token-Grouped MXFP4 Up-Proj + Clamped ReLU² + Routing Weight.
 * Grid:  (ceil(inter_dim / 64), max_tiles)
 * Block: 128 threads (4 warps x 16 rows = 64 output rows/CTA) */
template <uint32_t BM>
__global__ void __launch_bounds__(128) k_m5_moe_mxfp4_up_tc(
    const __nv_bfloat16* __restrict__ x_latent,
    const uint8_t* __restrict__ up_data,
    const uint8_t* __restrict__ up_scale,
    const M5MoeTileMeta* __restrict__ d_tiles,
    const uint32_t* __restrict__ d_num_tiles,
    const int32_t* __restrict__ d_sorted_tok,
    const float* __restrict__ d_sorted_w,
    __nv_bfloat16* __restrict__ mid_out,
    uint32_t latent_dim,
    uint32_t inter_dim,
    float clamp_val)
{
    constexpr uint32_t NS = BM / 8u;

    const uint32_t tile_id = blockIdx.y;
    if (tile_id >= d_num_tiles[0]) return;

    const M5MoeTileMeta tm   = d_tiles[tile_id];
    const uint32_t e         = (uint32_t)tm.expert & 0x7fffu;
    const bool     evict_w   = (((uint32_t)tm.expert & 0x8000u) != 0u);
    const uint32_t batch     = tm.tok_cnt;
    const uint32_t tok_start = tm.tok_start;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    const uint32_t m_base = blockIdx.x * 64u + warp * 16u;
    const uint32_t r0     = m_base + g;
    const uint32_t r1     = r0 + 8u;
    const bool     v0     = (r0 < inter_dim);
    const bool     v1     = (r1 < inter_dim);

    const uint32_t half_k  = latent_dim >> 1;
    const uint32_t n_blk32 = latent_dim >> 5;
    const uint8_t* wr0 = up_data  + ((uint64_t)e * inter_dim + r0) * half_k;
    const uint8_t* wr1 = up_data  + ((uint64_t)e * inter_dim + r1) * half_k;
    const uint8_t* sr0 = up_scale + ((uint64_t)e * inter_dim + r0) * n_blk32;
    const uint8_t* sr1 = up_scale + ((uint64_t)e * inter_dim + r1) * n_blk32;

    __shared__ uint32_t s_toks[BM];
    __shared__ float    s_w[BM];
    __shared__ uint4    s_x[BM][16];

    if (tid < BM) {
        if (tid < batch) {
            s_toks[tid] = (uint32_t)d_sorted_tok[tok_start + tid];
            s_w[tid]    = d_sorted_w[tok_start + tid];
        } else {
            s_toks[tid] = 0u;
            s_w[tid]    = 0.0f;
        }
    }
    __syncthreads();

    float d0[NS], d1[NS], d2[NS], d3[NS];
    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        d0[ns] = 0.0f; d1[ns] = 0.0f; d2[ns] = 0.0f; d3[ns] = 0.0f;
    }

    const uint64_t pol     = m5_l2_policy_for_tile(evict_w);
    const uint32_t c8_load = tid & 15u;
    const uint32_t row_off = tid >> 4; /* 0..7 */

    for (uint32_t k0 = 0u; k0 < latent_dim; k0 += 128u) {
        const uint32_t k_lane = k0 + t * 32u;
        const uint4    q0     = v0 ? ld_evict_first_u4(wr0 + (k_lane >> 1), pol) : make_uint4(0u, 0u, 0u, 0u);
        const uint4    q1     = v1 ? ld_evict_first_u4(wr1 + (k_lane >> 1), pol) : make_uint4(0u, 0u, 0u, 0u);
        const uint32_t sc0    = v0 ? m5_ue8m0_to_bf16x2(sr0[k_lane >> 5]) : 0u;
        const uint32_t sc1    = v1 ? m5_ue8m0_to_bf16x2(sr1[k_lane >> 5]) : 0u;

        #pragma unroll
        for (uint32_t rb = 0u; rb < BM; rb += 8u) {
            if (rb >= batch) break;
            const uint32_t tok = rb + row_off;
            const uint32_t cs  = m5_swiz_k128_u4(tok, c8_load);
            s_x[tok][cs] = (tok < batch)
                ? *(const uint4*)(x_latent + (uint64_t)s_toks[tok] * latent_dim + k0 + c8_load * 8u)
                : make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        if constexpr (NS == 4u) {
            if (batch <= 8u) {
                m5_mxfp4_mma_block_k128<1u>(d0, d1, d2, d3, q0, q1, sc0, sc1, s_x, g, t);
            } else if (batch <= 16u) {
                m5_mxfp4_mma_block_k128<2u>(d0, d1, d2, d3, q0, q1, sc0, sc1, s_x, g, t);
            } else {
                m5_mxfp4_mma_block_k128<4u>(d0, d1, d2, d3, q0, q1, sc0, sc1, s_x, g, t);
            }
        } else if constexpr (NS == 8u) {
            if (batch <= 8u) {
                m5_mxfp4_mma_block_k128<1u>(d0, d1, d2, d3, q0, q1, sc0, sc1, s_x, g, t);
            } else if (batch <= 16u) {
                m5_mxfp4_mma_block_k128<2u>(d0, d1, d2, d3, q0, q1, sc0, sc1, s_x, g, t);
            } else if (batch <= 32u) {
                m5_mxfp4_mma_block_k128<4u>(d0, d1, d2, d3, q0, q1, sc0, sc1, s_x, g, t);
            } else {
                m5_mxfp4_mma_block_k128<8u>(d0, d1, d2, d3, q0, q1, sc0, sc1, s_x, g, t);
            }
        } else {
            m5_mxfp4_mma_block_k128<NS>(d0, d1, d2, d3, q0, q1, sc0, sc1, s_x, g, t);
        }
        __syncthreads();
    }

    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        if (ns > 0u && ns * 8u >= batch) break;
        const uint32_t ta = ns * 8u + t * 2u;
        const uint32_t tb = ta + 1u;
        if (ta < batch) {
            const float rw = s_w[ta];
            __nv_bfloat16* dst = mid_out + (uint64_t)(tok_start + ta) * inter_dim;
            if (v0) {
                const float x0 = __bfloat162float(__float2bfloat16_rn(d0[ns]));
                const float a0 = __bfloat162float(__float2bfloat16_rn(dev_clamped_relu2(x0, clamp_val)));
                dst[r0] = __float2bfloat16_rn(a0 * rw);
            }
            if (v1) {
                const float x2 = __bfloat162float(__float2bfloat16_rn(d2[ns]));
                const float a2 = __bfloat162float(__float2bfloat16_rn(dev_clamped_relu2(x2, clamp_val)));
                dst[r1] = __float2bfloat16_rn(a2 * rw);
            }
        }
        if (tb < batch) {
            const float rw = s_w[tb];
            __nv_bfloat16* dst = mid_out + (uint64_t)(tok_start + tb) * inter_dim;
            if (v0) {
                const float x1 = __bfloat162float(__float2bfloat16_rn(d1[ns]));
                const float a1 = __bfloat162float(__float2bfloat16_rn(dev_clamped_relu2(x1, clamp_val)));
                dst[r0] = __float2bfloat16_rn(a1 * rw);
            }
            if (v1) {
                const float x3 = __bfloat162float(__float2bfloat16_rn(d3[ns]));
                const float a3 = __bfloat162float(__float2bfloat16_rn(dev_clamped_relu2(x3, clamp_val)));
                dst[r1] = __float2bfloat16_rn(a3 * rw);
            }
        }
    }
}

/* Stage 2: Token-Grouped MXFP4 Down-Proj + FP32 atomicAdd into acc_scratch[T, latent_dim].
 * Grid:  (ceil(latent_dim / 64), max_tiles)
 * Block: 128 threads (4 warps x 16 rows = 64 output rows/CTA) */
template <uint32_t BM>
__global__ void __launch_bounds__(128) k_m5_moe_mxfp4_down_tc(
    const __nv_bfloat16* __restrict__ mid_in,
    const uint8_t* __restrict__ down_data,
    const uint8_t* __restrict__ down_scale,
    const M5MoeTileMeta* __restrict__ d_tiles,
    const uint32_t* __restrict__ d_num_tiles,
    const int32_t* __restrict__ d_sorted_tok,
    float* __restrict__ acc_scratch,
    uint32_t latent_dim,
    uint32_t inter_dim)
{
    constexpr uint32_t NS = BM / 8u;

    const uint32_t tile_id = blockIdx.y;
    if (tile_id >= d_num_tiles[0]) return;

    const M5MoeTileMeta tm   = d_tiles[tile_id];
    const uint32_t e         = (uint32_t)tm.expert & 0x7fffu;
    const bool     evict_w   = (((uint32_t)tm.expert & 0x8000u) != 0u);
    const uint32_t batch     = tm.tok_cnt;
    const uint32_t tok_start = tm.tok_start;

    const uint32_t tid  = threadIdx.x;
    const uint32_t warp = tid >> 5;
    const uint32_t lane = tid & 31u;
    const uint32_t g    = lane >> 2;
    const uint32_t t    = lane & 3u;

    const uint32_t m_base = blockIdx.x * 64u + warp * 16u;
    const uint32_t r0     = m_base + g;
    const uint32_t r1     = r0 + 8u;
    const bool     v0     = (r0 < latent_dim);
    const bool     v1     = (r1 < latent_dim);

    const uint32_t half_k  = inter_dim >> 1;
    const uint32_t n_blk32 = inter_dim >> 5;
    const uint8_t* wr0 = down_data  + ((uint64_t)e * latent_dim + r0) * half_k;
    const uint8_t* wr1 = down_data  + ((uint64_t)e * latent_dim + r1) * half_k;
    const uint8_t* sr0 = down_scale + ((uint64_t)e * latent_dim + r0) * n_blk32;
    const uint8_t* sr1 = down_scale + ((uint64_t)e * latent_dim + r1) * n_blk32;

    __shared__ uint32_t s_toks[BM];
    __shared__ uint4    s_x[BM][16];

    if (tid < BM) {
        s_toks[tid] = (tid < batch) ? (uint32_t)d_sorted_tok[tok_start + tid] : 0u;
    }
    __syncthreads();

    float d0[NS], d1[NS], d2[NS], d3[NS];
    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        d0[ns] = 0.0f; d1[ns] = 0.0f; d2[ns] = 0.0f; d3[ns] = 0.0f;
    }

    const uint64_t pol     = m5_l2_policy_for_tile(evict_w);
    const uint32_t c8_load = tid & 15u;
    const uint32_t row_off = tid >> 4; /* 0..7 */

    for (uint32_t k0 = 0u; k0 < inter_dim; k0 += 128u) {
        const uint32_t k_lane = k0 + t * 32u;
        const uint4    q0     = v0 ? ld_evict_first_u4(wr0 + (k_lane >> 1), pol) : make_uint4(0u, 0u, 0u, 0u);
        const uint4    q1     = v1 ? ld_evict_first_u4(wr1 + (k_lane >> 1), pol) : make_uint4(0u, 0u, 0u, 0u);
        const uint32_t sc0    = v0 ? m5_ue8m0_to_bf16x2(sr0[k_lane >> 5]) : 0u;
        const uint32_t sc1    = v1 ? m5_ue8m0_to_bf16x2(sr1[k_lane >> 5]) : 0u;

        #pragma unroll
        for (uint32_t rb = 0u; rb < BM; rb += 8u) {
            if (rb >= batch) break;
            const uint32_t tok = rb + row_off;
            const uint32_t cs  = m5_swiz_k128_u4(tok, c8_load);
            s_x[tok][cs] = (tok < batch)
                ? *(const uint4*)(mid_in + (uint64_t)(tok_start + tok) * inter_dim + k0 + c8_load * 8u)
                : make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        if constexpr (NS == 4u) {
            if (batch <= 8u) {
                m5_mxfp4_mma_block_k128<1u>(d0, d1, d2, d3, q0, q1, sc0, sc1, s_x, g, t);
            } else if (batch <= 16u) {
                m5_mxfp4_mma_block_k128<2u>(d0, d1, d2, d3, q0, q1, sc0, sc1, s_x, g, t);
            } else {
                m5_mxfp4_mma_block_k128<4u>(d0, d1, d2, d3, q0, q1, sc0, sc1, s_x, g, t);
            }
        } else if constexpr (NS == 8u) {
            if (batch <= 8u) {
                m5_mxfp4_mma_block_k128<1u>(d0, d1, d2, d3, q0, q1, sc0, sc1, s_x, g, t);
            } else if (batch <= 16u) {
                m5_mxfp4_mma_block_k128<2u>(d0, d1, d2, d3, q0, q1, sc0, sc1, s_x, g, t);
            } else if (batch <= 32u) {
                m5_mxfp4_mma_block_k128<4u>(d0, d1, d2, d3, q0, q1, sc0, sc1, s_x, g, t);
            } else {
                m5_mxfp4_mma_block_k128<8u>(d0, d1, d2, d3, q0, q1, sc0, sc1, s_x, g, t);
            }
        } else {
            m5_mxfp4_mma_block_k128<NS>(d0, d1, d2, d3, q0, q1, sc0, sc1, s_x, g, t);
        }
        __syncthreads();
    }

    /* Round each expert's partial to BF16 then accumulate in FP32 (matching k_m5_expert_down_sum). */
    #pragma unroll
    for (uint32_t ns = 0u; ns < NS; ++ns) {
        if (ns > 0u && ns * 8u >= batch) break;
        const uint32_t ta = ns * 8u + t * 2u;
        const uint32_t tb = ta + 1u;
        if (ta < batch) {
            float* dst = acc_scratch + (uint64_t)s_toks[ta] * latent_dim;
            if (v0) atomicAdd(dst + r0, __bfloat162float(__float2bfloat16_rn(d0[ns])));
            if (v1) atomicAdd(dst + r1, __bfloat162float(__float2bfloat16_rn(d2[ns])));
        }
        if (tb < batch) {
            float* dst = acc_scratch + (uint64_t)s_toks[tb] * latent_dim;
            if (v0) atomicAdd(dst + r0, __bfloat162float(__float2bfloat16_rn(d1[ns])));
            if (v1) atomicAdd(dst + r1, __bfloat162float(__float2bfloat16_rn(d3[ns])));
        }
    }
}

__global__ void __launch_bounds__(256) k_m5_f32_to_bf16_vec(
    const float* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    uint64_t N,
    uint32_t pdl_flags = 0u)
{
    const uint64_t i4 = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t n4 = N >> 2;
    const uint32_t lane = threadIdx.x & 31u;
    const uint64_t warp_base_i4 = (uint64_t)blockIdx.x * blockDim.x + (uint64_t)(threadIdx.x & ~31u);
    const bool     can_discard  = ((((uintptr_t)src) & 127u) == 0u) && (warp_base_i4 + 32ull <= n4);
    m5_pdl_wait(pdl_flags);
    if (i4 < n4) {
        const float4 v = pdl_load_dep_f4(reinterpret_cast<const float4*>(src) + i4);
        if (can_discard) {
            __syncwarp();
            if (lane < 4u) {
                l2_discard_128b(reinterpret_cast<const uint8_t*>(src) + (warp_base_i4 * 16ull) + ((uint64_t)lane * 128ull));
            }
        }
        reinterpret_cast<uint2*>(dst)[i4] = pack_bf16x4(v);
    } else if (i4 == n4) {
        for (uint64_t j = n4 << 2; j < N; ++j) {
            dst[j] = __float2bfloat16_rn(pdl_load_dep_f32(&src[j]));
        }
    }
}

/* Fused FP32 acc_scratch -> BF16-rounded -> RMSNorm (fc2_norm) with L2 discard on dead acc_scratch.
 * 0-ULP bit-exact to k_m5_f32_to_bf16_vec + k_rmsnorm_bf16_exact (D <= 2048, D % 32 == 0). */
__global__ void __launch_bounds__(256) k_m5_f32_to_bf16_rmsnorm(
    const float* __restrict__ src,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ dst,
    uint32_t T, uint32_t D, float eps,
    uint32_t pdl_flags = 0u)
{
    const uint32_t t = blockIdx.x;
    if (t >= T) return;
    const uint32_t tid   = threadIdx.x;
    const uint32_t vec4  = D >> 2;
    const uint32_t vec8  = D >> 3;
    const uint4*   wv    = reinterpret_cast<const uint4*>(w);
    const uint4    w4_pre = (tid < vec8) ? __ldg(wv + tid) : make_uint4(0u, 0u, 0u, 0u);

    __shared__ __align__(16) __nv_bfloat16 s_x[2048];
    __shared__ float s_red[8];

    m5_pdl_wait(pdl_flags);
    const float4* row_f4 = reinterpret_cast<const float4*>(src + (uint64_t)t * D);
    uint2*        sx2    = reinterpret_cast<uint2*>(s_x);
    for (uint32_t vi = tid; vi < vec4; vi += 256u) {
        const float4 v = pdl_load_dep_f4(row_f4 + vi);
        sx2[vi] = pack_bf16x4(v);
    }
    __syncthreads();

    if ((((uintptr_t)src) & 127u) == 0u && ((D & 31u) == 0u)) {
        const uint32_t n_lines = (D * sizeof(float)) >> 7;
        const uint8_t* row_b   = reinterpret_cast<const uint8_t*>(src + (uint64_t)t * D);
        for (uint32_t li = tid; li < n_lines; li += 256u) {
            l2_discard_128b(row_b + (size_t)li * 128u);
        }
    }

    float sum_sq = 0.0f;
    for (uint32_t i = tid; i < D; i += 256u) {
        const float v = __bfloat162float(s_x[i]);
        sum_sq += v * v;
    }
    const float inv_rms = rsqrtf(m5_block_sum_once<8>(sum_sq, s_red) * fast_rcp_f32((float)D) + eps);
    m5_pdl_launch_dependents();

    const uint4* sx4 = reinterpret_cast<const uint4*>(s_x);
    uint4*       out = reinterpret_cast<uint4*>(dst + (uint64_t)t * D);
    for (uint32_t vi = tid; vi < vec8; vi += 256u) {
        const uint4 x4 = sx4[vi];
        const uint4 w4 = (vi == tid) ? w4_pre : wv[vi];
        const uint2 lo = pack_bf16x4(make_float4(
            bf16x2_lo_f32(x4.x) * inv_rms * bf16x2_lo_f32(w4.x),
            bf16x2_hi_f32(x4.x) * inv_rms * bf16x2_hi_f32(w4.x),
            bf16x2_lo_f32(x4.y) * inv_rms * bf16x2_lo_f32(w4.y),
            bf16x2_hi_f32(x4.y) * inv_rms * bf16x2_hi_f32(w4.y)));
        const uint2 hi = pack_bf16x4(make_float4(
            bf16x2_lo_f32(x4.z) * inv_rms * bf16x2_lo_f32(w4.z),
            bf16x2_hi_f32(x4.z) * inv_rms * bf16x2_hi_f32(w4.z),
            bf16x2_lo_f32(x4.w) * inv_rms * bf16x2_lo_f32(w4.w),
            bf16x2_hi_f32(x4.w) * inv_rms * bf16x2_hi_f32(w4.w)));
        out[vi] = make_uint4(lo.x, lo.y, hi.x, hi.y);
    }
}

__global__ void __launch_bounds__(256) k_m5_bf16_to_f32_vec(
    const __nv_bfloat16* __restrict__ src,
    float* __restrict__ dst,
    uint64_t N)
{
    const uint64_t i4 = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    const uint64_t n4 = N >> 2;
    if (i4 < n4) {
        const uint2 b = reinterpret_cast<const uint2*>(src)[i4];
        reinterpret_cast<float4*>(dst)[i4] = make_float4(
            bf16x2_lo_f32(b.x), bf16x2_hi_f32(b.x),
            bf16x2_lo_f32(b.y), bf16x2_hi_f32(b.y));
    } else if (i4 == n4) {
        for (uint64_t j = n4 << 2; j < N; ++j) {
            dst[j] = __bfloat162float(src[j]);
        }
    }
}

/* Exact top-k + logsigmoid softmax + ascending expert-id sort from precomputed FP32 router logits [T, E]. */
/* 4-warp/CTA zero-SMEM register-resident exact top-k router selection for E <= 512 (100% bit-exact tie-break). */
__global__ void __launch_bounds__(128) k_m5_moe_router_topk_from_logits_reg512(
    const float* __restrict__ logits,
    const float* __restrict__ e_score_bias,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    uint32_t T, uint32_t E, uint32_t top_k,
    float routed_scale,
    uint32_t bias_space,
    uint32_t pdl_flags = 0u)
{
    const uint32_t warp = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t t    = blockIdx.x * 4u + warp;
    if (t >= T) return;

    const float* row = logits + (uint64_t)t * E;
    const bool is_logit_bias = (bias_space == (uint32_t)M5_ROUTER_BIAS_LOGIT);

    float r_log[16];
    float r_sel[16];
    /* Pre-load constant e_score_bias before PDL wait so it overlaps router GEMM epilogue! */
    #pragma unroll
    for (uint32_t i = 0u; i < 16u; ++i) {
        const uint32_t e = lane + i * 32u;
        r_sel[i] = (e < E && e_score_bias) ? e_score_bias[e] : 0.0f;
    }
    m5_pdl_wait(pdl_flags);
    #pragma unroll
    for (uint32_t i = 0u; i < 16u; ++i) {
        const uint32_t e = lane + i * 32u;
        if (e < E) {
            const float acc  = pdl_load_dep_f32(&row[e]);
            const float sig  = fast_sigmoid_f32(acc);
            const float bias = r_sel[i];
            r_log[i] = acc;
            r_sel[i] = is_logit_bias ? (acc + bias) : (sig + bias);
        } else {
            r_log[i] = 0.0f;
            r_sel[i] = -FLT_MAX;
        }
    }
    /* Discard dead dirty router_logits row from L2 (8 MiB x 28 = 224 MiB dirty writeback eliminated!). */
    if (E == 512u && ((((uintptr_t)row) & 127u) == 0u)) {
        __syncwarp();
        if (lane < 16u) {
            l2_discard_128b(reinterpret_cast<const uint8_t*>(row) + (size_t)lane * 128u);
        }
    }

    int32_t* out_id = topk_ids     + (uint64_t)t * top_k;
    float*   out_wt = topk_weights + (uint64_t)t * top_k;

    float max_ls = -FLT_MAX;
    for (uint32_t r = 0u; r < top_k; ++r) {
        float   best_s = -FLT_MAX;
        int32_t best_e = 0;
        #pragma unroll
        for (uint32_t i = 0u; i < 16u; ++i) {
            const float sv = r_sel[i];
            if (sv > best_s) {
                best_s = sv;
                best_e = (int32_t)(lane + i * 32u);
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float   os = __shfl_xor_sync(0xffffffffu, best_s, off);
            const int32_t oe = __shfl_xor_sync(0xffffffffu, best_e, off);
            if ((os > best_s) || (os == best_s && oe < best_e)) {
                best_s = os;
                best_e = oe;
            }
        }
        const int32_t  win_e    = __shfl_sync(0xffffffffu, best_e, 0);
        const uint32_t win_lane = (uint32_t)win_e & 31u;
        const uint32_t win_slot = (uint32_t)win_e >> 5;
        float own_log = 0.0f;
        if (lane == win_lane) {
            #pragma unroll
            for (uint32_t i = 0u; i < 16u; ++i) {
                if (i == win_slot) {
                    own_log  = r_log[i];
                    r_sel[i] = -FLT_MAX;
                }
            }
        }
        const float win_log = __shfl_sync(0xffffffffu, own_log, (int)win_lane);
        if (lane == 0u) {
            out_id[r] = win_e;
            const float ls = -dev_softplus(-win_log);
            out_wt[r] = ls;
            if (ls > max_ls) max_ls = ls;
        }
    }

    if (lane == 0u) {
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

/* Matches k_m5_moe_router in kernels_moe.cu identically (1 warp per token -> 32 threads/CTA). */
__global__ void __launch_bounds__(32) k_m5_moe_router_topk_from_logits(
    const float* __restrict__ logits,
    const float* __restrict__ e_score_bias,
    int32_t* __restrict__ topk_ids,
    float* __restrict__ topk_weights,
    uint32_t T, uint32_t E, uint32_t top_k,
    float routed_scale,
    uint32_t bias_space)
{
    const uint32_t t = blockIdx.x;
    if (t >= T) return;

    const uint32_t lane = threadIdx.x;
    const float* row = logits + (uint64_t)t * E;

    extern __shared__ float smem[];
    float* s_logits = smem;      /* [E] */
    float* s_select = smem + E;  /* [E] */

    for (uint32_t e = lane; e < E; e += 32u) {
        const float acc  = row[e];
        const float sig  = fast_sigmoid_f32(acc);
        const float bias = e_score_bias ? e_score_bias[e] : 0.0f;
        s_logits[e] = acc;
        s_select[e] = (bias_space == (uint32_t)M5_ROUTER_BIAS_LOGIT) ? (acc + bias) : (sig + bias);
    }
    __syncwarp();

    int32_t* out_id = topk_ids     + (uint64_t)t * top_k;
    float*   out_wt = topk_weights + (uint64_t)t * top_k;

    /* Warp-parallel exact top-k argmax (32x faster than serial lane-0 scan, 100% bit-exact tie-break). */
    float max_ls = -FLT_MAX;
    for (uint32_t r = 0u; r < top_k; ++r) {
        float   best_s = -FLT_MAX;
        int32_t best_e = 0;
        for (uint32_t e = lane; e < E; e += 32u) {
            const float sv = s_select[e];
            if (sv > best_s) {
                best_s = sv;
                best_e = (int32_t)e;
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float   os = __shfl_xor_sync(0xffffffffu, best_s, off);
            const int32_t oe = __shfl_xor_sync(0xffffffffu, best_e, off);
            if ((os > best_s) || (os == best_s && oe < best_e)) {
                best_s = os;
                best_e = oe;
            }
        }
        if (lane == 0u) {
            s_select[best_e] = -FLT_MAX;
            out_id[r] = best_e;
            const float ls = -dev_softplus(-s_logits[best_e]);
            out_wt[r] = ls;
            if (ls > max_ls) max_ls = ls;
        }
        __syncwarp();
    }

    if (lane == 0u) {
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
 * 4. Lazy Reusable Prefill State with Leak-Free RAII Teardown (0 bytes leaked)
 * ============================================================================ */

struct M5LtAlgoKey {
    uint32_t m;
    uint32_t n;
    uint32_t k;
    uint32_t ld_out;
    uint32_t kind; /* 0 = BF16->BF16, 1 = BF16->F32, 2 = F32->F32 */
    bool operator==(const M5LtAlgoKey& o) const {
        return m == o.m && n == o.n && k == o.k && ld_out == o.ld_out && kind == o.kind;
    }
};

struct M5LtAlgoKeyHash {
    size_t operator()(const M5LtAlgoKey& k) const {
        size_t h = (size_t)k.m * 2654435761u;
        h ^= (size_t)k.n * 2246822519u + 0x9e3779b9u + (h << 6) + (h >> 2);
        h ^= (size_t)k.k * 3266489917u + 0x9e3779b9u + (h << 6) + (h >> 2);
        h ^= (size_t)k.ld_out * 668265263u + 0x9e3779b9u + (h << 6) + (h >> 2);
        h ^= (size_t)k.kind * 374761393u + 0x9e3779b9u + (h << 6) + (h >> 2);
        return h;
    }
};

struct M5WsfCacheKey {
    const uint8_t* ptr;
    uint32_t       M;
    uint32_t       K;
    bool           is_nvfp4;
    bool operator==(const M5WsfCacheKey& o) const {
        return ptr == o.ptr && M == o.M && K == o.K && is_nvfp4 == o.is_nvfp4;
    }
};

struct M5WsfCacheKeyHash {
    size_t operator()(const M5WsfCacheKey& k) const {
        size_t h = reinterpret_cast<uintptr_t>(k.ptr);
        h ^= (size_t)k.M * 2654435761u + 0x9e3779b9u + (h << 6) + (h >> 2);
        h ^= (size_t)k.K * 2246822519u + 0x9e3779b9u + (h << 6) + (h >> 2);
        h ^= (size_t)(k.is_nvfp4 ? 1u : 0u);
        return h;
    }
};

struct M5WsfCacheEntry {
    void*       d_wsf_t = nullptr;
    size_t      bytes   = 0u;
    const void* owner   = nullptr;
};

struct M5PrefillState {
    static constexpr size_t LT_WORKSPACE_BYTES = 32ull * 1024ull * 1024ull; /* 32 MiB */
    static constexpr size_t MAX_DEQUANT_ELEMS  = 64ull * 1024ull * 1024ull; /* 128 MiB BF16 cap */
    static constexpr size_t MAX_WSF_CACHE_BYTES = 384ull * 1024ull * 1024ull; /* 384 MiB cap (covers 100% of Nano dense W_sf_T) */

    std::mutex mu;

    /* Immutable pre-transposed weight-scale cache (registered per M5Engine, freed on teardown) */
    std::unordered_map<M5WsfCacheKey, M5WsfCacheEntry, M5WsfCacheKeyHash> wsf_cache;
    size_t           wsf_cache_bytes = 0u;

    /* cuBLASLt handle + workspace + algo cache */
    cublasLtHandle_t lt_handle       = nullptr;
    void*            d_lt_workspace  = nullptr;
    size_t           lt_ws_bytes     = 0u;
    std::unordered_map<M5LtAlgoKey, cublasLtMatmulAlgo_t, M5LtAlgoKeyHash> algo_cache;

    /* Reusable BF16 staging buffer for MXFP8/FP8/FP4 dense prefill */
    __nv_bfloat16*   d_dequant_buf   = nullptr;
    size_t           dequant_cap     = 0u; /* in BF16 elements */

    /* Reusable dynamic MXFP8 activation + transposed scale buffer (X_e4m3 + X_sf_T + W_sf_T) */
    uint8_t*         d_mxfp8_x_buf   = nullptr;
    size_t           mxfp8_x_cap     = 0u; /* in bytes */

    /* Lazy-resolved CUDA Driver TMA encoder (no -lcuda link dependency!) */
    PFN_cuTensorMapEncodeTiled_v12000 pfn_tma_encode  = nullptr;
    bool                              tma_probed      = false;
    bool                              tma_ready       = false;
    bool                              nvfp4_tma_probed = false;
    bool                              nvfp4_tma_ready  = false;
    bool                              bf16_tma_probed  = false;
    bool                              bf16_tma_ready   = false;
    bool                              moe_tma_probed   = false;
    bool                              moe_tma_ready    = false;

    /* Reusable GPU scratch for token-grouped MXFP4 MoE prefill & TC router logits */
    uint32_t*        d_num_tiles       = nullptr;
    M5MoeTileMeta*   d_tiles           = nullptr;
    int32_t*         d_sorted_tok      = nullptr;
    float*           d_sorted_w        = nullptr;
    uint8_t*         d_moe_x_2t        = nullptr;
    size_t           moe_x_2t_cap      = 0u;
    uint32_t         moe_cap_P         = 0u;
    uint32_t         moe_cap_tiles     = 0u;
    float*           d_router_logits   = nullptr;
    size_t           router_logits_cap = 0u;

    ~M5PrefillState() {
        release_all();
    }

    static bool is_stream_capturing(cudaStream_t stream) {
        cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
        return (cudaStreamIsCapturing(stream, &st) == cudaSuccess && st != cudaStreamCaptureStatusNone);
    }

    void release_moe_locked() {
        if (d_num_tiles)  { cudaFree(d_num_tiles);  d_num_tiles  = nullptr; }
        if (d_tiles)      { cudaFree(d_tiles);      d_tiles      = nullptr; }
        if (d_sorted_tok) { cudaFree(d_sorted_tok); d_sorted_tok = nullptr; }
        if (d_sorted_w)   { cudaFree(d_sorted_w);   d_sorted_w   = nullptr; }
        if (d_moe_x_2t)   { cudaFree(d_moe_x_2t);   d_moe_x_2t   = nullptr; }
        moe_x_2t_cap  = 0u;
        moe_cap_P     = 0u;
        moe_cap_tiles = 0u;
    }

    void release_wsf_owner_locked(const void* owner) {
        for (auto it = wsf_cache.begin(); it != wsf_cache.end(); ) {
            if (owner == nullptr || it->second.owner == owner) {
                if (it->second.d_wsf_t) cudaFree(it->second.d_wsf_t);
                wsf_cache_bytes -= it->second.bytes;
                it = wsf_cache.erase(it);
            } else {
                ++it;
            }
        }
    }

    void* lookup_wsf_locked(const uint8_t* ptr, uint32_t M, uint32_t K, bool is_nvfp4) const {
        if (!ptr || !m5_cache_wsf_enabled()) return nullptr;
        auto it = wsf_cache.find(M5WsfCacheKey{ptr, M, K, is_nvfp4});
        return (it != wsf_cache.end()) ? it->second.d_wsf_t : nullptr;
    }

    void release_all() {
        std::lock_guard<std::mutex> lk(mu);
        int dev = 0;
        const cudaError_t dev_st = cudaGetDevice(&dev);
        if (dev_st == cudaErrorCudartUnloading) {
            lt_handle       = nullptr;
            d_lt_workspace  = nullptr;
            d_dequant_buf   = nullptr;
            d_mxfp8_x_buf   = nullptr;
            d_num_tiles     = nullptr;
            d_tiles         = nullptr;
            d_sorted_tok    = nullptr;
            d_sorted_w      = nullptr;
            d_moe_x_2t      = nullptr;
            d_router_logits = nullptr;
            wsf_cache.clear();
            wsf_cache_bytes = 0u;
            algo_cache.clear();
            return;
        }
        if (lt_handle || d_lt_workspace || d_dequant_buf || d_mxfp8_x_buf || d_tiles || d_num_tiles ||
            d_sorted_tok || d_sorted_w || d_moe_x_2t || d_router_logits || !wsf_cache.empty()) {
            cudaDeviceSynchronize();
        }
        release_wsf_owner_locked(nullptr);
        release_moe_locked();
        if (d_router_logits) { cudaFree(d_router_logits); d_router_logits = nullptr; router_logits_cap = 0u; }
        if (d_mxfp8_x_buf)   { cudaFree(d_mxfp8_x_buf);   d_mxfp8_x_buf   = nullptr; mxfp8_x_cap = 0u; }
        if (d_dequant_buf)   { cudaFree(d_dequant_buf);   d_dequant_buf   = nullptr; dequant_cap = 0u; }
        if (d_lt_workspace)  { cudaFree(d_lt_workspace);  d_lt_workspace  = nullptr; lt_ws_bytes = 0u; }
        if (lt_handle)       { cublasLtDestroy(lt_handle); lt_handle = nullptr; }
        algo_cache.clear();
    }

    bool ensure_lt_locked(cudaStream_t stream) {
        if (lt_handle != nullptr && d_lt_workspace != nullptr) return true;
        if (is_stream_capturing(stream)) return false;
        if (lt_handle == nullptr) {
            if (cublasLtCreate(&lt_handle) != CUBLAS_STATUS_SUCCESS) {
                lt_handle = nullptr;
                return false;
            }
        }
        if (d_lt_workspace == nullptr) {
            if (cudaMalloc(&d_lt_workspace, LT_WORKSPACE_BYTES) != cudaSuccess) {
                d_lt_workspace = nullptr;
                lt_ws_bytes    = 0u;
                return false;
            }
            lt_ws_bytes = LT_WORKSPACE_BYTES;
        }
        return true;
    }

    bool ensure_dequant_locked(size_t need_elems, cudaStream_t stream) {
        const size_t clamped = std::min(need_elems, MAX_DEQUANT_ELEMS);
        if (d_dequant_buf != nullptr && dequant_cap >= clamped) return true;
        if (is_stream_capturing(stream)) return false;
        if (d_dequant_buf != nullptr) {
            cudaStreamSynchronize(stream);
            cudaFree(d_dequant_buf);
            d_dequant_buf = nullptr;
            dequant_cap   = 0u;
        }
        if (cudaMalloc(&d_dequant_buf, clamped * sizeof(__nv_bfloat16)) != cudaSuccess) {
            d_dequant_buf = nullptr;
            dequant_cap   = 0u;
            return false;
        }
        dequant_cap = clamped;
        return true;
    }

    bool ensure_moe_locked(uint32_t P, uint32_t max_tiles, cudaStream_t stream) {
        if (d_tiles != nullptr && moe_cap_P >= P && moe_cap_tiles >= max_tiles) return true;
        if (is_stream_capturing(stream)) return false;
        if (d_tiles != nullptr) {
            cudaStreamSynchronize(stream);
            release_moe_locked();
        }
        const uint32_t new_P     = std::max(P, 2048u);
        const uint32_t new_tiles = std::max(max_tiles, 1024u);
        if (cudaMalloc(&d_num_tiles,  2u * sizeof(uint32_t))           != cudaSuccess ||
            cudaMalloc(&d_tiles,      (size_t)new_tiles * sizeof(M5MoeTileMeta)) != cudaSuccess ||
            cudaMalloc(&d_sorted_tok, (size_t)new_P * sizeof(int32_t)) != cudaSuccess ||
            cudaMalloc(&d_sorted_w,   (size_t)new_P * sizeof(float))   != cudaSuccess) {
            release_moe_locked();
            return false;
        }
        moe_cap_P     = new_P;
        moe_cap_tiles = new_tiles;
        return true;
    }

    bool ensure_tma_locked() {
        if (tma_probed) return tma_ready;
        tma_probed = true;
        tma_ready  = false;
        void* fn   = nullptr;
        cudaDriverEntryPointQueryResult qres = cudaDriverEntryPointSymbolNotFound;
        if (cudaGetDriverEntryPointByVersion(
                "cuTensorMapEncodeTiled", &fn, 12000u, cudaEnableDefault, &qres) == cudaSuccess &&
            qres == cudaDriverEntryPointSuccess && fn != nullptr) {
            pfn_tma_encode = reinterpret_cast<PFN_cuTensorMapEncodeTiled_v12000>(fn);
            if (cudaFuncSetAttribute(k_m5_mxfp8_omma_tma_128t_128x128x64<false, false, false>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     M5_MXFP8_TMA_SMEM_BYTES) == cudaSuccess &&
                cudaFuncSetAttribute(k_m5_mxfp8_omma_tma_128t_128x128x64<false, true, false>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     M5_MXFP8_TMA_SMEM_BYTES) == cudaSuccess &&
                cudaFuncSetAttribute(k_m5_mxfp8_omma_tma_128t_128x128x64<false, false, true>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     M5_MXFP8_TMA_SMEM_BYTES) == cudaSuccess &&
                cudaFuncSetAttribute(k_m5_mxfp8_omma_tma_128t_128x128x64<false, true, true>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     M5_MXFP8_TMA_SMEM_BYTES) == cudaSuccess &&
                cudaFuncSetAttribute(k_m5_mxfp8_omma_tma_128t_128x128x64<true, false, false>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     M5_MXFP8_TMA_SMEM_BYTES) == cudaSuccess &&
                cudaFuncSetAttribute(k_m5_mxfp8_omma_tma_128t_128x128x64<true, true, false>,
                                     cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     M5_MXFP8_TMA_SMEM_BYTES) == cudaSuccess) {
                tma_ready = true;
            }
        }
        return tma_ready;
    }

    bool ensure_nvfp4_tma_locked() {
        if (nvfp4_tma_probed) return nvfp4_tma_ready;
        nvfp4_tma_probed = true;
        nvfp4_tma_ready  = false;
        if (!ensure_tma_locked()) return false;
        if (cudaFuncSetAttribute(k_m5_nvfp4_omma_tma_128t_128x128x128<false, false, false>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 M5_NVFP4_TMA_SMEM_BYTES) == cudaSuccess &&
            cudaFuncSetAttribute(k_m5_nvfp4_omma_tma_128t_128x128x128<false, true, false>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 M5_NVFP4_TMA_SMEM_BYTES) == cudaSuccess &&
            cudaFuncSetAttribute(k_m5_nvfp4_omma_tma_128t_128x128x128<false, false, true>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 M5_NVFP4_TMA_SMEM_BYTES) == cudaSuccess &&
            cudaFuncSetAttribute(k_m5_nvfp4_omma_tma_128t_128x128x128<false, true, true>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 M5_NVFP4_TMA_SMEM_BYTES) == cudaSuccess &&
            cudaFuncSetAttribute(k_m5_nvfp4_omma_tma_128t_128x128x128<true, false, false>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 M5_NVFP4_TMA_SMEM_BYTES) == cudaSuccess &&
            cudaFuncSetAttribute(k_m5_nvfp4_omma_tma_128t_128x128x128<true, true, false>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 M5_NVFP4_TMA_SMEM_BYTES) == cudaSuccess &&
            cudaFuncSetAttribute(k_m5_nvfp4_omma_tma_128t_128x128x128_1term<false, false, false>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 M5_NVFP4_TMA_SMEM_BYTES) == cudaSuccess &&
            cudaFuncSetAttribute(k_m5_nvfp4_omma_tma_128t_128x128x128_1term<false, true, false>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 M5_NVFP4_TMA_SMEM_BYTES) == cudaSuccess &&
            cudaFuncSetAttribute(k_m5_nvfp4_omma_tma_128t_128x128x128_1term<false, false, true>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 M5_NVFP4_TMA_SMEM_BYTES) == cudaSuccess &&
            cudaFuncSetAttribute(k_m5_nvfp4_omma_tma_128t_128x128x128_1term<false, true, true>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 M5_NVFP4_TMA_SMEM_BYTES) == cudaSuccess &&
            cudaFuncSetAttribute(k_m5_nvfp4_omma_tma_128t_128x128x128_1term<true, false, false>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 M5_NVFP4_TMA_SMEM_BYTES) == cudaSuccess &&
            cudaFuncSetAttribute(k_m5_nvfp4_omma_tma_128t_128x128x128_1term<true, true, false>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 M5_NVFP4_TMA_SMEM_BYTES) == cudaSuccess &&
            cudaFuncSetAttribute(k_m5_nvfp4_omma_tma_256t_256x128x128_1term<false, false, false>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 M5_NVFP4_BM256_3S_SMEM_BYTES) == cudaSuccess &&
            cudaFuncSetAttribute(k_m5_nvfp4_omma_tma_256t_256x128x128_1term<false, true, false>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 M5_NVFP4_BM256_3S_SMEM_BYTES) == cudaSuccess &&
            cudaFuncSetAttribute(k_m5_nvfp4_omma_tma_256t_256x128x128_1term<false, false, true>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 M5_NVFP4_BM256_3S_SMEM_BYTES) == cudaSuccess &&
            cudaFuncSetAttribute(k_m5_nvfp4_omma_tma_256t_256x128x128_1term<false, true, true>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 M5_NVFP4_BM256_3S_SMEM_BYTES) == cudaSuccess &&
            cudaFuncSetAttribute(k_m5_nvfp4_omma_tma_256t_256x128x128_1term<true, false, false>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 M5_NVFP4_BM256_3S_SMEM_BYTES) == cudaSuccess &&
            cudaFuncSetAttribute(k_m5_nvfp4_omma_tma_256t_256x128x128_1term<true, true, false>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 M5_NVFP4_BM256_3S_SMEM_BYTES) == cudaSuccess) {
            nvfp4_tma_ready = true;
        }
        return nvfp4_tma_ready;
    }

    bool ensure_bf16_tma_locked() {
        if (bf16_tma_probed) return bf16_tma_ready;
        bf16_tma_probed = true;
        bf16_tma_ready  = false;
        if (!ensure_tma_locked()) return false;
        if (cudaFuncSetAttribute(k_m5_bf16_tma_128t_128x128x32<false, false, false>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 M5_BF16_TMA_SMEM_BYTES) == cudaSuccess &&
            cudaFuncSetAttribute(k_m5_bf16_tma_128t_128x128x32<false, false, true>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 M5_BF16_TMA_SMEM_BYTES) == cudaSuccess &&
            cudaFuncSetAttribute(k_m5_bf16_tma_128t_128x128x32<false, true, false>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 M5_BF16_TMA_SMEM_BYTES) == cudaSuccess &&
            cudaFuncSetAttribute(k_m5_bf16_tma_128t_128x128x32<true, false, false>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 M5_BF16_TMA_SMEM_BYTES) == cudaSuccess &&
            cudaFuncSetAttribute(k_m5_bf16_tma_64x128x32<false>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 M5_BF16_TMA64_SMEM_BYTES) == cudaSuccess &&
            cudaFuncSetAttribute(k_m5_bf16_tma_64x128x32<true>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 M5_BF16_TMA64_SMEM_BYTES) == cudaSuccess &&
            cudaFuncSetAttribute(k_m5_bf16_tma_64x128x64<false>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 M5_BF16_TMA64_K64_SMEM_BYTES) == cudaSuccess &&
            cudaFuncSetAttribute(k_m5_bf16_tma_64x128x64<true>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 M5_BF16_TMA64_K64_SMEM_BYTES) == cudaSuccess) {
            bf16_tma_ready = true;
        }
        return bf16_tma_ready;
    }

    bool ensure_moe_tma_locked() {
        if (moe_tma_probed) return moe_tma_ready;
        moe_tma_probed = true;
        moe_tma_ready  = false;
        if (!ensure_tma_locked()) return false;
        if (cudaFuncSetAttribute(k_m5_moe_mxfp4_up_tma64_2cta_bm128,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 M5_MOE_UP_TMA64_SMEM) == cudaSuccess &&
            cudaFuncSetAttribute(k_m5_moe_mxfp4_up_tma64_2cta_bm128_1term,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 M5_MOE_UP_TMA64_SMEM) == cudaSuccess &&
            cudaFuncSetAttribute(k_m5_moe_mxfp4_down_tma_bn256_bm128,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 M5_MOE_DN_BN256_SMEM) == cudaSuccess &&
            cudaFuncSetAttribute(k_m5_moe_mxfp4_down_tma_bn256_bm128_col,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 M5_MOE_DN_BN256_SMEM) == cudaSuccess &&
            cudaFuncSetAttribute(k_m5_moe_mxfp4_down_tma_bn128_16w_col,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 M5_MOE_DN_BN128_16W_SMEM) == cudaSuccess) {
            moe_tma_ready = true;
        }
        return moe_tma_ready;
    }

    bool encode_tma_2d_bf16_32x128(
        CUtensorMap& tm, const void* ptr, uint32_t rows, uint32_t cols, bool l2_promote = true) const
    {
        if (!tma_ready || !pfn_tma_encode) return false;
        const cuuint64_t gdim[2] = {(cuuint64_t)cols, (cuuint64_t)rows};
        const cuuint64_t gstr[1] = {(cuuint64_t)cols * 2ull};
        const cuuint32_t bdim[2] = {32u, 128u};
        const cuuint32_t estr[2] = {1u, 1u};
        return pfn_tma_encode(
                   &tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2u, const_cast<void*>(ptr),
                   gdim, gstr, bdim, estr,
                   CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B,
                   l2_promote ? CU_TENSOR_MAP_L2_PROMOTION_L2_128B : CU_TENSOR_MAP_L2_PROMOTION_NONE,
                   CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
    }

    bool encode_tma_2d_bf16_32x64(
        CUtensorMap& tm, const void* ptr, uint32_t rows, uint32_t cols) const
    {
        if (!tma_ready || !pfn_tma_encode) return false;
        const cuuint64_t gdim[2] = {(cuuint64_t)cols, (cuuint64_t)rows};
        const cuuint64_t gstr[1] = {(cuuint64_t)cols * 2ull};
        const cuuint32_t bdim[2] = {32u, 64u};
        const cuuint32_t estr[2] = {1u, 1u};
        return pfn_tma_encode(
                   &tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2u, const_cast<void*>(ptr),
                   gdim, gstr, bdim, estr,
                   CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B,
                   CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                   CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
    }

    bool encode_tma_2d_bf16_64x128(
        CUtensorMap& tm, const void* ptr, uint32_t rows, uint32_t cols, bool l2_promote = true) const
    {
        if (!tma_ready || !pfn_tma_encode) return false;
        const cuuint64_t gdim[2] = {(cuuint64_t)cols, (cuuint64_t)rows};
        const cuuint64_t gstr[1] = {(cuuint64_t)cols * 2ull};
        const cuuint32_t bdim[2] = {64u, 128u};
        const cuuint32_t estr[2] = {1u, 1u};
        return pfn_tma_encode(
                   &tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2u, const_cast<void*>(ptr),
                   gdim, gstr, bdim, estr,
                   CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                   l2_promote ? CU_TENSOR_MAP_L2_PROMOTION_L2_128B : CU_TENSOR_MAP_L2_PROMOTION_NONE,
                   CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
    }

    bool encode_tma_2d_bf16_64x64(
        CUtensorMap& tm, const void* ptr, uint32_t rows, uint32_t cols) const
    {
        if (!tma_ready || !pfn_tma_encode) return false;
        const cuuint64_t gdim[2] = {(cuuint64_t)cols, (cuuint64_t)rows};
        const cuuint64_t gstr[1] = {(cuuint64_t)cols * 2ull};
        const cuuint32_t bdim[2] = {64u, 64u};
        const cuuint32_t estr[2] = {1u, 1u};
        return pfn_tma_encode(
                   &tm, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2u, const_cast<void*>(ptr),
                   gdim, gstr, bdim, estr,
                   CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                   CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
                   CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
    }

    bool encode_tma_2d_u8_128x128(
        CUtensorMap& tm, const void* ptr, uint32_t rows, uint32_t cols,
        CUtensorMapL2promotion l2_promo = CU_TENSOR_MAP_L2_PROMOTION_L2_128B) const
    {
        if (!tma_ready || !pfn_tma_encode) return false;
        const cuuint64_t gdim[2] = {(cuuint64_t)cols, (cuuint64_t)rows};
        const cuuint64_t gstr[1] = {(cuuint64_t)cols};
        const cuuint32_t bdim[2] = {128u, 128u};
        const cuuint32_t estr[2] = {1u, 1u};
        return pfn_tma_encode(
                   &tm, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2u, const_cast<void*>(ptr),
                   gdim, gstr, bdim, estr,
                   CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                   l2_promo,
                   CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
    }

    bool encode_tma_2d_u8_64x128_promo(
        CUtensorMap& tm, const void* ptr, uint32_t rows, uint32_t cols,
        CUtensorMapL2promotion l2_promo) const
    {
        if (!tma_ready || !pfn_tma_encode) return false;
        const cuuint64_t gdim[2] = {(cuuint64_t)cols, (cuuint64_t)rows};
        const cuuint64_t gstr[1] = {(cuuint64_t)cols};
        const cuuint32_t bdim[2] = {64u, 128u};
        const cuuint32_t estr[2] = {1u, 1u};
        return pfn_tma_encode(
                   &tm, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2u, const_cast<void*>(ptr),
                   gdim, gstr, bdim, estr,
                   CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B,
                   l2_promo,
                   CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
    }

    bool encode_tma_2d_u8_64x128(
        CUtensorMap& tm, const void* ptr, uint32_t rows, uint32_t cols, bool l2_promote = true) const
    {
        return encode_tma_2d_u8_64x128_promo(
            tm, ptr, rows, cols,
            l2_promote ? CU_TENSOR_MAP_L2_PROMOTION_L2_128B : CU_TENSOR_MAP_L2_PROMOTION_NONE);
    }

    bool ensure_mxfp8_x_locked(size_t need_bytes, cudaStream_t stream) {
        if (d_mxfp8_x_buf != nullptr && mxfp8_x_cap >= need_bytes) return true;
        if (is_stream_capturing(stream)) return false;
        if (d_mxfp8_x_buf != nullptr) {
            cudaStreamSynchronize(stream);
            cudaFree(d_mxfp8_x_buf);
            d_mxfp8_x_buf = nullptr;
            mxfp8_x_cap   = 0u;
        }
        /* Pre-size large prefill buffers to 64 MiB on first alloc to cover K=12288 NVFP4 (56.25 MiB) with 0 realloc stalls! */
        const size_t min_alloc   = (need_bytes >= (8ull * 1024ull * 1024ull))
                                       ? (size_t)(64ull * 1024ull * 1024ull)
                                       : (size_t)(8ull * 1024ull * 1024ull);
        const size_t alloc_bytes = std::max(need_bytes, min_alloc);
        if (cudaMalloc(&d_mxfp8_x_buf, alloc_bytes) != cudaSuccess) {
            d_mxfp8_x_buf = nullptr;
            mxfp8_x_cap   = 0u;
            return false;
        }
        mxfp8_x_cap = alloc_bytes;
        return true;
    }

    bool ensure_moe_x_2t_locked(size_t need_bytes, cudaStream_t stream) {
        if (d_moe_x_2t != nullptr && moe_x_2t_cap >= need_bytes) return true;
        if (is_stream_capturing(stream)) return false;
        if (d_moe_x_2t != nullptr) {
            cudaStreamSynchronize(stream);
            cudaFree(d_moe_x_2t);
            d_moe_x_2t   = nullptr;
            moe_x_2t_cap = 0u;
        }
        const size_t alloc_bytes = std::max(need_bytes, (size_t)(2ull * 1024ull * 1024ull));
        if (cudaMalloc(&d_moe_x_2t, alloc_bytes) != cudaSuccess) {
            d_moe_x_2t   = nullptr;
            moe_x_2t_cap = 0u;
            return false;
        }
        moe_x_2t_cap = alloc_bytes;
        return true;
    }

    bool ensure_router_logits_locked(size_t need_floats, cudaStream_t stream) {
        if (d_router_logits != nullptr && router_logits_cap >= need_floats) return true;
        if (is_stream_capturing(stream)) return false;
        if (d_router_logits != nullptr) {
            cudaStreamSynchronize(stream);
            cudaFree(d_router_logits);
            d_router_logits   = nullptr;
            router_logits_cap = 0u;
        }
        if (cudaMalloc(&d_router_logits, need_floats * sizeof(float)) != cudaSuccess) {
            d_router_logits   = nullptr;
            router_logits_cap = 0u;
            return false;
        }
        router_logits_cap = need_floats;
        return true;
    }

    bool lookup_or_find_algo_locked(
        uint32_t m, uint32_t n, uint32_t k, uint32_t ld_out, uint32_t kind,
        cublasLtMatmulDesc_t desc,
        cublasLtMatrixLayout_t layA,
        cublasLtMatrixLayout_t layB,
        cublasLtMatrixLayout_t layC,
        cublasLtMatrixLayout_t layD,
        cublasLtMatmulAlgo_t& out_algo)
    {
        const M5LtAlgoKey key{m, n, k, ld_out, kind};
        auto it = algo_cache.find(key);
        if (it != algo_cache.end()) {
            out_algo = it->second;
            return true;
        }

        cublasLtMatmulPreference_t pref = nullptr;
        if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) {
            return false;
        }
        size_t max_ws = lt_ws_bytes;
        cublasLtMatmulPreferenceSetAttribute(
            pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws, sizeof(max_ws));

        cublasLtMatmulHeuristicResult_t heur[8];
        int returned = 0;
        bool found = false;
        if (cublasLtMatmulAlgoGetHeuristic(
                lt_handle, desc, layA, layB, layC, layD, pref, 8, heur, &returned) == CUBLAS_STATUS_SUCCESS) {
            if (kind == 3u) {
                /* On SM121 VEC32_UE8M0, negative splitk (stream-K heuristic on M=12288) can drop to 48 TFLOP/s;
                 * prefer the first non-negative splitk algorithm (180-195 TFLOP/s). */
                for (int i = 0; i < returned; ++i) {
                    if (heur[i].state == CUBLAS_STATUS_SUCCESS && heur[i].workspaceSize <= max_ws) {
                        int32_t splitk = 1;
                        size_t  sz     = 0u;
                        cublasLtMatmulAlgoConfigGetAttribute(
                            &heur[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &splitk, sizeof(splitk), &sz);
                        if (splitk >= 0) {
                            out_algo = heur[i].algo;
                            found    = true;
                            break;
                        }
                    }
                }
            }
            if (!found) {
                for (int i = 0; i < returned; ++i) {
                    if (heur[i].state == CUBLAS_STATUS_SUCCESS && heur[i].workspaceSize <= max_ws) {
                        out_algo = heur[i].algo;
                        found    = true;
                        break;
                    }
                }
            }
        }
        cublasLtMatmulPreferenceDestroy(pref);
        if (found) {
            algo_cache[key] = out_algo;
        }
        return found;
    }
};

/* Function-local static: constructed lazily AFTER cudart init -> destroyed BEFORE cudart teardown! */
M5PrefillState& get_prefill_state() {
    static M5PrefillState s_state;
    return s_state;
}

bool run_bf16_lt_gemm_locked(
    M5PrefillState& st,
    const __nv_bfloat16* d_w_bf16, /* [m_rows, k_cols] row-major */
    const __nv_bfloat16* d_x_bf16, /* [n_toks, k_cols] row-major */
    __nv_bfloat16* d_y_bf16,       /* [n_toks, ld_out] row-major, writing cols [0..m_rows-1] */
    uint32_t m_rows,
    uint32_t n_toks,
    uint32_t k_cols,
    uint32_t ld_out,
    bool accumulate,
    cudaStream_t stream)
{
    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t layA = nullptr, layB = nullptr, layC = nullptr, layD = nullptr;

    if (cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) {
        return false;
    }
    const cublasOperation_t opA = CUBLAS_OP_T;
    const cublasOperation_t opB = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB));

    bool ok = false;
    if (cublasLtMatrixLayoutCreate(&layA, CUDA_R_16BF, k_cols, m_rows, k_cols) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatrixLayoutCreate(&layB, CUDA_R_16BF, k_cols, n_toks, k_cols) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatrixLayoutCreate(&layC, CUDA_R_16BF, m_rows, n_toks, ld_out) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatrixLayoutCreate(&layD, CUDA_R_16BF, m_rows, n_toks, ld_out) == CUBLAS_STATUS_SUCCESS) {
        cublasLtMatmulAlgo_t algo{};
        if (st.lookup_or_find_algo_locked(m_rows, n_toks, k_cols, ld_out, 0u, desc, layA, layB, layC, layD, algo)) {
            const float alpha = 1.0f;
            const float beta  = accumulate ? 1.0f : 0.0f;
            const cublasStatus_t status = cublasLtMatmul(
                st.lt_handle,
                desc,
                &alpha,
                d_w_bf16, layA,
                d_x_bf16, layB,
                &beta,
                d_y_bf16, layC,
                d_y_bf16, layD,
                &algo,
                st.d_lt_workspace,
                st.lt_ws_bytes,
                stream);
            ok = (status == CUBLAS_STATUS_SUCCESS);
        }
    }

    if (layD) cublasLtMatrixLayoutDestroy(layD);
    if (layC) cublasLtMatrixLayoutDestroy(layC);
    if (layB) cublasLtMatrixLayoutDestroy(layB);
    if (layA) cublasLtMatrixLayoutDestroy(layA);
    cublasLtMatmulDescDestroy(desc);
    return ok;
}

} /* anonymous namespace */

/* ============================================================================
 * 5. Host Dispatchers (called from kernels_core.cu and kernels_moe.cu)
 * ============================================================================ */

bool try_launch_linear_bf16_prefill_tc(
    const __nv_bfloat16* X,
    const M5LinearWeight& W_in,
    __nv_bfloat16* Y,
    uint32_t T,
    bool accumulate,
    cudaStream_t stream,
    float relu2_clamp)
{
    M5LinearWeight W = W_in;
    if (T >= 64u && W.format == M5_WEIGHT_NVFP4 &&
        W.prefill_mxfp8_data != nullptr && W.prefill_mxfp8_scale != nullptr &&
        (W.cols & 127u) == 0u) {
        W.format     = M5_WEIGHT_MXFP8;
        W.data       = W.prefill_mxfp8_data;
        W.scale      = W.prefill_mxfp8_scale;
        W.wht16_rht  = false;
        W.wht16_seed = 0u;
    }
    if (T < 8u || W.rows < 16u || W.cols < 32u || !X || !W.data || !Y) return false;
    if (T < 64u && M5PrefillState::is_stream_capturing(stream)) return false;
    if ((((uintptr_t)X | (uintptr_t)W.data | (uintptr_t)Y) & 15u) != 0u) return false;

    const bool want_relu2 = (relu2_clamp > 0.0f);
    const bool fuse_relu2 = (!accumulate && want_relu2);

    const bool need_dequant = (W.format != M5_WEIGHT_BF16);
    if (need_dequant) {
        if (W.format == M5_WEIGHT_MXFP8 || W.format == M5_WEIGHT_MXFP4 || W.format == M5_WEIGHT_NVFP4) {
            if ((W.cols & 31u) != 0u || !W.scale) return false;
        } else {
            if ((W.cols & 15u) != 0u) return false;
            if ((W.format == M5_WEIGHT_FP8_CHANNEL || W.format == M5_WEIGHT_FP8_BLOCK128) && !W.scale_f32) {
                return false;
            }
        }
    }

    /* Bespoke zero-cuBLASLt SM121 Native MXFP8 QMMA.SF.16832 Tensor Core GEMM (T >= 64, K % 128 == 0):
     * 2D coalesced MXFP8 quantizer (writing transposed X_sf_T) + 3-5 us W_sf transpose + 3-stage TMA 2-CTA/SM
     * QMMA.SF.16832 (200-213 TFLOP/s on GB10; 128t 64x64 warp-tile for K > 4096; cp.async fallback if TMA unavailable). */
    if (T >= 64u && W.format == M5_WEIGHT_MXFP8 && (W.cols & 127u) == 0u && W.scale != nullptr) {
        M5PrefillState& st = get_prefill_state();
        std::lock_guard<std::mutex> lk(st.mu);
        const uint32_t* d_w_sf_t_cached = reinterpret_cast<const uint32_t*>(
            st.lookup_wsf_locked(W.scale, W.rows, W.cols, /*is_nvfp4=*/false));
        const size_t   x_q_bytes     = (((size_t)T * (size_t)W.cols) + 255u) & ~255u;
        const size_t   x_sf_t_bytes  = (((size_t)(W.cols >> 7) * (size_t)T * sizeof(uint32_t)) + 255u) & ~255u;
        const size_t   w_sf_t_bytes  = d_w_sf_t_cached ? 0u : ((((size_t)(W.cols >> 7) * (size_t)W.rows * sizeof(uint32_t)) + 255u) & ~255u);
        const uint32_t n_bn_tiles    = (T + 127u) / 128u;
        const size_t   bn_done_bytes = (((size_t)n_bn_tiles * sizeof(uint32_t)) + 255u) & ~255u;
        if (st.ensure_mxfp8_x_locked(x_q_bytes + x_sf_t_bytes + w_sf_t_bytes + bn_done_bytes, stream)) {
            uint8_t*  const d_x_e4m3      = st.d_mxfp8_x_buf;
            uint32_t* const d_x_sf_t      = reinterpret_cast<uint32_t*>(st.d_mxfp8_x_buf + x_q_bytes);
            uint32_t* const d_w_sf_t_scr  = reinterpret_cast<uint32_t*>(st.d_mxfp8_x_buf + x_q_bytes + x_sf_t_bytes);
            const uint32_t* d_w_sf_t      = d_w_sf_t_cached ? d_w_sf_t_cached : d_w_sf_t_scr;
            uint32_t* const d_bn_done_buf = reinterpret_cast<uint32_t*>(st.d_mxfp8_x_buf + x_q_bytes + x_sf_t_bytes + w_sf_t_bytes);

            const bool     use_pdl   = m5_prefill_pdl_enabled();
            const bool     use_snkx  = m5_dense_snkx_enabled();
            const dim3     tgrid(((W.cols >> 7) + 31u) >> 5, (W.rows + 31u) >> 5);
            const dim3     qgrid(W.cols >> 7, (T + 31u) >> 5);
            const dim3     grid((W.rows + 127u) / 128u, n_bn_tiles);
            const bool     use_h1    = (!use_snkx) && (W.rows >= 3072u && T >= 2048u && W.cols <= 4096u);
            CUtensorMap    tmW, tmX;
            const bool     tma_ok    = st.ensure_tma_locked() &&
                                       st.encode_tma_2d_u8_64x128(tmW, W.data, W.rows, W.cols, !use_h1) &&
                                       st.encode_tma_2d_u8_64x128(tmX, d_x_e4m3, T, W.cols, true);
            const bool     chain_pdl = use_pdl && tma_ok;
            const bool     do_disc   = tma_ok && (T >= 512u) && (x_q_bytes >= (1ull << 20));
            uint32_t*      const d_bn_done = do_disc ? d_bn_done_buf : nullptr;
            const uint8_t* const d_x_disc  = do_disc ? d_x_e4m3 : nullptr;

            if (!d_w_sf_t_cached) {
                k_m5_transpose_wsf<<<tgrid, 256u, 0, stream>>>(
                    W.scale, d_w_sf_t_scr, W.rows, W.cols, chain_pdl ? 2u : 0u, d_bn_done, n_bn_tiles);
                pdl_launch(k_m5_quant_bf16_to_mxfp8, qgrid, 256u, 0, stream, chain_pdl,
                    X, d_x_e4m3, d_x_sf_t, T, W.cols, chain_pdl ? 3u : 0u, (uint32_t*)nullptr, 0u);
            } else {
                k_m5_quant_bf16_to_mxfp8<<<qgrid, 256u, 0, stream>>>(
                    X, d_x_e4m3, d_x_sf_t, T, W.cols, chain_pdl ? 2u : 0u, d_bn_done, n_bn_tiles);
            }

            if (tma_ok) {
                const size_t   y_bytes  = (size_t)W.rows * (size_t)T * sizeof(__nv_bfloat16);
                const bool     st_cs    = (y_bytes > (20ull << 20));
                const uint32_t gemm_pdl = chain_pdl ? 1u : 0u;
                if (accumulate) {
                    if (st_cs) {
                        pdl_launch(k_m5_mxfp8_omma_tma_128t_128x128x64<true, true, false>, grid, 128u, M5_MXFP8_TMA_SMEM_BYTES, stream, chain_pdl,
                            tmW, tmX, d_w_sf_t, d_x_sf_t, Y, W.rows, T, W.cols, gemm_pdl, d_x_disc, d_bn_done, 0.0f, use_snkx);
                    } else {
                        pdl_launch(k_m5_mxfp8_omma_tma_128t_128x128x64<true, false, false>, grid, 128u, M5_MXFP8_TMA_SMEM_BYTES, stream, chain_pdl,
                            tmW, tmX, d_w_sf_t, d_x_sf_t, Y, W.rows, T, W.cols, gemm_pdl, d_x_disc, d_bn_done, 0.0f, use_snkx);
                    }
                    if (want_relu2) {
                        launch_clamped_relu2_inplace(Y, T * W.rows, relu2_clamp, stream);
                    }
                } else if (fuse_relu2) {
                    if (st_cs) {
                        pdl_launch(k_m5_mxfp8_omma_tma_128t_128x128x64<false, true, true>, grid, 128u, M5_MXFP8_TMA_SMEM_BYTES, stream, chain_pdl,
                            tmW, tmX, d_w_sf_t, d_x_sf_t, Y, W.rows, T, W.cols, gemm_pdl, d_x_disc, d_bn_done, relu2_clamp, use_snkx);
                    } else {
                        pdl_launch(k_m5_mxfp8_omma_tma_128t_128x128x64<false, false, true>, grid, 128u, M5_MXFP8_TMA_SMEM_BYTES, stream, chain_pdl,
                            tmW, tmX, d_w_sf_t, d_x_sf_t, Y, W.rows, T, W.cols, gemm_pdl, d_x_disc, d_bn_done, relu2_clamp, use_snkx);
                    }
                } else if (st_cs) {
                    pdl_launch(k_m5_mxfp8_omma_tma_128t_128x128x64<false, true, false>, grid, 128u, M5_MXFP8_TMA_SMEM_BYTES, stream, chain_pdl,
                        tmW, tmX, d_w_sf_t, d_x_sf_t, Y, W.rows, T, W.cols, gemm_pdl, d_x_disc, d_bn_done, 0.0f, use_snkx);
                } else {
                    pdl_launch(k_m5_mxfp8_omma_tma_128t_128x128x64<false, false, false>, grid, 128u, M5_MXFP8_TMA_SMEM_BYTES, stream, chain_pdl,
                        tmW, tmX, d_w_sf_t, d_x_sf_t, Y, W.rows, T, W.cols, gemm_pdl, d_x_disc, d_bn_done, 0.0f, use_snkx);
                }
            } else {
                if (accumulate) {
                    k_m5_mxfp8_omma_gemm_128x128x64<true><<<grid, 256u, 0, stream>>>(
                        reinterpret_cast<const uint8_t*>(W.data), d_w_sf_t, d_x_e4m3, d_x_sf_t, Y, W.rows, T, W.cols);
                } else {
                    k_m5_mxfp8_omma_gemm_128x128x64<false><<<grid, 256u, 0, stream>>>(
                        reinterpret_cast<const uint8_t*>(W.data), d_w_sf_t, d_x_e4m3, d_x_sf_t, Y, W.rows, T, W.cols);
                }
                if (want_relu2) {
                    launch_clamped_relu2_inplace(Y, T * W.rows, relu2_clamp, stream);
                }
            }
            return true;
        }
    }

    /* Fallback for T >= 64 MXFP8 with K % 128 == 64: zero-cuBLASLt W8A16 MXFP8 Tensor Core GEMM. */
    if (T >= 64u && W.format == M5_WEIGHT_MXFP8 && (W.cols & 63u) == 0u && W.scale != nullptr) {
        const dim3 grid((W.rows + 127u) / 128u, (T + 127u) / 128u);
        if (accumulate) {
            k_m5_w8a16_mxfp8_gemm_128x128x64<true><<<grid, 256u, 0, stream>>>(
                reinterpret_cast<const uint8_t*>(W.data), W.scale, X, Y, W.rows, T, W.cols);
        } else {
            k_m5_w8a16_mxfp8_gemm_128x128x64<false><<<grid, 256u, 0, stream>>>(
                reinterpret_cast<const uint8_t*>(W.data), W.scale, X, Y, W.rows, T, W.cols);
        }
        if (want_relu2) {
            launch_clamped_relu2_inplace(Y, T * W.rows, relu2_clamp, stream);
        }
        return true;
    }

    /* Native SM121 1-Term / 2-Term NVFP4 OMMA.SF.16864 (scale_vec::4X, ue4m3 block-16) Early-TMA GEMM
     * (T >= 64, K % 128 == 0): zero cuBLASLt, zero BF16 staging buffer, exact per-token dynamic x_scale2[tok].
     * Uses 3-stage 1-term OMMA on interior layers when SPARKLES_M5_PREFILL_1TERM enables dense 1-term. */
    if (T >= 64u && W.format == M5_WEIGHT_NVFP4 && (W.cols & 127u) == 0u && W.scale != nullptr) {
        const bool use_1term_nvfp4 = g_m5_prefill_nvfp4_1term_scope &&
                                     m5_prefill_1term_dense_enabled() &&
                                     (T >= m5_prefill_1term_min_t());
        M5PrefillState& st = get_prefill_state();
        std::lock_guard<std::mutex> lk(st.mu);
        const uint2* d_w_sf_t_cached = reinterpret_cast<const uint2*>(
            st.lookup_wsf_locked(W.scale, W.rows, W.cols, /*is_nvfp4=*/true));
        const size_t x_q_bytes     = (((size_t)T * (size_t)(W.cols >> 1)) + 255u) & ~255u;
        const size_t x_sf_bytes    = use_1term_nvfp4
            ? ((((size_t)(W.cols >> 7) * (size_t)T * sizeof(uint2)) + 255u) & ~255u)
            : ((((size_t)(W.cols >> 7) * (size_t)T * sizeof(uint4)) + 255u) & ~255u);
        const size_t w_sf_t_bytes  = d_w_sf_t_cached ? 0u : ((((size_t)(W.cols >> 7) * (size_t)W.rows * sizeof(uint2)) + 255u) & ~255u);
        const size_t x_s2_bytes    = (((size_t)T * sizeof(float)) + 255u) & ~255u;
        const uint32_t n_bn_tiles  = (T + 127u) / 128u;
        const size_t bn_done_bytes = (((size_t)n_bn_tiles * sizeof(uint32_t)) + 255u) & ~255u;
        const size_t need_bytes    = (use_1term_nvfp4 ? x_q_bytes : (2u * x_q_bytes)) +
                                     x_sf_bytes + w_sf_t_bytes + x_s2_bytes + bn_done_bytes;
        if (st.ensure_nvfp4_tma_locked() && st.ensure_mxfp8_x_locked(need_bytes, stream)) {
            uint8_t* const d_x_qh = st.d_mxfp8_x_buf;
            uint8_t* const d_x_ql = use_1term_nvfp4 ? nullptr : (d_x_qh + x_q_bytes);
            uint8_t* const d_x_sf_raw = d_x_qh + (use_1term_nvfp4 ? x_q_bytes : (2u * x_q_bytes));
            uint2*   const d_w_sf_t_scr = reinterpret_cast<uint2*>(d_x_sf_raw + x_sf_bytes);
            const uint2*   d_w_sf_t     = d_w_sf_t_cached ? d_w_sf_t_cached : d_w_sf_t_scr;
            float*   const d_x_s2       = reinterpret_cast<float*>(d_x_sf_raw + x_sf_bytes + w_sf_t_bytes);
            uint32_t* const d_bn_done_buf = reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(d_x_s2) + x_s2_bytes);

            const bool use_snkx = m5_dense_snkx_enabled();
            const bool use_h1   = (!use_snkx) && (W.rows >= 3072u && T >= 2048u && W.cols <= 4096u);
            CUtensorMap tmW{}, tmXh{}, tmXl{};
            const bool tmaps_ok =
                st.encode_tma_2d_u8_64x128(tmW, W.data, W.rows, W.cols >> 1, !use_h1) &&
                st.encode_tma_2d_u8_64x128(tmXh, d_x_qh, T, W.cols >> 1, true) &&
                (use_1term_nvfp4 || st.encode_tma_2d_u8_64x128(tmXl, d_x_ql, T, W.cols >> 1, true));
            if (tmaps_ok) {
                const bool     use_pdl  = m5_prefill_pdl_enabled();
                const bool     q_pdl_en = use_pdl && !d_w_sf_t_cached;
                const uint32_t q_pdl    = use_pdl ? (d_w_sf_t_cached ? 2u : 3u) : 0u;
                const uint32_t gemm_pdl = use_pdl ? 1u : 0u;
                const size_t   disc_sz  = use_1term_nvfp4 ? x_q_bytes : (2u * x_q_bytes);
                const bool     do_disc  = (T >= 512u) && (disc_sz >= (1ull << 20));
                uint32_t* const d_bn_done      = do_disc ? d_bn_done_buf : nullptr;
                const uint8_t* const d_xh_disc = do_disc ? d_x_qh : nullptr;
                const uint8_t* const d_xl_disc = (do_disc && !use_1term_nvfp4) ? d_x_ql : nullptr;
                uint32_t* const q_bn_done      = d_w_sf_t_cached ? d_bn_done : nullptr;
                const uint32_t  q_n_bn         = d_w_sf_t_cached ? n_bn_tiles : 0u;

                if (!d_w_sf_t_cached) {
                    const dim3 tgrid(((W.cols >> 7) + 31u) >> 5, (W.rows + 31u) >> 5);
                    k_m5_transpose_nvfp4_wsf<<<tgrid, 256u, 0, stream>>>(
                        W.scale, d_w_sf_t_scr, W.rows, W.cols, use_pdl ? 2u : 0u, d_bn_done, n_bn_tiles);
                }

                const uint32_t n_blk16 = W.cols >> 4;
                const dim3   grid((W.rows + 127u) / 128u, n_bn_tiles);
                const size_t y_bytes = (size_t)W.rows * (size_t)T * sizeof(__nv_bfloat16);
                const bool   st_cs   = (y_bytes > (20ull << 20));

                if (use_1term_nvfp4) {
                    uint2* const d_x_sf_1t = reinterpret_cast<uint2*>(d_x_sf_raw);
                    auto launch_q1 = [&](auto wht_tag) {
                        constexpr bool WHT16 = decltype(wht_tag)::value;
                        const uint32_t seed = WHT16 ? W.wht16_seed : 0u;
                        if (T >= 256u && n_blk16 <= 96u) {
                            pdl_launch(k_m5_quant_bf16_to_nvfp4_1term<96u, 8u, WHT16>, dim3((T + 7u) >> 3), 96u, 0, stream, q_pdl_en,
                                X, d_x_qh, d_x_sf_1t, d_x_s2, T, W.cols, q_pdl, q_bn_done, q_n_bn, seed);
                        } else if (T >= 256u && n_blk16 <= 192u) {
                            pdl_launch(k_m5_quant_bf16_to_nvfp4_1term<192u, 8u, WHT16>, dim3((T + 7u) >> 3), 192u, 0, stream, q_pdl_en,
                                X, d_x_qh, d_x_sf_1t, d_x_s2, T, W.cols, q_pdl, q_bn_done, q_n_bn, seed);
                        } else if (T >= 256u && n_blk16 <= 256u) {
                            pdl_launch(k_m5_quant_bf16_to_nvfp4_1term<256u, 8u, WHT16>, dim3((T + 7u) >> 3), 256u, 0, stream, q_pdl_en,
                                X, d_x_qh, d_x_sf_1t, d_x_s2, T, W.cols, q_pdl, q_bn_done, q_n_bn, seed);
                        } else if (T >= 256u && n_blk16 <= 768u) {
                            pdl_launch(k_m5_quant_bf16_to_nvfp4_1term<768u, 4u, WHT16>, dim3((T + 3u) >> 2), 768u, 0, stream, q_pdl_en,
                                X, d_x_qh, d_x_sf_1t, d_x_s2, T, W.cols, q_pdl, q_bn_done, q_n_bn, seed);
                        } else if (n_blk16 <= 96u) {
                            pdl_launch(k_m5_quant_bf16_to_nvfp4_1term<96u, 1u, WHT16>, dim3(T), 96u, 0, stream, q_pdl_en,
                                X, d_x_qh, d_x_sf_1t, d_x_s2, T, W.cols, q_pdl, q_bn_done, q_n_bn, seed);
                        } else if (n_blk16 <= 192u) {
                            pdl_launch(k_m5_quant_bf16_to_nvfp4_1term<192u, 1u, WHT16>, dim3(T), 192u, 0, stream, q_pdl_en,
                                X, d_x_qh, d_x_sf_1t, d_x_s2, T, W.cols, q_pdl, q_bn_done, q_n_bn, seed);
                        } else if (n_blk16 <= 256u) {
                            pdl_launch(k_m5_quant_bf16_to_nvfp4_1term<256u, 1u, WHT16>, dim3(T), 256u, 0, stream, q_pdl_en,
                                X, d_x_qh, d_x_sf_1t, d_x_s2, T, W.cols, q_pdl, q_bn_done, q_n_bn, seed);
                        } else if (n_blk16 <= 768u) {
                            pdl_launch(k_m5_quant_bf16_to_nvfp4_1term<768u, 1u, WHT16>, dim3(T), 768u, 0, stream, q_pdl_en,
                                X, d_x_qh, d_x_sf_1t, d_x_s2, T, W.cols, q_pdl, q_bn_done, q_n_bn, seed);
                        } else {
                            pdl_launch(k_m5_quant_bf16_to_nvfp4_1term<256u, 1u, WHT16>, dim3(T), 256u, 0, stream, q_pdl_en,
                                X, d_x_qh, d_x_sf_1t, d_x_s2, T, W.cols, q_pdl, q_bn_done, q_n_bn, seed);
                        }
                    };
                    if (W.wht16_rht) launch_q1(std::true_type{});
                    else             launch_q1(std::false_type{});

                    const bool use_bm256 = m5_nvfp4_1t_bm256_enabled() && !use_snkx &&
                                           (W.rows >= 256u) && (T >= 256u);
                    const dim3 bm256_grid((W.rows + 255u) / 256u, n_bn_tiles);
                    if (use_bm256) {
                        if (accumulate) {
                            if (st_cs) {
                                pdl_launch(k_m5_nvfp4_omma_tma_256t_256x128x128_1term<true, true, false>, bm256_grid, 256u, M5_NVFP4_BM256_3S_SMEM_BYTES, stream, use_pdl,
                                    tmW, tmXh, d_w_sf_t, d_x_sf_1t, d_x_s2, Y, W.rows, T, W.cols, W.scale2, gemm_pdl, d_xh_disc, d_bn_done, 0.0f);
                            } else {
                                pdl_launch(k_m5_nvfp4_omma_tma_256t_256x128x128_1term<true, false, false>, bm256_grid, 256u, M5_NVFP4_BM256_3S_SMEM_BYTES, stream, use_pdl,
                                    tmW, tmXh, d_w_sf_t, d_x_sf_1t, d_x_s2, Y, W.rows, T, W.cols, W.scale2, gemm_pdl, d_xh_disc, d_bn_done, 0.0f);
                            }
                            if (want_relu2) {
                                launch_clamped_relu2_inplace(Y, T * W.rows, relu2_clamp, stream);
                            }
                        } else if (fuse_relu2) {
                            if (st_cs) {
                                pdl_launch(k_m5_nvfp4_omma_tma_256t_256x128x128_1term<false, true, true>, bm256_grid, 256u, M5_NVFP4_BM256_3S_SMEM_BYTES, stream, use_pdl,
                                    tmW, tmXh, d_w_sf_t, d_x_sf_1t, d_x_s2, Y, W.rows, T, W.cols, W.scale2, gemm_pdl, d_xh_disc, d_bn_done, relu2_clamp);
                            } else {
                                pdl_launch(k_m5_nvfp4_omma_tma_256t_256x128x128_1term<false, false, true>, bm256_grid, 256u, M5_NVFP4_BM256_3S_SMEM_BYTES, stream, use_pdl,
                                    tmW, tmXh, d_w_sf_t, d_x_sf_1t, d_x_s2, Y, W.rows, T, W.cols, W.scale2, gemm_pdl, d_xh_disc, d_bn_done, relu2_clamp);
                            }
                        } else if (st_cs) {
                            pdl_launch(k_m5_nvfp4_omma_tma_256t_256x128x128_1term<false, true, false>, bm256_grid, 256u, M5_NVFP4_BM256_3S_SMEM_BYTES, stream, use_pdl,
                                tmW, tmXh, d_w_sf_t, d_x_sf_1t, d_x_s2, Y, W.rows, T, W.cols, W.scale2, gemm_pdl, d_xh_disc, d_bn_done, 0.0f);
                        } else {
                            pdl_launch(k_m5_nvfp4_omma_tma_256t_256x128x128_1term<false, false, false>, bm256_grid, 256u, M5_NVFP4_BM256_3S_SMEM_BYTES, stream, use_pdl,
                                tmW, tmXh, d_w_sf_t, d_x_sf_1t, d_x_s2, Y, W.rows, T, W.cols, W.scale2, gemm_pdl, d_xh_disc, d_bn_done, 0.0f);
                        }
                        return true;
                    }

                    if (accumulate) {
                        if (st_cs) {
                            pdl_launch(k_m5_nvfp4_omma_tma_128t_128x128x128_1term<true, true, false>, grid, 128u, M5_NVFP4_TMA_SMEM_BYTES, stream, use_pdl,
                                tmW, tmXh, d_w_sf_t, d_x_sf_1t, d_x_s2, Y, W.rows, T, W.cols, W.scale2, gemm_pdl, d_xh_disc, d_bn_done, 0.0f, use_snkx);
                        } else {
                            pdl_launch(k_m5_nvfp4_omma_tma_128t_128x128x128_1term<true, false, false>, grid, 128u, M5_NVFP4_TMA_SMEM_BYTES, stream, use_pdl,
                                tmW, tmXh, d_w_sf_t, d_x_sf_1t, d_x_s2, Y, W.rows, T, W.cols, W.scale2, gemm_pdl, d_xh_disc, d_bn_done, 0.0f, use_snkx);
                        }
                        if (want_relu2) {
                            launch_clamped_relu2_inplace(Y, T * W.rows, relu2_clamp, stream);
                        }
                    } else if (fuse_relu2) {
                        if (st_cs) {
                            pdl_launch(k_m5_nvfp4_omma_tma_128t_128x128x128_1term<false, true, true>, grid, 128u, M5_NVFP4_TMA_SMEM_BYTES, stream, use_pdl,
                                tmW, tmXh, d_w_sf_t, d_x_sf_1t, d_x_s2, Y, W.rows, T, W.cols, W.scale2, gemm_pdl, d_xh_disc, d_bn_done, relu2_clamp, use_snkx);
                        } else {
                            pdl_launch(k_m5_nvfp4_omma_tma_128t_128x128x128_1term<false, false, true>, grid, 128u, M5_NVFP4_TMA_SMEM_BYTES, stream, use_pdl,
                                tmW, tmXh, d_w_sf_t, d_x_sf_1t, d_x_s2, Y, W.rows, T, W.cols, W.scale2, gemm_pdl, d_xh_disc, d_bn_done, relu2_clamp, use_snkx);
                        }
                    } else if (st_cs) {
                        pdl_launch(k_m5_nvfp4_omma_tma_128t_128x128x128_1term<false, true, false>, grid, 128u, M5_NVFP4_TMA_SMEM_BYTES, stream, use_pdl,
                            tmW, tmXh, d_w_sf_t, d_x_sf_1t, d_x_s2, Y, W.rows, T, W.cols, W.scale2, gemm_pdl, d_xh_disc, d_bn_done, 0.0f, use_snkx);
                    } else {
                        pdl_launch(k_m5_nvfp4_omma_tma_128t_128x128x128_1term<false, false, false>, grid, 128u, M5_NVFP4_TMA_SMEM_BYTES, stream, use_pdl,
                            tmW, tmXh, d_w_sf_t, d_x_sf_1t, d_x_s2, Y, W.rows, T, W.cols, W.scale2, gemm_pdl, d_xh_disc, d_bn_done, 0.0f, use_snkx);
                    }
                    return true;
                }

                uint4* const d_x_sf_2t = reinterpret_cast<uint4*>(d_x_sf_raw);
                auto launch_q2 = [&](auto wht_tag) {
                    constexpr bool WHT16 = decltype(wht_tag)::value;
                    const uint32_t seed = WHT16 ? W.wht16_seed : 0u;
                    if (T >= 256u && n_blk16 <= 96u) {
                        pdl_launch(k_m5_quant_bf16_to_nvfp4_2term<96u, 8u, WHT16>, dim3((T + 7u) >> 3), 96u, 0, stream, q_pdl_en,
                            X, d_x_qh, d_x_ql, d_x_sf_2t, d_x_s2, T, W.cols, q_pdl, q_bn_done, q_n_bn, seed);
                    } else if (T >= 256u && n_blk16 <= 192u) {
                        pdl_launch(k_m5_quant_bf16_to_nvfp4_2term<192u, 8u, WHT16>, dim3((T + 7u) >> 3), 192u, 0, stream, q_pdl_en,
                            X, d_x_qh, d_x_ql, d_x_sf_2t, d_x_s2, T, W.cols, q_pdl, q_bn_done, q_n_bn, seed);
                    } else if (T >= 256u && n_blk16 <= 256u) {
                        pdl_launch(k_m5_quant_bf16_to_nvfp4_2term<256u, 8u, WHT16>, dim3((T + 7u) >> 3), 256u, 0, stream, q_pdl_en,
                            X, d_x_qh, d_x_ql, d_x_sf_2t, d_x_s2, T, W.cols, q_pdl, q_bn_done, q_n_bn, seed);
                    } else if (T >= 256u && n_blk16 <= 768u) {
                        pdl_launch(k_m5_quant_bf16_to_nvfp4_2term<768u, 4u, WHT16>, dim3((T + 3u) >> 2), 768u, 0, stream, q_pdl_en,
                            X, d_x_qh, d_x_ql, d_x_sf_2t, d_x_s2, T, W.cols, q_pdl, q_bn_done, q_n_bn, seed);
                    } else if (n_blk16 <= 96u) {
                        pdl_launch(k_m5_quant_bf16_to_nvfp4_2term<96u, 1u, WHT16>, dim3(T), 96u, 0, stream, q_pdl_en,
                            X, d_x_qh, d_x_ql, d_x_sf_2t, d_x_s2, T, W.cols, q_pdl, q_bn_done, q_n_bn, seed);
                    } else if (n_blk16 <= 192u) {
                        pdl_launch(k_m5_quant_bf16_to_nvfp4_2term<192u, 1u, WHT16>, dim3(T), 192u, 0, stream, q_pdl_en,
                            X, d_x_qh, d_x_ql, d_x_sf_2t, d_x_s2, T, W.cols, q_pdl, q_bn_done, q_n_bn, seed);
                    } else if (n_blk16 <= 256u) {
                        pdl_launch(k_m5_quant_bf16_to_nvfp4_2term<256u, 1u, WHT16>, dim3(T), 256u, 0, stream, q_pdl_en,
                            X, d_x_qh, d_x_ql, d_x_sf_2t, d_x_s2, T, W.cols, q_pdl, q_bn_done, q_n_bn, seed);
                    } else if (n_blk16 <= 768u) {
                        pdl_launch(k_m5_quant_bf16_to_nvfp4_2term<768u, 1u, WHT16>, dim3(T), 768u, 0, stream, q_pdl_en,
                            X, d_x_qh, d_x_ql, d_x_sf_2t, d_x_s2, T, W.cols, q_pdl, q_bn_done, q_n_bn, seed);
                    } else {
                        pdl_launch(k_m5_quant_bf16_to_nvfp4_2term<256u, 1u, WHT16>, dim3(T), 256u, 0, stream, q_pdl_en,
                            X, d_x_qh, d_x_ql, d_x_sf_2t, d_x_s2, T, W.cols, q_pdl, q_bn_done, q_n_bn, seed);
                    }
                };
                if (W.wht16_rht) launch_q2(std::true_type{});
                else             launch_q2(std::false_type{});

                if (accumulate) {
                    if (st_cs) {
                        pdl_launch(k_m5_nvfp4_omma_tma_128t_128x128x128<true, true, false>, grid, 128u, M5_NVFP4_TMA_SMEM_BYTES, stream, use_pdl,
                            tmW, tmXh, tmXl, d_w_sf_t, d_x_sf_2t, d_x_s2, Y, W.rows, T, W.cols, W.scale2, gemm_pdl, d_xh_disc, d_xl_disc, d_bn_done, 0.0f, use_snkx);
                    } else {
                        pdl_launch(k_m5_nvfp4_omma_tma_128t_128x128x128<true, false, false>, grid, 128u, M5_NVFP4_TMA_SMEM_BYTES, stream, use_pdl,
                            tmW, tmXh, tmXl, d_w_sf_t, d_x_sf_2t, d_x_s2, Y, W.rows, T, W.cols, W.scale2, gemm_pdl, d_xh_disc, d_xl_disc, d_bn_done, 0.0f, use_snkx);
                    }
                    if (want_relu2) {
                        launch_clamped_relu2_inplace(Y, T * W.rows, relu2_clamp, stream);
                    }
                } else if (fuse_relu2) {
                    if (st_cs) {
                        pdl_launch(k_m5_nvfp4_omma_tma_128t_128x128x128<false, true, true>, grid, 128u, M5_NVFP4_TMA_SMEM_BYTES, stream, use_pdl,
                            tmW, tmXh, tmXl, d_w_sf_t, d_x_sf_2t, d_x_s2, Y, W.rows, T, W.cols, W.scale2, gemm_pdl, d_xh_disc, d_xl_disc, d_bn_done, relu2_clamp, use_snkx);
                    } else {
                        pdl_launch(k_m5_nvfp4_omma_tma_128t_128x128x128<false, false, true>, grid, 128u, M5_NVFP4_TMA_SMEM_BYTES, stream, use_pdl,
                            tmW, tmXh, tmXl, d_w_sf_t, d_x_sf_2t, d_x_s2, Y, W.rows, T, W.cols, W.scale2, gemm_pdl, d_xh_disc, d_xl_disc, d_bn_done, relu2_clamp, use_snkx);
                    }
                } else if (st_cs) {
                    pdl_launch(k_m5_nvfp4_omma_tma_128t_128x128x128<false, true, false>, grid, 128u, M5_NVFP4_TMA_SMEM_BYTES, stream, use_pdl,
                        tmW, tmXh, tmXl, d_w_sf_t, d_x_sf_2t, d_x_s2, Y, W.rows, T, W.cols, W.scale2, gemm_pdl, d_xh_disc, d_xl_disc, d_bn_done, 0.0f, use_snkx);
                } else {
                    pdl_launch(k_m5_nvfp4_omma_tma_128t_128x128x128<false, false, false>, grid, 128u, M5_NVFP4_TMA_SMEM_BYTES, stream, use_pdl,
                        tmW, tmXh, tmXl, d_w_sf_t, d_x_sf_2t, d_x_s2, Y, W.rows, T, W.cols, W.scale2, gemm_pdl, d_xh_disc, d_xl_disc, d_bn_done, 0.0f, use_snkx);
                }
                return true;
            }
        }
    }

    /* Bespoke zero-cuBLASLt SM121 BF16 Tensor Core GEMM (T >= 64):
     * - Early-TMA 64x128x32 (128t, 2 CTAs/SM, L2::evict_last W + evict_first X) for skinny M=64..768 at T >= 256
     * - 64x64x32 (3-4 CTAs/SM) for tiny-M (< 128) or short T < 256
     * - Early-TMA 128x128x32 (128t, 2 CTAs/SM) for larger M > 768 or ACCUMULATE */
    if (T >= 64u && W.format == M5_WEIGHT_BF16 && (W.cols & 31u) == 0u) {
        if (!accumulate && W.rows >= 64u && W.rows <= 512u && T >= 256u) {
            const dim3 grid((W.rows + 63u) / 64u, (T + 127u) / 128u);
            M5PrefillState& st = get_prefill_state();
            std::lock_guard<std::mutex> lk(st.mu);
            CUtensorMap tmW{}, tmX{};
            const bool use_h = (T >= 1024u);
            if (st.ensure_bf16_tma_locked()) {
                if ((W.cols & 63u) == 0u &&
                    st.encode_tma_2d_bf16_64x64(tmW, W.data, W.rows, W.cols) &&
                    st.encode_tma_2d_bf16_64x128(tmX, X, T, W.cols, !use_h)) {
                    k_m5_bf16_tma_64x128x64<false><<<grid, 128u, M5_BF16_TMA64_K64_SMEM_BYTES, stream>>>(
                        tmW, tmX, Y, W.rows, T, W.cols);
                    if (want_relu2) launch_clamped_relu2_inplace(Y, T * W.rows, relu2_clamp, stream);
                    return true;
                }
                if (st.encode_tma_2d_bf16_32x64(tmW, W.data, W.rows, W.cols) &&
                    st.encode_tma_2d_bf16_32x128(tmX, X, T, W.cols, !use_h)) {
                    k_m5_bf16_tma_64x128x32<false><<<grid, 128u, M5_BF16_TMA64_SMEM_BYTES, stream>>>(
                        tmW, tmX, Y, W.rows, T, W.cols);
                    if (want_relu2) launch_clamped_relu2_inplace(Y, T * W.rows, relu2_clamp, stream);
                    return true;
                }
            }
        }
        if (W.rows < 128u || (W.rows == 128u && T < 1024u)) {
            const dim3 grid((W.rows + 63u) / 64u, (T + 63u) / 64u);
            if (accumulate) {
                k_m5_bf16_gemm_64x64x32<false, true><<<grid, 128u, 0, stream>>>(
                    reinterpret_cast<const __nv_bfloat16*>(W.data), X, Y, W.rows, T, W.cols);
            } else {
                k_m5_bf16_gemm_64x64x32<false, false><<<grid, 128u, 0, stream>>>(
                    reinterpret_cast<const __nv_bfloat16*>(W.data), X, Y, W.rows, T, W.cols);
            }
        } else {
            const dim3 grid((W.rows + 127u) / 128u, (T + 127u) / 128u);
            M5PrefillState& st = get_prefill_state();
            std::lock_guard<std::mutex> lk(st.mu);
            CUtensorMap tmW{}, tmX{};
            if (st.ensure_bf16_tma_locked() &&
                st.encode_tma_2d_bf16_32x128(tmW, W.data, W.rows, W.cols) &&
                st.encode_tma_2d_bf16_32x128(tmX, X, T, W.cols)) {
                if (accumulate) {
                    k_m5_bf16_tma_128t_128x128x32<false, true, false><<<grid, 128u, M5_BF16_TMA_SMEM_BYTES, stream>>>(
                        tmW, tmX, Y, W.rows, T, W.cols);
                } else if (((size_t)W.rows * (size_t)T * sizeof(__nv_bfloat16)) > (20ull << 20)) {
                    k_m5_bf16_tma_128t_128x128x32<false, false, true><<<grid, 128u, M5_BF16_TMA_SMEM_BYTES, stream>>>(
                        tmW, tmX, Y, W.rows, T, W.cols);
                } else {
                    k_m5_bf16_tma_128t_128x128x32<false, false, false><<<grid, 128u, M5_BF16_TMA_SMEM_BYTES, stream>>>(
                        tmW, tmX, Y, W.rows, T, W.cols);
                }
            } else if (accumulate) {
                k_m5_bf16_gemm_128x128x32<false, true><<<grid, 256u, 0, stream>>>(
                    reinterpret_cast<const __nv_bfloat16*>(W.data), X, Y, W.rows, T, W.cols);
            } else {
                k_m5_bf16_gemm_128x128x32<false, false><<<grid, 256u, 0, stream>>>(
                    reinterpret_cast<const __nv_bfloat16*>(W.data), X, Y, W.rows, T, W.cols);
            }
        }
        if (want_relu2) {
            launch_clamped_relu2_inplace(Y, T * W.rows, relu2_clamp, stream);
        }
        return true;
    }

    if (M5PrefillState::is_stream_capturing(stream)) return false;
    M5PrefillState& st = get_prefill_state();
    std::lock_guard<std::mutex> lk(st.mu);
    if (!st.ensure_lt_locked(stream)) return false;

    if (!need_dequant) {
        if (!run_bf16_lt_gemm_locked(
                st,
                reinterpret_cast<const __nv_bfloat16*>(W.data),
                X, Y,
                W.rows, T, W.cols, W.rows,
                accumulate, stream)) {
            return false;
        }
        if (want_relu2) {
            launch_clamped_relu2_inplace(Y, T * W.rows, relu2_clamp, stream);
        }
        return true;
    }

    const size_t total_elems = (size_t)W.rows * (size_t)W.cols;
    if (!st.ensure_dequant_locked(total_elems, stream)) return false;

    /* Compute row slab size (multiple of 128 so Y + row_off stays 256B aligned if chunked). */
    uint32_t max_rows_per_slab = (uint32_t)(st.dequant_cap / (size_t)W.cols);
    if (max_rows_per_slab < W.rows) {
        max_rows_per_slab &= ~127u;
        if (max_rows_per_slab == 0u) return false;
    }

    const uint32_t vec16_per_row = W.cols >> 4;
    const uint32_t grid_x        = (vec16_per_row + 255u) / 256u;
    for (uint32_t row_off = 0u; row_off < W.rows; row_off += max_rows_per_slab) {
        const uint32_t chunk_rows = std::min(W.rows - row_off, max_rows_per_slab);
        const dim3     grid(grid_x, chunk_rows);

        switch (W.format) {
            case M5_WEIGHT_MXFP8:
                k_mxfp8_to_bf16_vec<<<grid, 256u, 0, stream>>>(
                    reinterpret_cast<const uint8_t*>(W.data), W.scale,
                    st.d_dequant_buf, row_off, chunk_rows, W.cols);
                break;
            case M5_WEIGHT_FP8_TENSOR:
                k_fp8_to_bf16_vec<M5_WEIGHT_FP8_TENSOR><<<grid, 256u, 0, stream>>>(
                    reinterpret_cast<const uint8_t*>(W.data), nullptr, W.scale2,
                    st.d_dequant_buf, row_off, chunk_rows, W.cols);
                break;
            case M5_WEIGHT_FP8_CHANNEL:
                k_fp8_to_bf16_vec<M5_WEIGHT_FP8_CHANNEL><<<grid, 256u, 0, stream>>>(
                    reinterpret_cast<const uint8_t*>(W.data), W.scale_f32, 1.0f,
                    st.d_dequant_buf, row_off, chunk_rows, W.cols);
                break;
            case M5_WEIGHT_FP8_BLOCK128:
                k_fp8_to_bf16_vec<M5_WEIGHT_FP8_BLOCK128><<<grid, 256u, 0, stream>>>(
                    reinterpret_cast<const uint8_t*>(W.data), W.scale_f32, 1.0f,
                    st.d_dequant_buf, row_off, chunk_rows, W.cols);
                break;
            case M5_WEIGHT_MXFP4:
                k_fp4_to_bf16_vec<true><<<grid, 256u, 0, stream>>>(
                    reinterpret_cast<const uint8_t*>(W.data), W.scale, 1.0f,
                    st.d_dequant_buf, row_off, chunk_rows, W.cols);
                break;
            case M5_WEIGHT_NVFP4:
                if (W.wht16_rht) {
                    k_fp4_to_bf16_vec<false, true><<<grid, 256u, 0, stream>>>(
                        reinterpret_cast<const uint8_t*>(W.data), W.scale, W.scale2,
                        st.d_dequant_buf, row_off, chunk_rows, W.cols, W.wht16_seed);
                } else {
                    k_fp4_to_bf16_vec<false, false><<<grid, 256u, 0, stream>>>(
                        reinterpret_cast<const uint8_t*>(W.data), W.scale, W.scale2,
                        st.d_dequant_buf, row_off, chunk_rows, W.cols, 0u);
                }
                break;
            default:
                return false;
        }

        if (!run_bf16_lt_gemm_locked(
                st,
                st.d_dequant_buf,
                X,
                Y + row_off,
                chunk_rows, T, W.cols, W.rows,
                accumulate, stream)) {
            return false;
        }
    }
    if (want_relu2) {
        launch_clamped_relu2_inplace(Y, T * W.rows, relu2_clamp, stream);
    }
    return true;
}

/* Wave 20B: Fused LayerNorm + MXFP8 Block-32 Quantization -> Native SM121 TMA QMMA.SF.16832 GEMM
 * (used for DSA idx_q_proj / wq_b). Eliminates the 24 MiB BF16 d_idx_q_in DRAM round-trip per
 * 4K chunk per attention layer with 0-ULP bit-exact output parity. */
void launch_layernorm_linear_bf16(
    const __nv_bfloat16* x,
    const __nv_bfloat16* ln_w,
    const __nv_bfloat16* ln_b,
    const M5LinearWeight& W,
    __nv_bfloat16* y,
    __nv_bfloat16* d_ln_fallback_buf,
    uint32_t T,
    float eps,
    cudaStream_t stream)
{
    if (T == 0u || W.rows == 0u || W.cols == 0u || !x || !W.data || !y) return;

    const bool can_fuse =
        (T >= 64u) &&
        (W.rows >= 16u) &&
        (W.format == M5_WEIGHT_MXFP8) &&
        ((W.cols & 127u) == 0u) &&
        (W.scale != nullptr) &&
        ((((uintptr_t)W.data | (uintptr_t)y) & 15u) == 0u) &&
        m5_fused_ln_mxfp8_enabled();

    if (can_fuse) {
        M5PrefillState& st = get_prefill_state();
        std::lock_guard<std::mutex> lk(st.mu);
        const uint32_t* d_w_sf_t_cached = reinterpret_cast<const uint32_t*>(
            st.lookup_wsf_locked(W.scale, W.rows, W.cols, /*is_nvfp4=*/false));
        const size_t   x_q_bytes     = (((size_t)T * (size_t)W.cols) + 255u) & ~255u;
        const size_t   x_sf_t_bytes  = (((size_t)(W.cols >> 7) * (size_t)T * sizeof(uint32_t)) + 255u) & ~255u;
        const size_t   w_sf_t_bytes  = d_w_sf_t_cached ? 0u : ((((size_t)(W.cols >> 7) * (size_t)W.rows * sizeof(uint32_t)) + 255u) & ~255u);
        const uint32_t n_bn_tiles    = (T + 127u) / 128u;
        const size_t   bn_done_bytes = (((size_t)n_bn_tiles * sizeof(uint32_t)) + 255u) & ~255u;

        if (st.ensure_mxfp8_x_locked(x_q_bytes + x_sf_t_bytes + w_sf_t_bytes + bn_done_bytes, stream)) {
            uint8_t*  const d_x_e4m3      = st.d_mxfp8_x_buf;
            uint32_t* const d_x_sf_t      = reinterpret_cast<uint32_t*>(st.d_mxfp8_x_buf + x_q_bytes);
            uint32_t* const d_w_sf_t_scr  = reinterpret_cast<uint32_t*>(st.d_mxfp8_x_buf + x_q_bytes + x_sf_t_bytes);
            const uint32_t* d_w_sf_t      = d_w_sf_t_cached ? d_w_sf_t_cached : d_w_sf_t_scr;
            uint32_t* const d_bn_done_buf = reinterpret_cast<uint32_t*>(st.d_mxfp8_x_buf + x_q_bytes + x_sf_t_bytes + w_sf_t_bytes);

            const bool     use_pdl   = m5_prefill_pdl_enabled();
            const bool     use_snkx  = m5_dense_snkx_enabled();
            const dim3     tgrid(((W.cols >> 7) + 31u) >> 5, (W.rows + 31u) >> 5);
            const dim3     grid((W.rows + 127u) / 128u, n_bn_tiles);
            const bool     use_h1    = (!use_snkx) && (W.rows >= 3072u && T >= 2048u && W.cols <= 4096u);
            CUtensorMap    tmW, tmX;
            const bool     tma_ok    = st.ensure_tma_locked() &&
                                       st.encode_tma_2d_u8_64x128(tmW, W.data, W.rows, W.cols, !use_h1) &&
                                       st.encode_tma_2d_u8_64x128(tmX, d_x_e4m3, T, W.cols, true);
            const bool     chain_pdl = use_pdl && tma_ok;
            const bool     do_disc   = tma_ok && (T >= 512u) && (x_q_bytes >= (1ull << 20));
            uint32_t*      const d_bn_done = do_disc ? d_bn_done_buf : nullptr;
            const uint8_t* const d_x_disc  = do_disc ? d_x_e4m3 : nullptr;
            uint32_t*      const q_bn_done = d_w_sf_t_cached ? d_bn_done : nullptr;
            const uint32_t       q_n_bn    = d_w_sf_t_cached ? n_bn_tiles : 0u;
            const bool           q_pdl_en  = chain_pdl && !d_w_sf_t_cached;
            const uint32_t       q_pdl     = chain_pdl ? (d_w_sf_t_cached ? 2u : 3u) : 0u;

            if (!d_w_sf_t_cached) {
                k_m5_transpose_wsf<<<tgrid, 256u, 0, stream>>>(
                    W.scale, d_w_sf_t_scr, W.rows, W.cols, chain_pdl ? 2u : 0u, d_bn_done, n_bn_tiles);
            }

            const bool aligned16 = ((((uintptr_t)x | (uintptr_t)ln_w | (uintptr_t)ln_b) & 15u) == 0u);
            if (aligned16 && W.cols == 3072u) {
                pdl_launch(k_m5_layernorm_quant_bf16_to_mxfp8_1pass<12>, dim3(T), 384u, 0, stream, q_pdl_en,
                    x, ln_w, ln_b, d_x_e4m3, d_x_sf_t, T, eps, q_pdl, q_bn_done, q_n_bn);
            } else if (aligned16 && W.cols == 5632u) {
                pdl_launch(k_m5_layernorm_quant_bf16_to_mxfp8_1pass<22>, dim3(T), 704u, 0, stream, q_pdl_en,
                    x, ln_w, ln_b, d_x_e4m3, d_x_sf_t, T, eps, q_pdl, q_bn_done, q_n_bn);
            } else {
                pdl_launch(k_m5_layernorm_quant_bf16_to_mxfp8_2pass, dim3(T), 256u, 0, stream, q_pdl_en,
                    x, ln_w, ln_b, d_x_e4m3, d_x_sf_t, T, W.cols, eps, q_pdl, q_bn_done, q_n_bn);
            }

            if (tma_ok) {
                const size_t   y_bytes  = (size_t)W.rows * (size_t)T * sizeof(__nv_bfloat16);
                const bool     st_cs    = (y_bytes > (20ull << 20));
                const uint32_t gemm_pdl = chain_pdl ? 1u : 0u;
                if (st_cs) {
                    pdl_launch(k_m5_mxfp8_omma_tma_128t_128x128x64<false, true, false>, grid, 128u, M5_MXFP8_TMA_SMEM_BYTES, stream, chain_pdl,
                        tmW, tmX, d_w_sf_t, d_x_sf_t, y, W.rows, T, W.cols, gemm_pdl, d_x_disc, d_bn_done, 0.0f, use_snkx);
                } else {
                    pdl_launch(k_m5_mxfp8_omma_tma_128t_128x128x64<false, false, false>, grid, 128u, M5_MXFP8_TMA_SMEM_BYTES, stream, chain_pdl,
                        tmW, tmX, d_w_sf_t, d_x_sf_t, y, W.rows, T, W.cols, gemm_pdl, d_x_disc, d_bn_done, 0.0f, use_snkx);
                }
            } else {
                k_m5_mxfp8_omma_gemm_128x128x64<false><<<grid, 256u, 0, stream>>>(
                    reinterpret_cast<const uint8_t*>(W.data), d_w_sf_t, d_x_e4m3, d_x_sf_t, y, W.rows, T, W.cols);
            }
            return;
        }
    }

    if (d_ln_fallback_buf != nullptr) {
        launch_layernorm_bf16(x, ln_w, ln_b, d_ln_fallback_buf, T, W.cols, eps, stream);
        launch_linear_bf16(d_ln_fallback_buf, W, y, T, false, stream);
    }
}

void m5_prefill_set_nvfp4_1term_scope(bool allow) {
    g_m5_prefill_nvfp4_1term_scope = allow;
}

void m5_prefill_set_moe_1term_scope(bool allow) {
    g_m5_prefill_moe_1term_scope = allow;
}

bool try_launch_m5_routed_experts_mxfp4_prefill_tc_ex(
    const __nv_bfloat16* x_latent,
    const M5ExpertWeights& experts,
    const int32_t* topk_ids,
    const float* topk_weights,
    __nv_bfloat16* out_latent,
    __nv_bfloat16* mid_scratch,
    float* acc_scratch,
    uint32_t T, uint32_t top_k,
    float clamp_val,
    const __nv_bfloat16* fc2_norm_w,
    float fc2_norm_eps,
    cudaStream_t stream)
{
    if (T < 16u || top_k == 0u || experts.format != M5_WEIGHT_MXFP4) return false;
    if (T < 64u && M5PrefillState::is_stream_capturing(stream)) return false;
    if (experts.n_experts == 0u || experts.n_experts > M5_PREFILL_MOE_MAX_EXP) return false;
    if ((experts.latent_dim & 127u) != 0u || (experts.inter_dim & 127u) != 0u) return false;
    if (experts.latent_dim == 0u || experts.inter_dim == 0u) return false;
    if (!x_latent || !experts.up_data || !experts.up_scale || !experts.down_data || !experts.down_scale ||
        !topk_ids || !topk_weights || !out_latent || !mid_scratch || !acc_scratch) {
        return false;
    }
    if ((((uintptr_t)x_latent | (uintptr_t)experts.up_data | (uintptr_t)experts.down_data |
          (uintptr_t)mid_scratch) & 15u) != 0u) {
        return false;
    }

    const uint32_t P         = T * top_k;
    const bool     use_2term = (T >= 64u);
    const bool     use_bm128 = use_2term &&
                               (experts.latent_dim <= 1024u) &&
                               ((experts.latent_dim & 255u) == 0u) &&
                               ((experts.inter_dim  & 255u) == 0u) &&
                               ((((uintptr_t)experts.up_data | (uintptr_t)experts.down_data) & 31u) == 0u);
    const uint32_t BM        = use_bm128 ? 128u : (use_2term ? 64u : 32u);
    const uint32_t max_tiles = std::min(P, experts.n_experts + (P / BM));

    M5PrefillState& st = get_prefill_state();
    std::lock_guard<std::mutex> lk(st.mu);
    if (!st.ensure_moe_locked(P, max_tiles, stream)) return false;

    const bool fuse_acc_zero = use_2term && ((((uintptr_t)acc_scratch) & 15u) == 0u);
    if (!fuse_acc_zero) {
        cudaMemsetAsync(acc_scratch, 0, (size_t)T * (size_t)experts.latent_dim * sizeof(float), stream);
    }

    bool cast_pdl = false;
    if (use_2term) {
        const size_t x_q_bytes  = (((size_t)T * (size_t)experts.latent_dim) + 255u) & ~255u;
        const size_t x_sf_bytes = (((size_t)T * (size_t)(experts.latent_dim >> 4)) + 255u) & ~255u;
        if (!st.ensure_moe_x_2t_locked(x_q_bytes + x_sf_bytes, stream)) return false;

        uint8_t* const d_x_q_2t  = st.d_moe_x_2t;
        uint8_t* const d_x_sf_2t = st.d_moe_x_2t + x_q_bytes;
        uint8_t* const d_mid_1t  = reinterpret_cast<uint8_t*>(mid_scratch);
        const uint32_t mid_row_stride = ((experts.inter_dim >> 1) + (experts.inter_dim >> 5) + 127u) & ~127u;

        const uint32_t up_grid_x = (experts.inter_dim  + 127u) / 128u;
        const uint32_t dn_grid_x = (experts.latent_dim + 127u) / 128u;
        const bool     use_pdl   = m5_prefill_pdl_enabled();
        float* const   acc_zero  = fuse_acc_zero ? acc_scratch : nullptr;

        if (use_bm128) {
            CUtensorMap tmUp{}, tmUpKeep{}, tmDn{}, tmDnKeep{};
            const bool moe_tma_ready = st.ensure_moe_tma_locked();
            const bool use_dn_bn128  = experts.down_col_major && m5_moe_down_bn128_enabled();
            const bool tma_dn_ok = moe_tma_ready && (use_dn_bn128
                ? (st.encode_tma_2d_u8_64x128_promo(tmDn, experts.down_data, experts.n_experts * experts.inter_dim,
                                                   experts.latent_dim >> 1, CU_TENSOR_MAP_L2_PROMOTION_NONE) &&
                   st.encode_tma_2d_u8_64x128_promo(tmDnKeep, experts.down_data, experts.n_experts * experts.inter_dim,
                                                   experts.latent_dim >> 1, CU_TENSOR_MAP_L2_PROMOTION_L2_128B))
                : (experts.down_col_major
                    ? st.encode_tma_2d_u8_128x128(tmDn, experts.down_data, experts.n_experts * experts.inter_dim,
                                                  experts.latent_dim >> 1, CU_TENSOR_MAP_L2_PROMOTION_L2_128B)
                    : st.encode_tma_2d_u8_128x128(tmDn, experts.down_data, experts.n_experts * experts.latent_dim,
                                                  experts.inter_dim >> 1, CU_TENSOR_MAP_L2_PROMOTION_L2_128B)));
            const bool tma_ok = tma_dn_ok &&
                st.encode_tma_2d_u8_64x128_promo(tmUp, experts.up_data, experts.n_experts * experts.inter_dim,
                                                 experts.latent_dim >> 1, CU_TENSOR_MAP_L2_PROMOTION_NONE) &&
                st.encode_tma_2d_u8_64x128_promo(tmUpKeep, experts.up_data, experts.n_experts * experts.inter_dim,
                                                 experts.latent_dim >> 1, CU_TENSOR_MAP_L2_PROMOTION_L2_128B);

            if (tma_ok) {
                const bool use_1term_moe = g_m5_prefill_moe_1term_scope &&
                                           m5_prefill_1term_moe_enabled() &&
                                           (T >= m5_prefill_1term_min_t());
                /* Full 5-kernel SM121 PDL MoE chain (zero cudaMemsetAsync):
                 * build_and_scatter -> quant_x(+acc_zero) -> 3-stage Dual-TMA 16w up(+tail L2 + x_disc)
                 * -> 3-stage Dual-TMA 16w BN=128 (or BN=256) down -> f32_to_bf16(+optional fc2_norm + L2 discard) */
                k_m5_moe_build_and_scatter<128u><<<1u, 512u, 0, stream>>>(
                    topk_ids, topk_weights,
                    st.d_tiles, st.d_num_tiles, st.d_sorted_tok, st.d_sorted_w,
                    P, top_k, experts.n_experts, use_pdl ? 2u : 0u);
                const uint32_t n_bands_req = use_dn_bn128 ? m5_moe_bands_count(T) : 1u;
                const uint32_t n_bands     = std::max(1u, std::min(n_bands_req, max_tiles));
                const uint32_t band_tiles  = (max_tiles + n_bands - 1u) / n_bands;
                const uint32_t band_l2_hot = (n_bands > 1u) ? 1u : 0u;
                if (use_1term_moe) {
                    const size_t x_q1_bytes  = (((size_t)T * (size_t)(experts.latent_dim >> 1)) + 255u) & ~255u;
                    const size_t x_sf1_bytes = (((size_t)T * (size_t)(experts.latent_dim >> 5)) + 255u) & ~255u;
                    uint8_t* const d_x_q_1t  = st.d_moe_x_2t;
                    uint8_t* const d_x_sf_1t = st.d_moe_x_2t + x_q1_bytes;
                    const uint32_t man_th    = m5_prefill_1term_ue8m0_man_thresh();
                    pdl_launch(k_m5_quant_x_mxfp4_1term, dim3(experts.latent_dim >> 7, (T + 31u) >> 5), 128u, 0, stream, use_pdl,
                        x_latent, d_x_q_1t, d_x_sf_1t, acc_zero, T, experts.latent_dim, man_th, use_pdl ? 3u : 0u);
                    const uint32_t x_1t_disc_lines = (T >= 512u) ? (uint32_t)((x_q1_bytes + x_sf1_bytes) >> 7) : 0u;
                    if (n_bands > 1u) {
                        for (uint32_t b = 0u; b < n_bands; ++b) {
                            const uint32_t t0 = b * band_tiles;
                            if (t0 >= max_tiles) break;
                            const uint32_t t1 = std::min(t0 + band_tiles, max_tiles);
                            const uint32_t bt = t1 - t0;
                            pdl_launch(k_m5_moe_mxfp4_up_tma64_2cta_bm128_1term, dim3(up_grid_x, bt), 256u, M5_MOE_UP_TMA64_SMEM, stream, use_pdl,
                                tmUp, tmUpKeep, d_x_q_1t, d_x_sf_1t, experts.up_scale,
                                st.d_tiles, st.d_num_tiles, st.d_sorted_tok, st.d_sorted_w,
                                d_mid_1t, experts.latent_dim, experts.inter_dim, mid_row_stride, P, x_1t_disc_lines, clamp_val, use_pdl ? 3u : 0u, t0, band_l2_hot);
                            pdl_launch(k_m5_moe_mxfp4_down_tma_bn128_16w_col, dim3(dn_grid_x, bt), 256u, M5_MOE_DN_BN128_16W_SMEM, stream, use_pdl,
                                tmDn, tmDnKeep, d_mid_1t, experts.down_scale,
                                st.d_tiles, st.d_num_tiles, st.d_sorted_tok,
                                acc_scratch, experts.latent_dim, experts.inter_dim, mid_row_stride, use_pdl ? 3u : 0u, t0, t1);
                        }
                    } else {
                        pdl_launch(k_m5_moe_mxfp4_up_tma64_2cta_bm128_1term, dim3(up_grid_x, max_tiles), 256u, M5_MOE_UP_TMA64_SMEM, stream, use_pdl,
                            tmUp, tmUpKeep, d_x_q_1t, d_x_sf_1t, experts.up_scale,
                            st.d_tiles, st.d_num_tiles, st.d_sorted_tok, st.d_sorted_w,
                            d_mid_1t, experts.latent_dim, experts.inter_dim, mid_row_stride, P, x_1t_disc_lines, clamp_val, use_pdl ? 3u : 0u, 0u, 0u);
                    }
                } else {
                    pdl_launch(k_m5_quant_x_mxfp4_2term, dim3(experts.latent_dim >> 7, (T + 31u) >> 5), 128u, 0, stream, use_pdl,
                        x_latent, d_x_q_2t, d_x_sf_2t, acc_zero, T, experts.latent_dim, use_pdl ? 3u : 0u);
                    const uint32_t x_2t_disc_lines = (T >= 512u) ? (uint32_t)((x_q_bytes + x_sf_bytes) >> 7) : 0u;
                    if (n_bands > 1u) {
                        for (uint32_t b = 0u; b < n_bands; ++b) {
                            const uint32_t t0 = b * band_tiles;
                            if (t0 >= max_tiles) break;
                            const uint32_t t1 = std::min(t0 + band_tiles, max_tiles);
                            const uint32_t bt = t1 - t0;
                            pdl_launch(k_m5_moe_mxfp4_up_tma64_2cta_bm128, dim3(up_grid_x, bt), 256u, M5_MOE_UP_TMA64_SMEM, stream, use_pdl,
                                tmUp, tmUpKeep, d_x_q_2t, d_x_sf_2t, experts.up_scale,
                                st.d_tiles, st.d_num_tiles, st.d_sorted_tok, st.d_sorted_w,
                                d_mid_1t, experts.latent_dim, experts.inter_dim, mid_row_stride, P, x_2t_disc_lines, clamp_val, use_pdl ? 3u : 0u, t0, band_l2_hot);
                            pdl_launch(k_m5_moe_mxfp4_down_tma_bn128_16w_col, dim3(dn_grid_x, bt), 256u, M5_MOE_DN_BN128_16W_SMEM, stream, use_pdl,
                                tmDn, tmDnKeep, d_mid_1t, experts.down_scale,
                                st.d_tiles, st.d_num_tiles, st.d_sorted_tok,
                                acc_scratch, experts.latent_dim, experts.inter_dim, mid_row_stride, use_pdl ? 3u : 0u, t0, t1);
                        }
                    } else {
                        pdl_launch(k_m5_moe_mxfp4_up_tma64_2cta_bm128, dim3(up_grid_x, max_tiles), 256u, M5_MOE_UP_TMA64_SMEM, stream, use_pdl,
                            tmUp, tmUpKeep, d_x_q_2t, d_x_sf_2t, experts.up_scale,
                            st.d_tiles, st.d_num_tiles, st.d_sorted_tok, st.d_sorted_w,
                            d_mid_1t, experts.latent_dim, experts.inter_dim, mid_row_stride, P, x_2t_disc_lines, clamp_val, use_pdl ? 3u : 0u, 0u, 0u);
                    }
                }
                const uint32_t dn_grid_x256 = (experts.latent_dim + 255u) / 256u;
                if (n_bands > 1u) {
                    /* Down already launched per band above for L2-hot mid_1t_bytes + immediate L2 discard. */
                } else if (use_dn_bn128) {
                    pdl_launch(k_m5_moe_mxfp4_down_tma_bn128_16w_col, dim3(dn_grid_x, max_tiles), 256u, M5_MOE_DN_BN128_16W_SMEM, stream, use_pdl,
                        tmDn, tmDnKeep, d_mid_1t, experts.down_scale,
                        st.d_tiles, st.d_num_tiles, st.d_sorted_tok,
                        acc_scratch, experts.latent_dim, experts.inter_dim, mid_row_stride, use_pdl ? 3u : 0u, 0u, 0xffffffffu);
                } else if (experts.down_col_major) {
                    pdl_launch(k_m5_moe_mxfp4_down_tma_bn256_bm128_col, dim3(dn_grid_x256, max_tiles), 256u, M5_MOE_DN_BN256_SMEM, stream, use_pdl,
                        tmDn, d_mid_1t, experts.down_scale,
                        st.d_tiles, st.d_num_tiles, st.d_sorted_tok,
                        acc_scratch, experts.latent_dim, experts.inter_dim, mid_row_stride, use_pdl ? 3u : 0u, 0u, 0xffffffffu);
                } else {
                    pdl_launch(k_m5_moe_mxfp4_down_tma_bn256_bm128, dim3(dn_grid_x256, max_tiles), 256u, M5_MOE_DN_BN256_SMEM, stream, use_pdl,
                        tmDn, d_mid_1t, experts.down_scale,
                        st.d_tiles, st.d_num_tiles, st.d_sorted_tok,
                        acc_scratch, experts.latent_dim, experts.inter_dim, mid_row_stride, use_pdl ? 3u : 0u, 0u, 0xffffffffu);
                }
                cast_pdl = use_pdl;
            } else {
                k_m5_moe_build_and_scatter<128u><<<1u, 512u, 0, stream>>>(
                    topk_ids, topk_weights,
                    st.d_tiles, st.d_num_tiles, st.d_sorted_tok, st.d_sorted_w,
                    P, top_k, experts.n_experts, use_pdl ? 2u : 0u);
                pdl_launch(k_m5_quant_x_mxfp4_2term, dim3(experts.latent_dim >> 7, (T + 31u) >> 5), 128u, 0, stream, use_pdl,
                    x_latent, d_x_q_2t, d_x_sf_2t, acc_zero, T, experts.latent_dim, use_pdl ? 1u : 0u);

                k_m5_moe_mxfp4_up_2term_bm128<<<dim3(up_grid_x, max_tiles), 256u, 0, stream>>>(
                    d_x_q_2t, d_x_sf_2t,
                    reinterpret_cast<const uint8_t*>(experts.up_data), experts.up_scale,
                    st.d_tiles, st.d_num_tiles, st.d_sorted_tok, st.d_sorted_w,
                    d_mid_1t, experts.latent_dim, experts.inter_dim, mid_row_stride, P, clamp_val);

                if (experts.down_col_major) {
                    k_m5_moe_mxfp4_down_2term_col<128u><<<dim3(dn_grid_x, max_tiles), 128u, 0, stream>>>(
                        d_mid_1t,
                        reinterpret_cast<const uint8_t*>(experts.down_data), experts.down_scale,
                        st.d_tiles, st.d_num_tiles, st.d_sorted_tok,
                        acc_scratch, experts.latent_dim, experts.inter_dim, mid_row_stride);
                } else {
                    k_m5_moe_mxfp4_down_2term_bm128<<<dim3(dn_grid_x, max_tiles), 256u, 0, stream>>>(
                        d_mid_1t,
                        reinterpret_cast<const uint8_t*>(experts.down_data), experts.down_scale,
                        st.d_tiles, st.d_num_tiles, st.d_sorted_tok,
                        acc_scratch, experts.latent_dim, experts.inter_dim, mid_row_stride);
                }
            }
        } else {
            k_m5_moe_build_and_scatter<64u><<<1u, 512u, 0, stream>>>(
                topk_ids, topk_weights,
                st.d_tiles, st.d_num_tiles, st.d_sorted_tok, st.d_sorted_w,
                P, top_k, experts.n_experts, use_pdl ? 2u : 0u);
            pdl_launch(k_m5_quant_x_mxfp4_2term, dim3(experts.latent_dim >> 7, (T + 31u) >> 5), 128u, 0, stream, use_pdl,
                x_latent, d_x_q_2t, d_x_sf_2t, acc_zero, T, experts.latent_dim, use_pdl ? 1u : 0u);

            k_m5_moe_mxfp4_up_2term<<<dim3(up_grid_x, max_tiles), 256u, 0, stream>>>(
                d_x_q_2t, d_x_sf_2t,
                reinterpret_cast<const uint8_t*>(experts.up_data), experts.up_scale,
                st.d_tiles, st.d_num_tiles, st.d_sorted_tok, st.d_sorted_w,
                d_mid_1t, experts.latent_dim, experts.inter_dim, mid_row_stride, clamp_val);

            if (experts.down_col_major) {
                k_m5_moe_mxfp4_down_2term_col<64u><<<dim3(dn_grid_x, max_tiles), 128u, 0, stream>>>(
                    d_mid_1t,
                    reinterpret_cast<const uint8_t*>(experts.down_data), experts.down_scale,
                    st.d_tiles, st.d_num_tiles, st.d_sorted_tok,
                    acc_scratch, experts.latent_dim, experts.inter_dim, mid_row_stride);
            } else {
                k_m5_moe_mxfp4_down_2term<<<dim3(dn_grid_x, max_tiles), 256u, 0, stream>>>(
                    d_mid_1t,
                    reinterpret_cast<const uint8_t*>(experts.down_data), experts.down_scale,
                    st.d_tiles, st.d_num_tiles, st.d_sorted_tok,
                    acc_scratch, experts.latent_dim, experts.inter_dim, mid_row_stride);
            }
        }
    } else {
        const uint32_t up_grid_x = (experts.inter_dim  + 63u) / 64u;
        const uint32_t dn_grid_x = (experts.latent_dim + 63u) / 64u;

        k_m5_moe_build_and_scatter<32u><<<1u, 512u, 0, stream>>>(
            topk_ids, topk_weights,
            st.d_tiles, st.d_num_tiles, st.d_sorted_tok, st.d_sorted_w,
            P, top_k, experts.n_experts);

        k_m5_moe_mxfp4_up_tc<32u><<<dim3(up_grid_x, max_tiles), 128u, 0, stream>>>(
            x_latent,
            reinterpret_cast<const uint8_t*>(experts.up_data), experts.up_scale,
            st.d_tiles, st.d_num_tiles, st.d_sorted_tok, st.d_sorted_w,
            mid_scratch, experts.latent_dim, experts.inter_dim, clamp_val);

        if (experts.down_col_major) {
            k_m5_moe_mxfp4_down_tc_col<32u><<<dim3(dn_grid_x, max_tiles), 128u, 0, stream>>>(
                mid_scratch,
                reinterpret_cast<const uint8_t*>(experts.down_data), experts.down_scale,
                st.d_tiles, st.d_num_tiles, st.d_sorted_tok,
                acc_scratch, experts.latent_dim, experts.inter_dim);
        } else {
            k_m5_moe_mxfp4_down_tc<32u><<<dim3(dn_grid_x, max_tiles), 128u, 0, stream>>>(
                mid_scratch,
                reinterpret_cast<const uint8_t*>(experts.down_data), experts.down_scale,
                st.d_tiles, st.d_num_tiles, st.d_sorted_tok,
                acc_scratch, experts.latent_dim, experts.inter_dim);
        }
    }

    if (fc2_norm_w != nullptr && experts.latent_dim <= 2048u && (experts.latent_dim & 31u) == 0u &&
        ((((uintptr_t)acc_scratch | (uintptr_t)fc2_norm_w | (uintptr_t)out_latent) & 15u) == 0u)) {
        pdl_launch(k_m5_f32_to_bf16_rmsnorm, dim3(T), 256u, 0, stream, cast_pdl,
            acc_scratch, fc2_norm_w, out_latent, T, experts.latent_dim, fc2_norm_eps, cast_pdl ? 1u : 0u);
    } else {
        const uint64_t total_out = (uint64_t)T * (uint64_t)experts.latent_dim;
        const uint32_t cast_grid = (uint32_t)(((total_out >> 2) + 1ull + 255ull) / 256ull);
        pdl_launch(k_m5_f32_to_bf16_vec, dim3(cast_grid), 256u, 0, stream, cast_pdl,
            acc_scratch, out_latent, total_out, cast_pdl ? 1u : 0u);
        if (fc2_norm_w != nullptr) {
            launch_rmsnorm_bf16(out_latent, fc2_norm_w, out_latent, T, experts.latent_dim, fc2_norm_eps, stream);
        }
    }
    return true;
}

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
    cudaStream_t stream)
{
    return try_launch_m5_routed_experts_mxfp4_prefill_tc_ex(
        x_latent, experts, topk_ids, topk_weights, out_latent, mid_scratch, acc_scratch,
        T, top_k, clamp_val, nullptr, 0.0f, stream);
}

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
    cudaStream_t stream)
{
    if (T < 16u || E < 16u || E > 2048u || H < 64u || top_k == 0u) return false;
    if (T < 64u && M5PrefillState::is_stream_capturing(stream)) return false;
    if (!x_routed || (!gate_w_bf16 && !gate_w_fp32)) return false;

    M5PrefillState& st = get_prefill_state();
    std::lock_guard<std::mutex> lk(st.mu);
    if (!st.ensure_router_logits_locked((size_t)T * (size_t)E, stream)) return false;

    auto launch_router_topk = [&](bool pdl_dep) {
        if (E <= 512u) {
            const uint32_t grid_t = (T + 3u) >> 2;
            pdl_launch(k_m5_moe_router_topk_from_logits_reg512, dim3(grid_t), 128u, 0, stream, pdl_dep,
                st.d_router_logits, e_score_bias, topk_ids, topk_weights,
                T, E, top_k, routed_scale, (uint32_t)bias_space, pdl_dep ? 1u : 0u);
        } else {
            const size_t smem_bytes = (size_t)E * 2u * sizeof(float);
            k_m5_moe_router_topk_from_logits<<<T, 32u, smem_bytes, stream>>>(
                st.d_router_logits, e_score_bias, topk_ids, topk_weights,
                T, E, top_k, routed_scale, (uint32_t)bias_space);
        }
    };

    /* Fast bespoke zero-cuBLASLt SM121 BF16->FP32 router GEMM (T >= 64: eliminates 43ms cuLibraryLoadData cold-start!). */
    if (T >= 64u && gate_w_fp32 == nullptr && gate_w_bf16 != nullptr && (H & 31u) == 0u &&
        ((((uintptr_t)x_routed | (uintptr_t)gate_w_bf16) & 15u) == 0u)) {
        bool router_pdl = false;
        if (E >= 64u && E <= 768u && T >= 256u) {
            const dim3 grid((E + 63u) / 64u, (T + 127u) / 128u);
            CUtensorMap tmW{}, tmX{};
            const bool use_h = (T >= 1024u);
            if (st.ensure_bf16_tma_locked() && (H & 63u) == 0u &&
                st.encode_tma_2d_bf16_64x64(tmW, gate_w_bf16, E, H) &&
                st.encode_tma_2d_bf16_64x128(tmX, x_routed, T, H, !use_h)) {
                router_pdl = m5_prefill_pdl_enabled() && (E <= 512u);
                k_m5_bf16_tma_64x128x64<true><<<grid, 128u, M5_BF16_TMA64_K64_SMEM_BYTES, stream>>>(
                    tmW, tmX, st.d_router_logits, E, T, H, router_pdl ? 2u : 0u);
            } else if (st.ensure_bf16_tma_locked() &&
                st.encode_tma_2d_bf16_32x64(tmW, gate_w_bf16, E, H) &&
                st.encode_tma_2d_bf16_32x128(tmX, x_routed, T, H, !use_h)) {
                router_pdl = m5_prefill_pdl_enabled() && (E <= 512u);
                k_m5_bf16_tma_64x128x32<true><<<grid, 128u, M5_BF16_TMA64_SMEM_BYTES, stream>>>(
                    tmW, tmX, st.d_router_logits, E, T, H, router_pdl ? 2u : 0u);
            } else {
                const dim3 fgrid((E + 63u) / 64u, (T + 63u) / 64u);
                k_m5_bf16_gemm_64x64x32<true, false><<<fgrid, 128u, 0, stream>>>(
                    gate_w_bf16, x_routed, st.d_router_logits, E, T, H);
            }
        } else if (E <= 256u || T < 1024u) {
            const dim3 grid((E + 63u) / 64u, (T + 63u) / 64u);
            k_m5_bf16_gemm_64x64x32<true, false><<<grid, 128u, 0, stream>>>(
                gate_w_bf16, x_routed, st.d_router_logits, E, T, H);
        } else {
            const dim3 grid((E + 127u) / 128u, (T + 127u) / 128u);
            CUtensorMap tmW{}, tmX{};
            if (st.ensure_bf16_tma_locked() &&
                st.encode_tma_2d_bf16_32x128(tmW, gate_w_bf16, E, H) &&
                st.encode_tma_2d_bf16_32x128(tmX, x_routed, T, H)) {
                router_pdl = m5_prefill_pdl_enabled() && (E <= 512u);
                k_m5_bf16_tma_128t_128x128x32<true, false><<<grid, 128u, M5_BF16_TMA_SMEM_BYTES, stream>>>(
                    tmW, tmX, st.d_router_logits, E, T, H, router_pdl ? 2u : 0u);
            } else {
                k_m5_bf16_gemm_128x128x32<true, false><<<grid, 256u, 0, stream>>>(
                    gate_w_bf16, x_routed, st.d_router_logits, E, T, H);
            }
        }
        launch_router_topk(router_pdl);
        return true;
    }

    if (M5PrefillState::is_stream_capturing(stream)) return false;
    if (!st.ensure_lt_locked(stream)) return false;

    const bool is_f32 = (gate_w_fp32 != nullptr);
    const void* ptrA  = is_f32 ? reinterpret_cast<const void*>(gate_w_fp32)
                               : reinterpret_cast<const void*>(gate_w_bf16);
    const void* ptrB  = nullptr;

    if (is_f32) {
        const size_t x_f32_bf16_equiv = (size_t)T * (size_t)H * 2u; /* 4B/elem = 2 BF16 elems */
        if (x_f32_bf16_equiv > M5PrefillState::MAX_DEQUANT_ELEMS) return false;
        if (!st.ensure_dequant_locked(x_f32_bf16_equiv, stream)) return false;
        float* d_x_f32 = reinterpret_cast<float*>(st.d_dequant_buf);
        const uint64_t total_x = (uint64_t)T * (uint64_t)H;
        const uint32_t cgrid   = (uint32_t)(((total_x >> 2) + 1ull + 255ull) / 256ull);
        k_m5_bf16_to_f32_vec<<<cgrid, 256u, 0, stream>>>(x_routed, d_x_f32, total_x);
        ptrB = d_x_f32;
    } else {
        ptrB = x_routed;
    }

    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t layA = nullptr, layB = nullptr, layC = nullptr, layD = nullptr;
    if (cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) {
        return false;
    }
    const cublasOperation_t opA = CUBLAS_OP_T;
    const cublasOperation_t opB = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opA, sizeof(opA));
    cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opB, sizeof(opB));

    const cudaDataType_t in_dt = is_f32 ? CUDA_R_32F : CUDA_R_16BF;
    const uint32_t       kind  = is_f32 ? 2u : 1u;

    bool ok = false;
    if (cublasLtMatrixLayoutCreate(&layA, in_dt,      H, E, H) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatrixLayoutCreate(&layB, in_dt,      H, T, H) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatrixLayoutCreate(&layC, CUDA_R_32F, E, T, E) == CUBLAS_STATUS_SUCCESS &&
        cublasLtMatrixLayoutCreate(&layD, CUDA_R_32F, E, T, E) == CUBLAS_STATUS_SUCCESS) {
        cublasLtMatmulAlgo_t algo{};
        if (st.lookup_or_find_algo_locked(E, T, H, E, kind, desc, layA, layB, layC, layD, algo)) {
            const float alpha = 1.0f;
            const float beta  = 0.0f;
            ok = (cublasLtMatmul(
                      st.lt_handle, desc,
                      &alpha,
                      ptrA, layA,
                      ptrB, layB,
                      &beta,
                      st.d_router_logits, layC,
                      st.d_router_logits, layD,
                      &algo,
                      st.d_lt_workspace, st.lt_ws_bytes,
                      stream) == CUBLAS_STATUS_SUCCESS);
        }
    }

    if (layD) cublasLtMatrixLayoutDestroy(layD);
    if (layC) cublasLtMatrixLayoutDestroy(layC);
    if (layB) cublasLtMatrixLayoutDestroy(layB);
    if (layA) cublasLtMatrixLayoutDestroy(layA);
    cublasLtMatmulDescDestroy(desc);

    if (!ok) return false;

    launch_router_topk(false);
    return true;
}

/* Wave 22A: Pre-allocate all TMA descriptors and prefill TC scratch buffers before
 * CUDA-Graph capture so graph capture performs zero cudaMalloc/cudaFuncSetAttribute calls. */
bool m5_prefill_prealloc_for_capture(
    uint32_t max_T,
    uint32_t max_K_dense,
    uint32_t max_M_dense,
    uint32_t n_experts,
    uint32_t top_k,
    uint32_t latent_dim,
    cudaStream_t stream)
{
    if (max_T < 64u) return true;
    M5PrefillState& st = get_prefill_state();
    std::lock_guard<std::mutex> lk(st.mu);
    if (M5PrefillState::is_stream_capturing(stream)) return false;

    st.ensure_tma_locked();
    st.ensure_nvfp4_tma_locked();
    st.ensure_bf16_tma_locked();
    st.ensure_moe_tma_locked();

    const uint32_t n_bn = (max_T + 127u) / 128u;
    const size_t bn_b   = (((size_t)n_bn * sizeof(uint32_t)) + 255u) & ~255u;

    /* Cover both MXFP8 and 2-term NVFP4 worst-case dense staging buffers. */
    const size_t mxfp8_x_q  = (((size_t)max_T * (size_t)max_K_dense) + 255u) & ~255u;
    const size_t mxfp8_x_sf = (((size_t)(max_K_dense >> 7) * (size_t)max_T * sizeof(uint32_t)) + 255u) & ~255u;
    const size_t mxfp8_w_sf = (((size_t)(max_K_dense >> 7) * (size_t)max_M_dense * sizeof(uint32_t)) + 255u) & ~255u;
    const size_t need_mxfp8 = mxfp8_x_q + mxfp8_x_sf + mxfp8_w_sf + bn_b;

    const size_t nv4_x_q    = (((size_t)max_T * (size_t)(max_K_dense >> 1)) + 255u) & ~255u;
    const size_t nv4_x_sf   = (((size_t)(max_K_dense >> 7) * (size_t)max_T * sizeof(uint4)) + 255u) & ~255u;
    const size_t nv4_w_sf   = (((size_t)(max_K_dense >> 7) * (size_t)max_M_dense * sizeof(uint2)) + 255u) & ~255u;
    const size_t nv4_x_s2   = (((size_t)max_T * sizeof(float)) + 255u) & ~255u;
    const size_t need_nv4   = 2u * nv4_x_q + nv4_x_sf + nv4_w_sf + nv4_x_s2 + bn_b;

    if (!st.ensure_mxfp8_x_locked(std::max(need_mxfp8, need_nv4), stream)) return false;

    if (n_experts > 0u && top_k > 0u && latent_dim > 0u) {
        const uint32_t P         = max_T * top_k;
        const uint32_t BM        = (latent_dim <= 1024u && (latent_dim & 255u) == 0u) ? 128u : 64u;
        const uint32_t max_tiles = std::min(P, n_experts + (P / BM));
        if (!st.ensure_moe_locked(P, max_tiles, stream)) return false;

        const size_t moe_x_q  = (((size_t)max_T * (size_t)latent_dim) + 255u) & ~255u;
        const size_t moe_x_sf = (((size_t)max_T * (size_t)(latent_dim >> 4)) + 255u) & ~255u;
        if (!st.ensure_moe_x_2t_locked(moe_x_q + moe_x_sf, stream)) return false;
        if (!st.ensure_router_logits_locked((size_t)max_T * (size_t)n_experts, stream)) return false;
    }
    return true;
}

/* Wave 22A: Pre-transpose an immutable MXFP8/NVFP4 weight scale matrix once at warmup so
 * every prefill chunk skips k_m5_transpose_wsf / k_m5_transpose_nvfp4_wsf (0-ULP bit-exact). */
bool m5_prefill_register_immutable_wsf(
    const void* owner,
    const uint8_t* w_scale,
    uint32_t rows,
    uint32_t cols,
    bool is_nvfp4,
    cudaStream_t stream)
{
    if (!m5_cache_wsf_enabled()) return true;
    if (!owner || !w_scale || rows == 0u || cols == 0u || (cols & 127u) != 0u) return true;
    M5PrefillState& st = get_prefill_state();
    std::lock_guard<std::mutex> lk(st.mu);
    if (M5PrefillState::is_stream_capturing(stream)) return false;

    const M5WsfCacheKey key{w_scale, rows, cols, is_nvfp4};
    if (st.wsf_cache.find(key) != st.wsf_cache.end()) return true;

    const size_t elem_sz = is_nvfp4 ? sizeof(uint2) : sizeof(uint32_t);
    const size_t bytes   = (((size_t)(cols >> 7) * (size_t)rows * elem_sz) + 255u) & ~255u;
    if (st.wsf_cache_bytes + bytes > M5PrefillState::MAX_WSF_CACHE_BYTES) return true;

    void* d_buf = nullptr;
    if (cudaMalloc(&d_buf, bytes) != cudaSuccess) return false;

    const dim3 tgrid(((cols >> 7) + 31u) >> 5, (rows + 31u) >> 5);
    if (is_nvfp4) {
        k_m5_transpose_nvfp4_wsf<<<tgrid, 256u, 0, stream>>>(
            w_scale, reinterpret_cast<uint2*>(d_buf), rows, cols, 0u, nullptr, 0u);
    } else {
        k_m5_transpose_wsf<<<tgrid, 256u, 0, stream>>>(
            w_scale, reinterpret_cast<uint32_t*>(d_buf), rows, cols, 0u, nullptr, 0u);
    }

    st.wsf_cache.emplace(key, M5WsfCacheEntry{d_buf, bytes, owner});
    st.wsf_cache_bytes += bytes;
    return true;
}

void m5_prefill_unregister_wsf_owner(const void* owner) {
    if (!owner) return;
    M5PrefillState& st = get_prefill_state();
    std::lock_guard<std::mutex> lk(st.mu);
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaErrorCudartUnloading) return;
    st.release_wsf_owner_locked(owner);
}

} /* namespace m5 */
} /* namespace sparkles */
